#!/usr/bin/env python3
"""Turbo V5 (256K Native Apple Core AI) Stateless Dynamic Paged-KV Stage Modules.

Upgrades over Turbo V4.4:
  - Dynamic Paged Q8 Global KV (`num_pages` Dim 2..4096, `page_size=64` -> 128..262,144 tokens, 4.63 GB @ 256K).
  - Unified Exact Q-Shared Dense Q8 (<=32K or exact mode) + Metal 4 Binary-Search Quest TopK64 (>32K, 1.35 ms @ 256K).
  - Chunked `L=128` FP32-accurate Prefill (`K_Q8_MMA_F32_V5_TILED` + FP32-scale NVFP4/MXFP8 MMA + Q-Shared Paged Q8).
  - Stateless DSpark V5 upgraded to the exact same Dynamic Paged Q8 Global KV (0 8K cap anywhere!).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

import coreai_inkling2_fused_kernels as fk
import coreai_inkling2_lib as lib
import coreai_inkling2_stages as stg_v3
import coreai_inkling2_stages_v4 as stg_v4
import coreai_inkling2_turbo_v3 as v3
import coreai_inkling2_turbo_v4 as v4
import coreai_inkling2_v5_kernels as v5

ALL_V5_KERNELS = stg_v4.ALL_V4_KERNELS + v5.ALL_TURBO_V5_KERNELS
V5_GLOBAL_CAP = 262144


def _prepare_v5_layers(layers: list[lib.Inkling2CoreAIDecoderLayer]) -> None:
    stg_v4._strip_internal_state_buffers(layers)
    for lyr in layers:
        if lyr.window == 0:
            # Pre-transpose rel_proj [16, 1024] -> [1024, 16] f16 for coalesced half4 on-the-fly bias!
            lyr.register_buffer("rel_proj_t", lyr.rel_proj.transpose(0, 1).contiguous())


def _q8_v5(mod: lib.Q8AffineLinear, inp: torch.Tensor) -> torch.Tensor:
    L = inp.shape[0]
    if L >= 64:
        gx = (mod.n_out + 31) // 32
        return v5.K_Q8_MMA_F32_V5_TILED(
            inp, mod.w_q, mod.scales, mod.biases, mod.n_out, mod.k_in,
            threads_per_grid=(gx * 128, L // 16, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[L, mod.n_out]],
        )
    return stg_v4._q8_v4(mod, inp)


def _run_decoder_layer_v5(
    lyr: lib.Inkling2CoreAIDecoderLayer,
    hidden: torch.Tensor,
    blocks: torch.Tensor | None,
    pos: torch.Tensor,
    messages_4: torch.Tensor | None,
    use_messages: torch.Tensor | None,
    kv_swa: torch.Tensor,
    kv_glob_q8: torch.Tensor,
    kv_glob_sc: torch.Tensor,
    kv_mm: torch.Tensor,
    kv_mm_sc: torch.Tensor,
    page_table: torch.Tensor,
    quest_cfg: torch.Tensor,
    lyr_swa_slot: int,
    c_k_in: torch.Tensor,
    c_v_in: torch.Tensor,
    c_a_in: torch.Tensor,
    c_m_in: torch.Tensor,
):
    L = hidden.shape[0]
    h_f32 = hidden.float()

    if lyr.layer_idx > 0:
        assert blocks is not None
        n_q = lyr.attn_res_q.shape[0]
        ro = fk.K_DEPTH_READOUT(
            blocks, h_f32, lyr.attn_res_q, blocks.shape[0],
            threads_per_grid=(256, L, n_q), threads_per_thread_group=(256, 1, 1),
            result_shapes=[[L, n_q, lib.HIDDEN]],
        )
    else:
        ro = h_f32.unsqueeze(1)

    if lyr.is_loop:
        assert messages_4 is not None and use_messages is not None
        inp3 = (
            ro[:, 0:1, :].transpose(0, 1).expand(3, L, lib.HIDDEN).contiguous()
            if lyr.is_sliding
            else ro.transpose(0, 1).contiguous()
        )
        msg3 = messages_4[0:3]
        h3 = fk.K_MSG_DOWN(
            inp3, msg3, use_messages, lyr.qkv_down_w,
            threads_per_grid=(16 * 128, L, 3), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[3, L, 64]],
        )
        qkv_in = fk.K_MSG_UP_F16(
            inp3, msg3, h3, use_messages, lyr.qkv_fg_w, lyr.qkv_norm_w,
            threads_per_grid=(256, L, 3), threads_per_thread_group=(256, 1, 1),
            result_shapes=[[3, L, lib.HIDDEN]],
        )
        q_in, k_in, v_in = qkv_in[0], qkv_in[1], qkv_in[2]
    elif lyr.is_sliding:
        n_in = lib.rms_norm(ro[:, 0, :], lyr.input_norm_w).to(torch.float16)
        q_in = k_in = v_in = n_in
    else:
        q_in = lib.rms_norm(ro[:, 0, :], lyr.q_norm_w).to(torch.float16)
        k_in = lib.rms_norm(ro[:, 1, :], lyr.k_norm_w).to(torch.float16)
        v_in = lib.rms_norm(ro[:, 2, :], lyr.v_norm_w).to(torch.float16)

    qrg = _q8_v5(lyr.qrg_proj, q_in)
    sinks = torch.matmul(q_in, lyr.sink_w.T)
    k_raw = _q8_v5(lyr.k_proj, k_in)
    v_raw = _q8_v5(lyr.v_proj, v_in)

    if lyr.is_sliding:
        k_new, v_new = v4.K_KV_SCONV_PREP_PAIR_V4(
            k_raw, v_raw, c_k_in, c_v_in, lyr.k_sconv.taps, lyr.v_sconv.taps, L,
            threads_per_grid=(16 * 32, 1, 1), threads_per_thread_group=(32, 1, 1),
            result_shapes=[[lib.KV_HEADS, L, lib.HEAD_DIM], [lib.KV_HEADS, L, lib.HEAD_DIM]],
        )
    else:
        dyn_k = torch.matmul(k_in.float(), lyr.k_sconv.weight_proj_w.T).reshape(L, lib.KV_HEADS, 4).contiguous()
        pk_k = fk.K_DYN_SHORT_CONV(
            k_raw, c_k_in, lyr.k_sconv.static_w_flat, dyn_k, L,
            threads_per_grid=(8 * 128, 1, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[L + 3, lib.KV_DIM]],
        )
        dyn_v = torch.matmul(v_in.float(), lyr.v_sconv.weight_proj_w.T).reshape(L, lib.KV_HEADS, 4).contiguous()
        pk_v = fk.K_DYN_SHORT_CONV(
            v_raw, c_v_in, lyr.v_sconv.static_w_flat, dyn_v, L,
            threads_per_grid=(8 * 128, 1, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[L + 3, lib.KV_DIM]],
        )
        k_new = fk.K_KV_PREP(
            pk_k[:L, :], 0, threads_per_grid=(8 * 32, L, 1), threads_per_thread_group=(32, 1, 1),
            result_shapes=[[lib.KV_HEADS, L, lib.HEAD_DIM]],
        )
        v_new = fk.K_KV_PREP(
            pk_v[:L, :], 1, threads_per_grid=(8 * 32, L, 1), threads_per_thread_group=(32, 1, 1),
            result_shapes=[[lib.KV_HEADS, L, lib.HEAD_DIM]],
        )

    if lyr.is_sliding:
        if L <= 8:
            part, st = v4.K_REL_ATTN_V4_EXT_SPLIT4(
                qrg, kv_swa, k_new, v_new, lyr.q_scale_2d, lyr.rel_scale_2d, lyr.rel_proj,
                pos, lyr_swa_slot, lyr.kv_cap, lyr.window,
                threads_per_grid=(24 * 128, L, 4), threads_per_thread_group=(128, 1, 1),
                result_shapes=[[L, 24, 4, 128], [L, 24, 4, 2]],
            )
            gated = v3.K_REL_ATTN_V3_REDUCE4(
                part, st, sinks, qrg,
                threads_per_grid=(24 * 128, L, 1), threads_per_thread_group=(128, 1, 1),
                result_shapes=[[L, lib.Q_DIM]],
            )
        else:
            gated = v4.K_REL_ATTN_V4_EXT_SINGLE(
                qrg, kv_swa, k_new, v_new, lyr.q_scale_2d, lyr.rel_scale_2d, lyr.rel_proj,
                sinks, pos, lyr_swa_slot, lyr.kv_cap, lyr.window,
                threads_per_grid=(24 * 128, L, 1), threads_per_thread_group=(128, 1, 1),
                result_shapes=[[L, lib.Q_DIM]],
            )
    else:
        # Global Layer (L5, L11, L17, L23) -> Dynamic Paged Q8 (Dim 2..4096) + Exact / Quest Hybrid!
        if L >= 64:
            gated = v5.K_PAGED_GLOB_V5_PREFILL_QSH4(
                qrg, kv_glob_q8, kv_glob_sc, page_table, k_new, v_new,
                lyr.q_scale_2d, lyr.rel_scale_2d, lyr.rel_proj_t, sinks, quest_cfg,
                threads_per_grid=(24 * 128, L // 4, 1), threads_per_thread_group=(128, 1, 1),
                result_shapes=[[L, lib.Q_DIM]],
            )
        else:
            sel_pages, sel_count = v5.K_QUEST_SELECT_V5(
                qrg, lyr.q_scale_2d, kv_mm, kv_mm_sc, page_table, quest_cfg, L,
                threads_per_grid=(24 * 256, 1, 1), threads_per_thread_group=(256, 1, 1),
                result_shapes=[[24, 128], [24]],
            )
            if L == 1:
                part, st = v5.K_PAGED_GLOB_V5_QSH1_SPLIT8(
                    qrg, kv_glob_q8, kv_glob_sc, page_table, sel_pages, sel_count, k_new, v_new,
                    lyr.q_scale_2d, lyr.rel_scale_2d, lyr.rel_proj_t, quest_cfg,
                    threads_per_grid=(24 * 128, 1, 8), threads_per_thread_group=(128, 1, 1),
                    result_shapes=[[1, 24, 8, 128], [1, 24, 8, 2]],
                )
            else:
                assert L % 4 == 0, f"Turbo V5 decode/verify L must be 1 or multiple of 4, got {L}"
                part, st = v5.K_PAGED_GLOB_V5_QSH4_SPLIT8(
                    qrg, kv_glob_q8, kv_glob_sc, page_table, sel_pages, sel_count, k_new, v_new,
                    lyr.q_scale_2d, lyr.rel_scale_2d, lyr.rel_proj_t, quest_cfg,
                    threads_per_grid=(24 * 128, L // 4, 8), threads_per_thread_group=(128, 1, 1),
                    result_shapes=[[L, 24, 8, 128], [L, 24, 8, 2]],
                )
            gated = v3.K_REL_ATTN_V3_REDUCE8(
                part, st, sinks, qrg,
                threads_per_grid=(24 * 128, L, 1), threads_per_thread_group=(128, 1, 1),
                result_shapes=[[L, lib.Q_DIM]],
            )

    attn_out = _q8_v5(lyr.o_proj, gated)

    if lyr.is_block_boundary:
        new_blk = lib.unweighted_rms_norm(h_f32).unsqueeze(0)
        out_blocks = new_blk if blocks is None else torch.cat([blocks, new_blk], dim=0)
    else:
        assert blocks is not None
        out_blocks = blocks

    residual = v4.K_ATTN_EPILOGUE_V4(
        attn_out, hidden, c_a_in, lyr.attn_sconv.taps, L, 1 if lyr.is_block_boundary else 0,
        threads_per_grid=(18 * 128, 1, 1), threads_per_thread_group=(128, 1, 1),
        result_shapes=[[L, lib.HIDDEN]],
    )

    mlp_base = fk.K_DEPTH_READOUT(
        out_blocks, residual, lyr.mlp_res_q, out_blocks.shape[0],
        threads_per_grid=(256, L, 1), threads_per_thread_group=(256, 1, 1),
        result_shapes=[[L, 1, lib.HIDDEN]],
    )[:, 0, :]
    if lyr.is_loop:
        assert messages_4 is not None and use_messages is not None
        mb_1 = mlp_base.unsqueeze(0)
        hm = fk.K_MSG_DOWN(
            mb_1, messages_4[3:4], use_messages, lyr.mlp_down_w,
            threads_per_grid=(16 * 128, L, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[1, L, 64]],
        )
        mlp_in_f32 = fk.K_MSG_UP_F32(
            mb_1, messages_4[3:4], hm, use_messages, lyr.mlp_fg_w, lyr.mlp_norm_w,
            threads_per_grid=(256, L, 1), threads_per_thread_group=(256, 1, 1),
            result_shapes=[[1, L, lib.HIDDEN]],
        )[0]
    else:
        mlp_in_f32 = lib.rms_norm(mlp_base, lyr.post_attn_norm_w)
    mlp_in_f16 = mlp_in_f32.to(torch.float16)

    rt = fk.K_ROUTER_TOP8(
        torch.matmul(mlp_in_f32, lyr.router_w.T), lyr.router_bias,
        threads_per_grid=(32, L, 1), threads_per_thread_group=(32, 1, 1),
        result_shapes=[[L, 16]],
    )
    routes = L * lib.TOP_K
    exp_flat = rt[:, :lib.TOP_K].to(torch.int32).reshape(routes)
    r_weights = rt[:, lib.TOP_K:]

    if lyr.is_mxfp8:
        if L >= 64:
            mid = v5.K_MXFP8_GU_V5_PREFILL_MMA(mlp_in_f16, lyr.moe_w_gu, lyr.moe_s_gu, exp_flat, routes, threads_per_grid=(36 * 128, 128, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[routes, lib.INTERMEDIATE]])
            down = v5.K_MXFP8_DN_V5_PREFILL_MMA(mid, lyr.moe_w_d, lyr.moe_s_d, exp_flat, routes, threads_per_grid=(72 * 128, 128, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[routes, lib.HIDDEN]])
        elif L == 1:
            mid = v3.K_MXFP8_GU_L1_V3(mlp_in_f16, lyr.moe_w_gu, lyr.moe_s_gu, exp_flat, threads_per_grid=(144 * 128, 8, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[8, lib.INTERMEDIATE]])
            down = v3.K_MXFP8_DOWN_L1_V3(mid, lyr.moe_w_d, lyr.moe_s_d, exp_flat, threads_per_grid=(288 * 128, 8, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[8, lib.HIDDEN]])
        elif L in (8, 16):
            mid = v4.K_MXFP8_GU_V44_GRP16(mlp_in_f16, lyr.moe_w_gu, lyr.moe_s_gu, exp_flat, routes, threads_per_grid=(144 * 128, 128, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[routes, lib.INTERMEDIATE]])
            down = v4.K_MXFP8_DN_V44_GRP16(mid, lyr.moe_w_d, lyr.moe_s_d, exp_flat, routes, threads_per_grid=(288 * 128, 128, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[routes, lib.HIDDEN]])
        else:
            mid = v4.K_MXFP8_GU_V43_ZSPILL(mlp_in_f16, lyr.moe_w_gu, lyr.moe_s_gu, exp_flat, routes, threads_per_grid=(144 * 128, routes, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[routes, lib.INTERMEDIATE]])
            down = v4.K_MXFP8_DN_V43_ZSPILL(mid, lyr.moe_w_d, lyr.moe_s_d, exp_flat, routes, threads_per_grid=(288 * 128, routes, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[routes, lib.HIDDEN]])
    else:
        if L >= 64:
            mid = v5.K_NVFP4_GU_V5_PREFILL_MMA(mlp_in_f16, lyr.moe_w_gu, lyr.moe_s_gu, lyr.moe_gs_g, lyr.moe_gs_u, exp_flat, routes, threads_per_grid=(36 * 128, 128, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[routes, lib.INTERMEDIATE]])
            down = v5.K_NVFP4_DN_V5_PREFILL_MMA(mid, lyr.moe_w_d, lyr.moe_s_d, lyr.moe_gs_d, exp_flat, routes, threads_per_grid=(72 * 128, 128, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[routes, lib.HIDDEN]])
        elif L == 1:
            mid = v3.K_NVFP4_GU_L1_V3(mlp_in_f16, lyr.moe_w_gu, lyr.moe_s_gu, lyr.moe_gs_g, lyr.moe_gs_u, exp_flat, threads_per_grid=(144 * 128, 8, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[8, lib.INTERMEDIATE]])
            down = v3.K_NVFP4_DOWN_L1_V3(mid, lyr.moe_w_d, lyr.moe_s_d, lyr.moe_gs_d, exp_flat, threads_per_grid=(288 * 128, 8, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[8, lib.HIDDEN]])
        elif L in (8, 16):
            mid = v4.K_NVFP4_GU_V44_GRP16(mlp_in_f16, lyr.moe_w_gu, lyr.moe_s_gu, lyr.moe_gs_g, lyr.moe_gs_u, exp_flat, routes, threads_per_grid=(144 * 128, 128, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[routes, lib.INTERMEDIATE]])
            down = v4.K_NVFP4_DN_V44_GRP16(mid, lyr.moe_w_d, lyr.moe_s_d, lyr.moe_gs_d, exp_flat, routes, threads_per_grid=(288 * 128, 128, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[routes, lib.HIDDEN]])
        else:
            mid = v4.K_NVFP4_GU_V43_ZSPILL(mlp_in_f16, lyr.moe_w_gu, lyr.moe_s_gu, lyr.moe_gs_g, lyr.moe_gs_u, exp_flat, routes, threads_per_grid=(144 * 128, routes, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[routes, lib.INTERMEDIATE]])
            down = v4.K_NVFP4_DN_V43_ZSPILL(mid, lyr.moe_w_d, lyr.moe_s_d, lyr.moe_gs_d, exp_flat, routes, threads_per_grid=(288 * 128, routes, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[routes, lib.HIDDEN]])

    out_h, moe_raw = v4.K_MOE_EPILOGUE_V4(
        down, r_weights, residual, c_m_in, lyr.mlp_sconv.taps, L,
        threads_per_grid=(18 * 128, 1, 1), threads_per_thread_group=(128, 1, 1),
        result_shapes=[[L, lib.HIDDEN], [L, lib.HIDDEN]],
    )
    if L >= 32:
        return out_h, out_blocks, k_new, v_new, k_raw[-3:, :], v_raw[-3:, :], attn_out[-3:, :], moe_raw[-3:, :]
    return out_h, out_blocks, k_new, v_new, k_raw, v_raw, attn_out, moe_raw


class Inkling2Stage0V5Core(nn.Module):
    def __init__(self, idx_map: dict[str, str]) -> None:
        super().__init__()
        self.layers = nn.ModuleList([lib.Inkling2CoreAIDecoderLayer(i, idx_map, global_kv_cap=V5_GLOBAL_CAP) for i in range(0, 6)])
        _prepare_v5_layers(list(self.layers))

    def forward(self, hidden, pos, kv_swa, kv_glob_q8, kv_glob_sc, kv_mm, kv_mm_sc, page_table, quest_cfg, conv_kv, conv_hm):
        blocks = None
        tap_5 = hidden
        nk_l, nv_l, rk_l, rv_l, ra_l, rm_l = [], [], [], [], [], []
        for idx, lyr in enumerate(self.layers):
            if idx == 5:
                tap_5 = hidden
            hidden, blocks, kn, vn, kr, vr, ra, rm = _run_decoder_layer_v5(
                lyr, hidden, blocks, pos, None, None,
                kv_swa, kv_glob_q8, kv_glob_sc, kv_mm, kv_mm_sc, page_table, quest_cfg,
                idx if idx < 5 else 0, conv_kv[idx, 0], conv_kv[idx, 1], conv_hm[idx, 0], conv_hm[idx, 1],
            )
            nk_l.append(kn); nv_l.append(vn); rk_l.append(kr); rv_l.append(vr); ra_l.append(ra); rm_l.append(rm)
        assert blocks is not None
        new_k, new_v, raw_kv, raw_hm = stg_v4._pack_stage_outputs(nk_l, nv_l, rk_l, rv_l, ra_l, rm_l)
        return hidden, blocks, tap_5, new_k, new_v, raw_kv, raw_hm


class Inkling2Stage1V5Core(nn.Module):
    def __init__(self, idx_map: dict[str, str]) -> None:
        super().__init__()
        self.layers = nn.ModuleList([lib.Inkling2CoreAIDecoderLayer(i, idx_map, global_kv_cap=V5_GLOBAL_CAP) for i in range(6, 12)])
        _prepare_v5_layers(list(self.layers))

    def forward(self, hidden, blocks, pos, msgs, use_msg, kv_swa, kv_glob_q8, kv_glob_sc, kv_mm, kv_mm_sc, page_table, quest_cfg, conv_kv, conv_hm):
        tap_before_l11 = hidden
        nk_l, nv_l, rk_l, rv_l, ra_l, rm_l = [], [], [], [], [], []
        for idx, lyr in enumerate(self.layers):
            if idx == 5:
                tap_before_l11 = hidden
            hidden, blocks, kn, vn, kr, vr, ra, rm = _run_decoder_layer_v5(
                lyr, hidden, blocks, pos, msgs[idx], use_msg,
                kv_swa, kv_glob_q8, kv_glob_sc, kv_mm, kv_mm_sc, page_table, quest_cfg,
                idx if idx < 5 else 0, conv_kv[idx, 0], conv_kv[idx, 1], conv_hm[idx, 0], conv_hm[idx, 1],
            )
            nk_l.append(kn); nv_l.append(vn); rk_l.append(kr); rv_l.append(vr); ra_l.append(ra); rm_l.append(rm)
        new_k, new_v, raw_kv, raw_hm = stg_v4._pack_stage_outputs(nk_l, nv_l, rk_l, rv_l, ra_l, rm_l)
        return hidden, blocks, tap_before_l11, new_k, new_v, raw_kv, raw_hm


class Inkling2Stage2V5Core(nn.Module):
    def __init__(self, idx_map: dict[str, str]) -> None:
        super().__init__()
        self.layers = nn.ModuleList([lib.Inkling2CoreAIDecoderLayer(i, idx_map, global_kv_cap=V5_GLOBAL_CAP) for i in range(12, 18)])
        _prepare_v5_layers(list(self.layers))
        mq = lib.get_m1_tensor("language_model.model.message_input.query", idx_map, torch.float32)
        self.register_buffer("msg_query", mq.reshape(48, lib.HIDDEN).contiguous())

    def forward(self, hidden, blocks, pos, msgs, use_msg, kv_swa, kv_glob_q8, kv_glob_sc, kv_mm, kv_mm_sc, page_table, quest_cfg, conv_kv, conv_hm):
        L = hidden.shape[0]
        tap_before_l17 = hidden
        nk_l, nv_l, rk_l, rv_l, ra_l, rm_l = [], [], [], [], [], []
        for idx, lyr in enumerate(self.layers):
            if idx == 5:
                tap_before_l17 = hidden
            hidden, blocks, kn, vn, kr, vr, ra, rm = _run_decoder_layer_v5(
                lyr, hidden, blocks, pos, msgs[idx], use_msg,
                kv_swa, kv_glob_q8, kv_glob_sc, kv_mm, kv_mm_sc, page_table, quest_cfg,
                idx if idx < 5 else 0, conv_kv[idx, 0], conv_kv[idx, 1], conv_hm[idx, 0], conv_hm[idx, 1],
            )
            nk_l.append(kn); nv_l.append(vn); rk_l.append(kr); rv_l.append(vr); ra_l.append(ra); rm_l.append(rm)
        ro = fk.K_DEPTH_READOUT(
            blocks[2:3], hidden.float(), self.msg_query, 1,
            threads_per_grid=(256, L, 48), threads_per_thread_group=(256, 1, 1),
            result_shapes=[[L, 48, lib.HIDDEN]],
        )
        ro_12 = ro.reshape(L, 12, 4, lib.HIDDEN).permute(1, 2, 0, 3).contiguous()
        next_msgs_s1 = ro_12[:6].contiguous()
        next_msgs_s2 = ro_12[6:].contiguous()
        new_k, new_v, raw_kv, raw_hm = stg_v4._pack_stage_outputs(nk_l, nv_l, rk_l, rv_l, ra_l, rm_l)
        return hidden, blocks, tap_before_l17, next_msgs_s1, next_msgs_s2, new_k, new_v, raw_kv, raw_hm


class Inkling2Stage3V5Core(nn.Module):
    def __init__(self, idx_map: dict[str, str]) -> None:
        super().__init__()
        self.layers = nn.ModuleList([lib.Inkling2CoreAIDecoderLayer(i, idx_map, global_kv_cap=V5_GLOBAL_CAP) for i in range(18, 24)])
        _prepare_v5_layers(list(self.layers))
        fq = lib.get_m1_tensor("language_model.model.final_input.query", idx_map, torch.float32)
        self.register_buffer("final_res_q", fq.reshape(1, lib.HIDDEN).contiguous())
        self.register_buffer("final_norm_w", lib.get_m1_tensor("language_model.model.norm.weight", idx_map, torch.float32).contiguous())
        with safe_open(lib.M1_DIR / "lm_head_q8.safetensors", framework="pt") as f:
            self.register_buffer("head_w", f.get_tensor("lm_head.weight")[:lib.UNPADDED_VOCAB].view(torch.int32).contiguous())
            self.register_buffer("head_s", f.get_tensor("lm_head.scales")[:lib.UNPADDED_VOCAB].to(torch.float16).contiguous())
            self.register_buffer("head_b", f.get_tensor("lm_head.biases")[:lib.UNPADDED_VOCAB].to(torch.float16).contiguous())

    def forward(self, hidden, blocks, pos, kv_swa, kv_glob_q8, kv_glob_sc, kv_mm, kv_mm_sc, page_table, quest_cfg, conv_kv, conv_hm):
        L = hidden.shape[0]
        nk_l, nv_l, rk_l, rv_l, ra_l, rm_l = [], [], [], [], [], []
        for idx, lyr in enumerate(self.layers):
            hidden, blocks, kn, vn, kr, vr, ra, rm = _run_decoder_layer_v5(
                lyr, hidden, blocks, pos, None, None,
                kv_swa, kv_glob_q8, kv_glob_sc, kv_mm, kv_mm_sc, page_table, quest_cfg,
                idx if idx < 5 else 0, conv_kv[idx, 0], conv_kv[idx, 1], conv_hm[idx, 0], conv_hm[idx, 1],
            )
            nk_l.append(kn); nv_l.append(vn); rk_l.append(kr); rv_l.append(vr); ra_l.append(ra); rm_l.append(rm)
        final_ro = fk.K_DEPTH_READOUT(
            blocks, hidden.float(), self.final_res_q, blocks.shape[0],
            threads_per_grid=(256, L, 1), threads_per_thread_group=(256, 1, 1),
            result_shapes=[[L, 1, lib.HIDDEN]],
        )[:, 0, :]
        tap_48 = lib.rms_norm(final_ro, self.final_norm_w).to(torch.float16)
        last_only = (L >= 32)
        head_in = tap_48[L - 1:L, :].contiguous() if last_only else tap_48
        l_out = 1 if last_only else L
        if l_out in (8, 16):
            hk = v4.K_Q8_HEAD_MMA_V44_M8 if l_out == 8 else v4.K_Q8_HEAD_MMA_V44_M16
            gx = (lib.UNPADDED_VOCAB + 31) // 32
            logits = hk(
                head_in, self.head_w, self.head_s, self.head_b, lib.UNPADDED_VOCAB, lib.HIDDEN,
                threads_per_grid=(gx * 128, 1, 1), threads_per_thread_group=(128, 1, 1),
                result_shapes=[[l_out, lib.UNPADDED_VOCAB]],
            )
        elif l_out in stg_v4.Q8_HEAD_BATCH:
            gx = (lib.UNPADDED_VOCAB + 7) // 8
            logits = stg_v4.Q8_HEAD_BATCH[l_out](
                head_in, self.head_w, self.head_s, self.head_b, lib.UNPADDED_VOCAB, lib.HIDDEN,
                threads_per_grid=(gx * 128, 1, 1), threads_per_thread_group=(128, 1, 1),
                result_shapes=[[l_out, lib.UNPADDED_VOCAB]],
            )
        else:
            gx = (lib.UNPADDED_VOCAB + 7) // 8
            logits = lib.K_Q8_HEAD_SOFTCAP(
                head_in, self.head_w, self.head_s, self.head_b, lib.UNPADDED_VOCAB, lib.HIDDEN,
                threads_per_grid=(gx * 128, l_out, 1), threads_per_thread_group=(128, 1, 1),
                result_shapes=[[l_out, lib.UNPADDED_VOCAB]],
            )
        new_k, new_v, raw_kv, raw_hm = stg_v4._pack_stage_outputs(nk_l, nv_l, rk_l, rv_l, ra_l, rm_l)
        return logits, tap_48, new_k, new_v, raw_kv, raw_hm


class Inkling2DSparkV5Core(nn.Module):
    """Stateless DSpark V5 with Dynamic Paged Q8 Global KV (ds1, Dim 2..4096 -> full 256K!)."""
    def __init__(self) -> None:
        super().__init__()
        self.core = stg_v3.Inkling2DSparkCore(global_kv_cap=V5_GLOBAL_CAP)
        for lyr in (self.core.ds0, self.core.ds1, self.core.ds2):
            lyr._buffers.pop("k_cache", None)
            lyr._buffers.pop("v_cache", None)

    def _project_ctx_kv(self, lyr: stg_v3.DSparkCoreLayer, ctx: torch.Tensor, ctx_pos: torch.Tensor, seq_off: torch.Tensor):
        c_len = ctx.shape[0]
        p_idx = ctx_pos + seq_off
        kv_raw = lyr.kv_ctx_proj(ctx)
        k_raw = kv_raw[:, :lib.KV_DIM].reshape(c_len, lib.KV_HEADS, lib.HEAD_DIM)
        k_n = lib.rms_norm(k_raw, lyr.k_norm_ctx_w)
        k_new = stg_v3._apply_dspark_rope(k_n, p_idx.float(), self.core.inv_freq).transpose(0, 1).contiguous()
        v_new = kv_raw[:, lib.KV_DIM:].reshape(c_len, lib.KV_HEADS, lib.HEAD_DIM).transpose(0, 1).contiguous()
        return k_new, v_new

    def run_ingest(self, taps: torch.Tensor, ctx_pos: torch.Tensor, seq_off: torch.Tensor):
        nk_l, nv_l = [], []
        for i, lyr in enumerate((self.core.ds0, self.core.ds1, self.core.ds2)):
            ctx = self.core._mix(taps, i, lyr.dflare_norm_w)
            kn, vn = self._project_ctx_kv(lyr, ctx, ctx_pos, seq_off)
            nk_l.append(kn); nv_l.append(vn)
        return torch.stack(nk_l, dim=0), torch.stack(nv_l, dim=0)

    def run_propose(
        self, taps: torch.Tensor, ctx_pos: torch.Tensor, anchor_emb: torch.Tensor, anchor_id: torch.Tensor,
        ds_kv_swa: torch.Tensor, ds_kv_glob_q8: torch.Tensor, ds_kv_glob_sc: torch.Tensor, ds_page_table: torch.Tensor,
        n_draft: int, c_len: int, seq_off: torch.Tensor,
    ):
        nk_l, nv_l = [], []
        for i, lyr in enumerate((self.core.ds0, self.core.ds1, self.core.ds2)):
            ctx = self.core._mix(taps, i, lyr.dflare_norm_w)
            kn, vn = self._project_ctx_kv(lyr, ctx, ctx_pos, seq_off)
            nk_l.append(kn); nv_l.append(vn)
        last_feat = self.core._mix(taps[:, -1:, :], 3, self.core.markov_dflare_norm_w)
        ctx_len = ctx_pos + c_len

        x = torch.cat([anchor_emb, self.core.mask_embed_7], dim=0)
        res = None
        for i, lyr in enumerate((self.core.ds0, self.core.ds1, self.core.ds2)):
            summed1 = x.float() if res is None else (x.float() + res.float())
            res1 = summed1.to(torch.float16)
            x_norm = lib.rms_norm(summed1, lyr.input_norm_w).to(torch.float16)
            qkv = v3.K_Q4_LIN_M4X2(
                x_norm, lyr.qkv_w, lyr.qkv_s, lyr.qkv_b, 5120, lib.HIDDEN,
                threads_per_grid=(((5120 + 3) // 4) * 128, 2, 1), threads_per_thread_group=(128, 1, 1),
                result_shapes=[[8, 5120]],
            )
            q_blk, k_blk = v3.K_DSPARK_QKV_NR(
                qkv, lyr.q_norm_w, lyr.k_norm_w, self.core.inv_freq, ctx_len,
                threads_per_grid=(32 * 32, 8, 1), threads_per_thread_group=(32, 1, 1),
                result_shapes=[[8, lib.HEADS, lib.HEAD_DIM], [8, lib.KV_HEADS, lib.HEAD_DIM]],
            )
            if i == 1:
                # Global DSpark layer -> Split-4 Q-Shared Paged Q8 (full 256K!)
                part, st = v5.K_DSPARK_PAGED_GLOB_V5_SPLIT4(
                    q_blk, k_blk, qkv, ds_kv_glob_q8, ds_kv_glob_sc, ds_page_table, nk_l[1], nv_l[1], ctx_pos, c_len,
                    threads_per_grid=(24 * 128, 2, 4), threads_per_thread_group=(128, 1, 1),
                    result_shapes=[[8, 24, 4, 128], [8, 24, 4, 2]],
                )
                att = v5.K_DSPARK_PAGED_GLOB_V5_REDUCE4(
                    part, st,
                    threads_per_grid=(24 * 128, 8, 1), threads_per_thread_group=(128, 1, 1),
                    result_shapes=[[8, lib.Q_DIM]],
                )
            else:
                lslot = 0 if i == 0 else 1
                att = v4.K_DSPARK_ATTN_V4_EXT(
                    q_blk, k_blk, qkv, ds_kv_swa, nk_l[i], nv_l[i], ctx_pos, c_len, lslot, lyr.kv_cap, lyr.window,
                    threads_per_grid=(24 * 128, 8, 1), threads_per_thread_group=(128, 1, 1),
                    result_shapes=[[8, lib.Q_DIM]],
                )
            att_out = v3.K_Q4_LIN_M4X2(
                att, lyr.o_proj.w_q, lyr.o_proj.scales, lyr.o_proj.biases, lib.HIDDEN, lib.Q_DIM,
                threads_per_grid=(((lib.HIDDEN + 3) // 4) * 128, 2, 1), threads_per_thread_group=(128, 1, 1),
                result_shapes=[[8, lib.HIDDEN]],
            )
            summed2 = att_out.float() + res1.float()
            ff_in = lib.rms_norm(summed2, lyr.post_attn_norm_w).to(torch.float16)
            mlp_mid = v3.K_Q4_GU_SILU_M4X2(
                ff_in, lyr.gate_proj.w_q, lyr.gate_proj.scales, lyr.gate_proj.biases,
                lyr.up_proj.w_q, lyr.up_proj.scales, lyr.up_proj.biases, 9216, lib.HIDDEN,
                threads_per_grid=(((9216 + 3) // 4) * 128, 2, 1), threads_per_thread_group=(128, 1, 1),
                result_shapes=[[8, 9216]],
            )
            x = v3.K_Q4_LIN_M4X2(
                mlp_mid, lyr.down_proj.w_q, lyr.down_proj.scales, lyr.down_proj.biases, lib.HIDDEN, 9216,
                threads_per_grid=(((lib.HIDDEN + 3) // 4) * 128, 2, 1), threads_per_thread_group=(128, 1, 1),
                result_shapes=[[8, lib.HIDDEN]],
            )
            res = summed2.to(torch.float16)

        assert res is not None
        h_block = lib.rms_norm(x.float() + res.float(), self.core.final_norm_w)[1 : 1 + n_draft].to(torch.float16).contiguous()
        gx = (lib.UNPADDED_VOCAB + 15) // 16
        base_logits = stg_v4.Q4_HEAD_BATCH[n_draft](
            h_block, self.core.draft_head.w_q, self.core.draft_head.scales, self.core.draft_head.biases,
            lib.UNPADDED_VOCAB, lib.HIDDEN,
            threads_per_grid=(gx * 256, 1, 1), threads_per_thread_group=(256, 1, 1),
            result_shapes=[[n_draft, lib.UNPADDED_VOCAB]],
        )
        ctx_in = torch.cat([h_block, last_feat.expand(n_draft, -1)], dim=-1).float()
        ctx_proj = torch.matmul(ctx_in, self.core.rnn_w_ctx_t) + self.core.rnn_bias
        state = torch.zeros(1, 256, dtype=torch.float32)
        last_tok = anchor_id
        proposed = []
        nb = (lib.UNPADDED_VOCAB + 63) // 64
        for step in range(n_draft):
            prev = F.embedding(last_tok.to(torch.int64), self.core.markov_w1).float()
            gates = torch.matmul(torch.cat([state, prev], dim=-1), self.core.rnn_w_state_t) + ctx_proj[step : step + 1]
            keep = torch.sigmoid(gates[:, :256])
            upd = torch.tanh(gates[:, 256:512])
            lat = torch.tanh(gates[:, 512:768]).to(torch.float16)
            state = keep * state + (1.0 - keep) * upd
            pv, pi = v3.K_Q4_MARKOV_P1(
                lat, self.core.folded_markov.w_q, self.core.folded_markov.scales, self.core.folded_markov.biases,
                base_logits, self.core.folded_bias, lib.UNPADDED_VOCAB, step,
                threads_per_grid=(nb * 128, 1, 1), threads_per_thread_group=(128, 1, 1),
                result_shapes=[[nb], [nb]],
            )
            next_tok = v3.K_Q4_MARKOV_P2(
                pv, pi, nb, threads_per_grid=(256, 1, 1), threads_per_thread_group=(256, 1, 1),
                result_shapes=[[1]],
            )
            proposed.append(next_tok)
            last_tok = next_tok
        return torch.cat(proposed, dim=0), torch.stack(nk_l, dim=0), torch.stack(nv_l, dim=0)
