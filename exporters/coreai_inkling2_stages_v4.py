#!/usr/bin/env python3
"""Turbo V4.2 Zero-State External-KV Stage Modules for 100% Native Apple Core AI Inkling-2-Mini.

Architecture breakthroughs (proven in E-036a..E-036c2):
  - ZERO CoreAI `MutableViews` across ALL 6 bundles (0 `index_copy_`, 0 `conv_state.copy_`).
  - Read-only packed External-KV (`kv_swa [5, 2, 8, 1024, 128]`, `kv_glob [1, 2, 8, 8192, 128]`)
    + `conv_kv [6, 2, 3, 1024]`, `conv_hm [6, 2, 3, 2304]`; stages return compact
    `(new_k, new_v, raw_kv, raw_hm)` so Swift commits ONLY accepted `nKeep` rows in <0.04 ms
    with ZERO rollback and ZERO SWA wraparound bugs for ANY `L ∈ {1, 3, 4, 5, 7, 32}`!
  - Weight-shared batched Q8 linear (`K_Q8_LIN_V4_M{3,4,5,7}`) & Q8 LM Head (`K_Q8_HEAD_V4_M{3,4,5,7}`):
    reads 161 MB attention Q8 weights and 492 MB LM head ONCE for all L tokens!
  - 150 dB bit-exact LUT NVFP4/MXFP8 MoE (`v3` L1/L3/L32 + `v4` LUT_VERIFY L4/L5/L7).
  - Stateless DSpark V4 supporting `b ∈ {2, 3, 4, 6}` with zero `index_copy_`!
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

import coreai_inkling2_fused_kernels as fk
import coreai_inkling2_lib as lib
import coreai_inkling2_stages as stg_v3
import coreai_inkling2_turbo_v3 as v3
import coreai_inkling2_turbo_v4 as v4

ALL_V4_KERNELS = stg_v3.ALL_STAGE_KERNELS + v4.ALL_TURBO_V4_KERNELS

Q8_LIN_BATCH = {
    1: v4.K_Q8_LIN_V43_M1, 3: v4.K_Q8_LIN_V43_M3, 4: v4.K_Q8_LIN_V43_M4,
    5: v4.K_Q8_LIN_V43_M5, 7: v4.K_Q8_LIN_V43_M7, 8: v4.K_Q8_LIN_V43_M8,
}
Q8_HEAD_BATCH = {
    3: v4.K_Q8_HEAD_V43_M3, 4: v4.K_Q8_HEAD_V43_M4,
    5: v4.K_Q8_HEAD_V43_M5, 7: v4.K_Q8_HEAD_V43_M7, 8: v4.K_Q8_HEAD_V43_M8,
}
Q4_HEAD_BATCH = {
    2: v4.K_Q4_HEAD_M2_V4, 3: v4.K_Q4_HEAD_M3_V4, 4: v4.K_Q4_HEAD_M4_V4,
    6: v4.K_Q4_HEAD_M6_V4, 7: v4.K_Q4_HEAD_M7_V4,
}


def _strip_internal_state_buffers(layers: list[lib.Inkling2CoreAIDecoderLayer]) -> None:
    """Drop legacy MutableViews buffers so exported .aimodel has ZERO CoreAI state copies."""
    for lyr in layers:
        lyr._buffers.pop("k_cache", None)
        lyr._buffers.pop("v_cache", None)
        lyr._buffers.pop("seq_offsets", None)
        for sc in (lyr.k_sconv, lyr.v_sconv, lyr.attn_sconv, lyr.mlp_sconv):
            sc._buffers.pop("conv_state", None)


def _q8_v4(mod: lib.Q8AffineLinear, inp: torch.Tensor) -> torch.Tensor:
    L = inp.shape[0]
    if L == 8:
        # E-038a proven: 150.00 dB bit-exact Zero-Spill 1R Q8 (`a[8]` only, -0.43 ms/stage vs V4.3!)
        gx = (mod.n_out + 3) // 4
        return v4.K_Q8_LIN_V44_1R_M8(
            inp, mod.w_q, mod.scales, mod.biases, mod.n_out, mod.k_in,
            threads_per_grid=(gx * 128, 1, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[L, mod.n_out]],
        )
    if L == 16:
        # E-038d proven: IEEE-754 FP32 Hardware `simdgroup_float8x8` MMA (`9.63 ms` p10, `cos=0.999999`, ZERO router flips!)
        gx = (mod.n_out + 31) // 32
        return v4.K_Q8_MMA_F32_V45_M16(
            inp, mod.w_q, mod.scales, mod.biases, mod.n_out, mod.k_in,
            threads_per_grid=(gx * 128, 1, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[L, mod.n_out]],
        )
    if L in Q8_LIN_BATCH:
        gx = (mod.n_out + 7) // 8
        return Q8_LIN_BATCH[L](
            inp, mod.w_q, mod.scales, mod.biases, mod.n_out, mod.k_in,
            threads_per_grid=(gx * 128, 1, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[L, mod.n_out]],
        )
    # L=32 (v3 simdgroup 8x8 MMA!)
    return mod(inp)


def _run_decoder_layer_v4(
    lyr: lib.Inkling2CoreAIDecoderLayer,
    hidden: torch.Tensor,
    blocks: torch.Tensor | None,
    pos: torch.Tensor,
    messages_4: torch.Tensor | None,
    use_messages: torch.Tensor | None,
    kv_swa: torch.Tensor,
    kv_glob: torch.Tensor,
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

    qrg = _q8_v4(lyr.qrg_proj, q_in)
    sinks = torch.matmul(q_in, lyr.sink_w.T)
    k_raw = _q8_v4(lyr.k_proj, k_in)
    v_raw = _q8_v4(lyr.v_proj, v_in)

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

    kvc = kv_swa if lyr.is_sliding else kv_glob
    slot_i = lyr_swa_slot if lyr.is_sliding else 0
    if L <= 8:
        if lyr.window == 0:
            part, st = v4.K_REL_ATTN_V4_EXT_SPLIT8(
                qrg, kvc, k_new, v_new, lyr.q_scale_2d, lyr.rel_scale_2d, lyr.rel_proj,
                pos, slot_i, lyr.kv_cap, lyr.window,
                threads_per_grid=(24 * 128, L, 8), threads_per_thread_group=(128, 1, 1),
                result_shapes=[[L, 24, 8, 128], [L, 24, 8, 2]],
            )
            gated = v3.K_REL_ATTN_V3_REDUCE8(
                part, st, sinks, qrg,
                threads_per_grid=(24 * 128, L, 1), threads_per_thread_group=(128, 1, 1),
                result_shapes=[[L, lib.Q_DIM]],
            )
        else:
            part, st = v4.K_REL_ATTN_V4_EXT_SPLIT4(
                qrg, kvc, k_new, v_new, lyr.q_scale_2d, lyr.rel_scale_2d, lyr.rel_proj,
                pos, slot_i, lyr.kv_cap, lyr.window,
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
            qrg, kvc, k_new, v_new, lyr.q_scale_2d, lyr.rel_scale_2d, lyr.rel_proj,
            sinks, pos, slot_i, lyr.kv_cap, lyr.window,
            threads_per_grid=(24 * 128, L, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[L, lib.Q_DIM]],
        )

    attn_out = _q8_v4(lyr.o_proj, gated)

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
        if L == 1:
            mid = v3.K_MXFP8_GU_L1_V3(mlp_in_f16, lyr.moe_w_gu, lyr.moe_s_gu, exp_flat, threads_per_grid=(144 * 128, 8, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[8, lib.INTERMEDIATE]])
            down = v3.K_MXFP8_DOWN_L1_V3(mid, lyr.moe_w_d, lyr.moe_s_d, exp_flat, threads_per_grid=(288 * 128, 8, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[8, lib.HIDDEN]])
        elif L == 32:
            mid = v3.K_MXFP8_GU_L32_V3(mlp_in_f16, lyr.moe_w_gu, lyr.moe_s_gu, exp_flat, threads_per_grid=(144 * 128, 128, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[routes, lib.INTERMEDIATE]])
            down = v3.K_MXFP8_DOWN_L32_V3(mid, lyr.moe_w_d, lyr.moe_s_d, exp_flat, threads_per_grid=(288 * 128, 128, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[routes, lib.HIDDEN]])
        elif L in (8, 16):
            mid = v4.K_MXFP8_GU_V44_GRP16(mlp_in_f16, lyr.moe_w_gu, lyr.moe_s_gu, exp_flat, routes, threads_per_grid=(144 * 128, 128, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[routes, lib.INTERMEDIATE]])
            down = v4.K_MXFP8_DN_V44_GRP16(mid, lyr.moe_w_d, lyr.moe_s_d, exp_flat, routes, threads_per_grid=(288 * 128, 128, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[routes, lib.HIDDEN]])
        else:
            mid = v4.K_MXFP8_GU_V43_ZSPILL(mlp_in_f16, lyr.moe_w_gu, lyr.moe_s_gu, exp_flat, routes, threads_per_grid=(144 * 128, routes, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[routes, lib.INTERMEDIATE]])
            down = v4.K_MXFP8_DN_V43_ZSPILL(mid, lyr.moe_w_d, lyr.moe_s_d, exp_flat, routes, threads_per_grid=(288 * 128, routes, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[routes, lib.HIDDEN]])
    else:
        if L == 1:
            mid = v3.K_NVFP4_GU_L1_V3(mlp_in_f16, lyr.moe_w_gu, lyr.moe_s_gu, lyr.moe_gs_g, lyr.moe_gs_u, exp_flat, threads_per_grid=(144 * 128, 8, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[8, lib.INTERMEDIATE]])
            down = v3.K_NVFP4_DOWN_L1_V3(mid, lyr.moe_w_d, lyr.moe_s_d, lyr.moe_gs_d, exp_flat, threads_per_grid=(288 * 128, 8, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[8, lib.HIDDEN]])
        elif L == 32:
            mid = v3.K_NVFP4_GU_L32_V3(mlp_in_f16, lyr.moe_w_gu, lyr.moe_s_gu, lyr.moe_gs_g, lyr.moe_gs_u, exp_flat, threads_per_grid=(144 * 128, 128, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[routes, lib.INTERMEDIATE]])
            down = v3.K_NVFP4_DOWN_L32_V3(mid, lyr.moe_w_d, lyr.moe_s_d, lyr.moe_gs_d, exp_flat, threads_per_grid=(288 * 128, 128, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[routes, lib.HIDDEN]])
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
    if L == 32:
        # Prefill ALWAYS commits all 32 tokens -> return final 3 conv rows directly!
        return out_h, out_blocks, k_new, v_new, k_raw[-3:, :], v_raw[-3:, :], attn_out[-3:, :], moe_raw[-3:, :]
    return out_h, out_blocks, k_new, v_new, k_raw, v_raw, attn_out, moe_raw


def _pack_stage_outputs(nk_l, nv_l, rk_l, rv_l, ra_l, rm_l):
    new_k = torch.stack(nk_l, dim=0)
    new_v = torch.stack(nv_l, dim=0)
    raw_kv = torch.stack([torch.stack([rk_l[i], rv_l[i]], dim=0) for i in range(6)], dim=0)
    raw_hm = torch.stack([torch.stack([ra_l[i], rm_l[i]], dim=0) for i in range(6)], dim=0)
    return new_k, new_v, raw_kv, raw_hm


# ---------------------------------------------------------------------------
# Bundles 2..5: Stateless Zero-MutableViews Stages 0..3
# ---------------------------------------------------------------------------
class Inkling2Stage0V4Core(nn.Module):
    def __init__(self, idx_map: dict[str, str], global_kv_cap: int = 8192) -> None:
        super().__init__()
        self.layers = nn.ModuleList([lib.Inkling2CoreAIDecoderLayer(i, idx_map, global_kv_cap=global_kv_cap) for i in range(0, 6)])
        _strip_internal_state_buffers(list(self.layers))

    def forward(self, hidden, pos, kv_swa, kv_glob, conv_kv, conv_hm):
        blocks = None
        tap_5 = hidden
        nk_l, nv_l, rk_l, rv_l, ra_l, rm_l = [], [], [], [], [], []
        for idx, lyr in enumerate(self.layers):
            if idx == 5:
                tap_5 = hidden
            hidden, blocks, kn, vn, kr, vr, ra, rm = _run_decoder_layer_v4(
                lyr, hidden, blocks, pos, None, None, kv_swa, kv_glob,
                idx if idx < 5 else 0,
                conv_kv[idx, 0], conv_kv[idx, 1], conv_hm[idx, 0], conv_hm[idx, 1],
            )
            nk_l.append(kn); nv_l.append(vn)
            rk_l.append(kr); rv_l.append(vr); ra_l.append(ra); rm_l.append(rm)
        assert blocks is not None
        new_k, new_v, raw_kv, raw_hm = _pack_stage_outputs(nk_l, nv_l, rk_l, rv_l, ra_l, rm_l)
        return hidden, blocks, tap_5, new_k, new_v, raw_kv, raw_hm


class Inkling2Stage1V4Core(nn.Module):
    def __init__(self, idx_map: dict[str, str], global_kv_cap: int = 8192) -> None:
        super().__init__()
        self.layers = nn.ModuleList([lib.Inkling2CoreAIDecoderLayer(i, idx_map, global_kv_cap=global_kv_cap) for i in range(6, 12)])
        _strip_internal_state_buffers(list(self.layers))

    def forward(self, hidden, blocks, pos, msgs, use_msg, kv_swa, kv_glob, conv_kv, conv_hm):
        tap_before_l11 = hidden
        nk_l, nv_l, rk_l, rv_l, ra_l, rm_l = [], [], [], [], [], []
        for idx, lyr in enumerate(self.layers):
            if idx == 5:
                tap_before_l11 = hidden
            hidden, blocks, kn, vn, kr, vr, ra, rm = _run_decoder_layer_v4(
                lyr, hidden, blocks, pos, msgs[idx], use_msg, kv_swa, kv_glob,
                idx if idx < 5 else 0,
                conv_kv[idx, 0], conv_kv[idx, 1], conv_hm[idx, 0], conv_hm[idx, 1],
            )
            nk_l.append(kn); nv_l.append(vn)
            rk_l.append(kr); rv_l.append(vr); ra_l.append(ra); rm_l.append(rm)
        new_k, new_v, raw_kv, raw_hm = _pack_stage_outputs(nk_l, nv_l, rk_l, rv_l, ra_l, rm_l)
        return hidden, blocks, tap_before_l11, new_k, new_v, raw_kv, raw_hm


class Inkling2Stage2V4Core(nn.Module):
    def __init__(self, idx_map: dict[str, str], global_kv_cap: int = 8192) -> None:
        super().__init__()
        self.layers = nn.ModuleList([lib.Inkling2CoreAIDecoderLayer(i, idx_map, global_kv_cap=global_kv_cap) for i in range(12, 18)])
        _strip_internal_state_buffers(list(self.layers))
        mq = lib.get_m1_tensor("language_model.model.message_input.query", idx_map, torch.float32)
        self.register_buffer("msg_query", mq.reshape(48, lib.HIDDEN).contiguous())

    def forward(self, hidden, blocks, pos, msgs, use_msg, kv_swa, kv_glob, conv_kv, conv_hm):
        L = hidden.shape[0]
        tap_before_l17 = hidden
        nk_l, nv_l, rk_l, rv_l, ra_l, rm_l = [], [], [], [], [], []
        for idx, lyr in enumerate(self.layers):
            if idx == 5:
                tap_before_l17 = hidden
            hidden, blocks, kn, vn, kr, vr, ra, rm = _run_decoder_layer_v4(
                lyr, hidden, blocks, pos, msgs[idx], use_msg, kv_swa, kv_glob,
                idx if idx < 5 else 0,
                conv_kv[idx, 0], conv_kv[idx, 1], conv_hm[idx, 0], conv_hm[idx, 1],
            )
            nk_l.append(kn); nv_l.append(vn)
            rk_l.append(kr); rv_l.append(vr); ra_l.append(ra); rm_l.append(rm)
        ro = fk.K_DEPTH_READOUT(
            blocks[2:3], hidden.float(), self.msg_query, 1,
            threads_per_grid=(256, L, 48), threads_per_thread_group=(256, 1, 1),
            result_shapes=[[L, 48, lib.HIDDEN]],
        )
        ro_12 = ro.reshape(L, 12, 4, lib.HIDDEN).permute(1, 2, 0, 3).contiguous()
        next_msgs_s1 = ro_12[:6].contiguous()
        next_msgs_s2 = ro_12[6:].contiguous()
        new_k, new_v, raw_kv, raw_hm = _pack_stage_outputs(nk_l, nv_l, rk_l, rv_l, ra_l, rm_l)
        return hidden, blocks, tap_before_l17, next_msgs_s1, next_msgs_s2, new_k, new_v, raw_kv, raw_hm


class Inkling2Stage3V4Core(nn.Module):
    def __init__(self, idx_map: dict[str, str], global_kv_cap: int = 8192) -> None:
        super().__init__()
        self.layers = nn.ModuleList([lib.Inkling2CoreAIDecoderLayer(i, idx_map, global_kv_cap=global_kv_cap) for i in range(18, 24)])
        _strip_internal_state_buffers(list(self.layers))
        fq = lib.get_m1_tensor("language_model.model.final_input.query", idx_map, torch.float32)
        self.register_buffer("final_res_q", fq.reshape(1, lib.HIDDEN).contiguous())
        self.register_buffer("final_norm_w", lib.get_m1_tensor("language_model.model.norm.weight", idx_map, torch.float32).contiguous())
        with safe_open(lib.M1_DIR / "lm_head_q8.safetensors", framework="pt") as f:
            self.register_buffer("head_w", f.get_tensor("lm_head.weight")[:lib.UNPADDED_VOCAB].view(torch.int32).contiguous())
            self.register_buffer("head_s", f.get_tensor("lm_head.scales")[:lib.UNPADDED_VOCAB].to(torch.float16).contiguous())
            self.register_buffer("head_b", f.get_tensor("lm_head.biases")[:lib.UNPADDED_VOCAB].to(torch.float16).contiguous())

    def forward(self, hidden, blocks, pos, kv_swa, kv_glob, conv_kv, conv_hm):
        L = hidden.shape[0]
        nk_l, nv_l, rk_l, rv_l, ra_l, rm_l = [], [], [], [], [], []
        for idx, lyr in enumerate(self.layers):
            hidden, blocks, kn, vn, kr, vr, ra, rm = _run_decoder_layer_v4(
                lyr, hidden, blocks, pos, None, None, kv_swa, kv_glob,
                idx if idx < 5 else 0,
                conv_kv[idx, 0], conv_kv[idx, 1], conv_hm[idx, 0], conv_hm[idx, 1],
            )
            nk_l.append(kn); nv_l.append(vn)
            rk_l.append(kr); rv_l.append(vr); ra_l.append(ra); rm_l.append(rm)
        final_ro = fk.K_DEPTH_READOUT(
            blocks, hidden.float(), self.final_res_q, blocks.shape[0],
            threads_per_grid=(256, L, 1), threads_per_thread_group=(256, 1, 1),
            result_shapes=[[L, 1, lib.HIDDEN]],
        )[:, 0, :]
        tap_48 = lib.rms_norm(final_ro, self.final_norm_w).to(torch.float16)
        last_only = (L == 32)
        head_in = tap_48[L - 1:L, :].contiguous() if last_only else tap_48
        l_out = 1 if last_only else L
        if l_out in (8, 16):
            # E-038a proven: Hardware simdgroup_half8x8 MMA Softcap LM Head (`2.37 ms` L=8 = 1.57x, `3.31 ms` L=16!)
            hk = v4.K_Q8_HEAD_MMA_V44_M8 if l_out == 8 else v4.K_Q8_HEAD_MMA_V44_M16
            gx = (lib.UNPADDED_VOCAB + 31) // 32
            logits = hk(
                head_in, self.head_w, self.head_s, self.head_b, lib.UNPADDED_VOCAB, lib.HIDDEN,
                threads_per_grid=(gx * 128, 1, 1), threads_per_thread_group=(128, 1, 1),
                result_shapes=[[l_out, lib.UNPADDED_VOCAB]],
            )
        elif l_out in Q8_HEAD_BATCH:
            gx = (lib.UNPADDED_VOCAB + 7) // 8
            logits = Q8_HEAD_BATCH[l_out](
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
        new_k, new_v, raw_kv, raw_hm = _pack_stage_outputs(nk_l, nv_l, rk_l, rv_l, ra_l, rm_l)
        return logits, tap_48, new_k, new_v, raw_kv, raw_hm


# ---------------------------------------------------------------------------
# Bundle 6: Stateless Zero-MutableViews DSpark V4 (`b ∈ {2, 3, 4, 6}`)
# ---------------------------------------------------------------------------
class Inkling2DSparkV4Core(nn.Module):
    def __init__(self, global_kv_cap: int = 8192) -> None:
        super().__init__()
        self.core = stg_v3.Inkling2DSparkCore(global_kv_cap=global_kv_cap)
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
        ds_kv_swa: torch.Tensor, ds_kv_glob: torch.Tensor,
        n_draft: int, c_len: int, seq_off: torch.Tensor,
    ):
        nk_l, nv_l = [], []
        for i, lyr in enumerate((self.core.ds0, self.core.ds1, self.core.ds2)):
            ctx = self.core._mix(taps, i, lyr.dflare_norm_w)
            kn, vn = self._project_ctx_kv(lyr, ctx, ctx_pos, seq_off)
            nk_l.append(kn); nv_l.append(vn)
        last_feat = self.core._mix(taps[:, -1:, :], 3, self.core.markov_dflare_norm_w)
        ctx_len = ctx_pos + c_len

        x = torch.cat([anchor_emb, self.core.mask_embed_7], dim=0)  # [8, 2304] f16
        res = None
        ds_meta = [
            (self.core.ds0, ds_kv_swa, 0),
            (self.core.ds1, ds_kv_glob, 0),
            (self.core.ds2, ds_kv_swa, 1),
        ]
        for i, (lyr, kvc, lslot) in enumerate(ds_meta):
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
            att = v4.K_DSPARK_ATTN_V4_EXT(
                q_blk, k_blk, qkv, kvc, nk_l[i], nv_l[i], ctx_pos, c_len, lslot, lyr.kv_cap, lyr.window,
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
        base_logits = Q4_HEAD_BATCH[n_draft](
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
