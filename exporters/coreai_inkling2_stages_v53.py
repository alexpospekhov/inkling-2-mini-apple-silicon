#!/usr/bin/env python3
"""Turbo V5.3 (M3 Max apple9 Max-Silicon) Stateless Static-8192 Stage Modules (`L=1024`/`512` Prefill!).

Upgrades over Turbo V5.2 (`E-044a..c`, M3 Max apple9, CoreAI 1.0 GA 27.3):
  - Exact uint8_t Q8 HMMA (`K_Q8_HMMA_EXACT_U8_V53`, 94.82 dB, 0 router flips, 9.55+ TFLOPS)
  - Counting-Sort BM=32 Dynamic Work-Queue MoE (`NVFP4 v2` 99.06 dB / 1.69x, `MXFP8 v2` 98.24 dB / 2.12x,
    0 overflow on real max=571 skew!)
  - GQA-3 Shared-KV Global & SWA FlashAttention-2 (`F32 QK` 61.4+ dB + `H16PV` fma, 2 barriers/tile SWA)
  - 4x Bit-Exact 1-Pass 2D-Parallel Halo ShortConv/Epilogue kernels (`maxAbs=0.0`, 3.7x-10x faster!)
  - Fused FP16 `LoopMsgGate` (`2.93x` faster/tok vs V5.2 L=256, 72.32 dB)
  - Fast Q4 HMMA `DSpark ingest` (`< 1 ms` at L=1024)
  - 100% untouched V5.2 `decode` / `verify4` / `verify16` paths (0 decode regression!)
"""
from __future__ import annotations

import torch
import torch.nn as nn
from safetensors import safe_open

import coreai_inkling2_fused_kernels as fk
import coreai_inkling2_lib as lib
import coreai_inkling2_stages as stg_v3
import coreai_inkling2_stages_v4 as stg_v4
import coreai_inkling2_stages_v5 as stg_v5
import coreai_inkling2_stages_v52 as stg_v52
import coreai_inkling2_turbo_v3 as v3
import coreai_inkling2_turbo_v4 as v4
import coreai_inkling2_v5_kernels as v5
import coreai_inkling2_v52_kernels as v52
import coreai_inkling2_v53_attn as v53a
import coreai_inkling2_v53_dense_moe as v53dm

ALL_V53_KERNELS = (
    stg_v52.ALL_V52_KERNELS
    + v53dm.ALL_TURBO_V53_DENSE_MOE_KERNELS
    + v53a.ALL_TURBO_V53_ATTN_KERNELS
)
V53_GLOBAL_CAP = stg_v52.V52_GLOBAL_CAP
V53_MAX_PAGES = stg_v52.V52_MAX_PAGES


def _q8_v53(mod: lib.Q8AffineLinear, inp: torch.Tensor) -> torch.Tensor:
    L = inp.shape[0]
    if L >= 64:
        gx = (mod.n_out + 63) // 64
        gy = (L + 31) // 32
        return v53dm.K_Q8_HMMA_EXACT_U8_V53(
            inp, mod.w_q, mod.scales, mod.biases, L, mod.n_out, mod.k_in,
            threads_per_grid=(gx * 128, gy, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[L, mod.n_out]],
        )
    return stg_v4._q8_v4(mod, inp)


def _loop_msg_gate_prefill_v53(
    inp: torch.Tensor,      # [G, L, 2304] f32
    msg: torch.Tensor,      # [G, L, 2304] f32
    use_msg: torch.Tensor,  # [1] f32
    down_w: torch.Tensor,   # [G, 64, 4608] f16
    fg_w: torch.Tensor,     # [G, 2304, 128] f16
    norm_w: torch.Tensor,   # [G, 2304] f32
) -> torch.Tensor:
    G, L = inp.shape[0], inp.shape[1]
    cat16 = v53dm.K_LOOP_PRE_V53(
        inp, msg,
        threads_per_grid=(L * 256, G, 1), threads_per_thread_group=(256, 1, 1),
        result_shapes=[[G, L, 4608]],
    )
    h32 = torch.bmm(cat16.float(), down_w.float().transpose(1, 2))
    df32 = torch.bmm(h32, fg_w[:, :, :64].float().transpose(1, 2))
    dg32 = torch.bmm(h32, fg_w[:, :, 64:].float().transpose(1, 2))
    return v53dm.K_LOOP_POST_V53(
        inp, msg, df32, dg32, use_msg, norm_w,
        threads_per_grid=(L * 256, G, 1), threads_per_thread_group=(256, 1, 1),
        result_shapes=[[G, L, lib.HIDDEN]],
    )


def _run_decoder_layer_v53(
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
    if L < 64:
        # Guarantee 100% BIT-EXACT V5.2 decode / verify4 / verify16 (ZERO decode regression!)
        return stg_v52._run_decoder_layer_v52(
            lyr, hidden, blocks, pos, messages_4, use_messages,
            kv_swa, kv_glob_q8, kv_glob_sc, kv_mm, kv_mm_sc, page_table, quest_cfg,
            lyr_swa_slot, c_k_in, c_v_in, c_a_in, c_m_in,
        )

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
        qkv_in = _loop_msg_gate_prefill_v53(
            inp3, messages_4[0:3], use_messages, lyr.qkv_down_w, lyr.qkv_fg_w, lyr.qkv_norm_w
        ).to(torch.float16)
        q_in, k_in, v_in = qkv_in[0], qkv_in[1], qkv_in[2]
    elif lyr.is_sliding:
        n_in = lib.rms_norm(ro[:, 0, :], lyr.input_norm_w).to(torch.float16)
        q_in = k_in = v_in = n_in
    else:
        q_in = lib.rms_norm(ro[:, 0, :], lyr.q_norm_w).to(torch.float16)
        k_in = lib.rms_norm(ro[:, 1, :], lyr.k_norm_w).to(torch.float16)
        v_in = lib.rms_norm(ro[:, 2, :], lyr.v_norm_w).to(torch.float16)

    qrg = _q8_v53(lyr.qrg_proj, q_in)
    sinks = torch.matmul(q_in, lyr.sink_w.T)
    k_raw = _q8_v53(lyr.k_proj, k_in)
    v_raw = _q8_v53(lyr.v_proj, v_in)

    n_tb = (L + 31) // 32
    if lyr.is_sliding:
        k_new, v_new = v53dm.K_KV_SCONV_2D_V53(
            k_raw, v_raw, c_k_in, c_v_in, lyr.k_sconv.taps, lyr.v_sconv.taps, L,
            threads_per_grid=(16 * 32, n_tb, 1), threads_per_thread_group=(32, 1, 1),
            result_shapes=[[lib.KV_HEADS, L, lib.HEAD_DIM], [lib.KV_HEADS, L, lib.HEAD_DIM]],
        )
    else:
        dyn_k = torch.matmul(k_in.float(), lyr.k_sconv.weight_proj_w.T).reshape(L, lib.KV_HEADS, 4).contiguous()
        pk_k = v53dm.K_DYN_SCONV_2D_V53(
            k_raw, c_k_in, lyr.k_sconv.static_w_flat, dyn_k, L,
            threads_per_grid=(8 * 128, n_tb, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[L, lib.KV_DIM]],
        )
        dyn_v = torch.matmul(v_in.float(), lyr.v_sconv.weight_proj_w.T).reshape(L, lib.KV_HEADS, 4).contiguous()
        pk_v = v53dm.K_DYN_SCONV_2D_V53(
            v_raw, c_v_in, lyr.v_sconv.static_w_flat, dyn_v, L,
            threads_per_grid=(8 * 128, n_tb, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[L, lib.KV_DIM]],
        )
        k_new = fk.K_KV_PREP(
            pk_k, 0, threads_per_grid=(8 * 32, L, 1), threads_per_thread_group=(32, 1, 1),
            result_shapes=[[lib.KV_HEADS, L, lib.HEAD_DIM]],
        )
        v_new = fk.K_KV_PREP(
            pk_v, 1, threads_per_grid=(8 * 32, L, 1), threads_per_thread_group=(32, 1, 1),
            result_shapes=[[lib.KV_HEADS, L, lib.HEAD_DIM]],
        )

    if lyr.is_sliding:
        qp, rp = v52.K_PREP_QR_V52(
            qrg, lyr.q_scale_2d, lyr.rel_scale_2d, pos, 0,
            threads_per_grid=(24 * 32, L, 1), threads_per_thread_group=(32, 1, 1),
            result_shapes=[[24, L, lib.HEAD_DIM], [24, L, 16]],
        )
        gated = v53a.K_SWA_GQA3_V53(
            qp, rp, qrg, kv_swa, k_new, v_new, lyr.rel_proj_t, sinks, pos, lyr_swa_slot, lyr.window, lyr.kv_cap,
            threads_per_grid=((L // 32) * 384, 8, 1), threads_per_thread_group=(384, 1, 1),
            result_shapes=[[L, lib.Q_DIM]],
        )
    else:
        qp, rp = v52.K_PREP_QR_V52(
            qrg, lyr.q_scale_2d, lyr.rel_scale_2d, quest_cfg, 1,
            threads_per_grid=(24 * 32, L, 1), threads_per_thread_group=(32, 1, 1),
            result_shapes=[[24, L, lib.HEAD_DIM], [24, L, 16]],
        )
        if L >= 256 and (L % 256) == 0:
            xp, xc = v53a.K_XATTN_GQA3_V53(
                qp, kv_glob_q8, kv_glob_sc, page_table, quest_cfg,
                threads_per_grid=(8 * 256, L // 256, 1), threads_per_thread_group=(256, 1, 1),
                result_shapes=[[8, L // 256, 2048], [8, L // 256]],
            )
            gated = v53a.K_GLOB_GQA3_V53(
                qp, rp, qrg, kv_glob_q8, kv_glob_sc, page_table, xp, xc, k_new, v_new, lyr.rel_proj_t, sinks, quest_cfg,
                threads_per_grid=((L // 32) * 384, 8, 1), threads_per_thread_group=(384, 1, 1),
                result_shapes=[[L, lib.Q_DIM]],
            )
        else:
            xp, xc = v52.K_XATTN_SEL_V52(
                qp, kv_glob_q8, kv_glob_sc, page_table, quest_cfg,
                threads_per_grid=(24 * 256, L // 64, 1), threads_per_thread_group=(256, 1, 1),
                result_shapes=[[24, L // 64, 2048], [24, L // 64]],
            )
            gated = v52.K_GLOB_HMMA_V52(
                qp, rp, qrg, kv_glob_q8, kv_glob_sc, page_table, xp, xc, k_new, v_new, lyr.rel_proj_t, sinks, quest_cfg,
                threads_per_grid=(24 * 256, L // 64, 1), threads_per_thread_group=(256, 1, 1),
                result_shapes=[[L, lib.Q_DIM]],
            )

    attn_out = _q8_v53(lyr.o_proj, gated)

    if lyr.is_block_boundary:
        new_blk = lib.unweighted_rms_norm(h_f32).unsqueeze(0)
        out_blocks = new_blk if blocks is None else torch.cat([blocks, new_blk], dim=0)
    else:
        assert blocks is not None
        out_blocks = blocks

    residual = v53dm.K_ATTN_EPI_2D_V53(
        attn_out, hidden, c_a_in, lyr.attn_sconv.taps, L, 1 if lyr.is_block_boundary else 0,
        threads_per_grid=(18 * 128, n_tb, 1), threads_per_thread_group=(128, 1, 1),
        result_shapes=[[L, lib.HIDDEN]],
    )

    mlp_base = fk.K_DEPTH_READOUT(
        out_blocks, residual, lyr.mlp_res_q, out_blocks.shape[0],
        threads_per_grid=(256, L, 1), threads_per_thread_group=(256, 1, 1),
        result_shapes=[[L, 1, lib.HIDDEN]],
    )[:, 0, :]
    if lyr.is_loop:
        assert messages_4 is not None and use_messages is not None
        mlp_in_f32 = _loop_msg_gate_prefill_v53(
            mlp_base.unsqueeze(0), messages_4[3:4], use_messages, lyr.mlp_down_w, lyr.mlp_fg_w, lyr.mlp_norm_w
        )[0]
    else:
        mlp_in_f32 = lib.rms_norm(mlp_base, lyr.post_attn_norm_w)
    mlp_in_f16 = mlp_in_f32.to(torch.float16)

    # FP32 Router Firewall (0 router flips!)
    rt = fk.K_ROUTER_TOP8(
        torch.matmul(mlp_in_f32, lyr.router_w.T), lyr.router_bias,
        threads_per_grid=(32, L, 1), threads_per_thread_group=(32, 1, 1),
        result_shapes=[[L, 16]],
    )
    routes = L * lib.TOP_K
    exp_flat = rt[:, :lib.TOP_K].to(torch.int32).reshape(routes)
    r_weights = rt[:, lib.TOP_K:]
    max_tiles = (routes // 32) + 128

    sr, te, to, tl = v53dm.K_MOE_SORT_32_V53(
        exp_flat, routes, max_tiles,
        threads_per_grid=(128, 1, 1), threads_per_thread_group=(128, 1, 1),
        result_shapes=[[routes], [max_tiles], [max_tiles], [max_tiles]],
    )
    if lyr.is_mxfp8:
        mid = v53dm.K_MXFP8_GU_V53(
            mlp_in_f16, lyr.moe_w_gu, lyr.moe_s_gu, sr, te, to, tl, routes,
            threads_per_grid=(max_tiles * 128, 36, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[routes, lib.INTERMEDIATE]],
        )
        down = v53dm.K_MXFP8_DN_V53(
            mid, lyr.moe_w_d, lyr.moe_s_d, sr, te, to, tl, routes,
            threads_per_grid=(max_tiles * 128, 36, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[routes, lib.HIDDEN]],
        )
    else:
        mid = v53dm.K_NVFP4_GU_V53(
            mlp_in_f16, lyr.moe_w_gu, lyr.moe_s_gu, lyr.moe_gs_g, lyr.moe_gs_u, sr, te, to, tl, routes,
            threads_per_grid=(max_tiles * 128, 36, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[routes, lib.INTERMEDIATE]],
        )
        down = v53dm.K_NVFP4_DN_V53(
            mid, lyr.moe_w_d, lyr.moe_s_d, lyr.moe_gs_d, sr, te, to, tl, routes,
            threads_per_grid=(max_tiles * 128, 36, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[routes, lib.HIDDEN]],
        )

    out_h, moe_raw = v53dm.K_MOE_EPI_2D_V53(
        down, r_weights, residual, c_m_in, lyr.mlp_sconv.taps, L,
        threads_per_grid=(18 * 128, n_tb, 1), threads_per_thread_group=(128, 1, 1),
        result_shapes=[[L, lib.HIDDEN], [L, lib.HIDDEN]],
    )
    return out_h, out_blocks, k_new, v_new, k_raw[-3:, :], v_raw[-3:, :], attn_out[-3:, :], moe_raw[-3:, :]


class Inkling2Stage0V53Core(stg_v52.Inkling2Stage0V52Core):
    def forward(self, hidden, pos, kv_swa, kv_glob_q8, kv_glob_sc, kv_mm, kv_mm_sc, page_table, quest_cfg, conv_kv, conv_hm):
        blocks = None; tap_5 = hidden
        nk_l, nv_l, rk_l, rv_l, ra_l, rm_l = [], [], [], [], [], []
        for idx, lyr in enumerate(self.layers):
            if idx == 5: tap_5 = hidden
            hidden, blocks, kn, vn, kr, vr, ra, rm = _run_decoder_layer_v53(
                lyr, hidden, blocks, pos, None, None,
                kv_swa, kv_glob_q8, kv_glob_sc, kv_mm, kv_mm_sc, page_table, quest_cfg,
                idx if idx < 5 else 0, conv_kv[idx, 0], conv_kv[idx, 1], conv_hm[idx, 0], conv_hm[idx, 1],
            )
            nk_l.append(kn); nv_l.append(vn); rk_l.append(kr); rv_l.append(vr); ra_l.append(ra); rm_l.append(rm)
        assert blocks is not None
        new_k, new_v, raw_kv, raw_hm = stg_v4._pack_stage_outputs(nk_l, nv_l, rk_l, rv_l, ra_l, rm_l)
        return hidden, blocks, tap_5, new_k, new_v, raw_kv, raw_hm


class Inkling2Stage1V53Core(stg_v52.Inkling2Stage1V52Core):
    def forward(self, hidden, blocks, pos, msgs, use_msg, kv_swa, kv_glob_q8, kv_glob_sc, kv_mm, kv_mm_sc, page_table, quest_cfg, conv_kv, conv_hm):
        tap_before_l11 = hidden
        nk_l, nv_l, rk_l, rv_l, ra_l, rm_l = [], [], [], [], [], []
        for idx, lyr in enumerate(self.layers):
            if idx == 5: tap_before_l11 = hidden
            hidden, blocks, kn, vn, kr, vr, ra, rm = _run_decoder_layer_v53(
                lyr, hidden, blocks, pos, msgs[idx], use_msg,
                kv_swa, kv_glob_q8, kv_glob_sc, kv_mm, kv_mm_sc, page_table, quest_cfg,
                idx if idx < 5 else 0, conv_kv[idx, 0], conv_kv[idx, 1], conv_hm[idx, 0], conv_hm[idx, 1],
            )
            nk_l.append(kn); nv_l.append(vn); rk_l.append(kr); rv_l.append(vr); ra_l.append(ra); rm_l.append(rm)
        new_k, new_v, raw_kv, raw_hm = stg_v4._pack_stage_outputs(nk_l, nv_l, rk_l, rv_l, ra_l, rm_l)
        return hidden, blocks, tap_before_l11, new_k, new_v, raw_kv, raw_hm


class Inkling2Stage2V53Core(stg_v52.Inkling2Stage2V52Core):
    def forward(self, hidden, blocks, pos, msgs, use_msg, kv_swa, kv_glob_q8, kv_glob_sc, kv_mm, kv_mm_sc, page_table, quest_cfg, conv_kv, conv_hm):
        L = hidden.shape[0]; tap_before_l17 = hidden
        nk_l, nv_l, rk_l, rv_l, ra_l, rm_l = [], [], [], [], [], []
        for idx, lyr in enumerate(self.layers):
            if idx == 5: tap_before_l17 = hidden
            hidden, blocks, kn, vn, kr, vr, ra, rm = _run_decoder_layer_v53(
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


class Inkling2Stage3V53Core(stg_v52.Inkling2Stage3V52Core):
    def forward(self, hidden, blocks, pos, kv_swa, kv_glob_q8, kv_glob_sc, kv_mm, kv_mm_sc, page_table, quest_cfg, conv_kv, conv_hm):
        L = hidden.shape[0]
        nk_l, nv_l, rk_l, rv_l, ra_l, rm_l = [], [], [], [], [], []
        for idx, lyr in enumerate(self.layers):
            hidden, blocks, kn, vn, kr, vr, ra, rm = _run_decoder_layer_v53(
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
            logits = hk(head_in, self.head_w, self.head_s, self.head_b, lib.UNPADDED_VOCAB, lib.HIDDEN, threads_per_grid=(gx * 128, 1, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[l_out, lib.UNPADDED_VOCAB]])
        elif l_out in stg_v4.Q8_HEAD_BATCH:
            gx = (lib.UNPADDED_VOCAB + 7) // 8
            logits = stg_v4.Q8_HEAD_BATCH[l_out](head_in, self.head_w, self.head_s, self.head_b, lib.UNPADDED_VOCAB, lib.HIDDEN, threads_per_grid=(gx * 128, 1, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[l_out, lib.UNPADDED_VOCAB]])
        else:
            gx = (lib.UNPADDED_VOCAB + 7) // 8
            logits = lib.K_Q8_HEAD_SOFTCAP(head_in, self.head_w, self.head_s, self.head_b, lib.UNPADDED_VOCAB, lib.HIDDEN, threads_per_grid=(gx * 128, l_out, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[l_out, lib.UNPADDED_VOCAB]])
        new_k, new_v, raw_kv, raw_hm = stg_v4._pack_stage_outputs(nk_l, nv_l, rk_l, rv_l, ra_l, rm_l)
        return logits, tap_48, new_k, new_v, raw_kv, raw_hm


class Inkling2DSparkV53Core(stg_v52.Inkling2DSparkV52Core):
    """Stateless DSpark V5.3 with fast Q4 HMMA `ingest_512`/`ingest_1024` (`< 1 ms`!)."""
    def _project_ctx_kv(self, lyr: stg_v3.DSparkCoreLayer, ctx: torch.Tensor, ctx_pos: torch.Tensor, seq_off: torch.Tensor):
        c_len = ctx.shape[0]
        p_idx = ctx_pos + seq_off
        if c_len >= 64:
            gx = (lyr.kv_ctx_proj.n_out + 63) // 64
            gy = (c_len + 31) // 32
            kv_raw = v53dm.K_Q4_HMMA_EXACT_U4_V53(
                ctx, lyr.kv_ctx_proj.w_q, lyr.kv_ctx_proj.scales, lyr.kv_ctx_proj.biases,
                c_len, lyr.kv_ctx_proj.n_out, lyr.kv_ctx_proj.k_in,
                threads_per_grid=(gx * 128, gy, 1), threads_per_thread_group=(128, 1, 1),
                result_shapes=[[c_len, lyr.kv_ctx_proj.n_out]],
            )
        else:
            kv_raw = lyr.kv_ctx_proj(ctx)
        k_raw = kv_raw[:, :lib.KV_DIM].reshape(c_len, lib.KV_HEADS, lib.HEAD_DIM)
        k_n = lib.rms_norm(k_raw, lyr.k_norm_ctx_w)
        k_new = stg_v3._apply_dspark_rope(k_n, p_idx.float(), self.core.inv_freq).transpose(0, 1).contiguous()
        v_new = kv_raw[:, lib.KV_DIM:].reshape(c_len, lib.KV_HEADS, lib.HEAD_DIM).transpose(0, 1).contiguous()
        return k_new, v_new
