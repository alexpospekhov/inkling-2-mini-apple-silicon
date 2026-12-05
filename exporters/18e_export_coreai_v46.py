#!/usr/bin/env python3
"""E-047g: Export & AOT-Compile Turbo V4.6 (`artifacts/coreai_full_llm_v46/`).
Leaves `v4/`, `v5/`, `v52/`, `v53/`, `v55/` 100% UNTOUCHED!

Stacks ALL proven bit-exact/lossless GPU winners from E-047c/d:
  1. H1  (300.0 dB bit-exact): L=4 MoE deduplication (`V44_GRP16` on ALL 36 NVFP4 + 12 MXFP8 visits -> -31%..-50% on NVFP4!)
  2. H5a (300.0 dB bit-exact): Fused [8576, 2304] Q+K+V Q8 on all 10 non-loop SWA layers (0 extra bytes!)
  3. H2c + H2a + H7 (`Inkling2DFlash2.h15c.aimodelc` V4.6):
       - Fused `K_DF2_DYN_CONV_F16/RES_F32` + Fused `[6144, 2304]` QKV (-1.23 ms p50, 100% identical 5.100 tok/step!)
       - `propose_c{1..8}` returns `(draft_tokens [7], conf [1], new_k, new_v)` with 0.000 ms Chain-Rule confidence `prod(p1[0..3])`!
       - `propose3_c{1..4}` fast 3-row head + 3-step CandSel for fixed `b=3`!
       - `ingest_{1,4,16,64,256}`!
  4. Exact Q8 LM Head (`KL = 0.0000` vs V4.5!), clean `{decode, verify4, verify8, verify16, prefill32}` entrypoints!
"""
from __future__ import annotations
import argparse, gc, json, os, resource, shutil, subprocess, sys, time
from pathlib import Path

os.environ.setdefault("USE_OS_COREAI", "1")

EXPORTERS_DIR = Path(__file__).resolve().parent
ROOT = EXPORTERS_DIR.parent
sys.path.insert(0, str(EXPORTERS_DIR))

import torch
import torch.nn as nn
from coreai_torch import TorchConverter, get_decomp_table

import coreai_inkling2_lib as lib
import coreai_inkling2_fused_kernels as fk
import coreai_inkling2_stages as stg_v3
import coreai_inkling2_stages_v4 as stg_v4
import coreai_inkling2_turbo_v3 as v3
import coreai_inkling2_turbo_v4 as v4
import coreai_dflash2_v55 as df2
import coreai_v47_kernels as v47

lib.default_coreai_tmpdir()

OUT_DIR = ROOT / "artifacts" / "coreai_full_llm_v46"
V4_DIR = ROOT / "artifacts" / "coreai_full_llm_v4"
RECEIPT = ROOT / "receipts" / "phase16_e047g_v46_export.json"

STAGE_EPS_V46 = [("decode", 1), ("verify4", 4), ("verify8", 8), ("verify16", 16), ("prefill32", 32)]
GLOBAL_KV_CAP = 8192

BUNDLE_NAMES = {
    "stage0": "Inkling2_Stage0_PreLoop",
    "stage1": "Inkling2_Stage1_LoopA",
    "stage2": "Inkling2_Stage2_LoopB",
    "stage3": "Inkling2_Stage3_PostHead",
    "dflash2": "Inkling2DFlash2",
}

ALL_V46_KERNELS = list({
    k.name: k for k in (
        list(stg_v4.ALL_V4_KERNELS) + list(df2.ALL_DFLASH2_KERNELS) + list(v47.ALL_V47_KERNELS)
    )
}.values())


def dir_mb(p: Path) -> float:
    if not p.exists(): return 0.0
    if p.is_file(): return round(p.stat().st_size / 1e6, 2)
    return round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6, 2)


def aot_compile_h15c(
    aimodel: Path, out_dir: Path, stem: str, arch: str = "auto", min_deployment_version: str = "27.3"
) -> tuple[bool, float, Path | None, str]:
    return lib.aot_compile_bundle(
        aimodel, out_dir, stem, arch=arch, min_deployment_version=min_deployment_version, preferred_compute="gpu"
    )


def _prepare_v46_layers(layers: list[lib.Inkling2CoreAIDecoderLayer]) -> None:
    stg_v4._strip_internal_state_buffers(layers)
    # H5a: Fuse qrg + k + v into [8576, 2304] Q8 on the 10 non-loop SWA layers (where q_in == k_in == v_in!)
    for lyr in layers:
        if (not lyr.is_loop) and lyr.is_sliding:
            wq = torch.cat([lyr.qrg_proj.w_q, lyr.k_proj.w_q, lyr.v_proj.w_q], dim=0).contiguous()
            sc = torch.cat([lyr.qrg_proj.scales, lyr.k_proj.scales, lyr.v_proj.scales], dim=0).contiguous()
            bi = torch.cat([lyr.qrg_proj.biases, lyr.k_proj.biases, lyr.v_proj.biases], dim=0).contiguous()
            lyr.qkv_fused = lib.Q8AffineLinear(wq, sc, bi)
            # Free redundant separate copies!
            del lyr.qrg_proj, lyr.k_proj, lyr.v_proj


def _run_decoder_layer_v46(
    lyr: lib.Inkling2CoreAIDecoderLayer,
    hidden, blocks, pos, messages_4, use_messages, kv_swa, kv_glob, lyr_swa_slot: int,
    c_k_in, c_v_in, c_a_in, c_m_in,
):
    L = hidden.shape[0]
    h_f32 = hidden.float()
    if lyr.layer_idx > 0:
        n_q = lyr.attn_res_q.shape[0]
        ro = fk.K_DEPTH_READOUT(blocks, h_f32, lyr.attn_res_q, blocks.shape[0],
            threads_per_grid=(256, L, n_q), threads_per_thread_group=(256, 1, 1), result_shapes=[[L, n_q, lib.HIDDEN]])
    else:
        ro = h_f32.unsqueeze(1)

    if lyr.is_loop:
        inp3 = ro[:, 0:1, :].transpose(0, 1).expand(3, L, lib.HIDDEN).contiguous() if lyr.is_sliding else ro.transpose(0, 1).contiguous()
        msg3 = messages_4[0:3]
        h3 = fk.K_MSG_DOWN(inp3, msg3, use_messages, lyr.qkv_down_w, threads_per_grid=(16*128, L, 3), threads_per_thread_group=(128,1,1), result_shapes=[[3, L, 64]])
        qkv_in = fk.K_MSG_UP_F16(inp3, msg3, h3, use_messages, lyr.qkv_fg_w, lyr.qkv_norm_w, threads_per_grid=(256, L, 3), threads_per_thread_group=(256,1,1), result_shapes=[[3, L, lib.HIDDEN]])
        q_in, k_in, v_in = qkv_in[0], qkv_in[1], qkv_in[2]
        qrg = stg_v4._q8_v4(lyr.qrg_proj, q_in)
        sinks = torch.matmul(q_in, lyr.sink_w.T)
        k_raw = stg_v4._q8_v4(lyr.k_proj, k_in)
        v_raw = stg_v4._q8_v4(lyr.v_proj, v_in)
    elif lyr.is_sliding:
        n_in = lib.rms_norm(ro[:, 0, :], lyr.input_norm_w).to(torch.float16)
        qkv_all = stg_v4._q8_v4(lyr.qkv_fused, n_in)  # H5a fused [8576, 2304] Q8!
        qrg = qkv_all[:, :6528].contiguous()
        k_raw = qkv_all[:, 6528:7552].contiguous()
        v_raw = qkv_all[:, 7552:].contiguous()
        sinks = torch.matmul(n_in, lyr.sink_w.T)
    else:
        q_in = lib.rms_norm(ro[:, 0, :], lyr.q_norm_w).to(torch.float16)
        k_in = lib.rms_norm(ro[:, 1, :], lyr.k_norm_w).to(torch.float16)
        v_in = lib.rms_norm(ro[:, 2, :], lyr.v_norm_w).to(torch.float16)
        qrg = stg_v4._q8_v4(lyr.qrg_proj, q_in)
        sinks = torch.matmul(q_in, lyr.sink_w.T)
        k_raw = stg_v4._q8_v4(lyr.k_proj, k_in)
        v_raw = stg_v4._q8_v4(lyr.v_proj, v_in)

    if lyr.is_sliding:
        k_new, v_new = v4.K_KV_SCONV_PREP_PAIR_V4(
            k_raw, v_raw, c_k_in, c_v_in, lyr.k_sconv.taps, lyr.v_sconv.taps, L,
            threads_per_grid=(16 * 32, 1, 1), threads_per_thread_group=(32, 1, 1),
            result_shapes=[[lib.KV_HEADS, L, lib.HEAD_DIM], [lib.KV_HEADS, L, lib.HEAD_DIM]],
        )
    else:
        dyn_k = torch.matmul(k_in.float(), lyr.k_sconv.weight_proj_w.T).reshape(L, lib.KV_HEADS, 4).contiguous()
        pk_k = fk.K_DYN_SHORT_CONV(k_raw, c_k_in, lyr.k_sconv.static_w_flat, dyn_k, L,
            threads_per_grid=(8 * 128, 1, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[L + 3, lib.KV_DIM]])
        dyn_v = torch.matmul(v_in.float(), lyr.v_sconv.weight_proj_w.T).reshape(L, lib.KV_HEADS, 4).contiguous()
        pk_v = fk.K_DYN_SHORT_CONV(v_raw, c_v_in, lyr.v_sconv.static_w_flat, dyn_v, L,
            threads_per_grid=(8 * 128, 1, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[L + 3, lib.KV_DIM]])
        k_new = fk.K_KV_PREP(pk_k[:L, :], 0, threads_per_grid=(8 * 32, L, 1), threads_per_thread_group=(32, 1, 1), result_shapes=[[lib.KV_HEADS, L, lib.HEAD_DIM]])
        v_new = fk.K_KV_PREP(pk_v[:L, :], 1, threads_per_grid=(8 * 32, L, 1), threads_per_thread_group=(32, 1, 1), result_shapes=[[lib.KV_HEADS, L, lib.HEAD_DIM]])

    kvc = kv_swa if lyr.is_sliding else kv_glob
    slot_i = lyr_swa_slot if lyr.is_sliding else 0
    if L <= 8:
        if lyr.window == 0:
            part, st = v4.K_REL_ATTN_V4_EXT_SPLIT8(qrg, kvc, k_new, v_new, lyr.q_scale_2d, lyr.rel_scale_2d, lyr.rel_proj,
                pos, slot_i, lyr.kv_cap, lyr.window, threads_per_grid=(24 * 128, L, 8), threads_per_thread_group=(128, 1, 1),
                result_shapes=[[L, 24, 8, 128], [L, 24, 8, 2]])
            gated = v3.K_REL_ATTN_V3_REDUCE8(part, st, sinks, qrg,
                threads_per_grid=(24 * 128, L, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[L, lib.Q_DIM]])
        else:
            part, st = v4.K_REL_ATTN_V4_EXT_SPLIT4(qrg, kvc, k_new, v_new, lyr.q_scale_2d, lyr.rel_scale_2d, lyr.rel_proj,
                pos, slot_i, lyr.kv_cap, lyr.window, threads_per_grid=(24 * 128, L, 4), threads_per_thread_group=(128, 1, 1),
                result_shapes=[[L, 24, 4, 128], [L, 24, 4, 2]])
            gated = v3.K_REL_ATTN_V3_REDUCE4(part, st, sinks, qrg,
                threads_per_grid=(24 * 128, L, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[L, lib.Q_DIM]])
    else:
        gated = v4.K_REL_ATTN_V4_EXT_SINGLE(qrg, kvc, k_new, v_new, lyr.q_scale_2d, lyr.rel_scale_2d, lyr.rel_proj,
            sinks, pos, slot_i, lyr.kv_cap, lyr.window, threads_per_grid=(24 * 128, L, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[L, lib.Q_DIM]])

    attn_out = stg_v4._q8_v4(lyr.o_proj, gated)
    if lyr.is_block_boundary:
        new_blk = lib.unweighted_rms_norm(h_f32).unsqueeze(0)
        out_blocks = new_blk if blocks is None else torch.cat([blocks, new_blk], dim=0)
    else:
        out_blocks = blocks

    residual = v4.K_ATTN_EPILOGUE_V4(attn_out, hidden, c_a_in, lyr.attn_sconv.taps, L, 1 if lyr.is_block_boundary else 0,
        threads_per_grid=(18 * 128, 1, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[L, lib.HIDDEN]])

    mlp_base = fk.K_DEPTH_READOUT(out_blocks, residual, lyr.mlp_res_q, out_blocks.shape[0],
        threads_per_grid=(256, L, 1), threads_per_thread_group=(256, 1, 1), result_shapes=[[L, 1, lib.HIDDEN]])[:, 0, :]
    if lyr.is_loop:
        mb_1 = mlp_base.unsqueeze(0)
        hm = fk.K_MSG_DOWN(mb_1, messages_4[3:4], use_messages, lyr.mlp_down_w, threads_per_grid=(16 * 128, L, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[1, L, 64]])
        mlp_in_f32 = fk.K_MSG_UP_F32(mb_1, messages_4[3:4], hm, use_messages, lyr.mlp_fg_w, lyr.mlp_norm_w,
            threads_per_grid=(256, L, 1), threads_per_thread_group=(256, 1, 1), result_shapes=[[1, L, lib.HIDDEN]])[0]
    else:
        mlp_in_f32 = lib.rms_norm(mlp_base, lyr.post_attn_norm_w)
    mlp_in_f16 = mlp_in_f32.to(torch.float16)

    rt = fk.K_ROUTER_TOP8(torch.matmul(mlp_in_f32, lyr.router_w.T), lyr.router_bias,
        threads_per_grid=(32, L, 1), threads_per_thread_group=(32, 1, 1), result_shapes=[[L, 16]])
    routes = L * lib.TOP_K
    exp_flat = rt[:, :lib.TOP_K].to(torch.int32).reshape(routes)
    r_weights = rt[:, lib.TOP_K:]

    # H1 (E-047c 300.0 dB bit-exact WINNER!): Deduplicated V44_GRP16 for L in (4, 8, 16)!!
    if lyr.is_mxfp8:
        if L == 1:
            mid = v3.K_MXFP8_GU_L1_V3(mlp_in_f16, lyr.moe_w_gu, lyr.moe_s_gu, exp_flat, threads_per_grid=(144*128, 8, 1), threads_per_thread_group=(128,1,1), result_shapes=[[8, lib.INTERMEDIATE]])
            down = v3.K_MXFP8_DOWN_L1_V3(mid, lyr.moe_w_d, lyr.moe_s_d, exp_flat, threads_per_grid=(288*128, 8, 1), threads_per_thread_group=(128,1,1), result_shapes=[[8, lib.HIDDEN]])
        elif L == 32:
            mid = v3.K_MXFP8_GU_L32_V3(mlp_in_f16, lyr.moe_w_gu, lyr.moe_s_gu, exp_flat, threads_per_grid=(144*128, 128, 1), threads_per_thread_group=(128,1,1), result_shapes=[[routes, lib.INTERMEDIATE]])
            down = v3.K_MXFP8_DOWN_L32_V3(mid, lyr.moe_w_d, lyr.moe_s_d, exp_flat, threads_per_grid=(288*128, 128, 1), threads_per_thread_group=(128,1,1), result_shapes=[[routes, lib.HIDDEN]])
        else:
            mid = v4.K_MXFP8_GU_V44_GRP16(mlp_in_f16, lyr.moe_w_gu, lyr.moe_s_gu, exp_flat, routes, threads_per_grid=(144*128, 128, 1), threads_per_thread_group=(128,1,1), result_shapes=[[routes, lib.INTERMEDIATE]])
            down = v4.K_MXFP8_DN_V44_GRP16(mid, lyr.moe_w_d, lyr.moe_s_d, exp_flat, routes, threads_per_grid=(288*128, 128, 1), threads_per_thread_group=(128,1,1), result_shapes=[[routes, lib.HIDDEN]])
    else:
        if L == 1:
            mid = v3.K_NVFP4_GU_L1_V3(mlp_in_f16, lyr.moe_w_gu, lyr.moe_s_gu, lyr.moe_gs_g, lyr.moe_gs_u, exp_flat, threads_per_grid=(144*128, 8, 1), threads_per_thread_group=(128,1,1), result_shapes=[[8, lib.INTERMEDIATE]])
            down = v3.K_NVFP4_DOWN_L1_V3(mid, lyr.moe_w_d, lyr.moe_s_d, lyr.moe_gs_d, exp_flat, threads_per_grid=(288*128, 8, 1), threads_per_thread_group=(128,1,1), result_shapes=[[8, lib.HIDDEN]])
        elif L == 32:
            mid = v3.K_NVFP4_GU_L32_V3(mlp_in_f16, lyr.moe_w_gu, lyr.moe_s_gu, lyr.moe_gs_g, lyr.moe_gs_u, exp_flat, threads_per_grid=(144*128, 128, 1), threads_per_thread_group=(128,1,1), result_shapes=[[routes, lib.INTERMEDIATE]])
            down = v3.K_NVFP4_DOWN_L32_V3(mid, lyr.moe_w_d, lyr.moe_s_d, lyr.moe_gs_d, exp_flat, threads_per_grid=(288*128, 128, 1), threads_per_thread_group=(128,1,1), result_shapes=[[routes, lib.HIDDEN]])
        else:
            mid = v4.K_NVFP4_GU_V44_GRP16(mlp_in_f16, lyr.moe_w_gu, lyr.moe_s_gu, lyr.moe_gs_g, lyr.moe_gs_u, exp_flat, routes, threads_per_grid=(144*128, 128, 1), threads_per_thread_group=(128,1,1), result_shapes=[[routes, lib.INTERMEDIATE]])
            down = v4.K_NVFP4_DN_V44_GRP16(mid, lyr.moe_w_d, lyr.moe_s_d, lyr.moe_gs_d, exp_flat, routes, threads_per_grid=(288*128, 128, 1), threads_per_thread_group=(128,1,1), result_shapes=[[routes, lib.HIDDEN]])

    out_h, moe_raw = v4.K_MOE_EPILOGUE_V4(down, r_weights, residual, c_m_in, lyr.mlp_sconv.taps, L,
        threads_per_grid=(18*128, 1, 1), threads_per_thread_group=(128,1,1), result_shapes=[[L, lib.HIDDEN], [L, lib.HIDDEN]])
    if L == 32:
        return out_h, out_blocks, k_new, v_new, k_raw[-3:, :], v_raw[-3:, :], attn_out[-3:, :], moe_raw[-3:, :]
    return out_h, out_blocks, k_new, v_new, k_raw, v_raw, attn_out, moe_raw


class Stage0V46(stg_v4.Inkling2Stage0V4Core):
    def __init__(self, idx_map: dict[str, str]) -> None:
        super().__init__(idx_map, global_kv_cap=GLOBAL_KV_CAP)
        _prepare_v46_layers(list(self.layers))
    def forward(self, hidden, pos, kv_swa, kv_glob, conv_kv, conv_hm):
        blocks, tap_5 = None, hidden
        nk_l, nv_l, rk_l, rv_l, ra_l, rm_l = [], [], [], [], [], []
        for idx, lyr in enumerate(self.layers):
            if idx == 5: tap_5 = hidden
            hidden, blocks, kn, vn, kr, vr, ra, rm = _run_decoder_layer_v46(
                lyr, hidden, blocks, pos, None, None, kv_swa, kv_glob, idx if idx < 5 else 0,
                conv_kv[idx, 0], conv_kv[idx, 1], conv_hm[idx, 0], conv_hm[idx, 1])
            nk_l.append(kn); nv_l.append(vn); rk_l.append(kr); rv_l.append(vr); ra_l.append(ra); rm_l.append(rm)
        return hidden, blocks, tap_5, *stg_v4._pack_stage_outputs(nk_l, nv_l, rk_l, rv_l, ra_l, rm_l)


class Stage1V46(stg_v4.Inkling2Stage1V4Core):
    def __init__(self, idx_map: dict[str, str]) -> None:
        super().__init__(idx_map, global_kv_cap=GLOBAL_KV_CAP)
        _prepare_v46_layers(list(self.layers))
    def forward(self, hidden, blocks, pos, msgs, use_msg, kv_swa, kv_glob, conv_kv, conv_hm):
        tap_before_l11 = hidden
        nk_l, nv_l, rk_l, rv_l, ra_l, rm_l = [], [], [], [], [], []
        for idx, lyr in enumerate(self.layers):
            if idx == 5: tap_before_l11 = hidden
            hidden, blocks, kn, vn, kr, vr, ra, rm = _run_decoder_layer_v46(
                lyr, hidden, blocks, pos, msgs[idx], use_msg, kv_swa, kv_glob, idx if idx < 5 else 0,
                conv_kv[idx, 0], conv_kv[idx, 1], conv_hm[idx, 0], conv_hm[idx, 1])
            nk_l.append(kn); nv_l.append(vn); rk_l.append(kr); rv_l.append(vr); ra_l.append(ra); rm_l.append(rm)
        return hidden, blocks, tap_before_l11, *stg_v4._pack_stage_outputs(nk_l, nv_l, rk_l, rv_l, ra_l, rm_l)


class Stage2V46(stg_v4.Inkling2Stage2V4Core):
    def __init__(self, idx_map: dict[str, str]) -> None:
        super().__init__(idx_map, global_kv_cap=GLOBAL_KV_CAP)
        _prepare_v46_layers(list(self.layers))
    def forward(self, hidden, blocks, pos, msgs, use_msg, kv_swa, kv_glob, conv_kv, conv_hm):
        L = hidden.shape[0]; tap_before_l17 = hidden
        nk_l, nv_l, rk_l, rv_l, ra_l, rm_l = [], [], [], [], [], []
        for idx, lyr in enumerate(self.layers):
            if idx == 5: tap_before_l17 = hidden
            hidden, blocks, kn, vn, kr, vr, ra, rm = _run_decoder_layer_v46(
                lyr, hidden, blocks, pos, msgs[idx], use_msg, kv_swa, kv_glob, idx if idx < 5 else 0,
                conv_kv[idx, 0], conv_kv[idx, 1], conv_hm[idx, 0], conv_hm[idx, 1])
            nk_l.append(kn); nv_l.append(vn); rk_l.append(kr); rv_l.append(vr); ra_l.append(ra); rm_l.append(rm)
        ro = fk.K_DEPTH_READOUT(blocks[2:3], hidden.float(), self.msg_query, 1,
            threads_per_grid=(256, L, 48), threads_per_thread_group=(256, 1, 1), result_shapes=[[L, 48, lib.HIDDEN]])
        ro_12 = ro.reshape(L, 12, 4, lib.HIDDEN).permute(1, 2, 0, 3).contiguous()
        return hidden, blocks, tap_before_l17, ro_12[:6].contiguous(), ro_12[6:].contiguous(), *stg_v4._pack_stage_outputs(nk_l, nv_l, rk_l, rv_l, ra_l, rm_l)


class Stage3V46(stg_v4.Inkling2Stage3V4Core):
    def __init__(self, idx_map: dict[str, str]) -> None:
        super().__init__(idx_map, global_kv_cap=GLOBAL_KV_CAP)
        _prepare_v46_layers(list(self.layers))
    def forward(self, hidden, blocks, pos, kv_swa, kv_glob, conv_kv, conv_hm):
        L = hidden.shape[0]
        nk_l, nv_l, rk_l, rv_l, ra_l, rm_l = [], [], [], [], [], []
        for idx, lyr in enumerate(self.layers):
            hidden, blocks, kn, vn, kr, vr, ra, rm = _run_decoder_layer_v46(
                lyr, hidden, blocks, pos, None, None, kv_swa, kv_glob, idx if idx < 5 else 0,
                conv_kv[idx, 0], conv_kv[idx, 1], conv_hm[idx, 0], conv_hm[idx, 1])
            nk_l.append(kn); nv_l.append(vn); rk_l.append(kr); rv_l.append(vr); ra_l.append(ra); rm_l.append(rm)
        final_ro = fk.K_DEPTH_READOUT(blocks, hidden.float(), self.final_res_q, blocks.shape[0],
            threads_per_grid=(256, L, 1), threads_per_thread_group=(256, 1, 1), result_shapes=[[L, 1, lib.HIDDEN]])[:, 0, :]
        tap_48 = lib.rms_norm(final_ro, self.final_norm_w).to(torch.float16)
        last_only = (L == 32)
        head_in = tap_48[L - 1:L, :].contiguous() if last_only else tap_48
        l_out = 1 if last_only else L
        if l_out in (8, 16):
            hk = v4.K_Q8_HEAD_MMA_V44_M8 if l_out == 8 else v4.K_Q8_HEAD_MMA_V44_M16
            logits = hk(head_in, self.head_w, self.head_s, self.head_b, lib.UNPADDED_VOCAB, lib.HIDDEN,
                threads_per_grid=(((lib.UNPADDED_VOCAB + 31) // 32) * 128, 1, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[l_out, lib.UNPADDED_VOCAB]])
        elif l_out in stg_v4.Q8_HEAD_BATCH:
            logits = stg_v4.Q8_HEAD_BATCH[l_out](head_in, self.head_w, self.head_s, self.head_b, lib.UNPADDED_VOCAB, lib.HIDDEN,
                threads_per_grid=(((lib.UNPADDED_VOCAB + 7) // 8) * 128, 1, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[l_out, lib.UNPADDED_VOCAB]])
        else:
            logits = lib.K_Q8_HEAD_SOFTCAP(head_in, self.head_w, self.head_s, self.head_b, lib.UNPADDED_VOCAB, lib.HIDDEN,
                threads_per_grid=(((lib.UNPADDED_VOCAB + 7) // 8) * 128, 1, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[l_out, lib.UNPADDED_VOCAB]])
        return logits, tap_48, *stg_v4._pack_stage_outputs(nk_l, nv_l, rk_l, rv_l, ra_l, rm_l)


class DFlash2V46Core(nn.Module):
    def __init__(self, idx_map: dict[str, str]) -> None:
        super().__init__()
        self.core = df2.Inkling2DFlash2V55Core(idx_map, apply_embed_norm_to_mask=True).eval()
        for i, lyr in enumerate(self.core.layers):
            self.register_buffer(f"qkv_w_{i}", torch.cat([lyr.q_proj.w_q, lyr.kv_proj.w_q], dim=0).contiguous())
            self.register_buffer(f"qkv_s_{i}", torch.cat([lyr.q_proj.scales, lyr.kv_proj.scales], dim=0).contiguous())
            self.register_buffer(f"qkv_b_{i}", torch.cat([lyr.q_proj.biases, lyr.kv_proj.biases], dim=0).contiguous())

    def _run_backbone(self, taps, ctx_pos, anchor_emb, df_kv_swa):
        c_len = taps.shape[1]
        c_off = torch.arange(c_len, dtype=torch.int32, device=taps.device)
        ctx = self.core._project_taps(taps)
        h = torch.cat([anchor_emb, self.core.mask_emb_7], dim=0).contiguous()
        nk_l, nv_l = [], []
        for i, lyr in enumerate(self.core.layers):
            k_ctx, v_ctx = lyr.project_ctx_kv(ctx, ctx_pos, c_off, self.core.inv_freq)
            res1 = h.float()
            hn_f32 = lib.rms_norm(res1, lyr.in_norm_w)
            ac_dyn = torch.matmul(hn_f32.to(torch.float16), lyr.ac_proj_t).float().reshape(8, 2, 2, 144)
            hn = v47.K_DF2_DYN_CONV_F16(hn_f32, ac_dyn[:, 0].contiguous(), lyr.ac_base[0], 8,
                threads_per_grid=(18*128, 1, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[8, 2304]])
            qkv = df2.K_DF2_Q4_HMMA_M8_F16(hn, getattr(self, f"qkv_w_{i}"), getattr(self, f"qkv_s_{i}"), getattr(self, f"qkv_b_{i}"), 6144, 2304,
                threads_per_grid=(((6144+63)//64)*128, 1, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[8, 6144]])
            q_blk, k_blk, v_blk = df2.K_DF2_QKV_NORM_ROPE(qkv[:, :4096].contiguous(), qkv[:, 4096:].contiguous(),
                lyr.q_norm_w, lyr.k_norm_w, self.core.inv_freq, ctx_pos, c_len,
                threads_per_grid=(40*32, 8, 1), threads_per_thread_group=(32, 1, 1), result_shapes=[[32, 8, 128], [8, 8, 128], [8, 8, 128]])
            att = df2.K_DFLASH2_SWA2048_ATTN(q_blk, k_ctx, v_ctx, k_blk, v_blk, df_kv_swa, ctx_pos, lyr.idx, c_len,
                threads_per_grid=(32*128, 8, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[8, 4096]])
            h_f32 = v47.K_DF2_DYN_CONV_RES_F32(res1, lyr._hmma_m8(att, lyr.o_proj, out_f32=True), ac_dyn[:, 1].contiguous(), lyr.ac_base[1], 8,
                threads_per_grid=(18*128, 1, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[8, 2304]])
            mn_f32 = lib.rms_norm(h_f32, lyr.post_norm_w)
            mc_dyn = torch.matmul(mn_f32.to(torch.float16), lyr.mc_proj_t).float().reshape(8, 2, 2, 144)
            mn = v47.K_DF2_DYN_CONV_F16(mn_f32, mc_dyn[:, 0].contiguous(), lyr.mc_base[0], 8,
                threads_per_grid=(18*128, 1, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[8, 2304]])
            mid = df2.K_DF2_Q4_GU_HMMA_M8(mn, lyr.gate_proj.w_q, lyr.gate_proj.scales, lyr.gate_proj.biases,
                lyr.up_proj.w_q, lyr.up_proj.scales, lyr.up_proj.biases, df2.DF_INTER, df2.DF_HIDDEN,
                threads_per_grid=(((df2.DF_INTER+63)//64)*128, 1, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[8, df2.DF_INTER]])
            h = v47.K_DF2_DYN_CONV_RES_F32(h_f32, lyr._hmma_m8(mid, lyr.down_proj, out_f32=True), mc_dyn[:, 1].contiguous(), lyr.mc_base[1], 8,
                threads_per_grid=(18*128, 1, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[8, 2304]])
            nk_l.append(k_ctx); nv_l.append(v_ctx)
        return h, torch.stack(nk_l, dim=0).contiguous(), torch.stack(nv_l, dim=0).contiguous()

    def run_propose7_conf(self, taps, ctx_pos, anchor_emb, anchor_id, df_kv_swa):
        h, nk, nv = self._run_backbone(taps, ctx_pos, anchor_emb, df_kv_swa)
        out_h = lib.rms_norm(h[1:8].float(), self.core.norm_w).to(torch.float16)
        pv, pi = df2.K_DF2_Q4_HEAD_P1(out_h, self.core.head_w, self.core.head_s, self.core.head_b, lib.UNPADDED_VOCAB,
            threads_per_grid=(df2.DF_HEAD_BLOCKS*128, 1, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[7, df2.DF_HEAD_BLOCKS, 16], [7, df2.DF_HEAD_BLOCKS, 16]])
        nt = df2.DF_HEAD_BLOCKS * 16
        un, ci = df2.K_DF2_TOP16_P2(pv.reshape(7, nt).contiguous(), pi.reshape(7, nt).contiguous(), nt,
            threads_per_grid=(7*128, 1, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[7, 16], [7, 16]])
        hs = torch.matmul(out_h.float(), self.core.sel_h_proj_t)
        dr, conf = v47.K_DF2_CAND_SEL7_CONF(hs, self.core.pred_cb, self.core.succ_cb, un, ci, anchor_id,
            threads_per_grid=(256, 1, 1), threads_per_thread_group=(256, 1, 1), result_shapes=[[7], [1]])
        return dr, conf, nk, nv

    def run_propose3(self, taps, ctx_pos, anchor_emb, anchor_id, df_kv_swa):
        h, nk, nv = self._run_backbone(taps, ctx_pos, anchor_emb, df_kv_swa)
        out_h = lib.rms_norm(h[1:4].float(), self.core.norm_w).to(torch.float16)
        pv, pi = v47.K_DF2_Q4_HEAD_P1_M3(out_h, self.core.head_w, self.core.head_s, self.core.head_b, lib.UNPADDED_VOCAB,
            threads_per_grid=(df2.DF_HEAD_BLOCKS*128, 1, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[3, df2.DF_HEAD_BLOCKS, 16], [3, df2.DF_HEAD_BLOCKS, 16]])
        nt = df2.DF_HEAD_BLOCKS * 16
        un, ci = v47.K_DF2_TOP16_P2_M3(pv.reshape(3, nt).contiguous(), pi.reshape(3, nt).contiguous(), nt,
            threads_per_grid=(3*128, 1, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[3, 16], [3, 16]])
        hs = torch.matmul(out_h.float(), self.core.sel_h_proj_t)
        dr = v47.K_DF2_CAND_SEL3(hs, self.core.pred_cb, self.core.succ_cb, un, ci, anchor_id,
            threads_per_grid=(256, 1, 1), threads_per_thread_group=(256, 1, 1), result_shapes=[[3]])
        return dr, nk, nv


def export_one_bundle(kind: str) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = BUNDLE_NAMES[kind]
    aimodel = OUT_DIR / f"{stem}.aimodel"
    t0 = time.perf_counter()
    idx = lib.load_m1_index()
    conv = TorchConverter()
    conv.register_custom_kernels(ALL_V46_KERNELS)
    eps: list[str] = []

    pos0 = torch.zeros(1, dtype=torch.int32)
    um0 = torch.zeros(1, dtype=torch.float32)
    kv_swa0 = torch.zeros(5, 2, 8, lib.SWA_WINDOW, lib.HEAD_DIM, dtype=torch.float16)
    kv_glob0 = torch.zeros(1, 2, 8, GLOBAL_KV_CAP, lib.HEAD_DIM, dtype=torch.float16)
    ckv0 = torch.zeros(6, 2, 3, lib.KV_DIM, dtype=torch.float16)
    chm0 = torch.zeros(6, 2, 3, lib.HIDDEN, dtype=torch.float16)

    if kind == "stage0":
        core = Stage0V46(idx).eval()
        for name, L in STAGE_EPS_V46:
            ex = (torch.zeros(L, lib.HIDDEN, dtype=torch.float16), pos0, kv_swa0, kv_glob0, ckv0, chm0)
            ep = torch.export.export(core, ex, strict=False).run_decompositions(get_decomp_table())
            conv.add_exported_program(ep, entrypoint_name=name,
                input_names=["hidden", "pos", "kv_swa", "kv_glob", "conv_kv", "conv_hm"],
                output_names=["hidden_out", "blocks_out", "tap_5", "new_k", "new_v", "raw_kv", "raw_hm"])
            eps.append(name)
    elif kind in ("stage1", "stage2"):
        is_s2 = (kind == "stage2")
        core = (Stage2V46 if is_s2 else Stage1V46)(idx).eval()
        n_blk = 2 if is_s2 else 1
        onames = (["hidden_out", "blocks_out", "tap_before_l17", "next_msgs_s1", "next_msgs_s2", "new_k", "new_v", "raw_kv", "raw_hm"]
                  if is_s2 else ["hidden_out", "blocks_out", "tap_before_l11", "new_k", "new_v", "raw_kv", "raw_hm"])
        for name, L in STAGE_EPS_V46:
            ex = (torch.zeros(L, lib.HIDDEN, dtype=torch.float16), torch.zeros(n_blk, L, lib.HIDDEN, dtype=torch.float32),
                  pos0, torch.zeros(6, 4, L, lib.HIDDEN, dtype=torch.float32), um0, kv_swa0, kv_glob0, ckv0, chm0)
            ep = torch.export.export(core, ex, strict=False).run_decompositions(get_decomp_table())
            conv.add_exported_program(ep, entrypoint_name=name,
                input_names=["hidden", "blocks", "pos", "msgs", "use_msg", "kv_swa", "kv_glob", "conv_kv", "conv_hm"],
                output_names=onames)
            eps.append(name)
    elif kind == "stage3":
        core = Stage3V46(idx).eval()
        for name, L in STAGE_EPS_V46:
            ex = (torch.zeros(L, lib.HIDDEN, dtype=torch.float16), torch.zeros(3, L, lib.HIDDEN, dtype=torch.float32),
                  pos0, kv_swa0, kv_glob0, ckv0, chm0)
            ep = torch.export.export(core, ex, strict=False).run_decompositions(get_decomp_table())
            conv.add_exported_program(ep, entrypoint_name=name,
                input_names=["hidden", "blocks", "pos", "kv_swa", "kv_glob", "conv_kv", "conv_hm"],
                output_names=["logits", "tap_48", "new_k", "new_v", "raw_kv", "raw_hm"])
            eps.append(name)
    elif kind == "dflash2":
        core = DFlash2V46Core(idx).eval()
        df_swa0 = torch.zeros(5, 2, 8, 2048, 128, dtype=torch.float16)
        anc_e0 = torch.zeros(1, lib.HIDDEN, dtype=torch.float16)
        anc_i0 = torch.zeros(1, dtype=torch.int32)

        class _WIng(nn.Module):
            def forward(self, taps, ctx_pos): return core.core.run_ingest(taps, ctx_pos)
        class _WP7(nn.Module):
            def forward(self, taps, ctx_pos, anchor_emb, anchor_id, df_kv_swa):
                return core.run_propose7_conf(taps, ctx_pos, anchor_emb, anchor_id, df_kv_swa)
        class _WP3(nn.Module):
            def forward(self, taps, ctx_pos, anchor_emb, anchor_id, df_kv_swa):
                return core.run_propose3(taps, ctx_pos, anchor_emb, anchor_id, df_kv_swa)

        wi, wp7, wp3 = _WIng().eval(), _WP7().eval(), _WP3().eval()
        for c in (1, 4, 16, 64, 256):
            ep = torch.export.export(wi, (torch.zeros(4, c, lib.HIDDEN, dtype=torch.float16), pos0), strict=False).run_decompositions(get_decomp_table())
            conv.add_exported_program(ep, entrypoint_name=f"ingest_{c}", input_names=["taps", "ctx_pos"], output_names=["new_k", "new_v"])
            eps.append(f"ingest_{c}")
        for c in range(1, 9):
            ep = torch.export.export(wp7, (torch.zeros(4, c, lib.HIDDEN, dtype=torch.float16), pos0, anc_e0, anc_i0, df_swa0), strict=False).run_decompositions(get_decomp_table())
            conv.add_exported_program(ep, entrypoint_name=f"propose_c{c}",
                input_names=["taps", "ctx_pos", "anchor_emb", "anchor_id", "df_kv_swa"],
                output_names=["draft_tokens", "conf", "new_k", "new_v"])
            eps.append(f"propose_c{c}")
        for c in (1, 2, 3, 4):
            ep = torch.export.export(wp3, (torch.zeros(4, c, lib.HIDDEN, dtype=torch.float16), pos0, anc_e0, anc_i0, df_swa0), strict=False).run_decompositions(get_decomp_table())
            conv.add_exported_program(ep, entrypoint_name=f"propose3_c{c}",
                input_names=["taps", "ctx_pos", "anchor_emb", "anchor_id", "df_kv_swa"],
                output_names=["draft_tokens", "new_k", "new_v"])
            eps.append(f"propose3_c{c}")

    prog = conv.to_coreai()
    del core; gc.collect()
    if aimodel.exists(): shutil.rmtree(aimodel)
    prog.save_asset(aimodel)
    exp_s = round(time.perf_counter() - t0, 2)
    rss_gb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 3)
    del prog, conv; gc.collect()
    aot_ok, aot_s, aot_path, aot_err = aot_compile_h15c(aimodel, OUT_DIR, stem)
    aot_mb = dir_mb(aot_path) if aot_path else 0.0
    print(f"[Turbo V4.6] {stem}: ok={aot_ok} export={exp_s}s aot={aot_s}s size={aot_mb} MB rss={rss_gb} GB", flush=True)
    if aot_ok and aimodel.exists(): shutil.rmtree(aimodel)
    if not aot_ok: raise RuntimeError(f"AOT failed ({stem}):\n{aot_err}")
    return {"kind": kind, "stem": stem, "entrypoints": eps, "export_s": exp_s, "aot_s": aot_s, "aot_mb": aot_mb, "peak_rss_gb": rss_gb}


def main():
    global OUT_DIR, RECEIPT
    ap = argparse.ArgumentParser(description="Export & AOT-compile Pure Apple Core AI Turbo V4.6 (8K, 1.28 GB RAM).")
    ap.add_argument("--one", choices=list(BUNDLE_NAMES.keys()))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--arch", default="auto", help="Target Core AI arch ('auto', 'all', or e.g. h14c/h15c/h16c/h17c)")
    ap.add_argument("--weights-dir", type=Path, default=None)
    ap.add_argument("--dflash2-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    resolved_arch = lib.detect_coreai_arch(args.arch)
    os.environ["INKLING2_COREAI_ARCH"] = resolved_arch
    if args.weights_dir is not None:
        lib.M1_DIR = args.weights_dir.expanduser().resolve()
        os.environ["INKLING2_WEIGHTS_DIR"] = str(lib.M1_DIR)
    if args.dflash2_dir is not None:
        df2.DFLASH2_DIR = args.dflash2_dir.expanduser().resolve()
        os.environ["INKLING2_DFLASH2_DIR"] = str(df2.DFLASH2_DIR)
    if args.out_dir is not None:
        OUT_DIR = args.out_dir.expanduser().resolve()
        RECEIPT = OUT_DIR / "v46_export_receipt.json"

    if args.one:
        r = export_one_bundle(args.one)
        print("JSON_RESULT:" + json.dumps(r), flush=True)
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    # Copy untouched Embed & DSpark from V4 if present
    for copy_name in (f"Inkling2_Embed.{resolved_arch}.aimodelc", f"Inkling2DSpark.{resolved_arch}.aimodelc"):
        dst = OUT_DIR / copy_name
        src = V4_DIR / copy_name
        if not dst.exists() and src.exists():
            shutil.copytree(src, dst)
            print(f"[Turbo V4.6] Copied {copy_name} ({dir_mb(dst)} MB)", flush=True)

    meta = {"experiment": "E-047g", "arch": resolved_arch, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "out_dir": str(OUT_DIR), "bundles": {}}
    child_env = os.environ.copy()
    for kind in ("dflash2", "stage0", "stage1", "stage2", "stage3"):
        dest_aot = OUT_DIR / f"{BUNDLE_NAMES[kind]}.{resolved_arch}.aimodelc"
        if resolved_arch != "all" and dest_aot.exists() and not args.force:
            print(f"[Turbo V4.6] Reusing existing {dest_aot.name} ({dir_mb(dest_aot)} MB)", flush=True)
            meta["bundles"][kind] = {"kind": kind, "stem": BUNDLE_NAMES[kind], "arch": resolved_arch, "aot_mb": dir_mb(dest_aot), "reused": True}
            continue
        cmd = [sys.executable, __file__, "--one", kind, "--arch", resolved_arch, "--out-dir", str(OUT_DIR)]
        r = subprocess.run(cmd, capture_output=True, text=True, env=child_env)
        print(r.stdout, end="", flush=True)
        if r.returncode != 0:
            raise RuntimeError(f"Export child failed ({kind}):\n{r.stderr[-1500:]}")
        jline = [l for l in r.stdout.splitlines() if l.startswith("JSON_RESULT:")][-1]
        meta["bundles"][kind] = json.loads(jline.split("JSON_RESULT:", 1)[1])

    meta["total_bundle_gb"] = round(dir_mb(OUT_DIR) / 1000.0, 2)
    RECEIPT.write_text(json.dumps(meta, indent=2))
    print(f"\n[Turbo V4.6] ALL BUNDLES READY -> {OUT_DIR} ({meta['total_bundle_gb']} GB) | Receipt -> {RECEIPT}", flush=True)


if __name__ == "__main__":
    main()
