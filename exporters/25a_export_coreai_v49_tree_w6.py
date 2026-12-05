#!/usr/bin/env python3
"""E-061: Export & AOT-Compile Pure Apple Core AI Turbo V4.9 (`artifacts/coreai_full_llm_v49/`).
Leaves `v46/`, `v48/`, `v53/` 100% UNTOUCHED!

Stacks ALL proven M3 Max winners into ONE flagship Pure Core AI bundle (0 MLX, 0 Python):
  1. Native `verify6_tree` (`L=6` arbitrary topological speculative tree via `tree_taps [6,3]`,
     `tree_depths [6]`, `tree_masks [6]`) — 100% lossless top-8 MoE (`V44_GRP16`).
  2. E-056 Cooperative 6 KB Threadgroup-SRAM Zero-Spill Q8 Linear & Q8 Softcap LM Head (`M=6`,
     `KL = 0.0000`, `<= 1e-5` bit-exact FP32 vs `M=1` `decode`!).
  3. Coalesced Weight-Shared LoopMessageGate (`M=6`, cloned from V4.7 H5c).
  4. `Inkling2DFlash2.h15c.aimodelc` V4.9 with `propose_tree_c{1..6}` (`5`-row draft head +
     GPU Markov `logp0 [16]` & `logp_mat [4, 16, 16]` for 3 us ARM64 Best-First Tree W=6).
  5. `16K` FP16 Stateless External-KV + `prefill256` (`350-482 tok/s`) + hardlinked
     `quest_qproj_q8.bin` (`27.1 MB`) for E-059 Virtual-Quest `256K+` (`512K` cap, `0 MB` GPU growth!).
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_OS_COREAI", "1")

EXPORTERS_DIR = Path(__file__).resolve().parent
ROOT = EXPORTERS_DIR.parent
sys.path.insert(0, str(EXPORTERS_DIR))

import torch
import torch.nn as nn
from coreai_torch import TorchConverter, get_decomp_table

import coreai_dflash2_v55 as df2
import coreai_inkling2_fused_kernels as fk
import coreai_inkling2_lib as lib
import coreai_inkling2_stages as stg_v3
import coreai_inkling2_stages_v4 as stg_v4
import coreai_inkling2_turbo_v3 as v3
import coreai_inkling2_turbo_v4 as v4
import coreai_inkling2_v52_kernels as v52
import coreai_inkling2_v53_attn as v53a
import coreai_inkling2_v53_dense_moe as v53dm
import coreai_v47_kernels as v47
import coreai_v49_tree_kernels as v49

lib.default_coreai_tmpdir()

_s46 = importlib.util.spec_from_file_location("export_v46", EXPORTERS_DIR / "18e_export_coreai_v46.py")
v46 = importlib.util.module_from_spec(_s46); _s46.loader.exec_module(v46)
_s48 = importlib.util.spec_from_file_location("export_v48", EXPORTERS_DIR / "22a_export_coreai_v48_prefill256.py")
v48 = importlib.util.module_from_spec(_s48); _s48.loader.exec_module(v48)

OUT_DIR = ROOT / "artifacts" / "coreai_full_llm_v49"
V48_DIR = ROOT / "artifacts" / "coreai_full_llm_v48"
RECEIPT = ROOT / "receipts" / "phase22_e061_v49_export.json"

GLOBAL_KV_CAP = 16384
LINEAR_STAGE_EPS = [("decode", 1), ("verify4", 4), ("prefill256", 256)]
EMBED_LENS_V49 = (1, 4, 6, 256)

BUNDLE_NAMES = {
    "embed": "Inkling2_Embed",
    "stage0": "Inkling2_Stage0_PreLoop",
    "stage1": "Inkling2_Stage1_LoopA",
    "stage2": "Inkling2_Stage2_LoopB",
    "stage3": "Inkling2_Stage3_PostHead",
    "dflash2": "Inkling2DFlash2",
}

STAGE_KERNELS_V49 = list({
    k.name: k for k in (
        list(v48.ALL_V48_KERNELS)
        + [v47.K_MSG_RMS_F16_V47, v47.K_MSG_RMS_F32_V47]
        + [
            v49.K_KV_SCONV_PREP_PAIR_V49_TREE, v49.K_DYN_SHORT_CONV_V49_TREE,
            v49.K_REL_ATTN_V49_TREE_SPLIT4, v49.K_REL_ATTN_V49_TREE_SPLIT8,
            v49.K_ATTN_EPILOGUE_V49_TREE, v49.K_MOE_EPILOGUE_V49_TREE,
            v49.K_Q8_LIN_V49_M6, v49.K_Q8_HEAD_V49_M6,
            v49.K_MSG_DOWN_V49_M6, v49.K_MSG_UP_P1_V49_M6,
        ]
    )
}.values())

DF2_KERNELS_V49 = list({
    k.name: k for k in (
        list(df2.ALL_DFLASH2_KERNELS)
        + list(v47.ALL_V47_KERNELS)
        + [v49.K_DF2_Q4_HEAD_P1_M5, v49.K_DF2_TOP16_P2_M5, v49.K_DF2_TREE_MARKOV_5]
    )
}.values())


def _q8_m6(mod: lib.Q8AffineLinear, inp: torch.Tensor) -> torch.Tensor:
    gx = (mod.n_out + 7) // 8
    return v49.K_Q8_LIN_V49_M6(
        inp, mod.w_q, mod.scales, mod.biases, mod.n_out, mod.k_in,
        threads_per_grid=(gx * 128, 1, 1), threads_per_thread_group=(128, 1, 1),
        result_shapes=[[6, mod.n_out]],
    )


def _run_decoder_layer_v49_tree6(
    lyr: lib.Inkling2CoreAIDecoderLayer,
    hidden, blocks, pos, messages_4, use_messages, kv_swa, kv_glob, lyr_swa_slot: int,
    c_k_in, c_v_in, c_a_in, c_m_in, tree_taps, tree_depths, tree_masks,
):
    L = 6
    h_f32 = hidden.float()
    if lyr.layer_idx > 0:
        n_q = lyr.attn_res_q.shape[0]
        ro = fk.K_DEPTH_READOUT(
            blocks, h_f32, lyr.attn_res_q, blocks.shape[0],
            threads_per_grid=(256, L, n_q), threads_per_thread_group=(256, 1, 1),
            result_shapes=[[L, n_q, lib.HIDDEN]],
        )
    else:
        ro = h_f32.unsqueeze(1)

    if lyr.is_loop:
        inp3 = (
            ro[:, 0:1, :].transpose(0, 1).expand(3, L, lib.HIDDEN).contiguous()
            if lyr.is_sliding else ro.transpose(0, 1).contiguous()
        )
        msg3 = messages_4[0:3]
        h3 = v49.K_MSG_DOWN_V49_M6(
            inp3, msg3, use_messages, lyr.qkv_down_w,
            threads_per_grid=(16 * 128, 3, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[3, L, 64]])
        y3 = v49.K_MSG_UP_P1_V49_M6(
            inp3, msg3, h3, use_messages, lyr.qkv_fg_w,
            threads_per_grid=(576 * 128, 3, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[3, L, lib.HIDDEN]])
        qkv_in = v47.K_MSG_RMS_F16_V47(
            y3, lyr.qkv_norm_w,
            threads_per_grid=(256, L, 3), threads_per_thread_group=(256, 1, 1), result_shapes=[[3, L, lib.HIDDEN]])
        q_in, k_in, v_in = qkv_in[0], qkv_in[1], qkv_in[2]
        qrg = _q8_m6(lyr.qrg_proj, q_in)
        sinks = torch.matmul(q_in, lyr.sink_w.T)
        k_raw = _q8_m6(lyr.k_proj, k_in)
        v_raw = _q8_m6(lyr.v_proj, v_in)
    elif lyr.is_sliding:
        n_in = lib.rms_norm(ro[:, 0, :], lyr.input_norm_w).to(torch.float16)
        qkv_all = _q8_m6(lyr.qkv_fused, n_in)
        qrg = qkv_all[:, :6528].contiguous()
        k_raw = qkv_all[:, 6528:7552].contiguous()
        v_raw = qkv_all[:, 7552:].contiguous()
        sinks = torch.matmul(n_in, lyr.sink_w.T)
    else:
        q_in = lib.rms_norm(ro[:, 0, :], lyr.q_norm_w).to(torch.float16)
        k_in = lib.rms_norm(ro[:, 1, :], lyr.k_norm_w).to(torch.float16)
        v_in = lib.rms_norm(ro[:, 2, :], lyr.v_norm_w).to(torch.float16)
        qrg = _q8_m6(lyr.qrg_proj, q_in)
        sinks = torch.matmul(q_in, lyr.sink_w.T)
        k_raw = _q8_m6(lyr.k_proj, k_in)
        v_raw = _q8_m6(lyr.v_proj, v_in)

    if lyr.is_sliding:
        k_new, v_new = v49.K_KV_SCONV_PREP_PAIR_V49_TREE(
            k_raw, v_raw, c_k_in, c_v_in, lyr.k_sconv.taps, lyr.v_sconv.taps, tree_taps,
            threads_per_grid=(16 * 32, 1, 1), threads_per_thread_group=(32, 1, 1),
            result_shapes=[[lib.KV_HEADS, L, lib.HEAD_DIM], [lib.KV_HEADS, L, lib.HEAD_DIM]])
    else:
        dyn_k = torch.matmul(k_in.float(), lyr.k_sconv.weight_proj_w.T).reshape(L, lib.KV_HEADS, 4).contiguous()
        pk_k = v49.K_DYN_SHORT_CONV_V49_TREE(
            k_raw, c_k_in, lyr.k_sconv.static_w_flat, dyn_k, tree_taps,
            threads_per_grid=(8 * 128, 1, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[L, lib.KV_DIM]])
        dyn_v = torch.matmul(v_in.float(), lyr.v_sconv.weight_proj_w.T).reshape(L, lib.KV_HEADS, 4).contiguous()
        pk_v = v49.K_DYN_SHORT_CONV_V49_TREE(
            v_raw, c_v_in, lyr.v_sconv.static_w_flat, dyn_v, tree_taps,
            threads_per_grid=(8 * 128, 1, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[L, lib.KV_DIM]])
        k_new = fk.K_KV_PREP(pk_k, 0, threads_per_grid=(8 * 32, L, 1), threads_per_thread_group=(32, 1, 1),
                             result_shapes=[[lib.KV_HEADS, L, lib.HEAD_DIM]])
        v_new = fk.K_KV_PREP(pk_v, 1, threads_per_grid=(8 * 32, L, 1), threads_per_thread_group=(32, 1, 1),
                             result_shapes=[[lib.KV_HEADS, L, lib.HEAD_DIM]])

    kvc = kv_swa if lyr.is_sliding else kv_glob
    slot_i = lyr_swa_slot if lyr.is_sliding else 0
    if lyr.window == 0:
        part, st = v49.K_REL_ATTN_V49_TREE_SPLIT8(
            qrg, kvc, k_new, v_new, lyr.q_scale_2d, lyr.rel_scale_2d, lyr.rel_proj,
            pos, tree_depths, tree_masks, slot_i, lyr.kv_cap, lyr.window,
            threads_per_grid=(24 * 128, L, 8), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[L, 24, 8, 128], [L, 24, 8, 2]])
        gated = v3.K_REL_ATTN_V3_REDUCE8(
            part, st, sinks, qrg,
            threads_per_grid=(24 * 128, L, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[L, lib.Q_DIM]])
    else:
        part, st = v49.K_REL_ATTN_V49_TREE_SPLIT4(
            qrg, kvc, k_new, v_new, lyr.q_scale_2d, lyr.rel_scale_2d, lyr.rel_proj,
            pos, tree_depths, tree_masks, slot_i, lyr.kv_cap, lyr.window,
            threads_per_grid=(24 * 128, L, 4), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[L, 24, 4, 128], [L, 24, 4, 2]])
        gated = v3.K_REL_ATTN_V3_REDUCE4(
            part, st, sinks, qrg,
            threads_per_grid=(24 * 128, L, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[L, lib.Q_DIM]])

    attn_out = _q8_m6(lyr.o_proj, gated)
    if lyr.is_block_boundary:
        new_blk = lib.unweighted_rms_norm(h_f32).unsqueeze(0)
        out_blocks = new_blk if blocks is None else torch.cat([blocks, new_blk], dim=0)
    else:
        out_blocks = blocks

    residual = v49.K_ATTN_EPILOGUE_V49_TREE(
        attn_out, hidden, c_a_in, lyr.attn_sconv.taps, tree_taps, 1 if lyr.is_block_boundary else 0,
        threads_per_grid=(18 * 128, 1, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[L, lib.HIDDEN]])

    mlp_base = fk.K_DEPTH_READOUT(
        out_blocks, residual, lyr.mlp_res_q, out_blocks.shape[0],
        threads_per_grid=(256, L, 1), threads_per_thread_group=(256, 1, 1), result_shapes=[[L, 1, lib.HIDDEN]])[:, 0, :]
    if lyr.is_loop:
        mb_1 = mlp_base.unsqueeze(0)
        hm = v49.K_MSG_DOWN_V49_M6(
            mb_1, messages_4[3:4], use_messages, lyr.mlp_down_w,
            threads_per_grid=(16 * 128, 1, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[1, L, 64]])
        ym = v49.K_MSG_UP_P1_V49_M6(
            mb_1, messages_4[3:4], hm, use_messages, lyr.mlp_fg_w,
            threads_per_grid=(576 * 128, 1, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[1, L, lib.HIDDEN]])
        mlp_in_f32 = v47.K_MSG_RMS_F32_V47(
            ym, lyr.mlp_norm_w,
            threads_per_grid=(256, L, 1), threads_per_thread_group=(256, 1, 1), result_shapes=[[1, L, lib.HIDDEN]])[0]
    else:
        mlp_in_f32 = lib.rms_norm(mlp_base, lyr.post_attn_norm_w)
    mlp_in_f16 = mlp_in_f32.to(torch.float16)

    rt = fk.K_ROUTER_TOP8(
        torch.matmul(mlp_in_f32, lyr.router_w.T), lyr.router_bias,
        threads_per_grid=(32, L, 1), threads_per_thread_group=(32, 1, 1), result_shapes=[[L, 16]])
    routes = L * lib.TOP_K
    exp_flat = rt[:, :lib.TOP_K].to(torch.int32).reshape(routes)
    r_weights = rt[:, lib.TOP_K:]

    if lyr.is_mxfp8:
        mid = v4.K_MXFP8_GU_V44_GRP16(
            mlp_in_f16, lyr.moe_w_gu, lyr.moe_s_gu, exp_flat, routes,
            threads_per_grid=(144 * 128, 128, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[routes, lib.INTERMEDIATE]])
        down = v4.K_MXFP8_DN_V44_GRP16(
            mid, lyr.moe_w_d, lyr.moe_s_d, exp_flat, routes,
            threads_per_grid=(288 * 128, 128, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[routes, lib.HIDDEN]])
    else:
        mid = v4.K_NVFP4_GU_V44_GRP16(
            mlp_in_f16, lyr.moe_w_gu, lyr.moe_s_gu, lyr.moe_gs_g, lyr.moe_gs_u, exp_flat, routes,
            threads_per_grid=(144 * 128, 128, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[routes, lib.INTERMEDIATE]])
        down = v4.K_NVFP4_DN_V44_GRP16(
            mid, lyr.moe_w_d, lyr.moe_s_d, lyr.moe_gs_d, exp_flat, routes,
            threads_per_grid=(288 * 128, 128, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[routes, lib.HIDDEN]])

    out_h, moe_raw = v49.K_MOE_EPILOGUE_V49_TREE(
        down, r_weights, residual, c_m_in, lyr.mlp_sconv.taps, tree_taps,
        threads_per_grid=(18 * 128, 1, 1), threads_per_thread_group=(128, 1, 1),
        result_shapes=[[L, lib.HIDDEN], [L, lib.HIDDEN]])
    return out_h, out_blocks, k_new, v_new, k_raw, v_raw, attn_out, moe_raw


class Stage0V49(v48.Stage0V48):
    def forward_tree6(self, hidden, pos, kv_swa, kv_glob, conv_kv, conv_hm, tree_taps, tree_depths, tree_masks):
        blocks, tap_5 = None, hidden
        nk_l, nv_l, rk_l, rv_l, ra_l, rm_l = [], [], [], [], [], []
        for idx, lyr in enumerate(self.layers):
            if idx == 5:
                tap_5 = hidden
            hidden, blocks, kn, vn, kr, vr, ra, rm = _run_decoder_layer_v49_tree6(
                lyr, hidden, blocks, pos, None, None, kv_swa, kv_glob, idx if idx < 5 else 0,
                conv_kv[idx, 0], conv_kv[idx, 1], conv_hm[idx, 0], conv_hm[idx, 1],
                tree_taps, tree_depths, tree_masks)
            nk_l.append(kn); nv_l.append(vn); rk_l.append(kr); rv_l.append(vr); ra_l.append(ra); rm_l.append(rm)
        return hidden, blocks, tap_5, *stg_v4._pack_stage_outputs(nk_l, nv_l, rk_l, rv_l, ra_l, rm_l)


class Stage1V49(v48.Stage1V48):
    def forward_tree6(self, hidden, blocks, pos, msgs, use_msg, kv_swa, kv_glob, conv_kv, conv_hm, tree_taps, tree_depths, tree_masks):
        tap_before_l11 = hidden
        nk_l, nv_l, rk_l, rv_l, ra_l, rm_l = [], [], [], [], [], []
        for idx, lyr in enumerate(self.layers):
            if idx == 5:
                tap_before_l11 = hidden
            hidden, blocks, kn, vn, kr, vr, ra, rm = _run_decoder_layer_v49_tree6(
                lyr, hidden, blocks, pos, msgs[idx], use_msg, kv_swa, kv_glob, idx if idx < 5 else 0,
                conv_kv[idx, 0], conv_kv[idx, 1], conv_hm[idx, 0], conv_hm[idx, 1],
                tree_taps, tree_depths, tree_masks)
            nk_l.append(kn); nv_l.append(vn); rk_l.append(kr); rv_l.append(vr); ra_l.append(ra); rm_l.append(rm)
        return hidden, blocks, tap_before_l11, *stg_v4._pack_stage_outputs(nk_l, nv_l, rk_l, rv_l, ra_l, rm_l)


class Stage2V49(v48.Stage2V48):
    def forward_tree6(self, hidden, blocks, pos, msgs, use_msg, kv_swa, kv_glob, conv_kv, conv_hm, tree_taps, tree_depths, tree_masks):
        tap_before_l17 = hidden
        nk_l, nv_l, rk_l, rv_l, ra_l, rm_l = [], [], [], [], [], []
        for idx, lyr in enumerate(self.layers):
            if idx == 5:
                tap_before_l17 = hidden
            hidden, blocks, kn, vn, kr, vr, ra, rm = _run_decoder_layer_v49_tree6(
                lyr, hidden, blocks, pos, msgs[idx], use_msg, kv_swa, kv_glob, idx if idx < 5 else 0,
                conv_kv[idx, 0], conv_kv[idx, 1], conv_hm[idx, 0], conv_hm[idx, 1],
                tree_taps, tree_depths, tree_masks)
            nk_l.append(kn); nv_l.append(vn); rk_l.append(kr); rv_l.append(vr); ra_l.append(ra); rm_l.append(rm)
        ro = fk.K_DEPTH_READOUT(
            blocks[2:3], hidden.float(), self.msg_query, 1,
            threads_per_grid=(256, 6, 48), threads_per_thread_group=(256, 1, 1), result_shapes=[[6, 48, lib.HIDDEN]])
        ro_12 = ro.reshape(6, 12, 4, lib.HIDDEN).permute(1, 2, 0, 3).contiguous()
        return hidden, blocks, tap_before_l17, ro_12[:6].contiguous(), ro_12[6:].contiguous(), *stg_v4._pack_stage_outputs(nk_l, nv_l, rk_l, rv_l, ra_l, rm_l)


class Stage3V49(v48.Stage3V48):
    def forward_tree6(self, hidden, blocks, pos, kv_swa, kv_glob, conv_kv, conv_hm, tree_taps, tree_depths, tree_masks):
        nk_l, nv_l, rk_l, rv_l, ra_l, rm_l = [], [], [], [], [], []
        for idx, lyr in enumerate(self.layers):
            hidden, blocks, kn, vn, kr, vr, ra, rm = _run_decoder_layer_v49_tree6(
                lyr, hidden, blocks, pos, None, None, kv_swa, kv_glob, idx if idx < 5 else 0,
                conv_kv[idx, 0], conv_kv[idx, 1], conv_hm[idx, 0], conv_hm[idx, 1],
                tree_taps, tree_depths, tree_masks)
            nk_l.append(kn); nv_l.append(vn); rk_l.append(kr); rv_l.append(vr); ra_l.append(ra); rm_l.append(rm)
        final_ro = fk.K_DEPTH_READOUT(
            blocks, hidden.float(), self.final_res_q, blocks.shape[0],
            threads_per_grid=(256, 6, 1), threads_per_thread_group=(256, 1, 1), result_shapes=[[6, 1, lib.HIDDEN]])[:, 0, :]
        tap_48 = lib.rms_norm(final_ro, self.final_norm_w).to(torch.float16)
        logits = v49.K_Q8_HEAD_V49_M6(
            tap_48, self.head_w, self.head_s, self.head_b, lib.UNPADDED_VOCAB, lib.HIDDEN,
            threads_per_grid=(((lib.UNPADDED_VOCAB + 7) // 8) * 128, 1, 1),
            threads_per_thread_group=(128, 1, 1), result_shapes=[[6, lib.UNPADDED_VOCAB]])
        return logits, tap_48, *stg_v4._pack_stage_outputs(nk_l, nv_l, rk_l, rv_l, ra_l, rm_l)


class DFlash2V49Core(v46.DFlash2V46Core):
    def run_propose_tree5(self, taps, ctx_pos, anchor_emb, anchor_id, df_kv_swa):
        h, nk, nv = self._run_backbone(taps, ctx_pos, anchor_emb, df_kv_swa)
        out_h = lib.rms_norm(h[1:6].float(), self.core.norm_w).to(torch.float16)
        pv, pi = v49.K_DF2_Q4_HEAD_P1_M5(
            out_h, self.core.head_w, self.core.head_s, self.core.head_b, lib.UNPADDED_VOCAB,
            threads_per_grid=(df2.DF_HEAD_BLOCKS * 128, 1, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[5, df2.DF_HEAD_BLOCKS, 16], [5, df2.DF_HEAD_BLOCKS, 16]])
        nt = df2.DF_HEAD_BLOCKS * 16
        un, ci = v49.K_DF2_TOP16_P2_M5(
            pv.reshape(5, nt).contiguous(), pi.reshape(5, nt).contiguous(), nt,
            threads_per_grid=(5 * 128, 1, 1), threads_per_thread_group=(128, 1, 1), result_shapes=[[5, 16], [5, 16]])
        hs = torch.matmul(out_h.float(), self.core.sel_h_proj_t)
        logp0, logp_mat = v49.K_DF2_TREE_MARKOV_5(
            hs, self.core.pred_cb, self.core.succ_cb, un, ci, anchor_id,
            threads_per_grid=(256, 65, 1), threads_per_thread_group=(256, 1, 1),
            result_shapes=[[16], [4, 16, 16]])
        return ci, logp0, logp_mat, nk, nv


def aot_compile_bundle(
    aimodel: Path,
    out_dir: Path,
    stem: str,
    arch: str = "auto",
    min_deployment_version: str = "27.3",
) -> tuple[bool, float, Path | None, str]:
    return lib.aot_compile_bundle(
        aimodel, out_dir, stem, arch=arch, min_deployment_version=min_deployment_version, preferred_compute="gpu"
    )


def export_one_bundle(kind: str, arch: str = "auto", min_deployment_version: str = "27.3") -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = BUNDLE_NAMES[kind]
    aimodel = OUT_DIR / f"{stem}.aimodel"
    t0 = time.perf_counter()
    idx = lib.load_m1_index()
    conv = TorchConverter()
    conv.register_custom_kernels(DF2_KERNELS_V49 if kind == "dflash2" else STAGE_KERNELS_V49)
    eps: list[str] = []

    pos0 = torch.zeros(1, dtype=torch.int32)
    um0 = torch.zeros(1, dtype=torch.float32)
    kv_swa0 = torch.zeros(5, 2, 8, lib.SWA_WINDOW, lib.HEAD_DIM, dtype=torch.float16)
    kv_glob0 = torch.zeros(1, 2, 8, GLOBAL_KV_CAP, lib.HEAD_DIM, dtype=torch.float16)
    ckv0 = torch.zeros(6, 2, 3, lib.KV_DIM, dtype=torch.float16)
    chm0 = torch.zeros(6, 2, 3, lib.HIDDEN, dtype=torch.float16)
    taps0 = torch.zeros(6, 3, dtype=torch.int32)
    dep0 = torch.arange(6, dtype=torch.int32)
    msk0 = torch.tensor([1, 3, 7, 15, 31, 63], dtype=torch.int32)

    if kind == "embed":
        core = stg_v3.Inkling2EmbedCore(idx).eval()
        for L in EMBED_LENS_V49:
            name = f"embed_{L}"
            ep = torch.export.export(core, (torch.zeros(L, dtype=torch.int32),), strict=False).run_decompositions(get_decomp_table())
            conv.add_exported_program(ep, entrypoint_name=name, input_names=["token_ids"], output_names=["hidden"])
            eps.append(name)
    elif kind == "stage0":
        core = Stage0V49(idx).eval()
        for name, L in LINEAR_STAGE_EPS:
            ex = (torch.zeros(L, lib.HIDDEN, dtype=torch.float16), pos0, kv_swa0, kv_glob0, ckv0, chm0)
            ep = torch.export.export(core, ex, strict=False).run_decompositions(get_decomp_table())
            conv.add_exported_program(
                ep, entrypoint_name=name,
                input_names=["hidden", "pos", "kv_swa", "kv_glob", "conv_kv", "conv_hm"],
                output_names=["hidden_out", "blocks_out", "tap_5", "new_k", "new_v", "raw_kv", "raw_hm"])
            eps.append(name)
        class _T0(nn.Module):
            def forward(self, hidden, pos, kv_swa, kv_glob, conv_kv, conv_hm, tree_taps, tree_depths, tree_masks):
                return core.forward_tree6(hidden, pos, kv_swa, kv_glob, conv_kv, conv_hm, tree_taps, tree_depths, tree_masks)
        ex6 = (torch.zeros(6, lib.HIDDEN, dtype=torch.float16), pos0, kv_swa0, kv_glob0, ckv0, chm0, taps0, dep0, msk0)
        ep6 = torch.export.export(_T0().eval(), ex6, strict=False).run_decompositions(get_decomp_table())
        conv.add_exported_program(
            ep6, entrypoint_name="verify6_tree",
            input_names=["hidden", "pos", "kv_swa", "kv_glob", "conv_kv", "conv_hm", "tree_taps", "tree_depths", "tree_masks"],
            output_names=["hidden_out", "blocks_out", "tap_5", "new_k", "new_v", "raw_kv", "raw_hm"])
        eps.append("verify6_tree")
    elif kind in ("stage1", "stage2"):
        is_s2 = (kind == "stage2")
        core = (Stage2V49 if is_s2 else Stage1V49)(idx).eval()
        n_blk = 2 if is_s2 else 1
        onames = (
            ["hidden_out", "blocks_out", "tap_before_l17", "next_msgs_s1", "next_msgs_s2", "new_k", "new_v", "raw_kv", "raw_hm"]
            if is_s2 else ["hidden_out", "blocks_out", "tap_before_l11", "new_k", "new_v", "raw_kv", "raw_hm"]
        )
        for name, L in LINEAR_STAGE_EPS:
            ex = (
                torch.zeros(L, lib.HIDDEN, dtype=torch.float16), torch.zeros(n_blk, L, lib.HIDDEN, dtype=torch.float32),
                pos0, torch.zeros(6, 4, L, lib.HIDDEN, dtype=torch.float32), um0, kv_swa0, kv_glob0, ckv0, chm0)
            ep = torch.export.export(core, ex, strict=False).run_decompositions(get_decomp_table())
            conv.add_exported_program(
                ep, entrypoint_name=name,
                input_names=["hidden", "blocks", "pos", "msgs", "use_msg", "kv_swa", "kv_glob", "conv_kv", "conv_hm"],
                output_names=onames)
            eps.append(name)
        class _T12(nn.Module):
            def forward(self, hidden, blocks, pos, msgs, use_msg, kv_swa, kv_glob, conv_kv, conv_hm, tree_taps, tree_depths, tree_masks):
                return core.forward_tree6(hidden, blocks, pos, msgs, use_msg, kv_swa, kv_glob, conv_kv, conv_hm, tree_taps, tree_depths, tree_masks)
        ex6 = (
            torch.zeros(6, lib.HIDDEN, dtype=torch.float16), torch.zeros(n_blk, 6, lib.HIDDEN, dtype=torch.float32),
            pos0, torch.zeros(6, 4, 6, lib.HIDDEN, dtype=torch.float32), um0, kv_swa0, kv_glob0, ckv0, chm0, taps0, dep0, msk0)
        ep6 = torch.export.export(_T12().eval(), ex6, strict=False).run_decompositions(get_decomp_table())
        conv.add_exported_program(
            ep6, entrypoint_name="verify6_tree",
            input_names=["hidden", "blocks", "pos", "msgs", "use_msg", "kv_swa", "kv_glob", "conv_kv", "conv_hm", "tree_taps", "tree_depths", "tree_masks"],
            output_names=onames)
        eps.append("verify6_tree")
    elif kind == "stage3":
        core = Stage3V49(idx).eval()
        for name, L in LINEAR_STAGE_EPS:
            ex = (torch.zeros(L, lib.HIDDEN, dtype=torch.float16), torch.zeros(3, L, lib.HIDDEN, dtype=torch.float32),
                  pos0, kv_swa0, kv_glob0, ckv0, chm0)
            ep = torch.export.export(core, ex, strict=False).run_decompositions(get_decomp_table())
            conv.add_exported_program(
                ep, entrypoint_name=name,
                input_names=["hidden", "blocks", "pos", "kv_swa", "kv_glob", "conv_kv", "conv_hm"],
                output_names=["logits", "tap_48", "new_k", "new_v", "raw_kv", "raw_hm"])
            eps.append(name)
        class _T3(nn.Module):
            def forward(self, hidden, blocks, pos, kv_swa, kv_glob, conv_kv, conv_hm, tree_taps, tree_depths, tree_masks):
                return core.forward_tree6(hidden, blocks, pos, kv_swa, kv_glob, conv_kv, conv_hm, tree_taps, tree_depths, tree_masks)
        ex6 = (torch.zeros(6, lib.HIDDEN, dtype=torch.float16), torch.zeros(3, 6, lib.HIDDEN, dtype=torch.float32),
               pos0, kv_swa0, kv_glob0, ckv0, chm0, taps0, dep0, msk0)
        ep6 = torch.export.export(_T3().eval(), ex6, strict=False).run_decompositions(get_decomp_table())
        conv.add_exported_program(
            ep6, entrypoint_name="verify6_tree",
            input_names=["hidden", "blocks", "pos", "kv_swa", "kv_glob", "conv_kv", "conv_hm", "tree_taps", "tree_depths", "tree_masks"],
            output_names=["logits", "tap_48", "new_k", "new_v", "raw_kv", "raw_hm"])
        eps.append("verify6_tree")
    elif kind == "dflash2":
        core = DFlash2V49Core(idx).eval()
        df_swa0 = torch.zeros(5, 2, 8, 2048, 128, dtype=torch.float16)
        anc_e0 = torch.zeros(1, lib.HIDDEN, dtype=torch.float16)
        anc_i0 = torch.zeros(1, dtype=torch.int32)
        class _WIng(nn.Module):
            def forward(self, taps, ctx_pos): return core.core.run_ingest(taps, ctx_pos)
        class _WP3(nn.Module):
            def forward(self, taps, ctx_pos, anchor_emb, anchor_id, df_kv_swa):
                return core.run_propose3(taps, ctx_pos, anchor_emb, anchor_id, df_kv_swa)
        class _WPT5(nn.Module):
            def forward(self, taps, ctx_pos, anchor_emb, anchor_id, df_kv_swa):
                return core.run_propose_tree5(taps, ctx_pos, anchor_emb, anchor_id, df_kv_swa)
        wi, wp3, wpt5 = _WIng().eval(), _WP3().eval(), _WPT5().eval()
        for c in (1, 4, 16, 64, 256):
            ep = torch.export.export(wi, (torch.zeros(4, c, lib.HIDDEN, dtype=torch.float16), pos0), strict=False).run_decompositions(get_decomp_table())
            conv.add_exported_program(ep, entrypoint_name=f"ingest_{c}", input_names=["taps", "ctx_pos"], output_names=["new_k", "new_v"])
            eps.append(f"ingest_{c}")
        for c in (1, 2, 3, 4):
            ep = torch.export.export(wp3, (torch.zeros(4, c, lib.HIDDEN, dtype=torch.float16), pos0, anc_e0, anc_i0, df_swa0), strict=False).run_decompositions(get_decomp_table())
            conv.add_exported_program(
                ep, entrypoint_name=f"propose3_c{c}",
                input_names=["taps", "ctx_pos", "anchor_emb", "anchor_id", "df_kv_swa"],
                output_names=["draft_tokens", "new_k", "new_v"])
            eps.append(f"propose3_c{c}")
        for c in range(1, 7):
            ep = torch.export.export(wpt5, (torch.zeros(4, c, lib.HIDDEN, dtype=torch.float16), pos0, anc_e0, anc_i0, df_swa0), strict=False).run_decompositions(get_decomp_table())
            conv.add_exported_program(
                ep, entrypoint_name=f"propose_tree_c{c}",
                input_names=["taps", "ctx_pos", "anchor_emb", "anchor_id", "df_kv_swa"],
                output_names=["cands", "logp0", "logp_mat", "new_k", "new_v"])
            eps.append(f"propose_tree_c{c}")

    prog = conv.to_coreai()
    del core; gc.collect()
    if aimodel.exists():
        shutil.rmtree(aimodel)
    prog.save_asset(aimodel)
    exp_s = round(time.perf_counter() - t0, 2)
    rss_gb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 3)
    del prog, conv; gc.collect()
    aot_ok, aot_s, aot_path, aot_err = aot_compile_bundle(
        aimodel, OUT_DIR, stem, arch=arch, min_deployment_version=min_deployment_version
    )
    aot_mb = v46.dir_mb(aot_path) if aot_path else 0.0
    print(f"[Turbo V4.9] {stem} ({arch}): ok={aot_ok} export={exp_s}s aot={aot_s}s size={aot_mb} MB rss={rss_gb} GB", flush=True)
    if aot_ok and aimodel.exists():
        shutil.rmtree(aimodel)
    if not aot_ok:
        raise RuntimeError(f"AOT failed ({stem}):\n{aot_err}")
    return {
        "kind": kind, "stem": stem, "arch": arch, "entrypoints": eps,
        "export_s": exp_s, "aot_s": aot_s, "aot_mb": aot_mb, "peak_rss_gb": rss_gb,
    }


def main() -> None:
    global OUT_DIR, RECEIPT
    ap = argparse.ArgumentParser(
        description="Export & AOT-compile Pure Apple Core AI Turbo V4.9 Tree-W6 for any Apple Silicon Mac (M2/M3/M4/M5)."
    )
    ap.add_argument("--one", choices=list(BUNDLE_NAMES.keys()), help="Export a single bundle in this process")
    ap.add_argument("--force", action="store_true", help="Re-export bundles even if .<arch>.aimodelc already exists")
    ap.add_argument(
        "--arch",
        default="auto",
        help="Target Core AI architecture ('auto' detects host Mac via AIModel.deviceArchitectureName, or pass h14c/h15c/h16c/h17c/all)",
    )
    ap.add_argument(
        "--min-deployment-version",
        default="27.3",
        help="Minimum macOS deployment version passed to coreai-build (keep 27.3 per Law #21 for specialized_model_0.mpsgraph)",
    )
    ap.add_argument(
        "--weights-dir",
        type=Path,
        default=None,
        help="Path to Inkling-2-Mini-Apple-Silicon-MLX (M1 NVFP4/MXFP8 + Q8 dense) directory",
    )
    ap.add_argument(
        "--dflash2-dir",
        type=Path,
        default=None,
        help="Path to incoai/Inkling-2-Mini-DFlash2 directory",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for compiled .<arch>.aimodelc bundles and quest_qproj_q8.bin",
    )
    ap.add_argument("--print-arch", action="store_true", help="Print the resolved Core AI target architecture and exit")
    args = ap.parse_args()

    resolved_arch = lib.detect_coreai_arch(args.arch)
    if args.print_arch:
        print(resolved_arch)
        return

    if args.weights_dir is not None:
        lib.M1_DIR = args.weights_dir.expanduser().resolve()
        os.environ["INKLING2_WEIGHTS_DIR"] = str(lib.M1_DIR)
    if args.dflash2_dir is not None:
        df2.DFLASH2_DIR = args.dflash2_dir.expanduser().resolve()
        os.environ["INKLING2_DFLASH2_DIR"] = str(df2.DFLASH2_DIR)
    if args.out_dir is not None:
        OUT_DIR = args.out_dir.expanduser().resolve()
        RECEIPT = OUT_DIR / "v49_export_receipt.json"

    if args.one:
        r = export_one_bundle(args.one, arch=resolved_arch, min_deployment_version=args.min_deployment_version)
        print("JSON_RESULT:" + json.dumps(r), flush=True)
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"[Turbo V4.9] Target arch={resolved_arch} min_deploy={args.min_deployment_version} "
        f"weights={lib.M1_DIR} dflash2={df2.DFLASH2_DIR} out={OUT_DIR}",
        flush=True,
    )
    meta = {
        "experiment": "E-061",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "arch": resolved_arch,
        "min_deployment_version": args.min_deployment_version,
        "out_dir": str(OUT_DIR),
        "global_kv_cap": GLOBAL_KV_CAP,
        "bundles": {},
    }
    child_env = os.environ.copy()
    child_env["INKLING2_WEIGHTS_DIR"] = str(lib.M1_DIR)
    child_env["INKLING2_DFLASH2_DIR"] = str(df2.DFLASH2_DIR)
    child_env["INKLING2_COREAI_ARCH"] = resolved_arch

    for kind in ("embed", "dflash2", "stage0", "stage1", "stage2", "stage3"):
        dest_aot = OUT_DIR / f"{BUNDLE_NAMES[kind]}.{resolved_arch}.aimodelc"
        if resolved_arch != "all" and dest_aot.exists() and not args.force:
            print(f"[Turbo V4.9] Reusing existing {dest_aot.name} ({v46.dir_mb(dest_aot)} MB)", flush=True)
            meta["bundles"][kind] = {"kind": kind, "stem": BUNDLE_NAMES[kind], "arch": resolved_arch, "aot_mb": v46.dir_mb(dest_aot), "reused": True}
            continue
        cmd = [
            sys.executable, __file__, "--one", kind,
            "--arch", resolved_arch,
            "--min-deployment-version", args.min_deployment_version,
            "--weights-dir", str(lib.M1_DIR),
            "--dflash2-dir", str(df2.DFLASH2_DIR),
            "--out-dir", str(OUT_DIR),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, env=child_env)
        print(r.stdout, end="", flush=True)
        if r.returncode != 0:
            raise RuntimeError(f"Export child failed ({kind}):\n{r.stderr[-2500:]}")
        jline = [l for l in r.stdout.splitlines() if l.startswith("JSON_RESULT:")][-1]
        meta["bundles"][kind] = json.loads(jline.split("JSON_RESULT:", 1)[1])

    qproj_src = V48_DIR / "quest_qproj_q8.bin"
    qproj_dst = OUT_DIR / "quest_qproj_q8.bin"
    if not qproj_dst.exists():
        if qproj_src.exists():
            os.link(qproj_src, qproj_dst)
            print(f"[Turbo V4.9] Hardlinked quest_qproj_q8.bin ({v46.dir_mb(qproj_dst)} MB)", flush=True)
        else:
            qproj_script = EXPORTERS_DIR / "24a_export_v48_quest_qproj.py"
            print(f"[Turbo V4.9] Exporting Virtual-Quest quest_qproj_q8.bin via {qproj_script.name}...", flush=True)
            subprocess.check_call([
                sys.executable, str(qproj_script),
                "--mlx-dir", str(lib.M1_DIR),
                "--out", str(qproj_dst),
            ])

    meta["total_bundle_gb"] = round(v46.dir_mb(OUT_DIR) / 1000.0, 2)
    RECEIPT.write_text(json.dumps(meta, indent=2))
    print(f"\n[Turbo V4.9] ALL BUNDLES READY -> {OUT_DIR} ({meta['total_bundle_gb']} GB) | Receipt -> {RECEIPT}", flush=True)


if __name__ == "__main__":
    main()
