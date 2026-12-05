#!/usr/bin/env python3
"""E-050: Export & AOT-Compile Pure Core AI Turbo V4.8 (`artifacts/coreai_full_llm_v48/`).
Leaves `v46/`, `v53/`, and `~/Models/Inkling2CoreAI/v46` 100% UNTOUCHED!

Combines:
  - 100% BIT-EXACT V4.6 decode/verify (`L ∈ {1, 4, 8, 16}`: V44_GRP16 MoE + Fused QKV + DFlash 2)
  - V5.3 M3 Max `apple9` HMMA + Counting-Sort BM=32 `prefill256` (`~350-500+ tok/s` prefill on Pi 2.6K tools!)
  - 16K (`16,384`) FP16 Stateless External-KV (`+256 MB` over 8K -> ~1.5 GB total process RAM, well under 20 GB Law #22!)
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
from coreai_torch import TorchConverter, get_decomp_table

import coreai_inkling2_fused_kernels as fk
import coreai_inkling2_lib as lib
import coreai_inkling2_stages as stg_v3
import coreai_inkling2_stages_v4 as stg_v4
import coreai_inkling2_stages_v53 as stg_v53
import coreai_inkling2_turbo_v4 as v4
import coreai_inkling2_v52_kernels as v52
import coreai_inkling2_v53_attn as v53a
import coreai_inkling2_v53_dense_moe as v53dm

lib.default_coreai_tmpdir()

_spec = importlib.util.spec_from_file_location("export_v46", EXPORTERS_DIR / "18e_export_coreai_v46.py")
v46 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v46)

OUT_DIR = ROOT / "artifacts" / "coreai_full_llm_v48"
V46_DIR = ROOT / "artifacts" / "coreai_full_llm_v46"
RECEIPT = ROOT / "receipts" / "phase19_e050_v48_export.json"

GLOBAL_KV_CAP = 16384
STAGE_EPS_V48 = [("decode", 1), ("verify4", 4), ("verify8", 8), ("verify16", 16), ("prefill256", 256)]
EMBED_LENS_V48 = (1, 4, 8, 16, 256)

BUNDLE_NAMES = {
    "embed": "Inkling2_Embed",
    "stage0": "Inkling2_Stage0_PreLoop",
    "stage1": "Inkling2_Stage1_LoopA",
    "stage2": "Inkling2_Stage2_LoopB",
    "stage3": "Inkling2_Stage3_PostHead",
}

ALL_V48_KERNELS = list({
    k.name: k for k in (
        list(stg_v4.ALL_V4_KERNELS)
        + list(v53dm.ALL_TURBO_V53_DENSE_MOE_KERNELS)
        + [v52.K_PREP_QR_V52, v53a.K_SWA_GQA3_V53]
    )
}.values())


def _prepare_v48_layers(layers: list[lib.Inkling2CoreAIDecoderLayer]) -> None:
    v46._prepare_v46_layers(layers)
    for lyr in layers:
        lyr.register_buffer("rel_proj_t", lyr.rel_proj.transpose(0, 1).contiguous())


def _run_decoder_layer_v48(
    lyr: lib.Inkling2CoreAIDecoderLayer,
    hidden, blocks, pos, messages_4, use_messages, kv_swa, kv_glob, lyr_swa_slot: int,
    c_k_in, c_v_in, c_a_in, c_m_in,
):
    L = hidden.shape[0]
    if L < 64:
        return v46._run_decoder_layer_v46(
            lyr, hidden, blocks, pos, messages_4, use_messages, kv_swa, kv_glob, lyr_swa_slot,
            c_k_in, c_v_in, c_a_in, c_m_in,
        )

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
        qkv_in = stg_v53._loop_msg_gate_prefill_v53(
            inp3, messages_4[0:3], use_messages, lyr.qkv_down_w, lyr.qkv_fg_w, lyr.qkv_norm_w
        ).to(torch.float16)
        q_in, k_in, v_in = qkv_in[0], qkv_in[1], qkv_in[2]
        qrg = stg_v53._q8_v53(lyr.qrg_proj, q_in)
        sinks = torch.matmul(q_in, lyr.sink_w.T)
        k_raw = stg_v53._q8_v53(lyr.k_proj, k_in)
        v_raw = stg_v53._q8_v53(lyr.v_proj, v_in)
    elif lyr.is_sliding:
        n_in = lib.rms_norm(ro[:, 0, :], lyr.input_norm_w).to(torch.float16)
        qkv_all = stg_v53._q8_v53(lyr.qkv_fused, n_in)
        qrg = qkv_all[:, :6528].contiguous()
        k_raw = qkv_all[:, 6528:7552].contiguous()
        v_raw = qkv_all[:, 7552:].contiguous()
        sinks = torch.matmul(n_in, lyr.sink_w.T)
    else:
        q_in = lib.rms_norm(ro[:, 0, :], lyr.q_norm_w).to(torch.float16)
        k_in = lib.rms_norm(ro[:, 1, :], lyr.k_norm_w).to(torch.float16)
        v_in = lib.rms_norm(ro[:, 2, :], lyr.v_norm_w).to(torch.float16)
        qrg = stg_v53._q8_v53(lyr.qrg_proj, q_in)
        sinks = torch.matmul(q_in, lyr.sink_w.T)
        k_raw = stg_v53._q8_v53(lyr.k_proj, k_in)
        v_raw = stg_v53._q8_v53(lyr.v_proj, v_in)
    n_tb = (L + 31) // 32
    if lyr.is_sliding:
        k_new, v_new = v53dm.K_KV_SCONV_2D_V53(
            k_raw, v_raw, c_k_in, c_v_in, lyr.k_sconv.taps, lyr.v_sconv.taps, L,
            threads_per_grid=(16 * 32, n_tb, 1), threads_per_thread_group=(32, 1, 1),
            result_shapes=[[lib.KV_HEADS, L, lib.HEAD_DIM], [lib.KV_HEADS, L, lib.HEAD_DIM]],
        )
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
        gated = v4.K_REL_ATTN_V4_EXT_SINGLE(
            qrg, kv_glob, k_new, v_new, lyr.q_scale_2d, lyr.rel_scale_2d, lyr.rel_proj,
            sinks, pos, 0, lyr.kv_cap, lyr.window,
            threads_per_grid=(24 * 128, L, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[L, lib.Q_DIM]],
        )

    attn_out = stg_v53._q8_v53(lyr.o_proj, gated)
    if lyr.is_block_boundary:
        new_blk = lib.unweighted_rms_norm(h_f32).unsqueeze(0)
        out_blocks = new_blk if blocks is None else torch.cat([blocks, new_blk], dim=0)
    else:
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
        mlp_in_f32 = stg_v53._loop_msg_gate_prefill_v53(
            mlp_base.unsqueeze(0), messages_4[3:4], use_messages, lyr.mlp_down_w, lyr.mlp_fg_w, lyr.mlp_norm_w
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


class Stage0V48(stg_v4.Inkling2Stage0V4Core):
    def __init__(self, idx_map: dict[str, str]) -> None:
        super().__init__(idx_map, global_kv_cap=GLOBAL_KV_CAP)
        _prepare_v48_layers(list(self.layers))

    def forward(self, hidden, pos, kv_swa, kv_glob, conv_kv, conv_hm):
        blocks, tap_5 = None, hidden
        nk_l, nv_l, rk_l, rv_l, ra_l, rm_l = [], [], [], [], [], []
        for idx, lyr in enumerate(self.layers):
            if idx == 5:
                tap_5 = hidden
            hidden, blocks, kn, vn, kr, vr, ra, rm = _run_decoder_layer_v48(
                lyr, hidden, blocks, pos, None, None, kv_swa, kv_glob, idx if idx < 5 else 0,
                conv_kv[idx, 0], conv_kv[idx, 1], conv_hm[idx, 0], conv_hm[idx, 1],
            )
            nk_l.append(kn); nv_l.append(vn); rk_l.append(kr); rv_l.append(vr); ra_l.append(ra); rm_l.append(rm)
        return hidden, blocks, tap_5, *stg_v4._pack_stage_outputs(nk_l, nv_l, rk_l, rv_l, ra_l, rm_l)


class Stage1V48(stg_v4.Inkling2Stage1V4Core):
    def __init__(self, idx_map: dict[str, str]) -> None:
        super().__init__(idx_map, global_kv_cap=GLOBAL_KV_CAP)
        _prepare_v48_layers(list(self.layers))

    def forward(self, hidden, blocks, pos, msgs, use_msg, kv_swa, kv_glob, conv_kv, conv_hm):
        tap_before_l11 = hidden
        nk_l, nv_l, rk_l, rv_l, ra_l, rm_l = [], [], [], [], [], []
        for idx, lyr in enumerate(self.layers):
            if idx == 5:
                tap_before_l11 = hidden
            hidden, blocks, kn, vn, kr, vr, ra, rm = _run_decoder_layer_v48(
                lyr, hidden, blocks, pos, msgs[idx], use_msg, kv_swa, kv_glob, idx if idx < 5 else 0,
                conv_kv[idx, 0], conv_kv[idx, 1], conv_hm[idx, 0], conv_hm[idx, 1],
            )
            nk_l.append(kn); nv_l.append(vn); rk_l.append(kr); rv_l.append(vr); ra_l.append(ra); rm_l.append(rm)
        return hidden, blocks, tap_before_l11, *stg_v4._pack_stage_outputs(nk_l, nv_l, rk_l, rv_l, ra_l, rm_l)


class Stage2V48(stg_v4.Inkling2Stage2V4Core):
    def __init__(self, idx_map: dict[str, str]) -> None:
        super().__init__(idx_map, global_kv_cap=GLOBAL_KV_CAP)
        _prepare_v48_layers(list(self.layers))

    def forward(self, hidden, blocks, pos, msgs, use_msg, kv_swa, kv_glob, conv_kv, conv_hm):
        L = hidden.shape[0]
        tap_before_l17 = hidden
        nk_l, nv_l, rk_l, rv_l, ra_l, rm_l = [], [], [], [], [], []
        for idx, lyr in enumerate(self.layers):
            if idx == 5:
                tap_before_l17 = hidden
            hidden, blocks, kn, vn, kr, vr, ra, rm = _run_decoder_layer_v48(
                lyr, hidden, blocks, pos, msgs[idx], use_msg, kv_swa, kv_glob, idx if idx < 5 else 0,
                conv_kv[idx, 0], conv_kv[idx, 1], conv_hm[idx, 0], conv_hm[idx, 1],
            )
            nk_l.append(kn); nv_l.append(vn); rk_l.append(kr); rv_l.append(vr); ra_l.append(ra); rm_l.append(rm)
        ro = fk.K_DEPTH_READOUT(
            blocks[2:3], hidden.float(), self.msg_query, 1,
            threads_per_grid=(256, L, 48), threads_per_thread_group=(256, 1, 1),
            result_shapes=[[L, 48, lib.HIDDEN]],
        )
        ro_12 = ro.reshape(L, 12, 4, lib.HIDDEN).permute(1, 2, 0, 3).contiguous()
        return (
            hidden, blocks, tap_before_l17, ro_12[:6].contiguous(), ro_12[6:].contiguous(),
            *stg_v4._pack_stage_outputs(nk_l, nv_l, rk_l, rv_l, ra_l, rm_l),
        )


class Stage3V48(stg_v4.Inkling2Stage3V4Core):
    def __init__(self, idx_map: dict[str, str]) -> None:
        super().__init__(idx_map, global_kv_cap=GLOBAL_KV_CAP)
        _prepare_v48_layers(list(self.layers))

    def forward(self, hidden, blocks, pos, kv_swa, kv_glob, conv_kv, conv_hm):
        L = hidden.shape[0]
        nk_l, nv_l, rk_l, rv_l, ra_l, rm_l = [], [], [], [], [], []
        for idx, lyr in enumerate(self.layers):
            hidden, blocks, kn, vn, kr, vr, ra, rm = _run_decoder_layer_v48(
                lyr, hidden, blocks, pos, None, None, kv_swa, kv_glob, idx if idx < 5 else 0,
                conv_kv[idx, 0], conv_kv[idx, 1], conv_hm[idx, 0], conv_hm[idx, 1],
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
            logits = hk(
                head_in, self.head_w, self.head_s, self.head_b, lib.UNPADDED_VOCAB, lib.HIDDEN,
                threads_per_grid=(((lib.UNPADDED_VOCAB + 31) // 32) * 128, 1, 1),
                threads_per_thread_group=(128, 1, 1), result_shapes=[[l_out, lib.UNPADDED_VOCAB]],
            )
        elif l_out in stg_v4.Q8_HEAD_BATCH:
            logits = stg_v4.Q8_HEAD_BATCH[l_out](
                head_in, self.head_w, self.head_s, self.head_b, lib.UNPADDED_VOCAB, lib.HIDDEN,
                threads_per_grid=(((lib.UNPADDED_VOCAB + 7) // 8) * 128, 1, 1),
                threads_per_thread_group=(128, 1, 1), result_shapes=[[l_out, lib.UNPADDED_VOCAB]],
            )
        else:
            logits = lib.K_Q8_HEAD_SOFTCAP(
                head_in, self.head_w, self.head_s, self.head_b, lib.UNPADDED_VOCAB, lib.HIDDEN,
                threads_per_grid=(((lib.UNPADDED_VOCAB + 7) // 8) * 128, 1, 1),
                threads_per_thread_group=(128, 1, 1), result_shapes=[[l_out, lib.UNPADDED_VOCAB]],
            )
        return logits, tap_48, *stg_v4._pack_stage_outputs(nk_l, nv_l, rk_l, rv_l, ra_l, rm_l)


def export_one_bundle(kind: str) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = BUNDLE_NAMES[kind]
    aimodel = OUT_DIR / f"{stem}.aimodel"
    t0 = time.perf_counter()
    idx = lib.load_m1_index()
    conv = TorchConverter()
    conv.register_custom_kernels(ALL_V48_KERNELS)
    eps: list[str] = []

    pos0 = torch.zeros(1, dtype=torch.int32)
    um0 = torch.zeros(1, dtype=torch.float32)
    kv_swa0 = torch.zeros(5, 2, 8, lib.SWA_WINDOW, lib.HEAD_DIM, dtype=torch.float16)
    kv_glob0 = torch.zeros(1, 2, 8, GLOBAL_KV_CAP, lib.HEAD_DIM, dtype=torch.float16)
    ckv0 = torch.zeros(6, 2, 3, lib.KV_DIM, dtype=torch.float16)
    chm0 = torch.zeros(6, 2, 3, lib.HIDDEN, dtype=torch.float16)

    if kind == "embed":
        core = stg_v3.Inkling2EmbedCore(idx).eval()
        for L in EMBED_LENS_V48:
            name = f"embed_{L}"
            ep = torch.export.export(core, (torch.zeros(L, dtype=torch.int32),), strict=False).run_decompositions(get_decomp_table())
            conv.add_exported_program(ep, entrypoint_name=name, input_names=["token_ids"], output_names=["hidden"])
            eps.append(name)
    elif kind == "stage0":
        core = Stage0V48(idx).eval()
        for name, L in STAGE_EPS_V48:
            ex = (torch.zeros(L, lib.HIDDEN, dtype=torch.float16), pos0, kv_swa0, kv_glob0, ckv0, chm0)
            ep = torch.export.export(core, ex, strict=False).run_decompositions(get_decomp_table())
            conv.add_exported_program(
                ep, entrypoint_name=name,
                input_names=["hidden", "pos", "kv_swa", "kv_glob", "conv_kv", "conv_hm"],
                output_names=["hidden_out", "blocks_out", "tap_5", "new_k", "new_v", "raw_kv", "raw_hm"],
            )
            eps.append(name)
    elif kind in ("stage1", "stage2"):
        is_s2 = (kind == "stage2")
        core = (Stage2V48 if is_s2 else Stage1V48)(idx).eval()
        n_blk = 2 if is_s2 else 1
        onames = (
            ["hidden_out", "blocks_out", "tap_before_l17", "next_msgs_s1", "next_msgs_s2", "new_k", "new_v", "raw_kv", "raw_hm"]
            if is_s2 else ["hidden_out", "blocks_out", "tap_before_l11", "new_k", "new_v", "raw_kv", "raw_hm"]
        )
        for name, L in STAGE_EPS_V48:
            ex = (
                torch.zeros(L, lib.HIDDEN, dtype=torch.float16),
                torch.zeros(n_blk, L, lib.HIDDEN, dtype=torch.float32),
                pos0, torch.zeros(6, 4, L, lib.HIDDEN, dtype=torch.float32), um0,
                kv_swa0, kv_glob0, ckv0, chm0,
            )
            ep = torch.export.export(core, ex, strict=False).run_decompositions(get_decomp_table())
            conv.add_exported_program(
                ep, entrypoint_name=name,
                input_names=["hidden", "blocks", "pos", "msgs", "use_msg", "kv_swa", "kv_glob", "conv_kv", "conv_hm"],
                output_names=onames,
            )
            eps.append(name)
    elif kind == "stage3":
        core = Stage3V48(idx).eval()
        for name, L in STAGE_EPS_V48:
            ex = (
                torch.zeros(L, lib.HIDDEN, dtype=torch.float16),
                torch.zeros(3, L, lib.HIDDEN, dtype=torch.float32),
                pos0, kv_swa0, kv_glob0, ckv0, chm0,
            )
            ep = torch.export.export(core, ex, strict=False).run_decompositions(get_decomp_table())
            conv.add_exported_program(
                ep, entrypoint_name=name,
                input_names=["hidden", "blocks", "pos", "kv_swa", "kv_glob", "conv_kv", "conv_hm"],
                output_names=["logits", "tap_48", "new_k", "new_v", "raw_kv", "raw_hm"],
            )
            eps.append(name)

    prog = conv.to_coreai()
    del core; gc.collect()
    if aimodel.exists():
        shutil.rmtree(aimodel)
    prog.save_asset(aimodel)
    exp_s = round(time.perf_counter() - t0, 2)
    rss_gb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 3)
    del prog, conv; gc.collect()
    aot_ok, aot_s, aot_path, aot_err = v46.aot_compile_h15c(aimodel, OUT_DIR, stem)
    aot_mb = v46.dir_mb(aot_path) if aot_path else 0.0
    print(f"[Turbo V4.8] {stem}: ok={aot_ok} export={exp_s}s aot={aot_s}s size={aot_mb} MB rss={rss_gb} GB", flush=True)
    if aot_ok and aimodel.exists():
        shutil.rmtree(aimodel)
    if not aot_ok:
        raise RuntimeError(f"AOT failed ({stem}):\n{aot_err}")
    return {"kind": kind, "stem": stem, "entrypoints": eps, "export_s": exp_s, "aot_s": aot_s, "aot_mb": aot_mb, "peak_rss_gb": rss_gb}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", choices=list(BUNDLE_NAMES.keys()))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.one:
        r = export_one_bundle(args.one)
        print("JSON_RESULT:" + json.dumps(r), flush=True)
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df2_dst = OUT_DIR / "Inkling2DFlash2.h15c.aimodelc"
    if not df2_dst.exists():
        shutil.copytree(V46_DIR / "Inkling2DFlash2.h15c.aimodelc", df2_dst)
        print(f"[Turbo V4.8] Copied Inkling2DFlash2.h15c.aimodelc ({v46.dir_mb(df2_dst)} MB)", flush=True)

    meta = {
        "experiment": "E-050",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "out_dir": str(OUT_DIR),
        "global_kv_cap": GLOBAL_KV_CAP,
        "bundles": {},
    }
    for kind in ("embed", "stage0", "stage1", "stage2", "stage3"):
        dest_aot = OUT_DIR / f"{BUNDLE_NAMES[kind]}.h15c.aimodelc"
        if dest_aot.exists() and not args.force:
            print(f"[Turbo V4.8] Reusing existing {dest_aot.name} ({v46.dir_mb(dest_aot)} MB)", flush=True)
            meta["bundles"][kind] = {"kind": kind, "stem": BUNDLE_NAMES[kind], "aot_mb": v46.dir_mb(dest_aot), "reused": True}
            continue
        r = subprocess.run([sys.executable, __file__, "--one", kind], capture_output=True, text=True)
        print(r.stdout, end="", flush=True)
        if r.returncode != 0:
            raise RuntimeError(f"Export child failed ({kind}):\n{r.stderr[-1500:]}")
        jline = [l for l in r.stdout.splitlines() if l.startswith("JSON_RESULT:")][-1]
        meta["bundles"][kind] = json.loads(jline.split("JSON_RESULT:", 1)[1])

    meta["total_bundle_gb"] = round(v46.dir_mb(OUT_DIR) / 1000.0, 2)
    RECEIPT.write_text(json.dumps(meta, indent=2))
    print(f"\n[Turbo V4.8] ALL BUNDLES READY -> {OUT_DIR} ({meta['total_bundle_gb']} GB) | Receipt -> {RECEIPT}", flush=True)


if __name__ == "__main__":
    main()
