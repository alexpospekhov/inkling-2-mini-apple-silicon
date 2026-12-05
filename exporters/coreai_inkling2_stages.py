#!/usr/bin/env python3
"""Full 26.4B Inkling-2-Mini 6-bundle Core AI Stage Modules (E-032 .. E-034):
  1. Inkling2_Embed          (embed_tokens Q8 + embed_norm)
  2. Inkling2_Stage0_PreLoop (L0..L5, tap_5)
  3. Inkling2_Stage1_LoopA   (L6..L11, tap_before_l11 -> tap_23 on pass 1)
  4. Inkling2_Stage2_LoopB   (L12..L17 + message_input 48-query readout, tap_before_l17 -> tap_41 on pass 2)
  5. Inkling2_Stage3_PostHead(L18..L23 + final_input + norm + Q8 lm_head FP32 softcap 30.0, tap_48)
  6. Inkling2DSpark          (3L dense Q4 drafter + folded Q4 draft/Markov heads -> [2] int32 drafts)

All stages support multi-entrypoint weight deduplication (decode L=1, verify3 L=3, prefill32 L=32)
and MUST be AOT-compiled with `--min-deployment-version 27.3 --architecture h15c` (D-024 law).
"""
from __future__ import annotations

import math
import os
from pathlib import Path

os.environ.setdefault("USE_OS_COREAI", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from coreai_torch import TorchMetalKernel
from safetensors import safe_open

import coreai_inkling2_lib as lib

# ---------------------------------------------------------------------------
# Additional Metal Kernels for DSpark (Q4 Affine g=64 F16/F32 + Bidir Attn)
# ---------------------------------------------------------------------------
Q4_LINEAR_F16_MSL = """
    const uint tok = tgid.y;
    const uint lane = lane_id;
    const uint first = (tgid.x * 4u + sg_id) * 2u;
    if (first >= uint(n_out)) return;
    float s0 = 0.0f, s1 = 0.0f;
    const bool has1 = (first + 1u) < uint(n_out);
    for (uint col = lane * 8u; col < uint(k_in); col += 256u) {
        half4 x0(x[col+0u, tok], x[col+1u, tok], x[col+2u, tok], x[col+3u, tok]);
        half4 x1(x[col+4u, tok], x[col+5u, tok], x[col+6u, tok], x[col+7u, tok]);
        float xsum = float(x0.x) + float(x0.y) + float(x0.z) + float(x0.w)
                   + float(x1.x) + float(x1.y) + float(x1.z) + float(x1.w);
        const uint w_off = col >> 3;
        const uint g = col >> 6;
        uint w0 = as_type<uint>(w_q[w_off, first]);
        float d0 = float(x0.x)*float(w0 & 15u)       + float(x0.y)*float((w0>>4)&15u)
                 + float(x0.z)*float((w0>>8)&15u)    + float(x0.w)*float((w0>>12)&15u)
                 + float(x1.x)*float((w0>>16)&15u)   + float(x1.y)*float((w0>>20)&15u)
                 + float(x1.z)*float((w0>>24)&15u)   + float(x1.w)*float((w0>>28)&15u);
        s0 = fma(d0, float(scales[g, first]), fma(xsum, float(biases[g, first]), s0));
        if (has1) {
            uint r1 = first + 1u;
            uint u0 = as_type<uint>(w_q[w_off, r1]);
            float d1 = float(x0.x)*float(u0 & 15u)     + float(x0.y)*float((u0>>4)&15u)
                     + float(x0.z)*float((u0>>8)&15u)  + float(x0.w)*float((u0>>12)&15u)
                     + float(x1.x)*float((u0>>16)&15u) + float(x1.y)*float((u0>>20)&15u)
                     + float(x1.z)*float((u0>>24)&15u) + float(x1.w)*float((u0>>28)&15u);
            s1 = fma(d1, float(scales[g, r1]), fma(xsum, float(biases[g, r1]), s1));
        }
    }
    float v0 = simd_sum(s0), v1 = simd_sum(s1);
    if (lane == 0u) {
        out[first, tok] = half(v0);
        if (has1) out[first + 1u, tok] = half(v1);
    }
"""

Q4_LINEAR_F32_MSL = """
    const uint tok = tgid.y;
    const uint lane = lane_id;
    const uint first = (tgid.x * 4u + sg_id) * 2u;
    if (first >= uint(n_out)) return;
    float s0 = 0.0f, s1 = 0.0f;
    const bool has1 = (first + 1u) < uint(n_out);
    for (uint col = lane * 8u; col < uint(k_in); col += 256u) {
        half4 x0(x[col+0u, tok], x[col+1u, tok], x[col+2u, tok], x[col+3u, tok]);
        half4 x1(x[col+4u, tok], x[col+5u, tok], x[col+6u, tok], x[col+7u, tok]);
        float xsum = float(x0.x) + float(x0.y) + float(x0.z) + float(x0.w)
                   + float(x1.x) + float(x1.y) + float(x1.z) + float(x1.w);
        const uint w_off = col >> 3;
        const uint g = col >> 6;
        uint w0 = as_type<uint>(w_q[w_off, first]);
        float d0 = float(x0.x)*float(w0 & 15u)       + float(x0.y)*float((w0>>4)&15u)
                 + float(x0.z)*float((w0>>8)&15u)    + float(x0.w)*float((w0>>12)&15u)
                 + float(x1.x)*float((w0>>16)&15u)   + float(x1.y)*float((w0>>20)&15u)
                 + float(x1.z)*float((w0>>24)&15u)   + float(x1.w)*float((w0>>28)&15u);
        s0 = fma(d0, float(scales[g, first]), fma(xsum, float(biases[g, first]), s0));
        if (has1) {
            uint r1 = first + 1u;
            uint u0 = as_type<uint>(w_q[w_off, r1]);
            float d1 = float(x0.x)*float(u0 & 15u)     + float(x0.y)*float((u0>>4)&15u)
                     + float(x0.z)*float((u0>>8)&15u)  + float(x0.w)*float((u0>>12)&15u)
                     + float(x1.x)*float((u0>>16)&15u) + float(x1.y)*float((u0>>20)&15u)
                     + float(x1.z)*float((u0>>24)&15u) + float(x1.w)*float((u0>>28)&15u);
            s1 = fma(d1, float(scales[g, r1]), fma(xsum, float(biases[g, r1]), s1));
        }
    }
    float v0 = simd_sum(s0), v1 = simd_sum(s1);
    if (lane == 0u) {
        out[first, tok] = v0;
        if (has1) out[first + 1u, tok] = v1;
    }
"""

DSPARK_BIDIR_ATTN_MSL = """
    const uint h = tgid.x * 4u + sg_id;
    const uint tok = tgid.y;
    const uint lane = lane_id;
    if (h >= 24u) return;
    const uint kv_h = h / 3u;
    const uint d0 = lane * 4u;
    const float q0 = float(q_blk[d0+0u, h, tok]);
    const float q1 = float(q_blk[d0+1u, h, tok]);
    const float q2 = float(q_blk[d0+2u, h, tok]);
    const float q3 = float(q_blk[d0+3u, h, tok]);
    float row_max = -1e30f;
    float row_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const int clen = int(ctx_len[0]);
    const int first_k = (window > 0) ? max(0, clen - window) : 0;
    for (int key = first_k; key < clen; ++key) {
        const uint slot = (window > 0) ? uint(key % cap) : uint(key);
        float qk = q0 * float(k_cache[d0+0u, slot, kv_h])
                 + q1 * float(k_cache[d0+1u, slot, kv_h])
                 + q2 * float(k_cache[d0+2u, slot, kv_h])
                 + q3 * float(k_cache[d0+3u, slot, kv_h]);
        float score = simd_sum(qk) * 0.08838834764831845f;
        float nm = max(row_max, score);
        float al = metal::precise::exp(row_max - nm);
        float p = metal::precise::exp(score - nm);
        row_sum = row_sum * al + p;
        row_max = nm;
        a0 = fma(p, float(v_cache[d0+0u, slot, kv_h]), a0 * al);
        a1 = fma(p, float(v_cache[d0+1u, slot, kv_h]), a1 * al);
        a2 = fma(p, float(v_cache[d0+2u, slot, kv_h]), a2 * al);
        a3 = fma(p, float(v_cache[d0+3u, slot, kv_h]), a3 * al);
    }
    for (uint b = 0u; b < 8u; ++b) {
        float qk = q0 * float(k_blk[d0+0u, kv_h, b])
                 + q1 * float(k_blk[d0+1u, kv_h, b])
                 + q2 * float(k_blk[d0+2u, kv_h, b])
                 + q3 * float(k_blk[d0+3u, kv_h, b]);
        float score = simd_sum(qk) * 0.08838834764831845f;
        float nm = max(row_max, score);
        float al = metal::precise::exp(row_max - nm);
        float p = metal::precise::exp(score - nm);
        row_sum = row_sum * al + p;
        row_max = nm;
        a0 = fma(p, float(v_blk[d0+0u, kv_h, b]), a0 * al);
        a1 = fma(p, float(v_blk[d0+1u, kv_h, b]), a1 * al);
        a2 = fma(p, float(v_blk[d0+2u, kv_h, b]), a2 * al);
        a3 = fma(p, float(v_blk[d0+3u, kv_h, b]), a3 * al);
    }
    const float inv_s = 1.0f / row_sum;
    const uint base = h * 128u + d0;
    out[base+0u, tok] = half(a0 * inv_s);
    out[base+1u, tok] = half(a1 * inv_s);
    out[base+2u, tok] = half(a2 * inv_s);
    out[base+3u, tok] = half(a3 * inv_s);
"""

def _ref_q4_linear(
    x: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, n_out: int, k_in: int, out_f32: bool
) -> torch.Tensor:
    dt = torch.float32 if out_f32 else torch.float16
    if torch._subclasses.fake_tensor.is_fake(x):
        return torch.empty((x.shape[0], n_out), dtype=dt, device=x.device)
    nib = torch.stack([(w_q >> (4 * b)) & 0xF for b in range(8)], dim=-1).reshape(n_out, k_in).float()
    w = nib * scales.float().repeat_interleave(64, dim=-1) + biases.float().repeat_interleave(64, dim=-1)
    return (x.float() @ w.T).to(dt)


def _ref_q4_linear_f16(
    x: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, n_out: int, k_in: int
) -> torch.Tensor:
    return _ref_q4_linear(x, w_q, scales, biases, n_out, k_in, False)


def _ref_q4_linear_f32(
    x: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, n_out: int, k_in: int
) -> torch.Tensor:
    return _ref_q4_linear(x, w_q, scales, biases, n_out, k_in, True)


def _ref_dspark_attn(
    q_blk: torch.Tensor, k_blk: torch.Tensor, v_blk: torch.Tensor,
    k_cache: torch.Tensor, v_cache: torch.Tensor, ctx_len: torch.Tensor, cap: int, window: int,
) -> torch.Tensor:
    if torch._subclasses.fake_tensor.is_fake(q_blk):
        return torch.empty((8, lib.Q_DIM), dtype=torch.float16, device=q_blk.device)
    clen = int(ctx_len.item())
    first_k = max(0, clen - window) if window > 0 else 0
    scale = 1.0 / math.sqrt(lib.HEAD_DIM)
    if clen > first_k:
        slots = [k % cap if window > 0 else k for k in range(first_k, clen)]
        kc = k_cache[:, slots, :].float()  # [8, C, 128]
        vc = v_cache[:, slots, :].float()
        ka = torch.cat([kc, k_blk.transpose(0, 1).float()], dim=1)  # [8, C+8, 128]
        va = torch.cat([vc, v_blk.transpose(0, 1).float()], dim=1)
    else:
        ka = k_blk.transpose(0, 1).float()
        va = v_blk.transpose(0, 1).float()
    ka24 = ka.repeat_interleave(3, dim=0)  # [24, K, 128]
    va24 = va.repeat_interleave(3, dim=0)
    qf = q_blk.transpose(0, 1).float()  # [24, 8, 128]
    sc = torch.bmm(qf, ka24.transpose(1, 2)) * scale  # [24, 8, K]
    probs = F.softmax(sc, dim=-1)
    out = torch.bmm(probs, va24).transpose(0, 1).reshape(8, lib.Q_DIM)
    return out.to(torch.float16)


K_Q4_LINEAR_F16 = TorchMetalKernel(
    "inkling2_q4_affine_f16",
    ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"],
    Q4_LINEAR_F16_MSL, _ref_q4_linear_f16, lib.METAL_PARAMS_SG, lib.INKLING2_HELPER_MSL,
)
K_Q4_LINEAR_F32 = TorchMetalKernel(
    "inkling2_q4_affine_f32",
    ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"],
    Q4_LINEAR_F32_MSL, _ref_q4_linear_f32, lib.METAL_PARAMS_SG, lib.INKLING2_HELPER_MSL,
)
K_DSPARK_ATTN = TorchMetalKernel(
    "inkling2_dspark_bidir_attn",
    ["q_blk", "k_blk", "v_blk", "k_cache", "v_cache", "ctx_len", "cap", "window"], ["out"],
    DSPARK_BIDIR_ATTN_MSL, _ref_dspark_attn, lib.METAL_PARAMS_SG, lib.INKLING2_HELPER_MSL,
)

ALL_STAGE_KERNELS = lib.ALL_CUSTOM_KERNELS + [K_Q4_LINEAR_F16, K_Q4_LINEAR_F32, K_DSPARK_ATTN]


class Q4AffineLinear(nn.Module):
    def __init__(self, w_q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, out_f32: bool = False) -> None:
        super().__init__()
        self.n_out = int(w_q.shape[0])
        self.k_in = int(w_q.shape[1]) * 8
        self.out_f32 = out_f32
        self.register_buffer("w_q", w_q.view(torch.int32).contiguous())
        self.register_buffer("scales", scales.to(torch.float16).contiguous())
        self.register_buffer("biases", biases.to(torch.float16).contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[0]
        groups_x = (self.n_out + 7) // 8
        kern = K_Q4_LINEAR_F32 if self.out_f32 else K_Q4_LINEAR_F16
        return kern(
            x, self.w_q, self.scales, self.biases, self.n_out, self.k_in,
            threads_per_grid=(groups_x * 128, seq_len, 1),
            threads_per_thread_group=(128, 1, 1),
            result_shapes=[[seq_len, self.n_out]],
        )


def quantize_affine_q4_g64(w_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact MLX-equivalent 4-bit unsigned affine group_size=64 packing."""
    n_out, k_in = w_f32.shape
    assert k_in % 64 == 0
    g = w_f32.reshape(n_out, k_in // 64, 64)
    lo = g.amin(dim=-1, keepdim=True)
    hi = g.amax(dim=-1, keepdim=True)
    scale = torch.clamp((hi - lo) / 15.0, min=1e-8)
    q = torch.clamp(torch.round((g - lo) / scale), 0, 15).to(torch.int32)
    q8 = q.reshape(n_out, k_in // 8, 8)
    packed = torch.zeros((n_out, k_in // 8), dtype=torch.int32)
    for b in range(8):
        packed |= q8[:, :, b] << (4 * b)
    return packed.contiguous(), scale.squeeze(-1).to(torch.float16).contiguous(), lo.squeeze(-1).to(torch.float16).contiguous()


# ---------------------------------------------------------------------------
# Bundle 1: Embed (embed_tokens Q8 + embed_norm)
# ---------------------------------------------------------------------------
class Inkling2EmbedCore(nn.Module):
    def __init__(self, idx_map: dict[str, str]) -> None:
        super().__init__()
        w, s, b = lib.load_q8_packed("language_model.model.embed_tokens", idx_map)
        self.register_buffer("w_q", w)
        self.register_buffer("scales", s)
        self.register_buffer("biases", b)
        self.register_buffer(
            "embed_norm_w",
            lib.get_m1_tensor("language_model.model.embed_norm.weight", idx_map, torch.float32).contiguous(),
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        seq_len = token_ids.shape[0]
        raw = lib.K_Q8_EMBED(
            token_ids, self.w_q, self.scales, self.biases,
            threads_per_grid=(18 * 128, seq_len, 1),
            threads_per_thread_group=(128, 1, 1),
            result_shapes=[[seq_len, lib.HIDDEN]],
        )
        return lib.rms_norm(raw, self.embed_norm_w).to(torch.float16)


def _set_stage_seq_len(layers: list[lib.Inkling2CoreAIDecoderLayer], seq_len: int, seq_off: torch.Tensor) -> None:
    for lyr in layers:
        lyr.seq_len = seq_len
        lyr.seq_offsets = seq_off


def _stage_slots(pos: torch.Tensor, seq_off: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute int64 SWA & Global KV slot indices ONCE per 6-layer stage (avoids 48x div/mod/cast!)."""
    p_idx = pos + seq_off
    swa = (p_idx - torch.div(p_idx, lib.SWA_WINDOW, rounding_mode="floor") * lib.SWA_WINDOW).to(torch.int64)
    return swa, p_idx.to(torch.int64)


# ---------------------------------------------------------------------------
# Bundle 2: Stage 0 Pre-Loop (L0..L5, tap_5 before L5)
# ---------------------------------------------------------------------------
class Inkling2Stage0Core(nn.Module):
    def __init__(self, idx_map: dict[str, str], global_kv_cap: int = 8192) -> None:
        super().__init__()
        self.layer_ids = list(range(0, 6))
        for i in self.layer_ids:
            setattr(self, f"l{i}", lib.Inkling2CoreAIDecoderLayer(i, idx_map, seq_len=1, global_kv_cap=global_kv_cap))

    def _layers(self) -> list[lib.Inkling2CoreAIDecoderLayer]:
        return [getattr(self, f"l{i}") for i in self.layer_ids]

    def run_L(self, hidden: torch.Tensor, pos: torch.Tensor, seq_len: int, seq_off: torch.Tensor):
        _set_stage_seq_len(self._layers(), seq_len, seq_off)
        slots_swa, slots_glob = _stage_slots(pos, seq_off)
        blocks = None
        tap_5 = hidden
        for i in self.layer_ids:
            if i == 5:
                tap_5 = hidden
            hidden, blocks = getattr(self, f"l{i}")(hidden, blocks, pos, slots_swa=slots_swa, slots_glob=slots_glob)
        assert blocks is not None
        return hidden, blocks, tap_5


# ---------------------------------------------------------------------------
# Bundle 3: Stage 1 Loop A (L6..L11, tap_before_l11 -> tap_23 on pass 1)
# ---------------------------------------------------------------------------
class Inkling2Stage1Core(nn.Module):
    def __init__(self, idx_map: dict[str, str], global_kv_cap: int = 8192) -> None:
        super().__init__()
        self.layer_ids = list(range(6, 12))
        for i in self.layer_ids:
            setattr(self, f"l{i}", lib.Inkling2CoreAIDecoderLayer(i, idx_map, seq_len=1, global_kv_cap=global_kv_cap))

    def _layers(self) -> list[lib.Inkling2CoreAIDecoderLayer]:
        return [getattr(self, f"l{i}") for i in self.layer_ids]

    def run_L(
        self, hidden: torch.Tensor, blocks: torch.Tensor, pos: torch.Tensor,
        msgs: torch.Tensor, use_msg: torch.Tensor, seq_len: int, seq_off: torch.Tensor,
    ):
        _set_stage_seq_len(self._layers(), seq_len, seq_off)
        slots_swa, slots_glob = _stage_slots(pos, seq_off)
        tap_before_l11 = hidden
        for k, i in enumerate(self.layer_ids):
            if i == 11:
                tap_before_l11 = hidden
            hidden, blocks = getattr(self, f"l{i}")(hidden, blocks, pos, msgs[k], use_msg, slots_swa=slots_swa, slots_glob=slots_glob)
        return hidden, blocks, tap_before_l11


# ---------------------------------------------------------------------------
# Bundle 4: Stage 2 Loop B (L12..L17 + message_input cross-pass readout)
# ---------------------------------------------------------------------------
class Inkling2Stage2Core(nn.Module):
    def __init__(self, idx_map: dict[str, str], global_kv_cap: int = 8192) -> None:
        super().__init__()
        self.layer_ids = list(range(12, 18))
        for i in self.layer_ids:
            setattr(self, f"l{i}", lib.Inkling2CoreAIDecoderLayer(i, idx_map, seq_len=1, global_kv_cap=global_kv_cap))
        # message_input.query: [12, 4, 2304] -> [48, 2304] FP32
        mq = lib.get_m1_tensor("language_model.model.message_input.query", idx_map, torch.float32)
        self.register_buffer("msg_query", mq.reshape(48, lib.HIDDEN).contiguous())

    def _layers(self) -> list[lib.Inkling2CoreAIDecoderLayer]:
        return [getattr(self, f"l{i}") for i in self.layer_ids]

    def run_L(
        self, hidden: torch.Tensor, blocks: torch.Tensor, pos: torch.Tensor,
        msgs: torch.Tensor, use_msg: torch.Tensor, seq_len: int, seq_off: torch.Tensor,
    ):
        _set_stage_seq_len(self._layers(), seq_len, seq_off)
        slots_swa, slots_glob = _stage_slots(pos, seq_off)
        tap_before_l17 = hidden
        for k, i in enumerate(self.layer_ids):
            if i == 17:
                tap_before_l17 = hidden
            hidden, blocks = getattr(self, f"l{i}")(hidden, blocks, pos, msgs[k], use_msg, slots_swa=slots_swa, slots_glob=slots_glob)
        # Cross-pass message readout (Inkling2AppleModel.swift:109-118) via fused K_DEPTH_READOUT (48 TGs in parallel!):
        bank = blocks[2:3]
        ro = lib.fk.K_DEPTH_READOUT(
            bank, hidden.float(), self.msg_query, 1,
            threads_per_grid=(256, seq_len, 48), threads_per_thread_group=(256, 1, 1),
            result_shapes=[[seq_len, 48, lib.HIDDEN]],
        )
        ro_12 = ro.reshape(seq_len, 12, 4, lib.HIDDEN).permute(1, 2, 0, 3).contiguous()  # [12, 4, L, 2304]
        next_msgs_s1 = ro_12[:6].contiguous()
        next_msgs_s2 = ro_12[6:].contiguous()
        return hidden, blocks, tap_before_l17, next_msgs_s1, next_msgs_s2


# ---------------------------------------------------------------------------
# Bundle 5: Stage 3 Post-Loop + Final AttnRes + Norm + Q8 LM Head (softcap 30)
# ---------------------------------------------------------------------------
class Inkling2Stage3Core(nn.Module):
    def __init__(self, idx_map: dict[str, str], global_kv_cap: int = 8192) -> None:
        super().__init__()
        self.layer_ids = list(range(18, 24))
        for i in self.layer_ids:
            setattr(self, f"l{i}", lib.Inkling2CoreAIDecoderLayer(i, idx_map, seq_len=1, global_kv_cap=global_kv_cap))
        fq = lib.get_m1_tensor("language_model.model.final_input.query", idx_map, torch.float32)
        self.register_buffer("final_res_q", fq.reshape(1, lib.HIDDEN).contiguous())
        self.register_buffer(
            "final_norm_w",
            lib.get_m1_tensor("language_model.model.norm.weight", idx_map, torch.float32).contiguous(),
        )
        # Load Q8 LM head sidecar (492 MB vs 926 MB BF16, 133.83 dB IEEE-754 FP64!) & slice unpadded vocab 200058
        with safe_open(lib.M1_DIR / "lm_head_q8.safetensors", framework="pt") as f:
            w_h = f.get_tensor("lm_head.weight")[:lib.UNPADDED_VOCAB].view(torch.int32).contiguous()
            s_h = f.get_tensor("lm_head.scales")[:lib.UNPADDED_VOCAB].to(torch.float16).contiguous()
            b_h = f.get_tensor("lm_head.biases")[:lib.UNPADDED_VOCAB].to(torch.float16).contiguous()
        self.register_buffer("head_w", w_h)
        self.register_buffer("head_s", s_h)
        self.register_buffer("head_b", b_h)

    def _layers(self) -> list[lib.Inkling2CoreAIDecoderLayer]:
        return [getattr(self, f"l{i}") for i in self.layer_ids]

    def run_L(
        self, hidden: torch.Tensor, blocks: torch.Tensor, pos: torch.Tensor,
        seq_len: int, seq_off: torch.Tensor, last_row_only: bool,
    ):
        _set_stage_seq_len(self._layers(), seq_len, seq_off)
        slots_swa, slots_glob = _stage_slots(pos, seq_off)
        for i in self.layer_ids:
            hidden, blocks = getattr(self, f"l{i}")(hidden, blocks, pos, slots_swa=slots_swa, slots_glob=slots_glob)
        final_ro = lib.fk.K_DEPTH_READOUT(
            blocks, hidden.float(), self.final_res_q, blocks.shape[0],
            threads_per_grid=(256, seq_len, 1), threads_per_thread_group=(256, 1, 1),
            result_shapes=[[seq_len, 1, lib.HIDDEN]],
        )[:, 0, :]
        tap_48 = lib.rms_norm(final_ro, self.final_norm_w).to(torch.float16)  # [L, 2304]
        head_in = tap_48[seq_len - 1:seq_len, :].contiguous() if last_row_only else tap_48
        l_out = 1 if last_row_only else seq_len
        groups_x = (lib.UNPADDED_VOCAB + 7) // 8
        if l_out == 3:
            logits = lib.fk.K_Q8_HEAD_L3(
                head_in, self.head_w, self.head_s, self.head_b, lib.UNPADDED_VOCAB, lib.HIDDEN,
                threads_per_grid=(groups_x * 128, 1, 1),
                threads_per_thread_group=(128, 1, 1),
                result_shapes=[[3, lib.UNPADDED_VOCAB]],
            )
        else:
            logits = lib.K_Q8_HEAD_SOFTCAP(
                head_in, self.head_w, self.head_s, self.head_b, lib.UNPADDED_VOCAB, lib.HIDDEN,
                threads_per_grid=(groups_x * 128, l_out, 1),
                threads_per_thread_group=(128, 1, 1),
                result_shapes=[[l_out, lib.UNPADDED_VOCAB]],
            )
        return logits, tap_48


# ---------------------------------------------------------------------------
# Bundle 6: Inkling2DSpark (3L Dense Q4 Drafter + Folded Q4 Draft/Markov Head)
# ---------------------------------------------------------------------------
def _apply_dspark_rope(x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    # x: [L, H, 128] f32/f16, positions: [L] f32, inv_freq: [64] f32 -> [L, H, 128] f16
    angles = positions.unsqueeze(-1) * inv_freq.unsqueeze(0)  # [L, 64]
    c = torch.cos(angles).unsqueeze(1)  # [L, 1, 64]
    s = torch.sin(angles).unsqueeze(1)
    xf = x.float()
    x1, x2 = xf[:, :, :64], xf[:, :, 64:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(torch.float16)


class DSparkCoreLayer(nn.Module):
    def __init__(self, idx: int, sf, is_local: bool, global_kv_cap: int) -> None:
        super().__init__()
        self.idx = idx
        self.is_local = is_local
        self.window = lib.SWA_WINDOW if is_local else 0
        self.kv_cap = lib.SWA_WINDOW if is_local else global_kv_cap
        p = f"layers.{idx}"
        self.register_buffer("k_cache", torch.zeros(lib.KV_HEADS, self.kv_cap, lib.HEAD_DIM, dtype=torch.float16))
        self.register_buffer("v_cache", torch.zeros(lib.KV_HEADS, self.kv_cap, lib.HEAD_DIM, dtype=torch.float16))
        self.register_buffer("input_norm_w", sf.get_tensor(f"{p}.input_layernorm.weight").float().contiguous())
        self.register_buffer("post_attn_norm_w", sf.get_tensor(f"{p}.post_attention_layernorm.weight").float().contiguous())
        self.register_buffer("dflare_norm_w", sf.get_tensor(f"{p}.dflare_norm.weight").float().contiguous())
        self.register_buffer("q_norm_w", sf.get_tensor(f"{p}.self_attn.q_norm.weight").float().contiguous())
        self.register_buffer("k_norm_w", sf.get_tensor(f"{p}.self_attn.k_norm.weight").float().contiguous())
        self.register_buffer("k_norm_ctx_w", sf.get_tensor(f"{p}.self_attn.k_norm_ctx.weight").float().contiguous())

        def _q4(sub: str) -> Q4AffineLinear:
            return Q4AffineLinear(
                sf.get_tensor(f"{p}.{sub}.weight"),
                sf.get_tensor(f"{p}.{sub}.scales"),
                sf.get_tensor(f"{p}.{sub}.biases"),
                out_f32=False,
            )

        # E-035b Turbo DSpark V3b: fuse q+k+v into [5120, 2304] Q4 AND k_ctx+v_ctx into [2048, 2304] Q4 (0% weight bloat!)
        qp, kp, vp = _q4("self_attn.q_proj"), _q4("self_attn.k_proj"), _q4("self_attn.v_proj")
        self.register_buffer("qkv_w", torch.cat([qp.w_q, kp.w_q, vp.w_q], dim=0).contiguous())
        self.register_buffer("qkv_s", torch.cat([qp.scales, kp.scales, vp.scales], dim=0).contiguous())
        self.register_buffer("qkv_b", torch.cat([qp.biases, kp.biases, vp.biases], dim=0).contiguous())
        kc, vc = _q4("self_attn.k_proj_ctx"), _q4("self_attn.v_proj_ctx")
        self.kv_ctx_proj = Q4AffineLinear(
            torch.cat([kc.w_q, vc.w_q], dim=0).contiguous(),
            torch.cat([kc.scales, vc.scales], dim=0).contiguous(),
            torch.cat([kc.biases, vc.biases], dim=0).contiguous(),
            out_f32=False,
        )
        self.o_proj = _q4("self_attn.o_proj")
        self.gate_proj = _q4("mlp.gate_proj")
        self.up_proj = _q4("mlp.up_proj")
        self.down_proj = _q4("mlp.down_proj")

    def ingest_ctx(self, ctx: torch.Tensor, ctx_pos: torch.Tensor, seq_off: torch.Tensor, inv_freq: torch.Tensor) -> None:
        c_len = ctx.shape[0]
        p_idx = ctx_pos + seq_off
        kv_raw = self.kv_ctx_proj(ctx)
        k_raw = kv_raw[:, :lib.KV_DIM].reshape(c_len, lib.KV_HEADS, lib.HEAD_DIM)
        k_n = lib.rms_norm(k_raw, self.k_norm_ctx_w)
        k_rope = _apply_dspark_rope(k_n, p_idx.float(), inv_freq).transpose(0, 1).contiguous()
        v_ctx = kv_raw[:, lib.KV_DIM:].reshape(c_len, lib.KV_HEADS, lib.HEAD_DIM).transpose(0, 1).contiguous()
        if self.is_local:
            slots = p_idx - torch.div(p_idx, self.kv_cap, rounding_mode="floor") * self.kv_cap
        else:
            slots = p_idx
        self.k_cache.index_copy_(1, slots.to(torch.int64), k_rope)
        self.v_cache.index_copy_(1, slots.to(torch.int64), v_ctx)

    def forward_block(
        self, x: torch.Tensor, residual: torch.Tensor | None,
        ctx_len: torch.Tensor, inv_freq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        summed1 = x.float() if residual is None else (x.float() + residual.float())
        res1 = summed1.to(torch.float16)
        x_norm = lib.rms_norm(summed1, self.input_norm_w).to(torch.float16)
        qkv = lib.v3.K_Q4_LIN_M4X2(
            x_norm, self.qkv_w, self.qkv_s, self.qkv_b, 5120, lib.HIDDEN,
            threads_per_grid=(((5120 + 3) // 4) * 128, 2, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[8, 5120]],
        )
        q_blk, k_blk = lib.v3.K_DSPARK_QKV_NR(
            qkv, self.q_norm_w, self.k_norm_w, inv_freq, ctx_len,
            threads_per_grid=(32 * 32, 8, 1), threads_per_thread_group=(32, 1, 1),
            result_shapes=[[8, lib.HEADS, lib.HEAD_DIM], [8, lib.KV_HEADS, lib.HEAD_DIM]],
        )
        att = lib.v3.K_DSPARK_ATTN_V3(
            q_blk, k_blk, qkv, self.k_cache, self.v_cache, ctx_len, self.kv_cap, self.window,
            threads_per_grid=(24 * 128, 8, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[8, lib.Q_DIM]],
        )
        att_out = lib.v3.K_Q4_LIN_M4X2(
            att, self.o_proj.w_q, self.o_proj.scales, self.o_proj.biases, lib.HIDDEN, lib.Q_DIM,
            threads_per_grid=(((lib.HIDDEN + 3) // 4) * 128, 2, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[8, lib.HIDDEN]],
        )
        summed2 = att_out.float() + res1.float()
        ff_in = lib.rms_norm(summed2, self.post_attn_norm_w).to(torch.float16)
        mlp_mid = lib.v3.K_Q4_GU_SILU_M4X2(
            ff_in, self.gate_proj.w_q, self.gate_proj.scales, self.gate_proj.biases,
            self.up_proj.w_q, self.up_proj.scales, self.up_proj.biases, 9216, lib.HIDDEN,
            threads_per_grid=(((9216 + 3) // 4) * 128, 2, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[8, 9216]],
        )
        mlp_out = lib.v3.K_Q4_LIN_M4X2(
            mlp_mid, self.down_proj.w_q, self.down_proj.scales, self.down_proj.biases, lib.HIDDEN, 9216,
            threads_per_grid=(((lib.HIDDEN + 3) // 4) * 128, 2, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[8, lib.HIDDEN]],
        )
        return mlp_out, summed2.to(torch.float16)


class Inkling2DSparkCore(nn.Module):
    def __init__(self, global_kv_cap: int = 8192) -> None:
        super().__init__()
        inv_freq = 1.0 / (1_000_000.0 ** (torch.arange(0, 64, dtype=torch.float32) * 2.0 / 128.0))
        self.register_buffer("inv_freq", inv_freq.contiguous())
        self.register_buffer("blk_offsets", torch.arange(8, dtype=torch.int32))

        with safe_open(lib.M1_DIR / "dspark_q4.safetensors", framework="pt") as sf:
            fw = sf.get_tensor("fuse_weight").float()
            self.register_buffer("fuse_softmax", F.softmax(fw, dim=-1).contiguous())  # [4, 4] f32
            mask_emb = sf.get_tensor("mask_embed").to(torch.float16).reshape(1, lib.HIDDEN)
            self.register_buffer("mask_embed_7", mask_emb.expand(7, -1).contiguous())
            self.register_buffer("final_norm_w", sf.get_tensor("norm.weight").float().contiguous())
            self.register_buffer("markov_dflare_norm_w", sf.get_tensor("markov_head.dflare_norm.weight").float().contiguous())
            self.register_buffer(
                "markov_w1",
                sf.get_tensor("markov_head.markov_w1.weight")[:lib.UNPADDED_VOCAB].to(torch.float16).contiguous(),
            )
            rnn_w = sf.get_tensor("markov_head.rnn_proj.weight").float()  # [768, 5120]
            self.register_buffer("rnn_w_state_t", rnn_w[:, :512].T.contiguous())
            self.register_buffer("rnn_w_ctx_t", rnn_w[:, 512:].T.contiguous())
            self.register_buffer("rnn_bias", sf.get_tensor("markov_head.rnn_proj.bias").float().contiguous())
            h_out_w = sf.get_tensor("markov_head.hidden_out.weight").float()  # [2304, 256]
            h_out_b = sf.get_tensor("markov_head.hidden_out.bias").float()    # [2304]

            self.ds0 = DSparkCoreLayer(0, sf, is_local=True, global_kv_cap=global_kv_cap)
            self.ds1 = DSparkCoreLayer(1, sf, is_local=False, global_kv_cap=global_kv_cap)
            self.ds2 = DSparkCoreLayer(2, sf, is_local=True, global_kv_cap=global_kv_cap)

        # Pre-fold lm_head @ hidden_out + Q4 draft_head from lm_head_q8.safetensors (exact match to Inkling2DSpark.swift!)
        with safe_open(lib.M1_DIR / "lm_head_q8.safetensors", framework="pt") as lf:
            wq = lf.get_tensor("lm_head.weight")[:lib.UNPADDED_VOCAB]
            sc = lf.get_tensor("lm_head.scales")[:lib.UNPADDED_VOCAB].float()
            bi = lf.get_tensor("lm_head.biases")[:lib.UNPADDED_VOCAB].float()
        lm32 = wq.view(torch.uint8).reshape(lib.UNPADDED_VOCAB, lib.HIDDEN).float()
        lm32 = lm32 * sc.repeat_interleave(64, dim=-1) + bi.repeat_interleave(64, dim=-1)
        dh_w, dh_s, dh_b = quantize_affine_q4_g64(lm32)
        self.draft_head = Q4AffineLinear(dh_w, dh_s, dh_b, out_f32=True)
        fw_w, fw_s, fw_b = quantize_affine_q4_g64(lm32 @ h_out_w)
        self.folded_markov = Q4AffineLinear(fw_w, fw_s, fw_b, out_f32=True)
        self.register_buffer("folded_bias", (lm32 @ h_out_b).float().contiguous())

    def _mix(self, taps: torch.Tensor, row: int, norm_w: torch.Tensor) -> torch.Tensor:
        # taps: [4, C, 2304] f16 -> [C, 2304] f16
        w = self.fuse_softmax[row].reshape(4, 1, 1)
        mixed = (taps.float() * w).sum(dim=0)
        return lib.rms_norm(mixed, norm_w).to(torch.float16)

    def run_ingest(self, taps: torch.Tensor, ctx_pos: torch.Tensor, seq_off: torch.Tensor) -> torch.Tensor:
        for i, lyr in enumerate((self.ds0, self.ds1, self.ds2)):
            lyr.ingest_ctx(self._mix(taps, i, lyr.dflare_norm_w), ctx_pos, seq_off, self.inv_freq)
        return self._mix(taps[:, -1:, :], 3, self.markov_dflare_norm_w)  # [1, 2304] f16

    def run_propose_b2(
        self, taps: torch.Tensor, ctx_pos: torch.Tensor, anchor_emb: torch.Tensor, anchor_id: torch.Tensor,
        c_len: int, seq_off: torch.Tensor,
    ) -> torch.Tensor:
        last_feat = self.run_ingest(taps, ctx_pos, seq_off)  # [1, 2304] f16
        ctx_len = ctx_pos + c_len
        x = torch.cat([anchor_emb, self.mask_embed_7], dim=0)  # [8, 2304] f16
        res = None
        for lyr in (self.ds0, self.ds1, self.ds2):
            x, res = lyr.forward_block(x, res, ctx_len, self.inv_freq)
        assert res is not None
        h_block = lib.rms_norm(x.float() + res.float(), self.final_norm_w)[1:3].to(torch.float16).contiguous()  # [2, 2304]
        base_logits = lib.v3.K_Q4_HEAD_M2_F32(
            h_block, self.draft_head.w_q, self.draft_head.scales, self.draft_head.biases, lib.UNPADDED_VOCAB, lib.HIDDEN,
            threads_per_grid=(((lib.UNPADDED_VOCAB + 7) // 8) * 128, 1, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[2, lib.UNPADDED_VOCAB]],
        )
        ctx_in = torch.cat([h_block, last_feat.expand(2, -1)], dim=-1).float()
        ctx_proj = torch.matmul(ctx_in, self.rnn_w_ctx_t) + self.rnn_bias  # [2, 768] f32
        state = torch.zeros(1, 256, dtype=torch.float32)
        last_tok = anchor_id
        proposed = []
        nb = (lib.UNPADDED_VOCAB + 63) // 64
        for step in range(2):
            prev = F.embedding(last_tok.to(torch.int64), self.markov_w1).float()  # [1, 256]
            gates = torch.matmul(torch.cat([state, prev], dim=-1), self.rnn_w_state_t) + ctx_proj[step:step + 1]
            keep = torch.sigmoid(gates[:, :256])
            upd = torch.tanh(gates[:, 256:512])
            lat = torch.tanh(gates[:, 512:768]).to(torch.float16)
            state = keep * state + (1.0 - keep) * upd
            pv, pi = lib.v3.K_Q4_MARKOV_P1(
                lat, self.folded_markov.w_q, self.folded_markov.scales, self.folded_markov.biases,
                base_logits, self.folded_bias, lib.UNPADDED_VOCAB, step,
                threads_per_grid=(nb * 128, 1, 1), threads_per_thread_group=(128, 1, 1),
                result_shapes=[[nb], [nb]],
            )
            next_tok = lib.v3.K_Q4_MARKOV_P2(
                pv, pi, nb, threads_per_grid=(256, 1, 1), threads_per_thread_group=(256, 1, 1),
                result_shapes=[[1]],
            )
            proposed.append(next_tok)
            last_tok = next_tok
        return torch.cat(proposed, dim=0)  # [2] int32
