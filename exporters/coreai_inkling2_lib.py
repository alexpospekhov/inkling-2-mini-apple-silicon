#!/usr/bin/env python3
"""Reusable 100% Native Apple Core AI (.aimodel + AOT .h15c.aimodelc) building blocks
for Thinking Machines Inkling-2-Mini (26.4B Looped MoE VLM) on M3 Max GPU.

Used by:
  - E-031 (`scripts/11c_coreai_full_layer_e2e.py`): Full 1-layer E2E verification (L5/L6/L20)
  - E-032 (`scripts/11d_export_full_inkling2_coreai.py`): Full 4-stage 26.4B + DSpark export
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

# Workaround for coreai-core 1.0.0 GA wheel detection bug (checks "apple-coreai" vs "coreai-core")
os.environ.setdefault("USE_OS_COREAI", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from coreai_torch import MetalParameter, TorchMetalKernel
from safetensors import safe_open

WORK = Path(__file__).resolve().parent.parent
M1_DIR = Path(
    os.environ.get("INKLING2_WEIGHTS_DIR", str(WORK / "rebuilt_weights" / "M1-apple-mixed-q8"))
).expanduser()


def default_coreai_tmpdir() -> Path:
    raw = os.environ.get("TMPDIR") or str(Path.home() / "Models" / ".coreai-tmp")
    p = Path(os.path.expandvars(raw)).expanduser()
    p.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(p)
    return p


def detect_coreai_arch(requested: str = "auto") -> str:
    """Resolve Apple Core AI AOT architecture ('h14c'/'h15c'/'h16c'/'h17c'/...) or 'all'."""
    req = (requested or "auto").strip().lower()
    if req and req != "auto":
        return req
    env_arch = (os.environ.get("INKLING2_COREAI_ARCH") or "").strip().lower()
    if env_arch and env_arch != "auto":
        return env_arch
    try:
        r = subprocess.run(
            ["swift", "-e", "import CoreAI; print(AIModel.deviceArchitectureName)"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if r.returncode == 0:
            lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
            if lines:
                return lines[-1].lower()
    except Exception:
        pass
    raise RuntimeError(
        "Could not auto-detect Core AI architecture via `AIModel.deviceArchitectureName`. "
        "Pass `--arch <arch>` explicitly (e.g. `--arch h15c` for M3 Max, `h16*` for M4, `h17*` for M5, or `--arch all`)."
    )


def aot_compile_bundle(
    aimodel: Path,
    out_dir: Path,
    stem: str,
    arch: str = "auto",
    min_deployment_version: str = "27.3",
    preferred_compute: str = "gpu",
) -> tuple[bool, float, Path | None, str]:
    """Compile `.aimodel` with `xcrun coreai-build compile` for the resolved Apple Silicon architecture."""
    resolved = detect_coreai_arch(arch)
    tmp = out_dir / f"_aot_tmp_{stem}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    cmd = [
        "xcrun", "coreai-build", "compile", str(aimodel),
        "--platform", "macOS",
        "--min-deployment-version", str(min_deployment_version),
        "--preferred-compute", str(preferred_compute),
        "--output", str(tmp),
    ]
    if resolved != "all":
        cmd.extend(["--architecture", resolved])
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True)
    dt = round(time.perf_counter() - t0, 2)
    if r.returncode != 0:
        return False, dt, None, (r.stderr or r.stdout)[-1200:]
    built = sorted(tmp.glob("*.aimodelc"))
    if not built:
        return False, dt, None, f"coreai-build produced no .aimodelc in {tmp}"
    if resolved == "all":
        first_dest: Path | None = None
        for b in built:
            dst = out_dir / b.name
            if dst.exists():
                shutil.rmtree(dst)
            shutil.move(str(b), str(dst))
            if first_dest is None:
                first_dest = dst
        shutil.rmtree(tmp)
        return True, dt, first_dest, ""
    dest = out_dir / f"{stem}.{resolved}.aimodelc"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.move(str(built[0]), str(dest))
    shutil.rmtree(tmp)
    return True, dt, dest, ""

# Exact Inkling-2-Mini hyperparameters (verified from rebuilt_weights/M1-apple-mixed-q8/config.json)
HIDDEN = 2304
NUM_LAYERS = 24
VOCAB = 201024
UNPADDED_VOCAB = 200058
HEADS = 24
KV_HEADS = 8
HEAD_DIM = 128
Q_DIM = HEADS * HEAD_DIM          # 3072
KV_DIM = KV_HEADS * HEAD_DIM      # 1024
D_REL = 16
R_DIM = HEADS * D_REL             # 384
REL_EXTENT = 1024
SWA_WINDOW = 1024
LOG_SCALING_FLOOR = 8192.0
LOG_SCALING_ALPHA = 0.1
RMS_EPS = 1e-6
QK_CLIP_THRESH = 22.627416997969522
REL_CLIP_THRESH = 8.0
N_EXPERTS = 128
TOP_K = 8
INTERMEDIATE = 1152
MLP_GATE_SOFTCAP = 4.0
MLP_UP_SOFTCAP = 25.0
ROUTE_SCALE = 8.0
FINAL_LOGIT_SOFTCAP = 30.0
LOCAL_LAYERS = frozenset({0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22})
GLOBAL_LAYERS = frozenset({5, 11, 17, 23})
LOOP_LAYERS = frozenset(range(6, 18))
MXFP8_LAYERS = frozenset({20, 21, 22, 23})

# Shared MSL helpers (MUST be #ifndef-guarded because Core AI concatenates all helper_src!)
INKLING2_HELPER_MSL = """
#ifndef INKLING2_COREAI_HELPERS_H
#define INKLING2_COREAI_HELPERS_H
constant half E2M1_H[16] = {
    0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h,
   -0.0h,-0.5h,-1.0h,-1.5h,-2.0h,-3.0h,-4.0h,-6.0h
};
inline float nvfp4_e4m3(uchar bits) {
    uint mag = bits & 127u;
    ushort sign = ushort(bits & 128u) << 8;
    if (mag == 127u) return float(as_type<half>(ushort(sign | 0x7f80u)));
    return float(as_type<half>(ushort(sign | (mag << 7)))) * 256.0f;
}
inline float ue8m0_sc(uchar bits) {
    return bits == 0u ? ldexp(1.0f, -127) : as_type<float>(uint(bits) << 23);
}
#endif
"""

METAL_PARAMS_SG = [
    MetalParameter(name="tgid", dtype="uint3", attr="threadgroup_position_in_grid"),
    MetalParameter(name="sg_id", dtype="uint", attr="simdgroup_index_in_threadgroup"),
    MetalParameter(name="lane_id", dtype="uint", attr="thread_index_in_simdgroup"),
]

# Kernel 1: Lossless M1 Q8 Affine g=64 Linear (x[L, K] f16 -> out[L, N] f16)
Q8_LINEAR_MSL = """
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
        const uint w_off = col >> 2;
        const uint g = col >> 6;
        uint w0 = as_type<uint>(w_q[w_off, first]);
        uint w1 = as_type<uint>(w_q[w_off + 1u, first]);
        float d0 = float(x0.x)*float(w0 & 255u) + float(x0.y)*float((w0>>8)&255u)
                 + float(x0.z)*float((w0>>16)&255u) + float(x0.w)*float((w0>>24)&255u)
                 + float(x1.x)*float(w1 & 255u) + float(x1.y)*float((w1>>8)&255u)
                 + float(x1.z)*float((w1>>16)&255u) + float(x1.w)*float((w1>>24)&255u);
        s0 = fma(d0, float(scales[g, first]), fma(xsum, float(biases[g, first]), s0));
        if (has1) {
            uint row1 = first + 1u;
            uint u0 = as_type<uint>(w_q[w_off, row1]);
            uint u1 = as_type<uint>(w_q[w_off + 1u, row1]);
            float d1 = float(x0.x)*float(u0 & 255u) + float(x0.y)*float((u0>>8)&255u)
                     + float(x0.z)*float((u0>>16)&255u) + float(x0.w)*float((u0>>24)&255u)
                     + float(x1.x)*float(u1 & 255u) + float(x1.y)*float((u1>>8)&255u)
                     + float(x1.z)*float((u1>>16)&255u) + float(x1.w)*float((u1>>24)&255u);
            s1 = fma(d1, float(scales[g, row1]), fma(xsum, float(biases[g, row1]), s1));
        }
    }
    float v0 = simd_sum(s0);
    float v1 = simd_sum(s1);
    if (lane == 0u) {
        out[first, tok] = half(v0);
        if (has1) out[first + 1u, tok] = half(v1);
    }
"""

# Kernel 1b: Pointer-Vectorized Q8 Affine g=64 LM Head -> FP32 logits with fused tanh(x/30)*30 softcap (E-035)
Q8_HEAD_SOFTCAP_MSL = """
    const uint tok = tgid.y;
    const uint lane = lane_id;
    const uint first = (tgid.x * 4u + sg_id) * 2u;
    if (first >= uint(n_out)) return;
    const bool has1 = (first + 1u) < uint(n_out);
    const uint r1 = has1 ? (first + 1u) : first;
    const device half* xp = &x[0, tok];
    const device int* wp0 = &w_q[0, first]; const device half* sp0 = &scales[0, first]; const device half* bp0 = &biases[0, first];
    const device int* wp1 = &w_q[0, r1];    const device half* sp1 = &scales[0, r1];    const device half* bp1 = &biases[0, r1];
    float s0 = 0.0f, s1 = 0.0f;
    for (uint col = lane * 8u; col < uint(k_in); col += 256u) {
        const float4 x0 = float4(*(const device half4*)(xp + col));
        const float4 x1 = float4(*(const device half4*)(xp + col + 4u));
        const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
        const uint wo = col >> 2, g = col >> 6;
        uint2 w = *(const device uint2*)(wp0 + wo);
        float4 wa(float(w.x&255u), float((w.x>>8)&255u), float((w.x>>16)&255u), float((w.x>>24)&255u));
        float4 wb(float(w.y&255u), float((w.y>>8)&255u), float((w.y>>16)&255u), float((w.y>>24)&255u));
        s0 = fma(dot(x0, wa) + dot(x1, wb), float(sp0[g]), fma(xsum, float(bp0[g]), s0));
        if (has1) {
            uint2 u = *(const device uint2*)(wp1 + wo);
            float4 ua(float(u.x&255u), float((u.x>>8)&255u), float((u.x>>16)&255u), float((u.x>>24)&255u));
            float4 ub(float(u.y&255u), float((u.y>>8)&255u), float((u.y>>16)&255u), float((u.y>>24)&255u));
            s1 = fma(dot(x0, ua) + dot(x1, ub), float(sp1[g]), fma(xsum, float(bp1[g]), s1));
        }
    }
    float v0 = simd_sum(s0), v1 = simd_sum(s1);
    if (lane == 0u) {
        out[first, tok] = metal::precise::tanh(v0 / 30.0f) * 30.0f;
        if (has1) out[r1, tok] = metal::precise::tanh(v1 / 30.0f) * 30.0f;
    }
"""

# Kernel 1c: Q8 Affine g=64 Embedding Gather (ids[L] si32 -> raw[L, 2304] f16)
Q8_EMBED_MSL = """
    const uint tok = tgid.y;
    const uint col = tgid.x * 128u + sg_id * 32u + lane_id;
    if (col >= 2304u) return;
    const uint row = uint(token_ids[tok]);
    const uint w = as_type<uint>(w_q[col >> 2, row]);
    const uint shift = (col & 3u) * 8u;
    const uint qv = (w >> shift) & 255u;
    const uint g = col >> 6;
    float val = fma(float(qv), float(scales[g, row]), float(biases[g, row]));
    out[col, tok] = half(val);
"""

# Kernel 2a: Lossless NVFP4 v4b Gate+Up+Softcapped-SwiGLU (EXACT gate_cap=4.0, up_cap=25.0!)
NVFP4_GU_MSL = """
    const uint route = tgid.y;
    const uint lane = lane_id;
    const uint first = (tgid.x * 4u + sg_id) * 2u;
    constexpr uint Width = 2304u, Channels = 1152u;
    if (first >= Channels) return;
    const uint expert = uint(experts[route]);
    const uint tok = route >> 3;
    const float gsc_glob = gs_g[expert];
    const float usc_glob = gs_u[expert];
    float gs0 = 0.0f, gs1 = 0.0f, us0 = 0.0f, us1 = 0.0f;
    for (uint col = lane * 16u; col < Width; col += 512u) {
        half4 x0(x[col+0u, tok], x[col+1u, tok], x[col+2u, tok], x[col+3u, tok]);
        half4 x1(x[col+4u, tok], x[col+5u, tok], x[col+6u, tok], x[col+7u, tok]);
        half4 x2(x[col+8u, tok], x[col+9u, tok], x[col+10u, tok], x[col+11u, tok]);
        half4 x3(x[col+12u, tok], x[col+13u, tok], x[col+14u, tok], x[col+15u, tok]);
        const uint w_off = col >> 3, s_off = col >> 4;
        for (uint o = 0u; o < 2u; ++o) {
            const uint grow = 2u * (first + o), urow = grow + 1u;
            const uint gwx = as_type<uint>(w_gu[w_off, grow, expert]);
            const uint gwy = as_type<uint>(w_gu[w_off + 1u, grow, expert]);
            const float gsc = nvfp4_e4m3(s_gu[s_off, grow, expert]);
            half gd = dot(x0, half4(E2M1_H[gwx & 15u], E2M1_H[(gwx>>4)&15u], E2M1_H[(gwx>>8)&15u], E2M1_H[(gwx>>12)&15u]))
                    + dot(x1, half4(E2M1_H[(gwx>>16)&15u], E2M1_H[(gwx>>20)&15u], E2M1_H[(gwx>>24)&15u], E2M1_H[(gwx>>28)&15u]))
                    + dot(x2, half4(E2M1_H[gwy & 15u], E2M1_H[(gwy>>4)&15u], E2M1_H[(gwy>>8)&15u], E2M1_H[(gwy>>12)&15u]))
                    + dot(x3, half4(E2M1_H[(gwy>>16)&15u], E2M1_H[(gwy>>20)&15u], E2M1_H[(gwy>>24)&15u], E2M1_H[(gwy>>28)&15u]));
            const uint uwx = as_type<uint>(w_gu[w_off, urow, expert]);
            const uint uwy = as_type<uint>(w_gu[w_off + 1u, urow, expert]);
            const float usc = nvfp4_e4m3(s_gu[s_off, urow, expert]);
            half ud = dot(x0, half4(E2M1_H[uwx & 15u], E2M1_H[(uwx>>4)&15u], E2M1_H[(uwx>>8)&15u], E2M1_H[(uwx>>12)&15u]))
                    + dot(x1, half4(E2M1_H[(uwx>>16)&15u], E2M1_H[(uwx>>20)&15u], E2M1_H[(uwx>>24)&15u], E2M1_H[(uwx>>28)&15u]))
                    + dot(x2, half4(E2M1_H[uwy & 15u], E2M1_H[(uwy>>4)&15u], E2M1_H[(uwy>>8)&15u], E2M1_H[(uwy>>12)&15u]))
                    + dot(x3, half4(E2M1_H[(uwy>>16)&15u], E2M1_H[(uwy>>20)&15u], E2M1_H[(uwy>>24)&15u], E2M1_H[(uwy>>28)&15u]));
            if (o == 0u) { gs0 = fma(float(gd), gsc, gs0); us0 = fma(float(ud), usc, us0); }
            else         { gs1 = fma(float(gd), gsc, gs1); us1 = fma(float(ud), usc, us1); }
        }
    }
    float gv0 = simd_sum(gs0) * gsc_glob, uv0 = simd_sum(us0) * usc_glob;
    float gv1 = simd_sum(gs1) * gsc_glob, uv1 = simd_sum(us1) * usc_glob;
    if (lane == 0u) {
        float gc0 = metal::precise::tanh(gv0 / 4.0f) * 4.0f, uc0 = metal::precise::tanh(uv0 / 25.0f) * 25.0f;
        float s0 = 1.0f / (1.0f + metal::precise::exp(-gv0));
        out[first, route] = half((gc0 * s0) * uc0);
        float gc1 = metal::precise::tanh(gv1 / 4.0f) * 4.0f, uc1 = metal::precise::tanh(uv1 / 25.0f) * 25.0f;
        float s1 = 1.0f / (1.0f + metal::precise::exp(-gv1));
        out[first + 1u, route] = half((gc1 * s1) * uc1);
    }
"""

# Kernel 2b: Lossless NVFP4 v4b Down Projection
NVFP4_DOWN_MSL = """
    const uint route = tgid.y;
    const uint lane = lane_id;
    const uint first = (tgid.x * 4u + sg_id) * 2u;
    constexpr uint Width = 1152u, Channels = 2304u;
    if (first >= Channels) return;
    const uint expert = uint(experts[route]);
    const float gsc_glob = gs_d[expert];
    float s0 = 0.0f, s1 = 0.0f;
    for (uint col = lane * 16u; col < Width; col += 512u) {
        half4 x0(h[col+0u, route], h[col+1u, route], h[col+2u, route], h[col+3u, route]);
        half4 x1(h[col+4u, route], h[col+5u, route], h[col+6u, route], h[col+7u, route]);
        half4 x2(h[col+8u, route], h[col+9u, route], h[col+10u, route], h[col+11u, route]);
        half4 x3(h[col+12u, route], h[col+13u, route], h[col+14u, route], h[col+15u, route]);
        const uint w_off = col >> 3, s_off = col >> 4;
        for (uint o = 0u; o < 2u; ++o) {
            const uint row = first + o;
            const uint wx = as_type<uint>(w_d[w_off, row, expert]);
            const uint wy = as_type<uint>(w_d[w_off + 1u, row, expert]);
            const float sc = nvfp4_e4m3(s_d[s_off, row, expert]);
            half d = dot(x0, half4(E2M1_H[wx & 15u], E2M1_H[(wx>>4)&15u], E2M1_H[(wx>>8)&15u], E2M1_H[(wx>>12)&15u]))
                   + dot(x1, half4(E2M1_H[(wx>>16)&15u], E2M1_H[(wx>>20)&15u], E2M1_H[(wx>>24)&15u], E2M1_H[(wx>>28)&15u]))
                   + dot(x2, half4(E2M1_H[wy & 15u], E2M1_H[(wy>>4)&15u], E2M1_H[(wy>>8)&15u], E2M1_H[(wy>>12)&15u]))
                   + dot(x3, half4(E2M1_H[(wy>>16)&15u], E2M1_H[(wy>>20)&15u], E2M1_H[(wy>>24)&15u], E2M1_H[(wy>>28)&15u]));
            if (o == 0u) s0 = fma(float(d), sc, s0); else s1 = fma(float(d), sc, s1);
        }
    }
    float v0 = simd_sum(s0) * gsc_glob, v1 = simd_sum(s1) * gsc_glob;
    if (lane == 0u) { out[first, route] = half(v0); out[first + 1u, route] = half(v1); }
"""

# Kernel 3a/3b: Lossless MXFP8 Gate+Up+Softcapped-SwiGLU (4.0/25.0) & Down
MXFP8_GU_MSL = """
    const uint route = tgid.y;
    const uint lane = lane_id;
    const uint first = (tgid.x * 4u + sg_id) * 2u;
    constexpr uint Width = 2304u, Channels = 1152u;
    if (first >= Channels) return;
    const uint expert = uint(experts[route]);
    const uint tok = route >> 3;
    float gs0 = 0.0f, gs1 = 0.0f, us0 = 0.0f, us1 = 0.0f;
    for (uint col = lane * 8u; col < Width; col += 256u) {
        float4 x0(float(x[col+0u, tok]), float(x[col+1u, tok]), float(x[col+2u, tok]), float(x[col+3u, tok]));
        float4 x1(float(x[col+4u, tok]), float(x[col+5u, tok]), float(x[col+6u, tok]), float(x[col+7u, tok]));
        const uint w_off = col >> 2, s_off = col >> 5;
        for (uint o = 0u; o < 2u; ++o) {
            const uint grow = 2u * (first + o), urow = grow + 1u;
            const uint gwx = as_type<uint>(w_gu[w_off, grow, expert]), gwy = as_type<uint>(w_gu[w_off+1u, grow, expert]);
            const float gsc = ue8m0_sc(s_gu[s_off, grow, expert]);
            float gd = dot(x0, float4(nvfp4_e4m3(gwx&255u), nvfp4_e4m3((gwx>>8)&255u), nvfp4_e4m3((gwx>>16)&255u), nvfp4_e4m3((gwx>>24)&255u)))
                     + dot(x1, float4(nvfp4_e4m3(gwy&255u), nvfp4_e4m3((gwy>>8)&255u), nvfp4_e4m3((gwy>>16)&255u), nvfp4_e4m3((gwy>>24)&255u)));
            const uint uwx = as_type<uint>(w_gu[w_off, urow, expert]), uwy = as_type<uint>(w_gu[w_off+1u, urow, expert]);
            const float usc = ue8m0_sc(s_gu[s_off, urow, expert]);
            float ud = dot(x0, float4(nvfp4_e4m3(uwx&255u), nvfp4_e4m3((uwx>>8)&255u), nvfp4_e4m3((uwx>>16)&255u), nvfp4_e4m3((uwx>>24)&255u)))
                     + dot(x1, float4(nvfp4_e4m3(uwy&255u), nvfp4_e4m3((uwy>>8)&255u), nvfp4_e4m3((uwy>>16)&255u), nvfp4_e4m3((uwy>>24)&255u)));
            if (o == 0u) { gs0 = fma(gd, gsc, gs0); us0 = fma(ud, usc, us0); }
            else         { gs1 = fma(gd, gsc, gs1); us1 = fma(ud, usc, us1); }
        }
    }
    float gv0 = simd_sum(gs0), uv0 = simd_sum(us0), gv1 = simd_sum(gs1), uv1 = simd_sum(us1);
    if (lane == 0u) {
        float gc0 = metal::precise::tanh(gv0 / 4.0f) * 4.0f, uc0 = metal::precise::tanh(uv0 / 25.0f) * 25.0f;
        out[first, route] = half((gc0 / (1.0f + metal::precise::exp(-gv0))) * uc0);
        float gc1 = metal::precise::tanh(gv1 / 4.0f) * 4.0f, uc1 = metal::precise::tanh(uv1 / 25.0f) * 25.0f;
        out[first + 1u, route] = half((gc1 / (1.0f + metal::precise::exp(-gv1))) * uc1);
    }
"""

MXFP8_DOWN_MSL = """
    const uint route = tgid.y;
    const uint lane = lane_id;
    const uint first = (tgid.x * 4u + sg_id) * 2u;
    constexpr uint Width = 1152u, Channels = 2304u;
    if (first >= Channels) return;
    const uint expert = uint(experts[route]);
    float s0 = 0.0f, s1 = 0.0f;
    for (uint col = lane * 8u; col < Width; col += 256u) {
        float4 x0(float(h[col+0u, route]), float(h[col+1u, route]), float(h[col+2u, route]), float(h[col+3u, route]));
        float4 x1(float(h[col+4u, route]), float(h[col+5u, route]), float(h[col+6u, route]), float(h[col+7u, route]));
        const uint w_off = col >> 2, s_off = col >> 5;
        for (uint o = 0u; o < 2u; ++o) {
            const uint row = first + o;
            const uint wx = as_type<uint>(w_d[w_off, row, expert]), wy = as_type<uint>(w_d[w_off+1u, row, expert]);
            const float sc = ue8m0_sc(s_d[s_off, row, expert]);
            float d = dot(x0, float4(nvfp4_e4m3(wx&255u), nvfp4_e4m3((wx>>8)&255u), nvfp4_e4m3((wx>>16)&255u), nvfp4_e4m3((wx>>24)&255u)))
                    + dot(x1, float4(nvfp4_e4m3(wy&255u), nvfp4_e4m3((wy>>8)&255u), nvfp4_e4m3((wy>>16)&255u), nvfp4_e4m3((wy>>24)&255u)));
            if (o == 0u) s0 = fma(d, sc, s0); else s1 = fma(d, sc, s1);
        }
    }
    float v0 = simd_sum(s0), v1 = simd_sum(s1);
    if (lane == 0u) { out[first, route] = half(v0); out[first + 1u, route] = half(v1); }
"""

# Kernel 4: Fused Causal Relative Attention + Sinks + Sigmoid Gate over SWA Ring or Global KV Cache
REL_ATTN_MSL = """
    const uint h = tgid.x * 4u + sg_id;
    const uint tok = tgid.y;
    const uint lane = lane_id;
    if (h >= 24u) return;
    const uint kv_h = h / 3u;
    const uint d0 = lane * 4u;
    const float q0 = float(q[d0+0u, h, tok]);
    const float q1 = float(q[d0+1u, h, tok]);
    const float q2 = float(q[d0+2u, h, tok]);
    const float q3 = float(q[d0+3u, h, tok]);
    const float r_lane = (lane < 16u) ? float(rel[lane, h, tok]) : 0.0f;
    float row_max = float(sinks[h, tok]);
    float row_sum = 1.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const int diag = int(pos[0]) + int(tok);
    const int first_key = (window > 0) ? max(0, diag - window + 1) : 0;
    for (int key = first_key; key <= diag; ++key) {
        const int dist = diag - key;
        const uint slot = (window > 0) ? uint(key % cap) : uint(key);
        float qk = q0 * float(k_cache[d0+0u, slot, kv_h])
                 + q1 * float(k_cache[d0+1u, slot, kv_h])
                 + q2 * float(k_cache[d0+2u, slot, kv_h])
                 + q3 * float(k_cache[d0+3u, slot, kv_h]);
        float score = simd_sum(qk) * 0.08838834764831845f;
        if (dist < 1024) {
            float rb = (lane < 16u) ? (r_lane * float(rel_proj[dist, lane])) : 0.0f;
            score += simd_sum(rb);
        }
        float new_max = max(row_max, score);
        float alpha = metal::precise::exp(row_max - new_max);
        float p = metal::precise::exp(score - new_max);
        row_sum = row_sum * alpha + p;
        row_max = new_max;
        a0 = fma(p, float(v_cache[d0+0u, slot, kv_h]), a0 * alpha);
        a1 = fma(p, float(v_cache[d0+1u, slot, kv_h]), a1 * alpha);
        a2 = fma(p, float(v_cache[d0+2u, slot, kv_h]), a2 * alpha);
        a3 = fma(p, float(v_cache[d0+3u, slot, kv_h]), a3 * alpha);
    }
    const float inv_s = 1.0f / row_sum;
    const uint base = h * 128u + d0;
    const float g0 = 1.0f / (1.0f + metal::precise::exp(-float(gate[base+0u, tok])));
    const float g1 = 1.0f / (1.0f + metal::precise::exp(-float(gate[base+1u, tok])));
    const float g2 = 1.0f / (1.0f + metal::precise::exp(-float(gate[base+2u, tok])));
    const float g3 = 1.0f / (1.0f + metal::precise::exp(-float(gate[base+3u, tok])));
    out[base+0u, tok] = half(a0 * inv_s * g0);
    out[base+1u, tok] = half(a1 * inv_s * g1);
    out[base+2u, tok] = half(a2 * inv_s * g2);
    out[base+3u, tok] = half(a3 * inv_s * g3);
"""


# --- Exact PyTorch Reference Callbacks (used for torch.export, calibration & validator!) ---
_E2M1_T = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _decode_e4m3_torch(u8: torch.Tensor) -> torch.Tensor:
    u16 = u8.to(torch.int32)
    mag = u16 & 0x7F
    sgn = (u16 & 0x80) << 8
    f16_bits = torch.where(mag == 127, sgn | 0x7F80, sgn | (mag << 7)).to(torch.int16)
    return f16_bits.view(torch.float16).float() * 256.0


def _decode_ue8m0_torch(u8: torch.Tensor) -> torch.Tensor:
    u32 = (u8.to(torch.int32) << 23).view(torch.float32)
    return torch.where(u8 == 0, torch.full_like(u32, math.ldexp(1.0, -127)), u32)


def _ref_q8_linear(
    x: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, n_out: int, k_in: int
) -> torch.Tensor:
    if torch._subclasses.fake_tensor.is_fake(x):
        return torch.empty((x.shape[0], n_out), dtype=torch.float16, device=x.device)
    w_u8 = w_q.view(torch.uint8).reshape(n_out, k_in).float()
    w = w_u8 * scales.float().repeat_interleave(64, dim=-1) + biases.float().repeat_interleave(64, dim=-1)
    return (x.float() @ w.T).to(torch.float16)


def _ref_q8_head_softcap(
    x: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, n_out: int, k_in: int
) -> torch.Tensor:
    if torch._subclasses.fake_tensor.is_fake(x):
        return torch.empty((x.shape[0], n_out), dtype=torch.float32, device=x.device)
    w_u8 = w_q.view(torch.uint8).reshape(n_out, k_in).float()
    w = w_u8 * scales.float().repeat_interleave(64, dim=-1) + biases.float().repeat_interleave(64, dim=-1)
    logits = x.float() @ w.T
    return torch.tanh(logits / FINAL_LOGIT_SOFTCAP) * FINAL_LOGIT_SOFTCAP


def _ref_q8_embed(
    token_ids: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor
) -> torch.Tensor:
    if torch._subclasses.fake_tensor.is_fake(token_ids):
        return torch.empty((token_ids.shape[0], HIDDEN), dtype=torch.float16, device=token_ids.device)
    idx = token_ids.long()
    wq_sel = w_q[idx].view(torch.uint8).reshape(idx.shape[0], HIDDEN).float()
    sc_sel = scales[idx].float().repeat_interleave(64, dim=-1)
    bi_sel = biases[idx].float().repeat_interleave(64, dim=-1)
    return (wq_sel * sc_sel + bi_sel).to(torch.float16)


def _ref_nvfp4_gu(
    x: torch.Tensor, w_gu: torch.Tensor, s_gu: torch.Tensor,
    gs_g: torch.Tensor, gs_u: torch.Tensor, experts: torch.Tensor
) -> torch.Tensor:
    r = experts.shape[0]
    if torch._subclasses.fake_tensor.is_fake(x):
        return torch.empty((r, INTERMEDIATE), dtype=torch.float16, device=x.device)
    eidx = experts.long()
    w_sel = w_gu[eidx]  # [R, 2304, 288] int32
    s_sel = _decode_e4m3_torch(s_gu[eidx])  # [R, 2304, 144]
    nib = torch.stack([(w_sel >> (4 * b)) & 0xF for b in range(8)], dim=-1).reshape(r, 2304, 2304)
    wf = _E2M1_T.to(x.device)[nib] * s_sel.repeat_interleave(16, dim=-1)
    wg = wf[:, 0::2, :] * gs_g[eidx].view(r, 1, 1)
    wu = wf[:, 1::2, :] * gs_u[eidx].view(r, 1, 1)
    tok_idx = torch.arange(r, device=x.device) // TOP_K
    x_sel = x[tok_idx].float().unsqueeze(-1)  # [R, 2304, 1]
    gv = torch.bmm(wg, x_sel).squeeze(-1)
    uv = torch.bmm(wu, x_sel).squeeze(-1)
    gc = torch.tanh(gv / MLP_GATE_SOFTCAP) * MLP_GATE_SOFTCAP
    uc = torch.tanh(uv / MLP_UP_SOFTCAP) * MLP_UP_SOFTCAP
    return ((gc * torch.sigmoid(gv)) * uc).to(torch.float16)


def _ref_nvfp4_down(
    h: torch.Tensor, w_d: torch.Tensor, s_d: torch.Tensor, gs_d: torch.Tensor, experts: torch.Tensor
) -> torch.Tensor:
    r = experts.shape[0]
    if torch._subclasses.fake_tensor.is_fake(h):
        return torch.empty((r, HIDDEN), dtype=torch.float16, device=h.device)
    eidx = experts.long()
    w_sel = w_d[eidx]
    s_sel = _decode_e4m3_torch(s_d[eidx])
    nib = torch.stack([(w_sel >> (4 * b)) & 0xF for b in range(8)], dim=-1).reshape(r, HIDDEN, INTERMEDIATE)
    wd = _E2M1_T.to(h.device)[nib] * s_sel.repeat_interleave(16, dim=-1) * gs_d[eidx].view(r, 1, 1)
    return torch.bmm(wd, h.float().unsqueeze(-1)).squeeze(-1).to(torch.float16)


def _ref_mxfp8_gu(
    x: torch.Tensor, w_gu: torch.Tensor, s_gu: torch.Tensor, experts: torch.Tensor
) -> torch.Tensor:
    r = experts.shape[0]
    if torch._subclasses.fake_tensor.is_fake(x):
        return torch.empty((r, INTERMEDIATE), dtype=torch.float16, device=x.device)
    eidx = experts.long()
    w_sel = w_gu[eidx].view(torch.uint8).reshape(r, 2304, 2304)
    s_sel = _decode_ue8m0_torch(s_gu[eidx]).repeat_interleave(32, dim=-1)
    wf = _decode_e4m3_torch(w_sel) * s_sel
    tok_idx = torch.arange(r, device=x.device) // TOP_K
    x_sel = x[tok_idx].float().unsqueeze(-1)
    gv = torch.bmm(wf[:, 0::2, :], x_sel).squeeze(-1)
    uv = torch.bmm(wf[:, 1::2, :], x_sel).squeeze(-1)
    gc = torch.tanh(gv / MLP_GATE_SOFTCAP) * MLP_GATE_SOFTCAP
    uc = torch.tanh(uv / MLP_UP_SOFTCAP) * MLP_UP_SOFTCAP
    return ((gc * torch.sigmoid(gv)) * uc).to(torch.float16)


def _ref_mxfp8_down(
    h: torch.Tensor, w_d: torch.Tensor, s_d: torch.Tensor, experts: torch.Tensor
) -> torch.Tensor:
    r = experts.shape[0]
    if torch._subclasses.fake_tensor.is_fake(h):
        return torch.empty((r, HIDDEN), dtype=torch.float16, device=h.device)
    eidx = experts.long()
    w_sel = w_d[eidx].view(torch.uint8).reshape(r, HIDDEN, INTERMEDIATE)
    s_sel = _decode_ue8m0_torch(s_d[eidx]).repeat_interleave(32, dim=-1)
    wd = _decode_e4m3_torch(w_sel) * s_sel
    return torch.bmm(wd, h.float().unsqueeze(-1)).squeeze(-1).to(torch.float16)


def _ref_rel_attn(
    q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
    rel: torch.Tensor, rel_proj: torch.Tensor, sinks: torch.Tensor,
    gate: torch.Tensor, pos: torch.Tensor, cap: int, window: int,
) -> torch.Tensor:
    seq_len = q.shape[0]
    if torch._subclasses.fake_tensor.is_fake(q):
        return torch.empty((seq_len, Q_DIM), dtype=torch.float16, device=q.device)
    p0 = int(pos.item())
    scale = 1.0 / math.sqrt(HEAD_DIM)
    out = torch.empty((seq_len, HEADS, HEAD_DIM), dtype=torch.float32, device=q.device)
    qf, kf, vf = q.float(), k_cache.float(), v_cache.float()
    relf, rpf, sinkf = rel.float(), rel_proj.float(), sinks.float()
    for t in range(seq_len):
        diag = p0 + t
        first_k = max(0, diag - window + 1) if window > 0 else 0
        keys = list(range(first_k, diag + 1))
        slots = [k % cap if window > 0 else k for k in keys]
        dists = [diag - k for k in keys]
        ks = kf[:, slots, :].repeat_interleave(3, dim=0)  # [24, nk, 128]
        vs = vf[:, slots, :].repeat_interleave(3, dim=0)  # [24, nk, 128]
        sc = torch.einsum("hd,hkd->hk", qf[t], ks) * scale  # [24, nk]
        rb = torch.zeros_like(sc)
        for j, d in enumerate(dists):
            if d < REL_EXTENT:
                rb[:, j] = relf[t] @ rpf[:, d]
        sc = sc + rb
        # Append zero-value sink logit (exact match to Inkling2CoreKernels.swift!)
        sc_aug = torch.cat([sc, sinkf[t].unsqueeze(-1)], dim=-1)
        probs = F.softmax(sc_aug, dim=-1)[:, :-1]  # [24, nk]
        out[t] = torch.einsum("hk,hkd->hd", probs, vs)
    gated = out.reshape(seq_len, Q_DIM) * torch.sigmoid(gate.float())
    return gated.to(torch.float16)


K_Q8_LINEAR = TorchMetalKernel(
    "inkling2_q8_affine_linear",
    ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"],
    Q8_LINEAR_MSL, _ref_q8_linear, METAL_PARAMS_SG, INKLING2_HELPER_MSL,
)
K_Q8_HEAD_SOFTCAP = TorchMetalKernel(
    "inkling2_q8_head_softcap",
    ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"],
    Q8_HEAD_SOFTCAP_MSL, _ref_q8_head_softcap, METAL_PARAMS_SG, INKLING2_HELPER_MSL,
)
K_Q8_EMBED = TorchMetalKernel(
    "inkling2_q8_embed",
    ["token_ids", "w_q", "scales", "biases"], ["out"],
    Q8_EMBED_MSL, _ref_q8_embed, METAL_PARAMS_SG, INKLING2_HELPER_MSL,
)
K_NVFP4_GU = TorchMetalKernel(
    "inkling2_nvfp4_gu_4_25",
    ["x", "w_gu", "s_gu", "gs_g", "gs_u", "experts"], ["out"],
    NVFP4_GU_MSL, _ref_nvfp4_gu, METAL_PARAMS_SG, INKLING2_HELPER_MSL,
)
K_NVFP4_DOWN = TorchMetalKernel(
    "inkling2_nvfp4_down_v4b",
    ["h", "w_d", "s_d", "gs_d", "experts"], ["out"],
    NVFP4_DOWN_MSL, _ref_nvfp4_down, METAL_PARAMS_SG, INKLING2_HELPER_MSL,
)
K_MXFP8_GU = TorchMetalKernel(
    "inkling2_mxfp8_gu_4_25",
    ["x", "w_gu", "s_gu", "experts"], ["out"],
    MXFP8_GU_MSL, _ref_mxfp8_gu, METAL_PARAMS_SG, INKLING2_HELPER_MSL,
)
K_MXFP8_DOWN = TorchMetalKernel(
    "inkling2_mxfp8_down_v3",
    ["h", "w_d", "s_d", "experts"], ["out"],
    MXFP8_DOWN_MSL, _ref_mxfp8_down, METAL_PARAMS_SG, INKLING2_HELPER_MSL,
)
K_REL_ATTN = TorchMetalKernel(
    "inkling2_rel_attn_f16",
    ["q", "k_cache", "v_cache", "rel", "rel_proj", "sinks", "gate", "pos", "cap", "window"], ["out"],
    REL_ATTN_MSL, _ref_rel_attn, METAL_PARAMS_SG, INKLING2_HELPER_MSL,
)

import coreai_inkling2_fused_kernels as fk
import coreai_inkling2_turbo_v3 as v3

ALL_CUSTOM_KERNELS = [
    K_Q8_LINEAR, K_Q8_HEAD_SOFTCAP, K_Q8_EMBED,
    K_NVFP4_GU, K_NVFP4_DOWN, K_MXFP8_GU, K_MXFP8_DOWN, K_REL_ATTN,
] + fk.ALL_FUSED_V2_KERNELS + v3.ALL_TURBO_V3_KERNELS


def load_m1_index() -> dict[str, str]:
    return json.loads((M1_DIR / "model.safetensors.index.json").read_text())["weight_map"]


def _bf16_to_f32_np(arr: np.ndarray) -> np.ndarray:
    """Safetensors numpy reads BF16 only via torch framework; helper converts torch tensor -> fp32/fp16."""
    return arr.astype(np.float32)


def get_m1_tensor(key: str, idx_map: dict[str, str], dtype: torch.dtype | None = None) -> torch.Tensor:
    with safe_open(M1_DIR / idx_map[key], framework="pt") as f:
        t = f.get_tensor(key)
    return t.to(dtype) if dtype is not None else t


def load_q8_packed(prefix: str, idx_map: dict[str, str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load M1 Q8 affine g=64 (weight[N,K/4] int32 view, scales[N,K/64] f16, biases[N,K/64] f16)."""
    w = get_m1_tensor(f"{prefix}.weight", idx_map).view(torch.int32).contiguous()
    s = get_m1_tensor(f"{prefix}.scales", idx_map, torch.float16).contiguous()
    b = get_m1_tensor(f"{prefix}.biases", idx_map, torch.float16).contiguous()
    return w, s, b


# --- Exact Inkling-2 Layer Sub-Modules (Core AI Exportable) ---
def unweighted_rms_norm(x: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    return unweighted_rms_norm(x, eps) * weight.float()


def scaled_l2_clip(
    x: torch.Tensor, scale: torch.Tensor | None, threshold: float, tau: torch.Tensor | None = None
) -> torch.Tensor:
    xf = x.float() if scale is None else (x.float() * scale.float())
    norm = torch.sqrt((xf * xf).sum(dim=-1, keepdim=True))
    factor = torch.clamp(threshold / (norm + 1e-6), max=1.0)
    out = xf * factor
    if tau is not None:
        out = out * tau.float()
    return out.to(torch.float16)


def depth_readout(blocks: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
    """AttnRes softmax over `[K, L, D]` completed blocks + `[L, D]` partial -> `[L, Q, D]` FP32."""
    # sources: [L, K+1, D] FP32, queries: [Q, D] FP32
    sources = torch.cat([blocks, partial.unsqueeze(0)], dim=0).permute(1, 0, 2)
    scale = 1.0 / math.sqrt(HIDDEN)
    scores = torch.matmul(sources, queries.T) * scale   # [L, K+1, Q]
    weights = F.softmax(scores, dim=1)                  # [L, K+1, Q]
    return torch.matmul(weights.transpose(1, 2), sources)  # [L, Q, D]


class Q8AffineLinear(nn.Module):
    def __init__(self, w_q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor) -> None:
        super().__init__()
        self.n_out = int(w_q.shape[0])
        self.k_in = int(w_q.shape[1]) * 4
        self.register_buffer("w_q", w_q)
        self.register_buffer("scales", scales)
        self.register_buffer("biases", biases)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[0]
        if seq_len == 32:
            # E-035a proven 2.22x win: simdgroup_half8x8 MMA BM=32 BN=32 BK=32 (68.71 dB, cos=1.0)
            groups_x = (self.n_out + 31) // 32
            return v3.K_Q8_LIN_L32_MMA(
                x, self.w_q, self.scales, self.biases, self.n_out, self.k_in,
                threads_per_grid=(groups_x * 128, 1, 1),
                threads_per_thread_group=(128, 1, 1),
                result_shapes=[[32, self.n_out]],
            )
        groups_x = (self.n_out + 7) // 8
        return K_Q8_LINEAR(
            x, self.w_q, self.scales, self.biases, self.n_out, self.k_in,
            threads_per_grid=(groups_x * 128, seq_len, 1),
            threads_per_thread_group=(128, 1, 1),
            result_shapes=[[seq_len, self.n_out]],
        )


class StatefulShortConv(nn.Module):
    """Exact Inkling-2 ShortConvolution (kernel=4, divisor=sqrt(5)) via fused Metal K_SHORT_CONV."""

    def __init__(self, conv_weight: torch.Tensor, channels: int) -> None:
        super().__init__()
        # conv_weight: [C, 4, 1] -> taps: [4, C] FP32
        self.channels = channels
        self.register_buffer("taps", conv_weight.squeeze(-1).T.float().contiguous())
        self.register_buffer("conv_state", torch.zeros(3, channels, dtype=torch.float16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[0]
        gx = (self.channels + 127) // 128
        pk = fk.K_SHORT_CONV(
            x, self.conv_state, self.taps, self.channels, seq_len,
            threads_per_grid=(gx * 128, 1, 1),
            threads_per_thread_group=(128, 1, 1),
            result_shapes=[[seq_len + 3, self.channels]],
        )
        self.conv_state.copy_(pk[seq_len:, :])
        return pk[:seq_len, :]


class StatefulDynamicShortConv(nn.Module):
    """Exact Inkling-2 DynamicShortConvolution (Global layers, kernel=4, divisor=3) via fused Metal K_DYN_SHORT_CONV."""

    def __init__(self, static_weight: torch.Tensor, weight_proj_w: torch.Tensor) -> None:
        super().__init__()
        # static_weight: [4, 1024] -> static_w_flat: [1024, 4] FP32; weight_proj_w: [32, 2304] FP32
        self.register_buffer("static_w_flat", static_weight.float().T.contiguous())
        self.register_buffer("weight_proj_w", weight_proj_w.float().contiguous())
        self.register_buffer("conv_state", torch.zeros(3, KV_DIM, dtype=torch.float16))

    def forward(self, x: torch.Tensor, ctrl_in: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[0]
        dyn = torch.matmul(ctrl_in.float(), self.weight_proj_w.T).reshape(seq_len, KV_HEADS, 4).contiguous()
        pk = fk.K_DYN_SHORT_CONV(
            x, self.conv_state, self.static_w_flat, dyn, seq_len,
            threads_per_grid=(8 * 128, 1, 1),
            threads_per_thread_group=(128, 1, 1),
            result_shapes=[[seq_len + 3, KV_DIM]],
        )
        self.conv_state.copy_(pk[seq_len:, :])
        return pk[:seq_len, :]


class LoopMessageGate(nn.Module):
    """Exact Inkling-2 LoopMessageGate (rank=64, branchless use_messages 0.0/1.0 mask)."""

    def __init__(self, down_w: torch.Tensor, forget_w: torch.Tensor, gain_w: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("down_w", down_w.to(torch.float16).contiguous())     # [64, 4608]
        self.register_buffer("forget_w", forget_w.float().contiguous())          # [2304, 64]
        self.register_buffer("gain_w", gain_w.float().contiguous())              # [2304, 64]

    def forward(self, inp: torch.Tensor, msg: torch.Tensor, use_msg: torch.Tensor) -> torch.Tensor:
        # inp, msg: [L, 2304] FP32; use_msg: [1] FP32 (0.0 on pass 0, 1.0 on pass 1/2)
        pair = torch.cat([unweighted_rms_norm(inp), unweighted_rms_norm(msg)], dim=-1).to(torch.float16)
        h = torch.matmul(pair, self.down_w.T).float()
        forget = torch.tanh(torch.matmul(h, self.forget_w.T))
        gain = torch.tanh(torch.matmul(h, self.gain_w.T))
        return inp + use_msg * (-forget * inp + gain * msg)


class Inkling2CoreAIDecoderLayer(nn.Module):
    """Complete 1-layer Inkling-2-Mini Decoder Layer (SWA/Global, Loop/Non-Loop, NVFP4/MXFP8)
    with fused Q8 dense projections, stateful ShortConv/DynamicShortConv, stateful KV cache,
    fused Relative Attention + Sinks, and Path A lossless NVFP4/MXFP8 MoE.
    """

    def __init__(
        self, layer_idx: int, idx_map: dict[str, str], seq_len: int = 1, global_kv_cap: int = 4096
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.seq_len = seq_len
        self.is_sliding = layer_idx in LOCAL_LAYERS
        self.is_loop = layer_idx in LOOP_LAYERS
        self.is_block_boundary = (layer_idx % 6 == 0)
        self.is_mxfp8 = layer_idx in MXFP8_LAYERS
        self.kv_cap = SWA_WINDOW if self.is_sliding else global_kv_cap
        self.window = SWA_WINDOW if self.is_sliding else 0

        p = f"language_model.model.layers.{layer_idx}"
        self.register_buffer("seq_offsets", torch.arange(seq_len, dtype=torch.int32))
        self.register_buffer("k_cache", torch.zeros(KV_HEADS, self.kv_cap, HEAD_DIM, dtype=torch.float16))
        self.register_buffer("v_cache", torch.zeros(KV_HEADS, self.kv_cap, HEAD_DIM, dtype=torch.float16))

        # AttnRes queries (FP32)
        if layer_idx > 0:
            aq = get_m1_tensor(f"{p}.attention_input.query", idx_map, torch.float32)
            self.register_buffer("attn_res_q", aq.reshape(-1, HIDDEN).contiguous())
        mq = get_m1_tensor(f"{p}.mlp_input.query", idx_map, torch.float32)
        self.register_buffer("mlp_res_q", mq.reshape(1, HIDDEN).contiguous())

        # Input RMSNorms (FP32)
        if self.is_sliding:
            self.register_buffer("input_norm_w", get_m1_tensor(f"{p}.input_layernorm.weight", idx_map, torch.float32))
        else:
            self.register_buffer("q_norm_w", get_m1_tensor(f"{p}.q_input_layernorm.weight", idx_map, torch.float32))
            self.register_buffer("k_norm_w", get_m1_tensor(f"{p}.k_input_layernorm.weight", idx_map, torch.float32))
            self.register_buffer("v_norm_w", get_m1_tensor(f"{p}.v_input_layernorm.weight", idx_map, torch.float32))
        self.register_buffer("post_attn_norm_w", get_m1_tensor(f"{p}.post_attention_layernorm.weight", idx_map, torch.float32))

        # Loop Message Gates (L6..L17) packed for batched fused K_MSG_DOWN + K_MSG_UP_F16/F32!
        if self.is_loop:
            qkv_downs, qkv_fgs = [], []
            for nm in ("q", "k", "v"):
                gp = f"{p}.{nm}_message_gate"
                qkv_downs.append(get_m1_tensor(f"{gp}.down_proj.weight", idx_map, torch.float16).contiguous())
                fw = get_m1_tensor(f"{gp}.forget_gate_proj.weight", idx_map, torch.float16).contiguous()
                gw = get_m1_tensor(f"{gp}.message_gate_proj.weight", idx_map, torch.float16).contiguous()
                qkv_fgs.append(torch.cat([fw, gw], dim=-1))
            self.register_buffer("qkv_down_w", torch.stack(qkv_downs, dim=0).contiguous())
            self.register_buffer("qkv_fg_w", torch.stack(qkv_fgs, dim=0).contiguous())
            nw3 = (
                self.input_norm_w.unsqueeze(0).expand(3, -1).contiguous()
                if self.is_sliding
                else torch.stack([self.q_norm_w, self.k_norm_w, self.v_norm_w], dim=0).contiguous()
            )
            self.register_buffer("qkv_norm_w", nw3)
            mgp = f"{p}.mlp_message_gate"
            self.register_buffer("mlp_down_w", get_m1_tensor(f"{mgp}.down_proj.weight", idx_map, torch.float16).unsqueeze(0).contiguous())
            mfw = get_m1_tensor(f"{mgp}.forget_gate_proj.weight", idx_map, torch.float16).contiguous()
            mgw = get_m1_tensor(f"{mgp}.message_gate_proj.weight", idx_map, torch.float16).contiguous()
            self.register_buffer("mlp_fg_w", torch.cat([mfw, mgw], dim=-1).unsqueeze(0).contiguous())
            self.register_buffer("mlp_norm_w", self.post_attn_norm_w.unsqueeze(0).contiguous())

        # Fused Q8 Q+R+Gate ([6528, 2304]), K ([1024, 2304]), V ([1024, 2304]), O ([2304, 3072])
        wq, sq, bq = load_q8_packed(f"{p}.self_attn.q_proj", idx_map)
        wr, sr, br = load_q8_packed(f"{p}.self_attn.r_proj", idx_map)
        wg, sg, bg = load_q8_packed(f"{p}.self_attn.gate_proj", idx_map)
        self.qrg_proj = Q8AffineLinear(
            torch.cat([wq, wr, wg], dim=0).contiguous(),
            torch.cat([sq, sr, sg], dim=0).contiguous(),
            torch.cat([bq, br, bg], dim=0).contiguous(),
        )
        self.k_proj = Q8AffineLinear(*load_q8_packed(f"{p}.self_attn.k_proj", idx_map))
        self.v_proj = Q8AffineLinear(*load_q8_packed(f"{p}.self_attn.v_proj", idx_map))
        self.o_proj = Q8AffineLinear(*load_q8_packed(f"{p}.self_attn.o_proj", idx_map))

        # Attention metadata & ShortConvs
        self.register_buffer("sink_w", get_m1_tensor(f"{p}.self_attn.sink_proj.weight", idx_map, torch.float16).contiguous())
        self.register_buffer("rel_proj", get_m1_tensor(f"{p}.self_attn.rel_proj", idx_map, torch.float16).contiguous())
        self.register_buffer("q_scale_2d", get_m1_tensor(f"{p}.self_attn.q_scale", idx_map, torch.float32).reshape(HEADS, HEAD_DIM).contiguous())
        self.register_buffer("rel_scale_2d", get_m1_tensor(f"{p}.self_attn.rel_scale", idx_map, torch.float32).reshape(HEADS, D_REL).contiguous())

        if self.is_sliding:
            self.k_sconv = StatefulShortConv(get_m1_tensor(f"{p}.self_attn.k_sconv.conv.weight", idx_map), KV_DIM)
            self.v_sconv = StatefulShortConv(get_m1_tensor(f"{p}.self_attn.v_sconv.conv.weight", idx_map), KV_DIM)
        else:
            self.k_sconv = StatefulDynamicShortConv(
                get_m1_tensor(f"{p}.self_attn.k_sconv.static_weight", idx_map),
                get_m1_tensor(f"{p}.self_attn.k_sconv.weight_proj.weight", idx_map),
            )
            self.v_sconv = StatefulDynamicShortConv(
                get_m1_tensor(f"{p}.self_attn.v_sconv.static_weight", idx_map),
                get_m1_tensor(f"{p}.self_attn.v_sconv.weight_proj.weight", idx_map),
            )
        self.attn_sconv = StatefulShortConv(get_m1_tensor(f"{p}.attn_sconv.conv.weight", idx_map), HIDDEN)
        self.mlp_sconv = StatefulShortConv(get_m1_tensor(f"{p}.mlp_sconv.conv.weight", idx_map), HIDDEN)

        # Router (FP32) + MoE Switch Weights (Path A lossless NVFP4 or MXFP8!)
        self.register_buffer("router_w", get_m1_tensor(f"{p}.mlp.gate_weight", idx_map, torch.float32).contiguous())
        self.register_buffer("router_bias", get_m1_tensor(f"{p}.mlp.e_score_correction_bias", idx_map, torch.float32).contiguous())
        sp = f"{p}.mlp.switch_mlp"
        mwg = get_m1_tensor(f"{sp}.gate_proj.weight", idx_map)
        msg = get_m1_tensor(f"{sp}.gate_proj.scales", idx_map)
        mwu = get_m1_tensor(f"{sp}.up_proj.weight", idx_map)
        msu = get_m1_tensor(f"{sp}.up_proj.scales", idx_map)
        mwd = get_m1_tensor(f"{sp}.down_proj.weight", idx_map)
        msd = get_m1_tensor(f"{sp}.down_proj.scales", idx_map)
        w_gu = torch.empty((N_EXPERTS, 2 * INTERMEDIATE, mwg.shape[2]), dtype=torch.int32)
        w_gu[:, 0::2, :] = mwg.view(torch.int32)
        w_gu[:, 1::2, :] = mwu.view(torch.int32)
        s_gu = torch.empty((N_EXPERTS, 2 * INTERMEDIATE, msg.shape[2]), dtype=torch.uint8)
        s_gu[:, 0::2, :] = msg
        s_gu[:, 1::2, :] = msu
        self.register_buffer("moe_w_gu", w_gu.contiguous())
        self.register_buffer("moe_s_gu", s_gu.contiguous())
        self.register_buffer("moe_w_d", mwd.view(torch.int32).contiguous())
        self.register_buffer("moe_s_d", msd.contiguous())
        if not self.is_mxfp8:
            self.register_buffer("moe_gs_g", get_m1_tensor(f"{sp}.gate_proj.weight_scale_2", idx_map, torch.float32).contiguous())
            self.register_buffer("moe_gs_u", get_m1_tensor(f"{sp}.up_proj.weight_scale_2", idx_map, torch.float32).contiguous())
            self.register_buffer("moe_gs_d", get_m1_tensor(f"{sp}.down_proj.weight_scale_2", idx_map, torch.float32).contiguous())

    def forward(
        self,
        hidden: torch.Tensor,
        blocks: torch.Tensor | None,
        pos: torch.Tensor,
        messages_4: torch.Tensor | None = None,
        use_messages: torch.Tensor | None = None,
        slots_swa: torch.Tensor | None = None,
        slots_glob: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = self.seq_len
        h_f32 = hidden.float()

        if self.layer_idx > 0:
            assert blocks is not None
            n_q = self.attn_res_q.shape[0]
            ro = fk.K_DEPTH_READOUT(
                blocks, h_f32, self.attn_res_q, blocks.shape[0],
                threads_per_grid=(256, seq_len, n_q), threads_per_thread_group=(256, 1, 1),
                result_shapes=[[seq_len, n_q, HIDDEN]],
            )
        else:
            ro = h_f32.unsqueeze(1)

        if self.is_loop:
            assert messages_4 is not None and use_messages is not None
            inp3 = (
                ro[:, 0:1, :].transpose(0, 1).expand(3, seq_len, HIDDEN).contiguous()
                if self.is_sliding
                else ro.transpose(0, 1).contiguous()
            )
            msg3 = messages_4[0:3]
            h3 = fk.K_MSG_DOWN(
                inp3, msg3, use_messages, self.qkv_down_w,
                threads_per_grid=(16 * 128, seq_len, 3), threads_per_thread_group=(128, 1, 1),
                result_shapes=[[3, seq_len, 64]],
            )
            qkv_in = fk.K_MSG_UP_F16(
                inp3, msg3, h3, use_messages, self.qkv_fg_w, self.qkv_norm_w,
                threads_per_grid=(256, seq_len, 3), threads_per_thread_group=(256, 1, 1),
                result_shapes=[[3, seq_len, HIDDEN]],
            )
            q_in, k_in, v_in = qkv_in[0], qkv_in[1], qkv_in[2]
        elif self.is_sliding:
            n_in = rms_norm(ro[:, 0, :], self.input_norm_w).to(torch.float16)
            q_in = k_in = v_in = n_in
        else:
            q_in = rms_norm(ro[:, 0, :], self.q_norm_w).to(torch.float16)
            k_in = rms_norm(ro[:, 1, :], self.k_norm_w).to(torch.float16)
            v_in = rms_norm(ro[:, 2, :], self.v_norm_w).to(torch.float16)

        qrg = self.qrg_proj(q_in)
        sinks = torch.matmul(q_in, self.sink_w.T)
        k_raw = self.k_proj(k_in)
        v_raw = self.v_proj(v_in)

        if self.is_sliding:
            k_new, v_new, k_st_new, v_st_new = v3.K_KV_SCONV_PREP_PAIR(
                k_raw, v_raw, self.k_sconv.conv_state, self.v_sconv.conv_state,
                self.k_sconv.taps, self.v_sconv.taps, seq_len,
                threads_per_grid=(16 * 32, 1, 1), threads_per_thread_group=(32, 1, 1),
                result_shapes=[[KV_HEADS, seq_len, HEAD_DIM], [KV_HEADS, seq_len, HEAD_DIM], [3, KV_DIM], [3, KV_DIM]],
            )
            self.k_sconv.conv_state.copy_(k_st_new)
            self.v_sconv.conv_state.copy_(v_st_new)
        else:
            keys = self.k_sconv(k_raw, k_in)
            vals = self.v_sconv(v_raw, v_in)
            k_new = fk.K_KV_PREP(
                keys, 0, threads_per_grid=(8 * 32, seq_len, 1), threads_per_thread_group=(32, 1, 1),
                result_shapes=[[KV_HEADS, seq_len, HEAD_DIM]],
            )
            v_new = fk.K_KV_PREP(
                vals, 1, threads_per_grid=(8 * 32, seq_len, 1), threads_per_thread_group=(32, 1, 1),
                result_shapes=[[KV_HEADS, seq_len, HEAD_DIM]],
            )

        if self.is_sliding:
            if slots_swa is not None:
                slots64 = slots_swa
            else:
                p_idx = pos + self.seq_offsets
                slots64 = (p_idx - torch.div(p_idx, self.kv_cap, rounding_mode="floor") * self.kv_cap).to(torch.int64)
        else:
            slots64 = slots_glob if slots_glob is not None else (pos + self.seq_offsets).to(torch.int64)
        self.k_cache.index_copy_(1, slots64, k_new)
        self.v_cache.index_copy_(1, slots64, v_new)

        if seq_len <= 3:
            if self.window == 0:
                part, st = v3.K_REL_ATTN_V3_SPLIT8(
                    qrg, self.k_cache, self.v_cache, self.q_scale_2d, self.rel_scale_2d,
                    self.rel_proj, pos, self.kv_cap, self.window,
                    threads_per_grid=(24 * 128, seq_len, 8), threads_per_thread_group=(128, 1, 1),
                    result_shapes=[[seq_len, 24, 8, 128], [seq_len, 24, 8, 2]],
                )
                gated = v3.K_REL_ATTN_V3_REDUCE8(
                    part, st, sinks, qrg,
                    threads_per_grid=(24 * 128, seq_len, 1), threads_per_thread_group=(128, 1, 1),
                    result_shapes=[[seq_len, Q_DIM]],
                )
            else:
                part, st = v3.K_REL_ATTN_V3_SPLIT4(
                    qrg, self.k_cache, self.v_cache, self.q_scale_2d, self.rel_scale_2d,
                    self.rel_proj, pos, self.kv_cap, self.window,
                    threads_per_grid=(24 * 128, seq_len, 4), threads_per_thread_group=(128, 1, 1),
                    result_shapes=[[seq_len, 24, 4, 128], [seq_len, 24, 4, 2]],
                )
                gated = v3.K_REL_ATTN_V3_REDUCE4(
                    part, st, sinks, qrg,
                    threads_per_grid=(24 * 128, seq_len, 1), threads_per_thread_group=(128, 1, 1),
                    result_shapes=[[seq_len, Q_DIM]],
                )
        else:
            gated = v3.K_REL_ATTN_V3_SINGLE(
                qrg, self.k_cache, self.v_cache, self.q_scale_2d, self.rel_scale_2d,
                self.rel_proj, sinks, pos, self.kv_cap, self.window,
                threads_per_grid=(24 * 128, seq_len, 1), threads_per_thread_group=(128, 1, 1),
                result_shapes=[[seq_len, Q_DIM]],
            )
        attn_out = self.o_proj(gated)

        if self.is_block_boundary:
            new_blk = unweighted_rms_norm(h_f32).unsqueeze(0)
            out_blocks = new_blk if blocks is None else torch.cat([blocks, new_blk], dim=0)
        else:
            assert blocks is not None
            out_blocks = blocks

        residual, attn_st_new = v3.K_ATTN_EPILOGUE(
            attn_out, hidden, self.attn_sconv.conv_state, self.attn_sconv.taps,
            seq_len, 1 if self.is_block_boundary else 0,
            threads_per_grid=(18 * 128, 1, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[seq_len, HIDDEN], [3, HIDDEN]],
        )
        self.attn_sconv.conv_state.copy_(attn_st_new)

        mlp_base = fk.K_DEPTH_READOUT(
            out_blocks, residual, self.mlp_res_q, out_blocks.shape[0],
            threads_per_grid=(256, seq_len, 1), threads_per_thread_group=(256, 1, 1),
            result_shapes=[[seq_len, 1, HIDDEN]],
        )[:, 0, :]
        if self.is_loop:
            assert messages_4 is not None and use_messages is not None
            mb_1 = mlp_base.unsqueeze(0)
            hm = fk.K_MSG_DOWN(
                mb_1, messages_4[3:4], use_messages, self.mlp_down_w,
                threads_per_grid=(16 * 128, seq_len, 1), threads_per_thread_group=(128, 1, 1),
                result_shapes=[[1, seq_len, 64]],
            )
            mlp_in_f32 = fk.K_MSG_UP_F32(
                mb_1, messages_4[3:4], hm, use_messages, self.mlp_fg_w, self.mlp_norm_w,
                threads_per_grid=(256, seq_len, 1), threads_per_thread_group=(256, 1, 1),
                result_shapes=[[1, seq_len, HIDDEN]],
            )[0]
        else:
            mlp_in_f32 = rms_norm(mlp_base, self.post_attn_norm_w)
        mlp_in_f16 = mlp_in_f32.to(torch.float16)

        rt = fk.K_ROUTER_TOP8(
            torch.matmul(mlp_in_f32, self.router_w.T), self.router_bias,
            threads_per_grid=(32, seq_len, 1), threads_per_thread_group=(32, 1, 1),
            result_shapes=[[seq_len, 16]],
        )
        routes = seq_len * TOP_K
        exp_flat = rt[:, :TOP_K].to(torch.int32).reshape(routes)
        r_weights = rt[:, TOP_K:]
        if self.is_mxfp8:
            if seq_len == 1:
                mid = v3.K_MXFP8_GU_L1_V3(
                    mlp_in_f16, self.moe_w_gu, self.moe_s_gu, exp_flat,
                    threads_per_grid=(144 * 128, routes, 1), threads_per_thread_group=(128, 1, 1),
                    result_shapes=[[routes, INTERMEDIATE]],
                )
                down = v3.K_MXFP8_DOWN_L1_V3(
                    mid, self.moe_w_d, self.moe_s_d, exp_flat,
                    threads_per_grid=(288 * 128, routes, 1), threads_per_thread_group=(128, 1, 1),
                    result_shapes=[[routes, HIDDEN]],
                )
            elif seq_len == 3:
                mid = v3.K_MXFP8_GU_L3_V3(
                    mlp_in_f16, self.moe_w_gu, self.moe_s_gu, exp_flat,
                    threads_per_grid=(144 * 128, routes, 1), threads_per_thread_group=(128, 1, 1),
                    result_shapes=[[routes, INTERMEDIATE]],
                )
                down = v3.K_MXFP8_DOWN_L3_V3(
                    mid, self.moe_w_d, self.moe_s_d, exp_flat,
                    threads_per_grid=(288 * 128, routes, 1), threads_per_thread_group=(128, 1, 1),
                    result_shapes=[[routes, HIDDEN]],
                )
            else:
                mid = v3.K_MXFP8_GU_L32_V3(
                    mlp_in_f16, self.moe_w_gu, self.moe_s_gu, exp_flat,
                    threads_per_grid=(144 * 128, 128, 1), threads_per_thread_group=(128, 1, 1),
                    result_shapes=[[routes, INTERMEDIATE]],
                )
                down = v3.K_MXFP8_DOWN_L32_V3(
                    mid, self.moe_w_d, self.moe_s_d, exp_flat,
                    threads_per_grid=(288 * 128, 128, 1), threads_per_thread_group=(128, 1, 1),
                    result_shapes=[[routes, HIDDEN]],
                )
        else:
            if seq_len == 1:
                mid = v3.K_NVFP4_GU_L1_V3(
                    mlp_in_f16, self.moe_w_gu, self.moe_s_gu, self.moe_gs_g, self.moe_gs_u, exp_flat,
                    threads_per_grid=(144 * 128, routes, 1), threads_per_thread_group=(128, 1, 1),
                    result_shapes=[[routes, INTERMEDIATE]],
                )
                down = v3.K_NVFP4_DOWN_L1_V3(
                    mid, self.moe_w_d, self.moe_s_d, self.moe_gs_d, exp_flat,
                    threads_per_grid=(288 * 128, routes, 1), threads_per_thread_group=(128, 1, 1),
                    result_shapes=[[routes, HIDDEN]],
                )
            elif seq_len == 3:
                mid = v3.K_NVFP4_GU_L3_V3(
                    mlp_in_f16, self.moe_w_gu, self.moe_s_gu, self.moe_gs_g, self.moe_gs_u, exp_flat,
                    threads_per_grid=(144 * 128, routes, 1), threads_per_thread_group=(128, 1, 1),
                    result_shapes=[[routes, INTERMEDIATE]],
                )
                down = v3.K_NVFP4_DOWN_L3_V3(
                    mid, self.moe_w_d, self.moe_s_d, self.moe_gs_d, exp_flat,
                    threads_per_grid=(288 * 128, routes, 1), threads_per_thread_group=(128, 1, 1),
                    result_shapes=[[routes, HIDDEN]],
                )
            else:
                mid = v3.K_NVFP4_GU_L32_V3(
                    mlp_in_f16, self.moe_w_gu, self.moe_s_gu, self.moe_gs_g, self.moe_gs_u, exp_flat,
                    threads_per_grid=(144 * 128, 128, 1), threads_per_thread_group=(128, 1, 1),
                    result_shapes=[[routes, INTERMEDIATE]],
                )
                down = v3.K_NVFP4_DOWN_L32_V3(
                    mid, self.moe_w_d, self.moe_s_d, self.moe_gs_d, exp_flat,
                    threads_per_grid=(288 * 128, 128, 1), threads_per_thread_group=(128, 1, 1),
                    result_shapes=[[routes, HIDDEN]],
                )
        final_hidden, mlp_st_new = v3.K_MOE_EPILOGUE(
            down, r_weights, residual, self.mlp_sconv.conv_state, self.mlp_sconv.taps, seq_len,
            threads_per_grid=(18 * 128, 1, 1), threads_per_thread_group=(128, 1, 1),
            result_shapes=[[seq_len, HIDDEN], [3, HIDDEN]],
        )
        self.mlp_sconv.conv_state.copy_(mlp_st_new)
        return final_hidden, out_blocks


def extract_mutated_state_names(ep: torch.export.ExportedProgram) -> list[str]:
    """Return deterministic clean state names matching ep.graph_signature mutated buffer order."""
    mutated_targets = set(ep.graph_signature.buffers_to_mutate.values())
    names: list[str] = []
    for inp_name, buf_target in ep.graph_signature.inputs_to_buffers.items():
        if buf_target in mutated_targets:
            names.append(buf_target.replace(".", "_"))
    return names


def snr_db(ref: np.ndarray, got: np.ndarray) -> tuple[float, float, float]:
    r = ref.astype(np.float64).ravel()
    g = got.astype(np.float64).ravel()
    err = float(np.sum((g - r) ** 2))
    sig = float(np.sum(r ** 2))
    snr = 150.0 if err == 0.0 else 10.0 * math.log10(max(sig, 1e-30) / err)
    cos = float(np.dot(r, g) / max(np.linalg.norm(r) * np.linalg.norm(g), 1e-30))
    return round(snr, 2), round(float(np.max(np.abs(g - r))), 6), round(cos, 6)
