#!/usr/bin/env python3
"""E-035b Turbo V3 Metal 4 Kernels (Zero-Stack-Spill Template Unrolled + SWA Split-4 + Global Split-8).

Apple Family 9 (M3 Max, apple9) compiler laws discovered & verified in E-035a/E-035b:
  1. Dynamic `for (j < cnt)` over local arrays (`x0[3]`, `g0[3]`) spills to thread stack RAM!
     Use compile-time `template<uint Tokens>` + `#pragma unroll` + `switch (cnt)` -> 0 stack spill.
  2. SWA layers (`window=1024`) need `SPLITS=4` (`24*4=96` TGs) to saturate all 40 GPU cores;
     Global layers (`window=0`) use `SPLITS=8` (`24*8=192` TGs -> 4.34x verified speedup at 4K!).
  3. `Q8 L=32` uses `simdgroup_half8x8` MMA (`BM=32, BN=32, BK=32` -> 2.22x verified speedup!).
  4. `Q8 L=1/L=3` keeps V2 (`K_Q8_LINEAR`) which beat R=4 / M=3 tiled on M3 Max SLC/occupancy.
  5. `DSpark Q4` uses register-clean `M=4 x 2` (`tgid.y in {0,1}`, no `xp[8]` pointer array spill)
     + `Q4 Head M=2` + `Fused Markov Argmax`.
"""
from __future__ import annotations

import torch
from coreai_torch import MetalParameter, TorchMetalKernel

METAL_PARAMS_TG = [
    MetalParameter(name="tgid", dtype="uint3", attr="threadgroup_position_in_grid"),
    MetalParameter(name="tid", dtype="uint", attr="thread_index_in_threadgroup"),
    MetalParameter(name="sg_id", dtype="uint", attr="simdgroup_index_in_threadgroup"),
    MetalParameter(name="lane_id", dtype="uint", attr="thread_index_in_simdgroup"),
]

TURBO_V3_HELPER_MSL = """
#ifndef INKLING2_TURBO_V3_HELPERS_H
#define INKLING2_TURBO_V3_HELPERS_H
constant half V3_E2M1_H[16] = {
    0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h,
   -0.0h,-0.5h,-1.0h,-1.5h,-2.0h,-3.0h,-4.0h,-6.0h
};
inline float v3_e4m3(uchar bits) {
    uint mag = bits & 127u;
    ushort sign = ushort(bits & 128u) << 8;
    if (mag == 127u) return float(as_type<half>(ushort(sign | 0x7f80u)));
    return float(as_type<half>(ushort(sign | (mag << 7)))) * 256.0f;
}
inline float v3_ue8m0(uchar bits) {
    return bits == 0u ? ldexp(1.0f, -127) : as_type<float>(uint(bits) << 23);
}

// Compile-time unrolled NVFP4 v4b Gate+Up+Softcapped-SwiGLU (ZERO stack spill on Apple9 GPU!)
template<uint Tokens>
inline void v3_nvfp4_gu_tmpl(
    const device half* x_base,
    const device int* wg0, const device uchar* sg0,
    const device int* wu0, const device uchar* su0,
    const device int* wg1, const device uchar* sg1,
    const device int* wu1, const device uchar* su1,
    float gsc_glob, float usc_glob,
    device half* out_base,
    thread const uint* rts,
    uint first, uint lane
) {
    float g0[Tokens], u0[Tokens], g1[Tokens], u1[Tokens];
    #pragma unroll
    for (uint j = 0u; j < Tokens; ++j) { g0[j] = 0.0f; u0[j] = 0.0f; g1[j] = 0.0f; u1[j] = 0.0f; }

    for (uint col = lane * 16u; col < 2304u; col += 512u) {
        half4 x0[Tokens], x1[Tokens], x2[Tokens], x3[Tokens];
        #pragma unroll
        for (uint j = 0u; j < Tokens; ++j) {
            const device half* xp = x_base + size_t(rts[j] >> 3) * 2304u + col;
            x0[j] = *(const device half4*)(xp);
            x1[j] = *(const device half4*)(xp + 4u);
            x2[j] = *(const device half4*)(xp + 8u);
            x3[j] = *(const device half4*)(xp + 12u);
        }
        const uint wo = col >> 3, so = col >> 4;
        {
            uint2 w = *(const device uint2*)(wg0 + wo); float sc = v3_e4m3(sg0[so]);
            half4 v0(V3_E2M1_H[w.x&15u], V3_E2M1_H[(w.x>>4)&15u], V3_E2M1_H[(w.x>>8)&15u], V3_E2M1_H[(w.x>>12)&15u]);
            half4 v1(V3_E2M1_H[(w.x>>16)&15u], V3_E2M1_H[(w.x>>20)&15u], V3_E2M1_H[(w.x>>24)&15u], V3_E2M1_H[(w.x>>28)&15u]);
            half4 v2(V3_E2M1_H[w.y&15u], V3_E2M1_H[(w.y>>4)&15u], V3_E2M1_H[(w.y>>8)&15u], V3_E2M1_H[(w.y>>12)&15u]);
            half4 v3(V3_E2M1_H[(w.y>>16)&15u], V3_E2M1_H[(w.y>>20)&15u], V3_E2M1_H[(w.y>>24)&15u], V3_E2M1_H[(w.y>>28)&15u]);
            #pragma unroll
            for (uint j = 0u; j < Tokens; ++j) g0[j] = fma(float(dot(x0[j],v0)+dot(x1[j],v1)+dot(x2[j],v2)+dot(x3[j],v3)), sc, g0[j]);
        }
        {
            uint2 w = *(const device uint2*)(wu0 + wo); float sc = v3_e4m3(su0[so]);
            half4 v0(V3_E2M1_H[w.x&15u], V3_E2M1_H[(w.x>>4)&15u], V3_E2M1_H[(w.x>>8)&15u], V3_E2M1_H[(w.x>>12)&15u]);
            half4 v1(V3_E2M1_H[(w.x>>16)&15u], V3_E2M1_H[(w.x>>20)&15u], V3_E2M1_H[(w.x>>24)&15u], V3_E2M1_H[(w.x>>28)&15u]);
            half4 v2(V3_E2M1_H[w.y&15u], V3_E2M1_H[(w.y>>4)&15u], V3_E2M1_H[(w.y>>8)&15u], V3_E2M1_H[(w.y>>12)&15u]);
            half4 v3(V3_E2M1_H[(w.y>>16)&15u], V3_E2M1_H[(w.y>>20)&15u], V3_E2M1_H[(w.y>>24)&15u], V3_E2M1_H[(w.y>>28)&15u]);
            #pragma unroll
            for (uint j = 0u; j < Tokens; ++j) u0[j] = fma(float(dot(x0[j],v0)+dot(x1[j],v1)+dot(x2[j],v2)+dot(x3[j],v3)), sc, u0[j]);
        }
        {
            uint2 w = *(const device uint2*)(wg1 + wo); float sc = v3_e4m3(sg1[so]);
            half4 v0(V3_E2M1_H[w.x&15u], V3_E2M1_H[(w.x>>4)&15u], V3_E2M1_H[(w.x>>8)&15u], V3_E2M1_H[(w.x>>12)&15u]);
            half4 v1(V3_E2M1_H[(w.x>>16)&15u], V3_E2M1_H[(w.x>>20)&15u], V3_E2M1_H[(w.x>>24)&15u], V3_E2M1_H[(w.x>>28)&15u]);
            half4 v2(V3_E2M1_H[w.y&15u], V3_E2M1_H[(w.y>>4)&15u], V3_E2M1_H[(w.y>>8)&15u], V3_E2M1_H[(w.y>>12)&15u]);
            half4 v3(V3_E2M1_H[(w.y>>16)&15u], V3_E2M1_H[(w.y>>20)&15u], V3_E2M1_H[(w.y>>24)&15u], V3_E2M1_H[(w.y>>28)&15u]);
            #pragma unroll
            for (uint j = 0u; j < Tokens; ++j) g1[j] = fma(float(dot(x0[j],v0)+dot(x1[j],v1)+dot(x2[j],v2)+dot(x3[j],v3)), sc, g1[j]);
        }
        {
            uint2 w = *(const device uint2*)(wu1 + wo); float sc = v3_e4m3(su1[so]);
            half4 v0(V3_E2M1_H[w.x&15u], V3_E2M1_H[(w.x>>4)&15u], V3_E2M1_H[(w.x>>8)&15u], V3_E2M1_H[(w.x>>12)&15u]);
            half4 v1(V3_E2M1_H[(w.x>>16)&15u], V3_E2M1_H[(w.x>>20)&15u], V3_E2M1_H[(w.x>>24)&15u], V3_E2M1_H[(w.x>>28)&15u]);
            half4 v2(V3_E2M1_H[w.y&15u], V3_E2M1_H[(w.y>>4)&15u], V3_E2M1_H[(w.y>>8)&15u], V3_E2M1_H[(w.y>>12)&15u]);
            half4 v3(V3_E2M1_H[(w.y>>16)&15u], V3_E2M1_H[(w.y>>20)&15u], V3_E2M1_H[(w.y>>24)&15u], V3_E2M1_H[(w.y>>28)&15u]);
            #pragma unroll
            for (uint j = 0u; j < Tokens; ++j) u1[j] = fma(float(dot(x0[j],v0)+dot(x1[j],v1)+dot(x2[j],v2)+dot(x3[j],v3)), sc, u1[j]);
        }
    }
    #pragma unroll
    for (uint j = 0u; j < Tokens; ++j) {
        float gv0 = simd_sum(g0[j]) * gsc_glob, uv0 = simd_sum(u0[j]) * usc_glob;
        float gv1 = simd_sum(g1[j]) * gsc_glob, uv1 = simd_sum(u1[j]) * usc_glob;
        if (lane == 0u) {
            device half* op = out_base + size_t(rts[j]) * 1152u + first;
            op[0u] = half((metal::precise::tanh(gv0 * 0.25f) * 4.0f) / (1.0f + metal::precise::exp(-gv0)) * (metal::precise::tanh(uv0 * 0.04f) * 25.0f));
            op[1u] = half((metal::precise::tanh(gv1 * 0.25f) * 4.0f) / (1.0f + metal::precise::exp(-gv1)) * (metal::precise::tanh(uv1 * 0.04f) * 25.0f));
        }
    }
}

// Compile-time unrolled NVFP4 v4b Down (Outputs=2 for optimal occupancy on Tokens>=2!)
template<uint Tokens>
inline void v3_nvfp4_down_tmpl(
    const device half* h_base,
    const device int* wd0, const device uchar* sd0,
    const device int* wd1, const device uchar* sd1,
    float gsc_glob,
    device half* out_base,
    thread const uint* rts,
    uint first, uint lane
) {
    float s0[Tokens], s1[Tokens];
    #pragma unroll
    for (uint j = 0u; j < Tokens; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }

    for (uint col = lane * 16u; col < 1152u; col += 512u) {
        half4 x0[Tokens], x1[Tokens], x2[Tokens], x3[Tokens];
        #pragma unroll
        for (uint j = 0u; j < Tokens; ++j) {
            const device half* hp = h_base + size_t(rts[j]) * 1152u + col;
            x0[j] = *(const device half4*)(hp);
            x1[j] = *(const device half4*)(hp + 4u);
            x2[j] = *(const device half4*)(hp + 8u);
            x3[j] = *(const device half4*)(hp + 12u);
        }
        const uint wo = col >> 3, so = col >> 4;
        {
            uint2 w = *(const device uint2*)(wd0 + wo); float sc = v3_e4m3(sd0[so]);
            half4 v0(V3_E2M1_H[w.x&15u], V3_E2M1_H[(w.x>>4)&15u], V3_E2M1_H[(w.x>>8)&15u], V3_E2M1_H[(w.x>>12)&15u]);
            half4 v1(V3_E2M1_H[(w.x>>16)&15u], V3_E2M1_H[(w.x>>20)&15u], V3_E2M1_H[(w.x>>24)&15u], V3_E2M1_H[(w.x>>28)&15u]);
            half4 v2(V3_E2M1_H[w.y&15u], V3_E2M1_H[(w.y>>4)&15u], V3_E2M1_H[(w.y>>8)&15u], V3_E2M1_H[(w.y>>12)&15u]);
            half4 v3(V3_E2M1_H[(w.y>>16)&15u], V3_E2M1_H[(w.y>>20)&15u], V3_E2M1_H[(w.y>>24)&15u], V3_E2M1_H[(w.y>>28)&15u]);
            #pragma unroll
            for (uint j = 0u; j < Tokens; ++j) s0[j] = fma(float(dot(x0[j],v0)+dot(x1[j],v1)+dot(x2[j],v2)+dot(x3[j],v3)), sc, s0[j]);
        }
        {
            uint2 w = *(const device uint2*)(wd1 + wo); float sc = v3_e4m3(sd1[so]);
            half4 v0(V3_E2M1_H[w.x&15u], V3_E2M1_H[(w.x>>4)&15u], V3_E2M1_H[(w.x>>8)&15u], V3_E2M1_H[(w.x>>12)&15u]);
            half4 v1(V3_E2M1_H[(w.x>>16)&15u], V3_E2M1_H[(w.x>>20)&15u], V3_E2M1_H[(w.x>>24)&15u], V3_E2M1_H[(w.x>>28)&15u]);
            half4 v2(V3_E2M1_H[w.y&15u], V3_E2M1_H[(w.y>>4)&15u], V3_E2M1_H[(w.y>>8)&15u], V3_E2M1_H[(w.y>>12)&15u]);
            half4 v3(V3_E2M1_H[(w.y>>16)&15u], V3_E2M1_H[(w.y>>20)&15u], V3_E2M1_H[(w.y>>24)&15u], V3_E2M1_H[(w.y>>28)&15u]);
            #pragma unroll
            for (uint j = 0u; j < Tokens; ++j) s1[j] = fma(float(dot(x0[j],v0)+dot(x1[j],v1)+dot(x2[j],v2)+dot(x3[j],v3)), sc, s1[j]);
        }
    }
    #pragma unroll
    for (uint j = 0u; j < Tokens; ++j) {
        float v0 = simd_sum(s0[j]) * gsc_glob, v1 = simd_sum(s1[j]) * gsc_glob;
        if (lane == 0u) {
            device half* op = out_base + size_t(rts[j]) * 2304u + first;
            op[0u] = half(v0); op[1u] = half(v1);
        }
    }
}

// Compile-time unrolled MXFP8 Gate+Up+Softcapped-SwiGLU
template<uint Tokens>
inline void v3_mxfp8_gu_tmpl(
    const device half* x_base,
    const device int* wg0, const device uchar* sg0,
    const device int* wu0, const device uchar* su0,
    const device int* wg1, const device uchar* sg1,
    const device int* wu1, const device uchar* su1,
    device half* out_base,
    thread const uint* rts,
    uint first, uint lane
) {
    float g0[Tokens], u0[Tokens], g1[Tokens], u1[Tokens];
    #pragma unroll
    for (uint j = 0u; j < Tokens; ++j) { g0[j] = 0.0f; u0[j] = 0.0f; g1[j] = 0.0f; u1[j] = 0.0f; }

    for (uint col = lane * 8u; col < 2304u; col += 256u) {
        float4 x0[Tokens], x1[Tokens];
        #pragma unroll
        for (uint j = 0u; j < Tokens; ++j) {
            const device half* xp = x_base + size_t(rts[j] >> 3) * 2304u + col;
            x0[j] = float4(*(const device half4*)(xp));
            x1[j] = float4(*(const device half4*)(xp + 4u));
        }
        const uint wo = col >> 2, so = col >> 5;
        {
            uint2 w = *(const device uint2*)(wg0 + wo); float sc = v3_ue8m0(sg0[so]);
            float4 v0(v3_e4m3(w.x&255u), v3_e4m3((w.x>>8)&255u), v3_e4m3((w.x>>16)&255u), v3_e4m3((w.x>>24)&255u));
            float4 v1(v3_e4m3(w.y&255u), v3_e4m3((w.y>>8)&255u), v3_e4m3((w.y>>16)&255u), v3_e4m3((w.y>>24)&255u));
            #pragma unroll
            for (uint j = 0u; j < Tokens; ++j) g0[j] = fma(dot(x0[j], v0) + dot(x1[j], v1), sc, g0[j]);
        }
        {
            uint2 w = *(const device uint2*)(wu0 + wo); float sc = v3_ue8m0(su0[so]);
            float4 v0(v3_e4m3(w.x&255u), v3_e4m3((w.x>>8)&255u), v3_e4m3((w.x>>16)&255u), v3_e4m3((w.x>>24)&255u));
            float4 v1(v3_e4m3(w.y&255u), v3_e4m3((w.y>>8)&255u), v3_e4m3((w.y>>16)&255u), v3_e4m3((w.y>>24)&255u));
            #pragma unroll
            for (uint j = 0u; j < Tokens; ++j) u0[j] = fma(dot(x0[j], v0) + dot(x1[j], v1), sc, u0[j]);
        }
        {
            uint2 w = *(const device uint2*)(wg1 + wo); float sc = v3_ue8m0(sg1[so]);
            float4 v0(v3_e4m3(w.x&255u), v3_e4m3((w.x>>8)&255u), v3_e4m3((w.x>>16)&255u), v3_e4m3((w.x>>24)&255u));
            float4 v1(v3_e4m3(w.y&255u), v3_e4m3((w.y>>8)&255u), v3_e4m3((w.y>>16)&255u), v3_e4m3((w.y>>24)&255u));
            #pragma unroll
            for (uint j = 0u; j < Tokens; ++j) g1[j] = fma(dot(x0[j], v0) + dot(x1[j], v1), sc, g1[j]);
        }
        {
            uint2 w = *(const device uint2*)(wu1 + wo); float sc = v3_ue8m0(su1[so]);
            float4 v0(v3_e4m3(w.x&255u), v3_e4m3((w.x>>8)&255u), v3_e4m3((w.x>>16)&255u), v3_e4m3((w.x>>24)&255u));
            float4 v1(v3_e4m3(w.y&255u), v3_e4m3((w.y>>8)&255u), v3_e4m3((w.y>>16)&255u), v3_e4m3((w.y>>24)&255u));
            #pragma unroll
            for (uint j = 0u; j < Tokens; ++j) u1[j] = fma(dot(x0[j], v0) + dot(x1[j], v1), sc, u1[j]);
        }
    }
    #pragma unroll
    for (uint j = 0u; j < Tokens; ++j) {
        float gv0 = simd_sum(g0[j]), uv0 = simd_sum(u0[j]), gv1 = simd_sum(g1[j]), uv1 = simd_sum(u1[j]);
        if (lane == 0u) {
            device half* op = out_base + size_t(rts[j]) * 1152u + first;
            op[0u] = half((metal::precise::tanh(gv0 * 0.25f) * 4.0f) / (1.0f + metal::precise::exp(-gv0)) * (metal::precise::tanh(uv0 * 0.04f) * 25.0f));
            op[1u] = half((metal::precise::tanh(gv1 * 0.25f) * 4.0f) / (1.0f + metal::precise::exp(-gv1)) * (metal::precise::tanh(uv1 * 0.04f) * 25.0f));
        }
    }
}

// Compile-time unrolled MXFP8 Down (Outputs=2 for zero register spill!)
template<uint Tokens>
inline void v3_mxfp8_down_tmpl(
    const device half* h_base,
    const device int* wd0, const device uchar* sd0,
    const device int* wd1, const device uchar* sd1,
    device half* out_base,
    thread const uint* rts,
    uint first, uint lane
) {
    float s0[Tokens], s1[Tokens];
    #pragma unroll
    for (uint j = 0u; j < Tokens; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }

    for (uint col = lane * 8u; col < 1152u; col += 256u) {
        float4 x0[Tokens], x1[Tokens];
        #pragma unroll
        for (uint j = 0u; j < Tokens; ++j) {
            const device half* hp = h_base + size_t(rts[j]) * 1152u + col;
            x0[j] = float4(*(const device half4*)(hp));
            x1[j] = float4(*(const device half4*)(hp + 4u));
        }
        const uint wo = col >> 2, so = col >> 5;
        {
            uint2 w = *(const device uint2*)(wd0 + wo); float sc = v3_ue8m0(sd0[so]);
            float4 v0(v3_e4m3(w.x&255u), v3_e4m3((w.x>>8)&255u), v3_e4m3((w.x>>16)&255u), v3_e4m3((w.x>>24)&255u));
            float4 v1(v3_e4m3(w.y&255u), v3_e4m3((w.y>>8)&255u), v3_e4m3((w.y>>16)&255u), v3_e4m3((w.y>>24)&255u));
            #pragma unroll
            for (uint j = 0u; j < Tokens; ++j) s0[j] = fma(dot(x0[j], v0) + dot(x1[j], v1), sc, s0[j]);
        }
        {
            uint2 w = *(const device uint2*)(wd1 + wo); float sc = v3_ue8m0(sd1[so]);
            float4 v0(v3_e4m3(w.x&255u), v3_e4m3((w.x>>8)&255u), v3_e4m3((w.x>>16)&255u), v3_e4m3((w.x>>24)&255u));
            float4 v1(v3_e4m3(w.y&255u), v3_e4m3((w.y>>8)&255u), v3_e4m3((w.y>>16)&255u), v3_e4m3((w.y>>24)&255u));
            #pragma unroll
            for (uint j = 0u; j < Tokens; ++j) s1[j] = fma(dot(x0[j], v0) + dot(x1[j], v1), sc, s1[j]);
        }
    }
    #pragma unroll
    for (uint j = 0u; j < Tokens; ++j) {
        float v0 = simd_sum(s0[j]), v1 = simd_sum(s1[j]);
        if (lane == 0u) {
            device half* op = out_base + size_t(rts[j]) * 2304u + first;
            op[0u] = half(v0); op[1u] = half(v1);
        }
    }
}
#endif
"""

# ===========================================================================
# 1. Q8 Affine g=64 MMA (L=32 — 2.22x verified win!)
# ===========================================================================
Q8_LIN_L32_MMA_MSL = """
    const uint n0 = tgid.x * 32u;
    const uint N = uint(n_out), K = uint(k_in);
    if (n0 >= N) return;
    constexpr uint LDA = 40u;
    constexpr uint LDB = 40u;
    threadgroup half As[32u * LDA];
    threadgroup half Bs[32u * LDB];
    threadgroup float Cs[32u * 32u];
    simdgroup_float8x8 acc[4];
    for (uint j = 0u; j < 4u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint a_row = tid >> 2;
    const uint a_col = (tid & 3u) * 8u;
    const uint b_n   = tid >> 2;
    const uint b_k   = (tid & 3u) * 8u;
    const uint n_glb = min(n0 + b_n, N - 1u);
    const device half* x_row = &x[0, a_row];
    const device int*  w_row = &w_q[0, n_glb];
    const device half* s_row = &scales[0, n_glb];
    const device half* b_row = &biases[0, n_glb];

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        const half4 xa = *(const device half4*)(x_row + k0 + a_col);
        const half4 xb = *(const device half4*)(x_row + k0 + a_col + 4u);
        As[a_row * LDA + a_col + 0u] = xa.x; As[a_row * LDA + a_col + 1u] = xa.y;
        As[a_row * LDA + a_col + 2u] = xa.z; As[a_row * LDA + a_col + 3u] = xa.w;
        As[a_row * LDA + a_col + 4u] = xb.x; As[a_row * LDA + a_col + 5u] = xb.y;
        As[a_row * LDA + a_col + 6u] = xb.z; As[a_row * LDA + a_col + 7u] = xb.w;

        const uint gk = (k0 + b_k) >> 6;
        const float sc = float(s_row[gk]);
        const float bi = float(b_row[gk]);
        const uint2 wp = *(const device uint2*)(w_row + ((k0 + b_k) >> 2));
        Bs[(b_k + 0u) * LDB + b_n] = half(fma(float(wp.x & 255u), sc, bi));
        Bs[(b_k + 1u) * LDB + b_n] = half(fma(float((wp.x >> 8) & 255u), sc, bi));
        Bs[(b_k + 2u) * LDB + b_n] = half(fma(float((wp.x >> 16) & 255u), sc, bi));
        Bs[(b_k + 3u) * LDB + b_n] = half(fma(float((wp.x >> 24) & 255u), sc, bi));
        Bs[(b_k + 4u) * LDB + b_n] = half(fma(float(wp.y & 255u), sc, bi));
        Bs[(b_k + 5u) * LDB + b_n] = half(fma(float((wp.y >> 8) & 255u), sc, bi));
        Bs[(b_k + 6u) * LDB + b_n] = half(fma(float((wp.y >> 16) & 255u), sc, bi));
        Bs[(b_k + 7u) * LDB + b_n] = half(fma(float((wp.y >> 24) & 255u), sc, bi));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 af;
            simdgroup_load(af, As + (sg_id * 8u) * LDA + ks, LDA);
            for (uint nb = 0u; nb < 4u; ++nb) {
                simdgroup_half8x8 bf;
                simdgroup_load(bf, Bs + ks * LDB + nb * 8u, LDB);
                simdgroup_multiply_accumulate(acc[nb], af, bf, acc[nb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint nb = 0u; nb < 4u; ++nb) {
        simdgroup_store(acc[nb], Cs + (sg_id * 8u) * 32u + nb * 8u, 32u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c_tok = tid >> 2;
    const uint c_n0  = (tid & 3u) * 8u;
    for (uint j = 0u; j < 8u; ++j) {
        const uint gn = n0 + c_n0 + j;
        if (gn < N) out[gn, c_tok] = half(Cs[c_tok * 32u + c_n0 + j]);
    }
"""

# ===========================================================================
# 2. Zero-Stack-Spill Template-Unrolled NVFP4 & MXFP8 MoE (L=1, L=3, L=32)
# ===========================================================================
NVFP4_GU_L1_V3_MSL = """
    const uint route = tgid.y, lane = lane_id, first = (tgid.x * 4u + sg_id) * 2u;
    if (first >= 1152u) return;
    const uint expert = uint(experts[route]);
    uint rts[1] = {route};
    const uint g0 = 2u * first;
    v3_nvfp4_gu_tmpl<1>(&x[0,0], &w_gu[0,g0,expert], &s_gu[0,g0,expert], &w_gu[0,g0+1u,expert], &s_gu[0,g0+1u,expert],
        &w_gu[0,g0+2u,expert], &s_gu[0,g0+2u,expert], &w_gu[0,g0+3u,expert], &s_gu[0,g0+3u,expert],
        gs_g[expert], gs_u[expert], &out[0,0], rts, first, lane);
"""

NVFP4_DOWN_L1_V3_MSL = """
    const uint route = tgid.y, lane = lane_id, first = (tgid.x * 4u + sg_id) * 2u;
    if (first >= 2304u) return;
    const uint expert = uint(experts[route]);
    uint rts[1] = {route};
    v3_nvfp4_down_tmpl<1>(&h[0,0], &w_d[0,first,expert], &s_d[0,first,expert],
        &w_d[0,first+1u,expert], &s_d[0,first+1u,expert], gs_d[expert], &out[0,0], rts, first, lane);
"""

NVFP4_GU_L3_SHARED_MSL = """
    const uint route = tgid.y, lane = lane_id, first = (tgid.x * 4u + sg_id) * 2u;
    if (first >= 1152u) return;
    const uint expert = uint(experts[route]);
    uint mask = simd_or((lane < 24u && uint(experts[lane]) == expert) ? (1u << lane) : 0u);
    if (ctz(mask) != route) return;
    uint rts[3]; uint cnt = 0u;
    while (mask && cnt < 3u) { rts[cnt++] = ctz(mask); mask &= mask - 1u; }
    const uint g0 = 2u * first;
    const device int* wg0 = &w_gu[0,g0,expert]; const device uchar* sg0 = &s_gu[0,g0,expert];
    const device int* wu0 = &w_gu[0,g0+1u,expert]; const device uchar* su0 = &s_gu[0,g0+1u,expert];
    const device int* wg1 = &w_gu[0,g0+2u,expert]; const device uchar* sg1 = &s_gu[0,g0+2u,expert];
    const device int* wu1 = &w_gu[0,g0+3u,expert]; const device uchar* su1 = &s_gu[0,g0+3u,expert];
    switch (cnt) {
    case 1u: v3_nvfp4_gu_tmpl<1>(&x[0,0], wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, gs_g[expert], gs_u[expert], &out[0,0], rts, first, lane); break;
    case 2u: v3_nvfp4_gu_tmpl<2>(&x[0,0], wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, gs_g[expert], gs_u[expert], &out[0,0], rts, first, lane); break;
    case 3u: v3_nvfp4_gu_tmpl<3>(&x[0,0], wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, gs_g[expert], gs_u[expert], &out[0,0], rts, first, lane); break;
    }
"""

NVFP4_DOWN_L3_SHARED_MSL = """
    const uint route = tgid.y, lane = lane_id, first = (tgid.x * 4u + sg_id) * 2u;
    if (first >= 2304u) return;
    const uint expert = uint(experts[route]);
    uint mask = simd_or((lane < 24u && uint(experts[lane]) == expert) ? (1u << lane) : 0u);
    if (ctz(mask) != route) return;
    uint rts[3]; uint cnt = 0u;
    while (mask && cnt < 3u) { rts[cnt++] = ctz(mask); mask &= mask - 1u; }
    const device int* wd0 = &w_d[0,first,expert]; const device uchar* sd0 = &s_d[0,first,expert];
    const device int* wd1 = &w_d[0,first+1u,expert]; const device uchar* sd1 = &s_d[0,first+1u,expert];
    switch (cnt) {
    case 1u: v3_nvfp4_down_tmpl<1>(&h[0,0], wd0, sd0, wd1, sd1, gs_d[expert], &out[0,0], rts, first, lane); break;
    case 2u: v3_nvfp4_down_tmpl<2>(&h[0,0], wd0, sd0, wd1, sd1, gs_d[expert], &out[0,0], rts, first, lane); break;
    case 3u: v3_nvfp4_down_tmpl<3>(&h[0,0], wd0, sd0, wd1, sd1, gs_d[expert], &out[0,0], rts, first, lane); break;
    }
"""

NVFP4_GU_L32_GRP_MSL = """
    const uint expert = tgid.y, lane = lane_id, first = (tgid.x * 4u + sg_id) * 2u;
    if (first >= 1152u) return;
    uint rlist[32]; uint total = 0u;
    for (uint base = 0u; base < 256u; base += 32u) {
        uint m = simd_or((uint(experts[base + lane]) == expert) ? (1u << lane) : 0u);
        while (m && total < 32u) { rlist[total++] = base + ctz(m); m &= m - 1u; }
    }
    if (total == 0u) return;
    const uint g0 = 2u * first;
    const device int* wg0 = &w_gu[0,g0,expert]; const device uchar* sg0 = &s_gu[0,g0,expert];
    const device int* wu0 = &w_gu[0,g0+1u,expert]; const device uchar* su0 = &s_gu[0,g0+1u,expert];
    const device int* wg1 = &w_gu[0,g0+2u,expert]; const device uchar* sg1 = &s_gu[0,g0+2u,expert];
    const device int* wu1 = &w_gu[0,g0+3u,expert]; const device uchar* su1 = &s_gu[0,g0+3u,expert];
    const float gsg = gs_g[expert], gsu = gs_u[expert];
    uint off = 0u;
    while (off + 4u <= total) {
        uint r4[4] = {rlist[off], rlist[off+1u], rlist[off+2u], rlist[off+3u]};
        v3_nvfp4_gu_tmpl<4>(&x[0,0], wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, gsg, gsu, &out[0,0], r4, first, lane);
        off += 4u;
    }
    const uint rem = total - off;
    if (rem > 0u) {
        uint r3[3] = {rlist[off], rlist[min(off+1u, total-1u)], rlist[min(off+2u, total-1u)]};
        switch (rem) {
        case 1u: v3_nvfp4_gu_tmpl<1>(&x[0,0], wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, gsg, gsu, &out[0,0], r3, first, lane); break;
        case 2u: v3_nvfp4_gu_tmpl<2>(&x[0,0], wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, gsg, gsu, &out[0,0], r3, first, lane); break;
        case 3u: v3_nvfp4_gu_tmpl<3>(&x[0,0], wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, gsg, gsu, &out[0,0], r3, first, lane); break;
        }
    }
"""

NVFP4_DOWN_L32_GRP_MSL = """
    const uint expert = tgid.y, lane = lane_id, first = (tgid.x * 4u + sg_id) * 2u;
    if (first >= 2304u) return;
    uint rlist[32]; uint total = 0u;
    for (uint base = 0u; base < 256u; base += 32u) {
        uint m = simd_or((uint(experts[base + lane]) == expert) ? (1u << lane) : 0u);
        while (m && total < 32u) { rlist[total++] = base + ctz(m); m &= m - 1u; }
    }
    if (total == 0u) return;
    const device int* wd0 = &w_d[0,first,expert]; const device uchar* sd0 = &s_d[0,first,expert];
    const device int* wd1 = &w_d[0,first+1u,expert]; const device uchar* sd1 = &s_d[0,first+1u,expert];
    const float gsd = gs_d[expert];
    uint off = 0u;
    while (off + 4u <= total) {
        uint r4[4] = {rlist[off], rlist[off+1u], rlist[off+2u], rlist[off+3u]};
        v3_nvfp4_down_tmpl<4>(&h[0,0], wd0, sd0, wd1, sd1, gsd, &out[0,0], r4, first, lane);
        off += 4u;
    }
    const uint rem = total - off;
    if (rem > 0u) {
        uint r3[3] = {rlist[off], rlist[min(off+1u, total-1u)], rlist[min(off+2u, total-1u)]};
        switch (rem) {
        case 1u: v3_nvfp4_down_tmpl<1>(&h[0,0], wd0, sd0, wd1, sd1, gsd, &out[0,0], r3, first, lane); break;
        case 2u: v3_nvfp4_down_tmpl<2>(&h[0,0], wd0, sd0, wd1, sd1, gsd, &out[0,0], r3, first, lane); break;
        case 3u: v3_nvfp4_down_tmpl<3>(&h[0,0], wd0, sd0, wd1, sd1, gsd, &out[0,0], r3, first, lane); break;
        }
    }
"""

MXFP8_GU_L1_V3_MSL = """
    const uint route = tgid.y, lane = lane_id, first = (tgid.x * 4u + sg_id) * 2u;
    if (first >= 1152u) return;
    const uint expert = uint(experts[route]);
    uint rts[1] = {route};
    const uint g0 = 2u * first;
    v3_mxfp8_gu_tmpl<1>(&x[0,0], &w_gu[0,g0,expert], &s_gu[0,g0,expert], &w_gu[0,g0+1u,expert], &s_gu[0,g0+1u,expert],
        &w_gu[0,g0+2u,expert], &s_gu[0,g0+2u,expert], &w_gu[0,g0+3u,expert], &s_gu[0,g0+3u,expert], &out[0,0], rts, first, lane);
"""

MXFP8_DOWN_L1_V3_MSL = """
    const uint route = tgid.y, lane = lane_id, first = (tgid.x * 4u + sg_id) * 2u;
    if (first >= 2304u) return;
    const uint expert = uint(experts[route]);
    uint rts[1] = {route};
    v3_mxfp8_down_tmpl<1>(&h[0,0], &w_d[0,first,expert], &s_d[0,first,expert],
        &w_d[0,first+1u,expert], &s_d[0,first+1u,expert], &out[0,0], rts, first, lane);
"""

MXFP8_GU_L3_SHARED_MSL = """
    const uint route = tgid.y, lane = lane_id, first = (tgid.x * 4u + sg_id) * 2u;
    if (first >= 1152u) return;
    const uint expert = uint(experts[route]);
    uint mask = simd_or((lane < 24u && uint(experts[lane]) == expert) ? (1u << lane) : 0u);
    if (ctz(mask) != route) return;
    uint rts[3]; uint cnt = 0u;
    while (mask && cnt < 3u) { rts[cnt++] = ctz(mask); mask &= mask - 1u; }
    const uint g0 = 2u * first;
    const device int* wg0 = &w_gu[0,g0,expert]; const device uchar* sg0 = &s_gu[0,g0,expert];
    const device int* wu0 = &w_gu[0,g0+1u,expert]; const device uchar* su0 = &s_gu[0,g0+1u,expert];
    const device int* wg1 = &w_gu[0,g0+2u,expert]; const device uchar* sg1 = &s_gu[0,g0+2u,expert];
    const device int* wu1 = &w_gu[0,g0+3u,expert]; const device uchar* su1 = &s_gu[0,g0+3u,expert];
    switch (cnt) {
    case 1u: v3_mxfp8_gu_tmpl<1>(&x[0,0], wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, &out[0,0], rts, first, lane); break;
    case 2u: v3_mxfp8_gu_tmpl<2>(&x[0,0], wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, &out[0,0], rts, first, lane); break;
    case 3u: v3_mxfp8_gu_tmpl<3>(&x[0,0], wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, &out[0,0], rts, first, lane); break;
    }
"""

MXFP8_DOWN_L3_SHARED_MSL = """
    const uint route = tgid.y, lane = lane_id, first = (tgid.x * 4u + sg_id) * 2u;
    if (first >= 2304u) return;
    const uint expert = uint(experts[route]);
    uint mask = simd_or((lane < 24u && uint(experts[lane]) == expert) ? (1u << lane) : 0u);
    if (ctz(mask) != route) return;
    uint rts[3]; uint cnt = 0u;
    while (mask && cnt < 3u) { rts[cnt++] = ctz(mask); mask &= mask - 1u; }
    const device int* wd0 = &w_d[0,first,expert]; const device uchar* sd0 = &s_d[0,first,expert];
    const device int* wd1 = &w_d[0,first+1u,expert]; const device uchar* sd1 = &s_d[0,first+1u,expert];
    switch (cnt) {
    case 1u: v3_mxfp8_down_tmpl<1>(&h[0,0], wd0, sd0, wd1, sd1, &out[0,0], rts, first, lane); break;
    case 2u: v3_mxfp8_down_tmpl<2>(&h[0,0], wd0, sd0, wd1, sd1, &out[0,0], rts, first, lane); break;
    case 3u: v3_mxfp8_down_tmpl<3>(&h[0,0], wd0, sd0, wd1, sd1, &out[0,0], rts, first, lane); break;
    }
"""

MXFP8_GU_L32_GRP_MSL = """
    const uint expert = tgid.y, lane = lane_id, first = (tgid.x * 4u + sg_id) * 2u;
    if (first >= 1152u) return;
    uint rlist[32]; uint total = 0u;
    for (uint base = 0u; base < 256u; base += 32u) {
        uint m = simd_or((uint(experts[base + lane]) == expert) ? (1u << lane) : 0u);
        while (m && total < 32u) { rlist[total++] = base + ctz(m); m &= m - 1u; }
    }
    if (total == 0u) return;
    const uint g0 = 2u * first;
    const device int* wg0 = &w_gu[0,g0,expert]; const device uchar* sg0 = &s_gu[0,g0,expert];
    const device int* wu0 = &w_gu[0,g0+1u,expert]; const device uchar* su0 = &s_gu[0,g0+1u,expert];
    const device int* wg1 = &w_gu[0,g0+2u,expert]; const device uchar* sg1 = &s_gu[0,g0+2u,expert];
    const device int* wu1 = &w_gu[0,g0+3u,expert]; const device uchar* su1 = &s_gu[0,g0+3u,expert];
    uint off = 0u;
    while (off + 4u <= total) {
        uint r4[4] = {rlist[off], rlist[off+1u], rlist[off+2u], rlist[off+3u]};
        v3_mxfp8_gu_tmpl<4>(&x[0,0], wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, &out[0,0], r4, first, lane);
        off += 4u;
    }
    const uint rem = total - off;
    if (rem > 0u) {
        uint r3[3] = {rlist[off], rlist[min(off+1u, total-1u)], rlist[min(off+2u, total-1u)]};
        switch (rem) {
        case 1u: v3_mxfp8_gu_tmpl<1>(&x[0,0], wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, &out[0,0], r3, first, lane); break;
        case 2u: v3_mxfp8_gu_tmpl<2>(&x[0,0], wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, &out[0,0], r3, first, lane); break;
        case 3u: v3_mxfp8_gu_tmpl<3>(&x[0,0], wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, &out[0,0], r3, first, lane); break;
        }
    }
"""

MXFP8_DOWN_L32_GRP_MSL = """
    const uint expert = tgid.y, lane = lane_id, first = (tgid.x * 4u + sg_id) * 2u;
    if (first >= 2304u) return;
    uint rlist[32]; uint total = 0u;
    for (uint base = 0u; base < 256u; base += 32u) {
        uint m = simd_or((uint(experts[base + lane]) == expert) ? (1u << lane) : 0u);
        while (m && total < 32u) { rlist[total++] = base + ctz(m); m &= m - 1u; }
    }
    if (total == 0u) return;
    const device int* wd0 = &w_d[0,first,expert]; const device uchar* sd0 = &s_d[0,first,expert];
    const device int* wd1 = &w_d[0,first+1u,expert]; const device uchar* sd1 = &s_d[0,first+1u,expert];
    uint off = 0u;
    while (off + 4u <= total) {
        uint r4[4] = {rlist[off], rlist[off+1u], rlist[off+2u], rlist[off+3u]};
        v3_mxfp8_down_tmpl<4>(&h[0,0], wd0, sd0, wd1, sd1, &out[0,0], r4, first, lane);
        off += 4u;
    }
    const uint rem = total - off;
    if (rem > 0u) {
        uint r3[3] = {rlist[off], rlist[min(off+1u, total-1u)], rlist[min(off+2u, total-1u)]};
        switch (rem) {
        case 1u: v3_mxfp8_down_tmpl<1>(&h[0,0], wd0, sd0, wd1, sd1, &out[0,0], r3, first, lane); break;
        case 2u: v3_mxfp8_down_tmpl<2>(&h[0,0], wd0, sd0, wd1, sd1, &out[0,0], r3, first, lane); break;
        case 3u: v3_mxfp8_down_tmpl<3>(&h[0,0], wd0, sd0, wd1, sd1, &out[0,0], r3, first, lane); break;
        }
    }
"""

# ===========================================================================
# 3. Split-K Relative Attention V3: SWA Split-4 (96 TGs) + Global Split-8 (192 TGs) + L=32 Single
# ===========================================================================
REL_ATTN_V3_SINGLE_MSL = """
    constexpr float LOG2E = 1.4426950408889634f;
    const uint h = tgid.x, tok = tgid.y, lane = lane_id, sg = sg_id;
    if (h >= 24u) return;
    const uint kv_h = h / 3u, d0 = lane * 4u;
    const int diag = int(pos[0]) + int(tok);
    const float tau = (window == 0) ? (1.0f + 0.1f * metal::precise::log(max((float(diag) + 1.0f) / 8192.0f, 1.0f))) : 1.0f;
    const uint q_base = h * 128u + d0;
    const device half* qrg_tok = &qrg[0, tok];
    const device float* qsc = &q_scale[0, h];
    float4 qv = float4(*(const device half4*)(qrg_tok + q_base)) * float4(qsc[d0], qsc[d0+1u], qsc[d0+2u], qsc[d0+3u]);
    float qf = min(22.627416997969522f / (sqrt(simd_sum(dot(qv, qv))) + 1e-6f), 1.0f) * tau;
    qv = float4(half4(qv * qf)) * (0.08838834764831845f * LOG2E);

    threadgroup float r_sh[16];
    threadgroup float bias[1024];
    if (sg == 0u) {
        const uint r_base = 3072u + h * 16u;
        float rv = (lane < 16u) ? (float(qrg_tok[r_base + lane]) * rel_scale[lane, h]) : 0.0f;
        float rf = min(8.0f / (sqrt(simd_sum(rv * rv)) + 1e-6f), 1.0f) * tau;
        if (lane < 16u) r_sh[lane] = float(half(rv * rf)) * LOG2E;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint max_d = min(1024u, uint(diag + 1));
    for (uint d = tid; d < max_d; d += 128u) {
        float s = 0.0f;
        for (uint r = 0u; r < 16u; ++r) s = fma(r_sh[r], float(rel_proj[d, r]), s);
        bias[d] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int first_key = (window > 0) ? max(0, diag - window + 1) : 0;
    float row_max = -1e30f, row_sum = 0.0f;
    float4 acc(0.0f);
    for (int key = first_key + int(sg); key <= diag; key += 4) {
        const int dist = diag - key;
        const uint slot = (window > 0) ? uint(key % cap) : uint(key);
        float4 kv = float4(*(const device half4*)(&k_cache[0, slot, kv_h] + d0));
        float score = simd_sum(dot(qv, kv));
        if (dist < 1024) score += bias[dist];
        float nm = max(row_max, score);
        float al = (row_max <= -1e29f) ? 0.0f : fast::exp2(row_max - nm);
        float p  = fast::exp2(score - nm);
        row_sum = row_sum * al + p;
        row_max = nm;
        acc = fma(float4(p), float4(*(const device half4*)(&v_cache[0, slot, kv_h] + d0)), acc * al);
    }
    threadgroup float tm[4], tl[4], tacc[4 * 128];
    if (lane == 0u) { tm[sg] = row_max; tl[sg] = row_sum; }
    tacc[sg * 128u + d0 + 0u] = acc.x; tacc[sg * 128u + d0 + 1u] = acc.y;
    tacc[sg * 128u + d0 + 2u] = acc.z; tacc[sg * 128u + d0 + 3u] = acc.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sink = float(sinks[h, tok]) * LOG2E;
    float big = max(sink, max(max(tm[0], tm[1]), max(tm[2], tm[3])));
    float total = fast::exp2(sink - big), o = 0.0f;
    for (uint g = 0u; g < 4u; ++g) {
        float w = (tm[g] <= -1e29f) ? 0.0f : fast::exp2(tm[g] - big);
        total += tl[g] * w;
        o = fma(tacc[g * 128u + tid], w, o);
    }
    const float gv = float(qrg_tok[3456u + h * 128u + tid]);
    out[h * 128u + tid, tok] = half((o / total) / (1.0f + metal::precise::exp(-gv)));
"""

# Unified Split-K Attention (supports BOTH SWA Split-4 [window=1024, cap=1024] & Global Split-8 [window=0]!)
def _make_split_attn_msl(n_splits: int) -> str:
    return f"""
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int SPLITS = {n_splits};
    const uint h = tgid.x, tok = tgid.y, split = tgid.z, lane = lane_id, sg = sg_id;
    if (h >= 24u) return;
    const int diag = int(pos[0]) + int(tok);
    const int first_key = (window > 0) ? max(0, diag - window + 1) : 0;
    const int n_keys = diag - first_key + 1;
    const int per = (n_keys + SPLITS - 1) / SPLITS;
    const int k0 = first_key + int(split) * per;
    const int k1 = min(diag + 1, k0 + per);
    if (k0 >= k1) {{
        partial[tid, split, h, tok] = 0.0f;
        if (tid == 0u) {{ stats[0u, split, h, tok] = -1e30f; stats[1u, split, h, tok] = 0.0f; }}
        return;
    }}
    const uint kv_h = h / 3u, d0 = lane * 4u;
    const float tau = (window == 0) ? (1.0f + 0.1f * metal::precise::log(max((float(diag) + 1.0f) / 8192.0f, 1.0f))) : 1.0f;
    const uint q_base = h * 128u + d0;
    const device half* qrg_tok = &qrg[0, tok];
    const device float* qsc = &q_scale[0, h];
    float4 qv = float4(*(const device half4*)(qrg_tok + q_base)) * float4(qsc[d0], qsc[d0+1u], qsc[d0+2u], qsc[d0+3u]);
    float qf = min(22.627416997969522f / (sqrt(simd_sum(dot(qv, qv))) + 1e-6f), 1.0f) * tau;
    qv = float4(half4(qv * qf)) * (0.08838834764831845f * LOG2E);

    const bool need_bias = (diag - (k1 - 1)) < 1024;
    threadgroup float r_sh[16];
    threadgroup float bias[1024];
    if (need_bias) {{
        if (sg == 0u) {{
            const uint r_base = 3072u + h * 16u;
            float rv = (lane < 16u) ? (float(qrg_tok[r_base + lane]) * rel_scale[lane, h]) : 0.0f;
            float rf = min(8.0f / (sqrt(simd_sum(rv * rv)) + 1e-6f), 1.0f) * tau;
            if (lane < 16u) r_sh[lane] = float(half(rv * rf)) * LOG2E;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint d_lo = uint(max(0, diag - (k1 - 1)));
        const uint d_hi = min(1024u, uint(diag - k0 + 1));
        for (uint d = d_lo + tid; d < d_hi; d += 128u) {{
            float s = 0.0f;
            for (uint r = 0u; r < 16u; ++r) s = fma(r_sh[r], float(rel_proj[d, r]), s);
            bias[d] = s;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    float row_max = -1e30f, row_sum = 0.0f;
    float4 acc(0.0f);
    for (int key = k0 + int(sg); key < k1; key += 4) {{
        const int dist = diag - key;
        const uint slot = (window > 0) ? uint(key % cap) : uint(key);
        float4 kv = float4(*(const device half4*)(&k_cache[0, slot, kv_h] + d0));
        float score = simd_sum(dot(qv, kv));
        if (dist < 1024) score += bias[dist];
        float nm = max(row_max, score);
        float al = (row_max <= -1e29f) ? 0.0f : fast::exp2(row_max - nm);
        float p  = fast::exp2(score - nm);
        row_sum = row_sum * al + p;
        row_max = nm;
        acc = fma(float4(p), float4(*(const device half4*)(&v_cache[0, slot, kv_h] + d0)), acc * al);
    }}
    threadgroup float tm[4], tl[4], tacc[4 * 128];
    if (lane == 0u) {{ tm[sg] = row_max; tl[sg] = row_sum; }}
    tacc[sg * 128u + d0 + 0u] = acc.x; tacc[sg * 128u + d0 + 1u] = acc.y;
    tacc[sg * 128u + d0 + 2u] = acc.z; tacc[sg * 128u + d0 + 3u] = acc.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float big = max(max(tm[0], tm[1]), max(tm[2], tm[3]));
    float total = 0.0f, o = 0.0f;
    if (big > -1e29f) {{
        for (uint g = 0u; g < 4u; ++g) {{
            float w = (tm[g] <= -1e29f) ? 0.0f : fast::exp2(tm[g] - big);
            total += tl[g] * w;
            o = fma(tacc[g * 128u + tid], w, o);
        }}
    }}
    partial[tid, split, h, tok] = o;
    if (tid == 0u) {{ stats[0u, split, h, tok] = big; stats[1u, split, h, tok] = total; }}
"""

def _make_reduce_attn_msl(n_splits: int) -> str:
    return f"""
    constexpr float LOG2E = 1.4426950408889634f;
    const uint h = tgid.x, tok = tgid.y;
    if (h >= 24u) return;
    const float sink = float(sinks[h, tok]) * LOG2E;
    float big = sink;
    for (uint s = 0u; s < {n_splits}u; ++s) big = max(big, stats[0u, s, h, tok]);
    float total = fast::exp2(sink - big), o = 0.0f;
    for (uint s = 0u; s < {n_splits}u; ++s) {{
        float sm = stats[0u, s, h, tok];
        if (sm > -1e29f) {{
            float w = fast::exp2(sm - big);
            total += stats[1u, s, h, tok] * w;
            o = fma(partial[tid, s, h, tok], w, o);
        }}
    }}
    const float gv = float(qrg[3456u + h * 128u + tid, tok]);
    out[h * 128u + tid, tok] = half((o / total) / (1.0f + metal::precise::exp(-gv)));
"""

REL_ATTN_V3_SPLIT4_MSL = _make_split_attn_msl(4)
REL_ATTN_V3_REDUCE4_MSL = _make_reduce_attn_msl(4)
REL_ATTN_V3_SPLIT8_MSL = _make_split_attn_msl(8)
REL_ATTN_V3_REDUCE8_MSL = _make_reduce_attn_msl(8)

# ===========================================================================
# 4. Multi-Output Fused Epilogues & KV Conv+Prep
# ===========================================================================
KV_SCONV_PREP_PAIR_MSL = """
    const bool is_v = tgid.x >= 8u;
    const uint kvh = is_v ? (tgid.x - 8u) : tgid.x;
    const uint d0 = lane_id * 4u, c0 = kvh * 128u + d0, L = uint(seq_len);
    float s0[4], s1[4], s2[4], t0[4], t1[4], t2[4], t3[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint c = c0 + j;
        s0[j] = float(is_v ? v_st[c, 0u] : k_st[c, 0u]);
        s1[j] = float(is_v ? v_st[c, 1u] : k_st[c, 1u]);
        s2[j] = float(is_v ? v_st[c, 2u] : k_st[c, 2u]);
        t0[j] = is_v ? v_taps[c, 0u] : k_taps[c, 0u];
        t1[j] = is_v ? v_taps[c, 1u] : k_taps[c, 1u];
        t2[j] = is_v ? v_taps[c, 2u] : k_taps[c, 2u];
        t3[j] = is_v ? v_taps[c, 3u] : k_taps[c, 3u];
    }
    for (uint i = 0u; i < L; ++i) {
        float y[4], ss = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const float xi = float(is_v ? v_raw[c0 + j, i] : k_raw[c0 + j, i]);
            const float acc = fma(s0[j], t0[j], fma(s1[j], t1[j], fma(s2[j], t2[j], xi * t3[j])));
            const float yf = float(half((float(half(acc)) + xi) * 0.4472135954999579f));
            y[j] = yf; ss = fma(yf, yf, ss);
            s0[j] = s1[j]; s1[j] = s2[j]; s2[j] = xi;
        }
        float tot = simd_sum(ss);
        float sc = is_v ? rsqrt(tot * (1.0f / 128.0f) + 1e-6f) : min(22.627416997969522f / (sqrt(tot) + 1e-6f), 1.0f);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            if (is_v) v_new[d0 + j, i, kvh] = half(y[j] * sc);
            else      k_new[d0 + j, i, kvh] = half(y[j] * sc);
        }
    }
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint c = c0 + j;
        if (is_v) { v_st_out[c, 0u] = half(s0[j]); v_st_out[c, 1u] = half(s1[j]); v_st_out[c, 2u] = half(s2[j]); }
        else      { k_st_out[c, 0u] = half(s0[j]); k_st_out[c, 1u] = half(s1[j]); k_st_out[c, 2u] = half(s2[j]); }
    }
"""

ATTN_EPILOGUE_MSL = """
    const uint c = tgid.x * 128u + tid;
    if (c >= 2304u) return;
    float s0 = float(state[c, 0u]), s1 = float(state[c, 1u]), s2 = float(state[c, 2u]);
    const float t0 = taps[c, 0u], t1 = taps[c, 1u], t2 = taps[c, 2u], t3 = taps[c, 3u];
    const uint L = uint(seq_len);
    for (uint i = 0u; i < L; ++i) {
        const float xi = float(x[c, i]);
        const float acc = fma(s0, t0, fma(s1, t1, fma(s2, t2, xi * t3)));
        const float yf = float(half((float(half(acc)) + xi) * 0.4472135954999579f));
        res_out[c, i] = (is_bnd != 0) ? yf : (float(h_in[c, i]) + yf);
        s0 = s1; s1 = s2; s2 = xi;
    }
    st_out[c, 0u] = half(s0); st_out[c, 1u] = half(s1); st_out[c, 2u] = half(s2);
"""

MOE_EPILOGUE_MSL = """
    const uint c = tgid.x * 128u + tid;
    if (c >= 2304u) return;
    float s0 = float(state[c, 0u]), s1 = float(state[c, 1u]), s2 = float(state[c, 2u]);
    const float t0 = taps[c, 0u], t1 = taps[c, 1u], t2 = taps[c, 2u], t3 = taps[c, 3u];
    const uint L = uint(seq_len);
    for (uint i = 0u; i < L; ++i) {
        const uint base = i * 8u;
        float m = 0.0f;
        for (uint k = 0u; k < 8u; ++k) m = fma(float(down[c, base + k]), weights[k, i], m);
        const float xi = float(half(m));
        const float acc = fma(s0, t0, fma(s1, t1, fma(s2, t2, xi * t3)));
        const float yf = float(half((float(half(acc)) + xi) * 0.4472135954999579f));
        hid_out[c, i] = half(res_in[c, i] + yf);
        s0 = s1; s1 = s2; s2 = xi;
    }
    st_out[c, 0u] = half(s0); st_out[c, 1u] = half(s1); st_out[c, 2u] = half(s2);
"""

# ===========================================================================
# 5. Register-Clean Turbo DSpark V3 (M=4x2 Q4, Head M=2, Fused Markov Argmax)
# ===========================================================================
Q4_LIN_M4X2_F16_MSL = """
    // tgid.y in {0,1} handles 4 tokens each (half registers, 2x TGs -> 0 stack spill, 4x DRAM cut!)
    const uint lane = lane_id;
    const uint row = tgid.x * 4u + sg_id;
    const uint t0 = tgid.y * 4u;
    const uint N = uint(n_out), K = uint(k_in);
    if (row >= N) return;
    const device int*  wp = &w_q[0, row];
    const device half* sp = &scales[0, row];
    const device half* bp = &biases[0, row];
    const device half* x0p = &x[0, t0 + 0u];
    const device half* x1p = &x[0, t0 + 1u];
    const device half* x2p = &x[0, t0 + 2u];
    const device half* x3p = &x[0, t0 + 3u];
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint col = lane * 8u; col < K; col += 256u) {
        const uint w = as_type<uint>(wp[col >> 3]), g = col >> 6;
        const float sc = float(sp[g]), bi = float(bp[g]);
        const float4 w0(float(w&15u), float((w>>4)&15u), float((w>>8)&15u), float((w>>12)&15u));
        const float4 w1(float((w>>16)&15u), float((w>>20)&15u), float((w>>24)&15u), float((w>>28)&15u));
        float4 xa = float4(*(const device half4*)(x0p+col)), xb = float4(*(const device half4*)(x0p+col+4u));
        a0 = fma(dot(xa, w0) + dot(xb, w1), sc, fma((xa.x+xa.y+xa.z+xa.w)+(xb.x+xb.y+xb.z+xb.w), bi, a0));
        xa = float4(*(const device half4*)(x1p+col)); xb = float4(*(const device half4*)(x1p+col+4u));
        a1 = fma(dot(xa, w0) + dot(xb, w1), sc, fma((xa.x+xa.y+xa.z+xa.w)+(xb.x+xb.y+xb.z+xb.w), bi, a1));
        xa = float4(*(const device half4*)(x2p+col)); xb = float4(*(const device half4*)(x2p+col+4u));
        a2 = fma(dot(xa, w0) + dot(xb, w1), sc, fma((xa.x+xa.y+xa.z+xa.w)+(xb.x+xb.y+xb.z+xb.w), bi, a2));
        xa = float4(*(const device half4*)(x3p+col)); xb = float4(*(const device half4*)(x3p+col+4u));
        a3 = fma(dot(xa, w0) + dot(xb, w1), sc, fma((xa.x+xa.y+xa.z+xa.w)+(xb.x+xb.y+xb.z+xb.w), bi, a3));
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        out[row, t0+0u] = half(a0); out[row, t0+1u] = half(a1);
        out[row, t0+2u] = half(a2); out[row, t0+3u] = half(a3);
    }
"""

Q4_GU_SILU_M4X2_MSL = """
    const uint lane = lane_id;
    const uint row = tgid.x * 4u + sg_id;
    const uint t0 = tgid.y * 4u;
    const uint N = uint(n_out), K = uint(k_in);
    if (row >= N) return;
    const device int*  wgp = &wg_q[0, row]; const device half* sgp = &sg[0, row]; const device half* bgp = &bg[0, row];
    const device int*  wup = &wu_q[0, row]; const device half* sup = &su[0, row]; const device half* bup = &bu[0, row];
    const device half* x0p = &x[0, t0 + 0u];
    const device half* x1p = &x[0, t0 + 1u];
    const device half* x2p = &x[0, t0 + 2u];
    const device half* x3p = &x[0, t0 + 3u];
    float g0=0, g1=0, g2=0, g3=0, u0=0, u1=0, u2=0, u3=0;
    for (uint col = lane * 8u; col < K; col += 256u) {
        const uint wo = col >> 3, g = col >> 6;
        const uint gw = as_type<uint>(wgp[wo]), uw = as_type<uint>(wup[wo]);
        const float gsc = float(sgp[g]), gbi = float(bgp[g]), usc = float(sup[g]), ubi = float(bup[g]);
        const float4 gw0(float(gw&15u), float((gw>>4)&15u), float((gw>>8)&15u), float((gw>>12)&15u));
        const float4 gw1(float((gw>>16)&15u), float((gw>>20)&15u), float((gw>>24)&15u), float((gw>>28)&15u));
        const float4 uw0(float(uw&15u), float((uw>>4)&15u), float((uw>>8)&15u), float((uw>>12)&15u));
        const float4 uw1(float((uw>>16)&15u), float((uw>>20)&15u), float((uw>>24)&15u), float((uw>>28)&15u));
        float4 xa = float4(*(const device half4*)(x0p+col)), xb = float4(*(const device half4*)(x0p+col+4u));
        float xs = (xa.x+xa.y+xa.z+xa.w)+(xb.x+xb.y+xb.z+xb.w);
        g0 = fma(dot(xa,gw0)+dot(xb,gw1), gsc, fma(xs, gbi, g0)); u0 = fma(dot(xa,uw0)+dot(xb,uw1), usc, fma(xs, ubi, u0));
        xa = float4(*(const device half4*)(x1p+col)); xb = float4(*(const device half4*)(x1p+col+4u));
        xs = (xa.x+xa.y+xa.z+xa.w)+(xb.x+xb.y+xb.z+xb.w);
        g1 = fma(dot(xa,gw0)+dot(xb,gw1), gsc, fma(xs, gbi, g1)); u1 = fma(dot(xa,uw0)+dot(xb,uw1), usc, fma(xs, ubi, u1));
        xa = float4(*(const device half4*)(x2p+col)); xb = float4(*(const device half4*)(x2p+col+4u));
        xs = (xa.x+xa.y+xa.z+xa.w)+(xb.x+xb.y+xb.z+xb.w);
        g2 = fma(dot(xa,gw0)+dot(xb,gw1), gsc, fma(xs, gbi, g2)); u2 = fma(dot(xa,uw0)+dot(xb,uw1), usc, fma(xs, ubi, u2));
        xa = float4(*(const device half4*)(x3p+col)); xb = float4(*(const device half4*)(x3p+col+4u));
        xs = (xa.x+xa.y+xa.z+xa.w)+(xb.x+xb.y+xb.z+xb.w);
        g3 = fma(dot(xa,gw0)+dot(xb,gw1), gsc, fma(xs, gbi, g3)); u3 = fma(dot(xa,uw0)+dot(xb,uw1), usc, fma(xs, ubi, u3));
    }
    g0=simd_sum(g0); u0=simd_sum(u0); g1=simd_sum(g1); u1=simd_sum(u1);
    g2=simd_sum(g2); u2=simd_sum(u2); g3=simd_sum(g3); u3=simd_sum(u3);
    if (lane == 0u) {
        out[row, t0+0u] = half((g0 / (1.0f + metal::precise::exp(-g0))) * u0);
        out[row, t0+1u] = half((g1 / (1.0f + metal::precise::exp(-g1))) * u1);
        out[row, t0+2u] = half((g2 / (1.0f + metal::precise::exp(-g2))) * u2);
        out[row, t0+3u] = half((g3 / (1.0f + metal::precise::exp(-g3))) * u3);
    }
"""

Q4_HEAD_M2_F32_MSL = """
    const uint lane = lane_id;
    const uint first = (tgid.x * 4u + sg_id) * 2u;
    const uint N = uint(n_out), K = uint(k_in);
    if (first >= N) return;
    const bool has1 = (first + 1u) < N;
    const uint r1 = has1 ? (first + 1u) : first;
    const device half* xp0 = &x[0, 0];
    const device half* xp1 = &x[0, 1];
    const device int* wp0 = &w_q[0, first]; const device half* sp0 = &scales[0, first]; const device half* bp0 = &biases[0, first];
    const device int* wp1 = &w_q[0, r1];    const device half* sp1 = &scales[0, r1];    const device half* bp1 = &biases[0, r1];
    float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
    for (uint col = lane * 8u; col < K; col += 256u) {
        const float4 x0a = float4(*(const device half4*)(xp0 + col)), x0b = float4(*(const device half4*)(xp0 + col + 4u));
        const float4 x1a = float4(*(const device half4*)(xp1 + col)), x1b = float4(*(const device half4*)(xp1 + col + 4u));
        const float xs0 = (x0a.x+x0a.y+x0a.z+x0a.w) + (x0b.x+x0b.y+x0b.z+x0b.w);
        const float xs1 = (x1a.x+x1a.y+x1a.z+x1a.w) + (x1b.x+x1b.y+x1b.z+x1b.w);
        const uint wo = col >> 3, g = col >> 6;
        uint w = as_type<uint>(wp0[wo]);
        float4 w0(float(w&15u), float((w>>4)&15u), float((w>>8)&15u), float((w>>12)&15u));
        float4 w1(float((w>>16)&15u), float((w>>20)&15u), float((w>>24)&15u), float((w>>28)&15u));
        float sc = float(sp0[g]), bi = float(bp0[g]);
        a0 = fma(dot(x0a, w0) + dot(x0b, w1), sc, fma(xs0, bi, a0));
        a1 = fma(dot(x1a, w0) + dot(x1b, w1), sc, fma(xs1, bi, a1));
        if (has1) {
            w = as_type<uint>(wp1[wo]);
            w0 = float4(float(w&15u), float((w>>4)&15u), float((w>>8)&15u), float((w>>12)&15u));
            w1 = float4(float((w>>16)&15u), float((w>>20)&15u), float((w>>24)&15u), float((w>>28)&15u));
            sc = float(sp1[g]); bi = float(bp1[g]);
            b0 = fma(dot(x0a, w0) + dot(x0b, w1), sc, fma(xs0, bi, b0));
            b1 = fma(dot(x1a, w0) + dot(x1b, w1), sc, fma(xs1, bi, b1));
        }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); b0 = simd_sum(b0); b1 = simd_sum(b1);
    if (lane == 0u) {
        out[first, 0u] = a0; out[first, 1u] = a1;
        if (has1) { out[r1, 0u] = b0; out[r1, 1u] = b1; }
    }
"""

Q4_MARKOV_ARGMAX_P1_MSL = """
    const uint lane = lane_id, sg = sg_id, base_row = tgid.x * 64u, N = uint(n_out);
    threadgroup float sh_lat[256];
    sh_lat[tid] = float(lat[tid, 0u]);
    sh_lat[tid + 128u] = float(lat[tid + 128u, 0u]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float4 x0(sh_lat[lane*8u+0u], sh_lat[lane*8u+1u], sh_lat[lane*8u+2u], sh_lat[lane*8u+3u]);
    const float4 x1(sh_lat[lane*8u+4u], sh_lat[lane*8u+5u], sh_lat[lane*8u+6u], sh_lat[lane*8u+7u]);
    const float xs = (x0.x+x0.y+x0.z+x0.w) + (x1.x+x1.y+x1.z+x1.w);
    const uint g = lane >> 3;
    float best_v = -1e30f; uint best_i = 0u;
    for (uint off = sg; off < 64u; off += 4u) {
        const uint r = base_row + off;
        if (r >= N) break;
        const uint w = as_type<uint>(w_q[lane, r]);
        const float4 w0(float(w&15u), float((w>>4)&15u), float((w>>8)&15u), float((w>>12)&15u));
        const float4 w1(float((w>>16)&15u), float((w>>20)&15u), float((w>>24)&15u), float((w>>28)&15u));
        const float part = fma(dot(x0, w0) + dot(x1, w1), float(scales[g, r]), xs * float(biases[g, r]));
        const float val = simd_sum(part) + base_logits[r, uint(step_idx)] + folded_bias[r];
        if (lane == 0u && val > best_v) { best_v = val; best_i = r; }
    }
    threadgroup float sv[4]; threadgroup uint si[4];
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sv[0]; uint bi = si[0];
        for (uint j = 1u; j < 4u; ++j) if (sv[j] > bv || (sv[j] == bv && si[j] < bi)) { bv = sv[j]; bi = si[j]; }
        part_val[tgid.x] = bv; part_idx[tgid.x] = int(bi);
    }
"""

Q4_MARKOV_ARGMAX_P2_MSL = """
    const uint NB = uint(n_blocks);
    float bv = -1e30f; uint bi = 0u;
    for (uint i = tid; i < NB; i += 256u) {
        float v = part_val[i]; uint idx = uint(part_idx[i]);
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    float smax = simd_max(bv);
    uint win = simd_min((bv == smax) ? bi : 0xffffffffu);
    threadgroup float sv[8]; threadgroup uint si[8];
    if (lane_id == 0u) { sv[sg_id] = smax; si[sg_id] = win; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = sv[0]; uint fi = si[0];
        for (uint j = 1u; j < 8u; ++j) if (sv[j] > fv || (sv[j] == fv && si[j] < fi)) { fv = sv[j]; fi = si[j]; }
        out_tok[0u] = int(fi);
    }
"""

DSPARK_QKV_NORM_ROPE_MSL = """
    const uint unit = tgid.x, tok = tgid.y, lane = lane_id;
    const bool is_k = unit >= 24u;
    const uint h = is_k ? (unit - 24u) : unit;
    const uint base = is_k ? (3072u + h * 128u) : (h * 128u);
    const device half* src = &qkv[0, tok] + base;
    const float a0 = float(src[lane]), b0 = float(src[lane + 64u]);
    const float a1 = float(src[lane + 32u]), b1 = float(src[lane + 96u]);
    const float inv = rsqrt(simd_sum(a0*a0 + b0*b0 + a1*a1 + b1*b1) * (1.0f / 128.0f) + 1e-6f);
    const device float* nw = is_k ? &k_nw[0] : &q_nw[0];
    const float xa0 = a0 * inv * nw[lane], xb0 = b0 * inv * nw[lane + 64u];
    const float xa1 = a1 * inv * nw[lane + 32u], xb1 = b1 * inv * nw[lane + 96u];
    const float p = float(ctx_len[0]) + float(tok);
    const float ang0 = p * inv_freq[lane], ang1 = p * inv_freq[lane + 32u];
    const float c0 = metal::precise::cos(ang0), s0 = metal::precise::sin(ang0);
    const float c1 = metal::precise::cos(ang1), s1 = metal::precise::sin(ang1);
    if (is_k) {
        k_out[lane, h, tok] = half(xa0*c0 - xb0*s0); k_out[lane+64u, h, tok] = half(xb0*c0 + xa0*s0);
        k_out[lane+32u, h, tok] = half(xa1*c1 - xb1*s1); k_out[lane+96u, h, tok] = half(xb1*c1 + xa1*s1);
    } else {
        q_out[lane, h, tok] = half(xa0*c0 - xb0*s0); q_out[lane+64u, h, tok] = half(xb0*c0 + xa0*s0);
        q_out[lane+32u, h, tok] = half(xa1*c1 - xb1*s1); q_out[lane+96u, h, tok] = half(xb1*c1 + xa1*s1);
    }
"""

DSPARK_ATTN_V3_MSL = """
    constexpr float LOG2E = 1.4426950408889634f;
    const uint h = tgid.x, tok = tgid.y, lane = lane_id, sg = sg_id;
    if (h >= 24u) return;
    const uint kv_h = h / 3u, d0 = lane * 4u;
    const float4 qv = float4(*(const device half4*)(&q_blk[0, h, tok] + d0)) * (0.08838834764831845f * LOG2E);
    const int clen = int(ctx_len[0]), first_k = (window > 0) ? max(0, clen - window) : 0;
    float row_max = -1e30f, row_sum = 0.0f;
    float4 acc(0.0f);
    for (int key = first_k + int(sg); key < clen; key += 4) {
        const uint slot = (window > 0) ? uint(key % cap) : uint(key);
        float score = simd_sum(dot(qv, float4(*(const device half4*)(&k_cache[0, slot, kv_h] + d0))));
        float nm = max(row_max, score);
        float al = (row_max <= -1e29f) ? 0.0f : fast::exp2(row_max - nm);
        float p  = fast::exp2(score - nm);
        row_sum = row_sum * al + p; row_max = nm;
        acc = fma(float4(p), float4(*(const device half4*)(&v_cache[0, slot, kv_h] + d0)), acc * al);
    }
    for (uint b = sg; b < 8u; b += 4u) {
        float score = simd_sum(dot(qv, float4(*(const device half4*)(&k_blk[0, kv_h, b] + d0))));
        float nm = max(row_max, score);
        float al = (row_max <= -1e29f) ? 0.0f : fast::exp2(row_max - nm);
        float p  = fast::exp2(score - nm);
        row_sum = row_sum * al + p; row_max = nm;
        acc = fma(float4(p), float4(*(const device half4*)(&qkv[4096u + kv_h * 128u + d0, b])), acc * al);
    }
    threadgroup float tm[4], tl[4], tacc[4 * 128];
    if (lane == 0u) { tm[sg] = row_max; tl[sg] = row_sum; }
    tacc[sg * 128u + d0 + 0u] = acc.x; tacc[sg * 128u + d0 + 1u] = acc.y;
    tacc[sg * 128u + d0 + 2u] = acc.z; tacc[sg * 128u + d0 + 3u] = acc.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float big = max(max(tm[0], tm[1]), max(tm[2], tm[3])), total = 0.0f, o = 0.0f;
    for (uint g = 0u; g < 4u; ++g) {
        float w = (tm[g] <= -1e29f) ? 0.0f : fast::exp2(tm[g] - big);
        total += tl[g] * w; o = fma(tacc[g * 128u + tid], w, o);
    }
    out[h * 128u + tid, tok] = half(o / total);
"""

# --- Ref Signatures & Kernel Registration ---
def _ref_q8_lin(x: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, n_out: int, k_in: int) -> torch.Tensor:
    return torch.empty((x.shape[0], n_out), dtype=torch.float16, device=x.device)

def _ref_nvfp4_gu(x: torch.Tensor, w_gu: torch.Tensor, s_gu: torch.Tensor, gs_g: torch.Tensor, gs_u: torch.Tensor, experts: torch.Tensor) -> torch.Tensor:
    return torch.empty((experts.shape[0], 1152), dtype=torch.float16, device=x.device)

def _ref_nvfp4_down(h: torch.Tensor, w_d: torch.Tensor, s_d: torch.Tensor, gs_d: torch.Tensor, experts: torch.Tensor) -> torch.Tensor:
    return torch.empty((experts.shape[0], 2304), dtype=torch.float16, device=h.device)

def _ref_mxfp8_gu(x: torch.Tensor, w_gu: torch.Tensor, s_gu: torch.Tensor, experts: torch.Tensor) -> torch.Tensor:
    return torch.empty((experts.shape[0], 1152), dtype=torch.float16, device=x.device)

def _ref_mxfp8_down(h: torch.Tensor, w_d: torch.Tensor, s_d: torch.Tensor, experts: torch.Tensor) -> torch.Tensor:
    return torch.empty((experts.shape[0], 2304), dtype=torch.float16, device=h.device)

def _ref_rel_attn_single(qrg: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, q_scale: torch.Tensor, rel_scale: torch.Tensor, rel_proj: torch.Tensor, sinks: torch.Tensor, pos: torch.Tensor, cap: int, window: int) -> torch.Tensor:
    return torch.empty((qrg.shape[0], 3072), dtype=torch.float16, device=qrg.device)

def _ref_rel_attn_split4(qrg: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, q_scale: torch.Tensor, rel_scale: torch.Tensor, rel_proj: torch.Tensor, pos: torch.Tensor, cap: int, window: int) -> tuple[torch.Tensor, torch.Tensor]:
    L = qrg.shape[0]
    return torch.empty((L, 24, 4, 128), dtype=torch.float32, device=qrg.device), torch.empty((L, 24, 4, 2), dtype=torch.float32, device=qrg.device)

def _ref_rel_attn_split8(qrg: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, q_scale: torch.Tensor, rel_scale: torch.Tensor, rel_proj: torch.Tensor, pos: torch.Tensor, cap: int, window: int) -> tuple[torch.Tensor, torch.Tensor]:
    L = qrg.shape[0]
    return torch.empty((L, 24, 8, 128), dtype=torch.float32, device=qrg.device), torch.empty((L, 24, 8, 2), dtype=torch.float32, device=qrg.device)

def _ref_rel_attn_reduce(partial: torch.Tensor, stats: torch.Tensor, sinks: torch.Tensor, qrg: torch.Tensor) -> torch.Tensor:
    return torch.empty((qrg.shape[0], 3072), dtype=torch.float16, device=qrg.device)

def _ref_kv_sconv_pair(k_raw: torch.Tensor, v_raw: torch.Tensor, k_st: torch.Tensor, v_st: torch.Tensor, k_taps: torch.Tensor, v_taps: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty((8, seq_len, 128), dtype=torch.float16, device=k_raw.device),
        torch.empty((8, seq_len, 128), dtype=torch.float16, device=k_raw.device),
        torch.empty((3, 1024), dtype=torch.float16, device=k_raw.device),
        torch.empty((3, 1024), dtype=torch.float16, device=k_raw.device),
    )

def _ref_attn_epilogue(x: torch.Tensor, h_in: torch.Tensor, state: torch.Tensor, taps: torch.Tensor, seq_len: int, is_bnd: int) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty((seq_len, 2304), dtype=torch.float32, device=x.device), torch.empty((3, 2304), dtype=torch.float16, device=x.device)

def _ref_moe_epilogue(down: torch.Tensor, weights: torch.Tensor, res_in: torch.Tensor, state: torch.Tensor, taps: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty((seq_len, 2304), dtype=torch.float16, device=down.device), torch.empty((3, 2304), dtype=torch.float16, device=down.device)

def _ref_q4_m8(x: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, n_out: int, k_in: int) -> torch.Tensor:
    return torch.empty((8, n_out), dtype=torch.float16, device=x.device)

def _ref_q4_gu_silu_m8(x: torch.Tensor, wg_q: torch.Tensor, sg: torch.Tensor, bg: torch.Tensor, wu_q: torch.Tensor, su: torch.Tensor, bu: torch.Tensor, n_out: int, k_in: int) -> torch.Tensor:
    return torch.empty((8, n_out), dtype=torch.float16, device=x.device)

def _ref_q4_head_m2(x: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, n_out: int, k_in: int) -> torch.Tensor:
    return torch.empty((2, n_out), dtype=torch.float32, device=x.device)

def _ref_q4_markov_p1(lat: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, base_logits: torch.Tensor, folded_bias: torch.Tensor, n_out: int, step_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    nb = (n_out + 63) // 64
    return torch.empty((nb,), dtype=torch.float32, device=lat.device), torch.empty((nb,), dtype=torch.int32, device=lat.device)

def _ref_q4_markov_p2(part_val: torch.Tensor, part_idx: torch.Tensor, n_blocks: int) -> torch.Tensor:
    return torch.empty((1,), dtype=torch.int32, device=part_val.device)

def _ref_dspark_qkv_nr(qkv: torch.Tensor, q_nw: torch.Tensor, k_nw: torch.Tensor, inv_freq: torch.Tensor, ctx_len: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty((8, 24, 128), dtype=torch.float16, device=qkv.device), torch.empty((8, 8, 128), dtype=torch.float16, device=qkv.device)

def _ref_dspark_attn_v3(q_blk: torch.Tensor, k_blk: torch.Tensor, qkv: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, ctx_len: torch.Tensor, cap: int, window: int) -> torch.Tensor:
    return torch.empty((8, 3072), dtype=torch.float16, device=q_blk.device)


K_Q8_LIN_L32_MMA = TorchMetalKernel("v3_q8_lin_l32_mma", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], Q8_LIN_L32_MMA_MSL, _ref_q8_lin, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)

K_NVFP4_GU_L1_V3 = TorchMetalKernel("v3_nvfp4_gu_l1", ["x", "w_gu", "s_gu", "gs_g", "gs_u", "experts"], ["out"], NVFP4_GU_L1_V3_MSL, _ref_nvfp4_gu, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)
K_NVFP4_DOWN_L1_V3 = TorchMetalKernel("v3_nvfp4_down_l1", ["h", "w_d", "s_d", "gs_d", "experts"], ["out"], NVFP4_DOWN_L1_V3_MSL, _ref_nvfp4_down, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)
K_NVFP4_GU_L3_V3 = TorchMetalKernel("v3_nvfp4_gu_l3", ["x", "w_gu", "s_gu", "gs_g", "gs_u", "experts"], ["out"], NVFP4_GU_L3_SHARED_MSL, _ref_nvfp4_gu, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)
K_NVFP4_DOWN_L3_V3 = TorchMetalKernel("v3_nvfp4_down_l3", ["h", "w_d", "s_d", "gs_d", "experts"], ["out"], NVFP4_DOWN_L3_SHARED_MSL, _ref_nvfp4_down, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)
K_NVFP4_GU_L32_V3 = TorchMetalKernel("v3_nvfp4_gu_l32", ["x", "w_gu", "s_gu", "gs_g", "gs_u", "experts"], ["out"], NVFP4_GU_L32_GRP_MSL, _ref_nvfp4_gu, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)
K_NVFP4_DOWN_L32_V3 = TorchMetalKernel("v3_nvfp4_down_l32", ["h", "w_d", "s_d", "gs_d", "experts"], ["out"], NVFP4_DOWN_L32_GRP_MSL, _ref_nvfp4_down, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)

K_MXFP8_GU_L1_V3 = TorchMetalKernel("v3_mxfp8_gu_l1", ["x", "w_gu", "s_gu", "experts"], ["out"], MXFP8_GU_L1_V3_MSL, _ref_mxfp8_gu, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)
K_MXFP8_DOWN_L1_V3 = TorchMetalKernel("v3_mxfp8_down_l1", ["h", "w_d", "s_d", "experts"], ["out"], MXFP8_DOWN_L1_V3_MSL, _ref_mxfp8_down, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)
K_MXFP8_GU_L3_V3 = TorchMetalKernel("v3_mxfp8_gu_l3", ["x", "w_gu", "s_gu", "experts"], ["out"], MXFP8_GU_L3_SHARED_MSL, _ref_mxfp8_gu, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)
K_MXFP8_DOWN_L3_V3 = TorchMetalKernel("v3_mxfp8_down_l3", ["h", "w_d", "s_d", "experts"], ["out"], MXFP8_DOWN_L3_SHARED_MSL, _ref_mxfp8_down, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)
K_MXFP8_GU_L32_V3 = TorchMetalKernel("v3_mxfp8_gu_l32", ["x", "w_gu", "s_gu", "experts"], ["out"], MXFP8_GU_L32_GRP_MSL, _ref_mxfp8_gu, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)
K_MXFP8_DOWN_L32_V3 = TorchMetalKernel("v3_mxfp8_down_l32", ["h", "w_d", "s_d", "experts"], ["out"], MXFP8_DOWN_L32_GRP_MSL, _ref_mxfp8_down, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)

K_REL_ATTN_V3_SINGLE = TorchMetalKernel("v3_rel_attn_single", ["qrg", "k_cache", "v_cache", "q_scale", "rel_scale", "rel_proj", "sinks", "pos", "cap", "window"], ["out"], REL_ATTN_V3_SINGLE_MSL, _ref_rel_attn_single, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)
K_REL_ATTN_V3_SPLIT4 = TorchMetalKernel("v3_rel_attn_split4", ["qrg", "k_cache", "v_cache", "q_scale", "rel_scale", "rel_proj", "pos", "cap", "window"], ["partial", "stats"], REL_ATTN_V3_SPLIT4_MSL, _ref_rel_attn_split4, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)
K_REL_ATTN_V3_REDUCE4 = TorchMetalKernel("v3_rel_attn_reduce4", ["partial", "stats", "sinks", "qrg"], ["out"], REL_ATTN_V3_REDUCE4_MSL, _ref_rel_attn_reduce, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)
K_REL_ATTN_V3_SPLIT8 = TorchMetalKernel("v3_rel_attn_split8", ["qrg", "k_cache", "v_cache", "q_scale", "rel_scale", "rel_proj", "pos", "cap", "window"], ["partial", "stats"], REL_ATTN_V3_SPLIT8_MSL, _ref_rel_attn_split8, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)
K_REL_ATTN_V3_REDUCE8 = TorchMetalKernel("v3_rel_attn_reduce8", ["partial", "stats", "sinks", "qrg"], ["out"], REL_ATTN_V3_REDUCE8_MSL, _ref_rel_attn_reduce, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)

K_KV_SCONV_PREP_PAIR = TorchMetalKernel("v3_kv_sconv_pair", ["k_raw", "v_raw", "k_st", "v_st", "k_taps", "v_taps", "seq_len"], ["k_new", "v_new", "k_st_out", "v_st_out"], KV_SCONV_PREP_PAIR_MSL, _ref_kv_sconv_pair, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)
K_ATTN_EPILOGUE = TorchMetalKernel("v3_attn_epilogue", ["x", "h_in", "state", "taps", "seq_len", "is_bnd"], ["res_out", "st_out"], ATTN_EPILOGUE_MSL, _ref_attn_epilogue, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)
K_MOE_EPILOGUE = TorchMetalKernel("v3_moe_epilogue", ["down", "weights", "res_in", "state", "taps", "seq_len"], ["hid_out", "st_out"], MOE_EPILOGUE_MSL, _ref_moe_epilogue, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)

K_Q4_LIN_M4X2 = TorchMetalKernel("v3_q4_lin_m4x2", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], Q4_LIN_M4X2_F16_MSL, _ref_q4_m8, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)
K_Q4_GU_SILU_M4X2 = TorchMetalKernel("v3_q4_gu_silu_m4x2", ["x", "wg_q", "sg", "bg", "wu_q", "su", "bu", "n_out", "k_in"], ["out"], Q4_GU_SILU_M4X2_MSL, _ref_q4_gu_silu_m8, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)
K_Q4_HEAD_M2_F32 = TorchMetalKernel("v3_q4_head_m2", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], Q4_HEAD_M2_F32_MSL, _ref_q4_head_m2, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)
K_Q4_MARKOV_P1 = TorchMetalKernel("v3_q4_markov_p1", ["lat", "w_q", "scales", "biases", "base_logits", "folded_bias", "n_out", "step_idx"], ["part_val", "part_idx"], Q4_MARKOV_ARGMAX_P1_MSL, _ref_q4_markov_p1, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)
K_Q4_MARKOV_P2 = TorchMetalKernel("v3_q4_markov_p2", ["part_val", "part_idx", "n_blocks"], ["out_tok"], Q4_MARKOV_ARGMAX_P2_MSL, _ref_q4_markov_p2, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)
K_DSPARK_QKV_NR = TorchMetalKernel("v3_dspark_qkv_nr", ["qkv", "q_nw", "k_nw", "inv_freq", "ctx_len"], ["q_out", "k_out"], DSPARK_QKV_NORM_ROPE_MSL, _ref_dspark_qkv_nr, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)
K_DSPARK_ATTN_V3 = TorchMetalKernel("v3_dspark_attn", ["q_blk", "k_blk", "qkv", "k_cache", "v_cache", "ctx_len", "cap", "window"], ["out"], DSPARK_ATTN_V3_MSL, _ref_dspark_attn_v3, METAL_PARAMS_TG, TURBO_V3_HELPER_MSL)

ALL_TURBO_V3_KERNELS = [
    K_Q8_LIN_L32_MMA,
    K_NVFP4_GU_L1_V3, K_NVFP4_DOWN_L1_V3, K_NVFP4_GU_L3_V3, K_NVFP4_DOWN_L3_V3, K_NVFP4_GU_L32_V3, K_NVFP4_DOWN_L32_V3,
    K_MXFP8_GU_L1_V3, K_MXFP8_DOWN_L1_V3, K_MXFP8_GU_L3_V3, K_MXFP8_DOWN_L3_V3, K_MXFP8_GU_L32_V3, K_MXFP8_DOWN_L32_V3,
    K_REL_ATTN_V3_SINGLE, K_REL_ATTN_V3_SPLIT4, K_REL_ATTN_V3_REDUCE4, K_REL_ATTN_V3_SPLIT8, K_REL_ATTN_V3_REDUCE8,
    K_KV_SCONV_PREP_PAIR, K_ATTN_EPILOGUE, K_MOE_EPILOGUE,
    K_Q4_LIN_M4X2, K_Q4_GU_SILU_M4X2, K_Q4_HEAD_M2_F32, K_Q4_MARKOV_P1, K_Q4_MARKOV_P2, K_DSPARK_QKV_NR, K_DSPARK_ATTN_V3,
]
