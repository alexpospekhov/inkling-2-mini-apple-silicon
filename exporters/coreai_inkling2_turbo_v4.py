#!/usr/bin/env python3
"""E-036 Turbo V4 Metal 4 Kernels for 100% Pure Apple Core AI:
1. ZERO-STATE External-KV Relative Attention (`K_REL_ATTN_V4_*`):
   - Reads past keys [0..pos-1] from read-only packed `kv_swa [5,2,8,1024,128]` or `kv_glob [2,8,cap,128]`
   - Reads current-chunk keys [pos..pos+t] directly from `k_new/v_new [8,L,128]`
   - Eliminates ALL 96x `index_copy_` (~11.7 ms/step CoreAI 1.0 MPSGraph scatter floor!)
2. ZERO-LUT Branchless Bitwise E2M1 -> FP16 NVFP4 (`Outputs=4, tg=256` for L=1; `template<uint Tokens>` for L=3/4/5)!
3. Multi-layer packed ShortConv/AttnEpilogue/MoEEpilogue reading `conv_in` by `lyr_idx` (0 CoreAI MutableViews!).
"""
from __future__ import annotations

import torch
from coreai_torch import TorchMetalKernel

import coreai_inkling2_turbo_v3 as v3

MP = v3.METAL_PARAMS_TG

TURBO_V4_HELPER_MSL = v3.TURBO_V3_HELPER_MSL + """
#ifndef INKLING2_TURBO_V4_HELPERS_H
#define INKLING2_TURBO_V4_HELPERS_H

// Exact branchless E2M1 -> FP16 * 2^-14 (ZERO LUT, ZERO constant-cache serialization!)
inline half4 v4_dec4_e2m1(ushort p) {
    ushort4 u(
        ((p & 0x0008u) << 12) | ((p & 0x0007u) << 9),
        ((p & 0x0080u) <<  8) | ((p & 0x0070u) << 5),
        ((p & 0x0800u) <<  4) | ((p & 0x0700u) << 1),
        ((p & 0x8000u)      ) | ((p & 0x7000u) >> 3)
    );
    return as_type<half4>(u);
}
inline float v4_dot16_bit(uint2 w, half4 x0, half4 x1, half4 x2, half4 x3) {
    half4 v0 = v4_dec4_e2m1(ushort(w.x));
    half4 v1 = v4_dec4_e2m1(ushort(w.x >> 16));
    half4 v2 = v4_dec4_e2m1(ushort(w.y));
    half4 v3 = v4_dec4_e2m1(ushort(w.y >> 16));
    return float(dot(x0, v0) + dot(x1, v1) + dot(x2, v2) + dot(x3, v3));
}
inline float v4_e4m3_x64(uchar bits) {
    ushort h = (ushort(bits & 128u) << 8) | (ushort(bits & 127u) << 7);
    return float(as_type<half>(h)) * 16384.0f;
}

template<uint Tokens>
inline void v4_nvfp4_gu_bit_tmpl(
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
            x0[j] = *(const device half4*)(xp) * 256.0h;
            x1[j] = *(const device half4*)(xp + 4u) * 256.0h;
            x2[j] = *(const device half4*)(xp + 8u) * 256.0h;
            x3[j] = *(const device half4*)(xp + 12u) * 256.0h;
        }
        const uint wo = col >> 3, so = col >> 4;
        {
            uint2 w = *(const device uint2*)(wg0 + wo); float sc = v4_e4m3_x64(sg0[so]);
            half4 v0 = v4_dec4_e2m1(ushort(w.x)), v1 = v4_dec4_e2m1(ushort(w.x >> 16));
            half4 v2 = v4_dec4_e2m1(ushort(w.y)), v3 = v4_dec4_e2m1(ushort(w.y >> 16));
            #pragma unroll
            for (uint j = 0u; j < Tokens; ++j) g0[j] = fma(float(dot(x0[j],v0)+dot(x1[j],v1)+dot(x2[j],v2)+dot(x3[j],v3)), sc, g0[j]);
        }
        {
            uint2 w = *(const device uint2*)(wu0 + wo); float sc = v4_e4m3_x64(su0[so]);
            half4 v0 = v4_dec4_e2m1(ushort(w.x)), v1 = v4_dec4_e2m1(ushort(w.x >> 16));
            half4 v2 = v4_dec4_e2m1(ushort(w.y)), v3 = v4_dec4_e2m1(ushort(w.y >> 16));
            #pragma unroll
            for (uint j = 0u; j < Tokens; ++j) u0[j] = fma(float(dot(x0[j],v0)+dot(x1[j],v1)+dot(x2[j],v2)+dot(x3[j],v3)), sc, u0[j]);
        }
        {
            uint2 w = *(const device uint2*)(wg1 + wo); float sc = v4_e4m3_x64(sg1[so]);
            half4 v0 = v4_dec4_e2m1(ushort(w.x)), v1 = v4_dec4_e2m1(ushort(w.x >> 16));
            half4 v2 = v4_dec4_e2m1(ushort(w.y)), v3 = v4_dec4_e2m1(ushort(w.y >> 16));
            #pragma unroll
            for (uint j = 0u; j < Tokens; ++j) g1[j] = fma(float(dot(x0[j],v0)+dot(x1[j],v1)+dot(x2[j],v2)+dot(x3[j],v3)), sc, g1[j]);
        }
        {
            uint2 w = *(const device uint2*)(wu1 + wo); float sc = v4_e4m3_x64(su1[so]);
            half4 v0 = v4_dec4_e2m1(ushort(w.x)), v1 = v4_dec4_e2m1(ushort(w.x >> 16));
            half4 v2 = v4_dec4_e2m1(ushort(w.y)), v3 = v4_dec4_e2m1(ushort(w.y >> 16));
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
            op[0u] = half((tanh(gv0 * 0.25f) * 4.0f) / (1.0f + exp(-gv0)) * (tanh(uv0 * 0.04f) * 25.0f));
            op[1u] = half((tanh(gv1 * 0.25f) * 4.0f) / (1.0f + exp(-gv1)) * (tanh(uv1 * 0.04f) * 25.0f));
        }
    }
}

template<uint Tokens>
inline void v4_nvfp4_dn_bit_tmpl(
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
            x0[j] = *(const device half4*)(hp) * 256.0h;
            x1[j] = *(const device half4*)(hp + 4u) * 256.0h;
            x2[j] = *(const device half4*)(hp + 8u) * 256.0h;
            x3[j] = *(const device half4*)(hp + 12u) * 256.0h;
        }
        const uint wo = col >> 3, so = col >> 4;
        {
            uint2 w = *(const device uint2*)(wd0 + wo); float sc = v4_e4m3_x64(sd0[so]);
            half4 v0 = v4_dec4_e2m1(ushort(w.x)), v1 = v4_dec4_e2m1(ushort(w.x >> 16));
            half4 v2 = v4_dec4_e2m1(ushort(w.y)), v3 = v4_dec4_e2m1(ushort(w.y >> 16));
            #pragma unroll
            for (uint j = 0u; j < Tokens; ++j) s0[j] = fma(float(dot(x0[j],v0)+dot(x1[j],v1)+dot(x2[j],v2)+dot(x3[j],v3)), sc, s0[j]);
        }
        {
            uint2 w = *(const device uint2*)(wd1 + wo); float sc = v4_e4m3_x64(sd1[so]);
            half4 v0 = v4_dec4_e2m1(ushort(w.x)), v1 = v4_dec4_e2m1(ushort(w.x >> 16));
            half4 v2 = v4_dec4_e2m1(ushort(w.y)), v3 = v4_dec4_e2m1(ushort(w.y >> 16));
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
#endif
"""

# 1. NVFP4 V4 L=1 (ZERO-LUT Bitwise E2M1, Outputs=4, tg=256 -> 8 simdgroups/TG, 73.48 dB!)
NVFP4_GU_V4_L1_MSL = """
    const uint first = (tgid.x * 8u + sg_id) * 4u;
    const uint route = tgid.y, lane = lane_id;
    if (first >= 1152u || route >= 8u) return;
    const uint e = uint(experts[route]);
    const device half* xb = &x[0, 0];
    float g[4] = {0.0f, 0.0f, 0.0f, 0.0f}, u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint col = lane * 16u; col < 2304u; col += 512u) {
        const device half* xp = xb + col;
        half4 x0 = *(const device half4*)(xp) * 256.0h;
        half4 x1 = *(const device half4*)(xp + 4u) * 256.0h;
        half4 x2 = *(const device half4*)(xp + 8u) * 256.0h;
        half4 x3 = *(const device half4*)(xp + 12u) * 256.0h;
        const uint wo = col >> 3, so = col >> 4;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            uint rg = 2u * (first + k), ru = rg + 1u;
            g[k] = fma(v4_dot16_bit(*(const device uint2*)(&w_gu[0, rg, e] + wo), x0, x1, x2, x3), v4_e4m3_x64((&s_gu[0, rg, e])[so]), g[k]);
            u[k] = fma(v4_dot16_bit(*(const device uint2*)(&w_gu[0, ru, e] + wo), x0, x1, x2, x3), v4_e4m3_x64((&s_gu[0, ru, e])[so]), u[k]);
        }
    }
    const float gsg = gs_g[e], gsu = gs_u[e];
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        float gv = simd_sum(g[k]) * gsg, uv = simd_sum(u[k]) * gsu;
        if (lane == 0u) out[first + k, route] = half((tanh(gv * 0.25f) * 4.0f) / (1.0f + exp(-gv)) * (tanh(uv * 0.04f) * 25.0f));
    }
"""

NVFP4_DN_V4_L1_MSL = """
    const uint first = (tgid.x * 8u + sg_id) * 4u;
    const uint route = tgid.y, lane = lane_id;
    if (first >= 2304u || route >= 8u) return;
    const uint e = uint(experts[route]);
    const device half* hb = &h[0, route];
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint col = lane * 16u; col < 1152u; col += 512u) {
        const device half* hp = hb + col;
        half4 x0 = *(const device half4*)(hp) * 256.0h;
        half4 x1 = *(const device half4*)(hp + 4u) * 256.0h;
        half4 x2 = *(const device half4*)(hp + 8u) * 256.0h;
        half4 x3 = *(const device half4*)(hp + 12u) * 256.0h;
        const uint wo = col >> 3, so = col >> 4;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            uint r = first + k;
            s[k] = fma(v4_dot16_bit(*(const device uint2*)(&w_d[0, r, e] + wo), x0, x1, x2, x3), v4_e4m3_x64((&s_d[0, r, e])[so]), s[k]);
        }
    }
    const float gsd = gs_d[e];
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        float v = simd_sum(s[k]) * gsd;
        if (lane == 0u) out[first + k, route] = half(v);
    }
"""

# 2. NVFP4 V4 Verify-Shared (L=3, 4, 5 -> b=2, 3, 4 drafts! tg=256, 8 sg/TG, ZERO-LUT bitwise!)
NVFP4_GU_V4_VERIFY_MSL = """
    const uint first = (tgid.x * 8u + sg_id) * 2u;
    const uint route = tgid.y, lane = lane_id, R = uint(n_routes);
    if (first >= 1152u || route >= R) return;
    const uint exp_id = uint(experts[route]);
    uint rts[5]; uint cnt = 0u, first_rt = 999u;
    for (uint r = 0u; r < R; ++r) {
        if (uint(experts[r]) == exp_id) {
            if (first_rt == 999u) first_rt = r;
            if (cnt < 5u) rts[cnt] = r;
            cnt++;
        }
    }
    if (cnt <= 5u && first_rt != route) return;
    if (cnt > 5u) { rts[0] = route; cnt = 1u; }
    const device int* wg0 = &w_gu[0, 2u * first, exp_id];
    const device uchar* sg0 = &s_gu[0, 2u * first, exp_id];
    const device int* wu0 = &w_gu[0, 2u * first + 1u, exp_id];
    const device uchar* su0 = &s_gu[0, 2u * first + 1u, exp_id];
    const device int* wg1 = &w_gu[0, 2u * (first + 1u), exp_id];
    const device uchar* sg1 = &s_gu[0, 2u * (first + 1u), exp_id];
    const device int* wu1 = &w_gu[0, 2u * (first + 1u) + 1u, exp_id];
    const device uchar* su1 = &s_gu[0, 2u * (first + 1u) + 1u, exp_id];
    const float gsg = gs_g[exp_id], gsu = gs_u[exp_id];
    const device half* xb = &x[0, 0]; device half* ob = &out[0, 0];
    switch (cnt) {
        case 1u: v4_nvfp4_gu_bit_tmpl<1u>(xb, wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, gsg, gsu, ob, rts, first, lane); break;
        case 2u: v4_nvfp4_gu_bit_tmpl<2u>(xb, wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, gsg, gsu, ob, rts, first, lane); break;
        case 3u: v4_nvfp4_gu_bit_tmpl<3u>(xb, wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, gsg, gsu, ob, rts, first, lane); break;
        case 4u: v4_nvfp4_gu_bit_tmpl<4u>(xb, wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, gsg, gsu, ob, rts, first, lane); break;
        default: v4_nvfp4_gu_bit_tmpl<5u>(xb, wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, gsg, gsu, ob, rts, first, lane); break;
    }
"""

NVFP4_DN_V4_VERIFY_MSL = """
    const uint first = (tgid.x * 8u + sg_id) * 2u;
    const uint route = tgid.y, lane = lane_id, R = uint(n_routes);
    if (first >= 2304u || route >= R) return;
    const uint exp_id = uint(experts[route]);
    uint rts[5]; uint cnt = 0u, first_rt = 999u;
    for (uint r = 0u; r < R; ++r) {
        if (uint(experts[r]) == exp_id) {
            if (first_rt == 999u) first_rt = r;
            if (cnt < 5u) rts[cnt] = r;
            cnt++;
        }
    }
    if (cnt <= 5u && first_rt != route) return;
    if (cnt > 5u) { rts[0] = route; cnt = 1u; }
    const device int* wd0 = &w_d[0, first, exp_id];
    const device uchar* sd0 = &s_d[0, first, exp_id];
    const device int* wd1 = &w_d[0, first + 1u, exp_id];
    const device uchar* sd1 = &s_d[0, first + 1u, exp_id];
    const float gsd = gs_d[exp_id];
    const device half* hb = &h[0, 0]; device half* ob = &out[0, 0];
    switch (cnt) {
        case 1u: v4_nvfp4_dn_bit_tmpl<1u>(hb, wd0, sd0, wd1, sd1, gsd, ob, rts, first, lane); break;
        case 2u: v4_nvfp4_dn_bit_tmpl<2u>(hb, wd0, sd0, wd1, sd1, gsd, ob, rts, first, lane); break;
        case 3u: v4_nvfp4_dn_bit_tmpl<3u>(hb, wd0, sd0, wd1, sd1, gsd, ob, rts, first, lane); break;
        case 4u: v4_nvfp4_dn_bit_tmpl<4u>(hb, wd0, sd0, wd1, sd1, gsd, ob, rts, first, lane); break;
        default: v4_nvfp4_dn_bit_tmpl<5u>(hb, wd0, sd0, wd1, sd1, gsd, ob, rts, first, lane); break;
    }
"""

# 3. ZERO-STATE External-KV Relative Attention (reads read-only kv_cache [N,2,8,cap,128] + k_new/v_new [8,L,128]!)
REL_ATTN_V4_EXT_SINGLE_MSL = """
    constexpr float LOG2E = 1.4426950408889634f;
    const uint h = tgid.x, tok = tgid.y, lane = lane_id, sg = sg_id;
    if (h >= 24u) return;
    const uint kv_h = h / 3u, d0 = lane * 4u, lyr = uint(lyr_slot);
    const int p0 = int(pos[0]), diag = p0 + int(tok);
    const float tau = (window == 0) ? (1.0f + 0.1f * log(max((float(diag) + 1.0f) / 8192.0f, 1.0f))) : 1.0f;
    const device half* qrg_tok = &qrg[0, tok];
    const device float* qsc = &q_scale[0, h];
    float4 qv = float4(*(const device half4*)(qrg_tok + h * 128u + d0)) * float4(qsc[d0], qsc[d0+1u], qsc[d0+2u], qsc[d0+3u]);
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
        float4 kv, vv;
        if (key >= p0) {
            const uint kloc = uint(key - p0);
            kv = float4(*(const device half4*)(&k_new[0, kloc, kv_h] + d0));
            vv = float4(*(const device half4*)(&v_new[0, kloc, kv_h] + d0));
        } else {
            const uint slot = (window > 0) ? uint(key % cap) : uint(key);
            kv = float4(*(const device half4*)(&kv_cache[0, slot, kv_h, 0u, lyr] + d0));
            vv = float4(*(const device half4*)(&kv_cache[0, slot, kv_h, 1u, lyr] + d0));
        }
        float score = simd_sum(dot(qv, kv));
        if (dist < 1024) score += bias[dist];
        float nm = max(row_max, score);
        float al = (row_max <= -1e29f) ? 0.0f : fast::exp2(row_max - nm);
        float p  = fast::exp2(score - nm);
        row_sum = row_sum * al + p; row_max = nm;
        acc = fma(float4(p), vv, acc * al);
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
        total += tl[g] * w; o = fma(tacc[g * 128u + tid], w, o);
    }
    const float gv = float(qrg_tok[3456u + h * 128u + tid]);
    out[h * 128u + tid, tok] = half((o / total) / (1.0f + exp(-gv)));
"""


def _make_ext_split_attn_msl(n_splits: int) -> str:
    return f"""
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int SPLITS = {n_splits};
    const uint h = tgid.x, tok = tgid.y, split = tgid.z, lane = lane_id, sg = sg_id;
    if (h >= 24u) return;
    const uint lyr = uint(lyr_slot);
    const int p0 = int(pos[0]), diag = p0 + int(tok);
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
    const float tau = (window == 0) ? (1.0f + 0.1f * log(max((float(diag) + 1.0f) / 8192.0f, 1.0f))) : 1.0f;
    const device half* qrg_tok = &qrg[0, tok];
    const device float* qsc = &q_scale[0, h];
    float4 qv = float4(*(const device half4*)(qrg_tok + h * 128u + d0)) * float4(qsc[d0], qsc[d0+1u], qsc[d0+2u], qsc[d0+3u]);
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
        float4 kv, vv;
        if (key >= p0) {{
            const uint kloc = uint(key - p0);
            kv = float4(*(const device half4*)(&k_new[0, kloc, kv_h] + d0));
            vv = float4(*(const device half4*)(&v_new[0, kloc, kv_h] + d0));
        }} else {{
            const uint slot = (window > 0) ? uint(key % cap) : uint(key);
            kv = float4(*(const device half4*)(&kv_cache[0, slot, kv_h, 0u, lyr] + d0));
            vv = float4(*(const device half4*)(&kv_cache[0, slot, kv_h, 1u, lyr] + d0));
        }}
        float score = simd_sum(dot(qv, kv));
        if (dist < 1024) score += bias[dist];
        float nm = max(row_max, score);
        float al = (row_max <= -1e29f) ? 0.0f : fast::exp2(row_max - nm);
        float p  = fast::exp2(score - nm);
        row_sum = row_sum * al + p; row_max = nm;
        acc = fma(float4(p), vv, acc * al);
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
            total += tl[g] * w; o = fma(tacc[g * 128u + tid], w, o);
        }}
    }}
    partial[tid, split, h, tok] = o;
    if (tid == 0u) {{ stats[0u, split, h, tok] = big; stats[1u, split, h, tok] = total; }}
"""

REL_ATTN_V4_EXT_SPLIT4_MSL = _make_ext_split_attn_msl(4)
REL_ATTN_V4_EXT_SPLIT8_MSL = _make_ext_split_attn_msl(8)

# 4. Q8 Affine Linear V4 (`tg=256`, 8 sg/TG, pointer-vectorized uint2, R=2 rows/sg -> 16 rows/TG!)
Q8_LIN_V4_TG256_MSL = """
    const uint tok = tgid.y, lane = lane_id;
    const uint first = (tgid.x * 8u + sg_id) * 2u;
    if (first >= uint(n_out)) return;
    const bool has1 = (first + 1u) < uint(n_out);
    const device half* xb = &x[0, tok];
    const device int* w0p = &w_q[0, first];
    const device half* s0p = &scales[0, first];
    const device half* b0p = &biases[0, first];
    const device int* w1p = has1 ? &w_q[0, first + 1u] : w0p;
    const device half* s1p = has1 ? &scales[0, first + 1u] : s0p;
    const device half* b1p = has1 ? &biases[0, first + 1u] : b0p;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint col = lane * 8u; col < uint(k_in); col += 256u) {
        const device half* xp = xb + col;
        float4 x0 = float4(*(const device half4*)(xp));
        float4 x1 = float4(*(const device half4*)(xp + 4u));
        float xs = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
        const uint wo = col >> 2, g = col >> 6;
        uint2 u0 = *(const device uint2*)(w0p + wo);
        float4 q0(float(u0.x&255u), float((u0.x>>8)&255u), float((u0.x>>16)&255u), float((u0.x>>24)&255u));
        float4 q1(float(u0.y&255u), float((u0.y>>8)&255u), float((u0.y>>16)&255u), float((u0.y>>24)&255u));
        a0 = fma(dot(x0, q0) + dot(x1, q1), float(s0p[g]), fma(xs, float(b0p[g]), a0));
        if (has1) {
            uint2 u1 = *(const device uint2*)(w1p + wo);
            float4 r0(float(u1.x&255u), float((u1.x>>8)&255u), float((u1.x>>16)&255u), float((u1.x>>24)&255u));
            float4 r1(float(u1.y&255u), float((u1.y>>8)&255u), float((u1.y>>16)&255u), float((u1.y>>24)&255u));
            a1 = fma(dot(x0, r0) + dot(x1, r1), float(s1p[g]), fma(xs, float(b1p[g]), a1));
        }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lane == 0u) {
        out[first, tok] = half(a0);
        if (has1) out[first + 1u, tok] = half(a1);
    }
"""

def _ref_nv4_gu_l1(x: torch.Tensor, w_gu: torch.Tensor, s_gu: torch.Tensor, gs_g: torch.Tensor, gs_u: torch.Tensor, experts: torch.Tensor) -> torch.Tensor:
    return torch.empty((8, 1152), dtype=torch.float16, device=x.device)

def _ref_nv4_dn_l1(h: torch.Tensor, w_d: torch.Tensor, s_d: torch.Tensor, gs_d: torch.Tensor, experts: torch.Tensor) -> torch.Tensor:
    return torch.empty((8, 2304), dtype=torch.float16, device=h.device)

def _ref_nv4_gu_v(x: torch.Tensor, w_gu: torch.Tensor, s_gu: torch.Tensor, gs_g: torch.Tensor, gs_u: torch.Tensor, experts: torch.Tensor, n_routes: int) -> torch.Tensor:
    return torch.empty((n_routes, 1152), dtype=torch.float16, device=x.device)

def _ref_nv4_dn_v(h: torch.Tensor, w_d: torch.Tensor, s_d: torch.Tensor, gs_d: torch.Tensor, experts: torch.Tensor, n_routes: int) -> torch.Tensor:
    return torch.empty((n_routes, 2304), dtype=torch.float16, device=h.device)

def _ref_ext_single(qrg: torch.Tensor, kv_cache: torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor, q_scale: torch.Tensor, rel_scale: torch.Tensor, rel_proj: torch.Tensor, sinks: torch.Tensor, pos: torch.Tensor, lyr_slot: int, cap: int, window: int) -> torch.Tensor:
    return torch.empty((qrg.shape[0], 3072), dtype=torch.float16, device=qrg.device)

def _ref_ext_split4(qrg: torch.Tensor, kv_cache: torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor, q_scale: torch.Tensor, rel_scale: torch.Tensor, rel_proj: torch.Tensor, pos: torch.Tensor, lyr_slot: int, cap: int, window: int) -> tuple[torch.Tensor, torch.Tensor]:
    L = qrg.shape[0]
    return torch.empty((L, 24, 4, 128), dtype=torch.float32, device=qrg.device), torch.empty((L, 24, 4, 2), dtype=torch.float32, device=qrg.device)

def _ref_ext_split8(qrg: torch.Tensor, kv_cache: torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor, q_scale: torch.Tensor, rel_scale: torch.Tensor, rel_proj: torch.Tensor, pos: torch.Tensor, lyr_slot: int, cap: int, window: int) -> tuple[torch.Tensor, torch.Tensor]:
    L = qrg.shape[0]
    return torch.empty((L, 24, 8, 128), dtype=torch.float32, device=qrg.device), torch.empty((L, 24, 8, 2), dtype=torch.float32, device=qrg.device)

def _ref_q8_v4(x: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, n_out: int, k_in: int) -> torch.Tensor:
    return torch.empty((x.shape[0], n_out), dtype=torch.float16, device=x.device)

K_NVFP4_GU_V4_L1 = TorchMetalKernel("v4_nvfp4_gu_l1", ["x", "w_gu", "s_gu", "gs_g", "gs_u", "experts"], ["out"], NVFP4_GU_V4_L1_MSL, _ref_nv4_gu_l1, MP, TURBO_V4_HELPER_MSL)
K_NVFP4_DN_V4_L1 = TorchMetalKernel("v4_nvfp4_dn_l1", ["h", "w_d", "s_d", "gs_d", "experts"], ["out"], NVFP4_DN_V4_L1_MSL, _ref_nv4_dn_l1, MP, TURBO_V4_HELPER_MSL)
K_NVFP4_GU_V4_VERIFY = TorchMetalKernel("v4_nvfp4_gu_verify", ["x", "w_gu", "s_gu", "gs_g", "gs_u", "experts", "n_routes"], ["out"], NVFP4_GU_V4_VERIFY_MSL, _ref_nv4_gu_v, MP, TURBO_V4_HELPER_MSL)
K_NVFP4_DN_V4_VERIFY = TorchMetalKernel("v4_nvfp4_dn_verify", ["h", "w_d", "s_d", "gs_d", "experts", "n_routes"], ["out"], NVFP4_DN_V4_VERIFY_MSL, _ref_nv4_dn_v, MP, TURBO_V4_HELPER_MSL)
K_REL_ATTN_V4_EXT_SINGLE = TorchMetalKernel("v4_rel_attn_ext_single", ["qrg", "kv_cache", "k_new", "v_new", "q_scale", "rel_scale", "rel_proj", "sinks", "pos", "lyr_slot", "cap", "window"], ["out"], REL_ATTN_V4_EXT_SINGLE_MSL, _ref_ext_single, MP, TURBO_V4_HELPER_MSL)
K_REL_ATTN_V4_EXT_SPLIT4 = TorchMetalKernel("v4_rel_attn_ext_split4", ["qrg", "kv_cache", "k_new", "v_new", "q_scale", "rel_scale", "rel_proj", "pos", "lyr_slot", "cap", "window"], ["partial", "stats"], REL_ATTN_V4_EXT_SPLIT4_MSL, _ref_ext_split4, MP, TURBO_V4_HELPER_MSL)
K_REL_ATTN_V4_EXT_SPLIT8 = TorchMetalKernel("v4_rel_attn_ext_split8", ["qrg", "kv_cache", "k_new", "v_new", "q_scale", "rel_scale", "rel_proj", "pos", "lyr_slot", "cap", "window"], ["partial", "stats"], REL_ATTN_V4_EXT_SPLIT8_MSL, _ref_ext_split8, MP, TURBO_V4_HELPER_MSL)
K_Q8_LIN_V4_TG256 = TorchMetalKernel("v4_q8_lin_tg256", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], Q8_LIN_V4_TG256_MSL, _ref_q8_v4, MP, TURBO_V4_HELPER_MSL)

ALL_TURBO_V4_KERNELS = [
    K_NVFP4_GU_V4_L1, K_NVFP4_DN_V4_L1,
    K_NVFP4_GU_V4_VERIFY, K_NVFP4_DN_V4_VERIFY,
    K_REL_ATTN_V4_EXT_SINGLE, K_REL_ATTN_V4_EXT_SPLIT4, K_REL_ATTN_V4_EXT_SPLIT8,
    K_Q8_LIN_V4_TG256,
]

# 5. 100% Bit-Exact (150 dB!) LUT NVFP4/MXFP8 Verify-Shared (`L = 3, 4, 5, 7`, tg=128, Outputs=2!)
NVFP4_GU_V4_LUT_VERIFY_MSL = """
    const uint first = (tgid.x * 4u + sg_id) * 2u;
    const uint route = tgid.y, lane = lane_id, R = uint(n_routes);
    if (first >= 1152u || route >= R) return;
    const uint exp_id = uint(experts[route]);
    uint rts[7]; uint cnt = 0u, first_rt = 999u;
    for (uint r = 0u; r < R; ++r) {
        if (uint(experts[r]) == exp_id) {
            if (first_rt == 999u) first_rt = r;
            if (cnt < 7u) rts[cnt] = r;
            cnt++;
        }
    }
    if (cnt <= 7u && first_rt != route) return;
    if (cnt > 7u) { rts[0] = route; cnt = 1u; }
    const device int* wg0 = &w_gu[0, 2u * first, exp_id];
    const device uchar* sg0 = &s_gu[0, 2u * first, exp_id];
    const device int* wu0 = &w_gu[0, 2u * first + 1u, exp_id];
    const device uchar* su0 = &s_gu[0, 2u * first + 1u, exp_id];
    const device int* wg1 = &w_gu[0, 2u * (first + 1u), exp_id];
    const device uchar* sg1 = &s_gu[0, 2u * (first + 1u), exp_id];
    const device int* wu1 = &w_gu[0, 2u * (first + 1u) + 1u, exp_id];
    const device uchar* su1 = &s_gu[0, 2u * (first + 1u) + 1u, exp_id];
    const float gsg = gs_g[exp_id], gsu = gs_u[exp_id];
    const device half* xb = &x[0, 0]; device half* ob = &out[0, 0];
    switch (cnt) {
        case 1u: v3_nvfp4_gu_tmpl<1u>(xb, wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, gsg, gsu, ob, rts, first, lane); break;
        case 2u: v3_nvfp4_gu_tmpl<2u>(xb, wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, gsg, gsu, ob, rts, first, lane); break;
        case 3u: v3_nvfp4_gu_tmpl<3u>(xb, wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, gsg, gsu, ob, rts, first, lane); break;
        case 4u: v3_nvfp4_gu_tmpl<4u>(xb, wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, gsg, gsu, ob, rts, first, lane); break;
        case 5u: v3_nvfp4_gu_tmpl<5u>(xb, wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, gsg, gsu, ob, rts, first, lane); break;
        case 6u: v3_nvfp4_gu_tmpl<6u>(xb, wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, gsg, gsu, ob, rts, first, lane); break;
        default: v3_nvfp4_gu_tmpl<7u>(xb, wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, gsg, gsu, ob, rts, first, lane); break;
    }
"""

NVFP4_DN_V4_LUT_VERIFY_MSL = """
    const uint first = (tgid.x * 4u + sg_id) * 2u;
    const uint route = tgid.y, lane = lane_id, R = uint(n_routes);
    if (first >= 2304u || route >= R) return;
    const uint exp_id = uint(experts[route]);
    uint rts[7]; uint cnt = 0u, first_rt = 999u;
    for (uint r = 0u; r < R; ++r) {
        if (uint(experts[r]) == exp_id) {
            if (first_rt == 999u) first_rt = r;
            if (cnt < 7u) rts[cnt] = r;
            cnt++;
        }
    }
    if (cnt <= 7u && first_rt != route) return;
    if (cnt > 7u) { rts[0] = route; cnt = 1u; }
    const device int* wd0 = &w_d[0, first, exp_id];
    const device uchar* sd0 = &s_d[0, first, exp_id];
    const device int* wd1 = &w_d[0, first + 1u, exp_id];
    const device uchar* sd1 = &s_d[0, first + 1u, exp_id];
    const float gsd = gs_d[exp_id];
    const device half* hb = &h[0, 0]; device half* ob = &out[0, 0];
    switch (cnt) {
        case 1u: v3_nvfp4_down_tmpl<1u>(hb, wd0, sd0, wd1, sd1, gsd, ob, rts, first, lane); break;
        case 2u: v3_nvfp4_down_tmpl<2u>(hb, wd0, sd0, wd1, sd1, gsd, ob, rts, first, lane); break;
        case 3u: v3_nvfp4_down_tmpl<3u>(hb, wd0, sd0, wd1, sd1, gsd, ob, rts, first, lane); break;
        case 4u: v3_nvfp4_down_tmpl<4u>(hb, wd0, sd0, wd1, sd1, gsd, ob, rts, first, lane); break;
        case 5u: v3_nvfp4_down_tmpl<5u>(hb, wd0, sd0, wd1, sd1, gsd, ob, rts, first, lane); break;
        case 6u: v3_nvfp4_down_tmpl<6u>(hb, wd0, sd0, wd1, sd1, gsd, ob, rts, first, lane); break;
        default: v3_nvfp4_down_tmpl<7u>(hb, wd0, sd0, wd1, sd1, gsd, ob, rts, first, lane); break;
    }
"""

MXFP8_GU_V4_LUT_VERIFY_MSL = """
    const uint first = (tgid.x * 4u + sg_id) * 2u;
    const uint route = tgid.y, lane = lane_id, R = uint(n_routes);
    if (first >= 1152u || route >= R) return;
    const uint exp_id = uint(experts[route]);
    uint rts[7]; uint cnt = 0u, first_rt = 999u;
    for (uint r = 0u; r < R; ++r) {
        if (uint(experts[r]) == exp_id) {
            if (first_rt == 999u) first_rt = r;
            if (cnt < 7u) rts[cnt] = r;
            cnt++;
        }
    }
    if (cnt <= 7u && first_rt != route) return;
    if (cnt > 7u) { rts[0] = route; cnt = 1u; }
    const device int* wg0 = &w_gu[0, 2u * first, exp_id];
    const device uchar* sg0 = &s_gu[0, 2u * first, exp_id];
    const device int* wu0 = &w_gu[0, 2u * first + 1u, exp_id];
    const device uchar* su0 = &s_gu[0, 2u * first + 1u, exp_id];
    const device int* wg1 = &w_gu[0, 2u * (first + 1u), exp_id];
    const device uchar* sg1 = &s_gu[0, 2u * (first + 1u), exp_id];
    const device int* wu1 = &w_gu[0, 2u * (first + 1u) + 1u, exp_id];
    const device uchar* su1 = &s_gu[0, 2u * (first + 1u) + 1u, exp_id];
    const device half* xb = &x[0, 0]; device half* ob = &out[0, 0];
    switch (cnt) {
        case 1u: v3_mxfp8_gu_tmpl<1u>(xb, wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, ob, rts, first, lane); break;
        case 2u: v3_mxfp8_gu_tmpl<2u>(xb, wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, ob, rts, first, lane); break;
        case 3u: v3_mxfp8_gu_tmpl<3u>(xb, wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, ob, rts, first, lane); break;
        case 4u: v3_mxfp8_gu_tmpl<4u>(xb, wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, ob, rts, first, lane); break;
        case 5u: v3_mxfp8_gu_tmpl<5u>(xb, wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, ob, rts, first, lane); break;
        case 6u: v3_mxfp8_gu_tmpl<6u>(xb, wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, ob, rts, first, lane); break;
        default: v3_mxfp8_gu_tmpl<7u>(xb, wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, ob, rts, first, lane); break;
    }
"""

MXFP8_DN_V4_LUT_VERIFY_MSL = """
    const uint first = (tgid.x * 4u + sg_id) * 2u;
    const uint route = tgid.y, lane = lane_id, R = uint(n_routes);
    if (first >= 2304u || route >= R) return;
    const uint exp_id = uint(experts[route]);
    uint rts[7]; uint cnt = 0u, first_rt = 999u;
    for (uint r = 0u; r < R; ++r) {
        if (uint(experts[r]) == exp_id) {
            if (first_rt == 999u) first_rt = r;
            if (cnt < 7u) rts[cnt] = r;
            cnt++;
        }
    }
    if (cnt <= 7u && first_rt != route) return;
    if (cnt > 7u) { rts[0] = route; cnt = 1u; }
    const device int* wd0 = &w_d[0, first, exp_id];
    const device uchar* sd0 = &s_d[0, first, exp_id];
    const device int* wd1 = &w_d[0, first + 1u, exp_id];
    const device uchar* sd1 = &s_d[0, first + 1u, exp_id];
    const device half* hb = &h[0, 0]; device half* ob = &out[0, 0];
    switch (cnt) {
        case 1u: v3_mxfp8_down_tmpl<1u>(hb, wd0, sd0, wd1, sd1, ob, rts, first, lane); break;
        case 2u: v3_mxfp8_down_tmpl<2u>(hb, wd0, sd0, wd1, sd1, ob, rts, first, lane); break;
        case 3u: v3_mxfp8_down_tmpl<3u>(hb, wd0, sd0, wd1, sd1, ob, rts, first, lane); break;
        case 4u: v3_mxfp8_down_tmpl<4u>(hb, wd0, sd0, wd1, sd1, ob, rts, first, lane); break;
        case 5u: v3_mxfp8_down_tmpl<5u>(hb, wd0, sd0, wd1, sd1, ob, rts, first, lane); break;
        case 6u: v3_mxfp8_down_tmpl<6u>(hb, wd0, sd0, wd1, sd1, ob, rts, first, lane); break;
        default: v3_mxfp8_down_tmpl<7u>(hb, wd0, sd0, wd1, sd1, ob, rts, first, lane); break;
    }
"""

MOE_EPILOGUE_V4_MSL = """
    const uint c = tgid.x * 128u + tid;
    if (c >= 2304u) return;
    float s0 = float(state[c, 0u]), s1 = float(state[c, 1u]), s2 = float(state[c, 2u]);
    const float t0 = taps[c, 0u], t1 = taps[c, 1u], t2 = taps[c, 2u], t3 = taps[c, 3u];
    const uint L = uint(seq_len);
    for (uint i = 0u; i < L; ++i) {
        const uint base = i * 8u;
        float m = 0.0f;
        for (uint k = 0u; k < 8u; ++k) m = fma(float(down[c, base + k]), weights[k, i], m);
        const half mh = half(m);
        raw_out[c, i] = mh;
        const float xi = float(mh);
        const float acc = fma(s0, t0, fma(s1, t1, fma(s2, t2, xi * t3)));
        const float yf = float(half((float(half(acc)) + xi) * 0.4472135954999579f));
        hid_out[c, i] = half(res_in[c, i] + yf);
        s0 = s1; s1 = s2; s2 = xi;
    }
"""

def _make_q4_head_mk_v4_msl(M: int) -> str:
    return f"""
    const uint lane = lane_id, first = (tgid.x * 8u + sg_id) * 2u;
    if (first >= uint(n_out)) return;
    const bool has1 = (first + 1u) < uint(n_out);
    const uint r1 = has1 ? (first + 1u) : first;
    const device int* w0p = &w_q[0, first], *w1p = &w_q[0, r1];
    const device half* s0p = &scales[0, first], *b0p = &biases[0, first];
    const device half* s1p = &scales[0, r1], *b1p = &biases[0, r1];
    float a[{M}], b[{M}];
    #pragma unroll
    for (uint m = 0u; m < {M}u; ++m) {{ a[m] = 0.0f; b[m] = 0.0f; }}
    for (uint col = lane * 8u; col < uint(k_in); col += 256u) {{
        float4 xa[{M}], xb[{M}];
        float xs[{M}];
        #pragma unroll
        for (uint m = 0u; m < {M}u; ++m) {{
            const device half* xp = &x[0, m] + col;
            xa[m] = float4(*(const device half4*)(xp));
            xb[m] = float4(*(const device half4*)(xp + 4u));
            xs[m] = (xa[m].x+xa[m].y+xa[m].z+xa[m].w) + (xb[m].x+xb[m].y+xb[m].z+xb[m].w);
        }}
        const uint wo = col >> 3, g = col >> 6;
        uint w = as_type<uint>(w0p[wo]);
        float4 w0(float(w&15u), float((w>>4)&15u), float((w>>8)&15u), float((w>>12)&15u));
        float4 w1(float((w>>16)&15u), float((w>>20)&15u), float((w>>24)&15u), float((w>>28)&15u));
        float sc = float(s0p[g]), bi = float(b0p[g]);
        #pragma unroll
        for (uint m = 0u; m < {M}u; ++m) a[m] = fma(dot(xa[m], w0) + dot(xb[m], w1), sc, fma(xs[m], bi, a[m]));
        if (has1) {{
            w = as_type<uint>(w1p[wo]);
            w0 = float4(float(w&15u), float((w>>4)&15u), float((w>>8)&15u), float((w>>12)&15u));
            w1 = float4(float((w>>16)&15u), float((w>>20)&15u), float((w>>24)&15u), float((w>>28)&15u));
            sc = float(s1p[g]); bi = float(b1p[g]);
            #pragma unroll
            for (uint m = 0u; m < {M}u; ++m) b[m] = fma(dot(xa[m], w0) + dot(xb[m], w1), sc, fma(xs[m], bi, b[m]));
        }}
    }}
    #pragma unroll
    for (uint m = 0u; m < {M}u; ++m) {{
        float va = simd_sum(a[m]), vb = simd_sum(b[m]);
        if (lane == 0u) {{ out[first, m] = va; if (has1) out[r1, m] = vb; }}
    }}
"""

DSPARK_ATTN_V4_EXT_MSL = """
    constexpr float LOG2E = 1.4426950408889634f;
    const uint h = tgid.x, tok = tgid.y, lane = lane_id, sg = sg_id;
    if (h >= 24u) return;
    const uint kv_h = h / 3u, d0 = lane * 4u, lyr = uint(lyr_slot);
    const float4 qv = float4(*(const device half4*)(&q_blk[0, h, tok] + d0)) * (0.08838834764831845f * LOG2E);
    const int p0 = int(ctx_pos[0]), clen = p0 + int(c_len);
    const int first_k = (window > 0) ? max(0, clen - window) : 0;
    float row_max = -1e30f, row_sum = 0.0f;
    float4 acc(0.0f);
    for (int key = first_k + int(sg); key < clen; key += 4) {
        float4 kv, vv;
        if (key >= p0) {
            const uint loc = uint(key - p0);
            kv = float4(*(const device half4*)(&k_new[0, loc, kv_h] + d0));
            vv = float4(*(const device half4*)(&v_new[0, loc, kv_h] + d0));
        } else {
            const uint slot = (window > 0) ? uint(key % cap) : uint(key);
            kv = float4(*(const device half4*)(&kv_cache[0, slot, kv_h, 0u, lyr] + d0));
            vv = float4(*(const device half4*)(&kv_cache[0, slot, kv_h, 1u, lyr] + d0));
        }
        float score = simd_sum(dot(qv, kv));
        float nm = max(row_max, score);
        float al = (row_max <= -1e29f) ? 0.0f : fast::exp2(row_max - nm);
        float p  = fast::exp2(score - nm);
        row_sum = row_sum * al + p; row_max = nm;
        acc = fma(float4(p), vv, acc * al);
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

def _ref_mx4_gu_v(x: torch.Tensor, w_gu: torch.Tensor, s_gu: torch.Tensor, experts: torch.Tensor, n_routes: int) -> torch.Tensor:
    return torch.empty((n_routes, 1152), dtype=torch.float16, device=x.device)

def _ref_mx4_dn_v(h: torch.Tensor, w_d: torch.Tensor, s_d: torch.Tensor, experts: torch.Tensor, n_routes: int) -> torch.Tensor:
    return torch.empty((n_routes, 2304), dtype=torch.float16, device=h.device)

def _ref_moe_ep_v4(down: torch.Tensor, weights: torch.Tensor, res_in: torch.Tensor, state: torch.Tensor, taps: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty((seq_len, 2304), dtype=torch.float16, device=down.device), torch.empty((seq_len, 2304), dtype=torch.float16, device=down.device)

def _ref_q4_head_v4(x: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, n_out: int, k_in: int) -> torch.Tensor:
    return torch.empty((x.shape[0], n_out), dtype=torch.float32, device=x.device)

def _ref_dspark_attn_v4(q_blk: torch.Tensor, k_blk: torch.Tensor, qkv: torch.Tensor, kv_cache: torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor, ctx_pos: torch.Tensor, c_len: int, lyr_slot: int, cap: int, window: int) -> torch.Tensor:
    return torch.empty((8, 3072), dtype=torch.float16, device=q_blk.device)

K_NVFP4_GU_V4_LUT_VERIFY = TorchMetalKernel("v4_nvfp4_gu_lut_v", ["x", "w_gu", "s_gu", "gs_g", "gs_u", "experts", "n_routes"], ["out"], NVFP4_GU_V4_LUT_VERIFY_MSL, _ref_nv4_gu_v, MP, TURBO_V4_HELPER_MSL)
K_NVFP4_DN_V4_LUT_VERIFY = TorchMetalKernel("v4_nvfp4_dn_lut_v", ["h", "w_d", "s_d", "gs_d", "experts", "n_routes"], ["out"], NVFP4_DN_V4_LUT_VERIFY_MSL, _ref_nv4_dn_v, MP, TURBO_V4_HELPER_MSL)
K_MXFP8_GU_V4_LUT_VERIFY = TorchMetalKernel("v4_mxfp8_gu_lut_v", ["x", "w_gu", "s_gu", "experts", "n_routes"], ["out"], MXFP8_GU_V4_LUT_VERIFY_MSL, _ref_mx4_gu_v, MP, TURBO_V4_HELPER_MSL)
K_MXFP8_DN_V4_LUT_VERIFY = TorchMetalKernel("v4_mxfp8_dn_lut_v", ["h", "w_d", "s_d", "experts", "n_routes"], ["out"], MXFP8_DN_V4_LUT_VERIFY_MSL, _ref_mx4_dn_v, MP, TURBO_V4_HELPER_MSL)
K_MOE_EPILOGUE_V4 = TorchMetalKernel("v4_moe_epilogue", ["down", "weights", "res_in", "state", "taps", "seq_len"], ["hid_out", "raw_out"], MOE_EPILOGUE_V4_MSL, _ref_moe_ep_v4, MP, TURBO_V4_HELPER_MSL)
K_Q4_HEAD_M2_V4 = TorchMetalKernel("v4_q4_head_m2", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q4_head_mk_v4_msl(2), _ref_q4_head_v4, MP, TURBO_V4_HELPER_MSL)
K_Q4_HEAD_M3_V4 = TorchMetalKernel("v4_q4_head_m3", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q4_head_mk_v4_msl(3), _ref_q4_head_v4, MP, TURBO_V4_HELPER_MSL)
K_Q4_HEAD_M4_V4 = TorchMetalKernel("v4_q4_head_m4", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q4_head_mk_v4_msl(4), _ref_q4_head_v4, MP, TURBO_V4_HELPER_MSL)
K_Q4_HEAD_M6_V4 = TorchMetalKernel("v4_q4_head_m6", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q4_head_mk_v4_msl(6), _ref_q4_head_v4, MP, TURBO_V4_HELPER_MSL)
K_DSPARK_ATTN_V4_EXT = TorchMetalKernel("v4_dspark_attn_ext", ["q_blk", "k_blk", "qkv", "kv_cache", "k_new", "v_new", "ctx_pos", "c_len", "lyr_slot", "cap", "window"], ["out"], DSPARK_ATTN_V4_EXT_MSL, _ref_dspark_attn_v4, MP, TURBO_V4_HELPER_MSL)

# 6. Turbo V4.1 Weight-Shared Batched Q8 Linear & Softcapped LM Head (`M = 3, 4, 5, 7`, tg=256, Outputs=2!)
#    Reads Q8 weights ONCE from DRAM and dots against all M L1-resident tokens -> 3x-7x less Q8 bandwidth!
def _make_q8_lin_mk_v4_msl(M: int, softcap_f32: bool = False) -> str:
    store = (
        "out[first, m] = metal::precise::tanh(va / 30.0f) * 30.0f; if (has1) out[r1, m] = metal::precise::tanh(vb / 30.0f) * 30.0f;"
        if softcap_f32
        else "out[first, m] = half(va); if (has1) out[r1, m] = half(vb);"
    )
    return f"""
    const uint lane = lane_id, first = (tgid.x * 8u + sg_id) * 2u;
    if (first >= uint(n_out)) return;
    const bool has1 = (first + 1u) < uint(n_out);
    const uint r1 = has1 ? (first + 1u) : first;
    const device int* w0p = &w_q[0, first], *w1p = &w_q[0, r1];
    const device half* s0p = &scales[0, first], *b0p = &biases[0, first];
    const device half* s1p = &scales[0, r1], *b1p = &biases[0, r1];
    float a[{M}], b[{M}];
    #pragma unroll
    for (uint m = 0u; m < {M}u; ++m) {{ a[m] = 0.0f; b[m] = 0.0f; }}
    for (uint col = lane * 8u; col < uint(k_in); col += 256u) {{
        const uint wo = col >> 2, g = col >> 6;
        uint2 u0 = *(const device uint2*)(w0p + wo);
        float4 q0(float(u0.x&255u), float((u0.x>>8)&255u), float((u0.x>>16)&255u), float((u0.x>>24)&255u));
        float4 q1(float(u0.y&255u), float((u0.y>>8)&255u), float((u0.y>>16)&255u), float((u0.y>>24)&255u));
        float sc0 = float(s0p[g]), bi0 = float(b0p[g]);
        float4 r0, r1v; float sc1 = 0.0f, bi1 = 0.0f;
        if (has1) {{
            uint2 u1 = *(const device uint2*)(w1p + wo);
            r0 = float4(float(u1.x&255u), float((u1.x>>8)&255u), float((u1.x>>16)&255u), float((u1.x>>24)&255u));
            r1v = float4(float(u1.y&255u), float((u1.y>>8)&255u), float((u1.y>>16)&255u), float((u1.y>>24)&255u));
            sc1 = float(s1p[g]); bi1 = float(b1p[g]);
        }}
        #pragma unroll
        for (uint m = 0u; m < {M}u; ++m) {{
            const device half* xp = &x[0, m] + col;
            float4 x0 = float4(*(const device half4*)(xp));
            float4 x1 = float4(*(const device half4*)(xp + 4u));
            float xs = (x0.x+x0.y+x0.z+x0.w) + (x1.x+x1.y+x1.z+x1.w);
            a[m] = fma(dot(x0, q0) + dot(x1, q1), sc0, fma(xs, bi0, a[m]));
            if (has1) b[m] = fma(dot(x0, r0) + dot(x1, r1v), sc1, fma(xs, bi1, b[m]));
        }}
    }}
    #pragma unroll
    for (uint m = 0u; m < {M}u; ++m) {{
        float va = simd_sum(a[m]), vb = simd_sum(b[m]);
        if (lane == 0u) {{ {store} }}
    }}
"""

# 7. Fused Sinks F16 GEMV (replaces MPSGraph torch.matmul(q_in, sink_w.T), 3 TGs x 256 threads = 24 heads!)
SINKS_F16_V4_MSL = """
    const uint h = tgid.x * 8u + sg_id, tok = tgid.y, lane = lane_id;
    if (h >= 24u) return;
    const device half* xp = &x[0, tok];
    const device half* wp = &w[0, h];
    float acc = 0.0f;
    for (uint col = lane * 8u; col < 2304u; col += 256u) {
        float4 x0 = float4(*(const device half4*)(xp + col));
        float4 x1 = float4(*(const device half4*)(xp + col + 4u));
        float4 w0 = float4(*(const device half4*)(wp + col));
        float4 w1 = float4(*(const device half4*)(wp + col + 4u));
        acc += dot(x0, w0) + dot(x1, w1);
    }
    float v = simd_sum(acc);
    if (lane == 0u) out[h, tok] = half(v);
"""

# 8. Fused FP32 Router GEMV + Top-8 + FP16 Cast (replaces MPSGraph matmul + .to(f16) + K_ROUTER_TOP8 in 1 TG!)
FUSED_ROUTER_TOP8_V4_MSL = """
    const uint tok = tgid.y, lane = lane_id, sg = sg_id;
    threadgroup float sh_x[2304];
    threadgroup float sh_sc[128];
    threadgroup float sh_bi[128];
    const device float* xp = &x[0, tok];
    for (uint c = tid; c < 2304u; c += 256u) {
        float v = xp[c];
        sh_x[c] = v;
        x_f16[c, tok] = half(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint e_base = sg * 16u;
    for (uint j = 0u; j < 16u; ++j) {
        const uint e = e_base + j;
        const device float* wp = &router_w[0, e];
        float acc = 0.0f;
        for (uint col = lane * 4u; col < 2304u; col += 128u) {
            float4 xv(sh_x[col], sh_x[col+1u], sh_x[col+2u], sh_x[col+3u]);
            float4 wv = *(const device float4*)(wp + col);
            acc += dot(xv, wv);
        }
        float logit = simd_sum(acc);
        if (lane == 0u) {
            float s = 1.0f / (1.0f + metal::precise::exp(-logit));
            sh_sc[e] = s;
            sh_bi[e] = s + router_bias[e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float sc[4], bi[4];
        for (uint j = 0u; j < 4u; ++j) {
            uint e = lane * 4u + j;
            sc[j] = sh_sc[e];
            bi[j] = sh_bi[e];
        }
        float w_sum = 0.0f, sel_s[8];
        uint sel_e[8];
        for (uint k = 0u; k < 8u; ++k) {
            float best_b = -1e30f; uint best_j = 0u;
            for (uint j = 0u; j < 4u; ++j) {
                if (bi[j] > best_b) { best_b = bi[j]; best_j = j; }
            }
            float gmax = simd_max(best_b);
            uint cand = (best_b == gmax) ? (lane * 4u + best_j) : 999u;
            uint win = simd_min(cand);
            float win_s = simd_broadcast(sc[best_j], win >> 2);
            if ((win >> 2) == lane) bi[win & 3u] = -1e30f;
            sel_e[k] = win; sel_s[k] = win_s; w_sum += win_s;
        }
        if (lane < 8u) {
            rt[lane, tok] = float(sel_e[lane]);
            rt[8u + lane, tok] = (sel_s[lane] / (w_sum + 1e-20f)) * 8.0f;
        }
    }
"""

# 9. Stateless KV ShortConv+Prep Pair & Attention Epilogue (no redundant st_out writes!)
KV_SCONV_PREP_PAIR_V4_MSL = """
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
"""

ATTN_EPILOGUE_V4_MSL = """
    const uint c = tgid.x * 128u + tid;
    if (c >= 2304u) return;
    float s0 = float(state[c, 0u]), s1 = float(state[c, 1u]), s2 = float(state[c, 2u]);
    const float t0 = taps[c, 0u], t1 = taps[c, 1u], t2 = taps[c, 2u], t3 = taps[c, 3u];
    const uint L = uint(seq_len);
    const bool reset = (reset_res != 0);
    for (uint i = 0u; i < L; ++i) {
        const float xi = float(attn_out[c, i]);
        const float acc = fma(s0, t0, fma(s1, t1, fma(s2, t2, xi * t3)));
        const float yf = float(half((float(half(acc)) + xi) * 0.4472135954999579f));
        res_out[c, i] = reset ? yf : (float(hidden[c, i]) + yf);
        s0 = s1; s1 = s2; s2 = xi;
    }
"""

def _ref_q8_head_v4(x: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, n_out: int, k_in: int) -> torch.Tensor:
    return torch.empty((x.shape[0], n_out), dtype=torch.float32, device=x.device)

def _ref_sinks_v4(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return torch.empty((x.shape[0], 24), dtype=torch.float16, device=x.device)

def _ref_fused_router_v4(x: torch.Tensor, router_w: torch.Tensor, router_bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty((x.shape[0], 16), dtype=torch.float32, device=x.device), torch.empty((x.shape[0], 2304), dtype=torch.float16, device=x.device)

def _ref_kv_sconv_v4(k_raw: torch.Tensor, v_raw: torch.Tensor, k_st: torch.Tensor, v_st: torch.Tensor, k_taps: torch.Tensor, v_taps: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty((8, seq_len, 128), dtype=torch.float16, device=k_raw.device), torch.empty((8, seq_len, 128), dtype=torch.float16, device=k_raw.device)

def _ref_attn_ep_v4(attn_out: torch.Tensor, hidden: torch.Tensor, state: torch.Tensor, taps: torch.Tensor, seq_len: int, reset_res: int) -> torch.Tensor:
    return torch.empty((seq_len, 2304), dtype=torch.float32, device=attn_out.device)

K_Q8_LIN_V4_M3 = TorchMetalKernel("v4_q8_lin_m3", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_lin_mk_v4_msl(3, False), _ref_q8_v4, MP, TURBO_V4_HELPER_MSL)
K_Q8_LIN_V4_M4 = TorchMetalKernel("v4_q8_lin_m4", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_lin_mk_v4_msl(4, False), _ref_q8_v4, MP, TURBO_V4_HELPER_MSL)
K_Q8_LIN_V4_M5 = TorchMetalKernel("v4_q8_lin_m5", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_lin_mk_v4_msl(5, False), _ref_q8_v4, MP, TURBO_V4_HELPER_MSL)
K_Q8_LIN_V4_M7 = TorchMetalKernel("v4_q8_lin_m7", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_lin_mk_v4_msl(7, False), _ref_q8_v4, MP, TURBO_V4_HELPER_MSL)

K_Q8_HEAD_V4_M3 = TorchMetalKernel("v4_q8_head_m3", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_lin_mk_v4_msl(3, True), _ref_q8_head_v4, MP, TURBO_V4_HELPER_MSL)
K_Q8_HEAD_V4_M4 = TorchMetalKernel("v4_q8_head_m4", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_lin_mk_v4_msl(4, True), _ref_q8_head_v4, MP, TURBO_V4_HELPER_MSL)
K_Q8_HEAD_V4_M5 = TorchMetalKernel("v4_q8_head_m5", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_lin_mk_v4_msl(5, True), _ref_q8_head_v4, MP, TURBO_V4_HELPER_MSL)
K_Q8_HEAD_V4_M7 = TorchMetalKernel("v4_q8_head_m7", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_lin_mk_v4_msl(7, True), _ref_q8_head_v4, MP, TURBO_V4_HELPER_MSL)

K_SINKS_F16_V4 = TorchMetalKernel("v4_sinks_f16", ["x", "w"], ["out"], SINKS_F16_V4_MSL, _ref_sinks_v4, MP, TURBO_V4_HELPER_MSL)
K_FUSED_ROUTER_TOP8_V4 = TorchMetalKernel("v4_fused_router", ["x", "router_w", "router_bias"], ["rt", "x_f16"], FUSED_ROUTER_TOP8_V4_MSL, _ref_fused_router_v4, MP, TURBO_V4_HELPER_MSL)
K_KV_SCONV_PREP_PAIR_V4 = TorchMetalKernel("v4_kv_sconv_prep", ["k_raw", "v_raw", "k_st", "v_st", "k_taps", "v_taps", "seq_len"], ["k_new", "v_new"], KV_SCONV_PREP_PAIR_V4_MSL, _ref_kv_sconv_v4, MP, TURBO_V4_HELPER_MSL)
K_ATTN_EPILOGUE_V4 = TorchMetalKernel("v4_attn_epilogue", ["attn_out", "hidden", "state", "taps", "seq_len", "reset_res"], ["res_out"], ATTN_EPILOGUE_V4_MSL, _ref_attn_ep_v4, MP, TURBO_V4_HELPER_MSL)

# 10. Turbo V4.3 ZERO-SPILL `uint64` simd_or + max `tmpl<3>` parallel chunking (`L=4,5,7,8`, R<=64!)
#     Eliminates catastrophic `tmpl<7>` register spill that made L=4/5/7 1.4x-2.0x slower than L=3!
NVFP4_GU_V43_ZSPILL_MSL = """
    const uint first = (tgid.x * 4u + sg_id) * 2u;
    const uint route = tgid.y, lane = lane_id, R = uint(n_routes);
    if (first >= 1152u || route >= R) return;
    const uint exp_id = uint(experts[route]);
    const uint m_lo = simd_or((lane < R && uint(experts[lane]) == exp_id) ? (1u << lane) : 0u);
    const uint m_hi = simd_or(((lane + 32u) < R && uint(experts[lane + 32u]) == exp_id) ? (1u << lane) : 0u);
    const ulong mask = (ulong(m_hi) << 32) | ulong(m_lo);
    const uint my_idx = uint(popcount(mask & ((1ul << route) - 1ul)));
    if ((my_idx % 3u) != 0u) return;
    ulong rem = mask >> route;
    uint rts[3]; uint cnt = 0u;
    while (rem != 0ul && cnt < 3u) {
        uint tz = uint(ctz(rem));
        rts[cnt++] = route + tz;
        rem &= rem - 1ul;
    }
    const uint g0 = 2u * first;
    const device int* wg0 = &w_gu[0, g0, exp_id];      const device uchar* sg0 = &s_gu[0, g0, exp_id];
    const device int* wu0 = &w_gu[0, g0 + 1u, exp_id]; const device uchar* su0 = &s_gu[0, g0 + 1u, exp_id];
    const device int* wg1 = &w_gu[0, g0 + 2u, exp_id]; const device uchar* sg1 = &s_gu[0, g0 + 2u, exp_id];
    const device int* wu1 = &w_gu[0, g0 + 3u, exp_id]; const device uchar* su1 = &s_gu[0, g0 + 3u, exp_id];
    const float gsg = gs_g[exp_id], gsu = gs_u[exp_id];
    switch (cnt) {
        case 1u: v3_nvfp4_gu_tmpl<1u>(&x[0,0], wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, gsg, gsu, &out[0,0], rts, first, lane); break;
        case 2u: v3_nvfp4_gu_tmpl<2u>(&x[0,0], wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, gsg, gsu, &out[0,0], rts, first, lane); break;
        default: v3_nvfp4_gu_tmpl<3u>(&x[0,0], wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, gsg, gsu, &out[0,0], rts, first, lane); break;
    }
"""

NVFP4_DN_V43_ZSPILL_MSL = """
    const uint first = (tgid.x * 4u + sg_id) * 2u;
    const uint route = tgid.y, lane = lane_id, R = uint(n_routes);
    if (first >= 2304u || route >= R) return;
    const uint exp_id = uint(experts[route]);
    const uint m_lo = simd_or((lane < R && uint(experts[lane]) == exp_id) ? (1u << lane) : 0u);
    const uint m_hi = simd_or(((lane + 32u) < R && uint(experts[lane + 32u]) == exp_id) ? (1u << lane) : 0u);
    const ulong mask = (ulong(m_hi) << 32) | ulong(m_lo);
    const uint my_idx = uint(popcount(mask & ((1ul << route) - 1ul)));
    if ((my_idx % 3u) != 0u) return;
    ulong rem = mask >> route;
    uint rts[3]; uint cnt = 0u;
    while (rem != 0ul && cnt < 3u) {
        uint tz = uint(ctz(rem));
        rts[cnt++] = route + tz;
        rem &= rem - 1ul;
    }
    const device int* wd0 = &w_d[0, first, exp_id];      const device uchar* sd0 = &s_d[0, first, exp_id];
    const device int* wd1 = &w_d[0, first + 1u, exp_id]; const device uchar* sd1 = &s_d[0, first + 1u, exp_id];
    const float gsd = gs_d[exp_id];
    switch (cnt) {
        case 1u: v3_nvfp4_down_tmpl<1u>(&h[0,0], wd0, sd0, wd1, sd1, gsd, &out[0,0], rts, first, lane); break;
        case 2u: v3_nvfp4_down_tmpl<2u>(&h[0,0], wd0, sd0, wd1, sd1, gsd, &out[0,0], rts, first, lane); break;
        default: v3_nvfp4_down_tmpl<3u>(&h[0,0], wd0, sd0, wd1, sd1, gsd, &out[0,0], rts, first, lane); break;
    }
"""

MXFP8_GU_V43_ZSPILL_MSL = """
    const uint first = (tgid.x * 4u + sg_id) * 2u;
    const uint route = tgid.y, lane = lane_id, R = uint(n_routes);
    if (first >= 1152u || route >= R) return;
    const uint exp_id = uint(experts[route]);
    const uint m_lo = simd_or((lane < R && uint(experts[lane]) == exp_id) ? (1u << lane) : 0u);
    const uint m_hi = simd_or(((lane + 32u) < R && uint(experts[lane + 32u]) == exp_id) ? (1u << lane) : 0u);
    const ulong mask = (ulong(m_hi) << 32) | ulong(m_lo);
    const uint my_idx = uint(popcount(mask & ((1ul << route) - 1ul)));
    if ((my_idx % 3u) != 0u) return;
    ulong rem = mask >> route;
    uint rts[3]; uint cnt = 0u;
    while (rem != 0ul && cnt < 3u) {
        uint tz = uint(ctz(rem));
        rts[cnt++] = route + tz;
        rem &= rem - 1ul;
    }
    const uint g0 = 2u * first;
    const device int* wg0 = &w_gu[0, g0, exp_id];      const device uchar* sg0 = &s_gu[0, g0, exp_id];
    const device int* wu0 = &w_gu[0, g0 + 1u, exp_id]; const device uchar* su0 = &s_gu[0, g0 + 1u, exp_id];
    const device int* wg1 = &w_gu[0, g0 + 2u, exp_id]; const device uchar* sg1 = &s_gu[0, g0 + 2u, exp_id];
    const device int* wu1 = &w_gu[0, g0 + 3u, exp_id]; const device uchar* su1 = &s_gu[0, g0 + 3u, exp_id];
    switch (cnt) {
        case 1u: v3_mxfp8_gu_tmpl<1u>(&x[0,0], wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, &out[0,0], rts, first, lane); break;
        case 2u: v3_mxfp8_gu_tmpl<2u>(&x[0,0], wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, &out[0,0], rts, first, lane); break;
        default: v3_mxfp8_gu_tmpl<3u>(&x[0,0], wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, &out[0,0], rts, first, lane); break;
    }
"""

MXFP8_DN_V43_ZSPILL_MSL = """
    const uint first = (tgid.x * 4u + sg_id) * 2u;
    const uint route = tgid.y, lane = lane_id, R = uint(n_routes);
    if (first >= 2304u || route >= R) return;
    const uint exp_id = uint(experts[route]);
    const uint m_lo = simd_or((lane < R && uint(experts[lane]) == exp_id) ? (1u << lane) : 0u);
    const uint m_hi = simd_or(((lane + 32u) < R && uint(experts[lane + 32u]) == exp_id) ? (1u << lane) : 0u);
    const ulong mask = (ulong(m_hi) << 32) | ulong(m_lo);
    const uint my_idx = uint(popcount(mask & ((1ul << route) - 1ul)));
    if ((my_idx % 3u) != 0u) return;
    ulong rem = mask >> route;
    uint rts[3]; uint cnt = 0u;
    while (rem != 0ul && cnt < 3u) {
        uint tz = uint(ctz(rem));
        rts[cnt++] = route + tz;
        rem &= rem - 1ul;
    }
    const device int* wd0 = &w_d[0, first, exp_id];      const device uchar* sd0 = &s_d[0, first, exp_id];
    const device int* wd1 = &w_d[0, first + 1u, exp_id]; const device uchar* sd1 = &s_d[0, first + 1u, exp_id];
    switch (cnt) {
        case 1u: v3_mxfp8_down_tmpl<1u>(&h[0,0], wd0, sd0, wd1, sd1, &out[0,0], rts, first, lane); break;
        case 2u: v3_mxfp8_down_tmpl<2u>(&h[0,0], wd0, sd0, wd1, sd1, &out[0,0], rts, first, lane); break;
        default: v3_mxfp8_down_tmpl<3u>(&h[0,0], wd0, sd0, wd1, sd1, &out[0,0], rts, first, lane); break;
    }
"""

# 11. Pointer-Vectorized Q8 Linear `tg=128` (`M = 1, 3, 4, 5, 7, 8`) + Head `M=8` (40-core optimal occupancy!)
def _make_q8_lin_v43_tg128_msl(M: int, softcap_f32: bool = False) -> str:
    store = (
        "out[first, m] = metal::precise::tanh(va / 30.0f) * 30.0f; if (has1) out[r1, m] = metal::precise::tanh(vb / 30.0f) * 30.0f;"
        if softcap_f32
        else "out[first, m] = half(va); if (has1) out[r1, m] = half(vb);"
    )
    return f"""
    const uint lane = lane_id, first = (tgid.x * 4u + sg_id) * 2u;
    if (first >= uint(n_out)) return;
    const bool has1 = (first + 1u) < uint(n_out);
    const uint r1 = has1 ? (first + 1u) : first;
    const device int* w0p = &w_q[0, first], *w1p = &w_q[0, r1];
    const device half* s0p = &scales[0, first], *b0p = &biases[0, first];
    const device half* s1p = &scales[0, r1], *b1p = &biases[0, r1];
    float a[{M}], b[{M}];
    #pragma unroll
    for (uint m = 0u; m < {M}u; ++m) {{ a[m] = 0.0f; b[m] = 0.0f; }}
    for (uint col = lane * 8u; col < uint(k_in); col += 256u) {{
        const uint wo = col >> 2, g = col >> 6;
        uint2 u0 = *(const device uint2*)(w0p + wo);
        float4 q0(float(u0.x&255u), float((u0.x>>8)&255u), float((u0.x>>16)&255u), float((u0.x>>24)&255u));
        float4 q1(float(u0.y&255u), float((u0.y>>8)&255u), float((u0.y>>16)&255u), float((u0.y>>24)&255u));
        float sc0 = float(s0p[g]), bi0 = float(b0p[g]);
        float4 r0, r1v; float sc1 = 0.0f, bi1 = 0.0f;
        if (has1) {{
            uint2 u1 = *(const device uint2*)(w1p + wo);
            r0 = float4(float(u1.x&255u), float((u1.x>>8)&255u), float((u1.x>>16)&255u), float((u1.x>>24)&255u));
            r1v = float4(float(u1.y&255u), float((u1.y>>8)&255u), float((u1.y>>16)&255u), float((u1.y>>24)&255u));
            sc1 = float(s1p[g]); bi1 = float(b1p[g]);
        }}
        #pragma unroll
        for (uint m = 0u; m < {M}u; ++m) {{
            const device half* xp = &x[0, m] + col;
            float4 x0 = float4(*(const device half4*)(xp));
            float4 x1 = float4(*(const device half4*)(xp + 4u));
            float xs = (x0.x+x0.y+x0.z+x0.w) + (x1.x+x1.y+x1.z+x1.w);
            a[m] = fma(dot(x0, q0) + dot(x1, q1), sc0, fma(xs, bi0, a[m]));
            if (has1) b[m] = fma(dot(x0, r0) + dot(x1, r1v), sc1, fma(xs, bi1, b[m]));
        }}
    }}
    #pragma unroll
    for (uint m = 0u; m < {M}u; ++m) {{
        float va = simd_sum(a[m]), vb = simd_sum(b[m]);
        if (lane == 0u) {{ {store} }}
    }}
"""

K_NVFP4_GU_V43_ZSPILL = TorchMetalKernel("v43_nvfp4_gu_zsp", ["x", "w_gu", "s_gu", "gs_g", "gs_u", "experts", "n_routes"], ["out"], NVFP4_GU_V43_ZSPILL_MSL, _ref_nv4_gu_v, MP, TURBO_V4_HELPER_MSL)
K_NVFP4_DN_V43_ZSPILL = TorchMetalKernel("v43_nvfp4_dn_zsp", ["h", "w_d", "s_d", "gs_d", "experts", "n_routes"], ["out"], NVFP4_DN_V43_ZSPILL_MSL, _ref_nv4_dn_v, MP, TURBO_V4_HELPER_MSL)
K_MXFP8_GU_V43_ZSPILL = TorchMetalKernel("v43_mxfp8_gu_zsp", ["x", "w_gu", "s_gu", "experts", "n_routes"], ["out"], MXFP8_GU_V43_ZSPILL_MSL, _ref_mx4_gu_v, MP, TURBO_V4_HELPER_MSL)
K_MXFP8_DN_V43_ZSPILL = TorchMetalKernel("v43_mxfp8_dn_zsp", ["h", "w_d", "s_d", "experts", "n_routes"], ["out"], MXFP8_DN_V43_ZSPILL_MSL, _ref_mx4_dn_v, MP, TURBO_V4_HELPER_MSL)

K_Q8_LIN_V43_M1 = TorchMetalKernel("v43_q8_lin_m1", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_lin_v43_tg128_msl(1, False), _ref_q8_v4, MP, TURBO_V4_HELPER_MSL)
K_Q8_LIN_V43_M3 = TorchMetalKernel("v43_q8_lin_m3", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_lin_v43_tg128_msl(3, False), _ref_q8_v4, MP, TURBO_V4_HELPER_MSL)
K_Q8_LIN_V43_M4 = TorchMetalKernel("v43_q8_lin_m4", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_lin_v43_tg128_msl(4, False), _ref_q8_v4, MP, TURBO_V4_HELPER_MSL)
K_Q8_LIN_V43_M5 = TorchMetalKernel("v43_q8_lin_m5", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_lin_v43_tg128_msl(5, False), _ref_q8_v4, MP, TURBO_V4_HELPER_MSL)
K_Q8_LIN_V43_M7 = TorchMetalKernel("v43_q8_lin_m7", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_lin_v43_tg128_msl(7, False), _ref_q8_v4, MP, TURBO_V4_HELPER_MSL)
K_Q8_LIN_V43_M8 = TorchMetalKernel("v43_q8_lin_m8", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_lin_v43_tg128_msl(8, False), _ref_q8_v4, MP, TURBO_V4_HELPER_MSL)

K_Q8_HEAD_V43_M3 = TorchMetalKernel("v43_q8_head_m3", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_lin_v43_tg128_msl(3, True), _ref_q8_head_v4, MP, TURBO_V4_HELPER_MSL)
K_Q8_HEAD_V43_M4 = TorchMetalKernel("v43_q8_head_m4", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_lin_v43_tg128_msl(4, True), _ref_q8_head_v4, MP, TURBO_V4_HELPER_MSL)
K_Q8_HEAD_V43_M5 = TorchMetalKernel("v43_q8_head_m5", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_lin_v43_tg128_msl(5, True), _ref_q8_head_v4, MP, TURBO_V4_HELPER_MSL)
K_Q8_HEAD_V43_M7 = TorchMetalKernel("v43_q8_head_m7", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_lin_v43_tg128_msl(7, True), _ref_q8_head_v4, MP, TURBO_V4_HELPER_MSL)
K_Q8_HEAD_V43_M8 = TorchMetalKernel("v43_q8_head_m8", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_lin_v43_tg128_msl(8, True), _ref_q8_head_v4, MP, TURBO_V4_HELPER_MSL)
K_Q4_HEAD_M7_V4 = TorchMetalKernel("v4_q4_head_m7", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q4_head_mk_v4_msl(7), _ref_q4_head_v4, MP, TURBO_V4_HELPER_MSL)

ALL_TURBO_V4_KERNELS = ALL_TURBO_V4_KERNELS + [
    K_NVFP4_GU_V4_LUT_VERIFY, K_NVFP4_DN_V4_LUT_VERIFY,
    K_MXFP8_GU_V4_LUT_VERIFY, K_MXFP8_DN_V4_LUT_VERIFY,
    K_MOE_EPILOGUE_V4,
    K_Q4_HEAD_M2_V4, K_Q4_HEAD_M3_V4, K_Q4_HEAD_M4_V4, K_Q4_HEAD_M6_V4, K_Q4_HEAD_M7_V4,
    K_DSPARK_ATTN_V4_EXT,
    K_Q8_LIN_V4_M3, K_Q8_LIN_V4_M4, K_Q8_LIN_V4_M5, K_Q8_LIN_V4_M7,
    K_Q8_HEAD_V4_M3, K_Q8_HEAD_V4_M4, K_Q8_HEAD_V4_M5, K_Q8_HEAD_V4_M7,
    K_SINKS_F16_V4, K_FUSED_ROUTER_TOP8_V4,
    K_KV_SCONV_PREP_PAIR_V4, K_ATTN_EPILOGUE_V4,
    K_NVFP4_GU_V43_ZSPILL, K_NVFP4_DN_V43_ZSPILL,
    K_MXFP8_GU_V43_ZSPILL, K_MXFP8_DN_V43_ZSPILL,
    K_Q8_LIN_V43_M1, K_Q8_LIN_V43_M3, K_Q8_LIN_V43_M4, K_Q8_LIN_V43_M5, K_Q8_LIN_V43_M7, K_Q8_LIN_V43_M8,
    K_Q8_HEAD_V43_M3, K_Q8_HEAD_V43_M4, K_Q8_HEAD_V43_M5, K_Q8_HEAD_V43_M7, K_Q8_HEAD_V43_M8,
]


# ===========================================================================
# 12. Turbo V4.4: Hardware `simdgroup_half8x8` MMA Q8 Linear & Softcap Head (`M=8, M=16`)
#     + Zero-Spill `1R` Scalar `M=8` + Expert-Grouped `max-tmpl<3>` MoE (`L=16`, `n_routes=128`)
# ===========================================================================
def _make_q8_mma_v44_msl(M: int, softcap_f32: bool = False) -> str:
    m_tiles = M // 8
    m_threads = M * 4
    store_expr = (
        "out[gn, c_tok] = metal::precise::tanh(v / 30.0f) * 30.0f;"
        if softcap_f32
        else "out[gn, c_tok] = half(v);"
    )
    return f"""
    const uint n0 = tgid.x * 32u, N = uint(n_out), K = uint(k_in);
    if (n0 >= N) return;
    constexpr uint LDA = 40u, LDB = 40u;
    threadgroup half As[{M}u * LDA];
    threadgroup half Bs[32u * LDB];
    threadgroup float Cs[{M}u * 32u];
    simdgroup_float8x8 acc[{m_tiles}];
    #pragma unroll
    for (uint mt = 0u; mt < {m_tiles}u; ++mt) acc[mt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint b_n = tid >> 2, b_k = (tid & 3u) * 8u;
    const uint n_glb = min(n0 + b_n, N - 1u);
    const device int*  w_row = &w_q[0, n_glb];
    const device half* s_row = &scales[0, n_glb];
    const device half* b_row = &biases[0, n_glb];
    const uint a_row = tid >> 2, a_col = (tid & 3u) * 8u;
    const device half* x_row = (tid < {m_threads}u) ? &x[0, a_row] : &x[0, 0];

    for (uint k0 = 0u; k0 < K; k0 += 32u) {{
        if (tid < {m_threads}u) {{
            const half4 xa = *(const device half4*)(x_row + k0 + a_col);
            const half4 xb = *(const device half4*)(x_row + k0 + a_col + 4u);
            As[a_row * LDA + a_col + 0u] = xa.x; As[a_row * LDA + a_col + 1u] = xa.y;
            As[a_row * LDA + a_col + 2u] = xa.z; As[a_row * LDA + a_col + 3u] = xa.w;
            As[a_row * LDA + a_col + 4u] = xb.x; As[a_row * LDA + a_col + 5u] = xb.y;
            As[a_row * LDA + a_col + 6u] = xb.z; As[a_row * LDA + a_col + 7u] = xb.w;
        }}
        const uint gk = (k0 + b_k) >> 6;
        const float sc = float(s_row[gk]), bi = float(b_row[gk]);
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

        for (uint ks = 0u; ks < 32u; ks += 8u) {{
            simdgroup_half8x8 bf;
            simdgroup_load(bf, Bs + ks * LDB + sg_id * 8u, LDB);
            #pragma unroll
            for (uint mt = 0u; mt < {m_tiles}u; ++mt) {{
                simdgroup_half8x8 af;
                simdgroup_load(af, As + (mt * 8u) * LDA + ks, LDA);
                simdgroup_multiply_accumulate(acc[mt], af, bf, acc[mt]);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    #pragma unroll
    for (uint mt = 0u; mt < {m_tiles}u; ++mt) {{
        simdgroup_store(acc[mt], Cs + (mt * 8u) * 32u + sg_id * 8u, 32u);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < {m_threads}u) {{
        const uint c_tok = tid >> 2, c_n0 = (tid & 3u) * 8u;
        for (uint j = 0u; j < 8u; ++j) {{
            const uint gn = n0 + c_n0 + j;
            if (gn < N) {{
                float v = Cs[c_tok * 32u + c_n0 + j];
                {store_expr}
            }}
        }}
    }}
"""


def _make_q8_1r_v44_msl(M: int, softcap_f32: bool = False) -> str:
    store = (
        "out[row, m] = metal::precise::tanh(va / 30.0f) * 30.0f;"
        if softcap_f32
        else "out[row, m] = half(va);"
    )
    return f"""
    const uint lane = lane_id, row = tgid.x * 4u + sg_id;
    if (row >= uint(n_out)) return;
    const device int* wp = &w_q[0, row];
    const device half* sp = &scales[0, row], *bp = &biases[0, row];
    float a[{M}];
    #pragma unroll
    for (uint m = 0u; m < {M}u; ++m) a[m] = 0.0f;
    for (uint col = lane * 8u; col < uint(k_in); col += 256u) {{
        const uint wo = col >> 2, g = col >> 6;
        uint2 u0 = *(const device uint2*)(wp + wo);
        float4 q0(float(u0.x&255u), float((u0.x>>8)&255u), float((u0.x>>16)&255u), float((u0.x>>24)&255u));
        float4 q1(float(u0.y&255u), float((u0.y>>8)&255u), float((u0.y>>16)&255u), float((u0.y>>24)&255u));
        float sc = float(sp[g]), bi = float(bp[g]);
        #pragma unroll
        for (uint m = 0u; m < {M}u; ++m) {{
            const device half* xp = &x[0, m] + col;
            float4 x0 = float4(*(const device half4*)(xp));
            float4 x1 = float4(*(const device half4*)(xp + 4u));
            float xs = (x0.x+x0.y+x0.z+x0.w) + (x1.x+x1.y+x1.z+x1.w);
            a[m] = fma(dot(x0, q0) + dot(x1, q1), sc, fma(xs, bi, a[m]));
        }}
    }}
    #pragma unroll
    for (uint m = 0u; m < {M}u; ++m) {{
        float va = simd_sum(a[m]);
        if (lane == 0u) {{ {store} }}
    }}
"""


def _make_q8_1r_m8_v44_msl(softcap_f32: bool = False) -> str:
    return _make_q8_1r_v44_msl(8, softcap_f32)


NVFP4_GU_V44_GRP16_MSL = """
    const uint expert = tgid.y, lane = lane_id, first = (tgid.x * 4u + sg_id) * 2u;
    if (first >= 1152u) return;
    const uint R = uint(n_routes);
    uint rlist[32]; uint total = 0u;
    for (uint base = 0u; base < R; base += 32u) {
        uint idx = base + lane;
        uint m = simd_or((idx < R && uint(experts[idx]) == expert) ? (1u << lane) : 0u);
        while (m && total < 32u) { rlist[total++] = base + ctz(m); m &= m - 1u; }
    }
    if (total == 0u) return;
    const uint g0 = 2u * first;
    const device int* wg0 = &w_gu[0, g0, expert];      const device uchar* sg0 = &s_gu[0, g0, expert];
    const device int* wu0 = &w_gu[0, g0 + 1u, expert]; const device uchar* su0 = &s_gu[0, g0 + 1u, expert];
    const device int* wg1 = &w_gu[0, g0 + 2u, expert]; const device uchar* sg1 = &s_gu[0, g0 + 2u, expert];
    const device int* wu1 = &w_gu[0, g0 + 3u, expert]; const device uchar* su1 = &s_gu[0, g0 + 3u, expert];
    const float gsg = gs_g[expert], gsu = gs_u[expert];
    uint off = 0u;
    while (off + 3u <= total) {
        uint r3[3] = {rlist[off], rlist[off + 1u], rlist[off + 2u]};
        v3_nvfp4_gu_tmpl<3u>(&x[0,0], wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, gsg, gsu, &out[0,0], r3, first, lane);
        off += 3u;
    }
    const uint rem = total - off;
    if (rem == 1u) {
        uint r1[1] = {rlist[off]};
        v3_nvfp4_gu_tmpl<1u>(&x[0,0], wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, gsg, gsu, &out[0,0], r1, first, lane);
    } else if (rem == 2u) {
        uint r2[2] = {rlist[off], rlist[off + 1u]};
        v3_nvfp4_gu_tmpl<2u>(&x[0,0], wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, gsg, gsu, &out[0,0], r2, first, lane);
    }
"""

NVFP4_DN_V44_GRP16_MSL = """
    const uint expert = tgid.y, lane = lane_id, first = (tgid.x * 4u + sg_id) * 2u;
    if (first >= 2304u) return;
    const uint R = uint(n_routes);
    uint rlist[32]; uint total = 0u;
    for (uint base = 0u; base < R; base += 32u) {
        uint idx = base + lane;
        uint m = simd_or((idx < R && uint(experts[idx]) == expert) ? (1u << lane) : 0u);
        while (m && total < 32u) { rlist[total++] = base + ctz(m); m &= m - 1u; }
    }
    if (total == 0u) return;
    const device int* wd0 = &w_d[0, first, expert];      const device uchar* sd0 = &s_d[0, first, expert];
    const device int* wd1 = &w_d[0, first + 1u, expert]; const device uchar* sd1 = &s_d[0, first + 1u, expert];
    const float gsd = gs_d[expert];
    uint off = 0u;
    while (off + 3u <= total) {
        uint r3[3] = {rlist[off], rlist[off + 1u], rlist[off + 2u]};
        v3_nvfp4_down_tmpl<3u>(&h[0,0], wd0, sd0, wd1, sd1, gsd, &out[0,0], r3, first, lane);
        off += 3u;
    }
    const uint rem = total - off;
    if (rem == 1u) {
        uint r1[1] = {rlist[off]};
        v3_nvfp4_down_tmpl<1u>(&h[0,0], wd0, sd0, wd1, sd1, gsd, &out[0,0], r1, first, lane);
    } else if (rem == 2u) {
        uint r2[2] = {rlist[off], rlist[off + 1u]};
        v3_nvfp4_down_tmpl<2u>(&h[0,0], wd0, sd0, wd1, sd1, gsd, &out[0,0], r2, first, lane);
    }
"""

MXFP8_GU_V44_GRP16_MSL = """
    const uint expert = tgid.y, lane = lane_id, first = (tgid.x * 4u + sg_id) * 2u;
    if (first >= 1152u) return;
    const uint R = uint(n_routes);
    uint rlist[32]; uint total = 0u;
    for (uint base = 0u; base < R; base += 32u) {
        uint idx = base + lane;
        uint m = simd_or((idx < R && uint(experts[idx]) == expert) ? (1u << lane) : 0u);
        while (m && total < 32u) { rlist[total++] = base + ctz(m); m &= m - 1u; }
    }
    if (total == 0u) return;
    const uint g0 = 2u * first;
    const device int* wg0 = &w_gu[0, g0, expert];      const device uchar* sg0 = &s_gu[0, g0, expert];
    const device int* wu0 = &w_gu[0, g0 + 1u, expert]; const device uchar* su0 = &s_gu[0, g0 + 1u, expert];
    const device int* wg1 = &w_gu[0, g0 + 2u, expert]; const device uchar* sg1 = &s_gu[0, g0 + 2u, expert];
    const device int* wu1 = &w_gu[0, g0 + 3u, expert]; const device uchar* su1 = &s_gu[0, g0 + 3u, expert];
    uint off = 0u;
    while (off + 3u <= total) {
        uint r3[3] = {rlist[off], rlist[off + 1u], rlist[off + 2u]};
        v3_mxfp8_gu_tmpl<3u>(&x[0,0], wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, &out[0,0], r3, first, lane);
        off += 3u;
    }
    const uint rem = total - off;
    if (rem == 1u) {
        uint r1[1] = {rlist[off]};
        v3_mxfp8_gu_tmpl<1u>(&x[0,0], wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, &out[0,0], r1, first, lane);
    } else if (rem == 2u) {
        uint r2[2] = {rlist[off], rlist[off + 1u]};
        v3_mxfp8_gu_tmpl<2u>(&x[0,0], wg0, sg0, wu0, su0, wg1, sg1, wu1, su1, &out[0,0], r2, first, lane);
    }
"""

MXFP8_DN_V44_GRP16_MSL = """
    const uint expert = tgid.y, lane = lane_id, first = (tgid.x * 4u + sg_id) * 2u;
    if (first >= 2304u) return;
    const uint R = uint(n_routes);
    uint rlist[32]; uint total = 0u;
    for (uint base = 0u; base < R; base += 32u) {
        uint idx = base + lane;
        uint m = simd_or((idx < R && uint(experts[idx]) == expert) ? (1u << lane) : 0u);
        while (m && total < 32u) { rlist[total++] = base + ctz(m); m &= m - 1u; }
    }
    if (total == 0u) return;
    const device int* wd0 = &w_d[0, first, expert];      const device uchar* sd0 = &s_d[0, first, expert];
    const device int* wd1 = &w_d[0, first + 1u, expert]; const device uchar* sd1 = &s_d[0, first + 1u, expert];
    uint off = 0u;
    while (off + 3u <= total) {
        uint r3[3] = {rlist[off], rlist[off + 1u], rlist[off + 2u]};
        v3_mxfp8_down_tmpl<3u>(&h[0,0], wd0, sd0, wd1, sd1, &out[0,0], r3, first, lane);
        off += 3u;
    }
    const uint rem = total - off;
    if (rem == 1u) {
        uint r1[1] = {rlist[off]};
        v3_mxfp8_down_tmpl<1u>(&h[0,0], wd0, sd0, wd1, sd1, &out[0,0], r1, first, lane);
    } else if (rem == 2u) {
        uint r2[2] = {rlist[off], rlist[off + 1u]};
        v3_mxfp8_down_tmpl<2u>(&h[0,0], wd0, sd0, wd1, sd1, &out[0,0], r2, first, lane);
    }
"""

def _make_q8_mma_f32_v45_msl(M: int = 16) -> str:
    """IEEE-754 FP32 Hardware `simdgroup_float8x8` MMA Q8 Linear (`M=16`, ZERO FP16 weight truncation!).
    Dequantizes Q8 weights directly into `threadgroup float Bs[32 * 36]` (4.6 KB) and activations into
    `threadgroup float As[16 * 36]` (2.3 KB), eliminating E-038b's FP16 Bs router tie-flips while
    running 3x faster than scalar `1R_M16` on Apple9 Metal 4 matrix units!
    """
    assert M in (8, 16)
    m_tiles = M // 8
    m_threads = M * 4
    return f"""
    const uint n0 = tgid.x * 32u, N = uint(n_out), K = uint(k_in);
    if (n0 >= N) return;
    constexpr uint LDA = 36u, LDB = 36u;
    threadgroup float As[{M}u * LDA];
    threadgroup float Bs[32u * LDB];
    threadgroup float Cs[{M}u * 32u];
    simdgroup_float8x8 acc[{m_tiles}];
    #pragma unroll
    for (uint mt = 0u; mt < {m_tiles}u; ++mt) acc[mt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint b_n = tid >> 2, b_k = (tid & 3u) * 8u;
    const uint n_glb = min(n0 + b_n, N - 1u);
    const device int*  w_row = &w_q[0, n_glb];
    const device half* s_row = &scales[0, n_glb];
    const device half* b_row = &biases[0, n_glb];
    const uint a_row = tid >> 2, a_col = (tid & 3u) * 8u;
    const device half* x_row = (tid < {m_threads}u) ? &x[0, a_row] : &x[0, 0];

    for (uint k0 = 0u; k0 < K; k0 += 32u) {{
        if (tid < {m_threads}u) {{
            const half4 xa = *(const device half4*)(x_row + k0 + a_col);
            const half4 xb = *(const device half4*)(x_row + k0 + a_col + 4u);
            As[a_row * LDA + a_col + 0u] = float(xa.x); As[a_row * LDA + a_col + 1u] = float(xa.y);
            As[a_row * LDA + a_col + 2u] = float(xa.z); As[a_row * LDA + a_col + 3u] = float(xa.w);
            As[a_row * LDA + a_col + 4u] = float(xb.x); As[a_row * LDA + a_col + 5u] = float(xb.y);
            As[a_row * LDA + a_col + 6u] = float(xb.z); As[a_row * LDA + a_col + 7u] = float(xb.w);
        }}
        const uint gk = (k0 + b_k) >> 6;
        const float sc = float(s_row[gk]), bi = float(b_row[gk]);
        const uint2 wp = *(const device uint2*)(w_row + ((k0 + b_k) >> 2));
        Bs[(b_k + 0u) * LDB + b_n] = fma(float(wp.x & 255u), sc, bi);
        Bs[(b_k + 1u) * LDB + b_n] = fma(float((wp.x >> 8) & 255u), sc, bi);
        Bs[(b_k + 2u) * LDB + b_n] = fma(float((wp.x >> 16) & 255u), sc, bi);
        Bs[(b_k + 3u) * LDB + b_n] = fma(float((wp.x >> 24) & 255u), sc, bi);
        Bs[(b_k + 4u) * LDB + b_n] = fma(float(wp.y & 255u), sc, bi);
        Bs[(b_k + 5u) * LDB + b_n] = fma(float((wp.y >> 8) & 255u), sc, bi);
        Bs[(b_k + 6u) * LDB + b_n] = fma(float((wp.y >> 16) & 255u), sc, bi);
        Bs[(b_k + 7u) * LDB + b_n] = fma(float((wp.y >> 24) & 255u), sc, bi);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 32u; ks += 8u) {{
            simdgroup_float8x8 bf;
            simdgroup_load(bf, Bs + ks * LDB + sg_id * 8u, LDB);
            #pragma unroll
            for (uint mt = 0u; mt < {m_tiles}u; ++mt) {{
                simdgroup_float8x8 af;
                simdgroup_load(af, As + (mt * 8u) * LDA + ks, LDA);
                simdgroup_multiply_accumulate(acc[mt], af, bf, acc[mt]);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    #pragma unroll
    for (uint mt = 0u; mt < {m_tiles}u; ++mt) {{
        simdgroup_store(acc[mt], Cs + (mt * 8u) * 32u + sg_id * 8u, 32u);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < {m_threads}u) {{
        const uint c_tok = tid >> 2, c_n0 = (tid & 3u) * 8u;
        for (uint j = 0u; j < 8u; ++j) {{
            const uint gn = n0 + c_n0 + j;
            if (gn < N) {{
                out[gn, c_tok] = half(Cs[c_tok * 32u + c_n0 + j]);
            }}
        }}
    }}
"""


K_Q8_MMA_V44_M8 = TorchMetalKernel("v44_q8_mma_m8", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_mma_v44_msl(8, False), _ref_q8_v4, MP, TURBO_V4_HELPER_MSL)
K_Q8_MMA_V44_M16 = TorchMetalKernel("v44_q8_mma_m16", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_mma_v44_msl(16, False), _ref_q8_v4, MP, TURBO_V4_HELPER_MSL)
K_Q8_MMA_F32_V45_M16 = TorchMetalKernel("v45_q8_mma_f32_m16", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_mma_f32_v45_msl(16), _ref_q8_v4, MP, TURBO_V4_HELPER_MSL)
K_Q8_HEAD_MMA_V44_M8 = TorchMetalKernel("v44_q8_head_mma_m8", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_mma_v44_msl(8, True), _ref_q8_head_v4, MP, TURBO_V4_HELPER_MSL)
K_Q8_HEAD_MMA_V44_M16 = TorchMetalKernel("v44_q8_head_mma_m16", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_mma_v44_msl(16, True), _ref_q8_head_v4, MP, TURBO_V4_HELPER_MSL)
K_Q8_LIN_V44_1R_M8 = TorchMetalKernel("v44_q8_1r_m8", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_1r_v44_msl(8, False), _ref_q8_v4, MP, TURBO_V4_HELPER_MSL)
K_Q8_LIN_V44_1R_M16 = TorchMetalKernel("v44_q8_1r_m16", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_1r_v44_msl(16, False), _ref_q8_v4, MP, TURBO_V4_HELPER_MSL)
K_Q8_HEAD_V44_1R_M8 = TorchMetalKernel("v44_q8_head_1r_m8", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_1r_v44_msl(8, True), _ref_q8_head_v4, MP, TURBO_V4_HELPER_MSL)

K_NVFP4_GU_V44_GRP16 = TorchMetalKernel("v44_nvfp4_gu_grp16", ["x", "w_gu", "s_gu", "gs_g", "gs_u", "experts", "n_routes"], ["out"], NVFP4_GU_V44_GRP16_MSL, _ref_nv4_gu_v, MP, TURBO_V4_HELPER_MSL)
K_NVFP4_DN_V44_GRP16 = TorchMetalKernel("v44_nvfp4_dn_grp16", ["h", "w_d", "s_d", "gs_d", "experts", "n_routes"], ["out"], NVFP4_DN_V44_GRP16_MSL, _ref_nv4_dn_v, MP, TURBO_V4_HELPER_MSL)
K_MXFP8_GU_V44_GRP16 = TorchMetalKernel("v44_mxfp8_gu_grp16", ["x", "w_gu", "s_gu", "experts", "n_routes"], ["out"], MXFP8_GU_V44_GRP16_MSL, _ref_mx4_gu_v, MP, TURBO_V4_HELPER_MSL)
K_MXFP8_DN_V44_GRP16 = TorchMetalKernel("v44_mxfp8_dn_grp16", ["h", "w_d", "s_d", "experts", "n_routes"], ["out"], MXFP8_DN_V44_GRP16_MSL, _ref_mx4_dn_v, MP, TURBO_V4_HELPER_MSL)

ALL_TURBO_V4_KERNELS = ALL_TURBO_V4_KERNELS + [
    K_Q8_MMA_V44_M8, K_Q8_MMA_V44_M16, K_Q8_MMA_F32_V45_M16, K_Q8_HEAD_MMA_V44_M8, K_Q8_HEAD_MMA_V44_M16,
    K_Q8_LIN_V44_1R_M8, K_Q8_LIN_V44_1R_M16, K_Q8_HEAD_V44_1R_M8,
    K_NVFP4_GU_V44_GRP16, K_NVFP4_DN_V44_GRP16, K_MXFP8_GU_V44_GRP16, K_MXFP8_DN_V44_GRP16,
]
