import Foundation
import MLX

// MARK: - Kernel 1: Verify-Shared NVFP4 v3 Gather QMV & Fused Gate+Up+SwiGLU (M3 Max Metal 3/4)

private let nvfp4DecodeHeader = """
#include <metal_stdlib>
using namespace metal;

constant half E2M1_LUT_H[16] = {
    0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h,
   -0.0h,-0.5h,-1.0h,-1.5h,-2.0h,-3.0h,-4.0h,-6.0h
};

inline float nvfp4_e4m3(uchar bits) {
    uint magnitude = bits & 127u;
    ushort sign = ushort(bits & 128u) << 8;
    if (magnitude == 127u) return float(as_type<half>(ushort(sign | 0x7f80u)));
    return float(as_type<half>(ushort(sign | (magnitude << 7)))) * 256.0f;
}

inline float ue8m0_scale(uchar bits) {
    if (bits == 0u) return ldexp(1.0f, -127);
    return as_type<float>(uint(bits) << 23);
}

template<typename TPtr>
inline uint collect_routes_64(
    TPtr experts, uint expert, uint route, uint lane, uint Routes,
    thread uint* out_routes, uint max_share
) {
    uint lo = simd_or(lane < Routes && uint(experts[lane]) == expert ? (1u << lane) : 0u);
    uint hi = simd_or((lane + 32u) < Routes && uint(experts[lane + 32u]) == expert ? (1u << lane) : 0u);
    uint total = popcount(lo) + popcount(hi);
    if (total > max_share) {
        out_routes[0] = route;
        return 1u;
    }
    uint first_route = lo ? ctz(lo) : (32u + ctz(hi));
    if (first_route != route) return 0u;
    uint cnt = 0u;
    while (lo) { out_routes[cnt++] = ctz(lo); lo &= lo - 1u; }
    while (hi) { out_routes[cnt++] = 32u + ctz(hi); hi &= hi - 1u; }
    return cnt;
}

// Apple Family 9 v4b (Tech Talks 111375 & 111373): half4 inner dots + exact half E2M1_LUT_H + FP32 outer fma!
// Halves register pressure for higher Dynamic Caching occupancy and enables FP16+INT+FP32 triple-pipe concurrency.
template<typename TIn, typename TOut, uint Tokens, uint Width, uint Channels, uint Outputs, uint RowStep>
inline void nvfp4_gather_dot_v3(
    const device TIn* activation,
    const device uint* packed,
    const device uchar* scales,
    float gscale,
    device TOut* result,
    thread const uint* routes,
    uint expert,
    uint first,
    uint lane
) {
    float sums[Outputs][Tokens];
    for (uint out = 0; out < Outputs; ++out) {
        for (uint j = 0; j < Tokens; ++j) sums[out][j] = 0.0f;
    }

    for (uint col = lane * 16; col < Width; col += 512) {
        half4 x0[Tokens], x1[Tokens], x2[Tokens], x3[Tokens];
        for (uint j = 0; j < Tokens; ++j) {
            uint row = routes[j] / RowStep;
            auto xp = (const device vec<TIn, 4>*)(activation + size_t(row) * Width + col);
            vec<TIn, 4> a0 = xp[0], a1 = xp[1], a2 = xp[2], a3 = xp[3];
            x0[j] = half4(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]));
            x1[j] = half4(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]));
            x2[j] = half4(float(a2[0]), float(a2[1]), float(a2[2]), float(a2[3]));
            x3[j] = half4(float(a3[0]), float(a3[1]), float(a3[2]), float(a3[3]));
        }
        const size_t w_off = col >> 3;
        const size_t s_off = col >> 4;
        for (uint out = 0; out < Outputs; ++out) {
            if (Channels % Outputs && first + out >= Channels) break;
            const size_t row = size_t(expert) * Channels + first + out;
            const uint2 w = *(const device uint2*)(packed + row * (Width / 8) + w_off);
            const float sc = nvfp4_e4m3(scales[row * (Width / 16) + s_off]);
            const half4 v0 = half4(E2M1_LUT_H[w.x & 15u], E2M1_LUT_H[(w.x >> 4) & 15u], E2M1_LUT_H[(w.x >> 8) & 15u], E2M1_LUT_H[(w.x >> 12) & 15u]);
            const half4 v1 = half4(E2M1_LUT_H[(w.x >> 16) & 15u], E2M1_LUT_H[(w.x >> 20) & 15u], E2M1_LUT_H[(w.x >> 24) & 15u], E2M1_LUT_H[(w.x >> 28) & 15u]);
            const half4 v2 = half4(E2M1_LUT_H[w.y & 15u], E2M1_LUT_H[(w.y >> 4) & 15u], E2M1_LUT_H[(w.y >> 8) & 15u], E2M1_LUT_H[(w.y >> 12) & 15u]);
            const half4 v3 = half4(E2M1_LUT_H[(w.y >> 16) & 15u], E2M1_LUT_H[(w.y >> 20) & 15u], E2M1_LUT_H[(w.y >> 24) & 15u], E2M1_LUT_H[(w.y >> 28) & 15u]);
            for (uint j = 0; j < Tokens; ++j) {
                half d = dot(x0[j], v0) + dot(x1[j], v1) + dot(x2[j], v2) + dot(x3[j], v3);
                sums[out][j] = fma(float(d), sc, sums[out][j]);
            }
        }
    }
    for (uint out = 0; out < Outputs; ++out) {
        if (Channels % Outputs && first + out >= Channels) break;
        for (uint j = 0; j < Tokens; ++j) {
            float value = simd_sum(sums[out][j]) * gscale;
            if (lane == 0) result[size_t(routes[j]) * Channels + first + out] = TOut(value);
        }
    }
}

template<typename TIn, typename TOut, uint Tokens, uint Width, uint Channels, uint Outputs, uint RowStep>
inline void nvfp4_gate_up_swiglu_dot_v3(
    const device TIn* activation,
    const device uint* packed,
    const device uchar* scales,
    float gscale,
    float gcap,
    float ucap,
    device TOut* result,
    thread const uint* routes,
    uint expert,
    uint first,
    uint lane
) {
    float g_sums[Outputs][Tokens];
    float u_sums[Outputs][Tokens];
    for (uint out = 0; out < Outputs; ++out) {
        for (uint j = 0; j < Tokens; ++j) {
            g_sums[out][j] = 0.0f;
            u_sums[out][j] = 0.0f;
        }
    }

    for (uint col = lane * 16; col < Width; col += 512) {
        half4 x0[Tokens], x1[Tokens], x2[Tokens], x3[Tokens];
        for (uint j = 0; j < Tokens; ++j) {
            uint row = routes[j] / RowStep;
            auto xp = (const device vec<TIn, 4>*)(activation + size_t(row) * Width + col);
            vec<TIn, 4> a0 = xp[0], a1 = xp[1], a2 = xp[2], a3 = xp[3];
            x0[j] = half4(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]));
            x1[j] = half4(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]));
            x2[j] = half4(float(a2[0]), float(a2[1]), float(a2[2]), float(a2[3]));
            x3[j] = half4(float(a3[0]), float(a3[1]), float(a3[2]), float(a3[3]));
        }
        const size_t w_off = col >> 3;
        const size_t s_off = col >> 4;
        for (uint out = 0; out < Outputs; ++out) {
            if (Channels % Outputs && first + out >= Channels) break;
            const size_t g_row = size_t(expert) * (2u * Channels) + 2u * (first + out);
            const size_t u_row = g_row + 1u;

            const uint2 gw = *(const device uint2*)(packed + g_row * (Width / 8) + w_off);
            const float gsc = nvfp4_e4m3(scales[g_row * (Width / 16) + s_off]);
            const half4 gv0 = half4(E2M1_LUT_H[gw.x & 15u], E2M1_LUT_H[(gw.x >> 4) & 15u], E2M1_LUT_H[(gw.x >> 8) & 15u], E2M1_LUT_H[(gw.x >> 12) & 15u]);
            const half4 gv1 = half4(E2M1_LUT_H[(gw.x >> 16) & 15u], E2M1_LUT_H[(gw.x >> 20) & 15u], E2M1_LUT_H[(gw.x >> 24) & 15u], E2M1_LUT_H[(gw.x >> 28) & 15u]);
            const half4 gv2 = half4(E2M1_LUT_H[gw.y & 15u], E2M1_LUT_H[(gw.y >> 4) & 15u], E2M1_LUT_H[(gw.y >> 8) & 15u], E2M1_LUT_H[(gw.y >> 12) & 15u]);
            const half4 gv3 = half4(E2M1_LUT_H[(gw.y >> 16) & 15u], E2M1_LUT_H[(gw.y >> 20) & 15u], E2M1_LUT_H[(gw.y >> 24) & 15u], E2M1_LUT_H[(gw.y >> 28) & 15u]);
            for (uint j = 0; j < Tokens; ++j) {
                half gd = dot(x0[j], gv0) + dot(x1[j], gv1) + dot(x2[j], gv2) + dot(x3[j], gv3);
                g_sums[out][j] = fma(float(gd), gsc, g_sums[out][j]);
            }

            const uint2 uw = *(const device uint2*)(packed + u_row * (Width / 8) + w_off);
            const float usc = nvfp4_e4m3(scales[u_row * (Width / 16) + s_off]);
            const half4 uv0 = half4(E2M1_LUT_H[uw.x & 15u], E2M1_LUT_H[(uw.x >> 4) & 15u], E2M1_LUT_H[(uw.x >> 8) & 15u], E2M1_LUT_H[(uw.x >> 12) & 15u]);
            const half4 uv1 = half4(E2M1_LUT_H[(uw.x >> 16) & 15u], E2M1_LUT_H[(uw.x >> 20) & 15u], E2M1_LUT_H[(uw.x >> 24) & 15u], E2M1_LUT_H[(uw.x >> 28) & 15u]);
            const half4 uv2 = half4(E2M1_LUT_H[uw.y & 15u], E2M1_LUT_H[(uw.y >> 4) & 15u], E2M1_LUT_H[(uw.y >> 8) & 15u], E2M1_LUT_H[(uw.y >> 12) & 15u]);
            const half4 uv3 = half4(E2M1_LUT_H[(uw.y >> 16) & 15u], E2M1_LUT_H[(uw.y >> 20) & 15u], E2M1_LUT_H[(uw.y >> 24) & 15u], E2M1_LUT_H[(uw.y >> 28) & 15u]);
            for (uint j = 0; j < Tokens; ++j) {
                half ud = dot(x0[j], uv0) + dot(x1[j], uv1) + dot(x2[j], uv2) + dot(x3[j], uv3);
                u_sums[out][j] = fma(float(ud), usc, u_sums[out][j]);
            }
        }
    }
    for (uint out = 0; out < Outputs; ++out) {
        if (Channels % Outputs && first + out >= Channels) break;
        for (uint j = 0; j < Tokens; ++j) {
            float gv = simd_sum(g_sums[out][j]) * gscale;
            float uv = simd_sum(u_sums[out][j]) * gscale;
            if (lane == 0) {
                float gc = (gcap > 0.0f) ? (metal::precise::tanh(gv / gcap) * gcap) : gv;
                float sig = 1.0f / (1.0f + metal::precise::exp(-gv));
                float uc = (ucap > 0.0f) ? (metal::precise::tanh(uv / ucap) * ucap) : uv;
                result[size_t(routes[j]) * Channels + first + out] = TOut((gc * sig) * uc);
            }
        }
    }
}

template<typename TIn, typename TOut, uint Tokens, uint Width, uint Channels, uint Outputs, uint RowStep>
inline void mxfp8_gather_dot_v3(
    const device TIn* activation,
    const device uint* packed,
    const device uchar* scales,
    device TOut* result,
    thread const uint* routes,
    uint expert,
    uint first,
    uint lane
) {
    float sums[Outputs][Tokens];
    for (uint out = 0; out < Outputs; ++out) {
        for (uint j = 0; j < Tokens; ++j) sums[out][j] = 0.0f;
    }
    for (uint col = lane * 8; col < Width; col += 256) {
        float4 x0[Tokens], x1[Tokens];
        for (uint j = 0; j < Tokens; ++j) {
            uint row = routes[j] / RowStep;
            auto xp = (const device vec<TIn, 4>*)(activation + size_t(row) * Width + col);
            vec<TIn, 4> a0 = xp[0], a1 = xp[1];
            x0[j] = float4(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]));
            x1[j] = float4(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]));
        }
        const size_t w_off = col >> 2;
        const size_t s_off = col >> 5;
        for (uint out = 0; out < Outputs; ++out) {
            if (Channels % Outputs && first + out >= Channels) break;
            const size_t row = size_t(expert) * Channels + first + out;
            const uint2 w = *(const device uint2*)(packed + row * (Width / 4) + w_off);
            const float sc = ue8m0_scale(scales[row * (Width / 32) + s_off]);
            const float4 v0 = float4(nvfp4_e4m3(w.x & 0xffu), nvfp4_e4m3((w.x >> 8) & 0xffu), nvfp4_e4m3((w.x >> 16) & 0xffu), nvfp4_e4m3((w.x >> 24) & 0xffu));
            const float4 v1 = float4(nvfp4_e4m3(w.y & 0xffu), nvfp4_e4m3((w.y >> 8) & 0xffu), nvfp4_e4m3((w.y >> 16) & 0xffu), nvfp4_e4m3((w.y >> 24) & 0xffu));
            for (uint j = 0; j < Tokens; ++j) {
                sums[out][j] += (dot(x0[j], v0) + dot(x1[j], v1)) * sc;
            }
        }
    }
    for (uint out = 0; out < Outputs; ++out) {
        if (Channels % Outputs && first + out >= Channels) break;
        for (uint j = 0; j < Tokens; ++j) {
            float val = simd_sum(sums[out][j]);
            if (lane == 0) result[size_t(routes[j]) * Channels + first + out] = TOut(val);
        }
    }
}

template<typename TIn, typename TOut, uint Tokens, uint Width, uint Channels, uint Outputs, uint RowStep>
inline void mxfp8_gate_up_swiglu_dot_v3(
    const device TIn* activation,
    const device uint* packed,
    const device uchar* scales,
    float gcap,
    float ucap,
    device TOut* result,
    thread const uint* routes,
    uint expert,
    uint first,
    uint lane
) {
    float g_sums[Outputs][Tokens];
    float u_sums[Outputs][Tokens];
    for (uint out = 0; out < Outputs; ++out) {
        for (uint j = 0; j < Tokens; ++j) {
            g_sums[out][j] = 0.0f;
            u_sums[out][j] = 0.0f;
        }
    }
    for (uint col = lane * 8; col < Width; col += 256) {
        float4 x0[Tokens], x1[Tokens];
        for (uint j = 0; j < Tokens; ++j) {
            uint row = routes[j] / RowStep;
            auto xp = (const device vec<TIn, 4>*)(activation + size_t(row) * Width + col);
            vec<TIn, 4> a0 = xp[0], a1 = xp[1];
            x0[j] = float4(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]));
            x1[j] = float4(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]));
        }
        const size_t w_off = col >> 2;
        const size_t s_off = col >> 5;
        for (uint out = 0; out < Outputs; ++out) {
            if (Channels % Outputs && first + out >= Channels) break;
            const size_t g_row = size_t(expert) * (2u * Channels) + 2u * (first + out);
            const size_t u_row = g_row + 1u;
            const uint2 gw = *(const device uint2*)(packed + g_row * (Width / 4) + w_off);
            const float gsc = ue8m0_scale(scales[g_row * (Width / 32) + s_off]);
            const float4 gv0 = float4(nvfp4_e4m3(gw.x & 0xffu), nvfp4_e4m3((gw.x >> 8) & 0xffu), nvfp4_e4m3((gw.x >> 16) & 0xffu), nvfp4_e4m3((gw.x >> 24) & 0xffu));
            const float4 gv1 = float4(nvfp4_e4m3(gw.y & 0xffu), nvfp4_e4m3((gw.y >> 8) & 0xffu), nvfp4_e4m3((gw.y >> 16) & 0xffu), nvfp4_e4m3((gw.y >> 24) & 0xffu));

            const uint2 uw = *(const device uint2*)(packed + u_row * (Width / 4) + w_off);
            const float usc = ue8m0_scale(scales[u_row * (Width / 32) + s_off]);
            const float4 uv0 = float4(nvfp4_e4m3(uw.x & 0xffu), nvfp4_e4m3((uw.x >> 8) & 0xffu), nvfp4_e4m3((uw.x >> 16) & 0xffu), nvfp4_e4m3((uw.x >> 24) & 0xffu));
            const float4 uv1 = float4(nvfp4_e4m3(uw.y & 0xffu), nvfp4_e4m3((uw.y >> 8) & 0xffu), nvfp4_e4m3((uw.y >> 16) & 0xffu), nvfp4_e4m3((uw.y >> 24) & 0xffu));

            for (uint j = 0; j < Tokens; ++j) {
                g_sums[out][j] += (dot(x0[j], gv0) + dot(x1[j], gv1)) * gsc;
                u_sums[out][j] += (dot(x0[j], uv0) + dot(x1[j], uv1)) * usc;
            }
        }
    }
    for (uint out = 0; out < Outputs; ++out) {
        if (Channels % Outputs && first + out >= Channels) break;
        for (uint j = 0; j < Tokens; ++j) {
            float gv = simd_sum(g_sums[out][j]);
            float uv = simd_sum(u_sums[out][j]);
            if (lane == 0) {
                float gc = (gcap > 0.0f) ? (metal::precise::tanh(gv / gcap) * gcap) : gv;
                float sig = 1.0f / (1.0f + metal::precise::exp(-gv));
                float uc = (ucap > 0.0f) ? (metal::precise::tanh(uv / ucap) * ucap) : uv;
                result[size_t(routes[j]) * Channels + first + out] = TOut((gc * sig) * uc);
            }
        }
    }
}
"""

private let gatherNVFP4QMVSource = """
    uint route = threadgroup_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    uint first = (threadgroup_position_in_grid.x * (Workers / 32) + simdgroup_index_in_threadgroup) * Outputs;
    if (Channels % ((Workers / 32) * Outputs) && first >= Channels) return;
    uint expert = experts[route];
    if (expert >= Experts) return;
    uint routes[8];
    uint count = collect_routes_64(experts, expert, route, lane, Routes, routes, 8u);
    if (count == 0u) return;
    const float gscale = HasGlobal ? (global_scales[expert] * (1.0f / 2688.0f)) : 1.0f;
    uint off = 0u;
    while (off + 4u <= count) {
        nvfp4_gather_dot_v3<TIn, TOut, 4, Width, Channels, Outputs, RowStep>(activation, packed, scales, gscale, result, routes + off, expert, first, lane);
        off += 4u;
    }
    switch (count - off) {
    case 1: nvfp4_gather_dot_v3<TIn, TOut, 1, Width, Channels, Outputs, RowStep>(activation, packed, scales, gscale, result, routes + off, expert, first, lane); break;
    case 2: nvfp4_gather_dot_v3<TIn, TOut, 2, Width, Channels, Outputs, RowStep>(activation, packed, scales, gscale, result, routes + off, expert, first, lane); break;
    case 3: nvfp4_gather_dot_v3<TIn, TOut, 3, Width, Channels, Outputs, RowStep>(activation, packed, scales, gscale, result, routes + off, expert, first, lane); break;
    }
"""

private let gatherNVFP4GateUpSwiGLUSource = """
    uint route = threadgroup_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    uint first = (threadgroup_position_in_grid.x * (Workers / 32) + simdgroup_index_in_threadgroup) * Outputs;
    if (Channels % ((Workers / 32) * Outputs) && first >= Channels) return;
    uint expert = experts[route];
    if (expert >= Experts) return;
    uint routes[8];
    uint count = collect_routes_64(experts, expert, route, lane, Routes, routes, 8u);
    if (count == 0u) return;
    const float gscale = HasGlobal ? (global_scales[expert] * (1.0f / 2688.0f)) : 1.0f;
    const float gcap = softcaps[0];
    const float ucap = softcaps[1];
    uint off = 0u;
    while (off + 4u <= count) {
        nvfp4_gate_up_swiglu_dot_v3<TIn, TOut, 4, Width, Channels, Outputs, RowStep>(activation, packed, scales, gscale, gcap, ucap, result, routes + off, expert, first, lane);
        off += 4u;
    }
    switch (count - off) {
    case 1: nvfp4_gate_up_swiglu_dot_v3<TIn, TOut, 1, Width, Channels, Outputs, RowStep>(activation, packed, scales, gscale, gcap, ucap, result, routes + off, expert, first, lane); break;
    case 2: nvfp4_gate_up_swiglu_dot_v3<TIn, TOut, 2, Width, Channels, Outputs, RowStep>(activation, packed, scales, gscale, gcap, ucap, result, routes + off, expert, first, lane); break;
    case 3: nvfp4_gate_up_swiglu_dot_v3<TIn, TOut, 3, Width, Channels, Outputs, RowStep>(activation, packed, scales, gscale, gcap, ucap, result, routes + off, expert, first, lane); break;
    }
"""

private let gatherMXFP8QMVSource = """
    uint route = threadgroup_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    uint first = (threadgroup_position_in_grid.x * (Workers / 32) + simdgroup_index_in_threadgroup) * Outputs;
    if (Channels % ((Workers / 32) * Outputs) && first >= Channels) return;
    uint expert = experts[route];
    if (expert >= Experts) return;
    uint routes[8];
    uint count = collect_routes_64(experts, expert, route, lane, Routes, routes, 8u);
    if (count == 0u) return;
    uint off = 0u;
    while (off + 4u <= count) {
        mxfp8_gather_dot_v3<TIn, TOut, 4, Width, Channels, Outputs, RowStep>(activation, packed, scales, result, routes + off, expert, first, lane);
        off += 4u;
    }
    switch (count - off) {
    case 1: mxfp8_gather_dot_v3<TIn, TOut, 1, Width, Channels, Outputs, RowStep>(activation, packed, scales, result, routes + off, expert, first, lane); break;
    case 2: mxfp8_gather_dot_v3<TIn, TOut, 2, Width, Channels, Outputs, RowStep>(activation, packed, scales, result, routes + off, expert, first, lane); break;
    case 3: mxfp8_gather_dot_v3<TIn, TOut, 3, Width, Channels, Outputs, RowStep>(activation, packed, scales, result, routes + off, expert, first, lane); break;
    }
"""

private let gatherMXFP8GateUpSwiGLUSource = """
    uint route = threadgroup_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    uint first = (threadgroup_position_in_grid.x * (Workers / 32) + simdgroup_index_in_threadgroup) * Outputs;
    if (Channels % ((Workers / 32) * Outputs) && first >= Channels) return;
    uint expert = experts[route];
    if (expert >= Experts) return;
    uint routes[8];
    uint count = collect_routes_64(experts, expert, route, lane, Routes, routes, 8u);
    if (count == 0u) return;
    const float gcap = softcaps[0];
    const float ucap = softcaps[1];
    uint off = 0u;
    while (off + 4u <= count) {
        mxfp8_gate_up_swiglu_dot_v3<TIn, TOut, 4, Width, Channels, Outputs, RowStep>(activation, packed, scales, gcap, ucap, result, routes + off, expert, first, lane);
        off += 4u;
    }
    switch (count - off) {
    case 1: mxfp8_gate_up_swiglu_dot_v3<TIn, TOut, 1, Width, Channels, Outputs, RowStep>(activation, packed, scales, gcap, ucap, result, routes + off, expert, first, lane); break;
    case 2: mxfp8_gate_up_swiglu_dot_v3<TIn, TOut, 2, Width, Channels, Outputs, RowStep>(activation, packed, scales, gcap, ucap, result, routes + off, expert, first, lane); break;
    case 3: mxfp8_gate_up_swiglu_dot_v3<TIn, TOut, 3, Width, Channels, Outputs, RowStep>(activation, packed, scales, gcap, ucap, result, routes + off, expert, first, lane); break;
    }
"""

// MARK: - Kernel 2b: Fused Q8 (g=64 affine) Head -> FP32 Logits + Softcap GEMV (133.83 dB IEEE-754 FP64)

private let q8HeadLogitsSource = """
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int row0 = (int(threadgroup_position_in_grid.x) * SG + int(sg)) * R;
    if (row0 >= N) return;
    float acc[R][M];
    for (int r = 0; r < R; ++r)
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;

    const size_t k4 = size_t(K / 4);
    const size_t kg = size_t(K / 64);
    for (int c = int(lane); c < K / 8; c += 32) {
        const int k = c * 8;
        const size_t grp = size_t(k >> 6);
        float4 x0[M], x1[M];
        float sx[M];
        for (int m = 0; m < M; ++m) {
            auto hp = (const device float4*)(h + size_t(m) * K + k);
            x0[m] = hp[0];
            x1[m] = hp[1];
            sx[m] = (x0[m].x + x0[m].y + x0[m].z + x0[m].w)
                  + (x1[m].x + x1[m].y + x1[m].z + x1[m].w);
        }
        for (int r = 0; r < R; ++r) {
            const int row = min(row0 + r, N - 1);
            const uint2 wp = *(const device uint2*)(w + size_t(row) * k4 + size_t(c) * 2);
            const float sc = float(scales[size_t(row) * kg + grp]);
            const float bi = float(biases[size_t(row) * kg + grp]);
            const float4 w0 = float4(
                float(wp.x & 0xffu), float((wp.x >> 8) & 0xffu),
                float((wp.x >> 16) & 0xffu), float((wp.x >> 24) & 0xffu)
            );
            const float4 w1 = float4(
                float(wp.y & 0xffu), float((wp.y >> 8) & 0xffu),
                float((wp.y >> 16) & 0xffu), float((wp.y >> 24) & 0xffu)
            );
            for (int m = 0; m < M; ++m) {
                const float dw = dot(x0[m], w0) + dot(x1[m], w1);
                acc[r][m] += fma(dw, sc, sx[m] * bi);
            }
        }
    }
    const float cap = softcap[0];
    for (int r = 0; r < R; ++r) {
        for (int m = 0; m < M; ++m) {
            float total = simd_sum(acc[r][m]);
            if (cap > 0.0f) {
                total = metal::precise::tanh(total / cap) * cap;
            }
            if (lane == 0 && row0 + r < N) out[size_t(m) * N + row0 + r] = total;
        }
    }
"""

/// E-056: Multi-Row (`M = 3...8`) `threadgroup`-SRAM Q8 Head GEMM (`~28` regs/thread vs `94+` spilling!).
/// Cooperatively stages `h[0..<M, k0..<k0+256]` ONCE in `6-8 KB` SRAM (`8x` fewer `h` reads & 100% occupancy!).
private let q8HeadLogitsMultiSource = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int row0 = (int(threadgroup_position_in_grid.x) * SG + int(sg)) * R;
    float acc[R][M];
    for (int r = 0; r < R; ++r)
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;

    threadgroup float4 x_sh[M * 64];
    const size_t k4 = size_t(K / 4);
    const size_t kg = size_t(K / 64);

    for (int k0 = 0; k0 < K; k0 += 256) {
        for (int idx = int(tid); idx < M * 64; idx += SG * 32) {
            const int m = idx >> 6;
            const int v = idx & 63;
            const int ko = k0 + (v << 2);
            x_sh[idx] = (ko < K) ? *(const device float4*)(h + size_t(m) * K + ko) : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int k_lane = k0 + int(lane) * 8;
        if (k_lane < K) {
            const size_t c = size_t(k_lane >> 3);
            const size_t grp = size_t(k_lane >> 6);
            for (int r = 0; r < R; ++r) {
                const int row = min(row0 + r, N - 1);
                const uint2 wp = *(const device uint2*)(w + size_t(row) * k4 + c * 2);
                const float sc = float(scales[size_t(row) * kg + grp]);
                const float bi = float(biases[size_t(row) * kg + grp]);
                const float4 w0 = float4(
                    float(wp.x & 0xffu), float((wp.x >> 8) & 0xffu),
                    float((wp.x >> 16) & 0xffu), float((wp.x >> 24) & 0xffu)
                );
                const float4 w1 = float4(
                    float(wp.y & 0xffu), float((wp.y >> 8) & 0xffu),
                    float((wp.y >> 16) & 0xffu), float((wp.y >> 24) & 0xffu)
                );
                for (int m = 0; m < M; ++m) {
                    const float4 a0 = x_sh[(m << 6) + (lane << 1)];
                    const float4 a1 = x_sh[(m << 6) + (lane << 1) + 1];
                    const float sx = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
                    const float dw = dot(a0, w0) + dot(a1, w1);
                    acc[r][m] += fma(dw, sc, sx * bi);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float cap = softcap[0];
    for (int r = 0; r < R; ++r) {
        for (int m = 0; m < M; ++m) {
            float total = simd_sum(acc[r][m]);
            if (cap > 0.0f) {
                total = metal::precise::tanh(total / cap) * cap;
            }
            if (lane == 0u && row0 + r < N) out[size_t(m) * N + row0 + r] = total;
        }
    }
"""

// MARK: - Kernel 2: Fused BF16 Head -> FP32 Logits + Softcap GEMV

private let bf16HeadLogitsSource = """
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int row0 = (int(threadgroup_position_in_grid.x) * SG + int(sg)) * R;
    if (row0 >= N) return;
    float acc[R][M];
    for (int r = 0; r < R; ++r)
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;

    for (int c = lane; c < K / 8; c += 32) {
        const int k = c * 8;
        float wv[R][8];
        for (int r = 0; r < R; ++r) {
            const int row = min(row0 + r, N - 1);
            auto wp = (const device vec<T, 4>*)(w + size_t(row) * K + k);
            const vec<T, 4> a = wp[0], b = wp[1];
            for (int j = 0; j < 4; ++j) {
                wv[r][j]     = float(a[j]);
                wv[r][j + 4] = float(b[j]);
            }
        }
        for (int m = 0; m < M; ++m) {
            auto hp = (const device float4*)(h + size_t(m) * K + k);
            const float4 x0 = hp[0], x1 = hp[1];
            for (int r = 0; r < R; ++r) {
                acc[r][m] += wv[r][0] * x0.x + wv[r][1] * x0.y + wv[r][2] * x0.z + wv[r][3] * x0.w
                           + wv[r][4] * x1.x + wv[r][5] * x1.y + wv[r][6] * x1.z + wv[r][7] * x1.w;
            }
        }
    }
    const float cap = softcap[0];
    for (int r = 0; r < R; ++r) {
        for (int m = 0; m < M; ++m) {
            float total = simd_sum(acc[r][m]);
            if (cap > 0.0f) {
                total = metal::precise::tanh(total / cap) * cap;
            }
            if (lane == 0 && row0 + r < N) out[size_t(m) * N + row0 + r] = total;
        }
    }
"""

// MARK: - Kernel 3: Global-Only KV8 (group-32 int8 + fp16 scales) Split-K GQA Decode + d_rel + Sinks

private func kv8DecodeSource(final: Bool) -> String {
    """
        constexpr int E = D / 32;
        constexpr int NG = D / 32;
        const int bh = threadgroup_position_in_grid.x;
        const int split = threadgroup_position_in_grid.y;
        const int b = bh / HQ;
        const int h = bh % HQ;
        const int kv_head = h / (HQ / HKV);
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const int S = params[0];
        const int grp = int(lane) / 8;

        threadgroup float bias[R];
        const device T* rq = rel + size_t(bh) * DR;
        for (int d = tid; d < R; d += NSG * 32) {
            float s = 0.0f;
            for (int r = 0; r < DR; r++) {
                s += float(rq[r]) * float(table[r * R + d]);
            }
            bias[d] = float(T(s));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float qv[E];
        for (int i = 0; i < E; i++) {
            qv[i] = float(q[size_t(bh) * D + lane * E + i]) * scale;
        }
        const int per = (S + SPLITS - 1) / SPLITS;
        const int k0 = split * per;
        const int k1 = min(S, k0 + per);
        const size_t kv_base = (size_t(b) * HKV + kv_head);
        const device int8_t* k_head = k_q + kv_base * size_t(strides_meta[0]) + lane * E;
        const device int8_t* v_head = v_q + kv_base * size_t(strides_meta[1]) + lane * E;
        const device half* ks_head = k_s + kv_base * size_t(strides_meta[2]) + grp;
        const device half* vs_head = v_s + kv_base * size_t(strides_meta[3]) + grp;

        float m = -INFINITY;
        float l = 0.0f;
        float acc[E];
        for (int i = 0; i < E; i++) acc[i] = 0.0f;

        for (int j = k0 + int(sg); j < k1; j += NSG) {
            const int d = S - 1 - j;
            const device int8_t* kp = k_head + size_t(j) * D;
            const float ks = float(ks_head[size_t(j) * NG]);
            float s = 0.0f;
            for (int i = 0; i < E; i++) {
                s += qv[i] * float(kp[i]);
            }
            s = simd_sum(s * ks);
            if (d < R) {
                s += bias[d];
            }
            const float mn = max(m, s);
            const float f = fast::exp(m - mn);
            const float p = fast::exp(s - mn);
            l = l * f + p;
            const device int8_t* vp = v_head + size_t(j) * D;
            const float pvs = p * float(vs_head[size_t(j) * NG]);
            for (int i = 0; i < E; i++) {
                acc[i] = acc[i] * f + pvs * float(vp[i]);
            }
            m = mn;
        }

        threadgroup float tm[NSG];
        threadgroup float tl[NSG];
        threadgroup float tacc[NSG * D];
        if (lane == 0) {
            tm[sg] = m;
            tl[sg] = l;
        }
        for (int i = 0; i < E; i++) {
            tacc[sg * D + lane * E + i] = acc[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint t = tid;
        if (t >= D) return;
        float big = -INFINITY;
        for (int g = 0; g < NSG; g++) big = max(big, tm[g]);
    """
        + (final
            ? """
                const float sink = float(sinks[b * sinks_strides[0] + h]);
                big = max(big, sink);
                float total = fast::exp(sink - big);
                float o = 0.0f;
                for (int g = 0; g < NSG; g++) {
                    const float w = fast::exp(tm[g] - big);
                    total += tl[g] * w;
                    o += tacc[g * D + t] * w;
                }
                const float x = float(gate[b * gate_strides[0] + h * D + t]);
                const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
                out[size_t(bh) * D + t] = T(float(T(o / total)) * (x < 0 ? y : 1.0f - y));
            """
            : """
                float total = 0.0f;
                float o = 0.0f;
                for (int g = 0; g < NSG; g++) {
                    const float w = big == -INFINITY ? 0.0f : fast::exp(tm[g] - big);
                    total += tl[g] * w;
                    o += tacc[g * D + t] * w;
                }
                const size_t row = size_t(bh) * SPLITS + split;
                partial[row * D + t] = o;
                if (t == 0) {
                    stats[row * 2] = big;
                    stats[row * 2 + 1] = total;
                }
            """)
}

private let kv8DecodeReduceSource = """
    const int bh = threadgroup_position_in_grid.x;
    const int b = bh / HQ;
    const int h = bh % HQ;
    const uint t = thread_position_in_threadgroup.x;
    const float sink = float(sinks[b * sinks_strides[0] + h]);
    float big = sink;
    for (int s = 0; s < SPLITS; s++) {
        big = max(big, stats[(size_t(bh) * SPLITS + s) * 2]);
    }
    float total = fast::exp(sink - big);
    float o = 0.0f;
    for (int s = 0; s < SPLITS; s++) {
        const size_t row = size_t(bh) * SPLITS + s;
        const float w = fast::exp(stats[row * 2] - big);
        total += stats[row * 2 + 1] * w;
        o += partial[row * D + t] * w;
    }
    const float x = float(gate[b * gate_strides[0] + h * D + t]);
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    out[size_t(bh) * D + t] = T(float(T(o / total)) * (x < 0 ? y : 1.0f - y));
"""

private final class AppleCustomKernels: @unchecked Sendable {
    static let shared = AppleCustomKernels()

    let gatherNVFP4: MLXFast.MLXFastKernel
    let gatherNVFP4GateUpSwiGLU: MLXFast.MLXFastKernel
    let gatherMXFP8: MLXFast.MLXFastKernel
    let gatherMXFP8GateUpSwiGLU: MLXFast.MLXFastKernel
    let bf16HeadLogits: MLXFast.MLXFastKernel
    let q8HeadLogits: MLXFast.MLXFastKernel
    let q8HeadLogitsMulti: MLXFast.MLXFastKernel
    let kv8Single: MLXFast.MLXFastKernel
    let kv8Split: MLXFast.MLXFastKernel
    let kv8Reduce: MLXFast.MLXFastKernel

    private init() {
        gatherNVFP4 = MLXFast.metalKernel(
            name: "gather_nvfp4_qmv_v3",
            inputNames: ["activation", "packed", "scales", "global_scales", "experts"],
            outputNames: ["result"],
            source: gatherNVFP4QMVSource,
            header: nvfp4DecodeHeader
        )
        gatherNVFP4GateUpSwiGLU = MLXFast.metalKernel(
            name: "gather_nvfp4_gate_up_swiglu_v3",
            inputNames: ["activation", "packed", "scales", "global_scales", "softcaps", "experts"],
            outputNames: ["result"],
            source: gatherNVFP4GateUpSwiGLUSource,
            header: nvfp4DecodeHeader
        )
        gatherMXFP8 = MLXFast.metalKernel(
            name: "gather_mxfp8_qmv_v3",
            inputNames: ["activation", "packed", "scales", "experts"],
            outputNames: ["result"],
            source: gatherMXFP8QMVSource,
            header: nvfp4DecodeHeader
        )
        gatherMXFP8GateUpSwiGLU = MLXFast.metalKernel(
            name: "gather_mxfp8_gate_up_swiglu_v3",
            inputNames: ["activation", "packed", "scales", "softcaps", "experts"],
            outputNames: ["result"],
            source: gatherMXFP8GateUpSwiGLUSource,
            header: nvfp4DecodeHeader
        )
        bf16HeadLogits = MLXFast.metalKernel(
            name: "inkling2_bf16_head_fp32_logits",
            inputNames: ["h", "w", "softcap"],
            outputNames: ["out"],
            source: bf16HeadLogitsSource
        )
        q8HeadLogits = MLXFast.metalKernel(
            name: "inkling2_q8_head_fp32_logits",
            inputNames: ["h", "w", "scales", "biases", "softcap"],
            outputNames: ["out"],
            source: q8HeadLogitsSource
        )
        q8HeadLogitsMulti = MLXFast.metalKernel(
            name: "inkling2_q8_head_fp32_logits_multi",
            inputNames: ["h", "w", "scales", "biases", "softcap"],
            outputNames: ["out"],
            source: q8HeadLogitsMultiSource
        )
        let kvInputs = [
            "q", "k_q", "k_s", "v_q", "v_s", "rel", "table", "sinks", "gate", "params", "scale",
            "strides_meta",
        ]
        kv8Single = MLXFast.metalKernel(
            name: "inkling2_decode_attention_q8",
            inputNames: kvInputs,
            outputNames: ["out"],
            source: kv8DecodeSource(final: true),
            ensureRowContiguous: false
        )
        kv8Split = MLXFast.metalKernel(
            name: "inkling2_decode_attention_q8_split",
            inputNames: kvInputs,
            outputNames: ["partial", "stats"],
            source: kv8DecodeSource(final: false),
            ensureRowContiguous: false
        )
        kv8Reduce = MLXFast.metalKernel(
            name: "inkling2_decode_attention_q8_reduce",
            inputNames: ["partial", "stats", "sinks", "gate"],
            outputNames: ["out"],
            source: kv8DecodeReduceSource,
            ensureRowContiguous: false
        )
    }
}

/// Verify-shared NVFP4 gathered matrix-vector multiply for Apple Silicon (M3 Max Metal 3/4).
///
/// - Parameters:
///   - x: `[B, 1, 1, K]` (shared input per token) or `[B, topK, 1, K]` (per-route input).
///   - weight: `[E, N, K/8]` `uint32` packed FP4 E2M1.
///   - scales: `[E, N, K/16]` `uint8` FP8 E4M3FN.
///   - globalScale: optional `[E]` `float32` per-expert outer scale.
///   - indices: `[B, topK]` `uint32` or `int32` expert IDs (`B * topK <= 32`).
///   - outputDType: `.bfloat16` or `.float32`.
public func gatherNVFP4QMV(
    x: MLXArray,
    weight: MLXArray,
    scales: MLXArray,
    globalScale: MLXArray?,
    indices: MLXArray,
    outputDType: DType = .bfloat16
) -> MLXArray? {
    guard Device.defaultDevice().deviceType == .gpu,
        x.ndim == 4, x.dim(2) == 1,
        indices.ndim == 2, indices.dim(0) == x.dim(0),
        weight.ndim == 3, weight.dtype == .uint32,
        scales.ndim == 3, scales.dtype == .uint8
    else { return nil }

    let rows = indices.dim(0)
    let topK = indices.dim(1)
    let width = x.dim(3)
    let routes = rows * topK
    guard rows >= 1, topK >= 1, routes <= 64,
        width > 0, width % 16 == 0,
        x.dim(1) == 1 || x.dim(1) == topK,
        weight.dim(2) == width / 8,
        scales.dim(2) == width / 16
    else { return nil }

    let experts = weight.dim(0)
    let channels = weight.dim(1)
    let routesPerVector = x.dim(1) == 1 ? topK : 1
    let outputs = x.dim(1) == 1 ? 2 : 4
    let workers = 128
    let tile = outputs * (workers / 32)
    let groups = (channels + tile - 1) / tile

    let gsFlat: MLXArray
    let hasGlobal: Bool
    if let g = globalScale {
        gsFlat = contiguous(g.reshaped(-1).asType(.float32))
        hasGlobal = true
    } else {
        gsFlat = MLXArray.ones([1], dtype: .float32)
        hasGlobal = false
    }

    let act = contiguous(x.reshaped(-1, width))
    let idxU32 = contiguous(indices.reshaped(-1).asType(.uint32))
    let out = AppleCustomKernels.shared.gatherNVFP4(
        [act, weight, scales, gsFlat, idxU32],
        template: [
            ("TIn", act.dtype),
            ("TOut", outputDType),
            ("Width", width),
            ("Channels", channels),
            ("Experts", experts),
            ("Routes", routes),
            ("RowStep", routesPerVector),
            ("Outputs", outputs),
            ("Workers", workers),
            ("HasGlobal", hasGlobal),
        ],
        grid: (groups * workers, routes, 1),
        threadGroup: (workers, 1, 1),
        outputShapes: [[rows, topK, 1, channels]],
        outputDTypes: [outputDType]
    )[0]
    return out
}

/// Fused interleaved NVFP4 `gate_up_proj` + exact `softcap(gate) * sigmoid(gate) * softcap(up)` kernel!
/// Eliminates the `[B, topK, 1, 2*H]` intermediate tensor write/read and separate SwiGLU kernel launch.
public func gatherNVFP4GateUpSwiGLU(
    x: MLXArray,
    weight: MLXArray,
    scales: MLXArray,
    globalScale: MLXArray?,
    indices: MLXArray,
    gateSoftcap: Float,
    upSoftcap: Float,
    outputDType: DType = .bfloat16
) -> MLXArray? {
    guard Device.defaultDevice().deviceType == .gpu,
        x.ndim == 4, x.dim(1) == 1, x.dim(2) == 1,
        indices.ndim == 2, indices.dim(0) == x.dim(0),
        weight.ndim == 3, weight.dtype == .uint32,
        scales.ndim == 3, scales.dtype == .uint8,
        weight.dim(1) % 2 == 0
    else { return nil }

    let rows = indices.dim(0)
    let topK = indices.dim(1)
    let width = x.dim(3)
    let routes = rows * topK
    guard rows >= 1, topK >= 1, routes <= 64,
        width > 0, width % 16 == 0,
        weight.dim(2) == width / 8,
        scales.dim(2) == width / 16
    else { return nil }

    let experts = weight.dim(0)
    let channels = weight.dim(1) / 2
    let outputs = 2
    let workers = 128
    let tile = outputs * (workers / 32)
    let groups = (channels + tile - 1) / tile

    let gsFlat: MLXArray
    let hasGlobal: Bool
    if let g = globalScale {
        gsFlat = contiguous(g.reshaped(-1).asType(.float32))
        hasGlobal = true
    } else {
        gsFlat = MLXArray.ones([1], dtype: .float32)
        hasGlobal = false
    }

    let act = contiguous(x.reshaped(-1, width))
    let idxU32 = contiguous(indices.reshaped(-1).asType(.uint32))
    let caps = MLXArray([gateSoftcap, upSoftcap])
    return AppleCustomKernels.shared.gatherNVFP4GateUpSwiGLU(
        [act, weight, scales, gsFlat, caps, idxU32],
        template: [
            ("TIn", act.dtype),
            ("TOut", outputDType),
            ("Width", width),
            ("Channels", channels),
            ("Experts", experts),
            ("Routes", routes),
            ("RowStep", topK),
            ("Outputs", outputs),
            ("Workers", workers),
            ("HasGlobal", hasGlobal),
        ],
        grid: (groups * workers, routes, 1),
        threadGroup: (workers, 1, 1),
        outputShapes: [[rows, topK, 1, channels]],
        outputDTypes: [outputDType]
    )[0]
}

/// Verify-shared MXFP8 v3 (`uint2` + `ue8m0` + 64-route SIMD ballot) gathered QMV for L20–23 (`136.01 dB` IEEE-754 FP64!).
public func gatherMXFP8QMV(
    x: MLXArray,
    weight: MLXArray,
    scales: MLXArray,
    indices: MLXArray,
    outputDType: DType = .bfloat16
) -> MLXArray? {
    guard Device.defaultDevice().deviceType == .gpu,
        x.ndim == 4, x.dim(2) == 1,
        indices.ndim == 2, indices.dim(0) == x.dim(0),
        weight.ndim == 3, weight.dtype == .uint32,
        scales.ndim == 3, scales.dtype == .uint8
    else { return nil }

    let rows = indices.dim(0)
    let topK = indices.dim(1)
    let width = x.dim(3)
    let routes = rows * topK
    guard rows >= 1, topK >= 1, routes <= 64,
        width > 0, width % 32 == 0,
        x.dim(1) == 1 || x.dim(1) == topK,
        weight.dim(2) == width / 4,
        scales.dim(2) == width / 32
    else { return nil }

    let experts = weight.dim(0)
    let channels = weight.dim(1)
    let routesPerVector = x.dim(1) == 1 ? topK : 1
    let outputs = x.dim(1) == 1 ? 2 : 4
    let workers = 128
    let tile = outputs * (workers / 32)
    let groups = (channels + tile - 1) / tile

    let act = contiguous(x.reshaped(-1, width))
    let idxU32 = contiguous(indices.reshaped(-1).asType(.uint32))
    return AppleCustomKernels.shared.gatherMXFP8(
        [act, weight, scales, idxU32],
        template: [
            ("TIn", act.dtype),
            ("TOut", outputDType),
            ("Width", width),
            ("Channels", channels),
            ("Experts", experts),
            ("Routes", routes),
            ("RowStep", routesPerVector),
            ("Outputs", outputs),
            ("Workers", workers),
        ],
        grid: (groups * workers, routes, 1),
        threadGroup: (workers, 1, 1),
        outputShapes: [[rows, topK, 1, channels]],
        outputDTypes: [outputDType]
    )[0]
}

/// Fused interleaved MXFP8 `gate_up_proj` + exact `softcap(gate) * sigmoid(gate) * softcap(up)` kernel (`L20–23`).
public func gatherMXFP8GateUpSwiGLU(
    x: MLXArray,
    weight: MLXArray,
    scales: MLXArray,
    indices: MLXArray,
    gateSoftcap: Float,
    upSoftcap: Float,
    outputDType: DType = .bfloat16
) -> MLXArray? {
    guard Device.defaultDevice().deviceType == .gpu,
        x.ndim == 4, x.dim(1) == 1, x.dim(2) == 1,
        indices.ndim == 2, indices.dim(0) == x.dim(0),
        weight.ndim == 3, weight.dtype == .uint32,
        scales.ndim == 3, scales.dtype == .uint8,
        weight.dim(1) % 2 == 0
    else { return nil }

    let rows = indices.dim(0)
    let topK = indices.dim(1)
    let width = x.dim(3)
    let routes = rows * topK
    guard rows >= 1, topK >= 1, routes <= 64,
        width > 0, width % 32 == 0,
        weight.dim(2) == width / 4,
        scales.dim(2) == width / 32
    else { return nil }

    let experts = weight.dim(0)
    let channels = weight.dim(1) / 2
    let outputs = 2
    let workers = 128
    let tile = outputs * (workers / 32)
    let groups = (channels + tile - 1) / tile

    let act = contiguous(x.reshaped(-1, width))
    let idxU32 = contiguous(indices.reshaped(-1).asType(.uint32))
    let caps = MLXArray([gateSoftcap, upSoftcap])
    return AppleCustomKernels.shared.gatherMXFP8GateUpSwiGLU(
        [act, weight, scales, caps, idxU32],
        template: [
            ("TIn", act.dtype),
            ("TOut", outputDType),
            ("Width", width),
            ("Channels", channels),
            ("Experts", experts),
            ("Routes", routes),
            ("RowStep", topK),
            ("Outputs", outputs),
            ("Workers", workers),
        ],
        grid: (groups * workers, routes, 1),
        threadGroup: (workers, 1, 1),
        outputShapes: [[rows, topK, 1, channels]],
        outputDTypes: [outputDType]
    )[0]
}

/// Fused Q8 (g=64 affine) -> FP32 `lm_head` GEMV (+ optional `tanh` softcap), 133.83 dB IEEE-754 FP64 verified!
public func q8HeadFP32Logits(
    hidden: MLXArray,
    weight: MLXArray,
    scales: MLXArray,
    biases: MLXArray,
    softcap: Float = 0
) -> MLXArray {
    let origLeading = Array(hidden.shape.dropLast())
    let k = hidden.dim(-1)
    let m = hidden.size / k
    let n = weight.dim(0)
    precondition(k % 64 == 0 && weight.dim(1) == k / 4 && scales.dim(1) == k / 64 && biases.dim(1) == k / 64)
    let sg = 8
    let h32 = contiguous(hidden.reshaped(m, k).asType(.float32))
    let out: MLXArray
    if m >= 3 && m <= 8 {
        let r = 2
        let rowsPerTG = r * sg
        out = AppleCustomKernels.shared.q8HeadLogitsMulti(
            [h32, weight, scales, biases, MLXArray([softcap])],
            template: [("M", m), ("K", k), ("N", n), ("R", r), ("SG", sg)],
            grid: (((n + rowsPerTG - 1) / rowsPerTG) * 32 * sg, 1, 1),
            threadGroup: (32 * sg, 1, 1),
            outputShapes: [[m, n]],
            outputDTypes: [.float32]
        )[0]
    } else {
        let r = 4
        let rowsPerTG = r * sg
        out = AppleCustomKernels.shared.q8HeadLogits(
            [h32, weight, scales, biases, MLXArray([softcap])],
            template: [("M", m), ("K", k), ("N", n), ("R", r), ("SG", sg)],
            grid: (((n + rowsPerTG - 1) / rowsPerTG) * 32 * sg, 1, 1),
            threadGroup: (32 * sg, 1, 1),
            outputShapes: [[m, n]],
            outputDTypes: [.float32]
        )[0]
    }
    return out.reshaped(origLeading + [n])
}

/// Fused BF16->FP32 `lm_head` GEMV (+ optional `tanh` softcap) without an FP32 weight copy.
public func bf16HeadFP32Logits(
    hidden: MLXArray,
    weight: MLXArray,
    softcap: Float = 0
) -> MLXArray {
    let origLeading = Array(hidden.shape.dropLast())
    let k = hidden.dim(-1)
    let m = hidden.size / k
    let n = weight.dim(0)
    precondition(k % 8 == 0 && weight.dim(1) == k)
    let r = 4
    let sg = 8
    let rowsPerTG = r * sg
    let h32 = contiguous(hidden.reshaped(m, k).asType(.float32))
    let out = AppleCustomKernels.shared.bf16HeadLogits(
        [h32, weight, MLXArray([softcap])],
        template: [
            ("T", weight.dtype), ("M", m), ("K", k), ("N", n), ("R", r), ("SG", sg),
        ],
        grid: (((n + rowsPerTG - 1) / rowsPerTG) * 32 * sg, 1, 1),
        threadGroup: (32 * sg, 1, 1),
        outputShapes: [[m, n]],
        outputDTypes: [.float32]
    )[0]
    return out.reshaped(origLeading + [n])
}

/// Symmetric group-32 int8 quantization with FP16 scales for Global KV8 cache (`D % 32 == 0`).
public func quantizeKV8Group32(_ x: MLXArray) -> (quantized: MLXArray, scales: MLXArray) {
    let shape = x.shape
    let d = shape.last!
    precondition(d % 32 == 0)
    let ng = d / 32
    let grouped = x.asType(.float32).reshaped(Array(shape.dropLast()) + [ng, 32])
    let absMax = abs(grouped).max(axis: -1, keepDims: true)
    let scalesF32 = maximum(absMax / Float(127.0), Float(1e-6))
    let scalesF16 = scalesF32.asType(.float16)
    let q = clip(round(grouped / scalesF16.asType(.float32)), min: Float(-127), max: Float(127))
        .asType(.int8)
        .reshaped(shape)
    return (contiguous(q), contiguous(scalesF16.squeezed(axis: -1)))
}

/// Global-Only Split-K GQA decode attention directly over KV8 (`int8` + group-32 FP16 scales).
public func decodeAttentionKV8(
    q: MLXArray,
    kQuant: MLXArray,
    kScales: MLXArray,
    vQuant: MLXArray,
    vScales: MLXArray,
    relative: MLXArray,
    table: MLXArray,
    sinks: MLXArray,
    gate: MLXArray,
    scale: Float,
    validKeys: Int
) -> MLXArray {
    let (b, hq, d) = (q.dim(0), q.dim(1), q.dim(2))
    let hkv = kQuant.dim(1)
    let capS = kQuant.dim(2)
    let ng = d / 32
    let splits = validKeys <= 2048 ? 1 : min(32, (validKeys + 1023) / 1024)
    let simdgroups = 32
    let params = MLXArray([Int32(validKeys)])
    let stridesMeta = MLXArray([
        Int32(capS * d), Int32(capS * d), Int32(capS * ng), Int32(capS * ng),
    ])
    let inputs: [MLXArray] = [
        contiguous(q), contiguous(kQuant), contiguous(kScales),
        contiguous(vQuant), contiguous(vScales),
        contiguous(relative), contiguous(table), sinks, gate, params,
        MLXArray(scale), stridesMeta,
    ]
    let template: [(String, any KernelTemplateArg)] = [
        ("T", q.dtype), ("D", d), ("HQ", hq), ("HKV", hkv),
        ("R", table.dim(1)), ("DR", table.dim(0)),
        ("NSG", simdgroups), ("SPLITS", splits),
    ]
    let kernels = AppleCustomKernels.shared
    if splits == 1 {
        return kernels.kv8Single(
            inputs, template: template,
            grid: (b * hq * simdgroups * 32, 1, 1),
            threadGroup: (simdgroups * 32, 1, 1),
            outputShapes: [[b, hq * d]],
            outputDTypes: [q.dtype]
        )[0]
    }
    let partial = kernels.kv8Split(
        inputs, template: template,
        grid: (b * hq * simdgroups * 32, splits, 1),
        threadGroup: (simdgroups * 32, 1, 1),
        outputShapes: [[b * hq * splits, d], [b * hq * splits, 2]],
        outputDTypes: [.float32, .float32]
    )
    return kernels.kv8Reduce(
        [partial[0], partial[1], sinks, gate],
        template: [("T", q.dtype), ("D", d), ("HQ", hq), ("SPLITS", splits)],
        grid: (b * hq * d, 1, 1),
        threadGroup: (d, 1, 1),
        outputShapes: [[b, hq * d]],
        outputDTypes: [q.dtype]
    )[0]
}
