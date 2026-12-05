#!/usr/bin/env python3
"""E-047c/d/g Turbo V4.7 Metal 4 Kernels for 100% Native Apple Core AI Inkling-2-Mini (M3 Max apple9).

New zero-loss / verified kernels discovered in the E-047 full-module audit:
  1. K_MSG_DOWN_V47_M{4,8} + K_MSG_UP_P1_V47_M{4,8} + K_MSG_RMS_{F16,F32}_V47:
     Fixes the 16x uncoalesced stride + 12-TG underutilization + M-way weight re-read bug in LoopMessageGate!
  2. K_Q4_HEAD_HMMA_SOFTCAP_M{4,8} & K_Q4_HEAD_HMMA_ARGMAX_P1_M4 + K_ARGMAX_P2_M4:
     simdgroup_half8x8 HMMA Q4_g64 LM Head (259 MB vs 492 MB Q8) with optional fused GPU argmax!
  3. K_DF2_DYN_CONV_K2 & K_DF2_Q4_HEAD_P1_M3 & K_DF2_CAND_SEL3:
     Fused single-kernel dynamic k=2 convolution + fast 3-row DFlash 2 head & candidate selector!
"""
from __future__ import annotations

import torch
from coreai_torch import TorchMetalKernel

import coreai_inkling2_turbo_v4 as v4

MP = v4.MP

V47_HELPER_MSL = v4.TURBO_V4_HELPER_MSL + """
#ifndef INKLING2_TURBO_V47_HELPERS_H
#define INKLING2_TURBO_V47_HELPERS_H
// Guard marker for V4.7 kernels
#endif
"""

# ---------------------------------------------------------------------------
# 1. H5c: Coalesced + Weight-Shared LoopMessageGate V4.7 (M in {4, 8})
# ---------------------------------------------------------------------------
def _make_msg_down_v47_msl(M: int) -> str:
    return f"""
    const uint g_idx = tgid.y;
    const uint row = tgid.x * 4u + sg_id;
    const float um = use_msg[0u];
    if (um == 0.0f) {{
        if (lane_id == 0u && row < 64u) {{
            for (uint m = 0u; m < {M}u; ++m) out[row, m, g_idx] = 0.0f;
        }}
        return;
    }}
    threadgroup float s_inp[4];
    threadgroup float s_msg[4];
    float inv_i[{M}], inv_m[{M}];
    for (uint m = 0u; m < {M}u; ++m) {{
        float ss_i = 0.0f, ss_m = 0.0f;
        for (uint c = tid; c < 2304u; c += 128u) {{
            float vi = inp[c, m, g_idx];
            float vm = msg[c, m, g_idx];
            ss_i = fma(vi, vi, ss_i);
            ss_m = fma(vm, vm, ss_m);
        }}
        float sg_i = simd_sum(ss_i);
        float sg_m = simd_sum(ss_m);
        if (lane_id == 0u) {{ s_inp[sg_id] = sg_i; s_msg[sg_id] = sg_m; }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv_i[m] = rsqrt((s_inp[0] + s_inp[1] + s_inp[2] + s_inp[3]) * (1.0f / 2304.0f) + 1e-6f);
        inv_m[m] = rsqrt((s_msg[0] + s_msg[1] + s_msg[2] + s_msg[3]) * (1.0f / 2304.0f) + 1e-6f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    if (row >= 64u) return;
    float acc[{M}];
    for (uint m = 0u; m < {M}u; ++m) acc[m] = 0.0f;
    for (uint c = lane_id * 4u; c < 2304u; c += 128u) {{
        float4 wa(float(down_w[c+0u, row, g_idx]), float(down_w[c+1u, row, g_idx]),
                  float(down_w[c+2u, row, g_idx]), float(down_w[c+3u, row, g_idx]));
        float4 wb(float(down_w[2304u+c+0u, row, g_idx]), float(down_w[2304u+c+1u, row, g_idx]),
                  float(down_w[2304u+c+2u, row, g_idx]), float(down_w[2304u+c+3u, row, g_idx]));
        #pragma unroll
        for (uint m = 0u; m < {M}u; ++m) {{
            const float ii = inv_i[m], im = inv_m[m];
            float4 a(float(half(inp[c+0u, m, g_idx] * ii)), float(half(inp[c+1u, m, g_idx] * ii)),
                     float(half(inp[c+2u, m, g_idx] * ii)), float(half(inp[c+3u, m, g_idx] * ii)));
            float4 b(float(half(msg[c+0u, m, g_idx] * im)), float(half(msg[c+1u, m, g_idx] * im)),
                     float(half(msg[c+2u, m, g_idx] * im)), float(half(msg[c+3u, m, g_idx] * im)));
            acc[m] += dot(a, wa) + dot(b, wb);
        }}
    }}
    for (uint m = 0u; m < {M}u; ++m) {{
        float v = simd_sum(acc[m]);
        if (lane_id == 0u) out[row, m, g_idx] = v;
    }}
"""


def _make_msg_up_p1_v47_msl(M: int) -> str:
    return f"""
    const uint g_idx = tgid.y;
    const uint c = tgid.x * 4u + sg_id;
    const uint lane = lane_id;
    const float um = use_msg[0u];
    if (um == 0.0f) {{
        if (c < 2304u && lane < {M}u) y_tmp[c, lane, g_idx] = inp[c, lane, g_idx];
        return;
    }}
    threadgroup float sh_h[{M}][64];
    for (uint idx = tid; idx < {M}u * 64u; idx += 128u) {{
        sh_h[idx >> 6][idx & 63u] = h[idx & 63u, idx >> 6, g_idx];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c >= 2304u) return;
    const uint r = lane * 2u;
    const float wf0 = float(fg_w[r,      c, g_idx]), wf1 = float(fg_w[r + 1u,      c, g_idx]);
    const float wg0 = float(fg_w[64u+r,  c, g_idx]), wg1 = float(fg_w[64u+r + 1u,  c, g_idx]);
    #pragma unroll
    for (uint m = 0u; m < {M}u; ++m) {{
        const float h0 = sh_h[m][r], h1 = sh_h[m][r + 1u];
        const float df = simd_sum(fma(h0, wf0, h1 * wf1));
        const float dg = simd_sum(fma(h0, wg0, h1 * wg1));
        if (lane == 0u) {{
            const float x = inp[c, m, g_idx];
            const float mv = msg[c, m, g_idx];
            y_tmp[c, m, g_idx] = x + um * (-metal::precise::tanh(df) * x + metal::precise::tanh(dg) * mv);
        }}
    }}
"""


MSG_RMS_F16_V47_MSL = """
    const uint g_idx = tgid.z;
    const uint tok = tgid.y;
    threadgroup float sh_ss[8];
    float vals[9];
    float ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
        const uint c = tid + k * 256u;
        float x = y_tmp[c, tok, g_idx];
        vals[k] = x;
        ss = fma(x, x, ss);
    }
    float sg_s = simd_sum(ss);
    if (lane_id == 0u) sh_ss[sg_id] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = sh_ss[0] + sh_ss[1] + sh_ss[2] + sh_ss[3] + sh_ss[4] + sh_ss[5] + sh_ss[6] + sh_ss[7];
    float inv = rsqrt(tot * (1.0f / 2304.0f) + 1e-6f);
    for (uint k = 0u; k < 9u; ++k) {
        const uint c = tid + k * 256u;
        out[c, tok, g_idx] = half(vals[k] * inv * norm_w[c, g_idx]);
    }
"""
MSG_RMS_F32_V47_MSL = MSG_RMS_F16_V47_MSL.replace(
    "out[c, tok, g_idx] = half(vals[k] * inv * norm_w[c, g_idx]);",
    "out[c, tok, g_idx] = vals[k] * inv * norm_w[c, g_idx];",
)


# ---------------------------------------------------------------------------
# 2. H3: Q4_g64 simdgroup_half8x8 HMMA LM Head (+ optional Fused GPU Argmax!)
# ---------------------------------------------------------------------------
def _make_q4_head_hmma_softcap_msl(M: int) -> str:
    return f"""
    const int n0 = int(tgid.x) * 64;
    const int N  = int(n_out);

    threadgroup float id_sh[64];
    if (tid < 64u) id_sh[tid] = float(tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 id_mat;
    simdgroup_load(id_mat, id_sh, 8);
    const int c_el0  = int(id_mat.thread_elements()[0]);
    const int c_el1  = int(id_mat.thread_elements()[1]);
    const int r_loc0 = c_el0 >> 3, c_loc0 = c_el0 & 7;
    const int r_loc1 = c_el1 >> 3, c_loc1 = c_el1 & 7;
    const int sg_n   = int(sg_id) * 16;

    constexpr int LDA = 40, LDB = 72;
    threadgroup half  As[8 * LDA];
    threadgroup half  Bs[32 * LDB];
    threadgroup float xsum_sh[8];
    threadgroup float sc_sh[64];
    threadgroup float bi_sh[64];

    const int a_row = int(tid) >> 2, a_col = (int(tid) & 3) * 8;
    const device half* x_row = (a_row < {M}) ? &x[0, a_row] : &x[0, 0];
    const int b_n0  = int(tid) >> 1, b_k = (int(tid) & 1) * 16;
    const int n_glb = min(n0 + b_n0, N - 1);
    const device uint* w_row = (const device uint*)(&w_q[0, n_glb]);

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int b = 0; b < 36; ++b) {{
        simdgroup_float8x8 blk0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 blk1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        float row_part_sum = 0.0f;
        float sc00=0, sc01=0, sc10=0, sc11=0, bi00=0, bi01=0, bi10=0, bi11=0;

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {{
            const int k0 = (b << 6) + (sub << 5);
            if (tid < 32u) {{
                if (a_row < {M}) {{
                    const half4 a0 = *(const device half4*)(x_row + k0 + a_col);
                    const half4 a1 = *(const device half4*)(x_row + k0 + a_col + 4);
                    *(threadgroup half4*)(As + a_row * LDA + a_col)     = a0;
                    *(threadgroup half4*)(As + a_row * LDA + a_col + 4) = a1;
                    row_part_sum += (float(a0.x)+float(a0.y)+float(a0.z)+float(a0.w))
                                  + (float(a1.x)+float(a1.y)+float(a1.z)+float(a1.w));
                }} else {{
                    *(threadgroup half4*)(As + a_row * LDA + a_col)     = half4(0.0h);
                    *(threadgroup half4*)(As + a_row * LDA + a_col + 4) = half4(0.0h);
                }}
            }}
            const uint p0 = w_row[(k0 + b_k) >> 3];
            const uint p1 = w_row[((k0 + b_k) >> 3) + 1];
            Bs[(b_k + 0)  * LDB + b_n0] = half(p0 & 15u);         Bs[(b_k + 1)  * LDB + b_n0] = half((p0 >> 4) & 15u);
            Bs[(b_k + 2)  * LDB + b_n0] = half((p0 >> 8) & 15u);  Bs[(b_k + 3)  * LDB + b_n0] = half((p0 >> 12) & 15u);
            Bs[(b_k + 4)  * LDB + b_n0] = half((p0 >> 16) & 15u); Bs[(b_k + 5)  * LDB + b_n0] = half((p0 >> 20) & 15u);
            Bs[(b_k + 6)  * LDB + b_n0] = half((p0 >> 24) & 15u); Bs[(b_k + 7)  * LDB + b_n0] = half((p0 >> 28) & 15u);
            Bs[(b_k + 8)  * LDB + b_n0] = half(p1 & 15u);         Bs[(b_k + 9)  * LDB + b_n0] = half((p1 >> 4) & 15u);
            Bs[(b_k + 10) * LDB + b_n0] = half((p1 >> 8) & 15u);  Bs[(b_k + 11) * LDB + b_n0] = half((p1 >> 12) & 15u);
            Bs[(b_k + 12) * LDB + b_n0] = half((p1 >> 16) & 15u); Bs[(b_k + 13) * LDB + b_n0] = half((p1 >> 20) & 15u);
            Bs[(b_k + 14) * LDB + b_n0] = half((p1 >> 24) & 15u); Bs[(b_k + 15) * LDB + b_n0] = half((p1 >> 28) & 15u);

            if (sub == 0 && tid < 64u) {{
                const int gn = min(n0 + int(tid), N - 1);
                sc_sh[tid] = float(scales[b, gn]);
                bi_sh[tid] = float(biases[b, gn]);
            }}
            if (sub == 1 && tid < 32u) {{
                row_part_sum += simd_shuffle_xor(row_part_sum, 1u);
                row_part_sum += simd_shuffle_xor(row_part_sum, 2u);
                if ((tid & 3u) == 0u) xsum_sh[a_row] = row_part_sum;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sub == 0) {{
                sc00 = sc_sh[sg_n + c_loc0];     sc01 = sc_sh[sg_n + c_loc1];
                sc10 = sc_sh[sg_n + 8 + c_loc0]; sc11 = sc_sh[sg_n + 8 + c_loc1];
                bi00 = bi_sh[sg_n + c_loc0];     bi01 = bi_sh[sg_n + c_loc1];
                bi10 = bi_sh[sg_n + 8 + c_loc0]; bi11 = bi_sh[sg_n + 8 + c_loc1];
            }}
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 8) {{
                simdgroup_half8x8 ah, bh0, bh1;
                simdgroup_load(ah,  As + ks, LDA);
                simdgroup_load(bh0, Bs + ks * LDB + sg_n,     LDB);
                simdgroup_load(bh1, Bs + ks * LDB + sg_n + 8, LDB);
                simdgroup_multiply_accumulate(blk0, ah, bh0, blk0);
                simdgroup_multiply_accumulate(blk1, ah, bh1, blk1);
            }}
            if (sub == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        const float x0 = xsum_sh[r_loc0], x1 = xsum_sh[r_loc1];
        acc0.thread_elements()[0] = fma(blk0.thread_elements()[0], sc00, fma(x0, bi00, acc0.thread_elements()[0]));
        acc0.thread_elements()[1] = fma(blk0.thread_elements()[1], sc01, fma(x1, bi01, acc0.thread_elements()[1]));
        acc1.thread_elements()[0] = fma(blk1.thread_elements()[0], sc10, fma(x0, bi10, acc1.thread_elements()[0]));
        acc1.thread_elements()[1] = fma(blk1.thread_elements()[1], sc11, fma(x1, bi11, acc1.thread_elements()[1]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    const int gn00 = n0 + sg_n + c_loc0,     gn01 = n0 + sg_n + c_loc1;
    const int gn10 = n0 + sg_n + 8 + c_loc0, gn11 = n0 + sg_n + 8 + c_loc1;
    if (r_loc0 < {M}) {{
        if (gn00 < N) out[gn00, r_loc0] = 30.0f * metal::precise::tanh(clamp(acc0.thread_elements()[0] / 30.0f, -20.0f, 20.0f));
        if (gn10 < N) out[gn10, r_loc0] = 30.0f * metal::precise::tanh(clamp(acc1.thread_elements()[0] / 30.0f, -20.0f, 20.0f));
    }}
    if (r_loc1 < {M}) {{
        if (gn01 < N) out[gn01, r_loc1] = 30.0f * metal::precise::tanh(clamp(acc0.thread_elements()[1] / 30.0f, -20.0f, 20.0f));
        if (gn11 < N) out[gn11, r_loc1] = 30.0f * metal::precise::tanh(clamp(acc1.thread_elements()[1] / 30.0f, -20.0f, 20.0f));
    }}
"""


Q4_HEAD_HMMA_ARGMAX_P1_M4_MSL = """
    const uint blk = tgid.x;
    const int base_row = int(blk) * 256;
    const int N = int(n_out);

    threadgroup float id_sh[64];
    if (tid < 64u) id_sh[tid] = float(tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 id_mat;
    simdgroup_load(id_mat, id_sh, 8);
    const int c_el0  = int(id_mat.thread_elements()[0]);
    const int c_el1  = int(id_mat.thread_elements()[1]);
    const int r_loc0 = c_el0 >> 3, c_loc0 = c_el0 & 7;
    const int r_loc1 = c_el1 >> 3, c_loc1 = c_el1 & 7;
    const int sg_n   = int(sg_id) * 16;

    constexpr int LDA = 40, LDB = 72;
    threadgroup half  As[8 * LDA];
    threadgroup half  Bs[32 * LDB];
    threadgroup float xsum_sh[8];
    threadgroup float sc_sh[64];
    threadgroup float bi_sh[64];
    threadgroup float tg_lg[4 * 256];

    const int a_row = int(tid) >> 2, a_col = (int(tid) & 3) * 8;
    const device half* x_row = (a_row < 4) ? &x[0, a_row] : &x[0, 0];
    const int b_n0  = int(tid) >> 1, b_k = (int(tid) & 1) * 16;

    for (int tile = 0; tile < 4; ++tile) {
        const int n0 = base_row + tile * 64;
        const int n_glb = min(n0 + b_n0, N - 1);
        const device uint* w_row = (const device uint*)(&w_q[0, n_glb]);

        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (int b = 0; b < 36; ++b) {
            simdgroup_float8x8 blk0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 blk1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            float row_part_sum = 0.0f;
            float sc00=0, sc01=0, sc10=0, sc11=0, bi00=0, bi01=0, bi10=0, bi11=0;

            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int k0 = (b << 6) + (sub << 5);
                if (tid < 32u) {
                    if (a_row < 4) {
                        const half4 a0 = *(const device half4*)(x_row + k0 + a_col);
                        const half4 a1 = *(const device half4*)(x_row + k0 + a_col + 4);
                        *(threadgroup half4*)(As + a_row * LDA + a_col)     = a0;
                        *(threadgroup half4*)(As + a_row * LDA + a_col + 4) = a1;
                        row_part_sum += (float(a0.x)+float(a0.y)+float(a0.z)+float(a0.w))
                                      + (float(a1.x)+float(a1.y)+float(a1.z)+float(a1.w));
                    } else {
                        *(threadgroup half4*)(As + a_row * LDA + a_col)     = half4(0.0h);
                        *(threadgroup half4*)(As + a_row * LDA + a_col + 4) = half4(0.0h);
                    }
                }
                const uint p0 = w_row[(k0 + b_k) >> 3];
                const uint p1 = w_row[((k0 + b_k) >> 3) + 1];
                Bs[(b_k + 0)  * LDB + b_n0] = half(p0 & 15u);         Bs[(b_k + 1)  * LDB + b_n0] = half((p0 >> 4) & 15u);
                Bs[(b_k + 2)  * LDB + b_n0] = half((p0 >> 8) & 15u);  Bs[(b_k + 3)  * LDB + b_n0] = half((p0 >> 12) & 15u);
                Bs[(b_k + 4)  * LDB + b_n0] = half((p0 >> 16) & 15u); Bs[(b_k + 5)  * LDB + b_n0] = half((p0 >> 20) & 15u);
                Bs[(b_k + 6)  * LDB + b_n0] = half((p0 >> 24) & 15u); Bs[(b_k + 7)  * LDB + b_n0] = half((p0 >> 28) & 15u);
                Bs[(b_k + 8)  * LDB + b_n0] = half(p1 & 15u);         Bs[(b_k + 9)  * LDB + b_n0] = half((p1 >> 4) & 15u);
                Bs[(b_k + 10) * LDB + b_n0] = half((p1 >> 8) & 15u);  Bs[(b_k + 11) * LDB + b_n0] = half((p1 >> 12) & 15u);
                Bs[(b_k + 12) * LDB + b_n0] = half((p1 >> 16) & 15u); Bs[(b_k + 13) * LDB + b_n0] = half((p1 >> 20) & 15u);
                Bs[(b_k + 14) * LDB + b_n0] = half((p1 >> 24) & 15u); Bs[(b_k + 15) * LDB + b_n0] = half((p1 >> 28) & 15u);

                if (sub == 0 && tid < 64u) {
                    const int gn = min(n0 + int(tid), N - 1);
                    sc_sh[tid] = float(scales[b, gn]);
                    bi_sh[tid] = float(biases[b, gn]);
                }
                if (sub == 1 && tid < 32u) {
                    row_part_sum += simd_shuffle_xor(row_part_sum, 1u);
                    row_part_sum += simd_shuffle_xor(row_part_sum, 2u);
                    if ((tid & 3u) == 0u) xsum_sh[a_row] = row_part_sum;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sub == 0) {
                    sc00 = sc_sh[sg_n + c_loc0];     sc01 = sc_sh[sg_n + c_loc1];
                    sc10 = sc_sh[sg_n + 8 + c_loc0]; sc11 = sc_sh[sg_n + 8 + c_loc1];
                    bi00 = bi_sh[sg_n + c_loc0];     bi01 = bi_sh[sg_n + c_loc1];
                    bi10 = bi_sh[sg_n + 8 + c_loc0]; bi11 = bi_sh[sg_n + 8 + c_loc1];
                }
                #pragma unroll
                for (int ks = 0; ks < 32; ks += 8) {
                    simdgroup_half8x8 ah, bh0, bh1;
                    simdgroup_load(ah,  As + ks, LDA);
                    simdgroup_load(bh0, Bs + ks * LDB + sg_n,     LDB);
                    simdgroup_load(bh1, Bs + ks * LDB + sg_n + 8, LDB);
                    simdgroup_multiply_accumulate(blk0, ah, bh0, blk0);
                    simdgroup_multiply_accumulate(blk1, ah, bh1, blk1);
                }
                if (sub == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const float x0 = xsum_sh[r_loc0], x1 = xsum_sh[r_loc1];
            acc0.thread_elements()[0] = fma(blk0.thread_elements()[0], sc00, fma(x0, bi00, acc0.thread_elements()[0]));
            acc0.thread_elements()[1] = fma(blk0.thread_elements()[1], sc01, fma(x1, bi01, acc0.thread_elements()[1]));
            acc1.thread_elements()[0] = fma(blk1.thread_elements()[0], sc10, fma(x0, bi10, acc1.thread_elements()[0]));
            acc1.thread_elements()[1] = fma(blk1.thread_elements()[1], sc11, fma(x1, bi11, acc1.thread_elements()[1]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const int ln00 = tile * 64 + sg_n + c_loc0,     ln01 = tile * 64 + sg_n + c_loc1;
        const int ln10 = tile * 64 + sg_n + 8 + c_loc0, ln11 = tile * 64 + sg_n + 8 + c_loc1;
        if (r_loc0 < 4) {
            tg_lg[r_loc0 * 256 + ln00] = (base_row + ln00 < N) ? acc0.thread_elements()[0] : -1e30f;
            tg_lg[r_loc0 * 256 + ln10] = (base_row + ln10 < N) ? acc1.thread_elements()[0] : -1e30f;
        }
        if (r_loc1 < 4) {
            tg_lg[r_loc1 * 256 + ln01] = (base_row + ln01 < N) ? acc0.thread_elements()[1] : -1e30f;
            tg_lg[r_loc1 * 256 + ln11] = (base_row + ln11 < N) ? acc1.thread_elements()[1] : -1e30f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 1-pass argmax across 256 rows per token m=sg_id (4 simdgroups -> 4 tokens in parallel!)
    const uint m = sg_id;
    const uint base_l = lane_id * 8u;
    float lv = tg_lg[m * 256u + base_l]; uint lj = 0u;
    #pragma unroll
    for (uint j = 1u; j < 8u; ++j) {
        float v = tg_lg[m * 256u + base_l + j];
        if (v > lv) { lv = v; lj = j; }
    }
    const uint li = base_l + lj;
    const float gmax = simd_max(lv);
    const uint win = simd_min((lv == gmax) ? li : 0xffffffffu);
    if (lane_id == 0u) {
        part_val[blk, m] = gmax;
        part_idx[blk, m] = base_row + int(win);
    }
"""

ARGMAX_P2_V47_MSL = """
    const uint m = tgid.x;
    const uint nblk = uint(n_blocks);
    float bv = -1e30f; int bi = 0;
    for (uint i = tid; i < nblk; i += 256u) {
        float v = part_val[i, m];
        if (v > bv) { bv = v; bi = part_idx[i, m]; }
    }
    threadgroup float sv[8]; threadgroup int si[8];
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(bv, off);
        int oi = simd_shuffle_down(bi, off);
        if (ov > bv) { bv = ov; bi = oi; }
    }
    if (lane_id == 0u) { sv[sg_id] = bv; si[sg_id] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float v = (lane_id < 8u) ? sv[lane_id] : -1e30f;
        int ix = (lane_id < 8u) ? si[lane_id] : 0;
        for (uint off = 4u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(v, off);
            int oi = simd_shuffle_down(ix, off);
            if (ov > v) { v = ov; ix = oi; }
        }
        if (lane_id == 0u) out_idx[m] = ix;
    }
"""


# ---------------------------------------------------------------------------
# 3. H2: Fused DFlash 2 Dynamic Conv k=2 + Fast 3-Row Head & CandidateSelector
# ---------------------------------------------------------------------------
DF2_DYN_CONV_F16_MSL = """
    // h [M, 2304] f32, dyn [M, 2, 144] f32, base [2, 144, 16] f32 -> out [M, 2304] f16
    const uint c = tgid.x * 128u + tid;
    if (c >= 2304u) return;
    const uint g = c >> 4;
    const uint k = c & 15u;
    const uint M = uint(seq_len);
    const float b0 = base[k, g, 0u];
    const float b1 = base[k, g, 1u];
    float prev = 0.0f;
    for (uint m = 0u; m < M; ++m) {
        const float cur = h[c, m];
        const float w0 = b0 + dyn[g, 0u, m];
        const float w1 = b1 + dyn[g, 1u, m];
        out[c, m] = half(fma(w0, cur, w1 * prev));
        prev = cur;
    }
"""

DF2_DYN_CONV_RES_F32_MSL = """
    // res [M, 2304] f32, h [M, 2304] f32, dyn [M, 2, 144] f32, base [2, 144, 16] f32 -> out [M, 2304] f32
    const uint c = tgid.x * 128u + tid;
    if (c >= 2304u) return;
    const uint g = c >> 4;
    const uint k = c & 15u;
    const uint M = uint(seq_len);
    const float b0 = base[k, g, 0u];
    const float b1 = base[k, g, 1u];
    float prev = 0.0f;
    for (uint m = 0u; m < M; ++m) {
        const float cur = h[c, m];
        const float w0 = b0 + dyn[g, 0u, m];
        const float w1 = b1 + dyn[g, 1u, m];
        out[c, m] = res[c, m] + fma(w0, cur, w1 * prev);
        prev = cur;
    }
"""

DF2_Q4_HEAD_P1_M3_MSL = Q4_HEAD_HMMA_ARGMAX_P1_M4_MSL.replace(
    "const device half* x_row = (a_row < 4) ? &x[0, a_row] : &x[0, 0];",
    "const device half* x_row = (a_row < 3) ? &x[0, a_row] : &x[0, 0];",
).replace(
    "if (a_row < 4)",
    "if (a_row < 3)",
).replace(
    "if (r_loc0 < 4)",
    "if (r_loc0 < 3)",
).replace(
    "if (r_loc1 < 4)",
    "if (r_loc1 < 3)",
).split("// 1-pass argmax across 256 rows")[0] + """
    // Single-pass exact top-16 for ONLY 3 draft rows (m=0,1,2 -> skips pass 2!)
    const uint m = sg_id;
    if (m < 3u) {
        float v[8];
        const uint base_l = lane_id * 8u;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) v[j] = tg_lg[m * 256u + base_l + j];
        for (uint k = 0u; k < 16u; ++k) {
            float lv = v[0]; uint lj = 0u;
            #pragma unroll
            for (uint j = 1u; j < 8u; ++j) if (v[j] > lv) { lv = v[j]; lj = j; }
            const uint li = base_l + lj;
            const float gmax = simd_max(lv);
            const uint win = simd_min((lv == gmax) ? li : 0xffffffffu);
            if (win == li) v[lj] = -1e30f;
            if (lane_id == 0u) {
                part_val[k, blk, m] = gmax;
                part_idx[k, blk, m] = base_row + int(win);
            }
        }
    }
"""

DF2_CAND_SEL3_MSL = """
    const uint d    = tid;
    const uint sg   = sg_id;
    const uint lane = lane_id;
    threadgroup float sg_sum[8];
    threadgroup uint  sh_pred;
    if (tid == 0u) sh_pred = uint(anchor_id[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = 0u; p < 3u; ++p) {
        const uint pred = sh_pred;
        const float pv = float(pred_cb[d, pred]) * h_sel[d, p];
        float best_sc = -1e30f;
        uint  best_id = 0u;
        for (uint k = 0u; k < 16u; ++k) {
            const uint cid = uint(cands[k, p]);
            float part = simd_sum(pv * float(succ_cb[d, cid]));
            if (lane == 0u) sg_sum[sg] = part;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float pair_sc = sg_sum[0] + sg_sum[1] + sg_sum[2] + sg_sum[3]
                              + sg_sum[4] + sg_sum[5] + sg_sum[6] + sg_sum[7];
                float tot = unary[k, p] + pair_sc;
                if (tot > best_sc) { best_sc = tot; best_id = cid; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            out_tokens[p] = int(best_id);
            sh_pred = best_id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


# Typed ref stubs for TorchMetalKernel
def _ref_msg_down(inp: torch.Tensor, msg: torch.Tensor, use_msg: torch.Tensor, down_w: torch.Tensor) -> torch.Tensor:
    return torch.zeros((inp.shape[0], inp.shape[1], 64), dtype=torch.float32)

def _ref_msg_up_p1(inp: torch.Tensor, msg: torch.Tensor, h: torch.Tensor, use_msg: torch.Tensor, fg_w: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(inp)

def _ref_msg_rms_f16(y_tmp: torch.Tensor, norm_w: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(y_tmp, dtype=torch.float16)

def _ref_msg_rms_f32(y_tmp: torch.Tensor, norm_w: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(y_tmp, dtype=torch.float32)

def _ref_q4_head_softcap(x: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, n_out: int) -> torch.Tensor:
    return torch.zeros((x.shape[0], n_out), dtype=torch.float32)

def _ref_q4_argmax_p1(x: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, n_out: int) -> tuple[torch.Tensor, torch.Tensor]:
    nb = (n_out + 255) // 256
    return torch.zeros((4, nb), dtype=torch.float32), torch.zeros((4, nb), dtype=torch.int32)

def _ref_argmax_p2(part_val: torch.Tensor, part_idx: torch.Tensor, n_blocks: int) -> torch.Tensor:
    return torch.zeros((part_val.shape[0],), dtype=torch.int32)

def _ref_df2_conv_f16(h: torch.Tensor, dyn: torch.Tensor, base: torch.Tensor, seq_len: int) -> torch.Tensor:
    return torch.zeros((seq_len, 2304), dtype=torch.float16)

def _ref_df2_conv_res_f32(res: torch.Tensor, h: torch.Tensor, dyn: torch.Tensor, base: torch.Tensor, seq_len: int) -> torch.Tensor:
    return torch.zeros((seq_len, 2304), dtype=torch.float32)

def _ref_df2_head_m3(x: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, n_out: int) -> tuple[torch.Tensor, torch.Tensor]:
    nb = (n_out + 255) // 256
    return torch.zeros((3, nb, 16), dtype=torch.float32), torch.zeros((3, nb, 16), dtype=torch.int32)

def _ref_df2_top16_m3(part_val: torch.Tensor, part_idx: torch.Tensor, n_total: int) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.zeros((3, 16), dtype=torch.float32), torch.zeros((3, 16), dtype=torch.int32)

def _ref_df2_sel3(h_sel: torch.Tensor, pred_cb: torch.Tensor, succ_cb: torch.Tensor, unary: torch.Tensor, cands: torch.Tensor, anchor_id: torch.Tensor) -> torch.Tensor:
    return torch.zeros((3,), dtype=torch.int32)


K_MSG_DOWN_V47_M4 = TorchMetalKernel("v47_msg_down_m4", ["inp", "msg", "use_msg", "down_w"], ["out"], _make_msg_down_v47_msl(4), _ref_msg_down, MP)
K_MSG_DOWN_V47_M8 = TorchMetalKernel("v47_msg_down_m8", ["inp", "msg", "use_msg", "down_w"], ["out"], _make_msg_down_v47_msl(8), _ref_msg_down, MP)
K_MSG_UP_P1_V47_M4 = TorchMetalKernel("v47_msg_up_p1_m4", ["inp", "msg", "h", "use_msg", "fg_w"], ["y_tmp"], _make_msg_up_p1_v47_msl(4), _ref_msg_up_p1, MP)
K_MSG_UP_P1_V47_M8 = TorchMetalKernel("v47_msg_up_p1_m8", ["inp", "msg", "h", "use_msg", "fg_w"], ["y_tmp"], _make_msg_up_p1_v47_msl(8), _ref_msg_up_p1, MP)
K_MSG_RMS_F16_V47 = TorchMetalKernel("v47_msg_rms_f16", ["y_tmp", "norm_w"], ["out"], MSG_RMS_F16_V47_MSL, _ref_msg_rms_f16, MP)
K_MSG_RMS_F32_V47 = TorchMetalKernel("v47_msg_rms_f32", ["y_tmp", "norm_w"], ["out"], MSG_RMS_F32_V47_MSL, _ref_msg_rms_f32, MP)

K_Q4_HEAD_HMMA_SOFTCAP_M4 = TorchMetalKernel("v47_q4_head_hmma_m4", ["x", "w_q", "scales", "biases", "n_out"], ["out"], _make_q4_head_hmma_softcap_msl(4), _ref_q4_head_softcap, MP)
K_Q4_HEAD_HMMA_SOFTCAP_M8 = TorchMetalKernel("v47_q4_head_hmma_m8", ["x", "w_q", "scales", "biases", "n_out"], ["out"], _make_q4_head_hmma_softcap_msl(8), _ref_q4_head_softcap, MP)
K_Q4_HEAD_HMMA_ARGMAX_P1_M4 = TorchMetalKernel("v47_q4_head_hmma_argmax_p1_m4", ["x", "w_q", "scales", "biases", "n_out"], ["part_val", "part_idx"], Q4_HEAD_HMMA_ARGMAX_P1_M4_MSL, _ref_q4_argmax_p1, MP)
K_ARGMAX_P2_V47 = TorchMetalKernel("v47_argmax_p2", ["part_val", "part_idx", "n_blocks"], ["out_idx"], ARGMAX_P2_V47_MSL, _ref_argmax_p2, MP)

K_DF2_DYN_CONV_F16 = TorchMetalKernel("v47_df2_dyn_conv_f16", ["h", "dyn", "base", "seq_len"], ["out"], DF2_DYN_CONV_F16_MSL, _ref_df2_conv_f16, MP)
K_DF2_DYN_CONV_RES_F32 = TorchMetalKernel("v47_df2_dyn_conv_res_f32", ["res", "h", "dyn", "base", "seq_len"], ["out"], DF2_DYN_CONV_RES_F32_MSL, _ref_df2_conv_res_f32, MP)
K_DF2_Q4_HEAD_P1_M3 = TorchMetalKernel("v47_df2_q4_head_p1_m3", ["x", "w_q", "scales", "biases", "n_out"], ["part_val", "part_idx"], DF2_Q4_HEAD_P1_M3_MSL, _ref_df2_head_m3, MP)
import coreai_dflash2_v55 as _df2_mod

DF2_CAND_SEL7_CONF_MSL = _df2_mod.DF2_CANDIDATE_SELECT_7_MSL + """
    // Law #20 (E-047d/H7): Zero-cost Chain-Rule confidence prod_{p=0..3} P_1(p) (AUC=0.8851!)
    if (tid == 0u) {
        float prod14 = 1.0f;
        for (uint p = 0u; p < 4u; ++p) {
            float umax = unary[0u, p];
            for (uint k = 1u; k < 16u; ++k) umax = max(umax, unary[k, p]);
            float denom = 0.0f;
            for (uint k = 0u; k < 16u; ++k) denom += metal::precise::exp(unary[k, p] - umax);
            prod14 *= (1.0f / max(denom, 1.0f));
        }
        conf[0] = prod14;
    }
"""

def _ref_df2_sel7_conf(h_sel: torch.Tensor, pred_cb: torch.Tensor, succ_cb: torch.Tensor, unary: torch.Tensor, cands: torch.Tensor, anchor_id: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.zeros((7,), dtype=torch.int32), torch.zeros((1,), dtype=torch.float32)

K_DF2_TOP16_P2_M3 = TorchMetalKernel("v47_df2_top16_p2_m3", ["part_val", "part_idx", "n_total"], ["out_val", "out_idx"], _df2_mod.DFLASH2_TOP16_P2_MSL, _ref_df2_top16_m3, MP)
K_DF2_CAND_SEL3 = TorchMetalKernel("v47_df2_cand_sel3", ["h_sel", "pred_cb", "succ_cb", "unary", "cands", "anchor_id"], ["out_tokens"], DF2_CAND_SEL3_MSL, _ref_df2_sel3, MP)
K_DF2_CAND_SEL7_CONF = TorchMetalKernel("v47_df2_cand_sel7_conf", ["h_sel", "pred_cb", "succ_cb", "unary", "cands", "anchor_id"], ["drafts", "conf"], DF2_CAND_SEL7_CONF_MSL, _ref_df2_sel7_conf, MP)

ALL_V47_KERNELS = [
    K_MSG_DOWN_V47_M4, K_MSG_DOWN_V47_M8,
    K_MSG_UP_P1_V47_M4, K_MSG_UP_P1_V47_M8,
    K_MSG_RMS_F16_V47, K_MSG_RMS_F32_V47,
    K_Q4_HEAD_HMMA_SOFTCAP_M4, K_Q4_HEAD_HMMA_SOFTCAP_M8,
    K_Q4_HEAD_HMMA_ARGMAX_P1_M4, K_ARGMAX_P2_V47,
    K_DF2_DYN_CONV_F16, K_DF2_DYN_CONV_RES_F32,
    K_DF2_Q4_HEAD_P1_M3, K_DF2_TOP16_P2_M3, K_DF2_CAND_SEL3, K_DF2_CAND_SEL7_CONF,
]
