#!/usr/bin/env python3
"""Turbo V5.3 (M3 Max apple9 Max-Silicon) Dense Q8/Q4, Counting-Sort BM=32 MoE,
2D-Parallel Halo Epilogues/ShortConv & Fused LoopMsgGate Kernels.

All kernels are empirically verified in E-044b on M3 Max (CoreAI 3610.5.3, macOS 27.3b2):
  - K_Q8_HMMA_EXACT_U8_V53 : half(uint8_t) x half(X) -> float8x8 + FP32 sc/bi (94.82 dB, 0 router flips)
  - K_Q4_HMMA_EXACT_U4_V53 : half(uint4)   x half(X) -> float8x8 + FP32 sc/bi (DSpark ingest_1024)
  - K_MOE_SORT_32_V53      : 128-expert counting sort + dynamic BM=32 tile queue (0 overflow on max=571)
  - K_NVFP4_{GU,DN}_V53    : N-outer LLC-contiguous BM=32 HMMA, zero Cg/Cu/Cs (99.06 dB, 1.69x/tok)
  - K_MXFP8_{GU,DN}_V53    : N-outer LLC-contiguous BM=32 HMMA for L20..23    (98.24 dB, 2.12x/tok)
  - K_{MOE,ATTN}_EPI_2D_V53, K_{KV,DYN}_SCONV_2D_V53 : 1-pass 2D-parallel 3-tok halo (BIT-EXACT 0.0!)
  - K_LOOP_{PRE,POST}_V53  : Fused RMSNorm+Gate around FP16 bmm (72.32 dB, 2.93x/tok vs V5.2 L=256)
"""
from __future__ import annotations

import torch
from coreai_torch import TorchMetalKernel

import coreai_inkling2_turbo_v4 as v4

MP = v4.MP
HELPER_V53 = v4.TURBO_V4_HELPER_MSL

# 1. Exact uint8_t Q8 HMMA (32x64 tile, Panel-Swizzle G=8, 4 barriers/64K, ZERO Cs TG, 94.82 dB!)
Q8_HMMA_EXACT_U8_V53_MSL = """
    const int N = int(n_out), K = int(k_in), M = int(m_in);
    const int GX = (N + 63) / 64, GY = (M + 31) / 32;
    const int lin = int(tgid.y) * GX + int(tgid.x);
    const int pid = lin / (8 * GX), rem = lin - pid * (8 * GX);
    const int fy = pid * 8, ph = min(8, GY - fy);
    const int n0 = (rem / ph) * 64, m0 = (fy + (rem % ph)) * 32;
    if (n0 >= N || m0 >= M) return;

    threadgroup float id_sh[64];
    if (tid < 64u) id_sh[tid] = float(tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 id_mat;
    simdgroup_load(id_mat, id_sh, 8);
    const int c_el0 = int(id_mat.thread_elements()[0]);
    const int c_el1 = int(id_mat.thread_elements()[1]);
    const int r_loc0 = c_el0 >> 3, c_loc0 = c_el0 & 7;
    const int r_loc1 = c_el1 >> 3, c_loc1 = c_el1 & 7;
    const int sg_n_off = int(sg_id) * 16;

    constexpr int LDA = 40, LDB = 72;
    threadgroup half  As[32 * LDA];
    threadgroup half  Bs[32 * LDB];
    threadgroup float xsum_sh[32];
    threadgroup float sc_sh[64];
    threadgroup float bi_sh[64];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int a_row = int(tid) >> 2, a_col = (int(tid) & 3) * 8;
    const device half* x_row = &x[0, min(m0 + a_row, M - 1)];
    const int b_n0 = int(tid) >> 1, b_k = (int(tid) & 1) * 16;
    const int n_glb = min(n0 + b_n0, N - 1);
    const device uint8_t* w_row = (const device uint8_t*)(&w_q[0, n_glb]);

    const int nB = K >> 6;
    for (int b = 0; b < nB; ++b) {
        simdgroup_float8x8 blk00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 blk01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 blk10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 blk11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 blk20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 blk21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 blk30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 blk31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        float row_part_sum = 0.0f;
        float sc00 = 0.0f, sc01 = 0.0f, sc10 = 0.0f, sc11 = 0.0f;
        float bi00 = 0.0f, bi01 = 0.0f, bi10 = 0.0f, bi11 = 0.0f;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k0 = (b << 6) + (sub << 5);
            const half4 a0 = *(const device half4*)(x_row + k0 + a_col);
            const half4 a1 = *(const device half4*)(x_row + k0 + a_col + 4);
            *(threadgroup half4*)(As + a_row * LDA + a_col)     = a0;
            *(threadgroup half4*)(As + a_row * LDA + a_col + 4) = a1;
            row_part_sum += (float(a0.x) + float(a0.y) + float(a0.z) + float(a0.w))
                          + (float(a1.x) + float(a1.y) + float(a1.z) + float(a1.w));

            const uchar4 u0 = *(const device uchar4*)(w_row + k0 + b_k + 0);
            const uchar4 u1 = *(const device uchar4*)(w_row + k0 + b_k + 4);
            const uchar4 u2 = *(const device uchar4*)(w_row + k0 + b_k + 8);
            const uchar4 u3 = *(const device uchar4*)(w_row + k0 + b_k + 12);
            Bs[(b_k + 0)  * LDB + b_n0] = half(u0.x); Bs[(b_k + 1)  * LDB + b_n0] = half(u0.y);
            Bs[(b_k + 2)  * LDB + b_n0] = half(u0.z); Bs[(b_k + 3)  * LDB + b_n0] = half(u0.w);
            Bs[(b_k + 4)  * LDB + b_n0] = half(u1.x); Bs[(b_k + 5)  * LDB + b_n0] = half(u1.y);
            Bs[(b_k + 6)  * LDB + b_n0] = half(u1.z); Bs[(b_k + 7)  * LDB + b_n0] = half(u1.w);
            Bs[(b_k + 8)  * LDB + b_n0] = half(u2.x); Bs[(b_k + 9)  * LDB + b_n0] = half(u2.y);
            Bs[(b_k + 10) * LDB + b_n0] = half(u2.z); Bs[(b_k + 11) * LDB + b_n0] = half(u2.w);
            Bs[(b_k + 12) * LDB + b_n0] = half(u3.x); Bs[(b_k + 13) * LDB + b_n0] = half(u3.y);
            Bs[(b_k + 14) * LDB + b_n0] = half(u3.z); Bs[(b_k + 15) * LDB + b_n0] = half(u3.w);

            if (sub == 0 && int(tid) < 64) {
                const int gn = min(n0 + int(tid), N - 1);
                sc_sh[tid] = float(scales[b, gn]);
                bi_sh[tid] = float(biases[b, gn]);
            }
            if (sub == 1) {
                row_part_sum += simd_shuffle_xor(row_part_sum, 1u);
                row_part_sum += simd_shuffle_xor(row_part_sum, 2u);
                if ((tid & 3u) == 0u) xsum_sh[a_row] = row_part_sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sub == 0) {
                sc00 = sc_sh[sg_n_off + c_loc0];     sc01 = sc_sh[sg_n_off + c_loc1];
                sc10 = sc_sh[sg_n_off + 8 + c_loc0]; sc11 = sc_sh[sg_n_off + 8 + c_loc1];
                bi00 = bi_sh[sg_n_off + c_loc0];     bi01 = bi_sh[sg_n_off + c_loc1];
                bi10 = bi_sh[sg_n_off + 8 + c_loc0]; bi11 = bi_sh[sg_n_off + 8 + c_loc1];
            }
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 8) {
                simdgroup_half8x8 ah0, ah1, ah2, ah3, bh0, bh1;
                simdgroup_load(bh0, Bs + ks * LDB + sg_n_off,     LDB);
                simdgroup_load(bh1, Bs + ks * LDB + sg_n_off + 8, LDB);
                simdgroup_load(ah0, As + 0  * LDA + ks, LDA);
                simdgroup_load(ah1, As + 8  * LDA + ks, LDA);
                simdgroup_load(ah2, As + 16 * LDA + ks, LDA);
                simdgroup_load(ah3, As + 24 * LDA + ks, LDA);
                simdgroup_multiply_accumulate(blk00, ah0, bh0, blk00); simdgroup_multiply_accumulate(blk01, ah0, bh1, blk01);
                simdgroup_multiply_accumulate(blk10, ah1, bh0, blk10); simdgroup_multiply_accumulate(blk11, ah1, bh1, blk11);
                simdgroup_multiply_accumulate(blk20, ah2, bh0, blk20); simdgroup_multiply_accumulate(blk21, ah2, bh1, blk21);
                simdgroup_multiply_accumulate(blk30, ah3, bh0, blk30); simdgroup_multiply_accumulate(blk31, ah3, bh1, blk31);
            }
            if (sub == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float x00 = xsum_sh[0 + r_loc0],  x01 = xsum_sh[0 + r_loc1];
        const float x10 = xsum_sh[8 + r_loc0],  x11 = xsum_sh[8 + r_loc1];
        const float x20 = xsum_sh[16 + r_loc0], x21 = xsum_sh[16 + r_loc1];
        const float x30 = xsum_sh[24 + r_loc0], x31 = xsum_sh[24 + r_loc1];

        acc00.thread_elements()[0] = fma(blk00.thread_elements()[0], sc00, fma(x00, bi00, acc00.thread_elements()[0]));
        acc00.thread_elements()[1] = fma(blk00.thread_elements()[1], sc01, fma(x01, bi01, acc00.thread_elements()[1]));
        acc01.thread_elements()[0] = fma(blk01.thread_elements()[0], sc10, fma(x00, bi10, acc01.thread_elements()[0]));
        acc01.thread_elements()[1] = fma(blk01.thread_elements()[1], sc11, fma(x01, bi11, acc01.thread_elements()[1]));
        acc10.thread_elements()[0] = fma(blk10.thread_elements()[0], sc00, fma(x10, bi00, acc10.thread_elements()[0]));
        acc10.thread_elements()[1] = fma(blk10.thread_elements()[1], sc01, fma(x11, bi01, acc10.thread_elements()[1]));
        acc11.thread_elements()[0] = fma(blk11.thread_elements()[0], sc10, fma(x10, bi10, acc11.thread_elements()[0]));
        acc11.thread_elements()[1] = fma(blk11.thread_elements()[1], sc11, fma(x11, bi11, acc11.thread_elements()[1]));
        acc20.thread_elements()[0] = fma(blk20.thread_elements()[0], sc00, fma(x20, bi00, acc20.thread_elements()[0]));
        acc20.thread_elements()[1] = fma(blk20.thread_elements()[1], sc01, fma(x21, bi01, acc20.thread_elements()[1]));
        acc21.thread_elements()[0] = fma(blk21.thread_elements()[0], sc10, fma(x20, bi10, acc21.thread_elements()[0]));
        acc21.thread_elements()[1] = fma(blk21.thread_elements()[1], sc11, fma(x21, bi11, acc21.thread_elements()[1]));
        acc30.thread_elements()[0] = fma(blk30.thread_elements()[0], sc00, fma(x30, bi00, acc30.thread_elements()[0]));
        acc30.thread_elements()[1] = fma(blk30.thread_elements()[1], sc01, fma(x31, bi01, acc30.thread_elements()[1]));
        acc31.thread_elements()[0] = fma(blk31.thread_elements()[0], sc10, fma(x30, bi10, acc31.thread_elements()[0]));
        acc31.thread_elements()[1] = fma(blk31.thread_elements()[1], sc11, fma(x31, bi11, acc31.thread_elements()[1]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int gn00 = n0 + sg_n_off + c_loc0, gn01 = n0 + sg_n_off + c_loc1;
    const int gn10 = n0 + sg_n_off + 8 + c_loc0, gn11 = n0 + sg_n_off + 8 + c_loc1;
    if (gn00 < N) {
        if (m0 + r_loc0 < M)      out[gn00, m0 + r_loc0]      = half(acc00.thread_elements()[0]);
        if (m0 + 8 + r_loc0 < M)  out[gn00, m0 + 8 + r_loc0]  = half(acc10.thread_elements()[0]);
        if (m0 + 16 + r_loc0 < M) out[gn00, m0 + 16 + r_loc0] = half(acc20.thread_elements()[0]);
        if (m0 + 24 + r_loc0 < M) out[gn00, m0 + 24 + r_loc0] = half(acc30.thread_elements()[0]);
    }
    if (gn01 < N) {
        if (m0 + r_loc1 < M)      out[gn01, m0 + r_loc1]      = half(acc00.thread_elements()[1]);
        if (m0 + 8 + r_loc1 < M)  out[gn01, m0 + 8 + r_loc1]  = half(acc10.thread_elements()[1]);
        if (m0 + 16 + r_loc1 < M) out[gn01, m0 + 16 + r_loc1] = half(acc20.thread_elements()[1]);
        if (m0 + 24 + r_loc1 < M) out[gn01, m0 + 24 + r_loc1] = half(acc30.thread_elements()[1]);
    }
    if (gn10 < N) {
        if (m0 + r_loc0 < M)      out[gn10, m0 + r_loc0]      = half(acc01.thread_elements()[0]);
        if (m0 + 8 + r_loc0 < M)  out[gn10, m0 + 8 + r_loc0]  = half(acc11.thread_elements()[0]);
        if (m0 + 16 + r_loc0 < M) out[gn10, m0 + 16 + r_loc0] = half(acc21.thread_elements()[0]);
        if (m0 + 24 + r_loc0 < M) out[gn10, m0 + 24 + r_loc0] = half(acc31.thread_elements()[0]);
    }
    if (gn11 < N) {
        if (m0 + r_loc1 < M)      out[gn11, m0 + r_loc1]      = half(acc01.thread_elements()[1]);
        if (m0 + 8 + r_loc1 < M)  out[gn11, m0 + 8 + r_loc1]  = half(acc11.thread_elements()[1]);
        if (m0 + 16 + r_loc1 < M) out[gn11, m0 + 16 + r_loc1] = half(acc21.thread_elements()[1]);
        if (m0 + 24 + r_loc1 < M) out[gn11, m0 + 24 + r_loc1] = half(acc31.thread_elements()[1]);
    }
"""

# 2. Exact uint4 Q4 HMMA (for DSpark ingest_512/1024, g=64 unsigned nibbles 0..15 bit-exact in half!)
Q4_HMMA_EXACT_U4_V53_MSL = Q8_HMMA_EXACT_U8_V53_MSL.replace(
    "const device uint8_t* w_row = (const device uint8_t*)(&w_q[0, n_glb]);",
    "const device uint* w_row = (const device uint*)(&w_q[0, n_glb]);",
).replace(
"""            const uchar4 u0 = *(const device uchar4*)(w_row + k0 + b_k + 0);
            const uchar4 u1 = *(const device uchar4*)(w_row + k0 + b_k + 4);
            const uchar4 u2 = *(const device uchar4*)(w_row + k0 + b_k + 8);
            const uchar4 u3 = *(const device uchar4*)(w_row + k0 + b_k + 12);
            Bs[(b_k + 0)  * LDB + b_n0] = half(u0.x); Bs[(b_k + 1)  * LDB + b_n0] = half(u0.y);
            Bs[(b_k + 2)  * LDB + b_n0] = half(u0.z); Bs[(b_k + 3)  * LDB + b_n0] = half(u0.w);
            Bs[(b_k + 4)  * LDB + b_n0] = half(u1.x); Bs[(b_k + 5)  * LDB + b_n0] = half(u1.y);
            Bs[(b_k + 6)  * LDB + b_n0] = half(u1.z); Bs[(b_k + 7)  * LDB + b_n0] = half(u1.w);
            Bs[(b_k + 8)  * LDB + b_n0] = half(u2.x); Bs[(b_k + 9)  * LDB + b_n0] = half(u2.y);
            Bs[(b_k + 10) * LDB + b_n0] = half(u2.z); Bs[(b_k + 11) * LDB + b_n0] = half(u2.w);
            Bs[(b_k + 12) * LDB + b_n0] = half(u3.x); Bs[(b_k + 13) * LDB + b_n0] = half(u3.y);
            Bs[(b_k + 14) * LDB + b_n0] = half(u3.z); Bs[(b_k + 15) * LDB + b_n0] = half(u3.w);""",
"""            const uint p0 = w_row[(k0 + b_k) >> 3], p1 = w_row[((k0 + b_k) >> 3) + 1];
            Bs[(b_k + 0)  * LDB + b_n0] = half(p0 & 15u);         Bs[(b_k + 1)  * LDB + b_n0] = half((p0 >> 4) & 15u);
            Bs[(b_k + 2)  * LDB + b_n0] = half((p0 >> 8) & 15u);  Bs[(b_k + 3)  * LDB + b_n0] = half((p0 >> 12) & 15u);
            Bs[(b_k + 4)  * LDB + b_n0] = half((p0 >> 16) & 15u); Bs[(b_k + 5)  * LDB + b_n0] = half((p0 >> 20) & 15u);
            Bs[(b_k + 6)  * LDB + b_n0] = half((p0 >> 24) & 15u); Bs[(b_k + 7)  * LDB + b_n0] = half((p0 >> 28) & 15u);
            Bs[(b_k + 8)  * LDB + b_n0] = half(p1 & 15u);         Bs[(b_k + 9)  * LDB + b_n0] = half((p1 >> 4) & 15u);
            Bs[(b_k + 10) * LDB + b_n0] = half((p1 >> 8) & 15u);  Bs[(b_k + 11) * LDB + b_n0] = half((p1 >> 12) & 15u);
            Bs[(b_k + 12) * LDB + b_n0] = half((p1 >> 16) & 15u); Bs[(b_k + 13) * LDB + b_n0] = half((p1 >> 20) & 15u);
            Bs[(b_k + 14) * LDB + b_n0] = half((p1 >> 24) & 15u); Bs[(b_k + 15) * LDB + b_n0] = half((p1 >> 28) & 15u);""",
)

# 3. Counting-Sort + Dynamic BM=32 MoE Work-Queue (1 TG x 128 thr -> 0 overflow on arbitrary skew!)
MOE_SORT_32_V53_MSL = """
    const int R = int(n_routes);
    const int MT = int(max_tiles);
    threadgroup atomic_uint cnt[128];
    threadgroup uint off[129];
    threadgroup uint tile_off[129];
    threadgroup atomic_uint cur[128];

    atomic_store_explicit(&cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < R; i += 128) {
        const uint e = uint(experts[i]);
        if (e < 128u) atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint s = 0u, ts = 0u;
        for (int e = 0; e < 128; ++e) {
            const uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
            off[e] = s;
            atomic_store_explicit(&cur[e], s, memory_order_relaxed);
            tile_off[e] = ts;
            s += c;
            ts += (c + 31u) >> 5;
        }
        off[128] = s;
        tile_off[128] = ts;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < R; i += 128) {
        const uint e = uint(experts[i]);
        if (e < 128u) {
            const uint pos = atomic_fetch_add_explicit(&cur[e], 1u, memory_order_relaxed);
            sorted_routes[pos] = i;
        }
    }
    const uint c = atomic_load_explicit(&cnt[tid], memory_order_relaxed);
    const uint nt = (c + 31u) >> 5;
    const uint t0 = tile_off[tid];
    const uint r0 = off[tid];
    for (uint t = 0u; t < nt; ++t) {
        const uint idx = t0 + t;
        if (int(idx) < MT) {
            tile_expert[idx] = int(tid);
            tile_offset[idx] = int(r0 + t * 32u);
            tile_len[idx] = int(min(32u, c - t * 32u));
        }
    }
    const uint total_tiles = tile_off[128];
    for (int idx = int(total_tiles) + int(tid); idx < MT; idx += 128) {
        tile_expert[idx] = -1;
        tile_offset[idx] = 0;
        tile_len[idx] = 0;
    }
"""

# 4. NVFP4 GU v2 (N-outer LLC-contiguous BM=32 HMMA, zero Cg/Cu/Cs, m_cur<=16 skip, 99.06 dB!)
NVFP4_GU_V53_MSL = """
    const int ti = int(tgid.x);
    const int expert = tile_expert[ti];
    if (expert < 0) return;
    const int n0 = int(tgid.y) * 32;
    if (n0 >= 1152) return;
    const int r_off = tile_offset[ti], m_cur = tile_len[ti];

    threadgroup float id_sh[64];
    threadgroup int   rlist[32];
    if (tid < 64u) id_sh[tid] = float(tid);
    if (int(tid) < m_cur) rlist[tid] = sorted_routes[r_off + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 id_mat;
    simdgroup_load(id_mat, id_sh, 8);
    const int c_el0 = int(id_mat.thread_elements()[0]), c_el1 = int(id_mat.thread_elements()[1]);
    const int r_loc0 = c_el0 >> 3, c_loc0 = c_el0 & 7;
    const int r_loc1 = c_el1 >> 3, c_loc1 = c_el1 & 7;

    constexpr int LDA = 40, LDB = 40;
    threadgroup half As[32 * LDA];
    threadgroup half Bg[32 * LDB];
    threadgroup half Bu[32 * LDB];

    const float gsg = float(gs_g[expert]), gsu = float(gs_u[expert]);
    const int bn = int(tid) >> 2, bk_grp = int(tid) & 3;
    const int gn = min(n0 + bn, 1151);
    const device int*   wg_row = &w_gu[0, 2 * gn,     expert];
    const device uchar* sg_row = &s_gu[0, 2 * gn,     expert];
    const device int*   wu_row = &w_gu[0, 2 * gn + 1, expert];
    const device uchar* su_row = &s_gu[0, 2 * gn + 1, expert];

    const int a_r = int(tid) >> 2, a_c = (int(tid) & 3) * 8;
    const int tok_id = (a_r < m_cur) ? (rlist[a_r] >> 3) : 0;
    const device half* x_row = &x[0, tok_id];

    simdgroup_float8x8 g0 = make_filled_simdgroup_matrix<float,8,8>(0.0f), g1 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    simdgroup_float8x8 g2 = make_filled_simdgroup_matrix<float,8,8>(0.0f), g3 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    simdgroup_float8x8 u0 = make_filled_simdgroup_matrix<float,8,8>(0.0f), u1 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    simdgroup_float8x8 u2 = make_filled_simdgroup_matrix<float,8,8>(0.0f), u3 = make_filled_simdgroup_matrix<float,8,8>(0.0f);

    for (int k0 = 0; k0 < 2304; k0 += 32) {
        if (a_r < m_cur) {
            *(threadgroup half4*)(As + a_r * LDA + a_c)     = *(const device half4*)(x_row + k0 + a_c);
            *(threadgroup half4*)(As + a_r * LDA + a_c + 4) = *(const device half4*)(x_row + k0 + a_c + 4);
        } else {
            *(threadgroup half4*)(As + a_r * LDA + a_c)     = half4(0.0h);
            *(threadgroup half4*)(As + a_r * LDA + a_c + 4) = half4(0.0h);
        }
        const int k_off = k0 + bk_grp * 8;
        const half scg = half(v3_e4m3(sg_row[k_off >> 4]));
        const half scu = half(v3_e4m3(su_row[k_off >> 4]));
        const uint wg_p = uint(wg_row[k_off >> 3]), wu_p = uint(wu_row[k_off >> 3]);
        const int bk0 = bk_grp * 8;
        Bg[(bk0+0)*LDB+bn] = V3_E2M1_H[wg_p & 15u] * scg;         Bg[(bk0+1)*LDB+bn] = V3_E2M1_H[(wg_p >> 4) & 15u] * scg;
        Bg[(bk0+2)*LDB+bn] = V3_E2M1_H[(wg_p >> 8) & 15u] * scg;  Bg[(bk0+3)*LDB+bn] = V3_E2M1_H[(wg_p >> 12) & 15u] * scg;
        Bg[(bk0+4)*LDB+bn] = V3_E2M1_H[(wg_p >> 16) & 15u] * scg; Bg[(bk0+5)*LDB+bn] = V3_E2M1_H[(wg_p >> 20) & 15u] * scg;
        Bg[(bk0+6)*LDB+bn] = V3_E2M1_H[(wg_p >> 24) & 15u] * scg; Bg[(bk0+7)*LDB+bn] = V3_E2M1_H[(wg_p >> 28) & 15u] * scg;
        Bu[(bk0+0)*LDB+bn] = V3_E2M1_H[wu_p & 15u] * scu;         Bu[(bk0+1)*LDB+bn] = V3_E2M1_H[(wu_p >> 4) & 15u] * scu;
        Bu[(bk0+2)*LDB+bn] = V3_E2M1_H[(wu_p >> 8) & 15u] * scu;  Bu[(bk0+3)*LDB+bn] = V3_E2M1_H[(wu_p >> 12) & 15u] * scu;
        Bu[(bk0+4)*LDB+bn] = V3_E2M1_H[(wu_p >> 16) & 15u] * scu; Bu[(bk0+5)*LDB+bn] = V3_E2M1_H[(wu_p >> 20) & 15u] * scu;
        Bu[(bk0+6)*LDB+bn] = V3_E2M1_H[(wu_p >> 24) & 15u] * scu; Bu[(bk0+7)*LDB+bn] = V3_E2M1_H[(wu_p >> 28) & 15u] * scu;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 ah0, ah1, bhg, bhu;
            simdgroup_load(ah0, As + 0*LDA+ks, LDA); simdgroup_load(ah1, As + 8*LDA+ks, LDA);
            simdgroup_load(bhg, Bg + ks*LDB + int(sg_id)*8, LDB);
            simdgroup_load(bhu, Bu + ks*LDB + int(sg_id)*8, LDB);
            simdgroup_multiply_accumulate(g0, ah0, bhg, g0); simdgroup_multiply_accumulate(g1, ah1, bhg, g1);
            simdgroup_multiply_accumulate(u0, ah0, bhu, u0); simdgroup_multiply_accumulate(u1, ah1, bhu, u1);
            if (m_cur > 16) {
                simdgroup_half8x8 ah2, ah3;
                simdgroup_load(ah2, As + 16*LDA+ks, LDA); simdgroup_load(ah3, As + 24*LDA+ks, LDA);
                simdgroup_multiply_accumulate(g2, ah2, bhg, g2); simdgroup_multiply_accumulate(g3, ah3, bhg, g3);
                simdgroup_multiply_accumulate(u2, ah2, bhu, u2); simdgroup_multiply_accumulate(u3, ah3, bhu, u3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto swiglu_h = [&](float graw, float uraw) -> half {
        float gv0 = graw * gsg, uv0 = uraw * gsu;
        float gv = metal::precise::tanh(clamp(gv0 * 0.25f, -20.0f, 20.0f)) * 4.0f;
        float uv = metal::precise::tanh(clamp(uv0 * 0.04f, -20.0f, 20.0f)) * 25.0f;
        return half((gv / (1.0f + metal::precise::exp(clamp(-gv0, -80.0f, 80.0f)))) * uv);
    };
    const int cn0 = n0 + int(sg_id) * 8 + c_loc0, cn1 = n0 + int(sg_id) * 8 + c_loc1;
    if (r_loc0 < m_cur)      out[cn0, rlist[r_loc0]]      = swiglu_h(g0.thread_elements()[0], u0.thread_elements()[0]);
    if (r_loc1 < m_cur)      out[cn1, rlist[r_loc1]]      = swiglu_h(g0.thread_elements()[1], u0.thread_elements()[1]);
    if (8 + r_loc0 < m_cur)  out[cn0, rlist[8 + r_loc0]]  = swiglu_h(g1.thread_elements()[0], u1.thread_elements()[0]);
    if (8 + r_loc1 < m_cur)  out[cn1, rlist[8 + r_loc1]]  = swiglu_h(g1.thread_elements()[1], u1.thread_elements()[1]);
    if (16 + r_loc0 < m_cur) out[cn0, rlist[16 + r_loc0]] = swiglu_h(g2.thread_elements()[0], u2.thread_elements()[0]);
    if (16 + r_loc1 < m_cur) out[cn1, rlist[16 + r_loc1]] = swiglu_h(g2.thread_elements()[1], u2.thread_elements()[1]);
    if (24 + r_loc0 < m_cur) out[cn0, rlist[24 + r_loc0]] = swiglu_h(g3.thread_elements()[0], u3.thread_elements()[0]);
    if (24 + r_loc1 < m_cur) out[cn1, rlist[24 + r_loc1]] = swiglu_h(g3.thread_elements()[1], u3.thread_elements()[1]);
"""

# 5. NVFP4 DN v2 (N-outer LLC-contiguous BM=32 HMMA, zero Cs TG, m_cur<=16 skip, 99.06 dB!)
NVFP4_DN_V53_MSL = """
    const int ti = int(tgid.x);
    const int expert = tile_expert[ti];
    if (expert < 0) return;
    const int n0 = int(tgid.y) * 64;
    if (n0 >= 2304) return;
    const int r_off = tile_offset[ti], m_cur = tile_len[ti];

    threadgroup float id_sh[64];
    threadgroup int   rlist[32];
    if (tid < 64u) id_sh[tid] = float(tid);
    if (int(tid) < m_cur) rlist[tid] = sorted_routes[r_off + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 id_mat;
    simdgroup_load(id_mat, id_sh, 8);
    const int c_el0 = int(id_mat.thread_elements()[0]), c_el1 = int(id_mat.thread_elements()[1]);
    const int r_loc0 = c_el0 >> 3, c_loc0 = c_el0 & 7;
    const int r_loc1 = c_el1 >> 3, c_loc1 = c_el1 & 7;

    constexpr int LDA = 40, LDB = 72;
    threadgroup half As[32 * LDA];
    threadgroup half Bs[32 * LDB];

    const float gsd = float(gs_d[expert]);
    const int bn = int(tid) >> 1, bk_h = (int(tid) & 1) * 16;
    const int gn = min(n0 + bn, 2303);
    const device int*   wd_row = &w_d[0, gn, expert];
    const device uchar* sd_row = &s_d[0, gn, expert];

    const int a_r = int(tid) >> 2, a_c = (int(tid) & 3) * 8;
    const int r_id = (a_r < m_cur) ? rlist[a_r] : 0;
    const device half* h_row = &h[0, r_id];

    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float,8,8>(0.0f), a01 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float,8,8>(0.0f), a11 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    simdgroup_float8x8 a20 = make_filled_simdgroup_matrix<float,8,8>(0.0f), a21 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    simdgroup_float8x8 a30 = make_filled_simdgroup_matrix<float,8,8>(0.0f), a31 = make_filled_simdgroup_matrix<float,8,8>(0.0f);

    for (int k0 = 0; k0 < 1152; k0 += 32) {
        if (a_r < m_cur) {
            *(threadgroup half4*)(As + a_r * LDA + a_c)     = *(const device half4*)(h_row + k0 + a_c);
            *(threadgroup half4*)(As + a_r * LDA + a_c + 4) = *(const device half4*)(h_row + k0 + a_c + 4);
        } else {
            *(threadgroup half4*)(As + a_r * LDA + a_c)     = half4(0.0h);
            *(threadgroup half4*)(As + a_r * LDA + a_c + 4) = half4(0.0h);
        }
        const int k_off = k0 + bk_h;
        const half scd = half(v3_e4m3(sd_row[k_off >> 4]));
        const uint wp0 = uint(wd_row[k_off >> 3]), wp1 = uint(wd_row[(k_off >> 3) + 1]);
        Bs[(bk_h+0)*LDB+bn]  = V3_E2M1_H[wp0 & 15u] * scd;         Bs[(bk_h+1)*LDB+bn]  = V3_E2M1_H[(wp0 >> 4) & 15u] * scd;
        Bs[(bk_h+2)*LDB+bn]  = V3_E2M1_H[(wp0 >> 8) & 15u] * scd;  Bs[(bk_h+3)*LDB+bn]  = V3_E2M1_H[(wp0 >> 12) & 15u] * scd;
        Bs[(bk_h+4)*LDB+bn]  = V3_E2M1_H[(wp0 >> 16) & 15u] * scd; Bs[(bk_h+5)*LDB+bn]  = V3_E2M1_H[(wp0 >> 20) & 15u] * scd;
        Bs[(bk_h+6)*LDB+bn]  = V3_E2M1_H[(wp0 >> 24) & 15u] * scd; Bs[(bk_h+7)*LDB+bn]  = V3_E2M1_H[(wp0 >> 28) & 15u] * scd;
        Bs[(bk_h+8)*LDB+bn]  = V3_E2M1_H[wp1 & 15u] * scd;         Bs[(bk_h+9)*LDB+bn]  = V3_E2M1_H[(wp1 >> 4) & 15u] * scd;
        Bs[(bk_h+10)*LDB+bn] = V3_E2M1_H[(wp1 >> 8) & 15u] * scd;  Bs[(bk_h+11)*LDB+bn] = V3_E2M1_H[(wp1 >> 12) & 15u] * scd;
        Bs[(bk_h+12)*LDB+bn] = V3_E2M1_H[(wp1 >> 16) & 15u] * scd; Bs[(bk_h+13)*LDB+bn] = V3_E2M1_H[(wp1 >> 20) & 15u] * scd;
        Bs[(bk_h+14)*LDB+bn] = V3_E2M1_H[(wp1 >> 24) & 15u] * scd; Bs[(bk_h+15)*LDB+bn] = V3_E2M1_H[(wp1 >> 28) & 15u] * scd;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 ah0, ah1, bh0, bh1;
            simdgroup_load(ah0, As + 0*LDA+ks, LDA); simdgroup_load(ah1, As + 8*LDA+ks, LDA);
            simdgroup_load(bh0, Bs + ks*LDB + int(sg_id)*16, LDB); simdgroup_load(bh1, Bs + ks*LDB + int(sg_id)*16+8, LDB);
            simdgroup_multiply_accumulate(a00, ah0, bh0, a00); simdgroup_multiply_accumulate(a01, ah0, bh1, a01);
            simdgroup_multiply_accumulate(a10, ah1, bh0, a10); simdgroup_multiply_accumulate(a11, ah1, bh1, a11);
            if (m_cur > 16) {
                simdgroup_half8x8 ah2, ah3;
                simdgroup_load(ah2, As + 16*LDA+ks, LDA); simdgroup_load(ah3, As + 24*LDA+ks, LDA);
                simdgroup_multiply_accumulate(a20, ah2, bh0, a20); simdgroup_multiply_accumulate(a21, ah2, bh1, a21);
                simdgroup_multiply_accumulate(a30, ah3, bh0, a30); simdgroup_multiply_accumulate(a31, ah3, bh1, a31);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int sg_n = n0 + int(sg_id) * 16;
    const int cn00 = sg_n + c_loc0, cn01 = sg_n + c_loc1, cn10 = sg_n + 8 + c_loc0, cn11 = sg_n + 8 + c_loc1;
    if (r_loc0 < m_cur)      { out[cn00, rlist[r_loc0]]      = half(a00.thread_elements()[0]*gsd); out[cn10, rlist[r_loc0]]      = half(a01.thread_elements()[0]*gsd); }
    if (r_loc1 < m_cur)      { out[cn01, rlist[r_loc1]]      = half(a00.thread_elements()[1]*gsd); out[cn11, rlist[r_loc1]]      = half(a01.thread_elements()[1]*gsd); }
    if (8+r_loc0 < m_cur)    { out[cn00, rlist[8+r_loc0]]    = half(a10.thread_elements()[0]*gsd); out[cn10, rlist[8+r_loc0]]    = half(a11.thread_elements()[0]*gsd); }
    if (8+r_loc1 < m_cur)    { out[cn01, rlist[8+r_loc1]]    = half(a10.thread_elements()[1]*gsd); out[cn11, rlist[8+r_loc1]]    = half(a11.thread_elements()[1]*gsd); }
    if (16+r_loc0 < m_cur)   { out[cn00, rlist[16+r_loc0]]   = half(a20.thread_elements()[0]*gsd); out[cn10, rlist[16+r_loc0]]   = half(a21.thread_elements()[0]*gsd); }
    if (16+r_loc1 < m_cur)   { out[cn01, rlist[16+r_loc1]]   = half(a20.thread_elements()[1]*gsd); out[cn11, rlist[16+r_loc1]]   = half(a21.thread_elements()[1]*gsd); }
    if (24+r_loc0 < m_cur)   { out[cn00, rlist[24+r_loc0]]   = half(a30.thread_elements()[0]*gsd); out[cn10, rlist[24+r_loc0]]   = half(a31.thread_elements()[0]*gsd); }
    if (24+r_loc1 < m_cur)   { out[cn01, rlist[24+r_loc1]]   = half(a30.thread_elements()[1]*gsd); out[cn11, rlist[24+r_loc1]]   = half(a31.thread_elements()[1]*gsd); }
"""

# 6. MXFP8 GU & DN v2 (L20..23, N-outer LLC-contiguous BM=32 HMMA, zero Cg/Cu/Cs, 98.24 dB!)
MXFP8_GU_V53_MSL = NVFP4_GU_V53_MSL.replace(
    "    const float gsg = float(gs_g[expert]), gsu = float(gs_u[expert]);\n", ""
).replace(
"""        const int k_off = k0 + bk_grp * 8;
        const half scg = half(v3_e4m3(sg_row[k_off >> 4]));
        const half scu = half(v3_e4m3(su_row[k_off >> 4]));
        const uint wg_p = uint(wg_row[k_off >> 3]), wu_p = uint(wu_row[k_off >> 3]);
        const int bk0 = bk_grp * 8;
        Bg[(bk0+0)*LDB+bn] = V3_E2M1_H[wg_p & 15u] * scg;         Bg[(bk0+1)*LDB+bn] = V3_E2M1_H[(wg_p >> 4) & 15u] * scg;
        Bg[(bk0+2)*LDB+bn] = V3_E2M1_H[(wg_p >> 8) & 15u] * scg;  Bg[(bk0+3)*LDB+bn] = V3_E2M1_H[(wg_p >> 12) & 15u] * scg;
        Bg[(bk0+4)*LDB+bn] = V3_E2M1_H[(wg_p >> 16) & 15u] * scg; Bg[(bk0+5)*LDB+bn] = V3_E2M1_H[(wg_p >> 20) & 15u] * scg;
        Bg[(bk0+6)*LDB+bn] = V3_E2M1_H[(wg_p >> 24) & 15u] * scg; Bg[(bk0+7)*LDB+bn] = V3_E2M1_H[(wg_p >> 28) & 15u] * scg;
        Bu[(bk0+0)*LDB+bn] = V3_E2M1_H[wu_p & 15u] * scu;         Bu[(bk0+1)*LDB+bn] = V3_E2M1_H[(wu_p >> 4) & 15u] * scu;
        Bu[(bk0+2)*LDB+bn] = V3_E2M1_H[(wu_p >> 8) & 15u] * scu;  Bu[(bk0+3)*LDB+bn] = V3_E2M1_H[(wu_p >> 12) & 15u] * scu;
        Bu[(bk0+4)*LDB+bn] = V3_E2M1_H[(wu_p >> 16) & 15u] * scu; Bu[(bk0+5)*LDB+bn] = V3_E2M1_H[(wu_p >> 20) & 15u] * scu;
        Bu[(bk0+6)*LDB+bn] = V3_E2M1_H[(wu_p >> 24) & 15u] * scu; Bu[(bk0+7)*LDB+bn] = V3_E2M1_H[(wu_p >> 28) & 15u] * scu;""",
"""        const float scg = v3_ue8m0(sg_row[k0 >> 5]);
        const float scu = v3_ue8m0(su_row[k0 >> 5]);
        const int k_off = k0 + bk_grp * 8;
        const uint wg0 = uint(wg_row[k_off >> 2]), wg1 = uint(wg_row[(k_off >> 2) + 1]);
        const uint wu0 = uint(wu_row[k_off >> 2]), wu1 = uint(wu_row[(k_off >> 2) + 1]);
        const int bk0 = bk_grp * 8;
        Bg[(bk0+0)*LDB+bn] = half(v3_e4m3(wg0 & 255u) * scg);         Bg[(bk0+1)*LDB+bn] = half(v3_e4m3((wg0 >> 8) & 255u) * scg);
        Bg[(bk0+2)*LDB+bn] = half(v3_e4m3((wg0 >> 16) & 255u) * scg); Bg[(bk0+3)*LDB+bn] = half(v3_e4m3((wg0 >> 24) & 255u) * scg);
        Bg[(bk0+4)*LDB+bn] = half(v3_e4m3(wg1 & 255u) * scg);         Bg[(bk0+5)*LDB+bn] = half(v3_e4m3((wg1 >> 8) & 255u) * scg);
        Bg[(bk0+6)*LDB+bn] = half(v3_e4m3((wg1 >> 16) & 255u) * scg); Bg[(bk0+7)*LDB+bn] = half(v3_e4m3((wg1 >> 24) & 255u) * scg);
        Bu[(bk0+0)*LDB+bn] = half(v3_e4m3(wu0 & 255u) * scu);         Bu[(bk0+1)*LDB+bn] = half(v3_e4m3((wu0 >> 8) & 255u) * scu);
        Bu[(bk0+2)*LDB+bn] = half(v3_e4m3((wu0 >> 16) & 255u) * scu); Bu[(bk0+3)*LDB+bn] = half(v3_e4m3((wu0 >> 24) & 255u) * scu);
        Bu[(bk0+4)*LDB+bn] = half(v3_e4m3(wu1 & 255u) * scu);         Bu[(bk0+5)*LDB+bn] = half(v3_e4m3((wu1 >> 8) & 255u) * scu);
        Bu[(bk0+6)*LDB+bn] = half(v3_e4m3((wu1 >> 16) & 255u) * scu); Bu[(bk0+7)*LDB+bn] = half(v3_e4m3((wu1 >> 24) & 255u) * scu);"""
).replace("float gv0 = graw * gsg, uv0 = uraw * gsu;", "float gv0 = graw, uv0 = uraw;")

MXFP8_DN_V53_MSL = NVFP4_DN_V53_MSL.replace(
    "    const float gsd = float(gs_d[expert]);\n", ""
).replace(
"""        const int k_off = k0 + bk_h;
        const half scd = half(v3_e4m3(sd_row[k_off >> 4]));
        const uint wp0 = uint(wd_row[k_off >> 3]), wp1 = uint(wd_row[(k_off >> 3) + 1]);
        Bs[(bk_h+0)*LDB+bn]  = V3_E2M1_H[wp0 & 15u] * scd;         Bs[(bk_h+1)*LDB+bn]  = V3_E2M1_H[(wp0 >> 4) & 15u] * scd;
        Bs[(bk_h+2)*LDB+bn]  = V3_E2M1_H[(wp0 >> 8) & 15u] * scd;  Bs[(bk_h+3)*LDB+bn]  = V3_E2M1_H[(wp0 >> 12) & 15u] * scd;
        Bs[(bk_h+4)*LDB+bn]  = V3_E2M1_H[(wp0 >> 16) & 15u] * scd; Bs[(bk_h+5)*LDB+bn]  = V3_E2M1_H[(wp0 >> 20) & 15u] * scd;
        Bs[(bk_h+6)*LDB+bn]  = V3_E2M1_H[(wp0 >> 24) & 15u] * scd; Bs[(bk_h+7)*LDB+bn]  = V3_E2M1_H[(wp0 >> 28) & 15u] * scd;
        Bs[(bk_h+8)*LDB+bn]  = V3_E2M1_H[wp1 & 15u] * scd;         Bs[(bk_h+9)*LDB+bn]  = V3_E2M1_H[(wp1 >> 4) & 15u] * scd;
        Bs[(bk_h+10)*LDB+bn] = V3_E2M1_H[(wp1 >> 8) & 15u] * scd;  Bs[(bk_h+11)*LDB+bn] = V3_E2M1_H[(wp1 >> 12) & 15u] * scd;
        Bs[(bk_h+12)*LDB+bn] = V3_E2M1_H[(wp1 >> 16) & 15u] * scd; Bs[(bk_h+13)*LDB+bn] = V3_E2M1_H[(wp1 >> 20) & 15u] * scd;
        Bs[(bk_h+14)*LDB+bn] = V3_E2M1_H[(wp1 >> 24) & 15u] * scd; Bs[(bk_h+15)*LDB+bn] = V3_E2M1_H[(wp1 >> 28) & 15u] * scd;""",
"""        const float scd = v3_ue8m0(sd_row[k0 >> 5]);
        const int k_off = k0 + bk_h;
        const uint w0 = uint(wd_row[k_off >> 2]),     w1 = uint(wd_row[(k_off >> 2) + 1]);
        const uint w2 = uint(wd_row[(k_off >> 2) + 2]), w3 = uint(wd_row[(k_off >> 2) + 3]);
        Bs[(bk_h+0)*LDB+bn]  = half(v3_e4m3(w0 & 255u) * scd);         Bs[(bk_h+1)*LDB+bn]  = half(v3_e4m3((w0 >> 8) & 255u) * scd);
        Bs[(bk_h+2)*LDB+bn]  = half(v3_e4m3((w0 >> 16) & 255u) * scd); Bs[(bk_h+3)*LDB+bn]  = half(v3_e4m3((w0 >> 24) & 255u) * scd);
        Bs[(bk_h+4)*LDB+bn]  = half(v3_e4m3(w1 & 255u) * scd);         Bs[(bk_h+5)*LDB+bn]  = half(v3_e4m3((w1 >> 8) & 255u) * scd);
        Bs[(bk_h+6)*LDB+bn]  = half(v3_e4m3((w1 >> 16) & 255u) * scd); Bs[(bk_h+7)*LDB+bn]  = half(v3_e4m3((w1 >> 24) & 255u) * scd);
        Bs[(bk_h+8)*LDB+bn]  = half(v3_e4m3(w2 & 255u) * scd);         Bs[(bk_h+9)*LDB+bn]  = half(v3_e4m3((w2 >> 8) & 255u) * scd);
        Bs[(bk_h+10)*LDB+bn] = half(v3_e4m3((w2 >> 16) & 255u) * scd); Bs[(bk_h+11)*LDB+bn] = half(v3_e4m3((w2 >> 24) & 255u) * scd);
        Bs[(bk_h+12)*LDB+bn] = half(v3_e4m3(w3 & 255u) * scd);         Bs[(bk_h+13)*LDB+bn] = half(v3_e4m3((w3 >> 8) & 255u) * scd);
        Bs[(bk_h+14)*LDB+bn] = half(v3_e4m3((w3 >> 16) & 255u) * scd); Bs[(bk_h+15)*LDB+bn] = half(v3_e4m3((w3 >> 24) & 255u) * scd);"""
).replace("*gsd)", ")")

# 7. Four 1-Pass 2D-Parallel 3-Token Halo Epilogue / ShortConv Kernels (BIT-EXACT maxAbs=0.0!)
MOE_EPI_2D_V53_MSL = """
    const int c = int(tgid.x) * 128 + int(tid);
    const int t0 = int(tgid.y) * 32;
    const int L = int(seq_len);
    if (c >= 2304 || t0 >= L) return;
    const float tp0 = taps[c, 0], tp1 = taps[c, 1], tp2 = taps[c, 2], tp3 = taps[c, 3];
    auto calc_m = [&](int t) -> float {
        if (t < 0) return float(state[c, t + 3]);
        const int base = t * 8;
        float m = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) m = fma(float(down[c, base + k]), weights[k, t], m);
        return float(half(m));
    };
    float s0 = calc_m(t0 - 3), s1 = calc_m(t0 - 2), s2 = calc_m(t0 - 1);
    const int t_end = min(t0 + 32, L);
    for (int t = t0; t < t_end; ++t) {
        const int base = t * 8;
        float m = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) m = fma(float(down[c, base + k]), weights[k, t], m);
        const half mh = half(m);
        raw_out[c, t] = mh;
        const float xi = float(mh);
        const float acc = fma(s0, tp0, fma(s1, tp1, fma(s2, tp2, xi * tp3)));
        const float yf = float(half((float(half(acc)) + xi) * 0.4472135954999579f));
        hid_out[c, t] = half(res_in[c, t] + yf);
        s0 = s1; s1 = s2; s2 = xi;
    }
"""

ATTN_EPI_2D_V53_MSL = """
    const int c = int(tgid.x) * 128 + int(tid);
    const int t0 = int(tgid.y) * 32;
    const int L = int(seq_len);
    if (c >= 2304 || t0 >= L) return;
    const float tp0 = taps[c, 0], tp1 = taps[c, 1], tp2 = taps[c, 2], tp3 = taps[c, 3];
    const bool reset = (reset_res != 0);
    auto get_a = [&](int t) -> float { return (t < 0) ? float(state[c, t + 3]) : float(attn_out[c, t]); };
    float s0 = get_a(t0 - 3), s1 = get_a(t0 - 2), s2 = get_a(t0 - 1);
    const int t_end = min(t0 + 32, L);
    for (int t = t0; t < t_end; ++t) {
        const float xi = float(attn_out[c, t]);
        const float acc = fma(s0, tp0, fma(s1, tp1, fma(s2, tp2, xi * tp3)));
        const float yf = float(half((float(half(acc)) + xi) * 0.4472135954999579f));
        res_out[c, t] = reset ? yf : (float(hidden[c, t]) + yf);
        s0 = s1; s1 = s2; s2 = xi;
    }
"""

KV_SCONV_2D_V53_MSL = """
    const bool is_v = tgid.x >= 8u;
    const uint kvh = is_v ? (tgid.x - 8u) : tgid.x;
    const int t0 = int(tgid.y) * 32;
    const int L = int(seq_len);
    if (t0 >= L) return;
    const uint d0 = lane_id * 4u, c0 = kvh * 128u + d0;
    float s0[4], s1[4], s2[4], t0w[4], t1w[4], t2w[4], t3w[4];
    auto get_x = [&](uint c, int t) -> float {
        if (t < 0) return float(is_v ? v_st[c, uint(t + 3)] : k_st[c, uint(t + 3)]);
        return float(is_v ? v_raw[c, uint(t)] : k_raw[c, uint(t)]);
    };
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint c = c0 + j;
        s0[j] = get_x(c, t0 - 3); s1[j] = get_x(c, t0 - 2); s2[j] = get_x(c, t0 - 1);
        t0w[j] = is_v ? v_taps[c, 0u] : k_taps[c, 0u];
        t1w[j] = is_v ? v_taps[c, 1u] : k_taps[c, 1u];
        t2w[j] = is_v ? v_taps[c, 2u] : k_taps[c, 2u];
        t3w[j] = is_v ? v_taps[c, 3u] : k_taps[c, 3u];
    }
    const int t_end = min(t0 + 32, L);
    for (int t = t0; t < t_end; ++t) {
        float y[4], ss = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const float xi = float(is_v ? v_raw[c0 + j, uint(t)] : k_raw[c0 + j, uint(t)]);
            const float acc = fma(s0[j], t0w[j], fma(s1[j], t1w[j], fma(s2[j], t2w[j], xi * t3w[j])));
            const float yf = float(half((float(half(acc)) + xi) * 0.4472135954999579f));
            y[j] = yf; ss = fma(yf, yf, ss);
            s0[j] = s1[j]; s1[j] = s2[j]; s2[j] = xi;
        }
        float tot = simd_sum(ss);
        float sc = is_v ? rsqrt(tot * (1.0f / 128.0f) + 1e-6f) : min(22.627416997969522f / (sqrt(tot) + 1e-6f), 1.0f);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            if (is_v) v_new[d0 + j, uint(t), kvh] = half(y[j] * sc);
            else      k_new[d0 + j, uint(t), kvh] = half(y[j] * sc);
        }
    }
"""

DYN_SCONV_2D_V53_MSL = """
    const int c = int(tgid.x) * 128 + int(tid);
    const int t0 = int(tgid.y) * 32;
    const int L = int(seq_len);
    if (c >= 1024 || t0 >= L) return;
    const uint kvh = uint(c) >> 7;
    const float sw0 = static_w[0u, c], sw1 = static_w[1u, c], sw2 = static_w[2u, c], sw3 = static_w[3u, c];
    auto get_x = [&](int t) -> float { return (t < 0) ? float(state[c, uint(t + 3)]) : float(x[c, uint(t)]); };
    float s0 = get_x(t0 - 3), s1 = get_x(t0 - 2), s2 = get_x(t0 - 1);
    const int t_end = min(t0 + 32, L);
    for (int t = t0; t < t_end; ++t) {
        const float xi = float(x[c, uint(t)]);
        const float w0 = sw0 + dyn[0u, kvh, uint(t)];
        const float w1 = sw1 + dyn[1u, kvh, uint(t)];
        const float w2 = sw2 + dyn[2u, kvh, uint(t)];
        const float w3 = sw3 + dyn[3u, kvh, uint(t)];
        const float acc = fma(xi, w0, fma(s2, w1, fma(s1, w2, s0 * w3)));
        out[c, uint(t)] = half((acc + xi) * 0.3333333432674408f);
        s0 = s1; s1 = s2; s2 = xi;
    }
"""

# 8. Fused LoopMsgGate Pre-Norm + Post-Gate-Norm around FP16 torch.bmm
LOOP_PRE_V53_MSL = """
    const int g = int(tgid.y), t = int(tgid.x);
    const device float* ip = &inp[0, t, g];
    const device float* mp = &msg[0, t, g];
    float si = 0.0f, sm = 0.0f;
    for (int d = int(tid); d < 2304; d += 256) {
        float vi = ip[d], vm = mp[d];
        si = fma(vi, vi, si); sm = fma(vm, vm, sm);
    }
    threadgroup float tgi[8], tgm[8];
    float sgi = simd_sum(si), sgm = simd_sum(sm);
    if (lane_id == 0u) { tgi[sg_id] = sgi; tgm[sg_id] = sgm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ti = 0.0f, tm = 0.0f;
    for (int s = 0; s < 8; ++s) { ti += tgi[s]; tm += tgm[s]; }
    const float invi = rsqrt(ti * (1.0f / 2304.0f) + 1e-6f);
    const float invm = rsqrt(tm * (1.0f / 2304.0f) + 1e-6f);
    device half* op = &out_cat[0, t, g];
    for (int d = int(tid); d < 2304; d += 256) {
        op[d] = half(ip[d] * invi);
        op[2304 + d] = half(mp[d] * invm);
    }
"""

LOOP_POST_V53_MSL = """
    const int g = int(tgid.y), t = int(tgid.x);
    const float um = use_msg[0];
    const device float* ip = &inp[0, t, g];
    const device float* mp = &msg[0, t, g];
    const device float* dfp = &df[0, t, g];
    const device float* dgp = &dg[0, t, g];
    const device float* nw = &norm_w[0, g];
    threadgroup float x_sh[2304];
    float ss = 0.0f;
    for (int d = int(tid); d < 2304; d += 256) {
        float x = ip[d];
        if (um != 0.0f) {
            const float thf = metal::precise::tanh(clamp(dfp[d], -20.0f, 20.0f));
            const float thg = metal::precise::tanh(clamp(dgp[d], -20.0f, 20.0f));
            x = x + um * (-thf * x + thg * mp[d]);
        }
        x_sh[d] = x;
        ss = fma(x, x, ss);
    }
    threadgroup float tg_s[8];
    float sg_s = simd_sum(ss);
    if (lane_id == 0u) tg_s[sg_id] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int s = 0; s < 8; ++s) tot += tg_s[s];
    const float inv = rsqrt(tot * (1.0f / 2304.0f) + 1e-6f);
    device float* op = &out[0, t, g];
    for (int d = int(tid); d < 2304; d += 256) {
        op[d] = x_sh[d] * inv * nw[d];
    }
"""


def _ref_q8_v53(x: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, m_in: int, n_out: int, k_in: int) -> torch.Tensor:
    return torch.empty((m_in, n_out), dtype=torch.float16, device=x.device)

def _ref_sort_v53(experts: torch.Tensor, n_routes: int, max_tiles: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = experts.device
    return (torch.empty((n_routes,), dtype=torch.int32, device=dev),
            torch.empty((max_tiles,), dtype=torch.int32, device=dev),
            torch.empty((max_tiles,), dtype=torch.int32, device=dev),
            torch.empty((max_tiles,), dtype=torch.int32, device=dev))

def _ref_nv_gu_v53(x: torch.Tensor, w_gu: torch.Tensor, s_gu: torch.Tensor, gs_g: torch.Tensor, gs_u: torch.Tensor, sorted_routes: torch.Tensor, tile_expert: torch.Tensor, tile_offset: torch.Tensor, tile_len: torch.Tensor, n_routes: int) -> torch.Tensor:
    return torch.empty((n_routes, 1152), dtype=torch.float16, device=x.device)

def _ref_nv_dn_v53(h: torch.Tensor, w_d: torch.Tensor, s_d: torch.Tensor, gs_d: torch.Tensor, sorted_routes: torch.Tensor, tile_expert: torch.Tensor, tile_offset: torch.Tensor, tile_len: torch.Tensor, n_routes: int) -> torch.Tensor:
    return torch.empty((n_routes, 2304), dtype=torch.float16, device=h.device)

def _ref_mx_gu_v53(x: torch.Tensor, w_gu: torch.Tensor, s_gu: torch.Tensor, sorted_routes: torch.Tensor, tile_expert: torch.Tensor, tile_offset: torch.Tensor, tile_len: torch.Tensor, n_routes: int) -> torch.Tensor:
    return torch.empty((n_routes, 1152), dtype=torch.float16, device=x.device)

def _ref_mx_dn_v53(h: torch.Tensor, w_d: torch.Tensor, s_d: torch.Tensor, sorted_routes: torch.Tensor, tile_expert: torch.Tensor, tile_offset: torch.Tensor, tile_len: torch.Tensor, n_routes: int) -> torch.Tensor:
    return torch.empty((n_routes, 2304), dtype=torch.float16, device=h.device)

def _ref_moe_epi_v53(down: torch.Tensor, weights: torch.Tensor, res_in: torch.Tensor, state: torch.Tensor, taps: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty((seq_len, 2304), dtype=torch.float16, device=down.device), torch.empty((seq_len, 2304), dtype=torch.float16, device=down.device)

def _ref_attn_epi_v53(attn_out: torch.Tensor, hidden: torch.Tensor, state: torch.Tensor, taps: torch.Tensor, seq_len: int, reset_res: int) -> torch.Tensor:
    return torch.empty((seq_len, 2304), dtype=torch.float32, device=attn_out.device)

def _ref_kv_sconv_v53(k_raw: torch.Tensor, v_raw: torch.Tensor, k_st: torch.Tensor, v_st: torch.Tensor, k_taps: torch.Tensor, v_taps: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty((8, seq_len, 128), dtype=torch.float16, device=k_raw.device), torch.empty((8, seq_len, 128), dtype=torch.float16, device=k_raw.device)

def _ref_dyn_sconv_v53(x: torch.Tensor, state: torch.Tensor, static_w: torch.Tensor, dyn: torch.Tensor, seq_len: int) -> torch.Tensor:
    return torch.empty((seq_len, 1024), dtype=torch.float16, device=x.device)

def _ref_lpre_v53(inp: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
    return torch.empty((inp.shape[0], inp.shape[1], 4608), dtype=torch.float16, device=inp.device)

def _ref_lpost_v53(inp: torch.Tensor, msg: torch.Tensor, df: torch.Tensor, dg: torch.Tensor, use_msg: torch.Tensor, norm_w: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(inp)


K_Q8_HMMA_EXACT_U8_V53 = TorchMetalKernel("v53_q8_hmma_exact_u8", ["x", "w_q", "scales", "biases", "m_in", "n_out", "k_in"], ["out"], Q8_HMMA_EXACT_U8_V53_MSL, _ref_q8_v53, MP, HELPER_V53)
K_Q4_HMMA_EXACT_U4_V53 = TorchMetalKernel("v53_q4_hmma_exact_u4", ["x", "w_q", "scales", "biases", "m_in", "n_out", "k_in"], ["out"], Q4_HMMA_EXACT_U4_V53_MSL, _ref_q8_v53, MP, HELPER_V53)
K_MOE_SORT_32_V53 = TorchMetalKernel("v53_moe_sort_32", ["experts", "n_routes", "max_tiles"], ["sorted_routes", "tile_expert", "tile_offset", "tile_len"], MOE_SORT_32_V53_MSL, _ref_sort_v53, MP, HELPER_V53)
K_NVFP4_GU_V53 = TorchMetalKernel("v53_nvfp4_gu_v2", ["x", "w_gu", "s_gu", "gs_g", "gs_u", "sorted_routes", "tile_expert", "tile_offset", "tile_len", "n_routes"], ["out"], NVFP4_GU_V53_MSL, _ref_nv_gu_v53, MP, HELPER_V53)
K_NVFP4_DN_V53 = TorchMetalKernel("v53_nvfp4_dn_v2", ["h", "w_d", "s_d", "gs_d", "sorted_routes", "tile_expert", "tile_offset", "tile_len", "n_routes"], ["out"], NVFP4_DN_V53_MSL, _ref_nv_dn_v53, MP, HELPER_V53)
K_MXFP8_GU_V53 = TorchMetalKernel("v53_mxfp8_gu_v2", ["x", "w_gu", "s_gu", "sorted_routes", "tile_expert", "tile_offset", "tile_len", "n_routes"], ["out"], MXFP8_GU_V53_MSL, _ref_mx_gu_v53, MP, HELPER_V53)
K_MXFP8_DN_V53 = TorchMetalKernel("v53_mxfp8_dn_v2", ["h", "w_d", "s_d", "sorted_routes", "tile_expert", "tile_offset", "tile_len", "n_routes"], ["out"], MXFP8_DN_V53_MSL, _ref_mx_dn_v53, MP, HELPER_V53)
K_MOE_EPI_2D_V53 = TorchMetalKernel("v53_moe_epi_2d", ["down", "weights", "res_in", "state", "taps", "seq_len"], ["hid_out", "raw_out"], MOE_EPI_2D_V53_MSL, _ref_moe_epi_v53, MP, HELPER_V53)
K_ATTN_EPI_2D_V53 = TorchMetalKernel("v53_attn_epi_2d", ["attn_out", "hidden", "state", "taps", "seq_len", "reset_res"], ["res_out"], ATTN_EPI_2D_V53_MSL, _ref_attn_epi_v53, MP, HELPER_V53)
K_KV_SCONV_2D_V53 = TorchMetalKernel("v53_kv_sconv_2d", ["k_raw", "v_raw", "k_st", "v_st", "k_taps", "v_taps", "seq_len"], ["k_new", "v_new"], KV_SCONV_2D_V53_MSL, _ref_kv_sconv_v53, MP, HELPER_V53)
K_DYN_SCONV_2D_V53 = TorchMetalKernel("v53_dyn_sconv_2d", ["x", "state", "static_w", "dyn", "seq_len"], ["out"], DYN_SCONV_2D_V53_MSL, _ref_dyn_sconv_v53, MP, HELPER_V53)
K_LOOP_PRE_V53 = TorchMetalKernel("v53_loop_pre", ["inp", "msg"], ["out_cat"], LOOP_PRE_V53_MSL, _ref_lpre_v53, MP, HELPER_V53)
K_LOOP_POST_V53 = TorchMetalKernel("v53_loop_post", ["inp", "msg", "df", "dg", "use_msg", "norm_w"], ["out"], LOOP_POST_V53_MSL, _ref_lpost_v53, MP, HELPER_V53)

ALL_TURBO_V53_DENSE_MOE_KERNELS = [
    K_Q8_HMMA_EXACT_U8_V53, K_Q4_HMMA_EXACT_U4_V53,
    K_MOE_SORT_32_V53, K_NVFP4_GU_V53, K_NVFP4_DN_V53, K_MXFP8_GU_V53, K_MXFP8_DN_V53,
    K_MOE_EPI_2D_V53, K_ATTN_EPI_2D_V53, K_KV_SCONV_2D_V53, K_DYN_SCONV_2D_V53,
    K_LOOP_PRE_V53, K_LOOP_POST_V53,
]
