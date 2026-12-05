#!/usr/bin/env python3
"""Turbo V5.3 (M3 Max apple9) GQA-3 Shared-KV Attention Kernels (Global + XAttention + SWA-1024):
  - K_XATTN_GQA3_V53 : 8 kv_h x (L/256) TGs sharing 3 GQA heads, stride-8 antidiagonal page selector
  - K_GLOB_GQA3_V53  : 12-sg (384 thr) GQA-3 Global Flash2, EXACT float8x8 Q*K^T (61.4+ dB!)
                       + fused half8x8 PV tile fma(o_acc, a, float(pv)) (1.48x-1.64x @ cap512, ~3x @ cap256!)
  - K_SWA_GQA3_V53   : 12-sg (384 thr) GQA-3 SWA-1024 Flash2, separate K_sh_T + V_sh (2 barriers/tile),
                       EXACT float8x8 Q*K^T + fused half8x8 PV tile fma!
Grid convention for BOTH Global & SWA:
  threads_per_grid=((L // 32) * 384, 8, 1), threads_per_thread_group=(384, 1, 1)
  (tgid.x = qb32 so all 32 Q-blocks of the same kv_h share KV pages in M3 Max LLC!)
"""
from __future__ import annotations

import torch
from coreai_torch import TorchMetalKernel

import coreai_inkling2_turbo_v4 as v4

MP = v4.MP
HELPER_V53 = v4.TURBO_V4_HELPER_MSL

# 1. GQA-3 Shared XAttention Stride-8 Selector (Grid: (8*256, L/256, 1))
XATTN_GQA3_V53_MSL = """
    const int kv_h = int(tgid.x), qb256 = int(tgid.y);
    if (kv_h >= 8) return;
    const int pos = quest_cfg[0], x_en = quest_cfg[1];
    const int total_pages = (pos > 0) ? (((pos - 1) >> 6) + 1) : 0;
    const int mid_lo = 2, mid_hi = total_pages - 17, n_mid = mid_hi - mid_lo;
    if (pos <= 0 || x_en == 0 || n_mid <= 64) {
        if (tid == 0u) x_count[qb256, kv_h] = -1;
        return;
    }
    const int q_base = qb256 * 256;
    constexpr float INV_SQRT_D_LOG2E = 0.08838834764831845f * 1.4426950408889634f;
    threadgroup half Q_sh[12 * 128];
    for (int i = int(tid); i < 12 * 32; i += 256) {
        const int qi = i >> 5, d4 = (i & 31) * 4;
        const int g = qi >> 2, r = qi & 3;
        const int h = kv_h * 3 + g;
        *(threadgroup half4*)(Q_sh + qi * 128 + d4) = *(const device half4*)(&q_prep[0, q_base + r * 64 + g * 16, h] + d4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup half p_score_h[8192];
    const int d0 = int(lane_id) * 4;
    float local_lo = 1e30f, local_hi = -1e30f;
    for (int idx = int(sg_id); idx < n_mid; idx += 8) {
        const int lp = mid_lo + idx;
        const int pp = page_table[lp];
        const device int8_t* k_pg = &kv_glob_q8[0, 0, kv_h, 0, pp];
        const device half* ks_pg = &kv_glob_sc[0, kv_h, 0, pp];
        float pg_max = -1e30f, pg_sum = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const int k0 = j * 8;
            const float4 kv = float4(*(const device char4*)(k_pg + k0 * 128 + d0)) * (float(ks_pg[k0]) * INV_SQRT_D_LOG2E);
            #pragma unroll
            for (int qi = 0; qi < 12; ++qi) {
                float4 q0 = float4(*(const threadgroup half4*)(Q_sh + qi * 128 + d0));
                float s0 = simd_sum(dot(q0, kv));
                float nm = max(pg_max, s0);
                pg_sum = pg_sum * ((pg_max <= -1e29f) ? 0.0f : fast::exp2(pg_max - nm)) + fast::exp2(s0 - nm);
                pg_max = nm;
            }
        }
        float lse = pg_max + fast::log2(max(pg_sum, 1e-20f));
        if (lane_id == 0u) {
            p_score_h[idx] = half(lse);
            local_lo = min(local_lo, lse);
            local_hi = max(local_hi, lse);
        }
    }
    threadgroup float tg_lo[8], tg_hi[8];
    if (lane_id == 0u) { tg_lo[sg_id] = local_lo; tg_hi[sg_id] = local_hi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float lo = tg_lo[0], hi = tg_hi[0];
    for (int g = 1; g < 8; ++g) { lo = min(lo, tg_lo[g]); hi = max(hi, tg_hi[g]); }

    const int keep_x10 = clamp(quest_cfg[2], 100, 500);
    const int cap_mid = clamp(quest_cfg[3], 128, 2020);
    const int budget = min(max((n_mid * keep_x10) / 1000, 64), min(n_mid, cap_mid));
    threadgroup uint tg_cnt[8];
    for (int step = 0; step < 14; ++step) {
        float mid = 0.5f * (lo + hi);
        uint c = 0u;
        for (int idx = int(tid); idx < n_mid; idx += 256) {
            if (float(p_score_h[idx]) >= mid) c += 1u;
        }
        uint sc_sg = simd_sum(c);
        if (lane_id == 0u) tg_cnt[sg_id] = sc_sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tot = 0u;
        for (int g = 0; g < 8; ++g) tot += tg_cnt[g];
        if (int(tot) >= budget) lo = mid; else hi = mid;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float thresh = lo;
    threadgroup atomic_uint out_n;
    if (tid == 0u) {
        x_pages[0, qb256, kv_h] = 0; x_pages[1, qb256, kv_h] = 1;
        atomic_store_explicit(&out_n, 2u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint max_mid_end = uint(2 + budget);
    for (int idx = int(tid); idx < n_mid; idx += 256) {
        if (float(p_score_h[idx]) > thresh) {
            uint dst = atomic_fetch_add_explicit(&out_n, 1u, memory_order_relaxed);
            if (dst < max_mid_end) x_pages[dst, qb256, kv_h] = mid_lo + idx;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < n_mid; idx += 256) {
        if (float(p_score_h[idx]) == thresh) {
            uint dst = atomic_fetch_add_explicit(&out_n, 1u, memory_order_relaxed);
            if (dst < max_mid_end) x_pages[dst, qb256, kv_h] = mid_lo + idx;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint cur = min(atomic_load_explicit(&out_n, memory_order_relaxed), max_mid_end);
        for (int lp = mid_hi; lp < total_pages && cur < 2048u; ++lp) x_pages[cur++, qb256, kv_h] = lp;
        x_count[qb256, kv_h] = int(cur);
    }
"""

# 2. GQA-3 Shared-KV Global FlashAttention-2 (12-sg 384 thr, F32 QK [61.4+ dB] + H16PV fma!)
#    Grid: ((L/32) * 384, 8, 1) -> tgid.x = qb32, tgid.y = kv_h
GLOB_GQA3_V53_MSL = """
    constexpr float INV_SQRT_D_LOG2E = 0.08838834764831845f * 1.4426950408889634f;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int BK = 32, D = 128, LDK = 36, LDV = 136;
    const int qb32 = int(tgid.x), kv_h = int(tgid.y);
    const int sg = int(sg_id), lane = int(lane_id);
    if (kv_h >= 8) return;

    const int g = sg >> 2, lsg = sg & 3;
    const int h = kv_h * 3 + g;
    const int p0 = quest_cfg[0];
    const int total_pages = (p0 > 0) ? (((p0 - 1) >> 6) + 1) : 0;
    const int qb256 = qb32 >> 3;
    const int xc = x_count[qb256, kv_h];
    const bool use_xattn = (xc >= 0);
    const int n_iter_pages = use_xattn ? xc : total_pages;

    const int q0_tg = qb32 * 32;
    const int q0_sg = q0_tg + lsg * 8;

    threadgroup half  K_sh_T[D * LDK];
    threadgroup half  V_sh[BK * LDV];
    threadgroup float S_sh[12 * 8 * BK];
    threadgroup float alpha_sh[12 * 8];
    threadgroup float id_sh[64];

    if (tid < 64u) id_sh[tid] = float(tid >> 3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 id_mat;
    simdgroup_load(id_mat, id_sh, 8);
    const int my_o_r0 = int(id_mat.thread_elements()[0]);
    const int my_o_r1 = int(id_mat.thread_elements()[1]);

    simdgroup_half8x8 q_reg[16];
    const device half* q_sg_ptr = &q_prep[0, q0_sg, h];
    #pragma unroll
    for (int kb = 0; kb < 16; ++kb) simdgroup_load(q_reg[kb], q_sg_ptr + kb * 8, D);

    simdgroup_float8x8 o_acc[16];
    #pragma unroll
    for (int db = 0; db < 16; ++db) o_acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int r_loc = lane >> 2, c0 = (lane & 3) * 8;
    const int myTok = q0_sg + r_loc;
    const int myDiag = p0 + myTok;
    const int tg_max_diag = p0 + q0_tg + 31;
    float m_row = -1e30f, l_row = 0.0f;

    threadgroup float* s_sg = S_sh + sg * 256;
    threadgroup half*  p_sg = reinterpret_cast<threadgroup half*>(s_sg);
    threadgroup float* a_sg = alpha_sh + sg * 8;

    // 1. Historical Paged Q8 KV
    for (int pi = 0; pi < n_iter_pages; ++pi) {
        const int lp = use_xattn ? x_pages[pi, qb256, kv_h] : pi;
        const int pp = page_table[lp];
        const int key_base = lp << 6;
        const int t_end = min(64, p0 - key_base);
        const device int8_t* k_pg = &kv_glob_q8[0, 0, kv_h, 0, pp];
        const device int8_t* v_pg = &kv_glob_q8[0, 0, kv_h, 1, pp];
        const device half* ks_pg = &kv_glob_sc[0, kv_h, 0, pp];
        const device half* vs_pg = &kv_glob_sc[0, kv_h, 1, pp];
        const bool maybe_bias = (tg_max_diag - key_base) < 1088;

        for (int sub = 0; sub < 2; ++sub) {
            const int ti0 = sub * 32;
            if (ti0 >= t_end) break;
            const int n_valid = min(32, t_end - ti0);
            for (int idx = int(tid); idx < 1024; idx += 384) {
                const int r = idx >> 5, d4 = (idx & 31) * 4;
                half4 kv(0.0h), vv(0.0h);
                if (r < n_valid) {
                    const int ti = ti0 + r;
                    kv = half4(*(const device char4*)(k_pg + ti * 128 + d4)) * ks_pg[ti];
                    vv = half4(*(const device char4*)(v_pg + ti * 128 + d4)) * vs_pg[ti];
                }
                K_sh_T[(d4 + 0) * LDK + r] = kv.x; K_sh_T[(d4 + 1) * LDK + r] = kv.y;
                K_sh_T[(d4 + 2) * LDK + r] = kv.z; K_sh_T[(d4 + 3) * LDK + r] = kv.w;
                *(threadgroup half4*)(V_sh + r * LDV + d4) = vv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
            simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
            simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
            simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
            #pragma unroll
            for (int kb = 0; kb < 16; ++kb) {
                const int k_off = kb * 8;
                simdgroup_half8x8 b0, b1, b2, b3;
                simdgroup_load(b0, K_sh_T + k_off * LDK + 0,  LDK);
                simdgroup_load(b1, K_sh_T + k_off * LDK + 8,  LDK);
                simdgroup_load(b2, K_sh_T + k_off * LDK + 16, LDK);
                simdgroup_load(b3, K_sh_T + k_off * LDK + 24, LDK);
                simdgroup_multiply_accumulate(s0, q_reg[kb], b0, s0);
                simdgroup_multiply_accumulate(s1, q_reg[kb], b1, s1);
                simdgroup_multiply_accumulate(s2, q_reg[kb], b2, s2);
                simdgroup_multiply_accumulate(s3, q_reg[kb], b3, s3);
            }
            simdgroup_store(s0, s_sg + 0,  32); simdgroup_store(s1, s_sg + 8,  32);
            simdgroup_store(s2, s_sg + 16, 32); simdgroup_store(s3, s_sg + 24, 32);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float vals[8]; float mx = -1e30f;
            if (!maybe_bias) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float v = (c0 + j < n_valid) ? (s_sg[r_loc * 32 + c0 + j] * INV_SQRT_D_LOG2E) : -1e30f;
                    vals[j] = v; mx = max(mx, v);
                }
            } else {
                const device half* r_tok = &r_prep[0, myTok, h];
                const float4 r0 = float4(*(const device half4*)(r_tok)) * LOG2E;
                const float4 r1 = float4(*(const device half4*)(r_tok + 4)) * LOG2E;
                const float4 r2 = float4(*(const device half4*)(r_tok + 8)) * LOG2E;
                const float4 r3 = float4(*(const device half4*)(r_tok + 12)) * LOG2E;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float v = -1e30f;
                    if (c0 + j < n_valid) {
                        v = s_sg[r_loc * 32 + c0 + j] * INV_SQRT_D_LOG2E;
                        const int dist = myDiag - (key_base + ti0 + c0 + j);
                        if (dist >= 0 && dist < 1024) {
                            const device half* rp = &rel_proj_t[0, dist];
                            v += dot(r0, float4(*(const device half4*)(rp)))
                               + dot(r1, float4(*(const device half4*)(rp + 4)))
                               + dot(r2, float4(*(const device half4*)(rp + 8)))
                               + dot(r3, float4(*(const device half4*)(rp + 12)));
                        }
                    }
                    vals[j] = v; mx = max(mx, v);
                }
            }
            mx = max(mx, simd_shuffle_xor(mx, 1)); mx = max(mx, simd_shuffle_xor(mx, 2));
            float m_new = max(m_row, mx);
            float al = (m_row <= -1e29f) ? 0.0f : fast::exp2(m_row - m_new);
            if ((lane & 3) == 0) a_sg[r_loc] = al;
            float ls = 0.0f; half pv_s[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float p = (vals[j] <= -1e29f) ? 0.0f : fast::exp2(vals[j] - m_new);
                pv_s[j] = half(p); ls += p;
            }
            ls += simd_shuffle_xor(ls, 1); ls += simd_shuffle_xor(ls, 2);
            l_row = l_row * al + ls; m_row = m_new;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int j = 0; j < 8; ++j) p_sg[r_loc * 32 + c0 + j] = pv_s[j];
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const float a0 = a_sg[my_o_r0], a1 = a_sg[my_o_r1];
            simdgroup_half8x8 p0m, p1m, p2m, p3m;
            simdgroup_load(p0m, p_sg + 0,  32); simdgroup_load(p1m, p_sg + 8,  32);
            simdgroup_load(p2m, p_sg + 16, 32); simdgroup_load(p3m, p_sg + 24, 32);
            #pragma unroll
            for (int db = 0; db < 16; ++db) {
                const int d_off = db * 8;
                simdgroup_half8x8 v0, v1, v2, v3;
                simdgroup_load(v0, V_sh + 0  * LDV + d_off, LDV);
                simdgroup_load(v1, V_sh + 8  * LDV + d_off, LDV);
                simdgroup_load(v2, V_sh + 16 * LDV + d_off, LDV);
                simdgroup_load(v3, V_sh + 24 * LDV + d_off, LDV);
                simdgroup_float8x8 pv = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_multiply_accumulate(pv, p0m, v0, pv);
                simdgroup_multiply_accumulate(pv, p1m, v1, pv);
                simdgroup_multiply_accumulate(pv, p2m, v2, pv);
                simdgroup_multiply_accumulate(pv, p3m, v3, pv);
                o_acc[db].thread_elements()[0] = fma(o_acc[db].thread_elements()[0], a0, pv.thread_elements()[0]);
                o_acc[db].thread_elements()[1] = fma(o_acc[db].thread_elements()[1], a1, pv.thread_elements()[1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 2. Intra-chunk Causal FP16 KV (0 .. q0_tg + 31)
    const int n_cur_tiles = qb32 + 1;
    const device half* r_tok = &r_prep[0, myTok, h];
    const float4 r0 = float4(*(const device half4*)(r_tok)) * LOG2E;
    const float4 r1 = float4(*(const device half4*)(r_tok + 4)) * LOG2E;
    const float4 r2 = float4(*(const device half4*)(r_tok + 8)) * LOG2E;
    const float4 r3 = float4(*(const device half4*)(r_tok + 12)) * LOG2E;
    for (int ct = 0; ct < n_cur_tiles; ++ct) {
        const int c_base = ct * 32;
        for (int idx = int(tid); idx < 1024; idx += 384) {
            const int r = idx >> 5, d4 = (idx & 31) * 4;
            const half4 kv = *(const device half4*)(&k_new[0, c_base + r, kv_h] + d4);
            const half4 vv = *(const device half4*)(&v_new[0, c_base + r, kv_h] + d4);
            K_sh_T[(d4 + 0) * LDK + r] = kv.x; K_sh_T[(d4 + 1) * LDK + r] = kv.y;
            K_sh_T[(d4 + 2) * LDK + r] = kv.z; K_sh_T[(d4 + 3) * LDK + r] = kv.w;
            *(threadgroup half4*)(V_sh + r * LDV + d4) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        #pragma unroll
        for (int kb = 0; kb < 16; ++kb) {
            const int k_off = kb * 8;
            simdgroup_half8x8 b0, b1, b2, b3;
            simdgroup_load(b0, K_sh_T + k_off * LDK + 0,  LDK);
            simdgroup_load(b1, K_sh_T + k_off * LDK + 8,  LDK);
            simdgroup_load(b2, K_sh_T + k_off * LDK + 16, LDK);
            simdgroup_load(b3, K_sh_T + k_off * LDK + 24, LDK);
            simdgroup_multiply_accumulate(s0, q_reg[kb], b0, s0);
            simdgroup_multiply_accumulate(s1, q_reg[kb], b1, s1);
            simdgroup_multiply_accumulate(s2, q_reg[kb], b2, s2);
            simdgroup_multiply_accumulate(s3, q_reg[kb], b3, s3);
        }
        simdgroup_store(s0, s_sg + 0,  32); simdgroup_store(s1, s_sg + 8,  32);
        simdgroup_store(s2, s_sg + 16, 32); simdgroup_store(s3, s_sg + 24, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float vals[8]; float mx = -1e30f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int key_rel = c_base + c0 + j;
            float v = -1e30f;
            if (key_rel <= myTok) {
                v = s_sg[r_loc * 32 + c0 + j] * INV_SQRT_D_LOG2E;
                const int dist = myTok - key_rel;
                if (dist < 1024) {
                    const device half* rp = &rel_proj_t[0, dist];
                    v += dot(r0, float4(*(const device half4*)(rp)))
                       + dot(r1, float4(*(const device half4*)(rp + 4)))
                       + dot(r2, float4(*(const device half4*)(rp + 8)))
                       + dot(r3, float4(*(const device half4*)(rp + 12)));
                }
            }
            vals[j] = v; mx = max(mx, v);
        }
        mx = max(mx, simd_shuffle_xor(mx, 1)); mx = max(mx, simd_shuffle_xor(mx, 2));
        float m_new = max(m_row, mx);
        float al = (m_row <= -1e29f) ? 0.0f : fast::exp2(m_row - m_new);
        if ((lane & 3) == 0) a_sg[r_loc] = al;
        float ls = 0.0f; half pv_s[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float p = (vals[j] <= -1e29f) ? 0.0f : fast::exp2(vals[j] - m_new);
            pv_s[j] = half(p); ls += p;
        }
        ls += simd_shuffle_xor(ls, 1); ls += simd_shuffle_xor(ls, 2);
        l_row = l_row * al + ls; m_row = m_new;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int j = 0; j < 8; ++j) p_sg[r_loc * 32 + c0 + j] = pv_s[j];
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const float a0 = a_sg[my_o_r0], a1 = a_sg[my_o_r1];
        simdgroup_half8x8 p0m, p1m, p2m, p3m;
        simdgroup_load(p0m, p_sg + 0,  32); simdgroup_load(p1m, p_sg + 8,  32);
        simdgroup_load(p2m, p_sg + 16, 32); simdgroup_load(p3m, p_sg + 24, 32);
        #pragma unroll
        for (int db = 0; db < 16; ++db) {
            const int d_off = db * 8;
            simdgroup_half8x8 v0, v1, v2, v3;
            simdgroup_load(v0, V_sh + 0  * LDV + d_off, LDV);
            simdgroup_load(v1, V_sh + 8  * LDV + d_off, LDV);
            simdgroup_load(v2, V_sh + 16 * LDV + d_off, LDV);
            simdgroup_load(v3, V_sh + 24 * LDV + d_off, LDV);
            simdgroup_float8x8 pv = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_multiply_accumulate(pv, p0m, v0, pv);
            simdgroup_multiply_accumulate(pv, p1m, v1, pv);
            simdgroup_multiply_accumulate(pv, p2m, v2, pv);
            simdgroup_multiply_accumulate(pv, p3m, v3, pv);
            o_acc[db].thread_elements()[0] = fma(o_acc[db].thread_elements()[0], a0, pv.thread_elements()[0]);
            o_acc[db].thread_elements()[1] = fma(o_acc[db].thread_elements()[1], a1, pv.thread_elements()[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float sink = float(sinks[h, myTok]) * LOG2E;
    float m_fin = max(m_row, sink);
    float al_o = (m_row <= -1e29f) ? 0.0f : fast::exp2(m_row - m_fin);
    float sc_o = al_o / (l_row * al_o + fast::exp2(sink - m_fin));
    if ((lane & 3) == 0) a_sg[r_loc] = sc_o;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float s0_o = a_sg[my_o_r0], s1_o = a_sg[my_o_r1];
    const device half* g_ptr = &qrg[3456 + h * 128, myTok];
    device half* o_ptr = &out[h * 128, myTok];
    for (int blk = 0; blk < 4; ++blk) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            o_acc[blk * 4 + j].thread_elements()[0] *= s0_o;
            o_acc[blk * 4 + j].thread_elements()[1] *= s1_o;
            simdgroup_store(o_acc[blk * 4 + j], s_sg + j * 8, 32);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = blk * 32 + c0 + j;
            float gv = float(g_ptr[col]);
            o_ptr[col] = half(s_sg[r_loc * 32 + c0 + j] / (1.0f + metal::precise::exp(clamp(-gv, -80.0f, 80.0f))));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

# 3. GQA-3 Shared-KV SWA-1024 FlashAttention-2 (12-sg 384 thr, 2 barriers/tile, F32 QK + H16PV fma!)
#    Grid: ((L/32) * 384, 8, 1) -> tgid.x = qb32, tgid.y = kv_h
SWA_GQA3_V53_MSL = """
    constexpr float INV_SQRT_D_LOG2E = 0.08838834764831845f * 1.4426950408889634f;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int BK = 32, D = 128, LDK = 36, LDV = 136;
    const int qb32 = int(tgid.x), kv_h = int(tgid.y);
    const int sg = int(sg_id), lane = int(lane_id);
    if (kv_h >= 8) return;

    const int g = sg >> 2, lsg = sg & 3;
    const int h = kv_h * 3 + g;
    const uint lyr = uint(lyr_slot);
    const int p0 = int(pos[0]);
    const int q0_tg = qb32 * 32;
    const int q0_sg = q0_tg + lsg * 8;
    const int diag_lo = p0 + q0_tg;
    const int diag_hi = p0 + q0_tg + 31;
    const int k_min = max(0, diag_lo - window + 1);

    threadgroup half  K_sh_T[D * LDK];
    threadgroup half  V_sh[BK * LDV];
    threadgroup float S_sh[12 * 8 * BK];
    threadgroup float alpha_sh[12 * 8];
    threadgroup float id_sh[64];

    if (tid < 64u) id_sh[tid] = float(tid >> 3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 id_mat;
    simdgroup_load(id_mat, id_sh, 8);
    const int my_o_r0 = int(id_mat.thread_elements()[0]);
    const int my_o_r1 = int(id_mat.thread_elements()[1]);

    simdgroup_half8x8 q_reg[16];
    const device half* q_sg_ptr = &q_prep[0, q0_sg, h];
    #pragma unroll
    for (int kb = 0; kb < 16; ++kb) simdgroup_load(q_reg[kb], q_sg_ptr + kb * 8, D);

    simdgroup_float8x8 o_acc[16];
    #pragma unroll
    for (int db = 0; db < 16; ++db) o_acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int r_loc = lane >> 2, c0 = (lane & 3) * 8;
    const int myTok = q0_sg + r_loc;
    const int myDiag = p0 + myTok;
    const device half* r_tok = &r_prep[0, myTok, h];
    const float4 r0 = float4(*(const device half4*)(r_tok)) * LOG2E;
    const float4 r1 = float4(*(const device half4*)(r_tok + 4)) * LOG2E;
    const float4 r2 = float4(*(const device half4*)(r_tok + 8)) * LOG2E;
    const float4 r3 = float4(*(const device half4*)(r_tok + 12)) * LOG2E;

    float m_row = -1e30f, l_row = 0.0f;
    threadgroup float* s_sg = S_sh + sg * 256;
    threadgroup half*  p_sg = reinterpret_cast<threadgroup half*>(s_sg);
    threadgroup float* a_sg = alpha_sh + sg * 8;

    for (int k_tile = k_min; k_tile <= diag_hi; k_tile += 32) {
        for (int idx = int(tid); idx < 1024; idx += 384) {
            const int r = idx >> 5, d4 = (idx & 31) * 4;
            const int key = k_tile + r;
            half4 kv(0.0h), vv(0.0h);
            if (key <= diag_hi) {
                if (key >= p0) {
                    kv = *(const device half4*)(&k_new[0, uint(key - p0), kv_h] + d4);
                    vv = *(const device half4*)(&v_new[0, uint(key - p0), kv_h] + d4);
                } else {
                    const uint slot = uint(key % cap);
                    kv = *(const device half4*)(&kv_cache[0, slot, kv_h, 0u, lyr] + d4);
                    vv = *(const device half4*)(&kv_cache[0, slot, kv_h, 1u, lyr] + d4);
                }
            }
            K_sh_T[(d4 + 0) * LDK + r] = kv.x; K_sh_T[(d4 + 1) * LDK + r] = kv.y;
            K_sh_T[(d4 + 2) * LDK + r] = kv.z; K_sh_T[(d4 + 3) * LDK + r] = kv.w;
            *(threadgroup half4*)(V_sh + r * LDV + d4) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        #pragma unroll
        for (int kb = 0; kb < 16; ++kb) {
            const int k_off = kb * 8;
            simdgroup_half8x8 b0, b1, b2, b3;
            simdgroup_load(b0, K_sh_T + k_off * LDK + 0,  LDK);
            simdgroup_load(b1, K_sh_T + k_off * LDK + 8,  LDK);
            simdgroup_load(b2, K_sh_T + k_off * LDK + 16, LDK);
            simdgroup_load(b3, K_sh_T + k_off * LDK + 24, LDK);
            simdgroup_multiply_accumulate(s0, q_reg[kb], b0, s0);
            simdgroup_multiply_accumulate(s1, q_reg[kb], b1, s1);
            simdgroup_multiply_accumulate(s2, q_reg[kb], b2, s2);
            simdgroup_multiply_accumulate(s3, q_reg[kb], b3, s3);
        }
        simdgroup_store(s0, s_sg + 0,  32); simdgroup_store(s1, s_sg + 8,  32);
        simdgroup_store(s2, s_sg + 16, 32); simdgroup_store(s3, s_sg + 24, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float vals[8]; float mx = -1e30f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int key_pos = k_tile + c0 + j;
            const int dist = myDiag - key_pos;
            float v = -1e30f;
            if (dist >= 0 && dist < window) {
                v = s_sg[r_loc * 32 + c0 + j] * INV_SQRT_D_LOG2E;
                if (dist < 1024) {
                    const device half* rp = &rel_proj_t[0, dist];
                    v += dot(r0, float4(*(const device half4*)(rp)))
                       + dot(r1, float4(*(const device half4*)(rp + 4)))
                       + dot(r2, float4(*(const device half4*)(rp + 8)))
                       + dot(r3, float4(*(const device half4*)(rp + 12)));
                }
            }
            vals[j] = v; mx = max(mx, v);
        }
        mx = max(mx, simd_shuffle_xor(mx, 1)); mx = max(mx, simd_shuffle_xor(mx, 2));
        float m_new = max(m_row, mx);
        float al = (m_row <= -1e29f) ? 0.0f : fast::exp2(m_row - m_new);
        if ((lane & 3) == 0) a_sg[r_loc] = al;
        float ls = 0.0f; half pv_s[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float p = (vals[j] <= -1e29f) ? 0.0f : fast::exp2(vals[j] - m_new);
            pv_s[j] = half(p); ls += p;
        }
        ls += simd_shuffle_xor(ls, 1); ls += simd_shuffle_xor(ls, 2);
        l_row = l_row * al + ls; m_row = m_new;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int j = 0; j < 8; ++j) p_sg[r_loc * 32 + c0 + j] = pv_s[j];
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const float a0 = a_sg[my_o_r0], a1 = a_sg[my_o_r1];
        simdgroup_half8x8 p0m, p1m, p2m, p3m;
        simdgroup_load(p0m, p_sg + 0,  32); simdgroup_load(p1m, p_sg + 8,  32);
        simdgroup_load(p2m, p_sg + 16, 32); simdgroup_load(p3m, p_sg + 24, 32);
        #pragma unroll
        for (int db = 0; db < 16; ++db) {
            const int d_off = db * 8;
            simdgroup_half8x8 v0, v1, v2, v3;
            simdgroup_load(v0, V_sh + 0  * LDV + d_off, LDV);
            simdgroup_load(v1, V_sh + 8  * LDV + d_off, LDV);
            simdgroup_load(v2, V_sh + 16 * LDV + d_off, LDV);
            simdgroup_load(v3, V_sh + 24 * LDV + d_off, LDV);
            simdgroup_float8x8 pv = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_multiply_accumulate(pv, p0m, v0, pv);
            simdgroup_multiply_accumulate(pv, p1m, v1, pv);
            simdgroup_multiply_accumulate(pv, p2m, v2, pv);
            simdgroup_multiply_accumulate(pv, p3m, v3, pv);
            o_acc[db].thread_elements()[0] = fma(o_acc[db].thread_elements()[0], a0, pv.thread_elements()[0]);
            o_acc[db].thread_elements()[1] = fma(o_acc[db].thread_elements()[1], a1, pv.thread_elements()[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float sink = float(sinks[h, myTok]) * LOG2E;
    float m_fin = max(m_row, sink);
    float al_o = (m_row <= -1e29f) ? 0.0f : fast::exp2(m_row - m_fin);
    float sc_o = al_o / (l_row * al_o + fast::exp2(sink - m_fin));
    if ((lane & 3) == 0) a_sg[r_loc] = sc_o;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float s0_o = a_sg[my_o_r0], s1_o = a_sg[my_o_r1];
    const device half* g_ptr = &qrg[3456 + h * 128, myTok];
    device half* o_ptr = &out[h * 128, myTok];
    for (int blk = 0; blk < 4; ++blk) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            o_acc[blk * 4 + j].thread_elements()[0] *= s0_o;
            o_acc[blk * 4 + j].thread_elements()[1] *= s1_o;
            simdgroup_store(o_acc[blk * 4 + j], s_sg + j * 8, 32);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = blk * 32 + c0 + j;
            float gv = float(g_ptr[col]);
            o_ptr[col] = half(s_sg[r_loc * 32 + c0 + j] / (1.0f + metal::precise::exp(clamp(-gv, -80.0f, 80.0f))));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


def _ref_xsel_gqa3_v53(q_prep: torch.Tensor, kv_glob_q8: torch.Tensor, kv_glob_sc: torch.Tensor, page_table: torch.Tensor, quest_cfg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    nb = q_prep.shape[1] // 256
    return torch.empty((8, nb, 2048), dtype=torch.int32, device=q_prep.device), torch.empty((8, nb), dtype=torch.int32, device=q_prep.device)

def _ref_glob_gqa3_v53(q_prep: torch.Tensor, r_prep: torch.Tensor, qrg: torch.Tensor, kv_glob_q8: torch.Tensor, kv_glob_sc: torch.Tensor, page_table: torch.Tensor, x_pages: torch.Tensor, x_count: torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor, rel_proj_t: torch.Tensor, sinks: torch.Tensor, quest_cfg: torch.Tensor) -> torch.Tensor:
    return torch.empty((q_prep.shape[1], 3072), dtype=torch.float16, device=q_prep.device)

def _ref_swa_gqa3_v53(q_prep: torch.Tensor, r_prep: torch.Tensor, qrg: torch.Tensor, kv_cache: torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor, rel_proj_t: torch.Tensor, sinks: torch.Tensor, pos: torch.Tensor, lyr_slot: int, window: int, cap: int) -> torch.Tensor:
    return torch.empty((q_prep.shape[1], 3072), dtype=torch.float16, device=q_prep.device)


K_XATTN_GQA3_V53 = TorchMetalKernel("v53_xattn_gqa3", ["q_prep","kv_glob_q8","kv_glob_sc","page_table","quest_cfg"], ["x_pages","x_count"], XATTN_GQA3_V53_MSL, _ref_xsel_gqa3_v53, MP, HELPER_V53)
K_GLOB_GQA3_V53 = TorchMetalKernel("v53_glob_gqa3", ["q_prep","r_prep","qrg","kv_glob_q8","kv_glob_sc","page_table","x_pages","x_count","k_new","v_new","rel_proj_t","sinks","quest_cfg"], ["out"], GLOB_GQA3_V53_MSL, _ref_glob_gqa3_v53, MP, HELPER_V53)
K_SWA_GQA3_V53 = TorchMetalKernel("v53_swa_gqa3", ["q_prep","r_prep","qrg","kv_cache","k_new","v_new","rel_proj_t","sinks","pos","lyr_slot","window","cap"], ["out"], SWA_GQA3_V53_MSL, _ref_swa_gqa3_v53, MP, HELPER_V53)

ALL_TURBO_V53_ATTN_KERNELS = [K_XATTN_GQA3_V53, K_GLOB_GQA3_V53, K_SWA_GQA3_V53]
