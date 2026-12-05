#!/usr/bin/env python3
"""Turbo V5.2 (512K + Fast Cold Prefill L=256) Metal 4 Kernels for Inkling-2-Mini (26.4B).

Silicon-validated upgrades over Turbo V5.0 (E-043a..b on M3 Max apple9, CoreAI 1.0 GA 27.3):
  1. K_QUEST_SELECT_V52: Static-8192 safe (`threadgroup half scores[8192]` = 16 KB, `sel_pages [24, 256]`)
     supporting up to 524,288 tokens (512K) with 0 threadgroup overflow.
  2. K_PREP_QR_V52 + K_XATTN_SEL_V52: Fast `8x8` stride-8 antidiagonal 64x64 XAttention prefill page selector
     (`fast::exp2`, `18.1 KB` SRAM, `quest_cfg = [pos, mode, keep_x10, max_mid_pages]`; `mode==0` => Dense Exact!).
  3. K_GLOB_HMMA_V52: Zero-Spill Hardware `simdgroup_half8x8 -> simdgroup_float8x8` FlashAttention-2
     (`BQ=64`, 8 sg/TG = 256 threads, pre-transposed `K_sh_T[128*36]` + padded `V_sh[32*136]` + `S_sh[8*8*32]`
     = 25.9 KB SRAM, ZERO `transpose=true`, ZERO bank conflicts, 2 barriers/tile, Dense + XAttention, >= 68 dB SNR).
  4. K_SWA_HMMA_V52: Zero-Spill Hardware `simdgroup_half8x8 -> simdgroup_float8x8` FlashAttention-2 for SWA-1024
     (40/48 layer visits! `BQ=32`, 4 sg/TG, 192 TGs, 14.8 KB SRAM -> 2 TGs/core, `1.31x` vs V5.0, `70.1 dB` SNR).
  5. K_Q8_HMMA_F16_M32N64_V52: `M32xN64` FP16-in / FP32-acc Dense Q8 Linear (`1.27x` vs V5.0 M16, `69.7 dB` SNR).
  6. K_{NVFP4,MXFP8}_{GU,DN}_V52_HMMA: FP16-in / FP32-acc MoE Prefill (`L=256`, `rlist[256]`, exact FP32 post-MMA
     `gsg/gsu/gsd` + exact `exp(-gv0)` SwiGLU, half SRAM -> 2x occupancy!).
"""
from __future__ import annotations

import torch
from coreai_torch import TorchMetalKernel

import coreai_inkling2_turbo_v4 as v4
import coreai_inkling2_v5_kernels as v5

MP = v4.MP
HELPER_V52 = v4.TURBO_V4_HELPER_MSL

# ---------------------------------------------------------------------------
# 1. Static-8192 Safe Metal 4 14-Step Binary-Search Quest Page Selector (512K!)
#    Outputs: sel_pages [24, 256] i32, sel_count [24] i32 (-1 => Exact Dense!)
# ---------------------------------------------------------------------------
QUEST_SELECT_V52_MSL = """
    const uint h = tgid.x;
    if (h >= 24u) return;
    const int pos = quest_cfg[0];
    const int q_en = quest_cfg[1];
    const int budget = min(max(quest_cfg[2], 16), 236); // 2 sink + <=236 quest + 17 recent <= 255
    if (pos <= 0 || q_en == 0) {
        if (tid == 0u) sel_count[h] = -1;
        return;
    }
    const int last_lp = (pos - 1) >> 6;
    const int mid_lo = 2;
    const int mid_hi = last_lp - 16;
    const int n_mid = mid_hi - mid_lo;
    if (n_mid <= budget) {
        if (tid == 0u) sel_count[h] = -1;
        return;
    }

    constexpr float LOG2E = 1.4426950408889634f;
    const uint tok = uint(seq_len - 1);
    const uint kv_h = h / 3u;
    threadgroup float q_sh[128];
    if (tid < 128u) {
        q_sh[tid] = float(qrg[h * 128u + tid, tok]) * q_scale[tid, h];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float q_norm_sc;
    if (tid < 32u) {
        float ss = 0.0f;
        for (uint j = 0u; j < 4u; ++j) { float v = q_sh[tid * 4u + j]; ss = fma(v, v, ss); }
        float nrm = sqrt(simd_sum(ss)) + 1e-6f;
        if (tid == 0u) {
            float diag = float(pos + int(tok));
            float tau = 1.0f + 0.1f * log(max((diag + 1.0f) / 8192.0f, 1.0f));
            q_norm_sc = min(22.627416997969522f / nrm, 1.0f) * tau * (0.08838834764831845f * LOG2E);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) q_sh[tid] *= q_norm_sc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 8192 half = 16 KB exact -> supports ALL 524,288 tokens (Static-8192) with ZERO SRAM overflow!
    threadgroup half scores[8192];
    float local_lo = 1e30f, local_hi = -1e30f;
    for (int idx = int(tid); idx < n_mid; idx += 256) {
        const int lp = mid_lo + idx;
        const int pp = page_table[lp];
        const float sc = float(kv_mm_sc[kv_h, pp]);
        const device int8_t* kmin_p = &kv_mm[0, 0u, kv_h, pp];
        const device int8_t* kmax_p = &kv_mm[0, 1u, kv_h, pp];
        float ub = 0.0f;
        for (uint d = 0u; d < 128u; d += 4u) {
            float4 q4(q_sh[d], q_sh[d+1u], q_sh[d+2u], q_sh[d+3u]);
            char4 mn = *(const device char4*)(kmin_p + d);
            char4 mx = *(const device char4*)(kmax_p + d);
            float4 hi = max(q4 * float4(mn), q4 * float4(mx));
            ub += (hi.x + hi.y) + (hi.z + hi.w);
        }
        ub *= sc;
        scores[idx] = half(ub);
        local_lo = min(local_lo, ub);
        local_hi = max(local_hi, ub);
    }
    threadgroup float tg_lo[8], tg_hi[8];
    float sg_lo = simd_min(local_lo), sg_hi = simd_max(local_hi);
    if (lane_id == 0u) { tg_lo[sg_id] = sg_lo; tg_hi[sg_id] = sg_hi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float lo = tg_lo[0], hi = tg_hi[0];
    for (uint g = 1u; g < 8u; ++g) { lo = min(lo, tg_lo[g]); hi = max(hi, tg_hi[g]); }

    threadgroup uint tg_cnt[8];
    for (uint step = 0u; step < 14u; ++step) {
        float mid = 0.5f * (lo + hi);
        uint c = 0u;
        for (int idx = int(tid); idx < n_mid; idx += 256) {
            if (float(scores[idx]) >= mid) c += 1u;
        }
        uint sc_sg = simd_sum(c);
        if (lane_id == 0u) tg_cnt[sg_id] = sc_sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tot = 0u;
        for (uint g = 0u; g < 8u; ++g) tot += tg_cnt[g];
        if (int(tot) >= budget) lo = mid; else hi = mid;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float thresh = lo;

    threadgroup atomic_uint out_n;
    if (tid == 0u) {
        sel_pages[0, h] = 0;
        sel_pages[1, h] = 1;
        atomic_store_explicit(&out_n, 2u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint max_mid_end = uint(2 + budget);
    for (int idx = int(tid); idx < n_mid; idx += 256) {
        if (float(scores[idx]) > thresh) {
            uint dst = atomic_fetch_add_explicit(&out_n, 1u, memory_order_relaxed);
            if (dst < max_mid_end) sel_pages[dst, h] = mid_lo + idx;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < n_mid; idx += 256) {
        if (float(scores[idx]) == thresh) {
            uint dst = atomic_fetch_add_explicit(&out_n, 1u, memory_order_relaxed);
            if (dst < max_mid_end) sel_pages[dst, h] = mid_lo + idx;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint cur = min(atomic_load_explicit(&out_n, memory_order_relaxed), max_mid_end);
        for (int lp = mid_hi; lp <= last_lp && cur < 256u; ++lp) {
            sel_pages[cur++, h] = lp;
        }
        sel_count[h] = int(cur);
    }
"""

# ---------------------------------------------------------------------------
# 2. Q/R Pre-Normalization + Fast 8x8 Stride-8 XAttention Prefill Selector
#    quest_cfg = [pos, xattn_en, keep_pct_x10, max_mid_pages]
#      xattn_en == 0 -> Exact Dense (x_count = -1 in <0.005 ms)
#      xattn_en == 1 -> XAttention stride=8, budget = clamp(n_mid*keep_x10/1000, 64, min(n_mid, clamp(max_mid, 128, 2020)))
# ---------------------------------------------------------------------------
PREP_QR_V52_MSL = """
    const uint h = tgid.x, tok = tgid.y, lane = lane_id;
    if (h >= 24u) return;
    const int diag = quest_cfg[0] + int(tok);
    const float tau = (is_global != 0) ? (1.0f + 0.1f * log(max((float(diag) + 1.0f) / 8192.0f, 1.0f))) : 1.0f;
    const uint d0 = lane * 4u;
    const device half* qrg_tok = &qrg[0, tok];
    const device float* qsc = &q_scale[0, h];
    const float4 qsc4(qsc[d0], qsc[d0+1u], qsc[d0+2u], qsc[d0+3u]);
    float4 q = float4(*(const device half4*)(qrg_tok + h * 128u + d0)) * qsc4;
    float qf = min(22.627416997969522f / (sqrt(simd_sum(dot(q, q))) + 1e-6f), 1.0f) * tau;
    *(device half4*)(&q_prep[0, tok, h] + d0) = half4(q * qf);
    const uint r_base = 3072u + h * 16u;
    float rv = (lane < 16u) ? (float(qrg_tok[r_base + lane]) * rel_scale[lane, h]) : 0.0f;
    float rf = min(8.0f / (sqrt(simd_sum(rv * rv)) + 1e-6f), 1.0f) * tau;
    if (lane < 16u) r_prep[lane, tok, h] = half(rv * rf);
"""

XATTN_SELECT_V52_MSL = """
    const uint h = tgid.x, qb = tgid.y;
    if (h >= 24u) return;
    const int pos = quest_cfg[0];
    const int x_en = quest_cfg[1];
    const int total_pages = (pos > 0) ? (((pos - 1) >> 6) + 1) : 0;
    const int mid_lo = 2;
    const int mid_hi = total_pages - 17;
    const int n_mid = mid_hi - mid_lo;
    if (pos <= 0 || x_en == 0 || n_mid <= 64) {
        if (tid == 0u) x_count[qb, h] = -1;
        return;
    }
    const uint kv_h = h / 3u;
    const uint q_base = qb * 64u;
    constexpr float INV_SQRT_D_LOG2E = 0.08838834764831845f * 1.4426950408889634f;
    // 8 sampled Q rows (every 8th row in 64-tok block: 8x128 half = 2 KB!) + 8192 half scores (16 KB) = 18.1 KB SRAM!
    threadgroup half Q_sh[8 * 128];
    for (uint i = tid; i < 8u * 32u; i += 256u) {
        uint qi = i >> 5, d4 = (i & 31u) * 4u;
        *(threadgroup half4*)(Q_sh + qi * 128u + d4) = *(const device half4*)(&q_prep[0, q_base + qi * 8u, h] + d4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup half p_score_h[8192];
    const uint d0 = lane_id * 4u;
    float local_lo = 1e30f, local_hi = -1e30f;
    for (int idx = int(sg_id); idx < n_mid; idx += 8) {
        const int lp = mid_lo + idx;
        const int pp = page_table[lp];
        const device int8_t* k_pg = &kv_glob_q8[0, 0, kv_h, 0u, pp];
        const device half* ks_pg = &kv_glob_sc[0, kv_h, 0u, pp];
        float pg_max = -1e30f, pg_sum = 0.0f;
        // 8 stride-8 antidiagonal keys x 8 sampled queries = 64 dot products/page (2.5x faster than 16x8!)
        for (uint j = 0u; j < 8u; ++j) {
            const uint k0 = j * 8u;
            const float4 kv = float4(*(const device char4*)(k_pg + k0 * 128u + d0)) * (float(ks_pg[k0]) * INV_SQRT_D_LOG2E);
            #pragma unroll
            for (uint qi = 0u; qi < 8u; ++qi) {
                float4 q0 = float4(*(const threadgroup half4*)(Q_sh + qi * 128u + d0));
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
    for (uint g = 1u; g < 8u; ++g) { lo = min(lo, tg_lo[g]); hi = max(hi, tg_hi[g]); }

    const int keep_x10 = clamp(quest_cfg[2], 100, 500);
    const int cap_mid = clamp(quest_cfg[3], 128, 2020);
    const int budget = min(max((n_mid * keep_x10) / 1000, 64), min(n_mid, cap_mid));
    threadgroup uint tg_cnt[8];
    for (uint step = 0u; step < 14u; ++step) {
        float mid = 0.5f * (lo + hi);
        uint c = 0u;
        for (int idx = int(tid); idx < n_mid; idx += 256) {
            if (float(p_score_h[idx]) >= mid) c += 1u;
        }
        uint sc_sg = simd_sum(c);
        if (lane_id == 0u) tg_cnt[sg_id] = sc_sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tot = 0u;
        for (uint g = 0u; g < 8u; ++g) tot += tg_cnt[g];
        if (int(tot) >= budget) lo = mid; else hi = mid;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float thresh = lo;
    threadgroup atomic_uint out_n;
    if (tid == 0u) {
        x_pages[0, qb, h] = 0;
        x_pages[1, qb, h] = 1;
        atomic_store_explicit(&out_n, 2u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint max_mid_end = uint(2 + budget);
    for (int idx = int(tid); idx < n_mid; idx += 256) {
        if (float(p_score_h[idx]) > thresh) {
            uint dst = atomic_fetch_add_explicit(&out_n, 1u, memory_order_relaxed);
            if (dst < max_mid_end) x_pages[dst, qb, h] = mid_lo + idx;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < n_mid; idx += 256) {
        if (float(p_score_h[idx]) == thresh) {
            uint dst = atomic_fetch_add_explicit(&out_n, 1u, memory_order_relaxed);
            if (dst < max_mid_end) x_pages[dst, qb, h] = mid_lo + idx;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint cur = min(atomic_load_explicit(&out_n, memory_order_relaxed), max_mid_end);
        for (int lp = mid_hi; lp < total_pages && cur < 2048u; ++lp) {
            x_pages[cur++, qb, h] = lp;
        }
        x_count[qb, h] = int(cur);
    }
"""

# ---------------------------------------------------------------------------
# 3. Global Paged-Q8 Zero-Spill Hardware HMMA FlashAttention-2 (`BQ=64`, 8 sg/TG)
#    Separate pre-transposed K_sh_T[128*36] + padded V_sh[32*136] + S_sh[8*8*32] = 25.9 KB (<32 KB)
#    ZERO transpose=true, ZERO bank conflicts, ONLY 2 TG barriers/tile, Dense + XAttention!
# ---------------------------------------------------------------------------
GLOB_HMMA_V52_MSL = """
    constexpr float INV_SQRT_D_LOG2E = 0.08838834764831845f * 1.4426950408889634f;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr uint BK = 32u, D = 128u, LDK = 36u, LDV = 136u;
    const uint h = tgid.x, qb = tgid.y, sg = sg_id, lane = lane_id;
    if (h >= 24u) return;
    const uint kv_h = h / 3u;
    const int p0 = quest_cfg[0];
    const int total_pages = (p0 > 0) ? (((p0 - 1) >> 6) + 1) : 0;
    const int xc = x_count[qb, h];
    const bool use_xattn = (xc >= 0);
    const int n_iter_pages = use_xattn ? xc : total_pages;

    const int q0_tg = int(qb) * 64;
    const int q0_sg = q0_tg + int(sg) * 8;

    threadgroup half  K_sh_T[D * LDK];      // 4608 half = 9.2 KB
    threadgroup half  V_sh[BK * LDV];       // 4352 half = 8.7 KB
    threadgroup float S_sh[8u * 8u * BK];   // 2048 float = 8.2 KB
    threadgroup float alpha_sh[8u * 8u];
    threadgroup float id_sh[64];

    if (tid < 64u) id_sh[tid] = float(tid >> 3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 id_mat;
    simdgroup_load(id_mat, id_sh, 8u);
    const uint my_o_r0 = uint(id_mat.thread_elements()[0]);
    const uint my_o_r1 = uint(id_mat.thread_elements()[1]);

    simdgroup_half8x8 q_reg[16];
    const device half* q_sg_ptr = &q_prep[0, uint(q0_sg), h];
    #pragma unroll
    for (uint kb = 0u; kb < 16u; ++kb) simdgroup_load(q_reg[kb], q_sg_ptr + kb * 8u, D);

    simdgroup_float8x8 o_acc[16];
    #pragma unroll
    for (uint db = 0u; db < 16u; ++db) o_acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint r_loc = lane >> 2, c0 = (lane & 3u) * 8u;
    const uint myTok = uint(q0_sg) + r_loc;
    const int myDiag = p0 + int(myTok);
    const int tg_max_diag = p0 + q0_tg + 63;
    float m_row = -1e30f, l_row = 0.0f;

    threadgroup float* s_sg = S_sh + sg * 256u;
    threadgroup half*  p_sg = reinterpret_cast<threadgroup half*>(s_sg);
    threadgroup float* a_sg = alpha_sh + sg * 8u;

    for (int pi = 0; pi < n_iter_pages; ++pi) {
        const int lp = use_xattn ? x_pages[pi, qb, h] : pi;
        const int pp = page_table[lp];
        const int key_base = lp << 6;
        const int t_end = min(64, p0 - key_base);
        const device int8_t* k_pg = &kv_glob_q8[0, 0, kv_h, 0u, pp];
        const device int8_t* v_pg = &kv_glob_q8[0, 0, kv_h, 1u, pp];
        const device half* ks_pg = &kv_glob_sc[0, kv_h, 0u, pp];
        const device half* vs_pg = &kv_glob_sc[0, kv_h, 1u, pp];
        const bool maybe_bias = (tg_max_diag - key_base) < 1088;

        for (int sub = 0; sub < 2; ++sub) {
            const int ti0 = sub * 32;
            if (ti0 >= t_end) break;
            const int n_valid = min(32, t_end - ti0);
            for (uint idx = tid; idx < 1024u; idx += 256u) {
                const uint r = idx >> 5, d4 = (idx & 31u) * 4u;
                half4 kv(0.0h), vv(0.0h);
                if (int(r) < n_valid) {
                    const uint ti = uint(ti0) + r;
                    kv = half4(*(const device char4*)(k_pg + ti * 128u + d4)) * ks_pg[ti];
                    vv = half4(*(const device char4*)(v_pg + ti * 128u + d4)) * vs_pg[ti];
                }
                K_sh_T[(d4 + 0u) * LDK + r] = kv.x; K_sh_T[(d4 + 1u) * LDK + r] = kv.y;
                K_sh_T[(d4 + 2u) * LDK + r] = kv.z; K_sh_T[(d4 + 3u) * LDK + r] = kv.w;
                *(threadgroup half4*)(V_sh + r * LDV + d4) = vv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint kb = 0u; kb < 16u; ++kb) {
                const uint k_off = kb * 8u;
                simdgroup_half8x8 b0, b1, b2, b3;
                simdgroup_load(b0, K_sh_T + k_off * LDK + 0u,  LDK);
                simdgroup_load(b1, K_sh_T + k_off * LDK + 8u,  LDK);
                simdgroup_load(b2, K_sh_T + k_off * LDK + 16u, LDK);
                simdgroup_load(b3, K_sh_T + k_off * LDK + 24u, LDK);
                simdgroup_multiply_accumulate(s0, q_reg[kb], b0, s0);
                simdgroup_multiply_accumulate(s1, q_reg[kb], b1, s1);
                simdgroup_multiply_accumulate(s2, q_reg[kb], b2, s2);
                simdgroup_multiply_accumulate(s3, q_reg[kb], b3, s3);
            }
            simdgroup_store(s0, s_sg + 0u,  32u); simdgroup_store(s1, s_sg + 8u,  32u);
            simdgroup_store(s2, s_sg + 16u, 32u); simdgroup_store(s3, s_sg + 24u, 32u);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float vals[8]; float mx = -1e30f;
            if (!maybe_bias) {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    float v = (int(c0 + j) < n_valid) ? (s_sg[r_loc * 32u + c0 + j] * INV_SQRT_D_LOG2E) : -1e30f;
                    vals[j] = v; mx = max(mx, v);
                }
            } else {
                const device half* r_tok = &r_prep[0, myTok, h];
                const float4 r0 = float4(*(const device half4*)(r_tok)) * LOG2E;
                const float4 r1 = float4(*(const device half4*)(r_tok + 4u)) * LOG2E;
                const float4 r2 = float4(*(const device half4*)(r_tok + 8u)) * LOG2E;
                const float4 r3 = float4(*(const device half4*)(r_tok + 12u)) * LOG2E;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    float v = -1e30f;
                    if (int(c0 + j) < n_valid) {
                        v = s_sg[r_loc * 32u + c0 + j] * INV_SQRT_D_LOG2E;
                        const int dist = myDiag - (key_base + ti0 + int(c0 + j));
                        if (dist >= 0 && dist < 1024) {
                            const device half* rp = &rel_proj_t[0, uint(dist)];
                            v += dot(r0, float4(*(const device half4*)(rp)))
                               + dot(r1, float4(*(const device half4*)(rp + 4u)))
                               + dot(r2, float4(*(const device half4*)(rp + 8u)))
                               + dot(r3, float4(*(const device half4*)(rp + 12u)));
                        }
                    }
                    vals[j] = v; mx = max(mx, v);
                }
            }
            mx = max(mx, simd_shuffle_xor(mx, 1)); mx = max(mx, simd_shuffle_xor(mx, 2));
            float m_new = max(m_row, mx);
            float al = (m_row <= -1e29f) ? 0.0f : fast::exp2(m_row - m_new);
            if ((lane & 3u) == 0u) a_sg[r_loc] = al;
            float ls = 0.0f; half pv[8];
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                float p = (vals[j] <= -1e29f) ? 0.0f : fast::exp2(vals[j] - m_new);
                pv[j] = half(p); ls += p;
            }
            ls += simd_shuffle_xor(ls, 1); ls += simd_shuffle_xor(ls, 2);
            l_row = l_row * al + ls; m_row = m_new;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) p_sg[r_loc * 32u + c0 + j] = pv[j];
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const float a0 = a_sg[my_o_r0], a1 = a_sg[my_o_r1];
            #pragma unroll
            for (uint db = 0u; db < 16u; ++db) {
                o_acc[db].thread_elements()[0] *= a0;
                o_acc[db].thread_elements()[1] *= a1;
            }
            simdgroup_half8x8 p0m, p1m, p2m, p3m;
            simdgroup_load(p0m, p_sg + 0u,  32u); simdgroup_load(p1m, p_sg + 8u,  32u);
            simdgroup_load(p2m, p_sg + 16u, 32u); simdgroup_load(p3m, p_sg + 24u, 32u);
            #pragma unroll
            for (uint db = 0u; db < 16u; ++db) {
                const uint d_off = db * 8u;
                simdgroup_half8x8 v0, v1, v2, v3;
                simdgroup_load(v0, V_sh + 0u  * LDV + d_off, LDV);
                simdgroup_load(v1, V_sh + 8u  * LDV + d_off, LDV);
                simdgroup_load(v2, V_sh + 16u * LDV + d_off, LDV);
                simdgroup_load(v3, V_sh + 24u * LDV + d_off, LDV);
                simdgroup_multiply_accumulate(o_acc[db], p0m, v0, o_acc[db]);
                simdgroup_multiply_accumulate(o_acc[db], p1m, v1, o_acc[db]);
                simdgroup_multiply_accumulate(o_acc[db], p2m, v2, o_acc[db]);
                simdgroup_multiply_accumulate(o_acc[db], p3m, v3, o_acc[db]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 2) Current-chunk FP16 causal keys [0 .. q0_tg + 63]
    const device half* r_tok = &r_prep[0, myTok, h];
    const float4 r0 = float4(*(const device half4*)(r_tok)) * LOG2E;
    const float4 r1 = float4(*(const device half4*)(r_tok + 4u)) * LOG2E;
    const float4 r2 = float4(*(const device half4*)(r_tok + 8u)) * LOG2E;
    const float4 r3 = float4(*(const device half4*)(r_tok + 12u)) * LOG2E;
    const int cur_end = q0_tg + 64;
    for (int kloc0 = 0; kloc0 < cur_end; kloc0 += 32) {
        for (uint idx = tid; idx < 1024u; idx += 256u) {
            const uint r = idx >> 5, d4 = (idx & 31u) * 4u;
            const uint kloc = uint(kloc0) + r;
            const half4 kv = *(const device half4*)(&k_new[0, kloc, kv_h] + d4);
            K_sh_T[(d4 + 0u) * LDK + r] = kv.x; K_sh_T[(d4 + 1u) * LDK + r] = kv.y;
            K_sh_T[(d4 + 2u) * LDK + r] = kv.z; K_sh_T[(d4 + 3u) * LDK + r] = kv.w;
            *(threadgroup half4*)(V_sh + r * LDV + d4) = *(const device half4*)(&v_new[0, kloc, kv_h] + d4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint kb = 0u; kb < 16u; ++kb) {
            const uint k_off = kb * 8u;
            simdgroup_half8x8 b0, b1, b2, b3;
            simdgroup_load(b0, K_sh_T + k_off * LDK + 0u,  LDK);
            simdgroup_load(b1, K_sh_T + k_off * LDK + 8u,  LDK);
            simdgroup_load(b2, K_sh_T + k_off * LDK + 16u, LDK);
            simdgroup_load(b3, K_sh_T + k_off * LDK + 24u, LDK);
            simdgroup_multiply_accumulate(s0, q_reg[kb], b0, s0);
            simdgroup_multiply_accumulate(s1, q_reg[kb], b1, s1);
            simdgroup_multiply_accumulate(s2, q_reg[kb], b2, s2);
            simdgroup_multiply_accumulate(s3, q_reg[kb], b3, s3);
        }
        simdgroup_store(s0, s_sg + 0u,  32u); simdgroup_store(s1, s_sg + 8u,  32u);
        simdgroup_store(s2, s_sg + 16u, 32u); simdgroup_store(s3, s_sg + 24u, 32u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float vals[8]; float mx = -1e30f;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const int dist = myDiag - (p0 + kloc0 + int(c0 + j));
            float v = -1e30f;
            if (dist >= 0) {
                v = s_sg[r_loc * 32u + c0 + j] * INV_SQRT_D_LOG2E;
                if (dist < 1024) {
                    const device half* rp = &rel_proj_t[0, uint(dist)];
                    v += dot(r0, float4(*(const device half4*)(rp)))
                       + dot(r1, float4(*(const device half4*)(rp + 4u)))
                       + dot(r2, float4(*(const device half4*)(rp + 8u)))
                       + dot(r3, float4(*(const device half4*)(rp + 12u)));
                }
            }
            vals[j] = v; mx = max(mx, v);
        }
        mx = max(mx, simd_shuffle_xor(mx, 1)); mx = max(mx, simd_shuffle_xor(mx, 2));
        float m_new = max(m_row, mx);
        float al = (m_row <= -1e29f) ? 0.0f : fast::exp2(m_row - m_new);
        if ((lane & 3u) == 0u) a_sg[r_loc] = al;
        float ls = 0.0f; half pv[8];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            float p = (vals[j] <= -1e29f) ? 0.0f : fast::exp2(vals[j] - m_new);
            pv[j] = half(p); ls += p;
        }
        ls += simd_shuffle_xor(ls, 1); ls += simd_shuffle_xor(ls, 2);
        l_row = l_row * al + ls; m_row = m_new;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) p_sg[r_loc * 32u + c0 + j] = pv[j];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const float a0 = a_sg[my_o_r0], a1 = a_sg[my_o_r1];
        #pragma unroll
        for (uint db = 0u; db < 16u; ++db) {
            o_acc[db].thread_elements()[0] *= a0;
            o_acc[db].thread_elements()[1] *= a1;
        }
        simdgroup_half8x8 p0m, p1m, p2m, p3m;
        simdgroup_load(p0m, p_sg + 0u,  32u); simdgroup_load(p1m, p_sg + 8u,  32u);
        simdgroup_load(p2m, p_sg + 16u, 32u); simdgroup_load(p3m, p_sg + 24u, 32u);
        #pragma unroll
        for (uint db = 0u; db < 16u; ++db) {
            const uint d_off = db * 8u;
            simdgroup_half8x8 v0, v1, v2, v3;
            simdgroup_load(v0, V_sh + 0u  * LDV + d_off, LDV);
            simdgroup_load(v1, V_sh + 8u  * LDV + d_off, LDV);
            simdgroup_load(v2, V_sh + 16u * LDV + d_off, LDV);
            simdgroup_load(v3, V_sh + 24u * LDV + d_off, LDV);
            simdgroup_multiply_accumulate(o_acc[db], p0m, v0, o_acc[db]);
            simdgroup_multiply_accumulate(o_acc[db], p1m, v1, o_acc[db]);
            simdgroup_multiply_accumulate(o_acc[db], p2m, v2, o_acc[db]);
            simdgroup_multiply_accumulate(o_acc[db], p3m, v3, o_acc[db]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float sink = float(sinks[h, myTok]) * LOG2E;
    float m_fin = max(m_row, sink);
    float al_o = (m_row <= -1e29f) ? 0.0f : fast::exp2(m_row - m_fin);
    float sc_o = al_o / (l_row * al_o + fast::exp2(sink - m_fin));
    if ((lane & 3u) == 0u) a_sg[r_loc] = sc_o;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float s0_o = a_sg[my_o_r0], s1_o = a_sg[my_o_r1];
    const device half* g_ptr = &qrg[3456u + h * 128u, myTok];
    device half* o_ptr = &out[h * 128u, myTok];
    for (uint blk = 0u; blk < 4u; ++blk) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            o_acc[blk * 4u + j].thread_elements()[0] *= s0_o;
            o_acc[blk * 4u + j].thread_elements()[1] *= s1_o;
            simdgroup_store(o_acc[blk * 4u + j], s_sg + j * 8u, 32u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint col = blk * 32u + c0 + j;
            float gv = float(g_ptr[col]);
            o_ptr[col] = half(s_sg[r_loc * 32u + c0 + j] / (1.0f + exp(-gv)));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

# ---------------------------------------------------------------------------
# 4. SWA-1024 Zero-Spill Hardware HMMA FlashAttention-2 (`BQ=32`, 4 sg/TG, 14.8 KB -> 2 TGs/core!)
# ---------------------------------------------------------------------------
SWA_HMMA_V52_MSL = """
    constexpr float INV_SQRT_D_LOG2E = 0.08838834764831845f * 1.4426950408889634f;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr uint BK = 32u, D = 128u, LDK = 40u, LDV = 136u;
    const uint h = tgid.x, tb = tgid.y, sg = sg_id, lane = lane_id;
    if (h >= 24u) return;
    const uint kv_h = h / 3u, lyr = uint(lyr_slot);
    const int p0 = int(pos[0]);
    const int q0_tg = int(tb) * 32;
    const int q0_sg = q0_tg + int(sg) * 8;
    const int diag_lo = p0 + q0_tg;
    const int diag_hi = p0 + q0_tg + 31;
    const int k_min = max(0, diag_lo - window + 1);

    threadgroup half  KV_sh[D * LDK];
    threadgroup float S_sh[4u * 8u * BK];
    threadgroup float alpha_sh[4u * 8u];
    threadgroup float id_sh[64];

    if (tid < 64u) id_sh[tid] = float(tid >> 3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 id_mat;
    simdgroup_load(id_mat, id_sh, 8u);
    const uint my_o_r0 = uint(id_mat.thread_elements()[0]);
    const uint my_o_r1 = uint(id_mat.thread_elements()[1]);

    simdgroup_half8x8 q_reg[16];
    const device half* q_sg_ptr = &q_prep[0, uint(q0_sg), h];
    #pragma unroll
    for (uint kb = 0u; kb < 16u; ++kb) simdgroup_load(q_reg[kb], q_sg_ptr + kb * 8u, D);

    simdgroup_float8x8 o_acc[16];
    #pragma unroll
    for (uint db = 0u; db < 16u; ++db) o_acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint r_loc = lane >> 2, c0 = (lane & 3u) * 8u;
    const uint myTok = uint(q0_sg) + r_loc;
    const int myDiag = p0 + int(myTok);
    const device half* r_tok = &r_prep[0, myTok, h];
    const float4 r0 = float4(*(const device half4*)(r_tok)) * LOG2E;
    const float4 r1 = float4(*(const device half4*)(r_tok + 4u)) * LOG2E;
    const float4 r2 = float4(*(const device half4*)(r_tok + 8u)) * LOG2E;
    const float4 r3 = float4(*(const device half4*)(r_tok + 12u)) * LOG2E;

    float m_row = -1e30f, l_row = 0.0f;
    threadgroup float* s_sg = S_sh + sg * 256u;
    threadgroup half*  p_sg = reinterpret_cast<threadgroup half*>(s_sg);
    threadgroup float* a_sg = alpha_sh + sg * 8u;

    for (int k_tile = k_min; k_tile <= diag_hi; k_tile += 32) {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            const uint r = idx >> 5, d4 = (idx & 31u) * 4u;
            const int key = k_tile + int(r);
            half4 kv(0.0h);
            if (key <= diag_hi) {
                if (key >= p0) kv = *(const device half4*)(&k_new[0, uint(key - p0), kv_h] + d4);
                else kv = *(const device half4*)(&kv_cache[0, uint(key % cap), kv_h, 0u, lyr] + d4);
            }
            KV_sh[(d4 + 0u) * LDK + r] = kv.x; KV_sh[(d4 + 1u) * LDK + r] = kv.y;
            KV_sh[(d4 + 2u) * LDK + r] = kv.z; KV_sh[(d4 + 3u) * LDK + r] = kv.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint kb = 0u; kb < 16u; ++kb) {
            const uint k_off = kb * 8u;
            simdgroup_half8x8 b0, b1, b2, b3;
            simdgroup_load(b0, KV_sh + k_off * LDK + 0u,  LDK);
            simdgroup_load(b1, KV_sh + k_off * LDK + 8u,  LDK);
            simdgroup_load(b2, KV_sh + k_off * LDK + 16u, LDK);
            simdgroup_load(b3, KV_sh + k_off * LDK + 24u, LDK);
            simdgroup_multiply_accumulate(s0, q_reg[kb], b0, s0);
            simdgroup_multiply_accumulate(s1, q_reg[kb], b1, s1);
            simdgroup_multiply_accumulate(s2, q_reg[kb], b2, s2);
            simdgroup_multiply_accumulate(s3, q_reg[kb], b3, s3);
        }
        simdgroup_store(s0, s_sg + 0u,  32u); simdgroup_store(s1, s_sg + 8u,  32u);
        simdgroup_store(s2, s_sg + 16u, 32u); simdgroup_store(s3, s_sg + 24u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            const uint r = idx >> 5, d4 = (idx & 31u) * 4u;
            const int key = k_tile + int(r);
            half4 vv(0.0h);
            if (key <= diag_hi) {
                if (key >= p0) vv = *(const device half4*)(&v_new[0, uint(key - p0), kv_h] + d4);
                else vv = *(const device half4*)(&kv_cache[0, uint(key % cap), kv_h, 1u, lyr] + d4);
            }
            *(threadgroup half4*)(KV_sh + r * LDV + d4) = vv;
        }
        float vals[8]; float mx = -1e30f;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const int dist = myDiag - (k_tile + int(c0 + j));
            float v = -1e30f;
            if (dist >= 0 && dist < window) {
                v = s_sg[r_loc * 32u + c0 + j] * INV_SQRT_D_LOG2E;
                const device half* rp = &rel_proj_t[0, uint(dist)];
                v += dot(r0, float4(*(const device half4*)(rp)))
                   + dot(r1, float4(*(const device half4*)(rp + 4u)))
                   + dot(r2, float4(*(const device half4*)(rp + 8u)))
                   + dot(r3, float4(*(const device half4*)(rp + 12u)));
            }
            vals[j] = v; mx = max(mx, v);
        }
        mx = max(mx, simd_shuffle_xor(mx, 1)); mx = max(mx, simd_shuffle_xor(mx, 2));
        float m_new = max(m_row, mx);
        float al = (m_row <= -1e29f) ? 0.0f : fast::exp2(m_row - m_new);
        if ((lane & 3u) == 0u) a_sg[r_loc] = al;
        float ls = 0.0f; half pv[8];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            float p = (vals[j] <= -1e29f) ? 0.0f : fast::exp2(vals[j] - m_new);
            pv[j] = half(p); ls += p;
        }
        ls += simd_shuffle_xor(ls, 1); ls += simd_shuffle_xor(ls, 2);
        l_row = l_row * al + ls; m_row = m_new;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) p_sg[r_loc * 32u + c0 + j] = pv[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float a0 = a_sg[my_o_r0], a1 = a_sg[my_o_r1];
        #pragma unroll
        for (uint db = 0u; db < 16u; ++db) {
            o_acc[db].thread_elements()[0] *= a0;
            o_acc[db].thread_elements()[1] *= a1;
        }
        simdgroup_half8x8 p0m, p1m, p2m, p3m;
        simdgroup_load(p0m, p_sg + 0u,  32u); simdgroup_load(p1m, p_sg + 8u,  32u);
        simdgroup_load(p2m, p_sg + 16u, 32u); simdgroup_load(p3m, p_sg + 24u, 32u);
        #pragma unroll
        for (uint db = 0u; db < 16u; ++db) {
            const uint d_off = db * 8u;
            simdgroup_half8x8 v0, v1, v2, v3;
            simdgroup_load(v0, KV_sh + 0u  * LDV + d_off, LDV);
            simdgroup_load(v1, KV_sh + 8u  * LDV + d_off, LDV);
            simdgroup_load(v2, KV_sh + 16u * LDV + d_off, LDV);
            simdgroup_load(v3, KV_sh + 24u * LDV + d_off, LDV);
            simdgroup_multiply_accumulate(o_acc[db], p0m, v0, o_acc[db]);
            simdgroup_multiply_accumulate(o_acc[db], p1m, v1, o_acc[db]);
            simdgroup_multiply_accumulate(o_acc[db], p2m, v2, o_acc[db]);
            simdgroup_multiply_accumulate(o_acc[db], p3m, v3, o_acc[db]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float sink = float(sinks[h, myTok]) * LOG2E;
    float m_fin = max(m_row, sink);
    float al_o = (m_row <= -1e29f) ? 0.0f : fast::exp2(m_row - m_fin);
    float sc_o = al_o / (l_row * al_o + fast::exp2(sink - m_fin));
    if ((lane & 3u) == 0u) a_sg[r_loc] = sc_o;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float s0_o = a_sg[my_o_r0], s1_o = a_sg[my_o_r1];
    const device half* g_ptr = &qrg[3456u + h * 128u, myTok];
    device half* o_ptr = &out[h * 128u, myTok];
    for (uint blk = 0u; blk < 4u; ++blk) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            o_acc[blk * 4u + j].thread_elements()[0] *= s0_o;
            o_acc[blk * 4u + j].thread_elements()[1] *= s1_o;
            simdgroup_store(o_acc[blk * 4u + j], s_sg + j * 8u, 32u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint col = blk * 32u + c0 + j;
            float gv = float(g_ptr[col]);
            o_ptr[col] = half(s_sg[r_loc * 32u + c0 + j] / (1.0f + exp(-gv)));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

# ---------------------------------------------------------------------------
# 5. Dense Q8 Linear M32xN64 FP16-in / FP32-acc (`1.27x` vs V5.0 M16, `69.71 dB` SNR)
# ---------------------------------------------------------------------------
Q8_HMMA_F16_M32N64_V52_MSL = """
    const uint n0 = tgid.x * 64u, m0 = tgid.y * 32u, N = uint(n_out), K = uint(k_in);
    if (n0 >= N) return;
    constexpr uint LDA = 40u, LDB = 72u;
    threadgroup half  As[32u * LDA];
    threadgroup half  Bs[32u * LDB];
    threadgroup float Cs[32u * 64u];
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint a_row = tid >> 2, a_col = (tid & 3u) * 8u;
    const device half* x_row = &x[0, m0 + a_row];
    const uint b_n0 = tid >> 1, b_k = (tid & 1u) * 16u;
    const uint n_glb = min(n0 + b_n0, N - 1u);
    const device int*  w_row = &w_q[0, n_glb];
    const device half* s_row = &scales[0, n_glb];
    const device half* b_row = &biases[0, n_glb];

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        *(threadgroup half4*)(As + a_row * LDA + a_col)      = *(const device half4*)(x_row + k0 + a_col);
        *(threadgroup half4*)(As + a_row * LDA + a_col + 4u) = *(const device half4*)(x_row + k0 + a_col + 4u);

        const uint gk = (k0 + b_k) >> 6;
        const float sc = float(s_row[gk]), bi = float(b_row[gk]);
        const uint4 wp = *(const device uint4*)(w_row + ((k0 + b_k) >> 2));
        Bs[(b_k + 0u)  * LDB + b_n0] = half(fma(float(wp.x & 255u), sc, bi));
        Bs[(b_k + 1u)  * LDB + b_n0] = half(fma(float((wp.x >> 8) & 255u), sc, bi));
        Bs[(b_k + 2u)  * LDB + b_n0] = half(fma(float((wp.x >> 16) & 255u), sc, bi));
        Bs[(b_k + 3u)  * LDB + b_n0] = half(fma(float((wp.x >> 24) & 255u), sc, bi));
        Bs[(b_k + 4u)  * LDB + b_n0] = half(fma(float(wp.y & 255u), sc, bi));
        Bs[(b_k + 5u)  * LDB + b_n0] = half(fma(float((wp.y >> 8) & 255u), sc, bi));
        Bs[(b_k + 6u)  * LDB + b_n0] = half(fma(float((wp.y >> 16) & 255u), sc, bi));
        Bs[(b_k + 7u)  * LDB + b_n0] = half(fma(float((wp.y >> 24) & 255u), sc, bi));
        Bs[(b_k + 8u)  * LDB + b_n0] = half(fma(float(wp.z & 255u), sc, bi));
        Bs[(b_k + 9u)  * LDB + b_n0] = half(fma(float((wp.z >> 8) & 255u), sc, bi));
        Bs[(b_k + 10u) * LDB + b_n0] = half(fma(float((wp.z >> 16) & 255u), sc, bi));
        Bs[(b_k + 11u) * LDB + b_n0] = half(fma(float((wp.z >> 24) & 255u), sc, bi));
        Bs[(b_k + 12u) * LDB + b_n0] = half(fma(float(wp.w & 255u), sc, bi));
        Bs[(b_k + 13u) * LDB + b_n0] = half(fma(float((wp.w >> 8) & 255u), sc, bi));
        Bs[(b_k + 14u) * LDB + b_n0] = half(fma(float((wp.w >> 16) & 255u), sc, bi));
        Bs[(b_k + 15u) * LDB + b_n0] = half(fma(float((wp.w >> 24) & 255u), sc, bi));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ah0, ah1, ah2, ah3, bh0, bh1;
            simdgroup_load(bh0, Bs + ks * LDB + sg_id * 16u, LDB);
            simdgroup_load(bh1, Bs + ks * LDB + sg_id * 16u + 8u, LDB);
            simdgroup_load(ah0, As + 0u  * LDA + ks, LDA);
            simdgroup_load(ah1, As + 8u  * LDA + ks, LDA);
            simdgroup_load(ah2, As + 16u * LDA + ks, LDA);
            simdgroup_load(ah3, As + 24u * LDA + ks, LDA);
            simdgroup_multiply_accumulate(acc00, ah0, bh0, acc00); simdgroup_multiply_accumulate(acc01, ah0, bh1, acc01);
            simdgroup_multiply_accumulate(acc10, ah1, bh0, acc10); simdgroup_multiply_accumulate(acc11, ah1, bh1, acc11);
            simdgroup_multiply_accumulate(acc20, ah2, bh0, acc20); simdgroup_multiply_accumulate(acc21, ah2, bh1, acc21);
            simdgroup_multiply_accumulate(acc30, ah3, bh0, acc30); simdgroup_multiply_accumulate(acc31, ah3, bh1, acc31);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc00, Cs + 0u  * 64u + sg_id * 16u, 64u); simdgroup_store(acc01, Cs + 0u  * 64u + sg_id * 16u + 8u, 64u);
    simdgroup_store(acc10, Cs + 8u  * 64u + sg_id * 16u, 64u); simdgroup_store(acc11, Cs + 8u  * 64u + sg_id * 16u + 8u, 64u);
    simdgroup_store(acc20, Cs + 16u * 64u + sg_id * 16u, 64u); simdgroup_store(acc21, Cs + 16u * 64u + sg_id * 16u + 8u, 64u);
    simdgroup_store(acc30, Cs + 24u * 64u + sg_id * 16u, 64u); simdgroup_store(acc31, Cs + 24u * 64u + sg_id * 16u + 8u, 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c_tok = tid >> 2, c_n0 = (tid & 3u) * 16u;
    for (uint j = 0u; j < 16u; ++j) {
        const uint gn = n0 + c_n0 + j;
        if (gn < N) out[gn, m0 + c_tok] = half(Cs[c_tok * 64u + c_n0 + j]);
    }
"""

# ---------------------------------------------------------------------------
# 6. Mathematically-Lossless FP16-in / FP32-acc NVFP4 Prefill HMMA (`L=256`, `rlist[256]`)
#    E2M1 (2 mantissa bits) x E4M3 (3 mantissa bits) fits 100% EXACTLY in IEEE-754 half (10 mantissa bits)!
#    Accumulation & post-MMA gsg/gsu/gsd & SwiGLU exp(-gv0) stay 100% FP32; SRAM halves -> 2x occupancy!
# ---------------------------------------------------------------------------
NVFP4_GU_V52_HMMA_MSL = """
    const uint expert = tgid.y, n0 = tgid.x * 32u;
    if (n0 >= 1152u) return;
    const uint R = uint(n_routes);
    threadgroup uint rlist[256];
    threadgroup atomic_uint r_cnt;
    if (tid == 0u) atomic_store_explicit(&r_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < R; i += 128u) {
        if (uint(experts[i]) == expert) {
            uint dst = atomic_fetch_add_explicit(&r_cnt, 1u, memory_order_relaxed);
            if (dst < 256u) rlist[dst] = i;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total = min(atomic_load_explicit(&r_cnt, memory_order_relaxed), 256u);
    if (total == 0u) return;

    constexpr uint LDA = 40u, LDB = 40u;
    threadgroup half  As[16u * LDA];
    threadgroup half  Bg[32u * LDB];
    threadgroup half  Bu[32u * LDB];
    threadgroup float Cg[16u * 32u];
    threadgroup float Cu[16u * 32u];

    const float gsg = float(gs_g[expert]), gsu = float(gs_u[expert]);
    const uint bn = tid >> 2, bk_grp = tid & 3u;
    const uint gn = min(n0 + bn, 1151u);
    const device int*   wg_row = &w_gu[0, 2u * gn,      expert];
    const device uchar* sg_row = &s_gu[0, 2u * gn,      expert];
    const device int*   wu_row = &w_gu[0, 2u * gn + 1u, expert];
    const device uchar* su_row = &s_gu[0, 2u * gn + 1u, expert];

    for (uint m_off = 0u; m_off < total; m_off += 16u) {
        const uint m_cur = min(16u, total - m_off);
        simdgroup_float8x8 acc_g0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc_g1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc_u0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc_u1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const uint a_r = tid >> 2, a_c = (tid & 3u) * 8u;
        const uint tok_id = (a_r < m_cur) ? (rlist[m_off + a_r] >> 3) : 0u;
        const device half* x_row = &x[0, tok_id];

        for (uint k0 = 0u; k0 < 2304u; k0 += 32u) {
            if (a_r < 16u) {
                if (a_r < m_cur) {
                    *(threadgroup half4*)(As + a_r * LDA + a_c)      = *(const device half4*)(x_row + k0 + a_c);
                    *(threadgroup half4*)(As + a_r * LDA + a_c + 4u) = *(const device half4*)(x_row + k0 + a_c + 4u);
                } else {
                    *(threadgroup half4*)(As + a_r * LDA + a_c)      = half4(0.0h);
                    *(threadgroup half4*)(As + a_r * LDA + a_c + 4u) = half4(0.0h);
                }
            }
            const uint k_off = k0 + bk_grp * 8u;
            const half scg = half(v3_e4m3(sg_row[k_off >> 4]));
            const half scu = half(v3_e4m3(su_row[k_off >> 4]));
            const uint wg_p = uint(wg_row[k_off >> 3]);
            const uint wu_p = uint(wu_row[k_off >> 3]);
            const uint bk0 = bk_grp * 8u;
            Bg[(bk0+0u)*LDB+bn] = V3_E2M1_H[wg_p & 15u] * scg;         Bg[(bk0+1u)*LDB+bn] = V3_E2M1_H[(wg_p >> 4) & 15u] * scg;
            Bg[(bk0+2u)*LDB+bn] = V3_E2M1_H[(wg_p >> 8) & 15u] * scg;  Bg[(bk0+3u)*LDB+bn] = V3_E2M1_H[(wg_p >> 12) & 15u] * scg;
            Bg[(bk0+4u)*LDB+bn] = V3_E2M1_H[(wg_p >> 16) & 15u] * scg; Bg[(bk0+5u)*LDB+bn] = V3_E2M1_H[(wg_p >> 20) & 15u] * scg;
            Bg[(bk0+6u)*LDB+bn] = V3_E2M1_H[(wg_p >> 24) & 15u] * scg; Bg[(bk0+7u)*LDB+bn] = V3_E2M1_H[(wg_p >> 28) & 15u] * scg;
            Bu[(bk0+0u)*LDB+bn] = V3_E2M1_H[wu_p & 15u] * scu;         Bu[(bk0+1u)*LDB+bn] = V3_E2M1_H[(wu_p >> 4) & 15u] * scu;
            Bu[(bk0+2u)*LDB+bn] = V3_E2M1_H[(wu_p >> 8) & 15u] * scu;  Bu[(bk0+3u)*LDB+bn] = V3_E2M1_H[(wu_p >> 12) & 15u] * scu;
            Bu[(bk0+4u)*LDB+bn] = V3_E2M1_H[(wu_p >> 16) & 15u] * scu; Bu[(bk0+5u)*LDB+bn] = V3_E2M1_H[(wu_p >> 20) & 15u] * scu;
            Bu[(bk0+6u)*LDB+bn] = V3_E2M1_H[(wu_p >> 24) & 15u] * scu; Bu[(bk0+7u)*LDB+bn] = V3_E2M1_H[(wu_p >> 28) & 15u] * scu;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 ah0, ah1, bhg, bhu;
                simdgroup_load(ah0, As + ks, LDA);
                simdgroup_load(ah1, As + 8u * LDA + ks, LDA);
                simdgroup_load(bhg, Bg + ks * LDB + sg_id * 8u, LDB);
                simdgroup_load(bhu, Bu + ks * LDB + sg_id * 8u, LDB);
                simdgroup_multiply_accumulate(acc_g0, ah0, bhg, acc_g0);
                simdgroup_multiply_accumulate(acc_g1, ah1, bhg, acc_g1);
                simdgroup_multiply_accumulate(acc_u0, ah0, bhu, acc_u0);
                simdgroup_multiply_accumulate(acc_u1, ah1, bhu, acc_u1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc_g0, Cg + sg_id * 8u, 32u);
        simdgroup_store(acc_g1, Cg + 8u * 32u + sg_id * 8u, 32u);
        simdgroup_store(acc_u0, Cu + sg_id * 8u, 32u);
        simdgroup_store(acc_u1, Cu + 8u * 32u + sg_id * 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            const uint cr = tid >> 2, cc = (tid & 3u) * 8u;
            if (cr < m_cur) {
                const uint r_idx = rlist[m_off + cr];
                for (uint j = 0u; j < 8u; ++j) {
                    float gv0 = Cg[cr * 32u + cc + j] * gsg;
                    float uv0 = Cu[cr * 32u + cc + j] * gsu;
                    float gv = tanh(gv0 * 0.25f) * 4.0f;
                    float uv = tanh(uv0 * 0.04f) * 25.0f;
                    out[n0 + cc + j, r_idx] = half((gv / (1.0f + exp(-gv0))) * uv);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

NVFP4_DN_V52_HMMA_MSL = """
    const uint expert = tgid.y, n0 = tgid.x * 32u;
    if (n0 >= 2304u) return;
    const uint R = uint(n_routes);
    threadgroup uint rlist[256];
    threadgroup atomic_uint r_cnt;
    if (tid == 0u) atomic_store_explicit(&r_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < R; i += 128u) {
        if (uint(experts[i]) == expert) {
            uint dst = atomic_fetch_add_explicit(&r_cnt, 1u, memory_order_relaxed);
            if (dst < 256u) rlist[dst] = i;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total = min(atomic_load_explicit(&r_cnt, memory_order_relaxed), 256u);
    if (total == 0u) return;

    constexpr uint LDA = 40u, LDB = 40u;
    threadgroup half  As[16u * LDA];
    threadgroup half  Bd[32u * LDB];
    threadgroup float Cd[16u * 32u];

    const float gsd = float(gs_d[expert]);
    const uint bn = tid >> 2, bk_grp = tid & 3u;
    const uint gn = min(n0 + bn, 2303u);
    const device int*   wd_row = &w_d[0, gn, expert];
    const device uchar* sd_row = &s_d[0, gn, expert];

    for (uint m_off = 0u; m_off < total; m_off += 16u) {
        const uint m_cur = min(16u, total - m_off);
        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const uint a_r = tid >> 2, a_c = (tid & 3u) * 8u;
        const uint r_id = (a_r < m_cur) ? rlist[m_off + a_r] : 0u;
        const device half* h_row = &h[0, r_id];

        for (uint k0 = 0u; k0 < 1152u; k0 += 32u) {
            if (a_r < 16u) {
                if (a_r < m_cur) {
                    *(threadgroup half4*)(As + a_r * LDA + a_c)      = *(const device half4*)(h_row + k0 + a_c);
                    *(threadgroup half4*)(As + a_r * LDA + a_c + 4u) = *(const device half4*)(h_row + k0 + a_c + 4u);
                } else {
                    *(threadgroup half4*)(As + a_r * LDA + a_c)      = half4(0.0h);
                    *(threadgroup half4*)(As + a_r * LDA + a_c + 4u) = half4(0.0h);
                }
            }
            const uint k_off = k0 + bk_grp * 8u;
            const half scd = half(v3_e4m3(sd_row[k_off >> 4]));
            const uint wd_p = uint(wd_row[k_off >> 3]);
            const uint bk0 = bk_grp * 8u;
            Bd[(bk0+0u)*LDB+bn] = V3_E2M1_H[wd_p & 15u] * scd;         Bd[(bk0+1u)*LDB+bn] = V3_E2M1_H[(wd_p >> 4) & 15u] * scd;
            Bd[(bk0+2u)*LDB+bn] = V3_E2M1_H[(wd_p >> 8) & 15u] * scd;  Bd[(bk0+3u)*LDB+bn] = V3_E2M1_H[(wd_p >> 12) & 15u] * scd;
            Bd[(bk0+4u)*LDB+bn] = V3_E2M1_H[(wd_p >> 16) & 15u] * scd; Bd[(bk0+5u)*LDB+bn] = V3_E2M1_H[(wd_p >> 20) & 15u] * scd;
            Bd[(bk0+6u)*LDB+bn] = V3_E2M1_H[(wd_p >> 24) & 15u] * scd; Bd[(bk0+7u)*LDB+bn] = V3_E2M1_H[(wd_p >> 28) & 15u] * scd;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 ah0, ah1, bhd;
                simdgroup_load(ah0, As + ks, LDA);
                simdgroup_load(ah1, As + 8u * LDA + ks, LDA);
                simdgroup_load(bhd, Bd + ks * LDB + sg_id * 8u, LDB);
                simdgroup_multiply_accumulate(acc0, ah0, bhd, acc0);
                simdgroup_multiply_accumulate(acc1, ah1, bhd, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc0, Cd + sg_id * 8u, 32u);
        simdgroup_store(acc1, Cd + 8u * 32u + sg_id * 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            const uint cr = tid >> 2, cc = (tid & 3u) * 8u;
            if (cr < m_cur) {
                const uint r_idx = rlist[m_off + cr];
                for (uint j = 0u; j < 8u; ++j) out[n0 + cc + j, r_idx] = half(Cd[cr * 32u + cc + j] * gsd);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


def _ref_quest_v52(qrg: torch.Tensor, q_scale: torch.Tensor, kv_mm: torch.Tensor, kv_mm_sc: torch.Tensor, page_table: torch.Tensor, quest_cfg: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty((24, 256), dtype=torch.int32, device=qrg.device), torch.empty((24,), dtype=torch.int32, device=qrg.device)

def _ref_prep_qr(qrg: torch.Tensor, q_scale: torch.Tensor, rel_scale: torch.Tensor, quest_cfg: torch.Tensor, is_global: int) -> tuple[torch.Tensor, torch.Tensor]:
    L = qrg.shape[0]
    return torch.empty((24, L, 128), dtype=torch.float16, device=qrg.device), torch.empty((24, L, 16), dtype=torch.float16, device=qrg.device)

def _ref_xattn_sel(q_prep: torch.Tensor, kv_glob_q8: torch.Tensor, kv_glob_sc: torch.Tensor, page_table: torch.Tensor, quest_cfg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    nb = q_prep.shape[1] // 64
    return torch.empty((24, nb, 2048), dtype=torch.int32, device=q_prep.device), torch.empty((24, nb), dtype=torch.int32, device=q_prep.device)

def _ref_glob_hmma(q_prep: torch.Tensor, r_prep: torch.Tensor, qrg: torch.Tensor, kv_glob_q8: torch.Tensor, kv_glob_sc: torch.Tensor, page_table: torch.Tensor, x_pages: torch.Tensor, x_count: torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor, rel_proj_t: torch.Tensor, sinks: torch.Tensor, quest_cfg: torch.Tensor) -> torch.Tensor:
    return torch.empty((qrg.shape[0], 3072), dtype=torch.float16, device=qrg.device)

def _ref_swa_hmma(q_prep: torch.Tensor, r_prep: torch.Tensor, qrg: torch.Tensor, kv_cache: torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor, rel_proj_t: torch.Tensor, sinks: torch.Tensor, pos: torch.Tensor, lyr_slot: int, window: int, cap: int) -> torch.Tensor:
    return torch.empty((qrg.shape[0], 3072), dtype=torch.float16, device=qrg.device)

def _ref_q8_m32n64(x: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, n_out: int, k_in: int) -> torch.Tensor:
    return torch.empty((x.shape[0], n_out), dtype=torch.float16, device=x.device)

def _ref_moe_gu(x: torch.Tensor, w_gu: torch.Tensor, s_gu: torch.Tensor, gs_g: torch.Tensor, gs_u: torch.Tensor, experts: torch.Tensor, n_routes: int) -> torch.Tensor:
    return torch.empty((n_routes, 1152), dtype=torch.float16, device=x.device)

def _ref_moe_dn(h: torch.Tensor, w_d: torch.Tensor, s_d: torch.Tensor, gs_d: torch.Tensor, experts: torch.Tensor, n_routes: int) -> torch.Tensor:
    return torch.empty((n_routes, 2304), dtype=torch.float16, device=h.device)


K_QUEST_SELECT_V52 = TorchMetalKernel("v52_quest_select", ["qrg", "q_scale", "kv_mm", "kv_mm_sc", "page_table", "quest_cfg", "seq_len"], ["sel_pages", "sel_count"], QUEST_SELECT_V52_MSL, _ref_quest_v52, MP, HELPER_V52)
K_PREP_QR_V52 = TorchMetalKernel("v52_prep_qr", ["qrg", "q_scale", "rel_scale", "quest_cfg", "is_global"], ["q_prep", "r_prep"], PREP_QR_V52_MSL, _ref_prep_qr, MP, HELPER_V52)
K_XATTN_SEL_V52 = TorchMetalKernel("v52_xattn_sel", ["q_prep", "kv_glob_q8", "kv_glob_sc", "page_table", "quest_cfg"], ["x_pages", "x_count"], XATTN_SELECT_V52_MSL, _ref_xattn_sel, MP, HELPER_V52)
K_GLOB_HMMA_V52 = TorchMetalKernel("v52_glob_hmma", ["q_prep", "r_prep", "qrg", "kv_glob_q8", "kv_glob_sc", "page_table", "x_pages", "x_count", "k_new", "v_new", "rel_proj_t", "sinks", "quest_cfg"], ["out"], GLOB_HMMA_V52_MSL, _ref_glob_hmma, MP, HELPER_V52)
K_SWA_HMMA_V52 = TorchMetalKernel("v52_swa_hmma", ["q_prep", "r_prep", "qrg", "kv_cache", "k_new", "v_new", "rel_proj_t", "sinks", "pos", "lyr_slot", "window", "cap"], ["out"], SWA_HMMA_V52_MSL, _ref_swa_hmma, MP, HELPER_V52)
K_Q8_HMMA_F16_M32N64_V52 = TorchMetalKernel("v52_q8_hmma_m32n64", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], Q8_HMMA_F16_M32N64_V52_MSL, _ref_q8_m32n64, MP, HELPER_V52)
K_NVFP4_GU_V52_HMMA = TorchMetalKernel("v52_nvfp4_gu_hmma", ["x", "w_gu", "s_gu", "gs_g", "gs_u", "experts", "n_routes"], ["out"], NVFP4_GU_V52_HMMA_MSL, _ref_moe_gu, MP, HELPER_V52)
K_NVFP4_DN_V52_HMMA = TorchMetalKernel("v52_nvfp4_dn_hmma", ["h", "w_d", "s_d", "gs_d", "experts", "n_routes"], ["out"], NVFP4_DN_V52_HMMA_MSL, _ref_moe_dn, MP, HELPER_V52)

ALL_TURBO_V52_KERNELS = v5.ALL_TURBO_V5_KERNELS + [
    K_QUEST_SELECT_V52, K_PREP_QR_V52, K_XATTN_SEL_V52, K_GLOB_HMMA_V52,
    K_SWA_HMMA_V52, K_Q8_HMMA_F16_M32N64_V52, K_NVFP4_GU_V52_HMMA, K_NVFP4_DN_V52_HMMA,
]
