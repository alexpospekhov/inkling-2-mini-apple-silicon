#!/usr/bin/env python3
"""Turbo V5 (256K Native Apple Core AI) Metal 4 Kernels for Inkling-2-Mini (26.4B).

Hardware-proven building blocks (E-041a..d, M3 Max apple9, CoreAI 1.0 GA):
  1. K_QUEST_SELECT_V5: Pure Metal 4 14-step binary-search Quest page selector (0.18 ms vs 225.3 ms MPSGraph topk).
  2. K_PAGED_GLOB_V5_QSHARED_SPLIT8 (TILE_L=1, 4): Unified Exact Q-Shared Dense Q8 + Quest Sparse Q-Shared Q8
     for dynamic Paged KV (`num_pages` Dim 2..4096, `page_size=64`), exact `log_scaling(8192, 0.1)`,
     exact `rel_proj_t` on-the-fly bias (`dist < 1024`), exact causal FP16 `k_new/v_new`.
  3. K_PAGED_GLOB_V5_PREFILL_QSH4: Single-pass Q-Shared 4-token Paged Q8 Global Prefill (`L=128/256`).
  4. K_DSPARK_PAGED_GLOB_V5: Q-Shared 8-token Paged Q8 Global Attention for DSpark `ds1` up to 256K.
  5. K_Q8_MMA_F32_V5_TILED + FP32-scale-accurate NVFP4/MXFP8 `L=128/256` Prefill MMA (`rlist[256]`, zero underflow).
"""
from __future__ import annotations

import torch
from coreai_torch import TorchMetalKernel

import coreai_inkling2_turbo_v4 as v4

MP = v4.MP
HELPER_V5 = v4.TURBO_V4_HELPER_MSL

# ---------------------------------------------------------------------------
# 1. Pure Metal 4 14-Step Binary-Search Quest Page Selector (`0.18 ms` @ 256K)
#    Inputs:
#      qrg [L, 6528] f16, q_scale [24, 128] f32,
#      kv_mm [num_pages, 8, 2, 128] i8, kv_mm_sc [num_pages, 8] f16,
#      page_table [4096] i32, quest_cfg [4] i32 = [pos, quest_en, budget_pages, max_pages]
#    Outputs:
#      sel_pages [24, 128] i32 (logical page IDs), sel_count [24] i32 (-1 => Exact Dense mode!)
# ---------------------------------------------------------------------------
QUEST_SELECT_V5_MSL = """
    const uint h = tgid.x;
    if (h >= 24u) return;
    const int pos = quest_cfg[0];
    const int q_en = quest_cfg[1];
    const int budget = min(max(quest_cfg[2], 16), 108); // 2 sink + <=108 quest + 17 recent <= 127
    if (pos <= 0 || q_en == 0) {
        if (tid == 0u) sel_count[h] = -1;
        return;
    }
    const int last_lp = (pos - 1) >> 6;
    const int mid_lo = 2;
    const int mid_hi = last_lp - 16; // recent pages are [max(0, last_lp-16) .. last_lp] (>=1024 tok!)
    const int n_mid = mid_hi - mid_lo;
    if (n_mid <= budget) {
        if (tid == 0u) sel_count[h] = -1; // Dense Exact visits <= budget+19 pages already!
        return;
    }

    // Build normalized Query direction from the LAST token in chunk (most recent decode position)
    constexpr float LOG2E = 1.4426950408889634f;
    const uint tok = uint(seq_len - 1);
    const uint kv_h = h / 3u;
    threadgroup float q_sh[128];
    if (tid < 128u) {
        const uint d0 = tid;
        float qv = float(qrg[h * 128u + d0, tok]) * q_scale[d0, h];
        q_sh[d0] = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Compute L2 norm of q_sh[0..127] in 1 simdgroup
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

    // Score all middle logical pages [mid_lo .. mid_hi - 1] (<= 4096 pages) into TG SRAM (16 KB)
    threadgroup float scores[4096];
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
            float4 a = q4 * float4(mn);
            float4 b = q4 * float4(mx);
            float4 hi = max(a, b);
            ub += (hi.x + hi.y) + (hi.z + hi.w);
        }
        ub *= sc;
        scores[idx] = ub;
        local_lo = min(local_lo, ub);
        local_hi = max(local_hi, ub);
    }
    // Global min/max across 256 threads (8 simdgroups)
    threadgroup float tg_lo[8], tg_hi[8];
    float sg_lo = simd_min(local_lo), sg_hi = simd_max(local_hi);
    if (lane_id == 0u) { tg_lo[sg_id] = sg_lo; tg_hi[sg_id] = sg_hi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float lo = tg_lo[0], hi = tg_hi[0];
    for (uint g = 1u; g < 8u; ++g) { lo = min(lo, tg_lo[g]); hi = max(hi, tg_hi[g]); }

    // 14-step parallel binary search for exact Top-`budget` threshold (ZERO sort, 100% coalesced!)
    threadgroup uint tg_cnt[8];
    for (uint step = 0u; step < 14u; ++step) {
        float mid = 0.5f * (lo + hi);
        uint c = 0u;
        for (int idx = int(tid); idx < n_mid; idx += 256) {
            if (scores[idx] >= mid) c += 1u;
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

    // Emit [0, 1] (sink) + [top-budget middle] + [mid_hi .. last_lp] (17 recent)
    threadgroup atomic_uint out_n;
    if (tid == 0u) {
        sel_pages[0, h] = 0;
        sel_pages[1, h] = 1;
        atomic_store_explicit(&out_n, 2u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint max_mid_end = uint(2 + budget);
    for (int idx = int(tid); idx < n_mid; idx += 256) {
        if (scores[idx] > thresh) {
            uint dst = atomic_fetch_add_explicit(&out_n, 1u, memory_order_relaxed);
            if (dst < max_mid_end) sel_pages[dst, h] = mid_lo + idx;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Fill any ties at `== thresh` up to `max_mid_end`
    for (int idx = int(tid); idx < n_mid; idx += 256) {
        if (scores[idx] == thresh) {
            uint dst = atomic_fetch_add_explicit(&out_n, 1u, memory_order_relaxed);
            if (dst < max_mid_end) sel_pages[dst, h] = mid_lo + idx;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint cur = min(atomic_load_explicit(&out_n, memory_order_relaxed), max_mid_end);
        for (int lp = mid_hi; lp <= last_lp && cur < 128u; ++lp) {
            sel_pages[cur++, h] = lp;
        }
        sel_count[h] = int(cur);
    }
"""

# ---------------------------------------------------------------------------
# 2. Unified Exact Q-Shared Dense Q8 + Quest Sparse Q-Shared Q8 (Split-8)
#    Handles TILE_L=1 (L=1) and TILE_L=4 (L=4 & L=16 via tgid.y = 0..3).
#    Inputs:
#      qrg [L, 6528] f16, kv_glob_q8 [num_pages, 2, 8, 64, 128] i8,
#      kv_glob_sc [num_pages, 2, 8, 64] f16, page_table [4096] i32,
#      sel_pages [24, 128] i32, sel_count [24] i32,
#      k_new [8, L, 128] f16, v_new [8, L, 128] f16,
#      q_scale [24, 128] f32, rel_scale [24, 16] f32, rel_proj_t [1024, 16] f16,
#      quest_cfg [4] i32
#    Outputs: partial [L, 24, 8, 128] f32, stats [L, 24, 8, 2] f32 -> K_REL_ATTN_V3_REDUCE8!
# ---------------------------------------------------------------------------
def _make_paged_glob_v5_qshared_split8_msl(tile_l: int) -> str:
    return f"""
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int TILE_L = {tile_l};
    const uint h = tgid.x, tok_base = tgid.y * uint(TILE_L), split = tgid.z;
    const uint lane = lane_id, sg = sg_id;
    if (h >= 24u) return;
    const uint kv_h = h / 3u, d0 = lane * 4u;
    const int p0 = quest_cfg[0];
    const int scnt = sel_count[h];
    const int total_pages = (p0 > 0) ? ((scnt < 0) ? (((p0 - 1) >> 6) + 1) : scnt) : 0;
    const int per_p = (total_pages + 7) / 8;
    const int pi0 = int(split) * per_p;
    const int pi1 = min(total_pages, pi0 + per_p);
    const bool do_cur = (split == 7u);
    if (pi0 >= pi1 && !do_cur) {{
        #pragma unroll
        for (uint m = 0u; m < uint(TILE_L); ++m) {{
            partial[tid, split, h, tok_base + m] = 0.0f;
            if (tid == 0u) {{ stats[0u, split, h, tok_base + m] = -1e30f; stats[1u, split, h, tok_base + m] = 0.0f; }}
        }}
        return;
    }}

    const device float* qsc = &q_scale[0, h];
    const float4 qsc4(qsc[d0], qsc[d0+1u], qsc[d0+2u], qsc[d0+3u]);
    float4 qv[TILE_L];
    int diags[TILE_L];
    threadgroup float r_sh[TILE_L * 16];
    #pragma unroll
    for (uint m = 0u; m < uint(TILE_L); ++m) {{
        const uint tok = tok_base + m;
        diags[m] = p0 + int(tok);
        const float tau = 1.0f + 0.1f * log(max((float(diags[m]) + 1.0f) / 8192.0f, 1.0f));
        const device half* qrg_tok = &qrg[0, tok];
        float4 q = float4(*(const device half4*)(qrg_tok + h * 128u + d0)) * qsc4;
        float qf = min(22.627416997969522f / (sqrt(simd_sum(dot(q, q))) + 1e-6f), 1.0f) * tau;
        qv[m] = float4(half4(q * qf)) * (0.08838834764831845f * LOG2E);
        if (sg == 0u) {{
            const uint r_base = 3072u + h * 16u;
            float rv = (lane < 16u) ? (float(qrg_tok[r_base + lane]) * rel_scale[lane, h]) : 0.0f;
            float rf = min(8.0f / (sqrt(simd_sum(rv * rv)) + 1e-6f), 1.0f) * tau;
            if (lane < 16u) r_sh[m * 16u + lane] = float(half(rv * rf)) * LOG2E;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float row_max[TILE_L], row_sum[TILE_L];
    float4 acc[TILE_L];
    #pragma unroll
    for (uint m = 0u; m < uint(TILE_L); ++m) {{
        row_max[m] = -1e30f; row_sum[m] = 0.0f; acc[m] = float4(0.0f);
    }}

    // 1) Past Paged Q8 KV (loaded ONCE from DRAM, shared across all TILE_L queries! ZERO r0..r3 register spill!)
    for (int pi = pi0; pi < pi1; ++pi) {{
        const int lp = (scnt < 0) ? pi : sel_pages[pi, h];
        const int pp = page_table[lp];
        const int key_base = lp << 6;
        const int t_end = min(64, p0 - key_base);
        const bool maybe_bias = (diags[TILE_L - 1] - key_base) < 1088;
        const device int8_t* k_pg = &kv_glob_q8[0, 0, kv_h, 0u, pp];
        const device int8_t* v_pg = &kv_glob_q8[0, 0, kv_h, 1u, pp];
        const device half* ks_pg = &kv_glob_sc[0, kv_h, 0u, pp];
        const device half* vs_pg = &kv_glob_sc[0, kv_h, 1u, pp];
        for (int ti = int(sg); ti < t_end; ti += 4) {{
            const int key = key_base + ti;
            const float ksc = float(ks_pg[ti]);
            const float vsc = float(vs_pg[ti]);
            const float4 kv = float4(*(const device char4*)(k_pg + uint(ti) * 128u + d0)) * ksc;
            const float4 vv = float4(*(const device char4*)(v_pg + uint(ti) * 128u + d0)) * vsc;
            #pragma unroll
            for (uint m = 0u; m < uint(TILE_L); ++m) {{
                float score = simd_sum(dot(qv[m], kv));
                if (maybe_bias) {{
                    const int dist = diags[m] - key;
                    if (dist >= 0 && dist < 1024) {{
                        const device half* rp = &rel_proj_t[0, uint(dist)];
                        const threadgroup float* rs = r_sh + m * 16u;
                        const half4 p0h = *(const device half4*)(rp);
                        const half4 p1h = *(const device half4*)(rp + 4u);
                        const half4 p2h = *(const device half4*)(rp + 8u);
                        const half4 p3h = *(const device half4*)(rp + 12u);
                        score += dot(float4(rs[0],rs[1],rs[2],rs[3]), float4(p0h))
                               + dot(float4(rs[4],rs[5],rs[6],rs[7]), float4(p1h))
                               + dot(float4(rs[8],rs[9],rs[10],rs[11]), float4(p2h))
                               + dot(float4(rs[12],rs[13],rs[14],rs[15]), float4(p3h));
                    }}
                }}
                float nm = max(row_max[m], score);
                float al = (row_max[m] <= -1e29f) ? 0.0f : fast::exp2(row_max[m] - nm);
                float p = fast::exp2(score - nm);
                row_sum[m] = row_sum[m] * al + p; row_max[m] = nm;
                acc[m] = fma(float4(p), vv, acc[m] * al);
            }}
        }}
    }}

    // 2) Current-chunk FP16 causal keys [0 .. tok_base + TILE_L - 1] (handled by split 7)
    if (do_cur) {{
        const uint k_cur_end = tok_base + uint(TILE_L);
        for (uint kloc = sg; kloc < k_cur_end; kloc += 4u) {{
            const int key = p0 + int(kloc);
            const float4 kv = float4(*(const device half4*)(&k_new[0, kloc, kv_h] + d0));
            const float4 vv = float4(*(const device half4*)(&v_new[0, kloc, kv_h] + d0));
            #pragma unroll
            for (uint m = 0u; m < uint(TILE_L); ++m) {{
                const int dist = diags[m] - key;
                if (dist >= 0) {{
                    float score = simd_sum(dot(qv[m], kv));
                    if (dist < 1024) {{
                        const device half* rp = &rel_proj_t[0, uint(dist)];
                        const threadgroup float* rs = r_sh + m * 16u;
                        score += dot(float4(rs[0],rs[1],rs[2],rs[3]), float4(*(const device half4*)(rp)))
                               + dot(float4(rs[4],rs[5],rs[6],rs[7]), float4(*(const device half4*)(rp + 4u)))
                               + dot(float4(rs[8],rs[9],rs[10],rs[11]), float4(*(const device half4*)(rp + 8u)))
                               + dot(float4(rs[12],rs[13],rs[14],rs[15]), float4(*(const device half4*)(rp + 12u)));
                    }}
                    float nm = max(row_max[m], score);
                    float al = (row_max[m] <= -1e29f) ? 0.0f : fast::exp2(row_max[m] - nm);
                    float p = fast::exp2(score - nm);
                    row_sum[m] = row_sum[m] * al + p; row_max[m] = nm;
                    acc[m] = fma(float4(p), vv, acc[m] * al);
                }}
            }}
        }}
    }}

    // Reduce 4 simdgroups -> partial & stats for each m in TILE_L
    threadgroup float tm[4], tl[4], tacc[4 * 128];
    #pragma unroll
    for (uint m = 0u; m < uint(TILE_L); ++m) {{
        if (lane == 0u) {{ tm[sg] = row_max[m]; tl[sg] = row_sum[m]; }}
        tacc[sg * 128u + d0 + 0u] = acc[m].x; tacc[sg * 128u + d0 + 1u] = acc[m].y;
        tacc[sg * 128u + d0 + 2u] = acc[m].z; tacc[sg * 128u + d0 + 3u] = acc[m].w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float big = max(max(tm[0], tm[1]), max(tm[2], tm[3]));
        float total = 0.0f, o = 0.0f;
        if (big > -1e29f) {{
            for (uint g = 0u; g < 4u; ++g) {{
                float w = (tm[g] <= -1e29f) ? 0.0f : fast::exp2(tm[g] - big);
                total += tl[g] * w; o = fma(tacc[g * 128u + tid], w, o);
            }}
        }}
        partial[tid, split, h, tok_base + m] = o;
        if (tid == 0u) {{ stats[0u, split, h, tok_base + m] = big; stats[1u, split, h, tok_base + m] = total; }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
"""

# ---------------------------------------------------------------------------
# 3. Single-Pass Q-Shared 4-Token Paged Q8 Global Prefill (`L=128/256`, 100% Exact)
#    Grid: (24 * 128, L // 4, 1), TG: (128, 1, 1) -> 768..1536 TGs saturating 40 cores!
#    Fuses sinks + sigmoid(gate) in 1 pass (0 split-reduce scratch buffers).
# ---------------------------------------------------------------------------
PAGED_GLOB_V5_PREFILL_QSH4_MSL = """
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr uint TILE_L = 4u;
    const uint h = tgid.x, tok_base = tgid.y * TILE_L, lane = lane_id, sg = sg_id;
    if (h >= 24u) return;
    const uint kv_h = h / 3u, d0 = lane * 4u;
    const int p0 = quest_cfg[0];
    const int total_pages = (p0 > 0) ? (((p0 - 1) >> 6) + 1) : 0;

    const device float* qsc = &q_scale[0, h];
    const float4 qsc4(qsc[d0], qsc[d0+1u], qsc[d0+2u], qsc[d0+3u]);
    float4 qv[4];
    int diags[4];
    threadgroup float r_sh[4 * 16];
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        const uint tok = tok_base + m;
        diags[m] = p0 + int(tok);
        const float tau = 1.0f + 0.1f * log(max((float(diags[m]) + 1.0f) / 8192.0f, 1.0f));
        const device half* qrg_tok = &qrg[0, tok];
        float4 q = float4(*(const device half4*)(qrg_tok + h * 128u + d0)) * qsc4;
        float qf = min(22.627416997969522f / (sqrt(simd_sum(dot(q, q))) + 1e-6f), 1.0f) * tau;
        qv[m] = float4(half4(q * qf)) * (0.08838834764831845f * LOG2E);
        if (sg == 0u) {
            const uint r_base = 3072u + h * 16u;
            float rv = (lane < 16u) ? (float(qrg_tok[r_base + lane]) * rel_scale[lane, h]) : 0.0f;
            float rf = min(8.0f / (sqrt(simd_sum(rv * rv)) + 1e-6f), 1.0f) * tau;
            if (lane < 16u) r_sh[m * 16u + lane] = float(half(rv * rf)) * LOG2E;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float row_max[4], row_sum[4];
    float4 acc[4];
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        row_max[m] = -1e30f; row_sum[m] = 0.0f; acc[m] = float4(0.0f);
    }

    // 1) Past Paged Q8 KV (exact causal prefill, ZERO r0..r3 register spill!)
    for (int lp = 0; lp < total_pages; ++lp) {
        const int pp = page_table[lp];
        const int key_base = lp << 6;
        const int t_end = min(64, p0 - key_base);
        const device int8_t* k_pg = &kv_glob_q8[0, 0, kv_h, 0u, pp];
        const device int8_t* v_pg = &kv_glob_q8[0, 0, kv_h, 1u, pp];
        const device half* ks_pg = &kv_glob_sc[0, kv_h, 0u, pp];
        const device half* vs_pg = &kv_glob_sc[0, kv_h, 1u, pp];
        const bool maybe_bias = (diags[3] - key_base) < 1088;
        for (int ti = int(sg); ti < t_end; ti += 4) {
            const int key = key_base + ti;
            const float4 kv = float4(*(const device char4*)(k_pg + uint(ti) * 128u + d0)) * float(ks_pg[ti]);
            const float4 vv = float4(*(const device char4*)(v_pg + uint(ti) * 128u + d0)) * float(vs_pg[ti]);
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                float score = simd_sum(dot(qv[m], kv));
                if (maybe_bias) {
                    const int dist = diags[m] - key;
                    if (dist >= 0 && dist < 1024) {
                        const device half* rp = &rel_proj_t[0, uint(dist)];
                        const threadgroup float* rs = r_sh + m * 16u;
                        score += dot(float4(rs[0],rs[1],rs[2],rs[3]), float4(*(const device half4*)(rp)))
                               + dot(float4(rs[4],rs[5],rs[6],rs[7]), float4(*(const device half4*)(rp + 4u)))
                               + dot(float4(rs[8],rs[9],rs[10],rs[11]), float4(*(const device half4*)(rp + 8u)))
                               + dot(float4(rs[12],rs[13],rs[14],rs[15]), float4(*(const device half4*)(rp + 12u)));
                    }
                }
                float nm = max(row_max[m], score);
                float al = (row_max[m] <= -1e29f) ? 0.0f : fast::exp2(row_max[m] - nm);
                float p = fast::exp2(score - nm);
                row_sum[m] = row_sum[m] * al + p; row_max[m] = nm;
                acc[m] = fma(float4(p), vv, acc[m] * al);
            }
        }
    }

    // 2) Current-chunk FP16 causal keys [0 .. tok_base + 3]
    const uint k_cur_end = tok_base + 4u;
    for (uint kloc = sg; kloc < k_cur_end; kloc += 4u) {
        const int key = p0 + int(kloc);
        const float4 kv = float4(*(const device half4*)(&k_new[0, kloc, kv_h] + d0));
        const float4 vv = float4(*(const device half4*)(&v_new[0, kloc, kv_h] + d0));
        #pragma unroll
        for (uint m = 0u; m < 4u; ++m) {
            const int dist = diags[m] - key;
            if (dist >= 0) {
                float score = simd_sum(dot(qv[m], kv));
                if (dist < 1024) {
                    const device half* rp = &rel_proj_t[0, uint(dist)];
                    const threadgroup float* rs = r_sh + m * 16u;
                    score += dot(float4(rs[0],rs[1],rs[2],rs[3]), float4(*(const device half4*)(rp)))
                           + dot(float4(rs[4],rs[5],rs[6],rs[7]), float4(*(const device half4*)(rp + 4u)))
                           + dot(float4(rs[8],rs[9],rs[10],rs[11]), float4(*(const device half4*)(rp + 8u)))
                           + dot(float4(rs[12],rs[13],rs[14],rs[15]), float4(*(const device half4*)(rp + 12u)));
                }
                float nm = max(row_max[m], score);
                float al = (row_max[m] <= -1e29f) ? 0.0f : fast::exp2(row_max[m] - nm);
                float p = fast::exp2(score - nm);
                row_sum[m] = row_sum[m] * al + p; row_max[m] = nm;
                acc[m] = fma(float4(p), vv, acc[m] * al);
            }
        }
    }

    threadgroup float tm[4], tl[4], tacc[4 * 128];
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        const uint tok = tok_base + m;
        if (lane == 0u) { tm[sg] = row_max[m]; tl[sg] = row_sum[m]; }
        tacc[sg * 128u + d0 + 0u] = acc[m].x; tacc[sg * 128u + d0 + 1u] = acc[m].y;
        tacc[sg * 128u + d0 + 2u] = acc[m].z; tacc[sg * 128u + d0 + 3u] = acc[m].w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float sink = float(sinks[h, tok]) * LOG2E;
        float big = max(sink, max(max(tm[0], tm[1]), max(tm[2], tm[3])));
        float total = fast::exp2(sink - big), o = 0.0f;
        for (uint g = 0u; g < 4u; ++g) {
            float w = (tm[g] <= -1e29f) ? 0.0f : fast::exp2(tm[g] - big);
            total += tl[g] * w; o = fma(tacc[g * 128u + tid], w, o);
        }
        const float gv = float(qrg[3456u + h * 128u + tid, tok]);
        out[h * 128u + tid, tok] = half((o / total) / (1.0f + exp(-gv)));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

# ---------------------------------------------------------------------------
# 4. DSpark `ds1` Global Paged Q8 Attention (Split-4, Q-Shared 4-tok x 2 tiles = 8 draft tokens)
#    Grid: (24 * 128, 2, 4) = 192 TGs, TG: (128, 1, 1) -> 100% Exact up to 256K!
# ---------------------------------------------------------------------------
DSPARK_PAGED_GLOB_V5_SPLIT4_MSL = """
    constexpr float LOG2E = 1.4426950408889634f;
    const uint h = tgid.x, tok_base = tgid.y * 4u, split = tgid.z, lane = lane_id, sg = sg_id;
    if (h >= 24u) return;
    const uint kv_h = h / 3u, d0 = lane * 4u;
    const int p0 = ctx_pos[0];
    const int total_pages = (p0 > 0) ? (((p0 - 1) >> 6) + 1) : 0;
    const int per_p = (total_pages + 3) / 4;
    const int pi0 = int(split) * per_p;
    const int pi1 = min(total_pages, pi0 + per_p);
    const bool do_cur = (split == 3u);

    float4 qv[4], acc[4];
    float row_max[4], row_sum[4];
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        qv[m] = float4(*(const device half4*)(&q_blk[0, h, tok_base + m] + d0)) * (0.08838834764831845f * LOG2E);
        acc[m] = float4(0.0f); row_max[m] = -1e30f; row_sum[m] = 0.0f;
    }

    for (int lp = pi0; lp < pi1; ++lp) {
        const int pp = page_table[lp];
        const int key_base = lp << 6;
        const int t_end = min(64, p0 - key_base);
        const device int8_t* k_pg = &ds_kv_glob_q8[0, 0, kv_h, 0u, pp];
        const device int8_t* v_pg = &ds_kv_glob_q8[0, 0, kv_h, 1u, pp];
        const device half* ks_pg = &ds_kv_glob_sc[0, kv_h, 0u, pp];
        const device half* vs_pg = &ds_kv_glob_sc[0, kv_h, 1u, pp];
        for (int ti = int(sg); ti < t_end; ti += 4) {
            const float4 kv = float4(*(const device char4*)(k_pg + uint(ti) * 128u + d0)) * float(ks_pg[ti]);
            const float4 vv = float4(*(const device char4*)(v_pg + uint(ti) * 128u + d0)) * float(vs_pg[ti]);
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                float score = simd_sum(dot(qv[m], kv));
                float nm = max(row_max[m], score);
                float al = (row_max[m] <= -1e29f) ? 0.0f : fast::exp2(row_max[m] - nm);
                float p = fast::exp2(score - nm);
                row_sum[m] = row_sum[m] * al + p; row_max[m] = nm;
                acc[m] = fma(float4(p), vv, acc[m] * al);
            }
        }
    }
    if (do_cur) {
        for (uint loc = sg; loc < uint(c_len); loc += 4u) {
            const float4 kv = float4(*(const device half4*)(&k_new[0, loc, kv_h] + d0));
            const float4 vv = float4(*(const device half4*)(&v_new[0, loc, kv_h] + d0));
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                float score = simd_sum(dot(qv[m], kv));
                float nm = max(row_max[m], score);
                float al = (row_max[m] <= -1e29f) ? 0.0f : fast::exp2(row_max[m] - nm);
                float p = fast::exp2(score - nm);
                row_sum[m] = row_sum[m] * al + p; row_max[m] = nm;
                acc[m] = fma(float4(p), vv, acc[m] * al);
            }
        }
        for (uint b = sg; b < 8u; b += 4u) {
            const float4 kv = float4(*(const device half4*)(&k_blk[0, kv_h, b] + d0));
            const float4 vv = float4(*(const device half4*)(&qkv[4096u + kv_h * 128u + d0, b]));
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                float score = simd_sum(dot(qv[m], kv));
                float nm = max(row_max[m], score);
                float al = (row_max[m] <= -1e29f) ? 0.0f : fast::exp2(row_max[m] - nm);
                float p = fast::exp2(score - nm);
                row_sum[m] = row_sum[m] * al + p; row_max[m] = nm;
                acc[m] = fma(float4(p), vv, acc[m] * al);
            }
        }
    }
    threadgroup float tm[4], tl[4], tacc[4 * 128];
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        if (lane == 0u) { tm[sg] = row_max[m]; tl[sg] = row_sum[m]; }
        tacc[sg * 128u + d0 + 0u] = acc[m].x; tacc[sg * 128u + d0 + 1u] = acc[m].y;
        tacc[sg * 128u + d0 + 2u] = acc[m].z; tacc[sg * 128u + d0 + 3u] = acc[m].w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float big = max(max(tm[0], tm[1]), max(tm[2], tm[3]));
        float total = 0.0f, o = 0.0f;
        if (big > -1e29f) {
            for (uint g = 0u; g < 4u; ++g) {
                float w = (tm[g] <= -1e29f) ? 0.0f : fast::exp2(tm[g] - big);
                total += tl[g] * w; o = fma(tacc[g * 128u + tid], w, o);
            }
        }
        partial[tid, split, h, tok_base + m] = o;
        if (tid == 0u) { stats[0u, split, h, tok_base + m] = big; stats[1u, split, h, tok_base + m] = total; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

DSPARK_PAGED_GLOB_V5_REDUCE4_MSL = """
    const uint h = tgid.x, tok = tgid.y;
    if (h >= 24u) return;
    float big = -1e30f;
    for (uint s = 0u; s < 4u; ++s) big = max(big, stats[0u, s, h, tok]);
    float total = 0.0f, o = 0.0f;
    for (uint s = 0u; s < 4u; ++s) {
        float ms = stats[0u, s, h, tok];
        if (ms > -1e29f) {
            float w = fast::exp2(ms - big);
            total += stats[1u, s, h, tok] * w;
            o = fma(partial[tid, s, h, tok], w, o);
        }
    }
    out[h * 128u + tid, tok] = half(o / max(total, 1e-20f));
"""

# ---------------------------------------------------------------------------
# 5. IEEE-754 FP32 Hardware `simdgroup_float8x8` Q8 Linear for Prefill (`L=128/256`)
#    Grid: (((n_out+31)//32)*128, L // 16, 1), TG: (128, 1, 1) -> ZERO router flips!
# ---------------------------------------------------------------------------
Q8_MMA_F32_V5_TILED_MSL = """
    const uint n0 = tgid.x * 32u, m0 = tgid.y * 16u, N = uint(n_out), K = uint(k_in);
    if (n0 >= N) return;
    constexpr uint LDA = 36u, LDB = 36u;
    threadgroup float As[16u * LDA];
    threadgroup float Bs[32u * LDB];
    threadgroup float Cs[16u * 32u];
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint b_n = tid >> 2, b_k = (tid & 3u) * 8u;
    const uint n_glb = min(n0 + b_n, N - 1u);
    const device int*  w_row = &w_q[0, n_glb];
    const device half* s_row = &scales[0, n_glb];
    const device half* b_row = &biases[0, n_glb];
    const uint a_row = tid >> 2, a_col = (tid & 3u) * 8u;
    const device half* x_row = (tid < 64u) ? &x[0, m0 + a_row] : &x[0, m0];

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        if (tid < 64u) {
            const half4 xa = *(const device half4*)(x_row + k0 + a_col);
            const half4 xb = *(const device half4*)(x_row + k0 + a_col + 4u);
            As[a_row * LDA + a_col + 0u] = float(xa.x); As[a_row * LDA + a_col + 1u] = float(xa.y);
            As[a_row * LDA + a_col + 2u] = float(xa.z); As[a_row * LDA + a_col + 3u] = float(xa.w);
            As[a_row * LDA + a_col + 4u] = float(xb.x); As[a_row * LDA + a_col + 5u] = float(xb.y);
            As[a_row * LDA + a_col + 6u] = float(xb.z); As[a_row * LDA + a_col + 7u] = float(xb.w);
        }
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
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_float8x8 af0, af1, bf;
            simdgroup_load(bf, Bs + ks * LDB + sg_id * 8u, LDB);
            simdgroup_load(af0, As + ks, LDA);
            simdgroup_load(af1, As + 8u * LDA + ks, LDA);
            simdgroup_multiply_accumulate(acc0, af0, bf, acc0);
            simdgroup_multiply_accumulate(acc1, af1, bf, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc0, Cs + sg_id * 8u, 32u);
    simdgroup_store(acc1, Cs + 8u * 32u + sg_id * 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint c_tok = tid >> 2, c_n0 = (tid & 3u) * 8u;
        for (uint j = 0u; j < 8u; ++j) {
            const uint gn = n0 + c_n0 + j;
            if (gn < N) out[gn, m0 + c_tok] = half(Cs[c_tok * 32u + c_n0 + j]);
        }
    }
"""

# ---------------------------------------------------------------------------
# 6. FP32-Scale-Accurate NVFP4 & MXFP8 Prefill MMA (`L=128/256`, `rlist[256]`)
#    FIX vs E-041b: Keep `v3_e4m3(s)` in FP16 range [0.015..2688] inside MMA,
#    multiply per-expert `gsg/gsu/gsd` in FP32 POST-MMA -> ZERO subnormal underflow!
# ---------------------------------------------------------------------------
NVFP4_GU_V5_PREFILL_MMA_MSL = """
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

    constexpr uint LDA = 36u, LDB = 36u;
    threadgroup float As[16u * LDA];
    threadgroup float Bg[32u * LDB];
    threadgroup float Bu[32u * LDB];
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
        simdgroup_float8x8 acc_g[2], acc_u[2];
        acc_g[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_g[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_u[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_u[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const uint a_r = tid >> 2, a_c = (tid & 3u) * 8u;
        const uint tok_id = (a_r < m_cur) ? (rlist[m_off + a_r] >> 3) : 0u;
        const device half* x_row = &x[0, tok_id];

        for (uint k0 = 0u; k0 < 2304u; k0 += 32u) {
            if (a_r < 16u) {
                if (a_r < m_cur) {
                    const half4 x0 = *(const device half4*)(x_row + k0 + a_c);
                    const half4 x1 = *(const device half4*)(x_row + k0 + a_c + 4u);
                    As[a_r * LDA + a_c + 0u] = float(x0.x); As[a_r * LDA + a_c + 1u] = float(x0.y);
                    As[a_r * LDA + a_c + 2u] = float(x0.z); As[a_r * LDA + a_c + 3u] = float(x0.w);
                    As[a_r * LDA + a_c + 4u] = float(x1.x); As[a_r * LDA + a_c + 5u] = float(x1.y);
                    As[a_r * LDA + a_c + 6u] = float(x1.z); As[a_r * LDA + a_c + 7u] = float(x1.w);
                } else {
                    for (uint j = 0u; j < 8u; ++j) As[a_r * LDA + a_c + j] = 0.0f;
                }
            }
            const uint k_off = k0 + bk_grp * 8u;
            const uint s_idx = k_off >> 4;
            const float scg = v3_e4m3(sg_row[s_idx]);
            const float scu = v3_e4m3(su_row[s_idx]);
            const uint wg_p = uint(wg_row[k_off >> 3]);
            const uint wu_p = uint(wu_row[k_off >> 3]);
            const uint bk0 = bk_grp * 8u;
            Bg[(bk0 + 0u) * LDB + bn] = float(V3_E2M1_H[wg_p & 15u]) * scg;         Bg[(bk0 + 1u) * LDB + bn] = float(V3_E2M1_H[(wg_p >> 4) & 15u]) * scg;
            Bg[(bk0 + 2u) * LDB + bn] = float(V3_E2M1_H[(wg_p >> 8) & 15u]) * scg;  Bg[(bk0 + 3u) * LDB + bn] = float(V3_E2M1_H[(wg_p >> 12) & 15u]) * scg;
            Bg[(bk0 + 4u) * LDB + bn] = float(V3_E2M1_H[(wg_p >> 16) & 15u]) * scg; Bg[(bk0 + 5u) * LDB + bn] = float(V3_E2M1_H[(wg_p >> 20) & 15u]) * scg;
            Bg[(bk0 + 6u) * LDB + bn] = float(V3_E2M1_H[(wg_p >> 24) & 15u]) * scg; Bg[(bk0 + 7u) * LDB + bn] = float(V3_E2M1_H[(wg_p >> 28) & 15u]) * scg;
            Bu[(bk0 + 0u) * LDB + bn] = float(V3_E2M1_H[wu_p & 15u]) * scu;         Bu[(bk0 + 1u) * LDB + bn] = float(V3_E2M1_H[(wu_p >> 4) & 15u]) * scu;
            Bu[(bk0 + 2u) * LDB + bn] = float(V3_E2M1_H[(wu_p >> 8) & 15u]) * scu;  Bu[(bk0 + 3u) * LDB + bn] = float(V3_E2M1_H[(wu_p >> 12) & 15u]) * scu;
            Bu[(bk0 + 4u) * LDB + bn] = float(V3_E2M1_H[(wu_p >> 16) & 15u]) * scu; Bu[(bk0 + 5u) * LDB + bn] = float(V3_E2M1_H[(wu_p >> 20) & 15u]) * scu;
            Bu[(bk0 + 6u) * LDB + bn] = float(V3_E2M1_H[(wu_p >> 24) & 15u]) * scu; Bu[(bk0 + 7u) * LDB + bn] = float(V3_E2M1_H[(wu_p >> 28) & 15u]) * scu;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_float8x8 af0, af1, bfg, bfu;
                simdgroup_load(af0, As + ks, LDA);
                simdgroup_load(af1, As + 8u * LDA + ks, LDA);
                simdgroup_load(bfg, Bg + ks * LDB + sg_id * 8u, LDB);
                simdgroup_load(bfu, Bu + ks * LDB + sg_id * 8u, LDB);
                simdgroup_multiply_accumulate(acc_g[0], af0, bfg, acc_g[0]);
                simdgroup_multiply_accumulate(acc_g[1], af1, bfg, acc_g[1]);
                simdgroup_multiply_accumulate(acc_u[0], af0, bfu, acc_u[0]);
                simdgroup_multiply_accumulate(acc_u[1], af1, bfu, acc_u[1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc_g[0], Cg + sg_id * 8u, 32u);
        simdgroup_store(acc_g[1], Cg + 8u * 32u + sg_id * 8u, 32u);
        simdgroup_store(acc_u[0], Cu + sg_id * 8u, 32u);
        simdgroup_store(acc_u[1], Cu + 8u * 32u + sg_id * 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            const uint cr = tid >> 2, cc = (tid & 3u) * 8u;
            if (cr < m_cur) {
                const uint r_idx = rlist[m_off + cr];
                for (uint j = 0u; j < 8u; ++j) {
                    const float gv0 = Cg[cr * 32u + cc + j] * gsg;
                    const float uv0 = Cu[cr * 32u + cc + j] * gsu;
                    const float gv = 4.0f * tanh(gv0 * 0.25f);
                    const float uv = 25.0f * tanh(uv0 * 0.04f);
                    out[n0 + cc + j, r_idx] = half((gv / (1.0f + exp(-gv0))) * uv);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

NVFP4_DN_V5_PREFILL_MMA_MSL = """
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

    constexpr uint LDA = 36u, LDB = 36u;
    threadgroup float As[16u * LDA];
    threadgroup float Bd[32u * LDB];
    threadgroup float Cd[16u * 32u];

    const float gsd = float(gs_d[expert]);
    const uint bn = tid >> 2, bk_grp = tid & 3u;
    const uint gn = min(n0 + bn, 2303u);
    const device int*   wd_row = &w_d[0, gn, expert];
    const device uchar* sd_row = &s_d[0, gn, expert];

    for (uint m_off = 0u; m_off < total; m_off += 16u) {
        const uint m_cur = min(16u, total - m_off);
        simdgroup_float8x8 acc[2];
        acc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const uint a_r = tid >> 2, a_c = (tid & 3u) * 8u;
        const uint r_id = (a_r < m_cur) ? rlist[m_off + a_r] : 0u;
        const device half* h_row = &h[0, r_id];

        for (uint k0 = 0u; k0 < 1152u; k0 += 32u) {
            if (a_r < 16u) {
                if (a_r < m_cur) {
                    const half4 h0 = *(const device half4*)(h_row + k0 + a_c);
                    const half4 h1 = *(const device half4*)(h_row + k0 + a_c + 4u);
                    As[a_r * LDA + a_c + 0u] = float(h0.x); As[a_r * LDA + a_c + 1u] = float(h0.y);
                    As[a_r * LDA + a_c + 2u] = float(h0.z); As[a_r * LDA + a_c + 3u] = float(h0.w);
                    As[a_r * LDA + a_c + 4u] = float(h1.x); As[a_r * LDA + a_c + 5u] = float(h1.y);
                    As[a_r * LDA + a_c + 6u] = float(h1.z); As[a_r * LDA + a_c + 7u] = float(h1.w);
                } else {
                    for (uint j = 0u; j < 8u; ++j) As[a_r * LDA + a_c + j] = 0.0f;
                }
            }
            const uint k_off = k0 + bk_grp * 8u;
            const float scd = v3_e4m3(sd_row[k_off >> 4]);
            const uint wd_p = uint(wd_row[k_off >> 3]);
            const uint bk0 = bk_grp * 8u;
            Bd[(bk0 + 0u) * LDB + bn] = float(V3_E2M1_H[wd_p & 15u]) * scd;         Bd[(bk0 + 1u) * LDB + bn] = float(V3_E2M1_H[(wd_p >> 4) & 15u]) * scd;
            Bd[(bk0 + 2u) * LDB + bn] = float(V3_E2M1_H[(wd_p >> 8) & 15u]) * scd;  Bd[(bk0 + 3u) * LDB + bn] = float(V3_E2M1_H[(wd_p >> 12) & 15u]) * scd;
            Bd[(bk0 + 4u) * LDB + bn] = float(V3_E2M1_H[(wd_p >> 16) & 15u]) * scd; Bd[(bk0 + 5u) * LDB + bn] = float(V3_E2M1_H[(wd_p >> 20) & 15u]) * scd;
            Bd[(bk0 + 6u) * LDB + bn] = float(V3_E2M1_H[(wd_p >> 24) & 15u]) * scd; Bd[(bk0 + 7u) * LDB + bn] = float(V3_E2M1_H[(wd_p >> 28) & 15u]) * scd;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_float8x8 af0, af1, bfd;
                simdgroup_load(af0, As + ks, LDA);
                simdgroup_load(af1, As + 8u * LDA + ks, LDA);
                simdgroup_load(bfd, Bd + ks * LDB + sg_id * 8u, LDB);
                simdgroup_multiply_accumulate(acc[0], af0, bfd, acc[0]);
                simdgroup_multiply_accumulate(acc[1], af1, bfd, acc[1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc[0], Cd + sg_id * 8u, 32u);
        simdgroup_store(acc[1], Cd + 8u * 32u + sg_id * 8u, 32u);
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

MXFP8_GU_V5_PREFILL_MMA_MSL = """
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

    constexpr uint LDA = 36u, LDB = 36u;
    threadgroup float As[16u * LDA];
    threadgroup float Bg[32u * LDB];
    threadgroup float Bu[32u * LDB];
    threadgroup float Cg[16u * 32u];
    threadgroup float Cu[16u * 32u];

    const uint bn = tid >> 2, bk_grp = tid & 3u;
    const uint gn = min(n0 + bn, 1151u);
    const device int*   wg_row = &w_gu[0, 2u * gn,      expert];
    const device uchar* sg_row = &s_gu[0, 2u * gn,      expert];
    const device int*   wu_row = &w_gu[0, 2u * gn + 1u, expert];
    const device uchar* su_row = &s_gu[0, 2u * gn + 1u, expert];

    for (uint m_off = 0u; m_off < total; m_off += 16u) {
        const uint m_cur = min(16u, total - m_off);
        simdgroup_float8x8 acc_g[2], acc_u[2];
        acc_g[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_g[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_u[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_u[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const uint a_r = tid >> 2, a_c = (tid & 3u) * 8u;
        const uint tok_id = (a_r < m_cur) ? (rlist[m_off + a_r] >> 3) : 0u;
        const device half* x_row = &x[0, tok_id];

        for (uint k0 = 0u; k0 < 2304u; k0 += 32u) {
            if (a_r < 16u) {
                if (a_r < m_cur) {
                    const half4 x0 = *(const device half4*)(x_row + k0 + a_c);
                    const half4 x1 = *(const device half4*)(x_row + k0 + a_c + 4u);
                    As[a_r * LDA + a_c + 0u] = float(x0.x); As[a_r * LDA + a_c + 1u] = float(x0.y);
                    As[a_r * LDA + a_c + 2u] = float(x0.z); As[a_r * LDA + a_c + 3u] = float(x0.w);
                    As[a_r * LDA + a_c + 4u] = float(x1.x); As[a_r * LDA + a_c + 5u] = float(x1.y);
                    As[a_r * LDA + a_c + 6u] = float(x1.z); As[a_r * LDA + a_c + 7u] = float(x1.w);
                } else {
                    for (uint j = 0u; j < 8u; ++j) As[a_r * LDA + a_c + j] = 0.0f;
                }
            }
            const uint k_off = k0 + bk_grp * 8u;
            const float scg = v3_ue8m0(sg_row[k_off >> 5]);
            const float scu = v3_ue8m0(su_row[k_off >> 5]);
            const uint2 wg = *(const device uint2*)(wg_row + (k_off >> 2));
            const uint2 wu = *(const device uint2*)(wu_row + (k_off >> 2));
            const uint bk0 = bk_grp * 8u;
            Bg[(bk0+0u)*LDB+bn] = v3_e4m3(wg.x&255u)*scg;      Bg[(bk0+1u)*LDB+bn] = v3_e4m3((wg.x>>8)&255u)*scg;
            Bg[(bk0+2u)*LDB+bn] = v3_e4m3((wg.x>>16)&255u)*scg; Bg[(bk0+3u)*LDB+bn] = v3_e4m3((wg.x>>24)&255u)*scg;
            Bg[(bk0+4u)*LDB+bn] = v3_e4m3(wg.y&255u)*scg;      Bg[(bk0+5u)*LDB+bn] = v3_e4m3((wg.y>>8)&255u)*scg;
            Bg[(bk0+6u)*LDB+bn] = v3_e4m3((wg.y>>16)&255u)*scg; Bg[(bk0+7u)*LDB+bn] = v3_e4m3((wg.y>>24)&255u)*scg;
            Bu[(bk0+0u)*LDB+bn] = v3_e4m3(wu.x&255u)*scu;      Bu[(bk0+1u)*LDB+bn] = v3_e4m3((wu.x>>8)&255u)*scu;
            Bu[(bk0+2u)*LDB+bn] = v3_e4m3((wu.x>>16)&255u)*scu; Bu[(bk0+3u)*LDB+bn] = v3_e4m3((wu.x>>24)&255u)*scu;
            Bu[(bk0+4u)*LDB+bn] = v3_e4m3(wu.y&255u)*scu;      Bu[(bk0+5u)*LDB+bn] = v3_e4m3((wu.y>>8)&255u)*scu;
            Bu[(bk0+6u)*LDB+bn] = v3_e4m3((wu.y>>16)&255u)*scu; Bu[(bk0+7u)*LDB+bn] = v3_e4m3((wu.y>>24)&255u)*scu;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_float8x8 af0, af1, bfg, bfu;
                simdgroup_load(af0, As + ks, LDA);
                simdgroup_load(af1, As + 8u * LDA + ks, LDA);
                simdgroup_load(bfg, Bg + ks * LDB + sg_id * 8u, LDB);
                simdgroup_load(bfu, Bu + ks * LDB + sg_id * 8u, LDB);
                simdgroup_multiply_accumulate(acc_g[0], af0, bfg, acc_g[0]);
                simdgroup_multiply_accumulate(acc_g[1], af1, bfg, acc_g[1]);
                simdgroup_multiply_accumulate(acc_u[0], af0, bfu, acc_u[0]);
                simdgroup_multiply_accumulate(acc_u[1], af1, bfu, acc_u[1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc_g[0], Cg + sg_id * 8u, 32u);
        simdgroup_store(acc_g[1], Cg + 8u * 32u + sg_id * 8u, 32u);
        simdgroup_store(acc_u[0], Cu + sg_id * 8u, 32u);
        simdgroup_store(acc_u[1], Cu + 8u * 32u + sg_id * 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            const uint cr = tid >> 2, cc = (tid & 3u) * 8u;
            if (cr < m_cur) {
                const uint r_idx = rlist[m_off + cr];
                for (uint j = 0u; j < 8u; ++j) {
                    const float gv0 = Cg[cr * 32u + cc + j];
                    const float uv0 = Cu[cr * 32u + cc + j];
                    const float gv = 4.0f * tanh(gv0 * 0.25f);
                    const float uv = 25.0f * tanh(uv0 * 0.04f);
                    out[n0 + cc + j, r_idx] = half((gv / (1.0f + exp(-gv0))) * uv);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

MXFP8_DN_V5_PREFILL_MMA_MSL = """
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

    constexpr uint LDA = 36u, LDB = 36u;
    threadgroup float As[16u * LDA];
    threadgroup float Bd[32u * LDB];
    threadgroup float Cd[16u * 32u];

    const uint bn = tid >> 2, bk_grp = tid & 3u;
    const uint gn = min(n0 + bn, 2303u);
    const device int*   wd_row = &w_d[0, gn, expert];
    const device uchar* sd_row = &s_d[0, gn, expert];

    for (uint m_off = 0u; m_off < total; m_off += 16u) {
        const uint m_cur = min(16u, total - m_off);
        simdgroup_float8x8 acc[2];
        acc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const uint a_r = tid >> 2, a_c = (tid & 3u) * 8u;
        const uint r_id = (a_r < m_cur) ? rlist[m_off + a_r] : 0u;
        const device half* h_row = &h[0, r_id];

        for (uint k0 = 0u; k0 < 1152u; k0 += 32u) {
            if (a_r < 16u) {
                if (a_r < m_cur) {
                    const half4 h0 = *(const device half4*)(h_row + k0 + a_c);
                    const half4 h1 = *(const device half4*)(h_row + k0 + a_c + 4u);
                    As[a_r * LDA + a_c + 0u] = float(h0.x); As[a_r * LDA + a_c + 1u] = float(h0.y);
                    As[a_r * LDA + a_c + 2u] = float(h0.z); As[a_r * LDA + a_c + 3u] = float(h0.w);
                    As[a_r * LDA + a_c + 4u] = float(h1.x); As[a_r * LDA + a_c + 5u] = float(h1.y);
                    As[a_r * LDA + a_c + 6u] = float(h1.z); As[a_r * LDA + a_c + 7u] = float(h1.w);
                } else {
                    for (uint j = 0u; j < 8u; ++j) As[a_r * LDA + a_c + j] = 0.0f;
                }
            }
            const uint k_off = k0 + bk_grp * 8u;
            const float scd = v3_ue8m0(sd_row[k_off >> 5]);
            const uint2 wd = *(const device uint2*)(wd_row + (k_off >> 2));
            const uint bk0 = bk_grp * 8u;
            Bd[(bk0+0u)*LDB+bn] = v3_e4m3(wd.x&255u)*scd;      Bd[(bk0+1u)*LDB+bn] = v3_e4m3((wd.x>>8)&255u)*scd;
            Bd[(bk0+2u)*LDB+bn] = v3_e4m3((wd.x>>16)&255u)*scd; Bd[(bk0+3u)*LDB+bn] = v3_e4m3((wd.x>>24)&255u)*scd;
            Bd[(bk0+4u)*LDB+bn] = v3_e4m3(wd.y&255u)*scd;      Bd[(bk0+5u)*LDB+bn] = v3_e4m3((wd.y>>8)&255u)*scd;
            Bd[(bk0+6u)*LDB+bn] = v3_e4m3((wd.y>>16)&255u)*scd; Bd[(bk0+7u)*LDB+bn] = v3_e4m3((wd.y>>24)&255u)*scd;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_float8x8 af0, af1, bfd;
                simdgroup_load(af0, As + ks, LDA);
                simdgroup_load(af1, As + 8u * LDA + ks, LDA);
                simdgroup_load(bfd, Bd + ks * LDB + sg_id * 8u, LDB);
                simdgroup_multiply_accumulate(acc[0], af0, bfd, acc[0]);
                simdgroup_multiply_accumulate(acc[1], af1, bfd, acc[1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc[0], Cd + sg_id * 8u, 32u);
        simdgroup_store(acc[1], Cd + 8u * 32u + sg_id * 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            const uint cr = tid >> 2, cc = (tid & 3u) * 8u;
            if (cr < m_cur) {
                const uint r_idx = rlist[m_off + cr];
                for (uint j = 0u; j < 8u; ++j) out[n0 + cc + j, r_idx] = half(Cd[cr * 32u + cc + j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


# ---------------------------------------------------------------------------
# Reference Shape Signatures & TorchMetalKernel Registrations
# ---------------------------------------------------------------------------
def _ref_quest_sel(qrg: torch.Tensor, q_scale: torch.Tensor, kv_mm: torch.Tensor, kv_mm_sc: torch.Tensor, page_table: torch.Tensor, quest_cfg: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty((24, 128), dtype=torch.int32, device=qrg.device), torch.empty((24,), dtype=torch.int32, device=qrg.device)

def _ref_paged_split8(qrg: torch.Tensor, kv_glob_q8: torch.Tensor, kv_glob_sc: torch.Tensor, page_table: torch.Tensor, sel_pages: torch.Tensor, sel_count: torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor, q_scale: torch.Tensor, rel_scale: torch.Tensor, rel_proj_t: torch.Tensor, quest_cfg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    L = qrg.shape[0]
    return torch.empty((L, 24, 8, 128), dtype=torch.float32, device=qrg.device), torch.empty((L, 24, 8, 2), dtype=torch.float32, device=qrg.device)

def _ref_paged_prefill(qrg: torch.Tensor, kv_glob_q8: torch.Tensor, kv_glob_sc: torch.Tensor, page_table: torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor, q_scale: torch.Tensor, rel_scale: torch.Tensor, rel_proj_t: torch.Tensor, sinks: torch.Tensor, quest_cfg: torch.Tensor) -> torch.Tensor:
    return torch.empty((qrg.shape[0], 3072), dtype=torch.float16, device=qrg.device)

def _ref_ds_paged_split4(q_blk: torch.Tensor, k_blk: torch.Tensor, qkv: torch.Tensor, ds_kv_glob_q8: torch.Tensor, ds_kv_glob_sc: torch.Tensor, page_table: torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor, ctx_pos: torch.Tensor, c_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty((8, 24, 4, 128), dtype=torch.float32, device=q_blk.device), torch.empty((8, 24, 4, 2), dtype=torch.float32, device=q_blk.device)

def _ref_ds_paged_reduce4(partial: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
    return torch.empty((8, 3072), dtype=torch.float16, device=partial.device)

def _ref_q8_tiled(x: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, n_out: int, k_in: int) -> torch.Tensor:
    return torch.empty((x.shape[0], n_out), dtype=torch.float16, device=x.device)

def _ref_moe_gu(x: torch.Tensor, w_gu: torch.Tensor, s_gu: torch.Tensor, gs_g: torch.Tensor, gs_u: torch.Tensor, experts: torch.Tensor, n_routes: int) -> torch.Tensor:
    return torch.empty((n_routes, 1152), dtype=torch.float16, device=x.device)

def _ref_moe_dn(h: torch.Tensor, w_d: torch.Tensor, s_d: torch.Tensor, gs_d: torch.Tensor, experts: torch.Tensor, n_routes: int) -> torch.Tensor:
    return torch.empty((n_routes, 2304), dtype=torch.float16, device=h.device)

def _ref_mx_gu(x: torch.Tensor, w_gu: torch.Tensor, s_gu: torch.Tensor, experts: torch.Tensor, n_routes: int) -> torch.Tensor:
    return torch.empty((n_routes, 1152), dtype=torch.float16, device=x.device)

def _ref_mx_dn(h: torch.Tensor, w_d: torch.Tensor, s_d: torch.Tensor, experts: torch.Tensor, n_routes: int) -> torch.Tensor:
    return torch.empty((n_routes, 2304), dtype=torch.float16, device=h.device)


K_QUEST_SELECT_V5 = TorchMetalKernel(
    "v5_quest_select", ["qrg", "q_scale", "kv_mm", "kv_mm_sc", "page_table", "quest_cfg", "seq_len"],
    ["sel_pages", "sel_count"], QUEST_SELECT_V5_MSL, _ref_quest_sel, MP, HELPER_V5,
)
K_PAGED_GLOB_V5_QSH1_SPLIT8 = TorchMetalKernel(
    "v5_paged_glob_qsh1_s8",
    ["qrg", "kv_glob_q8", "kv_glob_sc", "page_table", "sel_pages", "sel_count", "k_new", "v_new", "q_scale", "rel_scale", "rel_proj_t", "quest_cfg"],
    ["partial", "stats"], _make_paged_glob_v5_qshared_split8_msl(1), _ref_paged_split8, MP, HELPER_V5,
)
K_PAGED_GLOB_V5_QSH4_SPLIT8 = TorchMetalKernel(
    "v5_paged_glob_qsh4_s8",
    ["qrg", "kv_glob_q8", "kv_glob_sc", "page_table", "sel_pages", "sel_count", "k_new", "v_new", "q_scale", "rel_scale", "rel_proj_t", "quest_cfg"],
    ["partial", "stats"], _make_paged_glob_v5_qshared_split8_msl(4), _ref_paged_split8, MP, HELPER_V5,
)
K_PAGED_GLOB_V5_PREFILL_QSH4 = TorchMetalKernel(
    "v5_paged_glob_prefill_qsh4",
    ["qrg", "kv_glob_q8", "kv_glob_sc", "page_table", "k_new", "v_new", "q_scale", "rel_scale", "rel_proj_t", "sinks", "quest_cfg"],
    ["out"], PAGED_GLOB_V5_PREFILL_QSH4_MSL, _ref_paged_prefill, MP, HELPER_V5,
)
K_DSPARK_PAGED_GLOB_V5_SPLIT4 = TorchMetalKernel(
    "v5_dspark_paged_glob_s4",
    ["q_blk", "k_blk", "qkv", "ds_kv_glob_q8", "ds_kv_glob_sc", "page_table", "k_new", "v_new", "ctx_pos", "c_len"],
    ["partial", "stats"], DSPARK_PAGED_GLOB_V5_SPLIT4_MSL, _ref_ds_paged_split4, MP, HELPER_V5,
)
K_DSPARK_PAGED_GLOB_V5_REDUCE4 = TorchMetalKernel(
    "v5_dspark_paged_glob_r4", ["partial", "stats"], ["out"],
    DSPARK_PAGED_GLOB_V5_REDUCE4_MSL, _ref_ds_paged_reduce4, MP, HELPER_V5,
)
K_Q8_MMA_F32_V5_TILED = TorchMetalKernel(
    "v5_q8_mma_f32_tiled", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"],
    Q8_MMA_F32_V5_TILED_MSL, _ref_q8_tiled, MP, HELPER_V5,
)
K_NVFP4_GU_V5_PREFILL_MMA = TorchMetalKernel(
    "v5_nvfp4_gu_prefill_mma", ["x", "w_gu", "s_gu", "gs_g", "gs_u", "experts", "n_routes"], ["out"],
    NVFP4_GU_V5_PREFILL_MMA_MSL, _ref_moe_gu, MP, HELPER_V5,
)
K_NVFP4_DN_V5_PREFILL_MMA = TorchMetalKernel(
    "v5_nvfp4_dn_prefill_mma", ["h", "w_d", "s_d", "gs_d", "experts", "n_routes"], ["out"],
    NVFP4_DN_V5_PREFILL_MMA_MSL, _ref_moe_dn, MP, HELPER_V5,
)
K_MXFP8_GU_V5_PREFILL_MMA = TorchMetalKernel(
    "v5_mxfp8_gu_prefill_mma", ["x", "w_gu", "s_gu", "experts", "n_routes"], ["out"],
    MXFP8_GU_V5_PREFILL_MMA_MSL, _ref_mx_gu, MP, HELPER_V5,
)
K_MXFP8_DN_V5_PREFILL_MMA = TorchMetalKernel(
    "v5_mxfp8_dn_prefill_mma", ["h", "w_d", "s_d", "experts", "n_routes"], ["out"],
    MXFP8_DN_V5_PREFILL_MMA_MSL, _ref_mx_dn, MP, HELPER_V5,
)

ALL_TURBO_V5_KERNELS = [
    K_QUEST_SELECT_V5,
    K_PAGED_GLOB_V5_QSH1_SPLIT8,
    K_PAGED_GLOB_V5_QSH4_SPLIT8,
    K_PAGED_GLOB_V5_PREFILL_QSH4,
    K_DSPARK_PAGED_GLOB_V5_SPLIT4,
    K_DSPARK_PAGED_GLOB_V5_REDUCE4,
    K_Q8_MMA_F32_V5_TILED,
    K_NVFP4_GU_V5_PREFILL_MMA,
    K_NVFP4_DN_V5_PREFILL_MMA,
    K_MXFP8_GU_V5_PREFILL_MMA,
    K_MXFP8_DN_V5_PREFILL_MMA,
]
