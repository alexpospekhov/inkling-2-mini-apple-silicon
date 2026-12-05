#!/usr/bin/env python3
"""E-061 Turbo V4.9 Tree-W6 + E-056 SRAM-Staged Q8 Metal 4 Kernels for 100% Pure Apple Core AI.

Kernels:
  1. Tree-aware ShortConv / Attention / Epilogue (`L=6`, arbitrary topological tree via
     `tree_taps [6, 3]`, `tree_depths [6]`, `tree_masks [6]`):
       - K_KV_SCONV_PREP_PAIR_V49_TREE
       - K_DYN_SHORT_CONV_V49_TREE
       - K_REL_ATTN_V49_TREE_SPLIT4 / SPLIT8
       - K_ATTN_EPILOGUE_V49_TREE
       - K_MOE_EPILOGUE_V49_TREE
  2. E-056 Cooperative 6 KB Threadgroup-SRAM Zero-Spill Q8 Linear & Q8 LM Head (`M=6`, `R=2`):
       - K_Q8_LIN_V49_M6 (FP16 output)
       - K_Q8_HEAD_V49_M6 (FP32 softcap=30 output, <= 1e-5 vs M=1!)
  3. Coalesced Weight-Shared LoopMessageGate (`M=6`, cloned from V4.7):
       - K_MSG_DOWN_V49_M6, K_MSG_UP_P1_V49_M6
  4. DFlash 2 Tree-W6 Markov Table Kernels (`maxDepth=5`):
       - K_DF2_Q4_HEAD_P1_M5, K_DF2_TOP16_P2_M5, K_DF2_TREE_MARKOV_5
"""
from __future__ import annotations

import torch
from coreai_torch import TorchMetalKernel

import coreai_dflash2_v55 as df2
import coreai_inkling2_turbo_v4 as v4
import coreai_v47_kernels as v47

MP = v4.MP

V49_HELPER_MSL = v47.V47_HELPER_MSL + """
#ifndef INKLING2_TURBO_V49_HELPERS_H
#define INKLING2_TURBO_V49_HELPERS_H
// Guard marker for V4.9 Tree-W6 kernels
#endif
"""

# ---------------------------------------------------------------------------
# 1. Tree-Aware Static SWA KV ShortConv + K L2-clip / V RMSNorm (`L=6`)
# ---------------------------------------------------------------------------
KV_SCONV_PREP_PAIR_V49_TREE_MSL = """
    const bool is_v = tgid.x >= 8u;
    const uint kvh = is_v ? (tgid.x - 8u) : tgid.x;
    const uint d0 = lane_id * 4u, c0 = kvh * 128u + d0;
    float win[4][9];
    float t0[4], t1[4], t2[4], t3[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint c = c0 + j;
        win[j][0] = float(is_v ? v_st[c, 0u] : k_st[c, 0u]);
        win[j][1] = float(is_v ? v_st[c, 1u] : k_st[c, 1u]);
        win[j][2] = float(is_v ? v_st[c, 2u] : k_st[c, 2u]);
        #pragma unroll
        for (uint i = 0u; i < 6u; ++i) {
            win[j][3u + i] = float(is_v ? v_raw[c, i] : k_raw[c, i]);
        }
        t0[j] = is_v ? v_taps[c, 0u] : k_taps[c, 0u];
        t1[j] = is_v ? v_taps[c, 1u] : k_taps[c, 1u];
        t2[j] = is_v ? v_taps[c, 2u] : k_taps[c, 2u];
        t3[j] = is_v ? v_taps[c, 3u] : k_taps[c, 3u];
    }
    for (uint i = 0u; i < 6u; ++i) {
        const uint i0 = uint(tree_taps[0u, i]);
        const uint i1 = uint(tree_taps[1u, i]);
        const uint i2 = uint(tree_taps[2u, i]);
        float y[4], ss = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const float xi = win[j][3u + i];
            const float acc = fma(win[j][i0], t0[j], fma(win[j][i1], t1[j], fma(win[j][i2], t2[j], xi * t3[j])));
            const float yf = float(half((float(half(acc)) + xi) * 0.4472135954999579f));
            y[j] = yf; ss = fma(yf, yf, ss);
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

# ---------------------------------------------------------------------------
# 2. Tree-Aware Dynamic Global ShortConv (`L=6`, divisor=3)
# ---------------------------------------------------------------------------
DYN_SHORT_CONV_V49_TREE_MSL = """
    const uint c = tgid.x * 128u + tid;
    if (c >= 1024u) return;
    const uint kvh = c >> 7;
    float win[9];
    win[0] = float(state[c, 0u]);
    win[1] = float(state[c, 1u]);
    win[2] = float(state[c, 2u]);
    #pragma unroll
    for (uint i = 0u; i < 6u; ++i) win[3u + i] = float(x[c, i]);
    const float sw0 = static_w[0u, c], sw1 = static_w[1u, c], sw2 = static_w[2u, c], sw3 = static_w[3u, c];
    for (uint i = 0u; i < 6u; ++i) {
        const float s0 = win[uint(tree_taps[0u, i])];
        const float s1 = win[uint(tree_taps[1u, i])];
        const float s2 = win[uint(tree_taps[2u, i])];
        const float xi = win[3u + i];
        const float w0 = sw0 + dyn[0u, kvh, i];
        const float w1 = sw1 + dyn[1u, kvh, i];
        const float w2 = sw2 + dyn[2u, kvh, i];
        const float w3 = sw3 + dyn[3u, kvh, i];
        const float acc = fma(xi, w0, fma(s2, w1, fma(s1, w2, s0 * w3)));
        out[c, i] = half((acc + xi) * 0.3333333432674408f);
    }
"""

# ---------------------------------------------------------------------------
# 3. Tree-Aware External-KV Relative Attention Split-K (`L=6`, SPLITS in {4, 8})
# ---------------------------------------------------------------------------
def _make_tree_ext_split_attn_msl(n_splits: int) -> str:
    return f"""
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int SPLITS = {n_splits};
    const uint h = tgid.x, tok = tgid.y, split = tgid.z, lane = lane_id, sg = sg_id;
    if (h >= 24u) return;
    const uint lyr = uint(lyr_slot);
    const int p0 = int(pos[0]);
    const int td = int(tree_depths[tok]);
    const int anc_mask = int(tree_masks[tok]);
    const int diag = p0 + td;
    const int first_key = (window > 0) ? max(0, diag - window + 1) : 0;
    const int total_end = p0 + 6;
    const int n_keys = total_end - first_key;
    const int per = (n_keys + SPLITS - 1) / SPLITS;
    const int k0 = first_key + int(split) * per;
    const int k1 = min(total_end, k0 + per);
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

    const int max_key_pos = (k1 - 1 >= p0) ? diag : (k1 - 1);
    const int min_key_pos = (k0 >= p0) ? p0 : k0;
    const bool need_bias = (diag - max_key_pos) < 1024;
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
        const uint d_lo = uint(max(0, diag - max_key_pos));
        const uint d_hi = min(1024u, uint(diag - min_key_pos + 1));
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
        int dist;
        float4 kv, vv;
        if (key >= p0) {{
            const uint kloc = uint(key - p0);
            if (((anc_mask >> kloc) & 1) == 0) continue;
            dist = td - int(tree_depths[kloc]);
            kv = float4(*(const device half4*)(&k_new[0, kloc, kv_h] + d0));
            vv = float4(*(const device half4*)(&v_new[0, kloc, kv_h] + d0));
        }} else {{
            dist = diag - key;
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


# ---------------------------------------------------------------------------
# 4. Tree-Aware Attn & MoE Epilogues (`L=6`)
# ---------------------------------------------------------------------------
ATTN_EPILOGUE_V49_TREE_MSL = """
    const uint c = tgid.x * 128u + tid;
    if (c >= 2304u) return;
    float win[9];
    win[0] = float(state[c, 0u]); win[1] = float(state[c, 1u]); win[2] = float(state[c, 2u]);
    #pragma unroll
    for (uint i = 0u; i < 6u; ++i) win[3u + i] = float(attn_out[c, i]);
    const float t0 = taps[c, 0u], t1 = taps[c, 1u], t2 = taps[c, 2u], t3 = taps[c, 3u];
    const bool reset = (reset_res != 0);
    for (uint i = 0u; i < 6u; ++i) {
        const float s0 = win[uint(tree_taps[0u, i])];
        const float s1 = win[uint(tree_taps[1u, i])];
        const float s2 = win[uint(tree_taps[2u, i])];
        const float xi = win[3u + i];
        const float acc = fma(s0, t0, fma(s1, t1, fma(s2, t2, xi * t3)));
        const float yf = float(half((float(half(acc)) + xi) * 0.4472135954999579f));
        res_out[c, i] = reset ? yf : (float(hidden[c, i]) + yf);
    }
"""

MOE_EPILOGUE_V49_TREE_MSL = """
    const uint c = tgid.x * 128u + tid;
    if (c >= 2304u) return;
    float win[9];
    win[0] = float(state[c, 0u]); win[1] = float(state[c, 1u]); win[2] = float(state[c, 2u]);
    for (uint i = 0u; i < 6u; ++i) {
        const uint base = i * 8u;
        float m = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            const float wk = weights[k, i];
            if (wk != 0.0f) m = fma(float(down[c, base + k]), wk, m);
        }
        const half mh = half(m);
        raw_out[c, i] = mh;
        win[3u + i] = float(mh);
    }
    const float t0 = taps[c, 0u], t1 = taps[c, 1u], t2 = taps[c, 2u], t3 = taps[c, 3u];
    for (uint i = 0u; i < 6u; ++i) {
        const float s0 = win[uint(tree_taps[0u, i])];
        const float s1 = win[uint(tree_taps[1u, i])];
        const float s2 = win[uint(tree_taps[2u, i])];
        const float xi = win[3u + i];
        const float acc = fma(s0, t0, fma(s1, t1, fma(s2, t2, xi * t3)));
        const float yf = float(half((float(half(acc)) + xi) * 0.4472135954999579f));
        hid_out[c, i] = half(res_in[c, i] + yf);
    }
"""

# ---------------------------------------------------------------------------
# 5. E-056 Cooperative 6 KB Threadgroup-SRAM Zero-Spill Q8 Linear & Head (`M=6`)
# ---------------------------------------------------------------------------
def _make_q8_sram_v49_m6_msl(softcap_f32: bool) -> str:
    store = (
        "total = metal::precise::tanh(total / 30.0f) * 30.0f;\n"
        "            if (lane == 0u && row0 + r < N) out[uint(row0 + r), uint(m)] = total;"
        if softcap_f32
        else "if (lane == 0u && row0 + r < N) out[uint(row0 + r), uint(m)] = half(total);"
    )
    return f"""
    const uint lane = lane_id;
    const uint sg   = sg_id;
    const int  N    = int(n_out);
    const int  K    = int(k_in);
    const int  row0 = (int(tgid.x) * 4 + int(sg)) * 2;
    float acc[2][6];
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        #pragma unroll
        for (int m = 0; m < 6; ++m) acc[r][m] = 0.0f;

    threadgroup float4 x_sh[6 * 64];
    for (int k0 = 0; k0 < K; k0 += 256) {{
        for (int idx = int(tid); idx < 6 * 64; idx += 128) {{
            const int m  = idx >> 6;
            const int v  = idx & 63;
            const int ko = k0 + (v << 2);
            x_sh[idx] = (ko < K) ? float4(*(const device half4*)(&x[0, m] + ko)) : float4(0.0f);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int k_lane = k0 + int(lane) * 8;
        if (k_lane < K) {{
            const uint wo  = uint(k_lane >> 2);
            const uint grp = uint(k_lane >> 6);
            #pragma unroll
            for (int r = 0; r < 2; ++r) {{
                const int row = min(row0 + r, N - 1);
                const uint2 wp = *(const device uint2*)(&w_q[0, row] + wo);
                const float sc = float(scales[grp, row]);
                const float bi = float(biases[grp, row]);
                const float4 w0(
                    float(wp.x & 255u), float((wp.x >> 8) & 255u),
                    float((wp.x >> 16) & 255u), float((wp.x >> 24) & 255u));
                const float4 w1(
                    float(wp.y & 255u), float((wp.y >> 8) & 255u),
                    float((wp.y >> 16) & 255u), float((wp.y >> 24) & 255u));
                #pragma unroll
                for (int m = 0; m < 6; ++m) {{
                    const float4 a0 = x_sh[(m << 6) + (int(lane) << 1)];
                    const float4 a1 = x_sh[(m << 6) + (int(lane) << 1) + 1];
                    const float sx = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
                    const float dw = dot(a0, w0) + dot(a1, w1);
                    acc[r][m] = fma(dw, sc, fma(sx, bi, acc[r][m]));
                }}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    #pragma unroll
    for (int r = 0; r < 2; ++r) {{
        #pragma unroll
        for (int m = 0; m < 6; ++m) {{
            float total = simd_sum(acc[r][m]);
            {store}
        }}
    }}
"""


# ---------------------------------------------------------------------------
# 6. DFlash 2 Tree-W6 Kernels (`maxDepth=5` Head + GPU Markov Log-Prob Tables)
# ---------------------------------------------------------------------------
DF2_Q4_HEAD_P1_M5_MSL = (
    df2.DF2_Q4_HEAD_HMMA_P1_MSL
    .replace("threadgroup float tg_lg[7 * 256];", "threadgroup float tg_lg[5 * 256];")
    .replace("const device half* x_row = (tid < 28u) ? &x[0, a_row] : &x[0, 0];",
             "const device half* x_row = (tid < 20u) ? &x[0, a_row] : &x[0, 0];")
    .replace("if (a_row < 7)", "if (a_row < 5)")
    .replace("*(threadgroup half4*)(As + 7 * LDA + a_col)",
             "*(threadgroup half4*)(As + a_row * LDA + a_col)")
    .replace("if (r_loc0 < 7)", "if (r_loc0 < 5)")
    .replace("if (r_loc1 < 7)", "if (r_loc1 < 5)")
    .replace("if (m < 7u)", "if (m < 5u)")
)

DF2_TREE_MARKOV_5_MSL = """
    // Grid: (256, 65, 1), TG: (256, 1, 1)
    // tgid.y == 0 -> logp0 [16]; tgid.y == 1 + d_idx*16 + k_prev -> logp_mat [4, 16, 16]
    const uint d    = tid;
    const uint sg   = sg_id;
    const uint lane = lane_id;
    const uint row  = tgid.y;
    const bool is_root = (row == 0u);
    const uint d_idx   = is_root ? 0u : ((row - 1u) >> 4);
    const uint k_prev  = is_root ? 0u : ((row - 1u) & 15u);
    const uint p_dst   = is_root ? 0u : (d_idx + 1u);
    const uint pred_tk = is_root ? uint(anchor_id[0]) : uint(cands[k_prev, d_idx]);

    threadgroup float sg_sum[8];
    threadgroup float scores[16];

    const float pv = float(pred_cb[d, pred_tk]) * h_sel[d, p_dst];
    for (uint k = 0u; k < 16u; ++k) {
        const uint cid = uint(cands[k, p_dst]);
        const float part = simd_sum(pv * float(succ_cb[d, cid]));
        if (lane == 0u) sg_sum[sg] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float dot_val = sg_sum[0] + sg_sum[1] + sg_sum[2] + sg_sum[3]
                          + sg_sum[4] + sg_sum[5] + sg_sum[6] + sg_sum[7];
            scores[k] = unary[k, p_dst] + dot_val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float mx = scores[0];
        for (uint k = 1u; k < 16u; ++k) mx = max(mx, scores[k]);
        float s = 0.0f;
        for (uint k = 0u; k < 16u; ++k) s += metal::precise::exp(scores[k] - mx);
        const float lse = mx + log(max(s, 1e-30f));
        if (is_root) {
            for (uint k = 0u; k < 16u; ++k) logp0[k] = scores[k] - lse;
        } else {
            for (uint k = 0u; k < 16u; ++k) logp_mat[k, k_prev, d_idx] = scores[k] - lse;
        }
    }
"""


# Typed ref stubs
def _ref_kv_sconv_tree(k_raw: torch.Tensor, v_raw: torch.Tensor, k_st: torch.Tensor, v_st: torch.Tensor,
                       k_taps: torch.Tensor, v_taps: torch.Tensor, tree_taps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty((8, 6, 128), dtype=torch.float16, device=k_raw.device), torch.empty((8, 6, 128), dtype=torch.float16, device=k_raw.device)

def _ref_dyn_sconv_tree(x: torch.Tensor, state: torch.Tensor, static_w: torch.Tensor, dyn: torch.Tensor, tree_taps: torch.Tensor) -> torch.Tensor:
    return torch.empty((6, 1024), dtype=torch.float16, device=x.device)

def _ref_tree_split4(qrg: torch.Tensor, kv_cache: torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor,
                     q_scale: torch.Tensor, rel_scale: torch.Tensor, rel_proj: torch.Tensor,
                     pos: torch.Tensor, tree_depths: torch.Tensor, tree_masks: torch.Tensor,
                     lyr_slot: int, cap: int, window: int) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty((6, 24, 4, 128), dtype=torch.float32, device=qrg.device), torch.empty((6, 24, 4, 2), dtype=torch.float32, device=qrg.device)

def _ref_tree_split8(qrg: torch.Tensor, kv_cache: torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor,
                     q_scale: torch.Tensor, rel_scale: torch.Tensor, rel_proj: torch.Tensor,
                     pos: torch.Tensor, tree_depths: torch.Tensor, tree_masks: torch.Tensor,
                     lyr_slot: int, cap: int, window: int) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty((6, 24, 8, 128), dtype=torch.float32, device=qrg.device), torch.empty((6, 24, 8, 2), dtype=torch.float32, device=qrg.device)

def _ref_attn_ep_tree(attn_out: torch.Tensor, hidden: torch.Tensor, state: torch.Tensor, taps: torch.Tensor,
                      tree_taps: torch.Tensor, reset_res: int) -> torch.Tensor:
    return torch.empty((6, 2304), dtype=torch.float32, device=attn_out.device)

def _ref_moe_ep_tree(down: torch.Tensor, weights: torch.Tensor, res_in: torch.Tensor, state: torch.Tensor,
                     taps: torch.Tensor, tree_taps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty((6, 2304), dtype=torch.float16, device=down.device), torch.empty((6, 2304), dtype=torch.float16, device=down.device)

def _ref_q8_lin_m6(x: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, n_out: int, k_in: int) -> torch.Tensor:
    return torch.empty((6, n_out), dtype=torch.float16, device=x.device)

def _ref_q8_head_m6(x: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, n_out: int, k_in: int) -> torch.Tensor:
    return torch.empty((6, n_out), dtype=torch.float32, device=x.device)

def _ref_df2_head_m5(x: torch.Tensor, w_q: torch.Tensor, sc: torch.Tensor, bi: torch.Tensor, N_out: int) -> tuple[torch.Tensor, torch.Tensor]:
    nb = (N_out + 255) // 256
    return torch.empty((5, nb, 16), dtype=torch.float32, device=x.device), torch.empty((5, nb, 16), dtype=torch.int32, device=x.device)

def _ref_df2_top16_m5(part_val: torch.Tensor, part_idx: torch.Tensor, n_total: int) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty((5, 16), dtype=torch.float32, device=part_val.device), torch.empty((5, 16), dtype=torch.int32, device=part_val.device)

def _ref_df2_tree_markov5(h_sel: torch.Tensor, pred_cb: torch.Tensor, succ_cb: torch.Tensor,
                          unary: torch.Tensor, cands: torch.Tensor, anchor_id: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty((16,), dtype=torch.float32, device=h_sel.device), torch.empty((4, 16, 16), dtype=torch.float32, device=h_sel.device)


K_KV_SCONV_PREP_PAIR_V49_TREE = TorchMetalKernel(
    "v49_kv_sconv_prep_tree6", ["k_raw", "v_raw", "k_st", "v_st", "k_taps", "v_taps", "tree_taps"], ["k_new", "v_new"],
    KV_SCONV_PREP_PAIR_V49_TREE_MSL, _ref_kv_sconv_tree, MP, V49_HELPER_MSL)
K_DYN_SHORT_CONV_V49_TREE = TorchMetalKernel(
    "v49_dyn_short_conv_tree6", ["x", "state", "static_w", "dyn", "tree_taps"], ["out"],
    DYN_SHORT_CONV_V49_TREE_MSL, _ref_dyn_sconv_tree, MP, V49_HELPER_MSL)
K_REL_ATTN_V49_TREE_SPLIT4 = TorchMetalKernel(
    "v49_rel_attn_tree6_split4",
    ["qrg", "kv_cache", "k_new", "v_new", "q_scale", "rel_scale", "rel_proj", "pos", "tree_depths", "tree_masks", "lyr_slot", "cap", "window"],
    ["partial", "stats"], _make_tree_ext_split_attn_msl(4), _ref_tree_split4, MP, V49_HELPER_MSL)
K_REL_ATTN_V49_TREE_SPLIT8 = TorchMetalKernel(
    "v49_rel_attn_tree6_split8",
    ["qrg", "kv_cache", "k_new", "v_new", "q_scale", "rel_scale", "rel_proj", "pos", "tree_depths", "tree_masks", "lyr_slot", "cap", "window"],
    ["partial", "stats"], _make_tree_ext_split_attn_msl(8), _ref_tree_split8, MP, V49_HELPER_MSL)
K_ATTN_EPILOGUE_V49_TREE = TorchMetalKernel(
    "v49_attn_epilogue_tree6", ["attn_out", "hidden", "state", "taps", "tree_taps", "reset_res"], ["res_out"],
    ATTN_EPILOGUE_V49_TREE_MSL, _ref_attn_ep_tree, MP, V49_HELPER_MSL)
K_MOE_EPILOGUE_V49_TREE = TorchMetalKernel(
    "v49_moe_epilogue_tree6", ["down", "weights", "res_in", "state", "taps", "tree_taps"], ["hid_out", "raw_out"],
    MOE_EPILOGUE_V49_TREE_MSL, _ref_moe_ep_tree, MP, V49_HELPER_MSL)

K_Q8_LIN_V49_M6  = TorchMetalKernel("v49_q8_lin_sram_m6",  ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_sram_v49_m6_msl(False), _ref_q8_lin_m6,  MP, V49_HELPER_MSL)
K_Q8_HEAD_V49_M6 = TorchMetalKernel("v49_q8_head_sram_m6", ["x", "w_q", "scales", "biases", "n_out", "k_in"], ["out"], _make_q8_sram_v49_m6_msl(True),  _ref_q8_head_m6, MP, V49_HELPER_MSL)

K_MSG_DOWN_V49_M6  = TorchMetalKernel("v49_msg_down_m6",  ["inp", "msg", "use_msg", "down_w"], ["out"],   v47._make_msg_down_v47_msl(6),  v47._ref_msg_down,  MP, V49_HELPER_MSL)
K_MSG_UP_P1_V49_M6 = TorchMetalKernel("v49_msg_up_p1_m6", ["inp", "msg", "h", "use_msg", "fg_w"], ["y_tmp"], v47._make_msg_up_p1_v47_msl(6), v47._ref_msg_up_p1, MP, V49_HELPER_MSL)

K_DF2_Q4_HEAD_P1_M5 = TorchMetalKernel("v49_df2_q4_head_p1_m5", ["x", "w_q", "sc", "bi", "N_out"], ["part_val", "part_idx"], DF2_Q4_HEAD_P1_M5_MSL, _ref_df2_head_m5, MP, V49_HELPER_MSL)
K_DF2_TOP16_P2_M5   = TorchMetalKernel("v49_df2_top16_p2_m5",   ["part_val", "part_idx", "n_total"], ["out_val", "out_idx"], df2.DFLASH2_TOP16_P2_MSL, _ref_df2_top16_m5, MP, V49_HELPER_MSL)
K_DF2_TREE_MARKOV_5 = TorchMetalKernel("v49_df2_tree_markov5",  ["h_sel", "pred_cb", "succ_cb", "unary", "cands", "anchor_id"], ["logp0", "logp_mat"], DF2_TREE_MARKOV_5_MSL, _ref_df2_tree_markov5, MP, V49_HELPER_MSL)

ALL_V49_TREE_KERNELS = [
    K_KV_SCONV_PREP_PAIR_V49_TREE, K_DYN_SHORT_CONV_V49_TREE,
    K_REL_ATTN_V49_TREE_SPLIT4, K_REL_ATTN_V49_TREE_SPLIT8,
    K_ATTN_EPILOGUE_V49_TREE, K_MOE_EPILOGUE_V49_TREE,
    K_Q8_LIN_V49_M6, K_Q8_HEAD_V49_M6,
    K_MSG_DOWN_V49_M6, K_MSG_UP_P1_V49_M6,
    K_DF2_Q4_HEAD_P1_M5, K_DF2_TOP16_P2_M5, K_DF2_TREE_MARKOV_5,
]
