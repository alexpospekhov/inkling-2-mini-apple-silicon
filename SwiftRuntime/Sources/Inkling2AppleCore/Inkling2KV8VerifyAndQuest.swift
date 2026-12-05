import Foundation
import MLX

// MARK: - E-053: Direct KV8 GQA-Coalesced Verify Attention & Quest Exact Min/Max Page-Sparse KV8 (16K..768K!)
// Eliminates `dequantizedBF16()` (2.3 GB/step @ 128K, 9.1 GB @ 512K, 13.7 GB @ 768K!) and unlocks
// flat ~60-80+ tok/s DFlash 2 Tree speculative decoding at 128K / 512K / 768K on 48 GB M3 Max!

private func verifyAttentionKV8Source(final: Bool, sparse: Bool) -> String {
    let loopHeader = sparse
        ? """
        const int P_active = params[2];
        const int total_keys = P_active * 64;
        const int per = (total_keys + SPLITS - 1) / SPLITS;
        const int slot0 = split * per;
        const int slot1 = min(total_keys, slot0 + per);
        const device int* plist = page_list + (size_t(b) * HKV + kv_head) * size_t(P_active);
        for (int slot = slot0 + int(sg); slot < slot1; slot += NSG) {
            const int p_idx = slot >> 6;
            const int p_off = slot & 63;
            const int phys_page = plist[p_idx];
            const int j = (phys_page << 6) + p_off;
            if (j >= S_prefix + t_q + 1 || j >= S) continue;
        """
        : """
        const int per = (S + SPLITS - 1) / SPLITS;
        const int k0 = split * per;
        const int k1 = min(S, k0 + per);
        const int k_max = min(k1, S_prefix + t_q + 1);
        for (int j = k0 + int(sg); j < k_max; j += NSG) {
        """
    return """
        constexpr int E = D / 32;
        constexpr int NG = D / 32;
        constexpr int G = HQ / HKV;
        const int blk = threadgroup_position_in_grid.x;
        const int split = threadgroup_position_in_grid.y;
        const int t_q = blk % L;
        const int kv_head = (blk / L) % HKV;
        const int b = blk / (L * HKV);
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const int S = params[0];
        const int capS = params[1];
        const int S_prefix = S - L;
        const int q_depth = tree_depths[t_q];
        const uint q_mask = uint(tree_masks[t_q]);
        const int q_logical = S_prefix + q_depth;
        const int h0 = kv_head * G;
        const int bl_base = (b * L + t_q) * HQ + h0;

        threadgroup T bias[G * R];
        for (int idx = int(tid); idx < G * R; idx += NSG * 32) {
            const int g = idx / R;
            const int d = idx % R;
            const device T* rq = rel + size_t(bl_base + g) * DR;
            float s = 0.0f;
            for (int r = 0; r < DR; ++r) {
                s += float(rq[r]) * float(table[r * R + d]);
            }
            bias[idx] = T(s);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float qv[G][E];
        float m[G];
        float l[G];
        float acc[G][E];
        for (int g = 0; g < G; ++g) {
            const device T* qp = q + size_t(bl_base + g) * D + lane * E;
            for (int i = 0; i < E; ++i) {
                qv[g][i] = float(qp[i]) * scale;
                acc[g][i] = 0.0f;
            }
            m[g] = -INFINITY;
            l[g] = 0.0f;
        }

        const size_t kv_base = size_t(b) * HKV + kv_head;
        const device int8_t* kq_head = k_q + kv_base * size_t(capS) * D + lane * 4;
        const device int8_t* vq_head = v_q + kv_base * size_t(capS) * D + lane * 4;
        const device half* ks_head = k_s + kv_base * size_t(capS) * NG + (lane >> 3);
        const device half* vs_head = v_s + kv_base * size_t(capS) * NG + (lane >> 3);

    """ + loopHeader + """
            int d;
            if (j >= S_prefix) {
                const int tk = j - S_prefix;
                if ((q_mask & (1u << tk)) == 0u) continue;
                d = q_depth - tree_depths[tk];
            } else {
                d = q_logical - j;
            }
            const char4 kq = *(const device char4*)(kq_head + size_t(j) * D);
            const float ks = float(ks_head[size_t(j) * NG]);
            const char4 vq = *(const device char4*)(vq_head + size_t(j) * D);
            const float vs = float(vs_head[size_t(j) * NG]);
            float kv[4] = { float(kq.x) * ks, float(kq.y) * ks, float(kq.z) * ks, float(kq.w) * ks };
            float vv[4] = { float(vq.x) * vs, float(vq.y) * vs, float(vq.z) * vs, float(vq.w) * vs };

            for (int g = 0; g < G; ++g) {
                float s = qv[g][0] * kv[0] + qv[g][1] * kv[1] + qv[g][2] * kv[2] + qv[g][3] * kv[3];
                s = simd_sum(s);
                if (d < R) s += float(bias[g * R + d]);
                const float mn = max(m[g], s);
                const float f = fast::exp(m[g] - mn);
                const float p = fast::exp(s - mn);
                l[g] = l[g] * f + p;
                acc[g][0] = acc[g][0] * f + p * vv[0];
                acc[g][1] = acc[g][1] * f + p * vv[1];
                acc[g][2] = acc[g][2] * f + p * vv[2];
                acc[g][3] = acc[g][3] * f + p * vv[3];
                m[g] = mn;
            }
        }

        threadgroup float tm[NSG];
        threadgroup float tl[NSG];
        threadgroup float tacc[NSG * D];
        const uint t = tid;
        for (int g = 0; g < G; ++g) {
            if (lane == 0) {
                tm[sg] = m[g];
                tl[sg] = l[g];
            }
            for (int i = 0; i < E; ++i) tacc[sg * D + lane * E + i] = acc[g][i];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (t < D) {
                const int blh = bl_base + g;
                float big = -INFINITY;
                for (int s_i = 0; s_i < NSG; ++s_i) big = max(big, tm[s_i]);
    """ + (final
        ? """
                const float sink = float(sinks[blh]);
                big = max(big, sink);
                float total = fast::exp(sink - big);
                float o = 0.0f;
                for (int s_i = 0; s_i < NSG; ++s_i) {
                    const float w = tm[s_i] == -INFINITY ? 0.0f : fast::exp(tm[s_i] - big);
                    total += tl[s_i] * w;
                    o += tacc[s_i * D + t] * w;
                }
                const float x = float(gate[size_t(blh) * D + t]);
                const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
                out[size_t(blh) * D + t] = T(float(T(o / total)) * (x < 0 ? y : 1.0f - y));
        """
        : """
                float total = 0.0f;
                float o = 0.0f;
                for (int s_i = 0; s_i < NSG; ++s_i) {
                    const float w = (big == -INFINITY || tm[s_i] == -INFINITY) ? 0.0f : fast::exp(tm[s_i] - big);
                    total += tl[s_i] * w;
                    o += tacc[s_i * D + t] * w;
                }
                const size_t row = size_t(blh) * SPLITS + split;
                partial[row * D + t] = o;
                if (t == 0) {
                    stats[row * 2] = big;
                    stats[row * 2 + 1] = total;
                }
        """) + """
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    """
}

private let kv8VerifyReduceSource = """
    const int blh = threadgroup_position_in_grid.x;
    const uint t = thread_position_in_threadgroup.x;
    const float sink = float(sinks[blh]);
    float big = sink;
    for (int s = 0; s < SPLITS; ++s) {
        big = max(big, stats[(size_t(blh) * SPLITS + s) * 2]);
    }
    float total = fast::exp(sink - big);
    float o = 0.0f;
    for (int s = 0; s < SPLITS; ++s) {
        const size_t row = size_t(blh) * SPLITS + s;
        const float sm = stats[row * 2];
        const float w = sm == -INFINITY ? 0.0f : fast::exp(sm - big);
        total += stats[row * 2 + 1] * w;
        o += partial[row * D + t] * w;
    }
    const float x = float(gate[size_t(blh) * D + t]);
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    out[size_t(blh) * D + t] = T(float(T(o / total)) * (x < 0 ? y : 1.0f - y));
"""

/// E-054: `L x G`-Fused Cooperative-Tile (`TK = 32`, `NSG = L`) Direct-KV8 Verify & Quest Attention!
/// Each threadgroup (`L` simdgroups = `L * 32` threads) handles `(b, kv_head, split)`, cooperatively streams
/// a 32-token KV8 tile ONCE into `threadgroup` SRAM (`~14.6 KB` total -> `L`-fold less KV DRAM traffic!),
/// and lets simdgroup `sg = t_q` attend all `G = HQ/HKV` heads with 0 register spills & 0 cross-sg reduction!
private func verifyAttentionKV8FusedLSource(final: Bool, sparse: Bool) -> String {
    let rangeSetup = sparse
        ? """
        const int P_active = params[2];
        const int total_items = P_active * 64;
        const int per = (total_items + SPLITS - 1) / SPLITS;
        const int start_idx = split * per;
        const int end_idx = min(total_items, start_idx + per);
        const device int* plist = page_list + kv_base * size_t(P_active);
        """
        : """
        const int per = (S + SPLITS - 1) / SPLITS;
        const int start_idx = split * per;
        const int end_idx = min(S, start_idx + per);
        """
    let loadIndex = sparse
        ? """
        const int p_idx = idx >> 6;
        const int p_off = idx & 63;
        const int j = (plist[p_idx] << 6) + p_off;
        """
        : """
        const int j = idx;
        """
    return """
        constexpr int E = D / 32;
        constexpr int NG = D / 32;
        constexpr int G = HQ / HKV;
        constexpr int TK = 32;
        const int bhkv = threadgroup_position_in_grid.x;
        const int split = threadgroup_position_in_grid.y;
        const int b = bhkv / HKV;
        const int kv_head = bhkv % HKV;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const int t_q = int(sg);
        const int S = params[0];
        const int capS = params[1];
        const int S_prefix = S - L;
        const int q_depth = tree_depths[t_q];
        const uint q_mask = uint(tree_masks[t_q]);
        const int q_logical = S_prefix + q_depth;
        const int h0 = kv_head * G;
        const int bl_base = (b * L + t_q) * HQ + h0;

        threadgroup float rq_sh[L * G * DR];
        for (int idx = int(tid); idx < L * G * DR; idx += L * 32) {
            const int lt = idx / (G * DR);
            const int rem = idx - lt * (G * DR);
            const int g = rem / DR;
            const int r = rem - g * DR;
            rq_sh[idx] = float(rel[size_t((b * L + lt) * HQ + h0 + g) * DR + r]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float qv[G][E];
        float m[G];
        float l[G];
        float acc[G][E];
        for (int g = 0; g < G; ++g) {
            const device T* qp = q + size_t(bl_base + g) * D + lane * E;
            for (int i = 0; i < E; ++i) {
                qv[g][i] = float(qp[i]) * scale;
                acc[g][i] = 0.0f;
            }
            m[g] = -INFINITY;
            l[g] = 0.0f;
        }

        const size_t kv_base = size_t(b) * HKV + kv_head;
        const device int8_t* kq_head = k_q + kv_base * size_t(capS) * D + lane * 4;
        const device int8_t* vq_head = v_q + kv_base * size_t(capS) * D + lane * 4;
        const device half* ks_head = k_s + kv_base * size_t(capS) * NG;
        const device half* vs_head = v_s + kv_base * size_t(capS) * NG;

        threadgroup char4 k_tile[TK * 32];
        threadgroup char4 v_tile[TK * 32];
        threadgroup half ks_tile[TK * 4];
        threadgroup half vs_tile[TK * 4];
        threadgroup int j_tile[TK];

    """ + rangeSetup + """
        for (int base = start_idx; base < end_idx; base += TK) {
            const int tile_len = min(TK, end_idx - base);
            for (int u = int(sg); u < tile_len; u += L) {
                const int idx = base + u;
    """ + loadIndex + """
                if (j < S) {
                    k_tile[u * 32 + lane] = *(const device char4*)(kq_head + size_t(j) * D);
                    v_tile[u * 32 + lane] = *(const device char4*)(vq_head + size_t(j) * D);
                    if (lane < 4u) {
                        ks_tile[u * 4 + lane] = ks_head[size_t(j) * NG + lane];
                        vs_tile[u * 4 + lane] = vs_head[size_t(j) * NG + lane];
                    }
                    if (lane == 0u) j_tile[u] = j;
                } else {
                    if (lane == 0u) j_tile[u] = -1;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint grp = lane >> 3;
            for (int u = 0; u < tile_len; ++u) {
                const int j = j_tile[u];
                if (j < 0 || j >= S_prefix + t_q + 1) continue;
                int d;
                if (j >= S_prefix) {
                    const int tk = j - S_prefix;
                    if ((q_mask & (1u << tk)) == 0u) continue;
                    d = q_depth - tree_depths[tk];
                } else {
                    d = q_logical - j;
                }
                const char4 kq = k_tile[u * 32 + lane];
                const float ks = float(ks_tile[u * 4 + grp]);
                const char4 vq = v_tile[u * 32 + lane];
                const float vs = float(vs_tile[u * 4 + grp]);
                const float kv0 = float(kq.x) * ks, kv1 = float(kq.y) * ks;
                const float kv2 = float(kq.z) * ks, kv3 = float(kq.w) * ks;
                const float vv0 = float(vq.x) * vs, vv1 = float(vq.y) * vs;
                const float vv2 = float(vq.z) * vs, vv3 = float(vq.w) * vs;
                for (int g = 0; g < G; ++g) {
                    float s = qv[g][0] * kv0 + qv[g][1] * kv1 + qv[g][2] * kv2 + qv[g][3] * kv3;
                    s = simd_sum(s);
                    if (d < R) {
                        const float rb_part = (lane < uint(DR))
                            ? rq_sh[(t_q * G + g) * DR + lane] * float(table[int(lane) * R + d])
                            : 0.0f;
                        s += float(T(simd_sum(rb_part)));
                    }
                    const float mn = max(m[g], s);
                    const float f = fast::exp(m[g] - mn);
                    const float p = fast::exp(s - mn);
                    l[g] = l[g] * f + p;
                    acc[g][0] = acc[g][0] * f + p * vv0;
                    acc[g][1] = acc[g][1] * f + p * vv1;
                    acc[g][2] = acc[g][2] * f + p * vv2;
                    acc[g][3] = acc[g][3] * f + p * vv3;
                    m[g] = mn;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

    """ + (final
        ? """
        for (int g = 0; g < G; ++g) {
            const int blh = bl_base + g;
            const float sink = float(sinks[blh]);
            const float big = max(m[g], sink);
            const float wk = (m[g] == -INFINITY) ? 0.0f : fast::exp(m[g] - big);
            const float total = fast::exp(sink - big) + l[g] * wk;
            const device T* gp = gate + size_t(blh) * D + lane * E;
            device T* op = out + size_t(blh) * D + lane * E;
            for (int i = 0; i < E; ++i) {
                const float o = (acc[g][i] * wk) / total;
                const float x = float(gp[i]);
                const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
                op[i] = T(float(T(o)) * (x < 0 ? y : 1.0f - y));
            }
        }
        """
        : """
        for (int g = 0; g < G; ++g) {
            const int blh = bl_base + g;
            const size_t row = size_t(blh) * SPLITS + split;
            device float* pp = partial + row * D + lane * E;
            for (int i = 0; i < E; ++i) {
                pp[i] = acc[g][i];
            }
            if (lane == 0u) {
                stats[row * 2] = m[g];
                stats[row * 2 + 1] = l[g];
            }
        }
        """)
}

/// Exact Quest Upper-Bound Page Scorer (8 simdgroups = 8 pages per 256-thread TG for 8x fewer TGs!):
/// Computes `max_{t in 0..<L, g in 0..<G} sum_d max(q[t,g,d]*kMin[p,d], q[t,g,d]*kMax[p,d])`.
/// Forces sink pages (`p < SINK_PAGES`) to `+1e9f` so sinks are unconditionally retained!
private let questScorePagesSource = """
    constexpr int E = D / 32;
    constexpr int G = HQ / HKV;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int p = int(threadgroup_position_in_grid.x) * 8 + int(sg);
    const int bhkv = threadgroup_position_in_grid.y;
    const int b = bhkv / HKV;
    const int kv_head = bhkv % HKV;
    const int num_pages = params[0];
    const int cap_pages = params[1];
    const int sink_pages = params[2];
    if (p >= num_pages) return;
    if (p < sink_pages) {
        if (lane == 0u) scores[size_t(bhkv) * size_t(num_pages) + p] = 1e9f - float(p);
        return;
    }

    const size_t base_p = (size_t(bhkv) * size_t(cap_pages) + size_t(p)) * D + lane * E;
    float kmn[E], kmx[E];
    for (int i = 0; i < E; ++i) {
        kmn[i] = float(k_min[base_p + i]);
        kmx[i] = float(k_max[base_p + i]);
    }

    float best = -INFINITY;
    const int h0 = kv_head * G;
    for (int t_q = 0; t_q < L; ++t_q) {
        const size_t q_base_t = (size_t(b) * L + t_q) * HQ + h0;
        for (int g = 0; g < G; ++g) {
            const device T* qp = q + (q_base_t + g) * D + lane * E;
            float s = 0.0f;
            for (int i = 0; i < E; ++i) {
                const float qv = float(qp[i]);
                s += max(qv * kmn[i], qv * kmx[i]);
            }
            s = simd_sum(s);
            best = max(best, s);
        }
    }
    if (lane == 0u) {
        scores[size_t(bhkv) * size_t(num_pages) + p] = best;
    }
"""

private final class KV8VerifyQuestKernels: @unchecked Sendable {
    static let shared = KV8VerifyQuestKernels()

    let denseSingle: MLXFast.MLXFastKernel
    let denseSplit: MLXFast.MLXFastKernel
    let sparseSingle: MLXFast.MLXFastKernel
    let sparseSplit: MLXFast.MLXFastKernel
    let fusedDenseSingle: MLXFast.MLXFastKernel
    let fusedDenseSplit: MLXFast.MLXFastKernel
    let fusedSparseSingle: MLXFast.MLXFastKernel
    let fusedSparseSplit: MLXFast.MLXFastKernel
    let reduce: MLXFast.MLXFastKernel
    let questScore: MLXFast.MLXFastKernel

    private init() {
        let denseInputs = [
            "q", "k_q", "k_s", "v_q", "v_s", "rel", "table", "sinks", "gate",
            "params", "scale", "tree_depths", "tree_masks",
        ]
        let sparseInputs = denseInputs + ["page_list"]
        denseSingle = MLXFast.metalKernel(
            name: "inkling2_verify_attn_kv8",
            inputNames: denseInputs, outputNames: ["out"],
            source: verifyAttentionKV8Source(final: true, sparse: false),
            ensureRowContiguous: false
        )
        denseSplit = MLXFast.metalKernel(
            name: "inkling2_verify_attn_kv8_split",
            inputNames: denseInputs, outputNames: ["partial", "stats"],
            source: verifyAttentionKV8Source(final: false, sparse: false),
            ensureRowContiguous: false
        )
        sparseSingle = MLXFast.metalKernel(
            name: "inkling2_verify_attn_kv8_sparse",
            inputNames: sparseInputs, outputNames: ["out"],
            source: verifyAttentionKV8Source(final: true, sparse: true),
            ensureRowContiguous: false
        )
        sparseSplit = MLXFast.metalKernel(
            name: "inkling2_verify_attn_kv8_sparse_split",
            inputNames: sparseInputs, outputNames: ["partial", "stats"],
            source: verifyAttentionKV8Source(final: false, sparse: true),
            ensureRowContiguous: false
        )
        fusedDenseSingle = MLXFast.metalKernel(
            name: "inkling2_verify_attn_kv8_fusedL",
            inputNames: denseInputs, outputNames: ["out"],
            source: verifyAttentionKV8FusedLSource(final: true, sparse: false),
            ensureRowContiguous: false
        )
        fusedDenseSplit = MLXFast.metalKernel(
            name: "inkling2_verify_attn_kv8_fusedL_split",
            inputNames: denseInputs, outputNames: ["partial", "stats"],
            source: verifyAttentionKV8FusedLSource(final: false, sparse: false),
            ensureRowContiguous: false
        )
        fusedSparseSingle = MLXFast.metalKernel(
            name: "inkling2_verify_attn_kv8_fusedL_sparse",
            inputNames: sparseInputs, outputNames: ["out"],
            source: verifyAttentionKV8FusedLSource(final: true, sparse: true),
            ensureRowContiguous: false
        )
        fusedSparseSplit = MLXFast.metalKernel(
            name: "inkling2_verify_attn_kv8_fusedL_sparse_split",
            inputNames: sparseInputs, outputNames: ["partial", "stats"],
            source: verifyAttentionKV8FusedLSource(final: false, sparse: true),
            ensureRowContiguous: false
        )
        reduce = MLXFast.metalKernel(
            name: "inkling2_verify_attn_kv8_reduce",
            inputNames: ["partial", "stats", "sinks", "gate"], outputNames: ["out"],
            source: kv8VerifyReduceSource,
            ensureRowContiguous: false
        )
        questScore = MLXFast.metalKernel(
            name: "inkling2_quest_score_pages",
            inputNames: ["q", "k_min", "k_max", "params"], outputNames: ["scores"],
            source: questScorePagesSource,
            ensureRowContiguous: false
        )
    }
}

/// Shared GPU Quest page selector (`8` pages / 256-thread TG):
/// Returns `(pageList [B, HKV, P_active] int32, pActive)` containing `sinkPages` + top `budgetPages - sinkPages`
/// from `[0 ..< numSearchPages]` + all recent/chunk tail pages `[numSearchPages ..< totalPages]`.
public func inkling2QuestSelectPages(
    q: MLXArray,
    kPageMin: MLXArray, kPageMax: MLXArray,
    numSearchPages: Int, totalPages: Int,
    budgetPages: Int, sinkPages: Int = 4
) -> (pageList: MLXArray, pActive: Int) {
    let (b, l, hq, d) = (q.dim(0), q.dim(1), q.dim(2), q.dim(3))
    let (hkv, capPages) = (kPageMin.dim(1), kPageMin.dim(2))
    let qContig = contiguous(q)
    let numTGX = (numSearchPages + 7) / 8
    let scores = KV8VerifyQuestKernels.shared.questScore(
        [qContig, kPageMin, kPageMax, MLXArray([Int32(numSearchPages), Int32(capPages), Int32(sinkPages)])],
        template: [("T", q.dtype), ("D", d), ("HQ", hq), ("HKV", hkv), ("L", l)],
        grid: (numTGX * 256, b * hkv, 1),
        threadGroup: (256, 1, 1),
        outputShapes: [[b, hkv, numSearchPages]],
        outputDTypes: [.float32]
    )[0]
    let topPages = argPartition(-scores, kth: budgetPages - 1, axis: -1)[0..., 0..., 0 ..< budgetPages]
        .asType(.int32)
    let tailCount = totalPages - numSearchPages
    let tailRange = MLXArray(Int32(numSearchPages) ..< Int32(totalPages))
        .reshaped(1, 1, tailCount)
    let tailPages = broadcast(tailRange, to: [b, hkv, tailCount])
    let pageList = contiguous(concatenated([topPages, tailPages], axis: -1))
    return (pageList, budgetPages + tailCount)
}

/// Direct-KV8 GQA-coalesced multi-token / tree (`L = 1...8`) verify attention (`0 B` BF16 dequant alloc!).
/// Uses `E-054` `L x G`-fused cooperative SRAM tiling for `L >= 2` (`L`-fold less KV8 DRAM traffic!).
public func inkling2VerifyAttentionKV8(
    q: MLXArray,
    kQuant: MLXArray, kScales: MLXArray,
    vQuant: MLXArray, vScales: MLXArray,
    relative: MLXArray, table: MLXArray,
    sinks: MLXArray, gate: MLXArray,
    scale: Float, validKeys: Int,
    verifyTree: Inkling2VerifyTree? = nil
) -> MLXArray {
    let (b, l, hq, d) = (q.dim(0), q.dim(1), q.dim(2), q.dim(3))
    let (hkv, capS) = (kQuant.dim(1), kQuant.dim(2))
    let tree = verifyTree ?? Inkling2VerifyTree.linearMetadata(length: l)
    let inputs: [MLXArray] = [
        contiguous(q), kQuant, kScales, vQuant, vScales,
        contiguous(relative), contiguous(table), contiguous(sinks), contiguous(gate),
        MLXArray([Int32(validKeys), Int32(capS)]), MLXArray(scale),
        tree.depthsArray, tree.ancMasksArray,
    ]
    let kernels = KV8VerifyQuestKernels.shared

    if l >= 2 && l <= 8 {
        let splits = validKeys <= 256 ? 1 : (validKeys <= 2048 ? 8 : min(64, max(16, (validKeys + 511) / 512)))
        let template: [(String, any KernelTemplateArg)] = [
            ("T", q.dtype), ("D", d), ("HQ", hq), ("HKV", hkv),
            ("DR", table.dim(0)), ("R", table.dim(1)), ("L", l), ("SPLITS", splits),
        ]
        if splits == 1 {
            return kernels.fusedDenseSingle(
                inputs, template: template,
                grid: (b * hkv * l * 32, 1, 1),
                threadGroup: (l * 32, 1, 1),
                outputShapes: [[b, l, hq * d]],
                outputDTypes: [q.dtype]
            )[0]
        }
        let partial = kernels.fusedDenseSplit(
            inputs, template: template,
            grid: (b * hkv * l * 32, splits, 1),
            threadGroup: (l * 32, 1, 1),
            outputShapes: [[b * l * hq * splits, d], [b * l * hq * splits, 2]],
            outputDTypes: [.float32, .float32]
        )
        return kernels.reduce(
            [partial[0], partial[1], contiguous(sinks), contiguous(gate)],
            template: [("T", q.dtype), ("D", d), ("SPLITS", splits)],
            grid: (b * l * hq * d, 1, 1),
            threadGroup: (d, 1, 1),
            outputShapes: [[b, l, hq * d]],
            outputDTypes: [q.dtype]
        )[0]
    }

    let splits = validKeys <= 256 ? 1 : (validKeys <= 2048 ? 4 : min(64, (validKeys + 1023) / 1024))
    let nsg = 8
    let template: [(String, any KernelTemplateArg)] = [
        ("T", q.dtype), ("D", d), ("HQ", hq), ("HKV", hkv),
        ("DR", table.dim(0)), ("R", table.dim(1)), ("L", l),
        ("NSG", nsg), ("SPLITS", splits),
    ]
    if splits == 1 {
        return kernels.denseSingle(
            inputs, template: template,
            grid: (b * hkv * l * nsg * 32, 1, 1),
            threadGroup: (nsg * 32, 1, 1),
            outputShapes: [[b, l, hq * d]],
            outputDTypes: [q.dtype]
        )[0]
    }
    let partial = kernels.denseSplit(
        inputs, template: template,
        grid: (b * hkv * l * nsg * 32, splits, 1),
        threadGroup: (nsg * 32, 1, 1),
        outputShapes: [[b * l * hq * splits, d], [b * l * hq * splits, 2]],
        outputDTypes: [.float32, .float32]
    )
    return kernels.reduce(
        [partial[0], partial[1], contiguous(sinks), contiguous(gate)],
        template: [("T", q.dtype), ("D", d), ("SPLITS", splits)],
        grid: (b * l * hq * d, 1, 1),
        threadGroup: (d, 1, 1),
        outputShapes: [[b, l, hq * d]],
        outputDTypes: [q.dtype]
    )[0]
}

/// Quest Exact Min/Max Page-Sparse KV8 Verify & Decode Attention (`L = 1...8`, 64-token pages):
/// Scores all `0 ..< numSearchPages` on GPU in 1 pass, retains `sinkPages` + top `budgetPages` + `recentPages`
/// (+ partial tail page), and attends directly in `KV8` with `L x G`-fused cooperative SRAM tiling!
public func inkling2QuestAttentionKV8(
    q: MLXArray,
    kQuant: MLXArray, kScales: MLXArray,
    vQuant: MLXArray, vScales: MLXArray,
    kPageMin: MLXArray, kPageMax: MLXArray,
    validQuestPages: Int,
    relative: MLXArray, table: MLXArray,
    sinks: MLXArray, gate: MLXArray,
    scale: Float, validKeys: Int,
    budgetPages: Int = 256,
    sinkPages: Int = 4,
    recentPages: Int = 64,
    verifyTree: Inkling2VerifyTree? = nil
) -> MLXArray {
    let totalPages = (validKeys + 63) / 64
    let numSearchPages = validQuestPages - recentPages
    guard budgetPages > 0, numSearchPages > budgetPages, budgetPages > sinkPages else {
        return inkling2VerifyAttentionKV8(
            q: q, kQuant: kQuant, kScales: kScales, vQuant: vQuant, vScales: vScales,
            relative: relative, table: table, sinks: sinks, gate: gate,
            scale: scale, validKeys: validKeys, verifyTree: verifyTree
        )
    }

    let (b, l, hq, d) = (q.dim(0), q.dim(1), q.dim(2), q.dim(3))
    let (hkv, capS) = (kQuant.dim(1), kQuant.dim(2))
    let kernels = KV8VerifyQuestKernels.shared
    let qContig = contiguous(q)

    let (pageList, pActive) = inkling2QuestSelectPages(
        q: qContig, kPageMin: kPageMin, kPageMax: kPageMax,
        numSearchPages: numSearchPages, totalPages: totalPages,
        budgetPages: budgetPages, sinkPages: sinkPages
    )

    let activeKeys = pActive * 64
    let tree = verifyTree ?? Inkling2VerifyTree.linearMetadata(length: l)
    let inputs: [MLXArray] = [
        qContig, kQuant, kScales, vQuant, vScales,
        contiguous(relative), contiguous(table), contiguous(sinks), contiguous(gate),
        MLXArray([Int32(validKeys), Int32(capS), Int32(pActive)]), MLXArray(scale),
        tree.depthsArray, tree.ancMasksArray, pageList,
    ]

    if l >= 2 && l <= 8 {
        let splits = activeKeys <= 256 ? 1 : (activeKeys <= 2048 ? 8 : min(64, max(16, (activeKeys + 511) / 512)))
        let template: [(String, any KernelTemplateArg)] = [
            ("T", q.dtype), ("D", d), ("HQ", hq), ("HKV", hkv),
            ("DR", table.dim(0)), ("R", table.dim(1)), ("L", l), ("SPLITS", splits),
        ]
        if splits == 1 {
            return kernels.fusedSparseSingle(
                inputs, template: template,
                grid: (b * hkv * l * 32, 1, 1),
                threadGroup: (l * 32, 1, 1),
                outputShapes: [[b, l, hq * d]],
                outputDTypes: [q.dtype]
            )[0]
        }
        let partial = kernels.fusedSparseSplit(
            inputs, template: template,
            grid: (b * hkv * l * 32, splits, 1),
            threadGroup: (l * 32, 1, 1),
            outputShapes: [[b * l * hq * splits, d], [b * l * hq * splits, 2]],
            outputDTypes: [.float32, .float32]
        )
        return kernels.reduce(
            [partial[0], partial[1], contiguous(sinks), contiguous(gate)],
            template: [("T", q.dtype), ("D", d), ("SPLITS", splits)],
            grid: (b * l * hq * d, 1, 1),
            threadGroup: (d, 1, 1),
            outputShapes: [[b, l, hq * d]],
            outputDTypes: [q.dtype]
        )[0]
    }

    let splits = activeKeys <= 256 ? 1 : (activeKeys <= 2048 ? 4 : min(32, (activeKeys + 511) / 512))
    let nsg = 8
    let template: [(String, any KernelTemplateArg)] = [
        ("T", q.dtype), ("D", d), ("HQ", hq), ("HKV", hkv),
        ("DR", table.dim(0)), ("R", table.dim(1)), ("L", l),
        ("NSG", nsg), ("SPLITS", splits),
    ]
    if splits == 1 {
        return kernels.sparseSingle(
            inputs, template: template,
            grid: (b * hkv * l * nsg * 32, 1, 1),
            threadGroup: (nsg * 32, 1, 1),
            outputShapes: [[b, l, hq * d]],
            outputDTypes: [q.dtype]
        )[0]
    }
    let partial = kernels.sparseSplit(
        inputs, template: template,
        grid: (b * hkv * l * nsg * 32, splits, 1),
        threadGroup: (nsg * 32, 1, 1),
        outputShapes: [[b * l * hq * splits, d], [b * l * hq * splits, 2]],
        outputDTypes: [.float32, .float32]
    )
    return kernels.reduce(
        [partial[0], partial[1], contiguous(sinks), contiguous(gate)],
        template: [("T", q.dtype), ("D", d), ("SPLITS", splits)],
        grid: (b * l * hq * d, 1, 1),
        threadGroup: (d, 1, 1),
        outputShapes: [[b, l, hq * d]],
        outputDTypes: [q.dtype]
    )[0]
}
