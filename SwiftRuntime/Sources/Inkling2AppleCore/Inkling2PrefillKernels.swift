import Foundation
import MLX

// MARK: - Kernel 10: Direct KV8 (`int8` + group-32 FP16 scales) Flash Relative Prefill Attention
// Dense (`O(S^2)`) & E-054 Quest Block-Sparse (`O(S)`, constant active pages up to 768K–1M!).

private func makeRelativeAttentionKV8Source(sparse: Bool) -> String {
    let loopOpen = sparse
        ? """
        const int P_active = sizes[3];
        const device int* plist = page_list + kv_base * size_t(P_active);
        for (int pi = 0; pi < P_active; ++pi) {
            const int page_base = plist[pi] << 6;
            if (page_base > last_diag) continue;
            for (int sub = 0; sub < 4; ++sub) {
                const int k0 = page_base + (sub << 4);
                if (k0 > last_diag) break;
        """
        : """
        for (int k0 = 0; k0 <= last_diag; k0 += BK) {
        """
    let loopClose = sparse ? "            }\n        }" : "        }"
    return """
        constexpr float LOG2E = 1.4426950408889634f;
        constexpr int BK = 16;
        constexpr int LDK = BK + 8;
        constexpr int LDV = D + 8;
        constexpr int NG = D / 32;
        const int L = sizes[0];
        const int S = sizes[1];
        const int capS = sizes[2];
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const int batch = threadgroup_position_in_grid.z;
        const int head = threadgroup_position_in_grid.y;
        const int kv_head = head / (HQ / HKV);
        const int q0 = threadgroup_position_in_grid.x * BQ;
        const float qscale = scale * LOG2E;

        const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
        const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
        const int row = q0 + int(sg) * 8 + fm;
        const bool row_ok = row < L;
        const int diag = S - L + row;

        threadgroup half Ks[D * LDK];
        threadgroup half Vs[BK * LDV];

        simdgroup_half8x8 q_frag[D / 8];
        for (int db = 0; db < D / 8; ++db) {
            half2 qv = half2(0.0h);
            if (row_ok) {
                const device T* qp = q + batch * q_strides[0] + head * q_strides[1]
                    + row * q_strides[2] + db * 8 + fn;
                qv = half2(float(qp[0]), float(qp[1]));
            }
            q_frag[db].thread_elements()[0] = qv.x;
            q_frag[db].thread_elements()[1] = qv.y;
        }
        simdgroup_float8x8 acc[D / 8];
        for (int db = 0; db < D / 8; ++db) {
            acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        float row_max = row_ok ? float(sinks[(batch * L + row) * HQ + head]) * LOG2E : 0.0f;
        float row_sum = 1.0f;
        const int bias_row = batch * L + (row_ok ? row : 0);
        const device T* bias = rel + (size_t(bias_row) * HQ + head) * R;

        const int last_diag = S - L + min(q0 + BQ, L) - 1;
        const size_t kv_base = size_t(batch) * HKV + kv_head;
        const device int8_t* k_head = k_q + kv_base * size_t(capS) * D;
        const device int8_t* v_head = v_q + kv_base * size_t(capS) * D;
        const device half* ks_head = k_s + kv_base * size_t(capS) * NG;
        const device half* vs_head = v_s + kv_base * size_t(capS) * NG;

    """ + loopOpen + """
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int c = tid; c < BK * (D / 8); c += TG) {
                const int r = c / (D / 8);
                const int col = (c % (D / 8)) * 8;
                const int grp = col >> 5;
                const int key = k0 + r;
                if (key < S) {
                    auto kp = (const device char4*)(k_head + size_t(key) * D + col);
                    auto vp = (const device char4*)(v_head + size_t(key) * D + col);
                    const half ks = ks_head[size_t(key) * NG + grp];
                    const half vs = vs_head[size_t(key) * NG + grp];
                    const char4 ka = kp[0], kb = kp[1];
                    const char4 va = vp[0], vb = vp[1];
                    Ks[(col + 0) * LDK + r] = half(ka[0]) * ks;
                    Ks[(col + 1) * LDK + r] = half(ka[1]) * ks;
                    Ks[(col + 2) * LDK + r] = half(ka[2]) * ks;
                    Ks[(col + 3) * LDK + r] = half(ka[3]) * ks;
                    Ks[(col + 4) * LDK + r] = half(kb[0]) * ks;
                    Ks[(col + 5) * LDK + r] = half(kb[1]) * ks;
                    Ks[(col + 6) * LDK + r] = half(kb[2]) * ks;
                    Ks[(col + 7) * LDK + r] = half(kb[3]) * ks;
                    Vs[r * LDV + col + 0] = half(va[0]) * vs;
                    Vs[r * LDV + col + 1] = half(va[1]) * vs;
                    Vs[r * LDV + col + 2] = half(va[2]) * vs;
                    Vs[r * LDV + col + 3] = half(va[3]) * vs;
                    Vs[r * LDV + col + 4] = half(vb[0]) * vs;
                    Vs[r * LDV + col + 5] = half(vb[1]) * vs;
                    Vs[r * LDV + col + 6] = half(vb[2]) * vs;
                    Vs[r * LDV + col + 7] = half(vb[3]) * vs;
                } else {
                    for (int j = 0; j < 8; ++j) {
                        Ks[(col + j) * LDK + r] = 0.0h;
                        Vs[r * LDV + col + j] = 0.0h;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (q0 + int(sg) * 8 >= L) continue;

            simdgroup_float8x8 scores[BK / 8];
            for (int kb = 0; kb < BK / 8; ++kb) {
                scores[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (int db = 0; db < D / 8; ++db) {
                    simdgroup_half8x8 k_frag;
                    simdgroup_load(k_frag, Ks + db * 8 * LDK + kb * 8, LDK);
                    simdgroup_multiply_accumulate(scores[kb], q_frag[db], k_frag, scores[kb]);
                }
            }
            float tile_max = -INFINITY;
            for (int kb = 0; kb < BK / 8; ++kb) {
                for (int e = 0; e < 2; ++e) {
                    const int key = k0 + kb * 8 + fn + e;
                    const int d = diag - key;
                    const bool visible = row_ok && d >= 0;
                    float s = -INFINITY;
                    if (visible) {
                        s = scores[kb].thread_elements()[e] * qscale;
                        if (d < R) s += float(bias[d]) * LOG2E;
                    }
                    scores[kb].thread_elements()[e] = s;
                    tile_max = max(tile_max, s);
                }
            }
            tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
            tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8));
            const float new_max = max(row_max, tile_max);
            const float factor = fast::exp2(row_max - new_max);
            float tile_sum = 0.0f;
            simdgroup_half8x8 probs[BK / 8];
            for (int kb = 0; kb < BK / 8; ++kb) {
                for (int e = 0; e < 2; ++e) {
                    const float p = fast::exp2(scores[kb].thread_elements()[e] - new_max);
                    probs[kb].thread_elements()[e] = half(p);
                    tile_sum += p;
                }
            }
            tile_sum += simd_shuffle_xor(tile_sum, 1);
            tile_sum += simd_shuffle_xor(tile_sum, 8);
            row_sum = row_sum * factor + tile_sum;
            row_max = new_max;
            for (int db = 0; db < D / 8; ++db) {
                acc[db].thread_elements()[0] *= factor;
                acc[db].thread_elements()[1] *= factor;
                for (int kb = 0; kb < BK / 8; ++kb) {
                    simdgroup_half8x8 v_frag;
                    simdgroup_load(v_frag, Vs + kb * 8 * LDV + db * 8, LDV);
                    simdgroup_multiply_accumulate(acc[db], probs[kb], v_frag, acc[db]);
                }
            }
    """ + loopClose + """
        if (row_ok) {
            device T* op = out + (size_t(batch * L + row) * HQ + head) * D;
            for (int db = 0; db < D / 8; ++db) {
                op[db * 8 + fn] = T(acc[db].thread_elements()[0] / row_sum);
                op[db * 8 + fn + 1] = T(acc[db].thread_elements()[1] / row_sum);
            }
        }
    """
}

// MARK: - Kernels 11 & 12: Coalesced 1-Pass Prefill ShortConv & DynamicShortConv (`L >= 4`)
// Replaces 192 unfused FP32 slice/concat/stack conv ops per prefill chunk with 1 zero-temp Metal pass!

private let prefillShortConvSource = """
    const uint c = thread_position_in_grid.x;
    const uint t = thread_position_in_grid.y;
    const uint b = thread_position_in_grid.z;
    const uint L = uint(dims[0]);
    if (c >= C || t >= L) return;

    const size_t x_base = size_t(b) * L * C + c;
    const size_t st_base = size_t(b) * 3 * C + c;
    const float x3 = float(x[x_base + size_t(t) * C]);
    const float x2 = (t >= 1u) ? float(x[x_base + size_t(t - 1u) * C]) : float(state[st_base + 2u * C]);
    const float x1 = (t >= 2u) ? float(x[x_base + size_t(t - 2u) * C]) : float(state[st_base + size_t(t + 1u) * C]);
    const float x0 = (t >= 3u) ? float(x[x_base + size_t(t - 3u) * C]) : float(state[st_base + size_t(t) * C]);

    const device T* w = weight + size_t(c) * 4u;
    const float a = x0 * float(w[0]) + x1 * float(w[1]) + x2 * float(w[2]) + x3 * float(w[3]);
    const float out_f = float(T(a));
    out[x_base + size_t(t) * C] = T((out_f + x3) / divisor[0]);
"""

private let prefillDynamicShortConvSource = """
    const uint c = thread_position_in_grid.x;
    const uint t = thread_position_in_grid.y;
    const uint b = thread_position_in_grid.z;
    const uint L = uint(dims[0]);
    if (c >= C || t >= L) return;

    const uint head = c / (C / H);
    const size_t x_base = size_t(b) * L * C + c;
    const size_t st_base = size_t(b) * 3 * C + c;
    const float x0 = float(x[x_base + size_t(t) * C]); // lag 0
    const float x1 = (t >= 1u) ? float(x[x_base + size_t(t - 1u) * C]) : float(state[st_base + 2u * C]);
    const float x2 = (t >= 2u) ? float(x[x_base + size_t(t - 2u) * C]) : float(state[st_base + size_t(t + 1u) * C]);
    const float x3 = (t >= 3u) ? float(x[x_base + size_t(t - 3u) * C]) : float(state[st_base + size_t(t) * C]);

    const size_t d_off = (size_t(b * L + t) * H + head) * 4u;
    const float w0 = float(static_w[c]) + float(dyn_w[d_off]);
    const float w1 = float(static_w[C + c]) + float(dyn_w[d_off + 1u]);
    const float w2 = float(static_w[2u * C + c]) + float(dyn_w[d_off + 2u]);
    const float w3 = float(static_w[3u * C + c]) + float(dyn_w[d_off + 3u]);

    const float a = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
    out[x_base + size_t(t) * C] = T((a + x0) / divisor[0]);
"""

private final class ApplePrefillKernels: @unchecked Sendable {
    static let shared = ApplePrefillKernels()

    let relAttnKV8: MLXFast.MLXFastKernel
    let relAttnKV8Sparse: MLXFast.MLXFastKernel
    let shortConv: MLXFast.MLXFastKernel
    let dynShortConv: MLXFast.MLXFastKernel

    private init() {
        relAttnKV8 = MLXFast.metalKernel(
            name: "inkling2_relative_attention_kv8",
            inputNames: ["q", "k_q", "k_s", "v_q", "v_s", "rel", "sinks", "sizes", "scale"],
            outputNames: ["out"],
            source: makeRelativeAttentionKV8Source(sparse: false),
            ensureRowContiguous: false
        )
        relAttnKV8Sparse = MLXFast.metalKernel(
            name: "inkling2_relative_attention_kv8_sparse",
            inputNames: ["q", "k_q", "k_s", "v_q", "v_s", "rel", "sinks", "sizes", "scale", "page_list"],
            outputNames: ["out"],
            source: makeRelativeAttentionKV8Source(sparse: true),
            ensureRowContiguous: false
        )
        shortConv = MLXFast.metalKernel(
            name: "inkling2_prefill_short_conv",
            inputNames: ["x", "state", "weight", "divisor", "dims"],
            outputNames: ["out"],
            source: prefillShortConvSource
        )
        dynShortConv = MLXFast.metalKernel(
            name: "inkling2_prefill_dynamic_short_conv",
            inputNames: ["x", "dyn_w", "static_w", "state", "divisor", "dims"],
            outputNames: ["out"],
            source: prefillDynamicShortConvSource
        )
    }
}

/// Direct KV8 (`int8` + group-32 FP16 scale) Flash Relative Attention for multi-token prefill > `kv8Threshold`.
public func inkling2RelativeAttentionKV8(
    q: MLXArray,
    kQuant: MLXArray,
    kScales: MLXArray,
    vQuant: MLXArray,
    vScales: MLXArray,
    rel: MLXArray,
    sinks: MLXArray,
    scale: Float,
    validKeys: Int
) -> MLXArray {
    let (b, hq, l, d) = (q.dim(0), q.dim(1), q.dim(2), q.dim(3))
    let hkv = kQuant.dim(1)
    let capS = kQuant.dim(2)
    let block = 32
    let threads = 128
    return ApplePrefillKernels.shared.relAttnKV8(
        [
            q, contiguous(kQuant), contiguous(kScales), contiguous(vQuant), contiguous(vScales),
            contiguous(rel), contiguous(sinks.asType(.float32)),
            MLXArray([Int32(l), Int32(validKeys), Int32(capS)]),
            MLXArray(scale),
        ],
        template: [
            ("T", q.dtype), ("D", d), ("HQ", hq), ("HKV", hkv),
            ("R", rel.dim(-1)), ("BQ", block), ("TG", threads),
        ],
        grid: ((l + block - 1) / block * threads, hq, b),
        threadGroup: (threads, 1, 1),
        outputShapes: [[b, l, hq, d]],
        outputDTypes: [q.dtype]
    )[0]
}

/// E-054: Quest Block-Sparse Direct-KV8 Flash Relative Prefill (`O(S)` prefill scaling up to `512K–1M`!).
/// Samples body + dense tail queries from the chunk, selects `sinkPages + top prefillBudget + recentChunkPages`
/// on GPU via `inkling2QuestSelectPages`, and runs the exact `BK=16` `simdgroup_half8x8` Flash inner tile!
public func inkling2RelativeAttentionKV8Sparse(
    q: MLXArray,
    kQuant: MLXArray,
    kScales: MLXArray,
    vQuant: MLXArray,
    vScales: MLXArray,
    kPageMin: MLXArray,
    kPageMax: MLXArray,
    validQuestPages: Int,
    rel: MLXArray,
    sinks: MLXArray,
    scale: Float,
    validKeys: Int,
    budgetPages: Int = 256,
    sinkPages: Int = 4,
    recentPages: Int = 64
) -> MLXArray {
    let (b, hq, l, d) = (q.dim(0), q.dim(1), q.dim(2), q.dim(3))
    let totalPages = (validKeys + 63) / 64
    let recentChunkPages = (l + 63) / 64 + recentPages
    let numSearchPages = validQuestPages - recentChunkPages
    guard budgetPages > sinkPages, numSearchPages > budgetPages else {
        return inkling2RelativeAttentionKV8(
            q: q, kQuant: kQuant, kScales: kScales, vQuant: vQuant, vScales: vScales,
            rel: rel, sinks: sinks, scale: scale, validKeys: validKeys
        )
    }

    // Sample up to 16 representative queries (8 spread across chunk + 8 dense on tail for final question tokens!)
    let qSample: MLXArray
    if l <= 16 {
        qSample = contiguous(q.transposed(0, 2, 1, 3)) // [B, L, HQ, D]
    } else {
        var idxs: [Int32] = []
        idxs.reserveCapacity(16)
        for i in 0 ..< 8 {
            idxs.append(Int32((i * l) / 8))
        }
        for tailOff in [32, 24, 16, 12, 8, 4, 2, 1] {
            idxs.append(Int32(max(0, l - tailOff)))
        }
        qSample = contiguous(q[0..., 0..., MLXArray(idxs), 0...].transposed(0, 2, 1, 3))
    }

    let (pageList, pActive) = inkling2QuestSelectPages(
        q: qSample, kPageMin: kPageMin, kPageMax: kPageMax,
        numSearchPages: numSearchPages, totalPages: totalPages,
        budgetPages: budgetPages, sinkPages: sinkPages
    )

    let hkv = kQuant.dim(1)
    let capS = kQuant.dim(2)
    let block = 32
    let threads = 128
    return ApplePrefillKernels.shared.relAttnKV8Sparse(
        [
            q, kQuant, kScales, vQuant, vScales,
            contiguous(rel), contiguous(sinks.asType(.float32)),
            MLXArray([Int32(l), Int32(validKeys), Int32(capS), Int32(pActive)]),
            MLXArray(scale),
            pageList,
        ],
        template: [
            ("T", q.dtype), ("D", d), ("HQ", hq), ("HKV", hkv),
            ("R", rel.dim(-1)), ("BQ", block), ("TG", threads),
        ],
        grid: ((l + block - 1) / block * threads, hq, b),
        threadGroup: (threads, 1, 1),
        outputShapes: [[b, l, hq, d]],
        outputDTypes: [q.dtype]
    )[0]
}

/// Coalesced 1-pass prefill ShortConv (`kernelSize = 4`, `L >= 4`), returning `(out, nextState3)`.
public func inkling2PrefillShortConv(
    x: MLXArray, state: MLXArray?, weight: MLXArray
) -> (out: MLXArray, nextState: MLXArray) {
    let (b, l, c) = (x.dim(0), x.dim(1), x.dim(2))
    let st = state ?? MLXArray.zeros([b, 3, c], dtype: x.dtype)
    let tgX = 256
    let gridX = ((c + tgX - 1) / tgX) * tgX
    let out = ApplePrefillKernels.shared.shortConv(
        [
            contiguous(x), contiguous(st), contiguous(weight.asType(x.dtype)),
            MLXArray([Float(5.0).squareRoot()]), MLXArray([Int32(l)]),
        ],
        template: [("T", x.dtype), ("C", c)],
        grid: (gridX, l, b),
        threadGroup: (tgX, 1, 1),
        outputShapes: [[b, l, c]],
        outputDTypes: [x.dtype]
    )[0]
    let nextState = contiguous(x[0..., (l - 3)..., 0...])
    return (out, nextState)
}

/// Coalesced 1-pass prefill DynamicShortConv (`kernelSize = 4`, `L >= 4`), returning `(out, nextState3)`.
public func inkling2PrefillDynamicShortConv(
    x: MLXArray, dynamicWeights: MLXArray, staticWeight: MLXArray, state: MLXArray?, heads: Int
) -> (out: MLXArray, nextState: MLXArray) {
    let (b, l, c) = (x.dim(0), x.dim(1), x.dim(2))
    let st = state ?? MLXArray.zeros([b, 3, c], dtype: x.dtype)
    let tgX = 256
    let gridX = ((c + tgX - 1) / tgX) * tgX
    let out = ApplePrefillKernels.shared.dynShortConv(
        [
            contiguous(x), contiguous(dynamicWeights.asType(x.dtype)),
            contiguous(staticWeight.asType(x.dtype)), contiguous(st),
            MLXArray([Float(9.0).squareRoot()]), MLXArray([Int32(l)]),
        ],
        template: [("T", x.dtype), ("C", c), ("H", heads)],
        grid: (gridX, l, b),
        threadGroup: (tgX, 1, 1),
        outputShapes: [[b, l, c]],
        outputDTypes: [x.dtype]
    )[0]
    let nextState = contiguous(x[0..., (l - 3)..., 0...])
    return (out, nextState)
}
