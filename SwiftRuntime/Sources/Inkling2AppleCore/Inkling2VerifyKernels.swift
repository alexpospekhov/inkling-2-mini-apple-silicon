import Foundation
import MLX

// MARK: - Speculative Verification Tree Descriptor (`W = 2...8`, Topological Order)

/// Describes an arbitrary topological speculative verification tree (`parent[0] = -1`, `parent[t] < t`).
/// A linear chain `[0 -> 1 -> ... -> L-1]` is the special case `Inkling2VerifyTree.linear(tokens:)`.
public struct Inkling2VerifyTree: @unchecked Sendable {
    public let tokens: [Int]
    public let parents: [Int32]
    public let depths: [Int32]
    public let ancMasks: [Int32]
    public let convTaps: [Int32] // Flattened [L, 3]: (tap0, tap1, tap2) indices into [3 + L] window!

    public let convTapsArray: MLXArray
    public let depthsArray: MLXArray
    public let ancMasksArray: MLXArray

    public var count: Int { tokens.count }

    public init(tokens: [Int], parents: [Int32]) {
        let l = tokens.count
        precondition(l >= 1 && l <= 8 && parents.count == l)
        self.tokens = tokens
        self.parents = parents
        var d = [Int32](repeating: 0, count: l)
        var m = [Int32](repeating: 0, count: l)
        var taps = [Int32](repeating: 0, count: l * 3)
        for t in 0 ..< l {
            let p1 = Int(parents[t])
            if p1 < 0 {
                d[t] = 0
                m[t] = Int32(1 << t)
                taps[t * 3 + 0] = 0
                taps[t * 3 + 1] = 1
                taps[t * 3 + 2] = 2
            } else {
                precondition(p1 < t, "Tree must be topologically sorted (parent[\(t)]=\(p1) >= \(t))")
                d[t] = d[p1] + 1
                m[t] = m[p1] | Int32(1 << t)
                let p2 = Int(parents[p1])
                if p2 < 0 {
                    taps[t * 3 + 0] = 1
                    taps[t * 3 + 1] = 2
                    taps[t * 3 + 2] = Int32(3 + p1)
                } else {
                    let p3 = Int(parents[p2])
                    if p3 < 0 {
                        taps[t * 3 + 0] = 2
                        taps[t * 3 + 1] = Int32(3 + p2)
                        taps[t * 3 + 2] = Int32(3 + p1)
                    } else {
                        taps[t * 3 + 0] = Int32(3 + p3)
                        taps[t * 3 + 1] = Int32(3 + p2)
                        taps[t * 3 + 2] = Int32(3 + p1)
                    }
                }
            }
        }
        self.depths = d
        self.ancMasks = m
        self.convTaps = taps
        self.convTapsArray = MLXArray(taps)
        self.depthsArray = MLXArray(d)
        self.ancMasksArray = MLXArray(m)
    }

    public static func linear(tokens: [Int]) -> Inkling2VerifyTree {
        let parents = (0 ..< tokens.count).map { Int32($0 - 1) }
        return Inkling2VerifyTree(tokens: tokens, parents: parents)
    }

    public static func linearMetadata(length l: Int) -> Inkling2VerifyTree {
        Inkling2VerifyTree.linear(tokens: Array(repeating: 0, count: l))
    }

    public func children(of node: Int) -> [Int] {
        var out: [Int] = []
        let target = Int32(node)
        for i in (node + 1) ..< parents.count where parents[i] == target {
            out.append(i)
        }
        return out
    }
}

// MARK: - Multi-Token / Tree Verify Kernels (`L = 2...8`, 100% FP32-Matched to `b=1` Decode!)
// Eliminates ~2,500 unfused ops, 48x [1,L,24,1024] relativeLogits matmuls, and BQ=32 Flash prefill waste
// during DSpark / DFlash 2 linear OR tree speculative verification on M3 Max!

private let verifyAttentionPrologueSource = """
    constexpr int E = DH / 32;
    constexpr int KV = HKV * DH;
    const int unit = threadgroup_position_in_grid.x;
    const int b = threadgroup_position_in_grid.y;
    const uint lane = thread_position_in_threadgroup.x;
    const float qk_threshold = params[0];
    const float rel_threshold = params[1];
    const float divisor = params[2];

    if (unit < HQ) {
        const int h = unit;
        for (int t = 0; t < L; ++t) {
            const float tau = FULL ? tau_in[t] : 1.0f;
            float xv[E];
            float ss = 0.0f;
            const size_t qbase = (size_t(b * L + t) * HQ + h) * DH + lane * E;
            for (int e = 0; e < E; ++e) {
                const int c = h * DH + lane * E + e;
                xv[e] = float(q[qbase + e]) * float(q_scale[c]);
                ss += xv[e] * xv[e];
            }
            const float f = min(qk_threshold / (sqrt(simd_sum(ss)) + 1e-6f), 1.0f);
            for (int e = 0; e < E; ++e) {
                T y = T(xv[e] * f);
                if (FULL) y = T(float(y) * tau);
                q_out[qbase + e] = y;
            }
        }
        return;
    }
    if (unit < 2 * HQ) {
        const int h = unit - HQ;
        for (int t = 0; t < L; ++t) {
            const float tau = FULL ? tau_in[t] : 1.0f;
            float xv = 0.0f;
            const size_t rbase = (size_t(b * L + t) * HQ + h) * DR;
            if (lane < DR) {
                const int c = h * DR + lane;
                xv = float(r[rbase + lane]) * float(r_scale[c]);
            }
            const float f = min(rel_threshold / (sqrt(simd_sum(xv * xv)) + 1e-6f), 1.0f);
            if (lane < DR) {
                T y = T(xv * f);
                if (FULL) y = T(float(y) * tau);
                r_out[rbase + lane] = y;
            }
        }
        return;
    }

    const bool is_key = unit < 2 * HQ + HKV;
    const int h = unit - 2 * HQ - (is_key ? 0 : HKV);
    const device T* src = is_key ? k : v;
    const device T* state = is_key ? k_state : v_state;
    device T* win_out = is_key ? k_win_out : v_win_out;
    device T* out = is_key ? k_out : v_out;

    const size_t st_base = size_t(b) * 3 * KV;
    const size_t win_base = size_t(b) * (3 + L) * KV;
    for (int e = 0; e < E; ++e) {
        const int c = h * DH + lane * E + e;
        win_out[win_base + c] = state[st_base + c];
        win_out[win_base + KV + c] = state[st_base + KV + c];
        win_out[win_base + 2 * KV + c] = state[st_base + 2 * KV + c];
    }

    for (int t = 0; t < L; ++t) {
        const size_t t0_off = size_t(conv_taps[t * 3 + 0]) * KV;
        const size_t t1_off = size_t(conv_taps[t * 3 + 1]) * KV;
        const size_t t2_off = size_t(conv_taps[t * 3 + 2]) * KV;
        float yv[E];
        float ss = 0.0f;
        const size_t src_row = size_t(b * L + t) * KV;
        const size_t tap_row = (size_t(b * L + t) * HKV + h) * 4;
        for (int e = 0; e < E; ++e) {
            const int c = h * DH + lane * E + e;
            const T x_raw = src[src_row + c];
            const float s0 = float(win_out[win_base + t0_off + c]);
            const float s1 = float(win_out[win_base + t1_off + c]);
            const float s2 = float(win_out[win_base + t2_off + c]);
            win_out[win_base + size_t(3 + t) * KV + c] = x_raw;
            const float xv = float(x_raw);
            float y;
            if (FULL) {
                auto sw = is_key ? k_weight : v_weight;
                auto taps = is_key ? k_taps : v_taps;
                float a = xv * (float(sw[c]) + float(taps[tap_row]));
                a += s2 * (float(sw[KV + c]) + float(taps[tap_row + 1]));
                a += s1 * (float(sw[2 * KV + c]) + float(taps[tap_row + 2]));
                a += s0 * (float(sw[3 * KV + c]) + float(taps[tap_row + 3]));
                y = float(T((a + xv) / divisor));
            } else {
                auto w = (is_key ? k_weight : v_weight) + size_t(c) * 4;
                const float a = s0 * float(w[0]) + s1 * float(w[1]) + s2 * float(w[2])
                    + xv * float(w[3]);
                y = float(T((float(T(a)) + xv) / divisor));
            }
            yv[e] = y;
            ss += y * y;
        }
        const float total = simd_sum(ss);
        const float f = is_key
            ? min(qk_threshold / (sqrt(total) + 1e-6f), 1.0f)
            : metal::precise::rsqrt(total / DH + 1e-6f);
        const size_t obase = ((size_t(b) * HKV + h) * L + t) * DH + lane * E;
        for (int e = 0; e < E; ++e) {
            out[obase + e] = T(yv[e] * f);
        }
    }
"""

private func verifyAttentionSource(final: Bool) -> String {
    """
        constexpr int E = D / 32;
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

        const int per = (S + SPLITS - 1) / SPLITS;
        const int k0 = split * per;
        const int k1 = min(S, k0 + per);
        const int k_max = min(k1, S_prefix + t_q + 1);
        const int k_min = WINDOW > 0 ? max(k0, q_logical - WINDOW + 1) : k0;
        const device T* k_head = k + b * k_strides[0] + kv_head * k_strides[1] + lane * E;
        const device T* v_head = v + b * v_strides[0] + kv_head * v_strides[1] + lane * E;

        for (int j = k_min + int(sg); j < k_max; j += NSG) {
            int d;
            if (j >= S_prefix) {
                const int tk = j - S_prefix;
                if ((q_mask & (1u << tk)) == 0u) continue;
                d = q_depth - tree_depths[tk];
            } else {
                d = q_logical - j;
            }
            const device T* kp = k_head + j * k_strides[2];
            float kv[E];
            for (int i = 0; i < E; ++i) kv[i] = float(kp[i]);
            const device T* vp = v_head + j * v_strides[2];
            float vv[E];
            for (int i = 0; i < E; ++i) vv[i] = float(vp[i]);

            for (int g = 0; g < G; ++g) {
                float s = 0.0f;
                for (int i = 0; i < E; ++i) s += qv[g][i] * kv[i];
                s = simd_sum(s);
                if (d < R) s += float(bias[g * R + d]);
                const float mn = max(m[g], s);
                const float f = fast::exp(m[g] - mn);
                const float p = fast::exp(s - mn);
                l[g] = l[g] * f + p;
                for (int i = 0; i < E; ++i) acc[g][i] = acc[g][i] * f + p * vv[i];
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
    """
        + (final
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
            """)
        + """
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    """
}

private let verifyAttentionReduceSource = """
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

private let verifyShortConvSource = """
    const uint i = thread_position_in_grid.x;
    const uint b = i / D;
    const uint d = i % D;
    const size_t st_base = size_t(b) * 3 * D + d;
    const size_t win_base = size_t(b) * (3 + L) * D + d;
    win_out[win_base] = state[st_base];
    win_out[win_base + D] = state[st_base + D];
    win_out[win_base + 2 * D] = state[st_base + 2 * D];

    const device T* w = weight + size_t(d) * 4;
    const float w0 = float(w[0]), w1 = float(w[1]), w2 = float(w[2]), w3 = float(w[3]);
    const float div = divisor[0];

    for (uint t = 0; t < L; ++t) {
        const size_t idx = size_t(b * L + t) * D + d;
        const float s0 = float(win_out[win_base + size_t(conv_taps[t * 3 + 0]) * D]);
        const float s1 = float(win_out[win_base + size_t(conv_taps[t * 3 + 1]) * D]);
        const float s2 = float(win_out[win_base + size_t(conv_taps[t * 3 + 2]) * D]);
        const T x_raw = x[idx];
        win_out[win_base + size_t(3 + t) * D] = x_raw;
        const float xv = float(x_raw);
        const float a = s0 * w0 + s1 * w1 + s2 * w2 + xv * w3;
        const float y = float(T((float(T(a)) + xv) / div));
        residual_out[idx] = (HAS_BASE ? float(base[idx]) : 0.0f) + y;
    }
"""

private let verifyExpertEpilogueSource = """
    const uint i = thread_position_in_grid.x;
    const uint b = i / D;
    const uint d = i % D;
    const size_t st_base = size_t(b) * 3 * D + d;
    const size_t win_base = size_t(b) * (3 + L) * D + d;
    win_out[win_base] = state[st_base];
    win_out[win_base + D] = state[st_base + D];
    win_out[win_base + 2 * D] = state[st_base + 2 * D];

    const device T* w = conv_weight + size_t(d) * 4;
    const float w0 = float(w[0]), w1 = float(w[1]), w2 = float(w[2]), w3 = float(w[3]);
    const float div = divisor[0];

    for (uint t = 0; t < L; ++t) {
        const size_t row = size_t(b * L + t);
        const float s0 = float(win_out[win_base + size_t(conv_taps[t * 3 + 0]) * D]);
        const float s1 = float(win_out[win_base + size_t(conv_taps[t * 3 + 1]) * D]);
        const float s2 = float(win_out[win_base + size_t(conv_taps[t * 3 + 2]) * D]);
        float m = 0.0f;
        for (int j = 0; j < KE; ++j) {
            float wj = weights[row * KE + j];
            if (wj != 0.0f) {
                m += float(outputs[(row * KE + j) * D + d]) * wj;
            }
        }
        const T mb = T(m);
        win_out[win_base + size_t(3 + t) * D] = mb;
        const float mbf = float(mb);
        const float a = s0 * w0 + s1 * w1 + s2 * w2 + mbf * w3;
        const float y = float(T((float(T(a)) + mbf) / div));
        hidden_out[row * D + d] = T(residual[row * D + d] + y);
    }
"""

private final class Inkling2VerifyKernels: @unchecked Sendable {
    static let shared = Inkling2VerifyKernels()

    let prologue: MLXFast.MLXFastKernel
    let attnSingle: MLXFast.MLXFastKernel
    let attnSplit: MLXFast.MLXFastKernel
    let attnReduce: MLXFast.MLXFastKernel
    let shortConv: MLXFast.MLXFastKernel
    let expertEpilogue: MLXFast.MLXFastKernel

    private init() {
        prologue = MLXFast.metalKernel(
            name: "inkling2_verify_attention_prologue",
            inputNames: [
                "q", "r", "k", "v", "k_taps", "v_taps", "k_weight", "v_weight",
                "k_state", "v_state", "q_scale", "r_scale", "tau_in", "params", "conv_taps",
            ],
            outputNames: ["q_out", "r_out", "k_out", "v_out", "k_win_out", "v_win_out"],
            source: verifyAttentionPrologueSource
        )
        let attnInputs = [
            "q", "k", "v", "rel", "table", "sinks", "gate", "params", "scale", "tree_depths", "tree_masks",
        ]
        attnSingle = MLXFast.metalKernel(
            name: "inkling2_verify_attention",
            inputNames: attnInputs,
            outputNames: ["out"],
            source: verifyAttentionSource(final: true),
            ensureRowContiguous: false
        )
        attnSplit = MLXFast.metalKernel(
            name: "inkling2_verify_attention_split",
            inputNames: attnInputs,
            outputNames: ["partial", "stats"],
            source: verifyAttentionSource(final: false),
            ensureRowContiguous: false
        )
        attnReduce = MLXFast.metalKernel(
            name: "inkling2_verify_attention_reduce",
            inputNames: ["partial", "stats", "sinks", "gate"],
            outputNames: ["out"],
            source: verifyAttentionReduceSource,
            ensureRowContiguous: false
        )
        shortConv = MLXFast.metalKernel(
            name: "inkling2_verify_short_conv",
            inputNames: ["x", "base", "state", "weight", "divisor", "conv_taps"],
            outputNames: ["residual_out", "win_out"],
            source: verifyShortConvSource
        )
        expertEpilogue = MLXFast.metalKernel(
            name: "inkling2_verify_expert_epilogue",
            inputNames: ["outputs", "weights", "residual", "state", "conv_weight", "divisor", "conv_taps"],
            outputNames: ["hidden_out", "win_out"],
            source: verifyExpertEpilogueSource
        )
    }
}

/// Fused multi-token / tree (`L = 2...8`) attention prologue: Q/R L2-clip (+ tau), K/V static or dynamic
/// short-conv (+ ReplaySSM `[B, 3+L, KV]` windows), K L2-clip, and V RMSNorm in 1 Metal kernel!
func inkling2VerifyAttentionPrologue(
    q: MLXArray, r: MLXArray, k: MLXArray, v: MLXArray,
    taps: (k: MLXArray, v: MLXArray)?, weights: (k: MLXArray, v: MLXArray),
    states: (k: MLXArray, v: MLXArray), qScale: MLXArray, rScale: MLXArray,
    tau: MLXArray?, heads: Int, kvHeads: Int, headDim: Int, relativeDim: Int,
    qkThreshold: Float, relativeThreshold: Float,
    verifyTree: Inkling2VerifyTree? = nil
) -> [MLXArray] {
    let b = q.dim(0)
    let l = q.dim(1)
    let kv = kvHeads * headDim
    let full = taps != nil
    let dummy = MLXArray.zeros([1], dtype: q.dtype)
    let divisor = Float(full ? 9 : 5).squareRoot()
    let tauArr = tau.map { contiguous($0.reshaped(l).asType(.float32)) }
        ?? MLXArray.ones([l], dtype: .float32)
    let tree = verifyTree ?? Inkling2VerifyTree.linearMetadata(length: l)
    return Inkling2VerifyKernels.shared.prologue(
        [
            contiguous(q), contiguous(r), contiguous(k), contiguous(v),
            taps.map { contiguous($0.k) } ?? dummy,
            taps.map { contiguous($0.v) } ?? dummy,
            contiguous(weights.k), contiguous(weights.v),
            contiguous(states.k), contiguous(states.v),
            contiguous(qScale), contiguous(rScale),
            tauArr,
            MLXArray([qkThreshold, relativeThreshold, divisor]),
            tree.convTapsArray,
        ],
        template: [
            ("T", q.dtype), ("DH", headDim), ("HQ", heads), ("HKV", kvHeads),
            ("DR", relativeDim), ("L", l), ("FULL", full),
        ],
        grid: ((2 * heads + 2 * kvHeads) * 32, b, 1),
        threadGroup: (32, 1, 1),
        outputShapes: [
            [b, l, heads, headDim], [b, l, heads, relativeDim],
            [b, kvHeads, l, headDim], [b, kvHeads, l, headDim],
            [b, 3 + l, kv], [b, 3 + l, kv],
        ],
        outputDTypes: Array(repeating: q.dtype, count: 6)
    )
}

/// Fused multi-token / tree (`L = 2...8`) GQA-coalesced verify attention (`6x` less KV reads per TG +
/// `t_q`-inner grid for lockstep L2 reuse across all `L` queries) with on-the-fly `d_rel` in threadgroup SRAM,
/// `sinks`, and `sigmoid(gate)` — 100% FP32-identical to `b=1` `inkling2DecodeAttention`!
func inkling2VerifyAttention(
    q: MLXArray, k: MLXArray, v: MLXArray, relative: MLXArray, table: MLXArray,
    sinks: MLXArray, gate: MLXArray, scale: Float, window: Int,
    verifyTree: Inkling2VerifyTree? = nil
) -> MLXArray {
    let (b, l, hq, d) = (q.dim(0), q.dim(1), q.dim(2), q.dim(3))
    let (hkv, s) = (k.dim(1), k.dim(2))
    let splits: Int
    if s <= 256 {
        splits = 1
    } else if s <= 2048 {
        splits = 4
    } else {
        splits = min(32, (s + 511) / 512)
    }
    let nsg = 8
    let tree = verifyTree ?? Inkling2VerifyTree.linearMetadata(length: l)
    let inputs: [MLXArray] = [
        contiguous(q), k, v, contiguous(relative), contiguous(table),
        contiguous(sinks), contiguous(gate), MLXArray([Int32(s)]), MLXArray(scale),
        tree.depthsArray, tree.ancMasksArray,
    ]
    let template: [(String, any KernelTemplateArg)] = [
        ("T", q.dtype), ("D", d), ("HQ", hq), ("HKV", hkv),
        ("DR", table.dim(0)), ("R", table.dim(1)), ("L", l),
        ("WINDOW", window), ("NSG", nsg), ("SPLITS", splits),
    ]
    let kernels = Inkling2VerifyKernels.shared
    if splits == 1 {
        return kernels.attnSingle(
            inputs, template: template,
            grid: (b * hkv * l * nsg * 32, 1, 1),
            threadGroup: (nsg * 32, 1, 1),
            outputShapes: [[b, l, hq * d]],
            outputDTypes: [q.dtype]
        )[0]
    }
    let partial = kernels.attnSplit(
        inputs, template: template,
        grid: (b * hkv * l * nsg * 32, splits, 1),
        threadGroup: (nsg * 32, 1, 1),
        outputShapes: [[b * l * hq * splits, d], [b * l * hq * splits, 2]],
        outputDTypes: [.float32, .float32]
    )
    return kernels.attnReduce(
        [partial[0], partial[1], contiguous(sinks), contiguous(gate)],
        template: [("T", q.dtype), ("D", d), ("SPLITS", splits)],
        grid: (b * l * hq * d, 1, 1),
        threadGroup: (d, 1, 1),
        outputShapes: [[b, l, hq * d]],
        outputDTypes: [q.dtype]
    )[0]
}

/// Fused multi-token / tree (`L = 2...8`) post-attention short convolution + optional residual add + ReplaySSM window.
func inkling2VerifyShortConv(
    x: MLXArray, base: MLXArray?, state: MLXArray, weight: MLXArray,
    verifyTree: Inkling2VerifyTree? = nil
) -> (residual: MLXArray, window: MLXArray) {
    let (b, l, d) = (x.dim(0), x.dim(1), x.dim(2))
    let dummy = MLXArray.zeros([1], dtype: x.dtype)
    let tree = verifyTree ?? Inkling2VerifyTree.linearMetadata(length: l)
    let out = Inkling2VerifyKernels.shared.shortConv(
        [
            contiguous(x), base.map { contiguous($0) } ?? dummy,
            contiguous(state), contiguous(weight), MLXArray([Float(5).squareRoot()]),
            tree.convTapsArray,
        ],
        template: [("T", x.dtype), ("D", d), ("L", l), ("HAS_BASE", base != nil)],
        grid: (b * d, 1, 1),
        threadGroup: (min(256, d), 1, 1),
        outputShapes: [[b, l, d], [b, 3 + l, d]],
        outputDTypes: [.float32, x.dtype]
    )
    return (out[0], out[1])
}

/// Fused multi-token / tree (`L = 2...8`) weighted expert sum + post-MLP short convolution + residual add + ReplaySSM window.
func inkling2VerifyExpertEpilogue(
    outputs: MLXArray, weights: MLXArray, residual: MLXArray, state: MLXArray,
    convolutionWeight: MLXArray,
    verifyTree: Inkling2VerifyTree? = nil
) -> (hidden: MLXArray, window: MLXArray) {
    let (b, l, ke, d) = (outputs.dim(0), outputs.dim(1), outputs.dim(2), outputs.dim(3))
    let tree = verifyTree ?? Inkling2VerifyTree.linearMetadata(length: l)
    let out = Inkling2VerifyKernels.shared.expertEpilogue(
        [
            contiguous(outputs), contiguous(weights.asType(.float32)),
            contiguous(residual.asType(.float32)), contiguous(state),
            contiguous(convolutionWeight), MLXArray([Float(5).squareRoot()]),
            tree.convTapsArray,
        ],
        template: [("T", outputs.dtype), ("D", d), ("KE", ke), ("L", l)],
        grid: (b * d, 1, 1),
        threadGroup: (min(256, d), 1, 1),
        outputShapes: [[b, l, d], [b, 3 + l, d]],
        outputDTypes: [outputs.dtype, outputs.dtype]
    )
    return (out[0], out[1])
}
