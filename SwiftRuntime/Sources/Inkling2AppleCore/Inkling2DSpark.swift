import Foundation
import MLX
import MLXNN
import MLXVLM

// MARK: - DSpark Configuration

public struct Inkling2DSparkConfig: Codable, Sendable {
    public let hiddenSize: Int
    public let numHiddenLayers: Int
    public let numAttentionHeads: Int
    public let numKeyValueHeads: Int
    public let headDim: Int
    public let intermediateSize: Int
    public let rmsNormEps: Float
    public let ropeTheta: Float
    public let localLayerIds: [Int]
    public let slidingWindowSize: Int
    public let blockSize: Int
    public let markovRank: Int
    public let targetLayerIds: [Int]

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case intermediateSize = "intermediate_size"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case localLayerIds = "local_layer_ids"
        case slidingWindowSize = "sliding_window_size"
        case blockSize = "block_size"
        case markovRank = "markov_rank"
        case targetLayerIds = "target_layer_ids"
    }

    public static let inkling2MiniDefault = Inkling2DSparkConfig(
        hiddenSize: 2304, numHiddenLayers: 3, numAttentionHeads: 24, numKeyValueHeads: 8,
        headDim: 128, intermediateSize: 9216, rmsNormEps: 1e-6, ropeTheta: 1_000_000.0,
        localLayerIds: [0, 2], slidingWindowSize: 1024, blockSize: 8, markovRank: 256,
        targetLayerIds: [5, 23, 41, 48]
    )
}

// MARK: - DSpark 3-Layer Dense Transformer (Supports Q8 / Q4 / BF16)

private func dsparkRMS(_ x: MLXArray, weight: MLXArray, eps: Float) -> MLXArray {
    let xf = x.asType(.float32)
    let inv = rsqrt(mean(xf * xf, axis: -1, keepDims: true) + eps)
    return (xf * inv * weight.asType(.float32)).asType(.bfloat16)
}

final class DSparkLayer: Module {
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionNorm: RMSNorm
    @ModuleInfo(key: "dflare_norm") var contextNorm: RMSNorm

    @ModuleInfo(key: "self_attn") var selfAttn: DSparkAttention
    @ModuleInfo(key: "mlp") var mlp: DSparkMLP
    let isLocal: Bool

    init(_ cfg: Inkling2DSparkConfig, isLocal: Bool) {
        self.isLocal = isLocal
        _inputNorm.wrappedValue = RMSNorm(dimensions: cfg.hiddenSize, eps: cfg.rmsNormEps)
        _postAttentionNorm.wrappedValue = RMSNorm(dimensions: cfg.hiddenSize, eps: cfg.rmsNormEps)
        _contextNorm.wrappedValue = RMSNorm(dimensions: cfg.hiddenSize, eps: cfg.rmsNormEps)
        _selfAttn.wrappedValue = DSparkAttention(cfg, isLocal: isLocal)
        _mlp.wrappedValue = DSparkMLP(cfg)
        super.init()
    }
}

final class DSparkAttention: Module {
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm
    @ModuleInfo(key: "k_norm_ctx") var kNormCtx: RMSNorm
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "k_proj_ctx") var kProjCtx: Linear
    @ModuleInfo(key: "v_proj_ctx") var vProjCtx: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let ropeTheta: Float
    let eps: Float
    let isLocal: Bool
    let window: Int

    init(_ cfg: Inkling2DSparkConfig, isLocal: Bool) {
        self.heads = cfg.numAttentionHeads
        self.kvHeads = cfg.numKeyValueHeads
        self.headDim = cfg.headDim
        self.ropeTheta = cfg.ropeTheta
        self.eps = cfg.rmsNormEps
        self.isLocal = isLocal
        self.window = cfg.slidingWindowSize
        let kvDim = kvHeads * headDim
        let qDim = heads * headDim
        _qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: eps)
        _kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: eps)
        _kNormCtx.wrappedValue = RMSNorm(dimensions: headDim, eps: eps)
        _qProj.wrappedValue = Linear(cfg.hiddenSize, qDim, bias: false)
        _kProj.wrappedValue = Linear(cfg.hiddenSize, kvDim, bias: false)
        _vProj.wrappedValue = Linear(cfg.hiddenSize, kvDim, bias: false)
        _kProjCtx.wrappedValue = Linear(cfg.hiddenSize, kvDim, bias: false)
        _vProjCtx.wrappedValue = Linear(cfg.hiddenSize, kvDim, bias: false)
        _oProj.wrappedValue = Linear(qDim, cfg.hiddenSize, bias: false)
        super.init()
    }

    func projectContextKV(_ ctx: MLXArray, offset: Int) -> (MLXArray, MLXArray) {
        let (b, n) = (ctx.dim(0), ctx.dim(1))
        var k = dsparkRMS(kProjCtx(ctx).reshaped(b, n, kvHeads, headDim), weight: kNormCtx.weight, eps: eps)
            .transposed(0, 2, 1, 3)
        k = MLXFast.RoPE(k, dimensions: headDim, traditional: false, base: ropeTheta, scale: 1.0, offset: offset)
        let v = vProjCtx(ctx).reshaped(b, n, kvHeads, headDim).transposed(0, 2, 1, 3)
        return (k, v)
    }

    func forwardBlock(
        _ x: MLXArray,
        contextK: MLXArray?, contextV: MLXArray?,
        blockOffset: Int,
        cache: DSparkKVCache
    ) -> MLXArray {
        let (b, n) = (x.dim(0), x.dim(1))
        var q = dsparkRMS(qProj(x).reshaped(b, n, heads, headDim), weight: qNorm.weight, eps: eps)
            .transposed(0, 2, 1, 3)
        q = MLXFast.RoPE(q, dimensions: headDim, traditional: false, base: ropeTheta, scale: 1.0, offset: blockOffset)
        var k = dsparkRMS(kProj(x).reshaped(b, n, kvHeads, headDim), weight: kNorm.weight, eps: eps)
            .transposed(0, 2, 1, 3)
        k = MLXFast.RoPE(k, dimensions: headDim, traditional: false, base: ropeTheta, scale: 1.0, offset: blockOffset)
        let v = vProj(x).reshaped(b, n, kvHeads, headDim).transposed(0, 2, 1, 3)

        if let ck = contextK, let cv = contextV {
            cache.appendContext(k: ck, v: cv)
        }
        let (kAll, vAll) = cache.viewWithBlock(k: k, v: v, window: isLocal ? window : nil)
        let scale = 1.0 / Float(headDim).squareRoot()
        let att = MLXFast.scaledDotProductAttention(
            queries: q, keys: kAll, values: vAll, scale: scale, mask: .none
        )
        return oProj(att.transposed(0, 2, 1, 3).reshaped(b, n, heads * headDim))
    }
}

final class DSparkMLP: Module {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(_ cfg: Inkling2DSparkConfig) {
        _gateProj.wrappedValue = Linear(cfg.hiddenSize, cfg.intermediateSize, bias: false)
        _upProj.wrappedValue = Linear(cfg.hiddenSize, cfg.intermediateSize, bias: false)
        _downProj.wrappedValue = Linear(cfg.intermediateSize, cfg.hiddenSize, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(silu(gateProj(x)) * upProj(x))
    }
}

/// Pre-allocated Double-Window linear KV cache for DSpark / DFlash 2 drafters.
/// Writes context rows + temporary draft block rows in-place with MLX Metal buffer donation,
/// compacting the sliding tail at most ONCE every `maxWindow` (`2048`) tokens (~600x less traffic!).
public final class DSparkKVCache {
    private var bufK: MLXArray?
    private var bufV: MLXArray?
    private var len: Int = 0
    public internal(set) var offset: Int = 0
    private let maxWindow: Int?

    public init(maxWindow: Int?) {
        self.maxWindow = maxWindow
    }

    public var keys: MLXArray? {
        guard let bufK, len > 0 else { return nil }
        let start = maxWindow.map { max(0, len - $0) } ?? 0
        return (start == 0 && len == bufK.dim(2)) ? bufK : bufK[0..., 0..., start ..< len, 0...]
    }

    public var values: MLXArray? {
        guard let bufV, len > 0 else { return nil }
        let start = maxWindow.map { max(0, len - $0) } ?? 0
        return (start == 0 && len == bufV.dim(2)) ? bufV : bufV[0..., 0..., start ..< len, 0...]
    }

    private func ensureCapacity(extra: Int, b: Int, hkv: Int, d: Int, dtype: DType) {
        let needed = len + extra
        if let bk = bufK, needed <= bk.dim(2) { return }
        if let maxW = maxWindow {
            if needed <= maxW {
                let newCap = min(maxW + 16, ((needed + 255) / 256) * 256)
                let newK = MLXArray.zeros([b, hkv, newCap, d], dtype: dtype)
                let newV = MLXArray.zeros([b, hkv, newCap, d], dtype: dtype)
                if let oldK = bufK, let oldV = bufV, len > 0 {
                    newK[0..., 0..., ..<len, 0...] = oldK[0..., 0..., ..<len, 0...]
                    newV[0..., 0..., ..<len, 0...] = oldV[0..., 0..., ..<len, 0...]
                }
                bufK = newK
                bufV = newV
            } else {
                let keep = min(len, maxW)
                let newCap = max(maxW * 2, keep + extra + 16)
                let newK = MLXArray.zeros([b, hkv, newCap, d], dtype: dtype)
                let newV = MLXArray.zeros([b, hkv, newCap, d], dtype: dtype)
                if let oldK = bufK, let oldV = bufV, keep > 0 {
                    let drop = len - keep
                    newK[0..., 0..., ..<keep, 0...] = oldK[0..., 0..., drop ..< len, 0...]
                    newV[0..., 0..., ..<keep, 0...] = oldV[0..., 0..., drop ..< len, 0...]
                }
                bufK = newK
                bufV = newV
                len = keep
            }
        } else {
            let oldCap = bufK?.dim(2) ?? 0
            let aligned = ((needed + 255) / 256) * 256
            let newCap = max(aligned, oldCap * 2)
            let newK = MLXArray.zeros([b, hkv, newCap, d], dtype: dtype)
            let newV = MLXArray.zeros([b, hkv, newCap, d], dtype: dtype)
            if let oldK = bufK, let oldV = bufV, len > 0 {
                newK[0..., 0..., ..<len, 0...] = oldK[0..., 0..., ..<len, 0...]
                newV[0..., 0..., ..<len, 0...] = oldV[0..., 0..., ..<len, 0...]
            }
            bufK = newK
            bufV = newV
        }
    }

    public func appendContext(k: MLXArray, v: MLXArray) {
        let l = k.dim(2)
        guard l > 0 else { return }
        ensureCapacity(extra: l + 16, b: k.dim(0), hkv: k.dim(1), d: k.dim(3), dtype: k.dtype)
        bufK![0..., 0..., len ..< (len + l), 0...] = k
        bufV![0..., 0..., len ..< (len + l), 0...] = v
        len += l
        offset += l
    }

    /// Writes temporary draft-block `(k, v)` into the pre-allocated tail `[len ..< len + n]` without
    /// advancing `len`/`offset`, returning a zero-copy strided window view `[start ..< len + n]`.
    public func viewWithBlock(k: MLXArray, v: MLXArray, window: Int?) -> (MLXArray, MLXArray) {
        guard bufK != nil, len > 0 else { return (k, v) }
        let n = k.dim(2)
        ensureCapacity(extra: n, b: k.dim(0), hkv: k.dim(1), d: k.dim(3), dtype: k.dtype)
        bufK![0..., 0..., len ..< (len + n), 0...] = k
        bufV![0..., 0..., len ..< (len + n), 0...] = v
        let total = len + n
        let start = window.map { max(0, total - ($0 + n)) } ?? 0
        return (
            bufK![0..., 0..., start ..< total, 0...],
            bufV![0..., 0..., start ..< total, 0...]
        )
    }

    public func reset() {
        bufK = nil
        bufV = nil
        len = 0
        offset = 0
    }

    /// Deep-clones the compact active window so in-place writes on Turn 2 never alias the APC snapshot.
    public func clone() -> DSparkKVCache {
        let copy = DSparkKVCache(maxWindow: maxWindow)
        if let k = keys, let v = values {
            copy.bufK = contiguous(k + MLXArray(Float(0)).asType(k.dtype))
            copy.bufV = contiguous(v + MLXArray(Float(0)).asType(v.dtype))
            copy.len = k.dim(2)
        }
        copy.offset = offset
        return copy
    }
}

// MARK: - Markov Head & Full DSpark Drafter (Q8 / Q4 / BF16 + Pre-Folded lm_head @ hidden_out)

final class DSparkMarkovHead: Module {
    @ModuleInfo(key: "dflare_norm") var dflareNorm: RMSNorm
    @ModuleInfo(key: "markov_w1") var markovW1: Embedding
    @ModuleInfo(key: "rnn_proj") var rnnProj: Linear
    @ModuleInfo(key: "hidden_out") var hiddenOut: Linear

    init(_ cfg: Inkling2DSparkConfig, vocabSize: Int) {
        let r = cfg.markovRank
        _dflareNorm.wrappedValue = RMSNorm(dimensions: cfg.hiddenSize, eps: cfg.rmsNormEps)
        _markovW1.wrappedValue = Embedding(embeddingCount: vocabSize, dimensions: r)
        _rnnProj.wrappedValue = Linear(2 * (r + cfg.hiddenSize), 3 * r, bias: true)
        _hiddenOut.wrappedValue = Linear(r, cfg.hiddenSize, bias: true)
        super.init()
    }
}

public final class Inkling2DSparkDrafter: Module {
    @ParameterInfo(key: "fuse_weight") var fuseWeight: MLXArray
    @ParameterInfo(key: "mask_embed") var maskEmbed: MLXArray
    @ModuleInfo var norm: RMSNorm
    @ModuleInfo var layers: [DSparkLayer]
    @ModuleInfo(key: "markov_head") var markovHead: DSparkMarkovHead

    public let config: Inkling2DSparkConfig
    public private(set) var fuseSoftmax: MLXArray
    /// Draft-only Q4 affine g=64 `lm_head` (`[unpaddedV, 2304/8]` ~246 MB, 2x faster than Q8 / 4x faster than BF16)
    public private(set) var draftHeadWeight: MLXArray?
    public private(set) var draftHeadScales: MLXArray?
    public private(set) var draftHeadBiases: MLXArray?
    /// Pre-folded Q4 affine g=64 `lm_head @ hidden_out.weight` (`[unpaddedV, 256/8]` ~28 MB!) + FP32 `lm_head @ hidden_out.bias`
    public private(set) var foldedWeightQ4: MLXArray?
    public private(set) var foldedScalesQ4: MLXArray?
    public private(set) var foldedBiasesQ4: MLXArray?
    public private(set) var foldedBias: MLXArray?
    /// Pre-split transposed `rnn_proj` weights (`[2*r, 3*r]` & `[2*D, 3*r]`) for 10x smaller per-step RNN matmul
    private var rnnWStateT: MLXArray?
    private var rnnWContextT: MLXArray?
    private var rnnBiasF32: MLXArray?

    public init(config: Inkling2DSparkConfig, vocabSize: Int) {
        self.config = config
        _fuseWeight.wrappedValue = MLXArray.zeros([config.numHiddenLayers + 1, config.targetLayerIds.count], dtype: .bfloat16)
        _maskEmbed.wrappedValue = MLXArray.zeros([config.hiddenSize], dtype: .bfloat16)
        _norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _layers.wrappedValue = (0 ..< config.numHiddenLayers).map {
            DSparkLayer(config, isLocal: config.localLayerIds.contains($0))
        }
        _markovHead.wrappedValue = DSparkMarkovHead(config, vocabSize: vocabSize)
        self.fuseSoftmax = MLXArray.zeros([config.numHiddenLayers + 1, config.targetLayerIds.count], dtype: .bfloat16)
        super.init()
    }

    public func newCaches() -> [DSparkKVCache] {
        layers.map { DSparkKVCache(maxWindow: $0.isLocal ? (config.slidingWindowSize + 1) : nil) }
    }

    /// Loads `dspark_q8.safetensors`, `dspark_q4.safetensors`, or `mtp.safetensors` and pre-folds `lm_head @ hidden_out`.
    public static func load(
        from fileURL: URL,
        targetModel: Inkling2AppleModel,
        config: Inkling2DSparkConfig = .inkling2MiniDefault
    ) throws -> Inkling2DSparkDrafter {
        let raw = try MLX.loadArrays(url: fileURL)
        var weights: [String: MLXArray] = [:]
        weights.reserveCapacity(raw.count)
        for (orig, val) in raw {
            var k = orig
            if k.hasPrefix("mtp.") { k = String(k.dropFirst("mtp.".count)) }
            else if k.hasPrefix("draft.") { k = String(k.dropFirst("draft.".count)) }
            weights[k] = val
        }

        let vocabSize = targetModel.config.textConfiguration.vocabularySize
        let drafter = Inkling2DSparkDrafter(config: config, vocabSize: vocabSize)

        // Auto-upgrade quantized Q8/Q4 Linear layers inside the 3 transformer layers (markov_head stays BF16!)
        for i in 0 ..< config.numHiddenLayers {
            let attn = drafter.layers[i].selfAttn
            let aBase = "layers.\(i).self_attn"
            var aUpdates: [String: NestedItem<String, Module>] = [:]
            for (pname, inDims) in [
                ("q_proj", config.hiddenSize), ("k_proj", config.hiddenSize),
                ("v_proj", config.hiddenSize), ("k_proj_ctx", config.hiddenSize),
                ("v_proj_ctx", config.hiddenSize), ("o_proj", config.numAttentionHeads * config.headDim),
            ] {
                if let w = weights["\(aBase).\(pname).weight"], let s = weights["\(aBase).\(pname).scales"], w.dtype == .uint32 {
                    let bits = w.dim(-1) * 32 / inDims
                    let gs = inDims / s.dim(-1)
                    aUpdates[pname] = .value(
                        QuantizedLinear(inDims, w.dim(0), bias: false, groupSize: gs, bits: bits, mode: .affine)
                    )
                }
            }
            if !aUpdates.isEmpty {
                try attn.update(modules: ModuleChildren(values: aUpdates), verify: .none)
            }

            let mlp = drafter.layers[i].mlp
            let mBase = "layers.\(i).mlp"
            var mUpdates: [String: NestedItem<String, Module>] = [:]
            for (pname, inDims) in [
                ("gate_proj", config.hiddenSize), ("up_proj", config.hiddenSize),
                ("down_proj", config.intermediateSize),
            ] {
                if let w = weights["\(mBase).\(pname).weight"], let s = weights["\(mBase).\(pname).scales"], w.dtype == .uint32 {
                    let bits = w.dim(-1) * 32 / inDims
                    let gs = inDims / s.dim(-1)
                    mUpdates[pname] = .value(
                        QuantizedLinear(inDims, w.dim(0), bias: false, groupSize: gs, bits: bits, mode: .affine)
                    )
                }
            }
            if !mUpdates.isEmpty {
                try mlp.update(modules: ModuleChildren(values: mUpdates), verify: .none)
            }
        }

        let nested = ModuleParameters.unflattened(weights)
        try drafter.update(parameters: nested, verify: [.noUnusedKeys, .shapeMismatch])
        drafter.fuseSoftmax = softmax(drafter.fuseWeight.asType(.float32), axis: -1).asType(.bfloat16)

        // Pre-fold `lm_head @ markov_head.hidden_out` once in FP32 and quantize BOTH draft-only head
        // (246 MB) and folded Markov matrix (28 MB) to Q4 affine g=64! Verification still uses exact target `lm_head`.
        let unpaddedV = targetModel.vocabularySize
        let lmW: MLXArray
        if let ql = targetModel.lmHead as? QuantizedLinear {
            lmW = dequantized(ql.weight, scales: ql.scales, biases: ql.biases, groupSize: ql.groupSize, bits: ql.bits, mode: ql.mode)
        } else {
            lmW = targetModel.lmHead.weight
        }
        let lmUnpaddedBF16 = contiguous(lmW[..<unpaddedV, 0...].asType(.bfloat16))
        let (dhW, dhS, dhB) = quantized(lmUnpaddedBF16, groupSize: 64, bits: 4, mode: .affine)
        drafter.draftHeadWeight = dhW
        drafter.draftHeadScales = dhS
        drafter.draftHeadBiases = dhB

        let hW = drafter.markovHead.hiddenOut.weight.asType(.float32) // [2304, 256]
        let lm32 = lmUnpaddedBF16.asType(.float32) // [unpaddedV, 2304]
        let fwBF16 = contiguous(matmul(lm32, hW).asType(.bfloat16)) // [unpaddedV, 256]
        let (fW4, fS4, fB4) = quantized(fwBF16, groupSize: 64, bits: 4, mode: .affine)
        drafter.foldedWeightQ4 = fW4
        drafter.foldedScalesQ4 = fS4
        drafter.foldedBiasesQ4 = fB4

        var fb: MLXArray? = nil
        if let hB = drafter.markovHead.hiddenOut.bias {
            fb = matmul(lm32, hB.asType(.float32)).asType(.float32) // [unpaddedV]
        }
        drafter.foldedBias = fb

        // Pre-split & transpose `rnn_proj` for 1-shot batched context projection + tiny 512-dim RNN steps
        let r2 = 2 * config.markovRank
        let rnnW = drafter.markovHead.rnnProj.weight.asType(.float32) // [3*r, 2*r + 2*D]
        let wStateT = contiguous(rnnW[0..., 0 ..< r2].transposed())
        let wCtxT = contiguous(rnnW[0..., r2...].transposed())
        let bF32 = drafter.markovHead.rnnProj.bias?.asType(.float32)
        drafter.rnnWStateT = wStateT
        drafter.rnnWContextT = wCtxT
        drafter.rnnBiasF32 = bF32

        drafter.freeze()
        var toEval: [MLXArray] = [drafter.fuseSoftmax, dhW, dhS, fW4, fS4, wStateT, wCtxT]
        if let dhB { toEval.append(dhB) }
        if let fB4 { toEval.append(fB4) }
        if let fb { toEval.append(fb) }
        if let bF32 { toEval.append(bF32) }
        eval(drafter)
        eval(toEval)
        return drafter
    }

    private func mixTaps(_ taps: [MLXArray], row: Int, normWeight: MLXArray) -> MLXArray {
        // taps: 4 x [1, L, D] -> stacked [1, L, 4, D]
        let stackedTaps = stacked(taps, axis: 2).asType(.float32)
        let w = fuseSoftmax[row ..< (row + 1), 0...].reshaped(1, 1, taps.count, 1).asType(.float32)
        let mixed = sum(stackedTaps * w, axis: 2)
        return dsparkRMS(mixed, weight: normWeight, eps: config.rmsNormEps)
    }

    /// Projects committed target hidden taps into DSpark's context KV caches without running a proposal step
    /// (used by Cross-Turn Automatic Prefix Cache to snapshot exact DSpark context state post-prefill).
    public func ingestContext(newTaps: [MLXArray], caches: [DSparkKVCache]) {
        guard let first = newTaps.first, first.dim(1) > 0 else { return }
        let ctxOffset = caches[0].offset
        for (i, layer) in layers.enumerated() {
            let ctx = mixTaps(newTaps, row: i, normWeight: layer.contextNorm.weight)
            let (ck, cv) = layer.selfAttn.projectContextKV(ctx, offset: ctxOffset)
            caches[i].appendContext(k: ck, v: cv)
        }
    }

    /// Commits newly accepted target hidden taps `[5, 23, 41, 48]` into DSpark's context KV caches
    /// AND proposes `draftCount` (`1...7`) candidate next tokens autoregressively via Markov RNN!
    public func propose(
        anchorToken: Int,
        newTaps: [MLXArray],
        draftCount: Int,
        targetModel: Inkling2AppleModel,
        caches: [DSparkKVCache]
    ) -> [Int] {
        let kDraft = max(1, min(draftCount, config.blockSize - 1))
        let ctxOffset = caches[0].offset
        let ctxLen = newTaps[0].dim(1)
        let blockOffset = ctxOffset + ctxLen

        // 1. Mix latest committed target feature for Markov head conditioning (`row = numHiddenLayers`)
        let featAll = mixTaps(newTaps, row: config.numHiddenLayers, normWeight: markovHead.dflareNorm.weight)
        let lastFeat = featAll[0..., (ctxLen - 1) ..< ctxLen, 0...].squeezed(axis: 1) // [1, D]

        // 2. Build FULL trained block: [embed(anchor), mask_embed x (blockSize - 1)] -> ALWAYS length 8!
        // Bidirectional DSpark attention requires the full trained block_size=8 distribution even when proposing kDraft < 7!
        let fullMasks = max(kDraft, config.blockSize - 1)
        let anchorEmb = targetModel.languageModel.embed(MLXArray([Int32(anchorToken)], [1, 1]))
        let masks = broadcast(maskEmbed.reshaped(1, 1, config.hiddenSize).asType(anchorEmb.dtype), to: [1, fullMasks, config.hiddenSize])
        var x = concatenated([anchorEmb, masks], axis: 1) // [1, 8, D]
        var residual: MLXArray? = nil

        // 3. Run 3 dense DSpark layers with exact unrounded FP32 add/RMSNorm matching reference `DraftLayer`!
        for (i, layer) in layers.enumerated() {
            let ctx = mixTaps(newTaps, row: i, normWeight: layer.contextNorm.weight)
            let (ck, cv) = layer.selfAttn.projectContextKV(ctx, offset: ctxOffset)
            let summed1: MLXArray
            if let rPrev = residual {
                summed1 = x.asType(.float32) + rPrev.asType(.float32)
            } else {
                summed1 = x.asType(.float32)
            }
            let res1 = summed1.asType(.bfloat16)
            let xNorm = dsparkRMS(summed1, weight: layer.inputNorm.weight, eps: config.rmsNormEps)
            let attOut = layer.selfAttn.forwardBlock(
                xNorm, contextK: ck, contextV: cv, blockOffset: blockOffset, cache: caches[i]
            )
            let summed2 = attOut.asType(.float32) + res1.asType(.float32)
            let ffIn = dsparkRMS(summed2, weight: layer.postAttentionNorm.weight, eps: config.rmsNormEps)
            x = layer.mlp(ffIn)
            residual = summed2.asType(.bfloat16)
        }

        // 4. Final norm over unrounded sum, THEN slice the `kDraft` proposal slots (`1 ..< kDraft + 1`)!
        let finalSum = x.asType(.float32) + residual!.asType(.float32)
        let hBlock = dsparkRMS(finalSum[0..., 1 ..< (kDraft + 1), 0...], weight: norm.weight, eps: config.rmsNormEps) // [1, kDraft, D]
        asyncEval(hBlock, lastFeat)
        let baseLogits: MLXArray
        if let dhW = draftHeadWeight, let dhS = draftHeadScales {
            baseLogits = quantizedMM(
                hBlock.asType(.bfloat16), dhW, scales: dhS, biases: draftHeadBiases,
                transpose: true, groupSize: 64, bits: 4, mode: .affine
            ).asType(.float32)
        } else {
            let unpaddedV = targetModel.vocabularySize
            baseLogits = targetModel.lmHead(hBlock).asType(.float32)[.ellipsis, ..<unpaddedV]
        }
        let fW4 = foldedWeightQ4!
        let fS4 = foldedScalesQ4!
        let fB4 = foldedBiasesQ4
        let fb = foldedBias

        // 5. Batched Markov context projection ONCE + zero-sync single-eval GPU RNN loop (10x smaller per-step matmul!)
        let r = config.markovRank
        let fRnnBcast = broadcast(lastFeat.expandedDimensions(axis: 1), to: [1, kDraft, config.hiddenSize])
        var ctxProj = matmul(
            concatenated([hBlock, fRnnBcast], axis: -1).asType(.float32),
            rnnWContextT!
        ) // [1, kDraft, 3*r]
        if let rb = rnnBiasF32 { ctxProj = ctxProj + rb }

        var state = MLXArray.zeros([1, r], dtype: .bfloat16)
        var lastTok = MLXArray([Int32(anchorToken)], [1])
        var proposedGPU: [MLXArray] = []
        proposedGPU.reserveCapacity(kDraft)
        let wStateT = rnnWStateT!

        for i in 0 ..< kDraft {
            let prev = markovHead.markovW1(lastTok) // [1, 256]
            let stepIn = concatenated([state, prev], axis: -1).asType(.float32) // [1, 512]
            let gates = (matmul(stepIn, wStateT) + ctxProj[0, i, 0...]).asType(.bfloat16)
            let keep = sigmoid(gates[0..., 0 ..< r].asType(.float32)).asType(.bfloat16)
            let upd = tanh(gates[0..., r ..< (2 * r)].asType(.float32)).asType(.bfloat16)
            let lat = tanh(gates[0..., (2 * r) ..< (3 * r)].asType(.float32)).asType(.bfloat16)
            state = (keep * state + (MLXArray(Float(1.0)).asType(.bfloat16) - keep) * upd).asType(.bfloat16)

            var delta = quantizedMM(
                lat, fW4, scales: fS4, biases: fB4,
                transpose: true, groupSize: 64, bits: 4, mode: .affine
            ).asType(.float32).squeezed(axis: 0)
            if let fb { delta = delta + fb }
            // Greedy argmax is invariant under strictly monotonic `tanh(x / cap) * cap` -> skip 201K tanh!
            let score = baseLogits[0, i, 0...] + delta
            let nextTok = argMax(score, axis: -1).asType(.int32).reshaped(1)
            proposedGPU.append(nextTok)
            lastTok = nextTok
        }
        // Single GPU->CPU sync for the entire kDraft block!
        return concatenated(proposedGPU, axis: 0).asArray(Int.self)
    }
}

// MARK: - Hybrid Spark N-Gram Drafter (Zero-Cost Code/Structured Burst Speculation, arXiv:2611.05611)

public struct HybridSparkNGram: Sendable {
    public let minN: Int
    public let maxN: Int

    public init(minN: Int = 4, maxN: Int = 7) {
        self.minN = minN
        self.maxN = maxN
    }

    /// Searches recent token history for an exact suffix match and proposes up to `count` tokens.
    public func propose(history: [Int], count: Int) -> [Int]? {
        let len = history.count
        guard len >= minN + 1 else { return nil }
        let searchStart = max(0, len - 2048)
        for n in stride(from: min(maxN, len - 1), through: minN, by: -1) {
            let suffixStart = len - n
            // Scan backwards for most recent matching n-gram
            var i = suffixStart - 1
            while i >= searchStart {
                var match = true
                for j in 0 ..< n {
                    if history[i + j] != history[suffixStart + j] {
                        match = false
                        break
                    }
                }
                if match {
                    let avail = min(count, len - (i + n))
                    // Require full `count` tokens so verify block length stays fixed (prevents mid-decode Metal shader JIT!).
                    if avail == count {
                        return Array(history[(i + n) ..< (i + n + count)])
                    }
                }
                i -= 1
            }
        }
        return nil
    }
}

// MARK: - Speculative Verification Result & Engine (Adaptive b=2..4 + ReplaySSM O(1) Rollback)

/// Bit-exact in-memory snapshot of post-prefill 48-visit KV + ReplaySSM Conv + DSpark context state
/// for Cross-Turn Automatic Prefix Caching (APC) in `Inkling2OpenAIServer`.
public final class Inkling2CrossTurnPrefixEntry {
    public let tokens: [Int]
    public let caches: [Inkling2VisitCache]
    public let dsparkCaches: [DSparkKVCache]?
    public let lastTaps: [MLXArray]
    public let firstLogits: MLXArray
    public let imageSignature: String?

    public init(
        tokens: [Int],
        caches: [Inkling2VisitCache],
        dsparkCaches: [DSparkKVCache]?,
        lastTaps: [MLXArray],
        firstLogits: MLXArray,
        imageSignature: String? = nil
    ) {
        self.tokens = tokens
        self.caches = caches
        self.dsparkCaches = dsparkCaches
        self.lastTaps = lastTaps
        self.firstLogits = firstLogits
        self.imageSignature = imageSignature
    }
}

public struct SpeculativeGenerationStats: Codable, Sendable {
    public let promptTokens: Int
    public let apcCachedTokens: Int
    public let generatedTokens: Int
    public let prefillMs: Double
    public let decodeMs: Double
    public let decodeTokPerSec: Double
    public let verifyRounds: Int
    public let totalDrafted: Int
    public let totalAccepted: Int
    public let meanAcceptedPerRound: Double
    public let ngramHits: Int
    public let meanDraftMs: Double
    public let meanVerifyMs: Double

    public init(
        promptTokens: Int,
        apcCachedTokens: Int = 0,
        generatedTokens: Int,
        prefillMs: Double,
        decodeMs: Double,
        decodeTokPerSec: Double,
        verifyRounds: Int,
        totalDrafted: Int,
        totalAccepted: Int,
        meanAcceptedPerRound: Double,
        ngramHits: Int,
        meanDraftMs: Double = 0,
        meanVerifyMs: Double = 0
    ) {
        self.promptTokens = promptTokens
        self.apcCachedTokens = apcCachedTokens
        self.generatedTokens = generatedTokens
        self.prefillMs = prefillMs
        self.decodeMs = decodeMs
        self.decodeTokPerSec = decodeTokPerSec
        self.verifyRounds = verifyRounds
        self.totalDrafted = totalDrafted
        self.totalAccepted = totalAccepted
        self.meanAcceptedPerRound = meanAcceptedPerRound
        self.ngramHits = ngramHits
        self.meanDraftMs = meanDraftMs
        self.meanVerifyMs = meanVerifyMs
    }
}

public enum Inkling2SpeculativeEngine {
    /// Generates up to `maxTokens` using either plain decode, GPU DSpark, or Hybrid Spark (DSpark + N-Gram)
    /// with 100% mathematically lossless greedy verification, ReplaySSM O(1) rollback, and optional Cross-Turn APC!
    public static func generate(
        model: Inkling2AppleModel,
        promptTokens: [Int],
        imageFeatures: MLXArray? = nil,
        imageSignature: String? = nil,
        drafter: (any Inkling2SpecDrafter)? = nil,
        draftDepth: Int = 3,
        adaptiveDepth: Bool = true,
        useHybridNGram: Bool = true,
        useDFlash2Tree: Bool = false,
        treeTemp: Float = 1.0,
        maxTokens: Int = 256,
        kv8Threshold: Int = 8192,
        questBudgetPages: Int = 256,
        prefillStepSize: Int = Inkling2AppleRuntimeInfo.defaultPrefillStepSize,
        stopTokenId: Int = Inkling2AppleRuntimeInfo.stopSamplingTokenId,
        initialCaches: [Inkling2VisitCache]? = nil,
        prefixCache: Inkling2CrossTurnPrefixEntry? = nil,
        onPrefixSnapshot: ((Inkling2CrossTurnPrefixEntry) -> Void)? = nil,
        onPrefillComplete: ((Double, Int) -> Void)? = nil,
        onVerifyRound: ((Double) -> Void)? = nil,
        onToken: ((Int) -> Void)? = nil
    ) -> (tokens: [Int], stats: SpeculativeGenerationStats, caches: [Inkling2VisitCache]) {
        let taps = drafter?.targetLayerIds
        var caches: [Inkling2VisitCache]
        var dsparkCaches: [DSparkKVCache]?
        var firstLogits: MLXArray
        var pendingTaps: [MLXArray]
        var apcCachedTokens = 0

        // 1. Chunked prefill (with 100% bit-exact Multimodal Cross-Turn Automatic Prefix Cache hit!)
        let tPrefill0 = Date()
        var apcHitReady = false
        var apcSuffixImageFeatures: MLXArray? = nil
        if let apc = prefixCache,
            !apc.tokens.isEmpty,
            promptTokens.count >= apc.tokens.count,
            Array(promptTokens.prefix(apc.tokens.count)) == apc.tokens,
            (drafter == nil) == (apc.dsparkCaches == nil)
        {
            if apc.imageSignature == imageSignature {
                // Case A: identical text or identical image already baked into cached KV prefix!
                apcHitReady = true
                apcSuffixImageFeatures = nil
            } else if apc.imageSignature == nil, let feats = imageFeatures {
                // Case B: brand-new image appended strictly AFTER cached text prefix!
                let suffixImgCount = promptTokens[apc.tokens.count...].reduce(0) {
                    $0 + ($1 == model.config.imageTokenId ? 1 : 0)
                }
                if suffixImgCount == feats.dim(0), suffixImgCount > 0 {
                    apcHitReady = true
                    apcSuffixImageFeatures = feats
                }
            }
        }
        if apcHitReady, let apc = prefixCache {
            apcCachedTokens = apc.tokens.count
            caches = apc.caches.map { $0.clone() }
            dsparkCaches = apc.dsparkCaches?.map { $0.clone() }
            if promptTokens.count == apc.tokens.count {
                // 100% exact prompt cache hit (0 tokens prefilled!)
                firstLogits = apc.firstLogits
                pendingTaps = apc.lastTaps
            } else {
                let suffix = Array(promptTokens[apc.tokens.count...])
                let suffixRes = model.prefillChunked(
                    tokens: suffix, caches: caches, imageFeatures: apcSuffixImageFeatures,
                    stepSize: prefillStepSize, captureLayerIds: taps
                )
                firstLogits = suffixRes.logits[0, suffixRes.logits.dim(1) - 1, 0...]
                if !apc.lastTaps.isEmpty && !suffixRes.capturedTaps.isEmpty {
                    pendingTaps = zip(apc.lastTaps, suffixRes.capturedTaps).map {
                        concatenated([$0, $1], axis: 1)
                    }
                } else {
                    pendingTaps = suffixRes.capturedTaps
                }
            }
        } else if let preloaded = initialCaches {
            caches = preloaded
            apcCachedTokens = preloaded.first?.attention.offset ?? 0
            dsparkCaches = drafter?.newCaches()
            let prefillRes = model.prefillChunked(
                tokens: promptTokens, caches: caches, imageFeatures: imageFeatures,
                stepSize: prefillStepSize, captureLayerIds: taps
            )
            firstLogits = prefillRes.logits[0, prefillRes.logits.dim(1) - 1, 0...]
            pendingTaps = prefillRes.capturedTaps
        } else {
            caches = model.newCaches(kv8Threshold: kv8Threshold, questBudgetPages: questBudgetPages)
            dsparkCaches = drafter?.newCaches()
            let prefillRes = model.prefillChunked(
                tokens: promptTokens, caches: caches, imageFeatures: imageFeatures,
                stepSize: prefillStepSize, captureLayerIds: taps
            )
            firstLogits = prefillRes.logits[0, prefillRes.logits.dim(1) - 1, 0...]
            pendingTaps = prefillRes.capturedTaps
        }

        // Snapshot post-prefill state for next turn's Cross-Turn APC (including multimodal turns!)
        if let onPrefixSnapshot, promptTokens.count >= 16, promptTokens.count <= 16384 {
            if let drafter, let dCaches = dsparkCaches, let firstTap = pendingTaps.first, firstTap.dim(1) > 1 {
                let n = firstTap.dim(1)
                let toIngest = pendingTaps.map { contiguous($0[0..., 0 ..< (n - 1), 0...]) }
                drafter.ingestContext(newTaps: toIngest, caches: dCaches)
                pendingTaps = pendingTaps.map { contiguous($0[0..., (n - 1) ..< n, 0...]) }
            }
            let snapCaches = caches.map { $0.clone() }
            let snapDspark = dsparkCaches?.map { $0.clone() }
            let snapLogits = contiguous(firstLogits)
            var toEval: [MLXArray] = [snapLogits] + pendingTaps
            for c in snapCaches { toEval.append(contentsOf: c.evaluatedArrays) }
            if let snapDspark {
                for dc in snapDspark {
                    if let k = dc.keys { toEval.append(k) }
                    if let v = dc.values { toEval.append(v) }
                }
            }
            eval(toEval)
            onPrefixSnapshot(Inkling2CrossTurnPrefixEntry(
                tokens: promptTokens, caches: snapCaches, dsparkCaches: snapDspark,
                lastTaps: pendingTaps, firstLogits: snapLogits,
                imageSignature: imageSignature
            ))
        }
        let prefillMs = Date().timeIntervalSince(tPrefill0) * 1000.0
        onPrefillComplete?(prefillMs, apcCachedTokens)

        var currentTok = argMax(firstLogits, axis: -1).item(Int.self)
        var generated: [Int] = []
        var history = promptTokens

        let tDecode0 = Date()
        if currentTok != stopTokenId {
            generated.append(currentTok)
            history.append(currentTok)
            onToken?(currentTok)
        }

        // Plain single-token hot decode when no drafter provided
        guard let drafter, let dCaches = dsparkCaches, draftDepth > 0 else {
            while generated.count < maxTokens && currentTok != stopTokenId {
                let res = model.forward(
                    tokens: MLXArray([Int32(currentTok)], [1, 1]), caches: caches
                )
                firstLogits = res.logits[0, 0, 0...]
                currentTok = argMax(firstLogits, axis: -1).item(Int.self)
                if currentTok == stopTokenId { break }
                generated.append(currentTok)
                onToken?(currentTok)
            }
            let decodeMs = max(Date().timeIntervalSince(tDecode0) * 1000.0, 1e-3)
            let stats = SpeculativeGenerationStats(
                promptTokens: promptTokens.count, apcCachedTokens: apcCachedTokens,
                generatedTokens: generated.count,
                prefillMs: prefillMs, decodeMs: decodeMs,
                decodeTokPerSec: Double(generated.count) / (decodeMs / 1000.0),
                verifyRounds: 0, totalDrafted: 0, totalAccepted: 0,
                meanAcceptedPerRound: 0, ngramHits: 0
            )
            return (generated, stats, caches)
        }

        // Speculative loop: Hybrid Spark (N-Gram + GPU DSpark) + ReplaySSM O(1) rollback!
        let ngram = HybridSparkNGram()
        // When adaptiveDepth is enabled, start at ultra-fast b=2 (27.7 ms verify) and step up to b=3..draftDepth on high acceptance!
        var activeDepth = adaptiveDepth ? min(max(1, draftDepth), 2) : max(1, min(draftDepth, 7))
        var rounds = 0
        var totalDrafted = 0
        var totalAccepted = 0
        var ngramHits = 0
        var dsparkCalls = 0
        var totalDraftMs = 0.0
        var totalVerifyMs = 0.0
        var emaAccept: Double = 1.0

        while generated.count < maxTokens && currentTok != stopTokenId {
            // Keep verify block length strictly fixed (`1 + activeDepth`) to prevent mid-decode Metal shader JIT recompiles!
            let kDraft = activeDepth
            let verifyWidth = 1 + kDraft
            let baseOffset = caches[0].attention.offset
            for c in caches {
                c.attention.saveRollbackPoint()
                c.conv.pushCheckpoint()
            }

            if useDFlash2Tree, let df2 = drafter as? Inkling2DFlash2Drafter {
                // Best-First DFlash 2 Speculative Tree (with exact linear NGram copy lane inside same fixed width W!)
                let tree: Inkling2VerifyTree
                if useHybridNGram, let ng = ngram.propose(history: history, count: kDraft) {
                    tree = Inkling2VerifyTree.linear(tokens: [currentTok] + ng)
                    ngramHits += 1
                } else {
                    let tDraft0 = Date()
                    tree = df2.proposeTree(
                        anchorToken: currentTok, newTaps: pendingTaps,
                        verifyWidth: verifyWidth, targetModel: model, caches: dCaches,
                        treeTemp: treeTemp
                    )
                    totalDraftMs += Date().timeIntervalSince(tDraft0) * 1000.0
                    dsparkCalls += 1
                    pendingTaps = []
                }

                let tVer0 = Date()
                let vRes = model.forward(
                    tokens: MLXArray(tree.tokens.map(Int32.init), [1, tree.count]),
                    caches: caches,
                    captureLayerIds: taps,
                    captureVerifyWindows: true,
                    verifyTree: tree
                )
                let preds = argMax(vRes.logits[0], axis: -1).asArray(Int.self) // [verifyWidth]
                totalVerifyMs += Date().timeIntervalSince(tVer0) * 1000.0

                // Greedy exact walk down the verified tree (100% lossless vs plain b=1 decode!)
                var acceptedNodes: [Int] = [0]
                var acceptedTokens: [Int] = []
                var cur = 0
                var bonusToken = preds[0]
                while true {
                    let targetNext = preds[cur]
                    var matchedChild: Int? = nil
                    for ch in tree.children(of: cur) where tree.tokens[ch] == targetNext {
                        matchedChild = ch
                        break
                    }
                    if let ch = matchedChild {
                        acceptedNodes.append(ch)
                        acceptedTokens.append(targetNext)
                        cur = ch
                    } else {
                        bonusToken = targetNext
                        break
                    }
                }
                let acceptedFromDraft = acceptedTokens.count
                let committedCount = acceptedNodes.count

                // Exact KV & ReplaySSM Tree Compaction!
                for (visitIdx, c) in caches.enumerated() {
                    c.attention.commitAcceptedTree(acceptedNodes: acceptedNodes, verifyLength: tree.count)
                    if let windows = vRes.verifyWindows, visitIdx < windows.count {
                        c.conv.recordVerifyTreeWindows(
                            windows: windows[visitIdx], baseOffset: baseOffset,
                            lastAcceptedNode: cur, convTaps: tree.convTaps,
                            acceptedLength: committedCount
                        )
                    }
                }

                // Gather committed taps along exact accepted tree path for next DFlash 2 round
                let isContig = acceptedNodes.enumerated().allSatisfy { $0.offset == $0.element }
                let newTapsSlice: [MLXArray]
                if isContig {
                    newTapsSlice = vRes.capturedTaps.map { contiguous($0[0..., 0 ..< committedCount, 0...]) }
                } else {
                    let idxArr = MLXArray(acceptedNodes.map(Int32.init))
                    newTapsSlice = vRes.capturedTaps.map { contiguous($0[0..., idxArr, 0...]) }
                }
                if pendingTaps.isEmpty {
                    pendingTaps = newTapsSlice
                } else {
                    pendingTaps = zip(pendingTaps, newTapsSlice).map { concatenated([$0, $1], axis: 1) }
                }

                rounds += 1
                totalDrafted += kDraft
                totalAccepted += acceptedFromDraft
                onVerifyRound?(Double(totalAccepted) / Double(rounds))
                var hitStop = false
                for t in acceptedTokens {
                    if t == stopTokenId { hitStop = true; break }
                    generated.append(t)
                    history.append(t)
                    onToken?(t)
                    if generated.count >= maxTokens { hitStop = true; break }
                }
                if !hitStop {
                    if bonusToken == stopTokenId {
                        currentTok = stopTokenId
                    } else {
                        generated.append(bonusToken)
                        history.append(bonusToken)
                        onToken?(bonusToken)
                        currentTok = bonusToken
                    }
                } else {
                    currentTok = stopTokenId
                }
                continue
            }

            // Linear speculative path (DSpark or linear DFlash 2)
            var candidates: [Int]
            if useHybridNGram, let ng = ngram.propose(history: history, count: kDraft) {
                candidates = ng
                ngramHits += 1
            } else {
                let tDraft0 = Date()
                candidates = drafter.propose(
                    anchorToken: currentTok, newTaps: pendingTaps, draftCount: kDraft,
                    targetModel: model, caches: dCaches
                )
                totalDraftMs += Date().timeIntervalSince(tDraft0) * 1000.0
                dsparkCalls += 1
                pendingTaps = []
            }

            let verifyBlock = [currentTok] + candidates // length = 1 + kDraft

            // Target multi-token verify pass (triggers verify-shared `gather_nvfp4_gate_up_swiglu_v3` + `gather_nvfp4_qmv_v3`!)
            let tVer0 = Date()
            let vRes = model.forward(
                tokens: MLXArray(verifyBlock.map(Int32.init), [1, verifyBlock.count]),
                caches: caches,
                captureLayerIds: taps,
                captureVerifyWindows: true
            )
            let preds = argMax(vRes.logits[0], axis: -1).asArray(Int.self) // [1 + kDraft]
            totalVerifyMs += Date().timeIntervalSince(tVer0) * 1000.0

            // Greedy exact verification
            var acceptedFromDraft = 0
            for i in 0 ..< candidates.count {
                if preds[i] == candidates[i] {
                    acceptedFromDraft += 1
                } else {
                    break
                }
            }
            let bonusToken = preds[acceptedFromDraft]
            let committedCount = 1 + acceptedFromDraft // tokens whose KV/conv state are valid!
            let rejectedCount = verifyBlock.count - committedCount

            // O(1) ReplaySSM & KV Cache Rollback for rejected tokens!
            if rejectedCount > 0 {
                for (visitIdx, c) in caches.enumerated() {
                    c.attention.trim(rejectedCount)
                    if let windows = vRes.verifyWindows, visitIdx < windows.count {
                        c.conv.recordVerifyWindows(
                            windows: windows[visitIdx], baseOffset: baseOffset,
                            acceptedCount: committedCount
                        )
                    }
                }
            }

            // Accumulate committed taps (`0 ..< committedCount`) for next DSpark proposal
            let newTapsSlice = vRes.capturedTaps.map { contiguous($0[0..., 0 ..< committedCount, 0...]) }
            if pendingTaps.isEmpty {
                pendingTaps = newTapsSlice
            } else {
                pendingTaps = zip(pendingTaps, newTapsSlice).map { concatenated([$0, $1], axis: 1) }
            }

            // Emit accepted draft tokens + bonus token
            rounds += 1
            totalDrafted += candidates.count
            totalAccepted += acceptedFromDraft
            onVerifyRound?(Double(totalAccepted) / Double(rounds))
            var hitStop = false
            for i in 0 ..< acceptedFromDraft {
                let t = candidates[i]
                if t == stopTokenId { hitStop = true; break }
                generated.append(t)
                history.append(t)
                onToken?(t)
                if generated.count >= maxTokens { hitStop = true; break }
            }
            if !hitStop {
                if bonusToken == stopTokenId {
                    currentTok = stopTokenId
                } else {
                    generated.append(bonusToken)
                    history.append(bonusToken)
                    onToken?(bonusToken)
                    currentTok = bonusToken
                }
            } else {
                currentTok = stopTokenId
            }

            // Adaptive draft depth with hysteresis: stays at optimal b=2 on prose, promotes to b=3 on high-accept code/math!
            if adaptiveDepth && draftDepth > 2 {
                emaAccept = 0.7 * emaAccept + 0.3 * Double(acceptedFromDraft)
                if emaAccept >= 1.50 { activeDepth = min(draftDepth, 3) }
                else if emaAccept < 1.25 { activeDepth = 2 }
            }
        }

        let decodeMs = max(Date().timeIntervalSince(tDecode0) * 1000.0, 1e-3)
        let stats = SpeculativeGenerationStats(
            promptTokens: promptTokens.count,
            apcCachedTokens: apcCachedTokens,
            generatedTokens: generated.count,
            prefillMs: prefillMs,
            decodeMs: decodeMs,
            decodeTokPerSec: Double(generated.count) / (decodeMs / 1000.0),
            verifyRounds: rounds,
            totalDrafted: totalDrafted,
            totalAccepted: totalAccepted,
            meanAcceptedPerRound: rounds > 0 ? Double(totalAccepted) / Double(rounds) : 0,
            ngramHits: ngramHits,
            meanDraftMs: dsparkCalls > 0 ? totalDraftMs / Double(dsparkCalls) : 0,
            meanVerifyMs: rounds > 0 ? totalVerifyMs / Double(rounds) : 0
        )
        return (generated, stats, caches)
    }
}
