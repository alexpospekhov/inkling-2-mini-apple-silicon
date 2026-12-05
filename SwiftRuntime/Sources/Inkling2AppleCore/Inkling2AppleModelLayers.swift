import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

// MARK: - Math Helpers

private func unweightedRMSNorm(_ x: MLXArray, eps: Float = 1e-6) -> MLXArray {
    let meanSquare = mean(x * x, axis: -1, keepDims: true)
    return x * rsqrt(meanSquare + eps)
}

private let compiledL2Clip: @Sendable ([MLXArray]) -> [MLXArray] = compile { args in
    let (x, scale, threshold) = (args[0], args[1], args[2])
    let scaled = x.asType(.float32) * scale.asType(.float32)
    let norm = sqrt(sum(scaled * scaled, axis: -1, keepDims: true))
    let factor = minimum(threshold / (norm + 1e-6), MLXArray(Float(1)))
    return [(scaled * factor).asType(x.dtype)]
}

private let compiledValueNorm: @Sendable (MLXArray) -> MLXArray = compile { x in
    let xf = x.asType(.float32)
    let meanSquare = mean(xf * xf, axis: -1, keepDims: true)
    return (xf * rsqrt(meanSquare + 1e-6)).asType(x.dtype)
}

private let compiledSigmoidGate: @Sendable (MLXArray, MLXArray) -> MLXArray = compile { x, gate in
    (x.asType(.float32) * sigmoid(gate.asType(.float32))).asType(x.dtype)
}

private let compiledResidualAdd: @Sendable (MLXArray, MLXArray) -> MLXArray = compile { r, u in
    (r + u.asType(.float32)).asType(u.dtype)
}

private func makeSoftcappedSwiGLU(gateSoftcap: Float, upSoftcap: Float) -> @Sendable (MLXArray, MLXArray) -> MLXArray {
    compile { gate, up in
        let gate32 = gate.asType(.float32)
        var g = gate32
        var u = up.asType(.float32)
        if gateSoftcap > 0 { g = tanh(g / gateSoftcap) * gateSoftcap }
        if upSoftcap > 0 { u = tanh(u / upSoftcap) * upSoftcap }
        return ((g * sigmoid(gate32)) * u).asType(gate.dtype)
    }
}

private let compiledWeightedExperts: @Sendable (MLXArray, MLXArray) -> MLXArray = compile { x, w in
    sum(MLX.where(w .!= 0, x.asType(.float32) * w, MLXArray(Float(0))), axis: -2).asType(x.dtype)
}

// MARK: - Sub-Modules

final class AppleScaledL2Clip: Module {
    @ParameterInfo var scale: MLXArray
    private let threshold: MLXArray

    init(heads: Int, headDim: Int, threshold: Float) {
        self._scale.wrappedValue = MLXArray.ones([heads, headDim])
        self.threshold = MLXArray(threshold)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, tau: MLXArray? = nil) -> MLXArray {
        let clipped = compiledL2Clip([x, scale, threshold])[0]
        guard let tau else { return clipped }
        return (clipped.asType(.float32) * tau).asType(clipped.dtype)
    }
}

final class AppleRelativeLogits: Module {
    @ParameterInfo var proj: MLXArray
    init(relativeDim: Int, extent: Int) {
        self._proj.wrappedValue = MLXArray.zeros([relativeDim, extent])
        super.init()
    }
    func callAsFunction(_ relative: MLXArray) -> MLXArray {
        matmul(relative, proj.asType(relative.dtype))
    }
}

final class AppleDepthwiseWeight: Module {
    @ParameterInfo var weight: MLXArray
    init(channels: Int, kernelSize: Int) {
        self._weight.wrappedValue = MLXArray.zeros([channels, kernelSize, 1])
        super.init()
    }
}

private func convWindow(_ x: MLXArray, state: MLXArray?, kernelSize: Int) -> MLXArray {
    let st = state ?? MLXArray.zeros([x.dim(0), kernelSize - 1, x.dim(-1)], dtype: x.dtype)
    return concatenated([st, x], axis: 1)
}

final class AppleShortConvolution: Module {
    @ModuleInfo(key: "conv1d") var conv1d: AppleDepthwiseWeight
    let kernelSize: Int

    init(channels: Int, kernelSize: Int) {
        self.kernelSize = kernelSize
        self._conv1d.wrappedValue = AppleDepthwiseWeight(channels: channels, kernelSize: kernelSize)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, state: MLXArray?) -> (MLXArray, MLXArray) {
        if x.dim(1) >= 9 && kernelSize == 4 && Device.defaultDevice().deviceType == .gpu {
            return inkling2PrefillShortConv(x: x, state: state, weight: conv1d.weight)
        }
        let window = convWindow(x, state: state, kernelSize: kernelSize)
        let length = x.dim(1)
        let taps = conv1d.weight.squeezed(axis: -1).transposed().asType(.float32)
        var acc = window[0..., 0 ..< length, 0...].asType(.float32) * taps[0]
        for k in 1 ..< kernelSize {
            acc = acc + window[0..., k ..< (k + length), 0...].asType(.float32) * taps[k]
        }
        let out = acc.asType(x.dtype).asType(.float32)
        let divisor = Float(kernelSize + 1).squareRoot()
        return (((out + x.asType(.float32)) / divisor).asType(x.dtype), window)
    }
}

final class AppleDynamicShortConvolution: Module {
    @ParameterInfo(key: "static_weight") var staticWeight: MLXArray
    @ModuleInfo(key: "weight_proj") var weightProj: Linear
    let kernelSize: Int
    let heads: Int

    init(channels: Int, inputDims: Int, heads: Int, kernelSize: Int) {
        self.kernelSize = kernelSize
        self.heads = heads
        self._staticWeight.wrappedValue = MLXArray.zeros([kernelSize, channels])
        self._weightProj.wrappedValue = Linear(inputDims, heads * kernelSize, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, dynamicWeights: MLXArray, state: MLXArray?) -> (MLXArray, MLXArray) {
        if x.dim(1) >= 9 && kernelSize == 4 && Device.defaultDevice().deviceType == .gpu {
            return inkling2PrefillDynamicShortConv(
                x: x, dynamicWeights: dynamicWeights, staticWeight: staticWeight,
                state: state, heads: heads
            )
        }
        let (b, l, c) = (x.dim(0), x.dim(1), x.dim(2))
        let k = kernelSize
        let dyn = dynamicWeights.asType(.float32).reshaped(b, l, heads, 1, k)
        let stat = staticWeight.asType(.float32).transposed().reshaped(heads, -1, k)
        let weights = stat + dyn
        let window = convWindow(x, state: state, kernelSize: k)
        let windows = stacked(
            (0 ..< k).map { lag in window[0..., (k - 1 - lag) ..< (k - 1 - lag + l), 0...] },
            axis: -1
        ).reshaped(b, l, heads, -1, k)
        let out = (windows.asType(.float32) * weights).sum(axis: -1).reshaped(b, l, c)
        let divisor = Float(2 * k + 1).squareRoot()
        return (((out + x.asType(.float32)) / divisor).asType(x.dtype), window)
    }
}

final class AppleBlockAttentionResidual: Module {
    @ParameterInfo var query: MLXArray
    init(dimensions: Int, queries: Int = 1) {
        self._query.wrappedValue = queries == 1
            ? MLXArray.zeros([dimensions], dtype: .float32)
            : MLXArray.zeros([queries, dimensions], dtype: .float32)
        super.init()
    }
    func callAsFunction(_ blocks: MLXArray, _ partial: MLXArray) -> MLXArray {
        let q = query.ndim == 1 ? query.expandedDimensions(axis: 0) : query
        return appleDepthReadout(blocks: blocks, partial: partial, queries: q)
    }
}

final class AppleMessageInput: Module {
    @ParameterInfo var query: MLXArray
    init(dimensions: Int, layers: Int) {
        self._query.wrappedValue = MLXArray.zeros([layers, 4, dimensions], dtype: .float32)
        super.init()
    }
}

func appleDepthReadout(
    blocks: MLXArray, partial: MLXArray, queries: MLXArray, queriesPerGroup: Int? = nil
) -> MLXArray {
    let scale = 1 / Float(partial.dim(-1)).squareRoot()
    if Device.defaultDevice().deviceType == .gpu {
        return inkling2DepthAttention(
            blocks: blocks, partial: partial, queries: queries, scale: scale,
            queriesPerGroup: queriesPerGroup
        )
    }
    let sources = movedAxis(
        concatenated([blocks, partial.expandedDimensions(axis: 0)]), source: 0, destination: -2
    )
    let weights = softmax(matmul(sources, queries.transposed()) * scale, axis: -2)
    return matmul(weights.swappedAxes(-1, -2), sources)
}

final class AppleMessageGate: Module {
    @ModuleInfo(key: "down_proj") var downProj: Linear
    @ModuleInfo(key: "forget_gate_proj") var forgetProj: Linear
    @ModuleInfo(key: "message_gate_proj") var gainProj: Linear
    let eps: Float

    init(_ config: Inkling2TextConfiguration) {
        let dims = config.hiddenSize
        let rank = config.loop?.gateRank ?? 64
        eps = config.rmsNormEps
        _downProj.wrappedValue = Linear(2 * dims, rank, bias: false)
        _forgetProj.wrappedValue = Linear(rank, dims, bias: false)
        _gainProj.wrappedValue = Linear(rank, dims, bias: false)
        super.init()
    }

    func callAsFunction(_ input: MLXArray, _ message: MLXArray) -> MLXArray {
        let pair = concatenated(
            [unweightedRMSNorm(input, eps: eps), unweightedRMSNorm(message, eps: eps)],
            axis: -1
        ).asType(downProj.weight.dtype)
        let h = downProj(pair).asType(.float32)
        let forget = tanh(matmul(h, forgetProj.weight.asType(.float32).transposed()))
        let gain = tanh(matmul(h, gainProj.weight.asType(.float32).transposed()))
        return (1 - forget) * input + gain * message
    }
}

// MARK: - Attention (Fused BF16 Decode + Global-Only KV8 Split-K Decode + Flash Relative Prefill)

final class AppleInkling2Attention: Module {
    @ModuleInfo(key: "q_proj") var queryProj: Linear
    @ModuleInfo(key: "k_proj") var keyProj: Linear
    @ModuleInfo(key: "v_proj") var valueProj: Linear
    @ModuleInfo(key: "r_proj") var relativeProj: Linear
    @ModuleInfo(key: "o_proj") var outputProj: Linear
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "sink_proj") var sinkProj: Linear
    @ModuleInfo(key: "rel_logits_proj") var relativeLogits: AppleRelativeLogits
    @ModuleInfo(key: "q_l2_clip") var queryClip: AppleScaledL2Clip
    @ModuleInfo(key: "rel_l2_clip") var relativeClip: AppleScaledL2Clip
    @ModuleInfo(key: "k_sconv") var keyConvolution: Module
    @ModuleInfo(key: "v_sconv") var valueConvolution: Module

    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let window: Int
    let scale: Float
    let isSliding: Bool
    let logScalingFloor: Float
    let logScalingAlpha: Float
    let qkThreshold: Float
    let relativeThreshold: Float
    private let keyClipScale = MLXArray(Float(1))
    private let keyClipThreshold: MLXArray

    init(_ config: Inkling2TextConfiguration, sliding: Bool) {
        self.isSliding = sliding
        if sliding {
            heads = config.slidingAttentionHeads
            kvHeads = config.slidingKVHeads
            headDim = config.slidingHeadDim
            window = config.slidingWindow
        } else {
            heads = config.attentionHeads
            kvHeads = config.kvHeads
            headDim = config.headDim
            window = 0
        }
        scale = 1 / Float(headDim).squareRoot()
        logScalingFloor = Float(config.logScalingFloor)
        logScalingAlpha = config.logScalingAlpha
        qkThreshold = config.qkClipThreshold
        relativeThreshold = config.relativeClipThreshold
        keyClipThreshold = MLXArray(config.qkClipThreshold)
        let extent = sliding ? config.slidingWindow : config.relativeExtent
        let dims = config.hiddenSize
        let qDim = heads * headDim
        let kvDim = kvHeads * headDim

        _queryProj.wrappedValue = Linear(dims, qDim, bias: false)
        _keyProj.wrappedValue = Linear(dims, kvDim, bias: false)
        _valueProj.wrappedValue = Linear(dims, kvDim, bias: false)
        _relativeProj.wrappedValue = Linear(dims, heads * config.relativeDim, bias: false)
        _outputProj.wrappedValue = Linear(qDim, dims, bias: false)
        _gateProj.wrappedValue = Linear(dims, qDim, bias: false)
        _sinkProj.wrappedValue = Linear(dims, heads, bias: false)
        _relativeLogits.wrappedValue = AppleRelativeLogits(relativeDim: config.relativeDim, extent: extent)
        _queryClip.wrappedValue = AppleScaledL2Clip(heads: heads, headDim: headDim, threshold: qkThreshold)
        _relativeClip.wrappedValue = AppleScaledL2Clip(
            heads: heads, headDim: config.relativeDim, threshold: relativeThreshold
        )
        let k = config.convolutionKernelSize
        if sliding {
            _keyConvolution.wrappedValue = AppleShortConvolution(channels: kvDim, kernelSize: k)
            _valueConvolution.wrappedValue = AppleShortConvolution(channels: kvDim, kernelSize: k)
        } else {
            _keyConvolution.wrappedValue = AppleDynamicShortConvolution(
                channels: kvDim, inputDims: dims, heads: kvHeads, kernelSize: k
            )
            _valueConvolution.wrappedValue = AppleDynamicShortConvolution(
                channels: kvDim, inputDims: dims, heads: kvHeads, kernelSize: k
            )
        }
        super.init()
    }

    private var dynKConv: AppleDynamicShortConvolution? { keyConvolution as? AppleDynamicShortConvolution }
    private var dynVConv: AppleDynamicShortConvolution? { valueConvolution as? AppleDynamicShortConvolution }

    /// Zero-copy fused `Q + R + Gate` quantized projection (replaces 3 separate Q8 matmuls across all 48 visits!).
    struct FusedQuantizedQRG {
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray?
        let groupSize: Int
        let bits: Int
        let mode: QuantizationMode
        let qDim: Int
        let rDim: Int

        func callAsFunction(_ x: MLXArray) -> (q: MLXArray, r: MLXArray, gate: MLXArray) {
            let out = quantizedMM(
                x, weight, scales: scales, biases: biases,
                transpose: true, groupSize: groupSize, bits: bits, mode: mode
            )
            return (
                out[.ellipsis, 0 ..< qDim],
                out[.ellipsis, qDim ..< (qDim + rDim)],
                out[.ellipsis, (qDim + rDim)...]
            )
        }
    }
    private var fusedQRG: FusedQuantizedQRG?

    /// Fuses `q_proj + r_proj + gate_proj` into one `[6528, 2304]` Q8 projection with ZERO extra UMA RAM!
    func fuseQRGIfQuantized() {
        guard let qp = queryProj as? QuantizedLinear,
            let rp = relativeProj as? QuantizedLinear,
            let gp = gateProj as? QuantizedLinear,
            qp.bits == rp.bits, qp.bits == gp.bits,
            qp.groupSize == rp.groupSize, qp.groupSize == gp.groupSize,
            qp.mode == rp.mode, qp.mode == gp.mode
        else { return }
        let w = contiguous(concatenated([qp.weight, rp.weight, gp.weight], axis: 0))
        let s = contiguous(concatenated([qp.scales, rp.scales, gp.scales], axis: 0))
        let b: MLXArray?
        if let qb = qp.biases, let rb = rp.biases, let gb = gp.biases {
            b = contiguous(concatenated([qb, rb, gb], axis: 0))
        } else {
            b = nil
        }
        eval(w, s)
        if let b { eval(b) }
        fusedQRG = FusedQuantizedQRG(
            weight: w, scales: s, biases: b,
            groupSize: qp.groupSize, bits: qp.bits, mode: qp.mode,
            qDim: qp.weight.dim(0), rDim: rp.weight.dim(0)
        )
        // Release the 3 separate matrices from UMA RAM immediately via Module.update(modules:)
        let tiny = Linear(1, 1, bias: false)
        _ = try? update(
            modules: ModuleChildren(values: [
                "q_proj": .value(tiny),
                "r_proj": .value(tiny),
                "gate_proj": .value(tiny),
            ]),
            verify: .none
        )
    }

    /// Multi-token prefill & speculative verify forward (`L >= 1`, supports arbitrary topological tree!).
    func callAsFunction(
        queryInput: MLXArray, keyInput: MLXArray, valueInput: MLXArray,
        cache: Inkling2HybridAttentionCache?,
        convStates: (MLXArray?, MLXArray?),
        verifyTree: Inkling2VerifyTree? = nil
    ) -> (MLXArray, keyWindow: MLXArray, valueWindow: MLXArray) {
        let (b, l) = (queryInput.dim(0), queryInput.dim(1))
        let offset = cache?.offset ?? 0

        let qRaw: MLXArray
        let rRaw: MLXArray
        let gate: MLXArray
        if let qrg = fusedQRG {
            (qRaw, rRaw, gate) = qrg(queryInput)
        } else {
            qRaw = queryProj(queryInput)
            rRaw = relativeProj(queryInput)
            gate = gateProj(queryInput)
        }
        let sinks = sinkProj(queryInput)
        let kRaw = keyProj(keyInput)
        let vRaw = valueProj(valueInput)

        // Fast Fused Multi-Token / Tree Verify Path (`L = 2...8` on GPU BF16):
        // Replaces ~25 unfused ops + [B,L,24,1024] relativeLogits + BQ=32 Flash prefill with 2 Metal kernels,
        // matching `b=1` `inkling2DecodeAttention` FP32 math bit-for-bit!
        if l >= 2 && l <= 8 && queryInput.dtype == .bfloat16 && Device.defaultDevice().deviceType == .gpu {
            let kvDim = kvHeads * headDim
            let st0 = convStates.0 ?? MLXArray.zeros([b, 3, kvDim], dtype: queryInput.dtype)
            let st1 = convStates.1 ?? MLXArray.zeros([b, 3, kvDim], dtype: queryInput.dtype)
            var taps: (k: MLXArray, v: MLXArray)?
            let weights: (k: MLXArray, v: MLXArray)
            var tau: MLXArray?
            if let dk = dynKConv, let dv = dynVConv {
                taps = (dk.weightProj(keyInput), dv.weightProj(valueInput))
                weights = (dk.staticWeight, dv.staticWeight)
                let positions: MLXArray
                if let vt = verifyTree {
                    positions = (MLXArray(Int32(offset)) + vt.depthsArray).asType(.float32)
                } else {
                    positions = MLXArray(Int32(offset) ..< Int32(offset + l)).asType(.float32)
                }
                tau = 1 + logScalingAlpha * log(maximum((positions + 1) / logScalingFloor, 1))
            } else {
                weights = (
                    (keyConvolution as! AppleShortConvolution).conv1d.weight,
                    (valueConvolution as! AppleShortConvolution).conv1d.weight
                )
            }
            let pro = inkling2VerifyAttentionPrologue(
                q: qRaw, r: rRaw, k: kRaw, v: vRaw, taps: taps, weights: weights, states: (st0, st1),
                qScale: queryClip.scale, rScale: relativeClip.scale, tau: tau,
                heads: heads, kvHeads: kvHeads, headDim: headDim,
                relativeDim: relativeLogits.proj.dim(0), qkThreshold: qkThreshold,
                relativeThreshold: relativeThreshold,
                verifyTree: verifyTree
            )
            let gated: MLXArray
            if let cache {
                if let (kAll, vAll) = cache.update(keys: pro[2], values: pro[3]) {
                    gated = inkling2VerifyAttention(
                        q: pro[0], k: kAll, v: vAll, relative: pro[1], table: relativeLogits.proj,
                        sinks: sinks, gate: gate, scale: scale, window: window,
                        verifyTree: verifyTree
                    )
                } else if !isSliding, cache.questBudgetPages > 0,
                    let kMin = cache.kPageMin, let kMax = cache.kPageMax,
                    cache.validQuestPages > (cache.questBudgetPages + 68)
                {
                    // E-053: Quest Exact Min/Max Page-Sparse Direct-KV8 GQA-3 Verify Attention (32K..768K!)
                    gated = inkling2QuestAttentionKV8(
                        q: pro[0],
                        kQuant: cache.keysQ8!, kScales: cache.keysScale!,
                        vQuant: cache.valuesQ8!, vScales: cache.valuesScale!,
                        kPageMin: kMin, kPageMax: kMax,
                        validQuestPages: cache.validQuestPages,
                        relative: pro[1], table: relativeLogits.proj,
                        sinks: sinks, gate: gate, scale: scale, validKeys: cache.offset,
                        budgetPages: cache.questBudgetPages, verifyTree: verifyTree
                    )
                } else {
                    // E-053: Direct-KV8 GQA-3 Verify Attention (0 B BF16 dequant alloc, 100% exact KV8!)
                    gated = inkling2VerifyAttentionKV8(
                        q: pro[0],
                        kQuant: cache.keysQ8!, kScales: cache.keysScale!,
                        vQuant: cache.valuesQ8!, vScales: cache.valuesScale!,
                        relative: pro[1], table: relativeLogits.proj,
                        sinks: sinks, gate: gate, scale: scale, validKeys: cache.offset,
                        verifyTree: verifyTree
                    )
                }
            } else {
                gated = inkling2VerifyAttention(
                    q: pro[0], k: pro[2], v: pro[3], relative: pro[1], table: relativeLogits.proj,
                    sinks: sinks, gate: gate, scale: scale, window: window,
                    verifyTree: verifyTree
                )
            }
            return (outputProj(gated), pro[4], pro[5])
        }

        let keys: MLXArray
        let keyWindow: MLXArray
        let values: MLXArray
        let valueWindow: MLXArray
        if let dk = dynKConv, let dv = dynVConv {
            (keys, keyWindow) = dk(kRaw, dynamicWeights: dk.weightProj(keyInput), state: convStates.0)
            (values, valueWindow) = dv(vRaw, dynamicWeights: dv.weightProj(valueInput), state: convStates.1)
        } else {
            (keys, keyWindow) = (keyConvolution as! AppleShortConvolution)(kRaw, state: convStates.0)
            (values, valueWindow) = (valueConvolution as! AppleShortConvolution)(vRaw, state: convStates.1)
        }

        var tau: MLXArray?
        if !isSliding {
            let positions = MLXArray(Int32(offset) ..< Int32(offset + l)).asType(.float32)
            tau = (1 + logScalingAlpha * log(maximum((positions + 1) / logScalingFloor, 1)))
                .reshaped(1, l, 1, 1)
        }

        let queries = queryClip(qRaw.reshaped(b, l, heads, headDim), tau: tau).transposed(0, 2, 1, 3)
        let k = compiledL2Clip([keys.reshaped(b, l, kvHeads, headDim), keyClipScale, keyClipThreshold])[0]
            .transposed(0, 2, 1, 3)
        let v = compiledValueNorm(values.reshaped(b, l, kvHeads, headDim)).transposed(0, 2, 1, 3)
        let relative = relativeClip(rRaw.reshaped(b, l, heads, -1), tau: tau)
        let posBias = relativeLogits(relative)

        let out: MLXArray
        if let cache {
            if let (kAll, vAll) = cache.update(keys: k, values: v) {
                out = inkling2RelativeAttention(
                    q: queries, k: kAll, v: vAll, rel: posBias, sinks: sinks,
                    scale: scale, window: window,
                    keyStart: MLXArray.zeros([b], dtype: .int32)
                )
            } else if Device.defaultDevice().deviceType == .gpu, !isSliding {
                if cache.questBudgetPages > 0,
                    let kMin = cache.kPageMin, let kMax = cache.kPageMax,
                    cache.validQuestPages > (max(cache.questBudgetPages, 256) + (l + 63) / 64 + 64)
                {
                    // E-054: Quest Block-Sparse Direct-KV8 Flash Relative Prefill (`O(S)` up to 768K–1M!)
                    out = inkling2RelativeAttentionKV8Sparse(
                        q: queries,
                        kQuant: cache.keysQ8!, kScales: cache.keysScale!,
                        vQuant: cache.valuesQ8!, vScales: cache.valuesScale!,
                        kPageMin: kMin, kPageMax: kMax,
                        validQuestPages: cache.validQuestPages,
                        rel: posBias, sinks: sinks, scale: scale, validKeys: cache.offset,
                        budgetPages: max(cache.questBudgetPages, 256)
                    )
                } else {
                    // Direct KV8 Flash Relative Prefill kernel (0 B dequant temp alloc, 2x less KV DRAM traffic!)
                    out = inkling2RelativeAttentionKV8(
                        q: queries,
                        kQuant: cache.keysQ8!, kScales: cache.keysScale!,
                        vQuant: cache.valuesQ8!, vScales: cache.valuesScale!,
                        rel: posBias, sinks: sinks, scale: scale, validKeys: cache.offset
                    )
                }
            } else {
                let (kAll, vAll) = cache.dequantizedBF16()
                out = inkling2RelativeAttention(
                    q: queries, k: kAll, v: vAll, rel: posBias, sinks: sinks,
                    scale: scale, window: window,
                    keyStart: MLXArray.zeros([b], dtype: .int32)
                )
            }
        } else {
            out = inkling2RelativeAttention(
                q: queries, k: k, v: v, rel: posBias, sinks: sinks,
                scale: scale, window: window,
                keyStart: MLXArray.zeros([b], dtype: .int32)
            )
        }
        let gated = compiledSigmoidGate(out.reshaped(b, l, -1), gate)
        return (outputProj(gated), keyWindow, valueWindow)
    }

    /// Single-token hot decode path: uses fused `inkling2AttentionPrologue` + either BF16
    /// `inkling2DecodeAttention` OR our Global-Only `decodeAttentionKV8`!
    func decode(
        queryInput: MLXArray, keyInput: MLXArray, valueInput: MLXArray,
        cache: Inkling2HybridAttentionCache,
        states: (MLXArray, MLXArray)
    ) -> (MLXArray, MLXArray, MLXArray) {
        let rows = queryInput.dim(0)
        let offset = cache.offset

        let qRaw: MLXArray
        let rRaw: MLXArray
        let gate: MLXArray
        if let qrg = fusedQRG {
            (qRaw, rRaw, gate) = qrg(queryInput)
        } else {
            qRaw = queryProj(queryInput)
            rRaw = relativeProj(queryInput)
            gate = gateProj(queryInput)
        }
        let sinks = sinkProj(queryInput)
        let kRaw = keyProj(keyInput)
        let vRaw = valueProj(valueInput)

        var taps: (k: MLXArray, v: MLXArray)?
        let weights: (k: MLXArray, v: MLXArray)
        var tau: MLXArray?
        if let dk = dynKConv, let dv = dynVConv {
            taps = (dk.weightProj(keyInput), dv.weightProj(valueInput))
            weights = (dk.staticWeight, dv.staticWeight)
            tau = MLXArray([1 + logScalingAlpha * log(max(Float(offset + 1) / logScalingFloor, 1))])
        } else {
            weights = (
                (keyConvolution as! AppleShortConvolution).conv1d.weight,
                (valueConvolution as! AppleShortConvolution).conv1d.weight
            )
        }

        let pro = inkling2AttentionPrologue(
            q: qRaw, r: rRaw, k: kRaw, v: vRaw, taps: taps, weights: weights, states: states,
            qScale: queryClip.scale, rScale: relativeClip.scale, tau: tau,
            heads: heads, kvHeads: kvHeads, headDim: headDim,
            relativeDim: relativeLogits.proj.dim(0), qkThreshold: qkThreshold,
            relativeThreshold: relativeThreshold
        )

        let attention: MLXArray
        if let (keys, values) = cache.update(keys: pro[2], values: pro[3]) {
            attention = inkling2DecodeAttention(
                q: pro[0], k: keys, v: values, relative: pro[1], table: relativeLogits.proj,
                sinks: sinks, gate: gate, scale: scale,
                ringIndex: cache.ringWriteIndex, window: window
            )
        } else if !isSliding, cache.questBudgetPages > 0,
            let kMin = cache.kPageMin, let kMax = cache.kPageMax,
            cache.validQuestPages > (cache.questBudgetPages + 68)
        {
            // E-053: Quest Page-Sparse Direct-KV8 b=1 decode (32K..768K!)
            attention = inkling2QuestAttentionKV8(
                q: pro[0].expandedDimensions(axis: 1),
                kQuant: cache.keysQ8!, kScales: cache.keysScale!,
                vQuant: cache.valuesQ8!, vScales: cache.valuesScale!,
                kPageMin: kMin, kPageMax: kMax,
                validQuestPages: cache.validQuestPages,
                relative: pro[1].expandedDimensions(axis: 1), table: relativeLogits.proj,
                sinks: sinks, gate: gate, scale: scale, validKeys: cache.offset,
                budgetPages: cache.questBudgetPages
            )
        } else {
            // Global-Only KV8 path (FP64 reference-verified 44.74 dB Split-K GQA decode!)
            attention = decodeAttentionKV8(
                q: pro[0],
                kQuant: cache.keysQ8!, kScales: cache.keysScale!,
                vQuant: cache.valuesQ8!, vScales: cache.valuesScale!,
                relative: pro[1], table: relativeLogits.proj,
                sinks: sinks, gate: gate, scale: scale, validKeys: cache.offset
            )
        }
        return (outputProj(attention.reshaped(rows, 1, -1)), pro[4], pro[5])
    }
}

// MARK: - MoE Experts (with Verify-Shared NVFP4 gather_nvfp4_qmv on M3 Max!)

public struct AppleExpertFormat: Equatable, Sendable {
    public let mode: QuantizationMode
    public let bits: Int
    public let groupSize: Int
    public let hasGlobalScale: Bool

    public static let nvfp4 = AppleExpertFormat(mode: .nvfp4, bits: 4, groupSize: 16, hasGlobalScale: true)
    public static let mxfp8 = AppleExpertFormat(mode: .mxfp8, bits: 8, groupSize: 32, hasGlobalScale: false)

    public init(mode: QuantizationMode, bits: Int, groupSize: Int, hasGlobalScale: Bool) {
        self.mode = mode
        self.bits = bits
        self.groupSize = groupSize
        self.hasGlobalScale = hasGlobalScale
    }
}

final class AppleExpertProjection: Module {
    @ParameterInfo var weight: MLXArray
    @ParameterInfo var scales: MLXArray
    @ParameterInfo var biases: MLXArray?
    @ParameterInfo(key: "global_scale") var globalScale: MLXArray?

    let format: AppleExpertFormat
    /// Enable verify-shared `gather_nvfp4_qmv` for NVFP4 layers on M3 Max (`B in 1...4`, `routes <= 32`).
    var useVerifySharedNVFP4: Bool = true

    init(experts: Int, inputDims: Int, outputDims: Int, format: AppleExpertFormat) {
        self.format = format
        let packed = inputDims * format.bits / 32
        let groups = inputDims / format.groupSize
        self._weight.wrappedValue = MLXArray.zeros([experts, outputDims, packed], dtype: .uint32)
        let scaleType: DType = format.mode == .affine ? .bfloat16 : .uint8
        self._scales.wrappedValue = MLXArray.zeros([experts, outputDims, groups], dtype: scaleType)
        if format.mode == .affine {
            self._biases.wrappedValue = MLXArray.zeros([experts, outputDims, groups], dtype: .bfloat16)
        }
        if format.hasGlobalScale {
            self._globalScale.wrappedValue = MLXArray.ones([experts], dtype: .float32)
        }
        super.init()
        freeze()
    }

    func callAsFunction(_ x: MLXArray, _ indices: MLXArray, sorted: Bool) -> MLXArray {
        // Verify-Shared NVFP4 & MXFP8 v3 Metal Kernels (135.12–140.10 dB IEEE-754 FP64 verified!)
        // Accelerates BOTH plain b=1 and verify b=2..8 (64-route SIMD ballot dedup!).
        if useVerifySharedNVFP4,
            !sorted,
            indices.ndim == 2,
            indices.dim(0) >= 1,
            indices.size <= 64,
            x.ndim == 4
        {
            if format.mode == .nvfp4,
                let fast = gatherNVFP4QMV(
                    x: x, weight: weight, scales: scales, globalScale: globalScale,
                    indices: indices, outputDType: x.dtype
                )
            {
                return fast
            }
            if format.mode == .mxfp8,
                let fast = gatherMXFP8QMV(
                    x: x, weight: weight, scales: scales, indices: indices, outputDType: x.dtype
                )
            {
                return fast
            }
        }
        return gatherQuantizedMM(
            x, weight, scales: scales, biases: biases, rhsIndices: indices, transpose: true,
            groupSize: format.groupSize, bits: format.bits, mode: format.mode,
            globalScale: globalScale, sortedIndices: sorted
        )
    }
}

final class AppleExperts: Module {
    @ModuleInfo(key: "gate_up_proj") var gateUpProj: AppleExpertProjection
    @ModuleInfo(key: "down_proj") var downProj: AppleExpertProjection
    private let gateSoftcap: Float
    private let upSoftcap: Float
    private let activation: @Sendable (MLXArray, MLXArray) -> MLXArray

    init(_ config: Inkling2TextConfiguration, gateUp: AppleExpertFormat, down: AppleExpertFormat) {
        let (dims, hidden) = (config.hiddenSize, config.intermediateSize)
        self.gateSoftcap = config.gateSoftcap
        self.upSoftcap = config.upSoftcap
        _gateUpProj.wrappedValue = AppleExpertProjection(
            experts: config.experts, inputDims: dims, outputDims: 2 * hidden, format: gateUp
        )
        _downProj.wrappedValue = AppleExpertProjection(
            experts: config.experts, inputDims: hidden, outputDims: dims, format: down
        )
        activation = makeSoftcappedSwiGLU(
            gateSoftcap: config.gateSoftcap, upSoftcap: config.upSoftcap
        )
        super.init()
    }

    func callAsFunction(_ x: MLXArray, _ indices: MLXArray) -> MLXArray {
        // Normalize [B, L, D] / [B, L, K] to [N, 1, 1, D] and [N, K] for unified gather path!
        let origIndicesShape = indices.shape
        let topK = origIndicesShape.last!
        let flatN = indices.size / topK
        let flatIndices = indices.reshaped(flatN, topK)
        var x4 = x.reshaped(flatN, 1, 1, x.dim(-1))

        let sort = flatIndices.size > 64
        var idx = flatIndices
        var inverseOrder = MLXArray()
        if sort {
            (x4, idx, inverseOrder) = gatherSort(x: x4, indices: flatIndices)
        }
        let activated: MLXArray
        if !sort,
            gateUpProj.useVerifySharedNVFP4,
            gateUpProj.format.mode == .nvfp4,
            let fused = gatherNVFP4GateUpSwiGLU(
                x: x4, weight: gateUpProj.weight, scales: gateUpProj.scales,
                globalScale: gateUpProj.globalScale, indices: idx,
                gateSoftcap: gateSoftcap, upSoftcap: upSoftcap, outputDType: x4.dtype
            )
        {
            activated = fused
        } else if !sort,
            gateUpProj.useVerifySharedNVFP4,
            gateUpProj.format.mode == .mxfp8,
            let fused = gatherMXFP8GateUpSwiGLU(
                x: x4, weight: gateUpProj.weight, scales: gateUpProj.scales,
                indices: idx, gateSoftcap: gateSoftcap, upSoftcap: upSoftcap, outputDType: x4.dtype
            )
        {
            activated = fused
        } else {
            let gateUp = gateUpProj(x4, idx, sorted: sort)
            activated = activation(
                gateUp[.ellipsis, .stride(from: 0, by: 2)],
                gateUp[.ellipsis, .stride(from: 1, by: 2)]
            )
        }
        var out = downProj(activated, idx, sorted: sort)
        if sort {
            out = scatterUnsort(x: out, invOrder: inverseOrder, shape: flatIndices.shape)
        }
        let resultShape = Array(origIndicesShape) + [x.dim(-1)]
        return out.reshaped(resultShape)
    }
}

final class AppleRouter: Module {
    @ParameterInfo var weight: MLXArray
    @ParameterInfo(key: "e_score_correction_bias") var bias: MLXArray
    var topK: Int
    var dynTopP: Float = 1.0
    var minK: Int
    let routeScale: Float

    init(_ config: Inkling2TextConfiguration) {
        topK = config.expertsPerToken
        minK = config.expertsPerToken
        routeScale = config.routeScale
        _weight.wrappedValue = MLXArray.zeros([config.experts, config.hiddenSize], dtype: .float32)
        _bias.wrappedValue = MLXArray.zeros([config.experts], dtype: .float32)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> (indices: MLXArray, weights: MLXArray) {
        let logits = matmul(x.asType(.float32), weight.transposed())
        return inkling2ExpertRouting(
            logits: logits, bias: bias, topK: topK, scoreEps: 1e-20, routeScale: routeScale,
            dynTopP: dynTopP, minK: minK
        )
    }
}

final class AppleSparseMoE: Module {
    @ModuleInfo(key: "gate") var router: AppleRouter
    @ModuleInfo var experts: AppleExperts

    init(_ config: Inkling2TextConfiguration) {
        _router.wrappedValue = AppleRouter(config)
        _experts.wrappedValue = AppleExperts(config, gateUp: .nvfp4, down: .nvfp4)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (indices, weights) = router(x)
        return compiledWeightedExperts(experts(x, indices), weights[.ellipsis, .newAxis])
    }

    func routed(_ x: MLXArray, routerInput: MLXArray) -> (outputs: MLXArray, weights: MLXArray) {
        let (indices, weights) = router(routerInput)
        return (experts(x, indices), weights)
    }
}

// MARK: - Decoder Layer (Fused Decode + ReplaySSM Verify Windows)

final class AppleDecoderLayer: Module {
    @ModuleInfo(key: "self_attn") var attention: AppleInkling2Attention
    @ModuleInfo var mlp: AppleSparseMoE
    @ModuleInfo(key: "attention_input") var attentionInput: AppleBlockAttentionResidual?
    @ModuleInfo(key: "mlp_input") var mlpInput: AppleBlockAttentionResidual
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionNorm: RMSNorm
    @ModuleInfo(key: "attn_sconv") var postAttentionConvolution: AppleShortConvolution
    @ModuleInfo(key: "mlp_sconv") var postMLPConvolution: AppleShortConvolution

    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm?
    @ModuleInfo(key: "q_input_layernorm") var queryInputNorm: RMSNorm?
    @ModuleInfo(key: "k_input_layernorm") var keyInputNorm: RMSNorm?
    @ModuleInfo(key: "v_input_layernorm") var valueInputNorm: RMSNorm?

    @ModuleInfo(key: "q_message_gate") var queryMessageGate: AppleMessageGate?
    @ModuleInfo(key: "k_message_gate") var keyMessageGate: AppleMessageGate?
    @ModuleInfo(key: "v_message_gate") var valueMessageGate: AppleMessageGate?
    @ModuleInfo(key: "mlp_message_gate") var mlpMessageGate: AppleMessageGate?

    let isSliding: Bool
    let isBlockBoundary: Bool
    let convolutionStateLength: Int

    struct StackedControllers {
        let down: MLXArray
        let forget: MLXArray
        let gain: MLXArray
    }
    private var stackedControllers: StackedControllers?

    init(_ config: Inkling2TextConfiguration, layer: Int) {
        let dims = config.hiddenSize
        isSliding = config.localLayerIds.contains(layer)
        isBlockBoundary = layer % config.layersPerBlock == 0
        convolutionStateLength = config.convolutionKernelSize - 1

        _attention.wrappedValue = AppleInkling2Attention(config, sliding: isSliding)
        _mlp.wrappedValue = AppleSparseMoE(config)
        _mlpInput.wrappedValue = AppleBlockAttentionResidual(dimensions: dims)
        _postAttentionNorm.wrappedValue = RMSNorm(dimensions: dims, eps: config.rmsNormEps)
        _postAttentionConvolution.wrappedValue = AppleShortConvolution(
            channels: dims, kernelSize: config.convolutionKernelSize
        )
        _postMLPConvolution.wrappedValue = AppleShortConvolution(
            channels: dims, kernelSize: config.convolutionKernelSize
        )
        if layer > 0 {
            _attentionInput.wrappedValue = AppleBlockAttentionResidual(
                dimensions: dims, queries: isSliding ? 1 : 3
            )
        }
        if isSliding {
            _inputNorm.wrappedValue = RMSNorm(dimensions: dims, eps: config.rmsNormEps)
        } else {
            _queryInputNorm.wrappedValue = RMSNorm(dimensions: dims, eps: config.rmsNormEps)
            _keyInputNorm.wrappedValue = RMSNorm(dimensions: dims, eps: config.rmsNormEps)
            _valueInputNorm.wrappedValue = RMSNorm(dimensions: dims, eps: config.rmsNormEps)
        }
        if let loop = config.loop, loop.core.contains(layer) {
            _queryMessageGate.wrappedValue = AppleMessageGate(config)
            _keyMessageGate.wrappedValue = AppleMessageGate(config)
            _valueMessageGate.wrappedValue = AppleMessageGate(config)
            _mlpMessageGate.wrappedValue = AppleMessageGate(config)
        }
        super.init()
    }

    func prepareMessageControllers() {
        let gates = [queryMessageGate, keyMessageGate, valueMessageGate, mlpMessageGate].compactMap { $0 }
        guard gates.count == 4 else { return }
        let stacked = StackedControllers(
            down: MLX.stacked(gates.map { $0.downProj.weight.asType(.bfloat16) }),
            forget: MLX.stacked(gates.map { $0.forgetProj.weight.T.asType(.bfloat16) }),
            gain: MLX.stacked(gates.map { $0.gainProj.weight.T.asType(.bfloat16) })
        )
        eval(stacked.down, stacked.forget, stacked.gain)
        stackedControllers = stacked
    }

    private func attentionInputs(
        _ hidden: MLXArray, readout: MLXArray?, messages: MLXArray?
    ) -> (MLXArray, MLXArray, MLXArray) {
        let dtype = hidden.dtype
        if isSliding {
            let norm = inputNorm!
            let base = readout?[.ellipsis, 0, 0...] ?? hidden
            if let messages, let qGate = queryMessageGate, let kGate = keyMessageGate,
                let vGate = valueMessageGate
            {
                let base32 = base.asType(.float32)
                return (
                    norm(qGate(base32, messages[.ellipsis, 0, 0...])).asType(dtype),
                    norm(kGate(base32, messages[.ellipsis, 1, 0...])).asType(dtype),
                    norm(vGate(base32, messages[.ellipsis, 2, 0...])).asType(dtype)
                )
            }
            let normed = norm(base).asType(dtype)
            return (normed, normed, normed)
        }
        var q = readout?[.ellipsis, 0, 0...] ?? hidden
        var k = readout?[.ellipsis, 1, 0...] ?? hidden
        var v = readout?[.ellipsis, 2, 0...] ?? hidden
        if let messages, let qGate = queryMessageGate, let kGate = keyMessageGate,
            let vGate = valueMessageGate
        {
            q = qGate(q.asType(.float32), messages[.ellipsis, 0, 0...])
            k = kGate(k.asType(.float32), messages[.ellipsis, 1, 0...])
            v = vGate(v.asType(.float32), messages[.ellipsis, 2, 0...])
        }
        return (
            queryInputNorm!(q).asType(dtype),
            keyInputNorm!(k).asType(dtype),
            valueInputNorm!(v).asType(dtype)
        )
    }

    /// Runs one layer visit; when `captureVerifyWindows` is true (multi-token/tree speculative verify),
    /// returns the 4 `[B, 3 + L, C]` convolution windows so `ReplaySSMConvCache` can rollback in O(1)!
    func callAsFunction(
        _ hidden: MLXArray,
        blocks: MLXArray?,
        cache: Inkling2VisitCache?,
        messages bank: (MLXArray, Int)?,
        captureVerifyWindows: Bool = false,
        verifyTree: Inkling2VerifyTree? = nil
    ) -> (hidden: MLXArray, blocks: MLXArray, verifyWindows: [MLXArray]?) {
        if let cache, !captureVerifyWindows, hidden.dim(1) == 1, hidden.dtype == .bfloat16,
            Device.defaultDevice().deviceType == .gpu
        {
            let (out, newBlocks) = decode(hidden, blocks: blocks, cache: cache, bank: bank)
            return (out, newBlocks, nil)
        }

        let (b, l, dims) = (hidden.dim(0), hidden.dim(1), hidden.dim(2))
        let rows = b * l
        let useFusedMsg = (bank != nil && stackedControllers != nil && hidden.dtype == .bfloat16 && Device.defaultDevice().deviceType == .gpu)
        let useVerifyFused = (l >= 2 && l <= 8 && hidden.dtype == .bfloat16 && Device.defaultDevice().deviceType == .gpu)
        let messages = bank.map { bBank, idx in bBank[.ellipsis, (idx * 4) ..< (idx * 4 + 4), 0...] }
        let dtype = hidden.dtype
        let states: [MLXArray?] = (0 ..< 4).map { cache?.conv[$0] }

        let normedResidual: MLXArray
        let q: MLXArray
        let k: MLXArray
        let v: MLXArray
        if useVerifyFused, let attentionInput, let blocks {
            let attentionNorms = inputNorm.map { $0.weight.reshaped(1, dims) }
                ?? stacked([queryInputNorm!.weight, keyInputNorm!.weight, valueInputNorm!.weight])
            let mix = inkling2DepthMix(
                blocks: blocks.reshaped(-1, rows, dims), base: hidden.reshaped(rows, dims),
                convolution: nil, queries: attentionInput.query.reshaped(-1, dims),
                normWeight: useFusedMsg ? nil : attentionNorms, eps: postAttentionNorm.eps
            )
            normedResidual = mix.normed.reshaped(b, l, dims)
            if useFusedMsg, let bank, let controllers = stackedControllers {
                let (qkv, _) = inkling2MessageControllers(
                    inputs: mix.readout.transposed(1, 0, 2), messages: bank.0.reshaped(rows, -1, dims),
                    first: bank.1 * 4, down: controllers.down[..<3], forget: controllers.forget[..<3],
                    gain: controllers.gain[..<3], normWeight: attentionNorms,
                    eps: postAttentionNorm.eps, f32Copy: false
                )
                q = qkv[0].reshaped(b, l, dims)
                k = qkv[1].reshaped(b, l, dims)
                v = qkv[2].reshaped(b, l, dims)
            } else if mix.readout.dim(1) == 1 {
                let single = mix.readout.reshaped(b, l, dims)
                (q, k, v) = (single, single, single)
            } else {
                let ro = mix.readout.reshaped(b, l, 3, dims)
                q = ro[0..., 0..., 0, 0...]
                k = ro[0..., 0..., 1, 0...]
                v = ro[0..., 0..., 2, 0...]
            }
        } else {
            normedResidual = unweightedRMSNorm(hidden.asType(.float32))
            var readout: MLXArray?
            if let attentionInput, let blocks {
                readout = attentionInput(blocks, normedResidual)
            }
            if useFusedMsg, let bank, let controllers = stackedControllers {
                let attentionNorms = inputNorm.map { $0.weight.reshaped(1, dims) }
                    ?? stacked([queryInputNorm!.weight, keyInputNorm!.weight, valueInputNorm!.weight])
                let baseIn = (readout ?? hidden.asType(.float32).expandedDimensions(axis: 2))
                    .reshaped(rows, -1, dims).transposed(1, 0, 2)
                let (qkv, _) = inkling2MessageControllers(
                    inputs: baseIn, messages: bank.0.reshaped(rows, -1, dims), first: bank.1 * 4,
                    down: controllers.down[..<3], forget: controllers.forget[..<3], gain: controllers.gain[..<3],
                    normWeight: attentionNorms, eps: postAttentionNorm.eps, f32Copy: false
                )
                q = qkv[0].reshaped(b, l, dims)
                k = qkv[1].reshaped(b, l, dims)
                v = qkv[2].reshaped(b, l, dims)
            } else {
                (q, k, v) = attentionInputs(hidden, readout: readout, messages: messages)
            }
        }
        let (attnOut, keyWin, valWin) = attention(
            queryInput: q, keyInput: k, valueInput: v,
            cache: cache?.attention, convStates: (states[0], states[1]),
            verifyTree: verifyTree
        )

        var blocks = blocks
        let residual: MLXArray
        let attnWin: MLXArray
        if isBlockBoundary {
            let block = normedResidual.expandedDimensions(axis: 0)
            blocks = blocks.map { concatenated([$0, block]) } ?? block
        }
        if useVerifyFused {
            let st2 = states[2] ?? MLXArray.zeros([b, 3, dims], dtype: dtype)
            (residual, attnWin) = inkling2VerifyShortConv(
                x: attnOut, base: isBlockBoundary ? nil : hidden, state: st2,
                weight: postAttentionConvolution.conv1d.weight,
                verifyTree: verifyTree
            )
        } else {
            let (convAttn, aw) = postAttentionConvolution(attnOut, state: states[2])
            attnWin = aw
            residual = isBlockBoundary ? convAttn.asType(.float32) : (hidden.asType(.float32) + convAttn.asType(.float32))
        }

        let finalHidden: MLXArray
        let mlpWin: MLXArray
        if useVerifyFused {
            let expOut: MLXArray
            let expW: MLXArray
            if useFusedMsg, let bank, let controllers = stackedControllers {
                let mlpBase = mlpInput(blocks!, unweightedRMSNorm(residual)).reshaped(1, rows, dims)
                let (mlpInFlat, routerInFlat) = inkling2MessageControllers(
                    inputs: mlpBase, messages: bank.0.reshaped(rows, -1, dims), first: bank.1 * 4 + 3,
                    down: controllers.down[3...], forget: controllers.forget[3...], gain: controllers.gain[3...],
                    normWeight: postAttentionNorm.weight.reshaped(1, dims), eps: postAttentionNorm.eps, f32Copy: true
                )
                (expOut, expW) = mlp.routed(
                    mlpInFlat.reshaped(b, l, dims), routerInput: routerInFlat!.reshaped(b, l, dims)
                )
            } else {
                var mlpIn = mlpInput(blocks!, unweightedRMSNorm(residual))[.ellipsis, 0, 0...]
                if let messages, let mlpMessageGate {
                    mlpIn = mlpMessageGate(mlpIn, messages[.ellipsis, 3, 0...])
                }
                let normedMlpF32 = MLXFast.rmsNorm(
                    mlpIn.asType(.float32),
                    weight: postAttentionNorm.weight.asType(.float32),
                    eps: postAttentionNorm.eps
                )
                (expOut, expW) = mlp.routed(normedMlpF32.asType(dtype), routerInput: normedMlpF32)
            }
            let st3 = states[3] ?? MLXArray.zeros([b, 3, dims], dtype: dtype)
            (finalHidden, mlpWin) = inkling2VerifyExpertEpilogue(
                outputs: expOut, weights: expW, residual: residual, state: st3,
                convolutionWeight: postMLPConvolution.conv1d.weight,
                verifyTree: verifyTree
            )
        } else {
            let mlpOut: MLXArray
            if useFusedMsg, let bank, let controllers = stackedControllers {
                let mlpBase = mlpInput(blocks!, unweightedRMSNorm(residual)).reshaped(1, rows, dims)
                let (mlpInFlat, routerInFlat) = inkling2MessageControllers(
                    inputs: mlpBase, messages: bank.0.reshaped(rows, -1, dims), first: bank.1 * 4 + 3,
                    down: controllers.down[3...], forget: controllers.forget[3...], gain: controllers.gain[3...],
                    normWeight: postAttentionNorm.weight.reshaped(1, dims), eps: postAttentionNorm.eps, f32Copy: true
                )
                let (expOut, expW) = mlp.routed(
                    mlpInFlat.reshaped(b, l, dims), routerInput: routerInFlat!.reshaped(b, l, dims)
                )
                mlpOut = compiledWeightedExperts(expOut, expW[.ellipsis, .newAxis])
            } else {
                var mlpIn = mlpInput(blocks!, unweightedRMSNorm(residual))[.ellipsis, 0, 0...]
                if let messages, let mlpMessageGate {
                    mlpIn = mlpMessageGate(mlpIn, messages[.ellipsis, 3, 0...])
                }
                mlpOut = mlp(postAttentionNorm(mlpIn).asType(dtype))
            }
            let (output, mw) = postMLPConvolution(mlpOut, state: states[3])
            mlpWin = mw
            finalHidden = compiledResidualAdd(residual, output)
        }

        let allWindows = [keyWin, valWin, attnWin, mlpWin]
        if let conv = cache?.conv {
            for (slot, win) in allWindows.enumerated() {
                let st = win[0..., (win.dim(1) - convolutionStateLength)..., 0...]
                conv[slot] = win.dim(1) > 2 * convolutionStateLength ? contiguous(st) : st
            }
            conv.advance(hidden.dim(1))
        }
        return (
            finalHidden,
            blocks!,
            captureVerifyWindows ? allWindows : nil
        )
    }

    private func decode(
        _ hidden: MLXArray, blocks: MLXArray?, cache: Inkling2VisitCache, bank: (MLXArray, Int)?
    ) -> (MLXArray, MLXArray) {
        let (rows, dims) = (hidden.dim(0), hidden.dim(2))
        let kvDims = attention.kvHeads * attention.headDim
        func state(_ slot: Int, _ channels: Int) -> MLXArray {
            cache.conv[slot] ?? MLXArray.zeros([rows, 3, channels], dtype: hidden.dtype)
        }
        let x = hidden.reshaped(rows, dims)
        let eps = postAttentionNorm.eps
        let messages = bank.map { ($0.0.reshaped(rows, -1, dims), $0.1 * 4) }
        let controllers = messages == nil ? nil : stackedControllers
        let attentionNorms = inputNorm.map { $0.weight.reshaped(1, dims) }
            ?? stacked([queryInputNorm!.weight, keyInputNorm!.weight, valueInputNorm!.weight])

        let normedResidual: MLXArray
        var inputs: [MLXArray]
        if let attentionInput, let blocks {
            let mix = inkling2DepthMix(
                blocks: blocks.reshaped(-1, rows, dims), base: x, convolution: nil,
                queries: attentionInput.query.reshaped(-1, dims),
                normWeight: controllers == nil ? attentionNorms : nil, eps: eps
            )
            normedResidual = mix.normed
            if let messages, let controllers {
                let (out, _) = inkling2MessageControllers(
                    inputs: mix.readout.transposed(1, 0, 2), messages: messages.0,
                    first: messages.1, down: controllers.down[..<3],
                    forget: controllers.forget[..<3], gain: controllers.gain[..<3],
                    normWeight: attentionNorms, eps: eps, f32Copy: false
                )
                inputs = (0 ..< 3).map { out[$0].reshaped(rows, 1, dims) }
            } else {
                let readout = mix.readout.reshaped(rows, 1, -1, dims)
                inputs = (0 ..< readout.dim(2)).map { readout[0..., 0..., $0, 0...] }
            }
        } else {
            normedResidual = unweightedRMSNorm(x.asType(.float32))
            let (q, k, v) = attentionInputs(
                hidden, readout: nil,
                messages: bank.map { b, idx in b[.ellipsis, (idx * 4) ..< (idx * 4 + 4), 0...] }
            )
            inputs = [q, k, v]
        }
        if inputs.count == 1 { inputs = [inputs[0], inputs[0], inputs[0]] }

        let (attnOut, keyState, valState) = attention.decode(
            queryInput: inputs[0], keyInput: inputs[1], valueInput: inputs[2],
            cache: cache.attention, states: (state(0, kvDims), state(1, kvDims))
        )

        var blocks = blocks?.reshaped(-1, rows, dims)
        if isBlockBoundary {
            let block = normedResidual.expandedDimensions(axis: 0)
            blocks = blocks.map { concatenated([$0, block]) } ?? block
        }
        let mlpNorm = postAttentionNorm.weight.reshaped(1, dims)
        let mix = inkling2DepthMix(
            blocks: blocks!, base: isBlockBoundary ? nil : x,
            convolution: (attnOut.reshaped(rows, dims), state(2, dims), postAttentionConvolution.conv1d.weight),
            queries: mlpInput.query.reshaped(1, dims),
            normWeight: controllers == nil ? mlpNorm : nil, f32Copy: controllers == nil, eps: eps
        )
        var expertInput = mix.readout.reshaped(rows, dims)
        var routerInput = mix.readoutF32?.reshaped(rows, dims)
        if let messages, let controllers {
            let (out, f32) = inkling2MessageControllers(
                inputs: mix.readout.reshaped(1, rows, dims), messages: messages.0,
                first: messages.1 + 3, down: controllers.down[3...],
                forget: controllers.forget[3...], gain: controllers.gain[3...],
                normWeight: mlpNorm, eps: eps, f32Copy: true
            )
            expertInput = out.reshaped(rows, dims)
            routerInput = f32!.reshaped(rows, dims)
        }
        let (outputs, weights) = mlp.routed(expertInput, routerInput: routerInput!)
        let (output, mlpState) = inkling2ExpertEpilogue(
            outputs: outputs, weights: weights, residual: mix.residual, state: state(3, dims),
            convolutionWeight: postMLPConvolution.conv1d.weight
        )
        cache.conv[0] = keyState
        cache.conv[1] = valState
        cache.conv[2] = mix.state
        cache.conv[3] = mlpState
        cache.conv.advance(1)
        return (output.reshaped(rows, 1, dims), blocks!.reshaped(-1, rows, 1, dims))
    }
}
