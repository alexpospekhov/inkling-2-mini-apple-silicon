import Foundation
import MLX
import MLXNN

// MARK: - Unified Speculative Drafter Protocol (DSpark + DFlash 2)

public protocol Inkling2SpecDrafter: AnyObject {
    var targetLayerIds: [Int] { get }
    var drafterName: String { get }
    func newCaches() -> [DSparkKVCache]
    func ingestContext(newTaps: [MLXArray], caches: [DSparkKVCache])
    func propose(
        anchorToken: Int,
        newTaps: [MLXArray],
        draftCount: Int,
        targetModel: Inkling2AppleModel,
        caches: [DSparkKVCache]
    ) -> [Int]
}

extension Inkling2DSparkDrafter: Inkling2SpecDrafter {
    public var targetLayerIds: [Int] { config.targetLayerIds }
    public var drafterName: String { "DSpark" }
}

// MARK: - DFlash 2 Configuration (`incoai/Inkling-2-Mini-DFlash2`, Apache-2.0)

public struct Inkling2DFlash2Config: Sendable {
    public let hiddenSize: Int = 2304
    public let numHiddenLayers: Int = 5
    public let numAttentionHeads: Int = 32
    public let numKeyValueHeads: Int = 8
    public let headDim: Int = 128
    public let intermediateSize: Int = 6912
    public let rmsNormEps: Float = 1e-6
    public let ropeTheta: Float = 10_000.0
    public let slidingWindowSize: Int = 2048
    public let blockSize: Int = 8
    public let maskTokenId: Int = 200_056
    public let convGroupSize: Int = 16
    public let convKernelSize: Int = 2
    public let selectorRank: Int = 256
    public let selectorTopK: Int = 16
    public let targetLayerIds: [Int] = [5, 23, 41, 48]

    public init() {}
}

// MARK: - DFlash 2 Submodules (Fused Metal Dynamic Conv + Fused Q4 QKV/GateUp + MLXFast.rmsNorm)

private let df2GroupedDynConvSource = """
    const uint i = thread_position_in_grid.x;
    const uint bt = i / D;
    const uint d = i % D;
    const uint t = bt % L;
    const uint g = d / GS;
    const float x0 = float(hidden[size_t(bt) * D + d]);
    const float d0 = float(dyn[(size_t(bt) * 2 + 0) * G + g]);
    float acc = (float(base[d]) + d0) * x0;
    if (t > 0) {
        const float x1 = float(hidden[size_t(bt - 1) * D + d]);
        const float d1 = float(dyn[(size_t(bt) * 2 + 1) * G + g]);
        acc += (float(base[D + d]) + d1) * x1;
    }
    const T conv_bf = T(acc);
    if (HAS_RES) {
        out[size_t(bt) * D + d] = T(float(residual[size_t(bt) * D + d]) + float(conv_bf));
    } else {
        out[size_t(bt) * D + d] = conv_bf;
    }
"""

private final class DFlash2CustomKernels: @unchecked Sendable {
    static let shared = DFlash2CustomKernels()
    let groupedDynConv: MLXFast.MLXFastKernel

    private init() {
        groupedDynConv = MLXFast.metalKernel(
            name: "df2_grouped_dyn_conv",
            inputNames: ["hidden", "dyn", "base", "residual"],
            outputNames: ["out"],
            source: df2GroupedDynConvSource
        )
    }
}

private func df2RMS(_ x: MLXArray, weight: MLXArray, eps: Float) -> MLXArray {
    MLXFast.rmsNorm(x, weight: weight, eps: eps)
}

func df2GroupedDynamicConv(
    _ hidden: MLXArray, dynamic: MLXArray, base: MLXArray, groupSize: Int, residual: MLXArray? = nil
) -> MLXArray {
    let b = hidden.dim(0)
    let length = hidden.dim(1)
    let d = hidden.dim(2)
    let groups = d / groupSize
    if Device.defaultDevice().deviceType == .gpu {
        let dummy = MLXArray.zeros([1], dtype: hidden.dtype)
        return DFlash2CustomKernels.shared.groupedDynConv(
            [
                contiguous(hidden),
                contiguous(dynamic.reshaped(b, length, 2, groups)),
                contiguous(base.reshaped(2, d)),
                residual.map { contiguous($0) } ?? dummy,
            ],
            template: [
                ("T", hidden.dtype), ("D", d), ("L", length),
                ("G", groups), ("GS", groupSize), ("HAS_RES", residual != nil),
            ],
            grid: (b * length * d, 1, 1),
            threadGroup: (min(256, d), 1, 1),
            outputShapes: [[b, length, d]],
            outputDTypes: [hidden.dtype]
        )[0]
    }
    let blocks = hidden.asType(.float32).reshaped(b, length, groups, groupSize)
    let dyn = dynamic.asType(.float32).reshaped(b, length, 2, groups, 1)
    let b0 = base[0].asType(.float32).reshaped(1, 1, groups, groupSize)
    var out = (b0 + dyn[0..., 0..., 0, 0..., 0...]) * blocks
    if length > 1 {
        let zero = MLXArray.zeros([b, 1, groups, groupSize], dtype: .float32)
        let prev = concatenated([zero, blocks[0..., 0 ..< (length - 1), 0..., 0...]], axis: 1)
        let b1 = base[1].asType(.float32).reshaped(1, 1, groups, groupSize)
        out = out + (b1 + dyn[0..., 0..., 1, 0..., 0...]) * prev
    }
    let convBF = out.reshaped(b, length, d).asType(.bfloat16)
    if let res = residual {
        return (res.asType(.float32) + convBF.asType(.float32)).asType(.bfloat16)
    }
    return convBF
}

final class DFlash2DynamicConv: Module {
    @ParameterInfo(key: "base_kernel") var baseKernel: MLXArray
    @ModuleInfo(key: "kernel_projection") var kernelProjection: Linear
    let groupSize: Int
    let kernelSize: Int
    private var basePre: MLXArray?
    private var basePost: MLXArray?

    init(hiddenSize: Int, kernelSize: Int, groupSize: Int) {
        self.groupSize = groupSize
        self.kernelSize = kernelSize
        let groups = hiddenSize / groupSize
        _baseKernel.wrappedValue = MLXArray.zeros([2, kernelSize, hiddenSize], dtype: .bfloat16)
        _kernelProjection.wrappedValue = Linear(hiddenSize, 2 * kernelSize * groups, bias: false)
        super.init()
    }

    func prepareBases() {
        basePre = contiguous(baseKernel[0])
        basePost = contiguous(baseKernel[1])
        if let pre = basePre, let post = basePost { eval(pre, post) }
    }

    func prepare(_ hidden: MLXArray) -> (MLXArray, MLXArray) {
        let groups = hidden.dim(-1) / groupSize
        let dyn = kernelProjection(hidden).reshaped(hidden.dim(0), hidden.dim(1), 2, kernelSize, groups)
        let pre = df2GroupedDynamicConv(
            hidden, dynamic: dyn[0..., 0..., 0, 0..., 0...],
            base: basePre ?? baseKernel[0], groupSize: groupSize
        )
        return (pre, dyn[0..., 0..., 1, 0..., 0...])
    }

    func finish(_ hidden: MLXArray, dynamic: MLXArray, residual: MLXArray? = nil) -> MLXArray {
        df2GroupedDynamicConv(
            hidden, dynamic: dynamic,
            base: basePost ?? baseKernel[1], groupSize: groupSize, residual: residual
        )
    }
}

final class DFlash2Attention: Module {
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let ropeTheta: Float
    let eps: Float
    let window: Int

    struct FusedQKV {
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray?
        let kvWeight: MLXArray
        let kvScales: MLXArray
        let kvBiases: MLXArray?
        let groupSize: Int
        let bits: Int
        let mode: QuantizationMode
        let qDim: Int
        let kvDim: Int
    }
    private var fusedQKV: FusedQKV?

    init(_ cfg: Inkling2DFlash2Config) {
        self.heads = cfg.numAttentionHeads
        self.kvHeads = cfg.numKeyValueHeads
        self.headDim = cfg.headDim
        self.ropeTheta = cfg.ropeTheta
        self.eps = cfg.rmsNormEps
        self.window = cfg.slidingWindowSize
        _qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: eps)
        _kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: eps)
        _qProj.wrappedValue = Linear(cfg.hiddenSize, heads * headDim, bias: false)
        _kProj.wrappedValue = Linear(cfg.hiddenSize, kvHeads * headDim, bias: false)
        _vProj.wrappedValue = Linear(cfg.hiddenSize, kvHeads * headDim, bias: false)
        _oProj.wrappedValue = Linear(heads * headDim, cfg.hiddenSize, bias: false)
        super.init()
    }

    func fuseQKVIfQuantized() {
        guard let qp = qProj as? QuantizedLinear,
            let kp = kProj as? QuantizedLinear,
            let vp = vProj as? QuantizedLinear,
            qp.bits == kp.bits, qp.bits == vp.bits,
            qp.groupSize == kp.groupSize, qp.groupSize == vp.groupSize,
            qp.mode == kp.mode, qp.mode == vp.mode
        else { return }
        let qDim = qp.weight.dim(0)
        let kvDim = kp.weight.dim(0)
        let w = contiguous(concatenated([qp.weight, kp.weight, vp.weight], axis: 0))
        let s = contiguous(concatenated([qp.scales, kp.scales, vp.scales], axis: 0))
        let b: MLXArray? = (qp.biases != nil && kp.biases != nil && vp.biases != nil)
            ? contiguous(concatenated([qp.biases!, kp.biases!, vp.biases!], axis: 0))
            : nil
        let kvW = w[qDim..., 0...]
        let kvS = s[qDim..., 0...]
        let kvB = b.map { $0[qDim..., 0...] }
        eval(w, s)
        if let b { eval(b) }
        fusedQKV = FusedQKV(
            weight: w, scales: s, biases: b,
            kvWeight: kvW, kvScales: kvS, kvBiases: kvB,
            groupSize: qp.groupSize, bits: qp.bits, mode: qp.mode,
            qDim: qDim, kvDim: kvDim
        )
        let tiny = Linear(1, 1, bias: false)
        _ = try? update(
            modules: ModuleChildren(values: ["q_proj": .value(tiny), "k_proj": .value(tiny), "v_proj": .value(tiny)]),
            verify: .none
        )
    }

    func projectContextKV(_ targetHidden: MLXArray, offset: Int) -> (MLXArray, MLXArray) {
        let (b, c) = (targetHidden.dim(0), targetHidden.dim(1))
        let kRaw: MLXArray
        let vRaw: MLXArray
        if let f = fusedQKV {
            let kv = quantizedMM(
                targetHidden, f.kvWeight, scales: f.kvScales, biases: f.kvBiases,
                transpose: true, groupSize: f.groupSize, bits: f.bits, mode: f.mode
            )
            kRaw = kv[.ellipsis, 0 ..< f.kvDim]
            vRaw = kv[.ellipsis, f.kvDim...]
        } else {
            kRaw = kProj(targetHidden)
            vRaw = vProj(targetHidden)
        }
        var k = df2RMS(kRaw.reshaped(b, c, kvHeads, headDim), weight: kNorm.weight, eps: eps)
            .transposed(0, 2, 1, 3)
        k = MLXFast.RoPE(k, dimensions: headDim, traditional: false, base: ropeTheta, scale: 1.0, offset: offset)
        let v = vRaw.reshaped(b, c, kvHeads, headDim).transposed(0, 2, 1, 3)
        return (k, v)
    }

    func forwardBlock(
        _ x: MLXArray, contextK: MLXArray?, contextV: MLXArray?, blockOffset: Int, cache: DSparkKVCache
    ) -> MLXArray {
        let (b, n) = (x.dim(0), x.dim(1))
        let qRaw: MLXArray
        let kRaw: MLXArray
        let vRaw: MLXArray
        if let f = fusedQKV {
            let qkv = quantizedMM(
                x, f.weight, scales: f.scales, biases: f.biases,
                transpose: true, groupSize: f.groupSize, bits: f.bits, mode: f.mode
            )
            qRaw = qkv[.ellipsis, 0 ..< f.qDim]
            kRaw = qkv[.ellipsis, f.qDim ..< (f.qDim + f.kvDim)]
            vRaw = qkv[.ellipsis, (f.qDim + f.kvDim)...]
        } else {
            qRaw = qProj(x)
            kRaw = kProj(x)
            vRaw = vProj(x)
        }
        var q = df2RMS(qRaw.reshaped(b, n, heads, headDim), weight: qNorm.weight, eps: eps)
            .transposed(0, 2, 1, 3)
        q = MLXFast.RoPE(q, dimensions: headDim, traditional: false, base: ropeTheta, scale: 1.0, offset: blockOffset)
        var k = df2RMS(kRaw.reshaped(b, n, kvHeads, headDim), weight: kNorm.weight, eps: eps)
            .transposed(0, 2, 1, 3)
        k = MLXFast.RoPE(k, dimensions: headDim, traditional: false, base: ropeTheta, scale: 1.0, offset: blockOffset)
        let v = vRaw.reshaped(b, n, kvHeads, headDim).transposed(0, 2, 1, 3)

        if let ck = contextK, let cv = contextV {
            cache.appendContext(k: ck, v: cv)
        }
        let (kAll, vAll) = cache.viewWithBlock(k: k, v: v, window: window)
        let scale = 1.0 / Float(headDim).squareRoot()
        let att = MLXFast.scaledDotProductAttention(queries: q, keys: kAll, values: vAll, scale: scale, mask: .none)
        return oProj(att.transposed(0, 2, 1, 3).reshaped(b, n, heads * headDim))
    }
}

final class DFlash2MLP: Module {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    struct FusedGateUp {
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray?
        let groupSize: Int
        let bits: Int
        let mode: QuantizationMode
        let midDim: Int
    }
    private var fusedGateUp: FusedGateUp?

    init(_ cfg: Inkling2DFlash2Config) {
        _gateProj.wrappedValue = Linear(cfg.hiddenSize, cfg.intermediateSize, bias: false)
        _upProj.wrappedValue = Linear(cfg.hiddenSize, cfg.intermediateSize, bias: false)
        _downProj.wrappedValue = Linear(cfg.intermediateSize, cfg.hiddenSize, bias: false)
        super.init()
    }

    func fuseGateUpIfQuantized() {
        guard let gp = gateProj as? QuantizedLinear,
            let up = upProj as? QuantizedLinear,
            gp.bits == up.bits, gp.groupSize == up.groupSize, gp.mode == up.mode
        else { return }
        let midDim = gp.weight.dim(0)
        let w = contiguous(concatenated([gp.weight, up.weight], axis: 0))
        let s = contiguous(concatenated([gp.scales, up.scales], axis: 0))
        let b: MLXArray? = (gp.biases != nil && up.biases != nil)
            ? contiguous(concatenated([gp.biases!, up.biases!], axis: 0))
            : nil
        eval(w, s)
        if let b { eval(b) }
        fusedGateUp = FusedGateUp(
            weight: w, scales: s, biases: b,
            groupSize: gp.groupSize, bits: gp.bits, mode: gp.mode, midDim: midDim
        )
        let tiny = Linear(1, 1, bias: false)
        _ = try? update(
            modules: ModuleChildren(values: ["gate_proj": .value(tiny), "up_proj": .value(tiny)]),
            verify: .none
        )
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        if let f = fusedGateUp {
            let gu = quantizedMM(
                x, f.weight, scales: f.scales, biases: f.biases,
                transpose: true, groupSize: f.groupSize, bits: f.bits, mode: f.mode
            )
            return downProj(silu(gu[.ellipsis, 0 ..< f.midDim]) * gu[.ellipsis, f.midDim...])
        }
        return downProj(silu(gateProj(x)) * upProj(x))
    }
}

final class DFlash2Layer: Module {
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionNorm: RMSNorm
    @ModuleInfo(key: "attention_conv") var attentionConv: DFlash2DynamicConv
    @ModuleInfo(key: "mlp_conv") var mlpConv: DFlash2DynamicConv
    @ModuleInfo(key: "self_attn") var selfAttn: DFlash2Attention
    @ModuleInfo(key: "mlp") var mlp: DFlash2MLP

    init(_ cfg: Inkling2DFlash2Config) {
        _inputNorm.wrappedValue = RMSNorm(dimensions: cfg.hiddenSize, eps: cfg.rmsNormEps)
        _postAttentionNorm.wrappedValue = RMSNorm(dimensions: cfg.hiddenSize, eps: cfg.rmsNormEps)
        _attentionConv.wrappedValue = DFlash2DynamicConv(
            hiddenSize: cfg.hiddenSize, kernelSize: cfg.convKernelSize, groupSize: cfg.convGroupSize
        )
        _mlpConv.wrappedValue = DFlash2DynamicConv(
            hiddenSize: cfg.hiddenSize, kernelSize: cfg.convKernelSize, groupSize: cfg.convGroupSize
        )
        _selfAttn.wrappedValue = DFlash2Attention(cfg)
        _mlp.wrappedValue = DFlash2MLP(cfg)
        super.init()
    }
}

final class DFlash2CandidateSelector: Module {
    @ParameterInfo(key: "predecessor_codebook") var predecessorCodebook: MLXArray
    @ParameterInfo(key: "successor_codebook") var successorCodebook: MLXArray
    @ModuleInfo(key: "hidden_projection") var hiddenProjection: Linear

    init(_ cfg: Inkling2DFlash2Config, vocabSize: Int) {
        _predecessorCodebook.wrappedValue = MLXArray.zeros([vocabSize, cfg.selectorRank], dtype: .bfloat16)
        _successorCodebook.wrappedValue = MLXArray.zeros([vocabSize, cfg.selectorRank], dtype: .bfloat16)
        _hiddenProjection.wrappedValue = Linear(cfg.hiddenSize, cfg.selectorRank, bias: false)
        super.init()
    }
}

/// Pure Swift 6 bare-metal MLX-Metal DFlash 2 parallel block-diffusion drafter (`Q4 g=64`, SWA-2048).
public final class Inkling2DFlash2Drafter: Module, Inkling2SpecDrafter {
    @ModuleInfo(key: "fc") var fc: Linear
    @ModuleInfo(key: "hidden_norm") var hiddenNorm: RMSNorm
    @ModuleInfo(key: "layers") var layers: [DFlash2Layer]
    @ModuleInfo(key: "norm") var norm: RMSNorm
    @ModuleInfo(key: "candidate_selector") var candidateSelector: DFlash2CandidateSelector

    public let config: Inkling2DFlash2Config
    public var targetLayerIds: [Int] { config.targetLayerIds }
    public var drafterName: String { "DFlash2-Q4-Metal" }

    private var draftHeadWeight: MLXArray = MLXArray(0)
    private var draftHeadScales: MLXArray = MLXArray(0)
    private var draftHeadBiases: MLXArray? = nil
    private var maskEmbedBlock: MLXArray = MLXArray(0) // [1, 7, 2304] bf16 pre-normed!

    public init(config: Inkling2DFlash2Config = Inkling2DFlash2Config(), vocabSize: Int = 201_024) {
        self.config = config
        _fc.wrappedValue = Linear(config.targetLayerIds.count * config.hiddenSize, config.hiddenSize, bias: false)
        _hiddenNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _layers.wrappedValue = (0 ..< config.numHiddenLayers).map { _ in DFlash2Layer(config) }
        _norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _candidateSelector.wrappedValue = DFlash2CandidateSelector(config, vocabSize: vocabSize)
        super.init()
    }

    public func newCaches() -> [DSparkKVCache] {
        (0 ..< config.numHiddenLayers).map { _ in DSparkKVCache(maxWindow: config.slidingWindowSize + 1) }
    }

    public static func load(
        from fileURL: URL,
        targetModel: Inkling2AppleModel,
        quantizeBits: Int = 4
    ) throws -> Inkling2DFlash2Drafter {
        let modelFile = fileURL.hasDirectoryPath
            ? fileURL.appendingPathComponent("model.safetensors")
            : fileURL
        let raw = try MLX.loadArrays(url: modelFile)
        let vocabSize = targetModel.config.textConfiguration.vocabularySize
        let cfg = Inkling2DFlash2Config()
        let drafter = Inkling2DFlash2Drafter(config: cfg, vocabSize: vocabSize)
        try drafter.update(parameters: ModuleParameters.unflattened(raw), verify: [.noUnusedKeys, .shapeMismatch])

        // Quantize heavy Linear layers (fc, self_attn, mlp) to Q4 g=64 (~180 MB total, 0 acceptance loss!)
        if quantizeBits == 4 || quantizeBits == 8 {
            quantize(model: drafter, groupSize: 64, bits: quantizeBits, mode: .affine, filter: { path, module in
                guard module is Linear else { return false }
                if path.contains("conv") || path.contains("candidate_selector") { return false }
                return true
            })
        }

        // Build draft-only Q4 g=64 target lm_head (246 MB, valid_vocab = 200_058)
        let unpaddedV = targetModel.vocabularySize
        let lmW: MLXArray
        if let ql = targetModel.lmHead as? QuantizedLinear {
            lmW = dequantized(ql.weight, scales: ql.scales, biases: ql.biases, groupSize: ql.groupSize, bits: ql.bits, mode: ql.mode)
        } else {
            lmW = targetModel.lmHead.weight
        }
        let lmUnpadded = contiguous(lmW[..<unpaddedV, 0...].asType(.bfloat16))
        let (dhW, dhS, dhB) = quantized(lmUnpadded, groupSize: 64, bits: 4, mode: .affine)
        drafter.draftHeadWeight = dhW
        drafter.draftHeadScales = dhS
        drafter.draftHeadBiases = dhB

        // Precompute exact embed_norm(embed_tokens(maskTokenId)) x 7 once!
        let maskIds = MLXArray(Array(repeating: Int32(cfg.maskTokenId), count: cfg.blockSize - 1), [1, cfg.blockSize - 1])
        drafter.maskEmbedBlock = contiguous(targetModel.languageModel.embed(maskIds).asType(.bfloat16))

        // E-052: Fuse QKV, Gate+Up Q4 weights & pre-slice dynamic conv base kernels (0 extra RAM!)
        for layer in drafter.layers {
            layer.selfAttn.fuseQKVIfQuantized()
            layer.mlp.fuseGateUpIfQuantized()
            layer.attentionConv.prepareBases()
            layer.mlpConv.prepareBases()
        }

        drafter.freeze()
        var toEval: [MLXArray] = [dhW, dhS, drafter.maskEmbedBlock]
        if let dhB { toEval.append(dhB) }
        eval(drafter)
        eval(toEval)
        return drafter
    }

    private func projectTargetHidden(_ taps: [MLXArray]) -> MLXArray {
        let cat = concatenated(taps, axis: -1).asType(.bfloat16) // [1, C, 9216]
        return df2RMS(fc(cat), weight: hiddenNorm.weight, eps: config.rmsNormEps)
    }

    public func ingestContext(newTaps: [MLXArray], caches: [DSparkKVCache]) {
        guard let first = newTaps.first, first.dim(1) > 0 else { return }
        let c = first.dim(1)
        let ctxOffset = caches[0].offset
        // Pure SWA-2048: only keep the most recent 2048 context tokens!
        let start = max(0, c - config.slidingWindowSize)
        let sliced = start > 0 ? newTaps.map { $0[0..., start..., 0...] } : newTaps
        let targetH = projectTargetHidden(sliced)
        for (i, layer) in layers.enumerated() {
            let (ck, cv) = layer.selfAttn.projectContextKV(targetH, offset: ctxOffset + start)
            caches[i].appendContext(k: ck, v: cv)
            if start > 0 { caches[i].offset = ctxOffset + c }
        }
    }

    public func propose(
        anchorToken: Int,
        newTaps: [MLXArray],
        draftCount: Int,
        targetModel: Inkling2AppleModel,
        caches: [DSparkKVCache]
    ) -> [Int] {
        let kDraft = max(1, min(draftCount, config.blockSize - 1))
        let hasTaps = (newTaps.first?.dim(1) ?? 0) > 0
        let ctxOffset = caches[0].offset
        let targetH: MLXArray? = hasTaps ? projectTargetHidden(newTaps) : nil
        let addedC = hasTaps ? newTaps[0].dim(1) : 0
        let blockOffset = ctxOffset + addedC

        // Exact embed_norm(embed_tokens) for anchor + 7 mask slots (full trained block_size=8!)
        let ancEmb = targetModel.languageModel.embed(MLXArray([Int32(anchorToken)], [1, 1])).asType(.bfloat16)
        var h = concatenated([ancEmb, maskEmbedBlock], axis: 1) // [1, 8, 2304]

        for (i, layer) in layers.enumerated() {
            let (ck, cv): (MLXArray?, MLXArray?) = targetH.map {
                let p = layer.selfAttn.projectContextKV($0, offset: ctxOffset)
                return (p.0, p.1)
            } ?? (nil, nil)

            let hIn = df2RMS(h, weight: layer.inputNorm.weight, eps: config.rmsNormEps)
            let (hPrepA, dynA) = layer.attentionConv.prepare(hIn)
            let attOut = layer.selfAttn.forwardBlock(
                hPrepA, contextK: ck, contextV: cv, blockOffset: blockOffset, cache: caches[i]
            )
            h = layer.attentionConv.finish(attOut, dynamic: dynA, residual: h)

            let hMlpIn = df2RMS(h, weight: layer.postAttentionNorm.weight, eps: config.rmsNormEps)
            let (hPrepM, dynM) = layer.mlpConv.prepare(hMlpIn)
            let mlpOut = layer.mlp(hPrepM)
            h = layer.mlpConv.finish(mlpOut, dynamic: dynM, residual: h)
        }

        // H2a optimization: project ONLY `1 ..< (1 + kDraft)` rows through Q4 lm_head!
        let hDraft = df2RMS(h[0..., 1 ..< (1 + kDraft), 0...], weight: norm.weight, eps: config.rmsNormEps)
            .squeezed(axis: 0) // [kDraft, 2304]
        let rawLogits = quantizedMM(
            hDraft, draftHeadWeight, scales: draftHeadScales, biases: draftHeadBiases,
            transpose: true, groupSize: 64, bits: 4, mode: .affine
        ).asType(.float32) // [kDraft, 200_058]

        let topK = config.selectorTopK
        let candIds = argPartition(-rawLogits, kth: topK - 1, axis: -1)[0..., 0 ..< topK] // [kDraft, 16]
        let unary = takeAlong(rawLogits, candIds, axis: -1) // [kDraft, 16]
        let hProj = candidateSelector.hiddenProjection(hDraft).asType(.float32) // [kDraft, 256]

        // Single-eval GPU autoregressive candidate selection (0 intermediate CPU syncs!)
        var prevId = MLXArray(Int32(anchorToken))
        var chosen: [MLXArray] = []
        chosen.reserveCapacity(kDraft)
        for pos in 0 ..< kDraft {
            let predVec = candidateSelector.predecessorCodebook[prevId].asType(.float32) // [256]
            let cIds = candIds[pos] // [16]
            let succMat = candidateSelector.successorCodebook[cIds].asType(.float32) // [16, 256]
            let edge = matmul(succMat, (predVec * hProj[pos]).expandedDimensions(axis: -1)).squeezed(axis: -1) // [16]
            let scores = unary[pos] + edge
            let bestIdx = argMax(scores, axis: -1)
            prevId = cIds[bestIdx]
            chosen.append(prevId)
        }
        return stacked(chosen, axis: 0).asArray(Int.self)
    }

    /// Best-First Speculative Tree Proposal (`verifyWidth ∈ 2...8`, 1 drafter forward pass, 1 GPU sync):
    /// Computes the exact batched `[maxDepth-1, 16, 16]` DFlash 2 bilinear Markov log-probability transition
    /// tensor on GPU (`~0.015 ms`), transfers `<= 6.5 KB`, and expands the exact top-`(W-1)` joint-probability
    /// tree on ARM64 CPU in `~3 µs` — deep chains on confident code/math, multi-branch on uncertain prose!
    public func proposeTree(
        anchorToken: Int,
        newTaps: [MLXArray],
        verifyWidth: Int,
        targetModel: Inkling2AppleModel,
        caches: [DSparkKVCache],
        treeTemp: Float = 1.0,
        maxBranch: Int = 4
    ) -> Inkling2VerifyTree {
        let width = max(2, min(verifyWidth, config.blockSize))
        let maxDepth = width - 1
        let hasTaps = (newTaps.first?.dim(1) ?? 0) > 0
        let ctxOffset = caches[0].offset
        let targetH: MLXArray? = hasTaps ? projectTargetHidden(newTaps) : nil
        let addedC = hasTaps ? newTaps[0].dim(1) : 0
        let blockOffset = ctxOffset + addedC

        let ancEmb = targetModel.languageModel.embed(MLXArray([Int32(anchorToken)], [1, 1])).asType(.bfloat16)
        var h = concatenated([ancEmb, maskEmbedBlock], axis: 1) // [1, 8, 2304]

        for (i, layer) in layers.enumerated() {
            let (ck, cv): (MLXArray?, MLXArray?) = targetH.map {
                let p = layer.selfAttn.projectContextKV($0, offset: ctxOffset)
                return (p.0, p.1)
            } ?? (nil, nil)

            let hIn = df2RMS(h, weight: layer.inputNorm.weight, eps: config.rmsNormEps)
            let (hPrepA, dynA) = layer.attentionConv.prepare(hIn)
            let attOut = layer.selfAttn.forwardBlock(
                hPrepA, contextK: ck, contextV: cv, blockOffset: blockOffset, cache: caches[i]
            )
            h = layer.attentionConv.finish(attOut, dynamic: dynA, residual: h)

            let hMlpIn = df2RMS(h, weight: layer.postAttentionNorm.weight, eps: config.rmsNormEps)
            let (hPrepM, dynM) = layer.mlpConv.prepare(hMlpIn)
            let mlpOut = layer.mlp(hPrepM)
            h = layer.mlpConv.finish(mlpOut, dynamic: dynM, residual: h)
        }

        let hDraft = df2RMS(h[0..., 1 ..< (1 + maxDepth), 0...], weight: norm.weight, eps: config.rmsNormEps)
            .squeezed(axis: 0) // [maxDepth, 2304]
        let rawLogits = quantizedMM(
            hDraft, draftHeadWeight, scales: draftHeadScales, biases: draftHeadBiases,
            transpose: true, groupSize: 64, bits: 4, mode: .affine
        ).asType(.float32) // [maxDepth, 200_058]

        let topK = config.selectorTopK // 16
        let candIds = argPartition(-rawLogits, kth: topK - 1, axis: -1)[0..., 0 ..< topK] // [maxDepth, 16]
        let unary = takeAlong(rawLogits, candIds, axis: -1) // [maxDepth, 16]
        let hProj = candidateSelector.hiddenProjection(hDraft).asType(.float32) // [maxDepth, 256]
        let invT = 1.0 / max(treeTemp, 1e-4)

        // Depth 0 -> Depth 1 scores from anchorToken: [16]
        let pred0 = candidateSelector.predecessorCodebook[MLXArray(Int32(anchorToken))].asType(.float32)
        let succ0 = candidateSelector.successorCodebook[candIds[0]].asType(.float32) // [16, 256]
        let edge0 = matmul(succ0, (pred0 * hProj[0]).expandedDimensions(axis: -1)).squeezed(axis: -1)
        let s0 = (unary[0] + edge0) * invT
        let m0 = max(s0, axis: -1, keepDims: true)
        let logp0Arr = (s0 - m0) - log(sum(exp(s0 - m0), axis: -1, keepDims: true)) // [16]

        // Batched Depth d -> Depth d+1 Markov log-prob tables: [maxDepth - 1, 16, 16]
        var logpMatArr: MLXArray? = nil
        if maxDepth > 1 {
            let prevCands = candIds[0 ..< (maxDepth - 1)] // [D-1, 16]
            let nextCands = candIds[1 ..< maxDepth] // [D-1, 16]
            let predMat = candidateSelector.predecessorCodebook[prevCands].asType(.float32) // [D-1, 16, 256]
            let succMat = candidateSelector.successorCodebook[nextCands].asType(.float32) // [D-1, 16, 256]
            let hp = hProj[1 ..< maxDepth].expandedDimensions(axis: 1) // [D-1, 1, 256]
            let edgeMat = matmul(predMat * hp, succMat.transposed(0, 2, 1)) // [D-1, 16, 16]
            let sm = (unary[1 ..< maxDepth].expandedDimensions(axis: 1) + edgeMat) * invT
            let mm = max(sm, axis: -1, keepDims: true)
            logpMatArr = (sm - mm) - log(sum(exp(sm - mm), axis: -1, keepDims: true))
        }

        if let logpMatArr {
            eval(candIds, logp0Arr, logpMatArr)
        } else {
            eval(candIds, logp0Arr)
        }

        let candFlat = candIds.asArray(Int32.self)
        let lp0 = logp0Arr.asArray(Float.self)
        let lpMat = logpMatArr?.asArray(Float.self) ?? []

        // Best-First Tree Expansion on ARM64 P-CPU (~3 us)
        var tokens: [Int] = [anchorToken]
        var parents: [Int32] = [-1]
        tokens.reserveCapacity(width)
        parents.reserveCapacity(width)

        struct FrontierItem {
            let token: Int
            let parentNode: Int
            let depth: Int
            let candIdx: Int
            let logP: Float
        }

        var frontier: [FrontierItem] = []
        frontier.reserveCapacity(width * maxBranch)

        func pushTopChildren(parentNode: Int, childDepth: Int, parentLogP: Float, rowOffset: Int, isRoot: Bool) {
            // Find top `maxBranch` children by conditional log-prob at `childDepth` (pos = childDepth - 1)
            let pos = childDepth - 1
            let cap = min(maxBranch, topK)
            var topIdx = [Int](repeating: -1, count: cap)
            var topVal = [Float](repeating: -Float.infinity, count: cap)
            for c in 0 ..< topK {
                let v = isRoot ? lp0[c] : lpMat[rowOffset + c]
                if v > topVal[cap - 1] {
                    var ins = cap - 1
                    while ins > 0 && v > topVal[ins - 1] {
                        topVal[ins] = topVal[ins - 1]
                        topIdx[ins] = topIdx[ins - 1]
                        ins -= 1
                    }
                    topVal[ins] = v
                    topIdx[ins] = c
                }
            }
            for k in 0 ..< cap where topIdx[k] >= 0 {
                let c = topIdx[k]
                frontier.append(FrontierItem(
                    token: Int(candFlat[pos * topK + c]),
                    parentNode: parentNode,
                    depth: childDepth,
                    candIdx: c,
                    logP: parentLogP + topVal[k]
                ))
            }
        }

        pushTopChildren(parentNode: 0, childDepth: 1, parentLogP: 0.0, rowOffset: 0, isRoot: true)

        while tokens.count < width && !frontier.isEmpty {
            var bestI = 0
            var bestP = frontier[0].logP
            if frontier.count > 1 {
                for i in 1 ..< frontier.count where frontier[i].logP > bestP {
                    bestP = frontier[i].logP
                    bestI = i
                }
            }
            let item = frontier.remove(at: bestI)
            let nodeIdx = tokens.count
            tokens.append(item.token)
            parents.append(Int32(item.parentNode))
            if item.depth < maxDepth {
                let rowOff = ((item.depth - 1) * topK + item.candIdx) * topK
                pushTopChildren(
                    parentNode: nodeIdx,
                    childDepth: item.depth + 1,
                    parentLogP: item.logP,
                    rowOffset: rowOff,
                    isRoot: false
                )
            }
        }

        return Inkling2VerifyTree(tokens: tokens, parents: parents)
    }
}
