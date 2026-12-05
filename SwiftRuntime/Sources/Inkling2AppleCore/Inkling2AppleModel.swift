import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

public struct Inkling2ForwardResult {
    public let logits: MLXArray
    public let capturedTaps: [MLXArray]
    public let verifyWindows: [[MLXArray]]?
}

public final class Inkling2AppleTextModel: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "embed_norm") var embedNorm: RMSNorm
    @ModuleInfo var layers: [AppleDecoderLayer]
    @ModuleInfo(key: "final_input") var finalInput: AppleBlockAttentionResidual
    @ModuleInfo var norm: RMSNorm
    @ModuleInfo(key: "message_input") var messageInput: AppleMessageInput?

    public let config: Inkling2TextConfiguration
    public let activePasses: Int
    public let visits: [Int]

    public init(_ config: Inkling2TextConfiguration, loopPasses: Int? = nil) {
        self.config = config
        if let loop = config.loop {
            let p = max(1, min(loopPasses ?? loop.passes, loop.passes))
            self.activePasses = p
            self.visits = Array(0 ..< loop.coreStart)
                + (0 ..< p).flatMap { _ in loop.core }
                + Array(loop.coreEnd ..< config.hiddenLayers)
        } else {
            self.activePasses = 1
            self.visits = Array(0 ..< config.hiddenLayers)
        }
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabularySize, dimensions: config.hiddenSize
        )
        _embedNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _layers.wrappedValue = (0 ..< config.hiddenLayers).map {
            AppleDecoderLayer(config, layer: $0)
        }
        _finalInput.wrappedValue = AppleBlockAttentionResidual(dimensions: config.hiddenSize)
        _norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        if let loop = config.loop {
            _messageInput.wrappedValue = AppleMessageInput(
                dimensions: config.hiddenSize, layers: loop.core.count
            )
        }
        super.init()
    }

    public func embed(_ inputs: MLXArray) -> MLXArray {
        embedNorm(embedTokens(inputs))
    }

    /// Runs the full looped 48-visit transformer with optional DSpark/DFlash 2 hidden taps `[5, 23, 41, 48]`
    /// and optional ReplaySSM verify window capture (supports arbitrary topological speculative verify trees!).
    public func forward(
        _ embeddings: MLXArray,
        caches: [Inkling2VisitCache]?,
        outputRows: Range<Int>? = nil,
        captureLayerIds: [Int]? = nil,
        captureVerifyWindows: Bool = false,
        verifyTree: Inkling2VerifyTree? = nil
    ) -> (hidden: MLXArray, taps: [MLXArray], verifyWindows: [[MLXArray]]?) {
        var hidden = embeddings
        var visit = 0
        var blocks: MLXArray?
        let requested = Set(captureLayerIds ?? [])
        var captured: [Int: MLXArray] = [:]
        var allWindows: [[MLXArray]]? = captureVerifyWindows ? [] : nil
        allWindows?.reserveCapacity(visits.count)
        let l = embeddings.dim(1)
        let activeTree: Inkling2VerifyTree? = verifyTree
            ?? ((l >= 2 && l <= 8) ? Inkling2VerifyTree.linearMetadata(length: l) : nil)

        func runRange(_ range: Range<Int>, messages: MLXArray?) {
            for (index, layerIdx) in range.enumerated() {
                if requested.contains(visit) {
                    captured[visit] = hidden
                }
                let res = layers[layerIdx](
                    hidden,
                    blocks: blocks,
                    cache: caches?[visit],
                    messages: messages.map { ($0, index) },
                    captureVerifyWindows: captureVerifyWindows,
                    verifyTree: activeTree
                )
                hidden = res.hidden
                blocks = res.blocks
                if captureVerifyWindows, let w = res.verifyWindows {
                    allWindows?.append(w)
                }
                visit += 1
                // Pipeline GPU Metal submission during verify (every 4 visits) AND prefill (every 6 visits)
                // to hide CPU graph build latency and recycle per-visit posBias/MoE intermediates immediately!
                if (captureVerifyWindows && visit % 4 == 0) || (embeddings.dim(1) >= 32 && visit % 6 == 0) {
                    asyncEval(hidden)
                }
            }
        }

        if let loop = config.loop, let messageInput {
            runRange(0 ..< loop.coreStart, messages: nil)
            let preludeHidden = hidden
            let preludeBlocks = blocks!
            let preludeCount = preludeBlocks.dim(0)
            for pass in 0 ..< activePasses {
                var messages: MLXArray?
                if pass > 0 {
                    let bank = blocks![(preludeCount + 1)...]
                    let h32 = hidden.asType(.float32)
                    let meanSq = mean(h32 * h32, axis: -1, keepDims: true)
                    let normedH = h32 * rsqrt(meanSq + 1e-6)
                    messages = appleDepthReadout(
                        blocks: bank,
                        partial: normedH,
                        queries: messageInput.query.reshaped(-1, config.hiddenSize),
                        queriesPerGroup: 4
                    )
                    hidden = preludeHidden
                    blocks = preludeBlocks
                }
                runRange(loop.core, messages: messages)
            }
            runRange(loop.coreEnd ..< config.hiddenLayers, messages: nil)
        } else {
            runRange(0 ..< config.hiddenLayers, messages: nil)
        }

        let totalVisits = visits.count
        var finalBlocks = blocks!
        let out: MLXArray
        if requested.contains(totalVisits) {
            // Capture full-length tap `totalVisits` BEFORE slicing `outputRows` so all 4 taps share [1, L, D]!
            let h32Full = hidden.asType(.float32)
            let normedFull = h32Full * rsqrt(mean(h32Full * h32Full, axis: -1, keepDims: true) + 1e-6)
            let outFull = norm(finalInput(finalBlocks, normedFull)[.ellipsis, 0, 0...]).asType(hidden.dtype)
            captured[totalVisits] = outFull
            if let outputRows {
                out = outFull[0..., outputRows, 0...]
            } else {
                out = outFull
            }
        } else {
            if let outputRows {
                hidden = hidden[0..., outputRows, 0...]
                finalBlocks = finalBlocks[0..., 0..., outputRows, 0...]
            }
            let h32 = hidden.asType(.float32)
            let normed = h32 * rsqrt(mean(h32 * h32, axis: -1, keepDims: true) + 1e-6)
            out = norm(finalInput(finalBlocks, normed)[.ellipsis, 0, 0...]).asType(hidden.dtype)
        }
        let orderedTaps = (captureLayerIds ?? []).compactMap { captured[$0] }
        return (out, orderedTaps, allWindows)
    }

    /// E-055b diagnostic: runs exact 3-pass forward while ALSO evaluating the Pass-2 early-exit readout
    /// through the tail layers `loop.coreEnd ..< hiddenLayers` using isolated `pass2TailCaches`.
    public func forwardPass2Probe(
        _ embeddings: MLXArray,
        caches: [Inkling2VisitCache],
        pass2TailCaches: [Inkling2VisitCache]
    ) -> (hiddenPass3: MLXArray, hiddenPass2: MLXArray) {
        guard let loop = config.loop, let messageInput, activePasses >= 3 else {
            let r = forward(embeddings, caches: caches)
            return (r.hidden, r.hidden)
        }
        var hidden = embeddings
        var visit = 0
        var blocks: MLXArray?
        func runRange(_ range: Range<Int>, messages: MLXArray?) {
            for (index, layerIdx) in range.enumerated() {
                let res = layers[layerIdx](
                    hidden, blocks: blocks, cache: caches[visit],
                    messages: messages.map { ($0, index) }
                )
                hidden = res.hidden
                blocks = res.blocks
                visit += 1
            }
        }
        runRange(0 ..< loop.coreStart, messages: nil)
        let preludeHidden = hidden
        let preludeBlocks = blocks!
        let preludeCount = preludeBlocks.dim(0)
        var savedP2Hidden: MLXArray = hidden
        var savedP2Blocks: MLXArray = preludeBlocks
        for pass in 0 ..< activePasses {
            var messages: MLXArray?
            if pass > 0 {
                let bank = blocks![(preludeCount + 1)...]
                let h32 = hidden.asType(.float32)
                let normedH = h32 * rsqrt(mean(h32 * h32, axis: -1, keepDims: true) + 1e-6)
                messages = appleDepthReadout(
                    blocks: bank, partial: normedH,
                    queries: messageInput.query.reshaped(-1, config.hiddenSize),
                    queriesPerGroup: 4
                )
                hidden = preludeHidden
                blocks = preludeBlocks
            }
            runRange(loop.core, messages: messages)
            if pass == 1 {
                savedP2Hidden = hidden
                savedP2Blocks = blocks!
            }
        }
        runRange(loop.coreEnd ..< config.hiddenLayers, messages: nil)
        let h32 = hidden.asType(.float32)
        let outP3 = norm(finalInput(blocks!, h32 * rsqrt(mean(h32 * h32, axis: -1, keepDims: true) + 1e-6))[.ellipsis, 0, 0...])
            .asType(hidden.dtype)

        // Evaluate Pass-2 early-exit branch through tail layers using isolated `pass2TailCaches`
        var h2 = savedP2Hidden
        var b2: MLXArray? = savedP2Blocks
        for (ti, layerIdx) in (loop.coreEnd ..< config.hiddenLayers).enumerated() {
            let res = layers[layerIdx](h2, blocks: b2, cache: pass2TailCaches[ti], messages: nil)
            h2 = res.hidden
            b2 = res.blocks
        }
        let h2_32 = h2.asType(.float32)
        let outP2 = norm(finalInput(b2!, h2_32 * rsqrt(mean(h2_32 * h2_32, axis: -1, keepDims: true) + 1e-6))[.ellipsis, 0, 0...])
            .asType(h2.dtype)
        return (outP3, outP2)
    }
}

// MARK: - Top-Level Apple-Native Model + Dual-Format Checkpoint Loader

public final class Inkling2AppleModel: Module {
    @ModuleInfo(key: "language_model") public var languageModel: Inkling2AppleTextModel
    @ModuleInfo(key: "lm_head") public var lmHead: Linear

    public let config: Inkling2Configuration
    public let modelDirectory: URL
    public let configSHA256: String

    public var vocabularySize: Int { config.textConfiguration.unpaddedVocabularySize }

    /// Diagnostic helper for `probe-frontier` per-layer MoE roofline profiling.
    public func profileLayerMLP(layerIndex: Int, _ x: MLXArray) -> MLXArray {
        languageModel.layers[layerIndex].mlp(x)
    }

    /// Overrides MoE `topK` (`4...8`) dynamically across all layers (or looped core `L6..17` only).
    public func setMoETopK(_ k: Int, loopCoreOnly: Bool = false) {
        let clamped = max(1, min(k, config.textConfiguration.experts))
        let baseK = config.textConfiguration.expertsPerToken
        let loopStart = config.textConfiguration.loop?.coreStart ?? 0
        let loopEnd = config.textConfiguration.loop?.coreEnd ?? languageModel.layers.count
        for (i, lyr) in languageModel.layers.enumerated() {
            let targetK = (!loopCoreOnly || (i >= loopStart && i < loopEnd)) ? clamped : baseK
            lyr.mlp.router.topK = targetK
            lyr.mlp.router.dynTopP = 1.0
            lyr.mlp.router.minK = targetK
        }
    }

    /// Configures native GPU Dynamic Top-P MoE pruning (`k ∈ [minK, maxK]`, `p ∈ (0, 1]`)
    /// across all layers (or looped core `L6..17` only). Zero extra Metal shader compilations!
    public func setMoEDynamicTopP(
        _ topP: Float, minK: Int = 4, maxK: Int = 8, loopCoreOnly: Bool = false
    ) {
        let baseK = config.textConfiguration.expertsPerToken
        let clampedMax = max(1, min(maxK, config.textConfiguration.experts))
        let clampedMin = max(1, min(minK, clampedMax))
        let clampedP = max(0.01, min(topP, 1.0))
        let loopStart = config.textConfiguration.loop?.coreStart ?? 0
        let loopEnd = config.textConfiguration.loop?.coreEnd ?? languageModel.layers.count
        for (i, lyr) in languageModel.layers.enumerated() {
            if !loopCoreOnly || (i >= loopStart && i < loopEnd) {
                lyr.mlp.router.topK = clampedMax
                lyr.mlp.router.dynTopP = clampedP
                lyr.mlp.router.minK = clampedMin
            } else {
                lyr.mlp.router.topK = baseK
                lyr.mlp.router.dynTopP = 1.0
                lyr.mlp.router.minK = baseK
            }
        }
    }

    public init(config: Inkling2Configuration, modelDirectory: URL, configSHA256: String, loopPasses: Int? = nil) {
        self.config = config
        self.modelDirectory = modelDirectory
        self.configSHA256 = configSHA256
        let text = config.textConfiguration
        _languageModel.wrappedValue = Inkling2AppleTextModel(text, loopPasses: loopPasses)
        _lmHead.wrappedValue = Linear(text.hiddenSize, text.vocabularySize, bias: false)
        super.init()
    }

    public func newCaches(kv8Threshold: Int = 8192, questBudgetPages: Int = 256) -> [Inkling2VisitCache] {
        let text = config.textConfiguration
        return languageModel.visits.map { layer in
            Inkling2VisitCache(
                isSliding: text.localLayerIds.contains(layer),
                window: text.slidingWindow,
                kv8Threshold: kv8Threshold,
                questBudgetPages: questBudgetPages
            )
        }
    }

    /// Computes FP32 logits with fused `q8HeadFP32Logits` (133.83 dB) or `bf16HeadFP32Logits` + `tanh` softcap!
    public func computeLogits(_ hidden: MLXArray) -> MLXArray {
        let text = config.textConfiguration
        var logits: MLXArray
        if let qh = lmHead as? QuantizedLinear,
            qh.bits == 8,
            qh.groupSize == 64,
            qh.mode == .affine,
            let biases = qh.biases,
            Device.defaultDevice().deviceType == .gpu,
            hidden.size / hidden.dim(-1) <= 16
        {
            logits = q8HeadFP32Logits(
                hidden: hidden, weight: qh.weight, scales: qh.scales, biases: biases,
                softcap: text.finalLogitSoftcap
            )
        } else if !(lmHead is QuantizedLinear),
            lmHead.weight.dtype == .bfloat16,
            Device.defaultDevice().deviceType == .gpu,
            hidden.size / hidden.dim(-1) <= 16
        {
            logits = bf16HeadFP32Logits(
                hidden: hidden, weight: lmHead.weight, softcap: text.finalLogitSoftcap
            )
        } else {
            logits = lmHead(hidden).asType(.float32)
            if text.finalLogitSoftcap > 0 {
                logits = tanh(logits / text.finalLogitSoftcap) * text.finalLogitSoftcap
            }
        }
        if text.unpaddedVocabularySize < text.vocabularySize {
            logits = logits[.ellipsis, ..<text.unpaddedVocabularySize]
        }
        return logits
    }

    /// Runs a forward pass on token IDs `[B, L]` (optionally splicing ANE Vision embeddings!).
    public func forward(
        tokens: MLXArray,
        caches: [Inkling2VisitCache]?,
        imageFeatures: MLXArray? = nil,
        outputRows: Range<Int>? = nil,
        captureLayerIds: [Int]? = nil,
        captureVerifyWindows: Bool = false,
        verifyTree: Inkling2VerifyTree? = nil
    ) -> Inkling2ForwardResult {
        var tok = tokens
        if tok.ndim == 1 { tok = tok.expandedDimensions(axis: 0) }
        let emb = languageModel.embed(tok)
        if let feats = imageFeatures {
            let ids = tok.reshaped(-1).asArray(Int.self)
            var positions: [Int32] = []
            for (idx, id) in ids.enumerated() where id == config.imageTokenId {
                positions.append(Int32(idx))
            }
            if positions.count == feats.dim(0), !positions.isEmpty {
                emb[0..., MLXArray(positions), 0...] = feats.asType(emb.dtype).expandedDimensions(axis: 0)
            }
        }
        let res = languageModel.forward(
            emb, caches: caches, outputRows: outputRows,
            captureLayerIds: captureLayerIds, captureVerifyWindows: captureVerifyWindows,
            verifyTree: verifyTree
        )
        let logits = computeLogits(res.hidden)
        return Inkling2ForwardResult(
            logits: logits, capturedTaps: res.taps, verifyWindows: res.verifyWindows
        )
    }

    /// Chunked prefill (`stepSize = 512` default) with per-chunk embedding, bounded trailing DFlash 2 taps,
    /// and 1-shot Global KV8 pre-allocation — zero OOM spikes all the way to `512K–768K` on 48 GB UMA!
    public func prefillChunked(
        tokens: [Int],
        caches: [Inkling2VisitCache],
        imageFeatures: MLXArray? = nil,
        stepSize: Int = Inkling2AppleRuntimeInfo.defaultPrefillStepSize,
        captureLayerIds: [Int]? = nil,
        onProgress: ((Int, Int) -> Void)? = nil
    ) -> Inkling2ForwardResult {
        precondition(!tokens.isEmpty)
        let total = tokens.count
        let textCfg = config.textConfiguration
        // Pre-allocate exact Global KV8 + Quest page-index buffers ONCE before 16K..768K prefill
        // (eliminates repeated 2x reallocation memory spikes on 48 GB UMA!).
        if let firstGlobal = caches.first(where: { !$0.attention.isSliding }),
            firstGlobal.attention.offset == 0,
            total >= firstGlobal.attention.kv8Threshold
        {
            let preCap = total + 512
            for c in caches where !c.attention.isSliding {
                c.attention.preallocateGlobalKV8(
                    batch: 1, kvHeads: textCfg.kvHeads, headDim: textCfg.headDim, capacity: preCap
                )
            }
        }

        // Only embed the full sequence upfront when splicing image features (short/medium multimodal turns);
        // for text-only 32K–768K prompts, embed each `stepSize` chunk on the fly (2.4 MB vs 3.62 GB at 768K!).
        let fullEmb: MLXArray?
        if let feats = imageFeatures {
            let allTok = MLXArray(tokens.map(Int32.init), [1, total])
            let emb = languageModel.embed(allTok)
            var positions: [Int32] = []
            for (idx, id) in tokens.enumerated() where id == config.imageTokenId {
                positions.append(Int32(idx))
            }
            if positions.count == feats.dim(0), !positions.isEmpty {
                emb[0..., MLXArray(positions), 0...] = feats.asType(emb.dtype).expandedDimensions(axis: 0)
            }
            fullEmb = emb
        } else {
            fullEmb = nil
        }

        var pos = 0
        var tapChunks: [[MLXArray]] = []
        // For > 4K prompts, capture taps ONLY for the final ~2,560 tokens (DFlash 2 is SWA-2048 -> 47 MB vs 14.5 GB @ 768K!)
        let tapStartPos = total > 4096 ? max(0, total - 2560) : 0

        while pos + stepSize < total {
            let end = pos + stepSize
            let chunk: MLXArray
            if let emb = fullEmb {
                chunk = emb[0..., pos ..< end, 0...]
            } else {
                let sliceTok = MLXArray(tokens[pos ..< end].map(Int32.init), [1, end - pos])
                chunk = languageModel.embed(sliceTok)
            }
            let wantTaps = (captureLayerIds != nil) && (end > tapStartPos)
            let res = languageModel.forward(
                chunk, caches: caches, outputRows: 0 ..< 1,
                captureLayerIds: wantTaps ? captureLayerIds : nil
            )
            var toEval: [MLXArray] = caches.flatMap { $0.evaluatedArrays }
            if wantTaps {
                tapChunks.append(res.taps)
                toEval.append(contentsOf: res.taps)
            }
            eval(toEval)
            pos = end
            onProgress?(pos, total)
        }
        let rem: MLXArray
        if let emb = fullEmb {
            rem = emb[0..., pos ..< total, 0...]
        } else {
            let sliceTok = MLXArray(tokens[pos ..< total].map(Int32.init), [1, total - pos])
            rem = languageModel.embed(sliceTok)
        }
        let remLen = rem.dim(1)
        let finalRes = languageModel.forward(
            rem, caches: caches, outputRows: (remLen - 1) ..< remLen,
            captureLayerIds: captureLayerIds
        )
        let logits = computeLogits(finalRes.hidden)
        var lastTaps: [MLXArray] = []
        if captureLayerIds != nil {
            tapChunks.append(finalRes.taps)
            if tapChunks.count == 1 {
                lastTaps = tapChunks[0]
            } else {
                let nTaps = tapChunks[0].count
                lastTaps = (0 ..< nTaps).map { idx in
                    concatenated(tapChunks.map { $0[idx] }, axis: 1)
                }
            }
        }
        let finalEval: [MLXArray] = [logits] + lastTaps + caches.flatMap { $0.evaluatedArrays }
        eval(finalEval)
        onProgress?(total, total)
        return Inkling2ForwardResult(logits: logits, capturedTaps: lastTaps, verifyWindows: nil)
    }

    // MARK: - Checkpoint Loading & Dual-Format Sanitization

    /// Loads either our rebuilt `M0`/`M1`/`M3a` (`mlx-vlm` format) OR `#821`/`mlx-community` shards,
    /// automatically activating the `lm_head_q8.safetensors` sidecar (-434 MB UMA, 302.8 GB/s Q8 head) if present!
    public static func load(
        from directory: URL,
        loopPasses: Int? = nil,
        useVerifySharedNVFP4: Bool = true,
        useQ8HeadSidecar: Bool = true
    ) throws -> Inkling2AppleModel {
        let configURL = directory.appendingPathComponent("config.json")
        let configData = try Data(contentsOf: configURL)
        let config = try JSONDecoder().decode(Inkling2Configuration.self, from: configData)
        let sha = try KVSnapshotStore.sha256Hex(ofFile: configURL)

        let model = Inkling2AppleModel(
            config: config, modelDirectory: directory, configSHA256: sha, loopPasses: loopPasses
        )
        let rawWeights = try loadAllShards(in: directory)
        var weights = sanitizeWeights(rawWeights, config: config.textConfiguration)

        // Optional Q8 lm_head sidecar (`lm_head_q8.safetensors`: 492 MB vs 926 MB BF16, 133.83 dB IEEE-754 FP64!)
        let q8HeadURL = directory.appendingPathComponent("lm_head_q8.safetensors")
        if useQ8HeadSidecar, FileManager.default.fileExists(atPath: q8HeadURL.path) {
            let q8Arrays = try MLX.loadArrays(url: q8HeadURL)
            if let qw = q8Arrays["lm_head.weight"],
                let qs = q8Arrays["lm_head.scales"],
                let qb = q8Arrays["lm_head.biases"]
            {
                weights["lm_head.weight"] = qw
                weights["lm_head.scales"] = qs
                weights["lm_head.biases"] = qb
            }
        }

        // 1. Upgrade quantized Linear / Embedding modules based on `.scales` presence
        try upgradeQuantizedLayers(model: model, weights: weights, text: config.textConfiguration)

        // 2. Configure per-layer expert format (`nvfp4` / `mxfp8` / `affine`)
        let text = config.textConfiguration
        for layerIdx in 0 ..< text.hiddenLayers {
            let base = "language_model.layers.\(layerIdx).mlp.experts"
            if let guFmt = detectExpertFormat(path: "\(base).gate_up_proj", weights: weights, inputDims: text.hiddenSize),
                let dnFmt = detectExpertFormat(path: "\(base).down_proj", weights: weights, inputDims: text.intermediateSize)
            {
                let experts = AppleExperts(text, gateUp: guFmt, down: dnFmt)
                experts.gateUpProj.useVerifySharedNVFP4 = useVerifySharedNVFP4
                experts.downProj.useVerifySharedNVFP4 = useVerifySharedNVFP4
                try model.languageModel.layers[layerIdx].mlp.update(
                    modules: ModuleChildren(values: ["experts": .value(experts)]), verify: .none
                )
            }
        }

        // 3. Load parameters into model
        let nested = ModuleParameters.unflattened(weights)
        try model.update(parameters: nested, verify: [.noUnusedKeys, .shapeMismatch])

        // 4. Stack loop message controllers & fuse Q+R+Gate quantized projections (0 extra UMA RAM!)
        for layer in model.languageModel.layers {
            layer.prepareMessageControllers()
            layer.attention.fuseQRGIfQuantized()
        }
        model.freeze()
        eval(model)
        return model
    }

    private static func loadAllShards(in directory: URL) throws -> [String: MLXArray] {
        let indexURL = directory.appendingPathComponent("model.safetensors.index.json")
        var shardNames: [String] = []
        if FileManager.default.fileExists(atPath: indexURL.path) {
            let data = try Data(contentsOf: indexURL)
            if let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                let wmap = obj["weight_map"] as? [String: String]
            {
                shardNames = Array(Set(wmap.values)).sorted()
            }
        }
        if shardNames.isEmpty {
            let items = try FileManager.default.contentsOfDirectory(atPath: directory.path)
            shardNames = items.filter {
                $0.hasPrefix("model") && $0.hasSuffix(".safetensors")
            }.sorted()
        }
        var weights: [String: MLXArray] = [:]
        for name in shardNames {
            let shard = try MLX.loadArrays(url: directory.appendingPathComponent(name))
            for (k, v) in shard { weights[k] = v }
        }
        return weights
    }

    /// Translates `mlx-vlm` (`M0`/`M1`/`M3a`) keys -> `Inkling2AppleModel` canonical keys.
    private static func sanitizeWeights(
        _ raw: [String: MLXArray], config: Inkling2TextConfiguration
    ) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(raw.count)

        // Collect split switch_mlp gate/up tensors so we can interleave into gate_up_proj
        var splitGate: [String: MLXArray] = [:]
        var splitUp: [String: MLXArray] = [:]

        for (origKey, val) in raw {
            if origKey.hasPrefix("vision_tower.") || origKey.hasPrefix("model.visual.") {
                continue // Vision runs via ANE (Inkling2VisionANE) or dedicated fallback!
            }
            var k = origKey
            if k.hasPrefix("language_model.lm_head.") {
                k = "lm_head." + k.dropFirst("language_model.lm_head.".count)
            } else if k.hasPrefix("language_model.model.") {
                k = "language_model." + k.dropFirst("language_model.model.".count)
            } else if k.hasPrefix("model.") {
                k = String(k.dropFirst("model.".count))
            }

            // Attention key renames (`mlx-vlm` -> `#821` / Apple canonical)
            k = k.replacingOccurrences(of: ".self_attn.q_scale", with: ".self_attn.q_l2_clip.scale")
            k = k.replacingOccurrences(of: ".self_attn.rel_scale", with: ".self_attn.rel_l2_clip.scale")
            k = k.replacingOccurrences(of: ".self_attn.rel_proj", with: ".self_attn.rel_logits_proj.proj")
            k = k.replacingOccurrences(of: "_sconv.conv.weight", with: "_sconv.conv1d.weight")

            // Router key renames
            k = k.replacingOccurrences(of: ".mlp.gate_weight", with: ".mlp.gate.weight")
            k = k.replacingOccurrences(
                of: ".mlp.e_score_correction_bias", with: ".mlp.gate.e_score_correction_bias"
            )

            // SwitchMLP expert key renames & interleaving
            if k.contains(".mlp.switch_mlp.down_proj.") {
                let mapped = k.replacingOccurrences(
                    of: ".mlp.switch_mlp.down_proj.", with: ".mlp.experts.down_proj."
                )
                if mapped.hasSuffix(".weight_scale_2") {
                    let gKey = String(mapped.dropLast(".weight_scale_2".count)) + ".global_scale"
                    out[gKey] = (val.reshaped(-1).asType(.float32)) * Float(2688.0)
                } else {
                    out[mapped] = val
                }
                continue
            }
            if let r = k.range(of: ".mlp.switch_mlp.gate_proj.") {
                let prefix = String(k[..<r.lowerBound])
                let suffix = String(k[r.upperBound...])
                if suffix == "weight_scale_2" {
                    out["\(prefix).mlp.experts.gate_up_proj.global_scale"] =
                        (val.reshaped(-1).asType(.float32)) * Float(2688.0)
                } else {
                    splitGate["\(prefix)|\(suffix)"] = val
                }
                continue
            }
            if let r = k.range(of: ".mlp.switch_mlp.up_proj.") {
                let prefix = String(k[..<r.lowerBound])
                let suffix = String(k[r.upperBound...])
                if suffix != "weight_scale_2" {
                    splitUp["\(prefix)|\(suffix)"] = val
                }
                continue
            }

            // Ensure FP32 router weights if stored BF16
            if k.hasSuffix(".mlp.gate.weight") || k.hasSuffix(".mlp.gate.e_score_correction_bias") {
                out[k] = val.asType(.float32)
            } else {
                out[k] = val
            }
        }

        // Interleave gate (even rows) and up (odd rows) into `gate_up_proj`!
        for (compound, gVal) in splitGate {
            guard let uVal = splitUp[compound] else { continue }
            let parts = compound.split(separator: "|", maxSplits: 1)
            let prefix = String(parts[0])
            let suffix = String(parts[1])
            let e = gVal.dim(0)
            let n = gVal.dim(1)
            let d = gVal.dim(2)
            let interleaved = stacked([gVal, uVal], axis: 2).reshaped(e, n * 2, d)
            out["\(prefix).mlp.experts.gate_up_proj.\(suffix)"] = interleaved
        }
        return out
    }

    private static func detectExpertFormat(
        path: String, weights: [String: MLXArray], inputDims: Int
    ) -> AppleExpertFormat? {
        guard let w = weights["\(path).weight"], let s = weights["\(path).scales"], w.dtype == .uint32
        else { return nil }
        let bits = w.dim(-1) * 32 / inputDims
        let groupSize = inputDims / s.dim(-1)
        if weights["\(path).biases"] != nil {
            return AppleExpertFormat(mode: .affine, bits: bits, groupSize: groupSize, hasGlobalScale: false)
        }
        let mode: QuantizationMode
        switch (bits, groupSize) {
        case (4, 16): mode = .nvfp4
        case (4, 32): mode = .mxfp4
        case (8, 32): mode = .mxfp8
        default: return nil
        }
        return AppleExpertFormat(
            mode: mode, bits: bits, groupSize: groupSize,
            hasGlobalScale: weights["\(path).global_scale"] != nil
        )
    }

    private static func upgradeQuantizedLayers(
        model: Inkling2AppleModel, weights: [String: MLXArray], text: Inkling2TextConfiguration
    ) throws {
        // Embed tokens
        if let w = weights["language_model.embed_tokens.weight"],
            let s = weights["language_model.embed_tokens.scales"],
            w.dtype == .uint32
        {
            let bits = w.dim(-1) * 32 / text.hiddenSize
            let gs = text.hiddenSize / s.dim(-1)
            let qEmb = QuantizedEmbedding(
                embeddingCount: text.vocabularySize, dimensions: text.hiddenSize,
                groupSize: gs, bits: bits, mode: .affine
            )
            try model.languageModel.update(
                modules: ModuleChildren(values: ["embed_tokens": .value(qEmb)]), verify: .none
            )
        }
        // LM Head
        if let w = weights["lm_head.weight"], let s = weights["lm_head.scales"], w.dtype == .uint32 {
            let bits = w.dim(-1) * 32 / text.hiddenSize
            let gs = text.hiddenSize / s.dim(-1)
            let qHead = QuantizedLinear(
                text.hiddenSize, text.vocabularySize, bias: false, groupSize: gs, bits: bits, mode: .affine
            )
            try model.update(modules: ModuleChildren(values: ["lm_head": .value(qHead)]), verify: .none)
        }
        // Per-layer attention linears
        let projNames = ["q_proj", "k_proj", "v_proj", "r_proj", "o_proj", "gate_proj", "sink_proj"]
        for i in 0 ..< text.hiddenLayers {
            let attn = model.languageModel.layers[i].attention
            let base = "language_model.layers.\(i).self_attn"
            var updates: [String: NestedItem<String, Module>] = [:]
            for pname in projNames {
                guard let w = weights["\(base).\(pname).weight"],
                    let s = weights["\(base).\(pname).scales"],
                    w.dtype == .uint32
                else { continue }
                let inDims = (pname == "o_proj") ? (attn.heads * attn.headDim) : text.hiddenSize
                let outDims = w.dim(0)
                let bits = w.dim(-1) * 32 / inDims
                let gs = inDims / s.dim(-1)
                let ql = QuantizedLinear(inDims, outDims, bias: false, groupSize: gs, bits: bits, mode: .affine)
                updates[pname] = .value(ql)
            }
            if !updates.isEmpty {
                try attn.update(modules: ModuleChildren(values: updates), verify: .none)
            }
        }
    }
}
