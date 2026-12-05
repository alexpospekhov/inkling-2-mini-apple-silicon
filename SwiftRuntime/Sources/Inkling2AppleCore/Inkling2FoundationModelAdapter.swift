import Foundation
import MLX
import MLXLMCommon

#if canImport(FoundationModels)
import FoundationModels
#endif

/// Configuration key for macOS 27 `FoundationModels` adapter caching (`Hashable` + `Sendable`).
public struct Inkling2FoundationModelConfiguration: Hashable, Sendable {
    public let modelDirectory: URL
    public let dsparkPath: URL?
    public let loopPasses: Int
    public let draftDepth: Int
    public let kv8Threshold: Int
    public let reasoningEffort: Float

    public init(
        modelDirectory: URL,
        dsparkPath: URL? = nil,
        loopPasses: Int = 3,
        draftDepth: Int = 3,
        kv8Threshold: Int = 8192,
        reasoningEffort: Float = 0.5
    ) {
        self.modelDirectory = modelDirectory
        self.dsparkPath = dsparkPath
        self.loopPasses = loopPasses
        self.draftDepth = draftDepth
        self.kv8Threshold = kv8Threshold
        self.reasoningEffort = reasoningEffort
    }
}

/// Actor-isolated engine cache keyed strictly by `Inkling2FoundationModelConfiguration` (`Hashable`),
/// preventing duplicate 18 GB model loads across `LanguageModelSession` calls and honoring `Task.isCancelled`.
public actor Inkling2EngineRegistry {
    public static let shared = Inkling2EngineRegistry()

    private struct LoadedBundle {
        let model: Inkling2AppleModel
        let tokenizer: LocalInkling2Tokenizer
        let drafter: Inkling2DSparkDrafter?
    }

    private var activeKey: Inkling2FoundationModelConfiguration?
    private var activeBundle: LoadedBundle?

    public func respond(
        configuration: Inkling2FoundationModelConfiguration,
        prompt: String,
        systemPrompt: String? = nil,
        jsonSchema: String? = nil,
        maxTokens: Int = 512
    ) async throws -> (parsed: Inkling2ParsedMessage, stats: SpeculativeGenerationStats) {
        try Task.checkCancellation()
        let bundle = try await ensureLoaded(configuration)
        try Task.checkCancellation()

        var messages: [[String: any Sendable]] = []
        if let sys = systemPrompt, !sys.isEmpty {
            messages.append(["role": "system", "content": sys])
        }
        messages.append(["role": "user", "content": prompt])

        let promptIds = Inkling2PromptBuilder.buildChatPrompt(
            tokenizer: bundle.tokenizer,
            messages: messages,
            reasoningEffort: configuration.reasoningEffort
        )

        // Constrained JSON path via XGrammar (`MLXGuidedGeneration` + `"x-order"` fix #393)
        if let schema = jsonSchema {
            let grammar = try Inkling2JSONGrammar(tokenizer: bundle.tokenizer, rawJSONSchema: schema)
            let caches = bundle.model.newCaches(kv8Threshold: configuration.kv8Threshold)
            let t0 = Date()
            let prefill = bundle.model.prefillChunked(tokens: promptIds, caches: caches)
            let prefillMs = Date().timeIntervalSince(t0) * 1000.0
            let t1 = Date()
            var logits = prefill.logits[0, prefill.logits.dim(1) - 1, 0...]
            var genIds: [Int] = []
            for _ in 0 ..< maxTokens {
                try Task.checkCancellation()
                let (masked, done) = try grammar.maskLogits(logits)
                if done { break }
                let tok = argMax(masked, axis: -1).item(Int.self)
                if tok == Inkling2AppleRuntimeInfo.stopSamplingTokenId { break }
                genIds.append(tok)
                if try grammar.commit(tokenId: tok) { break }
                let step = bundle.model.forward(
                    tokens: MLXArray([Int32(tok)], [1, 1]), caches: caches
                )
                logits = step.logits[0, 0, 0...]
            }
            let decodeMs = max(Date().timeIntervalSince(t1) * 1000.0, 1e-3)
            let text = bundle.tokenizer.decode(tokenIds: genIds, skipSpecialTokens: true)
            let parsed = Inkling2ParsedMessage(reasoningContent: "", content: text, toolCalls: [])
            let stats = SpeculativeGenerationStats(
                promptTokens: promptIds.count, generatedTokens: genIds.count,
                prefillMs: prefillMs, decodeMs: decodeMs,
                decodeTokPerSec: Double(genIds.count) / (decodeMs / 1000.0),
                verifyRounds: 0, totalDrafted: 0, totalAccepted: 0,
                meanAcceptedPerRound: 0, ngramHits: 0
            )
            return (parsed, stats)
        }

        // Unconstrained fast speculative path (DSpark + Hybrid Spark + ReplaySSM!)
        let parser = Inkling2FrameStreamParser(tokenizer: bundle.tokenizer)
        let (_, stats, _) = Inkling2SpeculativeEngine.generate(
            model: bundle.model,
            promptTokens: promptIds,
            drafter: bundle.drafter,
            draftDepth: configuration.draftDepth,
            maxTokens: maxTokens,
            kv8Threshold: configuration.kv8Threshold,
            onToken: { tok in _ = parser.push(token: tok) }
        )
        return (parser.parsedMessage(), stats)
    }

    public func evict() {
        activeBundle = nil
        activeKey = nil
        UMAGovernor.clearCache()
    }

    private func ensureLoaded(_ cfg: Inkling2FoundationModelConfiguration) async throws -> LoadedBundle {
        if let key = activeKey, key == cfg, let bundle = activeBundle {
            return bundle
        }
        // Evict previous model first (One-Metal-Model Rule on 48 GB UMA!)
        evict()
        _ = UMAGovernor.configureForLocalInference()
        let model = try Inkling2AppleModel.load(from: cfg.modelDirectory, loopPasses: cfg.loopPasses)
        let tokenizer = try await LocalInkling2Tokenizer.load(from: cfg.modelDirectory)
        let drafter: Inkling2DSparkDrafter?
        if let dp = cfg.dsparkPath, FileManager.default.fileExists(atPath: dp.path) {
            drafter = try Inkling2DSparkDrafter.load(from: dp, targetModel: model)
        } else {
            drafter = nil
        }
        let bundle = LoadedBundle(model: model, tokenizer: tokenizer, drafter: drafter)
        activeKey = cfg
        activeBundle = bundle
        return bundle
    }
}
