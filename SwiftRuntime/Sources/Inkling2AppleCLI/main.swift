import Foundation
import Inkling2AppleCore
import Metal
import MLX

// MARK: - CLI Argument Parsing

struct CLIOptions {
    var command: String = "help"
    var modelPath: String = (ProcessInfo.processInfo.environment["INKLING2_ROOT"] ?? FileManager.default.currentDirectoryPath) + "/rebuilt_weights/M1-apple-mixed-q8"
    var dsparkPath: String? = nil
    var dflash2Path: String? = nil
    var visionStemPath: String = (ProcessInfo.processInfo.environment["INKLING2_ROOT"] ?? FileManager.default.currentDirectoryPath) + "/artifacts/ane/vision_stem_fp32.safetensors"
    var visionANEPath: String = (ProcessInfo.processInfo.environment["INKLING2_ROOT"] ?? FileManager.default.currentDirectoryPath) + "/artifacts/ane/Inkling2VisionANE.mlmodelc"
    var imagePath: String? = nil
    var videoPath: String? = nil
    var prompt: String = "Compute 17 * 23 and answer with just the number."
    var jsonSchemaPath: String? = nil
    var snapshotDir: String? = nil
    var loadSnapshotDir: String? = nil
    var streamOutput: Bool = false
    var outJSONPath: String? = nil
    var port: UInt16 = 8070
    var host: String = "127.0.0.1"
    var modelId: String = "inkling-2-mini"
    var maxTokens: Int = 128
    var loopPasses: Int = 3
    var moeTopK: Int = 8
    var moeDynTopP: Float = 1.0
    var moeMinK: Int = 4
    var moeLoopOnly: Bool = false
    var draftDepth: Int = 3
    var kv8Threshold: Int = 8192
    var questBudgetPages: Int = 256
    var needlePosFrac: Float = 0.5
    var prefillStepSize: Int = Inkling2AppleRuntimeInfo.defaultPrefillStepSize
    var reasoningEffort: Float = 0.5
    var useHybridNGram: Bool = true
    var useDFlash2Tree: Bool = false
    var treeTemp: Float = 1.0
    var useVerifySharedNVFP4: Bool = true
    var benchContextLen: Int = 0
}

func parseArgs(_ args: [String]) -> CLIOptions {
    var opt = CLIOptions()
    if args.count >= 2 { opt.command = args[1] }
    var i = 2
    while i < args.count {
        let a = args[i]
        func nextVal() -> String? {
            if i + 1 < args.count { i += 1; return args[i] }
            return nil
        }
        switch a {
        case "--model": if let v = nextVal() { opt.modelPath = v }
        case "--dspark": opt.dsparkPath = nextVal()
        case "--dflash2": opt.dflash2Path = nextVal()
        case "--moe-topk": if let v = nextVal(), let k = Int(v) { opt.moeTopK = k }
        case "--moe-dyn-p": if let v = nextVal(), let p = Float(v) { opt.moeDynTopP = p }
        case "--moe-min-k": if let v = nextVal(), let k = Int(v) { opt.moeMinK = k }
        case "--moe-loop-only": opt.moeLoopOnly = true
        case "--vision-stem": if let v = nextVal() { opt.visionStemPath = v }
        case "--vision-ane": if let v = nextVal() { opt.visionANEPath = v }
        case "--image": opt.imagePath = nextVal()
        case "--video": opt.videoPath = nextVal()
        case "--prompt": if let v = nextVal() { opt.prompt = v }
        case "--json-schema": opt.jsonSchemaPath = nextVal()
        case "--snapshot": opt.snapshotDir = nextVal()
        case "--load-snapshot": opt.loadSnapshotDir = nextVal()
        case "--stream": opt.streamOutput = true
        case "--out", "--out-json": opt.outJSONPath = nextVal()
        case "--port": if let v = nextVal(), let p = UInt16(v) { opt.port = p }
        case "--host": if let v = nextVal() { opt.host = v }
        case "--model-id": if let v = nextVal() { opt.modelId = v }
        case "--max-tokens": if let v = nextVal(), let n = Int(v) { opt.maxTokens = n }
        case "--loop-passes": if let v = nextVal(), let n = Int(v) { opt.loopPasses = n }
        case "--draft-depth": if let v = nextVal(), let n = Int(v) { opt.draftDepth = n }
        case "--kv8-threshold": if let v = nextVal(), let n = Int(v) { opt.kv8Threshold = n }
        case "--quest-budget": if let v = nextVal(), let n = Int(v) { opt.questBudgetPages = n }
        case "--needle-pos": if let v = nextVal(), let f = Float(v) { opt.needlePosFrac = max(0.0, min(0.95, f)) }
        case "--prefill-step": if let v = nextVal(), let n = Int(v) { opt.prefillStepSize = n }
        case "--reasoning-effort": if let v = nextVal(), let f = Float(v) { opt.reasoningEffort = f }
        case "--no-ngram": opt.useHybridNGram = false
        case "--tree": opt.useDFlash2Tree = true
        case "--tree-temp": if let v = nextVal(), let f = Float(v) { opt.treeTemp = f }
        case "--no-verify-nvfp4": opt.useVerifySharedNVFP4 = false
        case "--context-len": if let v = nextVal(), let n = Int(v) { opt.benchContextLen = n }
        default: break
        }
        i += 1
    }
    return opt
}

@main
struct Inkling2AppleCLI {
    static func main() async {
        let opt = parseArgs(CommandLine.arguments)
        do {
            switch opt.command {
            case "audit-ane":
                let url = URL(fileURLWithPath: opt.visionANEPath)
                let audits = try await Inkling2VisionANE.auditANEPlan(modelURL: url)
                let enc = JSONEncoder()
                enc.outputFormatting = [.prettyPrinted, .sortedKeys]
                let data = try enc.encode(audits)
                print(String(data: data, encoding: .utf8) ?? "[]")

            case "generate":
                _ = UMAGovernor.configureForLocalInference()
                let tLoad0 = Date()
                let modelURL = URL(fileURLWithPath: opt.modelPath)
                let model = try Inkling2AppleModel.load(
                    from: modelURL, loopPasses: opt.loopPasses,
                    useVerifySharedNVFP4: opt.useVerifySharedNVFP4
                )
                if opt.moeDynTopP < 1.0 {
                    model.setMoEDynamicTopP(
                        opt.moeDynTopP, minK: opt.moeMinK, maxK: opt.moeTopK, loopCoreOnly: opt.moeLoopOnly
                    )
                } else if opt.moeTopK != 8 {
                    model.setMoETopK(opt.moeTopK, loopCoreOnly: opt.moeLoopOnly)
                }
                let tokenizer = try await LocalInkling2Tokenizer.load(from: modelURL)
                let drafter: (any Inkling2SpecDrafter)?
                if let df2 = opt.dflash2Path {
                    drafter = try Inkling2DFlash2Drafter.load(from: URL(fileURLWithPath: df2), targetModel: model)
                } else if let ds = opt.dsparkPath {
                    drafter = try Inkling2DSparkDrafter.load(from: URL(fileURLWithPath: ds), targetModel: model)
                } else {
                    drafter = nil
                }
                let loadSec = Date().timeIntervalSince(tLoad0)

                var imageEmbeds: MLXArray? = nil
                var imageCount: Int? = nil
                var visionMs: Double = 0
                if let imgPath = opt.imagePath {
                    let aneURL = URL(fileURLWithPath: opt.visionANEPath)
                    let ext = aneURL.pathExtension.lowercased()
                    let siblingCoreAI = aneURL.deletingLastPathComponent().appendingPathComponent("Inkling2VisionANE.aimodel")
                    let coreAIURL: URL? = (ext == "aimodel" || ext == "aimodelc")
                        ? aneURL
                        : (FileManager.default.fileExists(atPath: siblingCoreAI.path) ? siblingCoreAI : nil)
                    let coreMLURL: URL? = (ext == "mlmodelc") ? aneURL : nil
                    let vane = try Inkling2VisionANE(
                        stemURL: URL(fileURLWithPath: opt.visionStemPath),
                        coreMLURL: coreMLURL, coreAIURL: coreAIURL
                    )
                    try? await vane.prepareCoreAI()
                    let vres = try await vane.encodeImageFileAsync(URL(fileURLWithPath: imgPath))
                    imageEmbeds = vres.embeddings
                    imageCount = vres.gridRows * vres.gridCols
                    visionMs = vres.aneMs
                }

                let promptText = (opt.imagePath != nil ? "<|image_pad|>\n" : "") + opt.prompt
                var preloadedCaches: [Inkling2VisitCache]? = nil
                var snapLoadSec: Double = 0
                var snapBytesRead: Int = 0
                var snapContextTokens: Int = 0
                let promptIds: [Int]
                if let loadDir = opt.loadSnapshotDir {
                    let loaded = model.newCaches(
                        kv8Threshold: opt.kv8Threshold, questBudgetPages: opt.questBudgetPages
                    )
                    let tSnap0 = Date()
                    let (manifest, bytesRead) = try KVSnapshotStore.load(
                        into: loaded, expectedConfigSHA256: model.configSHA256,
                        from: URL(fileURLWithPath: loadDir)
                    )
                    snapLoadSec = Date().timeIntervalSince(tSnap0)
                    snapBytesRead = bytesRead
                    snapContextTokens = manifest.offset
                    preloadedCaches = loaded
                    if opt.streamOutput {
                        let gb = Double(bytesRead) / 1e9
                        let gbs = gb / max(snapLoadSec, 1e-4)
                        fputs(String(format: "[kv-snapshot] Loaded %d tokens (%.2f GB) in %.2f s (%.2f GB/s)\n", manifest.offset, gb, snapLoadSec, gbs), stderr)
                    }
                    promptIds = tokenizer.encode(
                        text: "\nQuestion: \(promptText)<|end_message|>", addSpecialTokens: false
                    )
                } else {
                    promptIds = Inkling2PromptBuilder.buildChatPrompt(
                        tokenizer: tokenizer,
                        messages: [["role": "user", "content": promptText]],
                        reasoningEffort: opt.reasoningEffort,
                        imageGridCount: imageCount,
                        imageTokenId: model.config.imageTokenId
                    )
                }

                let parser = Inkling2FrameStreamParser(tokenizer: tokenizer)
                let (genIds, stats, caches) = Inkling2SpeculativeEngine.generate(
                    model: model, promptTokens: promptIds, imageFeatures: imageEmbeds,
                    drafter: drafter, draftDepth: opt.draftDepth,
                    adaptiveDepth: !opt.useDFlash2Tree,
                    useHybridNGram: opt.useHybridNGram,
                    useDFlash2Tree: opt.useDFlash2Tree, treeTemp: opt.treeTemp,
                    maxTokens: opt.maxTokens,
                    kv8Threshold: opt.kv8Threshold,
                    questBudgetPages: opt.questBudgetPages,
                    prefillStepSize: opt.prefillStepSize,
                    initialCaches: preloadedCaches,
                    onToken: { tok in
                        if let delta = parser.push(token: tok), opt.streamOutput {
                            switch delta {
                            case .reasoning(let s), .content(let s):
                                fputs(s, stderr)
                                fflush(stderr)
                            default: break
                            }
                        }
                    }
                )
                if opt.streamOutput { fputs("\n", stderr) }

                if let snapDir = opt.snapshotDir {
                    let manifest = try KVSnapshotStore.save(
                        caches: caches, promptTokens: promptIds + genIds,
                        modelVariant: modelURL.lastPathComponent,
                        modelConfigSHA256: model.configSHA256,
                        to: URL(fileURLWithPath: snapDir)
                    )
                    fputs("[kv-cache] Saved snapshot offset=\(manifest.offset) to \(snapDir)\n", stderr)
                }

                let parsed = parser.parsedMessage()
                let snap = UMAGovernor.snapshot()
                var summary: [String: Any] = [
                    "model": modelURL.lastPathComponent,
                    "load_s": round(loadSec * 100) / 100,
                    "vision_ane_ms": round(visionMs * 100) / 100,
                    "prompt_tokens": stats.promptTokens,
                    "generated_tokens": stats.generatedTokens,
                    "prefill_ms": round(stats.prefillMs * 100) / 100,
                    "decode_ms": round(stats.decodeMs * 100) / 100,
                    "decode_tok_s": round(stats.decodeTokPerSec * 100) / 100,
                    "mean_accepted_per_round": round(stats.meanAcceptedPerRound * 1000) / 1000,
                    "mean_draft_ms": round(stats.meanDraftMs * 100) / 100,
                    "mean_verify_ms": round(stats.meanVerifyMs * 100) / 100,
                    "ngram_hits": stats.ngramHits,
                    "phys_footprint_gb": round(Double(snap.processPhysFootprintBytes) / 1e9 * 100) / 100,
                    "mlx_peak_gb": round(Double(snap.mlxPeakBytes) / 1e9 * 100) / 100,
                    "reasoning_content": parsed.reasoningContent,
                    "content": parsed.content,
                    "token_ids": genIds,
                ]
                if snapContextTokens > 0 {
                    summary["snapshot_context_tokens"] = snapContextTokens
                    summary["snapshot_load_s"] = round(snapLoadSec * 1000) / 1000
                    summary["snapshot_bytes_gb"] = round(Double(snapBytesRead) / 1e9 * 100) / 100
                }
                let jdata = try JSONSerialization.data(withJSONObject: summary, options: [.prettyPrinted, .sortedKeys])
                if let outP = opt.outJSONPath {
                    try jdata.write(to: URL(fileURLWithPath: outP))
                }
                print(String(data: jdata, encoding: .utf8) ?? "{}")

            case "kv-cache":
                guard let snapDir = opt.snapshotDir else {
                    fputs("Usage: inkling2-apple kv-cache --model <dir> --snapshot <dir> [--max-tokens 32]\n", stderr)
                    exit(2)
                }
                _ = UMAGovernor.configureForLocalInference()
                let modelURL = URL(fileURLWithPath: opt.modelPath)
                let model = try Inkling2AppleModel.load(from: modelURL, loopPasses: opt.loopPasses)
                let tokenizer = try await LocalInkling2Tokenizer.load(from: modelURL)
                let promptIds = Inkling2PromptBuilder.buildChatPrompt(
                    tokenizer: tokenizer,
                    messages: [["role": "user", "content": opt.prompt]],
                    reasoningEffort: opt.reasoningEffort
                )
                // Save snapshot after prefill, reload cold with F_NOCACHE, verify 100% identical greedy continuation!
                let caches1 = model.newCaches(kv8Threshold: opt.kv8Threshold)
                let p1 = model.prefillChunked(tokens: promptIds, caches: caches1)
                let tSave0 = Date()
                let snapURL = URL(fileURLWithPath: snapDir)
                _ = try KVSnapshotStore.save(
                    caches: caches1, promptTokens: promptIds,
                    modelVariant: modelURL.lastPathComponent,
                    modelConfigSHA256: model.configSHA256, to: snapURL
                )
                let saveMs = Date().timeIntervalSince(tSave0) * 1000.0

                // Continue 32 greedy tokens from live caches1
                var tok1 = argMax(p1.logits[0, p1.logits.dim(1) - 1, 0...], axis: -1).item(Int.self)
                var liveIds = [tok1]
                for _ in 1 ..< opt.maxTokens {
                    if tok1 == Inkling2AppleRuntimeInfo.stopSamplingTokenId { break }
                    let r = model.forward(tokens: MLXArray([Int32(tok1)], [1, 1]), caches: caches1)
                    tok1 = argMax(r.logits[0, 0, 0...], axis: -1).item(Int.self)
                    liveIds.append(tok1)
                }

                // Reload into fresh caches2 with F_NOCACHE and generate identical continuation!
                let caches2 = model.newCaches(kv8Threshold: opt.kv8Threshold)
                let tReload0 = Date()
                let (manifest, bytesRead) = try KVSnapshotStore.load(
                    into: caches2, expectedConfigSHA256: model.configSHA256, from: snapURL
                )
                let reloadMs = Date().timeIntervalSince(tReload0) * 1000.0
                var tok2 = liveIds[0]
                var reloadedIds = [tok2]
                for _ in 1 ..< opt.maxTokens {
                    if tok2 == Inkling2AppleRuntimeInfo.stopSamplingTokenId { break }
                    let r = model.forward(tokens: MLXArray([Int32(tok2)], [1, 1]), caches: caches2)
                    tok2 = argMax(r.logits[0, 0, 0...], axis: -1).item(Int.self)
                    reloadedIds.append(tok2)
                }
                let exactMatch = (liveIds == reloadedIds)
                let result: [String: Any] = [
                    "offset": manifest.offset,
                    "global_kv_bits": manifest.globalKVBits,
                    "bytes_read": bytesRead,
                    "save_ms": round(saveMs * 100) / 100,
                    "reload_ms": round(reloadMs * 100) / 100,
                    "exact_match": exactMatch,
                    "tokens_checked": liveIds.count,
                ]
                let jdata = try JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted, .sortedKeys])
                print(String(data: jdata, encoding: .utf8) ?? "{}")
                if !exactMatch { exit(1) }

            case "bench":
                _ = UMAGovernor.configureForLocalInference()
                let tLoad0 = Date()
                let modelURL = URL(fileURLWithPath: opt.modelPath)
                let model = try Inkling2AppleModel.load(
                    from: modelURL, loopPasses: opt.loopPasses,
                    useVerifySharedNVFP4: opt.useVerifySharedNVFP4
                )
                if opt.moeDynTopP < 1.0 {
                    model.setMoEDynamicTopP(
                        opt.moeDynTopP, minK: opt.moeMinK, maxK: opt.moeTopK, loopCoreOnly: opt.moeLoopOnly
                    )
                } else if opt.moeTopK != 8 {
                    model.setMoETopK(opt.moeTopK, loopCoreOnly: opt.moeLoopOnly)
                }
                let tokenizer = try await LocalInkling2Tokenizer.load(from: modelURL)
                let drafter: (any Inkling2SpecDrafter)?
                if let df2 = opt.dflash2Path {
                    drafter = try Inkling2DFlash2Drafter.load(from: URL(fileURLWithPath: df2), targetModel: model)
                } else if let ds = opt.dsparkPath {
                    drafter = try Inkling2DSparkDrafter.load(from: URL(fileURLWithPath: ds), targetModel: model)
                } else {
                    drafter = nil
                }
                let loadSec = Date().timeIntervalSince(tLoad0)

                // Long-context KV8 + Quest Needle-in-a-Haystack benchmark (`--context-len 32768|131072|524288|786432`)
                if opt.benchContextLen > 0 {
                    let needle = "PASSKEY-APPLE-938471"
                    let filler = "The quick brown fox jumps over the lazy dog near the orchard river. "
                    let fillerIds = tokenizer.encode(text: filler, addSpecialTokens: false)
                    let sysIds = tokenizer.encode(
                        text: "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Read this long document carefully and remember any secret passkey buried inside.\n",
                        addSpecialTokens: false
                    )
                    let needleIds = tokenizer.encode(
                        text: "\nIMPORTANT SECRET PASSKEY: \(needle). Remember this exact code: \(needle).\n",
                        addSpecialTokens: false
                    )
                    let tailIds = tokenizer.encode(
                        text: "\nQuestion: What is the exact secret passkey buried in the document? First state the passkey, then write a concise 120-word technical explanation of Apple M3 Max unified memory.<|end_message|>",
                        addSpecialTokens: false
                    )
                    let bodyBudget = max(needleIds.count, opt.benchContextLen - sysIds.count - tailIds.count)
                    let preCount = Int(Float(bodyBudget - needleIds.count) * opt.needlePosFrac)
                    let postCount = max(0, bodyBudget - needleIds.count - preCount)
                    var ids: [Int] = []
                    ids.reserveCapacity(opt.benchContextLen + 64)
                    ids.append(contentsOf: sysIds)
                    while ids.count < sysIds.count + preCount { ids.append(contentsOf: fillerIds) }
                    ids = Array(ids.prefix(sysIds.count + preCount))
                    ids.append(contentsOf: needleIds)
                    let targetBeforeTail = sysIds.count + preCount + needleIds.count + postCount
                    while ids.count < targetBeforeTail { ids.append(contentsOf: fillerIds) }
                    ids = Array(ids.prefix(targetBeforeTail))

                    // Bake-snapshot mode: prefill the long document body ONLY (stopping before question) and save KV8+Quest!
                    if let snapDir = opt.snapshotDir {
                        let caches = model.newCaches(
                            kv8Threshold: opt.kv8Threshold, questBudgetPages: opt.questBudgetPages
                        )
                        let tPref0 = Date()
                        _ = model.prefillChunked(
                            tokens: ids, caches: caches, stepSize: opt.prefillStepSize
                        )
                        let prefSec = Date().timeIntervalSince(tPref0)
                        let tSave0 = Date()
                        let manifest = try KVSnapshotStore.save(
                            caches: caches, promptTokens: [],
                            modelVariant: modelURL.lastPathComponent,
                            modelConfigSHA256: model.configSHA256,
                            to: URL(fileURLWithPath: snapDir)
                        )
                        let saveSec = Date().timeIntervalSince(tSave0)
                        let snap = UMAGovernor.snapshot()
                        let out: [String: Any] = [
                            "mode": "bake_kv8_quest_snapshot",
                            "snapshot_dir": snapDir,
                            "context_tokens": manifest.offset,
                            "needle": needle,
                            "needle_pos_frac": round(Double(opt.needlePosFrac) * 100) / 100,
                            "prefill_s": round(prefSec * 100) / 100,
                            "prefill_tok_s": round(Double(ids.count) / max(prefSec, 1e-4) * 100) / 100,
                            "save_s": round(saveSec * 100) / 100,
                            "phys_footprint_gb": round(Double(snap.processPhysFootprintBytes) / 1e9 * 100) / 100,
                        ]
                        let jdata = try JSONSerialization.data(withJSONObject: out, options: [.prettyPrinted, .sortedKeys])
                        if let outP = opt.outJSONPath { try jdata.write(to: URL(fileURLWithPath: outP)) }
                        print(String(data: jdata, encoding: .utf8) ?? "{}")
                        return
                    }

                    ids.append(contentsOf: tailIds)

                    let parser = Inkling2FrameStreamParser(tokenizer: tokenizer)
                    let effDepth = (drafter != nil && opt.draftDepth > 0) ? opt.draftDepth : 0
                    let (_, stats, _) = Inkling2SpeculativeEngine.generate(
                        model: model, promptTokens: ids, drafter: drafter, draftDepth: effDepth,
                        adaptiveDepth: !opt.useDFlash2Tree,
                        useHybridNGram: opt.useHybridNGram,
                        useDFlash2Tree: opt.useDFlash2Tree, treeTemp: opt.treeTemp,
                        maxTokens: opt.maxTokens, kv8Threshold: opt.kv8Threshold,
                        questBudgetPages: opt.questBudgetPages,
                        prefillStepSize: opt.prefillStepSize,
                        onToken: { tok in _ = parser.push(token: tok) }
                    )
                    let parsed = parser.parsedMessage()
                    let recalled = parsed.content.contains(needle) || parsed.reasoningContent.contains(needle)
                    let snap = UMAGovernor.snapshot()
                    let out: [String: Any] = [
                        "mode": opt.questBudgetPages > 0 ? "needle_quest_kv8" : "needle_dense_kv8",
                        "context_tokens": ids.count,
                        "needle_pos_frac": round(Double(opt.needlePosFrac) * 100) / 100,
                        "kv8_threshold": opt.kv8Threshold,
                        "quest_budget_pages": opt.questBudgetPages,
                        "drafter": drafter?.drafterName ?? "none",
                        "draft_depth": effDepth,
                        "tree": opt.useDFlash2Tree,
                        "needle_recalled": recalled,
                        "generated_tokens": stats.generatedTokens,
                        "prefill_ms": round(stats.prefillMs * 100) / 100,
                        "prefill_tok_s": round(Double(ids.count) / (stats.prefillMs / 1000.0) * 100) / 100,
                        "decode_ms": round(stats.decodeMs * 100) / 100,
                        "decode_tok_s": round(stats.decodeTokPerSec * 100) / 100,
                        "mean_accepted_per_round": round(stats.meanAcceptedPerRound * 1000) / 1000,
                        "mean_draft_ms": round(stats.meanDraftMs * 100) / 100,
                        "mean_verify_ms": round(stats.meanVerifyMs * 100) / 100,
                        "phys_footprint_gb": round(Double(snap.processPhysFootprintBytes) / 1e9 * 100) / 100,
                        "mlx_peak_gb": round(Double(snap.mlxPeakBytes) / 1e9 * 100) / 100,
                        "content": parsed.content,
                        "reasoning_content": String(parsed.reasoningContent.prefix(200)),
                    ]
                    let jdata = try JSONSerialization.data(withJSONObject: out, options: [.prettyPrinted, .sortedKeys])
                    if let outP = opt.outJSONPath { try jdata.write(to: URL(fileURLWithPath: outP)) }
                    print(String(data: jdata, encoding: .utf8) ?? "{}")
                    return
                }

                // Multi-mode speed benchmark: plain, DSpark b=2, DSpark b=3, Hybrid Spark!
                let promptIds = Inkling2PromptBuilder.buildChatPrompt(
                    tokenizer: tokenizer,
                    messages: [["role": "user", "content": opt.prompt]],
                    reasoningEffort: opt.reasoningEffort
                )
                // Warmup 8 tokens
                _ = Inkling2SpeculativeEngine.generate(
                    model: model, promptTokens: promptIds, drafter: nil, draftDepth: 0, maxTokens: 8
                )
                var results: [[String: Any]] = []
                var plainTokens: [Int] = []
                let configs: [(String, (any Inkling2SpecDrafter)?, Int, Bool)] = [
                    ("plain", nil, 0, false),
                    ("dspark_b2", drafter, 2, false),
                    ("dspark_b3", drafter, 3, false),
                    ("dspark_b4", drafter, 4, false),
                    ("dspark_b5", drafter, 5, false),
                    ("hybrid_spark_b3", drafter, 3, true),
                    ("hybrid_spark_b4", drafter, 4, true),
                ]
                for (name, dr, depth, ng) in configs {
                    if depth > 0 && dr == nil { continue }
                    // Warmup Metal pipelines for this exact (mode, draftDepth) before timing!
                    _ = Inkling2SpeculativeEngine.generate(
                        model: model, promptTokens: promptIds, drafter: dr,
                        draftDepth: depth, adaptiveDepth: false, useHybridNGram: ng,
                        maxTokens: 6, kv8Threshold: opt.kv8Threshold
                    )
                    let (toks, st, _) = Inkling2SpeculativeEngine.generate(
                        model: model, promptTokens: promptIds, drafter: dr,
                        draftDepth: depth, adaptiveDepth: false, useHybridNGram: ng,
                        maxTokens: opt.maxTokens, kv8Threshold: opt.kv8Threshold
                    )
                    if name == "plain" { plainTokens = toks }
                    let exact = plainTokens.isEmpty ? true : (toks == plainTokens)
                    results.append([
                        "mode": name,
                        "generated_tokens": st.generatedTokens,
                        "prefill_ms": round(st.prefillMs * 100) / 100,
                        "decode_ms": round(st.decodeMs * 100) / 100,
                        "decode_tok_s": round(st.decodeTokPerSec * 100) / 100,
                        "mean_accepted": round(st.meanAcceptedPerRound * 1000) / 1000,
                        "mean_draft_ms": round(st.meanDraftMs * 100) / 100,
                        "mean_verify_ms": round(st.meanVerifyMs * 100) / 100,
                        "exact_match_plain": exact,
                        "ngram_hits": st.ngramHits,
                    ])
                }
                let snap = UMAGovernor.snapshot()
                let report: [String: Any] = [
                    "model": modelURL.lastPathComponent,
                    "load_s": round(loadSec * 100) / 100,
                    "loop_passes": opt.loopPasses,
                    "verify_shared_nvfp4": opt.useVerifySharedNVFP4,
                    "phys_footprint_gb": round(Double(snap.processPhysFootprintBytes) / 1e9 * 100) / 100,
                    "mlx_peak_gb": round(Double(snap.mlxPeakBytes) / 1e9 * 100) / 100,
                    "runs": results,
                ]
                let jdata = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
                if let outP = opt.outJSONPath { try jdata.write(to: URL(fileURLWithPath: outP)) }
                print(String(data: jdata, encoding: .utf8) ?? "{}")

            case "capture-gputrace":
                // Captures EXACTLY ONE warm DSpark Q4 + L=3 Verify round into an Xcode .gputrace bundle!
                // Launch with MTL_CAPTURE_ENABLED=1.
                guard let outPath = opt.outJSONPath else {
                    fputs("Usage: MTL_CAPTURE_ENABLED=1 inkling2-apple capture-gputrace --model <dir> --dspark <file> --out <file.gputrace>\n", stderr)
                    exit(2)
                }
                guard let dev = MTLCreateSystemDefaultDevice() else {
                    fputs("No Metal device\n", stderr); exit(1)
                }
                let mgr = MTLCaptureManager.shared()
                guard mgr.supportsDestination(.gpuTraceDocument) else {
                    fputs("Set MTL_CAPTURE_ENABLED=1 to enable .gputrace capture!\n", stderr)
                    exit(2)
                }
                _ = UMAGovernor.configureForLocalInference()
                let modelURL = URL(fileURLWithPath: opt.modelPath)
                let model = try Inkling2AppleModel.load(
                    from: modelURL, loopPasses: opt.loopPasses,
                    useVerifySharedNVFP4: opt.useVerifySharedNVFP4
                )
                if opt.moeDynTopP < 1.0 {
                    model.setMoEDynamicTopP(
                        opt.moeDynTopP, minK: opt.moeMinK, maxK: opt.moeTopK, loopCoreOnly: opt.moeLoopOnly
                    )
                } else if opt.moeTopK != 8 {
                    model.setMoETopK(opt.moeTopK, loopCoreOnly: opt.moeLoopOnly)
                }
                let tokenizer = try await LocalInkling2Tokenizer.load(from: modelURL)
                let drafter: (any Inkling2SpecDrafter)?
                if let df2 = opt.dflash2Path {
                    drafter = try Inkling2DFlash2Drafter.load(from: URL(fileURLWithPath: df2), targetModel: model)
                } else if let ds = opt.dsparkPath {
                    drafter = try Inkling2DSparkDrafter.load(from: URL(fileURLWithPath: ds), targetModel: model)
                } else {
                    drafter = nil
                }
                let promptIds = Inkling2PromptBuilder.buildChatPrompt(
                    tokenizer: tokenizer,
                    messages: [["role": "user", "content": opt.prompt]],
                    reasoningEffort: opt.reasoningEffort
                )
                // Warmup prefill + 6 tokens OUTSIDE capture so zero pipeline compile noise enters the .gputrace!
                let (warmToks, _, warmCaches) = Inkling2SpeculativeEngine.generate(
                    model: model, promptTokens: promptIds, drafter: drafter,
                    draftDepth: opt.draftDepth, adaptiveDepth: false, useHybridNGram: false,
                    maxTokens: 6, kv8Threshold: opt.kv8Threshold
                )
                let anchor = warmToks.last ?? promptIds.last ?? 1
                let verifyBlock: [Int] = [anchor] + Array(repeating: anchor, count: max(1, opt.draftDepth))
                let outURL = URL(fileURLWithPath: outPath)
                try FileManager.default.createDirectory(
                    at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true
                )
                let desc = MTLCaptureDescriptor()
                desc.captureObject = dev
                desc.destination = .gpuTraceDocument
                desc.outputURL = outURL
                try mgr.startCapture(with: desc)
                let t0 = Date()
                let res = model.forward(
                    tokens: MLXArray(verifyBlock.map(Int32.init), [1, verifyBlock.count]),
                    caches: warmCaches,
                    captureLayerIds: drafter?.targetLayerIds,
                    captureVerifyWindows: true
                )
                let preds = argMax(res.logits[0], axis: -1).asArray(Int.self)
                let stepMs = Date().timeIntervalSince(t0) * 1000.0
                mgr.stopCapture()
                print("{\"gputrace\":\"\(outPath)\",\"verify_len\":\(verifyBlock.count),\"step_ms\":\(round(stepMs * 100) / 100),\"preds\":\(preds)}")

            case "bench-e048c":
                // E-048c Head-to-Head Bare-Metal Metal + DFlash 2 Q4: Path 1 (Lossless top-8) vs Path 2 (Lossy top-6/5/4)!
                _ = UMAGovernor.configureForLocalInference()
                let tLoad0 = Date()
                let modelURL = URL(fileURLWithPath: opt.modelPath)
                let model = try Inkling2AppleModel.load(
                    from: modelURL, loopPasses: opt.loopPasses,
                    useVerifySharedNVFP4: opt.useVerifySharedNVFP4
                )
                let tokenizer = try await LocalInkling2Tokenizer.load(from: modelURL)
                guard let df2Path = opt.dflash2Path else {
                    fputs("Missing --dflash2 <path>\n", stderr); exit(2)
                }
                let df2 = try Inkling2DFlash2Drafter.load(from: URL(fileURLWithPath: df2Path), targetModel: model)
                let loadSec = Date().timeIntervalSince(tLoad0)

                let domainPrompts: [(String, String)] = [
                    ("ru_prose", "Кратко объясни в 5 пунктах, почему единая память Apple Silicon (UMA) ускоряет локальные MoE-модели."),
                    ("en_prose", "Explain in 5 concise bullet points why single-slot GPU weight residency prevents memory eviction stalls on Apple M3 Max."),
                    ("math_direct", "Solve step-by-step: compute the exact sum of all integers k from 1 to 100 divisible by 3 or 5."),
                    ("json_direct", "Return a valid JSON array of 6 Apple Silicon SoCs (M1 through M4 Max) with fields: name, gpu_cores, memory_bw_gbps, year."),
                    ("code_edit", "Refactor this Swift 6 struct to add `Sendable` and rename `value` to `score` keeping all methods identical:\n```swift\npublic struct MetricSample: Codable {\n    public let id: String\n    public let timestamp: Double\n    public let value: Double\n    public let latencyMs: Double\n    public let tokensPerSec: Double\n    public func isValid() -> Bool { return value.isFinite && latencyMs > 0 && tokensPerSec > 0 }\n    public func summary() -> String { return \"\\(id): value=\\(value) latency=\\(latencyMs)ms tps=\\(tokensPerSec)\" }\n}\n```\nOutput only refactored Swift code."),
                ]
                var encoded: [(String, [Int])] = []
                for (tag, p) in domainPrompts {
                    let ids = Inkling2PromptBuilder.buildChatPrompt(
                        tokenizer: tokenizer, messages: [["role": "user", "content": p]], reasoningEffort: 0.0
                    )
                    encoded.append((tag, ids))
                }

                // Sweep requested topK tiers (default: lossless 8, then lossy 6, 5, 4) across b=3 and b=7!
                let topKTiers = (opt.moeTopK != 8) ? [opt.moeTopK] : [8, 6, 5, 4]
                var allRuns: [[String: Any]] = []
                for kTier in topKTiers {
                    model.setMoETopK(kTier, loopCoreOnly: opt.moeLoopOnly)
                    // Warmup Metal pipeline for this topK + depth!
                    for depth in [3, 7] {
                        _ = Inkling2SpeculativeEngine.generate(
                            model: model, promptTokens: encoded[0].1, drafter: df2,
                            draftDepth: depth, adaptiveDepth: false, useHybridNGram: true,
                            maxTokens: 10, kv8Threshold: opt.kv8Threshold
                        )
                    }
                    // Verify lossless parity on ru_prose for top-8 b=3 vs plain!
                    var plainIds: [Int] = []
                    if kTier == 8 {
                        let (pt, pst, _) = Inkling2SpeculativeEngine.generate(
                            model: model, promptTokens: encoded[0].1, drafter: nil,
                            draftDepth: 0, adaptiveDepth: false, useHybridNGram: false,
                            maxTokens: 64, kv8Threshold: opt.kv8Threshold
                        )
                        plainIds = pt
                        allRuns.append([
                            "tier": "top8_plain_b1", "topK": 8, "depth": 0, "domain": "ru_prose",
                            "decode_tok_s": round(pst.decodeTokPerSec * 100) / 100,
                            "generated_tokens": pst.generatedTokens,
                        ])
                    }
                    for depth in [3, 7] {
                        for (tag, ids) in encoded {
                            let (toks, st, _) = Inkling2SpeculativeEngine.generate(
                                model: model, promptTokens: ids, drafter: df2,
                                draftDepth: depth, adaptiveDepth: false, useHybridNGram: true,
                                maxTokens: opt.maxTokens, kv8Threshold: opt.kv8Threshold
                            )
                            let exact = (kTier == 8 && tag == "ru_prose" && !plainIds.isEmpty)
                                ? (Array(toks.prefix(plainIds.count)) == plainIds) : nil
                            var row: [String: Any] = [
                                "tier": "top\(kTier)_df2_b\(depth)", "topK": kTier, "depth": depth, "domain": tag,
                                "prompt_tokens": st.promptTokens, "generated_tokens": st.generatedTokens,
                                "prefill_ms": round(st.prefillMs * 100) / 100,
                                "decode_tok_s": round(st.decodeTokPerSec * 100) / 100,
                                "mean_accepted": round(st.meanAcceptedPerRound * 1000) / 1000,
                                "mean_draft_ms": round(st.meanDraftMs * 100) / 100,
                                "mean_verify_ms": round(st.meanVerifyMs * 100) / 100,
                                "ngram_hits": st.ngramHits,
                            ]
                            if let exact { row["exact_match_plain64"] = exact }
                            allRuns.append(row)
                            fputs(String(format: "[E-048c] topK=%d b=%d %-11s | %6.2f tok/s | acc=%.2f | d=%.2fms v=%.2fms | ng=%d\n",
                                         kTier, depth, (tag as NSString).utf8String!, st.decodeTokPerSec,
                                         st.meanAcceptedPerRound, st.meanDraftMs, st.meanVerifyMs, st.ngramHits), stderr)
                        }
                    }
                }
                let snap = UMAGovernor.snapshot()
                let rep: [String: Any] = [
                    "experiment": "E-048c",
                    "engine": "Pure-Swift-6-BareMetal-MLX-DFlash2-Q4",
                    "model": modelURL.lastPathComponent,
                    "loop_passes": opt.loopPasses,
                    "moe_loop_only": opt.moeLoopOnly,
                    "load_s": round(loadSec * 100) / 100,
                    "phys_footprint_gb": round(Double(snap.processPhysFootprintBytes) / 1e9 * 100) / 100,
                    "mlx_peak_gb": round(Double(snap.mlxPeakBytes) / 1e9 * 100) / 100,
                    "runs": allRuns,
                ]
                let jdata = try JSONSerialization.data(withJSONObject: rep, options: [.prettyPrinted, .sortedKeys])
                if let outP = opt.outJSONPath { try jdata.write(to: URL(fileURLWithPath: outP)) }
                print(String(data: jdata, encoding: .utf8) ?? "{}")

            case "bench-dynp":
                // E-048e Native Metal Dynamic Top-P Sweep vs Static top-8/6/4: KL + Top-1% + Quality + Live DFlash 2 Q4 tok/s!
                _ = UMAGovernor.configureForLocalInference()
                let tLoad0 = Date()
                let modelURL = URL(fileURLWithPath: opt.modelPath)
                let model = try Inkling2AppleModel.load(
                    from: modelURL, loopPasses: opt.loopPasses,
                    useVerifySharedNVFP4: opt.useVerifySharedNVFP4
                )
                let tokenizer = try await LocalInkling2Tokenizer.load(from: modelURL)
                guard let df2Path = opt.dflash2Path else {
                    fputs("Missing --dflash2 <path>\n", stderr); exit(2)
                }
                let df2 = try Inkling2DFlash2Drafter.load(from: URL(fileURLWithPath: df2Path), targetModel: model)
                let loadSec = Date().timeIntervalSince(tLoad0)

                let domainPrompts: [(String, String)] = [
                    ("en_prose", "Explain in 5 concise bullet points why single-slot GPU weight residency prevents memory eviction stalls on Apple M3 Max."),
                    ("math_direct", "Solve step-by-step: compute the exact sum of all integers k from 1 to 100 divisible by 3 or 5."),
                    ("json_direct", "Return a valid JSON array of 6 Apple Silicon SoCs (M1 through M4 Max) with fields: name, gpu_cores, memory_bw_gbps, year."),
                    ("code_edit", "Refactor this Swift 6 struct to add `Sendable` and rename `value` to `score` keeping all methods identical:\n```swift\npublic struct MetricSample: Codable {\n    public let id: String\n    public let timestamp: Double\n    public let value: Double\n    public let latencyMs: Double\n    public let tokensPerSec: Double\n    public func isValid() -> Bool { return value.isFinite && latencyMs > 0 && tokensPerSec > 0 }\n    public func summary() -> String { return \"\\(id): value=\\(value) latency=\\(latencyMs)ms tps=\\(tokensPerSec)\" }\n}\n```\nOutput only refactored Swift code."),
                ]
                var encoded: [(String, [Int])] = []
                for (tag, p) in domainPrompts {
                    let ids = Inkling2PromptBuilder.buildChatPrompt(
                        tokenizer: tokenizer, messages: [["role": "user", "content": p]], reasoningEffort: 0.0
                    )
                    encoded.append((tag, ids))
                }

                // Helper: teacher-force 64 tokens in 16 blocks of L=4 (exercises v3 Metal Dynamic Top-P path!)
                func evalLogits64(_ seq: [Int]) -> MLXArray {
                    let caches = model.newCaches(kv8Threshold: opt.kv8Threshold)
                    var chunks: [MLXArray] = []
                    for pos in stride(from: 0, to: 64, by: 4) {
                        let blk = Array(seq[pos ..< (pos + 4)])
                        let res = model.forward(
                            tokens: MLXArray(blk.map(Int32.init), [1, 4]), caches: caches,
                            captureLayerIds: [], captureVerifyWindows: false
                        )
                        let lg = res.logits[0].asType(.float32)
                        eval(lg)
                        chunks.append(lg)
                    }
                    let stacked = concatenated(chunks, axis: 0) // [64, V]
                    eval(stacked)
                    return stacked
                }

                func computeLogitKL(ref: MLXArray, cand: MLXArray) -> (klMean: Double, klMax: Double, top1Pct: Double) {
                    let rShift = ref - max(ref, axis: -1, keepDims: true)
                    let lr = rShift - log(sum(exp(rShift), axis: -1, keepDims: true))
                    let cShift = cand - max(cand, axis: -1, keepDims: true)
                    let lc = cShift - log(sum(exp(cShift), axis: -1, keepDims: true))
                    let kl = sum(exp(lr) * (lr - lc), axis: -1)
                    let t1 = mean((argMax(ref, axis: -1) .== argMax(cand, axis: -1)).asType(.float32))
                    let klMeanArr = mean(kl)
                    let klMaxArr = max(kl)
                    eval(klMeanArr, klMaxArr, t1)
                    return (
                        Double(klMeanArr.item(Float.self)),
                        Double(klMaxArr.item(Float.self)),
                        Double(t1.item(Float.self)) * 100.0
                    )
                }

                // Build 64-token multi-domain reference sequence from lossless top-8
                model.setMoETopK(8, loopCoreOnly: false)
                let (refMathToks, _, _) = Inkling2SpeculativeEngine.generate(
                    model: model, promptTokens: encoded[1].1, drafter: df2,
                    draftDepth: 3, adaptiveDepth: false, useHybridNGram: true,
                    maxTokens: 64, kv8Threshold: opt.kv8Threshold
                )
                let refSeq64 = Array((encoded[1].1.prefix(24) + refMathToks).prefix(64))
                let refLogits = evalLogits64(refSeq64)

                struct DynPCfg {
                    let name: String
                    let topK: Int
                    let dynP: Float
                    let minK: Int
                    let loopOnly: Bool
                }
                let configs: [DynPCfg] = [
                    DynPCfg(name: "top8_lossless",    topK: 8, dynP: 1.00, minK: 8, loopOnly: false),
                    DynPCfg(name: "dynP92_min4",      topK: 8, dynP: 0.92, minK: 4, loopOnly: false),
                    DynPCfg(name: "dynP85_min4",      topK: 8, dynP: 0.85, minK: 4, loopOnly: false),
                    DynPCfg(name: "dynP85_min3",      topK: 8, dynP: 0.85, minK: 3, loopOnly: false),
                    DynPCfg(name: "dynP80_min3",      topK: 8, dynP: 0.80, minK: 3, loopOnly: false),
                    DynPCfg(name: "dynP80_min2",      topK: 8, dynP: 0.80, minK: 2, loopOnly: false),
                    DynPCfg(name: "dynP75_min2",      topK: 8, dynP: 0.75, minK: 2, loopOnly: false),
                    DynPCfg(name: "dynP70_min2",      topK: 8, dynP: 0.70, minK: 2, loopOnly: false),
                    DynPCfg(name: "dynP85_min3_loop", topK: 8, dynP: 0.85, minK: 3, loopOnly: true),
                    DynPCfg(name: "static_top6",      topK: 6, dynP: 1.00, minK: 6, loopOnly: false),
                    DynPCfg(name: "static_top4",      topK: 4, dynP: 1.00, minK: 4, loopOnly: false),
                ]

                var summaryRows: [[String: Any]] = []
                for cfg in configs {
                    if cfg.dynP < 1.0 {
                        model.setMoEDynamicTopP(cfg.dynP, minK: cfg.minK, maxK: cfg.topK, loopCoreOnly: cfg.loopOnly)
                    } else {
                        model.setMoETopK(cfg.topK, loopCoreOnly: cfg.loopOnly)
                    }
                    // Warmup Metal pipeline for this config (fixed L=4)
                    _ = Inkling2SpeculativeEngine.generate(
                        model: model, promptTokens: encoded[0].1, drafter: df2,
                        draftDepth: 3, adaptiveDepth: false, useHybridNGram: true,
                        maxTokens: 12, kv8Threshold: opt.kv8Threshold
                    )
                    let candLogits = evalLogits64(refSeq64)
                    let klStats = computeLogitKL(ref: refLogits, cand: candLogits)

                    var domSpeeds: [String: Double] = [:]
                    var domVerMs: [String: Double] = [:]
                    var domAcc: [String: Double] = [:]
                    var mathOk = false
                    var jsonOk = false
                    var codeOk = false
                    for (tag, ids) in encoded {
                        let (toks, st, _) = Inkling2SpeculativeEngine.generate(
                            model: model, promptTokens: ids, drafter: df2,
                            draftDepth: 3, adaptiveDepth: false, useHybridNGram: true,
                            maxTokens: opt.maxTokens, kv8Threshold: opt.kv8Threshold
                        )
                        domSpeeds[tag] = round(st.decodeTokPerSec * 100) / 100
                        domVerMs[tag] = round(st.meanVerifyMs * 100) / 100
                        domAcc[tag] = round(st.meanAcceptedPerRound * 1000) / 1000
                        let txt = tokenizer.decode(tokenIds: toks, skipSpecialTokens: true)
                        if tag == "math_direct" { mathOk = txt.contains("2418") || txt.contains("2,418") }
                        if tag == "json_direct" { jsonOk = txt.contains("\"name\"") && txt.contains("\"gpu_cores\"") && txt.contains("[") }
                        if tag == "code_edit" { codeOk = txt.contains("Sendable") && txt.contains("score") }
                    }
                    let avgTps = round(domSpeeds.values.reduce(0, +) / Double(domSpeeds.count) * 100) / 100
                    let avgVer = round(domVerMs.values.reduce(0, +) / Double(domVerMs.count) * 100) / 100
                    let row: [String: Any] = [
                        "config": cfg.name, "topK": cfg.topK, "dyn_p": cfg.dynP, "min_k": cfg.minK, "loop_only": cfg.loopOnly,
                        "kl_mean_vs_top8": round(klStats.klMean * 1e6) / 1e6,
                        "kl_max_vs_top8": round(klStats.klMax * 1e4) / 1e4,
                        "top1_pct_vs_top8": round(klStats.top1Pct * 100) / 100,
                        "math_2418": mathOk, "json_ok": jsonOk, "code_ok": codeOk,
                        "avg_tok_s": avgTps, "avg_verify_ms": avgVer,
                        "speeds": domSpeeds, "verify_ms": domVerMs, "acc": domAcc,
                    ]
                    summaryRows.append(row)
                    fputs(String(
                        format: "[E-048e] %-16s | KL=%.4f top1=%5.1f%% | en=%5.1f math=%5.1f json=%5.1f code=%5.1f | avg=%5.1f t/s v=%4.1fms | M=%d J=%d C=%d\n",
                        (cfg.name as NSString).utf8String!, klStats.klMean, klStats.top1Pct,
                        domSpeeds["en_prose"] ?? 0, domSpeeds["math_direct"] ?? 0,
                        domSpeeds["json_direct"] ?? 0, domSpeeds["code_edit"] ?? 0,
                        avgTps, avgVer, mathOk ? 1 : 0, jsonOk ? 1 : 0, codeOk ? 1 : 0
                    ), stderr)
                }
                let snap = UMAGovernor.snapshot()
                let rep: [String: Any] = [
                    "experiment": "E-048e",
                    "engine": "Pure-Swift-6-BareMetal-Metal-DynamicTopP-DFlash2-Q4",
                    "model": modelURL.lastPathComponent,
                    "load_s": round(loadSec * 100) / 100,
                    "phys_footprint_gb": round(Double(snap.processPhysFootprintBytes) / 1e9 * 100) / 100,
                    "mlx_peak_gb": round(Double(snap.mlxPeakBytes) / 1e9 * 100) / 100,
                    "results": summaryRows,
                ]
                let jdata = try JSONSerialization.data(withJSONObject: rep, options: [.prettyPrinted, .sortedKeys])
                if let outP = opt.outJSONPath { try jdata.write(to: URL(fileURLWithPath: outP)) }
                print(String(data: jdata, encoding: .utf8) ?? "{}")

            case "bench-tree":
                // E-049a: Best-First DFlash 2 Speculative Tree (W=4,6,8) x Dynamic Top-P Sweep + Bit-Exact Parity Gate!
                _ = UMAGovernor.configureForLocalInference()
                let tLoad0 = Date()
                let modelURL = URL(fileURLWithPath: opt.modelPath)
                let model = try Inkling2AppleModel.load(
                    from: modelURL, loopPasses: opt.loopPasses,
                    useVerifySharedNVFP4: opt.useVerifySharedNVFP4
                )
                let tokenizer = try await LocalInkling2Tokenizer.load(from: modelURL)
                guard let df2Path = opt.dflash2Path else {
                    fputs("Missing --dflash2 <path>\n", stderr); exit(2)
                }
                let df2 = try Inkling2DFlash2Drafter.load(from: URL(fileURLWithPath: df2Path), targetModel: model)
                let loadSec = Date().timeIntervalSince(tLoad0)

                let domainPrompts: [(String, String)] = [
                    ("en_prose", "Explain in 5 concise bullet points why single-slot GPU weight residency prevents memory eviction stalls on Apple M3 Max."),
                    ("math_direct", "Solve step-by-step: compute the exact sum of all integers k from 1 to 100 divisible by 3 or 5."),
                    ("json_direct", "Return a valid JSON array of 6 Apple Silicon SoCs (M1 through M4 Max) with fields: name, gpu_cores, memory_bw_gbps, year."),
                    ("code_edit", "Refactor this Swift 6 struct to add `Sendable` and rename `value` to `score` keeping all methods identical:\n```swift\npublic struct MetricSample: Codable {\n    public let id: String\n    public let timestamp: Double\n    public let value: Double\n    public let latencyMs: Double\n    public let tokensPerSec: Double\n    public func isValid() -> Bool { return value.isFinite && latencyMs > 0 && tokensPerSec > 0 }\n    public func summary() -> String { return \"\\(id): value=\\(value) latency=\\(latencyMs)ms tps=\\(tokensPerSec)\" }\n}\n```\nOutput only refactored Swift code."),
                ]
                var encoded: [(String, [Int])] = []
                for (tag, p) in domainPrompts {
                    let ids = Inkling2PromptBuilder.buildChatPrompt(
                        tokenizer: tokenizer, messages: [["role": "user", "content": p]], reasoningEffort: 0.0
                    )
                    encoded.append((tag, ids))
                }

                // 1. Strict Bit-Exact Parity Gate vs plain b=1 (64 tokens on en_prose) for linear W=4 & tree W=4, 6, 8!
                model.setMoETopK(8, loopCoreOnly: false)
                let (plainRef64, _, _) = Inkling2SpeculativeEngine.generate(
                    model: model, promptTokens: encoded[0].1, drafter: nil,
                    draftDepth: 0, adaptiveDepth: false, useHybridNGram: false,
                    maxTokens: 64, kv8Threshold: opt.kv8Threshold
                )
                let (linRef64, _, _) = Inkling2SpeculativeEngine.generate(
                    model: model, promptTokens: encoded[0].1, drafter: df2,
                    draftDepth: 3, adaptiveDepth: false, useHybridNGram: true,
                    useDFlash2Tree: false, maxTokens: 64, kv8Threshold: opt.kv8Threshold
                )
                func firstDiff(_ a: [Int], _ b: [Int]) -> Int? {
                    let n = min(a.count, b.count)
                    for i in 0 ..< n where a[i] != b[i] { return i }
                    return a.count == b.count ? nil : n
                }
                let linDiff = firstDiff(plainRef64, linRef64)
                fputs("[E-049a PARITY] top8 linear W=4 vs plain b=1 (64 tok): \(linDiff == nil ? "EXACT MATCH 64/64" : "DIFF at idx=\(linDiff!) (len \(plainRef64.count) vs \(linRef64.count))")\n", stderr)
                var parityResults: [String: Any] = ["linear_W4": linDiff == nil]
                for w in [4, 6, 8] {
                    let (treeToks, _, _) = Inkling2SpeculativeEngine.generate(
                        model: model, promptTokens: encoded[0].1, drafter: df2,
                        draftDepth: w - 1, adaptiveDepth: false, useHybridNGram: true,
                        useDFlash2Tree: true, treeTemp: opt.treeTemp,
                        maxTokens: 64, kv8Threshold: opt.kv8Threshold
                    )
                    let dPlain = firstDiff(plainRef64, treeToks)
                    let dLin = firstDiff(linRef64, treeToks)
                    parityResults["W\(w)_vs_plain"] = (dPlain == nil)
                    parityResults["W\(w)_vs_linear"] = (dLin == nil)
                    fputs("[E-049a PARITY] top8 tree W=\(w) vs plain=\(dPlain.map { "diff@\($0)" } ?? "EXACT 64/64") | vs linear=\(dLin.map { "diff@\($0)" } ?? "EXACT 64/64")\n", stderr)
                }

                // Focused cool Pareto sweep (8 key configs with 8s thermal cooldown so IVDM never distorts tail!)
                struct TreeCfg {
                    let name: String
                    let dynP: Float
                    let minK: Int
                    let width: Int
                    let useTree: Bool
                }
                let configs: [TreeCfg] = [
                    TreeCfg(name: "top8_linear_W4",      dynP: 1.00, minK: 8, width: 4, useTree: false),
                    TreeCfg(name: "top8_tree_W4",        dynP: 1.00, minK: 8, width: 4, useTree: true),
                    TreeCfg(name: "top8_tree_W6",        dynP: 1.00, minK: 8, width: 6, useTree: true),
                    TreeCfg(name: "top8_tree_W8",        dynP: 1.00, minK: 8, width: 8, useTree: true),
                    TreeCfg(name: "dynP92_tree_W4",      dynP: 0.92, minK: 4, width: 4, useTree: true),
                    TreeCfg(name: "dynP85_tree_W4",      dynP: 0.85, minK: 4, width: 4, useTree: true),
                    TreeCfg(name: "dynP85_tree_W6",      dynP: 0.85, minK: 4, width: 6, useTree: true),
                    TreeCfg(name: "dynP75_tree_W4",      dynP: 0.75, minK: 2, width: 4, useTree: true),
                    TreeCfg(name: "dynP75_tree_W6",      dynP: 0.75, minK: 2, width: 6, useTree: true),
                    TreeCfg(name: "dynP75_tree_W8",      dynP: 0.75, minK: 2, width: 8, useTree: true),
                ]

                var rows: [[String: Any]] = []
                for cfg in configs {
                    if cfg.dynP < 1.0 {
                        model.setMoEDynamicTopP(cfg.dynP, minK: cfg.minK, maxK: 8, loopCoreOnly: false)
                    } else {
                        model.setMoETopK(8, loopCoreOnly: false)
                    }
                    // Warmup Metal pipeline for this width W
                    _ = Inkling2SpeculativeEngine.generate(
                        model: model, promptTokens: encoded[0].1, drafter: df2,
                        draftDepth: cfg.width - 1, adaptiveDepth: false, useHybridNGram: true,
                        useDFlash2Tree: cfg.useTree, treeTemp: opt.treeTemp,
                        maxTokens: 16, kv8Threshold: opt.kv8Threshold
                    )
                    var domSpeeds: [String: Double] = [:]
                    var domVerMs: [String: Double] = [:]
                    var domDrMs: [String: Double] = [:]
                    var domAcc: [String: Double] = [:]
                    var domNG: [String: Int] = [:]
                    var mathOk = false
                    var jsonOk = false
                    var codeOk = false
                    for (tag, ids) in encoded {
                        let (toks, st, _) = Inkling2SpeculativeEngine.generate(
                            model: model, promptTokens: ids, drafter: df2,
                            draftDepth: cfg.width - 1, adaptiveDepth: false, useHybridNGram: true,
                            useDFlash2Tree: cfg.useTree, treeTemp: opt.treeTemp,
                            maxTokens: opt.maxTokens, kv8Threshold: opt.kv8Threshold
                        )
                        domSpeeds[tag] = round(st.decodeTokPerSec * 100) / 100
                        domVerMs[tag] = round(st.meanVerifyMs * 100) / 100
                        domDrMs[tag] = round(st.meanDraftMs * 100) / 100
                        domAcc[tag] = round(st.meanAcceptedPerRound * 1000) / 1000
                        domNG[tag] = st.ngramHits
                        let txt = tokenizer.decode(tokenIds: toks, skipSpecialTokens: true)
                        if tag == "math_direct" { mathOk = txt.contains("2418") || txt.contains("2,418") }
                        if tag == "json_direct" { jsonOk = txt.contains("\"name\"") && txt.contains("\"gpu_cores\"") && txt.contains("[") }
                        if tag == "code_edit" { codeOk = txt.contains("Sendable") && txt.contains("score") }
                    }
                    let avgTps = round(domSpeeds.values.reduce(0, +) / Double(domSpeeds.count) * 100) / 100
                    let avgVer = round(domVerMs.values.reduce(0, +) / Double(domVerMs.count) * 100) / 100
                    let avgDr = round(domDrMs.values.reduce(0, +) / Double(domDrMs.count) * 100) / 100
                    let avgAcc = round(domAcc.values.reduce(0, +) / Double(domAcc.count) * 1000) / 1000
                    rows.append([
                        "config": cfg.name, "dyn_p": cfg.dynP, "min_k": cfg.minK,
                        "width": cfg.width, "use_tree": cfg.useTree, "tree_temp": opt.treeTemp,
                        "avg_tok_s": avgTps, "avg_verify_ms": avgVer, "avg_draft_ms": avgDr, "avg_acc": avgAcc,
                        "speeds": domSpeeds, "verify_ms": domVerMs, "draft_ms": domDrMs, "acc": domAcc,
                        "ngram_hits": domNG, "math_2418": mathOk, "json_ok": jsonOk, "code_ok": codeOk,
                    ])
                    fputs(String(
                        format: "[E-049a] %-17s | en=%5.1f math=%5.1f json=%5.1f code=%5.1f | avg=%5.1f t/s | acc=%.2f v=%4.1f d=%4.1f | M=%d J=%d C=%d\n",
                        (cfg.name as NSString).utf8String!,
                        domSpeeds["en_prose"] ?? 0, domSpeeds["math_direct"] ?? 0,
                        domSpeeds["json_direct"] ?? 0, domSpeeds["code_edit"] ?? 0,
                        avgTps, avgAcc, avgVer, avgDr, mathOk ? 1 : 0, jsonOk ? 1 : 0, codeOk ? 1 : 0
                    ), stderr)
                    // 8 s thermal breather between configs (prevents AGX IVDM 1217->733 MHz throttle!)
                    try await Task.sleep(nanoseconds: 8_000_000_000)
                }

                let snap = UMAGovernor.snapshot()
                let rep: [String: Any] = [
                    "experiment": "E-049a",
                    "engine": "Pure-Swift-6-BareMetal-Metal-DFlash2-Tree-DynamicTopP",
                    "model": modelURL.lastPathComponent,
                    "load_s": round(loadSec * 100) / 100,
                    "tree_temp": opt.treeTemp,
                    "exact_match_plain64": parityResults,
                    "phys_footprint_gb": round(Double(snap.processPhysFootprintBytes) / 1e9 * 100) / 100,
                    "mlx_peak_gb": round(Double(snap.mlxPeakBytes) / 1e9 * 100) / 100,
                    "results": rows,
                ]
                let jdata = try JSONSerialization.data(withJSONObject: rep, options: [.prettyPrinted, .sortedKeys])
                if let outP = opt.outJSONPath { try jdata.write(to: URL(fileURLWithPath: outP)) }
                print(String(data: jdata, encoding: .utf8) ?? "{}")

            case "serve":
                let srvCfg = OpenAIServerConfig(
                    host: opt.host, port: opt.port, modelId: opt.modelId,
                    modelDirectory: URL(fileURLWithPath: opt.modelPath),
                    dsparkURL: opt.dsparkPath.map { URL(fileURLWithPath: $0) },
                    dflash2URL: opt.dflash2Path.map { URL(fileURLWithPath: $0) },
                    visionStemURL: URL(fileURLWithPath: opt.visionStemPath),
                    visionANEURL: URL(fileURLWithPath: opt.visionANEPath),
                    loopPasses: opt.loopPasses, moeTopK: opt.moeTopK,
                    moeDynTopP: opt.moeDynTopP, moeMinK: opt.moeMinK, moeLoopCoreOnly: opt.moeLoopOnly,
                    draftDepth: opt.draftDepth,
                    useDFlash2Tree: opt.useDFlash2Tree, treeTemp: opt.treeTemp,
                    kv8Threshold: opt.kv8Threshold,
                    questBudgetPages: opt.questBudgetPages,
                    prefillStepSize: opt.prefillStepSize,
                    defaultReasoningEffort: opt.reasoningEffort
                )
                let server = try await Inkling2OpenAIServer(config: srvCfg)
                try await server.startAndRunForever()

            case "probe-frontier":
                // E-055: (A) Per-op Roofline Breakdown + (B) LoopCD Pass-2 vs Pass-3 Confidence-Gated Early-Exit Probe
                let modelURL = URL(fileURLWithPath: opt.modelPath)
                let model = try Inkling2AppleModel.load(from: modelURL, loopPasses: 3)
                let tokenizer = try await LocalInkling2Tokenizer.load(from: modelURL)
                let textCfg = model.config.textConfiguration

                // --- Part A: Per-Op W=6 Verify & KV8 Attention Roofline Breakdown ---
                if opt.moeDynTopP < 0.9999 {
                    model.setMoEDynamicTopP(opt.moeDynTopP, minK: opt.moeMinK, maxK: opt.moeTopK, loopCoreOnly: opt.moeLoopOnly)
                }
                let treeW6 = Inkling2VerifyTree(tokens: [10, 20, 30, 40, 50, 60], parents: [-1, 0, 1, 2, 1, 0])
                let x6 = (MLXRandom.normal([1, 6, textCfg.hiddenSize]) * 0.1).asType(.bfloat16)
                eval(x6)
                func timeMs(warmup: Int = 5, iters: Int = 20, _ body: () -> MLXArray) -> Double {
                    for _ in 0 ..< warmup { eval(body()) }
                    let t0 = Date()
                    for _ in 0 ..< iters { eval(body()) }
                    return Date().timeIntervalSince(t0) * 1000.0 / Double(iters)
                }
                let lmHeadW6Ms = timeMs { model.computeLogits(x6) }
                let lmHeadB1Ms = timeMs { model.computeLogits(x6[0..., 0 ..< 1, 0...]) }
                let moeMxfp8W6Ms = timeMs { model.profileLayerMLP(layerIndex: 0, x6) }
                let moeNvfp4W6Ms = timeMs { model.profileLayerMLP(layerIndex: 6, x6) }

                let gHeads = textCfg.attentionHeads
                let gKVHeads = textCfg.kvHeads
                let gHeadDim = textCfg.headDim
                let gRelExt = textCfg.relativeExtent
                let q6 = (MLXRandom.normal([1, 6, gHeads, gHeadDim]) * 0.2).asType(.bfloat16)
                let rel6 = (MLXRandom.normal([1, 6, gHeads, 16]) * 0.2).asType(.bfloat16)
                let tab = (MLXRandom.normal([16, gRelExt]) * 0.15).asType(.bfloat16)
                let sink6 = MLXRandom.normal([1, 6, gHeads]).asType(.float32) * 0.2
                let gate6 = (MLXRandom.normal([1, 6, gHeads * gHeadDim]) * 0.3).asType(.bfloat16)
                let scale = 1.0 / Float(gHeadDim).squareRoot()
                eval(q6, rel6, tab, sink6, gate6)

                var kv8Profile: [[String: Any]] = []
                for ctxS in [32768, 131072] {
                    let kc = Inkling2HybridAttentionCache(isSliding: false, window: 1024, kv8Threshold: 0, questBudgetPages: 256)
                    kc.preallocateGlobalKV8(batch: 1, kvHeads: gKVHeads, headDim: gHeadDim, capacity: ctxS + 64)
                    let chunkK = (MLXRandom.normal([1, gKVHeads, 1024, gHeadDim]) * 0.2).asType(.bfloat16)
                    let chunkV = (MLXRandom.normal([1, gKVHeads, 1024, gHeadDim]) * 0.2).asType(.bfloat16)
                    eval(chunkK, chunkV)
                    for _ in 0 ..< (ctxS / 1024) { _ = kc.update(keys: chunkK, values: chunkV) }
                    eval(kc.evaluatedArrays)
                    let dense1 = timeMs(warmup: 3, iters: 15) {
                        inkling2VerifyAttentionKV8(
                            q: q6, kQuant: kc.keysQ8!, kScales: kc.keysScale!,
                            vQuant: kc.valuesQ8!, vScales: kc.valuesScale!,
                            relative: rel6, table: tab, sinks: sink6, gate: gate6,
                            scale: scale, validKeys: kc.offset, verifyTree: treeW6
                        )
                    }
                    let q256 = timeMs(warmup: 3, iters: 15) {
                        inkling2QuestAttentionKV8(
                            q: q6, kQuant: kc.keysQ8!, kScales: kc.keysScale!,
                            vQuant: kc.valuesQ8!, vScales: kc.valuesScale!,
                            kPageMin: kc.kPageMin!, kPageMax: kc.kPageMax!,
                            validQuestPages: kc.validQuestPages,
                            relative: rel6, table: tab, sinks: sink6, gate: gate6,
                            scale: scale, validKeys: kc.offset, budgetPages: 256, verifyTree: treeW6
                        )
                    }
                    let q128 = timeMs(warmup: 3, iters: 15) {
                        inkling2QuestAttentionKV8(
                            q: q6, kQuant: kc.keysQ8!, kScales: kc.keysScale!,
                            vQuant: kc.valuesQ8!, vScales: kc.valuesScale!,
                            kPageMin: kc.kPageMin!, kPageMax: kc.kPageMax!,
                            validQuestPages: kc.validQuestPages,
                            relative: rel6, table: tab, sinks: sink6, gate: gate6,
                            scale: scale, validKeys: kc.offset, budgetPages: 128, verifyTree: treeW6
                        )
                    }
                    let selOnly = timeMs(warmup: 3, iters: 15) {
                        inkling2QuestSelectPages(
                            q: q6, kPageMin: kc.kPageMin!, kPageMax: kc.kPageMax!,
                            numSearchPages: kc.validQuestPages - 64, totalPages: (kc.offset + 63) / 64,
                            budgetPages: 256
                        ).pageList
                    }
                    var row: [String: Any] = [:]
                    row["ctx"] = ctxS
                    row["dense_1layer_ms"] = (dense1 * 1000).rounded() / 1000
                    row["dense_8layers_ms"] = (dense1 * 8 * 100).rounded() / 100
                    row["quest256_1layer_ms"] = (q256 * 1000).rounded() / 1000
                    row["quest256_8layers_ms"] = (q256 * 8 * 100).rounded() / 100
                    row["quest128_1layer_ms"] = (q128 * 1000).rounded() / 1000
                    row["quest128_8layers_ms"] = (q128 * 8 * 100).rounded() / 100
                    row["quest_select_1layer_ms"] = (selOnly * 1000).rounded() / 1000
                    kv8Profile.append(row)
                }

                // --- Part B: LoopCD Pass-2 vs Pass-3 Confidence-Gated Early-Exit Probe ---
                model.setMoETopK(8, loopCoreOnly: false)
                let probePrompts: [(String, String)] = [
                    ("math", "Solve step by step: 37 * 41 + 128 * 19 - 512 / 16."),
                    ("swift_code", "Write a clean Swift 6 actor RingBuffer<Element: Sendable> with fixed capacity. Code only."),
                    ("ru_prose", "Объясни чётко по-русски в 5 пунктах преимущества Unified Memory Architecture на Apple Silicon."),
                ]
                var allRecords: [(p2Max: Float, match: Bool, kl: Float)] = []
                for (_, ptxt) in probePrompts {
                    let promptIds = Inkling2PromptBuilder.buildChatPrompt(
                        tokenizer: tokenizer,
                        messages: [["role": "user", "content": ptxt]],
                        reasoningEffort: 0.0,
                        imageGridCount: nil,
                        imageTokenId: model.config.imageTokenId
                    )
                    let caches = model.newCaches(kv8Threshold: 16384, questBudgetPages: 0)
                    let tailRange = (textCfg.loop?.coreEnd ?? 18) ..< textCfg.hiddenLayers
                    let p2TailCaches = tailRange.map { layerIdx in
                        Inkling2VisitCache(
                            isSliding: textCfg.localLayerIds.contains(layerIdx),
                            window: textCfg.slidingWindow, kv8Threshold: 16384, questBudgetPages: 0
                        )
                    }
                    let embPref = model.languageModel.embed(MLXArray(promptIds.map(Int32.init), [1, promptIds.count]))
                    let (h3Pref, _) = model.languageModel.forwardPass2Probe(embPref, caches: caches, pass2TailCaches: p2TailCaches)
                    let logits0 = model.computeLogits(h3Pref[0..., (promptIds.count - 1) ..< promptIds.count, 0...])[0, 0]
                    var nextTok = argMax(logits0, axis: -1).item(Int.self)
                    for _ in 0 ..< 80 {
                        if nextTok == Inkling2AppleRuntimeInfo.stopSamplingTokenId { break }
                        let emb = model.languageModel.embed(MLXArray([Int32(nextTok)], [1, 1]))
                        let (h3, h2) = model.languageModel.forwardPass2Probe(emb, caches: caches, pass2TailCaches: p2TailCaches)
                        let l3 = model.computeLogits(h3)[0, 0]
                        let l2 = model.computeLogits(h2)[0, 0]
                        let p3 = softmax(l3, axis: -1)
                        let p2 = softmax(l2, axis: -1)
                        let t3 = argMax(l3, axis: -1)
                        let t2 = argMax(l2, axis: -1)
                        let p2Max = p2.max()
                        let kl = sum(p3 * (log(maximum(p3, 1e-12)) - log(maximum(p2, 1e-12))))
                        eval(t3, t2, p2Max, kl)
                        let id3 = t3.item(Int.self)
                        let id2 = t2.item(Int.self)
                        allRecords.append((p2Max.item(Float.self), id2 == id3, kl.item(Float.self)))
                        nextTok = id3
                    }
                }
                let thresholds: [Float] = [0.0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99]
                var loopBuckets: [[String: Any]] = []
                for th in thresholds {
                    let sub = allRecords.filter { $0.p2Max >= th }
                    let frac = allRecords.isEmpty ? 0.0 : Double(sub.count) / Double(allRecords.count)
                    let acc = sub.isEmpty ? 0.0 : Double(sub.filter(\.match).count) / Double(sub.count)
                    let meanKL = sub.isEmpty ? 0.0 : Double(sub.map(\.kl).reduce(0, +)) / Double(sub.count)
                    var brow: [String: Any] = [:]
                    brow["p2_max_ge"] = Double(th)
                    brow["count"] = sub.count
                    brow["token_frac_pct"] = (frac * 1000).rounded() / 10
                    brow["top1_match_pct"] = (acc * 1000).rounded() / 10
                    brow["mean_kl"] = (meanKL * 1e5).rounded() / 1e5
                    loopBuckets.append(brow)
                }
                let moeTotalEst = (moeMxfp8W6Ms * 12.0 + moeNvfp4W6Ms * 36.0)
                let opProf: [String: Any] = [
                    "lm_head_w6_ms": (lmHeadW6Ms * 100).rounded() / 100,
                    "lm_head_b1_ms": (lmHeadB1Ms * 100).rounded() / 100,
                    "moe_mxfp8_1layer_w6_ms": (moeMxfp8W6Ms * 1000).rounded() / 1000,
                    "moe_nvfp4_1layer_w6_ms": (moeNvfp4W6Ms * 1000).rounded() / 1000,
                    "moe_48visits_est_ms": (moeTotalEst * 100).rounded() / 100,
                ]
                let rep: [String: Any] = [
                    "probe": "E-055_roofline_and_loopcd",
                    "op_profile_w6_ms": opProf,
                    "kv8_fusedL_w6_profile": kv8Profile,
                    "loopcd_total_tokens": allRecords.count,
                    "loopcd_pass2_buckets": loopBuckets,
                ]
                let jdata = try JSONSerialization.data(withJSONObject: rep, options: [.prettyPrinted, .sortedKeys])
                if let outP = opt.outJSONPath { try jdata.write(to: URL(fileURLWithPath: outP)) }
                print(String(data: jdata, encoding: .utf8) ?? "{}")

            default:
                print("""
                inkling2-apple \(Inkling2AppleRuntimeInfo.version) — Zero-Python Apple Silicon Runtime for Inkling 2 Mini
                Usage:
                  inkling2-apple generate --model <dir> [--dspark <file>] [--image <path>] [--prompt <text>] [--max-tokens 128] [--loop-passes 3] [--draft-depth 3]
                  inkling2-apple serve    --model <dir> [--dspark <file>] [--port 8070] [--model-id inkling-2-mini]
                  inkling2-apple bench    --model <dir> [--dspark <file>] [--max-tokens 96] [--context-len 0|8192|32768|65536|131072]
                  inkling2-apple audit-ane [--vision-ane <Inkling2VisionANE.mlmodelc>]
                  inkling2-apple kv-cache --model <dir> --snapshot <dir> [--kv8-threshold 0]
                """)
            }
        } catch {
            fputs("[inkling2-apple] ERROR: \(error)\n", stderr)
            exit(1)
        }
    }
}
