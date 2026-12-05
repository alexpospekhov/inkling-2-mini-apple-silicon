import CoreAI
import Foundation
import Inkling2CoreAI

private let defaultWork = URL(fileURLWithPath: ProcessInfo.processInfo.environment["INKLING2_ROOT"] ?? FileManager.default.currentDirectoryPath)
private let defaultCoreAIDirV5 = defaultWork.appendingPathComponent("artifacts/coreai_full_llm_v5")
private let defaultCoreAIDirV4 = defaultWork.appendingPathComponent("artifacts/coreai_full_llm_v4")
private let defaultCoreAIDirV3 = defaultWork.appendingPathComponent("artifacts/coreai_full_llm")
private var defaultCoreAIDir: URL {
    if FileManager.default.fileExists(atPath: defaultCoreAIDirV5.appendingPathComponent("Inkling2_Stage0_PreLoop.h15c.aimodelc").path) {
        return defaultCoreAIDirV5
    }
    if FileManager.default.fileExists(atPath: defaultCoreAIDirV4.appendingPathComponent("Inkling2_Stage0_PreLoop.h15c.aimodelc").path) {
        return defaultCoreAIDirV4
    }
    return defaultCoreAIDirV3
}
private let defaultTokDir = defaultWork.appendingPathComponent("rebuilt_weights/M1-apple-mixed-q8")
private let defaultVisionStem = defaultWork.appendingPathComponent("artifacts/ane/vision_stem_fp32.safetensors")
private let defaultVisionAOT = defaultWork.appendingPathComponent("artifacts/ane/coreai_aot/Inkling2VisionANE.h15c.aimodelc")

private func parseLongContextMode(_ raw: String?) -> LongContextMode {
    guard let s = raw?.lowercased(), let m = LongContextMode(rawValue: s) else { return .auto }
    return m
}

private func parseDraftDepth(_ raw: String?) -> SpeculativeDraftDepth {
    guard let s = raw?.lowercased() else { return .auto }
    if s == "auto" { return .auto }
    if let v = Int(s), [2, 3, 4, 5, 6, 7, 15].contains(v) { return .fixed(v) }
    return .auto
}

private func captureFootprintLines() -> [String] {
    let p = Process()
    p.executableURL = URL(fileURLWithPath: "/usr/bin/footprint")
    p.arguments = ["--wired", "--swapped", "-p", "\(getpid())"]
    let pipe = Pipe()
    p.standardOutput = pipe
    p.standardError = Pipe()
    do {
        try p.run()
        p.waitUntilExit()
        let str = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
        let matched: [String] = str.split(separator: "\n")
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { ln in
                ["Footprint:", "Dirty", "IOAccelerator", "phys_footprint", "Swapped"].contains { ln.contains($0) }
            }
        return Array(matched.prefix(12))
    } catch {
        return ["footprint_error: \(error)"]
    }
}

private func argValue(_ flag: String, in args: [String]) -> String? {
    guard let idx = args.firstIndex(of: flag), idx + 1 < args.count else { return nil }
    return args[idx + 1]
}

private func writeJSON<T: Encodable>(_ obj: T, to path: String?) throws {
    let enc = JSONEncoder()
    enc.outputFormatting = [.prettyPrinted, .sortedKeys]
    let data = try enc.encode(obj)
    if let path {
        try data.write(to: URL(fileURLWithPath: path))
    } else if let s = String(data: data, encoding: .utf8) {
        print(s)
    }
}

private func runGenerate(_ args: [String]) async throws {
    let prompt = argValue("--prompt", in: args) ?? "Compute 17 * 23 and 144 / 12. Answer concisely."
    let maxTok = Int(argValue("--max-tokens", in: args) ?? "128") ?? 128
    let effort = Float(argValue("--reasoning-effort", in: args) ?? "0.0") ?? 0.0
    let useDSpark = !args.contains("--no-dspark")
    let draftDepth = parseDraftDepth(argValue("--draft-depth", in: args))
    let lcMode = parseLongContextMode(argValue("--long-context-mode", in: args))
    let useNGram = !args.contains("--no-ngram")
    let imgPath = argValue("--image", in: args)
    let savePfx = argValue("--save-prefix", in: args).map(URL.init(fileURLWithPath:))
    let loadPfx = argValue("--load-prefix", in: args).map(URL.init(fileURLWithPath:))
    let bmDir = argValue("--bookmark-cache", in: args).map(URL.init(fileURLWithPath:))
    let dumpLogits = argValue("--dump-logits", in: args)
    let jsonOut = argValue("--json-out", in: args)

    let paths = CoreAIModelPaths(
        coreAIDir: argValue("--coreai-dir", in: args).map(URL.init(fileURLWithPath:)) ?? defaultCoreAIDir,
        tokenizerDir: argValue("--tokenizer-dir", in: args).map(URL.init(fileURLWithPath:)) ?? defaultTokDir,
        visionStemURL: defaultVisionStem,
        visionAOTURL: defaultVisionAOT,
        bookmarkCacheDir: bmDir
    )
    let engine = try await Inkling2CoreAIEngine.load(
        paths: paths, enableDSpark: useDSpark, enableVision: imgPath != nil
    )

    var gridCount: Int? = nil
    var imgURL: URL? = nil
    if let p = imgPath {
        let u = URL(fileURLWithPath: p)
        let (_, r, c) = try Inkling2CoreAIVision.loadAndPreprocessImage(data: try Data(contentsOf: u))
        gridCount = r * c
        imgURL = u
    }
    let promptIds = CoreAIPromptBuilder.buildChatPrompt(
        tokenizer: engine.tokenizer, userPrompt: prompt, reasoningEffort: effort, imageGridCount: gridCount
    )
    let res = try await engine.generate(
        tokenIds: promptIds, maxTokens: maxTok, useDSpark: useDSpark,
        draftDepth: draftDepth, useHybridNGram: useNGram, longContextMode: lcMode,
        imageURL: imgURL, prefixSnapshotURL: loadPfx, savePrefixURL: savePfx
    )
    if let lp = dumpLogits {
        let raw = engine.lastLogits.withUnsafeBytes { Data($0) }
        try raw.write(to: URL(fileURLWithPath: lp))
    }
    let fp = captureFootprintLines()
    struct Out: Codable {
        let load: CoreAILoadMetrics
        let result: CoreAIGenerationMetrics
        let footprint: [String]
    }
    try writeJSON(Out(load: engine.loadMetrics, result: res, footprint: fp), to: jsonOut)
}

private func runVerifyParity(_ args: [String]) async throws {
    let maxTok = Int(argValue("--max-tokens", in: args) ?? "32") ?? 32
    let jsonOut = argValue("--json-out", in: args)
    let dumpDir = argValue("--dump-dir", in: args).map(URL.init(fileURLWithPath:))
    let bmDir = argValue("--bookmark-cache", in: args).map(URL.init(fileURLWithPath:))
    let draftDepth = parseDraftDepth(argValue("--draft-depth", in: args))
    let useNGram = !args.contains("--no-ngram")
    let coreDir = argValue("--coreai-dir", in: args).map(URL.init(fileURLWithPath:)) ?? defaultCoreAIDir

    let paths = CoreAIModelPaths(
        coreAIDir: coreDir, tokenizerDir: defaultTokDir,
        visionStemURL: defaultVisionStem, visionAOTURL: defaultVisionAOT,
        bookmarkCacheDir: bmDir
    )
    let engine = try await Inkling2CoreAIEngine.load(paths: paths, enableDSpark: true, enableVision: true)
    let tw0 = ContinuousClock.now
    try await engine.warmup(includeDSpark: true, primaryVerifyLen: 4, secondaryVerifyLen: 16)
    fputs("[verify-parity] v4=\(engine.isStatelessV4) dir=\(coreDir.lastPathComponent) warmup=\(String(format: "%.1f", (ContinuousClock.now - tw0).milliseconds)) ms\n", stderr)
    let refURL = defaultWork.appendingPathComponent("fixtures/golden_ref/text_tensors.safetensors")
    let ref = try PureSafetensors.load(from: refURL)

    struct PromptParity: Codable {
        let id: String
        let promptLen: Int
        let plainTokPerSec: Double
        let dsparkTokPerSec: Double
        let dsparkMeanAcc: Double
        let dsparkMeanDepth: Double
        let dsparkDraftMsPerRound: Double
        let dsparkVerifyMsPerRound: Double
        let dsparkCommitMsPerRound: Double
        let ngramRounds: Int
        let prefillMs: Double
        let prefillTokPerSec: Double
        let plainVsM1ExactCount: Int
        let plainVsDSparkExact: Bool
        let allDepthsExact: Bool
        let plainIds: [Int]
        let dsparkIds: [Int]
        let refIds: [Int]
        let plainText: String
    }

    var rows: [PromptParity] = []
    for pname in ["arith_en", "code_swift", "ru_tech"] {
        let ids = ref["\(pname)_input_ids"]!.asInt32Array().map(Int.init)
        let refGreedy = Array(ref["\(pname)_greedy_ids"]!.asInt32Array().map(Int.init).prefix(maxTok))

        // 1. Plain decode (`b=1`)
        let rPlain = try await engine.generate(tokenIds: ids, maxTokens: maxTok, useDSpark: false, stopOnEndSampling: false)
        if let dd = dumpDir {
            try FileManager.default.createDirectory(at: dd, withIntermediateDirectories: true)
            let raw = engine.lastLogits.withUnsafeBytes { Data($0) }
            try raw.write(to: dd.appendingPathComponent("\(pname)_coreai_swift_logits.bin"))
        }

        // 2. Speculative decode (default auto + hybrid ngram)
        let rDS = try await engine.generate(
            tokenIds: ids, maxTokens: maxTok, useDSpark: true,
            draftDepth: draftDepth, useHybridNGram: useNGram, stopOnEndSampling: false
        )

        // 3. On arith_en in V4/V5 mode, verify bit-exact equality across supported fixed draft depths!
        var allDepthsExact = (rPlain.tokenIds == rDS.tokenIds)
        if engine.isStatelessV4 && pname == "arith_en" {
            let checkDepths = engine.isPagedV5 ? [3] : [2, 3, 4, 6, 7]
            for b in checkDepths {
                let rb = try await engine.generate(
                    tokenIds: ids, maxTokens: maxTok, useDSpark: true,
                    draftDepth: .fixed(b), useHybridNGram: false, stopOnEndSampling: false
                )
                let eq = (rb.tokenIds == rPlain.tokenIds)
                allDepthsExact = allDepthsExact && eq
                fputs("[verify-parity] arith_en b=\(b) (no-ngram): \(String(format: "%.2f", rb.decodeTokPerSec)) tok/s (acc=\(String(format: "%.2f", rb.meanAcceptedDrafts)), exact==plain: \(eq))\n", stderr)
            }
        }

        let nMatchRef = zip(rPlain.tokenIds, refGreedy).prefix { $0 == $1 }.count
        let exactDS = (rPlain.tokenIds == rDS.tokenIds)
        let draftPerR = rDS.speculativeRounds > 0 ? rDS.draftMsTotal / Double(rDS.speculativeRounds) : 0
        let verPerR = rDS.speculativeRounds > 0 ? rDS.verifyMsTotal / Double(rDS.speculativeRounds) : 0
        let comPerR = rDS.speculativeRounds > 0 ? rDS.commitMsTotal / Double(rDS.speculativeRounds) : 0
        rows.append(PromptParity(
            id: pname, promptLen: ids.count,
            plainTokPerSec: (rPlain.decodeTokPerSec * 100).rounded() / 100,
            dsparkTokPerSec: (rDS.decodeTokPerSec * 100).rounded() / 100,
            dsparkMeanAcc: (rDS.meanAcceptedDrafts * 1000).rounded() / 1000,
            dsparkMeanDepth: (rDS.meanDraftDepth * 1000).rounded() / 1000,
            dsparkDraftMsPerRound: (draftPerR * 100).rounded() / 100,
            dsparkVerifyMsPerRound: (verPerR * 100).rounded() / 100,
            dsparkCommitMsPerRound: (comPerR * 1000).rounded() / 1000,
            ngramRounds: rDS.ngramRounds,
            prefillMs: (rPlain.prefillMs * 100).rounded() / 100,
            prefillTokPerSec: (rPlain.prefillTokPerSec * 100).rounded() / 100,
            plainVsM1ExactCount: nMatchRef, plainVsDSparkExact: exactDS,
            allDepthsExact: allDepthsExact,
            plainIds: rPlain.tokenIds, dsparkIds: rDS.tokenIds, refIds: refGreedy,
            plainText: rPlain.text
        ))
        fputs("[verify-parity] \(pname): plain=\(String(format: "%.2f", rPlain.decodeTokPerSec)) tok/s, spec=\(String(format: "%.2f", rDS.decodeTokPerSec)) tok/s (acc=\(String(format: "%.2f", rDS.meanAcceptedDrafts))/\(String(format: "%.2f", rDS.meanDraftDepth)), ng=\(rDS.ngramRounds), dr=\(String(format: "%.2f", draftPerR))ms, ver=\(String(format: "%.2f", verPerR))ms, com=\(String(format: "%.3f", comPerR))ms), ref=\(nMatchRef)/\(maxTok), exact: \(exactDS)\n", stderr)
    }

    // 3. Persistent Prefix Cache (#549) round-trip test on arith_en
    let arithIds = ref["arith_en_input_ids"]!.asInt32Array().map(Int.init)
    let tmpSnap = coreDir.appendingPathComponent("_test_prefix_snap.bin")
    let rSave = try await engine.generate(tokenIds: arithIds, maxTokens: 16, useDSpark: true, draftDepth: draftDepth, useHybridNGram: useNGram, savePrefixURL: tmpSnap, stopOnEndSampling: false)
    let tLoad0 = ContinuousClock.now
    let rRest = try await engine.generate(tokenIds: arithIds, maxTokens: 16, useDSpark: true, draftDepth: draftDepth, useHybridNGram: useNGram, prefixSnapshotURL: tmpSnap, stopOnEndSampling: false)
    let pfxTotalMs = (ContinuousClock.now - tLoad0).milliseconds
    let prefixExact = (rSave.tokenIds == rRest.tokenIds) && (rRest.prefixRestoredTokens == arithIds.count)
    try? FileManager.default.removeItem(at: tmpSnap)

    // 4. Multimodal VLM test (`vision_img_square.png`, 100% Pure Core AI ANE + Core AI GPU!)
    let vlmImg = defaultWork.appendingPathComponent("fixtures/golden_ref/vision_img_square.png")
    let (_, vr, vc) = try Inkling2CoreAIVision.loadAndPreprocessImage(data: try Data(contentsOf: vlmImg))
    let vlmPrompt = CoreAIPromptBuilder.buildChatPrompt(
        tokenizer: engine.tokenizer,
        userPrompt: "Describe the shapes and colors in this image concisely.",
        reasoningEffort: 0.0, imageGridCount: vr * vc
    )
    let rVlm = try await engine.generate(tokenIds: vlmPrompt, maxTokens: 64, useDSpark: true, draftDepth: draftDepth, useHybridNGram: useNGram, imageURL: vlmImg)
    fputs("[verify-parity] VLM square_320: ANE=\(String(format: "%.2f", rVlm.visionAneMs)) ms, decode=\(String(format: "%.2f", rVlm.decodeTokPerSec)) tok/s, text=\(rVlm.text.prefix(160))\n", stderr)

    let fp = captureFootprintLines()
    struct Report: Codable {
        let isStatelessV4: Bool
        let isPagedV5: Bool
        let globalKVCap: Int
        let load: CoreAILoadMetrics
        let prompts: [PromptParity]
        let prefixCacheExact: Bool
        let prefixCacheRestoredRunMs: Double
        let vlmSquare: CoreAIGenerationMetrics
        let footprint: [String]
    }
    try writeJSON(Report(
        isStatelessV4: engine.isStatelessV4, isPagedV5: engine.isPagedV5, globalKVCap: engine.globalKVCap,
        load: engine.loadMetrics, prompts: rows,
        prefixCacheExact: prefixExact, prefixCacheRestoredRunMs: (pfxTotalMs * 100).rounded() / 100,
        vlmSquare: rVlm, footprint: fp
    ), to: jsonOut)
}

private func runBench(_ args: [String]) async throws {
    let maxTok = Int(argValue("--max-tokens", in: args) ?? "128") ?? 128
    let runs = Int(argValue("--runs", in: args) ?? "3") ?? 3
    let prefillLen = Int(argValue("--prefill-len", in: args) ?? "0") ?? 0
    let mode = argValue("--mode", in: args) ?? "both"
    let draftDepth = parseDraftDepth(argValue("--draft-depth", in: args))
    let lcMode = parseLongContextMode(argValue("--long-context-mode", in: args))
    let useNGram = !args.contains("--no-ngram")
    let imgPath = argValue("--image", in: args)
    let promptFile = argValue("--prompt-file", in: args)
    let promptText: String
    if let pf = promptFile {
        promptText = try String(contentsOfFile: pf, encoding: .utf8)
    } else {
        promptText = argValue("--prompt", in: args) ?? "Write a Swift 6 function that computes RMSNorm over a [Float] array."
    }
    let effort = Float(argValue("--reasoning-effort", in: args) ?? "0.0") ?? 0.0
    let bmDir = argValue("--bookmark-cache", in: args).map(URL.init(fileURLWithPath:))
    let dumpLogits = argValue("--dump-logits", in: args)
    let jsonOut = argValue("--json-out", in: args)
    let coreDir = argValue("--coreai-dir", in: args).map(URL.init(fileURLWithPath:)) ?? defaultCoreAIDir

    let paths = CoreAIModelPaths(
        coreAIDir: coreDir, tokenizerDir: defaultTokDir,
        visionStemURL: defaultVisionStem, visionAOTURL: defaultVisionAOT,
        bookmarkCacheDir: bmDir
    )
    let engine = try await Inkling2CoreAIEngine.load(paths: paths, enableDSpark: mode != "plain", enableVision: imgPath != nil)

    var imgURL: URL? = nil
    var promptIds: [Int]
    if prefillLen > 0 {
        let baseIds = CoreAIPromptBuilder.buildChatPrompt(
            tokenizer: engine.tokenizer,
            userPrompt: "Summarize the key points concisely. " + String(repeating: "Apple Silicon unified memory enables zero-copy GPU and Neural Engine execution. ", count: max(1, prefillLen / 10)),
            reasoningEffort: 0.0
        )
        promptIds = Array(baseIds.prefix(prefillLen))
    } else if let p = imgPath {
        let u = URL(fileURLWithPath: p)
        let (_, r, c) = try Inkling2CoreAIVision.loadAndPreprocessImage(data: try Data(contentsOf: u))
        imgURL = u
        promptIds = CoreAIPromptBuilder.buildChatPrompt(
            tokenizer: engine.tokenizer, userPrompt: promptText, reasoningEffort: effort, imageGridCount: r * c
        )
    } else {
        promptIds = CoreAIPromptBuilder.buildChatPrompt(
            tokenizer: engine.tokenizer, userPrompt: promptText, reasoningEffort: effort
        )
    }

    // Warmup active entrypoints cleanly (excluded from measured runs)
    let defPrimaryL = engine.defaultPrimaryVerifyLen
    let primaryL: Int
    let secondaryL: Int?
    switch draftDepth {
    case .fixed(let b):
        primaryL = (b == 15) ? defPrimaryL : (b + 1)
        secondaryL = (b == 15) ? 16 : nil
    case .auto:
        primaryL = defPrimaryL
        secondaryL = engine.isPagedV5 ? 16 : nil
    }
    try await engine.warmup(includeDSpark: mode != "plain", primaryVerifyLen: primaryL, secondaryVerifyLen: secondaryL, warmL1: mode != "dspark")

    var plainRuns: [CoreAIGenerationMetrics] = []
    var dsparkRuns: [CoreAIGenerationMetrics] = []

    if mode == "plain" || mode == "both" {
        for _ in 0 ..< runs {
            let r = try await engine.generate(tokenIds: promptIds, maxTokens: maxTok, useDSpark: false, longContextMode: lcMode, imageURL: imgURL, stopOnEndSampling: false)
            plainRuns.append(r)
        }
        if let lp = dumpLogits {
            try engine.lastLogits.withUnsafeBytes { Data($0) }.write(to: URL(fileURLWithPath: lp))
        }
    }
    if mode == "dspark" || mode == "both" {
        for _ in 0 ..< runs {
            let r = try await engine.generate(
                tokenIds: promptIds, maxTokens: maxTok, useDSpark: true,
                draftDepth: draftDepth, useHybridNGram: useNGram, longContextMode: lcMode, imageURL: imgURL, stopOnEndSampling: false
            )
            dsparkRuns.append(r)
        }
    }
    let fp = captureFootprintLines()
    struct BenchOut: Codable {
        let isStatelessV4: Bool
        let isPagedV5: Bool
        let globalKVCap: Int
        let longContextMode: String
        let load: CoreAILoadMetrics
        let promptTokens: Int
        let plainRuns: [CoreAIGenerationMetrics]
        let dsparkRuns: [CoreAIGenerationMetrics]
        let footprint: [String]
    }
    try writeJSON(BenchOut(
        isStatelessV4: engine.isStatelessV4, isPagedV5: engine.isPagedV5, globalKVCap: engine.globalKVCap,
        longContextMode: lcMode.rawValue,
        load: engine.loadMetrics, promptTokens: promptIds.count,
        plainRuns: plainRuns, dsparkRuns: dsparkRuns, footprint: fp
    ), to: jsonOut)
}

private func runServe(_ args: [String]) async throws {
    let host = argValue("--host", in: args) ?? "127.0.0.1"
    let port = UInt16(argValue("--port", in: args) ?? "8070") ?? 8070
    let modelId = argValue("--model-id", in: args) ?? "inkling-2-mini"
    let effort = Float(argValue("--reasoning-effort", in: args) ?? "0.5") ?? 0.5
    let rawDepth = argValue("--draft-depth", in: args) ?? "auto"
    let draftDepth = parseDraftDepth(rawDepth)
    let lcMode = parseLongContextMode(argValue("--long-context-mode", in: args))
    let useDSpark = !args.contains("--no-dspark")
    let useNGram = !args.contains("--no-ngram")
    let useVision = !args.contains("--no-vision")
    let bmDir = argValue("--bookmark-cache", in: args).map(URL.init(fileURLWithPath:))
    let coreDir = argValue("--coreai-dir", in: args).map(URL.init(fileURLWithPath:)) ?? defaultCoreAIDir

    let paths = CoreAIModelPaths(
        coreAIDir: coreDir,
        tokenizerDir: argValue("--tokenizer-dir", in: args).map(URL.init(fileURLWithPath:)) ?? defaultTokDir,
        visionStemURL: argValue("--vision-stem", in: args).map(URL.init(fileURLWithPath:)) ?? defaultVisionStem,
        visionAOTURL: argValue("--vision-ane", in: args).map(URL.init(fileURLWithPath:)) ?? defaultVisionAOT,
        bookmarkCacheDir: bmDir
    )
    let cfg = CoreAIServerConfig(
        host: host, port: port, modelId: modelId, paths: paths,
        defaultDraftDepth: draftDepth, defaultReasoningEffort: effort,
        enableDSpark: useDSpark, enableHybridNGram: useNGram, enableVision: useVision,
        defaultLongContextMode: lcMode
    )
    let server = try await Inkling2CoreAIServer(config: cfg)
    try await server.startAndRunForever()
}

@main
struct Inkling2CoreAICLI {
    static func main() async {
        let args = Array(CommandLine.arguments.dropFirst())
        let cmd = args.first ?? "verify-parity"
        do {
            switch cmd {
            case "generate": try await runGenerate(Array(args.dropFirst()))
            case "bench": try await runBench(Array(args.dropFirst()))
            case "verify-parity": try await runVerifyParity(Array(args.dropFirst()))
            case "verify-tree":
                let sub = Array(args.dropFirst())
                let coreDir = argValue("--coreai-dir", in: sub).map(URL.init(fileURLWithPath:)) ?? defaultCoreAIDir
                let paths = CoreAIModelPaths(coreAIDir: coreDir, tokenizerDir: defaultTokDir, visionStemURL: defaultVisionStem, visionAOTURL: defaultVisionAOT)
                let engine = try await Inkling2CoreAIEngine.load(paths: paths, enableDSpark: true, enableVision: false)
                let prefix = engine.tokenizer.encode(text: "Compute 17 * 23 and explain step by step:", addSpecialTokens: false)
                let treeToks = Array(engine.tokenizer.encode(text: " To compute 17 times 23 we multiply", addSpecialTokens: false).prefix(6))
                let res = try await engine.verifyTreeParityProbe(prefix: prefix, treeTokens: treeToks)
                try writeJSON(res, to: argValue("--json-out", in: sub))
            case "serve": try await runServe(Array(args.dropFirst()))
            default:
                fputs("Usage: inkling2-coreai <generate|bench|verify-parity|serve> [options]\n", stderr)
                exit(2)
            }
        } catch {
            fputs("ERROR: \(error)\n", stderr)
            exit(1)
        }
    }
}
