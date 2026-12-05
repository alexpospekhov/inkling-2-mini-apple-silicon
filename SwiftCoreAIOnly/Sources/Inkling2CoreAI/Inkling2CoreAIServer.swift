import CoreAI
import Darwin
import Foundation
import Network

public struct CoreAIServerConfig: Sendable {
    public let host: String
    public let port: UInt16
    public let modelId: String
    public let paths: CoreAIModelPaths
    public let defaultDraftDepth: SpeculativeDraftDepth
    public let defaultReasoningEffort: Float
    public let enableDSpark: Bool
    public let enableHybridNGram: Bool
    public let enableVision: Bool
    public let defaultLongContextMode: LongContextMode

    public init(
        host: String = "127.0.0.1",
        port: UInt16 = 8070,
        modelId: String = "inkling-2-mini",
        paths: CoreAIModelPaths,
        defaultDraftDepth: SpeculativeDraftDepth = .auto,
        defaultReasoningEffort: Float = 0.5,
        enableDSpark: Bool = true,
        enableHybridNGram: Bool = true,
        enableVision: Bool = true,
        defaultLongContextMode: LongContextMode = .auto
    ) {
        self.host = host
        self.port = port
        self.modelId = modelId
        self.paths = paths
        self.defaultDraftDepth = defaultDraftDepth
        self.defaultReasoningEffort = defaultReasoningEffort
        self.enableDSpark = enableDSpark
        self.enableHybridNGram = enableHybridNGram
        self.enableVision = enableVision
        self.defaultLongContextMode = defaultLongContextMode
    }
}

private func currentPhysFootprintMB() -> Double {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.stride / MemoryLayout<natural_t>.stride)
    let kr = withUnsafeMutablePointer(to: &info) { ptr in
        ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { iptr in
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), iptr, &count)
        }
    }
    guard kr == KERN_SUCCESS else { return 0 }
    return (Double(info.phys_footprint) / 1_048_576.0 * 10.0).rounded() / 10.0
}

private func currentHostSwapUsedMB() -> Double {
    var xsw = xsw_usage()
    var size = MemoryLayout<xsw_usage>.stride
    let rc = sysctlbyname("vm.swapusage", &xsw, &size, nil, 0)
    guard rc == 0 else { return 0 }
    return (Double(xsw.xsu_used) / 1_048_576.0 * 10.0).rounded() / 10.0
}

private final class NWConnBox: @unchecked Sendable {
    let conn: NWConnection
    init(_ conn: NWConnection) { self.conn = conn }
    func send(_ data: Data, closeAfter: Bool = false) {
        conn.send(content: data, completion: .contentProcessed { [conn] _ in
            if closeAfter { conn.cancel() }
        })
    }
}

private struct SendableChatRequest: @unchecked Sendable {
    let model: String
    let messages: [[String: String]]
    let tools: [[String: Any]]?
    let stream: Bool
    let maxTokens: Int
    let reasoningEffort: Float
    let draftDepth: SpeculativeDraftDepth
    let useHybridNGram: Bool
    let useAPC: Bool
    let longContextMode: LongContextMode
    let images: [Data]
}

/// Lock-protected lock-free-to-GPU real-time telemetry store so `GET /live` & `GET /health`
/// respond in <0.3 ms even mid-generation at 150+ tok/s (never blocked behind the GPU actor!).
private final class LiveTelemetryBox: @unchecked Sendable {
    private let lock = NSLock()
    private var staticMeta: [String: Any] = [:]
    private var state: String = "idle"
    private var requestsServed: Int = 0
    private var promptTokens: Int = 0
    private var generatedTokens: Int = 0
    private var ttftMs: Double = 0
    private var decodeMs: Double = 0
    private var liveTokS: Double = 0
    private var peakTokS: Double = 0
    private var apcCachedTokens: Int = 0
    private var lastTimings: [String: Any] = [:]
    private var reqStart: ContinuousClock.Instant = .now

    func configureStatic(_ meta: [String: Any]) {
        lock.lock(); defer { lock.unlock() }
        staticMeta = meta
    }

    func beginPrefill(requestId: Int, promptTokens: Int) {
        lock.lock(); defer { lock.unlock() }
        self.state = "prefill"
        self.requestsServed = requestId
        self.promptTokens = promptTokens
        self.generatedTokens = 0
        self.ttftMs = 0
        self.decodeMs = 0
        self.liveTokS = 0
        self.peakTokS = 0
        self.reqStart = .now
    }

    func recordToken(generatedTokens: Int, ttftMs: Double, decodeMs: Double, liveTokS: Double) {
        lock.lock(); defer { lock.unlock() }
        self.state = "decoding"
        self.generatedTokens = generatedTokens
        self.ttftMs = ttftMs
        self.decodeMs = decodeMs
        self.liveTokS = liveTokS
        if generatedTokens >= 8 && liveTokS > self.peakTokS {
            self.peakTokS = liveTokS
        }
    }

    func finish(apcCachedTokens: Int, timings: [String: Any]) {
        lock.lock(); defer { lock.unlock() }
        self.state = "idle"
        self.apcCachedTokens = apcCachedTokens
        self.lastTimings = timings
        if let tps = timings["decode_tok_s"] as? Double {
            self.liveTokS = tps
            if tps > self.peakTokS { self.peakTokS = tps }
        }
        if let g = timings["completion_tokens"] as? Int { self.generatedTokens = g }
        if let tt = timings["ttft_ms"] as? Double { self.ttftMs = tt }
    }

    func abortToIdle() {
        lock.lock(); defer { lock.unlock() }
        self.state = "idle"
    }

    func healthJSON() -> Data {
        lock.lock()
        var obj = staticMeta
        let elapsedMs = (state == "idle") ? decodeMs : (ContinuousClock.now - reqStart).milliseconds
        obj["apc_cached_tokens"] = apcCachedTokens
        obj["requests_served"] = requestsServed
        obj["phys_footprint_mb"] = currentPhysFootprintMB()
        obj["last_timings"] = lastTimings
        obj["live"] = [
            "state": state,
            "request_id": requestsServed,
            "prompt_tokens": promptTokens,
            "generated_tokens": generatedTokens,
            "ttft_ms": (ttftMs * 10).rounded() / 10,
            "elapsed_ms": (elapsedMs * 10).rounded() / 10,
            "live_tok_s": (liveTokS * 10).rounded() / 10,
            "peak_tok_s": (peakTokS * 10).rounded() / 10,
            "phys_footprint_mb": currentPhysFootprintMB(),
        ] as [String: Any]
        lock.unlock()
        return (try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])) ?? Data("{}".utf8)
    }

    func liveJSON() -> Data {
        lock.lock()
        let elapsedMs = (state == "idle") ? decodeMs : (ContinuousClock.now - reqStart).milliseconds
        let ramMB = currentPhysFootprintMB()
        let swapMB = currentHostSwapUsedMB()
        let rtName = (staticMeta["runtime"] as? String) ?? "Pure-Swift-6.4-CoreAI-Turbo-V5-256K"
        let drafterName = (staticMeta["drafter"] as? String) ?? "DFlash2-Q4-HMMA-SWA2048"
        let maxCtx = (staticMeta["max_context_tokens"] as? Int) ?? 262_144
        let obj: [String: Any] = [
            "state": state,
            "request_id": requestsServed,
            "prompt_tokens": promptTokens,
            "generated_tokens": generatedTokens,
            "ttft_ms": (ttftMs * 10).rounded() / 10,
            "elapsed_ms": (elapsedMs * 10).rounded() / 10,
            "live_tok_s": (liveTokS * 10).rounded() / 10,
            "peak_tok_s": (peakTokS * 10).rounded() / 10,
            "phys_footprint_mb": ramMB,
            "host_swap_used_mb": swapMB,
            "apc_cached_tokens": apcCachedTokens,
            "max_context_tokens": maxCtx,
            "last_timings": lastTimings,
            "runtime": rtName,
            "drafter": drafterName,
        ]
        lock.unlock()
        return (try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])) ?? Data("{}".utf8)
    }
}

private actor CoreAIInferenceGate {
    private let engine: Inkling2CoreAIEngine
    private let config: CoreAIServerConfig
    private let live: LiveTelemetryBox
    private var requestsServed: Int = 0
    private var lastTimings: [String: Any] = [:]

    init(config: CoreAIServerConfig, live: LiveTelemetryBox) async throws {
        self.config = config
        self.live = live
        let eng = try await Inkling2CoreAIEngine.load(
            paths: config.paths,
            enableDSpark: config.enableDSpark,
            enableVision: config.enableVision
        )
        eng.defaultLongContextMode = config.defaultLongContextMode
        let defaultPrimaryL = eng.defaultPrimaryVerifyLen
        let primaryL: Int
        switch config.defaultDraftDepth {
        case .fixed(let b):
            primaryL = (b == 15) ? defaultPrimaryL : (b + 1)
        case .auto:
            primaryL = defaultPrimaryL
        }
        // Turbo V5.3/V5.5 fast startup: warm primary decode slot (L=8 DFlash2 or L=4 DSpark) + drafter at boot (~2s ready!);
        // secondary copy-lane slot (L=16) lazy-loads in ~0.3s parallel on first code-edit burst.
        // Law #22 (E-047g2): Warm ONLY the single primary slot at boot (`17 GB < 20 GB dynamic_lwm` -> +16..31% tok/s!);
        // secondary slot lazy-loads only if explicitly needed. Never warm L=1 when speculative decoding is active.
        let warmSecondary: Int? = nil
        let warmL1 = !config.enableDSpark
        try await eng.warmup(includeDSpark: config.enableDSpark, primaryVerifyLen: primaryL, secondaryVerifyLen: warmSecondary, warmL1: warmL1)
        self.engine = eng
        let rtName = Self.runtimeName(for: eng)
        live.configureStatic([
            "status": "ok",
            "model": config.modelId,
            "runtime": rtName,
            "zero_mlx": true,
            "zero_python": true,
            "stateless_external_kv": eng.isStatelessV4,
            "paged_kv_q8": eng.isPagedV5,
            "max_context_tokens": eng.globalKVCap,
            "prefill_chunk_len": eng.prefillChunkLen,
            "xattn_cap_mid": eng.xattnCapMid,
            "zero_drain_prefill": eng.zeroDrainPrefill,
            "gpu_kv_commit": eng.useGPUKVCommit,
            "mtlio_snapshots": eng.useMTLIOSnapshots,
            "fast_tail_16": eng.useFastTail16,
            "mid_chunk_drain": eng.useMidChunkDrain,
            "long_context_mode": config.defaultLongContextMode.rawValue,
            "device_arch": eng.loadMetrics.deviceArchitecture,
            "load_ms": (eng.loadMetrics.totalLoadMs * 10).rounded() / 10,
            "dspark": eng.hasDSpark,
            "drafter": eng.drafterKind,
            "primary_verify_len": eng.defaultPrimaryVerifyLen,
            "hybrid_ngram": config.enableHybridNGram,
            "vision_ane": eng.hasVision,
            "vision_backend": eng.visionBackendName,
            "apc": true,
            "multimodal_apc": eng.isPagedV5 || eng.isStatelessV4,
            "kv_snapshots": true,
        ])
    }

    private static func runtimeName(for eng: Inkling2CoreAIEngine) -> String {
        if eng.isPagedV5 {
            if eng.isDFlash2 && eng.prefillChunkLen >= 512 { return "Pure-Swift-6.4-CoreAI-Turbo-V5.5-512K-DFlash2" }
            if eng.prefillChunkLen >= 512 { return "Pure-Swift-6.4-CoreAI-Turbo-V5.4-512K" }
            if eng.globalKVCap >= 524_288 { return "Pure-Swift-6.4-CoreAI-Turbo-V5.2-512K" }
            return "Pure-Swift-6.4-CoreAI-Turbo-V5-256K"
        }
        if eng.isStatelessV4 && eng.isDFlash2 {
            if eng.hasDFlash2Tree {
                return "Pure-Swift-6.4-CoreAI-Turbo-V4.9-TreeW6-\(eng.globalKVCap / 1024)K-DFlash2"
            }
            if eng.prefillChunkLen >= 256 {
                return "Pure-Swift-6.4-CoreAI-Turbo-V4.8-\(eng.globalKVCap / 1024)K-DFlash2"
            }
            return eng.hasDf2Conf ? "Pure-Swift-6.4-CoreAI-Turbo-V4.6-DFlash2" : "Pure-Swift-6.4-CoreAI-Turbo-V4.5-DFlash2"
        }
        return eng.isStatelessV4 ? "Pure-Swift-6.4-CoreAI-Turbo-V4.4" : "Pure-Swift-6.4-CoreAI-V3"
    }

    static func snapshotDirectory() -> URL {
        if let env = ProcessInfo.processInfo.environment["INKLING2_KV_SNAPSHOT_DIR"], !env.isEmpty {
            return URL(fileURLWithPath: env, isDirectory: true)
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Caches/inkling2-coreai/kv_snapshots", isDirectory: true)
    }

    static func sanitizeSnapshotName(_ raw: String) -> String? {
        Inkling2CoreAIServer.sanitizeSnapshotName(raw)
    }

    func saveNamedSnapshot(name: String, connBox: NWConnBox) {
        guard let safe = Self.sanitizeSnapshotName(name) else {
            Self.sendJSON(connBox: connBox, status: "400 Bad Request", object: ["error": ["message": "Invalid snapshot name"]])
            return
        }
        guard engine.position > 0 else {
            Self.sendJSON(connBox: connBox, status: "400 Bad Request", object: ["error": ["message": "No active KV context to save (position == 0)"]])
            return
        }
        do {
            let dir = Self.snapshotDirectory()
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            let url = dir.appendingPathComponent("\(safe).kvcache")
            let (bytes, ms) = try engine.savePrefixSnapshot(to: url)
            Self.sendJSON(connBox: connBox, status: "200 OK", object: [
                "ok": true, "name": safe, "tokens": engine.historyTokens.count,
                "position": engine.position, "bytes": bytes,
                "size_mb": (Double(bytes) / 1_048_576.0 * 100).rounded() / 100,
                "save_ms": (ms * 10).rounded() / 10, "path": url.path,
            ])
        } catch {
            Self.sendJSON(connBox: connBox, status: "500 Internal Server Error", object: ["error": ["message": "\(error)"]])
        }
    }

    func loadNamedSnapshot(name: String, connBox: NWConnBox) {
        guard let safe = Self.sanitizeSnapshotName(name) else {
            Self.sendJSON(connBox: connBox, status: "400 Bad Request", object: ["error": ["message": "Invalid snapshot name"]])
            return
        }
        let url = Self.snapshotDirectory().appendingPathComponent("\(safe).kvcache")
        guard FileManager.default.fileExists(atPath: url.path) else {
            Self.sendJSON(connBox: connBox, status: "404 Not Found", object: ["error": ["message": "Snapshot not found: \(safe)"]])
            return
        }
        do {
            let (toks, pos, ms) = try engine.restorePrefixSnapshot(from: url)
            engine.registerCurrentStateInAPC()
            Self.sendJSON(connBox: connBox, status: "200 OK", object: [
                "ok": true, "name": safe, "tokens": toks.count, "position": pos,
                "load_ms": (ms * 10).rounded() / 10, "apc_registered": true,
                "io_mode": engine.useMTLIOSnapshots ? "mtlio_dma" : "posix_fnocache",
            ])
        } catch {
            Self.sendJSON(connBox: connBox, status: "500 Internal Server Error", object: ["error": ["message": "\(error)"]])
        }
    }

    func listNamedSnapshots(connBox: NWConnBox) {
        let dir = Self.snapshotDirectory()
        var items: [[String: Any]] = []
        if let files = try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.fileSizeKey, .contentModificationDateKey]) {
            for f in files where f.pathExtension == "kvcache" {
                let rv = try? f.resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey])
                let sz = rv?.fileSize ?? 0
                let mt = Int(rv?.contentModificationDate?.timeIntervalSince1970 ?? 0)
                items.append([
                    "name": f.deletingPathExtension().lastPathComponent,
                    "bytes": sz,
                    "size_mb": (Double(sz) / 1_048_576.0 * 100).rounded() / 100,
                    "modified": mt,
                ])
            }
        }
        items.sort { ($0["name"] as? String ?? "") < ($1["name"] as? String ?? "") }
        Self.sendJSON(connBox: connBox, status: "200 OK", object: ["object": "list", "dir": dir.path, "data": items])
    }

    func healthSnapshotJSON() -> Data {
        let rtName = Self.runtimeName(for: engine)
        let obj: [String: Any] = [
            "status": "ok",
            "model": config.modelId,
            "runtime": rtName,
            "zero_mlx": true,
            "zero_python": true,
            "stateless_external_kv": engine.isStatelessV4,
            "paged_kv_q8": engine.isPagedV5,
            "max_context_tokens": engine.globalKVCap,
            "long_context_mode": config.defaultLongContextMode.rawValue,
            "device_arch": engine.loadMetrics.deviceArchitecture,
            "load_ms": (engine.loadMetrics.totalLoadMs * 10).rounded() / 10,
            "dspark": engine.hasDSpark,
            "hybrid_ngram": config.enableHybridNGram,
            "vision_ane": engine.hasVision,
            "vision_backend": engine.visionBackendName,
            "apc": true,
            "multimodal_apc": engine.isPagedV5 || engine.isStatelessV4,
            "apc_cached_tokens": engine.cachedAPCTokenCount,
            "active_kv_pages": engine.activePhysicalKVPages,
            "requests_served": requestsServed,
            "phys_footprint_mb": currentPhysFootprintMB(),
            "last_timings": lastTimings,
        ]
        return (try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])) ?? Data("{}".utf8)
    }

    func runChat(_ req: SendableChatRequest, connBox: NWConnBox) async {
        requestsServed += 1
        let completionId = "chatcmpl-\(UUID().uuidString.prefix(12))"
        let created = Int(Date().timeIntervalSince1970)
        do {
            var imgGridCounts: [Int] = []
            imgGridCounts.reserveCapacity(req.images.count)
            for imgData in req.images {
                if let fastGrid = Inkling2CoreAIVision.fastImageGridCount(data: imgData) {
                    imgGridCounts.append(fastGrid)
                } else {
                    let (_, r, c) = try Inkling2CoreAIVision.loadAndPreprocessImage(data: imgData)
                    imgGridCounts.append(r * c)
                }
            }
            let hasTools = !(req.tools?.isEmpty ?? true)
            // Safe Inkling-2 rule (verified across 6+ runtimes): with tools active, reasoning_effort="none"/<0.25
            // triggers runaway hidden thinking or empty content; clamp cleanly to "low" (0.25)!
            let effectiveEffort: Float = (hasTools && req.reasoningEffort < 0.25) ? 0.25 : req.reasoningEffort
            let directContent = (effectiveEffort <= 0.01) && !hasTools
            let softCloseReserve = (!directContent && req.maxTokens >= 384) ? min(256, req.maxTokens / 4) : 0
            let promptIds = CoreAIPromptBuilder.buildChatPrompt(
                tokenizer: engine.tokenizer,
                messages: req.messages,
                tools: req.tools,
                reasoningEffort: effectiveEffort,
                imageGridCounts: imgGridCounts,
                prefillDirectContent: directContent
            )
            let parser = CoreAIFrameStreamParser(tokenizer: engine.tokenizer, startInTextContent: directContent)
            if req.stream {
                let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
                connBox.send(Data(hdr.utf8), closeAfter: false)
            }
            let tReq0 = ContinuousClock.now
            var tFirstTok: ContinuousClock.Instant? = nil
            var ttftMs: Double? = nil
            var liveGenCount = 0
            var sentFirstDelta = false
            var toolCallIdx = 0
            let reqNum = requestsServed
            let liveBox = self.live
            liveBox.beginPrefill(requestId: reqNum, promptTokens: promptIds.count)
            let stats = try await engine.generate(
                tokenIds: promptIds,
                maxTokens: req.maxTokens,
                useDSpark: config.enableDSpark,
                draftDepth: req.draftDepth,
                useHybridNGram: req.useHybridNGram,
                longContextMode: req.longContextMode,
                softCloseThinkingReserve: softCloseReserve,
                softCloseForTools: hasTools,
                imagesData: req.images,
                useInMemoryAPC: req.useAPC && (engine.isPagedV5 || engine.isStatelessV4 || req.images.isEmpty),
                stopOnEndSampling: true,
                onToken: { tok in
                    let now = ContinuousClock.now
                    liveGenCount += 1
                    if ttftMs == nil {
                        ttftMs = (now - tReq0).milliseconds
                        tFirstTok = now
                    }
                    let decMs = tFirstTok.map { (now - $0).milliseconds } ?? 0.0
                    let liveTps = (liveGenCount > 1 && decMs > 1.0) ? Double(liveGenCount - 1) * 1000.0 / decMs : 0.0
                    liveBox.recordToken(
                        generatedTokens: liveGenCount,
                        ttftMs: ttftMs ?? 0.0,
                        decodeMs: decMs,
                        liveTokS: liveTps
                    )
                    if let delta = parser.push(token: tok), req.stream {
                        let tcIdx = toolCallIdx
                        if case .toolCall = delta { toolCallIdx += 1 }
                        Self.emitSSEDelta(
                            connBox: connBox, id: completionId, created: created, model: req.model,
                            delta: delta, isFirst: !sentFirstDelta, toolCallIndex: tcIdx
                        )
                        sentFirstDelta = true
                    }
                }
            )
            let finalTTFT = ttftMs ?? stats.prefillMs
            let parsed = parser.parsedMessage()
            let ramMB = currentPhysFootprintMB()
            let timingsObj: [String: Any] = [
                "request_id": requestsServed,
                "prompt_tokens": stats.promptTokens,
                "completion_tokens": stats.generatedTokens,
                "ttft_ms": (finalTTFT * 100).rounded() / 100,
                "prefill_ms": (stats.prefillMs * 100).rounded() / 100,
                "prefill_tok_s": (stats.prefillTokPerSec * 100).rounded() / 100,
                "apc_cached_tokens": stats.prefixRestoredTokens,
                "decode_ms": (stats.decodeMs * 100).rounded() / 100,
                "decode_tok_s": (stats.decodeTokPerSec * 100).rounded() / 100,
                "draft_ms": (stats.draftMsTotal * 100).rounded() / 100,
                "verify_ms": (stats.verifyMsTotal * 100).rounded() / 100,
                "commit_ms": (stats.commitMsTotal * 100).rounded() / 100,
                "vision_ane_ms": (stats.visionAneMs * 100).rounded() / 100,
                "mean_accepted_drafts": (stats.meanAcceptedDrafts * 1000).rounded() / 1000,
                "mean_draft_depth": (stats.meanDraftDepth * 1000).rounded() / 1000,
                "ngram_rounds": stats.ngramRounds,
                "spec_rounds": stats.speculativeRounds,
                "long_context_mode": req.longContextMode.rawValue,
                "effective_reasoning_effort": Double((effectiveEffort * 100).rounded() / 100),
                "phys_footprint_mb": ramMB,
            ]
            self.lastTimings = timingsObj
            liveBox.finish(apcCachedTokens: engine.cachedAPCTokenCount, timings: timingsObj)
            print(String(
                format: "[inkling2-coreai] req=#%d prompt=%d gen=%d ttft=%.1fms decode=%.2f tok/s apc=%d acc=%.2f ng=%d/%d ram=%.2fGB",
                requestsServed, stats.promptTokens, stats.generatedTokens, finalTTFT,
                stats.decodeTokPerSec, stats.prefixRestoredTokens, stats.meanAcceptedDrafts,
                stats.ngramRounds, stats.speculativeRounds, ramMB / 1024.0
            ))
            fflush(stdout)
            let usageObj: [String: Any] = [
                "prompt_tokens": stats.promptTokens,
                "completion_tokens": stats.generatedTokens,
                "total_tokens": stats.promptTokens + stats.generatedTokens,
            ]
            if req.stream {
                let doneChunk: [String: Any] = [
                    "id": completionId, "object": "chat.completion.chunk", "created": created, "model": req.model,
                    "choices": [["index": 0, "delta": [:] as [String: Any], "finish_reason": parsed.toolCalls.isEmpty ? "stop" : "tool_calls"]],
                    "usage": usageObj,
                    "timings": timingsObj,
                ]
                if let d = try? JSONSerialization.data(withJSONObject: doneChunk), let s = String(data: d, encoding: .utf8) {
                    connBox.send(Data("data: \(s)\n\ndata: [DONE]\n\n".utf8), closeAfter: true)
                } else {
                    connBox.send(Data("data: [DONE]\n\n".utf8), closeAfter: true)
                }
            } else {
                var msgObj: [String: Any] = ["role": "assistant", "content": parsed.content]
                if !parsed.reasoningContent.isEmpty { msgObj["reasoning_content"] = parsed.reasoningContent }
                if !parsed.toolCalls.isEmpty {
                    msgObj["tool_calls"] = parsed.toolCalls.map { tc in
                        ["id": tc.id, "type": "function", "function": ["name": tc.name, "arguments": tc.arguments]] as [String: Any]
                    }
                }
                let resp: [String: Any] = [
                    "id": completionId, "object": "chat.completion", "created": created, "model": req.model,
                    "choices": [["index": 0, "message": msgObj, "finish_reason": parsed.toolCalls.isEmpty ? "stop" : "tool_calls"]],
                    "usage": usageObj,
                    "timings": timingsObj,
                ]
                Self.sendJSON(connBox: connBox, status: "200 OK", object: resp)
            }
        } catch {
            self.live.abortToIdle()
            Self.sendJSON(connBox: connBox, status: "500 Internal Server Error", object: ["error": ["message": "\(error)"]])
        }
    }

    private static func emitSSEDelta(
        connBox: NWConnBox,
        id: String,
        created: Int,
        model: String,
        delta: CoreAIStreamDelta,
        isFirst: Bool = false,
        toolCallIndex: Int = 0
    ) {
        var deltaObj: [String: Any] = [:]
        if isFirst { deltaObj["role"] = "assistant" }
        switch delta {
        case .reasoning(let s): deltaObj["reasoning_content"] = s
        case .content(let s): deltaObj["content"] = s
        case .toolCall(let tc):
            deltaObj["tool_calls"] = [[
                "index": toolCallIndex, "id": tc.id, "type": "function",
                "function": ["name": tc.name, "arguments": tc.arguments],
            ]]
        }
        let chunk: [String: Any] = [
            "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [["index": 0, "delta": deltaObj, "finish_reason": NSNull()]],
        ]
        if let d = try? JSONSerialization.data(withJSONObject: chunk), let s = String(data: d, encoding: .utf8) {
            connBox.send(Data("data: \(s)\n\n".utf8), closeAfter: false)
        }
    }

    static func sendJSON(connBox: NWConnBox, status: String, object: [String: Any]) {
        let body = (try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])) ?? Data("{}".utf8)
        let hdr = "HTTP/1.1 \(status)\r\nContent-Type: application/json\r\nContent-Length: \(body.count)\r\nConnection: close\r\n\r\n"
        var full = Data(hdr.utf8)
        full.append(body)
        connBox.send(full, closeAfter: true)
    }
}

/// Pure Swift 6.4 OpenAI-compatible HTTP/SSE server for 100% Native Apple Core AI Turbo V4.3
/// (`0` MLX, `0` Python, `Network.framework` + actor-serialized GPU execution).
public final class Inkling2CoreAIServer: @unchecked Sendable {
    private let config: CoreAIServerConfig
    private let live = LiveTelemetryBox()
    private let gate: CoreAIInferenceGate
    private let netQueue = DispatchQueue(label: "inkling2.coreai.net", qos: .userInitiated)
    private var listener: NWListener?

    public init(config: CoreAIServerConfig) async throws {
        self.config = config
        let t0 = ContinuousClock.now
        self.gate = try await CoreAIInferenceGate(config: config, live: live)
        let loadSec = (ContinuousClock.now - t0).milliseconds / 1000.0
        print(String(format: "[inkling2-coreai] Turbo V5/V4.4 loaded & warmed in %.2fs (phys=%.1f MB)", loadSec, currentPhysFootprintMB()))
        fflush(stdout)
    }

    public func startAndRunForever() async throws {
        let params = NWParameters.tcp
        params.allowLocalEndpointReuse = true
        guard let nwPort = NWEndpoint.Port(rawValue: config.port) else {
            throw CoreAIInkling2Error.invalidState("Invalid port \(config.port)")
        }
        let listener = try NWListener(using: params, on: nwPort)
        self.listener = listener
        listener.stateUpdateHandler = { [config] state in
            switch state {
            case .ready:
                print("[inkling2-coreai] OpenAI SSE server listening on http://\(config.host):\(config.port)/v1 (100% Pure Apple Core AI)")
                fflush(stdout)
            case .failed(let err):
                fputs("[inkling2-coreai] Listener failed: \(err)\n", stderr)
                exit(1)
            default: break
            }
        }
        listener.newConnectionHandler = { [weak self] conn in
            self?.handleConnection(conn)
        }
        listener.start(queue: netQueue)
        while !Task.isCancelled {
            try? await Task.sleep(for: .seconds(3600))
        }
    }

    private func handleConnection(_ conn: NWConnection) {
        conn.start(queue: netQueue)
        readHTTPRequest(conn, accumulated: Data())
    }

    private func readHTTPRequest(_ conn: NWConnection, accumulated: Data) {
        conn.receive(minimumIncompleteLength: 1, maximumLength: 1_048_576) { [weak self] chunk, _, isComplete, error in
            guard let self else { conn.cancel(); return }
            var buf = accumulated
            if let chunk { buf.append(chunk) }
            if let headerEnd = buf.range(of: Data("\r\n\r\n".utf8)) {
                let headerStr = String(data: buf[..<headerEnd.lowerBound], encoding: .utf8) ?? ""
                let contentLength = Self.parseContentLength(headerStr)
                let bodyStart = headerEnd.upperBound
                if (buf.count - bodyStart) >= contentLength {
                    let bodyData = Data(buf[bodyStart ..< (bodyStart + contentLength)])
                    self.dispatchHTTP(connBox: NWConnBox(conn), header: headerStr, body: bodyData)
                    return
                }
            }
            if isComplete || error != nil { conn.cancel(); return }
            self.readHTTPRequest(conn, accumulated: buf)
        }
    }

    private static func parseContentLength(_ header: String) -> Int {
        for line in header.split(separator: "\r\n") {
            if line.lowercased().hasPrefix("content-length:") {
                return Int(line.split(separator: ":", maxSplits: 1).last?.trimmingCharacters(in: .whitespaces) ?? "0") ?? 0
            }
        }
        return 0
    }

    public static func sanitizeSnapshotName(_ raw: String) -> String? {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed.count <= 96, !trimmed.contains(".."), !trimmed.contains("/") else { return nil }
        let allowed = CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
        guard trimmed.unicodeScalars.allSatisfy({ allowed.contains($0) }) else { return nil }
        return trimmed
    }

    private func dispatchHTTP(connBox: NWConnBox, header: String, body: Data) {
        let firstLine = header.split(separator: "\r\n").first.map(String.init) ?? ""
        let parts = firstLine.split(separator: " ")
        let method = parts.count > 0 ? String(parts[0]) : "GET"
        let path = parts.count > 1 ? String(parts[1]) : "/"

        if method == "GET" && (path == "/health" || path == "/") {
            let bodyData = live.healthJSON()
            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: \(bodyData.count)\r\nConnection: close\r\n\r\n"
            var full = Data(hdr.utf8)
            full.append(bodyData)
            connBox.send(full, closeAfter: true)
            return
        }
        if method == "GET" && path == "/live" {
            let bodyData = live.liveJSON()
            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: \(bodyData.count)\r\nConnection: close\r\n\r\n"
            var full = Data(hdr.utf8)
            full.append(bodyData)
            connBox.send(full, closeAfter: true)
            return
        }
        if method == "GET" && path == "/v1/models" {
            let payload: [String: Any] = [
                "object": "list",
                "data": [[
                    "id": config.modelId, "object": "model",
                    "created": Int(Date().timeIntervalSince1970),
                    "owned_by": "thinkingmachines-apple-coreai",
                ]],
            ]
            CoreAIInferenceGate.sendJSON(connBox: connBox, status: "200 OK", object: payload)
            return
        }
        if method == "GET" && path == "/v1/kv_cache/list" {
            let g = gate
            Task { @concurrent in await g.listNamedSnapshots(connBox: connBox) }
            return
        }
        if method == "POST" && (path == "/v1/kv_cache/save" || path == "/v1/kv_cache/load") {
            guard let reqObj = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any],
                let name = reqObj["name"] as? String
            else {
                CoreAIInferenceGate.sendJSON(connBox: connBox, status: "400 Bad Request", object: ["error": ["message": "Missing JSON string field 'name'"]])
                return
            }
            let g = gate
            let isSave = (path == "/v1/kv_cache/save")
            Task { @concurrent in
                if isSave { await g.saveNamedSnapshot(name: name, connBox: connBox) }
                else { await g.loadNamedSnapshot(name: name, connBox: connBox) }
            }
            return
        }
        if method == "POST" && path == "/v1/chat/completions" {
            guard let reqObj = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any],
                let rawMessages = reqObj["messages"] as? [[String: Any]]
            else {
                CoreAIInferenceGate.sendJSON(connBox: connBox, status: "400 Bad Request", object: ["error": ["message": "Invalid JSON or missing messages"]])
                return
            }
            let chatReq = parseChatRequest(reqObj, rawMessages: rawMessages)
            let g = gate
            Task { @concurrent in
                await g.runChat(chatReq, connBox: connBox)
            }
            return
        }
        CoreAIInferenceGate.sendJSON(connBox: connBox, status: "404 Not Found", object: ["error": ["message": "Not found: \(method) \(path)"]])
    }

    private func parseChatRequest(_ req: [String: Any], rawMessages: [[String: Any]]) -> SendableChatRequest {
        let stream = (req["stream"] as? Bool) ?? false
        let maxTokens = (req["max_tokens"] as? Int) ?? (req["max_completion_tokens"] as? Int) ?? 512
        let effort: Float
        if let d = req["reasoning_effort"] as? Double {
            effort = Float(d)
        } else if let s = (req["reasoning_effort"] as? String)?.lowercased() {
            switch s {
            case "none", "off", "0": effort = 0.0
            case "minimal": effort = 0.1
            case "low": effort = 0.25
            case "high": effort = 0.85
            case "xhigh", "max": effort = 0.95
            default: effort = 0.5
            }
        } else {
            effort = config.defaultReasoningEffort
        }
        let depth: SpeculativeDraftDepth
        if let b = req["draft_depth"] as? Int, [2, 3, 4, 6, 7, 15].contains(b) {
            depth = .fixed(b)
        } else if let s = (req["draft_depth"] as? String)?.lowercased(), s == "auto" {
            depth = .auto
        } else {
            depth = config.defaultDraftDepth
        }
        let useAPC = (req["use_apc"] as? Bool) ?? true
        let lcMode: LongContextMode
        if let rawLC = (req["long_context_mode"] as? String)?.lowercased(), let parsed = LongContextMode(rawValue: rawLC) {
            lcMode = parsed
        } else {
            lcMode = config.defaultLongContextMode
        }
        let modelName = (req["model"] as? String) ?? config.modelId
        let tools = req["tools"] as? [[String: Any]]
        var textMessages: [[String: String]] = []
        var images: [Data] = []
        var toolNameByCallId: [String: String] = [:]
        for msg in rawMessages {
            let rawRole = (msg["role"] as? String) ?? "user"
            let role = (rawRole == "developer") ? "system" : rawRole
            var name = (msg["name"] as? String) ?? ""
            if name.isEmpty, role == "tool", let tcId = msg["tool_call_id"] as? String, let resolved = toolNameByCallId[tcId] {
                name = resolved
            }
            var d: [String: String] = ["role": role]
            if !name.isEmpty { d["name"] = name }
            if let str = msg["content"] as? String {
                d["content"] = str
            } else if let parts = msg["content"] as? [[String: Any]] {
                var joined = ""
                var imgPads = ""
                for p in parts {
                    let pt = (p["type"] as? String) ?? ""
                    if pt == "text", let t = p["text"] as? String {
                        joined += t
                    } else if pt == "image_url", let iu = p["image_url"] as? [String: Any], let uStr = iu["url"] as? String {
                        var decoded: Data? = nil
                        if uStr.hasPrefix("data:"), let comma = uStr.firstIndex(of: ",") {
                            decoded = Data(base64Encoded: String(uStr[uStr.index(after: comma)...]))
                        } else if uStr.hasPrefix("file://"), let u = URL(string: uStr) {
                            decoded = try? Data(contentsOf: u)
                        } else if FileManager.default.fileExists(atPath: uStr) {
                            decoded = try? Data(contentsOf: URL(fileURLWithPath: uStr))
                        }
                        if let decoded {
                            images.append(decoded)
                            imgPads += "<|image_pad|>\n"
                        }
                    }
                }
                d["content"] = imgPads + joined
            } else {
                d["content"] = ""
            }
            if role == "assistant", let tcs = msg["tool_calls"] as? [[String: Any]], !tcs.isEmpty {
                var wire = ""
                for tc in tcs {
                    let tcId = (tc["id"] as? String) ?? ""
                    if let fn = tc["function"] as? [String: Any], let fnName = fn["name"] as? String {
                        if !tcId.isEmpty { toolNameByCallId[tcId] = fnName }
                        let rawArgs = (fn["arguments"] as? String) ?? "{}"
                        let trimmedArgs = rawArgs.trimmingCharacters(in: .whitespacesAndNewlines)
                        let argsJSON = trimmedArgs.isEmpty ? "{}" : trimmedArgs
                        let nameData = (try? JSONSerialization.data(withJSONObject: [fnName])) ?? Data("[\"\"]".utf8)
                        let nameArrStr = String(data: nameData, encoding: .utf8) ?? "[\"\"]"
                        let quotedName = String(nameArrStr.dropFirst().dropLast())
                        wire += "<|message_model|>\(fnName)<|content_invoke_tool_json|>{\"name\":\(quotedName),\"args\":\(argsJSON)}<|end_message|>"
                    }
                }
                if !wire.isEmpty { d["tool_calls_wire"] = wire }
            }
            textMessages.append(d)
        }
        return SendableChatRequest(
            model: modelName, messages: textMessages, tools: tools, stream: stream,
            maxTokens: maxTokens, reasoningEffort: effort, draftDepth: depth,
            useHybridNGram: config.enableHybridNGram, useAPC: useAPC, longContextMode: lcMode, images: images
        )
    }
}
