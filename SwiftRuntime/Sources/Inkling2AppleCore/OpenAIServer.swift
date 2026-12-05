import CryptoKit
import Darwin
import Foundation
import MLX
import Network

public struct OpenAIServerConfig: Sendable {
    public let host: String
    public let port: UInt16
    public let modelId: String
    public let modelDirectory: URL
    public let dsparkURL: URL?
    public let dflash2URL: URL?
    public let visionStemURL: URL?
    public let visionANEURL: URL?
    public let loopPasses: Int
    public let moeTopK: Int
    public let moeDynTopP: Float
    public let moeMinK: Int
    public let moeLoopCoreOnly: Bool
    public let draftDepth: Int
    public let useDFlash2Tree: Bool
    public let treeTemp: Float
    public let kv8Threshold: Int
    public let questBudgetPages: Int
    public let prefillStepSize: Int
    public let defaultReasoningEffort: Float

    public init(
        host: String = "127.0.0.1",
        port: UInt16 = 8070,
        modelId: String = "inkling-2-mini",
        modelDirectory: URL,
        dsparkURL: URL? = nil,
        dflash2URL: URL? = nil,
        visionStemURL: URL? = nil,
        visionANEURL: URL? = nil,
        loopPasses: Int = 3,
        moeTopK: Int = 8,
        moeDynTopP: Float = 1.0,
        moeMinK: Int = 8,
        moeLoopCoreOnly: Bool = false,
        draftDepth: Int = 3,
        useDFlash2Tree: Bool = false,
        treeTemp: Float = 2.5,
        kv8Threshold: Int = 8192,
        questBudgetPages: Int = 256,
        prefillStepSize: Int = Inkling2AppleRuntimeInfo.defaultPrefillStepSize,
        defaultReasoningEffort: Float = 0.5
    ) {
        self.host = host
        self.port = port
        self.modelId = modelId
        self.modelDirectory = modelDirectory
        self.dsparkURL = dsparkURL
        self.dflash2URL = dflash2URL
        self.visionStemURL = visionStemURL
        self.visionANEURL = visionANEURL
        self.loopPasses = loopPasses
        self.moeTopK = moeTopK
        self.moeDynTopP = moeDynTopP
        self.moeMinK = moeMinK
        self.moeLoopCoreOnly = moeLoopCoreOnly
        self.draftDepth = draftDepth
        self.useDFlash2Tree = useDFlash2Tree
        self.treeTemp = treeTemp
        self.kv8Threshold = kv8Threshold
        self.questBudgetPages = questBudgetPages
        self.prefillStepSize = prefillStepSize
        self.defaultReasoningEffort = defaultReasoningEffort
    }
}

private func swiftCurrentPhysFootprintMB() -> Double {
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

private func swiftCurrentHostSwapUsedMB() -> Double {
    var xsw = xsw_usage()
    var size = MemoryLayout<xsw_usage>.stride
    let rc = sysctlbyname("vm.swapusage", &xsw, &size, nil, 0)
    guard rc == 0 else { return 0 }
    return (Double(xsw.xsu_used) / 1_048_576.0 * 10.0).rounded() / 10.0
}

private extension Duration {
    var msDouble: Double {
        Double(components.seconds) * 1000.0 + Double(components.attoseconds) / 1e15
    }
}

/// Lock-protected real-time telemetry store so `GET /live` & `GET /health` respond in <0.3 ms
/// on `netQueue` even mid-generation at 100+ tok/s (never blocked behind `gpuQueue`).
private final class SwiftLiveTelemetryBox: @unchecked Sendable {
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
    private var liveAcc: Double = 0
    private var apcCachedTokens: Int = 0
    private var lastTimings: [String: Any] = [:]
    private var reqStart: ContinuousClock.Instant = .now

    func configureStatic(_ meta: [String: Any]) {
        lock.lock(); defer { lock.unlock() }
        staticMeta = meta
    }

    @discardableResult
    func beginPrefill(promptTokens: Int) -> Int {
        lock.lock(); defer { lock.unlock() }
        requestsServed += 1
        state = "prefill"
        self.promptTokens = promptTokens
        generatedTokens = 0
        ttftMs = 0
        decodeMs = 0
        liveTokS = 0
        peakTokS = 0
        liveAcc = 0
        reqStart = .now
        return requestsServed
    }

    func markPrefillDone(ttftMs: Double, apcCachedTokens: Int) {
        lock.lock(); defer { lock.unlock() }
        self.ttftMs = ttftMs
        self.apcCachedTokens = apcCachedTokens
    }

    func recordAccepted(_ meanAcc: Double) {
        lock.lock(); defer { lock.unlock() }
        self.liveAcc = meanAcc
    }

    func recordToken(generatedTokens: Int, ttftMs: Double, decodeMs: Double, liveTokS: Double) {
        lock.lock(); defer { lock.unlock() }
        state = "decoding"
        self.generatedTokens = generatedTokens
        self.ttftMs = ttftMs
        self.decodeMs = decodeMs
        self.liveTokS = liveTokS
        if generatedTokens >= 8 && liveTokS > peakTokS {
            peakTokS = liveTokS
        }
    }

    func finish(apcCachedTokens: Int, timings: [String: Any]) {
        lock.lock(); defer { lock.unlock() }
        state = "idle"
        self.apcCachedTokens = apcCachedTokens
        lastTimings = timings
        if let tps = timings["decode_tok_s"] as? Double {
            liveTokS = tps
            if tps > peakTokS { peakTokS = tps }
        }
        if let g = timings["completion_tokens"] as? Int { generatedTokens = g }
        if let tt = timings["ttft_ms"] as? Double { ttftMs = tt }
        if let acc = timings["mean_accepted_drafts"] as? Double { liveAcc = acc }
    }

    func healthJSON() -> Data {
        lock.lock()
        var obj = staticMeta
        let elapsedMs = (state == "idle") ? decodeMs : (ContinuousClock.now - reqStart).msDouble
        let ramMB = swiftCurrentPhysFootprintMB()
        obj["apc_cached_tokens"] = apcCachedTokens
        obj["requests_served"] = requestsServed
        obj["phys_footprint_mb"] = ramMB
        obj["host_swap_used_mb"] = swiftCurrentHostSwapUsedMB()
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
            "live_acc": (liveAcc * 100).rounded() / 100,
            "phys_footprint_mb": ramMB,
        ] as [String: Any]
        lock.unlock()
        return (try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])) ?? Data("{}".utf8)
    }

    func liveJSON() -> Data {
        lock.lock()
        let elapsedMs = (state == "idle") ? decodeMs : (ContinuousClock.now - reqStart).msDouble
        let ramMB = swiftCurrentPhysFootprintMB()
        let swapMB = swiftCurrentHostSwapUsedMB()
        let rtName = (staticMeta["runtime"] as? String) ?? "Swift6 Metal"
        let drafterName = (staticMeta["drafter"] as? String) ?? "none"
        let maxCtx = (staticMeta["max_context_tokens"] as? Int) ?? 131_072
        let obj: [String: Any] = [
            "state": state,
            "request_id": requestsServed,
            "prompt_tokens": promptTokens,
            "generated_tokens": generatedTokens,
            "ttft_ms": (ttftMs * 10).rounded() / 10,
            "elapsed_ms": (elapsedMs * 10).rounded() / 10,
            "live_tok_s": (liveTokS * 10).rounded() / 10,
            "peak_tok_s": (peakTokS * 10).rounded() / 10,
            "live_acc": (liveAcc * 100).rounded() / 100,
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

private struct SendableArrayBox: @unchecked Sendable {
    let value: MLXArray
}

/// Serializes GPU inference across HTTP requests on 48 GB UMA while streaming SSE deltas via `NWConnection`.
public final class Inkling2OpenAIServer: @unchecked Sendable {
    private let config: OpenAIServerConfig
    private let model: Inkling2AppleModel
    private let tokenizer: LocalInkling2Tokenizer
    private let drafter: (any Inkling2SpecDrafter)?
    private let visionANE: Inkling2VisionANE?
    private let gpuQueue = DispatchQueue(label: "inkling2.apple.gpu", qos: .userInteractive)
    private let netQueue = DispatchQueue(label: "inkling2.apple.net", qos: .userInitiated)
    private let live = SwiftLiveTelemetryBox()
    private var listener: NWListener?
    /// Cross-turn Automatic Prefix Cache (accessed exclusively on `gpuQueue`).
    private var apcEntry: Inkling2CrossTurnPrefixEntry? = nil
    /// Cached ANE Vision encoding for repeated multi-turn conversation history (`0 ms` on repeat!).
    private var cachedVisionSig: String? = nil
    private var cachedVisionBox: SendableArrayBox? = nil
    private var cachedVisionCount: Int? = nil
    private let visionCacheLock = NSLock()

    public init(config: OpenAIServerConfig) async throws {
        self.config = config
        _ = UMAGovernor.configureForLocalInference()
        let t0 = Date()
        self.model = try Inkling2AppleModel.load(from: config.modelDirectory, loopPasses: config.loopPasses)
        if config.moeDynTopP < 1.0 {
            self.model.setMoEDynamicTopP(
                config.moeDynTopP, minK: config.moeMinK, maxK: config.moeTopK,
                loopCoreOnly: config.moeLoopCoreOnly
            )
        } else if config.moeTopK != 8 {
            self.model.setMoETopK(config.moeTopK, loopCoreOnly: config.moeLoopCoreOnly)
        }
        self.tokenizer = try await LocalInkling2Tokenizer.load(from: config.modelDirectory)
        if let df2 = config.dflash2URL, FileManager.default.fileExists(atPath: df2.path) {
            self.drafter = try Inkling2DFlash2Drafter.load(from: df2, targetModel: model)
        } else if let dp = config.dsparkURL, FileManager.default.fileExists(atPath: dp.path) {
            self.drafter = try Inkling2DSparkDrafter.load(from: dp, targetModel: model)
        } else {
            self.drafter = nil
        }
        if let stem = config.visionStemURL, let ane = config.visionANEURL,
            FileManager.default.fileExists(atPath: stem.path),
            FileManager.default.fileExists(atPath: ane.path)
        {
            let ext = ane.pathExtension.lowercased()
            let aneDir = ane.deletingLastPathComponent()
            let aotCandidates = [
                aneDir.appendingPathComponent("coreai_aot/Inkling2VisionANE.h15c.aimodelc"),
                aneDir.appendingPathComponent("Inkling2VisionANE.h15c.aimodelc"),
                aneDir.appendingPathComponent("Inkling2VisionANE.aimodel"),
            ]
            let coreAIURL: URL? = (ext == "aimodel" || ext == "aimodelc")
                ? ane
                : aotCandidates.first(where: { FileManager.default.fileExists(atPath: $0.path) })
            let mlCandidates = [
                aneDir.appendingPathComponent("Inkling2VisionANE.mlmodelc"),
                aneDir.deletingLastPathComponent().appendingPathComponent("Inkling2VisionANE.mlmodelc"),
            ]
            let coreMLURL: URL? = (ext == "mlmodelc")
                ? ane
                : mlCandidates.first(where: { FileManager.default.fileExists(atPath: $0.path) })
            let vane = try Inkling2VisionANE(stemURL: stem, coreMLURL: coreMLURL, coreAIURL: coreAIURL)
            try? await vane.prepareCoreAI()
            self.visionANE = vane
        } else {
            self.visionANE = nil
        }
        let loadSec = Date().timeIntervalSince(t0)
        let visMode = visionANE?.isCoreAIActive == true ? "CoreAI-ANE" : (visionANE != nil ? "CoreML9-ANE" : "OFF")
        let width = 1 + config.draftDepth
        let rtBadge: String
        if config.useDFlash2Tree && config.moeDynTopP < 1.0 {
            rtBadge = "Swift6 TreeW\(width)·dynP\(Int(round(config.moeDynTopP * 100)))"
        } else if config.useDFlash2Tree {
            rtBadge = "Swift6 TreeW\(width)·Lossless"
        } else if config.moeDynTopP < 1.0 {
            rtBadge = "Swift6 DF2·dynP\(Int(round(config.moeDynTopP * 100)))"
        } else {
            rtBadge = "Swift6 Metal·Lossless"
        }
        live.configureStatic([
            "status": "ok",
            "model": config.modelId,
            "runtime": rtBadge,
            "engine_version": Inkling2AppleRuntimeInfo.version,
            "dspark": drafter != nil,
            "drafter": drafter?.drafterName ?? "none",
            "tree": config.useDFlash2Tree,
            "tree_temp": Double(config.treeTemp),
            "draft_depth": config.draftDepth,
            "moe_topk": config.moeTopK,
            "moe_dyn_p": Double(config.moeDynTopP),
            "moe_min_k": config.moeMinK,
            "vision_ane": visionANE != nil,
            "vision_backend": visionANE?.isCoreAIActive == true ? "CoreAI-ZeroCopyMTLBuf-LUT8-ANE" : (visionANE != nil ? "CoreML9-LUT8-ANE" : "OFF"),
            "metal4": Inkling2AppleRuntimeInfo.metal4Supported,
            "metal_fast_io": Inkling2AppleRuntimeInfo.metalFastIOSupported,
            "prefill_step_size": config.prefillStepSize,
            "max_context_tokens": 131_072,
            "apc": true,
            "load_s": (loadSec * 100).rounded() / 100,
        ])
        print(
            String(
                format: "[inkling2-apple] Loaded %@ in %.2fs (runtime=%@, dspark=%@, vision=%@, prefillStep=%d)",
                config.modelId, loadSec, rtBadge, drafter != nil ? "ON" : "OFF", visMode, config.prefillStepSize
            )
        )
        fflush(stdout)
    }

    public func startAndRunForever() async throws {
        let params = NWParameters.tcp
        params.allowLocalEndpointReuse = true
        let nwPort = NWEndpoint.Port(rawValue: config.port)!
        let listener = try NWListener(using: params, on: nwPort)
        self.listener = listener

        listener.stateUpdateHandler = { [config] state in
            switch state {
            case .ready:
                print("[inkling2-apple] OpenAI server listening on http://\(config.host):\(config.port)/v1")
                fflush(stdout)
            case .failed(let err):
                fputs("[inkling2-apple] Listener failed: \(err)\n", stderr)
                exit(1)
            default:
                break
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
        conn.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [weak self] chunk, _, isComplete, error in
            guard let self else { conn.cancel(); return }
            var buf = accumulated
            if let chunk { buf.append(chunk) }

            if let headerEnd = buf.range(of: Data("\r\n\r\n".utf8)) {
                let headerStr = String(data: buf[..<headerEnd.lowerBound], encoding: .utf8) ?? ""
                let contentLength = Self.parseContentLength(headerStr)
                let bodyStart = headerEnd.upperBound
                let bodyLen = buf.count - bodyStart
                if bodyLen >= contentLength {
                    let bodyData = buf[bodyStart ..< (bodyStart + contentLength)]
                    self.dispatchHTTP(conn: conn, header: headerStr, body: Data(bodyData))
                    return
                }
            }
            if isComplete || error != nil {
                conn.cancel()
                return
            }
            self.readHTTPRequest(conn, accumulated: buf)
        }
    }

    private static func parseContentLength(_ header: String) -> Int {
        for line in header.split(separator: "\r\n") {
            let lower = line.lowercased()
            if lower.hasPrefix("content-length:") {
                let val = line.split(separator: ":", maxSplits: 1).last?.trimmingCharacters(in: .whitespaces) ?? "0"
                return Int(val) ?? 0
            }
        }
        return 0
    }

    private func dispatchHTTP(conn: NWConnection, header: String, body: Data) {
        let firstLine = header.split(separator: "\r\n").first.map(String.init) ?? ""
        let parts = firstLine.split(separator: " ")
        let method = parts.count > 0 ? String(parts[0]) : "GET"
        let path = parts.count > 1 ? String(parts[1]) : "/"

        if method == "GET" && path == "/live" {
            sendJSONData(conn, status: "200 OK", body: live.liveJSON())
            return
        }

        if method == "GET" && (path == "/health" || path == "/") {
            sendJSONData(conn, status: "200 OK", body: live.healthJSON())
            return
        }

        if method == "GET" && path == "/v1/models" {
            let payload: [String: Any] = [
                "object": "list",
                "data": [[
                    "id": config.modelId,
                    "object": "model",
                    "created": Int(Date().timeIntervalSince1970),
                    "owned_by": "thinkingmachines-apple-silicon",
                ]],
            ]
            sendJSON(conn, status: "200 OK", object: payload)
            return
        }

        if method == "POST" && path == "/v1/chat/completions" {
            handleChatCompletions(conn: conn, body: body)
            return
        }

        sendJSON(conn, status: "404 Not Found", object: ["error": ["message": "Not found: \(method) \(path)"]])
    }

    private func handleChatCompletions(conn: NWConnection, body: Data) {
        guard let req = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any],
            let rawMessages = req["messages"] as? [[String: Any]]
        else {
            sendJSON(conn, status: "400 Bad Request", object: ["error": ["message": "Invalid JSON or missing messages"]])
            return
        }

        let stream = (req["stream"] as? Bool) ?? false
        let maxTokens = (req["max_tokens"] as? Int) ?? (req["max_completion_tokens"] as? Int) ?? 512
        let reasoningEffort: Float
        if let d = req["reasoning_effort"] as? Double {
            reasoningEffort = max(0.0, min(1.0, Float(d)))
        } else if let s = (req["reasoning_effort"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
            if let f = Float(s) {
                reasoningEffort = max(0.0, min(1.0, f))
            } else {
                switch s {
                case "none", "off": reasoningEffort = 0.0
                case "low": reasoningEffort = 0.25
                case "high": reasoningEffort = 0.85
                default: reasoningEffort = config.defaultReasoningEffort
                }
            }
        } else {
            reasoningEffort = config.defaultReasoningEffort
        }
        let reqModel = (req["model"] as? String) ?? config.modelId
        let tools = req["tools"] as? [[String: any Sendable]]

        // Optional JSON schema constraint (`response_format: {type: "json_schema", json_schema: {schema: ...}}`)
        var jsonSchemaStr: String? = nil
        if let rf = req["response_format"] as? [String: Any],
            let rType = rf["type"] as? String
        {
            if rType == "json_schema",
                let js = rf["json_schema"] as? [String: Any],
                let schemaObj = js["schema"],
                let sData = try? JSONSerialization.data(withJSONObject: schemaObj),
                let sStr = String(data: sData, encoding: .utf8)
            {
                jsonSchemaStr = sStr
            } else if rType == "json_object" {
                jsonSchemaStr = #"{"type":"object"}"#
            }
        }

        // Extract text messages, tool call history, and optional image_url for ANE Vision!
        var textMessages: [[String: any Sendable]] = []
        var imageData: Data? = nil
        var toolNameByCallId: [String: String] = [:]
        for msg in rawMessages {
            let rawRole = (msg["role"] as? String) ?? "user"
            let role = (rawRole == "developer") ? "system" : rawRole
            var name = (msg["name"] as? String) ?? ""
            if name.isEmpty, role == "tool", let tcId = msg["tool_call_id"] as? String, let resolved = toolNameByCallId[tcId] {
                name = resolved
            }
            var entry: [String: any Sendable] = ["role": role]
            if !name.isEmpty { entry["name"] = name }
            if let str = msg["content"] as? String {
                entry["content"] = str
            } else if let parts = msg["content"] as? [[String: Any]] {
                var joined = ""
                for p in parts {
                    let pType = (p["type"] as? String) ?? ""
                    if pType == "text", let t = p["text"] as? String {
                        joined += t
                    } else if pType == "image_url",
                        let iu = p["image_url"] as? [String: Any],
                        let urlStr = iu["url"] as? String
                    {
                        if urlStr.hasPrefix("data:"), let comma = urlStr.firstIndex(of: ",") {
                            let b64 = String(urlStr[urlStr.index(after: comma)...])
                            imageData = Data(base64Encoded: b64)
                        } else if urlStr.hasPrefix("file://"), let u = URL(string: urlStr) {
                            imageData = try? Data(contentsOf: u)
                        } else if FileManager.default.fileExists(atPath: urlStr) {
                            imageData = try? Data(contentsOf: URL(fileURLWithPath: urlStr))
                        }
                        joined = "<|image_pad|>\n" + joined
                    }
                }
                entry["content"] = joined
            } else {
                entry["content"] = ""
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
                if !wire.isEmpty { entry["tool_calls_wire"] = wire }
            }
            textMessages.append(entry)
        }

        let capturedImageData = imageData
        let capturedImageSig: String? = imageData.map { data in
            SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        }
        let capturedMessages = textMessages
        let capturedSchema = jsonSchemaStr

        let runGPU: @Sendable (SendableArrayBox?, Int?, Double) -> Void = { [weak self] visionBox, visionCount, visionAneMs in
            guard let self else { conn.cancel(); return }
            self.gpuQueue.async { [weak self] in
                guard let self else { conn.cancel(); return }
                let visionEmbeds = visionBox?.value
                let completionId = "chatcmpl-\(UUID().uuidString.prefix(12))"
                let created = Int(Date().timeIntervalSince1970)

                let promptIds = Inkling2PromptBuilder.buildChatPrompt(
                    tokenizer: self.tokenizer,
                    messages: capturedMessages,
                    tools: tools,
                    reasoningEffort: reasoningEffort,
                    imageGridCount: visionCount,
                    imageTokenId: self.model.config.imageTokenId
                )

                let reqId = self.live.beginPrefill(promptTokens: promptIds.count)
                var liveTTFTMs = 0.0
                var decodeStart = ContinuousClock.now
                var streamedTokens = 0

                let parser = Inkling2FrameStreamParser(tokenizer: self.tokenizer)
                if stream {
                    let sseHeaders = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
                    self.sendRaw(conn, data: Data(sseHeaders.utf8), closeAfter: false)
                }

                let stats: SpeculativeGenerationStats
                if let schema = capturedSchema,
                    let grammar = try? Inkling2JSONGrammar(tokenizer: self.tokenizer, rawJSONSchema: schema)
                {
                    let caches = self.model.newCaches(
                        kv8Threshold: self.config.kv8Threshold,
                        questBudgetPages: self.config.questBudgetPages
                    )
                    let t0 = Date()
                    let prefill = self.model.prefillChunked(
                        tokens: promptIds, caches: caches, imageFeatures: visionEmbeds,
                        stepSize: self.config.prefillStepSize
                    )
                    let prefillMs = Date().timeIntervalSince(t0) * 1000.0
                    liveTTFTMs = prefillMs
                    decodeStart = ContinuousClock.now
                    self.live.markPrefillDone(ttftMs: prefillMs, apcCachedTokens: 0)
                    let t1 = Date()
                    var logits = prefill.logits[0, prefill.logits.dim(1) - 1, 0...]
                    var genCount = 0
                    for _ in 0 ..< maxTokens {
                        guard let (masked, done) = try? grammar.maskLogits(logits), !done else { break }
                        let tok = argMax(masked, axis: -1).item(Int.self)
                        if tok == Inkling2AppleRuntimeInfo.stopSamplingTokenId { break }
                        genCount += 1
                        let decMs = max((ContinuousClock.now - decodeStart).msDouble, 1.0)
                        let tps = genCount >= 2 ? Double(genCount) / (decMs / 1000.0) : 0
                        self.live.recordToken(generatedTokens: genCount, ttftMs: liveTTFTMs, decodeMs: decMs, liveTokS: tps)
                        let delta = parser.push(token: tok)
                        if stream, let d = delta {
                            self.emitSSEDelta(conn: conn, id: completionId, created: created, model: reqModel, delta: d)
                        }
                        if (try? grammar.commit(tokenId: tok)) == true { break }
                        let step = self.model.forward(tokens: MLXArray([Int32(tok)], [1, 1]), caches: caches)
                        logits = step.logits[0, 0, 0...]
                    }
                    let decodeMs = max(Date().timeIntervalSince(t1) * 1000.0, 1e-3)
                    stats = SpeculativeGenerationStats(
                        promptTokens: promptIds.count, generatedTokens: genCount,
                        prefillMs: prefillMs, decodeMs: decodeMs,
                        decodeTokPerSec: Double(genCount) / (decodeMs / 1000.0),
                        verifyRounds: 0, totalDrafted: 0, totalAccepted: 0,
                        meanAcceptedPerRound: 0, ngramHits: 0
                    )
                } else {
                    let (_, genStats, _) = Inkling2SpeculativeEngine.generate(
                        model: self.model,
                        promptTokens: promptIds,
                        imageFeatures: visionEmbeds,
                        imageSignature: capturedImageSig,
                        drafter: self.drafter,
                        draftDepth: self.config.draftDepth,
                        adaptiveDepth: !self.config.useDFlash2Tree,
                        useDFlash2Tree: self.config.useDFlash2Tree,
                        treeTemp: self.config.treeTemp,
                        maxTokens: maxTokens,
                        kv8Threshold: self.config.kv8Threshold,
                        questBudgetPages: self.config.questBudgetPages,
                        prefillStepSize: self.config.prefillStepSize,
                        prefixCache: self.apcEntry,
                        onPrefixSnapshot: { snap in self.apcEntry = snap },
                        onPrefillComplete: { prefillMs, apcHit in
                            liveTTFTMs = prefillMs
                            decodeStart = ContinuousClock.now
                            self.live.markPrefillDone(ttftMs: prefillMs, apcCachedTokens: apcHit)
                        },
                        onVerifyRound: { meanAcc in
                            self.live.recordAccepted(meanAcc)
                        },
                        onToken: { tok in
                            streamedTokens += 1
                            let decMs = max((ContinuousClock.now - decodeStart).msDouble, 1.0)
                            let tps = streamedTokens >= 2 ? Double(streamedTokens) / (decMs / 1000.0) : 0
                            self.live.recordToken(
                                generatedTokens: streamedTokens, ttftMs: liveTTFTMs,
                                decodeMs: decMs, liveTokS: tps
                            )
                            let delta = parser.push(token: tok)
                            if stream, let d = delta {
                                self.emitSSEDelta(
                                    conn: conn, id: completionId, created: created, model: reqModel, delta: d
                                )
                            }
                        }
                    )
                    stats = genStats
                }

                let timingsDict: [String: Any] = [
                    "request_id": reqId,
                    "prompt_tokens": stats.promptTokens,
                    "completion_tokens": stats.generatedTokens,
                    "prefill_ms": round(stats.prefillMs * 100) / 100,
                    "ttft_ms": round(stats.prefillMs * 100) / 100,
                    "apc_cached_tokens": stats.apcCachedTokens,
                    "decode_ms": round(stats.decodeMs * 100) / 100,
                    "decode_tok_s": round(stats.decodeTokPerSec * 100) / 100,
                    "vision_ane_ms": round(visionAneMs * 100) / 100,
                    "mean_accepted_drafts": round(stats.meanAcceptedPerRound * 1000) / 1000,
                    "mean_accepted_per_round": round(stats.meanAcceptedPerRound * 1000) / 1000,
                    "mean_draft_ms": round(stats.meanDraftMs * 100) / 100,
                    "mean_verify_ms": round(stats.meanVerifyMs * 100) / 100,
                ]
                self.live.finish(
                    apcCachedTokens: self.apcEntry?.tokens.count ?? stats.apcCachedTokens,
                    timings: timingsDict
                )

                let parsed = parser.parsedMessage()
                if stream {
                    let doneChunk: [String: Any] = [
                        "id": completionId,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": reqModel,
                        "choices": [["index": 0, "delta": [:] as [String: Any], "finish_reason": parsed.toolCalls.isEmpty ? "stop" : "tool_calls"]],
                        "usage": [
                            "prompt_tokens": stats.promptTokens,
                            "completion_tokens": stats.generatedTokens,
                            "total_tokens": stats.promptTokens + stats.generatedTokens,
                        ],
                    ]
                    if let d = try? JSONSerialization.data(withJSONObject: doneChunk),
                        let s = String(data: d, encoding: .utf8)
                    {
                        self.sendRaw(conn, data: Data("data: \(s)\n\ndata: [DONE]\n\n".utf8), closeAfter: true)
                    } else {
                        self.sendRaw(conn, data: Data("data: [DONE]\n\n".utf8), closeAfter: true)
                    }
                } else {
                    var messageObj: [String: Any] = [
                        "role": "assistant",
                        "content": parsed.content,
                    ]
                    if !parsed.reasoningContent.isEmpty {
                        messageObj["reasoning_content"] = parsed.reasoningContent
                    }
                    if !parsed.toolCalls.isEmpty {
                        messageObj["tool_calls"] = parsed.toolCalls.map { tc in
                            [
                                "id": tc.id,
                                "type": "function",
                                "function": ["name": tc.name, "arguments": tc.arguments],
                            ] as [String: Any]
                        }
                    }
                    let resp: [String: Any] = [
                        "id": completionId,
                        "object": "chat.completion",
                        "created": created,
                        "model": reqModel,
                        "choices": [[
                            "index": 0,
                            "message": messageObj,
                            "finish_reason": parsed.toolCalls.isEmpty ? "stop" : "tool_calls",
                        ]],
                        "usage": [
                            "prompt_tokens": stats.promptTokens,
                            "completion_tokens": stats.generatedTokens,
                            "total_tokens": stats.promptTokens + stats.generatedTokens,
                        ],
                        "timings": [
                            "prefill_ms": round(stats.prefillMs * 100) / 100,
                            "apc_cached_tokens": stats.apcCachedTokens,
                            "decode_ms": round(stats.decodeMs * 100) / 100,
                            "decode_tok_s": round(stats.decodeTokPerSec * 100) / 100,
                            "vision_ane_ms": round(visionAneMs * 100) / 100,
                            "mean_accepted_per_round": round(stats.meanAcceptedPerRound * 1000) / 1000,
                        ],
                    ]
                    self.sendJSON(conn, status: "200 OK", object: resp)
                }
            }
        }

        if let imgData = capturedImageData, let imgSig = capturedImageSig, let vane = self.visionANE {
            let cached: (SendableArrayBox, Int)? = {
                self.visionCacheLock.lock()
                defer { self.visionCacheLock.unlock() }
                if self.cachedVisionSig == imgSig, let b = self.cachedVisionBox, let c = self.cachedVisionCount {
                    return (b, c)
                }
                return nil
            }()
            if let (box, cnt) = cached {
                runGPU(box, cnt, 0.0)
                return
            }
            let finishVision: @Sendable (SendableArrayBox?, Int?, Double) -> Void = { [weak self] box, cnt, ms in
                if let self, let box, let cnt {
                    self.visionCacheLock.lock()
                    self.cachedVisionSig = imgSig
                    self.cachedVisionBox = box
                    self.cachedVisionCount = cnt
                    self.visionCacheLock.unlock()
                }
                runGPU(box, cnt, ms)
            }
            if vane.isCoreAIActive {
                Task {
                    if let vres = try? await vane.encodeImageDataAsync(imgData) {
                        eval(vres.embeddings)
                        finishVision(SendableArrayBox(value: vres.embeddings), vres.gridRows * vres.gridCols, vres.aneMs)
                    } else if let vres = try? vane.encodeImageData(imgData) {
                        eval(vres.embeddings)
                        finishVision(SendableArrayBox(value: vres.embeddings), vres.gridRows * vres.gridCols, vres.aneMs)
                    } else {
                        finishVision(nil, nil, 0)
                    }
                }
            } else {
                if let vres = try? vane.encodeImageData(imgData) {
                    eval(vres.embeddings)
                    finishVision(SendableArrayBox(value: vres.embeddings), vres.gridRows * vres.gridCols, vres.aneMs)
                } else {
                    finishVision(nil, nil, 0)
                }
            }
        } else {
            runGPU(nil, nil, 0)
        }
    }

    private func emitSSEDelta(
        conn: NWConnection, id: String, created: Int, model: String, delta: Inkling2StreamDelta
    ) {
        var deltaObj: [String: Any] = [:]
        switch delta {
        case .reasoning(let s): deltaObj["reasoning_content"] = s
        case .content(let s): deltaObj["content"] = s
        case .toolCall(let tc):
            deltaObj["tool_calls"] = [[
                "index": 0, "id": tc.id, "type": "function",
                "function": ["name": tc.name, "arguments": tc.arguments],
            ]]
        }
        let chunk: [String: Any] = [
            "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [["index": 0, "delta": deltaObj, "finish_reason": NSNull()]],
        ]
        if let d = try? JSONSerialization.data(withJSONObject: chunk),
            let s = String(data: d, encoding: .utf8)
        {
            sendRaw(conn, data: Data("data: \(s)\n\n".utf8), closeAfter: false)
        }
    }

    private func sendJSON(_ conn: NWConnection, status: String, object: [String: Any]) {
        let body = (try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])) ?? Data("{}".utf8)
        sendJSONData(conn, status: status, body: body)
    }

    private func sendJSONData(_ conn: NWConnection, status: String, body: Data) {
        let hdr = "HTTP/1.1 \(status)\r\nContent-Type: application/json\r\nContent-Length: \(body.count)\r\nConnection: close\r\n\r\n"
        var full = Data(hdr.utf8)
        full.append(body)
        sendRaw(conn, data: full, closeAfter: true)
    }

    private func sendRaw(_ conn: NWConnection, data: Data, closeAfter: Bool) {
        conn.send(content: data, completion: .contentProcessed { _ in
            if closeAfter { conn.cancel() }
        })
    }
}
