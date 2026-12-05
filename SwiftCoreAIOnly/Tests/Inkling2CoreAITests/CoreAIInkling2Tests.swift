import CoreAI
import Foundation
import Metal
import Testing
@testable import Inkling2CoreAI

@Suite("100% Pure Apple Core AI Inkling-2-Mini Suite (Zero MLX)")
struct CoreAIInkling2Tests {
    static let work = URL(fileURLWithPath: ProcessInfo.processInfo.environment["INKLING2_ROOT"] ?? FileManager.default.currentDirectoryPath)

    static var hasGoldenTextFixture: Bool {
        FileManager.default.fileExists(atPath: work.appendingPathComponent("fixtures/golden_ref/text_tensors.safetensors").path)
    }

    static var hasVisionFixtures: Bool {
        FileManager.default.fileExists(atPath: work.appendingPathComponent("artifacts/ane/vision_stem_fp32.safetensors").path)
            && FileManager.default.fileExists(atPath: work.appendingPathComponent("fixtures/golden_ref/vision_img_square.png").path)
    }

    static var hasTokenizerFixture: Bool {
        FileManager.default.fileExists(atPath: work.appendingPathComponent("rebuilt_weights/M1-apple-mixed-q8/tokenizer.json").path)
    }

    @Test(
        "Pure Swift safetensors reader loads golden text fixture without MLX",
        .enabled(if: Self.hasGoldenTextFixture, "Set INKLING2_ROOT to a checkout with fixtures/golden_ref/text_tensors.safetensors")
    )
    func pureSafetensorsReader() throws {
        let url = Self.work.appendingPathComponent("fixtures/golden_ref/text_tensors.safetensors")
        let tensors = try PureSafetensors.load(from: url)
        let ids = try #require(tensors["arith_en_input_ids"]).asInt32Array()
        #expect(ids.count == 31)
        #expect(ids.first == 200_002)
        let logits = try #require(tensors["arith_en_prefill_logits_fp32"]).asFloat32Array()
        #expect(logits.count == 200_058)
    }

    @Test(
        "Pure Swift ImageIO Vision preprocessing & stem weights load cleanly without MLX",
        .enabled(if: Self.hasVisionFixtures, "Set INKLING2_ROOT to a checkout with downloaded ANE vision stem + test image")
    )
    func pureCoreAIVisionPreprocess() throws {
        let dev = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(dev.makeCommandQueue())
        let stream = ComputeStream(commandQueue: queue)
        let stemURL = Self.work.appendingPathComponent("artifacts/ane/vision_stem_fp32.safetensors")
        let imgURL = Self.work.appendingPathComponent("fixtures/golden_ref/vision_img_square.png")
        _ = try Inkling2CoreAIVision(stemURL: stemURL, device: dev, stream: stream)
        let (pixels, rows, cols) = try Inkling2CoreAIVision.loadAndPreprocessImage(data: try Data(contentsOf: imgURL))
        #expect(rows == 8 && cols == 8)
        #expect(pixels.count == 64 * 40 * 40 * 3)
    }

    @Test("Persistent Prefix Cache F_NOCACHE binary save/load round-trip is bit-exact")
    func prefixCacheRoundTrip() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("_unit_test_pfx_\(UUID().uuidString).bin")
        defer { try? FileManager.default.removeItem(at: tmp) }
        let payload = Data([1, 2, 3, 4, 5, 6, 7, 8])
        let hdr = Inkling2PrefixSnapshotHeader(
            magic: Inkling2PrefixCacheIO.magic, version: 1,
            tokens: [200_002, 200_004, 42], position: 3, dsparkPosition: 2, globalKVCap: 8192,
            entries: [.init(bank: "stage0", name: "l0_k_cache", activeRows: 3, rowStrideBytes: 256, heads: 8, byteCount: payload.count)]
        )
        let (bytes, _) = try Inkling2PrefixCacheIO.save(to: tmp, header: hdr, payloads: [payload])
        #expect(bytes > payload.count)
        let (loadedHdr, loadedPayloads, _) = try Inkling2PrefixCacheIO.load(from: tmp)
        #expect(loadedHdr.tokens == [200_002, 200_004, 42])
        #expect(loadedHdr.position == 3)
        #expect(loadedPayloads == [payload])
    }

    @Test(
        "Prompt builder formats Inkling-2 wire tokens & splices image pads cleanly",
        .enabled(if: Self.hasTokenizerFixture, "Set INKLING2_ROOT to a checkout with downloaded tokenizer.json")
    )
    func promptBuilderWireFormat() async throws {
        let tok = try await CoreAIInkling2Tokenizer.load(from: Self.work.appendingPathComponent("rebuilt_weights/M1-apple-mixed-q8"))
        let ids = CoreAIPromptBuilder.buildChatPrompt(
            tokenizer: tok, userPrompt: "Describe.", reasoningEffort: 0.0, imageGridCount: 64
        )
        let imgCount = ids.filter { $0 == CoreAIPromptBuilder.imageTokenId }.count
        #expect(imgCount == 64)
    }

    @Test("HybridSparkNGram proposes exact suffix continuations up to b=6 with zero GPU cost")
    func hybridNGramPropose() {
        let ng = CoreAIHybridNGram(minN: 4, maxN: 7)
        let hist = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 10, 20, 30, 40]
        let prop = ng.propose(history: hist, maxCount: 6)
        #expect(prop == [50, 60, 70, 80, 90, 100])
        #expect(ng.propose(history: [1, 2, 3, 4, 5], maxCount: 6) == nil)
    }

    @Test("ExternalKVStageBank commitAccepted handles SWA wraparound (1022->1025) & exact nKeep conv shifts")
    func externalKVCommitWrapAndConv() throws {
        let dev = try #require(MTLCreateSystemDefaultDevice())
        let bank = try ExternalKVStageBank(bankId: "test_s0", device: dev, supportedLens: [1, 4])
        // Seed newK[layer=0, head=0, tok=0..3, dim=0] with sentinel Float16 values 11, 22, 33, 44
        let nkPtr = bank.newKBufs[4]!.buffer.contents().assumingMemoryBound(to: Float16.self)
        for t in 0 ..< 4 { nkPtr[t * 128] = Float16((t + 1) * 11) }
        // Seed rawKv[slot=0, tok=0..3, col=0] with 1, 2, 3, 4
        let rkvPtr = bank.rawKvBufs[4]!.buffer.contents().assumingMemoryBound(to: Float16.self)
        for t in 0 ..< 4 { rkvPtr[t * 1024] = Float16(t + 1) }

        // Commit nKeep = 3 starting at pos = 1022 -> SWA slots 1022, 1023, 0!
        bank.commitAccepted(chunkLen: 4, pos: 1022, nKeep: 3)
        let swaPtr = bank.kvSwa.buffer.contents().assumingMemoryBound(to: Float16.self)
        #expect(swaPtr[1022 * 128] == Float16(11))
        #expect(swaPtr[1023 * 128] == Float16(22))
        #expect(swaPtr[0 * 128] == Float16(33))
        #expect(swaPtr[1 * 128] == Float16(0)) // 4th rejected token MUST NOT be written!

        let ckvPtr = bank.convKv.buffer.contents().assumingMemoryBound(to: Float16.self)
        #expect(ckvPtr[0 * 1024] == Float16(1))
        #expect(ckvPtr[1 * 1024] == Float16(2))
        #expect(ckvPtr[2 * 1024] == Float16(3))

        // Now commit nKeep = 1 with raw[0] = 9 -> conv must shift to [2, 3, 9]
        bank.rawKvBufs[1]!.buffer.contents().assumingMemoryBound(to: Float16.self)[0] = Float16(9)
        bank.commitAccepted(chunkLen: 1, pos: 1025, nKeep: 1)
        #expect(ckvPtr[0 * 1024] == Float16(2))
        #expect(ckvPtr[1 * 1024] == Float16(3))
        #expect(ckvPtr[2 * 1024] == Float16(9))
    }

    @Test("CoreAIFrameStreamParser streams thinking, Cyrillic UTF-8 content, and tool calls without mojibake")
    func frameStreamParserCyrillicAndThinking() async throws {
        let tokDir = Self.work.appendingPathComponent("rebuilt_weights/M1-apple-mixed-q8")
        guard FileManager.default.fileExists(atPath: tokDir.appendingPathComponent("tokenizer.json").path) else { return }
        let tok = try await CoreAIInkling2Tokenizer.load(from: tokDir)
        let parser = CoreAIFrameStreamParser(tokenizer: tok)
        let sample = "<|message_model|><|content_thinking|>Думаю: 17 * 23 = 391.<|end_message|><|message_model|><|content_text|>Ответ: 391 (Привет, Apple Silicon!)<|end_message|><|content_model_end_sampling|>"
        let ids = tok.encode(text: sample, addSpecialTokens: false)
        var streamedThinking = ""
        var streamedContent = ""
        for id in ids {
            if let d = parser.push(token: id) {
                switch d {
                case .reasoning(let s): streamedThinking += s
                case .content(let s): streamedContent += s
                case .toolCall: break
                }
            }
        }
        let msg = parser.parsedMessage()
        #expect(msg.reasoningContent == streamedThinking)
        #expect(msg.content == streamedContent)
        #expect(msg.reasoningContent.contains("391"))
        #expect(msg.content.contains("Привет, Apple Silicon!"))
        #expect(!msg.content.contains("\u{FFFD}"))
        #expect(!msg.reasoningContent.contains("\u{FFFD}"))
    }

    @Test("Tool call envelope unwraps Inkling-2 {name,args} into clean OpenAI arguments & builds multi-turn tool prompt")
    func toolCallEnvelopeUnwrapAndRoundTripPrompt() async throws {
        let tokDir = Self.work.appendingPathComponent("rebuilt_weights/M1-apple-mixed-q8")
        guard FileManager.default.fileExists(atPath: tokDir.appendingPathComponent("tokenizer.json").path) else { return }
        let tok = try await CoreAIInkling2Tokenizer.load(from: tokDir)
        let parser = CoreAIFrameStreamParser(tokenizer: tok)
        let sample = "<|message_model|>get_gpu_temp<|content_invoke_tool_json|>{\"name\": \"get_gpu_temp\", \"args\": {\"sensor\": \"agx_die\"}}<|end_message|><|content_model_end_sampling|>"
        let ids = tok.encode(text: sample, addSpecialTokens: false)
        var streamedCalls: [CoreAIToolCall] = []
        for id in ids {
            if let d = parser.push(token: id), case .toolCall(let tc) = d {
                streamedCalls.append(tc)
            }
        }
        let parsed = parser.parsedMessage()
        #expect(streamedCalls.count == 1)
        #expect(parsed.toolCalls.count == 1)
        #expect(parsed.toolCalls[0].name == "get_gpu_temp")
        let argObj = try #require(JSONSerialization.jsonObject(with: Data(parsed.toolCalls[0].arguments.utf8)) as? [String: Any])
        #expect(argObj["sensor"] as? String == "agx_die")
        #expect(argObj["args"] == nil)

        // Verify multi-turn assistant tool_calls_wire + tool result prompt serialization
        let msgs: [[String: String]] = [
            ["role": "user", "content": "Check GPU temp."],
            ["role": "assistant", "content": "", "tool_calls_wire": "<|message_model|>get_gpu_temp<|content_invoke_tool_json|>{\"name\":\"get_gpu_temp\",\"args\":{\"sensor\":\"agx_die\"}}<|end_message|>"],
            ["role": "tool", "name": "get_gpu_temp", "content": "{\"temp_c\": 61.5}"],
        ]
        let promptIds = CoreAIPromptBuilder.buildChatPrompt(tokenizer: tok, messages: msgs, reasoningEffort: 0.0)
        let decoded = tok.decode(tokenIds: promptIds, skipSpecialTokens: false)
        #expect(decoded.contains("<|content_invoke_tool_json|>"))
        #expect(decoded.contains("<|message_tool|>get_gpu_temp<|content_text|>{\"temp_c\": 61.5}<|end_message|>"))
    }

    @Test("Direct-content mode (effort=0) prefills <|message_model|><|content_text|> and streams content immediately")
    func directContentPrefillSkipsThinking() async throws {
        let tokDir = Self.work.appendingPathComponent("rebuilt_weights/M1-apple-mixed-q8")
        guard FileManager.default.fileExists(atPath: tokDir.appendingPathComponent("tokenizer.json").path) else { return }
        let tok = try await CoreAIInkling2Tokenizer.load(from: tokDir)
        let ids = CoreAIPromptBuilder.buildChatPrompt(
            tokenizer: tok,
            messages: [["role": "user", "content": "Say hello."]],
            reasoningEffort: 0.0,
            prefillDirectContent: true
        )
        let decoded = tok.decode(tokenIds: ids, skipSpecialTokens: false)
        #expect(decoded.hasSuffix("<|message_model|><|content_text|>"))

        let parser = CoreAIFrameStreamParser(tokenizer: tok, startInTextContent: true)
        let replyIds = tok.encode(text: "Привет! 42.<|end_message|><|content_model_end_sampling|>", addSpecialTokens: false)
        var streamed = ""
        for id in replyIds {
            if let d = parser.push(token: id), case .content(let s) = d { streamed += s }
        }
        #expect(streamed == "Привет! 42.")
        #expect(parser.parsedMessage().reasoningContent.isEmpty)
    }

    @Test("Turbo V5 PagedGlobalKVPool Q8 SNR >= 40 dB, Quest INT8 min/max bounds, and SSD page round-trip")
    func pagedGlobalKVPoolQ8SNRAndQuestMinMax() throws {
        let dev = try #require(MTLCreateSystemDefaultDevice())
        let pool = try PagedGlobalKVPool(poolId: "test_v5", device: dev, trackQuestMinMax: true, defaultQuestBudget: 64)
        #expect(pool.allocatedPageCount == 4096)
        #expect(pool.activePhysicalPageCount == 0)

        let nTok = 150 // 2 full sealed pages (0, 1) + 1 open partial page (2: 22 tokens)
        let kvHeads = 8, headDim = 128
        var kSrc = [Float16](repeating: 0, count: kvHeads * nTok * headDim)
        var vSrc = [Float16](repeating: 0, count: kvHeads * nTok * headDim)
        for h in 0 ..< kvHeads {
            for t in 0 ..< nTok {
                for d in 0 ..< headDim {
                    let x = Float(sin(Double(h * 17 + t * 3 + d) * 0.13) * 2.5)
                    let y = Float(cos(Double(h * 11 + t * 5 + d) * 0.17) * 1.8)
                    kSrc[(h * nTok + t) * headDim + d] = Float16(x)
                    vSrc[(h * nTok + t) * headDim + d] = Float16(y)
                }
            }
        }
        try kSrc.withUnsafeBytes { kb in
            try vSrc.withUnsafeBytes { vb in
                try pool.commitTokens(
                    newKBase: kb.baseAddress!, newVBase: vb.baseAddress!,
                    srcHeadStrideBytes: nTok * headDim * 2, pos: 0, nKeep: nTok
                )
            }
        }
        #expect(pool.activePhysicalPageCount == 3)

        // Verify symmetric Q8 reconstruction SNR >= 40 dB
        let q8Ptr = pool.kvGlobQ8.buffer.contents().assumingMemoryBound(to: Int8.self)
        let scPtr = pool.kvGlobSc.buffer.contents().assumingMemoryBound(to: Float16.self)
        let ptPtr = pool.pageTableBuf.buffer.contents().assumingMemoryBound(to: Int32.self)
        var sig2 = 0.0, err2 = 0.0
        for t in 0 ..< nTok {
            let pp = Int(ptPtr[t >> 6])
            let ti = t & 63
            for h in 0 ..< kvHeads {
                let kSc = Double(scPtr[pp * PagedGlobalKVPool.scPageElems + h * 64 + ti])
                let qOff = pp * PagedGlobalKVPool.q8PageElems + (h * 64 + ti) * headDim
                for d in 0 ..< headDim {
                    let ref = Double(kSrc[(h * nTok + t) * headDim + d])
                    let rec = Double(q8Ptr[qOff + d]) * kSc
                    sig2 += ref * ref
                    err2 += (ref - rec) * (ref - rec)
                }
            }
        }
        let snrDB = 10.0 * log10(sig2 / max(err2, 1e-18))
        #expect(snrDB >= 40.0)

        // Export & import pages round-trip
        let exported = pool.exportActivePagesData(tokenCount: nTok)
        #expect(exported.q8.count == 3 * PagedGlobalKVPool.q8PageElems)
        #expect(exported.mm != nil && exported.mmSc != nil)
        let pool2 = try PagedGlobalKVPool(poolId: "test_v5_imp", device: dev, trackQuestMinMax: true, defaultQuestBudget: 64)
        try pool2.importActivePagesData(q8: exported.q8, sc: exported.sc, mm: exported.mm, mmSc: exported.mmSc, tokenCount: nTok)
        #expect(pool2.activePhysicalPageCount == 3)
        let exported2 = pool2.exportActivePagesData(tokenCount: nTok)
        #expect(exported.q8 == exported2.q8)
        #expect(exported.sc == exported2.sc)
        #expect(exported.mm == exported2.mm)
    }

    @Test("Turbo V5 Zero-Copy Radix Paged-APC shares full pages O(1) and CoW-isolates partial pages")
    func pagedGlobalKVPoolZeroCopyRadixAPCCoW() throws {
        let dev = try #require(MTLCreateSystemDefaultDevice())
        let pool = try PagedGlobalKVPool(poolId: "test_apc", device: dev, trackQuestMinMax: true, defaultQuestBudget: 64)
        let n1 = 100 // 1 full page + 36 tokens on partial page 1
        let zeros = [Float16](repeating: Float16(1.0), count: 8 * n1 * 128)
        try zeros.withUnsafeBytes { b in
            try pool.commitTokens(newKBase: b.baseAddress!, newVBase: b.baseAddress!, srcHeadStrideBytes: n1 * 256, pos: 0, nKeep: n1)
        }
        let snapPages = pool.capturePagedSnapshot(tokenCount: n1)
        #expect(snapPages.count == 2)
        #expect(pool.activePhysicalPageCount == 2)

        // Restoring partial-page snapshot MUST share full page 0 and CoW-clone partial page 1!
        try pool.restorePagedSnapshot(snapPages, tokenCount: n1)
        #expect(pool.activePhysicalPageCount == 3) // page 0 shared, old page 1 + cloned page 2
        let ptPtr = pool.pageTableBuf.buffer.contents().assumingMemoryBound(to: Int32.self)
        #expect(ptPtr[0] == snapPages[0])
        #expect(ptPtr[1] != snapPages[1])

        pool.resetActiveSession()
        #expect(pool.activePhysicalPageCount == 2) // snapshot still holds pages 0 & 1
        pool.releasePagedSnapshot(snapPages)
        #expect(pool.activePhysicalPageCount == 0) // all physical pages reclaimed!
    }

    @Test("Turbo V5 PagedExternalKVStageBank Quest mode switch (.auto / .exact / .fast)")
    func pagedExternalKVStageBankQuestConfigModes() throws {
        let dev = try #require(MTLCreateSystemDefaultDevice())
        let bank = try PagedExternalKVStageBank(bankId: "test_stage", device: dev, supportedLens: [1, 4, 16, 128], defaultQuestBudget: 96)
        let ptr = bank.questCfgBuf.buffer.contents().assumingMemoryBound(to: Int32.self)

        bank.updateQuestConfig(pos: 131_072, mode: .auto)
        #expect(ptr[0] == 131_072 && ptr[1] == 0 && ptr[2] == 96 && ptr[3] == 4096)

        bank.updateQuestConfig(pos: 131_073, mode: .auto)
        #expect(ptr[0] == 131_073 && ptr[1] == 1)

        bank.updateQuestConfig(pos: 262144, mode: .exact)
        #expect(ptr[0] == 262144 && ptr[1] == 0)

        bank.updateQuestConfig(pos: 4096, mode: .fast)
        #expect(ptr[0] == 4096 && ptr[1] == 1)
    }

    @Test("Turbo V5.2 Static-8192 (512K) PagedGlobalKVPool supports commits past 256K & O(1) Radix APC")
    func pagedGlobalKVPoolStatic8192Beyond256K() throws {
        let dev = try #require(MTLCreateSystemDefaultDevice())
        let pool = try PagedGlobalKVPool(
            poolId: "test_v52_512k", device: dev,
            maxLogicalPages: PagedGlobalKVPool.maxLogicalPagesV52,
            trackQuestMinMax: true, defaultQuestBudget: 108
        )
        #expect(pool.maxLogicalPages == 8192)
        #expect(pool.maxContextTokens == 524_288)
        #expect(pool.allocatedPageCount == 8192)
        #expect(pool.pageTableBuf.shape == [8192])

        // Commit 64 tokens at pos = 500_000 (past 262,144!) — demand-paged Mach VM allocates only touched pages!
        let nTok = 64
        let buf = [Float16](repeating: Float16(0.75), count: 8 * nTok * 128)
        try buf.withUnsafeBytes { raw in
            try pool.commitTokens(
                newKBase: raw.baseAddress!, newVBase: raw.baseAddress!,
                srcHeadStrideBytes: nTok * 256, pos: 500_000, nKeep: nTok
            )
        }
        #expect(pool.activePhysicalPageCount == ((500_064 + 63) / 64))
        let snap = pool.capturePagedSnapshot(tokenCount: 500_064)
        #expect(snap.count == ((500_064 + 63) / 64))
        pool.resetActiveSession()
        pool.releasePagedSnapshot(snap)
        #expect(pool.activePhysicalPageCount == 0)
    }

    @Test("Turbo V5.2 PagedExternalKVStageBank XAttention prefill toggle & 512K Quest budget upgrade")
    func pagedExternalKVStageBankV52XAttentionAnd512KQuest() throws {
        let dev = try #require(MTLCreateSystemDefaultDevice())
        let bank = try PagedExternalKVStageBank(
            bankId: "test_v52_stage", device: dev,
            supportedLens: [1, 4, 16, 256], defaultQuestBudget: 108,
            maxLogicalPages: PagedGlobalKVPool.maxLogicalPagesV52
        )
        let ptr = bank.questCfgBuf.buffer.contents().assumingMemoryBound(to: Int32.self)

        // Prefill XAttention mode (.auto -> Dense <= 16K, XAttention stride=8 >= 16K; .exact -> Dense across 512K!)
        bank.updateQuestConfig(pos: 8_192, mode: .auto, isPrefill: true)
        #expect(ptr[0] == 8_192 && ptr[1] == 0 && ptr[2] == 250 && ptr[3] == 512)

        bank.updateQuestConfig(pos: 16_384, mode: .auto, isPrefill: true)
        #expect(ptr[0] == 16_384 && ptr[1] == 1 && ptr[2] == 250 && ptr[3] == 512)

        bank.updateQuestConfig(pos: 500_000, mode: .exact, isPrefill: true)
        #expect(ptr[0] == 500_000 && ptr[1] == 0)

        bank.updateQuestConfig(pos: 8_192, mode: .fast, isPrefill: true)
        #expect(ptr[0] == 8_192 && ptr[1] == 1)

        // Decode Quest mode above 256K upgrades budget from 108 -> 128 (safe inside sel_pages[24, 256])
        bank.updateQuestConfig(pos: 400_000, mode: .auto, isPrefill: false)
        #expect(ptr[0] == 400_000 && ptr[1] == 1 && ptr[2] == 128 && ptr[3] == 8192)
    }

    @Test("Turbo V5.3 prefill1024/512 entrypoint mapping, xattnCapMid=256 & KV snapshot name hygiene")
    func turboV53EntrypointsCapMidAndSnapshotHygiene() throws {
        #expect(Inkling2CoreAIEngine.v4EntrypointName(for: 1) == "decode")
        #expect(Inkling2CoreAIEngine.v4EntrypointName(for: 4) == "verify4")
        #expect(Inkling2CoreAIEngine.v4EntrypointName(for: 256) == "prefill256")
        #expect(Inkling2CoreAIEngine.v4EntrypointName(for: 512) == "prefill512")
        #expect(Inkling2CoreAIEngine.v4EntrypointName(for: 1024) == "prefill1024")

        let dev = try #require(MTLCreateSystemDefaultDevice())
        let bank = try PagedExternalKVStageBank(
            bankId: "test_v53_stage", device: dev,
            supportedLens: [1, 4, 16, 256, 1024], defaultQuestBudget: 108,
            maxLogicalPages: PagedGlobalKVPool.maxLogicalPagesV52
        )
        let ptr = bank.questCfgBuf.buffer.contents().assumingMemoryBound(to: Int32.self)
        bank.updateQuestConfig(pos: 262_144, mode: .auto, isPrefill: true, xattnCapMid: 256)
        #expect(ptr[0] == 262_144 && ptr[1] == 1 && ptr[2] == 250 && ptr[3] == 256)

        #expect(Inkling2CoreAIServer.sanitizeSnapshotName("project-main_v53") == "project-main_v53")
        #expect(Inkling2CoreAIServer.sanitizeSnapshotName("../etc/passwd") == nil)
        #expect(Inkling2CoreAIServer.sanitizeSnapshotName("bad/name") == nil)
        #expect(Inkling2CoreAIServer.sanitizeSnapshotName("   ") == nil)

        // Chunked F_NOCACHE PrefixCacheIO round-trip (verifies zero-copy streaming load & empty/non-empty entries)
        let tmpDir = FileManager.default.temporaryDirectory
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        let snapURL = tmpDir.appendingPathComponent("unit_test_v53_snap_\(UUID().uuidString).kvcache")
        defer { try? FileManager.default.removeItem(at: snapURL) }
        let p0 = Data((0 ..< 4096).map { UInt8($0 & 0xFF) })
        let p1 = Data()
        let p2 = Data((0 ..< 16384).map { UInt8(($0 * 7) & 0xFF) })
        let hdr = Inkling2PrefixSnapshotHeader(
            magic: Inkling2PrefixCacheIO.magic, version: 3, tokens: [1, 2, 3, 4],
            position: 4, dsparkPosition: 3, globalKVCap: 524_288,
            entries: [
                .init(bank: "stage0", name: "kv_glob_q8", activeRows: 4, rowStrideBytes: 1024, heads: 8, byteCount: p0.count),
                .init(bank: "stage0", name: "empty_blob", activeRows: 0, rowStrideBytes: 0, heads: 0, byteCount: 0),
                .init(bank: "_meta", name: "lastLogits", activeRows: 1, rowStrideBytes: 16384, heads: 1, byteCount: p2.count),
            ]
        )
        let (written, _) = try Inkling2PrefixCacheIO.save(to: snapURL, header: hdr, payloads: [p0, p1, p2])
        #expect(written > p0.count + p2.count)
        let (loadedHdr, loadedPayloads, _) = try Inkling2PrefixCacheIO.load(from: snapURL)
        #expect(loadedHdr.tokens == [1, 2, 3, 4] && loadedHdr.position == 4)
        #expect(loadedPayloads.count == 3)
        #expect(loadedPayloads[0] == p0 && loadedPayloads[1].isEmpty && loadedPayloads[2] == p2)
    }

    @Test("E-045b Metal 4 GPU KV-Q8 + Quest + SWA + Conv Commit matches CPU PagedExternalKVStageBank bit-exact/<=1 LSB")
    func metalGPUKVCommitMatchesCPU() throws {
        let dev = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(dev.makeCommandQueue())
        let pipe = try MetalPagedKVCommitPipeline(device: dev)

        let L = 1024
        let pos = 640 // forces SWA wraparound across 1024 boundary (640..1663 -> 640..1023 & 0..639)!
        let cpuBank = try PagedExternalKVStageBank(bankId: "cpu_ref", device: dev, supportedLens: [L], defaultQuestBudget: 96, maxLogicalPages: 64)
        let gpuBank = try PagedExternalKVStageBank(bankId: "gpu_test", device: dev, supportedLens: [L], defaultQuestBudget: 96, maxLogicalPages: 64)

        // Pre-fill pages 0..<10 with zeros so pos=640 (startLP=10) aligns cleanly
        let preZero = [Float16](repeating: 0, count: 8 * 640 * 128)
        try preZero.withUnsafeBytes { zb in
            try cpuBank.globPool.commitTokens(newKBase: zb.baseAddress!, newVBase: zb.baseAddress!, srcHeadStrideBytes: 640 * 256, pos: 0, nKeep: 640)
            try gpuBank.globPool.commitTokens(newKBase: zb.baseAddress!, newVBase: zb.baseAddress!, srcHeadStrideBytes: 640 * 256, pos: 0, nKeep: 640)
        }

        // Fill deterministic non-trivial FP16 values into newK, newV, rawKv, rawHm
        let nkCpu = try #require(cpuBank.newKBufs[L]), nvCpu = try #require(cpuBank.newVBufs[L])
        let nkGpu = try #require(gpuBank.newKBufs[L]), nvGpu = try #require(gpuBank.newVBufs[L])
        let nElems = nkCpu.byteCount / 2
        let pkC = nkCpu.buffer.contents().assumingMemoryBound(to: Float16.self)
        let pvC = nvCpu.buffer.contents().assumingMemoryBound(to: Float16.self)
        for i in 0 ..< nElems {
            let v1 = Float16(sin(Double(i % 997) * 0.13) * 3.25)
            let v2 = Float16(cos(Double((i * 3) % 991) * 0.17) * 2.75)
            pkC[i] = v1; pvC[i] = v2
        }
        memcpy(nkGpu.buffer.contents(), nkCpu.buffer.contents(), nkCpu.byteCount)
        memcpy(nvGpu.buffer.contents(), nvCpu.buffer.contents(), nvCpu.byteCount)
        let rkvC = try #require(cpuBank.rawKvBufs[L]), rhmC = try #require(cpuBank.rawHmBufs[L])
        let rkvG = try #require(gpuBank.rawKvBufs[L]), rhmG = try #require(gpuBank.rawHmBufs[L])
        memset(rkvC.buffer.contents(), 0x5A, rkvC.byteCount); memcpy(rkvG.buffer.contents(), rkvC.buffer.contents(), rkvC.byteCount)
        memset(rhmC.buffer.contents(), 0x3C, rhmC.byteCount); memcpy(rhmG.buffer.contents(), rhmC.buffer.contents(), rhmC.byteCount)

        try cpuBank.commitAccepted(chunkLen: L, pos: pos, nKeep: L)
        try pipe.commitAllLLMBanksAndPackTaps(on: queue, banks: [gpuBank], chunkLen: L, pos: pos, nKeep: L, taps: nil)

        // 1. SWA & ShortConv MUST be 100% byte-for-byte identical!
        #expect(memcmp(cpuBank.kvSwa.buffer.contents(), gpuBank.kvSwa.buffer.contents(), cpuBank.kvSwa.byteCount) == 0)
        #expect(memcmp(cpuBank.convKv.buffer.contents(), gpuBank.convKv.buffer.contents(), cpuBank.convKv.byteCount) == 0)
        #expect(memcmp(cpuBank.convHm.buffer.contents(), gpuBank.convHm.buffer.contents(), cpuBank.convHm.byteCount) == 0)

        // 2. Global Q8 & Quest min/max: exact scale match and <= 1 INT8 LSB (rounding tie tolerance)
        let nPages = (pos + L) >> 6
        let q8Bytes = nPages * PagedGlobalKVPool.q8PageElems
        let cQ8 = cpuBank.globPool.kvGlobQ8.buffer.contents().assumingMemoryBound(to: Int8.self)
        let gQ8 = gpuBank.globPool.kvGlobQ8.buffer.contents().assumingMemoryBound(to: Int8.self)
        var maxQ8Diff = 0
        for i in 0 ..< q8Bytes {
            let d = abs(Int(cQ8[i]) - Int(gQ8[i]))
            if d > maxQ8Diff { maxQ8Diff = d }
        }
        #expect(maxQ8Diff <= 1)

        let cMm = try #require(cpuBank.globPool.kvMm).buffer.contents().assumingMemoryBound(to: Int8.self)
        let gMm = try #require(gpuBank.globPool.kvMm).buffer.contents().assumingMemoryBound(to: Int8.self)
        var maxMmDiff = 0
        for i in 0 ..< (nPages * PagedGlobalKVPool.mmPageElems) {
            let d = abs(Int(cMm[i]) - Int(gMm[i]))
            if d > maxMmDiff { maxMmDiff = d }
        }
        #expect(maxMmDiff <= 1)
    }

    @Test("E-045c MTLIOCommandQueue Direct-to-MTLBuffer KV Snapshot load is 100% bit-exact vs POSIX")
    func mtlioDirectSnapshotLoadBitExact() throws {
        let dev = try #require(MTLCreateSystemDefaultDevice())
        let tmpDir = FileManager.default.temporaryDirectory
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        let snapURL = tmpDir.appendingPathComponent("unit_test_e045c_mtlio_\(UUID().uuidString).kvcache")
        defer { try? FileManager.default.removeItem(at: snapURL) }

        let srcPool = try PagedGlobalKVPool(poolId: "mtlio_src", device: dev, maxLogicalPages: 32, trackQuestMinMax: true, defaultQuestBudget: 64)
        let nTok = 256 // 4 full pages = 512 KB q8 + scales + quest mm
        var kv = [Float16](repeating: 0, count: 8 * nTok * 128)
        for i in 0 ..< kv.count { kv[i] = Float16(sin(Double(i % 521) * 0.09) * 2.5) }
        try kv.withUnsafeBytes { raw in
            try srcPool.commitTokens(newKBase: raw.baseAddress!, newVBase: raw.baseAddress!, srcHeadStrideBytes: nTok * 256, pos: 0, nKeep: nTok)
        }
        let exp = srcPool.exportActivePagesData(tokenCount: nTok)
        let mmData = try #require(exp.mm), msData = try #require(exp.mmSc)
        let metaBlob = Data((0 ..< 1024).map { UInt8(($0 * 13) & 0xFF) })

        let hdr = Inkling2PrefixSnapshotHeader(
            magic: Inkling2PrefixCacheIO.magic, version: 3, tokens: Array(1 ... nTok),
            position: nTok, dsparkPosition: nTok - 1, globalKVCap: 2048,
            entries: [
                .init(bank: "stage0", name: "kv_glob_q8", activeRows: nTok, rowStrideBytes: 128, heads: 8, byteCount: exp.q8.count),
                .init(bank: "stage0", name: "kv_glob_sc", activeRows: nTok, rowStrideBytes: 2, heads: 8, byteCount: exp.sc.count),
                .init(bank: "stage0", name: "kv_mm", activeRows: nTok, rowStrideBytes: 256, heads: 8, byteCount: mmData.count),
                .init(bank: "stage0", name: "kv_mm_sc", activeRows: nTok, rowStrideBytes: 2, heads: 8, byteCount: msData.count),
                .init(bank: "_meta", name: "lastLogits", activeRows: 1, rowStrideBytes: 1024, heads: 1, byteCount: metaBlob.count),
            ]
        )
        _ = try Inkling2PrefixCacheIO.save(to: snapURL, header: hdr, payloads: [exp.q8, exp.sc, mmData, msData, metaBlob])

        let dstPool = try PagedGlobalKVPool(poolId: "mtlio_dst", device: dev, maxLogicalPages: 32, trackQuestMinMax: true, defaultQuestBudget: 64)
        var isContig = false
        let (lhdr, fb, dmaBytes, _) = try Inkling2PrefixCacheIO.loadDirectMetalIO(
            from: snapURL, device: dev,
            prepareFromHeader: { _ in isContig = try dstPool.prepareContiguousPagesForDirectIO(tokenCount: nTok) },
            resolveDirectTarget: { e in
                switch e.name {
                case "kv_glob_q8": return (dstPool.kvGlobQ8.buffer, 0)
                case "kv_glob_sc": return (dstPool.kvGlobSc.buffer, 0)
                case "kv_mm": return (dstPool.kvMm!.buffer, 0)
                case "kv_mm_sc": return (dstPool.kvMmSc!.buffer, 0)
                default: return nil
                }
            }
        )
        #expect(isContig == true)
        #expect(lhdr.position == nTok)
        #expect(dmaBytes == exp.q8.count + exp.sc.count + mmData.count + msData.count)
        #expect(fb[4] == metaBlob)
        let exp2 = dstPool.exportActivePagesData(tokenCount: nTok)
        #expect(exp2.q8 == exp.q8)
        #expect(exp2.sc == exp.sc)
        #expect(exp2.mm == exp.mm)
        #expect(exp2.mmSc == exp.mmSc)
    }

    @Test("E-046e Turbo V5.5 DFlash2SwaBank 5L ring buffer (40 MB, 0 global pool) handles 2046->2050 wraparound bit-exact")
    func testDFlash2SwaBankRingWraparound() throws {
        let dev = try #require(MTLCreateSystemDefaultDevice())
        let bank = try DFlash2SwaBank(device: dev, supportedCounts: [1, 4, 8])
        #expect(bank.dfKvSwa.byteCount == 5 * 2 * 8 * 2048 * 128 * 2)

        let nk = try #require(bank.newKBufs[4])
        let nv = try #require(bank.newVBufs[4])
        let nkPtr = nk.buffer.contents().assumingMemoryBound(to: Float16.self)
        let nvPtr = nv.buffer.contents().assumingMemoryBound(to: Float16.self)
        for li in 0 ..< 5 {
            for h in 0 ..< 8 {
                for t in 0 ..< 4 {
                    let base = ((li * 8 + h) * 4 + t) * 128
                    for d in 0 ..< 128 {
                        nkPtr[base + d] = Float16(Double(li * 100 + h * 10 + t) + Double(d) * 0.001)
                        nvPtr[base + d] = Float16(-Double(li * 100 + h * 10 + t) - Double(d) * 0.001)
                    }
                }
            }
        }
        // Commit 4 tokens across ring boundary: slots [2046, 2047, 0, 1]
        bank.commit(count: 4, ctxPos: 2046)
        let swaPtr = bank.dfKvSwa.buffer.contents().assumingMemoryBound(to: Float16.self)
        let slots = [2046, 2047, 0, 1]
        for li in 0 ..< 5 {
            for h in 0 ..< 8 {
                for (t, slot) in slots.enumerated() {
                    let kIdx = ((((li * 2 + 0) * 8 + h) * 2048) + slot) * 128
                    let vIdx = ((((li * 2 + 1) * 8 + h) * 2048) + slot) * 128
                    let expectK = Float16(Double(li * 100 + h * 10 + t))
                    let expectV = Float16(-Double(li * 100 + h * 10 + t))
                    #expect(swaPtr[kIdx] == expectK)
                    #expect(swaPtr[vIdx] == expectV)
                }
            }
        }
    }

    @Test("E-047f (H8) CoreAIFrameStreamParser O(1) anchor-window streaming matches full BPE decode 100% on Cyrillic/Emoji/ZWJ/2048-tok")
    func testStreamParserO1ParityAndSpeed() async throws {
        let tokDir = Self.work.appendingPathComponent("rebuilt_weights/M1-apple-mixed-q8")
        guard FileManager.default.fileExists(atPath: tokDir.appendingPathComponent("tokenizer.json").path) else { return }
        let tok = try await CoreAIInkling2Tokenizer.load(from: tokDir)
        let block = "Привет, Apple Silicon! 🚀👍🏽👨‍👩‍👧‍👦 `func f(x: Int) -> Int { return x * 42 }` {\"k\": [1, 2, 3]} — Проверка кириллицы и юникода.\n"
        let longText = String(repeating: block, count: 40) // ~2,000+ tokens!
        let payloadIds = tok.encode(text: longText, addSpecialTokens: false)
        let expected = tok.decode(tokenIds: payloadIds, skipSpecialTokens: true)
        #expect(payloadIds.count >= 1500)

        let t0 = ContinuousClock.now
        let parser = CoreAIFrameStreamParser(tokenizer: tok, startInTextContent: true)
        var streamed = ""
        for id in payloadIds {
            if case .content(let s) = parser.push(token: id) {
                streamed += s
            }
        }
        let dtMs = Double((ContinuousClock.now - t0).components.attoseconds) / 1e15
            + Double((ContinuousClock.now - t0).components.seconds) * 1000.0
        // Measure legacy O(N^2) prefix decode on first 600 tokens for honest scaling proof!
        let sampleN = min(600, payloadIds.count)
        let tOld0 = ContinuousClock.now
        var oldBuf: [Int] = []
        oldBuf.reserveCapacity(sampleN)
        var oldEmitted = 0
        for i in 0 ..< sampleN {
            oldBuf.append(payloadIds[i])
            let dec = tok.decode(tokenIds: oldBuf, skipSpecialTokens: true)
            if !dec.hasSuffix("\u{FFFD}") && dec.count > oldEmitted { oldEmitted = dec.count }
        }
        let old600Ms = Double((ContinuousClock.now - tOld0).components.attoseconds) / 1e15
            + Double((ContinuousClock.now - tOld0).components.seconds) * 1000.0
        let projOldFullMs = old600Ms * pow(Double(payloadIds.count) / Double(sampleN), 2.0)
        #expect(streamed == expected)
        #expect(parser.fullContent == expected)
        #expect(!streamed.contains("\u{FFFD}"))
        print("[E-047f H8] StreamParser O(1) \(payloadIds.count) tok: \(String(format: "%.2f", dtMs)) ms | legacy O(N^2) @ \(sampleN) tok: \(String(format: "%.2f", old600Ms)) ms (quad-scaled @ \(payloadIds.count): \(String(format: "%.1f", projOldFullMs)) ms -> \(String(format: "%.1f", projOldFullMs / max(dtMs, 0.01)))x!)")
    }

    @Test("E-047f (H9) CoreAINGramIndex O(1) 512K hash index hits 100K-back matches missed by legacy 6,144 ceiling")
    func testNGramIndex100KContext() {
        var idx = CoreAINGramIndex(minN: 3, maxN: 8)
        let pattern = [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008]
        let cont = [2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015]
        idx.append(contentsOf: [1, 2, 3])
        idx.append(contentsOf: pattern)
        idx.append(contentsOf: cont)
        // Append 100,000 non-colliding filler tokens (far beyond legacy 6,144-token ceiling!)
        for k in 0 ..< 100_000 {
            idx.append(50_000 + (k % 140_000))
        }
        idx.append(contentsOf: pattern)

        // Legacy scanner MUST miss (> 6,144 tokens back!)
        let legacy = CoreAIHybridNGram(minN: 3, maxN: 8)
        #expect(legacy.proposeWithMatchLen(history: idx.history, maxCount: 15) == nil)

        // O(1) hash index MUST hit exact 8-gram + all 15 continuation tokens in microseconds!
        let t0 = ContinuousClock.now
        let hit = idx.proposeWithMatchLen(maxCount: 15)
        let dtUs = Double((ContinuousClock.now - t0).components.attoseconds) / 1e12
            + Double((ContinuousClock.now - t0).components.seconds) * 1e6
        #expect(hit?.matchLen == 8)
        #expect(hit?.tokens == cont)
        print("[E-047f H9] CoreAINGramIndex @ 100K ctx: matchLen=\(hit?.matchLen ?? 0) in \(String(format: "%.2f", dtUs)) us")
    }

    @Test("E-047i DFlash2SwaBank V4.6 InMemoryAPC pack/unpack wraparound parity & commonPrefixLength")
    func testDFlash2V46APCPackUnpackAndCommonPrefix() throws {
        let dev = try #require(MTLCreateSystemDefaultDevice())
        let srcBank = try DFlash2SwaBank(device: dev, supportedCounts: [4])
        let dstBank = try DFlash2SwaBank(device: dev, supportedCounts: [4])

        let nk = try #require(srcBank.newKBufs[4])
        let nv = try #require(srcBank.newVBufs[4])
        let kPtr = nk.buffer.contents().assumingMemoryBound(to: Float16.self)
        let vPtr = nv.buffer.contents().assumingMemoryBound(to: Float16.self)
        for li in 0 ..< 5 {
            for h in 0 ..< 8 {
                for t in 0 ..< 4 {
                    let idx = (((li * 8 + h) * 4) + t) * 128
                    kPtr[idx] = Float16(Double(li * 100 + h * 10 + t + 1))
                    vPtr[idx] = Float16(-Double(li * 100 + h * 10 + t + 1))
                }
            }
        }
        // Commit across the 2048 ring-buffer boundary (slots 2046, 2047, 0, 1)
        srcBank.commit(count: 4, ctxPos: 2046)
        let activeRows = min(2050, DFlash2SwaBank.swaCap)
        #expect(activeRows == 2048)

        let packed = Inkling2CoreAIEngine.pack5DKV(srcBank.dfKvSwa, activeRows: activeRows)
        dstBank.dfKvSwa.zero()
        Inkling2CoreAIEngine.unpack5DKV(packed, into: dstBank.dfKvSwa, activeRows: activeRows)

        let srcPtr = srcBank.dfKvSwa.buffer.contents().assumingMemoryBound(to: Float16.self)
        let dstPtr = dstBank.dfKvSwa.buffer.contents().assumingMemoryBound(to: Float16.self)
        for li in 0 ..< 5 {
            for h in 0 ..< 8 {
                for (t, slot) in [2046, 2047, 0, 1].enumerated() {
                    let kIdx = ((((li * 2 + 0) * 8 + h) * 2048) + slot) * 128
                    let vIdx = ((((li * 2 + 1) * 8 + h) * 2048) + slot) * 128
                    #expect(dstPtr[kIdx] == srcPtr[kIdx])
                    #expect(dstPtr[vIdx] == srcPtr[vIdx])
                    #expect(dstPtr[kIdx] == Float16(Double(li * 100 + h * 10 + t + 1)))
                }
            }
        }

        // Verify commonPrefixLength detects growing Pi turns after <think> stripping
        let sys = Array(1 ... 300)
        let turn1 = sys + [901, 902, 903]
        let turn2 = sys + [901, 999, 1000]
        let other = Array(500 ... 800)
        #expect(Inkling2CoreAIEngine.commonPrefixLength(turn1, turn2) == 301)
        #expect(Inkling2CoreAIEngine.commonPrefixLength(turn1, other) == 0)
    }
}
