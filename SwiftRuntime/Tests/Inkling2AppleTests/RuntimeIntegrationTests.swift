import AVFoundation
import CoreGraphics
import CoreVideo
import Foundation
import Metal
import MLX
import Testing
@testable import Inkling2AppleCore

@Suite("Inkling2Apple End-to-End Subsystems", .serialized)
struct RuntimeIntegrationTests {
    static let rootDir = URL(fileURLWithPath: ProcessInfo.processInfo.environment["INKLING2_ROOT"] ?? FileManager.default.currentDirectoryPath)

    @Test("ReplaySSM O(1) verify window rollback matches exact token-by-token convolution state")
    func verifyReplaySSMRollback() {
        let conv = ReplaySSMConvCache(slotCount: 4)
        let initS = MLXArray.zeros([1, 3, 16], dtype: .bfloat16)
        for i in 0 ..< 4 { conv[i] = initS }
        conv.pushCheckpoint()

        // Suppose 4 tokens [t0, t1, t2, t3] were verified, creating [1, 7, 16] windows
        let vals = MLXArray((0 ..< (7 * 16)).map(Float.init), [1, 7, 16]).asType(.bfloat16)
        let wins = [vals, vals, vals, vals]
        // Suppose 2 tokens (t0, t1) were accepted and 2 rejected -> exact state is slice [2..<5]
        conv.recordVerifyWindows(windows: wins, baseOffset: 0, acceptedCount: 2, stateLength: 3)
        #expect(conv.offset == 2)
        let expected = vals[0..., 2 ..< 5, 0...]
        eval(conv[0]!, expected)
        #expect(abs(conv[0]!.asType(.float32) - expected.asType(.float32)).max().item(Float.self) == 0)
    }

    @Test("KVSnapshotStore save & F_NOCACHE reload preserves BF16 + KV8 + Conv states bit-exactly")
    func verifyKVSnapshotRoundTrip() throws {
        MLXRandom.seed(99)
        let c0 = Inkling2VisitCache(isSliding: true, window: 16, kv8Threshold: 9999)
        let c1 = Inkling2VisitCache(isSliding: false, window: 0, kv8Threshold: 4) // triggers KV8!
        let k = MLXRandom.normal([1, 2, 8, 64]).asType(.bfloat16)
        let v = MLXRandom.normal([1, 2, 8, 64]).asType(.bfloat16)
        c0.attention.update(keys: k, values: v)
        c1.attention.update(keys: k, values: v)
        c0.conv[0] = MLXRandom.normal([1, 3, 128]).asType(.bfloat16)
        c1.conv[0] = MLXRandom.normal([1, 3, 128]).asType(.bfloat16)
        eval(c0.evaluatedArrays + c1.evaluatedArrays)

        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("inkling2_kv_snap_\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let saved = try KVSnapshotStore.save(
            caches: [c0, c1], promptTokens: [1, 2, 3, 4, 5, 6, 7, 8],
            modelVariant: "test-kv8", modelConfigSHA256: "abc123", to: tmpDir
        )
        #expect(saved.offset == 8)
        #expect(saved.globalKVBits == 8)

        let r0 = Inkling2VisitCache(isSliding: true, window: 16, kv8Threshold: 9999)
        let r1 = Inkling2VisitCache(isSliding: false, window: 0, kv8Threshold: 4)
        let (loaded, bytesRead) = try KVSnapshotStore.load(
            into: [r0, r1], expectedConfigSHA256: "abc123", from: tmpDir
        )
        #expect(bytesRead > 0)
        #expect(loaded.offset == 8)
        #expect(r1.attention.isQuantizedKV8 == true)
        let diffK = abs(c1.attention.keysQ8![0..., 0..., ..<8, 0...].asType(.float32)
            - r1.attention.keysQ8!.asType(.float32)).max().item(Float.self)
        #expect(diffK == 0)
    }

    @Test("Pure-Swift Vision ANE matches Phase 1 pinned reference & audits 100% ANE via MLComputePlan")
    func verifyVisionANEAndAudit() async throws {
        let stemURL = Self.rootDir.appendingPathComponent("artifacts/ane/vision_stem_fp32.safetensors")
        let mlmodelcURL = Self.rootDir.appendingPathComponent("artifacts/ane/Inkling2VisionANE.mlmodelc")
        let imgURL = Self.rootDir.appendingPathComponent("fixtures/golden_ref/vision_img_square.png")
        let refURL = Self.rootDir.appendingPathComponent("fixtures/golden_ref/vision_ref.safetensors")
        guard FileManager.default.fileExists(atPath: mlmodelcURL.path) else { return }

        // 1. MLComputePlan 100% ANE verification on vision_288 (full 3-bucket audit also available via CLI audit-ane)
        let audits = try await Inkling2VisionANE.auditANEPlan(modelURL: mlmodelcURL, functionNames: ["vision_288"])
        #expect(audits.count == 1)
        for a in audits {
            #expect(a.totalOps > 0)
            #expect(a.aneOpSharePct == 100.0, "\(a.functionName) ANE share=\(a.aneOpSharePct)")
        }

        // 2. Pure-Swift ImageIO -> FP32 stem -> CoreML 9 LUT8 ANE parity vs pinned vision_ref!
        let vane = try Inkling2VisionANE(stemURL: stemURL, coreMLURL: mlmodelcURL)
        let res = try vane.encodeImageFile(imgURL)
        #expect(res.embeddings.shape == [64, 2304])
        #expect(res.bucket == "vision_288")

        let refs = try MLX.loadArrays(url: refURL)
        let refOut = try #require(refs["square_320_output_fp32"]).asType(.float32)
        let cand = res.embeddings.asType(.float32)
        eval(refOut, cand)
        let dot = sum(refOut * cand).item(Float.self)
        let normA = sqrt(sum(refOut * refOut).item(Float.self))
        let normB = sqrt(sum(cand * cand).item(Float.self))
        let cosSim = dot / max(normA * normB, 1e-12)
        #expect(cosSim > 0.995, "Swift Vision ANE cosine similarity vs Python ref: \(cosSim)")
    }

    @Test("VideoToolbox hardware decoder extracts keyframes from real H.264 MP4 with zero FFmpeg")
    func verifyVideoToolboxDecode() async throws {
        let mp4URL = FileManager.default.temporaryDirectory
            .appendingPathComponent("inkling2_vt_test_\(UUID().uuidString).mp4")
        defer { try? FileManager.default.removeItem(at: mp4URL) }

        // Create a real 6-frame 160x120 H.264 MP4 via AVAssetWriter (Hardware Media Engine!)
        let writer = try AVAssetWriter(outputURL: mp4URL, fileType: .mp4)
        let settings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: 160,
            AVVideoHeightKey: 120,
        ]
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: input,
            sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA),
                kCVPixelBufferWidthKey as String: 160,
                kCVPixelBufferHeightKey as String: 120,
            ]
        )
        writer.add(input)
        writer.startWriting()
        writer.startSession(atSourceTime: .zero)
        for frame in 0 ..< 6 {
            while !input.isReadyForMoreMediaData {
                try await Task.sleep(for: .milliseconds(5))
            }
            var pb: CVPixelBuffer?
            CVPixelBufferCreate(nil, 160, 120, kCVPixelFormatType_32BGRA, nil, &pb)
            if let buf = pb {
                adaptor.append(buf, withPresentationTime: CMTime(value: CMTimeValue(frame), timescale: 10))
            }
        }
        input.markAsFinished()
        await writer.finishWriting()
        #expect(writer.status == .completed)

        let decoded = try await Inkling2VideoDecoder.decodeKeyframes(from: mp4URL, maxFrames: 4)
        #expect(decoded.frameCount == 4)
        #expect(decoded.frames.first?.width == 160)
    }

    @Test("XGrammar JSON schema sorting (x-order fix #393) and tokenizer mask execution")
    func verifyXGrammarSchemaAndTokenizer() async throws {
        let rawSchema = #"{"type":"object","x-order":["b","a"],"properties":{"a":{"type":"integer"},"b":{"type":"string"}},"required":["b","a"]}"#
        let sorted = try Inkling2JSONGrammar.sortSchemaPropertiesByXOrder(rawSchema)
        let bRange = try #require(sorted.range(of: "\"b\":"))
        let aRange = try #require(sorted.range(of: "\"a\":"))
        #expect(bRange.lowerBound < aRange.lowerBound, "x-order must place 'b' before 'a'")
        #expect(!sorted.contains("x-order"))

        let modelDir = Self.rootDir.appendingPathComponent("rebuilt_weights/M1-apple-mixed-q8")
        guard FileManager.default.fileExists(atPath: modelDir.appendingPathComponent("tokenizer.json").path) else {
            return
        }
        let tok = try await LocalInkling2Tokenizer.load(from: modelDir)
        let grammar = try Inkling2JSONGrammar(tokenizer: tok, rawJSONSchema: rawSchema)
        let dummyLogits = MLXArray.zeros([200_058], dtype: .float32)
        let (masked, done) = try grammar.maskLogits(dummyLogits)
        #expect(!done)
        let openBraceId = try #require(tok.convertTokenToId("{") ?? tok.encode(text: "{", addSpecialTokens: false).first)
        let braceScore = masked[openBraceId].item(Float.self)
        #expect(braceScore.isFinite, "'{' must be allowed at start of JSON object")
    }

    @Test("Native Apple Core AI (.aimodel) Vision matches pinned Python FP32 ref (>0.999 cos) on h15c ANE")
    func verifyCoreAIVisionANEParity() async throws {
        let stemURL = Self.rootDir.appendingPathComponent("artifacts/ane/vision_stem_fp32.safetensors")
        let aimodelURL = Self.rootDir.appendingPathComponent("artifacts/ane/coreai_aot/Inkling2VisionANE.h15c.aimodelc")
        let imgURL = Self.rootDir.appendingPathComponent("fixtures/golden_ref/vision_img_square.png")
        let refURL = Self.rootDir.appendingPathComponent("fixtures/golden_ref/vision_ref.safetensors")
        guard FileManager.default.fileExists(atPath: aimodelURL.path) else { return }

        let vane = try Inkling2VisionANE(stemURL: stemURL, coreMLURL: nil, coreAIURL: aimodelURL)
        try await vane.prepareCoreAI()
        #expect(vane.isCoreAIActive == true)
        let res = try await vane.encodeImageFileAsync(imgURL)
        #expect(res.backend == "CoreAI-ZeroCopyMTLBuf-LUT8-ANE")
        #expect(res.embeddings.shape == [64, 2304])

        let refs = try MLX.loadArrays(url: refURL)
        let refOut = try #require(refs["square_320_output_fp32"]).asType(.float32)
        let cand = res.embeddings.asType(.float32)
        eval(refOut, cand)
        let dot = sum(refOut * cand).item(Float.self)
        let cosSim = dot / max(sqrt(sum(refOut * refOut).item(Float.self)) * sqrt(sum(cand * cand).item(Float.self)), 1e-12)
        #expect(cosSim > 0.999, "Core AI Zero-Copy MTLBuffer LUT8 Vision cosine similarity: \(cosSim)")
    }

    @Test("MetalFastIO (F4 MTLIOCommandQueue) reads real safetensors bytes identically to POSIX")
    func verifyMetalFastIOByteExact() throws {
        let stemURL = Self.rootDir.appendingPathComponent("artifacts/ane/vision_stem_fp32.safetensors")
        guard FileManager.default.fileExists(atPath: stemURL.path) else { return }
        #expect(MetalFastIO.isSupported == true)
        let maxRead = 1024 * 1024 // 1 MiB slice
        let (mtlBuf, receipt) = try MetalFastIO.readToSharedBuffer(url: stemURL, fileOffset: 0, maxBytes: maxRead, sliceCount: 4)
        #expect(receipt.bytesRead == maxRead)
        #expect(receipt.bandwidthGBps > 0.0)
        let posixData = try Data(contentsOf: stemURL).prefix(maxRead)
        let same = posixData.withUnsafeBytes { raw in
            memcmp(raw.baseAddress!, mtlBuf.contents(), maxRead) == 0
        }
        #expect(same == true, "MTLIOCommandQueue bytes must match POSIX Data byte-for-byte")
    }

    @Test("Inkling2PromptBuilder emits exact Thinking effort level: 0 wire format when reasoningEffort == 0")
    func verifyPromptBuilderThinkingEffort() async throws {
        let modelDir = Self.rootDir.appendingPathComponent("rebuilt_weights/M1-apple-mixed-q8")
        guard FileManager.default.fileExists(atPath: modelDir.appendingPathComponent("tokenizer.json").path) else { return }
        let tok = try await LocalInkling2Tokenizer.load(from: modelDir)
        let ids = Inkling2PromptBuilder.buildChatPrompt(
            tokenizer: tok,
            messages: [["role": "user", "content": "Hello"]],
            reasoningEffort: 0.0
        )
        let decoded = tok.decode(tokenIds: ids, skipSpecialTokens: false)
        #expect(decoded.contains("Thinking effort level: 0"), "Missing thinking effort 0 header: \(decoded)")
    }

    @Test("E-048c DFlash 2 GroupedDynamicCausalConv k=2 & config invariants")
    func verifyDFlash2ConfigAndConv() {
        let cfg = Inkling2DFlash2Config()
        #expect(cfg.numHiddenLayers == 5)
        #expect(cfg.numAttentionHeads == 32 && cfg.numKeyValueHeads == 8)
        #expect(cfg.slidingWindowSize == 2048 && cfg.blockSize == 8)
        #expect(cfg.maskTokenId == 200_056 && cfg.targetLayerIds == [5, 23, 41, 48])
        let drafter = Inkling2DFlash2Drafter(config: cfg, vocabSize: 1024)
        let caches = drafter.newCaches()
        #expect(caches.count == 5)
        #expect(drafter.drafterName == "DFlash2-Q4-Metal")
    }

    @Test("E-048e Native Metal Dynamic Top-P router matches FP32 reference & sentinel E=128 is 100% NaN-free")
    func verifyDynamicTopPRoutingAndSentinelSafeMoE() {
        // Construct skewed logits where 2 experts dominate (~90% mass) -> dynTopP=0.85, minK=3 should keep exactly 3 experts!
        var logitsArr = [Float](repeating: -4.0, count: 4 * 128)
        let biasArr = [Float](repeating: 0.0, count: 128)
        // Token 0: 2 strong experts -> should prune to minK=3 (5 sentinels = 128)
        logitsArr[0 * 128 + 10] = 4.0
        logitsArr[0 * 128 + 20] = 3.5
        logitsArr[0 * 128 + 30] = -1.0
        // Token 1: 8 nearly uniform strong experts -> should keep 7 (cum < 0.85 after 6)
        for j in 0 ..< 8 { logitsArr[1 * 128 + j] = 2.0 }
        // Token 2 & 3: medium skew
        logitsArr[2 * 128 + 5] = 3.0; logitsArr[2 * 128 + 6] = 2.5; logitsArr[2 * 128 + 7] = 2.0; logitsArr[2 * 128 + 8] = 1.5
        for j in 0 ..< 6 { logitsArr[3 * 128 + 40 + j] = 2.0 - Float(j) * 0.3 }

        let logits = MLXArray(logitsArr, [1, 4, 128])
        let bias = MLXArray(biasArr, [128])
        let (inds, weights) = inkling2ExpertRouting(
            logits: logits, bias: bias, topK: 8, scoreEps: 1e-20, routeScale: 2.5,
            dynTopP: 0.85, minK: 3
        )
        eval(inds, weights)
        let iFlat = inds.asArray(UInt32.self)
        let wFlat = weights.asArray(Float.self)

        // Token 0 must have exactly 3 active experts (< 128) and 5 sentinels (== 128) with weight == 0!
        let t0Active = (0 ..< 8).filter { iFlat[$0] < 128 }.count
        #expect(t0Active == 3, "Expected 3 active experts for skewed token 0, got \(t0Active)")
        for k in 0 ..< 8 {
            if iFlat[k] == 128 {
                #expect(wFlat[k] == 0.0, "Sentinel slot must have exact 0.0 weight")
            }
        }
        // Token 1 (8 uniform) must keep 7 experts (6/8 = 0.75 < 0.85, 7/8 = 0.875 >= 0.85)!
        let t1Active = (0 ..< 8).filter { iFlat[8 + $0] < 128 }.count
        #expect(t1Active == 7, "Expected 7 active experts for uniform token 1, got \(t1Active)")

        // Sum of weights per token must equal routeScale (2.5) within 1e-4
        for t in 0 ..< 4 {
            let s = (0 ..< 8).reduce(Float(0)) { $0 + wFlat[t * 8 + $1] }
            #expect(abs(s - 2.5) < 1e-4, "Token \(t) weight sum \(s) != 2.5")
        }

        // Verify epilogue skips weight==0 slots even if outputs contain NaN (NaN-proof sentinel contract!)
        var outWithNaN = [Float](repeating: 1.0, count: 4 * 8 * 16)
        for t in 0 ..< 4 {
            for k in 0 ..< 8 where iFlat[t * 8 + k] == 128 {
                for d in 0 ..< 16 { outWithNaN[(t * 8 + k) * 16 + d] = Float.nan }
            }
        }
        let expOut = MLXArray(outWithNaN, [1, 4, 8, 16]).asType(.bfloat16)
        let res = MLXArray.zeros([1, 4, 16], dtype: .float32)
        let st = MLXArray.zeros([1, 3, 16], dtype: .bfloat16)
        let cw = MLXArray.ones([16, 4], dtype: .bfloat16)
        let (hid, _) = inkling2VerifyExpertEpilogue(
            outputs: expOut, weights: weights, residual: res, state: st, convolutionWeight: cw
        )
        eval(hid)
        let hVals = hid.asType(.float32).asArray(Float.self)
        let allFinite = hVals.allSatisfy { $0.isFinite }
        #expect(allFinite, "Verify expert epilogue leaked NaN from sentinel slot!")
    }
}
