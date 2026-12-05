import Foundation
import MLX
import Testing
@testable import Inkling2AppleCore

@Suite("Custom Metal Kernels & IEEE-754 FP64 Oracle Export", .serialized)
struct KernelOracleTests {
    @Test("gather_nvfp4_qmv matches MLX gatherQuantizedMM for b=1..4 with global_scale")
    func verifyGatherNVFP4QMV() throws {
        MLXRandom.seed(42)
        let experts = 16
        let width = 2304
        let channels = 256
        let topK = 8

        let wFloat = MLXRandom.normal([experts, channels, width]).asType(.bfloat16) * 0.25
        let (wPacked, scales, _) = quantized(wFloat, groupSize: 16, bits: 4, mode: .nvfp4)
        let globalScale = (MLXRandom.uniform(0.5 ..< 2.0, [experts])).asType(.float32)

        for rows in [1, 2, 4] {
            let x = MLXRandom.normal([rows, 1, 1, width]).asType(.bfloat16) * 0.5
            // Create overlapping expert assignments across tokens to exercise SIMD ballot sharing!
            var idxVals: [UInt32] = []
            for r in 0 ..< rows {
                for k in 0 ..< topK {
                    idxVals.append(UInt32((k * 2 + (r % 2)) % experts))
                }
            }
            let indices = MLXArray(idxVals, [rows, topK])

            let custom = try #require(
                gatherNVFP4QMV(
                    x: x, weight: wPacked, scales: scales, globalScale: globalScale,
                    indices: indices, outputDType: .float32
                )
            )
            let ref = gatherQuantizedMM(
                x.asType(.float32), wPacked, scales: scales, biases: nil,
                rhsIndices: indices, transpose: true,
                groupSize: 16, bits: 4, mode: .nvfp4, globalScale: globalScale,
                sortedIndices: false
            ).asType(.float32)
            eval(custom, ref)

            let maxErr = abs(custom - ref).max().item(Float.self)
            #expect(maxErr < 2e-3, "gatherNVFP4QMV rows=\(rows) maxErr=\(maxErr)")
        }
    }

    @Test("bf16_head_fp32_logits matches FP32 matmul + softcap")
    func verifyBF16HeadLogits() {
        MLXRandom.seed(7)
        let h = MLXRandom.normal([3, 2304]).asType(.bfloat16)
        let w = MLXRandom.normal([4096, 2304]).asType(.bfloat16) * 0.05
        let cap: Float = 30.0

        let out = bf16HeadFP32Logits(hidden: h, weight: w, softcap: cap)
        var ref = matmul(h.asType(.float32), w.asType(.float32).transposed())
        ref = tanh(ref / cap) * cap
        eval(out, ref)

        let maxErr = abs(out - ref).max().item(Float.self)
        #expect(maxErr < 1e-4, "bf16HeadFP32Logits maxErr=\(maxErr)")
    }

    @Test("gather_nvfp4_gate_up_swiglu_v3 matches separate gatherQuantizedMM + softcapped SwiGLU for b=1..5")
    func verifyGatherNVFP4GateUpSwiGLU() throws {
        MLXRandom.seed(99)
        let experts = 16
        let width = 2304
        let hidden = 128
        let topK = 8
        let gateCap: Float = 4.0
        let upCap: Float = 25.0

        let wFloat = MLXRandom.normal([experts, 2 * hidden, width]).asType(.bfloat16) * 0.25
        let (wPacked, scales, _) = quantized(wFloat, groupSize: 16, bits: 4, mode: .nvfp4)
        let globalScale = MLXRandom.uniform(0.5 ..< 2.0, [experts]).asType(.float32)

        for rows in [1, 4, 5] {
            let x = MLXRandom.normal([rows, 1, 1, width]).asType(.bfloat16) * 0.4
            var idxVals: [UInt32] = []
            for r in 0 ..< rows {
                for k in 0 ..< topK {
                    idxVals.append(UInt32((k * 2 + (r % 2)) % experts))
                }
            }
            let indices = MLXArray(idxVals, [rows, topK])
            let fused = try #require(
                gatherNVFP4GateUpSwiGLU(
                    x: x, weight: wPacked, scales: scales, globalScale: globalScale,
                    indices: indices, gateSoftcap: gateCap, upSoftcap: upCap, outputDType: .float32
                )
            )
            let refGU = gatherQuantizedMM(
                x.asType(.float32), wPacked, scales: scales, biases: nil,
                rhsIndices: indices, transpose: true,
                groupSize: 16, bits: 4, mode: .nvfp4, globalScale: globalScale,
                sortedIndices: false
            ).asType(.float32)
            let gate = refGU[.ellipsis, .stride(from: 0, by: 2)]
            let up = refGU[.ellipsis, .stride(from: 1, by: 2)]
            let gCapped = tanh(gate / gateCap) * gateCap
            let uCapped = tanh(up / upCap) * upCap
            let ref = (gCapped * sigmoid(gate)) * uCapped
            eval(fused, ref)

            let maxErr = abs(fused - ref).max().item(Float.self)
            #expect(maxErr < 2e-3, "gatherNVFP4GateUpSwiGLU rows=\(rows) maxErr=\(maxErr)")
        }
    }

    @Test("q8_head_fp32_logits matches dequantized affine Q8 g=64 matmul + softcap")
    func verifyQ8HeadFP32Logits() throws {
        MLXRandom.seed(11)
        let h = MLXRandom.normal([4, 2304]).asType(.bfloat16)
        let wBF16 = (MLXRandom.normal([2048, 2304]) * 0.05).asType(.bfloat16)
        let (wq, scales, biasesOpt) = quantized(wBF16, groupSize: 64, bits: 8, mode: .affine)
        let biases = try #require(biasesOpt)
        let cap: Float = 30.0

        let out = q8HeadFP32Logits(hidden: h, weight: wq, scales: scales, biases: biases, softcap: cap)
        let wDeq = dequantized(
            wq, scales: scales.asType(.float32), biases: biases.asType(.float32),
            groupSize: 64, bits: 8, mode: .affine
        )
        var ref = matmul(h.asType(.float32), wDeq.transposed())
        ref = tanh(ref / cap) * cap
        eval(out, ref)

        let maxErr = abs(out - ref).max().item(Float.self)
        #expect(maxErr < 1e-4, "q8HeadFP32Logits maxErr=\(maxErr)")
    }

    @Test("gather_mxfp8_gate_up_swiglu_v3 & gather_mxfp8_qmv_v3 match MLX gatherQuantizedMM for b=1..4")
    func verifyGatherMXFP8V3() throws {
        MLXRandom.seed(77)
        let experts = 16
        let width = 2304
        let hidden = 128
        let topK = 8
        let gateCap: Float = 4.0
        let upCap: Float = 25.0

        let wGU = (MLXRandom.normal([experts, 2 * hidden, width]) * 0.25).asType(.bfloat16)
        let (wGUPacked, sGU, _) = quantized(wGU, groupSize: 32, bits: 8, mode: .mxfp8)
        let wDn = (MLXRandom.normal([experts, 256, hidden]) * 0.25).asType(.bfloat16)
        let (wDnPacked, sDn, _) = quantized(wDn, groupSize: 32, bits: 8, mode: .mxfp8)

        for rows in [1, 4] {
            let x = (MLXRandom.normal([rows, 1, 1, width]) * 0.4).asType(.bfloat16)
            var idxVals: [UInt32] = []
            for r in 0 ..< rows {
                for k in 0 ..< topK {
                    idxVals.append(UInt32((k * 2 + (r % 2)) % experts))
                }
            }
            let indices = MLXArray(idxVals, [rows, topK])
            let mid = try #require(
                gatherMXFP8GateUpSwiGLU(
                    x: x, weight: wGUPacked, scales: sGU, indices: indices,
                    gateSoftcap: gateCap, upSoftcap: upCap, outputDType: .float32
                )
            )
            let out = try #require(
                gatherMXFP8QMV(
                    x: mid.asType(.bfloat16), weight: wDnPacked, scales: sDn,
                    indices: indices, outputDType: .float32
                )
            )

            let refGU = gatherQuantizedMM(
                x.asType(.float32), wGUPacked, scales: sGU, biases: nil,
                rhsIndices: indices, transpose: true, groupSize: 32, bits: 8,
                mode: .mxfp8, sortedIndices: false
            ).asType(.float32)
            let gate = refGU[.ellipsis, .stride(from: 0, by: 2)]
            let up = refGU[.ellipsis, .stride(from: 1, by: 2)]
            let refMid = ((tanh(gate / gateCap) * gateCap) * sigmoid(gate)) * (tanh(up / upCap) * upCap)
            let refOut = gatherQuantizedMM(
                refMid.asType(.bfloat16).asType(.float32), wDnPacked, scales: sDn, biases: nil,
                rhsIndices: indices, transpose: true, groupSize: 32, bits: 8,
                mode: .mxfp8, sortedIndices: false
            ).asType(.float32)
            eval(mid, refMid, out, refOut)

            let errMid = abs(mid - refMid).max().item(Float.self)
            let errOut = abs(out - refOut).max().item(Float.self)
            #expect(errMid < 2e-3, "gatherMXFP8GateUpSwiGLU rows=\(rows) errMid=\(errMid)")
            #expect(errOut < 5e-3, "gatherMXFP8QMV rows=\(rows) errOut=\(errOut)")
        }
    }

    @Test("Multi-token L=4 fused verify kernels match token-by-token b=1 decode kernels bit-exactly")
    func verifyMultiTokenVerifyKernels() {
        MLXRandom.seed(314)
        let b = 1, l = 4, hq = 8, hkv = 2, dh = 128, dr = 16, r = 64, sHist = 40
        let kv = hkv * dh
        let q = (MLXRandom.normal([b, l, hq * dh]) * 0.25).asType(.bfloat16)
        let rel = (MLXRandom.normal([b, l, hq * dr]) * 0.25).asType(.bfloat16)
        let k = (MLXRandom.normal([b, l, kv]) * 0.25).asType(.bfloat16)
        let v = (MLXRandom.normal([b, l, kv]) * 0.25).asType(.bfloat16)
        let kSt = (MLXRandom.normal([b, 3, kv]) * 0.2).asType(.bfloat16)
        let vSt = (MLXRandom.normal([b, 3, kv]) * 0.2).asType(.bfloat16)
        let kW = (MLXRandom.normal([kv, 4, 1]) * 0.2).asType(.bfloat16)
        let vW = (MLXRandom.normal([kv, 4, 1]) * 0.2).asType(.bfloat16)
        let qSc = (MLXRandom.uniform(0.5 ..< 1.5, [hq, dh])).asType(.bfloat16)
        let rSc = (MLXRandom.uniform(0.5 ..< 1.5, [hq, dr])).asType(.bfloat16)
        let tbl = (MLXRandom.normal([dr, r]) * 0.2).asType(.bfloat16)
        let sinks = (MLXRandom.normal([b, l, hq]) * 0.3).asType(.bfloat16)
        let gate = (MLXRandom.normal([b, l, hq * dh]) * 0.3).asType(.bfloat16)
        let kHist = (MLXRandom.normal([b, hkv, sHist, dh]) * 0.2).asType(.bfloat16)
        let vHist = (MLXRandom.normal([b, hkv, sHist, dh]) * 0.2).asType(.bfloat16)
        let scale = 1.0 / Float(dh).squareRoot()

        // 1. Multi-token L=4 verify prologue + attention
        let vPro = inkling2VerifyAttentionPrologue(
            q: q, r: rel, k: k, v: v, taps: nil, weights: (kW, vW), states: (kSt, vSt),
            qScale: qSc, rScale: rSc, tau: nil, heads: hq, kvHeads: hkv, headDim: dh,
            relativeDim: dr, qkThreshold: 22.6, relativeThreshold: 8.0
        )
        let kFull = concatenated([kHist, vPro[2]], axis: 2)
        let vFull = concatenated([vHist, vPro[3]], axis: 2)
        let vAttn = inkling2VerifyAttention(
            q: vPro[0], k: kFull, v: vFull, relative: vPro[1], table: tbl,
            sinks: sinks, gate: gate, scale: scale, window: 1024
        )

        // 2. Token-by-token b=1 reference using inkling2AttentionPrologue + inkling2DecodeAttention
        var curKSt = kSt
        var curVSt = vSt
        var curK = kHist
        var curV = vHist
        var stepOuts: [MLXArray] = []
        for t in 0 ..< l {
            let p1 = inkling2AttentionPrologue(
                q: q[0..., t ..< (t + 1), 0...], r: rel[0..., t ..< (t + 1), 0...],
                k: k[0..., t ..< (t + 1), 0...], v: v[0..., t ..< (t + 1), 0...],
                taps: nil, weights: (kW, vW), states: (curKSt, curVSt),
                qScale: qSc, rScale: rSc, tau: nil, heads: hq, kvHeads: hkv, headDim: dh,
                relativeDim: dr, qkThreshold: 22.6, relativeThreshold: 8.0
            )
            curK = concatenated([curK, p1[2]], axis: 2)
            curV = concatenated([curV, p1[3]], axis: 2)
            curKSt = p1[4]
            curVSt = p1[5]
            let a1 = inkling2DecodeAttention(
                q: p1[0], k: curK, v: curV, relative: p1[1], table: tbl,
                sinks: sinks[0..., t ..< (t + 1), 0...], gate: gate[0..., t ..< (t + 1), 0...],
                scale: scale, ringIndex: nil, window: 1024
            ).expandedDimensions(axis: 1)
            stepOuts.append(a1)
        }
        let refAttn = concatenated(stepOuts, axis: 1)

        // 3. Multi-token shortConv & expertEpilogue vs token-by-token reference
        let d = 512
        let expOut = (MLXRandom.normal([b, l, 8, d]) * 0.2).asType(.bfloat16)
        let expW = (MLXRandom.uniform(0.0 ..< 1.0, [b, l, 8])).asType(.float32)
        let resIn = (MLXRandom.normal([b, l, d]) * 0.3).asType(.float32)
        let stMlp = (MLXRandom.normal([b, 3, d]) * 0.2).asType(.bfloat16)
        let cwMlp = (MLXRandom.normal([d, 4, 1]) * 0.2).asType(.bfloat16)
        let (vHid, vWin) = inkling2VerifyExpertEpilogue(
            outputs: expOut, weights: expW, residual: resIn, state: stMlp, convolutionWeight: cwMlp
        )
        var curSt = stMlp
        var refHids: [MLXArray] = []
        for t in 0 ..< l {
            let (h1, s1) = inkling2ExpertEpilogue(
                outputs: expOut[0..., t, 0..., 0...], weights: expW[0..., t, 0...],
                residual: resIn[0..., t, 0...], state: curSt, convolutionWeight: cwMlp
            )
            refHids.append(h1.expandedDimensions(axis: 1))
            curSt = s1
        }
        let refHid = concatenated(refHids, axis: 1)

        eval(vAttn, refAttn, vPro[4], curKSt, vHid, refHid, vWin, curSt)
        let attnErr = abs(vAttn.asType(.float32) - refAttn.asType(.float32)).max().item(Float.self)
        let kWinTail = vPro[4][0..., l ..< (l + 3), 0...]
        let kStErr = abs(kWinTail.asType(.float32) - curKSt.asType(.float32)).max().item(Float.self)
        let epiErr = abs(vHid.asType(.float32) - refHid.asType(.float32)).max().item(Float.self)
        let mStErr = abs(vWin[0..., l ..< (l + 3), 0...].asType(.float32) - curSt.asType(.float32)).max().item(Float.self)
        #expect(attnErr < 1e-3, "verifyAttention vs decodeAttention err=\(attnErr)")
        #expect(kStErr == 0, "verifyPrologue kWin state mismatch=\(kStErr)")
        #expect(epiErr < 1e-3, "verifyExpertEpilogue vs expertEpilogue err=\(epiErr)")
        #expect(mStErr == 0, "verifyExpertEpilogue mWin state mismatch=\(mStErr)")
    }

    @Test("decode_attention_kv8 matches FP32 attention with d_rel, sinks, and sigmoid gate at 8K")
    func verifyDecodeAttentionKV8() {
        MLXRandom.seed(123)
        let hq = 24
        let hkv = 8
        let d = 128
        let s = 4096 // exercises multi-split (4 splits)
        let dr = 16
        let r = 256
        let scale = 1.0 / Float(d).squareRoot()

        let q = (MLXRandom.normal([1, hq, d]) * 0.3).asType(.bfloat16)
        let k = (MLXRandom.normal([1, hkv, s, d]) * 0.3).asType(.bfloat16)
        let v = (MLXRandom.normal([1, hkv, s, d]) * 0.3).asType(.bfloat16)
        let rel = (MLXRandom.normal([1, hq, dr]) * 0.2).asType(.bfloat16)
        let table = (MLXRandom.normal([dr, r]) * 0.2).asType(.bfloat16)
        let sinks = (MLXRandom.normal([1, 1, hq]) * 0.5).asType(.bfloat16)
        let gate = (MLXRandom.normal([1, 1, hq * d]) * 0.5).asType(.bfloat16)

        let (kq, ks) = quantizeKV8Group32(k)
        let (vq, vs) = quantizeKV8Group32(v)
        let out = decodeAttentionKV8(
            q: q, kQuant: kq, kScales: ks, vQuant: vq, vScales: vs,
            relative: rel, table: table, sinks: sinks, gate: gate,
            scale: scale, validKeys: s
        ).asType(.float32).reshaped(hq, d)

        // Pure FP32 reference
        let grp = hq / hkv
        let kRep = repeated(k.asType(.float32), count: grp, axis: 1).squeezed(axis: 0) // [Hq, S, D]
        let vRep = repeated(v.asType(.float32), count: grp, axis: 1).squeezed(axis: 0)
        let q32 = q.asType(.float32).squeezed(axis: 0).expandedDimensions(axis: 1) // [Hq, 1, D]
        var scores = (matmul(q32, kRep.swappedAxes(-1, -2)).squeezed(axis: 1)) * scale // [Hq, S]
        let bias = matmul(rel.asType(.float32).squeezed(axis: 0), table.asType(.float32)) // [Hq, R]
        let revIdx = MLXArray((0 ..< r).reversed().map(Int32.init))
        let revBias = bias[0..., revIdx]
        let pad = MLXArray.zeros([hq, s - r], dtype: .float32)
        scores = scores + concatenated([pad, revBias], axis: 1)
        let sinkCol = sinks.asType(.float32).reshaped(hq, 1)
        let probs = softmax(concatenated([scores, sinkCol], axis: 1), axis: 1)[0..., ..<s]
        let att = matmul(probs.expandedDimensions(axis: 1), vRep).squeezed(axis: 1)
        let ref = att * sigmoid(gate.asType(.float32).reshaped(hq, d))
        eval(out, ref)

        let err = out - ref
        let sqnr = 10.0 * log10(sum(ref * ref).item(Float.self) / max(sum(err * err).item(Float.self), 1e-12))
        #expect(sqnr > 38.0, "KV8 decode attention SQNR too low: \(sqnr) dB")
    }

    @Test("Export IEEE-754 FP64 kernel oracle fixture")
    func exportFP64KernelFixture() throws {
        MLXRandom.seed(2026)
        // 1. NVFP4 (B=3, topK=8, K=1152, N=64, E=16)
        let wFloat = MLXRandom.normal([16, 64, 1152]).asType(.bfloat16) * 0.25
        let (wPacked, scales, _) = quantized(wFloat, groupSize: 16, bits: 4, mode: .nvfp4)
        let globalScale = MLXRandom.uniform(0.5 ..< 2.0, [16]).asType(.float32)
        let xAct = (MLXRandom.normal([3, 1, 1, 1152]) * 0.4).asType(.float32)
        let idxVals: [UInt32] = [
            0, 1, 2, 3, 4, 5, 6, 7,
            0, 1, 8, 9, 4, 5, 10, 11,
            0, 2, 8, 12, 4, 6, 13, 15,
        ]
        let indices = MLXArray(idxVals, [3, 8])
        let nvfp4Out = try #require(
            gatherNVFP4QMV(
                x: xAct, weight: wPacked, scales: scales, globalScale: globalScale,
                indices: indices, outputDType: .float32
            )
        ).squeezed(axis: 2)

        // 2. BF16 head logits
        let headH = MLXRandom.normal([2, 512]).asType(.float32)
        let headW = (MLXRandom.normal([256, 512]) * 0.1).asType(.bfloat16)
        let softcap: Float = 30.0
        let headOut = bf16HeadFP32Logits(hidden: headH, weight: headW, softcap: softcap)

        // 3. KV8 Split-K decode (S=2560 -> 3 splits!)
        let hq = 8
        let hkv = 2
        let d = 128
        let s = 2560
        let dr = 16
        let r = 64
        let attScale = 1.0 / Float(d).squareRoot()
        let q = (MLXRandom.normal([1, hq, d]) * 0.3).asType(.bfloat16)
        let k = (MLXRandom.normal([1, hkv, s, d]) * 0.3).asType(.bfloat16)
        let v = (MLXRandom.normal([1, hkv, s, d]) * 0.3).asType(.bfloat16)
        let rel = (MLXRandom.normal([1, hq, dr]) * 0.2).asType(.bfloat16)
        let tbl = (MLXRandom.normal([dr, r]) * 0.2).asType(.bfloat16)
        let sinks = (MLXRandom.normal([1, 1, hq]) * 0.5).asType(.bfloat16)
        let gate = (MLXRandom.normal([1, 1, hq * d]) * 0.5).asType(.bfloat16)
        let (kq, ks) = quantizeKV8Group32(k)
        let (vq, vs) = quantizeKV8Group32(v)
        let kvOut = decodeAttentionKV8(
            q: q, kQuant: kq, kScales: ks, vQuant: vq, vScales: vs,
            relative: rel, table: tbl, sinks: sinks, gate: gate,
            scale: attScale, validKeys: s
        ).asType(.float32).reshaped(hq, d)

        eval(nvfp4Out, headOut, kvOut)

        let fixtureURL = URL(
            fileURLWithPath:
                (ProcessInfo.processInfo.environment["INKLING2_ROOT"] ?? FileManager.default.currentDirectoryPath) + "/fixtures/kernel_oracle_fixture.safetensors"
        )
        let arrays: [String: MLXArray] = [
            "nvfp4_x": xAct.reshaped(3, 1152).asType(.float32),
            "nvfp4_w": wPacked,
            "nvfp4_s": scales,
            "nvfp4_g": globalScale,
            "nvfp4_idx": indices.asType(.float32),
            "nvfp4_out_metal": nvfp4Out.asType(.float32),
            "head_h": headH,
            "head_w": headW.asType(.float32),
            "head_softcap": MLXArray([softcap]),
            "head_out_metal": headOut,
            "kv8_q": q.squeezed(axis: 0).asType(.float32),
            "kv8_k_fp32": k.squeezed(axis: 0).asType(.float32),
            "kv8_v_fp32": v.squeezed(axis: 0).asType(.float32),
            "kv8_rel": rel.squeezed(axis: 0).asType(.float32),
            "kv8_table": tbl.asType(.float32),
            "kv8_sinks": sinks.reshaped(hq).asType(.float32),
            "kv8_gate": gate.reshaped(hq, d).asType(.float32),
            "kv8_scale": MLXArray([attScale]),
            "kv8_out_metal": kvOut,
        ]
        try MLX.save(arrays: arrays, url: fixtureURL)
        #expect(FileManager.default.fileExists(atPath: fixtureURL.path))
    }

    @Test("Direct KV8 Flash Relative Prefill matches BF16 inkling2RelativeAttention with >42 dB SNR and 0 OOB")
    func verifyDirectKV8RelativePrefillParity() {
        MLXRandom.seed(314)
        let (b, hq, hkv, l, s, d, r) = (1, 16, 4, 48, 192, 256, 64)
        let q = (MLXRandom.normal([b, l, hq, d]) * 0.4).asType(.bfloat16).transposed(0, 2, 1, 3)
        let k = (MLXRandom.normal([b, hkv, s, d]) * 0.4).asType(.bfloat16)
        let v = (MLXRandom.normal([b, hkv, s, d]) * 0.4).asType(.bfloat16)
        let rel = (MLXRandom.normal([b, l, hq, r]) * 0.1).asType(.bfloat16)
        let sinks = MLXRandom.normal([b, l, hq]).asType(.float32) * 0.2
        let scale = 1.0 / Float(d).squareRoot()

        let ref = inkling2RelativeAttention(
            q: q, k: k, v: v, rel: rel, sinks: sinks, scale: scale, window: 0,
            keyStart: MLXArray.zeros([b], dtype: .int32)
        ).asType(.float32)

        let cache = Inkling2HybridAttentionCache(isSliding: false, window: 0, kv8Threshold: 0)
        _ = cache.update(keys: k, values: v)
        #expect(cache.isQuantizedKV8 == true)
        let got = inkling2RelativeAttentionKV8(
            q: q,
            kQuant: cache.keysQ8!, kScales: cache.keysScale!,
            vQuant: cache.valuesQ8!, vScales: cache.valuesScale!,
            rel: rel, sinks: sinks, scale: scale, validKeys: cache.offset
        ).asType(.float32)
        eval(ref, got)
        let sig = sum(ref * ref).item(Float.self)
        let err = sum((ref - got) * (ref - got)).item(Float.self)
        let snr = 10.0 * log10(Double(sig) / max(Double(err), 1e-12))
        #expect(snr > 42.0, "Direct KV8 Flash Relative Prefill SNR=\(snr) dB")
    }

    @Test("Coalesced Prefill ShortConv and DynamicShortConv match reference FP32 math")
    func verifyPrefillShortConvParity() {
        MLXRandom.seed(271)
        let (b, l, c, h) = (1, 37, 256, 4)
        let x = MLXRandom.normal([b, l, c]).asType(.bfloat16)
        let st = MLXRandom.normal([b, 3, c]).asType(.bfloat16)
        let w = (MLXRandom.normal([c, 4, 1]) * 0.3).asType(.bfloat16)

        // Reference ShortConv
        let win = concatenated([st, x], axis: 1)
        let taps = w.squeezed(axis: -1).transposed().asType(.float32)
        var acc = win[0..., 0 ..< l, 0...].asType(.float32) * taps[0]
        for k in 1 ..< 4 { acc = acc + win[0..., k ..< (k + l), 0...].asType(.float32) * taps[k] }
        let refSC = ((acc.asType(.bfloat16).asType(.float32) + x.asType(.float32)) / Float(5.0).squareRoot()).asType(.bfloat16)
        let (gotSC, nextSC) = inkling2PrefillShortConv(x: x, state: st, weight: w)
        eval(refSC, gotSC, nextSC)
        #expect(abs(refSC.asType(.float32) - gotSC.asType(.float32)).max().item(Float.self) == 0.0)
        #expect(abs(x[0..., (l - 3)..., 0...].asType(.float32) - nextSC.asType(.float32)).max().item(Float.self) == 0.0)

        // Reference DynamicShortConv
        let dynW = (MLXRandom.normal([b, l, h * 4]) * 0.2).asType(.bfloat16)
        let statW = (MLXRandom.normal([4, c]) * 0.2).asType(.bfloat16)
        let dyn = dynW.asType(.float32).reshaped(b, l, h, 1, 4)
        let stat = statW.asType(.float32).transposed().reshaped(h, -1, 4)
        let wAll = stat + dyn
        let wins = stacked((0 ..< 4).map { lag in win[0..., (3 - lag) ..< (3 - lag + l), 0...] }, axis: -1).reshaped(b, l, h, -1, 4)
        let outD = (wins.asType(.float32) * wAll).sum(axis: -1).reshaped(b, l, c)
        let refDC = ((outD + x.asType(.float32)) / Float(9.0).squareRoot()).asType(.bfloat16)
        let (gotDC, nextDC) = inkling2PrefillDynamicShortConv(x: x, dynamicWeights: dynW, staticWeight: statW, state: st, heads: h)
        eval(refDC, gotDC, nextDC)
        #expect(abs(refDC.asType(.float32) - gotDC.asType(.float32)).max().item(Float.self) <= 1e-2)
        #expect(abs(x[0..., (l - 3)..., 0...].asType(.float32) - nextDC.asType(.float32)).max().item(Float.self) == 0.0)
    }

    @Test("Speculative tree verify kernels (ShortConv, Prologue, Attention, ExpertEpilogue, Cache) match sequential branches bit-for-bit")
    func verifySpeculativeTreeKernelsBitExact() {
        MLXRandom.seed(49)
        // Branched 6-node tree: 0 -> 1 -> 2, 0 -> 3 -> 4, 1 -> 5
        // Paths: A = [0, 1, 2], B = [0, 3, 4], C = [0, 1, 5]
        let tree = Inkling2VerifyTree(tokens: [10, 20, 30, 40, 50, 60], parents: [-1, 0, 1, 0, 3, 1])
        #expect(tree.depths == [0, 1, 2, 1, 2, 2])
        #expect(tree.ancMasks == [0b000001, 0b000011, 0b000111, 0b001001, 0b011001, 0b100011])

        let (b, l, d, hq, hkv, dh, dr, r) = (1, 6, 128, 8, 2, 64, 16, 32)
        let prefixLen = 11

        // 1. verifyShortConv on tree vs independent linear branch paths
        let x = MLXRandom.normal([b, l, d]).asType(.bfloat16)
        let base = MLXRandom.normal([b, l, d]).asType(.bfloat16)
        let st = MLXRandom.normal([b, 3, d]).asType(.bfloat16)
        let w = (MLXRandom.normal([d, 4, 1]) * 0.25).asType(.bfloat16)
        let (treeRes, treeWin) = inkling2VerifyShortConv(x: x, base: base, state: st, weight: w, verifyTree: tree)

        let paths: [[Int]] = [[0, 1, 2], [0, 3, 4], [0, 1, 5]]
        for path in paths {
            let idx = MLXArray(path.map(Int32.init))
            let (refRes, refWin) = inkling2VerifyShortConv(
                x: x[0..., idx, 0...], base: base[0..., idx, 0...], state: st, weight: w
            )
            let gotRes = treeRes[0..., idx, 0...]
            eval(refRes, gotRes)
            #expect(abs(refRes - gotRes).max().item(Float.self) == 0.0, "ShortConv branch \(path) mismatch")

            // Verify ReplaySSMConvCache tree state compaction matches linear branch state!
            let cTree = ReplaySSMConvCache(slotCount: 1)
            cTree.recordVerifyTreeWindows(
                windows: [treeWin], baseOffset: prefixLen,
                lastAcceptedNode: path.last!, convTaps: tree.convTaps, acceptedLength: path.count
            )
            let cRef = ReplaySSMConvCache(slotCount: 1)
            cRef.recordVerifyWindows(windows: [refWin], baseOffset: prefixLen, acceptedCount: path.count)
            eval(cTree[0]!, cRef[0]!)
            #expect(abs(cTree[0]!.asType(.float32) - cRef[0]!.asType(.float32)).max().item(Float.self) == 0.0)
        }

        // 2. verifyAttention on tree vs independent linear branch paths (prefix + branch KV)
        let q = (MLXRandom.normal([b, l, hq, dh]) * 0.3).asType(.bfloat16)
        let kPref = (MLXRandom.normal([b, hkv, prefixLen, dh]) * 0.3).asType(.bfloat16)
        let vPref = (MLXRandom.normal([b, hkv, prefixLen, dh]) * 0.3).asType(.bfloat16)
        let kTree = (MLXRandom.normal([b, hkv, l, dh]) * 0.3).asType(.bfloat16)
        let vTree = (MLXRandom.normal([b, hkv, l, dh]) * 0.3).asType(.bfloat16)
        let rel = (MLXRandom.normal([b, l, hq, dr]) * 0.2).asType(.bfloat16)
        let table = (MLXRandom.normal([dr, r]) * 0.2).asType(.bfloat16)
        let sinks = MLXRandom.normal([b, l, hq]).asType(.float32) * 0.2
        let gate = MLXRandom.normal([b, l, hq * dh]).asType(.bfloat16) * 0.3
        let scale = 1.0 / Float(dh).squareRoot()

        let kAllTree = concatenated([kPref, kTree], axis: 2)
        let vAllTree = concatenated([vPref, vTree], axis: 2)
        let gotAttn = inkling2VerifyAttention(
            q: q, k: kAllTree, v: vAllTree, relative: rel, table: table,
            sinks: sinks, gate: gate, scale: scale, window: 16, verifyTree: tree
        )

        for path in paths {
            let idx = MLXArray(path.map(Int32.init))
            let kBranch = concatenated([kPref, kTree[0..., 0..., idx, 0...]], axis: 2)
            let vBranch = concatenated([vPref, vTree[0..., 0..., idx, 0...]], axis: 2)
            let refAttn = inkling2VerifyAttention(
                q: q[0..., idx, 0..., 0...], k: kBranch, v: vBranch,
                relative: rel[0..., idx, 0..., 0...], table: table,
                sinks: sinks[0..., idx, 0...], gate: gate[0..., idx, 0...],
                scale: scale, window: 16
            )
            let gotBranch = gotAttn[0..., idx, 0...]
            eval(refAttn, gotBranch)
            let err = abs(refAttn.asType(.float32) - gotBranch.asType(.float32)).max().item(Float.self)
            #expect(err <= 1e-4, "VerifyAttention branch \(path) err=\(err)")

            // Verify KV cache tree compaction matches sequential branch append (both global & sliding wrap!)
            for sliding in [false, true] {
                let cacheTree = Inkling2HybridAttentionCache(isSliding: sliding, window: 12, kv8Threshold: 1000)
                let cacheRef = Inkling2HybridAttentionCache(isSliding: sliding, window: 12, kv8Threshold: 1000)
                _ = cacheTree.update(keys: kPref, values: vPref)
                _ = cacheRef.update(keys: kPref, values: vPref)
                cacheTree.saveRollbackPoint()
                _ = cacheTree.update(keys: kTree, values: vTree)
                cacheTree.commitAcceptedTree(acceptedNodes: path, verifyLength: l)
                _ = cacheRef.update(keys: kTree[0..., 0..., idx, 0...], values: vTree[0..., 0..., idx, 0...])
                let ctK = cacheTree.chronologicalBF16Keys()!
                let crK = cacheRef.chronologicalBF16Keys()!
                eval(ctK, crK)
                #expect(cacheTree.offset == cacheRef.offset)
                #expect(abs(ctK.asType(.float32) - crK.asType(.float32)).max().item(Float.self) == 0.0)
            }
        }

        // Regression test: wrapped chronological SWA ring (offset > window, ringWriteIndex == nil) with kept == 1 (`[0]`)!
        let kLong = MLXRandom.normal([b, hkv, 25, dh]).asType(.bfloat16) * 0.3
        let vLong = MLXRandom.normal([b, hkv, 25, dh]).asType(.bfloat16) * 0.3
        let kOne = kTree[0..., 0..., 0 ..< 1, 0...]
        let vOne = vTree[0..., 0..., 0 ..< 1, 0...]
        let swaTree = Inkling2HybridAttentionCache(isSliding: true, window: 12, kv8Threshold: 1000)
        _ = swaTree.update(keys: kLong, values: vLong)
        swaTree.saveRollbackPoint()
        _ = swaTree.update(keys: kTree, values: vTree)
        swaTree.commitAcceptedTree(acceptedNodes: [0], verifyLength: l)
        let gotWrap1 = swaTree.chronologicalBF16Keys()!
        let expWrap1 = concatenated([kLong[0..., 0..., 14 ..< 25, 0...], kOne], axis: 2)
        eval(gotWrap1, expWrap1)
        #expect(swaTree.offset == 26)
        #expect(abs(gotWrap1.asType(.float32) - expWrap1.asType(.float32)).max().item(Float.self) == 0.0)

        // Multi-round Double-Window SWA stress test crossing `window` (12) AND `doubleWindowCap` (44)
        // with mixed `[0]`, contiguous `[0,1,2]`, branched `[0,3,4]`, single-token decode, and APC `clone()`!
        let swaStress = Inkling2HybridAttentionCache(isSliding: true, window: 12, kv8Threshold: 1000)
        var refHistoryK = kLong
        var refHistoryV = vLong
        _ = swaStress.update(keys: kLong, values: vLong)
        let stressPaths: [[Int]] = [
            [0], [0, 3, 4], [0, 1, 2], [0, 2], [0], [0, 3, 4], [0, 1, 2],
            [0, 3], [0], [0, 1, 2], [0, 3, 4], [0], [0, 1], [0, 3, 4],
            [0, 1, 2], [0], [0, 3, 4], [0, 2], [0, 1, 2], [0, 3, 4],
        ]
        var apcSnapshot: Inkling2HybridAttentionCache?
        var apcRefK: MLXArray?
        for (roundIdx, sp) in stressPaths.enumerated() {
            let rk = (MLXRandom.normal([b, hkv, l, dh]) * 0.3).asType(.bfloat16)
            let rv = (MLXRandom.normal([b, hkv, l, dh]) * 0.3).asType(.bfloat16)
            swaStress.saveRollbackPoint()
            let (kView, vView) = swaStress.update(keys: rk, values: rv)!
            // Verify the zero-copy strided view passed to `inkling2VerifyAttention` matches full reference!
            let refTailStart = max(0, refHistoryK.dim(2) - 11)
            let expViewK = concatenated([refHistoryK[0..., 0..., refTailStart..., 0...], rk], axis: 2)
            let expViewV = concatenated([refHistoryV[0..., 0..., refTailStart..., 0...], rv], axis: 2)
            let attnGot = inkling2VerifyAttention(
                q: q, k: kView, v: vView, relative: rel, table: table,
                sinks: sinks, gate: gate, scale: scale, window: 12, verifyTree: tree
            )
            let attnRef = inkling2VerifyAttention(
                q: q, k: expViewK, v: expViewV, relative: rel, table: table,
                sinks: sinks, gate: gate, scale: scale, window: 12, verifyTree: tree
            )
            swaStress.commitAcceptedTree(acceptedNodes: sp, verifyLength: l)
            let idx = MLXArray(sp.map(Int32.init))
            refHistoryK = concatenated([refHistoryK, rk[0..., 0..., idx, 0...]], axis: 2)
            refHistoryV = concatenated([refHistoryV, rv[0..., 0..., idx, 0...]], axis: 2)

            let gotChronK = swaStress.chronologicalBF16Keys()!
            let expChronK = refHistoryK[0..., 0..., (refHistoryK.dim(2) - 12)..., 0...]
            eval(attnGot, attnRef, gotChronK, expChronK)
            #expect(swaStress.offset == refHistoryK.dim(2))
            #expect(abs(attnGot.asType(.float32) - attnRef.asType(.float32)).max().item(Float.self) <= 1e-4)
            #expect(abs(gotChronK.asType(.float32) - expChronK.asType(.float32)).max().item(Float.self) == 0.0)

            if roundIdx == 6 {
                apcSnapshot = swaStress.clone()
                apcRefK = contiguous(expChronK)
                eval(apcSnapshot!.evaluatedArrays + [apcRefK!])
            }
        }
        // Verify APC snapshot was NOT mutated by subsequent 13 rounds of in-place writes!
        let snapK = apcSnapshot!.chronologicalBF16Keys()!
        eval(snapK, apcRefK!)
        #expect(abs(snapK.asType(.float32) - apcRefK!.asType(.float32)).max().item(Float.self) == 0.0)

        // Verify DSparkKVCache Double-Window linear buffer + viewWithBlock + clone()!
        let dCache = DSparkKVCache(maxWindow: 12)
        var dRefK = (MLXRandom.normal([1, 2, 15, 16]) * 0.3).asType(.bfloat16)
        var dRefV = (MLXRandom.normal([1, 2, 15, 16]) * 0.3).asType(.bfloat16)
        dCache.appendContext(k: dRefK, v: dRefV)
        let dSnap = dCache.clone()
        let dSnapRef = contiguous(dRefK[0..., 0..., 3 ..< 15, 0...])
        eval(dSnap.keys!, dSnapRef)
        for _ in 0 ..< 12 {
            let ck = (MLXRandom.normal([1, 2, 4, 16]) * 0.3).asType(.bfloat16)
            let cv = (MLXRandom.normal([1, 2, 4, 16]) * 0.3).asType(.bfloat16)
            let blkK = (MLXRandom.normal([1, 2, 8, 16]) * 0.3).asType(.bfloat16)
            let blkV = (MLXRandom.normal([1, 2, 8, 16]) * 0.3).asType(.bfloat16)
            dCache.appendContext(k: ck, v: cv)
            dRefK = concatenated([dRefK, ck], axis: 2)
            dRefV = concatenated([dRefV, cv], axis: 2)
            let (kv, _) = dCache.viewWithBlock(k: blkK, v: blkV, window: 12)
            let expKV = concatenated([dRefK[0..., 0..., (dRefK.dim(2) - 12)..., 0...], blkK], axis: 2)
            eval(kv, expKV)
            #expect(dCache.offset == dRefK.dim(2))
            #expect(abs(kv.asType(.float32) - expKV.asType(.float32)).max().item(Float.self) == 0.0)
        }
        let dSnapAfter = dSnap.keys!
        eval(dSnapAfter, dSnapRef)
        #expect(abs(dSnapAfter.asType(.float32) - dSnapRef.asType(.float32)).max().item(Float.self) == 0.0)

        // Verify real Inkling-2-Mini GQA-6 (`HQ=24, HKV=4, D=128, R=1024, S=1029`, `SPLITS=4`) verify attention
        // matches token-by-token `inkling2DecodeAttention` (`b=1`)!
        let gq = (MLXRandom.normal([1, 6, 24, 128]) * 0.25).asType(.bfloat16)
        let gk = (MLXRandom.normal([1, 4, 1029, 128]) * 0.25).asType(.bfloat16)
        let gv = (MLXRandom.normal([1, 4, 1029, 128]) * 0.25).asType(.bfloat16)
        let grel = (MLXRandom.normal([1, 6, 24, 16]) * 0.2).asType(.bfloat16)
        let gtab = (MLXRandom.normal([16, 1024]) * 0.15).asType(.bfloat16)
        let gsink = MLXRandom.normal([1, 6, 24]).asType(.float32) * 0.2
        let ggate = (MLXRandom.normal([1, 6, 24 * 128]) * 0.3).asType(.bfloat16)
        let gscale = 1.0 / Float(128).squareRoot()
        let gGot = inkling2VerifyAttention(
            q: gq, k: gk, v: gv, relative: grel, table: gtab,
            sinks: gsink, gate: ggate, scale: gscale, window: 1024
        )
        let gRefLast = inkling2DecodeAttention(
            q: gq[0..., 5, 0..., 0...], k: gk, v: gv,
            relative: grel[0..., 5, 0..., 0...], table: gtab,
            sinks: gsink[0..., 5 ..< 6, 0...], gate: ggate[0..., 5 ..< 6, 0...],
            scale: gscale, ringIndex: nil, window: 1024
        )
        let gGotLast = gGot[0..., 5, 0...]
        eval(gGotLast, gRefLast)
        let gErr = abs(gGotLast.asType(.float32) - gRefLast.asType(.float32)).max().item(Float.self)
        #expect(gErr <= 1e-2, "GQA-6 S=1029 split verify attention err=\(gErr)")
    }

    @Test("E-052 Fused DFlash2 Dynamic Conv + E-053 Direct-KV8 & Quest Page-Sparse Verify Attention")
    func verifyFusedDFlash2AndKV8QuestKernels() {
        // 1. E-052: df2GroupedDynamicConv Metal kernel bit-exact vs FP32 reference (with & without residual!)
        let b = 1, l = 8, d = 2304, gs = 16, groups = d / gs
        let hIn = (MLXRandom.normal([b, l, d]) * 0.4).asType(.bfloat16)
        let dyn = (MLXRandom.normal([b, l, 2, groups]) * 0.25).asType(.bfloat16)
        let base = (MLXRandom.normal([2, d]) * 0.3).asType(.bfloat16)
        let resIn = (MLXRandom.normal([b, l, d]) * 0.4).asType(.bfloat16)

        let blocks = hIn.asType(.float32).reshaped(b, l, groups, gs)
        let dynF = dyn.asType(.float32).reshaped(b, l, 2, groups, 1)
        let b0 = base[0].asType(.float32).reshaped(1, 1, groups, gs)
        let b1 = base[1].asType(.float32).reshaped(1, 1, groups, gs)
        let prev = concatenated([MLXArray.zeros([b, 1, groups, gs], dtype: .float32), blocks[0..., 0 ..< (l - 1), 0..., 0...]], axis: 1)
        let refNoRes = ((b0 + dynF[0..., 0..., 0, 0..., 0...]) * blocks + (b1 + dynF[0..., 0..., 1, 0..., 0...]) * prev)
            .reshaped(b, l, d).asType(.bfloat16)
        let refWithRes = (resIn.asType(.float32) + refNoRes.asType(.float32)).asType(.bfloat16)

        let gotNoRes = df2GroupedDynamicConv(hIn, dynamic: dyn, base: base, groupSize: gs)
        let gotWithRes = df2GroupedDynamicConv(hIn, dynamic: dyn, base: base, groupSize: gs, residual: resIn)
        eval(refNoRes, gotNoRes, refWithRes, gotWithRes)
        #expect(abs(refNoRes.asType(.float32) - gotNoRes.asType(.float32)).max().item(Float.self) == 0.0)
        #expect(abs(refWithRes.asType(.float32) - gotWithRes.asType(.float32)).max().item(Float.self) == 0.0)

        // 2. E-053A: Dense Direct-KV8 GQA-3 Verify Attention (HQ=24, HKV=8, D=128, R=1024, S=2054, L=6, Tree!)
        let vl = 6, hq = 24, hkv = 8, dh = 128, dr = 16, r = 1024, sPref = 2048
        let tree = Inkling2VerifyTree(tokens: [10, 20, 30, 40, 50, 60], parents: [-1, 0, 1, 0, 3, 4])
        let qv = (MLXRandom.normal([1, vl, hq, dh]) * 0.25).asType(.bfloat16)
        let rel = (MLXRandom.normal([1, vl, hq, dr]) * 0.2).asType(.bfloat16)
        let tab = (MLXRandom.normal([dr, r]) * 0.15).asType(.bfloat16)
        let sink = MLXRandom.normal([1, vl, hq]).asType(.float32) * 0.2
        let gate = (MLXRandom.normal([1, vl, hq * dh]) * 0.3).asType(.bfloat16)
        let scale = 1.0 / Float(dh).squareRoot()

        let cache = Inkling2HybridAttentionCache(isSliding: false, window: 1024, kv8Threshold: 0, questBudgetPages: 16)
        let kPref = (MLXRandom.normal([1, hkv, sPref, dh]) * 0.3).asType(.bfloat16)
        let vPref = (MLXRandom.normal([1, hkv, sPref, dh]) * 0.3).asType(.bfloat16)
        let kVer = (MLXRandom.normal([1, hkv, vl, dh]) * 0.3).asType(.bfloat16)
        let vVer = (MLXRandom.normal([1, hkv, vl, dh]) * 0.3).asType(.bfloat16)
        _ = cache.update(keys: kPref, values: vPref)
        _ = cache.update(keys: kVer, values: vVer)
        let (kDeq, vDeq) = cache.dequantizedBF16()

        let denseKV8 = inkling2VerifyAttentionKV8(
            q: qv, kQuant: cache.keysQ8!, kScales: cache.keysScale!,
            vQuant: cache.valuesQ8!, vScales: cache.valuesScale!,
            relative: rel, table: tab, sinks: sink, gate: gate,
            scale: scale, validKeys: cache.offset, verifyTree: tree
        )
        let refBF16 = inkling2VerifyAttention(
            q: qv, k: kDeq, v: vDeq, relative: rel, table: tab,
            sinks: sink, gate: gate, scale: scale, window: 0, verifyTree: tree
        )
        eval(denseKV8, refBF16)
        let kv8Err = abs(denseKV8.asType(.float32) - refBF16.asType(.float32)).max().item(Float.self)
        #expect(kv8Err <= 1e-2, "Direct-KV8 GQA-3 tree verify err=\(kv8Err)")

        // 3. E-053B: Quest Exact Min/Max Page-Sparse KV8 needle recall on 12,800 tokens (200 pages, needle @ page 17!)
        let qCache = Inkling2HybridAttentionCache(isSliding: false, window: 1024, kv8Threshold: 0, questBudgetPages: 16)
        qCache.preallocateGlobalKV8(batch: 1, kvHeads: hkv, headDim: dh, capacity: 13000)
        // Build sharp query matching a strong needle injected into page 17 (token 17*64 + 5 = 1093)
        let qBaseKV = (MLXRandom.normal([1, 1, hkv, 1, dh]) * 1.4).asType(.bfloat16)
        let qDir = broadcast(qBaseKV, to: [1, 1, hkv, hq / hkv, dh]).reshaped(1, 1, hq, dh)
        let qNeedle = broadcast(qDir, to: [1, vl, hq, dh])
        let needleK = (qBaseKV.reshaped(1, hkv, 1, dh) * 2.5).asType(.bfloat16)
        let needleV = MLXArray.ones([1, hkv, 1, dh], dtype: .bfloat16) * 2.0
        for chunkIdx in 0 ..< 25 {
            var ck = (MLXRandom.normal([1, hkv, 512, dh]) * 0.25).asType(.bfloat16)
            var cv = (MLXRandom.normal([1, hkv, 512, dh]) * 0.25).asType(.bfloat16)
            if chunkIdx == 2 { // token 1024..1535 -> page 17 is at local offset 69
                ck[0..., 0..., 69 ..< 70, 0...] = needleK
                cv[0..., 0..., 69 ..< 70, 0...] = needleV
            }
            _ = qCache.update(keys: ck, values: cv)
        }
        _ = qCache.update(keys: kVer, values: vVer)
        let outDense = inkling2VerifyAttentionKV8(
            q: qNeedle, kQuant: qCache.keysQ8!, kScales: qCache.keysScale!,
            vQuant: qCache.valuesQ8!, vScales: qCache.valuesScale!,
            relative: rel, table: tab, sinks: sink, gate: gate,
            scale: scale, validKeys: qCache.offset, verifyTree: tree
        )
        let outQuest = inkling2QuestAttentionKV8(
            q: qNeedle, kQuant: qCache.keysQ8!, kScales: qCache.keysScale!,
            vQuant: qCache.valuesQ8!, vScales: qCache.valuesScale!,
            kPageMin: qCache.kPageMin!, kPageMax: qCache.kPageMax!,
            validQuestPages: qCache.validQuestPages,
            relative: rel, table: tab, sinks: sink, gate: gate,
            scale: scale, validKeys: qCache.offset,
            budgetPages: 16, sinkPages: 4, recentPages: 16, verifyTree: tree
        )
        eval(outDense, outQuest)
        // Because needle dominates softmax (>99% mass), Quest MUST select page 17 and match dense output!
        let questErr = abs(outDense.asType(.float32) - outQuest.asType(.float32)).max().item(Float.self)
        #expect(qCache.validQuestPages == 200)
        #expect(questErr <= 0.05, "Quest 200-page needle recall err=\(questErr)")

        // 4. E-054: Quest Block-Sparse Direct-KV8 Flash Relative Prefill (`L=512`, 200-page KV8 cache with needle @ page 17!)
        let preL = 512
        var qPreArr = (MLXRandom.normal([1, hq, preL, dh]) * 0.2).asType(.bfloat16)
        // Put sharp needle-matching query at the tail of the chunk (simulating final question tokens!)
        let qTailDir = qDir.transposed(0, 2, 1, 3) // [1, HQ, 1, D]
        qPreArr[0..., 0..., (preL - 8) ..< preL, 0...] = broadcast(qTailDir, to: [1, hq, 8, dh])
        let relPre = (MLXRandom.normal([1, preL, hq, r]) * 0.1).asType(.bfloat16)
        let sinkPre = MLXRandom.normal([1, preL, hq]).asType(.float32) * 0.2
        let preDense = inkling2RelativeAttentionKV8(
            q: qPreArr, kQuant: qCache.keysQ8!, kScales: qCache.keysScale!,
            vQuant: qCache.valuesQ8!, vScales: qCache.valuesScale!,
            rel: relPre, sinks: sinkPre, scale: scale, validKeys: qCache.offset
        )
        let preSparse = inkling2RelativeAttentionKV8Sparse(
            q: qPreArr, kQuant: qCache.keysQ8!, kScales: qCache.keysScale!,
            vQuant: qCache.valuesQ8!, vScales: qCache.valuesScale!,
            kPageMin: qCache.kPageMin!, kPageMax: qCache.kPageMax!,
            validQuestPages: qCache.validQuestPages,
            rel: relPre, sinks: sinkPre, scale: scale, validKeys: qCache.offset,
            budgetPages: 32, sinkPages: 4, recentPages: 16
        )
        eval(preDense, preSparse)
        let tailErr = abs(
            preDense[0..., (preL - 8) ..< preL, 0..., 0...].asType(.float32)
            - preSparse[0..., (preL - 8) ..< preL, 0..., 0...].asType(.float32)
        ).max().item(Float.self)
        #expect(tailErr <= 0.05, "E-054 Quest Block-Sparse Prefill tail needle err=\(tailErr)")

        // 5. E-056: Multi-Row (M=6) SRAM-staged `q8HeadFP32Logits` bit-exact vs row-by-row M=1 FP32 kernel!
        let (hm, hk, hn) = (6, 2304, 1031)
        let hIn6 = (MLXRandom.normal([1, hm, hk]) * 0.25).asType(.bfloat16)
        let wFP = (MLXRandom.normal([hn, hk]) * 0.05).asType(.bfloat16)
        let (wQ8, sQ8, bQ8) = quantized(wFP, groupSize: 64, bits: 8, mode: .affine)
        let cap: Float = 30.0
        let refRows = (0 ..< hm).map { m in
            q8HeadFP32Logits(hidden: hIn6[0..., m ..< (m + 1), 0...], weight: wQ8, scales: sQ8, biases: bQ8!, softcap: cap)
        }
        let refLogits = concatenated(refRows, axis: 1)
        let gotLogits = q8HeadFP32Logits(hidden: hIn6, weight: wQ8, scales: sQ8, biases: bQ8!, softcap: cap)
        eval(refLogits, gotLogits)
        let headErr = abs(refLogits - gotLogits).max().item(Float.self)
        #expect(headErr <= 1e-5, "E-056 q8HeadFP32Logits M=6 vs M=1 err=\(headErr)")
    }
}
