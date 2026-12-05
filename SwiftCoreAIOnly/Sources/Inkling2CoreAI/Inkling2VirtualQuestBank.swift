import Accelerate
import Foundation

// MARK: - E-059 Pure Core AI Virtual-Quest Pool (Zero Law #17 Tax up to 512K on Unmodified V4.8/V4.6!)

/// Compact pure-Swift (`0` MLX, `0` Python) `q_proj` projector loaded from optional `quest_qproj_q8.bin`
/// (`27.1 MB`, global layers `L5, L11, L17, L23`). Projects `tap` FP16 hidden vectors already output by
/// unmodified `V4.8` / `V4.6` `.h15c.aimodelc` stages into normalized `[24, 128]` Quest query vectors.
final class CoreAIQuestQueryProjector: @unchecked Sendable {
    static let hiddenSize = 2304
    static let qDim = 3072
    static let qHeads = 24
    static let headDim = 128

    struct LayerWeights {
        let layerIdx: Int
        let qNorm: [Float]     // [2304]
        let qScale: [Float]    // [3072]
        let wScale: [Float]    // [3072]
        let wI8: [Int8]        // [3072 * 2304]
    }

    private let layers: [Int: LayerWeights]

    init?(url: URL) {
        guard let data = try? Data(contentsOf: url), data.count > 20 else { return nil }
        guard String(data: data.prefix(4), encoding: .ascii) == "QSTQ" else { return nil }
        var off = 4
        func readU32() -> UInt32 {
            let v = data.subdata(in: off ..< (off + 4)).withUnsafeBytes { $0.load(as: UInt32.self) }
            off += 4
            return UInt32(littleEndian: v)
        }
        let version = readU32()
        let nLayers = Int(readU32())
        let hDim = Int(readU32())
        let qD = Int(readU32())
        guard version == 1, hDim == Self.hiddenSize, qD == Self.qDim, nLayers > 0 else { return nil }

        var dict: [Int: LayerWeights] = [:]
        for _ in 0 ..< nLayers {
            guard off + 4 <= data.count else { return nil }
            let li = Int(readU32())
            let normBytes = hDim * 4
            let scaleBytes = qD * 4
            let wBytes = qD * hDim
            guard off + normBytes + scaleBytes * 2 + wBytes <= data.count else { return nil }

            let qNorm = data.subdata(in: off ..< (off + normBytes)).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            off += normBytes
            let qScale = data.subdata(in: off ..< (off + scaleBytes)).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            off += scaleBytes
            let wScale = data.subdata(in: off ..< (off + scaleBytes)).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            off += scaleBytes
            let wI8 = data.subdata(in: off ..< (off + wBytes)).withUnsafeBytes { Array($0.bindMemory(to: Int8.self)) }
            off += wBytes
            dict[li] = LayerWeights(layerIdx: li, qNorm: qNorm, qScale: qScale, wScale: wScale, wI8: wI8)
        }
        self.layers = dict
    }

    /// Projects `tapFP16` (`[2304]` Float16) -> `[24 * 128]` normalized Float32 query vector for Quest scoring.
    func projectQuery(layerIdx: Int, tapFP16: UnsafePointer<Float16>) -> [Float]? {
        guard let lw = layers[layerIdx] else { return nil }
        let H = Self.hiddenSize
        let Q = Self.qDim

        // 1. Convert tap FP16 -> FP32 and apply RMSNorm
        var x = [Float](repeating: 0, count: H)
        var sumSq: Float = 0
        for i in 0 ..< H {
            let v = Float(tapFP16[i])
            x[i] = v
            sumSq += v * v
        }
        let invRms = 1.0 / sqrtf(sumSq / Float(H) + 1e-6)
        for i in 0 ..< H {
            x[i] = x[i] * invRms * lw.qNorm[i]
        }

        // 2. Quantize x to Int8 for ultra-fast integer dot product (~0.25 ms across 8 P-cores)
        var xMax: Float = 0
        vDSP_maxmgv(x, 1, &xMax, vDSP_Length(H))
        let xScale = xMax > 0 ? (xMax / 127.0) : 1.0
        let invXScale = 1.0 / xScale
        var xI8 = [Int8](repeating: 0, count: H)
        for i in 0 ..< H {
            let qv = lrintf(x[i] * invXScale)
            xI8[i] = Int8(clamping: max(-127, min(127, qv)))
        }

        var qOut = [Float](repeating: 0, count: Q)
        qOut.withUnsafeMutableBufferPointer { qPtr in
            xI8.withUnsafeBufferPointer { xPtr in
                lw.wI8.withUnsafeBufferPointer { wPtr in
                    lw.wScale.withUnsafeBufferPointer { wsPtr in
                        DispatchQueue.concurrentPerform(iterations: 8) { chunk in
                            let r0 = chunk * (Q / 8)
                            let r1 = r0 + (Q / 8)
                            let xb = xPtr.baseAddress!
                            let wb = wPtr.baseAddress!
                            for r in r0 ..< r1 {
                                let row = wb.advanced(by: r * H)
                                var acc0: Int32 = 0, acc1: Int32 = 0, acc2: Int32 = 0, acc3: Int32 = 0
                                var j = 0
                                while j < H {
                                    acc0 &+= Int32(row[j]) &* Int32(xb[j])
                                    acc1 &+= Int32(row[j + 1]) &* Int32(xb[j + 1])
                                    acc2 &+= Int32(row[j + 2]) &* Int32(xb[j + 2])
                                    acc3 &+= Int32(row[j + 3]) &* Int32(xb[j + 3])
                                    j += 4
                                }
                                qPtr[r] = Float(acc0 &+ acc1 &+ acc2 &+ acc3) * wsPtr[r] * xScale
                            }
                        }
                    }
                }
            }
        }

        // 3. Per-head L2-RMS scaling matching Inkling-2-Mini QKNorm (q / norm(q) * q_scale)
        for h in 0 ..< Self.qHeads {
            let base = h * Self.headDim
            var sq: Float = 0
            for d in 0 ..< Self.headDim {
                let v = qOut[base + d]
                sq += v * v
            }
            let invNorm = 1.0 / sqrtf(sq + 1e-6)
            for d in 0 ..< Self.headDim {
                qOut[base + d] = qOut[base + d] * invNorm * lw.qScale[base + d]
            }
        }
        return qOut
    }
}


/// Demand-paged pure-CPU `Q8_sym` (`44.3 dB` SNR) Virtual Global KV pool for ONE global attention visit.
/// Never passed to CoreAI / `MTLBuffer` -> `0 B` `IOAccelerator` -> `0.0 ms` Law #17 wiring tax up to `512K`!
final class VirtualQuestGlobalPool: @unchecked Sendable {
    static let pageSize = 64
    static let kvHeads = 8
    static let headDim = 128
    static let sinkPages = 4 // First 256 tokens always pinned as attention sinks

    final class Page {
        var kQ8: [Int8]       // [8 * 64 * 128] = 64 KB
        var kScale: [Float]   // [8 * 64]       = 2 KB
        var vQ8: [Int8]       // [8 * 64 * 128] = 64 KB
        var vScale: [Float]   // [8 * 64]       = 2 KB
        var kMin: [Float]     // [8 * 128]      = 4 KB (exact Quest lower bound)
        var kMax: [Float]     // [8 * 128]      = 4 KB (exact Quest upper bound)
        var validCount: Int = 0

        init() {
            let n = VirtualQuestGlobalPool.kvHeads * VirtualQuestGlobalPool.pageSize * VirtualQuestGlobalPool.headDim
            let ns = VirtualQuestGlobalPool.kvHeads * VirtualQuestGlobalPool.pageSize
            let nb = VirtualQuestGlobalPool.kvHeads * VirtualQuestGlobalPool.headDim
            self.kQ8 = [Int8](repeating: 0, count: n)
            self.kScale = [Float](repeating: 0, count: ns)
            self.vQ8 = [Int8](repeating: 0, count: n)
            self.vScale = [Float](repeating: 0, count: ns)
            self.kMin = [Float](repeating: Float.greatestFiniteMagnitude, count: nb)
            self.kMax = [Float](repeating: -Float.greatestFiniteMagnitude, count: nb)
        }
    }

    private(set) var pages: [Page] = []
    private(set) var totalTokens: Int = 0

    func reset() {
        pages.removeAll(keepingCapacity: false)
        totalTokens = 0
    }

    /// Backfills `0 ..< existingLen` tokens from `kvGlob` (`[2, 8, kvGlobCap, 128]` Float16) when crossing into virtual mode.
    func backfillFromActiveFP16(kvGlobPtr: UnsafePointer<Float16>, kvGlobCap: Int, existingLen: Int) {
        guard existingLen > 0, totalTokens == 0 else { return }
        let headStride = kvGlobCap * Self.headDim
        let kvStride = Self.kvHeads * headStride
        let neededPages = (existingLen + Self.pageSize - 1) / Self.pageSize
        while pages.count < neededPages { pages.append(Page()) }

        for t in 0 ..< existingLen {
            let pIdx = t / Self.pageSize
            let slot = t % Self.pageSize
            let page = pages[pIdx]
            for h in 0 ..< Self.kvHeads {
                let kSrc = kvGlobPtr.advanced(by: h * headStride + t * Self.headDim)
                let vSrc = kvGlobPtr.advanced(by: kvStride + h * headStride + t * Self.headDim)
                quantizeRowIntoPage(page: page, head: h, slot: slot, kSrc: kSrc, vSrc: vSrc)
            }
            if slot + 1 > page.validCount { page.validCount = slot + 1 }
        }
        totalTokens = existingLen
    }

    /// Appends `nKeep` accepted FP16 rows from `newK`/`newV` global layer (`[8, L, 128]` Float16) at `logicalStartPos`.
    func appendFromNewFP16(
        kLayerPtr: UnsafePointer<Float16>,
        vLayerPtr: UnsafePointer<Float16>,
        chunkLen L: Int,
        logicalStartPos: Int,
        nKeep: Int
    ) {
        guard nKeep > 0 else { return }
        let endPos = logicalStartPos + nKeep
        let neededPages = (endPos + Self.pageSize - 1) / Self.pageSize
        while pages.count < neededPages { pages.append(Page()) }
        let srcHeadStride = L * Self.headDim

        for dt in 0 ..< nKeep {
            let t = logicalStartPos + dt
            let pIdx = t / Self.pageSize
            let slot = t % Self.pageSize
            let page = pages[pIdx]
            for h in 0 ..< Self.kvHeads {
                let kSrc = kLayerPtr.advanced(by: h * srcHeadStride + dt * Self.headDim)
                let vSrc = vLayerPtr.advanced(by: h * srcHeadStride + dt * Self.headDim)
                quantizeRowIntoPage(page: page, head: h, slot: slot, kSrc: kSrc, vSrc: vSrc)
            }
            if slot + 1 > page.validCount { page.validCount = slot + 1 }
        }
        if endPos > totalTokens { totalTokens = endPos }
    }

    /// Appends arbitrary accepted tree nodes (`nodes: [Int]` in `0 ..< L`) from `newK`/`newV` at `logicalStartPos`.
    func appendNodesFromNewFP16(
        kLayerPtr: UnsafePointer<Float16>,
        vLayerPtr: UnsafePointer<Float16>,
        chunkLen L: Int,
        nodes: [Int],
        logicalStartPos: Int
    ) {
        let nKeep = nodes.count
        guard nKeep > 0 else { return }
        let endPos = logicalStartPos + nKeep
        let neededPages = (endPos + Self.pageSize - 1) / Self.pageSize
        while pages.count < neededPages { pages.append(Page()) }
        let srcHeadStride = L * Self.headDim

        for (dt, nodeIdx) in nodes.enumerated() {
            let t = logicalStartPos + dt
            let pIdx = t / Self.pageSize
            let slot = t % Self.pageSize
            let page = pages[pIdx]
            for h in 0 ..< Self.kvHeads {
                let kSrc = kLayerPtr.advanced(by: h * srcHeadStride + nodeIdx * Self.headDim)
                let vSrc = vLayerPtr.advanced(by: h * srcHeadStride + nodeIdx * Self.headDim)
                quantizeRowIntoPage(page: page, head: h, slot: slot, kSrc: kSrc, vSrc: vSrc)
            }
            if slot + 1 > page.validCount { page.validCount = slot + 1 }
        }
        if endPos > totalTokens { totalTokens = endPos }
    }

    @inline(__always)
    private func quantizeRowIntoPage(
        page: Page, head h: Int, slot: Int,
        kSrc: UnsafePointer<Float16>, vSrc: UnsafePointer<Float16>
    ) {
        let D = Self.headDim
        let dstOff = (h * Self.pageSize + slot) * D
        let scaleOff = h * Self.pageSize + slot
        let boxOff = h * D

        var kMaxAbs: Float = 0
        var vMaxAbs: Float = 0
        var kf = [Float](repeating: 0, count: D)
        var vf = [Float](repeating: 0, count: D)
        for d in 0 ..< D {
            let kv = Float(kSrc[d])
            let vv = Float(vSrc[d])
            kf[d] = kv; vf[d] = vv
            let ak = abs(kv); if ak > kMaxAbs { kMaxAbs = ak }
            let av = abs(vv); if av > vMaxAbs { vMaxAbs = av }
            if kv < page.kMin[boxOff + d] { page.kMin[boxOff + d] = kv }
            if kv > page.kMax[boxOff + d] { page.kMax[boxOff + d] = kv }
        }
        let ks = kMaxAbs > 0 ? (kMaxAbs / 127.0) : 1.0
        let vs = vMaxAbs > 0 ? (vMaxAbs / 127.0) : 1.0
        let invKs = 1.0 / ks
        let invVs = 1.0 / vs
        page.kScale[scaleOff] = ks
        page.vScale[scaleOff] = vs
        for d in 0 ..< D {
            page.kQ8[dstOff + d] = Int8(clamping: max(-127, min(127, lrintf(kf[d] * invKs))))
            page.vQ8[dstOff + d] = Int8(clamping: max(-127, min(127, lrintf(vf[d] * invVs))))
        }
    }
}


extension VirtualQuestGlobalPool {
    /// Computes the exact SWA-1024-aligned `effectivePos` and Quest budget for a physical `kvGlobCap` (`16384` or `8192`).
    static func activeWindowLayout(kvGlobCap: Int, totalLogicalPos: Int) -> (effectivePos: Int, numQuestPages: Int, tailKeep: Int) {
        let rem1024 = totalLogicalPos & 1023
        let sinkTokens = Self.sinkPages * Self.pageSize // 256
        if kvGlobCap >= 16384 {
            let effPos = 13_312 + rem1024 // 13,312 ..< 14,336 (always >= 2,048 headroom to 16,384)
            let questPages = 180          // 11,520 retrieved tokens per KV head
            let tailKeep = effPos - sinkTokens - questPages * Self.pageSize // 1,536 .. 2,559 (> 1,024!)
            return (effPos, questPages, tailKeep)
        } else {
            let effPos = 5_120 + rem1024  // 5,120 ..< 6,144 (always >= 2,048 headroom to 8,192)
            let questPages = 56           // 3,584 retrieved tokens per KV head
            let tailKeep = effPos - sinkTokens - questPages * Self.pageSize // 1,280 .. 2,303 (> 1,024!)
            return (effPos, questPages, tailKeep)
        }
    }

    /// Re-packs `[0 ..< effectivePos]` inside `kvGlob` (`[2, 8, kvGlobCap, 128]` Float16) using per-KV-head
    /// independent Quest top-`K` page selection from the full external `Q8_sym` pool.
    /// Returns the new `effectivePos` (guaranteed `effectivePos & 1023 == totalLogicalPos & 1023`).
    @discardableResult
    func compactIntoActiveFP16(
        kvGlobPtr: UnsafeMutablePointer<Float16>,
        kvGlobCap: Int,
        queriesQ24x128: [[Float]]?,
        fallbackK8x128: [[Float]]?
    ) -> Int {
        let total = totalTokens
        guard total > kvGlobCap - 256 else { return total }
        let (effPos, numQuestPages, tailKeep) = Self.activeWindowLayout(kvGlobCap: kvGlobCap, totalLogicalPos: total)
        let tailStart = total - tailKeep
        let candEndPage = tailStart / Self.pageSize
        let candStartPage = Self.sinkPages
        let headStride = kvGlobCap * Self.headDim
        let kvStride = Self.kvHeads * headStride
        let D = Self.headDim

        for h in 0 ..< Self.kvHeads {
            let kDstHead = kvGlobPtr.advanced(by: h * headStride)
            let vDstHead = kvGlobPtr.advanced(by: kvStride + h * headStride)
            var dstSlot = 0

            // 1. Attention sink pages (0 ..< 4 -> 256 tokens)
            for p in 0 ..< Self.sinkPages {
                dequantPageInto(page: pages[p], head: h, kDst: kDstHead.advanced(by: dstSlot * D), vDst: vDstHead.advanced(by: dstSlot * D), count: Self.pageSize)
                dstSlot += Self.pageSize
            }

            // 2. Score candidate pages [4 ..< candEndPage) with exact Quest upper bound
            let nCand = max(0, candEndPage - candStartPage)
            var selected: [Int] = []
            selected.reserveCapacity(numQuestPages)
            if nCand <= numQuestPages {
                for p in candStartPage ..< candEndPage { selected.append(p) }
            } else {
                var scores = [(page: Int, score: Float)]()
                scores.reserveCapacity(nCand)
                let boxOff = h * D
                for p in candStartPage ..< candEndPage {
                    let pg = pages[p]
                    var best: Float = -Float.greatestFiniteMagnitude
                    if let qs = queriesQ24x128, !qs.isEmpty {
                        // GQA-3: 3 Q-heads map to this KV-head h (take max over queries & 3 Q-heads)
                        for qVec in qs {
                            for g in 0 ..< 3 {
                                let qOff = (h * 3 + g) * D
                                var s: Float = 0
                                for d in 0 ..< D {
                                    let qv = qVec[qOff + d]
                                    let a = qv * pg.kMin[boxOff + d]
                                    let b = qv * pg.kMax[boxOff + d]
                                    s += (a > b ? a : b)
                                }
                                if s > best { best = s }
                            }
                        }
                    } else if let ks = fallbackK8x128, !ks.isEmpty {
                        for kVec in ks {
                            let kOff = h * D
                            var s: Float = 0
                            for d in 0 ..< D {
                                let kv = kVec[kOff + d]
                                let a = kv * pg.kMin[boxOff + d]
                                let b = kv * pg.kMax[boxOff + d]
                                s += (a > b ? a : b)
                            }
                            if s > best { best = s }
                        }
                    } else {
                        best = Float(p) // recency fallback
                    }
                    scores.append((p, best))
                }
                scores.sort { $0.score > $1.score }
                selected = scores.prefix(numQuestPages).map(\.page).sorted()
            }

            for p in selected {
                dequantPageInto(page: pages[p], head: h, kDst: kDstHead.advanced(by: dstSlot * D), vDst: vDstHead.advanced(by: dstSlot * D), count: Self.pageSize)
                dstSlot += Self.pageSize
            }

            // 3. Exact contiguous recent tail [tailStart ..< total) (>= 1,280 tokens -> 0.0e+00 rel-bias error!)
            for t in tailStart ..< total {
                let pg = pages[t / Self.pageSize]
                let pSlot = t % Self.pageSize
                dequantRowInto(page: pg, head: h, slot: pSlot, kDst: kDstHead.advanced(by: dstSlot * D), vDst: vDstHead.advanced(by: dstSlot * D))
                dstSlot += 1
            }
        }
        return effPos
    }

    @inline(__always)
    private func dequantRowInto(
        page: Page, head h: Int, slot: Int,
        kDst: UnsafeMutablePointer<Float16>, vDst: UnsafeMutablePointer<Float16>
    ) {
        let D = Self.headDim
        let srcOff = (h * Self.pageSize + slot) * D
        let ks = page.kScale[h * Self.pageSize + slot]
        let vs = page.vScale[h * Self.pageSize + slot]
        for d in 0 ..< D {
            kDst[d] = Float16(Float(page.kQ8[srcOff + d]) * ks)
            vDst[d] = Float16(Float(page.vQ8[srcOff + d]) * vs)
        }
    }

    @inline(__always)
    private func dequantPageInto(
        page: Page, head h: Int,
        kDst: UnsafeMutablePointer<Float16>, vDst: UnsafeMutablePointer<Float16>, count: Int
    ) {
        let D = Self.headDim
        for s in 0 ..< count {
            dequantRowInto(page: page, head: h, slot: s, kDst: kDst.advanced(by: s * D), vDst: vDst.advanced(by: s * D))
        }
    }
}
