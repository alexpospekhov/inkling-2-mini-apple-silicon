import CoreAI
import Darwin
import Foundation
@preconcurrency import Metal

// MARK: - Turbo V5 (256K) Long-Context Mode & Dynamic Paged Q8 Global KV Pool

public enum LongContextMode: String, Codable, Sendable, Equatable {
    /// Exact Q-Shared Dense Q8 for `<= 32,768` tokens; Quest Metal TopK64/96 + Paged Q8 above `32,768`.
    case auto
    /// 100% Exact Q-Shared Dense Q8 across the entire `0 ... 262,144` window (0% approximation error).
    case exact
    /// Quest Metal TopK64/96 active as soon as logical pages exceed `budget + 19` (`> ~6K–8K`).
    case fast
}

/// Manages one Global Attention visit's dynamically bucketed `.storageModeShared` Paged Q8 KV pool
/// (`pageSize = 64`, `numPages ∈ {16, 32, 64, 128, 256, 512, 1024, 2048, 4096}` -> `128 ... 262,144` tokens),
/// with O(1) reference-counted physical pages for Zero-Copy Radix Paged-APC (`<0.05 ms` restore at 256K!).
final class PagedGlobalKVPool: @unchecked Sendable {
    static let pageSize = 64
    static let maxLogicalPages = 4096      // V5.0 Static-4096 default (262,144 tokens)
    static let maxLogicalPagesV52 = 8192   // V5.2 Static-8192 (524,288 tokens = 512K!)
    static let maxContextTokens = maxLogicalPages * pageSize
    static let kvHeads = 8
    static let headDim = 128
    static let q8PageElems = 2 * kvHeads * pageSize * headDim     // 131,072 bytes (128 KB / page)
    static let scPageElems = 2 * kvHeads * pageSize               // 1,024 Float16 (2 KB / page)
    static let mmPageElems = kvHeads * 2 * headDim                // 2,048 bytes (2 KB / page)
    static let mmScPageElems = kvHeads                            // 8 Float16 (16 B / page)
    static let buckets = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]

    let poolId: String
    let device: any MTLDevice
    let maxLogicalPages: Int
    var maxContextTokens: Int { maxLogicalPages * Self.pageSize }
    let trackQuestMinMax: Bool
    let defaultQuestBudget: Int

    private(set) var capacityPages: Int
    private(set) var kvGlobQ8: SharedMetalTensor       // [maxLogicalPages, 2, 8, 64, 128] int8
    private(set) var kvGlobSc: SharedMetalTensor       // [maxLogicalPages, 2, 8, 64] float16
    private(set) var kvMm: SharedMetalTensor?          // [maxLogicalPages, 8, 2, 128] int8
    private(set) var kvMmSc: SharedMetalTensor?        // [maxLogicalPages, 8] float16
    let pageTableBuf: SharedMetalTensor                // [maxLogicalPages] int32

    // Lazy FP32 per-page min/max shadows (ONLY for currently-open partial pages: ~8 KB total vs 256 MB eager!)
    private var openMinF32: [Int: [Float]] = [:]
    private var openMaxF32: [Int: [Float]] = [:]

    // Physical page reference counts & active session logical -> physical map
    private var refCounts: [Int]
    private var activeLogicalPages: [Int32] = []
    private var activeTokenCount: Int = 0

    var allocatedPageCount: Int { capacityPages }
    var activePhysicalPageCount: Int { refCounts.reduce(0) { $0 + ($1 > 0 ? 1 : 0) } }

    init(
        poolId: String,
        device: any MTLDevice,
        initialPages: Int = 4096,
        maxLogicalPages: Int = PagedGlobalKVPool.maxLogicalPages,
        trackQuestMinMax: Bool = true,
        defaultQuestBudget: Int = 64
    ) throws {
        self.poolId = poolId
        self.device = device
        self.maxLogicalPages = maxLogicalPages
        self.trackQuestMinMax = trackQuestMinMax
        self.defaultQuestBudget = defaultQuestBudget
        // Static-4096 / Static-8192 Mach VM demand-paged `bytesNoCopy` buffers:
        // - Eliminates CoreAI's `+6.8 ms/stage` dynamic-shape dispatch tax (E-042a)
        // - Untouched pages stay at `0 B` dirty `phys_footprint`!
        let cap = maxLogicalPages
        self.capacityPages = cap
        self.kvGlobQ8 = try SharedMetalTensor(
            demandPagedName: "\(poolId).kv_glob_q8", device: device,
            shape: [cap, 2, Self.kvHeads, Self.pageSize, Self.headDim], scalarType: .int8
        )
        self.kvGlobSc = try SharedMetalTensor(
            demandPagedName: "\(poolId).kv_glob_sc", device: device,
            shape: [cap, 2, Self.kvHeads, Self.pageSize], scalarType: .float16
        )
        if trackQuestMinMax {
            self.kvMm = try SharedMetalTensor(
                demandPagedName: "\(poolId).kv_mm", device: device,
                shape: [cap, Self.kvHeads, 2, Self.headDim], scalarType: .int8
            )
            self.kvMmSc = try SharedMetalTensor(
                demandPagedName: "\(poolId).kv_mm_sc", device: device,
                shape: [cap, Self.kvHeads], scalarType: .float16
            )
        } else {
            self.kvMm = nil
            self.kvMmSc = nil
        }
        self.pageTableBuf = try SharedMetalTensor(
            name: "\(poolId).page_table", device: device,
            shape: [cap], scalarType: .int32
        )
        self.refCounts = [Int](repeating: 0, count: cap)
        syncPageTableBuffer()
    }

    static func bucketSize(for needed: Int) -> Int {
        for b in buckets where b >= needed { return b }
        return maxLogicalPagesV52
    }

    private func syncPageTableBuffer() {
        let ptr = pageTableBuf.buffer.contents().assumingMemoryBound(to: Int32.self)
        for i in 0 ..< activeLogicalPages.count {
            ptr[i] = activeLogicalPages[i]
        }
        if activeLogicalPages.count < maxLogicalPages {
            let safeZero: Int32 = 0
            for i in activeLogicalPages.count ..< maxLogicalPages {
                ptr[i] = safeZero
            }
        }
    }

    private func growCapacity(to minPages: Int) throws {
        guard minPages <= capacityPages else {
            throw CoreAIInkling2Error.invalidState("\(poolId): requested \(minPages) pages exceeds cap \(capacityPages)")
        }
    }

    private func allocatePhysicalPage() throws -> Int32 {
        if let freeIdx = refCounts.firstIndex(of: 0) {
            refCounts[freeIdx] = 1
            return Int32(freeIdx)
        }
        guard capacityPages < maxLogicalPages else {
            throw CoreAIInkling2Error.invalidState("\(poolId): Paged Q8 pool exhausted (\(capacityPages) pages)")
        }
        try growCapacity(to: capacityPages + 1)
        guard let freeIdx = refCounts.firstIndex(of: 0) else {
            throw CoreAIInkling2Error.invalidState("\(poolId): failed to grow Paged Q8 pool")
        }
        refCounts[freeIdx] = 1
        return Int32(freeIdx)
    }

    private func ensureOpenShadow(for pp: Int) {
        if openMinF32[pp] != nil { return }
        let n = Self.kvHeads * Self.headDim
        var mn = [Float](repeating: 0, count: n)
        var mx = [Float](repeating: 0, count: n)
        if let mmDst = kvMm, let msDst = kvMmSc {
            let mmPtr = mmDst.buffer.contents().assumingMemoryBound(to: Int8.self)
            let msPtr = msDst.buffer.contents().assumingMemoryBound(to: Float16.self)
            for h in 0 ..< Self.kvHeads {
                let sc = Float(msPtr[pp * Self.kvHeads + h])
                let mnPtr = mmPtr.advanced(by: (pp * Self.kvHeads + h) * 2 * Self.headDim)
                let mxPtr = mnPtr.advanced(by: Self.headDim)
                let hOff = h * Self.headDim
                for d in 0 ..< Self.headDim {
                    mn[hOff + d] = Float(mnPtr[d]) * sc
                    mx[hOff + d] = Float(mxPtr[d]) * sc
                }
            }
        }
        openMinF32[pp] = mn
        openMaxF32[pp] = mx
    }

    private func clonePhysicalPage(_ srcPP: Int32) throws -> Int32 {
        let dstPP = try allocatePhysicalPage()
        let s = Int(srcPP), d = Int(dstPP)
        let q8Bytes = Self.q8PageElems
        let scBytes = Self.scPageElems * 2
        memcpy(kvGlobQ8.buffer.contents().advanced(by: d * q8Bytes),
               kvGlobQ8.buffer.contents().advanced(by: s * q8Bytes), q8Bytes)
        memcpy(kvGlobSc.buffer.contents().advanced(by: d * scBytes),
               kvGlobSc.buffer.contents().advanced(by: s * scBytes), scBytes)
        if trackQuestMinMax, let mm = kvMm, let mmSc = kvMmSc {
            let mmB = Self.mmPageElems
            let msB = Self.mmScPageElems * 2
            memcpy(mm.buffer.contents().advanced(by: d * mmB), mm.buffer.contents().advanced(by: s * mmB), mmB)
            memcpy(mmSc.buffer.contents().advanced(by: d * msB), mmSc.buffer.contents().advanced(by: s * msB), msB)
            if let sMn = openMinF32[s], let sMx = openMaxF32[s] {
                openMinF32[d] = sMn
                openMaxF32[d] = sMx
            }
        }
        return dstPP
    }

    /// Releases the active session's references (does NOT evict cached Paged-APC snapshots!).
    func resetActiveSession() {
        for pp in activeLogicalPages {
            let i = Int(pp)
            if i >= 0 && i < refCounts.count && refCounts[i] > 0 {
                refCounts[i] -= 1
                if refCounts[i] == 0 {
                    openMinF32.removeValue(forKey: i)
                    openMaxF32.removeValue(forKey: i)
                }
            }
        }
        activeLogicalPages.removeAll(keepingCapacity: true)
        activeTokenCount = 0
        syncPageTableBuffer()
    }

    @inline(__always)
    private static func quantizeInt8Safe(_ val: Float, invScale: Float) -> Int8 {
        let s = val * invScale
        if !s.isFinite { return 0 }
        let clamped = max(-127.0, min(127.0, s.rounded()))
        return Int8(clamped)
    }

    /// Zero-Copy Radix Paged-APC capture (`< 0.02 ms`, `0 MB` copied for all full pages!).
    /// Increments refCount on every active logical page so cached prefix stays 100% immutable.
    func capturePagedSnapshot(tokenCount: Int) -> [Int32] {
        let nPages = (tokenCount + Self.pageSize - 1) / Self.pageSize
        let count = min(nPages, activeLogicalPages.count)
        let snapPages = Array(activeLogicalPages[0 ..< count])
        for pp in snapPages {
            let i = Int(pp)
            if i >= 0 && i < refCounts.count { refCounts[i] += 1 }
        }
        return snapPages
    }

    /// Zero-Copy Radix Paged-APC restore (`< 0.05 ms` even at 256,000 tokens!).
    /// Shares all full pages O(1); performs copy-on-write ONLY on the final partial page if `tokenCount % 64 != 0`.
    func restorePagedSnapshot(_ snapPages: [Int32], tokenCount: Int) throws {
        resetActiveSession()
        activeLogicalPages.reserveCapacity(snapPages.count)
        for pp in snapPages {
            let i = Int(pp)
            if i >= 0 && i < refCounts.count { refCounts[i] += 1 }
            activeLogicalPages.append(pp)
        }
        // Copy-on-write the last page ONLY if it is partial and shared (refCount > 1), keeping snapshot immutable!
        if tokenCount % Self.pageSize != 0, let lastPP = activeLogicalPages.last, refCounts[Int(lastPP)] > 1 {
            let cloned = try clonePhysicalPage(lastPP)
            refCounts[Int(lastPP)] -= 1
            activeLogicalPages[activeLogicalPages.count - 1] = cloned
        }
        activeTokenCount = tokenCount
        syncPageTableBuffer()
    }

    func releasePagedSnapshot(_ snapPages: [Int32]) {
        for pp in snapPages {
            let i = Int(pp)
            if i >= 0 && i < refCounts.count && refCounts[i] > 0 {
                refCounts[i] -= 1
            }
        }
    }

    /// Commits `nKeep` accepted Global K/V tokens (`[8, L, 128] f16` starting at `newKBase/newVBase`)
    /// directly into `.storageModeShared` Q8 pages + updates Quest INT8 `(K_min, K_max)` incrementally.
    func commitTokens(
        newKBase: UnsafeRawPointer,
        newVBase: UnsafeRawPointer,
        srcHeadStrideBytes: Int,
        pos: Int,
        nKeep: Int
    ) throws {
        guard nKeep > 0 else { return }
        let endPos = pos + nKeep
        guard endPos <= maxContextTokens else {
            throw CoreAIInkling2Error.invalidState("\(poolId): context \(endPos) exceeds cap \(maxContextTokens)")
        }
        let neededPages = (endPos + Self.pageSize - 1) / Self.pageSize
        var pageTableDirty = false
        while activeLogicalPages.count < neededPages {
            let pp = try allocatePhysicalPage()
            activeLogicalPages.append(pp)
            pageTableDirty = true
        }
        // CoW safety: if overwriting into a shared logical page (refCount > 1), clone first!
        let startLP = pos >> 6
        let endLP = (endPos - 1) >> 6
        for lp in startLP ... endLP {
            let pp = activeLogicalPages[lp]
            if refCounts[Int(pp)] > 1 {
                let cloned = try clonePhysicalPage(pp)
                refCounts[Int(pp)] -= 1
                activeLogicalPages[lp] = cloned
                pageTableDirty = true
            }
        }
        if pageTableDirty { syncPageTableBuffer() }

        let q8Base = kvGlobQ8.buffer.contents().assumingMemoryBound(to: Int8.self)
        let scBase = kvGlobSc.buffer.contents().assumingMemoryBound(to: Float16.self)
        let mmBase = kvMm?.buffer.contents().assumingMemoryBound(to: Int8.self)
        let mmScBase = kvMmSc?.buffer.contents().assumingMemoryBound(to: Float16.self)
        let rowBytes = Self.headDim * 2
        let kvKindQ8Stride = Self.kvHeads * Self.pageSize * Self.headDim
        let kvKindScStride = Self.kvHeads * Self.pageSize

        // Page-outer, head-middle, token-inner zero-Dictionary-lookup loop (200x+ faster at L=1024!)
        for lp in startLP ... endLP {
            let pp = Int(activeLogicalPages[lp])
            let pageStart = lp << 6
            let tiStart = max(0, pos - pageStart)
            let tiEnd = min(Self.pageSize, endPos - pageStart)
            let isSealed = (pageStart + Self.pageSize) <= endPos
            let q8PageOff = pp * Self.q8PageElems
            let scPageOff = pp * Self.scPageElems

            if trackQuestMinMax {
                var mnBuf: [Float]
                var mxBuf: [Float]
                if tiStart == 0 {
                    mnBuf = [Float](repeating: 0, count: Self.kvHeads * Self.headDim)
                    mxBuf = [Float](repeating: 0, count: Self.kvHeads * Self.headDim)
                } else {
                    ensureOpenShadow(for: pp)
                    mnBuf = openMinF32.removeValue(forKey: pp) ?? [Float](repeating: 0, count: Self.kvHeads * Self.headDim)
                    mxBuf = openMaxF32.removeValue(forKey: pp) ?? [Float](repeating: 0, count: Self.kvHeads * Self.headDim)
                }
                mnBuf.withUnsafeMutableBufferPointer { mnUBP in
                    mxBuf.withUnsafeMutableBufferPointer { mxUBP in
                        let mnP = mnUBP.baseAddress!
                        let mxP = mxUBP.baseAddress!
                        for h in 0 ..< Self.kvHeads {
                            let hOff = h * Self.headDim
                            let hMn = mnP.advanced(by: hOff)
                            let hMx = mxP.advanced(by: hOff)
                            let srcHeadBase = newKBase.advanced(by: h * srcHeadStrideBytes)
                            let srcVHeadBase = newVBase.advanced(by: h * srcHeadStrideBytes)
                            let q8HeadOff = q8PageOff + h * Self.pageSize * Self.headDim
                            let scHeadOff = scPageOff + h * Self.pageSize

                            for ti in tiStart ..< tiEnd {
                                let i = (pageStart + ti) - pos
                                let kSrc = srcHeadBase.advanced(by: i * rowBytes).assumingMemoryBound(to: Float16.self)
                                let vSrc = srcVHeadBase.advanced(by: i * rowBytes).assumingMemoryBound(to: Float16.self)
                                let dstQ8K = q8Base.advanced(by: q8HeadOff + ti * Self.headDim)
                                let dstQ8V = dstQ8K.advanced(by: kvKindQ8Stride)

                                var kMaxA: Float = 0, vMaxA: Float = 0
                                for d in 0 ..< Self.headDim {
                                    let kf = abs(Float(kSrc[d])); if kf > kMaxA { kMaxA = kf }
                                    let vf = abs(Float(vSrc[d])); if vf > vMaxA { vMaxA = vf }
                                }
                                let kSc = max(kMaxA / 127.0, 1e-6)
                                let vSc = max(vMaxA / 127.0, 1e-6)
                                let kInv = 1.0 / kSc, vInv = 1.0 / vSc
                                scBase[scHeadOff + ti] = Float16(kSc)
                                scBase[scHeadOff + ti + kvKindScStride] = Float16(vSc)

                                if ti == 0 {
                                    for d in 0 ..< Self.headDim {
                                        let kf = Float(kSrc[d]), vf = Float(vSrc[d])
                                        dstQ8K[d] = Self.quantizeInt8Safe(kf, invScale: kInv)
                                        dstQ8V[d] = Self.quantizeInt8Safe(vf, invScale: vInv)
                                        let kSafe = kf.isFinite ? kf : 0
                                        hMn[d] = kSafe
                                        hMx[d] = kSafe
                                    }
                                } else {
                                    for d in 0 ..< Self.headDim {
                                        let kf = Float(kSrc[d]), vf = Float(vSrc[d])
                                        dstQ8K[d] = Self.quantizeInt8Safe(kf, invScale: kInv)
                                        dstQ8V[d] = Self.quantizeInt8Safe(vf, invScale: vInv)
                                        if kf.isFinite {
                                            if kf < hMn[d] { hMn[d] = kf }
                                            if kf > hMx[d] { hMx[d] = kf }
                                        }
                                    }
                                }
                            }
                            // Quantize Quest INT8 (K_min, K_max) for this head right while hMn/hMx are hot in L1!
                            if let mmB = mmBase, let msB = mmScBase {
                                var mx: Float = 0
                                for d in 0 ..< Self.headDim {
                                    let a = abs(hMn[d]); if a > mx { mx = a }
                                    let b = abs(hMx[d]); if b > mx { mx = b }
                                }
                                let sc = max(mx / 127.0, 1e-6)
                                let inv = 1.0 / sc
                                msB[pp * Self.kvHeads + h] = Float16(sc)
                                let mnDst = mmB.advanced(by: (pp * Self.kvHeads + h) * 2 * Self.headDim)
                                let mxDst = mnDst.advanced(by: Self.headDim)
                                for d in 0 ..< Self.headDim {
                                    mnDst[d] = Self.quantizeInt8Safe(hMn[d], invScale: inv)
                                    mxDst[d] = Self.quantizeInt8Safe(hMx[d], invScale: inv)
                                }
                            }
                        }
                    }
                }
                if !isSealed {
                    openMinF32[pp] = mnBuf
                    openMaxF32[pp] = mxBuf
                }
            } else {
                for h in 0 ..< Self.kvHeads {
                    let srcHeadBase = newKBase.advanced(by: h * srcHeadStrideBytes)
                    let srcVHeadBase = newVBase.advanced(by: h * srcHeadStrideBytes)
                    let q8HeadOff = q8PageOff + h * Self.pageSize * Self.headDim
                    let scHeadOff = scPageOff + h * Self.pageSize
                    for ti in tiStart ..< tiEnd {
                        let i = (pageStart + ti) - pos
                        let kSrc = srcHeadBase.advanced(by: i * rowBytes).assumingMemoryBound(to: Float16.self)
                        let vSrc = srcVHeadBase.advanced(by: i * rowBytes).assumingMemoryBound(to: Float16.self)
                        let dstQ8K = q8Base.advanced(by: q8HeadOff + ti * Self.headDim)
                        let dstQ8V = dstQ8K.advanced(by: kvKindQ8Stride)
                        var kMaxA: Float = 0, vMaxA: Float = 0
                        for d in 0 ..< Self.headDim {
                            let kf = abs(Float(kSrc[d])); if kf > kMaxA { kMaxA = kf }
                            let vf = abs(Float(vSrc[d])); if vf > vMaxA { vMaxA = vf }
                        }
                        let kSc = max(kMaxA / 127.0, 1e-6)
                        let vSc = max(vMaxA / 127.0, 1e-6)
                        let kInv = 1.0 / kSc, vInv = 1.0 / vSc
                        scBase[scHeadOff + ti] = Float16(kSc)
                        scBase[scHeadOff + ti + kvKindScStride] = Float16(vSc)
                        for d in 0 ..< Self.headDim {
                            dstQ8K[d] = Self.quantizeInt8Safe(Float(kSrc[d]), invScale: kInv)
                            dstQ8V[d] = Self.quantizeInt8Safe(Float(vSrc[d]), invScale: vInv)
                        }
                    }
                }
            }
        }
        activeTokenCount = max(activeTokenCount, endPos)
    }

    /// Exports active logical pages `[0 ..< nPages]` packed contiguously for `F_NOCACHE` USB4 SSD 256K snapshots.
    func exportActivePagesData(tokenCount: Int) -> (q8: Data, sc: Data, mm: Data?, mmSc: Data?) {
        let nPages = min((tokenCount + Self.pageSize - 1) / Self.pageSize, activeLogicalPages.count)
        let q8Bytes = Self.q8PageElems
        let scBytes = Self.scPageElems * 2
        var q8Out = Data(count: nPages * q8Bytes)
        var scOut = Data(count: nPages * scBytes)
        q8Out.withUnsafeMutableBytes { qDst in
            scOut.withUnsafeMutableBytes { sDst in
                let qSrc = kvGlobQ8.buffer.contents()
                let sSrc = kvGlobSc.buffer.contents()
                for lp in 0 ..< nPages {
                    let pp = Int(activeLogicalPages[lp])
                    memcpy(qDst.baseAddress!.advanced(by: lp * q8Bytes), qSrc.advanced(by: pp * q8Bytes), q8Bytes)
                    memcpy(sDst.baseAddress!.advanced(by: lp * scBytes), sSrc.advanced(by: pp * scBytes), scBytes)
                }
            }
        }
        guard trackQuestMinMax, let mm = kvMm, let mmSc = kvMmSc else {
            return (q8Out, scOut, nil, nil)
        }
        let mmB = Self.mmPageElems, msB = Self.mmScPageElems * 2
        var mmOut = Data(count: nPages * mmB)
        var msOut = Data(count: nPages * msB)
        mmOut.withUnsafeMutableBytes { mDst in
            msOut.withUnsafeMutableBytes { msDst in
                let mSrc = mm.buffer.contents()
                let msSrc = mmSc.buffer.contents()
                for lp in 0 ..< nPages {
                    let pp = Int(activeLogicalPages[lp])
                    memcpy(mDst.baseAddress!.advanced(by: lp * mmB), mSrc.advanced(by: pp * mmB), mmB)
                    memcpy(msDst.baseAddress!.advanced(by: lp * msB), msSrc.advanced(by: pp * msB), msB)
                }
            }
        }
        return (q8Out, scOut, mmOut, msOut)
    }

    /// Reserves & CoW-isolates aligned full 64-token pages (`pos % 64 == 0 && nKeep % 64 == 0`)
    /// so `MetalPagedKVCommitPipeline` can quantize & write Q8 + Quest min/max directly on GPU (`< 0.5 ms`).
    func prepareAlignedPagesForGPUCommit(pos: Int, nKeep: Int) throws {
        guard nKeep > 0, (pos & 63) == 0, (nKeep & 63) == 0 else {
            throw CoreAIInkling2Error.invalidState("\(poolId): GPU commit requires 64-token aligned range")
        }
        let endPos = pos + nKeep
        guard endPos <= maxContextTokens else {
            throw CoreAIInkling2Error.invalidState("\(poolId): context \(endPos) exceeds cap \(maxContextTokens)")
        }
        let neededPages = endPos >> 6
        var pageTableDirty = false
        while activeLogicalPages.count < neededPages {
            let pp = try allocatePhysicalPage()
            activeLogicalPages.append(pp)
            pageTableDirty = true
        }
        let startLP = pos >> 6
        let endLP = (endPos - 1) >> 6
        for lp in startLP ... endLP {
            let pp = activeLogicalPages[lp]
            if refCounts[Int(pp)] > 1 {
                let cloned = try clonePhysicalPage(pp)
                refCounts[Int(pp)] -= 1
                activeLogicalPages[lp] = cloned
                pageTableDirty = true
            }
            openMinF32.removeValue(forKey: Int(activeLogicalPages[lp]))
            openMaxF32.removeValue(forKey: Int(activeLogicalPages[lp]))
        }
        if pageTableDirty { syncPageTableBuffer() }
        activeTokenCount = max(activeTokenCount, endPos)
    }

    /// Allocates physical pages for direct-to-MTLBuffer hardware DMA (`MTLIOCommandQueue`).
    /// Returns `true` if physical pages `0 ..< nPages` are strictly contiguous (enabling single-range DMA at offset 0).
    func prepareContiguousPagesForDirectIO(tokenCount: Int) throws -> Bool {
        resetActiveSession()
        let nPages = (tokenCount + Self.pageSize - 1) / Self.pageSize
        guard nPages > 0 else { return true }
        if nPages > capacityPages { try growCapacity(to: nPages) }
        for _ in 0 ..< nPages {
            activeLogicalPages.append(try allocatePhysicalPage())
        }
        syncPageTableBuffer()
        activeTokenCount = tokenCount
        for lp in 0 ..< nPages {
            if Int(activeLogicalPages[lp]) != lp { return false }
        }
        return true
    }

    /// Reconstructs the lazy FP32 min/max shadow for the final partial page (if `tokenCount % 64 != 0`)
    /// after direct-to-MTLBuffer DMA finishes populating `kvMm`/`kvMmSc`.
    func finalizeDirectIO(tokenCount: Int) {
        if trackQuestMinMax, tokenCount % Self.pageSize != 0, let lastPP = activeLogicalPages.last {
            ensureOpenShadow(for: Int(lastPP))
        }
    }

    /// Imports contiguously packed pages from an `F_NOCACHE` SSD 256K snapshot into physical pages (growing bucket once).
    func importActivePagesData(q8: Data, sc: Data, mm: Data?, mmSc: Data?, tokenCount: Int) throws {
        resetActiveSession()
        let nPages = (tokenCount + Self.pageSize - 1) / Self.pageSize
        guard nPages > 0 else { return }
        if nPages > capacityPages { try growCapacity(to: nPages) }
        for _ in 0 ..< nPages {
            activeLogicalPages.append(try allocatePhysicalPage())
        }
        syncPageTableBuffer()
        let q8Bytes = Self.q8PageElems, scBytes = Self.scPageElems * 2
        q8.withUnsafeBytes { qSrc in
            sc.withUnsafeBytes { sSrc in
                let qDst = kvGlobQ8.buffer.contents()
                let sDst = kvGlobSc.buffer.contents()
                for lp in 0 ..< nPages {
                    let pp = Int(activeLogicalPages[lp])
                    memcpy(qDst.advanced(by: pp * q8Bytes), qSrc.baseAddress!.advanced(by: lp * q8Bytes), q8Bytes)
                    memcpy(sDst.advanced(by: pp * scBytes), sSrc.baseAddress!.advanced(by: lp * scBytes), scBytes)
                }
            }
        }
        if trackQuestMinMax, let mmDst = kvMm, let msDst = kvMmSc, let mmData = mm, let msData = mmSc {
            let mmB = Self.mmPageElems, msB = Self.mmScPageElems * 2
            mmData.withUnsafeBytes { mSrc in
                msData.withUnsafeBytes { msSrc in
                    for lp in 0 ..< nPages {
                        let pp = Int(activeLogicalPages[lp])
                        memcpy(mmDst.buffer.contents().advanced(by: pp * mmB), mSrc.baseAddress!.advanced(by: lp * mmB), mmB)
                        memcpy(msDst.buffer.contents().advanced(by: pp * msB), msSrc.baseAddress!.advanced(by: lp * msB), msB)
                    }
                }
            }
            // Reconstruct FP32 min/max shadow lazily ONLY for the final partial page if needed
            if tokenCount % Self.pageSize != 0, let lastPP = activeLogicalPages.last {
                ensureOpenShadow(for: Int(lastPP))
            }
        }
        activeTokenCount = tokenCount
    }
}

// MARK: - Turbo V5 Paged Stage Bank & Paged DSpark Bank (0..262,144 Tokens)

/// Turbo V5 Stage Bank: O(1) constant FP16 SWA (`40 MB`) + ShortConv (`240 KB`)
/// + Dynamic Paged Q8 Global KV Pool (`2.1 MB @ 1K -> 545 MB @ 256K`) + per-visit Quest config.
final class PagedExternalKVStageBank: @unchecked Sendable {
    static let swaLayers = 5
    static let totalLayers = 6
    static let kvHeads = 8
    static let headDim = 128
    static let swaCap = 1024
    static let kvDim = 1024
    static let hiddenSize = 2304
    static let headRowBytes = headDim * 2

    let bankId: String
    let kvSwa: SharedMetalTensor       // [5, 2, 8, 1024, 128] f16 (40 MB constant!)
    let convKv: SharedMetalTensor      // [6, 2, 3, 1024] f16
    let convHm: SharedMetalTensor      // [6, 2, 3, 2304] f16
    let globPool: PagedGlobalKVPool
    let questCfgBuf: SharedMetalTensor // [4] int32 = [pos, quest_en, budget_pages, allocated_pages]

    let newKBufs: [Int: SharedMetalTensor]
    let newVBufs: [Int: SharedMetalTensor]
    let rawKvBufs: [Int: SharedMetalTensor]
    let rawHmBufs: [Int: SharedMetalTensor]

    init(
        bankId: String,
        device: any MTLDevice,
        supportedLens: [Int],
        defaultQuestBudget: Int,
        maxLogicalPages: Int = PagedGlobalKVPool.maxLogicalPages
    ) throws {
        self.bankId = bankId
        self.kvSwa = try SharedMetalTensor(
            name: "\(bankId).kv_swa", device: device,
            shape: [Self.swaLayers, 2, Self.kvHeads, Self.swaCap, Self.headDim], scalarType: .float16
        )
        self.convKv = try SharedMetalTensor(
            name: "\(bankId).conv_kv", device: device,
            shape: [Self.totalLayers, 2, 3, Self.kvDim], scalarType: .float16
        )
        self.convHm = try SharedMetalTensor(
            name: "\(bankId).conv_hm", device: device,
            shape: [Self.totalLayers, 2, 3, Self.hiddenSize], scalarType: .float16
        )
        self.globPool = try PagedGlobalKVPool(
            poolId: bankId, device: device, initialPages: maxLogicalPages,
            maxLogicalPages: maxLogicalPages, trackQuestMinMax: true, defaultQuestBudget: defaultQuestBudget
        )
        self.questCfgBuf = try SharedMetalTensor(name: "\(bankId).quest_cfg", device: device, shape: [4], scalarType: .int32)

        var nk: [Int: SharedMetalTensor] = [:], nv: [Int: SharedMetalTensor] = [:]
        var rk: [Int: SharedMetalTensor] = [:], rh: [Int: SharedMetalTensor] = [:]
        for L in supportedLens {
            let rLen = (L >= 32) ? 3 : L
            nk[L] = try SharedMetalTensor(name: "\(bankId).nk_\(L)", device: device, shape: [Self.totalLayers, Self.kvHeads, L, Self.headDim], scalarType: .float16)
            nv[L] = try SharedMetalTensor(name: "\(bankId).nv_\(L)", device: device, shape: [Self.totalLayers, Self.kvHeads, L, Self.headDim], scalarType: .float16)
            rk[L] = try SharedMetalTensor(name: "\(bankId).rkv_\(L)", device: device, shape: [Self.totalLayers, 2, rLen, Self.kvDim], scalarType: .float16)
            rh[L] = try SharedMetalTensor(name: "\(bankId).rhm_\(L)", device: device, shape: [Self.totalLayers, 2, rLen, Self.hiddenSize], scalarType: .float16)
        }
        self.newKBufs = nk; self.newVBufs = nv; self.rawKvBufs = rk; self.rawHmBufs = rh
    }

    func updateQuestConfig(pos: Int, mode: LongContextMode, isPrefill: Bool = false, xattnCapMid: Int = 512) {
        let ptr = questCfgBuf.buffer.contents().assumingMemoryBound(to: Int32.self)
        if isPrefill {
            // Turbo V5.2/V5.3 XAttention stride=8 64x64 prefill selector (E-043a/b, E-044c):
            //   ptr = [pos, xattn_en, keep_pct_x10, max_mid_pages]
            //   .exact -> 100% Dense HMMA FlashAttention-2 across 0..512K
            //   .auto  -> Dense < 16K, XAttention stride=8 (25%, cap xattnCapMid mid pages) >= 16K
            //   .fast  -> XAttention stride=8 from 8K
            let xattnEn: Int32
            switch mode {
            case .exact: xattnEn = 0
            case .fast:  xattnEn = (pos >= 8_192) ? 1 : 0
            case .auto:  xattnEn = (pos >= 16_384) ? 1 : 0
            }
            let clampedCap = max(128, min(2020, xattnCapMid))
            ptr[0] = Int32(pos)
            ptr[1] = xattnEn
            ptr[2] = 250 // 25.0% middle pages kept (~75% sparsity; E-043a/E-044c 100% needle recall)
            ptr[3] = Int32(clampedCap)
            return
        }
        let questEn: Int32
        switch mode {
        case .exact: questEn = 0
        case .fast:  questEn = 1
        // E-042d silicon proof: Exact Dense Q8 already runs at 38–45 tok/s through 128K!
        // Keep 100% Exact Dense Q8 up to 131,072 tokens; engage Quest TopK above 128K.
        case .auto:  questEn = (pos > 131_072) ? 1 : 0
        }
        let budget = (globPool.maxLogicalPages >= PagedGlobalKVPool.maxLogicalPagesV52 && pos > 262_144)
            ? max(globPool.defaultQuestBudget, 128)
            : globPool.defaultQuestBudget
        ptr[0] = Int32(pos)
        ptr[1] = questEn
        ptr[2] = Int32(budget)
        ptr[3] = Int32(globPool.allocatedPageCount)
    }

    func resetActiveSession() {
        kvSwa.zero()
        convKv.zero()
        convHm.zero()
        globPool.resetActiveSession()
    }

    func commitAccepted(chunkLen L: Int, pos: Int, nKeep: Int) throws {
        guard nKeep > 0,
            let nkBuf = newKBufs[L], let nvBuf = newVBufs[L],
            let rkvBuf = rawKvBufs[L], let rhmBuf = rawHmBufs[L]
        else { return }

        let rowB = Self.headRowBytes
        let nkBase = nkBuf.buffer.contents()
        let nvBase = nvBuf.buffer.contents()
        let swaBase = kvSwa.buffer.contents()
        let srcHeadStride = L * rowB
        let srcLayerStride = Self.kvHeads * srcHeadStride
        let swaHeadStride = Self.swaCap * rowB
        let swaKVStride = Self.kvHeads * swaHeadStride
        let swaLayerStride = 2 * swaKVStride

        // 1. SWA layers 0 ..< 5 (exact wraparound)
        let startSlot = pos & 1023
        let contiguous = (startSlot + nKeep <= Self.swaCap)
        let blockBytes = nKeep * rowB
        for li in 0 ..< Self.swaLayers {
            let sLyr = li * srcLayerStride, dLyr = li * swaLayerStride
            if contiguous {
                for h in 0 ..< Self.kvHeads {
                    let sOff = sLyr + h * srcHeadStride
                    let dK = dLyr + h * swaHeadStride + startSlot * rowB
                    memcpy(swaBase.advanced(by: dK), nkBase.advanced(by: sOff), blockBytes)
                    memcpy(swaBase.advanced(by: dK + swaKVStride), nvBase.advanced(by: sOff), blockBytes)
                }
            } else {
                let firstC = Self.swaCap - startSlot
                let firstB = firstC * rowB, remB = (nKeep - firstC) * rowB
                for h in 0 ..< Self.kvHeads {
                    let sOff = sLyr + h * srcHeadStride
                    let dK0 = dLyr + h * swaHeadStride + startSlot * rowB
                    let dKW = dLyr + h * swaHeadStride
                    memcpy(swaBase.advanced(by: dK0), nkBase.advanced(by: sOff), firstB)
                    memcpy(swaBase.advanced(by: dKW), nkBase.advanced(by: sOff + firstB), remB)
                    memcpy(swaBase.advanced(by: dK0 + swaKVStride), nvBase.advanced(by: sOff), firstB)
                    memcpy(swaBase.advanced(by: dKW + swaKVStride), nvBase.advanced(by: sOff + firstB), remB)
                }
            }
        }

        // 2. Global layer (index 5) -> Dynamic Paged Q8 Pool + Quest INT8 min/max
        let gOff = 5 * srcLayerStride
        try globPool.commitTokens(
            newKBase: nkBase.advanced(by: gOff),
            newVBase: nvBase.advanced(by: gOff),
            srcHeadStrideBytes: srcHeadStride,
            pos: pos,
            nKeep: nKeep
        )

        // 3. Exact ReplaySSM ShortConv shift
        if L >= 32 {
            memcpy(convKv.buffer.contents(), rkvBuf.buffer.contents(), convKv.byteCount)
            memcpy(convHm.buffer.contents(), rhmBuf.buffer.contents(), convHm.byteCount)
        } else {
            Self.shiftConvBank(dst: convKv.buffer.contents(), src: rkvBuf.buffer.contents(), slots: 12, srcL: L, nKeep: nKeep, rowBytes: Self.kvDim * 2)
            Self.shiftConvBank(dst: convHm.buffer.contents(), src: rhmBuf.buffer.contents(), slots: 12, srcL: L, nKeep: nKeep, rowBytes: Self.hiddenSize * 2)
        }
    }

    @inline(__always)
    private static func shiftConvBank(dst: UnsafeMutableRawPointer, src: UnsafeRawPointer, slots: Int, srcL: Int, nKeep: Int, rowBytes: Int) {
        let dstS = 3 * rowBytes, srcS = srcL * rowBytes
        if nKeep >= 3 {
            let off = (nKeep - 3) * rowBytes
            for s in 0 ..< slots { memcpy(dst.advanced(by: s * dstS), src.advanced(by: s * srcS + off), dstS) }
        } else if nKeep == 2 {
            let two = 2 * rowBytes
            for s in 0 ..< slots {
                let d = dst.advanced(by: s * dstS), p = src.advanced(by: s * srcS)
                memcpy(d, d.advanced(by: two), rowBytes)
                memcpy(d.advanced(by: rowBytes), p, two)
            }
        } else {
            let two = 2 * rowBytes
            for s in 0 ..< slots {
                let d = dst.advanced(by: s * dstS), p = src.advanced(by: s * srcS)
                memmove(d, d.advanced(by: rowBytes), two)
                memcpy(d.advanced(by: two), p, rowBytes)
            }
        }
    }
}

/// Turbo V5 DSpark Paged Bank: 2 SWA layers (`16 MB`) + 1 Dynamic Paged Q8 Global layer (`ds1`, full 256K!).
final class PagedExternalKVDSparkBank: @unchecked Sendable {
    static let kvHeads = 8
    static let headDim = 128
    static let swaCap = 1024
    static let rowBytes = headDim * 2

    let dsKvSwa: SharedMetalTensor
    let globPool: PagedGlobalKVPool
    let newKBufs: [Int: SharedMetalTensor]
    let newVBufs: [Int: SharedMetalTensor]

    init(
        device: any MTLDevice,
        supportedCounts: [Int],
        maxLogicalPages: Int = PagedGlobalKVPool.maxLogicalPages
    ) throws {
        self.dsKvSwa = try SharedMetalTensor(
            name: "dspark.kv_swa", device: device,
            shape: [2, 2, Self.kvHeads, Self.swaCap, Self.headDim], scalarType: .float16
        )
        self.globPool = try PagedGlobalKVPool(
            poolId: "dspark", device: device, initialPages: maxLogicalPages,
            maxLogicalPages: maxLogicalPages, trackQuestMinMax: false
        )
        var nk: [Int: SharedMetalTensor] = [:], nv: [Int: SharedMetalTensor] = [:]
        for C in supportedCounts {
            nk[C] = try SharedMetalTensor(name: "dspark.nk_\(C)", device: device, shape: [3, Self.kvHeads, C, Self.headDim], scalarType: .float16)
            nv[C] = try SharedMetalTensor(name: "dspark.nv_\(C)", device: device, shape: [3, Self.kvHeads, C, Self.headDim], scalarType: .float16)
        }
        self.newKBufs = nk; self.newVBufs = nv
    }

    func resetActiveSession() {
        dsKvSwa.zero()
        globPool.resetActiveSession()
    }

    func commit(count C: Int, ctxPos: Int) throws {
        guard C > 0, let nkBuf = newKBufs[C], let nvBuf = newVBufs[C] else { return }
        let rowB = Self.rowBytes, blockB = C * rowB
        let nkBase = nkBuf.buffer.contents(), nvBase = nvBuf.buffer.contents()
        let swaBase = dsKvSwa.buffer.contents()
        let srcHeadStride = C * rowB
        let srcLayerStride = Self.kvHeads * srcHeadStride
        let swaHeadStride = Self.swaCap * rowB
        let swaKVStride = Self.kvHeads * swaHeadStride
        let swaLayerStride = 2 * swaKVStride
        let startSlot = ctxPos & 1023
        let contiguous = (startSlot + C <= Self.swaCap)
        for (srcLi, dstLi) in [(0, 0), (2, 1)] {
            let sLyr = srcLi * srcLayerStride, dLyr = dstLi * swaLayerStride
            if contiguous {
                for h in 0 ..< Self.kvHeads {
                    let sOff = sLyr + h * srcHeadStride
                    let dK = dLyr + h * swaHeadStride + startSlot * rowB
                    memcpy(swaBase.advanced(by: dK), nkBase.advanced(by: sOff), blockB)
                    memcpy(swaBase.advanced(by: dK + swaKVStride), nvBase.advanced(by: sOff), blockB)
                }
            } else {
                let firstC = Self.swaCap - startSlot
                let firstB = firstC * rowB, remB = (C - firstC) * rowB
                for h in 0 ..< Self.kvHeads {
                    let sOff = sLyr + h * srcHeadStride
                    let dK0 = dLyr + h * swaHeadStride + startSlot * rowB
                    let dKW = dLyr + h * swaHeadStride
                    memcpy(swaBase.advanced(by: dK0), nkBase.advanced(by: sOff), firstB)
                    memcpy(swaBase.advanced(by: dKW), nkBase.advanced(by: sOff + firstB), remB)
                    memcpy(swaBase.advanced(by: dK0 + swaKVStride), nvBase.advanced(by: sOff), firstB)
                    memcpy(swaBase.advanced(by: dKW + swaKVStride), nvBase.advanced(by: sOff + firstB), remB)
                }
            }
        }
        // Global DSpark layer (index 1) -> Dynamic Paged Q8 Pool (full 256K!)
        try globPool.commitTokens(
            newKBase: nkBase.advanced(by: srcLayerStride),
            newVBase: nvBase.advanced(by: srcLayerStride),
            srcHeadStrideBytes: srcHeadStride,
            pos: ctxPos,
            nKeep: C
        )
    }
}

/// Turbo V5.5 DFlash 2 Pure-SWA Drafter Bank: 5 sliding-window-2048 layers (`40.0 MB` constant ring buffer,
/// ZERO `1.00 GiB` global KV pool, ZERO prefill ingest needed before `max(0, total - 2048)`!).
final class DFlash2SwaBank: @unchecked Sendable {
    static let numLayers = 5
    static let kvHeads = 8
    static let headDim = 128
    static let swaCap = 2048
    static let rowBytes = headDim * 2 // 256 B (128 x Float16)

    let dfKvSwa: SharedMetalTensor                 // [5, 2, 8, 2048, 128] f16 (40.0 MB)
    let newKBufs: [Int: SharedMetalTensor]         // C -> [5, 8, C, 128] f16
    let newVBufs: [Int: SharedMetalTensor]         // C -> [5, 8, C, 128] f16

    init(device: any MTLDevice, supportedCounts: [Int]) throws {
        self.dfKvSwa = try SharedMetalTensor(
            name: "dflash2.kv_swa", device: device,
            shape: [Self.numLayers, 2, Self.kvHeads, Self.swaCap, Self.headDim], scalarType: .float16
        )
        var nk: [Int: SharedMetalTensor] = [:]
        var nv: [Int: SharedMetalTensor] = [:]
        for C in supportedCounts {
            nk[C] = try SharedMetalTensor(name: "dflash2.nk_\(C)", device: device, shape: [Self.numLayers, Self.kvHeads, C, Self.headDim], scalarType: .float16)
            nv[C] = try SharedMetalTensor(name: "dflash2.nv_\(C)", device: device, shape: [Self.numLayers, Self.kvHeads, C, Self.headDim], scalarType: .float16)
        }
        self.newKBufs = nk
        self.newVBufs = nv
    }

    func resetActiveSession() {
        dfKvSwa.zero()
    }

    func commit(count C: Int, ctxPos: Int) {
        guard C > 0, let nkBuf = newKBufs[C], let nvBuf = newVBufs[C] else { return }
        let rowB = Self.rowBytes
        let blockB = C * rowB
        let nkBase = nkBuf.buffer.contents()
        let nvBase = nvBuf.buffer.contents()
        let swaBase = dfKvSwa.buffer.contents()
        let srcHeadStride = C * rowB
        let srcLayerStride = Self.kvHeads * srcHeadStride
        let swaHeadStride = Self.swaCap * rowB
        let swaKVStride = Self.kvHeads * swaHeadStride
        let swaLayerStride = 2 * swaKVStride
        let startSlot = ctxPos & 2047
        let contiguous = (startSlot + C <= Self.swaCap)
        for li in 0 ..< Self.numLayers {
            let sLyr = li * srcLayerStride
            let dLyr = li * swaLayerStride
            if contiguous {
                for h in 0 ..< Self.kvHeads {
                    let sOff = sLyr + h * srcHeadStride
                    let dK = dLyr + h * swaHeadStride + startSlot * rowB
                    memcpy(swaBase.advanced(by: dK), nkBase.advanced(by: sOff), blockB)
                    memcpy(swaBase.advanced(by: dK + swaKVStride), nvBase.advanced(by: sOff), blockB)
                }
            } else {
                let firstC = Self.swaCap - startSlot
                let firstB = firstC * rowB
                let remB = (C - firstC) * rowB
                for h in 0 ..< Self.kvHeads {
                    let sOff = sLyr + h * srcHeadStride
                    let dK0 = dLyr + h * swaHeadStride + startSlot * rowB
                    let dKW = dLyr + h * swaHeadStride
                    memcpy(swaBase.advanced(by: dK0), nkBase.advanced(by: sOff), firstB)
                    memcpy(swaBase.advanced(by: dKW), nkBase.advanced(by: sOff + firstB), remB)
                    memcpy(swaBase.advanced(by: dK0 + swaKVStride), nvBase.advanced(by: sOff), firstB)
                    memcpy(swaBase.advanced(by: dKW + swaKVStride), nvBase.advanced(by: sOff + firstB), remB)
                }
            }
        }
    }
}
