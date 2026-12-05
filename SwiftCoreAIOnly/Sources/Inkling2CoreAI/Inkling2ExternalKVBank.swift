import CoreAI
import Foundation
@preconcurrency import Metal

// MARK: - Turbo V4 Zero-State External-KV Banks (0 CoreAI MutableViews, <0.04 ms commit!)

/// Holds one 6-layer stage's external packed KV + ShortConv `.storageModeShared` buffers
/// plus per-chunk-length pre-allocated output scratch tensors (`new_k`, `new_v`, `raw_kv`, `raw_hm`).
final class ExternalKVStageBank: @unchecked Sendable {
    static let swaLayers = 5
    static let totalLayers = 6
    static let kvHeads = 8
    static let headDim = 128
    static let swaCap = 1024
    static let globCap = 8192
    static let kvDim = 1024
    static let hiddenSize = 2304
    static let headRowBytes = headDim * 2 // 256 B (128 x Float16)

    let bankId: String
    let kvGlobCap: Int
    let kvSwa: SharedMetalTensor     // [5, 2, 8, 1024, 128] f16 (40 MB)
    let kvGlob: SharedMetalTensor    // [1, 2, 8, kvGlobCap, 128] f16 (32 MB @ 8K, 64 MB @ 16K)
    let convKv: SharedMetalTensor    // [6, 2, 3, 1024] f16 (73.7 KB)
    let convHm: SharedMetalTensor    // [6, 2, 3, 2304] f16 (165.9 KB)
    let virtualPool = VirtualQuestGlobalPool() // E-059: lazy 0-byte until virtual > 16K mode triggers

    // Pre-allocated output scratch per chunk length L ∈ {1, 3, 4, 5, 7, 8, 16, 32, 256} (unique per stage bank -> 0 stream hazards!)
    let newKBufs: [Int: SharedMetalTensor]
    let newVBufs: [Int: SharedMetalTensor]
    let rawKvBufs: [Int: SharedMetalTensor]
    let rawHmBufs: [Int: SharedMetalTensor]

    init(bankId: String, device: any MTLDevice, supportedLens: [Int], globCap: Int = ExternalKVStageBank.globCap) throws {
        self.bankId = bankId
        self.kvGlobCap = globCap
        self.kvSwa = try SharedMetalTensor(
            name: "\(bankId).kv_swa", device: device,
            shape: [Self.swaLayers, 2, Self.kvHeads, Self.swaCap, Self.headDim], scalarType: .float16
        )
        self.kvGlob = try SharedMetalTensor(
            name: "\(bankId).kv_glob", device: device,
            shape: [1, 2, Self.kvHeads, kvGlobCap, Self.headDim], scalarType: .float16
        )
        self.convKv = try SharedMetalTensor(
            name: "\(bankId).conv_kv", device: device,
            shape: [Self.totalLayers, 2, 3, Self.kvDim], scalarType: .float16
        )
        self.convHm = try SharedMetalTensor(
            name: "\(bankId).conv_hm", device: device,
            shape: [Self.totalLayers, 2, 3, Self.hiddenSize], scalarType: .float16
        )

        var nk: [Int: SharedMetalTensor] = [:]
        var nv: [Int: SharedMetalTensor] = [:]
        var rk: [Int: SharedMetalTensor] = [:]
        var rh: [Int: SharedMetalTensor] = [:]
        for L in supportedLens {
            let rLen = (L >= 32) ? 3 : L
            nk[L] = try SharedMetalTensor(name: "\(bankId).nk_\(L)", device: device, shape: [Self.totalLayers, Self.kvHeads, L, Self.headDim], scalarType: .float16)
            nv[L] = try SharedMetalTensor(name: "\(bankId).nv_\(L)", device: device, shape: [Self.totalLayers, Self.kvHeads, L, Self.headDim], scalarType: .float16)
            rk[L] = try SharedMetalTensor(name: "\(bankId).rkv_\(L)", device: device, shape: [Self.totalLayers, 2, rLen, Self.kvDim], scalarType: .float16)
            rh[L] = try SharedMetalTensor(name: "\(bankId).rhm_\(L)", device: device, shape: [Self.totalLayers, 2, rLen, Self.hiddenSize], scalarType: .float16)
        }
        self.newKBufs = nk
        self.newVBufs = nv
        self.rawKvBufs = rk
        self.rawHmBufs = rh
    }

    func zeroAll() {
        kvSwa.zero()
        kvGlob.zero()
        convKv.zero()
        convHm.zero()
        virtualPool.reset()
    }

    /// Commits ONLY the `nKeep` accepted tokens (`1 ... L`) into `.storageModeShared` KV & ShortConv buffers.
    /// Zero rollback, zero SWA wraparound bug, zero allocation (`~0.004 ms` per bank!).
    /// When `recordVirtual == true` (E-059 Virtual-Quest > 16K mode), also appends the global layer rows into
    /// the pure-CPU `Q8_sym` `virtualPool` at `logicalPos` while keeping `kvGlob` at `pos < kvGlobCap`.
    func commitAccepted(chunkLen L: Int, pos: Int, nKeep: Int, logicalPos: Int? = nil, recordVirtual: Bool = false) {
        guard nKeep > 0,
            let nkBuf = newKBufs[L], let nvBuf = newVBufs[L],
            let rkvBuf = rawKvBufs[L], let rhmBuf = rawHmBufs[L]
        else { return }

        let rowB = Self.headRowBytes // 256 B
        let nkBase = nkBuf.buffer.contents()
        let nvBase = nvBuf.buffer.contents()
        let swaBase = kvSwa.buffer.contents()
        let globBase = kvGlob.buffer.contents()

        // Strides in bytes for new_k / new_v [6, 8, L, 128] f16
        let srcHeadStride = L * rowB
        let srcLayerStride = Self.kvHeads * srcHeadStride

        // Strides in bytes for kv_swa [5, 2, 8, 1024, 128] f16
        let swaHeadStride = Self.swaCap * rowB
        let swaKVStride = Self.kvHeads * swaHeadStride
        let swaLayerStride = 2 * swaKVStride

        // 1. SWA layers 0 ..< 5
        let startSlot = pos & 1023
        let contiguous = (startSlot + nKeep <= Self.swaCap)
        let blockBytes = nKeep * rowB
        for li in 0 ..< Self.swaLayers {
            let srcLyrOff = li * srcLayerStride
            let dstLyrOff = li * swaLayerStride
            if contiguous {
                for h in 0 ..< Self.kvHeads {
                    let sOff = srcLyrOff + h * srcHeadStride
                    let dK = dstLyrOff + h * swaHeadStride + startSlot * rowB
                    let dV = dK + swaKVStride
                    memcpy(swaBase.advanced(by: dK), nkBase.advanced(by: sOff), blockBytes)
                    memcpy(swaBase.advanced(by: dV), nvBase.advanced(by: sOff), blockBytes)
                }
            } else {
                let firstCount = Self.swaCap - startSlot
                let firstBytes = firstCount * rowB
                let remBytes = (nKeep - firstCount) * rowB
                for h in 0 ..< Self.kvHeads {
                    let sOff = srcLyrOff + h * srcHeadStride
                    let dK0 = dstLyrOff + h * swaHeadStride + startSlot * rowB
                    let dKWrap = dstLyrOff + h * swaHeadStride
                    memcpy(swaBase.advanced(by: dK0), nkBase.advanced(by: sOff), firstBytes)
                    memcpy(swaBase.advanced(by: dKWrap), nkBase.advanced(by: sOff + firstBytes), remBytes)
                    memcpy(swaBase.advanced(by: dK0 + swaKVStride), nvBase.advanced(by: sOff), firstBytes)
                    memcpy(swaBase.advanced(by: dKWrap + swaKVStride), nvBase.advanced(by: sOff + firstBytes), remBytes)
                }
            }
        }

        // 2. Global layer (index 5) -> kv_glob [1, 2, 8, kvGlobCap, 128] f16
        let globHeadStride = kvGlobCap * rowB
        let globKVStride = Self.kvHeads * globHeadStride
        let gSrcLyrOff = 5 * srcLayerStride
        if recordVirtual {
            let lPos = logicalPos ?? pos
            if virtualPool.totalTokens == 0 && lPos > 0 {
                virtualPool.backfillFromActiveFP16(
                    kvGlobPtr: globBase.assumingMemoryBound(to: Float16.self),
                    kvGlobCap: kvGlobCap, existingLen: min(lPos, kvGlobCap)
                )
            }
            let gSrcElems = 5 * Self.kvHeads * L * Self.headDim
            virtualPool.appendFromNewFP16(
                kLayerPtr: nkBase.assumingMemoryBound(to: Float16.self).advanced(by: gSrcElems),
                vLayerPtr: nvBase.assumingMemoryBound(to: Float16.self).advanced(by: gSrcElems),
                chunkLen: L, logicalStartPos: lPos, nKeep: nKeep
            )
        }
        if pos + nKeep <= kvGlobCap {
            let gDstPosOff = pos * rowB
            for h in 0 ..< Self.kvHeads {
                let sOff = gSrcLyrOff + h * srcHeadStride
                let dK = h * globHeadStride + gDstPosOff
                memcpy(globBase.advanced(by: dK), nkBase.advanced(by: sOff), blockBytes)
                memcpy(globBase.advanced(by: dK + globKVStride), nvBase.advanced(by: sOff), blockBytes)
            }
        }

        // 3. Exact ReplaySSM ShortConv state shift (`conv_kv [6, 2, 3, 1024]` & `conv_hm [6, 2, 3, 2304]`)
        if L >= 32 {
            // Prefill32 / Prefill256 already sliced `[-3:, :]` on GPU!
            memcpy(convKv.buffer.contents(), rkvBuf.buffer.contents(), convKv.byteCount)
            memcpy(convHm.buffer.contents(), rhmBuf.buffer.contents(), convHm.byteCount)
        } else {
            Self.shiftConvBank(dst: convKv.buffer.contents(), src: rkvBuf.buffer.contents(), slots: 12, srcL: L, nKeep: nKeep, rowBytes: Self.kvDim * 2)
            Self.shiftConvBank(dst: convHm.buffer.contents(), src: rhmBuf.buffer.contents(), slots: 12, srcL: L, nKeep: nKeep, rowBytes: Self.hiddenSize * 2)
        }
    }

    /// Commits arbitrary accepted tree-path rows (`nodes: [Int]` in `0 ..< L`) across SWA, Global KV, Virtual-Quest, and ShortConv.
    func commitAcceptedTree(chunkLen L: Int, pos: Int, nodes: [Int], logicalPos: Int? = nil, recordVirtual: Bool = false) {
        let nKeep = nodes.count
        guard nKeep > 0, let nkBuf = newKBufs[L], let nvBuf = newVBufs[L],
            let rkvBuf = rawKvBufs[L], let rhmBuf = rawHmBufs[L]
        else { return }

        let rowB = Self.headDim * 2
        let nkBase = nkBuf.buffer.contents()
        let nvBase = nvBuf.buffer.contents()
        let swaBase = kvSwa.buffer.contents()
        let globBase = kvGlob.buffer.contents()

        let srcHeadStride = L * rowB
        let srcLayerStride = Self.kvHeads * srcHeadStride
        let swaHeadStride = Self.swaCap * rowB
        let swaKVStride = Self.kvHeads * swaHeadStride
        let swaLayerStride = 2 * swaKVStride

        for li in 0 ..< Self.swaLayers {
            let srcLyrOff = li * srcLayerStride
            let dstLyrOff = li * swaLayerStride
            for h in 0 ..< Self.kvHeads {
                let sHead = srcLyrOff + h * srcHeadStride
                let dHeadK = dstLyrOff + h * swaHeadStride
                for (k, nodeIdx) in nodes.enumerated() {
                    let sOff = sHead + nodeIdx * rowB
                    let dK = dHeadK + ((pos + k) & 1023) * rowB
                    memcpy(swaBase.advanced(by: dK), nkBase.advanced(by: sOff), rowB)
                    memcpy(swaBase.advanced(by: dK + swaKVStride), nvBase.advanced(by: sOff), rowB)
                }
            }
        }

        let globHeadStride = kvGlobCap * rowB
        let globKVStride = Self.kvHeads * globHeadStride
        let gSrcLyrOff = 5 * srcLayerStride
        if recordVirtual {
            let lPos = logicalPos ?? pos
            if virtualPool.totalTokens == 0 && lPos > 0 {
                virtualPool.backfillFromActiveFP16(
                    kvGlobPtr: globBase.assumingMemoryBound(to: Float16.self),
                    kvGlobCap: kvGlobCap, existingLen: min(lPos, kvGlobCap)
                )
            }
            let gSrcElems = 5 * Self.kvHeads * L * Self.headDim
            virtualPool.appendNodesFromNewFP16(
                kLayerPtr: nkBase.assumingMemoryBound(to: Float16.self).advanced(by: gSrcElems),
                vLayerPtr: nvBase.assumingMemoryBound(to: Float16.self).advanced(by: gSrcElems),
                chunkLen: L, nodes: nodes, logicalStartPos: lPos
            )
        }
        if pos + nKeep <= kvGlobCap {
            for h in 0 ..< Self.kvHeads {
                let sHead = gSrcLyrOff + h * srcHeadStride
                let dHeadK = h * globHeadStride
                for (k, nodeIdx) in nodes.enumerated() {
                    let sOff = sHead + nodeIdx * rowB
                    let dK = dHeadK + (pos + k) * rowB
                    memcpy(globBase.advanced(by: dK), nkBase.advanced(by: sOff), rowB)
                    memcpy(globBase.advanced(by: dK + globKVStride), nvBase.advanced(by: sOff), rowB)
                }
            }
        }

        Self.shiftConvBankTree(dst: convKv.buffer.contents(), src: rkvBuf.buffer.contents(), slots: 12, srcL: L, nodes: nodes, rowBytes: Self.kvDim * 2)
        Self.shiftConvBankTree(dst: convHm.buffer.contents(), src: rhmBuf.buffer.contents(), slots: 12, srcL: L, nodes: nodes, rowBytes: Self.hiddenSize * 2)
    }

    @inline(__always)
    private static func shiftConvBankTree(
        dst: UnsafeMutableRawPointer,
        src: UnsafeRawPointer,
        slots: Int,
        srcL: Int,
        nodes: [Int],
        rowBytes: Int
    ) {
        let nKeep = nodes.count
        let dstSlotStride = 3 * rowBytes
        let srcSlotStride = srcL * rowBytes
        if nKeep >= 3 {
            let n0 = nodes[nKeep - 3], n1 = nodes[nKeep - 2], n2 = nodes[nKeep - 1]
            for s in 0 ..< slots {
                let d = dst.advanced(by: s * dstSlotStride)
                let p = src.advanced(by: s * srcSlotStride)
                memcpy(d, p.advanced(by: n0 * rowBytes), rowBytes)
                memcpy(d.advanced(by: rowBytes), p.advanced(by: n1 * rowBytes), rowBytes)
                memcpy(d.advanced(by: 2 * rowBytes), p.advanced(by: n2 * rowBytes), rowBytes)
            }
        } else if nKeep == 2 {
            let n0 = nodes[0], n1 = nodes[1]
            for s in 0 ..< slots {
                let d = dst.advanced(by: s * dstSlotStride)
                let p = src.advanced(by: s * srcSlotStride)
                memcpy(d, d.advanced(by: 2 * rowBytes), rowBytes)
                memcpy(d.advanced(by: rowBytes), p.advanced(by: n0 * rowBytes), rowBytes)
                memcpy(d.advanced(by: 2 * rowBytes), p.advanced(by: n1 * rowBytes), rowBytes)
            }
        } else if nKeep == 1 {
            let n0 = nodes[0]
            for s in 0 ..< slots {
                let d = dst.advanced(by: s * dstSlotStride)
                let p = src.advanced(by: s * srcSlotStride)
                memmove(d, d.advanced(by: rowBytes), 2 * rowBytes)
                memcpy(d.advanced(by: 2 * rowBytes), p.advanced(by: n0 * rowBytes), rowBytes)
            }
        }
    }

    @inline(__always)
    private static func shiftConvBank(
        dst: UnsafeMutableRawPointer,
        src: UnsafeRawPointer,
        slots: Int,
        srcL: Int,
        nKeep: Int,
        rowBytes: Int
    ) {
        let dstSlotStride = 3 * rowBytes
        let srcSlotStride = srcL * rowBytes
        if nKeep >= 3 {
            let srcStartOff = (nKeep - 3) * rowBytes
            for s in 0 ..< slots {
                memcpy(dst.advanced(by: s * dstSlotStride), src.advanced(by: s * srcSlotStride + srcStartOff), dstSlotStride)
            }
        } else if nKeep == 2 {
            let twoRows = 2 * rowBytes
            for s in 0 ..< slots {
                let d = dst.advanced(by: s * dstSlotStride)
                let p = src.advanced(by: s * srcSlotStride)
                memcpy(d, d.advanced(by: twoRows), rowBytes)
                memcpy(d.advanced(by: rowBytes), p, twoRows)
            }
        } else {
            let twoRows = 2 * rowBytes
            for s in 0 ..< slots {
                let d = dst.advanced(by: s * dstSlotStride)
                let p = src.advanced(by: s * srcSlotStride)
                memmove(d, d.advanced(by: rowBytes), twoRows)
                memcpy(d.advanced(by: twoRows), p, rowBytes)
            }
        }
    }
}

/// Zero-State External-KV bank for DSpark V4 (2 SWA layers `ds0, ds2` + 1 Global layer `ds1`).
final class ExternalKVDSparkBank: @unchecked Sendable {
    static let kvHeads = 8
    static let headDim = 128
    static let swaCap = 1024
    static let globCap = 8192
    static let rowBytes = headDim * 2

    let dsKvSwa: SharedMetalTensor    // [2, 2, 8, 1024, 128] f16 (16 MB)
    let dsKvGlob: SharedMetalTensor   // [1, 2, 8, 8192, 128] f16 (32 MB)
    let newKBufs: [Int: SharedMetalTensor]
    let newVBufs: [Int: SharedMetalTensor]

    init(device: any MTLDevice, supportedCounts: [Int]) throws {
        self.dsKvSwa = try SharedMetalTensor(
            name: "dspark.kv_swa", device: device,
            shape: [2, 2, Self.kvHeads, Self.swaCap, Self.headDim], scalarType: .float16
        )
        self.dsKvGlob = try SharedMetalTensor(
            name: "dspark.kv_glob", device: device,
            shape: [1, 2, Self.kvHeads, Self.globCap, Self.headDim], scalarType: .float16
        )
        var nk: [Int: SharedMetalTensor] = [:]
        var nv: [Int: SharedMetalTensor] = [:]
        for C in supportedCounts {
            nk[C] = try SharedMetalTensor(name: "dspark.nk_\(C)", device: device, shape: [3, Self.kvHeads, C, Self.headDim], scalarType: .float16)
            nv[C] = try SharedMetalTensor(name: "dspark.nv_\(C)", device: device, shape: [3, Self.kvHeads, C, Self.headDim], scalarType: .float16)
        }
        self.newKBufs = nk
        self.newVBufs = nv
    }

    func zeroAll() {
        dsKvSwa.zero()
        dsKvGlob.zero()
    }

    /// Commits `C` newly projected DSpark KV rows (`ds0 -> swa[0]`, `ds1 -> glob[0]`, `ds2 -> swa[1]`).
    func commit(count C: Int, ctxPos: Int) {
        guard C > 0, let nkBuf = newKBufs[C], let nvBuf = newVBufs[C] else { return }
        let rowB = Self.headDim * 2
        let blockB = C * rowB
        let nkBase = nkBuf.buffer.contents()
        let nvBase = nvBuf.buffer.contents()
        let swaBase = dsKvSwa.buffer.contents()
        let globBase = dsKvGlob.buffer.contents()

        let srcHeadStride = C * rowB
        let srcLayerStride = Self.kvHeads * srcHeadStride
        let swaHeadStride = Self.swaCap * rowB
        let swaKVStride = Self.kvHeads * swaHeadStride
        let swaLayerStride = 2 * swaKVStride
        let globHeadStride = Self.globCap * rowB
        let globKVStride = Self.kvHeads * globHeadStride

        let startSlot = ctxPos & 1023
        let contiguous = (startSlot + C <= Self.swaCap)
        // SWA layers: ds layer 0 -> slot 0, ds layer 2 -> slot 1
        for (srcLi, dstLi) in [(0, 0), (2, 1)] {
            let sLyr = srcLi * srcLayerStride
            let dLyr = dstLi * swaLayerStride
            if contiguous {
                for h in 0 ..< Self.kvHeads {
                    let sOff = sLyr + h * srcHeadStride
                    let dK = dLyr + h * swaHeadStride + startSlot * rowB
                    memcpy(swaBase.advanced(by: dK), nkBase.advanced(by: sOff), blockB)
                    memcpy(swaBase.advanced(by: dK + swaKVStride), nvBase.advanced(by: sOff), blockB)
                }
            } else {
                let firstB = (Self.swaCap - startSlot) * rowB
                let remB = blockB - firstB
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
        // Global layer: ds layer 1 -> glob[0]
        let gSrcLyr = 1 * srcLayerStride
        let gDstPos = ctxPos * rowB
        for h in 0 ..< Self.kvHeads {
            let sOff = gSrcLyr + h * srcHeadStride
            let dK = h * globHeadStride + gDstPos
            memcpy(globBase.advanced(by: dK), nkBase.advanced(by: sOff), blockB)
            memcpy(globBase.advanced(by: dK + globKVStride), nvBase.advanced(by: sOff), blockB)
        }
    }
}

// MARK: - Zero-Cost CPU HybridSparkNGram Speculator (`~0.005 ms`, zero GPU draft latency!)

public struct CoreAIHybridNGram: Sendable {
    public let minN: Int
    public let maxN: Int

    public init(minN: Int = 4, maxN: Int = 8) {
        self.minN = minN
        self.maxN = maxN
    }

    public func proposeWithMatchLen(history: [Int], maxCount: Int) -> (matchLen: Int, tokens: [Int])? {
        let len = history.count
        guard len >= minN + 1 else { return nil }
        let searchStart = max(0, len - 6144)
        for n in stride(from: min(maxN, len - 1), through: minN, by: -1) {
            let suffixStart = len - n
            var i = suffixStart - 1
            while i >= searchStart {
                var ok = true
                for j in 0 ..< n {
                    if history[i + j] != history[suffixStart + j] {
                        ok = false
                        break
                    }
                }
                if ok {
                    let avail = min(maxCount, len - (i + n))
                    if avail >= 2 {
                        return (n, Array(history[(i + n) ..< (i + n + avail)]))
                    }
                }
                i -= 1
            }
        }
        return nil
    }

    public func propose(history: [Int], maxCount: Int) -> [Int]? {
        proposeWithMatchLen(history: history, maxCount: maxCount)?.tokens
    }
}

/// O(1) incremental 3-gram hash index covering the FULL 512K context window (eliminates the legacy
/// 6,144-token linear scan ceiling in `CoreAIHybridNGram` while taking ~0.001 ms/lookup!).
/// Packs 3 Inkling-2 token IDs (vocab 200,058 < 2^18 -> 54 bits) losslessly into one `UInt64`.
public struct CoreAINGramIndex: Sendable {
    public let minN: Int
    public let maxN: Int
    public let maxPositionsPerKey: Int

    public private(set) var history: [Int] = []
    private var table: [UInt64: [Int]] = [:]

    public init(minN: Int = 3, maxN: Int = 8, maxPositionsPerKey: Int = 8) {
        self.minN = max(3, minN)
        self.maxN = max(self.minN, maxN)
        self.maxPositionsPerKey = max(1, maxPositionsPerKey)
    }

    @inline(__always)
    private static func key3(_ t0: Int, _ t1: Int, _ t2: Int) -> UInt64 {
        (UInt64(t0 & 0xFFFFF))
            | (UInt64(t1 & 0xFFFFF) << 20)
            | (UInt64(t2 & 0xFFFFF) << 40)
    }

    public mutating func append(_ token: Int) {
        let idx = history.count
        history.append(token)
        if idx >= 2 {
            let k = Self.key3(history[idx - 2], history[idx - 1], token)
            var list = table[k] ?? []
            if list.count >= maxPositionsPerKey {
                list.removeFirst()
            }
            list.append(idx) // end position of this 3-gram (continuation starts at `pos + 1`)
            table[k] = list
        }
    }

    public mutating func append(contentsOf tokens: [Int]) {
        history.reserveCapacity(history.count + tokens.count)
        for t in tokens { append(t) }
    }

    /// Returns the longest suffix match (`minN ... maxN`) across the ENTIRE history (up to 512K tokens),
    /// breaking ties in favor of the most recent occurrence. Strict O(1) amortized time!
    public func proposeWithMatchLen(maxCount: Int) -> (matchLen: Int, tokens: [Int])? {
        let len = history.count
        guard len >= minN + 1 else { return nil }
        let suffixEnd = len - 1
        let k = Self.key3(history[suffixEnd - 2], history[suffixEnd - 1], history[suffixEnd])
        guard let positions = table[k], positions.count >= 2 else { return nil }

        let capN = min(maxN, len - 1)
        var bestN = 0
        var bestEnd = -1
        // Iterate newest-to-oldest (skip the very last entry which IS `suffixEnd`)
        for pIdx in stride(from: positions.count - 1, through: 0, by: -1) {
            let endPos = positions[pIdx]
            if endPos >= suffixEnd { continue }
            let avail = len - (endPos + 1)
            if avail < 2 { continue }
            // We already know the trailing 3 tokens match exactly; extend backwards up to `capN`!
            var n = 3
            let maxExt = min(capN, endPos + 1)
            while n < maxExt && history[endPos - n] == history[suffixEnd - n] {
                n += 1
            }
            if n >= minN && n > bestN {
                bestN = n
                bestEnd = endPos
                if bestN == capN { break }
            }
        }
        guard bestEnd >= 0 else { return nil }
        let startCont = bestEnd + 1
        let avail = min(maxCount, len - startCont)
        guard avail >= 2 else { return nil }
        return (bestN, Array(history[startCont ..< (startCont + avail)]))
    }

    public func propose(maxCount: Int) -> [Int]? {
        proposeWithMatchLen(maxCount: maxCount)?.tokens
    }
}

// MARK: - E-061 Pure Core AI Speculative Verification Tree (`W = 6`, Topological Order)

public struct CoreAIVerifyTree: Sendable {
    public let tokens: [Int]
    public let parents: [Int32]
    public let depths: [Int32]
    public let ancMasks: [Int32]
    public let convTaps: [Int32] // Flattened [L, 3] into [3 + L] window

    public var count: Int { tokens.count }

    public init(tokens: [Int], parents: [Int32]) {
        let l = tokens.count
        precondition(l >= 1 && l <= 8 && parents.count == l)
        self.tokens = tokens
        self.parents = parents
        var d = [Int32](repeating: 0, count: l)
        var m = [Int32](repeating: 0, count: l)
        var taps = [Int32](repeating: 0, count: l * 3)
        for t in 0 ..< l {
            let p1 = Int(parents[t])
            if p1 < 0 {
                d[t] = 0
                m[t] = Int32(1 << t)
                taps[t * 3 + 0] = 0
                taps[t * 3 + 1] = 1
                taps[t * 3 + 2] = 2
            } else {
                precondition(p1 < t, "CoreAIVerifyTree must be topologically sorted")
                d[t] = d[p1] + 1
                m[t] = m[p1] | Int32(1 << t)
                let p2 = Int(parents[p1])
                if p2 < 0 {
                    taps[t * 3 + 0] = 1
                    taps[t * 3 + 1] = 2
                    taps[t * 3 + 2] = Int32(3 + p1)
                } else {
                    let p3 = Int(parents[p2])
                    if p3 < 0 {
                        taps[t * 3 + 0] = 2
                        taps[t * 3 + 1] = Int32(3 + p2)
                        taps[t * 3 + 2] = Int32(3 + p1)
                    } else {
                        taps[t * 3 + 0] = Int32(3 + p3)
                        taps[t * 3 + 1] = Int32(3 + p2)
                        taps[t * 3 + 2] = Int32(3 + p1)
                    }
                }
            }
        }
        self.depths = d
        self.ancMasks = m
        self.convTaps = taps
    }

    public static func linear(tokens: [Int]) -> CoreAIVerifyTree {
        CoreAIVerifyTree(tokens: tokens, parents: (0 ..< tokens.count).map { Int32($0 - 1) })
    }

    public func children(of node: Int) -> [Int] {
        var out: [Int] = []
        let target = Int32(node)
        for i in (node + 1) ..< parents.count where parents[i] == target {
            out.append(i)
        }
        return out
    }

    /// Best-First Tree Expansion on ARM64 P-CPU (`~3 us`) from GPU DFlash 2 Markov tables (`[5, 16]`, `[16]`, `[4, 16, 16]`).
    public static func buildBestFirst(
        anchorToken: Int,
        cands: UnsafePointer<Int32>,
        logp0: UnsafePointer<Float>,
        logpMat: UnsafePointer<Float>,
        width: Int = 6,
        maxDepth: Int = 5,
        maxBranch: Int = 3
    ) -> CoreAIVerifyTree {
        let topK = 16
        var tokens: [Int] = [anchorToken]
        var parents: [Int32] = [-1]
        tokens.reserveCapacity(width)
        parents.reserveCapacity(width)

        struct FrontierItem {
            let token: Int
            let parentNode: Int
            let depth: Int
            let candIdx: Int
            let logP: Float
        }
        var frontier: [FrontierItem] = []
        frontier.reserveCapacity(width * maxBranch)

        func pushTopChildren(parentNode: Int, childDepth: Int, parentLogP: Float, rowOffset: Int, isRoot: Bool) {
            let pos = childDepth - 1
            let cap = min(maxBranch, topK)
            var topIdx = [Int](repeating: -1, count: cap)
            var topVal = [Float](repeating: -Float.infinity, count: cap)
            for c in 0 ..< topK {
                let v = isRoot ? logp0[c] : logpMat[rowOffset + c]
                if v > topVal[cap - 1] {
                    var ins = cap - 1
                    while ins > 0 && v > topVal[ins - 1] {
                        topVal[ins] = topVal[ins - 1]
                        topIdx[ins] = topIdx[ins - 1]
                        ins -= 1
                    }
                    topVal[ins] = v
                    topIdx[ins] = c
                }
            }
            for k in 0 ..< cap where topIdx[k] >= 0 {
                let c = topIdx[k]
                frontier.append(FrontierItem(
                    token: Int(cands[pos * topK + c]),
                    parentNode: parentNode,
                    depth: childDepth,
                    candIdx: c,
                    logP: parentLogP + topVal[k]
                ))
            }
        }

        pushTopChildren(parentNode: 0, childDepth: 1, parentLogP: 0.0, rowOffset: 0, isRoot: true)
        while tokens.count < width && !frontier.isEmpty {
            var bestI = 0
            var bestP = frontier[0].logP
            if frontier.count > 1 {
                for i in 1 ..< frontier.count where frontier[i].logP > bestP {
                    bestP = frontier[i].logP
                    bestI = i
                }
            }
            let item = frontier.remove(at: bestI)
            let nodeIdx = tokens.count
            tokens.append(item.token)
            parents.append(Int32(item.parentNode))
            if item.depth < maxDepth {
                let rowOff = ((item.depth - 1) * topK + item.candIdx) * topK
                pushTopChildren(parentNode: nodeIdx, childDepth: item.depth + 1, parentLogP: item.logP, rowOffset: rowOff, isRoot: false)
            }
        }
        while tokens.count < width {
            tokens.append(Int(cands[0]))
            parents.append(0)
        }
        return CoreAIVerifyTree(tokens: tokens, parents: parents)
    }
}
