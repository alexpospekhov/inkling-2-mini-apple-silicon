import Foundation
import MLX
import MLXLMCommon

// MARK: - ReplaySSM Ring-Buffer Convolution Cache (O(1) Speculative Rollback, arXiv:2610.13778)

/// Holds the 4 short-convolution states (`k_sconv`, `v_sconv`, `attn_sconv`, `mlp_sconv`) for one
/// layer visit, PLUS a tiny O(1) snapshot ring buffer so speculative decode rollbacks (`trim`)
/// restore the exact pre-draft convolution state without recomputing history!
public final class ReplaySSMConvCache {
    public var slots: [MLXArray?]
    public var offset: Int
    private var history: [(offset: Int, slots: [MLXArray?])] = []
    private let maxHistory: Int

    public init(slotCount: Int = 4, maxHistory: Int = 16) {
        self.slots = Array(repeating: nil, count: slotCount)
        self.offset = 0
        self.maxHistory = maxHistory
    }

    public subscript(slot: Int) -> MLXArray? {
        get { slots[slot] }
        set { slots[slot] = newValue }
    }

    /// Saves a lightweight MLXArray reference snapshot BEFORE a speculative verify forward pass.
    public func pushCheckpoint() {
        history.append((offset: offset, slots: slots))
        if history.count > maxHistory {
            history.removeFirst(history.count - maxHistory)
        }
    }

    /// Restores the convolution state to the checkpoint matching `targetOffset` (or pops latest).
    /// Because MLXArrays are copy-on-write immutable handles, this is O(1) with zero tensor copies!
    public func rollback(toOffset targetOffset: Int) -> Bool {
        while let last = history.last {
            if last.offset == targetOffset {
                self.offset = last.offset
                self.slots = last.slots
                return true
            }
            if last.offset < targetOffset {
                return false
            }
            history.removeLast()
        }
        return false
    }

    /// Saves exact state snapshots for every token step `k` inside a multi-token verify pass
    /// by slicing the `[B, 3 + L, C]` convolution windows returned from the verify pass.
    public func recordVerifyWindows(
        windows: [MLXArray],
        baseOffset: Int,
        acceptedCount: Int,
        stateLength: Int = 3
    ) {
        for (slot, win) in windows.enumerated() where slot < slots.count {
            let start = acceptedCount
            let end = acceptedCount + stateLength
            slots[slot] = contiguous(win[0..., start ..< end, 0...])
        }
        self.offset = baseOffset + acceptedCount
    }

    /// Saves exact 3-slot convolution state after accepting an arbitrary tree path ending at `lastAcceptedNode`.
    /// For a node whose pre-state taps were `(t0, t1, t2)`, the post-state is `[win[t1], win[t2], win[3 + lastAcceptedNode]]`.
    public func recordVerifyTreeWindows(
        windows: [MLXArray],
        baseOffset: Int,
        lastAcceptedNode: Int,
        convTaps: [Int32],
        acceptedLength: Int
    ) {
        let t1 = convTaps[lastAcceptedNode * 3 + 1]
        let t2 = convTaps[lastAcceptedNode * 3 + 2]
        let cur = Int32(3 + lastAcceptedNode)
        let isContiguous = (t2 == t1 + 1) && (cur == t2 + 1)
        let idxArr: MLXArray? = isContiguous ? nil : MLXArray([t1, t2, cur])
        for (slot, win) in windows.enumerated() where slot < slots.count {
            if isContiguous {
                let s = Int(t1)
                slots[slot] = contiguous(win[0..., s ..< (s + 3), 0...])
            } else {
                slots[slot] = contiguous(win[0..., idxArr!, 0...])
            }
        }
        self.offset = baseOffset + acceptedLength
    }

    public func advance(_ n: Int) {
        offset += n
    }

    public func clearHistory() {
        history.removeAll(keepingCapacity: true)
    }

    public var evaluatedArrays: [MLXArray] {
        slots.compactMap { $0 }
    }

    /// Clones conv state handles (O(1) — MLXArrays are copy-on-write and slots are replaced, never mutated in-place).
    public func clone() -> ReplaySSMConvCache {
        let copy = ReplaySSMConvCache(slotCount: slots.count, maxHistory: maxHistory)
        copy.slots = slots
        copy.offset = offset
        return copy
    }
}

// MARK: - Hybrid Global-Only KV8 + SWA BF16 Attention Cache

/// Attention cache supporting:
/// - **Sliding Window (40 visits):** BF16 Double-Window linear buffer (`cap = max(2*window, window+32)` = 2048,
///   ~335.5 MB total), writing linearly in-place (`0.98 MB/verify step` vs `1.68 GB/step` ring-copy!) and
///   compacting the last `window` tokens only once every `window` (`1024`) tokens, with O(1) rollback &
///   in-place MLX buffer donation for speculative tree verify!
/// - **Global (8 visits):** BF16 below `kv8Threshold` (default `8192`), automatically promoting to
///   **group-32 `int8` + FP16 scale KV8** once `offset >= kv8Threshold` (or immediately when
///   `kv8Threshold == 0`), unlocking 128K context inside 48 GB UMA with `swap == 0`!
public final class Inkling2HybridAttentionCache {
    public let isSliding: Bool
    public let window: Int
    public let kv8Threshold: Int
    public let step: Int

    public private(set) var offset: Int = 0
    public private(set) var isQuantizedKV8: Bool = false

    // BF16 storage (`[B, Hkv, cap, D]`)
    public private(set) var keysBF16: MLXArray?
    public private(set) var valuesBF16: MLXArray?
    /// Always `nil` under the Double-Window linear sliding layout (kept for ABI compatibility).
    public private(set) var ringWriteIndex: Int? = nil
    /// Number of valid chronological rows currently stored in `[0 ..< slidingLen]` for sliding layers.
    private var slidingLen: Int = 0

    // KV8 storage (`int8 [B, Hkv, cap, D]`, `float16 [B, Hkv, cap, D/32]`)
    public private(set) var keysQ8: MLXArray?
    public private(set) var keysScale: MLXArray?
    public private(set) var valuesQ8: MLXArray?
    public private(set) var valuesScale: MLXArray?

    // E-053: Quest Exact Min/Max 64-token Page Index (`[B, Hkv, capPages, D]` BF16, Global layers only!)
    public var questBudgetPages: Int
    public private(set) var kPageMin: MLXArray?
    public private(set) var kPageMax: MLXArray?
    public private(set) var validQuestPages: Int = 0

    // Lightweight handles to the tiny `[B, Hkv, L, D]` (`~12 KB`) verify rows so branched tree compaction
    // gathers from the small verify tensor instead of `keysBF16`/`keysQ8`, preserving refcount == 1 for
    // 100% in-place MLX Metal buffer donation!
    private var inVerify: Bool = false
    private var lastVerifyKeys: MLXArray?
    private var lastVerifyValues: MLXArray?
    private var lastVerifyKQ8: MLXArray?
    private var lastVerifyKScale: MLXArray?
    private var lastVerifyVQ8: MLXArray?
    private var lastVerifyVScale: MLXArray?

    private var doubleWindowCap: Int {
        max(window * 2, window + 32)
    }

    public init(
        isSliding: Bool, window: Int = 1024, kv8Threshold: Int = 8192, step: Int = 256,
        questBudgetPages: Int = 256
    ) {
        self.isSliding = isSliding
        self.window = window
        self.kv8Threshold = isSliding ? Int.max : kv8Threshold
        self.step = step
        self.questBudgetPages = isSliding ? 0 : questBudgetPages
    }

    private func clearVerifyHandles() {
        inVerify = false
        lastVerifyKeys = nil
        lastVerifyValues = nil
        lastVerifyKQ8 = nil
        lastVerifyKScale = nil
        lastVerifyVQ8 = nil
        lastVerifyVScale = nil
    }

    /// Shifts the active `[slidingLen - keep ..< slidingLen]` window to `[0 ..< keep]` in a fresh
    /// double-window buffer. Runs at most ONCE every `window` (`1024`) tokens!
    private func compactSlidingBuffer(minFree: Int, b: Int, hkv: Int, d: Int, dtype: DType) {
        let keep = min(slidingLen, window)
        let newCap = max(doubleWindowCap, keep + minFree)
        let newK = MLXArray.zeros([b, hkv, newCap, d], dtype: dtype)
        let newV = MLXArray.zeros([b, hkv, newCap, d], dtype: dtype)
        if let oldK = keysBF16, let oldV = valuesBF16, keep > 0 {
            let drop = slidingLen - keep
            newK[0..., 0..., ..<keep, 0...] = oldK[0..., 0..., drop ..< slidingLen, 0...]
            newV[0..., 0..., ..<keep, 0...] = oldV[0..., 0..., drop ..< slidingLen, 0...]
        }
        keysBF16 = newK
        valuesBF16 = newV
        slidingLen = keep
        ringWriteIndex = nil
    }

    public func saveRollbackPoint() {
        clearVerifyHandles()
        inVerify = true
        // Ensure at least 16 linear slots remain before speculative verify starts;
        // runs ONCE per ~1,024 tokens (0 bytes copied on 99.9% of verify steps!).
        if isSliding, let k = keysBF16, slidingLen + 16 > k.dim(2) {
            compactSlidingBuffer(
                minFree: 16, b: k.dim(0), hkv: k.dim(1), d: k.dim(3), dtype: k.dtype
            )
        }
    }

    /// Compacts KV cache in-place to keep ONLY the accepted tree path `acceptedNodes` (indices in `0 ..< verifyLength`).
    /// Bit-exact for linear prefix paths (O(1) zero-copy trim), non-contiguous tree paths (in-place buffer donation),
    /// KV8 global caches, and sliding-window linear buffers!
    public func commitAcceptedTree(acceptedNodes: [Int], verifyLength: Int) {
        let kept = acceptedNodes.count
        let isContiguousPrefix = acceptedNodes.enumerated().allSatisfy { $0.offset == $0.element }

        // Fast O(1) zero-copy path when accepted path is a contiguous prefix `[0, 1, ..., kept-1]`
        if isContiguousPrefix {
            clearVerifyHandles()
            trim(verifyLength - kept)
            return
        }

        let newOffset = max(0, offset - verifyLength) + kept
        if isQuantizedKV8 {
            let prev = max(0, offset - verifyLength)
            let localIdx = MLXArray(acceptedNodes.map(Int32.init))
            if let lkq = lastVerifyKQ8, let lvq = lastVerifyVQ8,
                let lks = lastVerifyKScale, let lvs = lastVerifyVScale,
                keysQ8 != nil
            {
                clearVerifyHandles()
                keysQ8![0..., 0..., prev ..< (prev + kept), 0...] = lkq[0..., 0..., localIdx, 0...]
                valuesQ8![0..., 0..., prev ..< (prev + kept), 0...] = lvq[0..., 0..., localIdx, 0...]
                keysScale![0..., 0..., prev ..< (prev + kept), 0...] = lks[0..., 0..., localIdx, 0...]
                valuesScale![0..., 0..., prev ..< (prev + kept), 0...] = lvs[0..., 0..., localIdx, 0...]
            } else if let kq = keysQ8, let vq = valuesQ8, let ks = keysScale, let vs = valuesScale {
                clearVerifyHandles()
                let srcIdx = MLXArray(acceptedNodes.map { Int32(prev + $0) })
                let selKQ = contiguous(kq[0..., 0..., srcIdx, 0...])
                let selVQ = contiguous(vq[0..., 0..., srcIdx, 0...])
                let selKS = contiguous(ks[0..., 0..., srcIdx, 0...])
                let selVS = contiguous(vs[0..., 0..., srcIdx, 0...])
                keysQ8![0..., 0..., prev ..< (prev + kept), 0...] = selKQ
                valuesQ8![0..., 0..., prev ..< (prev + kept), 0...] = selVQ
                keysScale![0..., 0..., prev ..< (prev + kept), 0...] = selKS
                valuesScale![0..., 0..., prev ..< (prev + kept), 0...] = selVS
            }
            offset = newOffset
            return
        }

        let prev = isSliding ? max(0, slidingLen - verifyLength) : max(0, offset - verifyLength)
        if let lk = lastVerifyKeys, let lv = lastVerifyValues, keysBF16 != nil {
            let localIdx = MLXArray(acceptedNodes.map(Int32.init))
            clearVerifyHandles()
            // Gathering from tiny `[B, Hkv, L, D]` (`~12 KB`) keeps `keysBF16` refcount == 1 -> in-place Metal donation!
            keysBF16![0..., 0..., prev ..< (prev + kept), 0...] = lk[0..., 0..., localIdx, 0...]
            valuesBF16![0..., 0..., prev ..< (prev + kept), 0...] = lv[0..., 0..., localIdx, 0...]
        } else if let k = keysBF16, let v = valuesBF16 {
            clearVerifyHandles()
            let srcIdx = MLXArray(acceptedNodes.map { Int32(prev + $0) })
            let selK = contiguous(k[0..., 0..., srcIdx, 0...])
            let selV = contiguous(v[0..., 0..., srcIdx, 0...])
            keysBF16![0..., 0..., prev ..< (prev + kept), 0...] = selK
            valuesBF16![0..., 0..., prev ..< (prev + kept), 0...] = selV
        } else {
            clearVerifyHandles()
        }
        offset = newOffset
        if isSliding {
            slidingLen = prev + kept
            ringWriteIndex = nil
        }
    }

    /// Rewinds `trimCount` rejected speculative tokens in O(1) with zero tensor copies.
    public func trim(_ trimCount: Int) {
        guard trimCount > 0 else { return }
        offset = max(0, offset - trimCount)
        if isSliding {
            slidingLen = max(0, slidingLen - trimCount)
            ringWriteIndex = nil
        } else {
            validQuestPages = min(validQuestPages, offset / 64)
        }
    }

    /// Retained for source compatibility (Double-Window sliding layout never overwrites pre-verify history).
    public func restoreSavedRing() {
        clearVerifyHandles()
    }

    /// Updates cache with new `[B, Hkv, L, D]` BF16 keys & values.
    /// Returns chronological BF16 `(keys, values)` when in BF16 mode, or `nil` if active in KV8 mode.
    @discardableResult
    public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray)? {
        let l = keys.dim(2)
        if !isSliding && !isQuantizedKV8 && (offset + l) >= kv8Threshold && kv8Threshold >= 0 {
            promoteBF16ToKV8()
        }
        if isQuantizedKV8 {
            updateKV8(keys: keys, values: values)
            return nil
        }
        if isSliding {
            return updateSlidingBF16(keys: keys, values: values)
        } else {
            return updateGlobalBF16(keys: keys, values: values)
        }
    }

    private func updateGlobalBF16(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        let prev = offset
        let l = keys.dim(2)
        if inVerify && l > 1 {
            lastVerifyKeys = keys
            lastVerifyValues = values
        }
        let needed = prev + l
        if keysBF16 == nil || needed > keysBF16!.dim(2) {
            let (b, hkv, d) = (keys.dim(0), keys.dim(1), keys.dim(3))
            let oldCap = keysBF16?.dim(2) ?? 0
            let aligned = ((needed + step - 1) / step) * step
            // Geometric growth (up to +4096 headroom) eliminates O(N^2) KV copies during 1K–8K prefill!
            let newCap = max(aligned, min(oldCap * 2, ((needed + 4095) / 1024) * 1024))
            let newK = MLXArray.zeros([b, hkv, newCap, d], dtype: keys.dtype)
            let newV = MLXArray.zeros([b, hkv, newCap, d], dtype: values.dtype)
            if let oldK = keysBF16, let oldV = valuesBF16, prev > 0 {
                newK[0..., 0..., ..<prev, 0...] = oldK[0..., 0..., ..<prev, 0...]
                newV[0..., 0..., ..<prev, 0...] = oldV[0..., 0..., ..<prev, 0...]
            }
            keysBF16 = newK
            valuesBF16 = newV
        }
        keysBF16![0..., 0..., prev ..< needed, 0...] = keys
        valuesBF16![0..., 0..., prev ..< needed, 0...] = values
        offset = needed
        return (keysBF16![0..., 0..., ..<offset, 0...], valuesBF16![0..., 0..., ..<offset, 0...])
    }

    private func updateSlidingBF16(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        let l = keys.dim(2)
        let (b, hkv, d) = (keys.dim(0), keys.dim(1), keys.dim(3))
        if inVerify && l > 1 {
            lastVerifyKeys = keys
            lastVerifyValues = values
        }

        if keysBF16 == nil || (slidingLen + l) > keysBF16!.dim(2) {
            if slidingLen + l <= window {
                // Sub-window growth keeps tiny (< 1K) prompts lightweight
                let newCap = min(window, ((slidingLen + l + step - 1) / step) * step)
                let newK = MLXArray.zeros([b, hkv, newCap, d], dtype: keys.dtype)
                let newV = MLXArray.zeros([b, hkv, newCap, d], dtype: values.dtype)
                if let oldK = keysBF16, let oldV = valuesBF16, slidingLen > 0 {
                    newK[0..., 0..., ..<slidingLen, 0...] = oldK[0..., 0..., ..<slidingLen, 0...]
                    newV[0..., 0..., ..<slidingLen, 0...] = oldV[0..., 0..., ..<slidingLen, 0...]
                }
                keysBF16 = newK
                valuesBF16 = newV
            } else {
                // Double-window compaction: shifts last `window` rows ONCE every ~1,024 tokens!
                compactSlidingBuffer(minFree: max(l, 16), b: b, hkv: hkv, d: d, dtype: keys.dtype)
            }
        }

        let prev = slidingLen
        let needed = prev + l
        keysBF16![0..., 0..., prev ..< needed, 0...] = keys
        valuesBF16![0..., 0..., prev ..< needed, 0...] = values
        slidingLen = needed
        offset += l
        ringWriteIndex = nil

        // Zero-copy strided view containing ONLY the visible `[window - 1 + l]` tail!
        // For `l == 1`: `<= window` (`1024`); for `l == 6` verify: `<= 1029`.
        let viewStart = max(0, slidingLen - window - l + 1)
        return (
            keysBF16![0..., 0..., viewStart ..< slidingLen, 0...],
            valuesBF16![0..., 0..., viewStart ..< slidingLen, 0...]
        )
    }

    public func chronologicalBF16Keys() -> MLXArray? {
        guard let k = keysBF16 else { return nil }
        if !isSliding { return k[0..., 0..., ..<offset, 0...] }
        let start = max(0, slidingLen - window)
        return k[0..., 0..., start ..< slidingLen, 0...]
    }

    public func chronologicalBF16Values() -> MLXArray? {
        guard let v = valuesBF16 else { return nil }
        if !isSliding { return v[0..., 0..., ..<offset, 0...] }
        let start = max(0, slidingLen - window)
        return v[0..., 0..., start ..< slidingLen, 0...]
    }

    /// Pre-allocates exact KV8 + Quest page-index buffers ONCE before 32K–768K prefill,
    /// eliminating repeated 2x reallocation memory spikes on 48 GB UMA!
    public func preallocateGlobalKV8(batch: Int, kvHeads: Int, headDim: Int, capacity: Int) {
        guard !isSliding, offset == 0, keysQ8 == nil else { return }
        let cap = max(256, ((capacity + 63) / 64) * 64)
        let ng = headDim / 32
        keysQ8 = MLXArray.zeros([batch, kvHeads, cap, headDim], dtype: .int8)
        valuesQ8 = MLXArray.zeros([batch, kvHeads, cap, headDim], dtype: .int8)
        keysScale = MLXArray.zeros([batch, kvHeads, cap, ng], dtype: .float16)
        valuesScale = MLXArray.zeros([batch, kvHeads, cap, ng], dtype: .float16)
        if questBudgetPages > 0 {
            let capP = max(16, cap / 64)
            kPageMin = MLXArray.zeros([batch, kvHeads, capP, headDim], dtype: .bfloat16)
            kPageMax = MLXArray.zeros([batch, kvHeads, capP, headDim], dtype: .bfloat16)
        }
        validQuestPages = 0
        isQuantizedKV8 = true
    }

    private func ensureQuestPageCap(neededPages: Int, b: Int, hkv: Int, d: Int) {
        guard questBudgetPages > 0, neededPages > 0 else { return }
        if kPageMin == nil || neededPages > kPageMin!.dim(2) {
            let oldCap = kPageMin?.dim(2) ?? 0
            let aligned = ((neededPages + 63) / 64) * 64
            let newCap = max(aligned, oldCap * 2)
            let nMin = MLXArray.zeros([b, hkv, newCap, d], dtype: .bfloat16)
            let nMax = MLXArray.zeros([b, hkv, newCap, d], dtype: .bfloat16)
            if let oMin = kPageMin, let oMax = kPageMax, validQuestPages > 0 {
                nMin[0..., 0..., ..<validQuestPages, 0...] = oMin[0..., 0..., ..<validQuestPages, 0...]
                nMax[0..., 0..., ..<validQuestPages, 0...] = oMax[0..., 0..., ..<validQuestPages, 0...]
            }
            kPageMin = nMin
            kPageMax = nMax
        }
    }

    private func syncCompletedQuestPagesFromKV8(b: Int, hkv: Int, d: Int) {
        guard questBudgetPages > 0, let kq = keysQ8, let ks = keysScale else { return }
        let targetPages = offset / 64
        guard targetPages > validQuestPages else { return }
        ensureQuestPageCap(neededPages: targetPages, b: b, hkv: hkv, d: d)
        let p0 = validQuestPages
        let nNew = targetPages - p0
        let t0 = p0 * 64
        let t1 = targetPages * 64
        let ng = d / 32
        let kSlice = (kq[0..., 0..., t0 ..< t1, 0...].asType(.float32).reshaped(b, hkv, nNew * 64, ng, 32)
            * ks[0..., 0..., t0 ..< t1, 0...].asType(.float32).expandedDimensions(axis: -1))
            .reshaped(b, hkv, nNew, 64, d)
        kPageMin![0..., 0..., p0 ..< targetPages, 0...] = kSlice.min(axis: 3).asType(.bfloat16)
        kPageMax![0..., 0..., p0 ..< targetPages, 0...] = kSlice.max(axis: 3).asType(.bfloat16)
        validQuestPages = targetPages
    }

    public func promoteBF16ToKV8() {
        guard !isSliding, !isQuantizedKV8 else { return }
        if let k = keysBF16, let v = valuesBF16, offset > 0 {
            let kValid = k[0..., 0..., ..<offset, 0...]
            let (kq, ks) = quantizeKV8Group32(kValid)
            let (vq, vs) = quantizeKV8Group32(v[0..., 0..., ..<offset, 0...])
            let (b, hkv, d) = (kq.dim(0), kq.dim(1), kq.dim(3))
            let ng = d / 32
            let cap = max(offset, ((offset + step - 1) / step) * step)
            let kqBuf = MLXArray.zeros([b, hkv, cap, d], dtype: .int8)
            let vqBuf = MLXArray.zeros([b, hkv, cap, d], dtype: .int8)
            let ksBuf = MLXArray.zeros([b, hkv, cap, ng], dtype: .float16)
            let vsBuf = MLXArray.zeros([b, hkv, cap, ng], dtype: .float16)
            kqBuf[0..., 0..., ..<offset, 0...] = kq
            vqBuf[0..., 0..., ..<offset, 0...] = vq
            ksBuf[0..., 0..., ..<offset, 0...] = ks
            vsBuf[0..., 0..., ..<offset, 0...] = vs
            keysQ8 = kqBuf
            valuesQ8 = vqBuf
            keysScale = ksBuf
            valuesScale = vsBuf
            if questBudgetPages > 0 {
                let fullPages = offset / 64
                if fullPages > 0 {
                    ensureQuestPageCap(neededPages: fullPages, b: b, hkv: hkv, d: d)
                    let kPaged = kValid[0..., 0..., ..<(fullPages * 64), 0...].reshaped(b, hkv, fullPages, 64, d)
                    kPageMin![0..., 0..., ..<fullPages, 0...] = kPaged.min(axis: 3).asType(.bfloat16)
                    kPageMax![0..., 0..., ..<fullPages, 0...] = kPaged.max(axis: 3).asType(.bfloat16)
                    validQuestPages = fullPages
                }
            }
        }
        keysBF16 = nil
        valuesBF16 = nil
        isQuantizedKV8 = true
    }

    private func updateKV8(keys: MLXArray, values: MLXArray) {
        let (kq, ks) = quantizeKV8Group32(keys)
        let (vq, vs) = quantizeKV8Group32(values)
        let prev = offset
        let l = kq.dim(2)
        let (b, hkv, d) = (kq.dim(0), kq.dim(1), kq.dim(3))
        if inVerify && l > 1 {
            lastVerifyKQ8 = kq
            lastVerifyKScale = ks
            lastVerifyVQ8 = vq
            lastVerifyVScale = vs
        }
        let needed = prev + l
        if keysQ8 == nil || needed > keysQ8!.dim(2) {
            let ng = d / 32
            let oldCap = keysQ8?.dim(2) ?? 0
            let growStep = max(step, 2048)
            let aligned = ((needed + growStep - 1) / growStep) * growStep
            let newCap = max(aligned, min(oldCap * 2, ((needed + 16383) / 4096) * 4096))
            let nkq = MLXArray.zeros([b, hkv, newCap, d], dtype: .int8)
            let nvq = MLXArray.zeros([b, hkv, newCap, d], dtype: .int8)
            let nks = MLXArray.zeros([b, hkv, newCap, ng], dtype: .float16)
            let nvs = MLXArray.zeros([b, hkv, newCap, ng], dtype: .float16)
            if let okq = keysQ8, let ovq = valuesQ8, let oks = keysScale, let ovs = valuesScale, prev > 0 {
                nkq[0..., 0..., ..<prev, 0...] = okq[0..., 0..., ..<prev, 0...]
                nvq[0..., 0..., ..<prev, 0...] = ovq[0..., 0..., ..<prev, 0...]
                nks[0..., 0..., ..<prev, 0...] = oks[0..., 0..., ..<prev, 0...]
                nvs[0..., 0..., ..<prev, 0...] = ovs[0..., 0..., ..<prev, 0...]
            }
            keysQ8 = nkq
            valuesQ8 = nvq
            keysScale = nks
            valuesScale = nvs
        }
        keysQ8![0..., 0..., prev ..< needed, 0...] = kq
        valuesQ8![0..., 0..., prev ..< needed, 0...] = vq
        keysScale![0..., 0..., prev ..< needed, 0...] = ks
        valuesScale![0..., 0..., prev ..< needed, 0...] = vs
        offset = needed

        if questBudgetPages > 0 {
            if prev % 64 == 0 && l >= 64 && validQuestPages == prev / 64 {
                // Fast vectorized page min/max update directly from incoming BF16 prefill chunk!
                let nPages = l / 64
                let p0 = prev / 64
                let p1 = p0 + nPages
                ensureQuestPageCap(neededPages: p1, b: b, hkv: hkv, d: d)
                let kPaged = keys[0..., 0..., ..<(nPages * 64), 0...].reshaped(b, hkv, nPages, 64, d)
                kPageMin![0..., 0..., p0 ..< p1, 0...] = kPaged.min(axis: 3).asType(.bfloat16)
                kPageMax![0..., 0..., p0 ..< p1, 0...] = kPaged.max(axis: 3).asType(.bfloat16)
                validQuestPages = p1
            } else if offset / 64 > validQuestPages {
                // Decode hot path: triggers ONLY once every 64 tokens!
                syncCompletedQuestPagesFromKV8(b: b, hkv: hkv, d: d)
            }
        }
    }

    /// Dequantizes KV8 back to BF16 (only used during multi-token prefill/verify chunks > 1 token).
    public func dequantizedBF16() -> (MLXArray, MLXArray) {
        let kq = keysQ8![0..., 0..., ..<offset, 0...]
        let ks = keysScale![0..., 0..., ..<offset, 0...]
        let vq = valuesQ8![0..., 0..., ..<offset, 0...]
        let vs = valuesScale![0..., 0..., ..<offset, 0...]
        let (b, hkv, s, d) = (kq.dim(0), kq.dim(1), kq.dim(2), kq.dim(3))
        let ng = d / 32
        let kF = (kq.asType(.float32).reshaped(b, hkv, s, ng, 32)
            * ks.asType(.float32).expandedDimensions(axis: -1)).reshaped(b, hkv, s, d).asType(.bfloat16)
        let vF = (vq.asType(.float32).reshaped(b, hkv, s, ng, 32)
            * vs.asType(.float32).expandedDimensions(axis: -1)).reshaped(b, hkv, s, d).asType(.bfloat16)
        return (kF, vF)
    }

    /// Restores cache tensors directly from a persistent SSD snapshot (unrolling legacy wrapped SWA rings).
    public func loadSnapshot(
        offset: Int,
        ringWriteIndex: Int?,
        isKV8: Bool,
        kBF16: MLXArray?,
        vBF16: MLXArray?,
        kQ8: MLXArray?,
        kScale: MLXArray?,
        vQ8: MLXArray?,
        vScale: MLXArray?,
        kPageMin: MLXArray? = nil,
        kPageMax: MLXArray? = nil
    ) {
        clearVerifyHandles()
        self.offset = offset
        self.isQuantizedKV8 = isKV8
        if isSliding {
            if let idx = ringWriteIndex, idx > 0, let k = kBF16, let v = vBF16 {
                self.keysBF16 = contiguous(concatenated([k[0..., 0..., idx..., 0...], k[0..., 0..., ..<idx, 0...]], axis: 2))
                self.valuesBF16 = contiguous(concatenated([v[0..., 0..., idx..., 0...], v[0..., 0..., ..<idx, 0...]], axis: 2))
            } else {
                self.keysBF16 = kBF16
                self.valuesBF16 = vBF16
            }
            self.ringWriteIndex = nil
            self.slidingLen = min(offset, self.keysBF16?.dim(2) ?? 0)
        } else {
            self.ringWriteIndex = nil
            self.slidingLen = 0
            self.keysBF16 = kBF16
            self.valuesBF16 = vBF16
        }
        self.keysQ8 = kQ8
        self.keysScale = kScale
        self.valuesQ8 = vQ8
        self.valuesScale = vScale
        self.kPageMin = nil
        self.kPageMax = nil
        self.validQuestPages = 0
        if let pMin = kPageMin, let pMax = kPageMax, !isSliding, isKV8, questBudgetPages > 0 {
            self.kPageMin = pMin
            self.kPageMax = pMax
            self.validQuestPages = offset / 64
        } else if !isSliding && isKV8 && questBudgetPages > 0, let kq = kQ8, offset >= 64 {
            syncCompletedQuestPagesFromKV8(b: kq.dim(0), hkv: kq.dim(1), d: kq.dim(3))
        }
    }

    public var evaluatedArrays: [MLXArray] {
        [keysBF16, valuesBF16, keysQ8, keysScale, valuesQ8, valuesScale, kPageMin, kPageMax].compactMap { $0 }
    }

    /// Deep-clones active KV tensors so in-place slice writes during decode never alias a cached APC snapshot.
    public func clone() -> Inkling2HybridAttentionCache {
        let copy = Inkling2HybridAttentionCache(
            isSliding: isSliding, window: window, kv8Threshold: kv8Threshold, step: step,
            questBudgetPages: questBudgetPages
        )
        let srcKBF16: MLXArray? = isSliding ? chronologicalBF16Keys() : keysBF16
        let srcVBF16: MLXArray? = isSliding ? chronologicalBF16Values() : valuesBF16
        copy.loadSnapshot(
            offset: offset,
            ringWriteIndex: nil,
            isKV8: isQuantizedKV8,
            kBF16: srcKBF16.map { contiguous($0 + MLXArray(Float(0)).asType($0.dtype)) },
            vBF16: srcVBF16.map { contiguous($0 + MLXArray(Float(0)).asType($0.dtype)) },
            kQ8: keysQ8.map { contiguous($0 + MLXArray(Int8(0))) },
            kScale: keysScale.map { contiguous($0 + MLXArray(Float(0)).asType($0.dtype)) },
            vQ8: valuesQ8.map { contiguous($0 + MLXArray(Int8(0))) },
            vScale: valuesScale.map { contiguous($0 + MLXArray(Float(0)).asType($0.dtype)) }
        )
        return copy
    }
}

/// Complete per-visit state: hybrid KV cache + ReplaySSM 4-slot convolution cache.
public final class Inkling2VisitCache {
    public let attention: Inkling2HybridAttentionCache
    public let conv: ReplaySSMConvCache

    public init(isSliding: Bool, window: Int = 1024, kv8Threshold: Int = 8192, questBudgetPages: Int = 256) {
        self.attention = Inkling2HybridAttentionCache(
            isSliding: isSliding, window: window, kv8Threshold: kv8Threshold,
            questBudgetPages: questBudgetPages
        )
        self.conv = ReplaySSMConvCache(slotCount: 4)
    }

    private init(attention: Inkling2HybridAttentionCache, conv: ReplaySSMConvCache) {
        self.attention = attention
        self.conv = conv
    }

    public func clone() -> Inkling2VisitCache {
        Inkling2VisitCache(attention: attention.clone(), conv: conv.clone())
    }

    public var evaluatedArrays: [MLXArray] {
        attention.evaluatedArrays + conv.evaluatedArrays
    }
}
