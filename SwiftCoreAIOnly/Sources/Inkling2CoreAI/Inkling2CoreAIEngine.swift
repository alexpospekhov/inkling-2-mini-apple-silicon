import Accelerate
import CoreAI
import CryptoKit
import Foundation
@preconcurrency import Metal
import os

private let coreAISignposter = OSSignposter(subsystem: "com.inkling2.coreai", category: .pointsOfInterest)

public struct CoreAIModelPaths: Sendable {
    public let coreAIDir: URL
    public let tokenizerDir: URL
    public let visionStemURL: URL?
    public let visionAOTURL: URL?
    public let bookmarkCacheDir: URL?

    public init(
        coreAIDir: URL,
        tokenizerDir: URL,
        visionStemURL: URL? = nil,
        visionAOTURL: URL? = nil,
        bookmarkCacheDir: URL? = nil
    ) {
        self.coreAIDir = coreAIDir
        self.tokenizerDir = tokenizerDir
        self.visionStemURL = visionStemURL
        self.visionAOTURL = visionAOTURL
        self.bookmarkCacheDir = bookmarkCacheDir
    }
}

public enum SpeculativeDraftDepth: Sendable, Equatable {
    case fixed(Int)  // 2, 3, 4, or 6 (V3 supports 2 only)
    case auto        // Adaptive b ∈ {2, 3, 4, 6}
}

public struct CoreAIGenerationMetrics: Codable, Sendable {
    public let promptTokens: Int
    public let generatedTokens: Int
    public let tokenIds: [Int]
    public let text: String
    public let visionPreprocessMs: Double
    public let visionAneMs: Double
    public let prefillMs: Double
    public let prefillTokPerSec: Double
    public let decodeMs: Double
    public let decodeTokPerSec: Double
    public let draftMsTotal: Double
    public let verifyMsTotal: Double
    public let commitMsTotal: Double
    public let speculativeRounds: Int
    public let ngramRounds: Int
    public let meanAcceptedDrafts: Double
    public let meanDraftDepth: Double
    public let dsparkEnabled: Bool
    public let hybridNGramEnabled: Bool
    public let prefixRestoredTokens: Int
}

public struct CoreAILoadMetrics: Codable, Sendable {
    public let deviceArchitecture: String
    public let totalLoadMs: Double
    public let perBundleLoadMs: [String: Double]
    public let usedBookmarks: Bool
    public let globalKVCap: Int
}

/// Manages one stage's pre-allocated `.storageModeShared` `MTLBuffer` state bank (KV + ShortConvs).
final class StageStateBank: @unchecked Sendable {
    let bankId: String
    let orderedNames: [String]
    let tensors: [String: SharedMetalTensor]

    init(bankId: String, device: any MTLDevice, function: InferenceFunction) throws {
        self.bankId = bankId
        let desc = function.descriptor
        let names = desc.stateNames.sorted()
        var map: [String: SharedMetalTensor] = [:]
        map.reserveCapacity(names.count)
        for name in names {
            guard let vd = desc.stateDescriptor(of: name), case .ndArray(let nd) = vd else {
                throw CoreAIInkling2Error.missingDescriptor("State '\(name)' in \(bankId)")
            }
            map[name] = try SharedMetalTensor(name: "\(bankId).\(name)", device: device, descriptor: nd)
        }
        self.orderedNames = names
        self.tensors = map
    }

    func zeroAll() {
        for t in tensors.values { t.zero() }
    }

    @_lifetime(views: borrow self)
    func bind(into views: inout InferenceFunction.AsyncMutableViews) {
        for name in orderedNames {
            guard let t = tensors[name] else { continue }
            var value = t.makeAsyncMutableValue()
            views.insert(&value, for: name)
            views = unsafe _overrideLifetime(consume views, borrowing: self)
        }
    }

    /// Zero-copy `MutableViews` binding onto the exact same `.storageModeShared` `MTLBuffer`s for `InferenceFunction.run`.
    @_lifetime(views: borrow self)
    func bindSync(into views: inout InferenceFunction.MutableViews) {
        for name in orderedNames {
            guard let t = tensors[name] else { continue }
            t.insertMutableView(into: &views, for: name)
            views = unsafe _overrideLifetime(consume views, borrowing: self)
        }
    }
}

@inline(__always)
@_unsafeNonescapableResult
@_lifetime(immortal)
private func _unsafeEscapeMutableViews(
    _ views: consuming InferenceFunction.MutableViews
) -> InferenceFunction.MutableViews {
    views
}

private func runWithBankSync1(
    function: InferenceFunction,
    inputs: [String: NDArray],
    bank: StageStateBank,
    outName: String,
    outTensor: SharedMetalTensor
) async throws -> InferenceFunction.Outputs {
    var states = InferenceFunction.MutableViews()
    bank.bindSync(into: &states)
    var outViews = InferenceFunction.MutableViews()
    outTensor.insertMutableView(into: &outViews, for: outName)
    return try await function.run(
        inputs: inputs,
        states: _unsafeEscapeMutableViews(consume states),
        outputViews: _unsafeEscapeMutableViews(consume outViews)
    )
}

private func runWithBankSync2(
    function: InferenceFunction,
    inputs: [String: NDArray],
    bank: StageStateBank,
    out1Name: String,
    out1Tensor: SharedMetalTensor,
    out2Name: String,
    out2Tensor: SharedMetalTensor
) async throws -> InferenceFunction.Outputs {
    var states = InferenceFunction.MutableViews()
    bank.bindSync(into: &states)
    var outViews = InferenceFunction.MutableViews()
    out1Tensor.insertMutableView(into: &outViews, for: out1Name)
    outViews = _unsafeEscapeMutableViews(consume outViews)
    out2Tensor.insertMutableView(into: &outViews, for: out2Name)
    return try await function.run(
        inputs: inputs,
        states: _unsafeEscapeMutableViews(consume states),
        outputViews: _unsafeEscapeMutableViews(consume outViews)
    )
}

private func encodeWithBank1(
    function: InferenceFunction,
    inputs: [String: InferenceFunction.AsyncValue],
    bank: StageStateBank,
    outName: String,
    outTensor: SharedMetalTensor,
    to stream: ComputeStream
) throws -> [String: InferenceFunction.AsyncValue] {
    var states = InferenceFunction.AsyncMutableViews()
    bank.bind(into: &states)
    var outViews = InferenceFunction.AsyncMutableViews()
    var v0 = outTensor.makeAsyncMutableValue()
    outViews.insert(&v0, for: outName)
    return try function.encode(inputs: inputs, states: consume states, outputViews: consume outViews, to: stream)
}

private func encodeWithBank2(
    function: InferenceFunction,
    inputs: [String: InferenceFunction.AsyncValue],
    bank: StageStateBank,
    out1Name: String,
    out1Tensor: SharedMetalTensor,
    out2Name: String,
    out2Tensor: SharedMetalTensor,
    to stream: ComputeStream
) throws -> [String: InferenceFunction.AsyncValue] {
    var states = InferenceFunction.AsyncMutableViews()
    bank.bind(into: &states)
    var outViews = InferenceFunction.AsyncMutableViews()
    var v0 = out1Tensor.makeAsyncMutableValue()
    var v1 = out2Tensor.makeAsyncMutableValue()
    outViews.insert(&v0, for: out1Name)
    outViews.insert(&v1, for: out2Name)
    return try function.encode(inputs: inputs, states: consume states, outputViews: consume outViews, to: stream)
}

private func encodeStatelessStage1(
    function: InferenceFunction,
    inputs: [String: InferenceFunction.AsyncValue],
    bank: ExternalKVStageBank,
    chunkLen L: Int,
    outName: String,
    outTensor: SharedMetalTensor,
    to stream: ComputeStream
) throws -> [String: InferenceFunction.AsyncValue] {
    var allInputs = inputs
    allInputs["kv_swa"] = bank.kvSwa.makeAsyncValue()
    allInputs["kv_glob"] = bank.kvGlob.makeAsyncValue()
    allInputs["conv_kv"] = bank.convKv.makeAsyncValue()
    allInputs["conv_hm"] = bank.convHm.makeAsyncValue()

    var outViews = InferenceFunction.AsyncMutableViews()
    var vNK = bank.newKBufs[L]!.makeAsyncMutableValue()
    var vNV = bank.newVBufs[L]!.makeAsyncMutableValue()
    var vRKV = bank.rawKvBufs[L]!.makeAsyncMutableValue()
    var vRHM = bank.rawHmBufs[L]!.makeAsyncMutableValue()
    var vOut = outTensor.makeAsyncMutableValue()
    outViews.insert(&vNK, for: "new_k")
    outViews.insert(&vNV, for: "new_v")
    outViews.insert(&vRKV, for: "raw_kv")
    outViews.insert(&vRHM, for: "raw_hm")
    outViews.insert(&vOut, for: outName)
    return try function.encode(inputs: allInputs, outputViews: consume outViews, to: stream)
}

private func encodeStatelessStage2(
    function: InferenceFunction,
    inputs: [String: InferenceFunction.AsyncValue],
    bank: ExternalKVStageBank,
    chunkLen L: Int,
    out1Name: String,
    out1Tensor: SharedMetalTensor,
    out2Name: String,
    out2Tensor: SharedMetalTensor,
    to stream: ComputeStream
) throws -> [String: InferenceFunction.AsyncValue] {
    var allInputs = inputs
    allInputs["kv_swa"] = bank.kvSwa.makeAsyncValue()
    allInputs["kv_glob"] = bank.kvGlob.makeAsyncValue()
    allInputs["conv_kv"] = bank.convKv.makeAsyncValue()
    allInputs["conv_hm"] = bank.convHm.makeAsyncValue()

    var outViews = InferenceFunction.AsyncMutableViews()
    var vNK = bank.newKBufs[L]!.makeAsyncMutableValue()
    var vNV = bank.newVBufs[L]!.makeAsyncMutableValue()
    var vRKV = bank.rawKvBufs[L]!.makeAsyncMutableValue()
    var vRHM = bank.rawHmBufs[L]!.makeAsyncMutableValue()
    var v1 = out1Tensor.makeAsyncMutableValue()
    var v2 = out2Tensor.makeAsyncMutableValue()
    outViews.insert(&vNK, for: "new_k")
    outViews.insert(&vNV, for: "new_v")
    outViews.insert(&vRKV, for: "raw_kv")
    outViews.insert(&vRHM, for: "raw_hm")
    outViews.insert(&v1, for: out1Name)
    outViews.insert(&v2, for: out2Name)
    return try function.encode(inputs: allInputs, outputViews: consume outViews, to: stream)
}

private func encodePagedV5Stage1(
    function: InferenceFunction,
    inputs: [String: InferenceFunction.AsyncValue],
    bank: PagedExternalKVStageBank,
    chunkLen L: Int,
    outName: String,
    outTensor: SharedMetalTensor,
    to stream: ComputeStream
) throws -> [String: InferenceFunction.AsyncValue] {
    var allInputs = inputs
    allInputs["kv_swa"] = bank.kvSwa.makeAsyncValue()
    allInputs["kv_glob_q8"] = bank.globPool.kvGlobQ8.makeAsyncValue()
    allInputs["kv_glob_sc"] = bank.globPool.kvGlobSc.makeAsyncValue()
    allInputs["kv_mm"] = bank.globPool.kvMm!.makeAsyncValue()
    allInputs["kv_mm_sc"] = bank.globPool.kvMmSc!.makeAsyncValue()
    allInputs["page_table"] = bank.globPool.pageTableBuf.makeAsyncValue()
    allInputs["quest_cfg"] = bank.questCfgBuf.makeAsyncValue()
    allInputs["conv_kv"] = bank.convKv.makeAsyncValue()
    allInputs["conv_hm"] = bank.convHm.makeAsyncValue()

    var outViews = InferenceFunction.AsyncMutableViews()
    var vNK = bank.newKBufs[L]!.makeAsyncMutableValue()
    var vNV = bank.newVBufs[L]!.makeAsyncMutableValue()
    var vRKV = bank.rawKvBufs[L]!.makeAsyncMutableValue()
    var vRHM = bank.rawHmBufs[L]!.makeAsyncMutableValue()
    var vOut = outTensor.makeAsyncMutableValue()
    outViews.insert(&vNK, for: "new_k")
    outViews.insert(&vNV, for: "new_v")
    outViews.insert(&vRKV, for: "raw_kv")
    outViews.insert(&vRHM, for: "raw_hm")
    outViews.insert(&vOut, for: outName)
    return try function.encode(inputs: allInputs, outputViews: consume outViews, to: stream)
}

private func encodePagedV5Stage2(
    function: InferenceFunction,
    inputs: [String: InferenceFunction.AsyncValue],
    bank: PagedExternalKVStageBank,
    chunkLen L: Int,
    out1Name: String,
    out1Tensor: SharedMetalTensor,
    out2Name: String,
    out2Tensor: SharedMetalTensor,
    to stream: ComputeStream
) throws -> [String: InferenceFunction.AsyncValue] {
    var allInputs = inputs
    allInputs["kv_swa"] = bank.kvSwa.makeAsyncValue()
    allInputs["kv_glob_q8"] = bank.globPool.kvGlobQ8.makeAsyncValue()
    allInputs["kv_glob_sc"] = bank.globPool.kvGlobSc.makeAsyncValue()
    allInputs["kv_mm"] = bank.globPool.kvMm!.makeAsyncValue()
    allInputs["kv_mm_sc"] = bank.globPool.kvMmSc!.makeAsyncValue()
    allInputs["page_table"] = bank.globPool.pageTableBuf.makeAsyncValue()
    allInputs["quest_cfg"] = bank.questCfgBuf.makeAsyncValue()
    allInputs["conv_kv"] = bank.convKv.makeAsyncValue()
    allInputs["conv_hm"] = bank.convHm.makeAsyncValue()

    var outViews = InferenceFunction.AsyncMutableViews()
    var vNK = bank.newKBufs[L]!.makeAsyncMutableValue()
    var vNV = bank.newVBufs[L]!.makeAsyncMutableValue()
    var vRKV = bank.rawKvBufs[L]!.makeAsyncMutableValue()
    var vRHM = bank.rawHmBufs[L]!.makeAsyncMutableValue()
    var v1 = out1Tensor.makeAsyncMutableValue()
    var v2 = out2Tensor.makeAsyncMutableValue()
    outViews.insert(&vNK, for: "new_k")
    outViews.insert(&vNV, for: "new_v")
    outViews.insert(&vRKV, for: "raw_kv")
    outViews.insert(&vRHM, for: "raw_hm")
    outViews.insert(&v1, for: out1Name)
    outViews.insert(&v2, for: out2Name)
    return try function.encode(inputs: allInputs, outputViews: consume outViews, to: stream)
}

/// Bit-exact O(1) ReplaySSM Conv (`1.92 MB`) + SWA-ring (`160 KB`) backup for `b=2` (`L=3`) speculative verify rollback.
final class SpeculativeRollbackBackup: @unchecked Sendable {
    private var convCopies: [String: Data] = [:]
    private var swaSlotCopies: [String: (slot1: Int, slot2: Int, d1: Data, d2: Data)] = [:]

    func capture(banks: [StageStateBank], pos: Int) {
        convCopies.removeAll(keepingCapacity: true)
        swaSlotCopies.removeAll(keepingCapacity: true)
        let s1 = (pos + 1) % 1024
        let s2 = (pos + 2) % 1024
        let needSwaBackup = (pos >= 1022)

        for bank in banks {
            for name in bank.orderedNames {
                guard let t = bank.tensors[name] else { continue }
                let key = "\(bank.bankId).\(name)"
                if name.hasSuffix("_conv_state") {
                    convCopies[key] = Data(bytes: t.buffer.contents(), count: t.byteCount)
                } else if needSwaBackup, (name.hasSuffix("_k_cache") || name.hasSuffix("_v_cache")), t.shape.count == 3, t.shape[1] == 1024 {
                    let headStride = t.strides[0] * 2 // float16 = 2 bytes
                    let rowStride = t.strides[1] * 2  // 128 * 2 = 256 bytes
                    let rowBytes = 128 * 2
                    let base = t.buffer.contents()
                    var b1 = Data(count: 8 * rowBytes)
                    var b2 = Data(count: 8 * rowBytes)
                    b1.withUnsafeMutableBytes { p1 in
                        b2.withUnsafeMutableBytes { p2 in
                            for h in 0 ..< 8 {
                                memcpy(p1.baseAddress!.advanced(by: h * rowBytes), base.advanced(by: h * headStride + s1 * rowStride), rowBytes)
                                memcpy(p2.baseAddress!.advanced(by: h * rowBytes), base.advanced(by: h * headStride + s2 * rowStride), rowBytes)
                            }
                        }
                    }
                    swaSlotCopies[key] = (s1, s2, b1, b2)
                }
            }
        }
    }

    /// Restores exact conv_state (`[old[nKeep...], new[..<nKeep]]`) and overwritten SWA ring slots when `nKeep < 3`!
    func restore(banks: [StageStateBank], nKeep: Int) {
        guard nKeep == 1 || nKeep == 2 else { return }
        for bank in banks {
            for name in bank.orderedNames {
                guard let t = bank.tensors[name] else { continue }
                let key = "\(bank.bankId).\(name)"
                if name.hasSuffix("_conv_state"), let oldData = convCopies[key] {
                    // shape [3, C] f16 -> rowBytes = C * 2
                    let rowBytes = t.shape[1] * 2
                    let dst = t.buffer.contents()
                    let cur = Data(bytes: dst, count: 3 * rowBytes)
                    oldData.withUnsafeBytes { oldPtr in
                        cur.withUnsafeBytes { newPtr in
                            if nKeep == 1 {
                                // [old[1], old[2], new[0]]
                                memcpy(dst, oldPtr.baseAddress!.advanced(by: rowBytes), 2 * rowBytes)
                                memcpy(dst.advanced(by: 2 * rowBytes), newPtr.baseAddress!, rowBytes)
                            } else {
                                // nKeep == 2: [old[2], new[0], new[1]]
                                memcpy(dst, oldPtr.baseAddress!.advanced(by: 2 * rowBytes), rowBytes)
                                memcpy(dst.advanced(by: rowBytes), newPtr.baseAddress!, 2 * rowBytes)
                            }
                        }
                    }
                } else if let swa = swaSlotCopies[key] {
                    let headStride = t.strides[0] * 2
                    let rowStride = t.strides[1] * 2
                    let rowBytes = 128 * 2
                    let dst = t.buffer.contents()
                    if nKeep == 1 {
                        swa.d1.withUnsafeBytes { p1 in
                            for h in 0 ..< 8 {
                                memcpy(dst.advanced(by: h * headStride + swa.slot1 * rowStride), p1.baseAddress!.advanced(by: h * rowBytes), rowBytes)
                            }
                        }
                    }
                    swa.d2.withUnsafeBytes { p2 in
                        for h in 0 ..< 8 {
                            memcpy(dst.advanced(by: h * headStride + swa.slot2 * rowStride), p2.baseAddress!.advanced(by: h * rowBytes), rowBytes)
                        }
                    }
                }
            }
        }
    }
}


// MARK: - 100% Pure Apple Core AI 26.4B Inkling-2-Mini Engine (ZERO MLX, ZERO Python!)

public final class Inkling2CoreAIEngine: @unchecked Sendable {
    public static let hiddenSize = 2304
    public static let unpaddedVocab = 200_058

    public let paths: CoreAIModelPaths
    public let tokenizer: CoreAIInkling2Tokenizer
    public let device: any MTLDevice
    public let gpuErrors: GPUErrorHolder
    public private(set) var commandQueue: ErrorRecordingCommandQueue
    public private(set) var stream: ComputeStream
    // E-066: Permanent auxiliary queue/stream for Embed (469 MB) & DFlash 2 (937 MB) on V4.
    // Decoupling permanent aux functions from the replaceable Stage 0..3 commandQueue allows
    // flushing evicted prefill256/L=6 17.5 GB AGX wired residency WITHOUT leaking DFlash2/Embed IOAccelerator!
    private let auxCommandQueue: ErrorRecordingCommandQueue
    private let auxStream: ComputeStream
    public let loadMetrics: CoreAILoadMetrics
    public let vision: Inkling2CoreAIVision?

    // Models retained for lifetime of inference functions
    private let mEmbed: AIModel
    private let mStage0: AIModel
    private let mStage1: AIModel
    private let mStage2: AIModel
    private let mStage3: AIModel
    private let mDSpark: AIModel?

    // Inference functions keyed by chunk size L ∈ {1, 3, [4, 5, 7], 32} (V5: {1, 4, 16, 128}; V5.2: {1, 4, 16, 256})
    public let isStatelessV4: Bool
    public let isPagedV5: Bool
    public let isDFlash2: Bool
    public let pagedMaxLogicalPages: Int
    public let prefillChunkLen: Int
    public let hasMidPrefill256: Bool
    public let zeroDrainPrefill: Bool
    public let useGPUKVCommit: Bool
    public let useMTLIOSnapshots: Bool
    public let useFastTail16: Bool
    public let useMidChunkDrain: Bool
    public let xattnCapMid: Int
    private let metalKVCommit: MetalPagedKVCommitPipeline?
    private let v4GlobalKVCap: Int
    private let v4VirtualMaxContext: Int
    private let questProjector: CoreAIQuestQueryProjector?
    private var v4VirtualQuestActive: Bool = false
    private var v4ActiveGlobPos: Int = 0
    private var v4RecentTaps: [[[Float16]]] = Array(repeating: [], count: 8)
    public var globalKVCap: Int {
        if isPagedV5 { return pagedMaxLogicalPages * PagedGlobalKVPool.pageSize }
        if isStatelessV4 && v4VirtualMaxContext > v4GlobalKVCap { return v4VirtualMaxContext }
        return v4GlobalKVCap
    }
    public var defaultLongContextMode: LongContextMode = .auto
    private let supportedLens: [Int]
    private let fEmbed: [Int: InferenceFunction]
    private var fStage0: [Int: InferenceFunction]
    private var fStage1: [Int: InferenceFunction]
    private var fStage2: [Int: InferenceFunction]
    private var fStage3: [Int: InferenceFunction]
    private var stageLRUOrder: [Int] = []
    private let fDSparkIngest: [Int: InferenceFunction]
    private let fDSparkPropose: [Int: InferenceFunction]         // V3: C -> propose_c{C}
    private let fDSparkProposeV4: [Int: InferenceFunction]       // V4/V5: (B * 10 + C) -> propose_b{B}_c{C}

    // Legacy V3 stateful banks (empty when isStatelessV4 == true)
    private let st0: StageStateBank?
    private let st1: [StageStateBank]
    private let st2: [StageStateBank]
    private let st3: StageStateBank?
    private let stDSpark: StageStateBank?
    private let allLLMBanks: [StageStateBank]

    // Turbo V4 Zero-State External-KV banks (empty unless isStatelessV4 && !isPagedV5)
    private let ext0: ExternalKVStageBank?
    private let ext1: [ExternalKVStageBank]
    private let ext2: [ExternalKVStageBank]
    private let ext3: ExternalKVStageBank?
    private let extDSpark: ExternalKVDSparkBank?
    private let allExtBanks: [ExternalKVStageBank]

    // Turbo V5 256K Demand-Paged Q8 + Quest External-KV banks (empty when isPagedV5 == false)
    private let paged0: PagedExternalKVStageBank?
    private let paged1: [PagedExternalKVStageBank]
    private let paged2: [PagedExternalKVStageBank]
    private let paged3: PagedExternalKVStageBank?
    private let pagedDSpark: PagedExternalKVDSparkBank?
    private let dflash2Bank: DFlash2SwaBank?
    private let allPagedBanks: [PagedExternalKVStageBank]
    private var kvResidencySet: (any MTLResidencySet)? = nil

    // Pre-allocated shared I/O & handoff MTLBuffers (zero per-step allocation!)
    private var tokBufs: [Int: SharedMetalTensor] = [:]
    private var hiddenInBufs: [Int: SharedMetalTensor] = [:]
    private var posBuf: SharedMetalTensor
    private var dsPosBuf: SharedMetalTensor
    private var zeroMsgBufs: [Int: SharedMetalTensor] = [:]
    private var useZeroBuf: SharedMetalTensor
    private var useOneBuf: SharedMetalTensor
    private var logitsOutBufs: [Int: SharedMetalTensor] = [:]
    private var tap5Bufs: [Int: SharedMetalTensor] = [:]
    private var tap23Bufs: [Int: SharedMetalTensor] = [:]
    private var tap41Bufs: [Int: SharedMetalTensor] = [:]
    private var tap48Bufs: [Int: SharedMetalTensor] = [:]
    // 4 distinct scratch buffers per L (S1p0, S1p2, S2p0, S2p1) -> ZERO write-write hazards on ComputeStream!
    private var tapScratchBufs: [Int: [SharedMetalTensor]] = [:]
    private var dsTapsBufs: [Int: SharedMetalTensor] = [:]      // C ∈ {1..7, 32} -> [4, C, 2304] f16
    private var dsAnchorIdBuf: SharedMetalTensor
    private var dsAnchorEmbBuf: SharedMetalTensor
    private var dsDraftOutBuf: SharedMetalTensor                // V3 [2] i32
    private var dsDraftOutBufsV4: [Int: SharedMetalTensor] = [:] // V4 B ∈ {2,3,4,6,7} -> [B] i32
    private var df2ConfBuf: SharedMetalTensor                    // V4.6 DFlash 2 Chain-Rule conf [1] f32
    public let hasDf2Conf: Bool
    private let df2AdaptiveB7: Bool
    private let df2AdaptiveTau: Float
    public let hasVerify6Tree: Bool
    public let hasDFlash2Tree: Bool
    private var treeTapsBuf: SharedMetalTensor
    private var treeDepthsBuf: SharedMetalTensor
    private var treeMasksBuf: SharedMetalTensor
    private var df2TreeCandsBuf: SharedMetalTensor
    private var df2TreeLogp0Buf: SharedMetalTensor
    private var df2TreeLogpMatBuf: SharedMetalTensor
    private var dsLastFeatScratch: SharedMetalTensor

    private let rollbackBackup = SpeculativeRollbackBackup()
    private let ngramSpec = CoreAIHybridNGram(minN: 3, maxN: 8)
    public private(set) var position: Int = 0
    public private(set) var dsparkPosition: Int = 0
    public private(set) var historyTokens: [Int] = []
    public private(set) var lastLogits: [Float] = []
    public private(set) var last4Taps: [Float16] = [] // [4 * 2304] f16 for latest committed token
    private var recordedTaps: [[Float16]] = [[], [], [], []]
    private var recordTapsEnabled: Bool = false

    public var hasDSpark: Bool { mDSpark != nil }
    public var drafterKind: String { isDFlash2 ? (hasDFlash2Tree ? "DFlash2-TreeW6-Q4-HMMA" : "DFlash2-Q4-HMMA-SWA2048") : (hasDSpark ? "DSpark-Q4" : "none") }
    public var defaultPrimaryVerifyLen: Int { hasDFlash2Tree ? 6 : 4 }
    public var hasVision: Bool { vision != nil }
    public var visionBackendName: String { vision?.activeComputeUnit ?? "disabled" }
    public static let apcMaxCaptureTokens = 12288
    private static let apcMaxSlots = 2
    private static let pagedAPCMaxSlots = 4
    private static let visionCacheMaxEntries = 16
    private var visionCacheOrder: [String] = []
    private var visionCache: [String: (embeddings: [Float16], rows: Int, cols: Int)] = [:]

    private static func sha256Hex(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    public var cachedAPCTokenCount: Int {
        if isPagedV5 {
            return pagedAPCs.map(\.tokens.count).max() ?? 0
        }
        return inMemoryAPCs.map(\.tokens.count).max() ?? 0
    }
    public var activePhysicalKVPages: Int {
        guard isPagedV5 else { return 0 }
        let llmPages = allPagedBanks.reduce(0) { $0 + $1.globPool.activePhysicalPageCount }
        return llmPages + (pagedDSpark?.globPool.activePhysicalPageCount ?? 0)
    }

    private struct PagedAPCSnapshot {
        let imageHash: String?
        let tokens: [Int]
        let position: Int
        let dsparkPosition: Int
        let swaRows: Int
        let banks: [(swa: Data, convKv: Data, convHm: Data, pageIds: [Int32])]
        let dsSwaRows: Int
        let dsSwa: Data?
        let dsPageIds: [Int32]
        let lastLogits: [Float]
        let last4Taps: [Float16]
    }
    private var pagedAPCs: [PagedAPCSnapshot] = []

    private func releasePagedAPC(_ snap: PagedAPCSnapshot) {
        for (b, blob) in zip(allPagedBanks, snap.banks) {
            b.globPool.releasePagedSnapshot(blob.pageIds)
        }
        if let pDS = pagedDSpark, !snap.dsPageIds.isEmpty {
            pDS.globPool.releasePagedSnapshot(snap.dsPageIds)
        }
    }

    private func ensurePagedPoolHeadroom(forEndPos endPos: Int) {
        guard isPagedV5 else { return }
        let neededPages = (endPos + PagedGlobalKVPool.pageSize - 1) / PagedGlobalKVPool.pageSize
        while !pagedAPCs.isEmpty {
            let needsEvict = allPagedBanks.contains { b in
                let curLogical = (position + PagedGlobalKVPool.pageSize - 1) / PagedGlobalKVPool.pageSize
                let extra = max(0, neededPages - curLogical) + 2
                return (b.globPool.allocatedPageCount - b.globPool.activePhysicalPageCount) < extra
            }
            if !needsEvict { break }
            releasePagedAPC(pagedAPCs.removeFirst())
        }
    }

    private func bestMatchingPagedAPC(for tokenIds: [Int], imageHash: String?, activeDSpark: Bool) -> PagedAPCSnapshot? {
        var bestIdx: Int? = nil
        var bestLen = -1
        for (idx, snap) in pagedAPCs.enumerated() {
            guard snap.imageHash == imageHash,
                tokenIds.count >= snap.tokens.count,
                !activeDSpark || snap.dsparkPosition == snap.position - 1 || snap.dsparkPosition == snap.position,
                snap.tokens.count > bestLen,
                tokenIds.starts(with: snap.tokens)
            else { continue }
            bestIdx = idx
            bestLen = snap.tokens.count
        }
        guard let idx = bestIdx else { return nil }
        let hit = pagedAPCs.remove(at: idx)
        pagedAPCs.append(hit)
        return hit
    }

    private func capturePagedAPC(imageHash: String?) {
        guard isPagedV5, position > 0, position <= globalKVCap else { return }
        if pagedAPCs.contains(where: { $0.imageHash == imageHash && $0.tokens == historyTokens }) { return }
        let swaRows = min(position, PagedExternalKVStageBank.swaCap)
        var bankBlobs: [(Data, Data, Data, [Int32])] = []
        bankBlobs.reserveCapacity(allPagedBanks.count)
        for b in allPagedBanks {
            bankBlobs.append((
                Self.pack5DKV(b.kvSwa, activeRows: swaRows),
                Data(bytes: b.convKv.buffer.contents(), count: b.convKv.byteCount),
                Data(bytes: b.convHm.buffer.contents(), count: b.convHm.byteCount),
                b.globPool.capturePagedSnapshot(tokenCount: position)
            ))
        }
        var dsSwaR = 0
        var dsSwaD: Data? = nil
        var dsPageIds: [Int32] = []
        if let dfB = dflash2Bank {
            dsSwaR = min(dsparkPosition, DFlash2SwaBank.swaCap)
            dsSwaD = Self.pack5DKV(dfB.dfKvSwa, activeRows: dsSwaR)
        } else if let pDS = pagedDSpark {
            dsSwaR = min(dsparkPosition, PagedExternalKVDSparkBank.swaCap)
            dsSwaD = Self.pack5DKV(pDS.dsKvSwa, activeRows: dsSwaR)
            dsPageIds = pDS.globPool.capturePagedSnapshot(tokenCount: dsparkPosition)
        }
        let snap = PagedAPCSnapshot(
            imageHash: imageHash,
            tokens: historyTokens, position: position, dsparkPosition: dsparkPosition,
            swaRows: swaRows, banks: bankBlobs, dsSwaRows: dsSwaR, dsSwa: dsSwaD, dsPageIds: dsPageIds,
            lastLogits: lastLogits, last4Taps: last4Taps
        )
        // Keep up to 4 zero-copy checkpoints (preserves Turn-1 boundary even if Turn-2 strips <think> or retries!),
        // while bounding older checkpoints' total pinned KV pages <= 3,072 (~192K tokens) so unrelated long tiers
        // don't hoard 10+ GB of dead physical pages!
        pagedAPCs.append(snap)
        while pagedAPCs.count > Self.pagedAPCMaxSlots {
            releasePagedAPC(pagedAPCs.removeFirst())
        }
        while pagedAPCs.count > 1 && activePhysicalKVPages > 3_072 {
            releasePagedAPC(pagedAPCs.removeFirst())
        }
    }

    private func restorePagedAPC(_ snap: PagedAPCSnapshot) throws {
        reset()
        for (b, blob) in zip(allPagedBanks, snap.banks) {
            Self.unpack5DKV(blob.swa, into: b.kvSwa, activeRows: snap.swaRows)
            _ = blob.convKv.withUnsafeBytes { memcpy(b.convKv.buffer.contents(), $0.baseAddress!, min($0.count, b.convKv.byteCount)) }
            _ = blob.convHm.withUnsafeBytes { memcpy(b.convHm.buffer.contents(), $0.baseAddress!, min($0.count, b.convHm.byteCount)) }
            try b.globPool.restorePagedSnapshot(blob.pageIds, tokenCount: snap.position)
        }
        if let dfB = dflash2Bank, let dsS = snap.dsSwa {
            Self.unpack5DKV(dsS, into: dfB.dfKvSwa, activeRows: snap.dsSwaRows)
        } else if let pDS = pagedDSpark, let dsS = snap.dsSwa {
            Self.unpack5DKV(dsS, into: pDS.dsKvSwa, activeRows: snap.dsSwaRows)
            try pDS.globPool.restorePagedSnapshot(snap.dsPageIds, tokenCount: snap.dsparkPosition)
        }
        self.historyTokens = snap.tokens
        self.position = snap.position
        self.dsparkPosition = snap.dsparkPosition
        self.lastLogits = snap.lastLogits
        self.last4Taps = snap.last4Taps
    }

    private struct InMemoryAPCSnapshot {
        let imageHashes: [String]
        let hasImages: Bool
        let tokens: [Int]
        let position: Int
        let dsparkPosition: Int
        let swaRows: Int
        let globRows: Int
        let banks: [(swa: Data, glob: Data, convKv: Data, convHm: Data)]
        let dsSwaRows: Int
        let dsGlobRows: Int
        let dsSwa: Data?
        let dsGlob: Data?
        let lastLogits: [Float]
        let last4Taps: [Float16]
    }
    private var inMemoryAPCs: [InMemoryAPCSnapshot] = []

    private func bestMatchingAPC(for tokenIds: [Int], imageHashes: [String], activeDSpark: Bool) -> InMemoryAPCSnapshot? {
        var bestIdx: Int? = nil
        var bestLen = -1
        for (idx, snap) in inMemoryAPCs.enumerated() {
            // Text-only snapshots safely serve as prefixes for a later multimodal turn;
            // multimodal snapshots safely serve as prefixes for follow-ups OR additional new images
            // as long as all earlier images match in exact order (`imageHashes.starts(with: snap.imageHashes)`).
            let imageCompatible = snap.hasImages ? imageHashes.starts(with: snap.imageHashes) : true
            guard imageCompatible,
                tokenIds.count >= snap.tokens.count,
                !activeDSpark || snap.dsparkPosition == snap.position - 1 || snap.dsparkPosition == snap.position,
                snap.tokens.count > bestLen,
                tokenIds.starts(with: snap.tokens)
            else { continue }
            bestIdx = idx
            bestLen = snap.tokens.count
        }
        guard let idx = bestIdx else { return nil }
        let hit = inMemoryAPCs.remove(at: idx)
        inMemoryAPCs.append(hit) // promote to MRU
        return hit
    }

    internal static func commonPrefixLength(_ a: [Int], _ b: [Int]) -> Int {
        let n = min(a.count, b.count)
        var i = 0
        while i < n && a[i] == b[i] { i += 1 }
        return i
    }

    private func captureInMemoryAPC(imageHashes: [String] = []) {
        guard isStatelessV4, position > 0, position <= Self.apcMaxCaptureTokens, position <= v4GlobalKVCap else { return }
        let hasImgs = historyTokens.contains(CoreAIPromptBuilder.imageTokenId)
        let storedHashes = hasImgs ? imageHashes : []
        if inMemoryAPCs.contains(where: { $0.imageHashes == storedHashes && $0.tokens == historyTokens }) { return }
        let swaRows = min(position, ExternalKVStageBank.swaCap)
        let globRows = min(position, v4GlobalKVCap)
        var bankBlobs: [(Data, Data, Data, Data)] = []
        bankBlobs.reserveCapacity(allExtBanks.count)
        for b in allExtBanks {
            bankBlobs.append((
                Self.pack5DKV(b.kvSwa, activeRows: swaRows),
                Self.pack5DKV(b.kvGlob, activeRows: globRows),
                Data(bytes: b.convKv.buffer.contents(), count: b.convKv.byteCount),
                Data(bytes: b.convHm.buffer.contents(), count: b.convHm.byteCount)
            ))
        }
        var dsSwaR = 0, dsGlobR = 0
        var dsSwaD: Data? = nil, dsGlobD: Data? = nil
        if let dfB = dflash2Bank {
            // Preserve DFlash 2's 5-layer SWA-2048 ring buffer across APC turns (fixes Turn 2+ acceptance drop!)
            dsSwaR = min(dsparkPosition, DFlash2SwaBank.swaCap)
            dsSwaD = Self.pack5DKV(dfB.dfKvSwa, activeRows: dsSwaR)
        } else if let extDS = extDSpark {
            dsSwaR = min(dsparkPosition, ExternalKVDSparkBank.swaCap)
            dsGlobR = min(dsparkPosition, ExternalKVDSparkBank.globCap)
            dsSwaD = Self.pack5DKV(extDS.dsKvSwa, activeRows: dsSwaR)
            dsGlobD = Self.pack5DKV(extDS.dsKvGlob, activeRows: dsGlobR)
        }
        let snap = InMemoryAPCSnapshot(
            imageHashes: storedHashes,
            hasImages: hasImgs,
            tokens: historyTokens, position: position, dsparkPosition: dsparkPosition,
            swaRows: swaRows, globRows: globRows, banks: bankBlobs,
            dsSwaRows: dsSwaR, dsGlobRows: dsGlobR, dsSwa: dsSwaD, dsGlob: dsGlobD,
            lastLogits: lastLogits, last4Taps: last4Taps
        )
        // Growing multi-turn sessions (including after <think> stripping in Pi) replace their own session
        // slot in place so APC never hoards multiple 400 MB snapshots of the same conversation.
        inMemoryAPCs.removeAll(where: {
            (storedHashes.starts(with: $0.imageHashes) || !$0.hasImages)
                && (historyTokens.starts(with: $0.tokens) || Self.commonPrefixLength(historyTokens, $0.tokens) >= 256)
        })
        inMemoryAPCs.append(snap)
        while inMemoryAPCs.count > Self.apcMaxSlots {
            inMemoryAPCs.removeFirst()
        }
    }

    private func restoreInMemoryAPC(_ snap: InMemoryAPCSnapshot) {
        reset()
        for (b, blob) in zip(allExtBanks, snap.banks) {
            Self.unpack5DKV(blob.swa, into: b.kvSwa, activeRows: snap.swaRows)
            Self.unpack5DKV(blob.glob, into: b.kvGlob, activeRows: snap.globRows)
            _ = blob.convKv.withUnsafeBytes { memcpy(b.convKv.buffer.contents(), $0.baseAddress!, min($0.count, b.convKv.byteCount)) }
            _ = blob.convHm.withUnsafeBytes { memcpy(b.convHm.buffer.contents(), $0.baseAddress!, min($0.count, b.convHm.byteCount)) }
        }
        if let dfB = dflash2Bank, let dsS = snap.dsSwa {
            Self.unpack5DKV(dsS, into: dfB.dfKvSwa, activeRows: snap.dsSwaRows)
        } else if let extDS = extDSpark, let dsS = snap.dsSwa, let dsG = snap.dsGlob {
            Self.unpack5DKV(dsS, into: extDS.dsKvSwa, activeRows: snap.dsSwaRows)
            Self.unpack5DKV(dsG, into: extDS.dsKvGlob, activeRows: snap.dsGlobRows)
        }
        self.historyTokens = snap.tokens
        self.position = snap.position
        self.dsparkPosition = snap.dsparkPosition
        self.lastLogits = snap.lastLogits
        self.last4Taps = snap.last4Taps
    }

    private static func loadBundle(
        stem: String,
        dir: URL,
        bookmarkDir: URL?
    ) async throws -> (model: AIModel, ms: Double, fromBookmark: Bool) {
        let t0 = ContinuousClock.now
        let arch = AIModel.deviceArchitectureName
        let aotURL = dir.appendingPathComponent("\(stem).\(arch).aimodelc")
        let fallbackURL = dir.appendingPathComponent("\(stem).h15c.aimodelc")
        let url = FileManager.default.fileExists(atPath: aotURL.path) ? aotURL : fallbackURL
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw CoreAIInkling2Error.missingArtifact(url.path)
        }
        // NOTE: Pre-compiled static-shape AOT `.h15c.aimodelc` bundles MUST match `coreai-build` options
        // (`preferredComputeUnitKind: .gpu`, `expectFrequentReshapes = false`); setting `expectFrequentReshapes = true`
        // on `.aimodelc` triggers `failedToSpecialize` because `.aimodelc` is already specialized ahead of time!
        var options = SpecializationOptions(preferredComputeUnitKind: .gpu)
        if url.pathExtension == "aimodel" {
            options.expectFrequentReshapes = true
        }
        if let bmDir = bookmarkDir {
            let bmFile = bmDir.appendingPathComponent("\(stem).bookmark")
            if let bmData = try? Data(contentsOf: bmFile),
                let resolved = try? AIModel(resolvingBookmark: bmData)
            {
                return (resolved, (ContinuousClock.now - t0).milliseconds, true)
            }
            let spec = try await AIModel.specialize(contentsOf: url, options: options, cachePolicy: .persistent)
            try? FileManager.default.createDirectory(at: bmDir, withIntermediateDirectories: true)
            try? spec.bookmarkData.write(to: bmFile, options: .atomic)
            return (spec, (ContinuousClock.now - t0).milliseconds, false)
        }
        let model = try await AIModel(contentsOf: url, options: options)
        return (model, (ContinuousClock.now - t0).milliseconds, false)
    }

    public static func load(
        paths: CoreAIModelPaths,
        enableDSpark: Bool = true,
        enableVision: Bool = true
    ) async throws -> Inkling2CoreAIEngine {
        let tAll0 = ContinuousClock.now
        guard let device = MTLCreateSystemDefaultDevice(),
            let rawQueue = device.makeCommandQueue()
        else {
            throw CoreAIInkling2Error.metalUnavailable("Failed to create default Metal device/queue")
        }
        let gpuErrors = GPUErrorHolder()
        let queue = ErrorRecordingCommandQueue(rawQueue, errors: gpuErrors)
        queue.label = "Inkling2CoreAI.ComputeStream"
        let stream = ComputeStream(commandQueue: queue)

        // Turbo V5.3 Max-Startup Parallel Bundle Loading:
        // Load ALL 7 independent AOT `.h15c.aimodelc` bundles + Vision ANE + Tokenizer concurrently!
        let coreDir = paths.coreAIDir
        let bmDir = paths.bookmarkCacheDir
        let tokTask = Task { @concurrent in try await CoreAIInkling2Tokenizer.load(from: paths.tokenizerDir) }
        let tEmbM = Task { @concurrent in try await loadBundle(stem: "Inkling2_Embed", dir: coreDir, bookmarkDir: bmDir) }
        let tS0M  = Task { @concurrent in try await loadBundle(stem: "Inkling2_Stage0_PreLoop", dir: coreDir, bookmarkDir: bmDir) }
        let tS1M  = Task { @concurrent in try await loadBundle(stem: "Inkling2_Stage1_LoopA", dir: coreDir, bookmarkDir: bmDir) }
        let tS2M  = Task { @concurrent in try await loadBundle(stem: "Inkling2_Stage2_LoopB", dir: coreDir, bookmarkDir: bmDir) }
        let tS3M  = Task { @concurrent in try await loadBundle(stem: "Inkling2_Stage3_PostHead", dir: coreDir, bookmarkDir: bmDir) }
        let drafterEnv = ProcessInfo.processInfo.environment["INKLING2_DRAFTER"]?.lowercased()
        let df2OverrideDir = ProcessInfo.processInfo.environment["INKLING2_DFLASH2_DIR"].map(URL.init(fileURLWithPath:))
        let df2SearchDir = df2OverrideDir ?? coreDir
        let archName = AIModel.deviceArchitectureName
        let df2Present = FileManager.default.fileExists(atPath: df2SearchDir.appendingPathComponent("Inkling2DFlash2.\(archName).aimodelc").path)
            || FileManager.default.fileExists(atPath: df2SearchDir.appendingPathComponent("Inkling2DFlash2.h15c.aimodelc").path)
        let useDFlash2 = enableDSpark && (drafterEnv == "dflash2" || df2OverrideDir != nil || (drafterEnv != "dspark" && df2Present))
        let drafterStem = useDFlash2 ? "Inkling2DFlash2" : "Inkling2DSpark"
        let drafterLoadDir = useDFlash2 ? df2SearchDir : coreDir
        let tDSM: Task<(model: AIModel, ms: Double, fromBookmark: Bool), any Error>? = enableDSpark
            ? Task { @concurrent in try await loadBundle(stem: drafterStem, dir: drafterLoadDir, bookmarkDir: bmDir) }
            : nil
        let prebuiltVis: (Inkling2CoreAIVision, URL)? = try {
            guard enableVision, let stemURL = paths.visionStemURL, let aotURL = paths.visionAOTURL,
                FileManager.default.fileExists(atPath: stemURL.path),
                FileManager.default.fileExists(atPath: aotURL.path)
            else { return nil }
            return (try Inkling2CoreAIVision(stemURL: stemURL, device: device, stream: stream), aotURL)
        }()
        let tVis: Task<(Inkling2CoreAIVision, Double)?, any Error>? = prebuiltVis.map { pair in
            let v = pair.0, aotURL = pair.1
            return Task { @concurrent in
                let tv0 = ContinuousClock.now
                try await v.load(aotURL: aotURL)
                return (v, (ContinuousClock.now - tv0).milliseconds)
            }
        }

        let (mEmb, msEmb, bEmb) = try await tEmbM.value
        let (mS0, msS0, bS0) = try await tS0M.value
        let (mS1, msS1, bS1) = try await tS1M.value
        let (mS2, msS2, bS2) = try await tS2M.value
        let (mS3, msS3, bS3) = try await tS3M.value

        var perBundle: [String: Double] = [
            "embed": msEmb, "stage0": msS0, "stage1": msS1, "stage2": msS2, "stage3": msS3,
        ]
        var anyBookmark = bEmb || bS0 || bS1 || bS2 || bS3

        var mDS: AIModel? = nil
        if let dsTask = tDSM {
            let (m, ms, bm) = try await dsTask.value
            mDS = m; perBundle["dspark"] = ms; anyBookmark = anyBookmark || bm
        }

        var vis: Inkling2CoreAIVision? = nil
        if let visTask = tVis, let (v, msV) = try await visTask.value {
            perBundle["vision_ane"] = msV
            vis = v
        }

        let tokenizer = try await tokTask.value

        @Sendable func loadStageFns(_ tag: String, _ model: AIModel, _ pairs: [(Int, String)]) throws -> [Int: InferenceFunction] {
            var out: [Int: InferenceFunction] = [:]
            for (k, n) in pairs {
                do {
                    guard let fn = try model.loadFunction(named: n) else {
                        throw CoreAIInkling2Error.missingFunction("\(tag).\(n)")
                    }
                    out[k] = fn
                } catch {
                    throw CoreAIInkling2Error.gpuFailure("loadFunction(\(tag).\(n)) failed: \(error)")
                }
            }
            return out
        }

        // Detect Turbo V5.2 (512K Static-8192 + prefill256) vs V5.0 (256K Static-4096 + prefill128) vs V4 vs V3!
        guard let probeS0Decode = try mS0.loadFunction(named: "decode") else {
            throw CoreAIInkling2Error.missingFunction("stage0.decode")
        }
        let isV4 = probeS0Decode.descriptor.stateNames.isEmpty
        let isV5 = isV4 && (probeS0Decode.descriptor.inputDescriptor(of: "kv_glob_q8") != nil)
        let detectedMaxPages: Int = {
            guard isV5 else { return PagedGlobalKVPool.maxLogicalPages }
            if let ptDesc = probeS0Decode.descriptor.inputDescriptor(of: "page_table"),
                case .ndArray(let nd) = ptDesc,
                let dim0 = nd.shape.first, dim0 >= PagedGlobalKVPool.maxLogicalPages
            {
                return dim0
            }
            return PagedGlobalKVPool.maxLogicalPages
        }()
        let detectedV4GlobCap: Int = {
            guard isV4 && !isV5 else { return ExternalKVStageBank.globCap }
            if let gDesc = probeS0Decode.descriptor.inputDescriptor(of: "kv_glob"),
                case .ndArray(let nd) = gDesc,
                nd.shape.count >= 4, nd.shape[3] >= ExternalKVStageBank.globCap
            {
                return nd.shape[3]
            }
            return ExternalKVStageBank.globCap
        }()
        let detectedPrefillLen: Int = {
            if (isV5 || isV4) && mS0.functionNames.contains("prefill1024") { return 1024 }
            if (isV5 || isV4) && mS0.functionNames.contains("prefill512") { return 512 }
            if (isV5 || isV4) && mS0.functionNames.contains("prefill256") { return 256 }
            if (isV5 || isV4) && mS0.functionNames.contains("prefill128") { return 128 }
            return 32
        }()
        // V5.3 (L=1024): by default skip loading mid-tier prefill256 so the 3-slot Zero-Eviction set {4, 16, 1024}
        // stays permanently resident without ever evicting/reloading prefill1024 (which leaks +4.94 GB IOAccelerator
        // per reload in CoreAI.framework 3610.5.3!). Set INKLING2_ALLOW_MID_256=1 to re-enable mid-tier 256.
        let allowMid256 = (ProcessInfo.processInfo.environment["INKLING2_ALLOW_MID_256"] == "1")
        let hasMid256 = allowMid256 && isV5 && detectedPrefillLen > 256 && mS0.functionNames.contains("prefill256")
            && mEmb.functionNames.contains("embed_256")
        let hasV5Verify8 = isV5 && mS0.functionNames.contains("verify8") && mEmb.functionNames.contains("embed_8")
        let hasV44L16 = isV4 && mS0.functionNames.contains("verify16")

        // Load InferenceFunctions concurrently across distinct AIModel instances (one task per AIModel!).
        // In V4/V5/V5.2/V5.3/V5.5, heavy 17.1-18.2 GB Stage0..3 functions are loaded via LRU (2-slot <=192K; auto-1-slot >192K!).
        let tFn0 = ContinuousClock.now
        let chunkNames: [(Int, String)] = [(1, "decode"), (3, "verify3"), (32, "prefill32")]
        let v5EmbPairs: [(Int, String)] = {
            var arr: [(Int, String)] = [(1, "embed_1"), (4, "embed_4")]
            if hasV5Verify8 { arr.append((8, "embed_8")) }
            arr.append((16, "embed_16"))
            if hasMid256 { arr.append((256, "embed_256")) }
            arr.append((detectedPrefillLen, "embed_\(detectedPrefillLen)"))
            return arr
        }()
        let embNames: [(Int, String)] = isV5
            ? v5EmbPairs
            : (isV4
                ? [1, 3, 4, 5, 6, 7, 8, 16, 32, 128, 256, 512]
                    .map { ($0, "embed_\($0)") }
                    .filter { mEmb.functionNames.contains($0.1) }
                : [(1, "embed_1"), (3, "embed_3"), (32, "embed_32")])

        let tEmb = Task { @concurrent in try loadStageFns("embed", mEmb, embNames) }
        let tS0: Task<[Int: InferenceFunction], any Error>? = isV4 ? nil : Task { @concurrent in try loadStageFns("stage0", mS0, chunkNames) }
        let tS1: Task<[Int: InferenceFunction], any Error>? = isV4 ? nil : Task { @concurrent in try loadStageFns("stage1", mS1, chunkNames) }
        let tS2: Task<[Int: InferenceFunction], any Error>? = isV4 ? nil : Task { @concurrent in try loadStageFns("stage2", mS2, chunkNames) }
        let tS3: Task<[Int: InferenceFunction], any Error>? = isV4 ? nil : Task { @concurrent in try loadStageFns("stage3", mS3, chunkNames) }
        let tDS: Task<([Int: InferenceFunction], [Int: InferenceFunction], [Int: InferenceFunction]), any Error>? = mDS.map { m in
            Task { @concurrent in
                if useDFlash2 {
                    let ingPairs: [(Int, String)] = [(1, "ingest_1"), (4, "ingest_4"), (16, "ingest_16"), (64, "ingest_64"), (256, "ingest_256")]
                        .filter { m.functionNames.contains($0.1) }
                    let ing = try loadStageFns("dflash2", m, ingPairs)
                    let propPairs: [(Int, String)] = (1 ... 8).map { ($0, "propose_c\($0)") }.filter { m.functionNames.contains($0.1) }
                    let prop = propPairs.isEmpty ? [:] : try loadStageFns("dflash2", m, propPairs)
                    // V4.6 (H2a): fast 3-row head `propose3_c{1..4}` keyed at `30 + C`;
                    // V4.9 (E-061): Tree-W6 Markov `propose_tree_c{1..6}` keyed at `50 + C`!
                    var propExtraPairs: [(Int, String)] = (1 ... 4).map { (30 + $0, "propose3_c\($0)") }.filter { m.functionNames.contains($0.1) }
                    propExtraPairs += (1 ... 6).map { (50 + $0, "propose_tree_c\($0)") }.filter { m.functionNames.contains($0.1) }
                    let propExtra = propExtraPairs.isEmpty ? [:] : try loadStageFns("dflash2", m, propExtraPairs)
                    return (ing, prop, propExtra)
                } else if isV5 {
                    let ingPairs: [(Int, String)] = hasMid256
                        ? [(1, "ingest_1"), (4, "ingest_4"), (16, "ingest_16"), (256, "ingest_256"), (detectedPrefillLen, "ingest_\(detectedPrefillLen)")]
                        : [(1, "ingest_1"), (4, "ingest_4"), (16, "ingest_16"), (detectedPrefillLen, "ingest_\(detectedPrefillLen)")]
                    let ing = try loadStageFns("dspark", m, ingPairs)
                    var propSpec: [(Int, String)] = []
                    for (B, maxC) in [(2, 3), (3, 4)] {
                        for C in 1 ... maxC { propSpec.append((B * 10 + C, "propose_b\(B)_c\(C)")) }
                    }
                    let propV5 = try loadStageFns("dspark", m, propSpec)
                    return (ing, [:], propV5)
                } else if isV4 {
                    let ingPairs: [(Int, String)] = hasV44L16
                        ? [(1, "ingest_1"), (3, "ingest_3"), (4, "ingest_4"), (5, "ingest_5"), (7, "ingest_7"), (8, "ingest_8"), (16, "ingest_16"), (32, "ingest_32")]
                        : [(1, "ingest_1"), (3, "ingest_3"), (4, "ingest_4"), (5, "ingest_5"), (7, "ingest_7"), (8, "ingest_8"), (32, "ingest_32")]
                    let ing = try loadStageFns("dspark", m, ingPairs)
                    var propSpec: [(Int, String)] = []
                    for (B, maxC) in [(2, 3), (3, 4), (4, 5), (6, 7), (7, 8)] {
                        for C in 1 ... maxC { propSpec.append((B * 10 + C, "propose_b\(B)_c\(C)")) }
                    }
                    let propV4 = try loadStageFns("dspark", m, propSpec)
                    return (ing, [:], propV4)
                } else {
                    let ing = try loadStageFns("dspark", m, [(1, "ingest_1"), (3, "ingest_3"), (32, "ingest_32")])
                    let prop = try loadStageFns("dspark", m, [(1, "propose_c1"), (2, "propose_c2"), (3, "propose_c3")])
                    return (ing, prop, [:])
                }
            }
        }
        let fEmb = try await tEmb.value
        let fS0 = try await tS0?.value ?? [:]
        let fS1 = try await tS1?.value ?? [:]
        let fS2 = try await tS2?.value ?? [:]
        let fS3 = try await tS3?.value ?? [:]
        let (fDSIng, fDSProp, fDSPropV4) = try await tDS?.value ?? ([:], [:], [:])
        perBundle["functions_load_parallel"] = (ContinuousClock.now - tFn0).milliseconds

        let totalMs = (ContinuousClock.now - tAll0).milliseconds
        let loadInfo = CoreAILoadMetrics(
            deviceArchitecture: AIModel.deviceArchitectureName,
            totalLoadMs: totalMs,
            perBundleLoadMs: perBundle,
            usedBookmarks: anyBookmark,
            globalKVCap: isV5 ? (detectedMaxPages * PagedGlobalKVPool.pageSize) : detectedV4GlobCap
        )
        return try Inkling2CoreAIEngine(
            paths: paths, tokenizer: tokenizer, device: device, gpuErrors: gpuErrors,
            commandQueue: queue, stream: stream, loadMetrics: loadInfo, vision: vis,
            isStatelessV4: isV4, isPagedV5: isV5, isDFlash2: useDFlash2,
            v4GlobalKVCap: detectedV4GlobCap,
            pagedMaxLogicalPages: detectedMaxPages, prefillChunkLen: detectedPrefillLen,
            hasMidPrefill256: hasMid256, hasV5Verify8: hasV5Verify8,
            mEmbed: mEmb, mStage0: mS0, mStage1: mS1, mStage2: mS2, mStage3: mS3, mDSpark: mDS,
            fEmbed: fEmb, fStage0: fS0, fStage1: fS1, fStage2: fS2, fStage3: fS3,
            fDSparkIngest: fDSIng, fDSparkPropose: fDSProp, fDSparkProposeV4: fDSPropV4
        )
    }

    private init(
        paths: CoreAIModelPaths,
        tokenizer: CoreAIInkling2Tokenizer,
        device: any MTLDevice,
        gpuErrors: GPUErrorHolder,
        commandQueue: ErrorRecordingCommandQueue,
        stream: ComputeStream,
        loadMetrics: CoreAILoadMetrics,
        vision: Inkling2CoreAIVision?,
        isStatelessV4: Bool,
        isPagedV5: Bool,
        isDFlash2: Bool,
        v4GlobalKVCap: Int,
        pagedMaxLogicalPages: Int,
        prefillChunkLen: Int,
        hasMidPrefill256: Bool,
        hasV5Verify8: Bool,
        mEmbed: AIModel, mStage0: AIModel, mStage1: AIModel, mStage2: AIModel, mStage3: AIModel, mDSpark: AIModel?,
        fEmbed: [Int: InferenceFunction], fStage0: [Int: InferenceFunction], fStage1: [Int: InferenceFunction],
        fStage2: [Int: InferenceFunction], fStage3: [Int: InferenceFunction],
        fDSparkIngest: [Int: InferenceFunction], fDSparkPropose: [Int: InferenceFunction],
        fDSparkProposeV4: [Int: InferenceFunction]
    ) throws {
        self.paths = paths
        self.tokenizer = tokenizer
        self.device = device
        self.gpuErrors = gpuErrors
        self.commandQueue = commandQueue
        self.stream = stream
        if isStatelessV4 && !isPagedV5, let rawAux = device.makeCommandQueue() {
            let aq = ErrorRecordingCommandQueue(rawAux, errors: gpuErrors)
            aq.label = "Inkling2CoreAI.AuxStream"
            self.auxCommandQueue = aq
            self.auxStream = ComputeStream(commandQueue: aq)
        } else {
            self.auxCommandQueue = commandQueue
            self.auxStream = stream
        }
        self.loadMetrics = loadMetrics
        self.vision = vision
        self.isStatelessV4 = isStatelessV4
        self.isPagedV5 = isPagedV5
        self.isDFlash2 = isDFlash2
        self.v4GlobalKVCap = v4GlobalKVCap
        self.pagedMaxLogicalPages = pagedMaxLogicalPages
        self.prefillChunkLen = prefillChunkLen
        self.hasMidPrefill256 = hasMidPrefill256
        let env = ProcessInfo.processInfo.environment
        if isStatelessV4 && !isPagedV5 {
            if let vStr = env["INKLING2_V4_VIRTUAL_MAX_CTX"], let vVal = Int(vStr) {
                self.v4VirtualMaxContext = vVal
            } else {
                self.v4VirtualMaxContext = 524_288
            }
            let qpURL = paths.coreAIDir.appendingPathComponent("quest_qproj_q8.bin")
            self.questProjector = CoreAIQuestQueryProjector(url: qpURL)
            if self.questProjector != nil {
                fputs("[coreai-v4] E-059 Virtual-Quest active (maxCtx=\(self.v4VirtualMaxContext), physKV=\(v4GlobalKVCap), exact q_proj loaded)\n", stderr)
            }
        } else {
            self.v4VirtualMaxContext = 0
            self.questProjector = nil
        }
        if let zd = env["INKLING2_ZERO_DRAIN_PREFILL"] {
            self.zeroDrainPrefill = (zd != "0")
        } else {
            // E-044d A/B silicon proof: zero-drain ComputeStream chaining on V5.3 prefill1024 has 0 OOM & +13.5% speedup!
            self.zeroDrainPrefill = (prefillChunkLen >= 512)
        }
        if let capStr = env["INKLING2_XATTN_CAP_MID"], let capVal = Int(capStr) {
            self.xattnCapMid = max(128, min(2020, capVal))
        } else {
            // V5.3 (prefill1024/512): FP64 numerical oracle E-044c proved cap_mid=256 retains 100% of 2-tok & 12-tok needles
            // at 256K & 512K while lifting Stage 1 to ~700 tok/s; V5.2 keeps 512 default for exact parity.
            self.xattnCapMid = (prefillChunkLen >= 512) ? 256 : 512
        }
        // E-045b Law #15: on Static-8192 (1.00 GiB/bank) sparse-paged MTLBuffers, 8-core ARM64 P-CPU demand-paging
        // commits 1,024 tokens in 12.25 ms vs 722.45 ms on Metal GPU (59x faster, 0 IOGPU whole-buffer wiring!).
        // Keep Metal GPU KV-commit opt-in ONLY (`INKLING2_GPU_KV_COMMIT=1`) for diagnostic ablation.
        self.useGPUKVCommit = isPagedV5 && (env["INKLING2_GPU_KV_COMMIT"] == "1")
        // E-045c Reserve #5 WINNER: MTLIOCommandQueue Hardware DMA streams 128K (2.49 GB) snapshots straight into
        // MTLBuffers (0.81 s USB4 / 0.47 s Internal NVMe = 5.96 GB/s, -2.56 GB lower peak RAM, 9x lower Malloc Large!).
        self.useMTLIOSnapshots = isPagedV5 && (env["INKLING2_SNAPSHOT_IO"] != "posix")
        // E-045b confirmed Law #13: CoreAI 3610.5.3 retains evicted L=4 IOAccelerator workspace inside ComputeStream,
        // so swapping L=4<->L=16 or disabling pass==1 mid-drain triggers Code=8 OOM. Keep locked {4, 1024} + mid-drain!
        self.useFastTail16 = isPagedV5 && (prefillChunkLen >= 512) && (env["INKLING2_FAST_TAIL_16"] == "1")
        self.useMidChunkDrain = (env["INKLING2_MID_DRAIN"] != "0")
        self.metalKVCommit = self.useGPUKVCommit ? (try? MetalPagedKVCommitPipeline(device: device)) : nil
        let has16 = isStatelessV4 && fEmbed[16] != nil
        let lens: [Int] = {
            if isPagedV5 {
                var arr = [1, 4]
                if hasV5Verify8 { arr.append(8) }
                arr.append(16)
                if hasMidPrefill256 { arr.append(256) }
                arr.append(prefillChunkLen)
                return arr
            }
            if isStatelessV4 {
                let allV4 = [1, 3, 4, 5, 6, 7, 8, 16, 32, 128, 256, 512]
                return allV4.filter { fEmbed[$0] != nil && mStage0.functionNames.contains(Self.v4EntrypointName(for: $0)) }
            }
            return [1, 3, 32]
        }()
        self.supportedLens = lens
        self.hasDf2Conf = isDFlash2 && (fDSparkPropose[1]?.descriptor.outputDescriptor(of: "conf") != nil)
        self.df2AdaptiveB7 = self.hasDf2Conf && !isPagedV5 && lens.contains(8) && (env["INKLING2_ADAPTIVE_B7"] == "1")
        self.df2AdaptiveTau = Float(env["INKLING2_DF2_CONF_TAU"] ?? "") ?? 0.825
        self.hasVerify6Tree = isStatelessV4 && !isPagedV5 && lens.contains(6) && mStage0.functionNames.contains("verify6_tree")
        self.hasDFlash2Tree = isDFlash2 && self.hasVerify6Tree && (1 ... 6).allSatisfy { fDSparkProposeV4[50 + $0] != nil }
        self.mEmbed = mEmbed; self.mStage0 = mStage0; self.mStage1 = mStage1
        self.mStage2 = mStage2; self.mStage3 = mStage3; self.mDSpark = mDSpark
        self.fEmbed = fEmbed; self.fStage0 = fStage0; self.fStage1 = fStage1
        self.fStage2 = fStage2; self.fStage3 = fStage3
        self.fDSparkIngest = fDSparkIngest; self.fDSparkPropose = fDSparkPropose
        self.fDSparkProposeV4 = fDSparkProposeV4

        if isPagedV5 {
            self.st0 = nil; self.st1 = []; self.st2 = []; self.st3 = nil; self.stDSpark = nil; self.allLLMBanks = []
            self.ext0 = nil; self.ext1 = []; self.ext2 = []; self.ext3 = nil; self.extDSpark = nil; self.allExtBanks = []
            let p0 = try PagedExternalKVStageBank(bankId: "stage0", device: device, supportedLens: lens, defaultQuestBudget: 96, maxLogicalPages: pagedMaxLogicalPages)
            let p1 = try (0 ..< 3).map { try PagedExternalKVStageBank(bankId: "stage1_p\($0)", device: device, supportedLens: lens, defaultQuestBudget: 108, maxLogicalPages: pagedMaxLogicalPages) }
            let p2 = try (0 ..< 3).map {
                try PagedExternalKVStageBank(bankId: "stage2_p\($0)", device: device, supportedLens: lens, defaultQuestBudget: $0 < 2 ? 108 : 96, maxLogicalPages: pagedMaxLogicalPages)
            }
            let p3 = try PagedExternalKVStageBank(bankId: "stage3", device: device, supportedLens: lens, defaultQuestBudget: 96, maxLogicalPages: pagedMaxLogicalPages)
            self.paged0 = p0; self.paged1 = p1; self.paged2 = p2; self.paged3 = p3
            self.allPagedBanks = [p0] + p1 + p2 + [p3]
            if mDSpark != nil && isDFlash2 {
                self.pagedDSpark = nil
                self.dflash2Bank = try DFlash2SwaBank(device: device, supportedCounts: [1, 2, 3, 4, 5, 6, 7, 8, 16, 64, 256])
            } else {
                let dsSupportedV5 = hasMidPrefill256 ? [1, 2, 3, 4, 16, 256, prefillChunkLen] : [1, 2, 3, 4, 16, prefillChunkLen]
                self.pagedDSpark = (mDSpark != nil) ? try PagedExternalKVDSparkBank(device: device, supportedCounts: dsSupportedV5, maxLogicalPages: pagedMaxLogicalPages) : nil
                self.dflash2Bank = nil
            }
        } else if isStatelessV4 {
            self.st0 = nil; self.st1 = []; self.st2 = []; self.st3 = nil; self.stDSpark = nil; self.allLLMBanks = []
            self.paged0 = nil; self.paged1 = []; self.paged2 = []; self.paged3 = nil; self.pagedDSpark = nil; self.allPagedBanks = []
            let e0 = try ExternalKVStageBank(bankId: "stage0", device: device, supportedLens: lens, globCap: v4GlobalKVCap)
            let e1 = try (0 ..< 3).map { try ExternalKVStageBank(bankId: "stage1_p\($0)", device: device, supportedLens: lens, globCap: v4GlobalKVCap) }
            let e2 = try (0 ..< 3).map { try ExternalKVStageBank(bankId: "stage2_p\($0)", device: device, supportedLens: lens, globCap: v4GlobalKVCap) }
            let e3 = try ExternalKVStageBank(bankId: "stage3", device: device, supportedLens: lens, globCap: v4GlobalKVCap)
            self.ext0 = e0; self.ext1 = e1; self.ext2 = e2; self.ext3 = e3
            self.allExtBanks = [e0] + e1 + e2 + [e3]
            if mDSpark != nil && isDFlash2 {
                self.extDSpark = nil
                self.dflash2Bank = try DFlash2SwaBank(device: device, supportedCounts: [1, 2, 3, 4, 5, 6, 7, 8, 16, 64, 256])
            } else {
                let dsSupported = has16 ? [1, 2, 3, 4, 5, 6, 7, 8, 16, 32] : [1, 2, 3, 4, 5, 6, 7, 8, 32]
                self.extDSpark = (mDSpark != nil) ? try ExternalKVDSparkBank(device: device, supportedCounts: dsSupported) : nil
                self.dflash2Bank = nil
            }
        } else {
            self.ext0 = nil; self.ext1 = []; self.ext2 = []; self.ext3 = nil; self.extDSpark = nil; self.allExtBanks = []
            self.paged0 = nil; self.paged1 = []; self.paged2 = []; self.paged3 = nil; self.pagedDSpark = nil; self.dflash2Bank = nil; self.allPagedBanks = []
            if mDSpark != nil, let ing1 = fDSparkIngest[1] {
                self.stDSpark = try StageStateBank(bankId: "dspark", device: device, function: ing1)
            } else {
                self.stDSpark = nil
            }
            let b0 = try StageStateBank(bankId: "stage0", device: device, function: fStage0[1]!)
            let f1_1 = fStage1[1]!
            let f2_1 = fStage2[1]!
            let b1 = try (0 ..< 3).map { try StageStateBank(bankId: "stage1_p\($0)", device: device, function: f1_1) }
            let b2 = try (0 ..< 3).map { try StageStateBank(bankId: "stage2_p\($0)", device: device, function: f2_1) }
            let b3 = try StageStateBank(bankId: "stage3", device: device, function: fStage3[1]!)
            self.st0 = b0; self.st1 = b1; self.st2 = b2; self.st3 = b3
            self.allLLMBanks = [b0] + b1 + b2 + [b3]
        }

        // Pre-allocate shared I/O buffers
        self.posBuf = try SharedMetalTensor(name: "pos", device: device, shape: [1], scalarType: .int32)
        self.dsPosBuf = try SharedMetalTensor(name: "ds_pos", device: device, shape: [1], scalarType: .int32)
        self.useZeroBuf = try SharedMetalTensor(name: "use_zero", device: device, shape: [1], scalarType: .float32)
        self.useOneBuf = try SharedMetalTensor(name: "use_one", device: device, shape: [1], scalarType: .float32)
        useZeroBuf.buffer.contents().assumingMemoryBound(to: Float.self)[0] = 0.0
        useOneBuf.buffer.contents().assumingMemoryBound(to: Float.self)[0] = 1.0

        self.dsAnchorIdBuf = try SharedMetalTensor(name: "ds_anchor_id", device: device, shape: [1], scalarType: .int32)
        self.dsAnchorEmbBuf = try SharedMetalTensor(name: "ds_anchor_emb", device: device, shape: [1, Self.hiddenSize], scalarType: .float16)
        self.dsDraftOutBuf = try SharedMetalTensor(name: "ds_draft_out", device: device, shape: [2], scalarType: .int32)
        self.df2ConfBuf = try SharedMetalTensor(name: "df2_conf", device: device, shape: [1], scalarType: .float32)
        self.treeTapsBuf = try SharedMetalTensor(name: "tree_taps", device: device, shape: [6, 3], scalarType: .int32)
        self.treeDepthsBuf = try SharedMetalTensor(name: "tree_depths", device: device, shape: [6], scalarType: .int32)
        self.treeMasksBuf = try SharedMetalTensor(name: "tree_masks", device: device, shape: [6], scalarType: .int32)
        self.df2TreeCandsBuf = try SharedMetalTensor(name: "df2_tree_cands", device: device, shape: [5, 16], scalarType: .int32)
        self.df2TreeLogp0Buf = try SharedMetalTensor(name: "df2_tree_logp0", device: device, shape: [16], scalarType: .float32)
        self.df2TreeLogpMatBuf = try SharedMetalTensor(name: "df2_tree_logp_mat", device: device, shape: [4, 16, 16], scalarType: .float32)
        self.dsLastFeatScratch = try SharedMetalTensor(name: "ds_last_feat", device: device, shape: [1, Self.hiddenSize], scalarType: .float16)

        for L in supportedLens {
            tokBufs[L] = try SharedMetalTensor(name: "tok_\(L)", device: device, shape: [L], scalarType: .int32)
            hiddenInBufs[L] = try SharedMetalTensor(name: "hidden_\(L)", device: device, shape: [L, Self.hiddenSize], scalarType: .float16)
            zeroMsgBufs[L] = try SharedMetalTensor(name: "zero_msg_\(L)", device: device, shape: [6, 4, L, Self.hiddenSize], scalarType: .float32)
            let lOut = (L >= 32) ? 1 : L
            logitsOutBufs[L] = try SharedMetalTensor(name: "logits_\(L)", device: device, shape: [lOut, Self.unpaddedVocab], scalarType: .float32)
            tap5Bufs[L] = try SharedMetalTensor(name: "tap5_\(L)", device: device, shape: [L, Self.hiddenSize], scalarType: .float16)
            tap23Bufs[L] = try SharedMetalTensor(name: "tap23_\(L)", device: device, shape: [L, Self.hiddenSize], scalarType: .float16)
            tap41Bufs[L] = try SharedMetalTensor(name: "tap41_\(L)", device: device, shape: [L, Self.hiddenSize], scalarType: .float16)
            tap48Bufs[L] = try SharedMetalTensor(name: "tap48_\(L)", device: device, shape: [L, Self.hiddenSize], scalarType: .float16)
            tapScratchBufs[L] = try (0 ..< 4).map { idx in
                try SharedMetalTensor(name: "tap_scr_\(L)_\(idx)", device: device, shape: [L, Self.hiddenSize], scalarType: .float16)
            }
        }
        let dsCounts: [Int] = {
            if isDFlash2 { return [1, 2, 3, 4, 5, 6, 7, 8, 16, 64, 256] }
            if isPagedV5 { return hasMidPrefill256 ? [1, 2, 3, 4, 16, 256, prefillChunkLen] : [1, 2, 3, 4, 16, prefillChunkLen] }
            if isStatelessV4 { return has16 ? [1, 2, 3, 4, 5, 6, 7, 8, 16, 32] : [1, 2, 3, 4, 5, 6, 7, 8, 32] }
            return [1, 2, 3, 32]
        }()
        for C in dsCounts {
            dsTapsBufs[C] = try SharedMetalTensor(name: "ds_taps_\(C)", device: device, shape: [4, C, Self.hiddenSize], scalarType: .float16)
        }
        if isStatelessV4 {
            for B in [2, 3, 4, 6, 7] {
                dsDraftOutBufsV4[B] = try SharedMetalTensor(name: "ds_draft_b\(B)", device: device, shape: [B], scalarType: .int32)
            }
        }
        if isPagedV5 && (env["INKLING2_KV_RESIDENCY"] == "1") {
            var allocs: [any MTLAllocation] = []
            for b in allPagedBanks {
                allocs.append(b.globPool.kvGlobQ8.buffer)
                allocs.append(b.globPool.kvGlobSc.buffer)
                if let mm = b.globPool.kvMm { allocs.append(mm.buffer) }
                if let ms = b.globPool.kvMmSc { allocs.append(ms.buffer) }
                allocs.append(b.globPool.pageTableBuf.buffer)
                allocs.append(b.kvSwa.buffer)
                allocs.append(b.convKv.buffer)
                allocs.append(b.convHm.buffer)
            }
            if let pDS = pagedDSpark {
                allocs.append(pDS.globPool.kvGlobQ8.buffer)
                allocs.append(pDS.globPool.kvGlobSc.buffer)
                allocs.append(pDS.globPool.pageTableBuf.buffer)
                allocs.append(pDS.dsKvSwa.buffer)
            }
            if let dfB = dflash2Bank {
                allocs.append(dfB.dfKvSwa.buffer)
            }
            let rDesc = MTLResidencySetDescriptor()
            rDesc.label = "Inkling2CoreAI.PagedKV"
            rDesc.initialCapacity = allocs.count + 4
            if let rs = try? device.makeResidencySet(descriptor: rDesc) {
                rs.addAllocations(allocs)
                rs.commit()
                rs.requestResidency()
                commandQueue.addPinnedResidencySet(rs)
                self.kvResidencySet = rs
            }
        }
    }

    deinit {
        kvResidencySet?.endResidency()
    }

    public func reset() {
        for bank in allLLMBanks { bank.zeroAll() }
        for bank in allExtBanks { bank.zeroAll() }
        for bank in allPagedBanks { bank.resetActiveSession() }
        stDSpark?.zeroAll()
        extDSpark?.zeroAll()
        pagedDSpark?.resetActiveSession()
        dflash2Bank?.resetActiveSession()
        gpuErrors.reset()
        position = 0
        dsparkPosition = 0
        v4VirtualQuestActive = false
        v4ActiveGlobPos = 0
        for i in 0 ..< 8 { v4RecentTaps[i].removeAll(keepingCapacity: true) }
        historyTokens.removeAll(keepingCapacity: true)
        lastLogits.removeAll(keepingCapacity: true)
        last4Taps.removeAll(keepingCapacity: true)
    }

    /// Pre-warms Metal pipelines and mmap working-set pages without exceeding M3 Max IOGPU wired limit (`40 GB`).
    public func warmup(includeDSpark: Bool = true, primaryVerifyLen: Int = 4, secondaryVerifyLen: Int? = nil, warmL1: Bool = true) async throws {
        reset()
        var warmLens: [Int]
        if isStatelessV4 {
            warmLens = warmL1 ? [1] : []
            if supportedLens.contains(primaryVerifyLen) && !warmLens.contains(primaryVerifyLen) {
                warmLens.append(primaryVerifyLen)
            }
            if df2AdaptiveB7 && supportedLens.contains(8) {
                if !warmLens.contains(8) { warmLens.append(8) }
            } else if let sec = secondaryVerifyLen, supportedLens.contains(sec), !warmLens.contains(sec) {
                warmLens.append(sec)
            }
        } else {
            warmLens = supportedLens
        }
        var wp = 0
        for L in warmLens {
            let t0 = ContinuousClock.now
            _ = try await runChunk(tokens: Array(repeating: 1, count: L), pos: wp)
            wp += L
            fputs("[warmup] L=\(L): \(String(format: "%.1f", (ContinuousClock.now - t0).milliseconds)) ms\n", stderr)
        }
        if includeDSpark && hasDSpark {
            let td = ContinuousClock.now
            if isDFlash2 {
                for c in [1, 4, 16, 64] where fDSparkIngest[c] != nil { try await ingestDSpark(count: c, ctxPos: 0) }
                if hasDFlash2Tree && primaryVerifyLen == 6 {
                    for c in 1 ... 6 {
                        _ = try await proposeDFlash2Tree6(count: c, ctxPos: 0, anchorToken: 1)
                    }
                } else {
                    let useOnlyFast3 = (!df2AdaptiveB7 && primaryVerifyLen == 4 && fDSparkProposeV4[31] != nil)
                    if useOnlyFast3 {
                        for c in 1 ... 4 where fDSparkProposeV4[30 + c] != nil {
                            _ = try await proposeDFlash2(depth: 3, count: c, ctxPos: 0, anchorToken: 1, adaptive: false)
                        }
                    } else {
                        let warmB = supportedLens.contains(8) ? 7 : 3
                        for c in 1 ... 8 where fDSparkPropose[c] != nil {
                            _ = try await proposeDFlash2(depth: warmB, count: c, ctxPos: 0, anchorToken: 1, adaptive: false)
                        }
                    }
                }
            } else if isPagedV5 {
                for c in [1, 4, 16] where fDSparkIngest[c] != nil { try await ingestDSpark(count: c, ctxPos: 0) }
                for c in 1 ... 4 { _ = try await proposeDSparkV5(depth: 3, count: c, ctxPos: 0, anchorToken: 1) }
            } else if isStatelessV4 {
                for c in supportedLens where fDSparkIngest[c] != nil { try await ingestDSpark(count: c, ctxPos: 0) }
                for B in [2, 3, 4, 6, 7] { _ = try await proposeDSparkV4(depth: B, count: 1, ctxPos: 0, anchorToken: 1) }
            } else {
                for c in [1, 3, 32] { try await ingestDSpark(count: c, ctxPos: 0) }
                for c in [1, 2, 3] { _ = try await proposeDSpark(count: c, ctxPos: 0, anchorToken: 1) }
            }
            fputs("[warmup] \(drafterKind): \(String(format: "%.1f", (ContinuousClock.now - td).milliseconds)) ms\n", stderr)
        }
        reset()
    }

    /// E-061 Bit-Exact Parity Oracle: compares `verify6_tree` against sequential `L=1` `decode` on BOTH:
    /// 1) a 6-token linear chain (`parents = [-1, 0, 1, 2, 3, 4]`), AND
    /// 2) a 6-node branched tree (`parents = [-1, 0, 0, 1, 2, 3]`) checking BOTH root-to-leaf paths (`0->1->3->5` & `0->2->4`).
    public func verifyTreeParityProbe(prefix: [Int], treeTokens: [Int]) async throws -> [String: Double] {
        precondition(treeTokens.count == 6 && hasVerify6Tree)
        let V = Self.unpaddedVocab

        func evalSequential(prefix: [Int], branch: [Int]) async throws -> [[Float]] {
            reset()
            var p = 0
            for t in prefix {
                _ = try await runChunkV4(tokens: [t], pos: p, autoCommit: true)
                p += 1
            }
            var outs: [[Float]] = []
            for t in branch {
                let (lg, _) = try await runChunkV4(tokens: [t], pos: p, autoCommit: true)
                let ptr = lg.buffer.contents().assumingMemoryBound(to: Float.self)
                outs.append(Array(UnsafeBufferPointer(start: ptr, count: V)))
                p += 1
            }
            return outs
        }

        func compare(_ a: [Float], _ b: [Float]) -> (maxAbs: Float, cos: Double, argmaxMatch: Bool, nonFinite: Int) {
            var m: Float = 0
            var dot: Double = 0, na: Double = 0, nb: Double = 0
            var ia = -1, ib = -1
            var va = -Float.infinity, vb = -Float.infinity
            var nf = 0
            for i in 0 ..< V {
                let x = a[i], y = b[i]
                if !x.isFinite || !y.isFinite { nf += 1; continue }
                let d = abs(x - y); if d > m { m = d }
                dot += Double(x) * Double(y); na += Double(x) * Double(x); nb += Double(y) * Double(y)
                if x > va { va = x; ia = i }
                if y > vb { vb = y; ib = i }
            }
            let cosVal = (na > 0 && nb > 0 && nf == 0) ? (dot / sqrt(na * nb)) : -1.0
            return (nf > 0 ? Float.nan : m, cosVal, nf == 0 && ia >= 0 && ia == ib, nf)
        }

        // 1. Linear 6-token chain
        let seqLin = try await evalSequential(prefix: prefix, branch: treeTokens)
        reset()
        var p = 0
        for t in prefix { _ = try await runChunkV4(tokens: [t], pos: p, autoCommit: true); p += 1 }
        let linTree = CoreAIVerifyTree.linear(tokens: treeTokens)
        let (lgLin, _) = try await runChunkV4(tokens: linTree.tokens, pos: p, autoCommit: false, tree: linTree)
        let pLin = lgLin.buffer.contents().assumingMemoryBound(to: Float.self)
        var linMax: Float = 0, linMinCos: Double = 1.0, linExact = 0, linNF = 0
        for i in 0 ..< 6 {
            let got = Array(UnsafeBufferPointer(start: pLin.advanced(by: i * V), count: V))
            let c = compare(got, seqLin[i])
            linNF += c.nonFinite
            if c.maxAbs > linMax { linMax = c.maxAbs }
            if c.cos < linMinCos { linMinCos = c.cos }
            if c.argmaxMatch { linExact += 1 }
        }

        // 2. Branched 6-node tree: parents = [-1, 0, 0, 1, 2, 3]
        // Path A: nodes [0, 1, 3, 5]; Path B: nodes [0, 2, 4]
        let seqA = try await evalSequential(prefix: prefix, branch: [treeTokens[0], treeTokens[1], treeTokens[3], treeTokens[5]])
        let seqB = try await evalSequential(prefix: prefix, branch: [treeTokens[0], treeTokens[2], treeTokens[4]])
        reset()
        p = 0
        for t in prefix { _ = try await runChunkV4(tokens: [t], pos: p, autoCommit: true); p += 1 }
        let brTree = CoreAIVerifyTree(tokens: treeTokens, parents: [-1, 0, 0, 1, 2, 3])
        let (lgBr, _) = try await runChunkV4(tokens: brTree.tokens, pos: p, autoCommit: false, tree: brTree)
        let pBr = lgBr.buffer.contents().assumingMemoryBound(to: Float.self)
        let checks: [(Int, [Float])] = [(0, seqA[0]), (1, seqA[1]), (2, seqB[1]), (3, seqA[2]), (4, seqB[2]), (5, seqA[3])]
        var brMax: Float = 0, brMinCos: Double = 1.0, brExact = 0, brNF = 0
        for (nodeIdx, ref) in checks {
            let got = Array(UnsafeBufferPointer(start: pBr.advanced(by: nodeIdx * V), count: V))
            let c = compare(got, ref)
            brNF += c.nonFinite
            if c.maxAbs > brMax { brMax = c.maxAbs }
            if c.cos < brMinCos { brMinCos = c.cos }
            if c.argmaxMatch { brExact += 1 }
        }
        reset()
        return [
            "linear_max_abs": Double(linMax),
            "linear_min_cos": linMinCos,
            "linear_exact_argmax_of_6": Double(linExact),
            "linear_non_finite": Double(linNF),
            "branch_max_abs": Double(brMax),
            "branch_min_cos": brMinCos,
            "branch_exact_argmax_of_6": Double(brExact),
            "branch_non_finite": Double(brNF),
        ]
    }

    /// Vectorized Accelerate `vDSP_maxvi` greedy argmax over 200,058 FP32 logits (`~0.04 ms`).
    private static func argmaxF32(_ ptr: UnsafePointer<Float>, count: Int) -> Int {
        var maxVal: Float = 0
        var maxIdx: vDSP_Length = 0
        vDSP_maxvi(ptr, 1, &maxVal, &maxIdx, vDSP_Length(count))
        return Int(maxIdx)
    }

    /// Heavy `L = 32` (`prefill32`) path using `InferenceFunction.run` with zero-copy `.storageModeShared`
    /// `MutableRawView` state banks (bypasses CoreAI 3610.5.3 `ComputeStream.encode` AGX OOM on `L=32`, ~120 tok/s!).
    private func runChunkPrefill32(
        tokens: [Int],
        pos: Int,
        visionSplices: [(localIdx: Int, embRowOffset: Int)] = [],
        visionEmbeddings: [Float16]? = nil
    ) async throws -> (logitsBuf: SharedMetalTensor, lOut: Int) {
        let L = 32
        guard let tBuf = tokBufs[L], let hBuf = hiddenInBufs[L],
            let zMsg = zeroMsgBufs[L], let lgBuf = logitsOutBufs[L],
            let t5 = tap5Bufs[L], let t23 = tap23Bufs[L], let t41 = tap41Bufs[L],
            let t48 = tap48Bufs[L], let tScrs = tapScratchBufs[L], tScrs.count == 4
        else {
            throw CoreAIInkling2Error.invalidState("Missing L=32 buffers")
        }
        let tPtr = tBuf.buffer.contents().assumingMemoryBound(to: Int32.self)
        for i in 0 ..< L { tPtr[i] = Int32(tokens[i]) }
        let activePos = v4VirtualQuestActive ? v4ActiveGlobPos : pos
        posBuf.buffer.contents().assumingMemoryBound(to: Int32.self)[0] = Int32(activePos)

        // 1. Embed (+ optional Vision ANE splice)
        var stage0Hidden: NDArray
        if !visionSplices.isEmpty, let vEmb = visionEmbeddings {
            var ov = InferenceFunction.MutableViews()
            hBuf.insertMutableView(into: &ov, for: "hidden")
            _ = try await fEmbed[L]!.run(inputs: ["token_ids": tBuf.copyToNDArray()], outputViews: _unsafeEscapeMutableViews(consume ov))
            let dst = hBuf.buffer.contents().assumingMemoryBound(to: Float16.self)
            vEmb.withUnsafeBufferPointer { src in
                for sp in visionSplices {
                    guard sp.localIdx >= 0, sp.localIdx < L,
                        sp.embRowOffset >= 0, (sp.embRowOffset + 1) * Self.hiddenSize <= vEmb.count
                    else { continue }
                    memcpy(dst.advanced(by: sp.localIdx * Self.hiddenSize), src.baseAddress!.advanced(by: sp.embRowOffset * Self.hiddenSize), Self.hiddenSize * 2)
                }
            }
            stage0Hidden = hBuf.copyToNDArray()
        } else {
            var eo = try await fEmbed[L]!.run(inputs: ["token_ids": tBuf.copyToNDArray()])
            guard let hv = eo.remove("hidden")?.ndArray else {
                throw CoreAIInkling2Error.gpuFailure("Embed_32 missing hidden")
            }
            stage0Hidden = hv
        }

        let posArr = posBuf.copyToNDArray()
        // 2. Stage 0 (L0..L5)
        var o0 = try await runWithBankSync1(
            function: fStage0[L]!, inputs: ["hidden": stage0Hidden, "pos": posArr],
            bank: st0!, outName: "tap_5", outTensor: t5
        )
        guard let preludeH = o0.remove("hidden_out")?.ndArray,
            let preludeB = o0.remove("blocks_out")?.ndArray
        else {
            throw CoreAIInkling2Error.gpuFailure("Stage 0 prefill32 missing outputs")
        }

        // 3. Looped Core: 3 passes of Stage 1 -> Stage 2
        let zMsgArr = zMsg.copyToNDArray()
        let u0Arr = useZeroBuf.copyToNDArray()
        let u1Arr = useOneBuf.copyToNDArray()
        var msgs1 = zMsgArr
        var msgs2 = zMsgArr
        var curH = preludeH
        var curB = preludeB
        for pass in 0 ..< 3 {
            let um = (pass == 0) ? u0Arr : u1Arr
            let s1Out = (pass == 1) ? t23 : (pass == 0 ? tScrs[0] : tScrs[1])
            var o1 = try await runWithBankSync1(
                function: fStage1[L]!,
                inputs: ["hidden": preludeH, "blocks": preludeB, "pos": posArr, "msgs": msgs1, "use_msg": um],
                bank: st1[pass], outName: "tap_before_l11", outTensor: s1Out
            )
            guard let h1 = o1.remove("hidden_out")?.ndArray,
                let b1 = o1.remove("blocks_out")?.ndArray
            else {
                throw CoreAIInkling2Error.gpuFailure("Stage 1 prefill32 pass \(pass) missing outputs")
            }

            let s2Out = (pass == 2) ? t41 : (pass == 0 ? tScrs[2] : tScrs[3])
            var o2 = try await runWithBankSync1(
                function: fStage2[L]!,
                inputs: ["hidden": h1, "blocks": b1, "pos": posArr, "msgs": msgs2, "use_msg": um],
                bank: st2[pass], outName: "tap_before_l17", outTensor: s2Out
            )
            guard let h2 = o2.remove("hidden_out")?.ndArray,
                let b2 = o2.remove("blocks_out")?.ndArray,
                let nm1 = o2.remove("next_msgs_s1")?.ndArray,
                let nm2 = o2.remove("next_msgs_s2")?.ndArray
            else {
                throw CoreAIInkling2Error.gpuFailure("Stage 2 prefill32 pass \(pass) missing outputs")
            }
            curH = h2; curB = b2; msgs1 = nm1; msgs2 = nm2
        }

        // 4. Stage 3 (L18..L23 + Final AttnRes + Norm + Q8 LM Head last row)
        _ = try await runWithBankSync2(
            function: fStage3[L]!,
            inputs: ["hidden": curH, "blocks": curB, "pos": posArr],
            bank: st3!, out1Name: "logits", out1Tensor: lgBuf, out2Name: "tap_48", out2Tensor: t48
        )
        return (lgBuf, 1)
    }

    internal static func v4EntrypointName(for L: Int) -> String {
        switch L {
        case 1: return "decode"
        case 6: return "verify6_tree"
        case 32: return "prefill32"
        case 128: return "prefill128"
        case 256: return "prefill256"
        case 512: return "prefill512"
        case 1024: return "prefill1024"
        default: return "verify\(L)"
        }
    }

    /// Turbo V5.3 Parallel 4-Stage Loader + MILP-Proven Co-Residency Guard (E-044a):
    /// - Up to `<= 196,608` tokens (`192K`, `activePhysicalKVPages <= 24,576`): keeps `{L=4, L=prefillChunkLen}`
    ///   co-resident (`<= 38.0 GB < 40.96 GB` wired cap), ELIMINATING the `~1.2 s` post-prefill decode reload stall!
    /// - Above `192K` (`256K–512K`): engages 1-slot wired guard (`18.2 + 9.8 = 28.0 GB << 40.96 GB`, 0 OOM),
    ///   and loads all 4 Stage bundles concurrently (~3.5x faster than sequential!).
    private func ensureV4StagesLoaded(for L: Int) async throws {
        // V5.3 2-Slot Zero-Eviction + Single-ComputeStream Law (E-044e discovery):
        //   1. CoreAI/MPSGraph allocates ~4.94 GB of IOAccelerator buffers per MTLCommandQueue/ComputeStream!
        //      NEVER recreate commandQueue/stream on eviction (eliminates the +4.94 GB/request leak completely!).
        //   2. 3 simultaneous stage slots ({4, 16, 1024}) exceed iogpu.wired_limit_mb during L=1024 prefill!
        //      Strictly cap at 2 slots ({4, 16} for short chats; {4, 1024} locked once prefill1024 loads!).
        let v53PinTwoSlot = isPagedV5 && (prefillChunkLen >= 512) && !hasMidPrefill256
        let canCoResidePrefill = v53PinTwoSlot || (isPagedV5 && (prefillChunkLen >= 512) && (position <= 196_608) && (activePhysicalKVPages <= 24_576))
        // Law #22 single-slot guard on V4.6 / V4.8 (`isStatelessV4 && !isPagedV5`):
        // Never co-reside two ~18 GB CoreAI stage copies (`L=4` + `L=16` = 36.4 GB wired -> Code=8 OOM
        // under background GPU usage and 1.7-2x permanent decode regression!).
        let v4SingleSlotGuard = isStatelessV4 && !isPagedV5 && !df2AdaptiveB7
        let singleSlotWiredGuard = v4SingleSlotGuard || (!v53PinTwoSlot && ((!canCoResidePrefill && L >= 32) || (position > 196_608) || (activePhysicalKVPages > 24_576)))
        if fStage0[L] != nil {
            if let idx = stageLRUOrder.firstIndex(of: L) {
                stageLRUOrder.remove(at: idx)
            }
            stageLRUOrder.append(L)
            if singleSlotWiredGuard && stageLRUOrder.count > 1 {
                while stageLRUOrder.count > 1 {
                    let old = stageLRUOrder.removeFirst()
                    fStage0.removeValue(forKey: old); fStage1.removeValue(forKey: old)
                    fStage2.removeValue(forKey: old); fStage3.removeValue(forKey: old)
                }
            }
            return
        }
        let isHeavyPrefill = (L >= 32)
        // Law #13: Strictly cap at 2 co-resident stage slots ({4, 8} for Law #20 adaptive OR {4, 16} for Copy-Lane)
        // so 3x17 GB weight mappings never exceed 40.96 GB iogpu.wired_limit_mb (Code=8 OOM)!
        let maxOther = singleSlotWiredGuard ? 0 : 1
        var evictedAny = false
        if !isHeavyPrefill && !canCoResidePrefill {
            for heavyL in stageLRUOrder where heavyL >= 32 {
                stageLRUOrder.removeAll { $0 == heavyL }
                fStage0.removeValue(forKey: heavyL); fStage1.removeValue(forKey: heavyL)
                fStage2.removeValue(forKey: heavyL); fStage3.removeValue(forKey: heavyL)
                evictedAny = true
            }
        }
        if L != 1 && stageLRUOrder.count > maxOther, let idx1 = stageLRUOrder.firstIndex(of: 1) {
            stageLRUOrder.remove(at: idx1)
            fStage0.removeValue(forKey: 1); fStage1.removeValue(forKey: 1)
            fStage2.removeValue(forKey: 1); fStage3.removeValue(forKey: 1)
            evictedAny = true
        }
        if isHeavyPrefill && canCoResidePrefill && stageLRUOrder.count > maxOther {
            for cand in [256, 16] where cand != L && stageLRUOrder.count > maxOther {
                if let idxC = stageLRUOrder.firstIndex(of: cand) {
                    stageLRUOrder.remove(at: idxC)
                    fStage0.removeValue(forKey: cand); fStage1.removeValue(forKey: cand)
                    fStage2.removeValue(forKey: cand); fStage3.removeValue(forKey: cand)
                    evictedAny = true
                }
            }
        }
        while stageLRUOrder.count > maxOther {
            // When prefill1024 is pinned and we temporarily swap tiny slots (4 <-> 16), NEVER evict prefill1024!
            if v53PinTwoSlot && L < 32, let idxTiny = stageLRUOrder.firstIndex(where: { $0 != prefillChunkLen }) {
                let old = stageLRUOrder.remove(at: idxTiny)
                fStage0.removeValue(forKey: old); fStage1.removeValue(forKey: old)
                fStage2.removeValue(forKey: old); fStage3.removeValue(forKey: old)
            } else {
                let old = stageLRUOrder.removeFirst()
                fStage0.removeValue(forKey: old); fStage1.removeValue(forKey: old)
                fStage2.removeValue(forKey: old); fStage3.removeValue(forKey: old)
            }
            evictedAny = true
        }
        // E-066 (Law #29): CoreAI/MPSGraph caches ~17.5 GB of AGX wired weight residency per MTLCommandQueue.
        // Without refreshing MTLCommandQueue on L=6 <-> L=256 eviction, AGX inuse pins at 42.6 GB (>40.96 GB
        // iogpu.wired_limit_mb), causing kernel IOGPUScheduler OOM faults across all Metal apps (Ghostty/Warp/HUD)
        // and collapsing decode to ~32 tok/s. Refreshing MTLCommandQueue drops AGX inuse immediately to 24.9 GB
        // (0 IOGPU OOM faults), while raising v4PrefillMinTokens to 768 eliminates multi-turn swaps on APC deltas!
        let v4RefreshQueue = ProcessInfo.processInfo.environment["INKLING2_V4_REFRESH_STREAM"] != "0"
        if evictedAny && ((!v4SingleSlotGuard && (!v53PinTwoSlot || isHeavyPrefill)) || (v4SingleSlotGuard && v4RefreshQueue)) {
            await self.stream.currentWorkCompleted()
            if let rawQ = device.makeCommandQueue() {
                let q = ErrorRecordingCommandQueue(rawQ, errors: gpuErrors)
                q.label = "Inkling2CoreAI.ComputeStream"
                if let rs = kvResidencySet { q.addPinnedResidencySet(rs) }
                self.commandQueue = q
            }
            self.stream = ComputeStream(commandQueue: commandQueue)
        }
        let name = Self.v4EntrypointName(for: L)
        let ms0 = self.mStage0, ms1 = self.mStage1, ms2 = self.mStage2, ms3 = self.mStage3
        let t0 = Task { @concurrent in try ms0.loadFunction(named: name) }
        let t1 = Task { @concurrent in try ms1.loadFunction(named: name) }
        let t2 = Task { @concurrent in try ms2.loadFunction(named: name) }
        let t3 = Task { @concurrent in try ms3.loadFunction(named: name) }
        guard let s0 = try await t0.value,
            let s1 = try await t1.value,
            let s2 = try await t2.value,
            let s3 = try await t3.value
        else {
            throw CoreAIInkling2Error.missingFunction("V4/V5 stage function '\(name)'")
        }
        fStage0[L] = s0; fStage1[L] = s1; fStage2[L] = s2; fStage3[L] = s3
        stageLRUOrder.append(L)
    }

    /// Commits ONLY accepted `nKeep` rows (`1 ... L`) across all 8 Zero-State External-KV stage banks (`<0.04 ms`).
    /// When `v4VirtualQuestActive` is engaged (`E-059`), appends into the external pure-CPU `Q8_sym` pool
    /// across 8 P-cores and compacts `kvGlob` (`0.50 GiB`, `0.0 ms` Law #17) whenever `v4ActiveGlobPos` reaches high-water.
    private func commitAllExtBanks(chunkLen L: Int, pos: Int, nKeep: Int) {
        if !v4VirtualQuestActive && isStatelessV4 && !isPagedV5 && v4VirtualMaxContext > v4GlobalKVCap
            && (pos + nKeep >= v4GlobalKVCap - 256)
        {
            v4VirtualQuestActive = true
            v4ActiveGlobPos = pos
        }
        if v4VirtualQuestActive {
            let banks = self.allExtBanks
            let aPos = self.v4ActiveGlobPos
            if nKeep >= 16 {
                DispatchQueue.concurrentPerform(iterations: banks.count) { idx in
                    banks[idx].commitAccepted(chunkLen: L, pos: aPos, nKeep: nKeep, logicalPos: pos, recordVirtual: true)
                }
            } else {
                for bank in banks {
                    bank.commitAccepted(chunkLen: L, pos: aPos, nKeep: nKeep, logicalPos: pos, recordVirtual: true)
                }
            }
            v4ActiveGlobPos += nKeep
            if v4ActiveGlobPos >= v4GlobalKVCap - 512 {
                compactAllVirtualQuestBanks(chunkLen: L, tailEnd: nKeep, useRecentTaps: false)
            }
            return
        }
        for bank in allExtBanks {
            bank.commitAccepted(chunkLen: L, pos: pos, nKeep: nKeep)
        }
    }

    /// Commits arbitrary accepted tree-path rows (`nodes: [Int]` in `0 ..< L`) across all 8 External-KV banks + Virtual-Quest.
    private func commitAllExtBanksTree(chunkLen L: Int, pos: Int, nodes: [Int]) {
        let nKeep = nodes.count
        guard nKeep > 0 else { return }
        if !v4VirtualQuestActive && isStatelessV4 && !isPagedV5 && v4VirtualMaxContext > v4GlobalKVCap
            && (pos + nKeep >= v4GlobalKVCap - 256)
        {
            v4VirtualQuestActive = true
            v4ActiveGlobPos = pos
        }
        if v4VirtualQuestActive {
            let aPos = self.v4ActiveGlobPos
            for bank in allExtBanks {
                bank.commitAcceptedTree(chunkLen: L, pos: aPos, nodes: nodes, logicalPos: pos, recordVirtual: true)
            }
            v4ActiveGlobPos += nKeep
            if v4ActiveGlobPos >= v4GlobalKVCap - 512 {
                let lastNode = (nodes.last ?? 0) + 1
                compactAllVirtualQuestBanks(chunkLen: L, tailEnd: lastNode, useRecentTaps: false)
            }
            return
        }
        for bank in allExtBanks {
            bank.commitAcceptedTree(chunkLen: L, pos: pos, nodes: nodes)
        }
    }

    private func v4BankTapBuffers(for L: Int) -> [SharedMetalTensor]? {
        guard let t5 = tap5Bufs[L], let t23 = tap23Bufs[L], let t41 = tap41Bufs[L],
            let t48 = tap48Bufs[L], let sc = tapScratchBufs[L], sc.count == 4
        else { return nil }
        // Order matches allExtBanks = [e0(L5), e1_p0(L11), e1_p1(L11), e1_p2(L11), e2_p0(L17), e2_p1(L17), e2_p2(L17), e3(L23)]
        return [t5, sc[0], t23, sc[1], sc[2], sc[3], t41, t48]
    }

    private func recordRecentPrefillTaps(chunkLen L: Int, startRow: Int, endRow: Int) {
        guard endRow > startRow, let bufs = v4BankTapBuffers(for: L) else { return }
        let H = Self.hiddenSize
        for b in 0 ..< min(8, bufs.count) {
            let base = bufs[b].buffer.contents().assumingMemoryBound(to: Float16.self)
            for r in startRow ..< endRow {
                let row = Array(UnsafeBufferPointer(start: base.advanced(by: r * H), count: H))
                v4RecentTaps[b].append(row)
                if v4RecentTaps[b].count > 24 {
                    v4RecentTaps[b].removeFirst()
                }
            }
        }
    }

    private func compactAllVirtualQuestBanks(chunkLen L: Int, tailEnd: Int, useRecentTaps: Bool) {
        let banks = self.allExtBanks
        guard banks.count == 8 else { return }
        let layerIds = [5, 11, 11, 11, 17, 17, 17, 23]
        let tapBufs = v4BankTapBuffers(for: L)
        let proj = self.questProjector
        let recent = self.v4RecentTaps
        let cap = self.v4GlobalKVCap
        let H = Self.hiddenSize

        // Build per-bank Quest queries (from recent question taps or current chunk tail)
        var perBankQ = [[[Float]]?](repeating: nil, count: 8)
        var perBankK = [[[Float]]?](repeating: nil, count: 8)
        if let proj {
            for b in 0 ..< 8 {
                var qs: [[Float]] = []
                if useRecentTaps && !recent[b].isEmpty {
                    let rows = recent[b]
                    let strideStep = max(1, rows.count / 8)
                    var i = 0
                    while i < rows.count {
                        rows[i].withUnsafeBufferPointer { ptr in
                            if let q = proj.projectQuery(layerIdx: layerIds[b], tapFP16: ptr.baseAddress!) {
                                qs.append(q)
                            }
                        }
                        i += strideStep
                    }
                    if let last = rows.last {
                        last.withUnsafeBufferPointer { ptr in
                            if let q = proj.projectQuery(layerIdx: layerIds[b], tapFP16: ptr.baseAddress!) {
                                qs.append(q)
                            }
                        }
                    }
                } else if let tb = tapBufs {
                    let base = tb[b].buffer.contents().assumingMemoryBound(to: Float16.self)
                    let rStart = max(0, tailEnd - 4)
                    for r in rStart ..< max(rStart + 1, tailEnd) {
                        if let q = proj.projectQuery(layerIdx: layerIds[b], tapFP16: base.advanced(by: r * H)) {
                            qs.append(q)
                        }
                    }
                }
                if !qs.isEmpty { perBankQ[b] = qs }
            }
        } else {
            // Fallback key-proxy if quest_qproj_q8.bin is absent
            let rIdx = max(0, tailEnd - 1)
            for b in 0 ..< 8 {
                if let nk = banks[b].newKBufs[L] {
                    let kBase = nk.buffer.contents().assumingMemoryBound(to: Float16.self)
                    let gSrc = 5 * ExternalKVStageBank.kvHeads * L * ExternalKVStageBank.headDim
                    var kv = [Float](repeating: 0, count: 8 * 128)
                    for h in 0 ..< 8 {
                        let p = kBase.advanced(by: gSrc + (h * L + rIdx) * 128)
                        for d in 0 ..< 128 { kv[h * 128 + d] = Float(p[d]) }
                    }
                    perBankK[b] = [kv]
                }
            }
        }

        let newPositions = UnsafeMutablePointer<Int>.allocate(capacity: 8)
        defer { newPositions.deallocate() }
        DispatchQueue.concurrentPerform(iterations: 8) { b in
            let dstPtr = banks[b].kvGlob.buffer.contents().assumingMemoryBound(to: Float16.self)
            newPositions[b] = banks[b].virtualPool.compactIntoActiveFP16(
                kvGlobPtr: dstPtr, kvGlobCap: cap,
                queriesQ24x128: perBankQ[b], fallbackK8x128: perBankK[b]
            )
        }
        v4ActiveGlobPos = newPositions[0]
    }

    /// Commits ONLY accepted `nKeep` rows (`1 ... L`) across all 8 Turbo V5 Paged-Q8 + Quest stage banks.
    /// For bulk prefill (`nKeep >= 64`), commits all 8 independent banks in parallel across 8 M3 Max P-cores!
    private func commitAllPagedBanks(chunkLen L: Int, pos: Int, nKeep: Int) throws {
        ensurePagedPoolHeadroom(forEndPos: pos + nKeep)
        if nKeep >= 64 {
            let banks = self.allPagedBanks
            let errLock = NSLock()
            nonisolated(unsafe) var firstErr: (any Error)? = nil
            DispatchQueue.concurrentPerform(iterations: banks.count) { idx in
                do {
                    try banks[idx].commitAccepted(chunkLen: L, pos: pos, nKeep: nKeep)
                } catch {
                    errLock.lock()
                    if firstErr == nil { firstErr = error }
                    errLock.unlock()
                }
            }
            if let err = firstErr { throw err }
        } else {
            for bank in allPagedBanks {
                try bank.commitAccepted(chunkLen: L, pos: pos, nKeep: nKeep)
            }
        }
    }

    /// Turbo V5 256K Paged-Q8 + Quest Metal 4 48-visit execution on `ComputeStream` (`0` CoreAI MutableViews!).
    /// For `L ∈ {1, 4, 16}`, all 8 stages chain zero-wait on ONE stream; for `L == 128`, drains per stage.
    private func runChunkV5(
        tokens: [Int],
        pos: Int,
        longContextMode: LongContextMode,
        visionSplices: [(localIdx: Int, embRowOffset: Int)] = [],
        visionEmbeddings: [Float16]? = nil,
        autoCommit: Bool = true
    ) async throws -> (logitsBuf: SharedMetalTensor, lOut: Int) {
        let L = tokens.count
        let tChunk0 = ContinuousClock.now
        let profPrefill = (L >= 256) && (ProcessInfo.processInfo.environment["INKLING2_PROFILE_PREFILL"] == "1")
        try await ensureV4StagesLoaded(for: L)
        let tStageLoadDone = ContinuousClock.now
        guard let p0 = paged0, let p3 = paged3,
            let tBuf = tokBufs[L], let hBuf = hiddenInBufs[L],
            let zMsg = zeroMsgBufs[L], let lgBuf = logitsOutBufs[L],
            let t5 = tap5Bufs[L], let t23 = tap23Bufs[L], let t41 = tap41Bufs[L],
            let t48 = tap48Bufs[L], let tScrs = tapScratchBufs[L], tScrs.count == 4
        else {
            throw CoreAIInkling2Error.invalidState("Missing V5 buffers for chunk length \(L)")
        }

        let tPtr = tBuf.buffer.contents().assumingMemoryBound(to: Int32.self)
        for i in 0 ..< L { tPtr[i] = Int32(tokens[i]) }
        let activePos = v4VirtualQuestActive ? v4ActiveGlobPos : pos
        posBuf.buffer.contents().assumingMemoryBound(to: Int32.self)[0] = Int32(activePos)
        let isPrefillBulk = (L >= 64)
        for bank in allPagedBanks {
            bank.updateQuestConfig(pos: pos, mode: longContextMode, isPrefill: isPrefillBulk, xattnCapMid: xattnCapMid)
        }
        let decodeDrainMode = Int(ProcessInfo.processInfo.environment["INKLING2_DECODE_DRAIN"] ?? "0") ?? 0
        let drainPerStage = ((L >= 32) && !zeroDrainPrefill) || (L < 32 && decodeDrainMode == 1)
        let drainEveryPair = (L < 32 && decodeDrainMode == 2)
        let drainMidDecode = (L < 32 && decodeDrainMode == 4)

        let stage0HiddenIn: InferenceFunction.AsyncValue
        let useAuxEmbed = isStatelessV4 && !isPagedV5 && (ProcessInfo.processInfo.environment["INKLING2_V4_REFRESH_STREAM"] == "dual_queue")
        if useAuxEmbed || (!visionSplices.isEmpty && visionEmbeddings != nil) {
            var embOutViews = InferenceFunction.AsyncMutableViews()
            var hMut = hBuf.makeAsyncMutableValue()
            embOutViews.insert(&hMut, for: "hidden")
            let embStream = useAuxEmbed ? auxStream : stream
            _ = try fEmbed[L]!.encode(inputs: ["token_ids": tBuf.makeAsyncValue()], outputViews: embOutViews, to: embStream)
            await embStream.currentWorkCompleted()
            if !visionSplices.isEmpty, let vEmb = visionEmbeddings {
                let dst = hBuf.buffer.contents().assumingMemoryBound(to: Float16.self)
                vEmb.withUnsafeBufferPointer { src in
                    for sp in visionSplices {
                        guard sp.localIdx >= 0, sp.localIdx < L,
                            sp.embRowOffset >= 0, (sp.embRowOffset + 1) * Self.hiddenSize <= vEmb.count
                        else { continue }
                        memcpy(dst.advanced(by: sp.localIdx * Self.hiddenSize), src.baseAddress!.advanced(by: sp.embRowOffset * Self.hiddenSize), Self.hiddenSize * 2)
                    }
                }
            }
            stage0HiddenIn = hBuf.makeAsyncValue()
        } else {
            let embOut = try fEmbed[L]!.encode(inputs: ["token_ids": tBuf.makeAsyncValue()], to: stream)
            guard let hVal = embOut["hidden"] else {
                throw CoreAIInkling2Error.gpuFailure("V5 Embed_\(L) missing hidden")
            }
            stage0HiddenIn = hVal
            if drainPerStage {
                await stream.currentWorkCompleted()
                if let err = gpuErrors.error { throw err }
            }
        }

        let posVal = posBuf.makeAsyncValue()
        let o0 = try encodePagedV5Stage1(
            function: fStage0[L]!, inputs: ["hidden": stage0HiddenIn, "pos": posVal],
            bank: p0, chunkLen: L, outName: "tap_5", outTensor: t5, to: stream
        )
        guard let preludeH = o0["hidden_out"], let preludeB = o0["blocks_out"] else {
            throw CoreAIInkling2Error.gpuFailure("V5 Stage 0 missing outputs")
        }
        if drainPerStage || drainEveryPair {
            await stream.currentWorkCompleted()
            if let err = gpuErrors.error { throw err }
        }

        var msgs1 = zMsg.makeAsyncValue()
        var msgs2 = zMsg.makeAsyncValue()
        var curH = preludeH
        var curB = preludeB
        var tMidDrain = ContinuousClock.now
        for pass in 0 ..< 3 {
            let um = (pass == 0) ? useZeroBuf.makeAsyncValue() : useOneBuf.makeAsyncValue()
            let s1Out = (pass == 1) ? t23 : (pass == 0 ? tScrs[0] : tScrs[1])
            let o1 = try encodePagedV5Stage1(
                function: fStage1[L]!,
                inputs: ["hidden": preludeH, "blocks": preludeB, "pos": posVal, "msgs": msgs1, "use_msg": um],
                bank: paged1[pass], chunkLen: L, outName: "tap_before_l11", outTensor: s1Out, to: stream
            )
            guard let h1 = o1["hidden_out"], let b1 = o1["blocks_out"] else {
                throw CoreAIInkling2Error.gpuFailure("V5 Stage 1 pass \(pass) missing outputs")
            }
            if drainPerStage {
                await stream.currentWorkCompleted()
                if let err = gpuErrors.error { throw err }
            }

            let s2Out = (pass == 2) ? t41 : (pass == 0 ? tScrs[2] : tScrs[3])
            let o2 = try encodePagedV5Stage1(
                function: fStage2[L]!,
                inputs: ["hidden": h1, "blocks": b1, "pos": posVal, "msgs": msgs2, "use_msg": um],
                bank: paged2[pass], chunkLen: L, outName: "tap_before_l17", outTensor: s2Out, to: stream
            )
            guard let h2 = o2["hidden_out"], let b2 = o2["blocks_out"],
                let nm1 = o2["next_msgs_s1"], let nm2 = o2["next_msgs_s2"]
            else {
                throw CoreAIInkling2Error.gpuFailure("V5 Stage 2 pass \(pass) missing outputs")
            }
            curH = h2; curB = b2; msgs1 = nm1; msgs2 = nm2
            // Half-chunk safety drain when L >= 512 with zeroDrainPrefill: cuts peak in-flight IOSurface scratch
            // in half (~5 GB vs ~10 GB) so 48 GB UMA never hits kIOGPUCommandBufferCallbackErrorOutOfMemory!
            if drainPerStage || drainEveryPair || (drainMidDecode && pass == 1) || (useMidChunkDrain && L >= 512 && pass == 1) {
                await stream.currentWorkCompleted()
                if let err = gpuErrors.error { throw err }
                if pass == 1 { tMidDrain = ContinuousClock.now }
            }
        }

        _ = try encodePagedV5Stage2(
            function: fStage3[L]!,
            inputs: ["hidden": curH, "blocks": curB, "pos": posVal],
            bank: p3, chunkLen: L, out1Name: "logits", out1Tensor: lgBuf, out2Name: "tap_48", out2Tensor: t48, to: stream
        )
        await stream.currentWorkCompleted()
        if let err = gpuErrors.error { throw err }
        let tGpuDone = ContinuousClock.now

        if autoCommit {
            if let gpuCommit = metalKVCommit, L >= 64, (pos & 63) == 0, (L & 63) == 0 {
                ensurePagedPoolHeadroom(forEndPos: pos + L)
                try gpuCommit.commitAllLLMBanksAndPackTaps(
                    on: commandQueue, banks: allPagedBanks, chunkLen: L, pos: pos, nKeep: L, taps: nil
                )
            } else {
                try commitAllPagedBanks(chunkLen: L, pos: pos, nKeep: L)
            }
        }
        let tCommitDone = ContinuousClock.now
        if profPrefill {
            let loadMs = (tStageLoadDone - tChunk0).milliseconds
            let h1Ms = useMidChunkDrain ? (tMidDrain - tStageLoadDone).milliseconds : 0.0
            let h2Ms = useMidChunkDrain ? (tGpuDone - tMidDrain).milliseconds : (tGpuDone - tStageLoadDone).milliseconds
            let comMs = (tCommitDone - tGpuDone).milliseconds
            let totMs = (tCommitDone - tChunk0).milliseconds
            print(String(format: "[prefill-prof] pos=%d L=%d load=%.2fms gpu_h1=%.2fms gpu_h2=%.2fms commit=%.2fms tot=%.2fms", pos, L, loadMs, h1Ms, h2Ms, comMs, totMs))
            fflush(stdout)
        }
        return (lgBuf, L >= 32 ? 1 : L)
    }

    /// Turbo V4 Zero-State External-KV 48-visit execution on `ComputeStream` (`0` CoreAI MutableViews!).
    /// For `L ∈ {1, 3, 4, 5, 7}`, all 8 stages chain zero-wait on ONE stream; for `L == 32`, drains per stage.
    private func runChunkV4(
        tokens: [Int],
        pos: Int,
        visionSplices: [(localIdx: Int, embRowOffset: Int)] = [],
        visionEmbeddings: [Float16]? = nil,
        autoCommit: Bool = true,
        tree: CoreAIVerifyTree? = nil
    ) async throws -> (logitsBuf: SharedMetalTensor, lOut: Int) {
        let L = tokens.count
        try await ensureV4StagesLoaded(for: L)
        guard let e0 = ext0, let e3 = ext3,
            let tBuf = tokBufs[L], let hBuf = hiddenInBufs[L],
            let zMsg = zeroMsgBufs[L], let lgBuf = logitsOutBufs[L],
            let t5 = tap5Bufs[L], let t23 = tap23Bufs[L], let t41 = tap41Bufs[L],
            let t48 = tap48Bufs[L], let tScrs = tapScratchBufs[L], tScrs.count == 4
        else {
            throw CoreAIInkling2Error.invalidState("Missing V4 buffers for chunk length \(L)")
        }

        let tPtr = tBuf.buffer.contents().assumingMemoryBound(to: Int32.self)
        for i in 0 ..< L { tPtr[i] = Int32(tokens[i]) }
        let activePos = v4VirtualQuestActive ? v4ActiveGlobPos : pos
        posBuf.buffer.contents().assumingMemoryBound(to: Int32.self)[0] = Int32(activePos)

        let isTree6 = (L == 6 && hasVerify6Tree)
        if isTree6 {
            let tr = tree ?? CoreAIVerifyTree.linear(tokens: tokens)
            let tp = treeTapsBuf.buffer.contents().assumingMemoryBound(to: Int32.self)
            let dp = treeDepthsBuf.buffer.contents().assumingMemoryBound(to: Int32.self)
            let mp = treeMasksBuf.buffer.contents().assumingMemoryBound(to: Int32.self)
            for i in 0 ..< 18 { tp[i] = tr.convTaps[i] }
            for i in 0 ..< 6 { dp[i] = tr.depths[i]; mp[i] = tr.ancMasks[i] }
        }

        let profEnc = ProcessInfo.processInfo.environment["INKLING2_PROFILE_ENCODE"] == "1"
        let tEnc0 = profEnc ? ContinuousClock.now : .now
        let stage0HiddenIn: InferenceFunction.AsyncValue
        if !visionSplices.isEmpty, let vEmb = visionEmbeddings {
            var embOutViews = InferenceFunction.AsyncMutableViews()
            var hMut = hBuf.makeAsyncMutableValue()
            embOutViews.insert(&hMut, for: "hidden")
            _ = try fEmbed[L]!.encode(inputs: ["token_ids": tBuf.makeAsyncValue()], outputViews: embOutViews, to: stream)
            await stream.currentWorkCompleted()
            let dst = hBuf.buffer.contents().assumingMemoryBound(to: Float16.self)
            vEmb.withUnsafeBufferPointer { src in
                for sp in visionSplices {
                    guard sp.localIdx >= 0, sp.localIdx < L,
                        sp.embRowOffset >= 0, (sp.embRowOffset + 1) * Self.hiddenSize <= vEmb.count
                    else { continue }
                    memcpy(dst.advanced(by: sp.localIdx * Self.hiddenSize), src.baseAddress!.advanced(by: sp.embRowOffset * Self.hiddenSize), Self.hiddenSize * 2)
                }
            }
            stage0HiddenIn = hBuf.makeAsyncValue()
        } else {
            let embOut = try fEmbed[L]!.encode(inputs: ["token_ids": tBuf.makeAsyncValue()], to: stream)
            guard let hVal = embOut["hidden"] else {
                throw CoreAIInkling2Error.gpuFailure("V4 Embed_\(L) missing hidden")
            }
            stage0HiddenIn = hVal
            if L >= 32 {
                await stream.currentWorkCompleted()
                if let err = gpuErrors.error { throw err }
            }
        }

        let posVal = posBuf.makeAsyncValue()
        var s0In: [String: InferenceFunction.AsyncValue] = ["hidden": stage0HiddenIn, "pos": posVal]
        if isTree6 {
            s0In["tree_taps"] = treeTapsBuf.makeAsyncValue()
            s0In["tree_depths"] = treeDepthsBuf.makeAsyncValue()
            s0In["tree_masks"] = treeMasksBuf.makeAsyncValue()
        }
        let o0 = try encodeStatelessStage1(
            function: fStage0[L]!, inputs: s0In,
            bank: e0, chunkLen: L, outName: "tap_5", outTensor: t5, to: stream
        )
        guard let preludeH = o0["hidden_out"], let preludeB = o0["blocks_out"] else {
            throw CoreAIInkling2Error.gpuFailure("V4 Stage 0 missing outputs")
        }
        if L >= 32 {
            await stream.currentWorkCompleted()
            if let err = gpuErrors.error { throw err }
        }

        var msgs1 = zMsg.makeAsyncValue()
        var msgs2 = zMsg.makeAsyncValue()
        var curH = preludeH
        var curB = preludeB
        for pass in 0 ..< 3 {
            let um = (pass == 0) ? useZeroBuf.makeAsyncValue() : useOneBuf.makeAsyncValue()
            let s1Out = (pass == 1) ? t23 : (pass == 0 ? tScrs[0] : tScrs[1])
            var s1In: [String: InferenceFunction.AsyncValue] = ["hidden": preludeH, "blocks": preludeB, "pos": posVal, "msgs": msgs1, "use_msg": um]
            if isTree6 {
                s1In["tree_taps"] = treeTapsBuf.makeAsyncValue()
                s1In["tree_depths"] = treeDepthsBuf.makeAsyncValue()
                s1In["tree_masks"] = treeMasksBuf.makeAsyncValue()
            }
            let o1 = try encodeStatelessStage1(
                function: fStage1[L]!, inputs: s1In,
                bank: ext1[pass], chunkLen: L, outName: "tap_before_l11", outTensor: s1Out, to: stream
            )
            guard let h1 = o1["hidden_out"], let b1 = o1["blocks_out"] else {
                throw CoreAIInkling2Error.gpuFailure("V4 Stage 1 pass \(pass) missing outputs")
            }
            if L >= 32 {
                await stream.currentWorkCompleted()
                if let err = gpuErrors.error { throw err }
            }

            let s2Out = (pass == 2) ? t41 : (pass == 0 ? tScrs[2] : tScrs[3])
            var s2In: [String: InferenceFunction.AsyncValue] = ["hidden": h1, "blocks": b1, "pos": posVal, "msgs": msgs2, "use_msg": um]
            if isTree6 {
                s2In["tree_taps"] = treeTapsBuf.makeAsyncValue()
                s2In["tree_depths"] = treeDepthsBuf.makeAsyncValue()
                s2In["tree_masks"] = treeMasksBuf.makeAsyncValue()
            }
            let o2 = try encodeStatelessStage1(
                function: fStage2[L]!, inputs: s2In,
                bank: ext2[pass], chunkLen: L, outName: "tap_before_l17", outTensor: s2Out, to: stream
            )
            guard let h2 = o2["hidden_out"], let b2 = o2["blocks_out"],
                let nm1 = o2["next_msgs_s1"], let nm2 = o2["next_msgs_s2"]
            else {
                throw CoreAIInkling2Error.gpuFailure("V4 Stage 2 pass \(pass) missing outputs")
            }
            curH = h2; curB = b2; msgs1 = nm1; msgs2 = nm2
            if L >= 32 {
                await stream.currentWorkCompleted()
                if let err = gpuErrors.error { throw err }
            }
        }

        var s3In: [String: InferenceFunction.AsyncValue] = ["hidden": curH, "blocks": curB, "pos": posVal]
        if isTree6 {
            s3In["tree_taps"] = treeTapsBuf.makeAsyncValue()
            s3In["tree_depths"] = treeDepthsBuf.makeAsyncValue()
            s3In["tree_masks"] = treeMasksBuf.makeAsyncValue()
        }
        _ = try encodeStatelessStage2(
            function: fStage3[L]!, inputs: s3In,
            bank: e3, chunkLen: L, out1Name: "logits", out1Tensor: lgBuf, out2Name: "tap_48", out2Tensor: t48, to: stream
        )
        let tEnc1 = profEnc ? ContinuousClock.now : .now
        await stream.currentWorkCompleted()
        if profEnc && L == 6 {
            let tWait1 = ContinuousClock.now
            let encMs = (tEnc1 - tEnc0).milliseconds
            let waitMs = (tWait1 - tEnc1).milliseconds
            fputs(String(format: "[PROF-V6] encode=%.2f ms  gpu_wait=%.2f ms  total=%.2f ms\n", encMs, waitMs, encMs + waitMs), stderr)
        }
        if let err = gpuErrors.error { throw err }

        if autoCommit {
            commitAllExtBanks(chunkLen: L, pos: pos, nKeep: L)
        }
        return (lgBuf, L >= 32 ? 1 : L)
    }

    /// Encodes the ENTIRE 48-visit transformer (`Embed -> Stage 0 -> [Stage 1 -> Stage 2]×3 -> Stage 3`)
    /// asynchronously on ONE `ComputeStream` with ZERO CPU-GPU intermediate copies!
    private func runChunk(
        tokens: [Int],
        pos: Int,
        longContextMode: LongContextMode? = nil,
        visionSplices: [(localIdx: Int, embRowOffset: Int)] = [],
        visionEmbeddings: [Float16]? = nil,
        autoCommit: Bool = true
    ) async throws -> (logitsBuf: SharedMetalTensor, lOut: Int) {
        if isPagedV5 {
            return try await runChunkV5(
                tokens: tokens, pos: pos, longContextMode: longContextMode ?? defaultLongContextMode,
                visionSplices: visionSplices, visionEmbeddings: visionEmbeddings, autoCommit: autoCommit
            )
        }
        if isStatelessV4 {
            return try await runChunkV4(
                tokens: tokens, pos: pos, visionSplices: visionSplices,
                visionEmbeddings: visionEmbeddings, autoCommit: autoCommit
            )
        }
        let L = tokens.count
        if L == 32 {
            return try await runChunkPrefill32(
                tokens: tokens, pos: pos, visionSplices: visionSplices, visionEmbeddings: visionEmbeddings
            )
        }
        guard let tBuf = tokBufs[L], let hBuf = hiddenInBufs[L],
            let zMsg = zeroMsgBufs[L], let lgBuf = logitsOutBufs[L],
            let t5 = tap5Bufs[L], let t23 = tap23Bufs[L], let t41 = tap41Bufs[L],
            let t48 = tap48Bufs[L], let tScrs = tapScratchBufs[L], tScrs.count == 4
        else {
            throw CoreAIInkling2Error.invalidState("Unsupported chunk length \(L)")
        }

        let tPtr = tBuf.buffer.contents().assumingMemoryBound(to: Int32.self)
        for i in 0 ..< L { tPtr[i] = Int32(tokens[i]) }
        let activePos = v4VirtualQuestActive ? v4ActiveGlobPos : pos
        posBuf.buffer.contents().assumingMemoryBound(to: Int32.self)[0] = Int32(activePos)

        // 1. Embed: chain returned AsyncValue directly into Stage 0 (zero wait!), or splice Vision ANE via shared MTLBuffer.
        let stage0HiddenIn: InferenceFunction.AsyncValue
        if !visionSplices.isEmpty, let vEmb = visionEmbeddings {
            var embOutViews = InferenceFunction.AsyncMutableViews()
            var hMut = hBuf.makeAsyncMutableValue()
            embOutViews.insert(&hMut, for: "hidden")
            _ = try fEmbed[L]!.encode(inputs: ["token_ids": tBuf.makeAsyncValue()], outputViews: embOutViews, to: stream)
            await stream.currentWorkCompleted()
            let dst = hBuf.buffer.contents().assumingMemoryBound(to: Float16.self)
            vEmb.withUnsafeBufferPointer { src in
                for sp in visionSplices {
                    guard sp.localIdx >= 0, sp.localIdx < L,
                        sp.embRowOffset >= 0, (sp.embRowOffset + 1) * Self.hiddenSize <= vEmb.count
                    else { continue }
                    memcpy(
                        dst.advanced(by: sp.localIdx * Self.hiddenSize),
                        src.baseAddress!.advanced(by: sp.embRowOffset * Self.hiddenSize),
                        Self.hiddenSize * 2
                    )
                }
            }
            stage0HiddenIn = hBuf.makeAsyncValue()
        } else {
            let embOut = try fEmbed[L]!.encode(inputs: ["token_ids": tBuf.makeAsyncValue()], to: stream)
            guard let hVal = embOut["hidden"] else {
                throw CoreAIInkling2Error.gpuFailure("Embed missing hidden output")
            }
            stage0HiddenIn = hVal
            if L == 32 {
                await stream.currentWorkCompleted()
                if let err = gpuErrors.error { throw err }
            }
        }

        let posVal = posBuf.makeAsyncValue()
        // 2. Stage 0 (L0..L5)
        let o0 = try encodeWithBank1(
            function: fStage0[L]!,
            inputs: ["hidden": stage0HiddenIn, "pos": posVal],
            bank: st0!, outName: "tap_5", outTensor: t5, to: stream
        )
        guard let preludeH = o0["hidden_out"], let preludeB = o0["blocks_out"] else {
            throw CoreAIInkling2Error.gpuFailure("Stage 0 missing outputs")
        }
        if L == 32 {
            await stream.currentWorkCompleted()
            if let err = gpuErrors.error { throw err }
        }

        // 3. Looped Core: 3 passes of Stage 1 (L6..L11) -> Stage 2 (L12..L17) chained directly on ComputeStream!
        var msgs1 = zMsg.makeAsyncValue()
        var msgs2 = zMsg.makeAsyncValue()
        var curH = preludeH
        var curB = preludeB
        for pass in 0 ..< 3 {
            let um = (pass == 0) ? useZeroBuf.makeAsyncValue() : useOneBuf.makeAsyncValue()
            let s1Out = (pass == 1) ? t23 : (pass == 0 ? tScrs[0] : tScrs[1])
            let o1 = try encodeWithBank1(
                function: fStage1[L]!,
                inputs: ["hidden": preludeH, "blocks": preludeB, "pos": posVal, "msgs": msgs1, "use_msg": um],
                bank: st1[pass], outName: "tap_before_l11", outTensor: s1Out, to: stream
            )
            guard let h1 = o1["hidden_out"], let b1 = o1["blocks_out"] else {
                throw CoreAIInkling2Error.gpuFailure("Stage 1 pass \(pass) missing outputs")
            }
            if L == 32 {
                await stream.currentWorkCompleted()
                if let err = gpuErrors.error { throw err }
            }

            let s2Out = (pass == 2) ? t41 : (pass == 0 ? tScrs[2] : tScrs[3])
            let o2 = try encodeWithBank1(
                function: fStage2[L]!,
                inputs: ["hidden": h1, "blocks": b1, "pos": posVal, "msgs": msgs2, "use_msg": um],
                bank: st2[pass], outName: "tap_before_l17", outTensor: s2Out, to: stream
            )
            guard let h2 = o2["hidden_out"], let b2 = o2["blocks_out"],
                let nm1 = o2["next_msgs_s1"], let nm2 = o2["next_msgs_s2"]
            else {
                throw CoreAIInkling2Error.gpuFailure("Stage 2 pass \(pass) missing outputs")
            }
            curH = h2; curB = b2; msgs1 = nm1; msgs2 = nm2
            if L == 32 {
                await stream.currentWorkCompleted()
                if let err = gpuErrors.error { throw err }
            }
        }

        // 4. Stage 3 (L18..L23 + Final AttnRes + Norm + Q8 LM Head FP32 softcap 30.0)
        _ = try encodeWithBank2(
            function: fStage3[L]!,
            inputs: ["hidden": curH, "blocks": curB, "pos": posVal],
            bank: st3!, out1Name: "logits", out1Tensor: lgBuf, out2Name: "tap_48", out2Tensor: t48, to: stream
        )

        await stream.currentWorkCompleted()
        if let err = gpuErrors.error { throw err }
        return (lgBuf, L == 32 ? 1 : L)
    }

    private func packTaps(fromChunkLen L: Int, startRow: Int, count C: Int, into dst: SharedMetalTensor) {
        let srcs = [tap5Bufs[L]!, tap23Bufs[L]!, tap41Bufs[L]!, tap48Bufs[L]!]
        let rowBytes = Self.hiddenSize * 2
        let copyBytes = C * rowBytes
        let dstBase = dst.buffer.contents()
        for ti in 0 ..< 4 {
            memcpy(
                dstBase.advanced(by: ti * copyBytes),
                srcs[ti].buffer.contents().advanced(by: startRow * rowBytes),
                copyBytes
            )
        }
    }

    private func captureLast4Taps(fromChunkLen L: Int, rowIdx: Int? = nil) {
        let row = rowIdx ?? (L - 1)
        let rowBytes = Self.hiddenSize * 2
        let srcs = [tap5Bufs[L]!, tap23Bufs[L]!, tap41Bufs[L]!, tap48Bufs[L]!]
        var out = [Float16](repeating: 0, count: 4 * Self.hiddenSize)
        out.withUnsafeMutableBytes { dst in
            for ti in 0 ..< 4 {
                memcpy(
                    dst.baseAddress!.advanced(by: ti * rowBytes),
                    srcs[ti].buffer.contents().advanced(by: row * rowBytes),
                    rowBytes
                )
            }
        }
        self.last4Taps = out
    }

    private func ingestDSpark(count C: Int, ctxPos: Int) async throws {
        guard let fn = fDSparkIngest[C], let tBuf = dsTapsBufs[C] else { return }
        dsPosBuf.buffer.contents().assumingMemoryBound(to: Int32.self)[0] = Int32(ctxPos)
        if isDFlash2 {
            guard let dfB = dflash2Bank, let nkBuf = dfB.newKBufs[C], let nvBuf = dfB.newVBufs[C] else { return }
            var outViews = InferenceFunction.AsyncMutableViews()
            var vNK = nkBuf.makeAsyncMutableValue()
            var vNV = nvBuf.makeAsyncMutableValue()
            outViews.insert(&vNK, for: "new_k")
            outViews.insert(&vNV, for: "new_v")
            let dfStream = (isStatelessV4 && !isPagedV5) ? auxStream : stream
            _ = try fn.encode(
                inputs: ["taps": tBuf.makeAsyncValue(), "ctx_pos": dsPosBuf.makeAsyncValue()],
                outputViews: consume outViews, to: dfStream
            )
            await dfStream.currentWorkCompleted()
            if let err = gpuErrors.error { throw err }
            dfB.commit(count: C, ctxPos: ctxPos)
            dsparkPosition = ctxPos + C
            return
        }
        if isPagedV5 {
            guard let pDS = pagedDSpark, let nkBuf = pDS.newKBufs[C], let nvBuf = pDS.newVBufs[C] else { return }
            if C >= 32 && !useGPUKVCommit {
                var outViews = InferenceFunction.MutableViews()
                nkBuf.insertMutableView(into: &outViews, for: "new_k")
                outViews = _unsafeEscapeMutableViews(consume outViews)
                nvBuf.insertMutableView(into: &outViews, for: "new_v")
                _ = try await fn.run(
                    inputs: ["taps": tBuf.copyToNDArray(), "ctx_pos": dsPosBuf.copyToNDArray()],
                    outputViews: _unsafeEscapeMutableViews(consume outViews)
                )
            } else {
                var outViews = InferenceFunction.AsyncMutableViews()
                var vNK = nkBuf.makeAsyncMutableValue()
                var vNV = nvBuf.makeAsyncMutableValue()
                outViews.insert(&vNK, for: "new_k")
                outViews.insert(&vNV, for: "new_v")
                _ = try fn.encode(
                    inputs: ["taps": tBuf.makeAsyncValue(), "ctx_pos": dsPosBuf.makeAsyncValue()],
                    outputViews: consume outViews, to: stream
                )
                await stream.currentWorkCompleted()
                if let err = gpuErrors.error { throw err }
            }
            if let gpuCommit = metalKVCommit, C >= 64, (ctxPos & 63) == 0, (C & 63) == 0 {
                try gpuCommit.commitDSparkBank(on: commandQueue, dsBank: pDS, count: C, ctxPos: ctxPos)
            } else {
                try pDS.commit(count: C, ctxPos: ctxPos)
            }
            dsparkPosition = ctxPos + C
            return
        }
        if isStatelessV4 {
            guard let extDS = extDSpark, let nkBuf = extDS.newKBufs[C], let nvBuf = extDS.newVBufs[C] else { return }
            if C == 32 {
                var outViews = InferenceFunction.MutableViews()
                nkBuf.insertMutableView(into: &outViews, for: "new_k")
                outViews = _unsafeEscapeMutableViews(consume outViews)
                nvBuf.insertMutableView(into: &outViews, for: "new_v")
                _ = try await fn.run(
                    inputs: ["taps": tBuf.copyToNDArray(), "ctx_pos": dsPosBuf.copyToNDArray()],
                    outputViews: _unsafeEscapeMutableViews(consume outViews)
                )
            } else {
                var outViews = InferenceFunction.AsyncMutableViews()
                var vNK = nkBuf.makeAsyncMutableValue()
                var vNV = nvBuf.makeAsyncMutableValue()
                outViews.insert(&vNK, for: "new_k")
                outViews.insert(&vNV, for: "new_v")
                _ = try fn.encode(
                    inputs: ["taps": tBuf.makeAsyncValue(), "ctx_pos": dsPosBuf.makeAsyncValue()],
                    outputViews: consume outViews, to: stream
                )
                await stream.currentWorkCompleted()
                if let err = gpuErrors.error { throw err }
            }
            extDS.commit(count: C, ctxPos: ctxPos)
            dsparkPosition = ctxPos + C
            return
        }
        guard let stDS = stDSpark else { return }
        if C == 32 {
            // Bypass CoreAI 3610.5.3 ComputeStream.encode L=32 stall (~580 ms -> 2.2 ms, 260x speedup!)
            _ = try await runWithBankSync1(
                function: fn,
                inputs: ["taps": tBuf.copyToNDArray(), "ctx_pos": dsPosBuf.copyToNDArray()],
                bank: stDS, outName: "last_feat", outTensor: dsLastFeatScratch
            )
            dsparkPosition = ctxPos + C
            return
        }
        _ = try encodeWithBank1(
            function: fn,
            inputs: ["taps": tBuf.makeAsyncValue(), "ctx_pos": dsPosBuf.makeAsyncValue()],
            bank: stDS, outName: "last_feat", outTensor: dsLastFeatScratch, to: stream
        )
        await stream.currentWorkCompleted()
        if let err = gpuErrors.error { throw err }
        dsparkPosition = ctxPos + C
    }

    private func proposeDFlash2(depth B: Int, count C: Int, ctxPos: Int, anchorToken: Int, adaptive: Bool = false) async throws -> [Int] {
        // V4.6 (H2a): use fast 3-row head `propose3_c{C}` when explicitly running fixed b=3!
        let useFast3 = (!adaptive || !df2AdaptiveB7) && B == 3 && fDSparkProposeV4[30 + C] != nil
        let fnOpt = useFast3 ? fDSparkProposeV4[30 + C] : fDSparkPropose[C]
        let outB = useFast3 ? 3 : 7
        guard let dfB = dflash2Bank, let fn = fnOpt,
            let tBuf = dsTapsBufs[C], let tok1 = tokBufs[1],
            let draftBuf = dsDraftOutBufsV4[outB],
            let nkBuf = dfB.newKBufs[C], let nvBuf = dfB.newVBufs[C]
        else {
            throw CoreAIInkling2Error.invalidState("DFlash 2 missing entrypoint propose\(useFast3 ? "3" : "")_c\(C)")
        }
        tok1.buffer.contents().assumingMemoryBound(to: Int32.self)[0] = Int32(anchorToken)
        dsAnchorIdBuf.buffer.contents().assumingMemoryBound(to: Int32.self)[0] = Int32(anchorToken)
        dsPosBuf.buffer.contents().assumingMemoryBound(to: Int32.self)[0] = Int32(ctxPos)

        let dfStream = (isStatelessV4 && !isPagedV5) ? auxStream : stream
        let embOut = try fEmbed[1]!.encode(inputs: ["token_ids": tok1.makeAsyncValue()], to: dfStream)
        guard let ancEmb = embOut["hidden"] else {
            throw CoreAIInkling2Error.gpuFailure("DFlash 2 Embed missing anchor hidden")
        }
        let dfInputs: [String: InferenceFunction.AsyncValue] = [
            "taps": tBuf.makeAsyncValue(),
            "ctx_pos": dsPosBuf.makeAsyncValue(),
            "anchor_emb": ancEmb,
            "anchor_id": dsAnchorIdBuf.makeAsyncValue(),
            "df_kv_swa": dfB.dfKvSwa.makeAsyncValue(),
        ]
        var vDr = draftBuf.makeAsyncMutableValue()
        var vNK = nkBuf.makeAsyncMutableValue()
        var vNV = nvBuf.makeAsyncMutableValue()
        if !useFast3 && hasDf2Conf {
            var vConf = df2ConfBuf.makeAsyncMutableValue()
            var outViews = InferenceFunction.AsyncMutableViews()
            outViews.insert(&vDr, for: "draft_tokens")
            outViews.insert(&vConf, for: "conf")
            outViews.insert(&vNK, for: "new_k")
            outViews.insert(&vNV, for: "new_v")
            _ = try fn.encode(inputs: dfInputs, outputViews: consume outViews, to: dfStream)
        } else {
            var outViews = InferenceFunction.AsyncMutableViews()
            outViews.insert(&vDr, for: "draft_tokens")
            outViews.insert(&vNK, for: "new_k")
            outViews.insert(&vNV, for: "new_v")
            _ = try fn.encode(inputs: dfInputs, outputViews: consume outViews, to: dfStream)
        }
        await dfStream.currentWorkCompleted()
        if let err = gpuErrors.error { throw err }
        dfB.commit(count: C, ctxPos: ctxPos)
        dsparkPosition = ctxPos + C
        let outPtr = draftBuf.buffer.contents().assumingMemoryBound(to: Int32.self)
        // Law #20 (E-047d/H7): Chain-Rule confidence-gated adaptive b in {3, 7} (AUC=0.8851, 0.000 ms!)
        let chosenB: Int
        if adaptive && df2AdaptiveB7 && !useFast3 {
            let conf = df2ConfBuf.buffer.contents().assumingMemoryBound(to: Float.self)[0]
            chosenB = (conf >= df2AdaptiveTau) ? 7 : 3
        } else {
            chosenB = min(B, outB)
        }
        var out: [Int] = []
        out.reserveCapacity(chosenB)
        for i in 0 ..< chosenB { out.append(Int(outPtr[i])) }
        return out
    }

    /// E-061/E-063e DFlash 2 Tree-W6 Proposal: runs `propose_tree_c{C}` (5-row draft head + GPU Markov tables)
    /// and overlaps optional CPU work (`whileGPU`, e.g. `commitAllExtBanksTree`) while GPU executes DFlash 2!
    private func proposeDFlash2Tree6(
        count C: Int,
        ctxPos: Int,
        anchorToken: Int,
        whileGPU: (() -> Void)? = nil
    ) async throws -> CoreAIVerifyTree {
        guard let dfB = dflash2Bank, let fn = fDSparkProposeV4[50 + C],
            let tBuf = dsTapsBufs[C], let tok1 = tokBufs[1],
            let nkBuf = dfB.newKBufs[C], let nvBuf = dfB.newVBufs[C]
        else {
            whileGPU?()
            throw CoreAIInkling2Error.invalidState("DFlash 2 V4.9 missing entrypoint propose_tree_c\(C)")
        }
        tok1.buffer.contents().assumingMemoryBound(to: Int32.self)[0] = Int32(anchorToken)
        dsAnchorIdBuf.buffer.contents().assumingMemoryBound(to: Int32.self)[0] = Int32(anchorToken)
        dsPosBuf.buffer.contents().assumingMemoryBound(to: Int32.self)[0] = Int32(ctxPos)

        let profEnc = ProcessInfo.processInfo.environment["INKLING2_PROFILE_ENCODE"] == "1"
        let tDf0 = profEnc ? ContinuousClock.now : .now
        let dfStream = (isStatelessV4 && !isPagedV5) ? auxStream : stream
        let embOut = try fEmbed[1]!.encode(inputs: ["token_ids": tok1.makeAsyncValue()], to: dfStream)
        guard let ancEmb = embOut["hidden"] else {
            whileGPU?()
            throw CoreAIInkling2Error.gpuFailure("DFlash 2 Tree Embed missing anchor hidden")
        }
        let dfInputs: [String: InferenceFunction.AsyncValue] = [
            "taps": tBuf.makeAsyncValue(),
            "ctx_pos": dsPosBuf.makeAsyncValue(),
            "anchor_emb": ancEmb,
            "anchor_id": dsAnchorIdBuf.makeAsyncValue(),
            "df_kv_swa": dfB.dfKvSwa.makeAsyncValue(),
        ]
        var vCands = df2TreeCandsBuf.makeAsyncMutableValue()
        var vLp0 = df2TreeLogp0Buf.makeAsyncMutableValue()
        var vLpMat = df2TreeLogpMatBuf.makeAsyncMutableValue()
        var vNK = nkBuf.makeAsyncMutableValue()
        var vNV = nvBuf.makeAsyncMutableValue()
        var outViews = InferenceFunction.AsyncMutableViews()
        outViews.insert(&vCands, for: "cands")
        outViews.insert(&vLp0, for: "logp0")
        outViews.insert(&vLpMat, for: "logp_mat")
        outViews.insert(&vNK, for: "new_k")
        outViews.insert(&vNV, for: "new_v")
        _ = try fn.encode(inputs: dfInputs, outputViews: consume outViews, to: dfStream)
        let tDf1 = profEnc ? ContinuousClock.now : .now
        // Overlap previous round's 48-layer KV/conv/Virtual-Quest CPU commit with DFlash 2 GPU execution!
        whileGPU?()
        await dfStream.currentWorkCompleted()
        if profEnc {
            let tDf2 = ContinuousClock.now
            let encMs = (tDf1 - tDf0).milliseconds
            let waitMs = (tDf2 - tDf1).milliseconds
            fputs(String(format: "[PROF-DF2 c=%d] encode=%.2f ms  gpu_wait=%.2f ms  total=%.2f ms\n", C, encMs, waitMs, encMs + waitMs), stderr)
        }
        if let err = gpuErrors.error { throw err }
        dfB.commit(count: C, ctxPos: ctxPos)
        dsparkPosition = ctxPos + C
        return CoreAIVerifyTree.buildBestFirst(
            anchorToken: anchorToken,
            cands: df2TreeCandsBuf.buffer.contents().assumingMemoryBound(to: Int32.self),
            logp0: df2TreeLogp0Buf.buffer.contents().assumingMemoryBound(to: Float.self),
            logpMat: df2TreeLogpMatBuf.buffer.contents().assumingMemoryBound(to: Float.self),
            width: 6, maxDepth: 5, maxBranch: 3
        )
    }

    private func proposeDSparkV5(depth B: Int, count C: Int, ctxPos: Int, anchorToken: Int) async throws -> [Int] {
        guard let pDS = pagedDSpark, let fn = fDSparkProposeV4[B * 10 + C],
            let tBuf = dsTapsBufs[C], let tok1 = tokBufs[1],
            let draftBuf = dsDraftOutBufsV4[B],
            let nkBuf = pDS.newKBufs[C], let nvBuf = pDS.newVBufs[C]
        else {
            throw CoreAIInkling2Error.invalidState("DSpark V5 missing entrypoint propose_b\(B)_c\(C)")
        }
        tok1.buffer.contents().assumingMemoryBound(to: Int32.self)[0] = Int32(anchorToken)
        dsAnchorIdBuf.buffer.contents().assumingMemoryBound(to: Int32.self)[0] = Int32(anchorToken)
        dsPosBuf.buffer.contents().assumingMemoryBound(to: Int32.self)[0] = Int32(ctxPos)

        let embOut = try fEmbed[1]!.encode(inputs: ["token_ids": tok1.makeAsyncValue()], to: stream)
        guard let ancEmb = embOut["hidden"] else {
            throw CoreAIInkling2Error.gpuFailure("V5 Embed missing anchor hidden")
        }
        var outViews = InferenceFunction.AsyncMutableViews()
        var vDr = draftBuf.makeAsyncMutableValue()
        var vNK = nkBuf.makeAsyncMutableValue()
        var vNV = nvBuf.makeAsyncMutableValue()
        outViews.insert(&vDr, for: "draft_tokens")
        outViews.insert(&vNK, for: "new_k")
        outViews.insert(&vNV, for: "new_v")
        _ = try fn.encode(
            inputs: [
                "taps": tBuf.makeAsyncValue(),
                "ctx_pos": dsPosBuf.makeAsyncValue(),
                "anchor_emb": ancEmb,
                "anchor_id": dsAnchorIdBuf.makeAsyncValue(),
                "ds_kv_swa": pDS.dsKvSwa.makeAsyncValue(),
                "ds_kv_glob_q8": pDS.globPool.kvGlobQ8.makeAsyncValue(),
                "ds_kv_glob_sc": pDS.globPool.kvGlobSc.makeAsyncValue(),
                "ds_page_table": pDS.globPool.pageTableBuf.makeAsyncValue(),
            ],
            outputViews: consume outViews, to: stream
        )
        await stream.currentWorkCompleted()
        if let err = gpuErrors.error { throw err }
        try pDS.commit(count: C, ctxPos: ctxPos)
        dsparkPosition = ctxPos + C
        let outPtr = draftBuf.buffer.contents().assumingMemoryBound(to: Int32.self)
        var out: [Int] = []
        out.reserveCapacity(B)
        for i in 0 ..< B { out.append(Int(outPtr[i])) }
        return out
    }

    private func proposeDSparkV4(depth B: Int, count C: Int, ctxPos: Int, anchorToken: Int) async throws -> [Int] {
        guard let extDS = extDSpark, let fn = fDSparkProposeV4[B * 10 + C],
            let tBuf = dsTapsBufs[C], let tok1 = tokBufs[1],
            let draftBuf = dsDraftOutBufsV4[B],
            let nkBuf = extDS.newKBufs[C], let nvBuf = extDS.newVBufs[C]
        else {
            throw CoreAIInkling2Error.invalidState("DSpark V4 missing entrypoint propose_b\(B)_c\(C)")
        }
        tok1.buffer.contents().assumingMemoryBound(to: Int32.self)[0] = Int32(anchorToken)
        dsAnchorIdBuf.buffer.contents().assumingMemoryBound(to: Int32.self)[0] = Int32(anchorToken)
        dsPosBuf.buffer.contents().assumingMemoryBound(to: Int32.self)[0] = Int32(ctxPos)

        let embOut = try fEmbed[1]!.encode(inputs: ["token_ids": tok1.makeAsyncValue()], to: stream)
        guard let ancEmb = embOut["hidden"] else {
            throw CoreAIInkling2Error.gpuFailure("V4 Embed missing anchor hidden")
        }
        var outViews = InferenceFunction.AsyncMutableViews()
        var vDr = draftBuf.makeAsyncMutableValue()
        var vNK = nkBuf.makeAsyncMutableValue()
        var vNV = nvBuf.makeAsyncMutableValue()
        outViews.insert(&vDr, for: "draft_tokens")
        outViews.insert(&vNK, for: "new_k")
        outViews.insert(&vNV, for: "new_v")
        _ = try fn.encode(
            inputs: [
                "taps": tBuf.makeAsyncValue(),
                "ctx_pos": dsPosBuf.makeAsyncValue(),
                "anchor_emb": ancEmb,
                "anchor_id": dsAnchorIdBuf.makeAsyncValue(),
                "ds_kv_swa": extDS.dsKvSwa.makeAsyncValue(),
                "ds_kv_glob": extDS.dsKvGlob.makeAsyncValue(),
            ],
            outputViews: consume outViews, to: stream
        )
        await stream.currentWorkCompleted()
        if let err = gpuErrors.error { throw err }
        extDS.commit(count: C, ctxPos: ctxPos)
        dsparkPosition = ctxPos + C
        let outPtr = draftBuf.buffer.contents().assumingMemoryBound(to: Int32.self)
        var out: [Int] = []
        out.reserveCapacity(B)
        for i in 0 ..< B { out.append(Int(outPtr[i])) }
        return out
    }

    private func proposeDSpark(count C: Int, ctxPos: Int, anchorToken: Int) async throws -> [Int] {
        guard let stDS = stDSpark, let fn = fDSparkPropose[C], let tBuf = dsTapsBufs[C],
            let tok1 = tokBufs[1]
        else {
            throw CoreAIInkling2Error.invalidState("DSpark not loaded")
        }
        tok1.buffer.contents().assumingMemoryBound(to: Int32.self)[0] = Int32(anchorToken)
        dsAnchorIdBuf.buffer.contents().assumingMemoryBound(to: Int32.self)[0] = Int32(anchorToken)
        dsPosBuf.buffer.contents().assumingMemoryBound(to: Int32.self)[0] = Int32(ctxPos)

        // Chain Embed(anchor) -> DSpark propose_c{C} asynchronously on ComputeStream!
        let embOut = try fEmbed[1]!.encode(inputs: ["token_ids": tok1.makeAsyncValue()], to: stream)
        guard let ancEmb = embOut["hidden"] else {
            throw CoreAIInkling2Error.gpuFailure("Embed missing anchor hidden")
        }
        _ = try encodeWithBank1(
            function: fn,
            inputs: [
                "taps": tBuf.makeAsyncValue(),
                "ctx_pos": dsPosBuf.makeAsyncValue(),
                "anchor_emb": ancEmb,
                "anchor_id": dsAnchorIdBuf.makeAsyncValue(),
            ],
            bank: stDS, outName: "draft_tokens", outTensor: dsDraftOutBuf, to: stream
        )
        await stream.currentWorkCompleted()
        if let err = gpuErrors.error { throw err }
        dsparkPosition = ctxPos + C
        let outPtr = dsDraftOutBuf.buffer.contents().assumingMemoryBound(to: Int32.self)
        return [Int(outPtr[0]), Int(outPtr[1])]
    }

    /// Prefills a token sequence (with optional Vision ANE embeddings) using `prefill32 -> verify3 -> decode` tiling.
    /// When `prepareForDSpark` is true, ingests `0 ..< N-1` into DSpark and keeps token `N-1`'s taps in `last4Taps`.
    @discardableResult
    public func prefill(
        tokenIds: [Int],
        visionEmbeddings: [Float16]? = nil,
        prepareForDSpark: Bool = false,
        startPos: Int = 0,
        preferredTailLen: Int = 4,
        longContextMode: LongContextMode? = nil,
        allowSecondary16: Bool = true
    ) async throws -> (firstToken: Int, logits: [Float], prefillMs: Double) {
        let t0 = ContinuousClock.now
        if startPos == 0 {
            reset()
            recordTapsEnabled = (ProcessInfo.processInfo.environment["INKLING2_DUMP_TAPS_DIR"] != nil)
            recordedTaps = [[], [], [], []]
        }
        let total = tokenIds.count
        guard total > startPos else {
            throw CoreAIInkling2Error.invalidState("Empty prompt or startPos >= total")
        }
        guard total <= globalKVCap else {
            throw CoreAIInkling2Error.invalidState("Prompt length \(total) exceeds globalKVCap \(globalKVCap)")
        }

        // Pre-compute global image token offsets if VLM embeddings are provided
        var imgOffsetByGlobalPos: [Int: Int] = [:]
        if visionEmbeddings != nil {
            var imgIdx = 0
            for (gIdx, tid) in tokenIds.enumerated() where tid == CoreAIPromptBuilder.imageTokenId {
                imgOffsetByGlobalPos[gIdx] = imgIdx
                imgIdx += 1
            }
        }

        var pos = startPos
        var lastLgBuf: SharedMetalTensor = logitsOutBufs[1]!
        var lastLogitRowIdx = 0
        var lastTapRowIdx = 0
        var lastChunkLen = 1

        // E-059: Engage Pure Core AI Virtual-Quest pool when prompt exceeds physical V4 kvGlobCap (16K/8K)
        let hasVirtualFinalRefresh: Bool = {
            guard isStatelessV4 && !isPagedV5 && total > v4GlobalKVCap - 256 && v4VirtualMaxContext >= total else {
                return false
            }
            v4VirtualQuestActive = true
            v4ActiveGlobPos = startPos
            return true
        }()
        let loopEnd = hasVirtualFinalRefresh ? (total - 1) : total

        let has16 = isStatelessV4 && supportedLens.contains(16)
        // E-042d/E-043c: keep <512-tok prompts & code edits inside resident {L=4, L=16} (0 eviction -> full 130-155 tok/s Copy Lane!)
        // E-066 (Law #29): Trigger prefill256 only on >= 768 uncached tokens (e.g., cold 2.4K+ agent system prompts).
        // Multi-turn APC deltas (< 768 tok, including ANE Vision + tool results) stay 100% inside resident L=6 with
        // zero function swaps, 0.0 MB IOAccelerator growth, and ~24.9 GB AGX inuse (0 kernel IOGPU OOM faults).
        let v4PrefillMinTokens: Int = {
            if let s = ProcessInfo.processInfo.environment["INKLING2_V4_PREFILL_THRESHOLD"], let v = Int(s), v >= prefillChunkLen {
                return v
            }
            return max(prefillChunkLen, 768)
        }()
        let usePrefillBulk = (isPagedV5 || isStatelessV4) && supportedLens.contains(prefillChunkLen)
            && prefillChunkLen >= 128 && (loopEnd - startPos >= (isPagedV5 ? 512 : v4PrefillMinTokens))
        let canPadTailV4 = isStatelessV4 && preferredTailLen > 1 && supportedLens.contains(preferredTailLen)
        while pos < loopEnd {
            let rem = loopEnd - pos
            let L: Int
            let nReal: Int
            if usePrefillBulk && rem >= prefillChunkLen {
                L = prefillChunkLen; nReal = prefillChunkLen
            } else if usePrefillBulk && hasMidPrefill256 && (rem >= 512 || (rem >= 256 && fStage0[256] != nil)) {
                L = 256; nReal = 256
            } else if canPadTailV4 {
                // Zero-Eviction Prefill Tail:
                // - If useFastTail16 is enabled and rem >= 48, temporarily swap tiny L=4 <-> L=16 while keeping L=1024 pinned!
                // - Otherwise finish tails with L=4 (zero evictions) or {L=16, L=4} on short chats < 1024.
                let tailL = preferredTailLen
                let preservePrefill1024 = isPagedV5 && (prefillChunkLen >= 512) && !hasMidPrefill256 && (fStage0[prefillChunkLen] != nil)
                // Law #22: In strict single-slot mode (e.g., --draft-depth 3 or 7 on V4.6), NEVER lazy-load L=16
                // during prefill, otherwise {L=4, L=16} duplicates 34 GB GPU weight residency and collapses decode 2-3x!
                let allowTail16 = allowSecondary16 && has16 && (!preservePrefill1024 || (useFastTail16 && rem >= 48))
                if allowTail16 && rem >= 16 {
                    L = 16; nReal = 16
                } else if allowSecondary16 && !has16 && !isPagedV5 && rem > 64 {
                    L = 32; nReal = 32
                } else if rem > tailL {
                    L = tailL; nReal = tailL
                } else if pos + tailL <= globalKVCap {
                    L = tailL; nReal = rem
                } else {
                    L = 1; nReal = 1
                }
            } else if isStatelessV4 {
                let tailL = supportedLens.contains(preferredTailLen) ? preferredTailLen : 4
                let allow16 = allowSecondary16 && has16
                if prepareForDSpark && hasDSpark {
                    if allow16 && rem > 16 { L = 16 }
                    else if allowSecondary16 && !has16 && !isPagedV5 && rem > 64 { L = 32 }
                    else if tailL > 1 && rem > tailL { L = tailL }
                    else { L = 1 }
                } else {
                    if allow16 && rem >= 16 { L = 16 }
                    else if allowSecondary16 && !has16 && !isPagedV5 && rem >= 64 { L = 32 }
                    else if tailL > 1 && rem >= tailL { L = tailL }
                    else { L = 1 }
                }
                nReal = L
            } else if prepareForDSpark && hasDSpark {
                if rem > 32 { L = 32 }
                else if rem > 3 { L = 3 }
                else { L = 1 }
                nReal = L
            } else {
                L = rem >= 32 ? 32 : (rem >= 3 ? 3 : 1)
                nReal = L
            }

            let isPaddedTail = (nReal < L)
            var chunkToks = Array(tokenIds[pos ..< (pos + nReal)])
            if isPaddedTail {
                chunkToks.append(contentsOf: Array(repeating: 0, count: L - nReal))
            }
            var splices: [(Int, Int)] = []
            if !imgOffsetByGlobalPos.isEmpty {
                for localI in 0 ..< nReal {
                    if let imgRow = imgOffsetByGlobalPos[pos + localI] {
                        splices.append((localI, imgRow))
                    }
                }
            }
            let (lgBuf, lOut) = try await runChunk(
                tokens: chunkToks, pos: pos, longContextMode: longContextMode,
                visionSplices: splices, visionEmbeddings: visionEmbeddings,
                autoCommit: !isPaddedTail
            )
            if isPaddedTail {
                if isPagedV5 {
                    try commitAllPagedBanks(chunkLen: L, pos: pos, nKeep: nReal)
                } else {
                    commitAllExtBanks(chunkLen: L, pos: pos, nKeep: nReal)
                }
            }
            lastLgBuf = lgBuf
            lastLogitRowIdx = (L >= 32) ? (lOut - 1) : (nReal - 1)
            lastTapRowIdx = nReal - 1
            lastChunkLen = L
            if recordTapsEnabled {
                appendChunkTaps(fromChunkLen: L, count: nReal, to: &recordedTaps)
            }
            if hasVirtualFinalRefresh && (pos + nReal > loopEnd - 24) {
                let sRow = max(0, (loopEnd - 24) - pos)
                recordRecentPrefillTaps(chunkLen: L, startRow: sRow, endRow: nReal)
            }

            // Ingest committed prompt taps into DSpark / DFlash 2 (holding back ONLY the very final prompt token!).
            // DFlash 2 has pure SWA-2048 -> skip 0 ..< max(0, total - 1 - 2048) completely (0 overhead on 510K of 512K prompts!).
            if prepareForDSpark && hasDSpark {
                let tDs0 = ContinuousClock.now
                let nIng = (pos + nReal < total) ? nReal : (nReal - 1)
                if nIng > 0 {
                    let dfMinPos = isDFlash2 ? max(0, (total - 1) - DFlash2SwaBank.swaCap) : 0
                    let startOff = max(0, dfMinPos - pos)
                    if startOff >= nIng {
                        dsparkPosition = pos + nIng
                    } else if startOff == 0, fDSparkIngest[nIng] != nil, let dst = dsTapsBufs[nIng] {
                        let tPk0 = ContinuousClock.now
                        if let gpuCommit = metalKVCommit, nIng >= 64 {
                            try gpuCommit.pack4Taps(
                                on: commandQueue,
                                t5: tap5Bufs[L]!, t23: tap23Bufs[L]!, t41: tap41Bufs[L]!, t48: tap48Bufs[L]!,
                                dst: dst, startRow: 0, count: nIng
                            )
                        } else {
                            packTaps(fromChunkLen: L, startRow: 0, count: nIng, into: dst)
                        }
                        let pkMs = (ContinuousClock.now - tPk0).milliseconds
                        let tIn0 = ContinuousClock.now
                        try await ingestDSpark(count: nIng, ctxPos: pos)
                        let inMs = (ContinuousClock.now - tIn0).milliseconds
                        if L >= 256 && ProcessInfo.processInfo.environment["INKLING2_PROFILE_PREFILL"] == "1" {
                            print(String(format: "[prefill-prof-ds] pos=%d C=%d pack=%.2fms ingest=%.2fms tot_ds=%.2fms", pos, nIng, pkMs, inMs, (ContinuousClock.now - tDs0).milliseconds))
                            fflush(stdout)
                        }
                    } else {
                        var off = startOff
                        while off < nIng {
                            let remIng = nIng - off
                            let c = [1024, 512, 256, 128, 64, 32, 16, 8, 7, 5, 4, 3, 1].first(where: { $0 <= remIng && fDSparkIngest[$0] != nil }) ?? 1
                            packTaps(fromChunkLen: L, startRow: off, count: c, into: dsTapsBufs[c]!)
                            try await ingestDSpark(count: c, ctxPos: pos + off)
                            off += c
                        }
                    }
                }
            }
            pos += nReal
        }

        // E-059 Post-Prefill Exact Question Quest Refresh -> pulls needle pages from anywhere in 32K..512K
        // BEFORE evaluating the final prompt token (0 double-commit, 0 convKv corruption, 0 Law #22 slot eviction)!
        if hasVirtualFinalRefresh {
            let tq0 = ContinuousClock.now
            compactAllVirtualQuestBanks(chunkLen: lastChunkLen, tailEnd: lastTapRowIdx + 1, useRecentTaps: true)
            let qMs = (ContinuousClock.now - tq0).milliseconds
            fputs(String(format: "[coreai-v4-quest] Refreshed 8x%dK active window from %d logical tokens in %.2f ms (activePos=%d)\n",
                         v4GlobalKVCap / 1024, loopEnd, qMs, v4ActiveGlobPos), stderr)
            let finalL = (canPadTailV4 && supportedLens.contains(preferredTailLen)) ? preferredTailLen : 1
            var finalToks = [tokenIds[total - 1]]
            if finalL > 1 { finalToks.append(contentsOf: Array(repeating: 0, count: finalL - 1)) }
            let (lgFinal, _) = try await runChunk(
                tokens: finalToks, pos: total - 1, longContextMode: longContextMode, autoCommit: false
            )
            commitAllExtBanks(chunkLen: finalL, pos: total - 1, nKeep: 1)
            lastLgBuf = lgFinal
            lastLogitRowIdx = 0
            lastTapRowIdx = 0
            lastChunkLen = finalL
            pos = total
        }

        position = total
        historyTokens = tokenIds
        captureLast4Taps(fromChunkLen: lastChunkLen, rowIdx: lastTapRowIdx)

        let rowOffset = lastLogitRowIdx * Self.unpaddedVocab
        let ptr = lastLgBuf.buffer.contents().assumingMemoryBound(to: Float.self).advanced(by: rowOffset)
        let firstTok = Self.argmaxF32(ptr, count: Self.unpaddedVocab)
        self.lastLogits = Array(UnsafeBufferPointer(start: ptr, count: Self.unpaddedVocab))
        let ms = (ContinuousClock.now - t0).milliseconds
        return (firstTok, self.lastLogits, ms)
    }

    private func appendChunkTaps(fromChunkLen L: Int, count nKeep: Int, to pending: inout [[Float16]]) {
        let srcs = [tap5Bufs[L]!, tap23Bufs[L]!, tap41Bufs[L]!, tap48Bufs[L]!]
        let elemCount = nKeep * Self.hiddenSize
        for ti in 0 ..< 4 {
            let ptr = srcs[ti].buffer.contents().assumingMemoryBound(to: Float16.self)
            pending[ti].append(contentsOf: UnsafeBufferPointer(start: ptr, count: elemCount))
        }
    }

    private func appendChunkTapsTree(fromChunkLen L: Int, nodes: [Int], to pending: inout [[Float16]]) {
        let srcs = [tap5Bufs[L]!, tap23Bufs[L]!, tap41Bufs[L]!, tap48Bufs[L]!]
        let H = Self.hiddenSize
        for ti in 0 ..< 4 {
            let ptr = srcs[ti].buffer.contents().assumingMemoryBound(to: Float16.self)
            for nodeIdx in nodes {
                pending[ti].append(contentsOf: UnsafeBufferPointer(start: ptr.advanced(by: nodeIdx * H), count: H))
            }
        }
    }

    private func popPendingTaps(_ pending: inout [[Float16]], count C: Int, into dst: SharedMetalTensor) {
        let elemCount = C * Self.hiddenSize
        let copyBytes = elemCount * 2
        let dstBase = dst.buffer.contents()
        for ti in 0 ..< 4 {
            _ = pending[ti].withUnsafeBytes { raw in
                memcpy(dstBase.advanced(by: ti * copyBytes), raw.baseAddress!, copyBytes)
            }
            pending[ti].removeFirst(elemCount)
        }
    }

    /// Full greedy generation supporting Plain Decode (`b=1`), Turbo V5 256K Paged-Q8 + Quest + Zero-Copy Radix Paged-APC
    /// (with SHA-256 pixel-hash multimodal caching), Turbo V4.4 External-KV, Zero-Cost CPU `HybridSparkNGram` burst,
    /// Native `h15c` ANE Vision, Soft-Close Thinking Guard, Persistent Prefix Cache (`#549`), and live streaming (`onToken`)!
    public func generate(
        tokenIds: [Int],
        maxTokens: Int = 128,
        useDSpark: Bool = true,
        draftDepth: SpeculativeDraftDepth = .auto,
        useHybridNGram: Bool = true,
        longContextMode: LongContextMode? = nil,
        softCloseThinkingReserve: Int = 0,
        softCloseForTools: Bool = false,
        imageURL: URL? = nil,
        imageData: Data? = nil,
        imagesData: [Data] = [],
        prefixSnapshotURL: URL? = nil,
        savePrefixURL: URL? = nil,
        useInMemoryAPC: Bool = false,
        stopOnEndSampling: Bool = true,
        onToken: ((Int) -> Void)? = nil
    ) async throws -> CoreAIGenerationMetrics {
        let effectiveLCMode = longContextMode ?? defaultLongContextMode
        var visPreMs = 0.0, visAneMs = 0.0
        var visEmbs: [Float16]? = nil
        var imgHashes: [String] = []
        var imgHash: String? = nil
        var allRawImages: [Data] = imagesData
        if allRawImages.isEmpty {
            if let imgData = imageData {
                allRawImages = [imgData]
            } else if let imgURL = imageURL {
                allRawImages = [try Data(contentsOf: imgURL)]
            }
        }
        if !allRawImages.isEmpty {
            var combinedEmbs: [Float16] = []
            for rawImg in allRawImages {
                let h = Self.sha256Hex(rawImg)
                imgHashes.append(h)
                if let cached = visionCache[h] {
                    combinedEmbs.append(contentsOf: cached.embeddings)
                } else {
                    guard let v = vision else { throw CoreAIInkling2Error.missingArtifact("Vision ANE not loaded") }
                    let vr = try await v.encodeImageData(rawImg)
                    visPreMs += vr.preprocessMs; visAneMs += vr.aneMs
                    combinedEmbs.append(contentsOf: vr.embeddingsF16)
                    visionCache[h] = (vr.embeddingsF16, vr.gridRows, vr.gridCols)
                    visionCacheOrder.removeAll { $0 == h }
                    visionCacheOrder.append(h)
                    while visionCacheOrder.count > Self.visionCacheMaxEntries {
                        let evicted = visionCacheOrder.removeFirst()
                        visionCache.removeValue(forKey: evicted)
                    }
                }
            }
            visEmbs = combinedEmbs
            imgHash = (imgHashes.count == 1) ? imgHashes[0] : Self.sha256Hex(Data(imgHashes.joined(separator: ":").utf8))
        }

        let activeDSpark = useDSpark && hasDSpark
        let activeNGram = activeDSpark && useHybridNGram && isStatelessV4
        let defaultTailL = defaultPrimaryVerifyLen
        let tailLenForPrefill: Int
        let allowSecondary16Prefill: Bool
        if !activeDSpark {
            tailLenForPrefill = 1
            allowSecondary16Prefill = true
        } else {
            switch draftDepth {
            case .fixed(let b):
                let cand = (b == 15) ? defaultTailL : (b + 1)
                tailLenForPrefill = supportedLens.contains(cand) ? cand : defaultTailL
                // Strict single-slot Law #22 guard (proven in E-047i vs E-047j!):
                // Once L=16 touches GPU, CoreAI keeps its 17 GB weight residency permanently even after eviction
                // (collapsing post-Pi decode 66.2 -> 40.2 tok/s and Pi decode 46.9 -> 26.8 tok/s!).
                // In fixed single-slot V4.6 mode (b=3 -> {L=4}, b=7 -> {L=8}), NEVER load L=16!
                allowSecondary16Prefill = isPagedV5 || (b == 15)
            case .auto:
                tailLenForPrefill = defaultTailL
                // Law #22: On V4.6 / V4.8 (`isStatelessV4 && !isPagedV5`), keep `.auto` strictly single-slot
                // (never lazy-load L=16 on top of L=4, which doubles GPU weight residency to ~36 GB wired!).
                allowSecondary16Prefill = isPagedV5
            }
        }
        var restoredTokens = 0
        var firstTok: Int
        var prefillMs = 0.0

        if let snapURL = prefixSnapshotURL, FileManager.default.fileExists(atPath: snapURL.path) {
            let snap = try restorePrefixSnapshot(from: snapURL)
            if snap.tokens == tokenIds {
                restoredTokens = snap.position
                firstTok = Self.argmaxF32(lastLogits, count: Self.unpaddedVocab)
            } else {
                let res = try await prefill(
                    tokenIds: tokenIds, visionEmbeddings: visEmbs, prepareForDSpark: activeDSpark,
                    preferredTailLen: tailLenForPrefill, longContextMode: effectiveLCMode,
                    allowSecondary16: allowSecondary16Prefill
                )
                firstTok = res.firstToken; prefillMs = res.prefillMs
            }
        } else if useInMemoryAPC && isPagedV5,
            let apc = bestMatchingPagedAPC(for: tokenIds, imageHash: imgHash, activeDSpark: activeDSpark)
        {
            let tApc0 = ContinuousClock.now
            try restorePagedAPC(apc)
            restoredTokens = apc.position
            if tokenIds.count == apc.tokens.count {
                firstTok = Self.argmaxF32(lastLogits, count: Self.unpaddedVocab)
                prefillMs = (ContinuousClock.now - tApc0).milliseconds
            } else {
                if activeDSpark && dsparkPosition == apc.position - 1, let ds1 = dsTapsBufs[1] {
                    _ = last4Taps.withUnsafeBytes { memcpy(ds1.buffer.contents(), $0.baseAddress!, $0.count) }
                    try await ingestDSpark(count: 1, ctxPos: dsparkPosition)
                }
                let res = try await prefill(
                    tokenIds: tokenIds, visionEmbeddings: visEmbs, prepareForDSpark: activeDSpark,
                    startPos: apc.position, preferredTailLen: tailLenForPrefill, longContextMode: effectiveLCMode,
                    allowSecondary16: allowSecondary16Prefill
                )
                firstTok = res.firstToken
                prefillMs = (ContinuousClock.now - tApc0).milliseconds
            }
        } else if useInMemoryAPC && isStatelessV4 && !isPagedV5,
            let apc = bestMatchingAPC(for: tokenIds, imageHashes: imgHashes, activeDSpark: activeDSpark)
        {
            let tApc0 = ContinuousClock.now
            restoreInMemoryAPC(apc)
            restoredTokens = apc.position
            if tokenIds.count == apc.tokens.count {
                firstTok = Self.argmaxF32(lastLogits, count: Self.unpaddedVocab)
                prefillMs = (ContinuousClock.now - tApc0).milliseconds
            } else {
                if activeDSpark && dsparkPosition == apc.position - 1, let ds1 = dsTapsBufs[1] {
                    _ = last4Taps.withUnsafeBytes { memcpy(ds1.buffer.contents(), $0.baseAddress!, $0.count) }
                    try await ingestDSpark(count: 1, ctxPos: dsparkPosition)
                }
                let res = try await prefill(
                    tokenIds: tokenIds, visionEmbeddings: visEmbs, prepareForDSpark: activeDSpark,
                    startPos: apc.position, preferredTailLen: tailLenForPrefill, longContextMode: effectiveLCMode,
                    allowSecondary16: allowSecondary16Prefill
                )
                firstTok = res.firstToken
                prefillMs = (ContinuousClock.now - tApc0).milliseconds
            }
        } else {
            let res = try await prefill(
                tokenIds: tokenIds, visionEmbeddings: visEmbs, prepareForDSpark: activeDSpark,
                preferredTailLen: tailLenForPrefill, longContextMode: effectiveLCMode,
                allowSecondary16: allowSecondary16Prefill
            )
            firstTok = res.firstToken; prefillMs = res.prefillMs
        }

        if useInMemoryAPC && isPagedV5 && tokenIds.count >= 64 && tokenIds.count <= globalKVCap {
            capturePagedAPC(imageHash: imgHash)
        } else if useInMemoryAPC && isStatelessV4 && !isPagedV5 && tokenIds.count >= 64 && tokenIds.count <= Self.apcMaxCaptureTokens {
            captureInMemoryAPC(imageHashes: imgHashes)
        }
        if let outSnap = savePrefixURL {
            _ = try savePrefixSnapshot(to: outSnap)
        }

        var generated: [Int] = []
        generated.reserveCapacity(maxTokens)
        if maxTokens > 0 {
            generated.append(firstTok)
            onToken?(firstTok)
        }
        if stopOnEndSampling && firstTok == CoreAIPromptBuilder.endSamplingTokenId {
            let txt = tokenizer.decode(tokenIds: generated, skipSpecialTokens: false)
            return CoreAIGenerationMetrics(
                promptTokens: tokenIds.count, generatedTokens: generated.count, tokenIds: generated, text: txt,
                visionPreprocessMs: visPreMs, visionAneMs: visAneMs,
                prefillMs: prefillMs, prefillTokPerSec: prefillMs > 0 ? Double(tokenIds.count) * 1000.0 / prefillMs : 0,
                decodeMs: 0, decodeTokPerSec: 0, draftMsTotal: 0, verifyMsTotal: 0, commitMsTotal: 0,
                speculativeRounds: 0, ngramRounds: 0, meanAcceptedDrafts: 0, meanDraftDepth: 0,
                dsparkEnabled: activeDSpark, hybridNGramEnabled: activeNGram, prefixRestoredTokens: restoredTokens
            )
        }

        if activeDSpark && isStatelessV4 {
            // Ensure primary drafter verify slot (L=8 for DFlash2+v55, else L=4) is resident BEFORE decode timer starts!
            let initL: Int
            switch draftDepth {
            case .fixed(let b):
                let cand = (b == 15) ? defaultTailL : (b + 1)
                initL = supportedLens.contains(cand) ? cand : defaultTailL
            case .auto:
                initL = defaultTailL
            }
            if supportedLens.contains(initL) {
                try await ensureV4StagesLoaded(for: initL)
            }
            if df2AdaptiveB7 && draftDepth == .auto && supportedLens.contains(8) {
                try await ensureV4StagesLoaded(for: 8)
            }
        }

        let idMsgModel = tokenizer.convertTokenToId("<|message_model|>") ?? 200_002
        let idEndMsg = tokenizer.convertTokenToId("<|end_message|>") ?? 200_004
        let idContentThink = tokenizer.convertTokenToId("<|content_thinking|>") ?? -1
        let idContentText = tokenizer.convertTokenToId("<|content_text|>") ?? -1
        var inThinkingFrame = (firstTok == idContentThink)
        var forcedCloseThinking = false

        let tDec0 = ContinuousClock.now
        var draftMsTotal = 0.0, verifyMsTotal = 0.0, commitMsTotal = 0.0
        var specRounds = 0, ngramRounds = 0, totalAcceptedDrafts = 0, totalDraftDepth = 0

        if !activeDSpark {
            let dumpDir = ProcessInfo.processInfo.environment["INKLING2_DUMP_TAPS_DIR"]
            var curTok = firstTok
            while generated.count < maxTokens && position < globalKVCap {
                let (lgBuf, _) = try await runChunk(tokens: [curTok], pos: position, longContextMode: effectiveLCMode, autoCommit: true)
                if recordTapsEnabled {
                    appendChunkTaps(fromChunkLen: 1, count: 1, to: &recordedTaps)
                }
                position += 1
                let ptr = lgBuf.buffer.contents().assumingMemoryBound(to: Float.self)
                let nextTok = Self.argmaxF32(ptr, count: Self.unpaddedVocab)
                generated.append(nextTok)
                onToken?(nextTok)
                if nextTok == idContentThink { inThinkingFrame = true }
                else if nextTok == idEndMsg || nextTok == idContentText { inThinkingFrame = false }
                curTok = nextTok
                if stopOnEndSampling && nextTok == CoreAIPromptBuilder.endSamplingTokenId { break }
            }
            if let dumpDir, recordTapsEnabled {
                let du = URL(fileURLWithPath: dumpDir)
                try? FileManager.default.createDirectory(at: du, withIntermediateDirectories: true)
                let nTaps = recordedTaps[0].count / Self.hiddenSize
                let meta: [String: Any] = ["promptIds": tokenIds, "generatedIds": generated, "nTaps": nTaps]
                if let jd = try? JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted]) {
                    try? jd.write(to: du.appendingPathComponent("tokens.json"))
                }
                var raw = Data(capacity: 4 * nTaps * Self.hiddenSize * 2)
                for ti in 0 ..< 4 {
                    recordedTaps[ti].withUnsafeBytes { raw.append(contentsOf: $0) }
                }
                try? raw.write(to: du.appendingPathComponent("taps.f16"))
            }
        } else if isStatelessV4 {
            // Turbo V5 256K / V4.4 Zero-State External-KV Speculative Loop (ZERO rollback, {L=4, L=16} 2-slot + HybridSparkNGram b=15!)
            let has16 = supportedLens.contains(16)
            var pendingTaps: [[Float16]] = (0 ..< 4).map { ti in
                Array(last4Taps[(ti * Self.hiddenSize) ..< ((ti + 1) * Self.hiddenSize)])
            }
            var ngramIndex = CoreAINGramIndex(minN: 3, maxN: 8)
            ngramIndex.append(contentsOf: tokenIds)
            ngramIndex.append(contentsOf: generated)
            var anchor = firstTok
            let useTreeW6 = hasDFlash2Tree && (draftDepth == .auto || draftDepth == .fixed(5))
            let validDSparkDepths: [Int] = {
                if isDFlash2 {
                    var arr = [3]
                    if hasDFlash2Tree { arr.append(5) }
                    if supportedLens.contains(8) { arr.append(7) }
                    return arr
                }
                return isPagedV5 ? [3] : [2, 3, 4, 6, 7]
            }()
            let defaultB = useTreeW6 ? 5 : 3
            let fixedBurst15 = (draftDepth == .fixed(15)) && has16
            var curB: Int
            switch draftDepth {
            case .fixed(let b):
                curB = validDSparkDepths.contains(b) ? b : defaultB
            case .auto:
                curB = defaultB
            }

            var deferredTreeCommit: (pos: Int, nodes: [Int])? = nil
            func flushDeferredTreeCommit() {
                if let dc = deferredTreeCommit {
                    deferredTreeCommit = nil
                    let tc0 = ContinuousClock.now
                    let spC = coreAISignposter.beginInterval("V49.Commit")
                    commitAllExtBanksTree(chunkLen: 6, pos: dc.pos, nodes: dc.nodes)
                    coreAISignposter.endInterval("V49.Commit", spC)
                    commitMsTotal += (ContinuousClock.now - tc0).milliseconds
                }
            }
            defer { flushDeferredTreeCommit() }

            while generated.count < maxTokens {
                specRounds += 1
                let td0 = ContinuousClock.now
                var drafts: [Int] = []
                var activeTree: CoreAIVerifyTree? = nil
                var usedNGram = false

                if useTreeW6 {
                    let spDraft = coreAISignposter.beginInterval("V49.Draft")
                    if activeNGram, let hit = ngramIndex.proposeWithMatchLen(maxCount: 5), hit.matchLen >= 4 && hit.tokens.count >= 5 {
                        flushDeferredTreeCommit()
                        activeTree = CoreAIVerifyTree.linear(tokens: [anchor] + Array(hit.tokens.prefix(5)))
                        usedNGram = true
                        ngramRounds += 1
                    } else {
                        while (pendingTaps[0].count / Self.hiddenSize) > 6 {
                            let remP = pendingTaps[0].count / Self.hiddenSize
                            let chunkC = [256, 64, 16, 4, 1].first(where: { remP > $0 && fDSparkIngest[$0] != nil }) ?? 1
                            popPendingTaps(&pendingTaps, count: chunkC, into: dsTapsBufs[chunkC]!)
                            try await ingestDSpark(count: chunkC, ctxPos: dsparkPosition)
                        }
                        let cRem = pendingTaps[0].count / Self.hiddenSize
                        popPendingTaps(&pendingTaps, count: cRem, into: dsTapsBufs[cRem]!)
                        activeTree = try await proposeDFlash2Tree6(count: cRem, ctxPos: dsparkPosition, anchorToken: anchor) {
                            flushDeferredTreeCommit()
                        }
                    }
                    coreAISignposter.endInterval("V49.Draft", spDraft)
                    draftMsTotal += (ContinuousClock.now - td0).milliseconds
                    let tree = activeTree!
                    totalDraftDepth += 5
                    if position + 6 > globalKVCap { flushDeferredTreeCommit(); break }
                    let tv0 = ContinuousClock.now
                    let spVerify = coreAISignposter.beginInterval("V49.Verify")
                    let (lgBuf, _) = try await runChunkV4(tokens: tree.tokens, pos: position, autoCommit: false, tree: tree)
                    coreAISignposter.endInterval("V49.Verify", spVerify)
                    verifyMsTotal += (ContinuousClock.now - tv0).milliseconds

                    // Exact greedy walk through 6-node tree (100% bit-exact to L=1 decode!)
                    let spArgmax = coreAISignposter.beginInterval("V49.Argmax")
                    let lgPtr = lgBuf.buffer.contents().assumingMemoryBound(to: Float.self)
                    var curNode = 0
                    var acceptedNodes: [Int] = [0]
                    var emitted: [Int] = []
                    emitted.reserveCapacity(6)
                    var nextAnchor = 0
                    while true {
                        let pred = Self.argmaxF32(lgPtr.advanced(by: curNode * Self.unpaddedVocab), count: Self.unpaddedVocab)
                        emitted.append(pred)
                        if let matchChild = tree.children(of: curNode).first(where: { tree.tokens[$0] == pred }) {
                            acceptedNodes.append(matchChild)
                            curNode = matchChild
                        } else {
                            nextAnchor = pred
                            break
                        }
                    }
                    coreAISignposter.endInterval("V49.Argmax", spArgmax)
                    let nKeep = acceptedNodes.count
                    totalAcceptedDrafts += (nKeep - 1)

                    appendChunkTapsTree(fromChunkLen: 6, nodes: acceptedNodes, to: &pendingTaps)
                    deferredTreeCommit = (position, acceptedNodes)
                    position += nKeep

                    var hitStop = false
                    for tok in emitted {
                        if generated.count >= maxTokens { break }
                        generated.append(tok)
                        ngramIndex.append(tok)
                        onToken?(tok)
                        if tok == idContentThink { inThinkingFrame = true }
                        else if tok == idEndMsg || tok == idContentText { inThinkingFrame = false }
                        if stopOnEndSampling && tok == CoreAIPromptBuilder.endSamplingTokenId {
                            hitStop = true; break
                        }
                    }
                    if hitStop || generated.count >= maxTokens { flushDeferredTreeCommit(); break }

                    if softCloseThinkingReserve > 0 && inThinkingFrame && !forcedCloseThinking
                        && idContentText >= 0 && generated.count >= (maxTokens - softCloseThinkingReserve)
                        && position + 6 <= globalKVCap
                    {
                        flushDeferredTreeCommit()
                        forcedCloseThinking = true
                        inThinkingFrame = false
                        let closeTail: [Int] = softCloseForTools ? [idEndMsg, idMsgModel] : [idEndMsg, idMsgModel, idContentText]
                        var closeChunk = [nextAnchor] + closeTail
                        let nClose = closeChunk.count
                        while closeChunk.count < 6 { closeChunk.append(0) }
                        let cTree = CoreAIVerifyTree.linear(tokens: closeChunk)
                        let (cLgBuf, _) = try await runChunkV4(tokens: closeChunk, pos: position, autoCommit: false, tree: cTree)
                        commitAllExtBanksTree(chunkLen: 6, pos: position, nodes: Array(0 ..< nClose))
                        appendChunkTapsTree(fromChunkLen: 6, nodes: Array(0 ..< nClose), to: &pendingTaps)
                        position += nClose
                        let cPtr = cLgBuf.buffer.contents().assumingMemoryBound(to: Float.self).advanced(by: (nClose - 1) * Self.unpaddedVocab)
                        let afterCloseTok = Self.argmaxF32(cPtr, count: Self.unpaddedVocab)
                        for ct in closeTail + [afterCloseTok] {
                            if generated.count >= maxTokens { break }
                            generated.append(ct)
                            ngramIndex.append(ct)
                            onToken?(ct)
                            if stopOnEndSampling && ct == CoreAIPromptBuilder.endSamplingTokenId {
                                hitStop = true; break
                            }
                        }
                        if hitStop || generated.count >= maxTokens { break }
                        anchor = afterCloseTok
                        continue
                    }
                    anchor = nextAnchor
                    continue
                }

                // Law #13 2-Slot Guard:
                // - In Law #20 adaptive mode (`df2AdaptiveB7 && draftDepth == .auto`), lock 2 slots to {4, 8} (NGram uses b=7!).
                // - Otherwise lock 2 slots to {4, 16} (NGram uses b=15 Copy-Lane!). Never evict prefill1024 on V5!
                let activeAdaptiveB7 = df2AdaptiveB7 && (draftDepth == .auto)
                let allowBurst16 = has16 && !activeAdaptiveB7 && (fixedBurst15 || (isPagedV5 && draftDepth == .auto)) && position <= 262_144 && (fStage0[16] != nil || prefillChunkLen < 512 || fStage0[prefillChunkLen] == nil)
                if activeNGram, let hit = ngramIndex.proposeWithMatchLen(maxCount: allowBurst16 ? 15 : (activeAdaptiveB7 ? 7 : curB)) {
                    let cand = hit.tokens
                    // Stay strictly within resident stage slots (2-slot <=256K; 1-slot >256K for 40.96 GB wired safety!)
                    if (fixedBurst15 || (isPagedV5 && draftDepth == .auto)) && allowBurst16 {
                        if hit.matchLen >= 4 && cand.count >= 8 {
                            // Pad 8..15 matched suffix tokens to 15 drafts -> verify16 (L=16, 100% bit-exact greedy!)
                            var d15 = Array(cand.prefix(15))
                            let padTok = d15.last ?? 0
                            while d15.count < 15 { d15.append(padTok) }
                            drafts = d15; usedNGram = true; ngramRounds += 1
                        } else if hit.matchLen >= 4 && cand.count >= curB {
                            drafts = Array(cand.prefix(curB)); usedNGram = true; ngramRounds += 1
                        }
                    } else if draftDepth == .auto {
                        if hit.matchLen >= 4 && cand.count >= 7 && supportedLens.contains(8) && (isPagedV5 || activeAdaptiveB7) && position <= 262_144 {
                            drafts = Array(cand.prefix(7)); usedNGram = true; ngramRounds += 1
                        } else if hit.matchLen >= 4 && cand.count >= curB {
                            drafts = Array(cand.prefix(curB)); usedNGram = true; ngramRounds += 1
                        }
                    } else if hit.matchLen >= 4 && cand.count >= curB {
                        drafts = Array(cand.prefix(curB)); usedNGram = true; ngramRounds += 1
                    }
                }
                if !usedNGram {
                    // Flush deferred N-gram taps into drafter so remaining pendingCount fits propose entrypoint!
                    let maxC = isDFlash2 ? (fDSparkPropose[8] != nil ? 8 : 4) : (curB + 1)
                    while (pendingTaps[0].count / Self.hiddenSize) > maxC {
                        let remP = pendingTaps[0].count / Self.hiddenSize
                        let chunkC = [256, 128, 64, 32, 16, 8, 7, 5, 4, 3, 1].first(where: { remP > $0 && fDSparkIngest[$0] != nil }) ?? 1
                        popPendingTaps(&pendingTaps, count: chunkC, into: dsTapsBufs[chunkC]!)
                        try await ingestDSpark(count: chunkC, ctxPos: dsparkPosition)
                    }
                    let cRem = pendingTaps[0].count / Self.hiddenSize
                    popPendingTaps(&pendingTaps, count: cRem, into: dsTapsBufs[cRem]!)
                    if isDFlash2 {
                        drafts = try await proposeDFlash2(depth: curB, count: cRem, ctxPos: dsparkPosition, anchorToken: anchor, adaptive: (draftDepth == .auto))
                    } else if isPagedV5 {
                        drafts = try await proposeDSparkV5(depth: curB, count: cRem, ctxPos: dsparkPosition, anchorToken: anchor)
                    } else {
                        drafts = try await proposeDSparkV4(depth: curB, count: cRem, ctxPos: dsparkPosition, anchorToken: anchor)
                    }
                }
                draftMsTotal += (ContinuousClock.now - td0).milliseconds
                totalDraftDepth += drafts.count

                // 2. Run 48-visit verify{L} (`L = drafts.count + 1 ∈ {3, 4, 5, 7, 8, 16}`) WITHOUT committing KV/conv yet!
                let verifyToks = [anchor] + drafts
                let L = verifyToks.count
                if position + L > globalKVCap { break }
                let tv0 = ContinuousClock.now
                let (lgBuf, _) = try await runChunk(tokens: verifyToks, pos: position, longContextMode: effectiveLCMode, autoCommit: false)
                verifyMsTotal += (ContinuousClock.now - tv0).milliseconds

                // 3. Exact greedy verification across all L rows
                let lgPtr = lgBuf.buffer.contents().assumingMemoryBound(to: Float.self)
                var emitted: [Int] = []
                emitted.reserveCapacity(L)
                var accepted = 0
                var nextAnchor = 0
                for i in 0 ..< drafts.count {
                    let ti = Self.argmaxF32(lgPtr.advanced(by: i * Self.unpaddedVocab), count: Self.unpaddedVocab)
                    if ti == drafts[i] {
                        emitted.append(drafts[i])
                        accepted += 1
                    } else {
                        emitted.append(ti)
                        nextAnchor = ti
                        break
                    }
                }
                if accepted == drafts.count {
                    let bonus = Self.argmaxF32(lgPtr.advanced(by: drafts.count * Self.unpaddedVocab), count: Self.unpaddedVocab)
                    emitted.append(bonus)
                    nextAnchor = bonus
                }
                let nKeep = accepted + 1
                totalAcceptedDrafts += accepted

                // 4. Commit ONLY the `nKeep` accepted rows across all 8 External-KV / Paged-Q8 banks (<0.05 ms, ZERO rollback!)
                let tc0 = ContinuousClock.now
                if isPagedV5 {
                    try commitAllPagedBanks(chunkLen: L, pos: position, nKeep: nKeep)
                } else {
                    commitAllExtBanks(chunkLen: L, pos: position, nKeep: nKeep)
                }
                appendChunkTaps(fromChunkLen: L, count: nKeep, to: &pendingTaps)
                commitMsTotal += (ContinuousClock.now - tc0).milliseconds
                position += nKeep

                var hitStop = false
                for tok in emitted {
                    if generated.count >= maxTokens { break }
                    generated.append(tok)
                    ngramIndex.append(tok)
                    onToken?(tok)
                    if tok == idContentThink { inThinkingFrame = true }
                    else if tok == idEndMsg || tok == idContentText { inThinkingFrame = false }
                    if stopOnEndSampling && tok == CoreAIPromptBuilder.endSamplingTokenId {
                        hitStop = true; break
                    }
                }
                if hitStop || generated.count >= maxTokens { break }

                // Soft-Close Thinking Guard: guarantee >= reserve tokens remain for visible content / tool JSON!
                if softCloseThinkingReserve > 0 && inThinkingFrame && !forcedCloseThinking
                    && idContentText >= 0 && generated.count >= (maxTokens - softCloseThinkingReserve)
                    && position + 4 <= globalKVCap
                {
                    forcedCloseThinking = true
                    inThinkingFrame = false
                    let closeTail: [Int] = softCloseForTools ? [idEndMsg, idMsgModel] : [idEndMsg, idMsgModel, idContentText]
                    var closeChunk = [nextAnchor] + closeTail
                    let nClose = closeChunk.count
                    while closeChunk.count < 4 { closeChunk.append(0) }
                    let (cLgBuf, _) = try await runChunk(tokens: closeChunk, pos: position, longContextMode: effectiveLCMode, autoCommit: false)
                    if isPagedV5 {
                        try commitAllPagedBanks(chunkLen: 4, pos: position, nKeep: nClose)
                    } else {
                        commitAllExtBanks(chunkLen: 4, pos: position, nKeep: nClose)
                    }
                    appendChunkTaps(fromChunkLen: 4, count: nClose, to: &pendingTaps)
                    position += nClose
                    let cPtr = cLgBuf.buffer.contents().assumingMemoryBound(to: Float.self).advanced(by: (nClose - 1) * Self.unpaddedVocab)
                    let afterCloseTok = Self.argmaxF32(cPtr, count: Self.unpaddedVocab)
                    for ct in closeTail + [afterCloseTok] {
                        if generated.count >= maxTokens { break }
                        generated.append(ct)
                        ngramIndex.append(ct)
                        onToken?(ct)
                        if stopOnEndSampling && ct == CoreAIPromptBuilder.endSamplingTokenId {
                            hitStop = true; break
                        }
                    }
                    if hitStop || generated.count >= maxTokens { break }
                    anchor = afterCloseTok
                    continue
                }

                // 5. Adapt draft depth in `.auto` mode (V5 / V4.4 hold {L=4, L=16} zero-eviction; V4.3 adapts {3, 7})
                if draftDepth == .auto && !usedNGram && !has16 && !isPagedV5 {
                    if accepted == drafts.count && curB == 3 {
                        curB = 7
                    } else if accepted <= 2 && curB == 7 {
                        curB = 3
                    }
                }
                anchor = nextAnchor
            }
        } else {
            // Legacy V3 stateful DSpark b=2 loop with O(1) rollback
            let tDr0 = ContinuousClock.now
            let ds1 = dsTapsBufs[1]!
            _ = last4Taps.withUnsafeBytes { memcpy(ds1.buffer.contents(), $0.baseAddress!, $0.count) }
            var drafts = try await proposeDSpark(count: 1, ctxPos: position - 1, anchorToken: firstTok)
            draftMsTotal += (ContinuousClock.now - tDr0).milliseconds
            var anchor = firstTok

            while generated.count < maxTokens {
                specRounds += 1
                totalDraftDepth += 2
                rollbackBackup.capture(banks: allLLMBanks, pos: position)

                let tv0 = ContinuousClock.now
                let (lg3Buf, _) = try await runChunk(tokens: [anchor, drafts[0], drafts[1]], pos: position)
                verifyMsTotal += (ContinuousClock.now - tv0).milliseconds

                let lgPtr = lg3Buf.buffer.contents().assumingMemoryBound(to: Float.self)
                let t0 = Self.argmaxF32(lgPtr, count: Self.unpaddedVocab)
                let t1 = Self.argmaxF32(lgPtr.advanced(by: Self.unpaddedVocab), count: Self.unpaddedVocab)
                let t2 = Self.argmaxF32(lgPtr.advanced(by: 2 * Self.unpaddedVocab), count: Self.unpaddedVocab)

                let nKeep: Int
                let nextAnchor: Int
                var emitted: [Int] = []
                if t0 == drafts[0] {
                    emitted.append(drafts[0])
                    if t1 == drafts[1] {
                        emitted.append(drafts[1])
                        emitted.append(t2)
                        nKeep = 3; totalAcceptedDrafts += 2; nextAnchor = t2
                    } else {
                        emitted.append(t1)
                        nKeep = 2; totalAcceptedDrafts += 1; nextAnchor = t1
                    }
                } else {
                    emitted.append(t0)
                    nKeep = 1; nextAnchor = t0
                }

                if nKeep < 3 {
                    rollbackBackup.restore(banks: allLLMBanks, nKeep: nKeep)
                }
                let prevPos = position
                position += nKeep

                var hitStop = false
                for tok in emitted {
                    if generated.count >= maxTokens { break }
                    generated.append(tok)
                    if stopOnEndSampling && tok == CoreAIPromptBuilder.endSamplingTokenId {
                        hitStop = true; break
                    }
                }
                if hitStop || generated.count >= maxTokens { break }

                let td0 = ContinuousClock.now
                packTaps(fromChunkLen: 3, startRow: 0, count: nKeep, into: dsTapsBufs[nKeep]!)
                drafts = try await proposeDSpark(count: nKeep, ctxPos: prevPos, anchorToken: nextAnchor)
                draftMsTotal += (ContinuousClock.now - td0).milliseconds
                anchor = nextAnchor
            }
        }

        let decodeMs = (ContinuousClock.now - tDec0).milliseconds
        let decCount = max(0, generated.count - 1)
        let decodeTokS = decodeMs > 0 ? Double(decCount) * 1000.0 / decodeMs : 0.0
        let prefillTokS = prefillMs > 0 ? Double(tokenIds.count) * 1000.0 / prefillMs : 0.0
        let text = tokenizer.decode(tokenIds: generated, skipSpecialTokens: false)
        return CoreAIGenerationMetrics(
            promptTokens: tokenIds.count, generatedTokens: generated.count, tokenIds: generated, text: text,
            visionPreprocessMs: visPreMs, visionAneMs: visAneMs,
            prefillMs: prefillMs, prefillTokPerSec: prefillTokS,
            decodeMs: decodeMs, decodeTokPerSec: decodeTokS,
            draftMsTotal: draftMsTotal, verifyMsTotal: verifyMsTotal, commitMsTotal: commitMsTotal,
            speculativeRounds: specRounds, ngramRounds: ngramRounds,
            meanAcceptedDrafts: specRounds > 0 ? Double(totalAcceptedDrafts) / Double(specRounds) : 0.0,
            meanDraftDepth: specRounds > 0 ? Double(totalDraftDepth) / Double(specRounds) : 0.0,
            dsparkEnabled: activeDSpark, hybridNGramEnabled: activeNGram, prefixRestoredTokens: restoredTokens
        )
    }

    // MARK: - Persistent Prefix Cache (#549 Pattern, V3 Stateful + V4 External-KV!)

    internal static func pack5DKV(_ t: SharedMetalTensor, activeRows: Int) -> Data {
        // shape: [Lyr, 2, 8, Cap, 128] f16 -> pack only [Lyr, 2, 8, activeRows, 128] f16
        let outer = t.shape[0] * t.shape[1] * t.shape[2]
        let cap = t.shape[3]
        let rowB = t.shape[4] * 2
        let src = t.buffer.contents()
        var blob = Data(count: outer * activeRows * rowB)
        if activeRows > 0 {
            let chunkB = activeRows * rowB
            let srcStride = cap * rowB
            blob.withUnsafeMutableBytes { dst in
                for o in 0 ..< outer {
                    memcpy(dst.baseAddress!.advanced(by: o * chunkB), src.advanced(by: o * srcStride), chunkB)
                }
            }
        }
        return blob
    }

    internal static func unpack5DKV(_ blob: Data, into t: SharedMetalTensor, activeRows: Int) {
        guard activeRows > 0 else { return }
        let outer = t.shape[0] * t.shape[1] * t.shape[2]
        let cap = t.shape[3]
        let rowB = t.shape[4] * 2
        let chunkB = activeRows * rowB
        let dstStride = cap * rowB
        let dst = t.buffer.contents()
        blob.withUnsafeBytes { src in
            for o in 0 ..< outer {
                memcpy(dst.advanced(by: o * dstStride), src.baseAddress!.advanced(by: o * chunkB), chunkB)
            }
        }
    }

    private func buildPrefixSnapshotPayload() -> (header: Inkling2PrefixSnapshotHeader, payloads: [Data]) {
        var entries: [Inkling2PrefixSnapshotHeader.EntryMeta] = []
        var payloads: [Data] = []
        if isPagedV5 {
            let swaRows = min(position, PagedExternalKVStageBank.swaCap)
            for bank in allPagedBanks {
                let bSwa = Self.pack5DKV(bank.kvSwa, activeRows: swaRows)
                entries.append(.init(bank: bank.bankId, name: "kv_swa", activeRows: swaRows, rowStrideBytes: 256, heads: 80, byteCount: bSwa.count))
                payloads.append(bSwa)
                let exp = bank.globPool.exportActivePagesData(tokenCount: position)
                entries.append(.init(bank: bank.bankId, name: "kv_glob_q8", activeRows: position, rowStrideBytes: 128, heads: 16, byteCount: exp.q8.count))
                payloads.append(exp.q8)
                entries.append(.init(bank: bank.bankId, name: "kv_glob_sc", activeRows: position, rowStrideBytes: 2, heads: 16, byteCount: exp.sc.count))
                payloads.append(exp.sc)
                if let mm = exp.mm, let ms = exp.mmSc {
                    entries.append(.init(bank: bank.bankId, name: "kv_mm", activeRows: position, rowStrideBytes: 256, heads: 8, byteCount: mm.count))
                    payloads.append(mm)
                    entries.append(.init(bank: bank.bankId, name: "kv_mm_sc", activeRows: position, rowStrideBytes: 2, heads: 8, byteCount: ms.count))
                    payloads.append(ms)
                }
                let bCK = Data(bytes: bank.convKv.buffer.contents(), count: bank.convKv.byteCount)
                entries.append(.init(bank: bank.bankId, name: "conv_kv", activeRows: 3, rowStrideBytes: bCK.count, heads: 1, byteCount: bCK.count))
                payloads.append(bCK)
                let bCH = Data(bytes: bank.convHm.buffer.contents(), count: bank.convHm.byteCount)
                entries.append(.init(bank: bank.bankId, name: "conv_hm", activeRows: 3, rowStrideBytes: bCH.count, heads: 1, byteCount: bCH.count))
                payloads.append(bCH)
            }
            if let dfB = dflash2Bank {
                let dfSwaR = min(dsparkPosition, DFlash2SwaBank.swaCap)
                let bS = Self.pack5DKV(dfB.dfKvSwa, activeRows: dfSwaR)
                entries.append(.init(bank: "dflash2", name: "kv_swa", activeRows: dfSwaR, rowStrideBytes: 256, heads: 80, byteCount: bS.count))
                payloads.append(bS)
            } else if let pDS = pagedDSpark {
                let dsSwaR = min(dsparkPosition, PagedExternalKVDSparkBank.swaCap)
                let bS = Self.pack5DKV(pDS.dsKvSwa, activeRows: dsSwaR)
                entries.append(.init(bank: "dspark", name: "kv_swa", activeRows: dsSwaR, rowStrideBytes: 256, heads: 32, byteCount: bS.count))
                payloads.append(bS)
                let exp = pDS.globPool.exportActivePagesData(tokenCount: dsparkPosition)
                entries.append(.init(bank: "dspark", name: "kv_glob_q8", activeRows: dsparkPosition, rowStrideBytes: 128, heads: 16, byteCount: exp.q8.count))
                payloads.append(exp.q8)
                entries.append(.init(bank: "dspark", name: "kv_glob_sc", activeRows: dsparkPosition, rowStrideBytes: 2, heads: 16, byteCount: exp.sc.count))
                payloads.append(exp.sc)
            }
        } else if isStatelessV4 {
            let swaRows = min(position, ExternalKVStageBank.swaCap)
            let globRows = min(position, v4GlobalKVCap)
            for bank in allExtBanks {
                let bSwa = Self.pack5DKV(bank.kvSwa, activeRows: swaRows)
                entries.append(.init(bank: bank.bankId, name: "kv_swa", activeRows: swaRows, rowStrideBytes: 256, heads: 80, byteCount: bSwa.count))
                payloads.append(bSwa)
                let bGlob = Self.pack5DKV(bank.kvGlob, activeRows: globRows)
                entries.append(.init(bank: bank.bankId, name: "kv_glob", activeRows: globRows, rowStrideBytes: 256, heads: 16, byteCount: bGlob.count))
                payloads.append(bGlob)
                let bCK = Data(bytes: bank.convKv.buffer.contents(), count: bank.convKv.byteCount)
                entries.append(.init(bank: bank.bankId, name: "conv_kv", activeRows: 3, rowStrideBytes: bCK.count, heads: 1, byteCount: bCK.count))
                payloads.append(bCK)
                let bCH = Data(bytes: bank.convHm.buffer.contents(), count: bank.convHm.byteCount)
                entries.append(.init(bank: bank.bankId, name: "conv_hm", activeRows: 3, rowStrideBytes: bCH.count, heads: 1, byteCount: bCH.count))
                payloads.append(bCH)
            }
            if let dfB = dflash2Bank {
                let dfSwaR = min(dsparkPosition, DFlash2SwaBank.swaCap)
                let bS = Self.pack5DKV(dfB.dfKvSwa, activeRows: dfSwaR)
                entries.append(.init(bank: "dflash2", name: "kv_swa", activeRows: dfSwaR, rowStrideBytes: 256, heads: 80, byteCount: bS.count))
                payloads.append(bS)
            } else if let extDS = extDSpark {
                let dsSwaR = min(dsparkPosition, ExternalKVDSparkBank.swaCap)
                let dsGlobR = min(dsparkPosition, ExternalKVDSparkBank.globCap)
                let bS = Self.pack5DKV(extDS.dsKvSwa, activeRows: dsSwaR)
                entries.append(.init(bank: "dspark", name: "kv_swa", activeRows: dsSwaR, rowStrideBytes: 256, heads: 32, byteCount: bS.count))
                payloads.append(bS)
                let bG = Self.pack5DKV(extDS.dsKvGlob, activeRows: dsGlobR)
                entries.append(.init(bank: "dspark", name: "kv_glob", activeRows: dsGlobR, rowStrideBytes: 256, heads: 16, byteCount: bG.count))
                payloads.append(bG)
            }
        } else {
            let banksToSave = allLLMBanks + (stDSpark.map { [$0] } ?? [])
            for bank in banksToSave {
                let activePos = (bank.bankId == "dspark") ? dsparkPosition : position
                for name in bank.orderedNames {
                    guard let t = bank.tensors[name] else { continue }
                    if name.hasSuffix("_k_cache") || name.hasSuffix("_v_cache") {
                        let cap = t.shape[1]
                        let activeRows = min(activePos, cap)
                        let rowBytes = t.shape[2] * 2
                        let headStride = t.strides[0] * 2
                        let rowStride = t.strides[1] * 2
                        var blob = Data(count: 8 * activeRows * rowBytes)
                        if activeRows > 0 {
                            let src = t.buffer.contents()
                            blob.withUnsafeMutableBytes { dst in
                                for h in 0 ..< 8 {
                                    for r in 0 ..< activeRows {
                                        memcpy(
                                            dst.baseAddress!.advanced(by: (h * activeRows + r) * rowBytes),
                                            src.advanced(by: h * headStride + r * rowStride),
                                            rowBytes
                                        )
                                    }
                                }
                            }
                        }
                        entries.append(.init(bank: bank.bankId, name: name, activeRows: activeRows, rowStrideBytes: rowBytes, heads: 8, byteCount: blob.count))
                        payloads.append(blob)
                    } else {
                        let blob = Data(bytes: t.buffer.contents(), count: t.byteCount)
                        entries.append(.init(bank: bank.bankId, name: name, activeRows: t.shape[0], rowStrideBytes: t.byteCount, heads: 1, byteCount: blob.count))
                        payloads.append(blob)
                    }
                }
            }
        }
        // Append lastLogits + last4Taps
        let lgData = lastLogits.withUnsafeBytes { Data($0) }
        entries.append(.init(bank: "_meta", name: "lastLogits", activeRows: 1, rowStrideBytes: lgData.count, heads: 1, byteCount: lgData.count))
        payloads.append(lgData)
        let tapData = last4Taps.withUnsafeBytes { Data($0) }
        entries.append(.init(bank: "_meta", name: "last4Taps", activeRows: 4, rowStrideBytes: Self.hiddenSize * 2, heads: 1, byteCount: tapData.count))
        payloads.append(tapData)

        let hdr = Inkling2PrefixSnapshotHeader(
            magic: Inkling2PrefixCacheIO.magic, version: isPagedV5 ? 3 : (isStatelessV4 ? 2 : 1),
            tokens: historyTokens, position: position, dsparkPosition: dsparkPosition,
            globalKVCap: globalKVCap, entries: entries
        )
        return (hdr, payloads)
    }

    public func savePrefixSnapshot(to url: URL) throws -> (bytes: Int, ms: Double) {
        // Align active KV to the latest clean prompt-boundary APC checkpoint (guarantees tokens.count == position
        // and dsparkPosition == position - 1 so `/v1/kv_cache/load` hits Radix Paged-APC in <5 ms!).
        if isPagedV5, let latestAPC = pagedAPCs.last, latestAPC.tokens == historyTokens {
            try restorePagedAPC(latestAPC)
        } else if isStatelessV4, !isPagedV5, let latestAPC = inMemoryAPCs.last, latestAPC.tokens == historyTokens {
            restoreInMemoryAPC(latestAPC)
        }
        let (hdr, payloads) = buildPrefixSnapshotPayload()
        return try Inkling2PrefixCacheIO.save(to: url, header: hdr, payloads: payloads)
    }

    /// Registers the active KV/DSpark/token state into the in-memory Radix Paged-APC cache
    /// (used right after loading a named USB4 SSD Project KV Snapshot so the next chat gets a `<5 ms` APC hit!).
    public func registerCurrentStateInAPC() {
        if isPagedV5 {
            capturePagedAPC(imageHash: nil)
        } else {
            captureInMemoryAPC()
        }
    }

    /// Non-blocking USB4 SSD snapshot write (`F_NOCACHE` offloaded to background utility queue so GPU never stalls).
    public func savePrefixSnapshotAsync(to url: URL) {
        let (hdr, payloads) = buildPrefixSnapshotPayload()
        DispatchQueue.global(qos: .utility).async {
            _ = try? Inkling2PrefixCacheIO.save(to: url, header: hdr, payloads: payloads)
        }
    }

    @discardableResult
    public func restorePrefixSnapshot(from url: URL) throws -> (tokens: [Int], position: Int, ms: Double) {
        if isPagedV5 && useMTLIOSnapshots {
            // Release older in-memory APC snapshots so physical pages 0 ..< nPages are 100% contiguous for zero-copy DMA!
            while !pagedAPCs.isEmpty {
                releasePagedAPC(pagedAPCs.removeFirst())
            }
            reset()
            var pagedMap: [String: PagedExternalKVStageBank] = [:]
            for b in allPagedBanks { pagedMap[b.bankId] = b }
            var directContiguous: [String: Bool] = [:]
            var directTokCount: [String: Int] = [:]

            let (hdr, fallbackPayloads, dmaBytes, ms) = try Inkling2PrefixCacheIO.loadDirectMetalIO(
                from: url,
                device: device,
                prepareFromHeader: { hdr in
                    for e in hdr.entries where e.name == "kv_glob_q8" {
                        if e.bank == "dspark", let pDS = pagedDSpark {
                            directContiguous["dspark"] = try pDS.globPool.prepareContiguousPagesForDirectIO(tokenCount: e.activeRows)
                            directTokCount["dspark"] = e.activeRows
                        } else if let bank = pagedMap[e.bank] {
                            directContiguous[e.bank] = try bank.globPool.prepareContiguousPagesForDirectIO(tokenCount: e.activeRows)
                            directTokCount[e.bank] = e.activeRows
                        }
                    }
                },
                resolveDirectTarget: { e in
                    if e.bank == "dspark", let pDS = pagedDSpark, directContiguous["dspark"] == true {
                        switch e.name {
                        case "kv_glob_q8": return (pDS.globPool.kvGlobQ8.buffer, 0)
                        case "kv_glob_sc": return (pDS.globPool.kvGlobSc.buffer, 0)
                        default: return nil
                        }
                    }
                    guard let bank = pagedMap[e.bank] else { return nil }
                    switch e.name {
                    case "conv_kv": return (bank.convKv.buffer, 0)
                    case "conv_hm": return (bank.convHm.buffer, 0)
                    case "kv_glob_q8": return (directContiguous[e.bank] == true) ? (bank.globPool.kvGlobQ8.buffer, 0) : nil
                    case "kv_glob_sc": return (directContiguous[e.bank] == true) ? (bank.globPool.kvGlobSc.buffer, 0) : nil
                    case "kv_mm": return (directContiguous[e.bank] == true && bank.globPool.kvMm != nil) ? (bank.globPool.kvMm!.buffer, 0) : nil
                    case "kv_mm_sc": return (directContiguous[e.bank] == true && bank.globPool.kvMmSc != nil) ? (bank.globPool.kvMmSc!.buffer, 0) : nil
                    default: return nil
                    }
                }
            )
            // Unpack small residual blobs (_meta & packed kv_swa) and finalize partial-page Quest shadows
            var pendingPools: [String: (q8: Data?, sc: Data?, mm: Data?, ms: Data?, tokCount: Int)] = [:]
            for (idx, blob) in fallbackPayloads {
                let e = hdr.entries[idx]
                if e.bank == "_meta" {
                    if e.name == "lastLogits" {
                        self.lastLogits = blob.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                    } else if e.name == "last4Taps" {
                        self.last4Taps = blob.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)) }
                    }
                    continue
                }
                if e.bank == "dflash2", let dfB = dflash2Bank {
                    if e.name == "kv_swa" {
                        Self.unpack5DKV(blob, into: dfB.dfKvSwa, activeRows: e.activeRows)
                    }
                    continue
                }
                if e.bank == "dspark", let pDS = pagedDSpark {
                    switch e.name {
                    case "kv_swa": Self.unpack5DKV(blob, into: pDS.dsKvSwa, activeRows: e.activeRows)
                    case "kv_glob_q8":
                        var cur = pendingPools["dspark"] ?? (nil, nil, nil, nil, e.activeRows)
                        cur.q8 = blob; cur.tokCount = e.activeRows; pendingPools["dspark"] = cur
                    case "kv_glob_sc":
                        var cur = pendingPools["dspark"] ?? (nil, nil, nil, nil, e.activeRows)
                        cur.sc = blob; pendingPools["dspark"] = cur
                    default: break
                    }
                    continue
                }
                guard let bank = pagedMap[e.bank] else { continue }
                switch e.name {
                case "kv_swa": Self.unpack5DKV(blob, into: bank.kvSwa, activeRows: e.activeRows)
                case "conv_kv": _ = blob.withUnsafeBytes { memcpy(bank.convKv.buffer.contents(), $0.baseAddress!, min($0.count, bank.convKv.byteCount)) }
                case "conv_hm": _ = blob.withUnsafeBytes { memcpy(bank.convHm.buffer.contents(), $0.baseAddress!, min($0.count, bank.convHm.byteCount)) }
                case "kv_glob_q8":
                    var cur = pendingPools[e.bank] ?? (nil, nil, nil, nil, e.activeRows)
                    cur.q8 = blob; cur.tokCount = e.activeRows; pendingPools[e.bank] = cur
                case "kv_glob_sc":
                    var cur = pendingPools[e.bank] ?? (nil, nil, nil, nil, e.activeRows)
                    cur.sc = blob; pendingPools[e.bank] = cur
                case "kv_mm":
                    var cur = pendingPools[e.bank] ?? (nil, nil, nil, nil, e.activeRows)
                    cur.mm = blob; pendingPools[e.bank] = cur
                case "kv_mm_sc":
                    var cur = pendingPools[e.bank] ?? (nil, nil, nil, nil, e.activeRows)
                    cur.ms = blob; pendingPools[e.bank] = cur
                default: break
                }
            }
            for (bankId, isContig) in directContiguous where isContig {
                let tc = directTokCount[bankId] ?? hdr.position
                if bankId == "dspark", let pDS = pagedDSpark {
                    pDS.globPool.finalizeDirectIO(tokenCount: tc)
                } else if let bank = pagedMap[bankId] {
                    bank.globPool.finalizeDirectIO(tokenCount: tc)
                }
            }
            for bankId in Array(pendingPools.keys) {
                guard let p = pendingPools.removeValue(forKey: bankId), let q8 = p.q8, let sc = p.sc else { continue }
                if bankId == "dspark", let pDS = pagedDSpark {
                    try pDS.globPool.importActivePagesData(q8: q8, sc: sc, mm: nil, mmSc: nil, tokenCount: p.tokCount)
                } else if let bank = pagedMap[bankId] {
                    try bank.globPool.importActivePagesData(q8: q8, sc: sc, mm: p.mm, mmSc: p.ms, tokenCount: p.tokCount)
                }
            }
            self.historyTokens = hdr.tokens
            self.position = hdr.position
            self.dsparkPosition = hdr.dsparkPosition
            let dmaMB = Double(dmaBytes) / 1_048_576.0
            let gbps = ms > 0 ? (Double(dmaBytes) / 1e9) / (ms / 1000.0) : 0.0
            print(String(format: "[kv-snapshot-load] mode=mtlio_dma dma=%.1fMB load=%.1fms (%.2f GB/s) tokens=%d", dmaMB, ms, gbps, hdr.tokens.count))
            fflush(stdout)
            return (hdr.tokens, hdr.position, ms)
        }
        var (hdr, payloads, ms) = try Inkling2PrefixCacheIO.load(from: url)
        reset()
        if isPagedV5 {
            var pagedMap: [String: PagedExternalKVStageBank] = [:]
            for b in allPagedBanks { pagedMap[b.bankId] = b }
            var pendingPools: [String: (q8: Data?, sc: Data?, mm: Data?, ms: Data?, tokCount: Int)] = [:]
            for idx in 0 ..< min(hdr.entries.count, payloads.count) {
                let e = hdr.entries[idx]
                let blob = payloads[idx]
                payloads[idx] = Data() // release immediately to avoid holding multi-GB snapshot in Malloc Large
                if e.bank == "_meta" {
                    if e.name == "lastLogits" {
                        self.lastLogits = blob.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                    } else if e.name == "last4Taps" {
                        self.last4Taps = blob.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)) }
                    }
                    continue
                }
                if e.bank == "dflash2", let dfB = dflash2Bank {
                    if e.name == "kv_swa" {
                        Self.unpack5DKV(blob, into: dfB.dfKvSwa, activeRows: e.activeRows)
                    }
                    continue
                }
                if e.bank == "dspark", let pDS = pagedDSpark {
                    switch e.name {
                    case "kv_swa": Self.unpack5DKV(blob, into: pDS.dsKvSwa, activeRows: e.activeRows)
                    case "kv_glob_q8":
                        var cur = pendingPools["dspark"] ?? (nil, nil, nil, nil, e.activeRows)
                        cur.q8 = blob; cur.tokCount = e.activeRows; pendingPools["dspark"] = cur
                    case "kv_glob_sc":
                        var cur = pendingPools["dspark"] ?? (nil, nil, nil, nil, e.activeRows)
                        cur.sc = blob; pendingPools["dspark"] = cur
                    default: break
                    }
                    continue
                }
                guard let bank = pagedMap[e.bank] else { continue }
                switch e.name {
                case "kv_swa": Self.unpack5DKV(blob, into: bank.kvSwa, activeRows: e.activeRows)
                case "conv_kv": _ = blob.withUnsafeBytes { memcpy(bank.convKv.buffer.contents(), $0.baseAddress!, min($0.count, bank.convKv.byteCount)) }
                case "conv_hm": _ = blob.withUnsafeBytes { memcpy(bank.convHm.buffer.contents(), $0.baseAddress!, min($0.count, bank.convHm.byteCount)) }
                case "kv_glob_q8":
                    var cur = pendingPools[e.bank] ?? (nil, nil, nil, nil, e.activeRows)
                    cur.q8 = blob; cur.tokCount = e.activeRows; pendingPools[e.bank] = cur
                case "kv_glob_sc":
                    var cur = pendingPools[e.bank] ?? (nil, nil, nil, nil, e.activeRows)
                    cur.sc = blob; pendingPools[e.bank] = cur
                case "kv_mm":
                    var cur = pendingPools[e.bank] ?? (nil, nil, nil, nil, e.activeRows)
                    cur.mm = blob; pendingPools[e.bank] = cur
                case "kv_mm_sc":
                    var cur = pendingPools[e.bank] ?? (nil, nil, nil, nil, e.activeRows)
                    cur.ms = blob; pendingPools[e.bank] = cur
                default: break
                }
            }
            for bankId in Array(pendingPools.keys) {
                guard let p = pendingPools.removeValue(forKey: bankId), let q8 = p.q8, let sc = p.sc else { continue }
                if bankId == "dspark", let pDS = pagedDSpark {
                    try pDS.globPool.importActivePagesData(q8: q8, sc: sc, mm: nil, mmSc: nil, tokenCount: p.tokCount)
                } else if let bank = pagedMap[bankId] {
                    try bank.globPool.importActivePagesData(q8: q8, sc: sc, mm: p.mm, mmSc: p.ms, tokenCount: p.tokCount)
                }
            }
        } else if isStatelessV4 {
            var extMap: [String: ExternalKVStageBank] = [:]
            for b in allExtBanks { extMap[b.bankId] = b }
            for (e, blob) in zip(hdr.entries, payloads) {
                if e.bank == "_meta" {
                    if e.name == "lastLogits" {
                        self.lastLogits = blob.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                    } else if e.name == "last4Taps" {
                        self.last4Taps = blob.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)) }
                    }
                    continue
                }
                if e.bank == "dflash2", let dfB = dflash2Bank {
                    if e.name == "kv_swa" { Self.unpack5DKV(blob, into: dfB.dfKvSwa, activeRows: e.activeRows) }
                    continue
                }
                if e.bank == "dspark", let extDS = extDSpark {
                    if e.name == "kv_swa" { Self.unpack5DKV(blob, into: extDS.dsKvSwa, activeRows: e.activeRows) }
                    else if e.name == "kv_glob" { Self.unpack5DKV(blob, into: extDS.dsKvGlob, activeRows: e.activeRows) }
                    continue
                }
                guard let bank = extMap[e.bank] else { continue }
                switch e.name {
                case "kv_swa": Self.unpack5DKV(blob, into: bank.kvSwa, activeRows: e.activeRows)
                case "kv_glob": Self.unpack5DKV(blob, into: bank.kvGlob, activeRows: e.activeRows)
                case "conv_kv": _ = blob.withUnsafeBytes { memcpy(bank.convKv.buffer.contents(), $0.baseAddress!, min($0.count, bank.convKv.byteCount)) }
                case "conv_hm": _ = blob.withUnsafeBytes { memcpy(bank.convHm.buffer.contents(), $0.baseAddress!, min($0.count, bank.convHm.byteCount)) }
                default: break
                }
            }
        } else {
            var bankMap: [String: StageStateBank] = [:]
            for b in allLLMBanks { bankMap[b.bankId] = b }
            if let ds = stDSpark { bankMap[ds.bankId] = ds }
            for (e, blob) in zip(hdr.entries, payloads) {
                if e.bank == "_meta" {
                    if e.name == "lastLogits" {
                        self.lastLogits = blob.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                    } else if e.name == "last4Taps" {
                        self.last4Taps = blob.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)) }
                    }
                    continue
                }
                guard let bank = bankMap[e.bank], let t = bank.tensors[e.name] else { continue }
                if e.name.hasSuffix("_k_cache") || e.name.hasSuffix("_v_cache") {
                    let rowBytes = e.rowStrideBytes
                    let headStride = t.strides[0] * 2
                    let rowStride = t.strides[1] * 2
                    let dst = t.buffer.contents()
                    if e.activeRows > 0 {
                        blob.withUnsafeBytes { src in
                            for h in 0 ..< e.heads {
                                for r in 0 ..< e.activeRows {
                                    memcpy(
                                        dst.advanced(by: h * headStride + r * rowStride),
                                        src.baseAddress!.advanced(by: (h * e.activeRows + r) * rowBytes),
                                        rowBytes
                                    )
                                }
                            }
                        }
                    }
                } else {
                    _ = blob.withUnsafeBytes { memcpy(t.buffer.contents(), $0.baseAddress!, min($0.count, t.byteCount)) }
                }
            }
        }
        self.position = hdr.position
        self.dsparkPosition = hdr.dsparkPosition
        self.historyTokens = hdr.tokens
        return (hdr.tokens, hdr.position, ms)
    }
}
