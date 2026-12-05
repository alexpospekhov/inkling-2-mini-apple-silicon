import CoreAI
import Darwin
import Foundation
@preconcurrency import Metal
import Synchronization

public enum CoreAIInkling2Error: Error, LocalizedError, Sendable {
    case missingArtifact(String)
    case metalUnavailable(String)
    case bufferAllocationFailed(String)
    case missingFunction(String)
    case missingDescriptor(String)
    case invalidImage(String)
    case gpuFailure(String)
    case invalidState(String)

    public var errorDescription: String? {
        switch self {
        case .missingArtifact(let p): return "Missing Core AI artifact: \(p)"
        case .metalUnavailable(let m): return "Metal unavailable: \(m)"
        case .bufferAllocationFailed(let m): return "MTLBuffer allocation failed: \(m)"
        case .missingFunction(let m): return "Missing Core AI function: \(m)"
        case .missingDescriptor(let m): return "Missing Core AI descriptor: \(m)"
        case .invalidImage(let m): return "Invalid image: \(m)"
        case .gpuFailure(let m): return "GPU command buffer error: \(m)"
        case .invalidState(let m): return "Invalid state: \(m)"
        }
    }
}

// MARK: - GPU Error Recording Command Queue (apple/coreai-models pattern)

public final class GPUErrorHolder: Sendable {
    private let first = Mutex<(any Error)?>(nil)

    public init() {}

    public var error: (any Error)? { first.withLock { $0 } }

    public func record(_ error: any Error) {
        first.withLock { if $0 == nil { $0 = error } }
    }

    public func reset() {
        first.withLock { $0 = nil }
    }
}

/// Forwards all MTLCommandQueue operations while recording any failed GPU command buffers.
public final class ErrorRecordingCommandQueue: NSObject, MTLCommandQueue, @unchecked Sendable {
    public let base: any MTLCommandQueue
    public let errors: GPUErrorHolder
    private let setsLock = NSLock()
    private var pinnedSetIds: Set<ObjectIdentifier> = []
    private var trackedSets: [ObjectIdentifier: any MTLResidencySet] = [:]

    public init(_ base: any MTLCommandQueue, errors: GPUErrorHolder) {
        self.base = base
        self.errors = errors
    }

    public var label: String? {
        get { base.label }
        set { base.label = newValue }
    }
    public var device: any MTLDevice { base.device }

    public func makeCommandBuffer() -> (any MTLCommandBuffer)? { recording(base.makeCommandBuffer()) }
    public func makeCommandBuffer(descriptor: MTLCommandBufferDescriptor) -> (any MTLCommandBuffer)? {
        recording(base.makeCommandBuffer(descriptor: descriptor))
    }
    public func makeCommandBufferWithUnretainedReferences() -> (any MTLCommandBuffer)? {
        recording(base.makeCommandBufferWithUnretainedReferences())
    }
    public func insertDebugCaptureBoundary() { base.insertDebugCaptureBoundary() }

    public func addPinnedResidencySet(_ residencySet: any MTLResidencySet) {
        setsLock.withLock {
            pinnedSetIds.insert(ObjectIdentifier(residencySet as AnyObject))
        }
        base.addResidencySet(residencySet)
    }

    public func addResidencySet(_ residencySet: any MTLResidencySet) {
        let oid = ObjectIdentifier(residencySet as AnyObject)
        setsLock.withLock {
            if !pinnedSetIds.contains(oid) { trackedSets[oid] = residencySet }
        }
        base.addResidencySet(residencySet)
    }
    public func removeResidencySet(_ residencySet: any MTLResidencySet) {
        let oid = ObjectIdentifier(residencySet as AnyObject)
        setsLock.withLock { _ = trackedSets.removeValue(forKey: oid) }
        base.removeResidencySet(residencySet)
    }
    public func __addResidencySets(_ residencySets: UnsafePointer<any MTLResidencySet>, count: Int) {
        setsLock.withLock {
            for i in 0 ..< count {
                let rs = residencySets[i]
                let oid = ObjectIdentifier(rs as AnyObject)
                if !pinnedSetIds.contains(oid) { trackedSets[oid] = rs }
            }
        }
        base.__addResidencySets(residencySets, count: count)
    }
    public func __removeResidencySets(_ residencySets: UnsafePointer<any MTLResidencySet>, count: Int) {
        setsLock.withLock {
            for i in 0 ..< count {
                _ = trackedSets.removeValue(forKey: ObjectIdentifier(residencySets[i] as AnyObject))
            }
        }
        base.__removeResidencySets(residencySets, count: count)
    }

    @discardableResult
    public func evictTransientResidencySets(minBytes: Int = 0, log: Bool = false) -> (count: Int, bytes: Int) {
        let toRemove: [any MTLResidencySet] = setsLock.withLock {
            var out: [any MTLResidencySet] = []
            for (oid, rs) in trackedSets {
                if log {
                    fputs(String(format: "[residency] tracked label=%@ allocs=%d size=%.1fMB\n",
                                 rs.label ?? "nil", rs.allocationCount, Double(rs.allocatedSize) / 1e6), stderr)
                }
                if Int(rs.allocatedSize) >= minBytes {
                    out.append(rs)
                    trackedSets.removeValue(forKey: oid)
                }
            }
            return out
        }
        var totalBytes = 0
        for rs in toRemove {
            totalBytes += Int(rs.allocatedSize)
            base.removeResidencySet(rs)
        }
        if log {
            fputs(String(format: "[residency] evicted count=%d total=%.1fMB\n", toRemove.count, Double(totalBytes) / 1e6), stderr)
        }
        return (toRemove.count, totalBytes)
    }

    public override func forwardingTarget(for aSelector: Selector!) -> Any? { base }
    public override func responds(to aSelector: Selector!) -> Bool {
        super.responds(to: aSelector) || base.responds(to: aSelector)
    }

    private func recording(_ commandBuffer: (any MTLCommandBuffer)?) -> (any MTLCommandBuffer)? {
        let errors = self.errors
        commandBuffer?.addCompletedHandler { buffer in
            if let error = buffer.error {
                errors.record(error)
            } else if buffer.status == .error {
                errors.record(CoreAIInkling2Error.gpuFailure("GPU command buffer completed with .error status"))
            }
        }
        return commandBuffer
    }
}

// MARK: - Zero-Copy Core AI Shared Metal Tensor

/// Pre-allocated `.storageModeShared` MTLBuffer honoring `NDArrayDescriptor.preferredStrides` & `minimumByteCount`.
public final class SharedMetalTensor: @unchecked Sendable {
    public let name: String
    public let buffer: any MTLBuffer
    public let shape: [Int]
    public let strides: [Int]
    public let scalarType: NDArray.ScalarType
    public let byteCount: Int

    public init(
        name: String,
        device: any MTLDevice,
        descriptor: NDArrayDescriptor
    ) throws {
        self.name = name
        self.shape = descriptor.shape
        self.strides = descriptor.preferredStrides
        self.scalarType = descriptor.scalarType
        let minBytes = max(descriptor.minimumByteCount, 16)
        guard let buf = device.makeBuffer(length: minBytes, options: .storageModeShared) else {
            throw CoreAIInkling2Error.bufferAllocationFailed("\(name) (\(minBytes) bytes)")
        }
        memset(buf.contents(), 0, minBytes)
        self.buffer = buf
        self.byteCount = minBytes
    }

    public init(
        name: String,
        device: any MTLDevice,
        shape: [Int],
        scalarType: NDArray.ScalarType
    ) throws {
        self.name = name
        self.shape = shape
        var st = [Int](repeating: 1, count: shape.count)
        if shape.count > 1 {
            for i in stride(from: shape.count - 2, through: 0, by: -1) {
                st[i] = st[i + 1] * shape[i + 1]
            }
        }
        self.strides = st
        self.scalarType = scalarType
        let elemBytes: Int
        switch scalarType {
        case .float16, .bfloat16, .int16, .uint16: elemBytes = 2
        case .float32, .int32, .uint32: elemBytes = 4
        case .float64, .int64, .uint64: elemBytes = 8
        default: elemBytes = 1
        }
        let minBytes = max(shape.reduce(1, *) * elemBytes, 16)
        guard let buf = device.makeBuffer(length: minBytes, options: .storageModeShared) else {
            throw CoreAIInkling2Error.bufferAllocationFailed("\(name) (\(minBytes) bytes)")
        }
        memset(buf.contents(), 0, minBytes)
        self.buffer = buf
        self.byteCount = minBytes
    }

    /// Allocates a page-aligned Mach VM `mmap(MAP_ANON)` zero-filled virtual region wrapped via
    /// `makeBuffer(bytesNoCopy:)` (`0 B` dirty `phys_footprint` for untouched pages — grows physically on write!).
    public init(
        demandPagedName name: String,
        device: any MTLDevice,
        shape: [Int],
        scalarType: NDArray.ScalarType
    ) throws {
        self.name = name
        self.shape = shape
        var st = [Int](repeating: 1, count: shape.count)
        if shape.count > 1 {
            for i in stride(from: shape.count - 2, through: 0, by: -1) {
                st[i] = st[i + 1] * shape[i + 1]
            }
        }
        self.strides = st
        self.scalarType = scalarType
        let elemBytes: Int
        switch scalarType {
        case .float16, .bfloat16, .int16, .uint16: elemBytes = 2
        case .float32, .int32, .uint32: elemBytes = 4
        case .float64, .int64, .uint64: elemBytes = 8
        default: elemBytes = 1
        }
        let pageSize = Int(getpagesize())
        let rawBytes = max(shape.reduce(1, *) * elemBytes, pageSize)
        let alignedBytes = ((rawBytes + pageSize - 1) / pageSize) * pageSize
        if ProcessInfo.processInfo.environment["INKLING2_KV_ALLOC"] == "native" {
            guard let buf = device.makeBuffer(length: alignedBytes, options: .storageModeShared) else {
                throw CoreAIInkling2Error.bufferAllocationFailed("native \(name) (\(alignedBytes) bytes)")
            }
            self.buffer = buf
            self.byteCount = alignedBytes
            return
        }
        guard let ptr = mmap(nil, alignedBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0),
            ptr != MAP_FAILED
        else {
            throw CoreAIInkling2Error.bufferAllocationFailed("mmap \(name) (\(alignedBytes) bytes)")
        }
        guard let buf = device.makeBuffer(
            bytesNoCopy: ptr,
            length: alignedBytes,
            options: .storageModeShared,
            deallocator: { p, len in _ = munmap(p, len) }
        ) else {
            _ = munmap(ptr, alignedBytes)
            throw CoreAIInkling2Error.bufferAllocationFailed("bytesNoCopy \(name) (\(alignedBytes) bytes)")
        }
        self.buffer = buf
        self.byteCount = alignedBytes
    }

    public func zero() {
        memset(buffer.contents(), 0, byteCount)
    }

    public func makeAsyncValue() -> InferenceFunction.AsyncValue {
        InferenceFunction.AsyncValue(
            unsafeBuffer: buffer, scalarType: scalarType, shape: shape, strides: strides
        )
    }

    public func makeAsyncMutableValue() -> InferenceFunction.AsyncMutableValue {
        InferenceFunction.AsyncMutableValue(
            unsafeBuffer: buffer, scalarType: scalarType, shape: shape, strides: strides
        )
    }

    /// Inserts a zero-copy `NDArray.MutableRawView` over this `.storageModeShared` `MTLBuffer` into `views`.
    @_lifetime(views: borrow self)
    public func insertMutableView(into views: inout InferenceFunction.MutableViews, for key: String) {
        let buf = self.buffer
        let raw = unsafe NDArray.MutableRawView(
            metalBuffer: buf, byteOffset: 0, scalarType: scalarType, shape: shape, strides: strides
        )
        views.insert(raw, for: key)
        views = unsafe _overrideLifetime(consume views, borrowing: self)
    }

    /// Returns a zero-copy `NDArray.RawView` over this `.storageModeShared` `MTLBuffer` (caller keeps `self` alive across `.run`).
    @_unsafeNonescapableResult
    @_lifetime(immortal)
    public func makeImmortalRawView() -> NDArray.RawView {
        unsafe NDArray.RawView(
            metalBuffer: buffer, byteOffset: 0, scalarType: scalarType, shape: shape, strides: strides
        )
    }

    /// Returns a zero-copy `NDArray.MutableRawView` over this `.storageModeShared` `MTLBuffer` (caller keeps `self` alive across `.run`).
    @_unsafeNonescapableResult
    @_lifetime(immortal)
    public func makeImmortalMutableRawView() -> NDArray.MutableRawView {
        unsafe NDArray.MutableRawView(
            metalBuffer: buffer, byteOffset: 0, scalarType: scalarType, shape: shape, strides: strides
        )
    }

    /// Snapshot tiny input tensor into a contiguous `NDArray` for `InferenceFunction.run(inputs:)`.
    public func copyToNDArray() -> NDArray {
        var arr = NDArray(shape: shape, scalarType: scalarType)
        let mv = arr.mutableRawView()
        mv.withUnsafeMutableBytes { dstPtr, _, _ in
            _ = memcpy(dstPtr, buffer.contents(), byteCount)
        }
        return arr
    }
}

// MARK: - Zero-MLX Pure Swift Safetensors Reader (for Vision stem & golden fixtures)

public struct SafeTensorSlice: Sendable {
    public let dtype: String
    public let shape: [Int]
    public let data: Data

    public func asFloat32Array() -> [Float] {
        data.withUnsafeBytes { raw in
            Array(raw.bindMemory(to: Float.self))
        }
    }

    public func asInt32Array() -> [Int32] {
        data.withUnsafeBytes { raw in
            Array(raw.bindMemory(to: Int32.self))
        }
    }
}

public enum PureSafetensors {
    public static func load(from url: URL) throws -> [String: SafeTensorSlice] {
        let blob = try Data(contentsOf: url, options: .mappedIfSafe)
        guard blob.count >= 8 else {
            throw CoreAIInkling2Error.missingArtifact("Truncated safetensors: \(url.path)")
        }
        let hdrLen = blob.withUnsafeBytes { Int($0.load(as: UInt64.self).littleEndian) }
        let dataStart = 8 + hdrLen
        guard dataStart <= blob.count else {
            throw CoreAIInkling2Error.missingArtifact("Corrupt safetensors header: \(url.path)")
        }
        let hdrData = blob.subdata(in: 8 ..< dataStart)
        guard let obj = try JSONSerialization.jsonObject(with: hdrData) as? [String: Any] else {
            throw CoreAIInkling2Error.missingArtifact("Invalid JSON header in \(url.path)")
        }
        var out: [String: SafeTensorSlice] = [:]
        out.reserveCapacity(obj.count)
        for (k, v) in obj where k != "__metadata__" {
            guard let dict = v as? [String: Any],
                let dtype = dict["dtype"] as? String,
                let shape = dict["shape"] as? [Int],
                let offs = dict["data_offsets"] as? [Int],
                offs.count == 2
            else { continue }
            let slice = blob.subdata(in: (dataStart + offs[0]) ..< (dataStart + offs[1]))
            out[k] = SafeTensorSlice(dtype: dtype, shape: shape, data: slice)
        }
        return out
    }
}
