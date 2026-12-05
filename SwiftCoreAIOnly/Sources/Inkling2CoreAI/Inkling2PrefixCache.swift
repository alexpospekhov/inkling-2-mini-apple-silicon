import Foundation
@preconcurrency import Metal

/// Persistent Prefix Cache (`apple/coreai-models` #549 pattern) for 100% Native Core AI Inkling-2-Mini.
/// Captures the exact active KV prefix rows (`0 ..< min(pos, cap)`) + all 48×4 ShortConv recurrent states
/// + DSpark context KV caches + last 4 target taps + first next-token logits, persisted via `F_NOCACHE`.
public struct Inkling2PrefixSnapshotHeader: Codable, Sendable {
    public let magic: String
    public let version: Int
    public let tokens: [Int]
    public let position: Int
    public let dsparkPosition: Int
    public let globalKVCap: Int
    public let entries: [EntryMeta]

    public struct EntryMeta: Codable, Sendable {
        public let bank: String
        public let name: String
        public let activeRows: Int
        public let rowStrideBytes: Int
        public let heads: Int
        public let byteCount: Int
    }
}

public enum Inkling2PrefixCacheIO {
    public static let magic = "INK2COREAI_PFX1"
    private static let ioQueueLock = NSLock()
    private nonisolated(unsafe) static var cachedIOQueue: (registryID: UInt64, queue: any MTLIOCommandQueue)? = nil

    /// Pools a single long-lived concurrent `.high` `MTLIOCommandQueue` per `MTLDevice`
    /// (prevents `IOGPU` kernel handle exhaustion across repeated snapshot reloads).
    private static func pooledIOCommandQueue(for device: any MTLDevice) throws -> any MTLIOCommandQueue {
        ioQueueLock.lock()
        defer { ioQueueLock.unlock() }
        if let cached = cachedIOQueue, cached.registryID == device.registryID {
            return cached.queue
        }
        let qDesc = MTLIOCommandQueueDescriptor()
        qDesc.type = .concurrent
        qDesc.priority = .high
        let q = try device.makeIOCommandQueue(descriptor: qDesc)
        cachedIOQueue = (device.registryID, q)
        return q
    }

    /// Writes a compact binary snapshot (4-byte headerLen + JSON header + raw tensor payloads) using `F_NOCACHE`.
    public static func save(
        to url: URL,
        header: Inkling2PrefixSnapshotHeader,
        payloads: [Data]
    ) throws -> (bytes: Int, ms: Double) {
        let t0 = ContinuousClock.now
        let hdrData = try JSONEncoder().encode(header)
        var hdrLenLE = UInt32(hdrData.count).littleEndian

        let fd = open(url.path, O_CREAT | O_WRONLY | O_TRUNC, 0o644)
        guard fd >= 0 else {
            throw CoreAIInkling2Error.invalidState("Cannot open prefix snapshot for write: \(url.path)")
        }
        defer { close(fd) }
        _ = fcntl(fd, F_NOCACHE, 1)

        var total = 0
        let chunkMax = 64 * 1024 * 1024 // 64 MiB chunks: avoids Darwin 2 GiB (INT32_MAX) write() cap & saturates USB4 NVMe F_NOCACHE
        func writeAll(_ ptr: UnsafeRawPointer, _ count: Int) throws {
            var written = 0
            while written < count {
                let toWrite = min(count - written, chunkMax)
                let n = Darwin.write(fd, ptr.advanced(by: written), toWrite)
                if n < 0 {
                    if errno == EINTR { continue }
                    throw CoreAIInkling2Error.invalidState("Short write to \(url.path) (errno=\(errno))")
                }
                if n == 0 {
                    throw CoreAIInkling2Error.invalidState("Zero-byte write to \(url.path)")
                }
                written += n
            }
            total += count
        }

        try withUnsafeBytes(of: &hdrLenLE) { try writeAll($0.baseAddress!, 4) }
        try hdrData.withUnsafeBytes { try writeAll($0.baseAddress!, hdrData.count) }
        for blob in payloads where !blob.isEmpty {
            try blob.withUnsafeBytes { try writeAll($0.baseAddress!, blob.count) }
        }
        return (total, (ContinuousClock.now - t0).milliseconds)
    }

    public static func load(from url: URL) throws -> (header: Inkling2PrefixSnapshotHeader, payloads: [Data], ms: Double) {
        let t0 = ContinuousClock.now
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else {
            throw CoreAIInkling2Error.missingArtifact("Prefix snapshot not found: \(url.path)")
        }
        defer { close(fd) }
        _ = fcntl(fd, F_NOCACHE, 1)

        var st = stat()
        guard fstat(fd, &st) == 0 else {
            throw CoreAIInkling2Error.invalidState("fstat failed on \(url.path)")
        }
        let fileSize = Int(st.st_size)
        guard fileSize >= 8 else {
            throw CoreAIInkling2Error.invalidState("Truncated prefix snapshot: \(url.path)")
        }
        let chunkMax = 64 * 1024 * 1024 // 64 MiB chunks: avoids Darwin 2 GiB (INT32_MAX) read() EINVAL on 128K/256K snapshots!
        func readAll(_ dst: UnsafeMutableRawPointer, _ count: Int) throws {
            var got = 0
            while got < count {
                let toRead = min(count - got, chunkMax)
                let n = Darwin.read(fd, dst.advanced(by: got), toRead)
                if n < 0 {
                    if errno == EINTR { continue }
                    throw CoreAIInkling2Error.invalidState("Read error from \(url.path) (errno=\(errno), got=\(got)/\(count))")
                }
                if n == 0 {
                    throw CoreAIInkling2Error.invalidState("Unexpected EOF reading \(url.path) (got=\(got)/\(count))")
                }
                got += n
            }
        }

        var hdrLenLE: UInt32 = 0
        try withUnsafeMutableBytes(of: &hdrLenLE) { try readAll($0.baseAddress!, 4) }
        let hdrLen = Int(UInt32(littleEndian: hdrLenLE))
        guard hdrLen > 0, 4 + hdrLen <= fileSize else {
            throw CoreAIInkling2Error.invalidState("Corrupt prefix header length (\(hdrLen))")
        }
        var hdrData = Data(count: hdrLen)
        try hdrData.withUnsafeMutableBytes { try readAll($0.baseAddress!, hdrLen) }
        let header = try JSONDecoder().decode(Inkling2PrefixSnapshotHeader.self, from: hdrData)
        guard header.magic == magic else {
            throw CoreAIInkling2Error.invalidState("Prefix snapshot magic mismatch: \(header.magic)")
        }
        var cursor = 4 + hdrLen
        var payloads: [Data] = []
        payloads.reserveCapacity(header.entries.count)
        for e in header.entries {
            guard cursor + e.byteCount <= fileSize else {
                throw CoreAIInkling2Error.invalidState("Prefix snapshot truncated at \(e.bank)/\(e.name)")
            }
            if e.byteCount == 0 {
                payloads.append(Data())
            } else {
                var blob = Data(count: e.byteCount)
                try blob.withUnsafeMutableBytes { try readAll($0.baseAddress!, e.byteCount) }
                payloads.append(blob)
            }
            cursor += e.byteCount
        }
        return (header, payloads, (ContinuousClock.now - t0).milliseconds)
    }

    /// E-045c (Reserve #5): Zero-Copy Hardware DMA Snapshot Loader via `MTLIOCommandQueue` + `MTLIOFileHandle`!
    /// Streams multi-GB `kv_glob_q8` / `kv_glob_sc` / `kv_mm` / `kv_mm_sc` / `conv_*` blobs directly from SSD into
    /// live `.storageModeShared` `MTLBuffer`s (`0` heap `Data` allocations, `0` CPU `memcpy`s, concurrent slices),
    /// overlapping with tiny POSIX reads for `_meta` & packed `kv_swa`.
    public static func loadDirectMetalIO(
        from url: URL,
        device: any MTLDevice,
        prepareFromHeader: (Inkling2PrefixSnapshotHeader) throws -> Void,
        resolveDirectTarget: (Inkling2PrefixSnapshotHeader.EntryMeta) -> (buffer: any MTLBuffer, offset: Int)?
    ) throws -> (header: Inkling2PrefixSnapshotHeader, fallbackPayloads: [Int: Data], dmaBytes: Int, ms: Double) {
        let t0 = ContinuousClock.now
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else {
            throw CoreAIInkling2Error.missingArtifact("Prefix snapshot not found: \(url.path)")
        }
        defer { close(fd) }
        _ = fcntl(fd, F_NOCACHE, 1)

        var st = stat()
        guard fstat(fd, &st) == 0 else {
            throw CoreAIInkling2Error.invalidState("fstat failed on \(url.path)")
        }
        let fileSize = Int(st.st_size)
        guard fileSize >= 8 else {
            throw CoreAIInkling2Error.invalidState("Truncated prefix snapshot: \(url.path)")
        }
        let chunkMax = 64 * 1024 * 1024
        func preadAll(_ dst: UnsafeMutableRawPointer, _ count: Int, _ fileOffset: Int) throws {
            var got = 0
            while got < count {
                let toRead = min(count - got, chunkMax)
                let n = Darwin.pread(fd, dst.advanced(by: got), toRead, off_t(fileOffset + got))
                if n < 0 {
                    if errno == EINTR { continue }
                    throw CoreAIInkling2Error.invalidState("pread error from \(url.path) (errno=\(errno))")
                }
                if n == 0 {
                    throw CoreAIInkling2Error.invalidState("Unexpected EOF reading \(url.path)")
                }
                got += n
            }
        }

        var hdrLenLE: UInt32 = 0
        try withUnsafeMutableBytes(of: &hdrLenLE) { try preadAll($0.baseAddress!, 4, 0) }
        let hdrLen = Int(UInt32(littleEndian: hdrLenLE))
        guard hdrLen > 0, 4 + hdrLen <= fileSize else {
            throw CoreAIInkling2Error.invalidState("Corrupt prefix header length (\(hdrLen))")
        }
        var hdrData = Data(count: hdrLen)
        try hdrData.withUnsafeMutableBytes { try preadAll($0.baseAddress!, hdrLen, 4) }
        let header = try JSONDecoder().decode(Inkling2PrefixSnapshotHeader.self, from: hdrData)
        guard header.magic == magic else {
            throw CoreAIInkling2Error.invalidState("Prefix snapshot magic mismatch: \(header.magic)")
        }

        try prepareFromHeader(header)

        let ioQueue = try pooledIOCommandQueue(for: device)
        let ioHandle = try device.makeIOFileHandle(url: url)
        let ioCB = ioQueue.makeCommandBuffer()

        var cursor = 4 + hdrLen
        var dmaBytes = 0
        var fallbackJobs: [(idx: Int, fileOff: Int, byteCount: Int)] = []

        for (idx, e) in header.entries.enumerated() {
            guard cursor + e.byteCount <= fileSize else {
                throw CoreAIInkling2Error.invalidState("Prefix snapshot truncated at \(e.bank)/\(e.name)")
            }
            if e.byteCount > 0 {
                if let target = resolveDirectTarget(e), target.offset + e.byteCount <= target.buffer.length {
                    // Split large >= 16 MiB tensors into 4 concurrent hardware DMA slices for full USB4/NVMe saturation!
                    let slices = (e.byteCount >= 16 * 1024 * 1024) ? 4 : 1
                    let baseSlice = e.byteCount / slices
                    for s in 0 ..< slices {
                        let sOff = s * baseSlice
                        let sLen = (s == slices - 1) ? (e.byteCount - sOff) : baseSlice
                        ioCB.load(
                            target.buffer, offset: target.offset + sOff, size: sLen,
                            sourceHandle: ioHandle, sourceHandleOffset: cursor + sOff
                        )
                    }
                    dmaBytes += e.byteCount
                } else {
                    fallbackJobs.append((idx, cursor, e.byteCount))
                }
            } else {
                fallbackJobs.append((idx, cursor, 0))
            }
            cursor += e.byteCount
        }

        // Kick off concurrent hardware DMA immediately so it overlaps with tiny _meta/SWA POSIX reads!
        ioCB.commit()

        var fallbackPayloads: [Int: Data] = [:]
        fallbackPayloads.reserveCapacity(fallbackJobs.count)
        for job in fallbackJobs {
            if job.byteCount == 0 {
                fallbackPayloads[job.idx] = Data()
            } else {
                var blob = Data(count: job.byteCount)
                try blob.withUnsafeMutableBytes { try preadAll($0.baseAddress!, job.byteCount, job.fileOff) }
                fallbackPayloads[job.idx] = blob
            }
        }

        ioCB.waitUntilCompleted()
        guard ioCB.status == .complete else {
            throw CoreAIInkling2Error.invalidState("MTLIOCommandQueue load failed: \(ioCB.error?.localizedDescription ?? "status=\(ioCB.status.rawValue)")")
        }
        return (header, fallbackPayloads, dmaBytes, (ContinuousClock.now - t0).milliseconds)
    }
}
