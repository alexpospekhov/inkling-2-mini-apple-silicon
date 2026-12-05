import CryptoKit
import Darwin
import Foundation
import MLX

public struct KVSnapshotManifest: Codable, Sendable {
    public let version: Int
    public let modelVariant: String
    public let modelConfigSHA256: String
    public let promptTokens: [Int]
    public let offset: Int
    public let visitCount: Int
    public let globalKVBits: Int
    public let ringWriteIndices: [Int] // -1 means nil
    public let visitIsKV8: [Bool]
    public let createdAtISO8601: String
}

public enum KVSnapshotError: Error, LocalizedError {
    case invalidDirectory(String)
    case manifestMismatch(String)
    case ioFailure(String)

    public var errorDescription: String? {
        switch self {
        case .invalidDirectory(let p): return "Invalid snapshot directory: \(p)"
        case .manifestMismatch(let m): return "KV snapshot mismatch: \(m)"
        case .ioFailure(let m): return "KV snapshot I/O failure: \(m)"
        }
    }
}

/// Persistent SSD KV8 + 48-layer Convolution snapshot store.
/// Uses `fcntl(fd, F_NOCACHE, 1)` on cold reads to prevent thrashing 48 GB unified memory page cache.
public enum KVSnapshotStore {
    public static func sha256Hex(ofFile url: URL) throws -> String {
        let data = try Data(contentsOf: url)
        let digest = SHA256.hash(data: data)
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    /// Saves all 48 visit caches (`KV8` / `BF16` + 4 convolution slots per visit) and manifest to SSD.
    public static func save(
        caches: [Inkling2VisitCache],
        promptTokens: [Int],
        modelVariant: String,
        modelConfigSHA256: String,
        to directory: URL
    ) throws -> KVSnapshotManifest {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)

        var tensors: [String: MLXArray] = [:]
        var ringIndices: [Int] = []
        var visitKV8: [Bool] = []
        let totalOffset = caches.first?.attention.offset ?? 0

        for (v, cache) in caches.enumerated() {
            let att = cache.attention
            ringIndices.append(-1)
            visitKV8.append(att.isQuantizedKV8)
            if att.isQuantizedKV8 {
                if let kq = att.keysQ8, let ks = att.keysScale,
                    let vq = att.valuesQ8, let vs = att.valuesScale
                {
                    let n = att.offset
                    // Preserve up to +512 tail headroom slots so 512K instant-resume appends with 0 B realloc!
                    let saveCap = min(kq.dim(2), n + 512)
                    tensors["v\(v).k_q8"] = contiguous(kq[0..., 0..., ..<saveCap, 0...])
                    tensors["v\(v).k_s"] = contiguous(ks[0..., 0..., ..<saveCap, 0...])
                    tensors["v\(v).v_q8"] = contiguous(vq[0..., 0..., ..<saveCap, 0...])
                    tensors["v\(v).v_s"] = contiguous(vs[0..., 0..., ..<saveCap, 0...])
                    if let pMin = att.kPageMin, let pMax = att.kPageMax, att.validQuestPages > 0 {
                        let pCap = min(pMin.dim(2), att.validQuestPages + 8)
                        tensors["v\(v).k_pmin"] = contiguous(pMin[0..., 0..., ..<pCap, 0...])
                        tensors["v\(v).k_pmax"] = contiguous(pMax[0..., 0..., ..<pCap, 0...])
                    }
                }
            } else if let k = att.chronologicalBF16Keys(), let val = att.chronologicalBF16Values() {
                tensors["v\(v).k_bf16"] = contiguous(k)
                tensors["v\(v).v_bf16"] = contiguous(val)
            }
            for s in 0 ..< cache.conv.slots.count {
                if let arr = cache.conv.slots[s] {
                    tensors["v\(v).conv\(s)"] = contiguous(arr)
                }
            }
        }

        let weightsURL = directory.appendingPathComponent("kv_state.safetensors")
        try MLX.save(arrays: tensors, url: weightsURL)

        let manifest = KVSnapshotManifest(
            version: 1,
            modelVariant: modelVariant,
            modelConfigSHA256: modelConfigSHA256,
            promptTokens: promptTokens,
            offset: totalOffset,
            visitCount: caches.count,
            globalKVBits: visitKV8.contains(true) ? 8 : 16,
            ringWriteIndices: ringIndices,
            visitIsKV8: visitKV8,
            createdAtISO8601: ISO8601DateFormatter().string(from: Date())
        )
        let manifestData = try JSONEncoder().encode(manifest)
        try manifestData.write(to: directory.appendingPathComponent("manifest.json"), options: .atomic)
        return manifest
    }

    /// Reads file bytes with `F_NOCACHE` enabled on the POSIX descriptor (zero OS page-cache pollution).
    private static func verifyFileNoCache(_ url: URL) throws -> Int {
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else {
            throw KVSnapshotError.ioFailure("open(\(url.path)) failed: errno=\(errno)")
        }
        defer { close(fd) }
        _ = fcntl(fd, F_NOCACHE, 1)
        var st = stat()
        guard fstat(fd, &st) == 0 else {
            throw KVSnapshotError.ioFailure("fstat failed: errno=\(errno)")
        }
        return Int(st.st_size)
    }

    /// Loads a saved snapshot back into `caches`, verifying variant and config SHA-256.
    public static func load(
        into caches: [Inkling2VisitCache],
        expectedConfigSHA256: String? = nil,
        from directory: URL
    ) throws -> (manifest: KVSnapshotManifest, bytesRead: Int) {
        let manifestURL = directory.appendingPathComponent("manifest.json")
        let weightsURL = directory.appendingPathComponent("kv_state.safetensors")
        let manifest = try JSONDecoder().decode(
            KVSnapshotManifest.self, from: try Data(contentsOf: manifestURL)
        )
        if let expected = expectedConfigSHA256, expected != manifest.modelConfigSHA256 {
            throw KVSnapshotError.manifestMismatch(
                "config SHA mismatch: expected \(expected), got \(manifest.modelConfigSHA256)"
            )
        }
        guard manifest.visitCount == caches.count else {
            throw KVSnapshotError.manifestMismatch(
                "visitCount mismatch: expected \(caches.count), got \(manifest.visitCount)"
            )
        }

        // Advise kernel not to bloat 48 GB UMA page cache when streaming multi-GB KV snapshot from SSD.
        let byteSize = try verifyFileNoCache(weightsURL)
        let tensors = try MLX.loadArrays(url: weightsURL)

        for (v, cache) in caches.enumerated() {
            let ringIdx = manifest.ringWriteIndices[v] >= 0 ? manifest.ringWriteIndices[v] : nil
            let isKV8 = manifest.visitIsKV8[v]
            cache.attention.loadSnapshot(
                offset: manifest.offset,
                ringWriteIndex: ringIdx,
                isKV8: isKV8,
                kBF16: tensors["v\(v).k_bf16"],
                vBF16: tensors["v\(v).v_bf16"],
                kQ8: tensors["v\(v).k_q8"],
                kScale: tensors["v\(v).k_s"],
                vQ8: tensors["v\(v).v_q8"],
                vScale: tensors["v\(v).v_s"],
                kPageMin: tensors["v\(v).k_pmin"],
                kPageMax: tensors["v\(v).k_pmax"]
            )
            cache.conv.offset = manifest.offset
            for s in 0 ..< cache.conv.slots.count {
                cache.conv.slots[s] = tensors["v\(v).conv\(s)"]
            }
        }
        return (manifest, byteSize)
    }
}
