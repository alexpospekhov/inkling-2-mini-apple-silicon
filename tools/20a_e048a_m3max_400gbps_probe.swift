import Foundation
import Metal

// E-048a: M3 Max 400 GB/s LPDDR5-6400 Hardware Bandwidth Ceiling Probe (512 MiB SLC-busted)
guard let device = MTLCreateSystemDefaultDevice(),
      let queue = device.makeCommandQueue() else {
    fatalError("No Metal device")
}

let msl = """
#include <metal_stdlib>
using namespace metal;

kernel void bw_uint1(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]],
                     constant uint& n [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gsize [[threads_per_grid]]) {
    uint acc = 0;
    for (uint i = gid; i < n; i += gsize) acc ^= src[i];
    if (acc == 0xdeadbeefu) dst[gid & 255u] = acc;
}

kernel void bw_uint2(device const uint2* src [[buffer(0)]], device uint* dst [[buffer(1)]],
                     constant uint& n [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gsize [[threads_per_grid]]) {
    uint2 acc = 0;
    for (uint i = gid; i < n; i += gsize) acc ^= src[i];
    if ((acc.x ^ acc.y) == 0xdeadbeefu) dst[gid & 255u] = acc.x;
}

kernel void bw_uint4(device const uint4* src [[buffer(0)]], device uint* dst [[buffer(1)]],
                     constant uint& n [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gsize [[threads_per_grid]]) {
    uint4 acc = 0;
    for (uint i = gid; i < n; i += gsize) acc ^= src[i];
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0xdeadbeefu) dst[gid & 255u] = acc.x;
}

kernel void bw_uint4_u4(device const uint4* src [[buffer(0)]], device uint* dst [[buffer(1)]],
                        constant uint& n [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gsize [[threads_per_grid]]) {
    uint4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    uint stride = gsize * 4;
    for (uint i = gid; i + 3 * gsize < n; i += stride) {
        a0 ^= src[i];
        a1 ^= src[i + gsize];
        a2 ^= src[i + 2 * gsize];
        a3 ^= src[i + 3 * gsize];
    }
    uint4 acc = (a0 ^ a1) ^ (a2 ^ a3);
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0xdeadbeefu) dst[gid & 255u] = acc.x;
}

kernel void bw_uint4_contig4(device const uint4* src [[buffer(0)]], device uint* dst [[buffer(1)]],
                             constant uint& n [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gsize [[threads_per_grid]]) {
    uint4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    uint base = gid * 4;
    uint step = gsize * 4;
    for (uint i = base; i + 3 < n; i += step) {
        a0 ^= src[i];
        a1 ^= src[i + 1];
        a2 ^= src[i + 2];
        a3 ^= src[i + 3];
    }
    uint4 acc = (a0 ^ a1) ^ (a2 ^ a3);
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0xdeadbeefu) dst[gid & 255u] = acc.x;
}

kernel void bw_float4_fma(device const float4* src [[buffer(0)]], device uint* dst [[buffer(1)]],
                          constant uint& n [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gsize [[threads_per_grid]]) {
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    uint stride = gsize * 4;
    for (uint i = gid; i + 3 * gsize < n; i += stride) {
        a0 = fma(src[i], 1.0001f, a0);
        a1 = fma(src[i + gsize], 1.0001f, a1);
        a2 = fma(src[i + 2 * gsize], 1.0001f, a2);
        a3 = fma(src[i + 3 * gsize], 1.0001f, a3);
    }
    float4 s = (a0 + a1) + (a2 + a3);
    if (s.x + s.y + s.z + s.w == 1.234567e30f) dst[gid & 255u] = 1u;
}
"""

let lib = try device.makeLibrary(source: msl, options: nil)
let bytes = 512 * 1024 * 1024 // 512 MiB (>10x 48 MB SLC!)
let sharedBuf = device.makeBuffer(length: bytes, options: [.storageModeShared, .hazardTrackingModeUntracked])!
let privateBuf = device.makeBuffer(length: bytes, options: [.storageModePrivate, .hazardTrackingModeUntracked])!
let dstBuf = device.makeBuffer(length: 4096, options: .storageModeShared)!

// Touch sharedBuf and blit to privateBuf so pages are physical & non-zero
let p = sharedBuf.contents().assumingMemoryBound(to: UInt64.self)
for i in stride(from: 0, to: bytes / 8, by: 2048) { p[i] = UInt64(i) ^ 0xA5A5A5A55A5A5A5A }
let blitCB = queue.makeCommandBuffer()!
let blit = blitCB.makeBlitCommandEncoder()!
blit.copy(from: sharedBuf, sourceOffset: 0, to: privateBuf, destinationOffset: 0, size: bytes)
blit.endEncoding()
blitCB.commit(); blitCB.waitUntilCompleted()

func bench(_ name: String, elemBytes: Int, buf: MTLBuffer, bufLabel: String, tgs: Int, tgCount: Int) -> [String: Any] {
    let fn = lib.makeFunction(name: name)!
    let pso = try! device.makeComputePipelineState(function: fn)
    var n = UInt32(bytes / elemBytes)
    let iters = 24
    let warm = 6
    var timesMs: [Double] = []
    for it in 0 ..< (warm + iters) {
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pso)
        enc.setBuffer(buf, offset: 0, index: 0)
        enc.setBuffer(dstBuf, offset: 0, index: 1)
        enc.setBytes(&n, length: 4, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: tgCount, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: tgs, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit(); cb.waitUntilCompleted()
        let gpuMs = (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
        if it >= warm { timesMs.append(gpuMs) }
    }
    let sorted = timesMs.sorted()
    let p10 = sorted[max(0, sorted.count / 10)]
    let med = sorted[sorted.count / 2]
    let gb = Double(bytes) / 1e9 // decimal GB/s (Apple spec is 400 GB/s = 400e9 B/s!)
    let gib = Double(bytes) / Double(1 << 30)
    return [
        "kernel": name, "storage": bufLabel, "tgs": tgs, "tgCount": tgCount,
        "p10_ms": (p10 * 1000).rounded() / 1000, "med_ms": (med * 1000).rounded() / 1000,
        "p10_GBs_decimal": (gb / (p10 / 1000.0) * 10).rounded() / 10,
        "med_GBs_decimal": (gb / (med / 1000.0) * 10).rounded() / 10,
        "med_GiBs_binary": (gib / (med / 1000.0) * 10).rounded() / 10,
    ]
}

let configs: [(String, Int, MTLBuffer, String, Int, Int)] = [
    ("bw_uint1", 4, sharedBuf, "shared", 256, 320),
    ("bw_uint2", 8, sharedBuf, "shared", 256, 320),
    ("bw_uint4", 16, sharedBuf, "shared", 256, 320),
    ("bw_uint4_u4", 16, sharedBuf, "shared", 256, 320),
    ("bw_uint4_u4", 16, sharedBuf, "shared", 256, 640),
    ("bw_uint4_u4", 16, sharedBuf, "shared", 512, 320),
    ("bw_uint4_u4", 16, sharedBuf, "shared", 1024, 160),
    ("bw_uint4_contig4", 16, sharedBuf, "shared", 256, 320),
    ("bw_float4_fma", 16, sharedBuf, "shared", 256, 320),
    ("bw_uint4_u4", 16, privateBuf, "private", 256, 320),
    ("bw_uint4_u4", 16, privateBuf, "private", 512, 320),
    ("bw_uint4_u4", 16, privateBuf, "private", 256, 1280),
]

var results: [[String: Any]] = []
for (k, eb, b, bl, tgs, tgc) in configs {
    let r = bench(k, elemBytes: eb, buf: b, bufLabel: bl, tgs: tgs, tgCount: tgc)
    results.append(r)
    print(String(format: "%-18s %-7s tg=%4d×%-4d med=%.3fms  %.1f GB/s (%.1f GiB/s)  p10=%.1f GB/s",
                 (k as NSString).utf8String!, (bl as NSString).utf8String!, tgs, tgc,
                 r["med_ms"] as! Double, r["med_GBs_decimal"] as! Double,
                 r["med_GiBs_binary"] as! Double, r["p10_GBs_decimal"] as! Double))
}
let outURL = URL(fileURLWithPath: (ProcessInfo.processInfo.environment["INKLING2_ROOT"] ?? FileManager.default.currentDirectoryPath) + "/receipts/phase17_e048a_m3max_400gbps_probe.json")
let payload: [String: Any] = ["experiment": "E-048a", "device": device.name, "bytes": bytes, "results": results]
let jd = try JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted, .sortedKeys])
try jd.write(to: outURL)
