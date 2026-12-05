import CoreML
import Foundation
import Metal

func auditPlan(url: URL) async throws -> [String: Any] {
    let cfg = MLModelConfiguration()
    cfg.computeUnits = .cpuAndNeuralEngine
    let plan = try await MLComputePlan.load(contentsOf: url, configuration: cfg)
    var total = 0, ane = 0, gpu = 0, cpu = 0
    var totalCost = 0.0, aneCost = 0.0
    if case .program(let prog) = plan.modelStructure {
        for (_, fn) in prog.functions {
            for op in fn.block.operations {
                guard let usage = plan.deviceUsage(for: op) else { continue }
                total += 1
                let w = plan.estimatedCost(of: op)?.weight ?? 0.0
                totalCost += w
                switch usage.preferred {
                case .neuralEngine: ane += 1; aneCost += w
                case .gpu: gpu += 1
                default: cpu += 1
                }
            }
        }
    }
    return [
        "model": url.lastPathComponent,
        "total_ops": total, "ane_ops": ane, "gpu_ops": gpu, "cpu_ops": cpu,
        "ane_op_pct": total > 0 ? round(Double(ane) / Double(total) * 1000) / 10 : 0,
        "ane_cost_pct": totalCost > 0 ? round(aneCost / totalCost * 1000) / 10 : 0,
    ]
}

// Heavy Metal GPU bandwidth-saturating kernel (reads 256 MB per dispatch from DRAM, busting M3 Max 48 MB SLC!)
let bwSrc = """
#include <metal_stdlib>
using namespace metal;
kernel void dram_stream_read(
    const device float4* src [[buffer(0)]],
    device float4* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint tid [[thread_position_in_grid]],
    uint stride [[threads_per_grid]])
{
    float4 acc = float4(0.0f);
    for (uint i = tid; i < count; i += stride) {
        acc += src[i];
    }
    dst[tid] = acc;
}
"""

func makeZeros(_ shape: [Int]) throws -> MLMultiArray {
    let arr = try MLMultiArray(shape: shape.map(NSNumber.init), dataType: .float16)
    memset(arr.dataPointer, 0, arr.count * 2)
    return arr
}

@main
struct ConcurrentUMA {
    static func main() async throws {
        let expDir = URL(fileURLWithPath: (ProcessInfo.processInfo.environment["INKLING2_ROOT"] ?? FileManager.default.currentDirectoryPath) + "/artifacts/ane/dspark_exp")
        let lut8URL = expDir.appendingPathComponent("dspark_ane_ctx256_lut8.mlmodelc")
        let lut4URL = expDir.appendingPathComponent("dspark_ane_ctx256_lut4.mlmodelc")

        var audits: [[String: Any]] = []
        for u in [lut8URL, lut4URL] where FileManager.default.fileExists(atPath: u.path) {
            audits.append(try await auditPlan(url: u))
        }

        // Choose best DSpark ANE model for concurrent GPU+ANE UMA contention benchmark
        let targetANEURL = FileManager.default.fileExists(atPath: lut4URL.path) ? lut4URL : lut8URL
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine
        let aneModel = try MLModel(contentsOf: targetANEURL, configuration: cfg)
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "x": MLFeatureValue(multiArray: try makeZeros([1, 2304, 1, 8])),
            "k0": MLFeatureValue(multiArray: try makeZeros([1, 8, 128, 256])),
            "v0": MLFeatureValue(multiArray: try makeZeros([1, 8, 128, 256])),
            "k1": MLFeatureValue(multiArray: try makeZeros([1, 8, 128, 256])),
            "v1": MLFeatureValue(multiArray: try makeZeros([1, 8, 128, 256])),
            "k2": MLFeatureValue(multiArray: try makeZeros([1, 8, 128, 256])),
            "v2": MLFeatureValue(multiArray: try makeZeros([1, 8, 128, 256])),
        ])

        // Setup Metal 512 MB DRAM bandwidth saturator (33.5M float4s = 536.8 MB!)
        let dev = MTLCreateSystemDefaultDevice()!
        let queue = dev.makeCommandQueue()!
        let lib = try await dev.makeLibrary(source: bwSrc, options: nil)
        let pso = try await dev.makeComputePipelineState(function: lib.makeFunction(name: "dram_stream_read")!)
        let nFloat4: UInt32 = 33_554_432 // 512 MiB
        let srcBuf = dev.makeBuffer(length: Int(nFloat4) * 16, options: .storageModePrivate)!
        let threads = 65536
        let dstBuf = dev.makeBuffer(length: threads * 16, options: .storageModePrivate)!
        let bytesPerGPU = Double(nFloat4) * 16.0

        func runGPU() -> Double {
            var c = nFloat4
            let t0 = ContinuousClock.now
            let cb = queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pso)
            enc.setBuffer(srcBuf, offset: 0, index: 0)
            enc.setBuffer(dstBuf, offset: 0, index: 1)
            enc.setBytes(&c, length: 4, index: 2)
            enc.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            let dt = ContinuousClock.now - t0
            return Double(dt.components.seconds) * 1000.0 + Double(dt.components.attoseconds) * 1e-15
        }

        let runANE: @Sendable () -> Double = {
            let t0 = ContinuousClock.now
            _ = try! aneModel.prediction(from: provider)
            let dt = ContinuousClock.now - t0
            return Double(dt.components.seconds) * 1000.0 + Double(dt.components.attoseconds) * 1e-15
        }

        for _ in 0 ..< 5 { _ = runGPU(); _ = runANE() }
        let gpuSolo = (0 ..< 30).map { _ in runGPU() }.sorted()
        let aneSolo = (0 ..< 30).map { _ in runANE() }.sorted()

        // Run GPU + ANE SIMULTANEOUSLY across threads!
        final class AtomicFlag: @unchecked Sendable { var stop = false; var samples: [Double] = [] }
        let flag = AtomicFlag()
        let aneTask = Task.detached(priority: .high) {
            while !flag.stop { flag.samples.append(runANE()) }
        }
        let gpuConc = (0 ..< 30).map { _ in runGPU() }.sorted()
        flag.stop = true
        await aneTask.value
        let aneConc = flag.samples.sorted()

        let gs = gpuSolo[gpuSolo.count / 2]
        let gc = gpuConc[gpuConc.count / 2]
        let aso = aneSolo[aneSolo.count / 2]
        let ac = aneConc.isEmpty ? 0.0 : aneConc[aneConc.count / 2]
        let report: [String: Any] = [
            "mlcomputeplan_audits": audits,
            "concurrent_model": targetANEURL.lastPathComponent,
            "gpu_512mib_solo_ms": round(gs * 1000) / 1000,
            "gpu_512mib_solo_gbps": round((bytesPerGPU / (gs * 1e-3) / 1e9) * 10) / 10,
            "gpu_512mib_with_ane_ms": round(gc * 1000) / 1000,
            "gpu_512mib_with_ane_gbps": round((bytesPerGPU / (gc * 1e-3) / 1e9) * 10) / 10,
            "gpu_uma_contention_slowdown_pct": round((gc - gs) / gs * 1000) / 10,
            "ane_solo_ms": round(aso * 1000) / 1000,
            "ane_with_gpu_ms": round(ac * 1000) / 1000,
            "ane_uma_contention_slowdown_pct": round((ac - aso) / aso * 1000) / 10,
            "ane_samples": aneConc.count,
        ]
        let jd = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
        let outP = (ProcessInfo.processInfo.environment["INKLING2_ROOT"] ?? FileManager.default.currentDirectoryPath) + "/receipts/phase7f_dspark_ane_audit_and_uma_contention.json"
        try jd.write(to: URL(fileURLWithPath: outP))
        print(String(data: jd, encoding: .utf8)!)
    }
}
