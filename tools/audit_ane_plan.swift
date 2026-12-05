import CoreML
import Foundation

@main
struct AuditANEPlan {
    static func main() async throws {
        let args = CommandLine.arguments
        guard args.count >= 2 else {
            fputs("Usage: audit_ane_plan <path/to/model.mlmodelc> [functionName]\n", stderr)
            exit(2)
        }
        let modelURL = URL(fileURLWithPath: args[1])
        let requestedFn = args.count >= 3 ? args[2] : nil

        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine
        if let fn = requestedFn {
            cfg.functionName = fn
        }

        let plan = try await MLComputePlan.load(contentsOf: modelURL, configuration: cfg)
        guard case let .program(program) = plan.modelStructure else {
            fputs("Unexpected model structure (not MLProgram)\n", stderr)
            exit(1)
        }

        let fnNames = requestedFn.map { [$0] } ?? Array(program.functions.keys).sorted()
        for fnName in fnNames {
            guard let fn = program.functions[fnName] else { continue }
            let ops = fn.block.operations
            var aneOps = 0, gpuOps = 0, cpuOps = 0
            var aneCost = 0.0, gpuCost = 0.0, cpuCost = 0.0
            var fallbacks: [String: Int] = [:]

            for op in ops {
                let cost = plan.estimatedCost(of: op)?.weight ?? 0.0
                guard let usage = plan.deviceUsage(for: op) else { continue }
                switch usage.preferred {
                case .neuralEngine:
                    aneOps += 1
                    aneCost += cost
                case .gpu:
                    gpuOps += 1
                    gpuCost += cost
                    fallbacks["GPU:\(op.operatorName)", default: 0] += 1
                case .cpu:
                    cpuOps += 1
                    cpuCost += cost
                    fallbacks["CPU:\(op.operatorName)", default: 0] += 1
                @unknown default:
                    cpuOps += 1
                    cpuCost += cost
                }
            }
            let totalOps = aneOps + gpuOps + cpuOps
            let totalCost = max(aneCost + gpuCost + cpuCost, 1e-12)
            print(String(format: "[MLComputePlan] fn=%@ | ops: ANE=%d/%d (%.1f%%) GPU=%d CPU=%d | cost: ANE=%.2f%% GPU=%.2f%% CPU=%.2f%%",
                         fnName, aneOps, totalOps, 100.0 * Double(aneOps) / Double(max(totalOps, 1)),
                         gpuOps, cpuOps,
                         100.0 * aneCost / totalCost, 100.0 * gpuCost / totalCost, 100.0 * cpuCost / totalCost))
            for (k, v) in fallbacks.sorted(by: { $0.value > $1.value }).prefix(12) {
                print("    fallback: \(k) x\(v)")
            }
        }
    }
}
