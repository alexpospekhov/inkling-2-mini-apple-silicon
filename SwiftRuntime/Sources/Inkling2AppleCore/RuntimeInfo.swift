import Darwin
import Foundation
import Metal
import MLX

/// Runtime version, hardware telemetry, and Apple Silicon UMA memory governor.
public enum Inkling2AppleRuntimeInfo {
    public static let version = "1.2.0-apple-silicon"
    public static let defaultPrefillStepSize = 512
    public static let stopSamplingTokenId = 200_006

    public static var metal4Supported: Bool {
        guard let dev = MTLCreateSystemDefaultDevice() else { return false }
        if #available(macOS 26.0, *) {
            return dev.supportsFamily(.metal4)
        }
        return false
    }

    public static var metalFastIOSupported: Bool {
        MetalFastIO.isSupported
    }
}

public struct UMAMemorySnapshot: Codable, Sendable {
    public let physicalMemoryBytes: UInt64
    public let recommendedMaxWorkingSetBytes: UInt64
    public let mlxActiveBytes: Int
    public let mlxCacheBytes: Int
    public let mlxPeakBytes: Int
    public let processPhysFootprintBytes: UInt64
    public let wiredLimitMB: Int
    public let hostFreePagesBytes: UInt64
}

public enum UMAGovernor {
    /// Reads `sysctl iogpu.wired_limit_mb` (0 = system default / uncapped).
    public static func wiredLimitMB() -> Int {
        var value: Int32 = 0
        var size = MemoryLayout<Int32>.size
        let rc = sysctlbyname("iogpu.wired_limit_mb", &value, &size, nil, 0)
        return rc == 0 ? Int(value) : -1
    }

    /// Reads current process `phys_footprint` via Mach `task_vm_info`.
    public static func processPhysicalFootprintBytes() -> UInt64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size
        )
        let kr: kern_return_t = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPtr, &count)
            }
        }
        return kr == KERN_SUCCESS ? info.phys_footprint : 0
    }

    /// Reads host free + speculative + inactive VM pages via `host_statistics64`.
    public static func hostAvailableMemoryBytes() -> UInt64 {
        var stats = vm_statistics64_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<vm_statistics64_data_t>.size / MemoryLayout<integer_t>.size
        )
        let kr: kern_return_t = withUnsafeMutablePointer(to: &stats) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                host_statistics64(mach_host_self(), HOST_VM_INFO64, intPtr, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return 0 }
        let pageSize = UInt64(max(sysconf(_SC_PAGESIZE), 4096))
        return (UInt64(stats.free_count) + UInt64(stats.inactive_count)) * pageSize
    }

    /// Configures MLX buffer reuse cache and wired memory ceiling safely for 48 GB M3 Max UMA.
    public static func configureForLocalInference(
        cacheLimitMB: Int = 2048,
        enableWiredBudget: Bool = true
    ) -> UMAMemorySnapshot {
        MLX.Memory.cacheLimit = cacheLimitMB * 1024 * 1024
        if enableWiredBudget, let recommended = GPU.maxRecommendedWorkingSetBytes() {
            // Leave comfortable headroom for macOS WindowServer and ANE surfaces.
            let targetLimit = Int(Double(recommended) * 0.92)
            MLX.Memory.memoryLimit = targetLimit
        }
        return snapshot()
    }

    public static func snapshot() -> UMAMemorySnapshot {
        let info = GPU.deviceInfo()
        return UMAMemorySnapshot(
            physicalMemoryBytes: ProcessInfo.processInfo.physicalMemory,
            recommendedMaxWorkingSetBytes: info.maxRecommendedWorkingSetSize,
            mlxActiveBytes: MLX.Memory.activeMemory,
            mlxCacheBytes: MLX.Memory.cacheMemory,
            mlxPeakBytes: MLX.Memory.peakMemory,
            processPhysFootprintBytes: processPhysicalFootprintBytes(),
            wiredLimitMB: wiredLimitMB(),
            hostFreePagesBytes: hostAvailableMemoryBytes()
        )
    }

    public static func clearCache() {
        MLX.Memory.clearCache()
    }
}
