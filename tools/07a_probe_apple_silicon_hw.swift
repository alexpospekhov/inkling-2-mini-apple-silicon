import Foundation
import Metal
import VideoToolbox
import Accelerate
#if canImport(CoreAI)
import CoreAI
let hasCoreAI = true
#else
let hasCoreAI = false
#endif

let dev = MTLCreateSystemDefaultDevice()!
print("=== MTLDevice & Metal 4 Hardware Capabilities ===")
print("name:", dev.name)
print("architecture:", dev.architecture.name)
print("hasUnifiedMemory:", dev.hasUnifiedMemory)
print("recommendedMaxWorkingSetSize_GB:", String(format: "%.2f", Double(dev.recommendedMaxWorkingSetSize) / 1e9))
print("maxBufferLength_GB:", String(format: "%.2f", Double(dev.maxBufferLength) / 1e9))
print("maxThreadgroupMemoryLength_KB:", dev.maxThreadgroupMemoryLength / 1024)
print("supportsFamily(.apple8):", dev.supportsFamily(.apple8))
print("supportsFamily(.apple9):", dev.supportsFamily(.apple9))
print("supportsFamily(.apple10):", dev.supportsFamily(.apple10))
print("supportsFamily(.metal3):", dev.supportsFamily(.metal3))
if #available(macOS 26.0, *) {
    print("supportsFamily(.metal4):", dev.supportsFamily(.metal4))
    let q4 = dev.makeMTL4CommandQueue()
    print("MTL4CommandQueue:", q4 != nil)
    let td = MTLTensorDescriptor()
    td.dataType = .float16
    td.usage = [.compute, .machineLearning]
    if let ext = MTLTensorExtents([4, 64]) {
        td.dimensions = ext
        let t = try? dev.makeTensor(descriptor: td)
        print("MTLTensor(machineLearning+compute):", t != nil)
    }
}
print("canImport(CoreAI):", hasCoreAI)
print("VideoToolbox H264 HW decode:", VTIsHardwareDecodeSupported(kCMVideoCodecType_H264))
print("VideoToolbox HEVC HW decode:", VTIsHardwareDecodeSupported(kCMVideoCodecType_HEVC))
print("VideoToolbox AV1 HW decode:", VTIsHardwareDecodeSupported(kCMVideoCodecType_AV1))
print("VideoToolbox ProRes HW decode:", VTIsHardwareDecodeSupported(kCMVideoCodecType_AppleProRes422))
