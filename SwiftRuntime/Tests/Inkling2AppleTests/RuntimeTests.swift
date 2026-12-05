import Testing
@testable import Inkling2AppleCore

@Suite("Inkling2Apple Runtime")
struct RuntimeTests {
    @Test("Runtime version, Metal 4 / FastIO capabilities, and UMA snapshot")
    func runtimeInfoAndUMA() {
        #expect(Inkling2AppleRuntimeInfo.version == "1.2.0-apple-silicon")
        #expect(Inkling2AppleRuntimeInfo.stopSamplingTokenId == 200_006)
        #expect(Inkling2AppleRuntimeInfo.metal4Supported == true)
        #expect(Inkling2AppleRuntimeInfo.metalFastIOSupported == true)
        let snap = UMAGovernor.snapshot()
        #expect(snap.physicalMemoryBytes > 0)
        #expect(snap.recommendedMaxWorkingSetBytes > 0)
    }
}
