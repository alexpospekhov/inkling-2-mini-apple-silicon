import Foundation
@preconcurrency import Metal

/// E-045b (Reserve #4): Native Metal 4 GPU Paged-Q8 KV Commit, Quest INT8 Min/Max, SWA Wraparound,
/// ShortConv State Copy, and 4-Tap Pack Pipeline (0 CoreAI bundle re-export, < 0.5 ms per 1,024-tok chunk!).
final class MetalPagedKVCommitPipeline: @unchecked Sendable {
    private let device: any MTLDevice
    private let psoGlobQ8Quest: any MTLComputePipelineState
    private let psoGlobQ8Only: any MTLComputePipelineState
    private let psoSwaWrap: any MTLComputePipelineState
    private let psoCopyU32: any MTLComputePipelineState
    private let psoPack4Taps: any MTLComputePipelineState

    private static let mslSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct GlobCommitParams {
        uint pos;
        uint nKeep;
        uint srcHeadStrideElems; // L * 128
        uint startLP;
        uint trackQuest;
    };

    struct SwaCommitParams {
        uint pos;
        uint nKeep;
        uint srcL;
        uint swaLayers;
    };

    struct PackTapsParams {
        uint startRow;
        uint count;
        uint hiddenSize;
    };

    // 1 threadgroup (128 threads, 4 simdgroups) per (logical page offset, kv_head).
    // Strictly requires aligned full 64-token pages (pos % 64 == 0 && nKeep % 64 == 0) — 100% of bulk L=1024 prefill!
    kernel void paged_kv_q8_commit_fullpage(
        device const half*  newK       [[buffer(0)]],
        device const half*  newV       [[buffer(1)]],
        device const int*   pageTable  [[buffer(2)]],
        device char*        kvGlobQ8   [[buffer(3)]],
        device half*        kvGlobSc   [[buffer(4)]],
        device char*        kvMm       [[buffer(5)]],
        device half*        kvMmSc     [[buffer(6)]],
        constant GlobCommitParams& P   [[buffer(7)]],
        uint2 tgPos                    [[threadgroup_position_in_grid]],
        uint  tid                      [[thread_index_in_threadgroup]],
        uint  sgid                     [[simdgroup_index_in_threadgroup]],
        uint  lane                     [[thread_index_in_simdgroup]]
    ) {
        const uint lpOff = tgPos.x;
        const uint h     = tgPos.y;
        const uint lp    = P.startLP + lpOff;
        const uint pp    = uint(pageTable[lp]);
        const uint d     = tid; // 0..127

        threadgroup float sgK[4];
        threadgroup float sgV[4];

        const uint q8PageElems    = 2u * 8u * 64u * 128u;
        const uint scPageElems    = 2u * 8u * 64u;
        const uint kvKindQ8Stride = 8u * 64u * 128u;
        const uint kvKindScStride = 8u * 64u;

        const uint q8HeadBase = pp * q8PageElems + h * (64u * 128u);
        const uint scHeadBase = pp * scPageElems + h * 64u;
        const uint srcHeadOff = h * P.srcHeadStrideElems;
        const uint tokBase    = lpOff * 64u;

        float hMn = 0.0f;
        float hMx = 0.0f;

        for (uint ti = 0u; ti < 64u; ++ti) {
            const uint i = tokBase + ti;
            const float kf = float(newK[srcHeadOff + i * 128u + d]);
            const float vf = float(newV[srcHeadOff + i * 128u + d]);

            float km = simd_max(fabs(kf));
            float vm = simd_max(fabs(vf));
            if (lane == 0u) { sgK[sgid] = km; sgV[sgid] = vm; }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float kMaxA = max(max(sgK[0], sgK[1]), max(sgK[2], sgK[3]));
            float vMaxA = max(max(sgV[0], sgV[1]), max(sgV[2], sgV[3]));
            float kSc = max(kMaxA / 127.0f, 1e-6f);
            float vSc = max(vMaxA / 127.0f, 1e-6f);
            float kInv = 1.0f / kSc;
            float vInv = 1.0f / vSc;

            if (d == 0u) {
                kvGlobSc[scHeadBase + ti] = half(kSc);
                kvGlobSc[scHeadBase + ti + kvKindScStride] = half(vSc);
            }
            int qk = int(rint(kf * kInv));
            int qv = int(rint(vf * vInv));
            kvGlobQ8[q8HeadBase + ti * 128u + d]                  = char(clamp(qk, -127, 127));
            kvGlobQ8[q8HeadBase + ti * 128u + d + kvKindQ8Stride] = char(clamp(qv, -127, 127));

            if (P.trackQuest != 0u) {
                if (ti == 0u) { hMn = kf; hMx = kf; }
                else { hMn = min(hMn, kf); hMx = max(hMx, kf); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (P.trackQuest != 0u) {
            float mAbs = max(fabs(hMn), fabs(hMx));
            float mm = simd_max(mAbs);
            if (lane == 0u) { sgK[sgid] = mm; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float mxAll = max(max(sgK[0], sgK[1]), max(sgK[2], sgK[3]));
            float sc = max(mxAll / 127.0f, 1e-6f);
            float inv = 1.0f / sc;
            if (d == 0u) { kvMmSc[pp * 8u + h] = half(sc); }
            const uint mmOff = (pp * 8u + h) * 256u;
            kvMm[mmOff + d]        = char(clamp(int(rint(hMn * inv)), -127, 127));
            kvMm[mmOff + 128u + d] = char(clamp(int(rint(hMx * inv)), -127, 127));
        }
    }

    // SWA wraparound copy for 5 SWA layers (or 2 DSpark SWA layers): [swaLayers, 8, srcL, 128] -> [swaLayers, 2, 8, 1024, 128]
    kernel void swa_wrap_commit_bulk(
        device const half* newK  [[buffer(0)]],
        device const half* newV  [[buffer(1)]],
        device half*       kvSwa [[buffer(2)]],
        constant SwaCommitParams& P [[buffer(3)]],
        uint3 gid                [[thread_position_in_grid]]
    ) {
        const uint d  = gid.x; // 0..127
        const uint i  = gid.y; // 0..nKeep-1
        const uint lh = gid.z; // 0..(swaLayers*8 - 1)
        if (d >= 128u || i >= P.nKeep) return;
        const uint li = lh / 8u;
        const uint h  = lh % 8u;
        if (li >= P.swaLayers) return;

        const uint dstSlot = (P.pos + i) & 1023u;
        const uint srcIdx  = ((li * 8u + h) * P.srcL + i) * 128u + d;
        const uint swaKVStride    = 8u * 1024u * 128u;
        const uint swaLayerStride = 2u * swaKVStride;
        const uint dstK = li * swaLayerStride + (h * 1024u + dstSlot) * 128u + d;
        kvSwa[dstK]                = newK[srcIdx];
        kvSwa[dstK + swaKVStride]  = newV[srcIdx];
    }

    // Generic 32-bit aligned buffer copy (for conv_kv / conv_hm when L >= 32)
    kernel void copy_u32_buf(
        device const uint* src [[buffer(0)]],
        device uint*       dst [[buffer(1)]],
        constant uint&     nU32 [[buffer(2)]],
        uint gid               [[thread_position_in_grid]]
    ) {
        if (gid < nU32) dst[gid] = src[gid];
    }

    // Pack 4 target taps [L, 2304] f16 into contiguous [4, count, 2304] f16 on GPU (0 CPU memcpy!)
    kernel void pack_4taps_gpu(
        device const half* t0  [[buffer(0)]],
        device const half* t1  [[buffer(1)]],
        device const half* t2  [[buffer(2)]],
        device const half* t3  [[buffer(3)]],
        device half*       dst [[buffer(4)]],
        constant PackTapsParams& P [[buffer(5)]],
        uint2 gid              [[thread_position_in_grid]]
    ) {
        const uint col = gid.x; // 0..hiddenSize-1
        const uint row = gid.y; // 0..count-1
        if (col >= P.hiddenSize || row >= P.count) return;
        const uint srcIdx = (P.startRow + row) * P.hiddenSize + col;
        const uint plane  = P.count * P.hiddenSize;
        const uint dstOff = row * P.hiddenSize + col;
        dst[0u * plane + dstOff] = t0[srcIdx];
        dst[1u * plane + dstOff] = t1[srcIdx];
        dst[2u * plane + dstOff] = t2[srcIdx];
        dst[3u * plane + dstOff] = t3[srcIdx];
    }
    """

    init(device: any MTLDevice) throws {
        self.device = device
        let lib = try device.makeLibrary(source: Self.mslSource, options: nil)
        guard let fnGlob = lib.makeFunction(name: "paged_kv_q8_commit_fullpage"),
            let fnSwa = lib.makeFunction(name: "swa_wrap_commit_bulk"),
            let fnCopy = lib.makeFunction(name: "copy_u32_buf"),
            let fnPack = lib.makeFunction(name: "pack_4taps_gpu")
        else {
            throw CoreAIInkling2Error.gpuFailure("MetalPagedKVCommitPipeline: missing MSL functions")
        }
        self.psoGlobQ8Quest = try device.makeComputePipelineState(function: fnGlob)
        self.psoGlobQ8Only = self.psoGlobQ8Quest
        self.psoSwaWrap = try device.makeComputePipelineState(function: fnSwa)
        self.psoCopyU32 = try device.makeComputePipelineState(function: fnCopy)
        self.psoPack4Taps = try device.makeComputePipelineState(function: fnPack)
    }

    private struct GlobCommitParams {
        var pos: UInt32
        var nKeep: UInt32
        var srcHeadStrideElems: UInt32
        var startLP: UInt32
        var trackQuest: UInt32
    }

    private struct SwaCommitParams {
        var pos: UInt32
        var nKeep: UInt32
        var srcL: UInt32
        var swaLayers: UInt32
    }

    private struct PackTapsParams {
        var startRow: UInt32
        var count: UInt32
        var hiddenSize: UInt32
    }

    /// Commits ALL 8 LLM stage banks' SWA wraparound + Global Q8 + Quest min/max + ShortConv state copy
    /// using **1 lightweight `MTLCommandBuffer` per bank** (E-045b IOGPU Residency Law!).
    /// Why 1 CB per bank: each `512K` (`Static-8192`) `kvGlobQ8` buffer is `1.00 GiB` virtual; binding all 8 banks
    /// into ONE `MTLCommandBuffer` forces `IOGPU` to wire `8.5+ GiB` simultaneously -> `Code=8 OOM` under 40 GB cap!
    /// Dispatching 1 CB per bank keeps peak `IOGPU` commit residency at `~1.1 GiB` (8x lower, identical to CoreAI!).
    /// Requires aligned full 64-token pages (`pos % 64 == 0 && nKeep % 64 == 0 && L >= 32`).
    func commitAllLLMBanksAndPackTaps(
        on queue: any MTLCommandQueue,
        banks: [PagedExternalKVStageBank],
        chunkLen L: Int,
        pos: Int,
        nKeep: Int,
        taps: (t5: SharedMetalTensor, t23: SharedMetalTensor, t41: SharedMetalTensor, t48: SharedMetalTensor, dst: SharedMetalTensor, count: Int)? = nil
    ) throws {
        let nPages = nKeep >> 6
        let startLP = pos >> 6
        let srcHeadStrideElems = UInt32(L * 128)
        let gLayerByteOffset = 5 * 8 * L * 128 * 2

        var gParams = GlobCommitParams(
            pos: UInt32(pos), nKeep: UInt32(nKeep),
            srcHeadStrideElems: srcHeadStrideElems, startLP: UInt32(startLP), trackQuest: 1
        )
        var sParams = SwaCommitParams(pos: UInt32(pos), nKeep: UInt32(nKeep), srcL: UInt32(L), swaLayers: 5)
        let tgThreads = MTLSize(width: 128, height: 1, depth: 1)
        let tgGrid = MTLSize(width: nPages, height: 8, depth: 1)
        let swaGrid = MTLSize(width: 128, height: nKeep, depth: 40)
        let swaTG = MTLSize(width: 32, height: 4, depth: 1)
        let copyTG = MTLSize(width: 256, height: 1, depth: 1)

        for (bIdx, bank) in banks.enumerated() {
            // 1. Reserve physical pages & update page_table on CPU (< 0.003 ms)
            try bank.globPool.prepareAlignedPagesForGPUCommit(pos: pos, nKeep: nKeep)

            guard let nk = bank.newKBufs[L], let nv = bank.newVBufs[L],
                let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder()
            else {
                throw CoreAIInkling2Error.gpuFailure("MetalPagedKVCommit: failed to create command buffer for bank \(bIdx)")
            }
            cb.label = "Inkling2.MetalPagedKVCommit.b\(bIdx)"

            // 2. Global Paged Q8 + Quest INT8 min/max for this bank
            if let mm = bank.globPool.kvMm, let ms = bank.globPool.kvMmSc {
                enc.setComputePipelineState(psoGlobQ8Quest)
                enc.setBuffer(nk.buffer, offset: gLayerByteOffset, index: 0)
                enc.setBuffer(nv.buffer, offset: gLayerByteOffset, index: 1)
                enc.setBuffer(bank.globPool.pageTableBuf.buffer, offset: 0, index: 2)
                enc.setBuffer(bank.globPool.kvGlobQ8.buffer, offset: 0, index: 3)
                enc.setBuffer(bank.globPool.kvGlobSc.buffer, offset: 0, index: 4)
                enc.setBuffer(mm.buffer, offset: 0, index: 5)
                enc.setBuffer(ms.buffer, offset: 0, index: 6)
                enc.setBytes(&gParams, length: MemoryLayout<GlobCommitParams>.size, index: 7)
                enc.dispatchThreadgroups(tgGrid, threadsPerThreadgroup: tgThreads)
            }

            // 3. SWA wraparound commit (5 layers x 8 heads x nKeep x 128) for this bank
            enc.setComputePipelineState(psoSwaWrap)
            enc.setBuffer(nk.buffer, offset: 0, index: 0)
            enc.setBuffer(nv.buffer, offset: 0, index: 1)
            enc.setBuffer(bank.kvSwa.buffer, offset: 0, index: 2)
            enc.setBytes(&sParams, length: MemoryLayout<SwaCommitParams>.size, index: 3)
            enc.dispatchThreads(swaGrid, threadsPerThreadgroup: swaTG)

            // 4. ShortConv state copy (convKv & convHm) for L >= 32
            if let rkv = bank.rawKvBufs[L], let rhm = bank.rawHmBufs[L] {
                enc.setComputePipelineState(psoCopyU32)
                var nKv = UInt32(bank.convKv.byteCount / 4)
                enc.setBuffer(rkv.buffer, offset: 0, index: 0)
                enc.setBuffer(bank.convKv.buffer, offset: 0, index: 1)
                enc.setBytes(&nKv, length: 4, index: 2)
                enc.dispatchThreads(MTLSize(width: Int(nKv), height: 1, depth: 1), threadsPerThreadgroup: copyTG)

                var nHm = UInt32(bank.convHm.byteCount / 4)
                enc.setBuffer(rhm.buffer, offset: 0, index: 0)
                enc.setBuffer(bank.convHm.buffer, offset: 0, index: 1)
                enc.setBytes(&nHm, length: 4, index: 2)
                enc.dispatchThreads(MTLSize(width: Int(nHm), height: 1, depth: 1), threadsPerThreadgroup: copyTG)
            }

            // 5. Optional 4-Tap Pack attached to final bank CB (tiny 37 MB residency, 0 CPU memcpy!)
            if bIdx == banks.count - 1, let tp = taps, tp.count > 0 {
                enc.setComputePipelineState(psoPack4Taps)
                var pParams = PackTapsParams(startRow: 0, count: UInt32(tp.count), hiddenSize: 2304)
                enc.setBuffer(tp.t5.buffer, offset: 0, index: 0)
                enc.setBuffer(tp.t23.buffer, offset: 0, index: 1)
                enc.setBuffer(tp.t41.buffer, offset: 0, index: 2)
                enc.setBuffer(tp.t48.buffer, offset: 0, index: 3)
                enc.setBuffer(tp.dst.buffer, offset: 0, index: 4)
                enc.setBytes(&pParams, length: MemoryLayout<PackTapsParams>.size, index: 5)
                enc.dispatchThreads(MTLSize(width: 2304, height: tp.count, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))
            }

            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            if let err = cb.error {
                throw CoreAIInkling2Error.gpuFailure("MetalPagedKVCommit(b\(bIdx)) failed: \(err)")
            }
        }
    }

    /// Standalone GPU 4-Tap Pack (`[L, 2304] x 4 -> [4, count, 2304]`, eliminates 18.8 MB CPU memcpy).
    func pack4Taps(
        on queue: any MTLCommandQueue,
        t5: SharedMetalTensor, t23: SharedMetalTensor, t41: SharedMetalTensor, t48: SharedMetalTensor,
        dst: SharedMetalTensor, startRow: Int, count: Int
    ) throws {
        guard count > 0, let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else { return }
        cb.label = "Inkling2.MetalPack4Taps"
        enc.setComputePipelineState(psoPack4Taps)
        var pParams = PackTapsParams(startRow: UInt32(startRow), count: UInt32(count), hiddenSize: 2304)
        enc.setBuffer(t5.buffer, offset: 0, index: 0)
        enc.setBuffer(t23.buffer, offset: 0, index: 1)
        enc.setBuffer(t41.buffer, offset: 0, index: 2)
        enc.setBuffer(t48.buffer, offset: 0, index: 3)
        enc.setBuffer(dst.buffer, offset: 0, index: 4)
        enc.setBytes(&pParams, length: MemoryLayout<PackTapsParams>.size, index: 5)
        enc.dispatchThreads(MTLSize(width: 2304, height: count, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let err = cb.error {
            throw CoreAIInkling2Error.gpuFailure("MetalPack4Taps failed: \(err)")
        }
    }

    /// Commits DSpark's 2 SWA layers + 1 Global Q8 pool on GPU for aligned full-page bulk ingest (`C % 64 == 0`).
    func commitDSparkBank(
        on queue: any MTLCommandQueue,
        dsBank: PagedExternalKVDSparkBank,
        count C: Int,
        ctxPos: Int
    ) throws {
        try dsBank.globPool.prepareAlignedPagesForGPUCommit(pos: ctxPos, nKeep: C)
        guard let nk = dsBank.newKBufs[C], let nv = dsBank.newVBufs[C],
            let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder()
        else {
            throw CoreAIInkling2Error.gpuFailure("MetalPagedKVCommit(DSpark): failed to encode")
        }
        cb.label = "Inkling2.MetalDSparkKVCommit"

        // DSpark newK/newV has 3 layers: [0, 2] are SWA -> dsKvSwa[0, 1]; layer [1] is Global -> globPool!
        let layerBytes = 8 * C * 128 * 2
        enc.setComputePipelineState(psoGlobQ8Only)
        var gParams = GlobCommitParams(
            pos: UInt32(ctxPos), nKeep: UInt32(C),
            srcHeadStrideElems: UInt32(C * 128), startLP: UInt32(ctxPos >> 6), trackQuest: 0
        )
        enc.setBuffer(nk.buffer, offset: layerBytes, index: 0)
        enc.setBuffer(nv.buffer, offset: layerBytes, index: 1)
        enc.setBuffer(dsBank.globPool.pageTableBuf.buffer, offset: 0, index: 2)
        enc.setBuffer(dsBank.globPool.kvGlobQ8.buffer, offset: 0, index: 3)
        enc.setBuffer(dsBank.globPool.kvGlobSc.buffer, offset: 0, index: 4)
        enc.setBuffer(dsBank.globPool.kvGlobQ8.buffer, offset: 0, index: 5) // unused when trackQuest==0
        enc.setBuffer(dsBank.globPool.kvGlobSc.buffer, offset: 0, index: 6)
        enc.setBytes(&gParams, length: MemoryLayout<GlobCommitParams>.size, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: C >> 6, height: 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        // SWA layer 0 (src offset 0 -> dst layer 0) and SWA layer 2 (src offset 2*layerBytes -> dst layer 1)
        enc.setComputePipelineState(psoSwaWrap)
        let swaGrid = MTLSize(width: 128, height: C, depth: 8)
        let swaTG = MTLSize(width: 32, height: 4, depth: 1)
        let swaDstLayerBytes = 2 * 8 * 1024 * 128 * 2
        var s0 = SwaCommitParams(pos: UInt32(ctxPos), nKeep: UInt32(C), srcL: UInt32(C), swaLayers: 1)
        enc.setBuffer(nk.buffer, offset: 0, index: 0)
        enc.setBuffer(nv.buffer, offset: 0, index: 1)
        enc.setBuffer(dsBank.dsKvSwa.buffer, offset: 0, index: 2)
        enc.setBytes(&s0, length: MemoryLayout<SwaCommitParams>.size, index: 3)
        enc.dispatchThreads(swaGrid, threadsPerThreadgroup: swaTG)

        enc.setBuffer(nk.buffer, offset: 2 * layerBytes, index: 0)
        enc.setBuffer(nv.buffer, offset: 2 * layerBytes, index: 1)
        enc.setBuffer(dsBank.dsKvSwa.buffer, offset: swaDstLayerBytes, index: 2)
        enc.setBytes(&s0, length: MemoryLayout<SwaCommitParams>.size, index: 3)
        enc.dispatchThreads(swaGrid, threadsPerThreadgroup: swaTG)

        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let err = cb.error {
            throw CoreAIInkling2Error.gpuFailure("MetalDSparkKVCommit failed: \(err)")
        }
    }
}
