# Reusable Components

Full inventory of every custom Metal kernel module, Swift 6.4 runtime component, Core AI exporter, and hardware probe in this repository (Apache-2.0, zero Python at runtime). Every module below can be copied independently into other Apple Silicon MoE or VLM projects.

---

## 1. SwiftRuntime Metal Kernels (43 `MLXFast.metalKernel` ops across 6 files)

| File | Kernels | Role and measured effect |
| --- | ---: | --- |
| [Inkling2AppleKernels.swift](SwiftRuntime/Sources/Inkling2AppleCore/Inkling2AppleKernels.swift) | 10 | NVFP4/MXFP8 MoE (1.40x) + SRAM Q8 head (2.59 ms) |
| [Inkling2CoreKernels.swift](SwiftRuntime/Sources/Inkling2AppleCore/Inkling2CoreKernels.swift) | 12 | Dynamic Top-P router (+16%), RMSNorm, ShortConv |
| [Inkling2KV8VerifyAndQuest.swift](SwiftRuntime/Sources/Inkling2AppleCore/Inkling2KV8VerifyAndQuest.swift) | 10 | Direct-KV8 + Quest verify (52.5 tok/s @ 768K) |
| [Inkling2VerifyKernels.swift](SwiftRuntime/Sources/Inkling2AppleCore/Inkling2VerifyKernels.swift) | 6 | Tree verify attention, ShortConv, expert epilogue |
| [Inkling2PrefillKernels.swift](SwiftRuntime/Sources/Inkling2AppleCore/Inkling2PrefillKernels.swift) | 4 | O(S) Quest flash prefill (652 to 656 tok/s flat) |
| [Inkling2DFlash2.swift](SwiftRuntime/Sources/Inkling2AppleCore/Inkling2DFlash2.swift) | 1 | Fused DFlash 2 drafter (5.6 ms W6 / 4.6 ms W4) |

Reusable non-kernel Swift modules in `SwiftRuntime/`:

| Module | Source File | Role and measured effect |
| --- | --- | --- |
| ReplaySSM Ring-Buffer Cache | [Inkling2GlobalKV8Cache.swift](SwiftRuntime/Sources/Inkling2AppleCore/Inkling2GlobalKV8Cache.swift) | O(1) ShortConv rollback + INT8 global KV store |
| Double-Window SWA + Snapshots | [KVSnapshotStore.swift](SwiftRuntime/Sources/Inkling2AppleCore/KVSnapshotStore.swift) | SWA-2048 (1,700x less copy) + 3.08 s 512K restore |
| 86-Line `MTLIOCommandQueue` DMA | [MetalFastIO.swift](SwiftRuntime/Sources/Inkling2AppleCore/MetalFastIO.swift) | 0.47 s NVMe DMA (5.96 GB/s, -2.56 GB peak RAM) |
| Zero-Copy ANE Vision + APC | [Inkling2VisionANE.swift](SwiftRuntime/Sources/Inkling2AppleCore/Inkling2VisionANE.swift) | 18.5 ms ANE ViT, 0 MB GPU RAM, 0.0 ms cached |
| Hardware Video Frame Decode | [Inkling2VideoDecoder.swift](SwiftRuntime/Sources/Inkling2AppleCore/Inkling2VideoDecoder.swift) | AVFoundation/VideoToolbox frame decode for Vision |

Key implementation notes:

- `gather_nvfp4_qmv_v3` and `gather_nvfp4_gate_up_swiglu_v3` use `half4` and `E2M1_LUT_H` to preserve native FP4 and FP8 expert bytes without re-quantization.
- `inkling2_expert_routing_dyn_topp` runs in one simdgroup and writes a sentinel expert index so skipped experts exit on cycle 1.
- `Inkling2KV8VerifyAndQuest.swift` cooperatively loads each 32-token KV8 tile once across all 6 speculative tree queries (6x less DRAM traffic) and stages 1.5 KB of shared memory for on-the-fly relative bias (0.32 ms per layer for Quest scoring).

---

## 2. Pure Apple Core AI (`SwiftCoreAIOnly/` and `exporters/`)

### Swift Core AI runtime modules (`SwiftCoreAIOnly/`, 9.7 MB binary, zero MLX)

| Module | Source File | Role and measured effect |
| --- | --- | --- |
| 4-Stage AOT Core AI Engine | [Inkling2CoreAIEngine.swift](SwiftCoreAIOnly/Sources/Inkling2CoreAI/Inkling2CoreAIEngine.swift) | ComputeStream + queue OOM cure (68.8 t/s, 2.4 GB) |
| Zero-RoPE Virtual-Quest Bank | [Inkling2VirtualQuestBank.swift](SwiftCoreAIOnly/Sources/Inkling2CoreAI/Inkling2VirtualQuestBank.swift) | CPU INT8 KV -> 16K buffer (205K @ 45.4 tok/s) |
| CPU-MMU Paged KV Bank | [Inkling2PagedGlobalKVBank.swift](SwiftCoreAIOnly/Sources/Inkling2CoreAI/Inkling2PagedGlobalKVBank.swift) | 8P-CPU commits beat GPU 59x (12.25 vs 722 ms) |
| Metal Paged KV Commit Shaders | [MetalPagedKVCommit.swift](SwiftCoreAIOnly/Sources/Inkling2CoreAI/MetalPagedKVCommit.swift) | 5 Metal pipelines (Q8/Quest, SWA, Conv, 4-tap) |
| Persistent Prefix Cache | [Inkling2PrefixCache.swift](SwiftCoreAIOnly/Sources/Inkling2CoreAI/Inkling2PrefixCache.swift) | Active KV + 48x4 ShortConv + drafter cache |
| O(1) UTF-8 + 54-bit NGram | [Inkling2CoreAITokenizer.swift](SwiftCoreAIOnly/Sources/Inkling2CoreAI/Inkling2CoreAITokenizer.swift) | 64.2x streaming decode + 4.38 us 512K n-gram |
| Core AI ANE Vision | [Inkling2CoreAIVision.swift](SwiftCoreAIOnly/Sources/Inkling2CoreAI/Inkling2CoreAIVision.swift) | ANE LUT8 ViT + automatic Core ML ANE fallback |
| Core AI Metal Support | [CoreAIMetalSupport.swift](SwiftCoreAIOnly/Sources/Inkling2CoreAI/CoreAIMetalSupport.swift) | Shared `MTLBuffer` views and Core AI error helpers |

### Core AI `TorchMetalKernel` exporter modules (`exporters/`)

The shipped Tree-W6 exporter ([25a_export_coreai_v49_tree_w6.py](exporters/25a_export_coreai_v49_tree_w6.py)) adds 13 fused Tree-W6 kernels on top of shared NVFP4/MXFP8, attention, and DFlash 2 kernel modules (180 total `TorchMetalKernel` definitions across all 12 exporter modules including earlier v3/v4/v5 iterations):

| Exporter Kernel Module | Kernels | Role |
| --- | ---: | --- |
| [coreai_v49_tree_kernels.py](exporters/coreai_v49_tree_kernels.py) | 13 | Tree-W6 verify, SRAM Q8 M=6, Markov DFlash 2 |
| [coreai_inkling2_v53_dense_moe.py](exporters/coreai_inkling2_v53_dense_moe.py) | 13 | Q8/Q4 HMMA + counting-sort NVFP4/MXFP8 MoE |
| [coreai_v47_kernels.py](exporters/coreai_v47_kernels.py) | 16 | Coalesced LoopMessageGate and RMSNorm kernels |
| [coreai_dflash2_v55.py](exporters/coreai_dflash2_v55.py) | 8 | Zero-spill Q4 HMMA DFlash 2 drafter kernels |
| [coreai_inkling2_fused_kernels.py](exporters/coreai_inkling2_fused_kernels.py) | 11 | Fused Stage-1 graph-op reduction kernels |
| [coreai_inkling2_v52_kernels.py](exporters/coreai_inkling2_v52_kernels.py) | 8 | 512K Quest page select and L=256 cold prefill |
| [coreai_inkling2_v53_attn.py](exporters/coreai_inkling2_v53_attn.py) | 3 | GQA-3 Global, XAttention, and SWA-1024 FlashAttn |
| [coreai_inkling2_lib.py](exporters/coreai_inkling2_lib.py) | 8 | Base NVFP4/MXFP8 Core AI building blocks |

Additional CLI entrypoints under [exporters/](exporters/): `24a_export_v48_quest_qproj.py` (Virtual-Quest Q8 projections), `22a_export_coreai_v48_prefill256.py` (L=256 prefill), `18e_export_coreai_v46.py` (8K baseline), `15d_export_coreai_v53.py` (512K paged), `03b_export_vision_coreai.py` and `03_export_vision_ane.py` (ANE LUT8 ViT), and `02_repack_and_ablate.py` (verbatim NVFP4/MXFP8 + Q8 dense repack).

---

## 3. Hardware Probes, FP64 Reference, and Tuning Manual

| Component | Path | What It Measures |
| --- | --- | --- |
| Apple Silicon Capability Probe | [07a_probe_apple_silicon_hw.swift](tools/07a_probe_apple_silicon_hw.swift) | Metal, Core AI, VideoToolbox, Accelerate info |
| M3 Max DRAM Bus Probe | [20a_e048a_m3max_400gbps_probe.swift](tools/20a_e048a_m3max_400gbps_probe.swift) | Sustained DRAM ceiling (361 to 376 GB/s) |
| `MLComputePlan` ANE Auditor | [audit_ane_plan.swift](tools/audit_ane_plan.swift) | Exact ANE vs GPU op placement |
| GPU/ANE UMA Contention Probe | [07f_concurrent_gpu_ane_and_audit.swift](tools/07f_concurrent_gpu_ane_and_audit.swift) | Concurrent GPU/ANE bandwidth drop (-13.4%) |
| Open-Source NumPy FP64 Verifier | [verify_fp64_reference.py](oracles/verify_fp64_reference.py) | 48 GB UMA model and KV8/Quest retrieval SNR |
| M3 Max Tuning Manual + 29 Laws | [docs/m3-tuning-manual/](docs/m3-tuning-manual/) | 6 chapters + [29 laws](docs/APPLE_SILICON_26_HARDWARE_LAWS.md) |

Run the NumPy FP64 reference without installing dependencies:

```zsh
uv run --with numpy oracles/verify_fp64_reference.py
```

## Limitations

- `SwiftRuntime/` kernels target macOS 15+ on Apple Silicon; `SwiftCoreAIOnly/` and `.h15c.aimodelc` bundles target Apple M3 Max on macOS 27.3 Beta 2+ (re-export with `--arch auto` for M2, M4, or M5).
- Three Core AI runtime constraints discovered while building these components are tracked publicly at [apple/coreai-models#586](https://github.com/apple/coreai-models/issues/586), [#587](https://github.com/apple/coreai-models/issues/587), and [#588](https://github.com/apple/coreai-models/issues/588).
