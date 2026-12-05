# M3MACOPTIMA — Complete Engineering Playbook for Maximum-Speed Swift & AI Neural Networks on Apple M3 Max (48 GB UMA)

> **Target Machine:** MacBook Pro (`Mac15,9`), **Apple M3 Max** — `16`-core CPU (`12P + 4E`, `2.70 TFLOPS` AMX, no SME), **`40`-core GPU** (`applegpu_g15s`, `MTLGPUFamily.apple9`, Metal 4.0/4.1, **no M5 `apple10`/NAX**), `16`-core `h15c` Neural Engine (`18 TOPS` FP16, `32 MB` SRAM), **`48 GB` Unified Memory** (`512-bit LPDDR5-6400`, `400 GB/s` pin spec / **`361.0–375.9 GB/s` empirical ceiling**), Hardware Media Engine (H.264/HEVC/AV1/ProRes).
>
> **Validated Toolchain:** macOS `27.3 Beta 2 (26C5047e)`, Xcode `27.3 Beta 2 (27C5035i)`, Swift `6.4.4`, `CoreAI.framework 3610.5.3`, `xcrun coreai-build 3610.5.1`, `CoreML 9`, `mlx-swift` (`00afc1d`), Independent IEEE-754 FP64 numerical reference.
>
> **Zero Speculation Rule (`AGT-19`):** Every threshold, latency, bandwidth number, kernel rule, and rejected trap in this handbook was measured synchronously on this exact M3 Max across **48+ formal experiments (`E-001`–`E-048e`)** and **23 empirically proven Apple Silicon Laws** (`../EXPERIMENT_LOG.md`, `../DECISION_LOG.md`).

---

## Playbook Structure (Read by Subsystem)

| Guide | What You Will Master |
|---|---|
| **[01 — Hardware Physics & 5-Engine Placement](01_HARDWARE_PHYSICS_AND_5_ENGINE_PLACEMENT.md)** | True DRAM ceiling (`361–376 GB/s`, why `400.0` is unreachable), `15.13 TFLOPS` HMMA ceiling, `48 MB` SLC & `32 MB` ANE SRAM boundaries, `-45.2 GB/s` ANE/GPU UMA contention, `214 µs` CPU↔GPU sync tax, and the mathematically optimal 5-engine assignment (`GPU`, `ANE`, `AMX`, `P-CPU MMU`, `MTLIO-DMA`). |
| **[02 — Swift 6.4 & Metal 4 Kernel Engineering](02_SWIFT6_AND_METAL4_KERNEL_ENGINEERING.md)** | Writing bare-metal Swift 6 + `mlx-swift` / custom Metal kernels: Scalar `v4b` (`half4` + `E2M1_LUT_H`) vs `simdgroup_matrix` HMMA crossover (`M=1..4` vs `M>=8`), FP32 accumulator invariance, `-ffast-math tanh(|x|>44.3) -> NaN` law, Fixed-`L` Anti-JIT verify law, Zero-Read Sentinel `E=128` Dynamic Top-P kernel, `~45 µs` dispatch floor, and zero-sync GPU loops. |
| **[03 — Core AI 1.0 GA & Core ML ANE Deployment](03_COREAI_AND_COREML_ANE_DEPLOYMENT.md)** | Choosing CoreAI vs Bare-Metal Metal vs CoreML 9; 4-stage sharding under 48 GB UMA; Law #21 (`--min-deployment-version 27.3` AOT); Law #22 & #22b (Single-Slot `17 GB` Residency & Irreversible `L=16`); Law #13 (`+4.94 GB` `ComputeStream` leak); Zero-Copy `MTLBuffer` ANE Vision (`18.5 ms`, `51.01 dB`); Background ANE entitlement (`179282606`). |
| **[04 — 48 GB UMA, KV Cache & `MTLIO` Storage](04_MEMORY_UMA_KV_CACHE_AND_MTLIO_STORAGE.md)** | `iogpu.wired_limit_mb = 40960`; Law #17 (`+37.7 ms/GiB` host-swap `dynamic_lwm` tax); Law #15 (`59×` GPU sparse-paged KV wall → 8P-CPU MMU commit); Hybrid `SWA + Paged Q8 Global KV` (`19.14 MB/1K` → `512K` certified); Law #16 (`MTLIOCommandQueue` DMA `5.96 GB/s` / `0.47 s` NVMe vs `0.81 s` USB4); Darwin `2 GiB` syscall cap; internal NVMe vs external USB4 SSD rules. |
| **[05 — Quantization, Speculation & Neural Architecture Tuning](05_QUANTIZATION_SPECULATION_AND_NEURAL_ARCH.md)** | Precision boundaries (`NVFP4`/`MXFP8`/`Q8` vs sacred FP32/BF16 control weights); IEEE-754 FP64 gating (`KL`/`SQNR`); `DFlash 2 Q4` (`embed_norm` + FP32 residuals); Law #18 (Sparse-MoE Coupon-Collector `b=3` vs `b=7`); Law #20 (Chain-Rule Confidence `AUC=0.885`); Law #23 (Dynamic Top-P × `DFlash 2` Pareto Dominance); rejected compression traps (`loop_2pass`, `Q4 attn`, `SVD`). |
| **[06 — Benchmarking, Profiling & Host Hygiene](06_BENCHMARKING_PROFILING_AND_HOST_HYGIENE.md)** | Honest silicon measurement: `footprint --wired --swapped`, hunting leaked swap (`PID 94745` `25 GB` case study), M3 Max silent thermal DVFS (`1217 → 733 MHz`), `xctrace` Metal/ANE traces, `MLComputePlan`, `MTL_SHADER_VALIDATION=1`, and `O(1)` Swift host plumbing (`64.2×` UTF-8 streaming parser, `4.38 µs` `512K` NGram, fixed-width HUD). |

---

## Executive Decision Matrix: Picking the Right Stack on This M3 Max

| Target Workload on M3 Max 48 GB | Recommended Stack | Expected Ceiling | Critical Guardrail |
|---|---|---|---|
| **Interactive LLM/MoE (`<= 8K`, heavy Mac desktop load / swap `> 2 GB`)** | **Pure Swift 6.4 `CoreAI` Single-Slot** (`V4.6` pattern, weights on internal NVMe) | `1.3–1.8 GB` process RAM · `51–95 tok/s` fresh (`128.5` edit) | **NEVER** warm 2+ `17 GB` slots or lazy-load `L=16` (`Law #22/#22b`). |
| **Max-Speed LLM/MoE (`<= 32K`, clean host RAM `>= 50%` free)** | **Pure Swift 6 Bare-Metal `mlx-swift` + Custom Metal Kernels** (`DFlash 2 Q4` + Dynamic Top-P `p=0.85, minK=4`) | `81–84 tok/s` avg (`95–98` Math/JSON, `73` Code) · `556 t/s` prefill | Lock fixed `verifyBlock.count` (0 JIT stalls); keep host swap low (`20.8 GB` wired). |
| **Ultra-Long-Context Repo/Document AI (`32K – 512K`)** | **Pure Swift 6.4 `CoreAI` Locked `{4, 1024}` + Paged `Q8` Global KV + `MTLIO` Snapshots** (`V5.3/V5.4` pattern) | `618–724 t/s` prefill · `500K` live (`0.0 MB` leak) · **`0.47 s`** `128K` NVMe reload | Use `8P-CPU` KV commit (`59×` faster than GPU wiring, `Law #15`) + 1 mid-chunk drain. |
| **Standalone Vision / OCR / Embeddings / Rerankers (`<= 3B` dense)** | **`h15c` ANE (`CoreAI` LUT8 `.h15c.aimodelc` or `CoreML 9` LUT8 `.mlmodelc`) + Zero-Copy `MTLBuffer`** | `18.5–35.9 ms` (`3.6×–7×` vs GPU) · `0 MB` GPU RAM · `PSNR > 51 dB` | Run **sequentially** before/after GPU decode — NEVER overlap DRAM-spilling ANE with GPU decode (`-45.2 GB/s`, `Law #8`). |
| **Video Frame Ingestion (`MP4/MOV` for VLM)** | **Hardware `VideoToolbox` + `ImageIO`/`vImage` + `LUT` Preproc** | `3.6 ms` preproc · `0` FFmpeg / `0` Python | Keep normalization in precomputed `256`-entry LUTs on P-CPU. |

---

## Top 10 Golden Rules (Before Writing a Single Line of Swift or Metal)

1. **Know Your Exact Ceilings:** Real user DRAM streaming on M3 Max tops out at **`361.0 GB/s` med / `375.9 GB/s` p10** (`90.3%–94.0%` of `400 GB/s`); HMMA tops out at **`15.13 TFLOPS`** (`FP32` acc == `FP16` acc). Never chase `400.0 GB/s` or M5 `apple10` NAX features on `apple9`.
2. **Respect One-Heavy-Metal-Process & `iogpu.wired_limit_mb`:** Check `sysctl iogpu.wired_limit_mb` (`40960`, never `30720`), kill leaked background swap hogs (`vm.swapusage`), and run only **one** `18–20 GB` Metal server at a time.
3. **Never Bounce Decode Loops to CPU or ANE:** A GPU↔CPU round-trip costs **`214.3 µs`** (`48× = +10.3 ms`); concurrent ANE steals **`-45.2 GB/s`** from GPU. Keep all layer-to-layer decode math 100% GPU-resident.
4. **Match Kernel Architecture to Batch Size `M`:** Use **scalar `v4b` (`half4` + register LUT)** for `M = 1..4` decode (`1.29–1.54×` faster than MMA); use **`simdgroup_half8x8 -> float8x8` HMMA** (`15.13 TFLOPS`) for `M >= 8` prefill.
5. **Never Quantize Control Weights:** Keep routers, `e_score_correction_bias`, `AttnRes`, loop message gates, and RMSNorms in **FP32 / BF16** (`< 1%` of bytes, `99%` of stability).
6. **Guard Metal `-ffast-math` & Dynamic Shapes:** Always wrap `tanh` / `exp` in `metal::precise::tanh(clamp(x, -20.0f, 20.0f))`; never let speculative verify block length `L` vary mid-decode (prevents `+2.0–2.5 s` MLX shader JIT freezes).
7. **Use `Dynamic Top-P` (`sentinel E=128`) Instead of Static `top-K`:** Keeping `k = 7..8` on hard tokens and early-exiting on easy tokens (`k = 2..4`) cuts DRAM reads while **preserving/boosting** speculative drafter acceptance (**Law #23**).
8. **Respect CoreAI Single-Slot Residency (`Law #22/#22b`):** In `CoreAI 3610.5.3`, each active verify entrypoint (`L=4`, `L=8`, `L=16`) holds its own `~17 GB` GPU mapping; never co-reside two slots on 48 GB under swap, and never touch `L=16` in fixed single-slot mode.
9. **Commit Sparse Paged KV on 8P-CPU & Load Snapshots via `MTLIOCommandQueue`:** `8P-CPU` demand-faulting beats GPU virtual-buffer wiring **`59×`** (`12.25` vs `722.5 ms`); `MTLIO` DMA loads `2.6 GB` KV snapshots in **`0.47 s`** on internal NVMe (`-2.56 GB` heap).
10. **Verify Every Change With Honest Telemetry:** Always measure `footprint --wired --swapped`, `sysctl vm.swapusage`, `p10/median/mean` across cool runs (DVFS guard), `MTL_SHADER_VALIDATION=1`, and FP64 KL/SNR parity.
