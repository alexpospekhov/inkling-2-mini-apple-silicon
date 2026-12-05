# Apple Silicon Hardware & ML Runtime Testing Methodology Log (`Mac15,9` M3 Max 48 GB)

> **Project:** `milestone` — Native Apple Silicon Rebuild of **Inkling-2-Mini (26.4B Looped MoE VLM)**  
> **Host Hardware:** MacBook Pro (`Mac15,9`), Apple M3 Max — **16 CPU** (`12P + 4E`), **40 GPU** (`apple9` Metal 4, 400 GB/s UMA, no M5 NAX/SME), **16-core `h15c` ANE** (`18 TOPS FP16`, `32 MB` SRAM), **48 GB Unified Memory** (`sysctl iogpu.wired_limit_mb = 40960`)  
> **Software Stack:** macOS `27.3 Beta 2–3 (26C5047e–26C5056a)`, Xcode `27.3 Beta 2 (27C5035i)`, Swift `6.4.4`, `xcrun coreai-build 3610.5.1`, `CoreAI.framework 3610.5.3–3610.5.4`, `coreai-core 1.0.0`, `coreai-torch 0.4.4`, `coreai-opt 0.5.0`, `coremltools 9.0`, `mlx-swift main (00afc1d)`, **IEEE-754 FP64 Numerical**  
> **Master Ledger:** [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) (`E-001..E-063e`) · [DECISION_LOG.md](DECISION_LOG.md) (`D-001..D-046`)

This document records **exact, battle-tested protocols for benchmarking, bisecting, profiling, and verifying Apple Silicon ML workloads across every compute unit (Metal 4 GPU, `h15c` ANE, CPU/AMX) and Apple framework (`CoreAI 1.0`, `CoreML 9`, `MLX`, `Metal`, `Accelerate`)**, including every silent hardware/compiler trap we caught during `E-001..E-036`.

---

## 1. Scientific Protocol & Experiment Hygiene (`AGT-19`)

1. **Pre-Run Quantitative Gate:** Before modifying a kernel, quantization scheme, or runtime path, assign sequential ID `E-NNN`, state an explicit numeric prediction (e.g., `ms/stage`, `GB/s`, `SNR dB`, `KL < 0.005`, `Swapped == 0 B`), and define the exact Pass/Reject criterion.
2. **Pre-Implementation Analytical Modeling (IEEE-754 FP64 oracle):** Before writing Metal shaders or exporting 18 GB of weights, run analytical Roofline + weight-distribution checks directly from `.safetensors` in IEEE-754 FP64 (`oracles/{model_e035_coreai_roofline.py,plan_coreai_4stage_budget.py,audit_vision_lut8_oracle.py}`).
3. **Child-Process Isolation for Native Compilers & Benchmarks:** Every framework probe (`MPSGraph`, `CoreAI`, `CoreML`, `mlx-swift`) runs in a **fresh isolated child process**. Why:
   - Native C++ assertions (`SIGABRT -6` in `MPSGraphExecutable.mm`, `E-029`/`E-030b`) kill only the child, preserving the harness and earlier receipts.
   - Prevents cumulative GPU residency, dirty `IOAccelerator` pages, or Python RSS fragmentation (`E-002`: monolithic run falsely showed `16 GB` swap vs `0 B` in isolated runs!).
4. **Immutable Receipts & Symmetric Logging:** Every run writes raw metrics to `receipts/<phase>_<id>_<topic>.json` and appends a row to `EXPERIMENT_LOG.md` for **BOTH `KEPT` and `REJECTED`/`BLOCKED`** outcomes. Failed hypotheses are first-class empirical evidence.

---

## 2. Testing Apple9 Metal 4 GPU Compute, Occupancy & Bandwidth

### 2.1 Raw DRAM Ceiling First (Stop Guessing Whether You Are Memory-Bound)
- **Protocol (`E-036a`, `scripts/11h_e036a_nvfp4_bandwidth_hunt.py`):** Before tuning a quantized GEMV (`NVFP4` MoE on real 6-layer `L6..L11`, `215 MB` active weights), write a minimal-ALU bandwidth probe reading the exact same weight tensors through the exact same `TorchMetalKernel` / `CoreAI` runtime.
- **What it revealed on M3 Max (`400 GB/s` theoretical):**
  - Pure Metal Q8 LM Head (`E-008`): **`302.8 GB/s`** (`75.7%` of peak UMA).
  - CoreAI `TorchMetalKernel` raw DRAM read ceiling (`E-036a A6`): **`1.112 ms` p10 (`193.3 GB/s`)**.
  - Turbo V3 `NVFP4` kernel (`A0`/`B0`): `2.286 ms` (`94 GB/s` hot) / `1.668 ms` (`128.9 GB/s` cool) → immediately proved the kernel was **LUT/occupancy-bound, not DRAM-bound**, guiding us straight to `Outputs=4 + tg=256` (`min 1.394 ms`, `154 GB/s` = `79%` of CoreAI ceiling).

### 2.2 Defeating Silent M3 Max Thermal DVFS / IVDM Throttling (`E-017`)
- **The Trap:** On MacBook Pro M3 Max, `ProcessInfo.thermalState` continues reporting **`.nominal`** even after Apple's power controller (`IVDM`) silently throttles AGX GPU clocks from **`1217 MHz → 733 MHz` (`-27%` to `-40%` throughput loss!)** during back-to-back multi-minute sweeps (observed in `E-017` and `E-035` `ru_prose`).
- **Our Measurement Protocol:**
  1. Separate **GPU warmup** (`warmup >= 15` iterations or full `engine.warmup()`) from timed iterations so cold Metal pipeline compilation (`~43 s` after cache clear) never pollutes inference latency.
  2. Insert mandatory **`10–12 s` thermal cooldowns** between benchmark cases (`11h_e036f`, `11h_e036i`).
  3. Record **`p10`, `median`, `min`, and every individual run** (never a single unverified peak) alongside wall time and per-phase breakdown (`prefillMs`, `draftMs`, `verifyMs`, `commitMs`).
  4. When A/B testing two kernels, interleave or run both inside ONE `.aimodelc` bundle in the same thermal window (`E-035a/b`, `E-036c2`, `E-036g`).

### 2.3 Catching Invisible Apple9 AGX Register-to-Stack Spills (`E-018`, `E-035a→b`, `E-036f→g`)
Metal does **not** warn at runtime when a shader spills registers to thread-local device memory, yet spills silently cut throughput **`1.3×–2.0×`**. We discovered and proved **three distinct spill mechanisms** on M3 Max (`apple9`):

| Spill Trap Caught | Symptom Measured on Silicon | Root Cause in Metal Compiler | Verified Zero-Spill Fix & Speedup |
|---|---|---|---|
| **Wide `uint4` 16B loads (`E-018`)** | `0.51×` regression (`1.325 ms`) | Live FP16 unpack registers exceed SIMD register file | `half4 + uint2` (`8B`) + `E2M1_LUT_H` → **`1.40×`** (`T=3`) |
| **Dynamic array indexing (`E-035a→b`)** | `0.90×` (`NVFP4 L=3`), `0.68×` (`MXFP8 L=32`) | Indexing `half4 x0[j]` inside runtime `for (j < cnt)` forces thread-stack RAM allocation | Compile-time `template<uint Tokens>` + `#pragma unroll` + `switch(cnt)` → **`1.40×` (`L=3`), `2.08×` (`L=32`), `150.00 dB` bit-exact** |
| **Max-case `switch(cnt)` inflation (`E-036f→g`)** | `L=3: 31.2 ms` vs `L=4/5/7: 43.8/54.8/102.4 ms` cliff! | Instantiating `tmpl<7>` inside `switch(cnt)` allocates `tmpl<7>` registers for the ENTIRE kernel, spilling even on `cnt=1..3` | `uint64` 2-op `simd_or` bitmask + `my_idx % 3 == 0` parallel chunking capping at **`max tmpl<3>`** → **`1.27×` (`L=4`), `1.28×` (`L=5`), `1.75×` (`L=7`, `-39 ms/round`), `L=8` unlocked at `7.44 ms`, `150.00 dB` bit-exact!** |

### 2.4 Testing 40-Core Saturation (`Split-K` & Threadgroup Geometry)
- **Rule:** M3 Max has **40 GPU cores**; launching `< 40` threadgroups leaves silicon dark.
  - **Rejected (`E-036c`):** Fusing FP32 router+top8 into `1 TG/token` (`K_FUSED_ROUTER_TOP8_V4`, reading `7.08 MB` on `1/40` cores) regressed Stage 1 by **`+0.49 ms` (`L=1`) / `+0.88 ms` (`L=3`)** vs 40-core MPSGraph matmul.
  - **Kept (`E-035b`):** `SWA Split-4` (`24 heads × 4 = 96 TGs`) + `Global Split-8` (`24 heads × 8 = 192 TGs`) saturated all 40 cores, cutting 6-layer RelAttn **`5.47×` @ 1K (`5.48 → 1.00 ms`)** and **`6.69×` @ 4K (`8.01 → 1.20 ms`)**!
  - **Threadgroup sweep (`E-036c2`, `E-036g`):** Always ablate `tg=64 / 128 / 256` on real layer shapes: `Q8 Linear` peaked at `tg=128` (`8` rows/TG), while `NVFP4` bit-decode peaked at `tg=256` (`Outputs=4`).
- **Metal Validation vs Benchmark Toggle:** Run correctness checks with `MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1` and our `ErrorRecordingCommandQueue` proxy (`CoreAIMetalSupport.swift`), and disable shader validation during throughput benchmarks.

---

## 3. Testing Unified Memory (48 GB UMA), `footprint`, Swap & `MTLResidencySet`

1. **Never Trust `ps` RSS Alone:** `ps` conflates clean file-backed `mmap` pages with dirty anonymous GPU allocations and hides compressed/swapped pages. Every memory measurement in `milestone` runs:
   ```zsh
   footprint --wired --swapped -p <pid>
   sysctl iogpu.wired_limit_mb
   ```
   We log four exact numbers: **`phys_footprint`**, **`phys_footprint_peak`**, **`IOAccelerator (graphics)` Dirty/Wired**, and **`Swapped` (gate: `0 B` on working 48 GB Mac)**.
2. **Clean File-Backed `mmap` vs Dirty Anonymous `IOAccelerator` (`E-030`, `E-034`, `E-036f`):**
   - `Upstream M0` (Python MLX): `26.42 GB` `phys_footprint` (`25.70 GB` dirty `IOAccel`, **`4.68 GB` swapped!**).
   - `mlx-swift v1.2.0` (Pure Swift 6): **`20.59 GB`** `phys_footprint` (`0 B` swap).
   - **`100% Pure Apple Core AI` (`.h15c.aimodelc`):** **`1.15–1.55 GB` `phys_footprint`** (**`15×–18×` lower RAM**, `0 B` swap!) because AOT Core AI weights stay clean file-backed `mmap` instead of anonymous GPU allocations.
3. **Catching the CoreAI `3610.5.3` `MTLResidencySet` Wiring Wall (`E-036e`):**
   - Even though `.h15c.aimodelc` weights have tiny `phys_footprint`, **each simultaneously loaded `Stage0..3` `InferenceFunction` entrypoint wires `17.1 GB` inside `MTLResidencySet`** against `sysctl iogpu.wired_limit_mb = 40,960 MB` (`40.96 GB`)!
   - Loading 2 entrypoints (`34.2 GB <= 40.96 GB`) passes; loading a **3rd** (`51.3 GB > 40.96 GB`) triggers `kIOGPUCommandBufferCallbackErrorOutOfMemory` even when `22 GB` RAM appears free!
   - **Verified Fix (`Inkling2CoreAIEngine.swift`):** 2-slot Stage LRU (`ensureV4StagesLoaded(for:)`) + **recreating `MTLCommandQueue` & `ComputeStream` on LRU eviction** (CoreAI releases the old `MTLResidencySet` only when the old queue drops!) + matching `prefill` tail tiling (`preferredTailLen`) to decode `L` (`0` evictions during decode!).
4. **Disk & Specialization Cache Hygiene (`E-035c`):** `CoreAI.framework` writes `~17 GB` per unique `.aimodelc` hash into `~/Library/Caches/coreai-cache/26C5047e/<process>/` with zero auto-eviction (caught `233 GB` accumulated on internal `/`). Automated cleanup via `scripts/cleanup_coreai_cache.py --python-only` after every Python probe keeps `/` at `> 190 Gi` free while preserving Swift's warm `inkling2-coreai` specialization cache.

---

## 4. Testing Heterogeneous Placement: Metal 4 GPU vs `h15c` ANE vs CPU/AMX

We never assume "ANE is faster" or "CPU is free" — we verify hardware placement with **four independent instruments** plus real head-to-head wall timings:

| Tool / Method | Target Format | What It Proves on M3 Max |
|---|---|---|
| **`MLComputePlan`** (`CoreML 9`) | `.mlmodelc` | Exact per-op placement (`Inkling2VisionANE.mlmodelc`: **`11,074/11,074 = 100.0% ANE`**) |
| **`xcrun coreai-build inspect --io --metadata --storage --compute --ops --json`** | `.aimodel` / `.aimodelc` | Exact op count, storage footprint, compute plan, and zero `MutableViews` verification |
| **`coreai_torch.debugging.{compute_plan, CoreAIProbedInspector, validator}`** | `.aimodel` (Python) | `264/264 = 100% GPU` layer placement (`E-031`) and per-op NaN/drift bisection |
| **`xcrun xctrace` (`Core AI.tracetemplate` + `ane-hw-intervals`)** | Live Swift binary | Hardware ANE execution intervals + 4-phase Core AI breakdown (**Specialization / Load / Setup / Inference**) |

### Verified Apple Silicon Placement Laws (Measured Head-to-Head on `Mac15,9`)
1. **Standalone Pre-LLM Dense Vision ViT (`318M`, `E-005/006`, `E-035`):** **ANE CRUSHES GPU** — `CoreAI LUT8 h15c ANE = 18.45–18.50 ms` (`PSNR 51.01 dB`, `3.61×` faster than MLX GPU `129.7 ms`), `CoreML 9 LUT8 ANE = 22.98–28.54 ms` (`44.5×` faster than CoreAI GPU fallback `1,270 ms`!).
2. **In-Loop Speculative Drafter (`DSpark 257M`, `E-013` — REJECTED ANE):** Running DSpark on ANE was **`1.82×` SLOWER** (`2.81 ms` vs `1.54 ms` Metal GPU) AND stole **`-45.2 GB/s` UMA bandwidth** when overlapped with GPU! **Law:** keep autoregressive decode + speculative drafting 100% GPU-resident.
3. **Tiny Control Ops on CPU/AMX (`Router / LoopGate / ShortConv`, `E-014` — REJECTED CPU):** One GPU↔CPU synchronization barrier costs **`214 µs`** (`×48 layers = +10.29 ms` — **`27×` more expensive** than executing on GPU!).
4. **macOS 27 Background ANE Gate (`179282606`, `E-033`, `E-035c`):** Testing foreground vs background CLI sessions exposed `ANECompilerService` rejecting Core AI ANE without entitlement `com.apple.developer.background-tasks.continued-processing.inference` → solved via automatic 3-tier Vision cascade (`CoreAI ANE 18.5 ms` → `CoreML LUT8 ANE 28.5 ms` → `CoreAI GPU`).

---

## 5. Testing Apple Core AI / `MPSGraph` Compiler & Runtime Quirks

| Framework Quirk Tested | Probe / Test Variant | Measured Silicon Finding | Engineering Action |
|---|---|---|---|
| **AOT `--min-deployment-version` (`E-031`)** | `27.0` vs `27.3` (`coreai-build 3610.5.1`) | `27.0` **silently corrupted** stateful+Metal4 output to **`1.49 dB`**, slowed `3.5×`, and poisoned `main.hash` cache! | **Hard Law:** ALWAYS compile with `--min-deployment-version 27.3 --architecture h15c` (`61–66 dB`) |
| **Native `GatherMM` `NVFP4/MXFP8` (`E-029`, `E-030b`)** | Path B (`mps_spi.quantized_gather`) vs Path A (`TorchMetalKernel`) | `NVFP4→MXFP4` destroyed **`-47.7 dB` SNR** (`61.6 → 13.9 dB`) & ran **`22.6×–25.2×` slower**; `lhs` & `f8E4M3FN` crashed **`SIGABRT (-6)`** | **Path A `TorchMetalKernel`** locked (`61.6–68.9 dB`, `0.318 ms/layer`) |
| **KV Update Path (`E-032b`, `E-035d`, `E-036b`)** | `index_copy_(1)` vs `coreai.slice_update` vs `dim=0` vs **Zero-State External-KV** | `slice_update` **`2.9×` slower** (`3.64` vs `1.27 ms`); `dim=0` **`0.91×`** (`1.69` vs `1.47 ms`); **removing ALL `MutableViews` (Zero-State External-KV)** slashed Stage 1 **`1.67×`** (`6.83 → 4.10 ms`) and commit **`65×`** (`11.7 → 0.16 ms`, zero rollback!) | **Turbo V4 Zero-State External-KV** shipped (`0` CoreAI `MutableViews` across all 6 bundles!) |
| **Heavy `L=32` `ComputeStream` Stall (`E-033`, `E-035`)** | `ComputeStream.encode` vs `InferenceFunction.run` (`MutableRawView`) | `ComputeStream.encode` hit AGX OOM on Stage `L=32` and silent **`580 ms/chunk`** stall (`260×` slow!) on `DSpark.ingest_32` | Drain per stage on `L=32` / route `ingest_32` via `InferenceFunction.run` (`3.50×` faster 1K DSpark prefill!) |

---

## 6. Independent Numerical Certification & Anti-Lobotomy Battery (Zero Self-Grading)

1. **Independent IEEE-754 FP64 oracle IEEE-754 `double` (FP64) Oracle (Zero Python):**
   - Pure Python FP64 verification scripts (`oracles/verify_*_oracle.py`) read raw `.safetensors` reference tensors and Swift raw `.bin` FP32 logit dumps (`200,058` vocab) directly in **64-bit IEEE-754 `double`**, completely independent of PyTorch, MLX, and Metal.
   - Certifies: **`SNR dB`**, **`PSNR dB`**, **`SQNR dB`**, **`cosine`**, **`maxAbs`**, **`KL_fwd`**, **`KL_rev`**, **`JSD`**, **`top-1`**, and **`top-5` overlap** (`E-034 / E-035 / E-036e / E-036h`: **`3/3` top-1 exact, `KL_fwd = KL_rev = JSD = 0.000000`**!).
2. **Bit-Exact Speculative Depth & Cache Matrix (`inkling2-coreai verify-parity`):**
   - Verifies exact token-for-token equality (`plain == b=2 == b=3 == b=4 == b=6 == b=7 == auto`) across `arith_en`, `code_swift`, and `ru_tech`, plus **Persistent Prefix Cache `#549`** save/restore exactness (`prefixCacheExact == true`) and live **Multimodal VLM** scene comprehension (`vision_img_square.png`).
3. **Anti-Lobotomy Behavioral & Long-Context Battery (`E-010`, `E-020`):**
   - Full **L2 Behavioral Suite** (20-problem Math `20/20`, Swift/Python Code `5/5`, JSON/Tool Calling `17/17`, Vision OCR `3/3`, Russian Technical `5/5`) + **`48K` Needle-in-a-Haystack** retrieval PASS + **Unit Test Suite** (`swift test -j 4`, 6/6 PASS covering tokenizer, prompt builder, `CoreAIHybridNGram`, and `ExternalKVStageBank` SWA wraparound + ShortConv commit).


---

## 7. Turbo V4.4 (`E-038a..E-039`): Hardware FP32 `simdgroup_float8x8` MMA & Zero-Eviction Live `:8070` Methodology

1. **FP16 vs FP32 Hardware MMA Precision Discipline on MoE Models (`E-038a → E-038d`):**
   - On sparse 128-expert Top-8 MoE models, `simdgroup_half8x8` (`Bs = half(fma(q, sc, bi))`) introduces ~`1e-3` weight rounding (`73.94 dB` per linear layer) which is **safe post-router** (200K Softcap LM Head: `2.37 ms` `L=8` / `3.31 ms` `L=16`, `KL = 0.000000`), but can trigger a single top-8 router tie-flip when chained across 6 attention layers (`16.63 dB` on random input, `code_swift` tok 24).
   - **Rule:** Inside MoE decoder layers, use native Apple9 **`simdgroup_float8x8`** (`threadgroup float Bs[32*36]`, full 24-bit IEEE-754 FP32 dequant + FP32 matrix multiply) — measured **`9.629 ms` p10** on real 3.77 GB `Stage 1` (`1.36×` faster than scalar `1R_M16` and faster even than FP16 `half8x8`!) with **`cos = 0.999999`, ZERO router flips**, and `100%` `plain == spec` bit-exactness!
2. **True Zero-Eviction Causal-Padded Prefill Testing (`E-039`):**
   - Measuring per-token SSE timestamps (`sse_events[0..1]`) immediately exposed a hidden `308 ms` Round-1 stall caused by prefill's `L=1` tail evicting `L=4` and recreating `MTLCommandQueue`.
   - Padding the final `1..3` prompt tokens to `L=4` (strictly causal → `nKeep = rem` commit is bit-exact) eliminated `L=1` from the server entirely, holding `stageLRUOrder == [4, 16]` with **0 evictions** across 35 live requests, boosting live SSE **`119.02 → 154.55 tok/s`**, and cutting 35-request end-of-suite `phys_footprint` from `4,554 MB → 2,103 MB` (`Swapped = 0 B`).
3. **Full Anti-Lobotomy Live Server Verification (`SANITY_CHECK_TRANSCRIPT.md`):**
   - Every optimization is gated not only on `KL = 0.000000` (IEEE-754 FP64 oracle) and `swift test` (`9/9`), but on **32 live `:8070` HTTP/SSE end-to-end checks** with full untruncated transcripts archived for human inspection: 5 live SSE speed proofs (`154.55 / 142.95 / 138.21 tok/s`), 5 4-level tool-calling tests (selection + OpenAI unwrap, abstention, 3 real 2-turn closed-loop host executions), 10 math/logic, 5 coding/systems, 3 Russian technical QA (0 mojibake), 2 native `h15c` ANE Vision images, and multi-turn In-Memory APC (`25.18×` TTFT speedup).


---

## 8. Turbo V5 (`E-041a..E-042d`): Breaking the 8K Wall to Live `254,510`-Token Pure Apple Core AI on 48 GB UMA & Road to Fast `512K` (`V5.2`)

Moving a 26.4B looped MoE LLM from `8,192` tokens (`V4.4`) to **`262,144` tokens live on `:8070`** without MLX, without Python, without OOM/swap, and without regressing short-context speed uncovered **five fundamental Apple Silicon / Core AI 1.0 systems laws** — every one discovered by rejecting an intuitive assumption through direct silicon measurement and independent IEEE-754 FP64 verification.

### 8.1 Real-Tensor KV Quantization Laws (`E-041c`, IEEE-754 FP64 on Real 8-Visit Global K/V)
Never select a KV quantization format from generic Llama/Qwen folklore. Capturing all 8 live Global Attention visits (`L5, L11×3, L17×3, L23`) from real Inkling-2-Mini weights and analyzing them in IEEE-754 FP64 revealed two architectural invariants:
- **Zero-RoPE + `qk_l2_clip = 22.6274` (`||K||_2 = 22.13..22.62`) + gamma-free `ValueNorm` (`||V||_2 = 11.314` exact for every token!)** eliminate classic RoPE channel outliers.
- **Resulting Format Hierarchy (identical `18.5 KB/tok` for 8-bit):**
  - **Symmetric Uniform `INT8` (`Q8_sym`, `[-127..127]` + FP16 scale):** **`40.44 dB` SNR, `cos = 0.999949`, `KL = 0.000285`** — **WINNER**.
  - **`FP8_E4M3` (same RAM as `Q8_sym`!):** **`27.97 dB` SNR (`-12.47 dB`), `KL = 0.00809` (`28.4×` worse KL!)** because 3 mantissa bits waste dynamic range on an already L2-clipped hypersphere — **REJECTED**.
  - **`Q4_g32` (`17.88 dB`) & `KIVI-Q4` per-channel (`17.44 dB`, falsified by Zero-RoPE):** plus `Q4_g32` measured **`52.5 ms/layer` (`13.6×` slower than Q8!)** on Metal — **DOUBLE REJECTED**.
- **Heterogeneous Layer Entropy & Looped Redundancy:** `L5` concentrates **`90.2%`** of attention mass in its top-6 pages, whereas looped `L11_p1` is diffuse (**`58.4%`**) and looped Keys show **`cos(pass1, pass2) = 0.856–0.865`** (independently matching `LoopVQ`, `arXiv:2611.05304`).

### 8.2 The CoreAI `3610.5.3` Dynamic-Shape Tax (`+6.8 ms/stage`) vs Static-4096 Demand-Paged Mach VM `bytesNoCopy` Law (`E-042a`)
- **Rejected Hypothesis:** Exporting 6-layer stages with `torch.export.Dim("num_pages", 2..4096)` compiled cleanly in single-kernel probes (`E-041a`), **but** on the real 3.77 GB 6-layer `Stage 1`, CoreAI `3610.5.3` injected a **`+6.8 ms/stage` (`+54 ms/round`)** dynamic-graph dispatch overhead even at `1K` (`12.87 ms` vs V4.4 `6.05 ms`), and `expectFrequentReshapes = true` worsened it to `16.37 ms`.
- **Breakthrough Fix (`3.24×` faster + `0 B` dirty RAM for untouched pages):**
  1. Export **100% STATIC `[4096, ...]`** tensor shapes in `.h15c.aimodelc` (eliminating dynamic graph dispatch completely: real `Stage 1` `verify4` p10 dropped to **`5.560 ms` @ 1K** — *faster than V4.4 8K's `6.052 ms`!* — **`6.569 ms` @ 32K Exact**, **`8.431 ms` @ 128K Exact**, **`11.200 ms` @ 256K Exact**, and **`5.713 ms` @ 256K Quest (`+0.15 ms` delta across 256,000 tokens!)**).
  2. Back the `[4096, ...]` pools in Swift with page-aligned **`mmap(MAP_ANON)` + `MTLDevice.makeBuffer(bytesNoCopy:options:.storageModeShared)`** (`CoreAIMetalSupport.swift`). Untouched virtual pages remain unbacked (`0 B` dirty `phys_footprint`): micro-probe measured **`18 MB` dirty for `4.61 GB` virtual** (`0 B` swap); live `:8070` server idles at **`1.10 GB` `phys_footprint`** and scales smoothly to **`9.07 GB` at `254,510` tokens**!

### 8.3 Two Silent Precision & Register-Spill Traps Caught by Real-Stage Bisection (`E-042a`)
1. **Inkling-2 Softcapped SwiGLU Formula (`21.3 dB → 57.37 dB`):** Inkling-2 applies `sigmoid` to the **un-softcapped** gate `gv0`: `(4*tanh(gv0/4) / (1 + exp(-gv0))) * (25*tanh(uv0/25))`. Accidentally using `exp(-gv)` inside `prefill128` MoE dropped 6-layer SNR to `21.3 dB`; fixing to `exp(-gv0)` + FP32 `simdgroup_float8x8` jumped `Stage 1` `prefill128` to **`57.37 dB` (`cos = 0.999999`, `maxAbs = 0.0625`, ZERO router flips across all 16 verified rows)**.
2. **Apple9 Register-Spill in `Q-Shared L=4` Global Attention (`31.7 ms → 11.2 ms`):** Holding `float4 r0[4]..r3[4]` (64 extra floats/thread) in registers spilled to device thread-stack; staging `r_sh` in threadgroup SRAM inside `if (dist < 1024)` slashed `256K exact` nearly `3×` (`31.7 → 11.2 ms`).

### 8.4 Two-Hook External-SSD CoreAI Isolation (`E-041b`, `E-041d`, Verified via `lsof`)
Setting `HOME=/Volumes/...` does **not** redirect `CoreAI.framework` (`NSHomeDirectory()` reads `getpwuid()`). Live `lsof` auditing uncovered **two distinct internal-SSD write paths**:
1. Persistent specialization cache (`~/Library/Caches/coreai-cache/26C5047e/<process>` — `~18 GB`) → redirected cleanly via **symlink** to `<EXTERNAL_SSD_ROOT>/.coreai-cache/26C5047e/<process>`.
2. Runtime weight staging (`$TMPDIR/payload-*.bin` — `17.1 GB` per run!) → redirected via **`TMPDIR="<EXTERNAL_SSD_ROOT>/.coreai-tmp"`** in `./inkling2-apple`. Verified via live `lsof` (`internal_ssd_leaks = 0`; `100%` of `.odix` & `payload-*.bin` live on `<EXTERNAL_SSD>`).

### 8.5 Live `:8070` `8K → 254.5K` Certification, P0 Ecosystem Hardening & V5.2 `512K` Bottleneck Diagnosis (`E-042c/d`)
- **Full 26.4B Numerical Gate (`E-042c`):** `verify-parity` `arith_en 32/32`, `ru_tech 32/32` (`68.00 tok/s`), `code_swift 31/32`, `plain == dspark` `3/3`, `version=3` Paged-Q8 `F_NOCACHE` snapshot exact (`247 ms`), `12/12` `swift test -j 4` PASS, independent **IEEE-754 FP64 Oracle `3/3` top-1 exact, `KL_fwd = JSD = 0.000000`**.
- **Live `:8070` `8K → 254.5K` Sweep (`E-042d`, `0` crashes, `0` internal SSD leaks):**
  - `8K` (`7,983`): `L=128` prefill `294.3 tok/s`, warm decode `39.61 tok/s`, Paged-APC `401.8 ms`, `2.74 GB`
  - `32K` (`32,029`): needle `482.75 MHz` PASS, Paged-APC `746.5 ms`, `4.07 GB`
  - `64K` (`65,178`): needle `ZEPHYR-9042` PASS (`auto`+`exact`), **`exact 38.37 tok/s`**, Paged-APC **`4.32 ms`** exact / `499.8 ms` +30-tok, `5.31 GB`
  - `128K` (`127,747`): needle `KESTREL-6184` PASS (`auto`+`exact`), **`exact 45.16 tok/s`**, Paged-APC **`4.40 ms`** exact / `581.0 ms` +30-tok, `6.65 GB`
  - **`254.5K` (`254,510`):** **`exact` `TITAN-3519` PASS (`18.77 tok/s`)**, Quest warm **`29.03 tok/s` (`1.55×`)**, deep `220K`-ago needle `482.75 MHz` PASS, Paged-APC **`14.12 ms`** exact / **`1,328.7 ms`** +29-tok, **`Footprint 9,073 MB` (`8.86 GB`)**.
- **Honest Failure-Driven Tuning:** Quest `TopK64/96` at `254.5K` recalled the `TITAN-` prefix and `220K`-ago `482.75 MHz` but flipped 4 random digits (`TITAN-9021`) while `exact` got `TITAN-3519` 100% AND already ran at `38.4–45.2 tok/s` through `128K` → tuned `.auto` (zero re-export via runtime `quest_cfg`) to **100% Exact Dense Q8 through `131,072` (128K)** + **Quest `TopK108` (`~8,128` active tokens) above `128K`**, and raised `L=128` prefill threshold to `>= 512` tokens to preserve `{L=4, L=16}` zero-eviction Copy Lane on short edits (`189.3 tok/s` prefill, `-30%` TTFT).
- **Ecosystem P0 Production Hardening Integrated Day-1 (`inkling_apple_x_intel_48h.md`):** SHA-256 pixel-hash 4-slot multimodal Radix Paged-APC (**`4.31–5.59 ms` Turn-2 VLM TTFT, `0.0 ms` ViT, `113×` speedup**), safe `reasoning_effort: "none" → 0.25 ("low")` clamp when `tools != nil` + 256-tok Soft-Close Thinking Guard, and non-blocking `savePrefixSnapshotAsync`.
- **Single Remaining Bottleneck for `V5.2` (`Specs/INKLING2_V52_512K_FAST_PREFILL_SPEC.md`):** Cold prefill (`143–294 tok/s` on scalar `L=128` with 8 per-stage CPU drains), directly addressable without retraining via **`L=256` + Metal 4 `MPP TensorOps` FlashAttention-2 Q8** (`E-041d`: `1.16×` over `simdgroup`, `185.66 dB`), **`XAttention` (`arXiv:2503.16428`)** antidiagonal $64\times 64$ block-sparse prefill, and **`PolyKV` (`arXiv:2604.24971`)** asymmetric `K=INT8 + V=FWHT-4bit` (tailored to Inkling-2's gamma-free `ValueNorm`) to unlock fast **`512K` (`524,288` tokens)** inside `48 GB` UMA.


---

## 9. Turbo V5.2 (`E-043a..E-043e`): Live `499,522`-Token Pure Apple Core AI, `4.32×` Faster Prefill & Three New `apple9` Silicon Laws

Pushing a 26.4B looped MoE model from `256K` (`V5.0`) to **half a million live tokens (`524,288` cap / `499,522` live certified on `:8070`)** while accelerating cold prefill up to **`5.06×` (`Stage 1`) / `4.32×` (live `:8070` @ 256K)** inside `48 GB` UMA exposed **three additional hardware/math laws** — again by letting IEEE-754 FP64 and real 3.68 GB stage micro-gates ruthlessly falsify plausible hypotheses before full export.

### 9.1 Law #6 — The Rate-Distortion Ceiling of 4-Bit `Value` Quantization (`E-043a`, IEEE-754 FP64)
- **Hypothesis Tested (`PolyKV`, `arXiv:2604.24971`):** Because Inkling-2-Mini enforces gamma-free `ValueNorm` (`||V||_2 = 11.314` exact), applying an orthogonal Hadamard rotation (`FWHT`/`RHT(128)`) should Gaussianize `V` and allow lossless 4-bit `N(0,1)` Lloyd-Max quantization (saving `~2.4 GB` at 512K).
- **Exact FP64 Falsification (Zero Metal Written):** `FWHT`/`RHT(128)` *did* crush real `V` outlier ratio from **`11.13 → 4.69/4.74`** (`H128` ortho error `1.11e-16`), hitting the **exact information-theoretic 4-bit Gaussian Lloyd-Max bound (`V_SNR = 20.37 dB`)**. Propagated through real 8-visit softmax weights, that caps attention output at **`22.97 dB` (`KL_logit = 0.008662` — `53×` worse KL than `Q8_sym` `40.44 dB / KL 0.000162`)**.
- **Design Rule:** Do not sacrifice `17.5 dB` of attention precision to save `2.4 GB` when `Static-8192 Q8_sym` (`9.83 GB`) + `17.0 GiB` AOT mmap + `> 262,144` auto-1-slot `{L=4}` wired guard already sits comfortably at **`27.5 GB` total UMA (`<< 40.96 GB` wired cap)**.
- **Companion Win (`XAttention stride=8` vs `Prefill Block-Quest`):** On 64K real-geometry KV with planted 12-tok + 2-tok pinpoint needles, **`XAttention s8_t95` achieved `73.7%` sparsity + `100.0%/100.0%` needle recall (`+12.6 dB` over `Block-Quest b256` `93.8%/68.8%`)**, justifying a zero-re-export runtime `quest_cfg` toggle (`exact` = 100% Dense; `auto` = Dense up to 32K, `XAttention s=8` above).

### 9.2 Law #7 — `apple9` 128-GPR Register Spill on `MPP layout::linear` vs Zero-Spill `simdgroup_half8x8 -> float8x8` FlashAttention-2 (`E-043b`)
- **Rejected Hypothesis:** While `mpp::tensor_ops::matmul2d` (`WWDC 2026 #330`) beat `simdgroup` by `1.16×` on a standalone GEMM (`E-041d`), inside a fused FlashAttention-2 tile (`BQ=32, D=128`) its `layout::linear` `cooperative_tensor<float>` held **`128` FP32 accumulator registers per thread** — overflowing M3 Max's (`apple9`) `128`-GPR register file and spilling to thread-stack (`52.3 ms` @ 32K = `0.97×` vs scalar!).
- **Zero-Spill Replacement:** Hand-tiled `simdgroup_half8x8 -> simdgroup_float8x8` FlashAttention-2 holding only **`32` GPRs (`o_acc[8]`)**, a compiler-proof **`id_sh` threadgroup row-lookup** (preventing Metal from forcing `simdgroup_matrix` back to stack), pre-transposed `K_sh_T`, and padded `V_sh` — delivering **`68.2–75.6 dB`** Global (`BQ=64`) and **`70.1–70.9 dB`** SWA (`BQ=32`, **`1.31×` across 40 SWA visits**), plus `XAttention stride=8` in **`18.1 KB` TG SRAM** (`max_mid_pages = 512`), cutting real `3.68 GB` `Stage 1` @ 256K from **`458.6 → 90.6 ms` (`5.06×`!)** and sustaining **`95.8 ms` (`334 tok/s` Stage 1)** flat at **`512K`**!

### 9.3 Law #8 — Looped `LoopMessageGate` Weight-Broadcast Amplification & Lossless `NVFP4 HMMA` (`E-043b`)
- **Weight-Broadcast Trap on Looped Transformers:** At `L=256`, scalar per-token `K_MSG_DOWN/UP` re-read `42.5 MB` of BF16 weights `256×` = **`10.9 GB/stage`** of redundant DRAM traffic; switching `LoopMessageGate` to exact FP32 `torch.bmm` (`72.03 dB`) eliminated the amplification and saved **`-8 ms/stage`** immediately.
- **Exact Bit-Width Rule for `HMMA` inside MoE Layers:** `E2M1` (`2` mantissa bits) × `E4M3` (`3` mantissa bits) products fit **mathematically losslessly** inside FP16 (`10` mantissa bits) → **`NVFP4 HMMA` (`L=256`) achieved `182.47 dB, maxAbs = 0.0` at 128 routes/expert!** Conversely, dequantizing `Q8` (`7` mantissa bits + FP16 scale) into FP16 `Bs` for `M32N64` reproduced `E-038b` MoE top-8 router tie-flips (`20.9 dB`) and was rejected in favor of exact FP32 `simdgroup_float8x8` (`K_Q8_MMA_F32_V5_TILED`).

### 9.4 Live `:8070` `499,522`-Token Certification & Honest Host-Pressure Discipline (`E-043c..e`)
- **Full 26.4B Parity (`E-043c`):** `14/14` `swift test -j 4` PASS (including `Static-8192` `pos=500,000` commit + Radix APC), `verify-parity` `plain == spec` `3/3` exact (`prefixCacheExact = true`), independent **IEEE-754 FP64 KL Oracle `3/3` top-1 exact, `KL_fwd = JSD = 0.000000`**.
- **Live `:8070` `8K → 499,522` Tokens (`E-043d`, `0` Crashes, `0` OOM, `0 B` Internal SSD):**
  - Live delta prefill beat V5.0 across every tier: `8K` **`389.6`** (`1.32×`), `32K` **`348.8`** (`2.10×`, `91.7s` vs `192.6s`, `482.75 MHz` PASS), `64K` **`290.7`** (`1.95×`, `ZEPHYR-9042` PASS), `128K` **`182.5`** (`1.72×`, `KESTREL-6184` PASS, `8.54 ms` APC hit, `29.8 tok/s` exact), **`256K` `308.1 tok/s`** (**`4.32×` faster than V5.0 `71.4 tok/s`**, `exact TITAN-3519` PASS @ `12.95 ms` TTFT confirming `XAttention` prefill kept needle KV intact!), and **`500K` (`499,522` live tokens!) `241.5 tok/s`** (**`3.38×` faster at 500K than V5.0 was at 256K!**), passing **`VALKYRIE-8472`** in BOTH `auto` (`XAttention + Quest128`) AND `exact` (`28.59 ms` TTFT, `12.68 tok/s` dense over 500K!) AND recalling **`482.75 MHz` from `> 465,000` tokens earlier** at **`16.0 GB` `phys_footprint` (`peak 17 GB`)**!
- **Mandatory Host-Pressure Telemetry Disclosure:** Inspecting `sysctl vm.swapusage` after noticing low `[short]` speeds (`6.56–20.79 tok/s`) proved the host already had **`15,550.75 / 16,384 MB` (`95%`)** swap occupied by browser/design/IDE processes *before* `:8070` booted (paging `914 MB` idle → `5,348 MB` @ 500K of `IOAccelerator`), and revealed a `~1.2 s` cold `L=4` slot reload on the first decode call after `prefill256`. Recording BOTH the pre-existing host swap state and the post-prefill slot-reload latency preserves scientific reproducibility. Visual 600-DPI synthesis archived at `receipts/phase13_e043_v52_512k_dashboard.png` (`E-043e`).


---

## 10. Turbo V5.3 Max-Silicon (`E-044a..E-044f`): Six Hardware & Runtime Laws of M3 Max (`apple9`) + Core AI 1.0 GA (`3610.5.3`)

Turbo V5.3 (`milestone`) pushed the 26.4B Inkling-2-Mini 100% Pure Apple Core AI stack (0 MLX, 0 Python, Swift `6.4.4`, Metal 4) to **`843.3 tok/s` full-model GPU ceiling (`32K`)**, **`617.8 tok/s` live `:8070` at half a million tokens (`499,707` tokens in `6.58 min` vs `16.8 min` in V5.2)**, **`724.2 tok/s` live @ 8K**, **`1.20 s` USB4 SSD `F_NOCACHE` `128K` project startup (`203×` faster than cold prefill)**, **`0.0 MB` `IOAccelerator` leak across `8K → 500K`**, and **IEEE-754 FP64 `KL_fwd = JSD = 0.000000`**. Along the way, strict pre-code IEEE-754 FP64 oracle co-design (`Fixed-Point`, `MILP`, `Symbolic`) and synchronous silicon falsification uncovered **six publication-grade Apple Silicon engineering laws (`#9–#14`)**.

### 10.1 Law #9 — The True `apple9` HMMA Ceiling (`simdgroup_half8x8 -> float8x8` == `half8x8 -> half8x8` > `MPP`) (`E-044b`)
- **Measured on M3 Max (`40 GPU apple9`, warm `1024 × 6528 × 2304`):**
  - `simdgroup_half8x8 -> simdgroup_float8x8`: **`15.13 TFLOPS` (`2.036 ms`)**
  - `simdgroup_half8x8 -> simdgroup_half8x8`: **`15.18 TFLOPS` (`2.029 ms` — `1.00×` identical!)**
  - `mpp::tensor_ops::matmul2d` (`tilek=64`): **`11.05 TFLOPS` (`2.787 ms` — `1.37×` slower!)**
- **Compiler Boundary:** `CoreAI`'s `MPSRuntime.mm` compiles custom `TorchMetalKernel` MSL shaders under **Metal 4.0**, rejecting Metal 4.1 `MPPTensorOpsMatMul2d.h` additions (`metal_fp8_e4m3_format`, `tensor_plane_scales`, `static_slice`).
- **Rule:** On `apple9`, **never sacrifice FP32 accumulation precision (`simdgroup_float8x8`)** in hopes of `2×` FP16 throughput — `half8x8 -> float8x8` already saturates the exact `15.13 TFLOPS` silicon ceiling while preserving `94.8–99.1 dB` SNR (`0` router flips!).

### 10.2 Law #10 — Real MoE Skew (`8.92×`, `max = 571`) & Dynamic Counting-Sort `BM=32` (`E-044a..c`)
- **Empirical Failure of Uniform-Routing Assumptions:** On 1,024 real Swift code tokens across `Stage 1` (`L6..11`), mean routes/expert is `64.0`, yet the hottest expert receives **`571` tokens (`8.92×` skew)**, silently overflowing fixed `rlist[256]` on **29 experts**! Meanwhile MILP + skew analysis showed `BM=64` wastes `58.2%` of tiles vs **`BM=32` `27.1%`**.
- **Winning Kernels:**
  - **2-Pass Counting-Sort `BM=32` MoE:** zero overflow at any `L`, boosting **`NVFP4 v2` `1.69×/tok` (`14.19 ms @ 1024`, `9.20 TFLOPS` eff / `11.76` raw = `77.3%` peak, `99.06 dB`)** and **`MXFP8 v2` `2.12×/tok` (`15.80 ms`, `98.24 dB`)** after verifying real `L20..23` UE8M0 scales `∈ [113..118]` (`0` bytes `< 113` -> 100% lossless FP16 unpack).
  - **Exact `half(uint8)` Q8 HMMA (`K_Q8_HMMA_EXACT_U8` + Panel-Swizzle `G=8`, Symbolic-proven bijective across all 10 shapes):** **`9.55 TFLOPS` (`94.82 dB`, `0` router flips)**.
  - **1-Pass 2D-Parallel Halo Epilogue:** replaced V5.2's 18-TG sequential epilogue → **`2.546 → 0.690 ms` (`3.69× @ 1024 / 6.22×/tok`, `382.53 dB / maxAbs = 0.0` BIT-EXACT!)**.

### 10.3 Law #11 — Metal `-ffast-math tanh(|x| > 44.3) -> NaN` Hazard (`E-044c`)
- **Real-Activation Bug Caught at Stage-1 Gate:** Synthetic unit tests passed cleanly, yet real 1,024-tok `Stage 0 → Stage 1` activations with `use_msg = 1` produced `NaN` inside custom Metal shaders because CoreAI compiles MSL with `-ffast-math` (`sinh/cosh` overflow in `tanh` at `|x| > 44.3`).
- **Rule:** Always guard transcendental activations inside CoreAI `TorchMetalKernel` shaders with **`metal::precise::tanh(clamp(x, -20.0f, 20.0f))`** and **`metal::precise::exp(clamp(x, -80.0f, 80.0f))`**; verify BOTH `use_msg = 0` and `use_msg = 1` on real stage activations before exporting all 6 bundles.

### 10.4 Law #12 — The 33.5M-Lookup Single-Core Swift `Dictionary` Commit Trap (`E-044d`)
- **Amdahl's Law Outside the GPU:** After isolated 6-bundle GPU profiling proved **`843.3 tok/s` (`1,214.3 ms / 1024 tok`)**, live `:8070` initially topped out at `492.5 tok/s` (`~2,080 ms / 1024 tok`). Profiling `commitAllPagedBanks` revealed **`openMinF32[pp]![hOff + d]`** inside the innermost `d = 0..<128` loop was executing **`33.5M` single-core Swift `Dictionary` hash lookups per chunk (`~600 ms/chunk` pure CPU waste!)**.
- **Fix:** Rewrote `PagedGlobalKVPool.commitTokens` to page-outer / head-middle / token-inner raw-pointer loops + **8-core `DispatchQueue.concurrentPerform`** across the 8 independent stage banks → unlocked **`525.9–724.2 tok/s` live end-to-end (`617.8 tok/s @ 500K`)**!

### 10.5 Law #13 — `CoreAI.framework 3610.5.3` Per-`ComputeStream` `+4.94 GB` `IOAccelerator` Leak & Locked 2-Slot `{4, 1024}` Co-Residency (`E-044e`)
- **The Biggest Systems Discovery of the Entire Project:**
  1. In Run 1 (`E-044e`), `IOAccelerator (graphics)` jumped **`5.94 → 10.24 → 15.36 → 20.48 GB`** (`+4.94 GB` per request, 4 exact duplicate sets of `{1641, 1209, 558, 549} MB`!), filling swap to `35 GB` and collapsing `128K` to `135.1 tok/s`. Retroactive audit of `E-043d` showed **V5.2 had the exact same silent leak at `+943 MB/tier` (`1.31 → 6.24 GB`)!**
  2. Root cause: `CoreAI`/`MPSGraph` binds a permanent `~4.94 GB` `IOAccelerator` workspace to each `MTLCommandQueue`/`ComputeStream`; recreating `commandQueue`/`stream` on repeated stage evictions leaked `+4.94 GB` every time! Conversely, Run 2 proved keeping 3 slots `{4, 16, 1024}` (or evicting `16` *without* refreshing `stream`) immediately hit `kIOGPUCommandBufferCallbackErrorOutOfMemory`.
  3. **Exact Zero-Leak Solution:** Perform **at most ONE** `[4, 16] → [4, 1024]` transition (refreshing `commandQueue`/`stream` ONCE to release `L=16`), permanently lock the 2-slot `{4, 1024}` pair (finishing tails with `L=4`, never loading `256` or `16` again), and insert ONE mid-chunk safety drain at `pass == 1` (halving peak in-flight `IOSurface` from `~10 GB` to `~5 GB`).
  4. **Silicon Proof (`E-044e` Run 3):** `IOAccelerator (graphics)` measured **`5,858 MB` (`1,270` regions) DEAD FLAT (`0.0 MB` delta!)** across `8K → 32K → 64K → 128K → 256K → 500K`, holding total `phys_footprint` to **`17.0 GB` (`peak 21 GB`) at half a million live tokens (`499,707`)** with **`0` OOM, `0` reload stalls, and `617.8 tok/s` live @ `500K`!**

### 10.6 Law #14 — Darwin 2 GiB (`INT32_MAX`) POSIX `read()`/`write()` Limit & Sub-2-Second USB4 SSD Project KV Snapshots (`E-044e`)
- **Hidden macOS Trap:** A `128K` Q8 Paged KV snapshot (`8` global stages + `SWA` + `ShortConv` + `DSpark`) is **`2,485.56 MB` (`2.43 GiB`)**, and `256K` is **`4,798.18 MB` (`4.69 GiB`)** — both exceed Darwin's `INT32_MAX` (`2 GiB`) single-syscall `read()`/`write()` cap (`EINVAL` / `"Short read"`).
- **Zero-Double-Copy Solution:** Chunking `Darwin.read`/`write` into **`64 MiB` `F_NOCACHE` blocks**, streaming each tensor entry directly into its own `Data` (eliminating `2×` RAM spike), and aligning snapshot capture to the clean prompt-boundary APC checkpoint (`tokens.count == position`, `dsparkPosition == position - 1`) achieved:
  - **`128K` (`2.49 GB`):** `save 825.9 ms` (`3.01 GB/s`), **`load 1,196.1 ms` (`1.20 s`, `wall 1.44 s`, `203×` faster than `243 s` cold prefill!), post-load `apc = 127,810/127,810`, `ttft = 29.59 ms`, `KESTREL-6184` PASS!**
  - **`256K` (`4.80 GB`):** `save 1,911.8 ms` (`2.51 GB/s`), **`load 2,756.3 ms` (`2.76 s`, `308×` faster!), post-load `apc = 255,611/255,611`, `ttft = 67.82 ms`!**
- **Visual Publication Synthesis:** 600-DPI 4-panel IEEE-754 FP64 oracle dashboard archived at `receipts/phase14_e044_v53_max_silicon_dashboard.png` (`E-044f`).


---

## 11. Turbo V5.4 (`E-045a..E-045d`): Laws #15–#16 & The Multi-Generation Heterogeneous Placement Invariance Theorem (`M2 → M5 → Ultra`)

After pushing Turbo V5.3 to `617.8 tok/s` live at `500K` tokens, we asked the decisive architectural question for Apple Silicon LLM systems: **did we leave any performance on the table on M3 Max's remaining silicon engines (`ANE`, `AMX`, `P-CPU`, `MTLIO-DMA`), and how does optimal placement change on `M2`, `M4 (+SME)`, `M5 (+apple10 NAX, +SME2)`, and `M3 Ultra`?** Formulating a global Mixed-Integer Linear Program (`0.00%` duality gap MILP) and falsifying both remaining reserves directly on live M3 Max silicon yielded **two new Apple Silicon systems laws (`#15–#16`)** and a **Multi-Generation Placement Invariance Theorem**.

### 11.1 Law #15 — The Sparse-Paged Virtual `MTLBuffer` Residency Wall (`E-045b`: Why 8P-CPU Beats Metal 4 GPU by `59.0×` on `512K` KV Commits!)
- **Plausible Hypothesis Tested (Reserve #4):** Moving `1,024`-token KV-Q8 quantization + Quest INT8 min/max + SWA wraparound + ShortConv copy from 8-core CPU (`12.25 ms`) to a custom Metal 4 compute pipeline (`MetalPagedKVCommitPipeline`) and moving `DSpark ingest_1024` (`23.30 ms`) onto `ComputeStream.encode` should eliminate CPU overhead and save `~30 ms/chunk`.
- **Synchronous Silicon Falsification (`receipts/phase14_e045b_reserve4_ab.json`, `17/17` unit tests PASS, `QUASAR-4418` exact):**
  1. **1 `MTLCommandBuffer` across all 8 banks:** each `Static-8192` (`512K`) `kvGlobQ8` buffer is **`1.00 GiB` virtual** (`8 × 1.00 GiB = 8.00 GiB`). Metal's `IOGPU` driver attempts to wire **every byte of every bound `MTLBuffer`** simultaneously even when the kernel touches only `16` pages (`2 MB/bank` = `16 MB` total) → **instant `Code=8 kIOGPUCommandBufferCallbackErrorOutOfMemory`!**
  2. **1 `MTLCommandBuffer` per bank (`8` serial CBs, `1.1 GiB` peak each):** zero OOM and `100%` exact answers, **BUT `med_commit` exploded from `12.25 ms → 722.45 ms` (`59.0×` SLOWER!)**, `pack_4taps` regressed `1.91 → 5.90 ms`, `DSpark (ComputeStream.encode + GPU commit)` regressed `23.30 → 83.50 ms` (`3.6×` slower), `gpu_sum` regressed `1,764 → 2,125 ms` (TLB/residency thrashing), and total `L=1024` chunk time regressed **`1,809.85 → 2,970.68 ms` (`1.64×` slower!)**.
  3. **Mechanism:** On Apple Silicon UMA, **ARM64 CPU demand-paging** operates at `16 KB` page granularity (faulting only the `16 MB` actually written in `12.25 ms`), whereas **Metal `IOGPU`** wires/unwires the **entire virtual `MTLBuffer` (`1.00 GiB`)** per command buffer submit!
  4. **Corollary Confirming Law #13:** `FAST_TAIL_16=1` (swapping `L=4 ↔ L=16` while keeping `L=1024` pinned without recreating `ComputeStream`) and `MID_DRAIN=0` BOTH threw HTTP 500 `Code=8 OOM`, proving `CoreAI 3610.5.3` retains evicted `L=4` `IOAccelerator` workspace inside the live `ComputeStream`.

### 11.2 Law #16 — Hardware `MTLIOCommandQueue` DMA Unmasks True Apple NVMe Bandwidth & Saves `2.56 GB` RAM (`E-045c`)
- **Controlled 4-Way Silicon A/B (`receipts/phase14_e045c_reserve5_mtlio_ab.json`, real `128K` = `127,970` tokens = `2,487.79 MiB / 2.61 GB`, `F_NOCACHE` cold-copy staging to internal NVMe immediately deleted in `finally:`, `4/4` `KESTREL-6184` exact PASS):**
  - **External USB4 SSD:** `POSIX F_NOCACHE` = `807.9 ms` I/O / **`1,201.66 ms` wall** (`3.23 GB/s`, `Malloc Large 2,607 MB`, `phys_footprint 11.24 GB`) → **`MTLIOCommandQueue` DMA = `787.2 ms` I/O / `812.29 ms` wall (`0.81 s`, `1.48×` faster wall, `3.31 GB/s`, `4.74 ms` APC TTFT, `Malloc Large 290 MB` [`-2,317 MB` = `9.0×`!], `phys_footprint 8.68 GB` [`-2.56 GB`!])**.
  - **Internal MacBook Pro NVMe (True Cold Flash):** `POSIX F_NOCACHE` = `638.6 ms` I/O / **`1,158.82 ms` wall** (`4.08 GB/s`, `Malloc Large 2,610 MB`, `11.24 GB`) → **`MTLIOCommandQueue` DMA = `437.4 ms` I/O / `469.64 ms` wall (`0.47 s`, `2.47×` faster wall, `5.96 GB/s`, `875×` faster than `410.7 s` cold prefill, `4.88 ms` APC TTFT, `Malloc Large 290 MB`, `8.68 GB`!)**.
- **Systems Insight:** Under POSIX `F_NOCACHE`, **`~394–520 ms`** of CPU temporary `Data` allocation, `memcpy`, and deallocation completely hid Internal NVMe's `2×` hardware bandwidth lead over USB4 (`1,158.8` vs `1,201.7 ms` = `1.04×`). Switching to concurrent `.high` **`MTLIOCommandQueue` Direct-to-`MTLBuffer` DMA** eliminated `2.32 GB` of heap copies (`9.0×` lower `Malloc Large`, `-2.56 GB` peak RAM) and unmasked the true **`1.73×`** Internal NVMe vs USB4 DMA gap (`0.47 s` vs `0.81 s`).

### 11.3 Theorem — Multi-Generation Apple Silicon Heterogeneous Placement Invariance (`E-045d`, MILP solver, `0.00%` Gap)
- Anchoring all 12 pipeline operation classes to measured M3 Max silicon (`E-012..E-045c`, including Law #15's `IOGPU` wiring wall, Law #16's `MTLIO DMA`, `214.3 µs` sync tax, `32 MB` ANE SRAM, and `-15.5%` ANE UMA theft) and solving exact MILPs across **`M2 Max`, `M3 Max★ [Measured Anchor]`, `M4 Max (+SME, 38T ANE)`, `M5 Max (+apple10 NAX, +SME2)`, and `M3 Ultra (80c)`** proves **100% Partition Invariance across all 5 generations (`exitflag = 1`, `0.00%` gap):**
  1. **`GPU`:** ALL 48 LLM visits (`Embed`, `QKVRO`, `MoE`, `Flash2/XAttn`, `Epilogues`) + `DSpark` (`1.43×–4.38×` on M3 Max★, widening to **`2.5×–6.7×`** on `M5 Max + apple10 NAX`!).
  2. **`ANE`:** Standalone Pre-LLM Dense Vision ViT `318M` (`7.03×` on M3 Max★; `4.8×–11.0×` across `M2–M5`).
  3. **`AMX / SME`:** Pre-LLM Vision Patch Stem (`4.00×` on M3 Max★; `3.3×–5.8×` across `M2–M5`).
  4. **`P-CPU (ARM64 MMU)`:** Sparse-Paged `512K` KV-Q8 + Quest Commit (`59.0×` vs GPU / `3.67×` vs AMX on M3 Max★) + 4-Tap Pack (`1.68×`) + `HybridSparkNGram` (`0.001 ms`).
  5. **`MTLIOCommandQueue` DMA:** Multi-GB `128K/256K` Project KV Snapshot Loading (`1.48×` USB4 / `2.47×` Internal NVMe, `-2.56 GB` RAM).
- **600-DPI Visual Synthesis:** `receipts/phase14_e045d_multigen_theorem_dashboard.png` (`E-045d`, visually verified, zero overlap).


---

## 12. Turbo V4.5 / V5.5 (`E-046a..E-046f`): `DFlash 2` Block-Diffusion Drafter & Laws #17–#18 (`IOGPU dynamic_lwm` & Sparse-MoE Coupon-Collector Depth)

### 12.1 `DFlash 2` Native Core AI Numerical Laws (`E-046b..d`)
- **BF16→FP16 Dynamic-Range Cliff:** `incoai/Inkling-2-Mini-DFlash2` (`494.98M`, 5 non-causal `SWA-2048` Qwen3 layers, `40 MB` ring, `0 B` global KV pool) overflows FP16 at `Layer 1 down_proj` (`91,504.6 > 65,504`, residual up to `2.65×10⁶`). Keeping `o_proj`/`down_proj` outputs and residual/`_dyn_conv_k2_f32` in FP32 while using zero-spill `simdgroup_half8x8` HMMA `M=8` + fused `K_DF2_QKV_NORM_ROPE` + zero-barrier `K_DFLASH2_SWA2048_ATTN` (`4.6×` faster) + 1-TG `K_DF2_CAND_SEL7` achieved **`7/7` exact parity** and **`5.100 tok/step` (`b=7`) / `3.342 tok/step` (`b=3`)** across 4 real Inkling-2-Mini trajectories in `869.71 MB` Q4 (`>= 100%` of FP16 acceptance!).
- **Mandatory `embed_norm` Input Law:** Feeding raw `embed_tokens` to `DFlash 2` collapses acceptance to `1.000 tok/step` (`0.0%` accepted); applying target `embed_norm(embed_tokens)` to BOTH the anchor token and mask token `200056` restores full `4.83–7.00 tok/step`.

### 12.2 Law #17 — `IOGPU dynamic_lwm` Per-Step Wiring Wall (`+37.7 ms / GiB`) & `prefill1024` `IOAccelerator` Tax (`E-046f`)
- **Controlled 5-Point Regression on Identical M3 Max Host (`28 GB` free pages, `9.7 GB` residual host swap, `debug.iogpu.dynamic_lwm = 1`, `iogpu.wired_limit_mb = 40960`):**
  - `V4` (`0.25 GiB` KV, `936 MB` `IOAccel`): **`63.9–72.9 tok/s`**, `verify4 = 37.8 ms`, `DSpark = 7.95 ms` (`+0 ms`).
  - `V5.5 DSpark` (`+1.00 GiB` `Static-8192` KV): `46.48 ms` (**`+38.5 ms = 1 × 38.5 ms`**).
  - `V5.0` (`4.50 GiB` `Static-4096` KV, `717 MB` `IOAccel`): `143.9 ms` (`17.38 tok/s`).
  - `V5.2` (`9.00 GiB` `Static-8192` KV, `1,318 MB` `IOAccel`): `309.0 ms` (`8.07 tok/s`).
  - `V5.5 verify4` (`8.00 GiB` `Static-8192` KV + `5,868 MB` `prefill1024` `IOAccel` bloat, `5,589 MB` swapped!): **`339.1 ms` (`37.8 + 8 × 37.7 ms`, `7.60 tok/s`!)**.
- **Mechanism:** Under active host swap, macOS 27.3 `debug.iogpu.dynamic_lwm` shrinks `IOGPU`'s auto-keep-resident budget to `~20 GiB`. Every `1.00 GiB` `Static-8192` virtual KV buffer above `~20 GiB` is unwired after each step and re-wired on the next `IOGPUCommandQueueSubmitCommandBuffers` call at **`~37.7 ms / GiB`**, AND bundling `prefill1024` inside `.h15c.aimodelc` inflates baseline `IOAccelerator` from `936 MB` → `5,868 MB` (`+4.55 GiB`) even during short decode. Conversely, pinning `Static-8192` in `MTLResidencySet` alongside 2 stage slots exceeds the `40 GiB` hard limit (`Code=8 OOM`), while isolated `DSpark 1 GiB` under the watermark runs `mmap + MTLResidencySet = 5.18 ms` (`< native 6.27 ms` with `0 B` dirty untouched pages!).
- **Architectural Prescription:** Keep interactive short/medium context (`<= 8K–32K`) on small-KV/small-workspace budgets (`<= 0.50 GiB` KV, `<= 1.3 GiB` `IOAccel` → `V4.5` today at `1.39 GB` RAM; future `V5.6` 2-tier `Static-512` fast + lazy `Static-8192` deep), and reserve `V5.3/V5.5` (`L=1024`, `Static-8192`) for `32K–512K` deep-context & `0.47 s` `MTLIO DMA` snapshot workloads.

### 12.3 Law #18 — Sparse-MoE Coupon-Collector Speculative Depth Law (`E-046f`)
- For Inkling-2-Mini's 128-expert top-8 MoE, the expected unique active experts per layer at verify batch size $L$ follows the coupon-collector curve $E[U(L)] = 128\left(1 - (120/128)^L\right)$:
  - $L=1$: `8.0` experts (`1.00×`) · $L=4$: **`29.1`** experts (`3.64×`, `~45 ms/rd`) · $L=8$: **`51.6`** experts (`6.45×`, **`1.77×`** heavier than $L=4$, `~66–100 ms/rd`).
- **Live Warm `:8070` Proof (`receipts/phase15_e046f_live_warm_dflash2_vs_dspark.json`):** Because `DFlash 2` at `b=3 (L=4)` already captures `2.12–3.47 tok/step` while `b=7 (L=8)` lifts acceptance by only `1.01×–1.49×` (`< 1.77×` MoE fanout cost!), **`DFlash 2 b=3 (L=4)`** strictly beats `DSpark b=3` on **4/4 fresh workloads** (`math 62.05 [+14.6%]`, `swift 56.24 [+11.3%]`, `json 76.78 [+4.3%]`, **`ru 43.74 [+41.9%]`**) at `-83..325 MB` lower RAM (`1.39–1.71 GB`), while single-slot **`DFlash 2 b=7 (L=8)`** peaks on highly structured outputs (**`85.43 tok/s` JSON**, **`69.05 tok/s` APC T2**) and **`HybridNGram b=15 (L=16)`** hits **`155.53–182.76 tok/s`** on code-edit copy bursts!


---

## 13. Full 6-Module Audit & Turbo `V4.6` (`E-047a..E-047h`): Laws `#19–#22`

Auditing all 6 modules of the Inkling-2-Mini Apple Silicon stack (`Embed`, `Stage 0..3`, `DFlash 2`, `Vision ANE`, `KV Residency`, `Swift Host`) with offline FP64 analytical methods (IIS feasibility audit, LP sensitivity analysis, normality test, response-surface DOE, fixed-point FP64 simulation, HOSVD tensor rank analysis, logistic regression) and 10 silicon hypotheses (`H1..H10`) uncovered **four new Apple Silicon / `CoreAI.framework 3610.5.3` laws (`#19–#22`)** and yielded `+10%..+31%` live speedup on `:8070` (`Docs/INKLING2_FULL_MODULE_OPTIMIZATION_AUDIT_E047.md`, `receipts/phase16_e047_full_module_audit_dashboard.png`).

### 13.1 Law #19 — CoreAI MPSGraph Custom-Kernel Dispatch Floor & M3 Max `48 MB` L2 Implicit MoE Dedup (`E-047d`, `E-047g`)
- **(a) Dispatch Floor (`H5c` REJECTED):** Splitting L2-resident `LoopMessageGate` (`28.3 MB < 48 MB` L2) into 2 coalesced passes (`24 → 36` kernels) increased TG occupancy `12 → 1,728` TGs yet slowed execution (`L=4`: `1.173 → 1.212 ms = 0.97×`; `L=8`: `1.082 → 1.178 ms = 0.92×`, `109–112 dB`). In `CoreAI`/`MPSGraph`, small L2-resident ops sit on a **`~45 µs/kernel` dispatch floor** — NEVER increase kernel count for `< 48 MB` ops; fuse instead (as proven by `H5a` `6×` QKV fusion `-6.5%` bit-exact and `H2c` `DFlash 2` conv+QKV fusion `-14.6%` p50!).
- **(b) L2 Implicit MoE Dedup (`H1`):** Real 256-token MoE traces exhibit Zipf $\alpha = 0.65\text{–}1.03$, **`4.5×–5.8×` Markov consecutive-token retention**, and heavy-tailed deep-layer routing (Shapiro-Wilk normality test rejects normality at `L17 p=0.0218` and `L23 p=0.00089, W=0.9259`), cutting real `L=4` unique experts to `21.66/32` (`-32.3%` vs `29.12` uniform). Isolated `L6_NVFP4` `V44_GRP16` sped up `-31.3%` p10 / `-50.2%` p50 (`300 dB / 0.0`), yet live end-to-end 1-slot `V4.6` vs `V4.5` differed by only `-0.3 ms/rd` (`41.78 vs 41.85 ms`) because M3 Max's **`48 MB` L2 cache** already implicitly deduplicates `L=4` active expert footprints (`~28.8 MB` DOWN / `~57.4 MB` GU). Explicit `V44_GRP16` deduplication becomes mandatory at `L >= 8` (`>> 48 MB` L2).

### 13.2 Law #20 — Parameter-Free Chain-Rule Speculative Confidence (`E-047d`)
- Across 50 real 4-domain `DFlash 2` rounds, the single parameter-free chain-rule scalar `conf = Π_{p=0..3} P_1(p)` (computed in `0.000 ms` inside `K_DF2_CAND_SEL7_CONF`) predicts `acc >= 4` with **`AUC = 0.8851`** (`r = +0.7658`), outperforming 4-feature logistic regression LOOCV (`AUC = 0.8489`) and projecting `107.03 tok/s` (`99.64%` of the `107.42 tok/s` Oracle ceiling) in any zero-slot-tax engine.

### 13.3 Law #21 — macOS 27.3b2 CoreAI AOT Target-Version Law (`E-047g`)
- Compiling `.aimodel` bundles on macOS 27.3b2 (`CoreAI.framework 3610.5.3` / `coreai-build 3610.5.1`) with `--min-deployment-version 27.0` omits **`+33.7 MB/stage`** of native `h15c` AOT GPU binaries, triggering 16–21 s runtime re-specialization on every launch, spurious `ANECCompile() FAILED` console errors, and broken `L=1` fallback. Compiling with **`--min-deployment-version 27.3`** eliminates all three symptoms cleanly (`verify-parity` `32/32` exact, `0` ANE errors).

### 13.4 Law #22 — CoreAI `3610.5.3` Single-Slot GPU Weight Residency Wall (`E-047g2`)
- **Controlled 6-Profile Live `:8070` Proof (`receipts/phase16_e047g_live_v46_vs_v45_bakeoff.json`):** Each co-resident multi-entrypoint `InferenceFunction` (`verify4`, `verify8`, `verify16`) in `CoreAI 3610.5.3` maintains its own independent **`~17 GB`** GPU weight mapping.
  - **1 active slot (`{4}`, `~17 GB < 20 GB` `dynamic_lwm`):** `41.78 ms/rd` → **`math 80.97`, `swift 61.73`, `json 89.01`, `ru 51.45`, `code_edit 103.79`, `apc_turn2 72.36 tok/s`** at **`1.28–1.38 GB` RAM** (`5/5` char-exact parity!).
  - **1 active slot (`{8}`, `b=7`):** `59.0 ms/rd` → **`json 94.57`, `code_edit 128.52`, `apc_turn2 84.54 tok/s`** (`1.32–1.46 GB`).
  - **2 co-resident slots (`{4, 16}`, `~34 GB > 20 GB` `dynamic_lwm`):** idle 2nd slot imposes **`+16 ms/rd`** (`math 58.51 tok/s`, `apc_turn2 39.60 tok/s`).
  - **2 co-resident alternating slots (`{4, 8}`, Law #20):** alternating slots impose **`+41 ms/rd`** (`math 47.74 tok/s`, RAM grows `1.42 → 1.93 GB`), blocking multi-slot adaptive depth (`H7`) on `CoreAI 3610.5.3` until Apple shares weight residency across entrypoints.
- **Systems Prescription:** Always run interactive low-latency CoreAI models in **strict single-slot mode** (`warmSecondary = nil`, `warmL1 = false`, single active verify entrypoint matching workload), pairing with **`O(1)` UTF-8 streaming** (`H8`, `64.2×`) and **`O(1)` 54-bit `512K` NGram indexing** (`H9`, `4.38 µs` @ 100K) and **`Static-512` (`32K`) fast KV** (`H4`, `9.8×` less RAM) for future `V5.6`.

---

## 14. Phase 17–20 Laws (`#23–#26`: Dynamic Top-P, Double-Window SWA, `768K` `L×G` Quest KV8, & Irreducibility of Loop Pass 3)

### Law #23 — Dynamic Top-P MoE × `DFlash 2` Tree Speculative Synergy (`E-048e`, `E-049`)
- **Empirical Finding:** Pruning low-probability tail experts per token inside a single-simdgroup Metal router (`inkling2_expert_routing_dyn_topp`, `k ∈ [minK, 8]`, emitting sentinel `E = Experts` for zero-read cycle-1 exit in `gather_nvfp4`/`gather_mxfp8`) preserves `k = 7..8` on hard tokens while pruning easy tokens to `k = 2..4`. Combined with branched speculative verification trees (`W=6`), `dynP85_min4` strictly Pareto-dominates static `top-6` on **both** speed (`82.4–95.4 tok/s`) and quality (`95.3%` Top-1, `KL = 0.113`).
- **Architectural Boundary:** Dynamic Top-P belongs strictly in route-dispatched `SwiftRuntime` (`if (expert >= Experts) return;`), NOT expert-dispatched `CoreAI V4.6` (`grid.y = 128`, `E-049d` rejected: only `-1.1..2.4 ms` saved while breaking `L=32` prefill tap parity).

### Law #24 — Double-Window Linear SWA-2048 & `12 KB` Verify-Handle Buffer Donation (`E-051`)
- **Empirical Finding:** Above `offset = 1,024` (every real multi-tool coding agent prompt), ring-buffer slicing in `MLX` copied all `40` SWA-1024 layers 3× per verify round (`1.68 GB/step`), collapsing M3 Max GPU utilization from `99.8% (1,379 MHz)` to `52.5% (727 MHz, 27–36 tok/s)`.
- **Systems Prescription:** Use a linear Double-Window buffer (`cap = 2048`, compacting once per `1,024` tokens) with zero-copy strided views and tiny `12 KB` verify-row handles so branched tree compaction never creates a second reference to the main KV tensor (`refcount == 1` → 100% in-place Metal buffer donation; `1.68 GB/step → 0.98 MB/step`, **`1,700×` less traffic**).

### Law #25 — `10.1 KB`-SRAM `L×G`-Fused Direct-`KV8` + Quest `O(S)` Scaling (`128K–768K`, `E-053/054/056`)
- **Empirical Finding:** Naive `KV8` verify suffers two compounding cliffs: (a) launching `L` separate threadgroups per `kv_head` reads `KV8` `6×` redundantly, while caching `R=1024` relative bias across `L×G` overflows Apple Silicon's `32 KB` threadgroup SRAM (`36.9 KB`); (b) dense FlashAttention prefill scales `O(S²)` (`320 tok/s` @ 128K → `> 2 hours` @ 768K).
- **Systems Prescription:** Use `NSG = L` cooperative `TK=32` `KV8` SRAM tiling (`8.6 KB`) + on-the-fly `DR=16` relative bias (`1.5 KB` `rq_sh` SRAM -> **`10.1 KB` total**, skipping bias on `99.5%` of keys with `d >= 1024`) + 8-page/TG `questScore` (`0.32 ms/layer`) + `16`-query (8 body + 8 dense tail) Quest Block-Sparse prefill. Unlocks **`656 → 655 → 652 tok/s` flat `O(S)` prefill** and **`50.2 → 47.2 → 52.5 tok/s` decode** across **`128K → 512K → 768K`** with **`100%` middle needle recall** and **`Swapped: 0 B`** (`22 / 28 / 33 GB`), plus **`3.08 s` (`3.11 GB/s`)** instant-resume from persisted `KV8 + Quest` SSD snapshots! Similarly, staging `h[0..<M, k0..<k0+256]` in `6 KB` SRAM inside `q8HeadFP32Logits` eliminates `94+` register/thread spilling (`3.71 → 2.59 ms`, `1.43×`, `E-056`).

### Law #26 — Irreducibility of Loop Pass 3 Even Under Per-Token Confidence Gating (`E-048b`, `E-055b`)
- **Empirical Finding:** Static 2-pass looping on `Inkling-2-Mini` destroys generation (`KL = 0.9557`, `65.62%` Top-1). Probing **per-token confidence-gated** Pass-2 early exit (`LoopCD`) with isolated 6-layer tail caches across `240` real tokens (Math, Swift 6, Russian Prose) proved that even at `p2_max >= 0.99`, **only `10.0%` of tokens qualify** (`< 2.5%` gross speedup) yet **still disagree with Pass 3 on `4.2%` of tokens (`KL = 0.1752`)** (`p2_max >= 0.95`: `22.1%` tok, `5.7%` disagreement, `KL = 0.4539`).
- **Systems Prescription:** Pass 3 is mathematically baked into Inkling-2-Mini's representation. Reject both static and confidence-gated Pass-2 early exit; with M3 Max MoE bandwidth (`32.8 ms = 81%`) now saturated at `361–376 GB/s` (`E-055a`), the only remaining >15% decode lever on M3 Max is raising speculative acceptance (`acc: 2.0 → 3.5–4.5`) via self-distilled `DFlash 2`.

---

## 15. Phase 21–22 Addendum (`Law #27`: Zero-RoPE Virtual-Quest Cure for Law #17 & Pure Core AI `V4.9 Tree-W6`)

### Law #27 — Zero-RoPE Virtual-Quest Cure for Core AI `IOGPU dynamic_lwm` (`E-059`, `E-061`)
- **Empirical Finding:** Because `Inkling-2-Mini` uses Zero-RoPE and clipped `R=1024` relative bias, any global KV token older than `1,024` positions receives zero position-dependent bias. Storing `32K–512K` global KV outside Core AI in demand-paged CPU `Q8_sym g=32` (`44.3 dB` SNR, `0 B` `IOAccelerator`), projecting exact per-layer queries from existing `tap_5 / tap_before_l11 / tap_before_l17 / tap_48` outputs (`27.1 MB` `quest_qproj_q8.bin`), and packing `[4 sink pages | top-180 per-head Quest pages | exact >=1,536-tok tail]` into an unmodified `0.50 GiB` `16K` Core AI `kvGlob` buffer with SWA-1024-aligned `effectivePos = 13312 + (total & 1023)` incurs **`0.0e+00` relative-bias error** and **`0.0 ms` Law #17 wiring tax**.

---

## 16. Phase 24 Addendum (`Law #28`: Core AI `3610.5.4` `MPSGraphDelegate` `MTLTensor` CPU-Encode Wall, 40-Core Occupancy Trap & Zero-Reexport Overlap)

### Law #28 — `CoreAI 3610.5.4` `MPSGraphDelegate` `MTLTensor` CPU-Encode Wall & 40-Core Occupancy Trap (`E-063a..e`)
- **Empirical Finding (`xctrace Time Profiler` + `OSSignposter` + `INKLING2_PROFILE_ENCODE=1`, `165` live `V4.9 Tree-W6` rounds on `macOS 27.3 Beta 3 / 26C5056a`):**
  1. **Per-Round Wall-Clock Breakdown (`OSSignposter` `.pointsOfInterest`):** `V49.Verify = 54.71 ms` (`86.3%`, min `47.85`), `V49.Draft = 8.39 ms` (`13.2%`), `V49.Commit = 0.256 ms` (`0.4%`), `V49.Argmax = 0.056 ms` (`0.09%`).
  2. **CPU Encode vs GPU Wait (`INKLING2_PROFILE_ENCODE=1`):** `V49.Verify` burns **`33.5 ms` (`67%`) on CPU encoding** + `16.5 ms` GPU wait (`50.0 ms` total), and `V49.Draft` (`DFlash 2`) burns **`3.0 ms` exposed CPU encoding** + `6.1 ms` GPU wait (`9.1 ms`).
  3. **Exact Hot Stack (`Time Profiler`, `10.32 s` CPU / `10.46 s` wall):** `MPSGraphDelegateKernel._coreAI_inferValue` → `GPURegionRuntime::encodeOp` → `CustomMetalKernelOpHandler::encodeOp` → `createTensorFromNDArray` → `-[AGXG15XFamilyBuffer newTensorWithDescriptor:offset:error:]` → `-[IOGPUMetalTensor initWithBuffer:...]` → `objc_storeWeak` executed across **`~920` `metal4_kernel` + `~4,500` MLIR ops/round** (`Stage 1` alone has `5,835` ops across 4 entrypoints).
  4. **Pipeline Overlap Geometry:** Asynchronous stage chaining on one `ComputeStream` hides `Stages 1..3` CPU encode behind prior-stage GPU execution, leaving `~4.2 ms` (`Stage 0`) + `3.0 ms` (`DFlash 2`) ≈ **`~7 ms/round` exposed on the critical path** — while the fixed `~4.2 ms/stage` CPU-encode floor puts a hard cap on GPU kernel speedups inside Core AI.
- **Two Clean Stage-1 Silicon Falsifications (`E-063c`, `E-063d`):**
  - **`E-063c` (`REJECTED` — 40-Core Occupancy Trap):** Super-fusing `Stage 1` (`1-Pass SWA` `144` TGs vs `SPLIT4` `576` TGs + 6-TG `Router GEMV` + fused `QKV+Sinks`) cut total ops `5.2×` (`5,835 → 1,118`), yet **slowed `Stage 1` `8.470 → 9.324 ms` (`0.908×`, `SNR 25.33 dB`)** because starving 40 GPU cores of threadgroups hurts more than removing MLIR ops while `106` custom kernels still allocate `MTLTensor` wrappers.
  - **`E-063d` (`REJECTED` for 18.6 GB re-export — CPU-Encode Floor Proof):** Clean isolated `K_ROUTER_TOP8_DYNP` on real `V4.9 Embed + Stage 0` activations proved `dyn_p=1.00` bit-exact (`max_abs = 0.0`, `SNR = 359.05 dB`, `cos = 1.0`), yet `dyn_p=0.85` gained only **`+8.4%` (`6.967 → 6.430 ms`, `SNR 19.0 dB`)** — capped by `Law #28`'s `~4.2 ms/stage` CPU floor (vs `+16%` in `SwiftRuntime`).
- **Systems Prescription & Tooling Workaround (`E-063a`, `E-063e`):**
  - **Zero-Reexport Host/GPU Overlap (`E-063e`):** Overlapping `commitAllExtBanksTree` (48-layer KV/ShortConv + `Virtual-Quest Q8` commits) behind `proposeDFlash2Tree6` GPU execution via `whileGPU` + `deferredTreeCommit` hides `100%` of `commit_ms` inside `draft_ms` (`64/64` exact greedy, `21/21` `swift test` PASS, `2.44 GB` dirty `phys_footprint`).
  - **Beta 3 Profiler Workaround:** On `macOS 27.3 Beta 3 (26C5056a)` + `Xcode 27.3b2`, `xcrun xctrace record --template "Core AI"` hangs indefinitely (even on `/bin/sleep 1`); profile with `--template "Time Profiler"` + `OSSignposter` (`.pointsOfInterest`) + `xcrun xctrace show --format markdown`.
  - **Upstream Runtime Fix Opportunity:** Caching `MTLTensor` descriptors per static shape/buffer inside `CustomMetalKernelOpHandler` in `CoreAI.framework` would eliminate `~33.5 ms` of CPU encode work (`~7+ ms` exposed wall-clock) per round across every custom-kernel Core AI LLM.
- **Measured Result (`E-059` & `E-061`):** `IOAccelerator` dirty stays flat at `2,042–2,045 MB` (`0 MB` GPU growth) across `44K` (`3.53 GB` RAM), `128K` (`5.35 GB` RAM, `4.1×` less dirty RAM than `SwiftRuntime`), and `256K` (`8.12 GB` RAM) with `100%` verbatim needle recall (`"PASSKEY-APPLE-938471"` at `50%` depth). Stacking native `verify6_tree` (`L=6`), `6 KB`-SRAM `Q8` linear/`lm_head`, and `DFlash 2` GPU Markov tree drafting (`V4.9 Tree-W6`, `E-061`, compiled with `--min-deployment-version 27.3` -> `specialized_model_0.mpsgraph` per Law #21) lifts lossless Pure Core AI 4-domain mean to **`68.77 tok/s`** (`math 77.4`, `swift 70.6`, `json 82.5`, `ru 44.6`, `64/64` bit-exact parity, `2.43 GB` dirty `phys_footprint`), surpassing lossless `SwiftRuntime W=6` (`65.67 tok/s` @ `20.7 GB` RAM).

---

## 17. Phase 25 Addendum (`Law #29`: Core AI `3610.5.4` Per-`MTLCommandQueue` `17.5 GB` AGX Wired Residency Pin & Zero-OOM Cure)

### Law #29 — `CoreAI 3610.5.4` Per-`MTLCommandQueue` `17.5 GB` AGX Wired Residency Pin Across Evicted `InferenceFunction`s (`E-066a..f`)
- **Empirical Finding (6-Way Controlled Bisection via `AGXAccelerator` `PerformanceStatistics` + `IOGPUFamily` Kernel Logs on `macOS 27.3 Beta 3 / 26C5056a`, `iogpu.wired_limit_mb = 40960`):**
  1. **The Hidden Trap Behind `E-064` (`E-066a`):** Keeping ONE persistent `MTLCommandQueue` + `ComputeStream` across `L=6 ↔ prefill256` swaps eliminated the `+1.03 GB/swap` `IOAccelerator Dirty` leak (`1,932 MB` flat), **but** caused `AGXAccelerator` `"In use system memory"` to jump from **`25.24 GB → 42.26 GB` (`+17.0 GB`)** on the first `prefill256` call and **remain permanently pinned at `42.26 GB > 40.96 GB` `iogpu.wired_limit_mb`** even after `fStage0..3[256]` were deallocated and decode returned to `L=6`.
  2. **System-Wide Impact:** Exceeding `40.96 GB` triggered **`1,578`** kernel `IOGPUScheduler::freeToWireSysMemoryStrictLRU: nothing to reclaim` faults during a live multi-turn agent + screen-recording session, returning `kIOGPUCommandBufferCallbackErrorOutOfMemory (00000008)` to **every Metal app on the Mac** (`Ghostty` `SurfaceRendererUnhealthyView` popup banner, `Warp`, and `Inkling2HUD`), swapping `1,643 MB` of `inkling2-coreai` `IOAccelerator` + evicting `6.6 GB` of clean weight pages, and collapsing decode from `71 → 32.9 tok/s` (`55 → 88 ms/round`).
  3. **Exact Ownership Bisection (`E-066b..f`):**
     - **Recreating `ComputeStream` on the SAME `MTLCommandQueue` (`E-066c`):** `AGX inuse` stayed pinned at **`42.67 GB`** (`61` OOM faults) → proves the pin lives on `MTLCommandQueue`, not `ComputeStream`.
     - **Intercepting `MTLCommandQueue.addResidencySet` after a clean reboot at `0 MB` swap (`E-066d`):** `0` residency sets were added via `addResidencySet` yet `AGX inuse` still pinned at **`42.24 GB`** (`9` OOM faults) → proves `CoreAI`/`MPSGraph` caches compiled weight bindings internally per `MTLCommandQueue`.
     - **Refreshing `MTLCommandQueue` + `ComputeStream` on eviction (`E-066e`):** **`0` kernel OOM faults**, immediately dropping `AGX inuse` back to **`24.91 GB`** on Cycle 1 (`+25 MB` dirty only on Cycle 1).
     - **Zero-copy `InferenceFunction.run(inputs:outputViews:)` via `NDArray.RawView(metalBuffer:)` (`E-066f`):** **`0` kernel OOM faults**, **`71.9–73.1 tok/s`**, proving the `+1.0 GB` dirty growth on repeated *cold* non-APC swaps sits inside `CoreAI 3610.5.4` `Stage 0..3` queue binding itself (not `DFlash 2` / `Embed`).
- **Systems Prescription (`E-066`, `21/21` `swift test` PASS):**
  - Refresh `MTLCommandQueue` + `ComputeStream` on `v4SingleSlotGuard` eviction (after `await stream.currentWorkCompleted()`), keep `DFlash 2` on a permanent `auxCommandQueue`/`auxStream`, keep `fEmbed` zero-wait chained (`71.9–80.7 tok/s` on Beta 3), and raise **`v4PrefillMinTokens` default to `768` uncached tokens**:
    - Turn 1 cold `2.4K+` agent prompts run `prefill256` once (`~4.6–6.6 s`) and flush `AGX inuse` immediately back to **`25.3–25.8 GB`** (`15 GB` headroom below `40.96 GB`, `+25 MB` dirty, `0` Ghostty/Warp/HUD Metal OOM errors).
    - Turns 2..20 APC deltas (`< 768` uncached tokens, including `h15c` ANE Vision photos and follow-up JSON) stay `100%` inside resident `L=6` with **`0` function swaps, `0.0 MB` `IOAccelerator` drift (`1,956 -> 1,958 -> 1,958 MB`)**, **`80.7 tok/s`** Beta 3 JSON (`82.5 tok/s` on Beta 2), and **`77.3 tok/s`** Multimodal APC follow-up (`1.76 s` TTFT, `0 ms` Vision).
  - **Upstream Runtime Fix Opportunity:** Releasing `MPSGraph`'s per-`MTLCommandQueue` weight residency cache entries when an `InferenceFunction` deallocates would eliminate both `Law #13` and `Law #29` cleanly.
