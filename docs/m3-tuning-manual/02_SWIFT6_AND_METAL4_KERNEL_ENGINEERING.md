# 02 — Swift 6.4 & Metal 3/4 Kernel Engineering for Apple M3 Max (`apple9`)

Moving from Python (`mlx_vlm`) to **Pure Swift 6.4 (`SwiftRuntime/`)** eliminated `~19–23 ms/step` of Python dispatch overhead (`+38%` plain decode immediately: `24.0 → 39.25–41.83 tok/s`) and cut `Avg CPU→GPU Latency` by **`-31%`** (`3.35 → 2.31 ms` in `xctrace`). Reaching **`72.8–83.8 tok/s`** on a 26.4B MoE required 13 custom Metal kernels obeying strict `apple9` microarchitecture rules.

---

## 1. Scalar `v4b` vs `simdgroup_matrix` HMMA Crossover (`Law #4`, `E-015`, `E-044b`)

Never use one GEMM kernel for both decode and prefill on M3 Max (`apple9`):

| Tokens per Weight/Expert (`M`) | Winning Kernel Architecture | Measured M3 Max Proof | Why |
|---|---|---|---|
| **`M = 1 .. 4`** *(Decode & Speculative Verify `b=2..4`)* | **Scalar `v4b` (`half4` inner dot + `constant half E2M1_LUT_H[16]` + `uint2` loads + FP32 outer `fma`)** | **`1.29×–1.54×` faster than `simdgroup_mma`** (`0.482 ms` @ `M=3` on 64 experts = `127.4 MB`, `SNR = 54.5 dB`); **`1.40×`** faster than FP32-inner `v3` | `half4` halves register pressure → higher Dynamic Caching occupancy + triple-pipe concurrency (FP16 + INT + FP32). `simdgroup_matrix<half,8,8>` wastes `50–87%` of its 8-row tile at `M=1..4`. |
| **`M >= 8`** *(Prefill `L=256..1024` & High-Skew Experts)* | **`simdgroup_half8x8 -> simdgroup_float8x8` HMMA** (`BM=32`, Dynamic Counting-Sort for MoE) | **`15.13 TFLOPS` warm** — **`1.48×+` faster than scalar** and **`1.37×` faster than `mpp::tensor_ops::matmul2d` (`11.05 TFLOPS`)** | At `M>=8`, compute overtakes DRAM; `apple9` HMMA runs FP32 accumulation at **exact same throughput** as FP16 (`15.13` vs `15.18 TFLOPS`)! |

### Critical `apple9` Precision Rules in Custom Kernels
1. **NEVER degrade HMMA accumulators to `half`:** `simdgroup_float8x8` has **0% speed penalty** (`1.00×`) over `simdgroup_half8x8` on M3 Max (`E-044b`) and prevents catastrophic BF16/FP16 overflow.
2. **NEVER use `half` inner dot for `MXFP8` `down_proj`:** `MXFP8` scales (`UE8M0`) × `SwiGLU` values reach `> 65,504` (`half` max) → keep `MXFP8 down_proj` in FP32 accumulation (`136.01 dB` FP64 oracle).
3. **NEVER use `uint4` (`128-bit`) loads inside register-heavy `NVFP4` decode:** Measured **`0.51×` spill regression** (`phase9b`) vs `uint2` (`64-bit` loads). Use `uint2` + `half4`!
4. **Metal `-ffast-math` `tanh` / `exp` `NaN` Law (`Law #12`, `E-044c`):** CoreAI and default Metal pipelines compile with `-ffast-math`, where bare `tanh(x)` returns **`NaN` for `|x| > 44.3`**! Always write:
   ```metal
   // SAFE under -ffast-math (0 NaNs on residual amplification > 44.3)
   float g = metal::precise::tanh(clamp(x, -20.0f, 20.0f));
   float e = metal::precise::exp(clamp(z, -80.0f, 80.0f));
   ```

---

## 2. Eliminating Hidden Metal Shader JIT Stalls (`Fixed-L` Law, `E-048d`)

**Trap we caught live on M3 Max (`E-048c → E-048d`):** When using `MLXFast.metalKernel` with compile-time template constants like `Routes = L * topK`, ANY variation in verify block length `L` during generation (e.g., `HybridNGram` returning `avail = 1` or `2` tokens, or tail truncation `kDraft = min(activeDepth, remaining - 1)`) forces MLX's Metal compiler to **halt the GPU for `+2.0–2.5 seconds`** mid-request to JIT-compile 4 new Metal libraries (`v` jumped `34 → 113–147 ms`!).

### Mandatory Guardrails
1. **Keep verify block length `L` strictly constant (`1 + activeDepth`):**
   - In `HybridNGram.propose()`: accept a suffix match **only if `avail == count`**; otherwise fall back to the GPU drafter.
   - Near `maxTokens`: **do NOT shrink `kDraft`** — keep `kDraft = activeDepth` and slice emitted tokens at `generated.count >= maxTokens`.
2. **Pass runtime knobs via small parameter buffers, NOT template args:** For example, our `inkling2_expert_routing_dyn_topp` passes `params = [eps, scale, topP, Float(minK)]` as a 4-float buffer so **1 compiled shader serves EVERY `(topP, minK)`** with zero recompilation.
3. **Template pointer address spaces in Metal helpers:** `MLXFast.metalKernel` automatically promotes tiny buffers (`<= ~96–128 B`, e.g., `experts` when `L=4, topK=6 -> 24 uints`) from `device` to `constant` address space! Always template helper functions that accept small index arrays:
   ```metal
   template<typename TPtr>
   inline uint collect_routes_64(TPtr experts, uint expert, uint route, uint lane, uint Routes,
                                 thread uint* out_routes, uint max_share) { ... }
   ```

---

## 3. Zero-Read Sentinel `E = 128` Dynamic Top-P Pattern (`Law #23`, `E-048e`)

Dynamic per-token sparsity (`k ∈ [minK, 8]`) normally breaks static GPU shapes or forces expensive CPU↔GPU compaction (`214 µs`). On M3 Max, solve it in **zero extra dispatches and zero shape changes** using a **Sentinel Expert ID (`E = numExperts`)**:

1. **In the 1-simdgroup-per-token fused router (`inkling2_expert_routing_dyn_topp`):**
   - Select top-8 by `sigmoid(logit) + bias`, sort the 8 in Lane 0 registers (`~20 ns`), compute cumulative normalized mass `cum`.
   - Keep slot `k` iff `(k < minK) || (cum < topP)`; otherwise write **`inds[k] = E` (sentinel `128`)** and **`weights[k] = 0.0f`**, and re-normalize kept weights to `routeScale`.
   - Guard prefill (`tokens * topK > 64`): emit standard `top-8` (no sentinels) when falling back to stock MLX `gatherQuantizedMM` so out-of-bounds indices can never occur.
2. **In all 4 MoE `v3` kernels (`NVFP4`/`MXFP8` gate+up+SwiGLU & down):**
   ```metal
   uint expert = experts[route];
   if (expert >= Experts) return; // Instruction 2 early exit: 0 DRAM bytes read, 0 writes!
   ```
3. **In EVERY epilogue (`inkling2_verify_expert_epilogue`, `inkling2_expert_epilogue`, `compiledWeightedExperts`) — MANDATORY `NaN` GUARD:**
   MLX output buffers are **uninitialized** GPU memory (`0.0f * NaN == NaN`!). Always branch on `wj != 0.0f` **before** reading `outputs`:
   ```metal
   for (int j = 0; j < KE; ++j) {
       float wj = weights[row * KE + j];
       if (wj != 0.0f) { m += float(outputs[(row * KE + j) * D + d]) * wj; }
   }
   ```
   **Result (`E-048e`):** `+13.2%` average throughput (`72.8 → 82.4 tok/s`), `95.3%` Top-1, `0` NaNs (unit-tested with injected `Float.nan`!), and **higher** `DFlash 2` acceptance than `top-8`!

---

## 4. Dispatch Floor (`~45 µs`), Weight Fusion & Zero-Sync GPU Loops (`Law #19`, `D-018`)

On M3 Max, **small L2-resident ops (`< 48 MB`) are dispatch-bound, not bandwidth-bound (`~45 µs` minimum command/kernel overhead per launch, `Law #19`)**. Across `48` logical visits, launching 4 tiny unfused kernels per layer wastes `~8.6 ms/step`!

### High-ROI Fusion Patterns Proven on M3 Max
1. **Zero-Extra-RAM Weight Fusion (`FusedQuantizedQRG`, `D-018` / `H5a`):**
   - Concatenate sibling projections sharing identical input (`Q + R + Gate` `[6528, 2304]` Q8 `g=64`, or `6×` fused `QKV`) at load time and immediately release the unfused child weights via `Module.update(modules:)` — **`0 B` extra UMA**, `-96` `quantizedMM` launches/step, `3.73 → 3.15 ms` (`319.7 GB/s` = `88.6%` of real bus!).
2. **Fused Multi-Token (`L = 2..8`) Verify Attention (`Inkling2VerifyKernels.swift`):**
   - Never fall back to `BQ=32` Flash Prefill for `L = 2..8` speculative verify (`50.4 ms` because it materializes 48× `[1, 4, 24, 1024]` relative-bias matrices!).
   - Extend decode attention directly to `L = 2..8` (`inkling2_verify_attention_prologue` + `inkling2_verify_attention` with on-the-fly `d_rel` in threadgroup SRAM + `sinks` + `sigmoid(gate)` + Split-K for `s > 2048`) → **`-10.9 ms` (`50.4 → 36.1 ms`)**, bit-exact vs `b=1` (`kStErr == 0`, `mStErr == 0`).
3. **1-Pass 2D-Parallel Halo Epilogues (`E-044b`):**
   - Fuse expert weighted sum + residual add + causal ShortConv + `ReplaySSM` rollback window capture (`[B, 3+L, D]`) into a single Metal kernel (`3.69×` faster @ `L=1024`, `382.53 dB` / `maxAbs = 0.0`).
4. **Fused `Q8` Head + FP32 Softcap (`inkling2_q8_head_fp32_logits`):**
   - Dequantize `Q8 g=64` `[201024, 2304]` (`492 MB`) directly to FP32 registers and apply `30.0 * tanh(x / 30.0)` before writing → **`1.62 ms` (`302.8 GB/s`)**, faster than stock MLX (`1.67 ms`) and `133.83 dB` IEEE-754 FP64 verified!
5. **What NOT to Fuse (Proven Rejections):**
   - **NEVER split tiny `LoopMessageGate` across 576 threadgroups (`H5c`):** regressed `0.92×–0.97×` due to L2 dispatch overhead (`Law #19a`).
   - **NEVER fuse `down_proj + weighted_sum` without cross-token SIMD deduplication (`D-016`):** doubled verify latency (`37.9 → 83 ms`).
   - **NEVER add explicit `V44_GRP16` MoE grouping at `L=4` alone** if it adds extra launch overhead — M3 Max's **`48 MB` L2 cache already implicitly deduplicates `L=4` MoE reads** (`-0.3 ms` live vs `-31%` isolated, `Law #19`). Explicit grouping pays off at **`L >= 8`** (`>> 48 MB` L2).

---

## 5. Swift 6.4 Pipeline Hygiene: `asyncEval`, Single-Eval Loops & Build Rules

1. **Zero Mid-Loop CPU Syncs (`Law #9`):**
   - Never call `.item()` or `.asArray()` inside a multi-step drafter loop (`DFlash 2` / `DSpark`) or between visits!
   - Build the entire `kDraft` candidate-selection loop (top-16 `argPartition` + `takeAlong` + `256`-dim bilinear edge scoring) as one lazy MLX graph and perform **ONE single `.asArray(Int.self)` sync at the end** (`draft = 3.3–6.3 ms`).
2. **Pipelined `asyncEval(hidden)` Cadence (`D-018` / `D-020`):**
   - Call `asyncEval(hidden)` every **4–6 visits** inside 48-visit loops so Metal begins executing earlier command buffers while Swift encodes later visits (`88.6%` sustained GPU compute duty cycle in `xctrace`!).
3. **Swift 6.4 Concurrency & HTTP Server Pattern (`OpenAIServer.swift`):**
   - Serialize **all GPU work** on one dedicated `DispatchQueue(label: "gpu", qos: .userInteractive)` (prevents concurrent Metal command-buffer thrashing on 48 GB UMA); keep `NWListener` / SSE streaming on a separate `.userInitiated` queue.
   - Inside Swift 6 `async static func main()`, **NEVER call `dispatchMain()`** (crashes with `SIGTRAP` on non-main thread!). Keep the server alive with `await withCheckedContinuation { (_: CheckedContinuation<Never, Never>) in }`.
4. **SwiftPM Build & Test Discipline (`AGT-17`):**
   - Check `pgrep -x xcodebuild` before building; always cap parallelism **`swift build -c release -j 4`** (or `-j <= 8`) so Swift compilation never starves host RAM/swap.
   - Run `MTL_SHADER_VALIDATION=1 swift test -j 4` after every Metal kernel edit to prove **0 out-of-bounds GPU accesses**.
