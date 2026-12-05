# 01 — Apple M3 Max Hardware Physics & Optimal 5-Engine Workload Placement

Every millisecond of AI inference performance on Apple Silicon flows directly from hardware physics. Before tuning Swift code or Metal shaders, you must internalize the **exact measured capabilities and hard boundaries** of this specific machine (`Mac15,9`, Apple M3 Max, 48 GB UMA).

---

## 1. Verified Hardware Capabilities of This M3 Max (`Mac15,9`)

Directly probed via `07a_probe_apple_silicon_hw.swift`, `20a_e048a_m3max_400gbps_probe.swift`, and `E-013..E-048a`:

| Engine / Subsystem | Exact Specification & Feature Flags | Empirically Measured Ceiling | Critical Boundary / Missing Feature |
|---|---|---|---|
| **GPU (`applegpu_g15s`)** | `40` cores, `MTLGPUFamily.apple9 = true`, `metal4 = true`, `MTL4CommandQueue = true`, `MTLTensor = true`, Dynamic Caching, 128-thread/32-lane simdgroups | **`361.0 GB/s` med / `375.9 GB/s` p10** DRAM streaming (`512 MiB`); **`15.13 TFLOPS`** warm HMMA (`half8x8 -> float8x8`) | **`MTLGPUFamily.apple10 = false`** — M5 per-core GPU Neural Accelerators (NAX) do **NOT** exist here. Never rely on M5-only `apple10` NAX lift. |
| **On-Chip GPU Caches** | Per-cluster L1 + **`48 MB` System-Level / L2 Cache (SLC)** | `> 2 TB/s` effective on-chip reuse; implicitly deduplicates `L=4` MoE weights (`Law #19`) | Any working set `> 48 MB` (e.g., `L=8` 52-expert MoE verify or full model weights) spills directly to LPDDR5 DRAM. |
| **Neural Engine (`h15c` ANE)** | `16` cores, `18 TOPS` FP16, **`32 MB` on-chip SRAM** | **`18.45 ms`** (`288px`) / **`35.91 ms`** (`512px`) on 318M LUT8 ViT (`3.61×–7.03×` faster than GPU) | Steals **`-45.2 GB/s` (`-15.5%`)** from GPU DRAM when run concurrently (`Law #8`). Requires background entitlement (`179282606`) for daemon use. |
| **CPU Complex + AMX** | `16` cores (`12P + 4E`), `FEAT_FP16/BF16/I8MM = 1`, Apple AMX coprocessor | **`2.70 TFLOPS`** FP32 AMX (`Router b=3`: `7.96 µs`, `vDSP ShortConv`: `4.73 µs`, Vision Stem `4.00×`) | **`FEAT_SME / FEAT_SME2 = 0`** (introduced in M4/M6). GPU↔CPU sync costs **`214.29 µs`** (`Law #9`) — kills any fine-grained mid-layer offload. |
| **Unified Memory (UMA)** | **`48 GB`** `512-bit LPDDR5-6400`, `400 GB/s` decimal pin rate, `iogpu.wired_limit_mb = 40960` | **`336.2 GiB/s`** binary (`361.0 GB/s` decimal = `90.3%`, p10 `375.9 GB/s` = `94.0%`) | Remaining **`6–10%` (`24–39 GB/s`)** is physically unreachable (`tRFC` refresh, row precharge, ECC/coherency, 120 Hz Retina scanout). |
| **Media Engine** | Hardware `VideoToolbox` decode/encode | `H.264`, `HEVC`, `AV1` (decode), `ProRes` all `true`; zero-CPU VLM frame extraction | Always prefer `AVAssetReader` / `VideoToolbox` over FFmpeg. |
| **Storage & `MTLIO`** | Internal Apple NVMe + External USB4 SSD (`/Volumes/EXTERNAL_SSD`) | **`5.96 GB/s`** internal NVMe (`0.47 s` / `2.61 GB`) · **`3.31 GB/s`** USB4 (`0.81 s`) via `MTLIOCommandQueue` | Storage speed has **`0%` impact** on decode/prefill once weights reside in UMA; impacts *only* cold boot & KV snapshot I/O. |

---

## 2. Why `400.0 GB/s` Is Physically Unreachable (and How to Hit `361–376 GB/s`)

In `E-048a` (`scripts/20a_e048a_m3max_400gbps_probe.swift`), we swept pure read-only Metal bandwidth kernels across `512 MiB` (`10×` SLC to guarantee pure LPDDR5 DRAM traffic):

| Kernel & Storage Mode | Grid (`TG × TGS`) | Median (`10⁹` GB/s) | p10 (`10⁹` GB/s) | Binary `GiB/s` (`2³⁰`) | % of `400 GB/s` |
|---|---|---:|---:|---:|---:|
| `bw_uint1` (`shared`) | `320 × 256` | `352.0` | `368.0` | `327.9` | `88.0%–92.0%` |
| `bw_uint2` (`shared`) | `320 × 256` | `352.0` | `362.6` | `327.9` | `88.0%–90.7%` |
| `bw_uint4` (`shared`) | `320 × 256` | `357.4` | `372.1` | `332.9` | `89.4%–93.0%` |
| **`bw_uint4_u4` (`private`)** | **`1280 × 256`** | **`361.0`** | **`375.9`** | **`336.2`** | **`90.3%–94.0%`** |

### Engineering Implications
1. **Binary vs Decimal Trap:** Many tools report `~337 GB/s` — that is `336.2 GiB/s` (binary `2³⁰`), which equals **`361.0 GB/s`** decimal (`10⁹`). Always state units explicitly.
2. **Coalesced `uint2` Is Optimal for Quantized GEMV:** Moving from `uint2` (`64-bit` loads) to `uint4` (`128-bit` loads) adds only **`+1.5%`** raw streaming bandwidth (`352 → 357 GB/s`), yet in real `NVFP4` shaders `uint4` increases register pressure and causes a **`0.51×` spill regression** (`E-020` / `phase9b`). Use **`uint2` coalesced loads** for 4-bit/8-bit decode kernels!
3. **Never Over-Occupy or Under-Occupy:** On 40 M3 Max GPU cores, `320–1280` threadgroups of `128–256` threads saturate all memory controllers (`160 × 1024` loses `-2.8%`; `640 × 256` unrolled can lose L1 efficiency if register-heavy).
4. **The Only Way Past `361 GB/s`:** Once your decode kernel reaches `75%–85%` of `361 GB/s` (`~270–305 GB/s`, as our `Q8 lm_head` at `302.8 GB/s` and fused `QKVRG` at `319.7 GB/s` already do!), **no further shader micro-tuning can double `tok/s`**. The only remaining levers are:
   - **Amortizing weight reads over multiple tokens** (speculative decoding `DFlash 2` / block diffusion `TiDAR`), or
   - **Reducing active bytes read per token** (`NVFP4` / `1.58-bit` / **Native Metal Dynamic Top-P**).

---

## 3. Roofline Regimes: Decode vs Prefill on M3 Max

Always classify every layer and phase by its **Arithmetic Intensity (`AI = FLOPs / Bytes`)**. On M3 Max (`15.13 TFLOPS` / `361 GB/s`), the **ridge point is `AI ≈ 41.9 FLOPs / byte`**:

- **Autoregressive Decode (`L = 1`) & Small Speculative Verify (`L = 2..4`):**
  - `AI ≈ 1 – 8 FLOPs/byte << 41.9` → **100% Memory-Bandwidth Bound**.
  - Example (`Inkling-2-Mini`): `7.05 GB` active weights/token at `L=1` → theoretical zero-overhead wall `361 / 7.05 = 51.2 tok/s`; real measured plain decode `40.8–41.8 tok/s` (`288 GB/s` = `80%` of real bus!).
  - **Optimization rule:** Minimize **bytes read** (quantization, weight fusion, Dynamic Top-P, deduplicating expert loads across `L` tokens) and **kernel launch count** (`~45 µs` dispatch floor, `Law #19`). Do NOT waste time on `simdgroup_matrix` MMA at `M = 1..4`!
- **Prompt Prefill (`L = 256..1024`) & Heavy Vision Encoders:**
  - `L = 1024` reads `29.40 GB` weights (`28.7 MB/tok` — `24×` lower bytes/tok than `L=1`) while executing `13.19 TFLOPs/chunk` (`AI ≈ 449 FLOPs/byte >> 41.9`) → **100% HMMA Compute Bound**.
  - **Optimization rule:** Maximize **`simdgroup_half8x8 -> float8x8` HMMA** (`15.13 TFLOPS`, `1.37×` faster than `mpp::tensor_ops::matmul2d` `11.05 TFLOPS` on `apple9`!), handle MoE skew with **Dynamic Counting-Sort `BM=32`** (`8.92×` real skew, `max = 571` tokens on 1 expert), and avoid `L=1024` MLX cache spills (`step=512` optimal in MLX; `L=1024` optimal in CoreAI `V5.3`).

---

## 4. The Mathematically Invariant 5-Engine Placement Contract (`E-045d` MILP)

Solved to `0.00%` optimality gap via a MILP solver and empirically proven invariant across M2, M3, M4, and M5 Apple Silicon:

| Engine | Assign ONLY These Workloads | NEVER Assign These (Proven Failure Mode) |
|---|---|---|
| **1. Metal GPU (`40c apple9`)** | **100% of autoregressive LLM visits** (attention, norms, ShortConv, routers, MoE, LM head) + **speculative drafters** (`DFlash 2` / `DSpark`) + dense prefill HMMA | Sparse-paged `512K` virtual `MTLBuffer` KV scatter (`Code=8 OOM` or `59×` slower, `Law #15`); tiny sequential tokenizers/parsers. |
| **2. `h15c` Neural Engine (ANE)** | **Compact standalone / pre-LLM dense networks (`<= 3B`)** with high arithmetic intensity: Vision ViT (`18.5 ms`, `3.6×–7.0×`), OCR, audio encoders, embeddings/rerankers — executed **sequentially** at pipeline boundaries | Autoregressive LLM decode or concurrent speculative drafters (`DSpark` on ANE = `1.82×` slower AND steals `-45.2 GB/s` from GPU, `Law #8`). |
| **3. Apple AMX (`Accelerate` / `vDSP`)** | Pre-ANE Vision Stem (`4.00×` faster than CPU scalar), small standalone FP32 linear projections at request boundaries | Any intermediate per-layer LLM op (`Router` / `LoopGate` / `ShortConv`) — `214.3 µs` GPU↔CPU sync tax destroys the `5–17 µs` compute win (`Law #9`). |
| **4. ARM64 P-CPU + MMU (`12P` cores)** | **Sparse-paged `512K` KV commit** (8-core `DispatchQueue.concurrentPerform` page-outer loops: `12.25 ms` vs `722.5 ms` GPU = **`59×` faster**!), `tiktoken`, `XGrammar` bitmasks, `O(1)` 54-bit `512K` NGram (`4.38 µs`), `O(1)` UTF-8 streaming parser (`64.2×`), HTTP/SSE | Full-tensor FP16/BF16 matmuls or un-parallelized `Dictionary` inner loops (`33.5M` lookups cost `600 ms/chunk` in `E-044d`). |
| **5. `MTLIOCommandQueue` DMA** | **Multi-GB KV snapshots & cold model shard reads** directly into `.storageModeShared` `MTLBuffer` (`0.47 s` NVMe `5.96 GB/s`, `0.81 s` USB4 `3.31 GB/s`, `-2.56 GB` RAM vs POSIX) | Small `< 1 MB` metadata files (POSIX `Data(contentsOf:)` has lower setup latency). |
