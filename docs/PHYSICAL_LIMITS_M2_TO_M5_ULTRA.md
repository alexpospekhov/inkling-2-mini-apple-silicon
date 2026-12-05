# Inkling-2-Mini (26.4B MoE) Turbo V5.3 — Physical Silicon Limits (M3 Max 48 GB) & Calibrated Apple Silicon Fleet Map

> **Scientific Honesty Boundary (`AGT-19`):** All **Apple M3 Max (40 GPU `apple9`, 48 GB UMA)** numbers below are **synchronously measured silicon receipts** on this machine (`E-012` through `E-044e`, `KL_fwd = JSD = 0.000000`). All other Apple Silicon chips (`M2/M3/M4/M5`, `Pro/Max/Ultra`, `24–512 GB`) and internal NVMe snapshot estimates are **calibrated analytical Roofline & UMA projections** anchored directly to our measured M3 Max efficiencies (`η_BW = 71.93%`, `η_HMMA = 71.79%`, `η_live/GPU = 71.15%`).
>
> **Receipts & Charts:** [`receipts/phase14_e044g_apple_silicon_fleet_map.json`](../receipts/phase14_e044g_apple_silicon_fleet_map.json) · [`receipts/phase14_e044g_apple_silicon_fleet_map.png`](../receipts/phase14_e044g_apple_silicon_fleet_map.png) · [`receipts/phase14_e044_v53_max_silicon_dashboard.png`](../receipts/phase14_e044_v53_max_silicon_dashboard.png)

---

## 1. Exact Physical Constants of `Inkling-2-Mini` (26.4B Looped MoE, Pure Core AI V5.3)

| Physical Quantity | Exact Value | Source / Hardware Significance |
|---|---:|---|
| **Total parameters / logical depth** | `26.4B` / **`48` logical visits** | `24` physical layers (`L0–5` prelude, `L6–17 × 3` loop, `L18–23` postlude) + `318M` ViT + `318M` DSpark |
| **Lossless V5.3 AOT bundle size (`.h15c.aimodelc`)** | **`18.28 GB`** (`6` bundles) | `15.00 GB` clean file-backed `mmap` + `5.86 GB` dirty `IOAccelerator` (FLAT `0.0 MB` leak `8K→500K`) |
| **Active DRAM read per decode token (`L=1`)** | **`7.05 GB / tok`** | Top-8 of 128 experts across 44 MoE visits + dense attn + `492 MB` Q8 LM head + DSpark |
| **Weight DRAM read per `L=1024` prefill chunk** | **`29.40 GB / chunk`** (`28.7 MB/tok`) | All 128 experts active (`mean 64`, `max 571` skew `8.92×`); **24× lower DRAM/tok than `L=1`** |
| **Active GEMM compute per prefill token** | **`11.88 GFLOPs / tok`** (`+1.00` attn @ 32K) | `13.19 TFLOPs / 1,024-tok chunk` → **Compute-bound on `apple8/apple9` HMMA!** |
| **Paged Q8 Global KV cache (`8 LLM + 1 DSpark`)** | **`19,136 B / tok` (`19.14 MB / 1K`)** | `2.34 GiB / 128K` (`2.49 GB` w/ SWA+conv), `4.67 GiB / 256K`, `9.34 GiB / 512K`, `18.69 GiB / 1M` |
| **Measured M3 Max HMMA ceiling (`E-044b`)** | **`15.13 TFLOPS`** | `half8x8 → float8x8` (`15.13`) == `half8x8 → half8x8` (`15.18`) > `MPP` (`11.05`, `1.37×`) |
| **Measured M3 Max STREAM BW (`E-013`)** | **`337.1 GB/s`** (`400 GB/s` spec) | Plain decode hits `40.81 tok/s` = `287.7 GB/s` (`71.9%` spec / `85.3%` STREAM!) |

---

## 2. Operating Envelope on THIS Mac (`M3 Max`, 40 GPU `apple9`, 48 GB UMA, `iogpu.wired_limit_mb = 40.96 GB`)

| Context | Q8 KV Size | Dirty `phys_footprint` | Total Working Set (`mmap + dirty`) | Measured Live Prefill (`E-044e`) | Cold Prefill Time | USB4 SSD Snap Load (`2.1 GB/s`) | Internal NVMe Proj. (`~5.5 GB/s`) | Practical Use Case on M3 Max 48 GB |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **1K** | `0.02 GB` | `6.35 GB` | `21.35 GB` | `~720 tok/s` | `~1.4 s` | `0.05 s` | `0.02 s` | Instant chat, math, tool calls, VLM (`59.5–65.6 tok/s` clean decode) |
| **8K** | `0.15 GB` | `8.02 GB` *(meas.)* | `23.02 GB` | **`724.2 tok/s`** | **`11.0 s`** | `0.11 s` | `0.04 s` | Single-file / multi-file Swift & Python coding (`pi` agent) |
| **32K** | `0.58 GB` | `8.81 GB` *(meas.)* | `23.81 GB` | **`541–613 tok/s`** | **`52–59 s`** | `0.32 s` | `0.12 s` | Subsystem architecture & multi-file refactoring (`482.75 MHz` PASS) |
| **64K** | `1.17 GB` | `9.89 GB` *(meas.)* | `24.89 GB` | **`490–577 tok/s`** | **`113–133 s`** | `0.60 s` | `0.23 s` | Medium repository / long PDF/spec analysis (`ZEPHYR-9042` PASS) |
| **128K** | `2.34 GB` | `14.00 GB` *(meas.)* | `29.00 GB` | **`525.9 tok/s`** | **`4.05 min`** | **`1.20 s` *(meas.)*** | `~0.44 s` | **Sweet Spot w/ SSD Snapshot:** whole repo loaded in `1.20 s` + `29.6 ms` APC TTFT! |
| **256K** | `4.67 GB` | `16.00 GB` *(meas.)* | `31.00 GB` | **`508.9 tok/s`** | **`~8.3 min` cold** | **`2.76 s` *(meas.)*** | `~0.86 s` | Large monorepo / multi-paper synthesis (`TITAN-3519` PASS auto+exact) |
| **512K** | `9.34 GB` | **`17.00 GB` *(meas.)*** | `32.00 GB` *(peak ~36G)* | **`617.8 tok/s`** | **`6.58 min` (+244K)** | `~4.53 s` | `~1.71 s` | **Certified 48 GB Ceiling (`499,707` tok live, `VALKYRIE-8472` + `500K→32K` PASS)** |
| **1M** | `18.69 GB` | `~27.3 GB` *(proj.)* | **`42.3 GB > 40.96 GB`** | *Exceeds 48 GB wired cap* | — | `~9.0 s` | `~3.4 s` | **Requires `>= 64 GB` UMA** + `Static-16384` export |

> **SSD Physics Clarification:** SSD speed has **`0%` impact** on decode (`tok/s`) or prefill (`tok/s`) once weights reside in UMA. Moving KV snapshots from external USB4 SSD (`2.1–3.0 GB/s`) to internal MacBook NVMe (`~5.5 GB/s`) speeds up *only* snapshot save/load & cold disk reads (`~2.5×`).

---

## 3. Calibrated Apple Silicon Fleet Scaling Map (`M2 / M3 / M4 / M5`, `Pro / Max / Ultra`)

Calibrated from M3 Max measured anchor (`★`):
- **Decode (`tok/s`)** scales linearly with **Memory Bandwidth (`GB/s`)** (`-8%` UltraFusion dual-die sync allowance on `76c/80c` Ultra).
- **Prefill (`L=1024`)** is **HMMA Compute-bound** on `apple8/apple9` (`M2/M3/M4`), and shifts dramatically on **`M5` (`apple10` GPU Neural Accelerators / NAX)** when compiled with Metal 4.1 `MPP TensorOps` FP4/FP8 kernels (conservative `2.4×` blended full-model compute lift; `E-019/E-023` kernels are already M5-ready!).

| Apple Silicon Chip | Arch | GPU | BW (GB/s) | HMMA TFLOPS | Plain Decode (`L=1`) | DSpark Decode (Clean) | Copy-Lane Burst (`L=16`) | Prefill GPU Ceiling (`L=1024`) | Prefill Live `:8070` | Cold `128K` Prefill | RAM Tiers (GB) | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **M2 Max** | `apple8` | 38 | `400` | `13.6` | `~41 t/s` | `~63 t/s` | `~75 t/s` | `~750 t/s` | `~534 t/s` | `~4.0 min` | `32 / 64 / 96` | Projected |
| **M2 Ultra** | `apple8` | 76 | `800` | `27.2` | `~75 t/s` | `~115 t/s` | `~137 t/s` | `~1,500 t/s` | `~1,068 t/s` | `~2.0 min` | `64 / 128 / 192` | Projected |
| **M3 Max ★** | **`apple9`** | **40** | **`400`** | **`15.13`** | **`40.8 t/s`** | **`59.5–65.6 t/s`** | **`74.6 t/s`** | **`843.3 t/s`** | **`526–724 t/s`** | **`4.05 min`** | **`48` / 64 / 128** | **MEASURED ★** |
| **M3 Ultra** | `apple9` | 80 | `819` | `30.3` | `~77 t/s` | `~118 t/s` | `~141 t/s` | `~1,668 t/s` | `~1,187 t/s` | `~1.8 min` | `96 / 256 / 512` | Projected |
| **M4 Pro** | `apple9+` | 20 | `273` | `8.6` | `~28 t/s` | `~43 t/s` | `~51 t/s` | `~475 t/s` | `~338 t/s` | `~6.3 min` | `24* / 48 / 64` | Projected |
| **M4 Max (32c)** | `apple9+` | 32 | `410` | `14.7` | `~42 t/s` | `~64 t/s` | `~77 t/s` | `~810 t/s` | `~577 t/s` | `~3.7 min` | `36 / 48 / 128` | Projected |
| **M4 Max (40c)** | `apple9+` | 40 | `546` | `18.4` | `~56 t/s` | `~85 t/s` | `~102 t/s` | `~1,015 t/s` | `~722 t/s` | `~3.0 min` | `48 / 64 / 128` | Projected |
| **M5 Pro (NAX)** | `apple10` | 20 | `307` | `9.5 + NAX` | `~31 t/s` | `~48 t/s` | `~57 t/s` | `~1,242 t/s` | `~884 t/s` | `~2.4 min` | `24* / 48 / 64` | Projected (`MPP`) |
| **M5 Max (32c NAX)** | `apple10` | 32 | `460` | `15.2 + NAX` | `~47 t/s` | `~72 t/s` | `~86 t/s` | `~1,985 t/s` | `~1,412 t/s` | `~1.5 min` | `36 / 64 / 128` | Projected (`MPP`) |
| **M5 Max (40c NAX)** | `apple10` | 40 | `614` | `19.0 + NAX` | `~63 t/s` | `~96 t/s` | `~115 t/s` | `~2,485 t/s` | `~1,768 t/s` | **`~1.2 min`** | `48 / 128` | Projected (`MPP`) |

*\*`24 GB` Macs cannot fit the `18.28 GB` lossless V5.3 bundle + CoreAI scratch without a smaller/pruned quantization variant.*

---

## 4. Unified Memory Tier → Maximum Lossless Context (`85%` Wired Budget, `25.83 GB` V5.3 Peak Base)

| Mac Unified Memory | `85%` Safe Budget | KV Headroom | Max Lossless Q8 Context (V5.3) | Recommended Bundle / Config |
|---:|---:|---:|---:|---|
| **24 GB** | `20.4 GB` | `0 GB` | **Does not fit lossless V5.3** | Needs lossy 4-bit outer/L20-23 repack or smaller model |
| **32 GB** | `27.2 GB` | `1.4 GB` | `~67K` (V5.3) / `~256K` (V5.2 `L=256`) | Prefer **Turbo V5.2 (`L=256`, `1.6 GB` idle)** on 32 GB Macs! |
| **36 GB** | `30.6 GB` | `4.8 GB` | **`~233K`** | Comfortable `128K–200K` coding agent with V5.3 |
| **48 GB (This Mac ★)** | **`40.8 GB`** | **`15.0 GB`** | **`512K` certified (`~732K` raw)** | **Turbo V5.3 `Static-8192` (`524,288` tok) + SSD Snapshots** |
| **64 GB** | `54.4 GB` | `28.6 GB` | **`~1.4M`** | Full `512K` with 4 multi-repo APC slots, or `Static-16384` `1M`! |
| **96 GB** | `81.6 GB` | `55.8 GB` | **`~2.7M`** | Multi-project concurrent `512K` APC + zero eviction |
| **128 GB** | `108.8 GB` | `83.0 GB` | **`~4.0M`** | Whole-organization codebase in RAM (`1M–4M` w/ RoPE scaling) |
| **256 GB – 512 GB** | `217–435 GB` | `192–409 GB` | **`~9.4M – 20.0M`** | Dedicated Mac Studio (`M3 Ultra`) local AI appliance |

---

## 5. Key Takeaways for Technical Article & Deployment Sizing
1. **Why V5.2 (`L=256`) vs V5.3 (`L=1024`) matters by RAM tier:** V5.3 trades `+4.2 GB` of constant `IOAccelerator` workspace (`1.66 → 5.86 GB`) for **`1.65×–2.88×` faster prefill** (`618 tok/s @ 500K`). On **`>= 48 GB` Macs**, V5.3 is strictly dominant; on **`32 GB` Macs**, keeping **V5.2 (`L=256`)** frees `+4.2 GB` for `256K` context!
2. **Decode = Bandwidth, Prefill = Matrix Compute:** Upgrading from M3 Max (`400 GB/s`) → M4 Max (`546 GB/s`) lifts decode by `+36%` (`63 → 85 tok/s`); upgrading to M3 Ultra (`819 GB/s`) nearly doubles decode (`~118 tok/s`); upgrading to **M5 Max (`apple10` NAX + `614 GB/s`)** is the true inflection point for **long-context prefill** (`~1,768 tok/s` live / `~1.2 min` for `128K` once `MPP` FP4/FP8 NAX activates).
3. **Project KV Snapshots break the cold-prefill wall on ANY Mac:** Even on an M3 Max or M4 Pro, saving a `128K` repo KV snapshot (`2.49 GB`) turns a `4–6 minute` cold start into a **`0.44–1.20 s` instant resume** (`203×–540×` faster)!
