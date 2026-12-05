# 04 — 48 GB Unified Memory (UMA), Long-Context KV Cache & `MTLIOCommandQueue` Storage

On a **48 GB M3 Max**, memory architecture makes or breaks real-world speed far more often than raw FLOPs. A single wrong `sysctl`, a leaked background process, or a naive GPU KV allocation can turn an `82 tok/s` model into a `18 tok/s` swap disaster or instant `Code=8 OOM`.

---

## 1. Mandatory macOS UMA Configuration (`iogpu.wired_limit_mb` & Host Swap Law #17)

### 1.1 Check & Unlock Wired GPU Memory
macOS sometimes defaults `iogpu.wired_limit_mb` to `30720` (`30 GiB`) or lower, causing `kIOGPUCommandBufferCallbackErrorOutOfMemory (Code=8)` on `> 32K` contexts:
```zsh
sysctl iogpu.wired_limit_mb vm.swapusage
# Healthy target on 48 GB M3 Max:
#   iogpu.wired_limit_mb: 40960   (40 GiB — 85% of 48 GB UMA)
#   vm.swapusage: used < 2000M    (ideal: 0–1 GB active swap)
```
In Swift (`UMAGovernor`), configure MLX cache limit explicitly: **`cacheLimitMB = 2048`** (`2 GB`) — too large starves KV/OS memory; too small (`< 512 MB`) causes repeated buffer reallocations during `step=512` prefill (`--prefill-step 1024` spills the 2 GB cache and regressed `1K` prefill to `153 tok/s`, `D-020`).

### 1.2 Law #17 — `IOGPU` `dynamic_lwm` Per-Step Wiring Wall (`+37.7 ms / GiB`)
Measured directly in `E-046f`: whenever macOS has active host swap (`vm.swapusage > 0`), `debug.iogpu.dynamic_lwm = 1` lowers `IOGPU`'s auto-resident working set to **`~20 GiB`**. Every gigabyte of wired `IOAccelerator` buffers above that watermark is **unwired and re-wired on EVERY decode submit** at **`+37.7 ms / GiB`**:
- `V4.6` (`0.25 GiB` KV + `0.85 GB` IOAccel = `1.3–1.7 GB` total): **zero Law #17 tax** (`37–50 ms/rd` even under `9.5 GB` swap!).
- `V5.0` (`+4.5 GiB` IOAccel): `143.9 ms/rd`.
- `V5.2` (`+9.0 GiB` IOAccel): `309.0 ms/rd`.
- `SwiftRuntime` (`20.8 GB` wired MLX): runs cleanly (`30–35 ms/rd`) when host RAM is `>= 50%` free, but hits intermittent Jetsam pauses (`65–147 ms`) if a leaked app drives host swap to `13–19 GB`!
- **NEVER spam `DECODE_DRAIN=1/2/4` or `MTLResidencySet` over `Static-8192`:** draining worsened paging (`3.4–5.8 tok/s`), and pinning `8 × 1 GiB` + 2 slots exceeded `40 GiB` (`Code=8 OOM`).
- **Real fix:** (1) Hunt & kill leaked host RAM/swap processes (`06_BENCHMARKING...`), (2) use **Dual-Profile Deployment** (`V4.6` `1.3 GB` for `<= 8K` interactive; `V5.3` `{4, 1024}` for `32K–512K`; `SwiftRuntime` `20.8 GB` when host RAM is clean).

---

## 2. Long-Context KV Cache Engineering (`8K → 512K` on 48 GB UMA)

### 2.1 Hybrid SWA + Paged `Q8` Global KV Budget (`19.14 MB / 1K`)
On hybrid models (like `Inkling-2-Mini`: 40 SWA `W=1024` + 8 Global layers):
- **Keep SWA layers in `BF16`:** Total size is fixed (`~168 MB` regardless of context length!) — zero reason to quantize SWA.
- **Quantize ONLY Global layers to group-32 uniform `KV8` (`int8 + fp16` scale)** past `--kv8-threshold 8192`:
  - Exact footprint: **`19,136 B / tok` (`19.14 MB / 1K`)** → `128K = 2.34 GiB`, `256K = 4.67 GiB`, **`512K = 9.34 GiB`** (`499,707` tokens certified live on this 48 GB Mac at `17.0 GB` dirty `phys_footprint`!).
  - **Direct `KV8` Flash Relative Prefill (`Inkling2PrefillKernels.swift`):** Attend directly over `int8 + fp16` KV pages (`0 B` dequant temp allocation, `2×` less K/V DRAM traffic, `> 42 dB` SNR, `48K` needle at `607.4 t/s` prefill / `32.3 t/s` decode!).
  - **Dense Exact vs Sparse (`Quest` / `XAttention`):** Run **100% Exact Dense `Q8`** through `128K`, and switch to `Quest TopK108` / `XAttention stride=8` above `128K` (`6/6` auto needles + `3/3` exact needles + `500K → 32K` deep recall PASS!).

### 2.2 Law #15 — Sparse-Paged Virtual `MTLBuffer` Residency Wall (`59×` Slower on GPU!)
**Counterintuitive M3 Max Discovery (`E-045b` — FALSIFIED GPU KV-Commit!):**
- For `512K` context (`Static-8192`: `8 × 1.00 GiB` virtual `kvGlobQ8` buffers backed by `vm_allocate` + `makeBuffer(bytesNoCopy:)` — `0 B` dirty until touched!), binding all 8 banks in 1 `MTLCommandBuffer` forces `IOGPU` to wire **`8.00 GiB`** simultaneously just to scatter `16 MB` of new KV pages → instant **`Code=8 OOM`**!
- Splitting to 1 `MTLCommandBuffer` per bank avoided OOM, but exploded commit time **`12.25 ms → 722.45 ms` (`59.0×` SLOWER!)** because `IOGPU` wires/unwires `1.00 GiB` per submit!
- **Optimal M3 Max Solution:** Commit sparse-paged `512K` KV on **8 ARM64 P-CPU cores** (`DispatchQueue.concurrentPerform`) using **page-outer pointer loops** (NEVER single-core `Dictionary[pp]!` lookups — `33.5M` dict lookups cost `600 ms/chunk` in `E-044d`!). The ARM64 MMU demand-faults **only the `16 MB` touched pages in `12.25 ms`** (`59×` faster than GPU!).

---

## 3. Hardware `MTLIOCommandQueue` DMA & Storage Physics (`Law #16`, `E-045c`)

### 3.1 Multi-GB KV Snapshots: `0.47 s` Internal NVMe / `0.81 s` USB4 (`-2.56 GB` RAM!)
Never load `2–5 GB` KV snapshots or model shards with POSIX `Data(contentsOf:)` or `read()`:
1. **Darwin `2 GiB` (`INT32_MAX`) Syscall Cap (`E-044e`):** macOS `Darwin.read()` / `write()` returns `EINVAL` whenever `count >= 2 GiB` (`128K = 2.61 GB`, `256K = 4.80 GB`)! Always stream POSIX writes in **64-MiB `F_NOCACHE` chunks**.
2. **Hardware `MTLIOCommandQueue` Direct-to-`MTLBuffer` DMA (`Law #16`):** Open file via `device.makeIOHandle(url:)`, create a `.concurrent` `.high` priority `MTLIOCommandQueue`, and issue sliced `loadBuffer(...)` reads directly into `.storageModeShared` `MTLBuffer`s (`0` CPU copies, `0` temporary heap!):
   - **External USB4 SSD (`2.61 GB`, `128K`):** POSIX `F_NOCACHE` `1,201.7 ms` (`2,607 MB` heap spike) → **`MTLIO DMA` `812.3 ms` (`0.81 s`, `1.48×`, `3.31 GB/s`, `290 MB` heap = `-2.56 GB` RAM saved!)**.
   - **Internal MacBook NVMe (`2.61 GB`, `128K`):** POSIX `F_NOCACHE` `1,158.8 ms` (CPU `Data` malloc masked NVMe's `2×` speed!) → **`MTLIO DMA` `469.6 ms` (`0.47 s`, `2.47×`, `5.96 GB/s`, `875×` faster than `410.7 s` cold prefill, `4.88 ms` APC TTFT!)**.

### 3.2 Internal NVMe vs External USB4 SSD Rules
- **Once weights are resident in UMA:** Storage speed has **`0.0%` effect** on decode or prefill `tok/s`.
- **Where internal NVMe (`~6 GB/s`) wins:** Cold model boot, CoreAI MPSGraph cache hits (`~/Library/Caches/coreai-cache/` APFS-cloned via `cp -c`, `0` extra blocks), zero USB4 disconnect risk, and `1.73×` faster `MTLIO` KV snapshot reloads (`0.47 s` vs `0.81 s`). Keep archives, Python venvs, and inactive models on `/Volumes/EXTERNAL_SSD` (`USB4 SSD`) and mirror only the active daily production bundle (`~18 GB`) to internal NVMe (`>= 20+ GiB` free headroom on `/`).
