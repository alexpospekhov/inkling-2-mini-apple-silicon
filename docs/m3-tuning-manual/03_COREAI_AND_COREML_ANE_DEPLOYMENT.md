# 03 — Apple Core AI 1.0 GA & Core ML 9 ANE Deployment Playbook on M3 Max

On macOS `27.3b2` / Xcode `27.3b2`, Apple gives you **three** native inference runtimes: **Bare-Metal Metal (`mlx-swift`)**, **Apple Core AI 1.0 GA (`.aimodel` / `.h15c.aimodelc`)**, and **Core ML 9 (`.mlmodelc`)**. Knowing the exact strengths, bugs, and hidden laws of each prevents weeks of wasted debugging.

---

## 1. When to Use Which Framework on M3 Max (`48 GB`)

| Subsystem / Model | Best Runtime on M3 Max | Proven Empirical Reason |
|---|---|---|
| **Interactive `20B–70B` LLM under heavy Mac load / swap** | **Pure Swift 6.4 `CoreAI` (`V4.6` single-slot)** | Process footprint is only **`1.28–1.75 GB`** (weights stay in shared immutable CoreAI mappings), avoiding `20.8 GB` anonymous `IOAccelerator` Jetsam stalls. `51–95 tok/s` fresh (`128.5` edit). |
| **Max-Speed `20B–35B` LLM on clean RAM (`<= 32K`)** | **Pure Swift 6 Bare-Metal `mlx-swift` + Custom Metal** | Zero CoreAI `6–8 ms/rd` framework overhead + zero Law #22 `17 GB × 2` multi-slot duplication; unlocks **`81–84 tok/s` avg** (`Dynamic Top-P + DFlash 2`) + `556 t/s` prefill in ONE weight copy. |
| **Long-Context `128K–512K` LLM (`0` MLX, `0` Python)** | **Pure Swift 6.4 `CoreAI` (`V5.3/V5.4` locked `{4, 1024}`)** | `618–724 tok/s` prefill, **`500K` live certified (`17 GB` dirty, `0.0 MB` leak)**, `0.47 s` `MTLIO` 128K NVMe reload. |
| **Compact Dense Vision / OCR / Embedders / Rerankers (`<= 3B`)** | **`h15c` ANE (`CoreAI` LUT8 `.h15c.aimodelc` OR `CoreML 9` LUT8 `.mlmodelc`)** | **`18.5 / 35.9 ms`** (`3.61×–7.03×` faster than GPU), `0 MB` GPU RAM, `PSNR 51.01 dB`. **Rule (`e08`):** CoreAI does NOT automatically beat CoreML on ANE (`CoreML` grouped LUT8 beat FP16 CoreAI `3.3×` on `Qwen3-Reranker-0.6B`) — ALWAYS compress with `coreai-opt 0.5.0` LUT8/DKM and benchmark head-to-head! |

---

## 2. Exporting & Compiling `20B–70B` LLMs to Core AI on 48 GB UMA

### Environment Rules (Hard Constraints)
- Use an isolated **Python 3.12** venv on external SSD (`$HOME/Models/.venv-coreai-ga` via `/opt/homebrew/bin/uv`): `coreai-core==1.0.0`, `coreai-torch==0.4.4`, `coreai-opt==0.5.0`, **`torch==2.13.0`** (never `2.15+`), `coremltools==9.0`.
- **NEVER install `coreai-models` from PyPI** (`0.1.0` is an unrelated third-party stub — official `apple/coreai-models` is GitHub / SwiftPM only).
- **NEVER use Python 3.14** for `coremltools 9.0` (missing `libcoremlpython` wheels).

### Mandatory 4-Stage Sharding & Law #21 (`--min-deployment-version 27.3`)
1. **Peak Exporter RSS is `~3.2×` shard weight size:** A monolithic `18 GB` `.aimodel` needs `~58 GB` RSS and crashes on 48 GB UMA. Always shard into **4–6 stages** (`Embed`, `Stage0..3`, `Drafter` — each `<= 5.5 GB`), finalize with `mmap_dir`, and chain zero-copy via `ComputeStream` + `MutableViews`.
2. **Law #21 (`E-047g` — macOS 27.3b2 AOT Target-Version Law):** Compiling with `--min-deployment-version 27.0` silently omits **`+33.7 MB/stage`** of `h15c` AOT binaries — causing 16–21 s cold JIT stalls, spurious `ANECCompile FAILED` logs, and broken `L=1` entrypoints! **ALWAYS compile with:**
   ```zsh
   xcrun coreai-build compile <Stage.aimodel> \
     --platform macOS --min-deployment-version 27.3 \
     --preferred-compute gpu --architecture h15c \
     --output <Stage.h15c.aimodelc>
   ```
3. **CoreAI Custom `TorchMetalKernel` Gotchas:**
   - CoreAI `MPSRuntime.mm` compiles custom `TorchMetalKernel` shaders as **Metal 4.0** (rejecting Metal 4.1 `metal_fp8_e4m3_format` / `tensor_plane_scales` / `static_slice`) and enables `-ffast-math` (apply **Law #12** `metal::precise::tanh(clamp(...))`!).
   - Inspect compiled artifacts with `xcrun coreai-build inspect --io --metadata --storage --compute --ops --json` (`Netron` does NOT support `.aimodel`/`.aimodelc`).

---

## 3. CoreAI `3610.5.3` Critical Runtime Laws (Preventing `OOM` & `-50%` Slowdowns)

| Law | Measured Bug / Hardware Behavior | Mandatory Swift 6.4 Fix |
|---|---|---|
| **Law #13 (`E-044e`) — `ComputeStream` `+4.94 GB` Leak** | Evicting stages & recreating `MTLCommandQueue`/`ComputeStream` leaks **`+4.94 GB` `IOAccelerator` per `L=1024` reload** (`+943 MB/tier` even in V5.2!), exploding to `35 GB` swap by `128K`. | Perform at most **ONE** one-time transition (`[4,16] → [4,1024]`), then permanently lock `{4, 1024}` with **1 mid-chunk safety drain at `pass == 1`** → **`0.0 MB` `IOAccelerator` delta from `8K` to `500K`!** |
| **Law #22 (`E-047g`) — Single-Slot `17 GB` Residency Wall** | Every co-resident entrypoint (`verify4`, `verify8`, `verify16`) maps its own **`~17 GB` GPU weight residency**; keeping 2 slots resident (`34 GB > 20 GB` `dynamic_lwm`) adds **`+16..+41 ms/rd`**! | Lock interactive servers (`V4.6`) to **strict 1-slot `{L=4}`** (`warmSecondary = nil`, `warmL1 = false`) → **`+10%..+31%` live decode speedup** + `-16 s` faster boot! |
| **Law #22b (`E-047j`) — Irreversible `L=16` Residency** | Even evicting `L=4`, running `L=16` once for a long prompt, and swapping back to `L=4` **NEVER releases `L=16`'s `17 GB` GPU residency** — permanently degrading subsequent `L=4` decode by **`-39.4%`** (`66.2 → 40.2 tok/s`)! | In fixed single-slot interactive mode (`--draft-depth 3` or `7`), **NEVER** lazy-load `L=16` (`allowSecondary16 = false`, `allowBurst16 = false`). Prefill via `L=4` (or use `V5.3` `{4, 1024}` for `> 8K` workloads). |
| **Cache Relocation (`D-037`)** | `CoreAI` caches compiled MPSGraph payloads in `~/Library/Caches/coreai-cache/<build>/`. | On internal NVMe, **APFS-clone (`cp -c`, 0 extra physical disk blocks!)** precompiled payloads into local `~/Library/Caches/coreai-cache/26C5047e/<app>/` for `~4.1 s` warm boot and `0` external USB4 dependencies. |

---

## 4. Zero-Copy `h15c` ANE Vision & Background ANE Entitlement

1. **Zero-Copy `MTLBuffer` CoreAI ANE (`F1`, `SwiftRuntime` + `SwiftCoreAIOnly`):**
   - Pass `.storageModeShared` `MTLBuffer` + `ComputeStream(commandQueue:)` + pre-allocated `outputViews` directly to `AIModel(contentsOf: .h15c.aimodelc, options: SpecializationOptions(preferredComputeUnitKind: .neuralEngine))`.
   - **Measured Result:** **`18.45–24.09 ms`** (`vision_288`) / **`35.91–43.80 ms`** (`vision_512`), `1.10×` faster & `0.000000` `maxAbs` vs `NDArray`, **`PSNR = 51.01 dB`** (IEEE-754 FP64), `48/48` bit-exact VLM tokens, **`0 MB` GPU Vision RAM**!
2. **Pre-ANE Vision Stem on AMX / LUT Preprocessing:** Run the tiny `9.1 MB` FP32 ViT patch-embed stem on CPU/AMX (`4.00×` faster than scalar) with precomputed 256-entry `UInt8 -> Float` normalization LUTs (`3.61 ms` total preprocess, `H10`).
3. **Strict Sequential Execution (`Law #8`):** Execute ANE Vision **before** LLM prefill/decode starts; never run DRAM-spilling ANE graphs concurrently with GPU decode (`-45.2 GB/s` stolen by ANE QoS).
4. **macOS 27 Background ANE Entitlement (`179282606`):** Any background daemon (`HFDaemon`, launchd service) calling ANE via Core AI, Core ML, or MPSGraph **must** carry `com.apple.developer.background-tasks.continued-processing.inference`, or macOS 27 will silently stall/reject background ANE calls.
5. **Audit Placement Every Time:** Verify `.mlmodelc` with `MLComputePlan` (`100.0%` ANE ops, `0` CPU/GPU fallbacks) and confirm hardware execution live with `xctrace` `Neural Engine` (`ane-hw-intervals`).
