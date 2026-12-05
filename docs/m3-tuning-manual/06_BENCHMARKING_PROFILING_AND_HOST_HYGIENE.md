# 06 — Benchmarking, Hardware Profiling, Host Hygiene & `O(1)` Swift Plumbing on M3 Max

Uncontrolled macOS benchmarks regularly lie by **`2×–4×`** due to silent thermal DVFS, hidden background swap leaks, misleading `ps` RSS numbers, or `O(N²)` host-side text parsing. Follow this exact verification protocol on M3 Max (`Mac15,9`) before trusting any optimization.

---

## 1. Honest Memory Measurement & Leaked-Swap Hunting (`footprint`, NOT `ps`!)

1. **NEVER trust `ps` RSS alone for GPU/AI processes:** `ps` misses compressed memory, swapped pages, and `IOAccelerator` GPU allocations. Always inspect live servers with:
   ```zsh
   footprint --wired --swapped -p <pid>
   sysctl vm.swapusage iogpu.wired_limit_mb
   memory_pressure -Q
   ```
   Check four exact fields: **`phys_footprint`**, **`phys_footprint_peak`**, **`IOAccelerator` (`Dirty` / `Swapped` / `Wired`)**, and **`System-wide memory free percentage`** (`>= 50%` before benchmarking!).
2. **Real Case Study (`E-048d` — Hidden `25 GB` Leaked MCP Worker):**
   During `E-048c`, host swap hit `19.15 GB` (`vm.swapusage`), causing `20.8 GB` wired MLX to stall intermittently (`v = 65–147 ms`). Running `top -l 1 -o mem -n 20 -stats pid,command,mem,cmprs` + `footprint --wired --swapped -p <pid>` instantly exposed ONE idle `0%` CPU background worker leaking **`25 GB` `Malloc Small` (`16.25 GB` swapped — 98% of all host swap!)**. Terminating it jumped free RAM to **`79%`** (`~38 GB` free) with **`0 MB` swap growth** across the entire subsequent `20.8 GB` benchmark!
   - **Pre-benchmark hygiene command:**
     ```zsh
     top -l 1 -o mem -n 15 -stats pid,command,mem,cmprs | tail -n 16
     sysctl vm.swapusage
     ```
   - **Note on cold swap:** After freeing a large leak, macOS lazily keeps sleeping pages of untouched desktop apps (`FP64 reference`, `Figma`, browser tabs) in `swapfile*`. What matters is **`0 MB` swap growth during the benchmark** and **`>= 50%` free RAM**.

---

## 2. Defeating Silent M3 Max Thermal DVFS (`1217 → 733 MHz`, `E-017` / `E-048e`)

**Critical M3 Max Trap:** AGX GPU hardware (`IVDM`) silently throttles GPU clock from **`1217 MHz` down to `~733–950 MHz`** after `~60–100 s` of continuous 100% GPU load **even while `ProcessInfo.thermalState == .nominal`**!
- Observed directly in `E-048e`: configs `#8–#11` at the end of a back-to-back 11-tier sweep saw `verify_ms` drift `+4–6 ms` (`28 → 34 ms`) purely from heat.
- **Mandatory Benchmark Protocol:**
  1. Separate **warmup (`>= 15` iterations)** from timed iterations (ensures Metal pipelines + caches are hot without counting shader compilation).
  2. Always record **`p10`, `median`, and `mean`** — never cherry-pick single peaks.
  3. Allow a **`30–60 s` cooldown** between back-to-back multi-minute sweeps, or interleave A/B configs (`A, B, A, B`) so thermal drift cannot bias one candidate.
  4. Always tag throughput with **exact domain & condition** (e.g., `fresh math`, `fresh prose`, `code_edit`, `APC turn 2`, `swap MB`) — never quote a `code_edit` N-gram burst (`128.5 tok/s`) as generic chat speed!

---

## 3. Apple Hardware Profilers & Verification Gates

| Tool / Command | What It Verifies on M3 Max |
|---|---|
| **`xcrun xctrace record --template "Metal System Trace" --attach <pid> --time-limit 10s`** | Live GPU compute duty cycle (target **`>= 85%`**, e.g., `88.6%`), compute encoder count, **`Avg CPU→GPU Latency`** (`2.31 ms` Swift vs `3.35 ms` Python), custom Metal shader execution, and thermal state. |
| **`xcrun xctrace record --template "Neural Engine" --attach <pid>`** | Proves hardware `h15c` ANE intervals (`ane-hw-intervals`) actually fired on silicon (not silently fallen back to GPU/CPU). |
| **`MLComputePlan.load(contentsOf: .mlmodelc)`** | Static placement audit for Core ML 9 (`100.0%` ANE ops, `0` fallbacks). |
| **`xcrun coreai-build inspect --io --metadata --storage --compute --ops --json <bundle>`** | Authoritative inspector for `.aimodel` / `.h15c.aimodelc` (`Netron` does NOT support CoreAI formats). |
| **`MTL_SHADER_VALIDATION=1 swift test -j 4`** | Hardware-enforced bounds checking on every custom Metal shader (`0` OOB reads/writes). |
| **`lsof -p <pid> \| grep -E 'Volumes\|Models\|coreai-cache'`** | Verifies 100% internal NVMe residency (`0` accidental external USB4 weight handles) and zero unexpected disk writes. |
| **IEEE-754 FP64 Oracle** | Independent FP64 ground truth (`SNR`, `PSNR`, `SQNR`, `maxAbs`, `cos`, `KL_fwd/JSD`) isolating compiler/framework math bugs (`> 133 dB` for exact kernels, `> 42–51 dB` for quantized KV8/LUT8). |

---

## 4. `O(1)` Swift Host Plumbing (Never Let CPU Starve a `30 ms` GPU!)

When GPU decode drops to `30–40 ms/round`, sloppy Swift host code easily adds `10–200 ms` of hidden latency:

1. **`O(1)` Anchor-Window UTF-8 Streaming Parser (`H8`, `64.2×` Speedup):**
   - **Trap:** Calling `tokenizer.decode(allGeneratedTokens)` on every SSE token is `O(N²)` — taking **`2,083 ms`** on 2,600 mixed Cyrillic/Emoji/ZWJ tokens!
   - **Fix:** Decode only a small sliding anchor window (`<= 8` tokens around the frontier) with UTF-8 continuation/ZWJ boundary preservation → **`32.5 ms` (`64.2×` faster, 100% byte-exact)**.
2. **`O(1)` 54-Bit Rolling-Hash `512K` NGram Index (`H9`, `4.38 µs` @ 100K):**
   - **Trap:** Linear backward scanning `history` for suffix matches stalls at `> 4K` context.
   - **Fix:** Pack 3-gram `(t0 << 36) | (t1 << 18) | t2` into a `UInt64` ring table (`512K` span = **`85.3×`** wider span, **`4.38 µs`** hit latency at `100K` context!).
3. **Cross-Turn APC Deduplication & `<think>`-Strip Alignment (`D-037`):**
   - Always include **both** LLM KV **and** drafter SWA-2048 ring (`dflash2Bank.dfKvSwa`) in RAM APC and disk snapshots (omitting drafter SWA collapses Turn 2+ acceptance!).
   - Deduplicate in-memory APC slots in place when two turns share `>= 256` prefix tokens (prevents RAM creep across long agent sessions: `1,859 MB` peak vs `2,360 MB`).
4. **Jitter-Free Live Telemetry HUD (`coreai-tokps.ts`):**
   - Poll `/health` on a `200 ms` timer starting on `before_agent_start` (so prefill never looks frozen), smooth live `tok/s` with `EMA (α = 0.28)` + `1,200 ms` cadence, use fixed column widths (zero horizontal terminal jitter), and surface live `host_swap_used_mb` (`sysctl vm.swapusage`) with color warning so host swap degradation is immediately visible.
