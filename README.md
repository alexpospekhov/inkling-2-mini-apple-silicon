# Inkling-2-Mini for Apple Silicon

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-2563EB?style=flat-square" alt="Apache 2.0 License"></a>
  <img src="https://img.shields.io/badge/Swift-6.4-F97316?style=flat-square&logo=swift&logoColor=white" alt="Swift 6.4">
  <img src="https://img.shields.io/badge/platform-Apple%20Silicon-111827?style=flat-square&logo=apple&logoColor=white" alt="Apple Silicon">
  <a href="https://huggingface.co/collections/alexpospekhov/inkling-2-mini-for-apple-silicon-6b0c0d29294d30cac49efa8d"><img src="https://img.shields.io/badge/Hugging%20Face-Weights%20(SHA256)-F59E0B?style=flat-square" alt="Hugging Face Model Collection"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#pure-core-ai">Pure Core AI</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="COMPONENTS.md">Reusable modules</a> ·
  <a href="ARTICLE.md">Technical write-up</a> ·
  <a href="docs/APPLE_SILICON_26_HARDWARE_LAWS.md">29 laws</a>
</p>

---

Two native Swift 6.4 runtimes for [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), a 26.4B-parameter looped reasoning and vision Mixture-of-Experts model under Apache-2.0, with zero Python at runtime. Both builds keep all 128 experts untouched in their original NVFP4 weights on layers 0 to 19 and MXFP8 weights on layers 20 to 23, quantize dense projections to Q8 at KL 0.0027 versus BF16, and run the 318M Vision ViT in LUT8 on the Neural Engine.

- **[Pure Apple Core AI build](https://huggingface.co/alexpospekhov/Inkling-2-Mini-Apple-Silicon-CoreAI)** (M3 Max, macOS 27.3 Beta 2+): 9.7 MB Swift binary linking Apple Core AI, Core ML, and Metal with zero external ML frameworks. Runs at **68.8 tok/s** lossless on Beta 2 (66.4 tok/s on Beta 3), scores **83.3% (25/30)** on MathArena AIME 2026 at 63.4 tok/s median, and holds **2.4 to 2.9 GB** dirty process RAM while 18.6 GB of AOT weights stay in clean file-backed SSD pages.
- **[Universal Swift 6 + mlx-swift build](https://huggingface.co/alexpospekhov/Inkling-2-Mini-Apple-Silicon-MLX)** (any 32 GB+ Apple Silicon Mac, macOS 15+): combines [ml-explore/mlx-swift](https://github.com/ml-explore/mlx-swift) with 43 custom Metal kernels. Runs at **65.7 tok/s** lossless top-8 or **76.3 tok/s** mean and **95.4 tok/s** JSON with opt-in Dynamic Top-P, scores **80.0%** on AIME 2026 and **95.6%** on GSM8K, and scales to **768K** sparse context at **52.5 tok/s**.

https://github.com/user-attachments/assets/54fbe0cd-2729-40b8-a0e8-0436a9ef7056

*Live M3 Max recording: Pure Apple Core AI running a local coding agent and Neural Engine vision with zero Python and under 3.4 GB dirty RAM.*

<p align="center">
  <img src="./charts/v2_hero_frontier_dashboard.png" width="100%" alt="M3 Max 48 GB measurements: decode progression, 128K to 768K prefill and decode, dirty RAM vs speed, and SSD snapshot reload">
</p>

### Which build to use

| Build | Target | Decode (tok/s) | Dirty RAM (GB) |
| --- | --- | ---: | ---: |
| SwiftRuntime (recommended) | M2 to M5, macOS 15+ | 65.7 lossless / 95.4 JSON | 20.8 to 34.8 |
| Pure Apple Core AI | M3 Max h15c, macOS 27.3+ | 66.4 to 68.8 lossless | 2.4 to 6.8 |
| Upstream mlx-vlm 0.8.2 + DSpark | Dec 2026 Python MLX | 21.8 plain / 31.5 DSpark | 21.0 |
| Stock mlx-vlm 0.6.17 | Nov 2026 Python MLX | 24.0 plain / 27.6 DSpark | 26.4 |

*Measured on one 48 GB MacBook Pro M3 Max (macOS 27.3 Beta 2 and Beta 3, Swift 6.4.4) via Apple's footprint tool. Pure Core AI keeps 18.6 GB of weights in clean file-backed SSD mmap pages that macOS can drop and re-read without writing to swap during its ~25 GB GPU working set. Upstream mlx-vlm 0.8.2 ran in default thinking mode at effort 0.9 with DSpark; our 4-domain bake-off ran effort 0.0 with DFlash 2 Tree width 6.*

## Quickstart

`SwiftRuntime` runs on macOS 15 or newer across M2, M3, M4, and M5 Macs with at least 32 GB unified memory (48 GB for 512K to 768K context).

```zsh
# 1. Clone and build SwiftRuntime (Xcode / Swift 6)
git clone https://github.com/alexpospekhov/inkling-2-mini-apple-silicon
cd inkling-2-mini-apple-silicon/SwiftRuntime && swift build -c release -j 6

# 2. Download and verify weights (20.07 GB)
hf download alexpospekhov/Inkling-2-Mini-Apple-Silicon-MLX --local-dir ./inkling2-mlx
(cd ./inkling2-mlx && shasum -a 256 -c SHA256SUMS)

# Optional DFlash 2 drafter for Tree-W6 speeds (to skip this download, replace
# --dflash2/--tree flags below with: --dspark ./inkling2-mlx/dspark_q4.safetensors)
hf download incoai/Inkling-2-Mini-DFlash2 --local-dir ./dflash2

# 3. Serve lossless OpenAI-compatible API on :8070
# Add --moe-dyn-p 0.85 --moe-min-k 4 for balanced lossy speed (76.3 mean / 95.4 JSON)
# For 512K-768K on 48 GB Macs, run first: sudo sysctl iogpu.wired_limit_mb=40960
.build/release/inkling2-apple serve \
  --model ./inkling2-mlx \
  --dflash2 ./dflash2/model.safetensors \
  --tree --tree-temp 3.0 --draft-depth 5 \
  --vision-stem ./inkling2-mlx/coreai-ane-vision/vision_stem_fp32.safetensors \
  --vision-ane ./inkling2-mlx/coreai-ane-vision/Inkling2VisionANE.mlmodelc \
  --kv8-threshold 16384 --quest-budget 256 --port 8070
```

On M3 Max running macOS 27.3+, pass `--vision-ane ./inkling2-mlx/coreai-ane-vision/Inkling2VisionANE.h15c.aimodelc` for 18.5 ms single-crop Vision on the Neural Engine.

<details>
<summary>Build and run Pure Apple Core AI (M3 Max h15c, macOS 27.3 Beta 2+, zero MLX)</summary>

```zsh
cd SwiftCoreAIOnly && swift build -c release -j 6
hf download alexpospekhov/Inkling-2-Mini-Apple-Silicon-CoreAI --local-dir ./inkling2-coreai
(cd ./inkling2-coreai && shasum -a 256 -c SHA256SUMS)

sudo sysctl iogpu.wired_limit_mb=40960
.build/release/inkling2-coreai serve \
  --coreai-dir ./inkling2-coreai/coreai-h15c \
  --tokenizer-dir ./inkling2-coreai/tokenizer \
  --vision-stem ./inkling2-coreai/coreai-ane-vision/vision_stem_fp32.safetensors \
  --vision-ane ./inkling2-coreai/coreai-ane-vision/Inkling2VisionANE.h15c.aimodelc \
  --port 8070 --draft-depth auto --long-context-mode auto
```

*M2, M4, and M5 owners on macOS 27.3+ can re-export natively from the MLX weight repo and DFlash 2 using Python 3.12, Apple Core AI exporter packages, and `python3 exporters/25a_export_coreai_v49_tree_w6.py --arch auto --weights-dir ./inkling2-mlx --dflash2-dir ./dflash2`.*

</details>

<details>
<summary>Bake a 512K KV8 + Quest snapshot once and reload from SSD in 3.08 s</summary>

```zsh
# Bake once (~13.4 min at 655 tok/s, writes 9.57 GB KV8 + Quest index)
.build/release/inkling2-apple bench \
  --model ./inkling2-mlx \
  --context-len 524288 --kv8-threshold 0 --quest-budget 256 \
  --snapshot ./snapshots/512k_kv8

# Reload from SSD and stream live response in 3.08 s TTFT (3.11 GB/s, 0 B swap)
.build/release/inkling2-apple generate \
  --model ./inkling2-mlx \
  --dflash2 ./dflash2/model.safetensors \
  --tree --tree-temp 3.0 --draft-depth 5 \
  --kv8-threshold 0 --quest-budget 256 --stream \
  --load-snapshot ./snapshots/512k_kv8 \
  --prompt "What is the exact passkey buried in this 512K document?"
```

</details>

## Benchmarks

### Long-context scaling (SwiftRuntime Quest-256, 64-token pages)

| Context | Prefill (tok/s) | Decode (tok/s) | Footprint (GiB) | Passkey @ 50% |
| ---: | ---: | ---: | ---: | :---: |
| 128K | 656.1 | 50.0 | 22.0 | PASS |
| 512K | 654.7 | 47.2 | 28.6 | PASS |
| 768K | 651.8 | **52.5** | 32.4 | PASS |

*All three runs recorded 0 B process swap on a 48 GB Mac with `iogpu.wired_limit_mb=40960` (32.4 GiB in footprint equals 34.8 GB decimal: 20.8 GB weights plus 14.0 GB INT8 KV and Quest index; host swap sat at 7.0 GB at 768K). Quest-256 attends to the top 256 pages per head, or 16,384 active tokens, plus the exact tail; recall was checked on a single synthetic passkey, not multi-hop RULER. Reloading a 2.61 GB 128K snapshot via MTLIOCommandQueue DMA takes 0.47 s on internal NVMe (5.96 GB/s pure I/O).*

### Pure Core AI Virtual-Quest (0 MB GPU KV growth)

Virtual-Quest stores global KV history outside Core AI in demand-paged CPU INT8 memory and packs sink, top-180 Quest pages, and tail into the unmodified 16K Core AI buffer:

| Context | Prefill (tok/s) | Decode (tok/s) | Dirty RAM (GB) | Passkey @ 50% |
| ---: | ---: | ---: | ---: | :---: |
| 44K (linear b=3) | 393.9 | 55.3 | 3.53 | PASS |
| 128K (linear b=3) | 315.5 | 44.3 | 5.35 | PASS |
| 205K (Tree-W6) | 383.5 | 45.4 | 6.84 | PASS |
| 256K (linear b=3) | 349.5 | 22.2 | 8.12 | PASS |

*At 205K on the shipped Tree-W6 build, cold prefill took 8.9 minutes and the extra ~4.4 GB of dirty RAM holds the CPU INT8 KV pool with zero GPU KV growth. Beyond 205K, CPU page refresh overhead hits 266.8 ms and drops decode to 22.2 tok/s at 256K. The 318M Vision ViT runs on ANE LUT8 in 18.5 ms at 320x320, 35.9 ms at 480x320, 177 to 181 ms for full multi-tile photos, and 0.0 ms on cached follow-up turns.*

<details>
<summary>Per-domain decode breakdown (direct SSE vs live 7-tool coding agent)</summary>

**Direct OpenAI SSE (effort 0.0; upstream mlx-vlm 0.8.2 ran default thinking mode at effort 0.9 with DSpark):**

| Domain | SwiftRuntime lossless W=6 | SwiftRuntime dynP85 W=6 | Pure Core AI Tree-W6 | Upstream mlx-vlm 0.8.2 + DSpark |
| --- | ---: | ---: | ---: | ---: |
| JSON (tok/s) | 85.7 | **95.4** | 82.5 | 31.2 |
| Math (tok/s) | 79.2 | **91.3** | 77.4 | 41.8 |
| Swift code (tok/s) | 48.7 | 64.4 | **70.6** | 29.6 |
| Russian prose (tok/s) | 49.0 | **54.0** | 44.6 | 23.4 |

*Pure Core AI averaged 68.8 tok/s on macOS 27.3 Beta 2 and 66.4 tok/s on Beta 3. SwiftRuntime Dynamic Top-P averages 76.3 tok/s across these four domains at KL 0.113 and 95.3% top-1 match versus lossless top-8.*

**Live 7-tool coding agent (effort 0.25, ANE photo read, Multimodal APC; SwiftRuntime dynP85 vs Pure Core AI lossless):**

| Workload (6-turn session) | SwiftRuntime dynP85 (20.8 GB) | Pure Core AI (2.9 to 3.8 GB dirty) |
| --- | ---: | ---: |
| Swift 6 actor RingBuffer | 67.4 avg / 85.1 peak | 63.3 avg / 74.2 peak |
| Math expression | 80.7 avg / 81.8 peak | 54.9 avg / 59.5 peak |
| File read tool + photo (ANE) | 49.6 avg / 95.3 peak | 41.2 avg / 73.9 peak |
| Post-photo JSON (Multimodal APC) | 77.3 avg / 80.3 peak | 64.5 avg / 66.4 peak |

</details>

### Official full-split accuracy (lossless top-8)

| Runtime | Benchmark | Split | Exact match | Median (tok/s) |
| --- | --- | --- | ---: | ---: |
| Pure Apple Core AI | MathArena/aime_2026 | Full 30/30 | 83.3% (25/30) | 63.4 |
| SwiftRuntime | MathArena/aime_2026 | Full 30/30 | 80.0% (24/30) | 63.8 |
| SwiftRuntime | openai/gsm8k | Full 1,319/1,319 | 95.6% (1,261/1,319) | 82.4 |

*Greedy decoding in strictly lossless top-8 mode with 0 runtime errors across 1,379 evaluations; full traces live in [benchmarks/](benchmarks/). AIME ran at effort 0.85 and 16K max tokens, where every miss on both builds hit the 16K cap before finishing; GSM8K ran at effort 0.25 and 1,024 max tokens.*

<p align="center">
  <img src="./charts/v2_benchmark_accuracy_parity.png" width="100%" alt="Official full-split benchmark verification on M3 Max: Pure Core AI AIME 2026 83.3%, SwiftRuntime AIME 2026 80.0%, and GSM8K 95.6%">
</p>

## Pure Core AI

`SwiftCoreAIOnly` compiles into a 9.7 MB native Swift binary linking Apple Core AI, Core ML, Metal, Accelerate, ImageIO, Foundation, and [huggingface/swift-transformers](https://github.com/huggingface/swift-transformers) for tokenization. Pre-compiled M3 Max weights ship in [alexpospekhov/Inkling-2-Mini-Apple-Silicon-CoreAI](https://huggingface.co/alexpospekhov/Inkling-2-Mini-Apple-Silicon-CoreAI) (19.67 GB download).

Getting a 26.4B 128-expert MoE running fast in Core AI required 4-stage AOT sharding under 19 GB export RSS, 13 fused custom Metal kernels (`TorchMetalKernel`) preserving exact NVFP4/MXFP8 expert bytes above 61.5 dB SNR, external shared KV buffers, and workarounds for three runtime bugs filed directly with Apple:

- **[apple/coreai-models#588](https://github.com/apple/coreai-models/issues/588):** Passing `--min-deployment-version 27.0` to `coreai-build` on macOS 27.3 silently omits the compiled MPSGraph specialization, dropping speed 2.2x to 3.5x and causing NaN on single-token steps. Pinning 27.3 restores full speed and parity.
- **[apple/coreai-models#586](https://github.com/apple/coreai-models/issues/586):** Sharing one `MTLCommandQueue` across cold prefill and verify pins 17.5 GB of graphics residency per entrypoint and triggers kernel GPU OOM faults above 42 GB. Refreshing the queue after prefill cut OOM faults from 1,578 to 0 and graphics residency from 42.6 GB to 24.9 GB; repeated cold prompts of 768+ uncached tokens still leak ~1.0 GB per cycle until Apple patches Core AI.
- **[apple/coreai-models#587](https://github.com/apple/coreai-models/issues/587):** `CustomMetalKernelOpHandler` allocates a fresh `MTLTensor` wrapper per custom op, spending 33.5 ms per 50 ms verification round on CPU encoding. Fixing that path lifts Pure Core AI toward its ~78 tok/s GPU ceiling.

## Architecture

Inkling-2-Mini loops layers 6 to 17 three times per token, running 24 physical layers across 48 logical visits. Only 8 visits use global attention while the remaining 40 use a fixed 1,024-token sliding window, letting symmetric INT8 global KV plus Quest-256 fit 768K tokens in 14.0 GB of KV memory alongside 20.8 GB of weights.

<p align="center">
  <img src="./assets/readme/architecture-5engines.svg" width="100%" alt="Five-engine Apple Silicon partition: Metal GPU for 48 LLM visits and DFlash 2, h15c ANE for 318M ViT vision, 8P-CPU MMU for sparse KV commits, MTLIO DMA for SSD snapshots, and AMX for the vision patch stem">
</p>

## Reusable modules and documentation

- [COMPONENTS.md](COMPONENTS.md): inventory of 43 `MLXFast` Metal kernels, 13 fused Core AI `TorchMetalKernel` ops, `MetalFastIO.swift` (86-line NVMe DMA), Dynamic Top-P router, and Direct-KV8 + Quest kernels.
- [ARTICLE.md](ARTICLE.md): full technical write-up covering Core AI constraints, 768K context, M3 Max bandwidth rooflines, and rejected experiments.
- [tools/](tools/): standalone 400 GB/s DRAM probe (361 to 376 GB/s sustained on M3 Max), `MLComputePlan` ANE auditor, and GPU/ANE contention test.
- [oracles/verify_fp64_reference.py](oracles/verify_fp64_reference.py): zero-dependency NumPy FP64 verification of the 48 GB UMA model and KV8/Quest retrieval.
- [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md) (133 experiments, 31 rejected), [docs/DECISION_LOG.md](docs/DECISION_LOG.md), [docs/APPLE_SILICON_26_HARDWARE_LAWS.md](docs/APPLE_SILICON_26_HARDWARE_LAWS.md) (29 hardware laws), and [docs/m3-tuning-manual/](docs/m3-tuning-manual/).

## Limitations and rejected ideas

- Pre-compiled Core AI `.h15c.aimodelc` bundles target Apple M3 Max on macOS 27.3 Beta 2+ only (tested on 48 GB M3 Max; 16 to 24 GB Macs cannot hold the ~25 GB active working set without SSD paging). Cached multi-turn deltas under 768 uncached tokens hold 0.0 MB drift, while repeated cold prompts of 768+ tokens still grow dirty memory by ~1.0 GB per cycle ([apple/coreai-models#586](https://github.com/apple/coreai-models/issues/586)).
- Quest-256 and Virtual-Quest are approximate sparse attention verified on a single synthetic passkey, not multi-hop RULER; Virtual-Quest drops to 22.2 tok/s at 256K.
- Post-hoc Pass-3 loop early exit failed verification: even top-10% confidence tokens at p >= 0.99 had KL 0.175 and 4.2% top-1 errors.
- Running an autoregressive drafter on the Neural Engine concurrently with GPU decode stole 13.4% of unified memory bandwidth from the GPU; 4-bit KV values and Q4 attention output projections lost badly to symmetric Q8 in offline FP64 checks.

## License and credits

Apache-2.0. Built on [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), [incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2), [z-lab/dflash](https://github.com/z-lab/dflash), [ml-explore/mlx-swift](https://github.com/ml-explore/mlx-swift), [ml-explore/mlx-swift-lm](https://github.com/ml-explore/mlx-swift-lm), [huggingface/swift-transformers](https://github.com/huggingface/swift-transformers), and [apple/coreai-models](https://github.com/apple/coreai-models).
