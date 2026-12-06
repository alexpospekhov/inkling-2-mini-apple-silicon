# Running Inkling-2-Mini on Mac: 68.8 tok/s & 83.3% AIME in Pure Apple Core AI

<video src="https://huggingface.co/alexpospekhov/Inkling-2-Mini-Apple-Silicon-CoreAI/resolve/main/visuals/02_pure_coreai_v49_live_pi_vision.mp4" autoplay muted loop playsinline width="100%"></video>

*Live recording on M3 Max 48 GB: Pure Apple Core AI running the Pi coding agent and Neural Engine vision with zero Python and under 3.4 GB dirty RAM.*

I have been an Apple user since 2004 and involved in iOS development since the first iPad. Apple Silicon puts unified memory across CPU, GPU, and Neural Engine next to a fast NVMe SSD in one quiet laptop, while most local AI tooling still treats a Mac like a smaller Linux CUDA box running Python inference loops.

Many engineers outside the Apple ecosystem still miss what changed in 2026. At [WWDC in June](https://developer.apple.com/videos/play/wwdc2026/324/), Apple opened up [Core AI](https://developer.apple.com/documentation/CoreAI) (its successor to Core ML) and shipped it publicly with macOS 27 in September: the same on-device inference framework behind Apple Intelligence, now available to third-party apps. Along with [coreai-torch](https://apple.github.io/coreai-torch) PyTorch conversion, Xcode profiling, and custom Metal GPU kernels, developers can run both small vision models and large agentic LLMs locally inside native Mac and iOS apps.

Before this project, I ported NVIDIA PhysicsNeMo and Earth-2 aerodynamics and weather models to Apple Silicon in [coreml-physicsnemo](https://github.com/alexpospekhov/coreml-physicsnemo). That port proved two things: custom Metal kernels inside Core AI graphs can replace unsupported CUDA ops without losing accuracy, and Apple's Neural Engine handles static dense models well while large dynamic workloads belong on the GPU under unified-memory limits.

Next, I wanted to test a large sparse language model. Apple's reference examples in [apple/coreai-models](https://github.com/apple/coreai-models) cover 1B to 8B models so far, so I took Thinking Machines Lab's [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), a 26.4B-parameter reasoning and vision Mixture-of-Experts model with 3.4B active parameters per token across 128 experts and a 3-pass looped core, and rebuilt it natively on one 48 GB MacBook Pro M3 Max with zero Python at runtime.

I shipped two open-source builds in the [Inkling-2-Mini Apple Silicon Collection](https://huggingface.co/collections/alexpospekhov/inkling-2-mini-for-apple-silicon-6b0c0d29294d30cac49efa8d), with full Swift 6 source in the [GitHub repository](https://github.com/alexpospekhov/inkling-2-mini-apple-silicon), each serving a different goal. The **[Pure Apple Core AI build](https://huggingface.co/alexpospekhov/Inkling-2-Mini-Apple-Silicon-CoreAI)** (M3 Max, macOS 27.3 Beta 2+) uses zero external ML frameworks so weights map straight from SSD at 2.4 GB dirty RAM. The **[Universal Swift 6 + mlx-swift build](https://huggingface.co/alexpospekhov/Inkling-2-Mini-Apple-Silicon-MLX)** targets any 32 GB+ Apple Silicon Mac on macOS 15+, pairing [ml-explore/mlx-swift](https://github.com/ml-explore/mlx-swift) with 43 custom Metal kernels to reach 768K sparse context.

On full Hugging Face benchmark splits in strict lossless top-8 mode, Pure Core AI scored **83.3% (25/30)** on [MathArena AIME 2026](https://huggingface.co/datasets/MathArena/aime_2026) at 63.4 tok/s median while holding 2.7 to 2.9 GB dirty process RAM, with weights clean-mapped from SSD, over 66 minutes and 237,546 tokens. The universal Swift 6 build scored **80.0% (24/30)** on AIME 2026 and **95.6% (1,261/1,319)** on [GSM8K](https://huggingface.co/datasets/openai/gsm8k) at 82.4 tok/s median.

| Runtime path | Decode (tok/s) | Dirty RAM (GB) | Max context |
| --- | ---: | ---: | ---: |
| Upstream mlx-vlm 0.8.2 (plain) | 21.8 | 21.0 | 1M config* |
| Upstream mlx-vlm + DSpark | 31.5 | 21.0 | 1M config* |
| Pure Core AI (M3 Max, 27.3b2/b3) | 66.4 to 68.8 | 2.4 to 2.9* | 205K sparse |
| Swift 6 + mlx-swift (lossless top-8) | 65.7 | 20.8 | 768K sparse |
| Swift 6 + mlx-swift (Dynamic Top-P) | 76.3 (95.4 JSON) | 20.8 | 768K sparse |

*Baseline note: Pure Core AI measured 68.8 tok/s on macOS 27.3 Beta 2 and 66.4 tok/s on Beta 3; its 18.6 GB of LLM weights stay in clean file-backed SSD mmap pages (evictable without writing to swap during its ~25 GB GPU working set). Upstream mlx-vlm 0.8.2 ran in default thinking mode at effort 0.9 with DSpark, while my 4-domain bake-off used effort 0.0 with DFlash 2 Tree width 6 and Hybrid N-Gram. AIME and GSM8K ran strictly in lossless top-8 mode; long context was not benchmarked on upstream mlx-vlm.*

In both builds, all 128 experts across all 24 layers stay untouched in their original NVFP4 weights on layers 0 to 19 and MXFP8 weights on layers 20 to 23. Dense projections for embeddings, attention, and the output head are quantized from BF16 to symmetric Q8 with group size 64 at KL 0.0027 versus BF16. The Vision ViT runs in Core AI LUT8 on the Neural Engine, and the separate [DFlash 2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) speculative drafter runs in Q4 without altering the target model's output distribution.

## Running Inkling-2-Mini in Apple Core AI on macOS 27.3

When you run Inkling-2-Mini in Python with mlx-vlm, macOS reports roughly 21 GB of dirty process memory in footprint (around 20 GB of wired GPU memory for weights and buffers). On a 128 to 512 GB Mac Studio that barely registers, while on a 36 to 48 GB MacBook running everyday apps it forces macOS to swap dirty memory to disk. Ollama, LM Studio, and llama.cpp use memory mapping by default on macOS, though they do not run Core AI bundles or native NVFP4/MXFP8 weights without re-quantizing to GGUF.

Apple Core AI on macOS 27.3 maps compiled read-only model bundles straight from NVMe as clean file-backed OS pages. My Pure Core AI server holds **2.4 to 2.9 GB** of dirty process RAM while the 18.6 GB of LLM weights (19.7 GB total with drafter and vision) sit in clean memory-mapped pages. Active GPU execution still touches roughly 25 GB of graphics working set, and the difference is reclaimability: unlike mlx-vlm's 21 GB of dirty memory, macOS can drop those 18.6 GB of clean weight pages under pressure and re-read them from NVMe without writing to swap. Under 15.4 GB of host swap pressure, the server process itself saw 627 to 1,147 MB swapped while holding 66 to 69 tok/s.

Getting a 26.4B 128-expert MoE to compile and run fast in Apple's new framework meant working through five undocumented constraints:

**1. Four-stage sharding under 48 GB RAM.** Exporting one monolithic 18 GB model peaks around 58 GB of host RAM and crashes during conversion. Splitting the 24 physical layers across four stages of 3.4 to 5.9 GB keeps export RSS under 19 GB while chaining all 48 looped layer visits on a single zero-copy ComputeStream.

**2. Untouched NVFP4 and MXFP8 via custom Metal kernels.** Apple's built-in quantized gather path rejected the upstream formats or dropped layer SNR to 14 dB. Wrapping exact blockwise dequantization inside 13 fused TorchMetalKernel ops in the shipped Core AI build kept layer SNR above 61.5 dB with zero expert requantization.

**3. Silent AOT specialization drop when passing 27.0.** Passing --min-deployment-version 27.0 to coreai-build on macOS 27.3 silently omits the compiled MPSGraph specialization file. Inference still runs, falling back to a path that is 2.22x to 3.5x slower and emits NaN values on single-token steps. Leaving the deployment target at the 27.3 default restores full speed and parity. I filed this as [apple/coreai-models#588](https://github.com/apple/coreai-models/issues/588).

```zsh
# Broken on macOS 27.3: silently omits specialized_model_0.mpsgraph
xcrun coreai-build compile model.aimodel --platform macOS \
  --architecture h15c --min-deployment-version 27.0

# Working: omit the flag or pin 27.3 so AOT specialization is emitted
xcrun coreai-build compile model.aimodel --platform macOS \
  --architecture h15c --min-deployment-version 27.3
```

**4. Per-queue 17.5 GB graphics weight pin and kernel OOMs.** Switching between two entrypoints such as cold prefill and speculative verify pins roughly 17.5 GB of graphics residency inside the active Metal command queue even after releasing the inference function. Holding two entrypoints on one queue pushes wired graphics usage above 42 GB on a 48 GB Mac and triggers kernel GPU out-of-memory faults that crash terminal apps. A six-way bisection isolated the pin inside MTLCommandQueue. Refreshing the queue after cold prefill and moving drafter work to a separate queue cut kernel OOM faults from **1,578 to 0** and dropped graphics working set from 42.6 GB to 24.9 GB. One caveat remains inside Core AI (build 3610.5.4): cached multi-turn follow-ups under 768 uncached tokens stay flat at 0.0 MB drift, while repeated cold prompts of 768+ tokens that re-trigger prefill still leak roughly +1.0 GB per cycle until Apple patches the runtime. I filed the reproducer as [apple/coreai-models#586](https://github.com/apple/coreai-models/issues/586).

**5. CPU encode overhead across 920 custom Metal ops.** Instruments Time Profiler and OSSignposter showed that a 50 ms verification round spends **33.5 ms** on CPU encoding inside CustomMetalKernelOpHandler by allocating a fresh MTLTensor wrapper per custom kernel op, with 16.5 ms of trailing GPU wait after CPU encoding finishes. Because the lossless GPU roofline itself is roughly 44 ms for verification plus 6 ms for drafting, fixing that CPU allocation path would lift Pure Core AI's 4-domain lossless average from 66 to 69 tok/s up toward its **~78 tok/s** GPU ceiling without touching a single weight. I filed the trace as [apple/coreai-models#587](https://github.com/apple/coreai-models/issues/587).

![Hero frontier dashboard comparing Pure Core AI, Swift 6 + mlx-swift, and upstream mlx-vlm on M3 Max](https://huggingface.co/alexpospekhov/Inkling-2-Mini-Apple-Silicon-CoreAI/resolve/main/visuals/v2_hero_frontier_dashboard.png)

*Measured M3 Max decode speed, dirty RAM footprint, and long-context scaling across Pure Core AI, Swift 6 + mlx-swift, and upstream mlx-vlm 0.8.2.*

## 768K sparse context, 0.47 s NVMe reload, and where 8 CPU cores beat a 40-core GPU by 59x

Inkling-2-Mini pairs 5 sliding-window layers with every 1 global attention layer across its 3-pass looped core. Because only 8 of the 48 logical layer visits store global history, symmetric INT8 KV quantization with group-32 FP16 scales and the Quest page index stores 768K tokens in roughly **14.0 GB**. Alongside 20.8 GB of weights, the combined **34.8 GB**, or **32.4 GiB** in Apple's footprint tool, fits inside 48 GB unified memory once the GPU wired cap is raised via sysctl to 40,960 MB.

Dense attention slows down quadratically as context grows, dropping prefill to 320 tok/s at 128K. I paired direct-KV8 cooperative-tile Metal kernels with Quest 64-token page-sparse selection so prefill scales linearly. On M3 Max silicon, prefill stayed flat from 128K at **656.1 tok/s** to 512K at **654.7 tok/s** over 13.4 minutes cold, and 768K at **651.8 tok/s** over 20.1 minutes cold. Decode at 768K ran at **52.5 tok/s** with **32.4 GiB** (34.8 GB) process footprint and 0 B process swap while host swap sat at 7.0 GB.

> **Let me be clear about the tradeoff.** Quest-256 attends to the top 256 pages per head, which is 16,384 active tokens or 2.1% of 768K, plus the exact recent tail. I validated recall with a single synthetic middle-of-haystack passkey at 50% depth, hitting 100% verbatim across 128K, 512K, and 768K, because I ran out of time to run a full multi-hop RULER suite in this two-week sprint. For targeted code search, definitions, and pinpointing specific sections across large archives, Quest-256 works well. Tasks requiring simultaneous aggregation across hundreds of scattered passages need a higher --quest-budget flag and full multi-needle RULER tuning.

In Pure Core AI, large static KV allocations hit an OS driver penalty of +37.7 ms per extra GiB of wired graphics memory under host swap. To pass 16K without growing GPU memory, I built Virtual-Quest: global KV history lives outside Core AI in demand-paged CPU INT8 memory, while Swift packs the top 64-token pages per head into the unmodified 16K Core AI buffer. That reached **205K tokens** in 8.9 minutes of cold prefill with verbatim single-passkey recall at 102.5K, decoding at **45.4 tok/s** and **6.84 GB** dirty process RAM (the extra ~4.4 GB holds the 205K CPU INT8 KV pool, with zero GPU KV growth). Beyond 205K, CPU page refresh overhead grows, hitting 266.8 ms and dropping decode to 22.2 tok/s at 256K.

My biggest surprise came while optimizing page commits for my earlier Core AI external KV bank across eight 1.00 GiB virtual buffers. I expected moving the 12.25 ms CPU commit onto the 40-core GPU to drop it under 2 ms. Committing all eight buffers in one command buffer crashed immediately with GPU out-of-memory because the IOGPU driver wires the entire 1.00 GiB buffer even when only 16 MB of pages change. Splitting into one command buffer per bank avoided the crash, but stretched commit latency from **12.25 ms to 722.45 ms**, making the 40-core GPU **59.0x slower** than 8 Performance CPU cores. ARM64 CPU demand-paging touches only the modified 16 KB pages without wiring unused gigabytes.

For cold KV snapshot reloads, replacing POSIX file reads with Apple's MTLIOCommandQueue hardware DMA in an 86-line Swift helper, MetalFastIO.swift, removed both CPU copy overhead and a full RAM spike. Reading a 2.61 GB 128K KV snapshot through POSIX took **1,158.8 ms** total: 638.6 ms of flash I/O plus 520 ms of CPU heap allocation and memory copies. Streaming straight from NVMe into a shared Metal buffer cut wall time to **0.47 seconds** on internal NVMe (469.6 ms wall at 5.55 GB/s, 437.4 ms pure I/O at 5.96 GB/s, **2.47x faster**) and **0.81 seconds** on external USB4 SSD while cutting peak RAM by **2.56 GB**.

```swift
// Core DMA loop from SwiftRuntime/Sources/Inkling2AppleCore/MetalFastIO.swift
let qDesc = MTLIOCommandQueueDescriptor()
qDesc.type = .concurrent
qDesc.priority = .high
let ioQueue = try dev.makeIOCommandQueue(descriptor: qDesc)
let handle = try dev.makeIOFileHandle(url: url)
guard let buf = dev.makeBuffer(length: totalBytes, options: .storageModeShared),
      let sharedEvt = dev.makeSharedEvent() else {
    throw MetalFastIOError.ioFailed("Allocation failed")
}

let cb = ioQueue.makeCommandBuffer()
for i in 0 ..< slices {
    let off = i * baseSlice
    let len = (i == slices - 1) ? (totalBytes - off) : baseSlice
    cb.load(buf, offset: off, size: len,
            sourceHandle: handle, sourceHandleOffset: fileOffset + off)
}
cb.signalEvent(sharedEvt, value: 1)
cb.commit()
cb.waitUntilCompleted()
```

## Measuring the physical limit of M3 Max

To check how close my decode kernels sat to M3 Max's physical ceiling, I wrote a standalone Metal bandwidth probe streaming a 512 MiB buffer ten times larger than the 48 MB system-level cache, timed from GPU command-buffer timestamps. M3 Max sustained **361.0 GB/s** median and **375.9 GB/s** p10 out of its 400 GB/s LPDDR5 datasheet rating, or 90 to 94% of peak, with the remainder going to typical DRAM refresh, coherency, and display scanout overhead.

Inside a 6-token speculative verification step in lossless top-8 SwiftRuntime (44.01 ms total GPU time):

- **48 MoE expert visits (36 NVFP4 + 12 MXFP8):** **37.25 ms**, or 84.6% of the GPU step.
- **All 48 attention, short convolution, depth-mix, and norm layers combined:** **4.17 ms**, or 87 microseconds per layer visit.
- **Output head for 6 rows with SRAM-staged Q8:** **2.59 ms**, down from 3.71 ms via cooperative threadgroup staging.

Over four-fifths of every decode step is pure memory bandwidth reading MoE expert weights from DRAM. Two changes got past that limit. First, both runtimes use [DFlash 2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2), a 495M Q4 block-diffusion drafter with a constant 40 MB sliding-window cache, running width-6 best-first speculative trees to amortize one expert read across 3 to 4 verified tokens. In Pure Core AI, pairing DFlash 2 with a 54-bit O(1) n-gram index across up to 512K tokens (4.38 microseconds per lookup) pushes repetitive code-editing bursts to **128 to 183 tok/s**.

Second, in SwiftRuntime I added an opt-in Metal **Dynamic Top-P** router that stops activating tail experts once cumulative routing confidence passes 85%, with a floor of 4 experts per token. That cut the MoE step from 37.25 ms to **32.80 ms** (82.9% of a 39.56 ms verify step) and raised the four-domain Tree W=6 average (math, Swift code, JSON, and multilingual prose) from 65.7 to **76.3 tok/s**, hitting **95.4 tok/s** on JSON and **91.3 tok/s** on math.

Dynamic Top-P introduces a measurable lossy shift: KL divergence 0.113 and 95.3% top-1 match versus lossless top-8, compared to static top-6 at KL 0.121 and 90.6% top-1. All AIME 2026 and GSM8K benchmarks below ran strictly in **lossless top-8 mode**.

![Benchmark accuracy and decode speed parity across AIME 2026 and GSM8K](https://huggingface.co/alexpospekhov/Inkling-2-Mini-Apple-Silicon-CoreAI/resolve/main/visuals/v2_benchmark_accuracy_parity.png)

*Full-split Hugging Face verification in lossless top-8 mode: 83.3% AIME 2026 on Pure Core AI (25/30), 80.0% AIME 2026 (24/30) and 95.6% GSM8K (1,261/1,319) on Swift 6 + mlx-swift.*

## What failed across 133 experiments

Every hypothesis, measurement receipt, and rejected path across quantization, Metal kernels, Core AI export, speculative decoding, long-context KV, and accelerator placement is recorded in [EXPERIMENT_LOG.md](https://github.com/alexpospekhov/inkling-2-mini-apple-silicon/blob/main/docs/EXPERIMENT_LOG.md). Out of 133 runs, 31 ideas failed on silicon or in offline FP64 checks:

| Rejected idea | Measured or FP64 result | Why it failed on M3 Max |
| --- | --- | --- |
| Split decode across ANE and GPU | GPU BW fell 362 to 313 GB/s | ANE took 13.4% GPU BW + 214 us sync |
| Post-hoc Pass-3 loop early exit | KL 0.82 to 0.96; 66 to 68% | Even top-10% p>=0.99 tokens had KL 0.175 |
| Long linear draft verify (b>=7) | 33.1 vs 21.7 real experts | Extra MoE reads erased accept gains |
| 4-bit KV values & Q4 o_proj* | 22.97 dB V; 20.77 dB o_proj | 26.3x outliers; 53x worse KL than Q8 |
| GPU paged KV commit | 722 ms vs 12.25 ms CPU | IOGPU wires full 1 GiB bank per CB |

*4-bit KV values and Q4 attention o_proj were falsified in offline FP64 rate-distortion checks before writing Metal. For long linear drafting, uniform theory predicts 51.6 vs 29.1 unique experts; real 256-step traces measured 33.1 vs 21.7.*

### Where the Neural Engine wins

The first row in that table does not mean the Neural Engine is useless for LLM workloads. In [coreml-physicsnemo](https://github.com/alexpospekhov/coreml-physicsnemo) ([Hugging Face weights](https://huggingface.co/alexpospekhov/coreml-physicsnemo)), porting NVIDIA PhysicsNeMo and Earth-2 operators with zero CPU fallbacks, including GeoTransolver 29.5M in 24.9 ms and StormCast 265.7M in 170 ms across ANE and GPU, showed that rewriting dynamic scatter and complex FFTs into static contiguous layouts keeps the 16-core ANE fast without ejecting to CPU.

The same split holds inside Inkling-2-Mini: Apple's 16-core ANE works best on dense, compute-heavy sub-networks under 1B parameters running outside the token decode loop. Moving the Vision ViT encoder onto ANE LUT8 ran a single 320x320 crop in **18.5 ms** (35.9 ms at 480x320) with zero GPU RAM, while full multi-tile photos and charts took **177 to 181 ms**. Multimodal prefix caching eliminated Vision re-encoding on follow-up turns about the same image, cutting time-to-first-token by **47.8x** with **0.0 ms** Vision cost and up to **86.1 tok/s** decode. Headless CLI binaries on macOS 27 hit background ANE entitlement gate 179282606 and automatically fall back to Core ML ANE, whereas running an autoregressive drafter on ANE concurrently with GPU decode backfired because both engines share the same memory fabric and cut GPU bandwidth by 13.4%.

## How to run Inkling-2-Mini on Mac (Core AI and mlx-swift)

Both weight repositories and all Swift 6 source are Apache-2.0. Memory sizing: 32 GB Macs run SwiftRuntime at short context, 48 GB Macs unlock 768K context and Pure Core AI, and 16 to 24 GB Macs need smaller 3-bit or 4-bit GGUF quants. Reusable modules including the 86-line MetalFastIO NVMe DMA loader, custom NVFP4/MXFP8 kernels, ANE Vision LUT8 pipeline, and Quest KV8 Metal kernels are cataloged in [COMPONENTS.md](https://github.com/alexpospekhov/inkling-2-mini-apple-silicon/blob/main/COMPONENTS.md).

```zsh
git clone https://github.com/alexpospekhov/inkling-2-mini-apple-silicon.git
cd inkling-2-mini-apple-silicon
# Optional but recommended on 48 GB Macs for 512K-768K and stable Core AI serving
sudo sysctl iogpu.wired_limit_mb=40960

# Option A: Pure Apple Core AI (M3 Max h15c only, macOS 27.3 Beta 2+)
hf download alexpospekhov/Inkling-2-Mini-Apple-Silicon-CoreAI \
  --local-dir ./inkling-coreai
(cd inkling-coreai && shasum -a 256 -c SHA256SUMS)
(cd SwiftCoreAIOnly && swift run -c release inkling2-coreai serve \
  --coreai-dir ../inkling-coreai/coreai-h15c \
  --tokenizer-dir ../inkling-coreai/tokenizer \
  --vision-stem ../inkling-coreai/coreai-ane-vision/vision_stem_fp32.safetensors \
  --vision-ane ../inkling-coreai/coreai-ane-vision/Inkling2VisionANE.h15c.aimodelc)

# Option B: Universal Swift 6 + mlx-swift (Apple Silicon, 32 GB+ RAM, macOS 15+)
hf download alexpospekhov/Inkling-2-Mini-Apple-Silicon-MLX --local-dir ./inkling-mlx
hf download incoai/Inkling-2-Mini-DFlash2 --local-dir ./dflash2
(cd inkling-mlx && shasum -a 256 -c SHA256SUMS)
# For Dynamic Top-P (76.3 tok/s mean, lossy), append:
#   --moe-dyn-p 0.85 --moe-min-k 4
# To skip DFlash 2, replace --dflash2/--tree flags with:
#   --dspark ../inkling-mlx/dspark_q4.safetensors
(cd SwiftRuntime && swift run -c release inkling2-apple serve \
  --model ../inkling-mlx --dflash2 ../dflash2/model.safetensors \
  --tree --tree-temp 3.0 --draft-depth 5 --quest-budget 256 \
  --vision-stem ../inkling-mlx/coreai-ane-vision/vision_stem_fp32.safetensors \
  --vision-ane ../inkling-mlx/coreai-ane-vision/Inkling2VisionANE.mlmodelc)
```

### How I measured this and known limits

All benchmarks ran on one 48 GB MacBook Pro M3 Max (16 CPU, 40 GPU, 16-core ANE) on macOS 27.3 Beta 2 and Beta 3, Xcode 27.3 Beta 2, and Swift 6.4.4. All weights come from the upstream [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) checkpoint and [incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2). Memory figures come from Apple's footprint tool across dirty, clean, wired, and swapped memory. Core AI startup takes 25 to 82 seconds from NVMe once specialization is cached, or 202 seconds after a macOS update clears the cache.

On AIME 2026 at effort 0.85, greedy decoding, and a 16K cap, every miss on both runtimes hit the 16K cutoff before finishing, giving 25/25 and 24/24 exact accuracy among completed solutions. The 1-problem gap between 83.3% and 80.0% sits inside N=30 single-problem variance. GSM8K at effort 0.25 and max 1,024 tokens was run on SwiftRuntime only; multimodal MMMU-Pro was stopped after an 8-item smoke check and excluded from published evals. Full benchmark JSONL traces and JSON receipts live in the [benchmarks folder on GitHub](https://github.com/alexpospekhov/inkling-2-mini-apple-silicon/tree/main/benchmarks), and SHA-256 checksums live in both Hugging Face weight repositories (DOIs: [10.57967/hf/12189](https://doi.org/10.57967/hf/12189) Core AI, [10.57967/hf/12190](https://doi.org/10.57967/hf/12190) MLX, [10.5281/zenodo.24875148](https://doi.org/10.5281/zenodo.24875148) v1.0.0 code).

### Research, open source, and Apple documentation

On the engineering side, this work builds on Thinking Machines Lab's [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), [DFlash 2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2), [ml-explore/mlx-swift](https://github.com/ml-explore/mlx-swift), [ml-explore/mlx-swift-lm](https://github.com/ml-explore/mlx-swift-lm), and [apple/coreai-models](https://github.com/apple/coreai-models), plus Apple's WWDC 2026 Sessions [324](https://developer.apple.com/videos/play/wwdc2026/324/), [325](https://developer.apple.com/videos/play/wwdc2026/325/), and [330](https://developer.apple.com/videos/play/wwdc2026/330/), and WWDC 2022 Session 10104 on Metal Fast Resource Loading. Five papers shaped core mechanisms:

- **Quest** (Tang et al., [arXiv:2406.10774](https://huggingface.co/papers/2406.10774)) provided the 64-token query-aware page selection behind both the 768K prefill kernel and Virtual-Quest 205K in Pure Core AI.
- **ReplaySSM** (Liou, Dao et al., [arXiv:2610.13778](https://huggingface.co/papers/2610.13778)) provided the O(1) input ring-buffer rollback for all 48 short-convolution states during speculative tree verification.
- **Hybrid Spark** (Ranjan & Venkitesh, [arXiv:2611.05611](https://arxiv.org/abs/2611.05611)) showed how to pair neural drafting with zero-cost n-gram lookup on repetitive edits.
- **Integer-Exact Microscaling** (Kang et al., [arXiv:2611.00486](https://arxiv.org/abs/2611.00486)) showed why naive NVFP4 requantization drops accuracy and why dense projections carry disproportionate precision sensitivity.
- **Attention Residuals** (Kimi Team, [arXiv:2603.15031](https://huggingface.co/papers/2603.15031)) showed why depth-wise attention residuals, routers, and loop controllers must stay in FP32.

## Looking ahead: architectures, everyday Macs, and what comes next

### Designing models that fit Apple Silicon

The complete M3 Max measurements and placement rules live in the repository's [tuning manual](https://github.com/alexpospekhov/inkling-2-mini-apple-silicon/tree/main/docs/m3-tuning-manual). Putting those numbers together points to a three-part blueprint for 32 to 64 GB laptops:

- **Weight-tied looped MoEs trained for low active width.** Reusing weights across loop passes cuts memory use in half for a 48 GB Mac, while training routers around 4 to 6 active experts (plus training-time exit gates) avoids both the post-hoc early-exit failure and the high-top-K speculative bandwidth cliff.
- **Hybrid 1:6 global-to-local attention with INT8 KV.** Keeping global history to a fraction of layers fits 512K to 768K context in roughly 14 GB and 0.47-second NVMe snapshots without hitting the 4-bit KV distortion floor.
- **Decoupled sub-1B encoders for the Neural Engine.** Keeping Vision, audio, OCR, and embedding towers under 1B parameters outside the decode loop lets ANE run at full speed without competing for GPU memory bandwidth.

Dense 30B to 70B models and 100% global-attention KV caches hit unified-memory bandwidth and capacity ceilings early on 32 to 48 GB laptops.

| Hardware lever | M3 Max (measured) | M4 Max (proj.) | M5 Max NAX (proj.) |
| --- | ---: | ---: | ---: |
| Sustained DRAM (GB/s) | 361 | ~495 | ~560 |
| Decode scaling (tok/s) | 66 to 76 | ~90 to 104 | ~102 to 118 |
| Prefill compute (tok/s) | 652 | ~720 | ~1,770 |
| 128K cold prefill | 3.3 min | ~3.0 min | ~1.2 min |

*Only M3 Max is measured on hardware. M4 Max and M5 Max figures are linear roofline projections based on published memory bandwidth and matrix throughput.*

![Multi-generation Apple Silicon 5-engine placement model across M2 Max through M3 Ultra](https://huggingface.co/alexpospekhov/Inkling-2-Mini-Apple-Silicon-CoreAI/resolve/main/visuals/phase14_e045d_multigen_theorem_dashboard.png)

*Projected five-engine placement (GPU decode, ANE Vision ViT, AMX Vision Stem, 8P-CPU sparse KV commit, MTLIO NVMe snapshots) modeled across M2 Max through M3 Ultra. Panel D scales the 95 tok/s Dynamic Top-P JSON peak (95 to 130 to 146 to 191 tok/s), whereas the table above scales the 66 to 76 tok/s four-domain average.*

### What this changes for Mac users and scientific computing

When a 26B reasoning and vision model holds under 3 GB of dirty RAM in Core AI and reloads a 128K context snapshot from NVMe in 0.47 seconds, local AI stops fighting the rest of the OS. Private contracts, finances, medical notes, and codebases stay on the machine, and on 36 to 64 GB M4 and M5 Macs, everyday writing, search, and coding run at reading speed with no API fees.

The same shift reaches scientific and engineering work long locked inside server CUDA clusters. Running both reasoning and domain models natively on Core AI, Metal, and MLX opens four practical workflows on Macs:

1. Air-gapped automotive, aerospace, and drone teams running local CAD and CFD without uploading proprietary geometries to the cloud.
2. Maritime, aviation, and field operators running offline weather models with zero connectivity.
3. Native macOS and iPadOS developers embedding 3D, simulation, and reasoning models straight into Swift apps with no Python runtime.
4. Universities and independent researchers reproducing physics surrogates (PhysicsNeMo), quantum simulation ([Qupertino](https://arxiv.org/abs/2609.19147)), and scientific Metal kernels ([Metal-Sci](https://huggingface.co/papers/2605.09708)) without renting H100 clusters.

### Closing note

I built, profiled, and tested all of this solo over two intensive weeks on one MacBook. Moving that fast across [133 experiments](https://github.com/alexpospekhov/inkling-2-mini-apple-silicon/blob/main/docs/EXPERIMENT_LOG.md) means there are almost certainly edge cases I missed, cleaner kernel designs, and hardware behaviors on M1, M2, M4, and M5 Macs. I plan to break out the standalone Swift and Metal modules (MetalFastIO, NVFP4/MXFP8 Core AI kernels, ANE Vision, and Quest KV8) into a dedicated repo soon, alongside a separate paper on running PhysicsNeMo and scientific foundation models natively on Apple Silicon.

Corrections, pushback, independent benchmarks, bug reports, and pull requests are welcome on [GitHub](https://github.com/alexpospekhov/inkling-2-mini-apple-silicon), in the [Hugging Face Collection](https://huggingface.co/collections/alexpospekhov/inkling-2-mini-for-apple-silicon-6b0c0d29294d30cac49efa8d), or on the three open Apple Core AI issues. If you run these builds on another Apple Silicon Mac, share your numbers.
