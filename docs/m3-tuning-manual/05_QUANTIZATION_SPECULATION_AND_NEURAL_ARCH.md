# 05 — Quantization, Speculative Decoding & Neural Architecture Tuning on M3 Max

Blindly quantizing a modern MoE or bolting on a speculative drafter usually causes silent quality collapse ("lobotomy") or net slowdowns. Every precision boundary and speculative rule below was gated via **IEEE-754 FP64 oracles (`SNR/SQNR/PSNR/KL`)** and live 26.4B L2 batteries (`20/20` Math, `5/5` Code, `17/17` JSON Tool Calls, Vision OCR).

---

## 1. Mixed-Precision Hierarchy: What to Compress vs What Is Sacred (`Laws #1–#3`)

Always dissect `config.json`, `hf_quant_config.json`, and `safetensors` headers **before** repacking a single tensor:

| Weight / Activation Group | Optimal M3 Max Precision | Measured Quality / Oracle | Why (Hard Rule) |
|---|---|---|---|
| **Native 4-bit MoE (`NVFP4` `E2M1` + `F8_E4M3` `g=16` + FP32 `amax`)** | **Keep 100% Native Lossless** (`zero PTQ`) | `140.10 dB` FP64 kernel parity (`M1` `KL = 0.0027`, `20/20` Math) | Never re-quantize native FP4 to affine INT4 (`M3a` increased KL `4×`: `0.0027 → 0.0108`). |
| **Native 8-bit MoE (`MXFP8` `F8_E4M3` + `UE8M0` `[32,32]`)** | **Keep Native `MXFP8` + FP32 `down_proj` acc** | `136.01 dB` FP64 (`L20–23` `UE8M0 ∈ [113..118]`, `0` underflows) | Final 4 MoE layers have high dynamic range; FP16 inner dots overflow `65,504` on `down_proj`. |
| **Dense Attention (`Q/K/V/O/R/Gate`)** | **`Q8 g=64` affine** *(never `Q4`!)* | `94.82 dB` FP64 (`0` router flips) | **Rejected `Q4 g=64` (`H5b`):** IEEE-754 FP64 proved `L6_o_proj` collapses to **`20.77 dB < 30 dB`**. |
| **LM Head (`201K × 2304`)** | **`Q8 g=64`** (`492 MB`, `1.62 ms`, `302.8 GB/s`) or **`Q4 g=64`** on `16/24 GB` Macs (`H3`) | `Q8`: `+0.000025` KL (`133.8 dB`); `Q4`: `KL = 0.000567`, `256/256` greedy exact (`-233 MB`, `-10.7%`) | Always emit **FP32 logits** before `final_logit_softcapping = 30.0`. |
| **Control Weights** *(Routers, `gate.bias`, `AttnRes`, Loop Message Gates, RMSNorms)* | **STRICTLY `FP32` / `BF16` — NEVER QUANTIZE** | `< 75 MB` total (`< 0.4%` of weights) | Crushing routers or loop controllers destroys expert selection and causes catastrophic divergence. |
| **Standalone ANE ViT / Rerankers (`<= 3B`)** | **`LUT8` K-Means `g=32`** (`coreai-opt 0.5.0`) | `PSNR = 51.01 dB`, `cos = 0.9995`, `48/48` VLM tokens exact | `coreai_opt.casting.cast_fp32_to_fp16(..., calibration_data=...)` automatically preserves FP16-overflow ops in FP32. |

---

## 2. Speculative Decoding on Sparse MoE: `DFlash 2 Q4` & Laws `#18` / `#20`

### 2.1 `DFlash 2` Parallel Block-Diffusion Drafter Rules (`E-046a..f`, `E-048c`)
Compared to autoregressive `DSpark` (`3L`, Markov RNN), 5-layer parallel block-diffusion **`DFlash 2`** delivered **`+4%..+42%` faster fresh decode** (`+41.9%` on prose, `+14.6%` on math) and uses **pure `SWA-2048` KV (`40 MB`, ZERO `1.00 GiB` global pool — skipping `510K` of `512K` prefill!)**. Three mandatory implementation details:
1. **Mandatory `embed_norm(embed_tokens)`:** Passing raw `embed_tokens` collapses acceptance to `1.000 tok/step` (`0%`!). Passing `embed_norm(embed_tokens)` for both anchor and `mask_token = 200056` unlocks **`3.34` (`b=3`) to `5.10` (`b=7`) tok/step**!
2. **FP32 Residuals & FP32-Output `o_proj`/`down_proj` (`E-046b/d`):** `DFlash 2` Layer 1 `down_proj` reaches **`91,504.6 > 65,504`** (FP16 max) and residuals reach `2.65×10⁶`! Always keep residual stream and `dyn_conv_k2` in **FP32** (using `K_DF2_Q4_HMMA_M8_F32` in CoreAI or `.float32` residuals in Swift/MLX).
3. **Full Trained `blockSize = 8` Backbone + Slice `1 ..< 1 + kDraft` Before Q4 Head (`H2a`):** Always run all 8 slots (`[anchor, mask × 7]`) through the 5 bidirectional layers (`M=4` truncated backbone lost `-6.2%` acceptance, `H2b` REJECTED!), **then** slice ONLY `1 ..< (1 + kDraft)` rows before the Q4 `201K` draft head (`-14.6%` p50, `0%` acceptance loss!). Quantizing all heavy `DFlash 2` linears + draft head to **`Q4 g=64`** (`~451 MB` Metal) yields **zero acceptance loss** vs BF16!

### 2.2 Law #18 — Sparse-MoE Coupon-Collector Speculative Depth Law
On a 128-expert top-`K` MoE, the expected unique experts read across a verify block of length `L` is:
$$E[U(L, K)] = 128 \left(1 - \left(1 - \frac{K}{128}\right)^L\right)$$
- At **`K = 8`**: `L = 4` (`b=3`) reads **`29.1`** unique experts; doubling to `L = 8` (`b=7`) reads **`51.6`** unique experts (**`1.77×`** more DRAM reads!), which exceeds `DFlash 2`'s `b=3 → b=7` acceptance lift (`1.01×–1.49×`) on prose. **Therefore default to `b=3` (`L=4`) at `K=8`**; reserve `b=7` (`L=8`) for high-determinism structured JSON/code-edit (`94.6–128.5 tok/s`).
- At **`K = 4`**: `L = 8` reads only **`28.7`** unique experts — matching `K=8, L=4` (`29.1`) — which **inverts Law #18** and lets `b=7` beat `b=3` even on prose (`102.9–115.3 tok/s` Math, `77.3` EN)!

### 2.3 Law #20 — Parameter-Free Chain-Rule Confidence (`AUC = 0.8851`)
If your runtime supports zero-cost dynamic depth switching (e.g., bare-metal Swift Metal without CoreAI Law #22 weight duplication), compute the parameter-free product of top-1 draft probabilities:
$$\text{conf} = \prod_{p=0}^{3} P_1(p)$$
This zero-FLOP metric achieves **`AUC = 0.8851`** (`r = +0.7658`), beating a 4-feature logistic regression (`0.8489` LOOCV) and capturing **`99.64%` of Oracle adaptive-depth throughput**!

---

## 3. Compression Frontier: Law #23 Dynamic Top-P vs Rejected Traps (`E-048b/e`)

| Method | Measured Quality (`KL` / `Top-1` / `L2 Math`) | Live M3 Max `DFlash 2` Avg (`b=3`) | Verdict & Engineering Lesson |
|---|---|---|---|
| **Baseline `top-8` (3 passes)** | `KL 0.0027`, `98.44%`, `20/20` Math | `72.8 tok/s` (`v = 35.1 ms`) | 100% bit-exact lossless anchor. |
| **`Dynamic Top-P 0.92` (`k∈[4..8]`)** | **`KL 0.0455`, `96.9%` Top-1** | **`81.1 tok/s` (`+11.4%`, `v = 32.0 ms`)** | **KEPT (Near-Lossless):** beats static `top-6` on BOTH speed & quality! |
| **`Dynamic Top-P 0.85` (`k∈[4..8]`)** | **`KL 0.113`, `95.3%` Top-1** | **`82.4 tok/s` (`+13.2%`, `v = 31.0 ms`)** | **KEPT (Balanced Champion):** raises `code_edit` acceptance `1.560 → 1.688` (**Law #23**)! |
| **`Dynamic Top-P 0.75` (`k∈[2..8]`)** | `KL 0.246` (`2.1×` cleaner than `top-4`), `87.5%` | **`83.8 tok/s` (`+15.1%`, `97.5` JSON, `95.7` Math)** | **KEPT (Max-Speed Champion):** strictly Pareto-dominates static `top-4`. |
| **Static `top-6` / `top-4`** | `KL 0.121 / 0.514`, `90.6% / 82.8%`, `10/10` Math | `73.4–78.8` / `71.9–88.5` | Strictly dominated by Dynamic Top-P (drops `DFlash 2` acceptance on code/math). |
| **2-Pass Loop Early-Exit (`36` visits)** | **`KL = 0.9557` (`max 10.99`), Top-1 `65.62%`** | — | **HARD REJECTED (Lobotomy):** Never drop looped passes post-hoc without native early-exit training! |
| **SVD on LoopCtrl / DFlash2 / Vision Stem (`H10`)** | **`29.04 dB < 30 dB` at rank 300** | — | **HARD REJECTED:** Already low-rank/dense; SVD breaks parity before yielding meaningful speedup. |
