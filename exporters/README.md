# Exporters — Rebuilding Native Apple Core AI & MLX Weights for Any Mac (`M2 / M3 / M4 / M5`)

Use these scripts to compile native Apple Core AI `.h14*.aimodelc` / `.h15*.aimodelc` / `.h16*.aimodelc` / `.h17*.aimodelc` AOT bundles for **any Apple Silicon Mac (`M2 / M3 / M4 / M5`)** on **macOS 27.3+**, directly from the official Apache-2.0 checkpoints:

- Universal verbatim weights (`NVFP4` + `MXFP8` + `Q8` dense + universal `Inkling2VisionANE.aimodel`): [`alexpospekhov/Inkling-2-Mini-Apple-Silicon-MLX`](https://huggingface.co/alexpospekhov/Inkling-2-Mini-Apple-Silicon-MLX) (or rebuild from [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) via `02_repack_and_ablate.py`)
- Block-diffusion drafter: [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)

> **Standard macOS 15/26 users (no macOS 27.3 Beta needed):** You do **not** need these Core AI exporters — download [`alexpospekhov/Inkling-2-Mini-Apple-Silicon-MLX`](https://huggingface.co/alexpospekhov/Inkling-2-Mini-Apple-Silicon-MLX) and run `SwiftRuntime/` directly on any M2–M5 Mac.

## Environment (macOS 27.3+ / Xcode 27.3+ / Python 3.12)

> **Important:** Use **Python 3.12** (not 3.14) and install Apple's official `coreai-core==1.0.0`, `coreai-torch==0.4.4`, `coreai-opt==0.5.0`, `torch==2.13.0`, and `coremltools==9.0` wheels. Never install the unrelated third-party `coreai-models` PyPI package.

## 1-Command Flagship Build (`Turbo V4.9 Tree-W6` + `Virtual-Quest` for Your Mac's Chip)

`25a_export_coreai_v49_tree_w6.py` auto-detects your host Mac's Core AI architecture via `AIModel.deviceArchitectureName` (`--arch auto`, e.g. `h15c` on M3 Max, `h16*` on M4, `h17*` on M5), compiles all 6 AOT bundles with `--min-deployment-version 27.3` (emitting `specialized_model_0.mpsgraph` per `Law #21`), and generates `quest_qproj_q8.bin` (`27.1 MB`) for `256K+` Virtual-Quest automatically:

```zsh
# 1. Download universal verbatim weights + DFlash 2 drafter
hf download alexpospekhov/Inkling-2-Mini-Apple-Silicon-MLX --local-dir ./weights-mlx
hf download incoai/Inkling-2-Mini-DFlash2 --local-dir ./dflash2

# 2. Check detected Core AI architecture on this Mac
python exporters/25a_export_coreai_v49_tree_w6.py --print-arch

# 3. Export & AOT-compile V4.9 Tree-W6 + quest_qproj_q8.bin for this Mac (~3–5 min, <16.2 GB peak RSS)
python exporters/25a_export_coreai_v49_tree_w6.py \
  --weights-dir ./weights-mlx \
  --dflash2-dir ./dflash2 \
  --out-dir ./v49-native \
  --arch auto

# (Optional) Compile the universal ANE Vision .aimodel for your chip (or pass --vision-ane ./weights-mlx/coreai-ane-vision/Inkling2VisionANE.aimodel directly)
xcrun coreai-build compile ./weights-mlx/coreai-ane-vision/Inkling2VisionANE.aimodel \
  --platform macOS --min-deployment-version 27.3 --preferred-compute neural-engine \
  --architecture "$(python exporters/25a_export_coreai_v49_tree_w6.py --print-arch)" \
  --output ./v49-vision

# 4. Serve Pure Core AI V4.9 (SwiftCoreAIOnly auto-detects your chip via AIModel.deviceArchitectureName)
cd SwiftCoreAIOnly && swift build -c release -j 6
.build/release/inkling2-coreai serve \
  --coreai-dir ../v49-native \
  --tokenizer-dir ../weights-mlx \
  --vision-stem ../weights-mlx/coreai-ane-vision/vision_stem_fp32.safetensors \
  --vision-ane ../v49-vision \
  --port 8070 --draft-depth auto --long-context-mode auto
```

## Other Targets (`V4.6 8K`, `V5.3/V5.4 512K`, Rebuild From Upstream)

```zsh
# Rebuild M1-apple-mixed-q8 from raw thinkingmachines/Inkling-2-Mini
python exporters/02_repack_and_ablate.py

# Export Core AI Vision Tower from scratch (LUT8 K-Means ANE, 3 buckets, --arch all or specific chip)
python exporters/03d_export_vision_stem.py
python exporters/03b_export_vision_coreai.py --arch all --skip-bench

# Export Turbo V4.6 (8K lowest RAM: 1.28 GB dirty)
python exporters/18e_export_coreai_v46.py --all --weights-dir ./weights-mlx --dflash2-dir ./dflash2 --out-dir ./v46-native --arch auto

# Export Turbo V5.3/V5.4 (512K Static-8192 + L=1024 + MTLIO snapshots)
python exporters/15d_export_coreai_v53.py --all --weights-dir ./weights-mlx --out-dir ./v54-native --arch auto
```

Pass `--arch <arch>` (e.g. `--arch h16c`, `--arch h17c`, or `--arch all`) to cross-compile AOT bundles for another Apple Silicon chip from your build Mac. Always keep `--min-deployment-version 27.3` (`Law #21`).
