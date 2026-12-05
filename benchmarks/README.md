# Official Benchmark Verification (`MathArena/aime_2026` & `openai/gsm8k`)

Reproducible full-split evaluation traces and receipts measured on a single **MacBook Pro (`Mac15,9`), Apple M3 Max (40-core GPU, 48 GB Unified Memory)** across **both** zero-Python Swift 6.4 runtimes (`SwiftRuntime` on `mlx-swift` + custom Metal kernels, and `SwiftCoreAIOnly` 100% Pure Apple Core AI Tree-W6 with zero MLX):

| Runtime | Benchmark | Split | Exact Match | Decode (p10 / p50 / p90) | Dirty Footprint |
|---|---|---|---:|---:|---:|
| **Pure Core AI Tree-W6** (0 MLX) | `MathArena/aime_2026` | Full `30 / 30` | **83.33%** (`25/30`) | `51.9` / **63.4** / `74.1` tok/s | **2.7–2.9 GB** (`3.14 GB` peak) |
| **`SwiftRuntime` (`mlx-swift`)** (macOS 15+) | `MathArena/aime_2026` | Full `30 / 30` | **80.0%** (`24/30`) | `55.7` / **63.8** / `72.0` tok/s | 20.8 GB |
| **`SwiftRuntime` (`mlx-swift`)** (macOS 15+) | `openai/gsm8k` | Full `1,319 / 1,319` | **95.6%** (`1,261/1,319`) | `66.4` / **82.4** / `95.2` tok/s | 20.8 GB |

- **Zero errors & zero OOM:** `0` HTTP, parser, or runtime failures across all `1,379` consecutive full-split problems (`3.82 h` total continuous GPU execution), and `0` kernel `IOGPUScheduler` OOM faults (`0.0 MB` `IOAccelerator` drift across `237,546` tokens in the Pure Core AI AIME run).
- **AIME 2026 note:** Every miss in both runs reached the `16,384`-token completion budget before emitting a final boxed integer (`25 / 25` exact on Pure Core AI and `24 / 24` exact on `SwiftRuntime` among problems completing within `16K` tokens).
- **Files:**
  - [`coreai_v49_aime_2026_receipt.json`](./coreai_v49_aime_2026_receipt.json) & [`coreai_v49_aime_2026_traces.jsonl`](./coreai_v49_aime_2026_traces.jsonl) (Pure Apple Core AI Tree-W6)
  - [`aime_2026_receipt.json`](./aime_2026_receipt.json) & [`aime_2026_traces.jsonl`](./aime_2026_traces.jsonl) (`SwiftRuntime`)
  - [`gsm8k_receipt.json`](./gsm8k_receipt.json) & [`gsm8k_traces.jsonl`](./gsm8k_traces.jsonl) (`SwiftRuntime`)
  - [`eval_hf_hub_suite.py`](./eval_hf_hub_suite.py) — standalone evaluation harness against any local OpenAI-compatible `:8070` server.

## Reproduce Locally

```zsh
python3 benchmarks/eval_hf_hub_suite.py \
  --base-url http://127.0.0.1:8070 \
  --benchmarks aime_2026,gsm8k \
  --out-dir ./eval_out
```
