#!/usr/bin/env python3
"""Export compact 27.1 MB quest_qproj_q8.bin (L5, L11, L17, L23 q_norm + q_proj + q_scale)
for Pure Core AI V4.8/V4.6 Virtual-Quest 16K-512K (zero re-export of .h15c.aimodelc)."""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

LAYERS = [5, 11, 17, 23]


def _load_layer_qproj_f32(m1_dir: Path, idx: dict[str, str], li: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load q_input_layernorm, q_scale, and dequantized Q8 g=64 q_proj (works with MLX or PyTorch+safetensors)."""
    try:
        import mlx.core as mx

        shards: dict[str, dict[str, mx.array]] = {}

        def get_arr(name: str) -> mx.array:
            sf = idx[name]
            if sf not in shards:
                shards[sf] = mx.load(str(m1_dir / sf))
            return shards[sf][name]

        qn = np.array(get_arr(f"language_model.model.layers.{li}.q_input_layernorm.weight").astype(mx.float32))
        qs = np.array(get_arr(f"language_model.model.layers.{li}.self_attn.q_scale").astype(mx.float32))
        w_q = get_arr(f"language_model.model.layers.{li}.self_attn.q_proj.weight")
        w_s = get_arr(f"language_model.model.layers.{li}.self_attn.q_proj.scales")
        w_b = get_arr(f"language_model.model.layers.{li}.self_attn.q_proj.biases")
        w_f32 = np.array(mx.dequantize(w_q, w_s, w_b, group_size=64, bits=8).astype(mx.float32))
        return qn, qs, w_f32
    except ImportError:
        import torch
        from safetensors import safe_open

        def get_pt(name: str) -> torch.Tensor:
            with safe_open(m1_dir / idx[name], framework="pt") as f:
                return f.get_tensor(name)

        qn = get_pt(f"language_model.model.layers.{li}.q_input_layernorm.weight").float().numpy()
        qs = get_pt(f"language_model.model.layers.{li}.self_attn.q_scale").float().numpy()
        w_q = get_pt(f"language_model.model.layers.{li}.self_attn.q_proj.weight").contiguous()
        w_s_raw = get_pt(f"language_model.model.layers.{li}.self_attn.q_proj.scales")
        w_b_raw = get_pt(f"language_model.model.layers.{li}.self_attn.q_proj.biases")
        w_s = w_s_raw.float()
        w_b = w_b_raw.float()
        n_out, n_groups = w_s.shape
        w_u8 = w_q.view(torch.uint8).reshape(n_out, n_groups, 64).float()
        w_f32 = (w_u8 * w_s.unsqueeze(-1) + w_b.unsqueeze(-1)).to(w_s_raw.dtype).float().reshape(n_out, n_groups * 64).numpy()
        return qn, qs, w_f32


def main() -> int:
    ap = argparse.ArgumentParser(description="Export 27.1 MB quest_qproj_q8.bin for Pure Core AI Virtual-Quest")
    ap.add_argument("--mlx-dir", required=True, help="Path to Inkling-2-Mini-Apple-Silicon-MLX weights")
    ap.add_argument("--out", required=True, help="Output path for quest_qproj_q8.bin")
    args = ap.parse_args()

    m1_dir = Path(args.mlx_dir).expanduser()
    idx = json.loads((m1_dir / "model.safetensors.index.json").read_text())["weight_map"]

    chunks = [b"QSTQ", struct.pack("<IIII", 1, len(LAYERS), 2304, 3072)]
    for li in LAYERS:
        qn, qs, w_f32 = _load_layer_qproj_f32(m1_dir, idx, li)
        row_max = np.max(np.abs(w_f32), axis=1)
        row_scale = np.where(row_max > 0, row_max / 127.0, 1.0).astype(np.float32)
        w_i8 = np.clip(np.rint(w_f32 / row_scale[:, None]), -127, 127).astype(np.int8)
        chunks.append(struct.pack("<I", li))
        chunks.append(qn.astype(np.float32).tobytes())
        chunks.append(qs.reshape(3072).astype(np.float32).tobytes())
        chunks.append(row_scale.astype(np.float32).tobytes())
        chunks.append(w_i8.tobytes())

    out_p = Path(args.out).expanduser()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    blob = b"".join(chunks)
    out_p.write_bytes(blob)
    print(f"Wrote {out_p} ({len(blob) / (1024 * 1024):.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
