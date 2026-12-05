#!/usr/bin/env python3
"""Save the tiny ~9 MB Vision stem tensors to artifacts/ane/vision_stem_fp32.safetensors
so the pure-Swift 6 ANE Vision runner has zero dependency on the 637 MB vision_tower.safetensors."""
from pathlib import Path
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file as save_np
import torch

SRC = Path("./rebuilt_weights/M0-lossless-apple-mlx/vision_tower.safetensors")
DST = Path("./artifacts/ane/vision_stem_fp32.safetensors")

KEYS = {
    "patch_embedding": "vision_tower.embeddings.patch_embedding.weight",
    "position_embedding": "vision_tower.embeddings.position_embedding",
    "class_embedding": "vision_tower.embeddings.class_embedding",
    "cls_position_embedding": "vision_tower.embeddings.cls_position_embedding",
}

out = {}
with safe_open(str(SRC), framework="pt", device="cpu") as f:
    for short, full in KEYS.items():
        t = f.get_tensor(full).float().contiguous().numpy()
        out[short] = t
        print(f"  {short}: shape={t.shape}, dtype={t.dtype}, bytes={t.nbytes/1e6:.3f} MB")

save_np(out, str(DST))
print(f"[stem] Saved {DST} ({DST.stat().st_size / 1e6:.2f} MB)")
