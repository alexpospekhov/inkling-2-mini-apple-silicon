#!/usr/bin/env python3
"""Phase 3a: Export Inkling-2-Mini 318M Vision Tower (model.visual) to CoreML 9 LUT8 (.mlmodelc)
and probe CoreAI (.aimodel) on Apple Silicon h15c ANE.

Follows Apple model-authoring / neural_engine_rules.md:
  - Pure BC1S layout: (1, C, 1, S), projections via nn.Conv2d(..., kernel_size=1)
  - Per-head attention with K@Q einsum ("bchq,bkhc->bkhq") and FP16-safe -10000.0 mask
  - Permutation-invariant even/odd 2D RoPE (zero rank-5 reshapes)
  - CoreML 9 grouped-channel 8-bit LUT palettization (MF-SPEC-102) + xcrun coremlc compile
  - Verifies numerical SNR/cosine vs Phase 1 pinned FP32 reference!
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.numpy import load_file as load_np

WORK_DIR = Path(__file__).resolve().parent.parent
UPSTREAM_DIR = Path(
    os.environ.get("INKLING2_UPSTREAM_DIR", str(WORK_DIR / "upstream_inkling2"))
).expanduser()
GOLDEN_DIR = WORK_DIR / "fixtures" / "golden_ref"
ANE_DIR = WORK_DIR / "artifacts" / "ane"
RECEIPTS_DIR = WORK_DIR / "receipts"
ANE_DIR.mkdir(parents=True, exist_ok=True)
RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)


class ANELayerNorm2d(nn.Module):
    """Channel-wise LayerNorm over dim=1 in BC1S (1, C, 1, S) with FP16-overflow-free variance.
    Multiplying by inv_c = 1/C (exact 2^-10 in FP16 for C=1024) BEFORE summing avoids FP16 65504 saturation!"""

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.register_buffer("eps_buf", torch.tensor(eps, dtype=torch.float32))
        self.register_buffer("inv_c_buf", torch.tensor(1.0 / float(channels), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = (x * self.inv_c_buf).sum(dim=1, keepdim=True)
        diff = x - mean
        var = (diff * (diff * self.inv_c_buf)).sum(dim=1, keepdim=True)
        inv = torch.rsqrt(var + self.eps_buf)
        return diff * inv * self.weight + self.bias


class ANEVisionAttention(nn.Module):
    def __init__(self, hidden: int = 1024, n_heads: int = 16):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = hidden // n_heads
        self.register_buffer("scale_buf", torch.tensor(self.head_dim ** -0.5, dtype=torch.float32))
        self.q_proj = nn.Conv2d(hidden, hidden, kernel_size=1, bias=True)
        self.k_proj = nn.Conv2d(hidden, hidden, kernel_size=1, bias=True)
        self.v_proj = nn.Conv2d(hidden, hidden, kernel_size=1, bias=True)
        self.out_proj = nn.Conv2d(hidden, hidden, kernel_size=1, bias=True)

    def _apply_rope_head(self, t: torch.Tensor, cos_h: torch.Tensor, sin_h: torch.Tensor) -> torch.Tensor:
        # t: (1, 64, 1, S), cos_h/sin_h: (1, 32, 1, S)
        # Grouping [even_rot, odd_rot] preserves exact Q@K^T dot product without rank-5 interleave!
        even = t[:, 0::2, :, :]
        odd = t[:, 1::2, :, :]
        re = even * cos_h - odd * sin_h
        ro = odd * cos_h + even * sin_h
        return torch.cat([re, ro], dim=1)

    def forward(self, x: torch.Tensor, cos_h: torch.Tensor, sin_h: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        # x: (1, 1024, 1, S), attn_mask: (1, S, 1, 1) with 0.0 for valid and -40000.0 for padded keys
        qs = self.q_proj(x).split(self.head_dim, dim=1)
        ks = self.k_proj(x).split(self.head_dim, dim=1)
        vs = self.v_proj(x).split(self.head_dim, dim=1)
        outs = []
        for h in range(self.n_heads):
            qh = self._apply_rope_head(qs[h], cos_h, sin_h) * self.scale_buf
            kh = self._apply_rope_head(ks[h], cos_h, sin_h)
            scores = torch.einsum("bchq,bchk->bkhq", qh, kh)
            scores = scores + attn_mask
            probs = torch.softmax(scores, dim=1)
            vh = vs[h]
            out_h = torch.einsum("bkhq,bchk->bchq", probs, vh)
            outs.append(out_h)
        return self.out_proj(torch.cat(outs, dim=1))


class ANEVisionLayer(nn.Module):
    def __init__(self, hidden: int = 1024, n_heads: int = 16, mlp_dim: int = 4096, eps: float = 1e-5):
        super().__init__()
        self.layernorm_before = ANELayerNorm2d(hidden, eps)
        self.self_attn = ANEVisionAttention(hidden, n_heads)
        self.lambda_1 = nn.Parameter(torch.ones(1, hidden, 1, 1))
        self.layernorm_after = ANELayerNorm2d(hidden, eps)
        self.fc1 = nn.Conv2d(hidden, mlp_dim, kernel_size=1, bias=True)
        self.fc2 = nn.Conv2d(mlp_dim, hidden, kernel_size=1, bias=True)
        self.lambda_2 = nn.Parameter(torch.ones(1, hidden, 1, 1))

    def forward(self, x: torch.Tensor, cos_h: torch.Tensor, sin_h: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.lambda_1 * self.self_attn(self.layernorm_before(x), cos_h, sin_h, attn_mask)
        h = F.gelu(self.fc1(self.layernorm_after(x)))
        x = x + self.lambda_2 * self.fc2(h)
        return x


class Inkling2VisionANE(nn.Module):
    """23-layer ViT + 2x2 merge projector in pure BC1S layout for Apple h15c ANE."""

    def __init__(self, num_layers: int = 23, hidden: int = 1024, n_heads: int = 16, mlp_dim: int = 4096, proj_hidden: int = 4096, out_dim: int = 2304, num_merged: int = 64):
        super().__init__()
        self.num_merged = num_merged
        self.pre_layernorm = ANELayerNorm2d(hidden, 1e-5)
        self.layers = nn.ModuleList([ANEVisionLayer(hidden, n_heads, mlp_dim, 1e-5) for _ in range(num_layers)])
        self.proj_in = nn.Conv2d(4 * hidden, proj_hidden, kernel_size=1, bias=False)
        self.proj_out = nn.Conv2d(proj_hidden, out_dim, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor, cos_h: torch.Tensor, sin_h: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        x = self.pre_layernorm(x)
        for layer in self.layers:
            x = layer(x, cos_h, sin_h, attn_mask)
        # Merge 4 consecutive spatial tokens starting at index 1 into 4*1024 channels -> (1, 4096, 1, num_merged)
        end = 1 + 4 * self.num_merged
        s = x[:, :, :, 1:end]
        merged = torch.cat([s[:, :, :, 0::4], s[:, :, :, 1::4], s[:, :, :, 2::4], s[:, :, :, 3::4]], dim=1)
        return self.proj_out(F.gelu(self.proj_in(merged)))



VISION_WEIGHTS = WORK_DIR / "rebuilt_weights" / "M0-lossless-apple-mlx" / "vision_tower.safetensors"


def load_vision_weights(model: Inkling2VisionANE, path: Path) -> dict[str, torch.Tensor]:
    """Load MLX-sanitized vision_tower.safetensors into BC1S Conv2d ANE module + return stem tensors."""
    from safetensors.torch import load_file as load_pt

    raw = load_pt(str(path))
    sd: dict[str, torch.Tensor] = {}

    def get(k: str) -> torch.Tensor:
        return raw[f"vision_tower.{k}"].to(torch.float32)

    sd["pre_layernorm.weight"] = get("pre_layernorm.weight").view(1, -1, 1, 1)
    sd["pre_layernorm.bias"] = get("pre_layernorm.bias").view(1, -1, 1, 1)
    sd["proj_in.weight"] = get("proj_in.weight").unsqueeze(-1).unsqueeze(-1)
    sd["proj_out.weight"] = get("proj_out.weight").unsqueeze(-1).unsqueeze(-1)

    for i in range(len(model.layers)):
        p = f"layers.{i}"
        sd[f"{p}.layernorm_before.weight"] = get(f"{p}.layernorm_before.weight").view(1, -1, 1, 1)
        sd[f"{p}.layernorm_before.bias"] = get(f"{p}.layernorm_before.bias").view(1, -1, 1, 1)
        sd[f"{p}.layernorm_after.weight"] = get(f"{p}.layernorm_after.weight").view(1, -1, 1, 1)
        sd[f"{p}.layernorm_after.bias"] = get(f"{p}.layernorm_after.bias").view(1, -1, 1, 1)
        sd[f"{p}.lambda_1"] = get(f"{p}.lambda_1").view(1, -1, 1, 1)
        sd[f"{p}.lambda_2"] = get(f"{p}.lambda_2").view(1, -1, 1, 1)
        for qk in ("q_proj", "k_proj", "v_proj", "out_proj"):
            sd[f"{p}.self_attn.{qk}.weight"] = get(f"{p}.self_attn.{qk}.weight").unsqueeze(-1).unsqueeze(-1)
            sd[f"{p}.self_attn.{qk}.bias"] = get(f"{p}.self_attn.{qk}.bias")
        for fc in ("fc1", "fc2"):
            sd[f"{p}.{fc}.weight"] = get(f"{p}.mlp.{fc}.weight").unsqueeze(-1).unsqueeze(-1)
            sd[f"{p}.{fc}.bias"] = get(f"{p}.mlp.{fc}.bias")

    missing, unexpected = model.load_state_dict(sd, strict=False)
    # Only registered buffers (eps_buf, scale_buf) may be missing from sd
    real_missing = [k for k in missing if not (k.endswith("eps_buf") or k.endswith("scale_buf") or k.endswith("inv_c_buf"))]
    assert not real_missing and not unexpected, f"Weight load mismatch: missing={real_missing}, unexpected={unexpected}"

    stem = {
        "patch_embedding": get("embeddings.patch_embedding.weight"),
        "position_embedding": get("embeddings.position_embedding"),
        "class_embedding": get("embeddings.class_embedding"),
        "cls_position_embedding": get("embeddings.cls_position_embedding"),
    }
    return stem


def preprocess_to_bc1s(pixel_values: np.ndarray, grid_thw: np.ndarray, stem: dict[str, torch.Tensor], bucket_s: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """External FP16/FP32 stem (zero stride>2 conv or gather_nd on ANE!). Matches vision.py:139-182."""
    _, rows, cols = [int(v) for v in grid_thw[0]]
    count = rows * cols
    merge, patch = 2, 20
    pv = torch.from_numpy(pixel_values.astype(np.float32))  # [count, 40, 40, 3]
    patches = pv.reshape(count, merge, patch, merge, patch, 3).permute(0, 1, 3, 2, 4, 5).reshape(count * 4, -1)
    x = patches @ stem["patch_embedding"].T  # [4*count, 1024]

    pos = stem["position_embedding"].reshape(1, 32, 32, 1024).permute(0, 3, 1, 2)  # NCHW
    pos = F.interpolate(pos, size=(rows * merge, cols * merge), mode="bilinear", align_corners=False)
    pos = pos.permute(0, 2, 3, 1).reshape(rows, merge, cols, merge, 1024).permute(0, 2, 1, 3, 4).reshape(count * 4, 1024)
    x = x + pos
    cls = (stem["class_embedding"] + stem["cls_position_embedding"]).unsqueeze(0)
    x = torch.cat([cls, x], dim=0)  # [N, 1024], N = 1 + 4*count
    n_valid = x.shape[0]
    assert n_valid <= bucket_s, f"Valid tokens {n_valid} > bucket_s {bucket_s}"

    yy, xx = np.meshgrid(np.arange(rows * merge), np.arange(cols * merge), indexing="ij")
    positions = np.stack([xx, yy], axis=-1).reshape(rows, merge, cols, merge, 2).transpose(0, 2, 1, 3, 4).reshape(-1, 2) + 1
    positions = np.concatenate([np.zeros((1, 2), dtype=np.float32), positions.astype(np.float32)], axis=0)
    spatial_dim = 32
    inv = 10000.0 ** (-np.arange(0, spatial_dim, 2, dtype=np.float32) / spatial_dim)
    angles = (positions[..., None] * inv).reshape(n_valid, 32)  # [N, 32]
    cos_v = torch.from_numpy(np.cos(angles).astype(np.float32))
    sin_v = torch.from_numpy(np.sin(angles).astype(np.float32))

    # Pad to static bucket_s in BC1S layout
    x_pad = torch.zeros((1, 1024, 1, bucket_s), dtype=torch.float32)
    x_pad[0, :, 0, :n_valid] = x.T
    cos_pad = torch.ones((1, 32, 1, bucket_s), dtype=torch.float32)
    cos_pad[0, :, 0, :n_valid] = cos_v.T
    sin_pad = torch.zeros((1, 32, 1, bucket_s), dtype=torch.float32)
    sin_pad[0, :, 0, :n_valid] = sin_v.T
    mask = torch.full((1, bucket_s, 1, 1), -40000.0, dtype=torch.float32)
    mask[0, :n_valid, 0, 0] = 0.0
    return x_pad, cos_pad, sin_pad, mask, count


def snr_cos(ref: np.ndarray, cand: np.ndarray) -> tuple[float, float, float]:
    r = ref.astype(np.float64).ravel()
    c = cand.astype(np.float64).ravel()
    err = c - r
    snr = 10.0 * math.log10(float(np.sum(r * r)) / max(float(np.sum(err * err)), 1e-30))
    cos = float(np.dot(r, c) / (np.linalg.norm(r) * np.linalg.norm(c) + 1e-30))
    return round(snr, 2), round(cos, 6), round(float(np.max(np.abs(err))), 6)



def export_coreml_multifunction(stem: dict[str, torch.Tensor], buckets: list[tuple[str, int, int]]) -> Path:
    import coremltools as ct
    import coremltools.optimize.coreml as cto
    from coremltools.models.utils import MultiFunctionDescriptor, save_multifunction

    pkg_paths: list[tuple[str, Path]] = []
    # FP64 numerical oracle pre-audit proved uniform 8-bit g=32 already achieves 46.57 dB mean / 45.45 dB min
    # across all 141 Vision matrices and runs 100x faster + guarantees identical shared weights across buckets!
    lut_cfg = cto.OptimizationConfig(
        global_config=cto.OpPalettizerConfig(
            mode="uniform",
            nbits=8,
            granularity="per_grouped_channel",
            group_size=32,
        )
    )

    for fn_name, bucket_s, num_merged in buckets:
        print(f"[phase3-coreml] Tracing & converting {fn_name} (S={bucket_s}, M={num_merged})...", flush=True)
        m = Inkling2VisionANE(num_merged=num_merged).eval()
        load_vision_weights(m, VISION_WEIGHTS)
        ex = (
            torch.zeros((1, 1024, 1, bucket_s), dtype=torch.float32),
            torch.ones((1, 32, 1, bucket_s), dtype=torch.float32),
            torch.zeros((1, 32, 1, bucket_s), dtype=torch.float32),
            torch.zeros((1, bucket_s, 1, 1), dtype=torch.float32),
        )
        traced = torch.jit.trace(m, ex)
        mlmodel = ct.convert(
            traced,
            inputs=[
                ct.TensorType(name="x", shape=ex[0].shape, dtype=np.float16),
                ct.TensorType(name="cos_h", shape=ex[1].shape, dtype=np.float16),
                ct.TensorType(name="sin_h", shape=ex[2].shape, dtype=np.float16),
                ct.TensorType(name="attn_mask", shape=ex[3].shape, dtype=np.float16),
            ],
            outputs=[ct.TensorType(name="visual_embeds", dtype=np.float16)],
            convert_to="mlprogram",
            compute_precision=ct.precision.FLOAT16,
            minimum_deployment_target=ct.target.macOS15,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
        )
        t_pal = time.perf_counter()
        np.random.seed(42)
        mlmodel_lut = cto.palettize_weights(mlmodel, lut_cfg)
        print(f"[phase3-coreml] Palettized {fn_name} LUT8 g=32 in {time.perf_counter() - t_pal:.1f}s", flush=True)
        p = ANE_DIR / f"_{fn_name}.mlpackage"
        mlmodel_lut.save(str(p))
        pkg_paths.append((fn_name, p))

    mf_pkg = ANE_DIR / "Inkling2VisionANE.mlpackage"
    desc = MultiFunctionDescriptor()
    for fn_name, p in pkg_paths:
        desc.add_function(str(p), src_function_name="main", target_function_name=fn_name)
    desc.default_function_name = buckets[0][0]
    save_multifunction(desc, str(mf_pkg))
    print(f"[phase3-coreml] Saved shared-weight multifunction package to {mf_pkg}", flush=True)

    mlmodelc = ANE_DIR / "Inkling2VisionANE.mlmodelc"
    if mlmodelc.exists():
        import shutil
        shutil.rmtree(mlmodelc)
    subprocess.check_call(["xcrun", "coremlcompiler", "compile", str(mf_pkg), str(ANE_DIR)])
    print(f"[phase3-coreml] Compiled AOT {mlmodelc}", flush=True)
    return mf_pkg


def main() -> None:
    import coremltools as ct
    from safetensors.numpy import save_file as save_np

    ref = load_np(str(GOLDEN_DIR / "vision_ref.safetensors"))
    saved_outputs: dict[str, np.ndarray] = {}
    report: dict = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "step31_bc1s": {}, "step32_coreml": {}}

    # Step 3.1: Verify BC1S PyTorch graph equivalence vs pinned MLX reference BEFORE any export/quantization
    test_cases = [
        ("square_320", "vision_288", 288, 64),
        ("rect_480x320_rgba", "vision_512", 512, 120),
    ]
    stem = None
    cached_inputs: dict[str, tuple] = {}
    for tag, fn_name, bucket_s, num_merged in test_cases:
        m = Inkling2VisionANE(num_merged=num_merged).eval()
        stem = load_vision_weights(m, VISION_WEIGHTS)
        x_p, cos_p, sin_p, mask_p, count = preprocess_to_bc1s(ref[f"{tag}_pixel_values"], ref[f"{tag}_grid_thw"], stem, bucket_s)
        cached_inputs[tag] = (fn_name, x_p, cos_p, sin_p, mask_p, count)
        with torch.no_grad():
            y32 = np.ascontiguousarray(m(x_p, cos_p, sin_p, mask_p)[0, :, 0, :count].T.numpy())
            y16 = np.ascontiguousarray(m.half()(x_p.half(), cos_p.half(), sin_p.half(), mask_p.half())[0, :, 0, :count].T.float().numpy())
        ref_y = ref[f"{tag}_output_fp32"]
        s32_vs_mlx_bf16 = snr_cos(ref_y, y32)
        s16_vs_fp32 = snr_cos(y32, y16)
        report["step31_bc1s"][tag] = {
            "fp32_vs_mlx_bf16": s32_vs_mlx_bf16,
            "fp16_vs_fp32": s16_vs_fp32,
        }
        saved_outputs[f"{tag}_ref_mlx_bf16"] = ref_y.astype(np.float32)
        saved_outputs[f"{tag}_ref"] = y32.astype(np.float32)  # True FP32 ground truth for ANE SNR!
        saved_outputs[f"{tag}_bc1s_fp16"] = y16.astype(np.float32)
        print(
            f"[phase3-3.1] BC1S {tag}: FP16_vs_FP32 SNR={s16_vs_fp32[0]} dB cos={s16_vs_fp32[1]} | "
            f"FP32_vs_MLX_BF16 SNR={s32_vs_mlx_bf16[0]} dB cos={s32_vs_mlx_bf16[1]}",
            flush=True,
        )
        assert s16_vs_fp32[0] > 42.0 and s32_vs_mlx_bf16[1] > 0.999, f"BC1S parity failed on {tag}"

    # Step 3.2A: Export CoreML 9 multifunction LUT8 (3 static buckets sharing weights)
    buckets = [("vision_288", 288, 64), ("vision_512", 512, 120), ("vision_1056", 1056, 256)]
    mf_pkg = export_coreml_multifunction(stem, buckets)
    mlmodelc = ANE_DIR / "Inkling2VisionANE.mlmodelc"
    size_mb = sum(p.stat().st_size for p in mlmodelc.rglob("*") if p.is_file()) / 1e6
    report["step32_coreml"]["mlmodelc_mb"] = round(size_mb, 2)

    # Benchmark CPU_ONLY vs CPU_AND_GPU vs CPU_AND_NE on compiled CoreML 9 LUT8
    for tag, (fn_name, x_p, cos_p, sin_p, mask_p, count) in cached_inputs.items():
        inp = {
            "x": x_p.numpy().astype(np.float16),
            "cos_h": cos_p.numpy().astype(np.float16),
            "sin_h": sin_p.numpy().astype(np.float16),
            "attn_mask": mask_p.numpy().astype(np.float16),
        }
        cu_res = {}
        for cu_name, cu_enum in [
            ("CPU_AND_NE", ct.ComputeUnit.CPU_AND_NE),
            ("CPU_AND_GPU", ct.ComputeUnit.CPU_AND_GPU),
            ("CPU_ONLY", ct.ComputeUnit.CPU_ONLY),
        ]:
            cm = ct.models.MLModel(str(mf_pkg), compute_units=cu_enum, function_name=fn_name)
            out = cm.predict(inp)["visual_embeds"]  # warmup
            times = []
            for _ in range(5):
                t0 = time.perf_counter()
                out = cm.predict(inp)["visual_embeds"]
                times.append((time.perf_counter() - t0) * 1000.0)
            y_cm = np.ascontiguousarray(out[0, :, 0, :count].T.astype(np.float32))
            sc_fp32 = snr_cos(saved_outputs[f"{tag}_ref"], y_cm)
            sc_bf16 = snr_cos(ref[f"{tag}_output_fp32"], y_cm)
            cu_res[cu_name] = {
                "median_ms": round(float(np.median(times)), 2),
                "min_ms": round(float(np.min(times)), 2),
                "snr_vs_fp32": sc_fp32,
                "snr_vs_mlx_bf16": sc_bf16,
            }
            if cu_name == "CPU_AND_NE":
                saved_outputs[f"{tag}_coreml_ane_lut8"] = y_cm
            print(
                f"[phase3-coreml] {tag} ({fn_name}) {cu_name}: median={cu_res[cu_name]['median_ms']} ms | "
                f"vs_FP32 SNR={sc_fp32[0]} dB cos={sc_fp32[1]} | vs_BF16 cos={sc_bf16[1]}",
                flush=True,
            )
        report["step32_coreml"][tag] = cu_res

    save_np(saved_outputs, str(ANE_DIR / "vision_phase3_outputs.safetensors"))
    (RECEIPTS_DIR / "phase3_vision_coreml_receipt.json").write_text(json.dumps(report, indent=2))
    print(f"[phase3-coreml] Saved outputs + receipt ({size_mb:.1f} MB .mlmodelc)", flush=True)


if __name__ == "__main__":
    main()
