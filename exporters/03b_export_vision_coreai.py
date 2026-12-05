#!/usr/bin/env python3
"""Phase 3.2B: Export Inkling-2-Mini 318M Vision Tower to Core AI LUT8 (.aimodel -> AOT .aimodelc)
for Apple h15c ANE bake-off vs Core ML 9 LUT8 (.mlmodelc), and verify outputs via coreai.runtime + IEEE-754 FP64."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file as load_np, save_file as save_np

EXPORTERS_DIR = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "exp", str(EXPORTERS_DIR / "03_export_vision_ane.py")
)
exp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp)


def build_coreai_vision_lut8(
    buckets: list[tuple[str, int, int]],
    arch: str = "all",
    min_deployment_version: str = "27.3",
) -> tuple[Path, Path]:
    import ctypes
    from coreai_opt.common import ExportBackend
    import coreai_opt.deps._kmeans1d.core as kmeans1d_core
    from coreai_opt.palettization import KMeansPalettizer, KMeansPalettizerConfig, ModuleKMeansPalettizerConfig, PalettizationSpec
    from coreai_opt.palettization.config.palettization_config import OpKMeansPalettizerConfig
    from coreai_opt.palettization.spec.granularity import PerGroupedChannelGranularity
    from coreai_torch import TorchConverter, get_decomp_table

    # Load pre-linked _core.so directly (works around PyTorch cpp_extension unquoted -L bug on paths with spaces)
    so_path = Path.home() / "Library/Caches/torch_extensions/py312_cpu/_core/_core.so"
    kmeans1d_core._DLL = ctypes.cdll.LoadLibrary(str(so_path))

    pal_spec = PalettizationSpec(n_bits=8, granularity=PerGroupedChannelGranularity(axis=0, group_size=32))
    mod_cfg = ModuleKMeansPalettizerConfig(
        op_input_spec=None,
        op_output_spec=None,
        op_state_spec={"weight": pal_spec},
    )
    pal_cfg = KMeansPalettizerConfig(global_config=None, module_type_configs={torch.nn.Conv2d: mod_cfg})

    # Palettize ONCE with num_workers=8, then export all 3 static buckets sharing identical LUT weights!
    print("[phase3-coreai] Palettizing Vision Tower ONCE (LUT8 g=32, num_workers=8)...", flush=True)
    m = exp.Inkling2VisionANE(num_merged=buckets[0][2]).eval()
    exp.load_vision_weights(m, exp.VISION_WEIGHTS)
    m = m.half()
    ex0 = (
        torch.zeros((1, 1024, 1, buckets[0][1]), dtype=torch.float16),
        torch.ones((1, 32, 1, buckets[0][1]), dtype=torch.float16),
        torch.zeros((1, 32, 1, buckets[0][1]), dtype=torch.float16),
        torch.zeros((1, buckets[0][1], 1, 1), dtype=torch.float16),
    )
    t0 = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)
    pal = KMeansPalettizer(m, pal_cfg)
    m_prep = pal.prepare(example_inputs=ex0, num_workers=1)
    m_fin = pal.finalize(m_prep, backend=ExportBackend.CoreAI)
    print(f"[phase3-coreai] Palettized ONCE in {time.perf_counter() - t0:.1f}s", flush=True)

    conv = TorchConverter()
    for fn_name, bucket_s, num_merged in buckets:
        print(f"[phase3-coreai] Exporting entrypoint {fn_name} (S={bucket_s}, M={num_merged})...", flush=True)
        m_fin.num_merged = num_merged
        ex = (
            torch.zeros((1, 1024, 1, bucket_s), dtype=torch.float16),
            torch.ones((1, 32, 1, bucket_s), dtype=torch.float16),
            torch.zeros((1, 32, 1, bucket_s), dtype=torch.float16),
            torch.zeros((1, bucket_s, 1, 1), dtype=torch.float16),
        )
        ep = torch.export.export(m_fin, args=ex)
        ep = ep.run_decompositions(get_decomp_table())
        conv.add_exported_program(
            ep,
            input_names=["x", "cos_h", "sin_h", "attn_mask"],
            output_names=["visual_embeds"],
            entrypoint_name=fn_name,
        )

    aimodel = exp.ANE_DIR / "Inkling2VisionANE.aimodel"
    program = conv.to_coreai()
    program.save_asset(aimodel)
    print(f"[phase3-coreai] Saved Core AI asset {aimodel}", flush=True)

    aot_dir = exp.ANE_DIR / "coreai_aot"
    aot_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "xcrun", "coreai-build", "compile", str(aimodel),
        "--output", str(aot_dir),
        "--platform", "macOS",
        "--min-deployment-version", str(min_deployment_version),
        "--preferred-compute", "neural-engine",
    ]
    if arch and arch.lower() != "all":
        cmd.extend(["--architecture", arch.lower()])
    subprocess.check_call(cmd)
    print(f"[phase3-coreai] AOT compiled ({arch}) to {aot_dir}", flush=True)
    return aimodel, aot_dir


async def run_and_bench_coreai(aimodel: Path, aot_dir: Path) -> None:
    from coreai.runtime import AIModel, NDArray

    ref = load_np(str(exp.GOLDEN_DIR / "vision_ref.safetensors"))
    out_file = exp.ANE_DIR / "vision_phase3_outputs.safetensors"
    saved = dict(load_np(str(out_file))) if out_file.exists() else {}

    # Prefer compiled .aimodelc if present, else load .aimodel directly
    compiled = sorted(aot_dir.glob("*.aimodelc"))
    target = compiled[0] if compiled else aimodel
    size_mb = sum(p.stat().st_size for p in target.rglob("*") if p.is_file()) / 1e6
    print(f"[phase3-coreai] Loading {target} ({size_mb:.1f} MB)...", flush=True)

    m_tmp = exp.Inkling2VisionANE(num_merged=64).eval()
    stem = exp.load_vision_weights(m_tmp, exp.VISION_WEIGHTS)
    del m_tmp

    model = await AIModel.load(str(target))
    report = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "artifact": str(target), "size_mb": round(size_mb, 2), "runs": {}}

    for tag, fn_name, bucket_s in [("square_320", "vision_288", 288), ("rect_480x320_rgba", "vision_512", 512)]:
        x_p, cos_p, sin_p, mask_p, count = exp.preprocess_to_bc1s(ref[f"{tag}_pixel_values"], ref[f"{tag}_grid_thw"], stem, bucket_s)
        fn = model.load_function(fn_name)
        inp = {
            "x": NDArray(np.ascontiguousarray(x_p.numpy().astype(np.float16))),
            "cos_h": NDArray(np.ascontiguousarray(cos_p.numpy().astype(np.float16))),
            "sin_h": NDArray(np.ascontiguousarray(sin_p.numpy().astype(np.float16))),
            "attn_mask": NDArray(np.ascontiguousarray(mask_p.numpy().astype(np.float16))),
        }
        out = (await fn(inp))["visual_embeds"].numpy()  # warmup
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            out = (await fn(inp))["visual_embeds"].numpy()
            times.append((time.perf_counter() - t0) * 1000.0)
        y_ca = out[0, :, 0, :count].T.astype(np.float32)
        sc_fp32 = exp.snr_cos(saved[f"{tag}_ref"], y_ca) if f"{tag}_ref" in saved else (0.0, 0.0, 0.0)
        sc_bf16 = exp.snr_cos(ref[f"{tag}_output_fp32"], y_ca)
        saved[f"{tag}_coreai_ane_lut8"] = y_ca
        report["runs"][tag] = {
            "fn": fn_name,
            "median_ms": round(float(np.median(times)), 2),
            "min_ms": round(float(np.min(times)), 2),
            "snr_vs_fp32": sc_fp32,
            "snr_vs_mlx_bf16": sc_bf16,
        }
        print(f"[phase3-coreai] {tag} ({fn_name}): median={report['runs'][tag]['median_ms']} ms | vs_FP32 SNR={sc_fp32[0]} dB cos={sc_fp32[1]}", flush=True)

    save_np(saved, str(out_file))
    (exp.RECEIPTS_DIR / "phase3_vision_coreai_receipt.json").write_text(json.dumps(report, indent=2))
    print(f"[phase3-coreai] Saved Core AI receipt ({size_mb:.1f} MB)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export & AOT-compile Inkling-2-Mini 318M Vision Tower (LUT8 ANE).")
    ap.add_argument("--arch", default="all", help="Target Core AI arch ('all' for every Apple Silicon chip, or e.g. h15c/h16c/h17c)")
    ap.add_argument("--min-deployment-version", default="27.3")
    ap.add_argument("--skip-bench", action="store_true", help="Export and AOT-compile only, skip reference parity benchmark")
    args = ap.parse_args()

    buckets = [("vision_288", 288, 64), ("vision_512", 512, 120), ("vision_1056", 1056, 256)]
    aimodel, aot_dir = build_coreai_vision_lut8(buckets, arch=args.arch, min_deployment_version=args.min_deployment_version)
    if not args.skip_bench:
        asyncio.run(run_and_bench_coreai(aimodel, aot_dir))


if __name__ == "__main__":
    main()
