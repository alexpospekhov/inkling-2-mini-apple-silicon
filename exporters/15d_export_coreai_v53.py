#!/usr/bin/env python3
"""Turbo V5.3 (M3 Max apple9 Max-Silicon) Full 6-Bundle Core AI Exporter (`artifacts/coreai_full_llm_v53/`).

Exports 6 stateless AOT `.h15c.aimodelc` bundles (`--min-deployment-version 27.3 --architecture h15c`)
leaving `v52/`, `v5/`, and `v4/` 100% untouched:
  - Static-8192 Demand-Paged Q8 Global KV (`524,288` tokens = 512K)
  - Embed  : `embed_{1, 4, 16, 256, 1024}`
  - Stage0..3: `{decode, verify4, verify16, prefill256, prefill1024}`
  - DSpark : `ingest_{1, 4, 16, 256, 1024}` (fast Q4 HMMA!) + `propose_b{2,3}_c*`
"""
from __future__ import annotations

import argparse, gc, json, os, resource, shutil, subprocess, sys, time
from pathlib import Path

os.environ.setdefault("USE_OS_COREAI", "1")

import torch
import torch.nn as nn
from coreai_torch import TorchConverter, get_decomp_table

EXPORTERS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPORTERS_DIR))
import coreai_inkling2_lib as lib
import coreai_inkling2_stages as stg_v3
import coreai_inkling2_stages_v53 as stg_v53

lib.default_coreai_tmpdir()

ROOT = EXPORTERS_DIR.parent
OUT_DIR = ROOT / "artifacts" / "coreai_full_llm_v53"
RECEIPT = ROOT / "receipts" / "phase14_e044d_v53_export.json"

V53_PAGES = 8192
STAGE_EPS_V53 = [("decode", 1), ("verify4", 4), ("verify16", 16), ("prefill256", 256), ("prefill1024", 1024)]
EMBED_LENS_V53 = (1, 4, 16, 256, 1024)
DSPARK_INGEST_LENS_V53 = (1, 4, 16, 256, 1024)

BUNDLE_NAMES = {
    "embed": "Inkling2_Embed",
    "stage0": "Inkling2_Stage0_PreLoop",
    "stage1": "Inkling2_Stage1_LoopA",
    "stage2": "Inkling2_Stage2_LoopB",
    "stage3": "Inkling2_Stage3_PostHead",
    "dspark": "Inkling2DSpark",
}


def dir_mb(p: Path) -> float:
    if not p.exists(): return 0.0
    if p.is_file(): return round(p.stat().st_size / 1e6, 2)
    return round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6, 2)


def aot_compile_h15c(
    aimodel: Path, out_dir: Path, stem: str, arch: str = "auto", min_deployment_version: str = "27.3"
) -> tuple[bool, float, Path | None, str]:
    return lib.aot_compile_bundle(
        aimodel, out_dir, stem, arch=arch, min_deployment_version=min_deployment_version, preferred_compute="gpu"
    )


def export_one_bundle(kind: str) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = BUNDLE_NAMES[kind]
    aimodel = OUT_DIR / f"{stem}.aimodel"
    t0 = time.perf_counter()
    idx = lib.load_m1_index()
    conv = TorchConverter()
    conv.register_custom_kernels(stg_v53.ALL_V53_KERNELS)
    eps: list[str] = []

    pos0 = torch.zeros(1, dtype=torch.int32)
    um0 = torch.zeros(1, dtype=torch.float32)
    kv_swa0 = torch.zeros(5, 2, 8, lib.SWA_WINDOW, 128, dtype=torch.float16)
    ds_swa0 = torch.zeros(2, 2, 8, lib.SWA_WINDOW, 128, dtype=torch.float16)
    kv_q8_0 = torch.zeros(V53_PAGES, 2, 8, 64, 128, dtype=torch.int8)
    kv_sc_0 = torch.zeros(V53_PAGES, 2, 8, 64, dtype=torch.float16)
    kv_mm_0 = torch.zeros(V53_PAGES, 8, 2, 128, dtype=torch.int8)
    kv_ms_0 = torch.zeros(V53_PAGES, 8, dtype=torch.float16)
    pt0 = torch.arange(V53_PAGES, dtype=torch.int32)
    qcfg0 = torch.zeros(4, dtype=torch.int32)
    ckv0 = torch.zeros(6, 2, 3, lib.KV_DIM, dtype=torch.float16)
    chm0 = torch.zeros(6, 2, 3, lib.HIDDEN, dtype=torch.float16)

    if kind == "embed":
        core = stg_v3.Inkling2EmbedCore(idx).eval()
        for L in EMBED_LENS_V53:
            name = f"embed_{L}"
            ep = torch.export.export(core, (torch.zeros(L, dtype=torch.int32),), strict=False).run_decompositions(get_decomp_table())
            conv.add_exported_program(ep, entrypoint_name=name, input_names=["token_ids"], output_names=["hidden"])
            eps.append(name)

    elif kind == "stage0":
        core = stg_v53.Inkling2Stage0V53Core(idx).eval()
        in_names = ["hidden", "pos", "kv_swa", "kv_glob_q8", "kv_glob_sc", "kv_mm", "kv_mm_sc", "page_table", "quest_cfg", "conv_kv", "conv_hm"]
        for name, L in STAGE_EPS_V53:
            ex = (torch.zeros(L, lib.HIDDEN, dtype=torch.float16), pos0, kv_swa0, kv_q8_0, kv_sc_0, kv_mm_0, kv_ms_0, pt0, qcfg0, ckv0, chm0)
            ep = torch.export.export(core, ex, strict=False).run_decompositions(get_decomp_table())
            assert len(ep.graph_signature.buffers_to_mutate) == 0
            conv.add_exported_program(ep, entrypoint_name=name, input_names=in_names,
                                      output_names=["hidden_out", "blocks_out", "tap_5", "new_k", "new_v", "raw_kv", "raw_hm"])
            eps.append(name)

    elif kind in ("stage1", "stage2"):
        is_s2 = (kind == "stage2")
        core = (stg_v53.Inkling2Stage2V53Core if is_s2 else stg_v53.Inkling2Stage1V53Core)(idx).eval()
        n_blk_in = 2 if is_s2 else 1
        in_names = ["hidden", "blocks", "pos", "msgs", "use_msg", "kv_swa", "kv_glob_q8", "kv_glob_sc", "kv_mm", "kv_mm_sc", "page_table", "quest_cfg", "conv_kv", "conv_hm"]
        out_names = (["hidden_out", "blocks_out", "tap_before_l17", "next_msgs_s1", "next_msgs_s2", "new_k", "new_v", "raw_kv", "raw_hm"]
                     if is_s2 else ["hidden_out", "blocks_out", "tap_before_l11", "new_k", "new_v", "raw_kv", "raw_hm"])
        for name, L in STAGE_EPS_V53:
            ex = (torch.zeros(L, lib.HIDDEN, dtype=torch.float16), torch.zeros(n_blk_in, L, lib.HIDDEN, dtype=torch.float32),
                  pos0, torch.zeros(6, 4, L, lib.HIDDEN, dtype=torch.float32), um0,
                  kv_swa0, kv_q8_0, kv_sc_0, kv_mm_0, kv_ms_0, pt0, qcfg0, ckv0, chm0)
            ep = torch.export.export(core, ex, strict=False).run_decompositions(get_decomp_table())
            assert len(ep.graph_signature.buffers_to_mutate) == 0
            conv.add_exported_program(ep, entrypoint_name=name, input_names=in_names, output_names=out_names)
            eps.append(name)

    elif kind == "stage3":
        core = stg_v53.Inkling2Stage3V53Core(idx).eval()
        in_names = ["hidden", "blocks", "pos", "kv_swa", "kv_glob_q8", "kv_glob_sc", "kv_mm", "kv_mm_sc", "page_table", "quest_cfg", "conv_kv", "conv_hm"]
        for name, L in STAGE_EPS_V53:
            ex = (torch.zeros(L, lib.HIDDEN, dtype=torch.float16), torch.zeros(3, L, lib.HIDDEN, dtype=torch.float32),
                  pos0, kv_swa0, kv_q8_0, kv_sc_0, kv_mm_0, kv_ms_0, pt0, qcfg0, ckv0, chm0)
            ep = torch.export.export(core, ex, strict=False).run_decompositions(get_decomp_table())
            assert len(ep.graph_signature.buffers_to_mutate) == 0
            conv.add_exported_program(ep, entrypoint_name=name, input_names=in_names,
                                      output_names=["logits", "tap_48", "new_k", "new_v", "raw_kv", "raw_hm"])
            eps.append(name)

    elif kind == "dspark":
        core = stg_v53.Inkling2DSparkV53Core().eval()
        class _WIng(nn.Module):
            def __init__(self, c, n): super().__init__(); self.c = c; self.register_buffer("so", torch.arange(n, dtype=torch.int32))
            def forward(self, taps, ctx_pos): return self.c.run_ingest(taps, ctx_pos, self.so)
        class _WProp(nn.Module):
            def __init__(self, c, b, n): super().__init__(); self.c, self.b, self.n = c, b, n; self.register_buffer("so", torch.arange(n, dtype=torch.int32))
            def forward(self, taps, ctx_pos, a_emb, a_id, ds_swa, ds_q8, ds_sc, ds_pt):
                return self.c.run_propose(taps, ctx_pos, a_emb, a_id, ds_swa, ds_q8, ds_sc, ds_pt, self.b, self.n, self.so)
        for C in DSPARK_INGEST_LENS_V53:
            name = f"ingest_{C}"
            ep = torch.export.export(_WIng(core, C).eval(), (torch.zeros(4, C, lib.HIDDEN, dtype=torch.float16), pos0), strict=False).run_decompositions(get_decomp_table())
            conv.add_exported_program(ep, entrypoint_name=name, input_names=["taps", "ctx_pos"], output_names=["new_k", "new_v"])
            eps.append(name)
        for B, c_list in ((2, (1, 2, 3)), (3, (1, 2, 3, 4))):
            for C in c_list:
                name = f"propose_b{B}_c{C}"
                ex = (torch.zeros(4, C, lib.HIDDEN, dtype=torch.float16), pos0,
                      torch.zeros(1, lib.HIDDEN, dtype=torch.float16), torch.zeros(1, dtype=torch.int32),
                      ds_swa0, kv_q8_0, kv_sc_0, pt0)
                ep = torch.export.export(_WProp(core, B, C).eval(), ex, strict=False).run_decompositions(get_decomp_table())
                conv.add_exported_program(ep, entrypoint_name=name,
                                          input_names=["taps", "ctx_pos", "anchor_emb", "anchor_id", "ds_kv_swa", "ds_kv_glob_q8", "ds_kv_glob_sc", "ds_page_table"],
                                          output_names=["draft_tokens", "new_k", "new_v"])
                eps.append(name)

    prog = conv.to_coreai()
    del core; gc.collect()
    if aimodel.exists(): shutil.rmtree(aimodel)
    prog.save_asset(aimodel)
    export_s = round(time.perf_counter() - t0, 2)
    peak_rss_gb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 3)
    del prog, conv; gc.collect()
    aim_mb = dir_mb(aimodel)
    print(f"[Turbo V5.3] Saved {stem}.aimodel: {aim_mb:.2f} MB in {export_s:.2f}s (peak RSS {peak_rss_gb:.3f} GB)", flush=True)
    aot_ok, aot_s, aot_path, aot_err = aot_compile_h15c(aimodel, OUT_DIR, stem)
    aot_mb = dir_mb(aot_path) if aot_path else 0.0
    print(f"[Turbo V5.3] AOT h15c 27.3 {stem}: ok={aot_ok} in {aot_s:.2f}s -> {aot_mb:.2f} MB", flush=True)
    if aot_ok and aimodel.exists(): shutil.rmtree(aimodel)
    if not aot_ok: print(f"[Turbo V5.3] AOT ERROR:\n{aot_err}", flush=True)
    return {"kind": kind, "stem": stem, "entrypoints": eps, "aimodel_mb": aim_mb,
            "export_s": export_s, "peak_rss_gb": peak_rss_gb, "aot_ok": aot_ok, "aot_s": aot_s, "aot_mb": aot_mb, "aot_err": aot_err}


def main():
    global OUT_DIR, RECEIPT
    ap = argparse.ArgumentParser(description="Export & AOT-compile Pure Apple Core AI 512K (V5.3/V5.4).")
    ap.add_argument("--one", choices=list(BUNDLE_NAMES.keys()))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--arch", default="auto", help="Target Core AI arch ('auto', 'all', or e.g. h14c/h15c/h16c/h17c)")
    ap.add_argument("--weights-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    resolved_arch = lib.detect_coreai_arch(args.arch)
    os.environ["INKLING2_COREAI_ARCH"] = resolved_arch
    if args.weights_dir is not None:
        lib.M1_DIR = args.weights_dir.expanduser().resolve()
        os.environ["INKLING2_WEIGHTS_DIR"] = str(lib.M1_DIR)
    if args.out_dir is not None:
        OUT_DIR = args.out_dir.expanduser().resolve()
        RECEIPT = OUT_DIR / "v53_export_receipt.json"

    if args.one:
        m = export_one_bundle(args.one)
        (OUT_DIR / f"_meta_{args.one}.json").write_text(json.dumps(m, indent=2))
        sys.exit(0 if m["aot_ok"] else 1)
    if args.all:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        RECEIPT.parent.mkdir(parents=True, exist_ok=True)
        t_all = time.perf_counter()
        bundles = {}
        child_env = os.environ.copy()
        for k in ("embed", "stage0", "stage1", "stage2", "stage3", "dspark"):
            print(f"\n=== Exporting V5.3 bundle ({resolved_arch}): {k} ===", flush=True)
            r = subprocess.run([sys.executable, __file__, "--one", k, "--arch", resolved_arch, "--out-dir", str(OUT_DIR)], env=child_env)
            if r.returncode != 0:
                raise RuntimeError(f"Export failed for {k}")
            bundles[k] = json.loads((OUT_DIR / f"_meta_{k}.json").read_text())
        tot_s = round(time.perf_counter() - t_all, 2)
        tot_mb = round(sum(b["aot_mb"] for b in bundles.values()), 2)
        max_rss = round(max(b["peak_rss_gb"] for b in bundles.values()), 3)
        rec = {"experiment_id": "E-044d", "arch": resolved_arch, "total_s": tot_s, "total_mb": tot_mb, "max_rss_gb": max_rss, "bundles": bundles}
        RECEIPT.write_text(json.dumps(rec, indent=2))
        print(f"\n[Turbo V5.3 ALL 6 BUNDLES DONE ({resolved_arch})] {tot_mb:.1f} MB in {tot_s:.1f}s (max RSS {max_rss:.2f} GB) -> {RECEIPT}", flush=True)


if __name__ == "__main__":
    main()
