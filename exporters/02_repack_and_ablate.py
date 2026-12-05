#!/usr/bin/env python3
"""Phase 2: Apple-native weight repack (M0 lossless) and M1-M4 ablation harness on M3 Max.

Variants evaluated honestly against Phase 1 golden reference:
  M0      : Lossless Apple MLX native layout (L0-L19 NVFP4 + L20-L23 MXFP8 + BF16 dense + FP32 control)
  M1      : M0 + embed_tokens / lm_head / attention (q/k/v/r/o/gate) -> 8-bit affine (g64)
            (Loop Controllers strictly BF16, AttnRes / routers / sink_proj / sconv untouched!)
  M2a/M2b : M1 + DSpark 3-layer DFlare quantized to 8-bit affine (~320 MB) & 4-bit affine (~170 MB)
            (markov_head.* strictly untouched BF16/FP32!)
  M3a     : M1 + L0-L19 NVFP4 dequant->MLX affine 4-bit (g64) speed/KL ablation for M1-M4 Macs
  M3b     : M1 + L20-L23 MXFP8 dequant->MLX affine 6-bit (g64) size/KL ablation for 32GB Macs
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten
from safetensors.numpy import load_file as load_np_safetensors

UPSTREAM_DIR = Path("./models/thinkingmachines/Inkling-2-Mini")
WORK_DIR = Path(".")
GOLDEN_DIR = WORK_DIR / "fixtures" / "golden_ref"
REBUILD_DIR = WORK_DIR / "rebuilt_weights"
RECEIPTS_DIR = WORK_DIR / "receipts"
REBUILD_DIR.mkdir(parents=True, exist_ok=True)
RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)


def kl_divergence(ref_logits: np.ndarray, cand_logits: np.ndarray) -> float:
    r = ref_logits.astype(np.float64)
    c = cand_logits.astype(np.float64)
    r -= r.max()
    c -= c.max()
    pr = np.exp(r)
    pr /= pr.sum()
    log_pr = np.log(np.clip(pr, 1e-12, 1.0))
    pc = np.exp(c)
    pc /= pc.sum()
    log_pc = np.log(np.clip(pc, 1e-12, 1.0))
    return float(np.sum(pr * (log_pr - log_pc)))


def measure_footprint_summary(pid: int) -> dict:
    try:
        out = subprocess.check_output(
            ["footprint", "--pid", str(pid), "-f", "bytes", "--wired", "--swapped"],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=15,
        )
        lines = [l.strip() for l in out.splitlines() if any(k in l for k in ("phys_footprint", "IOAccelerator", "TOTAL"))]
        return {"lines": lines[:10]}
    except Exception as e:
        return {"error": str(e)}


def save_sharded_safetensors(weights: dict[str, mx.array], out_dir: Path, max_shard_bytes: int = 4_500_000_000) -> dict:
    """Save MLX weights into <=4.5GB safetensors shards + index.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    shards: list[dict[str, mx.array]] = []
    cur: dict[str, mx.array] = {}
    cur_bytes = 0
    for k in sorted(weights.keys()):
        v = weights[k]
        nb = v.nbytes
        if cur and cur_bytes + nb > max_shard_bytes:
            shards.append(cur)
            cur = {}
            cur_bytes = 0
        cur[k] = v
        cur_bytes += nb
    if cur:
        shards.append(cur)

    weight_map = {}
    total_bytes = 0
    n = len(shards)
    for idx, shard in enumerate(shards, 1):
        fname = f"model-{idx:05d}-of-{n:05d}.safetensors"
        mx.save_safetensors(str(out_dir / fname), shard)
        for k, v in shard.items():
            weight_map[k] = fname
            total_bytes += v.nbytes

    index = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
    with open(out_dir / "model.safetensors.index.json", "w") as f:
        json.dump(index, f, indent=2)
    return {"num_shards": n, "total_bytes": total_bytes, "total_gb": round(total_bytes / 1e9, 3)}


def copy_metadata_files(dst_dir: Path, extra_config: dict | None = None) -> None:
    for fname in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "processor_config.json",
        "generation_config.json",
    ):
        src = UPSTREAM_DIR / fname
        if src.exists():
            shutil.copy2(src, dst_dir / fname)
    with open(UPSTREAM_DIR / "config.json") as f:
        cfg = json.load(f)
    if extra_config:
        cfg.update(extra_config)
    with open(dst_dir / "config.json", "w") as f:
        json.dump(cfg, f, indent=2)


def evaluate_model_variant(name: str, model, processor, golden_meta: dict, golden_tensors: dict, dspark=None) -> dict:
    """Measure KL divergence, greedy top-1 match, arithmetic sanity, prefill/decode tok/s, and DSpark acceptance."""
    lm = model.language_model
    mx.reset_peak_memory()
    kls = []
    top1_matches = 0
    total_prompts = 0
    prefill_speeds = []
    decode_speeds = []
    arith_ok = False

    # Warmup 4 tokens so Metal JIT is compiled before timing this variant
    w_ids = golden_meta["text_prompts"][0]["prompt_token_ids"]
    w_cache = lm.make_cache()
    w_h = lm.model(mx.array([w_ids], dtype=mx.int32), cache=w_cache)
    w_y = mx.argmax(lm._logits_from_norm(w_h[:, -1:, :])[0, -1])
    mx.eval(w_y)
    for _ in range(4):
        w_out = lm(w_y.reshape(1, 1), cache=w_cache)
        w_y = mx.argmax(w_out.logits[0, -1])
        mx.eval(w_y)

    for rec in golden_meta["text_prompts"]:
        pid = rec["id"]
        ids = rec["prompt_token_ids"]
        ref_logits = golden_tensors[f"{pid}_prefill_logits_fp32"]
        ref_toks = rec["greedy_token_ids"]

        x = mx.array([ids], dtype=mx.int32)
        cache = lm.make_cache()
        t0 = time.perf_counter()
        h = lm.model(x, cache=cache)
        logits = lm._logits_from_norm(h[:, -1:, :])
        mx.eval(logits)
        prefill_s = time.perf_counter() - t0
        cand_logits = np.array(logits[0, 0].astype(mx.float32))

        kl = kl_divergence(ref_logits, cand_logits)
        kls.append(kl)
        top1_ref = int(np.argmax(ref_logits))
        top1_cand = int(np.argmax(cand_logits))
        if top1_ref == top1_cand:
            top1_matches += 1
        total_prompts += 1

        eos_id = getattr(model.config, "eos_token_id", None) or 200006
        stop_ids = (set(eos_id) if isinstance(eos_id, list) else {int(eos_id)}) | {200006}
        y = mx.array(top1_cand, dtype=mx.int32)
        gen = []
        n_steps = min(64, len(ref_toks))
        t1 = time.perf_counter()
        for _ in range(n_steps):
            out = lm(y.reshape(1, 1), cache=cache)
            nxt_y = mx.argmax(out.logits[0, -1])
            mx.async_eval(nxt_y)
            tok = int(y.item())
            gen.append(tok)
            y = nxt_y
            if tok in stop_ids:
                break
        mx.eval(y)
        decode_s = time.perf_counter() - t1
        prefill_speeds.append(len(ids) / max(prefill_s, 1e-6))
        decode_speeds.append(len(gen) / max(decode_s, 1e-6))

        if pid == "arith_en":
            txt = processor.tokenizer.decode(gen, skip_special_tokens=True)
            arith_ok = ("391" in txt) and ("12" in txt)

    dspark_res = {}
    if dspark is not None:
        from mlx_vlm.speculative.cache_state import rollback_speculative_cache, start_speculative_cache

        dspark.bind(model)
        code_rec = next(r for r in golden_meta["text_prompts"] if r["id"] == "code_swift")
        ids = code_rec["prompt_token_ids"]
        tap_ids = dspark.config.target_layer_ids
        eos_id = getattr(model.config, "eos_token_id", None) or 200006
        stop_ids = (set(eos_id) if isinstance(eos_id, list) else {int(eos_id)}) | {200006}
        greedy = lambda lg: mx.argmax(lg, axis=-1)
        for bsize in (2, 3, 4, 8):
            cache = lm.make_cache()
            dcache = dspark.make_cache()
            x = mx.array([ids], dtype=mx.int32)
            h, taps = lm.model(x, cache=cache, capture_layer_ids=tap_ids)
            lg = lm._logits_from_norm(h[:, -1:, :])
            anchor = int(mx.argmax(lg[0, 0]).item())
            concat_taps = mx.concatenate(taps, axis=-1)
            mx.eval(concat_taps)

            accepted_lens = []
            draft_times = []
            tokens_produced = 1
            t_start = time.perf_counter()
            for _ in range(16):
                td0 = time.perf_counter()
                draft_toks = dspark.draft_block(anchor, concat_taps, dcache, bsize, greedy)
                mx.eval(draft_toks)
                draft_times.append((time.perf_counter() - td0) * 1000.0)
                proposed = np.array(draft_toks).reshape(-1).tolist()
                verify_in = mx.array([[anchor] + proposed], dtype=mx.int32)
                tx = start_speculative_cache(cache, len(proposed) + 1)
                vh, vtaps = lm.model(verify_in, cache=cache, capture_layer_ids=tap_ids, speculative_verify=True)
                vlogits = lm._logits_from_norm(vh)
                vpreds = np.array(mx.argmax(vlogits[0], axis=-1)).tolist()
                acc = 0
                for p, vp in zip(proposed, vpreds[:-1]):
                    if p == vp:
                        acc += 1
                    else:
                        break
                rollback_speculative_cache(cache, tx, acc, len(proposed) + 1)
                accepted_lens.append(acc)
                next_anchor = vpreds[acc]
                tokens_produced += acc + 1
                anchor = next_anchor
                concat_taps = mx.concatenate([t[:, : acc + 1, :] for t in vtaps], axis=-1)
                mx.eval(concat_taps)
                if anchor in stop_ids:
                    break
            total_s = time.perf_counter() - t_start
            dspark_res[f"b{bsize}"] = {
                "mean_accepted": round(float(np.mean(accepted_lens)), 3),
                "mean_draft_ms": round(float(np.mean(draft_times)), 2),
                "eff_tok_s": round(tokens_produced / max(total_s, 1e-6), 2),
            }

    return {
        "variant": name,
        "mean_kl": round(float(np.mean(kls)), 6),
        "max_kl": round(float(np.max(kls)), 6),
        "top1_match": f"{top1_matches}/{total_prompts}",
        "arith_17x23_ok": arith_ok,
        "prefill_tok_s": round(float(np.mean(prefill_speeds)), 2),
        "decode_tok_s": round(float(np.mean(decode_speeds)), 2),
        "mlx_peak_gb": round(mx.get_peak_memory() / 1e9, 3),
        "footprint": measure_footprint_summary(os.getpid()),
        "dspark": dspark_res,
    }


def ensure_bf16_affine_scales(module: nn.Module) -> None:
    """VisualInference catch: affine scales/biases MUST be bfloat16 (fp16/fp32 causes 3x slowdown in MLX)."""
    for _, m in module.named_modules():
        if getattr(m, "mode", None) == "affine":
            if hasattr(m, "scales") and m.scales.dtype != mx.bfloat16:
                m.scales = m.scales.astype(mx.bfloat16)
            if hasattr(m, "biases") and m.biases is not None and m.biases.dtype != mx.bfloat16:
                m.biases = m.biases.astype(mx.bfloat16)


def quantize_dense_m1(model, include_lm_head: bool = True) -> dict:
    """M1: Quantize embed_tokens + self_attn.{q,k,v,r,o,gate}_proj (+ optionally lm_head) to 8-bit affine (g64, bf16 scales).
    Strictly preserves: Loop Controllers (BF16), AttnRes/gate.bias/routers (FP32), sink_proj, sconv, Vision."""
    attn_targets = {"q_proj", "k_proj", "v_proj", "r_proj", "o_proj", "gate_proj"}

    matched = []

    def predicate(path: str, module: nn.Module) -> bool:
        hit = False
        if path == "language_model.model.embed_tokens":
            hit = isinstance(module, nn.Embedding)
        elif include_lm_head and path == "language_model.lm_head":
            hit = isinstance(module, nn.Linear)
        elif ".self_attn." in path and path.rsplit(".", 1)[-1] in attn_targets:
            hit = isinstance(module, nn.Linear)
        if hit:
            matched.append(path)
        return hit

    nn.quantize(model, group_size=64, bits=8, mode="affine", class_predicate=predicate)
    ensure_bf16_affine_scales(model)
    mx.eval(model.parameters())
    print(f"[phase2] quantize_dense_m1(include_lm_head={include_lm_head}): quantized {len(matched)} modules", flush=True)
    return {"group_size": 64, "bits": 8, "mode": "affine", "include_lm_head": include_lm_head, "count": len(matched)}


def quantize_dspark(dspark, bits: int = 8, group_size: int = 64) -> None:
    """Compress DSpark 3-layer dense backbone only; NEVER quantize markov_head.*."""
    def predicate(path: str, module: nn.Module) -> bool:
        if path.startswith("markov_head"):
            return False
        return isinstance(module, nn.Linear)

    nn.quantize(dspark, group_size=group_size, bits=bits, mode="affine", class_predicate=predicate)
    ensure_bf16_affine_scales(dspark)
    mx.eval(dspark.parameters())


def convert_nvfp4_experts_to_affine4(model, group_size: int = 64) -> None:
    """M3a ablation: dequantize L0-L19 native NVFP4 experts (with weight_scale_2) -> MLX affine 4-bit."""
    from mlx_vlm.models.switch_layers import QuantizedSwitchLinear

    for idx in range(20):
        smlp = model.language_model.model.layers[idx].mlp.switch_mlp
        for pname in ("gate_proj", "up_proj", "down_proj"):
            proj = getattr(smlp, pname)
            if getattr(proj, "mode", None) != "nvfp4":
                continue
            w = mx.dequantize(proj.weight, proj.scales, group_size=proj.group_size, bits=proj.bits, mode="nvfp4")
            if hasattr(proj, "global_scale"):
                gs = proj.global_scale.astype(mx.float32)
                w = (w.astype(mx.float32) * gs.reshape(-1, 1, 1)).astype(mx.bfloat16)
            qw, qs, qb = mx.quantize(w, group_size=group_size, bits=4, mode="affine")
            new_l = QuantizedSwitchLinear(proj.input_dims, proj.output_dims, proj.num_experts, bias=False, group_size=group_size, bits=4, mode="affine")
            new_l.weight, new_l.scales, new_l.biases = qw, qs.astype(mx.bfloat16), qb.astype(mx.bfloat16)
            setattr(smlp, pname, new_l)
            mx.eval(new_l.parameters())
            del w
        mx.clear_cache()


def convert_mxfp8_tail_to_affine(model, bits: int = 6, group_size: int = 64) -> None:
    """M3b ablation: dequantize L20-L23 MXFP8 experts -> MLX affine 6-bit/4-bit."""
    from mlx_vlm.models.switch_layers import QuantizedSwitchLinear

    for idx in range(20, 24):
        smlp = model.language_model.model.layers[idx].mlp.switch_mlp
        for pname in ("gate_proj", "up_proj", "down_proj"):
            proj = getattr(smlp, pname)
            if getattr(proj, "mode", None) != "mxfp8":
                continue
            w = mx.dequantize(proj.weight, proj.scales, group_size=proj.group_size, bits=proj.bits, mode="mxfp8").astype(mx.bfloat16)
            qw, qs, qb = mx.quantize(w, group_size=group_size, bits=bits, mode="affine")
            new_l = QuantizedSwitchLinear(proj.input_dims, proj.output_dims, proj.num_experts, bias=False, group_size=group_size, bits=bits, mode="affine")
            new_l.weight, new_l.scales, new_l.biases = qw, qs.astype(mx.bfloat16), qb.astype(mx.bfloat16)
            setattr(smlp, pname, new_l)
            mx.eval(new_l.parameters())
            del w
        mx.clear_cache()


def main() -> None:
    from mlx_vlm.models.inkling2.processing_inkling2 import Inkling2Processor
    from mlx_vlm.speculative.drafters import load_drafter
    from mlx_vlm.utils import load_model

    with open(GOLDEN_DIR / "baseline_receipt.json") as f:
        golden_meta = json.load(f)
    golden_tensors = load_np_safetensors(str(GOLDEN_DIR / "text_tensors.safetensors"))

    results = []

    # 1. Load upstream & build M0 lossless Apple MLX repack
    print("[phase2] Loading upstream model for M0 lossless repack...", flush=True)
    model = load_model(UPSTREAM_DIR, lazy=False)
    processor = Inkling2Processor.from_pretrained(str(UPSTREAM_DIR))
    dspark_bf16, _ = load_drafter(str(UPSTREAM_DIR))
    mx.eval(model.parameters(), dspark_bf16.parameters())

    m0_dir = REBUILD_DIR / "M0-lossless-apple-mlx"
    flat_all = dict(tree_flatten(model.parameters()))
    vision_w = {k: v for k, v in flat_all.items() if k.startswith("vision_tower.")}
    llm_w = {k: v for k, v in flat_all.items() if not k.startswith("vision_tower.")}
    m0_info = save_sharded_safetensors(llm_w, m0_dir)
    mx.save_safetensors(str(m0_dir / "vision_tower.safetensors"), vision_w)
    mx.save_safetensors(str(m0_dir / "dspark_bf16.safetensors"), dict(tree_flatten(dspark_bf16.parameters())))
    copy_metadata_files(m0_dir, {"apple_repack_variant": "M0-lossless-native"})

    # 100% bit-exact equality verification on M0 reload
    reloaded_count = 0
    for shard_file in sorted(m0_dir.glob("model-*.safetensors")):
        loaded_shard = mx.load(str(shard_file))
        for k, v in loaded_shard.items():
            ref = llm_w[k]
            assert v.shape == ref.shape and v.dtype == ref.dtype, f"Mismatch meta on {k}"
            assert bool(mx.array_equal(v, ref).item()), f"Bit mismatch on {k}"
            reloaded_count += 1
    print(f"[phase2] M0 lossless repack verified 100% bit-exact ({reloaded_count} tensors, {m0_info['total_gb']} GB LLM)", flush=True)

    r_m0 = evaluate_model_variant("M0_lossless_NVFP4_MXFP8_BF16", model, processor, golden_meta, golden_tensors, dspark=dspark_bf16)
    r_m0["llm_weights_gb"] = m0_info["total_gb"]
    r_m0["m0_bit_exact_tensors"] = reloaded_count
    results.append(r_m0)
    print(f"[phase2] M0 result: {json.dumps(r_m0)}", flush=True)

    # 2a. M1a: Dense 8-bit affine on embed + attention ONLY (keep lm_head BF16 + fused BF16->FP32 GEMV)
    print("[phase2] Applying M1a dense 8-bit affine (embed + attn, lm_head BF16)...", flush=True)
    quantize_dense_m1(model, include_lm_head=False)
    r_m1a = evaluate_model_variant("M1a_attn_Q8_head_BF16", model, processor, golden_meta, golden_tensors, dspark=dspark_bf16)
    results.append(r_m1a)
    print(f"[phase2] M1a result: {json.dumps(r_m1a)}", flush=True)

    # 2b. M1b (full M1): also quantize lm_head to 8-bit affine (g64, bf16 scales); keep backup in case KL fails
    saved_bf16_head = model.language_model.lm_head
    print("[phase2] Applying M1b (+ lm_head 8-bit affine)...", flush=True)
    quantize_dense_m1(model, include_lm_head=True)
    r_m1 = evaluate_model_variant("M1b_dense_Q8_head_Q8_dspark_BF16", model, processor, golden_meta, golden_tensors, dspark=dspark_bf16)
    results.append(r_m1)
    print(f"[phase2] M1b result: {json.dumps(r_m1)}", flush=True)

    # Select M1 winner cleanly: prefer M1b if KL < 0.005 & arith ok & faster/equal, else revert lm_head to BF16 (M1a)
    if r_m1["mean_kl"] < 0.005 and r_m1["arith_17x23_ok"] and r_m1["decode_tok_s"] >= r_m1a["decode_tok_s"] * 0.98:
        m1_tag = "M1b-dense-q8-head-q8"
        del saved_bf16_head
    else:
        print("[phase2] Reverting lm_head to BF16 (M1a won KL/speed gate!)", flush=True)
        model.language_model.lm_head = saved_bf16_head
        m1_tag = "M1a-attn-q8-head-bf16"
        r_m1 = r_m1a
    m1_dir = REBUILD_DIR / "M1-apple-mixed-q8"
    m1_llm = {k: v for k, v in tree_flatten(model.parameters()) if not k.startswith("vision_tower.")}
    m1_info = save_sharded_safetensors(m1_llm, m1_dir)
    copy_metadata_files(m1_dir, {"apple_repack_variant": m1_tag})
    r_m1["llm_weights_gb"] = m1_info["total_gb"]
    print(f"[phase2] Saved winning M1 ({m1_tag}, {m1_info['total_gb']} GB) to {m1_dir}", flush=True)

    # M2a: DSpark 8-bit affine
    dspark_q8, _ = load_drafter(str(UPSTREAM_DIR))
    quantize_dspark(dspark_q8, bits=8, group_size=64)
    q8_bytes = sum(v.nbytes for _, v in tree_flatten(dspark_q8.parameters()))
    mx.save_safetensors(str(m1_dir / "dspark_q8.safetensors"), dict(tree_flatten(dspark_q8.parameters())))
    r_m2a = evaluate_model_variant("M2a_M1_plus_dspark_Q8", model, processor, golden_meta, golden_tensors, dspark=dspark_q8)
    r_m2a["dspark_mb"] = round(q8_bytes / 1e6, 1)
    results.append(r_m2a)
    print(f"[phase2] M2a result: {json.dumps(r_m2a)}", flush=True)

    # M2b: DSpark 4-bit affine
    dspark_q4, _ = load_drafter(str(UPSTREAM_DIR))
    quantize_dspark(dspark_q4, bits=4, group_size=64)
    q4_bytes = sum(v.nbytes for _, v in tree_flatten(dspark_q4.parameters()))
    mx.save_safetensors(str(m1_dir / "dspark_q4.safetensors"), dict(tree_flatten(dspark_q4.parameters())))
    r_m2b = evaluate_model_variant("M2b_M1_plus_dspark_Q4", model, processor, golden_meta, golden_tensors, dspark=dspark_q4)
    r_m2b["dspark_mb"] = round(q4_bytes / 1e6, 1)
    results.append(r_m2b)
    print(f"[phase2] M2b result: {json.dumps(r_m2b)}", flush=True)

    # 3. M3a: L0-L19 NVFP4 -> MLX affine 4-bit (g64) ablation on M3 Max
    print("[phase2] Running M3a ablation (L0-L19 NVFP4 -> MLX affine 4-bit g64)...", flush=True)
    convert_nvfp4_experts_to_affine4(model, group_size=64)
    m3a_bytes = sum(v.nbytes for k, v in tree_flatten(model.parameters()) if not k.startswith("vision_tower."))
    r_m3a = evaluate_model_variant("M3a_M1_L0_19_affine4", model, processor, golden_meta, golden_tensors, dspark=dspark_q8)
    r_m3a["llm_weights_gb"] = round(m3a_bytes / 1e9, 3)
    results.append(r_m3a)
    print(f"[phase2] M3a result: {json.dumps(r_m3a)}", flush=True)
    # Save M3a only if it passes KL < 0.01 and beats M1 decode tok/s
    if r_m3a["mean_kl"] < 0.01 and r_m3a["arith_17x23_ok"] and r_m3a["decode_tok_s"] > r_m1["decode_tok_s"]:
        m3a_dir = REBUILD_DIR / "M3a-apple-affine4-m1m4"
        m3a_llm = {k: v for k, v in tree_flatten(model.parameters()) if not k.startswith("vision_tower.")}
        save_sharded_safetensors(m3a_llm, m3a_dir)
        mx.save_safetensors(str(m3a_dir / "dspark_q8.safetensors"), dict(tree_flatten(dspark_q8.parameters())))
        copy_metadata_files(m3a_dir, {"apple_repack_variant": "M3a-affine4-m1m4"})

    # 4. M3b: L20-L23 MXFP8 -> MLX affine 6-bit (g64) ablation
    print("[phase2] Running M3b ablation (L20-L23 MXFP8 -> MLX affine 6-bit g64)...", flush=True)
    convert_mxfp8_tail_to_affine(model, bits=6, group_size=64)
    m3b_bytes = sum(v.nbytes for k, v in tree_flatten(model.parameters()) if not k.startswith("vision_tower."))
    r_m3b = evaluate_model_variant("M3b_M3a_L20_23_affine6", model, processor, golden_meta, golden_tensors, dspark=dspark_q8)
    r_m3b["llm_weights_gb"] = round(m3b_bytes / 1e9, 3)
    results.append(r_m3b)
    print(f"[phase2] M3b result: {json.dumps(r_m3b)}", flush=True)

    with open(RECEIPTS_DIR / "phase2_ablation_receipt.json", "w") as f:
        json.dump({"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "results": results}, f, indent=2)
    print(f"[phase2] Saved ablation receipt to {RECEIPTS_DIR / 'phase2_ablation_receipt.json'}", flush=True)


if __name__ == "__main__":
    main()
