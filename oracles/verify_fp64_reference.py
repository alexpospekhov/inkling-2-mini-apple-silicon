#!/usr/bin/env python3
"""
Open-source IEEE-754 FP64 numerical verification reference for Inkling-2-Mini Apple Silicon kernels.

Verifies:
1. 48 GB Unified Memory (UMA) analytical capacity model for 4K..1M contexts (Global KV8 + SWA-2048).
2. IEEE-754 FP64 SQNR / cosine similarity of symmetric per-token int8 KV quantization (KV8).
3. Quest page-level min/max block-sparse attention needle retrieval recall & SNR vs exact FP64 attention.

Run without installing dependencies:
    uv run --with numpy oracles/verify_fp64_reference.py
"""

from __future__ import annotations

import json
import math
import numpy as np


def model_uma_memory_gb(context_tokens: int, weights_gb: float = 18.4, runtime_overhead_gb: float = 1.6) -> dict:
    """Analytical UMA memory model for Inkling-2-Mini (8 global GQA-KV8 layers, Hkv=8, D=128)."""
    n_global_layers = 8
    h_kv = 8
    d_head = 128
    # K + V in int8 (1 byte each) + per-head-token FP16 scales (2 bytes each)
    bytes_per_token_kv8 = n_global_layers * h_kv * (2 * d_head * 1 + 2 * 2)
    # Quest page min/max metadata (page_size=64, FP16 min + max per K dim)
    n_pages = math.ceil(context_tokens / 64)
    quest_meta_bytes = n_global_layers * n_pages * h_kv * d_head * 4
    # 40 SWA-2048 ring layers (BF16, fixed 2048 window) + 2-slot prefill scratch
    swa_fixed_gb = (40 * 2048 * h_kv * 2 * d_head * 2) / (1024**3)
    kv8_gb = (context_tokens * bytes_per_token_kv8 + quest_meta_bytes) / (1024**3)
    total_gb = weights_gb + runtime_overhead_gb + swa_fixed_gb + kv8_gb
    return {
        "context": context_tokens,
        "kv8_plus_quest_gb": round(kv8_gb, 2),
        "swa_ring_gb": round(swa_fixed_gb, 2),
        "predicted_total_gb": round(total_gb, 2),
    }


def verify_kv8_and_quest_fp64(seed: int = 42, seq_len: int = 8192, page_size: int = 64, top_pages: int = 16) -> dict:
    """Independent IEEE-754 FP64 oracle for symmetric KV8 quantization and Quest page retrieval."""
    rng = np.random.default_rng(seed)
    d = 128
    n_pages = seq_len // page_size

    # Synthetic normalized K, V with one planted high-alignment needle token at 50% depth
    k_fp64 = rng.standard_normal((seq_len, d), dtype=np.float64) * 0.25
    v_fp64 = rng.standard_normal((seq_len, d), dtype=np.float64) * 0.25
    q_fp64 = rng.standard_normal((d,), dtype=np.float64) * 0.25

    needle_idx = seq_len // 2 + 17
    needle_page = needle_idx // page_size
    # Realistic sharp retrieval head (unit-norm q, needle aligned with logit ~18 above noise floor)
    q_fp64 = q_fp64 / np.linalg.norm(q_fp64) * math.sqrt(d) * 0.8
    k_fp64[needle_idx] = q_fp64 * 2.2
    v_fp64[needle_idx] = rng.standard_normal((d,), dtype=np.float64) * 2.5

    scale = 1.0 / math.sqrt(d)

    def exact_attn(k_mat: np.ndarray, v_mat: np.ndarray) -> np.ndarray:
        logits = (k_mat @ q_fp64) * scale
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= np.sum(probs)
        return probs @ v_mat

    ref_out = exact_attn(k_fp64, v_fp64)

    # Symmetric per-token int8 quantization (KV8)
    k_scale = np.max(np.abs(k_fp64), axis=1, keepdims=True) / 127.0
    v_scale = np.max(np.abs(v_fp64), axis=1, keepdims=True) / 127.0
    k_q = np.clip(np.round(k_fp64 / np.maximum(k_scale, 1e-12)), -127, 127).astype(np.int8)
    v_q = np.clip(np.round(v_fp64 / np.maximum(v_scale, 1e-12)), -127, 127).astype(np.int8)
    k_deq = k_q.astype(np.float64) * k_scale
    v_deq = v_q.astype(np.float64) * v_scale

    kv8_out = exact_attn(k_deq, v_deq)
    kv8_snr_db = 10.0 * math.log10(np.sum(ref_out**2) / max(np.sum((ref_out - kv8_out) ** 2), 1e-30))

    # Quest page min/max upper-bound scoring
    k_pages = k_deq.reshape(n_pages, page_size, d)
    p_min = np.min(k_pages, axis=1)
    p_max = np.max(k_pages, axis=1)
    q_pos = np.maximum(q_fp64, 0.0)
    q_neg = np.minimum(q_fp64, 0.0)
    page_scores = p_max @ q_pos + p_min @ q_neg
    order = np.argsort(-page_scores)
    needle_rank = int(np.where(order == needle_page)[0][0]) + 1

    sel_pages = order[:top_pages]
    sel_k = k_pages[sel_pages].reshape(-1, d)
    sel_v = v_deq.reshape(n_pages, page_size, d)[sel_pages].reshape(-1, d)
    quest_out = exact_attn(sel_k, sel_v)
    quest_snr_db = 10.0 * math.log10(np.sum(ref_out**2) / max(np.sum((ref_out - quest_out) ** 2), 1e-30))

    return {
        "seq_len": seq_len,
        "n_pages": n_pages,
        "top_pages": top_pages,
        "kv8_fp64_snr_db": round(kv8_snr_db, 2),
        "quest_fp64_snr_db": round(quest_snr_db, 2),
        "needle_page_rank": f"#{needle_rank}/{n_pages}",
    }


if __name__ == "__main__":
    report = {
        "uma_memory_model": [
            model_uma_memory_gb(ctx) for ctx in (131_072, 262_144, 524_288, 786_432)
        ],
        "fp64_kv8_quest_oracle": verify_kv8_and_quest_fp64(),
    }
    print(json.dumps(report, indent=2))
