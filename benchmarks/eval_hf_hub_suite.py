#!/usr/bin/env python3
"""Reproducible Hugging Face Hub benchmark harness (MathArena/aime_2026 & openai/gsm8k)."""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from datasets import load_dataset


def extract_last_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        idx = text.rfind("\\fbox{")
        if idx == -1:
            return None
        start = idx + 6
    else:
        start = idx + 7
    depth, i = 1, start
    while i < len(text) and depth > 0:
        depth += 1 if text[i] == "{" else (-1 if text[i] == "}" else 0)
        i += 1
    return text[start : i - 1].strip() if depth == 0 else None


def parse_number(raw: str) -> float | None:
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", raw.strip())
    s = s.replace(",", "").replace("$", "").replace("%", "").strip().rstrip(".")
    frac = re.fullmatch(r"\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", s)
    if frac and float(frac.group(2)) != 0:
        return float(frac.group(1)) / float(frac.group(2))
    try:
        return float(s)
    except ValueError:
        nums = re.findall(r"-?\d+(?:\.\d+)?", s)
        return float(nums[-1]) if nums else None


def call_server(base_url: str, prompt: str, max_tokens: int, effort: float, timeout_s: int) -> dict[str, Any]:
    payload = {
        "model": "inkling-2-mini",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "reasoning_effort": effort,
        "stream": False,
    }
    t0 = time.perf_counter()
    resp = requests.post(f"{base_url}/v1/chat/completions", json=payload, timeout=timeout_s)
    wall = time.perf_counter() - t0
    resp.raise_for_status()
    data = resp.json()
    msg = data["choices"][0]["message"]
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "usage": data.get("usage") or {},
        "timings": data.get("timings") or {},
        "wall_s": round(wall, 3),
    }


def eval_aime_2026(base_url: str, out_dir: Path, effort: float, max_tokens: int) -> dict[str, Any]:
    ds = load_dataset("MathArena/aime_2026", "default", split="train")
    rows = []
    with (out_dir / "aime_2026_traces.jsonl").open("w", encoding="utf-8") as f:
        for ex in ds:
            prompt = (
                "Solve the following AIME math problem carefully step by step. "
                "The final answer is an integer from 0 to 999 inclusive. "
                "Put your final integer answer inside \\boxed{ANSWER} on the last line.\n\n"
                f"{ex['problem']}"
            )
            res = call_server(base_url, prompt, max_tokens, effort, 1200)
            pred = None
            for blob in (res["content"], res["reasoning"]):
                bx = extract_last_boxed(blob)
                if bx is not None:
                    v = parse_number(bx)
                    if v is not None and abs(v - round(v)) < 1e-6 and 0 <= int(round(v)) <= 999:
                        pred = int(round(v))
                        break
            gold = int(ex["answer"])
            row = {
                "id": str(ex["problem_idx"]), "gold": gold, "pred": pred, "correct": pred == gold,
                "completion_tokens": res["usage"].get("completion_tokens", 0),
                "decode_tok_s": res["timings"].get("decode_tok_s", 0.0), "wall_s": res["wall_s"],
            }
            f.write(json.dumps(row) + "\n")
            f.flush()
            rows.append(row)
    return summarize("aime_2026", rows)


def eval_gsm8k(base_url: str, out_dir: Path, effort: float, max_tokens: int) -> dict[str, Any]:
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = []
    with (out_dir / "gsm8k_traces.jsonl").open("w", encoding="utf-8") as f:
        for idx, ex in enumerate(ds):
            prompt = (
                "Solve the following math problem efficiently and clearly. The last line "
                "of your response should be of the following format: 'Therefore, the final "
                "answer is: $\\boxed{ANSWER}$. I hope it is correct' (without quotes) "
                "where ANSWER is just the final number or expression that solves the "
                "problem. Think step by step before answering.\n\n"
                f"{ex['question']}"
            )
            res = call_server(base_url, prompt, max_tokens, effort, 300)
            gold = parse_number(ex["answer"].split("####")[-1])
            pred = None
            for blob in (res["content"], res["reasoning"]):
                bx = extract_last_boxed(blob)
                if bx is not None:
                    pred = parse_number(bx)
                    if pred is not None:
                        break
            if pred is None:
                pred = parse_number(res["content"])
            ok = gold is not None and pred is not None and abs(pred - gold) < 1e-4
            row = {
                "id": str(idx), "gold": gold, "pred": pred, "correct": ok,
                "completion_tokens": res["usage"].get("completion_tokens", 0),
                "decode_tok_s": res["timings"].get("decode_tok_s", 0.0), "wall_s": res["wall_s"],
            }
            f.write(json.dumps(row) + "\n")
            f.flush()
            rows.append(row)
    return summarize("gsm8k", rows)


def summarize(name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    toks = [r["decode_tok_s"] for r in rows if r["decode_tok_s"] > 0]
    ok = sum(1 for r in rows if r["correct"])
    return {
        "benchmark": name,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total": len(rows), "correct": ok, "accuracy_pct": round(100.0 * ok / len(rows), 2),
        "median_decode_tok_s": round(statistics.median(toks), 2) if toks else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8070")
    ap.add_argument("--benchmarks", default="aime_2026,gsm8k")
    ap.add_argument("--out-dir", default="./eval_out")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for b in [x.strip() for x in args.benchmarks.split(",") if x.strip()]:
        res = eval_aime_2026(args.base_url, out, 0.85, 16384) if b == "aime_2026" else eval_gsm8k(args.base_url, out, 0.25, 1024)
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
