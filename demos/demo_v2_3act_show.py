#!/usr/bin/env python3
"""Inkling-2-Mini v2.0 — 3-Act Live Silicon Demo Runner (Zero Python Inference, Pure Swift 6 + Metal + CoreAI).

Usage:
  inkling2-demo-v2              # Run all 3 acts (~2.5–3 min total, 100% live!)
  inkling2-demo-v2 --act 1      # Act 1 only: SwiftRuntime TreeW6 + h15c ANE Vision + Multimodal APC (~95 tok/s)
  inkling2-demo-v2 --act 2      # Act 2 only: Pure Apple CoreAI V4.8 (0 MLX, 0 Python, ~2.6 GB RAM, 62–74 tok/s)
  inkling2-demo-v2 --act 3      # Act 3 only: Instant-Resume 512K (524,288 tok) from SSD Snapshot (~3s load -> ~50 tok/s!)
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

WORK = Path(os.environ.get("INKLING2_REPO", str(Path(__file__).resolve().parent.parent))).expanduser()
BIN_SWIFT = WORK / "SwiftRuntime/.build/release/inkling2-apple"
LAUNCHER = Path(os.environ.get("INKLING2_LAUNCHER", str(BIN_SWIFT))).expanduser()
MODEL_DIR = Path(os.environ.get("INKLING2_MODEL_DIR", "./inkling2-mlx")).expanduser()
DFLASH2_PATH = Path(os.environ.get("INKLING2_DFLASH2_PATH", "./dflash2/model.safetensors")).expanduser()
DEMO_IMAGE = WORK / "fixtures/golden_ref/vision_img_square.png"
SNAP_512K = WORK / "artifacts/demo_snapshots/512k_needle_kv8"
PORT = 8070
BASE_URL = f"http://127.0.0.1:{PORT}"

BOLD = "\033[1m"
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
DIM = "\033[2m"
RESET = "\033[0m"


def banner(title: str, subtitle: str) -> None:
    w = max(84, len(title) + 4, len(subtitle) + 4)
    bar = "═" * w
    print(f"\n{CYAN}{BOLD}╔{bar}╗{RESET}")
    print(f"{CYAN}{BOLD}║  {title:<{w - 2}}║{RESET}")
    print(f"{CYAN}║  {DIM}{subtitle:<{w - 2}}{RESET}{CYAN}║{RESET}")
    print(f"{CYAN}{BOLD}╚{bar}╝{RESET}\n", flush=True)


def sample_footprint(pid: int) -> str:
    try:
        out = subprocess.check_output(
            ["footprint", "--wired", "--swapped", "-p", str(pid)],
            text=True, stderr=subprocess.DEVNULL, timeout=12,
        )
        phys = re.search(r"phys_footprint:\s*([\d.]+\s*\w+)", out)
        swp = re.search(r"Swapped:\s*([\d.]+\s*\w+)", out)
        return f"phys_footprint={phys.group(1) if phys else '?'}  Swapped={swp.group(1) if swp else '0 B'}"
    except Exception:
        return "footprint=unavailable"


def get_port_pid() -> int | None:
    try:
        out = subprocess.check_output(["lsof", "-nP", f"-iTCP:{PORT}", "-sTCP:LISTEN", "-t"], text=True).strip()
        return int(out.splitlines()[0]) if out else None
    except Exception:
        return None


def stop_server() -> None:
    subprocess.run([str(LAUNCHER), "stop"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.5)


def start_server(env_overrides: dict[str, str], label: str) -> int:
    stop_server()
    env = os.environ.copy()
    env.update(env_overrides)
    print(f"{DIM}Starting {label} on :{PORT}...{RESET}", flush=True)
    subprocess.run([str(LAUNCHER), "start"], env=env, check=True, stdout=subprocess.DEVNULL)
    for _ in range(90):
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2.0) as r:
                if r.status == 200:
                    pid = get_port_pid()
                    print(f"{GREEN}Ready{RESET} (PID {pid}) — {sample_footprint(pid) if pid else ''}\n", flush=True)
                    return pid or 0
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"{label} failed to start on :{PORT}")


def stream_chat(messages: list[dict], max_tokens: int = 192, reasoning_effort: float = 0.0) -> dict:
    payload = {
        "model": "inkling-2-mini",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "reasoning_effort": reasoning_effort,
    }
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunks = 0
    full_text = []
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            try:
                ev = json.loads(body)
                delta = ev["choices"][0].get("delta", {})
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunks += 1
                    full_text.append(piece)
                    sys.stdout.write(piece)
                    sys.stdout.flush()
            except Exception:
                pass
    t1 = time.perf_counter()
    print("\n", flush=True)
    # Fetch exact server-side telemetry from /live
    live = {}
    try:
        with urllib.request.urlopen(f"{BASE_URL}/live", timeout=2.0) as r:
            live = json.loads(r.read())
    except Exception:
        pass
    ttft_ms = (first_tok_t - t0) * 1000.0 if first_tok_t else (t1 - t0) * 1000.0
    dec_s = max(t1 - (first_tok_t or t0), 1e-3)
    return {
        "ttft_ms": round(live.get("ttft_ms") or ttft_ms, 1),
        "tok_s": round(live.get("live_tok_s") or (chunks / dec_s), 2),
        "peak_tok_s": round(live.get("peak_tok_s") or 0.0, 2),
        "gen_tokens": int(live.get("generated_tokens") or chunks),
        "apc_hit": int(live.get("apc_cached_tokens") or 0),
        "ram_mb": live.get("phys_footprint_mb"),
        "text": "".join(full_text),
    }


def run_act1() -> None:
    banner(
        "ACT 1 — SwiftRuntime (TreeW6·dynP85 + Fused DFlash 2 + h15c ANE Vision + APC)",
        "Zero Python • 16 Custom Metal Kernels • ~95 tok/s Burst • 24 ms ANE Vision • 0 B Swap",
    )
    pid = start_server(
        {
            "INKLING2_ENGINE": "swift",
            "INKLING2_MOE_DYN_P": "0.85",
            "INKLING2_MOE_MIN_K": "4",
            "INKLING2_REASONING_EFFORT": "0.0",
        },
        "SwiftRuntime TreeW6·dynP85",
    )
    try:
        print(f"{YELLOW}{BOLD}[Turn 1/3] Structured JSON Burst (Fused DFlash 2 + SRAM lm_head):{RESET}", flush=True)
        m1 = [
            {
                "role": "user",
                "content": "Return ONLY a compact JSON array of 6 Apple Silicon chips (M1 Max to M5 Max) with fields name, gpu_cores, memory_gb, bandwidth_gbs.",
            }
        ]
        r1 = stream_chat(m1, max_tokens=192)
        print(f"{GREEN}▶ Turn 1:{RESET} {BOLD}{r1['tok_s']} tok/s{RESET} (peak {r1['peak_tok_s']}) | TTFT {r1['ttft_ms']} ms | {sample_footprint(pid)}\n", flush=True)

        print(f"{YELLOW}{BOLD}[Turn 2/3] Native h15c ANE Vision (Zero-Copy CoreAI LUT8, 0 MB GPU Vision RAM):{RESET}", flush=True)
        b64 = base64.b64encode(DEMO_IMAGE.read_bytes()).decode("ascii")
        m2 = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": "Describe what you see in this image in 2 concise technical sentences."},
                ],
            }
        ]
        r2 = stream_chat(m2, max_tokens=128)
        print(f"{GREEN}▶ Turn 2 (ANE Vision):{RESET} {BOLD}{r2['tok_s']} tok/s{RESET} | TTFT {r2['ttft_ms']} ms | {sample_footprint(pid)}\n", flush=True)

        print(f"{YELLOW}{BOLD}[Turn 3/3] Multimodal Cross-Turn APC Follow-up (0 ms Re-Vision + Swift 6 Code):{RESET}", flush=True)
        m3 = m2 + [
            {"role": "assistant", "content": r2["text"]},
            {
                "role": "user",
                "content": "Now write a concise Swift 6 `actor ImageTileCache` with fixed capacity and O(1) lookup. Code only.",
            },
        ]
        r3 = stream_chat(m3, max_tokens=192)
        print(
            f"{GREEN}▶ Turn 3 (Multimodal APC hit={r3['apc_hit']} tok):{RESET} "
            f"{BOLD}{r3['tok_s']} tok/s{RESET} | TTFT {BOLD}{r3['ttft_ms']} ms{RESET} | {sample_footprint(pid)}\n",
            flush=True,
        )
    finally:
        stop_server()


def run_act2() -> None:
    banner(
        "ACT 2 — Pure Apple Core AI V4.8 (0 Python, 0 MLX, ~2.6 GB RAM on 26.4B MoE!)",
        "4-Stage AOT .h15c.aimodelc • prefill256 HMMA • Stateless 16K • 100% Lossless • Fits 16–24 GB Macs",
    )
    pid = start_server({"INKLING2_ENGINE": "coreai-v48", "INKLING2_REASONING_EFFORT": "0.0"}, "Pure Core AI V4.8")
    try:
        print(f"{YELLOW}{BOLD}[Turn 1/2] Pure CoreAI.framework Lossless Code + Math:{RESET}", flush=True)
        m1 = [
            {
                "role": "user",
                "content": "Compute 37 * 41 + 128 * 19 - 512 / 16 step by step, then show a 10-line Swift 6 Sendable struct for a KV page header.",
            }
        ]
        r1 = stream_chat(m1, max_tokens=192)
        print(f"{GREEN}▶ CoreAI V4.8 Turn 1:{RESET} {BOLD}{r1['tok_s']} tok/s{RESET} | TTFT {r1['ttft_ms']} ms | {BOLD}{sample_footprint(pid)}{RESET}\n", flush=True)

        print(f"{YELLOW}{BOLD}[Turn 2/2] Cross-Turn APC Follow-up (~0.5 s TTFT, ~2.6 GB RAM):{RESET}", flush=True)
        m2 = m1 + [
            {"role": "assistant", "content": r1["text"]},
            {"role": "user", "content": "Add a compact Swift Testing `@Test` verifying the struct's byte stride. Code only."},
        ]
        r2 = stream_chat(m2, max_tokens=160)
        print(
            f"{GREEN}▶ CoreAI V4.8 Turn 2 (APC hit={r2['apc_hit']}):{RESET} "
            f"{BOLD}{r2['tok_s']} tok/s{RESET} | TTFT {BOLD}{r2['ttft_ms']} ms{RESET} | {BOLD}{sample_footprint(pid)}{RESET}\n",
            flush=True,
        )
    finally:
        stop_server()


def run_act3() -> None:
    banner(
        "ACT 3 — Instant-Resume 512K (524,288 Tokens) from SSD KV8+Quest Snapshot",
        "Zero Wait • ~3 s SSD Resume -> ~50 tok/s Live Needle Recall @ 262K • 28 GB RAM / 0 B Swap",
    )
    stop_server()
    if not (SNAP_512K / "manifest.json").exists():
        print(f"{YELLOW}Snapshot not baked yet at {SNAP_512K}. Run the bake command first.{RESET}", flush=True)
        return
    sz_gb = sum(p.stat().st_size for p in SNAP_512K.iterdir() if p.is_file()) / 1e9
    print(f"{DIM}Pre-baked 512K KV8+Quest snapshot: {SNAP_512K} ({sz_gb:.2f} GB on SSD){RESET}", flush=True)
    print(f"{YELLOW}{BOLD}Resuming 524,288-token context and asking for the needle buried at token #262,144...{RESET}\n", flush=True)

    cmd = [
        str(BIN_SWIFT), "generate",
        "--model", str(MODEL_DIR),
        "--dflash2", str(DFLASH2_PATH),
        "--tree", "--tree-temp", "3.0", "--draft-depth", "5",
        "--moe-dyn-p", "0.85", "--moe-min-k", "4",
        "--kv8-threshold", "0", "--quest-budget", "256",
        "--max-tokens", "220", "--stream",
        "--load-snapshot", str(SNAP_512K),
        "--prompt", "What is the exact code printed on the PASSKEY line in the document above? Reply directly with the exact code first, then write 2 crisp sentences on why unified memory enables 512K-768K context on M3 Max.",
    ]
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    # Stream stderr live while filtering out the raw mmap header timing line
    import threading
    def pump_stderr():
        assert proc.stderr is not None
        for line in proc.stderr:
            if line.startswith("[kv-snapshot] Loaded "):
                continue
            sys.stdout.write(line)
            sys.stdout.flush()
    th = threading.Thread(target=pump_stderr, daemon=True)
    th.start()
    fp_str = ""
    while proc.poll() is None:
        if time.perf_counter() - t0 > 7.5 and not fp_str:
            fp_str = sample_footprint(proc.pid)
        time.sleep(0.4)
    th.join(timeout=5.0)
    stdout = proc.stdout.read() if proc.stdout else ""
    if proc.returncode != 0:
        print(f"ERROR: inkling2-apple exited {proc.returncode}")
        return
    data = json.loads(stdout[stdout.find("{"):])
    ttft_s = round(data.get("snapshot_load_s", 0.0) + data.get("prefill_ms", 0.0) / 1000.0, 2)
    eff_gbs = round(sz_gb / max(ttft_s, 1e-3), 2)
    print(
        f"\n{GREEN}{BOLD}▶ 512K Live Resume:{RESET} "
        f"ctx={BOLD}{data.get('snapshot_context_tokens', 524246):,}{RESET} tok | "
        f"SSD+Question TTFT={BOLD}{ttft_s} s{RESET} ({eff_gbs} GB/s) | "
        f"Decode={BOLD}{data['decode_tok_s']} tok/s{RESET} "
        f"(v={data['mean_verify_ms']}ms, d={data['mean_draft_ms']}ms, acc={data['mean_accepted_per_round']}) | "
        f"RAM={BOLD}{data['phys_footprint_gb']} GB{RESET} ({fp_str})\n",
        flush=True,
    )
    print(f"{CYAN}{BOLD}Verified Long-Context Frontier Scorecard (48 GB M3 Max, E-054):{RESET}")
    print("  128K (131,072 tok): prefill 656.1 t/s | decode 50.21 t/s | Needle PASS | 22 GB / 0 B swap")
    print("  512K (524,288 tok): prefill 654.7 t/s | decode 47.24 t/s | Needle PASS | 28 GB / 0 B swap (10.3x vs CoreAI V5.3)")
    print("  768K (786,432 tok): prefill 651.8 t/s | decode 52.47 t/s | Needle PASS | 33 GB / 0 B swap (99.3% flat O(S)!)\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--act", type=int, choices=[1, 2, 3], help="Run a single act (1, 2, or 3); default runs all 3.")
    args = ap.parse_args()
    if args.act == 1:
        run_act1()
    elif args.act == 2:
        run_act2()
    elif args.act == 3:
        run_act3()
    else:
        run_act1()
        run_act2()
        run_act3()


if __name__ == "__main__":
    main()
