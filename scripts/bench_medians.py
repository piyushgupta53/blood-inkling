#!/usr/bin/env python3
"""Controlled repeated-run (r=3) warm median benchmark for Blood-Inkling vs llama.cpp.

Explicitly logs Linux OS page-cache state (MemAvailable / Cached / SwapFree) before and
after each trial, runs an initial priming/cold pass followed by `r` consecutive warm
passes on the SAME engine (eliminating cross-engine page-cache interference), checks
exact output determinism across trials, and reports medians + min..max ranges.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_head_to_head import run_benchmark_case, verify_blood_threads  # noqa: E402


def read_meminfo_mib() -> dict[str, float]:
    out: dict[str, float] = {}
    with open("/proc/meminfo", "r", encoding="utf-8") as fh:
        for line in fh:
            for key in ("MemFree", "MemAvailable", "Buffers", "Cached", "SwapFree", "SwapTotal"):
                if line.startswith(f"{key}:"):
                    out[key] = int(line.split()[1]) / 1024.0
    return out


def med(vals: list[float]) -> float:
    return statistics.median(vals) if vals else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description="Controlled repeated-run median benchmark")
    ap.add_argument("--blood-bin", default="./target/inkling")
    ap.add_argument("--blood-model", default="/home/antigravity/models/Inkling-2-Mini")
    ap.add_argument("--llama-completion", default="/home/antigravity/llama.cpp/build/bin/llama-completion")
    ap.add_argument("--llama-gguf", default="/home/antigravity/models/gguf/Inkling-2-Mini-NVFP4.gguf")
    ap.add_argument("--prompt-file", default="/home/antigravity/eval_data/prompt_128.txt")
    ap.add_argument("--token-ids-file", default="/home/antigravity/eval_data/prompt_128.txt.ids")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--targets", default="llama,blood-a-mmap,blood-a-2.5g")
    ap.add_argument("--prefill-batch", type=int, default=128)
    ap.add_argument("--out-json", default="/home/antigravity/eval_data/medians_step2.json")
    args = ap.parse_args()

    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    blood_globs = [os.path.join(args.blood_model, "*.safetensors")]
    llama_globs = [args.llama_gguf]
    blood_env = os.environ.copy()
    blood_env.pop("BLOOD_NUM_THREADS", None)
    blood_env["BLOOD_THREADS"] = str(args.threads)
    if any(t.startswith("blood") for t in targets):
        verify_blood_threads(args.blood_bin, blood_env, args.threads)

    def blood_cmd(extra: list[str]) -> list[str]:
        return [
            args.blood_bin,
            "run",
            "--model",
            args.blood_model,
            "--passes",
            "3",
            "--temp",
            "0.0",
            "--max-tokens",
            str(args.max_tokens),
            "--prefill-batch",
            str(args.prefill_batch),
            "--token-ids-file",
            args.token_ids_file,
        ] + extra

    def llama_cmd() -> list[str]:
        return [
            args.llama_completion,
            "-m",
            args.llama_gguf,
            "-ngl",
            "0",
            "-t",
            str(args.threads),
            "-tb",
            str(args.threads),
            "-c",
            str(args.ctx),
            "-n",
            str(args.max_tokens),
            "--temp",
            "0.0",
            "-s",
            "42",
            "--ignore-eos",
            "-no-cnv",
            "--no-warmup",
            "--perf",
            "--no-display-prompt",
            "--simple-io",
            "-f",
            args.prompt_file,
        ]

    specs: dict[str, tuple[str, list[str], list[str], dict[str, str] | None]] = {
        "llama": ("llama", llama_cmd(), llama_globs, None),
        "blood-a-mmap": (
            "blood",
            blood_cmd(["--preset", "quality", "--expert-io", "mmap", "--expert-cache-mb", "0"]),
            blood_globs,
            blood_env,
        ),
        "blood-a-10g": (
            "blood",
            blood_cmd(["--preset", "quality", "--expert-io", "lru", "--expert-cache-mb", "10240", "--cache-policy", "class-lru"]),
            blood_globs,
            blood_env,
        ),
        "blood-a-2.5g": (
            "blood",
            blood_cmd(["--preset", "quality", "--expert-io", "lru", "--expert-cache-mb", "2560", "--cache-policy", "class-lru"]),
            blood_globs,
            blood_env,
        ),
        "blood-b-mmap": (
            "blood",
            blood_cmd(["--preset", "low-mem", "--expert-io", "mmap", "--expert-cache-mb", "0"]),
            blood_globs,
            blood_env,
        ),
        "blood-b-2.5g": (
            "blood",
            blood_cmd(["--preset", "low-mem", "--expert-io", "lru", "--expert-cache-mb", "2560", "--cache-policy", "class-lru"]),
            blood_globs,
            blood_env,
        ),
    }

    report: dict[str, Any] = {"repeats": args.repeats, "targets": {}}
    any_failed = False

    for tname in targets:
        if tname not in specs:
            print(f"ERROR: unknown target '{tname}' (valid: {sorted(specs.keys())})", file=sys.stderr)
            return 1
        engine, cmd, globs, env = specs[tname]
        # Run 1 cold/priming trial (evicting target files) + `repeats` consecutive warm trials
        trials: list[dict[str, Any]] = []
        for idx in range(args.repeats + 1):
            is_cold = (idx == 0)
            mem_before = read_meminfo_mib()
            label = f"{tname} (cold/prime)" if is_cold else f"{tname} (warm #{idx}/{args.repeats})"
            res = run_benchmark_case(
                label,
                engine,
                cmd,
                evict_globs=(globs if is_cold else None),
                env=env,
            )
            res["mem_before_mib"] = mem_before
            res["mem_after_mib"] = read_meminfo_mib()
            res["is_cold"] = is_cold
            if not res.get("ok", False):
                any_failed = True
            trials.append(res)

        warm = [r for r in trials if not r["is_cold"] and r.get("ok", False)]
        cold = trials[0]
        gens = [
            (r.get("generated_text") if engine == "blood" else r.get("stdout_tail", ""))
            for r in trials
            if r.get("ok", False)
        ]
        deterministic = (len(set(gens)) <= 1) if gens else False
        summary = {
            "cold": cold,
            "warm_trials": warm,
            "deterministic": deterministic,
            "warm_median": {
                "load_s": med([r.get("load_ms", 0.0) / 1000.0 for r in warm]),
                "wall_s": med([r["wall_ms"] / 1000.0 for r in warm]),
                "wall_min_s": min([r["wall_ms"] / 1000.0 for r in warm]) if warm else 0.0,
                "wall_max_s": max([r["wall_ms"] / 1000.0 for r in warm]) if warm else 0.0,
                "warm_ttft_s": med([r.get("warm_ttft_ms", 0.0) / 1000.0 for r in warm]),
                "cold_ttft_s": med([r.get("cold_ttft_ms", 0.0) / 1000.0 for r in warm]),
                "prefill_tps": med([r.get("prefill_tps", 0.0) for r in warm]),
                "decode_tps": med([r.get("decode_tps", 0.0) for r in warm]),
                "rss_mib": med([r.get("ru_maxrss_mib", 0.0) for r in warm]),
                "swap_mib": med([r.get("vm_swap_peak_mib", 0.0) for r in warm]),
                "proc_read_gb": med([r.get("proc_read_gb", 0.0) for r in warm]),
            },
        }
        report["targets"][tname] = summary

    if any_failed:
        print(f"\nERROR: one or more trials failed; refusing to write {args.out_json}", file=sys.stderr)
        return 1

    print("\n=== CONTROLLED REPEATED-RUN WARM MEDIANS (r=%d) ===" % args.repeats)
    print(f"{'Target':15s} | {'WarmWall':>15s} | {'Load':>6s} | {'WarmTTFT':>8s} | {'Prefill':>8s} | {'Decode':>8s} | {'RSS':>7s} | {'Swap':>5s} | {'PhyRd':>6s} | {'ColdWall':>8s} | {'Det':>3s}")
    for tname in targets:
        m = report["targets"][tname]["warm_median"]
        c = report["targets"][tname]["cold"]
        det = "YES" if report["targets"][tname]["deterministic"] else "NO"
        print(
            f"{tname:15s} | "
            f"{m['wall_s']:5.1f}s ({m['wall_min_s']:.1f}..{m['wall_max_s']:.1f}) | "
            f"{m['load_s']:5.2f}s | "
            f"{m['warm_ttft_s']:7.2f}s | "
            f"{m['prefill_tps']:6.2f}/s | "
            f"{m['decode_tps']:6.2f}/s | "
            f"{m['rss_mib']:6.0f}M | "
            f"{m['swap_mib']:4.0f}M | "
            f"{m['proc_read_gb']:5.2f}G | "
            f"{c['wall_ms']/1000.0:7.1f}s | "
            f"{det:>3s}"
        )

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved controlled median results to {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
