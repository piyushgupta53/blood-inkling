#!/usr/bin/env python3
"""Step 2 Prefill Batch Sweep & Separate Prefill/Decode Profiler for Blood-Inkling.

Sweeps `--prefill-batch` across 8, 16, 32, 64, 128 on the real 26.4B Inkling-2-Mini
checkpoint, recording TTFT (cold/warm), total response time, prefill & decode throughput,
separate [Prefill Profile] / [Decode Profile] component breakdowns, expert loads & reuse,
Peak RSS & swap, physical & logical disk reads, and exact generated output parity across
all batch sizes.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

# Reuse verified process monitor & parser from bench_head_to_head.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_head_to_head import run_benchmark_case, verify_blood_threads  # noqa: E402


def extract_generated_text(stdout: str) -> str:
    """Extract the exact generated continuation printed by `inkling run`."""
    m = re.search(r"--- Generation ---\n(.*?)\n--- End Generation ---", stdout, flags=re.DOTALL)
    if m:
        return m.group(1)
    m = re.search(r"--- Generation ---\n(.*?)\n\[Timing\]", stdout, flags=re.DOTALL)
    if m:
        return m.group(1)
    return ""


def main() -> int:
    ap = argparse.ArgumentParser(description="Blood-Inkling prefill batch sweep & profiler")
    ap.add_argument("--blood-bin", default="./target/inkling")
    ap.add_argument("--blood-model", default="/home/antigravity/models/Inkling-2-Mini")
    ap.add_argument("--prompt-file", default="/home/antigravity/eval_data/prompt_128.txt")
    ap.add_argument("--token-ids-file", default="/home/antigravity/eval_data/prompt_128.txt.ids")
    ap.add_argument("--preset", choices=["quality", "low-mem"], default="quality")
    ap.add_argument("--expert-io", choices=["mmap", "lru"], default="mmap")
    ap.add_argument("--expert-cache-mb", type=int, default=0)
    ap.add_argument("--cache-policy", choices=["class-lru", "lru"], default="class-lru")
    ap.add_argument("--batches", default="8,16,32,64,128")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--evict-each", action="store_true", help="Evict OS page cache before each batch size (cold sweep)")
    ap.add_argument("--evict-first", action="store_true", help="Evict OS page cache only before the first trial")
    ap.add_argument("--out-json", default="/home/antigravity/eval_data/sweep_prefill.json")
    args = ap.parse_args()

    batches = [int(x.strip()) for x in args.batches.split(",") if x.strip()]
    blood_globs = [os.path.join(args.blood_model, "*.safetensors")]
    blood_env = os.environ.copy()
    blood_env.pop("BLOOD_NUM_THREADS", None)
    blood_env["BLOOD_THREADS"] = str(args.threads)
    verify_blood_threads(args.blood_bin, blood_env, args.threads)

    prompt_text = Path(args.prompt_file).read_text(encoding="utf-8") if not args.token_ids_file else ""

    results: list[dict[str, Any]] = []
    ref_gen: str | None = None
    ref_batch: int | None = None

    for idx, bsz in enumerate(batches):
        cmd = [
            args.blood_bin,
            "run",
            "--model",
            args.blood_model,
            "--preset",
            args.preset,
            "--passes",
            str(args.passes),
            "--temp",
            "0.0",
            "--max-tokens",
            str(args.max_tokens),
            "--prefill-batch",
            str(bsz),
            "--expert-io",
            args.expert_io,
            "--profile",
        ]
        if args.expert_io == "lru":
            cache_mb = args.expert_cache_mb if args.expert_cache_mb > 0 else 2560
            cmd += ["--expert-cache-mb", str(cache_mb), "--cache-policy", args.cache_policy]
            io_tag = f"lru-{cache_mb}MiB"
        else:
            cmd += ["--expert-cache-mb", "0"]
            io_tag = "mmap"
        if args.token_ids_file:
            cmd += ["--token-ids-file", args.token_ids_file]
        else:
            cmd += ["--raw-prompt", "--prompt", prompt_text]

        ev = blood_globs if (args.evict_each or (args.evict_first and idx == 0)) else None
        mode_tag = "cold" if ev else "warm"
        name = f"sweep/{args.preset}-{io_tag}-B{bsz} ({mode_tag})"
        res = run_benchmark_case(name, "blood", cmd, evict_globs=ev, env=blood_env)

        gen_text = res.get("generated_text") or extract_generated_text(res.get("stdout_tail", ""))
        res["prefill_batch"] = bsz
        res["expert_io"] = args.expert_io
        res["generated_text"] = gen_text
        if ref_gen is None:
            ref_gen = gen_text
            ref_batch = bsz
            res["exact_output_match_ref"] = True
        else:
            res["exact_output_match_ref"] = (gen_text == ref_gen)
            if not res["exact_output_match_ref"]:
                print(
                    f"  [WARN] Output mismatch vs B={ref_batch}: B={bsz} produced different text!\n"
                    f"    ref(B={ref_batch}): {ref_gen!r}\n"
                    f"    got(B={bsz}): {gen_text!r}",
                    file=sys.stderr,
                    flush=True,
                )

        pf_p = res.get("prefill_profile", {})
        if pf_p:
            top_items = sorted(pf_p.items(), key=lambda kv: kv[1]["ms"], reverse=True)[:5]
            top_str = ", ".join(f"{k}={v['pct']:.1f}% ({v['ms']:.0f}ms)" for k, v in top_items)
            print(
                f"  [Prefill B={bsz}] load={res.get('load_ms', 0)/1000.0:.2f}s "
                f"batches={res.get('prefill_batches')} "
                f"distinct_exp={res.get('prefill_distinct_experts')} "
                f"reuse={res.get('prefill_expert_reuse')}x | "
                f"top: {top_str}",
                flush=True,
            )
        results.append(res)

    failed = [r for r in results if not r.get("ok", False)]
    if failed:
        print(f"\nERROR: {len(failed)}/{len(results)} sweep case(s) failed; refusing to write {args.out_json}", file=sys.stderr)
        return 1

    print("\n=== PREFILL BATCH SWEEP SUMMARY ===")
    print(f"{'Batch':>5} | {'Load':>6} | {'WarmTTFT':>9} | {'Prefill':>8} | {'Decode':>8} | {'Wall':>7} | {'DistExp':>7} | {'Reuse':>6} | {'PhyRd':>6} | {'RSS':>7} | {'Swap':>6} | {'OutEq':>5}")
    for r in results:
        print(
            f"{r['prefill_batch']:5d} | "
            f"{r.get('load_ms', 0)/1000.0:5.2f}s | "
            f"{r.get('warm_ttft_ms', 0)/1000.0:8.2f}s | "
            f"{r.get('prefill_tps', 0):6.2f}/s | "
            f"{r.get('decode_tps', 0):6.2f}/s | "
            f"{r.get('wall_ms', 0)/1000.0:6.1f}s | "
            f"{r.get('prefill_distinct_experts', 0):7d} | "
            f"{r.get('prefill_expert_reuse', 0):5.2f}x | "
            f"{r.get('proc_read_gb', 0):5.2f}G | "
            f"{r.get('ru_maxrss_mib', 0):6.0f}M | "
            f"{r.get('vm_swap_peak_mib', 0):5.0f}M | "
            f"{'YES' if r.get('exact_output_match_ref') else 'DIFF':>5}"
        )

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved verified sweep results to {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
