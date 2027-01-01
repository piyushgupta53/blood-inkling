#!/usr/bin/env python3
"""Controlled benchmark & unrounded-logit verification suite for Option A:
  - logits      : Unrounded raw IEEE-754 f32 logit check across prefill modes
                  (base, 4row, overlap, both) on real 26.4B Config A.
  - ablation    : 4-way interleaved prefill ablation (base / 4row / overlap / both)
                  + separate --profile breakdown on real 26.4B Config A.
  - cache-sweep : Expert-cache budget sweep (8 / 8.5 / 9 / 10 GiB, etc.) measuring
                  exact peak RSS bytes (ru_maxrss * 1024 and VmHWM * 1024), swap,
                  disk reads, hit rate, TTFT, and decode throughput against the
                  strict 12,000,000,000-byte RAM limit.
  - sustained   : Same-session interleaved sustained H2H vs pinned llama.cpp
                  across prompt/gen shapes (128/32, 128/128, 512/128, 1024/256),
                  verifying exact prompt token-ID equality, actual generated
                  tokens, early EOS behavior, TTFT, prefill/decode t/s, wall time,
                  exact peak RSS bytes/MiB, swap, and physical disk reads.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Reuse proven /proc + wait4 monitoring and parsers from bench_head_to_head.py
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import bench_head_to_head as h2h  # noqa: E402

BLOOD_BIN = "/home/antigravity/blood-inkling/target/inkling"
BLOOD_MODEL = "/home/antigravity/models/Inkling-2-Mini"
LLAMA_COMPLETION = "/home/antigravity/llama.cpp/build/bin/llama-completion"
LLAMA_TOKENIZE = "/home/antigravity/llama.cpp/build/bin/llama-tokenize"
LLAMA_GGUF = "/home/antigravity/models/gguf/Inkling-2-Mini-NVFP4.gguf"
WIKI_RAW = "/home/antigravity/eval_data/wiki.test.raw"
RAM_LIMIT_BYTES = 12_000_000_000


def make_blood_env(threads: int) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("BLOOD_NUM_THREADS", None)
    env["BLOOD_THREADS"] = str(threads)
    return env


def run_case_exact(
    name: str,
    engine: str,
    cmd: list[str],
    env: dict[str, str] | None = None,
    evict_globs: list[str] | None = None,
    allow_missing_decode: bool = False,
) -> dict[str, Any]:
    """Run a single benchmark trial and capture exact bytes for peak RSS & I/O."""
    evicted = 0
    if evict_globs:
        evicted = h2h.evict_page_cache(evict_globs)
        time.sleep(0.2)
    print(f"\n==> [{name}]", flush=True)
    res = h2h.run_monitored(cmd, env=env)
    parsed = (
        h2h.parse_blood_output(res["stdout"])
        if engine == "blood"
        else h2h.parse_llama_completion_output(res["stdout"], res["stderr"])
    )
    if engine == "llama" and "decode_ms" in parsed:
        parsed["cold_ttft_ms"] = max(0.0, res["wall_ms"] - parsed["decode_ms"])
    # Check exact bytes: on Linux os.wait4 ru_maxrss is in KiB (1024 bytes)
    ru_maxrss_bytes = int(round(res["ru_maxrss_mib"] * 1024.0 * 1024.0))
    vm_hwm_bytes = int(round(res["vm_hwm_mib"] * 1024.0 * 1024.0))
    peak_rss_bytes = max(ru_maxrss_bytes, vm_hwm_bytes)

    # Also capture Blood overlapped prefill/decode profile details if present
    ov_prefill: dict[str, Any] = {}
    ov_decode: dict[str, Any] = {}
    sec = ""
    for line in res["stdout"].splitlines():
        if line.startswith("[Prefill Profile]"):
            sec = "pf"
            continue
        if line.startswith("[Decode Profile]"):
            sec = "dec"
            continue
        if line.startswith("[") and not line.startswith(" "):
            sec = ""
        target = ov_prefill if sec == "pf" else (ov_decode if sec == "dec" else None)
        if target is None:
            continue
        m = re.search(r"MoE Experts \(Elapsed\)\s*:\s*([\d.]+)\s+ms\s+\(([\d.]+)%\)\s+\[overlapped_waves=(\d+)\]", line)
        if m:
            target["moe_elapsed_ms"] = float(m.group(1))
            target["moe_elapsed_pct"] = float(m.group(2))
            target["overlapped_waves"] = int(m.group(3))
        m = re.search(r"MoE Exposed I/O\+Sync\s*:\s*([\d.]+)\s+ms\s+\(([\d.]+)%", line)
        if m:
            target["moe_exposed_io_ms"] = float(m.group(1))
            target["moe_exposed_io_pct"] = float(m.group(2))
        m = re.search(r"MoE Max Worker I/O\s*:\s*([\d.]+)\s+ms\s+\(sum across threads=([\d.]+)\s+ms\)", line)
        if m:
            target["moe_max_worker_io_ms"] = float(m.group(1))
            target["moe_sum_worker_io_ms"] = float(m.group(2))
        m = re.search(r"MoE Max Worker Compute\s*:\s*([\d.]+)\s+ms\s+\(sum across threads=([\d.]+)\s+ms\)", line)
        if m:
            target["moe_max_worker_comp_ms"] = float(m.group(1))
            target["moe_sum_worker_comp_ms"] = float(m.group(2))
    if ov_prefill:
        parsed["prefill_overlap_profile"] = ov_prefill
    if ov_decode:
        parsed["decode_overlap_profile"] = ov_decode

    # Detect actual generated tokens and early EOS
    gen_toks = parsed.get("decode_toks", 0)
    if engine == "llama":
        # If llama stopped at 1 token (EOS immediately), eval time may show 0 runs or be omitted
        m_ev = re.search(r"(?<!prompt )eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs", res["stderr"] + "\n" + res["stdout"])
        if m_ev and int(m_ev.group(2)) == 0:
            gen_toks = 1
            parsed["decode_toks"] = 1
            parsed["decode_post_first_toks"] = 0
        # Also detect EOS in llama-completion stderr/stdout if present
        if "stop type: eos" in (res["stderr"] + res["stdout"]).lower() or "<|end_message|>" in res["stdout"]:
            parsed["eos_detected_text"] = True

    req = ("prefill_tps", "warm_ttft_ms") if allow_missing_decode else ("prefill_tps", "decode_tps", "warm_ttft_ms")
    missing = [k for k in req if k not in parsed]
    ok = (res["returncode"] == 0) and (len(missing) == 0)

    out = {
        "name": name,
        "engine": engine,
        "ok": ok,
        "returncode": res["returncode"],
        "evicted_gb": evicted / 1e9,
        "wall_ms": res["wall_ms"],
        "ru_maxrss_bytes": ru_maxrss_bytes,
        "vm_hwm_bytes": vm_hwm_bytes,
        "peak_rss_bytes": peak_rss_bytes,
        "ru_maxrss_mib": res["ru_maxrss_mib"],
        "vm_hwm_mib": res["vm_hwm_mib"],
        "vm_swap_peak_mib": res["vm_swap_peak_mib"],
        "within_12gb_bytes": peak_rss_bytes <= RAM_LIMIT_BYTES,
        "ru_majflt": res["ru_majflt"],
        "ru_inblock_gb": res["ru_inblock_bytes"] / 1e9,
        "proc_read_bytes": res["proc_read_bytes"],
        "proc_read_gb": res["proc_read_bytes"] / 1e9,
        "proc_rchar_gb": res["proc_rchar_bytes"] / 1e9,
        "user_s": res["user_s"],
        "sys_s": res["sys_s"],
        **parsed,
    }
    print(
        f"    rc={out['returncode']} | wall={out['wall_ms']/1000:.2f}s | "
        f"warm_ttft={out.get('warm_ttft_ms', -1):.1f}ms | pp={out.get('prefill_tps', -1):.2f} t/s | "
        f"tg={out.get('decode_tps', -1):.2f} t/s (gen={out.get('decode_toks', -1)}) | "
        f"RSS={out['ru_maxrss_mib']:.1f} MiB ({out['peak_rss_bytes']:,} B, <=12GB:{out['within_12gb_bytes']}) | "
        f"Swap={out['vm_swap_peak_mib']:.1f} MiB | DiskRead={out['proc_read_gb']:.2f} GB | "
        f"LRU_hit={out.get('lru_hit_pct', -1)}%",
        flush=True,
    )
    if not ok:
        print(f"    ERROR: [{name}] rc={out['returncode']} missing={missing}", file=sys.stderr, flush=True)
        print("    STDOUT tail:", res["stdout"][-600:], file=sys.stderr, flush=True)
        print("    STDERR tail:", res["stderr"][-600:], file=sys.stderr, flush=True)
    return out


def compare_raw_logits(ref_path: str, test_path: str, vocab_size: int = 200058) -> dict[str, Any]:
    raw_ref = Path(ref_path).read_bytes()
    raw_test = Path(test_path).read_bytes()
    if len(raw_ref) != len(raw_test):
        raise RuntimeError(f"Logit file size mismatch: {len(raw_ref)} vs {len(raw_test)}")
    if len(raw_ref) % (vocab_size * 4) != 0:
        raise RuntimeError(f"Logit file size {len(raw_ref)} not divisible by {vocab_size * 4}")
    rows = len(raw_ref) // (vocab_size * 4)
    f_ref = array.array("f")
    f_ref.frombytes(raw_ref)
    f_test = array.array("f")
    f_test.frombytes(raw_test)
    u_ref = array.array("I")
    u_ref.frombytes(raw_ref)
    u_test = array.array("I")
    u_test.frombytes(raw_test)

    total = len(f_ref)
    diff_bits = 0
    max_abs = 0.0
    sum_abs = 0.0
    dot = 0.0
    n_ref = 0.0
    n_test = 0.0
    nonfinite = 0
    top1_agree = 0
    per_row: list[dict[str, Any]] = []

    for r in range(rows):
        base = r * vocab_size
        r_max_abs = 0.0
        r_diff_bits = 0
        best_ref_i = 0
        best_ref_v = -1e38
        best_test_i = 0
        best_test_v = -1e38
        for j in range(vocab_size):
            idx = base + j
            a = f_ref[idx]
            b = f_test[idx]
            if not math.isfinite(a) or not math.isfinite(b):
                nonfinite += 1
            if u_ref[idx] != u_test[idx]:
                diff_bits += 1
                r_diff_bits += 1
            d = abs(a - b)
            sum_abs += d
            if d > max_abs:
                max_abs = d
            if d > r_max_abs:
                r_max_abs = d
            dot += a * b
            n_ref += a * a
            n_test += b * b
            if a > best_ref_v:
                best_ref_v = a
                best_ref_i = j
            if b > best_test_v:
                best_test_v = b
                best_test_i = j
        if best_ref_i == best_test_i:
            top1_agree += 1
        per_row.append({
            "row": r,
            "ref_top1": best_ref_i,
            "test_top1": best_test_i,
            "top1_match": best_ref_i == best_test_i,
            "max_abs": r_max_abs,
            "diff_bits": r_diff_bits,
        })

    cos = dot / math.sqrt(max(n_ref * n_test, 1e-30))
    return {
        "rows": rows,
        "vocab_size": vocab_size,
        "total_floats": total,
        "nonfinite": nonfinite,
        "diff_bits": diff_bits,
        "bit_exact": diff_bits == 0,
        "max_abs": max_abs,
        "mean_abs": sum_abs / max(1, total),
        "cosine": cos,
        "top1_agree": top1_agree,
        "top1_total": rows,
        "per_row": per_row,
    }


def cmd_logits(args: argparse.Namespace) -> int:
    env = make_blood_env(args.threads)
    h2h.verify_blood_threads(args.blood_bin, env, args.threads)
    out_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    modes = ["base", "4row", "overlap", "both"]
    runs: dict[str, Any] = {}
    for mode in modes:
        lpath = str(out_dir / f"real_logits_{mode}.bin")
        cmd = [
            args.blood_bin, "run",
            "--model", args.blood_model,
            "--preset", "quality",
            "--expert-io", "lru",
            "--expert-cache-mb", str(args.cache_mb),
            "--cache-policy", "class-lru",
            "--prefill-batch", str(args.prefill_batch),
            "--prefill-mode", mode,
            "--token-ids-file", args.token_ids_file,
            "--passes", "3",
            "--temp", "0.0",
            "--max-tokens", str(args.max_tokens),
            "--dump-logits", lpath,
        ]
        res = run_case_exact(f"logits/{mode}", "blood", cmd, env=env)
        if not res["ok"]:
            return 1
        runs[mode] = {"run": res, "logits_path": lpath}

    comparisons: dict[str, Any] = {}
    ref_path = runs["base"]["logits_path"]
    for mode in ("4row", "overlap", "both"):
        cmp = compare_raw_logits(ref_path, runs[mode]["logits_path"])
        comparisons[f"{mode}_vs_base"] = cmp
        print(
            f"[LOGIT CHECK] {mode} vs base: rows={cmp['rows']} top1={cmp['top1_agree']}/{cmp['top1_total']} "
            f"max_abs={cmp['max_abs']:.6e} mean_abs={cmp['mean_abs']:.6e} cos={cmp['cosine']:.9f} "
            f"diff_bits={cmp['diff_bits']}/{cmp['total_floats']} nonfinite={cmp['nonfinite']}",
            flush=True,
        )
        if cmp["nonfinite"] > 0 or cmp["top1_agree"] != cmp["top1_total"] or cmp["cosine"] < 0.9995:
            print(f"ERROR: logit check failed for {mode} vs base!", file=sys.stderr)
            return 1

    payload = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "threads": args.threads,
        "cache_mb": args.cache_mb,
        "prefill_batch": args.prefill_batch,
        "max_tokens": args.max_tokens,
        "token_ids_file": args.token_ids_file,
        "runs": {k: v["run"] for k, v in runs.items()},
        "comparisons": comparisons,
    }
    Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved unrounded logit check to {args.out_json}", flush=True)
    return 0


def cmd_ablation(args: argparse.Namespace) -> int:
    env = make_blood_env(args.threads)
    h2h.verify_blood_threads(args.blood_bin, env, args.threads)

    modes = args.modes.split(",")
    all_runs: list[dict[str, Any]] = []

    def build_cmd(mode: str, profile: bool = False) -> list[str]:
        cmd = [
            args.blood_bin, "run",
            "--model", args.blood_model,
            "--preset", "quality",
            "--expert-io", args.expert_io,
            "--expert-cache-mb", str(args.cache_mb),
            "--cache-policy", "class-lru",
            "--prefill-batch", str(args.prefill_batch),
            "--prefill-mode", mode,
            "--token-ids-file", args.token_ids_file,
            "--passes", "3",
            "--temp", "0.0",
            "--max-tokens", str(args.max_tokens),
        ]
        if profile:
            cmd.append("--profile")
        return cmd

    # 1 priming run to warm OS page cache uniformly before interleaved rounds
    if not args.skip_prime:
        r_prime = run_case_exact("ablation/prime(both)", "blood", build_cmd("both"), env=env)
        if not r_prime["ok"]:
            return 1
        all_runs.append(r_prime)

    # Interleaved warm rounds (alternate order on odd rounds to cancel drift)
    by_mode: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}
    for rnd in range(1, args.rounds + 1):
        order = modes if (rnd % 2 == 1) else list(reversed(modes))
        for mode in order:
            r = run_case_exact(f"ablation/r{rnd}/{mode}", "blood", build_cmd(mode), env=env)
            if not r["ok"]:
                return 1
            r["round"] = rnd
            r["prefill_mode"] = mode
            all_runs.append(r)
            by_mode[mode].append(r)

    # Separate profile runs (never mixed into timed medians)
    profiles: dict[str, Any] = {}
    if args.profile_modes:
        for mode in args.profile_modes.split(","):
            rp = run_case_exact(f"ablation/profile/{mode}", "blood", build_cmd(mode, profile=True), env=env)
            if not rp["ok"]:
                return 1
            profiles[mode] = rp

    summary: dict[str, Any] = {}
    base_ttft = None
    for mode in modes:
        rs = by_mode[mode]
        med_ttft = statistics.median([x["warm_ttft_ms"] for x in rs])
        med_pf_ms = statistics.median([x["prefill_ms"] for x in rs])
        med_pf_tps = statistics.median([x["prefill_tps"] for x in rs])
        med_dec_tps = statistics.median([x["decode_tps"] for x in rs])
        med_wall = statistics.median([x["wall_ms"] for x in rs])
        max_rss_b = max(x["peak_rss_bytes"] for x in rs)
        if mode == "base":
            base_ttft = med_ttft
        summary[mode] = {
            "rounds": len(rs),
            "median_warm_ttft_ms": med_ttft,
            "median_prefill_ms": med_pf_ms,
            "median_prefill_tps": med_pf_tps,
            "median_decode_tps": med_dec_tps,
            "median_wall_ms": med_wall,
            "max_peak_rss_bytes": max_rss_b,
            "max_peak_rss_mib": max_rss_b / (1024.0 * 1024.0),
            "max_swap_mib": max(x["vm_swap_peak_mib"] for x in rs),
            "median_proc_read_gb": statistics.median([x["proc_read_gb"] for x in rs]),
        }
    if base_ttft:
        for mode, s in summary.items():
            s["ttft_speedup_vs_base"] = base_ttft / s["median_warm_ttft_ms"]
            s["ttft_delta_pct"] = (s["median_warm_ttft_ms"] - base_ttft) * 100.0 / base_ttft

    print("\n=== 4-WAY PREFILL ABLATION SUMMARY ===", flush=True)
    for mode in modes:
        s = summary[mode]
        sp = s.get("ttft_speedup_vs_base", 1.0)
        print(
            f"  {mode:8s}: med_TTFT={s['median_warm_ttft_ms']:8.1f} ms ({sp:.3f}x) | "
            f"pp={s['median_prefill_tps']:5.2f} t/s | tg={s['median_decode_tps']:5.2f} t/s | "
            f"wall={s['median_wall_ms']/1000:5.2f}s | maxRSS={s['max_peak_rss_mib']:.1f} MiB",
            flush=True,
        )

    payload = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "threads": args.threads,
        "expert_io": args.expert_io,
        "cache_mb": args.cache_mb,
        "prefill_batch": args.prefill_batch,
        "max_tokens": args.max_tokens,
        "rounds": args.rounds,
        "token_ids_file": args.token_ids_file,
        "summary": summary,
        "runs": all_runs,
        "profiles": profiles,
    }
    Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved ablation JSON to {args.out_json}", flush=True)
    return 0


def cmd_cache_sweep(args: argparse.Namespace) -> int:
    env = make_blood_env(args.threads)
    h2h.verify_blood_threads(args.blood_bin, env, args.threads)

    budgets = [int(x) for x in args.budgets_mb.split(",")]
    results_by_budget: dict[str, Any] = {}

    for mb in budgets:
        trials: list[dict[str, Any]] = []
        for t in range(0, args.warm_repeats + 1):
            label = "prime" if t == 0 else f"warm{t}"
            cmd = [
                args.blood_bin, "run",
                "--model", args.blood_model,
                "--preset", "quality",
                "--expert-io", "lru",
                "--expert-cache-mb", str(mb),
                "--cache-policy", "class-lru",
                "--prefill-batch", str(args.prefill_batch),
                "--prefill-mode", args.prefill_mode,
                "--token-ids-file", args.token_ids_file,
                "--passes", "3",
                "--temp", "0.0",
                "--max-tokens", str(args.max_tokens),
            ]
            r = run_case_exact(f"sweep/{mb}MiB/{label}", "blood", cmd, env=env)
            if not r["ok"]:
                return 1
            r["trial"] = label
            trials.append(r)
        warm = [x for x in trials if x["trial"] != "prime"]
        prime_trials = [x for x in trials if x["trial"] == "prime"]
        max_rss_all = max(x["peak_rss_bytes"] for x in trials)
        max_swap_all = max(x["vm_swap_peak_mib"] for x in trials)
        has_warm = len(warm) > 0
        results_by_budget[str(mb)] = {
            "budget_mb": mb,
            "budget_gib": mb / 1024.0,
            "trials": trials,
            "prime_trials": len(prime_trials),
            "warm_trials": len(warm),
            "has_warm_trials": has_warm,
            "max_peak_rss_bytes_all_trials": max_rss_all,
            "max_peak_rss_mib_all_trials": max_rss_all / (1024.0 * 1024.0),
            "within_12gb_bytes": max_rss_all <= RAM_LIMIT_BYTES,
            "max_swap_mib_all_trials": max_swap_all,
            "zero_swap": max_swap_all == 0.0,
            "median_warm_ttft_ms": statistics.median([x["warm_ttft_ms"] for x in warm]) if has_warm else None,
            "median_warm_prefill_tps": statistics.median([x["prefill_tps"] for x in warm]) if has_warm else None,
            "median_warm_decode_tps": statistics.median([x["decode_tps"] for x in warm]) if has_warm else None,
            "median_warm_wall_ms": statistics.median([x["wall_ms"] for x in warm]) if has_warm else None,
            "median_warm_hit_pct": statistics.median([x.get("lru_hit_pct", 0.0) for x in warm]) if has_warm else None,
            "median_warm_proc_read_gb": statistics.median([x["proc_read_gb"] for x in warm]) if has_warm else None,
            "median_warm_lru_disk_read_gb": statistics.median([x.get("lru_disk_read_gb", 0.0) for x in warm]) if has_warm else None,
        }

    print("\n=== CACHE BUDGET SWEEP SUMMARY (Limit: 12,000,000,000 B = 11,444.09 MiB) ===", flush=True)
    for mb in budgets:
        s = results_by_budget[str(mb)]
        if s["has_warm_trials"]:
            print(
                f"  {s['budget_gib']:5.2f} GiB ({mb:5d} MiB): maxRSS={s['max_peak_rss_bytes_all_trials']:14,d} B "
                f"({s['max_peak_rss_mib_all_trials']:7.1f} MiB) <=12GB:{str(s['within_12gb_bytes']):5s} | "
                f"Swap={s['max_swap_mib_all_trials']:4.1f} MiB | hit={s['median_warm_hit_pct']:5.1f}% | "
                f"TTFT={s['median_warm_ttft_ms']:7.1f} ms | tg={s['median_warm_decode_tps']:5.2f} t/s | "
                f"wall={s['median_warm_wall_ms']/1000:5.2f}s | physRead={s['median_warm_proc_read_gb']:5.2f} GB",
                flush=True,
            )
        else:
            print(
                f"  {s['budget_gib']:5.2f} GiB ({mb:5d} MiB): maxRSS={s['max_peak_rss_bytes_all_trials']:14,d} B "
                f"({s['max_peak_rss_mib_all_trials']:7.1f} MiB) <=12GB:{str(s['within_12gb_bytes']):5s} | "
                f"Swap={s['max_swap_mib_all_trials']:4.1f} MiB | (PRIME ONLY — no warm trials)",
                flush=True,
            )

    payload = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ram_limit_bytes": RAM_LIMIT_BYTES,
        "threads": args.threads,
        "prefill_batch": args.prefill_batch,
        "prefill_mode": args.prefill_mode,
        "max_tokens": args.max_tokens,
        "warm_repeats": args.warm_repeats,
        "token_ids_file": args.token_ids_file,
        "budgets": results_by_budget,
    }
    Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved cache sweep JSON to {args.out_json}", flush=True)
    return 0


def build_exact_prompt(target_tokens: int, out_txt: Path, out_ids: Path, blood_bin: str, blood_model: str, llama_tok: str, llama_gguf: str) -> list[int]:
    """Slice WikiText-2 text (without trailing newline) to hit exact target_tokens and assert 100% Blood==llama token ID match."""
    def tok_blood_file(path: Path) -> list[int]:
        p = subprocess.run(
            [blood_bin, "tokenize", f"{blood_model}/tokenizer.json", "--file", str(path)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True,
        )
        return [int(x) for x in p.stdout.strip().split(",") if x.strip()]

    if out_txt.is_file() and out_ids.is_file():
        chosen_ids = tok_blood_file(out_txt)
        saved_ids = [int(x) for x in out_ids.read_text(encoding="utf-8").strip().split(",") if x.strip()]
        if len(chosen_ids) == target_tokens and chosen_ids == saved_ids:
            p_l = subprocess.run(
                [llama_tok, "-m", llama_gguf, "--ids", "-f", str(out_txt)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True,
            )
            llama_ids = [int(x) for x in re.findall(r"\d+", p_l.stdout)]
            if llama_ids == chosen_ids:
                print(f"[verify] Prompt {out_txt.name}: exact 100% Blood == llama.cpp token-ID match ({len(chosen_ids)} tokens)", flush=True)
                return chosen_ids

    raw = Path(WIKI_RAW).read_text(encoding="utf-8")
    # Binary search character prefix length to hit target_tokens via Blood tokenizer
    lo, hi = target_tokens, min(len(raw), target_tokens * 12)

    def tok_blood(text: str) -> list[int]:
        tmp = out_txt.with_suffix(".tmp.txt")
        tmp.write_text(text, encoding="utf-8")
        return tok_blood_file(tmp)

    while lo < hi:
        mid = (lo + hi) // 2
        ids = tok_blood(raw[:mid])
        if len(ids) < target_tokens:
            lo = mid + 1
        else:
            hi = mid

    chosen_text = None
    chosen_ids: list[int] = []
    for delta in range(-20, 40):
        pos = max(1, lo + delta)
        cand = raw[:pos].rstrip("\n")
        ids = tok_blood(cand)
        if len(ids) == target_tokens:
            chosen_text = cand
            chosen_ids = ids
            break
    if chosen_text is None:
        raise RuntimeError(f"Could not slice WikiText-2 to exactly {target_tokens} tokens around char {lo}")

    out_txt.write_text(chosen_text, encoding="utf-8")
    out_ids.write_text(",".join(str(x) for x in chosen_ids) + "\n", encoding="utf-8")

    # Verify 100% identical token IDs with llama-tokenize!
    p_l = subprocess.run(
        [llama_tok, "-m", llama_gguf, "--ids", "-f", str(out_txt)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True,
    )
    llama_ids = [int(x) for x in re.findall(r"\d+", p_l.stdout)]
    if llama_ids != chosen_ids:
        raise RuntimeError(
            f"Token ID mismatch for {target_tokens}-token prompt!\n"
            f"  Blood ({len(chosen_ids)}): {chosen_ids[:16]} ... {chosen_ids[-8:]}\n"
            f"  llama ({len(llama_ids)}): {llama_ids[:16]} ... {llama_ids[-8:]}"
        )
    print(f"[verify] Prompt {out_txt.name}: exact 100% Blood == llama.cpp token-ID match ({len(chosen_ids)} tokens)", flush=True)
    return chosen_ids


RESUME_REQUIRED_META_KEYS = (
    "llama_sha",
    "threads",
    "prompt_tokens",
    "max_tokens",
    "ctx",
    "blood_12g_mb",
    "prefill_batch",
    "prefill_mode",
    "evict_other_engine_cache",
    "prompt_token_count_verified",
)


def validate_sustained_resume(prev: dict[str, Any], expected_meta: dict[str, Any]) -> None:
    """Refuse to resume if any workload/hardware/engine configuration differs from the checkpoint."""
    if not isinstance(prev, dict) or not isinstance(prev.get("runs"), list):
        raise ValueError("Cannot resume: checkpoint JSON is missing a valid 'runs' list")
    mismatches: list[str] = []
    for k in RESUME_REQUIRED_META_KEYS:
        if k not in prev:
            mismatches.append(f"{k}: missing in checkpoint (expected {expected_meta[k]!r})")
        elif prev[k] != expected_meta[k]:
            mismatches.append(f"{k}: checkpoint={prev[k]!r} != current={expected_meta[k]!r}")
    if mismatches:
        raise ValueError(
            "Refusing to --resume into mixed benchmark configuration:\n  - " + "\n  - ".join(mismatches)
        )


def extract_unique_run_keys(runs: list[dict[str, Any]]) -> set[tuple[str, str]]:
    """Return unique (round, config) keys and fail loudly if duplicates or malformed entries exist."""
    seen: set[tuple[str, str]] = set()
    for idx, r in enumerate(runs):
        rnd = r.get("round")
        cfg = r.get("config")
        if not isinstance(rnd, str) or not rnd or not isinstance(cfg, str) or not cfg:
            raise ValueError(f"Malformed trial entry at index {idx}: missing 'round' or 'config'")
        key = (rnd, cfg)
        if key in seen:
            raise ValueError(f"Duplicate trial detected for (round={rnd!r}, config={cfg!r}) at index {idx}")
        seen.add(key)
    return seen


def summarize_sustained_runs(
    all_runs: list[dict[str, Any]],
    active_config_names: list[str],
) -> dict[str, Any]:
    """Compute per-config sustained summaries, strictly keeping prime trials separate from warm medians."""
    ordered_names: list[str] = []
    for r in all_runs:
        cn = r.get("config")
        if cn and cn not in ordered_names:
            ordered_names.append(cn)
    for cn in active_config_names:
        if cn not in ordered_names:
            ordered_names.append(cn)
    runs_by_cfg: dict[str, list[dict[str, Any]]] = {cn: [] for cn in ordered_names}
    for r in all_runs:
        cn = r.get("config")
        if cn in runs_by_cfg:
            runs_by_cfg[cn].append(r)

    summary: dict[str, Any] = {}
    for cfg_name in ordered_names:
        rs = runs_by_cfg[cfg_name]
        if not rs:
            continue
        prime = [x for x in rs if x["round"] == "prime"]
        warm = [x for x in rs if x["round"] != "prime"]
        has_warm = len(warm) > 0
        max_rss_b = max(x["peak_rss_bytes"] for x in rs)
        summary[cfg_name] = {
            "total_trials": len(rs),
            "prime_trials": len(prime),
            "warm_trials": len(warm),
            "has_warm_trials": has_warm,
            "actual_gen_tokens": [x.get("decode_toks", -1) for x in rs],
            "early_eos_any": any(x.get("early_eos", False) for x in rs),
            "prime_ttft_ms": prime[0]["warm_ttft_ms"] if prime else None,
            "prime_wall_ms": prime[0]["wall_ms"] if prime else None,
            "median_warm_ttft_ms": statistics.median([x["warm_ttft_ms"] for x in warm]) if has_warm else None,
            "median_warm_prefill_tps": statistics.median([x["prefill_tps"] for x in warm]) if has_warm else None,
            "median_warm_decode_tps": statistics.median([x["decode_tps"] for x in warm]) if has_warm else None,
            "median_warm_wall_ms": statistics.median([x["wall_ms"] for x in warm]) if has_warm else None,
            "max_peak_rss_bytes": max_rss_b,
            "max_peak_rss_mib": max_rss_b / (1024.0 * 1024.0),
            "within_12gb_bytes": max_rss_b <= RAM_LIMIT_BYTES,
            "max_swap_mib": max(x["vm_swap_peak_mib"] for x in rs),
            "median_warm_proc_read_gb": statistics.median([x["proc_read_gb"] for x in warm]) if has_warm else None,
            "median_warm_hit_pct": statistics.median([x.get("lru_hit_pct", -1.0) for x in warm]) if has_warm else None,
        }
    return summary


def cmd_sustained(args: argparse.Namespace) -> int:
    env = make_blood_env(args.threads)
    h2h.verify_blood_threads(args.blood_bin, env, args.threads)

    prompt_dir = Path(args.prompt_dir)
    prompt_dir.mkdir(parents=True, exist_ok=True)
    prompt_txt = prompt_dir / f"prompt_{args.prompt_tokens}_exact.txt"
    prompt_ids_file = prompt_dir / f"prompt_{args.prompt_tokens}_exact.ids"
    token_ids = build_exact_prompt(
        args.prompt_tokens, prompt_txt, prompt_ids_file,
        args.blood_bin, args.blood_model, args.llama_tokenize, args.llama_gguf,
    )

    # Verify pinned llama.cpp SHA
    llama_sha = subprocess.run(
        ["git", "-C", str(Path(args.llama_completion).parents[2]), "rev-parse", "HEAD"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True,
    ).stdout.strip()

    ctx = max(args.ctx, args.prompt_tokens + args.max_tokens + 64)
    # Build engine configurations (matched EOS stopping, matched temp=0.0, matched threads, matched ctx)
    configs: list[tuple[str, str, list[str], dict[str, str] | None]] = []
    selected = set(args.engines.split(","))

    if "llama" in selected:
        llama_cmd = [
            args.llama_completion,
            "-m", args.llama_gguf,
            "-ngl", "0",
            "-t", str(args.threads),
            "-tb", str(args.threads),
            "-c", str(ctx),
            "-n", str(args.max_tokens),
            "--temp", "0.0",
            "-s", "42",
            "-no-cnv",
            "--no-warmup",
            "--perf",
            "--no-display-prompt",
            "--simple-io",
            "-f", str(prompt_txt),
        ]
        configs.append(("llama_nvfp4", "llama", llama_cmd, None))

    if "blood_12g" in selected:
        b12_cmd = [
            args.blood_bin, "run",
            "--model", args.blood_model,
            "--preset", "quality",
            "--expert-io", "lru",
            "--expert-cache-mb", str(args.blood_12g_mb),
            "--cache-policy", "class-lru",
            "--prefill-batch", str(args.prefill_batch),
            "--prefill-mode", args.prefill_mode,
            "--token-ids-file", str(prompt_ids_file),
            "--passes", "3",
            "--temp", "0.0",
            "--seed", "42",
            "--max-tokens", str(args.max_tokens),
        ]
        configs.append((f"blood_a_{args.blood_12g_mb}mb", "blood", b12_cmd, env))

    if "blood_2.5g" in selected:
        b25_cmd = [
            args.blood_bin, "run",
            "--model", args.blood_model,
            "--preset", "quality",
            "--expert-io", "lru",
            "--expert-cache-mb", "2560",
            "--cache-policy", "class-lru",
            "--prefill-batch", str(args.prefill_batch),
            "--prefill-mode", args.prefill_mode,
            "--token-ids-file", str(prompt_ids_file),
            "--passes", "3",
            "--temp", "0.0",
            "--seed", "42",
            "--max-tokens", str(args.max_tokens),
        ]
        configs.append(("blood_a_2560mb", "blood", b25_cmd, env))

    expected_meta = {
        "llama_sha": llama_sha,
        "threads": args.threads,
        "prompt_tokens": args.prompt_tokens,
        "max_tokens": args.max_tokens,
        "ctx": ctx,
        "blood_12g_mb": args.blood_12g_mb,
        "prefill_batch": args.prefill_batch,
        "prefill_mode": args.prefill_mode,
        "evict_other_engine_cache": True,
        "prompt_token_count_verified": len(token_ids),
    }

    out_path = Path(args.out_json)
    all_runs: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    if args.resume and out_path.is_file():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        validate_sustained_resume(prev, expected_meta)
        all_runs = prev.get("runs", [])
        seen_keys = extract_unique_run_keys(all_runs)
        print(f"[resume] Verified matching config in {out_path} ({len(all_runs)} existing unique trials)", flush=True)
    elif args.resume and not out_path.is_file():
        print(f"[resume] {out_path} does not exist yet; starting fresh", flush=True)

    blood_globs = [f"{args.blood_model}/*.safetensors"]
    llama_globs = [args.llama_gguf]

    def save_checkpoint():
        extract_unique_run_keys(all_runs)
        summary = summarize_sustained_runs(all_runs, [c[0] for c in configs])
        payload = {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **expected_meta,
            "prompt_txt": str(prompt_txt),
            "prompt_ids_file": str(prompt_ids_file),
            "summary": summary,
            "runs": all_runs,
        }
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(out_path)
        return summary

    # Round 0 = prime, Rounds 1..repeats = warm interleaved (reverse order on odd rounds)
    r_start = args.round_start
    r_end = args.repeats if args.round_end < 0 else args.round_end
    for rnd in range(r_start, r_end + 1):
        order = configs if (rnd % 2 == 0) else list(reversed(configs))
        tag = "prime" if rnd == 0 else f"warm{rnd}"
        for cfg_name, eng, cmd, cenv in order:
            key = (tag, cfg_name)
            if key in seen_keys:
                print(f"[resume] Skipping already-completed trial ({tag}, {cfg_name})", flush=True)
                continue
            # Evict ONLY the inactive engine's 19 GB model file so two 19 GB models don't cross-pollute a 15 GiB host!
            other_globs = llama_globs if eng == "blood" else blood_globs
            r = run_case_exact(
                f"sustained/{args.prompt_tokens}p_{args.max_tokens}g/{tag}/{cfg_name}",
                eng, cmd, env=cenv, evict_globs=other_globs,
            )
            if not r["ok"]:
                save_checkpoint()
                return 1
            r["round"] = tag
            r["config"] = cfg_name
            r["early_eos"] = r.get("decode_toks", 0) < args.max_tokens
            all_runs.append(r)
            seen_keys.add(key)
            save_checkpoint()

    summary = save_checkpoint()
    print(f"\n=== SUSTAINED H2H SUMMARY ({args.prompt_tokens}p + {args.max_tokens}g, ctx={ctx}, threads={args.threads}) ===", flush=True)
    for cfg_name, s in summary.items():
        if s["has_warm_trials"]:
            print(
                f"  {cfg_name:18s}: gen={s['actual_gen_tokens']} eos={s['early_eos_any']} warm={s['warm_trials']} | "
                f"TTFT={s['median_warm_ttft_ms']:8.1f} ms | pp={s['median_warm_prefill_tps']:5.2f} t/s | "
                f"tg={s['median_warm_decode_tps']:5.2f} t/s | wall={s['median_warm_wall_ms']/1000:6.2f}s | "
                f"maxRSS={s['max_peak_rss_mib']:7.1f} MiB ({s['max_peak_rss_bytes']:,} B) | "
                f"Swap={s['max_swap_mib']:5.1f} MiB | physRead={s['median_warm_proc_read_gb']:5.2f} GB",
                flush=True,
            )
        else:
            p_wall = (s["prime_wall_ms"] / 1000.0) if s["prime_wall_ms"] is not None else -1.0
            print(
                f"  {cfg_name:18s}: gen={s['actual_gen_tokens']} eos={s['early_eos_any']} warm=0 (PRIME ONLY, prime_wall={p_wall:.2f}s) | "
                f"maxRSS={s['max_peak_rss_mib']:7.1f} MiB ({s['max_peak_rss_bytes']:,} B) | Swap={s['max_swap_mib']:5.1f} MiB",
                flush=True,
            )
    print(f"\nSaved sustained H2H JSON to {args.out_json}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Option A controlled benchmark & verification suite")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p: argparse.ArgumentParser):
        p.add_argument("--blood-bin", default=BLOOD_BIN)
        p.add_argument("--blood-model", default=BLOOD_MODEL)
        p.add_argument("--threads", type=int, default=4)
        p.add_argument("--prefill-batch", type=int, default=128)
        p.add_argument("--out-json", required=True)

    p_log = sub.add_parser("logits")
    add_common(p_log)
    p_log.add_argument("--token-ids-file", default="/home/antigravity/eval_data/prompt_128.txt.ids")
    p_log.add_argument("--cache-mb", type=int, default=2560)
    p_log.add_argument("--max-tokens", type=int, default=4)
    p_log.add_argument("--work-dir", default="/home/antigravity/eval_data/logits_ablation")
    p_log.set_defaults(func=cmd_logits)

    p_ab = sub.add_parser("ablation")
    add_common(p_ab)
    p_ab.add_argument("--token-ids-file", default="/home/antigravity/eval_data/prompt_128.txt.ids")
    p_ab.add_argument("--expert-io", default="lru")
    p_ab.add_argument("--cache-mb", type=int, default=2560)
    p_ab.add_argument("--max-tokens", type=int, default=16)
    p_ab.add_argument("--rounds", type=int, default=2)
    p_ab.add_argument("--modes", default="base,4row,overlap,both")
    p_ab.add_argument("--profile-modes", default="base,both")
    p_ab.add_argument("--skip-prime", action="store_true")
    p_ab.set_defaults(func=cmd_ablation)

    p_sw = sub.add_parser("cache-sweep")
    add_common(p_sw)
    p_sw.add_argument("--token-ids-file", default="/home/antigravity/eval_data/prompt_128.txt.ids")
    p_sw.add_argument("--budgets-mb", default="8192,8704,9216,10240")
    p_sw.add_argument("--prefill-mode", default="both")
    p_sw.add_argument("--max-tokens", type=int, default=32)
    p_sw.add_argument("--warm-repeats", type=int, default=2)
    p_sw.set_defaults(func=cmd_cache_sweep)

    p_sus = sub.add_parser("sustained")
    add_common(p_sus)
    p_sus.add_argument("--llama-completion", default=LLAMA_COMPLETION)
    p_sus.add_argument("--llama-tokenize", default=LLAMA_TOKENIZE)
    p_sus.add_argument("--llama-gguf", default=LLAMA_GGUF)
    p_sus.add_argument("--prompt-dir", default="/home/antigravity/eval_data/sustained_prompts")
    p_sus.add_argument("--prompt-tokens", type=int, required=True)
    p_sus.add_argument("--max-tokens", type=int, required=True)
    p_sus.add_argument("--ctx", type=int, default=1536)
    p_sus.add_argument("--blood-12g-mb", type=int, default=8192)
    p_sus.add_argument("--prefill-mode", default="both")
    p_sus.add_argument("--engines", default="llama,blood_12g,blood_2.5g")
    p_sus.add_argument("--repeats", type=int, default=2)
    p_sus.add_argument("--round-start", type=int, default=0)
    p_sus.add_argument("--round-end", type=int, default=-1)
    p_sus.add_argument("--resume", action="store_true")
    p_sus.set_defaults(func=cmd_sustained)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
