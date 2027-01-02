"""Capture comparable CLI measurements for the matched Mac suite only."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import median

from bench_head_to_head import parse_blood_output, parse_llama_completion_output

LIMIT = 12_000_000_000
MARKER = b"--- Generation ---\n"


def swapouts():
    """Host-wide cumulative pages. Unavailable counters never imply zero swap."""
    if sys.platform != "darwin":
        return None
    try:
        raw = subprocess.check_output(["/usr/bin/vm_stat"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    match = re.search(r"^Swapouts:\s*([0-9]+)", raw, re.M)
    return int(match[1]) if match else None


def measure(cmd, llama):
    # Run directly: wait4 returns this process's high-water mark, excluding
    # prior children, the Python runner and the separate profiling commands.
    before = swapouts()
    output = bytearray()
    first = None
    with tempfile.TemporaryFile() as err:
        start = time.monotonic_ns()
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, bufsize=0) as child:
            while True:
                block = child.stdout.read(65536)
                if not block:
                    break
                output.extend(block)
                if first is None:
                    # no-display-prompt + simple-io for llama-completion.
                    if llama or output.partition(MARKER)[2]:
                        first = (time.monotonic_ns() - start) / 1e6
            _, status, usage = os.wait4(child.pid, 0)
            elapsed = (time.monotonic_ns() - start) / 1e6
            child.returncode = os.waitstatus_to_exitcode(status)
        err.seek(0)
        stderr = err.read().decode(errors="replace")
    after = swapouts()
    return {
        "exit_code": child.returncode, "wall_ms": elapsed, "first_output_ms": first,
        "peak_rss_bytes": usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
        "host_swapout_pages": after - before if None not in (before, after) and after >= before else None,
        "stdout": output.decode(errors="replace"), "stderr": stderr,
    }


def validate(row):
    """Reject shortened trials even if the engine exited successfully."""
    if row["exit_code"]:
        raise ValueError(f"process exited with {row['exit_code']}")
    stdout, stderr = row["stdout"], row["stderr"]
    if row["config"] == "llama_cpu":
        if " [end of text]\n" in stdout:
            raise ValueError("llama-completion emitted EOS")
        metrics = parse_llama_completion_output(stdout, stderr)
    else:
        metrics = parse_blood_output(stdout)
        if row["cache_mib"] and metrics.get("lru_budget_mib") != row["cache_mib"]:
            raise ValueError("missing or incorrect ClassLRU capacity")
        if not row["cache_mib"] and metrics.get("expert_io_mode") != "mmap":
            raise ValueError("expected mmap mode")
    for key, expected in [("prefill_toks", row["prompt_tokens"]),
                          ("decode_toks", row["max_tokens"]),
                          ("decode_post_first_toks", row["max_tokens"] - 1)]:
        if metrics.get(key) != expected:
            raise ValueError(f"{key} expected {expected}, got {metrics.get(key)}")
    for key in ("peak_rss_bytes", "first_output_ms", "wall_ms"):
        if not row.get(key) or row[key] <= 0:
            raise ValueError(f"invalid {key}")
    for key in ("prefill_ms", "decode_ms"):
        if metrics.get(key, 0) <= 0:
            raise ValueError(f"missing or invalid {key}")
    row["prefill_tps"] = 1000 * metrics["prefill_toks"] / metrics["prefill_ms"]
    row["decode_tps"] = 1000 * metrics["decode_post_first_toks"] / metrics["decode_ms"]
    row["rss_within_12gb"] = row["peak_rss_bytes"] <= LIMIT


def summary(rows, repeats):
    """Pair trials with the same workload and round. Include primes only in resource peaks."""
    groups = {}
    for row in rows:
        key = (row["shape_index"], row["config"])
        trials = groups.setdefault(key, {})
        if row["round"] in trials or row.get("error"):
            raise ValueError(f"duplicate or invalid trial for {key}")
        trials[row["round"]] = row
    if repeats < 1 or not groups:
        raise ValueError("expected at least one measured round")
    for (idx, config), trials in groups.items():
        if set(trials) != set(range(repeats + 1)):
            raise ValueError(f"incomplete rounds for {idx} {config}")
        prime = trials[0]
        ref = groups.get((idx, "llama_cpu"))
        for trial in trials.values():
            for k in ("ids_sha256", "prompt_tokens", "max_tokens", "ctx", "threads"):
                if trial[k] != prime[k] or (ref and trial[k] != ref[0][k]):
                    raise ValueError(f"mismatched {k} for {idx} {config}")
            if trial["command"] != prime["command"]:
                raise ValueError(f"changed command for {idx} {config}")
    lines = [
        "\n## Matched CLI results\n",
        "Medians exclude priming. Peak RSS and system-wide swapouts include priming. "
        "First output runs from process launch to the first generated stdout byte, including load and buffering. "
        "Paired speedup is the median of llama.cpp wall time divided by Blood wall time within each round.\n",
        "| p+g | Config | n | First output (s) | Prefill t/s | Decode t/s | Wall (s) | Paired wall | Max RSS (B) | ≤12 GB | Host swapout pages |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for (idx, config), trials in groups.items():
        prime = trials[0]
        ref = groups.get((idx, "llama_cpu"))
        rounds = range(1, repeats + 1)
        def med(key):
            return median(trials[i][key] for i in rounds)
        rss = max(r["peak_rss_bytes"] for r in trials.values())
        pages = [r["host_swapout_pages"] for r in trials.values()]
        paired = "—"
        if ref and config != "llama_cpu":
            ratios = [ref[i]["wall_ms"] / trials[i]["wall_ms"] for i in rounds]
            paired = f"{median(ratios):.3f}× ({sum(r > 1 for r in ratios)}/{repeats} wins)"
        lines.append(
            f"| {prime['prompt_tokens']}+{prime['max_tokens']} | {config} | {repeats} | "
            f"{med('first_output_ms')/1000:.3f} | {med('prefill_tps'):.2f} | {med('decode_tps'):.2f} | "
            f"{med('wall_ms')/1000:.3f} | {paired} | {rss:,} | {'yes' if rss <= LIMIT else 'no'} | "
            f"{'unknown' if None in pages else sum(pages)} |"
        )
    return "\n".join(lines) + "\n"


def main():
    report = Path(sys.argv[1])
    data = report.with_suffix(".jsonl")
    if sys.argv[2] == "summary":
        with data.open() as src:
            result = summary([json.loads(line) for line in src], int(sys.argv[3]))
        with report.open("a") as out:
            out.write(result)
        print(result)
        return
    idx, config, rnd, ids, count, ctx, cache, *cmd = sys.argv[2:]
    payload = Path(ids).read_bytes()
    row = dict(shape_index=int(idx), config=config, round=int(rnd), command=cmd,
               threads=int(os.environ["BLOOD_THREADS"]), ids_sha256=hashlib.sha256(payload).hexdigest(),
               prompt_tokens=len(payload.strip().split(b",")), max_tokens=int(count),
               ctx=int(ctx), cache_mib=int(cache))
    title = f"{row['prompt_tokens']}p+{count}g {config} round {rnd}"
    print(f"Running {title}", flush=True)
    row.update(measure(cmd, config == "llama_cpu"))
    try:
        validate(row)
    except ValueError as exc:
        row["error"] = str(exc)
    with data.open("a") as out:
        print(json.dumps(row), file=out)
    with report.open("a") as out:
        print(f"\n### {title}\n\nWall {row['wall_ms'] / 1000:.3f} s, peak RSS {row['peak_rss_bytes']:,} B\n", file=out)
        print("```text", row["stdout"], row["stderr"], "```", sep="\n", file=out)
    if "error" in row:
        raise SystemExit(f"{title} failed validation, {row['error']}. See {data}")


if __name__ == "__main__":
    main()
