"""Capture comparable CLI measurements for the matched Mac suite only."""

from __future__ import annotations

import hashlib
import math
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import median

from mac_checkpoint import atomic_write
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


def token_hash(payload):
    """Match fnv1a_64_u64_slice in main.blood, including leading zeroes."""
    value = 14695981039346656037
    for tok in payload.strip().split(b","):
        if not tok.isdigit() or int(tok) >= 2**64:
            raise ValueError("invalid token ID")
        for byte in int(tok).to_bytes(8, "little"):
            value = ((value ^ byte) * 1099511628211) & 0xffffffffffffffff
    return f"0x{value:016x}"


def output_window(output, reads, llama):
    """Look up byte offsets after EOF so split headers/trailers never count."""
    if llama:
        # Pinned llama-completion writes two final newlines after generation.
        start, stop = 0, len(output.removesuffix(b"\n\n"))
    else:
        marker = output.find(MARKER)
        if marker < 0:
            return None, None
        start = marker + len(MARKER)
        stop = output.rfind(b"\n--- End Generation ---")
    if stop <= start:
        return None, None
    first = next(t for size, t in reads if size > start)
    last = next(t for size, t in reads if size >= stop)
    return first, last


def measure(cmd, llama):
    # Run directly: wait4 returns this process's high-water mark, excluding
    # prior children, the Python runner and the separate profiling commands.
    before = swapouts()
    output = bytearray()
    reads = []
    with tempfile.TemporaryFile() as err:
        start = time.monotonic_ns()
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, bufsize=0) as child:
            while True:
                block = child.stdout.read(65536)
                if not block:
                    break
                output.extend(block)
                reads.append((len(output), (time.monotonic_ns() - start) / 1e6))
            _, status, usage = os.wait4(child.pid, 0)
            elapsed = (time.monotonic_ns() - start) / 1e6
            child.returncode = os.waitstatus_to_exitcode(status)
        err.seek(0)
        stderr = err.read().decode(errors="replace")
    first, last = output_window(output, reads, llama)
    if llama:
        generated = output.removesuffix(b"\n\n")
    else:
        generated = output.partition(MARKER)[2].rpartition(b"\n--- End Generation ---")[0]
    after = swapouts()
    return {
        "generated_sha256": hashlib.sha256(generated).hexdigest(),
        "exit_code": child.returncode, "wall_ms": elapsed, "first_output_ms": first, "last_output_ms": last,
        "peak_rss_bytes": usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
        "host_swapout_pages": after - before if None not in (before, after) and after >= before else None,
        "stdout": output.decode(errors="replace"), "stderr": stderr,
    }


def validate(row):
    """Reject shortened trials even if the engine exited successfully."""
    if row["exit_code"]:
        raise ValueError(f"process exited with {row['exit_code']}")
    stdout, stderr = row["stdout"], row["stderr"]
    threads, ctx, count = row["threads"], row["ctx"], row["max_tokens"]
    if row["config"] == "llama_cpu":
        if " [end of text]\n" in stdout:
            raise ValueError("llama-completion emitted EOS")
        if not re.search(rf"system_info: n_threads = {threads} \(n_threads_batch = {threads}\)", stderr):
            raise ValueError("llama.cpp worker count mismatch")
        if not re.search(rf"generate: n_ctx = {ctx}, n_batch = \d+, n_predict = {count},", stderr):
            raise ValueError("llama.cpp context or generation limit mismatch")
        if not re.search(r"\btemp = 0\.0+(?:\s|$)", stderr):
            raise ValueError("expected greedy llama.cpp sampling")
        for flag, value in [("--device", "none"), ("-ngl", "0"), ("--fit", "off")]:
            cmd = row["command"]
            if cmd.count(flag) != 1 or cmd[cmd.index(flag)+1:cmd.index(flag)+2] != [value]:
                raise ValueError(f"missing CPU baseline flag {flag} {value}")
        if re.search(r"offloaded [1-9]\d*/", stderr):
            raise ValueError("unexpected GPU offload")
        metrics = parse_llama_completion_output("", stderr)
    else:
        header, _, rest = stdout.partition(MARKER.decode())
        _, end, footer = rest.rpartition("\n--- End Generation ---")
        if not end:
            raise ValueError("missing generation boundaries")
        metrics = parse_blood_output(footer)
        low = row["config"] == "blood_2.5g_b"
        quant, gate = ("q4", "q8") if low else ("q8", "f32")
        cache = row["cache_mib"]
        storage = f"SSD-stream ClassLRU={cache} MiB" if cache else "expert-io=mmap zero-copy"
        if not re.search(rf"^Loaded model .*?, {re.escape(storage)}, kv={quant}, simd=[^,\n]+, passes=3\)$", header, re.M):
            raise ValueError("incorrect expert storage, KV or pass count")
        runtime = (f"[Runtime] threads={threads} dense={quant} lm={quant} gate={gate} "
                   f"batch={row['prefill_batch']} mode=both")
        if runtime not in header.splitlines():
            raise ValueError("incorrect Blood runtime settings")
        inputs = re.findall(r"^\[Input\]\s+tokens=(\d+) \| FNV-1a token_hash=(0x[0-9a-f]{16})$", header, re.M)
        if inputs != [(str(row["prompt_tokens"]), row["ids_fnv64"])]:
            raise ValueError("Blood consumed a different prompt")
        if cache and metrics.get("lru_budget_mib") != cache:
            raise ValueError("missing or incorrect ClassLRU capacity")
        if not cache and metrics.get("expert_io_mode") != "mmap":
            raise ValueError("expected mmap mode")
    for key, expected in [("prefill_toks", row["prompt_tokens"]),
                          ("decode_toks", row["max_tokens"]),
                          ("decode_post_first_toks", row["max_tokens"] - 1)]:
        if metrics.get(key) != expected:
            raise ValueError(f"{key} expected {expected}, got {metrics.get(key)}")
    for key in ("peak_rss_bytes", "first_output_ms", "last_output_ms", "wall_ms"):
        if not row.get(key) or not math.isfinite(row[key]) or row[key] <= 0:
            raise ValueError(f"invalid {key}")
    for key in ("prefill_ms", "decode_ms"):
        if metrics.get(key, 0) <= 0:
            raise ValueError(f"missing or invalid {key}")
    if not row["first_output_ms"] <= row["last_output_ms"] <= row["wall_ms"]:
        raise ValueError("non-monotonic output timestamps")
    duration = row["last_output_ms"] - row["first_output_ms"]
    row["stream_tps"] = 1000 * (count - 1) / duration if duration else None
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
            for k in ("ids_sha256", "ids_fnv64", "prompt_sha256", "prompt_tokens", "max_tokens", "ctx", "threads"):
                if trial[k] != prime[k] or (ref and trial[k] != ref[0][k]):
                    raise ValueError(f"mismatched {k} for {idx} {config}")
            if trial["command"] != prime["command"]:
                raise ValueError(f"changed command for {idx} {config}")
    lines = [
        "\n## Matched CLI results\n",
        "Medians exclude priming. Peak RSS and system-wide swapouts include priming. "
        "First output runs from process launch to the first generated stdout byte, including load and buffering. "
        "Stream t/s uses post-first tokens divided by the first-to-last output byte interval. "
        "Buffering affects this estimate. A single read gives no rate. Internal engine timings are diagnostic only. "
        "Text matches count byte-identical greedy completions against llama.cpp. Task accuracy needs separate evaluation. "
        "Paired speedup is the median of llama.cpp wall time divided by Blood wall time within each round.\n",
        "| p+g | Config | n | First output (s) | Stream t/s | Wall (s) | Paired wall | Text matches | Max RSS (B) | ≤12 GB | Host swapout pages |",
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
        paired = matches = "—"
        stream = ("unknown" if any(trials[i]["stream_tps"] is None for i in rounds)
                  else f"{med('stream_tps'):.2f}")
        if ref and config != "llama_cpu":
            same = sum(ref[i]["generated_sha256"] == trials[i]["generated_sha256"] for i in rounds)
            matches = f"{same}/{repeats}"
            ratios = [ref[i]["wall_ms"] / trials[i]["wall_ms"] for i in rounds]
            paired = f"{median(ratios):.3f}× ({sum(r > 1 for r in ratios)}/{repeats} wins)"
        lines.append(
            f"| {prime['prompt_tokens']}+{prime['max_tokens']} | {config} | {repeats} | "
            f"{med('first_output_ms')/1000:.3f} | {stream} | "
            f"{med('wall_ms')/1000:.3f} | {paired} | {matches} | {rss:,} | {'yes' if rss <= LIMIT else 'no'} | "
            f"{'unknown' if None in pages else sum(pages)} |"
        )
    return "\n".join(lines) + "\n"


def checkpoint_trial(data, spec, ordinal):
    """Keep a contiguous, validated prefix. Revalidate reused raw logs."""
    rows = [json.loads(line) for line in data.read_text().splitlines()]
    if ordinal < len(rows):
        row = rows[ordinal]
        if any(row.get(k) != v for k, v in spec.items()) or "error" in row:
            raise ValueError(f"checkpoint trial {ordinal} disagrees with current plan")
        validate(row)
        return row
    if ordinal != len(rows):
        raise ValueError("missing checkpoint trial")
    row = dict(spec)
    row.update(measure(spec["command"], spec["config"] == "llama_cpu"))
    try:
        validate(row)
    except ValueError as exc:
        row["error"] = str(exc)
        atomic_write(data.with_suffix(".failed.json"), json.dumps(row))
        raise
    rows.append(row)
    atomic_write(data, "".join(json.dumps(r) + "\n" for r in rows))
    return row


def main():
    report = Path(sys.argv[1])
    data = Path(os.environ["MAC_TRIAL_DATA"])
    if sys.argv[2] == "summary":
        with data.open() as src:
            rows = [json.loads(line) for line in src]
            if len(rows) != int(sys.argv[4]):
                raise ValueError("unexpected number of checkpoint trials")
            result = summary(rows, int(sys.argv[3]))
        with report.open("a") as out:
            out.write(result)
        print(result)
        return
    ordinal, idx, config, rnd, ids, prompt, count, ctx, cache, batch, *cmd = sys.argv[2:]
    payload = Path(ids).read_bytes()
    row = dict(shape_index=int(idx), config=config, round=int(rnd), command=cmd,
               threads=int(os.environ["BLOOD_THREADS"]), ids_sha256=hashlib.sha256(payload).hexdigest(),
               ids_fnv64=token_hash(payload), prefill_batch=int(batch),
               prompt_sha256=hashlib.sha256(Path(prompt).read_bytes()).hexdigest(),
               prompt_tokens=len(payload.strip().split(b",")), max_tokens=int(count),
               ctx=int(ctx), cache_mib=int(cache))
    title = f"{row['prompt_tokens']}p+{count}g {config} round {rnd}"
    print(f"Checking or running {title}", flush=True)
    row = checkpoint_trial(data, row, int(ordinal))
    with report.open("a") as out:
        print(f"\n### {title}\n\nWall {row['wall_ms'] / 1000:.3f} s, peak RSS {row['peak_rss_bytes']:,} B\n", file=out)
        print("```text", row["stdout"], row["stderr"], "```", sep="\n", file=out)


if __name__ == "__main__":
    main()
