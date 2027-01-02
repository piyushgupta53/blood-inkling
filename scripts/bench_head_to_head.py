#!/usr/bin/env python3
"""Head-to-head CPU-only benchmark harness for Blood-Inkling vs mainline llama.cpp.

Measures end-to-end completion time, cold/warm TTFT, prefill throughput, decode
throughput, peak RSS (ru_maxrss & VmHWM), swap (VmSwap), major page faults,
and physical disk reads (/proc/<pid>/io read_bytes, rchar, ru_inblock) on
identical hardware, thread counts, prompts, context lengths, and pass counts.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any


def verify_blood_threads(blood_bin: str, env: dict[str, str], expected_threads: int) -> int:
    """Invoke `<blood_bin> info` under `env` and assert effective PoolTasks width matches `expected_threads`."""
    proc = subprocess.run(
        [blood_bin, "info"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    m = re.search(r"Host Threads\s*:\s*(\d+)\s+worker threads", proc.stdout)
    if not m:
        raise RuntimeError(f"Could not parse Host Threads from `{blood_bin} info`:\n{proc.stdout}")
    actual = int(m.group(1))
    if actual != expected_threads:
        raise RuntimeError(
            f"Thread count mismatch: requested BLOOD_THREADS={expected_threads}, "
            f"but `{blood_bin} info` reported {actual} worker threads"
        )
    print(f"[verify] Blood PoolTasks verified: {actual} worker threads (BLOOD_THREADS={env.get('BLOOD_THREADS')})", flush=True)
    return actual


def evict_page_cache(paths: list[str]) -> int:
    """Advise the Linux kernel to drop cached pages for the given files (no root needed)."""
    total = 0
    for pattern in paths:
        for path in glob.glob(pattern):
            if not os.path.isfile(path):
                continue
            try:
                sz = os.path.getsize(path)
                fd = os.open(path, os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, sz, os.POSIX_FADV_DONTNEED)
                    total += sz
                finally:
                    os.close(fd)
            except OSError as exc:
                print(f"[warn] posix_fadvise failed on {path}: {exc}", file=sys.stderr)
    return total


def read_proc_status(pid: int) -> tuple[int, int, int]:
    """Return (VmHWM_kib, VmRSS_kib, VmSwap_kib) or (0, 0, 0) if exited."""
    hwm = rss = swap = 0
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    hwm = int(line.split()[1])
                elif line.startswith("VmRSS:"):
                    rss = int(line.split()[1])
                elif line.startswith("VmSwap:"):
                    swap = int(line.split()[1])
    except OSError:
        pass
    return hwm, rss, swap


def read_proc_io(pid: int) -> tuple[int, int]:
    """Return (rchar_bytes, read_bytes) or (0, 0) if exited."""
    rchar = read_bytes = 0
    try:
        with open(f"/proc/{pid}/io", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("rchar:"):
                    rchar = int(line.split()[1])
                elif line.startswith("read_bytes:"):
                    read_bytes = int(line.split()[1])
    except OSError:
        pass
    return rchar, read_bytes


def run_monitored(
    cmd: list[str],
    env: dict[str, str] | None = None,
    cwd: str | None = None,
    poll_interval: float = 0.02,
) -> dict[str, Any]:
    """Launch cmd directly, monitor /proc status+io, and collect exact os.wait4 rusage."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        env=env,
    )
    pid = proc.pid

    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []

    def _drain(stream, bucket):
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            bucket.append(chunk)

    t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_chunks), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_chunks), daemon=True)
    t_out.start()
    t_err.start()

    max_hwm_kib = 0
    max_rss_kib = 0
    max_swap_kib = 0
    max_rchar = 0
    max_read_bytes = 0

    stop_poll = threading.Event()

    def _poller():
        nonlocal max_hwm_kib, max_rss_kib, max_swap_kib, max_rchar, max_read_bytes
        while not stop_poll.is_set():
            hwm, rss, swap = read_proc_status(pid)
            if hwm > max_hwm_kib:
                max_hwm_kib = hwm
            if rss > max_rss_kib:
                max_rss_kib = rss
            if swap > max_swap_kib:
                max_swap_kib = swap
            rchar, rbytes = read_proc_io(pid)
            if rchar > max_rchar:
                max_rchar = rchar
            if rbytes > max_read_bytes:
                max_read_bytes = rbytes
            stop_poll.wait(poll_interval)

    t_poll = threading.Thread(target=_poller, daemon=True)
    t_poll.start()

    _, status, rusage = os.wait4(pid, 0)
    wall_s = time.perf_counter() - t0
    stop_poll.set()
    t_poll.join(timeout=1.0)
    t_out.join(timeout=5.0)
    t_err.join(timeout=5.0)

    # Set proc.returncode so Popen.__del__ doesn't warn
    if os.WIFEXITED(status):
        rc = os.WEXITSTATUS(status)
    elif os.WIFSIGNALED(status):
        rc = -os.WTERMSIG(status)
    else:
        rc = 1
    proc.returncode = rc

    stdout = b"".join(stdout_chunks).decode("utf-8", errors="replace")
    stderr = b"".join(stderr_chunks).decode("utf-8", errors="replace")

    return {
        "cmd": cmd,
        "returncode": rc,
        "wall_ms": wall_s * 1000.0,
        "ru_maxrss_mib": rusage.ru_maxrss / 1024.0,
        "vm_hwm_mib": max_hwm_kib / 1024.0,
        "vm_rss_peak_mib": max_rss_kib / 1024.0,
        "vm_swap_peak_mib": max_swap_kib / 1024.0,
        "ru_majflt": rusage.ru_majflt,
        "ru_minflt": rusage.ru_minflt,
        "ru_inblock_bytes": rusage.ru_inblock * 512,
        "proc_read_bytes": max_read_bytes,
        "proc_rchar_bytes": max_rchar,
        "user_s": rusage.ru_utime,
        "sys_s": rusage.ru_stime,
        "stdout": stdout,
        "stderr": stderr,
    }


def parse_blood_output(stdout: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    m = re.search(
        r"\[Timing\]\s+load=([\d.]+)\s+ms\s+\|\s+tok_load=([\d.]+)\s+ms\s+\|\s+tokenize=([\d.]+)\s+ms\s+\|\s+prefill=(\d+)\s+tok\s+\(([\d.]+)\s+ms,\s+([\d.]+)\s+tok/s\)",
        stdout,
    )
    if m:
        out["load_ms"] = float(m.group(1))
        out["tok_load_ms"] = float(m.group(2))
        out["tokenize_ms"] = float(m.group(3))
        out["prefill_toks"] = int(m.group(4))
        out["prefill_ms"] = float(m.group(5))
        out["prefill_tps"] = float(m.group(6))

    m = re.search(
        r"\[TTFT\]\s+warm_ttft=([\d.]+)\s+ms\s+\|\s+cold_ttft=([\d.]+)\s+ms\s+\|\s+decode=(\d+)\s+tok\s+\((\d+)\s+post-first\s+in\s+([\d.]+)\s+ms\s+->\s+([\d.]+)\s+ms/tok,\s+([\d.]+)\s+tok/s\)",
        stdout,
    )
    if m:
        out["warm_ttft_ms"] = float(m.group(1))
        out["cold_ttft_ms"] = float(m.group(2))
        out["decode_toks"] = int(m.group(3))
        out["decode_post_first_toks"] = int(m.group(4))
        out["decode_ms"] = float(m.group(5))
        out["itl_ms"] = float(m.group(6))
        out["decode_tps"] = float(m.group(7))

    m = re.search(
        r"\[SSD-LRU\]\s+peak=([\d.]+)/(\d+)\s+MiB\s+\|\s+hits=(\d+)/(\d+)\s+\(([\d.]+)%\)\s+\|\s+disk read=([\d.]+)\s+GB",
        stdout,
    )
    if m:
        out["lru_peak_mib"] = float(m.group(1))
        out["lru_budget_mib"] = int(m.group(2))
        out["lru_hits"] = int(m.group(3))
        out["lru_total"] = int(m.group(4))
        out["lru_hit_pct"] = float(m.group(5))
        out["lru_disk_read_gb"] = float(m.group(6))

    prof: dict[str, dict[str, float]] = {}
    prefill_prof: dict[str, dict[str, float]] = {}
    decode_prof: dict[str, dict[str, float]] = {}
    section = ""
    for line in stdout.splitlines():
        if line.startswith("[Prefill Profile]"):
            section = "prefill"
            m_re = re.search(
                r"batches=(\d+)\s+\|\s+distinct_experts=(\d+)\s+\|\s+routes=(\d+)\s+\|\s+reuse=([\d.]+)x",
                line,
            )
            if m_re:
                out["prefill_batches"] = int(m_re.group(1))
                out["prefill_distinct_experts"] = int(m_re.group(2))
                out["prefill_total_routes"] = int(m_re.group(3))
                out["prefill_expert_reuse"] = float(m_re.group(4))
            continue
        if line.startswith("[Decode Profile]") or line.startswith("[Profile]"):
            section = "decode"
            continue
        if line.startswith("[") and not line.startswith(" "):
            section = ""
        pm = re.match(r"^\s+([A-Za-z0-9 ()/+_-]+?)\s+:\s+([\d.]+)\s+ms\s+\(([\d.]+)%\)", line)
        if pm:
            entry = {"ms": float(pm.group(2)), "pct": float(pm.group(3))}
            k = pm.group(1).strip()
            if section == "prefill":
                prefill_prof[k] = entry
            elif section == "decode":
                decode_prof[k] = entry
                prof[k] = entry
            else:
                prof[k] = entry
    if prefill_prof:
        out["prefill_profile"] = prefill_prof
    if decode_prof:
        out["decode_profile"] = decode_prof
    if prof:
        out["profile"] = prof

    m_pf_lru = re.search(
        r"\[Prefill LRU\]\s+hits=(\d+)/(\d+)\s+\(([\d.]+)%\)\s+\|\s+disk read=([\d.]+)\s+GB",
        stdout,
    )
    if m_pf_lru:
        out["prefill_lru_hits"] = int(m_pf_lru.group(1))
        out["prefill_lru_total"] = int(m_pf_lru.group(2))
        out["prefill_lru_hit_pct"] = float(m_pf_lru.group(3))
        out["prefill_lru_disk_read_gb"] = float(m_pf_lru.group(4))

    m_dec_lru = re.search(
        r"\[Decode LRU\]\s+hits=(\d+)/(\d+)\s+\(([\d.]+)%\)\s+\|\s+disk read=([\d.]+)\s+GB",
        stdout,
    )
    if m_dec_lru:
        out["decode_lru_hits"] = int(m_dec_lru.group(1))
        out["decode_lru_total"] = int(m_dec_lru.group(2))
        out["decode_lru_hit_pct"] = float(m_dec_lru.group(3))
        out["decode_lru_disk_read_gb"] = float(m_dec_lru.group(4))

    m_io = re.search(r"\[Expert-IO\]\s+mode=(\S+)", stdout)
    if m_io:
        out["expert_io_mode"] = m_io.group(1)

    m_gen = re.search(r"--- Generation ---\n(.*?)\n--- End Generation ---", stdout, flags=re.DOTALL)
    if not m_gen:
        m_gen = re.search(r"--- Generation ---\n(.*?)\n\[Timing\]", stdout, flags=re.DOTALL)
    if m_gen:
        out["generated_text"] = m_gen.group(1)

    return out


def parse_llama_completion_output(stdout: str, stderr: str) -> dict[str, Any]:
    blob = stderr + "\n" + stdout
    out: dict[str, Any] = {}
    m = re.search(r"load time\s*=\s*([\d.]+)\s*ms", blob)
    if m:
        out["load_ms"] = float(m.group(1))
    m = re.search(r"sample time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs", blob)
    if m:
        out["sample_ms"] = float(m.group(1))
        out["sample_runs"] = int(m.group(2))
    m = re.search(
        r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?\(\s*([\d.]+)\s*ms per token,\s*([\d.]+)\s*tokens per second\)",
        blob,
    )
    if m:
        out["prefill_ms"] = float(m.group(1))
        out["prefill_toks"] = int(m.group(2))
        out["prefill_ms_per_tok"] = float(m.group(3))
        out["prefill_tps"] = float(m.group(4))
    m = re.search(
        r"(?<!prompt )eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs.*?\(\s*([\d.]+)\s*ms per token,\s*([\d.]+)\s*tokens per second\)",
        blob,
    )
    if m:
        out["decode_ms"] = float(m.group(1))
        out["decode_post_first_toks"] = int(m.group(2))
        out["decode_toks"] = int(m.group(2)) + 1
        out["itl_ms"] = float(m.group(3))
        out["decode_tps"] = float(m.group(4))
    m = re.search(r"total time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens", blob)
    if m:
        out["llama_total_ms"] = float(m.group(1))
        out["llama_total_toks"] = int(m.group(2))

    # Recent builds report overall sampling plus an overlapping sampler-chain timer.
    # The latter can count prompt tokens. Never add the two timings together.
    sampling = re.search(r"\bsampling time\s*=\s*([\d.]+)\s*ms", stderr)
    if sampling and out.get("decode_toks"):
        out["sample_ms"] = float(sampling.group(1))
        out["sample_runs"] = out["decode_toks"]
    # Legacy estimate only. Sampling cost can vary by token. The matched Mac
    # runner independently observes the first generated byte for both engines.
    # Note: llama.cpp common_perf_print's `load time` overlaps prompt eval, so exact
    # cold_ttft_ms is computed from wall_ms - decode_ms in run_benchmark_case.
    sample_per_tok = (
        out["sample_ms"] / max(1, out["sample_runs"])
        if "sample_ms" in out and "sample_runs" in out
        else 0.0
    )
    if "prefill_ms" in out:
        out["warm_ttft_ms"] = out["prefill_ms"] + sample_per_tok
    return out


def run_benchmark_case(
    name: str,
    engine: str,
    cmd: list[str],
    evict_globs: list[str] | None = None,
    env: dict[str, str] | None = None,
    cwd: str | None = None,
) -> dict[str, Any]:
    evicted = 0
    if evict_globs:
        evicted = evict_page_cache(evict_globs)
        time.sleep(0.2)
    print(f"\n>>> Running [{name}] (evicted={evicted / 1e9:.2f} GB) ...", flush=True)
    res = run_monitored(cmd, env=env, cwd=cwd)
    parsed = (
        parse_blood_output(res["stdout"])
        if engine == "blood"
        else parse_llama_completion_output(res["stdout"], res["stderr"])
    )
    if engine == "llama" and "decode_ms" in parsed:
        parsed["cold_ttft_ms"] = max(0.0, res["wall_ms"] - parsed["decode_ms"])
    required_keys = ("prefill_tps", "decode_tps", "warm_ttft_ms", "cold_ttft_ms")
    missing_keys = [k for k in required_keys if k not in parsed]
    ok = (res["returncode"] == 0) and (len(missing_keys) == 0)
    summary = {
        "name": name,
        "engine": engine,
        "ok": ok,
        "returncode": res["returncode"],
        "evicted_gb": evicted / 1e9,
        "wall_ms": res["wall_ms"],
        "ru_maxrss_mib": res["ru_maxrss_mib"],
        "vm_hwm_mib": res["vm_hwm_mib"],
        "vm_swap_peak_mib": res["vm_swap_peak_mib"],
        "ru_majflt": res["ru_majflt"],
        "ru_inblock_gb": res["ru_inblock_bytes"] / 1e9,
        "proc_read_gb": res["proc_read_bytes"] / 1e9,
        "proc_rchar_gb": res["proc_rchar_bytes"] / 1e9,
        "user_s": res["user_s"],
        "sys_s": res["sys_s"],
        **parsed,
    }
    print(
        f"    rc={summary['returncode']} | wall={summary['wall_ms']/1000:.2f}s | "
        f"cold_ttft={summary.get('cold_ttft_ms', -1):.1f}ms | warm_ttft={summary.get('warm_ttft_ms', -1):.1f}ms | "
        f"pp={summary.get('prefill_tps', -1):.2f} t/s | tg={summary.get('decode_tps', -1):.2f} t/s | "
        f"RSS={summary['ru_maxrss_mib']:.0f} MiB | Swap={summary['vm_swap_peak_mib']:.0f} MiB | "
        f"DiskRead={summary['proc_read_gb']:.2f} GB (inblk={summary['ru_inblock_gb']:.2f} GB, majflt={summary['ru_majflt']})",
        flush=True,
    )
    if not ok:
        if summary["returncode"] != 0:
            print(f"    ERROR: [{name}] exited with code {summary['returncode']}", file=sys.stderr, flush=True)
        if missing_keys:
            print(f"    ERROR: [{name}] missing parsed metrics: {missing_keys}", file=sys.stderr, flush=True)
        if res["stderr"]:
            print("    STDERR tail:", res["stderr"][-800:], file=sys.stderr, flush=True)
    summary["stdout_tail"] = res["stdout"][-1200:]
    summary["stderr_tail"] = res["stderr"][-1200:]
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Head-to-head Blood-Inkling vs llama.cpp CPU benchmark")
    ap.add_argument("--blood-bin", default="/home/antigravity/blood-inkling/target/inkling")
    ap.add_argument("--blood-model", default="/home/antigravity/models/Inkling-2-Mini")
    ap.add_argument("--llama-completion", default="/home/antigravity/llama.cpp/build/bin/llama-completion")
    ap.add_argument("--llama-gguf", default="/home/antigravity/models/gguf/Inkling-2-Mini-NVFP4.gguf")
    ap.add_argument("--prompt-file", required=True, help="Raw prompt text file (identical across engines)")
    ap.add_argument("--token-ids-file", default="", help="Optional exact token IDs file for Blood")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--out-json", required=True)
    ap.add_argument(
        "--suite",
        choices=["all", "unrestricted", "constrained", "profile"],
        default="all",
    )
    ap.add_argument("--filter", default="", help="Optional substring filter on case names")
    args = ap.parse_args()

    prompt_text = Path(args.prompt_file).read_text(encoding="utf-8")
    blood_globs = [f"{args.blood_model}/*.safetensors"]
    llama_globs = [args.llama_gguf]
    blood_env = os.environ.copy()
    blood_env.pop("BLOOD_NUM_THREADS", None)
    blood_env["BLOOD_THREADS"] = str(args.threads)
    verify_blood_threads(args.blood_bin, blood_env, args.threads)

    results: list[dict[str, Any]] = []

    def maybe_run(name: str, engine: str, cmd: list[str], evict_globs: list[str] | None = None, env: dict[str, str] | None = None):
        if args.filter and args.filter not in name:
            return
        results.append(run_benchmark_case(name, engine, cmd, evict_globs=evict_globs, env=env))

    def blood_cmd(extra: list[str]) -> list[str]:
        base = [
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
            "--cache-policy",
            "class-lru",
        ]
        if args.token_ids_file:
            base += ["--token-ids-file", args.token_ids_file]
        else:
            base += ["--raw-prompt", "--prompt", prompt_text]
        return base + extra

    def llama_cmd(extra: list[str]) -> list[str]:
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
        ] + extra

    if args.suite in ("all", "unrestricted"):
        # A. Unrestricted-memory regime (subject to 15 GiB VM RAM host limit)
        # 1. llama.cpp NVFP4 GGUF (cold OS cache, then warm OS cache)
        maybe_run("unrestricted/llama.cpp-NVFP4 (cold)", "llama", llama_cmd([]), evict_globs=llama_globs)
        maybe_run("unrestricted/llama.cpp-NVFP4 (warm)", "llama", llama_cmd([]), evict_globs=None)
        # 2. Blood Config A: Q8 dense + Q8 LM head + FP32 controllers + Q8 KV (high-RAM budget: 10240 MiB)
        cfg_a = ["--dense", "q8", "--lm-head", "q8", "--gate-quant", "f32", "--kv", "q8", "--expert-cache-mb", "10240"]
        maybe_run("unrestricted/Blood-ConfigA-Q8-FP32ctrl-10GiB (cold)", "blood", blood_cmd(cfg_a), evict_globs=blood_globs, env=blood_env)
        maybe_run("unrestricted/Blood-ConfigA-Q8-FP32ctrl-10GiB (warm)", "blood", blood_cmd(cfg_a), evict_globs=None, env=blood_env)
        # 3. Blood Config B: Current production Q4 + Q4 LM head + Q8 controllers + Q4 KV (high-RAM budget: 10240 MiB)
        cfg_b = ["--dense", "q4", "--lm-head", "q4", "--gate-quant", "q8", "--kv", "q4", "--expert-cache-mb", "10240"]
        maybe_run("unrestricted/Blood-ConfigB-Q4-10GiB (cold)", "blood", blood_cmd(cfg_b), evict_globs=blood_globs, env=blood_env)
        maybe_run("unrestricted/Blood-ConfigB-Q4-10GiB (warm)", "blood", blood_cmd(cfg_b), evict_globs=None, env=blood_env)

    if args.suite in ("all", "constrained"):
        # B. Memory-constrained regime (2.5 GiB = 2560 MiB ClassLRU!)
        cfg_a_25 = ["--dense", "q8", "--lm-head", "q8", "--gate-quant", "f32", "--kv", "q8", "--expert-cache-mb", "2560"]
        maybe_run("constrained/Blood-ConfigA-Q8-FP32ctrl-2.5GiB-ClassLRU (cold)", "blood", blood_cmd(cfg_a_25), evict_globs=blood_globs, env=blood_env)
        maybe_run("constrained/Blood-ConfigA-Q8-FP32ctrl-2.5GiB-ClassLRU (warm)", "blood", blood_cmd(cfg_a_25), evict_globs=None, env=blood_env)
        cfg_b_25 = ["--dense", "q4", "--lm-head", "q4", "--gate-quant", "q8", "--kv", "q4", "--expert-cache-mb", "2560"]
        maybe_run("constrained/Blood-ConfigB-Q4-2.5GiB-ClassLRU (cold)", "blood", blood_cmd(cfg_b_25), evict_globs=blood_globs, env=blood_env)
        maybe_run("constrained/Blood-ConfigB-Q4-2.5GiB-ClassLRU (warm)", "blood", blood_cmd(cfg_b_25), evict_globs=None, env=blood_env)

    if args.suite in ("all", "profile"):
        # C. Per-component decode latency profiles (real 26.4B checkpoint!)
        for label, extra in [
            ("profile/Blood-ConfigA-Q8-FP32ctrl-2.5GiB-ClassLRU (cold)", ["--dense", "q8", "--lm-head", "q8", "--gate-quant", "f32", "--kv", "q8", "--expert-cache-mb", "2560", "--profile"]),
            ("profile/Blood-ConfigA-Q8-FP32ctrl-10GiB-ClassLRU (warm)", ["--dense", "q8", "--lm-head", "q8", "--gate-quant", "f32", "--kv", "q8", "--expert-cache-mb", "10240", "--profile"]),
            ("profile/Blood-ConfigB-Q4-2.5GiB-ClassLRU (cold)", ["--dense", "q4", "--lm-head", "q4", "--gate-quant", "q8", "--kv", "q4", "--expert-cache-mb", "2560", "--profile"]),
            ("profile/Blood-ConfigB-Q4-10GiB-ClassLRU (warm)", ["--dense", "q4", "--lm-head", "q4", "--gate-quant", "q8", "--kv", "q4", "--expert-cache-mb", "10240", "--profile"]),
        ]:
            ev = blood_globs if "(cold)" in label else None
            maybe_run(label, "blood", blood_cmd(extra), evict_globs=ev, env=blood_env)

    if not results:
        print("ERROR: no benchmark cases matched the requested suite/filter", file=sys.stderr)
        return 1

    failed = [r for r in results if not r.get("ok", False)]
    if failed:
        print(
            f"\nERROR: {len(failed)}/{len(results)} benchmark case(s) failed; refusing to write {args.out_json}:",
            file=sys.stderr,
        )
        for r in failed:
            print(f"  - {r['name']} (rc={r['returncode']})", file=sys.stderr)
        return 1

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {len(results)} verified benchmark results to {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
