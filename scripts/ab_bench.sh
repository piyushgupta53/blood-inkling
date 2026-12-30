#!/usr/bin/env bash
# Interleaved A/B benchmark harness: runs BASE and CAND alternately on the exact same machine
# and prints paired medians, ranges, and exact speedup ratios (never compares across sessions!).
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 <base_bin> <cand_bin> <bench_mode> [rounds=3]" >&2
  exit 1
fi

BASE="$1"
CAND="$2"
MODE="$3"
ROUNDS="${4:-3}"

python3 - "$BASE" "$CAND" "$MODE" "$ROUNDS" <<'PY'
import re, statistics, subprocess, sys

base_bin, cand_bin, mode, rounds = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])

def run_once(binary):
    out = subprocess.check_output([binary, "bench", mode], text=True)
    # Extract first 48-visit Decode 1-tok median ms and profile components
    m_dec = re.search(r"\[Decode 1-tok, n=\d+\]\s+median=([0-9.]+) ms \(([0-9.]+) tok/s\)", out)
    m_bw  = re.search(r"logical_weight_bw=([0-9.]+) GB/s", out)
    m_moe = re.search(r"MoE Experts:\s+([0-9.]+) ms", out)
    m_att = re.search(r"Attn Projs:\s+([0-9.]+) ms", out)
    m_lm  = re.search(r"LM Head:\s+([0-9.]+) ms", out)
    m_mg  = re.search(r"MessageGate:\s+([0-9.]+) ms", out)
    m_b8  = re.search(r"\[Coalesced B=8, n=\d+\]\s+median=([0-9.]+) ms/blk", out)
    return {
        "decode_ms": float(m_dec.group(1)) if m_dec else 0.0,
        "tps": float(m_dec.group(2)) if m_dec else 0.0,
        "bw": float(m_bw.group(1)) if m_bw else 0.0,
        "moe_ms": float(m_moe.group(1)) if m_moe else 0.0,
        "attn_ms": float(m_att.group(1)) if m_att else 0.0,
        "lm_ms": float(m_lm.group(1)) if m_lm else 0.0,
        "mg_ms": float(m_mg.group(1)) if m_mg else 0.0,
        "b8_ms": float(m_b8.group(1)) if m_b8 else 0.0,
    }

base_res, cand_res = [], []
for r in range(rounds):
    if r % 2 == 0:
        b = run_once(base_bin)
        c = run_once(cand_bin)
    else:
        c = run_once(cand_bin)
        b = run_once(base_bin)
    base_res.append(b)
    cand_res.append(c)
    print(f"  Round {r+1}/{rounds}: BASE={b['decode_ms']:.2f} ms ({b['tps']:.2f} tok/s) | CAND={c['decode_ms']:.2f} ms ({c['tps']:.2f} tok/s) | ratio={b['decode_ms']/c['decode_ms']:.3f}x", flush=True)

print(f"\n=== INTERLEAVED A/B SUMMARY ({mode}, {rounds} paired rounds) ===")
for k, label in [
    ("decode_ms", "Decode 1-tok (ms)"),
    ("moe_ms",    "  MoE Experts (ms)"),
    ("attn_ms",   "  Attn Projs  (ms)"),
    ("lm_ms",     "  LM Head     (ms)"),
    ("mg_ms",     "  MessageGate (ms)"),
    ("b8_ms",     "Coalesced B=8 (ms)"),
]:
    bv = statistics.median(x[k] for x in base_res)
    cv = statistics.median(x[k] for x in cand_res)
    if bv > 0 and cv > 0:
        print(f"  {label:<20} BASE={bv:7.2f} -> CAND={cv:7.2f}  ({bv/cv:.3f}x | {(1.0 - cv/bv)*100:+.1f}%)")
b_tps = statistics.median(x["tps"] for x in base_res)
c_tps = statistics.median(x["tps"] for x in cand_res)
b_bw  = statistics.median(x["bw"] for x in base_res)
c_bw  = statistics.median(x["bw"] for x in cand_res)
print(f"  {'Throughput (tok/s)':<20} BASE={b_tps:7.2f} -> CAND={c_tps:7.2f}  ({c_tps/b_tps:.3f}x)")
print(f"  {'Logical BW (GB/s)':<20} BASE={b_bw:7.2f} -> CAND={c_bw:7.2f}  ({c_bw/b_bw:.3f}x)")
PY
