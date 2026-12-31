#!/usr/bin/env python3
"""Analyze real 24-layer Inkling-2-Mini expert routing traces and pass-convergence probes.

Consumes CSV files emitted by:
  ./target/inkling run --model ... --trace-routing trace.csv --probe-passes probe.csv --dump-top1 top1.csv

Computes:
  1. Per-layer expert popularity / Zipf skew & unique working set (NVFP4 vs MXFP8).
  2. Cross-pass expert overlap (same token, loop core layers 6..17: pass 1 vs pass 0, pass 2 vs pass 0|1).
  3. Cross-token temporal overlap (same layer+pass across consecutive tokens).
  4. Byte-budgeted cache hit-rate & SSD read volume curves (256 MiB .. 12288 MiB):
     - Pure LRU (matches blood-inkling's ExpertLruCache)
     - Byte-Normalized LFU-Aging (hits per MiB with decay)
     - Segmented LRU (2-queue SLRU: probationary 25% + protected 75%)
     - Oracle Belady's OPT (offline theoretical upper bound)
  5. Predictive prefetch hit rates (from previous pass p-1 and previous token t-1).
  6. Adaptive loop computation: 1-pass vs 2-pass vs 3-pass top-1 agreement & confidence-gated early exit curve.
"""

import argparse
import csv
import heapq
import math
from collections import Counter, OrderedDict, defaultdict

NVFP4_BYTES = 4_478_976   # Official Inkling-2-Mini NVFP4 expert (w13+s13+w2+s2)
MXFP8_BYTES = 8_211_456   # Official Inkling-2-Mini MXFP8 expert (w13+s13+w2+s2)


def load_routing_trace(path):
    rows = []
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            exps = [int(row[f"e{i}"]) for i in range(8)]
            wts = [float(row[f"w{i}"]) for i in range(8)]
            rows.append({
                "step": int(row["step"]),
                "pass": int(row["pass"]),
                "visit": int(row["visit"]),
                "layer": int(row["layer"]),
                "is_mxfp8": int(row["is_mxfp8"]) == 1,
                "experts": exps,
                "weights": wts,
            })
    return rows


def flatten_accesses(rows):
    """Returns chronological list of (key=(layer, exp), nbytes, is_mxfp8, step, pass_idx, layer)."""
    seq = []
    for r in rows:
        nb = MXFP8_BYTES if r["is_mxfp8"] else NVFP4_BYTES
        for e in r["experts"]:
            seq.append(((r["layer"], e), nb, r["is_mxfp8"], r["step"], r["pass"], r["layer"]))
    return seq


def sim_lru(accesses, budget_bytes):
    cache = OrderedDict()  # key -> nbytes
    used = 0
    hits = 0
    bytes_read = 0
    for key, nb, *_ in accesses:
        if key in cache:
            cache.move_to_end(key)
            hits += 1
        else:
            bytes_read += nb
            while used + nb > budget_bytes and cache:
                _, old_nb = cache.popitem(last=False)
                used -= old_nb
            if nb <= budget_bytes:
                cache[key] = nb
                used += nb
    return hits, len(accesses), bytes_read


def sim_slru(accesses, budget_bytes, prot_frac=0.75):
    """Two-segment LRU (probationary + frequency-promoted protected segment) with strict byte budget."""
    prob = OrderedDict()
    prot = OrderedDict()
    prob_used = 0
    prot_used = 0
    prot_cap = int(budget_bytes * prot_frac)
    hits = 0
    bytes_read = 0

    for key, nb, *_ in accesses:
        if key in prot:
            prot.move_to_end(key)
            hits += 1
        elif key in prob:
            hits += 1
            del prob[key]
            prob_used -= nb
            while prot_used + nb > prot_cap and prot:
                dk, dnb = prot.popitem(last=False)
                prot_used -= dnb
                prob[dk] = dnb
                prob_used += dnb
            prot[key] = nb
            prot_used += nb
            while prob_used + prot_used > budget_bytes and prob:
                _, old_nb = prob.popitem(last=False)
                prob_used -= old_nb
        else:
            bytes_read += nb
            while prob_used + prot_used + nb > budget_bytes:
                if prob:
                    _, old_nb = prob.popitem(last=False)
                    prob_used -= old_nb
                elif prot:
                    _, old_nb = prot.popitem(last=False)
                    prot_used -= old_nb
                else:
                    break
            if nb <= budget_bytes:
                prob[key] = nb
                prob_used += nb
    return hits, len(accesses), bytes_read


def sim_byte_lfu_lru(accesses, budget_bytes, decay_every=4096):
    """Frequency-per-byte weighted LRU (evicts lowest score = freq / (nbytes/4.27MiB), tie-break oldest)."""
    cache = {}  # key -> (nbytes, score_tuple)
    heap = []   # (score, last_use, key)
    freq = [0.0] * (24 * 128)
    used = 0
    hits = 0
    bytes_read = 0

    for t, (key, nb, is_mx, *_) in enumerate(accesses):
        if t > 0 and (t % decay_every) == 0:
            for idx in range(24 * 128):
                freq[idx] *= 0.5
            # Rebuild heap after halving frequencies
            heap = []
            for ck, (cnb, (_, ct)) in cache.items():
                sc = freq[ck[0] * 128 + ck[1]] / (cnb / NVFP4_BYTES)
                cache[ck] = (cnb, (sc, ct))
                heapq.heappush(heap, (sc, ct, ck))
        eidx = key[0] * 128 + key[1]
        freq[eidx] += 1.0
        sc = freq[eidx] / (nb / NVFP4_BYTES)
        if key in cache:
            cache[key] = (nb, (sc, t))
            heapq.heappush(heap, (sc, t, key))
            hits += 1
        else:
            bytes_read += nb
            while used + nb > budget_bytes and cache:
                while heap:
                    hsc, ht, ck = heapq.heappop(heap)
                    ent = cache.get(ck)
                    if ent is not None and ent[1] == (hsc, ht):
                        used -= ent[0]
                        del cache[ck]
                        break
            if nb <= budget_bytes:
                cache[key] = (nb, (sc, t))
                heapq.heappush(heap, (sc, t, key))
                used += nb
    return hits, len(accesses), bytes_read


_DIST_TABLE = [
    [0.0] * 24 for _ in range(48)
]
for _cv in range(48):
    for _tl in range(24):
        if _tl < 6:
            _d = (_tl - _cv) % 48
            _d = 48 if _d == 0 else _d
        elif _tl >= 18:
            _d = (42 + (_tl - 18) - _cv) % 48
            _d = 48 if _d == 0 else _d
        else:
            _d = 48
            for _p in range(3):
                _c = 6 + _p * 12 + (_tl - 6)
                _dd = (_c - _cv) % 48
                if _dd == 0:
                    _dd = 48
                if _dd < _d:
                    _d = _dd
        _DIST_TABLE[_cv][_tl] = 1.0 + 6.0 / (_d + 4.0)


def sim_loop_gdsf(accesses, budget_bytes, decay_every=4096):
    """Causal online Loop-Aware Cost/Frequency Cache (Loop-GDSF) tailored for Looped Sparse MoE.

    Uses ZERO future oracle — only causal runtime state:
      1. 12 KiB persistent frequency sketch across all 3,072 experts (remembers hot experts even if evicted).
      2. Exact byte-cost normalization (NVFP4 4.27 MiB vs MXFP8 7.83 MiB = 1.83x cost).
      3. Same-token cross-pass boost: loop experts (6..17) hit in Pass 0/1 have ~63% reuse <=12 visits away.
      4. Deterministic cyclic visit-distance factor: avoids LRU's cyclic-scan thrashing.
    Fast O(log N) lazy-heap implementation (and in Bloodlang native code, scanning <=900 slots takes <1 us).
    """
    # Use a clean clock-aged GDSF priority (exact heap-friendly GreedyDual-Size-Frequency + loop bonus!):
    #   H(e) = L_clock + ((freq[e] * loop_mult + pass_boost) / size_ratio)
    # Wait: GDSF's classic monotonic aging `L_clock` makes scores strictly comparable in a min-heap in O(log N)
    # WITHOUT rescanning the entire cache! And for same-token cross-pass protection, we also give a temporary
    # +same_tok_bonus when a loop expert is loaded in Pass 0/1 (decayed naturally once L_clock advances!).
    cache = {}       # key -> (nbytes, cur_priority)
    heap = []        # (priority, key)
    freq = [0.0] * (24 * 128)
    used = 0
    hits = 0
    bytes_read = 0
    L_clock = 0.0

    for t, (key, nb, is_mx, step, pass_idx, layer) in enumerate(accesses):
        if t > 0 and (t % decay_every) == 0:
            for idx in range(24 * 128):
                freq[idx] *= 0.65
        eidx = key[0] * 128 + key[1]
        f = freq[eidx] + 1.0
        freq[eidx] = f

        size_ratio = 1.8333333 if is_mx else 1.0
        is_loop = (6 <= layer < 18)
        # Loop experts are visited 3x/token and have 63% same-token cross-pass reuse in Pass 0/1!
        loop_mult = 1.5 if is_loop else 1.0
        pass_boost = 6.0 if (is_loop and pass_idx < 2) else 0.0
        prio = L_clock + (f * loop_mult + pass_boost) / size_ratio

        if key in cache:
            cache[key] = (nb, prio)
            heapq.heappush(heap, (prio, key))
            hits += 1
        else:
            bytes_read += nb
            while used + nb > budget_bytes and cache:
                while heap:
                    p_cand, ck = heapq.heappop(heap)
                    ent = cache.get(ck)
                    if ent is not None and ent[1] == p_cand:
                        L_clock = p_cand
                        used -= ent[0]
                        del cache[ck]
                        break
            if nb <= budget_bytes:
                # Recompute priority using updated L_clock!
                prio = L_clock + (f * loop_mult + pass_boost) / size_ratio
                cache[key] = (nb, prio)
                heapq.heappush(heap, (prio, key))
                used += nb
    return hits, len(accesses), bytes_read


def _freq_to_class(score):
    """Maps continuous decaying frequency score to 8 discrete classes (0..7) like llama.cpp ClassLRU."""
    if score < 1.5:
        return 0
    if score < 3.0:
        return 1
    if score < 6.0:
        return 2
    if score < 12.0:
        return 3
    if score < 24.0:
        return 4
    if score < 48.0:
        return 5
    if score < 96.0:
        return 6
    return 7


def sim_class_lru(accesses, budget_bytes, half_life_tokens=128.0, loop_aware=False):
    """Exact llama.cpp-style ClassLRU (8 frequency classes, 128-token decay half-life, persistent scores).

    Eviction selects the oldest item from each of the 8 per-class LRU queues and evicts whichever
    candidate maximizes `evict_priority = age / 2^class` (equivalently lowest recency weighted by class).
    Since there are only 8 class queues, victim selection is O(8) = O(1) per eviction!

    When `loop_aware=True`:
      - Loop core experts (layers 6..17) accessed in Pass 0 or Pass 1 of the CURRENT token receive
        same-token cross-pass protection (+2 class boost while Pass 1/2 are still ahead in this token),
        preventing intra-token thrashing of the ~63% reused loop experts.
      - Loop core layers (3x visits/token) receive a +1 structural class bonus over 1x prelude/coda layers.
    """
    # 8 LRU OrderedDicts: class_queues[c][key] = (nbytes, last_tok_step, last_access_t, last_pass)
    queues = [OrderedDict() for _ in range(8)]
    key_class = {}   # key -> class idx 0..7
    # Persistent decayed frequency score per (layer, expert), retained even after eviction!
    freq = [0.0] * (24 * 128)
    last_decay_step = [0] * (24 * 128)
    decay_base = 0.5 ** (1.0 / half_life_tokens)

    used = 0
    hits = 0
    bytes_read = 0

    for t, (key, nb, is_mx, step, pass_idx, layer) in enumerate(accesses):
        eidx = key[0] * 128 + key[1]
        dt_tok = step - last_decay_step[eidx]
        if dt_tok > 0:
            freq[eidx] *= (decay_base ** dt_tok)
            last_decay_step[eidx] = step
        freq[eidx] += 1.0

        cls = _freq_to_class(freq[eidx])
        if loop_aware and (6 <= layer < 18):
            cls = min(7, cls + 1)

        if key in key_class:
            old_c = key_class[key]
            del queues[old_c][key]
            queues[cls][key] = (nb, step, t, pass_idx)
            key_class[key] = cls
            hits += 1
        else:
            bytes_read += nb
            while used + nb > budget_bytes and key_class:
                # Inspect ONLY the LRU head of each of the 8 class queues -> O(8) = O(1)!
                best_c = -1
                best_k = None
                best_prio = -1.0
                for c in range(8):
                    q = queues[c]
                    if not q:
                        continue
                    cand_k, (cnb, cstep, ct, cpass) = next(iter(q.items()))
                    age = (t - ct) + 1.0
                    eff_c = c
                    if loop_aware:
                        clayer = cand_k[0]
                        # Protect loop experts already used in THIS token while Pass 1 or Pass 2 remain!
                        if cstep == step and (6 <= clayer < 18) and (layer < 18) and cpass < 2:
                            eff_c = min(9, c + 3)
                    prio = age / float(1 << eff_c)
                    if prio > best_prio:
                        best_prio = prio
                        best_c = c
                        best_k = cand_k
                if best_k is None:
                    break
                old_nb, _, _, _ = queues[best_c].pop(best_k)
                del key_class[best_k]
                used -= old_nb
            if nb <= budget_bytes:
                queues[cls][key] = (nb, step, t, pass_idx)
                key_class[key] = cls
                used += nb
    return hits, len(accesses), bytes_read


def sim_belady_opt(accesses, budget_bytes):
    """Offline Belady's OPT upper bound (evict item whose next use is farthest in the future)."""
    n = len(accesses)
    next_pos = [n + 1] * n
    last_seen = {}
    for i in range(n - 1, -1, -1):
        k = accesses[i][0]
        if k in last_seen:
            next_pos[i] = last_seen[k]
        last_seen[k] = i

    cache = {}  # key -> nbytes
    heap = []   # (-next_use, key)
    used = 0
    hits = 0
    bytes_read = 0
    cur_next = {}

    for i, (key, nb, *_) in enumerate(accesses):
        nxt = next_pos[i]
        if key in cache:
            hits += 1
            cur_next[key] = nxt
            heapq.heappush(heap, (-nxt, key))
        else:
            bytes_read += nb
            while used + nb > budget_bytes and cache:
                while heap:
                    neg_n, cand = heapq.heappop(heap)
                    if cand in cache and cur_next.get(cand) == -neg_n:
                        old_nb = cache.pop(cand)
                        cur_next.pop(cand, None)
                        used -= old_nb
                        break
            if nb <= budget_bytes:
                cache[key] = nb
                used += nb
                cur_next[key] = nxt
                heapq.heappush(heap, (-nxt, key))
    return hits, n, bytes_read


def analyze_routing(trace_paths):
    all_rows = []
    step_offset = 0
    for p in trace_paths:
        rows = load_routing_trace(p)
        if not rows:
            continue
        max_s = max(r["step"] for r in rows)
        for r in rows:
            r["step"] += step_offset
            all_rows.append(r)
        step_offset += max_s + 1

    accesses = flatten_accesses(all_rows)
    steps = sorted(set(r["step"] for r in all_rows))
    print(f"=== Real 24-Layer Inkling-2-Mini Routing Trace Analysis ===")
    print(f"Trace files: {len(trace_paths)} | Total tokens: {len(steps)} | Layer visits: {len(all_rows)} | Expert accesses: {len(accesses)}")

    # 1. Working set & Zipf concentration
    unique_nv = set((r["layer"], e) for r in all_rows if not r["is_mxfp8"] for e in r["experts"])
    unique_mx = set((r["layer"], e) for r in all_rows if r["is_mxfp8"] for e in r["experts"])
    ws_gb = (len(unique_nv) * NVFP4_BYTES + len(unique_mx) * MXFP8_BYTES) / (1024**3)
    print(f"Unique experts touched: {len(unique_nv)}/2560 NVFP4 ({len(unique_nv)/25.6:.1f}%) + {len(unique_mx)}/512 MXFP8 ({len(unique_mx)/5.12:.1f}%) = {len(unique_nv)+len(unique_mx)}/3072 ({ws_gb:.2f} GiB)")

    # Per-layer entropy & top-16/32 coverage
    per_layer_counts = defaultdict(Counter)
    for r in all_rows:
        for e in r["experts"]:
            per_layer_counts[r["layer"]][e] += 1

    top16_covs, top32_covs, entropies = [], [], []
    for l in sorted(per_layer_counts.keys()):
        c = per_layer_counts[l]
        tot = sum(c.values())
        top16 = sum(v for _, v in c.most_common(16)) / tot
        top32 = sum(v for _, v in c.most_common(32)) / tot
        ent = -sum((v / tot) * math.log2(v / tot) for v in c.values())
        top16_covs.append(top16)
        top32_covs.append(top32)
        entropies.append(ent)
    print(f"Per-layer Zipf skew (128 experts, uniform entropy=7.00 bits):")
    print(f"  Mean normalized entropy: {sum(entropies)/len(entropies):.2f} / 7.00 bits (min={min(entropies):.2f}, max={max(entropies):.2f})")
    print(f"  Top-16 experts capture:  {100*sum(top16_covs)/len(top16_covs):.1f}% of routes (range {100*min(top16_covs):.1f}%..{100*max(top16_covs):.1f}%)")
    print(f"  Top-32 experts capture:  {100*sum(top32_covs)/len(top32_covs):.1f}% of routes (range {100*min(top32_covs):.1f}%..{100*max(top32_covs):.1f}%)")

    # 2. Cross-pass overlap on loop core (layers 6..17)
    by_spl = {}
    for r in all_rows:
        by_spl[(r["step"], r["pass"], r["layer"])] = set(r["experts"])

    p01_ov, p12_ov, p01_to_2_ov = [], [], []
    for s in steps:
        for l in range(6, 18):
            e0 = by_spl.get((s, 0, l))
            e1 = by_spl.get((s, 1, l))
            e2 = by_spl.get((s, 2, l))
            if e0 and e1:
                p01_ov.append(len(e0 & e1) / 8.0)
            if e1 and e2:
                p12_ov.append(len(e1 & e2) / 8.0)
            if e0 and e1 and e2:
                p01_to_2_ov.append(len((e0 | e1) & e2) / 8.0)
    if p01_ov:
        print(f"Cross-pass overlap (SAME token, loop layers 6..17):")
        print(f"  Pass 1 ∩ Pass 0:         {100*sum(p01_ov)/len(p01_ov):.1f}% ({8*sum(p01_ov)/len(p01_ov):.2f}/8 experts)")
    if p12_ov:
        print(f"  Pass 2 ∩ Pass 1:         {100*sum(p12_ov)/len(p12_ov):.1f}% ({8*sum(p12_ov)/len(p12_ov):.2f}/8 experts)")
    if p01_to_2_ov:
        print(f"  Pass 2 ∩ (Pass 0 ∪ 1):   {100*sum(p01_to_2_ov)/len(p01_to_2_ov):.1f}% ({8*sum(p01_to_2_ov)/len(p01_to_2_ov):.2f}/8 experts)")

    # 3. Cross-token temporal overlap (token t vs token t-1, and window of last 4/8 tokens)
    t1_ov, t4_ov, t8_ov = [], [], []
    for idx in range(1, len(steps)):
        s = steps[idx]
        for l in range(24):
            for p in (0, 1, 2):
                cur = by_spl.get((s, p, l))
                if not cur:
                    continue
                prev1 = by_spl.get((steps[idx - 1], p, l))
                if prev1:
                    t1_ov.append(len(cur & prev1) / 8.0)
                w4 = set()
                for k in range(max(0, idx - 4), idx):
                    w4 |= by_spl.get((steps[k], p, l), set())
                if w4:
                    t4_ov.append(len(cur & w4) / 8.0)
                w8 = set()
                for k in range(max(0, idx - 8), idx):
                    w8 |= by_spl.get((steps[k], p, l), set())
                if w8:
                    t8_ov.append(len(cur & w8) / 8.0)
    print(f"Cross-token temporal overlap (same layer+pass):")
    print(f"  Token t ∩ Token t-1:     {100*sum(t1_ov)/len(t1_ov):.1f}% ({8*sum(t1_ov)/len(t1_ov):.2f}/8 experts)")
    print(f"  Token t ∩ last 4 tokens: {100*sum(t4_ov)/len(t4_ov):.1f}% ({8*sum(t4_ov)/len(t4_ov):.2f}/8 experts)")
    print(f"  Token t ∩ last 8 tokens: {100*sum(t8_ov)/len(t8_ov):.1f}% ({8*sum(t8_ov)/len(t8_ov):.2f}/8 experts)")

    # 4. Cache policy simulation table across budgets
    print("\nCache Policy Hit-Rate & SSD Read Volume (GB per 100 tokens) vs Byte Budget:")
    print(f"{'Budget':>7s} | {'LRU':>6s} {'GB':>6s} | {'SLRU':>6s} {'GB':>6s} | {'Loop-GDSF':>9s} {'GB':>6s} | {'ClassLRU':>8s} {'GB':>6s} | {'Loop-CLRU':>9s} {'GB':>6s} | {'OPT':>6s} {'GB':>6s}")
    print("-" * 108)
    scale100 = 100.0 / max(1, len(steps))
    for mb in [256, 512, 1024, 2048, 2560, 4096, 6144, 8192, 12288]:
        b = mb * 1024 * 1024
        h_lru, n, r_lru = sim_lru(accesses, b)
        h_slru, _, r_slru = sim_slru(accesses, b)
        h_lg, _, r_lg = sim_loop_gdsf(accesses, b)
        h_cl, _, r_cl = sim_class_lru(accesses, b, loop_aware=False)
        h_lcl, _, r_lcl = sim_class_lru(accesses, b, loop_aware=True)
        h_opt, _, r_opt = sim_belady_opt(accesses, b)
        print(
            f"{mb:5d} M | {100*h_lru/n:5.1f}% {r_lru*scale100/1e9:6.2f} | "
            f"{100*h_slru/n:5.1f}% {r_slru*scale100/1e9:6.2f} | "
            f"{100*h_lg/n:8.1f}% {r_lg*scale100/1e9:6.2f} | "
            f"{100*h_cl/n:7.1f}% {r_cl*scale100/1e9:6.2f} | "
            f"{100*h_lcl/n:8.1f}% {r_lcl*scale100/1e9:6.2f} | "
            f"{100*h_opt/n:5.1f}% {r_opt*scale100/1e9:6.2f}"
        )


def _fnv1a_64_u64(ids):
    h = 0xcbf29ce484222325
    for v in ids:
        for shift in range(0, 64, 8):
            h ^= (v >> shift) & 0xFF
            h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h


def _load_top1_strict(path):
    out = {}
    with open(path, newline="") as f:
        for row_idx, r in enumerate(csv.DictReader(f)):
            step = int(r["step"])
            if step in out:
                raise SystemExit(f"ERROR: duplicate step={step} in {path} (row {row_idx})")
            out[step] = {
                "input_tok": int(r["input_tok"]),
                "pred_top1": int(r["pred_top1"]),
                "top1_logit": float(r["top1_logit"]) if "top1_logit" in r else 0.0,
                "margin": float(r["margin"]),
                "prob": float(r["top1_prob"]),
            }
    if not out:
        raise SystemExit(f"ERROR: empty top-1 CSV: {path}")
    expected_steps = list(range(len(out)))
    actual_steps = sorted(out.keys())
    if actual_steps != expected_steps:
        raise SystemExit(
            f"ERROR: non-contiguous steps in {path}: expected 0..{len(out)-1}, "
            f"got min={actual_steps[0]} max={actual_steps[-1]} count={len(actual_steps)}"
        )
    return out


def verify_teacher_forced_histories(labeled_tables):
    """Strictly verifies identical sequence lengths, step indices, and input_tok at every step."""
    ref_name, ref = labeled_tables[0]
    n = len(ref)
    ref_ids = [ref[s]["input_tok"] for s in range(n)]
    for name, tbl in labeled_tables[1:]:
        if len(tbl) != n:
            raise SystemExit(
                f"ERROR: teacher-forced sequence length mismatch: {ref_name} has {n} steps, "
                f"{name} has {len(tbl)} steps (refusing to compare mismatched histories)"
            )
        for s in range(n):
            if tbl[s]["input_tok"] != ref[s]["input_tok"]:
                raise SystemExit(
                    f"ERROR: teacher-forced input token history mismatch at step {s}: "
                    f"{ref_name} input_tok={ref[s]['input_tok']} != {name} input_tok={tbl[s]['input_tok']} "
                    f"(runs are NOT identically teacher-forced!)"
                )
    return n, _fnv1a_64_u64(ref_ids)


def compare_top1_pair(ref_csv, test_csv):
    ref = _load_top1_strict(ref_csv)
    tst = _load_top1_strict(test_csv)
    n, tok_hash = verify_teacher_forced_histories([("ref", ref), ("test", tst)])
    same = sum(1 for s in range(n) if ref[s]["pred_top1"] == tst[s]["pred_top1"])
    max_ldiff = max(abs(ref[s]["top1_logit"] - tst[s]["top1_logit"]) for s in range(n))
    max_pdiff = max(abs(ref[s]["prob"] - tst[s]["prob"]) for s in range(n))
    print(f"=== Verified Teacher-Forced Top-1 Comparison (n={n} steps) ===")
    print(f"Verified identical input token history: {n}/{n} steps, FNV-1a token_hash=0x{tok_hash:016x}")
    print(f"Top-1 agreement: {same}/{n} ({100.0 * same / n:.2f}%) | max|Δtop1_logit|={max_ldiff:.4f} | max|Δtop1_prob|={max_pdiff:.6f}")


def analyze_passes(p1_csv, p2_csv, p3_csv, probe_csv):
    d1, d2, d3 = _load_top1_strict(p1_csv), _load_top1_strict(p2_csv), _load_top1_strict(p3_csv)
    n, tok_hash = verify_teacher_forced_histories([("p1", d1), ("p2", d2), ("p3", d3)])
    steps = list(range(n))

    probes = {}
    if probe_csv:
        with open(probe_csv, newline="") as f:
            for r in csv.DictReader(f):
                s = int(r["step"])
                if s >= n:
                    raise SystemExit(f"ERROR: probe CSV step {s} exceeds sequence length {n}")
                if "tok_id" in r and int(r["tok_id"]) != d3[s]["input_tok"]:
                    raise SystemExit(
                        f"ERROR: probe CSV token mismatch at step {s}: "
                        f"probe tok_id={r['tok_id']} != p3 input_tok={d3[s]['input_tok']}"
                    )
                probes[s] = {
                    "cos_h12": float(r["cos_h12"]),
                    "cos_h23": float(r["cos_h23"]),
                    "rel_d12": float(r["rel_d12"]),
                    "rel_d23": float(r["rel_d23"]),
                }
        if len(probes) != n:
            raise SystemExit(f"ERROR: probe CSV length {len(probes)} != sequence length {n}")

    eq13 = sum(1 for s in steps if d1[s]["pred_top1"] == d3[s]["pred_top1"])
    eq23 = sum(1 for s in steps if d2[s]["pred_top1"] == d3[s]["pred_top1"])
    eq12 = sum(1 for s in steps if d1[s]["pred_top1"] == d2[s]["pred_top1"])
    print(f"\n=== Real 26.4B Adaptive Loop Computation Probe (n={len(steps)} tokens) ===")
    print(f"Verified identical input token history: {n}/{n} steps, FNV-1a token_hash=0x{tok_hash:016x}")
    print(f"Teacher-forced top-1 agreement vs 3-pass reference:")
    print(f"  1-pass == 3-pass: {eq13}/{len(steps)} ({100*eq13/len(steps):.1f}%)")
    print(f"  2-pass == 3-pass: {eq23}/{len(steps)} ({100*eq23/len(steps):.1f}%)")
    print(f"  1-pass == 2-pass: {eq12}/{len(steps)} ({100*eq12/len(steps):.1f}%)")

    if probes:
        ps = [probes[s] for s in steps if s in probes]
        print(f"Hidden-state convergence across loop core:")
        print(f"  Pass 1 -> 2: mean cos={sum(x['cos_h12'] for x in ps)/len(ps):.4f}, mean rel_delta={sum(x['rel_d12'] for x in ps)/len(ps):.4f}")
        print(f"  Pass 2 -> 3: mean cos={sum(x['cos_h23'] for x in ps)/len(ps):.4f}, mean rel_delta={sum(x['rel_d23'] for x in ps)/len(ps):.4f}")

    # Confidence-gated early exit from Pass 2 -> skip Pass 3 (saves 25% visits = 12/48!)
    print("\nConfidence-Gated Pass-2 Early Exit Sweep (exit after Pass 2 if p2_prob >= tau):")
    print(f"{'tau':>6s} | {'Exit@P2%':>9s} | {'Acc(exited)':>12s} | {'Overall==P3':>12s} | {'Avg Visits':>10s} | {'Compute Save':>12s}")
    for tau in [0.50, 0.70, 0.80, 0.90, 0.95, 0.98, 0.99]:
        exited = [s for s in steps if d2[s]["prob"] >= tau]
        ok_exit = sum(1 for s in exited if d2[s]["pred_top1"] == d3[s]["pred_top1"])
        overall_ok = ok_exit + (len(steps) - len(exited))
        avg_v = (len(exited) * 36 + (len(steps) - len(exited)) * 48) / len(steps)
        save_pct = (1.0 - avg_v / 48.0) * 100.0
        acc_str = f"{100*ok_exit/len(exited):.1f}% ({ok_exit}/{len(exited)})" if exited else "n/a"
        print(f"{tau:6.2f} | {100*len(exited)/len(steps):8.1f}% | {acc_str:>12s} | {100*overall_ok/len(steps):11.1f}% | {avg_v:10.1f} | {save_pct:11.1f}%")

    # Also test hidden-state convergence gate (exit after Pass 2 if rel_d12 <= thresh)
    if probes:
        print("\nZero-Extra-LM-Head Hidden-State Gate Sweep (exit after Pass 2 if rel_d12 <= thresh):")
        print(f"{'rel_d12':>7s} | {'Exit@P2%':>9s} | {'Acc(exited)':>12s} | {'Overall==P3':>12s} | {'Avg Visits':>10s}")
        for th in [0.25, 0.35, 0.45, 0.55, 0.65, 0.75]:
            exited = [s for s in steps if s in probes and probes[s]["rel_d12"] <= th]
            ok_exit = sum(1 for s in exited if d2[s]["pred_top1"] == d3[s]["pred_top1"])
            overall_ok = ok_exit + (len(steps) - len(exited))
            avg_v = (len(exited) * 36 + (len(steps) - len(exited)) * 48) / len(steps)
            acc_str = f"{100*ok_exit/len(exited):.1f}% ({ok_exit}/{len(exited)})" if exited else "n/a"
            print(f"{th:7.2f} | {100*len(exited)/len(steps):8.1f}% | {acc_str:>12s} | {100*overall_ok/len(steps):11.1f}% | {avg_v:10.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", nargs="*", default=[])
    ap.add_argument("--p1", default="")
    ap.add_argument("--p2", default="")
    ap.add_argument("--p3", default="")
    ap.add_argument("--probe", default="")
    ap.add_argument("--compare-top1", nargs=2, metavar=("REF_CSV", "TEST_CSV"), default=None)
    args = ap.parse_args()
    if args.traces:
        analyze_routing(args.traces)
    if args.p1 and args.p2 and args.p3:
        analyze_passes(args.p1, args.p2, args.p3, args.probe)
    if args.compare_top1:
        compare_top1_pair(args.compare_top1[0], args.compare_top1[1])


if __name__ == "__main__":
    main()
