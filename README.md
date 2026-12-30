# blood-inkling

A **100% pure Bloodlang (`v0.0.27`)** CPU inference engine for **Inkling 2 Mini** (`thinkingmachines/Inkling-2-Mini` — 26.4B looped sparse MoE: 24 physical layers (`6 prelude + 12 core × passes + 6 coda` = **24 / 36 / 48** visits for 1 / 2 / 3 passes), native NVFP4 + MXFP8 experts, sliding/full hybrid GQA, BlockAttnRes, MessageGate, short causal convs, and DSpark 3-layer MTP speculative decoding).

Zero C/C++/Rust FFI, zero garbage collector, zero `unsafe` blocks, and compile-time checked zero-allocation single-token in-RAM decode (`@budget(max_heap_allocs: 0)`).

## Key Engineering Features

- **Multi-Shard Safetensors Loader (`safetensors.blood`)**: Header-only `pread` + mmap loading for both sharded Hugging Face checkpoints (`model.safetensors.index.json`) and single-file `model.safetensors`.
- **Exact Byte-Level BPE Tokenizer (`tokenizer.blood`)**: Full Hugging Face `tokenizer.json` loader (legacy `"a b"` and `tokenizers 0.20+` `["a", "b"]` merge formats, GPT-2 byte-level table, GPT-4/Qwen pre-tokenizer, lowest-rank BPE merge loop, special tokens, UTF-8-safe decoding).
- **Native NVFP4 + MXFP8 + Q4/Q8 SIMD Kernels (`kernels.blood`)**:
  - **Apple Silicon ARM64 (`Aarch64`)**: 4-row unrolled 128-bit NEON `i8x16.sdot` + `u8x16.swizzle` (`tbl`) with zero bias correction (1-cycle hardware `sdot` on M1, M2, M3, and M4) across single-token decode, rank-64 `MessageGate`, Batch-8 dense GEMM, and coalesced Batch-8 NVFP4 MoE (`sdot=91, usdot=0`), plus 2-barrier load-balanced NVFP4 MoE scheduling for arbitrary core counts (`3, 6, 10, 12, 14, 16`).
  - **x86-64 (`X86_64`)**: 256-bit AVX2 `i16x16.madd` (`vpmaddwd`) + `u8x16.swizzle`.
  - Auto-selected via `std.os.host_arch_raw()` (override with `--simd auto|madd|sdot`).
- **Q8 & Q4 Full-Attention KV Cache (`cache.blood`)**: The 20 sliding-window layers stay compact exact FP32 ring buffers (`window=1024`); the 4 full-attention layers support `--kv f32|q8|q4` (Q4 cuts full-attention KV memory & bandwidth **6.4x** vs FP32).
- **Bounded-LRU SSD Expert Streaming (`--expert-cache-mb`)**: Keys `(layer_idx, expert_id)` store complete NVFP4 experts including scales (~4.27 MiB/slot) and stream cold experts via zero-reallocation `pread`. On the real 24-layer model, one pass through the 12-layer core touches 96 distinct `(layer, expert)` pairs (~410 MiB), so set `--expert-cache-mb 2560` (~599 slots) on 8 GB Macs to avoid core-pass thrashing.
- **Coalesced Batch-8 DSpark Speculative Verification (`dspark.blood`)**: Streams expert weights once across an entire candidate draft block with O(1) KV/conv rollback on partial rejections.

## Cloud-Only Apple Silicon Testing & Profiling (No Local Mac Needed)

### 1. Automatic GitHub Actions Apple Silicon CI & Benchmarks
Every push to `main` (or manual **Actions -> Apple Silicon ARM64 CI & Benchmark -> Run workflow**) runs on GitHub's `macos-15` ARM64 runners + `ubuntu-24.04`:
- Installs Bloodlang `v0.0.27` (SHA-256 verified)
- Runs `blood check`, all 15 unit tests (including `@budget(max_heap_allocs: 0)` on Q8 KV and Q4 KV + ARM64 `sdot`), and `blood lint` unwired-export check
- Builds the native ARM64 release binary (`./build_macos.sh native`)
- Audits real emitted ARM64 `sdot`, `udot`, `usdot`, `tbl`, and `fmla` opcodes via `otool -tV`
- Benchmarks `tiny`, full-width 4-layer proxy `mini4q4` (`48 / 36 / 24` official visit depths), and bounded-LRU `stream`, posting the report to the GitHub Step Summary.

### 2. Bare-Metal Cloud Mac (M4 Pro 64 GB / M4 Max) One-Shot Script
On a rented bare-metal Apple Silicon cloud Mac (Scaleway M4 Pro/Max, AWS EC2 Mac, OakHost, MacStadium), run one command over SSH:

```bash
# Synthetic 4-layer/8-layer proxy + ARM64 SIMD audit + SSD streaming only (no HF download)
./scripts/cloud_mac_profile.sh --skip-download

# Full production run with real 26.4B Hugging Face weights + 2-stage PGO + macOS `sample` profiling
HF_TOKEN=hf_xxx ./scripts/cloud_mac_profile.sh --download-model
```

This writes a complete Markdown report under `reports/mac_benchmark_report_<chip>_<timestamp>.md` with hardware specs, peak RSS (`/usr/bin/time -l`), real tok/s across 3/2/1-pass, DSpark, and SSD-streaming modes, plus top macOS `sample` CPU hotspots.

## Verified Reference Measurements & Methodology

All timings measure [`forward_token`](model.blood) with `compute_logits = true` (includes the 200,058-vocab LM head, logit softcapping, KV cache updates, and short causal conv updates; excludes token sampling). Full-width benchmarks use **synthetic weights**, **short context** (~4–9 tokens), and a **4-physical-layer proxy** (`H=2304, 128E top-8, V=200058`, looped to match official visit counts) so they fit in 7–15 GB cloud VMs; real 24-layer trained-weight Mac numbers remain pending a bare-metal 64 GB+ run.

### Same-Machine Linux x86-64 (4-vCPU Intel Xeon @ 2.30 GHz, Bloodlang `v0.0.27`)
- **Unit tests**: 15/15 passing; **0** `unwired_export` warnings. `@budget(max_heap_allocs: 0)` enforces zero heap allocations across the in-RAM single-token `forward_token` path under `Tasks.Deterministic` with pre-reserved KV capacity (excludes SSD `pread`, OS page faults, thread-pool scheduling, and multi-token batch verify).
- **Official PyTorch Parity (`tiny_ref`, trained-format weights)**: `cos = 1.000000`, `top1 = 20/20`, 5/5 top-5 match across passes 1/2/3, Coalesced Batch-8 Verify, and Native NVFP4+MXFP8 Exact F32.
- **Tiny FP32 (same weights & precision)**: PyTorch `89.95 ms/tok` (`11.1 tok/s`) -> Bloodlang `1.11 ms/tok` (`900.5 tok/s`) = **81.0x**.
- **Full-width 48-visit 4-layer proxy**:
  - PyTorch BF16 baseline (`1+2×23+1=48` visits): `931.78 ms/tok` (`1.07 tok/s`)
  - Bloodlang v0 (`4×12=48` visits): `804.97 ms/tok` (`1.24 tok/s`)
  - Bloodlang Q8 dense + PGO (`4×12=48` visits): `304.30 ms/tok` (`3.29 tok/s`, **2.65x** vs v0)
  - Bloodlang Q4 dense + PGO (`4×12=48` visits): `296.48 ms/tok` (`3.37 tok/s`, **2.72x** vs v0, **3.14x** vs PyTorch BF16; Q8->Q4 diff is 2.6%, within VM variance)

### Apple Silicon CI Progression (GitHub `macos-15`, Virtual Apple M1, 3 cores, 7 GB RAM)
*Note: GitHub's virtualized `macos-15` runners exhibit run-to-run host variance (~1.5x between busy vs. clean hosts); compare both absolute timings and within-run ratios.*

| Benchmark (4-layer synthetic proxy, `H=2304`, `V=200058`, short context) | Run #1 Baseline (`6e1ff91`) | Run #5 Full `sdot` (`4f9ad9c`) | Change |
|---|---:|---:|---:|
| **Emitted ARM64 NEON opcodes** (`otool -tV`) | `sdot=16`, `usdot=4`, `tbl=82` | **`sdot=91`, `usdot=0`, `tbl=94`** | 5.7x `sdot`, 0 `usdot` |
| **48-visit Decode (`mini4q4`, 3-pass, 2.871 GB/tok)** | `241.59 ms/tok` (`4.14 tok/s`, `11.89 GB/s`) | **`99.95 ms/tok` (`10.00 tok/s`, `28.73 GB/s`)** | **2.42x faster** |
| — *MoE Experts (NVFP4, 3-tok profile)* | `214.93 ms` (67.8%) | **`69.05 ms`** (58.5%) | **3.11x faster** |
| — *Attn Projs (Q4, 3-tok profile)* | `61.91 ms` (19.5%) | **`27.28 ms`** (23.1%) | **2.27x faster** |
| — *LM Head (Q4, 200k vocab)* | `17.20 ms` (5.4%) | **`6.95 ms`** (5.9%) | **2.47x faster** |
| — *MessageGate (rank-64 Q8)* | `16.69 ms` (5.3%) | **`8.84 ms`** (7.5%) | **1.89x faster** |
| **36-visit Decode (`mini4q4`, 2-pass official depth)** | *(prior 32-visit proxy)* | **`71.21 ms/tok` (`14.04 tok/s`, `31.25 GB/s`)** | exact 36-visit |
| **24-visit Decode (`mini4q4`, 1-pass official depth)** | *(prior 16-visit proxy)* | **`48.29 ms/tok` (`20.71 tok/s`, `32.71 GB/s`)** | exact 24-visit |
| **Coalesced Batch-8 Verify (`mini4q4`)** *(excl. draft & accept rate)* | `1,498.23 ms/blk` (`5.34 cand/s`, `1.29x`) | **`663.02 ms/blk` (`12.07 cand/s`, `1.21x`)** | **2.26x faster** |
| **SSD-Stream 1-tok (`bench stream`, 384 MiB / 89-slot LRU)** | `368.97 ms/tok` (`2.71 tok/s`, `3.28 GB` RSS) | **`130.09 ms/tok` (`7.69 tok/s`, `3.17 GB` RSS)** | **2.84x faster** |

*(In `bench stream`, the 88.0% LRU hit rate reflects the 4-layer proxy's <=32 experts/pass working set (~137 MiB < 384 MiB) on an OS page-cached temp shard; the real 24-layer core touches 96 experts/pass (~410 MiB) and requires `--expert-cache-mb 2560+`. Analytical checkpoint footprint for the 24-layer 26.4B mixed-precision weights is ~17.9 GB in RAM vs ~53 GB hypothetical all-BF16 / ~105 GB all-FP32; live RSS and end-to-end tok/s on real trained weights await a 64 GB+ bare-metal Apple Silicon run.)*
