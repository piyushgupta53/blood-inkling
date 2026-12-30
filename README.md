# blood-inkling

A **100% pure Bloodlang (`v0.0.27`)** CPU inference engine for **Inkling 2 Mini** (`thinkingmachines/Inkling-2-Mini` — 26.4B looped sparse MoE: 24 physical layers (`6 prelude + 12 core × passes + 6 coda` = **24 / 36 / 48** visits for 1 / 2 / 3 passes), native NVFP4 + MXFP8 experts, sliding/full hybrid GQA, BlockAttnRes, MessageGate, short causal convs, and DSpark 3-layer MTP speculative decoding).

Zero C/C++/Rust FFI, zero garbage collector, zero `unsafe` blocks, and compile-time checked zero-allocation single-token in-RAM decode (`@budget(max_heap_allocs: 0)`).

## Key Engineering Features

- **Multi-Shard Safetensors Loader (`safetensors.blood`)**: Header-only `pread` + mmap loading for both sharded Hugging Face checkpoints (`model.safetensors.index.json`) and single-file `model.safetensors`, with explicit error propagation and POSIX non-zero exit codes on missing/corrupt files.
- **Official Chat Template & Exact Unicode `o200k` BPE Tokenizer (`tokenizer.blood`, `unicode_o200k.blood`)**:
  - Matches the official `chat_template.jinja` verbatim: `<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|><|message_user|><|content_text|>{msg}<|end_message|>` (verified **21/21 = 100%** exact token-ID equality against Hugging Face `AutoTokenizer` across all 7 effort levels `none/minimal/low/medium/high/xhigh/max`).
  - Full 7-branch Unicode `o200k` regex pre-tokenizer backed by an exact 1,317-run table covering all 1,114,112 Unicode scalar values (`U+0000..=U+10FFFF`), plus `model.ignore_merges` support (verified **20/20 = 100%** exact token-ID equality against Rust `tokenizers` on multilingual, emoji, math, Gothic, code, contractions, and punctuation inputs).
  - Byte-buffered `StreamDecoder` prevents UTF-8 corruption on multi-token characters (`🪿 [69959, 123]`, `𝛑 [68961, 249, 239]`, `𐍈 [172, 238, 235, 230]` stream byte-for-byte identically to full-sequence `decode_ids`).
  - Missing or malformed `tokenizer.json` fails loudly with exit code `1` (no silent token substitution).
- **Zero-BCE 4-Row Cache-Line-Packed SIMD Kernels & Barrier Fusion (`kernels.blood`, `quant.blood`)**:
  - **Cache-line-packed 4-row tiles (`packed4`)**: `Q8_32`, `Q4_32`, and `NVFP4` weights pack every 4 output rows into a single contiguous 64-byte/128-byte sequential stream (zero extra RAM), eliminating 4-stream strided prefetcher contention and proving **0 bounds-check traps (`ud2/bce = 0`)** in disassembly across all 6 core inner kernels.
  - **Apple Silicon ARM64 (`Aarch64`)**: 4-row packed 128-bit NEON `i8x16.sdot` + `u8x16.swizzle` (`tbl`) across dense projections, rank-64 `MessageGate`, Batch-8 dense GEMM, and NVFP4 MoE, plus 2-barrier load-balanced NVFP4 MoE scheduling for non-divisible core counts.
  - **x86-64 (`X86_64`)**: Zero-spill 256-bit AVX2 `i16x16.madd` (`vpmaddwd`) + `u8x16.swizzle` + `bias8` zero-subtraction Q4_32.
  - **Barrier & activation fusion**: 1-barrier fused `QGRS + K + V` (`matvec_qkv_fused_ex`, saving 96 barriers/tok), 1-barrier 3-way parallel `q/k/v` MessageGate (`fused_message_gate_qkv_3x`, deduplicating sliding RMSNorm), and vectorized SIMD `situ_glu_f32x4`, `fast_tanh_f32x4/8`, `mul_sigmoid_inplace`, and `apply_logit_softcap_inplace`.
  - Auto-selected via `std.os.host_arch_raw()` (override with `--simd auto|madd|sdot`).
- **Causal Shared KV, Delta-Slot Speculative Rollback & Q8/Q4 Full-KV (`cache.blood`, `model.blood`)**:
  - `--share-kv` allocates only `num_hidden_layers` caches (real memory savings), overwrites loop slots in-place across passes `p > 0`, and runs strict causal token-by-token batch verification so sequential == batched logits (`< 1e-5`) with zero future-token leakage.
  - Speculative `SpecSnapshot` saves only the `<= batch_len` sliding ring slots that will be overwritten (~2.5 MiB for B=8 on 2 Mini instead of cloning 320 MiB full rings — **128×** less memory traffic).
  - `--kv f32|q8|q4` compresses the 8 full-attention visits **6.4×** in Q4 (while the 40 sliding-window visits stay fixed FP32 rings; see exact total KV savings by context length below).
- **Strictly Byte-Budgeted SSD Expert Streaming (`--expert-cache-mb`, `cache.blood`, `model.blood`)**:
  - `ExpertLruCache` enforces `allocated_bytes <= budget_bytes` across mixed NVFP4 (4.27 MiB) and MXFP8 (7.83 MiB) experts, freeing oversized buffers on cross-format evictions.
  - Any `pread` / EOF / truncation error transactionally rolls back KV/conv cache state and exits non-zero (zero silent error swallowing).
- **Context-Synced & Lossless DSpark Verification (`dspark.blood`)**:
  - Ingests all newly accepted target context states `[n_ctx, 4*H]` with synced draft RoPE positions, captures only accepted hidden states (never rejected candidates), and implements exact Leviathan/Chen rejection sampling for `temperature > 0` (matching the target sampling distribution, not just greedy argmax).
- **Strict Reproducible PyTorch Parity, STREAM DRAM Ceiling & Interleaved A/B Harness (`scripts/gen_tiny_ref.py`, `scripts/ab_bench.sh`, `main.blood`)**:
  - Committed `tests/fixtures/tiny_parity/` (630 KiB, reproducible via `python3 scripts/gen_tiny_ref.py --preset ci --out tests/fixtures/tiny_parity`) is enforced in CI on both `macos-15` ARM64 and `ubuntu-24.04` x86-64 via `./target/inkling parity tests/fixtures/tiny_parity --strict-quant`, failing with exit code `1` on tolerance violations, `NaN`, `Inf`, or length mismatches.
  - `./target/inkling bench dram` measures the host's raw 256 MiB STREAM Read DRAM bandwidth ceiling alongside every benchmark so kernel efficiency can be judged against real hardware bandwidth (`% of STREAM`), and `./scripts/ab_bench.sh` runs interleaved paired A/B rounds to cancel cloud VM drift.
  - `run` reports complete `load`, `tok_load`, `tokenize`, `prefill`, `warm_ttft`, `cold_ttft`, inter-token latency (`ms/tok`), and sustained `tok/s`, with identical target forward-pass counts between ordinary and DSpark decode.

## Cloud-Only Apple Silicon Testing & Profiling (No Local Mac Needed)

### 1. Automatic GitHub Actions Apple Silicon CI & Benchmarks
Every push to `main` (or manual **Actions -> Apple Silicon ARM64 CI & Benchmark -> Run workflow**) runs on GitHub's `macos-15` ARM64 runners + `ubuntu-24.04`:
- Installs Bloodlang `v0.0.27`
- Runs `blood check`, all **25/25** unit tests (including `@budget(max_heap_allocs: 0)` on Q8/Q4 KV + ARM64 `sdot`, bit-exact 4-row packed Q8/Q4/NVFP4 tests, shared-KV causality, delta-slot wraparound rollback, strict byte-budgeted mixed NVFP4/MXFP8 LRU, atomic streaming error rollback, DSpark RoPE sync & positive-temperature rejection sampling, and NaN/Inf parity rejection), and `blood lint` (`0 unwired_export`)
- Builds the native release binary (`./build_macos.sh native` on macOS, `BLOOD_CPU=native` on Linux)
- Runs `./target/inkling parity tests/fixtures/tiny_parity --strict-quant` (all 9/9 PyTorch parity checks enforced!) plus negative CLI & corrupted-NaN exit-code checks on BOTH architectures
- Audits real emitted ARM64 `sdot`, `udot`, `usdot`, `tbl`, and `fmla` opcodes via `otool -tV`
- Benchmarks host `dram` (256 MiB STREAM Read baseline), `tiny`, full-width 4-layer proxy `mini4q4` (`48 / 36 / 24` official visit depths with `median / mean / p95 / min..max` over `n=10..12` tokens), and `stream`, posting the report to the GitHub Step Summary.

### 2. Bare-Metal Cloud Mac (M4 Pro 64 GB / M4 Max) One-Shot Script
On a rented bare-metal Apple Silicon cloud Mac (Scaleway M4 Pro/Max, AWS EC2 Mac, OakHost, MacStadium), run one command over SSH:

```bash
# Synthetic 4-layer/8-layer proxy + ARM64 SIMD audit + SSD streaming only (no HF download)
./scripts/cloud_mac_profile.sh --skip-download

# Full production run with real 26.4B Hugging Face weights + 2-stage PGO + macOS `sample` profiling
HF_TOKEN=hf_xxx ./scripts/cloud_mac_profile.sh --download-model
```

## Verified Reference Measurements & Methodology

All `bench` timings measure [`forward_token`](model.blood) with `compute_logits = true` (includes the 200,058-vocab LM head, logit softcapping, KV cache updates, and short causal conv updates; excludes token sampling). Full-width benchmarks use **synthetic weights**, **short context** (~4–15 tokens), and a **4-physical-layer proxy** (`H=2304, 128E top-8, V=200058`, looped to match official visit counts) so they fit in 7–15 GB cloud VMs; real 24-layer trained-weight Mac numbers remain pending a bare-metal 64 GB+ run.

### Same-Machine Linux x86-64 (4-vCPU Intel Xeon @ 2.30 GHz, Bloodlang `v0.0.27`)
- **Unit tests & disassembly audit**: **25/25 passing**; **0** `unwired_export`, **0** `redundant_overflow_wrap`; **0** bounds-check traps (`ud2/bce = 0`) across all 6 packed4 core inner kernels (`q8`/`q4`/`nvfp4` × `madd`/`sdot`). `@budget(max_heap_allocs: 0)` enforces zero heap allocations across the in-RAM single-token `forward_token` path under `Tasks.Deterministic` with pre-reserved KV capacity (excludes SSD `pread`, OS page faults, thread-pool scheduling, and multi-token batch verify).
- **Differential HF Tokenizer (`thinkingmachines/Inkling-2-Mini` `tokenizer.json`)**: **21/21 (100%)** chat-template token-ID matches across all 7 effort levels; **20/20 (100%)** exact token-ID matches across multilingual/emoji/code corpus; **3/3** exact byte-for-byte streaming decode on `🪿`, `𝛑`, `𐍈`.
- **Official PyTorch Parity**:
  - Repo-committed `tests/fixtures/tiny_parity --strict-quant`: **9/9 PASS** (`passes=1/2/3`, `Batch-8`, `NVFP4+MXFP8 Exact F32` all `max_abs <= 4.77e-7, cos=1.000000, top1=12/12`; `Q8+Q8 KV cos=0.999828, 12/12`; `Q8+Q4 KV cos=0.996709`; `NVFP4+MXFP8 SIMD x86 & ARM64 cos=0.990835, 5/5 top-5`).
  - Full 8-layer `tiny_ref`: **5/5 exact PASS** (`cos = 1.000000, top1 = 20/20`, 5/5 top-5 across passes 1/2/3, Batch-8, and NVFP4+MXFP8 Exact F32).
- **Host STREAM Read Baseline (`bench dram`, 256 MiB, 4T)**: **`22.3–29.4 GB/s`** median (`30.2 GB/s` peak on quiet VM).
- **Tiny FP32 (same weights & precision)**: PyTorch `89.95 ms/tok` (`11.1 tok/s`) -> Bloodlang `1.08 ms/tok` median (`929.2 tok/s`) = **83×** (tiny-model benchmark only; NOT full-width 26.4B).
- **Interleaved Paired A/B (`scripts/ab_bench.sh`, same VM, 3 paired rounds vs pre-hillclimb `9a41cbe` release binary)**:
  - **`mini4q4` (48-visit Q4-dense + NVFP4)**:
    - Decode 1-tok: `314.81 ms -> 252.14 ms` median (**`1.25×`**, `3.18 -> 3.97 tok/s`; quiet-host round **`206.63 ms` = `4.84 tok/s`** / **`1.60×`** vs baseline `331.36 ms`; **`3.90×`** vs Bloodlang v0 `804.97 ms` and **`4.51×`** vs PyTorch BF16 `931.78 ms`, different precision)
    - Component wins (paired medians): **Attn Projs** `89.71 -> 61.44 ms` (**`1.46×`**), **LM Head** `18.44 -> 12.36 ms` (**`1.49×`**, reaching `~21–23 GB/s` = near-100% of host STREAM BW), **MessageGate** `28.60 -> 19.80 ms` (**`1.44×`**), **MoE Experts** `158.78 -> 140.75 ms` (**`1.13×`**)
  - **`mini4` (48-visit Q8-dense + NVFP4)**: Decode 1-tok `310.12 -> 288.89 ms` (quiet round `310.12 -> 254.46 ms`, **`1.22×`**), Attn Projs **`1.25×`**, LM Head **`1.35×`**, MessageGate **`1.39×`**, Coalesced B=8 **`1.06×`**.

### Apple Silicon CI Progression (GitHub `macos-15`, Virtual Apple M1, 3 cores, 7 GB RAM)
*Note: GitHub's virtualized `macos-15` runners exhibit run-to-run host variance (~1.5–2× between busy vs. clean hosts) and different runs execute on different VM instances. Compare both within-run ratios, `bench dram` host STREAM baseline, and repeated-sample medians/p95.*

| Benchmark (4-layer synthetic proxy, `H=2304`, `V=200058`, short context) | Run #1 Baseline (`6e1ff91`) | Run #5 Full `sdot` (`4f9ad9c`) | Change |
|---|---:|---:|---:|
| **Emitted ARM64 NEON opcodes** (`otool -tV`) | `sdot=16`, `usdot=4`, `tbl=82` | **`sdot=91`, `usdot=0`, `tbl=94`** | 5.7× `sdot`, 0 `usdot` |
| **48-visit Decode (`mini4q4`, 3-pass, 2.871 GB logical/tok)** | `241.59 ms/tok` (`4.14 tok/s`, `11.89 GB/s` logical) | **`99.95 ms/tok` (`10.00 tok/s`, `28.73 GB/s` logical)** | **2.42× faster** |
| — *MoE Experts (NVFP4, 3-tok profile)* | `214.93 ms` (67.8%) | **`69.05 ms`** (58.5%) | **3.11× faster** |
| — *Attn Projs (Q4, 3-tok profile)* | `61.91 ms` (19.5%) | **`27.28 ms`** (23.1%) | **2.27× faster** |
| — *LM Head (Q4, 200k vocab)* | `17.20 ms` (5.4%) | **`6.95 ms`** (5.9%) | **2.47× faster** |
| — *MessageGate (rank-64 Q8)* | `16.69 ms` (5.3%) | **`8.84 ms`** (7.5%) | **1.89× faster** |
| **36-visit Decode (`mini4q4`, 2-pass official depth)** | *(prior 32-visit proxy)* | **`71.21 ms/tok` (`14.04 tok/s`, `31.25 GB/s` logical)** | exact 36-visit |
| **24-visit Decode (`mini4q4`, 1-pass official depth)** | *(prior 16-visit proxy)* | **`48.29 ms/tok` (`20.71 tok/s`, `32.71 GB/s` logical)** | exact 24-visit |
| **Coalesced Batch-8 Verify (`mini4q4`)** *(excl. draft & accept rate)* | `1,498.23 ms/blk` (`5.34 cand/s`, `1.29×` ceil) | **`663.02 ms/blk` (`12.07 cand/s`, `1.21×` ceil)** | **2.26× faster** |
| **SSD-Stream 1-tok (`bench stream`, 384 MiB strict byte LRU)** | `368.97 ms/tok` (`2.71 tok/s`, `3.28 GB` RSS) | **`130.09 ms/tok` (`7.69 tok/s`, `3.17 GB` RSS)** | **2.84× faster** |

## Scope, Limits & Caveats

To keep every claim grounded in verified evidence, note these explicit boundaries until a bare-metal 64 GB+ Apple Silicon run is completed on the real trained checkpoint:

1. **DSpark CPU Speculative Break-Even Economics**:
   At Run #5's M1 numbers (`99.95 ms` 1-tok decode vs `663.02 ms` Batch-8 verify), Batch-8's **maximum theoretical ceiling** is only **1.21×** (at 7/7 accepted drafts with zero drafting overhead):
   - Break-even emitted tokens/round (excluding drafting overhead): `663.02 / 99.95 = 6.63` -> requires at least **6/7 accepted drafts** (`7` emitted tokens -> `10.56 tok/s`, only `136.58 ms` total budget left for 7-token drafting + bookkeeping + rollback).
   - At `<= 5/7` accepted drafts (`<= 6` emitted tokens -> `<= 9.05 tok/s`), DSpark is **slower than plain single-token decode** on CPU! Because of this, `--dspark` is opt-in and `bench` explicitly prints the measured break-even threshold alongside Batch-8 latency. (DSpark's payoff depends on much larger Batch-8 weight coalescing on higher-bandwidth/higher-core Macs or SSD-streaming workloads where amortizing disk reads across a block matters.)
2. **Q4 Full-Attention KV Memory Across Context Lengths**:
   `--kv q4` compresses the **8 full-attention visits** by **6.4×**, while the **40 sliding-window visits** remain fixed FP32 ring buffers (`40 × 1024 × 8 × 128 × 2 × 4 B = 320 MiB`):
   | Context Length | All-FP32 KV | With Q4 Full-KV | Total KV Reduction |
   |---|---:|---:|---:|
   | `1K` | `384 MiB` | `330 MiB` | **-14.1%** |
   | `8K` | `832 MiB` | `400 MiB` | **-51.9%** |
   | `32K` | `2,368 MiB` | `640 MiB` | **-73.0%** |
   | `128K` | `8,512 MiB` | `1,600 MiB` | **-81.2%** |
   Q4 KV is a modest win at 1K context and a major win at 8K–128K long contexts.
3. **Logical Weight Throughput vs. Hardware DRAM Bandwidth**:
   Reported `logical_weight_bw` (`active_weight_bytes × tok/s`) is a **logical weight-consumption rate**, NOT measured memory-controller DRAM bandwidth. Because the 4-layer proxy reuses 4 physical layers across 12 passes (and modern Apple Silicon has large L2/SLC caches), actual DRAM traffic can differ substantially from `logical_weight_bw`. Always interpret against the same-run `./target/inkling bench dram` STREAM Read baseline.
4. **Official 26.4B Active Weight Math & 4-Layer Proxy Differences**:
   On the official 24-layer 3-pass checkpoint (`44 NVFP4 + 4 MXFP8` visits = `1.84 GB` active experts/tok), exact active weight reads per token are **`3.14 GB/tok`** (Q4 dense+LM), **`3.79 GB/tok`** (Q8 dense + Q4 LM), and **`5.55 GB/tok`** (BF16 dense+LM); 2-pass Q4 is `2.44 GB/tok` and 1-pass Q4 is `1.75 GB/tok`. The 4-layer proxy matches total visit counts (`48 / 36 / 24`) but differs from the official 24-layer checkpoint (`36 sliding / 12 full` vs `40 sliding / 8 full`; `48 NVFP4 / 0 MXFP8` vs `44 NVFP4 / 4 MXFP8`; `512` vs `3,072` distinct physical experts; 12× weight reuse vs 1–3×). Synthetic weights also do not reflect real trained MoE routing diversity, expert cache hit rates, batch expert overlap, or DSpark acceptance rates.
5. **Download Size, Resident Weight Size & Peak RSS Are Distinct**:
   The official Hugging Face checkpoint payload is **19.53 GB** (`18.89 GB` language model + `0.64 GB` vision; MTP weights separate). This engine currently runs **text-only** inference; actual process peak RSS additionally includes mmap pages, conversion/scratch buffers, tokenizer structures, KV caches, conv states, and delta rollback snapshots.
6. **Reduced-Pass Quality & End-to-End 100× Goal**:
   Running the standard checkpoint with 1 or 2 passes (vs the separately trained VarLoop research checkpoint) has an unmeasured perplexity/reasoning/coding quality trade-off. Real trained-checkpoint throughput, quality, and any end-to-end 100× claim on Mac hardware remain **unverified** until benchmarked against an identical-precision baseline on a bare-metal 64 GB+ Apple Silicon machine.
