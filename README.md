# blood-inkling

A **100% pure Bloodlang (`v0.0.27`)** CPU inference engine for **Inkling 2 Mini** (`thinkingmachines/Inkling-2-Mini` — 26.4B looped sparse MoE: 24 physical layers (`6 prelude + 12 core × passes + 6 coda` = **24 / 36 / 48** visits for 1 / 2 / 3 passes), native NVFP4 + MXFP8 experts, sliding/full hybrid GQA, BlockAttnRes, MessageGate, short causal convs, and DSpark 3-layer MTP speculative decoding).

Zero C/C++/Rust FFI, zero garbage collector, zero `unsafe` blocks, and compile-time checked zero-allocation in-RAM single-token decode (`@budget(max_heap_allocs: 0)` under `Tasks.Deterministic` with pre-reserved KV capacity; multi-threaded streamed `DecodeWorkerBucket` paths allocate small per-wave temporary expert output vectors).

## Key Engineering Features

- **Multi-Shard Safetensors Loader (`safetensors.blood`)**: Header-only `pread` + mmap loading for both sharded Hugging Face checkpoints (`model.safetensors.index.json`) and single-file `model.safetensors`, with explicit error propagation and POSIX non-zero exit codes on missing/corrupt files.
- **Official Chat Template & Exact Unicode `o200k` BPE Tokenizer (`tokenizer.blood`, `unicode_o200k.blood`)**:
  - Matches the official `chat_template.jinja` verbatim: `<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|><|message_user|><|content_text|>{msg}<|end_message|>` (verified **21/21 = 100%** exact token-ID equality against Hugging Face `AutoTokenizer` across all 7 effort levels `none/minimal/low/medium/high/xhigh/max`).
  - Full 7-branch Unicode `o200k` regex pre-tokenizer backed by an exact 1,317-run table covering all 1,114,112 Unicode scalar values (`U+0000..=U+10FFFF`), plus `model.ignore_merges` support (verified **20/20 = 100%** exact token-ID equality against Rust `tokenizers` on multilingual, emoji, math, Gothic, code, contractions, and punctuation inputs).
  - Byte-buffered `StreamDecoder` prevents UTF-8 corruption on multi-token characters (`🪿 [69959, 123]`, `𝛑 [68961, 249, 239]`, `𐍈 [172, 238, 235, 230]` stream byte-for-byte identically to full-sequence `decode_ids`).
  - Missing or malformed `tokenizer.json` fails loudly with exit code `1` (no silent token substitution).
- **Zero-BCE 4-Row Cache-Line-Packed SIMD Kernels & Barrier Fusion (`kernels.blood`, `quant.blood`)**:
  - **Cache-line-packed 4-row tiles (`packed4`)**: `Q8_32`, `Q4_32`, and `NVFP4` weights pack every 4 output rows into a single contiguous 64-byte/128-byte sequential stream (zero extra RAM), eliminating 4-stream strided prefetcher contention and proving **0 bounds-check traps (`ud2/bce = 0`)** in disassembly across all 6 core inner kernels.
  - **Apple Silicon ARM64 (`Aarch64`)**: 4-row packed 128-bit NEON `i8x16.sdot` + `u8x16.swizzle` (`tbl`) across dense projections, rank-64 `MessageGate`, Batch-8 dense GEMM, and NVFP4 MoE, plus 2-barrier load-balanced NVFP4/MXFP8 MoE scheduling (`moe_experts_balanced_streamed`) for non-divisible core counts (`3/6/10/12/14` P-cores) across both in-RAM and streamed (`mmap`/`ClassLRU`) decode.
  - **x86-64 (`X86_64`)**: Zero-spill 256-bit AVX2 `i16x16.madd` (`vpmaddwd`) + `u8x16.swizzle` + `bias8` zero-subtraction Q4_32, 4-row unpacked NVFP4 (`nvfp4_4rows_madd_inner`), and 4-row hoisted-reduction MXFP8 (`mxfp8_4rows_inner`) aligned bit-exact with 2-tok/4-tok prefill kernels.
  - **Barrier & activation fusion**: 1-barrier fused `QGRS + K + V` (`matvec_qkv_fused_ex`, saving 96 barriers/tok), 1-barrier 3-way parallel `q/k/v` MessageGate (`fused_message_gate_qkv_3x`, deduplicating sliding RMSNorm), and vectorized SIMD `situ_glu_f32x4`, `fast_tanh_f32x4/8`, `mul_sigmoid_inplace`, and `apply_logit_softcap_inplace`.
  - Auto-selected via `std.os.host_arch_raw()` (override with `--simd auto|madd|sdot`).
- **Causal Shared KV, Delta-Slot Speculative Rollback & Q8/Q4 Full-KV (`cache.blood`, `model.blood`)**:
  - `--share-kv` allocates only `num_hidden_layers` caches (real memory savings), overwrites loop slots in-place across passes `p > 0`, and runs strict causal token-by-token batch verification so sequential == batched logits (`< 1e-5`) with zero future-token leakage.
  - Speculative `SpecSnapshot` saves only the `<= batch_len` sliding ring slots that will be overwritten (~2.5 MiB for B=8 on 2 Mini instead of cloning 320 MiB full rings — **128×** less memory traffic).
  - `--kv f32|q8|q4` compresses the 8 full-attention visits **6.4×** in Q4 (while the 40 sliding-window visits stay fixed FP32 rings; see exact total KV savings by context length below).
- **Zero-Copy `mmap` & Single-Barrier Overlapped `ClassLRU` Expert I/O (`--preset quality|low-mem`, `--expert-io mmap|lru`, `--prefill-batch 128`, `cache.blood`, `safetensors.blood`, `kernels.blood`)**:
  - **High-Memory Track (`--preset quality`, provisional default)**: `Q8_32` dense + `Q8_32` LM head + `FP32` loop controllers + `Q8` full-KV + zero-copy `--expert-io mmap` (`open_mmap_normal`, zero anonymous expert heap copy, single full-wave dispatch with `moe_experts_balanced_streamed`) + `--prefill-batch 128` with fused final-token logits (`logits_from = step - 1`).
  - **Low-Memory Track (`--preset low-mem`, or `--preset quality --expert-io lru --expert-cache-mb 2560`)**: Strictly byte-budgeted `2.5 GiB ClassLRU` (`allocated_bytes <= budget_bytes` across mixed `4.27 MiB` NVFP4 & `7.83 MiB` MXFP8 experts) with **single-barrier `DecodeWorkerBucket` I/O–compute overlap** (distributing misses round-robin for `QD=min(misses,threads)` parallel `pread`s with 1 `open` per worker, computing each miss immediately while hot in L2/L3 cache, overlapping RAM-resident hits onto I/O-free threads, and reducing all expert outputs in canonical top-k order so outputs are bit-for-bit invariant across cache states and worker counts), running in **`5.1–5.7 GiB` Peak RSS and `0 MiB` swap** on CPU-only hosts where `llama.cpp`'s MoE cache requires a GPU backend.
  - **Fast Parallel Direct BF16 Loader**: `quantize_dense_q8_32_from_bf16_par` / `quantize_dense_q4_32_from_bf16_par` quantize raw BF16 directly from `mmap0` across threads without allocating a `1.84 GB` FP32 `lm_head` temporary buffer (cutting cold backbone load from `30.1 s → 8.2 s` and warm load to `5.5–11.4 s`).
  - **Widened Coalesced Prefill Kernels**: NVFP4 coalesced batch rows widened from `cm <= 8` to `cm <= 32`, plus bit-exact 4-token/2-token hoisted-reduction coalesced MXFP8 kernels (`mxfp8_coalesced_up_row` / `mxfp8_coalesced_down_row`) and wider dense prefill tiling (`max_cm = 64`).
  - Any `mmap` / `pread` / EOF / truncation error transactionally rolls back KV/conv cache state, unpins all LRU slots, and exits non-zero (zero silent error swallowing).
- **Context-Synced & Lossless DSpark Verification (`dspark.blood`)**:
  - Ingests all newly accepted target context states `[n_ctx, 4*H]` with synced draft RoPE positions, captures only accepted hidden states (never rejected candidates), and implements exact Leviathan/Chen rejection sampling for `temperature > 0` (matching the target sampling distribution, not just greedy argmax).
- **Strict 29/29 Reproducible PyTorch Parity, Diagnostics & Interleaved A/B Harness (`scripts/gen_tiny_ref.py`, `scripts/sweep_prefill.py`, `scripts/bench_medians.py`, `scripts/analyze_real_traces.py`, `scripts/ab_bench.sh`, `main.blood`)**:
  - Committed `tests/fixtures/tiny_parity/` (630 KiB, reproducible via `python3 scripts/gen_tiny_ref.py --preset ci --out tests/fixtures/tiny_parity`) is enforced in CI on `macos-26` ARM64, `ubuntu-24.04` x86-64, and `ubuntu-24.04-arm` ARM64 via `./target/inkling parity tests/fixtures/tiny_parity --strict-quant` (**29/29** strict checks: exact F32 passes 1/2/3, Batch-8/16, `--share-kv`, NVFP4+MXFP8 AVX2/ARM64/cross-ISA/Batch-8/16, tight-budget mixed NVFP4+MXFP8 SSD-streamed 1-tok/Batch-8/Batch-16/Fused-Prefill, Zero-Copy Mmap 1-tok & coalesced full-batch Exact/AVX2, Config A quality default Cross-ISA & Batch-8, Q8 dense+LM+KV, Q4 dense+LM+KV, and production Q4+NVFP4+MXFP8). Missing reference files, non-multiple-of-4 float files, zero-norm/degenerate logits, `NaN`/`Inf`, negative reference scales, or tolerance drops fail with exit code `1`.
  - Zero-overhead diagnostic flags (`--profile` with separate `[Prefill Profile]` & `[Decode Profile]` distinguishing elapsed MoE wave wall time, exposed I/O stalls, and max/sum worker I/O & compute time under overlap; `--trace-routing <csv>`, `--probe-passes <csv>`, `--dump-top1 <csv>`, `--gate-quant q8|f32`, `--prompt-file <path>`, `--token-ids-file <path>`).
  - `./target/inkling bench dram` measures the host's raw 256 MiB STREAM Read DRAM bandwidth ceiling alongside every benchmark, and `run` reports complete `load`, `tok_load`, `tokenize`, `prefill`, `warm_ttft`, `cold_ttft`, inter-token latency (`ms/tok`), and sustained `tok/s`. All benchmark scripts control worker count via `BLOOD_THREADS` and verify the effective worker pool via `./target/inkling info`.

## Cloud-Only Apple Silicon Testing & Profiling (No Local Mac Needed)

### 1. Automatic GitHub Actions Apple Silicon CI & Benchmarks
Every push to `main` (or manual **Actions -> Apple Silicon ARM64 CI & Benchmark -> Run workflow**) runs across `macos-26` ARM64, `ubuntu-24.04` x86-64, and `ubuntu-24.04-arm` ARM64:
- Installs Bloodlang `v0.0.27`
- Runs `blood check`, all unit tests (including `@budget(max_heap_allocs: 0)` on in-RAM single-token Q8/Q4 KV + ARM64 `sdot`, bit-exact 4-row packed Q8/Q4/NVFP4 and parallel direct BF16 quantizer tests, `ensure_wave_pinned` strict byte-budget wave loading, `ClassLRU` single-barrier overlapped decode + bit-exact invariance across cache states and worker counts + error-path unpinning, 4-row unpack-once & overlapped prefill modes across AVX2/ARM64/NVFP4/MXFP8, 8-layer scale `H=128/inter=64/E=8/V=500` cross-ISA/packed4/batch-vs-seq equivalence, parallel Rank-64 Q8 `fused_message_gate_qkv_3x`, wave-pinned tight-budget mixed NVFP4+MXFP8 eviction regression tests, `ClassLRU` hot-expert protection test, shared-KV causality, delta-slot wraparound rollback, atomic streaming error rollback, DSpark RoPE sync & positive-temperature rejection sampling, `llama-perplexity` uint16 KL encoder/scorer + `--chunk-start` offset & non-finite scale rejection, and NaN/Inf/zero-norm parity rejection), and `blood lint` (`0 unwired_export`)
- Builds the native release binary (`./build_macos.sh native` on macOS, `BLOOD_CPU=native` on Linux)
- Runs `./target/inkling parity tests/fixtures/tiny_parity --strict-quant` (all **29/29** PyTorch parity checks enforced!) plus **7/7** explicitly validated negative CLI / missing-ref / NaN / all-zero / trailing-byte exit-code checks (`RC1..RC7`) on all three architectures
- Audits real emitted ARM64 `sdot`, `udot`, `usdot`, `tbl`, and `fmla` opcodes via `otool -tV`
- Benchmarks host `dram` (256 MiB STREAM Read baseline), `tiny`, full-width 4-layer proxy `mini4q4` (`48 / 36 / 24` official visit depths with `median / mean / p95 / min..max`), and `stream`.

### 2. Bare-Metal Cloud Mac (M4 Pro 64 GB / M4 Max) One-Shot Script
On a rented bare-metal Apple Silicon cloud Mac (Scaleway M4 Pro/Max, AWS EC2 Mac, OakHost, MacStadium), run one command over SSH:

```bash
# Synthetic 4-layer proxy + ARM64 SIMD audit + SSD streaming only (no HF download)
./scripts/cloud_mac_profile.sh --skip-download

# First real CPU comparison on a Mac with at least 15 GiB of memory
./scripts/cloud_mac_profile.sh --download-model --core-only

# Matched real 26.4B E2E head-to-head vs pinned llama.cpp (verified BLOOD_THREADS, identical prompt IDs via llama-tokenize,
# verified token counts, child peak RSS, host swapout counters, separate --profile & macOS sample, plus supplementary llama-bench CPU/Metal)
./scripts/cloud_mac_profile.sh --download-model --compare-llama
```

### First run and recovery

Install Xcode Command Line Tools, CMake and Python 3.9+ before starting. Export `HF_TOKEN` only if needed.
The two weight files use 37.15 GB combined. Leave extra space for downloads, tools, builds and reports.
The default downloads use pinned Hugging Face revisions for [Inkling](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c) and [GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/tree/0bdc580634ceac4c4d921f452777bf44228de9af).
The script checks file sizes and SHA-256 hashes before timing. A custom `--model-repo` records local digests without claiming official weight identity.

`--core-only` selects llama.cpp CPU and Blood Config A at 128+32 (8192 MiB cache) and 1024+256 (6912 MiB).
One prime and three measured rounds per pair give 16 generations. This mode skips supplementary CPU/Metal microbenchmarks and profiling.
Override the defaults with `--shapes` or `--repeats`. The full matrix remains available through `--compare-llama`.

After an interruption, repeat the same command with `--resume` and the printed JSONL path, for example

```bash
./scripts/cloud_mac_profile.sh --download-model --core-only --resume reports/REPLACE_WITH_RUN.jsonl
```

Keep the original checkout, binaries, model files and manifest on the same machine. Use the same path spelling.
Each validated trial is saved atomically. Resume rechecks file digests, run settings, trial order and raw counters,
then runs the remaining trials. A failed validation writes a separate `.failed.json` file. A new Markdown report
includes reused results. Supplementary profiling and microbenchmarks are outside the checkpoint.
Resuming after a pause can change cache warmth. Repeat uninterrupted for final timing claims.

### Reading the matched benchmark

The script writes a Markdown report and a JSONL record for each trial in `reports/`.
Use Python 3.9 or later. For pre-downloaded weights pass `--model-dir DIR --compare-llama --llama-gguf FILE`.
Each CLI starts a fresh process. The first round primes the filesystem cache. Later rounds can still incur page faults.

- **First output** measures process launch to the first generated stdout byte. It includes loading and output buffering. Internal engine timing remains in the logs.
- **Stream t/s** divides post-first token count by the observed time from first to last generated byte. A single read yields `unknown`. Buffering can affect this estimate. Use paired wall time for the primary comparison. Engine-specific timers are diagnostic.
- **Text matches** counts exact output bytes shared with the paired greedy llama.cpp completion. Evaluate task quality separately.
- The runner checks prompt and generation counts, post-first steps, worker counts, Blood's actual prompt hash, pass count, quantization, prefill and cache settings, and llama.cpp context and CPU flags. Early EOS or missing counters invalidate the fixed-length comparison. Use at least two prompt tokens and two generated tokens.
- The summary compares paired wall times within each round. It excludes primes from timing medians and includes them in peak RSS. The limit is 12,000,000,000 bytes. Host swapouts cover the entire machine. A zero delta cannot establish a process's swap footprint.
- Matched runs use the CPU. Metal numbers from `llama-bench` are separate microbenchmarks. Output length equality alone says nothing about model quality.

Run the measurement tests with `python3 -B -m unittest discover -s scripts -p 'test_mac_trials.py'`.

### Sliding KV storage for a single request

For ordinary `run` calls, each sliding cache reserves `min(window, prompt_tokens + max_tokens)` positions.
The trained attention window is unchanged. Speculative decoding, shared KV and reusable caches keep the full window.
The official three-pass configuration uses 40 sliding visits, each storing K and V for 8 heads of 128 FP32 values per position.

| Prompt + generation limit | Previous sliding storage | Bounded sliding storage |
|---|---:|---:|
| 128 + 32 | 320 MiB | 50 MiB |
| 128 + 128 | 320 MiB | 80 MiB |
| 512 + 128 | 320 MiB | 200 MiB |
| 1024 + 256 | 320 MiB | 320 MiB |

These are allocated vector sizes. Resident memory depends on touched pages, allocator behavior and the rest of the model. Earlier benchmarks below predate this change.

## Real Trained 26.4B Checkpoint Evaluation (`thinkingmachines/Inkling-2-Mini`)

Tested directly against the official SHA-256 verified `19.53 GB` safetensors checkpoint (`model-00001-of-00001.safetensors`, SHA-256 `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1`) and mainline **`llama.cpp` (`328e4c9`, CPU-only)** running official `ggml-org/Inkling-2-Mini-GGUF/Inkling-2-Mini-NVFP4.gguf` (`16.42 GiB` / `17.63 GB`) on a 4-vCPU Intel Xeon AVX2+FMA VM (`15 GiB` RAM + `8 GiB` swap, host STREAM Read `17.2–29.4 GB/s`, block device `vda` with `8192 KiB` kernel readahead delivering `411.5 MB/s` cold `QD=1` / `871.2 MB/s` `QD=4` burst vs `~167 MB/s` sustained cold `dd`).

### 0. Head-to-Head CPU Baseline vs Mainline `llama.cpp` (`4T`, Standard 3-Pass Checkpoint, `temp=0.0`)

- **Exact WikiText-2 Token-ID Parity**: Verified **`20,480 / 20,480` (`100.000%`, `0` mismatches)** identical token IDs between Blood-Inkling's pure Bloodlang `o200k` tokenizer and `llama.cpp` across all `40 × 512` WikiText-2 chunks.
- **Independent Official PyTorch FP32 Validation (`scripts/validate_bf16_ref_pytorch.py`, `transformers 5.27.1` `Inkling2LoopForCausalLM` streaming real 26.4B weights, `n_ctx=32`, `15` scored pos, full `200,058`-vocab logits)**:
  - *Qualification*: This independent PyTorch FP32 reference covers `15` scored positions (`15/15` vs `14/15` is a 1-position difference, and Config A's `41.4433` PPL is slightly higher than `llama.cpp`'s `40.9310`). Config A demonstrates **encouraging quality preservation** at this sample size, pending a larger independent BF16/FP32 reference evaluation.

| Engine / Config (vs Official PyTorch FP32, `PPL = 40.8344`) | PPL | `ln(PPL/base)` | Mean KLD | Same Top-1 | `Δp` RMS |
|---|---:|---:|---:|---:|---:|
| **Blood Exact BF16 (`--dense bf16 --lm-head bf16 --gate-quant f32 --kv f32 --exact-moe`)** | **`40.8344`** | **`-0.000002`** | **`-0.000004 ± 0.000004`** | **`100.00% (15/15)`** | **`0.0005%`** |
| **Blood Config A (Current: `Q8 dense + Q8 LM + FP32 ctrl + Q8 KV`)** | `41.4433` | `+0.01480` | `0.002643 ± 0.001087` | `100.00% (15/15)` | `0.540%` |
| **Official `llama.cpp` NVFP4 (`Inkling-2-Mini-NVFP4.gguf`)** | `40.9310` | `+0.00236` | `0.00303 ± 0.00147` | `93.33% (14/15)` | `0.506%` |
| **Blood 4-Chunk BF16 Ref (`fast_sdot=true`, Q8_16 MoE acts)** | `39.8645` | `-0.02404` | `0.007355 ± 0.003721` | `93.33% (14/15)` | `0.427%` |
| **Blood Config B (Current Low-Mem `Q4 dense + Q4 LM + Q8 ctrl + Q4 KV`)** | `36.3438` | `-0.11653` | `0.075148 ± 0.033648` | `80.00% (12/15)` | `3.702%` |

- **4-Chunk WikiText-2 Full-Logit KL Evaluation (`4 × 512`, `1,020` scored positions, `first=256`, `n_vocab=200,058`, `token_hash=0x4b95ba2b34648569`, context reset per chunk, binary `llama-perplexity` `_logits_` format)**:
  - *Transparency note*: The shared 4-chunk reference (`blood_bf16_4c.logits`, `base PPL = 6.5291`) uses BF16 dense/LM + FP32 controllers/KV with `fast_sdot=true` (Q8_16 MoE activations) because scalar `--exact-moe` exceeded the VM's 10-minute per-command limit (`Inkling-2-Mini-BF16.gguf` is `52.2 GB`). Because Blood Config A shares Q8_16 MoE activations with `blood_bf16_4c.logits`, treat this as encouraging internal consistency alongside the 15-position independent PyTorch FP32 check above; full `40 × 512` evaluation against an independent FP32/BF16 reference is deferred to a higher-RAM/multi-core machine.

| Engine / Config (4-Chunk Shared `blood_bf16_4c.logits`, `1,020` pos) | PPL (`base=6.5291`) | `ln(PPL/base)` | Mean KLD | Same Top-1 | `Δp` RMS |
|---|---:|---:|---:|---:|---:|
| **Official `llama.cpp` NVFP4 (`llama-perplexity --kl-divergence`)** | `6.6082 ± 0.5233` | `+0.01205` | `0.003200 ± 0.000479` | **`98.14% (1001/1020)`** | `1.461%` |
| **Blood Config A (`Q8 dense + Q8 LM + FP32 ctrl + Q8 KV`)** | `6.6040` | `+0.01140` | `0.002291 ± 0.000182` | `97.25% (992/1020)` | `1.250%` |
| **Blood Config B (Low-Mem `Q4 dense + Q4 LM + Q8 ctrl + Q4 KV`)** | `6.7322` | `+0.03064` | `0.023892 ± 0.001257` | `92.94% (948/1020)` | `4.493%` |

- **Head-to-Head CPU-Only Performance (`scripts/bench_head_to_head.py`, verified identical `128`-token WikiText-2 prompt -> `32` generated tokens, `4T`, `ctx=1024`, `passes=3`, `temp=0.0`)**:
  - *Note*: Cold runs explicitly evict the model file(s) from the Linux OS page cache via `posix_fadvise(POSIX_FADV_DONTNEED)`. Canonical `llama-bench` (`-t 4 -ngl 0 -r 2`): `pp128 = 4.49 ± 0.71 t/s`, `pp512 = 5.33 ± 0.13 t/s`, `tg32 = 2.04 ± 0.07 t/s`, `Peak RSS = 13,822 MiB`, `Swap = 180 MiB`, `DiskRead = 46.14 GB`.

| Regime & Engine | Cold / Warm | Wall | Cold TTFT | Warm TTFT | Prefill (`pp`) | Decode (`tg`) | Peak RSS | Peak Swap | Physical Disk Read |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Unrestricted** — `llama.cpp` NVFP4 (`16.4 GiB` GGUF) | Cold | `135.9 s` | `116.2 s` | `66.3 s` | `1.93 t/s` | `1.57 t/s` | `14,959 MiB` | `453 MiB` | `32.61 GB` |
| **Unrestricted** — `llama.cpp` NVFP4 | Warm | **`102.1 s`** | **`82.5 s`** | **`63.6 s`** | **`2.01 t/s`** | `1.58 t/s` | `14,634 MiB` | `235 MiB` | `20.49 GB` |
| **Unrestricted** — Blood **Config A** (`Q8 + FP32 ctrl + Q8 KV`, `10 GiB`) | Cold | `180.7 s` | `164.3 s` | `137.5 s` | `0.90 t/s` | **`2.14 t/s`** | `12,051 MiB` | `1,988 MiB` | `17.23 GB` |
| **Unrestricted** — Blood **Config A** (`10 GiB`, 32/32 exact tokens == `llama.cpp`) | Warm | `120.6 s` | `107.8 s` | `88.8 s` | `1.40 t/s` | **`2.61 t/s`** (**1.65×**) | `12,638 MiB` | **`0 MiB`** | `18.25 GB` |
| **Unrestricted** — Blood **Config B** (`Q4 + Q8 ctrl + Q4 KV`, `10 GiB`) | Cold | `153.9 s` | `142.0 s` | `112.3 s` | `1.10 t/s` | **`2.81 t/s`** (**1.79×**) | `12,026 MiB` | **`0 MiB`** | `18.13 GB` |
| **Unrestricted** — Blood **Config B** (`10 GiB`) | Warm | `112.7 s` | `100.0 s` | `76.3 s` | `1.70 t/s` | **`2.63 t/s`** (**1.66×**) | `12,026 MiB` | **`0 MiB`** | `16.69 GB` |
| **Constrained (`2.5 GiB ClassLRU`)** — `llama.cpp` `--moe-cache-mib 2560` | — | *FAILS* | — | — | — | — | — | — | *`MoE cache requires a GPU backend`* |
| **Constrained (`2.5 GiB ClassLRU`)** — Blood **Config A** | Cold / Warm | `188.1 / 133.4 s` | `165.6 / 109.8 s` | `145.0 / 86.1 s` | `0.90 / 1.50 t/s` | `1.40 / 1.33 t/s` | **`5,502 MiB`** | **`0 MiB`** | `30.5 / 21.0 GB` *(75.5 GB logical `pread`)* |
| **Constrained (`2.5 GiB ClassLRU`)** — Blood **Config B** | Cold / Warm | `180.5 / 119.3 s` | `161.8 / 100.8 s` | `138.1 / 77.3 s` | `0.90 / 1.70 t/s` | **`1.68 / 1.71 t/s`** | **`4,896 MiB`** | **`0 MiB`** | `28.3 / 21.6 GB` *(75.1 GB logical `pread`)* |

- **Real 26.4B Per-Component Decode Profile (`--profile`, avg over 23 decode tokens)**:

| Component | Config A `2.5 GiB` (`715.3 ms/tok`) | Config A `10 GiB` (`363.7 ms/tok`) | Config B `2.5 GiB` (`576.3 ms/tok`) | Config B `10 GiB` (`362.1 ms/tok`) |
|---|---:|---:|---:|---:|
| **MoE Expert I/O (SSD/LRU)** | **`363.6 ms (50.8%)`** | `27.9 ms (7.7%)` | **`245.6 ms (42.6%)`** | `38.1 ms (10.5%)` |
| **MoE Expert Compute** | `202.5 ms (28.3%)` | **`191.1 ms (52.5%)`** | `205.7 ms (35.7%)` | **`200.7 ms (55.4%)`** |
| **Attn Projections (QKV+O)** | `75.2 ms (10.5%)` | **`72.9 ms (20.0%)`** | `63.6 ms (11.0%)` | **`61.2 ms (16.9%)`** |
| **Attention Core (GQA+KV)** | `23.6 ms (3.3%)` | `22.2 ms (6.1%)` | `23.6 ms (4.1%)` | `23.1 ms (6.4%)` |
| **LM Head (200K vocab)** | `18.5 ms (2.6%)` | `17.6 ms (4.8%)` | `12.7 ms (2.2%)` | `13.2 ms (3.7%)` |
| **MessageGate Controllers** | `18.4 ms (2.6%)` *(FP32)* | `17.8 ms (4.9%)` *(FP32)* | `11.5 ms (2.0%)` *(Q8)* | `11.4 ms (3.1%)` *(Q8)* |
| **Router + ShortConvs + Norms** | `11.1 ms (1.6%)` | `10.6 ms (3.0%)` | `11.2 ms (1.9%)` | `10.8 ms (3.0%)` |

### 0b. Step 2 Prefill Optimization, Batch Sweep (`8..128`) & Controlled `r=3` Medians (`scripts/sweep_prefill.py`, `scripts/bench_medians.py`)

- **Root Cause of Step 1's `120.6 s` vs `87.7 s` Warm-Run Variance**: `Blood Config A 10 GiB ClassLRU` allocated `2.6 GiB` backbone + `10.0 GiB` anonymous expert heap = `12.6 GiB` anonymous RSS on this `15.6 GiB` VM, leaving only `~2.4 GiB` for Linux's OS page cache. Each `10 GiB` run evicted `model-00001-of-00001.safetensors` (`19.53 GB`) from page cache and freed its anonymous heap on exit, forcing consecutive "warm" runs to physically re-read `17.5–18.2 GB` (`120–145 s`); the `87.7 s` outlier followed a `2.5 GiB` run (`5.5 GiB` RSS) that left `~9.5 GiB` hot in OS page cache.
- **Step 2 Profile-Driven Optimizations**:
  1. **Fused final prefill token (`logits_from = step - 1`)** + separate `[Prefill Profile]` & `[Decode Profile]` telemetry.
  2. **Parallel direct BF16 → packed `Q8_32`/`Q4_32` loader** reading from `mmap0` (eliminates the `1.84 GB` FP32 `lm_head` temp allocation; cold load `30.1 s → 8.2 s`, warm load `5.7–11.4 s`).
  3. **High-Memory Track (`--preset quality --expert-io mmap`, default)**: zero-copy `mmap` expert weights (`open_mmap_normal`), eliminating anonymous expert heap duplication and `pread` copies.
  4. **Low-Memory Track (`--preset low-mem --expert-io lru --expert-cache-mb 2560`)**: multi-threaded wave-pinned `pread` (`ExpertLruCache.ensure_wave_pinned`, 1 `open` per worker, strict `allocated_bytes <= budget_bytes`).
  5. **Widened coalesced prefill kernels**: NVFP4 coalesced batch rows `cm <= 8 → cm <= 32`, bit-exact 4-token/2-token coalesced MXFP8 kernels (`mxfp8_coalesced_*`), and dense batch tiling `max_cm = 64`.
- **Real 26.4B Prefill Batch Sweep (`128` prompt tokens + `32` generated tokens, `4T`, `3 passes`, `temp=0.0`)**:
  - Pre-Step 2 baseline (`Config A 10 GiB ClassLRU`, `B=8`): `WarmTTFT = 87.6–120.4 s` (`1.10–1.50 t/s`), `MoE Expert I/O = 56.4–90.1 s (65–75%)`, `MoE Expert Compute = 22.4–23.0 s`, `Wall = 141.5–183.0 s`; at `B=64`: `WarmTTFT = 80.1 s` (`1.60 t/s`), `MoE Expert I/O = 53.5 s (66.8%)`, `MoE Expert Compute = 19.4 s`, `Wall = 107.9 s`.

| Track & Preset | Batch (`B`) | Load | Warm TTFT | Prefill (`pp`) | Decode (`tg`) | Total Wall | Dist. Experts | Reuse | PhyRd | Peak RSS | Swap | Exact Output (`OutEq`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **High-Mem** (`quality`, `mmap`, cold) | `64` | `8.19 s` | `82.65 s` | `1.50 t/s` | `1.66 t/s` | `110.2 s` | `6,806` | `7.22×` | `28.76 GB` | `12,226 MiB` | `1,986 MiB` | `YES` |
| **High-Mem** (`quality`, `mmap`, warm) | `8` | `11.42 s` | `70.09 s` | `1.80 t/s` | `2.03 t/s` | `97.5 s` | `22,559` | `2.18×` | `27.40 GB` | `11,909 MiB` | `873 MiB` | `YES` |
| **High-Mem** (`quality`, `mmap`, warm) | `16` | `17.01 s` | `55.65 s` | `2.30 t/s` | `2.49 t/s` | `85.9 s` | `16,242` | `3.03×` | `24.89 GB` | `11,733 MiB` | `898 MiB` | `YES` |
| **High-Mem** (`quality`, `mmap`, warm) | `32` | `9.06 s` | `67.43 s` | `1.90 t/s` | `2.19 t/s` | `91.5 s` | `10,953` | `4.49×` | `20.89 GB` | `11,746 MiB` | `1,478 MiB` | `YES` |
| **High-Mem** (`quality`, `mmap`, warm) | `64` | `8.58 s` | `45.65 s` | `2.80 t/s` | `1.20 t/s` | `80.9 s` | `6,806` | `7.22×` | `22.63 GB` | `12,261 MiB` | `1,004 MiB` | `YES` |
| **High-Mem** (`quality`, `mmap`, warm) | **`128`** | `9.88 s` | **`27.38 s`** | **`4.70 t/s`** | `1.13 t/s` | **`65.4 s`** | **`3,964`** | **`12.40×`** | **`15.44 GB`** | `12,918 MiB` | `530 MiB` | **`YES`** *(6/6)* |
| **Low-Mem** (`low-mem`, `2.5G ClassLRU`, warm) | `8` | `11.08 s` | `77.74 s` | `1.60 t/s` | `1.70 t/s` | `107.8 s` | `22,644` | `2.17×` | `39.73 GB` | `5,182 MiB` | **`0 MiB`** | `YES` |
| **Low-Mem** (`low-mem`, `2.5G ClassLRU`, warm) | `64` | `6.04 s` | `55.13 s` | `2.30 t/s` | `1.31 t/s` | `85.5 s` | `6,830` | `7.20×` | `18.67 GB` | `5,262 MiB` | **`0 MiB`** | `YES`* *(fixed Step 3)* |
| **Low-Mem** (`low-mem`, `2.5G ClassLRU`, warm) | **`128`** | **`5.95 s`** | **`31.86 s`** | **`4.00 t/s`** | `1.46 t/s` | **`59.6 s`** | **`3,977`** | **`12.36×`** | **`15.31 GB`** | **`5,147 MiB`** | **`0 MiB`** | **`YES`** *(== B=8)* |

  - At `B=128`, `[Prefill Profile]` on Low-Mem `2.5 GiB ClassLRU` dropped **MoE Expert I/O** from `47.79 s` (`B=8`) → **`10.03 s`** (**`4.77×` I/O reduction**), making compute (`14.19 s`, `44.6%`) larger than I/O (`31.5%`) even under strict 2.5 GiB streaming; on High-Mem `mmap` `B=128`, MoE Expert Compute + zero-copy fault took `20.56 s` (`75.1%`), Attn Projs `3.30 s` (`12.1%`), and Attention Core `1.41 s` (`5.1%`). `--prefill-batch 128` is now the default for both presets.

- **Same-Session Bracketed Head-to-Head (`llama.cpp NVFP4 328e4c9` vs Blood-Inkling, 4 vCPU Intel Xeon @ 2.30 GHz, 15 GiB RAM, `BLOOD_THREADS=4` verified, `128` verified identical prompt tokens + `32` generated tokens, `3 passes`, `temp=0.0`, NO `--profile` during timed runs)**:
  - `llama.cpp` was run **both before (`pre`) and after (`post`)** Blood in the same uninterrupted session to bound cloud VM storage drift:

| Engine / Preset (`B=128` for Blood) | Track | Warm Wall Median (`min..max`) | Warm TTFT | Prefill (`pp`) | Decode (`tg`) | Peak RSS | Max Swap | PhyRd |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`llama.cpp` NVFP4 (`pre`, `n=2`)** | High-Mem (`mmap`) | `89.1 s` (`80.7..97.5`) | `41.87 s` | `3.13 t/s` | `1.21 t/s` (`1.19..1.22`) | `15,359 MiB` | `369 MiB` | `17.05 GB` |
| **`llama.cpp` NVFP4 (`post`, `n=2`)** | High-Mem (`mmap`) | `97.0 s` (`63.1..130.9`) | `39.41 s` | `3.41 t/s` | `1.66 t/s` (`1.65..1.67`) | `15,386 MiB` | `436 MiB` | `17.84 GB` |
| **`llama.cpp` NVFP4 (`combined`, `n=4`)** | High-Mem (`mmap`) | **`89.1 s`** (`63.1..130.9`) | `41.60 s` | `3.15 t/s` | **`1.44 t/s`** (`1.19..1.67`) | `15,378 MiB` | `436 MiB` | `17.84 GB` |
| **Blood Config A (`quality`, `mmap`, `n=2`)** | High-Mem (`mmap`) | `80.6 s` (`76.4..84.8`) | `40.23 s` | `3.30 t/s` | `1.15 t/s` (`0.74..1.56`) | `11,730 MiB` | `1,446 MiB` | `19.07 GB` |
| **Blood Config A (`quality`, `2.5G ClassLRU`, `n=2`)** | **Low-Mem Quality** | **`74.5 s`** (`64.8..84.1`, **`-16.4%`**) | **`36.88 s`** | **`3.55 t/s`** | `1.08 t/s` (`0.87..1.30`) | **`5,682 MiB`** (`-63%`) | **`0 MiB`** | `21.39 GB` |
| **Blood Config B (`low-mem`, `2.5G ClassLRU`, `n=2`)** | **Low-Mem Fast** | **`68.6 s`** (`62.6..74.6`, **`-23.0%`**) | `38.00 s` | `3.45 t/s` | `1.32 t/s` (`1.19..1.45`) | **`5,133 MiB`** (`-67%`) | **`0 MiB`** | `20.55 GB` |
| **Blood Config A (`quality`, `10G ClassLRU`, `n=2`)** | **DRAM-Resident** | **`61.9 s`** (`56.7..67.1`, **`1.44×`**) | `38.01 s` | `3.40 t/s` | **`2.06 t/s`** (`2.06..2.06`, **`1.43×`**) | **`12,705 MiB`** (`-17%`) | **`0 MiB`** | **`14.34 GB`** |

  - *Separate same-session `--profile` breakdown (`128` prefill + `16` decode)*:
    - **Prefill (`34.6–38.8 s`)**: `MoE Expert I/O = 14.0–17.0 s (40.4–43.8%)` + `MoE Expert Compute = 14.1–15.2 s (39.1–40.6%)` = **`~81–83%` of TTFT** (currently 1-row-at-a-time coalesced kernel with serialized I/O and compute -> **#1 TTFT optimization target**).
    - **Decode DRAM-resident (`blood-a-10g`, `97.1%` hits, `2.42 tok/s`, `403 ms/tok`)**: `MoE Experts = 250.95 ms (62.2%; Max Worker Compute = 198.79 ms, Exposed I/O+Sync upper bound = 52.16 ms)` + `Attn Projections = 76.57 ms (19.0%)` + `Attn Core = 24.33 ms (6.0%)` + `MessageGate = 18.55 ms (4.6%)` + `LM Head = 17.58 ms (4.4%)`.
    - **Decode Low-Mem (`blood-a-2.5g`, `69.5%` hits, `1,108 ms/tok`)**: `MoE Experts = 944.34 ms (85.3%; Exposed I/O+Sync upper bound = 703.19 ms [63.5%], Max Worker I/O = 780.42 ms, Max Worker Compute = 241.14 ms)`.

### 0c. Step 3 Decode Throughput Optimization, Canonical Determinism & Same-Session Paired A/B

1. **Single-barrier `DecodeWorkerBucket` I/O–compute overlap (`cache.blood`, `kernels.blood`)**: Replaces two-pass wave loading with `min(n_threads, wave_len)` per-thread buckets inside one parallel barrier (`QD = min(n_misses, n_threads)` parallel `pread`s with 1 `open` per I/O worker, immediate L2-hot miss compute, greedy hit overlap on I/O-free threads, and post-barrier reduction in canonical `0..wave_len` top-k order).
   - **Same-Session Interleaved Paired A/B (`blood-a-2.5g`, `BLOOD_THREADS=4`, `CachedBefore = 9.6–9.9 GiB`, `PhyRd = 21.1 GB`, `n=2` interleaved rounds `A1/B1/A2/B2`)**:
     - `785b566`: Warm Wall **`58.63 s`** (`57.48 / 59.77 s`), Warm TTFT **`28.43 s`** (`30.02 / 26.83 s`), Decode **`23.90 s`** (**`1.31 t/s`**, `1.46 / 1.17 t/s`).
     - **Step 3**: Warm Wall **`55.14 s`** (`56.04 / 54.23 s`, **`-3.49 s / -6.0%`**), Warm TTFT **`28.91 s`** (`30.08 / 27.74 s`, unchanged — confirming the earlier cross-session `46.73 -> 29.07 s` TTFT shift was VM storage variability), Decode **`19.72 s`** (**`1.57 t/s`**, `1.59 / 1.55 t/s`, **`+19.8%` / `-17.5%` decode time**, faster in both paired rounds).
   - **Qualified overlapped `[Decode Profile]` accounting**: Reports elapsed wave wall time separately from `MoE Exposed I/O+Sync` (`upper bound = wall - max_worker_comp`, which includes thread dispatch, barrier synchronization, and canonical post-barrier reduction overhead in addition to exposed I/O stalls), `MoE Max Worker I/O`, and `MoE Max Worker Compute` (both max and thread-summed). Because different workers can dominate I/O vs compute, `wall - max_worker_comp` is an upper bound on exposed I/O rather than pure I/O stall alone.
2. **Bit-Exact Real-Model Unrounded Logit Verification (`--dump-logits`)**:
   - Canonical top-k reduction across `DecodeWorkerBucket` and `moe_experts_balanced_streamed` passed `0/64` differing elements under `ExpertCachePolicy.ClassLru` across `BLOOD_THREADS=1, 3, 4, 6` and `2/4` vs `4/4` cache hits in unit test #32.
   - On the **real 26.4B trained checkpoint** dumping **unrounded raw IEEE-754 `f32` logits** (`200,058` vocab entries per step via `--dump-logits`):
     - Single-token decode (`5` rows × `200,058` = `1,000,290` raw `f32`s): **`0 / 1,000,290` differing bits (`max_abs = 0.000000000000e+00`)** for **both** `4T 2.5G ClassLRU` vs `2T 2.5G ClassLRU` **and** `4T 2.5G ClassLRU` vs `4T 10G ClassLRU`.
     - Batched prefill (`B=128`, `24` prompt + `4` decode = `800,232` raw `f32`s): **`0 / 800,232` differing bits (`max_abs = 0.000000e+00`)** across `2.5G` vs `10G ClassLRU` at fixed thread count (`4T`). *(Multi-token batch prefill `step > 1` intentionally uses worker-strided accumulation in `moe_streamed_wave_dispatch_*` across `n_threads`, yielding standard `~6e-6` F32 reduction-order differences if thread count changes mid-batch.)*
3. **2-barrier load-balanced streamed MoE (`moe_experts_balanced_streamed`) & 4-row NVFP4/MXFP8**: Splits `top_k = 8` expert rows across all CPU cores on non-divisible Apple Silicon P-core counts (`3/6/10/12/14` cores), and unifies hoisted `f32x8` group-32 reduction across all MXFP8 single-token and batched kernels (resolving the Step 2 `low-mem B=64` 1-digit discrepancy so `B=64` now matches `B=8` and `B=128` `100%` identically).
4. *Honest hardware caveat*: On this `15.6 GiB` 4-vCPU VM, both `19.53 GB` safetensors and `17.63 GB` GGUF exceed RAM, so `mmap` runs suffer kernel paging/swap (`15.4 GiB` RSS / `436 MiB` swap for `llama.cpp`, `11.7 GiB` RSS / `1.4 GiB` swap for Blood `mmap`), whereas bounded `ClassLRU` fits cleanly with `0 MiB` swap. Establishing a trustworthy real 26.4B Apple Silicon baseline against pinned `llama.cpp` (`328e4c9`) on physical hardware is the immediate next step via `./scripts/cloud_mac_profile.sh --download-model --compare-llama`.

### 0d. Option A Optimization Cycle — Mac Streaming Recovery, 4-Way Prefill Ablation, Strict `<= 12 GB` Sweep & Sustained H2H (`scripts/bench_option_a.py`)

1. **Part A — Apple Silicon Streaming Regression Bisect & Provisional Recovery (`macos-26`, virtual M1, 3 cores, 7 GB RAM, same-host interleaved 3-round A/B)**:
   - 5-revision same-host bisect (Run `53085991269`) isolated the `9c6cb55 -> ba463e5` streaming regression (`157.15 -> 175.04 ms/tok`, `-10.2%`) to per-wave `out_e` heap allocations introduced in `092cdf3`.
   - **Fixes**: Commit `a5ea369` (reusable `MoeBalancedScratch.dec_outs` pool + `f32x8` SIMD canonical reduction) + Commit `864c4d3` (persistent borrowed `std.os.Fd` + EWMA adaptive `miss_weight`) + Commit `c692ce8` (4-row unpack-once NEON `sdot` prefill + overlapped prefill wave executor).
   - **Same-host 4-way A/B (Run `53092615410`, 3 interleaved rounds, `STREAM = 43.3–44.7 GB/s`, `otool -tV`: `sdot=301, udot=0, usdot=0, tbl=90, fmla=1242`) — *provisional***:
     - `9c6cb55`: `[R1: 233.83, R2: 274.91, R3: 172.32]` -> median **`233.83 ms/tok` (`4.28 tok/s`)**
     - `ba463e5`: `[R1: 256.82, R2: 176.65, R3: 214.38]` -> median **`214.38 ms/tok` (`4.66 tok/s`)**
     - `a5ea369` (A1): `[R1: 188.19, R2: 188.79, R3: 176.24]` -> median **`188.19 ms/tok` (`5.31 tok/s`)** *(won 2/3 paired rounds vs `9c6cb55`: R1 & R2; lost R3 by 3.9 ms)*
     - `c692ce8` (A1+A2+Part B): `[R1: 237.10, R2: 192.32, R3: 172.94]` -> median **`192.32 ms/tok` (`5.20 tok/s`)** *(**provisional**: although the 3-round median is 21.6% faster than `9c6cb55`'s median due to `9c6cb55`'s R2 hypervisor spike, `c692ce8` lost 2/3 paired rounds against `9c6cb55` [R1 `237.10 vs 233.83 ms`, R3 `172.94 vs 172.32 ms`]; physical bare-metal Apple Silicon confirmation is required).*

2. **Part B — 4-Way Controlled MoE Prefill Ablation & Unrounded Logit Verification (Real 26.4B Config A, `128p`, `2.5 GiB ClassLRU`, `BLOOD_THREADS=4`)**:
   - **Unrounded IEEE-754 `f32` logit checks (`--dump-logits`, `200,058` vocab floats/row, `0` non-finite)**:
     - `overlap` vs `base` (`16p`, `1T`, `mmap`, `1 pass`): **`0 / 200,058` differing bits (`max_abs = 0.000000e+00`)** — exact bit-identity when summation order matches.
     - `both` vs `overlap` (`16p`, `1T` & `4T`, `3 passes`): **`max_abs = 7.63e-6`, `cos = 1.000000000`**, `1/1` top-1 (4-row NVFP4 is bit-exact; MXFP8 differs by `~7.6e-6` FP32 reassociation).
     - Full `128p + 4g` (`4T`, `3 passes`, `6,144` MoE routing choices): **`4/4` (`100%`) top-1 agreement** across all 4 modes (`cos = 0.999818–0.999999`); the `0.19–0.43` max logit delta under LPT vs strided reduction matches unmodified `base 4T vs base 1T` (`0.472`, `cos = 0.999810`) from FP32 addition-order near-tie router flips.
   - **Interleaved 4-way ablation (`128p + 16g`, `1` prime + `2` interleaved reversed rounds, NO `--profile`) + separate `--profile` breakdown**:

| `--prefill-mode` | Med. Warm TTFT | TTFT Speedup | Prefill (`pp`) | Med. Wall (`128p+16g`) | Separate `--profile` MoE Elapsed | Max Worker Compute | Exposed I/O+Sync (upper bound) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`base`** (1-row, serial I/O) | `29,380.9 ms` | `1.000×` | `4.35 t/s` | `47.70 s` | `20,837.1 ms` (`8.89s` I/O + `11.94s` comp) | `11,943.0 ms` | `8,894.1 ms` (serial I/O) |
| **`4row`** (4-row unpack-once alone) | `23,899.4 ms` | **`1.229×`** | `5.35 t/s` | `43.95 s` | `17,497.8 ms` (`8.37s` I/O + `9.13s` comp) | **`9,128.9 ms`** (`1.31×`) | `8,368.9 ms` (serial I/O) |
| **`overlap`** (single-barrier I/O+LPT+FD+scratch alone) | `21,420.9 ms` | **`1.372×`** | `6.00 t/s` | `38.33 s` | `14,920.7 ms` | `10,800.5 ms` | **`4,120.3 ms`** (`-53.7%`) |
| **`both`** (default: combined) | **`19,668.6 ms`** | **`1.494×`** | **`6.55 t/s`** | **`35.84 s`** (`-24.9%`) | **`14,188.7 ms`** (`1.47×`) | **`8,344.0 ms`** (`1.43×`) | `5,844.7 ms` |

3. **Part C — Expert-Cache Budget Sweep vs Strict `12,000,000,000` Bytes (`11,444.09 MiB`) RAM Target (Real 26.4B Config A, `128p + 32g`, `4T`, `ClassLRU`, `1` prime + `2` warm trials)**:

| Expert Cache Budget | Max Peak RSS (Exact Bytes, All Trials) | Max Peak RSS (MiB) | `<= 12 GB` (`12e9 B`)? | Max Swap | LRU Hit % | Med. Warm TTFT | Med. Warm Decode (`tg`) | Med. Warm Wall | Phys Disk Read |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| **`8.0 GiB` (`8192 MiB`)** | **`11,758,239,744 B`** | `11,213.5 MiB` | **YES (`-242 MB`)** | **`0.0 MiB`** | `82.1%` | **`23.73 s`** | `2.54 t/s` | **`43.15 s`** | `15.49 GB` |
| **`8.5 GiB` (`8704 MiB`)** | **`11,911,204,864 B`** | `11,359.4 MiB` | **YES (`-89 MB`)** | **`0.0 MiB`** | `82.4%` | `24.39 s` | **`2.57 t/s`** | `43.50 s` | **`14.94 GB`** |
| `9.0 GiB` (`9216 MiB`) | `12,252,237,824 B` | `11,684.6 MiB` | NO (`+252 MB`) | `0.0 MiB` | `82.9%` | `31.43 s` | `2.55 t/s` | `51.57 s` | `15.76 GB` |
| `10.0 GiB` (`10240 MiB`) | `13,294,063,616 B` | `12,678.2 MiB` | NO (`+1.29 GB`) | `4,384.3 MiB` *(warm1 spike)* | `84.3%` | `56.99 s` *(24–32s no-swap)* | `1.65 t/s` *(2.85–2.88 no-swap)* | `107.74 s` *(42–53s no-swap)* | `16.19 GB` |

   - *Context-length RAM scaling finding*: At longer contexts (`512p+128g` and `1024p+256g`), sliding KV grows up to its `320 MiB` full window + additional touched mmap/backbone pages, pushing `8.0 GiB` to `12.55–12.92 GB` and `7.0 GiB` to `12.40 GB`; **`6.5–6.75 GiB` (`6656–6912 MiB`)** stays strictly `<= 12,000,000,000` bytes (`11.11–11.76 GB`) with `0.0 MiB` swap all the way through `1024p + 256g`. Both `<= 12 GB` (`6.75/8.0 GiB`) and `10.0 GiB` (`>= 24 GB` Macs) presets are now wired into [`scripts/cloud_mac_profile.sh`](scripts/cloud_mac_profile.sh).

4. **Part D — Sustained Generation H2H Matrix vs Pinned `llama.cpp` (`328e4c9`, `4T`, verified 100% identical WikiText-2 prompt IDs, matched EOS stopping & `temp=0.0`, inactive-engine model file evicted on engine switch so two 19 GB models don't cross-pollute the 15 GiB host)**:
   - *Early EOS*: **0 early EOS events** on any engine or shape (every trial generated exact `32`, `128`, or `256` tokens). Raw JSON preserved in `/home/antigravity/eval_data/sustained_h2h_matrix.json`.

| Shape (`p + g`, `ctx`) | Engine / Config | Trials (`gen`) | Warm TTFT | Prefill (`pp`) | Sustained Decode (`tg`) | Total Wall | Max Peak RSS (Exact Bytes) | `<= 12 GB`? | Max Swap | Phys Disk Read |
|---|---|---|---:|---:|---:|---:|---:|:---:|---:|---:|
| **`128p + 32g`** (`1024`) | `llama.cpp` NVFP4 (`-ub 512`) | `2w` (`32`) | `35.50 s` | `3.82 t/s` | `1.67 t/s` | `84.53 s` | `15,916,134,400 B` (`15.18 GiB`) | NO | `336.1 MiB` | `27.07 GB` |
| **`128p + 32g`** (`1024`) | **Blood Config A `8.0 GiB` (`B=128`)** | `2w` (`32`) | **`27.42 s`** (`1.29×`) | **`4.95 t/s`** | **`2.65 t/s`** (`1.59×`) | **`47.01 s`** (**`1.80×`**) | **`11,818,987,520 B`** (`11.27 GiB`) | **YES** | **`0.0 MiB`** | **`15.64 GB`** |
| **`128p + 32g`** (`1024`) | Blood Config A `2.5 GiB` (`B=128`) | `2w` (`32`) | **`23.24 s`** (`1.53×`) | **`5.60 t/s`** | `1.58 t/s` | **`49.47 s`** (`1.71×`) | **`6,017,515,520 B`** (`5.74 GiB`) | **YES** | **`0.0 MiB`** | `21.89 GB` |
| **`128p + 128g`** (`1024`) | `llama.cpp` NVFP4 (`-ub 512`) | `2w` (`128`) | `41.32 s` | `3.10 t/s` | `2.92 t/s` | `99.51 s` | `16,184,573,952 B` (`15.43 GiB`) | NO | `341.8 MiB` | `26.53 GB` |
| **`128p + 128g`** (`1024`) | **Blood Config A `8.0 GiB` (`B=128`)** | `2w` (`128`) | **`27.48 s`** (`1.50×`) | **`4.95 t/s`** | **`2.96 t/s`** (`1.01×`) | **`79.42 s`** (**`1.25×`**) | **`11,644,264,448 B`** (`11.10 GiB`) | **YES** | **`0.0 MiB`** | **`17.56 GB`** |
| **`128p + 128g`** (`1024`) | Blood Config A `2.5 GiB` (`B=128`) | `2w` (`128`) | **`23.13 s`** (`1.79×`) | **`5.55 t/s`** | `1.52 t/s` | `113.63 s` (`0.88×`) | **`6,229,999,616 B`** (`5.94 GiB`) | **YES** | **`0.0 MiB`** | `55.61 GB` |
| **`512p + 128g`** (`1024`) | `llama.cpp` NVFP4 (`-ub 512`) | `2w` (`128`) | `86.38 s` | `5.92 t/s` | `1.95 t/s` | `174.55 s` | `16,115,335,168 B` (`15.37 GiB`) | NO | `380.0 MiB` | `33.23 GB` |
| **`512p + 128g`** (`1024`) | Blood Config A `8.0 GiB` (`B=128`) | `2w` (`128`) | `110.07 s` *(87.5s warm)* | `4.90 t/s` | **`2.21 t/s`** (`1.13×`) | `178.14 s` *(153.2s warm)* | `12,921,470,976 B` (`12.32 GiB`) | NO | `0.0 MiB` | `49.71 GB` |
| **`512p + 128g`** (`1024`) | **Blood Config A `6.5 GiB` (`B=512`)** | `1w` (`128`) | **`67.44 s`** (`1.28×`) | **`7.60 t/s`** | `1.93 t/s` | **`140.74 s`** (**`1.24×`**) | **`11,111,108,608 B`** (`10.60 GiB`) | **YES** | **`0.0 MiB`** | **`27.64 GB`** |
| **`512p + 128g`** (`1024`) | Blood Config A `2.5 GiB` (`B=128`) | `2w` (`128`) | `91.46 s` | `5.65 t/s` | `1.20 t/s` | `205.43 s` (`0.85×`) | **`6,633,283,584 B`** (`6.33 GiB`) | **YES** | **`0.0 MiB`** | `90.52 GB` |
| **`1024p + 256g`** (`1536`) | `llama.cpp` NVFP4 (`-ub 512`) | `1w` (`256`) | `173.98 s` | `5.89 t/s` | `1.79 t/s` | `342.95 s` | `15,882,526,720 B` (`15.15 GiB`) | NO | `450.6 MiB` | `44.32 GB` |
| **`1024p + 256g`** (`1536`) | Blood Config A `7.0 GiB` (`B=128`) | `1w` (`256`) | `205.49 s` | `5.00 t/s` | **`1.83 t/s`** (`1.02×`) | `351.80 s` (`0.97×`) | `12,401,459,200 B` (`11.83 GiB`) | NO | `0.0 MiB` | `99.83 GB` |
| **`1024p + 256g`** (`1536`) | **Blood Config A `6.75 GiB` (`B=512`)** | `1w` (`256`) | **`172.21 s`** (`1.01×`) | **`5.90 t/s`** | `1.77 t/s` | **`330.80 s`** (**`1.04×`**) | **`11,757,682,688 B`** (`11.21 GiB`) | **YES** | **`0.0 MiB`** | `58.75 GB` |
| **`1024p + 256g`** (`1536`) | Blood Config A `2.5 GiB` (`B=128`) | `1w` (`256`) | `222.31 s` | `4.60 t/s` | `1.22 t/s` | `442.16 s` (`0.78×`) | **`6,764,609,536 B`** (`6.45 GiB`) | **YES** | **`0.0 MiB`** | `175.77 GB` |

   - **Key takeaway**: Matching `llama.cpp`'s `-ub 512` via `--prefill-batch 512` eliminates multi-batch LRU thrashing on `512p`/`1024p` prompts (cutting `512p` physical reads `49.7 -> 27.6 GB` and `1024p` `99.8 -> 58.8 GB`), allowing quality-preserving **Blood Config A (`<= 12.0 GB` RSS, `0.0 MiB` swap)** to beat pinned `llama.cpp` (`15.9–16.2 GB` RSS, `336–451 MiB` swap) on **TTFT and total completion time across all four shapes (`128/32`, `128/128`, `512/128`, `1024/256`)** on Linux CPU. Note that the `2.5 GiB` 8 GB-Mac preset wins short generations (`128/32`: `49.5s vs 84.5s`) but trails at longer generations (`128/128`, `512/128`, `1024/256`) due to disk-read decode overhead (`1.2–1.5 tok/s`). Real physical Apple Silicon validation (`Option B`) remains pending hardware access.

### 1. Real Cache-Budget Sweep & Live `ClassLRU` vs `LRU` A/B (Identical 64-tok Math Prompt -> 57-tok EOS Answer `$27`, `q4` dense/LM/KV, 3 passes)

*Note on OS page cache: because this VM has 15 GiB RAM, smaller process budgets leave unused RAM for Linux's kernel page cache (`majflt=0`), making wall-clock `tok/s` at `1–4 GiB` reflect `pread` page-cache copy overhead rather than raw NVMe latency. Always check the deterministic `Disk Read (GB)` column when projecting to an 8 GB Mac without spare page cache.*

| Expert Cache Budget | Policy | Peak Kernel RSS (`ru_maxrss`) | Hit Rate | Disk Read (Total) | Warm TTFT (64-tok prefill) | Decode Latency | Decode `tok/s` | Answer |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| `1,024 MiB` | `LRU` | `3.56 GiB` (`3,642 MiB`) | `29.8%` | `115.24 GB` | `54.93 s` | `751.2 ms/tok` | `1.33 tok/s` | `$27` (exact) |
| **`1,024 MiB`** | **`ClassLRU`** | `3.56 GiB` (`3,642 MiB`) | **`41.1%` (`+11.3 pp`)** | **`97.37 GB` (`-15.5%`)** | **`51.51 s`** | **`732.6 ms/tok`** | **`1.36 tok/s`** | `$27` (exact) |
| `2,560 MiB` *(8 GB Mac)* | `LRU` | `4.72 GiB` (`4,838 MiB`) | `62.0%` | `63.54 GB` | `59.30 s` | `722.8 ms/tok` | `1.38 tok/s` | `$27` (exact) |
| **`2,560 MiB`** *(8 GB Mac)* | **`ClassLRU`** | `4.75 GiB` (`4,865 MiB`) | **`66.8%` (`+4.8 pp`)** | **`56.58 GB` (`-11.0%`)** | **`40.42 s` (`-31.8%`)** | **`624.8 ms/tok`** | **`1.60 tok/s` (`+15.9%`)** | `$27` (exact) |
| `4,096 MiB` (`q4`) | `LRU` | `6.00 GiB` (`6,140 MiB`) | `74.4%` | `43.44 GB` | `57.11 s` | `756–840 ms/tok` | `1.19–1.32 tok/s` | `$27` (exact) |
| `4,096 MiB` (`q8` dense+KV) | `LRU` | `6.33 GiB` (`6,479 MiB`) | `75.3%` | `44.74 GB` | `69.63 s` | `773.4 ms/tok` | `1.29 tok/s` | `$27` (exact) |
| `6,144 MiB` | `LRU` | `7.95 GiB` (`8,139 MiB`) | `86.4%` | `22.88 GB` | `44.97 s` | `568.9 ms/tok` | `1.76 tok/s` | `$27` (exact) |
| `8,192 MiB` *(16 GB Mac)* | `LRU` | `9.88 GiB` (`10,116 MiB`) | `90.3%` | `16.39 GB` | `47.25 s` | `531.8 ms/tok` | `1.88 tok/s` | `$27` (exact) |
| **`10,240 MiB`** *(<12 GB RSS)* | `LRU` | **`11.79 GiB` (`12,074 MiB`)** | **`92.4%`** | **`12.70 GB` (`-89%`)** | `48.97 s` | **`463.6 ms/tok`** | **`2.16 tok/s`** | `$27` (exact) |

- **Multilingual & Coding Quality (`4,096 MiB`, `q4`, 3 passes)**: Produced coherent reasoning and clean zero-corruption Devanagari UTF-8 streaming (`तेज़ लोमड़ी आलसी कुत्ते के ऊपर से कूदती है`) plus accurate Python algorithm reasoning (`is_palindrome`).
- **Loop Controller (`MessageGate`) Quantization Ablation (`Q8_32` vs `FP32` on 121 real tokens)**: Keeping all 12 loop layers' `MessageGate` controllers in `FP32` (`--gate-quant f32`, `+78 MiB` RAM: `1,679` vs `1,601 MiB` backbone) matched `Q8_32` on **`120 / 121` (`99.2%`)** tokens overall and **`57 / 57` (`100.0%`)** generated reasoning+answer tokens (`mean |top1_logit diff| = 0.150`, `mean |top1_prob diff| = 0.016`).

### 2. Real 24-Layer Expert-Routing Trace Analysis (`221,952` Real Accesses across 4 Prompts / 578 Tokens)

Collected via `--trace-routing` and replayed in [`scripts/analyze_real_traces.py`](scripts/analyze_real_traces.py):
- **Broad real working set**: `2,973 / 3,072` experts touched (`2,485/2,560 = 97.1%` NVFP4 + `488/512 = 95.3%` MXFP8 = **`14.10 GiB`**) within just 4 short prompts.
- **Moderate per-layer Zipf skew**: Mean entropy `6.18 / 7.00` bits (`Top-16` captures `45.3%`, `Top-32` captures `64.7%`).
- **Strong cross-pass & temporal overlap**: Within the **same token** on loop core layers `6..17`, **`Pass 1 ∩ Pass 0 = 63.1%` (`5.05/8`)**, **`Pass 2 ∩ Pass 1 = 58.3%` (`4.67/8`)**, and **`Pass 2 ∩ (Pass 0 ∪ Pass 1) = 64.3%` (`5.15/8`)**. Across tokens (same layer+pass), `t ∩ t-1 = 45.1%`, `t ∩ last 4 = 64.8%`, `t ∩ last 8 = 74.9%`.

| Byte Budget | `LRU` Hit% (`GB/100t`) | `SLRU` Hit% (`GB/100t`) | `Loop-GDSF` (`GB/100t`) | **`ClassLRU`** (`GB/100t`) | `Loop-CLRU` (`GB/100t`) | Offline `OPT` (`GB/100t`) |
|---:|---:|---:|---:|---:|---:|---:|
| `256 MiB` | `0.0%` (`183.94`) | `0.0%` (`183.94`) | `11.7%` (`163.89`) | `10.7%` (`165.49`) | `2.0%` (`180.43`) | `39.6%` (`115.85`) |
| `512 MiB` | `30.4%` (`131.57`) | `6.4%` (`172.98`) | **`38.4%` (`117.91`)** | `33.8%` (`125.73`) | `38.0%` (`118.53`) | `56.1%` (`84.67`) |
| `1,024 MiB` | `42.1%` (`111.50`) | `52.3%` (`94.03`) | `56.0%` (`87.34`) | `54.7%` (`87.61`) | **`56.0%` (`86.10`)** | `72.6%` (`52.70`) |
| `2,560 MiB` | `74.5%` (`48.97`) | `75.1%` (`48.50`) | `76.1%` (`48.27`) | **`76.2%` (`46.39`)** | `75.8%` (`47.85`) | `86.5%` (`26.25`) |
| `4,096 MiB` | `83.4%` (`32.08`) | `84.0%` (`31.23`) | `84.2%` (`32.31`) | **`84.3%` (`30.73`)** | `84.2%` (`31.45`) | `91.8%` (`16.01`) |
| `6,144 MiB` | `89.9%` (`19.52`) | `90.3%` (`18.84`) | `90.4%` (`19.92`) | **`90.7%` (`18.34`)** | `90.6%` (`18.93`) | `95.4%` (`9.01`) |
| `8,192 MiB` | `93.9%` (`11.79`) | `94.4%` (`10.88`) | `94.2%` (`12.18`) | **`94.5%` (`10.97`)** | `94.4%` (`11.31`) | `97.2%` (`5.53`) |
| `12,288 MiB` | `98.1%` (`3.84`) | `98.1%` (`3.67`) | `98.2%` (`3.83`) | **`98.1%` (`3.67`)** | `98.2%` (`3.70`) | `98.6%` (`2.77`) |

### 3. Real 26.4B Adaptive-Loop Computation Evaluation (`is_varloop=false` Standard Checkpoint)

- **Blanket reduced passes fail on the non-VarLoop checkpoint**:
  - `--passes 3` (`48` visits, `1.19–2.16 tok/s`): crisp step-by-step arithmetic -> exact `$27` in `57` tokens.
  - `--passes 2` (`36` visits, `2.37 tok/s`): matches 3-pass for 17 tokens (`4*2=8`), then fails addition (`8+15=17? ... Hmm I'm confusing myself`) and hits the 220-token cap.
  - `--passes 1` (`24` visits, `4.14 tok/s`): immediately hallucinates (`4*2 = 50 dollars`) into an infinite repetition loop.
- **Hidden-state probe explains why**: Across 121 real tokens, `cos(h_pass1, h_pass2) = 0.9300` (`rel_d12 = 0.406`), whereas **`cos(h_pass2, h_pass3) = 0.1734`** (`rel_d23 = 1.284`) — Pass 3 rotates representations into the Coda subspace. Consequently, zero-cost hidden-state gating on `rel_d12 <= 0.35` only matches 3-pass `72.5%` of the time (no better than random `73.6%`).
- **Teacher-forced per-token agreement & confidence-gated Pass-2 early exit (`n = 57` generated reasoning+answer tokens; `121` total)**:
  - Unconditional agreement: **`1-pass == 3-pass`: `64.9%`** (`37/57`; `62.8%` overall), **`2-pass == 3-pass`: `87.7%`** (`50/57`; `73.6%` overall).
  - Confidence-gated exit (`p2_prob >= 0.95`): exits **`45.6%` (`26/57`)** of generated tokens after Pass 2 with **`100.0%` (`26/26`, `40/40` overall) exact agreement** — saving `11.4%` gross visits, or **`4.6%` net visits** after accounting for re-running the 6-layer Coda on the remaining `54.4%` (`15.2%` net at `tau = 0.70` with `95.2%` accuracy). Reaching 25–40% quality-preserving visit reduction requires a **pre-Coda learned exit probe**, the official **`VarLoop` checkpoint**, or **lossless 2-pass self-speculative drafting** (`87.7%` match rate) paired with coalesced 3-pass verification.

## Synthetic Kernel & CI Reference Measurements

All `bench` timings measure [`forward_token`](model.blood) with `compute_logits = true` (includes the 200,058-vocab LM head, logit softcapping, KV cache updates, and short causal conv updates; excludes token sampling). Full-width `bench` modes use **synthetic weights**, **short context** (~4–15 tokens), and a **4-physical-layer proxy** (`H=2304, 128E top-8, V=200058`, looped to match official visit counts) so they fit in 7–15 GB CI VMs.

### Same-Machine Linux x86-64 (4-vCPU Intel Xeon @ 2.30 GHz, Bloodlang `v0.0.27`)
- **Unit tests & disassembly audit**: **33/33 passing**; **0** `unwired_export`, **0** `redundant_overflow_wrap`; **0** bounds-check traps (`ud2/bce = 0`) across all 6 packed4 core inner kernels (`q8`/`q4`/`nvfp4` × `madd`/`sdot`). `@budget(max_heap_allocs: 0)` enforces zero heap allocations across the in-RAM single-token `forward_token` path under `Tasks.Deterministic` with pre-reserved KV capacity.
- **Differential HF Tokenizer (`thinkingmachines/Inkling-2-Mini` `tokenizer.json`)**: **21/21 (100%)** chat-template token-ID matches across all 7 effort levels; **20/20 (100%)** exact token-ID matches across multilingual/emoji/code corpus; **3/3** exact byte-for-byte streaming decode on `🪿`, `𝛑`, `𐍈`.
- **Official PyTorch Parity**:
  - Repo-committed `tests/fixtures/tiny_parity --strict-quant`: **29/29 PASS** (`passes=1/2/3`, `Batch-8/16`, `--share-kv`, `NVFP4+MXFP8 Exact F32`, tight-budget mixed SSD-streamed 1-tok/Batch-8/Batch-16/Fused-Prefill, and Zero-Copy Mmap 1-tok/Full-Batch all `max_abs <= 5.03e-7, cos=1.000000, top1=12/12`; `Q8+Q8 KV cos=0.999828, 12/12`; `Config A` Cross-ISA & Batch-8 `<= 2.38e-7`; `Q4+Q4 KV cos=0.966990`; `Production Q4+NVFP4+MXFP8 cos=0.955628`).
- **Host STREAM Read Baseline (`bench dram`, 256 MiB, 4T)**: **`17.2–29.4 GB/s`** median (`24.3–30.2 GB/s` peak).
- **Tiny FP32 (same weights & precision)**: PyTorch `89.95 ms/tok` (`11.1 tok/s`) -> Bloodlang `1.08 ms/tok` median (`929.2 tok/s`) = **83×** (tiny-model benchmark only; NOT full-width 26.4B).
- **Interleaved Paired A/B (`scripts/ab_bench.sh`, same VM, 3 paired rounds vs pre-hillclimb `9a41cbe` release binary)**:
  - **`mini4q4` (48-visit Q4-dense + NVFP4)**:
    - Decode 1-tok: `314.81 ms -> 252.14 ms` median (**`1.25×`**, `3.18 -> 3.97 tok/s`; quiet-host round **`206.63 ms` = `4.84 tok/s`** / **`1.60×`** vs baseline `331.36 ms`; **`3.90×`** vs Bloodlang v0 `804.97 ms` and **`4.51×`** vs PyTorch BF16 `931.78 ms`, different precision)
    - Component wins (paired medians): **Attn Projs** `89.71 -> 61.44 ms` (**`1.46×`**), **LM Head** `18.44 -> 12.36 ms` (**`1.49×`**), **MessageGate** `28.60 -> 19.80 ms` (**`1.44×`**), **MoE Experts** `158.78 -> 140.75 ms` (**`1.13×`**).

### Apple Silicon CI Progression (GitHub `macos-15` / `macos-26`, Virtual Apple M1, 3 cores, 7 GB RAM)
*Note: GitHub's virtualized macOS runners exhibit ~1.5–2× run-to-run host variance across sessions. Compare within-run ratios and same-run `bench dram` baselines.*

| Benchmark (4-layer synthetic proxy, `H=2304`, `V=200058`, short context) | Run #1 Baseline (`6e1ff91`) | Run #5 Full `sdot` (`4f9ad9c`) | Change |
|---|---:|---:|---:|
| **Emitted ARM64 NEON opcodes** (`otool -tV`) | `sdot=16`, `usdot=4`, `tbl=82` | **`sdot=91`, `usdot=0`, `tbl=94`** | 5.7× `sdot`, 0 `usdot` |
| **48-visit Decode (`mini4q4`, 3-pass, 2.871 GB logical/tok)** | `241.59 ms/tok` (`4.14 tok/s`) | **`99.95 ms/tok` (`10.00 tok/s`)** | **2.42× faster** |
| — *MoE Experts (NVFP4, 3-tok profile)* | `214.93 ms` (67.8%) | **`69.05 ms`** (58.5%) | **3.11× faster** |
| — *Attn Projs (Q4, 3-tok profile)* | `61.91 ms` (19.5%) | **`27.28 ms`** (23.1%) | **2.27× faster** |
| — *LM Head (Q4, 200k vocab)* | `17.20 ms` (5.4%) | **`6.95 ms`** (5.9%) | **2.47× faster** |
| — *MessageGate (rank-64 Q8)* | `16.69 ms` (5.3%) | **`8.84 ms`** (7.5%) | **1.89× faster** |
| **36-visit / 24-visit Decode (`mini4q4`)** | *(prior 32/16-visit)* | **`71.21 ms` (`14.04 tok/s`) / `48.29 ms` (`20.71 tok/s`)** | exact 36/24-visit |
| **Coalesced Batch-8 Verify (`mini4q4`)** *(excl. draft & accept rate)* | `1,498.23 ms/blk` (`5.34 cand/s`) | **`663.02 ms/blk` (`12.07 cand/s`, `1.21×` ceil)** | **2.26× faster** |
| **SSD-Stream 1-tok (`bench stream`, 384 MiB strict byte cache)** | `368.97 ms/tok` (`2.71 tok/s`) | **`130.09 ms/tok` (`7.69 tok/s`, `3.17 GB` RSS)** | **2.84× faster** |

## Scope, Limits & Next Competitive Milestones

1. **DSpark CPU Speculative Break-Even Economics**:
   At Run #5's M1 numbers (`99.95 ms` 1-tok vs `663.02 ms` Batch-8 verify), Batch-8's maximum theoretical ceiling is `1.21×` (requiring `>= 6/7` accepted drafts before drafting overhead). `--dspark` is opt-in and `bench` prints the exact break-even threshold.
2. **Q4 Full-Attention KV Memory Across Context Lengths**:
   `--kv q4` compresses the 8 full-attention visits `6.4×` while the 40 sliding-window visits stay fixed FP32 rings (`320 MiB`): `-14.1%` total KV at `1K` (`330 vs 384 MiB`), `-51.9%` at `8K` (`400 vs 832 MiB`), `-73.0%` at `32K` (`640 vs 2,368 MiB`), and `-81.2%` at `128K` (`1,600 vs 8,512 MiB`).
3. **Logical Weight Throughput vs. Hardware DRAM Bandwidth**:
   `logical_weight_bw` (`active_weight_bytes × tok/s`) is a logical rate, NOT memory-controller DRAM bandwidth; interpret alongside `./target/inkling bench dram`.
4. **Remaining Bare-Metal Apple Silicon & `llama.cpp` Head-to-Head Milestones**:
   While real 26.4B generation quality, peak kernel RSS (`3.56–11.79 GiB`), routing traces, `ClassLRU`, controller quantization, and adaptive-loop tradeoffs are now verified on Linux x86-64, **bare-metal Apple Silicon real-checkpoint benchmarks** (head-to-head against mainline `llama.cpp` CPU & Metal on identical hardware, plus full `40 × 512` WikiText-2 KL divergence / top-token agreement against BF16) remain the next major milestone via `./scripts/cloud_mac_profile.sh --download-model --compare-llama`.

