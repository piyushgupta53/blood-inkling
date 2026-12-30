# blood-inkling

A **100% pure Bloodlang (`v0.0.27`)** CPU inference engine for **Inkling 2 Mini** (`thinkingmachines/Inkling-2-Mini` — 26.4B looped sparse MoE: 24 physical layers visited 48 times across 3 passes, native NVFP4 + MXFP8 experts, sliding/full hybrid GQA, BlockAttnRes, MessageGate, short causal convs, and DSpark 3-layer MTP speculative decoding).

Zero C/C++/Rust FFI, zero garbage collector, zero `unsafe` blocks, and compile-time checked zero-allocation decode (`@budget(max_heap_allocs: 0)`).

## Key Engineering Features

- **Multi-Shard Safetensors Loader (`safetensors.blood`)**: Header-only `pread` + mmap loading for both sharded Hugging Face checkpoints (`model.safetensors.index.json`) and single-file `model.safetensors`.
- **Exact Byte-Level BPE Tokenizer (`tokenizer.blood`)**: Full Hugging Face `tokenizer.json` loader (legacy `"a b"` and `tokenizers 0.20+` `["a", "b"]` merge formats, GPT-2 byte-level table, GPT-4/Qwen pre-tokenizer, lowest-rank BPE merge loop, special tokens, UTF-8-safe decoding).
- **Native NVFP4 + MXFP8 + Q4/Q8 SIMD Kernels (`kernels.blood`)**:
  - **Apple Silicon ARM64 (`Aarch64`)**: 128-bit NEON `i8x16.sdot`, `u8x16.usdot`, and `u8x16.swizzle` (`vtbl`) with zero-horizontal-reduction deferred bias correction.
  - **x86-64 (`X86_64`)**: 256-bit AVX2 `i16x16.madd` (`vpmaddwd`) + `u8x16.usdot`/`swizzle`.
  - Auto-selected via `std.os.host_arch_raw()` (override with `--simd auto|madd|sdot`).
- **Q8 & Q4 Full-Attention KV Cache (`cache.blood`)**: Sliding-window layers stay compact exact F32; full-attention layers support `--kv f32|q8|q4` (Q4 cuts KV memory & bandwidth **6.4x** vs FP32).
- **Bounded-LRU SSD Expert Streaming (`--expert-cache-mb`)**: Keeps only the backbone + a fixed RAM pool of hot experts in memory and streams cold experts from disk with zero steady-state heap reallocations (works on 8–16 GB RAM machines without OS swap thrashing).
- **Coalesced Batch-8 DSpark Speculative Verification (`dspark.blood`)**: Streams expert weights once across an entire draft block with O(1) KV/conv rollback on partial rejections.

## Cloud-Only Apple Silicon Testing & Profiling (No Local Mac Needed)

### 1. Automatic GitHub Actions Apple Silicon CI & Benchmarks
Every push to `main` (or manual **Actions -> Apple Silicon ARM64 CI & Benchmark -> Run workflow**) automatically runs on GitHub's `macos-15` ARM64 runners:
- Installs Bloodlang `v0.0.27` (SHA-256 verified)
- Runs `blood check`, all 15 unit tests (including `@budget(max_heap_allocs: 0)`), and `blood lint` unwired check
- Builds the native ARM64 release binary (`./build_macos.sh native`)
- Audits real emitted ARM64 `sdot`, `usdot`, `tbl`, and `fmla` instructions via `otool -tV`
- Benchmarks `tiny`, full-width `mini4q4`, and bounded-LRU `stream`, publishing results directly to the GitHub Actions Step Summary.

### 2. Bare-Metal Cloud Mac (M4 Pro 64 GB / M4 Max) One-Shot Script
On a rented bare-metal Apple Silicon cloud Mac (Scaleway M4 Pro/Max, AWS EC2 Mac, OakHost, MacStadium), run one command over SSH:

```bash
# Synthetic + ARM64 SIMD audit + SSD streaming only (no Hugging Face download)
./scripts/cloud_mac_profile.sh --skip-download

# Full production run with real 26.4B Hugging Face weights + 2-stage PGO + macOS `sample` profiling
HF_TOKEN=hf_xxx ./scripts/cloud_mac_profile.sh --download-model
```

This writes a complete Markdown report under `reports/mac_benchmark_report_<chip>_<timestamp>.md` with hardware specs, peak RSS (`/usr/bin/time -l`), real tok/s across 3/2/1-pass, DSpark, and SSD-streaming modes, plus top macOS `sample` CPU hotspots.

## Verified Linux x86-64 Reference Measurements

Measured on a 4-vCPU Intel Xeon @ 2.30 GHz Linux VM (`--release --opt 3 --lto thin`, Bloodlang `v0.0.27`):

- **Unit tests**: 15/15 passing (including `@budget(max_heap_allocs: 0)` on Q8 KV and Q4 KV + ARM64 `sdot`)
- **Official PyTorch Parity (`tiny_ref`)**: `cos = 1.000000`, `top1 = 20/20`, 5/5 top-5 match across 1/2/3 passes, Coalesced Batch-8 Verify, and Native NVFP4+MXFP8 Exact F32
- **Full-width `mini4q4` (`H=2304`, 128E top-8, `V=200058`)**: 3-pass 48 visits = `364.1 ms/tok` (`2.75 tok/s`, `7.89 GB/s`); 2-pass = `227.5 ms/tok` (`4.40 tok/s`); 1-pass = `124.0 ms/tok` (`8.07 tok/s`, `9.27 GB/s`)
- **Full-width SSD streaming (`bench stream`, 384 MiB LRU / 89 slots)**: `1.62 GB` total RAM, **88.0% LRU hit rate**, `197.5 MiB/tok` disk read, `563.0 ms/tok` (`1.78 tok/s`)

*(Apple Silicon numbers should be read from real `macos-15` CI / cloud M4 Pro/Max reports once executed.)*
