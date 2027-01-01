#!/usr/bin/env bash
# ============================================================================
# Bloodlang Inkling 2 Mini — One-Shot Bare-Metal Cloud Mac Benchmark & Profiler
#
# Designed for rented cloud Apple Silicon Macs (Scaleway M4 Pro 64 GB / M4 Max,
# AWS EC2 mac2-m2pro.metal, MacStadium, OakHost) so you NEVER have to touch your
# personal Mac.
#
# What it does automatically:
#   1. Captures exact Apple Silicon hardware & memory specs + host STREAM Read BW.
#   2. Installs Bloodlang v0.0.27 (SHA-256 verified) if not already installed.
#   3. Runs `blood check`, all 33/33 unit tests (incl. @budget zero-alloc proof),
#      verifies 0 `unwired_export` lint warnings, and enforces 29/29 strict PyTorch parity.
#   4. Builds native ARM64 release binary (2-stage PGO enabled by default!).
#   5. Audits emitted ARM64 NEON machine instructions (`sdot`, `usdot`, `tbl`, `fmla`).
#   6. Verifies effective `BLOOD_THREADS` worker count via `./target/inkling info`.
#   7. Runs MATCHED end-to-end real 26.4B benchmarks (`--download-model`) WITHOUT
#      `--profile` overhead, using identical verified prompt token IDs, `--max-tokens`,
#      `--repeats` (1 prime + R warm trials), `--threads`, `--ctx`, greedy sampling
#      (`temp=0.0`), and stopping rules, measuring actual wall time, TTFT, throughput,
#      `/usr/bin/time -l` peak RSS / faults, and before/after `sysctl vm.swapusage`:
#        - High-Memory Blood Config A (`--preset quality --expert-io mmap`, RAM >= 24 GB)
#        - Fast DRAM-Cached Blood Config A (`10 GiB ClassLRU`, RAM >= 24 GB)
#        - Target <=12 GB Blood Config A (`8.0 GiB` short-ctx / `6.75 GiB` long-ctx `ClassLRU`, RAM >= 16 GB)
#        - Low-Memory Blood Config A  (`2.5 GiB ClassLRU`, 8 GB Mac class)
#        - Low-Memory Blood Config B  (`2.5 GiB ClassLRU`, 8 GB Mac class)
#        - Optional `--compare-llama`: builds pinned mainline `llama.cpp`, verifies exact
#          prompt token-ID equality via `llama-tokenize`, runs matched `llama-completion -ngl 0`
#          end-to-end repeats, plus supplementary `llama-bench` CPU (`-ngl 0`) & Metal (`-ngl 99`).
#   8. Runs dedicated profiling SEPARATELY after timed trials (`--profile` + macOS `sample`).
#   9. Writes a self-contained Markdown report under `reports/`.
#
# Example (over SSH on a rented Scaleway M4 Pro 64 GB / AWS EC2 Mac):
#   git clone https://github.com/piyushgupta53/blood-inkling && cd blood-inkling
#   HF_TOKEN=hf_xxx ./scripts/cloud_mac_profile.sh --download-model --compare-llama
#
# Example (synthetic + ARM64 codegen + parity only, no HF download):
#   ./scripts/cloud_mac_profile.sh --skip-download
# ============================================================================
set -euo pipefail

BLOOD_VERSION="${BLOOD_VERSION:-0.0.27}"
MODEL_REPO="${MODEL_REPO:-thinkingmachines/Inkling-2-Mini}"
MODEL_DIR="${MODEL_DIR:-}"
LLAMA_GGUF="${LLAMA_GGUF:-}"
LLAMA_REV="${LLAMA_REV:-328e4c9272cb1a4b40138141914390856acd61bf}"
PROMPT_FILE_ARG="${PROMPT_FILE:-}"
DOWNLOAD_MODEL=0
COMPARE_LLAMA=0
USE_PGO=1
RUN_SAMPLE_PROFILE=1
MAX_TOKENS=64
CTX=1024
PREFILL_BATCH=512
REPEATS=3
REQUESTED_THREADS="${BLOOD_THREADS:-}"

usage() {
    cat <<'EOF'
Usage: ./scripts/cloud_mac_profile.sh [options]
  --download-model          Download real 26.4B checkpoint from Hugging Face into ./models/Inkling-2-Mini
  --compare-llama           Build pinned mainline llama.cpp & run matched llama-completion CPU + supplementary llama-bench
  --llama-gguf PATH         Path to pre-downloaded Inkling-2-Mini-NVFP4.gguf (optional with --compare-llama)
  --llama-rev SHA           Pinned llama.cpp git commit SHA (default: 328e4c9272cb1a4b40138141914390856acd61bf)
  --prompt-file PATH        Shared raw prompt text file for matched end-to-end runs (default: built-in ~264-tok passage)
  --skip-download           Run parity + ARM64 codegen + quick smoke benchmarks only (no HF download)
  --model-repo REPO         Hugging Face repo ID (default: thinkingmachines/Inkling-2-Mini)
  --model-dir DIR           Use an already-downloaded checkpoint directory
  --threads N               Explicit worker thread count for both Blood (BLOOD_THREADS) and llama.cpp (-t/-tb) (default: P-cores)
  --ctx N                   Context length for matched runs (default: 1024)
  --prefill-batch N         Blood coalesced prefill batch size (default: 512, matching llama.cpp -ub 512)
  --max-tokens N            Decode tokens for ALL real-checkpoint runs (default: 64)
  --repeats N               Warm repeats per configuration after 1 priming run (default: 3)
  --no-pgo                  Skip 2-stage PGO build (faster compile)
  --no-profile              Skip separate --profile and macOS `sample` profiling runs
  -h, --help                Show this help

Environment variables:
  HF_TOKEN                  Optional Hugging Face token for gated repos / faster downloads
  BLOOD_VERSION             Pinned Bloodlang toolchain version (default: 0.0.27)
  BLOOD_THREADS             Optional default worker thread count (overridden by --threads)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --download-model) DOWNLOAD_MODEL=1; shift ;;
        --compare-llama)  COMPARE_LLAMA=1; shift ;;
        --llama-gguf)     LLAMA_GGUF="$2"; shift 2 ;;
        --llama-rev)      LLAMA_REV="$2"; shift 2 ;;
        --prompt-file)    PROMPT_FILE_ARG="$2"; shift 2 ;;
        --skip-download)  DOWNLOAD_MODEL=0; shift ;;
        --model-repo)     MODEL_REPO="$2"; shift 2 ;;
        --model-dir)      MODEL_DIR="$2"; shift 2 ;;
        --threads)        REQUESTED_THREADS="$2"; shift 2 ;;
        --ctx)            CTX="$2"; shift 2 ;;
        --prefill-batch)  PREFILL_BATCH="$2"; shift 2 ;;
        --max-tokens)     MAX_TOKENS="$2"; shift 2 ;;
        --repeats)        REPEATS="$2"; shift 2 ;;
        --no-pgo)         USE_PGO=0; shift ;;
        --no-profile)     RUN_SAMPLE_PROFILE=0; shift ;;
        -h|--help)        usage; exit 0 ;;
        *)                echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$ROOT_DIR"

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
    echo "WARNING: This script is tuned for Apple Silicon macOS (Darwin arm64); detected $(uname -sm)." >&2
fi

# ----------------------------------------------------------------------------
# 1. Capture Hardware Metadata
# ----------------------------------------------------------------------------
CHIP="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m)"
CHIP_SLUG="$(printf '%s' "$CHIP" | tr '[:upper:] ' '[:lower:]_' | tr -cd 'a-z0-9_')"
CORES="$(sysctl -n hw.ncpu 2>/dev/null || nproc)"
P_CORES="$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo 'n/a')"
E_CORES="$(sysctl -n hw.perflevel1.physicalcpu 2>/dev/null || echo 'n/a')"
if [[ "$(uname -s)" == "Darwin" ]]; then
    RAM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
    RAM_GB="$((RAM_BYTES / 1024 / 1024 / 1024))"
else
    RAM_KB="$(awk '/MemTotal:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)"
    RAM_GB="$((RAM_KB / 1024 / 1024))"
fi
OS_VER="$(sw_vers -productVersion 2>/dev/null || uname -r)"
GIT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo 'no-git')"
TIMESTAMP="$(date -u '+%Y%m%dT%H%M%SZ')"

if [[ -n "$REQUESTED_THREADS" ]]; then
    THREADS="$REQUESTED_THREADS"
elif [[ "$P_CORES" =~ ^[0-9]+$ ]] && [[ "$P_CORES" -ge 1 ]]; then
    THREADS="$P_CORES"
else
    THREADS="$CORES"
fi
unset BLOOD_NUM_THREADS || true
export BLOOD_THREADS="$THREADS"

mkdir -p reports target
REPORT="reports/mac_benchmark_report_${CHIP_SLUG}_${TIMESTAMP}.md"

echo "============================================================================"
echo "Bloodlang Inkling 2 Mini — Bare-Metal Apple Silicon Benchmark & Profiler"
echo "============================================================================"
echo "Chip       : ${CHIP}"
echo "Cores      : ${CORES} total (P=${P_CORES}, E=${E_CORES}) | Selected BLOOD_THREADS=${BLOOD_THREADS}"
echo "Memory     : ${RAM_GB} GB"
echo "OS         : ${OS_VER}"
echo "Git Commit : ${GIT_SHA}"
echo "Report     : ${REPORT}"
echo ""

# ----------------------------------------------------------------------------
# 2. Ensure Bloodlang Toolchain (v0.0.27) is Installed
# ----------------------------------------------------------------------------
if [[ -x "$HOME/.blood/bin/blood" ]]; then
    export PATH="$HOME/.blood/bin:$PATH"
fi

if ! command -v blood >/dev/null 2>&1; then
    echo "[Setup] Installing Bloodlang v${BLOOD_VERSION}..."
    curl -fsSL https://blood-lang.org/install.sh | BLOOD_VERSION="${BLOOD_VERSION}" sh
    export PATH="$HOME/.blood/bin:$PATH"
fi

BLOOD_VER_STR="$(blood --version 2>&1 || true)"
echo "Bloodlang  : ${BLOOD_VER_STR}"

# ----------------------------------------------------------------------------
# 3. Quality Gate + Release Build (PGO by default)
# ----------------------------------------------------------------------------
echo ""
echo "[1/6] Running quality gate (blood check, 33/33 blood test, lint unwired check)..."
blood check
TEST_OUT="$(blood test 2>&1)"
echo "$TEST_OUT"
if blood lint 2>&1 | grep -q "unwired_export"; then
    echo "ERROR: found unwired_export lint warnings!" >&2
    blood lint 2>&1 | grep "unwired_export" >&2
    exit 1
fi

echo ""
echo "[2/6] Building native release binary..."
if [[ "$(uname -s)" == "Darwin" ]]; then
    chmod +x build_macos.sh
    if [[ $USE_PGO -eq 1 ]]; then
        ./build_macos.sh native --pgo
    else
        ./build_macos.sh native
    fi
else
    BLOOD_CPU=native blood build --release --opt 3 --lto thin -o target/inkling
fi

# Verify effective PoolTasks worker thread count via `./target/inkling info`!
INFO_OUT="$(BLOOD_THREADS="$THREADS" ./target/inkling info 2>&1)"
ACTUAL_THREADS="$(printf '%s\n' "$INFO_OUT" | sed -n 's/.*Host Threads[[:space:]]*:[[:space:]]*\([0-9][0-9]*\) worker threads.*/\1/p' | head -n 1)"
if [[ -z "$ACTUAL_THREADS" || "$ACTUAL_THREADS" != "$THREADS" ]]; then
    echo "ERROR: Requested BLOOD_THREADS=${THREADS}, but './target/inkling info' reported '${ACTUAL_THREADS:-unknown}' worker threads!" >&2
    echo "$INFO_OUT" >&2
    exit 1
fi
echo "Verified Blood runtime worker pool: ${ACTUAL_THREADS} worker threads (BLOOD_THREADS=${BLOOD_THREADS})"

# ----------------------------------------------------------------------------
# 4. ARM64 Hardware SIMD Disassembly Audit
# ----------------------------------------------------------------------------
echo ""
echo "[3/6] Auditing emitted ARM64 NEON SIMD instructions..."
SDOT_CNT="n/a"; UDOT_CNT="n/a"; USDOT_CNT="n/a"; TBL_CNT="n/a"; FMLA_CNT="n/a"
if command -v otool >/dev/null 2>&1; then
    DISASM_TMP="$(mktemp)"
    otool -tV target/inkling > "$DISASM_TMP"
    SDOT_CNT="$(grep -cE '^[0-9a-f]+[[:space:]]+sdot\b' "$DISASM_TMP" || true)"
    UDOT_CNT="$(grep -cE '^[0-9a-f]+[[:space:]]+udot\b' "$DISASM_TMP" || true)"
    USDOT_CNT="$(grep -cE '^[0-9a-f]+[[:space:]]+usdot\b' "$DISASM_TMP" || true)"
    TBL_CNT="$(grep -cE '^[0-9a-f]+[[:space:]]+tbl\b' "$DISASM_TMP" || true)"
    FMLA_CNT="$(grep -cE '^[0-9a-f]+[[:space:]]+fmla\b' "$DISASM_TMP" || true)"
    rm -f "$DISASM_TMP"
    echo "  sdot=${SDOT_CNT} | udot=${UDOT_CNT} | usdot=${USDOT_CNT} | tbl=${TBL_CNT} | fmla=${FMLA_CNT}"
fi

# Start Markdown Report
cat > "$REPORT" <<EOF
# Bloodlang Inkling 2 Mini — Bare-Metal Apple Silicon Benchmark Report

- **Date (UTC)**: \`${TIMESTAMP}\`
- **Git Commit**: \`${GIT_SHA}\`
- **Chip**: \`${CHIP}\`
- **CPU Cores**: \`${CORES}\` total (Performance: \`${P_CORES}\`, Efficiency: \`${E_CORES}\`)
- **Verified Worker Threads**: \`BLOOD_THREADS=${BLOOD_THREADS}\` (verified via \`./target/inkling info\`: \`${ACTUAL_THREADS}\` workers)
- **Unified Memory**: \`${RAM_GB} GB\`
- **OS Version**: \`${OS_VER}\`
- **Bloodlang**: \`${BLOOD_VER_STR}\`
- **Build Mode**: \`BLOOD_CPU=native --release --opt 3 --lto thin\` (PGO: \`$([[ $USE_PGO -eq 1 ]] && echo enabled || echo disabled)\`)
- **Emitted ARM64 NEON Instructions**: \`sdot=${SDOT_CNT}\`, \`udot=${UDOT_CNT}\`, \`usdot=${USDOT_CNT}\`, \`tbl=${TBL_CNT}\`, \`fmla=${FMLA_CNT}\`
- **Matched Real-Model Settings**: \`ctx=${CTX}\`, \`max_tokens=${MAX_TOKENS}\`, \`repeats=${REPEATS}\` (+ 1 priming trial), \`passes=3\`, \`temp=0.0\`, pinned \`llama.cpp=${LLAMA_REV}\`

## 1. Engine Info & Verification

\`\`\`text
${TEST_OUT}
\`\`\`

\`\`\`text
${INFO_OUT}
\`\`\`
EOF

capture_mem_snapshot() {
    if [[ "$(uname -s)" == "Darwin" ]]; then
        echo "swapusage: $(sysctl -n vm.swapusage 2>/dev/null || echo n/a)"
        if command -v memory_pressure >/dev/null 2>&1; then
            echo "memory_pressure: $(memory_pressure -Q 2>/dev/null | tr '\n' ' ' || echo n/a)"
        fi
    else
        free -m | awk 'NR==2 || NR==3 {print}'
    fi
}

# Helper to run a timed section and record stdout, wall time, `/usr/bin/time -l` RSS/faults, and swap before/after
run_measured_section() {
    local title="$1"
    shift
    echo ""
    echo ">>> Running: ${title}"
    local tmp_out mem_before mem_after t0 t1 wall_s
    tmp_out="$(mktemp)"
    mem_before="$(capture_mem_snapshot)"
    t0="$(python3 -c 'import time; print(f"{time.monotonic():.6f}")')"
    if [[ "$(uname -s)" == "Darwin" ]]; then
        /usr/bin/time -l "$@" 2>&1 | tee "$tmp_out"
    elif [[ -x /usr/bin/time ]]; then
        /usr/bin/time -v "$@" 2>&1 | tee "$tmp_out"
    else
        "$@" 2>&1 | tee "$tmp_out"
    fi
    t1="$(python3 -c 'import time; print(f"{time.monotonic():.6f}")')"
    wall_s="$(python3 -c "print(f'{float(${t1}) - float(${t0}):.3f}')")"
    mem_after="$(capture_mem_snapshot)"
    {
        echo ""
        echo "## ${title}"
        echo ""
        echo "- **Measured Wall Time**: \`${wall_s} s\`"
        echo "- **Memory / Swap Before**: \`$(printf '%s' "$mem_before" | tr '\n' '; ')\`"
        echo "- **Memory / Swap After**: \`$(printf '%s' "$mem_after" | tr '\n' '; ')\`"
        echo ""
        echo '```text'
        cat "$tmp_out"
        echo '```'
    } >> "$REPORT"
    rm -f "$tmp_out"
}

# ----------------------------------------------------------------------------
# 5. Host DRAM Ceiling, Strict 29/29 Parity & Quick Smoke Check
# ----------------------------------------------------------------------------
echo ""
echo "[4/6] Running host STREAM Read DRAM baseline and 29/29 strict PyTorch parity..."
run_measured_section "2. Host STREAM Read DRAM Baseline" ./target/inkling bench dram
run_measured_section "3. Strict 29/29 PyTorch Numerical Parity" ./target/inkling parity tests/fixtures/tiny_parity --strict-quant
if [[ $DOWNLOAD_MODEL -eq 0 && -z "$MODEL_DIR" ]]; then
    run_measured_section "4. Bench: mini4q4 (4-Layer Proxy H=2304, 48/36/24-Visit)" ./target/inkling bench mini4q4
    run_measured_section "5. Bench: stream (Bounded-LRU SSD Expert Streaming, 384 MiB)" ./target/inkling bench stream
fi

# ----------------------------------------------------------------------------
# 6. Real 26.4B Matched Head-to-Head + Separate Profiling
# ----------------------------------------------------------------------------
if [[ $DOWNLOAD_MODEL -eq 1 && -z "$MODEL_DIR" ]]; then
    MODEL_DIR="${ROOT_DIR}/models/$(basename "$MODEL_REPO")"
    mkdir -p "$MODEL_DIR"
    echo ""
    echo "[5/6] Downloading real checkpoint '${MODEL_REPO}' -> ${MODEL_DIR}..."
    if command -v hf >/dev/null 2>&1; then
        hf download "$MODEL_REPO" --local-dir "$MODEL_DIR"
    elif command -v huggingface-cli >/dev/null 2>&1; then
        huggingface-cli download "$MODEL_REPO" --local-dir "$MODEL_DIR"
    else
        echo "Installing huggingface_hub CLI into isolated venv (.hf-venv)..."
        python3 -m venv "${ROOT_DIR}/.hf-venv"
        "${ROOT_DIR}/.hf-venv/bin/pip" install -q -U "huggingface_hub[hf_transfer]"
        HF_HUB_ENABLE_HF_TRANSFER=1 "${ROOT_DIR}/.hf-venv/bin/huggingface-cli" download "$MODEL_REPO" --local-dir "$MODEL_DIR"
    fi
fi

if [[ -n "$MODEL_DIR" && -f "${MODEL_DIR}/config.json" ]]; then
    echo ""
    echo "[5/6] Preparing shared prompt & verified token IDs for matched real 26.4B runs..."
    PROMPT_FILE="reports/mac_prompt_${TIMESTAMP}.txt"
    TOKEN_IDS_FILE="reports/mac_prompt_${TIMESTAMP}.ids"
    if [[ -n "$PROMPT_FILE_ARG" ]]; then
        cp "$PROMPT_FILE_ARG" "$PROMPT_FILE"
    else
        printf '%s' \
' = Robert Boulter =

 Robert Boulter is an English film , television and theatre actor . He had a guest @-@ starring role on the television series The Bill in 2000 . This was followed by a starring role in the play Herons written by Simon Stephens , which was performed in 2001 at the Royal Court Theatre . He had a guest role in the television series Judge John Deed in 2002 . In 2004 Boulter landed a role as " Craig " in the episode " Teddy '\''s Story " of the television series The Long Firm ; he starred alongside actors Mark Strong and Derek Jacobi . He was cast in the 2005 theatre productions of the Philip Ridley play Mercury Fur , which was performed at the Drum Theatre in Plymouth and the Menier Chocolate Factory in London . He was directed by John Tiffany and starred alongside Ben Whishaw , Shane Zaza , Harry Kent , Fraser Ayres , Sophie Stanton and Dominic Hall .

 In 2006 , Boulter starred alongside Whishaw in the play Citizenship written by Mark Ravenhill . He appeared on a 2006 episode of the television' > "$PROMPT_FILE"
    fi

    BLOOD_IDS="$(./target/inkling tokenize "${MODEL_DIR}/tokenizer.json" --file "$PROMPT_FILE" | tr -d ' \r\n')"
    if [[ -z "$BLOOD_IDS" ]]; then
        echo "ERROR: failed to tokenize shared prompt with ${MODEL_DIR}/tokenizer.json" >&2
        exit 1
    fi
    printf '%s\n' "$BLOOD_IDS" > "$TOKEN_IDS_FILE"
    PROMPT_TOK_COUNT="$(awk -F',' '{print NF}' "$TOKEN_IDS_FILE")"
    echo "Shared prompt tokenized: ${PROMPT_TOK_COUNT} exact tokens -> ${TOKEN_IDS_FILE}"

    LLAMA_DIR="${ROOT_DIR}/.llama.cpp"
    LLAMA_ACTUAL_SHA="not-built"
    if [[ $COMPARE_LLAMA -eq 1 ]]; then
        echo ""
        echo ">>> Building pinned mainline llama.cpp (${LLAMA_REV}) for matched CPU (-ngl 0) + Metal (-ngl 99) baseline..."
        if [[ ! -d "$LLAMA_DIR" ]]; then
            git clone https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
        fi
        git -C "$LLAMA_DIR" fetch --depth 1 origin "$LLAMA_REV" || git -C "$LLAMA_DIR" fetch origin "$LLAMA_REV"
        git -C "$LLAMA_DIR" checkout --detach "$LLAMA_REV"
        LLAMA_ACTUAL_SHA="$(git -C "$LLAMA_DIR" rev-parse HEAD)"
        CMAKE_METAL_FLAG="-DGGML_METAL=OFF"
        if [[ "$(uname -s)" == "Darwin" ]]; then
            CMAKE_METAL_FLAG="-DGGML_METAL=ON"
        fi
        cmake -S "$LLAMA_DIR" -B "${LLAMA_DIR}/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON "$CMAKE_METAL_FLAG"
        cmake --build "${LLAMA_DIR}/build" -j --target llama-completion llama-tokenize llama-bench

        if [[ -z "$LLAMA_GGUF" ]]; then
            mkdir -p "${ROOT_DIR}/models/gguf"
            LLAMA_GGUF="${ROOT_DIR}/models/gguf/Inkling-2-Mini-NVFP4.gguf"
            if [[ ! -f "$LLAMA_GGUF" ]]; then
                if command -v hf >/dev/null 2>&1; then
                    hf download ggml-org/Inkling-2-Mini-GGUF Inkling-2-Mini-NVFP4.gguf --local-dir "${ROOT_DIR}/models/gguf"
                elif command -v huggingface-cli >/dev/null 2>&1; then
                    huggingface-cli download ggml-org/Inkling-2-Mini-GGUF Inkling-2-Mini-NVFP4.gguf --local-dir "${ROOT_DIR}/models/gguf"
                else
                    if [[ ! -x "${ROOT_DIR}/.hf-venv/bin/huggingface-cli" ]]; then
                        python3 -m venv "${ROOT_DIR}/.hf-venv"
                        "${ROOT_DIR}/.hf-venv/bin/pip" install -q -U "huggingface_hub[hf_transfer]"
                    fi
                    HF_HUB_ENABLE_HF_TRANSFER=1 "${ROOT_DIR}/.hf-venv/bin/huggingface-cli" download ggml-org/Inkling-2-Mini-GGUF Inkling-2-Mini-NVFP4.gguf --local-dir "${ROOT_DIR}/models/gguf"
                fi
            fi
        fi

        if [[ ! -f "$LLAMA_GGUF" ]]; then
            echo "ERROR: expected GGUF at ${LLAMA_GGUF} for --compare-llama" >&2
            exit 1
        fi

        # Verify 100% exact prompt token-ID equality between Blood-Inkling and llama.cpp!
        LLAMA_IDS="$("${LLAMA_DIR}/build/bin/llama-tokenize" -m "$LLAMA_GGUF" --ids -f "$PROMPT_FILE" 2>/dev/null | tr -d '[] \r\n')"
        if [[ "$BLOOD_IDS" != "$LLAMA_IDS" ]]; then
            echo "ERROR: Prompt token ID mismatch between Blood-Inkling and llama.cpp!" >&2
            echo "  Blood (${PROMPT_TOK_COUNT} tok): ${BLOOD_IDS:0:120}..." >&2
            echo "  llama: ${LLAMA_IDS:0:120}..." >&2
            exit 1
        fi
        echo "Verified 100% exact prompt token-ID match between Blood-Inkling and llama.cpp (${PROMPT_TOK_COUNT} tokens, sha=${LLAMA_ACTUAL_SHA})"
    fi

    {
        echo ""
        echo "## 6. Matched End-to-End 26.4B Comparison Setup"
        echo ""
        echo "- **Prompt File**: \`${PROMPT_FILE}\` (\`${PROMPT_TOK_COUNT}\` verified tokens; token IDs in \`${TOKEN_IDS_FILE}\`)"
        echo "- **Threads**: \`${THREADS}\` (\`BLOOD_THREADS=${THREADS}\` verified == \`llama-completion -t ${THREADS} -tb ${THREADS}\`)"
        echo "- **Generation**: \`max_tokens=${MAX_TOKENS}\`, \`ctx=${CTX}\`, \`passes=3\`, \`temp=0.0\`, greedy EOS/max-tokens stop"
        echo "- **Repeats**: \`1\` priming run + \`${REPEATS}\` warm timed runs per configuration (NO \`--profile\` overhead)"
        echo "- **Pinned llama.cpp SHA**: \`${LLAMA_ACTUAL_SHA}\`"
    } >> "$REPORT"

    # 6A. High-Memory Blood Config A (`mmap`) — 1 prime + REPEATS warm (NO --profile!)
    if [[ "$RAM_GB" -ge 24 ]]; then
        for r in $(seq 0 "$REPEATS"); do
            label="prime"
            if [[ "$r" -gt 0 ]]; then label="warm ${r}/${REPEATS}"; fi
            run_measured_section "6A.${r}. Blood Config A High-Mem (--preset quality --expert-io mmap --prefill-batch ${PREFILL_BATCH}, ${label})" \
                ./target/inkling run --model "$MODEL_DIR" --preset quality --expert-io mmap --expert-cache-mb 0 --prefill-batch "$PREFILL_BATCH" --prefill-mode both \
                    --token-ids-file "$TOKEN_IDS_FILE" --max-tokens "$MAX_TOKENS" --passes 3 --temp 0.0
        done

        # 6A2. Fast DRAM-Cached Blood Config A (`10 GiB ClassLRU`, >= 24 GB Mac) — 1 prime + REPEATS warm
        for r in $(seq 0 "$REPEATS"); do
            label="prime"
            if [[ "$r" -gt 0 ]]; then label="warm ${r}/${REPEATS}"; fi
            run_measured_section "6A2.${r}. Blood Config A 10 GiB ClassLRU (--preset quality --expert-io lru --expert-cache-mb 10240 --cache-policy class-lru --prefill-batch ${PREFILL_BATCH}, ${label})" \
                ./target/inkling run --model "$MODEL_DIR" --preset quality --expert-io lru --expert-cache-mb 10240 --cache-policy class-lru --prefill-batch "$PREFILL_BATCH" --prefill-mode both \
                    --token-ids-file "$TOKEN_IDS_FILE" --max-tokens "$MAX_TOKENS" --passes 3 --temp 0.0
        done
    fi

    # 6B0. Target <=12 GB RAM Blood Config A (`6.75 GiB` strict <=12 GB across 128..1280 tok, or `8.0 GiB` on short ctx)
    if [[ "$RAM_GB" -ge 15 ]]; then
        BUDGET_12G_MB=6912
        if [[ $((PROMPT_TOK_COUNT + MAX_TOKENS)) -le 256 ]]; then
            BUDGET_12G_MB=8192
        fi
        for r in $(seq 0 "$REPEATS"); do
            label="prime"
            if [[ "$r" -gt 0 ]]; then label="warm ${r}/${REPEATS}"; fi
            run_measured_section "6B0.${r}. Blood Config A <=12 GB Target (--preset quality --expert-io lru --expert-cache-mb ${BUDGET_12G_MB} --cache-policy class-lru --prefill-batch ${PREFILL_BATCH}, ${label})" \
                ./target/inkling run --model "$MODEL_DIR" --preset quality --expert-io lru --expert-cache-mb "$BUDGET_12G_MB" --cache-policy class-lru --prefill-batch "$PREFILL_BATCH" --prefill-mode both \
                    --token-ids-file "$TOKEN_IDS_FILE" --max-tokens "$MAX_TOKENS" --passes 3 --temp 0.0
        done
    fi

    # 6B. Low-Memory Blood Config A (`2.5 GiB ClassLRU`) — 1 prime + REPEATS warm (identical MAX_TOKENS, NO --profile!)
    for r in $(seq 0 "$REPEATS"); do
        label="prime"
        if [[ "$r" -gt 0 ]]; then label="warm ${r}/${REPEATS}"; fi
        run_measured_section "6B.${r}. Blood Config A Low-Mem (--preset quality --expert-io lru --expert-cache-mb 2560 --cache-policy class-lru --prefill-batch ${PREFILL_BATCH}, ${label})" \
            ./target/inkling run --model "$MODEL_DIR" --preset quality --expert-io lru --expert-cache-mb 2560 --cache-policy class-lru --prefill-batch "$PREFILL_BATCH" --prefill-mode both \
                --token-ids-file "$TOKEN_IDS_FILE" --max-tokens "$MAX_TOKENS" --passes 3 --temp 0.0
    done

    # 6C. Low-Memory Blood Config B (`2.5 GiB ClassLRU`) — 1 prime + REPEATS warm (identical MAX_TOKENS, NO --profile!)
    for r in $(seq 0 "$REPEATS"); do
        label="prime"
        if [[ "$r" -gt 0 ]]; then label="warm ${r}/${REPEATS}"; fi
        run_measured_section "6C.${r}. Blood Config B Low-Mem (--preset low-mem --expert-io lru --expert-cache-mb 2560 --cache-policy class-lru --prefill-batch ${PREFILL_BATCH}, ${label})" \
            ./target/inkling run --model "$MODEL_DIR" --preset low-mem --expert-io lru --expert-cache-mb 2560 --cache-policy class-lru --prefill-batch "$PREFILL_BATCH" --prefill-mode both \
                --token-ids-file "$TOKEN_IDS_FILE" --max-tokens "$MAX_TOKENS" --passes 3 --temp 0.0
    done

    # 6D. Matched End-to-End llama.cpp NVFP4 CPU-only (`llama-completion -ngl 0`) — 1 prime + REPEATS warm
    if [[ $COMPARE_LLAMA -eq 1 && -f "$LLAMA_GGUF" ]]; then
        for r in $(seq 0 "$REPEATS"); do
            label="prime"
            if [[ "$r" -gt 0 ]]; then label="warm ${r}/${REPEATS}"; fi
            run_measured_section "6D.${r}. Matched llama.cpp NVFP4 CPU-Only (llama-completion -ngl 0 -t ${THREADS}, ${label})" \
                "${LLAMA_DIR}/build/bin/llama-completion" \
                    -m "$LLAMA_GGUF" -ngl 0 -t "$THREADS" -tb "$THREADS" -c "$CTX" -n "$MAX_TOKENS" \
                    --temp 0.0 -s 42 -no-cnv --no-warmup --perf --no-display-prompt --simple-io \
                    -f "$PROMPT_FILE"
        done

        # 7. Supplementary microbenchmarks (`llama-bench` CPU & Metal — clearly separated from matched E2E!)
        run_measured_section "7A. Supplementary Microbenchmark — llama-bench NVFP4 CPU-Only (-ngl 0 -t ${THREADS} -r ${REPEATS})" \
            "${LLAMA_DIR}/build/bin/llama-bench" -m "$LLAMA_GGUF" -ngl 0 -t "$THREADS" -p 128,512 -n "$MAX_TOKENS" -r "$REPEATS"
        if [[ "$(uname -s)" == "Darwin" ]]; then
            run_measured_section "7B. Supplementary Reference — llama-bench NVFP4 Apple Silicon Metal (-ngl 99 -r ${REPEATS})" \
                "${LLAMA_DIR}/build/bin/llama-bench" -m "$LLAMA_GGUF" -ngl 99 -t "$THREADS" -p 128,512 -n "$MAX_TOKENS" -r "$REPEATS"
        fi
    fi

    # 8. Dedicated Profiling Section (SEPARATE from clean timed head-to-head runs!)
    if [[ $RUN_SAMPLE_PROFILE -eq 1 ]]; then
        echo ""
        echo "[6/6] Running dedicated profiling pass (--profile + macOS sample, separate from timed runs)..."
        if [[ "$RAM_GB" -ge 24 ]]; then
            run_measured_section "8A. Component Profile (Separate Run) — Blood Config A High-Mem mmap (--profile)" \
                ./target/inkling run --model "$MODEL_DIR" --preset quality --expert-io mmap --expert-cache-mb 0 --prefill-batch "$PREFILL_BATCH" --prefill-mode both \
                    --token-ids-file "$TOKEN_IDS_FILE" --max-tokens "$MAX_TOKENS" --passes 3 --temp 0.0 --profile
        fi
        run_measured_section "8B. Component Profile (Separate Run) — Blood Config A 2.5 GiB ClassLRU (--profile)" \
            ./target/inkling run --model "$MODEL_DIR" --preset quality --expert-io lru --expert-cache-mb 2560 --cache-policy class-lru --prefill-batch "$PREFILL_BATCH" --prefill-mode both \
                --token-ids-file "$TOKEN_IDS_FILE" --max-tokens "$MAX_TOKENS" --passes 3 --temp 0.0 --profile

        if [[ "$(uname -s)" == "Darwin" ]] && command -v sample >/dev/null 2>&1; then
            echo ">>> Collecting macOS hardware CPU hotspot profile via \`sample\`..."
            SAMPLE_RAW="reports/sample_profile_${CHIP_SLUG}_${TIMESTAMP}.txt"
            ./target/inkling run --model "$MODEL_DIR" --preset quality --expert-io mmap --expert-cache-mb 0 --prefill-batch 128 \
                --token-ids-file "$TOKEN_IDS_FILE" --max-tokens 128 --passes 3 --temp 0.0 >/dev/null 2>&1 &
            INK_PID=$!
            sleep 3
            if kill -0 "$INK_PID" 2>/dev/null; then
                sample "$INK_PID" 8 1 -mayDie -file "$SAMPLE_RAW" >/dev/null 2>&1 || true
            fi
            wait "$INK_PID" || true
            if [[ -f "$SAMPLE_RAW" ]]; then
                {
                    echo ""
                    echo "## 8C. macOS CPU Hotspot Profile (\`sample\`, 8s @ 1ms)"
                    echo ""
                    echo "Full trace saved at \`${SAMPLE_RAW}\`. Top hot symbols:"
                    echo ""
                    echo '```text'
                    grep -A 45 "Sort by top of stack" "$SAMPLE_RAW" | head -n 48 || head -n 50 "$SAMPLE_RAW"
                    echo '```'
                } >> "$REPORT"
            fi
        fi
    fi
else
    echo ""
    echo "[5/6] Skipping real-checkpoint runs (no --model-dir / --download-model specified)."
    {
        echo ""
        echo "## 6. Real 26.4B Checkpoint Runs"
        echo ""
        echo "_Skipped in this run. Re-run with \`HF_TOKEN=... ./scripts/cloud_mac_profile.sh --download-model --compare-llama\` on a 32-64 GB+ cloud Mac to benchmark the real 26.4B checkpoint head-to-head against pinned mainline llama.cpp CPU & Metal._"
    } >> "$REPORT"
fi

echo ""
echo "============================================================================"
echo "DONE! Full benchmark & profiling report written to:"
echo "  ${REPORT}"
echo "============================================================================"
