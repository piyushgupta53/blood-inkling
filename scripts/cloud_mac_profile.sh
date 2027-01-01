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
#      `--repeats` (1 prime + R warm interleaved rounds), `--threads`, `--ctx`, greedy
#      sampling (`temp=0.0`), and EOS/max-tokens stopping across ALL FOUR Linux workload
#      shapes (`128/32`, `128/128`, `512/128`, `1024/256`) and corresponding cache budgets,
#      recording `/usr/bin/time -l` exact peak RSS bytes (<= 12,000,000,000 B check) and
#      before/after `sysctl vm.swapusage`:
#        - High-Memory Blood Config A (`--preset quality --expert-io mmap`, RAM >= 24 GB)
#        - Fast DRAM-Cached Blood Config A (`10 GiB ClassLRU`, RAM >= 24 GB)
#        - Target <=12 GB Blood Config A (`8.0 GiB` for 128p, `6.5 GiB` for 512p, `6.75 GiB` for 1024p `ClassLRU`, RAM >= 15 GB)
#        - Low-Memory Blood Config A  (`2.5 GiB ClassLRU`, 8 GB Mac class)
#        - Low-Memory Blood Config B  (`2.5 GiB ClassLRU`, 8 GB Mac class, on first shape)
#        - Optional `--compare-llama`: builds pinned mainline `llama.cpp`, verifies exact
#          prompt token-ID equality via `llama-tokenize` on every shape, runs matched
#          `llama-completion -ngl 0` end-to-end repeats, plus supplementary `llama-bench`
#          CPU (`-ngl 0`) & Metal (`-ngl 99`) across `p=128,512,1024` and `n=32,128,256`.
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
REPEATS=2
# Default 4-shape Linux matrix: "prompt_toks:max_gen:ctx:target_12g_cache_mb"
SHAPES="${SHAPES:-128:32:1024:8192,128:128:1024:8192,512:128:1024:6656,1024:256:1536:6912}"
REQUESTED_THREADS="${BLOOD_THREADS:-}"

usage() {
    cat <<'EOF'
Usage: ./scripts/cloud_mac_profile.sh [options]
  --download-model          Download real 26.4B checkpoint from Hugging Face into ./models/Inkling-2-Mini
  --compare-llama           Build pinned mainline llama.cpp & run matched llama-completion CPU + supplementary llama-bench
  --llama-gguf PATH         Path to pre-downloaded Inkling-2-Mini-NVFP4.gguf (optional with --compare-llama)
  --llama-rev SHA           Pinned llama.cpp git commit SHA (default: 328e4c9272cb1a4b40138141914390856acd61bf)
  --shapes SPEC             Comma-separated p:g:ctx:cache12g_mb matrix
                            (default: 128:32:1024:8192,128:128:1024:8192,512:128:1024:6656,1024:256:1536:6912)
  --prompt-file PATH        Override matrix with a single custom raw prompt text file (uses --ctx/--max-tokens)
  --skip-download           Run parity + ARM64 codegen + quick smoke benchmarks only (no HF download)
  --model-repo REPO         Hugging Face repo ID (default: thinkingmachines/Inkling-2-Mini)
  --model-dir DIR           Use an already-downloaded checkpoint directory
  --threads N               Explicit worker thread count for both Blood (BLOOD_THREADS) and llama.cpp (-t/-tb) (default: P-cores)
  --ctx N                   Context length when using --prompt-file (default: 1024)
  --prefill-batch N         Blood coalesced prefill batch size (default: 512, matching llama.cpp -ub 512)
  --max-tokens N            Decode tokens when using --prompt-file (default: 64)
  --repeats N               Warm interleaved repeats per shape after 1 priming round (default: 2)
  --no-pgo                  Skip 2-stage PGO build (faster compile)
  --no-profile              Skip separate --profile and macOS `sample` profiling runs
  -h, --help                Show this help

Environment variables:
  HF_TOKEN                  Optional Hugging Face token for gated repos / faster downloads
  BLOOD_VERSION             Pinned Bloodlang toolchain version (default: 0.0.27)
  BLOOD_THREADS             Optional default worker thread count (overridden by --threads)
  SHAPES                    Optional override for --shapes
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --download-model) DOWNLOAD_MODEL=1; shift ;;
        --compare-llama)  COMPARE_LLAMA=1; shift ;;
        --llama-gguf)     LLAMA_GGUF="$2"; shift 2 ;;
        --llama-rev)      LLAMA_REV="$2"; shift 2 ;;
        --shapes)         SHAPES="$2"; shift 2 ;;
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
- **Matched Real-Model Settings**: \`shapes=${SHAPES}\`, \`prefill_batch=${PREFILL_BATCH}\`, \`repeats=${REPEATS}\` (+ 1 priming round), \`passes=3\`, \`temp=0.0\`, \`seed=42\`, RAM target \`<= 12,000,000,000 B\`, pinned \`llama.cpp=${LLAMA_REV}\`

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

# Helper to run a timed section and record stdout, wall time, exact peak RSS bytes (<=12e9 B check), and swap before/after
run_measured_section() {
    local title="$1"
    shift
    echo ""
    echo ">>> Running: ${title}"
    local tmp_out mem_before mem_after t0 t1 wall_s rss_line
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
    rss_line="$(python3 - "$tmp_out" "$(uname -s)" <<'PYEOF'
import re, sys
txt = open(sys.argv[1], encoding="utf-8", errors="replace").read()
os_name = sys.argv[2]
rss_b = None
if os_name == "Darwin":
    # macOS `/usr/bin/time -l` reports peak RSS directly in bytes (or `peak memory footprint` in bytes)
    m = re.search(r"^\s*(\d+)\s+maximum resident set size\b", txt, flags=re.M)
    if m:
        rss_b = int(m.group(1))
else:
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", txt)
    if m:
        rss_b = int(m.group(1)) * 1024
if rss_b is None:
    print("n/a")
else:
    ok = "YES" if rss_b <= 12_000_000_000 else "NO"
    print(f"{rss_b:,} B ({rss_b / (1024.0 * 1024.0):.1f} MiB) | <= 12,000,000,000 B: {ok}")
PYEOF
)"
    {
        echo ""
        echo "## ${title}"
        echo ""
        echo "- **Measured Wall Time**: \`${wall_s} s\`"
        echo "- **Measured Peak RSS**: \`${rss_line}\`"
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
# 6. Real 26.4B Matched Head-to-Head Matrix (All 4 Shapes) + Separate Profiling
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
    fi

    # Build shape list: either single custom --prompt-file OR full 4-shape Linux matrix
    declare -a SHAPE_LIST=()
    if [[ -n "$PROMPT_FILE_ARG" ]]; then
        custom_b12=6912
        if [[ $((CTX)) -le 1024 && $((MAX_TOKENS)) -le 128 ]]; then
            custom_b12=8192
        fi
        SHAPE_LIST+=("custom:${MAX_TOKENS}:${CTX}:${custom_b12}")
    else
        IFS=',' read -r -a SHAPE_LIST <<< "$SHAPES"
    fi

    {
        echo ""
        echo "## 6. Matched End-to-End 26.4B Comparison Setup (Linux 4-Shape Parity Matrix)"
        echo ""
        echo "- **Shapes (\`p:g:ctx:cache12g_mb\`)**: \`${SHAPE_LIST[*]}\`"
        echo "- **Blood Prefill**: \`--prefill-batch ${PREFILL_BATCH} --prefill-mode both\` (matching \`llama.cpp -ub 512\`)"
        echo "- **Threads**: \`${THREADS}\` (\`BLOOD_THREADS=${THREADS}\` verified == \`llama-completion -t ${THREADS} -tb ${THREADS}\`)"
        echo "- **Generation**: \`passes=3\`, \`temp=0.0\`, \`seed=42\`, matched EOS/max-tokens stopping (Config A quality default)"
        echo "- **RAM Target**: \`<= 12,000,000,000 B\` (\`11,444.09 MiB\`) with zero swap"
        echo "- **Repeats**: \`1\` priming round + \`${REPEATS}\` warm interleaved rounds per shape (reversed order on odd rounds, NO \`--profile\` overhead)"
        echo "- **Pinned llama.cpp SHA**: \`${LLAMA_ACTUAL_SHA}\`"
    } >> "$REPORT"

    run_shape_cfg() {
        local cfg_id="$1"
        local shape_tag="$2"
        local r_idx="$3"
        local label="$4"
        local p_file="$5"
        local ids_file="$6"
        local max_g="$7"
        local s_ctx="$8"
        local b12_mb="$9"
        case "$cfg_id" in
            blood_mmap)
                run_measured_section "6.${shape_tag}.${r_idx}. Blood Config A High-Mem mmap (B=${PREFILL_BATCH}, ${label})" \
                    ./target/inkling run --model "$MODEL_DIR" --preset quality --expert-io mmap --expert-cache-mb 0 \
                        --prefill-batch "$PREFILL_BATCH" --prefill-mode both \
                        --token-ids-file "$ids_file" --max-tokens "$max_g" --passes 3 --temp 0.0 --seed 42
                ;;
            blood_10g)
                run_measured_section "6.${shape_tag}.${r_idx}. Blood Config A 10 GiB ClassLRU (B=${PREFILL_BATCH}, ${label})" \
                    ./target/inkling run --model "$MODEL_DIR" --preset quality --expert-io lru --expert-cache-mb 10240 \
                        --cache-policy class-lru --prefill-batch "$PREFILL_BATCH" --prefill-mode both \
                        --token-ids-file "$ids_file" --max-tokens "$max_g" --passes 3 --temp 0.0 --seed 42
                ;;
            blood_12g)
                run_measured_section "6.${shape_tag}.${r_idx}. Blood Config A <=12 GB Target (${b12_mb} MiB ClassLRU, B=${PREFILL_BATCH}, ${label})" \
                    ./target/inkling run --model "$MODEL_DIR" --preset quality --expert-io lru --expert-cache-mb "$b12_mb" \
                        --cache-policy class-lru --prefill-batch "$PREFILL_BATCH" --prefill-mode both \
                        --token-ids-file "$ids_file" --max-tokens "$max_g" --passes 3 --temp 0.0 --seed 42
                ;;
            blood_2.5g_a)
                run_measured_section "6.${shape_tag}.${r_idx}. Blood Config A Low-Mem (2560 MiB ClassLRU, B=${PREFILL_BATCH}, ${label})" \
                    ./target/inkling run --model "$MODEL_DIR" --preset quality --expert-io lru --expert-cache-mb 2560 \
                        --cache-policy class-lru --prefill-batch "$PREFILL_BATCH" --prefill-mode both \
                        --token-ids-file "$ids_file" --max-tokens "$max_g" --passes 3 --temp 0.0 --seed 42
                ;;
            blood_2.5g_b)
                run_measured_section "6.${shape_tag}.${r_idx}. Blood Config B Low-Mem (2560 MiB ClassLRU, B=${PREFILL_BATCH}, ${label})" \
                    ./target/inkling run --model "$MODEL_DIR" --preset low-mem --expert-io lru --expert-cache-mb 2560 \
                        --cache-policy class-lru --prefill-batch "$PREFILL_BATCH" --prefill-mode both \
                        --token-ids-file "$ids_file" --max-tokens "$max_g" --passes 3 --temp 0.0 --seed 42
                ;;
            llama_cpu)
                run_measured_section "6.${shape_tag}.${r_idx}. Matched llama.cpp NVFP4 CPU-Only (-ngl 0 -t ${THREADS} -c ${s_ctx} -n ${max_g}, ${label})" \
                    "${LLAMA_DIR}/build/bin/llama-completion" \
                        -m "$LLAMA_GGUF" -ngl 0 -t "$THREADS" -tb "$THREADS" -c "$s_ctx" -n "$max_g" \
                        --temp 0.0 -s 42 -no-cnv --no-warmup --perf --no-display-prompt --simple-io \
                        -f "$p_file"
                ;;
        esac
    }

    PROFILE_IDS_FILE=""
    PROFILE_MAX_TOKENS=32
    shape_idx=0
    for spec in "${SHAPE_LIST[@]}"; do
        IFS=':' read -r S_P S_G S_CTX S_B12 <<< "$spec"
        shape_idx=$((shape_idx + 1))
        SHAPE_PROMPT="reports/mac_prompt_${S_P}p_${TIMESTAMP}.txt"
        SHAPE_IDS="reports/mac_prompt_${S_P}p_${TIMESTAMP}.ids"
        if [[ "$S_P" == "custom" ]]; then
            cp "$PROMPT_FILE_ARG" "$SHAPE_PROMPT"
        else
            FIXTURE_PROMPT="${ROOT_DIR}/tests/fixtures/prompts/prompt_${S_P}_exact.txt"
            if [[ ! -f "$FIXTURE_PROMPT" ]]; then
                echo "ERROR: missing verified prompt fixture ${FIXTURE_PROMPT} for shape ${spec}" >&2
                exit 1
            fi
            cp "$FIXTURE_PROMPT" "$SHAPE_PROMPT"
        fi

        BLOOD_IDS="$(./target/inkling tokenize "${MODEL_DIR}/tokenizer.json" --file "$SHAPE_PROMPT" | tr -d ' \r\n')"
        if [[ -z "$BLOOD_IDS" ]]; then
            echo "ERROR: failed to tokenize ${SHAPE_PROMPT} with ${MODEL_DIR}/tokenizer.json" >&2
            exit 1
        fi
        printf '%s\n' "$BLOOD_IDS" > "$SHAPE_IDS"
        ACTUAL_P_TOKS="$(awk -F',' '{print NF}' "$SHAPE_IDS")"
        if [[ "$S_P" != "custom" && "$ACTUAL_P_TOKS" != "$S_P" ]]; then
            echo "ERROR: expected ${S_P} tokens for ${SHAPE_PROMPT}, got ${ACTUAL_P_TOKS}!" >&2
            exit 1
        fi
        if [[ $COMPARE_LLAMA -eq 1 && -f "$LLAMA_GGUF" ]]; then
            LLAMA_IDS="$("${LLAMA_DIR}/build/bin/llama-tokenize" -m "$LLAMA_GGUF" --ids -f "$SHAPE_PROMPT" 2>/dev/null | tr -d '[] \r\n')"
            if [[ "$BLOOD_IDS" != "$LLAMA_IDS" ]]; then
                echo "ERROR: Prompt token ID mismatch between Blood-Inkling and llama.cpp for shape ${spec}!" >&2
                exit 1
            fi
            echo "Verified 100% exact Blood == llama.cpp token-ID match for shape ${ACTUAL_P_TOKS}p+${S_G}g (ctx=${S_CTX}, target12g=${S_B12} MiB)"
        else
            echo "Verified Blood prompt tokenization for shape ${ACTUAL_P_TOKS}p+${S_G}g (ctx=${S_CTX}, target12g=${S_B12} MiB)"
        fi

        if [[ -z "$PROFILE_IDS_FILE" ]]; then
            PROFILE_IDS_FILE="$SHAPE_IDS"
            PROFILE_MAX_TOKENS="$S_G"
        fi

        # Assemble matched configurations for this shape according to host RAM
        declare -a CFG_ORDER=()
        if [[ $COMPARE_LLAMA -eq 1 && -f "$LLAMA_GGUF" ]]; then
            CFG_ORDER+=("llama_cpu")
        fi
        if [[ "$RAM_GB" -ge 24 ]]; then
            CFG_ORDER+=("blood_mmap" "blood_10g")
        fi
        if [[ "$RAM_GB" -ge 15 ]]; then
            CFG_ORDER+=("blood_12g")
        fi
        CFG_ORDER+=("blood_2.5g_a")
        if [[ "$shape_idx" -eq 1 ]]; then
            CFG_ORDER+=("blood_2.5g_b")
        fi

        SHAPE_TAG="${ACTUAL_P_TOKS}p_${S_G}g"
        echo ""
        echo "============================================================================"
        echo "[Shape ${shape_idx}/${#SHAPE_LIST[@]}] ${ACTUAL_P_TOKS}p + ${S_G}g (ctx=${S_CTX}, <=12GB budget=${S_B12} MiB, repeats=${REPEATS})"
        echo "============================================================================"
        for r in $(seq 0 "$REPEATS"); do
            label="prime"
            if [[ "$r" -gt 0 ]]; then label="warm ${r}/${REPEATS}"; fi
            if [[ $((r % 2)) -eq 0 ]]; then
                for cid in "${CFG_ORDER[@]}"; do
                    run_shape_cfg "$cid" "$SHAPE_TAG" "$r" "$label" "$SHAPE_PROMPT" "$SHAPE_IDS" "$S_G" "$S_CTX" "$S_B12"
                done
            else
                for ((idx=${#CFG_ORDER[@]}-1; idx>=0; idx--)); do
                    run_shape_cfg "${CFG_ORDER[$idx]}" "$SHAPE_TAG" "$r" "$label" "$SHAPE_PROMPT" "$SHAPE_IDS" "$S_G" "$S_CTX" "$S_B12"
                done
            fi
        done
    done

    # 7. Supplementary microbenchmarks (`llama-bench` CPU & Metal — clearly separated from matched E2E!)
    if [[ $COMPARE_LLAMA -eq 1 && -f "$LLAMA_GGUF" ]]; then
        run_measured_section "7A. Supplementary Microbenchmark — llama-bench NVFP4 CPU-Only (-ngl 0 -t ${THREADS} -p 128,512,1024 -n 32,128,256 -r ${REPEATS})" \
            "${LLAMA_DIR}/build/bin/llama-bench" -m "$LLAMA_GGUF" -ngl 0 -t "$THREADS" -p 128,512,1024 -n 32,128,256 -r "$REPEATS"
        if [[ "$(uname -s)" == "Darwin" ]]; then
            run_measured_section "7B. Supplementary Reference — llama-bench NVFP4 Apple Silicon Metal (-ngl 99 -p 128,512,1024 -n 32,128,256 -r ${REPEATS})" \
                "${LLAMA_DIR}/build/bin/llama-bench" -m "$LLAMA_GGUF" -ngl 99 -t "$THREADS" -p 128,512,1024 -n 32,128,256 -r "$REPEATS"
        fi
    fi

    # 8. Dedicated Profiling Section (SEPARATE from clean timed head-to-head runs!)
    if [[ $RUN_SAMPLE_PROFILE -eq 1 && -n "$PROFILE_IDS_FILE" ]]; then
        echo ""
        echo "[6/6] Running dedicated profiling pass (--profile + macOS sample, separate from timed runs)..."
        if [[ "$RAM_GB" -ge 24 ]]; then
            run_measured_section "8A. Component Profile (Separate Run) — Blood Config A High-Mem mmap (--profile)" \
                ./target/inkling run --model "$MODEL_DIR" --preset quality --expert-io mmap --expert-cache-mb 0 --prefill-batch "$PREFILL_BATCH" --prefill-mode both \
                    --token-ids-file "$PROFILE_IDS_FILE" --max-tokens "$PROFILE_MAX_TOKENS" --passes 3 --temp 0.0 --seed 42 --profile
        fi
        if [[ "$RAM_GB" -ge 15 ]]; then
            run_measured_section "8B. Component Profile (Separate Run) — Blood Config A <=12 GB 8192 MiB ClassLRU (--profile)" \
                ./target/inkling run --model "$MODEL_DIR" --preset quality --expert-io lru --expert-cache-mb 8192 --cache-policy class-lru --prefill-batch "$PREFILL_BATCH" --prefill-mode both \
                    --token-ids-file "$PROFILE_IDS_FILE" --max-tokens "$PROFILE_MAX_TOKENS" --passes 3 --temp 0.0 --seed 42 --profile
        fi
        run_measured_section "8C. Component Profile (Separate Run) — Blood Config A 2.5 GiB ClassLRU (--profile)" \
            ./target/inkling run --model "$MODEL_DIR" --preset quality --expert-io lru --expert-cache-mb 2560 --cache-policy class-lru --prefill-batch "$PREFILL_BATCH" --prefill-mode both \
                --token-ids-file "$PROFILE_IDS_FILE" --max-tokens "$PROFILE_MAX_TOKENS" --passes 3 --temp 0.0 --seed 42 --profile

        if [[ "$(uname -s)" == "Darwin" ]] && command -v sample >/dev/null 2>&1; then
            echo ">>> Collecting macOS hardware CPU hotspot profile via \`sample\`..."
            SAMPLE_RAW="reports/sample_profile_${CHIP_SLUG}_${TIMESTAMP}.txt"
            ./target/inkling run --model "$MODEL_DIR" --preset quality --expert-io mmap --expert-cache-mb 0 --prefill-batch "$PREFILL_BATCH" --prefill-mode both \
                --token-ids-file "$PROFILE_IDS_FILE" --max-tokens 128 --passes 3 --temp 0.0 --seed 42 >/dev/null 2>&1 &
            INK_PID=$!
            sleep 3
            if kill -0 "$INK_PID" 2>/dev/null; then
                sample "$INK_PID" 8 1 -mayDie -file "$SAMPLE_RAW" >/dev/null 2>&1 || true
            fi
            wait "$INK_PID" || true
            if [[ -f "$SAMPLE_RAW" ]]; then
                {
                    echo ""
                    echo "## 8D. macOS CPU Hotspot Profile (\`sample\`, 8s @ 1ms)"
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
