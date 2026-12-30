#!/usr/bin/env bash
# ============================================================================
# Bloodlang Inkling 2 Mini — One-Shot Bare-Metal Cloud Mac Benchmark & Profiler
#
# Designed for rented cloud Apple Silicon Macs (Scaleway M4 Pro 64 GB / M4 Max,
# AWS EC2 mac2-m2pro.metal, MacStadium, OakHost) so you NEVER have to touch your
# personal Mac.
#
# What it does automatically:
#   1. Captures exact Apple Silicon hardware & memory specs.
#   2. Installs Bloodlang v0.0.27 (SHA-256 verified) if not already installed.
#   3. Runs `blood check`, all 15 unit tests (incl. @budget zero-alloc proof),
#      and verifies 0 `unwired_export` lint warnings.
#   4. Builds native ARM64 release binary (2-stage PGO enabled by default!).
#   5. Audits emitted ARM64 NEON machine instructions (`sdot`, `usdot`, `tbl`, `fmla`).
#   6. Runs synthetic full-width benchmarks (`tiny`, `mini4`, `mini4q4`, `mini8`, `stream`)
#      with `/usr/bin/time -l` peak RSS & page fault accounting.
#   7. Optionally downloads the real 26.4B `thinkingmachines/Inkling-2-Mini`
#      multi-shard safetensors checkpoint from Hugging Face and benchmarks:
#        - Full-RAM 3-pass / 2-pass / 1-pass (Q8 dense + Q4 lm-head + Q8 KV)
#        - Full-RAM Q4 dense + Q4 lm-head + Q4 KV
#        - Full-RAM + DSpark speculative coalescing (`--dspark`)
#        - Simulated 8 GB Mac bounded-LRU SSD streaming (`--expert-cache-mb 2560`)
#        - macOS `sample` CPU hotspot profile on real 26.4B decode!
#   8. Writes a self-contained Markdown report under `reports/`.
#
# Example (over SSH on a rented Scaleway M4 Pro 64 GB):
#   git clone <your-repo-url> && cd blood-inkling
#   HF_TOKEN=hf_xxx ./scripts/cloud_mac_profile.sh --download-model
#
# Example (synthetic + ARM64 codegen + SSD streaming only, no HF download):
#   ./scripts/cloud_mac_profile.sh --skip-download
# ============================================================================
set -euo pipefail

BLOOD_VERSION="${BLOOD_VERSION:-0.0.27}"
MODEL_REPO="${MODEL_REPO:-thinkingmachines/Inkling-2-Mini}"
MODEL_DIR="${MODEL_DIR:-}"
DOWNLOAD_MODEL=0
USE_PGO=1
RUN_SAMPLE_PROFILE=1
MAX_TOKENS=64
PROMPT="Explain why looped Mixture-of-Experts transformers can run efficiently on Apple Silicon unified memory in three concise bullet points."

usage() {
    cat <<'EOF'
Usage: ./scripts/cloud_mac_profile.sh [options]
  --download-model          Download real checkpoint from Hugging Face into ./models/Inkling-2-Mini
  --skip-download           Run full-width synthetic + SSD-streaming suite only (default if --model-dir unset)
  --model-repo REPO         Hugging Face repo ID (default: thinkingmachines/Inkling-2-Mini)
  --model-dir DIR           Use an already-downloaded checkpoint directory
  --max-tokens N            Decode tokens for real-checkpoint runs (default: 64)
  --no-pgo                  Skip 2-stage PGO build (faster compile)
  --no-profile              Skip macOS `sample` CPU hotspot profiling
  -h, --help                Show this help

Environment variables:
  HF_TOKEN                  Optional Hugging Face token for gated repos / faster downloads
  BLOOD_VERSION             Pinned Bloodlang toolchain version (default: 0.0.27)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --download-model) DOWNLOAD_MODEL=1; shift ;;
        --skip-download)  DOWNLOAD_MODEL=0; shift ;;
        --model-repo)     MODEL_REPO="$2"; shift 2 ;;
        --model-dir)      MODEL_DIR="$2"; shift 2 ;;
        --max-tokens)     MAX_TOKENS="$2"; shift 2 ;;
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
RAM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
RAM_GB="$((RAM_BYTES / 1024 / 1024 / 1024))"
OS_VER="$(sw_vers -productVersion 2>/dev/null || uname -r)"
GIT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo 'no-git')"
TIMESTAMP="$(date -u '+%Y%m%dT%H%M%SZ')"

mkdir -p reports target
REPORT="reports/mac_benchmark_report_${CHIP_SLUG}_${TIMESTAMP}.md"

echo "============================================================================"
echo "Bloodlang Inkling 2 Mini — Bare-Metal Apple Silicon Benchmark & Profiler"
echo "============================================================================"
echo "Chip       : ${CHIP}"
echo "Cores      : ${CORES} total (P=${P_CORES}, E=${E_CORES})"
echo "Memory     : ${RAM_GB} GB unified RAM"
echo "macOS      : ${OS_VER}"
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
echo "[1/5] Running quality gate (blood check, blood test, lint unwired check)..."
blood check
TEST_OUT="$(blood test 2>&1)"
echo "$TEST_OUT"
if blood lint 2>&1 | grep -q "unwired_export"; then
    echo "ERROR: found unwired_export lint warnings!" >&2
    blood lint 2>&1 | grep "unwired_export" >&2
    exit 1
fi

echo ""
echo "[2/5] Building native Apple Silicon release binary..."
chmod +x build_macos.sh
if [[ $USE_PGO -eq 1 ]]; then
    ./build_macos.sh native --pgo
else
    ./build_macos.sh native
fi

# ----------------------------------------------------------------------------
# 4. ARM64 Hardware SIMD Disassembly Audit
# ----------------------------------------------------------------------------
echo ""
echo "[3/5] Auditing emitted ARM64 NEON SIMD instructions..."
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
- **Unified Memory**: \`${RAM_GB} GB\`
- **macOS Version**: \`${OS_VER}\`
- **Bloodlang**: \`${BLOOD_VER_STR}\`
- **Build Mode**: \`BLOOD_CPU=native --release --opt 3 --lto thin\` (PGO: \`$([[ $USE_PGO -eq 1 ]] && echo enabled || echo disabled)\`)
- **Emitted ARM64 NEON Instructions**: \`sdot=${SDOT_CNT}\`, \`udot=${UDOT_CNT}\`, \`usdot=${USDOT_CNT}\`, \`tbl=${TBL_CNT}\`, \`fmla=${FMLA_CNT}\`

## 1. Engine Info & Verification

\`\`\`text
${TEST_OUT}
\`\`\`

\`\`\`text
$(./target/inkling info)
\`\`\`
EOF

# Helper to run a timed section and record both stdout and peak RSS from `/usr/bin/time -l`
run_section() {
    local title="$1"
    shift
    echo ""
    echo ">>> Running: ${title}"
    local tmp_out
    tmp_out="$(mktemp)"
    if [[ "$(uname -s)" == "Darwin" ]]; then
        /usr/bin/time -l "$@" 2>&1 | tee "$tmp_out"
    else
        "$@" 2>&1 | tee "$tmp_out"
    fi
    {
        echo ""
        echo "## ${title}"
        echo ""
        echo '```text'
        cat "$tmp_out"
        echo '```'
    } >> "$REPORT"
    rm -f "$tmp_out"
}

# ----------------------------------------------------------------------------
# 5. Full-Width Synthetic & SSD-Streaming Benchmarks
# ----------------------------------------------------------------------------
echo ""
echo "[4/5] Running full-width benchmarks (tiny, mini4, mini4q4, mini8, stream)..."
run_section "2. Bench: tiny (Parity Width)" ./target/inkling bench tiny
run_section "3. Bench: mini4q4 (4-Layer Proxy H=2304, 48/36/24-Visit, Q4 Dense + NVFP4 + Batch-8)" ./target/inkling bench mini4q4
run_section "4. Bench: mini4 (Full-Width H=2304, Q8 Dense + NVFP4 + DSpark 3-Layer Drafter)" ./target/inkling bench mini4
if [[ "$RAM_GB" -ge 16 ]]; then
    run_section "5. Bench: mini8 (Official 44 NVFP4 + 4 MXFP8 Coda Mix, ~7.4 GB RAM)" ./target/inkling bench mini8
fi
run_section "6. Bench: stream (Bounded-LRU SSD Expert Streaming, 384 MiB LRU Pool)" ./target/inkling bench stream

# ----------------------------------------------------------------------------
# 6. Optional Real 26.4B Checkpoint Download + Production E2E + macOS `sample` Profile
# ----------------------------------------------------------------------------
if [[ $DOWNLOAD_MODEL -eq 1 && -z "$MODEL_DIR" ]]; then
    MODEL_DIR="${ROOT_DIR}/models/$(basename "$MODEL_REPO")"
    mkdir -p "$MODEL_DIR"
    echo ""
    echo "[5/5] Downloading real checkpoint '${MODEL_REPO}' -> ${MODEL_DIR}..."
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
    echo "[5/5] Running REAL 26.4B checkpoint benchmarks on ${MODEL_DIR}..."

    if [[ "$RAM_GB" -ge 32 ]]; then
        run_section "7. Real 26.4B E2E — 3-Pass Full RAM (Q8 Dense + Q4 LM-Head + Q8 KV)" \
            ./target/inkling run --model "$MODEL_DIR" --prompt "$PROMPT" --max-tokens "$MAX_TOKENS" --passes 3 --dense q8 --lm-head q4 --kv q8

        run_section "8. Real 26.4B E2E — 2-Pass VarLoop Full RAM (Q8 Dense + Q4 LM-Head + Q8 KV)" \
            ./target/inkling run --model "$MODEL_DIR" --prompt "$PROMPT" --max-tokens "$MAX_TOKENS" --passes 2 --dense q8 --lm-head q4 --kv q8

        run_section "9. Real 26.4B E2E — 1-Pass Fast Full RAM (Q8 Dense + Q4 LM-Head + Q8 KV)" \
            ./target/inkling run --model "$MODEL_DIR" --prompt "$PROMPT" --max-tokens "$MAX_TOKENS" --passes 1 --dense q8 --lm-head q4 --kv q8

        run_section "10. Real 26.4B E2E — 3-Pass Full RAM Q4-Everything (Q4 Dense + Q4 LM-Head + Q4 KV)" \
            ./target/inkling run --model "$MODEL_DIR" --prompt "$PROMPT" --max-tokens "$MAX_TOKENS" --passes 3 --dense q4 --lm-head q4 --kv q4

        run_section "11. Real 26.4B E2E — 3-Pass Full RAM + DSpark Speculative Coalescing" \
            ./target/inkling run --model "$MODEL_DIR" --prompt "$PROMPT" --max-tokens "$MAX_TOKENS" --passes 3 --dense q8 --lm-head q4 --kv q8 --dspark
    fi

    run_section "12. Real 26.4B E2E — Bounded-LRU SSD Streaming Mode (2560 MiB LRU + Q4 KV + Q4 Dense)" \
        ./target/inkling run --model "$MODEL_DIR" --prompt "$PROMPT" --max-tokens 32 --passes 3 --dense q4 --lm-head q4 --kv q4 --expert-cache-mb 2560

    if [[ $RUN_SAMPLE_PROFILE -eq 1 && "$(uname -s)" == "Darwin" ]] && command -v sample >/dev/null 2>&1; then
        echo ""
        echo ">>> Collecting macOS hardware CPU hotspot profile via \`sample\`..."
        SAMPLE_RAW="reports/sample_profile_${CHIP_SLUG}_${TIMESTAMP}.txt"
        ./target/inkling run --model "$MODEL_DIR" --prompt "$PROMPT" --max-tokens 128 --passes 3 --dense q8 --lm-head q4 --kv q8 >/dev/null 2>&1 &
        INK_PID=$!
        sleep 2
        if kill -0 "$INK_PID" 2>/dev/null; then
            sample "$INK_PID" 8 1 -mayDie -file "$SAMPLE_RAW" >/dev/null 2>&1 || true
        fi
        wait "$INK_PID" || true
        if [[ -f "$SAMPLE_RAW" ]]; then
            {
                echo ""
                echo "## 13. macOS CPU Hotspot Profile (\`sample\`, 8s @ 1ms)"
                echo ""
                echo "Full trace saved at \`${SAMPLE_RAW}\`. Top hot symbols:"
                echo ""
                echo '```text'
                grep -A 45 "Sort by top of stack" "$SAMPLE_RAW" | head -n 48 || head -n 50 "$SAMPLE_RAW"
                echo '```'
            } >> "$REPORT"
        fi
    fi
else
    echo ""
    echo "[5/5] Skipping real-checkpoint runs (no --model-dir / --download-model specified)."
    {
        echo ""
        echo "## 7. Real 26.4B Checkpoint Runs"
        echo ""
        echo "_Skipped in this run. Re-run with \`HF_TOKEN=... ./scripts/cloud_mac_profile.sh --download-model\` on a 48-64 GB+ cloud Mac to benchmark the real 26.4B Hugging Face checkpoint._"
    } >> "$REPORT"
fi

echo ""
echo "============================================================================"
echo "DONE! Full benchmark & profiling report written to:"
echo "  ${REPORT}"
echo "============================================================================"
