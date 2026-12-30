#!/usr/bin/env bash
# ============================================================================
# Bloodlang Inkling 2 Mini — Apple Silicon macOS Native Build Script
#
# Builds a zero-dependency, native ARM64 (NEON + vtbl + smull/sdot) binary
# tuned for Apple Silicon (M1 / M2 / M3 / M4 / M4 Pro / M4 Max).
#
# Usage:
#   ./build_macos.sh                    # Auto-detect host Apple Silicon CPU
#   ./build_macos.sh apple-m4           # Explicit target CPU (apple-m1..m4)
#   ./build_macos.sh native --pgo       # 2-stage Profile-Guided Optimization
# ============================================================================
set -euo pipefail

CPU="${1:-native}"
USE_PGO=0
for arg in "$@"; do
    if [[ "$arg" == "--pgo" ]]; then
        USE_PGO=1
    fi
done

# On virtualized macOS 26 ("Apple M1 (Virtual)"), LLVM's -mcpu=native can fall back
# to generic arm64 without +dotprod (emitting sdot=0, a ~3x slowdown!). Map Apple
# Silicon hosts explicitly to apple-m1..m4 so NEON sdot is always emitted.
if [[ "$CPU" == "native" && "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]]; then
    BRAND="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
    case "$BRAND" in
        *M4*) CPU="apple-m4" ;;
        *M3*) CPU="apple-m3" ;;
        *M2*) CPU="apple-m2" ;;
        *)    CPU="apple-m1" ;;
    esac
fi

if ! command -v blood >/dev/null 2>&1; then
    if [[ -x "$HOME/.blood/bin/blood" ]]; then
        export PATH="$HOME/.blood/bin:$PATH"
    else
        echo "ERROR: 'blood' toolchain not found on PATH or in \$HOME/.blood/bin." >&2
        echo "Install Bloodlang v0.0.27+ first, then re-run ./build_macos.sh" >&2
        exit 1
    fi
fi

mkdir -p target

echo "=== Bloodlang Inkling 2 Mini — macOS Apple Silicon Build ==="
echo "Toolchain : $(blood --version 2>&1 || true)"
echo "Target CPU: BLOOD_CPU=${CPU}"
echo "PGO       : $([[ $USE_PGO -eq 1 ]] && echo 'enabled (2-stage)' || echo 'off')"
echo ""

echo "[1/3] Running blood check & unit tests..."
blood check
blood test

if [[ $USE_PGO -eq 1 ]]; then
    PROFDATA="llvm-profdata"
    if ! command -v "$PROFDATA" >/dev/null 2>&1; then
        if command -v xcrun >/dev/null 2>&1 && xcrun --find llvm-profdata >/dev/null 2>&1; then
            PROFDATA="$(xcrun --find llvm-profdata)"
        else
            echo "ERROR: llvm-profdata not found (install Xcode Command Line Tools: xcode-select --install)." >&2
            exit 1
        fi
    fi

    echo "[2/3] PGO Stage 1: Building instrumented binary & collecting profile..."
    rm -rf target/pgo-prof target/inkling.profdata target/inkling-pgo
    BLOOD_CPU="$CPU" blood build --release --opt 3 --lto thin --pgo generate=target/pgo-prof -o target/inkling-pgo
    ./target/inkling-pgo bench tiny >/dev/null
    "$PROFDATA" merge -output=target/inkling.profdata target/pgo-prof/*.profraw

    echo "[3/3] PGO Stage 2: Building PGO-optimized release binary -> target/inkling..."
    BLOOD_CPU="$CPU" blood build --release --opt 3 --lto thin --pgo use=target/inkling.profdata -o target/inkling
    rm -rf target/pgo-prof target/inkling-pgo target/inkling.profdata
else
    echo "[2/3] Building release binary (--release --opt 3 --lto thin) -> target/inkling..."
    BLOOD_CPU="$CPU" blood build --release --opt 3 --lto thin -o target/inkling
    echo "[3/3] Verifying binary..."
fi

./target/inkling info
echo ""
echo "Build complete! Example commands:"
echo "  ./target/inkling bench mini4q4          # Full-width 48-visit Q4-dense benchmark (in-RAM)"
echo "  ./target/inkling bench stream           # Bounded-LRU SSD expert streaming benchmark (8 GB Mac mode)"
echo "  ./target/inkling bench mini8            # Official 44 NVFP4 + 4 MXFP8 mix benchmark"
echo ""
echo "  # 8 GB Mac (e.g. M2 8 GB): SSD expert streaming + Q4 KV + Q4 dense + Q4 lm-head"
echo "  ./target/inkling run --model /path/to/Inkling-2-Mini --prompt 'Hello!' --passes 3 --dense q4 --lm-head q4 --kv q4 --expert-cache-mb 2560"
echo ""
echo "  # 32-64 GB Mac (e.g. M4 Pro 48/64 GB): Full RAM + DSpark speculative coalescing"
echo "  ./target/inkling run --model /path/to/Inkling-2-Mini --prompt 'Hello!' --passes 3 --dense q8 --lm-head q4 --kv q8 --dspark"
