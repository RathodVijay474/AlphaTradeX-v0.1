#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════
# scripts/build_core.sh
# Build the C++20 Neural-Alpha Execution Engine
# ═══════════════════════════════════════════════════════════
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
EXEC_DIR="$PROJECT_ROOT/execution"
BUILD_DIR="$PROJECT_ROOT/build"

echo "══════════════════════════════════════════════"
echo "  Neural-Alpha Execution Engine — Build"
echo "  Source : $EXEC_DIR"
echo "  Output : $BUILD_DIR"
echo "══════════════════════════════════════════════"

# ── Check compiler ────────────────────────────────────────
if command -v clang++ &>/dev/null; then
    CXX=clang++
elif command -v g++ &>/dev/null; then
    CXX=g++
else
    echo "❌ No C++ compiler found. Install clang++ or g++." >&2
    exit 1
fi
echo "  Compiler : $($CXX --version | head -1)"

# ── CMake build ───────────────────────────────────────────
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

cmake "$EXEC_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$CXX" \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -G "Unix Makefiles"

cmake --build . --parallel "$(nproc 2>/dev/null || echo 4)"

echo ""
echo "══════════════════════════════════════════════"
echo "  ✅ Build complete"
echo "  Binary : $BUILD_DIR/neural_alpha_engine"
echo "  Test   : $BUILD_DIR/om_test"
echo "══════════════════════════════════════════════"

# ── Run smoke test ────────────────────────────────────────
if [[ -x "$BUILD_DIR/om_test" ]]; then
    echo ""
    echo "  Running smoke test..."
    "$BUILD_DIR/om_test"
    echo "  ✅ Smoke test passed"
fi
