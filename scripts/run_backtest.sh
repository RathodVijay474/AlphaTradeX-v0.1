#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════
# scripts/run_backtest.sh
# Run the Neural-Alpha backtest + validation pipeline
# ═══════════════════════════════════════════════════════════
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_ROOT"

echo "══════════════════════════════════════════════"
echo "  Neural-Alpha — Backtest Runner"
echo "══════════════════════════════════════════════"

MODE="${1:-full}"

case "$MODE" in
  quick)
    echo "  Mode: QUICK (500 bars, no preflight)"
    python run_system_v1.py --quick --no-ipc
    ;;
  full)
    echo "  Mode: FULL (1500 bars + WFO + MC)"
    python run_system_v1.py --no-ipc
    ;;
  validate)
    echo "  Mode: VALIDATE ONLY (preflight gate)"
    python run_system_v1.py --n-bars 1000 --no-ipc
    ;;
  live)
    echo "  Mode: LIVE (with IPC bridge to C++ engine)"
    python run_system_v1.py --n-bars 1500
    ;;
  *)
    echo "Usage: $0 [quick|full|validate|live]"
    exit 1
    ;;
esac

echo ""
echo "  ✅ Run complete. Reports → outputs/"
