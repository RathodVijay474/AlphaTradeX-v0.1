# Neural-Alpha Autonomous Quant Desk v1.0
# Author : Vijay Rathod
Full-lifecycle HFT system: **Signal Generation → Backtest Validation → C++20 Execution**.

## Architecture

```
Python Alpha Layer                       C++20 Execution Core
─────────────────────────                ────────────────────────────────
FeatureEngineer (FracDiff)              PoolAllocator<Order, 4096>
     │                                        │
RegimeClassifier (HMM)                  SPSCQueue<AlphaSignal, 1024>
     │                                        │
EnsembleForecast                        SignalProcessor (IPC reader)
  ├─ TimesFM 2.5 (trend)                      │
  ├─ Meta Prophet (seasonality)          OrderManager::process_next()
  └─ RSI mean-reversion                       │
     │                                   RiskGate (FCS deadband, pos limit)
SignalGenerator (Kelly sizing)               │
     │                                   KillSwitchGuard (SHM byte read)
RationaleMetadata (XAI)                      │
     │                                   ExchangeAdaptor (FIX 4.4 stub)
IPC Bridge (POSIX SHM ring)
     │
     ▼  /dev/shm/neural_alpha_signals (68-byte AlphaSignal packets)
     ▲
     │
RiskManager
  ├─ CorrelationMonitor (EWMA corr)
  ├─ GlobalKillSwitch (IPC byte)
  └─ MonteCarloEngine (1,000 paths)

PreflightProtocol
  ├─ WalkForwardOptimiser (5 folds)
  └─ MonteCarloSimulator (1,000 paths)

ContinuousLearner (Hedge algorithm, Page-Hinkley drift)
```

## Quick Start

```bash
# Python environment
pip install -r requirements.txt

# Fast validation (500 bars, no preflight)
python run_system_v1.py --quick --no-ipc

# Full run (1500 bars + WFO + MC gate)
python run_system_v1.py --no-ipc

# Build C++ execution engine
bash scripts/build_core.sh

# Full run with IPC bridge to C++ engine
./build/neural_alpha_engine --dry-run &
python run_system_v1.py
```

## Project Structure

```
neural_alpha/
├── alpha/                    # Intelligence layer
│   ├── signal_contract.py    # AlphaSignal (68-byte IPC schema)
│   ├── data_preprocessing.py # FeatureEngineer + FractionalDiff
│   ├── regime_detection.py   # GaussianHMM 3-state classifier
│   ├── forecast_ensemble.py  # TimesFM + Prophet + RSI ensemble
│   ├── sentiment_filter.py   # Macro/news sentiment gate
│   ├── signal_generator.py   # Full pipeline orchestrator
│   ├── rationale_metadata.py # XAI attribution (every signal)
│   └── continuous_learner.py # Hedge algo + Page-Hinkley drift
│
├── backtest/
│   ├── engine.py             # VectorisedBacktester, WFO, Monte Carlo
│   └── wfo_validator.py      # ValidationGate (WFO + MC combined)
│
├── risk/
│   ├── kill_switch.py        # GlobalKillSwitch + IPC SHM byte
│   ├── correlation_monitor.py# EWMA cross-asset corr + scaling
│   ├── monte_carlo.py        # 1,000-path bootstrap risk engine
│   ├── preflight.py          # Pre-flight protocol (4 gates)
│   └── risk_manager.py       # Unified per-bar risk orchestrator
│
├── ipc/
│   └── bridge.py             # IPCPublisher (POSIX SHM ring buffer)
│
├── execution/                # C++20 execution engine
│   ├── order_manager.hpp     # OrderManager + SPSCQueue + RiskGate
│   ├── pool_allocator.hpp    # PoolAllocator + ArenaAllocator
│   ├── spsc_queue.hpp        # Lock-free SPSC ring queue
│   ├── signal_processor.cpp  # IPC reader + CRC32 validation
│   ├── order_manager.cpp     # FIX adaptor + smoke test
│   ├── neural_alpha_engine.cpp # Main binary entry point
│   └── CMakeLists.txt        # C++20 build system
│
├── analytics/
│   └── dashboard.py          # Terminal + JSON + Markdown reports
│
├── config/
│   └── strategy_config.yaml  # All system parameters
│
├── scripts/
│   ├── build_core.sh         # C++ build script
│   └── run_backtest.sh       # Python run script
│
└── run_system_v1.py          # Master orchestrator (all 8 phases)
```

## IPC Contract

The `AlphaSignal` binary layout is **identical** between Python and C++:

| Offset | Type   | Field                | Description              |
|--------|--------|----------------------|--------------------------|
| 0      | int64  | timestamp_ns         | Nanosecond epoch         |
| 8      | double | fcs                  | Forecast Confidence Score ∈ (-1,+1) |
| 16     | int32  | regime               | 0=Trend 1=Range 2=HighVol |
| 24     | double | target_position      | Signed fractional position |
| 32     | double | volatility_target    | ATR-normalised vol target |
| 40     | int32  | sentiment_gate       | 0=BLOCK 1=ALLOW          |
| 48     | double | regime_prob_trending | P(Trending)              |
| 56     | double | regime_prob_range    | P(Range-Bound)           |
| 64     | double | regime_prob_highvol  | P(High-Vol)              |
| 68     | uint32 | checksum             | CRC32                    |

**Total: 68 bytes** — fits in one cache line (aligned to 64B boundary).

## Latency Budget (C++ hot path)

| Step                | Target    |
|---------------------|-----------|
| SHM signal dequeue  | ~10 ns    |
| CRC32 verify        | ~15 ns    |
| Kill-switch check   | ~5 ns     |
| Risk gate validate  | ~20 ns    |
| Kelly order sizing  | ~15 ns    |
| Pool allocate       | ~5 ns     |
| Exchange dispatch   | <5 µs     |
| **Total (excl. kernel)** | **~70 ns** |
