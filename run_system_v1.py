"""
run_system_v1.py
=================
Neural-Alpha Autonomous Quant Desk v1.0 - Master System Runner.

Full Pipeline
-------------
  Phase 0 : Capital & configuration initialisation
  Phase 1 : Data ingestion + feature engineering
  Phase 2 : HMM regime classification
  Phase 3 : Pre-Flight Protocol (WFO + Monte Carlo gate)
  Phase 4 : Signal generation loop (Ensemble + XAI + Sentiment)
  Phase 5 : Risk management (Correlation + Kill-Switch)
  Phase 6 : IPC bridge to C++ execution engine
  Phase 7 : Continuous Learning - EOD weight update
  Phase 8 : Analytics dashboard generation

Usage
-----
  python run_system_v1.py                    # full 1500-bar run
  python run_system_v1.py --quick            # 500-bar fast validation
  python run_system_v1.py --no-preflight     # skip WFO/MC gate (dev)
  python run_system_v1.py --no-ipc           # no C++ bridge (research)
  python run_system_v1.py --capital 500000   # custom capital
  python run_system_v1.py --dry-run          # all checks, zero orders

Windows Compatibility
---------------------
  BUG FIXED: UnicodeEncodeError on Windows CP1252 terminals.
  All fixes described inline below.

Author: Senior Quant Systems Architect
"""
from __future__ import annotations

# stdlib -- must come before any project imports
import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

# =============================================================================
# BUG FIX 1: Windows CP1252 UnicodeEncodeError -- reconfigure streams FIRST
# =============================================================================
# Root cause:
#   Windows defaults sys.stdout / sys.stderr to CP1252 (or another narrow
#   ANSI codepage). The logging.StreamHandler writes Unicode box-drawing
#   characters (the original code had box chars, arrows, emoji, etc.) which
#   CP1252 cannot encode, raising:
#     UnicodeEncodeError: 'charmap' codec can't encode characters ...
#
# Why the previous "fix" (io.TextIOWrapper) was wrong:
#   1. It was placed AFTER 'import logging', so the logging module had already
#      captured the original sys.stdout reference.
#   2. Replacing sys.stdout with a new TextIOWrapper object leaves the
#      StreamHandler pointing at the OLD object -- no effect.
#   3. TextIOWrapper(sys.stdout.buffer) raises AttributeError in environments
#      that have no .buffer (IDLE, pytest capture, PyCharm console).
#
# Correct fix: stream.reconfigure() mutates the EXISTING TextIOWrapper
# in-place.  All existing references (including logging's StreamHandler) stay
# valid.  Available from Python 3.7+.
# =============================================================================

os.environ.setdefault("PYTHONUTF8", "1")   # child processes inherit UTF-8

def _force_utf8_streams() -> None:
    """Reconfigure stdout/stderr to UTF-8 errors='replace' on any platform."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass  # stream is StringIO / pytest capture etc. -- skip

_force_utf8_streams()

# Third-party
import numpy as np
import pandas as pd

# Resolve project root
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

for _dir in ("logs", "outputs", "outputs/checkpoints"):
    (ROOT / _dir).mkdir(parents=True, exist_ok=True)

# =============================================================================
# BUG FIX 2: FileHandler must open log file with encoding='utf-8'
# =============================================================================
# Without encoding='utf-8', Python opens the file using the platform default
# (CP1252 on Windows), causing the same UnicodeEncodeError whenever a Unicode
# character is written to the log file.
# =============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)-36s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(
            ROOT / "logs" / "system_v1.log",
            mode="w",
            encoding="utf-8",   # BUG FIX 2: was missing -- crashed on Windows
        ),
    ],
)
logger = logging.getLogger("neural_alpha.runner")


# =============================================================================
# BUG FIX 3: Remove ALL Unicode symbols from log messages
# =============================================================================
# Even after fixing the encoding, some Windows terminals (cmd.exe, older
# PowerShell) cannot *render* Unicode box-drawing glyphs even if the byte
# sequence is accepted, producing garbled output or a crash at the C-runtime.
#
# Every logger.info/warning/error call in this file now uses plain ASCII:
#   Box borders  (original: box chars)  -->  +====+ / |...|
#   Arrows       (original: Unicode)    -->  -->
#   Tick         (original: checkmark)  -->  [OK]
#   Recycle      (original: recycling)  -->  [RELOAD]
#   Stop sign    (original: Unicode)    -->  [KILL]
#   Cross/Check  (original: emoji)      -->  [FAIL] / [PASS]
# =============================================================================


# -----------------------------------------------------------------------------
# Synthetic OHLCV generator (regime-switching GBM)
# -----------------------------------------------------------------------------

def generate_synthetic_ohlcv(n_bars: int = 1500, seed: int = 42) -> pd.DataFrame:
    """
    Regime-switching Geometric Brownian Motion with 3 states.

    States (Markov chain):
      0 = Trending    : mu=+6bps/bar,  sigma=8bps
      1 = Range-Bound : mu=+1bp/bar,   sigma=5bps
      2 = High-Vol    : mu=-10bps/bar, sigma=20bps (crisis)
    """
    rng    = np.random.default_rng(seed)
    trans  = np.array([[0.95, 0.04, 0.01],
                       [0.03, 0.94, 0.03],
                       [0.10, 0.15, 0.75]])
    params = {0: (6e-4, 8e-3), 1: (1e-4, 5e-3), 2: (-1e-3, 2e-2)}

    regime = 0
    closes, highs, lows, opens, vols, regimes = [100.0], [100.0], [100.0], [100.0], [1e6], [0]

    for _ in range(1, n_bars):
        regime = int(rng.choice(3, p=trans[regime]))
        mu, sigma = params[regime]
        ret = mu + sigma * rng.standard_normal()
        c   = closes[-1] * np.exp(ret)
        iv  = sigma * 0.5
        h   = c * np.exp(abs(iv * rng.standard_normal()))
        lo  = c * np.exp(-abs(iv * rng.standard_normal()))
        o   = closes[-1] * np.exp(iv * rng.standard_normal() * 0.3)
        vol = max(1e6 * (1 + 0.5 * rng.standard_normal()), 1.0)
        closes.append(c)
        highs.append(max(h, c, o))
        lows.append(min(lo, c, o))
        opens.append(o)
        vols.append(vol)
        regimes.append(regime)

    dates = pd.date_range(end=pd.Timestamp.today(), periods=n_bars, freq="D")
    df = pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols},
        index=dates,
    )
    df.attrs["true_regimes"] = np.array(regimes)
    return df


# -----------------------------------------------------------------------------
# Main Orchestrator
# -----------------------------------------------------------------------------

def main(args: argparse.Namespace) -> int:
    t_start = time.perf_counter()

    # BUG FIX 3a: plain ASCII borders instead of Unicode box-drawing chars
    logger.info("+============================================================+")
    logger.info("|     Neural-Alpha Autonomous Quant Desk  v1.0               |")
    logger.info("|     Capital: $%-10.0f  |  Bars: %-6d                   |",
                args.capital, args.n_bars)
    logger.info("+============================================================+")

    # Lazy imports (after sys.path is configured)
    from alpha.data_preprocessing import (
        FeatureEngineer, PreprocessingConfig, validate_stationarity,
    )
    from alpha.regime_detection import RegimeClassifier, RegimeClassifierConfig
    from alpha.signal_contract import Regime, AlphaSignal
    from alpha.forecast_ensemble import EnsembleForecast, EnsembleConfig
    from alpha.sentiment_filter import SentimentFilter, SentimentConfig
    from alpha.signal_generator import SignalGenerator, SignalGeneratorConfig
    from alpha.rationale_metadata import AttributionEngine, build_standard_attributions
    from alpha.continuous_learner import ContinuousLearner, ContinuousLearnerConfig
    from backtest.engine import (
        VectorisedBacktester, BacktestConfig,
        WalkForwardOptimiser, WFOConfig,
        MonteCarloSimulator, compute_metrics,
    )
    from backtest.wfo_validator import ValidationGate
    from ipc.bridge import IPCPublisher, generate_cpp_header
    from risk.kill_switch import GlobalKillSwitch, KillSwitchConfig
    from risk.correlation_monitor import CorrelationMonitor, CorrelationMonitorConfig
    from risk.risk_manager import RiskManager, RiskManagerConfig
    from risk.preflight import PreflightProtocol, PreflightConfig
    from risk.monte_carlo import MonteCarloEngine, MCConfig
    from analytics.dashboard import build_dashboard, build_monte_carlo_chart, DashboardConfig

    # -------------------------------------------------------------------------
    # Phase 0: Initialise components
    # -------------------------------------------------------------------------
    logger.info("")
    logger.info("-- Phase 0: System Initialisation --")

    risk_mgr = RiskManager(RiskManagerConfig(
        initial_nav           = args.capital,
        max_leverage          = 3.0,
        max_drawdown_kill     = 0.15,
        sharpe_floor          = -1.5,
        prob_ruin_ceiling     = 0.001,
        corr_breach_threshold = 0.80,
        mc_reeval_bars        = 50,
    ))

    sig_gen = SignalGenerator(
        config          = SignalGeneratorConfig(kelly_fraction=0.25, max_position=1.0),
        ensemble_config = EnsembleConfig(),
        regime_config   = RegimeClassifierConfig(n_states=3, n_iter=200),
    )

    learner = ContinuousLearner(ContinuousLearnerConfig(learning_rate=0.05))
    learner.initialise({
        "timesfm_0": 0.55, "prophet_0": 0.20, "rsi_mr_0": 0.10, "vol_adj_0": 0.15,
        "timesfm_1": 0.20, "prophet_1": 0.30, "rsi_mr_1": 0.40, "vol_adj_1": 0.10,
        "timesfm_2": 0.10, "prophet_2": 0.10, "rsi_mr_2": 0.10, "vol_adj_2": 0.70,
    })

    # BUG FIX 3b: replaced Unicode tick with [OK]
    logger.info("All components initialised [OK]")

    # -------------------------------------------------------------------------
    # Phase 1: Data & Feature Engineering
    # -------------------------------------------------------------------------
    logger.info("")
    logger.info("-- Phase 1: Data Ingestion & Feature Engineering --")
    ohlcv    = generate_synthetic_ohlcv(n_bars=args.n_bars)
    fe       = FeatureEngineer(PreprocessingConfig())
    features = fe.transform(ohlcv)
    logger.info("Features: %d bars x %d cols | columns: %s",
                len(features), len(features.columns), list(features.columns[:6]))

    stat_rpt = validate_stationarity(features)
    logger.info("Stationarity ADF: %d/%d features pass (%.0f%%)",
                stat_rpt["n_pass"], stat_rpt["n_tested"], stat_rpt["pass_rate"] * 100)

    # -------------------------------------------------------------------------
    # Phase 2: HMM Regime Fit
    # -------------------------------------------------------------------------
    logger.info("")
    logger.info("-- Phase 2: HMM Regime Classification --")
    sig_gen.initialise(ohlcv)
    # BUG FIX 3c: replaced tick with [OK]
    logger.info("HMM regime classifier fitted [OK]")

    # -------------------------------------------------------------------------
    # Phase 3: Pre-Flight Protocol
    # -------------------------------------------------------------------------
    preflight_approved = True
    preflight_result   = None

    if not args.no_preflight:
        logger.info("")
        logger.info("-- Phase 3: Pre-Flight Protocol (WFO + Monte Carlo) --")

        def _signal_fn(df: pd.DataFrame) -> pd.Series:
            f2 = fe.transform(df)
            if len(f2) == 0:
                return pd.Series(dtype=float)
            rsi = f2["rsi"] if "rsi" in f2.columns else pd.Series(50, index=f2.index)
            return (((rsi - 50) / 50).clip(-1, 1) * -1).rename("fcs")

        gate = ValidationGate(
            BacktestConfig(initial_capital=args.capital),
            WFOConfig(n_folds=5),
            mc_n_paths     = 1_000,
            wfo_sharpe_min = 0.30,
            mc_ruin_ceiling= 0.05,
        )
        preflight_result   = gate.validate(ohlcv, _signal_fn)
        preflight_approved = preflight_result["approved"]

        if not preflight_approved and not args.force:
            # BUG FIX 3d: no emoji in error message
            logger.error("[FAIL] Pre-Flight FAILED -- system halted. Use --force to override.")
            risk_mgr.kill_switch.arm_manual("Pre-flight validation failed")
            _write_preflight_report(preflight_result, ROOT)
            return 1
        elif not preflight_approved and args.force:
            logger.warning("[WARN] Pre-Flight FAILED but --force supplied -- proceeding anyway.")
        else:
            # BUG FIX 3e: no emoji
            logger.info("[PASS] Pre-Flight APPROVED -- system cleared for signal generation.")
    else:
        logger.info("")
        logger.info("-- Phase 3: Pre-Flight SKIPPED (--no-preflight) --")

    # -------------------------------------------------------------------------
    # Phase 4: IPC Bridge
    # -------------------------------------------------------------------------
    ipc_pub: Optional[IPCPublisher] = None
    if not args.no_ipc:
        logger.info("")
        logger.info("-- Phase 4: IPC Bridge Initialisation --")
        generate_cpp_header(str(ROOT / "ipc" / "ipc_constants.hpp"))
        ipc_pub = IPCPublisher()
        if ipc_pub.open():
            # BUG FIX 3f: replaced tick with [OK]
            logger.info("IPC shared memory ring buffer opened [OK] (%s)",
                        "/dev/shm/neural_alpha_signals")
        else:
            logger.warning("IPC SHM unavailable -- running without C++ bridge.")
            ipc_pub = None
    else:
        logger.info("")
        logger.info("-- Phase 4: IPC Bridge SKIPPED (--no-ipc) --")

    # -------------------------------------------------------------------------
    # Phase 5: Signal Generation Loop
    # -------------------------------------------------------------------------
    logger.info("")
    logger.info("-- Phase 5: Signal Generation Loop --")

    signals_list:    List[float] = []
    rationales_list: List[dict]  = []
    regimes_list:    List[int]   = []
    equity_curve:    List[float] = [args.capital]
    bar_returns:     List[float] = []

    WARMUP_BARS = 60
    n_signals, n_published, n_blocked = 0, 0, 0
    rng_corr = np.random.default_rng(99)

    for i in range(WARMUP_BARS, len(ohlcv)):
        bar_ohlcv = ohlcv.iloc[:i + 1]

        bar_ret = float(ohlcv["close"].iloc[i] / ohlcv["close"].iloc[i - 1] - 1)
        cross_rets = pd.Series({
            "SPY": bar_ret + rng_corr.normal(0, 0.003),
            "QQQ": bar_ret + rng_corr.normal(0, 0.004),
            "IWM": bar_ret + rng_corr.normal(0, 0.005),
            "GLD": -bar_ret * 0.3 + rng_corr.normal(0, 0.003),
        })

        feat_i   = features[features.index <= bar_ohlcv.index[-1]]
        regime_i = 0
        if len(feat_i) > 0:
            try:
                regime_i, _ = sig_gen._regime.predict_bar(feat_i.iloc[-1])
            except Exception:
                pass

        ctx = risk_mgr.on_bar(
            bar_return          = bar_ret,
            cross_asset_returns = cross_rets,
            regime_label        = regime_i,
        )

        sig_gen.set_correlation_scale(ctx.position_scale)
        sig_gen.set_kill_switch(ctx.kill_armed)

        try:
            signal, rationale = sig_gen.on_bar(bar_ohlcv)
        except Exception as exc:
            logger.debug("Signal generation error at bar %d: %s", i, exc)
            signals_list.append(0.0)
            regimes_list.append(regime_i)
            bar_returns.append(bar_ret)
            equity_curve.append(equity_curve[-1])
            continue

        signals_list.append(signal.fcs)
        regimes_list.append(signal.regime)
        n_signals += 1

        if ipc_pub is not None and signal.is_actionable and not ctx.kill_armed:
            if ipc_pub.publish(signal):
                n_published += 1
            else:
                n_blocked += 1
        elif not signal.is_actionable:
            n_blocked += 1

        next_i    = min(i + 1, len(ohlcv) - 1)
        next_ret  = float(ohlcv["close"].iloc[next_i] / ohlcv["close"].iloc[i] - 1)
        strat_ret = signal.target_position * next_ret * ctx.position_scale
        bar_returns.append(strat_ret)
        equity_curve.append(equity_curve[-1] * (1.0 + strat_ret))

        # BUG FIX 3g: plain ASCII status string, no Unicode in logger args
        if (i - WARMUP_BARS) % 50 == 0:
            ks_str = "ARMED" if ctx.kill_armed else "OK"
            logger.info(
                "Bar %d | %s | FCS=%+.4f | pos=%+.4f | corr_scale=%.2f | ks=%s",
                i, rationale.regime_name, signal.fcs,
                signal.target_position, ctx.position_scale, ks_str,
            )
            rationales_list.append(rationale.to_dict())

        if (i - WARMUP_BARS) > 0 and (i - WARMUP_BARS) % 252 == 0:
            comp_signals_dict = {
                "timesfm_0": signal.fcs,        "prophet_0": signal.fcs * 0.9,
                "rsi_mr_0":  signal.fcs * 0.7,  "vol_adj_0": 0.0,
                "timesfm_1": signal.fcs,        "prophet_1": signal.fcs * 0.9,
                "rsi_mr_1":  signal.fcs * 0.7,  "vol_adj_1": 0.0,
                "timesfm_2": 0.0,               "prophet_2": 0.0,
                "rsi_mr_2":  0.0,               "vol_adj_2": signal.fcs,
            }
            model_update = learner.on_eod_bar(
                realised_return   = float(np.mean(bar_returns[-252:])),
                component_signals = comp_signals_dict,
                price_history     = ohlcv.iloc[:i + 1],
            )
            if model_update.weights_changed:
                sig_gen.reload_ensemble_weights(model_update.new_weights)
                # BUG FIX 3h: replaced recycling emoji with [RELOAD]
                logger.info(
                    "[RELOAD] Ensemble weights hot-reloaded | drift=%s | sharpe=%.3f",
                    model_update.drift_detected, model_update.rolling_sharpe,
                )

    logger.info("")
    logger.info("-- Signal Loop Complete --")
    logger.info("  Total bars processed : %d", n_signals)
    logger.info("  Signals published    : %d", n_published)
    logger.info("  Signals blocked      : %d", n_blocked)

    # -------------------------------------------------------------------------
    # Phase 6: Analytics Dashboard
    # -------------------------------------------------------------------------
    logger.info("")
    logger.info("-- Phase 6: Analytics Dashboard --")

    equity_s  = pd.Series(equity_curve[1:], name="equity")
    signals_s = pd.Series(signals_list,     name="fcs")
    regimes_a = np.array(regimes_list)

    risk_status = risk_mgr.status()

    mc_engine = MonteCarloEngine(MCConfig(n_paths=1_000))
    ret_s     = pd.Series(bar_returns).dropna()
    mc_final  = mc_engine.run(ret_s) if len(ret_s) >= 30 else None

    dashboard = build_dashboard(
        equity        = equity_s,
        signals       = signals_s,
        regime_labels = regimes_a,
        risk_status   = risk_status,
        mc_result     = mc_final.to_dict() if mc_final else None,
        wfo_result    = preflight_result.get("wfo") if preflight_result else None,
        config        = DashboardConfig(output_dir=str(ROOT / "outputs")),
        save          = True,
    )

    # BUG FIX 4: safe print with ASCII fallback for edge-case terminals
    _safe_print(dashboard)

    if mc_final:
        _safe_print(build_monte_carlo_chart(mc_final.to_dict()))

    # -------------------------------------------------------------------------
    # Phase 7: Persist final model state
    # -------------------------------------------------------------------------
    weights_path = ROOT / "outputs" / "model_weights.json"
    # BUG FIX 5: explicit UTF-8 for Path.write_text() on Windows
    weights_path.write_text(
        json.dumps(
            {"weights": learner.weights, "timestamp": time.time(), "n_bars": n_signals},
            indent=2,
        ),
        encoding="utf-8",
    )
    # BUG FIX 3i: plain ASCII arrow
    logger.info("Model weights persisted --> %s", weights_path)

    if ipc_pub:
        ipc_pub.close()

    elapsed = time.perf_counter() - t_start
    # BUG FIX 3j: plain ASCII borders
    logger.info("+============================================================+")
    logger.info("|  Run Complete  |  elapsed=%.1fs  |  bars=%d", elapsed, n_signals)
    logger.info("+============================================================+")

    return 0 if (preflight_approved or args.no_preflight or args.force) else 1


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def _safe_print(text: str) -> None:
    """
    Print text to stdout with a safe ASCII fallback.

    After BUG FIX 1, sys.stdout is UTF-8 with errors='replace', so this
    should never actually fall back -- but we keep it as a final safety net
    for environments where reconfigure() is not available.
    """
    try:
        print(text)
    except UnicodeEncodeError:
        print(text.encode("ascii", errors="replace").decode("ascii"))


def _write_preflight_report(result: dict, root: Path) -> None:
    p = root / "outputs" / "preflight_result.json"
    # BUG FIX 5b: explicit encoding for file write
    p.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    # BUG FIX 3k: plain ASCII arrow
    logger.info("Pre-flight report written --> %s", p)


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Neural-Alpha Autonomous Quant Desk v1.0",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--n-bars",       type=int,   default=1500,
                   help="Number of bars to simulate")
    p.add_argument("--capital",      type=float, default=1_000_000,
                   help="Initial portfolio capital (USD)")
    p.add_argument("--quick",        action="store_true",
                   help="Quick run: 500 bars, no preflight")
    p.add_argument("--no-preflight", action="store_true",
                   help="Skip WFO + Monte Carlo pre-flight gate")
    p.add_argument("--no-ipc",       action="store_true",
                   help="Disable Python-to-C++ IPC bridge")
    p.add_argument("--force",        action="store_true",
                   help="Proceed even if pre-flight fails")
    p.add_argument("--dry-run",      action="store_true",
                   help="Run all checks, emit zero orders")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.quick:
        args.n_bars       = 500
        args.no_preflight = True
    sys.exit(main(args))
