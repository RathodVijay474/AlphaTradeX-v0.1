"""
risk/preflight.py
==================
Pre-Flight Protocol — Automated Validation Gate.

Before any signal reaches the execution engine, the Pre-Flight Protocol
runs a mandatory validation suite.  If any gate fails, the Global Kill-Switch
is armed and no orders are placed.

Validation Suite
----------------
  Gate 1:  Walk-Forward Optimisation (WFO)
           Runs n_folds walk-forward backtests.
           PASS: median OOS Sharpe > wfo_sharpe_min AND  max fold-drawdown < kill_drawdown.
           FAIL: arms kill-switch, emits PREFLIGHT_FAIL event.

  Gate 2:  Monte Carlo Simulation (1,000 paths)
           Bootstrap-resamples equity curve.
           PASS: P(ruin) < prob_ruin_ceiling (default 0.1%).
           FAIL: arms kill-switch immediately.

  Gate 3:  Stationarity Check
           Augmented Dickey-Fuller on fractionally differentiated features.
           PASS: ADF p-value < 0.05 for > 80% of features.
           FAIL: WARNING only (non-blocking — logs for review).

  Gate 4:  Signal Sanity Checks
           FCS distribution must be zero-mean (no systematic bias).
           Signal autocorrelation must be below serial-corr ceiling.
           FAIL: WARNING + position size halved.

Preflight Result
----------------
  PreflightResult.approved = True  → system cleared for live trading
  PreflightResult.approved = False → kill-switch armed, system halted

Author: Senior Quant Systems Architect
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from risk.kill_switch import GlobalKillSwitch, KillSwitchConfig
from risk.correlation_monitor import CorrelationMonitor, CorrelationMonitorConfig

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PreflightConfig:
    """Thresholds and parameters for the pre-flight validation suite."""

    # WFO Gate
    wfo_n_folds: int          = 5
    wfo_train_frac: float     = 0.70       # 70% train, 30% test per fold
    wfo_sharpe_min: float     = 0.50       # minimum acceptable OOS Sharpe
    wfo_max_drawdown: float   = 0.20       # maximum acceptable fold drawdown
    wfo_win_rate_min: float   = 0.48       # minimum acceptable win rate

    # Monte Carlo Gate
    mc_n_paths: int           = 1_000
    mc_prob_ruin_ceiling: float = 0.001    # 0.1% ruin probability ceiling
    mc_sharpe_p5_floor: float = -0.20      # 5th pct Sharpe must be > this

    # Stationarity Gate (ADF)
    adf_pval_threshold: float = 0.05
    adf_pass_rate: float      = 0.80       # 80% of features must pass

    # Signal Sanity Gate
    max_fcs_bias: float       = 0.05       # max |mean(FCS)| before bias warning
    max_autocorr_lag1: float  = 0.70       # max lag-1 autocorrelation

    # Kill-switch arming
    arm_on_wfo_fail: bool     = True
    arm_on_mc_fail:  bool     = True
    arm_on_sanity_fail: bool  = False      # sanity failures are warnings only


# ─────────────────────────────────────────────────────────────────────────────
# Gate Results
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class GateResult:
    """Result of a single preflight gate."""
    gate_name:    str
    passed:       bool
    is_blocking:  bool     # False = warning-only gate
    metric_name:  str
    metric_value: float
    threshold:    float
    message:      str
    detail:       Dict     = field(default_factory=dict)


@dataclass
class PreflightResult:
    """
    Aggregated result of the full pre-flight validation suite.

    ``approved=True``  → all blocking gates passed; safe to trade.
    ``approved=False`` → at least one blocking gate failed; kill-switch armed.
    """
    timestamp_ns:  int
    approved:      bool
    gates:         List[GateResult]
    kill_switch:   GlobalKillSwitch
    elapsed_sec:   float

    @property
    def failed_gates(self) -> List[GateResult]:
        return [g for g in self.gates if not g.passed]

    @property
    def blocking_failures(self) -> List[GateResult]:
        return [g for g in self.gates if not g.passed and g.is_blocking]

    def summary(self) -> str:
        """Single-line approval summary."""
        status = "✅ APPROVED" if self.approved else "⛔ REJECTED"
        n_fail = len(self.failed_gates)
        n_gate = len(self.gates)
        return (
            f"{status} | {n_gate - n_fail}/{n_gate} gates passed | "
            f"elapsed={self.elapsed_sec:.2f}s"
        )

    def to_dict(self) -> Dict:
        return {
            "approved":    self.approved,
            "timestamp_ns":self.timestamp_ns,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "summary":     self.summary(),
            "gates": [
                {
                    "name":    g.gate_name,
                    "passed":  g.passed,
                    "blocking":g.is_blocking,
                    "metric":  g.metric_name,
                    "value":   round(g.metric_value, 6),
                    "threshold":round(g.threshold, 6),
                    "message": g.message,
                }
                for g in self.gates
            ],
        }


# ─────────────────────────────────────────────────────────────────────────────
# Pre-Flight Protocol
# ─────────────────────────────────────────────────────────────────────────────

class PreflightProtocol:
    """
    Automated pre-flight validation suite.

    Usage
    -----
    >>> protocol = PreflightProtocol(config, kill_switch)
    >>> result = protocol.run(
    ...     ohlcv=price_df,
    ...     signals=signal_series,
    ...     fit_fn=lambda train: ensemble.fit(train),
    ...     backtest_fn=lambda test: backtester.run(test),
    ... )
    >>> if not result.approved:
    ...     sys.exit(1)
    """

    def __init__(
        self,
        config:       Optional[PreflightConfig] = None,
        kill_switch:  Optional[GlobalKillSwitch] = None,
    ) -> None:
        self.config       = config or PreflightConfig()
        self.kill_switch  = kill_switch or GlobalKillSwitch()

    def run(
        self,
        ohlcv:      pd.DataFrame,
        signals:    pd.Series,
        fit_fn:     Callable[[pd.DataFrame], None],
        backtest_fn:Callable[[pd.DataFrame], Dict],
        features:   Optional[pd.DataFrame] = None,
    ) -> PreflightResult:
        """
        Execute the full pre-flight validation suite.

        Parameters
        ----------
        ohlcv : pd.DataFrame
            OHLCV price data (used for WFO splits and MC simulation).
        signals : pd.Series
            FCS signal series (used for signal sanity checks).
        fit_fn : callable(train_df) → None
            Fits the model on training data.
        backtest_fn : callable(test_df) → dict
            Runs backtest on test data, returns dict with 'metrics' and 'equity'.
        features : pd.DataFrame, optional
            Preprocessed feature matrix for stationarity checks.

        Returns
        -------
        PreflightResult
        """
        t0    = time.perf_counter()
        gates: List[GateResult] = []

        logger.info("═" * 60)
        logger.info("PRE-FLIGHT PROTOCOL INITIATED")
        logger.info("═" * 60)

        # ── Gate 1: Walk-Forward Optimisation ────────────────────────────────
        logger.info("[Gate 1/4] Walk-Forward Optimisation (%d folds)...", self.config.wfo_n_folds)
        wfo_gate = self._run_wfo_gate(ohlcv, fit_fn, backtest_fn)
        gates.append(wfo_gate)
        self._log_gate(wfo_gate)

        # ── Gate 2: Monte Carlo Simulation ────────────────────────────────────
        logger.info("[Gate 2/4] Monte Carlo Simulation (%d paths)...", self.config.mc_n_paths)
        mc_gate = self._run_mc_gate(ohlcv, backtest_fn)
        gates.append(mc_gate)
        self._log_gate(mc_gate)

        # ── Gate 3: Stationarity Check ────────────────────────────────────────
        if features is not None:
            logger.info("[Gate 3/4] ADF Stationarity Check...")
            adf_gate = self._run_stationarity_gate(features)
        else:
            adf_gate = GateResult(
                gate_name    = "Stationarity_ADF",
                passed       = True,
                is_blocking  = False,
                metric_name  = "adf_pass_rate",
                metric_value = 1.0,
                threshold    = self.config.adf_pass_rate,
                message      = "Skipped: no features provided",
            )
        gates.append(adf_gate)
        self._log_gate(adf_gate)

        # ── Gate 4: Signal Sanity ─────────────────────────────────────────────
        logger.info("[Gate 4/4] Signal Sanity Checks...")
        sanity_gate = self._run_signal_sanity_gate(signals)
        gates.append(sanity_gate)
        self._log_gate(sanity_gate)

        # ── Aggregate results ─────────────────────────────────────────────────
        blocking_failures = [g for g in gates if not g.passed and g.is_blocking]
        approved          = len(blocking_failures) == 0

        # Arm kill-switch on blocking failures
        if not approved:
            reasons = " | ".join(g.message for g in blocking_failures)
            self.kill_switch.arm_manual(
                reason=f"Pre-flight FAILED: {reasons}"
            )

        elapsed = time.perf_counter() - t0

        result = PreflightResult(
            timestamp_ns = time.time_ns(),
            approved     = approved,
            gates        = gates,
            kill_switch  = self.kill_switch,
            elapsed_sec  = elapsed,
        )

        logger.info("═" * 60)
        logger.info("PRE-FLIGHT RESULT: %s", result.summary())
        logger.info("═" * 60)

        return result

    # ── Gate 1: WFO ────────────────────────────────────────────────────────

    def _run_wfo_gate(
        self,
        ohlcv:      pd.DataFrame,
        fit_fn:     Callable,
        backtest_fn:Callable,
    ) -> GateResult:
        """Execute walk-forward optimisation and evaluate out-of-sample metrics."""
        cfg     = self.config
        n       = len(ohlcv)
        fold_sz = n // (cfg.wfo_n_folds + 1)

        sharpes, drawdowns, win_rates = [], [], []

        try:
            for fold in range(cfg.wfo_n_folds):
                train_end  = fold_sz * (fold + 1)
                test_start = train_end
                test_end   = min(test_start + fold_sz, n)

                if test_end <= test_start:
                    break

                train_data = ohlcv.iloc[:train_end]
                test_data  = ohlcv.iloc[test_start:test_end]

                fit_fn(train_data)
                result = backtest_fn(test_data)

                m = result.get("metrics", {})
                sharpes.append(   float(getattr(m, "sharpe",    m.get("sharpe",    0.0))))
                drawdowns.append( float(getattr(m, "max_drawdown", m.get("max_drawdown", 0.0))))
                win_rates.append( float(getattr(m, "win_rate",  m.get("win_rate",  0.5))))

            if not sharpes:
                return self._gate_error("WFO", "No WFO folds completed")

            median_sharpe = float(np.median(sharpes))
            max_drawdown  = float(np.min(drawdowns))      # most negative
            median_wr     = float(np.median(win_rates))

            passed = (
                median_sharpe >= cfg.wfo_sharpe_min
                and max_drawdown >= -cfg.wfo_max_drawdown
                and median_wr   >= cfg.wfo_win_rate_min
            )

            detail = {
                "median_sharpe": round(median_sharpe, 4),
                "sharpes":       [round(s, 4) for s in sharpes],
                "max_drawdown":  round(max_drawdown, 4),
                "median_win_rate": round(median_wr, 4),
                "n_folds":       len(sharpes),
            }

            msg = (
                f"WFO PASS: Sharpe={median_sharpe:.3f}>={cfg.wfo_sharpe_min:.3f} | "
                f"DD={max_drawdown:.2%}>= -{cfg.wfo_max_drawdown:.2%}"
                if passed else
                f"WFO FAIL: Sharpe={median_sharpe:.3f} | DD={max_drawdown:.2%} | WR={median_wr:.2%}"
            )

            # Notify kill-switch (non-arming call — preflight handles arming)
            self.kill_switch.check_wfo(median_sharpe)

            return GateResult(
                gate_name    = "WFO",
                passed       = passed,
                is_blocking  = cfg.arm_on_wfo_fail,
                metric_name  = "median_oos_sharpe",
                metric_value = median_sharpe,
                threshold    = cfg.wfo_sharpe_min,
                message      = msg,
                detail       = detail,
            )

        except Exception as exc:
            logger.error("WFO gate error: %s", exc, exc_info=True)
            return self._gate_error("WFO", str(exc))

    # ── Gate 2: Monte Carlo ─────────────────────────────────────────────────

    def _run_mc_gate(
        self,
        ohlcv:      pd.DataFrame,
        backtest_fn:Callable,
    ) -> GateResult:
        """Run 1,000-path Monte Carlo and check P(ruin)."""
        cfg = self.config

        try:
            result   = backtest_fn(ohlcv)
            returns  = result.get("returns", pd.Series(dtype=float))

            if len(returns) < 30:
                return self._gate_error("MonteCarlo", "Insufficient return history for MC")

            from backtest.engine import MonteCarloSimulator
            mc    = MonteCarloSimulator(n_paths=cfg.mc_n_paths)
            mc_r  = mc.simulate(returns)

            passed = (
                mc_r.prob_of_ruin <= cfg.mc_prob_ruin_ceiling
                and mc_r.sharpe_p5 >= cfg.mc_sharpe_p5_floor
            )

            msg = (
                f"MC PASS: P(ruin)={mc_r.prob_of_ruin:.4%} <= {cfg.mc_prob_ruin_ceiling:.4%} | "
                f"Sharpe_p5={mc_r.sharpe_p5:.3f}"
                if passed else
                f"MC FAIL: P(ruin)={mc_r.prob_of_ruin:.4%} | Sharpe_p5={mc_r.sharpe_p5:.3f}"
            )

            # Arm kill-switch directly on MC failure
            self.kill_switch.check_monte_carlo(mc_r.prob_of_ruin)

            return GateResult(
                gate_name    = "MonteCarlo",
                passed       = passed,
                is_blocking  = cfg.arm_on_mc_fail,
                metric_name  = "prob_of_ruin",
                metric_value = mc_r.prob_of_ruin,
                threshold    = cfg.mc_prob_ruin_ceiling,
                message      = msg,
                detail       = {
                    "prob_of_ruin":  round(mc_r.prob_of_ruin, 6),
                    "sharpe_p5":     round(mc_r.sharpe_p5, 4),
                    "sharpe_median": round(mc_r.sharpe_median, 4),
                    "sharpe_p95":    round(mc_r.sharpe_p95, 4),
                    "cagr_median":   round(mc_r.cagr_median, 4),
                    "n_paths":       mc_r.n_paths,
                },
            )

        except Exception as exc:
            logger.error("Monte Carlo gate error: %s", exc, exc_info=True)
            return self._gate_error("MonteCarlo", str(exc))

    # ── Gate 3: Stationarity ────────────────────────────────────────────────

    def _run_stationarity_gate(self, features: pd.DataFrame) -> GateResult:
        """ADF stationarity check on preprocessed features."""
        cfg = self.config

        try:
            from statsmodels.tsa.stattools import adfuller
        except ImportError:
            return GateResult(
                gate_name    = "Stationarity_ADF",
                passed       = True,
                is_blocking  = False,
                metric_name  = "adf_pass_rate",
                metric_value = 1.0,
                threshold    = cfg.adf_pass_rate,
                message      = "statsmodels not installed — ADF skipped",
            )

        try:
            numeric_cols = features.select_dtypes(include=[np.number]).columns
            n_tested = 0
            n_passed = 0
            results  = {}

            for col in numeric_cols:
                series = features[col].dropna()
                if len(series) < 30:
                    continue
                try:
                    stat, pval, *_ = adfuller(series, autolag="AIC")
                    n_tested += 1
                    if pval < cfg.adf_pval_threshold:
                        n_passed += 1
                    results[col] = {"adf_stat": round(stat, 4), "pval": round(pval, 6)}
                except Exception:
                    pass

            if n_tested == 0:
                pass_rate = 1.0
            else:
                pass_rate = n_passed / n_tested

            passed  = pass_rate >= cfg.adf_pass_rate
            msg = (
                f"ADF PASS: {n_passed}/{n_tested} features stationary (rate={pass_rate:.1%})"
                if passed else
                f"ADF WARNING: only {n_passed}/{n_tested} stationary (rate={pass_rate:.1%})"
            )

            return GateResult(
                gate_name    = "Stationarity_ADF",
                passed       = passed,
                is_blocking  = False,     # Warning only — non-blocking
                metric_name  = "adf_pass_rate",
                metric_value = pass_rate,
                threshold    = cfg.adf_pass_rate,
                message      = msg,
                detail       = {"n_tested": n_tested, "n_passed": n_passed, "results": results},
            )

        except Exception as exc:
            logger.error("ADF gate error: %s", exc, exc_info=True)
            return self._gate_error("Stationarity_ADF", str(exc), blocking=False)

    # ── Gate 4: Signal Sanity ───────────────────────────────────────────────

    def _run_signal_sanity_gate(self, signals: pd.Series) -> GateResult:
        """Check FCS signal distribution for bias and serial correlation."""
        cfg = self.config

        try:
            clean   = signals.dropna()
            if len(clean) < 30:
                return GateResult(
                    gate_name    = "Signal_Sanity",
                    passed       = True,
                    is_blocking  = False,
                    metric_name  = "fcs_bias",
                    metric_value = 0.0,
                    threshold    = cfg.max_fcs_bias,
                    message      = "Insufficient signal history for sanity check",
                )

            fcs_mean    = float(clean.mean())
            fcs_std     = float(clean.std())
            fcs_bias    = abs(fcs_mean)
            autocorr_1  = float(clean.autocorr(lag=1)) if len(clean) > 2 else 0.0

            passed_bias  = fcs_bias   <= cfg.max_fcs_bias
            passed_autocorr = abs(autocorr_1) <= cfg.max_autocorr_lag1
            passed       = passed_bias and passed_autocorr

            msg_parts = []
            if not passed_bias:
                msg_parts.append(f"FCS_bias={fcs_bias:.4f}>{cfg.max_fcs_bias:.4f}")
            if not passed_autocorr:
                msg_parts.append(f"autocorr_lag1={autocorr_1:.4f}>{cfg.max_autocorr_lag1:.4f}")

            msg = (
                f"SANITY PASS: bias={fcs_bias:.4f} autocorr_1={autocorr_1:.4f}"
                if passed else
                f"SANITY WARN: {' | '.join(msg_parts)}"
            )

            return GateResult(
                gate_name    = "Signal_Sanity",
                passed       = passed,
                is_blocking  = cfg.arm_on_sanity_fail,
                metric_name  = "fcs_bias",
                metric_value = fcs_bias,
                threshold    = cfg.max_fcs_bias,
                message      = msg,
                detail       = {
                    "fcs_mean":     round(fcs_mean, 6),
                    "fcs_std":      round(fcs_std, 6),
                    "fcs_bias":     round(fcs_bias, 6),
                    "autocorr_lag1":round(autocorr_1, 6),
                    "n_signals":    len(clean),
                },
            )

        except Exception as exc:
            logger.error("Signal sanity gate error: %s", exc, exc_info=True)
            return self._gate_error("Signal_Sanity", str(exc), blocking=False)

    # ── Helpers ────────────────────────────────────────────────────────────

    @staticmethod
    def _log_gate(gate: GateResult) -> None:
        icon = "✅" if gate.passed else ("⚠️" if not gate.is_blocking else "❌")
        logger.info("  %s %s: %s", icon, gate.gate_name, gate.message)

    @staticmethod
    def _gate_error(
        name:    str,
        reason:  str,
        blocking:bool = True,
    ) -> GateResult:
        return GateResult(
            gate_name    = name,
            passed       = False,
            is_blocking  = blocking,
            metric_name  = "error",
            metric_value = 0.0,
            threshold    = 0.0,
            message      = f"{name} ERROR: {reason}",
        )