"""
backtest/wfo_validator.py
==========================
Standalone WFO + Monte Carlo Validation Script.

Wraps the backtest engine and preflight protocol into a single call that
can be invoked by the system runner before any signal is approved for
the C++ execution engine.

Usage
-----
  python -m backtest.wfo_validator  # standalone validation report
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from backtest.engine import (
    VectorisedBacktester, BacktestConfig,
    WalkForwardOptimiser, WFOConfig,
    MonteCarloSimulator, BacktestResult, compute_metrics,
)

logger = logging.getLogger(__name__)


class ValidationGate:
    """
    Combined WFO + Monte Carlo validation gate.

    Provides a single ``validate()`` call that:
      1. Runs WFO (n_folds rolling windows)
      2. On WFO pass, runs Monte Carlo (1000 paths)
      3. Returns an approval verdict and detailed metrics dict

    This is the canonical pre-flight clearance check before signals
    are forwarded to the C++ execution engine.
    """

    def __init__(
        self,
        backtest_config: Optional[BacktestConfig] = None,
        wfo_config:      Optional[WFOConfig]      = None,
        mc_n_paths:      int   = 1_000,
        wfo_sharpe_min:  float = 0.50,
        mc_ruin_ceiling: float = 0.001,
    ) -> None:
        self.bt_cfg         = backtest_config or BacktestConfig()
        self.wfo_cfg        = wfo_config or WFOConfig()
        self.mc_n_paths     = mc_n_paths
        self.wfo_sharpe_min = wfo_sharpe_min
        self.mc_ruin_ceiling= mc_ruin_ceiling

        self._backtester = VectorisedBacktester(self.bt_cfg)
        self._wfo        = WalkForwardOptimiser(self.wfo_cfg)
        self._mc         = MonteCarloSimulator(n_paths=mc_n_paths)

    def validate(
        self,
        ohlcv:      pd.DataFrame,
        signal_fn:  Callable[[pd.DataFrame], pd.Series],
        fit_fn:     Optional[Callable[[pd.DataFrame], None]] = None,
    ) -> dict:
        """
        Run WFO + Monte Carlo validation.

        Parameters
        ----------
        ohlcv : pd.DataFrame
            Full historical OHLCV data.
        signal_fn : callable(ohlcv_df) → pd.Series
            Generates position signal series from OHLCV.
        fit_fn : callable(ohlcv_df) → None, optional
            Fits/refits the model on training data.  If None, uses signal_fn directly.

        Returns
        -------
        dict with keys: approved, wfo, mc, summary
        """
        logger.info("═" * 55)
        logger.info("VALIDATION GATE — WFO + Monte Carlo")
        logger.info("═" * 55)

        # ── WFO ──────────────────────────────────────────────────────────────
        logger.info("[1/2] Walk-Forward Optimisation (%d folds)...", self.wfo_cfg.n_folds)

        _fit_fn  = fit_fn if fit_fn is not None else lambda _: None
        _bt_fn   = lambda test_df: self._run_backtest(test_df, signal_fn)

        wfo_result = self._wfo.run(
            ohlcv      = ohlcv,
            fit_fn     = _fit_fn,
            backtest_fn= _bt_fn,
            sharpe_min = self.wfo_sharpe_min,
        )

        wfo_icon = "✅" if wfo_result.passed else "❌"
        logger.info(
            "%s WFO: median_sharpe=%.3f (min=%.3f) | max_dd=%.2f%% | passed=%s",
            wfo_icon, wfo_result.median_sharpe, wfo_result.min_sharpe,
            wfo_result.max_drawdown * 100, wfo_result.passed,
        )

        if not wfo_result.passed:
            logger.warning("VALIDATION FAILED at WFO gate — skipping Monte Carlo.")
            return {
                "approved": False,
                "wfo":      wfo_result.__dict__,
                "mc":       None,
                "summary":  f"❌ WFO FAIL: median_sharpe={wfo_result.median_sharpe:.3f} < {self.wfo_sharpe_min}",
            }

        # ── Monte Carlo ───────────────────────────────────────────────────────
        logger.info("[2/2] Monte Carlo Simulation (%d paths)...", self.mc_n_paths)

        # Run full backtest to get return series for MC
        full_result = self._run_backtest(ohlcv, signal_fn)
        mc_result   = self._mc.simulate(full_result.returns)

        mc_passed = (
            mc_result.prob_of_ruin <= self.mc_ruin_ceiling
            and mc_result.sharpe_p5 >= -0.20
        )
        mc_icon = "✅" if mc_passed else "❌"
        logger.info(
            "%s MC: P(ruin)=%.4f%%  sharpe_p5=%.3f  sharpe_median=%.3f  passed=%s",
            mc_icon,
            mc_result.prob_of_ruin * 100,
            mc_result.sharpe_p5,
            mc_result.sharpe_median,
            mc_passed,
        )

        approved = wfo_result.passed and mc_passed

        summary = (
            f"{'✅ APPROVED' if approved else '⛔ REJECTED'} | "
            f"WFO Sharpe={wfo_result.median_sharpe:.3f} | "
            f"P(ruin)={mc_result.prob_of_ruin:.4%} | "
            f"MC_Sharpe_p5={mc_result.sharpe_p5:.3f}"
        )
        logger.info("═" * 55)
        logger.info("VERDICT: %s", summary)
        logger.info("═" * 55)

        return {
            "approved":   approved,
            "wfo":        wfo_result.__dict__,
            "mc":         mc_result.__dict__,
            "full_metrics": full_result.metrics.to_dict(),
            "summary":    summary,
        }

    def _run_backtest(
        self,
        ohlcv:     pd.DataFrame,
        signal_fn: Callable,
    ) -> BacktestResult:
        """Generate signals and run backtest on the given OHLCV slice."""
        signals = signal_fn(ohlcv)
        return self._backtester.run(ohlcv, signals)
