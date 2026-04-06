"""
risk/monte_carlo.py
====================
Monte Carlo Risk Engine — 1,000-Path Bootstrap Simulation.

Standalone risk module consumed by both the PreflightProtocol and
the live RiskManager for continuous P(ruin) monitoring.

Simulation methods
------------------
  Bootstrap      : resample historical returns with replacement (non-parametric)
  Parametric GBM : generate paths from fitted μ, σ (Gaussian)
  Student-t      : heavy-tailed parametric paths (fat tails / kurtosis)

Output metrics
--------------
  P(ruin)          : fraction of paths where equity drops > ruin_threshold
  Sharpe p5/median : 5th pct and median Sharpe across all paths
  CAGR p5/median   : 5th pct and median annualised return
  MaxDD p95        : 95th percentile worst drawdown
  VaR_95           : 1-day 95% Value-at-Risk (historical simulation)
  CVaR_95          : Conditional VaR (Expected Shortfall)

Author: Senior Quant Systems Architect
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class MCMethod(str, Enum):
    BOOTSTRAP   = "bootstrap"
    PARAMETRIC  = "parametric"
    STUDENT_T   = "student_t"


@dataclass(frozen=True)
class MCConfig:
    n_paths:         int   = 1_000
    method:          MCMethod = MCMethod.BOOTSTRAP
    ruin_threshold:  float = -0.50     # -50% equity loss = ruin
    seed:            int   = 42
    bars_per_year:   int   = 252
    student_t_df:    float = 5.0       # degrees of freedom for t-distribution


@dataclass
class MCResult:
    """Full Monte Carlo simulation output."""
    n_paths:        int
    method:         str
    prob_of_ruin:   float
    sharpe_p5:      float
    sharpe_median:  float
    sharpe_p95:     float
    cagr_p5:        float
    cagr_median:    float
    cagr_p95:       float
    max_dd_p5:      float
    max_dd_median:  float
    max_dd_p95:     float
    var_95:         float      # 1-day 95% VaR (positive = loss)
    cvar_95:        float      # 1-day 95% CVaR / Expected Shortfall
    n_ruined:       int

    def to_dict(self) -> Dict:
        return {k: round(v, 6) if isinstance(v, float) else v
                for k, v in self.__dict__.items()}

    def summary(self) -> str:
        return (
            f"MC({self.n_paths} paths | {self.method}): "
            f"P(ruin)={self.prob_of_ruin:.4%}  "
            f"Sharpe_p5={self.sharpe_p5:.3f}  "
            f"CAGR_median={self.cagr_median:.2%}  "
            f"MaxDD_p95={self.max_dd_p95:.2%}"
        )


class MonteCarloEngine:
    """
    Production Monte Carlo risk engine.

    Supports bootstrap, parametric GBM, and Student-t path generation.
    Used by both PreflightProtocol (pre-trade gate) and RiskManager
    (continuous live monitoring).

    Usage
    -----
    >>> mc = MonteCarloEngine(MCConfig(n_paths=1000))
    >>> result = mc.run(returns_series)
    >>> if result.prob_of_ruin > 0.001:
    ...     kill_switch.arm_manual("MC P(ruin) exceeded ceiling")
    """

    def __init__(self, config: Optional[MCConfig] = None) -> None:
        self.config = config or MCConfig()
        self.rng    = np.random.default_rng(self.config.seed)

    def run(self, returns: pd.Series) -> MCResult:
        """
        Run Monte Carlo simulation on historical return series.

        Parameters
        ----------
        returns : pd.Series
            Historical daily strategy returns (log or arithmetic).

        Returns
        -------
        MCResult
        """
        ret_arr = returns.dropna().values
        n       = len(ret_arr)
        cfg     = self.config

        if n < 20:
            logger.warning("MC: very short return history (%d bars) — results unreliable.", n)

        # ── Generate N paths ─────────────────────────────────────────────────
        paths = self._generate_paths(ret_arr, n)    # (n_paths, n)

        # ── Compute per-path metrics ──────────────────────────────────────────
        sharpes, cagrs, max_dds, ruined = [], [], [], 0

        for path in paths:
            equity = np.cumprod(1.0 + path)
            min_eq = float(equity.min())
            if min_eq < (1.0 + cfg.ruin_threshold):
                ruined += 1

            vol    = path.std(ddof=1) * np.sqrt(cfg.bars_per_year) + 1e-9
            sharpe = (path.mean() * cfg.bars_per_year) / vol
            sharpes.append(float(sharpe))

            years  = n / cfg.bars_per_year
            cagr   = float((float(equity[-1])) ** (1.0 / max(years, 0.01)) - 1.0)
            cagrs.append(cagr)

            roll_max = np.maximum.accumulate(equity)
            max_dd   = float(abs(((equity - roll_max) / (roll_max + 1e-9)).min()))
            max_dds.append(max_dd)

        sharpes = np.array(sharpes)
        cagrs   = np.array(cagrs)
        max_dds = np.array(max_dds)

        # ── VaR / CVaR (historical simulation on original returns) ────────────
        sorted_r = np.sort(ret_arr)
        var_idx  = int(len(sorted_r) * 0.05)
        var_95   = float(-sorted_r[max(var_idx, 0)])                # VaR as positive loss
        cvar_95  = float(-sorted_r[:max(var_idx, 1)].mean())        # CVaR / ES

        prob_ruin = ruined / cfg.n_paths

        result = MCResult(
            n_paths       = cfg.n_paths,
            method        = cfg.method.value,
            prob_of_ruin  = prob_ruin,
            sharpe_p5     = float(np.percentile(sharpes, 5)),
            sharpe_median = float(np.median(sharpes)),
            sharpe_p95    = float(np.percentile(sharpes, 95)),
            cagr_p5       = float(np.percentile(cagrs, 5)),
            cagr_median   = float(np.median(cagrs)),
            cagr_p95      = float(np.percentile(cagrs, 95)),
            max_dd_p5     = float(np.percentile(max_dds, 5)),
            max_dd_median = float(np.median(max_dds)),
            max_dd_p95    = float(np.percentile(max_dds, 95)),
            var_95        = var_95,
            cvar_95       = cvar_95,
            n_ruined      = ruined,
        )

        logger.info(result.summary())
        return result

    # ── Path generators ───────────────────────────────────────────────────────

    def _generate_paths(self, ret_arr: np.ndarray, n: int) -> np.ndarray:
        """Generate (n_paths × n) return matrix using configured method."""
        cfg = self.config

        if cfg.method == MCMethod.BOOTSTRAP:
            return self.rng.choice(ret_arr, size=(cfg.n_paths, n), replace=True)

        mu  = float(ret_arr.mean())
        std = float(ret_arr.std(ddof=1))

        if cfg.method == MCMethod.PARAMETRIC:
            return self.rng.normal(loc=mu, scale=std, size=(cfg.n_paths, n))

        if cfg.method == MCMethod.STUDENT_T:
            # Scale to match empirical μ, σ
            t_samples = self.rng.standard_t(df=cfg.student_t_df, size=(cfg.n_paths, n))
            t_std     = float(np.sqrt(cfg.student_t_df / (cfg.student_t_df - 2)))
            return mu + std * (t_samples / t_std)

        # Default fallback
        return self.rng.choice(ret_arr, size=(cfg.n_paths, n), replace=True)

    def var_cvar(self, returns: pd.Series, confidence: float = 0.95) -> Dict:
        """
        Compute VaR and CVaR at a given confidence level.

        Parameters
        ----------
        returns : pd.Series
            Historical returns.
        confidence : float
            Confidence level (0.95 = 95%).

        Returns
        -------
        dict with var and cvar (both as positive loss values).
        """
        r       = returns.dropna().values
        cutoff  = int(len(r) * (1 - confidence))
        sorted_r= np.sort(r)
        var     = float(-sorted_r[max(cutoff, 0)])
        cvar    = float(-sorted_r[:max(cutoff, 1)].mean())
        return {"var": round(var, 6), "cvar": round(cvar, 6), "confidence": confidence}
