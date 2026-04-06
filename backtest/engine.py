"""
backtest/engine.py
===================
Vectorised Backtesting Engine with Walk-Forward Optimisation and Monte Carlo.

Components
----------
  VectorisedBacktester  — Vectorised P&L calculation (no loops on hot path)
  WalkForwardOptimiser  — Rolling-anchored WFO
  MonteCarloSimulator   — Bootstrap-resampled equity curve risk analysis
  StressTester          — Historical scenario stress tests
  compute_metrics()     — Standard performance metrics from equity curve
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BacktestConfig:
    initial_capital:  float = 1_000_000.0
    commission_bps:   float = 2.0          # 2bps per side
    slippage_bps:     float = 1.0          # 1bp market impact
    max_leverage:     float = 3.0
    risk_free_rate:   float = 0.05         # 5% annual risk-free
    bars_per_year:    int   = 252


@dataclass
class BacktestMetrics:
    sharpe:         float
    sortino:        float
    calmar:         float
    max_drawdown:   float   # as positive fraction e.g. 0.15 = 15%
    cagr:           float
    win_rate:       float
    profit_factor:  float
    avg_trade:      float
    n_trades:       int
    total_return:   float

    def to_dict(self) -> Dict:
        return {k: round(v, 6) for k, v in self.__dict__.items()}

    # Allow dict-style access for compatibility with preflight
    def get(self, key: str, default=None):
        return getattr(self, key, default)


@dataclass
class BacktestResult:
    equity:  pd.Series
    returns: pd.Series
    signals: pd.Series
    metrics: BacktestMetrics

    def to_dict(self) -> Dict:
        return {
            "metrics": self.metrics.to_dict(),
            "returns": self.returns,
            "equity":  self.equity,
        }


def compute_metrics(
    equity:         pd.Series,
    bars_per_year:  int   = 252,
    risk_free_rate: float = 0.05,
) -> BacktestMetrics:
    """Compute standard performance metrics from an equity curve."""
    returns = equity.pct_change().dropna()
    log_r   = np.log(equity / equity.shift(1)).dropna()

    n     = len(returns)
    if n < 2:
        return BacktestMetrics(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

    # CAGR
    total_r = float(equity.iloc[-1] / equity.iloc[0] - 1)
    years   = n / bars_per_year
    cagr    = float((1 + total_r) ** (1 / max(years, 0.001)) - 1)

    # Sharpe
    rf_daily = (1 + risk_free_rate) ** (1 / bars_per_year) - 1
    excess   = returns - rf_daily
    sharpe   = float((excess.mean() * bars_per_year) /
                     (excess.std(ddof=1) * np.sqrt(bars_per_year) + 1e-9))

    # Sortino
    downside = returns[returns < 0]
    sortino  = float((returns.mean() * bars_per_year) /
                     (downside.std(ddof=1) * np.sqrt(bars_per_year) + 1e-9))

    # Max Drawdown
    rolling_max = equity.cummax()
    drawdown    = (equity - rolling_max) / (rolling_max + 1e-9)
    max_dd      = float(abs(drawdown.min()))

    # Calmar
    calmar = float(cagr / max(max_dd, 1e-6))

    # Win/Loss
    trades       = returns[returns != 0]
    n_trades     = len(trades)
    win_rate     = float((trades > 0).mean()) if n_trades > 0 else 0.5
    gross_profit = float(trades[trades > 0].sum()) if (trades > 0).any() else 1e-6
    gross_loss   = float(abs(trades[trades < 0].sum())) if (trades < 0).any() else 1e-6
    profit_factor = gross_profit / max(gross_loss, 1e-9)
    avg_trade     = float(trades.mean()) if n_trades > 0 else 0.0

    return BacktestMetrics(
        sharpe=sharpe, sortino=sortino, calmar=calmar,
        max_drawdown=max_dd, cagr=cagr, win_rate=win_rate,
        profit_factor=profit_factor, avg_trade=avg_trade,
        n_trades=n_trades, total_return=total_r,
    )


class VectorisedBacktester:
    """
    Fully vectorised backtester — no Python loops on the hot path.

    Simulates a signal-driven long/short strategy with slippage and commissions.
    Signals are expected to be fractional position targets ∈ [-1, +1].
    """

    def __init__(self, config: Optional[BacktestConfig] = None) -> None:
        self.config = config or BacktestConfig()

    def run(
        self,
        ohlcv:   pd.DataFrame,
        signals: pd.Series,
    ) -> BacktestResult:
        """
        Vectorised backtest.

        Parameters
        ----------
        ohlcv : pd.DataFrame
            Must have 'close' column, aligned with signals.
        signals : pd.Series
            Position targets ∈ [-1, +1], indexed as ohlcv.

        Returns
        -------
        BacktestResult
        """
        cfg     = self.config
        close   = ohlcv["close"].reindex(signals.index).ffill()
        sig     = signals.reindex(close.index).fillna(0.0)

        # Daily returns of the underlying
        asset_r = close.pct_change().fillna(0.0)

        # Trade costs: delta position × cost_per_turn
        cost_bps       = (cfg.commission_bps + cfg.slippage_bps) / 1e4
        delta_position = sig.diff().abs().fillna(0.0)
        trade_costs    = delta_position * cost_bps

        # Strategy returns (before leverage cap)
        strat_r = (sig.shift(1).fillna(0.0) * asset_r) - trade_costs

        # Equity curve
        equity  = cfg.initial_capital * (1.0 + strat_r).cumprod()
        equity.iloc[0] = cfg.initial_capital

        metrics = compute_metrics(
            equity,
            bars_per_year  = cfg.bars_per_year,
            risk_free_rate = cfg.risk_free_rate,
        )

        logger.debug(
            "Backtest: Sharpe=%.3f  CAGR=%.2f%%  MaxDD=%.2f%%  N=%d",
            metrics.sharpe, metrics.cagr * 100, metrics.max_drawdown * 100, len(sig),
        )

        return BacktestResult(
            equity=equity, returns=strat_r, signals=sig, metrics=metrics,
        )


@dataclass(frozen=True)
class WFOConfig:
    n_folds:        int   = 5
    train_frac:     float = 0.70
    min_train_bars: int   = 252


@dataclass
class WFOResult:
    fold_results:   List[Dict]
    median_sharpe:  float
    min_sharpe:     float
    max_drawdown:   float
    median_win_rate:float
    n_folds:        int
    passed:         bool
    sharpe_threshold: float


class WalkForwardOptimiser:
    """
    Rolling-anchored Walk-Forward Optimisation.

    Splits the dataset into n_folds sequential train/test windows,
    re-fitting the model on each training window and evaluating on
    the out-of-sample test window.
    """

    def __init__(self, config: Optional[WFOConfig] = None) -> None:
        self.config = config or WFOConfig()

    def run(
        self,
        ohlcv:      pd.DataFrame,
        fit_fn:     Callable[[pd.DataFrame], None],
        backtest_fn:Callable[[pd.DataFrame], BacktestResult],
        sharpe_min: float = 0.50,
    ) -> WFOResult:
        """
        Execute WFO and return aggregated fold metrics.

        Parameters
        ----------
        ohlcv : pd.DataFrame
            Full OHLCV history.
        fit_fn : callable(train_df) → None
            Fits the model in-place on training data.
        backtest_fn : callable(test_df) → BacktestResult
            Runs backtest on test data and returns results.
        sharpe_min : float
            Minimum median OOS Sharpe to consider the strategy validated.
        """
        cfg     = self.config
        n       = len(ohlcv)
        fold_sz = n // (cfg.n_folds + 1)
        results = []

        for fold in range(cfg.n_folds):
            train_end  = fold_sz * (fold + 1)
            test_start = train_end
            test_end   = min(test_start + fold_sz, n)

            if test_end <= test_start or train_end < cfg.min_train_bars:
                continue

            train = ohlcv.iloc[:train_end]
            test  = ohlcv.iloc[test_start:test_end]

            try:
                fit_fn(train)
                result = backtest_fn(test)
                m      = result.metrics
                results.append({
                    "fold":         fold,
                    "n_train":      len(train),
                    "n_test":       len(test),
                    "sharpe":       m.sharpe,
                    "max_drawdown": m.max_drawdown,
                    "cagr":         m.cagr,
                    "win_rate":     m.win_rate,
                })
                logger.debug("WFO fold %d: Sharpe=%.3f  DD=%.2f%%", fold, m.sharpe, m.max_drawdown * 100)
            except Exception as e:
                logger.warning("WFO fold %d failed: %s", fold, e)

        if not results:
            return WFOResult([], 0, 0, 1.0, 0.5, 0, False, sharpe_min)

        sharpes  = [r["sharpe"]       for r in results]
        dds      = [r["max_drawdown"] for r in results]
        wrs      = [r["win_rate"]     for r in results]

        med_sharpe = float(np.median(sharpes))
        max_dd     = float(np.max(dds))
        med_wr     = float(np.median(wrs))
        passed     = med_sharpe >= sharpe_min and max_dd <= 0.20

        logger.info(
            "WFO complete: %d folds | median_sharpe=%.3f | max_dd=%.2f%% | passed=%s",
            len(results), med_sharpe, max_dd * 100, passed,
        )

        return WFOResult(
            fold_results    = results,
            median_sharpe   = med_sharpe,
            min_sharpe      = float(np.min(sharpes)),
            max_drawdown    = max_dd,
            median_win_rate = med_wr,
            n_folds         = len(results),
            passed          = passed,
            sharpe_threshold= sharpe_min,
        )


@dataclass
class MCResult:
    n_paths:       int
    prob_of_ruin:  float
    sharpe_p5:     float
    sharpe_median: float
    sharpe_p95:    float
    cagr_median:   float
    cagr_p5:       float
    max_dd_median: float
    max_dd_p95:    float


class MonteCarloSimulator:
    """
    Bootstrap-resampled Monte Carlo equity curve simulation.

    Resamples the historical return series with replacement to generate
    N independent equity curve paths, then computes tail-risk metrics.
    """

    def __init__(self, n_paths: int = 1_000, seed: int = 42) -> None:
        self.n_paths = n_paths
        self.rng     = np.random.default_rng(seed)

    def simulate(
        self,
        returns: pd.Series,
        ruin_threshold: float = -0.50,   # -50% equity loss = ruin
    ) -> MCResult:
        """
        Run Monte Carlo simulation.

        Parameters
        ----------
        returns : pd.Series
            Historical daily strategy returns.
        ruin_threshold : float
            Equity drawdown level defining "ruin" (default -50%).

        Returns
        -------
        MCResult with tail-risk statistics.
        """
        ret_arr = returns.dropna().values
        n       = len(ret_arr)
        if n < 30:
            logger.warning("MC: too few returns (%d) — results unreliable.", n)

        sharpes, cagrs, max_dds, n_ruined = [], [], [], 0

        for _ in range(self.n_paths):
            # Bootstrap resample with replacement
            sampled   = self.rng.choice(ret_arr, size=n, replace=True)
            equity    = np.cumprod(1 + sampled)

            # Ruin check
            min_equity = equity.min()
            if min_equity < (1 + ruin_threshold):
                n_ruined += 1

            # Sharpe
            vol    = sampled.std(ddof=1) * np.sqrt(252) + 1e-9
            sharpe = (sampled.mean() * 252) / vol
            sharpes.append(sharpe)

            # CAGR
            total_r = float(equity[-1] - 1)
            years   = n / 252
            cagr    = float((1 + total_r) ** (1 / max(years, 0.01)) - 1)
            cagrs.append(cagr)

            # Max drawdown
            roll_max = np.maximum.accumulate(equity)
            dd       = ((equity - roll_max) / (roll_max + 1e-9)).min()
            max_dds.append(abs(dd))

        sharpes  = np.array(sharpes)
        cagrs    = np.array(cagrs)
        max_dds  = np.array(max_dds)

        prob_ruin = n_ruined / self.n_paths

        logger.info(
            "MC (%d paths): P(ruin)=%.4f%%  Sharpe_p5=%.3f  Sharpe_median=%.3f",
            self.n_paths, prob_ruin * 100,
            float(np.percentile(sharpes, 5)),
            float(np.median(sharpes)),
        )

        return MCResult(
            n_paths       = self.n_paths,
            prob_of_ruin  = prob_ruin,
            sharpe_p5     = float(np.percentile(sharpes, 5)),
            sharpe_median = float(np.median(sharpes)),
            sharpe_p95    = float(np.percentile(sharpes, 95)),
            cagr_median   = float(np.median(cagrs)),
            cagr_p5       = float(np.percentile(cagrs, 5)),
            max_dd_median = float(np.median(max_dds)),
            max_dd_p95    = float(np.percentile(max_dds, 95)),
        )


class StressTester:
    """Simple scenario-based stress test (tail-event simulation)."""

    SCENARIOS = {
        "2008_Crisis":         {"shock": -0.40, "vol_mult": 3.0, "duration_days": 180},
        "COVID_Flash_2020":    {"shock": -0.35, "vol_mult": 4.0, "duration_days": 30},
        "Dotcom_2000":         {"shock": -0.45, "vol_mult": 2.5, "duration_days": 365},
        "Flash_Crash_2010":    {"shock": -0.10, "vol_mult": 5.0, "duration_days": 3},
        "GFC_Recovery":        {"shock": +0.30, "vol_mult": 2.0, "duration_days": 90},
    }

    def run(self, returns: pd.Series) -> Dict:
        """Apply stress scenarios to a return series and return impact metrics."""
        daily_vol = float(returns.std())
        results   = {}

        for name, params in self.SCENARIOS.items():
            shock     = params["shock"]
            duration  = params["duration_days"]
            vol_mult  = params["vol_mult"]

            # Stressed equity path
            stress_ret = (shock / duration) + (returns.std() * vol_mult * 0.1 *
                          np.random.default_rng(42).standard_normal(duration))
            stress_eq  = np.cumprod(1 + stress_ret)
            max_dd     = float(abs(((stress_eq - np.maximum.accumulate(stress_eq)) /
                                   np.maximum.accumulate(stress_eq)).min()))

            results[name] = {
                "scenario_return":   round(shock, 4),
                "stressed_max_dd":   round(max_dd, 4),
                "vol_multiplier":    vol_mult,
                "duration_days":     duration,
            }

        return results
