"""neural_alpha.backtest — Backtesting and validation layer."""
from backtest.engine import (
    VectorisedBacktester, BacktestConfig, BacktestResult, BacktestMetrics,
    WalkForwardOptimiser, WFOConfig, WFOResult,
    MonteCarloSimulator, StressTester, compute_metrics,
)
from backtest.wfo_validator import ValidationGate

__all__ = [
    "VectorisedBacktester", "BacktestConfig", "BacktestResult", "BacktestMetrics",
    "WalkForwardOptimiser", "WFOConfig", "WFOResult",
    "MonteCarloSimulator", "StressTester", "compute_metrics",
    "ValidationGate",
]
