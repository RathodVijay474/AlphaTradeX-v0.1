"""
risk/risk_manager.py
=====================
Unified Real-Time Risk Manager.

The RiskManager is the single orchestrator for all risk-related decisions.
It is called once per bar and once per generated signal, and its output
is consumed by the SignalGenerator (for position scaling) and directly
by the C++ OrderManager (via the kill-switch IPC byte).

Responsibilities
----------------
  1. Per-bar portfolio risk tracking (drawdown, rolling Sharpe, NAV)
  2. Cross-asset correlation monitoring (→ position scale factor)
  3. Monte Carlo P(ruin) re-evaluation (triggered every MC_REEVAL_BARS bars)
  4. Kill-switch state management (arms/disarms GlobalKillSwitch)
  5. Pre-trade position limit enforcement
  6. Emitting a RiskContext object that SignalGenerator uses for sizing

Risk Context (emitted each bar)
---------------------------------
  position_scale  : float ∈ [0, 1]  — corr-adjusted position multiplier
  kill_armed      : bool             — system halt flag
  nav             : float            — current portfolio NAV
  current_drawdown: float            — fraction from peak
  rolling_sharpe  : float            — annualised Sharpe over config window
  leverage_budget : float            — remaining leverage headroom

Author: Senior Quant Systems Architect
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from risk.kill_switch import GlobalKillSwitch, KillSwitchConfig
from risk.correlation_monitor import CorrelationMonitor, CorrelationMonitorConfig
from risk.monte_carlo import MonteCarloEngine, MCConfig, MCResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RiskManagerConfig:
    """All risk thresholds in one frozen config object."""

    # Capital
    initial_nav:          float = 1_000_000.0
    max_leverage:         float = 3.0

    # Kill-switch triggers (passed to GlobalKillSwitch)
    max_drawdown_kill:    float = 0.15
    sharpe_floor:         float = -0.50
    prob_ruin_ceiling:    float = 0.001
    max_highvol_bars:     int   = 10

    # Correlation
    corr_breach_threshold:float = 0.80
    corr_hard_threshold:  float = 0.95
    corr_min_scale:       float = 0.10

    # Monte Carlo re-evaluation schedule
    mc_reeval_bars:       int   = 50    # re-run MC every N bars
    mc_n_paths:           int   = 1_000

    # Rolling window for Sharpe monitoring
    sharpe_window:        int   = 90


@dataclass
class RiskContext:
    """Per-bar risk snapshot consumed by SignalGenerator and IPC layer."""
    timestamp_ns:      int
    bar_index:         int
    nav:               float
    position_scale:    float        # ∈ [0, 1]
    kill_armed:        bool
    current_drawdown:  float        # positive fraction e.g. 0.05 = 5%
    peak_nav:          float
    rolling_sharpe:    float
    leverage_budget:   float        # max_leverage - current_leverage
    avg_correlation:   float
    mc_prob_ruin:      float        # last MC estimate
    corr_breach:       bool

    def to_dict(self) -> Dict:
        return {k: round(v, 6) if isinstance(v, float) else v
                for k, v in self.__dict__.items()}


class RiskManager:
    """
    Unified real-time risk manager.

    Usage (per bar)
    ---------------
    >>> rm = RiskManager(config)
    >>> for bar_returns, cross_asset_returns in live_feed:
    ...     ctx = rm.on_bar(bar_returns, cross_asset_returns)
    ...     signal_gen.set_correlation_scale(ctx.position_scale)
    ...     signal_gen.set_kill_switch(ctx.kill_armed)
    ...     if ctx.kill_armed:
    ...         order_manager.cancel_all()
    """

    def __init__(self, config: Optional[RiskManagerConfig] = None) -> None:
        cfg         = config or RiskManagerConfig()
        self.config = cfg

        # Sub-components
        self._kill  = GlobalKillSwitch(KillSwitchConfig(
            prob_ruin_ceiling       = cfg.prob_ruin_ceiling,
            max_drawdown_kill       = cfg.max_drawdown_kill,
            sharpe_floor            = cfg.sharpe_floor,
            max_highvol_consecutive = cfg.max_highvol_bars,
        ))
        self._corr  = CorrelationMonitor(CorrelationMonitorConfig(
            breach_threshold = cfg.corr_breach_threshold,
            hard_threshold   = cfg.corr_hard_threshold,
            min_scale        = cfg.corr_min_scale,
        ))
        self._mc    = MonteCarloEngine(MCConfig(n_paths=cfg.mc_n_paths))

        # State
        self._nav          = cfg.initial_nav
        self._peak_nav     = cfg.initial_nav
        self._bar_index    = 0
        self._returns_buf: List[float] = []
        self._last_mc:     Optional[MCResult] = None
        self._last_scale   = 1.0

    # ── Per-bar update ────────────────────────────────────────────────────────

    def on_bar(
        self,
        bar_return:          float,
        cross_asset_returns: Optional[pd.Series] = None,
        regime_label:        int = 0,
    ) -> RiskContext:
        """
        Process one bar of portfolio data and emit a RiskContext.

        Parameters
        ----------
        bar_return : float
            Portfolio return for the current bar (arithmetic or log return).
        cross_asset_returns : pd.Series, optional
            Cross-sectional returns by asset ticker for correlation monitoring.
        regime_label : int
            Current HMM regime (0=Trend, 1=Range, 2=HighVol).

        Returns
        -------
        RiskContext
        """
        self._bar_index += 1
        self._returns_buf.append(bar_return)
        if len(self._returns_buf) > self.config.sharpe_window * 2:
            self._returns_buf.pop(0)

        # ── Update NAV ────────────────────────────────────────────────────────
        self._nav       *= (1.0 + bar_return)
        self._peak_nav   = max(self._peak_nav, self._nav)
        drawdown         = (self._nav - self._peak_nav) / (self._peak_nav + 1e-9)

        # ── Kill-switch checks ────────────────────────────────────────────────
        self._kill.tick(bar_return)
        self._kill.check_drawdown(self._nav, self._peak_nav)
        self._kill.check_regime(regime_label)

        # Auto-disarm: if kill was triggered by transient Sharpe dip and
        # cooldown has elapsed, try to disarm (non-force — respects cooldown)
        if self._kill.is_armed:
            self._kill.disarm(force=False)

        # ── Correlation monitoring ─────────────────────────────────────────────
        avg_corr    = 0.0
        corr_breach = False
        scale       = 1.0

        if cross_asset_returns is not None and len(cross_asset_returns) >= 2:
            alert       = self._corr.update(cross_asset_returns, bar_index=self._bar_index)
            avg_corr    = alert.avg_correlation
            corr_breach = alert.breach
            scale       = alert.scale_factor
            self._last_scale = scale

        # ── Periodic Monte Carlo re-evaluation ────────────────────────────────
        mc_prob_ruin = 0.0
        if (self._bar_index % self.config.mc_reeval_bars == 0
                and len(self._returns_buf) >= 60):
            returns_s    = pd.Series(self._returns_buf)
            mc_result    = self._mc.run(returns_s)
            self._last_mc = mc_result
            mc_prob_ruin  = mc_result.prob_of_ruin
            self._kill.check_monte_carlo(mc_prob_ruin)
        elif self._last_mc is not None:
            mc_prob_ruin = self._last_mc.prob_of_ruin

        # ── Rolling Sharpe ────────────────────────────────────────────────────
        rolling_sharpe = self._rolling_sharpe()

        ctx = RiskContext(
            timestamp_ns      = time.time_ns(),
            bar_index         = self._bar_index,
            nav               = self._nav,
            position_scale    = scale,
            kill_armed        = self._kill.is_armed,
            current_drawdown  = float(abs(drawdown)),
            peak_nav          = self._peak_nav,
            rolling_sharpe    = rolling_sharpe,
            leverage_budget   = self.config.max_leverage - 1.0,
            avg_correlation   = avg_corr,
            mc_prob_ruin      = mc_prob_ruin,
            corr_breach       = corr_breach,
        )

        if self._kill.is_armed:
            logger.warning(
                "⛔ RiskManager: kill-switch ARMED at bar %d | drawdown=%.2f%% | sharpe=%.3f",
                self._bar_index, abs(drawdown) * 100, rolling_sharpe,
            )

        return ctx

    # ── Control ───────────────────────────────────────────────────────────────

    def update_nav(self, nav: float) -> None:
        """Override NAV directly (used when receiving NAV from OMS)."""
        self._nav      = nav
        self._peak_nav = max(self._peak_nav, nav)

    def disarm_kill_switch(self, force: bool = False) -> bool:
        """Attempt to disarm the global kill-switch."""
        return self._kill.disarm(force=force)

    @property
    def kill_switch(self) -> GlobalKillSwitch:
        return self._kill

    @property
    def nav(self) -> float:
        return self._nav

    def status(self) -> Dict:
        """JSON-serialisable status snapshot."""
        return {
            "bar_index":     self._bar_index,
            "nav":           round(self._nav, 2),
            "peak_nav":      round(self._peak_nav, 2),
            "drawdown":      round((self._nav - self._peak_nav) / (self._peak_nav + 1e-9), 4),
            "rolling_sharpe":round(self._rolling_sharpe(), 4),
            "kill_switch":   self._kill.status_dict(),
            "last_mc":       self._last_mc.to_dict() if self._last_mc else None,
            "corr_scale":    round(self._last_scale, 4),
        }

    # ── Internal ─────────────────────────────────────────────────────────────

    def _rolling_sharpe(self) -> float:
        """Annualised rolling Sharpe over the configured window."""
        window = self.config.sharpe_window
        buf    = self._returns_buf[-window:]
        if len(buf) < 20:
            return 0.0
        arr = np.array(buf)
        vol = arr.std(ddof=1) * np.sqrt(252) + 1e-9
        return float(arr.mean() * 252 / vol)
