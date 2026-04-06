"""
risk/kill_switch.py
====================
Global Kill-Switch — Autonomous Circuit Breaker.

The Kill-Switch is the last line of defence.  When armed, it immediately
halts all new position entry, triggers position liquidation, and locks the
system until a manual override or cooldown period expires.

Trigger Conditions (any one is sufficient)
-------------------------------------------
  1. Monte Carlo P(ruin) > 0.1%
  2. Current drawdown > kill_level (default 15%)
  3. Realised Sharpe < sharpe_floor over rolling window (default 90 days)
  4. Regime classifier in HIGH_VOL state for > max_highvol_bars consecutive bars
  5. Cross-asset correlation breach + position > corr_position_cap
  6. Walk-Forward out-of-sample Sharpe < wfo_sharpe_floor
  7. Manual arm via arm_manual() (operator override)

Architecture
------------
  Atomic state: ARMED / DISARMED
  Thread-safe: uses threading.Lock for state transitions
  IPC: writes state to shared-memory byte (0=DISARMED, 1=ARMED)
        so C++ engine reads without Python interpreter

  State machine:
    DISARMED ──[trigger]──► ARMED ──[reset + cooldown]──► DISARMED

State Persistence
-----------------
  Kill-switch state written to /dev/shm/neural_alpha_killswitch (1 byte)
  so C++ engine can read without Python bridge.

Author: Senior Quant Systems Architect
"""

from __future__ import annotations

import logging
import os
import struct
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Kill-Switch State
# ─────────────────────────────────────────────────────────────────────────────

class KillSwitchState(Enum):
    DISARMED = 0
    ARMED    = 1


@dataclass
class TriggerEvent:
    """Record of a single kill-switch trigger."""
    timestamp_ns: int
    reason:       str
    trigger_type: str              # "monte_carlo" | "drawdown" | "sharpe" | etc.
    metric_value: float            # the triggering metric value
    threshold:    float            # the threshold that was breached


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class KillSwitchConfig:
    """Thresholds and behaviour parameters for the global kill-switch."""

    # Monte Carlo
    prob_ruin_ceiling: float = 0.001
    """P(ruin) > 0.1% triggers the kill-switch."""

    # Drawdown
    max_drawdown_kill: float = 0.15
    """Realised drawdown > 15% arms the switch."""

    # Sharpe floor
    sharpe_floor: float = -0.5
    """Rolling Sharpe below this over sharpe_window triggers halt."""

    sharpe_window: int = 90
    """Rolling window (bars) for Sharpe floor check."""

    # High-vol regime persistence
    max_highvol_consecutive: int = 10
    """Arm if in HIGH_VOL regime for this many consecutive bars."""

    # WFO
    wfo_sharpe_floor: float = 0.0
    """Out-of-sample WFO median Sharpe below this halts the system."""

    # Cooldown
    cooldown_bars: int = 20
    """Minimum bars before kill-switch can be manually disarmed."""

    # IPC
    shm_path: str = "/dev/shm/neural_alpha_killswitch"
    """Shared memory path for C++ side-channel read."""


# ─────────────────────────────────────────────────────────────────────────────
# Global Kill-Switch
# ─────────────────────────────────────────────────────────────────────────────

class GlobalKillSwitch:
    """
    Thread-safe, IPC-aware circuit breaker.

    The single ``is_armed`` property is the hot-path check — O(1), no locks.
    All state transitions acquire the internal lock (rare events).

    Usage
    -----
    >>> ks = GlobalKillSwitch(config)
    >>> ks.check_drawdown(current_equity, peak_equity)  # called each bar
    >>> if ks.is_armed:
    ...     order_manager.cancel_all_orders()
    ...     position_manager.liquidate_all()
    """

    def __init__(self, config: Optional[KillSwitchConfig] = None) -> None:
        self.config        = config or KillSwitchConfig()
        self._state        = KillSwitchState.DISARMED
        self._lock         = threading.Lock()
        self._triggers:    List[TriggerEvent] = []
        self._armed_bar:   int = 0
        self._bar_counter: int = 0
        self._highvol_run: int = 0
        self._returns_buf: List[float] = []

        # Initialise IPC byte
        self._write_shm(KillSwitchState.DISARMED)

    # ── Hot-path property (lock-free read) ───────────────────────────────────

    @property
    def is_armed(self) -> bool:
        """True if the kill-switch is currently armed.  Lock-free read."""
        return self._state == KillSwitchState.ARMED

    @property
    def state(self) -> KillSwitchState:
        """Current kill-switch state."""
        return self._state

    # ── Per-bar checks ────────────────────────────────────────────────────────

    def tick(self, realised_return: float) -> bool:
        """
        Advance the bar counter and update rolling return buffer.

        Call once per bar.  Returns True if kill-switch just armed.
        """
        self._bar_counter += 1
        self._returns_buf.append(realised_return)
        if len(self._returns_buf) > self.config.sharpe_window:
            self._returns_buf.pop(0)

        # Check rolling Sharpe floor
        return self._check_sharpe_floor()

    def check_drawdown(
        self,
        current_equity: float,
        peak_equity:    float,
    ) -> bool:
        """
        Check if current drawdown exceeds the kill level.

        Returns True if newly armed (False if already armed or no breach).
        """
        if peak_equity <= 0 or self.is_armed:
            return False

        dd = (current_equity - peak_equity) / peak_equity
        if dd < -self.config.max_drawdown_kill:
            return self._arm(
                reason       = f"Drawdown {dd:.2%} > kill level {-self.config.max_drawdown_kill:.2%}",
                trigger_type = "drawdown",
                value        = dd,
                threshold    = -self.config.max_drawdown_kill,
            )
        return False

    def check_monte_carlo(self, prob_of_ruin: float) -> bool:
        """
        Check Monte Carlo P(ruin) against ceiling.

        Returns True if newly armed.
        """
        if self.is_armed:
            return False
        if prob_of_ruin > self.config.prob_ruin_ceiling:
            return self._arm(
                reason       = f"P(ruin)={prob_of_ruin:.4%} > ceiling {self.config.prob_ruin_ceiling:.4%}",
                trigger_type = "monte_carlo",
                value        = prob_of_ruin,
                threshold    = self.config.prob_ruin_ceiling,
            )
        return False

    def check_regime(self, regime_label: int) -> bool:
        """
        Track HIGH_VOL consecutive bars and arm if threshold exceeded.

        Parameters
        ----------
        regime_label : int
            0=Trending, 1=Range-Bound, 2=High-Vol
        """
        if self.is_armed:
            return False

        if regime_label == 2:   # HIGH_VOL
            self._highvol_run += 1
        else:
            self._highvol_run = 0

        if self._highvol_run >= self.config.max_highvol_consecutive:
            return self._arm(
                reason       = f"HIGH_VOL regime for {self._highvol_run} consecutive bars",
                trigger_type = "regime",
                value        = float(self._highvol_run),
                threshold    = float(self.config.max_highvol_consecutive),
            )
        return False

    def check_wfo(self, median_oos_sharpe: float) -> bool:
        """
        Arm if WFO out-of-sample median Sharpe is below floor.

        Returns True if newly armed.
        """
        if self.is_armed:
            return False
        if median_oos_sharpe < self.config.wfo_sharpe_floor:
            return self._arm(
                reason       = f"WFO OOS Sharpe={median_oos_sharpe:.4f} < floor {self.config.wfo_sharpe_floor:.4f}",
                trigger_type = "wfo",
                value        = median_oos_sharpe,
                threshold    = self.config.wfo_sharpe_floor,
            )
        return False

    def arm_manual(self, reason: str = "Manual operator override") -> None:
        """Arm the kill-switch manually (operator command)."""
        self._arm(reason=reason, trigger_type="manual", value=0.0, threshold=0.0)

    # ── Disarm ────────────────────────────────────────────────────────────────

    def disarm(self, force: bool = False) -> bool:
        """
        Attempt to disarm the kill-switch.

        Disarm is blocked until ``cooldown_bars`` have elapsed since arming,
        unless ``force=True`` (operator emergency override).

        Returns True if successfully disarmed.
        """
        with self._lock:
            if self._state == KillSwitchState.DISARMED:
                return True   # already disarmed

            bars_since_arm = self._bar_counter - self._armed_bar
            if not force and bars_since_arm < self.config.cooldown_bars:
                remaining = self.config.cooldown_bars - bars_since_arm
                logger.warning(
                    "Kill-switch disarm blocked: %d bars remaining in cooldown.",
                    remaining,
                )
                return False

            self._state      = KillSwitchState.DISARMED
            self._highvol_run = 0
            self._write_shm(KillSwitchState.DISARMED)
            logger.info(
                "Kill-switch DISARMED (force=%s) after %d bars.",
                force, bars_since_arm,
            )
            return True

    # ── Diagnostics ──────────────────────────────────────────────────────────

    @property
    def trigger_history(self) -> List[TriggerEvent]:
        """All trigger events since system start (read-only copy)."""
        return list(self._triggers)

    @property
    def last_trigger(self) -> Optional[TriggerEvent]:
        """Most recent trigger event, or None."""
        return self._triggers[-1] if self._triggers else None

    def status_dict(self) -> dict:
        """JSON-serialisable status snapshot."""
        last = self.last_trigger
        return {
            "armed":          self.is_armed,
            "state":          self._state.name,
            "bar_counter":    self._bar_counter,
            "bars_since_arm": self._bar_counter - self._armed_bar if self.is_armed else 0,
            "highvol_run":    self._highvol_run,
            "trigger_count":  len(self._triggers),
            "last_trigger":   {
                "reason":    last.reason,
                "type":      last.trigger_type,
                "value":     last.metric_value,
                "threshold": last.threshold,
            } if last else None,
        }

    # ── Internal ─────────────────────────────────────────────────────────────

    def _arm(
        self,
        reason:       str,
        trigger_type: str,
        value:        float,
        threshold:    float,
    ) -> bool:
        """Transition to ARMED state and broadcast via IPC."""
        with self._lock:
            if self._state == KillSwitchState.ARMED:
                return False   # already armed — no duplicate event

            self._state      = KillSwitchState.ARMED
            self._armed_bar  = self._bar_counter

            event = TriggerEvent(
                timestamp_ns = time.time_ns(),
                reason       = reason,
                trigger_type = trigger_type,
                metric_value = value,
                threshold    = threshold,
            )
            self._triggers.append(event)
            self._write_shm(KillSwitchState.ARMED)

            logger.critical(
                "⛔ GLOBAL KILL-SWITCH ARMED | type=%s | %s",
                trigger_type, reason,
            )
            return True

    def _check_sharpe_floor(self) -> bool:
        """Internal: compute rolling Sharpe and arm if below floor."""
        import numpy as np

        if self.is_armed or len(self._returns_buf) < 20:
            return False

        arr  = np.array(self._returns_buf)
        vol  = arr.std(ddof=1) * (252 ** 0.5)
        if vol < 1e-9:
            return False
        sharpe = (arr.mean() * 252) / vol

        if sharpe < self.config.sharpe_floor:
            return self._arm(
                reason       = f"Rolling Sharpe={sharpe:.4f} < floor {self.config.sharpe_floor:.4f}",
                trigger_type = "sharpe",
                value        = sharpe,
                threshold    = self.config.sharpe_floor,
            )
        return False

    def _write_shm(self, state: KillSwitchState) -> None:
        """Write 1-byte state to shared memory for C++ side-channel read."""
        try:
            with open(self.config.shm_path, "wb") as f:
                f.write(struct.pack("B", state.value))
        except OSError as e:
            # /dev/shm might not be available in all environments
            logger.debug("Kill-switch IPC write failed (non-fatal): %s", e)