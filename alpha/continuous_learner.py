"""
alpha/continuous_learner.py
============================
End-of-Day (EOD) Incremental Learning Engine.

Prevents model decay by fine-tuning ensemble weights and Prophet parameters
with each day's realised outcomes.  This implements online learning without
full retraining — critical for live trading where stale models bleed alpha.

Architecture
------------

  EOD Data (new bar)
       │
       ▼
  PerformanceTracker          ← tracks realised vs predicted returns
       │
       ├─ detect_regime_drift()   → triggers HMM refit if distribution drifts
       ├─ update_prophet()        → incremental Prophet warm-start
       ├─ reweight_ensemble()     → Softmax-weighted performance attribution
       └─ emit_model_update()     → serialise updated weights for hot-reload
       
Online Learning Algorithm
-------------------------
  Weights updated via exponentially-weighted online gradient:
    w_i(t+1) = w_i(t) * exp(η * r_i(t)) / Σ_j w_j(t) * exp(η * r_j(t))

  This is the Hedge algorithm (Freund & Schapire, 1997) with η as learning
  rate — guarantees no-regret against best fixed expert in hindsight.

Drift Detection
---------------
  Page-Hinkley test on rolling Sharpe ratio to detect concept drift.
  On drift: triggers full HMM refit and ensemble weight reset.

Persistence
-----------
  Weights persisted to outputs/model_weights.json (atomic JSON swap).
  HMM model persisted to outputs/regime_classifier.pkl.
  Model checkpoint history (last 30 days) in outputs/checkpoints/.

Author: Senior Quant Systems Architect
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ContinuousLearnerConfig:
    """Immutable hyperparameters for the online learning engine."""

    # ── Hedge algorithm ───────────────────────────────────────────────────────
    learning_rate: float = 0.05
    """η: Hedge algorithm learning rate.  Higher → faster adaptation, more noise."""

    weight_smoothing: float = 0.1
    """EMA smoothing applied after Hedge update to prevent weight collapse."""

    min_weight: float = 0.02
    """Floor: no component can drop below 2% weight (prevents degenerate ensembles)."""

    max_weight: float = 0.75
    """Cap: no single component can exceed 75% weight."""

    # ── Drift detection ───────────────────────────────────────────────────────
    ph_lambda: float = 0.05
    """Page-Hinkley sensitivity.  Lower → more sensitive to drift."""

    ph_alpha: float = 0.005
    """Page-Hinkley acceptable drift margin (in std-dev units)."""

    drift_window: int = 60
    """Rolling window for Sharpe-based drift monitoring (bars)."""

    drift_threshold: float = 0.30
    """Sharpe ratio decline threshold to trigger drift alarm (absolute)."""

    # ── Refit schedule ────────────────────────────────────────────────────────
    hmm_refit_min_bars: int = 252
    """Minimum history bars before scheduling an HMM refit."""

    prophet_warm_start_bars: int = 60
    """Bars of new data before triggering Prophet incremental refit."""

    max_checkpoints: int = 30
    """Number of historical weight snapshots to retain."""

    # ── Paths ─────────────────────────────────────────────────────────────────
    weights_path: str       = "outputs/model_weights.json"
    checkpoint_dir: str     = "outputs/checkpoints"
    hmm_path: str           = "outputs/regime_classifier.pkl"
    performance_log: str    = "outputs/perf_log.parquet"


# ─────────────────────────────────────────────────────────────────────────────
# Component Performance Record
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ComponentPerf:
    """Running performance tracker for a single ensemble component."""
    component_id: str
    weight:       float
    cumulative_r: float = 0.0   # cumulative realised return attribution
    n_bars:       int   = 0
    last_return:  float = 0.0

    @property
    def mean_return(self) -> float:
        return self.cumulative_r / max(self.n_bars, 1)

    def update(self, realised_r: float) -> None:
        self.cumulative_r += realised_r
        self.last_return   = realised_r
        self.n_bars       += 1


# ─────────────────────────────────────────────────────────────────────────────
# Page-Hinkley Drift Detector
# ─────────────────────────────────────────────────────────────────────────────

class PageHinkleyDetector:
    """
    Sequential drift detector using the Page-Hinkley test.

    Monitors a scalar statistic (e.g. rolling Sharpe) for distributional
    shifts.  Emits a drift alarm when the cumulative deviation from the
    running mean exceeds the threshold.

    Reference: Page (1954), Hinkley (1971).
    """

    def __init__(self, lambda_: float = 0.05, alpha: float = 0.005) -> None:
        self.lambda_   = lambda_   # sensitivity
        self.alpha     = alpha     # acceptable drift level
        self._sum      = 0.0
        self._min_val  = float("inf")
        self._mean     = 0.0
        self._n        = 0

    def update(self, value: float) -> bool:
        """
        Update detector with new observation.

        Returns
        -------
        bool
            True if drift detected; False otherwise.
        """
        self._n    += 1
        self._mean += (value - self._mean) / self._n

        self._sum  += value - self._mean - self.alpha
        self._min_val = min(self._min_val, self._sum)

        drift = (self._sum - self._min_val) > self.lambda_

        if drift:
            # Auto-reset after detection
            self._sum     = 0.0
            self._min_val = float("inf")
            logger.warning(
                "PageHinkley drift detected: value=%.4f  mean=%.4f  "
                "cumsum=%.4f  threshold=%.4f",
                value, self._mean, self._sum, self.lambda_,
            )

        return drift

    def reset(self) -> None:
        """Hard reset — call after triggered HMM refit."""
        self._sum     = 0.0
        self._min_val = float("inf")
        self._mean    = 0.0
        self._n       = 0


# ─────────────────────────────────────────────────────────────────────────────
# Continuous Learner
# ─────────────────────────────────────────────────────────────────────────────

class ContinuousLearner:
    """
    End-of-Day online learning engine.

    Responsibilities
    ----------------
    1. Ingest EOD realised returns and per-component signal attributions.
    2. Update ensemble weights via the Hedge algorithm.
    3. Detect regime drift via Page-Hinkley test.
    4. Schedule and execute incremental Prophet warm-start.
    5. Persist updated weights atomically (write-then-rename pattern).
    6. Emit a ``ModelUpdate`` event to the hot-reload subscriber.

    Usage
    -----
    >>> learner = ContinuousLearner(config)
    >>> learner.initialise(initial_weights)
    >>> # Called once per trading day at market close:
    >>> update = learner.on_eod_bar(
    ...     realised_return = 0.0023,
    ...     component_signals = {"TimesFM_trend": 0.62, "Prophet_trend": 0.45, ...},
    ...     price_history = price_df,
    ... )
    >>> if update.weights_changed:
    ...     ensemble.reload_weights(update.new_weights)
    """

    def __init__(
        self,
        config: Optional[ContinuousLearnerConfig] = None,
        root_dir: Optional[Path] = None,
    ) -> None:
        self.config    = config or ContinuousLearnerConfig()
        self._root     = root_dir or Path(".")
        self._weights: Dict[str, float] = {}
        self._perfs:   Dict[str, ComponentPerf] = {}
        self._ph       = PageHinkleyDetector(
            lambda_=self.config.ph_lambda,
            alpha=self.config.ph_alpha,
        )
        self._sharpe_buffer: List[float] = []
        self._bar_count:     int = 0
        self._new_data_count: int = 0
        self._initialised    = False

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def initialise(self, initial_weights: Dict[str, float]) -> None:
        """
        Seed the learner with initial ensemble weights.

        Parameters
        ----------
        initial_weights : dict[str, float]
            Component ID → weight mapping.  Must sum to ~1.0.
        """
        self._weights = dict(initial_weights)
        self._normalise_weights()

        for comp_id, w in self._weights.items():
            self._perfs[comp_id] = ComponentPerf(component_id=comp_id, weight=w)

        (self._root / self.config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        self._initialised = True
        logger.info(
            "ContinuousLearner initialised: %d components | weights=%s",
            len(self._weights),
            {k: f"{v:.3f}" for k, v in self._weights.items()},
        )

    # ── EOD Update (main hot path) ────────────────────────────────────────────

    def on_eod_bar(
        self,
        realised_return:    float,
        component_signals:  Dict[str, float],
        price_history:      Optional[pd.DataFrame] = None,
    ) -> "ModelUpdate":
        """
        Process one EOD bar and return a ``ModelUpdate`` event.

        Parameters
        ----------
        realised_return : float
            Portfolio return for the just-closed bar (log return preferred).
        component_signals : dict[str, float]
            Raw signal from each component on this bar ∈ [-1, +1].
        price_history : pd.DataFrame, optional
            Full price history for potential HMM / Prophet refit.

        Returns
        -------
        ModelUpdate
            Encapsulates weight changes, drift flag, and Prophet refit flag.
        """
        self._require_initialised()
        self._bar_count      += 1
        self._new_data_count += 1

        # ── 1. Component return attribution ──────────────────────────────────
        component_returns = self._attribute_returns(realised_return, component_signals)

        # ── 2. Hedge algorithm weight update ─────────────────────────────────
        old_weights = dict(self._weights)
        self._hedge_update(component_returns)
        weights_changed = self._weights != old_weights

        # ── 3. Update performance trackers ───────────────────────────────────
        for comp_id, comp_ret in component_returns.items():
            if comp_id in self._perfs:
                self._perfs[comp_id].update(comp_ret)
                self._perfs[comp_id].weight = self._weights.get(comp_id, 0.0)

        # ── 4. Drift detection ───────────────────────────────────────────────
        rolling_sharpe = self._compute_rolling_sharpe(realised_return)
        drift_detected = self._ph.update(rolling_sharpe)

        # ── 5. Decide on HMM refit ───────────────────────────────────────────
        hmm_refit_triggered = False
        if drift_detected and price_history is not None:
            n_bars = len(price_history)
            if n_bars >= self.config.hmm_refit_min_bars:
                hmm_refit_triggered = self._trigger_hmm_refit(price_history)
                if hmm_refit_triggered:
                    self._ph.reset()
                    self._reset_weights()  # reset to uniform after regime shift

        # ── 6. Decide on Prophet warm-start ──────────────────────────────────
        prophet_refit = (
            self._new_data_count >= self.config.prophet_warm_start_bars
            and price_history is not None
        )
        if prophet_refit:
            self._new_data_count = 0

        # ── 7. Persist ───────────────────────────────────────────────────────
        if weights_changed or hmm_refit_triggered:
            self._save_weights()
            self._save_checkpoint()

        update = ModelUpdate(
            bar_index          = self._bar_count,
            timestamp_ns       = time.time_ns(),
            new_weights        = dict(self._weights),
            old_weights        = old_weights,
            weights_changed    = weights_changed,
            drift_detected     = drift_detected,
            hmm_refit_triggered= hmm_refit_triggered,
            prophet_refit      = prophet_refit,
            rolling_sharpe     = rolling_sharpe,
            component_returns  = component_returns,
        )

        logger.info(
            "EOD update bar=%d | drift=%s | hmm_refit=%s | sharpe=%.4f | "
            "top_weight=%s(%.3f)",
            self._bar_count,
            drift_detected,
            hmm_refit_triggered,
            rolling_sharpe,
            *((max(self._weights, key=self._weights.get), max(self._weights.values()))
              if self._weights else ("none", 0.0)),
        )

        return update

    # ── Current weights (hot-reload endpoint) ────────────────────────────────

    @property
    def weights(self) -> Dict[str, float]:
        """Current ensemble weights (snapshot copy — safe to mutate)."""
        return dict(self._weights)

    def load_weights(self, path: Optional[Path] = None) -> bool:
        """
        Load persisted weights from disk.

        Returns True on success, False if file not found.
        """
        p = path or (self._root / self.config.weights_path)
        if not p.exists():
            logger.debug("No persisted weights at %s — using initialised weights.", p)
            return False

        with open(p) as f:
            data = json.load(f)

        self._weights = data["weights"]
        self._normalise_weights()
        logger.info("Weights hot-loaded from %s: %s", p, self._weights)
        return True

    # ── Performance summary ───────────────────────────────────────────────────

    def performance_summary(self) -> pd.DataFrame:
        """
        Return a DataFrame summarising per-component performance metrics.

        Columns: component_id, weight, mean_return, cumulative_return, n_bars
        """
        records = [
            {
                "component":        p.component_id,
                "weight":           round(p.weight, 4),
                "mean_return":      round(p.mean_return, 6),
                "cumulative_return":round(p.cumulative_r, 6),
                "n_bars":           p.n_bars,
            }
            for p in self._perfs.values()
        ]
        return pd.DataFrame(records).sort_values("weight", ascending=False)

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _require_initialised(self) -> None:
        if not self._initialised:
            raise RuntimeError(
                "ContinuousLearner.initialise() must be called before on_eod_bar()."
            )

    def _attribute_returns(
        self,
        realised_r: float,
        signals:    Dict[str, float],
    ) -> Dict[str, float]:
        """
        Attribute realised return to each component proportional to its signal.

        Effective return per component:
            r_i = realised_r * (w_i * s_i) / Σ_j w_j * s_j
        where s_i is the signal that was active this bar.
        """
        attributed: Dict[str, float] = {}
        total_exposure = sum(
            self._weights.get(comp, 0.0) * abs(sig)
            for comp, sig in signals.items()
        )
        if total_exposure < 1e-9:
            # No active signals — attribute zero to all components
            return {comp: 0.0 for comp in signals}

        for comp, sig in signals.items():
            w = self._weights.get(comp, 0.0)
            attributed[comp] = realised_r * (w * abs(sig)) / total_exposure

        return attributed

    def _hedge_update(self, component_returns: Dict[str, float]) -> None:
        """
        Apply the Hedge algorithm to update ensemble weights.

        w_i(t+1) ∝ w_i(t) * exp(η * r_i(t))

        After update: apply min/max clipping and re-normalise.
        """
        cfg = self.config
        new_weights: Dict[str, float] = {}

        for comp_id, w in self._weights.items():
            r_i = component_returns.get(comp_id, 0.0)
            update_factor = np.exp(cfg.learning_rate * r_i)
            # EMA smoothing blends current weight with the updated weight
            raw_new = w * ((1.0 - cfg.weight_smoothing) * update_factor + cfg.weight_smoothing)
            # Clip to [min, max]
            new_weights[comp_id] = np.clip(raw_new, cfg.min_weight, cfg.max_weight)

        self._weights = new_weights
        self._normalise_weights()

    def _normalise_weights(self) -> None:
        """Project weights onto the probability simplex (sum to 1.0)."""
        total = sum(self._weights.values())
        if total < 1e-12:
            # Degenerate: reset to uniform
            n = len(self._weights)
            self._weights = {k: 1.0 / n for k in self._weights}
        else:
            self._weights = {k: v / total for k, v in self._weights.items()}

    def _reset_weights(self) -> None:
        """Reset to uniform weights (called after regime drift refit)."""
        n = len(self._weights)
        self._weights = {k: 1.0 / n for k in self._weights}
        logger.info("Weights reset to uniform (post-drift refit): %.4f each", 1.0 / n)

    def _compute_rolling_sharpe(self, new_return: float) -> float:
        """
        Compute rolling Sharpe ratio over ``drift_window`` recent bars.

        Returns 0.0 if insufficient history.
        """
        self._sharpe_buffer.append(new_return)
        window = self.config.drift_window

        if len(self._sharpe_buffer) > window:
            self._sharpe_buffer.pop(0)

        if len(self._sharpe_buffer) < 20:   # minimum for meaningful Sharpe
            return 0.0

        arr   = np.array(self._sharpe_buffer)
        mean  = arr.mean() * 252
        vol   = arr.std(ddof=1) * np.sqrt(252)
        return float(mean / vol) if vol > 1e-9 else 0.0

    def _trigger_hmm_refit(self, price_history: pd.DataFrame) -> bool:
        """
        Attempt an HMM refit using the latest price history.

        Runs in-process (synchronous).  In production, this should be
        dispatched to a background thread / subprocess to avoid blocking
        the signal generation loop.

        Returns True if refit succeeded.
        """
        try:
            from alpha.data_preprocessing import FeatureEngineer, PreprocessingConfig
            from alpha.regime_detection import RegimeClassifier, RegimeClassifierConfig

            logger.info("Triggering HMM refit (%d bars)...", len(price_history))
            fe       = FeatureEngineer(PreprocessingConfig())
            features = fe.transform(price_history)

            clf = RegimeClassifier(RegimeClassifierConfig())
            clf.fit(features)

            clf.save(self._root / self.config.hmm_path)
            logger.info("HMM refit complete and saved → %s", self.config.hmm_path)
            return True

        except Exception as exc:
            logger.error("HMM refit failed: %s", exc, exc_info=True)
            return False

    def _save_weights(self) -> None:
        """Atomically persist current weights to JSON (write-then-rename)."""
        p    = self._root / self.config.weights_path
        tmp  = p.with_suffix(".tmp")
        payload = {
            "weights":    self._weights,
            "timestamp":  time.time(),
            "bar_count":  self._bar_count,
        }
        with open(tmp, "w") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, p)   # atomic rename — no partial writes visible to readers
        logger.debug("Weights persisted → %s", p)

    def _save_checkpoint(self) -> None:
        """Save a timestamped weight snapshot to the checkpoint directory."""
        ckpt_dir = self._root / self.config.checkpoint_dir
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        fname   = ckpt_dir / f"weights_{self._bar_count:06d}_{int(time.time())}.json"
        payload = {"weights": self._weights, "bar": self._bar_count, "ts": time.time()}

        with open(fname, "w") as f:
            json.dump(payload, f)

        # Prune old checkpoints
        checkpoints = sorted(ckpt_dir.glob("weights_*.json"))
        excess      = len(checkpoints) - self.config.max_checkpoints
        for old in checkpoints[:excess]:
            old.unlink()
            logger.debug("Pruned old checkpoint: %s", old)


# ─────────────────────────────────────────────────────────────────────────────
# Model Update Event
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ModelUpdate:
    """
    Event emitted by ContinuousLearner.on_eod_bar().

    Consumed by SignalGenerator to hot-reload weights without restart.
    """
    bar_index:           int
    timestamp_ns:        int
    new_weights:         Dict[str, float]
    old_weights:         Dict[str, float]
    weights_changed:     bool
    drift_detected:      bool
    hmm_refit_triggered: bool
    prophet_refit:       bool
    rolling_sharpe:      float
    component_returns:   Dict[str, float]

    @property
    def weight_delta(self) -> Dict[str, float]:
        """Per-component weight change: new - old."""
        return {
            k: self.new_weights.get(k, 0.0) - self.old_weights.get(k, 0.0)
            for k in set(list(self.new_weights) + list(self.old_weights))
        }

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["weight_delta"] = self.weight_delta
        return d