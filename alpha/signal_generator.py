"""
alpha/signal_generator.py
==========================
Signal Generator — Full Alpha Pipeline Orchestrator.

Pipeline (per bar)
------------------
  1. Feature snapshot (latest row from feature matrix)
  2. Regime classification → (label, probs)
  3. Ensemble forecast → FCS
  4. Sentiment gate → ALLOW / BLOCK
  5. Volatility target (ATR-normalised)
  6. Kelly position sizing (regime-adjusted)
  7. Correlation scale factor (from CorrelationMonitor)
  8. RationaleMetadata construction (XAI)
  9. AlphaSignal serialisation → IPC ring buffer

Kill-switch check integrated at step 0; aborts immediately if armed.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from alpha.signal_contract import AlphaSignal, Regime
from alpha.data_preprocessing import FeatureEngineer, PreprocessingConfig
from alpha.regime_detection import RegimeClassifier, RegimeClassifierConfig
from alpha.forecast_ensemble import EnsembleForecast, EnsembleConfig
from alpha.sentiment_filter import SentimentFilter, SentimentConfig
from alpha.rationale_metadata import (
    AttributionEngine, ComponentID, build_standard_attributions, RationaleMetadata,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SignalGeneratorConfig:
    # Kelly sizing
    kelly_fraction:     float = 0.25    # fractional Kelly (25% of full Kelly)
    max_position:       float = 1.0     # absolute cap on position size
    min_fcs_threshold:  float = 0.05    # FCS below this → position = 0

    # ATR volatility target
    vol_target:         float = 0.10    # target 10% annualised portfolio vol
    atr_lookback:       int   = 14

    # Regime leverage multipliers (overrides EnsembleConfig)
    leverage_cap:       float = 2.0


class SignalGenerator:
    """
    Per-bar signal generator.

    Usage
    -----
    >>> gen = SignalGenerator(config)
    >>> gen.initialise(ohlcv_df)    # fits HMM and ensemble on history
    >>> for bar in live_bars:
    ...     signal, rationale = gen.on_bar(bar)
    ...     ipc.publish(signal)
    """

    def __init__(
        self,
        config:          Optional[SignalGeneratorConfig] = None,
        ensemble_config: Optional[EnsembleConfig]         = None,
        regime_config:   Optional[RegimeClassifierConfig] = None,
    ) -> None:
        self.config     = config or SignalGeneratorConfig()
        self._fe        = FeatureEngineer(PreprocessingConfig())
        self._regime    = RegimeClassifier(regime_config or RegimeClassifierConfig())
        self._ensemble  = EnsembleForecast(ensemble_config or EnsembleConfig())
        self._sentiment = SentimentFilter(SentimentConfig())
        self._attr_eng  = AttributionEngine()
        self._corr_scale: float = 1.0
        self._kill_armed: bool  = False
        self._bar_count:  int   = 0

    def initialise(self, ohlcv: pd.DataFrame) -> None:
        """Fit HMM regime classifier on historical data."""
        features = self._fe.transform(ohlcv)
        self._regime.fit(features)
        logger.info("SignalGenerator initialised on %d bars.", len(ohlcv))

    def set_correlation_scale(self, scale: float) -> None:
        """Called by CorrelationMonitor to scale down position on breach."""
        self._corr_scale = float(np.clip(scale, 0.0, 1.0))

    def set_kill_switch(self, armed: bool) -> None:
        """Propagate global kill-switch state."""
        self._kill_armed = armed

    def on_bar(
        self,
        ohlcv: pd.DataFrame,
    ) -> Tuple[AlphaSignal, RationaleMetadata]:
        """
        Generate one AlphaSignal from the latest bar.

        Parameters
        ----------
        ohlcv : pd.DataFrame
            OHLCV history (enough context for feature engineering).

        Returns
        -------
        AlphaSignal, RationaleMetadata
        """
        self._bar_count += 1
        cfg = self.config

        # ── 0. Kill-switch abort ────────────────────────────────────────────
        if self._kill_armed:
            return self._flat_signal(), self._flat_rationale()

        # ── 1. Feature engineering ──────────────────────────────────────────
        features = self._fe.transform(ohlcv)
        if len(features) == 0:
            return self._flat_signal(), self._flat_rationale()

        close = ohlcv["close"]

        # ── 2. Regime classification ────────────────────────────────────────
        regime_label, regime_probs = self._regime.predict_bar(features.iloc[-1])
        p0 = float(regime_probs[0]) if len(regime_probs) > 0 else 0.34
        p1 = float(regime_probs[1]) if len(regime_probs) > 1 else 0.33
        p2 = float(regime_probs[2]) if len(regime_probs) > 2 else 0.33

        # ── 3. Ensemble forecast ────────────────────────────────────────────
        ens_result = self._ensemble.generate_signal(
            close=close,
            features=features,
            regime=regime_label,
            regime_probs=regime_probs,
        )
        fcs              = ens_result["fcs"]
        comp_signals     = ens_result["component_signals"]
        weights_used     = ens_result["weights_used"]
        leverage_scalar  = ens_result["leverage_scalar"]

        # ── 4. Sentiment gate ───────────────────────────────────────────────
        sentiment_score = self._sentiment.score(features, regime_label)
        sentiment_gate  = self._sentiment.gate(features, regime_label)

        # ── 5. Volatility target ────────────────────────────────────────────
        atr_norm = float(features["atr_norm"].iloc[-1]) if "atr_norm" in features.columns else 1.0
        vol_target = float(np.clip(cfg.vol_target / max(atr_norm, 1e-6), 0.1, 5.0))

        # ── 6. Kelly position sizing ────────────────────────────────────────
        raw_position = self._kelly_position(fcs, vol_target, leverage_scalar)

        # ── 7. Correlation scaling ──────────────────────────────────────────
        final_position = float(np.clip(
            raw_position * self._corr_scale, -cfg.max_position, cfg.max_position
        ))

        # ── 8. Build RationaleMetadata ──────────────────────────────────────
        rsi_val = float(features["rsi"].iloc[-1]) if "rsi" in features.columns else 50.0
        rsi_sig = comp_signals.get("rsi_mr", 0.0)

        attribution_tuples = build_standard_attributions(
            timesfm_signal   = comp_signals.get("timesfm", 0.0),
            prophet_signal   = comp_signals.get("prophet", 0.0),
            vol_adj_signal   = comp_signals.get("vol_adj", 0.0),
            sentiment_score  = sentiment_score,
            rsi_signal       = rsi_sig,
            rsi_value        = rsi_val,
        )

        corr_breach = (self._corr_scale < 1.0)
        rationale   = self._attr_eng.compute(
            attributions       = attribution_tuples,
            fcs                = fcs,
            regime_name        = Regime.NAMES.get(regime_label, "Unknown"),
            regime_label       = regime_label,
            prob_trending      = p0,
            prob_range         = p1,
            prob_highvol       = p2,
            sentiment_gate     = sentiment_gate,
            kill_switch_armed  = self._kill_armed,
            correlation_breach = corr_breach,
            target_position    = final_position,
            leverage_scalar    = leverage_scalar,
            volatility_target  = vol_target,
        )

        # ── 9. Assemble AlphaSignal ─────────────────────────────────────────
        signal = AlphaSignal(
            timestamp_ns          = time.time_ns(),
            fcs                   = fcs,
            regime                = regime_label,
            target_position       = final_position,
            volatility_target     = vol_target,
            sentiment_gate        = sentiment_gate,
            regime_prob_trending  = p0,
            regime_prob_range     = p1,
            regime_prob_highvol   = p2,
        )

        logger.debug(
            "Bar %d | %s | FCS=%+.4f | pos=%+.4f | gate=%s | regime=%s",
            self._bar_count, "LIVE" if not self._kill_armed else "KILL",
            fcs, final_position,
            "ALLOW" if sentiment_gate else "BLOCK",
            Regime.NAMES.get(regime_label, "?"),
        )

        return signal, rationale

    def reload_ensemble_weights(self, weights: Dict[str, float]) -> None:
        """Hot-reload weights from ContinuousLearner update."""
        self._ensemble.reload_weights(weights)

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _kelly_position(
        self,
        fcs:            float,
        vol_target:     float,
        leverage:       float,
    ) -> float:
        """
        Kelly-fraction position sizing with leverage and vol-target adjustment.

        Full Kelly: f = μ / σ²  (approximated by FCS / vol_target)
        Fractional: f* = kelly_fraction × f
        """
        cfg = self.config
        if abs(fcs) < cfg.min_fcs_threshold:
            return 0.0
        kelly_f  = (abs(fcs) / max(vol_target, 0.01)) * cfg.kelly_fraction
        position = np.sign(fcs) * min(kelly_f * leverage, cfg.max_position)
        return float(np.clip(position, -cfg.max_position, cfg.max_position))

    def _flat_signal(self) -> AlphaSignal:
        return AlphaSignal(
            fcs=0.0, regime=Regime.TRENDING, target_position=0.0,
            sentiment_gate=0, volatility_target=1.0,
        )

    def _flat_rationale(self) -> RationaleMetadata:
        from alpha.rationale_metadata import AttributionEntry, RationaleMetadata
        return RationaleMetadata(
            timestamp_ns=time.time_ns(), fcs=0.0, regime_name="Unknown", regime_label=0,
            attributions=[], prob_trending=0.34, prob_range=0.33, prob_highvol=0.33,
            sentiment_gate=0, kill_switch_armed=self._kill_armed, correlation_breach=False,
            target_position=0.0, leverage_scalar=1.0, volatility_target=1.0,
            narrative="Kill-switch armed — no signal." if self._kill_armed else "Insufficient data.",
        )
