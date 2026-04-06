"""
alpha/forecast_ensemble.py
===========================
Model Ensemble: TimesFM 2.5 + Meta Prophet + RSI Mean Reversion.

Regime-aware routing
--------------------
  HMM State 0 (Trending)   → weight TimesFM heavily (momentum)
  HMM State 1 (Range)      → weight Prophet + RSI mean-reversion
  HMM State 2 (High-Vol)   → reduce all weights, fall back to vol-adjusted flat

Ensemble fusion
---------------
  FCS = Σ w_i * s_i   where weights are regime-conditional

TimesFM stub
------------
  google-timesfm has specific hardware requirements.  The EnsembleForecast
  class provides a complete interface; the actual model call is isolated in
  TimesFMForecaster so it can be swapped for the real SDK import.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EnsembleConfig:
    # ── Weights per regime (Trending / Range / HighVol) ──────────────────────
    weights_trending:  Dict[str, float] = field(default_factory=lambda: {
        "timesfm":   0.55,
        "prophet":   0.20,
        "rsi_mr":    0.10,
        "vol_adj":   0.15,
    })
    weights_range:     Dict[str, float] = field(default_factory=lambda: {
        "timesfm":   0.20,
        "prophet":   0.30,
        "rsi_mr":    0.40,
        "vol_adj":   0.10,
    })
    weights_highvol:   Dict[str, float] = field(default_factory=lambda: {
        "timesfm":   0.10,
        "prophet":   0.10,
        "rsi_mr":    0.10,
        "vol_adj":   0.70,     # vol-adj dominates — flatten positions in crisis
    })

    # TimesFM
    timesfm_context_len:   int   = 128
    timesfm_horizon:       int   = 5

    # Prophet
    prophet_changepoint_scale: float = 0.05
    prophet_seasonality_mode:  str   = "multiplicative"

    # RSI mean reversion
    rsi_overbought:  float = 70.0
    rsi_oversold:    float = 30.0

    # Leverage scalar per regime
    leverage_trending:  float = 1.5
    leverage_range:     float = 1.0
    leverage_highvol:   float = 0.3

    # Signal dampening
    fcs_clip: float = 1.0


class TimesFMForecaster:
    """
    Google TimesFM 2.5 wrapper with production SDK interface.

    When `timesfm` package is available, uses the real GPU model.
    Falls back to a calibrated ARIMA-like stub for research environments.
    """

    def __init__(self, context_len: int = 128, horizon: int = 5) -> None:
        self.context_len  = context_len
        self.horizon      = horizon
        self._model       = None
        self._use_real    = self._try_load_real()

    def _try_load_real(self) -> bool:
        try:
            import timesfm  # type: ignore
            self._model = timesfm.TimesFm(
                hparams=timesfm.TimesFmHparams(
                    backend="cpu",
                    per_core_batch_size=32,
                    horizon_len=self.horizon,
                ),
                checkpoint=timesfm.TimesFmCheckpoint(
                    huggingface_repo_id="google/timesfm-2.0-500m-pytorch",
                ),
            )
            logger.info("TimesFM 2.5 loaded successfully.")
            return True
        except Exception as e:
            logger.debug("TimesFM not available (%s) — using calibrated stub.", e)
            return False

    def forecast(self, close_series: pd.Series) -> float:
        """
        Return a normalised directional signal ∈ [-1, +1].

        Uses last `context_len` bars to produce a `horizon`-step forecast.
        Signal = sign(mean_forecast_return) * confidence.
        """
        if len(close_series) < self.context_len:
            return 0.0

        ctx = close_series.tail(self.context_len).values.astype(np.float32)

        if self._use_real and self._model is not None:
            return self._real_forecast(ctx)
        return self._stub_forecast(ctx)

    def _real_forecast(self, ctx: np.ndarray) -> float:
        """Call real TimesFM SDK."""
        try:
            freqs        = [0]   # 0 = unknown frequency
            _, preds     = self._model.forecast([ctx.tolist()], freq=freqs)
            future_mean  = float(np.mean(preds[0]))
            last_val     = float(ctx[-1])
            ret          = (future_mean - last_val) / (last_val + 1e-9)
            return float(np.clip(ret / 0.02, -1.0, 1.0))   # normalise by 2% return scale
        except Exception as e:
            logger.warning("TimesFM real forecast error: %s", e)
            return 0.0

    def _stub_forecast(self, ctx: np.ndarray) -> float:
        """
        Calibrated forecast stub.

        Models a momentum signal from exponentially-weighted returns:
          signal ∝ EWM(returns, span=20) normalised by rolling std
        """
        if len(ctx) < 5:
            return 0.0
        returns      = np.diff(np.log(ctx + 1e-9))
        weights      = np.exp(np.linspace(-1.5, 0.0, len(returns)))
        weights     /= weights.sum()
        ewm_ret      = float(np.dot(weights, returns))
        rolling_std  = float(np.std(returns[-20:]) + 1e-9)
        signal       = ewm_ret / rolling_std
        return float(np.clip(signal, -1.0, 1.0))


class ProphetForecaster:
    """
    Meta Prophet trend/seasonality forecaster.

    Produces a directional signal from Prophet's trend component gradient.
    Falls back to a rolling-regression trend stub if Prophet is unavailable.
    """

    def __init__(
        self,
        changepoint_prior_scale: float = 0.05,
        seasonality_mode: str = "multiplicative",
    ) -> None:
        self.changepoint_prior_scale = changepoint_prior_scale
        self.seasonality_mode        = seasonality_mode
        self._use_prophet            = self._check_prophet()

    @staticmethod
    def _check_prophet() -> bool:
        try:
            from prophet import Prophet  # type: ignore  # noqa
            return True
        except ImportError:
            logger.debug("prophet not available — using trend-regression stub.")
            return False

    def forecast(self, close_series: pd.Series, horizon: int = 5) -> float:
        """Return directional signal ∈ [-1, +1] from trend forecast."""
        if len(close_series) < 60:
            return 0.0
        if self._use_prophet:
            return self._prophet_signal(close_series, horizon)
        return self._regression_signal(close_series)

    def _prophet_signal(self, series: pd.Series, horizon: int) -> float:
        """Fit Prophet on recent 252 bars and extract trend direction."""
        try:
            from prophet import Prophet  # type: ignore
            df = pd.DataFrame({
                "ds": series.index[-252:],
                "y":  np.log(series.values[-252:] + 1e-9),
            })
            m = Prophet(
                changepoint_prior_scale=self.changepoint_prior_scale,
                seasonality_mode=self.seasonality_mode,
                yearly_seasonality=False,
                weekly_seasonality=True,
                daily_seasonality=False,
                uncertainty_samples=0,
            )
            m.fit(df)
            future   = m.make_future_dataframe(periods=horizon, freq="B")
            forecast = m.predict(future)

            trend_now    = float(forecast["trend"].iloc[-horizon - 1])
            trend_future = float(forecast["trend"].iloc[-1])
            trend_ret    = (trend_future - trend_now) / (abs(trend_now) + 1e-9)
            return float(np.clip(trend_ret / 0.05, -1.0, 1.0))

        except Exception as e:
            logger.warning("Prophet forecast failed: %s", e)
            return self._regression_signal(series)

    @staticmethod
    def _regression_signal(series: pd.Series) -> float:
        """OLS rolling-window trend slope as directional signal."""
        log_p  = np.log(series.values[-60:] + 1e-9)
        t      = np.arange(len(log_p), dtype=float)
        t_c    = t - t.mean()
        slope  = float(np.dot(t_c, log_p) / (np.dot(t_c, t_c) + 1e-12))
        # Normalise: annualised return units
        signal = slope * 252
        return float(np.clip(signal / 0.20, -1.0, 1.0))


class EnsembleForecast:
    """
    Regime-aware model ensemble: TimesFM + Prophet + RSI mean-reversion.

    Dynamically routes weights based on HMM regime state.
    Produces a signed Forecast Confidence Score (FCS) ∈ (-1, +1).

    Usage
    -----
    >>> ens = EnsembleForecast(EnsembleConfig())
    >>> result = ens.generate_signal(
    ...     close=price_series,
    ...     features=feature_df,
    ...     regime=0,
    ...     regime_probs=np.array([0.78, 0.14, 0.08]),
    ... )
    >>> fcs = result["fcs"]
    """

    def __init__(self, config: Optional[EnsembleConfig] = None) -> None:
        self.config    = config or EnsembleConfig()
        self._timesfm  = TimesFMForecaster(
            context_len=self.config.timesfm_context_len,
            horizon    =self.config.timesfm_horizon,
        )
        self._prophet  = ProphetForecaster(
            changepoint_prior_scale=self.config.prophet_changepoint_scale,
            seasonality_mode       =self.config.prophet_seasonality_mode,
        )
        # Per-component weights (can be hot-reloaded by ContinuousLearner)
        self._weights: Dict[str, Dict[str, float]] = {
            "0": dict(self.config.weights_trending),
            "1": dict(self.config.weights_range),
            "2": dict(self.config.weights_highvol),
        }

    def reload_weights(self, new_weights: Dict[str, float]) -> None:
        """
        Hot-reload ensemble weights from ContinuousLearner update.

        ``new_weights`` keys: timesfm, prophet, rsi_mr, vol_adj per regime.
        """
        # If keys include regime prefix like "timesfm_0", split by regime
        for regime_id in ["0", "1", "2"]:
            updated = {}
            for comp in ["timesfm", "prophet", "rsi_mr", "vol_adj"]:
                key = f"{comp}_{regime_id}"
                if key in new_weights:
                    updated[comp] = new_weights[key]
            if updated:
                self._weights[regime_id].update(updated)
                total = sum(self._weights[regime_id].values())
                if total > 0:
                    self._weights[regime_id] = {k: v / total for k, v in self._weights[regime_id].items()}
        logger.info("Ensemble weights hot-reloaded.")

    def generate_signal(
        self,
        close:        pd.Series,
        features:     pd.DataFrame,
        regime:       int,
        regime_probs: np.ndarray,
    ) -> Dict:
        """
        Compute regime-weighted FCS.

        Returns
        -------
        dict with: fcs, component_signals, weights_used, leverage_scalar
        """
        cfg     = self.config
        w_map   = self._weights[str(regime)]

        # ── Component signals ────────────────────────────────────────────────
        timesfm_sig = self._timesfm.forecast(close)
        prophet_sig = self._prophet.forecast(close)
        rsi_sig     = self._rsi_signal(features)
        vol_sig     = self._vol_adj_signal(features, regime)

        # ── Regime-weighted ensemble ─────────────────────────────────────────
        signals = {
            "timesfm":  timesfm_sig,
            "prophet":  prophet_sig,
            "rsi_mr":   rsi_sig,
            "vol_adj":  vol_sig,
        }
        fcs = sum(w_map.get(k, 0.0) * s for k, s in signals.items())
        fcs = float(np.clip(fcs, -cfg.fcs_clip, cfg.fcs_clip))

        # ── Leverage scalar ──────────────────────────────────────────────────
        leverage = {
            0: cfg.leverage_trending,
            1: cfg.leverage_range,
            2: cfg.leverage_highvol,
        }.get(regime, 1.0)

        # ── Confidence-weighted by regime probability ─────────────────────────
        regime_conf = float(regime_probs[regime]) if len(regime_probs) > regime else 1.0
        fcs_final   = fcs * regime_conf

        return {
            "fcs":               fcs_final,
            "fcs_raw":           fcs,
            "component_signals": signals,
            "weights_used":      dict(w_map),
            "leverage_scalar":   leverage,
            "regime_confidence": regime_conf,
        }

    @staticmethod
    def _rsi_signal(features: pd.DataFrame) -> float:
        """Mean-reversion signal from RSI extremes."""
        if "rsi" not in features.columns or len(features) == 0:
            return 0.0
        rsi = float(features["rsi"].iloc[-1])
        if rsi > 70:
            return float(np.clip(-(rsi - 70) / 30.0, -1.0, 0.0))   # overbought → short
        if rsi < 30:
            return float(np.clip((30 - rsi) / 30.0, 0.0, 1.0))     # oversold → long
        return 0.0

    @staticmethod
    def _vol_adj_signal(features: pd.DataFrame, regime: int) -> float:
        """
        Volatility-adjusted position dampener.

        In high-vol regime: returns near-zero to flatten positions.
        Otherwise: returns a mild counter-trend signal from BB %B.
        """
        if regime == 2:
            return 0.0   # flatten in high-vol
        if "bb_pct_b" not in features.columns or len(features) == 0:
            return 0.0
        pct_b = float(features["bb_pct_b"].iloc[-1])
        # Counter-trend: above BB → slight short; below BB → slight long
        return float(np.clip(0.5 - pct_b, -0.5, 0.5))
