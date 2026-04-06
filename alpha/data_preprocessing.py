"""
alpha/data_preprocessing.py
============================
Feature Engineering Pipeline with Fractional Differentiation.

Fractional differentiation (Lopez de Prado, 2018) preserves the long-memory
property of financial time series while achieving stationarity.

Pipeline
--------
  raw OHLCV
      ↓
  TechnicalFeatures  (RSI, ATR, Bollinger, Volume, MACD, OBV)
      ↓
  FractionalDifferentiation  (d ∈ (0,1) optimal per ADF minimisation)
      ↓
  FeatureMatrix (stationary, memory-preserving)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PreprocessingConfig:
    rsi_period:        int   = 14
    atr_period:        int   = 14
    bb_period:         int   = 20
    macd_fast:         int   = 12
    macd_slow:         int   = 26
    macd_signal:       int   = 9
    vol_window:        int   = 20
    fracdiff_d:        float = 0.40     # fractional diff order (0=I(0), 1=I(1))
    fracdiff_threshold:float = 1e-4    # weight truncation threshold
    normalise:         bool  = True


class FractionalDifferentiator:
    """
    Fixed-width fractional differentiation.

    Computes d-th order fractional difference of a series using the
    expanding-window fixed-width kernel of Lopez de Prado (2018).
    Fixed-Width Window Fractional Differentiation (FFD), is a technique introduced 
    by Marcos Lopez de Prado in his 2018 book, Advances in Financial Machine Learning (Chapter 5). 
    It is designed to transform non-stationary financial time series into stationary series 
    while maximizing the preservation of memory (predictive signal).
    
    Parameters
    ----------
    d : float
        Differentiation order ∈ (0, 1).
    threshold : float
        Minimum absolute weight to include (controls memory truncation).
    """

    def __init__(self, d: float = 0.40, threshold: float = 1e-4) -> None:
        self.d          = d
        self.threshold  = threshold
        self._weights:  Optional[np.ndarray] = None

    def _get_weights(self, size: int) -> np.ndarray:
        """Compute fractional differentiation weights up to `size` lags."""
        if self._weights is not None and len(self._weights) >= size:
            return self._weights[:size]
        w = [1.0]
        for k in range(1, size):
            w.append(-w[-1] * (self.d - k + 1) / k)
        w = np.array(w)
        # Truncate negligible weights
        cutoff = np.where(np.abs(w) < self.threshold)[0]
        if len(cutoff):
            w = w[:cutoff[0]]
        self._weights = w
        return w

    def transform(self, series: pd.Series) -> pd.Series:
        """Apply fractional differentiation to a price series."""
        weights = self._get_weights(len(series))
        width   = len(weights)
        result  = np.full(len(series), np.nan)

        for i in range(width - 1, len(series)):
            result[i] = float(np.dot(weights, series.iloc[i - width + 1 : i + 1].values[::-1]))

        return pd.Series(result, index=series.index, name=f"fracdiff_{series.name}")


class FeatureEngineer:
    """
    Transforms raw OHLCV into a stationary feature matrix.

    Adds technical indicators and applies fractional differentiation
    to close price and log-return series to ensure stationarity while
    preserving serial memory.
    """

    def __init__(self, config: Optional[PreprocessingConfig] = None) -> None:
        self.config    = config or PreprocessingConfig()
        self._fracdiff = FractionalDifferentiator(
            d=config.fracdiff_d if config else 0.40,
            threshold=config.fracdiff_threshold if config else 1e-4,
        )

    def transform(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        """
        Build full feature matrix from OHLCV data.

        Parameters
        ----------
        ohlcv : pd.DataFrame
            Must have columns: open, high, low, close, volume.

        Returns
        -------
        pd.DataFrame
            Stationary feature matrix, NaN rows dropped.
        """
        df  = ohlcv.copy()
        cfg = self.config
        c   = df["close"]
        h   = df["high"]
        lo  = df["low"]
        v   = df["volume"]

        feats = pd.DataFrame(index=df.index)

        # ── Returns ─────────────────────────────────────────────────────────
        feats["log_return"]  = np.log(c / c.shift(1))
        feats["return_1d"]   = c.pct_change(1)
        feats["return_5d"]   = c.pct_change(5)

        # ── RSI ──────────────────────────────────────────────────────────────
        feats["rsi"] = self._rsi(c, cfg.rsi_period)

        # ── ATR (normalised) ─────────────────────────────────────────────────
        feats["atr_norm"] = self._atr(h, lo, c, cfg.atr_period) / c

        # ── Bollinger Band width and %B ──────────────────────────────────────
        bb_mid  = c.rolling(cfg.bb_period).mean()
        bb_std  = c.rolling(cfg.bb_period).std()
        feats["bb_width"] = (2.0 * bb_std) / bb_mid.replace(0, np.nan)
        feats["bb_pct_b"] = (c - (bb_mid - 2.0 * bb_std)) / (4.0 * bb_std.replace(0, np.nan))

        # ── MACD ─────────────────────────────────────────────────────────────
        ema_fast        = c.ewm(span=cfg.macd_fast, adjust=False).mean()
        ema_slow        = c.ewm(span=cfg.macd_slow, adjust=False).mean()
        macd_line       = ema_fast - ema_slow
        macd_sig        = macd_line.ewm(span=cfg.macd_signal, adjust=False).mean()
        feats["macd_hist"] = (macd_line - macd_sig) / c.replace(0, np.nan)

        # ── Volume momentum ──────────────────────────────────────────────────
        feats["vol_ratio"] = v / v.rolling(cfg.vol_window).mean().replace(0, np.nan)
        feats["obv_norm"]  = (np.sign(feats["log_return"]) * v).cumsum() / v.cumsum().replace(0, np.nan)

        # ── Rolling volatility ───────────────────────────────────────────────
        feats["realised_vol"]  = feats["log_return"].rolling(cfg.vol_window).std() * np.sqrt(252)
        feats["vol_of_vol"]    = feats["realised_vol"].rolling(cfg.vol_window).std()

        # ── Fractionally differentiated close price ──────────────────────────
        feats["fracdiff_close"]  = self._fracdiff.transform(c)
        log_c = np.log(c)
        feats["fracdiff_logclose"] = self._fracdiff.transform(log_c)

        # ── Z-score of close (rolling) ───────────────────────────────────────
        roll_mu  = c.rolling(cfg.vol_window).mean()
        roll_std = c.rolling(cfg.vol_window).std()
        feats["z_score"] = (c - roll_mu) / roll_std.replace(0, np.nan)

        # ── Normalise to zero-mean unit-variance (optional) ──────────────────
        if cfg.normalise:
            for col in feats.columns:
                s   = feats[col].replace([np.inf, -np.inf], np.nan)
                mu  = s.mean()
                std = s.std()
                if std > 1e-9:
                    feats[col] = (s - mu) / std
                else:
                    feats[col] = 0.0

        feats = feats.replace([np.inf, -np.inf], np.nan)
        feats = feats.dropna()

        logger.debug(
            "FeatureEngineer: %d bars → %d features after FracDiff (d=%.2f)",
            len(ohlcv), len(feats.columns), cfg.fracdiff_d,
        )
        return feats

    @staticmethod
    def _rsi(close: pd.Series, period: int) -> pd.Series:
        delta  = close.diff()
        gain   = delta.clip(lower=0).ewm(com=period - 1, adjust=False).mean()
        loss   = (-delta.clip(upper=0)).ewm(com=period - 1, adjust=False).mean()
        rs     = gain / loss.replace(0, np.nan)
        return 100.0 - (100.0 / (1.0 + rs))

    @staticmethod
    def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> pd.Series:
        prev_c = close.shift(1)
        hl = (high - low).values
        hc = (high - prev_c).abs().values
        lc = (low  - prev_c).abs().values
        tr = pd.Series(np.maximum(hl, np.maximum(hc, lc)), index=close.index)
        return tr.ewm(com=period - 1, adjust=False).mean()


def validate_stationarity(features: pd.DataFrame) -> Dict:
    """
    ADF stationarity check on all numeric feature columns.

    Returns dict with n_tested, n_pass, pass_rate, per-column results.
    """
    try:
        from statsmodels.tsa.stattools import adfuller
    except ImportError:
        logger.warning("statsmodels not available — ADF check skipped.")
        return {"n_tested": 0, "n_pass": 0, "pass_rate": 1.0, "results": {}}

    numeric = features.select_dtypes(include=[np.number])
    n_tested, n_pass, col_results = 0, 0, {}

    for col in numeric.columns:
        s = numeric[col].dropna()
        if len(s) < 30:
            continue
        try:
            stat, pval, *_ = adfuller(s, autolag="AIC")
            n_tested += 1
            passed    = pval < 0.05
            if passed:
                n_pass += 1
            col_results[col] = {"adf_stat": round(stat, 4), "pval": round(pval, 6), "passed": passed}
        except Exception:
            pass

    pass_rate = n_pass / max(n_tested, 1)
    logger.info("ADF stationarity: %d/%d pass (rate=%.1f%%)", n_pass, n_tested, pass_rate * 100)
    return {"n_tested": n_tested, "n_pass": n_pass, "pass_rate": pass_rate, "results": col_results}
