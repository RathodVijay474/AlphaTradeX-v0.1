"""
alpha/regime_detection.py
==========================
HMM Regime Classifier — 3-State Market Regime Detection.

States
------
  0 = Trending   : directional momentum, lower volatility
  1 = Range-Bound: mean reversion, narrow ATR bands
  2 = High-Vol   : elevated volatility, crisis/tail-risk regime

Model
-----
  GaussianHMM (hmmlearn) trained on:
    [log_return, realised_vol, rsi_norm, atr_norm, fracdiff_close]

  Transition matrix A and emission parameters μ, Σ are estimated via Baum-Welch.
  Decoding: Viterbi algorithm for MAP state sequence.
  Probability: forward algorithm for P(state_t | observations_1:t).
"""
from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FEATURE_COLS = ["log_return", "realised_vol", "rsi", "atr_norm", "fracdiff_close"]


@dataclass(frozen=True)
class RegimeClassifierConfig:
    n_states:         int   = 3
    n_iter:           int   = 200
    covariance_type:  str   = "full"
    n_init:           int   = 5       # multiple restarts for global optimum
    tol:              float = 1e-4
    random_state:     int   = 42
    min_train_bars:   int   = 252


def regime_summary(labels: np.ndarray) -> Dict:
    """Compute basic summary statistics of a regime label sequence."""
    unique, counts = np.unique(labels, return_counts=True)
    total = len(labels)
    return {
        int(u): {
            "count":  int(c),
            "pct":    round(float(c) / total * 100, 1),
            "label":  {0: "Trending", 1: "Range-Bound", 2: "High-Vol"}.get(int(u), "Unknown"),
        }
        for u, c in zip(unique, counts)
    }


class RegimeClassifier:
    """
    Hidden Markov Model market regime classifier.

    Usage
    -----
    >>> clf = RegimeClassifier(RegimeClassifierConfig())
    >>> clf.fit(features_df)
    >>> labels, probs = clf.predict(features_df)
    >>> regime_t, prob_t = clf.predict_bar(features_df.iloc[-1])
    """

    def __init__(self, config: Optional[RegimeClassifierConfig] = None) -> None:
        self.config  = config or RegimeClassifierConfig()
        self._model  = None
        self._fitted = False
        self._label_map: Dict[int, int] = {}   # HMM state → semantic regime

    def fit(self, features: pd.DataFrame) -> "RegimeClassifier":
        """
        Fit the HMM on a feature DataFrame.

        Automatically resolves the state label permutation so that:
          state with lowest mean return      → label 1 (Range/negative)
          state with highest realised vol    → label 2 (HighVol)
          remaining state                    → label 0 (Trending)
        """
        try:
            from hmmlearn.hmm import GaussianHMM
        except ImportError:
            logger.warning(
                "hmmlearn not installed — using fallback volatility-regime classifier."
            )
            self._fit_fallback(features)
            return self

        X = self._select_features(features)
        if len(X) < self.config.min_train_bars:
            logger.warning("Insufficient bars for HMM fit: %d < %d", len(X), self.config.min_train_bars)
            self._fit_fallback(features)
            return self

        best_score, best_model = -np.inf, None
        for seed in range(self.config.n_init):
            try:
                model = GaussianHMM(
                    n_components     = self.config.n_states,
                    covariance_type  = self.config.covariance_type,
                    n_iter           = self.config.n_iter,
                    tol              = self.config.tol,
                    random_state     = self.config.random_state + seed,
                )
                model.fit(X)
                score = model.score(X)
                if score > best_score:
                    best_score = score
                    best_model = model
            except Exception as e:
                logger.debug("HMM init %d failed: %s", seed, e)

        if best_model is None:
            self._fit_fallback(features)
            return self

        self._model   = best_model
        self._fitted  = True
        self._build_label_map(X)

        labels, _ = self.predict(features)
        summary   = regime_summary(labels)
        logger.info(
            "HMM fit complete: loglik=%.2f | %s",
            best_score,
            {v["label"]: f'{v["pct"]}%' for v in summary.values()},
        )
        return self

    def predict(self, features: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Viterbi decoding for full sequence.

        Returns
        -------
        labels : np.ndarray int, shape (T,)
            Semantic regime label (0/1/2) per bar.
        probs : np.ndarray float, shape (T, n_states)
            P(state | observations) per bar.
        """
        if not self._fitted:
            raise RuntimeError("RegimeClassifier must be fitted before predict().")

        X = self._select_features(features)

        if self._model is None:
            # Fallback
            labels = self._fallback_predict(features)
            probs  = np.zeros((len(labels), 3))
            for i, l in enumerate(labels):
                probs[i, l] = 1.0
            return labels, probs

        raw_labels = self._model.predict(X)
        probs_raw  = self._model.predict_proba(X)

        labels = np.array([self._label_map.get(int(l), l) for l in raw_labels])

        # Re-order probability columns to match semantic labels
        probs = np.zeros_like(probs_raw)
        for raw_state, sem_label in self._label_map.items():
            probs[:, sem_label] += probs_raw[:, raw_state]

        return labels, probs

    def predict_bar(self, feature_row: pd.Series) -> Tuple[int, np.ndarray]:
        """
        Single-bar online prediction.

        Returns (regime_label, prob_array[3])
        """
        feat_df = feature_row.to_frame().T
        labels, probs = self.predict(feat_df)
        return int(labels[0]), probs[0]

    def save(self, path: Path) -> None:
        """Serialise model to pickle."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"model": self._model, "label_map": self._label_map,
                         "fitted": self._fitted}, f)
        logger.info("RegimeClassifier saved → %s", path)

    @classmethod
    def load(cls, path: Path) -> "RegimeClassifier":
        """Load from pickle."""
        with open(path, "rb") as f:
            state = pickle.load(f)
        obj           = cls()
        obj._model    = state["model"]
        obj._label_map= state["label_map"]
        obj._fitted   = state["fitted"]
        logger.info("RegimeClassifier loaded from %s", path)
        return obj

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _select_features(self, df: pd.DataFrame) -> np.ndarray:
        """Select and impute the HMM feature columns."""
        available = [c for c in FEATURE_COLS if c in df.columns]
        if not available:
            # Fallback: use whatever numeric columns exist
            available = list(df.select_dtypes(include=[np.number]).columns[:5])
        X = df[available].copy().ffill().bfill().fillna(0.0).values.astype(np.float64)
        return X

    def _build_label_map(self, X: np.ndarray) -> None:
        """
        Map raw HMM state indices to semantic regime labels.

        Heuristic:
          - State with max mean absolute return std → label 2 (HighVol)
          - State with max mean return magnitude     → label 0 (Trending)
          - Remaining state                          → label 1 (Range-Bound)
        """
        means = self._model.means_           # shape (n_states, n_features)
        covs  = self._model.covars_          # shape (n_states, n_features, n_features)

        # Feature 0 = log_return, feature 1 = realised_vol (when available)
        return_means  = np.abs(means[:, 0]) if means.shape[1] > 0 else np.zeros(3)
        vol_means     = means[:, 1] if means.shape[1] > 1 else np.zeros(3)

        n              = self._model.n_components
        remaining      = list(range(n))
        self._label_map = {}

        # Assign label 2 (HighVol) = highest vol state
        hv_state       = int(np.argmax(vol_means[remaining]))
        self._label_map[remaining[hv_state]] = 2
        remaining.pop(hv_state)

        if len(remaining) >= 2:
            # Assign label 0 (Trending) = highest |return| among remainder
            trend_state         = int(np.argmax(return_means[[r for r in remaining]]))
            trend_raw           = remaining[trend_state]
            self._label_map[trend_raw] = 0
            remaining.remove(trend_raw)

        for r in remaining:
            self._label_map[r] = 1    # Range-Bound

    def _fit_fallback(self, features: pd.DataFrame) -> None:
        """Volatility-quantile fallback when hmmlearn is not available."""
        self._fallback_features = features
        self._fitted = True
        self._model  = None
        logger.info("Using fallback volatility-regime classifier (hmmlearn not available).")

    def _fallback_predict(self, features: pd.DataFrame) -> np.ndarray:
        """Simple vol-quantile regime labelling."""
        if "realised_vol" in features.columns:
            vol = features["realised_vol"].ffill().fillna(0.0)
        elif "atr_norm" in features.columns:
            vol = features["atr_norm"].ffill().fillna(0.0)
        else:
            return np.zeros(len(features), dtype=int)

        q33, q66 = vol.quantile(0.33), vol.quantile(0.66)
        labels = np.where(vol > q66, 2, np.where(vol < q33, 0, 1))
        return labels.astype(int)
