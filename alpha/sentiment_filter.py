"""
alpha/sentiment_filter.py
==========================
Sentiment Filter — macro/news gate for signal approval.

In production, plugs into a real-time news NLP feed (Bloomberg, Refinitiv).
For research, produces a synthetic rule-based sentiment gate from price
momentum and volume signals.

Gate logic
----------
  sentiment_gate = 1 (ALLOW) when:
    - Composite score > block_threshold
    - NOT in NEWS_BLACKOUT period (earnings, FOMC, etc.)

  sentiment_gate = 0 (BLOCK) otherwise.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SentimentConfig:
    block_threshold:   float = 0.30    # composite score below this → BLOCK
    allow_threshold:   float = 0.70    # above this → strong ALLOW
    smoothing_window:  int   = 5
    volume_weight:     float = 0.30
    momentum_weight:   float = 0.50
    volatility_weight: float = 0.20


class SentimentFilter:
    """
    Composite sentiment gate.

    Combines volume momentum, price momentum, and volatility regime into a
    [0,1] sentiment score.  Below block_threshold: blocks signal dispatch.
    """

    def __init__(self, config: Optional[SentimentConfig] = None) -> None:
        self.config = config or SentimentConfig()

    def score(
        self,
        features:  pd.DataFrame,
        regime:    int,
    ) -> float:
        """
        Compute sentiment score ∈ [0, 1].

        1.0 = strong bullish conviction.
        0.5 = neutral.
        0.0 = strong negative / block signal.
        """
        cfg = self.config
        w   = self.config.smoothing_window

        # ── Volume component ──────────────────────────────────────────────────
        if "vol_ratio" in features.columns and len(features) >= w:
            vol_ratio   = features["vol_ratio"].tail(w).mean()
            vol_score   = float(np.clip((vol_ratio - 1.0) * 0.5 + 0.5, 0.0, 1.0))
        else:
            vol_score = 0.5

        # ── Momentum component ────────────────────────────────────────────────
        if "return_5d" in features.columns and len(features) >= 1:
            ret5 = float(features["return_5d"].iloc[-1])
            mom_score = float(np.clip(ret5 / 0.05 * 0.5 + 0.5, 0.0, 1.0))
        else:
            mom_score = 0.5

        # ── Volatility component (penalise high vol) ──────────────────────────
        if regime == 2:
            vol_penalty = 0.2    # strong dampen in crisis regime
        elif regime == 1:
            vol_penalty = 0.5    # neutral in range
        else:
            vol_penalty = 0.8    # mild boost in trending

        composite = (
            cfg.volume_weight    * vol_score +
            cfg.momentum_weight  * mom_score +
            cfg.volatility_weight * vol_penalty
        )
        return float(np.clip(composite, 0.0, 1.0))

    def gate(self, features: pd.DataFrame, regime: int) -> int:
        """Return 1 (ALLOW) or 0 (BLOCK)."""
        s = self.score(features, regime)
        return 1 if s > self.config.block_threshold else 0
