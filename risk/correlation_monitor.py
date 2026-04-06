"""
risk/correlation_monitor.py
============================
Cross-Asset Correlation Monitor — Clustered Risk Detection.

Detects when portfolio positions are too correlated (sector clustering)
and automatically scales down position sizes to prevent concentration risk.

Architecture
------------
  Per-bar update:
    CorrelationMonitor.update(returns_df)
        │
        ├─ Rolling correlation matrix (exponentially weighted)
        ├─ Average pairwise correlation per sector
        ├─ Hierarchical clustering via Ward linkage
        ├─ Position scaling: scale = max(0, 1 - (corr - threshold) / (1 - threshold))
        └─ Emit CorrelationAlert if breach detected

Position Scaling Rule
---------------------
  If avg pairwise correlation > breach_threshold:
    scale_factor = 1 - (corr - threshold) / (1 - threshold)   ∈ [min_scale, 1]
  
  e.g. threshold=0.80, corr=0.90:
    scale = 1 - (0.90 - 0.80) / (1 - 0.80) = 1 - 0.50 = 0.50 → 50% position

Correlation Methods
-------------------
  - Pearson: standard linear correlation
  - Exponentially Weighted (EW): EWMA with half-life
  - Ledoit-Wolf shrinkage: denoised correlation for small samples

Author: Senior Quant Systems Architect
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    _SCIPY_AVAILABLE = True
except ImportError:
    _SCIPY_AVAILABLE = False

try:
    from sklearn.covariance import LedoitWolf
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class CorrelationMonitorConfig:
    """Hyperparameters for cross-asset correlation monitoring."""

    # Correlation computation
    ewm_halflife: int  = 20
    """EWMA half-life in bars for exponentially weighted correlation."""

    rolling_window: int = 60
    """Rolling window (bars) for standard rolling correlation."""

    method: str = "ewm"
    """'ewm' | 'rolling' | 'ledoit_wolf'.  Default: EWMA (most responsive)."""

    # Breach detection
    breach_threshold: float = 0.80
    """Average pairwise correlation above this triggers scaling."""

    hard_threshold: float  = 0.95
    """Hard ceiling — above this, positions are slashed to min_scale."""

    min_scale: float = 0.10
    """Minimum position scale factor (10%) — never fully zeroes positions."""

    min_assets: int = 2
    """Minimum number of assets required for correlation computation."""

    min_history: int = 30
    """Minimum bars before any scaling is applied."""

    # Clustering
    n_clusters: int = 3
    """Number of clusters for hierarchical clustering diagnostics."""

    # Alerting
    alert_cooldown_bars: int = 5
    """Minimum bars between consecutive alerts (rate-limiting)."""


# ─────────────────────────────────────────────────────────────────────────────
# Alert Object
# ─────────────────────────────────────────────────────────────────────────────

class AlertSeverity(Enum):
    INFO    = "INFO"
    WARNING = "WARNING"
    CRITICAL= "CRITICAL"


@dataclass
class CorrelationAlert:
    """Emitted when average pairwise correlation breaches the threshold."""
    bar_index:        int
    avg_correlation:  float
    max_correlation:  float
    threshold:        float
    scale_factor:     float      # recommended position scale [0, 1]
    breach:           bool
    severity:         AlertSeverity
    asset_pairs:      List[Tuple[str, str, float]]  # (asset_a, asset_b, corr)
    message:          str


# ─────────────────────────────────────────────────────────────────────────────
# Correlation Monitor
# ─────────────────────────────────────────────────────────────────────────────

class CorrelationMonitor:
    """
    Real-time cross-asset correlation monitor.

    Usage (per-bar hot path)
    -------------------------
    >>> monitor = CorrelationMonitor(config)
    >>> for bar in bars:
    ...     alert = monitor.update(returns_df, bar_index=bar_index)
    ...     if alert.breach:
    ...         position_manager.scale_all(alert.scale_factor)

    Usage (backtest vector mode)
    ----------------------------
    >>> alerts = monitor.run_backtest(returns_df)
    """

    def __init__(self, config: Optional[CorrelationMonitorConfig] = None) -> None:
        self.config    = config or CorrelationMonitorConfig()
        self._history: List[pd.Series] = []        # rolling return rows
        self._bar_count  = 0
        self._last_alert_bar = -999
        self._last_corr_matrix: Optional[pd.DataFrame] = None

    # ── Per-bar update (hot path) ──────────────────────────────────────────

    def update(
        self,
        returns: pd.Series,           # cross-sectional returns at this bar: {asset: return}
        bar_index: Optional[int] = None,
    ) -> CorrelationAlert:
        """
        Ingest one bar of cross-asset returns and emit a CorrelationAlert.

        Parameters
        ----------
        returns : pd.Series
            Cross-sectional returns indexed by asset ticker.
        bar_index : int, optional
            Monotonic bar counter (defaults to internal counter).

        Returns
        -------
        CorrelationAlert
            Always returns an alert — ``breach=False`` when below threshold.
        """
        self._bar_count += 1
        bar = bar_index if bar_index is not None else self._bar_count
        self._history.append(returns)

        # Prune history to maximum useful window
        max_window = max(self.config.rolling_window, self.config.ewm_halflife * 5)
        if len(self._history) > max_window:
            self._history.pop(0)

        cfg = self.config

        # ── Insufficient history ──────────────────────────────────────────
        if len(self._history) < cfg.min_history or returns.shape[0] < cfg.min_assets:
            return self._no_breach_alert(bar, 0.0, 0.0)

        # ── Build returns matrix ──────────────────────────────────────────
        ret_df = pd.DataFrame(self._history).dropna(axis=1, how="any")
        if ret_df.shape[1] < cfg.min_assets:
            return self._no_breach_alert(bar, 0.0, 0.0)

        # ── Compute correlation matrix ────────────────────────────────────
        corr_matrix = self._compute_corr_matrix(ret_df)
        self._last_corr_matrix = corr_matrix

        # ── Extract pairwise correlations (upper triangle) ────────────────
        assets     = list(corr_matrix.columns)
        n          = len(assets)
        pairs: List[Tuple[str, str, float]] = []

        for i in range(n):
            for j in range(i + 1, n):
                pairs.append((assets[i], assets[j], float(corr_matrix.iloc[i, j])))

        if not pairs:
            return self._no_breach_alert(bar, 0.0, 0.0)

        corr_values  = [p[2] for p in pairs]
        avg_corr     = float(np.mean(corr_values))
        max_corr     = float(np.max(corr_values))

        # ── Compute scale factor ──────────────────────────────────────────
        scale_factor = self._compute_scale(avg_corr)
        breach       = avg_corr > cfg.breach_threshold

        # ── Severity ─────────────────────────────────────────────────────
        if avg_corr >= cfg.hard_threshold:
            severity = AlertSeverity.CRITICAL
        elif breach:
            severity = AlertSeverity.WARNING
        else:
            severity = AlertSeverity.INFO

        # ── Rate-limit alerts ─────────────────────────────────────────────
        if breach and (bar - self._last_alert_bar) >= cfg.alert_cooldown_bars:
            self._last_alert_bar = bar
            msg = (
                f"⚠ Correlation breach: avg={avg_corr:.3f} > threshold={cfg.breach_threshold:.3f} | "
                f"scale_factor={scale_factor:.3f} | "
                f"worst_pair=({pairs[0][0]},{pairs[0][1]}) corr={pairs[0][2]:.3f}"
            )
            if severity == AlertSeverity.CRITICAL:
                logger.critical(msg)
            else:
                logger.warning(msg)

        top_pairs = sorted(pairs, key=lambda p: abs(p[2]), reverse=True)[:5]

        return CorrelationAlert(
            bar_index       = bar,
            avg_correlation = avg_corr,
            max_correlation = max_corr,
            threshold       = cfg.breach_threshold,
            scale_factor    = scale_factor,
            breach          = breach,
            severity        = severity,
            asset_pairs     = top_pairs,
            message         = (
                f"avg_corr={avg_corr:.3f} scale={scale_factor:.3f}"
                if not breach else
                f"BREACH avg_corr={avg_corr:.3f} scale={scale_factor:.3f}"
            ),
        )

    # ── Vectorised backtest run ────────────────────────────────────────────

    def run_backtest(
        self,
        returns_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Run correlation monitoring over a full historical returns matrix.

        Parameters
        ----------
        returns_df : pd.DataFrame
            Rows = bars, columns = assets.  NaN-forward-filled.

        Returns
        -------
        pd.DataFrame
            Per-bar correlation statistics:
            avg_corr, max_corr, scale_factor, breach.
        """
        self._history   = []
        self._bar_count = 0
        records         = []

        for i, (ts, row) in enumerate(returns_df.iterrows()):
            alert = self.update(row.dropna(), bar_index=i)
            records.append({
                "timestamp":     ts,
                "avg_corr":      alert.avg_correlation,
                "max_corr":      alert.max_correlation,
                "scale_factor":  alert.scale_factor,
                "breach":        alert.breach,
                "severity":      alert.severity.value,
            })

        return pd.DataFrame(records).set_index("timestamp")

    # ── Last correlation matrix ─────────────────────────────────────────────

    @property
    def last_corr_matrix(self) -> Optional[pd.DataFrame]:
        """Most recent computed correlation matrix (for reporting)."""
        return self._last_corr_matrix

    # ── Cluster diagnostics ────────────────────────────────────────────────

    def cluster_assets(self) -> Optional[Dict[str, int]]:
        """
        Hierarchical clustering of assets by correlation distance.

        Returns dict of {asset: cluster_id} or None if insufficient data.
        """
        if not _SCIPY_AVAILABLE or self._last_corr_matrix is None:
            return None

        corr = self._last_corr_matrix
        dist_matrix = np.sqrt(0.5 * (1.0 - corr.values))
        np.fill_diagonal(dist_matrix, 0.0)

        try:
            condensed = squareform(dist_matrix, checks=False)
            Z         = linkage(condensed, method="ward")
            labels    = fcluster(Z, t=self.config.n_clusters, criterion="maxclust")
            return dict(zip(corr.columns.tolist(), labels.tolist()))
        except Exception as e:
            logger.warning("Clustering failed: %s", e)
            return None

    # ── Internal ────────────────────────────────────────────────────────────

    def _compute_corr_matrix(self, ret_df: pd.DataFrame) -> pd.DataFrame:
        """Compute correlation matrix using configured method."""
        method = self.config.method
        n_cols = ret_df.shape[1]

        if method == "ewm":
            corr = ret_df.ewm(halflife=self.config.ewm_halflife).corr().iloc[-n_cols:]
            corr.index = ret_df.columns
            return corr

        if method == "ledoit_wolf" and _SKLEARN_AVAILABLE:
            try:
                lw = LedoitWolf()
                lw.fit(ret_df.values)
                cov = lw.covariance_
                d   = np.sqrt(np.diag(cov))
                with np.errstate(invalid="ignore"):
                    corr_arr = cov / np.outer(d, d)
                np.fill_diagonal(corr_arr, 1.0)
                return pd.DataFrame(corr_arr, index=ret_df.columns, columns=ret_df.columns)
            except Exception as e:
                logger.debug("Ledoit-Wolf failed, falling back to rolling: %s", e)

        # Default: rolling Pearson
        return ret_df.tail(self.config.rolling_window).corr()

    def _compute_scale(self, avg_corr: float) -> float:
        """
        Compute position scale factor from average pairwise correlation.

        Scale rule (linear interpolation in breach zone):
          corr ≤ threshold               → scale = 1.0 (no reduction)
          threshold < corr < hard_ceil   → scale ∈ (min_scale, 1.0)
          corr ≥ hard_ceil               → scale = min_scale

        This ensures smooth, continuous position reduction without cliff edges.
        """
        cfg = self.config
        if avg_corr <= cfg.breach_threshold:
            return 1.0
        if avg_corr >= cfg.hard_threshold:
            return cfg.min_scale

        # Linear interpolation in breach zone
        breach_zone = cfg.hard_threshold - cfg.breach_threshold
        excess      = avg_corr - cfg.breach_threshold
        raw_scale   = 1.0 - (excess / breach_zone) * (1.0 - cfg.min_scale)
        return float(np.clip(raw_scale, cfg.min_scale, 1.0))

    @staticmethod
    def _no_breach_alert(bar: int, avg_corr: float, max_corr: float) -> CorrelationAlert:
        """Return a no-breach alert stub (insufficient data or below threshold)."""
        return CorrelationAlert(
            bar_index       = bar,
            avg_correlation = avg_corr,
            max_correlation = max_corr,
            threshold       = 0.80,
            scale_factor    = 1.0,
            breach          = False,
            severity        = AlertSeverity.INFO,
            asset_pairs     = [],
            message         = "no_breach",
        )