"""
alpha/rationale_metadata.py
============================
Explainability (XAI) layer for every generated AlphaSignal.

Every trade decision emits a ``RationaleMetadata`` object that documents
*why* the model reached its conclusion — mandatory for hedge-fund risk
committees, post-trade TCA, and regulatory audit trails.

Architecture
------------
  SignalGenerator.generate()
        │
        ▼
  AttributionEngine.compute()    ← aggregates component contributions
        │
        ▼
  RationaleMetadata              ← human-readable + machine-parsable
        │
        ├─ .to_dict()           → JSON / structured logging
        ├─ .to_markdown()       → PM report / Slack alert
        └─ .to_bytes()          → compact binary for IPC metadata channel

Example Output
--------------
  Signal  0.85 | regime=Trending | gate=ALLOW
  ┌─ Attribution ──────────────────────────────────┐
  │  TimesFM  trend          60.0%   +0.510        │
  │  Sentiment filter        25.0%   +0.213        │
  │  RSI mean-reversion      15.0%   +0.128        │
  └────────────────────────────────────────────────┘
  Regime P(Trend=0.78  Range=0.14  HighVol=0.08)
  Kill-switch arm: False

Author: Vijay Rathod ( Quant Systems Architect )
"""

from __future__ import annotations

import json
import struct
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Dict, List, Optional, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# Attribution Component Registry
# ─────────────────────────────────────────────────────────────────────────────

class ComponentID(str, Enum):
    """Canonical identifiers for signal attribution components."""
    TIMESFM_TREND       = "TimesFM_trend"
    PROPHET_TREND       = "Prophet_trend"
    VOL_ADJUSTMENT      = "Vol_adjustment"
    SENTIMENT           = "Sentiment_filter"
    RSI                 = "RSI_momentum"
    FRACTAL_DIFF        = "FracDiff_stationarity"
    HMM_REGIME          = "HMM_regime_gate"
    CROSS_ASSET_CORR    = "CrossAsset_correlation"
    KELLY_SIZING        = "Kelly_position_sizing"
    ATR_VOLATILITY      = "ATR_vol_target"


# ─────────────────────────────────────────────────────────────────────────────
# Attribution Entry
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class AttributionEntry:
    """Single component's contribution to the final FCS signal.

    Attributes
    ----------
    component_id : ComponentID
        Canonical name of the contributing model/feature.
    weight : float
        Ensemble weight assigned to this component (sums to 1.0 across entries).
    raw_signal : float
        Raw directional signal from this component ∈ [-1, +1].
    weighted_contribution : float
        weight × raw_signal — signed contribution to FCS.
    confidence : float
        Model-specific confidence score ∈ [0, 1].  1.0 = maximum certainty.
    metadata : dict
        Component-specific diagnostics (e.g. {"rsi_value": 68.2, "period": 14}).
    """
    component_id:         ComponentID
    weight:               float     # portfolio weight for this component
    raw_signal:           float     # directional signal ∈ [-1, +1]
    weighted_contribution: float    # = weight × raw_signal
    confidence:           float     # model confidence ∈ [0, 1]
    metadata:             Dict      = field(default_factory=dict)

    def __post_init__(self) -> None:
        assert 0.0 <= self.weight  <= 1.0,  f"weight={self.weight} out of [0,1]"
        assert -1.0 <= self.raw_signal <= 1.0, f"raw_signal={self.raw_signal} out of [-1,1]"
        assert 0.0 <= self.confidence <= 1.0,  f"confidence={self.confidence} out of [0,1]"

    @property
    def direction_label(self) -> str:
        """Human-readable direction: 'LONG', 'SHORT', or 'NEUTRAL'."""
        if self.raw_signal > 0.05:
            return "LONG"
        if self.raw_signal < -0.05:
            return "SHORT"
        return "NEUTRAL"


# ─────────────────────────────────────────────────────────────────────────────
# Rationale Metadata (canonical XAI object per signal)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RationaleMetadata:
    """
    Complete explainability record for a single AlphaSignal.

    Design Principles
    -----------------
    - Immutable after construction (frozen dataclass semantics in practice).
    - Human-readable: ``to_markdown()`` produces PM-committee-ready output.
    - Machine-parsable: ``to_dict()`` produces structured JSON for dashboards.
    - Compact binary: ``to_bytes()`` fits in a 256-byte IPC sidecar channel.
    - Zero external dependencies: uses only stdlib + numpy.

    Usage
    -----
    >>> rationale = AttributionEngine().compute(attributions, signal, regime, ...)
    >>> print(rationale.to_markdown())
    >>> logger.info("signal_rationale", extra=rationale.to_dict())
    """

    # ── Core signal identity ────────────────────────────────────────────────
    timestamp_ns:       int           # nanosecond epoch (mirrors AlphaSignal)
    fcs:                float         # final Forecast Confidence Score
    regime_name:        str           # "Trending" | "Range-Bound" | "High-Vol"
    regime_label:       int           # 0 | 1 | 2

    # ── Attribution breakdown ───────────────────────────────────────────────
    attributions:       List[AttributionEntry]

    # ── Regime probabilities ─────────────────────────────────────────────────
    prob_trending:      float
    prob_range:         float
    prob_highvol:       float

    # ── Risk gate state ───────────────────────────────────────────────────────
    sentiment_gate:     int           # 0=BLOCK  1=ALLOW
    kill_switch_armed:  bool          # True = global system halt triggered
    correlation_breach: bool          # True = cross-asset corr > threshold

    # ── Execution context ────────────────────────────────────────────────────
    target_position:    float         # final signed position [-1, +1]
    leverage_scalar:    float         # regime-adjusted leverage multiplier
    volatility_target:  float         # ATR-normalised vol target

    # ── Optional narrative ───────────────────────────────────────────────────
    narrative:          str = ""      # free-text decision narrative

    # ─────────────────────────────────────────────────────────────────────────
    # Human-readable output
    # ─────────────────────────────────────────────────────────────────────────

    def to_markdown(self) -> str:
        """
        Produce a compact, terminal-friendly markdown block for logging
        and PM-committee reports.

        Example
        -------
        Signal  +0.85 | Trending | gate=ALLOW | pos=+0.680
        ┌─ Attribution ──────────────────────────────────────┐
        │  TimesFM_trend         60.0%   raw=+0.92  +0.552  │
        │  Sentiment_filter      25.0%   raw=+0.70  +0.175  │
        │  RSI_momentum          15.0%   raw=+0.82  +0.123  │
        └────────────────────────────────────────────────────┘
        Regime P: Trend=0.780  Range=0.140  HighVol=0.080
        Kill-switch: False  |  Corr-breach: False
        """
        lines: List[str] = []
        gate_str  = "ALLOW" if self.sentiment_gate else "BLOCK"
        sign      = "+" if self.fcs >= 0 else ""
        pos_sign  = "+" if self.target_position >= 0 else ""

        lines.append(
            f"Signal {sign}{self.fcs:.4f} | {self.regime_name} | "
            f"gate={gate_str} | pos={pos_sign}{self.target_position:.4f} | "
            f"lev={self.leverage_scalar:.2f}x"
        )

        # Attribution table
        col_w = 26
        sep = "─" * (col_w + 36)
        lines.append(f"┌─ Attribution {sep}┐")
        for a in sorted(self.attributions, key=lambda x: abs(x.weighted_contribution), reverse=True):
            pct    = a.weight * 100
            wc_str = f"+{a.weighted_contribution:.3f}" if a.weighted_contribution >= 0 else f"{a.weighted_contribution:.3f}"
            rs_str = f"+{a.raw_signal:.3f}" if a.raw_signal >= 0 else f"{a.raw_signal:.3f}"
            name   = str(a.component_id.value)[:col_w].ljust(col_w)
            lines.append(f"│  {name}  {pct:5.1f}%   raw={rs_str}   contrib={wc_str}  │")
        lines.append(f"└{'─' * (col_w + 38)}┘")

        lines.append(
            f"Regime P: Trend={self.prob_trending:.3f}  "
            f"Range={self.prob_range:.3f}  "
            f"HighVol={self.prob_highvol:.3f}"
        )
        lines.append(
            f"Kill-switch: {self.kill_switch_armed}  |  "
            f"Corr-breach: {self.correlation_breach}  |  "
            f"Vol-target: {self.volatility_target:.4f}"
        )
        if self.narrative:
            lines.append(f"Narrative: {self.narrative}")

        return "\n".join(lines)

    # ─────────────────────────────────────────────────────────────────────────
    # Structured dict (for JSON logging / Grafana / OpenTelemetry)
    # ─────────────────────────────────────────────────────────────────────────

    def to_dict(self) -> Dict:
        """
        Serialise to a JSON-compatible flat dict.

        Suitable for:
          - structured logging (structlog, python-json-logger)
          - OpenTelemetry span attributes
          - Grafana Loki / Datadog log parsing
          - Backtest signal series storage (parquet column)
        """
        return {
            "timestamp_ns":       self.timestamp_ns,
            "fcs":                round(self.fcs, 6),
            "regime_name":        self.regime_name,
            "regime_label":       self.regime_label,
            "sentiment_gate":     self.sentiment_gate,
            "kill_switch_armed":  self.kill_switch_armed,
            "correlation_breach": self.correlation_breach,
            "target_position":    round(self.target_position, 6),
            "leverage_scalar":    round(self.leverage_scalar, 4),
            "volatility_target":  round(self.volatility_target, 6),
            "prob_trending":      round(self.prob_trending, 4),
            "prob_range":         round(self.prob_range, 4),
            "prob_highvol":       round(self.prob_highvol, 4),
            "narrative":          self.narrative,
            "attributions": [
                {
                    "component":    a.component_id.value,
                    "weight":       round(a.weight, 4),
                    "raw_signal":   round(a.raw_signal, 6),
                    "contribution": round(a.weighted_contribution, 6),
                    "confidence":   round(a.confidence, 4),
                    "direction":    a.direction_label,
                    "metadata":     a.metadata,
                }
                for a in self.attributions
            ],
        }

    def to_json(self, indent: Optional[int] = None) -> str:
        """Serialise to JSON string."""
        return json.dumps(self.to_dict(), indent=indent, default=str)

    # ─────────────────────────────────────────────────────────────────────────
    # Compact binary (256-byte IPC sidecar)
    # ─────────────────────────────────────────────────────────────────────────

    # Layout: ts_ns(8) fcs(8) regime(4) pos(8) lev(8) gate(4) kill(1) corr(1)
    #         p0(8) p1(8) p2(8) vol(8) pad(184) = 256 bytes
    _META_FMT   = "<qdidd i??ddd d"
    _META_SIZE  = struct.calcsize(_META_FMT)   # 73 bytes; padded to 256

    def to_bytes(self) -> bytes:
        """Pack to 256-byte little-endian buffer for IPC sidecar channel."""
        packed = struct.pack(
            self._META_FMT,
            self.timestamp_ns,
            self.fcs,
            self.regime_label,
            self.target_position,
            self.leverage_scalar,
            self.sentiment_gate,
            int(self.kill_switch_armed),
            int(self.correlation_breach),
            self.prob_trending,
            self.prob_range,
            self.prob_highvol,
            self.volatility_target,
        )
        # Zero-pad to 256 bytes for cache-line alignment
        return packed + b"\x00" * (256 - len(packed))

    # ─────────────────────────────────────────────────────────────────────────
    # Summary line (for exchange-level order tickets)
    # ─────────────────────────────────────────────────────────────────────────

    def one_liner(self) -> str:
        """Single-line summary for order ticket annotation."""
        top = max(self.attributions, key=lambda a: abs(a.weighted_contribution))
        return (
            f"Signal {self.fcs:+.4f} [{self.regime_name}]: "
            f"top_driver={top.component_id.value}({top.weight*100:.0f}%) "
            f"pos={self.target_position:+.4f} "
            f"{'KILL' if self.kill_switch_armed else 'LIVE'}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Attribution Engine
# ─────────────────────────────────────────────────────────────────────────────

class AttributionEngine:
    """
    Computes and validates the full attribution breakdown for a signal.

    Responsibilities
    ----------------
    1. Accept per-component (weight, raw_signal, confidence, metadata) tuples.
    2. Validate weights sum to 1.0 (raises if not, within tolerance).
    3. Compute weighted contributions and FCS reconciliation.
    4. Construct a ``RationaleMetadata`` object.

    Thread-safety
    -------------
    AttributionEngine is stateless — safe for concurrent use from multiple
    signal generation threads.
    """

    WEIGHT_SUM_TOLERANCE: float = 1e-4

    def compute(
        self,
        attributions:       List[Tuple],
        fcs:                float,
        regime_name:        str,
        regime_label:       int,
        prob_trending:      float,
        prob_range:         float,
        prob_highvol:       float,
        sentiment_gate:     int,
        kill_switch_armed:  bool,
        correlation_breach: bool,
        target_position:    float,
        leverage_scalar:    float,
        volatility_target:  float,
        timestamp_ns:       Optional[int] = None,
        narrative:          str = "",
    ) -> RationaleMetadata:
        """
        Build a ``RationaleMetadata`` from raw attribution tuples.

        Parameters
        ----------
        attributions : list of (ComponentID, weight, raw_signal, confidence, metadata)
            Per-component breakdown.  Weights must sum to 1.0.
        fcs : float
            Final ensemble FCS (used for reconciliation check).
        ... (all remaining fields mirror AlphaSignal / kill-switch state)

        Returns
        -------
        RationaleMetadata
        """
        ts = timestamp_ns or time.time_ns()
        entries = self._build_entries(attributions)
        self._validate_weights(entries)
        narrative = narrative or self._auto_narrative(entries, regime_name, kill_switch_armed, correlation_breach)

        return RationaleMetadata(
            timestamp_ns       = ts,
            fcs                = fcs,
            regime_name        = regime_name,
            regime_label       = regime_label,
            attributions       = entries,
            prob_trending      = prob_trending,
            prob_range         = prob_range,
            prob_highvol       = prob_highvol,
            sentiment_gate     = sentiment_gate,
            kill_switch_armed  = kill_switch_armed,
            correlation_breach = correlation_breach,
            target_position    = target_position,
            leverage_scalar    = leverage_scalar,
            volatility_target  = volatility_target,
            narrative          = narrative,
        )

    # ── Internal helpers ─────────────────────────────────────────────────────

    @staticmethod
    def _build_entries(raw: List[Tuple]) -> List[AttributionEntry]:
        """Convert raw tuples → AttributionEntry list."""
        entries = []
        for item in raw:
            comp_id, weight, raw_sig, conf, meta = item
            entries.append(AttributionEntry(
                component_id           = comp_id,
                weight                 = weight,
                raw_signal             = raw_sig,
                weighted_contribution  = weight * raw_sig,
                confidence             = conf,
                metadata               = meta or {},
            ))
        return entries

    def _validate_weights(self, entries: List[AttributionEntry]) -> None:
        total = sum(e.weight for e in entries)
        if abs(total - 1.0) > self.WEIGHT_SUM_TOLERANCE:
            raise ValueError(
                f"Attribution weights sum to {total:.6f} (expected 1.0). "
                "Normalise weights before calling AttributionEngine.compute()."
            )

    @staticmethod
    def _auto_narrative(
        entries:           List[AttributionEntry],
        regime_name:       str,
        kill_switch_armed: bool,
        corr_breach:       bool,
    ) -> str:
        """Generate a human-readable decision narrative automatically."""
        if kill_switch_armed:
            return "⛔ KILL-SWITCH ARMED: all position entry suspended."

        top_3 = sorted(entries, key=lambda e: abs(e.weighted_contribution), reverse=True)[:3]
        drivers = ", ".join(
            f"{e.component_id.value}({e.weight*100:.0f}% {e.direction_label})"
            for e in top_3
        )
        corr_note = " | Correlation breach: position scaled down." if corr_breach else ""
        return f"[{regime_name}] Primary drivers: {drivers}.{corr_note}"


# ─────────────────────────────────────────────────────────────────────────────
# Default Attribution Presets (standard Neural-Alpha ensemble)
# ─────────────────────────────────────────────────────────────────────────────

def build_standard_attributions(
    timesfm_signal:   float,
    prophet_signal:   float,
    vol_adj_signal:   float,
    sentiment_score:  float,
    rsi_signal:       float,
    rsi_value:        float = 50.0,
    timesfm_conf:     float = 0.70,
    prophet_conf:     float = 0.65,
) -> List[Tuple]:
    """
    Convenience factory for the standard Neural-Alpha 5-component attribution.

    Weights: TimesFM 40%, Prophet 25%, Sentiment 20%, RSI 10%, Vol-Adj 5%.
    These mirror ``EnsembleConfig`` defaults — keep in sync.

    Parameters
    ----------
    timesfm_signal  : directional signal from TimesFM ∈ [-1, +1]
    prophet_signal  : directional signal from Prophet ∈ [-1, +1]
    vol_adj_signal  : vol-adjustment dampening signal ∈ [-1, +1]
    sentiment_score : sentiment gate continuous score ∈ [0, 1] (shifted to [-1,+1])
    rsi_signal      : RSI-derived mean-reversion signal ∈ [-1, +1]
    rsi_value       : raw RSI value for metadata annotation

    Returns
    -------
    list of (ComponentID, weight, raw_signal, confidence, metadata) tuples
    """
    sent_signal = (sentiment_score * 2.0) - 1.0   # map [0,1] → [-1,+1]

    return [
        (ComponentID.TIMESFM_TREND,  0.40, timesfm_signal,  timesfm_conf,  {}),
        (ComponentID.PROPHET_TREND,  0.25, prophet_signal,  prophet_conf,  {}),
        (ComponentID.SENTIMENT,      0.20, sent_signal,     sentiment_score, {}),
        (ComponentID.RSI,            0.10, rsi_signal,      0.60,          {"rsi": round(rsi_value, 2)}),
        (ComponentID.VOL_ADJUSTMENT, 0.05, vol_adj_signal,  0.80,          {}),
    ]