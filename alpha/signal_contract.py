"""
alpha/signal_contract.py
=========================
Canonical AlphaSignal contract shared between Python Alpha layer and
C++ Execution Core.

Binary layout (68 bytes, little-endian) MUST match execution/order_manager.hpp:
  Offset  0 :  int64  timestamp_ns
  Offset  8 :  double fcs                     [-1, +1]
  Offset 16 :  int32  regime                  0=Trend,1=Range,2=HighVol
  Offset 20 :  <4-byte pad>
  Offset 24 :  double target_position         signed fractional ∈ [-1, +1]
  Offset 32 :  double volatility_target       ATR-normalised
  Offset 40 :  int32  sentiment_gate          0=BLOCK, 1=ALLOW
  Offset 44 :  <4-byte pad>
  Offset 48 :  double regime_prob_trending
  Offset 56 :  double regime_prob_range
  Offset 64 :  double regime_prob_highvol
  + 4 bytes checksum  (CRC32) → total = 72 bytes struct-packed
  (C++ side uses 68 without checksum — adjust if needed)

IPC transport: POSIX shared memory ring buffer at /dev/shm/neural_alpha_signals
"""
from __future__ import annotations

import struct
import time
import zlib
from dataclasses import dataclass, field
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# Binary format — keep in sync with execution/order_manager.hpp AlphaSignal
# ─────────────────────────────────────────────────────────────────────────────
# Layout: q d i 4x d d i 4x d d d I   (little-endian)
#         8 8 4  4 8 8 4  4 8 8 8  4  = 68 bytes
_SIGNAL_FMT  = "<qdi4xdd i4xdddI"
_SIGNAL_SIZE = struct.calcsize(_SIGNAL_FMT)   # must be 68


class Regime:
    TRENDING  = 0
    RANGE     = 1
    HIGH_VOL  = 2
    NAMES     = {0: "Trending", 1: "Range-Bound", 2: "High-Vol"}


@dataclass
class AlphaSignal:
    """
    Canonical inter-process signal object.

    This is the single source of truth for signal semantics.
    Python side populates it; C++ reads the serialised binary.
    """
    timestamp_ns:          int    = field(default_factory=time.time_ns)
    fcs:                   float  = 0.0    # Forecast Confidence Score ∈ (-1,+1)
    regime:                int    = Regime.TRENDING
    target_position:       float  = 0.0
    volatility_target:     float  = 1.0
    sentiment_gate:        int    = 1     # 0=BLOCK 1=ALLOW
    regime_prob_trending:  float  = 0.34
    regime_prob_range:     float  = 0.33
    regime_prob_highvol:   float  = 0.33
    checksum:              int    = 0

    # ── Derived properties ────────────────────────────────────────────────

    @property
    def regime_name(self) -> str:
        return Regime.NAMES.get(self.regime, "Unknown")

    @property
    def is_actionable(self) -> bool:
        return (self.sentiment_gate == 1) and (abs(self.fcs) > 0.05)

    @property
    def direction(self) -> str:
        if self.fcs > 0.05:  return "LONG"
        if self.fcs < -0.05: return "SHORT"
        return "NEUTRAL"

    # ── Serialisation ─────────────────────────────────────────────────────

    def to_bytes(self) -> bytes:
        """Pack to 68-byte little-endian buffer for IPC ring buffer."""
        payload = struct.pack(
            _SIGNAL_FMT,
            self.timestamp_ns,
            self.fcs,
            self.regime,
            self.target_position,
            self.volatility_target,
            self.sentiment_gate,
            self.regime_prob_trending,
            self.regime_prob_range,
            self.regime_prob_highvol,
            0,                  # checksum placeholder
        )
        crc = zlib.crc32(payload[:-4]) & 0xFFFFFFFF
        self.checksum = crc
        return struct.pack(_SIGNAL_FMT,
            self.timestamp_ns, self.fcs, self.regime,
            self.target_position, self.volatility_target, self.sentiment_gate,
            self.regime_prob_trending, self.regime_prob_range, self.regime_prob_highvol,
            crc,
        )

    @classmethod
    def from_bytes(cls, buf: bytes) -> "AlphaSignal":
        """Deserialise from 68-byte buffer and verify CRC32."""
        if len(buf) < _SIGNAL_SIZE:
            raise ValueError(f"Buffer too short: {len(buf)} < {_SIGNAL_SIZE}")
        (ts, fcs, regime, pos, vol_tgt, gate,
         p0, p1, p2, checksum) = struct.unpack_from(_SIGNAL_FMT, buf)
        # Verify checksum
        expected = zlib.crc32(buf[:64]) & 0xFFFFFFFF
        if checksum != expected:
            raise ValueError(f"CRC mismatch: got {checksum:#010x} expected {expected:#010x}")
        return cls(
            timestamp_ns=ts, fcs=fcs, regime=regime,
            target_position=pos, volatility_target=vol_tgt,
            sentiment_gate=gate,
            regime_prob_trending=p0, regime_prob_range=p1, regime_prob_highvol=p2,
            checksum=checksum,
        )

    def to_dict(self) -> dict:
        return {
            "timestamp_ns":         self.timestamp_ns,
            "fcs":                  round(self.fcs, 6),
            "regime":               self.regime,
            "regime_name":          self.regime_name,
            "target_position":      round(self.target_position, 6),
            "volatility_target":    round(self.volatility_target, 6),
            "sentiment_gate":       self.sentiment_gate,
            "direction":            self.direction,
            "is_actionable":        self.is_actionable,
            "regime_prob_trending": round(self.regime_prob_trending, 4),
            "regime_prob_range":    round(self.regime_prob_range, 4),
            "regime_prob_highvol":  round(self.regime_prob_highvol, 4),
        }

    def __repr__(self) -> str:
        return (
            f"AlphaSignal(fcs={self.fcs:+.4f} [{self.regime_name}] "
            f"pos={self.target_position:+.4f} gate={'ALLOW' if self.sentiment_gate else 'BLOCK'})"
        )


SIGNAL_SIZE: int = _SIGNAL_SIZE
