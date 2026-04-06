"""
analytics/dashboard.py
=======================
Analytics Dashboard — Terminal + JSON Report Generator.

Produces a structured post-run analytics report covering:
  - Performance metrics (Sharpe, CAGR, MaxDD, Calmar)
  - Regime distribution breakdown
  - Signal statistics (FCS distribution, win-rate by regime)
  - Risk gate audit (kill-switch triggers, correlation breaches)
  - Monte Carlo risk summary

Output formats: terminal table (ANSI), JSON file, and Markdown.

Author: Senior Quant Systems Architect
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DashboardConfig:
    output_dir:   str = "outputs"
    json_report:  str = "system_report.json"
    md_report:    str = "system_report.md"
    terminal_width:int = 72


def _bar(value: float, max_val: float = 1.0, width: int = 30, fill: str = "█") -> str:
    """Render a simple ASCII progress bar."""
    filled = int(round(width * min(abs(value), max_val) / max(abs(max_val), 1e-9)))
    return fill * filled + "░" * (width - filled)


def build_dashboard(
    equity:      pd.Series,
    signals:     pd.Series,
    regime_labels: np.ndarray,
    risk_status: Dict,
    mc_result:   Optional[Dict] = None,
    wfo_result:  Optional[Dict] = None,
    config:      Optional[DashboardConfig] = None,
    save:        bool = True,
) -> str:
    """
    Build the full analytics dashboard report.

    Parameters
    ----------
    equity       : Portfolio equity curve.
    signals      : FCS signal series.
    regime_labels: Per-bar regime array (0/1/2).
    risk_status  : RiskManager.status() dict.
    mc_result    : MCResult.to_dict() (optional).
    wfo_result   : WFOResult dict (optional).
    config       : DashboardConfig.
    save         : Write JSON and Markdown files to disk.

    Returns
    -------
    str : Formatted terminal report.
    """
    cfg   = config or DashboardConfig()
    lines: List[str] = []
    W     = cfg.terminal_width

    def h1(title: str) -> str:
        return f"\n{'═' * W}\n  {title}\n{'═' * W}"

    def h2(title: str) -> str:
        return f"\n  ── {title} ──"

    lines.append(h1("Neural-Alpha Autonomous Quant Desk — Run Report"))
    lines.append(f"  Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # ── Performance ──────────────────────────────────────────────────────────
    lines.append(h2("Performance"))
    ret      = equity.pct_change().dropna()
    n        = len(ret)
    years    = n / 252
    total_r  = float(equity.iloc[-1] / equity.iloc[0] - 1)
    cagr     = float((1 + total_r) ** (1 / max(years, 0.01)) - 1)
    vol      = float(ret.std(ddof=1) * np.sqrt(252))
    sharpe   = float(ret.mean() * 252 / (vol + 1e-9))
    roll_max = equity.cummax()
    max_dd   = float(abs(((equity - roll_max) / (roll_max + 1e-9)).min()))
    calmar   = cagr / max(max_dd, 1e-6)

    lines.append(f"  {'Total Return':<22} {total_r:>+8.2%}  {_bar(total_r, 0.5)}")
    lines.append(f"  {'CAGR':<22} {cagr:>+8.2%}  {_bar(cagr, 0.5)}")
    lines.append(f"  {'Ann. Volatility':<22} {vol:>8.2%}  {_bar(vol, 0.3)}")
    lines.append(f"  {'Sharpe Ratio':<22} {sharpe:>8.3f}  {_bar(sharpe, 3.0)}")
    lines.append(f"  {'Max Drawdown':<22} {max_dd:>8.2%}  {_bar(max_dd, 0.3)}")
    lines.append(f"  {'Calmar Ratio':<22} {calmar:>8.3f}  {_bar(calmar, 5.0)}")
    lines.append(f"  {'Total Bars':<22} {n:>8d}")

    # ── Regime Distribution ───────────────────────────────────────────────────
    lines.append(h2("Regime Distribution"))
    regime_names = {0: "Trending", 1: "Range-Bound", 2: "High-Vol"}
    total_bars   = len(regime_labels)
    for r_id, r_name in regime_names.items():
        cnt = int(np.sum(regime_labels == r_id))
        pct = cnt / max(total_bars, 1)
        lines.append(f"  {r_name:<22} {cnt:>5d} bars  ({pct:>5.1%})  {_bar(pct, 1.0, 20)}")

    # ── Signal Statistics ─────────────────────────────────────────────────────
    lines.append(h2("Signal Statistics"))
    s_clean     = signals.dropna()
    long_pct    = float((s_clean > 0.05).mean())
    short_pct   = float((s_clean < -0.05).mean())
    neutral_pct = 1.0 - long_pct - short_pct
    fcs_mean    = float(s_clean.mean())
    fcs_std     = float(s_clean.std())

    lines.append(f"  {'FCS Mean':<22} {fcs_mean:>+8.4f}")
    lines.append(f"  {'FCS Std':<22} {fcs_std:>8.4f}")
    lines.append(f"  {'Long Signals':<22} {long_pct:>8.1%}  {_bar(long_pct, 1.0, 20)}")
    lines.append(f"  {'Short Signals':<22} {short_pct:>8.1%}  {_bar(short_pct, 1.0, 20)}")
    lines.append(f"  {'Neutral':<22} {neutral_pct:>8.1%}  {_bar(neutral_pct, 1.0, 20)}")

    # ── Risk Status ───────────────────────────────────────────────────────────
    lines.append(h2("Risk Status"))
    ks   = risk_status.get("kill_switch", {})
    nav  = risk_status.get("nav", 0)
    dd   = risk_status.get("drawdown", 0)
    rs   = risk_status.get("rolling_sharpe", 0)
    cs   = risk_status.get("corr_scale", 1.0)

    ks_icon = "⛔ ARMED" if ks.get("armed") else "✅ DISARMED"
    lines.append(f"  {'Kill-Switch':<22} {ks_icon}")
    lines.append(f"  {'NAV':<22} ${nav:>12,.0f}")
    lines.append(f"  {'Current Drawdown':<22} {dd:>8.2%}  {_bar(dd, 0.2)}")
    lines.append(f"  {'Rolling Sharpe':<22} {rs:>8.3f}")
    lines.append(f"  {'Corr Scale Factor':<22} {cs:>8.3f}  {_bar(cs, 1.0, 20)}")
    if ks.get("trigger_count", 0) > 0:
        lines.append(f"  {'KS Triggers':<22} {ks['trigger_count']:>8d}")
        lt = ks.get("last_trigger")
        if lt:
            lines.append(f"  {'Last Trigger':<22} {lt.get('reason','?')[:40]}")

    # ── Monte Carlo ────────────────────────────────────────────────────────────
    if mc_result:
        lines.append(h2("Monte Carlo Risk (1,000 paths)"))
        p_ruin = mc_result.get("prob_of_ruin", 0)
        icon   = "✅" if p_ruin < 0.001 else "⚠️" if p_ruin < 0.01 else "❌"
        lines.append(f"  {'P(ruin)':<22} {p_ruin:>8.4%}  {icon}")
        lines.append(f"  {'Sharpe p5':<22} {mc_result.get('sharpe_p5', 0):>8.3f}")
        lines.append(f"  {'Sharpe median':<22} {mc_result.get('sharpe_median', 0):>8.3f}")
        lines.append(f"  {'CAGR median':<22} {mc_result.get('cagr_median', 0):>8.2%}")
        lines.append(f"  {'MaxDD p95':<22} {mc_result.get('max_dd_p95', 0):>8.2%}")
        lines.append(f"  {'VaR 95%':<22} {mc_result.get('var_95', 0):>8.4f}")
        lines.append(f"  {'CVaR 95%':<22} {mc_result.get('cvar_95', 0):>8.4f}")

    # ── WFO ───────────────────────────────────────────────────────────────────
    if wfo_result:
        lines.append(h2("Walk-Forward Validation"))
        med_s  = wfo_result.get("median_sharpe", 0)
        max_dd = wfo_result.get("max_drawdown", 0)
        passed = wfo_result.get("passed", False)
        icon   = "✅ PASS" if passed else "❌ FAIL"
        lines.append(f"  {'Status':<22} {icon}")
        lines.append(f"  {'Median OOS Sharpe':<22} {med_s:>8.3f}")
        lines.append(f"  {'Worst Fold DD':<22} {max_dd:>8.2%}")
        lines.append(f"  {'Folds Completed':<22} {wfo_result.get('n_folds', 0):>8d}")

    lines.append(f"\n{'═' * W}\n")
    report_str = "\n".join(lines)

    # ── Persist ───────────────────────────────────────────────────────────────
    if save:
        out = Path(cfg.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        report_data = {
            "timestamp":    time.time(),
            "performance":  {"cagr": cagr, "sharpe": sharpe, "max_drawdown": max_dd,
                             "total_return": total_r, "calmar": calmar},
            "risk":         risk_status,
            "mc":           mc_result,
            "wfo":          wfo_result,
        }
        (out / cfg.json_report).write_text(json.dumps(report_data, indent=2, default=str),encoding="utf-8")
        #(out / cfg.md_report).write_text(report_str.replace("═", "=").replace("─", "-"))
        clean_report = report_str.replace("═", "=").replace("─", "-").replace("→", "->")
        (out / cfg.md_report).write_text(clean_report, encoding="utf-8")
        logger.info("Analytics report saved → %s", out / cfg.json_report)

    return report_str


def build_monte_carlo_chart(mc_result: Dict, save_path: Optional[str] = None) -> str:
    """
    Build a simple ASCII distribution chart of Monte Carlo Sharpe ratios.

    Returns the chart as a string; optionally saves to file.
    """
    p5  = mc_result.get("sharpe_p5", 0)
    med = mc_result.get("sharpe_median", 0)
    p95 = mc_result.get("sharpe_p95", 0)

    lines = [
        "  Monte Carlo Sharpe Distribution",
        f"  {'p5':>10} {'median':>10} {'p95':>10}",
        f"  {p5:>10.3f} {med:>10.3f} {p95:>10.3f}",
        f"  {'|':>10} {'|':>10} {'|':>10}",
        f"  [{'─'*8}|{'─'*8}|{'─'*8}]",
    ]
    chart = "\n".join(lines)
    if save_path:
        Path(save_path).write_text(chart)
    return chart
