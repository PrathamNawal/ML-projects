"""Success metrics for the model foundation, with targets and investment triggers.

Three layers (see docs/SUCCESS_METRICS.md):
  1. Data foundation  - is the input trustworthy?
  2. Model quality    - does it predict well?
  3. Release safety   - do we ship safely? (enforced by the gate in cm/train.py)

Each metric has a green target and a red "invest now" threshold; anything between is amber.
Targets are provisional until ~2 weeks of real data establish a baseline.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

# name: (direction, green_threshold, red_threshold, layer, description)
#   direction "min" = higher is better (green if >= green, red if < red)
#   direction "max" = lower is better  (green if <= green, red if > red)
TARGETS: dict[str, tuple[str, float, float, str, str]] = {
    "label_yield": ("min", 0.70, 0.50, "data", "Tracked videos older than 8 days that got a usable day-7 label"),
    "early_coverage": ("min", 0.30, 0.15, "data", "Tracked videos first observed within 6h of upload"),
    "median_label_gap_hours": ("max", 12.0, 24.0, "data", "Median hours between nearest snapshot and day 7"),
    "data_drop_rate": ("max", 0.05, 0.20, "data", "Video series rejected by quality checks"),
    "collection_gap_p90_hours": ("max", 5.0, 9.0, "data", "90th-percentile gap between collector runs, last 7 days"),
    "channel_baseline_coverage": ("min", 0.60, 0.30, "data", "Videos with a channel recent-median baseline"),
    "improvement_vs_baseline": ("min", 0.15, 0.05, "model", "Error reduction vs age x format baseline"),
    "interval_coverage": ("band", 0.75, 0.70, "model", "Outcomes inside the 80% range (target 75-85%)"),
    "breakout_top_decile_precision": ("min", 0.40, 0.25, "model", "Overlap of predicted vs actual top-10% breakouts"),
    "worst_slice_error_ratio": ("max", 1.15, 1.30, "model", "Worst segment (model/baseline error) vs overall"),
}


def status(name: str, value: float | None) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    direction, green, red, *_ = TARGETS[name]
    if direction == "min":
        return "green" if value >= green else "red" if value < red else "amber"
    if direction == "max":
        return "green" if value <= green else "red" if value > red else "amber"
    # band (interval coverage): 75-85% green, outside 70-90% red
    lo_g, hi_g, lo_r, hi_r = 0.75, 0.85, 0.70, 0.90
    if lo_g <= value <= hi_g:
        return "green"
    return "red" if value < lo_r or value > hi_r else "amber"


def foundation_metrics(videos: pd.DataFrame, snapshots: pd.DataFrame, outcomes: pd.DataFrame,
                       validation: dict) -> dict:
    """Layer-1 metrics computed from the raw tables and per-video outcomes."""
    if outcomes.empty or snapshots.empty:
        return {"label_yield": None, "early_coverage": None, "median_label_gap_hours": None,
                "data_drop_rate": validation.get("drop_rate"), "channel_baseline_coverage": None}
    now = pd.to_datetime(snapshots["observed_at"], utc=True).max()
    runs = pd.Series(pd.to_datetime(snapshots["observed_at"], utc=True).unique()).sort_values()
    runs = runs[runs >= now - timedelta(days=7)]
    gaps = runs.diff().dropna().dt.total_seconds() / 3600
    published = pd.to_datetime(outcomes["published_at"], utc=True)
    eligible = outcomes[published <= now - timedelta(hours=200)]
    labelled = outcomes.dropna(subset=["final_log_views"])
    has_recent = outcomes["channel_recent_median"].notna() if "channel_recent_median" in outcomes else None
    return {
        "label_yield": _r(eligible["final_log_views"].notna().mean()) if len(eligible) else None,
        # Leading indicator: measured on every tracked video, so it is available before labels exist.
        "early_coverage": _r((outcomes["first_obs_age_hours"] <= 6).mean()),
        "median_label_gap_hours": _r(labelled["label_gap_hours"].median(), 1) if len(labelled) else None,
        "data_drop_rate": validation.get("drop_rate"),
        "collection_gap_p90_hours": _r(float(np.percentile(gaps, 90)), 1) if len(gaps) >= 3 else None,
        "channel_baseline_coverage": _r(has_recent[labelled.index].mean()) if has_recent is not None and len(labelled) else None,
        "median_first_seen_age_hours": _r(outcomes["first_obs_age_hours"].median(), 1),
        "labelled_videos": int(len(labelled)),
        "tracked_videos": int(len(outcomes)),
    }


def model_metrics(evaluation: dict) -> dict:
    """Layer-2 metrics pulled from an evaluation dict produced by cm.train.evaluate()."""
    return {
        "improvement_vs_baseline": evaluation.get("improvement_vs_baseline"),
        "interval_coverage": evaluation.get("coverage_80pct_interval"),
        "breakout_top_decile_precision": evaluation.get("product", {}).get("top_decile_precision"),
        "worst_slice_error_ratio": evaluation.get("worst_slice_error_ratio"),
    }


def card(metrics: dict) -> dict:
    """Attach status to every known metric: {name: {value, status, layer, target}}."""
    out = {}
    for name, value in metrics.items():
        if name not in TARGETS:
            continue
        direction, green, red, layer, desc = TARGETS[name]
        shown = f"{green:.0%}" if green <= 1 and "ratio" not in name else f"{green:g}"
        if "hours" in name:  # e.g. 12h, 5h
            shown = f"{green:g}h"
        target = "75-85%" if direction == "band" else (f">= {shown}" if direction == "min" else f"<= {shown}")
        out[name] = {"value": value, "status": status(name, value), "layer": layer, "target": target,
                     "description": desc}
    return out


def recommendation(scored: dict) -> str:
    """Where to invest next, from the scorecard (the decision rule in docs/SUCCESS_METRICS.md)."""
    measured = {k: v for k, v in scored.items() if v["status"] != "n/a"}
    if not measured:
        return "Not enough data to judge yet: no metric could be computed."
    missing = [k for k, v in scored.items() if v["status"] == "n/a"]
    suffix = f" (not yet measurable: {', '.join(missing)})" if missing else ""
    data_red = [k for k, v in scored.items() if v["layer"] == "data" and v["status"] == "red"]
    model_red = [k for k, v in scored.items() if v["layer"] == "model" and v["status"] == "red"]
    if data_red:
        return "Invest in data: " + ", ".join(data_red) + " below threshold." + suffix
    if model_red:
        return "Data foundation healthy; invest in features/model: " + ", ".join(model_red) + "." + suffix
    if missing:
        return "No red metrics so far; too early for a full verdict" + suffix + "."
    if all(v["status"] == "green" for v in measured.values()):
        return "All green: maintenance mode, react to alerts only."
    return "Mixed amber: keep monitoring; no new investment yet."


def markdown(scored: dict, title: str) -> str:
    icon = {"green": "🟢", "amber": "🟡", "red": "🔴", "n/a": "⚪"}
    lines = [f"### {title}", "", "| Layer | Metric | Value | Target | Status |", "|---|---|---|---|---|"]
    for name, v in scored.items():
        val = v["value"]
        shown = "—" if val is None else (f"{val:.1%}" if isinstance(val, float) and abs(val) <= 1.5
                                         and "hours" not in name and "ratio" not in name else f"{val}")
        lines.append(f"| {v['layer']} | {name} | {shown} | {v['target']} | {icon[v['status']]} {v['status']} |")
    lines += ["", f"**Recommendation:** {recommendation(scored)}", ""]
    return "\n".join(lines)


def _r(x, nd: int = 4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)
