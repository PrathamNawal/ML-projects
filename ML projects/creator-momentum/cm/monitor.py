"""Weekly post-deployment monitoring and the foundation scorecard.

Checks (on the rolling 30-day real data):
 1. Foundation (data) metrics - label yield, early coverage, label gap, drop rate, baseline coverage.
 2. Live model metrics - the deployed model re-scored on videos that reached day 7 in the last
    14 days, with the same evaluation used at training time (accuracy vs baseline, calibration,
    breakout precision, worst slice). Alert if error is >25% worse than at training.
 3. Input drift - Evidently compares this week's model inputs with the training reference.

Writes reports/scorecard.json, reports/drift_report.html and a markdown job summary.
Exit code 1 (GitHub emails the owner) on degradation, drift, or any RED scorecard metric.

Usage: python -m cm.monitor --data-dir data --report-dir reports
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from . import config, scorecard, storage
from .dataset import attach_channel_recent, build_pair_frame, build_training_frame, validate, video_outcomes
from .features import FEATURES
from .model import MomentumModel
from .train import evaluate, evaluate_horizons, fit_pair_baseline

DRIFT_SHARE_LIMIT = 0.3
ACCURACY_DEGRADATION_LIMIT = 1.25


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, html_path: Path) -> dict:
    from evidently import Report
    from evidently.presets import DataDriftPreset

    cols = [c for c in FEATURES if c in reference and c in current]
    snapshot = Report([DataDriftPreset()]).run(current[cols], reference[cols])
    html_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(html_path))
    share, drifted = None, {}
    for metric in snapshot.dict().get("metrics", []):
        name, value = str(metric.get("metric_name", "")), metric.get("value")
        if name.startswith("DriftedColumnsCount") and isinstance(value, dict):
            share = float(value.get("share", 0.0))
        elif name.startswith("ValueDrift(") and isinstance(value, (int, float)):
            drifted[name.split("column=")[1].split(",")[0]] = round(float(value), 4)
    return {"features_checked": len(cols), "drift_share": share, "per_feature_score": drifted,
            "drifted": bool(share is not None and share > DRIFT_SHARE_LIMIT), "report": str(html_path)}


def run(videos: pd.DataFrame, snapshots: pd.DataFrame, model: MomentumModel, report_dir: Path,
        now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    result: dict = {"model_version": model.metadata.get("version"), "data_source": model.metadata.get("data_source")}
    videos, snapshots, validation = validate(videos, snapshots)
    outcomes = attach_channel_recent(video_outcomes(videos, snapshots))
    foundation = scorecard.foundation_metrics(videos, snapshots, outcomes, validation)
    result["validation"] = validation
    result["foundation"] = foundation
    frame = build_training_frame(videos, snapshots, max_rows_per_video=4, outcomes=outcomes)
    model_part: dict = {}
    # Real view-over-time accuracy at every horizon: available from the first days of collection.
    pairs = build_pair_frame(videos, snapshots, outcomes=outcomes)
    if not pairs.empty:
        recent_pairs = pairs[pd.to_datetime(pairs["target_observed_at"], utc=True) >= now - timedelta(days=7)]
        if recent_pairs["video_id"].nunique() >= 20:
            baseline = model.bundle.get("pair_baseline") or fit_pair_baseline(recent_pairs)
            result["live_horizons"] = evaluate_horizons(model, baseline, recent_pairs)
            result["live_horizons"]["baseline"] = ("trained" if model.bundle.get("pair_baseline")
                                                   else "in-sample (optimistic baseline)")
    if frame.empty:
        result["status"] = "no labelled real data yet (collector needs ~8 days after the API key is added)"
    else:
        published = pd.to_datetime(frame["published_at"], utc=True)
        recent = frame[published >= now - timedelta(days=14)]
        baseline = model.bundle.get("baseline")
        if len(recent) and baseline and recent["video_id"].nunique() >= 20:
            live = evaluate(model, baseline, recent, n_boot=100)
            trained = model.metadata.get("metrics", {}).get("mae_log_growth_model")
            live["degraded"] = bool(trained and live["mae_log_growth_model"] > ACCURACY_DEGRADATION_LIMIT * trained)
            live["mae_log_growth_at_training"] = trained
            result["live"] = {k: v for k, v in live.items() if k != "slices"}
            model_part = scorecard.model_metrics(live)
        ref = pd.read_parquet(config.MODEL_DIR / "reference.parquet")
        current = frame[published >= now - timedelta(days=7)]
        if len(current) >= 200:
            result["drift"] = drift_report(ref, current, report_dir / "drift_report.html")
        result["status"] = "ok"
    scored = scorecard.card({**foundation, **model_part})
    result["scorecard"] = scored
    result["recommendation"] = scorecard.recommendation(scored)
    red = [k for k, v in scored.items() if v["status"] == "red"]
    result["alerts"] = (["accuracy_degraded"] if result.get("live", {}).get("degraded") else []) + \
                       (["input_drift"] if result.get("drift", {}).get("drifted") else []) + [f"red:{k}" for k in red]
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=config.PROJECT_DIR / "data")
    parser.add_argument("--report-dir", type=Path, default=config.PROJECT_DIR / "reports")
    parser.add_argument("--no-sync", action="store_true")
    args = parser.parse_args(argv)

    model = MomentumModel.load()
    if not args.no_sync:
        storage.download_all(args.data_dir)
    videos, _, snapshots = storage.load_tables(args.data_dir)
    result = run(videos, snapshots, model, args.report_dir)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "scorecard.json").write_text(json.dumps(result, indent=2, default=str))
    printable = {k: v for k, v in result.items() if k != "scorecard"}
    printable["scorecard"] = {k: [v["value"], v["status"]] for k, v in result["scorecard"].items()}
    printable["foundation_extra"] = {k: v for k, v in result.get("foundation", {}).items()
                                     if k not in result["scorecard"]}
    print(json.dumps(printable, indent=2, default=str))
    step = os.environ.get("GITHUB_STEP_SUMMARY")
    if step:
        with open(step, "a") as fh:
            fh.write(f"## Monitoring {datetime.now(timezone.utc):%Y-%m-%d}\n\n")
            fh.write(scorecard.markdown(result["scorecard"], "Foundation scorecard (live)") + "\n")
            fh.write(f"Alerts: {', '.join(result['alerts']) or 'none'}\n")
    return 1 if result["alerts"] else 0


if __name__ == "__main__":
    sys.exit(main())
