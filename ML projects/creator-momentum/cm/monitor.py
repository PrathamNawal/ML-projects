"""Post-deployment monitoring.

Two checks, run weekly (and on demand):
 1. Live accuracy - every video that reached day 7 in the last 7 days is
    re-scored from its early snapshots and compared with what really happened.
    Fails if error is >25% worse than the error measured at training time.
 2. Input drift - Evidently compares this week's model inputs with the
    reference sample saved at training time. Fails if >30% of features drift.

Usage: python -m cm.monitor --data-dir data --report-dir reports
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, storage
from .dataset import build_training_frame
from .features import FEATURES
from .model import MomentumModel

DRIFT_SHARE_LIMIT = 0.3
ACCURACY_DEGRADATION_LIMIT = 1.25


def live_accuracy(model: MomentumModel, frame: pd.DataFrame) -> dict:
    X = frame[FEATURES].to_numpy(dtype=float)
    y = frame["target"].to_numpy(dtype=float)
    preds = model.predict_growth(X)
    mae = float(np.mean(np.abs(preds[:, 1] - y)))
    trained = model.metadata.get("metrics", {}).get("mae_log_growth_model")
    return {
        "videos": int(frame["video_id"].nunique()),
        "rows": int(len(frame)),
        "mae_log_growth_live": round(mae, 4),
        "mae_log_growth_at_training": trained,
        "coverage_80pct_interval_live": round(float(np.mean((y >= preds[:, 0]) & (y <= preds[:, 2]))), 4),
        "degraded": bool(trained and mae > ACCURACY_DEGRADATION_LIMIT * trained),
    }


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, html_path: Path) -> dict:
    from evidently import Report
    from evidently.presets import DataDriftPreset

    cols = [c for c in FEATURES if c in reference and c in current]
    snapshot = Report([DataDriftPreset()]).run(current[cols], reference[cols])
    html_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(html_path))
    share = None
    drifted = []
    for metric in snapshot.dict().get("metrics", []):
        name = str(metric.get("metric_name", ""))
        value = metric.get("value")
        if name.startswith("DriftedColumnsCount") and isinstance(value, dict):
            share = float(value.get("share", 0.0))
        elif name.startswith("ValueDrift(") and isinstance(value, (int, float)):
            col = name.split("column=")[1].split(",")[0]
            drifted.append((col, round(float(value), 4)))
    return {"features_checked": len(cols), "drift_share": share, "per_feature_score": dict(drifted),
            "drifted": bool(share is not None and share > DRIFT_SHARE_LIMIT), "report": str(html_path)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=config.PROJECT_DIR / "data")
    parser.add_argument("--report-dir", type=Path, default=config.PROJECT_DIR / "reports")
    parser.add_argument("--no-sync", action="store_true")
    args = parser.parse_args(argv)

    model = MomentumModel.load()
    result: dict = {"model_version": model.metadata.get("version"), "data_source": model.metadata.get("data_source")}
    if not args.no_sync:
        storage.download_all(args.data_dir)
    videos, _, snapshots = storage.load_tables(args.data_dir)
    now = datetime.now(timezone.utc)
    frame = build_training_frame(videos, snapshots, max_rows_per_video=4)

    if frame.empty:
        result["status"] = "skipped: no labelled real data yet (collector needs ~8 days after the API key is added)"
    else:
        published = pd.to_datetime(frame["published_at"], utc=True)
        recent = frame[published >= now - timedelta(days=14)]
        if not recent.empty:
            result["accuracy"] = live_accuracy(model, recent)
        ref = pd.read_parquet(config.MODEL_DIR / "reference.parquet")
        current = frame[published >= now - timedelta(days=7)]
        if len(current) >= 200:
            result["drift"] = drift_report(ref, current, args.report_dir / "drift_report.html")
        result["status"] = "ok"
    failed = bool(result.get("accuracy", {}).get("degraded") or result.get("drift", {}).get("drifted"))
    result["alert"] = failed
    print(json.dumps(result, indent=2))
    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "monitoring.json").write_text(json.dumps(result, indent=2))
    step = os.environ.get("GITHUB_STEP_SUMMARY")
    if step:
        with open(step, "a") as fh:
            fh.write(f"## Monitoring {now:%Y-%m-%d}\n\n```json\n{json.dumps(result, indent=2)}\n```\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
