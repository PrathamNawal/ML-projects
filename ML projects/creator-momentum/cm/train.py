"""Train, evaluate, gate and register the Creator Momentum model.

Usage:
  python -m cm.train --source synthetic            # bootstrap v0 model
  python -m cm.train --source real --data-dir data # real collected data
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

from . import config, storage, synthetic
from .dataset import build_training_frame
from .features import CATEGORICAL, FEATURES
from .model import AGE_BUCKETS, age_bucket

log = logging.getLogger("cm.train")


def time_split(frame: pd.DataFrame, test_frac: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on older videos, test on newer ones (mimics forecasting the future)."""
    order = frame.groupby("video_id")["published_at"].first().sort_values()
    cut = int(len(order) * (1 - test_frac))
    test_ids = set(order.index[cut:])
    is_test = frame["video_id"].isin(test_ids)
    return frame[~is_test], frame[is_test]


def fit_baseline(train: pd.DataFrame) -> dict:
    keys = list(zip(age_bucket(train["age_hours"].to_numpy()), train["is_short"].astype(int)))
    table = pd.Series(train["target"].to_numpy()).groupby(pd.Series(keys)).median().to_dict()
    return {"table": {f"{b}|{s}": float(v) for (b, s), v in table.items()},
            "global": float(train["target"].median())}


def predict_baseline(baseline: dict, frame: pd.DataFrame) -> np.ndarray:
    buckets = age_bucket(frame["age_hours"].to_numpy())
    shorts = frame["is_short"].astype(int).to_numpy()
    return np.array([baseline["table"].get(f"{b}|{s}", baseline["global"]) for b, s in zip(buckets, shorts)])


def fit_quantile_models(train: pd.DataFrame) -> dict:
    X = train[FEATURES].to_numpy(dtype=float)
    y = train["target"].to_numpy(dtype=float)
    cat_mask = [f in CATEGORICAL for f in FEATURES]
    models = {}
    for q in config.QUANTILES:
        model = HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
            min_samples_leaf=40, l2_regularization=1.0, categorical_features=cat_mask,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=25, random_state=17,
        )
        model.fit(X, y)
        models[str(q)] = model
        log.info("fitted q=%.1f (%d iterations)", q, model.n_iter_)
    return models


def evaluate(models: dict, baseline: dict, test: pd.DataFrame) -> dict:
    X = test[FEATURES].to_numpy(dtype=float)
    y = test["target"].to_numpy(dtype=float)
    preds = np.sort(np.clip(np.column_stack([models[str(q)].predict(X) for q in config.QUANTILES]), 0, None), axis=1)
    base = predict_baseline(baseline, test)
    mae_model = float(np.mean(np.abs(preds[:, 1] - y)))
    mae_base = float(np.mean(np.abs(base - y)))
    log_views = test["log_views"].to_numpy(dtype=float)
    true_final = np.expm1(log_views + y)
    pred_final = np.expm1(log_views + preds[:, 1])
    ape = np.abs(pred_final - true_final) / np.maximum(true_final, 1.0)
    buckets = age_bucket(test["age_hours"].to_numpy())
    by_age = {}
    edges = [0] + AGE_BUCKETS + [np.inf]
    for b in sorted(set(buckets)):
        sel = buckets == b
        by_age[f"{edges[b]:g}-{edges[b + 1]:g}h"] = {
            "rows": int(sel.sum()),
            "median_ape_day7_views": round(float(np.median(ape[sel])), 3),
        }
    return {
        "mae_log_growth_model": round(mae_model, 4),
        "mae_log_growth_baseline": round(mae_base, 4),
        "improvement_vs_baseline": round(1 - mae_model / mae_base, 4) if mae_base > 0 else 0.0,
        "median_ape_day7_views": round(float(np.median(ape)), 4),
        "coverage_80pct_interval": round(float(np.mean((y >= preds[:, 0]) & (y <= preds[:, 2]))), 4),
        "spearman_day7_views": round(float(spearmanr(pred_final, true_final).statistic), 4),
        "test_rows": int(len(test)),
        "test_videos": int(test["video_id"].nunique()),
        "by_age": by_age,
    }


def log_to_mlflow(params: dict, metrics: dict, artifact_dir: Path) -> str | None:
    try:
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        import mlflow

        uri = os.environ.get("MLFLOW_TRACKING_URI")
        if not uri:
            local = config.PROJECT_DIR / ".mlflow"
            local.mkdir(exist_ok=True)
            uri = f"sqlite:///{local / 'mlflow.db'}"
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment("creator-momentum")
        with mlflow.start_run(run_name=params["version"]) as run:
            mlflow.log_params({k: v for k, v in params.items() if not isinstance(v, (dict, list))})
            flat = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
            mlflow.log_metrics(flat)
            mlflow.log_artifacts(str(artifact_dir), artifact_path="model_bundle")
            return run.info.run_id
    except Exception as exc:  # noqa: BLE001 - tracking must never block training
        log.warning("MLflow logging skipped: %s", exc)
        return None


def train(videos: pd.DataFrame, snapshots: pd.DataFrame, data_source: str, out_dir: Path,
          force: bool = False) -> dict:
    frame = build_training_frame(videos, snapshots)
    n_videos = int(frame["video_id"].nunique()) if not frame.empty else 0
    if n_videos < (200 if data_source == "synthetic" else config.MIN_LABELLED_VIDEOS):
        return {"promoted": False, "reason": f"only {n_videos} labelled videos"}

    existing = out_dir / "metadata.json"
    if existing.exists() and not force:
        prev = json.loads(existing.read_text())
        if prev.get("data_source") == "real" and data_source == "synthetic":
            return {"promoted": False, "reason": "refusing to replace a real-data model with a synthetic one"}

    train_df, test_df = time_split(frame)
    baseline = fit_baseline(train_df)
    models = fit_quantile_models(train_df)
    metrics = evaluate(models, baseline, test_df)
    version = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    published = frame["published_at"]
    metadata = {
        "version": version,
        "data_source": data_source,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_videos": n_videos,
        "n_rows": int(len(frame)),
        "train_window": [str(published.min()), str(published.max())],
        "metrics": metrics,
        "horizon_hours": config.HORIZON_HOURS,
        "model_type": "HistGradientBoostingRegressor quantile (q10/q50/q90) on log view growth",
        "features": FEATURES,
        "sklearn_version": sklearn.__version__,
    }
    if data_source == "synthetic":
        metadata["warning"] = ("Bootstrap model trained on SIMULATED data. Forecasts demonstrate the pipeline "
                               "but are not grounded in real YouTube behaviour yet.")

    gate_ok = metrics["improvement_vs_baseline"] >= config.MIN_IMPROVEMENT_VS_BASELINE
    result = {"promoted": False, "version": version, "metrics": metrics}
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        joblib.dump({"models": models, "baseline": baseline}, stage / "model.joblib", compress=3)
        (stage / "metadata.json").write_text(json.dumps(metadata, indent=2))
        frame[FEATURES].sample(min(3000, len(frame)), random_state=17).to_parquet(stage / "reference.parquet")
        run_id = log_to_mlflow({"version": version, "data_source": data_source, "n_videos": n_videos,
                                "promoted": gate_ok}, metrics, stage)
        if not gate_ok and not force:
            result["reason"] = (f"model improved only {metrics['improvement_vs_baseline']:.1%} over baseline "
                                f"(needs {config.MIN_IMPROVEMENT_VS_BASELINE:.0%}); keeping previous model")
            return result
        if run_id:
            metadata["mlflow_run_id"] = run_id
            (stage / "metadata.json").write_text(json.dumps(metadata, indent=2))
        out_dir.mkdir(parents=True, exist_ok=True)
        for f in ("model.joblib", "metadata.json", "reference.parquet"):
            shutil.copy2(stage / f, out_dir / f)
    result["promoted"] = True
    return result


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["synthetic", "real"], required=True)
    parser.add_argument("--data-dir", type=Path, default=config.PROJECT_DIR / "data")
    parser.add_argument("--out-dir", type=Path, default=config.MODEL_DIR)
    parser.add_argument("--force", action="store_true", help="promote even if the quality gate fails")
    args = parser.parse_args(argv)

    if args.source == "synthetic":
        videos, snapshots = synthetic.generate()
    else:
        videos, _channels, snapshots = storage.load_tables(args.data_dir)
    result = train(videos, snapshots, args.source, args.out_dir, force=args.force)
    print(json.dumps(result, indent=2, default=str))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as fh:
            fh.write(f"## Training ({args.source})\n\n```json\n{json.dumps(result, indent=2, default=str)}\n```\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
