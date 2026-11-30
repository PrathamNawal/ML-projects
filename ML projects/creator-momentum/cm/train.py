"""Train, evaluate, gate and register the Creator Momentum model.

Usage:
  python -m cm.train --source synthetic            # bootstrap model
  python -m cm.train --source real --data-dir data # real collected data

Design (see docs/DECISIONS.md, ADRs 16-20):
  * Data is validated first; corrupted series are dropped and reported.
  * Splits are by VIDEO and by TIME: fit (oldest 70%) / calibrate (next 15%) / test (newest 15%).
    No video ever appears on both sides of a split.
  * Early stopping uses the calibration videos (never random rows of the training videos).
  * Each video carries total weight 1, however many snapshots it contributed.
  * The 80% range is conformalised per age bucket on the calibration videos.
  * The release gate compares the challenger with the deployed champion on the same test videos.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import subprocess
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

from . import config, scorecard, storage, synthetic
from .dataset import attach_channel_recent, build_training_frame, channel_table, validate, video_outcomes
from .features import CATEGORICAL, FEATURES
from .model import AGE_BUCKETS, MomentumModel, age_bucket

log = logging.getLogger("cm.train")

SPLIT = (0.70, 0.15, 0.15)     # fit / calibrate / test, by video publish time
INTERVAL_LEVEL = 0.80
MIN_SLICE_VIDEOS = 30
MAX_DROP_RATE = 0.20
COVERAGE_BAND = (0.72, 0.88)
CHAMPION_SLICE_TOLERANCE = 1.05


# --- Splits ------------------------------------------------------------------------------
def time_split(frame: pd.DataFrame, fractions=SPLIT) -> tuple[pd.DataFrame, ...]:
    order = frame.groupby("video_id")["published_at"].first().sort_values()
    n = len(order)
    cuts = np.cumsum([int(n * f) for f in fractions[:-1]])
    groups = np.split(order.index.to_numpy(), cuts)
    return tuple(frame[frame["video_id"].isin(set(g))] for g in groups)


# --- Baseline ------------------------------------------------------------------------------
def fit_baseline(train: pd.DataFrame) -> dict:
    keys = [f"{b}|{s}" for b, s in zip(age_bucket(train["age_hours"].to_numpy()), train["is_short"].astype(int))]
    table = pd.Series(train["target"].to_numpy()).groupby(pd.Series(keys)).median().to_dict()
    return {"table": {k: float(v) for k, v in table.items()}, "global": float(train["target"].median())}


def predict_baseline(baseline: dict, frame: pd.DataFrame) -> np.ndarray:
    keys = [f"{b}|{s}" for b, s in zip(age_bucket(frame["age_hours"].to_numpy()), frame["is_short"].astype(int))]
    return np.array([baseline["table"].get(k, baseline["global"]) for k in keys])


# --- Fitting ---------------------------------------------------------------------------------
def _xyw(df: pd.DataFrame, features: list[str]):
    return df[features].to_numpy(dtype=float), df["target"].to_numpy(dtype=float), df["weight"].to_numpy(dtype=float)


def _pinball(y, p, q, w) -> float:
    d = y - p
    return float(np.average(np.maximum(q * d, (q - 1) * d), weights=w))


def _new_model(q: float, max_iter: int, warm_start: bool) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=q, max_iter=max_iter, learning_rate=0.06, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, categorical_features=[f in CATEGORICAL for f in FEATURES],
        early_stopping=False, warm_start=warm_start, random_state=17,
    )


def fit_quantile(q: float, fit_df: pd.DataFrame, stop_df: pd.DataFrame, step: int = 25, cap: int = 600,
                 patience: int = 3) -> tuple[HistGradientBoostingRegressor, int]:
    """Grow trees in steps; stop when pinball loss on the (later-in-time) stop set stops improving."""
    Xf, yf, wf = _xyw(fit_df, FEATURES)
    Xs, ys, ws = _xyw(stop_df, FEATURES)
    model = _new_model(q, step, warm_start=True)
    best_loss, best_iter, bad, it = np.inf, step, 0, step
    while it <= cap:
        model.set_params(max_iter=it)
        model.fit(Xf, yf, sample_weight=wf)
        loss = _pinball(ys, model.predict(Xs), q, ws)
        if loss < best_loss - 1e-7:
            best_loss, best_iter, bad = loss, it, 0
        else:
            bad += 1
            if bad >= patience:
                break
        it += step
    final = _new_model(q, best_iter, warm_start=False).fit(Xf, yf, sample_weight=wf)
    log.info("q=%.1f: %d trees (stop-set pinball %.4f)", q, best_iter, best_loss)
    return final, best_iter


def conformal_offsets(models: dict, calib: pd.DataFrame) -> dict:
    """Split-conformal (CQR) offsets so that [q10 - o, q90 + o] covers ~80% per age bucket."""
    X, y, _ = _xyw(calib, FEATURES)
    scores = np.maximum(models["0.1"].predict(X) - y, y - models["0.9"].predict(X))

    def quantile(e: np.ndarray) -> float:
        n = len(e)
        return float(np.quantile(e, min(1.0, np.ceil((n + 1) * INTERVAL_LEVEL) / n), method="higher"))

    offsets = {"all": quantile(scores)}
    buckets = age_bucket(calib["age_hours"].to_numpy())
    for b in np.unique(buckets):
        sel = buckets == b
        if sel.sum() >= 50:
            offsets[str(int(b))] = quantile(scores[sel])
    return offsets


# --- Evaluation ------------------------------------------------------------------------------
def _bucket_label(b: int) -> str:
    edges = [0] + AGE_BUCKETS + [np.inf]
    return f"{edges[b]:g}-{edges[b + 1]:g}h"


def _size_bucket(log_subs: np.ndarray) -> np.ndarray:
    subs = np.expm1(log_subs)
    return np.where(np.isnan(subs), "unknown", np.where(subs < 1e5, "<100k", np.where(subs < 1e6, "100k-1M", ">1M")))


def evaluate(model: MomentumModel, baseline: dict, test: pd.DataFrame, n_boot: int = 200, seed: int = 17) -> dict:
    X = test.reindex(columns=model.features).to_numpy(dtype=float)
    y = test["target"].to_numpy(dtype=float)
    w = test["weight"].to_numpy(dtype=float)
    pred = model.predict_growth(X)
    base = predict_baseline(baseline, test)
    err_m, err_b = np.abs(pred[:, 1] - y), np.abs(base - y)
    mae_m, mae_b = float(np.average(err_m, weights=w)), float(np.average(err_b, weights=w))
    inside = ((y >= pred[:, 0]) & (y <= pred[:, 2])).astype(float)

    log_views = test["log_views"].to_numpy(dtype=float)
    true_final, pred_final = np.expm1(log_views + y), np.expm1(log_views + pred[:, 1])
    df = pd.DataFrame({"video": test["video_id"].to_numpy(), "w": w, "em": err_m * w, "eb": err_b * w,
                       "ape": np.abs(pred_final - true_final) / np.maximum(true_final, 1.0)})
    per_video = df.groupby("video").agg(em=("em", "sum"), eb=("eb", "sum"), w=("w", "sum"), ape=("ape", "mean"))

    # Bootstrap over videos for a confidence interval on the improvement.
    rng = np.random.default_rng(seed)
    idx = np.arange(len(per_video))
    boots = []
    for _ in range(n_boot):
        s = per_video.iloc[rng.choice(idx, len(idx), replace=True)]
        boots.append(1 - s["em"].sum() / s["eb"].sum())

    # Slices.
    slices: dict[str, dict] = {}
    groups = {
        "format": np.where(test["is_short"].to_numpy() > 0, "short", "long"),
        "age": np.array([_bucket_label(b) for b in age_bucket(test["age_hours"].to_numpy())]),
        "channel_size": _size_bucket(test["log_subs"].to_numpy(dtype=float)),
        "category": test["category_id"].fillna(-1).astype(int).astype(str).to_numpy(),
        "baseline": np.where(test["has_recent_baseline"].to_numpy(dtype=bool), "recent_median", "lifetime"),
    }
    worst = 1.0
    for dim, labels in groups.items():
        for lab in pd.unique(labels):
            sel = labels == lab
            vids = test["video_id"].to_numpy()[sel]
            n_videos = len(set(vids))
            if n_videos < 5:
                continue
            s_mae = float(np.average(err_m[sel], weights=w[sel]))
            slices[f"{dim}={lab}"] = {"videos": n_videos, "mae_model": round(s_mae, 4),
                                      "mae_baseline": round(float(np.average(err_b[sel], weights=w[sel])), 4)}
            s_base = float(np.average(err_b[sel], weights=w[sel]))
            # Scale-free: how much worse is the model-vs-baseline error ratio in this slice than overall?
            # (Raw MAE differs across slices by difficulty, e.g. 2h-old videos have more growth left.)
            if n_videos >= MIN_SLICE_VIDEOS and mae_m > 0 and s_base > 0 and mae_b > 0:
                worst = max(worst, (s_mae / s_base) / (mae_m / mae_b))

    return {
        "mae_log_growth_model": round(mae_m, 4),
        "mae_log_growth_baseline": round(mae_b, 4),
        "improvement_vs_baseline": round(1 - mae_m / mae_b, 4) if mae_b > 0 else 0.0,
        "improvement_ci90": [round(float(np.percentile(boots, 5)), 4), round(float(np.percentile(boots, 95)), 4)],
        "median_ape_day7_views": round(float(per_video["ape"].median()), 4),
        "coverage_80pct_interval": round(float(np.average(inside, weights=w)), 4),
        "spearman_day7_views": round(float(spearmanr(pred_final, true_final).statistic), 4),
        "worst_slice_error_ratio": round(worst, 3),
        "test_rows": int(len(test)),
        "test_videos": int(test["video_id"].nunique()),
        "slices": slices,
        "product": product_metrics(test, pred[:, 1]),
    }


def product_metrics(test: pd.DataFrame, pred_mid: np.ndarray) -> dict:
    """How well breakout ranking (what rising_videos shows) works, one observation per video (~24h old)."""
    df = test.assign(pred=pred_mid, dist=(test["age_hours"] - 24).abs())
    df = df[(df["age_hours"] >= 6) & (df["age_hours"] <= 72)]
    if df.empty:
        return {"videos": 0}
    df = df.loc[df.groupby("video_id")["dist"].idxmin()]
    recent = np.expm1(df["log_channel_recent_median"].to_numpy(dtype=float))
    lifetime = np.expm1(df["log_channel_avg_views"].to_numpy(dtype=float))
    base = np.where(np.isnan(recent), lifetime, recent)
    ok = np.isfinite(base) & (base > 0)
    df, base = df[ok], base[ok]
    if len(df) < 10:
        return {"videos": int(len(df))}
    true_ratio = np.expm1(df["final_log_views"].to_numpy()) / base
    pred_ratio = np.expm1(df["log_views"].to_numpy() + df["pred"].to_numpy()) / base
    k = max(1, int(0.1 * len(df)))
    top_pred, top_true = set(np.argsort(-pred_ratio)[:k]), set(np.argsort(-true_ratio)[:k])
    called, actual = pred_ratio >= 3, true_ratio >= 3
    return {
        "videos": int(len(df)),
        "top_decile_precision": round(len(top_pred & top_true) / k, 4),
        "breakout_precision": round(float(actual[called].mean()), 4) if called.any() else None,
        "breakout_recall": round(float(called[actual].mean()), 4) if actual.any() else None,
        "breakout_rank_spearman": round(float(spearmanr(pred_ratio, true_ratio).statistic), 4),
    }


def backtest(frame: pd.DataFrame, n_trees: int, folds=(0.55, 0.70, 0.85), horizon: float = 0.15) -> dict:
    """Rolling-origin check: train on everything before a cut, test on the next slice of time."""
    order = frame.groupby("video_id")["published_at"].first().sort_values().index.to_numpy()
    n, out = len(order), []
    for f in folds:
        tr_ids, te_ids = set(order[: int(n * f)]), set(order[int(n * f): int(n * min(f + horizon, 1.0))])
        tr, te = frame[frame["video_id"].isin(tr_ids)], frame[frame["video_id"].isin(te_ids)]
        if te["video_id"].nunique() < 20:
            continue
        Xt, yt, wt = _xyw(tr, FEATURES)
        Xe, ye, we = _xyw(te, FEATURES)
        m = _new_model(0.5, n_trees, warm_start=False).fit(Xt, yt, sample_weight=wt)
        b = fit_baseline(tr)
        mae_m = np.average(np.abs(m.predict(Xe) - ye), weights=we)
        mae_b = np.average(np.abs(predict_baseline(b, te) - ye), weights=we)
        out.append({"train_videos": len(tr_ids), "test_videos": len(te_ids),
                    "improvement_vs_baseline": round(float(1 - mae_m / mae_b), 4)})
    imps = [f["improvement_vs_baseline"] for f in out]
    return {"folds": out, "mean_improvement": round(float(np.mean(imps)), 4) if imps else None,
            "min_improvement": round(float(np.min(imps)), 4) if imps else None}


# --- Gate ------------------------------------------------------------------------------------
def release_gate(challenger: dict, champion: dict | None, validation: dict, data_source: str) -> list[dict]:
    checks = [
        {"name": "beats_baseline", "passed": challenger["improvement_vs_baseline"] >= config.MIN_IMPROVEMENT_VS_BASELINE,
         "detail": f"{challenger['improvement_vs_baseline']:.1%} (needs {config.MIN_IMPROVEMENT_VS_BASELINE:.0%})"},
        {"name": "calibrated_interval",
         "passed": COVERAGE_BAND[0] <= challenger["coverage_80pct_interval"] <= COVERAGE_BAND[1],
         "detail": f"coverage {challenger['coverage_80pct_interval']:.1%} (band {COVERAGE_BAND[0]:.0%}-{COVERAGE_BAND[1]:.0%})"},
        {"name": "data_quality", "passed": (validation.get("drop_rate") or 0) <= MAX_DROP_RATE,
         "detail": f"drop rate {validation.get('drop_rate', 0):.1%} (max {MAX_DROP_RATE:.0%})"},
    ]
    if champion is None:
        checks.append({"name": "no_regression_vs_champion", "passed": True,
                       "detail": "no real-data champion to compare against"})
        return checks
    checks.append({"name": "no_regression_vs_champion",
                   "passed": challenger["mae_log_growth_model"] <= champion["mae_log_growth_model"] + 1e-9,
                   "detail": f"MAE {challenger['mae_log_growth_model']} vs champion {champion['mae_log_growth_model']}"})
    regressions = [
        name for name, s in challenger["slices"].items()
        if s["videos"] >= MIN_SLICE_VIDEOS and name in champion["slices"]
        and s["mae_model"] > champion["slices"][name]["mae_model"] * CHAMPION_SLICE_TOLERANCE
    ]
    checks.append({"name": "no_slice_regression", "passed": not regressions,
                   "detail": "none" if not regressions else ", ".join(regressions)})
    return checks


# --- Reproducibility --------------------------------------------------------------------------
def manifest(data_dir: Path | None) -> dict:
    files = {}
    if data_dir and data_dir.exists():
        for p in sorted(data_dir.glob("*.parquet")):
            files[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    sha = os.environ.get("GITHUB_SHA")
    if not sha:
        try:
            sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                 cwd=config.PROJECT_DIR).stdout.strip() or None
        except Exception:  # noqa: BLE001
            sha = None
    fingerprint = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:16] if files else None
    return {"code_sha": sha, "data_fingerprint": fingerprint, "data_files": len(files), "files": files,
            "config": {"split": SPLIT, "interval_level": INTERVAL_LEVEL, "horizon_hours": config.HORIZON_HOURS,
                       "label_window_hours": config.LABEL_WINDOW_HOURS}}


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
            mlflow.log_params({k: v for k, v in params.items() if isinstance(v, (str, int, float, bool))})
            mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float)) and v is not None})
            mlflow.log_artifacts(str(artifact_dir), artifact_path="model_bundle")
            return run.info.run_id
    except Exception as exc:  # noqa: BLE001 - tracking must never block training
        log.warning("MLflow logging skipped: %s", exc)
        return None


# --- Orchestration -----------------------------------------------------------------------------
def train(videos: pd.DataFrame, snapshots: pd.DataFrame, data_source: str, out_dir: Path,
          force: bool = False, data_dir: Path | None = None) -> dict:
    videos, snapshots, validation = validate(videos, snapshots)
    outcomes = attach_channel_recent(video_outcomes(videos, snapshots))
    frame = build_training_frame(videos, snapshots, outcomes=outcomes)
    foundation = scorecard.foundation_metrics(videos, snapshots, outcomes, validation)
    n_videos = int(frame["video_id"].nunique()) if not frame.empty else 0
    if n_videos < (200 if data_source == "synthetic" else config.MIN_LABELLED_VIDEOS):
        return {"promoted": False, "reason": f"only {n_videos} labelled videos",
                "validation": validation, "foundation": foundation}

    champion_model = None
    if (out_dir / "metadata.json").exists():
        prev = json.loads((out_dir / "metadata.json").read_text())
        if prev.get("data_source") == "real" and data_source == "synthetic" and not force:
            return {"promoted": False, "reason": "refusing to replace a real-data model with a synthetic one"}
        if prev.get("data_source") == "real":
            try:
                champion_model = MomentumModel.load(out_dir)
            except Exception as exc:  # noqa: BLE001
                log.warning("champion could not be loaded (%s); comparing against baseline only", exc)

    fit_df, calib_df, test_df = time_split(frame)
    baseline = fit_baseline(fit_df)
    models, trees = {}, {}
    for q in config.QUANTILES:
        models[str(q)], trees[str(q)] = fit_quantile(q, fit_df, calib_df)
    calibration = conformal_offsets(models, calib_df)
    bundle = {"models": models, "baseline": baseline, "features": FEATURES, "calibration": calibration,
              "channels": channel_table(outcomes)}
    version = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    lite_meta = {"version": version, "sklearn_version": sklearn.__version__}
    challenger = MomentumModel(bundle, lite_meta)
    metrics = evaluate(challenger, baseline, test_df)
    metrics["backtest"] = backtest(pd.concat([fit_df, calib_df, test_df]), trees["0.5"])
    champion_metrics = evaluate(champion_model, baseline, test_df) if champion_model else None
    gate = release_gate(metrics, champion_metrics, validation, data_source)
    scored = scorecard.card({**foundation, **scorecard.model_metrics(metrics)})

    metadata = {
        "version": version,
        "data_source": data_source,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_videos": n_videos,
        "n_rows": int(len(frame)),
        "train_window": [str(frame["published_at"].min()), str(frame["published_at"].max())],
        "metrics": metrics,
        "champion_metrics": {k: champion_metrics[k] for k in ("mae_log_growth_model", "coverage_80pct_interval")}
                            if champion_metrics else None,
        "gate": gate,
        "validation": validation,
        "scorecard": scored,
        "recommendation": scorecard.recommendation(scored),
        "calibration": calibration,
        "trees": trees,
        "horizon_hours": config.HORIZON_HOURS,
        "model_type": "HistGradientBoosting quantile (q10/q50/q90) on log view growth, conformalised 80% interval",
        "features": FEATURES,
        "sklearn_version": sklearn.__version__,
        "manifest": manifest(data_dir),
    }
    if data_source == "synthetic":
        metadata["warning"] = ("Bootstrap model trained on SIMULATED data. Forecasts demonstrate the pipeline "
                               "but are not grounded in real YouTube behaviour yet.")

    passed = all(c["passed"] for c in gate)
    result = {"promoted": False, "version": version, "gate": gate, "metrics": metrics,
              "scorecard": scored, "recommendation": metadata["recommendation"]}
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        joblib.dump(bundle, stage / "model.joblib", compress=3)
        frame[FEATURES].sample(min(3000, len(frame)), random_state=17).to_parquet(stage / "reference.parquet")
        (stage / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
        flat = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
        flat.update({f"foundation_{k}": v for k, v in foundation.items() if isinstance(v, (int, float))})
        run_id = log_to_mlflow({"version": version, "data_source": data_source, "n_videos": n_videos,
                                "promoted": passed or force}, flat, stage)
        if not passed and not force:
            result["reason"] = "release gate failed: " + ", ".join(c["name"] for c in gate if not c["passed"])
            return result
        if run_id:
            metadata["mlflow_run_id"] = run_id
            (stage / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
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
    parser.add_argument("--force", action="store_true", help="promote even if the release gate fails")
    args = parser.parse_args(argv)

    if args.source == "synthetic":
        videos, snapshots = synthetic.generate()
        data_dir = None
    else:
        videos, _channels, snapshots = storage.load_tables(args.data_dir)
        data_dir = args.data_dir
    result = train(videos, snapshots, args.source, args.out_dir, force=args.force, data_dir=data_dir)
    summary = {k: v for k, v in result.items() if k not in ("metrics", "scorecard")}
    print(json.dumps(summary, indent=2, default=str))
    step = os.environ.get("GITHUB_STEP_SUMMARY")
    if step:
        with open(step, "a") as fh:
            fh.write(f"## Training ({args.source}) — {'PROMOTED' if result.get('promoted') else 'not promoted'}\n\n")
            scored = result.get("scorecard") or scorecard.card(result.get("foundation") or {})
            if scored:
                fh.write(scorecard.markdown(scored, "Foundation scorecard") + "\n")
            fh.write(f"```json\n{json.dumps(summary, indent=2, default=str)}\n```\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
