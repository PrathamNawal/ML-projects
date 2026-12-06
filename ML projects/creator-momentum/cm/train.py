"""Train, evaluate, gate and register the Creator Momentum model.

Usage:
  python -m cm.train --source synthetic            # bootstrap model
  python -m cm.train --source real --data-dir data # real collected data

Design (see docs/DECISIONS.md, ADRs 16-23):
  * Data is validated first; corrupted series are dropped and reported.
  * Multi-horizon training: the model learns growth from age a to ANY later age T from every pair of
    real snapshots of the same video (target_age is a feature). Day-7 = target_age 168.
  * Two modes:
      day7   - enough day-7 labels: splits by publish time of labelled videos; training pairs must have
               been observed BEFORE the calibration/test videos were published (no calendar leakage);
               release gate on held-out day-7 accuracy vs baseline and vs the deployed champion.
      shadow - not enough day-7 labels yet (first week of real data): train on real pairs, report
               accuracy per horizon on held-out newer videos, save a candidate, never deploy.
  * Early stopping and conformal calibration use later-in-time videos only.
  * Each video carries total weight 1, however many snapshots/pairs it contributed.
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
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

from . import config, scorecard, storage, synthetic
from .dataset import (attach_channel_recent, build_pair_frame, build_training_frame, channel_table,
                      validate, video_outcomes)
from .features import CATEGORICAL, FEATURES, HORIZON_FEATURES, MODEL_FEATURES
from .model import AGE_BUCKETS, HORIZON_BUCKETS, MomentumModel, age_bucket
from .model import horizon_bucket as _horizon_bucket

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


def _fittable(X: np.ndarray) -> np.ndarray:
    """scikit-learn's binning fails on a column with no observed values. Early real data has such columns
    (e.g. the channel recent-median features before any video reaches day 7). A constant column is
    never split on, so serving (where the value may be present or NaN) is unaffected."""
    empty = np.all(np.isnan(X), axis=0)
    if empty.any():
        X = X.copy()
        X[:, empty] = 0.0
    return X


def unavailable_features(df: pd.DataFrame) -> list[str]:
    return [f for f in MODEL_FEATURES if f in df and df[f].isna().all()]


def _pinball(y, p, q, w) -> float:
    d = y - p
    return float(np.average(np.maximum(q * d, (q - 1) * d), weights=w))


def _new_model(q: float, max_iter: int, warm_start: bool) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=q, max_iter=max_iter, learning_rate=0.06, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, categorical_features=[f in CATEGORICAL for f in MODEL_FEATURES],
        # Growth can only increase with the horizon: enforce it in the trees, not just afterwards.
        monotonic_cst=[1 if f in HORIZON_FEATURES else 0 for f in MODEL_FEATURES],
        early_stopping=False, warm_start=warm_start, random_state=17,
    )


def fit_quantile(q: float, fit_df: pd.DataFrame, stop_df: pd.DataFrame, step: int = 25, cap: int = 600,
                 patience: int = 3) -> tuple[HistGradientBoostingRegressor, int]:
    """Grow trees in steps; stop when pinball loss on the (later-in-time) stop set stops improving."""
    Xf, yf, wf = _xyw(fit_df, MODEL_FEATURES)
    Xf = _fittable(Xf)
    Xs, ys, ws = _xyw(stop_df, MODEL_FEATURES)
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
    """Split-conformal (CQR) offsets so [q10 - o, q90 + o] covers ~80%.

    Keyed by "<age bucket>|<horizon bucket>" (horizon = target age - observation age), with fallbacks to
    the age bucket alone and to "all". Short horizons need very different widths than day-7, so the
    trajectory gets honest ranges at every checkpoint, not just at day 7.
    """
    X, y, _ = _xyw(calib, MODEL_FEATURES)
    scores = np.maximum(models["0.1"].predict(X) - y, y - models["0.9"].predict(X))

    def quantile(e: np.ndarray) -> float:
        n = len(e)
        return float(np.quantile(e, min(1.0, np.ceil((n + 1) * INTERVAL_LEVEL) / n), method="higher"))

    ages = age_bucket(calib["age_hours"].to_numpy())
    hors = _horizon_bucket(calib["target_age_hours"].to_numpy() - calib["age_hours"].to_numpy())
    offsets = {"all": quantile(scores)}
    for b in np.unique(ages):
        sel = ages == b
        if sel.sum() >= 50:
            offsets[str(int(b))] = quantile(scores[sel])
        for h in np.unique(hors[sel]):
            cell = sel & (hors == h)
            if cell.sum() >= 50:
                offsets[f"{int(b)}|{int(h)}"] = quantile(scores[cell])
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


def fit_pair_baseline(pairs: pd.DataFrame) -> dict:
    """Median growth per (age bucket x horizon bucket x format): what you'd guess with no model."""
    keys = [f"{a}|{h}|{s}" for a, h, s in zip(age_bucket(pairs["age_hours"].to_numpy()),
                                               _horizon_bucket(pairs["horizon_hours"].to_numpy()),
                                               pairs["is_short"].astype(int))]
    table = pd.Series(pairs["target"].to_numpy()).groupby(pd.Series(keys)).median().to_dict()
    return {"table": {k: float(v) for k, v in table.items()}, "global": float(pairs["target"].median())}


def predict_pair_baseline(baseline: dict, pairs: pd.DataFrame) -> np.ndarray:
    keys = [f"{a}|{h}|{s}" for a, h, s in zip(age_bucket(pairs["age_hours"].to_numpy()),
                                               _horizon_bucket(pairs["horizon_hours"].to_numpy()),
                                               pairs["is_short"].astype(int))]
    return np.array([baseline["table"].get(k, baseline["global"]) for k in keys])


def evaluate_horizons(model: MomentumModel, baseline: dict, pairs: pd.DataFrame) -> dict:
    """Accuracy on real view-over-time pairs, overall and per horizon (available before day-7 labels)."""
    if pairs.empty:
        return {"pairs": 0}
    X = pairs.reindex(columns=model.features).to_numpy(dtype=float)
    y, w = pairs["target"].to_numpy(dtype=float), pairs["weight"].to_numpy(dtype=float)
    pred = model.predict_growth(X)
    err_m, err_b = np.abs(pred[:, 1] - y), np.abs(predict_pair_baseline(baseline, pairs) - y)
    inside = ((y >= pred[:, 0]) & (y <= pred[:, 2])).astype(float)
    out = {"pairs": int(len(pairs)), "videos": int(pairs["video_id"].nunique()),
           "mae_model": round(float(np.average(err_m, weights=w)), 4),
           "mae_baseline": round(float(np.average(err_b, weights=w)), 4),
           "coverage_80pct_interval": round(float(np.average(inside, weights=w)), 4), "by_horizon": {}}
    out["improvement_vs_baseline"] = round(1 - out["mae_model"] / out["mae_baseline"], 4) if out["mae_baseline"] else 0.0
    labels = ["<=24h", "24-72h", ">72h"]
    for b, lab in enumerate(labels):
        sel = _horizon_bucket(pairs["horizon_hours"].to_numpy()) == b
        if sel.sum() == 0:
            continue
        mm, mb = float(np.average(err_m[sel], weights=w[sel])), float(np.average(err_b[sel], weights=w[sel]))
        out["by_horizon"][lab] = {"pairs": int(sel.sum()), "mae_model": round(mm, 4), "mae_baseline": round(mb, 4),
                                  "improvement_vs_baseline": round(1 - mm / mb, 4) if mb else 0.0,
                                  "coverage_80pct_interval": round(float(np.average(inside[sel], weights=w[sel])), 4)}
    out["max_target_age_seen_hours"] = round(float(pairs["target_age_hours"].max()), 1)
    return out


def backtest(pairs: pd.DataFrame, day7: pd.DataFrame | None, n_trees: int, folds=(0.55, 0.70, 0.85),
             horizon: float = 0.15) -> dict:
    """Rolling-origin check. Train a median model on pairs observed before each cut; test on the next
    slice of videos (day-7 rows when available, otherwise long-horizon pairs)."""
    use_day7 = day7 is not None and not day7.empty
    target = day7 if use_day7 else pairs[pairs["target_age_hours"] >= 96]
    order = target.groupby("video_id")["published_at"].first().sort_values()
    n, out = len(order), []
    for f in folds:
        te_ids = set(order.index[int(n * f): int(n * min(f + horizon, 1.0))])
        if len(te_ids) < 20:
            continue
        cut = order.iloc[int(n * f)]
        tr = pairs[(pairs["target_observed_at"] < fit_cutoff(cut)) & ~pairs["video_id"].isin(te_ids)]
        te = target[target["video_id"].isin(te_ids)]
        if tr["video_id"].nunique() < 50:
            continue
        Xt, yt, wt = _xyw(tr, MODEL_FEATURES)
        Xt = _fittable(Xt)
        Xe, ye, we = _xyw(te, MODEL_FEATURES)
        m = _new_model(0.5, n_trees, warm_start=False).fit(Xt, yt, sample_weight=wt)
        base = (predict_baseline(fit_baseline(day7[day7["published_at"] < cut]), te) if use_day7
                else predict_pair_baseline(fit_pair_baseline(tr), te))
        mae_m = np.average(np.abs(m.predict(Xe) - ye), weights=we)
        mae_b = np.average(np.abs(base - ye), weights=we)
        out.append({"train_videos": int(tr["video_id"].nunique()), "test_videos": len(te_ids),
                    "improvement_vs_baseline": round(float(1 - mae_m / mae_b), 4)})
    imps = [f["improvement_vs_baseline"] for f in out]
    return {"target": "day7" if use_day7 else "pairs_target_age>=96h", "folds": out,
            "mean_improvement": round(float(np.mean(imps)), 4) if imps else None,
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
                       "detail": "no deployed model to compare against"})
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
MIN_CALIB_ROWS = 200
MIN_DAY7_TEST_VIDEOS = 100


def fit_cutoff(t_held_out: pd.Timestamp) -> pd.Timestamp:
    """Latest observation time a training target may have, given the first held-out video's publish time.
    Held-out videos are excluded by id; the embargo bounds how far training data may run past them in
    calendar time (see config.FIT_EMBARGO_HOURS)."""
    return t_held_out + timedelta(hours=config.FIT_EMBARGO_HOURS)


def _ids_by_time(frame: pd.DataFrame, fractions=SPLIT) -> list[set]:
    order = frame.groupby("video_id")["published_at"].first().sort_values()
    cuts = np.cumsum([int(len(order) * f) for f in fractions[:-1]])
    return [set(g) for g in np.split(order.index.to_numpy(), cuts)], order


def train(videos: pd.DataFrame, snapshots: pd.DataFrame, data_source: str, out_dir: Path,
          force: bool = False, data_dir: Path | None = None, candidate_dir: Path | None = None) -> dict:
    videos, snapshots, validation = validate(videos, snapshots)
    outcomes = attach_channel_recent(video_outcomes(videos, snapshots))
    day7 = build_training_frame(videos, snapshots, outcomes=outcomes)
    pairs = build_pair_frame(videos, snapshots, outcomes=outcomes)
    foundation = scorecard.foundation_metrics(videos, snapshots, outcomes, validation)
    n_day7 = int(day7["video_id"].nunique()) if not day7.empty else 0
    n_pair = int(pairs["video_id"].nunique()) if not pairs.empty else 0
    synthetic_run = data_source == "synthetic"
    data_summary = {"day7_labelled_videos": n_day7, "pair_videos": n_pair, "pairs": int(len(pairs))}
    if n_pair < (200 if synthetic_run else config.MIN_PAIR_VIDEOS):
        return {"promoted": False, "mode": "none", "reason": f"only {n_pair} videos with snapshot pairs",
                "data": data_summary, "validation": validation, "foundation": foundation}

    champion_model = None
    if (out_dir / "metadata.json").exists():
        prev = json.loads((out_dir / "metadata.json").read_text())
        if prev.get("data_source") == "real" and synthetic_run and not force:
            return {"promoted": False, "reason": "refusing to replace a real-data model with a synthetic one"}
        # A real-data challenger must beat whatever is deployed on the same held-out real videos,
        # including the synthetic bootstrap model (which can be worse than the baseline on real data).
        if prev.get("data_source") == "real" or not synthetic_run:
            try:
                champion_model = MomentumModel.load(out_dir)
            except Exception as exc:  # noqa: BLE001
                log.warning("champion could not be loaded (%s); comparing against baseline only", exc)

    mode = "day7" if n_day7 >= (200 if synthetic_run else config.MIN_LABELLED_VIDEOS) else "shadow"
    fit_pairs = None
    if mode == "day7":
        (fit_ids, cal_ids, test_ids), order = _ids_by_time(day7)
        t_cal = order[order.index.isin(cal_ids)].min()
        held_out = cal_ids | test_ids
        fit_pairs = pairs[(pairs["target_observed_at"] < fit_cutoff(t_cal)) & ~pairs["video_id"].isin(held_out)]
        min_fit = 50 if synthetic_run else config.MIN_FIT_VIDEOS
        if fit_pairs["video_id"].nunique() < min_fit:
            log.warning("day-7 fit set has %d videos before the embargo (need %d); training in shadow mode",
                        fit_pairs["video_id"].nunique(), min_fit)
            mode, fit_pairs = "shadow", None
    if mode == "day7":
        stop_rows = day7[day7["video_id"].isin(cal_ids)]
        cal_pairs = pairs[pairs["video_id"].isin(cal_ids)]
        if len(stop_rows) < MIN_CALIB_ROWS:
            stop_rows = cal_pairs
        cal_rows = pd.concat([day7[day7["video_id"].isin(cal_ids)], cal_pairs], ignore_index=True)
        test_day7 = day7[day7["video_id"].isin(test_ids)]
        test_pairs = pairs[pairs["video_id"].isin(test_ids)]
    else:
        (fit_ids, cal_ids, test_ids), order = _ids_by_time(pairs)
        fit_pairs = pairs[pairs["video_id"].isin(fit_ids)]
        cal_all = pairs[pairs["video_id"].isin(cal_ids)]
        stop_rows = cal_all[cal_all["target_age_hours"] >= 96]
        if len(stop_rows) < MIN_CALIB_ROWS:
            stop_rows = cal_all
        cal_rows = cal_all
        test_day7 = day7.iloc[0:0]
        test_pairs = pairs[pairs["video_id"].isin(test_ids)]

    models, trees = {}, {}
    for q in config.QUANTILES:
        models[str(q)], trees[str(q)] = fit_quantile(q, fit_pairs, stop_rows)
    calibration = conformal_offsets(models, cal_rows)
    bundle = {"models": models, "features": MODEL_FEATURES, "calibration": calibration,
              "channels": channel_table(outcomes), "pair_baseline": fit_pair_baseline(fit_pairs)}
    version = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    challenger = MomentumModel(bundle, {"version": version, "sklearn_version": sklearn.__version__})
    horizons = evaluate_horizons(challenger, bundle["pair_baseline"], test_pairs)

    metrics: dict = {"horizons": horizons}
    gate: list[dict] = []
    champion_metrics = None
    if mode == "day7" and test_day7["video_id"].nunique() >= (20 if synthetic_run else MIN_DAY7_TEST_VIDEOS):
        baseline = fit_baseline(day7[~day7["video_id"].isin(held_out)])
        bundle["baseline"] = baseline
        metrics.update(evaluate(challenger, baseline, test_day7))
        metrics["horizons"] = horizons
        champion_metrics = evaluate(champion_model, baseline, test_day7) if champion_model else None
        gate = release_gate(metrics, champion_metrics, validation, data_source)
    else:
        mode = "shadow"
        bundle["baseline"] = fit_pair_baseline(fit_pairs)
        gate = [{"name": "day7_labels_available", "passed": False,
                 "detail": f"{n_day7} day-7 labelled videos (need {config.MIN_LABELLED_VIDEOS}); shadow model only"}]
    metrics["backtest"] = backtest(pairs, day7 if mode == "day7" else None, trees["0.5"])
    scored = scorecard.card({**foundation, **scorecard.model_metrics(metrics)})

    metadata = {
        "version": version,
        "data_source": data_source,
        "mode": mode,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_videos": n_pair,
        "n_rows": int(len(fit_pairs)),
        "data": data_summary,
        "train_window": [str(pairs["published_at"].min()), str(pairs["published_at"].max())],
        "metrics": metrics,
        "champion_metrics": {**{k: champion_metrics[k] for k in
                                ("mae_log_growth_model", "improvement_vs_baseline", "coverage_80pct_interval",
                                 "median_ape_day7_views", "spearman_day7_views", "product")},
                             "version": champion_model.metadata.get("version"),
                             "data_source": champion_model.metadata.get("data_source")}
                            if champion_metrics else None,
        "gate": gate,
        "validation": validation,
        "scorecard": scored,
        "recommendation": scorecard.recommendation(scored),
        "calibration": calibration,
        "trees": trees,
        "horizon_hours": config.HORIZON_HOURS,
        "model_type": ("HistGradientBoosting quantile (q10/q50/q90), multi-horizon log view growth from real "
                       "snapshot pairs, conformalised 80% interval"),
        "features": MODEL_FEATURES,
        "features_unavailable_in_training": unavailable_features(fit_pairs),
        "sklearn_version": sklearn.__version__,
        "manifest": manifest(data_dir),
    }
    if synthetic_run:
        metadata["warning"] = ("Bootstrap model trained on SIMULATED data. Forecasts demonstrate the pipeline "
                               "but are not grounded in real YouTube behaviour yet.")

    passed = mode == "day7" and all(c["passed"] for c in gate)
    result = {"promoted": False, "mode": mode, "version": version, "data": data_summary, "gate": gate,
              "metrics": metrics, "scorecard": scored, "recommendation": metadata["recommendation"]}
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        joblib.dump(bundle, stage / "model.joblib", compress=3)
        ref = day7 if len(day7) >= 500 else pairs
        ref[FEATURES].sample(min(3000, len(ref)), random_state=17).to_parquet(stage / "reference.parquet")
        (stage / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
        flat = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
        flat.update({f"horizon_{k}": v for k, v in horizons.items() if isinstance(v, (int, float))})
        flat.update({f"foundation_{k}": v for k, v in foundation.items() if isinstance(v, (int, float))})
        run_id = log_to_mlflow({"version": version, "data_source": data_source, "mode": mode,
                                "n_videos": n_pair, "promoted": passed or force}, flat, stage)
        if run_id:
            metadata["mlflow_run_id"] = run_id
            (stage / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
        if candidate_dir is not None:  # always keep the latest candidate for inspection (gitignored)
            if candidate_dir.exists():
                shutil.rmtree(candidate_dir)
            shutil.copytree(stage, candidate_dir)
        if not (passed or (force and mode == "day7")):
            result["reason"] = ("shadow mode: real-data model trained and evaluated per horizon; release waits "
                                "for day-7 labels" if mode == "shadow" else
                                "release gate failed: " + ", ".join(c["name"] for c in gate if not c["passed"]))
            return result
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
    parser.add_argument("--candidate-dir", type=Path, default=config.PROJECT_DIR / "models" / "candidate")
    parser.add_argument("--force", action="store_true", help="promote even if the release gate fails")
    args = parser.parse_args(argv)

    if args.source == "synthetic":
        videos, snapshots = synthetic.generate()
        data_dir = None
    else:
        videos, _channels, snapshots = storage.load_tables(args.data_dir)
        data_dir = args.data_dir
    result = train(videos, snapshots, args.source, args.out_dir, force=args.force, data_dir=data_dir,
                   candidate_dir=args.candidate_dir)
    summary = {k: v for k, v in result.items() if k not in ("metrics", "scorecard")}
    if "metrics" in result:
        summary["horizons"] = result["metrics"].get("horizons")
        summary["headline"] = {k: result["metrics"].get(k) for k in
                               ("improvement_vs_baseline", "improvement_ci90", "coverage_80pct_interval",
                                "median_ape_day7_views", "worst_slice_error_ratio") if k in result["metrics"]}
        summary["backtest"] = result["metrics"].get("backtest")
    print(json.dumps(summary, indent=2, default=str))
    step = os.environ.get("GITHUB_STEP_SUMMARY")
    if step:
        with open(step, "a") as fh:
            status = "PROMOTED" if result.get("promoted") else f"not promoted ({result.get('mode', 'n/a')} mode)"
            fh.write(f"## Training ({args.source}) — {status}\n\n")
            scored = result.get("scorecard") or scorecard.card(result.get("foundation") or {})
            if scored:
                fh.write(scorecard.markdown(scored, "Foundation scorecard") + "\n")
            fh.write(f"```json\n{json.dumps(summary, indent=2, default=str)}\n```\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
