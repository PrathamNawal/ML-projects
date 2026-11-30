"""Load a trained model bundle and turn observations into calibrated forecasts.

Bundle (models/current/model.joblib):
  models       {"0.1"|"0.5"|"0.9": fitted regressor}  (log-growth quantiles)
  baseline     median-growth table used by the release gate
  features     ordered feature names the models were trained on
  calibration  conformal offsets per age bucket (widen/narrow the q10-q90 band)
  channels     channel_id -> {"short"|"long": [recent median day-7 views, n]}
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import numpy as np
import sklearn

from . import config
from .features import FEATURES, MODEL_FEATURES, Observation, featurize, to_matrix

AGE_BUCKETS = [1, 3, 6, 12, 24, 48, 96]
HORIZON_BUCKETS = [24, 72]  # forecast horizon buckets: <=24h, 24-72h, >72h


class ModelSignatureError(RuntimeError):
    pass


def age_bucket(age_hours: np.ndarray) -> np.ndarray:
    return np.digitize(age_hours, AGE_BUCKETS)


def horizon_bucket(h: np.ndarray) -> np.ndarray:
    return np.digitize(h, HORIZON_BUCKETS)


def verdict(breakout: float | None) -> str:
    if breakout is None or math.isnan(breakout):
        return "unknown (channel average unavailable)"
    if breakout >= 3:
        return "breakout"
    if breakout >= 1.5:
        return "above usual"
    if breakout >= 0.67:
        return "typical"
    return "below usual"


class MomentumModel:
    def __init__(self, bundle: dict, metadata: dict):
        self.bundle = bundle
        self.metadata = metadata
        self.features: list[str] = bundle.get("features") or metadata.get("features") or FEATURES
        self.calibration: dict = bundle.get("calibration") or {}
        self.channels: dict = bundle.get("channels") or {}
        self._check_signature()

    @classmethod
    def load(cls, model_dir: Path | str = config.MODEL_DIR) -> "MomentumModel":
        model_dir = Path(model_dir)
        bundle = joblib.load(model_dir / "model.joblib")
        metadata = json.loads((model_dir / "metadata.json").read_text())
        return cls(bundle, metadata)

    def _check_signature(self) -> None:
        """Fail fast if the bundle cannot be served correctly by this code."""
        missing = [f for f in self.features if f not in MODEL_FEATURES]
        if missing:
            raise ModelSignatureError(f"model expects features this code does not produce: {missing}")
        trained = self.metadata.get("sklearn_version", "")
        if trained and trained.split(".")[:2] != sklearn.__version__.split(".")[:2]:
            raise ModelSignatureError(f"model trained with scikit-learn {trained}, runtime has {sklearn.__version__}")
        for q in config.QUANTILES:
            if str(q) not in self.bundle.get("models", {}):
                raise ModelSignatureError(f"model bundle lacks the q={q} model")

    # --- Channel baseline -------------------------------------------------------------
    def channel_recent_median(self, channel_id: str | None, is_short: bool) -> float:
        entry = self.channels.get(channel_id or "", {}).get("short" if is_short else "long")
        return float(entry[0]) if entry else float("nan")

    def enrich(self, obs: Observation) -> Observation:
        if obs.channel_id and (obs.channel_recent_median is None or math.isnan(obs.channel_recent_median)):
            obs.channel_recent_median = self.channel_recent_median(obs.channel_id, obs.is_short)
        return obs

    # --- Prediction ---------------------------------------------------------------------
    def predict_growth(self, X: np.ndarray, calibrated: bool = True) -> np.ndarray:
        """(n, 3) log-growth quantiles (q10, q50, q90). X columns follow self.features."""
        preds = np.column_stack([self.bundle["models"][str(q)].predict(X) for q in config.QUANTILES])
        if calibrated and self.calibration:
            ages = X[:, self.features.index("age_hours")]
            buckets = age_bucket(ages)
            target = (X[:, self.features.index("target_age_hours")] if "target_age_hours" in self.features
                      else np.full(len(ages), config.HORIZON_HOURS))
            hbuckets = horizon_bucket(target - ages)
            default = self.calibration.get("all", 0.0)
            off = np.array([self.calibration.get(f"{int(b)}|{int(h)}", self.calibration.get(str(int(b)), default))
                            for b, h in zip(buckets, hbuckets)])
            preds[:, 0] -= off
            preds[:, 2] += off
        preds = np.clip(preds, 0.0, None)  # views never shrink
        preds[:, 0] = np.minimum(preds[:, 0], preds[:, 1])
        preds[:, 2] = np.maximum(preds[:, 2], preds[:, 1])
        return preds

    def matrix(self, rows: list[dict]) -> np.ndarray:
        return to_matrix(rows, self.features)

    @property
    def multi_horizon(self) -> bool:
        return "target_age_hours" in self.features

    def trajectory(self, obs: Observation, hours=config.TRAJECTORY_HOURS) -> list[dict]:
        """Forecast curve: views at each future checkpoint (monotone in time). Multi-horizon models only."""
        targets = [float(h) for h in hours if h > obs.age_hours + 1]
        if not targets or not self.multi_horizon:
            return []
        views = max(obs.views or 0.0, 0.0)
        growth = self.predict_growth(self.matrix([featurize(obs, target_age=t) for t in targets]))
        growth = np.maximum.accumulate(growth, axis=0)  # views can't fall as time passes
        return [{"age_hours": t, "views": int(round(np.expm1(np.log1p(views) + g[1]))),
                 "range_80pct": [int(round(np.expm1(np.log1p(views) + g[0]))),
                                 int(round(np.expm1(np.log1p(views) + g[2])))]}
                for t, g in zip(targets, growth)]

    def predict(self, observations: list[Observation]) -> list[dict]:
        observations = [self.enrich(o) for o in observations]
        rows = [featurize(o) for o in observations]
        growth = self.predict_growth(self.matrix(rows)) if rows else np.empty((0, 3))
        results = []
        for obs, g in zip(observations, growth):
            views = max(obs.views or 0.0, 0.0)
            notes = []
            traj: list[dict] = []
            if obs.age_hours >= config.HORIZON_HOURS:
                low = mid = high = views
                notes.append("Video is already older than 7 days; showing its current views.")
            else:
                low, mid, high = (float(np.expm1(np.log1p(views) + x)) for x in g)
                traj = self.trajectory(obs)
                if traj and traj[-1]["age_hours"] == config.HORIZON_HOURS:
                    mid = float(traj[-1]["views"])  # keep the curve and the headline number consistent
                    low, high = (float(v) for v in traj[-1]["range_80pct"])
                if obs.age_hours < config.MIN_OBS_AGE_HOURS:
                    notes.append("Video is under 1 hour old; forecasts are very uncertain this early.")
                elif obs.age_hours > config.MAX_OBS_AGE_HOURS:
                    notes.append("Video is over 4 days old; the model was trained on younger videos.")
            base, base_kind = obs.channel_baseline
            breakout = mid / base if base and not math.isnan(base) and base > 0 else float("nan")
            if base_kind == "lifetime_average":
                notes.append("Breakout score uses the channel's lifetime average (no recent upload history yet).")
            results.append({
                "age_hours": round(obs.age_hours, 1),
                "current_views": int(views),
                "predicted_views_day7": int(round(mid)),
                "range_80pct": [int(round(low)), int(round(high))],
                "growth_multiple": round(mid / views, 2) if views > 0 else None,
                "channel_avg_views": int(base) if base and not math.isnan(base) else None,
                "channel_baseline": base_kind,
                "breakout_score": round(breakout, 2) if not math.isnan(breakout) else None,
                "verdict": verdict(breakout),
                "trajectory": traj if obs.age_hours < config.HORIZON_HOURS else [],
                "notes": notes,
            })
        return results

    def info(self) -> dict:
        keep = ["version", "data_source", "mode", "data", "trained_at", "n_videos", "n_rows", "train_window", "metrics",
                "horizon_hours", "model_type", "warning", "scorecard", "recommendation", "gate"]
        return {k: self.metadata.get(k) for k in keep if k in self.metadata}
