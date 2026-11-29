"""Load a trained model bundle and turn observations into forecasts."""

from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import numpy as np

from . import config
from .features import Observation, featurize, to_matrix

AGE_BUCKETS = [1, 3, 6, 12, 24, 48, 96]


def age_bucket(age_hours: np.ndarray) -> np.ndarray:
    return np.digitize(age_hours, AGE_BUCKETS)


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

    @classmethod
    def load(cls, model_dir: Path | str = config.MODEL_DIR) -> "MomentumModel":
        model_dir = Path(model_dir)
        bundle = joblib.load(model_dir / "model.joblib")
        metadata = json.loads((model_dir / "metadata.json").read_text())
        return cls(bundle, metadata)

    def predict_growth(self, X: np.ndarray) -> np.ndarray:
        """Return an (n, 3) array of log-growth quantiles (q10, q50, q90)."""
        preds = np.column_stack([self.bundle["models"][str(q)].predict(X) for q in config.QUANTILES])
        preds = np.sort(np.clip(preds, 0.0, None), axis=1)  # enforce q10 <= q50 <= q90 and no shrinkage
        return preds

    def predict(self, observations: list[Observation]) -> list[dict]:
        rows = [featurize(o) for o in observations]
        growth = self.predict_growth(to_matrix(rows))
        results = []
        for obs, row, g in zip(observations, rows, growth):
            views = max(obs.views or 0.0, 0.0)
            notes = []
            if obs.age_hours >= config.HORIZON_HOURS:
                low = mid = high = views
                notes.append("Video is already older than 7 days; showing its current views.")
            else:
                low, mid, high = (float(np.expm1(np.log1p(views) + x)) for x in g)
                if obs.age_hours < config.MIN_OBS_AGE_HOURS:
                    notes.append("Video is under 1 hour old; forecasts are very uncertain this early.")
                elif obs.age_hours > config.MAX_OBS_AGE_HOURS:
                    notes.append("Video is over 4 days old; the model was trained on younger videos.")
            avg = obs.channel_avg_views
            breakout = mid / avg if avg and not math.isnan(avg) and avg > 0 else float("nan")
            results.append({
                "age_hours": round(obs.age_hours, 1),
                "current_views": int(views),
                "predicted_views_day7": int(round(mid)),
                "range_80pct": [int(round(low)), int(round(high))],
                "growth_multiple": round(mid / views, 2) if views > 0 else None,
                "channel_avg_views": int(avg) if avg and not math.isnan(avg) else None,
                "breakout_score": round(breakout, 2) if not math.isnan(breakout) else None,
                "verdict": verdict(breakout),
                "notes": notes,
            })
        return results

    def info(self) -> dict:
        keep = ["version", "data_source", "trained_at", "n_videos", "n_rows", "train_window", "metrics",
                "horizon_hours", "model_type", "warning"]
        return {k: self.metadata.get(k) for k in keep if k in self.metadata}
