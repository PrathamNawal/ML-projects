"""Feature engineering shared by training and serving.

Keeping one implementation guarantees the served model sees exactly the
features it was trained on (no training/serving skew).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np

IST = timezone(timedelta(hours=5, minutes=30))

FEATURES = [
    "age_hours",
    "log_views",
    "log_views_per_hour",
    "like_rate",
    "comment_rate",
    "log_subs",
    "log_channel_avg_views",
    "log_channel_videos",
    "views_vs_channel_avg",
    "log_duration",
    "is_short",
    "category_id",
    "publish_hour_ist",
    "publish_dow_ist",
    "title_len",
    "title_has_digit",
    "title_upper_frac",
    "title_devanagari_frac",
    "title_has_question",
    "title_has_exclaim",
    "title_hashtags",
    # Channel's own recent performance (median day-7 views of its recent uploads of the same
    # format). NaN when the channel has fewer than 3 labelled recent uploads.
    "log_channel_recent_median",
    "views_vs_channel_recent",
]
# Multi-horizon formulation: the model predicts growth from the observation age to ANY later
# target age. Day-7 forecasts use target_age_hours = 168; trajectories use 24/48/72/120/168.
HORIZON_FEATURES = ["target_age_hours", "log_horizon_hours"]
MODEL_FEATURES = FEATURES + HORIZON_FEATURES
CATEGORICAL = ["category_id"]
DEFAULT_TARGET_AGE_HOURS = 168.0

# YouTube Shorts can be up to 3 minutes; the API does not flag Shorts directly.
SHORTS_MAX_SECONDS = 180

_DURATION_RE = re.compile(
    r"^P(?:(?P<d>\d+)D)?(?:T(?:(?P<h>\d+)H)?(?:(?P<m>\d+)M)?(?:(?P<s>\d+)S)?)?$"
)
_DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")


def parse_iso_duration(value: str | None) -> float:
    """Convert an ISO-8601 duration such as 'PT4M13S' to seconds."""
    if not value:
        return float("nan")
    match = _DURATION_RE.match(value)
    if not match:
        return float("nan")
    parts = {k: int(v) if v else 0 for k, v in match.groupdict().items()}
    return float(parts["d"] * 86400 + parts["h"] * 3600 + parts["m"] * 60 + parts["s"])


def parse_time(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


@dataclass
class Observation:
    """Everything the model needs about a video at one moment in time."""

    views: float
    likes: float
    comments: float
    age_hours: float
    published_at: datetime
    duration_sec: float
    category_id: int
    title: str
    channel_subs: float
    channel_views: float
    channel_videos: float
    channel_id: str | None = None
    channel_recent_median: float = float("nan")

    @property
    def is_short(self) -> bool:
        return is_short_duration(self.duration_sec)

    @property
    def channel_baseline(self) -> tuple[float, str]:
        """Best available 'usual views' for this channel: recent median, else lifetime average."""
        recent = self.channel_recent_median
        if recent is not None and not math.isnan(recent) and recent > 0:
            return float(recent), "recent_median"
        return self.channel_avg_views, "lifetime_average"

    @property
    def channel_avg_views(self) -> float:
        if not self.channel_videos or self.channel_videos <= 0:
            return float("nan")
        return self.channel_views / self.channel_videos


def is_short_duration(duration_sec: float | None) -> bool:
    return duration_sec is not None and not math.isnan(duration_sec) and 0 < duration_sec <= SHORTS_MAX_SECONDS


def _log(x: float) -> float:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return float("nan")
    return math.log1p(max(float(x), 0.0))


def title_features(title: str) -> dict[str, float]:
    title = title or ""
    letters = [c for c in title if c.isalpha()]
    upper = sum(1 for c in letters if c.isupper())
    return {
        "title_len": float(len(title)),
        "title_has_digit": float(any(c.isdigit() for c in title)),
        "title_upper_frac": upper / len(letters) if letters else 0.0,
        "title_devanagari_frac": len(_DEVANAGARI_RE.findall(title)) / len(title) if title else 0.0,
        "title_has_question": float("?" in title),
        "title_has_exclaim": float("!" in title),
        "title_hashtags": float(title.count("#")),
    }


def featurize(obs: Observation, target_age: float = DEFAULT_TARGET_AGE_HOURS) -> dict[str, float]:
    age = max(obs.age_hours, 0.01)
    views = max(obs.views or 0.0, 0.0)
    published_ist = parse_time(obs.published_at).astimezone(IST)
    avg = obs.channel_avg_views
    row = {
        "age_hours": float(age),
        "log_views": _log(views),
        "log_views_per_hour": _log(views / age),
        "like_rate": (obs.likes or 0.0) / (views + 1.0),
        "comment_rate": (obs.comments or 0.0) / (views + 1.0),
        "log_subs": _log(obs.channel_subs),
        "log_channel_avg_views": _log(avg),
        "log_channel_videos": _log(obs.channel_videos),
        "views_vs_channel_avg": (views / avg) if avg and not math.isnan(avg) and avg > 0 else float("nan"),
        "log_duration": _log(obs.duration_sec),
        "is_short": float(obs.is_short),
        "category_id": float(obs.category_id) if obs.category_id is not None else float("nan"),
        "publish_hour_ist": float(published_ist.hour),
        "publish_dow_ist": float(published_ist.weekday()),
    }
    row.update(title_features(obs.title))
    recent = obs.channel_recent_median
    has_recent = recent is not None and not math.isnan(recent) and recent > 0
    row["log_channel_recent_median"] = _log(recent) if has_recent else float("nan")
    row["views_vs_channel_recent"] = views / recent if has_recent else float("nan")
    row["target_age_hours"] = float(target_age)
    row["log_horizon_hours"] = math.log1p(max(float(target_age) - age, 0.0))
    return row


def to_matrix(rows: list[dict[str, float]], features: list[str] | None = None) -> np.ndarray:
    cols = features or FEATURES
    return np.array([[r.get(f, np.nan) for f in cols] for r in rows], dtype=float)
