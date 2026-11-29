"""Turn raw snapshot tables into a labelled training frame.

Raw tables (same schema for real and synthetic data):
  videos:    video_id, channel_id, published_at, title, duration_sec, category_id
  snapshots: video_id, observed_at, age_hours, views, likes, comments,
             channel_subs, channel_views, channel_videos

Label: log1p(views at 168h) - log1p(views at observation). Each early
observation (1-96h old) of a labelled video becomes one training row.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .features import FEATURES, Observation, featurize, parse_time

SNAPSHOT_COLUMNS = [
    "video_id", "observed_at", "age_hours", "views", "likes", "comments",
    "channel_subs", "channel_views", "channel_videos",
]
VIDEO_COLUMNS = ["video_id", "channel_id", "published_at", "title", "duration_sec", "category_id"]


def label_views_at_horizon(group: pd.DataFrame) -> float | None:
    """Interpolate log1p(views) at the horizon from a video's snapshots."""
    g = group.dropna(subset=["views"]).sort_values("age_hours")
    lo, hi = config.LABEL_WINDOW_HOURS
    if g.empty or g["age_hours"].max() < lo or g["age_hours"].min() > config.HORIZON_HOURS:
        return None
    in_range = g[g["age_hours"] <= hi]
    if in_range.empty or in_range["age_hours"].max() < lo:
        return None
    logv = np.log1p(np.maximum.accumulate(in_range["views"].to_numpy(dtype=float)))
    return float(np.interp(config.HORIZON_HOURS, in_range["age_hours"].to_numpy(dtype=float), logv))


def build_training_frame(
    videos: pd.DataFrame, snapshots: pd.DataFrame, max_rows_per_video: int = 8, seed: int = 17
) -> pd.DataFrame:
    if videos.empty or snapshots.empty:
        return pd.DataFrame(columns=FEATURES + ["target", "video_id", "published_at", "final_log_views"])
    rng = np.random.default_rng(seed)
    meta = videos.drop_duplicates("video_id").set_index("video_id")
    rows: list[dict] = []
    for video_id, group in snapshots.groupby("video_id", sort=False):
        if video_id not in meta.index:
            continue
        final = label_views_at_horizon(group)
        if final is None:
            continue
        early = group[
            (group["age_hours"] >= config.MIN_OBS_AGE_HOURS) & (group["age_hours"] <= config.MAX_OBS_AGE_HOURS)
        ].dropna(subset=["views"])
        if early.empty:
            continue
        if len(early) > max_rows_per_video:
            early = early.iloc[np.sort(rng.choice(len(early), max_rows_per_video, replace=False))]
        m = meta.loc[video_id]
        published = parse_time(str(m["published_at"]))
        for snap in early.itertuples(index=False):
            obs = Observation(
                views=float(snap.views), likes=float(snap.likes), comments=float(snap.comments),
                age_hours=float(snap.age_hours), published_at=published,
                duration_sec=float(m["duration_sec"]), category_id=int(m["category_id"]),
                title=str(m["title"]), channel_subs=float(snap.channel_subs),
                channel_views=float(snap.channel_views), channel_videos=float(snap.channel_videos),
            )
            row = featurize(obs)
            row["target"] = max(final - np.log1p(max(float(snap.views), 0.0)), 0.0)
            row["final_log_views"] = final
            row["video_id"] = video_id
            row["published_at"] = published
            rows.append(row)
    return pd.DataFrame(rows)


def count_labelled_videos(videos: pd.DataFrame, snapshots: pd.DataFrame) -> int:
    if snapshots.empty:
        return 0
    known = set(videos["video_id"]) if not videos.empty else set()
    return sum(
        1 for vid, g in snapshots.groupby("video_id") if vid in known and label_views_at_horizon(g) is not None
    )
