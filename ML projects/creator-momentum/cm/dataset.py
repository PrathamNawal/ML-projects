"""From raw snapshots to a validated, labelled training frame.

Raw tables (same schema for real and synthetic data):
  videos:    video_id, channel_id, published_at, title, duration_sec, category_id
             (+ optional first_seen_at, first_seen_age_hours, discovered_via)
  snapshots: video_id, observed_at, age_hours, views, likes, comments,
             channel_subs, channel_views, channel_videos (+ optional channel_stats_at)

Pipeline:
  validate()              drop corrupted series, report what was dropped
  video_outcomes()        one row per video: day-7 label, label gap, first-seen age
  attach_channel_recent() channel's median day-7 views over its EARLIER uploads (no leakage)
  build_training_frame()  one row per early observation; rows of a video share weight 1
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .features import FEATURES, Observation, featurize, is_short_duration, parse_time

SNAPSHOT_COLUMNS = [
    "video_id", "observed_at", "age_hours", "views", "likes", "comments",
    "channel_subs", "channel_views", "channel_videos",
]
VIDEO_COLUMNS = ["video_id", "channel_id", "published_at", "title", "duration_sec", "category_id"]

MAX_VIEW_REVERSAL = 0.05     # a >5% drop in views means the series is unreliable
FROZEN_MIN_SPAN_HOURS = 24   # identical counts for this long while young = frozen counter
MIN_CHANNEL_HISTORY = 3      # uploads needed before a channel's recent median is trusted
OUTPUT_COLUMNS = FEATURES + ["target", "final_log_views", "video_id", "channel_id", "published_at",
                             "weight", "label_gap_hours", "first_obs_age_hours", "has_recent_baseline"]


# --- Validation -----------------------------------------------------------------------
def validate(videos: pd.DataFrame, snapshots: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Remove snapshots/series that would poison labels. Returns cleaned tables and a report."""
    report = {"videos_in": int(snapshots["video_id"].nunique()) if not snapshots.empty else 0,
              "snapshots_in": int(len(snapshots)), "dropped_videos": {}}
    if snapshots.empty or videos.empty:
        report.update(videos_out=0, snapshots_out=0, drop_rate=0.0)
        return videos, snapshots, report

    s = snapshots.drop_duplicates(["video_id", "observed_at"])
    s = s[s["views"].notna() & (s["age_hours"] >= 0)]
    s = s[s["video_id"].isin(set(videos["video_id"]))]
    report["dropped_videos"]["no_metadata_or_empty"] = int(report["videos_in"] - s["video_id"].nunique())

    bad: dict[str, set] = {"view_count_reversal": set(), "frozen_counter": set()}
    for vid, g in s.sort_values("age_hours").groupby("video_id", sort=False):
        views = g["views"].to_numpy(dtype=float)
        peak = np.maximum.accumulate(views)
        if len(views) > 1 and np.max((peak - views) / np.maximum(peak, 1.0)) > MAX_VIEW_REVERSAL:
            bad["view_count_reversal"].add(vid)
            continue
        young = g[g["age_hours"] <= 72]
        if (len(young) >= 3 and young["views"].nunique() == 1
                and young["age_hours"].max() - young["age_hours"].min() >= FROZEN_MIN_SPAN_HOURS):
            bad["frozen_counter"].add(vid)
    dropped = set().union(*bad.values())
    s = s[~s["video_id"].isin(dropped)]
    for k, v in bad.items():
        report["dropped_videos"][k] = len(v)
    report["videos_out"] = int(s["video_id"].nunique())
    report["snapshots_out"] = int(len(s))
    report["drop_rate"] = round(1 - report["videos_out"] / report["videos_in"], 4) if report["videos_in"] else 0.0
    return videos[videos["video_id"].isin(set(s["video_id"]))], s, report


# --- Labels -----------------------------------------------------------------------------
def label_views_at_horizon(group: pd.DataFrame) -> float | None:
    """Interpolate log1p(views) at the horizon from a video's snapshots (None if not labellable)."""
    result = _label(group)
    return result[0] if result else None


def _label(group: pd.DataFrame) -> tuple[float, float] | None:
    """(log1p views at 168h, distance in hours from 168h to the nearest snapshot)."""
    g = group.dropna(subset=["views"]).sort_values("age_hours")
    lo, hi = config.LABEL_WINDOW_HOURS
    if g.empty or g["age_hours"].max() < lo or g["age_hours"].min() > config.HORIZON_HOURS:
        return None
    in_range = g[g["age_hours"] <= hi]
    if in_range.empty or in_range["age_hours"].max() < lo:
        return None
    ages = in_range["age_hours"].to_numpy(dtype=float)
    logv = np.log1p(np.maximum.accumulate(in_range["views"].to_numpy(dtype=float)))
    gap = float(np.min(np.abs(ages - config.HORIZON_HOURS)))
    return float(np.interp(config.HORIZON_HOURS, ages, logv)), gap


def video_outcomes(videos: pd.DataFrame, snapshots: pd.DataFrame) -> pd.DataFrame:
    """One row per video with its label (if any) and label-quality fields."""
    cols = ["video_id", "channel_id", "published_at", "is_short", "final_log_views", "label_gap_hours",
            "first_obs_age_hours", "n_snapshots"]
    if videos.empty or snapshots.empty:
        return pd.DataFrame(columns=cols)
    meta = videos.drop_duplicates("video_id").set_index("video_id")
    rows = []
    for vid, g in snapshots.groupby("video_id", sort=False):
        if vid not in meta.index:
            continue
        lab = _label(g)
        m = meta.loc[vid]
        rows.append({
            "video_id": vid, "channel_id": m["channel_id"],
            "published_at": parse_time(str(m["published_at"])),
            "is_short": is_short_duration(float(m["duration_sec"])),
            "final_log_views": lab[0] if lab else np.nan,
            "label_gap_hours": lab[1] if lab else np.nan,
            "first_obs_age_hours": float(g["age_hours"].min()),
            "n_snapshots": int(len(g)),
        })
    return pd.DataFrame(rows, columns=cols)


def attach_channel_recent(outcomes: pd.DataFrame) -> pd.DataFrame:
    """Median day-7 views of the same channel's EARLIER labelled uploads of the same format.

    Strictly time-respecting: a video's baseline only uses videos published before it,
    so the label never leaks into its own features.
    """
    out = outcomes.copy()
    out["channel_recent_median"] = np.nan
    labelled = out.dropna(subset=["final_log_views"]).sort_values("published_at")
    for _, g in labelled.groupby(["channel_id", "is_short"], sort=False):
        views = np.expm1(g["final_log_views"].to_numpy())
        prior = pd.Series(views).expanding(min_periods=MIN_CHANNEL_HISTORY).median().shift(1).to_numpy()
        out.loc[g.index, "channel_recent_median"] = prior
    # Unlabelled (still young) videos: use all labelled earlier uploads.
    young = out[out["final_log_views"].isna()]
    for idx, row in young.iterrows():
        prev = labelled[(labelled["channel_id"] == row["channel_id"]) & (labelled["is_short"] == row["is_short"])
                        & (labelled["published_at"] < row["published_at"])]
        if len(prev) >= MIN_CHANNEL_HISTORY:
            out.at[idx, "channel_recent_median"] = float(np.median(np.expm1(prev["final_log_views"])))
    return out


def channel_table(outcomes: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Serving lookup: channel_id -> {'short'|'long': [median day-7 views, n]} (n >= MIN_CHANNEL_HISTORY)."""
    table: dict[str, dict[str, float]] = {}
    labelled = outcomes.dropna(subset=["final_log_views"])
    for (cid, short), g in labelled.groupby(["channel_id", "is_short"]):
        if len(g) >= MIN_CHANNEL_HISTORY:
            table.setdefault(cid, {})["short" if short else "long"] = [
                float(np.median(np.expm1(g["final_log_views"]))), int(len(g))]
    return table


# --- Training frame ----------------------------------------------------------------------
def build_training_frame(videos: pd.DataFrame, snapshots: pd.DataFrame, max_rows_per_video: int = 8,
                         seed: int = 17, outcomes: pd.DataFrame | None = None) -> pd.DataFrame:
    if videos.empty or snapshots.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    rng = np.random.default_rng(seed)
    if outcomes is None:
        outcomes = video_outcomes(videos, snapshots)
    if "channel_recent_median" not in outcomes:
        outcomes = attach_channel_recent(outcomes)
    labelled = outcomes.dropna(subset=["final_log_views"]).set_index("video_id")
    meta = videos.drop_duplicates("video_id").set_index("video_id")
    rows: list[dict] = []
    for video_id, group in snapshots.groupby("video_id", sort=False):
        if video_id not in labelled.index or video_id not in meta.index:
            continue
        out = labelled.loc[video_id]
        early = group[(group["age_hours"] >= config.MIN_OBS_AGE_HOURS)
                      & (group["age_hours"] <= config.MAX_OBS_AGE_HOURS)].dropna(subset=["views"])
        if early.empty:
            continue
        if len(early) > max_rows_per_video:
            early = early.iloc[np.sort(rng.choice(len(early), max_rows_per_video, replace=False))]
        m = meta.loc[video_id]
        recent = float(out["channel_recent_median"])
        weight = 1.0 / len(early)  # every video counts once, however many snapshots it has
        for snap in early.itertuples(index=False):
            obs = Observation(
                views=float(snap.views), likes=float(snap.likes), comments=float(snap.comments),
                age_hours=float(snap.age_hours), published_at=out["published_at"],
                duration_sec=float(m["duration_sec"]), category_id=int(m["category_id"]),
                title=str(m["title"]), channel_subs=float(snap.channel_subs),
                channel_views=float(snap.channel_views), channel_videos=float(snap.channel_videos),
                channel_id=str(m["channel_id"]), channel_recent_median=recent,
            )
            row = featurize(obs)
            row.update({
                "target": max(float(out["final_log_views"]) - np.log1p(max(float(snap.views), 0.0)), 0.0),
                "final_log_views": float(out["final_log_views"]),
                "video_id": video_id, "channel_id": str(m["channel_id"]), "published_at": out["published_at"],
                "weight": weight, "label_gap_hours": float(out["label_gap_hours"]),
                "first_obs_age_hours": float(out["first_obs_age_hours"]),
                "has_recent_baseline": bool(not np.isnan(recent)),
            })
            rows.append(row)
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def count_labelled_videos(videos: pd.DataFrame, snapshots: pd.DataFrame) -> int:
    out = video_outcomes(videos, snapshots)
    return int(out["final_log_views"].notna().sum()) if not out.empty else 0
