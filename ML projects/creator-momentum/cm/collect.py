"""Collector: builds the training dataset from the YouTube Data API.

Each run (scheduled every 4 hours):
 1. Discovery - read India's "most popular" chart per category and add those
    channels to the registry. Trending videos only seed channels; they are not
    tracked themselves, which avoids training only on hits.
 2. Uploads - for channels that are due, list their latest uploads and start
    tracking every new video (hits and flops alike).
 3. Snapshots - record views/likes/comments for every tracked video younger
    than TRACK_UNTIL_HOURS, together with its channel's stats.
 4. Retention - drop metadata older than RETENTION_DAYS (YouTube policy).

Usage: python -m cm.collect --data-dir data   (needs YOUTUBE_API_KEY)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from . import config, storage
from .dataset import SNAPSHOT_COLUMNS, VIDEO_COLUMNS

VIDEO_OUT_COLUMNS = VIDEO_COLUMNS + ["first_seen_at", "first_seen_age_hours", "discovered_via"]
SNAPSHOT_OUT_COLUMNS = SNAPSHOT_COLUMNS + ["channel_stats_at"]


def check_interval_hours(last_upload: pd.Timestamp | None, now: datetime) -> float:
    """Active channels are checked more often so new uploads are seen while they are young."""
    if last_upload is None or pd.isna(last_upload):
        return config.CHANNEL_CHECK_INTERVAL_HOURS
    days = (now - last_upload).total_seconds() / 86400
    if days <= 3:
        return config.ACTIVE_CHANNEL_CHECK_HOURS
    return config.CHANNEL_CHECK_INTERVAL_HOURS if days <= 14 else config.DORMANT_CHANNEL_CHECK_HOURS
from .features import parse_time
from .youtube import YouTubeClient, YouTubeError, channel_record, video_record, video_stats

log = logging.getLogger("cm.collect")


class BudgetExhausted(Exception):
    pass


UPLOADS_PER_CHECK = 10  # recent_upload_ids default max_results
CHECK_BATCH = 50        # channel checks issued in parallel per step


def _record_uploads(cid: str, uploads: list[tuple[str, str]], chan: pd.DataFrame, vids: pd.DataFrame,
                    now: datetime) -> list[str]:
    """Mark a channel as checked and return its uploads that are new and young enough to track."""
    chan.loc[cid, "last_checked_at"] = _iso(now)
    published_times = [parse_time(p) for _, p in uploads if p]
    if published_times:
        chan.loc[cid, "last_upload_at"] = _iso(max(published_times))
    new = []
    for vid, published in uploads:
        if vid in vids.index or not published:
            continue
        age = (now - parse_time(published)).total_seconds() / 3600
        if 0 <= age < config.MAX_OBS_AGE_HOURS:
            new.append(vid)
    return new


def calls_for(n_items: int, batch: int = 50) -> int:
    """API calls (1 unit each) needed to fetch n_items in batches of 50."""
    return -(-max(n_items, 0) // batch)


def fan_out(fn: Callable[[Any], Any], args: list, workers: int | None = None) -> list[tuple[Any, Any]]:
    """Run independent API calls in parallel. Returns (arg, result) in input order; a YouTubeError is
    returned as the result instead of raised, so one failed call does not lose the others."""
    def call(arg):
        try:
            return arg, fn(arg)
        except YouTubeError as exc:
            return arg, exc
    workers = workers or config.COLLECT_WORKERS
    if workers <= 1 or len(args) <= 1:
        return [call(a) for a in args]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(call, args))


def _iso(ts: datetime) -> str:
    return ts.isoformat(timespec="seconds")


def run(client: YouTubeClient, videos: pd.DataFrame, channels: pd.DataFrame, now: datetime,
        budget: int = config.RUN_QUOTA_BUDGET) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    summary = {"discovered_channels": 0, "new_videos": 0, "snapshots": 0, "errors": []}

    def spend_ok(units: int = 1) -> bool:
        return client.units_used + units <= budget

    chan = channels.set_index("channel_id") if not channels.empty else pd.DataFrame(
        columns=storage.CHANNEL_COLUMNS[1:]).rename_axis("channel_id")
    vids = (videos.set_index("video_id") if not videos.empty else pd.DataFrame(
        columns=VIDEO_COLUMNS[1:]).rename_axis("video_id")).reindex(columns=VIDEO_OUT_COLUMNS[1:])
    chan = chan.reindex(columns=storage.CHANNEL_COLUMNS[1:])
    text_cols = ["channel_id", "published_at", "title", "first_seen_at", "discovered_via"]
    vids = vids.astype({c: "object" for c in text_cols})
    chan = chan.astype({c: "object" for c in ["stats_updated_at", "last_checked_at", "last_trending_at",
                                               "added_at", "last_upload_at"]})

    # 1. Discovery ------------------------------------------------------------
    for cat in config.CATEGORY_NAMES:
        if not spend_ok():
            break
        try:
            items = client.most_popular(config.REGION_CODE, cat)
        except YouTubeError as exc:  # some categories have no chart in IN
            summary["errors"].append(str(exc)[:160])
            continue
        for item in items:
            cid = item.get("snippet", {}).get("channelId")
            if not cid:
                continue
            if cid not in chan.index:
                chan.loc[cid, "added_at"] = _iso(now)
                summary["discovered_channels"] += 1
            chan.loc[cid, "last_trending_at"] = _iso(now)
    if len(chan) > config.MAX_CHANNELS:
        # Keep channels that are active (recent upload) or recently trending; evict the most dormant.
        # Channels are NOT dropped just because they left the trending chart (that would bias the
        # sample towards whatever trends today).
        activity = pd.concat([pd.to_datetime(chan["last_upload_at"], utc=True, errors="coerce"),
                              pd.to_datetime(chan["last_trending_at"], utc=True, errors="coerce")], axis=1).max(axis=1)
        chan = chan.loc[activity.sort_values(ascending=False, na_position="last").index[: config.MAX_CHANNELS]]

    # 2. Uploads of due channels -----------------------------------------------
    # Snapshots of tracked videos are what produce training labels, so their quota is reserved first:
    # channel checks may only spend what is left after snapshotting every tracked video, every new
    # upload found so far (plus room for the ones the next check may add) and refreshing channel stats.
    published_ts = pd.to_datetime(vids["published_at"], utc=True, errors="coerce")
    active = vids.index[(now - published_ts) < timedelta(hours=config.TRACK_UNTIL_HOURS)].tolist()
    active_channels = vids.loc[active, "channel_id"].nunique() if active else 0

    def snapshot_reserve(n_new: int) -> int:
        return calls_for(len(active) + n_new) + calls_for(active_channels + n_new)

    last = pd.to_datetime(chan["last_checked_at"], utc=True, errors="coerce")
    last_upload = pd.to_datetime(chan["last_upload_at"], utc=True, errors="coerce")
    overdue = {}
    for cid in chan.index:
        interval = timedelta(hours=check_interval_hours(last_upload.get(cid), now))
        checked = last.get(cid)
        if pd.isna(checked):
            overdue[cid] = float("inf")  # never checked: highest priority
        elif now - checked >= interval:
            overdue[cid] = (now - checked) / interval
    due = sorted(overdue, key=overdue.get, reverse=True)
    new_ids: list[str] = []
    pos = 0
    while pos < len(due):
        # Largest batch whose checks, plus snapshots of everything they could add, still fit the budget.
        k = min(CHECK_BATCH, len(due) - pos)
        while k > 0 and not spend_ok(k + snapshot_reserve(len(new_ids) + UPLOADS_PER_CHECK * k)):
            k -= 1
        if k == 0:
            summary["channel_checks_deferred"] = len(due) - pos
            break
        batch, pos = due[pos:pos + k], pos + k
        for cid, uploads in fan_out(client.recent_upload_ids, batch):
            if isinstance(uploads, YouTubeError):
                summary["errors"].append(str(uploads)[:160])
                uploads = []
            new_ids += _record_uploads(cid, uploads, chan, vids, now)

    # 3. Snapshots ----------------------------------------------------------------
    # 3. Snapshots ----------------------------------------------------------------
    # New uploads first: their first observation is the earliest one we will ever get, and a new upload
    # that misses this run is never added. Then tracked videos, oldest first (closest to their day-7 label).
    targets = list(dict.fromkeys(new_ids + sorted(active, key=lambda v: published_ts[v])))
    batches = [targets[i:i + 50] for i in range(0, len(targets), 50)]
    affordable = max(budget - client.units_used, 0)
    if affordable < len(batches):
        summary["errors"].append("quota budget reached before all snapshots were taken")
        batches = batches[:affordable]
    items: list[dict] = []
    for _, result in fan_out(client.videos, batches):
        if isinstance(result, YouTubeError):
            summary["errors"].append(str(result)[:160])
        else:
            items.extend(result)

    for item in items:
        rec = video_record(item)
        if rec["video_id"] not in vids.index:
            if rec["live"] != "none":
                continue  # skip live/upcoming streams
            age = (now - parse_time(rec["published_at"])).total_seconds() / 3600
            vids.loc[rec["video_id"], VIDEO_OUT_COLUMNS[1:]] = (
                [rec[c] for c in VIDEO_COLUMNS[1:]] + [_iso(now), round(age, 2), "channel_uploads"])
            summary["new_videos"] += 1

    stale_cut = now - timedelta(hours=24)
    need = {item.get("snippet", {}).get("channelId") for item in items} - {None, ""}
    updated = pd.to_datetime(chan.reindex(list(need))["stats_updated_at"], utc=True, errors="coerce")
    refresh = [c for c in need if c not in chan.index or pd.isna(updated.get(c)) or updated.get(c) < stale_cut]
    for i in range(0, len(refresh), 50):
        if not spend_ok():
            break
        try:
            for citem in client.channels(refresh[i:i + 50]):
                rec = channel_record(citem)
                for key in ("subs", "views", "videos"):
                    chan.loc[rec["channel_id"], key] = rec[key]
                chan.loc[rec["channel_id"], "stats_updated_at"] = _iso(now)
        except YouTubeError as exc:
            summary["errors"].append(str(exc)[:160])

    rows = []
    for item in items:
        vid = item["id"]
        if vid not in vids.index:
            continue
        cid = vids.loc[vid, "channel_id"]
        stats = video_stats(item)
        c = chan.loc[cid] if cid in chan.index else None
        age = (now - parse_time(str(vids.loc[vid, "published_at"]))).total_seconds() / 3600
        rows.append({
            "video_id": vid, "observed_at": _iso(now), "age_hours": age, **stats,
            "channel_subs": float(c["subs"]) if c is not None and pd.notna(c["subs"]) else float("nan"),
            "channel_views": float(c["views"]) if c is not None and pd.notna(c["views"]) else float("nan"),
            "channel_videos": float(c["videos"]) if c is not None and pd.notna(c["videos"]) else float("nan"),
            "channel_stats_at": c["stats_updated_at"] if c is not None else None,
        })
    snapshots = pd.DataFrame(rows, columns=SNAPSHOT_OUT_COLUMNS)
    new_ages = vids.loc[vids["first_seen_at"] == _iso(now), "first_seen_age_hours"].astype(float)
    summary["new_videos_median_first_seen_age_hours"] = round(float(new_ages.median()), 1) if len(new_ages) else None
    summary["snapshots"] = len(snapshots)

    # 4. Retention ------------------------------------------------------------------
    published = pd.to_datetime(vids["published_at"], utc=True, errors="coerce")
    vids = vids[(now - published) <= timedelta(days=config.RETENTION_DAYS)]

    summary["units_used"] = client.units_used
    summary["tracked_channels"] = len(chan)
    summary["tracked_videos"] = len(vids)
    videos_out = vids.reset_index().rename(columns={"index": "video_id"}).reindex(columns=VIDEO_OUT_COLUMNS)
    channels_out = chan.reset_index().rename(columns={"index": "channel_id"})
    channels_out = channels_out.reindex(columns=storage.CHANNEL_COLUMNS)
    return videos_out, channels_out, snapshots, summary


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=config.PROJECT_DIR / "data")
    parser.add_argument("--no-sync", action="store_true", help="do not download/upload release assets")
    args = parser.parse_args(argv)

    if not os.environ.get("YOUTUBE_API_KEY"):
        print("YOUTUBE_API_KEY is not set; collector skipped. See docs/OPERATIONS.md 'Go-live checklist'.")
        return 0
    now = datetime.now(timezone.utc).replace(microsecond=0)
    if not args.no_sync:
        storage.ensure_release()
        storage.download_all(args.data_dir)
    videos, channels, _ = storage.load_tables(args.data_dir)
    client = YouTubeClient()
    try:
        videos, channels, snapshots, summary = run(client, videos, channels, now)
    finally:
        client.close()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    out = [args.data_dir / "videos.parquet", args.data_dir / "channels.parquet"]
    videos.to_parquet(out[0], index=False)
    channels.to_parquet(out[1], index=False)
    if not snapshots.empty:
        snap_path = args.data_dir / storage.snapshot_filename(now)
        snapshots.to_parquet(snap_path, index=False)
        out.append(snap_path)
    if not args.no_sync:
        storage.upload(out)
        summary["pruned_assets"] = storage.prune_old_snapshots(now)
    print(json.dumps(summary, indent=2))
    step = os.environ.get("GITHUB_STEP_SUMMARY")
    if step:
        with open(step, "a") as fh:
            fh.write(f"## Collector run {now.isoformat()}\n\n```json\n{json.dumps(summary, indent=2)}\n```\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
