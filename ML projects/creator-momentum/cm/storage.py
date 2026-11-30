"""Rolling raw-data store backed by assets on one GitHub Release.

Why a Release: free, works in a private repo with the built-in GITHUB_TOKEN,
and keeps large binary data out of git history. Layout of the release:
  videos.parquet               - video metadata (pruned to RETENTION_DAYS)
  channels.parquet             - tracked channel registry + latest stats
  snapshots-<UTC stamp>.parquet - one file per collector run
Requires the `gh` CLI (pre-installed on GitHub-hosted runners).
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from . import config
from .dataset import SNAPSHOT_COLUMNS, VIDEO_COLUMNS

CHANNEL_COLUMNS = ["channel_id", "subs", "views", "videos", "stats_updated_at", "last_checked_at",
                   "last_trending_at", "added_at", "last_upload_at"]


def _gh(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["gh", *args], check=check, capture_output=True, text=True)


def ensure_release(tag: str = config.DATA_RELEASE_TAG) -> None:
    if _gh("release", "view", tag, check=False).returncode != 0:
        _gh("release", "create", tag, "--prerelease", "--title", "Creator Momentum raw data (rolling 30 days)",
            "--notes", "Automated storage for collector snapshots. Do not edit by hand.")


def download_all(dest: Path, tag: str = config.DATA_RELEASE_TAG) -> bool:
    dest.mkdir(parents=True, exist_ok=True)
    proc = _gh("release", "download", tag, "--dir", str(dest), "--pattern", "*.parquet", "--clobber", check=False)
    return proc.returncode == 0


def upload(files: list[Path], tag: str = config.DATA_RELEASE_TAG) -> None:
    if files:
        _gh("release", "upload", tag, *[str(f) for f in files], "--clobber")


def prune_old_snapshots(now: datetime, tag: str = config.DATA_RELEASE_TAG) -> list[str]:
    """Delete snapshot assets older than the retention window (YouTube 30-day policy)."""
    proc = _gh("release", "view", tag, "--json", "assets", check=False)
    if proc.returncode != 0:
        return []
    cutoff = now - timedelta(days=config.RETENTION_DAYS)
    deleted = []
    for asset in json.loads(proc.stdout).get("assets", []):
        name = asset["name"]
        if not name.startswith("snapshots-"):
            continue
        stamp = datetime.strptime(name[len("snapshots-"):].split(".")[0], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
        if stamp < cutoff:
            _gh("release", "delete-asset", tag, name, "-y")
            deleted.append(name)
    return deleted


def snapshot_filename(now: datetime) -> str:
    return f"snapshots-{now.strftime('%Y%m%dT%H%M%SZ')}.parquet"


def _read(path: Path, columns: list[str]) -> pd.DataFrame:
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame(columns=columns)


def load_tables(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    videos = _read(data_dir / "videos.parquet", VIDEO_COLUMNS)
    channels = _read(data_dir / "channels.parquet", CHANNEL_COLUMNS)
    parts = [pd.read_parquet(p) for p in sorted(data_dir.glob("snapshots-*.parquet"))]
    snapshots = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=SNAPSHOT_COLUMNS)
    if not snapshots.empty:
        snapshots = snapshots.drop_duplicates(["video_id", "observed_at"])
    return videos, channels, snapshots
