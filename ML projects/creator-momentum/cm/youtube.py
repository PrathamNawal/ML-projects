"""Minimal YouTube Data API v3 client with quota accounting.

Quota costs (free quota = 10,000 units/day): every call used here costs 1 unit.
`search.list` (100 units) is deliberately never used.
"""

from __future__ import annotations

import os
import threading
import re
from datetime import datetime, timezone
from typing import Any, Iterable

import httpx

from .features import Observation, parse_iso_duration, parse_time

API_BASE = "https://www.googleapis.com/youtube/v3"
_VIDEO_ID_RE = re.compile(r"(?:v=|youtu\.be/|shorts/|embed/|live/)([A-Za-z0-9_-]{11})")
_BARE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_CHANNEL_ID_RE = re.compile(r"(UC[A-Za-z0-9_-]{22})")
_HANDLE_RE = re.compile(r"@([A-Za-z0-9._-]{3,30})")


class YouTubeError(RuntimeError):
    pass


class MissingAPIKey(YouTubeError):
    pass


def extract_video_id(text: str) -> str | None:
    text = (text or "").strip()
    if _BARE_ID_RE.match(text):
        return text
    match = _VIDEO_ID_RE.search(text)
    return match.group(1) if match else None


def parse_channel_ref(text: str) -> tuple[str, str] | None:
    """Return ('id', UC...) or ('handle', name) for a channel URL, handle or ID."""
    text = (text or "").strip()
    match = _CHANNEL_ID_RE.search(text)
    if match:
        return ("id", match.group(1))
    match = _HANDLE_RE.search(text)
    if match:
        return ("handle", match.group(1))
    if re.fullmatch(r"[A-Za-z0-9._-]{3,30}", text):
        return ("handle", text)
    return None


def _chunks(items: list[str], size: int = 50) -> Iterable[list[str]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


class YouTubeClient:
    def __init__(self, api_key: str | None = None, timeout: float = 20.0, transport=None):
        self.api_key = api_key or os.environ.get("YOUTUBE_API_KEY")
        if not self.api_key:
            raise MissingAPIKey(
                "YOUTUBE_API_KEY is not configured. See the README section 'Adding the YouTube API key'."
            )
        self.units_used = 0
        self._units_lock = threading.Lock()  # calls may run in parallel (cm.collect)
        self._http = httpx.Client(base_url=API_BASE, timeout=timeout, transport=transport)

    def close(self) -> None:
        self._http.close()

    def _get(self, path: str, **params: Any) -> dict:
        params["key"] = self.api_key
        with self._units_lock:  # count before the call so parallel callers never overshoot a budget
            self.units_used += 1
        response = self._http.get(path, params=params)
        if response.status_code != 200:
            try:
                err = response.json()["error"]
                reason = err.get("errors", [{}])[0].get("reason", "")
                message = err.get("message", response.text)
            except Exception:  # noqa: BLE001
                reason, message = "", response.text
            raise YouTubeError(f"YouTube API {path} failed ({response.status_code} {reason}): {message}")
        return response.json()

    # --- API calls (1 unit each) -------------------------------------------
    def videos(self, ids: list[str]) -> list[dict]:
        items: list[dict] = []
        for chunk in _chunks(list(dict.fromkeys(ids))):
            data = self._get("/videos", part="snippet,contentDetails,statistics", id=",".join(chunk), maxResults=50)
            items.extend(data.get("items", []))
        return items

    def channels(self, ids: list[str]) -> list[dict]:
        items: list[dict] = []
        for chunk in _chunks(list(dict.fromkeys(ids))):
            data = self._get("/channels", part="snippet,statistics", id=",".join(chunk), maxResults=50)
            items.extend(data.get("items", []))
        return items

    def channel_by_handle(self, handle: str) -> dict | None:
        data = self._get("/channels", part="snippet,statistics", forHandle=handle.lstrip("@"))
        items = data.get("items", [])
        return items[0] if items else None

    def most_popular(self, region: str, category_id: int | None = None, max_results: int = 50) -> list[dict]:
        params: dict[str, Any] = dict(
            part="snippet,contentDetails,statistics", chart="mostPopular", regionCode=region, maxResults=max_results
        )
        if category_id is not None:
            params["videoCategoryId"] = category_id
        return self._get("/videos", **params).get("items", [])

    def recent_upload_ids(self, channel_id: str, max_results: int = 10) -> list[tuple[str, str]]:
        """(video_id, published_at) for a channel's latest uploads via its uploads playlist."""
        playlist = "UU" + channel_id[2:]
        data = self._get("/playlistItems", part="contentDetails", playlistId=playlist, maxResults=max_results)
        out = []
        for item in data.get("items", []):
            details = item.get("contentDetails", {})
            if details.get("videoId"):
                out.append((details["videoId"], details.get("videoPublishedAt", "")))
        return out


# --- Parsing helpers ---------------------------------------------------------
def _num(stats: dict, key: str) -> float:
    value = stats.get(key)
    return float(value) if value is not None else float("nan")


def video_record(item: dict) -> dict:
    snippet = item.get("snippet", {})
    return {
        "video_id": item["id"],
        "channel_id": snippet.get("channelId", ""),
        "channel_title": snippet.get("channelTitle", ""),
        "published_at": snippet.get("publishedAt", ""),
        "title": snippet.get("title", ""),
        "duration_sec": parse_iso_duration(item.get("contentDetails", {}).get("duration")),
        "category_id": int(snippet.get("categoryId", 0) or 0),
        "live": snippet.get("liveBroadcastContent", "none"),
    }


def video_stats(item: dict) -> dict:
    stats = item.get("statistics", {})
    return {"views": _num(stats, "viewCount"), "likes": _num(stats, "likeCount"), "comments": _num(stats, "commentCount")}


def channel_record(item: dict) -> dict:
    stats = item.get("statistics", {})
    return {
        "channel_id": item["id"],
        "channel_title": item.get("snippet", {}).get("title", ""),
        "subs": _num(stats, "subscriberCount"),
        "views": _num(stats, "viewCount"),
        "videos": _num(stats, "videoCount"),
    }


def observation_from_items(video_item: dict, channel_item: dict | None, now: datetime | None = None) -> Observation:
    now = now or datetime.now(timezone.utc)
    rec, stats = video_record(video_item), video_stats(video_item)
    chan = channel_record(channel_item) if channel_item else {"subs": float("nan"), "views": float("nan"), "videos": float("nan")}
    published = parse_time(rec["published_at"])
    return Observation(
        views=stats["views"],
        likes=stats["likes"],
        comments=stats["comments"],
        age_hours=(now - published).total_seconds() / 3600.0,
        published_at=published,
        duration_sec=rec["duration_sec"],
        category_id=rec["category_id"],
        title=rec["title"],
        channel_subs=chan["subs"],
        channel_views=chan["views"],
        channel_videos=chan["videos"],
        channel_id=rec["channel_id"] or None,
    )
