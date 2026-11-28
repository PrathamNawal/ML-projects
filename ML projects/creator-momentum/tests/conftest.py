"""Shared fixtures: a fake YouTube Data API so tests never need a key or network."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

NOW = datetime.now(timezone.utc).replace(microsecond=0)


def _video(vid: str, channel: str, hours_old: float, views: int, duration: str = "PT8M30S") -> dict:
    return {
        "id": vid,
        "snippet": {
            "channelId": channel, "channelTitle": f"Channel {channel[-3:]}", "title": f"Test video {vid} 2026!",
            "publishedAt": (NOW - timedelta(hours=hours_old)).isoformat().replace("+00:00", "Z"),
            "categoryId": "28", "liveBroadcastContent": "none",
        },
        "contentDetails": {"duration": duration},
        "statistics": {"viewCount": str(views), "likeCount": str(views // 20), "commentCount": str(views // 200)},
    }


CHANNELS = {
    f"UC{'a' * 19}{i:03d}": {"subscriberCount": str(100000 * (i + 1)), "viewCount": str(30_000_000 * (i + 1)),
                             "videoCount": "300"}
    for i in range(3)
}
CHANNEL_IDS = list(CHANNELS)
VIDEOS = {
    "vidAAAAAAA1": _video("vidAAAAAAA1", CHANNEL_IDS[0], 10, 50_000),
    "vidAAAAAAA2": _video("vidAAAAAAA2", CHANNEL_IDS[1], 30, 400_000, "PT45S"),
    "vidAAAAAAA3": _video("vidAAAAAAA3", CHANNEL_IDS[2], 60, 20_000),
    "vidAAAAAAA4": _video("vidAAAAAAA4", CHANNEL_IDS[0], 300, 900_000),
}


def handler(request: httpx.Request) -> httpx.Response:
    path, params = request.url.path, dict(request.url.params)
    if path.endswith("/videos"):
        if params.get("chart") == "mostPopular":
            return httpx.Response(200, json={"items": list(VIDEOS.values())[:3]})
        ids = params.get("id", "").split(",")
        return httpx.Response(200, json={"items": [VIDEOS[i] for i in ids if i in VIDEOS]})
    if path.endswith("/channels"):
        if "forHandle" in params:
            cid = CHANNEL_IDS[0] if params["forHandle"] == "techguru" else None
            ids = [cid] if cid else []
        else:
            ids = params.get("id", "").split(",")
        items = [{"id": c, "snippet": {"title": f"Channel {c[-3:]}"}, "statistics": CHANNELS[c]}
                 for c in ids if c in CHANNELS]
        return httpx.Response(200, json={"items": items})
    if path.endswith("/playlistItems"):
        cid = "UC" + params["playlistId"][2:]
        items = [{"contentDetails": {"videoId": v["id"], "videoPublishedAt": v["snippet"]["publishedAt"]}}
                 for v in VIDEOS.values() if v["snippet"]["channelId"] == cid]
        return httpx.Response(200, json={"items": items})
    return httpx.Response(404, json={"error": {"message": "not found", "errors": [{"reason": "notFound"}]}})


@pytest.fixture
def fake_client():
    from cm.youtube import YouTubeClient

    def make():
        return YouTubeClient(api_key="test-key", transport=httpx.MockTransport(handler))
    return make
