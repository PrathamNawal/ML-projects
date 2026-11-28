"""Creator Momentum service: REST endpoint + remote MCP server in one app.

Run locally:  uvicorn app.server:app --port 8000   (from the project folder)

Endpoints
  GET  /health                  liveness + model version
  GET  /model                   model card summary and metrics
  POST /predict                 forecast from raw stats (no YouTube call)
  GET  /v1/video?video=...      forecast a live YouTube video
  GET  /v1/rising?category=...  breakout candidates on India's trending chart
  GET  /v1/channel?channel=...  momentum of a channel's recent uploads
  POST /mcp[/<token>]           MCP (streamable HTTP) for Claude
YouTube-backed endpoints need YOUTUBE_API_KEY. If CM_ACCESS_TOKEN is set,
/v1/* require header X-Access-Token and MCP lives at /mcp/<token>.
"""

from __future__ import annotations

import logging
import os
import statistics
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Query
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, Field

from cm import __version__, config
from cm import youtube as yt
from cm.features import Observation, parse_time
from cm.model import MomentumModel

log = logging.getLogger("cm.server")
MODEL = MomentumModel.load()
ACCESS_TOKEN = os.environ.get("CM_ACCESS_TOKEN", "").strip()
CACHE_TTL_SECONDS = 600
_cache: dict[str, tuple[float, Any]] = {}


def _cached(key: str, fn):
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < CACHE_TTL_SECONDS:
        return hit[1]
    value = fn()
    _cache[key] = (time.time(), value)
    if len(_cache) > 2000:
        _cache.clear()
    return value


def _client() -> yt.YouTubeClient:
    return yt.YouTubeClient()


def _model_note() -> str | None:
    return MODEL.metadata.get("warning")


def _category(value: str | int | None) -> int | None:
    if value in (None, "", "all"):
        return None
    if isinstance(value, int) or str(value).isdigit():
        return int(value)
    lowered = str(value).strip().lower()
    for cid, name in config.CATEGORY_NAMES.items():
        if lowered in name.lower():
            return cid
    raise ValueError(f"Unknown category '{value}'. Options: {', '.join(config.CATEGORY_NAMES.values())}")


def _video_summary(item: dict) -> dict:
    rec = yt.video_record(item)
    return {
        "video_id": rec["video_id"],
        "url": f"https://www.youtube.com/watch?v={rec['video_id']}",
        "title": rec["title"],
        "channel": rec["channel_title"],
        "published_at": rec["published_at"],
        "category": config.CATEGORY_NAMES.get(rec["category_id"], str(rec["category_id"])),
        "duration_sec": rec["duration_sec"],
    }


def _channel_map(client: yt.YouTubeClient, channel_ids: list[str]) -> dict[str, dict]:
    ids = sorted(set(channel_ids))
    items = _cached("channels:" + ",".join(ids), lambda: client.channels(ids)) if ids else []
    return {item["id"]: item for item in items}


def _envelope(payload: dict) -> dict:
    payload["model"] = {"version": MODEL.metadata.get("version"), "data_source": MODEL.metadata.get("data_source")}
    note = _model_note()
    if note:
        payload["model"]["warning"] = note
    return payload


# --- Core service functions (shared by REST and MCP) ---------------------------
def svc_predict_video(video: str) -> dict:
    video_id = yt.extract_video_id(video)
    if not video_id:
        raise ValueError("Could not find a YouTube video ID in that input. Pass a URL or an 11-character ID.")
    client = _client()
    try:
        items = _cached(f"video:{video_id}", lambda: client.videos([video_id]))
        if not items:
            raise ValueError(f"Video {video_id} was not found or is private.")
        item = items[0]
        channels = _channel_map(client, [item["snippet"]["channelId"]])
        obs = yt.observation_from_items(item, channels.get(item["snippet"]["channelId"]))
        result = {"video": _video_summary(item), "forecast": MODEL.predict([obs])[0]}
    finally:
        client.close()
    return _envelope(result)


def svc_rising(category: str | None = None, limit: int = 10, max_age_hours: float = 72.0) -> dict:
    cat = _category(category)
    client = _client()
    try:
        items = _cached(f"popular:{cat}", lambda: client.most_popular(config.REGION_CODE, cat))
        now = datetime.now(timezone.utc)
        fresh = [i for i in items if (now - parse_time(i["snippet"]["publishedAt"])).total_seconds() / 3600 <= max_age_hours]
        channels = _channel_map(client, [i["snippet"]["channelId"] for i in fresh])
        obs = [yt.observation_from_items(i, channels.get(i["snippet"]["channelId"]), now) for i in fresh]
        preds = MODEL.predict(obs) if obs else []
    finally:
        client.close()
    rows = [{**_video_summary(i), **p} for i, p in zip(fresh, preds)]
    rows.sort(key=lambda r: (r["breakout_score"] is not None, r["breakout_score"] or 0), reverse=True)
    return _envelope({
        "scope": f"Videos on YouTube India's trending chart ({config.CATEGORY_NAMES.get(cat, 'all categories')}) "
                 f"published in the last {max_age_hours:g} hours, ranked by forecast breakout score.",
        "count": len(rows[:limit]),
        "videos": rows[:limit],
    })


def svc_channel_momentum(channel: str, uploads: int = 12) -> dict:
    ref = yt.parse_channel_ref(channel)
    if not ref:
        raise ValueError("Pass a channel URL, @handle or channel ID (starts with UC).")
    client = _client()
    try:
        if ref[0] == "id":
            found = client.channels([ref[1]])
            chan = found[0] if found else None
        else:
            chan = client.channel_by_handle(ref[1])
        if not chan:
            raise ValueError(f"Channel '{channel}' was not found.")
        upload_ids = [v for v, _ in client.recent_upload_ids(chan["id"], max_results=min(max(uploads, 3), 25))]
        items = client.videos(upload_ids) if upload_ids else []
    finally:
        client.close()
    now = datetime.now(timezone.utc)
    obs = [yt.observation_from_items(i, chan, now) for i in items]
    preds = MODEL.predict(obs) if obs else []
    rec = yt.channel_record(chan)
    avg = rec["views"] / rec["videos"] if rec["videos"] else None
    videos = [{**_video_summary(i), **p} for i, p in zip(items, preds)]
    scores = [v["breakout_score"] for v in videos if v["breakout_score"] is not None]
    half = len(scores) // 2
    trend = None
    if half >= 2:
        recent, older = statistics.median(scores[:half]), statistics.median(scores[half:])
        trend = "rising" if recent > older * 1.2 else "cooling" if recent < older / 1.2 else "steady"
    return _envelope({
        "channel": {"id": chan["id"], "title": rec["channel_title"], "subscribers": rec["subs"],
                    "lifetime_avg_views_per_video": int(avg) if avg else None},
        "median_breakout_score_recent_uploads": round(statistics.median(scores), 2) if scores else None,
        "momentum_trend": trend,
        "uploads": videos,
    })


def svc_predict_from_stats(**kwargs) -> dict:
    published = kwargs.pop("published_at", None)
    age = kwargs["age_hours"]
    published_dt = parse_time(published) if published else datetime.fromtimestamp(time.time() - age * 3600, timezone.utc)
    obs = Observation(published_at=published_dt, **kwargs)
    return _envelope({"forecast": MODEL.predict([obs])[0]})


def _safe(fn, *args, **kwargs) -> dict:
    """Turn expected failures into readable tool results instead of stack traces."""
    try:
        return fn(*args, **kwargs)
    except yt.MissingAPIKey as exc:
        return {"error": str(exc), "hint": "Use predict_from_stats meanwhile; it needs no API key."}
    except (ValueError, yt.YouTubeError) as exc:
        return {"error": str(exc)}


# --- MCP server ---------------------------------------------------------------
mcp = MCPServer(
    name="creator-momentum",
    title="Creator Momentum (YouTube India)",
    version=__version__,
    instructions=(
        "Forecasts how many views a YouTube video will have 7 days after publishing, focused on India. "
        "breakout_score = forecast day-7 views / the channel's lifetime average views per video "
        "(>=3 breakout, >=1.5 above usual, 0.67-1.5 typical, <0.67 below usual). range_80pct is an 80% "
        "prediction interval. Always mention the model's data_source and any warning to the user. "
        "Forecasts are most reliable for videos 6-72 hours old."
    ),
)


@mcp.tool(title="Forecast a YouTube video's day-7 views")
def predict_video(video: str) -> dict:
    """Forecast day-7 views and a breakout score for one public YouTube video.

    Args:
        video: A YouTube URL (watch, youtu.be or shorts link) or an 11-character video ID.
    """
    return _safe(svc_predict_video, video)


@mcp.tool(title="Find rising videos in India")
def rising_videos(category: str = "all", limit: int = 10, max_age_hours: float = 72.0) -> dict:
    """Rank recent videos on YouTube India's trending chart by forecast breakout score.

    Args:
        category: 'all' or a category name/ID, e.g. 'Education', 'Gaming', 'News', 'Science & Technology'.
        limit: How many videos to return (1-50).
        max_age_hours: Only consider videos published within this many hours.
    """
    return _safe(svc_rising, category, max(1, min(limit, 50)), max_age_hours)


@mcp.tool(title="Check a channel's momentum")
def channel_momentum(channel: str, uploads: int = 12) -> dict:
    """Score a channel's latest uploads against its own average and report whether momentum is rising.

    Args:
        channel: Channel URL, @handle or channel ID (UC...).
        uploads: Number of recent uploads to analyse (3-25).
    """
    return _safe(svc_channel_momentum, channel, uploads)


@mcp.tool(title="Forecast from raw stats (no API key needed)")
def predict_from_stats(views: float, age_hours: float, channel_subs: float, channel_views: float,
                       channel_videos: float, likes: float = 0, comments: float = 0, duration_sec: float = 600,
                       category_id: int = 24, title: str = "", published_at: str | None = None) -> dict:
    """Forecast day-7 views from numbers you provide (e.g. copied from YouTube Studio or a video page).

    Args:
        views: Current view count.
        age_hours: Hours since the video was published.
        channel_subs: Channel subscriber count.
        channel_views: Channel lifetime total views.
        channel_videos: Number of videos on the channel.
        likes: Current like count.
        comments: Current comment count.
        duration_sec: Video length in seconds (<=180 is treated as a Short).
        category_id: YouTube category ID (24 Entertainment, 27 Education, 28 Sci & Tech, 20 Gaming, 10 Music).
        title: Video title (used for simple title features).
        published_at: Optional ISO timestamp; defaults to now minus age_hours.
    """
    return _safe(svc_predict_from_stats, views=views, age_hours=age_hours, channel_subs=channel_subs,
                 channel_views=channel_views, channel_videos=channel_videos, likes=likes, comments=comments,
                 duration_sec=duration_sec, category_id=category_id, title=title, published_at=published_at)


@mcp.tool(title="Model info")
def model_info() -> dict:
    """Describe the deployed model: version, training data source, size and accuracy metrics."""
    return MODEL.info()


MCP_PATH = f"/mcp/{ACCESS_TOKEN}" if ACCESS_TOKEN else "/mcp"
mcp_app = mcp.streamable_http_app(streamable_http_path=MCP_PATH, stateless_http=True, json_response=True,
                                  host="0.0.0.0")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    async with mcp.session_manager.run():
        yield


# --- REST API -------------------------------------------------------------------
app = FastAPI(title="Creator Momentum API", version=__version__, lifespan=lifespan,
              description="Forecast day-7 YouTube views for Indian videos. See the project README.")


def _check_token(token: str | None) -> None:
    if ACCESS_TOKEN and token != ACCESS_TOKEN:
        raise HTTPException(status_code=401, detail="Missing or invalid X-Access-Token header.")


def _rest(result: dict) -> dict:
    if "error" in result:
        raise HTTPException(status_code=400, detail=result)
    return result


class StatsRequest(BaseModel):
    views: float = Field(..., ge=0)
    age_hours: float = Field(..., gt=0)
    channel_subs: float = Field(..., ge=0)
    channel_views: float = Field(..., ge=0)
    channel_videos: float = Field(..., ge=0)
    likes: float = 0
    comments: float = 0
    duration_sec: float = 600
    category_id: int = 24
    title: str = ""
    published_at: str | None = None


@app.get("/")
def root() -> dict:
    return {"service": "creator-momentum", "version": __version__, "docs": "/docs", "health": "/health",
            "mcp": "/mcp/<token>" if ACCESS_TOKEN else "/mcp"}


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_version": MODEL.metadata.get("version"),
            "data_source": MODEL.metadata.get("data_source"),
            "youtube_api_configured": bool(os.environ.get("YOUTUBE_API_KEY"))}


@app.get("/model")
def model() -> dict:
    return MODEL.info()


@app.post("/predict")
def predict(body: StatsRequest) -> dict:
    return _rest(_safe(svc_predict_from_stats, **body.model_dump()))


@app.get("/v1/video")
def video(video: str = Query(..., description="YouTube URL or video ID"),
          x_access_token: str | None = Header(default=None)) -> dict:
    _check_token(x_access_token)
    return _rest(_safe(svc_predict_video, video))


@app.get("/v1/rising")
def rising(category: str = "all", limit: int = Query(10, ge=1, le=50), max_age_hours: float = 72.0,
           x_access_token: str | None = Header(default=None)) -> dict:
    _check_token(x_access_token)
    return _rest(_safe(svc_rising, category, limit, max_age_hours))


@app.get("/v1/channel")
def channel(channel: str, uploads: int = Query(12, ge=3, le=25),
            x_access_token: str | None = Header(default=None)) -> dict:
    _check_token(x_access_token)
    return _rest(_safe(svc_channel_momentum, channel, uploads))


app.mount("/", mcp_app)
