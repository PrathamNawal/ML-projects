"""API and MCP service tests against the bundled model and a fake YouTube API."""

from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from app import server
from cm.youtube import YouTubeClient

from .conftest import handler


@pytest.fixture(scope="module")
def api():
    # The MCP session manager may only start once per process, so share one client per module.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(server, "_client", lambda: YouTubeClient(api_key="k", transport=httpx.MockTransport(handler)))
        server._cache.clear()
        yield TestClient(server.app)  # REST only; MCP lifespan not needed


def test_health_and_model(api):
    health = api.get("/health").json()
    assert health["status"] == "ok" and health["model_version"]
    info = api.get("/model").json()
    assert "metrics" in info and info["data_source"] in {"synthetic", "real"}


def test_predict_from_stats(api):
    body = {"views": 20000, "age_hours": 12, "channel_subs": 3e5, "channel_views": 6e7, "channel_videos": 500}
    out = api.post("/predict", json=body).json()["forecast"]
    low, high = out["range_80pct"]
    assert low <= out["predicted_views_day7"] <= high
    assert out["predicted_views_day7"] >= body["views"]


def test_predict_video(api):
    out = api.get("/v1/video", params={"video": "https://youtu.be/vidAAAAAAA1"}).json()
    assert out["video"]["video_id"] == "vidAAAAAAA1"
    assert out["forecast"]["breakout_score"] is not None


def test_old_video_returns_current_views(api):
    out = api.get("/v1/video", params={"video": "vidAAAAAAA4"}).json()["forecast"]
    assert out["predicted_views_day7"] == out["current_views"]


def test_rising_and_channel(api):
    rising = api.get("/v1/rising", params={"category": "Science"}).json()
    assert rising["count"] == 3
    scores = [v["breakout_score"] for v in rising["videos"]]
    assert scores == sorted(scores, reverse=True)
    chan = api.get("/v1/channel", params={"channel": "@techguru"}).json()
    assert chan["channel"]["subscribers"] == 100000
    assert len(chan["uploads"]) == 2


def test_errors_are_readable(api):
    assert api.get("/v1/video", params={"video": "nope"}).status_code == 400
    assert api.get("/v1/rising", params={"category": "Cooking on Mars"}).status_code == 400


def test_mcp_tools_registered():
    import asyncio

    names = {t.name for t in asyncio.run(server.mcp.list_tools())}
    assert names == {"predict_video", "rising_videos", "channel_momentum", "prediction_history",
                     "predict_from_stats", "model_info"}
