"""Prediction history: storage contract, outcome resolution, accuracy summary, MCP App wiring."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from fastapi.testclient import TestClient

from app import server
from cm import history as hist
from cm.youtube import YouTubeClient

from .conftest import VIDEOS, handler


def fake_yt():
    return YouTubeClient(api_key="k", transport=httpx.MockTransport(handler))


def test_estimate_day7_observed_and_interpolated():
    assert hist.estimate_day7(20, 1000, 170, 5000) == (5000, "observed")
    est, method = hist.estimate_day7(20, 1000, 400, 9000)
    assert method == "interpolated" and 1000 < est < 9000


def test_resolve_outcomes_marks_matured_predictions():
    store = hist.MemoryStore()
    old = VIDEOS["vidAAAAAAA4"]  # 300h old in the fake API, 900k views now
    store.log([{"tool": "predict_video", "video_id": "vidAAAAAAA4", "published_at": old["snippet"]["publishedAt"],
                "age_hours": 20, "current_views": 100_000, "predicted_views_day7": 500_000,
                "range_low": 300_000, "range_high": 800_000}])
    store.log([{"tool": "predict_video", "video_id": "vidAAAAAAA1",  # only 10h old: not due
                "published_at": VIDEOS["vidAAAAAAA1"]["snippet"]["publishedAt"], "age_hours": 5}])
    out = hist.resolve_outcomes(store, fake_yt())
    assert out == {"checked": 1, "resolved": 1}
    row = store.rows[0]
    assert row["outcome_status"] == "resolved" and row["actual_method"] == "interpolated"
    assert 100_000 < row["actual_views_day7"] < 900_000
    assert store.rows[1]["outcome_status"] == "pending"


def test_summarize_accuracy():
    rows = [
        {"video_id": "a", "outcome_status": "resolved", "predicted_views_day7": 110, "actual_views_day7": 100,
         "range_low": 80, "range_high": 140, "breakout_score": 3.5, "channel_avg_views": 30},
        {"video_id": "b", "outcome_status": "resolved", "predicted_views_day7": 50, "actual_views_day7": 100,
         "range_low": 40, "range_high": 70, "breakout_score": 1.0, "channel_avg_views": 100},
        {"video_id": "c", "outcome_status": "pending", "predicted_views_day7": 10},
    ]
    s = hist.summarize(rows)
    assert s["predictions"] == 3 and s["resolved"] == 2
    assert s["within_80pct_range"] == 0.5
    assert s["breakouts_predicted"] == 1 and s["breakouts_confirmed"] == 1
    assert s["by_status"] == {"resolved": 2, "pending": 1}


def test_supabase_store_sends_token_and_headers():
    seen = {}

    def rpc(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["headers"] = dict(request.headers)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=1)

    store = hist.SupabaseStore("https://x.supabase.co", "eyJabc", "tok", transport=httpx.MockTransport(rpc))
    assert store.log([{"tool": "t"}]) == 1
    assert seen["path"] == "/rest/v1/rpc/cm_log_predictions"
    assert seen["body"]["p_token"] == "tok" and seen["headers"]["authorization"] == "Bearer eyJabc"


@pytest.fixture(scope="module")
def api_with_store():
    with pytest.MonkeyPatch.context() as mp:
        store = hist.MemoryStore()
        mp.setattr(server, "STORE", store)
        mp.setattr(server, "_client", fake_yt)
        server._cache.clear()
        yield TestClient(server.app), store  # REST only; MCP lifespan not needed


def test_forecasts_are_recorded_and_listed(api_with_store):
    client, store = api_with_store
    client.get("/v1/video", params={"video": "vidAAAAAAA1"})
    client.get("/v1/rising")
    client.post("/predict", json={"views": 1, "age_hours": 2, "channel_subs": 1, "channel_views": 10,
                                  "channel_videos": 1}, headers={"X-CM-Test": "1"})
    tools = [r["tool"] for r in store.rows]
    assert "predict_video" in tools and "rising_videos" in tools and "smoke_test" in tools
    out = client.get("/v1/history").json()
    assert all(r["tool"] != "smoke_test" for r in out["history"])  # test traffic hidden by default
    assert out["summary"]["predictions"] == len(out["history"]) > 0
    assert client.get("/health").json()["history_configured"] is True


def test_history_disabled_message(monkeypatch):
    monkeypatch.setattr(server, "STORE", None)
    result = server.prediction_history()
    assert "not configured" in result["error"]


def test_mcp_app_wiring():
    tools = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
    assert set(tools) == {"predict_video", "rising_videos", "channel_momentum", "prediction_history",
                          "predict_from_stats", "model_info"}
    for name in ("predict_video", "rising_videos", "channel_momentum", "prediction_history"):
        assert tools[name].meta["ui"]["resourceUri"] == server.UI_URI
    assert "ui" not in (tools["model_info"].meta or {})
    contents = asyncio.run(server.mcp.read_resource(server.UI_URI))
    content = list(contents)[0]
    assert content.mime_type == "text/html;profile=mcp-app"
    assert "ui/initialize" in content.content and "ui/notifications/tool-result" in content.content


def test_only_token_holders_can_write_history(api_with_store, monkeypatch):
    client, store = api_with_store
    monkeypatch.setattr(server, "ACCESS_TOKEN", "secret")
    body = {"views": 1000, "age_hours": 2, "channel_subs": 1, "channel_views": 10, "channel_videos": 1,
            "title": "from a stranger"}
    before = len(store.rows)
    for headers in ({}, {"X-Access-Token": "wrong"}):
        assert client.post("/predict", json=body, headers=headers).status_code == 200
    assert len(store.rows) == before
    assert client.post("/predict", json=body, headers={"X-Access-Token": "secret"}).status_code == 200
    assert len(store.rows) == before + 1
