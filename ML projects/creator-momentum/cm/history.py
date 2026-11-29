"""Prediction history: persist every forecast, attach real day-7 outcomes, summarise accuracy.

Storage is a Supabase Postgres project reached through four token-checked RPC functions
(see db/001_prediction_history.sql). The service only needs the project URL, the public
(anon/publishable) key and the shared token:

  SUPABASE_URL, SUPABASE_KEY, CM_DB_TOKEN

When they are not set, history is disabled and every other feature keeps working.
"""

from __future__ import annotations

import logging
import math
import os
import statistics
from datetime import datetime, timezone
from typing import Iterable, Protocol

import httpx

from . import config
from .features import parse_time

log = logging.getLogger("cm.history")

OBSERVED_WINDOW_HOURS = (156.0, 216.0)  # an outcome read in this window counts as "observed"
TEST_TOOLS = {"smoke_test"}


class Store(Protocol):
    def log(self, rows: list[dict]) -> int: ...
    def history(self, days: int, video_id: str | None, limit: int) -> list[dict]: ...
    def due(self, limit: int) -> list[dict]: ...
    def set_outcomes(self, rows: list[dict]) -> int: ...


class HistoryUnavailable(RuntimeError):
    pass


class SupabaseStore:
    """Thin client for the cm_* RPC functions (PostgREST)."""

    def __init__(self, url: str, key: str, token: str, timeout: float = 10.0, transport=None):
        headers = {"apikey": key, "Content-Type": "application/json"}
        if key.startswith("eyJ"):  # legacy JWT anon key also goes in Authorization
            headers["Authorization"] = f"Bearer {key}"
        self.token = token
        self._http = httpx.Client(base_url=url.rstrip("/") + "/rest/v1/rpc", headers=headers,
                                  timeout=timeout, transport=transport)

    @classmethod
    def from_env(cls) -> "SupabaseStore | None":
        url, key, token = (os.environ.get(k, "").strip() for k in ("SUPABASE_URL", "SUPABASE_KEY", "CM_DB_TOKEN"))
        return cls(url, key, token) if url and key and token else None

    def _rpc(self, fn: str, **params):
        response = self._http.post(f"/{fn}", json={"p_token": self.token, **params})
        if response.status_code >= 300:
            raise HistoryUnavailable(f"history store {fn} failed ({response.status_code}): {response.text[:200]}")
        return response.json()

    def log(self, rows: list[dict]) -> int:
        return int(self._rpc("cm_log_predictions", p_rows=rows)) if rows else 0

    def history(self, days: int = 30, video_id: str | None = None, limit: int = 200) -> list[dict]:
        return self._rpc("cm_history", p_days=days, p_video_id=video_id, p_limit=limit) or []

    def due(self, limit: int = 50) -> list[dict]:
        return self._rpc("cm_due_outcomes", p_limit=limit) or []

    def set_outcomes(self, rows: list[dict]) -> int:
        return int(self._rpc("cm_set_outcomes", p_rows=rows)) if rows else 0


class MemoryStore:
    """In-memory store with the same behaviour, for tests and local runs."""

    def __init__(self):
        self.rows: list[dict] = []

    def log(self, rows: list[dict]) -> int:
        now = datetime.now(timezone.utc).isoformat()
        for r in rows:
            self.rows.append({**r, "id": len(self.rows) + 1, "created_at": now,
                              "outcome_status": "pending" if r.get("video_id") else "n/a"})
        return len(rows)

    def history(self, days: int = 30, video_id: str | None = None, limit: int = 200) -> list[dict]:
        rows = [r for r in self.rows if video_id is None or r.get("video_id") == video_id]
        return list(reversed(rows))[:limit]

    def due(self, limit: int = 50) -> list[dict]:
        now = datetime.now(timezone.utc)
        out = [r for r in self.rows if r["outcome_status"] == "pending" and r.get("video_id") and r.get("published_at")
               and (now - parse_time(r["published_at"])).total_seconds() / 3600 >= config.HORIZON_HOURS]
        return out[:limit]

    def set_outcomes(self, rows: list[dict]) -> int:
        by_id = {r["id"]: r for r in self.rows}
        for upd in rows:
            target = by_id.get(upd["id"])
            if target and target["outcome_status"] == "pending":
                target.update(upd)
        return len(rows)


# --- Building rows ---------------------------------------------------------------
def prediction_rows(tool: str, items: Iterable[tuple[dict | None, dict]], model_meta: dict) -> list[dict]:
    """items: (video summary or None, forecast) pairs as produced by the service layer."""
    rows = []
    for video, fc in items:
        if fc.get("age_hours") is not None and fc["age_hours"] >= config.HORIZON_HOURS:
            continue  # already past day 7: nothing to forecast
        low, high = (fc.get("range_80pct") or [None, None])[:2]
        video = video or {}
        rows.append({
            "tool": tool,
            "video_id": video.get("video_id"),
            "title": video.get("title"),
            "channel": video.get("channel"),
            "category": video.get("category"),
            "published_at": video.get("published_at"),
            "age_hours": fc.get("age_hours"),
            "current_views": fc.get("current_views"),
            "predicted_views_day7": fc.get("predicted_views_day7"),
            "range_low": low,
            "range_high": high,
            "breakout_score": fc.get("breakout_score"),
            "verdict": fc.get("verdict"),
            "channel_avg_views": fc.get("channel_avg_views"),
            "model_version": model_meta.get("version"),
            "data_source": model_meta.get("data_source"),
        })
    return rows


# --- Outcomes ---------------------------------------------------------------------
def estimate_day7(age0: float | None, views0: float | None, age1: float, views1: float) -> tuple[int, str]:
    """Views at 168h from the prediction-time point (age0, views0) and a later reading (age1, views1).

    Read inside 156-216h -> taken as observed. Read later -> interpolate log(views) against
    log(age) between the two points, which follows the decelerating shape of view growth.
    """
    lo, hi = OBSERVED_WINDOW_HOURS
    if lo <= age1 <= hi or not age0 or not views0 or age0 >= config.HORIZON_HOURS or views0 <= 0 or views1 < views0:
        return int(views1), "observed"
    t = (math.log(config.HORIZON_HOURS) - math.log(age0)) / (math.log(age1) - math.log(age0))
    est = math.exp(math.log(views0) + t * (math.log(max(views1, 1)) - math.log(views0)))
    return int(round(est)), "interpolated"


def resolve_outcomes(store: Store, client, now: datetime | None = None, limit: int = 50) -> dict:
    """Attach day-7 outcomes to predictions whose videos are now older than 7 days."""
    now = now or datetime.now(timezone.utc)
    due = store.due(limit)
    if not due:
        return {"checked": 0, "resolved": 0}
    ids = sorted({d["video_id"] for d in due})
    items = {i["id"]: i for i in client.videos(ids)}
    updates = []
    for d in due:
        item = items.get(d["video_id"])
        if not item:
            updates.append({"id": d["id"], "actual_views_day7": None, "actual_observed_age_hours": None,
                            "actual_method": None, "outcome_status": "unavailable"})
            continue
        views1 = float(item.get("statistics", {}).get("viewCount", 0) or 0)
        age1 = (now - parse_time(item["snippet"]["publishedAt"])).total_seconds() / 3600
        actual, method = estimate_day7(d.get("age_hours"), d.get("current_views"), age1, views1)
        updates.append({"id": d["id"], "actual_views_day7": actual, "actual_observed_age_hours": round(age1, 1),
                        "actual_method": method, "outcome_status": "resolved"})
    store.set_outcomes(updates)
    return {"checked": len(due), "resolved": sum(u["outcome_status"] == "resolved" for u in updates)}


# --- Accuracy summary ----------------------------------------------------------------
def summarize(rows: list[dict]) -> dict:
    resolved = [r for r in rows if r.get("outcome_status") == "resolved" and r.get("actual_views_day7")]
    errors, inside, ratios = [], [], []
    breakout_pred = breakout_hit = 0
    for r in resolved:
        actual, pred = float(r["actual_views_day7"]), float(r.get("predicted_views_day7") or 0)
        errors.append(abs(pred - actual) / max(actual, 1.0))
        ratios.append(pred / max(actual, 1.0))
        if r.get("range_low") is not None and r.get("range_high") is not None:
            inside.append(float(r["range_low"]) <= actual <= float(r["range_high"]))
        if (r.get("breakout_score") or 0) >= 3:
            breakout_pred += 1
            avg = r.get("channel_avg_views")
            if avg and actual / avg >= 3:
                breakout_hit += 1
    statuses: dict[str, int] = {}
    for r in rows:
        statuses[r.get("outcome_status", "unknown")] = statuses.get(r.get("outcome_status", "unknown"), 0) + 1
    return {
        "predictions": len(rows),
        "videos": len({r["video_id"] for r in rows if r.get("video_id")}),
        "by_status": statuses,
        "resolved": len(resolved),
        "median_abs_pct_error": round(statistics.median(errors), 3) if errors else None,
        "within_80pct_range": round(sum(inside) / len(inside), 3) if inside else None,
        "median_forecast_to_actual": round(statistics.median(ratios), 3) if ratios else None,
        "breakouts_predicted": breakout_pred,
        "breakouts_confirmed": breakout_hit,
        "interpolated_outcomes": sum(1 for r in resolved if r.get("actual_method") == "interpolated"),
    }
