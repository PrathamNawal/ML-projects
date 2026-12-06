"""Collection cadence: the due rule, the external dispatcher, and the gap metric it should achieve.

Regression context (docs/DECISIONS.md #24): GitHub's scheduler fired only 11 of ~144 hourly attempts between
Nov 30 and Dec 6 2026, so `collection_gap_p90_hours` was red (> 9 h). The fix moves the hourly tick to an
external cron that calls `cm.cadence dispatch` every 30 minutes.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone

import numpy as np

from cm import cadence

T0 = datetime(2026, 12, 1, 0, 17, tzinfo=timezone.utc)
REPO, TAG, WF = "o/r", "creator-momentum-data", "collect.yml"


def _name(ts: datetime) -> str:
    return f"snapshots-{ts.strftime(cadence.STAMP_FORMAT)}.parquet"


def _p90(starts: list[datetime]) -> float:
    """Same calculation as scorecard.collection_gap_p90_hours."""
    gaps = np.diff(sorted(t.timestamp() for t in starts)) / 3600
    return float(np.percentile(gaps, 90))


class FakeGitHub:
    def __init__(self, names: list[str] | None, in_flight: bool = False):
        self.names, self.in_flight, self.posts = names, in_flight, []

    def __call__(self, method: str, path: str, body: dict | None) -> dict:
        if method == "POST":
            self.posts.append((path, body))
            return {}
        if path.endswith(f"/releases/tags/{TAG}"):
            if self.names is None:
                import urllib.error
                raise urllib.error.HTTPError(path, 404, "Not Found", {}, None)
            return {"id": 7}
        if "/releases/7/assets" in path:
            page = int(path.rsplit("page=", 1)[1])
            return [{"name": n} for n in self.names[(page - 1) * 100: page * 100]]
        if "/runs?status=" in path:
            return {"total_count": int(self.in_flight)}
        raise AssertionError(path)


def test_snapshot_stamp_parsing_and_newest():
    assert cadence.snapshot_time("snapshots-20261203T092533Z.parquet") == datetime(2026, 12, 3, 9, 25, 33,
                                                                                    tzinfo=timezone.utc)
    assert cadence.snapshot_time("videos.parquet") is None
    assert cadence.snapshot_time("snapshots-garbage.parquet") is None
    names = ["videos.parquet", _name(T0), _name(T0 + timedelta(hours=4)), "channels.parquet"]
    assert cadence.newest_snapshot(names) == T0 + timedelta(hours=4)
    assert cadence.newest_snapshot(["videos.parquet"]) is None


def test_is_due_boundary():
    assert cadence.is_due(None, T0)
    assert not cadence.is_due(T0, T0 + timedelta(hours=3, minutes=29), 3.5)
    assert cadence.is_due(T0, T0 + timedelta(hours=3, minutes=30), 3.5)


def test_dispatch_only_when_due_and_idle():
    recent = FakeGitHub([_name(T0)])
    assert cadence.dispatch(REPO, TAG, WF, "master", T0 + timedelta(hours=2), 3.5, recent).startswith("skip")
    assert recent.posts == []

    busy = FakeGitHub([_name(T0)], in_flight=True)
    assert "already queued" in cadence.dispatch(REPO, TAG, WF, "master", T0 + timedelta(hours=5), 3.5, busy)
    assert busy.posts == []

    stale = FakeGitHub([_name(T0)])
    assert cadence.dispatch(REPO, TAG, WF, "master", T0 + timedelta(hours=4), 3.5, stale).startswith("dispatched")
    assert stale.posts == [(f"/repos/{REPO}/actions/workflows/{WF}/dispatches",
                            {"ref": "master", "inputs": {"force": "false"}})]


def test_dispatch_reads_every_asset_page_and_handles_missing_release():
    # 150 old files plus the newest on page 2: the newest must still be found.
    names = [_name(T0 - timedelta(hours=4 * i)) for i in range(1, 151)] + [_name(T0)]
    gh = FakeGitHub(names)
    assert cadence.dispatch(REPO, TAG, WF, "master", T0 + timedelta(hours=1), 3.5, gh).startswith("skip")
    fresh = FakeGitHub(None)
    assert cadence.dispatch(REPO, TAG, WF, "master", T0, 3.5, fresh).startswith("dispatched")


def simulate(ticks: list[datetime], min_gap: float = cadence.DEFAULT_MIN_GAP_HOURS, run_minutes: float = 8.0, seed: int = 0) -> list[datetime]:
    """Replay dispatcher ticks: dispatch when due and idle, run starts after a short queue delay.

    A snapshot is visible in the release only once the run has finished (`run_minutes`).
    """
    rng = random.Random(seed)
    starts: list[datetime] = []
    busy_until = None
    for tick in sorted(ticks):
        visible = [s for s in starts if s + timedelta(minutes=run_minutes) <= tick]
        if busy_until and tick < busy_until:
            continue
        if cadence.is_due(max(visible) if visible else None, tick, min_gap):
            start = tick + timedelta(minutes=rng.uniform(0.2, 15))
            starts.append(start)
            busy_until = start + timedelta(minutes=run_minutes)
    return starts


def test_half_hourly_external_ticks_meet_the_5h_target_even_with_missed_ticks():
    week = [T0 + timedelta(minutes=30 * i) for i in range(2 * 24 * 7)]
    reliable = simulate(week)
    assert _p90(reliable) <= 4.3
    assert 40 <= len(reliable) <= 43  # ~6 runs/day: quota and Actions minutes stay inside budget
    for seed in range(5):
        rng = random.Random(seed)
        lossy = simulate([t for t in week if rng.random() > 0.20], seed=seed)  # 20% of ticks lost
        assert _p90(lossy) <= 4.8


def test_observed_github_schedule_explains_the_red_metric():
    # Scheduled run start times actually delivered by GitHub for the hourly ":41" cron (Nov 30 - Dec 6 2026).
    fired = ["2026-11-30T20:29", "2026-12-01T09:34", "2026-12-02T07:14", "2026-12-03T09:24", "2026-12-04T07:00",
             "2026-12-04T16:23", "2026-12-04T23:30", "2026-12-05T04:42", "2026-12-05T14:41", "2026-12-05T22:27",
             "2026-12-06T03:28"]
    ticks = [datetime.fromisoformat(f).replace(tzinfo=timezone.utc) for f in fired]
    starts = simulate(ticks)
    assert len(starts) == len(ticks)  # the gate never skipped one: every delivered tick was already overdue
    assert _p90(starts) > 9  # red, as measured on real data
