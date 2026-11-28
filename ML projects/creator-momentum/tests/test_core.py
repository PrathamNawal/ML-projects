"""Unit tests for features, labelling, the YouTube client and the collector."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pandas as pd

from cm import config, synthetic
from cm.collect import run as collect_run
from cm.dataset import build_training_frame, label_views_at_horizon
from cm.features import FEATURES, Observation, featurize, parse_iso_duration
from cm.youtube import extract_video_id, parse_channel_ref

from .conftest import NOW


def test_parse_iso_duration():
    assert parse_iso_duration("PT4M13S") == 253
    assert parse_iso_duration("PT1H") == 3600
    assert parse_iso_duration("P1DT2H") == 93600
    assert math.isnan(parse_iso_duration(None))


def test_extract_video_id_variants():
    for text in ["https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=10", "https://youtu.be/dQw4w9WgXcQ",
                 "https://youtube.com/shorts/dQw4w9WgXcQ", "dQw4w9WgXcQ"]:
        assert extract_video_id(text) == "dQw4w9WgXcQ"
    assert extract_video_id("not a video") is None


def test_parse_channel_ref():
    assert parse_channel_ref("https://www.youtube.com/@techguru") == ("handle", "techguru")
    assert parse_channel_ref("UC" + "x" * 22) == ("id", "UC" + "x" * 22)


def test_featurize_has_every_feature_and_flags_shorts():
    obs = Observation(views=1000, likes=50, comments=5, age_hours=6, published_at=NOW - timedelta(hours=6),
                      duration_sec=45, category_id=24, title="नया Trailer 2026?", channel_subs=1e5,
                      channel_views=1e7, channel_videos=100)
    row = featurize(obs)
    assert set(FEATURES) <= set(row)
    assert row["is_short"] == 1.0
    assert row["title_devanagari_frac"] > 0
    assert row["views_vs_channel_avg"] == 1000 / 1e5


def test_label_interpolates_day7():
    snaps = pd.DataFrame({"age_hours": [100, 160, 176], "views": [1000, 2000, 4000]})
    value = label_views_at_horizon(snaps)
    assert math.log1p(2000) < value < math.log1p(4000)
    assert label_views_at_horizon(pd.DataFrame({"age_hours": [10, 50], "views": [1, 2]})) is None


def test_training_frame_from_synthetic():
    videos, snaps = synthetic.generate(n_channels=30, n_videos=60, seed=1)
    frame = build_training_frame(videos, snaps)
    assert not frame.empty
    assert (frame["target"] >= 0).all()
    assert frame["age_hours"].between(config.MIN_OBS_AGE_HOURS, config.MAX_OBS_AGE_HOURS).all()


def test_collector_tracks_uploads_and_snapshots(fake_client):
    client = fake_client()
    empty_videos = pd.DataFrame(columns=["video_id", "channel_id", "published_at", "title", "duration_sec",
                                         "category_id"])
    videos, channels, snaps, summary = collect_run(client, empty_videos, pd.DataFrame(), NOW, budget=500)
    # The 300h-old video is outside the tracking window; the other three are tracked.
    assert set(videos["video_id"]) == {"vidAAAAAAA1", "vidAAAAAAA2", "vidAAAAAAA3"}
    assert len(snaps) == 3
    assert snaps["channel_subs"].notna().all()
    assert summary["discovered_channels"] == 3
    assert channels["last_checked_at"].notna().all()

    # A second run soon after does not re-check channels but snapshots tracked videos again.
    later = NOW + timedelta(hours=4)
    client2 = fake_client()
    videos2, channels2, snaps2, summary2 = collect_run(client2, videos, channels, later, budget=500)
    assert len(snaps2) == 3
    assert summary2["new_videos"] == 0


def test_collector_respects_budget(fake_client):
    client = fake_client()
    _, _, snaps, summary = collect_run(client, pd.DataFrame(), pd.DataFrame(), NOW, budget=3)
    assert summary["units_used"] <= 3
