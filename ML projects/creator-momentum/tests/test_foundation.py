"""Tests for the model-foundation guarantees (P0/P1 review items).

Each test pins down one property that would otherwise fail silently:
leakage-free splits, time-respecting channel baselines, data validation,
calibrated intervals, the champion/challenger gate, model signature checks,
the scorecard decision rule and adaptive collection.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import joblib
import numpy as np
import pandas as pd
import pytest

from cm import collect, scorecard, synthetic
from cm.dataset import attach_channel_recent, build_training_frame, validate, video_outcomes
from cm.model import ModelSignatureError, MomentumModel
from cm.train import release_gate, time_split, train

T0 = datetime(2026, 11, 1, tzinfo=timezone.utc)


def _series(vid: str, views: list[float], start_age: float = 2.0, step: float = 8.0) -> list[dict]:
    return [{"video_id": vid, "observed_at": (T0 + timedelta(hours=start_age + i * step)).isoformat(),
             "age_hours": start_age + i * step, "views": v, "likes": v / 20, "comments": v / 200,
             "channel_subs": 1e5, "channel_views": 1e7, "channel_videos": 100} for i, v in enumerate(views)]


def _video(vid: str, channel: str = "UCc", hours_after: float = 0.0, duration: float = 600) -> dict:
    return {"video_id": vid, "channel_id": channel, "published_at": (T0 + timedelta(hours=hours_after)).isoformat(),
            "title": "t", "duration_sec": duration, "category_id": 24}


def test_validation_drops_reversals_and_frozen_counters():
    growing = list(np.linspace(100, 5000, 25))
    reversed_ = growing.copy()
    reversed_[10] = reversed_[9] * 0.5          # 50% drop -> unreliable series
    frozen = [700.0] * 25                       # stuck counter for 200h
    videos = pd.DataFrame([_video("ok"), _video("rev"), _video("frz")])
    snaps = pd.DataFrame(_series("ok", growing) + _series("rev", reversed_) + _series("frz", frozen))
    v, s, report = validate(videos, snaps)
    assert set(s["video_id"]) == {"ok"}
    assert report["dropped_videos"]["view_count_reversal"] == 1
    assert report["dropped_videos"]["frozen_counter"] == 1
    assert report["drop_rate"] == pytest.approx(2 / 3, abs=1e-3)


def test_channel_recent_median_uses_only_earlier_uploads():
    # Five uploads of one channel, each with a different day-7 outcome.
    finals = [1000, 2000, 3000, 100000, 5000]
    videos = pd.DataFrame([_video(f"v{i}", hours_after=24 * i) for i in range(5)])
    rows = []
    for i, f in enumerate(finals):
        rows += _series(f"v{i}", list(np.linspace(f / 10, f, 25)))
    out = attach_channel_recent(video_outcomes(videos, pd.DataFrame(rows))).set_index("video_id")
    day7 = np.expm1(out["final_log_views"])                               # labels at 168h
    assert np.isnan(out.loc["v2", "channel_recent_median"])            # only 2 earlier uploads
    assert out.loc["v3", "channel_recent_median"] == pytest.approx(np.median(day7[["v0", "v1", "v2"]]), rel=1e-6)
    # v4's baseline includes v3's outlier but never v4 itself.
    assert out.loc["v4", "channel_recent_median"] == pytest.approx(np.median(day7[["v0", "v1", "v2", "v3"]]), rel=1e-6)
    assert out.loc["v4", "channel_recent_median"] != pytest.approx(np.median(day7), rel=1e-3)


def test_splits_never_share_a_video_and_respect_time():
    videos, snaps = synthetic.generate(n_channels=40, n_videos=300, seed=3)
    frame = build_training_frame(videos, snaps)
    fit, cal, test = time_split(frame)
    ids = [set(x["video_id"]) for x in (fit, cal, test)]
    assert not (ids[0] & ids[1]) and not (ids[1] & ids[2]) and not (ids[0] & ids[2])
    assert fit["published_at"].max() <= cal["published_at"].min() <= test["published_at"].min()
    # every video carries total weight 1
    assert frame.groupby("video_id")["weight"].sum().round(6).eq(1.0).all()


def test_end_to_end_training_is_calibrated_and_gated(tmp_path):
    videos, snaps = synthetic.generate(n_channels=150, n_videos=1500, seed=11)
    result = train(videos, snaps, "synthetic", tmp_path / "model")
    assert result["promoted"], result.get("reason")
    m = result["metrics"]
    assert 0.70 <= m["coverage_80pct_interval"] <= 0.90
    assert m["improvement_vs_baseline"] > 0.05 and m["improvement_ci90"][0] > 0
    assert {g["name"] for g in result["gate"]} >= {"beats_baseline", "calibrated_interval", "data_quality"}
    assert "label_yield" in result["scorecard"] and result["recommendation"]
    model = MomentumModel.load(tmp_path / "model")
    assert model.calibration and model.channels                     # conformal offsets + channel table shipped
    assert model.metadata["manifest"]["config"]["split"] == [0.7, 0.15, 0.15]


def test_gate_blocks_regression_against_champion():
    slices = {"format=short": {"videos": 100, "mae_model": 0.30, "mae_baseline": 0.4}}
    champion = {"mae_log_growth_model": 0.20, "slices": slices}
    worse_slice = {"format=short": {"videos": 100, "mae_model": 0.40, "mae_baseline": 0.4}}
    challenger = {"improvement_vs_baseline": 0.2, "coverage_80pct_interval": 0.8,
                  "mae_log_growth_model": 0.19, "slices": worse_slice}
    checks = {c["name"]: c["passed"] for c in release_gate(challenger, champion, {"drop_rate": 0.01}, "real")}
    assert checks["no_regression_vs_champion"] is True
    assert checks["no_slice_regression"] is False
    challenger["mae_log_growth_model"] = 0.25
    checks = {c["name"]: c["passed"] for c in release_gate(challenger, champion, {"drop_rate": 0.01}, "real")}
    assert checks["no_regression_vs_champion"] is False


def test_signature_check_refuses_incompatible_bundles(tmp_path):
    bundle = joblib.load("models/current/model.joblib")
    meta = {"sklearn_version": "1.9.1"}
    MomentumModel(bundle, meta)  # current bundle is valid
    with pytest.raises(ModelSignatureError):
        MomentumModel({**bundle, "features": bundle["features"] + ["not_a_feature"]}, meta)
    with pytest.raises(ModelSignatureError):
        MomentumModel(bundle, {"sklearn_version": "0.24.2"})


def test_scorecard_status_and_decision_rule():
    assert scorecard.status("label_yield", 0.8) == "green"
    assert scorecard.status("label_yield", 0.4) == "red"
    assert scorecard.status("interval_coverage", 0.79) == "green"
    assert scorecard.status("interval_coverage", 0.65) == "red"
    card = scorecard.card({"label_yield": 0.4, "improvement_vs_baseline": 0.02})
    assert scorecard.recommendation(card).startswith("Invest in data")
    card = scorecard.card({"label_yield": 0.9, "improvement_vs_baseline": 0.02})
    assert "invest in features/model" in scorecard.recommendation(card)


def test_adaptive_channel_check_interval():
    now = datetime(2026, 12, 1, tzinfo=timezone.utc)
    assert collect.check_interval_hours(pd.Timestamp(now - timedelta(days=1)), now) == 4
    assert collect.check_interval_hours(pd.Timestamp(now - timedelta(days=7)), now) == 12
    assert collect.check_interval_hours(pd.Timestamp(now - timedelta(days=30)), now) == 24
    assert collect.check_interval_hours(None, now) == 12


def test_recommendation_does_not_mistake_missing_data_for_green():
    assert scorecard.recommendation(scorecard.card({"label_yield": None})).startswith("Not enough data")
    partial = scorecard.card({"early_coverage": 0.5, "label_yield": None, "data_drop_rate": 0.0})
    rec = scorecard.recommendation(partial)
    assert "too early" in rec and "label_yield" in rec and "maintenance" not in rec


def test_collection_gap_metric_reflects_scheduler_reliability():
    from cm.dataset import video_outcomes as vo
    base = datetime(2026, 12, 1, tzinfo=timezone.utc)
    run_hours = [0, 4, 8, 21, 25, 38, 42]           # two 13h outages in a week
    rows = [{"video_id": "v", "observed_at": (base + timedelta(hours=h)).isoformat(), "age_hours": 1 + h,
             "views": 100 + h, "likes": 1, "comments": 0, "channel_subs": 1, "channel_views": 1,
             "channel_videos": 1} for h in run_hours]
    snaps = pd.DataFrame(rows)
    vids = pd.DataFrame([_video("v")])
    m = scorecard.foundation_metrics(vids, snaps, attach_channel_recent(vo(vids, snaps)), {"drop_rate": 0})
    assert m["collection_gap_p90_hours"] > 9       # repeated outages push the p90 gap into red
    assert scorecard.status("collection_gap_p90_hours", m["collection_gap_p90_hours"]) == "red"


# --- Multi-horizon training on view-over-time snapshots --------------------------------------
def test_pair_frame_uses_only_later_snapshots_and_weights_videos_equally():
    from cm.dataset import build_pair_frame
    videos, snaps = synthetic.generate(n_channels=30, n_videos=120, seed=8)
    pairs = build_pair_frame(videos, snaps)
    assert not pairs.empty
    assert (pairs["horizon_hours"] >= 3).all()                      # target strictly later
    assert (pairs["target_age_hours"] <= 200).all()
    assert (pairs["target"] >= 0).all()                             # monotone views => no negative growth
    assert pairs.groupby("video_id")["weight"].sum().round(6).eq(1.0).all()
    assert pairs["horizon_hours"].max() > 72 and pairs["horizon_hours"].min() < 24   # spans horizons


def test_shadow_mode_trains_on_early_real_data_but_never_deploys(tmp_path, monkeypatch):
    from cm import config
    monkeypatch.setattr(config, "MIN_PAIR_VIDEOS", 50)   # small test sample; real minimum is 300
    videos, snaps = synthetic.generate(n_channels=150, n_videos=1500, seed=13)
    pub = pd.to_datetime(videos.set_index("video_id")["published_at"], utc=True)
    cutoff = pub.max() - timedelta(hours=10)
    obs = pd.to_datetime(snaps["observed_at"], utc=True)
    early = snaps[(obs <= cutoff) & (obs >= cutoff - timedelta(hours=48))]   # ~2 days of collection
    out_dir = tmp_path / "current"
    result = train(videos, early, "real", out_dir, candidate_dir=tmp_path / "cand")
    assert result["mode"] == "shadow" and result["promoted"] is False
    assert not out_dir.exists()                                    # nothing deployed
    assert (tmp_path / "cand" / "model.joblib").exists()           # candidate kept for inspection
    h = result["metrics"]["horizons"]
    # Mechanics only: with ~2 days of a small sample the model may tie or trail the baseline,
    # which is exactly why shadow models are evaluated but never deployed.
    assert h["pairs"] > 0 and np.isfinite(h["improvement_vs_baseline"]) and h["by_horizon"]
    assert result["gate"][0]["name"] == "day7_labels_available" and not result["gate"][0]["passed"]


def test_trajectory_is_monotone_and_matches_day7_headline():
    from cm.features import Observation
    model = MomentumModel.load("models/current")
    obs = Observation(views=20000, likes=900, comments=60, age_hours=10, published_at=T0, duration_sec=600,
                      category_id=24, title="t", channel_subs=3e5, channel_views=6e7, channel_videos=500)
    f = model.predict([obs])[0]
    traj = f["trajectory"]
    assert [p["age_hours"] for p in traj] == [24, 48, 72, 120, 168]
    views = [p["views"] for p in traj]
    assert views == sorted(views) and views[0] >= 20000
    assert traj[-1]["views"] == f["predicted_views_day7"]
    assert all(p["range_80pct"][0] <= p["views"] <= p["range_80pct"][1] for p in traj)


def test_calibration_is_per_age_and_horizon():
    model = MomentumModel.load("models/current")
    assert any("|" in k for k in model.calibration)                 # age|horizon cells exist
    assert model.multi_horizon and "pair_baseline" in model.bundle


def test_training_survives_features_that_are_entirely_missing(tmp_path, monkeypatch):
    """Real day-1 data: no video has reached day 7, so channel recent-median features are all NaN."""
    from cm import config
    monkeypatch.setattr(config, "MIN_PAIR_VIDEOS", 50)
    videos, snaps = synthetic.generate(n_channels=100, n_videos=800, seed=31)
    young = snaps[snaps["age_hours"] <= 120]                      # nobody is labelled yet
    result = train(videos, young, "real", tmp_path / "current", candidate_dir=tmp_path / "cand")
    assert result["mode"] == "shadow" and result["metrics"]["horizons"]["pairs"] > 0
    meta = json.loads((tmp_path / "cand" / "metadata.json").read_text())
    assert "log_channel_recent_median" in meta["features_unavailable_in_training"]


def _short_history(seed: int = 41):
    """Real-data shape after ~a week of collection: every video that has reached day 7 was published
    before the collector started, so all training targets are observed after the held-out videos'
    publish times."""
    videos, snaps = synthetic.generate(n_channels=200, n_videos=2500, seed=seed)
    obs = pd.to_datetime(snaps["observed_at"], utc=True)
    start = obs.max() - timedelta(days=9)
    return videos, snaps[obs >= start]


def test_day7_training_works_with_a_short_collection_history(tmp_path, monkeypatch):
    from cm import config
    monkeypatch.setattr(config, "MIN_LABELLED_VIDEOS", 200)
    monkeypatch.setattr(config, "MIN_FIT_VIDEOS", 50)
    monkeypatch.setattr("cm.train.MIN_DAY7_TEST_VIDEOS", 30)       # small sample; real minimum is 100
    videos, snaps = _short_history()
    result = train(videos, snaps, "real", tmp_path / "current", candidate_dir=tmp_path / "cand")
    assert result["mode"] == "day7", result.get("reason")             # used to crash on an empty fit set
    assert result["metrics"]["improvement_vs_baseline"] > 0           # mechanics; small sample
    assert result["metrics"]["backtest"]["folds"]                    # backtest folds are no longer empty


def test_day7_falls_back_to_shadow_when_the_embargoed_fit_set_is_too_small(tmp_path, monkeypatch):
    from cm import config
    monkeypatch.setattr(config, "MIN_LABELLED_VIDEOS", 200)
    monkeypatch.setattr(config, "FIT_EMBARGO_HOURS", 0.0)           # the old publish-time cutoff
    videos, snaps = _short_history()
    result = train(videos, snaps, "real", tmp_path / "current", candidate_dir=tmp_path / "cand")
    assert result["mode"] == "shadow" and result["promoted"] is False
    assert not (tmp_path / "current").exists()


def test_real_challenger_is_compared_with_a_deployed_synthetic_model(tmp_path, monkeypatch):
    import shutil
    from cm import config
    monkeypatch.setattr(config, "MIN_LABELLED_VIDEOS", 200)
    monkeypatch.setattr(config, "MIN_FIT_VIDEOS", 50)
    monkeypatch.setattr("cm.train.MIN_DAY7_TEST_VIDEOS", 30)       # small sample; real minimum is 100
    deployed = tmp_path / "current"
    shutil.copytree("models/current", deployed)
    meta_path = deployed / "metadata.json"                         # stand-in for the synthetic bootstrap model
    meta_path.write_text(json.dumps({**json.loads(meta_path.read_text()), "data_source": "synthetic"}))
    videos, snaps = _short_history()
    result = train(videos, snaps, "real", deployed, candidate_dir=tmp_path / "cand")
    names = {g["name"]: g for g in result["gate"]}
    assert "vs champion" in names["no_regression_vs_champion"]["detail"]
    assert "no_slice_regression" in names
    meta = json.loads((tmp_path / "cand" / "metadata.json").read_text())
    assert meta["champion_metrics"]["data_source"] == "synthetic"
