"""Simulated YouTube India data for the bootstrap (v0) model.

Purpose: let the whole pipeline (train -> register -> serve -> MCP) run before
real data exists. The simulator mimics the documented shape of view growth
(fast early accumulation, long tail, breakouts keep growing longer) but its
numbers are NOT real. Any model trained on it is labelled data_source=synthetic
and is replaced automatically once enough real data is collected.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from . import config

_EN_WORDS = ["Review", "Vlog", "Challenge", "Explained", "Tips", "Live", "Reaction", "Update",
             "Budget", "Recipe", "Trailer", "Highlights", "Podcast", "Tutorial", "Story", "Unboxing"]
_HI_WORDS = ["कैसे", "सच", "पहली बार", "धमाका", "नया", "ज़रूर देखें", "खबर", "मज़ेदार"]
_CATEGORY_WEIGHTS = {24: .2, 22: .15, 10: .12, 27: .1, 20: .08, 25: .08, 23: .07,
                     26: .06, 28: .05, 17: .04, 1: .03, 2: .02}


def _title(rng: np.random.Generator, is_short: bool) -> str:
    words = list(rng.choice(_EN_WORDS, size=rng.integers(2, 5)))
    if rng.random() < 0.35:
        words.insert(int(rng.integers(0, len(words) + 1)), str(rng.choice(_HI_WORDS)))
    if rng.random() < 0.3:
        words.append(str(rng.integers(2, 100)))
    title = " ".join(words)
    if rng.random() < 0.15:
        title = title.upper()
    title += str(rng.choice(["", "", "?", "!", "!!"]))
    if is_short and rng.random() < 0.6:
        title += " #shorts"
    return title


def generate(n_channels: int = 1200, n_videos: int = 12000, seed: int = 7,
             start: datetime | None = None, corrupt_frac: float = 0.01) -> tuple[pd.DataFrame, pd.DataFrame]:
    """corrupt_frac of videos get a 30% view-count reversal, to exercise data validation."""
    rng = np.random.default_rng(seed)
    start = start or datetime(2026, 10, 1, tzinfo=timezone.utc)
    cats = np.array(list(_CATEGORY_WEIGHTS))
    probs = np.array(list(_CATEGORY_WEIGHTS.values()))
    probs = probs / probs.sum()

    ch_ids = [f"UCsynthetic{str(i).zfill(13)}" for i in range(n_channels)]
    subs = np.exp(rng.normal(11.0, 2.0, n_channels)).clip(100, 5e7)
    avg_views = (subs * np.exp(rng.normal(-1.3, 0.8, n_channels))).clip(50, 2e7)
    n_vids = np.exp(rng.normal(5.5, 1.0, n_channels)).clip(5, 20000).round()
    shorts_share = rng.beta(2, 3, n_channels)
    ch_cat = rng.choice(cats, size=n_channels, p=probs)

    videos, snaps = [], []
    for v in range(n_videos):
        c = int(rng.integers(0, n_channels))
        is_short = rng.random() < shorts_share[c]
        duration = float(rng.uniform(15, 180)) if is_short else float(np.exp(rng.normal(6.4, 0.7)))
        published = start + timedelta(minutes=float(rng.uniform(0, 30 * 24 * 60)))
        hour_ist = (published + timedelta(hours=5.5)).hour
        title = _title(rng, is_short)

        quality = rng.normal(0.0, 1.3 if is_short else 0.9)
        effect = 0.15 if 18 <= hour_ist <= 22 else (-0.1 if 1 <= hour_ist <= 6 else 0.0)
        effect += 0.05 * any(ch.isdigit() for ch in title) + 0.05 * ("?" in title)
        final_views = avg_views[c] * np.exp(quality + effect) * (1.6 if is_short else 1.0)

        tau = np.exp(np.log(18 if is_short else 30) + 0.3 * quality + rng.normal(0, 0.4))
        k = rng.uniform(0.7, 1.2)
        norm = 1 - np.exp(-((config.HORIZON_HOURS / tau) ** k))
        like_rate = float(np.clip(0.04 + 0.01 * quality + rng.normal(0, 0.01), 0.002, 0.2))
        comment_rate = like_rate * 0.08 * float(np.exp(rng.normal(0, 0.5)))

        vid = f"syn{str(v).zfill(8)}"
        videos.append(dict(video_id=vid, channel_id=ch_ids[c], published_at=published.isoformat(),
                           title=title, duration_sec=duration, category_id=int(ch_cat[c])))
        ages = np.arange(rng.uniform(0.2, 4.0), config.TRACK_UNTIL_HOURS, 4.0)
        corrupt_at = int(rng.integers(5, 20)) if rng.random() < corrupt_frac else -1
        prev = 0.0
        for age in ages:
            frac = (1 - np.exp(-((age / tau) ** k))) / norm
            views = max(prev, final_views * frac * float(np.exp(rng.normal(0, 0.02))))
            prev = views
            if len(snaps) and corrupt_at == int(round((age - ages[0]) / 4.0)):
                views *= 0.7  # simulated YouTube spam-view removal
            snaps.append(dict(
                video_id=vid, observed_at=(published + timedelta(hours=float(age))).isoformat(),
                age_hours=float(age), views=round(views), likes=round(views * like_rate),
                comments=round(views * comment_rate), channel_subs=float(subs[c]),
                channel_views=float(avg_views[c] * n_vids[c]), channel_videos=float(n_vids[c]),
            ))
    return pd.DataFrame(videos), pd.DataFrame(snaps)
