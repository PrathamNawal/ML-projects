"""Central configuration. Every tunable lives here so jobs and docs agree."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.environ.get("CM_MODEL_DIR", PROJECT_DIR / "models" / "current"))

# Prediction target: views this many hours after publishing.
HORIZON_HOURS = 168.0
# Observations younger/older than this are not used as model inputs.
MIN_OBS_AGE_HOURS = 1.0
MAX_OBS_AGE_HOURS = 96.0
# A video counts as labelled once we have a snapshot inside this window.
LABEL_WINDOW_HOURS = (156.0, 200.0)
# Stop tracking a video after this age.
TRACK_UNTIL_HOURS = 200.0

# YouTube policy: raw API data is kept for at most 30 days (rolling window).
RETENTION_DAYS = 30

# Region and the categories we sample "most popular" charts from.
REGION_CODE = "IN"
CATEGORY_NAMES = {
    1: "Film & Animation",
    2: "Autos & Vehicles",
    10: "Music",
    15: "Pets & Animals",
    17: "Sports",
    19: "Travel & Events",
    20: "Gaming",
    22: "People & Blogs",
    23: "Comedy",
    24: "Entertainment",
    25: "News & Politics",
    26: "Howto & Style",
    27: "Education",
    28: "Science & Technology",
}

# Collector budget (YouTube Data API free quota is 10,000 units/day).
MAX_CHANNELS = int(os.environ.get("CM_MAX_CHANNELS", "1500"))
CHANNEL_CHECK_INTERVAL_HOURS = float(os.environ.get("CM_CHANNEL_CHECK_HOURS", "12"))
ACTIVE_CHANNEL_CHECK_HOURS = float(os.environ.get("CM_ACTIVE_CHANNEL_CHECK_HOURS", "4"))  # uploaded <= 3 days ago
DORMANT_CHANNEL_CHECK_HOURS = float(os.environ.get("CM_DORMANT_CHANNEL_CHECK_HOURS", "24"))  # no upload in 14 days
RUN_QUOTA_BUDGET = int(os.environ.get("CM_RUN_QUOTA_BUDGET", "1500"))
# Parallel API calls per collector run. Sequential calls took ~7.5 min per run (0.3 s each), which a
# 4-hourly cadence cannot afford within the free GitHub Actions minutes.
COLLECT_WORKERS = int(os.environ.get("CM_COLLECT_WORKERS", "8"))

# Training gates.
# Day-7 labelled videos needed before a real-data model can be evaluated at day 7 and released.
MIN_LABELLED_VIDEOS = int(os.environ.get("CM_MIN_LABELLED_VIDEOS", "1000"))
# Videos with at least one (earlier, later) snapshot pair needed to train at all (shadow or release).
MIN_PAIR_VIDEOS = int(os.environ.get("CM_MIN_PAIR_VIDEOS", "300"))
TRAJECTORY_HOURS = (24.0, 48.0, 72.0, 120.0, 168.0)
MIN_IMPROVEMENT_VS_BASELINE = 0.05  # median model must cut baseline MAE by >= 5%
# Time embargo for evaluation. Training targets may be observed up to this many hours after the first
# held-out video was published: the window in which that video is still being forecast (inputs are
# 1-96h old). A cutoff at publish time alone leaves no training data while history is shorter than
# about two weeks, because every labelled video was published before collection reached day 7.
FIT_EMBARGO_HOURS = float(os.environ.get("CM_FIT_EMBARGO_HOURS", str(MAX_OBS_AGE_HOURS)))
# Videos the fit set must contain before a day-7 model is trained at all.
MIN_FIT_VIDEOS = int(os.environ.get("CM_MIN_FIT_VIDEOS", "500"))
QUANTILES = (0.1, 0.5, 0.9)

# Data storage: GitHub Release that holds rolling raw snapshots.
DATA_RELEASE_TAG = os.environ.get("CM_DATA_RELEASE_TAG", "creator-momentum-data")
