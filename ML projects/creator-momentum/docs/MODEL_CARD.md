# Model Card — Creator Momentum

## Purpose
Forecast a YouTube video's views at **day 7 (168 h after publishing)** from an early observation, and
express it relative to the channel's usual performance (breakout score). Region focus: **India**.

**Intended users:** creator-economy PMs/analysts, marketers and agencies spotting momentum early.
**Not intended for:** pre-upload title testing (no early signal exists), revenue estimation, judging
individual creators' worth, or any automated decision with financial consequences.

## Data
- **Source:** YouTube Data API v3 (public statistics only), collected every 4 h by `cm/collect.py`.
- **Sampling:** channels are discovered from YouTube India's per-category trending charts; then **every**
  new upload of those channels is tracked, so flops are included, not just hits. Bias: channels that never
  trend are under-represented.
- **Window:** rolling last 30 days (YouTube data-retention policy).
- **Unit of training:** one row per (video, early observation 1–96 h old); at most 8 rows per video.
- **Label:** log1p(views at 168 h) interpolated from the snapshots, minus log1p(views at observation).
- **Bootstrap (v0):** until 2,000 real videos are labelled, the deployed model is trained on a simulator
  (`cm/synthetic.py`). Its metrics describe the simulator, not YouTube.

## Features (shared train/serve code in `cm/features.py`)
Age; current views, views/hour, like and comment rates; channel subscribers, lifetime average views per
video, video count; current views ÷ channel average; duration and a Shorts flag (≤180 s); category;
publish hour and weekday in IST; title length, digits, upper-case share, Devanagari share, `?`, `!`, hashtags.

## Model
Three `HistGradientBoostingRegressor` models with quantile loss (q = 0.1, 0.5, 0.9) predicting log view
growth. Category is a native categorical feature. Outputs are clipped to non-negative growth and sorted so
q10 ≤ q50 ≤ q90.

**Baseline it must beat:** median log-growth per (age bucket × Shorts flag). Promotion requires the median
model to cut the baseline's mean absolute error by at least 5% on a **time-based** hold-out (newest 20% of
videos).

## Current metrics — bootstrap model (synthetic data)
Version `20261128-020314`, 12,000 simulated videos.

| Metric | Value |
|---|---|
| MAE of log growth — model / baseline | 0.128 / 0.158 (**−18.9%**) |
| Median absolute % error of day-7 views | 7.4% |
| Coverage of the 80% interval | 71.7% (slightly too narrow) |
| Spearman rank correlation (day-7 views) | 0.996 |
| Median abs % error by age: 1–3 h / 6–12 h / 24–48 h | 35% / 23% / 10% |

These numbers are optimistic because the simulator is cleaner than reality. Expect real-data errors to be
substantially higher; the live metrics are reported by `model_info` and the weekly monitoring run.

## Monitoring
Weekly `cm/monitor.py`: live MAE on videos that just reached day 7 (alert if >25% worse than at training)
and an Evidently data-drift report on inputs vs a 3,000-row training reference (alert if >30% of features drift).

## Known limitations
- Channel "average" is lifetime views ÷ video count, which favours old channels with viral back catalogues.
- YouTube does not flag Shorts in the API; duration ≤180 s is used as a proxy.
- Platform changes (e.g. how Shorts views are counted) shift behaviour; retraining on a rolling window
  and drift monitoring are the mitigation.
- Live videos and premieres are excluded from training.
