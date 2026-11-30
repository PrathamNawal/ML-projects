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
publish hour and weekday in IST; title length, digits, upper-case share, Devanagari share, `?`, `!`, hashtags;
the channel's recent median day-7 views (same format, earlier uploads only) and current views ÷ that median.

**Data validation** (before labelling): duplicate snapshots removed; series with a >5% view-count reversal or a
counter frozen for ≥24 h while young are dropped and counted in `data_drop_rate`.

## Model
Three `HistGradientBoostingRegressor` models with quantile loss (q = 0.1, 0.5, 0.9) predicting log view
growth **from the observation age to any later target age**. They are trained on every pair of real snapshots of the same
video, with target sampling aligned to the 24/48/72/120/168h checkpoints. Day 7 is target age 168, and the same model draws the
24h–7d trajectory. Monotonic constraints keep growth non-decreasing in the horizon. Category is a native categorical feature.
- **Shadow mode:** until 1,000 videos have real day-7 labels, real-data models are trained and evaluated per horizon but not
  deployed. They are kept as the `candidate-model` artifact of the retrain workflow.
- **Splits are by video and by time:** fit on the oldest 70% of videos, calibrate on the next 15%,
  test on the newest 15%. No video appears in two splits.
- **Early stopping** grows trees in steps of 25 and stops when pinball loss on the calibration videos stops
  improving. It never uses random rows, which would leak the same video into both sides.
- **Video weighting:** each video carries total weight 1, however many snapshots it contributed.
- **Conformalised interval:** split-conformal (CQR) offsets per age × horizon bucket, estimated on the calibration videos,
  so the 80% range covers about 80% at every point of the trajectory, not just at day 7.
- **Channel baseline:** the median day-7 views of the channel's earlier labelled uploads of the same format,
  which is time-respecting so there is no leakage. It is a feature and the denominator of `breakout_score`. When a
  channel has fewer than 3 such uploads, the lifetime views ÷ videos fallback is used and flagged in the response.

**Baseline it must beat:** median log-growth per (age bucket × Shorts flag). The full release gate is in
[SUCCESS_METRICS.md](SUCCESS_METRICS.md).

## Current metrics — bootstrap model (synthetic data)
Version `20261130-075211`, 11,861 simulated videos, 208,077 training pairs.

| Metric | Value |
|---|---|
| Day-7 MAE of log growth — improvement vs baseline | **16.7%** (90% CI 15.2%–18.2%) |
| Rolling backtest (3 folds, day 7) | mean 17.1%, worst fold 16.9% |
| Coverage of the 80% interval at day 7 | 79.7% |
| By horizon: improvement / coverage | ≤24h 31.5% / 79.9% · 24–72h 20.6% / 79.4% · >72h 17.1% / 79.6% |
| Median absolute % error of day-7 views (per video) | 10.5% |
| Breakout top-decile precision | 83.7% |
| Worst-segment error ratio | 1.061 |

These numbers are optimistic because the simulator is cleaner than reality. Expect real-data errors to be
substantially higher; live metrics come from `model_info` and the weekly scorecard.

## Monitoring
Weekly `cm/monitor.py` re-scores videos that reached day 7 in the last 14 days with the same evaluation used at
training. It alerts if error is >25% worse than at training, if >30% of input features drift (Evidently report), or
if any scorecard metric is red. See [SUCCESS_METRICS.md](SUCCESS_METRICS.md).

## Next improvements (backlog, prioritised by the scorecard)
- Growth-velocity features from the last two snapshots (needs serve-time history or feature masking).
- Multi-step trajectory refinement once real 24–72h accuracy is known (e.g. a separate short-horizon model).
- Reliable Shorts detection (today: duration ≤ 180 s) and per-format models if the format slice lags.
- A second, non-popularity channel discovery route if `channel_size=<100k` keeps lagging.
- Festival/IPL calendar features; romanised-Hindi language detection; small hyperparameter search.

## Known limitations
- New channels (fewer than 3 labelled uploads) fall back to lifetime views ÷ video count, which favours old channels with viral back catalogues.
- YouTube does not flag Shorts in the API; duration ≤180 s is used as a proxy.
- Platform changes (e.g. how Shorts views are counted) shift behaviour; retraining on a rolling window
  and drift monitoring are the mitigation.
- Live videos and premieres are excluded from training.
