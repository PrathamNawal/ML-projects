# Success metrics — model foundation

How we judge whether Creator Momentum's foundation (data, model and release process) is healthy,
and when to keep investing in it. Every training run and every weekly monitoring run computes
these metrics (`cm/scorecard.py`). They appear in the GitHub Actions job summary, in
`reports/scorecard.json`, in `metadata.json`, and in the `model_info` MCP tool.

Targets are **provisional** until about two weeks of real data set a baseline. Review them then.

## Layer 1 — Data foundation: is the input trustworthy?

| Metric | Definition | Green | Red (invest) |
|---|---|---|---|
| `label_yield` | Tracked videos older than 200 h that have a usable day-7 label | ≥ 70% | < 50% |
| `early_coverage` | Tracked videos first observed within 6 h of upload. It's a leading indicator, available before labels exist. | ≥ 30% | < 15% |
| `median_label_gap_hours` | Median distance between the nearest snapshot and 168 h | ≤ 12 h | > 24 h |
| `data_drop_rate` | Video series rejected by validation (view-count reversals, frozen counters) | ≤ 5% | > 20% |
| `collection_gap_p90_hours` | 90th-percentile gap between collector runs over the last 7 days, which measures how reliable the scheduler is (diagnosis and fix: DECISIONS #24) | ≤ 5 h | > 9 h |
| `channel_baseline_coverage` | Labelled videos whose channel has ≥ 3 earlier labelled uploads of the same format | ≥ 60% | < 30% |

## Layer 2 — Model quality: does it predict well?

| Metric | Definition | Green | Red (invest) |
|---|---|---|---|
| `improvement_vs_baseline` | Error reduction vs "median growth for this age × format" on the newest held-out videos (plus a 90% bootstrap interval and 3 rolling backtest folds) | ≥ 15% | < 5% |
| `interval_coverage` | Real outcomes inside the 80% range | 75–85% | outside 70–90% |
| `breakout_top_decile_precision` | Overlap between the predicted and actual top 10% by breakout ratio (what `rising_videos` relies on) | ≥ 40% | < 25% |
| `worst_slice_error_ratio` | Worst segment's (model ÷ baseline error) divided by the overall ratio, across format, age, channel size, category and baseline type | ≤ 1.15 | > 1.30 |

The worst-segment ratio is scale-free on purpose. Young videos always have larger absolute errors because they
have more growth left, so raw error would flag them as a problem even when the model serves them well.

## Layer 3 — Release safety: do we ship safely?

These checks are enforced by the release gate in `cm/train.py`. A model that fails any of them is never deployed.

| Check | Rule |
|---|---|
| Beats baseline | Improvement of at least 5% |
| Calibrated | Test coverage of the 80% range between 72% and 88% |
| Data quality | Drop rate of at most 20% |
| No regression vs champion | Challenger error no worse than the deployed real-data model on the same test videos |
| No segment regression | No segment with ≥ 30 videos gets more than 5% worse than the champion |

Operational freshness: last successful collection ≤ 8 h ago, last successful retrain ≤ 36 h ago.
Both are visible in the GitHub Actions history.

## Decision rule: where to invest next

`scorecard.recommendation()` applies this rule automatically:

1. **Any data metric red** → invest in data: collection cadence, sampling, validation. Model work won't pay off yet.
2. **Data healthy, a model metric red** → invest in features or the model. The backlog is in MODEL_CARD → "Next improvements".
3. **Everything green for 4 consecutive weekly runs** → maintenance mode: react to alerts only.
4. **Mixed amber** → keep monitoring and don't start new work.
5. **Metrics not yet measurable** (e.g. before the first labels exist) are listed explicitly and never counted as green.

The weekly monitoring run fails (and GitHub emails you) when any metric is red, accuracy degrades more
than 25% against training, or more than 30% of inputs drift.
