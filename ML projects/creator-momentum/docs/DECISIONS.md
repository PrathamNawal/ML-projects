# Design decisions (ADR log)

Short records of the calls made while building Creator Momentum, with the alternatives considered.

### 1. Problem framing: forecast day-7 views from an early observation
Pre-upload prediction has almost no signal; the first hours of views carry most of it. A creator-economy
analyst also mostly evaluates *other people's* already-published videos. **Target:** log growth from now to
168 h, so one model serves any video age. Breakout is reported relative to the channel's own average so a
small channel's hit is comparable with a big channel's.

### 2. Model: quantile gradient boosting (scikit-learn HistGradientBoosting)
Tabular data, mixed scales, missing values, one categorical feature: gradient boosting is the standard strong
choice. Quantile loss gives an honest uncertainty range, which matters more to users than one number.
scikit-learn's implementation was chosen over LightGBM because its wheels bundle OpenMP, so the Render
Python runtime needs no system packages. Rejected: deep sequence models (too little data per video, no
benefit for 2–20 snapshots); LLM-based estimates (not calibrated).

### 3. Baseline and promotion gate
A model must beat "median growth for videos of this age and format" by ≥5% MAE on a time-based hold-out,
or it is not deployed. A real-data model is never replaced by a synthetic one. This keeps the deployed model
honest and makes retraining safe to automate.

### 4. Unbiased sampling via channels, not trending videos
Training only on trending videos would teach the model that everything goes viral. Trending charts are used
only to *discover channels*; every new upload of those channels is then tracked.

### 5. Data store: assets on a GitHub Release
Free, private, no extra account, accessible with the workflow's built-in token, and keeps binaries out of git
history. One parquet file per collector run makes the 30-day deletion rule trivial. DagsHub storage was the
alternative but adds a credential dependency; it remains an option.

### 6. Retention: rolling 30 days
YouTube's Developer Policies require refreshing or deleting stored API data after 30 days for non-audited
clients. Training on a rolling 30-day window also keeps the model current with platform changes.

### 7. Quota design (free 10,000 units/day)
Only 1-unit endpoints are used (`videos.list`, `channels.list`, `playlistItems.list`); `search.list`
(100 units) is never used. Per-run budget cap of 1,500 units, channel upload checks every 12 h.

### 8. Bootstrap with simulated data
The API key is the only external dependency and real labels need 8+ days anyway. A simulator lets the full
pipeline (train → register → deploy → MCP) ship and be tested now. Every response carries
`data_source: synthetic` and a warning until real data takes over automatically.

### 9. One service for REST and MCP
FastAPI and the MCP streamable-HTTP app share one process on one free Render instance (750 free hours/month
covers a single always-on service). Tools call YouTube live per request (10-minute cache), so the server
needs no database.

### 10. Access control: secret path segment
Claude custom connectors support authless remote servers; OAuth would be heavy for a personal tool. A
random token in the MCP path (and an `X-Access-Token` header for `/v1/*`) stops strangers from burning the
YouTube quota. `/health`, `/model` and `/predict` (no quota use) stay open.

### 11. Model registry: git + MLflow
The promoted bundle is committed to `models/current/` (≈2 MB), giving versioned, reviewable deployments and
one-commit rollbacks; Render auto-deploys on that commit. Every training run (promoted or not) is logged to
MLflow — DagsHub when its secrets are set, otherwise a local store uploaded as a workflow artifact.

### 12. No keep-warm pinger
Keeping a free Render service awake needs a ping every <15 minutes, which would cost ~3,000 GitHub Actions
minutes a month on a private repo (limit 2,000). Cold starts (~1 minute) are accepted and documented.

### 13. Prediction history in Supabase behind token-checked RPC functions
A managed Postgres gives durable history on the free plan (Render's disk is wiped on every restart). The
connector can only obtain the public key, so table access cannot rely on a secret API key. Tables therefore
live in a schema the API does not expose, and the service calls four `SECURITY DEFINER` functions that each
check a shared token. Verified: a wrong token is rejected, and direct table access as `anon` is denied. The
Supabase advisor's "anon can execute SECURITY DEFINER" warning is expected under this design. A dedicated
project in Mumbai keeps it separate from other apps and close to Render Singapore.

### 14. Outcomes resolved lazily, with log–log interpolation for late readings
A scheduler would need the YouTube key and database credentials in another place. Instead the server attaches
outcomes when history is viewed or a video is forecast: one `videos.list` call covers 50 predictions. A reading
taken after day 7 overstates day-7 views, so it is interpolated back to 168 h between the prediction-time point and
the late reading, on the same decelerating log–log shape the model assumes, and flagged as `interpolated`.

### 15. One MCP App view for every UI-capable tool
A single self-contained HTML document (no external scripts, so no CSP allowances) renders a forecast card, a
ranked list or the history dashboard depending on the shape of the tool result. This means one resource to cache and
test. History controls call `prediction_history` through the host (`tools/call`), so filters reload in place.
Tools still return JSON text, so clients without MCP Apps lose nothing. The protocol was verified in a headless
browser against a mock host: handshake, rendering, filters and the app-initiated tool call.

### 16. Leakage-free validation: split by video and by time, never by row
Each video contributes up to 8 rows. The previous random-row early-stopping split put the same video on both
sides, which inflated validation scores and let training run on (400 trees against 100–125 after the fix). Splits are
now fit, calibrate and test by video publish time, and each video carries total weight 1.

### 17. Conformalised prediction intervals
Independently trained quantile models covered only 72% of outcomes against an 80% target. Split-conformal offsets
per age bucket, estimated on the calibration videos, fix the coverage (79–80%) without retraining. Coverage is
both a release-gate check and a monitored metric.

### 18. Channel baseline from the channel's own earlier uploads
Lifetime views ÷ videos is distorted by old viral hits and by mixing Shorts with long-form. The baseline is now the
median day-7 views of the channel's earlier labelled uploads of the same format. It is computed with only earlier
videos, so a video's own label can't leak in. A lookup table ships in the model bundle for serving, and the
fallback is flagged in responses.

### 19. Champion/challenger release gate with segment non-regression
Beating a fixed baseline isn't enough. A retrained model must also be no worse than the deployed real-data model on
the same test videos, overall and in every segment with at least 30 videos. It must also be calibrated, and its
data must pass validation.

### 20. Success-metric scorecard with an investment decision rule
Three layers (data foundation, model quality, release safety) with green and red thresholds. A fixed rule says
where to invest: data first, then the model, otherwise maintain. The scorecard is computed at every training run
and every weekly monitoring run. See [SUCCESS_METRICS.md](SUCCESS_METRICS.md).

### 21. Collection tuned for early coverage and less trending bias
Channels that uploaded in the last 3 days are checked every 4 hours, others every 12 hours, and dormant channels
every 24 hours. Channels stay tracked by recent activity, not only while they trend. Each video records when and how
it was discovered, so early coverage and sampling bias can be measured.

### 22. Reliable collection cadence on GitHub's free scheduler
*Superseded by #24: real run history showed GitHub delivered only 11 of ~144 hourly attempts.*
The first days of real data showed scheduled runs about 9 hours apart on a 4-hour cron, because GitHub delays or drops
scheduled runs under load. Early coverage was the first amber metric (18%). The collector is now *attempted* hourly
at minute 41, away from congested top-of-hour slots. A gate step that costs seconds skips the run unless the newest
snapshot is at least 3.5 hours old. Delayed or dropped attempts are absorbed, the cadence stays near 4 hours, and the
YouTube quota stays at or below about 7 real runs a day. This needs no external scheduler or extra token; the
alternative (an external cron calling `workflow_dispatch`) would need a personal access token. Reliability is
measured by the new `collection_gap_p90_hours` scorecard metric. Extra Actions usage: about 24 skip runs a day at
1 billed minute each, roughly 700 minutes a month, which keeps the total inside the 2,000-minute free allowance.

### 23. Multi-horizon training on real view-over-time snapshots, with a shadow mode
A day-7 label needs a video tracked to 168 hours, so a day-7-only model can't learn from real data in its first week.
The model now learns growth from age *a* to **any** later age *T*, using every pair of real snapshots of the same video,
with `target_age_hours` and `log_horizon_hours` as features. Day 7 is simply T = 168.
- **Earlier learning:** training on real data starts after about 2 days of collection, and each video yields many pairs.
- **Trajectory product feature:** one model forecasts 24h, 48h, 72h, 5d and 7d.
- **Shadow mode:** until 1000 day-7 labelled videos exist, the real-data model trains daily, reports accuracy per horizon on
  held-out newer videos, and is saved as a `candidate-model` artifact, but is never deployed. Day-7 mode releases through the
  same gate as before.
- **No calendar leakage:** in day-7 mode, training pairs must have been observed before the calibration and test videos were
  even published.
- **Target sampling** is aligned with the forecast checkpoints (nearest snapshot to 24/48/72/120/168h, plus one random later
  point). Without that, early videos rarely had 24–96h targets and the curve jumped 2.7× between 72h and 120h.
- **Monotonic constraints** on the horizon features guarantee predicted views never fall as time passes.
- **Conformal calibration** is per age × horizon bucket. Day-7-only calibration left 24h ranges covering 40%; now each horizon
  covers about 80% (synthetic: ≤24h 80%, 24–72h 79%, >72h 80%).

### 24. External collection trigger: GitHub's scheduler was the bottleneck, not the gate
**Symptom.** On real data (Nov 29 – Dec 6 2026) `collection_gap_p90_hours` was 21.6 h against a 5 h target.

**Diagnosis** from the workflow run history (Actions API), checked against each of the suspected causes:
- **Scheduler drops: the cause.** From the hourly cron's first day (Nov 30 07:16 UTC) to Dec 6 07:41 there were about 144
  `41 * * * *` slots and GitHub started **11** scheduled runs (92% dropped). They didn't start at minute 41 either:
  start times were scattered (09:34, 07:14, 09:24, 16:23, …). Gaps between run starts were 12.0, 13.1, 21.7, 26.2, 21.6,
  9.4, 7.1, 5.2, 10.0, 7.8 and 5.0 h (median 10 h, p90 21.7 h), which matches the scorecard.
- **Due-check skips: none.** Every run that started logged `due=true`. The shortest observed age was 294 minutes,
  so the 3.5 h gate never rejected a run. No run in the history was a skip.
- **Job failures: none.** All 16 runs since Nov 29 ended `success`.
- **Quota-budget early exits: not a cause of the gaps, but a coverage limit.** Since Dec 4 every run spends its full
  1,500 units and logs `quota budget reached before all snapshots were taken` (14.5k of 19.7k tracked videos
  snapshotted on Dec 6). The run still writes its snapshot file, so it doesn't create a gap. It does affect per-video
  coverage, and it is a separate follow-up: channel upload checks can use the budget down to a 50-unit reserve.

**Decision.** Decision #22 rejected an external trigger only because it needs a personal access token. The data shows
GitHub's scheduler can't keep a 4 h cadence on this repo, so the trigger now comes from outside: an external cron runs
`python -m cm.cadence dispatch` every 30 minutes. It reads the release's snapshot file names and calls `workflow_dispatch`
(`force=false`) only when the newest is at least 3.75 h old and no collector run is queued or running.
- **Cadence.** Gaps are measured from the snapshot file stamp (collection start), the same clock as the metric. Ticks every
  30 minutes with a 3.75 h minimum give 4 h gaps. Queue delays under 15 minutes are absorbed, and a lost tick costs
  30 minutes. A simulation in `tests/test_cadence.py` gives p90 ≤ 4.3 h, and ≤ 4.8 h with 20% of ticks lost. Replaying
  GitHub's actual deliveries through the same rule reproduces the red metric.
- **Actions minutes.** The due check runs on the cron host, so idle ticks cost nothing. A real run now takes 7–8 minutes,
  because it is bounded by the 1,500-unit budget. The #22 estimate of ~500 minutes for real runs assumed 1–3 minute runs
  and is out of date. 6 runs a day is about 1,450 minutes a month. Under the #22 design, 18 skip-minutes a day would
  have pushed the total past 2,000 if GitHub had delivered every attempt.
- **Backup.** The GitHub cron drops to every 3 hours (`41 */3 * * *`), as a fallback only. Even if every attempt fired
  and skipped, it would cost at most 240 minutes a month.
- **Host.** A Render cron job (Starter, about $1/month minimum) is recommended because the service already lives on
  Render. A free Cloudflare Worker cron or any always-on machine works with the same command. The token is fine-grained,
  scoped to this repo only, with Actions read/write and Contents read.
- **Manual runs.** `workflow_dispatch` gains a `force` input that defaults to true, so runs started from the Actions tab
  still always collect.
