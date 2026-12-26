# Creator Momentum — spot YouTube breakouts in hours, not days

![Creator Momentum MCP App: a day-7 forecast card for one video, then the ranked list of rising videos](docs/media/demo.gif)

*The MCP App rendering live tool output from 7 Dec 2026 (real-data model), replayed in a minimal MCP host ([how it was made](docs/media/demo-src/)).*

**User:** creator-economy PMs, analysts and agencies deciding where to put attention or spend on Indian YouTube.
**Problem:** by the time a video is visibly trending, the opportunity has passed. A raw view count also can't tell
you whether 12k views at hour 10 is a hit *for that channel*.
**Product:** a day-7 view forecast with an 80% range and a channel-relative breakout score, available inside Claude
(an MCP App with forecast cards and ranked lists) and over REST.

### What shipped (Nov 28 – Dec 7, 2026)
- **A live product with nightly retraining behind a release gate.** A new model ships only if it beats a baseline
  *and* the deployed model, overall and in every segment, on the same held-out videos.
- **Retired the launch model on evidence.** The first model was trained on simulated data so the product could ship
  before real data existed. On real videos it was worse than a lookup table (−5% vs baseline; its 80% range caught
  52% of outcomes). The real-data model that replaced it, on 600 held-out videos:

  | | Real-data model | Retired launch model |
  |---|---|---|
  | Error on day-7 views (MAE, log growth) | **0.258** | 0.317 |
  | vs simple baseline | **+14.5%** (90% CI 12.3–16.8%) | −5.0% |
  | Real outcomes inside the 80% range | **75%** | 52% |
  | Breakout precision | **95%** | 88% |

  I shipped the more conservative of two candidates. Without a leakage guard the same data scored +20%, but part
  of that gain could not be trusted ([decision 25](docs/DECISIONS.md#25-ship-the-conservative-model-and-gate-against-whatever-is-deployed)).
- **Let the scorecard pick the next investment.** The success-metric scorecard flagged data collection, not the
  model, as the bottleneck (runs every ~8 h against a 4 h target). Root cause: GitHub ran 19 of ~190 scheduled
  jobs, and runs were cut short by API quota. Fixed with an external trigger, snapshot-first quota and parallel calls
  ([decision 24](docs/DECISIONS.md#24-external-trigger-for-collection-and-snapshots-before-channel-checks)).

**My role:** I set the product direction, users and success metrics, defined the release criteria, made the
ship/no-ship and trade-off calls, and reviewed every change before it merged. Implementation was done with
Claude Code as the engineering agent.

**Read next:** [Top 5 product decisions](docs/DECISIONS.md#top-5-product-decisions) ·
[Success metrics](docs/SUCCESS_METRICS.md) · [Model card](docs/MODEL_CARD.md) · [Try it in Claude](docs/USER_GUIDE.md)

---

## At a glance

| | |
|---|---|
| **Use it in Claude** | Remote MCP server with an interactive MCP App (forecast cards, ranked lists, prediction history) — see the [User Guide](docs/USER_GUIDE.md) |
| **REST endpoint** | `https://creator-momentum.onrender.com` (interactive docs at `/docs`) |
| **Model** | Quantile gradient boosting on log view growth — see the [Model Card](docs/MODEL_CARD.md) |
| **Design decisions** | [docs/DECISIONS.md](docs/DECISIONS.md) |
| **Success metrics** | [docs/SUCCESS_METRICS.md](docs/SUCCESS_METRICS.md): foundation scorecard and when to invest |
| **Status** | Deployed. Serving a **real-data model** (version `20261206-065903`) trained on 8 days of collected YouTube India data; the daily retrain replaces it only through the release gate. |

---

## What questions it answers

| You ask Claude | Tool used |
|---|---|
| "This video went up 6 hours ago — where will it be in a week? Is it a breakout?" | `predict_video` (forecast card with a 24h → 7d view curve) |
| "What's breaking out in Indian Education / Tech / Gaming right now?" | `rising_videos` |
| "Is @somecreator gaining or losing momentum?" | `channel_momentum` |
| "A video has 12k views after 10 hours, channel has 250k subs… forecast it." | `predict_from_stats` (no API key needed) |
| "Show my past predictions and how accurate they were." | `prediction_history` |
| "Which model is deployed and how accurate is it?" | `model_info` |

`predict_video`, `rising_videos`, `channel_momentum` and `prediction_history` render an **MCP App** inside Claude
(an interactive panel); other clients get the same data as JSON text. Every forecast is saved to the
prediction history automatically.

Key outputs:
- `predicted_views_day7` — median forecast, with `range_80pct` (80% prediction interval).
- `breakout_score` — forecast ÷ the channel's usual views: the median day-7 views of its recent uploads of the same
  format when known (`channel_baseline=recent_median`), otherwise its lifetime average views per video.
  `≥3` breakout · `≥1.5` above usual · `0.67–1.5` typical · `<0.67` below usual.

---

## Architecture

```mermaid
flowchart LR
  subgraph GH[GitHub Actions - scheduled]
    C[collect<br/>every 4h] -->|parquet snapshots| R[(GitHub Release<br/>rolling 30 days)]
    R --> T[retrain<br/>daily + quality gate]
    T -->|metrics, artifacts| M[(MLflow<br/>DagsHub or local)]
    T -->|commit models/current| G[(repo branch)]
    R --> MON[monitor<br/>weekly: accuracy + Evidently drift]
  end
  YT[YouTube Data API v3] --> C
  G -->|auto-deploy| S[Render: FastAPI + MCP]
  YT -->|live stats per request| S
  S --> API[REST /v1/*]
  S --> MCP[/mcp - Claude connector + MCP App/]
  S <-->|save forecasts, read history, attach outcomes| DB[(Supabase Postgres<br/>prediction history)]
```

| Stage | What happens | Code |
|---|---|---|
| **Collect** | Every 4h: read India's trending charts to discover channels, then track *all* new uploads of those channels (hits and flops) and snapshot views, likes and comments until each video is about 8 days old. Recently active channels are checked every 4h, others every 12h and dormant channels every 24h. Channels stay tracked by activity, not just while trending. Each video records when and how it was found. | `cm/collect.py` |
| **Store** | Snapshots are parquet assets on the `creator-momentum-data` GitHub Release. Anything older than 30 days is deleted (YouTube API policy). | `cm/storage.py` |
| **Train** | Daily, **multi-horizon**: from every pair of real snapshots of a video, learn growth from age *a* to any later age *T* (day 7 = 168h). A **shadow** model is trained, evaluated per horizon and kept as an artifact until 1,000 videos have day-7 labels; after that, day-7 mode releases through the gate. Each video is weighted 1 in total. Videos are split by time into fit 70%, calibrate 15% and test 15%; training targets must be observed within 96h of the first held-out upload (`CM_FIT_EMBARGO_HOURS`), so calendar overlap with the test videos is bounded. Three quantile models (10/50/90%) with early stopping on later videos and a conformal 80% interval. Evaluation uses a bootstrap CI, 3 rolling backtest folds, per-segment results and breakout precision. | `cm/dataset.py`, `cm/train.py` |
| **Validate** | Drop corrupted series (view-count reversals, frozen counters) and report the drop rate. | `cm/dataset.py` |
| **Gate & register** | Release gate: beat the baseline by ≥5%, calibrated 80% range, data quality, and no regression against the deployed model (whatever its data source) overall or in any segment, on the same held-out real videos. Never replace a real-data model with a synthetic one. The promoted bundle (models, conformal offsets, channel baseline table, data fingerprint) is committed to `models/current/` and logged to MLflow. | `cm/train.py` |
| **Scorecard** | Data, model and release metrics with green/red thresholds and an investment recommendation, computed at every training and monitoring run. | `cm/scorecard.py` |
| **Serve** | Render auto-deploys on commit. One FastAPI app serves REST and the MCP server; live video stats are fetched from YouTube per request (10-min cache). | `app/server.py`, `cm/model.py` |
| **History** | Every forecast is saved to Supabase. When history is opened (or a video is forecast), predictions whose video passed day 7 get their real outcome from YouTube; late readings are converted to a day-7 estimate. | `cm/history.py`, `db/001_prediction_history.sql` |
| **Monitor** | Weekly: re-score videos that just reached day 7 and compare with reality; Evidently drift report on model inputs vs the training reference. The run fails (GitHub emails you) on degradation or drift. | `cm/monitor.py` |

Features are computed by one shared module (`cm/features.py`) for both training and serving, so there is no
training/serving skew.

---

## Go-live checklist

Everything below is the only work left for a human; the code already handles each case gracefully
(collector skips without a key, training waits for enough data, MLflow falls back to a local store).

| # | Step | Why | Where |
|---|---|---|---|
| 1 | **Create a YouTube Data API key** | Collector and live tools need it | Google Cloud Console → new project → *APIs & Services* → enable **YouTube Data API v3** → *Credentials* → *Create credentials → API key*. Restrict the key to YouTube Data API v3. No billing account is needed. |
| 2 | Add it as a **GitHub secret** `YOUTUBE_API_KEY` | Collector workflow | Repo → *Settings → Secrets and variables → Actions → New repository secret* |
| 3 | Add it as a **Render env var** `YOUTUBE_API_KEY` | Live MCP/REST tools | Render dashboard → `creator-momentum` → *Environment* → add → *Save* (redeploys) |
| 4 | **Merge the PR into `master`** | GitHub only runs scheduled workflows on the default branch | GitHub PR page |
| 5 | Point Render at `master` | Retrained models are committed to `master` (override with repo variable `CM_DEPLOY_BRANCH` if you deploy another branch) | Render → `creator-momentum` → *Settings → Build & Deploy → Branch* |
| 6 | *(Optional)* DagsHub MLflow | Hosted experiment tracking UI | Create a DagsHub repo, then add secrets `MLFLOW_TRACKING_URI` (`https://dagshub.com/<user>/<repo>.mlflow`), `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` (a DagsHub token). Without them, runs are kept as a workflow artifact `mlflow-local`. |

All steps are done. The first real-data model was released on 2026-12-06 after about 8 days of collection
(3,992 videos with day-7 labels; the threshold is 1,000). Before that, the service ran the bootstrap model and
responses said `data_source: synthetic`.

---

## REST API

Base URL `https://creator-momentum.onrender.com`. `/v1/*` endpoints need header
`X-Access-Token: <CM_ACCESS_TOKEN>` (value is in the Render dashboard → Environment).

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness, model version, whether the YouTube key is configured |
| GET | `/model` | Model card summary: data source, size, test metrics |
| POST | `/predict` | Forecast from raw numbers (JSON body below). No YouTube call. Open to anyone; saved to history only with `X-Access-Token`. |
| GET | `/v1/video?video=<url or id>` | Forecast one live video |
| GET | `/v1/rising?category=Education&limit=10&max_age_hours=72` | Breakout candidates on India's trending chart |
| GET | `/v1/channel?channel=@handle&uploads=12` | Channel momentum across recent uploads |
| GET | `/v1/history?days=30&video=<optional>` | Saved predictions with real day-7 outcomes and accuracy summary |

```bash
curl -s -X POST https://creator-momentum.onrender.com/predict \
  -H 'content-type: application/json' \
  -d '{"views":12000,"age_hours":10,"channel_subs":250000,"channel_views":40000000,
       "channel_videos":400,"likes":900,"comments":80,"duration_sec":720,"category_id":28,
       "title":"iPhone 18 Review"}'
```

---

## Prediction history

- **Store:** Supabase project `creator-momentum` (region `ap-south-1`, free plan). Tables live in the private
  `cm` schema, which the Supabase API does not expose. The service calls four `SECURITY DEFINER` functions
  (`cm_log_predictions`, `cm_history`, `cm_due_outcomes`, `cm_set_outcomes`), and each one rejects calls without the
  shared token. Schema and functions: [`db/001_prediction_history.sql`](db/001_prediction_history.sql).
- **Render environment:** `SUPABASE_URL`, `SUPABASE_KEY` (publishable key), `CM_DB_TOKEN` (must equal the
  `api_token` row in `cm.settings`). Without them, history is off and everything else works.
- **Outcomes:** read from YouTube when a video is older than 7 days. Readings at 156–216 h count as observed. Later
  readings are interpolated back to 168 h on a log–log curve and marked `interpolated` (shown as "est." in the UI).
  This needs `YOUTUBE_API_KEY`.
- **Retention:** rows older than 30 days are deleted on every write, under the same YouTube policy as the training data.
- **Test traffic:** CI smoke predictions are tagged `smoke_test` and hidden from history by default.
- **Free-plan note:** Supabase pauses free projects after about a week without API activity. Normal use keeps it
  active; if it pauses, restore it from the Supabase dashboard (data is kept).
- **Rotating the token:** `update cm.settings set value='<new>' where key='api_token'` in the SQL editor, then set
  the same value as `CM_DB_TOKEN` on Render.
- **Local development:** `CM_HISTORY_BACKEND=memory` keeps history in memory (lost on restart).

## Operations

| Workflow | Schedule | Purpose | Est. Actions minutes / month |
|---|---|---|---|
| `creator-momentum / CI` | on push/PR | Tests + bundled model smoke test | ~3 per push |
| `creator-momentum / collect data` | triggered every 2h by cron-job.org (GitHub's hourly cron is a fallback); collects when the last snapshot is ≥ 3.75h old (≈ every 4h) | Snapshots into the data release | ~750 (~180 runs × ~3 min + ~180 one-minute skip checks) |
| `creator-momentum / retrain` | daily 03:11 IST | Retrain, gate, commit model | ~150 |
| `creator-momentum / monitor` | Mondays 09:53 IST | Live accuracy + drift report (artifact) | ~20 |

The repo is private, so the free GitHub plan allows 2,000 Actions minutes a month; this budget uses about 1,000.
YouTube quota: the collector caps itself at 1,500 units per run (at most ~6 runs a day, so ≤ ~9,600 of the free 10,000).
Quota for snapshots of every tracked video is reserved first; checks of channels for new uploads use what is left and
roll over to the next run. API calls run 8 at a time (`CM_COLLECT_WORKERS`). It never uses
`search.list`. Tunables live in `cm/config.py` (env-overridable: `CM_MAX_CHANNELS`, `CM_RUN_QUOTA_BUDGET`,
`CM_CHANNEL_CHECK_HOURS`, `CM_MIN_LABELLED_VIDEOS`).

### Collection schedule

GitHub's own scheduler is not reliable enough to drive collection on this repo: from Nov 30 to Dec 7 2026 it
started 19 of ~190 hourly runs, so snapshots were 6–26 h apart. The collector is therefore triggered by an
external cron, [cron-job.org](https://cron-job.org) (free), that calls GitHub's `workflow_dispatch` API every 2 hours.

1. **Token.** GitHub → *Settings → Developer settings → Fine-grained tokens → Generate new token*. Repository access:
   *Only select repositories* → `ML-projects`. Permissions: **Actions: Read and write** (nothing else). Pick an
   expiry and set a reminder to rotate it.
2. **Cron job.** In cron-job.org: *Create cronjob*.
   - URL: `https://api.github.com/repos/PrathamNawal/ML-projects/actions/workflows/creator-momentum-collect.yml/dispatches`
   - Schedule: every 2 hours (custom: minute `7`, every 2nd hour).
   - *Advanced* → Request method **POST**; headers `Accept: application/vnd.github+json`,
     `Authorization: Bearer <token>`, `X-GitHub-Api-Version: 2022-11-28`, `Content-Type: application/json`.
   - Request body: `{"ref":"master","inputs":{"scheduled":"true"}}`
   - Treat HTTP **204** as success, and turn on failure notifications.
3. **Check.** *Test run* in cron-job.org should return 204, and a `collect data` run appears in the Actions tab.
   It collects only if the last snapshot is at least 3.75 h old; otherwise it exits in seconds.

`scheduled: true` makes the dispatch go through the same minimum-gap gate as the cron, so extra or overlapping
triggers never collect twice. A run started from the Actions tab without it always collects. Health shows up as
`collection_gap_p90_hours` in the scorecard (target ≤ 5 h).

**Manual runs:** every workflow has *Run workflow* in the Actions tab. `retrain` has a `force` switch to
promote a model that fails the gate (use with care).

**Rollback:** revert the last `creator-momentum: promote retrained model` commit; Render redeploys the previous model.

**Free-tier behaviour:** Render free services sleep after 15 minutes without traffic and take about a minute
to wake. The first Claude call after a quiet period may time out — simply retry.

---

## Local development

```bash
cd "ML projects/creator-momentum"
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-train.txt
python -m pytest -q                              # 36 tests, fake YouTube API, no key needed
python -m cm.train --source synthetic            # rebuild the bootstrap model
CM_HISTORY_BACKEND=memory uvicorn app.server:app --port 8000   # http://localhost:8000/docs, MCP at /mcp
YOUTUBE_API_KEY=... python -m cm.collect --data-dir data --no-sync   # one local collector run
```

## Repository layout

```
ML projects/creator-momentum/
├── app/server.py          FastAPI REST + MCP server (one app)
├── app/ui/app.html        MCP App: forecast card, ranked lists, history dashboard
├── db/                    Supabase schema + RPC functions for prediction history
├── cm/
│   ├── config.py          all tunables
│   ├── features.py        shared feature engineering (train == serve)
│   ├── youtube.py         YouTube Data API client with quota accounting
│   ├── collect.py         scheduled data collection
│   ├── storage.py         rolling data store on a GitHub Release
│   ├── dataset.py         labelling: snapshots -> training rows
│   ├── synthetic.py       simulator for the bootstrap model
│   ├── train.py           training, evaluation, gate, MLflow
│   ├── model.py           model bundle loading + forecasts
│   ├── history.py         prediction history store, outcome resolution, accuracy summary
│   └── monitor.py         live accuracy + Evidently drift
├── models/current/        deployed bundle: model.joblib, metadata.json, reference.parquet
├── tests/                 unit, API and MCP tests
├── docs/                  USER_GUIDE, MODEL_CARD, DECISIONS
└── requirements-*.txt     pinned dependencies (serve / train)
```

## Data policy

Raw YouTube API data (video titles, stats) is kept for at most **30 days** and then deleted, following
the [YouTube API Services Developer Policies](https://developers.google.com/youtube/terms/developer-policies).
Only public video statistics are used. This is a personal, non-commercial project; review the policies
before any commercial use.
