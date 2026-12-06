# Creator Momentum — YouTube India view forecaster

Forecasts how many views a YouTube video will have **7 days after publishing**, and whether that is a
**breakout** for its channel. Built for creator-economy PMs and analysts who want to spot momentum
early, directly from Claude.

| | |
|---|---|
| **Use it in Claude** | Remote MCP server with an interactive MCP App (forecast cards, ranked lists, prediction history) — see the [User Guide](docs/USER_GUIDE.md) |
| **REST endpoint** | `https://creator-momentum.onrender.com` (interactive docs at `/docs`) |
| **Model** | Quantile gradient boosting on log view growth — see the [Model Card](docs/MODEL_CARD.md) |
| **Design decisions** | [docs/DECISIONS.md](docs/DECISIONS.md) |
| **Success metrics** | [docs/SUCCESS_METRICS.md](docs/SUCCESS_METRICS.md): foundation scorecard and when to invest |
| **Status** | Deployed. Running a **bootstrap model trained on simulated data** until the YouTube API key is added and ~8 days of real data are collected (see [Go-live checklist](#go-live-checklist)). |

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
- `breakout_score` — forecast ÷ the channel's lifetime average views per video.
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
  X[external cron<br/>every 30 min:<br/>cm.cadence dispatch] -->|workflow_dispatch when due| C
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
| **Train** | Daily, **multi-horizon**: from every pair of real snapshots of a video, learn growth from age *a* to any later age *T* (day 7 = 168h). A **shadow** model is trained, evaluated per horizon and kept as an artifact until 1,000 videos have day-7 labels; after that, day-7 mode releases through the gate. Each video is weighted 1 in total. Videos are split by time into fit 70%, calibrate 15% and test 15%. Three quantile models (10/50/90%) with early stopping on later videos and a conformal 80% interval. Evaluation uses a bootstrap CI, 3 rolling backtest folds, per-segment results and breakout precision. | `cm/dataset.py`, `cm/train.py` |
| **Validate** | Drop corrupted series (view-count reversals, frozen counters) and report the drop rate. | `cm/dataset.py` |
| **Gate & register** | Release gate: beat the baseline by ≥5%, calibrated 80% range, data quality, and no regression against the deployed model overall or in any segment. Never replace a real-data model with a synthetic one. The promoted bundle (models, conformal offsets, channel baseline table, data fingerprint) is committed to `models/current/` and logged to MLflow. | `cm/train.py` |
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
| 5b | **Set up the collection trigger** | GitHub drops most scheduled runs; an external cron keeps the 4 h cadence | See [Collection trigger](#collection-trigger) below |
| 6 | *(Optional)* DagsHub MLflow | Hosted experiment tracking UI | Create a DagsHub repo, then add secrets `MLFLOW_TRACKING_URI` (`https://dagshub.com/<user>/<repo>.mlflow`), `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` (a DagsHub token). Without them, runs are kept as a workflow artifact `mlflow-local`. |

After steps 4 and 5b the collector runs every 4 hours. The first real model is trained automatically once
**2,000 videos** have reached day 7 (typically 8–10 days after the key is added). Until then the
service keeps the bootstrap model and every response says `data_source: synthetic`.

---

## REST API

Base URL `https://creator-momentum.onrender.com`. `/v1/*` endpoints need header
`X-Access-Token: <CM_ACCESS_TOKEN>` (value is in the Render dashboard → Environment).

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness, model version, whether the YouTube key is configured |
| GET | `/model` | Model card summary: data source, size, test metrics |
| POST | `/predict` | Forecast from raw numbers (JSON body below). No YouTube call. |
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
| `creator-momentum / collect data` | started by the external trigger when the last snapshot is ≥ 3.75h old (≈ every 4h); backup cron every 3h | Snapshots into the data release | ~1,450 (6 runs/day × ~8 min) + ≤ 240 worst case for backup skip checks |
| `creator-momentum / retrain` | daily 03:11 IST | Retrain, gate, commit model | ~150 |
| `creator-momentum / monitor` | Mondays 09:53 IST | Live accuracy + drift report (artifact) | ~20 |

The repo is private, so the free GitHub plan allows 2,000 Actions minutes a month; this budget uses about 1,650
(at most about 1,850 if GitHub delivered every backup attempt). A real collector run takes 7–8 minutes because it
spends its full 1,500-unit YouTube budget, so the number of real runs, not skip checks, dominates the bill.
YouTube quota: the collector caps itself at 1,500 units per run (~9,000/day of the free 10,000); it never uses
`search.list`. Tunables live in `cm/config.py` (env-overridable: `CM_MAX_CHANNELS`, `CM_RUN_QUOTA_BUDGET`,
`CM_CHANNEL_CHECK_HOURS`, `CM_MIN_LABELLED_VIDEOS`).

### Collection trigger

GitHub's scheduler delivered only 11 of ~144 hourly attempts in the first week of real data (DECISIONS #24), so the
collector is started from outside. `python -m cm.cadence dispatch` (standard library only) reads the data release,
and calls `workflow_dispatch` with `force=false` only when the newest snapshot is at least `MIN_GAP_HOURS` (3.75)
old and no collector run is queued or running. Ticks that are not due cost no Actions minutes. The workflow
re-checks the same rule, so a duplicate trigger only costs a 1-minute skip.

1. **Token.** GitHub → *Settings → Developer settings → Fine-grained tokens* → repository access **only
   `ML-projects`**, permissions **Actions: Read and write** and **Contents: Read-only**. Set an expiry and a reminder
   to rotate it.
2. **Render cron job** (recommended; Render bills cron jobs by the second with a $1/month minimum, so expect $1/month):
   *New → Cron Job* → this repo, branch `master`, runtime Python 3, region Singapore, plan Starter.
   - Schedule: `*/30 * * * *`
   - Build command: `echo "no dependencies"`
   - Command: `cd "ML projects/creator-momentum" && python -m cm.cadence dispatch`
   - Environment: `GH_DISPATCH_TOKEN=<token from step 1>`, `GITHUB_REPOSITORY=PrathamNawal/ML-projects`
3. **Check:** in the cron job's logs each tick prints `skip: …` or `dispatched: …`. Within a day, Actions should
   show `workflow_dispatch` runs about 4 h apart, and the next scorecard should show `collection_gap_p90_hours` ≤ 5.

Any other always-on scheduler works the same way: a free Cloudflare Worker cron trigger calling the same two API
endpoints, or `*/30 * * * * cd ".../creator-momentum" && GH_DISPATCH_TOKEN=... python3 -m cm.cadence dispatch`
on a machine that is always on. If the external trigger stops, the 3-hourly GitHub backup cron still collects,
but at GitHub's unreliable cadence.

**Manual runs:** every workflow has *Run workflow* in the Actions tab. The collector's `force` switch is on by
default, so a manual run always collects. `retrain` has a `force` switch to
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
python -m pytest -q                              # 43 tests, fake YouTube API, no key needed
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
│   ├── cadence.py         is a collection due? + external workflow_dispatch trigger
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
