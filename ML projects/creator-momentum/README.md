# Creator Momentum — YouTube India view forecaster

Forecasts how many views a YouTube video will have **7 days after publishing**, and whether that is a
**breakout** for its channel. Built for creator-economy PMs and analysts who want to spot momentum
early, directly from Claude.

| | |
|---|---|
| **Use it in Claude** | Remote MCP server — see the [User Guide](docs/USER_GUIDE.md) |
| **REST endpoint** | `https://creator-momentum.onrender.com` (interactive docs at `/docs`) |
| **Model** | Quantile gradient boosting on log view growth — see the [Model Card](docs/MODEL_CARD.md) |
| **Design decisions** | [docs/DECISIONS.md](docs/DECISIONS.md) |
| **Status** | Deployed. Running a **bootstrap model trained on simulated data** until the YouTube API key is added and ~8 days of real data are collected (see [Go-live checklist](#go-live-checklist)). |

---

## What questions it answers

| You ask Claude | Tool used |
|---|---|
| "This video went up 6 hours ago — where will it be in a week? Is it a breakout?" | `predict_video` |
| "What's breaking out in Indian Education / Tech / Gaming right now?" | `rising_videos` |
| "Is @somecreator gaining or losing momentum?" | `channel_momentum` |
| "A video has 12k views after 10 hours, channel has 250k subs… forecast it." | `predict_from_stats` (no API key needed) |
| "Which model is deployed and how accurate is it?" | `model_info` |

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
  YT[YouTube Data API v3] --> C
  G -->|auto-deploy| S[Render: FastAPI + MCP]
  YT -->|live stats per request| S
  S --> API[REST /v1/*]
  S --> MCP[/mcp - Claude connector/]
```

| Stage | What happens | Code |
|---|---|---|
| **Collect** | Every 4h: read India's trending charts to discover channels, track *all* new uploads of those channels (hits and flops), snapshot views/likes/comments until each video is ~8 days old. | `cm/collect.py` |
| **Store** | Snapshots are parquet assets on the `creator-momentum-data` GitHub Release. Anything older than 30 days is deleted (YouTube API policy). | `cm/storage.py` |
| **Train** | Daily: label = views at 168h (interpolated). Each early observation (1–96h) becomes a row. Time-based split (train on older videos, test on newer). Three quantile models (10/50/90%). | `cm/dataset.py`, `cm/train.py` |
| **Gate & register** | Promote only if the median model cuts the baseline's error by ≥5%; never replace a real-data model with a synthetic one. Promoted bundle is committed to `models/current/`, logged to MLflow. | `cm/train.py` |
| **Serve** | Render auto-deploys on commit. One FastAPI app serves REST and the MCP server; live video stats are fetched from YouTube per request (10-min cache). | `app/server.py`, `cm/model.py` |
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
| 5 | Point Render at `master` and set repo variable `CM_DEPLOY_BRANCH=master` | Retrained models are committed to the branch Render deploys | Render → *Settings → Branch*; GitHub → *Settings → Variables → Actions* |
| 6 | *(Optional)* DagsHub MLflow | Hosted experiment tracking UI | Create a DagsHub repo, then add secrets `MLFLOW_TRACKING_URI` (`https://dagshub.com/<user>/<repo>.mlflow`), `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` (a DagsHub token). Without them, runs are kept as a workflow artifact `mlflow-local`. |

After step 4 the collector runs every 4 hours. The first real model is trained automatically once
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

```bash
curl -s -X POST https://creator-momentum.onrender.com/predict \
  -H 'content-type: application/json' \
  -d '{"views":12000,"age_hours":10,"channel_subs":250000,"channel_views":40000000,
       "channel_videos":400,"likes":900,"comments":80,"duration_sec":720,"category_id":28,
       "title":"iPhone 18 Review"}'
```

---

## Operations

| Workflow | Schedule | Purpose | Est. Actions minutes / month |
|---|---|---|---|
| `creator-momentum / CI` | on push/PR | Tests + bundled model smoke test | ~3 per push |
| `creator-momentum / collect data` | every 4h | Snapshots into the data release | ~500 |
| `creator-momentum / retrain` | daily 03:11 IST | Retrain, gate, commit model | ~150 |
| `creator-momentum / monitor` | Mondays 09:53 IST | Live accuracy + drift report (artifact) | ~20 |

The repo is private, so the free GitHub plan allows 2,000 Actions minutes a month; this budget uses about 700.
YouTube quota: the collector caps itself at 1,500 units per run (~9,000/day of the free 10,000); it never uses
`search.list`. Tunables live in `cm/config.py` (env-overridable: `CM_MAX_CHANNELS`, `CM_RUN_QUOTA_BUDGET`,
`CM_CHANNEL_CHECK_HOURS`, `CM_MIN_LABELLED_VIDEOS`).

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
python -m pytest -q                              # 15 tests, fake YouTube API, no key needed
python -m cm.train --source synthetic            # rebuild the bootstrap model
uvicorn app.server:app --port 8000               # http://localhost:8000/docs, MCP at /mcp
YOUTUBE_API_KEY=... python -m cm.collect --data-dir data --no-sync   # one local collector run
```

## Repository layout

```
ML projects/creator-momentum/
├── app/server.py          FastAPI REST + MCP server (one app)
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
