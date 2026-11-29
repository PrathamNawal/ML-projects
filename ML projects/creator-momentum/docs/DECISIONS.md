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
