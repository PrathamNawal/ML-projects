# ML projects — framework

Every project in this folder follows the same lifecycle so each side project gets development,
deployment and monitoring without reinventing the plumbing. All components are free-tier.

| Stage | Standard | Tooling |
|---|---|---|
| Data | Collected or downloaded by a scheduled job, stored outside git (release assets or DagsHub) | GitHub Actions |
| Features | One shared module used by both training and serving | Python |
| Train & track | Time-aware split, explicit baseline, quality gate before promotion; every run logged | scikit-learn, MLflow (DagsHub or local) |
| Register | Promoted bundle committed to `models/current/` with `metadata.json` | git |
| Serve | FastAPI REST + MCP server in one app, auto-deployed on commit | Render (free) |
| Monitor | Scheduled live-accuracy + Evidently drift report; failing run = alert | GitHub Actions, Evidently |
| Document | README (product story), OPERATIONS, USER_GUIDE, MODEL_CARD, DECISIONS, SUCCESS_METRICS | Markdown |

## Projects

| Project | What it does | Status |
|---|---|---|
| [creator-momentum](creator-momentum/) | Forecasts day-7 YouTube views for Indian videos and flags breakouts; usable from Claude via MCP | Deployed (real-data model) |
| [California House Prediction](California%20House%20Prediction/) | Early exploratory notebook: California housing price regression | Learning exercise, kept for reference |
