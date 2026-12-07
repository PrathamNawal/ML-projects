# User Guide — Creator Momentum in Claude

This guide shows how to connect the Creator Momentum MCP server to Claude and how to read its answers.

## 1. Connect it

You need the **MCP URL**:

```
https://creator-momentum.onrender.com/mcp/<CM_ACCESS_TOKEN>
```

`<CM_ACCESS_TOKEN>` is a secret path segment that stops strangers from spending the YouTube quota. Find it in
the Render dashboard → `creator-momentum` → **Environment** → `CM_ACCESS_TOKEN`. Treat the full URL like a
password; to rotate it, change the value in Render (it redeploys) and update the connector.

### Claude (web or desktop app)
1. Open **Settings → Connectors**.
2. Choose **Add custom connector**.
3. Name: `Creator Momentum`. URL: the MCP URL above. Leave authentication empty.
4. Save. In a chat, open the tools menu and make sure *Creator Momentum* is enabled.

### Claude Code (terminal)
```bash
claude mcp add --transport http creator-momentum "https://creator-momentum.onrender.com/mcp/<CM_ACCESS_TOKEN>"
```

> **First call after a quiet period:** the free server sleeps after 15 idle minutes and needs ~1 minute to
> wake. If Claude reports a timeout, ask again.

## 2. Things to ask

**Spot momentum on one video**
- "Use Creator Momentum to forecast https://youtu.be/XXXXXXXXXXX. Is it a breakout for the channel?"
- "This Short went up 5 hours ago: <link>. Where will it land by day 7?"

**Scan the market**
- "What's breaking out on YouTube India in Education right now? Top 5 with reasons."
- "Compare rising videos in Gaming vs Science & Technology this week."

**Track creators**
- "Is @<handle> gaining or losing momentum? Look at the last 12 uploads."
- "Which of these three channels has the strongest recent momentum: @a, @b, @c?"

**No YouTube link handy (works even without an API key)**
- "Forecast a video with 12,000 views after 10 hours; channel has 250k subscribers, 40M total views, 400
  videos; 12-minute tech review."

**Review past predictions (opens the history panel)**
- "Show my Creator Momentum prediction history for the last 30 days."
- "How accurate have my forecasts been? Which breakout calls came true?"
- "What did I predict for https://youtu.be/XXXXXXXXXXX and what actually happened?"

**About the model**
- "Which Creator Momentum model is deployed, and how accurate is it?"

## 3. The interactive panel (MCP App)

In Claude, these tools open an interactive panel inside the conversation:

| Tool | Panel |
|---|---|
| `predict_video` | Forecast card: day-7 forecast, 80% range bar (grey tick = views now), breakout verdict, and an *Expected views over time* curve (24h, 2d, 3d, 5d, 7d) with its 80% band |
| `rising_videos`, `channel_momentum` | Ranked table with forecasts and verdict chips; titles open the video |
| `prediction_history` | Accuracy tiles, a forecast-vs-actual chart, filters (All / With outcome / Waiting), 7d/14d/30d and Refresh buttons that reload the data in place |

History accuracy tiles:
- **Median error:** typical gap between forecast and real day-7 views.
- **Inside 80% range:** share of outcomes that landed inside the predicted range. A well-calibrated model is near 80%.
- **Breakout calls:** predicted breakouts (score ≥3) that really reached ≥3× the channel average.
- An outcome marked **est.** was read after day 7 and converted back to a day-7 estimate.

Other MCP clients without app support get the same information as JSON text.

## 4. Reading the answer

| Field | Meaning |
|---|---|
| `predicted_views_day7` | Median forecast of views at 168 hours after publishing |
| `range_80pct` | 80% prediction interval — the outcome should land inside it about 4 times in 5 |
| `trajectory` | Forecast views (and 80% range) at 24h, 48h, 72h, 120h and 168h after publishing; never decreasing |
| `channel_baseline` | `recent_median` (channel's recent uploads, same format) or `lifetime_average` fallback |
| `growth_multiple` | Forecast ÷ current views |
| `channel_avg_views` | Channel lifetime views ÷ number of videos (the "usual" baseline) |
| `breakout_score` | Forecast ÷ channel average. `≥3` breakout, `≥1.5` above usual, `0.67–1.5` typical, `<0.67` below usual |
| `notes` | Caveats, e.g. video too young/old for a reliable forecast |
| `model.data_source` | `synthetic` = bootstrap model (demo only); `real` = trained on collected YouTube India data |

**When to trust it most:** videos between **6 and 72 hours old**. Under 1 hour there is too little signal;
after 7 days the tool simply reports actual views.

**`rising_videos` scope:** it ranks videos that are already on YouTube India's trending chart, so it answers
"which of today's trending videos will over-perform for their channel", not "find every hidden gem".

## 5. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `YOUTUBE_API_KEY is not configured` | Key not added to Render yet | [Operations guide](OPERATIONS.md#go-live-checklist) steps 1–3. `predict_from_stats` works meanwhile. |
| Timeout on first call | Free server waking up | Retry after ~1 minute |
| `quotaExceeded` | Daily YouTube quota (10,000 units) used up | Resets at midnight Pacific time (13:30 IST) |
| `data_source: synthetic` in every answer | The bootstrap model is deployed (only before the first real release, or after a rollback) | Check `model_info`; the daily retrain releases a real model through the gate |
| Connector shows no tools | Wrong URL/token | Re-copy `CM_ACCESS_TOKEN` from Render |
| History says "not configured" | Supabase env vars missing on Render | [Operations guide](OPERATIONS.md#prediction-history) |
| History rows stay "Waiting" | Video not yet 7 days old, or no YouTube key | Outcomes fill in automatically after day 7 once the key is set |
| History error after a quiet week | Free Supabase project paused | Restore it in the Supabase dashboard |

Health check: open `https://creator-momentum.onrender.com/health` in a browser.
