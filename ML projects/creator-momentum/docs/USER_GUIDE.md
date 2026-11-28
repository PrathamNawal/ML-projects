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

**About the model**
- "Which Creator Momentum model is deployed, and how accurate is it?"

## 3. Reading the answer

| Field | Meaning |
|---|---|
| `predicted_views_day7` | Median forecast of views at 168 hours after publishing |
| `range_80pct` | 80% prediction interval — the outcome should land inside it about 4 times in 5 |
| `growth_multiple` | Forecast ÷ current views |
| `channel_avg_views` | Channel lifetime views ÷ number of videos (the "usual" baseline) |
| `breakout_score` | Forecast ÷ channel average. `≥3` breakout, `≥1.5` above usual, `0.67–1.5` typical, `<0.67` below usual |
| `notes` | Caveats, e.g. video too young/old for a reliable forecast |
| `model.data_source` | `synthetic` = bootstrap model (demo only); `real` = trained on collected YouTube India data |

**When to trust it most:** videos between **6 and 72 hours old**. Under 1 hour there is too little signal;
after 7 days the tool simply reports actual views.

**`rising_videos` scope:** it ranks videos that are already on YouTube India's trending chart, so it answers
"which of today's trending videos will over-perform for their channel", not "find every hidden gem".

## 4. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `YOUTUBE_API_KEY is not configured` | Key not added to Render yet | README → Go-live checklist steps 1–3. `predict_from_stats` works meanwhile. |
| Timeout on first call | Free server waking up | Retry after ~1 minute |
| `quotaExceeded` | Daily YouTube quota (10,000 units) used up | Resets at midnight Pacific time (13:30 IST) |
| `data_source: synthetic` in every answer | Real model not trained yet | Automatic once ~2,000 real videos reach day 7 |
| Connector shows no tools | Wrong URL/token | Re-copy `CM_ACCESS_TOKEN` from Render |

Health check: open `https://creator-momentum.onrender.com/health` in a browser.
