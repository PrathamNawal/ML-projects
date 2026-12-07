# Creator Momentum — spot YouTube breakouts in hours, not days

![Creator Momentum MCP App: a day-7 forecast card for one video, then the ranked list of rising videos](docs/media/demo.gif)

*The MCP App rendering live tool output from 7 Dec 2026 (real-data model), replayed in a minimal MCP host ([how it was made](docs/media/demo-src/)).*

## The problem

Creator-economy PMs, analysts and agencies need to know early which Indian YouTube videos are taking off. By the
time a video is visibly trending, the opportunity has passed. A raw view count can't tell you whether 12k views
at hour 10 is a hit *for that channel*.

**Creator Momentum** forecasts a video's views at day 7 from its first hours, with an 80% range. It also gives a
**breakout score**: the forecast divided by the channel's usual views. You ask in plain language inside Claude
and get a forecast card or a ranked list.

## How it works

```mermaid
flowchart LR
  A[Watch<br/>new uploads of ~1,300 Indian channels,<br/>hits and flops alike] --> B[Learn<br/>how views grow over 7 days,<br/>retrained nightly]
  B --> C[Ship only if better<br/>than the live model,<br/>in every segment]
  C --> D[Answer in Claude<br/>forecast, range,<br/>breakout score]
  D --> E[Score itself<br/>against real day-7 views]
  E -.-> B
```

## Results

The first model was trained on simulated data so the product could launch before real data existed. Once real
data arrived, the release gate showed it was worse than a simple lookup table, and it was replaced.

| On 600 held-out real videos | Live model (real data) | Launch model (simulated) |
|---|---|---|
| Better than a simple baseline by | **14.5%** | −5% |
| Real outcomes inside the 80% range | **75%** | 52% |
| Predicted breakouts that were real | **95%** | 88% |

## Key product decisions

- **Track every upload, not just trending videos.** Learning only from hits would teach the model that
  everything goes viral.
- **Ship early, then let evidence retire the launch model.** It shipped on simulated data with a warning on
  every answer, and a gate replaced it once real data proved a better one.
- **Honest numbers over a better headline.** I shipped the 14.5% model, not a 20% candidate whose gain might
  have come from data leaking between training and test.
- **A scorecard decides where to invest.** In week 1 it pointed at data collection, not the model.

All five decisions, with the options and costs: [Top 5 product decisions](docs/DECISIONS.md#top-5-product-decisions).

## My role

I set the product direction, users and success metrics, defined the release criteria, made the ship/no-ship and
trade-off calls, and reviewed every change before it merged. Implementation was done with Claude Code as the
engineering agent.

## Try it

- **In Claude:** add the connector and ask, for example, "What's breaking out in Indian gaming right now?"
  See the [User Guide](docs/USER_GUIDE.md).
- **Over REST:** `https://creator-momentum.onrender.com/docs`. The free host sleeps when idle, so the first call
  can take about a minute.

## Status

Live since 28 Nov 2026; real-data model since 6 Dec. There are only about 8 days of real data so far, so the
numbers above will move as the 30-day window fills. Next: double the collection rate to every 4 hours.

## Go deeper

| If you want… | Read |
|---|---|
| The trade-offs and why | [Decisions](docs/DECISIONS.md) |
| How success is measured, and when to invest | [Success metrics](docs/SUCCESS_METRICS.md) |
| The model, its data and its limits | [Model card](docs/MODEL_CARD.md) |
| Architecture, setup, APIs and operations | [Operations guide](docs/OPERATIONS.md) |
| How to use it in Claude | [User guide](docs/USER_GUIDE.md) |
