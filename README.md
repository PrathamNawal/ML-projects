# ML products, shipped end to end

Machine-learning products taken from problem framing to a monitored production service: who it's for, what
"good" means, what shipped, and the trade-offs made along the way. Each product has a success-metric scorecard,
a release gate that blocks regressions, a decision log and a model card.

## Creator Momentum — spot YouTube breakouts in hours, not days

![Creator Momentum MCP App: a day-7 forecast card for one video, then the ranked list of rising videos](ML%20projects/creator-momentum/docs/media/demo.gif)

*The MCP App rendering live tool output from 7 Dec 2026 (real-data model), replayed in a minimal MCP host ([how it was made](ML%20projects/creator-momentum/docs/media/demo-src/)).*

Forecasts a YouTube India video's day-7 views from its first hours, and says whether that's a breakout *for its
channel*. Built for creator-economy PMs, analysts and agencies. It runs live inside Claude as an MCP App and over REST.

- **Shipped:** a live service, nightly retraining, a release gate, weekly drift and accuracy monitoring, and
  prediction history scored against real outcomes.
- **Retired the launch model on evidence.** The simulated-data launch model tested 5% *worse* than a lookup table on
  real videos. Its replacement is **14.5% better than the baseline**, its 80% range captures **75%** of real
  outcomes (vs 52%), and it has **95% breakout precision**, measured on 600 held-out videos.
- **Chose honest numbers over a better headline:** shipped the +14.5% model trained under a leakage guard,
  not a +20% candidate that the guard would have rejected.
- **Let the scorecard pick the next investment:** it pointed at data collection, not the model, and the
  root causes were fixed in week 2.

**Read:** [Product overview](ML%20projects/creator-momentum/) ·
[Top 5 product decisions](ML%20projects/creator-momentum/docs/DECISIONS.md#top-5-product-decisions) ·
[Success metrics](ML%20projects/creator-momentum/docs/SUCCESS_METRICS.md) ·
[Model card](ML%20projects/creator-momentum/docs/MODEL_CARD.md) ·
[Try it in Claude](ML%20projects/creator-momentum/docs/USER_GUIDE.md)

## My role

I set the product direction, users and success metrics, defined the release criteria, made the ship/no-ship and
trade-off calls, and reviewed every change before it merged. Implementation was done with Claude Code as the
engineering agent; commits it wrote carry a `Co-Authored-By: Claude` line.

## Also here

- [California House Prediction](ML%20projects/California%20House%20Prediction/): an early exploratory notebook
  (housing-price regression), kept for reference. Not a product.
- [Shared framework](ML%20projects/README.md): the lifecycle every product here follows (data, features,
  training with a release gate, registry, serving, monitoring, docs) on free-tier infrastructure.
