# Diagrams

Draw every diagram as if it were for an executive review.

## Message
- The headline states the conclusion ("The support agent runs. Its self-improvement loop is not yet proven."), not "System architecture".
- The line under it names the biggest open risk.

## Colour is a signal, not decoration
| Look | Meaning |
|---|---|
| Neutral grey | Working |
| Amber, dashed | Built but not yet proven |
| Red | Risk or failure |

No colour per layer, no coloured icons. Position and headings already show layers. Each colour appears in the legend. If you need a new colour, you need a new meaning worth an executive's attention.

## Self-explanatory
- One band per layer; icon, name and one detail in every box.
- Arrows say what moves along them.
- Numbered steps sit on the boxes and match a flow strip that traces one real request, ideally a real failure.
- Mark gaps on the exact component. Say where a person takes over.
- Side panels for the harness (left) and the eval or improvement loop (right), where they exist.
- Hosting and limits in one band.
- Say each thing once. No crossing lines.
- Draw in HTML from data, not as a picture: it reads on a phone, can be searched and exports to Markdown.

## Using the component
Put a JSON file in `src/data/<name>.arch.json` (copy `example.arch.json`) and write `{% architecture name="<name>" /%}`. `harness`, `loop` and `band` are optional, and a side panel may carry one `box` note. For a small diagram on a product story page, use a second file with only `layers` (ids other than `agent` and `data`). The layer with id `agent` receives the harness arrow; the layer with id `data` feeds the loop.

Always look at a screenshot before calling it done, at laptop and phone widths.
