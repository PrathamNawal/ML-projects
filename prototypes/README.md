# Blog and docs prototypes

The same Creator Momentum content built two ways: a home page, one docs page and one blog post, each with an
animation, a diagram, a chart and an interactive calculator. The chart reads the deployed model's
`metadata.json` at build time.

## Astro + Markdoc (Starlight)

Needs Node 22 and Python 3.

```bash
cd prototypes/astro
npm ci
npm run dev
```

## Quarto

Needs [Quarto](https://quarto.org) 1.11 and Python 3.

```bash
cd prototypes/quarto
quarto preview
```

## What differed

| | Astro + Markdoc | Quarto |
|---|---|---|
| Chart and calculator | Hand-written components | A few lines of Observable JS in the page |
| Unknown tag | Build fails | A warning for an unknown shortcode; the build succeeds |
| Page libraries | Bundled with the site | Chart and calculator load from cdn.jsdelivr.net |
| `llms.txt` | Plugin; chart text kept, calculator partly lost | Built in; keeps the chart and calculator source code, not the values |

Nothing here is deployed: there is no publishing workflow yet.
