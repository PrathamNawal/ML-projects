# Portfolio site

Astro + Starlight + Markdoc. Needs Node 22 and Python 3.

```bash
cd portfolio
npm ci
npm run dev
```

- Pages live in `src/content/docs/`.
- `npm run build` copies the demo and model metrics from Creator Momentum, then writes the site to `dist/`.
- `python3 scripts/readability.py` reports each page's reading grade.

Writing rules: answer first; decisions over features; every number has a source; keep what failed; say who did
what; plain words.

Not deployed: there is no publishing workflow yet.

## Architecture diagram rules

1. Title, one line saying what the system is, and a legend.
2. One band per layer, with an icon, name and detail in every box.
3. Arrows say what moves along them.
4. Step numbers sit on the boxes and match a flow strip that traces one real request.
5. Mark what is unproven, what is a known gap and where a person takes over.
6. Say each thing once. Draw in HTML, not as a picture, so it reads on a phone and can be searched.

Colour is a signal, not decoration. Neutral means working, amber dashed means not yet proven, red means risk or failure. The headline states the conclusion, as for an executive review.
