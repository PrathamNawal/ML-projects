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
