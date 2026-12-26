# Site build and checks

Stack: Astro with Starlight and Markdoc, hosted on GitHub Pages. Chosen because Markdoc fails the build on an unknown tag, and `llms.txt` plus a Markdown copy of each page make it readable by AI assistants. If the repository already has a docs stack, use that and keep the rules.

## One site, many projects
One site per owner or repository. Each flagship gets a sidebar group in `astro.config.mjs` with "Product story" and, if agentic, "Agent design". Page names are `work/<project>` and `work/<project>-design`. Supporting projects go in a table on the home page or one shared page.

## Set up
```bash
cp -r <skill>/assets/site <repo>/portfolio
cp <skill>/scripts/{readability.py,check_site.cjs,verify_skill.py} <repo>/portfolio/scripts/
cd <repo>/portfolio && npm install
```
Then edit `site.json` (name, URLs, positioning, sidebar) and replace the example pages and data.

## Check before reporting
```bash
npm run build
node scripts/check_site.cjs
python3 scripts/readability.py
python3 scripts/verify_skill.py
```
`verify_skill.py` checks page structure, diagram rules and banned content. It cannot check truth: have a second reader, not the writer, trace each claim to its source.
`check_site.cjs` visits every page at laptop and phone widths, light and dark, and reports page errors, broken requests, sideways scroll and accessibility violations, with screenshots in `checks/`. It needs Playwright; if it is not installed, `npm i -D playwright` and `npx playwright install chromium`.

Also: build from a fresh clone (generated or empty folders are not in git), open the screenshots yourself, and click any demo or tab.

## Publishing
Only when asked. A site usually belongs in the owner's `<user>.github.io` repository. Set `BASE_PATH` for a project site.
