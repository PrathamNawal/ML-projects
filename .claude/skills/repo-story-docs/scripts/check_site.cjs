// Visit every built page at two widths and two themes. Run from the site folder after `npm run build`.
const fs = require('fs');
const http = require('http');
const path = require('path');
const { createRequire } = require('module');
const local = createRequire(path.join(process.cwd(), 'package.json'));
let chromium;
try { ({ chromium } = local('playwright')); } catch { ({ chromium } = require('playwright')); }
const axe = local.resolve('axe-core/axe.min.js');

const dist = path.resolve('dist');
const types = { '.html': 'text/html', '.css': 'text/css', '.js': 'text/javascript', '.svg': 'image/svg+xml', '.json': 'application/json' };
const server = http.createServer((req, res) => {
  let file = path.join(dist, decodeURIComponent(req.url.split('?')[0]));
  if (!file.startsWith(dist)) return res.writeHead(403).end();
  if (fs.existsSync(file) && fs.statSync(file).isDirectory()) file = path.join(file, 'index.html');
  if (!fs.existsSync(file)) return res.writeHead(404).end();
  res.writeHead(200, { 'Content-Type': types[path.extname(file)] || 'application/octet-stream' });
  fs.createReadStream(file).pipe(res);
});

const pages = fs.readdirSync(dist, { recursive: true })
  .filter((f) => f.endsWith('index.html'))
  .map((f) => '/' + f.replace(/index\.html$/, '').replaceAll('\\', '/'));

server.listen(0, async () => {
  const origin = `http://127.0.0.1:${server.address().port}`;
  const browser = await chromium.launch();
  fs.mkdirSync('checks', { recursive: true });
  let failed = 0;
  for (const url of pages) {
    for (const [width, w, h] of [['laptop', 1280, 900], ['phone', 390, 844]]) {
      for (const scheme of ['light', 'dark']) {
        const page = await browser.newPage({ viewport: { width: w, height: h }, colorScheme: scheme });
        const errors = [];
        page.on('pageerror', (e) => errors.push(e.message));
        page.on('response', (r) => r.status() >= 400 && errors.push(`${r.status()} ${r.url()}`));
        await page.goto(origin + url, { waitUntil: 'networkidle' });
        await page.waitForTimeout(500);
        if (scheme === 'light') await page.screenshot({ path: `checks/${url.replaceAll('/', '_') || '_'}${width}.png`, fullPage: true });
        const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
        await page.addScriptTag({ path: axe });
        const violations = await page.evaluate(async () =>
          (await window.axe.run(document, { runOnly: ['wcag2a', 'wcag2aa', 'wcag21aa', 'wcag22aa'] })).violations.map((v) => `${v.id}: ${v.nodes[0].target}`));
        if (errors.length || overflow > 0 || violations.length) failed++;
        console.log(url, width, scheme, JSON.stringify({ errors, overflow, violations }));
        await page.close();
      }
    }
  }
  await browser.close();
  server.close();
  console.log(!pages.length ? 'No pages found. Run npm run build first.' : failed ? `${failed} views need attention` : `All ${pages.length} pages passed`);
  process.exitCode = failed || !pages.length ? 1 : 0;
});
