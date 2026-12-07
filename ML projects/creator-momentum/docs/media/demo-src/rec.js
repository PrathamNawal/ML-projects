const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch();
  const ctx = await b.newContext({ viewport: { width: 960, height: 680 }, recordVideo: { dir: 'vid', size: { width: 960, height: 680 } } });
  const p = await ctx.newPage();
  await p.goto('http://localhost:8790/host.html');
  await p.waitForFunction(() => document.title === 'done', null, { timeout: 120000 });
  await p.waitForTimeout(800);
  await ctx.close(); await b.close();
})();
