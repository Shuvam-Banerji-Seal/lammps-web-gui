#!/usr/bin/env node
// The README's pictures (docs/screenshots), taken from the app itself in headless Chrome.
//   PLAYWRIGHT=/path/to/playwright-core node scripts/screenshots/take.cjs <app url> [name,name,..]
// CHROME_ARGS: the browser's switches; for WebGPU on Linux those of scripts/chrome-gpu.sh
// The notebook pictures run the experiment of the films, water between two sheets of graphene (video/sim/graphene-water.in).
const { chromium } = require(process.env.PLAYWRIGHT ?? 'playwright-core');
const fs = require('fs'), path = require('path');
const [url, only] = process.argv.slice(2), root = path.join(__dirname, '../..'), OUT = path.join(root, 'docs/screenshots');
const cells = fs.readFileSync(path.join(root, 'video/sim/graphene-water.in'), 'utf8').split(/^# ---- .*\n/m).map((s) => s.trim()).filter(Boolean);
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const btn = (p, name, exact = false) => p.getByRole('button', { name, exact }).first();
const theme = async (p, v) => { await p.getByLabel('Color theme').selectOption(v); await wait(400); };
const open = async (p, q, ms = 2500) => { await p.goto(url + q); await wait(ms); };
const idle = async (p) => { await wait(800); await p.waitForFunction(() => document.querySelector('button[aria-label="Stop the run"]').disabled, null, { timeout: 600000 }); await wait(600); };
const fill = async (p, texts) => { for (let n = 1; n <= texts.length; n++) { const t = p.locator(`textarea[aria-label="Cell ${n} input"]`); if (!await t.count()) { await p.getByLabel(`Add a code cell below cell ${n - 1}`).click(); } await t.fill(texts[n - 1]); } };
const runCell = async (p, n) => { await p.getByLabel(`Run cell ${n}`, { exact: true }).click(); await idle(p); };
const template = async (p) => { await open(p, '?module=builder'); await p.getByTitle('Start from a ready-made pipeline').click(); await btn(p, /^Lennard-Jones fluid/).click(); await wait(700); };
const step = (p, n) => p.locator(`[aria-label="${n} step"]`).first();
const pan = async (p, el, y) => { for (let k = 0; k < 6; k++) { const b = await el.boundingBox(), d = y - (b.y + b.height / 2); if (Math.abs(d) < 25) return; const m = Math.max(-380, Math.min(380, d)); await p.mouse.move(330, d < 0 ? 800 : 330); await p.mouse.down(); await p.mouse.move(330, (d < 0 ? 800 : 330) + m, { steps: 12 }); await p.mouse.up(); await wait(200); } };
const drag = async (p, sel, dx, dy) => { const b = await p.locator(sel).first().boundingBox(), x = b.x + b.width / 2, y = b.y + b.height / 2; await p.mouse.move(x, y); await p.mouse.down(); await p.mouse.move(x + dx, y + dy, { steps: 14 }); await p.mouse.up(); await p.mouse.move(b.x + b.width / 2, b.y + 6); await wait(500); };

const desktop = {
  'app-light': async (p) => { await template(p); await step(p, 'boundary').click(); },
  'app-desktop': async (p) => { await template(p); await theme(p, 'midnight'); await step(p, 'dimension').click(); },
  'templates-menu': async (p) => { await open(p, '?module=builder'); await p.getByTitle('Start from a ready-made pipeline').click(); },
  'script-builder': async (p) => { await template(p); await p.getByTitle('View the generated script').click(); await p.locator('[aria-label^="Script check"]').first().click(); },
  'flowchart-branching': async (p) => { await template(p); const v = step(p, 'velocity'); await pan(p, v, 420); await v.click({ position: { x: 80, y: 40 } }); await v.getByLabel('Fork a concept here').click(); },
  'script-check': async (p) => { await template(p); const m = step(p, 'mass'); await pan(p, m, 520); await m.click({ position: { x: 80, y: 40 } }); await m.getByTitle('Remove').click(); await p.locator('[aria-label^="Script check"]').first().click(); },
  'compiler-flags': async (p) => { await open(p, '?module=compiler'); await btn(p, /^Materials \/ metals/).click(); await btn(p, /^NVIDIA GPU — KOKKOS/).click(); await p.getByRole('button', { name: /^PKG_KSPACE/ }).first().click(); },
  'viewer-c60': async (p) => { await open(p, '?module=viewer&example=c60', 3500); await p.keyboard.press('Space'); await drag(p, 'canvas', 60, 30); },
  'viewer-dump-playback': async (p) => { await open(p, '?module=viewer&example=pour', 5200); await p.locator('input[type="range"][aria-label*="rame"]').first().fill('26'); await wait(500); },
  'analysis-desktop': async (p) => { await open(p, '?module=viewer&example=melt', 3500); await p.locator('#viewer-tab-analysis').click(); await wait(3500); },
  'simulation-box': async (p) => { await open(p, '?module=viewer&example=mof5', 3800); },
  'viewer-representations': async (p) => {
    const shots = [];
    for (const rep of ['Ball & Stick', 'Space Fill', 'Licorice', 'Glass']) {
      await open(p, '?module=viewer&example=dna', 3000); await p.keyboard.press('Space'); await p.locator('#viewer-tab-view').click(); await btn(p, new RegExp(`^${rep}`)).click(); await p.mouse.move(700, 20); await wait(900);
      const b = await p.locator('canvas').first().boundingBox(); shots.push((await p.screenshot({ clip: { x: b.x + b.width / 2 - 235, y: b.y + b.height / 2 - 330, width: 470, height: 640 } })).toString('base64'));
    }
    await p.setViewportSize({ width: 1904, height: 640 }); await p.setContent(`<body style="margin:0;display:flex;gap:8px;background:#fff">${shots.map((x) => `<img src="data:image/png;base64,${x}">`).join('')}</body>`);
  },
  'shortcuts-overlay': async (p) => { await open(p, '?module=viewer&example=dna', 3500); await p.keyboard.press('h'); },
  'notebook-script': async (p) => { await open(p, '?module=notebook', 3500); await fill(p, [cells[0], cells[1]]); await runCell(p, 1); await runCell(p, 2); await drag(p, 'canvas', 60, -14); },
  'notebook-run': async (p) => { await open(p, '?module=notebook', 3500); await fill(p, cells.slice(0, 4)); for (const n of [1, 2, 3]) await runCell(p, n); await drag(p, 'canvas', 60, -18); await runCell(p, 4); const c = p.getByLabel('Cell 4 input'); await c.scrollIntoViewIfNeeded(); await p.getByLabel('Thermo run').selectOption({ label: 'cell 4' }); await p.getByLabel('Add a column to temp').selectOption('v_gap'); await wait(700); await p.locator('[aria-label="Thermo chart temp, v_gap"]').scrollIntoViewIfNeeded(); },
};
const phone = {
  'app-mobile': async (p) => { await open(p, '?module=notebook', 3500); await btn(p, /^Run all/).click(); await idle(p); await wait(500); },
  'analysis-mobile': async (p) => { await open(p, '?module=viewer&example=melt', 4000); await p.getByTitle('Open sidebar (O)').click(); await wait(500); await p.locator('#viewer-tab-analysis').click(); await wait(3500); },
  'viewer-dock-mobile': async (p) => { await open(p, '?module=viewer&example=rhodopsin', 5000); },
};
(async () => {
  const b = await chromium.launch({ executablePath: process.env.CHROME ?? '/usr/bin/google-chrome', headless: true, args: (process.env.CHROME_ARGS ?? '--ignore-gpu-blocklist').split(' ') });
  const want = (n) => !only || only.split(',').includes(n);
  for (const [set, opts] of [[desktop, { viewport: { width: 1600, height: 1000 } }], [phone, { viewport: { width: 390, height: 844 }, deviceScaleFactor: 1.5, isMobile: true, hasTouch: true }]]) for (const [name, make] of Object.entries(set)) {
    if (!want(name)) continue;
    const c = await b.newContext(opts), p = await c.newPage(); p.setDefaultTimeout(15000);
    try { await make(p); await wait(700); await p.screenshot({ path: path.join(OUT, `${name}.png`) }); console.log('ok', name); } catch (e) { console.log('FAILED', name, e.message.split('\n')[0]); }
    if (name === 'notebook-run' && want('notebook-monitor')) { const m = p.locator('xpath=//*[normalize-space(text())="Device and performance"]/..').first(); await m.scrollIntoViewIfNeeded(); await m.screenshot({ path: path.join(OUT, 'notebook-monitor.png') }); console.log('ok notebook-monitor'); }
    await c.close();
  }
  await b.close();
})();
