#!/usr/bin/env node
/*
 * The pictures of the viewer's example gallery (public/examples/thumbs/<id>.webp), taken from the app itself:
 *
 *   npm run build && ln -sfn . dist/lammps-web-gui && python3 -m http.server 8798 --bind 127.0.0.1 --directory dist &
 *   PLAYWRIGHT=/path/to/playwright-core node scripts/viewer-examples/make_thumbs.cjs http://127.0.0.1:8798/lammps-web-gui/ <directory>
 *   python3 scripts/viewer-examples/thumbs_to_webp.py <directory> public/examples/thumbs
 *
 * CHROME names the browser (default /usr/bin/google-chrome). playwright-core is not a dependency of this repository.
 */
const { chromium } = require(process.env.PLAYWRIGHT ?? 'playwright-core');
const [url, out, only] = process.argv.slice(2);

/** The frame shown of a trajectory (0-based), and how far to zoom in (keyboard +). */
const SHOTS = {
  crack: { frame: 14, zoom: 3 }, pour: { frame: 26, zoom: 1 }, micelle: { frame: 45, zoom: 3 }, nanoparticle: { frame: 30, zoom: 2 }, melt: { frame: 20, zoom: 1 },
  myoglobin: { zoom: 3 }, dna: { zoom: 1 }, rhodopsin: { zoom: 2 }, c60: { zoom: 5 }, peapod: { zoom: 3 }, graphene: { zoom: 4 }, mof5: { zoom: 2 }, quartz: { zoom: 2 }, ice: { zoom: 1 },
};

const main = async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME ?? '/usr/bin/google-chrome', headless: true,
    args: ['--use-angle=vulkan', '--enable-features=Vulkan', '--disable-vulkan-surface'],
  });
  for (const [id, shot] of Object.entries(SHOTS)) {
    if (only && !only.split(',').includes(id)) continue;
    const page = await browser.newPage({ viewport: { width: 1344, height: 640 }, colorScheme: 'dark', reducedMotion: 'reduce', deviceScaleFactor: 1 });
    await page.addInitScript(() => localStorage.setItem('m3d.theme', 'dark'));
    await page.goto(`${url}?module=viewer&example=${id}`);
    await page.waitForFunction(() => /[\d,]+ atoms/.test(document.body.innerText) && document.querySelector('canvas'), null, { timeout: 30000 });
    await page.waitForTimeout(1200);
    // the keys first: with the frame slider in focus they would go to it
    for (let k = 0; k < shot.zoom; k++) await page.keyboard.press('+');
    if (shot.frame !== undefined) await page.locator('input[type="range"][aria-label*="rame"]').first().fill(String(shot.frame));
    await page.addStyleTag({ content: 'body * { visibility: hidden !important } canvas { visibility: visible !important }' });
    await page.waitForTimeout(900);
    const box = await page.locator('canvas').first().boundingBox();
    // the middle of the canvas, 8 : 5
    const h = Math.min(box.height, box.width * 5 / 8), w = h * 8 / 5;
    await page.screenshot({ path: `${out}/${id}.png`, clip: { x: box.x + (box.width - w) / 2, y: box.y + (box.height - h) / 2, width: w, height: h } });
    console.log(id);
    await page.close();
  }
  await browser.close();
};
main().catch((e) => { console.error(e); process.exit(1); });
