// render.cjs <shot> <out dir> <first> <last> [step] ; env Q=passes W=width
const { chromium } = require(process.env.PLAYWRIGHT ?? 'playwright-core'), fs = require('fs'), http = require('http'), path = require('path');
const [shot, out, a, b, st] = process.argv.slice(2), Q = Number(process.env.Q ?? 96), W = process.env.W ?? 1920;
(async () => {
  const mime = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json' }, srv = http.createServer((q, r) => { const f = path.join(__dirname, path.normalize(new URL(q.url, 'http://x').pathname).replace(/^\/$/, '/index.html')); fs.readFile(f, (e, d) => { r.writeHead(e ? 404 : 200, { 'content-type': mime[path.extname(f)] ?? 'application/octet-stream' }); r.end(d); }); }).listen(0, '127.0.0.1'); await new Promise((r) => srv.on('listening', r));
  const br = await chromium.launch({ executablePath: '/usr/bin/google-chrome', headless: true, args: ['--use-gl=angle', '--use-angle=gl-egl', '--ignore-gpu-blocklist'] }); const p = await br.newPage(); p.on('pageerror', (e) => console.log('ERR', e.message)); p.on('console', (m) => { if (m.type() === 'error') console.log('console', m.text().slice(0, 300)); });
  await p.goto(`http://127.0.0.1:${srv.address().port}/?w=${W}`); await p.waitForFunction(() => window.shotsReady, null, { timeout: 40000 }); fs.mkdirSync(out, { recursive: true });
  for (let f = Number(a); f <= Number(b); f += Number(st ?? 1)) { const o = `${out}/${String(Math.round(f * (process.env.FPS60 ? 2 : 1))).padStart(4, '0')}.jpg`; if (fs.existsSync(o)) continue; const t = Date.now(); const d = await p.evaluate(([s, f, q]) => window.renderFrame(s, f, q), [shot, f, Q]); fs.writeFileSync(o + '.tmp', Buffer.from(d, 'base64')); fs.renameSync(o + '.tmp', o); console.log(shot, f, `${Date.now() - t} ms`); }
  await br.close(); srv.close();
})().catch((e) => { console.log('FAILED', e.message.slice(0, 600)); process.exit(1); });
