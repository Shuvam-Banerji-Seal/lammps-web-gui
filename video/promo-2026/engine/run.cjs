const fs = require('fs');
const { Session } = require('./out/engine/interpreter.js');
const { applyFileWrite } = require('./out/engine/fileWrite.js');
(async () => {
  const [script, outdir] = process.argv.slice(2);
  const text = fs.readFileSync(script, 'utf8');
  const files = new Map();
  let logs = 0; const thermo = [];
  const session = new Session({
    emit: (ev) => { if (ev.kind === 'log' && logs++ < 400) process.stderr.write(ev.text + '\n'); if (ev.kind==='thermo') thermo.push(ev.row); },
    writeFile: (n, t, ap, at) => files.set(n, applyFileWrite(files.get(n), t, ap, at)),
  }, undefined, 0);
  const dir = require('path').dirname(script);
  for (const f of fs.readdirSync(dir)) { const p = require('path').join(dir, f); if (fs.statSync(p).isFile() && !f.startsWith('in.') && f !== 'log.txt') session.addFile(f, fs.readFileSync(p, 'utf8')); }
  const t0 = Date.now();
  try { await session.execute(text); } catch (e) { console.error('ERROR', e.message); }
  fs.mkdirSync(outdir, { recursive: true });
  fs.mkdirSync(outdir, { recursive: true }); fs.writeFileSync(require('path').join(outdir, 'thermo.json'), JSON.stringify(thermo));
  for (const [k, v] of files) fs.writeFileSync(require('path').join(outdir, k), v);
  console.error('done in', (Date.now() - t0) / 1000, 's; files:', [...files.keys()].join(','));
})();
