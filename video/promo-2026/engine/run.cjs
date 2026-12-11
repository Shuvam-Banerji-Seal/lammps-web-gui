const fs = require('fs');
const path = require('path');
const { Session } = require('./out/engine/interpreter.js');
const { applyFileWrite } = require('./out/engine/fileWrite.js');
(async () => {
  const [script, outdir] = process.argv.slice(2);
  const text = fs.readFileSync(script, 'utf8');
  const files = new Map();
  let logs = 0; const thermo = [];
  const session = new Session({
    emit: (ev) => { if (ev.kind === 'log' && logs++ < 400) process.stderr.write(ev.text + '\n'); if (ev.kind === 'thermo') thermo.push(ev.row); },
    writeFile: (n, t, ap, at) => files.set(n, applyFileWrite(files.get(n), t, ap, at)),
  }, undefined, 0);
  // Hand the example's data files to the engine. The directory entry's own type
  // is used instead of a separate stat, so nothing is checked and then reopened.
  const dir = path.dirname(script);
  for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
    if (!ent.isFile() || ent.name.startsWith('in.') || ent.name === 'log.txt') continue;
    session.addFile(ent.name, fs.readFileSync(path.join(dir, ent.name), 'utf8'));
  }
  const t0 = Date.now();
  try { await session.execute(text); } catch (e) { console.error('ERROR', e.message); }
  fs.mkdirSync(outdir, { recursive: true });
  fs.writeFileSync(path.join(outdir, 'thermo.json'), JSON.stringify(thermo));
  for (const [k, v] of files) fs.writeFileSync(path.join(outdir, k), v);
  console.error('done in', (Date.now() - t0) / 1000, 's; files:', [...files.keys()].join(','));
})();
