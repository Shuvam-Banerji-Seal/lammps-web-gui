/**
 * /mcp/run.html of the site (written by mcp/build.mjs): the page that runs the engine for an agent. The MCP server opens it
 * in a headless browser to use the GPU (browserEngine.ts); an agent that drives a browser itself can call
 * window.lammps.run() on it. The page starts the site's engine worker and passes its messages on
 * (src/engine/protocol.ts); as the app does (src/coi.ts), it reloads itself once to become cross-origin isolated, which the
 * engine's shared-memory threads need.
 */
export const runPageHtml = (worker: string): string => `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<link rel="icon" href="../logo.svg">
<title>LAMMPS Web GUI: run page for agents</title>
<style>body{font:16px/1.5 system-ui,sans-serif;max-width:46rem;margin:2rem auto;padding:0 1rem;color:#18181b;background:#fff}pre{background:#f4f4f5;padding:.75rem;overflow:auto}@media (prefers-color-scheme:dark){body{color:#e4e4e7;background:#18181b}pre{background:#27272a}a{color:#93c5fd}}</style>
</head>
<body>
<h1>Run page for agents</h1>
<p>This page runs LAMMPS input with the engine of the <a href="../">LAMMPS Web GUI</a>, in this browser, for programs that drive a browser. People want the <a href="../?module=notebook">Notebook</a>; coding agents want the <a href="./">MCP server</a>, which uses this page when the GPU is asked for.</p>
<pre>const r = await window.lammps.run(script, { files: { 'data.txt': text }, backend: 'auto' });
// r: { ok, error, engine, thermo: [{ step, temp, ... }], log, files: { name: text } }</pre>
<p id="state" role="status">Starting…</p>
<script type="module">
const WORKER = new URL('../assets/${worker}', import.meta.url);
const state = document.getElementById('state');

// cross-origin isolation, as src/coi.ts: the service worker, then one reload
const isolate = async () => {
  const flag = 'coi-reload-attempted';
  if (crossOriginIsolated) { try { sessionStorage.removeItem(flag); } catch {} return; }
  if (!isSecureContext || !('serviceWorker' in navigator)) return;
  try {
    if (sessionStorage.getItem(flag) === '1') return;
    await navigator.serviceWorker.register(new URL('../coi-sw.js', import.meta.url), { scope: new URL('../', import.meta.url).pathname });
    await navigator.serviceWorker.ready;
    sessionStorage.setItem(flag, '1');
    location.reload();
    await new Promise(() => {});
  } catch {}
};

let worker = null;
/** Starts an engine; every message it sends goes to receive. */
const open = (receive) => {
  worker?.terminate();
  worker = new Worker(WORKER, { type: 'module' });
  worker.onmessage = (e) => { if (e.data.event?.kind !== 'frame') receive(e.data); };
  worker.onerror = (e) => receive({ type: 'finished', id: 1, ok: false, cancelled: false, reason: e.message });
};
const post = (message) => worker.postMessage(message);

const run = (script, { files = {}, backend = 'auto', threads = 0, partitions = 1, onThermo } = {}) => new Promise((done) => {
  const out = { ok: false, error: null, engine: '', thermo: [], log: '', files: {} };
  open((m) => {
    if (m.type === 'ready') {
      out.engine = m.backend;
      for (const [name, text] of Object.entries(files)) post({ type: 'file', name, text });
      post({ type: 'exec', id: 1, text: script, firstLine: 1 });
    } else if (m.type === 'file') {
      const old = out.files[m.name] ?? '';
      out.files[m.name] = m.at === undefined ? (m.append ? old : '') + m.text : old.slice(0, m.at) + m.text + old.slice(m.at + m.text.length);
    } else if (m.type === 'event') {
      const e = m.event;
      if (e.kind === 'thermo') { out.thermo.push(e.row); onThermo?.(e.row); }
      else if (e.kind === 'log') out.log += e.text + '\\n';
      else if (e.kind === 'error') out.error = e.message;
    } else if (m.type === 'finished') {
      out.ok = m.ok;
      if (!m.ok) out.error ??= m.reason ?? (m.cancelled ? 'stopped' : 'the engine stopped without a message');
      worker.terminate();
      worker = null;
      done(out);
    }
  });
  post({ type: 'reset', backend, threads, frameEvery: 0, partitions });
});

await isolate();
window.lammps = { ready: true, open, post, run, stop: () => post({ type: 'cancel' }) };
state.textContent = 'Ready.' + (crossOriginIsolated ? '' : ' (Without shared-memory threads: this page is not cross-origin isolated.)');
</script>
</body>
</html>
`;

/** The modules a worker of the engine can load: those named by a relative path in it, and in them, from the first ones on. */
export const engineModules = (first: string[], read: (name: string) => string): Record<string, string> => {
  const files: Record<string, string> = {};
  const todo = [...first];
  while (todo.length) {
    const name = todo.pop()!;
    if (Object.hasOwn(files, name)) continue;
    const text = read(name);
    files[name] = text;
    for (const m of text.matchAll(/["'`](?:\.\/|[^"'`\s]*\/assets\/)([A-Za-z0-9_.-]+\.js)["'`]/g)) todo.push(m[1]);
  }
  return files;
};
