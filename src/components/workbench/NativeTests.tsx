import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Download, Play, PlugZap, Square, Unplug, Upload, TriangleAlert, ChevronDown, ChevronRight, LoaderCircle } from 'lucide-react';
import { getThemeTokens, type Theme } from '../../theme';
import { parseHelp, describeAccelerators } from '../../../native-bench/lib/help.mjs';
import { VARIANTS, planCell, variantById, type BenchCase } from '../../../native-bench/lib/suite.mjs';
import { EngineClient } from '../../engine/client';
import { loadSuite, suiteFiles, type SuiteData } from '../../nativeBench/suiteData';
import { RunnerClient, RunnerError, loopbackEndpoint, pairingFromHash, validToken, type Pairing, type RunnerInfo } from '../../nativeBench/runnerClient';
import { runOnWeb, type BenchEngine, type WebRun } from '../../nativeBench/webRunner';
import { buildMatrix, cellKey, cellProblems, matrixCsv, matrixMarkdown, type Cell, type ResultsFile } from '../../nativeBench/report';
import type { Check, Comparison } from '../../nativeBench/compare';

/**
 * Native Tests: runs the suite in native-bench/cases on the user's own LAMMPS builds (through the companion runner,
 * or from a results file it wrote) and on the web engine, and shows where they agree, case by case and variant by
 * variant. See native-bench/README.md.
 */

const PAIRING_KEY = 'm3d.nativeBench.pairing';

const saveText = (name: string, text: string, type: string): void => {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};

/** The notebook engine in its own worker, fp64 on the CPU, with every partition's output kept. */
const engineFor = (client: EngineClient): BenchEngine => ({
  async reset(partitions) { await client.reset('cpu', 0, 1, false, partitions, partitions > 1); },
  addFile: (n, t) => client.addFile(n, t),
  removeFile: (n) => client.removeFile(n),
  exec: (text, onEvent, onFile) => client.exec(text, 1, { onEvent, onFile }),
});

const STATUS_CLASS: Record<Cell['status'], string> = {
  pass: 'bg-emerald-600/80 text-white',
  fail: 'bg-red-600/85 text-white',
  error: 'bg-amber-500/90 text-black',
  skip: 'bg-transparent opacity-40',
  pending: 'bg-transparent opacity-70',
};
const STATUS_SYMBOL: Record<Cell['status'], string> = { pass: '✓', fail: '✗', error: '!', skip: '–', pending: '·' };
const STATUS_WORD: Record<Cell['status'], string> = { pass: 'agrees', fail: 'differs', error: 'run failed', skip: 'skipped', pending: 'not run yet' };

const emptyResults = (info: RunnerInfo | null): ResultsFile => ({
  format: 'lammps-bench-results', protocol: 1, runner: info?.version ?? '', created: new Date().toISOString(),
  suiteHash: info?.suiteHash ?? '', builds: info?.builds ?? [], runs: [], skipped: [],
});

const NativeTests: React.FC<{ theme: Theme }> = ({ theme }) => {
  const ct = getThemeTokens(theme);
  const [suite, setSuite] = useState<SuiteData | null>(null);
  const [suiteError, setSuiteError] = useState<string | null>(null);
  const [pairing, setPairing] = useState<Pairing | null>(null);
  const [endpointText, setEndpointText] = useState('http://127.0.0.1:8787');
  const [tokenText, setTokenText] = useState('');
  const [info, setInfo] = useState<RunnerInfo | null>(null);
  const [connectError, setConnectError] = useState<string | null>(null);
  const [connecting, setConnecting] = useState(false);
  const [results, setResults] = useState<ResultsFile>(() => emptyResults(null));
  const [web, setWeb] = useState<Map<string, WebRun>>(new Map());
  const [categories, setCategories] = useState<Set<string> | null>(null);
  const [filter, setFilter] = useState('');
  const [variants, setVariants] = useState<Set<string>>(new Set(['serial', 'mpi2', 'mpi4', 'omp2', 'opt', 'gpu', 'kokkos-device']));
  const [builds, setBuilds] = useState<Set<string>>(new Set());
  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState<{ done: number; total: number; now: string } | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [helpOpen, setHelpOpen] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const engineRef = useRef<EngineClient | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    loadSuite().then(setSuite, (e) => setSuiteError(String(e instanceof Error ? e.message : e)));
    // pairing link: #bench=<endpoint>&token=<token>; read once, then removed from the address bar
    const fromLink = pairingFromHash(window.location.hash);
    if (fromLink) {
      history.replaceState(null, '', window.location.pathname + window.location.search);
      setPairing(fromLink);
    } else {
      try {
        const saved = JSON.parse(sessionStorage.getItem(PAIRING_KEY) ?? 'null') as Pairing | null;
        if (saved && loopbackEndpoint(saved.endpoint) && validToken(saved.token)) setPairing(saved);
      } catch { /* none saved */ }
    }
    return () => { abortRef.current?.abort(); engineRef.current?.dispose(); };
  }, []);

  const client = useMemo(() => (pairing ? new RunnerClient(pairing) : null), [pairing]);

  useEffect(() => {
    if (!client) return;
    let live = true;
    setConnecting(true);
    setConnectError(null);
    client.info().then((i) => {
      if (!live) return;
      setInfo(i);
      setBuilds(new Set(i.builds.filter((b) => !b.helpError).map((b) => b.id)));
      setResults((r) => (r.runs.length && r.suiteHash === i.suiteHash ? { ...r, builds: i.builds } : emptyResults(i)));
      try { sessionStorage.setItem(PAIRING_KEY, JSON.stringify(client.pairing)); } catch { /* storage off */ }
    }, (e) => {
      if (!live) return;
      setInfo(null);
      setConnectError(e instanceof Error ? e.message : String(e));
    }).finally(() => { if (live) setConnecting(false); });
    return () => { live = false; };
  }, [client]);

  const connect = () => {
    const endpoint = loopbackEndpoint(endpointText);
    const token = tokenText.trim();
    if (!endpoint) { setConnectError('The runner address must be on this computer, like http://127.0.0.1:8787.'); return; }
    if (!validToken(token)) { setConnectError('Paste the token the runner printed (letters, digits, - and _).'); return; }
    setPairing({ endpoint, token });
  };
  const disconnect = () => {
    setPairing(null);
    setInfo(null);
    try { sessionStorage.removeItem(PAIRING_KEY); } catch { /* storage off */ }
  };

  const allCategories = useMemo(() => [...new Set(suite?.cases.map((c) => c.category) ?? [])], [suite]);
  const shownCases = useMemo(() => (suite?.cases ?? []).filter((c) =>
    (!categories || categories.has(c.category)) && (!filter || `${c.id} ${c.title}`.toLowerCase().includes(filter.toLowerCase()))), [suite, categories, filter]);

  const matrix = useMemo(() => {
    if (!suite) return null;
    const ids = new Set(shownCases.map((c) => c.id));
    const inResults = new Set(results.runs.map((r) => r.caseId));
    const cases = suite.cases.filter((c) => ids.has(c.id) && (inResults.has(c.id) || web.has(c.id) || results.builds.length > 0));
    return buildMatrix(cases, results, web);
  }, [suite, shownCases, results, web]);

  const columns = useMemo(() => matrix?.columns.filter((c) => variants.has(c.variantId) || results.runs.some((r) => r.buildId === c.buildId && r.variantId === c.variantId)) ?? [], [matrix, variants, results]);

  const ensureEngine = () => {
    engineRef.current ??= new EngineClient();
    return engineFor(engineRef.current);
  };

  const runWebSide = useCallback(async (cases: BenchCase[], signal: AbortSignal, onDone: () => void) => {
    if (!suite) return;
    const engine = ensureEngine();
    const files = suiteFiles(suite);
    for (const c of cases) {
      if (signal.aborted) return;
      const r = await runOnWeb(c, engine, files);
      setWeb((m) => new Map(m).set(c.id, r));
      onDone();
    }
  }, [suite]);

  /** Live mode: every shown case on the chosen builds and variants, through the runner, and on the web engine. */
  const runLive = async () => {
    if (!suite || !client || !info) return;
    const ac = new AbortController();
    abortRef.current = ac;
    setRunning(true);
    setNotice(null);
    const chosenBuilds = info.builds.filter((b) => builds.has(b.id));
    const plans = shownCases.flatMap((c) => chosenBuilds.flatMap((b) => VARIANTS.filter((v) => variants.has(v.id)).map((v) => ({ c, b, v }))));
    let done = 0;
    const total = plans.length + shownCases.length;
    const tick = (now: string) => { done++; setProgress({ done, total, now }); };
    setProgress({ done: 0, total, now: 'starting' });
    const webSide = runWebSide(shownCases, ac.signal, () => tick('web engine'));
    try {
      for (const { c, b, v } of plans) {
        if (ac.signal.aborted) break;
        const caps = parseHelp(b.help);
        const plan = planCell(c, v, { id: b.id, path: b.path, launcher: b.launcher }, caps);
        const key = cellKey(c.id, b.id, v.id);
        // a rerun replaces the cell's earlier answer
        const drop = (r: ResultsFile) => ({ ...r, runs: r.runs.filter((x) => cellKey(x.caseId, x.buildId, x.variantId) !== key), skipped: r.skipped.filter((x) => cellKey(x.caseId, x.buildId, x.variantId) !== key) });
        const skip = (reason: string) => setResults((r) => { const d = drop(r); return { ...d, skipped: [...d.skipped, { caseId: c.id, buildId: b.id, variantId: v.id, reason }] }; });
        if (!plan.run) {
          skip(plan.reason);
          tick(`${c.id}: skipped`);
          continue;
        }
        setProgress({ done, total, now: `${c.id} on ${b.label ?? b.id} (${v.label})` });
        try {
          const run = await client.run(c.id, b.id, v.id, ac.signal);
          setResults((r) => { const d = drop(r); return { ...d, runs: [...d.runs, run] }; });
        } catch (e) {
          if (ac.signal.aborted) break;
          if (e instanceof RunnerError && e.skip) skip(e.skip);
          else {
            setNotice(e instanceof Error ? e.message : String(e));
            break;
          }
        }
        tick(`${c.id} on ${b.id} (${v.id})`);
      }
      await webSide;
    } finally {
      setRunning(false);
      setProgress(null);
      abortRef.current = null;
    }
  };

  const stop = () => {
    abortRef.current?.abort();
    void client?.cancel();
    engineRef.current?.cancel();
  };

  /** Offline mode: a results file from `lammps-bench run --out`, then the web side of its cases. */
  const loadResults = async (file: File) => {
    let parsed: ResultsFile;
    try {
      parsed = JSON.parse(await file.text()) as ResultsFile;
      if (parsed.format !== 'lammps-bench-results' || !Array.isArray(parsed.runs) || !Array.isArray(parsed.builds)) throw new Error('not a lammps-bench results file');
    } catch (e) {
      setNotice(`Could not read ${file.name}: ${e instanceof Error ? e.message : String(e)}`);
      return;
    }
    if (!suite) return;
    setResults({ ...parsed, skipped: parsed.skipped ?? [] });
    setNotice(null);
    const ids = new Set(parsed.runs.map((r) => r.caseId));
    const cases = suite.cases.filter((c) => ids.has(c.id) && !web.has(c.id));
    const ac = new AbortController();
    abortRef.current = ac;
    setRunning(true);
    let done = 0;
    setProgress({ done, total: cases.length, now: 'web engine' });
    try {
      await runWebSide(cases, ac.signal, () => { done++; setProgress({ done, total: cases.length, now: 'web engine' }); });
    } finally {
      setRunning(false);
      setProgress(null);
      abortRef.current = null;
    }
  };

  const hashMismatch = suite && ((info && info.suiteHash !== suite.hash) || (results.runs.length > 0 && results.suiteHash && results.suiteHash !== suite.hash));
  const selectedCell = selected && matrix ? matrix.cells.find((c) => cellKey(c.caseId, c.buildId, c.variantId) === selected) ?? null : null;
  const selectedCase = selectedCell ? suite?.cases.find((c) => c.id === selectedCell.caseId) ?? null : null;
  const selectedRun = selectedCell ? results.runs.find((r) => cellKey(r.caseId, r.buildId, r.variantId) === selected) ?? null : null;

  const chip = (on: boolean) => `rounded-md border px-2 py-0.5 text-xs transition-colors ${on ? ct.accentSoft : `${ct.chipIdle} ${ct.hoverSurface}`}`;
  const btn = `inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-colors disabled:opacity-50 ${ct.button}`;

  if (suiteError) return <div className={`p-6 text-sm ${ct.danger}`}>The test suite could not be loaded: {suiteError}</div>;
  if (!suite) return <div className={`p-6 text-sm ${ct.muted}`}>Loading the test suite…</div>;

  return (
    <div className="h-full overflow-auto">
      <div className="mx-auto flex max-w-[1600px] flex-col gap-4 p-3 sm:p-5">
        <section className={`rounded-xl border p-4 ${ct.card}`}>
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="min-w-0">
              <h2 className="text-base font-semibold">Native LAMMPS comparison</h2>
              <p className={`mt-1 max-w-3xl text-xs ${ct.muted}`}>
                {suite.cases.length} test inputs run on your own LAMMPS builds (serial, MPI, OpenMP, OPT, INTEL, GPU, KOKKOS) and on this
                page's engine, compared number by number. Your builds run through a small runner you start on your computer; this page
                never runs programs itself.
              </p>
            </div>
            <button type="button" className={btn} onClick={() => setHelpOpen((o) => !o)} aria-expanded={helpOpen}>
              {helpOpen ? <ChevronDown size={14} /> : <ChevronRight size={14} />} How to set it up
            </button>
          </div>
          {helpOpen && (
            <div className={`mt-3 space-y-2 text-xs ${ct.muted}`}>
              <p>1. In a checkout of the repository (Node 18 or newer, nothing to install), start the runner with your builds:</p>
              <pre className={`overflow-x-auto rounded-lg p-2 font-mono text-[11px] ${ct.input}`}>{'node native-bench/runner/lammps-bench.mjs serve \\\n  --build serial=/usr/bin/lmp \\\n  --build mpi=$HOME/lammps/build/lmp --mpi mpi="mpirun -np {np}" \\\n  --build gpu=$HOME/lammps/build-gpu/lmp --env gpu:CUDA_VISIBLE_DEVICES=0'}</pre>
              <p>2. Open the link it prints (it pairs this page with the runner), or paste its address and token below.</p>
              <p>3. Pick cases and variants and press Run. Without a browser connection, run <code className={ct.accentCode}>lammps-bench.mjs run … --out results.json</code> and load the file here.</p>
              <p>The runner listens on this computer only, needs the token it prints, and runs only the registered builds on the suite in native-bench/cases. Details and tolerances are in native-bench/README.md.</p>
            </div>
          )}
        </section>

        <section className={`rounded-xl border p-4 ${ct.card}`} aria-label="Runner connection">
          {info && pairing ? (
            <div className="space-y-2">
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <PlugZap size={14} className={ct.accentText} aria-hidden="true" />
                <span>Connected to lammps-bench {info.version} at <span className="font-mono">{pairing.endpoint}</span></span>
                <button type="button" className={btn} onClick={disconnect}><Unplug size={13} /> Disconnect</button>
              </div>
              <ul className="space-y-1">
                {info.builds.map((b) => {
                  const caps = parseHelp(b.help);
                  return (
                    <li key={b.id} className="flex flex-wrap items-baseline gap-2 text-xs">
                      <label className="flex items-center gap-1.5">
                        <input type="checkbox" checked={builds.has(b.id)} disabled={!!b.helpError}
                          onChange={(e) => setBuilds((s) => { const n = new Set(s); if (e.target.checked) n.add(b.id); else n.delete(b.id); return n; })} />
                        <span className="font-semibold">{b.label ?? b.id}</span>
                      </label>
                      {b.helpError ? <span className={ct.danger}>{b.helpError}</span> : (
                        <span className={ct.muted}>
                          LAMMPS {caps.version}{caps.update ? ` (${caps.update})` : ''} · {caps.mpi.stub ? 'no MPI' : caps.mpi.library?.split(',')[0] ?? 'MPI ?'}
                          {b.launcher ? ` via ${b.launcher}` : ''} · {caps.packages.length} packages
                          {describeAccelerators(caps).length ? ` · ${describeAccelerators(caps).join(', ')}` : ''}
                        </span>
                      )}
                    </li>
                  );
                })}
              </ul>
            </div>
          ) : (
            <div className="flex flex-wrap items-end gap-2">
              <label className="flex flex-col gap-1 text-xs">
                <span className={ct.muted}>Runner address</span>
                <input className={`w-52 rounded-lg px-2 py-1.5 font-mono text-xs ${ct.input}`} value={endpointText} onChange={(e) => setEndpointText(e.target.value)} spellCheck={false} />
              </label>
              <label className="flex flex-col gap-1 text-xs">
                <span className={ct.muted}>Token</span>
                <input className={`w-72 rounded-lg px-2 py-1.5 font-mono text-xs ${ct.input}`} value={tokenText} onChange={(e) => setTokenText(e.target.value)}
                  spellCheck={false} autoComplete="off" type="password" />
              </label>
              <button type="button" className={btn} onClick={connect} disabled={connecting}>
                {connecting ? <LoaderCircle size={13} className="animate-spin" /> : <PlugZap size={13} />} Connect
              </button>
              <span className={`text-xs ${ct.muted}`}>or</span>
              <button type="button" className={btn} onClick={() => fileInput.current?.click()} disabled={running}><Upload size={13} /> Load results file</button>
            </div>
          )}
          {connectError && <p role="alert" className={`mt-2 text-xs ${ct.danger}`}>{connectError}</p>}
          <input ref={fileInput} type="file" accept=".json,application/json" className="hidden"
            onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ''; if (f) void loadResults(f); }} />
        </section>

        {hashMismatch && (
          <p role="status" className={`flex items-center gap-2 rounded-lg border px-3 py-2 text-xs ${ct.warn}`}>
            <TriangleAlert size={14} aria-hidden="true" />
            Your runner or results file was made from another version of the test suite than this page carries. Update your checkout
            (git pull) so both run the same inputs; cases that changed may show differences that are not real.
          </p>
        )}

        <section className={`flex flex-col gap-3 rounded-xl border p-4 ${ct.card}`} aria-label="What to run">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className={`mr-1 text-xs ${ct.muted}`}>Cases</span>
            {allCategories.map((cat) => {
              const on = !categories || categories.has(cat);
              return (
                <button key={cat} type="button" aria-pressed={on} className={chip(on)} onClick={() => setCategories((s) => {
                  const n = new Set(s ?? allCategories);
                  if (n.has(cat)) n.delete(cat); else n.add(cat);
                  return n.size === allCategories.length ? null : n;
                })}>{cat} ({suite.cases.filter((c) => c.category === cat).length})</button>
              );
            })}
            <input aria-label="Filter cases" placeholder="filter…" value={filter} onChange={(e) => setFilter(e.target.value)}
              className={`ml-1 w-36 rounded-lg px-2 py-1 text-xs ${ct.input}`} />
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            <span className={`mr-1 text-xs ${ct.muted}`}>Variants</span>
            {VARIANTS.map((v) => (
              <button key={v.id} type="button" title={v.description} aria-pressed={variants.has(v.id)} className={chip(variants.has(v.id))}
                onClick={() => setVariants((s) => { const n = new Set(s); if (n.has(v.id)) n.delete(v.id); else n.add(v.id); return n; })}>{v.label}</button>
            ))}
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {running ? (
              <button type="button" className={`${btn} ${ct.danger}`} onClick={stop}><Square size={13} /> Stop</button>
            ) : (
              <button type="button" className={`${btn} ${ct.go}`} onClick={() => void runLive()} disabled={!info || builds.size === 0 || shownCases.length === 0 || variants.size === 0}
                title={info ? undefined : 'Connect to the runner first, or load a results file'}>
                <Play size={13} /> Run {shownCases.length} case{shownCases.length === 1 ? '' : 's'}
              </button>
            )}
            {info && <button type="button" className={btn} onClick={() => fileInput.current?.click()} disabled={running}><Upload size={13} /> Load results file</button>}
            {matrix && results.runs.length > 0 && (
              <>
                <button type="button" className={btn} onClick={() => saveText('lammps-bench-results.json', JSON.stringify(results), 'application/json')}><Download size={13} /> Results JSON</button>
                <button type="button" className={btn} onClick={() => saveText('lammps-bench-report.md', matrixMarkdown(matrix), 'text/markdown')}><Download size={13} /> Report (Markdown)</button>
                <button type="button" className={btn} onClick={() => saveText('lammps-bench-matrix.csv', matrixCsv(matrix), 'text/csv')}><Download size={13} /> Matrix CSV</button>
              </>
            )}
            {progress && (
              <span className={`flex items-center gap-2 text-xs ${ct.muted}`} role="status">
                <progress max={progress.total} value={progress.done} className="h-2 w-32" />
                {progress.done}/{progress.total} · {progress.now}
              </span>
            )}
          </div>
          {notice && <p role="alert" className={`text-xs ${ct.danger}`}>{notice}</p>}
        </section>

        {matrix && matrix.cells.length > 0 && (
          <section className={`rounded-xl border ${ct.card}`} aria-label="Results">
            <div className={`flex flex-wrap gap-3 border-b px-4 py-2 text-xs ${ct.divider}`}>
              <span><strong>{matrix.counts.pass}</strong> agree</span>
              <span className={matrix.counts.fail ? 'text-red-500' : ''}><strong>{matrix.counts.fail}</strong> differ</span>
              <span className={matrix.counts.error ? 'text-amber-500' : ''}><strong>{matrix.counts.error}</strong> failed to run</span>
              <span className={ct.muted}>{matrix.counts.skip} skipped · {matrix.counts.pending} not run</span>
            </div>
            <div className="overflow-auto">
              <table className="border-collapse text-xs">
                <thead>
                  <tr>
                    <th className={`sticky left-0 z-10 px-2 py-1 text-left font-medium ${ct.card}`}>case</th>
                    {columns.map((col) => (
                      <th key={`${col.buildId}|${col.variantId}`} className="px-1 py-1 font-medium" title={col.label}>
                        <div className="max-w-[5.5rem] truncate">{matrix.builds.length > 1 ? `${col.buildId} ` : ''}{variantById(col.variantId)?.label}</div>
                      </th>
                    ))}
                    <th className="px-2 py-1 text-left font-medium">web</th>
                  </tr>
                </thead>
                <tbody>
                  {matrix.caseIds.map((id) => {
                    const w = web.get(id);
                    return (
                      <tr key={id} className={ct.hoverSurface}>
                        <td className={`sticky left-0 z-10 whitespace-nowrap px-2 py-0.5 font-mono ${ct.card}`} title={suite.cases.find((c) => c.id === id)?.title}>{id}</td>
                        {columns.map((col) => {
                          const key = cellKey(id, col.buildId, col.variantId);
                          const cell = matrix.cells.find((x) => x.caseId === id && x.buildId === col.buildId && x.variantId === col.variantId);
                          const status = cell?.status ?? 'skip';
                          return (
                            <td key={key} className="px-0.5 py-0.5 text-center">
                              <button type="button" onClick={() => setSelected(key)} aria-label={`${id}, ${col.label}: ${STATUS_WORD[status]}`}
                                title={cell?.reason ?? cell?.vsWeb?.summary ?? STATUS_WORD[status]}
                                className={`h-5 w-8 rounded ${STATUS_CLASS[status]} ${selected === key ? 'ring-2 ring-offset-1' : ''}`}>{STATUS_SYMBOL[status]}</button>
                            </td>
                          );
                        })}
                        <td className={`whitespace-nowrap px-2 py-0.5 ${w?.error ? 'text-amber-500' : ct.muted}`}>{w ? (w.error ? `error: ${w.error}` : `${w.seconds.toFixed(1)} s`) : ''}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {selectedCell && selectedCase && (
          <section className={`space-y-3 rounded-xl border p-4 text-xs ${ct.card}`} aria-label="Cell detail">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h3 className="text-sm font-semibold">{selectedCase.id} · {selectedCell.buildId} · {variantById(selectedCell.variantId)?.label}</h3>
              <span className={ct.muted}>{STATUS_WORD[selectedCell.status]}{selectedCell.profile ? ` · tolerance: ${selectedCell.profile}` : ''}{selectedCell.seconds !== undefined ? ` · ${selectedCell.seconds.toFixed(1)} s native` : ''}</span>
            </div>
            <p className={ct.muted}>{selectedCase.title}</p>
            {selectedCell.reason && <p>Skipped: {selectedCell.reason}</p>}
            {selectedCell.argv && <pre className={`overflow-x-auto rounded-lg p-2 font-mono ${ct.input}`}>{selectedCell.argv.join(' ')}</pre>}
            {cellProblems(selectedCell).length > 0 && (
              <ul className="list-disc space-y-0.5 pl-5 text-red-500">{cellProblems(selectedCell).map((p, i) => <li key={i}>{p}</li>)}</ul>
            )}
            <ComparisonView title="Native against the web engine" cmp={selectedCell.vsWeb} ct={ct} />
            <ComparisonView title="Against the same build run serially" cmp={selectedCell.vsSerial} ct={ct} />
            <ComparisonView title={`Bitwise against ${selectedCase.bitwiseWith ?? 'its twin case'}`} cmp={selectedCell.vsTwin} ct={ct} />
            {selectedCell.expectations && <CheckRow check={selectedCell.expectations} ct={ct} />}
            {selectedRun?.stderr && <details><summary className="cursor-pointer">stderr</summary><pre className={`max-h-48 overflow-auto rounded-lg p-2 font-mono ${ct.input}`}>{selectedRun.stderr.slice(0, 20000)}</pre></details>}
            <details>
              <summary className="cursor-pointer">Case input</summary>
              <pre className={`max-h-80 overflow-auto rounded-lg p-2 font-mono ${ct.input}`}>{selectedCase.text}</pre>
            </details>
          </section>
        )}
      </div>
    </div>
  );
};

const CheckRow: React.FC<{ check: Check; ct: ReturnType<typeof getThemeTokens> }> = ({ check, ct }) => (
  <div className="space-y-1">
    <div className="flex gap-2">
      <span className={check.ok ? 'text-emerald-500' : 'text-red-500'}>{check.ok ? '✓' : '✗'}</span>
      <span className="font-medium">{check.name}</span>
      <span className={ct.muted}>{check.detail}</span>
    </div>
    {check.diffs && check.diffs.length > 0 && (
      <table className="ml-5 border-collapse font-mono text-[11px]">
        <thead><tr className={ct.muted}><th className="pr-3 text-left font-normal">where</th><th className="pr-3 text-right font-normal">reference</th><th className="pr-3 text-right font-normal">this run</th><th className="text-right font-normal">rel. diff</th></tr></thead>
        <tbody>
          {check.diffs.map((d, i) => (
            <tr key={i}>
              <td className="pr-3">{d.where}</td>
              <td className="pr-3 text-right">{String(d.reference)}</td>
              <td className="pr-3 text-right">{String(d.other)}</td>
              <td className="text-right">{Number.isFinite(d.rel) ? d.rel.toExponential(2) : '∞'}</td>
            </tr>
          ))}
        </tbody>
      </table>
    )}
  </div>
);

const ComparisonView: React.FC<{ title: string; cmp: Comparison | null; ct: ReturnType<typeof getThemeTokens> }> = ({ title, cmp, ct }) => {
  if (!cmp) return null;
  return (
    <div className="space-y-1.5">
      <h4 className="font-semibold">{title} <span className={`font-normal ${ct.muted}`}>({cmp.profile})</span></h4>
      {cmp.checks.map((ch, i) => <CheckRow key={i} check={ch} ct={ct} />)}
    </div>
  );
};

export default NativeTests;
