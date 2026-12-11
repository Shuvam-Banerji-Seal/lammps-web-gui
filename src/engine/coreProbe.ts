/**
 * Measures how many cores the engine can really run on, for browsers that report fewer than they have.
 *
 * navigator.hardwareConcurrency is a hint, and privacy settings lower it on purpose: Brave reports a
 * random number at or below the true count, Firefox with resistFingerprinting reports a fixed small
 * number, and Safari caps it. Taking it as a ceiling left such a browser on one or two threads on a
 * machine with many more cores. This probe runs n plain Web Workers at once, each spinning on integer
 * arithmetic for a short window, and compares their rate with one worker alone: n workers that each
 * keep most of the single rate are running on n cores. It runs once per engine, only when the browser
 * reports fewer than PROBE_UPTO cores (Auto uses at most 8 threads), and takes about a second.
 */

/** Probed only below this many reported cores, and never measured above it. */
export const PROBE_UPTO = 8;
/** A worker running alongside the others must keep this share of the single-worker rate. */
export const PROBE_EFFICIENCY = 0.8;
const SPIN_MS = 120;

/** The counts tried above the reported one. */
export const probeCounts = (reported: number): number[] =>
  [3, 4, 6, 8].filter((n) => n > reported && n <= PROBE_UPTO);

/**
 * The cores the rates show: the largest n tried, in order, whose workers each kept PROBE_EFFICIENCY of
 * the single rate (stopping at the first that did not), or `reported` when none did.
 * rates.get(n) holds the n per-worker rates of the run with n workers.
 */
export const coresFromRates = (reported: number, single: number, rates: Map<number, number[]>): number => {
  let best = reported;
  if (!(single > 0)) return best;
  for (const n of probeCounts(reported)) {
    const r = rates.get(n);
    if (!r || r.length < n) break;
    let sum = 0, low = Infinity;
    for (const v of r) { sum += v; if (v < low) low = v; }
    // the mean shows sharing; the slowest worker shows a core that is not really there
    // (n workers on fewer cores keep at most (cores)/n of it: 6 on 4 keep 0.67, 8 on 6 keep 0.75)
    if (sum / n < PROBE_EFFICIENCY * single || low < 0.75 * PROBE_EFFICIENCY * single) break;
    best = n;
  }
  return best;
};

/** The spin worker: answers the first message (it has started), then on 'go' spins SPIN_MS ms and posts its rate. */
const SPIN_SRC = `let s=0;onmessage=()=>{if(!s++){postMessage(0);return}let x=1,c=0;const t0=performance.now(),end=t0+${SPIN_MS};let t=t0;`
  + `while(t<end){for(let i=0;i<2e4;i++)x=Math.imul(x,1664525)+1013904223|0;c++;t=performance.now()}`
  + `postMessage([c/(t-t0),x])}`;

type SpinWorker = { postMessage(m: unknown): void; terminate(): void; onmessage: ((e: { data: [number, number] | 0 }) => void) | null; onerror: unknown };

/** One round: n workers spin at the same time; their rates, or null when a worker failed or timed out. */
const round = (url: string, n: number): Promise<number[] | null> => new Promise((resolve) => {
  const ws: SpinWorker[] = [];
  const rates: number[] = [];
  let started = 0;
  const done = (v: number[] | null): void => { clearTimeout(timer); for (const w of ws) w.terminate(); resolve(v); };
  const timer = setTimeout(() => done(null), 4000);
  try {
    for (let i = 0; i < n; i++) {
      const w = new Worker(url) as unknown as SpinWorker;
      w.onmessage = (e) => {
        // every worker has started: all spin together (a worker still starting would leave a core free)
        if (!Array.isArray(e.data)) { if (++started === n) for (const v of ws) v.postMessage(1); return; }
        rates.push(e.data[0]);
        if (rates.length === n) done(rates);
      };
      w.onerror = () => done(null);
      ws.push(w);
    }
    for (const w of ws) w.postMessage(0);
  } catch { done(null); }
});

/**
 * Cores this engine can use, measured, or null when not probed (enough reported cores, no Web Workers
 * or no Blob URLs) or when the probe failed. Never below `reported`.
 */
export const measureCores = async (reported: number): Promise<number | null> => {
  if (reported >= PROBE_UPTO || typeof Worker === 'undefined' || typeof Blob === 'undefined'
    || typeof URL === 'undefined' || typeof URL.createObjectURL !== 'function') return null;
  let url = '';
  try {
    url = URL.createObjectURL(new Blob([SPIN_SRC], { type: 'text/javascript' }));
    // the larger of two single rounds, so that a cold first worker does not make the others look fast
    const a = await round(url, 1), b = a && await round(url, 1);
    if (!a || !b) return null;
    const single = Math.max(a[0], b[0]);
    const rates = new Map<number, number[]>();
    let best = reported;
    for (const n of probeCounts(reported)) {
      const r = await round(url, n);
      if (!r) break;
      rates.set(n, r);
      const next = coresFromRates(reported, single, rates);
      if (next < n) break;
      best = next;
    }
    return best;
  } catch {
    return null;
  } finally {
    if (url) URL.revokeObjectURL(url);
  }
};
