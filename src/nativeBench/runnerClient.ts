/**
 * The page's side of the companion runner (native-bench/runner/lammps-bench.mjs): pairing details from the link the
 * runner prints, and the few HTTP calls it answers. The runner only listens on this computer's loopback address, so
 * the page accepts only a loopback endpoint: a pairing link can never point the page at another machine.
 */
import type { NativeRunResult } from './compare';
import type { ResultsBuild } from './report';

export const RUNNER_PROTOCOL = 1;

export interface Pairing { endpoint: string; token: string }

export interface RunnerInfo {
  runner: string; version: string; protocol: number; suiteHash: string; allowCustom: boolean;
  cases: string[]; variants: string[]; builds: ResultsBuild[];
}

/** "http://127.0.0.1:8787" style addresses only (also localhost and [::1]); null for anything else. */
export const loopbackEndpoint = (raw: string): string | null => {
  let u: URL;
  try { u = new URL(raw.trim()); } catch { return null; }
  if (u.protocol !== 'http:') return null;
  if (!['127.0.0.1', 'localhost', '[::1]'].includes(u.hostname)) return null;
  if (u.username || u.password || (u.pathname !== '/' && u.pathname !== '') || u.search || u.hash) return null;
  return `http://${u.host}`;
};

/** A pairing token as the runner makes them (24 random bytes, base64url). */
export const validToken = (t: string): boolean => /^[A-Za-z0-9_-]{16,128}$/.test(t);

/**
 * Reads "#bench=<endpoint>&token=<token>" (the link the runner prints). The fragment never reaches a server, and the
 * caller removes it from the address bar once read.
 */
export const pairingFromHash = (hash: string): Pairing | null => {
  const h = hash.replace(/^#/, '');
  if (!/(^|&)bench=/.test(h)) return null;
  const p = new URLSearchParams(h);
  const endpoint = loopbackEndpoint(p.get('bench') ?? '');
  const token = p.get('token') ?? '';
  if (!endpoint || !validToken(token)) return null;
  return { endpoint, token };
};

export class RunnerError extends Error {
  constructor(message: string, readonly status: number, readonly skip?: string) { super(message); }
}

export class RunnerClient {
  constructor(readonly pairing: Pairing, private readonly fetchImpl: typeof fetch = (...a) => fetch(...a)) {}

  private async call<T>(method: 'GET' | 'POST', path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
    let res: Response;
    try {
      res = await this.fetchImpl(`${this.pairing.endpoint}${path}`, {
        method, signal, cache: 'no-store', credentials: 'omit',
        headers: { Authorization: `Bearer ${this.pairing.token}`, ...(body === undefined ? {} : { 'Content-Type': 'application/json' }) },
        body: body === undefined ? undefined : JSON.stringify(body),
      });
    } catch (e) {
      if ((e as Error).name === 'AbortError') throw e;
      throw new RunnerError('The runner did not answer. Is it running, and did the browser allow this page to reach your computer?', 0);
    }
    let json: unknown = null;
    try { json = await res.json(); } catch { /* not JSON */ }
    if (!res.ok) {
      const j = json as { error?: string; skip?: string } | null;
      const msg = res.status === 401 ? 'The runner refused the pairing token. Restart it and use the new link.' : j?.error ?? `HTTP ${res.status}`;
      throw new RunnerError(msg, res.status, j?.skip);
    }
    return json as T;
  }

  async info(): Promise<RunnerInfo> {
    const info = await this.call<RunnerInfo>('GET', '/v1/info');
    if (info.runner !== 'lammps-bench') throw new RunnerError('That address is not a lammps-bench runner.', 0);
    if (info.protocol !== RUNNER_PROTOCOL) throw new RunnerError(`The runner speaks protocol ${info.protocol}; this page speaks ${RUNNER_PROTOCOL}. Update the repository checkout or the page.`, 0);
    return info;
  }

  /** One suite case on one build in one variant. A 409 answer is a skip (RunnerError.skip holds the reason). */
  run(caseId: string, buildId: string, variantId: string, signal?: AbortSignal): Promise<NativeRunResult> {
    return this.call<NativeRunResult>('POST', '/v1/run', { caseId, buildId, variantId }, signal);
  }

  async cancel(): Promise<void> {
    await this.call('POST', '/v1/cancel').catch(() => undefined);
  }
}
