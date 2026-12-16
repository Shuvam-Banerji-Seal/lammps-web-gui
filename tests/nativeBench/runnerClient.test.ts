import { describe, expect, it } from 'vitest';
import { loopbackEndpoint, pairingFromHash, RunnerClient, RunnerError, validToken, RUNNER_PROTOCOL } from '../../src/nativeBench/runnerClient';

const TOKEN = 'abcdefghijklmnop_QRSTUV-123';

describe('pairing', () => {
  it('accepts only http loopback addresses with no path or credentials', () => {
    expect(loopbackEndpoint('http://127.0.0.1:8787')).toBe('http://127.0.0.1:8787');
    expect(loopbackEndpoint(' http://localhost:9000/ ')).toBe('http://localhost:9000');
    expect(loopbackEndpoint('http://[::1]:8787')).toBe('http://[::1]:8787');
    expect(loopbackEndpoint('https://127.0.0.1:8787')).toBeNull();
    expect(loopbackEndpoint('http://192.168.1.4:8787')).toBeNull();
    expect(loopbackEndpoint('http://127.0.0.1.evil.example:8787')).toBeNull();
    expect(loopbackEndpoint('http://user:pw@127.0.0.1:8787')).toBeNull();
    expect(loopbackEndpoint('http://127.0.0.1:8787/v1/run')).toBeNull();
    expect(loopbackEndpoint('http://127.0.0.1:8787/?x=1')).toBeNull();
    expect(loopbackEndpoint('not a url')).toBeNull();
  });

  it('checks the token shape', () => {
    expect(validToken(TOKEN)).toBe(true);
    expect(validToken('short')).toBe(false);
    expect(validToken('has space in it 1234567')).toBe(false);
    expect(validToken('x'.repeat(129))).toBe(false);
  });

  it('reads the pairing link fragment', () => {
    const hash = `#bench=${encodeURIComponent('http://127.0.0.1:8787')}&token=${TOKEN}`;
    expect(pairingFromHash(hash)).toEqual({ endpoint: 'http://127.0.0.1:8787', token: TOKEN });
    expect(pairingFromHash('#notebook')).toBeNull();
    expect(pairingFromHash(`#bench=${encodeURIComponent('http://example.com:8787')}&token=${TOKEN}`)).toBeNull();
    expect(pairingFromHash(`#bench=${encodeURIComponent('http://127.0.0.1:8787')}&token=bad`)).toBeNull();
  });
});

const fakeFetch = (status: number, body: unknown, seen: { url?: string; init?: RequestInit }[] = []): typeof fetch =>
  (async (url: string | URL | Request, init?: RequestInit) => {
    seen.push({ url: String(url), init });
    return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
  }) as typeof fetch;

describe('RunnerClient', () => {
  const pairing = { endpoint: 'http://127.0.0.1:8787', token: TOKEN };

  it('sends the token as a bearer header, never as a cookie, and checks the protocol', async () => {
    const seen: { url?: string; init?: RequestInit }[] = [];
    const info = { runner: 'lammps-bench', version: '1.0.0', protocol: RUNNER_PROTOCOL, suiteHash: 'x', builds: [] };
    const c = new RunnerClient(pairing, fakeFetch(200, info, seen));
    await expect(c.info()).resolves.toMatchObject({ runner: 'lammps-bench' });
    expect(seen[0].url).toBe('http://127.0.0.1:8787/v1/info');
    expect((seen[0].init?.headers as Record<string, string>).Authorization).toBe(`Bearer ${TOKEN}`);
    expect(seen[0].init?.credentials).toBe('omit');
    await expect(new RunnerClient(pairing, fakeFetch(200, { ...info, protocol: 99 })).info()).rejects.toThrow(/protocol 99/);
    await expect(new RunnerClient(pairing, fakeFetch(200, { ...info, runner: 'other' })).info()).rejects.toThrow(/not a lammps-bench/);
  });

  it('posts only the case, build and variant ids', async () => {
    const seen: { url?: string; init?: RequestInit }[] = [];
    await new RunnerClient(pairing, fakeFetch(200, { ok: true }, seen)).run('pair/morse', 'mpi', 'mpi4');
    expect(seen[0].url).toBe('http://127.0.0.1:8787/v1/run');
    expect(JSON.parse(String(seen[0].init?.body))).toEqual({ caseId: 'pair/morse', buildId: 'mpi', variantId: 'mpi4' });
  });

  it('turns a 409 into a skip with its reason and a 401 into a pairing message', async () => {
    const skip = await new RunnerClient(pairing, fakeFetch(409, { error: 'skipped', skip: 'needs GPU' })).run('a', 'b', 'gpu').catch((e) => e);
    expect(skip).toBeInstanceOf(RunnerError);
    expect(skip.status).toBe(409);
    expect(skip.skip).toBe('needs GPU');
    await expect(new RunnerClient(pairing, fakeFetch(401, { error: 'no' })).info()).rejects.toThrow(/pairing token/);
  });

  it('explains when the runner cannot be reached', async () => {
    const down = (async () => { throw new TypeError('Failed to fetch'); }) as typeof fetch;
    await expect(new RunnerClient(pairing, down).info()).rejects.toThrow(/did not answer/);
  });
});
