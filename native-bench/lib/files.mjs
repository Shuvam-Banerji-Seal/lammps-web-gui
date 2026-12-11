// @ts-check
/**
 * The suite on disk (Node only): every case file native-bench/cases/<category>/<name>.in with the input files next
 * to it, and the suite's fingerprint. The runner reads the suite from here, and the web build ships the same texts
 * as one JSON asset (vite.config.ts nativeBenchSuite), so the page and the runner can tell whether they carry the
 * same suite.
 */
import { createHash } from 'node:crypto';
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';

/**
 * @param {string} dir the cases directory
 * @returns {{ cases: { id: string; dir: string; text: string }[]; files: Record<string, string> }}
 *   files: every other file of a category directory, by "<category>/<name>"
 */
export const readSuiteDir = (dir) => {
  /** @type {{ id: string; dir: string; text: string }[]} */
  const cases = [];
  /** @type {Record<string, string>} */
  const files = {};
  for (const cat of readdirSync(dir).sort()) {
    const cdir = join(dir, cat);
    if (!statSync(cdir).isDirectory()) continue;
    for (const f of readdirSync(cdir).sort()) {
      if (f.startsWith('.') || !statSync(join(cdir, f)).isFile()) continue;
      const text = readFileSync(join(cdir, f), 'utf8');
      if (f.endsWith('.in')) cases.push({ id: `${cat}/${f.slice(0, -3)}`, dir: cdir, text });
      else files[`${cat}/${f}`] = text;
    }
  }
  return { cases, files };
};

/**
 * The suite's fingerprint: SHA-256 over "<id>\n<text>\n" of every case in id order (the input files a case reads are
 * not part of it). The web page checks it against the runner's and a results file's.
 * @param {{ id: string; text: string }[]} cases
 */
export const suiteHash = (cases) => {
  const h = createHash('sha256');
  for (const c of [...cases].sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0))) h.update(`${c.id}\n${c.text}\n`);
  return h.digest('hex');
};

/**
 * The suite as the web page loads it (dist/native-bench/suite.json).
 * @param {string} dir
 */
export const suiteJson = (dir) => {
  const { cases, files } = readSuiteDir(dir);
  return { format: 'lammps-bench-suite', hash: suiteHash(cases), cases: cases.map(({ id, text }) => ({ id, text })), files };
};
