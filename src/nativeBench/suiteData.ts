/**
 * The Native Test suite in the page: dist/native-bench/suite.json (vite.config.ts nativeBenchSuite, the same texts
 * the runner reads from native-bench/cases), parsed into cases, and the files a case reads on the web side.
 */
import { parseCase, type BenchCase } from '../../native-bench/lib/suite.mjs';
import { potentialUrl } from '../lammps/potentialIndex';
import type { CaseFiles } from './webRunner';

export interface SuiteData {
  hash: string;
  cases: BenchCase[];
  /** other files of the case directories, by "<category>/<name>" */
  files: Record<string, string>;
}

interface SuiteJson { format: string; hash: string; cases: { id: string; text: string }[]; files: Record<string, string> }

export const parseSuiteJson = (j: SuiteJson): SuiteData => {
  if (j.format !== 'lammps-bench-suite') throw new Error('suite.json is not a lammps-bench suite');
  return { hash: j.hash, cases: j.cases.map((c) => parseCase(c.id, c.text)), files: j.files };
};

export const loadSuite = async (base = import.meta.env.BASE_URL): Promise<SuiteData> => {
  const res = await fetch(`${base}native-bench/suite.json`, { cache: 'no-cache' });
  if (!res.ok) throw new Error(`could not load the test suite (HTTP ${res.status})`);
  return parseSuiteJson(await res.json() as SuiteJson);
};

/** Case inputs from the suite, potential files from the app's potential library. */
export const suiteFiles = (suite: SuiteData): CaseFiles => ({
  input: async (caseId, name) => {
    const key = `${caseId.slice(0, caseId.lastIndexOf('/'))}/${name}`;
    const text = suite.files[key];
    if (text === undefined) throw new Error(`the suite has no file ${key}`);
    return text;
  },
  potential: async (name) => {
    const res = await fetch(potentialUrl(name));
    if (!res.ok) throw new Error(`could not load potential file ${name} (HTTP ${res.status})`);
    return res.text();
  },
});
