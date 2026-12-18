// @ts-check
/**
 * Reading native LAMMPS output: thermo tables of a log (or of the screen output), multi-frame text dumps and the
 * checks a case states about the output (bench-expect). Native LAMMPS is a black box here: only what it prints
 * and writes is read.
 */

const NUM = /^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$|^[-+]?(?:nan|inf(?:inity)?)$/i;

/**
 * @typedef {Record<string, number>} ThermoRow
 * @typedef {{ step: number; box: number[][]; columns: string[]; atoms: Record<string, number>[] }} DumpFrame
 */

/** Lines LAMMPS prints between thermo rows of one run (they do not end the table). */
const INTERLEAVED = [
  /^WARNING/,
  /^For more information see/,
  /^Removed\/inserted \d+\/\d+ bond particles\.$/,
  // fix colvars when it writes its trajectory and state files (measured with native LAMMPS b332f28: the case
  // fix/colvars prints these two lines between its thermo rows at every output step of the colvars module)
  /^Synchronizing \(emptying the buffer of\) trajectory file "[^"]*"\.$/,
  /^Saving collective variables state to "[^"]*"\.$/,
];

/**
 * Thermo rows of every run in a log or screen text whose column count matches the case's thermo keywords. A table
 * starts at a header line whose first word is Step (or Elapsed/Time for thermo_style keywords that start with those)
 * and ends at the first line that is not a row of numbers ("Loop time of ..."). Columns are named by the
 * keywords, as the repo's oracle runner does (scripts/oracle/run-oracle.mjs).
 * @param {string} text
 * @param {string[]} keywords
 * @returns {ThermoRow[]}
 */
export const parseThermo = (text, keywords) => {
  /** @type {ThermoRow[]} */
  const rows = [];
  const lines = text.replace(/\r\n?/g, '\n').split('\n');
  for (let i = 0; i < lines.length; i++) {
    if (!/^\s*(Step|Elapsed|Time|Elaplong|Dt|CPU)\b/.test(lines[i])) continue;
    const head = lines[i].trim().split(/\s+/);
    if (head.length !== keywords.length) continue;
    // a header line is words, not numbers
    if (head.some((h) => NUM.test(h))) continue;
    let j = i + 1;
    for (; j < lines.length; j++) {
      const t = lines[j].trim();
      if (INTERLEAVED.some((re) => re.test(t))) continue;
      const w = t.split(/\s+/);
      if (w.length !== keywords.length || !w.every((x) => NUM.test(x))) break;
      /** @type {ThermoRow} */
      const row = {};
      keywords.forEach((k, c) => { row[k] = Number(w[c].replace(/^([-+]?)inf(inity)?$/i, '$1Infinity')); });
      rows.push(row);
    }
    i = j - 1;
  }
  return rows;
};

/**
 * Every frame of a text dump (atom styles custom/atom): its step, box bounds, column names and atoms.
 * @param {string} text
 * @returns {DumpFrame[]}
 */
export const parseDump = (text) => {
  /** @type {DumpFrame[]} */
  const frames = [];
  const lines = text.replace(/\r\n?/g, '\n').split('\n');
  let i = 0;
  while (i < lines.length) {
    if (!lines[i].startsWith('ITEM: TIMESTEP')) { i++; continue; }
    const step = Number(lines[i + 1]);
    let n = 0;
    /** @type {number[][]} */
    const box = [];
    /** @type {string[]} */
    let columns = [];
    let k = i + 2;
    for (; k < lines.length; k++) {
      const l = lines[k];
      if (l.startsWith('ITEM: NUMBER OF ATOMS')) { n = Number(lines[k + 1]); k++; continue; }
      if (l.startsWith('ITEM: BOX BOUNDS')) {
        for (let d = 1; d <= 3; d++) box.push(lines[k + d].trim().split(/\s+/).map(Number));
        k += 3;
        continue;
      }
      if (l.startsWith('ITEM: ATOMS')) { columns = l.trim().split(/\s+/).slice(2); break; }
    }
    /** @type {Record<string, number>[]} */
    const atoms = [];
    let a = k + 1;
    for (; a < lines.length && atoms.length < n; a++) {
      const w = lines[a].trim().split(/\s+/);
      if (w.length !== columns.length) break;
      /** @type {Record<string, number>} */
      const atom = {};
      columns.forEach((c, ci) => { atom[c] = Number(w[ci]); });
      atoms.push(atom);
    }
    frames.push({ step, box, columns, atoms });
    i = a;
  }
  return frames;
};

/** Error lines LAMMPS prints when an input fails ("ERROR: ..." or "ERROR on proc N: ..."). */
export const firstError = (/** @type {string} */ text) => {
  const m = /^ERROR(?: on proc \d+)?:\s*(.*)$/m.exec(text);
  return m ? m[1].trim() : null;
};

/** Warning lines of the output (deduplicated, in order). */
export const warnings = (/** @type {string} */ text) => [...new Set([...text.matchAll(/^WARNING:\s*(.*)$/gm)].map((m) => m[1].trim()))];

/**
 * @typedef {{ log: string | null; screen: string; files: Record<string, string> }} NativeOutput
 * @typedef {{ expectation: string; ok: boolean; detail: string }} ExpectResult
 */

/**
 * The case's bench-expect checks against what the native run printed and wrote.
 * @param {import('./suite.mjs').Expectation[]} expects
 * @param {NativeOutput} out
 * @param {string[]} presentFiles names of every file the run left in its directory
 * @returns {ExpectResult[]}
 */
export const checkExpectations = (expects, out, presentFiles) => expects.map((e) => {
  const label = `${e.stream} ${e.op}${e.text ? ` "${e.text}"` : ''}`;
  if (e.op === 'exists' || e.op === 'missing') {
    const name = e.stream.startsWith('file:') ? e.stream.slice(5) : e.stream;
    const present = presentFiles.includes(name);
    const ok = e.op === 'exists' ? present : !present;
    return { expectation: label, ok, detail: present ? `${name} was written` : `${name} was not written` };
  }
  const text = e.stream === 'log' ? out.log : e.stream === 'screen' ? out.screen : out.files[e.stream.slice(5)] ?? null;
  if (text === null) return { expectation: label, ok: false, detail: `no ${e.stream} output` };
  // LAMMPS echoes input lines into its output, the case's own "# bench-expect" headers among them: comment lines
  // are left out, so an expectation never matches its own text
  const body = text.split('\n').filter((l) => !l.trimStart().startsWith('#')).join('\n');
  const has = body.includes(e.text);
  return { expectation: label, ok: e.op === 'has' ? has : !has, detail: has ? 'found' : 'not found' };
});
