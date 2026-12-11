/*
 * Two more LAMMPS dump styles for the viewer, rewritten as the native text dump (ITEM: TIMESTEP ...) that
 * dumpParser.ts reads, so that they share its handling of boxes, scaled coordinates, image flags, type labels and
 * elements.
 *
 * dump yaml (docs.lammps.org/dump.html, style yaml): one YAML document per snapshot, "---" to "...", with the top-level
 * keys creator, timestep, units and time (dump_modify units yes, time yes), natoms, boundary, thermo (dump_modify
 * thermo yes, skipped here), box, keywords and data. A box has three [ lo, hi ] rows and, for a triclinic box, a fourth
 * [ xy, xz, yz ] row; the three rows then hold the bounding box, as the ITEM: BOX BOUNDS xy xz yz lines of a text dump
 * do. LAMMPS ends each list with ", ]", the browser engine with " ]": both are read.
 *
 * dump cfg (extended CFG, the AtomEye format; one snapshot per file): "Number of particles = N", "A = <scale>
 * Angstrom", H0(i,j) (row i is the i-th cell vector, times A), ".NO_VELOCITY.", "entry_count = K" and
 * "auxiliary[k] = name", then for each atom (or each run of atoms of one species) a mass line, an element line and the
 * scaled coordinates with the auxiliary columns. Without dump_modify element LAMMPS writes "C" for every atom, so a
 * file whose only element is C while its masses differ is read by mass instead (each distinct mass a type).
 */

const num = (s: string): number => Number(s);

/** The items of a one-line YAML flow list, "[ a, b, c, ]": quotes removed, the trailing empty item dropped. */
const flowList = (text: string): string[] | null => {
  const m = /^\[(.*)\]\s*$/.exec(text.trim());
  if (!m) return null;
  return m[1].split(',').map((s) => s.trim().replace(/^(['"])(.*)\1$/, '$2')).filter((s) => s !== '');
};

/** A YAML dump document (first non-blank line "---" with natoms and keywords keys). */
export const isYamlDump = (text: string): boolean => {
  const head = text.slice(0, 4000);
  return /^\s*---\s*$/m.test(head.split('\n').find((l) => l.trim() !== '') ?? '')
    && /^natoms:\s*\d+/m.test(head) && /^keywords:\s*\[/m.test(head);
};

/** An extended CFG file. */
export const isCfgDump = (text: string): boolean => /^\s*Number of particles\s*=\s*\d+/.test(text);

/** dump yaml as a text dump. */
export const yamlDumpToText = (text: string): string => {
  const out: string[] = [];
  let unitsWritten = false;
  const docs = text.split(/^---\s*$/m).slice(1);
  for (const doc of docs) {
    const lines = doc.split('\n');
    let timestep = '0', natoms = '', units: string | undefined, time: string | undefined;
    let boundary: string[] = [];
    let keywords: string[] = [];
    const box: number[][] = [];
    const rows: string[] = [];
    let block: 'box' | 'data' | 'other' | null = null;
    for (const raw of lines) {
      if (/^\.\.\.\s*$/.test(raw)) break;
      if (!raw.trim()) continue;
      const top = /^([A-Za-z_][\w-]*):\s*(.*)$/.exec(raw);
      if (top) {
        const [, key, value] = top;
        block = key === 'box' ? 'box' : key === 'data' ? 'data' : 'other';
        if (key === 'timestep') timestep = value.trim();
        else if (key === 'natoms') natoms = value.trim();
        else if (key === 'units') units = value.trim();
        else if (key === 'time') time = value.trim();
        else if (key === 'boundary') boundary = flowList(value) ?? [];
        else if (key === 'keywords') keywords = flowList(value) ?? [];
        continue;
      }
      const item = /^\s+-\s+(\[.*\])\s*$/.exec(raw);
      if (!item) continue;
      const list = flowList(item[1]);
      if (!list) continue;
      if (block === 'box') box.push(list.map(num));
      else if (block === 'data') rows.push(list.join(' '));
    }
    if (!natoms || !keywords.length || box.length < 3) continue;
    if (units && !unitsWritten) { out.push('ITEM: UNITS', units); unitsWritten = true; }
    if (time !== undefined) out.push('ITEM: TIME', time);
    out.push('ITEM: TIMESTEP', timestep, 'ITEM: NUMBER OF ATOMS', natoms);
    const flags = boundary.length >= 6 ? [0, 2, 4].map((k) => boundary[k] + boundary[k + 1]).join(' ') : 'pp pp pp';
    if (box.length >= 4 && box[3].length >= 3) {
      const [xy, xz, yz] = box[3];
      out.push(`ITEM: BOX BOUNDS xy xz yz ${flags}`, `${box[0][0]} ${box[0][1]} ${xy}`, `${box[1][0]} ${box[1][1]} ${xz}`, `${box[2][0]} ${box[2][1]} ${yz}`);
    } else {
      out.push(`ITEM: BOX BOUNDS ${flags}`, ...box.slice(0, 3).map((r) => `${r[0]} ${r[1]}`));
    }
    out.push(`ITEM: ATOMS ${keywords.join(' ')}`, ...rows);
  }
  return out.join('\n') + '\n';
};

/** Auxiliary CFG columns the text dump reader understands, kept under their own names. */
const CFG_AUX_KEEP = new Set(['id', 'type', 'mol', 'q', 'ix', 'iy', 'iz', 'vx', 'vy', 'vz']);

/** dump cfg as a text dump (a single snapshot, timestep 0). */
export const cfgToDumpText = (text: string): string => {
  const lines = text.split('\n');
  let scale = 1;
  const H = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  let entryCount = 3;
  let velocity = true;
  const aux: string[] = [];
  let i = 0;
  for (; i < lines.length; i++) {
    const t = lines[i].trim();
    if (!t || t.startsWith('#')) continue;
    let m: RegExpExecArray | null;
    if (/^Number of particles\s*=/.test(t)) continue;
    if ((m = /^A\s*=\s*([-+\d.eE]+)/.exec(t))) { scale = num(m[1]); continue; }
    if ((m = /^H0\((\d),(\d)\)\s*=\s*([-+\d.eE]+)/.exec(t))) { H[+m[1] - 1][+m[2] - 1] = num(m[3]); continue; }
    if (t === '.NO_VELOCITY.') { velocity = false; continue; }
    if ((m = /^entry_count\s*=\s*(\d+)/.exec(t))) { entryCount = +m[1]; continue; }
    if ((m = /^auxiliary\[(\d+)\]\s*=\s*(\S+)/.exec(t))) { aux[+m[1]] = m[2]; continue; }
    if (/^[A-Za-z_][\w()]*(\s*\([\d,]+\))?\s*=/.test(t)) continue; // R, Transform(i,j), eta(i,j)
    break;
  }
  const auxStart = velocity ? 6 : 3;
  const atoms: { mass: number; element: string; values: string[] }[] = [];
  let mass = NaN, element = '';
  let pendingMass = false;
  for (; i < lines.length; i++) {
    const tokens = lines[i].trim().split(/\s+/).filter(Boolean);
    if (!tokens.length) continue;
    if (tokens.length === 1 && !pendingMass && Number.isFinite(num(tokens[0]))) { mass = num(tokens[0]); pendingMass = true; continue; }
    if (tokens.length === 1 && pendingMass) { element = tokens[0]; pendingMass = false; continue; }
    if (tokens.length >= Math.max(3, entryCount)) atoms.push({ mass, element, values: tokens });
  }
  // LAMMPS writes "C" for every atom without dump_modify element: then the masses tell the species apart
  const elements = new Set(atoms.map((a) => a.element));
  const placeholder = elements.size === 1 && elements.has('C') && atoms.some((a) => Math.abs(a.mass - 12.011) > 0.5);
  const auxCols = aux.map((name, k) => ({ name, k })).filter((c) => c.name && CFG_AUX_KEEP.has(c.name) && !(placeholder && c.name === 'type'));
  const hasId = auxCols.some((c) => c.name === 'id');
  const typeOfMass = new Map<number, number>();
  const header = ['ITEM: TIMESTEP', '0', 'ITEM: NUMBER OF ATOMS', String(atoms.length), 'ITEM: BOX BOUNDS abc origin pp pp pp'];
  for (let r = 0; r < 3; r++) header.push(`${H[r][0] * scale} ${H[r][1] * scale} ${H[r][2] * scale} 0`);
  const cols = [...(hasId ? [] : ['id']), ...(placeholder ? ['type'] : ['element']), 'mass', 'x', 'y', 'z', ...auxCols.map((c) => c.name)];
  header.push(`ITEM: ATOMS ${cols.join(' ')}`);
  const body = atoms.map((a, n) => {
    const s = a.values.slice(0, 3).map(num);
    const p = [0, 1, 2].map((d) => scale * (s[0] * H[0][d] + s[1] * H[1][d] + s[2] * H[2][d]));
    let species = a.element;
    if (placeholder) {
      let t = typeOfMass.get(a.mass);
      if (t === undefined) typeOfMass.set(a.mass, (t = typeOfMass.size + 1));
      species = String(t);
    }
    return [...(hasId ? [] : [String(n + 1)]), species, String(a.mass), ...p.map(String), ...auxCols.map((c) => a.values[auxStart + c.k] ?? '0')].join(' ');
  });
  return [...header, ...body].join('\n') + '\n';
};
