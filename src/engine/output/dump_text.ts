import type { System } from '../system';
import { StyleError } from '../force/types';
import { compileCFormat, formatNumber, fmtShortest } from '../cformat';
import { massOf } from '../atoms';

/**
 * The text writers of dump extxyz and dump yaml (output/dump.ts calls them through gplHook('extxyz') and
 * gplHook('yaml')). They are loaded when a command names extxyz or yaml (lazyStyles.ts group dump_text), so they stay
 * out of the engine worker's first chunk.
 */

/** The settings of the dump that the writers read. */
export interface TextDumpHost {
  readonly id: string;
  readonly time: boolean;
  readonly units: boolean;
  readonly element: string[];
  readonly formatLine: string | null;
  readonly columns: string[];
  readonly colnames: Map<number, string>;
  readonly extxyzVel: boolean;
  readonly extxyzForces: boolean;
  readonly extxyzMass: boolean;
  readonly yamlThermo: boolean;
}

export interface TextDumpWriters {
  extxyz(sys: System, d: TextDumpHost, lines: string[], step: number, time: number, keep: number[]): void;
  yaml(sys: System, d: TextDumpHost, lines: string[], step: number, time: number, keep: number[], values: ArrayLike<number>[], formatters: ((v: number) => string)[]): void;
}

/** dump extxyz's Properties word: species and pos, then vel, forces and mass when they are on. */
const extxyzProperties = (d: TextDumpHost): string => {
  return `species:S:1:pos:R:3${d.extxyzVel ? ':vel:R:3' : ''}${d.extxyzForces ? ':forces:R:3' : ''}${d.extxyzMass ? ':mass:R:1' : ''}`;
};

/**
 * The words of dump extxyz's comment line between Timestep and Properties. As native LAMMPS does
 * (src/EXTRA-DUMP/dump_extxyz.cpp DumpExtXYZ::count at b332f28): " Time={:.6f}" with dump_modify time (on by default),
 * " pbc="T T T"" (F for a non-periodic dimension), " Lattice=" with the box vectors "{:g}" in the order xprd 0 0 xy
 * yprd 0 xz yz zprd, then the potential energy ("{}" of the thermo pe compute's scalar), the temperature (of the
 * thermo temperature compute) and " Stress=" (the thermo pressure compute's vector as the 3x3 tensor) of the computes
 * that thermo output already evaluated on this step ("pe->invoked_scalar == update->ntimestep").
 */
const extxyzThermo = (sys: System, d: TextDumpHost, time: number): string => {
  const s = sys.state, g = sys.geom, step = s.step;
  const per = s.box.boundary.map((b) => (b[0] === 'p' ? 'T' : 'F')).join(' ');
  const gv = (v: number) => formatNumber(v, '%g');
  let out = d.time ? ` Time=${time.toFixed(6)}` : '';
  out += ` pbc="${per}" Lattice="${gv(g.lx)} 0 0 ${gv(g.xy)} ${gv(g.ly)} 0 ${gv(g.xz)} ${gv(g.yz)} ${gv(g.lz)}"`;
  const th = sys.thermo;
  const find = (id: string) => sys.computes.find((c) => c.id === id);
  const pe = find('thermo_pe');
  if (pe && pe.invokedScalar === step) out += ` Potential_energy=${fmtShortest(pe.scalarValue(), false)}`;
  const temp = find(th.tempId);
  if (temp && temp.invokedScalar === step) out += ` Temperature=${fmtShortest(temp.scalarValue(), false)}`;
  const press = find(th.pressId);
  if (press && press.invokedVector === step) {
    const p = press.vectorValues();
    out += ` Stress="${[p[0], p[3], p[4], p[3], p[1], p[5], p[4], p[5], p[2]].map((v) => fmtShortest(v, false)).join(' ')}"`;
  }
  return out;
};

/**
 * One atom's line of dump extxyz: the element name, then the coordinates and the columns that are on. As native
 * LAMMPS does (src/EXTRA-DUMP/dump_extxyz.cpp update_properties at b332f28): the line is "%s %g %g %g" with " %g %g %g"
 * for the velocities and for the forces and " %g" for the mass, or dump_modify format line; the format is checked
 * against those values ("Invalid dump {} format line: {}", utils::check_format of the line with its newline: no more
 * conversions than values, a string first and floating-point values after it).
 */
const extxyzLine = (d: TextDumpHost): ((el: string, vals: number[]) => string) => {
  const nval = 3 + (d.extxyzVel ? 3 : 0) + (d.extxyzForces ? 3 : 0) + (d.extxyzMass ? 1 : 0);
  const format = `${d.formatLine ?? ['%s', ...Array<string>(nval).fill('%g')].join(' ')}\n`;
  const fail = (msg: string) => new StyleError(`Invalid dump ${d.id} format line: ${msg}`);
  const pieces: ({ text: string } | { str: { left: boolean; width: number } } | { num: (v: number) => string })[] = [];
  const re = /%%|%([-+ #0]*)(\d*)(?:\.\d*)?(?:hh|h|ll|l|L)?([a-zA-Z])/g;
  const total = [...format.matchAll(re)].filter((m) => m[0] !== '%%').length;
  if (total > nval + 1) throw fail(`'${format}' has ${total} conversion(s) but only ${nval + 1} value(s) are provided`);
  let last = 0, nconv = 0;
  for (let m = re.exec(format); m; m = re.exec(format)) {
    if (m.index > last) pieces.push({ text: format.slice(last, m.index) });
    last = re.lastIndex;
    if (m[0] === '%%') { pieces.push({ text: '%' }); continue; }
    nconv++;
    const conv = m[3];
    const kind = conv === 's' ? 'string' : 'diouxXc'.includes(conv) ? 'integer' : 'floating-point';
    const want = nconv === 1 ? 'string' : 'floating-point';
    if (kind !== want) throw fail(`conversion ${nconv} of '${format}' formats ${kind} values, but ${want} values are provided`);
    pieces.push(conv === 's' ? { str: { left: m[1].includes('-'), width: Number(m[2] || 0) } } : { num: compileCFormat(m[0], 'float') });
  }
  if (last < format.length) pieces.push({ text: format.slice(last) });
  return (el, vals) => {
    let k = 0, out = '';
    for (const p of pieces) {
      if ('text' in p) out += p.text;
      else if ('str' in p) out += p.str.left ? el.padEnd(p.str.width) : el.padStart(p.str.width);
      else out += p.num(vals[k++]);
    }
    return out.endsWith('\n') ? out.slice(0, -1) : out;
  };
};

/**
 * One snapshot of dump yaml. As native LAMMPS does (src/EXTRA-DUMP/dump_yaml.cpp write_header, write_data and
 * write_footer at b332f28): "---", "creator: LAMMPS", the timestep, "units:" and "time: {:.16g}" with dump_modify units
 * and time, natoms, the boundary flags each followed by ", ", with dump_modify thermo the thermo keywords and values
 * ("{}") when thermo output computed them on this step, the box bounds ("{}"; the bounding box and the tilt factors of
 * a triclinic box), the column names (quoted when they hold one of {}[],&:*#?|-<>=!%@\ ), each atom as "  - [ " and its
 * values in the column formats followed by " " (but the last) and ", ", then "]", and "..." after the atoms.
 */
const yaml = (sys: System, d: TextDumpHost, lines: string[], step: number, time: number, keep: number[], values: ArrayLike<number>[], formatters: ((v: number) => string)[]): void => {
  const s = sys.state, g = sys.geom;
  const quote = (w: string) => (/[{}[\],&:*#?|\-<>=!%@\\]/.test(w) ? `'${w}'` : w);
  const sh = (v: number) => fmtShortest(v, false);
  lines.push('---', 'creator: LAMMPS', `timestep: ${step}`);
  if (d.units) lines.push(`units: ${s.units.style}`);
  if (d.time) lines.push(`time: ${formatNumber(time, '%.16g')}`);
  lines.push(`natoms: ${keep.length}`, `boundary: [ ${s.box.boundary.flat().map((b) => `${b}, `).join('')}]`);
  const th = sys.thermo;
  if (d.yamlThermo && th.lastRow && th.lastRow.step === step) {
    lines.push('thermo:', `  - keywords: [ ${th.header().map((k) => `${quote(k)}, `).join('')}]`);
    lines.push(`  - data: [ ${th.lastRow.values.map((v) => `${sh(v)}, `).join('')}]`);
  }
  let lo = [...s.box.lo], hi = [...s.box.hi];
  if (g.triclinic) {
    const [xy, xz, yz] = s.box.tilt;
    lo = [s.box.lo[0] + Math.min(0, xy, xz, xy + xz), s.box.lo[1] + Math.min(0, yz), s.box.lo[2]];
    hi = [s.box.hi[0] + Math.max(0, xy, xz, xy + xz), s.box.hi[1] + Math.max(0, yz), s.box.hi[2]];
  }
  lines.push('box:', ...[0, 1, 2].map((d) => `  - [ ${sh(lo[d])}, ${sh(hi[d])} ]`));
  if (g.triclinic) lines.push(`  - [ ${s.box.tilt.map(sh).join(', ')} ]`);
  lines.push(`keywords: [ ${d.columns.map((c, k) => `${quote(d.colnames.get(k) ?? c)}, `).join('')} ]`, 'data:');
      const last = d.columns.length - 1;
  const elementName = (i: number): string => (d.element.length ? d.element[s.type[i] - 1] : 'C');
  for (const i of keep) {
    const cells = d.columns.map((c, k) => `${c === 'element' ? elementName(i) : formatters[k](values[k][i])}${k < last ? ' ' : ''}, `);
    lines.push(`  - [ ${cells.join('')}]`);
  }
  lines.push('...');
};

/** One snapshot of dump extxyz: the atom count, the comment line, then one line per atom. */
const extxyz = (sys: System, d: TextDumpHost, lines: string[], step: number, time: number, keep: number[]): void => {
  const s = sys.state;
  lines.push(String(keep.length), `Timestep=${step}${extxyzThermo(sys, d, time)} Properties=${extxyzProperties(d)}`);
  const line = extxyzLine(d);
  const vals: number[] = [];
  for (const i of keep) {
    vals.length = 0;
    vals.push(s.x[3 * i], s.x[3 * i + 1], s.x[3 * i + 2]);
    if (d.extxyzVel) vals.push(s.v[3 * i], s.v[3 * i + 1], s.v[3 * i + 2]);
    if (d.extxyzForces) vals.push(s.f[3 * i], s.f[3 * i + 1], s.f[3 * i + 2]);
    if (d.extxyzMass) vals.push(massOf(s, i));
    lines.push(line(d.element[s.type[i] - 1], vals));
  }
};

export const TEXT_DUMP_WRITERS: TextDumpWriters = { extxyz, yaml };
