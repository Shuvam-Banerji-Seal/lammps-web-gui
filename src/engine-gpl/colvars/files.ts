/*
 * Ported from LAMMPS (https://github.com/lammps/lammps, commit b332f28): the Colvars library it bundles (lib/colvars,
 * Colvars version 2026-07-27): lib/colvars/colvarmodule.cpp (load_coords, load_coords_xyz, read_index_file) and
 * colvaratoms.cpp (create_sorted_ids).
 *
 * Licence: Colvars (https://github.com/Colvars/colvars; Giacomo Fiorin, Jerome Henin and the Colvars developers) is
 * distributed under the GNU Lesser General Public License, version 3 (LGPL-3.0). This file translates library code and
 * is LGPL-3.0 too (the licence texts are colvars/LICENSE.lgpl-3.0 and colvars/LICENSE.gpl-3.0; see
 * src/engine-gpl/README.md). The rest of this directory, LAMMPS ported code, is GPL-2.0.
 *
 * The files an atom group is defined with: the XYZ file of refPositionsFile and the GROMACS-style index file of
 * indexFile. The library reads both as C++ streams, so the readers below keep a position in the text.
 */
import { colvarsError } from './config';

/** What the readers need from the module. */
export interface GroupFiles {
  /** cvm::log. */
  log: (text: string) => void;
  /** The text of a session file, or undefined if it does not exist (proxy->input_stream). */
  readFile: (name: string) => string | undefined;
  /** proxy->angstrom_to_internal. */
  toInternal: (l: number) => number;
  /** index_group_names and index_groups, in the order of the files. */
  readonly indexGroups: Map<string, number[]>;
  /** xyz_reader_use_count. */
  xyzReads: number;
}

const isSpace = (c: string): boolean => c === ' ' || c === '\t' || c === '\n' || c === '\r' || c === '\v' || c === '\f';

/** An input stream over a text: operator>> of a word, and getline. */
class TextStream {
  pos = 0;
  constructor(private readonly text: string) {}

  /** operator>> into a string: the next word, or undefined at the end. */
  word(): string | undefined {
    const s = this.text;
    let p = this.pos;
    while (p < s.length && isSpace(s[p])) p++;
    const from = p;
    while (p < s.length && !isSpace(s[p])) p++;
    this.pos = p;
    return p > from ? s.slice(from, p) : undefined;
  }

  /** operator>> into a char: the next character that is not white space. */
  char(): string | undefined {
    const s = this.text;
    while (this.pos < s.length && isSpace(s[this.pos])) this.pos++;
    return this.pos < s.length ? s[this.pos++] : undefined;
  }

  /** operator>> into an int: the longest integer at the next word; undefined (and no move) if there is none. */
  int(): number | undefined {
    const re = /\s*([-+]?\d+)/y;
    re.lastIndex = this.pos;
    const m = re.exec(this.text);
    if (!m) return undefined;
    this.pos = re.lastIndex;
    return Number(m[1]);
  }

  /** getline: skips to the start of the next line; false if the text ended first. */
  line(): boolean {
    const k = this.text.indexOf('\n', this.pos);
    this.pos = k < 0 ? this.text.length : k + 1;
    return k >= 0;
  }
}

/**
 * colvarmodule::load_coords and load_coords_xyz: the positions of the atoms `ids` from an XYZ file, in the order of
 * `ids`. A file with as many atoms as the group gives its lines to the atoms in the order of increasing atom ID
 * (sorted_ids); a longer file is taken as one of the whole system and read at the lines of the atoms. The positions are
 * in Angstrom.
 */
export const loadCoords = (io: GroupFiles, name: string, ids: readonly number[], pdbField: string): number[][] => {
  const ext = name.length > 4 ? name.slice(-4) : name;
  if (ext.toLowerCase() !== '.xyz') throw colvarsError('Error: loading atomic coordinates from a PDB file is currently not implemented in LAMMPS.');
  if (pdbField !== '') throw colvarsError('Error: PDB column may not be specified for XYZ coordinate files.');
  const text = io.readFile(name);
  if (text === undefined) throw colvarsError(`Error: cannot open XYZ file "${name}".`);
  const parseError = (): Error => colvarsError(`Error: cannot parse XYZ file "${name}".`);
  const is = new TextStream(text);
  const natoms = is.int();
  if (natoms === undefined || natoms < 0) throw parseError();
  if (++io.xyzReads < 2) io.log('Warning: beginning from 2019-11-26 the XYZ file reader assumes Angstrom units.');
  // the rest of the first line, then the comment line
  for (let k = 0; k < 2; k++) if (!is.line()) throw parseError();
  const n = ids.length;
  if (n > natoms) throw colvarsError(`File "${name}" contains fewer atoms (${natoms}) than expected (${n}).`);
  const order = ids.map((_, k) => k).sort((a, b) => ids[a] - ids[b]);
  const pos: number[][] = new Array<number[]>(n);
  const read = (): number[] => {
    const symbol = is.word();
    const v = [is.word(), is.word(), is.word()].map((w) => (w === undefined ? NaN : Number(w)));
    if (symbol === undefined || v.some((x) => !Number.isFinite(x))) throw parseError();
    return v.map(io.toInternal);
  };
  if (n < natoms) {
    const last = ids[order[n - 1]];
    if (last > natoms) throw colvarsError(`File "${name}" contains fewer atoms (${natoms}) than expected (${last}).`);
    // Measured with native LAMMPS b332f28: the reader skips as many lines as the atom's ID, which the library takes as
    // zero-based; the LAMMPS IDs start at 1, so atom N gets the line of atom N + 1. The last atom of the file then has
    // no line, and native gives it the position read before it (or zeros): that is an error here.
    io.log(`WARNING: "${name}" has more atoms (${natoms}) than the group (${n}). As native LAMMPS does, atom N gets the position in the line of atom N+1; use a file with only the atoms of the group, in the order of their IDs, to avoid this.`);
    if (last === natoms) {
      throw colvarsError(`Error: "${name}" has no line for atom ${last}: native LAMMPS reads the line of atom N+1 for atom N when the file has more atoms than the group. Use a file with only the atoms of the group, in the order of their IDs.`);
    }
    let next = 0;
    for (const k of order) {
      for (; next < ids[k]; next++) if (!is.line()) throw parseError();
      pos[k] = read();
    }
  } else {
    for (const k of order) pos[k] = read();
  }
  return pos;
};

/**
 * colvarmodule::read_index_file: groups "[ name ]" (with the spaces) followed by atom numbers. Reading stops at the
 * first text that is neither a positive number nor a "[" of its own, as in the library.
 */
export const readIndexFile = (io: GroupFiles, name: string): void => {
  io.log(`# indexFile = "${name}"`);
  const text = io.readFile(name);
  if (text === undefined) throw colvarsError(`Error: cannot open index file "${name}".`);
  const is = new TextStream(text);
  for (;;) {
    const open = is.char();
    const group = open === '[' ? is.word() : undefined;
    const close = group !== undefined ? is.char() : undefined;
    if (group === undefined || close !== ']') throw colvarsError(`Error: in parsing index file "${name}".`);
    const ids: number[] = [];
    let end = is.pos;
    for (let a = is.int(); a !== undefined && a > 0; a = is.int()) { ids.push(a); end = is.pos; }
    const old = io.indexGroups.get(group);
    if (old && (old.length !== ids.length || old.some((a, k) => a !== ids[k]))) throw colvarsError(`Error: the index group "${group}" was redefined.`);
    io.indexGroups.set(group, ids);
    is.pos = end;
    if (is.word() !== '[') break;
    is.pos = end;
  }
  io.log('The following index groups are currently defined:');
  for (const [g, ids] of io.indexGroups) io.log(`  ${g} (${ids.length} atoms)`);
};
