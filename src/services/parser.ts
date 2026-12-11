import { Atom, Bond, MoleculeData, AtomTypeInfo, BoxBounds } from '../types';
import { generalTriclinic } from './generalTriclinic';
import { ELEMENT_DATA, getAtomicNumberFromSymbol } from '../constants';

/** Sections whose contents we consume. */
type Section = 'none' | 'masses' | 'labels' | 'atoms' | 'bonds';

/**
 * Declared LAMMPS atom styles we can map to column layouts.
 *
 * Every name is an atom_style accepted by read_data
 * (docs.lammps.org/read_data.html, verified 2026-10-07): "atom-style =
 * angle or atomic or body or bond or bpm/sphere or charge or dielectric or
 * dipole or dpd or edpd or electron or ellipsoid or full or line or mdpd or
 * molecular or peri or rheo or sphere or spin or template or tri or hybrid".
 * 'auto' is kept for backward compatibility of the exported union.
 */
export type LammpsAtomStyle =
  | 'angle' | 'atomic' | 'body' | 'bond' | 'bpm/sphere' | 'charge'
  | 'dielectric' | 'dipole' | 'dpd' | 'edpd' | 'electron' | 'ellipsoid'
  | 'full' | 'line' | 'mdpd' | 'molecular' | 'peri' | 'rheo' | 'sphere'
  | 'spin' | 'template' | 'tri' | 'hybrid'
  | 'amoeba' | 'apip' | 'oxdna' | 'rheo/thermal' | 'smd' | 'sph' | 'tdpd' | 'auto';

/** A hint style is any of the documented styles (everything but 'auto'). */
type HintStyle = Exclude<LammpsAtomStyle, 'auto'>;

/**
 * Column layout of one atom style: column indices of the atom-type, the
 * molecule-ID (null when the style has none), the charge (null when the
 * style has none) and of x. y = x+1 and z = x+2 for every style.
 */
interface StyleLayout {
  type: number;
  mol: number | null;
  q: number | null;
  x: number;
  /**
   * Number of documented columns AFTER z (e.g. spin's "spx spy spz sp").
   * Image flags, when present, follow those.
   */
  trailing?: number;
  /** hybrid rows continue with sub-style values after z, so their length is open-ended */
  openEnded?: boolean;
}

/**
 * Style -> column layout, transcribed from the per-style "Atoms" line
 * formats on docs.lammps.org/read_data.html (verified 2026-10-07):
 *   angle/bond/molecular = atom-ID molecule-ID atom-type x y z
 *   atomic = atom-ID atom-type x y z
 *   body = atom-ID atom-type bodyflag mass x y z
 *   bpm/sphere = atom-ID molecule-ID atom-type diameter density x y z
 *   charge = atom-ID atom-type q x y z
 *   dipole = atom-ID atom-type q x y z mux muy muz
 *   dpd = atom-ID atom-type theta x y z
 *   edpd = atom-ID atom-type edpd_temp edpd_cv x y z
 *   electron = atom-ID atom-type q espin eradius x y z
 *   ellipsoid = atom-ID atom-type ellipsoidflag density x y z
 *   full = atom-ID molecule-ID atom-type q x y z
 *   line = atom-ID molecule-ID atom-type lineflag density x y z
 *   mdpd = atom-ID atom-type rho x y z
 *   peri = atom-ID atom-type volume density x y z
 *   rheo = atom-ID atom-type status rho x y z
 *   rheo/thermal = atom-ID atom-type status rho energy x y z
 *   sph = atom-ID atom-type rho esph cv x y z
 *   sphere = atom-ID atom-type diameter density x y z
 *   spin = atom-ID atom-type x y z spx spy spz sp
 *   tdpd = atom-ID atom-type x y z cc1 cc2 ... ccNspecies
 *   tri = atom-ID molecule-ID atom-type triangleflag density x y z
 *   hybrid = atom-ID atom-type x y z sub-style-values...
 *
 * Three rows differ from that page, and follow the column order that native
 * LAMMPS reads instead, as measured for the notebook engine's own read_data
 * (src/engine/output/data.ts, BASE_COLS, checked against native LAMMPS at
 * b332f28; tests/parserAtomStyles.test.ts keeps the two tables in step):
 *   dielectric = atom-ID molecule-ID atom-type q x y z mux muy muz area ed em
 *     epsilon curvature (the page omits the molecule-ID; the data files of
 *     examples/PACKAGES/dielectric carry it, 15 columns)
 *   template = atom-ID molecule-ID template-index template-atom atom-type x y z
 *     (the page lists atom-type second; native rejects that order with
 *     "Invalid atom type")
 *   smd = atom-ID atom-type molecule volume mass kradius cradius x0 y0 z0 x y z
 *     (the rendered position is the current x y z, not the reference x0)
 * amoeba lines carry the same 7 columns as full, and oxdna and apip lines
 * those of atomic (atom_style.html: oxdna is "*atomic* + id5p", apip is
 * "*atomic* +" its own per-atom fields).
 *
 * docs.lammps.org/read_data.html on image flags: "atom lines (all lines or
 * none of them) can optionally list 3 trailing integer values (nx,ny,nz),
 * which are used to initialize the atom's image flags". On type labels:
 * "atom-type = type of atom (1-Ntype, or type label)".
 */
const STYLE_LAYOUTS: Record<HintStyle, StyleLayout> = {
  amoeba:       { type: 2, mol: 1,    q: 3,    x: 4 },
  angle:        { type: 2, mol: 1,    q: null, x: 3 },
  apip:         { type: 1, mol: null, q: null, x: 2 },
  atomic:       { type: 1, mol: null, q: null, x: 2 },
  body:         { type: 1, mol: null, q: null, x: 4 },
  bond:         { type: 2, mol: 1,    q: null, x: 3 },
  'bpm/sphere': { type: 2, mol: 1,    q: null, x: 5 },
  charge:       { type: 1, mol: null, q: 2,    x: 3 },
  dielectric:   { type: 2, mol: 1,    q: 3,    x: 4, trailing: 8 },
  dipole:       { type: 1, mol: null, q: 2,    x: 3, trailing: 3 },
  dpd:          { type: 1, mol: null, q: null, x: 3 },
  edpd:         { type: 1, mol: null, q: null, x: 4 },
  electron:     { type: 1, mol: null, q: 2,    x: 5 },
  ellipsoid:    { type: 1, mol: null, q: null, x: 4 },
  full:         { type: 2, mol: 1,    q: 3,    x: 4 },
  line:         { type: 2, mol: 1,    q: null, x: 5 },
  mdpd:         { type: 1, mol: null, q: null, x: 3 },
  molecular:    { type: 2, mol: 1,    q: null, x: 3 },
  oxdna:        { type: 1, mol: null, q: null, x: 2 },
  peri:         { type: 1, mol: null, q: null, x: 4 },
  rheo:         { type: 1, mol: null, q: null, x: 4 },
  'rheo/thermal': { type: 1, mol: null, q: null, x: 5 },
  smd:          { type: 1, mol: 2,    q: null, x: 10 },
  sph:          { type: 1, mol: null, q: null, x: 5 },
  sphere:       { type: 1, mol: null, q: null, x: 4 },
  spin:         { type: 1, mol: null, q: null, x: 2, trailing: 4 },
  // the cc columns' count is the species count of "atom_style tdpd N", which a data file does not state
  tdpd:         { type: 1, mol: null, q: null, x: 2, openEnded: true },
  template:     { type: 4, mol: 1,    q: null, x: 5 },
  tri:          { type: 2, mol: 1,    q: null, x: 5 },
  hybrid:       { type: 1, mol: null, q: null, x: 2, openEnded: true },
};

/** The column layout of each atom style, for the check that it agrees with the notebook engine's read_data. */
export const atomStyleLayout = (style: Exclude<LammpsAtomStyle, 'auto'>): Readonly<StyleLayout> => STYLE_LAYOUTS[style];

const INT_RE = /^-?\d+$/;
const FLOAT_RE = /^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/;

const isInt = (s: string) => INT_RE.test(s);
const isFloat = (s: string) => FLOAT_RE.test(s);

/**
 * Parse one Atoms-section row given a column layout.
 * Returns null when the row does not fit the layout — it is then skipped,
 * never re-read under another layout.
 */
const parseAtomRow = (
  tokens: string[],
  layout: StyleLayout,
  ntypes: number | null,
  typeLabels: Map<string, number>
): (Omit<Atom, 'id'> & { id: number }) | null => {
  const n = tokens.length;
  const base = layout.x + 3 + (layout.trailing ?? 0); // tokens up to and including z + documented trailing columns

  let ix: number | undefined, iy: number | undefined, iz: number | undefined;
  if (layout.openEnded) {
    // hybrid: id type x y z sub-style-values... — length is open-ended and
    // trailing image flags cannot be distinguished from sub-style values.
    if (n < base) return null;
  } else if (n === base + 3) {
    // trailing nx ny nz image flags (docs: "3 trailing integer values")
    if (!isInt(tokens[n - 3]) || !isInt(tokens[n - 2]) || !isInt(tokens[n - 1])) return null;
    ix = parseInt(tokens[n - 3], 10);
    iy = parseInt(tokens[n - 2], 10);
    iz = parseInt(tokens[n - 1], 10);
  } else if (n !== base) {
    return null;
  }

  // atom-ID is an integer
  if (!isInt(tokens[0])) return null;

  // atom-type: "1-Ntype, or type label"
  let type: number;
  if (isInt(tokens[layout.type])) {
    type = parseInt(tokens[layout.type], 10);
    if (type < 1 || (ntypes !== null && type > ntypes)) return null;
  } else if (typeLabels.has(tokens[layout.type])) {
    type = typeLabels.get(tokens[layout.type])!;
  } else {
    return null;
  }

  let molId = 1;
  if (layout.mol !== null) {
    if (!isInt(tokens[layout.mol])) return null;
    molId = parseInt(tokens[layout.mol], 10);
  }

  let charge = 0;
  if (layout.q !== null) {
    charge = parseFloat(tokens[layout.q]);
    if (!Number.isFinite(charge)) return null;
  }

  const x = parseFloat(tokens[layout.x]);
  const y = parseFloat(tokens[layout.x + 1]);
  const z = parseFloat(tokens[layout.x + 2]);
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return null;

  const atom: Omit<Atom, 'id'> & { id: number } = { id: parseInt(tokens[0], 10), molId, type, charge, x, y, z };
  if (ix !== undefined) { atom.ix = ix; atom.iy = iy; atom.iz = iz; }
  return atom;
};

/**
 * Candidate layouts for a section whose Atoms header carried no recognised
 * style hint, in priority order. One layout is chosen for the WHOLE section.
 * The four common styles come first; the others are tried only when none of
 * those fits every row (a hand-written or older data file of atom_style
 * line, tri, sphere or electron, such as the examples/ASPHERE and
 * examples/PACKAGES/eff data files, has no "# style" comment either).
 */
const AUTO_CANDIDATES: HintStyle[] = ['full', 'molecular', 'charge', 'atomic'];
const EXTRA_CANDIDATES: HintStyle[] = [
  'sphere', 'ellipsoid', 'line', 'tri', 'bpm/sphere', 'electron', 'dipole', 'peri', 'body',
  'dielectric', 'spin', 'dpd', 'mdpd', 'edpd', 'rheo', 'rheo/thermal', 'sph', 'smd', 'template',
];

/**
 * Choose ONE layout for the whole Atoms section: the first common candidate (full, molecular, charge, atomic) that fits
 * every row. Failing that, one of the other styles that fit every row, but only when every one of them reads the same
 * type and x y z from every row, so the atoms drawn are the same whichever of them the file really is (the rows of a
 * hint-less line, sphere or electron file); a row two styles would read differently is never guessed at. Otherwise
 * the common candidate that fits the most rows, whose misfit rows are skipped.
 */
const chooseSectionLayout = (
  rows: string[][],
  ntypes: number | null,
  typeLabels: Map<string, number>
): HintStyle => {
  let best = AUTO_CANDIDATES[0];
  let bestFit = -1;
  for (const cand of AUTO_CANDIDATES) {
    const layout = STYLE_LAYOUTS[cand];
    let fit = 0;
    for (const tokens of rows) {
      if (parseAtomRow(tokens, layout, ntypes, typeLabels)) fit++;
    }
    if (fit === rows.length) return cand;
    if (fit > bestFit) { bestFit = fit; best = cand; }
  }
  const reads: { style: HintStyle; atoms: ReturnType<typeof parseAtomRow>[] }[] = [];
  for (const cand of EXTRA_CANDIDATES) {
    const atoms = rows.map((tokens) => parseAtomRow(tokens, STYLE_LAYOUTS[cand], ntypes, typeLabels));
    if (atoms.every((a) => a !== null)) reads.push({ style: cand, atoms });
  }
  if (reads.length > 0) {
    const ref = reads[0].atoms;
    const same = reads.every((r) => r.atoms.every((a, k) =>
      a!.type === ref[k]!.type && a!.x === ref[k]!.x && a!.y === ref[k]!.y && a!.z === ref[k]!.z));
    if (same) return reads[0].style;
  }
  return best;
};

/**
 * United-atom CHn groups (TraPPE, OPLS-UA, GROMOS): one interaction site of mass C + n·H. Their masses sit close to
 * those of other elements (CH2 14.027 is 0.02 u from N 14.007, CH4 16.043 is 0.044 u from O 15.999), so the nearest
 * element within 0.5 u named a united-atom alkane's CH2 sites nitrogen and its methane oxygen. Within 0.012 u of C + n·H
 * (12.011 + n·1.008, covering the rounded TraPPE values 14.03, 15.03, 16.04) the site is a carbon; no element's mass is
 * that close to any of them.
 */
const UNITED_ATOM_TOLERANCE = 0.012;
export const unitedAtomHydrogens = (mass: number): number | undefined => {
  for (let n = 1; n <= 4; n++) if (Math.abs(mass - (12.011 + n * 1.008)) <= UNITED_ATOM_TOLERANCE) return n;
  return undefined;
};

/**
 * Whether masses are atomic mass units, so that a mass can name an element. docs.lammps.org/units.html: mass is
 * "grams/mole" for units real, metal and electron ("amu" for electron), but is reduced (dimensionless) for lj, and
 * kilograms, grams, picograms and attograms for si, cgs, micro and nano. write_data names the units on the title line
 * ("LAMMPS data file via write_data, version ..., timestep = N, units = lj"), and a dump with dump_modify units yes in an
 * ITEM: UNITS block.
 */
export const massesAreAmu = (units: string | undefined): boolean | undefined => {
  if (!units) return undefined;
  const u = units.toLowerCase();
  if (u === 'real' || u === 'metal' || u === 'electron') return true;
  if (u === 'lj' || u === 'si' || u === 'cgs' || u === 'micro' || u === 'nano') return false;
  return undefined;
};

/**
 * Masses that look like LAMMPS lj (reduced) units when the file does not say which units it uses: every mass at most
 * 3.5 and a whole number of quarters (1, 0.5, 2, 3, 1.5, ...), the usual lj choices. A hydrogen mass written in amu
 * (1.008, 1.00794, 1.01) is not such a number, so it stays hydrogen. Read as amu, lj mass 1 drew every particle as
 * hydrogen.
 */
export const looksReducedMasses = (masses: readonly number[]): boolean => {
  const m = masses.filter((v) => Number.isFinite(v) && v > 0);
  return m.length > 0 && m.every((v) => v <= 3.5 && Math.abs(v * 4 - Math.round(v * 4)) < 1e-9);
};

/**
 * Resolve an element for a LAMMPS type from its Masses entry:
 * 1. an element symbol as the comment ("C", "Cl"): in its own capitalization it names the element; in another case
 *    ("ca", "NA", force-field type names) only when the mass agrees within 1 u (GAFF's "ca" is an aromatic carbon of
 *    mass 12.01, not calcium)
 * 2. an element name as the comment ("Carbon")
 * 3. a united-atom CHn mass (see unitedAtomHydrogens): carbon
 * 4. nearest IUPAC mass within 0.5 amu
 * Any other one-word comment names the type ("hc", "OW"), not its element: it becomes the label and the element
 * comes from the mass. With `massIsAmu: false` (lj, si, cgs, micro or nano units) the mass names no element: only the
 * comment can.
 */
export const resolveElementFromMass = (
  mass: number, comment?: string, opts: { massIsAmu?: boolean } = {},
): { symbol: string; label?: string } => {
  let byMass: string | undefined;
  let unitedLabel: string | undefined;
  if (mass > 0 && opts.massIsAmu !== false) {
    const nH = unitedAtomHydrogens(mass);
    if (nH !== undefined) {
      byMass = 'C';
      unitedLabel = `CH${nH === 1 ? '' : nH} (united atom)`;
    } else {
      let best = ELEMENT_DATA[0];
      let bestDiff = Math.abs(best.mass - mass);
      for (const e of ELEMENT_DATA) {
        const d = Math.abs(e.mass - mass);
        if (d < bestDiff) { bestDiff = d; best = e; }
      }
      if (bestDiff < 0.5) byMass = best.symbol;
    }
  }
  if (comment) {
    const c = comment.trim();
    const bySymbol = getAtomicNumberFromSymbol(c);
    if (bySymbol) {
      const el = ELEMENT_DATA[bySymbol - 1];
      if (c === el.symbol || (opts.massIsAmu !== false && (!(mass > 0) || Math.abs(el.mass - mass) < 1.0))) return { symbol: el.symbol, label: c };
    }
    const byName = ELEMENT_DATA.find(e => e.name.toLowerCase() === c.toLowerCase());
    if (byName) return { symbol: byName.symbol, label: byName.name };
    if (c && !/\s/.test(c) && c.length <= 16) return { symbol: byMass ?? 'X', label: c };
  }
  return { symbol: byMass ?? 'X', ...(unitedLabel ? { label: unitedLabel } : {}) };
};

/**
 * Parses a LAMMPS data file: box bounds (incl. triclinic tilt), Atom Type
 * Labels, Masses, Atoms (every documented atom style, with or without the
 * style hint, with or without trailing image flags), Bonds.
 */
export const parseDataFile = (data: string): MoleculeData => {
  const lines = data.split('\n');
  const atoms: Atom[] = [];
  const bonds: Bond[] = [];
  const masses: Record<number, { mass: number; comment?: string }> = {};
  // Masses rows whose first column is a type label, merged once labels are known
  // keys are type labels from the file: a null-prototype map, so a label like __proto__ cannot reach Object.prototype
  const labelMasses: Record<string, { mass: number; comment?: string }> = Object.create(null);
  // "Atom Type Labels" section: label -> numeric type
  const typeLabels = new Map<string, number>();

  let currentSection: Section = 'none';
  let atomLayoutHint: HintStyle | undefined;
  let ntypes: number | null = null; // from the header line "N atom types"
  let headerStyle: HintStyle | undefined;
  // general triclinic edge vectors and origin, when the header gives them instead of xlo xhi ... lines
  const general: Partial<Record<'avec' | 'bvec' | 'cvec' | 'origin', [number, number, number]>> = {}; // from an "N lines" / "N triangles" / ... header line

  let box: BoxBounds | undefined;

  // The title line (the first line of a data file, read_data.html: "The first line of the data file is always
  // skipped; it typically contains a description of the file") names the units when write_data wrote it.
  const titleLine = lines.find((l) => l.trim() !== '') ?? '';
  const units = /\bunits\s*=\s*([A-Za-z]+)/.exec(titleLine)?.[1];

  // Rows of the current Atoms section, parsed once a single layout for the
  // whole section has been chosen (at the next section header or at EOF).
  const pendingAtomRows: string[][] = [];

  const finalizeAtoms = () => {
    if (pendingAtomRows.length === 0) return;
    let style = atomLayoutHint
      ?? (headerStyle && pendingAtomRows.some((t) => parseAtomRow(t, STYLE_LAYOUTS[headerStyle!], ntypes, typeLabels)) ? headerStyle : undefined)
      ?? chooseSectionLayout(pendingAtomRows, ntypes, typeLabels);
    // A "# style" comment that fits none of the rows is not the file's atom style (a hand-edited comment, or a
    // comment that lists column names): choose the layout from the rows instead of dropping every atom.
    if (atomLayoutHint && !pendingAtomRows.some((t) => parseAtomRow(t, STYLE_LAYOUTS[atomLayoutHint!], null, typeLabels))) {
      style = chooseSectionLayout(pendingAtomRows, ntypes, typeLabels);
    }
    const layout = STYLE_LAYOUTS[style];
    // "N atom types" helps CHOOSE a layout above, but is not enforced on the
    // rows: generated files often declare 1 type and use the atomic number
    // as the type (the bundled C60 example: "1 atom types", type 6), and a
    // viewer should show them rather than drop every atom.
    for (const tokens of pendingAtomRows) {
      const atom = parseAtomRow(tokens, layout, null, typeLabels);
      if (atom) atoms.push(atom); // rows that do not fit are skipped
    }
    pendingAtomRows.length = 0;
  };

  for (let i = 0; i < lines.length; i++) {
    const rawLine = lines[i];
    const line = rawLine.trim();
    if (!line) continue;

    const hashIdx = line.indexOf('#');
    const content = (hashIdx >= 0 ? line.slice(0, hashIdx) : line).trim();
    const comment = hashIdx >= 0 ? line.slice(hashIdx + 1).trim() : undefined;
    if (!content) continue;

    // --- Box bounds (header region, before any section) ---
    const boxMatch = content.match(/^([-+\d.eE]+)\s+([-+\d.eE]+)\s+(xlo|xhi|ylo|yhi|zlo|zhi)\s+(xlo|xhi|ylo|yhi|zlo|zhi)$/);
    if (boxMatch) {
      const lo = parseFloat(boxMatch[1]);
      const hi = parseFloat(boxMatch[2]);
      const axis = boxMatch[3];
      if (Number.isFinite(lo) && Number.isFinite(hi)) {
        box = box ?? { xlo: 0, xhi: 0, ylo: 0, yhi: 0, zlo: 0, zhi: 0 };
        if (axis === 'xlo') { box.xlo = lo; box.xhi = hi; }
        else if (axis === 'ylo') { box.ylo = lo; box.yhi = hi; }
        else if (axis === 'zlo') { box.zlo = lo; box.zhi = hi; }
      }
      continue;
    }

    // --- General triclinic edges (read_data.html: "avec", "bvec", "cvec" and "abc origin" header lines) ---
    const generalMatch = content.match(/^([-+\d.eE]+)\s+([-+\d.eE]+)\s+([-+\d.eE]+)\s+(avec|bvec|cvec|abc\s+origin)$/);
    if (generalMatch) {
      const v: [number, number, number] = [parseFloat(generalMatch[1]), parseFloat(generalMatch[2]), parseFloat(generalMatch[3])];
      if (v.every(Number.isFinite)) {
        // a fixed field per keyword (no property name taken from the file)
        const key = generalMatch[4];
        if (key === 'avec') general.avec = v;
        else if (key === 'bvec') general.bvec = v;
        else if (key === 'cvec') general.cvec = v;
        else general.origin = v;
      }
      continue;
    }

    // --- Triclinic tilt factors ---
    const tiltMatch = content.match(/^([-+\d.eE]+)\s+([-+\d.eE]+)\s+([-+\d.eE]+)\s+xy\s+xz\s+yz$/);
    if (tiltMatch) {
      box = box ?? { xlo: 0, xhi: 0, ylo: 0, yhi: 0, zlo: 0, zhi: 0 };
      box.xy = parseFloat(tiltMatch[1]);
      box.xz = parseFloat(tiltMatch[2]);
      box.yz = parseFloat(tiltMatch[3]);
      continue;
    }

    // --- Header line "N atom types" (needed to validate atom-type columns) ---
    if (currentSection === 'none') {
      // "N ellipsoids", "N lines", "N triangles" and "N bodies" header lines (read_data.html header keywords) belong to
      // atom styles ellipsoid, line, tri and body: they name the style of an Atoms section without a "# style" comment
      const bonus = content.match(/^(\d+)\s+(ellipsoids|lines|triangles|bodies)$/i);
      if (bonus) {
        if (parseInt(bonus[1], 10) > 0) {
          const k = bonus[2].toLowerCase();
          headerStyle = k === 'ellipsoids' ? 'ellipsoid' : k === 'lines' ? 'line' : k === 'triangles' ? 'tri' : 'body';
        }
        continue;
      }
      const ntypesMatch = content.match(/^(\d+)\s+atom\s+types\b/i);
      if (ntypesMatch) {
        ntypes = parseInt(ntypesMatch[1], 10);
        continue;
      }
    }

    // --- Section headers: any line beginning with a letter ---
    // EXCEPT a Masses row whose first column is a type label ("O 15.999"):
    // it also starts with a letter, but its "word number" shape distinguishes
    // it from any section header.
    const massesLabelRow =
      currentSection === 'masses' && /^[A-Za-z]\S*\s+[-+\d.eE]+$/.test(content);
    if (/^[A-Za-z]/.test(content) && !massesLabelRow) {
      finalizeAtoms(); // close out a preceding Atoms section, if any
      if (/^Masses\b/i.test(content)) { currentSection = 'masses'; continue; }
      // Must be tested before "Atoms": "Atom Type Labels" is its own section
      if (/^Atom Type Labels\b/i.test(content)) { currentSection = 'labels'; continue; }
      if (/^Atoms\b/i.test(content)) {
        currentSection = 'atoms';
        // The style hint is the first word after '#' on the Atoms header
        // ("Atoms # dielectric: id mol type ..." in examples/PACKAGES/dielectric carries a colon after the style)
        const hint = comment?.split(/\s+/)[0]?.toLowerCase().replace(/[:;,]+$/, '');
        atomLayoutHint = hint && hint in STYLE_LAYOUTS ? (hint as HintStyle) : undefined;
        continue;
      }
      if (/^Bonds\b/i.test(content)) { currentSection = 'bonds'; continue; }
      currentSection = 'none'; // Velocities, Angles, coeffs, etc. — skip wholesale
      continue;
    }

    // --- Section content ---
    const tokens = content.split(/\s+/);

    if (currentSection === 'masses') {
      if (tokens.length >= 2 && isFloat(tokens[1])) {
        const entry = { mass: parseFloat(tokens[1]), comment };
        if (isInt(tokens[0])) {
          masses[parseInt(tokens[0], 10)] = entry;
        } else {
          // first column may be a type label ("C 12.011")
          labelMasses[tokens[0]] = entry;
        }
      }
    } else if (currentSection === 'labels') {
      // "Atom Type Labels" rows: "N label"
      if (tokens.length >= 2 && isInt(tokens[0]) && tokens[1]) {
        typeLabels.set(tokens[1], parseInt(tokens[0], 10));
      }
    } else if (currentSection === 'atoms') {
      pendingAtomRows.push(tokens);
    } else if (currentSection === 'bonds') {
      if (tokens.length >= 4 && isInt(tokens[0]) && isInt(tokens[1]) && isInt(tokens[2]) && isInt(tokens[3])) {
        bonds.push({
          id: parseInt(tokens[0], 10),
          type: parseInt(tokens[1], 10),
          atom1Id: parseInt(tokens[2], 10),
          atom2Id: parseInt(tokens[3], 10),
        });
      }
    }
  }
  finalizeAtoms(); // Atoms section running to end of file

  // Merge label-keyed Masses rows now that every label is known
  for (const label of Object.keys(labelMasses)) {
    const t = typeLabels.get(label);
    if (t !== undefined && masses[t] === undefined) masses[t] = labelMasses[label];
  }

  // --- A general triclinic box: rotate the atoms into the restricted box the viewer draws (the structure is unchanged)
  if (general.avec && general.bvec && general.cvec) {
    const g = generalTriclinic(general.avec, general.bvec, general.cvec, general.origin ?? [0, 0, 0]);
    if (g) {
      box = g.box;
      for (const a of atoms) [a.x, a.y, a.z] = g.point(a.x, a.y, a.z);
    }
  }

  // --- Extents from the final atoms array (every accepted atom counts) ---
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (const a of atoms) {
    if (a.x < minX) minX = a.x; if (a.x > maxX) maxX = a.x;
    if (a.y < minY) minY = a.y; if (a.y > maxY) maxY = a.y;
    if (a.z < minZ) minZ = a.z; if (a.z > maxZ) maxZ = a.z;
  }

  // --- Atom type metadata ---
  const atomTypes: Record<number, AtomTypeInfo> = {};
  const usedTypes = Array.from(new Set(atoms.map(a => a.type)));
  // inverse of the label map, for element resolution
  const labelByType = new Map<number, string>();
  for (const [label, type] of typeLabels) labelByType.set(type, label);

  // Whether a type's mass may name its element: by the units the title line names, else not when the masses look
  // like lj reduced units
  const massIsAmu = massesAreAmu(units) ?? !looksReducedMasses(Object.values(masses).map((m) => m.mass));

  for (const type of usedTypes) {
    let mass = 0;
    let label = `Type ${type}`;
    let element = 'X';

    const m = masses[type];
    if (m) {
      mass = m.mass;
      const resolved = resolveElementFromMass(m.mass, m.comment, { massIsAmu });
      element = resolved.symbol;
      if (resolved.label) label = resolved.label;
    }

    const typeLabel = labelByType.get(type);
    if (element === 'X' && typeLabel) {
      // A type label that is an element symbol in its own capitalization names this type's element
      // (docs.lammps.org/read_data.html: "type label ... e.g. the LAMMPS
      // input can use type labels to refer to atom types"); "CA" or "ca" is no element
      const bySymbol = getAtomicNumberFromSymbol(typeLabel);
      if (bySymbol && ELEMENT_DATA[bySymbol - 1].symbol === typeLabel) element = typeLabel;
    }

    // Without a mass, a mass comment or an element type label the element stays unknown ('X'): the type number is
    // not an atomic number (a data file numbers its types in the order the input chose; type 2 is not helium)
    if (element !== 'X' && label === `Type ${type}`) {
      const meta = ELEMENT_DATA.find(e => e.symbol === element);
      if (meta) label = `${meta.name} (${meta.symbol})`;
    }
    // the file's own name for the type (Atom Type Labels) is its label, whatever names the element
    if (typeLabel) label = typeLabel;

    let count = 0;
    for (const a of atoms) if (a.type === type) count++;

    atomTypes[type] = { id: type, mass, element, label, count };
  }

  // --- Centering: prefer simulation box center when available ---
  const safeCenter = (() => {
    if (box) {
      // the middle of the cell: for a tilted cell the tilts move it off the middle of xlo..xhi
      return {
        x: (box.xlo + box.xhi + (box.xy ?? 0) + (box.xz ?? 0)) / 2,
        y: (box.ylo + box.yhi + (box.yz ?? 0)) / 2,
        z: (box.zlo + box.zhi) / 2,
      };
    }
    if (atoms.length > 0) {
      return { x: (minX + maxX) / 2, y: (minY + maxY) / 2, z: (minZ + maxZ) / 2 };
    }
    return { x: 0, y: 0, z: 0 };
  })();

  return {
    atoms,
    bonds,
    atomTypes,
    min: { x: minX, y: minY, z: minZ },
    max: { x: maxX, y: maxY, z: maxZ },
    center: safeCenter,
    ...(box ? { box } : {}),
  };
};
