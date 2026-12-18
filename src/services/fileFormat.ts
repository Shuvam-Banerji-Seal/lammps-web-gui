import { FileFormat } from '../types';

/*
 * File-format detection by name and by content, kept apart from the parsers (fileParser.ts) so that the viewer can
 * detect a format without loading every parser into the initial bundle (they run in the parser worker).
 */

/**
 * Detects file format from filename extension.
 */
export const detectFileFormat = (filename: string): FileFormat => {
  const ext = filename.toLowerCase().split('.').pop() || '';
  switch (ext) {
    case 'xyz':
      return 'xyz';
    case 'pdb':
    case 'ent':
      return 'pdb';
    case 'cif':
    case 'mmcif':
      return 'cif';
    case 'lammpstrj':
    case 'dump':
      return 'lammpsdump';
    case 'data':
    case 'lammps':
    case 'lmp':
    case 'txt':
    default:
      return 'lammps';
  }
};

/**
 * Detects file format from content heuristics (used when the user pastes
 * data or uploads a generic extension like .txt).
 */
export const detectFormatFromContent = (content: string): FileFormat => {
  const lines = content.trim().split('\n');
  if (lines.length === 0) return 'lammps';

  // CIF: data_ block or _atom_site / _cell tags
  for (const line of lines.slice(0, 80)) {
    const t = line.trim();
    if (/^data_/i.test(t) || /^_atom_site/i.test(t) || /^_cell_length/i.test(t)) {
      return 'cif';
    }
  }

  // PDB: look for ATOM or HETATM records
  for (const line of lines.slice(0, 50)) {
    if (/^(ATOM|HETATM|HEADER|CRYST1|COMPND)/.test(line)) {
      return 'pdb';
    }
  }

  // XYZ: first line is a number (atom count), third line "Species X Y Z". The species is an element symbol, a longer
  // name or type label ("OW", "HW1", "CA"), or, in a LAMMPS dump xyz written without dump_modify element, the atom's
  // TYPE number (docs.lammps.org/dump.html: the xyz style writes "atom type" unless dump_modify element is used).
  const firstLine = lines[0].trim();
  if (/^\d+$/.test(firstLine) && lines.length >= 3) {
    const thirdLine = lines[2].trim();
    const num = String.raw`[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?`;
    if (new RegExp(String.raw`^([A-Za-z][\w+\-]*|\d+)\s+${num}\s+${num}\s+${num}(\s|$)`).test(thirdLine)) {
      return 'xyz';
    }
  }

  // LAMMPS dump yaml (one "---" document per snapshot with natoms and keywords) and dump cfg (extended CFG, AtomEye):
  // read by the dump parser, which rewrites them as a text dump
  if (lines[0].trim() === '---' && /^natoms:\s*\d+/m.test(content.slice(0, 4000)) && /^keywords:\s*\[/m.test(content.slice(0, 4000))) {
    return 'lammpsdump';
  }
  if (/^Number of particles\s*=\s*\d+/.test(firstLine)) return 'lammpsdump';

  // LAMMPS dump: ITEM: blocks
  for (const line of lines.slice(0, 20)) {
    if (/^ITEM:\s+TIMESTEP/.test(line.trim())) return 'lammpsdump';
  }

  // LAMMPS: header keywords
  for (const line of lines.slice(0, 40)) {
    if (/\b(atoms|bonds|atom types|bond types|xlo xhi|Atoms\s*#)\b/i.test(line)) {
      return 'lammps';
    }
  }

  return 'lammps';
};

/** Extensions whose format is trusted from the name; any other extension (.txt, .atom, dump.melt, traj.1000) is sniffed. */
export const KNOWN_STRUCTURE_EXTENSIONS: ReadonlySet<string> = new Set([
  'xyz', 'pdb', 'ent', 'cif', 'mmcif', 'lammpstrj', 'dump', 'data', 'lammps', 'lmp',
]);

/** Extensions read by their content (chooseUploadFormat sniffs them): plain text, and dump yaml and dump cfg files. */
export const SNIFFED_STRUCTURE_EXTENSIONS: readonly string[] = ['txt', 'yaml', 'yml', 'cfg'];

/**
 * The `accept` list of the Structure Viewer's file picker: every extension the viewer reads by name or by content,
 * and `.gz` (a gzipped file opens under its name without .gz). Drag and drop takes any name; this keeps the picker in
 * step with it for the documented extensions.
 */
export const VIEWER_FILE_ACCEPT: string = [...KNOWN_STRUCTURE_EXTENSIONS, ...SNIFFED_STRUCTURE_EXTENSIONS, 'gz']
  .map((e) => `.${e}`)
  .join(',');

/**
 * Format for a file: trusted structure extensions keep their extension mapping; a generic (.txt) or unknown extension
 * is sniffed from the content, so a plain-text XYZ file or a dump named dump.melt is not forced through the LAMMPS
 * data-file parser.
 */
export const chooseUploadFormat = (filename: string, content: string): FileFormat => {
  const ext = filename.toLowerCase().split('.').pop() ?? '';
  if (ext !== '' && KNOWN_STRUCTURE_EXTENSIONS.has(ext)) return detectFileFormat(filename);
  return detectFormatFromContent(content);
};
