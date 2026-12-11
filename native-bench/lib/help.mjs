// @ts-check
/**
 * Reads what a native LAMMPS build can do from the text it prints for `lmp -h`: its version, MPI library,
 * accelerator packages (GPU, KOKKOS, OPENMP, INTEL), installed packages and style lists.
 *
 * LAMMPS is used as a black box: only its printed help text is read. The sections parsed here are the ones
 * docs.lammps.org/Run_options.html describes for -h: "Print a brief help summary and a list of options compiled
 * into this executable for each LAMMPS style (atom_style, fix, compute, pair_style, bond_style, etc).".
 * Shared by the companion runner (native-bench/runner/lammps-bench.mjs) and the web UI (src/nativeBench/).
 */

/** Style kinds as the help text names its "* X styles" sections, mapped to short keys. */
const SECTION_KEYS = /** @type {const} */ ({
  atom: 'atom', integrate: 'integrate', minimize: 'minimize', pair: 'pair', bond: 'bond', angle: 'angle',
  dihedral: 'dihedral', improper: 'improper', kspace: 'kspace', fix: 'fix', compute: 'compute', region: 'region',
  dump: 'dump', command: 'command',
});

const MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'];

/**
 * A LAMMPS version string such as "7 Feb 2024", "22 Jul 2025" or "2Aug2023" as a sortable number YYYYMMDD,
 * or null when it does not read as one.
 * @param {string} s
 * @returns {number | null}
 */
export const versionNumber = (s) => {
  const m = /(\d{1,2})\s*([A-Za-z]{3})[A-Za-z]*\s*(\d{4})/.exec(s);
  if (!m) return null;
  const mon = MONTHS.indexOf(m[2].toLowerCase());
  if (mon < 0) return null;
  return Number(m[3]) * 10000 + (mon + 1) * 100 + Number(m[1]);
};

/**
 * @typedef {{ api: string[]; precision: string | null; extra: Record<string, string> }} AcceleratorInfo
 * @typedef {{
 *   ok: boolean;
 *   version: string | null;
 *   versionNumber: number | null;
 *   update: string | null;
 *   git: string | null;
 *   os: string | null;
 *   compiler: string | null;
 *   mpi: { standard: string | null; library: string | null; stub: boolean };
 *   accelerators: Record<string, AcceleratorInfo>;
 *   packages: string[];
 *   styles: Record<string, string[]>;
 *   options: string[];
 *   fft: { precision: string | null; engine: string | null; library: string | null };
 *   bigint: string | null;
 *   warnings: string[];
 * }} BuildCapabilities
 */

/**
 * Parses `lmp -h` output.
 * @param {string} text
 * @returns {BuildCapabilities}
 */
export const parseHelp = (text) => {
  const lines = text.replace(/\r\n?/g, '\n').split('\n');
  /** @type {BuildCapabilities} */
  const caps = {
    ok: false, version: null, versionNumber: null, update: null, git: null, os: null, compiler: null,
    mpi: { standard: null, library: null, stub: false }, accelerators: {}, packages: [], styles: {}, options: [],
    fft: { precision: null, engine: null, library: null }, bigint: null, warnings: [],
  };
  for (const k of Object.values(SECTION_KEYS)) caps.styles[k] = [];

  /** @type {'none' | 'packages' | 'styles' | 'options'} */
  let mode = 'none';
  /** @type {string | null} */
  let styleKey = null;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const t = line.trim();
    // "Large-scale Atomic/Molecular Massively Parallel Simulator - 7 Feb 2024 - Update 1"
    const ver = /Massively Parallel Simulator\s*-\s*([^-]+?)\s*(?:-\s*(.+))?$/.exec(t);
    if (ver && caps.version === null) {
      caps.version = ver[1].trim();
      caps.versionNumber = versionNumber(caps.version);
      caps.update = ver[2] ? ver[2].trim() : null;
      caps.ok = true;
      continue;
    }
    const git = /^Git info \((.*)\)/.exec(t);
    if (git) { caps.git = git[1].trim(); continue; }
    if (/^OS:/.test(t)) { caps.os = t.slice(3).trim(); continue; }
    if (/^Compiler:/.test(t)) { caps.compiler = t.slice(9).trim(); continue; }
    // "MPI v3.1: Open MPI v4.1.6, ..." or "MPI v1.0: LAMMPS MPI STUBS for LAMMPS version ..."
    const mpi = /^MPI v([\d.]+):\s*(.*)$/.exec(t);
    if (mpi) {
      caps.mpi.standard = mpi[1];
      caps.mpi.library = mpi[2].trim();
      caps.mpi.stub = /STUBS/i.test(mpi[2]);
      continue;
    }
    // "GPU package API: CUDA", "KOKKOS package precision: double", ...
    const acc = /^([A-Z][A-Z0-9_-]*) package (API|precision):\s*(.*)$/.exec(t);
    if (acc) {
      const info = caps.accelerators[acc[1]] ?? (caps.accelerators[acc[1]] = { api: [], precision: null, extra: {} });
      if (acc[2] === 'API') info.api = acc[3].trim().split(/[\s,]+/).filter(Boolean);
      else info.precision = acc[3].trim().toLowerCase() || null;
      continue;
    }
    // other "Kokkos library version: 4.3.1"-like lines of the accelerator section
    const accExtra = /^(GPU|Kokkos|KOKKOS|INTEL|OpenMP)\b([^:]*):\s*(.+)$/.exec(t);
    if (accExtra && mode === 'none') {
      const pkg = accExtra[1] === 'Kokkos' ? 'KOKKOS' : accExtra[1] === 'OpenMP' ? 'OPENMP' : accExtra[1].toUpperCase();
      const info = caps.accelerators[pkg] ?? (caps.accelerators[pkg] = { api: [], precision: null, extra: {} });
      info.extra[(accExtra[1] + accExtra[2]).trim()] = accExtra[3].trim();
      continue;
    }
    const fft = /^FFT (precision|engine|library)\s*=\s*(.*)$/.exec(t);
    if (fft) { caps.fft[/** @type {'precision'|'engine'|'library'} */ (fft[1])] = fft[2].trim(); continue; }
    const big = /^sizeof\(bigint\):\s*(.*)$/.exec(t);
    if (big) { caps.bigint = big[1].trim(); continue; }
    if (/^List of command[- ]line options/.test(t)) { mode = 'options'; continue; }
    if (/^Installed packages:/.test(t)) { mode = 'packages'; continue; }
    const sec = /^\*\s+(\w+)\s+styles:?\s*$/i.exec(t);
    if (sec) {
      const key = /** @type {Record<string,string>} */ (SECTION_KEYS)[sec[1].toLowerCase()];
      styleKey = key ?? sec[1].toLowerCase();
      if (!caps.styles[styleKey]) caps.styles[styleKey] = [];
      mode = 'styles';
      continue;
    }
    if (mode === 'options') {
      const opt = /^(-[a-z0-9]+)/.exec(t);
      if (opt) caps.options.push(opt[1]);
      else if (t === '' && caps.options.length) mode = 'none';
      continue;
    }
    if (mode === 'packages') {
      if (t === '') { if (caps.packages.length) mode = 'none'; continue; }
      if (/^List of individual style/.test(t)) { mode = 'none'; continue; }
      caps.packages.push(...t.split(/\s+/).filter(Boolean));
      continue;
    }
    if (mode === 'styles' && styleKey) {
      if (t === '') continue;
      if (/^[A-Z]/.test(t) && !/\s{2,}/.test(t) && t.split(/\s+/).length > 3) { mode = 'none'; continue; }
      caps.styles[styleKey].push(...t.split(/\s+/).filter(Boolean));
    }
  }
  if (!caps.ok) caps.warnings.push('No LAMMPS version line found: is this the output of "lmp -h"?');
  if (!caps.packages.length && caps.ok) caps.warnings.push('No "Installed packages" list found.');
  caps.packages = [...new Set(caps.packages)].sort();
  return caps;
};

/**
 * Whether the build has a style of a kind (pair, fix, ...). An empty style list (an older help text that does not
 * print the kind) counts as unknown and returns true, so a plan is not skipped on missing information.
 * @param {BuildCapabilities} caps
 * @param {string} kind
 * @param {string} name
 */
export const hasStyle = (caps, kind, name) => {
  const list = caps.styles[kind];
  if (!list || list.length === 0) return true;
  return list.includes(name);
};

/** GPU-capable KOKKOS back ends, as the help text names them. */
export const KOKKOS_DEVICE_APIS = ['CUDA', 'HIP', 'SYCL', 'OpenMPTarget'];
/** Host KOKKOS back ends that run threads. */
export const KOKKOS_THREAD_APIS = ['OpenMP', 'Threads', 'pthreads'];

/**
 * One line per accelerator, for display: "GPU (CUDA, mixed precision)".
 * @param {BuildCapabilities} caps
 * @returns {string[]}
 */
export const describeAccelerators = (caps) =>
  Object.entries(caps.accelerators).map(([pkg, a]) => {
    const bits = [];
    if (a.api.length) bits.push(a.api.join('/'));
    if (a.precision) bits.push(`${a.precision} precision`);
    return bits.length ? `${pkg} (${bits.join(', ')})` : pkg;
  });
