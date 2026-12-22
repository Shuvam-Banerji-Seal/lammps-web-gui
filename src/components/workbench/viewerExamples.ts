import type { CameraPreset, FileFormat, MoleculeData, VisualizationConfig } from '../../types';
import { defaultTypeColor } from '../../services/elementTypes';

/**
 * The example gallery of the Structure Viewer: files of public/examples, each with the view that shows it best. How the
 * files are made, and where the downloaded ones come from: scripts/viewer-examples/README.md. A link opens one:
 * ?module=viewer&example=<id>.
 */
export interface ViewerExample {
  id: string;
  title: string;
  /** What it shows and what to try, in the panel under the gallery. */
  text: string;
  /** Where the structure or the input comes from. */
  source: string;
  group: 'simulation' | 'biomolecule' | 'material';
  file: string;
  format: FileFormat;
  atoms: number;
  frames: number;
  /** View settings the example brings; the user's own come back with the next file. */
  view: Partial<VisualizationConfig>;
  /** Colours by type number, where the elements' colours would not tell the parts apart. */
  colors?: Record<number, string>;
  camera?: CameraPreset;
  /** Turns slowly (default); off for flat systems and running trajectories. */
  rotate?: boolean;
  /** Playback speed; a trajectory starts playing when it is given. */
  fps?: number;
}

export const EXAMPLE_GROUPS: { id: ViewerExample['group']; label: string }[] = [
  { id: 'simulation', label: 'Simulations' },
  { id: 'biomolecule', label: 'Biomolecules' },
  { id: 'material', label: 'Materials' },
];

export const DEFAULT_EXAMPLE = 'c60';

export const EXAMPLES: ViewerExample[] = [
  {
    id: 'crack', title: 'Crack in a solid', group: 'simulation', file: 'examples/crack.lammpstrj', format: 'lammpsdump', atoms: 4423, frames: 41,
    text: 'A flat crystal with a notch on the left is pulled apart from above and below. Colour is speed: watch the sound waves run ahead of the crack tip and reflect from the edges.',
    source: 'LAMMPS example "crack", smaller box',
    view: { visualizationMode: 'space-fill', colorBy: 'speed', colorMap: 'inferno', colorAuto: false, colorMin: 0, colorMax: 1.2, showBox: false, shadowsEnabled: false },
    camera: 'front', rotate: false, fps: 10,
  },
  {
    id: 'pour', title: 'Pouring grains', group: 'simulation', file: 'examples/pour.lammpstrj', format: 'lammpsdump', atoms: 2500, frames: 42,
    text: 'Grains with friction are dropped into a box and settle under gravity. Colour is speed: the falling stream is bright, the pile at rest is dark. The number of atoms grows from frame to frame.',
    source: 'LAMMPS example "pour", without its chute',
    view: { visualizationMode: 'space-fill', colorBy: 'speed', colorMap: 'plasma', colorAuto: false, colorMin: 0, colorMax: 5, showBox: true, upAxis: 'z' },
    rotate: false, fps: 10,
  },
  {
    id: 'micelle', title: 'Micelles forming', group: 'simulation', file: 'examples/micelle.lammpstrj', format: 'lammpsdump', atoms: 1200, frames: 51,
    text: 'Surfactants with a water-loving head (blue) and an oily tail (gold) in a 2D solvent (grey). They start scattered and gather into micelles, tails inside.',
    source: 'LAMMPS example "micelle", run 200,000 steps',
    view: { visualizationMode: 'flat', colorBy: 'type', showBox: true, shadowsEnabled: false, typeRadii: { 1: 0.45, 2: 1, 3: 0.9, 4: 0.9 } },
    colors: { 1: '#9aa4b2', 2: '#2f7de1', 3: '#e0a526', 4: '#c98512' }, camera: 'front', rotate: false, fps: 10,
  },
  {
    id: 'nanoparticle', title: 'Melting gold particle', group: 'simulation', file: 'examples/nanoparticle.lammpstrj', format: 'lammpsdump', atoms: 807, frames: 51,
    text: 'A gold nanocrystal is heated from 300 to 1500 K. Its corners round off, and near 1050 K the whole particle turns liquid. A large piece of gold melts at 1337 K.',
    source: 'Embedded-atom potential Au_u3.eam (Foiles, Baskes and Daw, 1986)',
    view: { visualizationMode: 'space-fill', materialType: 'metallic', envLighting: true, colorBy: 'type', showBonds: false, showBox: false },
    fps: 10,
  },
  {
    id: 'melt', title: 'Lennard-Jones melt', group: 'simulation', file: 'examples/melt.lammpstrj', format: 'lammpsdump', atoms: 500, frames: 51,
    text: 'The classic first LAMMPS run: a crystal melts into a liquid. Open the Analysis tab for its radial distribution function, mean squared displacement and speeds.',
    source: 'LAMMPS example "melt" with 500 atoms',
    view: { visualizationMode: 'space-fill', colorBy: 'speed', colorMap: 'viridis', colorAuto: false, colorMin: 0, colorMax: 4, showBox: true, atomScale: 0.6 },
    rotate: false, fps: 10,
  },
  {
    id: 'myoglobin', title: 'Myoglobin', group: 'biomolecule', file: 'examples/1mbn.pdb', format: 'pdb', atoms: 1260, frames: 1,
    text: 'The first protein whose structure was solved, by John Kendrew in 1958. Colour follows the chain from start (blue) to end (red); the flat ring inside is the heme that binds oxygen.',
    source: 'Protein Data Bank entry 1MBN',
    view: { visualizationMode: 'licorice', colorBy: 'id', colorMap: 'turbo', colorAuto: true, showBox: false },
  },
  {
    id: 'dna', title: 'DNA double helix', group: 'biomolecule', file: 'examples/1bna.pdb', format: 'pdb', atoms: 566, frames: 1,
    text: 'Twelve base pairs of B-DNA: the first crystal structure to show a full turn of the double helix (1981). The loose oxygens are water molecules bound to the crystal.',
    source: 'Protein Data Bank entry 1BNA',
    view: { visualizationMode: 'ball-and-stick', colorBy: 'type', showBox: false, upAxis: 'z' },
    camera: 'front',
  },
  {
    id: 'rhodopsin', title: 'Rhodopsin in a membrane', group: 'biomolecule', file: 'examples/rhodopsin.data', format: 'lammps', atoms: 32000, frames: 1,
    text: 'The light receptor of the eye (teal) with its retinal (red) in a lipid bilayer (gold tails, orange heads) between two layers of water. This is the system of the LAMMPS rhodopsin benchmark, 32,000 atoms.',
    source: 'LAMMPS example data file data.rhodo',
    view: { visualizationMode: 'space-fill', colorBy: 'type', showBox: false, showBonds: false, shadowsEnabled: false, upAxis: 'z', typeRadii: { 1: 1.2, 2: 1.2, 3: 1.2, 4: 1.2, 5: 1.2, 6: 1.6, 7: 1.6, 8: 1.4, 10: 0.7, 12: 0.4, 13: 0.3, 14: 0.4, 15: 0.3 } },
    colors: {
      1: '#0f8f86', 2: '#0f8f86', 3: '#14a99e', 4: '#1fc2b5', 5: '#7be0d7', 6: '#e11d48', 7: '#e11d48', 8: '#f0587a',
      9: '#ea580c', 10: '#f08030', 11: '#ea580c', 12: '#d9a520', 13: '#ecca6a', 14: '#5b9bd5', 15: '#b9d5ee', 16: '#7c3aed', 17: '#16a34a',
    },
    camera: 'front', rotate: false,
  },
  {
    id: 'c60', title: 'Buckminsterfullerene', group: 'material', file: 'c60.data', format: 'lammps', atoms: 60, frames: 1,
    text: 'C60: sixty carbon atoms in twelve pentagons and twenty hexagons, the shape of a football.',
    source: 'Built for this site; LAMMPS data file with bonds',
    view: {},
  },
  {
    id: 'peapod', title: 'Nanotube peapod', group: 'material', file: 'examples/peapod.data', format: 'lammps', atoms: 1320, frames: 1,
    text: 'Six C60 molecules inside a (10,10) carbon nanotube, a real material first seen in 1998. The balls sit 3.3 Å from the wall, the distance between the layers of graphite.',
    source: 'Built for this site; LAMMPS data file with bonds',
    view: { visualizationMode: 'ball-and-stick', colorBy: 'type', showBox: false, typeRadii: { 1: 0.45, 2: 1.15 } },
    colors: { 1: '#64748b', 2: '#f59e0b' },
  },
  {
    id: 'graphene', title: 'Twisted bilayer graphene', group: 'material', file: 'examples/graphene.xyz', format: 'xyz', atoms: 4572, frames: 1,
    text: 'Two sheets of carbon turned by 5.09° make a moiré pattern far larger than the honeycomb itself. Turned by about 1.1° and cooled, such a bilayer can become a superconductor.',
    source: 'Built for this site; commensurate cell of 508 atoms, 3 × 3',
    view: { visualizationMode: 'lines', colorBy: 'z', colorMap: 'coolwarm', colorAuto: true, showBox: false },
    camera: 'front', rotate: false,
  },
  {
    id: 'mof5', title: 'Metal-organic framework', group: 'material', file: 'examples/mof-5.cif', format: 'cif', atoms: 424, frames: 1,
    text: 'MOF-5: zinc oxide corners joined by carbon rings around large empty cages. One gram has an inner surface of a few thousand square metres, which makes such crystals sponges for gases.',
    source: 'Crystallography Open Database entry 1516287',
    view: { visualizationMode: 'ball-and-stick', colorBy: 'type', showBox: true },
    camera: 'front',
  },
  {
    id: 'quartz', title: 'Quartz', group: 'material', file: 'examples/quartz-supercell.cif', format: 'cif', atoms: 432, frames: 1,
    text: 'α-quartz, 4 × 4 × 3 unit cells. Every silicon has four oxygens. This view looks along the c axis, into the open six-sided channels.',
    source: 'Levien, Prewitt and Weidner, Am. Mineral. 65, 920 (1980)',
    view: { visualizationMode: 'ball-and-stick', colorBy: 'type', showBox: true },
    camera: 'front', rotate: false,
  },
  {
    id: 'ice', title: 'Ice', group: 'material', file: 'examples/ice_ih.cif', format: 'cif', atoms: 288, frames: 1,
    text: 'Hexagonal ice, the ice of snowflakes. Each molecule holds four neighbours, which leaves the channels that make ice lighter than water.',
    source: 'Built for this site (proton-ordered cell); see scripts/examples',
    view: { visualizationMode: 'ball-and-stick', colorBy: 'type', showBox: true },
    camera: 'front',
  },
];

export const exampleById = (id: string | null | undefined): ViewerExample | undefined => EXAMPLES.find((e) => e.id === id);

export const EXAMPLE_PARAM = 'example';

/** The example a location asks for (?example=<id>). */
export const exampleFromSearch = (search: string): ViewerExample | undefined => {
  try { return exampleById(new URLSearchParams(search).get(EXAMPLE_PARAM)); } catch { return undefined; }
};

/** What an example changed in the view: its settings, and the user's before it. */
export interface ExampleView {
  applied: Partial<VisualizationConfig>;
  before: Partial<VisualizationConfig>;
}

const same = (a: unknown, b: unknown): boolean => a === b || JSON.stringify(a) === JSON.stringify(b);

/**
 * The view without the example's settings: each one that still has the example's value goes back to the user's, and one
 * that the user has changed since stays.
 */
export const withoutExampleView = (view: VisualizationConfig, example: ExampleView | null): VisualizationConfig => {
  if (!example) return view;
  const out = { ...view } as Record<string, unknown>;
  for (const key of Object.keys(example.applied) as (keyof VisualizationConfig)[]) {
    if (!same(view[key], example.applied[key])) continue;
    if (example.before[key] === undefined) delete out[key]; else out[key] = example.before[key];
  }
  return out as unknown as VisualizationConfig;
};

/** The view with an example's settings, and what to undo later. `view` is the user's own (withoutExampleView). */
export const withExampleView = (view: VisualizationConfig, example: ViewerExample): { view: VisualizationConfig; change: ExampleView } => {
  // sizes by type number belong to a structure: an example without any shows its types at their own size
  const applied: Partial<VisualizationConfig> = { ...example.view, typeRadii: example.view.typeRadii ?? {} };
  const before: Partial<VisualizationConfig> = {};
  for (const key of Object.keys(applied) as (keyof VisualizationConfig)[]) (before as Record<string, unknown>)[key] = view[key];
  return { view: { ...view, ...applied }, change: { applied, before } };
};

/** Rotation and playback speed, which an example sets too. */
export interface Motion { rotate: boolean; fps: number }

/** The motion without an example's: each part that still has the example's value goes back to the user's. */
export const motionWithoutExample = (now: Motion, change: { applied: Motion; before: Motion } | null): Motion => (change ? {
  rotate: now.rotate === change.applied.rotate ? change.before.rotate : now.rotate,
  fps: now.fps === change.applied.fps ? change.before.fps : now.fps,
} : now);

/** The type colours of an example: its own, else those of the elements. */
export const exampleColors = (example: ViewerExample, types: MoleculeData['atomTypes']): Record<number, string> => {
  const out: Record<number, string> = {};
  for (const t of Object.values(types)) out[t.id] = example.colors?.[t.id] ?? defaultTypeColor(types, t.id);
  return out;
};
