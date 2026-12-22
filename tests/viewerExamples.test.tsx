/**
 * The example gallery of the Structure Viewer (src/components/workbench/viewerExamples.ts): every file is there, parses and
 * is what its card says, and an example's view comes and goes without touching the user's own.
 */
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { describe, expect, it, vi } from 'vitest';
import ViewerExamples from '../src/components/workbench/ViewerExamples';
import {
  EXAMPLE_GROUPS, EXAMPLES, exampleById, exampleColors, exampleFromSearch, motionWithoutExample, withExampleView, withoutExampleView,
} from '../src/components/workbench/viewerExamples';
import { emitCameraCommand, onCameraCommand, presetDirection } from '../src/services/cameraBus';
import { parseFile } from '../src/services/fileParser';
import { decodeViewState, encodeViewState } from '../src/services/viewState';
import type { MoleculeData, VisualizationConfig } from '../src/types';

(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const PUBLIC = join(__dirname, '..', 'public');
const parsed = new Map<string, MoleculeData>();
const load = (id: string): MoleculeData => {
  const e = exampleById(id)!;
  if (!parsed.has(id)) parsed.set(id, parseFile(readFileSync(join(PUBLIC, e.file), 'utf8'), e.format));
  return parsed.get(id)!;
};
const own: VisualizationConfig = {
  atomScale: 1, bondScale: 1, materialType: 'plastic', backgroundColor: '#151515', showBonds: true, customColors: {}, visualizationMode: 'licorice',
  lightingPreset: 'lab', showBox: true, showAxes: false, showLabels: false, shadowsEnabled: true, autoRotateSpeed: 0.5, fov: 40, colorBy: 'charge', colorMap: 'viridis', typeRadii: { 1: 2 },
};

describe('the example files', () => {
  it.each(EXAMPLES.map((e) => [e.id]))('%s is what its card says', (id) => {
    const e = exampleById(id)!, d = load(id);
    expect(Math.max(d.atoms.length, ...(d.frames ?? []).map((f) => f.atoms.length))).toBe(e.atoms);
    expect(d.frames?.length ?? 1).toBe(e.frames);
    const types = Object.keys(d.atomTypes).map(Number);
    for (const t of [...Object.keys(e.colors ?? {}), ...Object.keys(e.view.typeRadii ?? {})].map(Number)) expect(types).toContain(t);
    expect(Object.values(exampleColors(e, d.atomTypes)).every((c) => /^#[0-9a-f]{6}$/i.test(c))).toBe(true);
    if (e.view.colorBy === 'speed') expect(d.atoms.every((a) => a.vx !== undefined && a.vy !== undefined)).toBe(true);
    // a setting out of range, or unknown, would not survive the share link
    const link = decodeViewState(encodeViewState({ ...own, ...e.view }))!;
    for (const [k, v] of Object.entries(e.view)) expect(link[k as keyof VisualizationConfig], k).toEqual(v);
    expect(existsSync(join(PUBLIC, 'examples', 'thumbs', `${id}.webp`))).toBe(true);
    // about what a slow connection takes in a few seconds, once compressed
    expect(statSync(join(PUBLIC, e.file)).size).toBeLessThan(6e6);
  });

  it('ids are unique, every group has examples, and no picture is left over', () => {
    expect(new Set(EXAMPLES.map((e) => e.id)).size).toBe(EXAMPLES.length);
    for (const g of EXAMPLE_GROUPS) expect(EXAMPLES.some((e) => e.group === g.id)).toBe(true);
    expect(readdirSync(join(PUBLIC, 'examples', 'thumbs')).sort()).toEqual(EXAMPLES.map((e) => `${e.id}.webp`).sort());
  });

  it('show what their captions say', () => {
    const count = (d: MoleculeData, label: RegExp) => Object.values(d.atomTypes).filter((t) => label.test(t.label)).reduce((n, t) => n + t.count, 0);
    // DOPC is C44 H84 N O8 P: 99 lipids; retinal and its nitrogen: 20 heavy atoms and hydrogens in 3 types
    const rho = load('rhodopsin');
    expect(count(rho, /^P-Lipid/)).toBe(99);
    expect(count(rho, /^C-Lipid/)).toBe(99 * 44);
    expect(count(rho, /^O-Water/) * 2).toBe(count(rho, /^H-Water/));
    // six C60 in the tube, three bonds per carbon but for those cut at the ends of the cell
    const pea = load('peapod');
    expect(new Set(pea.atoms.filter((a) => a.type === 2).map((a) => a.molId)).size).toBe(6);
    // two sheets, 3.35 A apart
    expect([...new Set(load('graphene').atoms.map((a) => a.z))].sort()).toEqual([0, 3.35]);
    // Zn4O(C8H4O4)3, eight times per cell
    expect(Object.values(load('mof5').atomTypes).map((t) => `${t.element}${t.count}`).sort()).toEqual(['C192', 'H96', 'O104', 'Zn32']);
    // the notch opens: the two halves of the crack move apart
    const crack = load('crack').frames!;
    const height = (f: (typeof crack)[number]) => { let lo = Infinity, hi = -Infinity; for (const a of f.atoms) { lo = Math.min(lo, a.y); hi = Math.max(hi, a.y); } return hi - lo; };
    expect(height(crack[40])).toBeGreaterThan(height(crack[0]) + 5);
    // the grains rest on the floor z = 0
    const last = load('pour').frames!.at(-1)!.atoms;
    expect(last).toHaveLength(2500);
    expect(last.filter((a) => a.z < 0.3)).toHaveLength(0);
  });
});

describe('the view of an example', () => {
  const crack = exampleById('crack')!, melt = exampleById('melt')!;

  it('comes with it and goes with the next file', () => {
    const { view, change } = withExampleView(own, crack);
    expect(view).toMatchObject({ visualizationMode: 'space-fill', colorBy: 'speed', showBox: false, typeRadii: {}, materialType: 'plastic' });
    expect(withoutExampleView(view, change)).toEqual(own);
  });

  it('leaves alone what the user changed meanwhile', () => {
    const { view, change } = withExampleView(own, crack);
    expect(withoutExampleView({ ...view, colorMap: 'turbo', fov: 60 }, change)).toEqual({ ...own, colorMap: 'turbo', fov: 60 });
  });

  it('does not pile up from one example to the next', () => {
    const first = withExampleView(own, crack);
    const second = withExampleView(withoutExampleView(first.view, first.change), melt);
    expect(withoutExampleView(second.view, second.change)).toEqual(own);
  });

  it('gives rotation and playback speed back too', () => {
    const change = { applied: { rotate: false, fps: 10 }, before: { rotate: true, fps: 30 } };
    expect(motionWithoutExample({ rotate: false, fps: 10 }, change)).toEqual({ rotate: true, fps: 30 });
    expect(motionWithoutExample({ rotate: false, fps: 5 }, change)).toEqual({ rotate: true, fps: 5 });
    expect(motionWithoutExample({ rotate: true, fps: 5 }, null)).toEqual({ rotate: true, fps: 5 });
  });

  it('is opened by a link', () => {
    expect(exampleFromSearch('?module=viewer&example=dna')?.id).toBe('dna');
    expect(exampleFromSearch('?example=nope')).toBeUndefined();
    expect(exampleFromSearch('')).toBeUndefined();
  });
});

describe('the gallery', () => {
  const ct = { header: '', muted: '', card: '', accentText: '' };

  it('has a card per example, tells about the one on screen and opens the others', async () => {
    const onLoad = vi.fn();
    const box = document.body.appendChild(document.createElement('div')), root = createRoot(box);
    await act(async () => root.render(<ViewerExamples ct={ct} dark current="dna" loading="crack" onLoad={onLoad} />));
    const cards = [...box.querySelectorAll('button')];
    expect(cards).toHaveLength(EXAMPLES.length);
    expect(box.textContent).toContain(exampleById('dna')!.text);
    expect(cards.filter((c) => c.getAttribute('aria-current') === 'true').map((c) => c.textContent)).toEqual(['DNA double helix566 atoms']);
    const crack = cards.find((c) => c.textContent!.startsWith('Crack in a solid'))!;
    expect(crack.getAttribute('aria-busy')).toBe('true');
    await act(async () => crack.click());
    expect(onLoad).toHaveBeenCalledWith(exampleById('crack'));
    await act(async () => root.unmount());
    box.remove();
  });
});

describe('the camera', () => {
  it('keeps a view that is asked for before the scene is there', () => {
    emitCameraCommand({ type: 'preset', preset: 'top' });
    const got: string[] = [];
    const off = onCameraCommand((c) => got.push(c.type === 'preset' ? c.preset : c.type));
    expect(got).toEqual(['top']);
    off();
    const off2 = onCameraCommand((c) => got.push(c.type));
    expect(got).toEqual(['top']);
    off2();
  });

  it('turns the named views with the up axis', () => {
    expect(presetDirection('front', 'y')).toEqual([0, 0, 1]);
    // z up: the front view looks along +y, the top view down z
    expect(presetDirection('front', 'z').map((v) => v + 0)).toEqual([0, -1, 0]);
    expect(presetDirection('top', 'z')[2]).toBe(1);
    expect(presetDirection('right', 'z').map((v) => v + 0)).toEqual([1, 0, 0]);
  });
});
