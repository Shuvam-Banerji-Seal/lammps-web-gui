import { describe, expect, it } from 'vitest';
import { EngineHost } from '../src/engine/host';
import type { FromEngine, ToEngine } from '../src/engine/protocol';
import type { EngineEvent } from '../src/engine/types';
import { upAxisOf } from '../src/engine/view';

/*
 * The notebook's 3D view says "Run a cell with create_atoms to see the system here". The engine sends pictures during a
 * run; a cell that only makes or moves atoms gets one at its end (marked still: shown, not recorded in the trajectory).
 */
type Frame = Extract<EngineEvent, { kind: 'frame' }>;
const BOX = 'units lj\nlattice fcc 0.8442\nregion box block 0 3 0 3 0 3\ncreate_box 1 box\n';
const RUN = 'mass 1 1.0\nvelocity all create 1.0 87287 loop geom\npair_style lj/cut 2.5\npair_coeff 1 1 1.0 1.0 2.5\nfix 1 all nve\nrun 10\n';

const cells = async (texts: string[], frameEvery = 5): Promise<Frame[][]> => {
  const out: FromEngine[] = [];
  const h = new EngineHost((m) => out.push(m));
  const send = (m: ToEngine) => h.handle(m);
  await send({ type: 'reset', backend: 'cpu', threads: 1, frameEvery, frameVelocities: true });
  for (let i = 0; i < texts.length; i++) await send({ type: 'exec', id: i + 1, text: texts[i], firstLine: 1 });
  return texts.map((_, i) => out.filter((m): m is Extract<FromEngine, { type: 'event' }> => m.type === 'event' && m.id === i + 1).map((m) => m.event).filter((e): e is Frame => e.kind === 'frame'));
};

describe('the picture of a cell without a run', () => {
  it('shows new atoms at the end of the cell, before masses or a run', async () => {
    const [a] = await cells([`${BOX}create_atoms 1 box\n`]);
    expect(a.map((f) => [f.still, f.x.length / 3, f.step])).toEqual([[true, 108, 0]]);
  });

  it('is sent once: not for a cell that changes no atoms, nor after a run, which ends with a frame of its own', async () => {
    const [, b, c, d] = await cells([`${BOX}create_atoms 1 box\n`, 'variable x equal 2\n', RUN, 'thermo 10\n']);
    expect(b).toEqual([]);
    expect(c.length).toBeGreaterThan(1);
    expect(c.every((f) => f.still === undefined)).toBe(true);
    expect(d).toEqual([]);
  });

  it('follows moved and deleted atoms, and a cell that stops at an error', async () => {
    const [, b, c, d] = await cells([`${BOX}create_atoms 1 box\n${RUN}`, 'displace_atoms all move 0.1 0 0 units box\n', 'group half id <= 50\ndelete_atoms group half compress no\n', 'displace_atoms all move 0.1 0 0 units box\npair_style nonsense\n']);
    expect(b.map((f) => f.still)).toEqual([true]);
    expect(c.map((f) => [f.still, f.x.length / 3])).toEqual([[true, 58]]);
    expect(d.map((f) => f.still)).toEqual([true]);
  });

  it('is not made for an empty box, nor in a session without a 3D view', async () => {
    expect(await cells([BOX])).toEqual([[]]);
    expect(await cells([`${BOX}create_atoms 1 box\n`], 0)).toEqual([[]]);
  });
});

describe('the axis that points up in the notebook view', () => {
  it('is z for slabs and grains on a floor, y for bulk systems, clusters and 2d systems', () => {
    const up = (a: boolean, b: boolean, c: boolean, dims = 3) => upAxisOf({ periodic: [a, b, c] }, dims);
    expect(up(true, true, false)).toBe('z');
    expect([up(true, true, true), up(false, false, false), up(true, false, false), up(true, true, false, 2)]).toEqual(['y', 'y', 'y', 'y']);
  });
});
