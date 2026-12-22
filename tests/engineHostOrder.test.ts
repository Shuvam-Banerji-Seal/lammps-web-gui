import { describe, expect, it } from 'vitest';
import { EngineHost } from '../src/engine/host';
import type { FromEngine, ToEngine } from '../src/engine/protocol';

/*
 * The engine host gets its messages from a worker's onmessage, which does not wait for the one before: the notebook
 * sends the first cell while the session it asked for is still being made (the device probe asks for the GPU adapter
 * and may measure the cores). The host must take reset, backend and exec in the order they were sent.
 */
const MELT = `units lj
lattice fcc 0.8442
region box block 0 3 0 3 0 3
create_box 1 box
create_atoms 1 box
mass 1 1.0
velocity all create 3.0 87287 loop geom
pair_style lj/cut 2.5
pair_coeff 1 1 1.0 1.0 2.5
fix 1 all nve
`;

const host = () => {
  const out: FromEngine[] = [];
  const h = new EngineHost((m) => out.push(m));
  /** Sends as a worker does: every message handled at once, none awaited. */
  const send = (...ms: ToEngine[]) => Promise.all(ms.map((m) => h.handle(m)));
  const ready = () => out.filter((m): m is Extract<FromEngine, { type: 'ready' }> => m.type === 'ready');
  const finished = () => out.filter((m): m is Extract<FromEngine, { type: 'finished' }> => m.type === 'finished');
  const events = (id: number) => out.filter((m): m is Extract<FromEngine, { type: 'event' }> => m.type === 'event' && m.id === id).map((m) => m.event);
  return { h, out, send, ready, finished, events };
};

describe('the engine host takes its messages in order', () => {
  it('runs a cell sent while the session is being made in that session', async () => {
    const t = host();
    await t.send(
      { type: 'reset', backend: 'cpu', threads: 1, frameEvery: 5, frameVelocities: true, partitions: 2 },
      { type: 'exec', id: 1, text: `${MELT}variable w world a b\nprint "replica $w"\nrun 10\n`, firstLine: 1 },
    );
    expect(t.ready().map((r) => r.partitions)).toEqual([2]);
    expect(t.finished()).toEqual([{ type: 'finished', id: 1, ok: true, cancelled: false }]);
    // the frames the reset asked for, with velocities
    const frames = t.events(1).filter((e) => e.kind === 'frame');
    expect(frames.length).toBeGreaterThan(1);
    expect((frames[0] as { v?: Float64Array }).v).toBeDefined();
  });

  it('runs two cells one after the other, on one system', async () => {
    const t = host();
    await t.send(
      { type: 'reset', backend: 'cpu', threads: 1, frameEvery: 0 },
      { type: 'exec', id: 1, text: `${MELT}run 20\n`, firstLine: 1 },
      { type: 'exec', id: 2, text: 'run 5\n', firstLine: 1 },
    );
    expect(t.finished().map((f) => [f.id, f.ok])).toEqual([[1, true], [2, true]]);
    const rows = t.events(2).filter((e) => e.kind === 'thermo') as unknown as { row: { step: number } }[];
    expect(rows.at(-1)!.row.step).toBe(25);
  });

  it('a backend change waits for the run before it', async () => {
    const t = host();
    await t.send(
      { type: 'reset', backend: 'cpu', threads: 1, frameEvery: 0 },
      { type: 'exec', id: 1, text: `${MELT}run 20\n`, firstLine: 1 },
      { type: 'backend', backend: 'cpu', threads: 1 },
    );
    const order = t.out.filter((m) => m.type !== 'event' && m.type !== 'file').map((m) => m.type);
    expect(order).toEqual(['ready', 'finished', 'ready']);
  });

  it('a reset stops the run before it instead of waiting for its last step', async () => {
    const t = host();
    const all = t.send(
      { type: 'reset', backend: 'cpu', threads: 1, frameEvery: 0 },
      { type: 'exec', id: 1, text: `${MELT}run 100000000\n`, firstLine: 1 },
    );
    while (!t.events(1).some((e) => e.kind === 'thermo')) await new Promise((r) => setTimeout(r, 5));
    await t.send({ type: 'reset', backend: 'cpu', threads: 1, frameEvery: 0 }, { type: 'exec', id: 2, text: 'variable a equal 1\nprint "new $a"\n', firstLine: 1 });
    await all;
    expect(t.finished().map((f) => [f.id, f.ok, f.cancelled])).toEqual([[1, false, true], [2, true, false]]);
    expect(t.ready().length).toBe(2);
  });

  it('a stop reaches a cell that has not started yet', async () => {
    const t = host();
    await t.send(
      { type: 'reset', backend: 'cpu', threads: 1, frameEvery: 0 },
      { type: 'exec', id: 1, text: `${MELT}run 100000000\n`, firstLine: 1 },
      { type: 'cancel' },
    );
    expect(t.finished()).toEqual([{ type: 'finished', id: 1, ok: false, cancelled: true }]);
    // the stop is for the cells sent before it only
    await t.send({ type: 'exec', id: 2, text: 'print "after"\n', firstLine: 1 });
    expect(t.finished().at(-1)).toEqual({ type: 'finished', id: 2, ok: true, cancelled: false });
  });

  // tests/engineNeb46.test.ts's three-atom hop: with zero tolerances neither minimizer converges
  it.each(['quickmin', 'fire'])('a stop ends a neb (min_style %s), and the partitions stay usable', async (style) => {
    const t = host();
    t.h.handle({ type: 'file', name: 'final.tiny', text: '1\n2 2.0 2.6 0\n' });
    const all = t.send(
      { type: 'reset', backend: 'cpu', threads: 1, frameEvery: 0, partitions: 3 },
      { type: 'exec', id: 1, firstLine: 1, text: `dimension 2\nboundary p s p\natom_modify map array\nregion box block 0 6 0 6 -0.5 0.5\ncreate_box 1 box
create_atoms 1 single 1.5 1.5 0\ncreate_atoms 1 single 3.0 1.7 0\ncreate_atoms 1 single 4.5 1.5 0\nmass 1 1.0
pair_style lj/cut 2.5\npair_coeff * * 1.0 1.0 2.5\nfix 1 all enforce2d\nfix 2 all neb 1.0 parallel ideal\ntimestep 0.01
min_style ${style}\nneb 0.0 0.0 100000000 100000000 100 final final.tiny\n` },
    );
    while (t.events(1).filter((e) => e.kind === 'thermo').length < 3) {
      if (t.finished().length) throw new Error(JSON.stringify(t.events(1).slice(-3)));
      await new Promise((r) => setTimeout(r, 5));
    }
    await t.send({ type: 'cancel' }, { type: 'exec', id: 2, text: 'neb 0.0 0.0 10 10 10 final final.tiny\n', firstLine: 1 });
    await all;
    expect(t.finished().map((f) => [f.id, f.ok, f.cancelled])).toEqual([[1, false, true], [2, true, false]]);
  });

  it('an exec without a reset still makes a session of its own', async () => {
    const t = host();
    await t.send({ type: 'exec', id: 1, text: 'print "hello"\n', firstLine: 1 });
    expect(t.ready().length).toBe(1);
    expect(t.finished()).toEqual([{ type: 'finished', id: 1, ok: true, cancelled: false }]);
  });
});
