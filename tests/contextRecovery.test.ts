/**
 * What happens when the browser takes the WebGL context of a 3D view away (jsdom has no WebGL, so a plain event target
 * stands for the canvas; the whole component was checked in Chromium with the WEBGL_lose_context extension).
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { RECOVERY_DELAYS, canMakeContext, watchContext } from '../src/services/contextRecovery';

const setup = (canMake: () => boolean = () => true) => {
  const canvas = new EventTarget(), log: string[] = [];
  const watch = watchContext(canvas, { onLost: () => log.push('lost'), onRestored: () => log.push('restored'), onReplace: () => log.push('replace') }, canMake);
  const lose = () => { const e = new Event('webglcontextlost', { cancelable: true }); canvas.dispatchEvent(e); return e; };
  return { log, watch, lose, restore: () => canvas.dispatchEvent(new Event('webglcontextrestored')) };
};

describe('a lost WebGL context', () => {
  beforeEach(() => { vi.useFakeTimers(); });
  afterEach(() => { vi.useRealTimers(); });

  it('is asked back from the browser, and a restored one is only drawn again', () => {
    const { log, lose, restore } = setup();
    expect(lose().defaultPrevented).toBe(true);
    vi.advanceTimersByTime(RECOVERY_DELAYS[0] - 1);
    restore();
    vi.advanceTimersByTime(60_000);
    expect(log).toEqual(['lost', 'restored']);
  });

  it('makes a new canvas when the browser does not give it back', () => {
    const { log, lose } = setup();
    lose();
    vi.advanceTimersByTime(RECOVERY_DELAYS[0] - 1);
    expect(log).toEqual(['lost']);
    vi.advanceTimersByTime(1);
    expect(log).toEqual(['lost', 'replace']);
    lose(); // the old canvas is dropped by React Three Fiber: nobody listens any more
    vi.advanceTimersByTime(60_000);
    expect(log).toEqual(['lost', 'replace']);
  });

  it('tries again with longer pauses while the graphics card is full', () => {
    let room = false;
    const canMake = vi.fn(() => room), { log, lose } = setup(canMake);
    lose();
    for (const [i, d] of RECOVERY_DELAYS.entries()) { vi.advanceTimersByTime(d); expect(canMake).toHaveBeenCalledTimes(i + 1); }
    vi.advanceTimersByTime(3 * RECOVERY_DELAYS.at(-1)!);
    expect(canMake).toHaveBeenCalledTimes(RECOVERY_DELAYS.length + 3);
    expect(log).toEqual(['lost']);
    room = true;
    vi.advanceTimersByTime(RECOVERY_DELAYS.at(-1)!);
    expect(log).toEqual(['lost', 'replace']);
  });

  it('tries at once when asked to, and only if the context is gone', () => {
    const { log, lose, watch } = setup();
    watch.retry();
    expect(log).toEqual([]);
    lose();
    watch.retry();
    expect(log).toEqual(['lost', 'replace']);
    vi.advanceTimersByTime(60_000);
    expect(log).toEqual(['lost', 'replace']);
  });

  it('counts anew for a second loss, and does nothing after the view is closed', () => {
    const { log, lose, restore, watch } = setup();
    lose(); restore(); lose();
    vi.advanceTimersByTime(RECOVERY_DELAYS[0] - 1);
    expect(log).toEqual(['lost', 'restored', 'lost']);
    watch.stop();
    vi.advanceTimersByTime(60_000);
    expect(log).toEqual(['lost', 'restored', 'lost']);
  });

  it('finds no context where there is no WebGL', () => {
    expect(canMakeContext()).toBe(false);
  });
});
