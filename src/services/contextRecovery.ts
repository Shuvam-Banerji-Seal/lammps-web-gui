/**
 * A browser may take the WebGL context away from a canvas: the graphics card ran out of memory, its driver was reset,
 * or too many pages use it. three.js asks for it back (it prevents the default of `webglcontextlost`), but the browser
 * does not always give it back, and a canvas without a context stays blank for good. This watcher waits a moment for
 * the browser and then asks for a new canvas, again and again with longer pauses while no context can be made.
 */
export interface ContextEvents {
  /** The context is gone: the canvas shows nothing from now on. */
  onLost: () => void;
  /** The browser gave the context back: draw again. */
  onRestored: () => void;
  /** A new context can be made: replace the canvas. The watcher has ended; watch the new canvas. */
  onReplace: () => void;
}

/** How long the browser gets to restore the context, then the pauses between the attempts to make a new one (ms). */
export const RECOVERY_DELAYS = [1500, 3000, 6000, 10000] as const;

/** Can this page make a WebGL context now? (The one made to find out is given back at once.) */
export const canMakeContext = (): boolean => {
  try {
    const c = document.createElement('canvas');
    const gl = (c.getContext('webgl2') ?? c.getContext('webgl')) as WebGLRenderingContext | null;
    if (!gl) return false;
    gl.getExtension?.('WEBGL_lose_context')?.loseContext();
    return true;
  } catch {
    return false;
  }
};

export interface ContextWatch {
  /** Try now instead of at the next attempt (the "Try now" button). */
  retry: () => void;
  /** End the watch (the canvas goes away on purpose: React Three Fiber drops its context itself then). */
  stop: () => void;
}

export const watchContext = (canvas: EventTarget, on: ContextEvents, canMake: () => boolean = canMakeContext): ContextWatch => {
  let timer: ReturnType<typeof setTimeout> | undefined, attempt = 0, lost = false;
  const stop = () => {
    clearTimeout(timer);
    canvas.removeEventListener('webglcontextlost', handleLost);
    canvas.removeEventListener('webglcontextrestored', handleRestored);
  };
  const wait = () => {
    clearTimeout(timer);
    timer = setTimeout(replace, RECOVERY_DELAYS[Math.min(attempt++, RECOVERY_DELAYS.length - 1)]);
  };
  const replace = () => {
    if (!lost) return;
    if (!canMake()) { wait(); return; }
    stop();
    on.onReplace();
  };
  const handleLost = (e: Event) => {
    e.preventDefault(); // "I will handle a restored context": without it the browser never restores one
    if (lost) return;
    lost = true; attempt = 0;
    on.onLost();
    wait();
  };
  const handleRestored = () => {
    if (!lost) return;
    lost = false;
    clearTimeout(timer);
    on.onRestored();
  };
  canvas.addEventListener('webglcontextlost', handleLost);
  canvas.addEventListener('webglcontextrestored', handleRestored);
  return { retry: replace, stop };
};
