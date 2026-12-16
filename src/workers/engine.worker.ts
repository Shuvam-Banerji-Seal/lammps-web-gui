import { EngineHost } from '../engine/host';
import type { ToEngine } from '../engine/protocol';

// The notebook's MD engine runs here so a long `run` never blocks the page.
// Messages are handled in order; `cancel` is delivered while a run yields
// between steps (Session.run yields to the event loop every few steps).
// A pair worker can import this chunk: a GPL-ported pair style's module (lazyStyles.ts loadGplThreadedPair, imported by
// URL in cpu/threadedPairLoaders.ts) may need engine code the bundler placed here. It marks itself first
// (pair.worker.ts), and must not become an engine host, which would take over its messages.
if (!(self as unknown as { lammpsPairWorker?: boolean }).lammpsPairWorker) {
  // Frames go out as copies, not transferred: detaching an ArrayBuffer once in an isolate permanently disables V8's
  // fast path for typed-array access (its ArrayBuffer-detaching protector), which slowed every force kernel in this
  // worker by about 20-30% after the first recorded frame. A frame's copy costs one memcpy per array.
  const host = new EngineHost((msg) => (self as unknown as Worker).postMessage(msg));
  self.onmessage = (ev: MessageEvent<ToEngine>) => {
    // A dedicated worker hears only the page that created it, and its message events carry an empty origin; anything
    // else (a foreign origin) is not a request of this app (as analysis.worker.ts does)
    if (ev.origin !== '' && ev.origin !== self.location.origin) return;
    void host.handle(ev.data);
  };
}
