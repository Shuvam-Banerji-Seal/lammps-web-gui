/**
 * How the MCP server reaches the site's engine: the same messages the notebook exchanges with its engine worker
 * (src/engine/protocol.ts), through a Node worker thread (nodeEngine.ts) or a headless browser (browserEngine.ts).
 */
import type { FromEngine, ToEngine } from '../../src/engine/protocol';

export interface EngineTransport {
  /** Where the engine runs, for the reports: "Node.js 24" or "Google Chrome 149 (headless)". */
  readonly where: string;
  post(msg: ToEngine): void;
  onMessage: (msg: FromEngine) => void;
  /** The engine is gone (the thread or the browser ended); called once at most, not after close(). */
  onFail: (reason: string) => void;
  close(): Promise<void>;
}
