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

/** /mcp/engine.json on the site (written by mcp/build.mjs): the engine's worker modules, all of one build. */
export interface EngineBundle {
  /** Raised when the messages or this format change so that an older server cannot use them. */
  protocol: number;
  version: string;
  /** The SHA-256 of the files (names and texts, see bundleHash). */
  sha256: string;
  /** The engine worker's file name; the pair and force workers are found by the engine itself. */
  worker: string;
  /** Licences of the modules, kept beside them. */
  notice: string;
  /** Module texts by file name. */
  files: Record<string, string>;
}

/** The protocol this server speaks. */
export const ENGINE_PROTOCOL = 1;

/** The text whose SHA-256 is EngineBundle.sha256: every name and module text, in name order. */
export const bundleText = (files: Record<string, string>): string =>
  Object.keys(files).sort().map((n) => `${n}\n${files[n].length}\n${files[n]}\n`).join('');
