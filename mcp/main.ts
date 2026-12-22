/**
 * Entry point of the published server (dist/mcp/lammps-mcp.mjs): the MCP stdio transport — one JSON-RPC message per
 * line on stdin, one reply per line on stdout, logs on stderr only. mcp/build.mjs bundles it with the knowledge
 * (mcp/knowledge.ts) built in, so the file runs with plain Node (18 or later) and needs no packages; the engine for
 * run_lammps lies beside it in engine/. The network is used by get_lammps_doc (raw.githubusercontent.com), for potential
 * and example files that a run names, and for the page that runs on the GPU (all from the site; LAMMPS_MCP_SITE names
 * another copy of it). Scripts and results stay on this machine.
 */
import { dirname, join } from 'node:path';
import process, { stdin, stdout, stderr } from 'node:process';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import knowledge from 'virtual:lammps-mcp-knowledge';
import { RunManager } from './run/manager';
import { createMcpServer } from './server';

const site = process.env.LAMMPS_MCP_SITE ? process.env.LAMMPS_MCP_SITE.replace(/\/*$/, '/') : knowledge.site;
const runner = new RunManager(site, join(dirname(fileURLToPath(import.meta.url)), 'engine'));
const server = createMcpServer({ ...knowledge, site }, { runner });
const out = (msg: unknown) => { stdout.write(`${JSON.stringify(msg)}\n`); };

const lines = createInterface({ input: stdin, crlfDelay: Infinity });
/** Ends the runs (and the browser of one) before the server goes. */
let leaving = false;
const leave = (): void => {
  if (leaving) return;
  leaving = true;
  const now = () => process.exit(0);
  setTimeout(now, 5000).unref();
  void runner.close().then(now, now);
};
let pending = 0;
let closed = false;
lines.on('line', (line) => {
  if (!line.trim()) return;
  let msg: unknown;
  try {
    msg = JSON.parse(line);
  } catch {
    out({ jsonrpc: '2.0', id: null, error: { code: -32700, message: 'Parse error' } });
    return;
  }
  const batch = Array.isArray(msg) ? msg : [msg];
  for (const m of batch) {
    pending++;
    server.handle(m).then((reply) => { if (reply) out(reply); }, (e) => { stderr.write(`lammps-mcp: ${String(e)}\n`); })
      .finally(() => { pending--; if (closed && pending === 0) leave(); });
  }
});
lines.on('close', () => { closed = true; if (pending === 0) leave(); });
for (const s of ['SIGINT', 'SIGTERM', 'SIGHUP'] as const) process.on(s, leave);
stderr.write(`lammps-mcp ${knowledge.version}: LAMMPS Web GUI MCP server on stdio (${server.tools.length} tools)\n`);
