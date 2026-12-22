#!/usr/bin/env node
/**
 * Builds the MCP folder of the site into dist/ (run by `npm run build` after `vite build`):
 *
 *   dist/mcp/lammps-mcp.mjs   the MCP stdio server (mcp/main.ts) bundled with its knowledge; plain Node, no packages
 *   dist/mcp/lammps-mcp.tgz   the same file as an npm package, so `npx -y <url>` runs it
 *   dist/mcp/knowledge.json   the knowledge (mcp/knowledge.ts) for agents that fetch URLs
 *   dist/mcp/index.json       manifest: tools, install commands, links
 *   dist/mcp/engine.json      the engine's worker modules, which run_lammps fetches and runs in Node (mcp/run/nodeEngine.ts)
 *   dist/mcp/run.html         the page that runs the engine for an agent (mcp/run/page.ts; run_lammps uses it for the GPU)
 *   dist/mcp/index.html       the page for people
 *   dist/llms.txt             a short map of the site
 *   dist/<page>/index.html    the static pages for people and search engines (mcp/pages.ts), dist/404.html,
 *                             dist/guides/img/ and dist/sitemap.xml with those pages added
 *
 * The TypeScript sources are loaded through Vite (ssrLoadModule) and bundled with Vite's SSR build, so this needs no
 * other tools than the repository's own.
 */
import { execFileSync, spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { createServer as createHttpServer } from 'node:http';
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync, chmodSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build, createServer } from 'vite';

const root = fileURLToPath(new URL('..', import.meta.url));
const dist = join(root, 'dist');
const out = join(dist, 'mcp');
mkdirSync(out, { recursive: true });

// 1. the knowledge, the tool list and the static texts, from the TypeScript sources
const vite = await createServer({
  configFile: false, root, logLevel: 'error', appType: 'custom',
  server: { middlewareMode: true, watch: null, hmr: false },
  optimizeDeps: { noDiscovery: true, include: [] },
});
const { readSources } = await vite.ssrLoadModule('/mcp/sources.ts');
const { buildKnowledge } = await vite.ssrLoadModule('/mcp/knowledge.ts');
const { createMcpServer } = await vite.ssrLoadModule('/mcp/server.ts');
const site = await vite.ssrLoadModule('/mcp/site.ts');
const pages = await vite.ssrLoadModule('/mcp/pages.ts');
const { runPageHtml, engineModules } = await vite.ssrLoadModule('/mcp/run/page.ts');
const { ENGINE_PROTOCOL, bundleText } = await vite.ssrLoadModule('/mcp/run/transport.ts');
const knowledge = buildKnowledge(readSources(root));
// the tools as the published server lists them, with the run tools
const listed = await createMcpServer(knowledge, { runner: {} }).handle({ jsonrpc: '2.0', id: 1, method: 'tools/list' });
const tools = listed.result.tools;
await vite.close();

writeFileSync(join(out, site.MCP_FILES.knowledge), JSON.stringify(knowledge));
writeFileSync(join(out, site.MCP_FILES.manifest), `${JSON.stringify(site.manifest(knowledge, tools), null, 2)}\n`);
writeFileSync(join(out, 'index.html'), site.pageHtml(knowledge, tools));
writeFileSync(join(dist, 'llms.txt'), site.llmsTxt(knowledge, tools));

// the static pages: a folder with an index.html per page, the 404 page, their screenshots and the sitemap
const sitePages = pages.sitePages(knowledge);
for (const p of sitePages) {
  mkdirSync(join(dist, p.path), { recursive: true });
  writeFileSync(join(dist, p.path, 'index.html'), p.html);
}
writeFileSync(join(dist, '404.html'), pages.notFoundPage(knowledge));
mkdirSync(join(dist, 'guides', 'img'), { recursive: true });
for (const f of pages.screenshotFiles()) copyFileSync(join(root, 'docs', 'screenshots', f), join(dist, 'guides', 'img', f));
writeFileSync(join(dist, 'sitemap.xml'), pages.sitemapWith(knowledge, readFileSync(join(root, 'public', 'sitemap.xml'), 'utf8'), sitePages));
console.log(`pages: ${sitePages.length} static pages, 404.html and sitemap.xml -> dist/`);

// the engine for run_lammps: its worker, and every module that worker and the pair and force workers can load
const assets = join(dist, 'assets');
const workers = readdirSync(assets).filter((f) => /^(engine|pair|force)\.worker-.*\.js$/.test(f));
const engineWorker = workers.find((f) => f.startsWith('engine.worker-'));
if (!engineWorker || workers.length !== 3) throw new Error(`the engine's workers are not in dist/assets (${workers.join(', ')})`);
const files = engineModules(workers, (f) => readFileSync(join(assets, f), 'utf8'));
writeFileSync(join(out, site.MCP_FILES.engine), JSON.stringify({
  protocol: ENGINE_PROTOCOL, version: knowledge.version, sha256: createHash('sha256').update(bundleText(files)).digest('hex'), worker: engineWorker,
  notice: `Engine of the LAMMPS Web GUI ${knowledge.version} (${knowledge.site}). The modules built from src/engine-gpl are ported from LAMMPS and licensed under GPL-2.0 (their Colvars parts LGPL-3.0); the others are under the project's licence. Sources and licences: https://github.com/Shuvam-Banerji-Seal/lammps-web-gui`,
  files,
}));
writeFileSync(join(out, site.MCP_FILES.run), runPageHtml(engineWorker));

// 2. the server: mcp/main.ts with the knowledge built in, one ES module for Node
const VIRTUAL = 'virtual:lammps-mcp-knowledge';
const bundleDir = mkdtempSync(join(tmpdir(), 'lammps-mcp-'));
await build({
  configFile: false, root, logLevel: 'warn',
  plugins: [{
    name: 'lammps-mcp-knowledge',
    resolveId: (id) => (id === VIRTUAL ? `\0${VIRTUAL}` : null),
    load: (id) => (id === `\0${VIRTUAL}` ? `export default ${JSON.stringify(knowledge)};` : null),
  }],
  ssr: { noExternal: true, target: 'node' },
  build: {
    ssr: 'mcp/main.ts', outDir: bundleDir, emptyOutDir: true, target: 'node18', minify: false, copyPublicDir: false,
    rollupOptions: { output: { format: 'es', entryFileNames: 'lammps-mcp.mjs', codeSplitting: false } },
  },
});
const header = `#!/usr/bin/env node
// LAMMPS Web GUI MCP server ${knowledge.version} — ${site.mcpUrls(knowledge).page}
// Model Context Protocol over stdio: add "node lammps-mcp.mjs" (or "npx -y ${site.mcpUrls(knowledge).tarball}") to an MCP client.
// Built from https://github.com/Shuvam-Banerji-Seal/lammps-web-gui (mcp/); licence: LicenseRef-LAMMPS-Web-GUI-Educational-1.0
// (the repository's LICENSE). The LAMMPS documentation index inside (command names, page titles and first sentences)
// is from LAMMPS doc/src at commit ${knowledge.docIndex.commit} (GPL-2.0, https://github.com/lammps/lammps).
`;
const body = readFileSync(join(bundleDir, 'lammps-mcp.mjs'), 'utf8').replace(/^#!.*\n/, '');
const serverFile = join(out, site.MCP_FILES.server);
writeFileSync(serverFile, header + body);
chmodSync(serverFile, 0o755);
rmSync(bundleDir, { recursive: true, force: true });

// 3. the npm tarball for npx: the server as the package's only bin
const pkgDir = mkdtempSync(join(tmpdir(), 'lammps-mcp-pkg-'));
const pkgName = 'lammps-web-gui-mcp';
writeFileSync(join(pkgDir, 'package.json'), `${JSON.stringify({
  name: pkgName,
  version: knowledge.version,
  description: 'LAMMPS Web GUI MCP server: runs LAMMPS input without a LAMMPS installation, and gives coding agents the LAMMPS documentation, a script checker, templates and examples (stdio)',
  type: 'module',
  bin: { [pkgName]: site.MCP_FILES.server },
  files: [site.MCP_FILES.server, 'LICENSE', 'LAMMPS-GPL-2.0.txt', 'README.md'],
  engines: { node: '>=18' },
  license: 'SEE LICENSE IN LICENSE',
  homepage: site.mcpUrls(knowledge).page,
  repository: { type: 'git', url: 'git+https://github.com/Shuvam-Banerji-Seal/lammps-web-gui.git' },
}, null, 2)}\n`);
copyFileSync(serverFile, join(pkgDir, site.MCP_FILES.server));
copyFileSync(join(root, 'LICENSE'), join(pkgDir, 'LICENSE'));
copyFileSync(join(root, 'third_party', 'lammps', 'LICENSE'), join(pkgDir, 'LAMMPS-GPL-2.0.txt'));
writeFileSync(join(pkgDir, 'README.md'), `# ${pkgName}\n\nThe LAMMPS Web GUI MCP server (stdio). See ${site.mcpUrls(knowledge).page}.\n\nThe LAMMPS documentation index it contains is from LAMMPS (GPL-2.0, LAMMPS-GPL-2.0.txt); the rest is covered by LICENSE.\n`);
execFileSync('npm', ['pack', '--silent', '--pack-destination', pkgDir], { cwd: pkgDir, stdio: ['ignore', 'pipe', 'inherit'] });
const tgz = readdirSync(pkgDir).find((f) => f.endsWith('.tgz'));
if (!tgz) throw new Error('npm pack wrote no tarball');
copyFileSync(join(pkgDir, tgz), join(out, site.MCP_FILES.tarball));
rmSync(pkgDir, { recursive: true, force: true });

// 4. smoke test: the published file answers initialize, tools/list and a tool call over stdio, or the build fails
const replies = execFileSync(process.execPath, [serverFile], {
  input: [
    { jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2025-06-18', capabilities: {}, clientInfo: { name: 'build', version: '0' } } },
    { jsonrpc: '2.0', method: 'notifications/initialized' },
    { jsonrpc: '2.0', id: 2, method: 'tools/list' },
    { jsonrpc: '2.0', id: 3, method: 'tools/call', params: { name: 'validate_lammps_script', arguments: { script: 'units lj\nrun 0\n' } } },
  ].map((m) => JSON.stringify(m)).join('\n') + '\n',
  encoding: 'utf8', stdio: ['pipe', 'pipe', 'ignore'], timeout: 30000,
}).trim().split('\n').map((l) => JSON.parse(l));
const byId = new Map(replies.map((r) => [r.id, r]));
if (byId.get(1)?.result?.serverInfo?.name !== knowledge.name || byId.get(2)?.result?.tools?.length !== tools.length
  || !/^Script check:/.test(byId.get(3)?.result?.content?.[0]?.text ?? '')) {
  throw new Error(`the bundled MCP server did not answer as expected: ${JSON.stringify(replies).slice(0, 500)}`);
}

// 5. run_lammps of the published file, with dist/ served as the site: a short melt in Node must give native LAMMPS's numbers
const http = createHttpServer((req, res) => {
  const path = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  try { res.end(readFileSync(join(dist, path.replace(/^\/+/, '').split('/').filter((p) => p !== '..').join('/')))); } catch { res.statusCode = 404; res.end(); }
});
await new Promise((r) => http.listen(0, '127.0.0.1', r));
const cache = mkdtempSync(join(tmpdir(), 'lammps-mcp-cache-'));
try {
  const melt = 'units lj\nlattice fcc 0.8442\nregion box block 0 4 0 4 0 4\ncreate_box 1 box\ncreate_atoms 1 box\nmass 1 1.0\nvelocity all create 3.0 87287 loop geom\n'
    + 'pair_style lj/cut 2.5\npair_coeff 1 1 1.0 1.0 2.5\nfix 1 all nve\nthermo 10\nrun 20\n';
  const reply = await new Promise((ok, bad) => {
    const child = spawn(process.execPath, [serverFile], {
      stdio: ['pipe', 'pipe', 'ignore'], timeout: 90000,
      env: { ...process.env, LAMMPS_MCP_SITE: `http://127.0.0.1:${http.address().port}/`, LAMMPS_MCP_CACHE: cache, LAMMPS_MCP_BROWSER: 'none' },
    });
    let text = '';
    child.stdout.on('data', (d) => { text += d; });
    child.on('error', bad);
    child.on('close', () => { try { ok(JSON.parse(text.trim().split('\n')[0]).result); } catch { bad(new Error(`run_lammps gave no answer: ${text.slice(0, 300)}`)); } });
    child.stdin.end(`${JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name: 'run_lammps', arguments: { script: melt, threads: 2, wait_seconds: 60 } } })}\n`);
  });
  const rows = reply.structuredContent?.thermo ?? [];
  // Measured with native LAMMPS b332f28: the last row's temp and pe
  const last = rows.at(-1) ?? {};
  if (reply.structuredContent?.status !== 'finished' || rows.length !== 3 || Math.abs(last.temp - 1.64734811177284) > 1e-9 || Math.abs(last.pe + 4.76309196909675) > 1e-9) {
    throw new Error(`run_lammps of the bundled MCP server did not reproduce the melt: ${JSON.stringify(reply).slice(0, 800)}`);
  }
} finally {
  http.close();
  rmSync(cache, { recursive: true, force: true });
}

const kb = (f) => `${(readFileSync(join(out, f)).length / 1024).toFixed(0)} KB`;
console.log(`mcp: ${tools.length} tools; ${site.MCP_FILES.server} ${kb(site.MCP_FILES.server)}, ${site.MCP_FILES.tarball} ${kb(site.MCP_FILES.tarball)}, ${site.MCP_FILES.knowledge} ${kb(site.MCP_FILES.knowledge)} -> dist/mcp/`);
