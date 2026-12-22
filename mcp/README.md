# MCP server

This folder builds the site's [Model Context Protocol](https://modelcontextprotocol.io) server. It works with any coding
agent that speaks MCP (Claude Code, Codex, Cursor, VS Code, Windsurf, Cline, Gemini CLI, opencode, ...), runs LAMMPS
input for it on the user's machine, and gives it what the site knows about writing LAMMPS input:

| Tool | What it does |
|---|---|
| `run_lammps` | run an input script (or a site example) on this machine: thermo output, warnings, errors, files |
| `get_lammps_run` | follow a run that goes on, or read a file it wrote or its log |
| `stop_lammps_run` | end a run |
| `check_lammps_machine` | CPU cores, the browser, and whether the GPU can be used |
| `search_lammps_docs` | find LAMMPS commands and styles by name or topic (the whole documentation index) |
| `get_lammps_doc` | the full documentation page of a command or style, fetched from GitHub at the engine's LAMMPS commit |
| `validate_lammps_script` | the site's script checker; every rule cites its docs.lammps.org page |
| `check_browser_support` | what in a script the engine does not run |
| `list_templates`, `get_template` | the Script Builder's starter scripts |
| `list_examples`, `get_example` | the example notebooks |
| `generate_cmake_build` | a CMake build script for a local LAMMPS |
| `read_guide` | guides: writing inputs, the browser engine, the script checker, file formats, performance |

It also offers resources (the guides, templates, examples, engine support list, and `lammps-doc://{name}` for any doc
page) and a prompt, `write_lammps_input`.

## Connecting

The live page is <https://shuvam-banerji-seal.github.io/lammps-web-gui/mcp/>. In short:

```bash
claude mcp add lammps -- npx -y --allow-remote=all https://shuvam-banerji-seal.github.io/lammps-web-gui/mcp/lammps-mcp.tgz
```

For other clients, use the same `npx` command and arguments in the client's MCP configuration. To avoid npx, download
`lammps-mcp.mjs` and run it with `node` (Node 18 or later, no packages). npm 12 installs from a URL only with
`--allow-remote=all`; npm 10 and 11 ignore that flag.

**Why not a URL endpoint?** GitHub Pages serves static files only. The MCP HTTP transport needs a server that answers
POST requests, so the site publishes the server as a file and the client runs it locally over stdio. Agents without MCP
can fetch `mcp/index.json`, `mcp/knowledge.json` and `llms.txt` directly.

## Running LAMMPS

`run_lammps` uses the site's own engine, unchanged, on the machine where the MCP server runs. No LAMMPS is installed and
scripts, input files and results stay on that machine.

- **CPU:** `run/nodeEngine.ts` downloads `mcp/engine.json` from the site (the engine's worker modules of one build in one
  file, about 2 MB compressed), checks its SHA-256, keeps it in the user's cache directory and starts the worker in a
  Node worker thread, with a few lines that give it the Web Worker globals. Double precision, shared-memory threads, same
  numbers as the notebook's CPU engine. Offline, the last engine in the cache is used.
- **GPU:** `run/browserEngine.ts` starts an installed Chrome, Edge, Chromium or Brave without a window, with a temporary
  profile, driven over a pipe (no port is opened), and loads `mcp/run.html` of the site there. Backend `auto` does so only
  when that browser offers a hardware GPU through WebGPU; `check_lammps_machine` tells.
- Runs go on after the tool call returns (`wait_seconds`, 45 s by default), because MCP clients end a call after a
  minute or so. At most four run at once. They end with the server.
- Files the script writes go to `output_dir` under their base names, never outside it, and never over an existing file
  unless `overwrite` is set. Input files are given as text or as absolute paths. LAMMPS potential files that a script
  names come from the site's library.

The SHA-256 finds an incomplete or changed download. It does not prove who made the engine: as with the server itself, you
trust the site it came from (HTTPS). The engine runs with the rights of the MCP server's process.

Environment variables: `LAMMPS_MCP_BROWSER` (a browser's path, or `none`), `LAMMPS_MCP_CACHE` (the cache directory),
`LAMMPS_MCP_SITE` (another copy of the site, for example a local build).

An agent that drives a browser itself needs no MCP server: `await window.lammps.run(script, { files })` on
[`mcp/run.html`](https://shuvam-banerji-seal.github.io/lammps-web-gui/mcp/run.html) gives the thermo rows, the log and
the files.

## Files

| File | Role |
|---|---|
| `server.ts` | the server: JSON-RPC handling, tools, resources and the prompt (transport-free; tested in `tests/mcpServer.test.ts` and `tests/mcpRun.test.ts`) |
| `main.ts` | the stdio transport, the entry point of the published bundle |
| `runner.ts` | what the server needs to run LAMMPS (an interface; the tests give a stand-in) |
| `run/manager.ts` | the runs: engine choice, input files, output, limits, saving |
| `run/nodeEngine.ts`, `run/browserEngine.ts`, `run/transport.ts` | the engine in a Node thread or a headless browser, and what the two share |
| `run/page.ts` | `mcp/run.html`, and the list of modules for `mcp/engine.json` |
| `knowledge.ts` | builds the knowledge object from the app's sources: Script Builder catalog, templates, example notebooks, the engine's supported commands and styles, the CMake catalog, guides |
| `sources.ts` | reads the files `knowledge.ts` needs (Node only) |
| `site.ts` | the `/mcp/` page, `/mcp/index.json` and `/llms.txt` |
| `build.mjs` | run by `npm run build` after `vite build`: writes `dist/mcp/` (server, npm tarball, knowledge, manifest, engine, pages) and `dist/llms.txt`, then checks the bundled server: its tool list, and a short melt through `run_lammps` that must give native LAMMPS's numbers |
| `guides/writing-inputs.md` | the input-writing guide; each claim quotes its docs.lammps.org page |
| `data/lammps-doc-index.json` | every command and style name of the LAMMPS docs, its page, title and first sentence (LAMMPS doc sources, GPL-2.0) |
| `scripts/doc-index.mjs` | regenerates the doc index from a LAMMPS checkout |

Regenerate the doc index whenever the engine's parity commit changes:

```bash
node mcp/scripts/doc-index.mjs /path/to/lammps <commit>
```
