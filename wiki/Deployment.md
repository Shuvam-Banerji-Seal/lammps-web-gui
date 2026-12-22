# Deployment

## Pipeline

```
pull request / push to main ──► ci.yml (Node 22 and 24: typecheck · tests · npm audit · build · bundle size)
push to main (or master) ─────► deploy.yml (Node 24: typecheck · tests · audit · build · bundle size ──► GitHub Pages)
```

Both workflows gate on `npm audit --audit-level=high`: a high/critical
dependency advisory blocks merge and deploy until patched. Both also run
`npm run check:size`, which fails when a gzipped bundle budget is exceeded
(see [[Performance]]). On a pull request, `ci.yml` also checks that the PR
title is a conventional commit (`type(scope): subject`).

Other workflows: CodeQL (pushes, pull requests and weekly), dependency review
on pull requests (fails on high-severity advisories), the OSSF Scorecard and a
path-based PR labeler.

Dependabot opens weekly npm updates: one grouped PR for minor/patch bumps, one
for the three.js stack (`three`, `@types/three`, `@react-three/*`) and separate
PRs for security fixes. three.js minor versions are skipped (they change
rendering behaviour and are bumped deliberately). GitHub Actions updates come
weekly as one grouped PR.

## What the build produces

`npm run build` runs `tsc && vite build && node mcp/build.mjs`. Into `dist/` go:

- the app (`index.html` and `assets/`); the Structure Viewer, the MD Notebook,
  the Compiler Helper, Native Tests and the file parsers are separate chunks
  loaded on first use
- `potentials/`: the LAMMPS potential files with their `index.json`, read on
  demand by the notebook and the Script Builder
- `native-bench/suite.json`: the Native Tests case suite
- `mcp/`: the LAMMPS MCP server (`lammps-mcp.mjs` and an npm package
  `lammps-mcp.tgz`), its `knowledge.json`, `index.json` and an `index.html`
  page, plus `llms.txt` at the site root. `engine.json` holds the engine's worker
  modules, which the server downloads and runs in Node.js, and `run.html` runs
  the engine in a browser for the GPU. The build runs a short LAMMPS script
  through the finished server and fails when the result is not native LAMMPS's
- static HTML pages for people and search engines (`run-lammps-online/`,
  `lammps-input-script-generator/`, `lammps-trajectory-viewer/`,
  `lammps-cmake-build/`, `lammps-supported-commands/`, `lammps-examples/`,
  `faq/`, the `guides/` hub and one page per guide), their screenshots in
  `guides/img/`, a `404.html`, and `sitemap.xml` (`public/sitemap.xml` with
  those pages added)

## Links into a module

`?module=` opens a given module: `builder`, `compiler`, `viewer`, `notebook` or
`nativetest` (spelled-out names such as `script-builder`, `structure-viewer`,
`md-notebook` and `native-tests` work too). The app writes the parameter back
as you switch modules, so a copied address opens the same module. A viewer
share link (`?s=…`) without `module` opens the viewer, and the pairing link the
Native Tests runner prints (`#bench=…`) opens Native Tests. Otherwise the app
opens the module used last.

## GitHub Pages configuration

- Source: **GitHub Actions** (`actions/upload-pages-artifact@v5`,
  `actions/deploy-pages@v5`)
- Base path: `/lammps-web-gui/` — set in `vite.config.ts` when
  `NODE_ENV=production`; all asset URLs use `import.meta.env.BASE_URL`
- Cross-origin isolation: GitHub Pages cannot set response headers, so
  `public/coi-sw.js` (registered by `src/coi.ts`) is a service worker that adds
  `Cross-Origin-Opener-Policy` and `Cross-Origin-Embedder-Policy` to every
  response. The isolated page gets `SharedArrayBuffer`, which the notebook's
  multi-threaded engine needs; browsers it cannot isolate fall back to
  message-passing threads.

## Publishing the wiki (one-time)

GitHub requires the wiki to be initialized once through the web UI:

1. Open the repo → **Wiki** tab → *Create the first page*, save any content.
2. Then publish the versioned pages:

```bash
git clone https://github.com/Shuvam-Banerji-Seal/lammps-web-gui.wiki.git wiki-repo
cp wiki/*.md wiki-repo/
cd wiki-repo && git add . && git commit -m "docs: sync wiki" && git push
```

Afterwards keep editing `wiki/*.md` in-repo and re-run the copy+push.
`wiki/Script-Check.md`, `wiki/File-Formats.md` and `wiki/Performance.md` are
also published on the site as guides (`mcp/sources.ts`), so a change to them
reaches the site with the next deploy.

## Search indexing

The site ships robots.txt, sitemap.xml, canonical URL, Open Graph/Twitter
cards and JSON-LD structured data, on the app and on each static page. To
(re-)request indexing after a major release:
[Google Search Console](https://search.google.com/search-console) →
URL inspection → *Request indexing*. Bing uses *IndexNow*/Webmaster Tools.
