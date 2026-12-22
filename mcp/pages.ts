/**
 * The static pages of the site (node only; written into dist/ by mcp/build.mjs after `vite build`).
 *
 * The app is a single-page React app, so a crawler that does not run its JavaScript sees one empty <div>. These
 * pages are plain HTML with the same facts the app is built from (the MCP knowledge: the Script Builder templates,
 * the browser engine's commands and styles, the CMake catalog, the example notebooks and the guides), so that search
 * engines and people without JavaScript can read what the app does, and each page links into the app.
 *
 *   dist/<slug>/index.html         a page per feature (run in the browser, script builder, viewer, CMake, ...)
 *   dist/guides/index.html         the list of pages and guides
 *   dist/guides/<id>/index.html    each guide of the MCP server, rendered from its Markdown
 *   dist/guides/img/*.png          the screenshots the pages show (copied from docs/screenshots)
 *   dist/404.html                  the page GitHub Pages serves for a missing path
 *   dist/sitemap.xml               public/sitemap.xml with these pages added
 *
 * Everything shown is escaped; the guides go through the notebook's safe Markdown parser (src/lammps/markdown.ts),
 * which never passes raw HTML through. Nothing here is hidden from people: the pages show what they tell crawlers.
 */
import { parseMarkdown, type Block, type Inline } from '../src/lammps/markdown';
import type { Knowledge } from './knowledge';
import { GUIDES, SITE } from './sources';

export const REPO = 'https://github.com/Shuvam-Banerji-Seal/lammps-web-gui';
const AUTHOR = { '@type': 'Person', '@id': 'https://shuvam-banerji-seal.github.io/#person', name: 'Shuvam Banerji Seal', url: 'https://shuvam-banerji-seal.github.io/' };

export const esc = (s: string): string =>
  s.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c] as string);

/** JSON for a <script type="application/ld+json"> block: `<` is escaped so no string can close the script element. */
const ldJson = (data: unknown): string => JSON.stringify(data).replace(/</g, '\\u003c');

/** A page: its path below the site root ('' for the root, 'guides/' for a folder), and its HTML. */
export interface SitePage { path: string; title: string; description: string; html: string }

/** Screenshots the pages show: file in docs/screenshots, and its alt text. All are 1600 x 1000. */
export const SCREENSHOTS = {
  notebook: { file: 'notebook-run.png', alt: 'MD Notebook in the browser after pressing water between two sheets of graphene: input cells, their output, a 3D view of 2592 atoms and a live chart of the gap' },
  builder: { file: 'script-builder.png', alt: 'Script Builder with the LJ fluid template: the flowchart of commands, the generated LAMMPS input script and the script check' },
  check: { file: 'script-check.png', alt: 'Script check panel showing a warning, a missing mass command, and the docs.lammps.org page it cites' },
  viewer: { file: 'viewer-dump-playback.png', alt: 'Structure Viewer playing back a LAMMPS dump trajectory: grains poured into a box, coloured by speed' },
  analysis: { file: 'analysis-desktop.png', alt: 'Trajectory analysis of a LAMMPS dump: radial distribution function and mean squared displacement plots' },
  compiler: { file: 'compiler-flags.png', alt: 'Compiler Helper with the Materials / metals preset, KOKKOS for NVIDIA GPUs and the generated CMake build script for LAMMPS' },
} as const;

// ---------------------------------------------------------------- Markdown to HTML (the guides)

const inlineHtml = (nodes: Inline[]): string => nodes.map((n) => {
  switch (n.t) {
    case 'text': return esc(n.v);
    case 'code': return `<code>${esc(n.v)}</code>`;
    case 'strong': return `<strong>${inlineHtml(n.c)}</strong>`;
    case 'em': return `<em>${inlineHtml(n.c)}</em>`;
    case 'link': return `<a href="${esc(n.href)}">${inlineHtml(n.c)}</a>`;
  }
}).join('');

/** HTML for parsed Markdown. The page has its own h1, so a `#` heading becomes h2 like `##`; `###` stays h3. */
export const blocksHtml = (blocks: Block[]): string => blocks.map((b) => {
  switch (b.t) {
    case 'heading': { const h = Math.max(2, b.level); return `<h${h}>${inlineHtml(b.c)}</h${h}>`; }
    case 'p': return `<p>${inlineHtml(b.c)}</p>`;
    case 'code': return `<pre><code${b.lang ? ` class="language-${esc(b.lang.split(/\s/)[0])}"` : ''}>${esc(b.v)}</code></pre>`;
    case 'ul': return `<ul>${b.items.map((i) => `<li>${inlineHtml(i)}</li>`).join('')}</ul>`;
    case 'ol': return `<ol${b.start !== 1 ? ` start="${b.start}"` : ''}>${b.items.map((i) => `<li>${inlineHtml(i)}</li>`).join('')}</ol>`;
    case 'quote': return `<blockquote>${blocksHtml(b.blocks)}</blockquote>`;
    case 'hr': return '<hr>';
    case 'table': {
      const cell = (tag: 'th' | 'td', c: Inline[], i: number) => `<${tag}${b.align[i] ? ` style="text-align:${b.align[i]}"` : ''}>${inlineHtml(c)}</${tag}>`;
      return `<div class="scroll"><table><thead><tr>${b.head.map((c, i) => cell('th', c, i)).join('')}</tr></thead><tbody>${
        b.rows.map((r) => `<tr>${r.map((c, i) => cell('td', c, i)).join('')}</tr>`).join('')}</tbody></table></div>`;
    }
  }
}).join('\n');

/** Where a GitHub wiki link `[[Page Name]]` points: the page's guide on this site, or its file in wiki/ on GitHub. */
export const wikiLink = (page: string): string => {
  const file = `wiki/${page.trim().replace(/\s+/g, '-')}.md`;
  const guide = GUIDES.find((g) => g.file === file);
  return guide ? `${SITE}guides/${guide.id}/` : `${REPO}/blob/main/${file}`;
};

/**
 * A guide's Markdown made ready for the parser: links relative to its file in the repository point at the file on
 * GitHub (the parser keeps only http(s) links), headings deeper than ### become ###, and the wrapped lines of a list
 * item join the item (the notebook parser reads each list line as one item). GitHub wiki links (`[[Page Name]]` or
 * `[[text|Page Name]]`) become ordinary links: to the page's guide on this site when it is one, otherwise to the
 * page's file in wiki/ on GitHub. The first `# title` line is dropped, because the page shows the guide's title as
 * its h1.
 */
export const prepareGuide = (text: string, file: string): string => {
  const dir = file.split('/').slice(0, -1);
  const resolve = (rel: string): string | null => {
    if (/^[a-z][a-z0-9+.-]*:/i.test(rel) || rel.startsWith('#')) return null;
    const [path, hash = ''] = rel.split('#');
    const parts = [...dir];
    for (const seg of path.split('/')) {
      if (seg === '..') parts.pop();
      else if (seg !== '.' && seg !== '') parts.push(seg);
    }
    return `${REPO}/blob/main/${parts.join('/')}${hash ? `#${hash}` : ''}`;
  };
  const LIST = /^[ \t]*(?:[-*+]|\d+[.)])[ \t]+/;
  const BLOCK = /^[ \t]*(?:#{1,6}[ \t]|>|```|\|)|^[ \t]*(?:[-*_][ \t]*){3,}$/;
  let inFence = false;
  let inItem = false;
  const lines: string[] = [];
  for (const raw of text.replace(/\r\n?/g, '\n').split('\n')) {
    if (/^[ \t]*```/.test(raw)) { inFence = !inFence; inItem = false; lines.push(raw); continue; }
    if (inFence) { lines.push(raw); continue; }
    const line = raw
      .replace(/^#{4,}[ \t]+/, '### ')
      .replace(/\[\[([^\]|\n]+?)(?:\|([^\]\n]+?))?\]\]/g, (_m, a: string, b?: string) => {
        const text = a.trim();
        const page = (b ?? a).trim();
        return `[${text}](${wikiLink(page)})`;
      })
      .replace(/\]\(([^)\s]+)\)/g, (m, rel: string) => { const abs = resolve(rel); return abs ? `](${abs})` : m; });
    if (line.trim() === '') { inItem = false; lines.push(line); continue; }
    if (inItem && !LIST.test(line) && !BLOCK.test(line)) { lines[lines.length - 1] += ` ${line.trim()}`; continue; }
    inItem = LIST.test(line);
    lines.push(line);
  }
  const first = lines.findIndex((l) => l.trim() !== '');
  if (first !== -1 && /^#[ \t]+/.test(lines[first])) lines.splice(first, 1);
  return lines.join('\n');
};

// ---------------------------------------------------------------- the page frame

const CSS = `
:root { --bg: #faf8f5; --fg: #1d1a16; --muted: #5d564c; --card: #ffffff; --line: #e2dcd2; --accent: #a4470f; --code: #f1ece4; }
@media (prefers-color-scheme: dark) { :root { --bg: #16130f; --fg: #ede5d8; --muted: #a99f90; --card: #1f1b16; --line: #352f27; --accent: #f0a35e; --code: #221e19; } }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--fg); font: 16px/1.6 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
a { color: var(--accent); }
header.site, footer.site { border-bottom: 1px solid var(--line); }
footer.site { border-top: 1px solid var(--line); border-bottom: 0; margin-top: 48px; }
.wrap { max-width: 900px; margin: 0 auto; padding: 0 16px; }
header.site .wrap { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 16px; padding-top: 12px; padding-bottom: 12px; }
header.site .brand { font-weight: 700; color: var(--fg); text-decoration: none; margin-right: auto; }
header.site nav a { margin-right: 12px; font-size: 14px; }
.cta { display: inline-block; background: var(--accent); color: var(--bg); padding: 8px 14px; border-radius: 8px; font-weight: 600; text-decoration: none; }
main { padding-top: 24px; }
h1 { font-size: 30px; line-height: 1.25; margin: 8px 0 12px; }
h2 { font-size: 21px; margin: 36px 0 8px; } h3 { font-size: 17px; margin: 24px 0 6px; } h4 { font-size: 16px; margin: 20px 0 4px; }
.lede { font-size: 18px; color: var(--fg); }
.muted, .crumbs { color: var(--muted); font-size: 14px; }
.crumbs a { color: var(--muted); }
pre { background: var(--code); border: 1px solid var(--line); border-radius: 6px; padding: 10px 12px; overflow-x: auto; font-size: 13px; line-height: 1.45; }
code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.92em; }
p code, li code, td code { background: var(--code); padding: 1px 4px; border-radius: 4px; }
.scroll { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 14px; margin: 8px 0; }
th, td { text-align: left; vertical-align: top; padding: 6px 8px; border-top: 1px solid var(--line); }
th { color: var(--muted); font-weight: 600; }
figure { margin: 20px 0; } figure img { width: 100%; height: auto; border: 1px solid var(--line); border-radius: 8px; }
figcaption { color: var(--muted); font-size: 14px; margin-top: 4px; }
.cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 12px; padding: 0; list-style: none; }
.cards li { background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px; }
.cards li a { font-weight: 600; }
.styles { columns: 4 160px; column-gap: 16px; padding: 0; list-style: none; font-size: 14px; }
.styles li { break-inside: avoid; font-family: ui-monospace, monospace; font-size: 13px; }
blockquote { margin: 12px 0; padding: 0 12px; border-left: 3px solid var(--line); color: var(--muted); }
details { margin: 8px 0; } summary { cursor: pointer; font-weight: 600; }
`;

/** Pages linked from every header, in order: path and short label. */
const NAV: [string, string][] = [
  ['run-lammps-online/', 'Run LAMMPS online'],
  ['lammps-input-script-generator/', 'Script generator'],
  ['lammps-trajectory-viewer/', 'Trajectory viewer'],
  ['lammps-cmake-build/', 'CMake build'],
  ['guides/', 'Guides'],
];

interface FrameOptions {
  path: string;
  title: string;
  description: string;
  h1: string;
  body: string;
  /** Breadcrumb trail below the site root: [path, name] pairs, ending with this page. */
  crumbs: [string, string][];
  /** schema.org type of the page: WebPage, TechArticle, FAQPage, CollectionPage. */
  type?: string;
  /** Extra JSON-LD properties of the page node (mainEntity for an FAQ, ...). */
  extra?: Record<string, unknown>;
  image?: { file: string; alt: string };
  /** For 404.html: absolute links (the page is served at any missing path) and noindex. */
  notFound?: boolean;
}

const frame = (k: Knowledge, o: FrameOptions): string => {
  const url = `${k.site}${o.path}`;
  // links: relative to the page's folder, so the pages work under any base path (and locally from dist/);
  // 404.html is served for any missing path, so it uses absolute links
  const base = o.notFound ? k.site : '../'.repeat(o.path.split('/').filter(Boolean).length);
  const rel = (p: string) => `${base}${p}`;
  const image = o.image ? `${k.site}guides/img/${o.image.file}` : `${k.site}og-image.png`;
  const imageAlt = o.image?.alt ?? 'LAMMPS Web GUI running a Lennard-Jones melt in the browser: thermo table, live charts and the 3D view';
  const crumbs: [string, string][] = [['', 'LAMMPS Web GUI'], ...o.crumbs];
  const ld = {
    '@context': 'https://schema.org',
    '@graph': [
      {
        '@type': o.type ?? 'WebPage', '@id': `${url}#page`, url, name: o.title, headline: o.h1, description: o.description, inLanguage: 'en',
        isPartOf: { '@type': 'WebSite', '@id': `${k.site}#website`, name: 'LAMMPS Web GUI', url: k.site },
        about: { '@id': `${k.site}#app` },
        primaryImageOfPage: { '@type': 'ImageObject', url: image },
        author: AUTHOR,
        ...o.extra,
      },
      {
        '@type': 'BreadcrumbList',
        itemListElement: crumbs.map(([p, name], i) => ({ '@type': 'ListItem', position: i + 1, name, item: `${k.site}${p}` })),
      },
    ],
  };
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${esc(o.title)}</title>
<meta name="description" content="${esc(o.description)}">
${o.notFound ? '<meta name="robots" content="noindex">' : `<link rel="canonical" href="${esc(url)}">
<meta name="robots" content="index, follow, max-image-preview:large, max-snippet:-1">`}
<meta name="theme-color" content="#16130f">
<meta property="og:type" content="${o.type === 'TechArticle' ? 'article' : 'website'}">
<meta property="og:site_name" content="LAMMPS Web GUI">
<meta property="og:title" content="${esc(o.title)}">
<meta property="og:description" content="${esc(o.description)}">
<meta property="og:url" content="${esc(url)}">
<meta property="og:image" content="${esc(image)}">
<meta property="og:image:alt" content="${esc(imageAlt)}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="${esc(o.title)}">
<meta name="twitter:description" content="${esc(o.description)}">
<meta name="twitter:image" content="${esc(image)}">
<link rel="icon" type="image/svg+xml" href="${rel('logo.svg')}">
<style>${CSS}</style>
${o.notFound ? '' : `<script type="application/ld+json">${ldJson(ld)}</script>\n`}</head>
<body>
<header class="site"><div class="wrap">
<a class="brand" href="${rel('')}">LAMMPS Web GUI</a>
<nav aria-label="Site">${NAV.map(([p, label]) => `<a href="${rel(p)}"${p === o.path ? ' aria-current="page"' : ''}>${esc(label)}</a>`).join('')}</nav>
<a class="cta" href="${rel('')}">Open the app</a>
</div></header>
<main class="wrap">
${o.notFound ? '' : `<nav class="crumbs" aria-label="Breadcrumb">${crumbs.map(([p, name], i) => (i === crumbs.length - 1 ? esc(name) : `<a href="${rel(p)}">${esc(name)}</a> / `)).join('')}</nav>\n`}<h1>${esc(o.h1)}</h1>
${o.body}
</main>
<footer class="site"><div class="wrap">
<p class="muted">LAMMPS Web GUI by <a href="https://shuvam-banerji-seal.github.io/">Shuvam Banerji Seal</a>. Free for education and non-commercial research, with attribution (<a href="${REPO}/blob/main/LICENSE">licence</a>, <a href="${REPO}/blob/main/COMMERCIAL.md">commercial use</a>). <a href="${REPO}">Source on GitHub</a>.</p>
<p class="muted">LAMMPS is developed by Sandia National Laboratories and the LAMMPS developers (<a href="https://www.lammps.org/">lammps.org</a>, <a href="https://docs.lammps.org/">documentation</a>). This site is independent of them and is not endorsed by them.</p>
</div></footer>
</body>
</html>
`;
};

// ---------------------------------------------------------------- helpers for the bodies

const figure = (base: string, s: { file: string; alt: string }, caption: string, eager = false): string =>
  `<figure><img src="${base}guides/img/${esc(s.file)}" alt="${esc(s.alt)}" width="1600" height="1000"${eager ? '' : ' loading="lazy"'} decoding="async"><figcaption>${esc(caption)}</figcaption></figure>`;

const pre = (code: string, lang = 'lammps'): string => `<pre><code class="language-${lang}">${esc(code.trimEnd())}</code></pre>`;

const appLink = (base: string, module: string, label: string): string =>
  `<p><a class="cta" href="${base}?module=${module}">${esc(label)}</a></p>`;

/** docs.lammps.org page per command or `command style` name, from the doc index. */
const docPages = (k: Knowledge): Map<string, string> => new Map(k.docIndex.entries.map((e) => [e.name, e.page]));

const docUrl = (k: Knowledge, page: string): string => `${k.docIndex.docs}${page}.html`;

/** Style groups in reading order, with the command whose styles they are. */
const STYLE_GROUPS: [string, string][] = [
  ['pair_style', 'Pair styles'], ['bond_style', 'Bond styles'], ['angle_style', 'Angle styles'],
  ['dihedral_style', 'Dihedral styles'], ['improper_style', 'Improper styles'], ['kspace_style', 'Long-range (kspace) styles'],
  ['fix', 'Fixes'], ['compute', 'Computes'], ['atom_style', 'Atom styles'], ['min_style', 'Minimizers'], ['dump', 'Dump styles'],
];

const count = (k: Knowledge, key: string): number => (k.engine.styles[key] ?? []).length;

// ---------------------------------------------------------------- the pages

const runOnline = (k: Knowledge, path: string): SitePage => {
  const b = '../';
  const title = 'Run LAMMPS Online in Your Browser | LAMMPS Web GUI';
  const description = 'Run LAMMPS input scripts in a web browser with no install: thermo output, live charts and a 3D view, forces on WebGPU or CPU threads, results checked against native LAMMPS.';
  const body = `
<p class="lede">LAMMPS Web GUI runs LAMMPS input scripts in a browser tab. Type or paste an input script into the MD Notebook, press Run, and the thermo output fills a table and live charts while the atoms move in a 3D view. Nothing is installed and no file leaves your computer.</p>
${appLink(b, 'notebook', 'Open the MD Notebook')}
${figure(b, SCREENSHOTS.notebook, 'The MD Notebook running a Lennard-Jones melt.', true)}
<h2>How to run a LAMMPS script online</h2>
<ol>
<li>Open the app and pick <strong>MD Notebook</strong>.</li>
<li>Type LAMMPS commands into a cell, paste an existing <code>in.*</code> file, or open one of the <a href="${b}lammps-examples/">example notebooks</a> from the notebook menu.</li>
<li>Add any data, molecule or potential files the script reads with the notebook's file panel.</li>
<li>Press <strong>Run</strong>. Choose <strong>Auto</strong>, <strong>CPU</strong> or <strong>GPU</strong> for where forces are computed.</li>
<li>Download what the run writes: data files, restart files, dumps and <code>dump image</code> frames.</li>
</ol>
<h2>What runs</h2>
<p>The engine is written in TypeScript for the browser and reads the LAMMPS input language line by line, as LAMMPS does: <code>variable</code>, <code>if</code>, <code>label</code>/<code>jump</code>, <code>read_data</code>, <code>write_data</code>, restart files, <code>minimize</code>, <code>run</code> and ${k.engine.commands.length} commands in all. It has ${count(k, 'pair_style')} pair styles, ${count(k, 'bond_style')} bond styles, ${count(k, 'angle_style')} angle styles, ${count(k, 'dihedral_style')} dihedral styles, ${count(k, 'improper_style')} improper styles, ${count(k, 'kspace_style')} long-range solvers (Ewald, PPPM and others), ${count(k, 'fix')} fixes and ${count(k, 'compute')} computes. The <a href="${b}lammps-supported-commands/">full list of supported commands and styles</a> links each one to its page on docs.lammps.org.</p>
<p>A command the engine does not support stops the run with an error that names the line and the command, so a script never runs with a command silently skipped.</p>
<h2>Checked against native LAMMPS</h2>
<p>The engine's results are compared with native LAMMPS built from the same source commit (<a href="https://github.com/lammps/lammps/tree/${esc(k.docIndex.commit)}"><code>${esc(k.docIndex.commit.slice(0, 7))}</code></a>): thermo output and per-atom positions, velocities and forces, at 1e-8 relative or tighter in most cases, on more than 2,700 parity cases. Most of the input scripts in the LAMMPS <code>examples/</code> folder run in the browser. The ones that do not need native libraries, Python, MPI partitions or features that are not ported yet, and they stop with an error that names what is missing. The <a href="${b}guides/browser-engine/">engine guide</a> describes how this is checked.</p>
<h2>Your own CPU and GPU</h2>
<p>Forces run on the GPU through WebGPU where the browser has it, or on several CPU threads with Web Workers. When the page is cross-origin isolated, the threads share one copy of the atoms (<code>SharedArrayBuffer</code>). The <a href="${b}guides/performance/">performance guide</a> has measured speeds.</p>
<h2>When to use native LAMMPS instead</h2>
<p>The browser is for learning, teaching, trying an idea and checking a script. Large or long production runs, MPI, and packages built on native libraries belong on native LAMMPS. The <a href="${b}lammps-cmake-build/">CMake build helper</a> writes the build script for it.</p>
<h2>Is this the official LAMMPS GUI?</h2>
<p>No. LAMMPS Web GUI is an independent project. The LAMMPS developers publish their own desktop program, LAMMPS-GUI, described in the <a href="https://docs.lammps.org/Howto_lammps_gui.html">LAMMPS documentation</a>. This site runs in the browser instead, and adds a visual script builder, a CMake build helper and a trajectory viewer.</p>
<h2>More</h2>
<ul>
<li><a href="${b}lammps-input-script-generator/">Build an input script as a flowchart</a></li>
<li><a href="${b}lammps-trajectory-viewer/">View LAMMPS data and dump files in 3D</a></li>
<li><a href="${b}faq/">Frequently asked questions</a></li>
</ul>`;
  return { path, title, description, html: frame(k, { path, title, description, h1: 'Run LAMMPS online in your browser', body, crumbs: [[path, 'Run LAMMPS online']], image: SCREENSHOTS.notebook }) };
};

const scriptGenerator = (k: Knowledge, path: string): SitePage => {
  const b = '../';
  const title = 'LAMMPS Input Script Generator and Checker | LAMMPS Web GUI';
  const description = `Build LAMMPS input scripts as a flowchart from ${k.builder.length} commands, start from templates, import existing in.* files and check them against rules that cite docs.lammps.org.`;
  const body = `
<p class="lede">The Script Builder writes LAMMPS input scripts from a flowchart. Pick commands from a palette of ${k.builder.length} commands, fill in their parameters in forms, and the script updates as you go. The script check reads the result against LAMMPS's command rules and links each finding to the page of the LAMMPS documentation that states the rule.</p>
${appLink(b, 'builder', 'Open the Script Builder')}
${figure(b, SCREENSHOTS.builder, 'The Script Builder with the LJ fluid template and the script it writes.', true)}
<h2>What it does</h2>
<ul>
<li><strong>Flowchart editing:</strong> each step is one command, in the order LAMMPS reads them.</li>
<li><strong>Branches:</strong> fork the flowchart to try two ideas, such as two thermostats, from one shared setup.</li>
<li><strong>Import:</strong> paste or open an existing <code>in.*</code> file and edit it as a flowchart.</li>
<li><strong>Script check:</strong> catches commands out of order, missing <code>pair_coeff</code> or <code>mass</code> lines, and other mistakes, each with its docs.lammps.org page. The <a href="${b}guides/script-check/">script check guide</a> lists the rules.</li>
<li><strong>Run it:</strong> send the script to the MD Notebook and <a href="${b}run-lammps-online/">run it in the browser</a>.</li>
</ul>
${figure(b, SCREENSHOTS.check, 'A finding of the script check, with the documentation page it cites.')}
<h2>Starter templates</h2>
<p>These are the templates the Script Builder starts from, with the scripts it writes for them as they are.</p>
${k.templates.map((t) => `<h3>${esc(t.label)}</h3>\n<p>${esc(t.description)}</p>\n<details><summary>LAMMPS input script</summary>${pre(t.script)}</details>`).join('\n')}
<h2>Writing a script by hand</h2>
<p>The <a href="${b}guides/writing-inputs/">guide to writing a LAMMPS input script</a> covers the structure of a script and the rules LAMMPS uses to read it, with a complete example.</p>`;
  return { path, title, description, html: frame(k, { path, title, description, h1: 'LAMMPS input script generator', body, crumbs: [[path, 'Input script generator']], image: SCREENSHOTS.builder }) };
};

const trajectoryViewer = (k: Knowledge, path: string): SitePage => {
  const b = '../';
  const title = 'LAMMPS Dump and Data File Viewer in the Browser | LAMMPS Web GUI';
  const description = 'View LAMMPS data and dump files, XYZ, PDB and CIF in 3D in your browser: trajectory playback, measurements, RDF and MSD analysis, and MP4 export. Files stay on your computer.';
  const body = `
<p class="lede">The Structure Viewer opens LAMMPS data files and dump trajectories, XYZ, PDB and CIF files in a 3D view drawn on the GPU. Drop a file on the page or paste its text. Files are read in the browser and never uploaded.</p>
${appLink(b, 'viewer', 'Open the Structure Viewer')}
${figure(b, SCREENSHOTS.viewer, 'Playing back a LAMMPS dump trajectory.', true)}
<h2>Formats</h2>
<ul>
<li><strong>LAMMPS data files</strong> (<code>read_data</code> and <code>write_data</code> format), with bonds.</li>
<li><strong>LAMMPS dump files</strong> (<code>.lammpstrj</code>, <code>.dump</code>, gzipped too) as trajectories.</li>
<li><strong>XYZ</strong> and extended XYZ, <strong>PDB</strong> and <strong>CIF</strong> (with symmetry operations).</li>
</ul>
<p>The <a href="${b}guides/file-formats/">file formats guide</a> has the details of each format.</p>
<h2>What you can do</h2>
<ul>
<li>Play a trajectory frame by frame at 2 to 30 frames per second, and record it to MP4 or WebM.</li>
<li>Switch between ten representations, colour atoms by type, element or a property, and show the simulation box.</li>
<li>Measure distances and angles between atoms.</li>
<li>Compute the radial distribution function (RDF) and mean squared displacement (MSD) of a trajectory.</li>
<li>Share a view as a link.</li>
</ul>
${figure(b, SCREENSHOTS.analysis, 'RDF and MSD of a LAMMPS dump in the analysis tab.')}
<h2>Large systems</h2>
<p>Atoms are drawn as GPU instances, so systems of hundreds of thousands of atoms stay interactive on most computers. The <a href="${b}guides/performance/">performance guide</a> explains how.</p>
<h2>Make the trajectory too</h2>
<p>The MD Notebook <a href="${b}run-lammps-online/">runs LAMMPS input in the browser</a> and shows the atoms as they move, so you can write, run and view a simulation in one tab.</p>`;
  return { path, title, description, html: frame(k, { path, title, description, h1: 'LAMMPS trajectory and data file viewer', body, crumbs: [[path, 'Trajectory viewer']], image: SCREENSHOTS.viewer }) };
};

const cmakeBuild = (k: Knowledge, path: string): SitePage => {
  const b = '../';
  const c = k.compiler;
  const title = 'LAMMPS CMake Build Script Generator | LAMMPS Web GUI';
  const description = `Pick LAMMPS packages and accelerators (GPU, KOKKOS, OpenMP, ...) and get a ready-to-run CMake build script for native LAMMPS. ${c.packages.length} packages and ${c.presets.length} presets.`;
  const body = `
<p class="lede">The Compiler Helper writes a CMake build script for native LAMMPS. Choose the packages you need and an accelerator, and copy a script that clones LAMMPS, configures it with the right <code>-D PKG_...=on</code> options and builds it.</p>
${appLink(b, 'compiler', 'Open the Compiler Helper')}
${figure(b, SCREENSHOTS.compiler, 'The Compiler Helper with a preset and the build script it writes.', true)}
<h2>Presets</h2>
<div class="scroll"><table><thead><tr><th>Preset</th><th>For</th><th>Packages</th></tr></thead><tbody>
${c.presets.map((p) => `<tr><td>${esc(p.label)}</td><td>${esc(p.description)}</td><td><code>${p.packages.map(esc).join(' ')}</code></td></tr>`).join('\n')}
</tbody></table></div>
<h2>Accelerators</h2>
<div class="scroll"><table><thead><tr><th>Accelerator</th><th>Hardware</th><th>Packages</th></tr></thead><tbody>
${c.accelerators.map((a) => `<tr><td>${esc(a.label)}</td><td>${esc(a.vendor)}</td><td><code>${a.packages.map(esc).join(' ')}</code>${a.notes ? `<br><span class="muted">${esc(a.notes)}</span>` : ''}</td></tr>`).join('\n')}
</tbody></table></div>
<h2>Build options</h2>
<div class="scroll"><table><thead><tr><th>Option</th><th>Values</th><th>Default</th></tr></thead><tbody>
${c.options.map((o) => `<tr><td>${esc(o.label)}</td><td><code>${o.values.map(esc).join(', ')}</code></td><td><code>${esc(o.default)}</code></td></tr>`).join('\n')}
</tbody></table></div>
<h2>Packages</h2>
<div class="scroll"><table><thead><tr><th>Package</th><th>What it adds</th></tr></thead><tbody>
${c.packages.map((p) => `<tr><td><code>${esc(p.name)}</code></td><td>${esc(p.description)}</td></tr>`).join('\n')}
</tbody></table></div>
<p class="muted">Check the generated commands against the <a href="https://docs.lammps.org/Build_cmake.html">LAMMPS CMake build documentation</a> before a production build.</p>`;
  return { path, title, description, html: frame(k, { path, title, description, h1: 'Build LAMMPS with CMake', body, crumbs: [[path, 'CMake build']], image: SCREENSHOTS.compiler }) };
};

const supported = (k: Knowledge, path: string): SitePage => {
  const docs = docPages(k);
  const title = 'LAMMPS Commands and Styles That Run in the Browser | LAMMPS Web GUI';
  const description = `The ${k.engine.commands.length} LAMMPS commands and the pair, bond, angle, dihedral, improper, kspace, fix, compute and dump styles the LAMMPS Web GUI engine runs in a browser, linked to docs.lammps.org.`;
  const item = (name: string, full: string) => {
    const page = docs.get(full);
    return `<li>${page ? `<a href="${esc(docUrl(k, page))}">${esc(name)}</a>` : esc(name)}</li>`;
  };
  const refused = Object.entries(k.engine.refused).filter(([, v]) => v.length > 0);
  const body = `
<p class="lede">These are the commands and styles the browser engine of the MD Notebook runs. Each name links to its page in the LAMMPS documentation. A script that uses anything else stops with an error that names the line and the command.</p>
<p><a class="cta" href="../?module=notebook">Run a script in the browser</a></p>
<h2>Commands (${k.engine.commands.length})</h2>
<ul class="styles">${k.engine.commands.map((c) => item(c, c)).join('')}</ul>
${STYLE_GROUPS.filter(([key]) => count(k, key) > 0).map(([key, label]) => {
    const head = docs.get(key) ? `<a href="${esc(docUrl(k, docs.get(key) as string))}"><code>${esc(key)}</code></a>` : `<code>${esc(key)}</code>`;
    return `<h2>${esc(label)} (${count(k, key)})</h2>\n<p class="muted">Styles of ${head}.</p>\n<ul class="styles">${[...k.engine.styles[key]].sort().map((s) => item(s, `${key} ${s}`)).join('')}</ul>`;
  }).join('\n')}
${refused.length ? `<h2>Recognised but not run</h2>
<p>The engine knows these styles and stops with a specific reason, such as a native library they need.</p>
${refused.map(([key, v]) => `<h3><code>${esc(key)}</code></h3>\n<ul class="styles">${[...v].sort().map((s) => item(s, `${key} ${s}`)).join('')}</ul>`).join('\n')}` : ''}
<p class="muted">Generated from the engine's own registry at version ${esc(k.version)}; documentation links are for LAMMPS commit <code>${esc(k.docIndex.commit.slice(0, 7))}</code>.</p>`;
  return { path, title, description, html: frame(k, { path, title, description, h1: 'LAMMPS commands and styles that run in the browser', body, crumbs: [[path, 'Supported commands']], type: 'CollectionPage' }) };
};

const examples = (k: Knowledge, path: string): SitePage => {
  const b = '../';
  const title = 'LAMMPS Example Notebooks: Water, CO2, Butane, Quartz, Ice | LAMMPS Web GUI';
  const description = `${k.examples.length} LAMMPS example notebooks that run in the browser: an SPC/E water box, CO2 and n-butane from molecule templates, and crystals from CIF files, with their input scripts.`;
  const body = `
<p class="lede">The MD Notebook comes with these example notebooks. Each one runs in the browser and carries its input files. Open one from the notebook menu (<strong>Open an example…</strong>), or download the notebook file.</p>
${appLink(b, 'notebook', 'Open the MD Notebook')}
${k.examples.map((e) => `<h2>${esc(e.name)}</h2>
<p>${esc(e.summary)}</p>
${e.files.length ? `<p class="muted">Input files: ${e.files.map((f) => `<code>${esc(f.name)}</code>`).join(', ')}.</p>` : ''}
<details><summary>LAMMPS input script</summary>${pre(e.script)}</details>
<p><a href="${b}notebooks/${esc(e.file)}" download>Download ${esc(e.file)}</a></p>`).join('\n')}`;
  return { path, title, description, html: frame(k, { path, title, description, h1: 'LAMMPS example notebooks', body, crumbs: [[path, 'Examples']], type: 'CollectionPage' }) };
};

/** The FAQ: every answer states what the app does today. */
export const FAQ: { q: string; a: string }[] = [
  { q: 'Can I run LAMMPS online without installing it?', a: 'Yes. LAMMPS Web GUI runs LAMMPS input scripts in a browser tab with an engine written for the browser. Open the MD Notebook, paste a script and press Run. There is nothing to install and no account.' },
  { q: 'Are my files uploaded anywhere?', a: 'No. Scripts, data files and trajectories are read and run in your browser. The site is static and has no server that receives your files.' },
  { q: 'How close are the results to native LAMMPS?', a: 'The engine is compared with native LAMMPS built from the same source commit on more than 2,700 parity cases, mostly at 1e-8 relative or tighter, on thermo output and per-atom positions, velocities and forces.' },
  { q: 'Which LAMMPS commands and styles are supported?', a: 'The common ones and many more: pair, bond, angle, dihedral and improper styles, Ewald and PPPM, thermostats and barostats, rigid bodies, SHAKE, minimization, Monte Carlo fixes and many computes and dump styles. The supported commands page lists them all. Anything else stops the run with an error that names it.' },
  { q: 'Does it use my GPU?', a: 'Yes, through WebGPU where your browser supports it. Otherwise forces run on several CPU threads. The Auto setting chooses for you.' },
  { q: 'Is this the official LAMMPS GUI?', a: 'No. It is an independent project and is not endorsed by the LAMMPS developers. They publish their own desktop program, LAMMPS-GUI.' },
  { q: 'Can I use it for teaching or research?', a: 'Yes. It is free for education and non-commercial research, with attribution and a citation in academic work. Commercial use needs a separate licence.' },
  { q: 'Can it write a CMake build script for native LAMMPS?', a: 'Yes. The Compiler Helper turns a choice of packages and an accelerator (GPU, KOKKOS, OpenMP and others) into a CMake build script.' },
  { q: 'Which file formats can the viewer open?', a: 'LAMMPS data files and dump trajectories, XYZ and extended XYZ, PDB and CIF.' },
];

const faq = (k: Knowledge, path: string): SitePage => {
  const b = '../';
  const title = 'LAMMPS Web GUI FAQ: Running LAMMPS in a Browser';
  const description = 'Answers about running LAMMPS online in a browser: installation, privacy, accuracy against native LAMMPS, supported commands, GPU use, licence and file formats.';
  const links: Record<number, string> = {
    0: `<a href="${b}run-lammps-online/">How to run a script</a>`,
    3: `<a href="${b}lammps-supported-commands/">Supported commands and styles</a>`,
    5: '<a href="https://docs.lammps.org/Howto_lammps_gui.html">LAMMPS-GUI in the LAMMPS documentation</a>',
    6: `<a href="${REPO}/blob/main/LICENSE">Licence</a>`,
    7: `<a href="${b}lammps-cmake-build/">CMake build helper</a>`,
    8: `<a href="${b}lammps-trajectory-viewer/">Structure Viewer</a>`,
  };
  const body = FAQ.map((f, i) => `<h2>${esc(f.q)}</h2>\n<p>${esc(f.a)}${links[i] ? ` ${links[i]}.` : ''}</p>`).join('\n');
  const extra = { mainEntity: FAQ.map((f) => ({ '@type': 'Question', name: f.q, acceptedAnswer: { '@type': 'Answer', text: f.a } })) };
  return { path, title, description, html: frame(k, { path, title, description, h1: 'Frequently asked questions', body, crumbs: [[path, 'FAQ']], type: 'FAQPage', extra }) };
};

const FEATURE_PAGES: { path: string; label: string; blurb: string; make: (k: Knowledge, path: string) => SitePage }[] = [
  { path: 'run-lammps-online/', label: 'Run LAMMPS online', blurb: 'Run LAMMPS input scripts in the browser, with thermo output and a 3D view.', make: runOnline },
  { path: 'lammps-input-script-generator/', label: 'Input script generator', blurb: 'Build and check LAMMPS input scripts as a flowchart.', make: scriptGenerator },
  { path: 'lammps-trajectory-viewer/', label: 'Trajectory viewer', blurb: 'View LAMMPS data and dump files, XYZ, PDB and CIF in 3D.', make: trajectoryViewer },
  { path: 'lammps-cmake-build/', label: 'CMake build helper', blurb: 'Get a CMake build script for native LAMMPS.', make: cmakeBuild },
  { path: 'lammps-supported-commands/', label: 'Supported commands', blurb: 'Every LAMMPS command and style the browser engine runs.', make: supported },
  { path: 'lammps-examples/', label: 'Example notebooks', blurb: 'Water, CO2, butane, quartz, ice and urea examples with their scripts.', make: examples },
  { path: 'faq/', label: 'FAQ', blurb: 'Questions about running LAMMPS in a browser.', make: faq },
];

const guidePage = (k: Knowledge, g: Knowledge['guides'][number]): SitePage => {
  const path = `guides/${g.id}/`;
  const file = GUIDES.find((x) => x.id === g.id)?.file ?? '';
  const title = `${g.title} | LAMMPS Web GUI`;
  const description = g.description;
  const body = `<p class="lede">${esc(g.description)}</p>
${blocksHtml(parseMarkdown(prepareGuide(g.text, file)))}
<p class="muted">${file ? `Source: <a href="${REPO}/blob/main/${esc(file)}">${esc(file)}</a> on GitHub. ` : ''}<a href="../">All guides</a>.</p>`;
  return { path, title, description, html: frame(k, { path, title, description, h1: g.title, body, crumbs: [['guides/', 'Guides'], [path, g.title]], type: 'TechArticle' }) };
};

const hub = (k: Knowledge, path: string): SitePage => {
  const b = '../';
  const title = 'LAMMPS Web GUI Guides: Run, Build and View LAMMPS in the Browser';
  const description = 'Guides to LAMMPS Web GUI: running LAMMPS input scripts online, the input script generator, the trajectory viewer, CMake builds, supported commands, examples and how the engine works.';
  const body = `
<p class="lede">LAMMPS Web GUI is a browser workbench for the LAMMPS molecular dynamics code. These pages describe what each part does, with the facts the app is built from.</p>
<h2>Features</h2>
<ul class="cards">${FEATURE_PAGES.map((p) => `<li><a href="${b}${p.path}">${esc(p.label)}</a><br>${esc(p.blurb)}</li>`).join('')}</ul>
<h2>Guides</h2>
<ul class="cards">${k.guides.map((g) => `<li><a href="${g.id}/">${esc(g.title)}</a><br>${esc(g.description)}</li>`).join('')}</ul>
<h2>For coding agents</h2>
<p>The <a href="${b}mcp/">LAMMPS MCP server</a> gives coding agents the LAMMPS documentation index, the script check and these guides. <a href="${b}llms.txt">llms.txt</a> is a short map of the site.</p>`;
  return { path, title, description, html: frame(k, { path, title, description, h1: 'Guides', body, crumbs: [[path, 'Guides']], type: 'CollectionPage' }) };
};

/** Every static page, the hub and the guides included (not the 404 page). */
export const sitePages = (k: Knowledge): SitePage[] => [
  hub(k, 'guides/'),
  ...FEATURE_PAGES.map((p) => p.make(k, p.path)),
  ...k.guides.map((g) => guidePage(k, g)),
];

export const notFoundPage = (k: Knowledge): string => frame(k, {
  path: '404.html', title: 'Page not found | LAMMPS Web GUI', description: 'This page does not exist on LAMMPS Web GUI.',
  h1: 'Page not found', crumbs: [], notFound: true,
  body: `<p class="lede">There is no page at this address.</p>
<p><a class="cta" href="${k.site}">Open LAMMPS Web GUI</a></p>
<ul>${FEATURE_PAGES.map((p) => `<li><a href="${k.site}${p.path}">${esc(p.label)}</a>: ${esc(p.blurb)}</li>`).join('')}
<li><a href="${k.site}guides/">All guides</a></li></ul>`,
});

/** public/sitemap.xml with a <url> for each page added before </urlset>. */
export const sitemapWith = (k: Knowledge, base: string, pages: SitePage[]): string => {
  const entries = pages.map((p) => {
    const img = /<img src="[^"]*guides\/img\/([^"]+)"/.exec(p.html);
    return `  <url>
    <loc>${esc(`${k.site}${p.path}`)}</loc>
    <changefreq>monthly</changefreq>
    <priority>${p.path === 'run-lammps-online/' || p.path === 'lammps-input-script-generator/' ? '0.9' : p.path.startsWith('guides/') && p.path !== 'guides/' ? '0.6' : '0.8'}</priority>${img ? `
    <image:image>
      <image:loc>${esc(`${k.site}guides/img/${img[1]}`)}</image:loc>
    </image:image>` : ''}
  </url>`;
  }).join('\n');
  if (!base.includes('</urlset>')) throw new Error('public/sitemap.xml has no </urlset>');
  return base.replace(/\s*<\/urlset>\s*$/, `\n${entries}\n</urlset>\n`);
};

/** Paths of the screenshots the pages show, for the build to copy into dist/guides/img/. */
export const screenshotFiles = (): string[] => [...new Set(Object.values(SCREENSHOTS).map((s) => s.file))];
