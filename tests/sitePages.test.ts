/**
 * The static pages for people and search engines (mcp/pages.ts, written into dist/ by mcp/build.mjs): each page has
 * its own title, description, canonical URL, one h1 and valid JSON-LD; every internal link points at a page, a file
 * the build writes or a file in public/; nothing read from the guides reaches the HTML unescaped; and the sitemap
 * lists every page.
 */
import { describe, expect, it } from 'vitest';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { buildKnowledge, type Knowledge } from '../mcp/knowledge';
import { readSources, SITE } from '../mcp/sources';
import { blocksHtml, FAQ, notFoundPage, prepareGuide, screenshotFiles, sitemapWith, sitePages, REPO, wikiLink } from '../mcp/pages';
import { parseMarkdown } from '../src/lammps/markdown';

const root = join(__dirname, '..');
const k: Knowledge = buildKnowledge(readSources(root));
const pages = sitePages(k);

/** The content of `<meta {attr}="{key}" content="...">`, found by plain string search (no pattern built from input). */
const meta = (html: string, attr: 'name' | 'property', key: string) => {
  const open = `<meta ${attr}="${key}" content="`;
  const at = html.indexOf(open);
  return at === -1 ? undefined : html.slice(at + open.length, html.indexOf('"', at + open.length));
};

describe('static pages', () => {
  it('cover the features, the hub and every guide, each at its own path', () => {
    const paths = pages.map((p) => p.path);
    expect(new Set(paths).size).toBe(paths.length);
    for (const p of ['guides/', 'run-lammps-online/', 'lammps-input-script-generator/', 'lammps-trajectory-viewer/',
      'lammps-cmake-build/', 'lammps-supported-commands/', 'lammps-examples/', 'faq/']) expect(paths).toContain(p);
    for (const g of k.guides) expect(paths).toContain(`guides/${g.id}/`);
  });

  it('have a unique title and description of search-result length, a canonical URL and one h1', () => {
    expect(new Set(pages.map((p) => p.title)).size).toBe(pages.length);
    expect(new Set(pages.map((p) => p.description)).size).toBe(pages.length);
    for (const p of pages) {
      expect(p.title.length, p.path).toBeLessThanOrEqual(75);
      expect(p.description.length, p.path).toBeGreaterThanOrEqual(50);
      expect(p.description.length, p.path).toBeLessThanOrEqual(200);
      expect(p.html).toContain(`<link rel="canonical" href="${k.site}${p.path}">`);
      expect(p.html.match(/<h1>/g)?.length, p.path).toBe(1);
      expect(meta(p.html, 'property', 'og:url')).toBe(`${k.site}${p.path}`);
      expect(meta(p.html, 'name', 'twitter:card')).toBe('summary_large_image');
      expect(p.html).not.toContain('noindex');
    }
  });

  it('carry JSON-LD that parses, with breadcrumbs, and an FAQPage whose questions are on the page', () => {
    for (const p of pages) {
      const blocks = [...p.html.matchAll(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/g)];
      expect(blocks.length, p.path).toBe(1);
      const ld = JSON.parse(blocks[0][1]) as { '@graph': Record<string, unknown>[] };
      const page = ld['@graph'][0];
      expect(page.url).toBe(`${k.site}${p.path}`);
      const crumbs = ld['@graph'].find((n) => n['@type'] === 'BreadcrumbList') as { itemListElement: { item: string }[] };
      expect(crumbs.itemListElement.at(-1)?.item).toBe(`${k.site}${p.path}`);
    }
    const faq = pages.find((p) => p.path === 'faq/')!;
    const ld = JSON.parse(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/.exec(faq.html)![1]) as { '@graph': { '@type': string; mainEntity?: { name: string }[] }[] };
    expect(ld['@graph'][0]['@type']).toBe('FAQPage');
    expect(ld['@graph'][0].mainEntity?.map((q) => q.name)).toEqual(FAQ.map((f) => f.q));
    for (const f of FAQ) expect(faq.html).toContain(`<h2>${f.q.replace(/'/g, '&#39;')}</h2>`);
  });

  it('link only to pages, built files or files in public/, and images have alt text and a size', () => {
    const paths = new Set(['', ...pages.map((p) => p.path)]);
    const built = new Set(['llms.txt', 'mcp/', ...screenshotFiles().map((f) => `guides/img/${f}`)]);
    for (const p of pages) {
      const depth = p.path.split('/').filter(Boolean).length;
      for (const [, href] of p.html.matchAll(/(?:href|src)="([^"]*)"/g)) {
        if (/^(https?:|mailto:|#)/.test(href)) continue;
        const ups = href.match(/^(\.\.\/)*/)![0].length / 3;
        const dir = p.path.split('/').filter(Boolean).slice(0, depth - ups).join('/');
        const target = `${dir ? `${dir}/` : ''}${href.slice(ups * 3)}`.replace(/\?.*$/, '');
        const ok = paths.has(target) || built.has(target) || existsSync(join(root, 'public', target));
        expect(ok, `${p.path}: ${href}`).toBe(true);
      }
      for (const [img] of p.html.matchAll(/<img [^>]*>/g)) {
        expect(img, p.path).toMatch(/ alt="[^"]{20,}"/);
        expect(img, p.path).toMatch(/ width="\d+" height="\d+"/);
      }
    }
    for (const f of screenshotFiles()) expect(existsSync(join(root, 'docs', 'screenshots', f)), f).toBe(true);
  });

  it('link into the app with ?module= for each module page', () => {
    const want: Record<string, string> = {
      'run-lammps-online/': 'notebook', 'lammps-input-script-generator/': 'builder',
      'lammps-trajectory-viewer/': 'viewer', 'lammps-cmake-build/': 'compiler',
    };
    for (const [path, mod] of Object.entries(want)) {
      expect(pages.find((p) => p.path === path)!.html).toContain(`href="../?module=${mod}"`);
    }
  });

  it('show the template scripts and the engine styles from the knowledge', () => {
    const gen = pages.find((p) => p.path === 'lammps-input-script-generator/')!.html;
    for (const t of k.templates) expect(gen).toContain(t.label.replace(/&/g, '&amp;'));
    const sup = pages.find((p) => p.path === 'lammps-supported-commands/')!.html;
    expect(sup).toContain('<a href="https://docs.lammps.org/pair_lj.html">lj/cut</a>');
    expect(sup).toContain('<a href="https://docs.lammps.org/fix_nh.html">nvt</a>');
  });
});

describe('guides as HTML', () => {
  it('point relative links at the file on GitHub, cap headings at ### and drop the title line', () => {
    const md = prepareGuide('# Title\n\nSee [the module](../../src/engine-gpl/README.md#use) and [docs](https://docs.lammps.org/run.html).\n\n#### Deep\n```\n#### code\n```\n', 'docs/design/notebook.md');
    expect(md).not.toContain('# Title');
    expect(md).toContain(`[the module](${REPO}/blob/main/src/engine-gpl/README.md#use)`);
    expect(md).toContain('[docs](https://docs.lammps.org/run.html)');
    expect(md).toContain('### Deep');
    expect(md).toContain('#### code');
  });

  it('escape everything: raw HTML and unsafe links stay text', () => {
    const html = blocksHtml(parseMarkdown('<script>alert(1)</script> [x](javascript:alert(1)) "q" & \'a\'\n\n```\n</code><img src=x>\n```'));
    expect(html).not.toMatch(/<script|<img|href="javascript/);
    expect(html).toContain('&lt;script&gt;');
    expect(html).toContain('&lt;/code&gt;&lt;img src=x&gt;');
  });

  it('turn GitHub wiki links into links: to the guide on this site, or to the wiki file on GitHub', () => {
    expect(wikiLink('Script Check')).toBe(`${SITE}guides/script-check/`);
    expect(wikiLink('Concept Branching')).toBe(`${REPO}/blob/main/wiki/Concept-Branching.md`);
    const md = prepareGuide('See [[Concept Branching]] and [[the formats|File Formats]].\n\n```\n[[Not A Link]]\n```\n', 'wiki/Script-Check.md');
    expect(md).toContain(`[Concept Branching](${REPO}/blob/main/wiki/Concept-Branching.md)`);
    expect(md).toContain(`[the formats](${SITE}guides/file-formats/)`);
    expect(md).toContain('[[Not A Link]]');
    const html = blocksHtml(parseMarkdown(md));
    expect(html).toContain(`<a href="${REPO}/blob/main/wiki/Concept-Branching.md">Concept Branching</a>`);
  });

  it('leave no wiki link as text, and point every one at a page that exists', () => {
    for (const g of k.guides) {
      const p = pages.find((x) => x.path === `guides/${g.id}/`)!;
      expect(p.html, g.id).not.toMatch(/\[\[[^\]]+\]\]/);
      for (const m of g.text.matchAll(/\[\[(?:[^\]|]+\|)?([^\]]+)\]\]/g)) {
        expect(existsSync(join(root, 'wiki', `${m[1].trim().replace(/\s+/g, '-')}.md`)), m[0]).toBe(true);
      }
    }
  });

  it('render every guide with its headings and code blocks', () => {
    for (const g of k.guides) {
      const p = pages.find((x) => x.path === `guides/${g.id}/`)!;
      expect(p.html.length, g.id).toBeGreaterThan(g.text.length * 0.8);
      expect(p.html, g.id).toMatch(/<h2>/);
    }
  });
});

describe('404 page and sitemap', () => {
  it('404.html is noindex and links absolutely to the app and the pages', () => {
    const html = notFoundPage(k);
    expect(html).toContain('<meta name="robots" content="noindex">');
    expect(html).not.toContain('rel="canonical"');
    expect(html).toContain(`href="${k.site}run-lammps-online/"`);
    expect(html).not.toMatch(/href="\.\.\//);
  });

  it('the sitemap keeps public/sitemap.xml and adds every page once', () => {
    const base = readFileSync(join(root, 'public', 'sitemap.xml'), 'utf8');
    const xml = sitemapWith(k, base, pages);
    expect(xml).toContain('<video:video>');
    const locs = [...xml.matchAll(/<loc>([^<]+)<\/loc>/g)].map((m) => m[1]);
    expect(new Set(locs).size).toBe(locs.length);
    expect(locs).toContain(k.site);
    for (const p of pages) expect(locs).toContain(`${k.site}${p.path}`);
    expect(xml.trim().endsWith('</urlset>')).toBe(true);
    expect(xml.match(/<urlset/g)?.length).toBe(1);
  });
});
