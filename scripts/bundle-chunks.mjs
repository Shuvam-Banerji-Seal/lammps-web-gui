/**
 * Which host-* chunks of a production build the page itself loads (used by check-bundle-size.mjs).
 *
 * In the page build, chunks made only of engine code are named host-*.js (vite.config.ts). Most of them belong to
 * the main-thread fallback copy of the engine, which the page reaches only through the fallback entry host-host-*.js
 * and its preload list. A few are shared with the page's own code (e.g. atoms.ts through engine/view, the gunzip
 * that the viewer uses for .gz files); those load with the page, so the budget counts them as lazy page code.
 *
 * A host-* chunk is page-loaded when a page chunk (a .js chunk whose name starts with neither "host-" nor
 * "engine") imports it statically or with import(), unless it is the fallback entry host-host-*, or when a
 * page-loaded host-* chunk imports it statically. An import() inside a shared host-* chunk is not followed: it runs
 * only when that engine function runs, and the page calls engine code for its own needs only (today device.ts's
 * import() of the WebGPU backend sits in probeDevice, which only the fallback engine, engine/host.ts, calls). A name that only appears in a preload list (a quoted
 * "assets/host-..." string, as in __vite__mapDeps) is not an import.
 */

const QUOTED_HOST = String.raw`["'\x60]\.\/(host-[^"'\x60]+\.js)["'\x60]`;
const STATIC_IMPORT = new RegExp(String.raw`(?:\bfrom|\bimport)\s*` + QUOTED_HOST, 'g');
const DYNAMIC_IMPORT = new RegExp(String.raw`\bimport\(\s*` + QUOTED_HOST, 'g');

/** host-* chunk names that `text` imports statically. */
export const staticHostImports = (text) => [...text.matchAll(STATIC_IMPORT)].map((m) => m[1]);

/** host-* chunk names that `text` loads with import(). */
export const dynamicHostImports = (text) => [...text.matchAll(DYNAMIC_IMPORT)].map((m) => m[1]);

const isPageChunk = (name) => name.endsWith('.js') && !/^(host-|engine)/.test(name);
const isFallbackEntry = (name) => /^host-host-/.test(name);

/**
 * The host-* chunks the page loads.
 * @param {Iterable<string>} names the .js file names in dist/assets
 * @param {(name: string) => string} read the text of one of them
 * @returns {Set<string>}
 */
export const pageLoadedHostChunks = (names, read) => {
  const pending = [];
  for (const name of names) {
    if (!isPageChunk(name)) continue;
    const text = read(name);
    for (const dep of [...staticHostImports(text), ...dynamicHostImports(text)]) {
      if (!isFallbackEntry(dep)) pending.push(dep);
    }
  }
  const loaded = new Set();
  while (pending.length > 0) {
    const name = pending.pop();
    if (loaded.has(name)) continue;
    loaded.add(name);
    for (const dep of staticHostImports(read(name))) if (!isFallbackEntry(dep)) pending.push(dep);
  }
  return loaded;
};
