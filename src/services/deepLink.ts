/**
 * Links that open a given module: `?module=notebook` (also `builder`, `compiler`, `viewer`, and the
 * spelled-out names below). The guide pages under /lammps-web-gui/ link into the app this way, and the
 * app writes the parameter back as the user switches modules, so a copied address opens the same module.
 * A viewer share link (`?s=…`, src/services/viewState.ts) with no module parameter opens the viewer.
 */
const ALIASES: Record<string, string> = {
  builder: 'builder', 'script-builder': 'builder', script: 'builder',
  compiler: 'compiler', 'compiler-helper': 'compiler', cmake: 'compiler',
  viewer: 'viewer', 'structure-viewer': 'viewer', view: 'viewer',
  notebook: 'notebook', 'md-notebook': 'notebook', run: 'notebook',
  nativetest: 'nativetest', 'native-tests': 'nativetest',
};

export const MODULE_PARAM = 'module';

/** The module a location asks for, if it names one of `known`; otherwise null. */
export const moduleFromUrl = <M extends string>(loc: { search: string }, known: readonly M[]): M | null => {
  let params: URLSearchParams;
  try { params = new URLSearchParams(loc.search); } catch { return null; }
  const raw = params.get(MODULE_PARAM);
  if (raw !== null) {
    const id = ALIASES[raw.trim().toLowerCase()];
    return id !== undefined && (known as readonly string[]).includes(id) ? (id as M) : null;
  }
  if (params.has('s') && (known as readonly string[]).includes('viewer')) return 'viewer' as M;
  return null;
};

/** The same address with `?module=` set to `id` (other parameters kept). */
export const urlWithModule = (href: string, id: string): string => {
  const url = new URL(href);
  url.searchParams.set(MODULE_PARAM, id);
  return url.toString();
};
