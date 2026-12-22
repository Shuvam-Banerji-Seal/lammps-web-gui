/**
 * A file of the engine that did not arrive: a dropped connection, or a site that was updated while its page was open.
 *
 * Browsers remember a failed import. Measured in Chrome 149: once import() of a file has failed, importing it again in the
 * same page or worker fails at once, without a request. Only a new worker asks for the file again (client.ts); on the
 * published site the service worker (public/coi-sw.js) has repeated the download before the failure gets here.
 */
export class EngineLoadError extends Error {
  constructor(file: string | null) {
    super(`A part of the engine could not be loaded${file ? ` (${file})` : ''}. Check the internet connection, then use Reset session or Run all to load it again. `
      + 'If that does not help, reload the page: the site may have been updated while it was open.');
    this.name = 'EngineLoadError';
  }
}

/** Waits (ms) before the second and the third try of a worker whose files did not load. */
export const RETRY_AFTER: readonly number[] = [500, 2000];

/** Chrome: "Failed to fetch dynamically imported module: <url>", Firefox: "error loading dynamically imported module: <url>", Safari: "Importing a module script failed." */
const IMPORT_FAILED = /dynamically imported module|importing a module script failed/i;

/** The browser could not load a file (and not: the file ran and failed). */
export const isLoadError = (e: unknown): boolean => asLoadError(e) instanceof EngineLoadError;

/** An import's failure as an EngineLoadError; any other error unchanged. */
export const asLoadError = (e: unknown): unknown => {
  if (!(e instanceof Error) || !IMPORT_FAILED.test(e.message)) return e;
  return new EngineLoadError(/([^/\s?]+\.m?[jt]s)(\?\S*)?\s*$/.exec(e.message)?.[1] ?? null);
};
