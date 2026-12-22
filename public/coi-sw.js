/*
 * Cross-origin isolation for static hosting that cannot set response headers (GitHub Pages).
 * SharedArrayBuffer, which the multi-threaded simulation engine uses to share atom data between
 * workers, needs a cross-origin-isolated page: the document must be served with
 * Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy (here credentialless,
 * so cross-origin resources such as web fonts still load without CORP headers). This service
 * worker adds both headers to every response it serves. src/coi.ts registers it and reloads the
 * page once so the document itself is served through it. Browsers without COEP credentialless
 * stay non-isolated and the engine falls back to message passing.
 *
 * It also repeats a download of the app's own scripts and styles that failed. A page or worker cannot do that itself:
 * browsers remember a failed import, so one dropped connection would leave the engine without that file until the page
 * is reloaded (src/engine/loadFailure.ts).
 */
const RETRY_AFTER = [300, 1200]; // ms before the second and the third request

const fetchAgain = async (request, own) => {
  for (let k = 0; ; k++) {
    const last = !own || k >= RETRY_AFTER.length;
    try {
      // a repeated request goes past the browser's cache, which may hold the failed answer
      const response = await fetch(!own ? request : k === 0 ? request.clone() : new Request(request.clone(), { cache: 'reload' }));
      // 404 too: right after an update some servers of the host do not have the new files yet
      if (last || response.ok || (response.status < 500 && response.status !== 404 && response.status !== 429)) return response;
    } catch (error) {
      if (last) throw error;
    }
    await new Promise((resolve) => setTimeout(resolve, RETRY_AFTER[k]));
  }
};

self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (event) => event.waitUntil(self.clients.claim()));

self.addEventListener('fetch', (event) => {
  let request = event.request;
  // requests that only read the cache across origins cannot be re-fetched here
  if (request.cache === 'only-if-cached' && request.mode !== 'same-origin') return;
  // COEP credentialless: no-cors requests to other origins go without credentials
  if (request.mode === 'no-cors' && new URL(request.url).origin !== self.location.origin) {
    request = new Request(request, { credentials: 'omit' });
  }
  const url = new URL(request.url);
  const own = request.method === 'GET' && url.origin === self.location.origin && /\/assets\/[^/]+\.(js|css)$/.test(url.pathname);
  event.respondWith(
    fetchAgain(request, own).then((response) => {
      if (response.status === 0) return response; // opaque: headers cannot be changed
      const headers = new Headers(response.headers);
      headers.set('Cross-Origin-Embedder-Policy', 'credentialless');
      headers.set('Cross-Origin-Opener-Policy', 'same-origin');
      return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
    }),
  );
});
