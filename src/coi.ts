/**
 * Registers public/coi-sw.js, which serves the app with the COOP/COEP headers that make it
 * cross-origin isolated (needed for SharedArrayBuffer, i.e. shared-memory simulation threads),
 * and reloads once so the page is served through it. GitHub Pages cannot send those headers
 * itself. Nothing happens when the page is already isolated (a host that sends the headers), in
 * development, without service workers, or after one reload attempt (a browser that does not
 * support COEP credentialless stays non-isolated and the engine uses message passing).
 *
 * An isolated page clears the attempt, so a later hard reload (Shift+Reload bypasses the service
 * worker and loads the page without isolation) reloads once more instead of staying without
 * shared-memory threads for the rest of the tab's life.
 */
export const ensureCrossOriginIsolation = (): void => {
  if (typeof window === 'undefined' || !import.meta.env.PROD) return;
  const flag = 'coi-reload-attempted';
  if (window.crossOriginIsolated) {
    try { sessionStorage.removeItem(flag); } catch { /* storage blocked */ }
    return;
  }
  if (!window.isSecureContext || !('serviceWorker' in navigator)) return;
  const base = import.meta.env.BASE_URL;
  let attempted = false;
  try { attempted = sessionStorage.getItem(flag) === '1'; } catch { attempted = true; }
  const reloadOnce = () => {
    if (attempted) return;
    try { sessionStorage.setItem(flag, '1'); } catch { return; }
    window.location.reload();
  };
  navigator.serviceWorker.register(`${base}coi-sw.js`, { scope: base }).then((reg) => {
    // already controlled but still not isolated: the browser lacks COEP credentialless
    if (navigator.serviceWorker.controller) return;
    if (reg.active) { reloadOnce(); return; }
    const sw = reg.installing ?? reg.waiting;
    sw?.addEventListener('statechange', () => { if (sw.state === 'activated') reloadOnce(); });
  }, (err: unknown) => {
    console.warn('cross-origin isolation service worker not registered; shared-memory threads are unavailable', err);
  });
};
