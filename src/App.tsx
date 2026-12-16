import React, { Suspense, lazy, useCallback, useEffect, useRef, useState } from 'react';
import ScriptBuilder from './components/workbench/ScriptBuilder';
import { FlaskConical, FileCode2, Hammer, Atom as AtomIcon, NotebookPen, Info, X, ExternalLink, HardDrive, TestTubes } from 'lucide-react';
import { getThemeTokens, initialTheme, isDarkTheme, nextTheme, THEMES, THEME_STORAGE_KEY, themeColor, Theme } from './theme';
import { browserStore } from './services/persistence';
import type { BuilderIncoming } from './lammps/notebookBridge';
import type { ViewerIncomingFile } from './components/workbench/ViewerModule';
import { ModuleActiveContext } from './components/workbench/moduleVisibility';
import { ModuleErrorBoundary } from './components/ModuleErrorBoundary';
import { moduleFromUrl, urlWithModule } from './services/deepLink';

// The 3D viewer carries three.js and @react-three; load it only when it is opened, so the first paint of
// the Script Builder does not wait for them.
const ViewerModule = lazy(() => import('./components/workbench/ViewerModule'));
// The notebook carries the MD engine; load it only when it is opened.
const Notebook = lazy(() => import('./components/workbench/Notebook'));
// The compiler helper (its CMake option tables) is a tab people open rarely, so it loads on first use
// and keeps the startup bundle under its budget.
const CompilerHelper = lazy(() => import('./components/workbench/CompilerHelper'));
// The browser-storage drawer, loaded when it is first opened.
const StoragePanel = lazy(() => import('./components/workbench/StoragePanel'));
// Native Tests (comparison with the user's own LAMMPS builds) loads when its tab is opened.
const NativeTests = lazy(() => import('./components/workbench/NativeTests'));

type Module = 'builder' | 'compiler' | 'viewer' | 'notebook' | 'nativetest';

const MODULES: { id: Module; label: string; icon: React.ReactNode; hint: string }[] = [
  { id: 'builder', label: 'Script Builder', icon: <FileCode2 size={15} />, hint: 'Build LAMMPS input scripts visually' },
  { id: 'compiler', label: 'Compiler Helper', icon: <Hammer size={15} />, hint: 'Generate clone + CMake build commands' },
  { id: 'viewer', label: 'Structure Viewer', icon: <AtomIcon size={15} />, hint: '3D visualization of LAMMPS/XYZ/PDB/CIF files' },
  { id: 'notebook', label: 'MD Notebook', icon: <NotebookPen size={15} />, hint: 'Run small LAMMPS-style simulations in the browser (WebGPU or CPU)' },
  { id: 'nativetest', label: 'Native Tests', icon: <TestTubes size={15} />, hint: 'Compare the browser engine with your own LAMMPS builds (serial, MPI, OpenMP, GPU, KOKKOS)' },
];

const MODULE_KEY = 'm3d.activeModule';
const loadLastModule = (): Module => {
  // the pairing link the native-test runner prints (#bench=...&token=...) opens Native Tests
  if (typeof window !== 'undefined' && /(^#|&)bench=/.test(window.location.hash)) return 'nativetest';
  try {
    const v = localStorage.getItem(MODULE_KEY);
    if (v === 'builder' || v === 'compiler' || v === 'viewer' || v === 'notebook' || v === 'nativetest') return v;
  } catch { /* storage unavailable */ }
  return 'builder';
};

/**
 * LAMMPS Web GUI — five modules:
 *  1. Script Builder (primary): visual LAMMPS input construction + flowchart
 *  2. Compiler Helper: package/accelerator selection → build commands
 *  3. Structure Viewer: the original 3D visualizer
 *  4. MD Notebook: runs a documented LAMMPS input subset in the browser
 *  5. Native Tests: compares the browser engine with the user's own LAMMPS builds (native-bench/)
 *
 * Global light/dark theme (warm coffee-green dark) is owned here and passed
 * to every module so switching modules never loses your look. The active
 * module and theme persist across reloads.
 */
const REPO_URL = 'https://github.com/Shuvam-Banerji-Seal/lammps-web-gui';

const App: React.FC = () => {
  const [module, setModule] = useState<Module>(() => {
    const linked = moduleFromUrl(window.location, ['builder', 'compiler', 'viewer', 'notebook', 'nativetest']);
    return linked ?? loadLastModule();
  });
  /** Modules opened at least once; the viewer and the notebook stay mounted after that. */
  const [visited, setVisited] = useState<ReadonlySet<Module>>(() => new Set([module]));
  useEffect(() => {
    setVisited(prev => (prev.has(module) ? prev : new Set(prev).add(module)));
  }, [module]);
  /** A script the Script Builder sent to the notebook, until the notebook places it. */
  const [notebookInbox, setNotebookInbox] = useState<string | null>(null);
  const [builderInbox, setBuilderInbox] = useState<BuilderIncoming | null>(null);
  /** A run file the MD Notebook sent to the Structure Viewer, until the viewer loads it. */
  const [viewerInbox, setViewerInbox] = useState<ViewerIncomingFile | null>(null);
  const [theme, setTheme] = useState<Theme>(initialTheme);
  const [aboutOpen, setAboutOpen] = useState(false);
  /** The browser-storage drawer; `storageUsed` keeps it mounted (lazy chunk loaded) after the first open. */
  const [storageOpen, setStorageOpen] = useState(false);
  const [storageUsed, setStorageUsed] = useState(false);
  const storageButtonRef = useRef<HTMLButtonElement>(null);
  const aboutDialogRef = useRef<HTMLDivElement>(null);
  const aboutCloseRef = useRef<HTMLButtonElement>(null);
  /** Element that had focus when the dialog opened — focus returns there. */
  const aboutReturnFocus = useRef<HTMLElement | null>(null);

  const openAbout = useCallback(() => {
    aboutReturnFocus.current = document.activeElement as HTMLElement | null;
    setAboutOpen(true);
  }, []);
  const closeAbout = useCallback(() => setAboutOpen(false), []);

  // ARIA APG modal dialog: focus moves in on open, Escape closes, Tab stays
  // inside, and focus returns to the trigger on close (WCAG 2.4.3).
  useEffect(() => {
    if (!aboutOpen) return;
    aboutCloseRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') { e.preventDefault(); setAboutOpen(false); return; }
      if (e.key !== 'Tab' || !aboutDialogRef.current) return;
      const focusable = aboutDialogRef.current.querySelectorAll<HTMLElement>(
        'a[href], button:not([disabled]), [tabindex]:not([tabindex="-1"])',
      );
      if (focusable.length === 0) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
      else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
    };
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('keydown', onKey);
      aboutReturnFocus.current?.focus?.();
    };
  }, [aboutOpen]);
  const ct = getThemeTokens(theme);

  const switchModule = (m: Module) => {
    setModule(m);
    try { localStorage.setItem(MODULE_KEY, m); } catch { /* non-fatal */ }
    // keep the address in step, so a copied link opens the same module
    try { window.history.replaceState(window.history.state, '', urlWithModule(window.location.href, m)); } catch { /* non-fatal */ }
  };

  const chooseTheme = useCallback((next: Theme) => {
    setTheme(next);
    try { localStorage.setItem(THEME_STORAGE_KEY, next); } catch { /* non-fatal */ }
  }, []);

  /** Next theme in THEMES order (the ViewerModule shortcut and sidebar item). */
  const cycleTheme = useCallback(() => chooseTheme(nextTheme(theme)), [theme, chooseTheme]);

  // Keep the browser UI colour (mobile address bar, etc.) in step with the page.
  useEffect(() => {
    try {
      document.querySelector<HTMLMetaElement>('meta[name="theme-color"]')?.setAttribute('content', themeColor(theme));
      // the page behind the app (seen on overscroll / mobile bounce) follows the theme too
      document.body.style.backgroundColor = themeColor(theme);
      document.documentElement.style.colorScheme = isDarkTheme(theme) ? 'dark' : 'light';
    } catch { /* non-fatal */ }
  }, [theme]);

  return (
    <div className={`flex h-dvh w-full flex-col overflow-hidden font-sans ${ct.bg} ${ct.text}`}>
      {/* Top-level module switcher */}
      <header className={`flex h-12 shrink-0 items-center justify-between border-b px-2 sm:px-4 ${ct.panel}`}>
        <div className="flex min-w-0 items-center gap-2">
          <div className="flex min-w-0 items-center gap-1.5">
            <FlaskConical size={18} aria-hidden="true" className={`shrink-0 ${ct.accentText}`} />
            <h1 className="sr-only truncate text-sm font-bold tracking-tight sm:not-sr-only sm:inline">LAMMPS Web GUI</h1>
            {/*
              Author credit. LICENSE §3.2 requires a legible, permanently
              reachable attribution in any deployed build — do not remove,
              shrink or hide this, and keep the About dialog reachable.
            */}
            <button
              onClick={openAbout}
              title="About, credits and licence"
              aria-label="About, credits and licence"
              className={`flex min-h-6 min-w-6 shrink-0 items-center justify-center gap-1 rounded-md px-1.5 py-1 text-[11px] transition-colors ${ct.muted} ${ct.hoverSurface}`}
            >
              <Info size={12} />
              <span className="hidden whitespace-nowrap md:inline">by Shuvam Banerji Seal</span>
            </button>
          </div>
        </div>
        <div className="flex items-center gap-1 sm:gap-2">
          <nav className="flex items-center gap-1" aria-label="Modules">
            {MODULES.map(m => (
              <button
                key={m.id}
                onClick={() => switchModule(m.id)}
                title={m.hint}
                aria-label={m.label}
                aria-current={module === m.id ? 'page' : undefined}
                className={`flex items-center gap-1 rounded-lg px-1.5 py-1.5 text-xs font-medium transition-colors sm:gap-1.5 sm:px-3 ${
                  module === m.id
                    ? ct.active
                    : `${ct.muted} ${ct.hoverSurface} border border-transparent`
                }`}
              >
                {m.icon}
                <span className="hidden sm:inline">{m.label}</span>
              </button>
            ))}
          </nav>
          <button
            ref={storageButtonRef}
            type="button"
            onClick={() => { setStorageUsed(true); setStorageOpen(true); }}
            title="Browser storage: files kept in this browser for the notebook, scripts and viewer"
            aria-label="Browser storage"
            aria-haspopup="dialog"
            aria-expanded={storageOpen}
            className={`flex min-h-6 min-w-6 shrink-0 items-center justify-center rounded-lg px-1.5 py-1.5 text-xs transition-colors sm:px-2 ${ct.muted} ${ct.hoverSurface}`}
          >
            <HardDrive size={15} aria-hidden="true" />
          </button>
          <select
            aria-label="Color theme"
            title="Color theme"
            value={theme}
            onChange={e => chooseTheme(e.target.value as Theme)}
            className={`max-w-[4.75rem] cursor-pointer rounded-lg px-1 py-1.5 text-xs transition-colors sm:max-w-none sm:px-2 ${ct.button} ${ct.text}`}
          >
            {THEMES.map(t => (
              <option key={t.id} value={t.id}>{t.label}</option>
            ))}
          </select>
        </div>
      </header>

      <main className="min-h-0 flex-1">
        {module === 'builder' && (
          <ModuleErrorBoundary name="The Script Builder">
            <ScriptBuilder theme={theme} onOpenViewer={() => switchModule('viewer')}
              onRunInNotebook={(script) => { setNotebookInbox(script); switchModule('notebook'); }}
              incoming={builderInbox} onIncomingTaken={() => setBuilderInbox(null)} />
          </ModuleErrorBoundary>
        )}
        {module === 'compiler' && (
          <ModuleErrorBoundary name="The Compiler Helper">
            <Suspense fallback={<div className={`p-6 text-sm ${ct.muted}`}>Loading the compiler helper…</div>}>
              <CompilerHelper theme={theme} />
            </Suspense>
          </ModuleErrorBoundary>
        )}
        {/* The viewer and the notebook stay mounted (hidden) once opened, so a running simulation, its
            outputs and a loaded trajectory survive a switch to another module. */}
        {(visited.has('viewer') || module === 'viewer') && (
          <div className="h-full" hidden={module !== 'viewer'}>
            <ModuleActiveContext.Provider value={module === 'viewer'}>
              <ModuleErrorBoundary name="The Structure Viewer">
                <Suspense fallback={<div className={`p-6 text-sm ${ct.muted}`}>Loading the 3D viewer…</div>}>
                  <ViewerModule theme={theme} onToggleTheme={cycleTheme}
                    incomingFile={viewerInbox} onIncomingFileTaken={() => setViewerInbox(null)} />
                </Suspense>
              </ModuleErrorBoundary>
            </ModuleActiveContext.Provider>
          </div>
        )}
        {(visited.has('notebook') || module === 'notebook') && (
          <div className="h-full" hidden={module !== 'notebook'}>
            <ModuleActiveContext.Provider value={module === 'notebook'}>
              <ModuleErrorBoundary name="The MD Notebook">
                <Suspense fallback={<div className={`p-6 text-sm ${ct.muted}`}>Loading the notebook…</div>}>
                  <Notebook theme={theme} incoming={notebookInbox} onIncomingTaken={() => setNotebookInbox(null)}
                    onOpenInBuilder={(script) => { setBuilderInbox({ text: script, name: 'From MD Notebook' }); switchModule('builder'); }}
                    onOpenInViewer={(file) => { setViewerInbox(file); switchModule('viewer'); }} />
                </Suspense>
              </ModuleErrorBoundary>
            </ModuleActiveContext.Provider>
          </div>
        )}
        {module === 'nativetest' && (
          <ModuleErrorBoundary name="Native Tests">
            <Suspense fallback={<div className={`p-6 text-sm ${ct.muted}`}>Loading the native tests…</div>}>
              <NativeTests theme={theme} />
            </Suspense>
          </ModuleErrorBoundary>
        )}
      </main>

      {storageUsed && (
        <Suspense fallback={null}>
          <StoragePanel theme={theme} open={storageOpen}
            onClose={() => { setStorageOpen(false); storageButtonRef.current?.focus(); }}
            onOpenInNotebook={(script) => { setNotebookInbox(script); switchModule('notebook'); }}
            onOpenInBuilder={(file) => { setBuilderInbox(file); switchModule('builder'); }}
            onOpenInViewer={(file) => { setViewerInbox(file); switchModule('viewer'); }} />
        </Suspense>
      )}

      {aboutOpen && (
        <div
          className="fixed inset-0 z-[70] flex items-center justify-center bg-black/60 p-4"
          onClick={closeAbout}
          role="dialog"
          aria-modal="true"
          aria-label="About LAMMPS Web GUI"
        >
          <div
            ref={aboutDialogRef}
            className={`max-h-[85vh] w-full max-w-lg overflow-y-auto rounded-2xl border p-6 shadow-2xl ${ct.card}`}
            onClick={e => e.stopPropagation()}
          >
            <div className="mb-4 flex items-start justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <FlaskConical size={22} aria-hidden="true" className={`shrink-0 ${ct.accentText}`} />
                <div>
                  <h2 className="text-base font-bold tracking-tight">LAMMPS Web GUI</h2>
                  <p className={`text-[11px] ${ct.muted}`}>
                    Created by <span className="font-semibold">Shuvam Banerji Seal</span>
                  </p>
                </div>
              </div>
              <button
                ref={aboutCloseRef}
                onClick={closeAbout}
                className={`shrink-0 rounded-lg p-1.5 ${ct.button}`}
                aria-label="Close about dialog"
              >
                <X size={16} />
              </button>
            </div>

            <p className={`text-xs leading-relaxed ${ct.muted}`}>
              A browser-based LAMMPS workbench: a branching visual script builder that
              validates its output against the official command-ordering rules, a CMake
              compiler helper, and a GPU-accelerated structure and trajectory viewer.
              Everything runs locally — no file you open ever leaves your browser.
            </p>

            <div className={`mt-4 rounded-xl border p-3 text-xs leading-relaxed ${ct.stat}`}>
              <p className="font-semibold">Free for education and non-commercial research.</p>
              <p className={`mt-1 ${ct.muted}`}>
                Attribution to Shuvam Banerji Seal is required, including a citation in
                academic work. Commercial use needs a separate written licence and carries
                a revenue share.
              </p>
            </div>

            <div className="mt-4 grid gap-1.5">
              {[
                { label: 'Guides and documentation', href: `${import.meta.env.BASE_URL}guides/` },
                { label: 'Source repository', href: REPO_URL },
                { label: 'Licence (educational / non-commercial)', href: `${REPO_URL}/blob/main/LICENSE` },
                { label: 'Commercial licensing', href: `${REPO_URL}/blob/main/COMMERCIAL.md` },
                { label: 'How to cite', href: `${REPO_URL}/blob/main/CITATION.cff` },
                { label: 'LAMMPS documentation (docs.lammps.org)', href: 'https://docs.lammps.org' },
              ].map(l => (
                <a
                  key={l.href}
                  href={l.href}
                  target="_blank"
                  rel="noopener noreferrer"
                  className={`flex items-center justify-between rounded-lg px-3 py-2 text-xs font-medium transition-colors ${ct.button}`}
                >
                  {l.label}
                  <ExternalLink size={12} className="shrink-0 opacity-60" />
                </a>
              ))}
            </div>

            <p className={`mt-4 text-[10px] leading-relaxed ${ct.muted}`}>
              LAMMPS is a separate project of Sandia National Laboratories and the LAMMPS
              Developers. This tool is independent and is not affiliated with or endorsed
              by it. Generated scripts and build commands are aids — always verify them
              against the official documentation before running production work.
            </p>
          </div>
        </div>
      )}
    </div>
  );
};

export default App;
