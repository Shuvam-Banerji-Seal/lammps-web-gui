import { createContext, useContext, useEffect, useRef } from 'react';

/**
 * Whether the module that holds a component is the one on screen. The app keeps the MD Notebook and the
 * Structure Viewer mounted (hidden) after their first visit, so a running simulation, its outputs and a
 * loaded trajectory survive a switch to another module. Page-wide listeners in those modules (window
 * drops, Ctrl+S) read this so a hidden module does not act on what the visible one is doing.
 */
export const ModuleActiveContext = createContext(true);

export const useModuleActive = (): boolean => useContext(ModuleActiveContext);

/** The same value as a ref, for listeners registered once. */
export const useModuleActiveRef = (): { readonly current: boolean } => {
  const active = useModuleActive();
  const ref = useRef(active);
  useEffect(() => { ref.current = active; }, [active]);
  return ref;
};
