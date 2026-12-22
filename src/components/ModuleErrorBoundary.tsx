import React from 'react';

interface Props {
  /** The module's name, shown in the message. */
  name: string;
  children: React.ReactNode;
}

interface State {
  error: Error | null;
}

/**
 * Catches a render error inside one module, so a crash there (a malformed file, a bug) shows a message in that
 * module instead of blanking the whole page; the other modules, and the header to reach them, keep working.
 * A failed lazy chunk (an old tab after the site was redeployed) gets a Reload button, since only a reload
 * fetches the new file names.
 */
export class ModuleErrorBoundary extends React.Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error): void {
    console.error(`[LAMMPS Web GUI] ${this.props.name} stopped with an error:`, error);
  }

  render(): React.ReactNode {
    const { error } = this.state;
    if (!error) return this.props.children;
    const staleChunk = /dynamically imported module|Importing a module script failed|error loading dynamically/i.test(error.message);
    return (
      <div role="alert" className="flex h-full w-full flex-col items-center justify-center gap-3 p-8 text-center">
        <p className="text-sm font-semibold">{this.props.name} stopped with an error</p>
        <p className="max-w-md break-words text-xs leading-relaxed opacity-75">
          {staleChunk
            ? 'A part of the site did not load: the connection was interrupted, or a newer version was published while this tab was open. Reload to load it.'
            : error.message || String(error)}
        </p>
        <div className="flex gap-2">
          {!staleChunk && (
            <button
              type="button"
              onClick={() => this.setState({ error: null })}
              className="rounded-lg border border-current/30 px-3 py-1.5 text-xs opacity-90 hover:opacity-100"
            >
              Try again
            </button>
          )}
          <button
            type="button"
            onClick={() => window.location.reload()}
            className="rounded-lg border border-current/30 px-3 py-1.5 text-xs opacity-90 hover:opacity-100"
          >
            Reload the page
          </button>
        </div>
      </div>
    );
  }
}
