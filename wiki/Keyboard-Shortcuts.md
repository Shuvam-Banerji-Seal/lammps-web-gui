# Keyboard Shortcuts

Shortcuts act only in the module on screen. The Structure Viewer and the MD
Notebook stay loaded behind another module once opened, but their shortcuts
are paused while they are hidden.

## Script Builder

| Key | Action |
|---|---|
| `/` | Open the command palette and focus its search |
| `B` | Fork a concept at the selected step (or at the end of the pipeline); not in manual-script mode |
| `[` / `]` | Cycle which concept is taken at that fork (main line ⇄ each concept) |
| `F` | Fit the whole pipeline in view |
| `0` | Back to 100%, centred |
| `S` | Toggle flowchart ⇄ generated script |
| `C` | Toggle the Script check panel |
| `Delete` | Remove the selected step |
| `Esc` | Deselect, and close the connector menu / template menu / insert picker |
| `Ctrl+Z` | Undo (covers template loads, forks, promotes and deletes) |
| `Ctrl+Shift+Z` / `Ctrl+Y` | Redo |

On macOS `Cmd` works in place of `Ctrl`.

Shortcuts are ignored while a text field, number field, `<select>` or the
manual-script editor has focus, so typing never triggers them, and while a
modal dialog (the About box, the insert dialog, the browser storage drawer)
has focus. The single-key shortcuts also ignore `Alt` and `Ctrl`/`Cmd`
combinations, so browser and system shortcuts pass through.

See [[Concept Branching]] for what `B` and `[` / `]` operate on.

## Structure Viewer

Press `H` inside the viewer to see this list at any time.

| Key | Action |
|---|---|
| `Space` | Play / pause auto-rotation |
| `R` | Reset & fit view |
| `1` `2` `3` `4` | Ball & Stick · Space Fill · Wireframe · Licorice |
| `6` `0` | Element balls · Points |
| `V` | Next representation (also reaches Lines, Cubes, Glass and Flat discs, which have no digit) |
| `7` `8` `9` `5` | Camera: front · top · right · isometric |
| `←` `→` `↑` `↓` | Orbit camera |
| `+` / `−` | Zoom in / out (`=` and `_` work too) |
| `B` | Toggle bonds |
| `X` | Toggle simulation box |
| `L` | Toggle element labels (≤400 atoms) |
| `G` | Cycle lighting preset (studio → lab → outdoor → space → soft) |
| `T` | Cycle the colour theme (the five themes of the theme menu) |
| `O` | Toggle sidebar |
| `S` | Save PNG screenshot |
| `H` or `?` | Shortcut overlay |
| `Esc` | Close the overlay and clear the measurement selection (on a phone, also close the sidebar) |

Mouse/touch: orbit = drag · zoom = wheel / pinch · hover an atom for details.

Shortcuts are ignored while you're typing in a text field (such as the
paste-data box), while a modal dialog (the shortcut overlay, the About box)
has focus, and whenever `Ctrl`, `Cmd` or `Alt` is held.

## Measurement & trajectory

| Key | Action |
|---|---|
| Click atoms | Measure distance (2) → angle (3) → dihedral (4); click again to deselect; a fifth pick drops the oldest |
| `C` | Clear measurement selection |
| `,` / `.` | Previous / next trajectory frame (wraps around) |
| `P` | Play / pause trajectory playback (files with more than one frame) |

## MD Notebook

| Key | Action |
|---|---|
| `Shift+Enter` | In an input cell: run the cell. In a Markdown cell's editor: render it |
| `Ctrl+Shift+↑` / `Ctrl+Shift+↓` | Move the cell that has focus up / down |
| `Ctrl+S` | Save the notebook (asks for a name when it has none yet) |
| `Ctrl+O` | Open a saved notebook |
| `Esc` | Close the help panel, a dialog or menu, or the full-screen overlay |

On macOS `Cmd` works in place of `Ctrl`. `Ctrl+S` and `Ctrl+O` are left to the
browser when `Alt` is held. Double-click a rendered Markdown cell to edit it.
