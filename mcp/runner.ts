/**
 * What the MCP server (server.ts, transport-free) needs to run LAMMPS: implemented on the user's machine by
 * run/manager.ts, and by a stand-in in the tests.
 */
export interface InputFile {
  name: string;
  /** The text of the file, or the absolute path of a file on this machine. */
  text?: string;
  path?: string;
}

export interface RunRequest {
  script: string;
  files: InputFile[];
  backend: 'auto' | 'cpu' | 'webgpu';
  /** CPU threads; 0 lets the engine choose. */
  threads: number;
  partitions: number;
  /** Where the files of the run go when it ends (an absolute path), if anywhere. */
  outputDir: string | null;
  overwrite: boolean;
}

export interface RunSnapshot {
  id: string;
  status: 'starting' | 'running' | 'finished' | 'stopped' | 'error';
  engine: string;
  notes: string[];
  rows: Record<string, number>[];
  /** Thermo rows past the most a run keeps. */
  rowsDropped: number;
  log: string;
  error: string | null;
  speed: string | null;
  seconds: number;
  files: { name: string; chars: number }[];
  /** The files written to output_dir. */
  saved: string[];
}

export interface MachineReport {
  node: string;
  platform: string;
  cores: number;
  browser: string | null;
  browserProblem: string | null;
  gpu: string | null;
  softwareGpu: boolean;
  site: string;
}

export interface Runner {
  start(request: RunRequest): Promise<string>;
  /** The run after at most ms, or as soon as it has ended. */
  wait(id: string, ms: number): Promise<RunSnapshot>;
  stop(id: string): Promise<RunSnapshot>;
  readFile(id: string, name: string): string;
  machine(): Promise<MachineReport>;
}
