import { TEXT_DUMP_WRITERS, type TextDumpWriters } from '../output/dump_text';

/**
 * The dump extxyz and dump yaml writers (output/dump_text.ts), loaded when a command names extxyz or yaml
 * (lazyStyles.ts), so they stay out of the engine worker's first chunk.
 */
export const HOOKS: Record<string, TextDumpWriters> = {
  extxyz: TEXT_DUMP_WRITERS,
  yaml: TEXT_DUMP_WRITERS,
};
