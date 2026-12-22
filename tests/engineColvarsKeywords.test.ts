import { describe, expect, it } from 'vitest';
import { Session } from '../src/engine/interpreter';
import { KEYWORD_INPUT, keywordRows } from './colvarsKeywordRows';
import fixture from './fixtures/colvars_keywords.json';

/*
 * Every supported Colvars component with one more keyword in its block (tests/colvarsKeywordRows.ts): the engine takes
 * the keyword if native LAMMPS b332f28 does and stops with the library's message if native stops
 * (scripts/parity/run-colvars-keywords.mjs writes the native results).
 */
const native = fixture as Record<string, string>;

/** Native names the keyword in lower case and ends the message with a period; the engine adds where it was found. */
const plain = (s: string) => s.toLowerCase().replace(/\.$/, '');

/** Rows both stop on, where the engine says what is wrong and the library reports its feature tree. */
const REWORDED: Record<string, string> = Object.fromEntries(['distanceVec', 'cartesian', 'orientation'].map((c) => [
  `${c} | componentExp 2`, 'Error: cannot use a non-unit exponent (componentExp) for a non-scalar component.',
]));

describe('Colvars component keywords against native LAMMPS', () => {
  const rows = keywordRows();

  it('has a native result for every row', () => {
    expect(Object.keys(native)).toEqual(rows.map((r) => r.name));
    expect(Object.values(native).filter((v) => v !== 'OK' && !v.startsWith('Error: '))).toEqual([]);
  });

  const components = [...new Set(rows.map((r) => r.name.split(' | ')[0]))];
  it.each(components)('%s', async (component) => {
    const wrong: string[] = [];
    for (const row of rows.filter((r) => r.name.startsWith(`${component} | `))) {
      const session = new Session({ emit: () => {} });
      session.addFile('a.colvars', row.config);
      const got = await session.execute(KEYWORD_INPUT).then(() => 'OK', (e: Error) => e.message);
      const want = native[row.name];
      const same = want === 'OK' ? got === 'OK' : got !== 'OK' && plain(got).includes(plain(REWORDED[row.name] ?? want));
      if (!same) wrong.push(`${row.name}: engine "${got}", native "${want}"`);
    }
    expect(wrong).toEqual([]);
  });
});
