/**
 * ?module= links (src/services/deepLink.ts): the static pages link into the app with them, and switching modules
 * keeps the address in step, so a shared or bookmarked address opens the module it shows.
 */
import { describe, expect, it } from 'vitest';
import { moduleFromUrl, urlWithModule } from '../src/services/deepLink';

const known = ['builder', 'compiler', 'viewer', 'notebook'] as const;
const at = (search: string) => moduleFromUrl({ search }, known);

describe('moduleFromUrl', () => {
  it('reads the module and its aliases, in any case', () => {
    expect(at('?module=notebook')).toBe('notebook');
    expect(at('?module=Script-Builder')).toBe('builder');
    expect(at('?module=cmake')).toBe('compiler');
    expect(at('?module=view')).toBe('viewer');
    expect(moduleFromUrl({ search: '?module=native-tests' }, [...known, 'nativetest'] as const)).toBe('nativetest');
  });
  it('ignores unknown modules and modules this build does not have', () => {
    expect(at('?module=nope')).toBeNull();
    expect(moduleFromUrl({ search: '?module=viewer' }, ['builder'] as const)).toBeNull();
    expect(at('')).toBeNull();
  });
  it('opens the viewer for a shared view link (?s=) with no module named', () => {
    expect(at('?s=abc')).toBe('viewer');
    expect(at('?s=abc&module=builder')).toBe('builder');
  });
});

describe('urlWithModule', () => {
  it('sets the module and keeps the other parameters and the hash', () => {
    const u = new URL(urlWithModule('https://x.test/lammps-web-gui/?s=abc#v', 'viewer'));
    expect(u.searchParams.get('module')).toBe('viewer');
    expect(u.searchParams.get('s')).toBe('abc');
    expect(u.hash).toBe('#v');
    expect(urlWithModule('https://x.test/a/?module=builder', 'notebook')).toBe('https://x.test/a/?module=notebook');
  });
});
