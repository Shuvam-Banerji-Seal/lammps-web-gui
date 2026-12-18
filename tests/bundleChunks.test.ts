// The bundle-size gate (scripts/check-bundle-size.mjs) counts a host-* chunk (engine code in the page build) as lazy
// page code only when the page itself loads it; every other host-* chunk belongs to the main-thread fallback copy of
// the engine. These cases use the import forms that the production build writes.
import { describe, expect, it } from 'vitest';
import { dynamicHostImports, pageLoadedHostChunks, staticHostImports } from '../scripts/bundle-chunks.mjs';

const loaded = (files: Record<string, string>) =>
  [...pageLoadedHostChunks(Object.keys(files), (name: string) => files[name])].sort();

describe('host-* chunks the page loads', () => {
  it('reads static imports, bare and with bindings', () => {
    expect(staticHostImports('import{a as b}from"./host-device-Ab12Cd34.js";import"./host-cformat-Zz99Yy88.js";'))
      .toEqual(['host-device-Ab12Cd34.js', 'host-cformat-Zz99Yy88.js']);
  });

  it('reads import() with any quote, including template literals', () => {
    expect(dynamicHostImports("await import(`./host-gunzip-DR7HPhZH.js`);import('./host-a-11111111.js');import(\"./host-b-22222222.js\")"))
      .toEqual(['host-gunzip-DR7HPhZH.js', 'host-a-11111111.js', 'host-b-22222222.js']);
  });

  it('counts host chunks a page chunk imports, statically or with import()', () => {
    expect(loaded({
      'Notebook-aaaaaaaa.js': 'import{d}from"./host-device-11111111.js";',
      'ViewerModule-bbbbbbbb.js': 'let{gunzip:e}=await import(`./host-gunzip-22222222.js`);',
      'host-device-11111111.js': '',
      'host-gunzip-22222222.js': '',
      'host-ewald-33333333.js': '',
    })).toEqual(['host-device-11111111.js', 'host-gunzip-22222222.js']);
  });

  it('follows static imports between host chunks', () => {
    expect(loaded({
      'Notebook-aaaaaaaa.js': 'import"./host-fileWrite-11111111.js";',
      'host-fileWrite-11111111.js': 'import{f}from"./host-cformat-22222222.js";',
      'host-cformat-22222222.js': '',
    })).toEqual(['host-cformat-22222222.js', 'host-fileWrite-11111111.js']);
  });

  it('leaves the fallback engine and what only it loads out', () => {
    expect(loaded({
      'client-aaaaaaaa.js':
        'm.f=["assets/host-host-11111111.js","assets/host-tip4pSpec-22222222.js","assets/host-halt-33333333.js"];'
        + 'const h=await import("./host-host-11111111.js");',
      'host-host-11111111.js': 'import"./host-tip4pSpec-22222222.js";import"./host-halt-33333333.js";',
      'host-tip4pSpec-22222222.js': '',
      'host-halt-33333333.js': '',
    })).toEqual([]);
  });

  it('does not follow import() inside a shared host chunk, which runs only with that engine code', () => {
    // device.ts loads the WebGPU backend with import() in probeDevice, which only the fallback engine calls
    expect(loaded({
      'ResourceMonitor-aaaaaaaa.js': 'import{h}from"./host-device-11111111.js";',
      'host-device-11111111.js': 'await import("./host-webgpuForces-22222222.js");',
      'host-webgpuForces-22222222.js': '',
    })).toEqual(['host-device-11111111.js']);
  });

  it('ignores imports written by engine worker chunks', () => {
    expect(loaded({
      'engine.worker-aaaaaaaa.js': 'import"./host-ewald-11111111.js";',
      'engine-ewald-bbbbbbbb.js': 'import"./host-ewald-11111111.js";',
      'host-ewald-11111111.js': '',
    })).toEqual([]);
  });
});
