import React, { useMemo, useState, useCallback, useRef, useEffect } from 'react';
import { Canvas } from '@react-three/fiber';
import { PerformanceMonitor } from '@react-three/drei';
import * as THREE from 'three';
import { MoleculeData, VisualizationConfig, Atom, BoxBounds } from '../types';
import { ELEMENT_DATA } from '../constants';
import { typeAtomicNumbers } from '../services/elementTypes';
import { measureSelection, MeasurementResult } from '../services/measure';
import { getActiveGL, registerActiveGL } from '../services/glRegistry';
import { canMakeContext, watchContext, type ContextWatch } from '../services/contextRecovery';
import InstancedAtomMesh from './InstancedAtomMesh';
import PointAtoms from './PointAtoms';
import InstancedBondMesh from './InstancedBondMesh';
import BondLines from './BondLines';
import SimulationBox from './SimulationBox';
import LightingRig from './LightingRig';
import CameraRig, { type CameraPose } from './CameraRig';
import AtomLabels from './AtomLabels';
import MeasurementOverlay from './MeasurementOverlay';
import { CanvasErrorBoundary } from './CanvasErrorBoundary';
import SceneEffects from './SceneEffects';
import { useModuleActive } from './workbench/moduleVisibility';
import { qualityDpr, shadowLimit, shadowMapSize, meshMode, cylinderBondMode } from '../services/atomStyle';
import { COLOR_BY_LABELS, colorMapGradient, isContinuous, scalarRange } from '../services/colorMaps';

interface MoleculeCanvasProps {
  data: MoleculeData;
  autoRotate: boolean;
  config: VisualizationConfig;
  /** Atom ids picked by the measurement tool. */
  selectedIds?: number[];
  onSelectAtom?: (id: number) => void;
  /** Video recording: keep frames flowing even when idle. */
  forceContinuousRender?: boolean;
  /**
   * Cell to DRAW, when the current trajectory frame has its own (NPT).
   * Camera framing deliberately stays on `data.box` — keying it to a
   * per-frame box would make the view distance pump during playback.
   */
  displayBox?: BoxBounds;
  /**
   * Periodic cell for measurements (minimum image), passed only for formats
   * whose coordinates are wrapped into a periodic cell.
   */
  measureBox?: BoxBounds;
}

interface HoverInfo {
  atom: Atom;
  x: number;
  y: number;
}

/**
 * Scene sizing: prefers the simulation box extent when present (periodic
 * systems often have atoms clustered away from box walls).
 */
const sceneExtent = (data: MoleculeData, withBox: boolean): { radius: number; center: THREE.Vector3 } => {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  const consider = (x: number, y: number, z: number) => {
    minX = Math.min(minX, x); maxX = Math.max(maxX, x);
    minY = Math.min(minY, y); maxY = Math.max(maxY, y);
    minZ = Math.min(minZ, z); maxZ = Math.max(maxZ, z);
  };

  if (data.box && withBox) {
    // include tilted corners
    const lx = data.box.xhi - data.box.xlo;
    const ly = data.box.yhi - data.box.ylo;
    const lz = data.box.zhi - data.box.zlo;
    const xy = data.box.xy ?? 0, xz = data.box.xz ?? 0, yz = data.box.yz ?? 0;
    for (let i = 0; i < 2; i++)
      for (let j = 0; j < 2; j++)
        for (let k = 0; k < 2; k++) {
          consider(
            data.box.xlo + i * lx + j * xy + k * xz,
            data.box.ylo + j * ly + k * yz,
            data.box.zlo + k * lz
          );
        }
  }
  for (const a of data.atoms) consider(a.x, a.y, a.z);

  if (!Number.isFinite(minX)) {
    return { radius: 10, center: new THREE.Vector3() };
  }

  if (data.frameByAtoms) {
    // the scene turns about the structure's centre, not that of the extent: the corner farthest from it sets the radius
    const c = data.center;
    const far = new THREE.Vector3(Math.max(c.x - minX, maxX - c.x), Math.max(c.y - minY, maxY - c.y), Math.max(c.z - minZ, maxZ - c.z));
    return { radius: Math.max(far.length(), 5), center: new THREE.Vector3(c.x, c.y, c.z) };
  }
  const size = new THREE.Vector3(maxX - minX, maxY - minY, maxZ - minZ);
  const center = new THREE.Vector3((minX + maxX) / 2, (minY + maxY) / 2, (minZ + maxZ) / 2);
  return { radius: Math.max(size.length() / 2, 5), center };
};

const MoleculeCanvas: React.FC<MoleculeCanvasProps> = ({
  data,
  autoRotate,
  config: viewConfig,
  selectedIds = [],
  onSelectAtom,
  forceContinuousRender = false,
  displayBox,
  measureBox,
}) => {
  const [hover, setHover] = useState<HoverInfo | null>(null);
  // The GL registry must not pin this renderer (and its scene) after unmount.
  const glRef = useRef<THREE.WebGLRenderer | null>(null);
  const glEntryRef = useRef<{ gl: THREE.WebGLRenderer; scene: THREE.Scene; camera: THREE.Camera } | null>(null);
  // A canvas whose WebGL context is gone for good is replaced by a new one (`canvasKey`), with the camera where it was.
  const [canvasKey, setCanvasKey] = useState(0);
  const [contextLost, setContextLost] = useState(false);
  const watchRef = useRef<ContextWatch | null>(null);
  const poseRef = useRef<CameraPose | null>(null);
  useEffect(() => () => {
    watchRef.current?.stop();
    if (glRef.current && getActiveGL()?.gl === glRef.current) registerActiveGL(null);
  }, []);
  // With the viewer and the notebook both mounted, screenshots and recordings must read the canvas that
  // is on screen: the visible module's canvas holds the registry, a hidden one lets go of it.
  const moduleActive = useModuleActive();
  useEffect(() => {
    const entry = glEntryRef.current;
    if (!entry) return;
    if (moduleActive) registerActiveGL(entry);
    else if (getActiveGL()?.gl === entry.gl) registerActiveGL(null);
  }, [moduleActive]);
  // Adaptive quality: PerformanceMonitor lowers this when FPS dips (P6).
  const [perfFactor, setPerfFactor] = useState(1);

  const { atoms, bonds } = data;

  // the element of each type, from the structure's atomTypes (radii, labels, hover): a type number is not an atomic number
  const typeAtomicNumbersMap = useMemo(() => typeAtomicNumbers(data.atomTypes), [data.atomTypes]);
  // a colour map needs its range: the caller's (the viewer resolves it over all frames), else this frame's
  const config = useMemo((): VisualizationConfig => {
    const withElements = { ...viewConfig, typeAtomicNumbers: typeAtomicNumbersMap };
    const by = viewConfig.colorBy;
    if (!isContinuous(by) || (viewConfig.colorMin !== undefined && viewConfig.colorMax !== undefined)) return withElements;
    const r = scalarRange([atoms], by!) ?? [0, 1];
    return { ...withElements, colorMin: r[0], colorMax: r[1] };
  }, [viewConfig, atoms, typeAtomicNumbersMap]);
  const quality = config.quality;

  // Only bond rendering and the measurement tool look atoms up by id.
  // A LAMMPS dump has no bonds, so building a Map of every atom on every
  // playback frame was pure waste — 60k inserts per frame at 30 fps.
  const needsAtomMap = bonds.length > 0 || selectedIds.length > 0;
  const atomMap = useMemo(() => {
    const map = new Map<number, Atom>();
    if (!needsAtomMap) return map;
    for (let i = 0; i < atoms.length; i++) map.set(atoms[i].id, atoms[i]);
    return map;
  }, [atoms, needsAtomMap]);

  // Center the molecule group at the origin so camera math is trivial.
  const groupPosition = useMemo(
    () => new THREE.Vector3(-data.center.x, -data.center.y, -data.center.z),
    [data.center]
  );

  /**
   * Camera framing radius.
   *
   * Keyed on the BOX and the atom count rather than on `data` identity: during
   * trajectory playback `data` is a new object every frame, so this used to
   * rescan every atom per frame AND hand CameraRig a slightly different radius
   * each time, which made the camera distance visibly pump. A trajectory's
   * framing should come from its cell, which does not move.
   */
  const withBox = !data.frameByAtoms || viewConfig.showBox;
  const extentKey = data.box && withBox
    ? `box:${data.box.xlo},${data.box.xhi},${data.box.ylo},${data.box.yhi},${data.box.zlo},${data.box.zhi}`
    : `atoms:${atoms.length}`;
  const boundingRadius = useMemo(
    () => sceneExtent(data, withBox).radius,
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [extentKey],
  );

  // Periodic-image guard: drop explicit bonds that span nearly the whole cell.
  const maxBondLength = useMemo(() => {
    if (!data.box) return 8;
    const lx = data.box.xhi - data.box.xlo;
    const ly = data.box.yhi - data.box.ylo;
    const lz = data.box.zhi - data.box.zlo;
    return Math.max(lx, ly, lz) * 0.9;
  }, [data.box]);

  // Device pixel ratio from the quality setting — 'auto' renders huge systems below native res, 'ultra'
  // supersamples — and PerformanceMonitor can degrade 'auto' and 'low' further on weak GPUs (P6).
  const dpr: [number, number] = useMemo(() => qualityDpr(quality, atoms.length), [quality, atoms.length]);

  const effectiveDpr: [number, number] = useMemo(
    () => [
      Math.max(0.5, dpr[0] * perfFactor),
      Math.max(0.5, dpr[1] * perfFactor),
    ],
    [dpr, perfFactor]
  );

  const shadowsEnabled = config.shadowsEnabled && atoms.length <= shadowLimit(quality);

  const shouldShowBonds = config.showBonds && cylinderBondMode(config.visualizationMode) && bonds.length > 0;
  const bondLines = config.showBonds && config.visualizationMode === 'lines' && bonds.length > 0;

  // Hover updates: immediate on atom change, position refresh throttled to
  // ~12 Hz. Returning the previous state object when unchanged lets React
  // bail out of re-renders entirely — critical for frameloop="demand".
  const lastHoverRefresh = useRef(0);
  const handleHover = useCallback(
    (atom: Atom | null, screenX: number, screenY: number) => {
      setHover(prev => {
        const changed = (prev === null) !== (atom === null) ||
          (prev !== null && atom !== null && prev.atom.id !== atom.id);
        const now = performance.now();
        if (!changed && now - lastHoverRefresh.current < 80) return prev;
        lastHoverRefresh.current = now;
        return atom ? { atom, x: screenX, y: screenY } : null;
      });
    },
    []
  );

  const hoverZ = hover ? typeAtomicNumbersMap[hover.atom.type] : undefined;
  const hoverMeta = hoverZ !== undefined ? ELEMENT_DATA[hoverZ - 1] : undefined;

  const selectedAtoms = useMemo(
    () => selectedIds.map(id => atomMap.get(id)).filter((a): a is Atom => !!a),
    [selectedIds, atomMap]
  );

  const measurement: MeasurementResult | null = useMemo(
    () => measureSelection(selectedAtoms, measureBox),
    [selectedAtoms, measureBox]
  );

  // Detect WebGL availability ONCE before mounting — prevents R3F from
  // flooding the console with retry errors in GPU-less environments.
  const webglAvailable = useMemo(canMakeContext, []);

  if (!webglAvailable) {
    return (
      <div className="flex h-full w-full flex-col items-center justify-center gap-3 p-8 text-center">
        <div className="text-3xl opacity-40">🔬</div>
        <p className="text-sm font-medium text-gray-400">3D view unavailable</p>
        <p className="max-w-xs text-xs leading-relaxed text-gray-500">
          WebGL could not be initialised. The Script Builder and Compiler
          Helper remain fully functional. Try enabling hardware acceleration
          or closing other GPU-heavy tabs.
        </p>
      </div>
    );
  }

  return (
    <CanvasErrorBoundary>
      <Canvas
        key={canvasKey}
        shadows={shadowsEnabled ? 'percentage' : false}
        camera={{ position: [boundingRadius, boundingRadius * 0.8, boundingRadius], fov: config.fov }}
        dpr={effectiveDpr}
        className="w-full h-full outline-none"
        // Demand mode = zero idle GPU/CPU burn; OrbitControls' onChange
        // invalidates during interaction and damping settles naturally.
        // Recording forces continuous frames so captured video has motion.
        // A module kept mounted behind another one (src/App.tsx) draws nothing until it is shown again.
        frameloop={!moduleActive ? 'never' : autoRotate || forceContinuousRender ? 'always' : 'demand'}
        onCreated={({ gl, scene, camera, get }) => {
          glRef.current = gl;
          glEntryRef.current = { gl, scene, camera };
          if (moduleActive) registerActiveGL(glEntryRef.current);
          watchRef.current?.stop();
          watchRef.current = watchContext(gl.domElement, {
            onLost: () => {
              const target = (get().controls as { target?: THREE.Vector3 } | null)?.target;
              poseRef.current = { position: [camera.position.x, camera.position.y, camera.position.z], target: target ? [target.x, target.y, target.z] : [0, 0, 0] };
              setContextLost(true);
            },
            // demand mode draws only when asked to
            onRestored: () => { poseRef.current = null; setContextLost(false); get().invalidate(); },
            onReplace: () => { setCanvasKey((k) => k + 1); setContextLost(false); },
          });
        }}
        gl={{
          antialias: atoms.length <= 20000,
          alpha: false,
          powerPreference: 'high-performance',
          stencil: false,
          // NOTE: preserveDrawingBuffer intentionally OFF — screenshots use
          // an explicit render-before-capture via the GL registry instead.
        }}
      >
        <PerformanceMonitor
          onDecline={() => setPerfFactor(quality === 'high' || quality === 'ultra' ? 1 : 0.6)}
          onIncline={() => setPerfFactor(1)}
          flipflops={3}
        />
        <color attach="background" args={[config.backgroundColor]} />
        <SceneEffects
          toneMapping={config.toneMapping ?? 'aces'}
          exposure={config.exposure ?? 1}
          envLighting={!!config.envLighting}
          depthCue={config.depthCue ?? 0}
          background={config.backgroundColor}
          radius={boundingRadius}
        />

        {/* the lights stand over the up axis: turned with it (y to z) */}
        <group rotation={config.upAxis === 'z' ? [Math.PI / 2, 0, 0] : [0, 0, 0]}>
          <LightingRig
            preset={config.lightingPreset}
            shadows={shadowsEnabled}
            radius={boundingRadius}
            shadowMapSize={shadowMapSize(quality)}
          />
        </group>

        <group position={groupPosition}>
          {config.showAxes && <axesHelper args={[boundingRadius * 1.2]} />}
          {!meshMode(config.visualizationMode) ? (
            <PointAtoms atoms={atoms} config={config} flat={config.visualizationMode === 'flat'} />
          ) : (
            <InstancedAtomMesh
              atoms={atoms}
              config={config}
              onHover={handleHover}
              onSelectAtom={onSelectAtom}
            />
          )}
          {bondLines && <BondLines bonds={bonds} atomMap={atomMap} config={config} maxBondLength={maxBondLength} />}
          {shouldShowBonds && (
            <InstancedBondMesh
              bonds={bonds}
              atomMap={atomMap}
              config={config}
              maxBondLength={maxBondLength}
            />
          )}
          {config.showBox && (displayBox ?? data.box) && (
            <SimulationBox box={(displayBox ?? data.box)!} showFaces={false} color={config.boxColor} />
          )}
          <AtomLabels atoms={atoms} config={config} atomTypes={data.atomTypes} />
          <MeasurementOverlay selected={selectedAtoms} config={config} result={measurement} />
        </group>

        <CameraRig
          boundingRadius={boundingRadius}
          autoRotate={autoRotate}
          autoRotateSpeed={config.autoRotateSpeed}
          fov={config.fov}
          up={config.upAxis ?? 'y'}
          pose={poseRef}
        />
      </Canvas>

      {contextLost && (
        <div className="absolute inset-0 z-20 flex flex-col items-center justify-center gap-3 bg-gray-900/80 p-6 text-center text-gray-100" role="status">
          <p className="text-sm font-medium">The browser took the 3D view away</p>
          <p className="max-w-xs text-xs leading-relaxed text-gray-300">
            The graphics card is probably out of memory. A running simulation goes on. The view comes back by itself as soon as there is room.
          </p>
          <button type="button" onClick={() => watchRef.current?.retry()} className="rounded-lg border border-gray-500 px-3 py-1.5 text-xs transition-colors hover:bg-gray-700">
            Try now
          </button>
        </div>
      )}

      {/* Colour-map legend — DOM overlay */}
      {isContinuous(config.colorBy) && (
        <div
          className="pointer-events-none absolute bottom-16 left-3 z-10 w-44 rounded-lg border border-gray-600/50 bg-gray-900/80 px-2.5 py-1.5 text-[10px] text-gray-100"
          aria-label="Colour legend"
        >
          <div className="mb-1 font-semibold">{COLOR_BY_LABELS[config.colorBy!]}</div>
          <div className="h-2.5 rounded" style={{ background: colorMapGradient(config.colorMap ?? 'viridis', !!config.colorReverse) }} />
          <div className="mt-0.5 flex justify-between font-mono">
            <span>{Number(config.colorMin).toPrecision(4)}</span>
            <span>{Number(config.colorMax).toPrecision(4)}</span>
          </div>
        </div>
      )}

      {/* Hover tooltip — DOM overlay, no in-scene text cost */}
      {hover && (
        <div
          className="pointer-events-none fixed z-50 px-3 py-2 rounded-lg border border-gray-600/60 bg-gray-900/95 text-gray-100 text-xs shadow-xl"
          style={{ left: hover.x + 14, top: hover.y + 14 }}
          role="status"
        >
          <div className="font-bold">
            {hoverMeta ? `${hoverMeta.name} (${hoverMeta.symbol})` : data.atomTypes[hover.atom.type]?.label ?? `Type ${hover.atom.type}`}
          </div>
          <div className="opacity-70 font-mono">
            #{hover.atom.id} · Z={hover.atom.type} · {hover.atom.charge !== 0 ? `q=${hover.atom.charge.toFixed(2)} · ` : ''}
            {`(${hover.atom.x.toFixed(2)}, ${hover.atom.y.toFixed(2)}, ${hover.atom.z.toFixed(2)})`}
          </div>
        </div>
      )}
    </CanvasErrorBoundary>
  );
};

export default MoleculeCanvas;
