import React, { useEffect, useMemo, useRef } from 'react';
import { useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import { onCameraCommand, presetDirection } from '../services/cameraBus';
import type { UpAxis } from '../types';

interface CameraRigProps {
  /** Radius of the scene bounding sphere (world units) for fit/preset framing. */
  boundingRadius: number;
  autoRotate: boolean;
  autoRotateSpeed: number;
  fov: number;
  up: UpAxis;
  /** Where the camera stood in a canvas that this one replaces (a lost WebGL context); taken once, on mounting. */
  pose?: React.RefObject<CameraPose | null>;
}

/** The place of the camera and the point it turns about (world units). */
export interface CameraPose {
  position: [number, number, number];
  target: [number, number, number];
}

const Y = new THREE.Vector3(0, 1, 0);

/**
 * Lives inside the Canvas; translates bus commands into camera moves.
 * All framing math assumes the molecule group is centered at the origin.
 */
const CameraRig: React.FC<CameraRigProps> = ({
  boundingRadius,
  autoRotate,
  autoRotateSpeed,
  fov,
  up,
  pose,
}) => {
  const controlsRef = useRef<OrbitControlsImpl>(null);
  const camera = useThree(s => s.camera);
  const invalidate = useThree(s => s.invalidate);
  // OrbitControls takes the camera's up vector when it is made (key={up} below), so it is set before that
  useMemo(() => camera.up.set(0, up === 'z' ? 0 : 1, up === 'z' ? 1 : 0), [camera, up]);

  const distanceFor = React.useCallback(
    (direction: THREE.Vector3) => {
      // frame the bounding sphere with margin; fov- and aspect-aware: on a
      // portrait pane the horizontal half-angle atan(tan(fov/2)·aspect) is
      // the narrower one and must set the distance
      const halfV = (fov * Math.PI) / 360;
      const aspect = (camera as THREE.PerspectiveCamera).aspect || 1;
      const halfH = Math.atan(Math.tan(halfV) * aspect);
      const dist = boundingRadius / Math.sin(Math.min(halfV, halfH, Math.PI / 6));
      return Math.max(dist * 1.05, boundingRadius + 1);
    },
    [boundingRadius, fov, camera]
  );

  useEffect(() => {
    const moveCameraTo = (direction: THREE.Vector3, dist: number) => {
      const target = new THREE.Vector3(0, 0, 0);
      const pos = direction.clone().normalize().multiplyScalar(dist);
      camera.position.copy(pos);
      camera.lookAt(target);
      if (controlsRef.current) {
        controlsRef.current.target.copy(target);
        controlsRef.current.update();
      }
      invalidate();
    };

    const off = onCameraCommand(cmd => {
      switch (cmd.type) {
        case 'fit':
        case 'preset': {
          const dir =
            cmd.type === 'fit'
              ? new THREE.Vector3(...presetDirection('iso', up))
              : new THREE.Vector3(...presetDirection(cmd.preset, up));
          moveCameraTo(dir, distanceFor(dir));
          break;
        }
        case 'zoom': {
          if (!controlsRef.current) return;
          const offset = camera.position.clone().sub(controlsRef.current.target);
          const dolly = cmd.delta > 0 ? 0.82 : 1.22;
          const newLen = THREE.MathUtils.clamp(
            offset.length() * dolly,
            boundingRadius * 0.05,
            boundingRadius * 20
          );
          camera.position.copy(controlsRef.current.target).add(offset.setLength(newLen));
          controlsRef.current.update();
          invalidate();
          break;
        }
        case 'pose': {
          if (!controlsRef.current) return;
          camera.position.set(cmd.position[0], cmd.position[1], cmd.position[2]);
          controlsRef.current.update();
          invalidate();
          break;
        }
        case 'orbit': {
          if (!controlsRef.current) return;
          // Rotate around the target via spherical coords (no private APIs)
          const controls = controlsRef.current;
          const offset = camera.position.clone().sub(controls.target);
          // (three.js spherical coordinates have y up)
          const toY = new THREE.Quaternion().setFromUnitVectors(camera.up, Y);
          const spherical = new THREE.Spherical().setFromVector3(offset.applyQuaternion(toY));
          spherical.theta -= cmd.dx;
          spherical.phi = THREE.MathUtils.clamp(
            spherical.phi - cmd.dy,
            0.02,
            Math.PI - 0.02
          );
          const rotated = new THREE.Vector3().setFromSpherical(spherical).applyQuaternion(toY.invert());
          camera.position.copy(controls.target).add(rotated);
          controls.update();
          invalidate();
          break;
        }
      }
    });
    return off;
  }, [camera, boundingRadius, distanceFor, invalidate, up]);

  // Another up axis: the same view of the turned scene
  const lastUp = useRef(up);
  useEffect(() => {
    if (lastUp.current === up) return;
    lastUp.current = up;
    const { x, y, z } = camera.position;
    if (up === 'z') camera.position.set(x, -z, y); else camera.position.set(x, z, -y);
    controlsRef.current?.update();
    invalidate();
  }, [up, camera, invalidate]);

  // Re-frame when the molecule changes size drastically
  useEffect(() => {
    const dir = camera.position.clone();
    if (dir.lengthSq() < 1e-6) dir.set(1, 0.8, 1);
    const dist = distanceFor(dir.normalize());
    camera.position.copy(dir.multiplyScalar(dist));
    camera.updateProjectionMatrix();
    invalidate();
  }, [boundingRadius]); // eslint-disable-line react-hooks/exhaustive-deps

  // A canvas that replaces a lost one goes on where the camera was (after the framing above, which also runs on mounting)
  useEffect(() => {
    const p = pose?.current;
    if (!pose || !p) return;
    pose.current = null;
    camera.position.set(...p.position);
    if (controlsRef.current) { controlsRef.current.target.set(...p.target); controlsRef.current.update(); }
    else camera.lookAt(...p.target);
    invalidate();
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (camera instanceof THREE.PerspectiveCamera && camera.fov !== fov) {
      camera.fov = fov;
      camera.updateProjectionMatrix();
      invalidate();
    }
  }, [fov, camera, invalidate]);

  return (
    <OrbitControls
      key={up}
      ref={controlsRef}
      makeDefault
      enableDamping
      dampingFactor={0.08}
      autoRotate={autoRotate}
      autoRotateSpeed={autoRotateSpeed}
      onChange={() => invalidate()}
    />
  );
};

export default CameraRig;
