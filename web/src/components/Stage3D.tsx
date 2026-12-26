import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Canvas, useFrame, useThree, type ThreeEvent } from '@react-three/fiber';
import { Html, Line, OrbitControls, Ring } from '@react-three/drei';
import * as THREE from 'three';
import type { WebAudioSpatialEngine } from '../audio/webAudioEngine';
import { clamp } from '../audio/coords';
import type { AudioObject, HeadPose, Vec3 } from '../types/auralix';

interface Stage3DProps {
  objects: AudioObject[];
  selectedId: string;
  engine: WebAudioSpatialEngine;
  headPose: HeadPose;
  onSelectObject: (id: string) => void;
  onMoveObject: (id: string, position: Vec3) => void;
}

/**
 * Render crisp cardinal labels directly as 3D floor-plane textures so they
 * never clip behind HTML panels, never overlap elevated spheres, and always
 * respect perspective framing inside the WebGL canvas.
 */
const FloorLabel: React.FC<{
  text: string;
  position: [number, number, number];
  accent?: boolean;
}> = ({ text, position, accent = false }) => {
  const texture = useMemo(() => {
    const canvas = document.createElement('canvas');
    canvas.width = 256;
    canvas.height = 64;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.font = '600 22px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = accent ? '#FFB347' : '#8E8D96';
      ctx.fillText(text, canvas.width / 2, canvas.height / 2);
    }
    const tex = new THREE.CanvasTexture(canvas);
    tex.needsUpdate = true;
    tex.anisotropy = 4;
    return tex;
  }, [text, accent]);

  useEffect(() => {
    return () => texture.dispose();
  }, [texture]);

  return (
    <mesh position={position} rotation={[-Math.PI / 2, 0, 0]}>
      <planeGeometry args={[1.65, 0.41]} />
      <meshBasicMaterial map={texture} transparent depthWrite={false} />
    </mesh>
  );
};

const ListenerHead: React.FC<{ headPose: HeadPose }> = ({ headPose }) => {
  const yawRad = (headPose.yaw * Math.PI) / 180;
  const pitchRad = (headPose.pitch * Math.PI) / 180;
  const rollRad = (-headPose.roll * Math.PI) / 180;

  return (
    <group rotation={[pitchRad, yawRad, rollRad]} position={[0, 0, 0]}>
      {/* Sculpted matte slate head with enough contrast against #0B0B0E */}
      <mesh>
        <sphereGeometry args={[0.25, 32, 24]} />
        <meshStandardMaterial color="#3B3B49" roughness={0.5} metalness={0.22} />
      </mesh>
      {/* Top amber center seam so forward (-Z) orientation reads clearly from behind */}
      <mesh position={[0, 0.245, -0.06]} rotation={[-0.25, 0, 0]}>
        <boxGeometry args={[0.045, 0.025, 0.24]} />
        <meshStandardMaterial color="#FFB347" emissive="#FFB347" emissiveIntensity={0.45} />
      </mesh>
      {/* Front gaze visor (-Z is forward in Auralix) */}
      <mesh position={[0, 0.03, -0.245]}>
        <boxGeometry args={[0.22, 0.048, 0.05]} />
        <meshStandardMaterial color="#FFB347" emissive="#FFB347" emissiveIntensity={0.6} />
      </mesh>
      {/* Nose cone pointing straight ahead (-Z) */}
      <mesh position={[0, -0.02, -0.32]} rotation={[-Math.PI / 2, 0, 0]}>
        <coneGeometry args={[0.048, 0.14, 12]} />
        <meshStandardMaterial color="#F2EFE9" roughness={0.35} />
      </mesh>
      {/* Left & Right earcups */}
      <mesh position={[-0.265, 0, 0]} rotation={[0, 0, Math.PI / 2]}>
        <cylinderGeometry args={[0.09, 0.09, 0.055, 22]} />
        <meshStandardMaterial color="#58586A" metalness={0.45} roughness={0.38} />
      </mesh>
      <mesh position={[0.265, 0, 0]} rotation={[0, 0, Math.PI / 2]}>
        <cylinderGeometry args={[0.09, 0.09, 0.055, 22]} />
        <meshStandardMaterial color="#58586A" metalness={0.45} roughness={0.38} />
      </mesh>
      {/* Headphone arc */}
      <mesh position={[0, 0.02, 0]}>
        <torusGeometry args={[0.285, 0.022, 12, 32, Math.PI]} />
        <meshStandardMaterial color="#8E8D96" metalness={0.55} roughness={0.32} />
      </mesh>
    </group>
  );
};

interface StemSphereProps {
  obj: AudioObject;
  selected: boolean;
  engine: WebAudioSpatialEngine;
  onSelect: () => void;
  onDragStart: () => void;
  onDragEnd: () => void;
  onMove: (pos: Vec3) => void;
}

const StemSphere: React.FC<StemSphereProps> = ({
  obj,
  selected,
  engine,
  onSelect,
  onDragStart,
  onDragEnd,
  onMove,
}) => {
  const { gl } = useThree();
  const meshRef = useRef<THREE.Mesh>(null);
  const draggingRef = useRef(false);
  const planeRef = useRef(new THREE.Plane(new THREE.Vector3(0, 1, 0), 0));
  const hitRef = useRef(new THREE.Vector3());
  const startYRef = useRef(0);
  const startClientYRef = useRef(0);
  const [hovered, setHovered] = useState(false);

  // Meaningful motion only: sphere pulses with stem's real-time RMS loudness
  useFrame(() => {
    if (!meshRef.current) return;
    const rms = engine.getStemRms(obj.id);
    const pulse = obj.mute ? 0 : Math.min(0.45, rms * 1.9);
    const baseScale = 1.0 + obj.size * 0.22 + (selected ? 0.08 : 0);
    const target = baseScale + pulse;
    meshRef.current.scale.lerp(new THREE.Vector3(target, target, target), 0.3);
  });

  const handlePointerDown = (e: ThreeEvent<PointerEvent>) => {
    e.stopPropagation();
    onSelect();
    draggingRef.current = true;
    planeRef.current.set(new THREE.Vector3(0, 1, 0), -obj.position.y);
    startYRef.current = obj.position.y;
    startClientYRef.current = e.clientY;
    onDragStart();
    try {
      gl.domElement.setPointerCapture(e.pointerId);
    } catch {
      // Ignore synthetic events in headless environments
    }
  };

  const handlePointerMove = (e: ThreeEvent<PointerEvent>) => {
    if (!draggingRef.current) return;
    e.stopPropagation();
    if (e.shiftKey) {
      const dy = (startClientYRef.current - e.clientY) * 0.015;
      onMove({
        x: obj.position.x,
        y: Number(clamp(startYRef.current + dy, -2.5, 3.0).toFixed(3)),
        z: obj.position.z,
      });
    } else if (e.ray.intersectPlane(planeRef.current, hitRef.current)) {
      onMove({
        x: Number(clamp(hitRef.current.x, -4.5, 4.5).toFixed(3)),
        y: obj.position.y,
        z: Number(clamp(hitRef.current.z, -4.5, 4.5).toFixed(3)),
      });
    }
  };

  const handlePointerUp = (e: ThreeEvent<PointerEvent>) => {
    if (!draggingRef.current) return;
    e.stopPropagation();
    draggingRef.current = false;
    onDragEnd();
    try {
      gl.domElement.releasePointerCapture(e.pointerId);
    } catch {
      // Ignore if already released
    }
  };

  const dropLinePoints = useMemo(
    () =>
      [
        [obj.position.x, obj.position.y, obj.position.z],
        [obj.position.x, -0.5, obj.position.z],
      ] as [number, number, number][],
    [obj.position.x, obj.position.y, obj.position.z]
  );

  return (
    <group>
      {/* Vertical tether line to ground grid */}
      <Line points={dropLinePoints} color={selected ? '#FFB347' : '#2E2E3A'} lineWidth={1} />
      <mesh position={[obj.position.x, -0.49, obj.position.z]} rotation={[-Math.PI / 2, 0, 0]}>
        <circleGeometry args={[0.06, 16]} />
        <meshBasicMaterial color={selected ? '#FFB347' : obj.color} transparent opacity={0.65} />
      </mesh>

      <mesh
        ref={meshRef}
        position={[obj.position.x, obj.position.y, obj.position.z]}
        onPointerOver={() => setHovered(true)}
        onPointerOut={() => setHovered(false)}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
      >
        <sphereGeometry args={[0.17, 28, 20]} />
        <meshStandardMaterial
          color={obj.mute ? '#3A3A44' : obj.color}
          emissive={selected ? '#FFB347' : obj.color}
          emissiveIntensity={selected ? 0.35 : hovered ? 0.2 : 0.08}
          roughness={0.35}
          metalness={0.15}
        />
      </mesh>

      {/* Stem name badge constrained to stay inside viewport layering */}
      <Html
        position={[obj.position.x, obj.position.y + 0.32, obj.position.z]}
        center
        zIndexRange={[1, 8]}
        style={{ pointerEvents: 'none', userSelect: 'none' }}
      >
        <div
          className="font-mono-num"
          style={{
            fontSize: 10,
            letterSpacing: '0.08em',
            textTransform: 'uppercase',
            padding: '2px 5px',
            borderRadius: 2,
            background: selected ? 'rgba(255,179,71,0.18)' : 'rgba(11,11,14,0.85)',
            border: `1px solid ${selected ? '#FFB347' : '#2E2E3B'}`,
            color: selected ? '#FFB347' : obj.mute ? '#6E6D77' : '#F2EFE9',
            whiteSpace: 'nowrap',
          }}
        >
          {obj.name}
        </div>
      </Html>
    </group>
  );
};

export const Stage3D: React.FC<Stage3DProps> = ({
  objects,
  selectedId,
  engine,
  headPose,
  onSelectObject,
  onMoveObject,
}) => {
  const [orbitEnabled, setOrbitEnabled] = useState(true);

  return (
    <div
      className="relative w-full h-full overflow-hidden"
      style={{ background: '#0B0B0E', minHeight: 360 }}
    >
      <Canvas
        camera={{ position: [0, 5.1, 7.4], fov: 44 }}
        dpr={[1, 2]}
        gl={{ antialias: true }}
      >
        <color attach="background" args={['#0B0B0E']} />
        <ambientLight intensity={0.85} />
        <directionalLight position={[4, 7, 5]} intensity={1.2} color="#FFF4E0" />
        <directionalLight position={[-4, 4, 4]} intensity={0.75} color="#B8C0D8" />
        <directionalLight position={[0, 3, -5]} intensity={0.5} color="#FFE0B2" />

        {/* Ground grid */}
        <gridHelper args={[9, 18, '#2A2A36', '#17171F']} position={[0, -0.5, 0]} />

        {/* Concentric distance rings: 1m, 2m, 3m */}
        {[1, 2, 3].map((r) => (
          <Ring
            key={r}
            args={[r - 0.012, r + 0.012, 72]}
            rotation={[-Math.PI / 2, 0, 0]}
            position={[0, -0.495, 0]}
          >
            <meshBasicMaterial color={r === 1 ? '#3F3F50' : '#252532'} side={THREE.DoubleSide} />
          </Ring>
        ))}

        {/* Forward axis line (-Z) + directional floor arrow */}
        <Line points={[[0, -0.488, 0], [0, -0.488, -3.1]]} color="#FFB347" lineWidth={1.25} transparent opacity={0.55} />
        <mesh position={[0, -0.486, -3.12]} rotation={[-Math.PI / 2, 0, 0]}>
          <coneGeometry args={[0.1, 0.24, 3]} />
          <meshBasicMaterial color="#FFB347" transparent opacity={0.7} />
        </mesh>

        {/* Flat 3D floor-plane cardinal labels — never overlap spheres or bleed past panels */}
        <FloorLabel text="FRONT (-Z)" position={[0, -0.485, -4.88]} accent />
        <FloorLabel text="REAR (+Z)" position={[0, -0.485, 3.35]} />
        <FloorLabel text="LEFT (-X)" position={[-3.38, -0.485, 0]} />
        <FloorLabel text="RIGHT (+X)" position={[3.38, -0.485, 0]} />

        <ListenerHead headPose={headPose} />

        {objects.map((obj) => (
          <StemSphere
            key={obj.id}
            obj={obj}
            selected={obj.id === selectedId}
            engine={engine}
            onSelect={() => onSelectObject(obj.id)}
            onDragStart={() => setOrbitEnabled(false)}
            onDragEnd={() => setOrbitEnabled(true)}
            onMove={(pos) => onMoveObject(obj.id, pos)}
          />
        ))}

        <OrbitControls
          enabled={orbitEnabled}
          enableDamping
          dampingFactor={0.08}
          maxPolarAngle={Math.PI * 0.48}
          minDistance={2.2}
          maxDistance={10.5}
        />
      </Canvas>

      {/* Subtle hardware viewport hint */}
      <div
        className="font-mono-num absolute bottom-3 left-3 pointer-events-none"
        style={{
          fontSize: 10,
          letterSpacing: '0.06em',
          color: 'var(--text-muted)',
          background: 'rgba(11,11,14,0.78)',
          border: '1px solid var(--border-subtle)',
          borderRadius: 'var(--radius-sm)',
          padding: '4px 8px',
        }}
      >
        DRAG SPHERE: X/Z · SHIFT+DRAG: ELEVATION · SCROLL: ZOOM
      </div>
    </div>
  );
};
