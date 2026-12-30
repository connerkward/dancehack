import { useMemo, useRef } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import { filterNormals } from '../utils/filterNormals';

const PLANE_WIDTH = 2;

function DisplacedPlane({
  textureUrl,
  displacementUrl,
  normalUrl,
  roughnessUrl,
  relief,
  normalStrength,
  filtered,
}: {
  textureUrl: string;
  displacementUrl: string;
  normalUrl?: string | null;
  roughnessUrl?: string | null;
  relief: number;
  normalStrength: number;
  filtered: boolean;
}) {
  const meshRef = useRef<THREE.Mesh>(null);

  const colorMap = useMemo(() => {
    const tex = new THREE.TextureLoader().load(textureUrl);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    return tex;
  }, [textureUrl]);

  const dispMap = useMemo(() => {
    const tex = new THREE.TextureLoader().load(displacementUrl);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    return tex;
  }, [displacementUrl]);

  const normalMap = useMemo(() => {
    if (!normalUrl) return null;
    const tex = new THREE.TextureLoader().load(normalUrl);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    return tex;
  }, [normalUrl]);

  const roughnessMap = useMemo(() => {
    if (!roughnessUrl) return null;
    const tex = new THREE.TextureLoader().load(roughnessUrl);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    return tex;
  }, [roughnessUrl]);

  // Slow auto-rotate
  useFrame((_, delta) => {
    if (meshRef.current) {
      meshRef.current.rotation.z += delta * 0.15;
    }
  });

  return (
    <mesh ref={meshRef} rotation={[-Math.PI / 2, 0, 0]}>
      <planeGeometry args={[PLANE_WIDTH, PLANE_WIDTH, 128, 128]} />
      <meshStandardMaterial
        key={String(filtered)}
        map={colorMap}
        displacementMap={dispMap}
        displacementScale={relief}
        displacementBias={-relief / 2}
        normalMap={normalMap ?? undefined}
        normalScale={new THREE.Vector2(normalStrength, normalStrength)}
        {...(filtered ? { onBeforeCompile: filterNormals } : {})}
        metalness={0.2}
        roughnessMap={roughnessMap ?? undefined}
        roughness={roughnessMap ? 1 : 0.6}
      />
    </mesh>
  );
}

export default function DisplacementPreview({
  textureUrl,
  displacementUrl,
  normalUrl,
  roughnessUrl,
  relief,
  normalStrength,
  filtered,
}: {
  textureUrl: string;
  displacementUrl: string;
  normalUrl?: string | null;
  roughnessUrl?: string | null;
  relief: number;
  normalStrength: number;
  filtered: boolean;
}) {
  return (
    <Canvas camera={{ position: [0, 2.5, 1], fov: 45 }}>
      <ambientLight intensity={0.5} />
      <directionalLight position={[3, 4, 2]} intensity={1} />
      <directionalLight position={[-2, 3, -1]} intensity={0.3} />
      <DisplacedPlane
        textureUrl={textureUrl}
        displacementUrl={displacementUrl}
        normalUrl={normalUrl}
        roughnessUrl={roughnessUrl}
        relief={relief}
        normalStrength={normalStrength}
        filtered={filtered}
      />
      <OrbitControls makeDefault enablePan={false} />
    </Canvas>
  );
}
