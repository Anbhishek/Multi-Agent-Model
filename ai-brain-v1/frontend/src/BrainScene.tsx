import { useMemo, useRef, useState } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Html, OrbitControls, Stars } from "@react-three/drei";
import * as THREE from "three";

export type GraphNode = {
  id: string;
  label: string;
  type: string;
  summary: string;
  value?: string;
  neural_path: string;
  doc_id?: string;
};

export type GraphEdge = {
  id: string;
  source: string;
  target: string;
  relation: string;
};

export type SelectedEdgeInfo = {
  id: string;
  sourceId: string;
  targetId: string;
  sourceLabel: string;
  targetLabel: string;
  relation: string;
  kind: "knowledge" | "neural";
  syncedNeighbors: string[];
};

type Mode = "brain" | "knowledge";
type Props = {
  mode: Mode;
  activeAgents: string[];
  nodes: GraphNode[];
  edges: GraphEdge[];
  selectedNodeId: string | null;
  selectedEdgeId: string | null;
  onSelectNode: (node: GraphNode | null) => void;
  onSelectEdge: (edge: SelectedEdgeInfo | null) => void;
};

const AGENT_HUBS: Record<string, { label: string; lobe: string; pos: [number, number, number]; color: string }> = {
  supervisor: { label: "Supervisor", lobe: "Thalamus / Central Router", pos: [0.0, 0.72, 0.15], color: "#ffd166" },
  knowledge: { label: "Knowledge", lobe: "Temporal Cortex (RAG)", pos: [-0.92, -0.05, 0.25], color: "#45f0df" },
  reasoning: { label: "Reasoning", lobe: "Prefrontal Cortex", pos: [0.82, 0.25, 0.55], color: "#8b80ff" },
  research: { label: "Research", lobe: "Parietal Cortex (Web)", pos: [-0.62, 0.35, -0.45], color: "#ff7eb6" },
  general: { label: "General", lobe: "Occipital Cortex", pos: [0.58, -0.25, -0.52], color: "#45c9ff" },
  synthesizer: { label: "Synthesizer", lobe: "Corpus Callosum Merge", pos: [0.0, 0.12, 0.72], color: "#72efdd" },
};

const NODE_COLORS: Record<string, string> = {
  daily_pulse: "#ffd166",
  market: "#ffb703",
  news: "#ff7eb6",
  weather: "#56cfe1",
  document: "#49dca4",
  concept: "#74c0fc",
  technology: "#9775fa",
  entity: "#45c9ff",
};

function createHemisphereGeometry(side: -1 | 1): THREE.BufferGeometry {
  const geo = new THREE.IcosahedronGeometry(0.95, 4);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i);
    let y = pos.getY(i);
    let z = pos.getZ(i);

    // Flatten medial fissure wall and sculpt elongated cerebral cortex lobes
    if (side === -1 && x > 0.04) x = 0.04 - (x - 0.04) * 0.15;
    if (side === 1 && x < -0.04) x = -0.04 - (x + 0.04) * 0.15;

    z *= 1.32; // Anterior-posterior elongation
    y *= 0.88;
    if (y < -0.22) y *= 0.72; // Flatter ventral base

    // Temporal lobe bulge on lateral lower sides
    if (y < 0.1 && y > -0.45 && Math.abs(z) < 0.65) {
      x += side * 0.14;
    }

    // Subtle cortical gyri/sulci folding waves
    const fold = 0.032 * Math.sin(x * 9 + y * 7) * Math.cos(z * 8);
    const len = Math.sqrt(x * x + y * y + z * z) || 1;
    x += (x / len) * fold + side * 0.14;
    y += (y / len) * fold + 0.08;
    z += (z / len) * fold;

    pos.setXYZ(i, x, y, z);
  }
  geo.computeVertexNormals();
  return geo;
}

function AnatomicalBrainShell({ isBusy }: { isBusy: boolean }) {
  const leftGeo = useMemo(() => createHemisphereGeometry(-1), []);
  const rightGeo = useMemo(() => createHemisphereGeometry(1), []);

  return (
    <group>
      <mesh geometry={leftGeo}>
        <meshStandardMaterial
          color="#0e3b6e"
          emissive="#09274d"
          emissiveIntensity={isBusy ? 0.8 : 0.4}
          transparent
          opacity={0.18}
          roughness={0.4}
        />
      </mesh>
      <mesh geometry={leftGeo}>
        <meshBasicMaterial color="#1f78c8" wireframe transparent opacity={isBusy ? 0.22 : 0.13} />
      </mesh>
      <mesh geometry={rightGeo}>
        <meshStandardMaterial
          color="#0e3b6e"
          emissive="#09274d"
          emissiveIntensity={isBusy ? 0.8 : 0.4}
          transparent
          opacity={0.18}
          roughness={0.4}
        />
      </mesh>
      <mesh geometry={rightGeo}>
        <meshBasicMaterial color="#1f78c8" wireframe transparent opacity={isBusy ? 0.22 : 0.13} />
      </mesh>
      {/* Cerebellum */}
      <mesh position={[-0.36, -0.58, -0.68]} scale={[0.42, 0.3, 0.36]}>
        <sphereGeometry args={[1, 16, 14]} />
        <meshBasicMaterial color="#2789d8" wireframe transparent opacity={0.2} />
      </mesh>
      <mesh position={[0.36, -0.58, -0.68]} scale={[0.42, 0.3, 0.36]}>
        <sphereGeometry args={[1, 16, 14]} />
        <meshBasicMaterial color="#2789d8" wireframe transparent opacity={0.2} />
      </mesh>
      {/* Brainstem */}
      <mesh position={[0, -0.82, -0.28]} rotation={[0.32, 0, 0]}>
        <cylinderGeometry args={[0.16, 0.11, 0.65, 14]} />
        <meshBasicMaterial color="#1f78c8" wireframe transparent opacity={0.18} />
      </mesh>
    </group>
  );
}

function computeNodePositions(nodes: GraphNode[], spread: number): Record<string, [number, number, number]> {
  const positions: Record<string, [number, number, number]> = {};
  const perPathCount: Record<string, number> = {};

  nodes.forEach((node, index) => {
    const pathKey = AGENT_HUBS[node.neural_path] ? node.neural_path : "knowledge";
    const hub = AGENT_HUBS[pathKey].pos;
    const localIdx = perPathCount[pathKey] || 0;
    perPathCount[pathKey] = localIdx + 1;

    const angle = localIdx * 2.39996 + index * 0.18;
    const ring = 0.62 + Math.floor(localIdx / 4) * 0.34;
    const yOffset = ((localIdx % 5) - 2) * 0.22;

    const dirX = hub[0] === 0 ? Math.cos(angle) : Math.sign(hub[0]) * 0.72 + Math.cos(angle) * 0.55;
    const dirZ = hub[2] * 0.65 + Math.sin(angle) * 0.65;

    positions[node.id] = [
      (hub[0] + dirX * ring * 0.58) * spread,
      (hub[1] + yOffset) * spread,
      (hub[2] + dirZ * ring * 0.58) * spread,
    ];
  });

  return positions;
}

type TouchableEdgeProps = {
  start: [number, number, number];
  end: [number, number, number];
  color: string;
  active: boolean;
  synced: boolean;
  label?: string;
  onSelect: () => void;
};

function TouchableEdge({ start, end, color, active, synced, label, onSelect }: TouchableEdgeProps) {
  const [hovered, setHovered] = useState(false);
  const pulseRef = useRef<THREE.Mesh>(null);

  const { midpoint, quaternion, length } = useMemo(() => {
    const a = new THREE.Vector3(...start);
    const b = new THREE.Vector3(...end);
    const dir = new THREE.Vector3().subVectors(b, a);
    const len = dir.length() || 0.001;
    const mid = new THREE.Vector3().addVectors(a, b).multiplyScalar(0.5);
    const quat = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.clone().normalize());
    return { midpoint: mid, quaternion: quat, length: len };
  }, [start, end]);

  useFrame(({ clock }) => {
    if (!pulseRef.current) return;
    if (!active && !synced && !hovered) {
      pulseRef.current.visible = false;
      return;
    }
    pulseRef.current.visible = true;
    const t = (clock.getElapsedTime() * 0.85) % 1;
    pulseRef.current.position.set(
      start[0] + (end[0] - start[0]) * t,
      start[1] + (end[1] - start[1]) * t,
      start[2] + (end[2] - start[2]) * t
    );
  });

  const highlighted = active || synced || hovered;
  const radius = active ? 0.022 : hovered || synced ? 0.017 : 0.008;

  return (
    <group>
      <mesh position={midpoint} quaternion={quaternion}>
        <cylinderGeometry args={[radius, radius, length, 8]} />
        <meshStandardMaterial
          color={highlighted ? "#ffffff" : color}
          emissive={color}
          emissiveIntensity={active ? 2.4 : synced || hovered ? 1.7 : 0.45}
          transparent
          opacity={highlighted ? 0.95 : 0.42}
        />
      </mesh>
      {/* Invisible wide hit-cylinder so touching/clicking thin 3D edges works reliably */}
      <mesh
        position={midpoint}
        quaternion={quaternion}
        onPointerOver={(e) => {
          e.stopPropagation();
          setHovered(true);
          document.body.style.cursor = "pointer";
        }}
        onPointerOut={() => {
          setHovered(false);
          document.body.style.cursor = "auto";
        }}
        onClick={(e) => {
          e.stopPropagation();
          onSelect();
        }}
      >
        <cylinderGeometry args={[0.048, 0.048, length, 8]} />
        <meshBasicMaterial transparent opacity={0} depthWrite={false} />
      </mesh>
      <mesh ref={pulseRef} visible={false}>
        <sphereGeometry args={[0.032, 10, 10]} />
        <meshBasicMaterial color="#ffffff" />
      </mesh>
      {(hovered || active) && label && (
        <Html position={midpoint} distanceFactor={8} style={{ pointerEvents: "none" }}>
          <div className="edge-tag">{label}</div>
        </Html>
      )}
    </group>
  );
}

function buildEdgeSelection(
  id: string,
  sourceId: string,
  targetId: string,
  sourceLabel: string,
  targetLabel: string,
  relation: string,
  kind: "knowledge" | "neural",
  allEdges: GraphEdge[],
  nodesById: Map<string, GraphNode>
): SelectedEdgeInfo {
  const syncedNeighbors: string[] = [];
  for (const e of allEdges) {
    if (e.id === id) continue;
    if (e.source === sourceId || e.target === sourceId || e.source === targetId || e.target === targetId) {
      const other = e.source === sourceId || e.source === targetId ? e.target : e.source;
      const lbl = nodesById.get(other)?.label || other;
      if (!syncedNeighbors.includes(lbl)) syncedNeighbors.push(lbl);
    }
  }
  return { id, sourceId, targetId, sourceLabel, targetLabel, relation, kind, syncedNeighbors };
}

function BrainSceneContent({
  mode,
  activeAgents,
  nodes,
  edges,
  selectedNodeId,
  selectedEdgeId,
  onSelectNode,
  onSelectEdge,
  selectedEdgeEndpoints,
}: Props & { selectedEdgeEndpoints: Set<string> }) {
  const groupRef = useRef<THREE.Group>(null);
  const activeSet = useMemo(() => new Set(activeAgents), [activeAgents]);
  const nodesById = useMemo(() => new Map(nodes.map((n) => [n.id, n])), [nodes]);

  const visibleNodes = useMemo(
    () => (mode === "brain" ? nodes.slice(0, 40) : nodes.slice(0, 65)),
    [mode, nodes]
  );
  const spread = mode === "brain" ? 1.15 : 1.42;
  const positions = useMemo(() => computeNodePositions(visibleNodes, spread), [visibleNodes, spread]);

  const cortexPoints = useMemo(() => {
    const result: THREE.Vector3[] = [];
    for (let i = 0; i < 90; i++) {
      const y = 1 - (i / 89) * 2;
      const radius = Math.sqrt(1 - y * y);
      const theta = Math.PI * (1 + Math.sqrt(5)) * i;
      const x = Math.cos(theta) * radius * 1.12;
      const z = Math.sin(theta) * radius * 1.25;
      result.push(new THREE.Vector3(x, y * 0.85, z));
    }
    return result;
  }, []);

  useFrame((_, delta) => {
    if (groupRef.current && !selectedNodeId && !selectedEdgeId) {
      const speed = activeAgents.length > 0 ? 0.16 : 0.04;
      groupRef.current.rotation.y += delta * speed;
    }
  });

  const isBusy = activeAgents.length > 0;

  return (
    <group ref={groupRef}>
      {mode === "brain" && (
        <>
          <AnatomicalBrainShell isBusy={isBusy} />
          {cortexPoints.map((p, i) => (
            <mesh key={i} position={p}>
              <sphereGeometry args={[i % 9 === 0 ? 0.022 : 0.011, 6, 6]} />
              <meshBasicMaterial color={isBusy && i % 9 === 0 ? "#ffffff" : "#45c9ff"} />
            </mesh>
          ))}
          {Object.entries(AGENT_HUBS).map(([name, hub]) => {
            const active = activeSet.has(name);
            const hubNodeId = `hub:${name}`;
            const synced = selectedEdgeEndpoints.has(hubNodeId);
            return (
              <mesh
                key={name}
                position={hub.pos}
                onClick={(e) => {
                  e.stopPropagation();
                  onSelectNode({
                    id: hubNodeId,
                    label: `${hub.label} Agent`,
                    type: "neural_hub",
                    value: hub.lobe,
                    summary: `Anatomical region mapped to the ${hub.label} pathway. Connected knowledge nodes sync directly through this hub.`,
                    neural_path: name,
                  });
                }}
              >
                <sphereGeometry args={[active || synced ? 0.11 : 0.068, 16, 16]} />
                <meshStandardMaterial
                  color={active || synced ? "#ffffff" : hub.color}
                  emissive={hub.color}
                  emissiveIntensity={active ? 2.6 : synced ? 1.8 : 0.65}
                />
              </mesh>
            );
          })}
          {/* Touchable neural pathway edges from Agent Hubs to Knowledge Nodes */}
          {visibleNodes.map((node) => {
            const nPos = positions[node.id];
            const pathKey = AGENT_HUBS[node.neural_path] ? node.neural_path : "knowledge";
            const hub = AGENT_HUBS[pathKey];
            if (!nPos || !hub) return null;
            const edgeId = `neural:${pathKey}->${node.id}`;
            const hubId = `hub:${pathKey}`;
            const isSelected = selectedEdgeId === edgeId;
            const isSynced =
              selectedNodeId === node.id ||
              selectedNodeId === hubId ||
              selectedEdgeEndpoints.has(node.id) ||
              activeSet.has(pathKey);

            return (
              <TouchableEdge
                key={edgeId}
                start={hub.pos}
                end={nPos}
                color={hub.color}
                active={isSelected}
                synced={isSynced}
                label={`${hub.label} ↔ ${node.label}`}
                onSelect={() => {
                  onSelectEdge(
                    buildEdgeSelection(
                      edgeId,
                      hubId,
                      node.id,
                      `${hub.label} (${hub.lobe})`,
                      node.label,
                      `NEURAL_PATH_${pathKey.toUpperCase()}`,
                      "neural",
                      edges,
                      nodesById
                    )
                  );
                }}
              />
            );
          })}
        </>
      )}

      {/* Touchable Knowledge Graph Edges */}
      {edges.map((edge) => {
        const a = positions[edge.source];
        const b = positions[edge.target];
        if (!a || !b) return null;
        const isSelected = selectedEdgeId === edge.id;
        const isSynced =
          selectedNodeId === edge.source ||
          selectedNodeId === edge.target ||
          selectedEdgeEndpoints.has(edge.source) ||
          selectedEdgeEndpoints.has(edge.target);
        const srcLabel = nodesById.get(edge.source)?.label || edge.source;
        const tgtLabel = nodesById.get(edge.target)?.label || edge.target;

        return (
          <TouchableEdge
            key={edge.id}
            start={a}
            end={b}
            color="#ffd166"
            active={isSelected}
            synced={isSynced}
            label={`${srcLabel} · ${edge.relation} · ${tgtLabel}`}
            onSelect={() => {
              onSelectEdge(
                buildEdgeSelection(
                  edge.id,
                  edge.source,
                  edge.target,
                  srcLabel,
                  tgtLabel,
                  edge.relation,
                  "knowledge",
                  edges,
                  nodesById
                )
              );
            }}
          />
        );
      })}

      {/* Knowledge Nodes */}
      {visibleNodes.map((node) => {
        const pos = positions[node.id];
        if (!pos) return null;
        const selected = selectedNodeId === node.id;
        const synced = selectedEdgeEndpoints.has(node.id);
        const pathActive = activeSet.has(node.neural_path);
        const color = NODE_COLORS[node.type] || "#45c9ff";
        const showLabel =
          selected ||
          synced ||
          node.type === "daily_pulse" ||
          node.id === "daily-gold" ||
          node.id === "daily-fx" ||
          node.id === "daily-btc" ||
          (mode === "knowledge" && (node.type === "market" || node.type === "document"));

        return (
          <group key={node.id} position={pos}>
            <mesh
              onPointerOver={() => {
                document.body.style.cursor = "pointer";
              }}
              onPointerOut={() => {
                document.body.style.cursor = "auto";
              }}
              onClick={(e) => {
                e.stopPropagation();
                onSelectNode(node);
              }}
            >
              <sphereGeometry
                args={[selected ? 0.095 : synced || node.type === "daily_pulse" ? 0.08 : 0.056, 16, 16]}
              />
              <meshStandardMaterial
                color={selected || synced ? "#ffffff" : color}
                emissive={color}
                emissiveIntensity={selected ? 2.5 : synced || pathActive ? 1.9 : 0.95}
              />
            </mesh>
            {showLabel && (
              <Html distanceFactor={8} position={[0, 0.12, 0]} style={{ pointerEvents: "none" }}>
                <div className={`scene-tag ${selected || synced ? "selected" : ""}`}>
                  <span>{node.label}</span>
                  {node.value ? <small>{node.value}</small> : null}
                </div>
              </Html>
            )}
          </group>
        );
      })}

      {mode === "knowledge" && visibleNodes.length === 0 && (
        <Html center position={[0, 0.25, 0]} style={{ pointerEvents: "none" }}>
          <div className="scene-tag">Sync Today&apos;s Pulse to populate Today&apos;s 3D Knowledge Graph</div>
        </Html>
      )}
    </group>
  );
}

export default function BrainScene(props: Props) {
  const selectedEdgeEndpoints = useMemo(() => {
    const set = new Set<string>();
    if (props.selectedEdgeId) {
      if (props.selectedEdgeId.startsWith("neural:")) {
        const rest = props.selectedEdgeId.slice("neural:".length);
        const [hub, nodeId] = rest.split("->");
        if (hub) set.add(`hub:${hub}`);
        if (nodeId) set.add(nodeId);
      } else {
        const found = props.edges.find((e) => e.id === props.selectedEdgeId);
        if (found) {
          set.add(found.source);
          set.add(found.target);
        }
      }
    }
    if (props.selectedNodeId) {
      set.add(props.selectedNodeId);
      for (const e of props.edges) {
        if (e.source === props.selectedNodeId) set.add(e.target);
        if (e.target === props.selectedNodeId) set.add(e.source);
      }
    }
    return set;
  }, [props.selectedEdgeId, props.selectedNodeId, props.edges]);

  return (
    <Canvas
      camera={{ position: [0, 0.25, 5.2], fov: 48 }}
      onPointerMissed={() => {
        props.onSelectNode(null);
        props.onSelectEdge(null);
      }}
    >
      <color attach="background" args={["#070b18"]} />
      <ambientLight intensity={1.3} />
      <pointLight position={[2.5, 2.5, 3.5]} intensity={22} color="#36bafa" />
      <pointLight position={[-2.5, -1.5, -2]} intensity={8} color="#ffd166" />
      <Stars radius={35} depth={18} count={700} factor={2} fade speed={0.4} />
      <BrainSceneContent {...props} selectedEdgeEndpoints={selectedEdgeEndpoints} />
      <OrbitControls enablePan={false} minDistance={2.2} maxDistance={8.5} />
    </Canvas>
  );
}
