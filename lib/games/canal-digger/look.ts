/**
 * Canal Digger's look: every visual node of the scenery (the stage shell and floor, then the Blender props), the
 * lighting, the surface style and the water's optics, plus the scene definition's presentation fields. Owned by the
 * scenes agent; the gameplay (terrain, markers, entities, pools, inflow) stays in scene.ts.
 */
import data from "./canal-digger.generated.json";
import { studioStageSceneryGraph } from "../../core/studio-stage-scene";
import type { SceneDescription } from "../../core/model";
import type { SceneDefinition } from "../../core/scene-definition";
import type { SceneryNode } from "../../core/scenery-graph";

type Triple = readonly [number, number, number];
export interface CanalPart { readonly name: string; readonly kind: "box" | "ellipsoid" | "cylinder" | "cone"; readonly p: Triple; readonly d: Triple; readonly q: readonly [number, number, number, number]; readonly color: Triple; readonly surface: string }
const source = data as unknown as { readonly levels: readonly { readonly number: number; readonly parts: readonly CanalPart[] }[] };
const v = (t: Triple) => ({ x: t[0], y: t[1], z: t[2] });

/** The scene definition's presentation fields, shared by the three levels. */
export const canalPresentation: Pick<SceneDefinition, "environment" | "containerShell" | "camera" | "renderProfile" | "presentationMode"> = {
  environment: "garden", containerShell: "authored",
  camera: { target_m: { x: -0.1, y: 0.45, z: 0 }, distance_m: 5.2, elevation_rad: 0.62, azimuth_rad: 0.25 },
};

/** A Blender part as a scenery node (cylinders and cones are Y-aligned in both). */
export function canalSceneryNode(part: CanalPart, index: number): SceneryNode {
  const place = { units: "metres" as const, position: v(part.p), orientation: { w: part.q[0], x: part.q[1], y: part.q[2], z: part.q[3] } };
  const material = { colorLinear: part.color, surface: part.surface as "wood" };
  const base = { id: `canal/${index}`, group: `canal/${part.name}`, place, material };
  if (part.kind === "box") return { ...base, kind: "box", halfSize: v(part.d) };
  if (part.kind === "ellipsoid") return { ...base, kind: "ellipsoid", radius: v(part.d) };
  if (part.kind === "cylinder") return { ...base, kind: "cylinder", radius: part.d[0], halfHeight: part.d[1] };
  if (part.kind === "cone") return { ...base, kind: "cone", baseRadius: part.d[0], halfHeight: part.d[1], topRadius: part.d[2] };
  throw new Error(`Canal Digger part kind ${String((part as CanalPart).kind)} is unknown`);
}

/** Dress a level: scenery, lighting, surface style and water optics. Call after the container and fluid are set. */
export function applyCanalLook(scene: SceneDescription, level: number): void {
  const authored = source.levels.find(l => l.number === level);
  if (!authored) throw new Error(`Canal Digger has no level ${level}`);
  scene.fluid = { ...scene.fluid, optics: { indexOfRefraction: 1.333, absorption_mInv: [0.3, 0.09, 0.06], roughness: 0.04 } };
  // The stage's shell and floor (one shell per graph), then the Blender props.
  const stage = studioStageSceneryGraph(scene);
  scene.scenery = { ...stage, nodes: [...stage.nodes.filter(node => node.kind === "room-shell" || node.id === "stage/floor"), ...authored.parts.map(canalSceneryNode)] };
  scene.surfaceStyle = "smooth";
  scene.lighting = {
    directional: { direction: [-0.5, 0.78, 0.38], colorLinear: [1, 0.9, 0.74], intensity: 3.2 },
    environment: { diffuseScale: 1, specularScale: 1, lowerRadianceLinear: [0.32, 0.27, 0.2], upperRadianceLinear: [0.62, 0.78, 1.0], accentRadianceLinear: [0.9, 0.75, 0.55] },
    grade: { toneCurve: "agx", exposure: 1.1, whiteBalance: [1.02, 1, 0.97] },
  };
}
