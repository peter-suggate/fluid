/**
 * Duck Net's look (owned by the scenes agent): everything a level shows that gameplay does not depend on. The visible
 * scenery (the stage and the Blender props), the lighting, the surface style, the water's optics, and the scene
 * definition's presentation (camera, environment, render profile, presentation mode, container shell).
 *
 * Gameplay geometry lives in scene.ts and must not move here. That covers the terrain fills the water, the bodies and
 * the net collide with, the t = 0 liquid, the spring, the markers, the entities, the pools and the cloth.
 * `applyDuckNetLook` runs after scene.ts has set the scene's container and solids.
 */
import data from "./duck-net.generated.json";
import { studioStageSceneryGraph } from "../../core/studio-stage-scene";
import type { SceneDescription, Vec3 } from "../../core/model";
import type { SceneDefinition } from "../../core/scene-definition";
import type { SceneryNode } from "../../core/scenery-graph";

type Triple = readonly [number, number, number];
interface Part { readonly name: string; readonly kind: "box" | "ellipsoid" | "cylinder" | "cone"; readonly p: Triple; readonly d: Triple; readonly q: readonly [number, number, number, number]; readonly color: Triple; readonly surface: string }
const levels = (data as unknown as { readonly levels: readonly { readonly number: number; readonly parts: readonly Part[] }[] }).levels;
const v = (t: Triple): Vec3 => ({ x: t[0], y: t[1], z: t[2] });

/** The scene definition's presentation, shared by every level (no render profile or presentation mode yet: the
 * defaults). */
export const duckNetPresentation: Pick<SceneDefinition, "environment" | "containerShell" | "camera" | "renderProfile" | "presentationMode"> = {
  environment: "garden",
  containerShell: "authored",
  camera: { target_m: { x: -0.1, y: 0.55, z: 0.05 }, distance_m: 3.6, elevation_rad: 0.72, azimuth_rad: -0.35 },
};

/** A Blender part as a scenery node (cylinders and cones are Y-aligned in both). */
export function duckNetSceneryNode(part: Part, index: number): SceneryNode {
  const place = { units: "metres" as const, position: v(part.p), orientation: { w: part.q[0], x: part.q[1], y: part.q[2], z: part.q[3] } };
  const material = { colorLinear: part.color, surface: part.surface as "wood" };
  const base = { id: `duck-net/${index}`, group: `duck-net/${part.name}`, place, material };
  if (part.kind === "box") return { ...base, kind: "box", halfSize: v(part.d) };
  if (part.kind === "ellipsoid") return { ...base, kind: "ellipsoid", radius: v(part.d) };
  if (part.kind === "cylinder") return { ...base, kind: "cylinder", radius: part.d[0], halfHeight: part.d[1] };
  if (part.kind === "cone") return { ...base, kind: "cone", baseRadius: part.d[0], halfHeight: part.d[1], topRadius: part.d[2] };
  throw new Error(`Duck Net part kind ${String((part as Part).kind)} is unknown`);
}

/** Dress a level built by scene.ts. Sets scene.scenery (every visual node), lighting, surfaceStyle and the water optics. */
export function applyDuckNetLook(scene: SceneDescription, level: number): void {
  const authored = levels.find(l => l.number === level);
  if (!authored) throw new Error(`Duck Net has no level ${level}`);
  scene.fluid = { ...scene.fluid, optics: { indexOfRefraction: 1.333, absorption_mInv: [0.35, 0.12, 0.09], roughness: 0.04 } };
  const stage = studioStageSceneryGraph(scene);
  scene.scenery = { ...stage, nodes: [...stage.nodes.filter(node => node.kind === "room-shell" || node.id === "stage/floor"), ...authored.parts.map(duckNetSceneryNode)] };
  scene.surfaceStyle = "smooth";
  scene.lighting = {
    directional: { direction: [-0.45, 0.82, 0.35], colorLinear: [1, 0.93, 0.8], intensity: 3.4 },
    environment: { diffuseScale: 1, specularScale: 1, lowerRadianceLinear: [0.3, 0.28, 0.2], upperRadianceLinear: [0.6, 0.78, 1.0], accentRadianceLinear: [0.95, 0.8, 0.55] },
    grade: { toneCurve: "agx", exposure: 1.1, whiteBalance: [1.02, 1, 0.97] },
  };
}
