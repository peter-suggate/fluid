/**
 * Dam Keeper's look: every visual node of the scenery (the stage shell and floor, then the Blender props), the
 * lighting, the surface style and the water's optics, plus the scene definition's presentation fields. Owned by the
 * scenes agent; the gameplay (terrain, markers, entities, inflow) stays in scene.ts.
 */
import data from "./dam-keeper.generated.json";
import { studioStageSceneryGraph } from "../../core/studio-stage-scene";
import type { SceneDescription } from "../../core/model";
import type { SceneDefinition } from "../../core/scene-definition";
import { canalSceneryNode, type CanalPart } from "../canal-digger/look";

const source = data as unknown as { readonly parts: readonly CanalPart[] };

/** The scene definition's presentation fields. */
export const damPresentation: Pick<SceneDefinition, "environment" | "containerShell" | "camera" | "renderProfile" | "presentationMode"> = {
  environment: "garden", containerShell: "authored",
  camera: { target_m: { x: 0.1, y: 0.5, z: 0 }, distance_m: 5.0, elevation_rad: 0.6, azimuth_rad: 0.55 },
};

/** Dress the level: scenery, lighting, surface style and water optics. Call after the container and fluid are set. */
export function applyDamLook(scene: SceneDescription): void {
  scene.fluid = { ...scene.fluid, optics: { indexOfRefraction: 1.333, absorption_mInv: [0.35, 0.1, 0.07], roughness: 0.04 } };
  const stage = studioStageSceneryGraph(scene);
  scene.scenery = { ...stage, nodes: [...stage.nodes.filter(node => node.kind === "room-shell" || node.id === "stage/floor"),
    ...source.parts.map((part, i) => ({ ...canalSceneryNode(part, i), id: `dam/${i}`, group: `dam/${part.name}` }))] };
  scene.surfaceStyle = "smooth";
  scene.lighting = {
    directional: { direction: [-0.45, 0.8, 0.4], colorLinear: [1, 0.88, 0.72], intensity: 3.0 },
    environment: { diffuseScale: 1, specularScale: 1, lowerRadianceLinear: [0.3, 0.27, 0.21], upperRadianceLinear: [0.6, 0.76, 1.0], accentRadianceLinear: [0.9, 0.72, 0.5] },
    grade: { toneCurve: "agx", exposure: 1.05, whiteBalance: [1.02, 1, 0.97] },
  };
}
