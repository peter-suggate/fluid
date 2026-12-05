/**
 * Broadside's look: the setting, light, water optics and presentation. The scenes agent owns this file (and
 * tools/blender/broadside_scenery.py); the game, its ships and the arena's gameplay geometry (arena.ts, index.ts)
 * stay with lane B. Nothing here may change the arena's extents, cell size or waterline.
 */
import type { SceneDefinition } from "../../core/scene-definition";
import type { SceneDescription } from "../../core/model";
import { studioStageSceneryGraph } from "../../core/studio-stage-scene";
import { ARENA } from "./arena";

/** Sets the scene's scenery, lighting, surface style and water optics. */
export function applyBroadsideLook(scene: SceneDescription): void {
  scene.fluid = { ...scene.fluid, optics: { indexOfRefraction: 1.333, absorption_mInv: [.48, .16, .095], roughness: .055 } };
  const stage = studioStageSceneryGraph(scene);
  scene.scenery = { ...stage, nodes: stage.nodes.filter(node => node.kind === "room-shell" || node.id === "stage/floor") };
  scene.surfaceStyle = "smooth";
  // Lighting: the empty scene's default (no grade) for now.
}

/** The scene definition's presentation fields. */
export const broadsidePresentation = {
  environment: "stage",
  camera: { target_m: { x: 0, y: ARENA.waterline_m, z: 0 }, distance_m: 15, elevation_rad: .6, azimuth_rad: .5 },
  renderProfile: undefined,
  presentationMode: undefined,
  containerShell: undefined,
} satisfies Pick<SceneDefinition, "environment" | "camera" | "renderProfile" | "presentationMode" | "containerShell">;
