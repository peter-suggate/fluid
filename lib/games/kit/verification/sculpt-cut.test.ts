/**
 * A game's dig, leak clear or patch goes through solidEditPatches, then sceneWithSolidStroke (the publishSolid path).
 * On a game scene with voxel terraces and sampled-volume props (the scenes agent's field-program nodes) the same
 * clear must open the drawn surface and the collision voxels together, keep the scenery and every untouched surface,
 * and survive save/load and undo (AGENTS.md scene authoring contract). A fill shows where it was built.
 *
 * The rays sit a little off the cell planes: a ray lying exactly in a cell-face plane misses the voxel surface
 * (visibleToolSurface, a shared editor defect reported in docs/plans/games/progress-lane-g.md).
 */
import assert from "node:assert/strict";
import test from "node:test";
import { findSceneDefinition } from "../../../core/scenes";
import { sceneDocument } from "../../../core/scene-definition";
import { parseScene, serializeScene, type SceneDescription } from "../../../core/model";
import { sampleSolidWorld, sceneWithSolidStroke, solidWorldForFluidLattice } from "../../../core/solid-world";
import { visibleToolSurface } from "../../../core/voxel-editor/surface";
import { createEditorHistoryStore } from "../../../core/stores/history-store";
import { solidEditPatches } from "../../../core/simulation/interaction-capabilities";
import { registerSceneMeshAssets } from "../../../../tools/blender/register-assets";

const down = (x: number, z: number) => ({ origin: { x, y: 1.5, z }, direction: { x: 0, y: -1, z: 0 } });
const solidAt = (scene: SceneDescription, p: { x: number; y: number; z: number }) => {
  const h = scene.voxelDomain.finestCellSize_m;
  const cell = [Math.floor((p.x + scene.container.width_m / 2) / h), Math.floor(p.y / h), Math.floor((p.z + scene.container.depth_m / 2) / h)] as const;
  return sampleSolidWorld(solidWorldForFluidLattice(scene), cell).solidFraction;
};

test("a game dig cuts the sampled-volume ground and props with the collision voxels, keeping the rest", async () => {
  const definition = findSceneDefinition("canal-digger-1")!;
  const original = sceneDocument(definition);
  await registerSceneMeshAssets(original);
  const ground = down(-1.2013, 0.0117), rockery = down(-1.2527, -0.7263), untouched = down(0.2263, 1.0167);
  const groundBefore = visibleToolSurface(original, ground)!, rockeryBefore = visibleToolSurface(original, rockery)!;
  const untouchedBefore = visibleToolSurface(original, untouched);
  assert.ok(groundBefore && !groundBefore.scenery, "the terraces are voxel ground (drawn by the terrain shell)");
  assert.ok(rockeryBefore.scenery, "a sampled-volume prop in the dig area is pickable");
  assert.ok(untouchedBefore?.scenery);

  let scene = original;
  for (const hit of [groundBefore, rockeryBefore])
    scene = sceneWithSolidStroke(scene, solidEditPatches(scene, { command: "sphere", operation: "clear", center_m: hit.point, radius_m: 0.11 }));
  assert.equal(scene.scenery, original.scenery, "the authored scenery is kept, not replaced");
  const groundAfter = visibleToolSurface(scene, ground), rockeryAfter = visibleToolSurface(scene, rockery);
  assert.ok(!groundAfter || groundAfter.distance_m > groundBefore.distance_m + 0.08, "the dig opens the drawn ground");
  assert.ok(!rockeryAfter || rockeryAfter.distance_m > rockeryBefore.distance_m + 0.08, "the dig opens the prop");
  const below = { ...groundBefore.point, y: groundBefore.point.y - 0.06 };
  assert.ok(solidAt(original, below) > 0.5 && solidAt(scene, below) < 0.5, "the same dig opens the collision voxels");
  assert.deepEqual(visibleToolSurface(scene, untouched), untouchedBefore, "untouched surfaces are unchanged");

  const loaded = parseScene(serializeScene(scene));
  assert.deepEqual(visibleToolSurface(loaded, ground), groundAfter);
  assert.deepEqual(visibleToolSurface(loaded, rockery), rockeryAfter);
  const history = createEditorHistoryStore();
  history.getState().record({ label: "Dig", scene: original, presetId: definition.id });
  const restored = history.getState().undo({ label: "Dig", scene, presetId: definition.id })!.scene;
  assert.deepEqual(visibleToolSurface(restored, ground), groundBefore);
  assert.deepEqual(visibleToolSurface(restored, rockery), rockeryBefore);

  // A built wall (a fill) on the cut ground shows where it was built, and blocks the collision there.
  const at = groundAfter ? { ...groundAfter.point, y: groundAfter.point.y + 0.04 } : below;
  const built = sceneWithSolidStroke(scene, solidEditPatches(scene, { command: "sphere", operation: "fill", center_m: at, radius_m: 0.08, materialId: 25 }));
  const wall = visibleToolSurface(built, ground);
  assert.ok(wall && wall.distance_m < (groundAfter?.distance_m ?? Infinity) - 0.04, "the fill is visible and pickable");
  assert.ok(solidAt(built, at) > 0.5, "the fill closes the collision");
});
