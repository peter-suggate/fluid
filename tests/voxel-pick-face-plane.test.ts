/**
 * A pointer ray that lies exactly in a cell-face plane (an axis-aligned ray at a round coordinate) must pick the visible
 * voxel surface (AGENTS.md hit testing). Before the fix, floor put the walk in one column whose exact box then missed
 * the ray by 1e-17, and with no motion on that axis the walk never left the column: vertical rays at z = 0.05, 0.1,
 * 0.3 and -0.1 on canal-digger-1's terrace hit nothing while z +- 1e-7 hit it at y 0.9 (reported by lane G,
 * docs/plans/games/progress-lane-g.md). The reader now walks both sides of such a plane and keeps the nearer hit.
 */
import assert from "node:assert/strict";
import test from "node:test";
import { findSceneDefinition } from "../lib/core/scenes";
import { sceneDocument } from "../lib/core/scene-definition";
import { voxelReaderForScene } from "../lib/core/voxel-editor/voxel-reader";
import type { SceneDescription } from "../lib/core/model";

const down = (x: number, z: number) => ({ origin: { x, y: 1.5, z }, direction: { x: 0, y: -1, z: 0 } });

test("voxel pick: a ray in a cell-face plane hits the surface the rays beside it hit, on the ray as given", () => {
  const scene: SceneDescription = { ...sceneDocument(findSceneDefinition("canal-digger-1")!), scenery: undefined };
  const reader = voxelReaderForScene(scene);
  for (const z of [0.05, 0.1, 0.3, -0.1]) for (const x of [-1.2, -1.2013]) {
    const on = reader.pick(down(x, z)), below = reader.pick(down(x, z - 1e-7)), above = reader.pick(down(x, z + 1e-7));
    assert.ok(below && above, `the rays beside (${x}, ${z}) hit the terrace`);
    assert.ok(on, `the ray in the plane at (${x}, ${z}) hits the terrace`);
    assert.ok(Math.abs(on.distance_m - Math.min(below.distance_m, above.distance_m)) < 1e-9, `nearest of the two sides at (${x}, ${z})`);
    assert.equal(on.point_m.x, x); assert.equal(on.point_m.z, z);
  }
});

test("voxel pick: in the plane between a solid column and an empty one, the ray finds the solid side", () => {
  const scene: SceneDescription = { ...sceneDocument(findSceneDefinition("canal-digger-1")!), scenery: undefined };
  const reader = voxelReaderForScene(scene), h = scene.voxelDomain.finestCellSize_m;
  // Scan a row of face planes for one whose two sides differ in height: the plane ray must report the higher one.
  let checked = 0;
  for (let k = -30; k <= 30 && checked < 3; k += 1) {
    const x = k * h, z = 0.0117;
    const left = reader.pick(down(x - 1e-6, z)), right = reader.pick(down(x + 1e-6, z));
    if (!left || !right || Math.abs(left.distance_m - right.distance_m) < h / 2) continue;
    const on = reader.pick(down(x, z));
    assert.ok(on && Math.abs(on.distance_m - Math.min(left.distance_m, right.distance_m)) < 1e-5, `step at x ${x}`);
    checked += 1;
  }
  assert.ok(checked > 0, "the row crosses a step in the terrain");
});
