import assert from "node:assert/strict";
import test from "node:test";
import { createEmptyScene } from "../lib/core/empty-scene";
import { sceneWithSolidStroke, solidWorldChangedPages, solidWorldForFluidLattice, type SolidWorld, type SolidWorldVoxelPatch } from "../lib/core/solid-world";
import { solidEditPatches } from "../lib/core/simulation/interaction-capabilities";
import { sceneFluidLatticeDimensions, sceneLatticeDimensions } from "../lib/core/scene-lattice-dimensions";
import { brickStaticMask } from "../lib/methods/narrow-band/brick-static.wgsl";
import type { SceneDescription } from "../lib/core/model";

// A container of 22x24x18 cells in a 32^3 fluid lattice: the padding fills slabs past +x, +z and the closed top. A
// stroke's padded world is carried from its predecessor's; it must hold what composing the padding afresh does.
function paddedScene(): SceneDescription {
  const empty = createEmptyScene();
  return { ...empty, container: { ...empty.container, width_m: 1.1, depth_m: 0.9 } };
}

// Content, not page revisions: a revision counts the compositions that copied a page, so a document composed afresh
// numbers even its canonical world's pages differently.
const pageKey = (page: SolidWorld["pages"][number]) => page.coordinate.join(",");
function assertSameWorld(carried: SolidWorld, fresh: SolidWorld, label: string) {
  assert.deepEqual(carried.pages.map(pageKey), fresh.pages.map(pageKey), `${label}: the same pages in the same order`);
  carried.pages.forEach((page, index) => {
    const other = fresh.pages[index]!;
    for (const field of ["solidFraction", "signedDistanceQ8", "materialId", "authored"] as const) {
      assert.deepEqual(Array.from(page[field] ?? []), Array.from(other[field] ?? []), `${label}: page ${pageKey(page)} ${field}`);
    }
  });
  assert.equal(carried.patches.length, fresh.patches.length, `${label}: the same patch list`);
}

test("a stroke's padded fluid-lattice world is carried from its predecessor's, page for page, with a stroke-sized delta", () => {
  const base = paddedScene();
  assert.deepEqual(sceneLatticeDimensions(base, Number.MAX_SAFE_INTEGER), [22, 24, 18]);
  assert.deepEqual(sceneFluidLatticeDimensions(base, Number.MAX_SAFE_INTEGER), [32, 32, 32]);
  const strokes: SolidWorldVoxelPatch[][] = [
    [{ operation: "fill", minimum: [2, 0, 2], maximumExclusive: [20, 6, 16], materialId: 3 }],
    // A clear that crosses the +x face into the padding: the padding wins there, as it does composed afresh.
    [{ operation: "clear", minimum: [18, 2, 4], maximumExclusive: [27, 9, 9], affectsScenery: true }],
    solidEditPatches(base, { command: "sphere", operation: "clear", center_m: { x: 0.12, y: 0.2, z: 0.05 }, radius_m: 0.11 }),
    solidEditPatches(base, { command: "sphere", operation: "fill", center_m: { x: 0.4, y: 0.25, z: 0.3 }, radius_m: 0.08, materialId: 5 }),
    // A paint, and a fill that reaches past the top and the +z face.
    [{ operation: "paint", minimum: [0, 0, 0], maximumExclusive: [8, 4, 8], materialId: 7 }],
    [{ operation: "fill", minimum: [10, 20, 14], maximumExclusive: [14, 30, 22], materialId: 2 }],
  ];
  const live = brickStaticMask(base, { always: true, padding: true })!;
  let scene = base, padded = solidWorldForFluidLattice(base);
  live.update(padded);
  const history = [scene];
  for (const [index, patches] of strokes.entries()) {
    const next = sceneWithSolidStroke(scene, patches), carried = solidWorldForFluidLattice(next);
    assertSameWorld(carried, solidWorldForFluidLattice(structuredClone(next)), `stroke ${index}`);
    const changed = solidWorldChangedPages(padded, carried);
    assert.ok(changed, `stroke ${index}: the delta reaches the predecessor's padded world`);
    assert.ok(changed.length > 0 && changed.length < carried.pages.length / 4, `stroke ${index}: ${changed.length} of ${carried.pages.length} pages`);
    // The mask folds the carried world by its delta and reads as one built from the edited scene afresh.
    live.update(carried);
    assert.deepEqual(Array.from(live.words), Array.from(brickStaticMask(structuredClone(next), { always: true, padding: true })!.words), `stroke ${index}: mask`);
    scene = next; padded = carried; history.push(next);
  }
  // Undo to an earlier document, and a branch composed from it: both read as composed afresh.
  const undone = history[2]!;
  assertSameWorld(solidWorldForFluidLattice(undone), solidWorldForFluidLattice(structuredClone(undone)), "undo");
  live.update(solidWorldForFluidLattice(undone));
  assert.deepEqual(Array.from(live.words), Array.from(brickStaticMask(structuredClone(undone), { always: true, padding: true })!.words), "undo: mask");
  const branch = sceneWithSolidStroke(undone, [{ operation: "clear", minimum: [4, 1, 4], maximumExclusive: [9, 5, 9] }]);
  assertSameWorld(solidWorldForFluidLattice(branch), solidWorldForFluidLattice(structuredClone(branch)), "branch");
});
