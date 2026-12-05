import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { decodeMeshVolume } from "../lib/core/imported-assets/mesh-volume";
import { meshAssetHeader, registerMeshAssetDistanceField } from "../lib/core/imported-assets/asset-library";
import { createEmptyScene, minimalRoomSceneryGraph } from "../lib/core/empty-scene";
import type { EditorRay } from "../lib/core/editor-entity";
import { scenerySurfaceAt } from "../lib/core/editor-scenery";
import { parseScene, type SceneDescription } from "../lib/core/model";
import { createBackyardPoolPartyScene, POOL_PARTY_INTERACTIVE_CELL_M } from "../lib/core/backyard-pool-party-scene";
import { sampleSolidWorld, solidWorldForScene, sceneWithSolidStroke } from "../lib/core/solid-world";
import { SVO_SCULPT_CUT_MAXIMUM_RECORDS } from "../lib/svo/features/scene-publication/svo-sculpt-cuts";
import { sceneCellSizes_m } from "../lib/core/scene-lattice";
import { SOLID_PATCH_ELLIPSOID_KIND } from "../lib/core/solid-patch/kind";
import { ellipsoidBounds } from "../lib/core/solid-patch/ellipsoid-bounds";
import { packSvoSculptCuts, sampleSvoSculptCuts } from "../lib/svo/features/scene-publication/svo-sculpt-cuts";
import { createHash } from "node:crypto";
import { penDiameterControl, penTool } from "../lib/core/voxel-editor/plugins/pen";
import { adjustableControl, toolValues, type ToolUpdate } from "../lib/core/voxel-editor/plugin";
import { materialControl, mirrorControls, operationControl } from "../lib/core/voxel-editor/controls";
import { mirrorCentres } from "../lib/core/voxel-editor/geometry";
import { voxelTools } from "../lib/core/voxel-editor/registry";

function scene(): SceneDescription {
  const result = createEmptyScene();
  result.scenery = { ...minimalRoomSceneryGraph, nodes: [{ ...minimalRoomSceneryGraph.nodes.find(node => node.kind === "room-shell")!, faces: [] }] };
  result.solidVoxels = [{ operation: "fill", minimum: [2, 1, 2], maximumExclusive: [30, 4, 30], materialId: 2 }];
  return result;
}
function ray(scene: SceneDescription, x: number, z = 8): EditorRay {
  const h = sceneCellSizes_m(scene);
  return { origin: { x: -scene.container.width_m / 2 + (x + .5) * h[0], y: 2,
    z: -scene.container.depth_m / 2 + (z + .5) * h[2] }, direction: { x: 0, y: -1, z: 0 } };
}
const values = (size = 1, mode = 0) => toolValues(penTool, { size, operation: mode });

test("pen is a live tool with adjustable diameter that reads the rail's shared operation", () => {
  assert.equal(voxelTools.get("pen"), penTool);
  assert.equal(penTool.execution, "live");
  assert.equal(adjustableControl(penTool, false), penDiameterControl);
  assert.equal(adjustableControl(penTool, true), penDiameterControl);
  assert.equal(values(500).size, 64);
  assert.equal(values(0).size, 1);
  assert.ok(penTool.ui.controls.includes(operationControl), "one operation switch, the rail's, not a second Draw/Carve");
  assert.ok(!penTool.ui.controls.some(c => c.id === "mode"));
  for (const mirror of mirrorControls) assert.ok(penTool.ui.controls.includes(mirror));
  assert.equal(voxelTools.get("voxel"), undefined, "the Voxel brush is folded into the pen");
});

/**
 * The pen's feel, pinned: the exact patches of a long scripted drag — subcell
 * motion, a slope onto a step, a scenery block, a miss and a return — for every
 * diameter class and both directions, before and after it was moved onto the
 * shared operation switch. A change here is a change to how drawing feels.
 */
test("Draw and Carve produce exactly the strokes they did before Pen absorbed the Voxel brush", () => {
  const base = createEmptyScene();
  base.scenery = { ...minimalRoomSceneryGraph, nodes: [{ ...minimalRoomSceneryGraph.nodes.find(n => n.kind === "room-shell")!, faces: [] },
    { kind: "box", id: "block", place: { units: "metres", position: { x: 0.3, y: .6, z: 0 } }, halfSize: { x: .2, y: .1, z: .2 },
      material: { colorLinear: [1, 1, 1] } }] } as never;
  base.solidVoxels = [{ operation: "fill", minimum: [2, 1, 2], maximumExclusive: [30, 6, 30], materialId: 2 },
    { operation: "fill", minimum: [16, 6, 2], maximumExclusive: [30, 10, 30], materialId: 3 }];
  const h = sceneCellSizes_m(base);
  const at = (x: number, z: number, dx = 0, dz = 0) => ({ origin: { x: -base.container.width_m / 2 + x * h[0], y: 2,
    z: -base.container.depth_m / 2 + z * h[2] }, direction: { x: dx, y: -1, z: dz } });
  const path = [...Array.from({ length: 40 }, (_, i) => at(6 + i * .55, 8 + i * .31, .1, -.05)),
    ...Array.from({ length: 40 }, (_, i) => at(28 - i * .5, 20 - i * .2)), at(10, 10), { ...at(10, 10), direction: { x: 0, y: 1, z: 0 } },
    at(10.3, 10.1)];
  const canonical = (v: unknown): string => JSON.stringify(v, (_k, x) => x && typeof x === "object" && !Array.isArray(x)
    ? Object.fromEntries(Object.entries(x).sort(([a], [b]) => a < b ? -1 : 1)) : x);
  // Re-pinned after 6fd55367 (a ray in a cell-face plane walks both sides and keeps the nearer surface): the second
  // leg's straight-down rays sit on x and z face planes (x = 28, 27, ...), and the old reader put sample 40's draw at
  // [27, 9, 20], inside the step (solid to y 10), where the new one puts it on the step's top, [28, 10, 20]; the strokes
  // after it follow. Draw/Carve and Alt stay mirror images.
  const golden: Record<string, string> = {
    "1/0/false": "70ffd0631842d4fc:61", "1/0/true": "e893431380f5bd09:58", "1/1/false": "e893431380f5bd09:58", "1/1/true": "70ffd0631842d4fc:61",
    "2/0/false": "3dbde67c38027302:191", "2/0/true": "3e1f6bbb6d561014:191", "2/1/false": "3e1f6bbb6d561014:191", "2/1/true": "3dbde67c38027302:191",
    "5/0/false": "0a57f332b9eef8ce:202", "5/0/true": "a32f7b5a1bfd9c47:191", "5/1/false": "a32f7b5a1bfd9c47:191", "5/1/true": "0a57f332b9eef8ce:202",
    "9/0/false": "b8fff81e5321b19d:211", "9/0/true": "69a1594d93af61f4:190", "9/1/false": "69a1594d93af61f4:190", "9/1/true": "b8fff81e5321b19d:211",
  };
  for (const size of [1, 2, 5, 9]) for (const operation of [0, 1]) for (const invert of [false, true]) {
    const gesture = penTool.begin({ scene: base, ray: path[0]!, values: toolValues(penTool, { size, operation, material: 4 }), invert })!;
    let last: ToolUpdate | undefined;
    for (const sample of path) last = gesture.update(sample) ?? last;
    const digest = createHash("sha256").update(canonical(last!.patches)).digest("hex").slice(0, 16);
    assert.equal(`${digest}:${last!.patches.length}`, golden[`${size}/${operation}/${invert}`], `size ${size}, operation ${operation}, invert ${invert}`);
  }
});

test("Paint repaints solids under the nib, live and subcell, and Alt does not turn it into an edit", () => {
  const base = scene(), start = ray(base, 10);
  const material = materialControl.options.find(option => option.value !== 2)!.value;
  for (const invert of [false, true]) {
    const gesture = penTool.begin({ scene: base, ray: start, values: toolValues(penTool, { size: 5, operation: 2, material }), invert })!;
    const first = gesture.update(start)!;
    assert.equal(first.patches.length, 1);
    const patch = first.patches[0]!;
    assert.equal(patch.operation, "paint");
    assert.equal(patch.kind, SOLID_PATCH_ELLIPSOID_KIND);
    assert.equal(patch.materialId, material);
    assert.equal(patch.affectsScenery, undefined);
    assert.equal(first.tone, "prop");
    const moved = gesture.update(ray(base, 16))!;
    assert.deepEqual(moved.patches.slice(0, 1), first.patches, "paint appends like every live stroke");
    assert.ok(moved.patches.length > 3);
    const painted = sceneWithSolidStroke(base, moved.patches);
    assert.deepEqual(painted.solidVoxels.slice(0, 1), base.solidVoxels, "the authored solid stays; paint is a later patch");
    // A return pass over painted ground lands at the same height: paint moves no surface.
    gesture.update({ ...start, direction: { x: 0, y: 1, z: 0 } });
    const returned = gesture.update(start)!;
    assert.ok(returned.patches.every(p => ellipsoidBounds(p).minimum[1] === ellipsoidBounds(patch).minimum[1]));
  }
  const single = penTool.begin({ scene: base, ray: start, values: toolValues(penTool, { size: 1, operation: 2 }) })!.update(start)!;
  assert.deepEqual(single.patches[0]!.minimum, [10, 3, 8], "a one-voxel repaint takes the cell under the surface");
});

test("Paint refuses a press on scenery rather than painting nothing", () => {
  const base = scene();
  base.scenery = { ...base.scenery!, nodes: [minimalRoomSceneryGraph.nodes[0]!, { kind: "box", id: "block", place: { units: "metres", position: { x: 0, y: .6, z: 0 } },
    halfSize: { x: .2, y: .1, z: .2 }, material: { colorLinear: [1, 1, 1] } }] };
  const start = { origin: { x: .025, y: 2, z: .025 }, direction: { x: 0, y: -1, z: 0 } };
  assert.throws(() => penTool.begin({ scene: base, ray: start, values: toolValues(penTool, { size: 5, operation: 2 }) }), /scenery keeps its own/);
  // The same press erasing cuts the scenery.
  assert.equal(penTool.begin({ scene: base, ray: start, values: values(5, 1) })!.update(start)!.patches[0]!.affectsScenery, true);
});

test("the pen's mirrors stamp every image live and keep accumulating on the mirrored side", () => {
  const base = scene(), start = ray(base, 6);
  const mirror = { [mirrorControls[0].id]: 1 };
  const gesture = penTool.begin({ scene: base, ray: start, values: toolValues(penTool, { size: 5, operation: 0, ...mirror }) })!;
  const first = gesture.update(start)!;
  assert.equal(first.patches.length, 2, "the stamp and its image");
  const [a, b] = first.patches.map(p => ellipsoidBounds(p));
  const centre = mirrorCentres(base)[0];
  assert.equal(a!.minimum[0] + b!.maximumExclusive[0], centre, "the image is the stamp reflected through the tank's middle");
  assert.equal(first.highlight.kind, "paths");
  gesture.update({ ...start, direction: { x: 0, y: 1, z: 0 } });
  const second = gesture.update(start)!;
  assert.equal(second.patches.length, 4);
  assert.ok(ellipsoidBounds(second.patches[3]!).minimum[1] > b!.minimum[1], "the image builds higher on the return pass too");
});

test("pen fills fast-motion gaps with surface samples and never creates a selection", () => {
  const base = scene(), start = ray(base, 4);
  const gesture = penTool.begin({ scene: base, ray: start, values: values() })!;
  assert.equal(gesture.surface, true);
  assert.equal(gesture.advance, undefined);
  const first = gesture.update(start)!;
  assert.equal(first.selection, undefined);
  assert.deepEqual(first.patches[0]!.minimum, [4, 4, 8]);
  const moved = gesture.update(ray(base, 12))!;
  assert.deepEqual(moved.patches.slice(0, first.patches.length), first.patches, "updates retain their accepted prefix");
  assert.deepEqual(moved.patches.map(p => p.minimum[0]), [4, 5, 6, 7, 8, 9, 10, 11, 12]);
  assert.ok(moved.patches.every(p => p.minimum[1] === 4 && p.operation === "fill"));
  assert.equal(moved.selection, undefined);
  assert.equal(moved.highlight.kind, "box", "the nib alone is outlined, never the accumulated region");
  assert.deepEqual(gesture.update(ray(base, 12))!.patches, moved.patches, "stationary pointer doesn't duplicate stamps");
  assert.equal(base.solidVoxels.length, 1, "geometry plugin leaves publication to the live host");
});

test("Draw and Carve accumulate on a return pass within the same drag", () => {
  for (const size of [1, 5]) for (const mode of [0, 1]) for (const stepped of [false, true]) {
    const base = scene();
    base.solidVoxels = [{ operation: "fill", minimum: [2, 1, 2], maximumExclusive: [30, 16, 30] }];
    const start = ray(base, 8.125), gesture = penTool.begin({ scene: base, ray: start, values: values(size, mode) })!;
    const first = gesture.update(start)!;
    const height = (patch: typeof first.patches[number]) => ellipsoidBounds(patch).minimum[1];
    const initialHeight = height(first.patches[0]!);
    assert.equal(gesture.update(start), first, "holding still reuses the preview without accumulating");
    if (stepped) for (let x = 9; x < 20; x++) gesture.update(ray(base, x + .125));
    const outward = gesture.update(ray(base, 20.125))!;
    assert.ok(outward.patches.every(p => height(p) === initialHeight),
      `a single sweep keeps its depth: size=${size}, mode=${mode}, stepped=${stepped}`);
    if (stepped) for (let x = 19; x > 8; x--) gesture.update(ray(base, x + .125));
    const returned = gesture.update(start)!;
    assert.deepEqual(returned.patches.slice(0, outward.patches.length), outward.patches,
      "a return pass preserves the accepted prefix for live publication and undo");
    const finalHeight = height(returned.patches.at(-1)!);
    assert.ok(mode === 1 ? finalHeight < initialHeight : finalHeight > initialHeight,
      `${mode === 1 ? "carve deepens" : "draw builds"} with diameter ${size}, stepped=${stepped}`);
    assert.equal(gesture.update(start), returned, "pausing after a return pass does not accumulate again");
    assert.equal(base.solidVoxels.length, 1, "picking does not mutate the original document");
  }
});

test("leaving the surface and returning adds another layer without releasing", () => {
  for (const mode of [0, 1]) {
    const base = scene(), start = ray(base, 8);
    const gesture = penTool.begin({ scene: base, ray: start, values: values(1, mode) })!;
    gesture.update(start);
    const miss = { ...start, direction: { x: 0, y: 1, z: 0 } };
    gesture.update(miss);
    const second = gesture.update(start)!;
    assert.deepEqual(second.patches.map(p => p.minimum[1]), mode === 1 ? [3, 2] : [4, 5]);
    gesture.update(miss);
    const third = gesture.update(start)!;
    assert.deepEqual(third.patches.map(p => p.minimum[1]), mode === 1 ? [3, 2, 1] : [4, 5, 6]);
    assert.equal(gesture.update(start), third);
  }
});

test("small rounded-brush motion does not repeatedly deepen the same footprint", () => {
  for (const mode of [0, 1]) {
    const base = scene(), start = ray(base, 10);
    const gesture = penTool.begin({ scene: base, ray: start, values: values(5, mode) })!;
    const first = gesture.update(start)!;
    for (let i = 0; i < 3; i++) {
      gesture.update(ray(base, 10.25));
      const returned = gesture.update(start)!;
      assert.equal(returned.patches.length, 2);
      assert.ok(returned.patches.every(p => ellipsoidBounds(p).minimum[1]
        === ellipsoidBounds(first.patches[0]!).minimum[1]));
    }
  }
});

test("each interpolated pen sample follows the actual stepped surface", () => {
  const base = scene();
  base.solidVoxels = [...base.solidVoxels, { operation: "fill", minimum: [16, 4, 2], maximumExclusive: [30, 8, 30], materialId: 2 }];
  const start = ray(base, 12), gesture = penTool.begin({ scene: base, ray: start, values: values() })!;
  gesture.update(start);
  const result = gesture.update(ray(base, 20))!;
  assert.ok(result.patches.some(p => p.minimum[0] < 16));
  assert.ok(result.patches.some(p => p.minimum[0] >= 16));
  for (const patch of result.patches) assert.equal(patch.minimum[1], patch.minimum[0] < 16 ? 4 : 8);
});

test("rounded Draw and Carve stamps have adjustable diameter and opposite modifier", () => {
  const base = scene(), start = ray(base, 10);
  for (const mode of [0, 1]) for (const invert of [false, true]) {
    const gesture = penTool.begin({ scene: base, ray: start, values: values(5, mode), invert })!;
    const result = gesture.update(start)!;
    const patch = result.patches[0]!;
    assert.equal(patch.kind, SOLID_PATCH_ELLIPSOID_KIND);
    const bounds = ellipsoidBounds(patch);
    assert.deepEqual(bounds.maximumExclusive.map((v, a) => v - bounds.minimum[a]!), [5, 5, 5]);
    assert.equal(patch.operation, (mode === 1) !== invert ? "clear" : "fill");
    assert.equal(result.selection, undefined);
    assert.equal(result.highlight.kind, "paths");
  }
  const carve = penTool.begin({ scene: base, ray: start, values: values(1, 1) })!.update(start)!;
  assert.deepEqual(carve.patches[0]!.minimum, [10, 3, 8], "single-cell carving lands inside the surface");
});

test("rounded carving follows subcell motion and leaves a smooth diagonal groove", () => {
  const base = scene(), start = ray(base, 10.125, 8.125), h = sceneCellSizes_m(base);
  const gesture = penTool.begin({ scene: base, ray: start, values: values(5, 1) })!;
  const first = gesture.update(start)!.patches[0]!;
  const bounds = ellipsoidBounds(first);
  assert.deepEqual(bounds.minimum, [8.125, 1.5, 6.125]);
  const small = gesture.update(ray(base, 10.375, 8.375))!;
  assert.equal(small.patches.length, 2, "movement within the same voxel changes the rounded cut");
  const moved = gesture.update(ray(base, 14.125, 12.125))!;
  const packed = packSvoSculptCuts(moved.patches, {
    origin_m: [-base.container.width_m / 2, 0, -base.container.depth_m / 2], cellSize_m: h,
  });
  // Across a diagonal stroke, the bottom stays close to the intended radius
  // instead of jumping a voxel whenever the snapped stamp centre changes.
  for (let i = 0; i <= 64; i++) {
    const t = i / 64, x = 10.625 + 4 * t, z = 8.625 + 4 * t;
    const d = sampleSvoSculptCuts(packed, [-base.container.width_m / 2 + x * h[0],
      1.5 * h[1], -base.container.depth_m / 2 + z * h[2]]).distance;
    assert.ok(Math.abs(d) < .04 * Math.max(...h), `groove ripple at ${t}: ${d}`);
  }
  assert.deepEqual(gesture.update(ray(base, 14.125, 12.125))!.patches, moved.patches);
});

test("empty space never becomes a ground-plane stroke and a miss breaks interpolation", () => {
  const base = scene(), start = ray(base, 4);
  const empty = { ...base, solidVoxels: [] };
  assert.equal(penTool.begin({ scene: empty, ray: start, values: values() }), undefined);
  const gesture = penTool.begin({ scene: base, ray: start, values: values() })!;
  const first = gesture.update(start)!;
  const miss = gesture.update({ ...start, direction: { x: 0, y: 1, z: 0 } })!;
  assert.deepEqual(miss.patches, first.patches);
  assert.deepEqual(miss.highlight, { kind: "paths", paths: [] });
  assert.deepEqual(gesture.update(ray(base, 20))!.patches.map(p => p.minimum[0]), [4, 20]);
});

test("interpolation between disconnected surfaces does not stamp the empty gap", () => {
  const base = scene();
  base.solidVoxels = [
    { operation: "fill", minimum: [4, 1, 2], maximumExclusive: [8, 4, 30] },
    { operation: "fill", minimum: [20, 1, 2], maximumExclusive: [24, 4, 30] },
  ];
  const start = ray(base, 5), gesture = penTool.begin({ scene: base, ray: start, values: values() })!;
  gesture.update(start);
  const result = gesture.update(ray(base, 22))!;
  assert.ok(result.patches.every(p => p.minimum[0] < 8 || p.minimum[0] >= 20));
  assert.ok(result.patches.length > 2, "reachable parts of each surface still get intermediate samples");
});

test("Draw and Carve clamp to the nearest scenery surface", () => {
  const base = scene();
  base.scenery = { ...base.scenery!, nodes: [minimalRoomSceneryGraph.nodes[0]!, { kind: "box", id: "block", place: { units: "metres", position: { x: 0, y: .6, z: 0 } },
    halfSize: { x: .2, y: .1, z: .2 }, material: { colorLinear: [1, 1, 1] } }] };
  const start = { origin: { x: .025, y: 2, z: .025 }, direction: { x: 0, y: -1, z: 0 } };
  const hit = scenerySurfaceAt(base, start)!;
  assert.ok(Math.abs(hit.position_m.y - .7) < 1e-5);
  assert.deepEqual(scenerySurfaceAt(base, { ...start, direction: { x: 0, y: -7, z: 0 } }), hit,
    "surface bounds use physical distances for non-unit/interpolated rays too");
  const draw = penTool.begin({ scene: base, ray: start, values: values() })!.update(start)!;
  assert.equal(draw.patches[0]!.minimum[1], 14);
  const carve = penTool.begin({ scene: base, ray: start, values: values(1, 1) })!.update(start)!;
  assert.equal(carve.patches[0]!.minimum[1], 13);
  assert.equal(carve.patches[0]!.affectsScenery, true);
  assert.equal(draw.patches[0]!.affectsScenery, undefined);
});

test("over-budget pen samples leave the accepted cumulative prefix intact", () => {
  const base = scene(), start = ray(base, 4), gesture = penTool.begin({ scene: base, ray: start, values: values(64) })!;
  const first = gesture.update(start)!;
  assert.throws(() => gesture.update(ray(base, 20)), /Stroke is full/);
  assert.deepEqual(gesture.update(start)!.patches, first.patches);
});


test("consecutive scenery strokes pick the newly carved cut face then reveal the ground", () => {
  const base = scene();
  base.scenery = { ...base.scenery!, nodes: [minimalRoomSceneryGraph.nodes[0]!, { kind: "box", id: "block",
    place: { units: "metres", position: { x: 0, y: .6, z: 0 } }, halfSize: { x: .2, y: .1, z: .2 },
    material: { colorLinear: [1, 1, 1] } }] };
  const start = { origin: { x: .025, y: 2, z: .025 }, direction: { x: 0, y: -1, z: 0 } };
  const first = penTool.begin({ scene: base, ray: start, values: values(5, 1) })!.update(start)!;
  const cut = sceneWithSolidStroke(base, first.patches);
  const cap = scenerySurfaceAt(cut, start)!;
  assert.ok(Math.abs(cap.position_m.y - .575) < 1e-4, `cut face follows the brush radius at ${cap.position_m.y}`);
  assert.ok(cap.normal.y > .99, "retained cut wall normal points into the cavity");
  assert.equal(cap.nodeId, "block");
  assert.ok(Math.abs(scenerySurfaceAt(base, start)!.position_m.y - .7) < 1e-5, "old document's uncut pick is unchanged");
  const second = penTool.begin({ scene: cut, ray: start, values: values(4, 1) })!.update(start)!;
  assert.ok(second.patches[0]!.minimum[1] < first.patches[0]!.minimum[1], "new stroke sinks into the exposed cut wall");
  const through = sceneWithSolidStroke(cut, second.patches);
  assert.equal(scenerySurfaceAt(through, start), undefined, "a fully opened hole does not pick the old face or back face");
  const next = penTool.begin({ scene: through, ray: start, values: values(1, 1) })!.update(start)!;
  assert.equal(next.patches[0]!.minimum[1], 3, "the terrain below becomes the nearest editable surface");
  const fromCavity = scenerySurfaceAt(cut, { origin: { x: .025, y: .65, z: .025 }, direction: { x: 0, y: -1, z: 0 } })!;
  assert.ok(Math.abs(fromCavity.position_m.y - cap.position_m.y) < 1e-4, "a ray beginning inside the cavity finds its near cut wall");
});

test("a return pass within one carve drag picks the exposed scenery cut face", () => {
  const base = scene();
  base.scenery = { ...base.scenery!, nodes: [minimalRoomSceneryGraph.nodes[0]!, { kind: "box", id: "block",
    place: { units: "metres", position: { x: 0, y: .6, z: 0 } }, halfSize: { x: .2, y: .1, z: .2 },
    material: { colorLinear: [1, 1, 1] } }] };
  const start = { origin: { x: .025, y: 2, z: .025 }, direction: { x: 0, y: -1, z: 0 } };
  const gesture = penTool.begin({ scene: base, ray: start, values: values(2, 1) })!;
  const first = gesture.update(start)!;
  gesture.update({ ...start, origin: { ...start.origin, x: .325 } });
  const returned = gesture.update(start)!;
  assert.ok(ellipsoidBounds(returned.patches.at(-1)!).minimum[1]
    < ellipsoidBounds(first.patches[0]!).minimum[1]);
  const firstFace = scenerySurfaceAt(sceneWithSolidStroke(base, first.patches), start)!;
  const returnedFace = scenerySurfaceAt(sceneWithSolidStroke(base, returned.patches), start)!;
  assert.ok(returnedFace.position_m.y < firstFace.position_m.y - .02,
    "published geometry deepens the cavity as well as the brush preview");
  assert.equal(gesture.update(start), returned);
});

test("legacy voxel clears do not carve scenery and uncut rays retain exact picks", () => {
  const base = scene();
  base.scenery = { ...base.scenery!, nodes: [minimalRoomSceneryGraph.nodes[0]!, { kind: "box", id: "block",
    place: { units: "metres", position: { x: 0, y: .6, z: 0 } }, halfSize: { x: .2, y: .1, z: .2 },
    material: { colorLinear: [1, 1, 1] } }] };
  const start = { origin: { x: .025, y: 2, z: .025 }, direction: { x: 0, y: -1, z: 0 } };
  const expected = scenerySurfaceAt(base, start);
  const legacy = sceneWithSolidStroke(base, [{ operation: "clear", minimum: [0, 0, 0], maximumExclusive: [32, 32, 32] }]);
  assert.deepEqual(scenerySurfaceAt(legacy, start), expected);
  const distant = sceneWithSolidStroke(base, [{ operation: "clear", minimum: [2, 2, 2], maximumExclusive: [3, 3, 3], affectsScenery: true }]);
  assert.deepEqual(scenerySurfaceAt(distant, start), expected);
});

test("pen continues after the former cut-history capacity without losing prior samples", () => {
  const base = scene();
  base.solidVoxels = [...base.solidVoxels, ...Array.from({ length: SVO_SCULPT_CUT_MAXIMUM_RECORDS - 1 }, () => ({
    operation: "clear" as const, minimum: [2, 2, 2] as const, maximumExclusive: [3, 3, 3] as const, affectsScenery: true,
  }))];
  const start = ray(base, 8), gesture = penTool.begin({ scene: base, ray: start, values: values(1, 1) })!;
  const first = gesture.update(start)!;
  const next = gesture.update(ray(base, 9))!;
  assert.deepEqual(next.patches.slice(0, first.patches.length), first.patches);
  assert.ok(next.patches.length > first.patches.length);
});


function loadPaverField() {
  const asset = "honed-travertine-paver";
  const volume = decodeMeshVolume(gunzipSync(readFileSync(new URL("../public/assets/pool-party/honed-travertine-paver.fvx.gz", import.meta.url))), true);
  registerMeshAssetDistanceField(asset, { header: volume.header, bricks: new Map([...volume.bricks].map(
    ([key, { origin, distance }]) => [key, { origin, distance }])) });
}

test("a pen carve on a native imported paver exposes a pickable interior cut face", () => {
  const asset = "honed-travertine-paver", header = meshAssetHeader(asset);
  loadPaverField();
  const center = header.origin.map((v, i) => v + header.dimensions[i]! * header.cellSize / 2);
  const base = createEmptyScene({ extents_m: { x: 4, y: 4, z: 4 }, finestCellSize_m: .025 });
  base.solidVoxels = [];
  base.scenery = { ...base.scenery!, nodes: [base.scenery!.nodes[0]!, { kind: "field-program", id: "paver",
    place: { units: "metres", position: { x: center[0]!, y: 1 + center[1]!, z: center[2]! } },
    program: { ops: [], result: 0, sampledVolume: { asset } }, material: { colorLinear: [1, 1, 1] } }] };
  const start = { origin: { x: .0125, y: 3, z: .0125 }, direction: { x: 0, y: -1, z: 0 } };
  const original = scenerySurfaceAt(base, start)!;
  assert.equal(original.nodeId, "paver");
  const carve = penTool.begin({ scene: base, ray: start, values: values(1, 1) })!.update(start)!;
  assert.equal(carve.patches[0]!.affectsScenery, true);
  const cut = sceneWithSolidStroke(base, carve.patches);
  const cap = scenerySurfaceAt(cut, start)!;
  assert.ok(cap.position_m.y < original.position_m.y - .001, `original ${original.position_m.y}, cap ${cap.position_m.y}`);
  assert.ok(Math.abs(cap.position_m.y - 1.025) < .0002, `cap follows the interior cut plane: ${cap.position_m.y}`);
  assert.ok(cap.normal.y > .99);
  const second = penTool.begin({ scene: cut, ray: start, values: values(1, 1) })!.update(start)!;
  assert.ok(second.patches[0]!.minimum[1] < carve.patches[0]!.minimum[1], "another stroke starts on the cut face, not the original mesh");
});

for (const asset of ["garden-pavilion", "lane-bungalow", "hill-saltbox"]) {
  test(`the ${asset} roof retains its uncut faces outside the fluid domain through a pen stroke and reload`, () => {
    const header = meshAssetHeader(asset);
    const url = new URL(`../public/assets/pool-neighborhood/${asset}.fvx.gz`, import.meta.url);
    const volume = decodeMeshVolume(gunzipSync(readFileSync(url)), true);
    registerMeshAssetDistanceField(asset, { header: volume.header, bricks: new Map([...volume.bricks].map(
      ([key, { origin, distance }]) => [key, { origin, distance }])) });
    const center = header.origin.map((v, i) => v + header.dimensions[i]! * header.cellSize / 2);
    const base = createEmptyScene({ extents_m: { x: 16, y: 8, z: 12 }, finestCellSize_m: .125 });
    base.solidVoxels = [];
    base.scenery = { ...base.scenery!, nodes: [base.scenery!.nodes[0]!, { kind: "field-program", id: "offsite/roof",
      place: { units: "metres", position: { x: -15 + center[0]!, y: 2 + center[1]!, z: center[2]! } },
      program: { ops: [], result: 0, sampledVolume: { asset } }, material: { colorLinear: [1, 1, 1] } }] };
    const down = (x: number): EditorRay => ({ origin: { x, y: 12, z: -1 }, direction: { x: 0, y: -1, z: 0 } });
    const ray = down(-15), untouched = down(-13);
    const before = scenerySurfaceAt(base, ray)!, neighbor = scenerySurfaceAt(base, untouched)!;
    assert.equal(before.nodeId, "offsite/roof");
    assert.equal(neighbor.nodeId, "offsite/roof");
    const stroke = penTool.begin({ scene: base, ray, values: values(4, 1) })!.update(ray)!;
    const edited = sceneWithSolidStroke(base, stroke.patches);
    assert.ok(stroke.patches.every(patch => patch.maximumExclusive[0] < 0 && patch.affectsScenery));
    for (const saved of [edited, parseScene(JSON.stringify(edited))]) {
      assert.ok(scenerySurfaceAt(saved, ray)!.position_m.y < before.position_m.y - .02);
      assert.deepEqual(scenerySurfaceAt(saved, untouched), neighbor);
      assert.deepEqual(saved.scenery, base.scenery);
    }
    assert.deepEqual(scenerySurfaceAt(base, ray), before);
  });
}

test("the distant farmland can be picked, cut, and reloaded at its authored world scale", () => {
  const asset = "valley-farmland";
  const volume = decodeMeshVolume(gunzipSync(readFileSync(new URL("../public/assets/pool-neighborhood/valley-farmland.fvx.gz", import.meta.url))), true);
  registerMeshAssetDistanceField(asset, {header:volume.header,bricks:new Map([...volume.bricks].map(
    ([key,{origin,distance}])=>[key,{origin,distance}]))});
  const scene = createBackyardPoolPartyScene(POOL_PARTY_INTERACTIVE_CELL_M);
  scene.scenery = {...scene.scenery!,nodes:scene.scenery!.nodes.filter(node=>node.id==="grounds/valley" || node.kind==="room-shell")};
  for (const boundary of [32, 47]) {
    const heights = [-.4, 0, .4].map(offset => {
      const hit = scenerySurfaceAt(scene, { origin: { x: boundary + offset, y: 35, z: 7 }, direction: { x: 0, y: -1, z: 0 } });
      assert.equal(hit?.nodeId, "grounds/valley");
      return hit!.position_m.y;
    });
    assert.ok(Math.max(...heights) - Math.min(...heights) < .9, "the lawn and field join has no exposed ledge");
  }
  const ray = (x:number):EditorRay => ({origin:{x,y:35,z:-58},direction:{x:0,y:-1,z:0}});
  const near=ray(-13),far=ray(-16);
  const original=scenerySurfaceAt(scene,near)!,neighbor=scenerySurfaceAt(scene,far)!;
  assert.equal(original.nodeId,"grounds/valley");
  const stroke=penTool.begin({scene,ray:near,values:values(4,1)})!.update(near)!;
  const edited=sceneWithSolidStroke(scene,stroke.patches);
  for(const doc of [edited,parseScene(JSON.stringify(edited))]) {
    const cut=scenerySurfaceAt(doc,near)!;
    assert.ok(cut.position_m.y < original.position_m.y-.02,JSON.stringify({before:original,cut,patch:stroke.patches[0]}));
    assert.deepEqual(scenerySurfaceAt(doc,far),neighbor);
    assert.deepEqual(doc.scenery,scene.scenery);
  }
  assert.deepEqual(scenerySurfaceAt(scene,near),original);
});

test("cutting the authored patio opens its physical slab and retains the adjacent paver", () => {
  loadPaverField();
  const h = POOL_PARTY_INTERACTIVE_CELL_M, base = createBackyardPoolPartyScene(h);
  const down = (x: number): EditorRay => ({ origin: { x, y: 4, z: 3.5 }, direction: { x: 0, y: -1, z: 0 } });
  const ray = down(5.5), adjacent = down(6.65);
  const original = scenerySurfaceAt(base, ray)!, neighbor = scenerySurfaceAt(base, adjacent)!;
  assert.equal(original.nodeId, "patio/5/3");
  const sample = (scene: SceneDescription, x: number) => sampleSolidWorld(solidWorldForScene(scene),
    [Math.floor((x + 8) / h), Math.floor((2 - .8 * h) / h), Math.floor(9.5 / h)]).solidFraction;
  assert.equal(sample(base, 5.5), 1);
  const stroke = penTool.begin({ scene: base, ray, values: values(6, 1) })!.update(ray)!;
  const cut = sceneWithSolidStroke(base, stroke.patches);
  for (const doc of [cut, parseScene(JSON.stringify(cut))]) {
    assert.equal(sample(doc, 5.5), 0);
    assert.ok(scenerySurfaceAt(doc, ray)!.position_m.y < 2 - h);
    assert.equal(sample(doc, 6.65), 1);
    assert.deepEqual(scenerySurfaceAt(doc, adjacent), neighbor);
    assert.deepEqual(doc.scenery, base.scenery);
  }
  assert.deepEqual(scenerySurfaceAt(base, ray), original);
  assert.equal(sample(base, 5.5), 1);
});
