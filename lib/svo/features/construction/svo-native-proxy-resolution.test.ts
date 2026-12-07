import assert from "node:assert/strict";
import test from "node:test";
import { svoNativeProxyResolution, type SvoNativeProxySource } from "./svo-native-proxy-resolution";

// A 2.5 cm finest voxel in 8-voxel bricks: level 6 is the finest, level 5 a
// 5 cm voxel, level 4 a 10 cm voxel.
const edges = [12.8, 6.4, 3.2, 1.6, .8, .4, .2].map(edge => [edge, edge, edge]);
const origin = [0, 0, 0];
const at = (x: number, y = 0, z = 0) => ({ x, y, z });
const box = (minimum: readonly number[], maximum: readonly number[]) => ({ minimum: [...minimum], maximum: [...maximum] }) as {
  minimum: [number, number, number]; maximum: [number, number, number] };
// A backdrop ridge baked at 286 mm, as the game surrounds are: it resolves a 71.5 mm voxel.
const ridge: SvoNativeProxySource = { ...box([-20, -3, -20], [20, 6, 20]), cellSize_m: .286 };
const rule = (natives: readonly SvoNativeProxySource[], blockers: readonly ReturnType<typeof box>[] = []) =>
  svoNativeProxyResolution({ natives, blockers, worldOrigin_m: origin, nodeEdge_m: edges, brickSize: 8, maximumDepth: 6 });

test("a coarse native volume stops at the finest voxel that still samples its cell four times", () => {
  const resolved = rule([ridge])!;
  assert.equal(resolved(5, at(0)), true, "5 cm voxels resolve a 286 mm volume");
  assert.equal(resolved(4, at(0)), false, "10 cm voxels do not");
  assert.equal(resolved(6, at(0)), false, "the finest level is never asked to stop");
});

test("coarsening stays within two levels of the finest whatever the asset's cell", () => {
  const mountain = { ...ridge, cellSize_m: 1.25 };
  assert.equal(rule([mountain])!(4, at(0)), true);
  assert.equal(rule([mountain])!(3, at(0)), false, "the dual grid's 4:1 transition bound");
});

test("anything other than a native surface in the node or its apron keeps the finest lattice", () => {
  // Node (0,0,0) at level 5 spans [0, 0.4] m; its two-fit-cell apron reaches 0.1 m beyond.
  assert.equal(rule([ridge], [box([.45, 0, 0], [.6, .1, .1])])!(5, at(0)), false, "a voxel surface inside the apron");
  assert.equal(rule([ridge], [box([.55, 0, 0], [.6, .1, .1])])!(5, at(0)), true, "a voxel surface beyond the apron");
  assert.equal(rule([ridge], [box([-1e9, -1e9, -1e9], [1e9, 1e9, 1e9])])!(5, at(0)), false, "an unbounded ground");
  const prop: SvoNativeProxySource = { ...box([.3, 0, 0], [.6, .3, .3]), cellSize_m: .02 };
  assert.equal(rule([ridge, prop])!(5, at(0)), false, "a fine native asset needs its finest proxy");
  assert.equal(rule([ridge, { ...prop, intersectsSupport: () => false }])!(5, at(0)), true,
    "a fine asset whose stored bricks never reach the node does not");
});

test("nodes no native reaches are left to whatever claimed them", () => {
  const resolved = rule([{ ...ridge, intersectsSupport: (minimum) => minimum[0]! < 1 }])!;
  assert.equal(resolved(5, at(0)), true);
  assert.equal(resolved(5, at(10)), false, "outside the asset's stored bricks");
  assert.equal(resolved(5, at(200)), false, "outside its bounds");
});

test("a scene whose native assets are all finer than one coarser level declines the rule", () => {
  assert.equal(rule([{ ...ridge, cellSize_m: .15 }]), undefined, "5 cm voxels undersample a 150 mm cell");
  assert.equal(rule([]), undefined);
});
