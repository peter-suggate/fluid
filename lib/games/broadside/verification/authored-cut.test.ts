/**
 * An authored cut on a galleon (lane B, on lane N's entity body cuts, 5326e96e6). The editor's square-nib clear on a
 * hull is a body-local box held on the ship's entity (EntityRecord.cuts), through the same cut path the shots take:
 * - picking meets the hull, and the stroke cuts that ship alone, locally: outside the cut the hull keeps its surface;
 * - save and load round-trip the cut; the document before the stroke is the intact ship (undo);
 * - a round starts from the authored hull: shots add live cuts to it, and a rebuild from the same document (the
 *   round's revert) has the authored cut alone again;
 * - a hull that holds BODY_CUT_CAPACITY cuts takes the hit and reports it `full`, opening nothing more.
 */
import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { interactionCatalog } from "../../../interaction/installed";
import { interactionScene } from "../../../interaction/adapters/scene";
import { parseScene, serializeScene, type SceneDescription, type Vec3 } from "../../../core/model";
import { decodeMeshVolume } from "../../../core/imported-assets/mesh-volume";
import { registerSampledBodyGeometry, SampledBodyGeometry, sampledBodyGeometry } from "../../../core/sampled-body";
import { sceneCellSizes_m } from "../../../core/scene-lattice";
import { sceneWithSolidStroke, type SolidWorldVoxelPatch } from "../../../core/solid-world";
import { visibleToolSurface } from "../../../core/voxel-editor/surface";
import { BODY_CUT_CAPACITY } from "../../../core/solid-cuts";
import { ARENA, broadside, createBroadsideScene, GALLEON, galleonHeading, galleonRestY, helmRuntime } from "..";

let geometry: SampledBodyGeometry | undefined;
const galleon = () => geometry ??= registerSampledBodyGeometry(new SampledBodyGeometry(GALLEON.spec,
  decodeMeshVolume(gunzipSync(readFileSync(new URL("../../../../public/assets/galleons/sailing-galleon.fvx.gz", import.meta.url))), false)));

const entityOf = (scene: SceneDescription, id: string) => scene.interaction!.entities.find(e => e.id === id)!;
const bodyOf = (scene: SceneDescription, id: string) => interactionScene(scene).rigidBodies.find(b => b.id === `interactive:${id}`)!;
/** The ships abeam 4.4 m apart across the cove's middle (the sailing lanes, as the cannon test). */
function abeam(): SceneDescription {
  galleon();
  const scene = createBroadsideScene(), y = galleonRestY();
  const lane: Record<string, { z: number; heading: number }> = { jackdaw: { z: -2.2, heading: 0 }, kestrel: { z: 2.2, heading: Math.PI } };
  return { ...scene, interaction: { ...scene.interaction!, entities: scene.interaction!.entities.map(e => lane[e.id]
    ? { ...e, transform: { position_m: { x: 0, y, z: lane[e.id]!.z }, orientation: galleonHeading(lane[e.id]!.heading) } } : e) } };
}
/** A ray from Jackdaw's side of the cove onto Kestrel's topsides, 0.15 m over the sea. */
const topsidesRay = () => ({ origin: { x: 0, y: ARENA.waterline_m + 0.15, z: 0.7 }, direction: { x: 0, y: 0, z: 1 } });
/** The pen's lattice box: `size` cells about a point. */
function cellsAbout(scene: SceneDescription, p: Vec3, size: number): [[number, number, number], [number, number, number]] {
  const cell = sceneCellSizes_m(scene), origin = [-scene.container.width_m / 2, 0, -scene.container.depth_m / 2];
  const min = (["x", "y", "z"] as const).map((a, i) => Math.round((p[a] - origin[i]!) / cell[i]! - size / 2)) as [number, number, number];
  return [min, [min[0] + size, min[1] + size, min[2] + size]];
}
async function roundWorld(scene: SceneDescription) {
  const { Box3DWorld } = await import("../../../interaction/adapters/box3d/world");
  const run = { ...scene, systems: { ...scene.systems, fluid: false } };
  const plan = interactionCatalog.planDocument(run.interaction!, interactionCatalog.hostCapabilities);
  const ships = plan.document.entities.filter(e => e.kind === "broadside.ship").map(entity => ({ entity, recipe: helmRuntime.body!(entity) }));
  return Box3DWorld.create(run, ships, 1);
}
type RoundWorld = Awaited<ReturnType<typeof roundWorld>>;
/** Jackdaw's broadside at Kestrel, with the schema's guns. */
function fire(world: RoundWorld, scene: SceneDescription) {
  const config = entityOf(scene, "jackdaw").behaviors.find(b => b.type === "broadside.cannon")!.config as Record<string, number>;
  const j = world.bodies.get("jackdaw")!, k = world.bodies.get("kestrel")!;
  const pose = { position_m: j.native.getPosition(), orientation: j.native.getRotation() };
  return broadside(pose, { x: 0, y: 0, z: 0 }, k.native.getPosition(), config.muzzle_m_s!, config.elevation_deg!)
    .map(gun => world.shoot({ command: "shot", ...gun, radius_m: config.shotRadius_m!, flight_s: 3, surface_y_m: ARENA.waterline_m, exclude: "jackdaw" }));
}

test("authored cut: the pen cuts Kestrel's topsides locally, and the cut survives save, load and undo", () => {
  const base = abeam(), ray = topsidesRay(), hit = visibleToolSurface(base, ray)!;
  assert.equal(hit?.entityId, "kestrel", JSON.stringify(hit));
  const [minimum, maximumExclusive] = cellsAbout(base, hit.point, 2);
  const stroke: SolidWorldVoxelPatch = { operation: "clear", minimum, maximumExclusive, affectsScenery: true };
  const edited = sceneWithSolidStroke(base, [stroke]);
  const cuts = entityOf(edited, "kestrel").cuts!;
  assert.equal(cuts.length, 1);
  assert.equal(entityOf(edited, "jackdaw").cuts, undefined, "Jackdaw keeps her hull");
  assert.equal(entityOf(base, "kestrel").cuts, undefined, "the document before the stroke is the intact ship");
  assert.deepEqual(bodyOf(edited, "jackdaw"), bodyOf(base, "jackdaw"), "Jackdaw's body is untouched");
  // The body the fluid, the raster, Box3D and the sails read holds the cut, in its own frame, where the hull was.
  const body = bodyOf(edited, "kestrel"), g = sampledBodyGeometry(GALLEON.spec), cut = body.cuts!.at(-1)!;
  assert.equal(body.cuts!.length, 1);
  assert.ok(g.surfaceDistance(cut.center_m) < 0.1 && g.surfaceDistance(cut.center_m, body.cuts) > 0, "the topsides opened where they were");
  // Picking sees the opening: the same ray passes the near side.
  const after = visibleToolSurface(edited, ray)!;
  assert.ok(after.distance_m > hit.distance_m + 0.02, `the ray passes the cut (${after.distance_m} vs ${hit.distance_m})`);
  // Outside the cut, every probe keeps its side of the hull's surface.
  const near = (p: Vec3) => (["x", "y", "z"] as const).every(a => Math.abs(p[a] - cut.center_m[a]) <= cut.halfExtents_m[a] * 1.8 + 1e-9);
  const { min, max } = g.bounds;
  let checked = 0;
  for (let i = 0; i < 3000; i++) {
    const p = { x: min.x + (max.x - min.x) * ((i * 0.618034) % 1), y: min.y + (max.y - min.y) * ((i * 0.414214) % 1), z: min.z + (max.z - min.z) * ((i * 0.732051) % 1) };
    if (near(p)) continue;
    assert.equal(g.surfaceDistance(p, body.cuts) < 0, g.surfaceDistance(p) < 0, `side changed outside the cut at ${JSON.stringify(p)}`);
    checked++;
  }
  assert.ok(checked > 2900, `${checked} points checked`);
  // Save and load.
  const loaded = parseScene(serializeScene(edited));
  assert.deepEqual(entityOf(loaded, "kestrel").cuts, cuts);
  assert.deepEqual(bodyOf(loaded, "kestrel").cuts, body.cuts);
  // Undo: the document before the stroke draws the intact topsides.
  assert.equal(bodyOf(base, "kestrel").cuts!.length, 0);
  assert.equal(visibleToolSurface(base, ray)!.distance_m, hit.distance_m);
});

test("authored cut: a round starts from it, shots add live cuts, and the revert has the authored cut alone again", async () => {
  const base = abeam(), hit = visibleToolSurface(base, topsidesRay())!;
  const edited = sceneWithSolidStroke(base, [{ operation: "clear", ...(([minimum, maximumExclusive]) => ({ minimum, maximumExclusive }))(cellsAbout(base, hit.point, 2)), affectsScenery: true }]);
  const authored = bodyOf(edited, "kestrel").cuts!;
  const world = await roundWorld(edited);
  try {
    const kestrel = world.bodies.get("kestrel")!;
    assert.deepEqual(kestrel.description.cuts, authored, "the round starts from the authored hull");
    const hits = fire(world, edited);
    assert.ok(hits.every(h => h.hull === "kestrel" && !h.full), JSON.stringify(hits));
    assert.equal(kestrel.description.cuts!.length, authored.length + 3, "each shot adds a cut");
    assert.deepEqual(kestrel.description.cuts!.slice(0, authored.length), authored, "the authored cut is kept");
  } finally { world.destroy(); }
  assert.deepEqual(entityOf(edited, "kestrel").cuts!.length, 1, "shots never reach the document");
  const reverted = await roundWorld(edited);
  try { assert.deepEqual(reverted.bodies.get("kestrel")!.description.cuts, authored, "the revert has the authored cut alone"); }
  finally { reverted.destroy(); }
});

test("authored cuts: a hull one short of capacity takes one shot's cut; the rest strike it and report it full", async () => {
  const base = abeam();
  const filler = { kind: "box" as const, center_m: { x: 0, y: -0.3, z: 0 }, halfExtents_m: { x: 0.001, y: 0.001, z: 0.001 }, orientation: { w: 1, x: 0, y: 0, z: 0 } };
  const holding = (n: number): SceneDescription => ({ ...base, interaction: { ...base.interaction!, entities: base.interaction!.entities.map(e => e.id === "kestrel" ? { ...e, cuts: Array(n).fill(filler) } : e) } });
  assert.throws(() => bodyOf(holding(BODY_CUT_CAPACITY + 1), "kestrel"), /exceed/);
  const scene = holding(BODY_CUT_CAPACITY - 1), world = await roundWorld(scene);
  try {
    const hits = fire(world, scene);
    assert.ok(hits.every(h => h.hull === "kestrel"), JSON.stringify(hits));
    assert.deepEqual(hits.map(h => h.full === true), [false, true, true], "the first shot opens the last cut; the rest report the hull full");
    assert.equal(world.bodies.get("kestrel")!.description.cuts!.length, BODY_CUT_CAPACITY);
  } finally { world.destroy(); }
});
