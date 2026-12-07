/**
 * Cuts open Box3D's collision proxy too (lane N, 2026-12-08, the coordinator's ruling under AGENTS.md: the same edit
 * opens both surfaces, with no duplicate collision mesh left in the opening). Probe scenes: an empty box world holding
 * the race basket (kinematic) and rubber ducks (dynamic), the Duck Net bodies as the game builds them:
 * - a duck thrown at an opened basket wall passes into the bowl, while one thrown at an uncut wall bounces off, as
 *   does one thrown at the same wall before the cut;
 * - no collision piece lies inside the opening, and a Box3D ray through it reaches the far wall;
 * - a cut duck's Box3D mass, centre of mass and inertia are its cut geometry's at its density, and the mass drops by the
 *   cut-out solid's volume times the density;
 * - a live shot opens the proxy and takes the mass in step; save and load rebuild the same proxy and mass from the
 *   document, and undo (the document before the cut) the intact ones;
 * - a live setting change keeps the shots' cuts, and a change to the document's cuts outside a rebuild fails.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { createEmptyScene } from "../../../core/empty-scene";
import { parseScene, serializeScene, type Quaternion, type SceneDescription, type Vec3 } from "../../../core/model";
import { quaternionRotate } from "../../../core/rigid-body";
import { sampledBodyGeometry } from "../../../core/sampled-body";
import type { SolidBoxCut } from "../../../core/solid-cuts";
import { Box3DWorld } from "../../../interaction/adapters/box3d/world";
import { convexPiece, cutPlanes } from "../../../interaction/adapters/box3d/cut-proxy";
import type { EntityRecord } from "../../../interaction/contracts";
import { basketRuntime, duckMass, duckRuntime, RUBBER_DUCK } from "../duck";
import { createDuckNetScene } from "../scene";
import { loadDuckNetModels } from "./models";

loadDuckNetModels();
const identity: Quaternion = { w: 1, x: 0, y: 0, z: 0 };
const built = createDuckNetScene(1);
const entityOf = (id: string) => structuredClone(built.interaction!.entities.find(e => e.id === id)!);
const basketAt: Vec3 = { x: 0, y: 2, z: 0 };
/** The basket's -z wall, opened through its full thickness from above the bowl's curving floor through the rim, about
 * the height a thrown duck (~9 cm tall) crosses it at. */
const OPENING: SolidBoxCut = { center_m: { x: 0, y: 0.08, z: -0.21 }, halfExtents_m: { x: 0.09, y: 0.08, z: 0.09 }, orientation: identity };
const probe = (): SceneDescription => { const s = createEmptyScene({ extents_m: { x: 4, y: 4, z: 4 }, finestCellSize_m: 0.25 }); s.scenery = undefined; return s; };
/** As the document holds them (EntityRecord.cuts). */
const tagged = (cuts: readonly SolidBoxCut[]) => cuts.map(c => ({ kind: "box" as const, ...structuredClone(c) }));
const placed = (entity: EntityRecord, position_m: Vec3, cuts?: SolidBoxCut[]): EntityRecord =>
  ({ ...entity, transform: { position_m, orientation: identity }, ...(cuts ? { cuts: tagged(cuts) } : {}) });
const basket = (cuts?: SolidBoxCut[]) => { const e = placed(entityOf("basket"), basketAt, cuts); return { entity: e, recipe: basketRuntime.body!(e) }; };
const duck = (id: string, position_m: Vec3, cuts?: SolidBoxCut[]) => { const e = { ...placed(entityOf("duck-1"), position_m, cuts), id }; return { entity: e, recipe: duckRuntime.body!(e) }; };

/** Throws each duck along z at 4 m/s, with the lift that holds it within the opening's height over the 0.1 s it is
 * stepped (the bowl's wall curves in below the opening's sill, past its inner face: drawn wall a falling duck would
 * rightly catch); the ducks' z relative to the basket. */
async function throwAt(cuts: SolidBoxCut[] | undefined, ducks: { id: string; z: number; vz: number }[]) {
  const world = await Box3DWorld.create(probe(), [basket(cuts), ...ducks.map(d => duck(d.id, { x: basketAt.x, y: basketAt.y + OPENING.center_m.y, z: basketAt.z + d.z }))], 1);
  try {
    for (const d of ducks) world.bodies.get(d.id)!.native.setLinearVelocity({ x: 0, y: 0.6, z: d.vz });
    for (let i = 0; i < 6; i++) world.step(1 / 60);
    return Object.fromEntries(ducks.map(d => { const b = world.bodies.get(d.id)!.native; return [d.id, { z: b.getPosition().z - basketAt.z, vz: b.getLinearVelocity().z }]; }));
  } finally { world.destroy(); }
}

test("a duck passes through an opened basket wall and bounces off an uncut one", async () => {
  // The basket's walls stand at |z| ~ 0.22 m in its frame; a duck is ~9 cm deep.
  const before = await throwAt(undefined, [{ id: "east", z: -0.45, vz: 4 }]);
  assert.ok(before.east!.z < -0.24 && before.east!.vz < 1, `the intact -z wall stops the duck: ${JSON.stringify(before)}`);
  const after = await throwAt([OPENING], [{ id: "east", z: -0.45, vz: 4 }, { id: "west", z: 0.45, vz: -4 }]);
  assert.ok(after.east!.z > -0.15 && after.east!.z < 0.15 && after.east!.vz > 3, `through the opening into the bowl: ${JSON.stringify(after.east)}`);
  assert.ok(after.west!.z > 0.24 && after.west!.vz > -1, `the uncut +z wall still stops the duck: ${JSON.stringify(after.west)}`);
});

test("no collision piece lies in the opening, and a ray through it reaches the far wall", async () => {
  const world = await Box3DWorld.create(probe(), [basket([OPENING])], 1), intact = await Box3DWorld.create(probe(), [basket()], 1);
  try {
    const proxy = world.bodies.get("basket")!.proxy!, cut = cutPlanes(OPENING);
    for (const { piece } of proxy.pieces) assert.equal(convexPiece([...piece.planes, ...cut]), undefined, `a piece overlaps the opening: ${JSON.stringify(piece.vertices)}`);
    assert.ok(proxy.pieces.length > intact.bodies.get("basket")!.proxy!.pieces.length, "the opened wall's boxes are split, not dropped");
    // Box3D's shapes are exactly the pieces (no stale box left behind).
    assert.equal(world.bodies.get("basket")!.native.getShapeCount(), proxy.pieces.length, "kinematic: no ballast shape");
    const from = { x: basketAt.x, y: basketAt.y + OPENING.center_m.y, z: basketAt.z - 0.6 }, along = { x: 0, y: 0, z: 1 };
    const opened = world.ray(from, along, 1.2), whole = intact.ray(from, along, 1.2);
    assert.ok(whole && whole.entityId === "basket" && whole.point.z - basketAt.z < -0.18, `the intact wall: ${JSON.stringify(whole)}`);
    assert.ok(opened && opened.entityId === "basket" && opened.point.z - basketAt.z > 0.12, `through the opening to the far wall: ${JSON.stringify(opened)}`);
  } finally { world.destroy(); intact.destroy(); }
});

/** The solid of a body geometry inside a cut, by sampling its surface distance (independent of the mass integral). */
function solidInCut(cut: SolidBoxCut, n = 40): number {
  const g = sampledBodyGeometry(RUBBER_DUCK), h = cut.halfExtents_m;
  let solid = 0;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) for (let k = 0; k < n; k++) {
    const u = { x: h.x * (2 * (i + 0.5) / n - 1), y: h.y * (2 * (j + 0.5) / n - 1), z: h.z * (2 * (k + 0.5) / n - 1) }, r = quaternionRotate(cut.orientation, u);
    if (g.surfaceDistance({ x: cut.center_m.x + r.x, y: cut.center_m.y + r.y, z: cut.center_m.z + r.z }) < 0) solid++;
  }
  return solid / n ** 3 * 8 * h.x * h.y * h.z;
}

test("a cut duck's Box3D mass, centre of mass and inertia follow its cut geometry", async () => {
  const bite: SolidBoxCut = { center_m: { x: 0.03, y: 0.005, z: 0 }, halfExtents_m: { x: 0.025, y: 0.02, z: 0.02 }, orientation: { w: Math.cos(0.2), x: 0, y: Math.sin(0.2), z: 0 } };
  const world = await Box3DWorld.create(probe(), [duck("whole", { x: -1, y: 2, z: 0 }), duck("bitten", { x: 1, y: 2, z: 0 }, [bite])], 1);
  try {
    const density = duckRuntime.body!(entityOf("duck-1")).density, g = sampledBodyGeometry(RUBBER_DUCK);
    for (const [id, cuts] of [["whole", []], ["bitten", [bite]]] as const) {
      const body = world.bodies.get(id)!, native = body.native, m = g.massProperties(density, cuts);
      assert.ok(Math.abs(native.getMass() - m.mass_kg) < 1e-6 * m.mass_kg, `${id} mass ${native.getMass()} vs ${m.mass_kg}`);
      const at = native.getPosition(), c = native.getWorldCenterOfMass();
      for (const k of ["x", "y", "z"] as const) assert.ok(Math.abs(c[k] - at[k] - m.centerOfMass_m[k]) < 1e-5, `${id} centre ${k}`);
      // Box3D's spin under an angular impulse is the geometry's: I_com w = L.
      const cc = m.centerOfMass_m, M = m.mass_kg, I = m.inertiaBody_kg_m2, P = m.products_kg_m2;
      const T = [[I.x, P.x, P.z], [P.x, I.y, P.y], [P.z, P.y, I.z]], cv = [cc.x, cc.y, cc.z], c2 = cv.reduce((s, x) => s + x * x, 0);
      for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) T[i]![j]! -= M * ((i === j ? c2 : 0) - cv[i]! * cv[j]!);
      native.setAngularVelocity({ x: 0, y: 0, z: 0 });
      native.applyAngularImpulse({ x: 2e-5, y: -1e-5, z: 3e-5 }, true);
      const w = native.getAngularVelocity(), L = [0, 1, 2].map(i => T[i]![0]! * w.x + T[i]![1]! * w.y + T[i]![2]! * w.z);
      const want = [2e-5, -1e-5, 3e-5];
      for (let i = 0; i < 3; i++) assert.ok(Math.abs(L[i]! - want[i]!) < 2e-3 * 3e-5, `${id} I w = L (${L} vs ${want})`);
    }
    const drop = world.bodies.get("whole")!.native.getMass() - world.bodies.get("bitten")!.native.getMass(), cutOut = density * solidInCut(bite);
    // The mass integral resolves both the model's surface and the cut's faces to the envelope grid's 3 mm cell: 3.2% on
    // this 4 cm bite, half of which lies outside the duck (sampling converges to 3.893e-5 m3, the integral gives 4.019e-5).
    assert.ok(cutOut > 0.05 * duckMass(entityOf("duck-1").config) && Math.abs(drop - cutOut) < 0.05 * cutOut, `mass drop ${drop} kg vs cut-out solid x density ${cutOut} kg`);
    // The ballast shape carries the mass and collides with nothing: the duck's shapes are its pieces and the ballast.
    const bitten = world.bodies.get("bitten")!;
    assert.equal(bitten.native.getShapeCount(), bitten.proxy!.pieces.length + 1);
  } finally { world.destroy(); }
});

test("a shot opens the proxy and takes the mass; save, load and undo rebuild them from the document", async () => {
  const scene = probe(), start = duck("duck-1", { x: 0, y: 2, z: 0 });
  const world = await Box3DWorld.create(scene, [start], 1);
  try {
    const target = world.bodies.get("duck-1")!, intactMass = target.native.getMass(), intactPieces = target.proxy!.pieces.length;
    const hit = world.shoot({ command: "shot", origin_m: { x: -0.5, y: 2.01, z: 0 }, velocity_m_s: { x: 20, y: 0, z: 0 }, radius_m: 0.02, flight_s: 0.2 });
    assert.equal(hit.entityId, "duck-1", JSON.stringify(hit));
    const shot = target.description.cuts!;
    assert.equal(shot.length, 1);
    const g = sampledBodyGeometry(RUBBER_DUCK), m = g.massProperties(target.description.density_kg_m3, shot);
    assert.ok(Math.abs(target.native.getMass() - m.mass_kg) < 1e-6 * m.mass_kg && m.mass_kg < intactMass, `the shot takes mass: ${target.native.getMass()} vs ${m.mass_kg} (intact ${intactMass})`);
    for (const { piece } of target.proxy!.pieces) assert.equal(convexPiece([...piece.planes, ...cutPlanes(shot[0]!)]), undefined, "no piece in the shot's hole");
    assert.equal(target.native.getShapeCount(), target.proxy!.pieces.length + 1, "the replaced pieces' shapes are gone");
    // A live setting (no rebuild) keeps the shot's cut; the document's own cuts change only through a rebuild.
    world.configure(start.entity, start.recipe, false);
    assert.deepEqual(world.bodies.get("duck-1")!.description.cuts, shot);
    assert.throws(() => world.configure({ ...start.entity, cuts: tagged([OPENING]) }, start.recipe, false), /duck-1's body cuts requires a rebuild/);
    // Save the shot into the document (the editor's explicit save), load it, and rebuild: the same proxy and mass.
    const saved = { ...built, interaction: { ...built.interaction!, entities: built.interaction!.entities.map(e => e.id === "duck-1" ? { ...e, cuts: tagged(shot) } : e) } };
    const loaded = parseScene(JSON.parse(JSON.stringify(serializeScene(saved)))).interaction!.entities.find(e => e.id === "duck-1")!;
    assert.deepEqual(loaded.cuts, tagged(shot));
    const again = await Box3DWorld.create(scene, [{ entity: loaded, recipe: duckRuntime.body!(loaded) }], 2);
    try {
      const body = again.bodies.get("duck-1")!;
      assert.ok(Math.abs(body.native.getMass() - target.native.getMass()) < 1e-9, "loaded mass");
      assert.equal(body.proxy!.pieces.length, target.proxy!.pieces.length, "loaded pieces");
      assert.ok(body.proxy!.pieces.every((p, i) => Math.abs(p.piece.volume_m3 - target.proxy!.pieces[i]!.piece.volume_m3) < 1e-15), "loaded piece volumes");
    } finally { again.destroy(); }
    // Undo: the document before the cut rebuilds the intact proxy and mass (Restart's rebuild does the same).
    world.configure(start.entity, start.recipe, true);
    const restored = world.bodies.get("duck-1")!;
    assert.equal(restored.description.cuts?.length ?? 0, 0);
    assert.equal(restored.proxy!.pieces.length, intactPieces);
    assert.ok(Math.abs(restored.native.getMass() - intactMass) < 1e-9, `restored mass ${restored.native.getMass()} vs ${intactMass}`);
  } finally { world.destroy(); }
});
