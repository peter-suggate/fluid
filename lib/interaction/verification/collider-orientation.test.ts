/**
 * A recipe collider may be turned in its body's frame (BodyRecipe.colliders[].orientation, a unit quaternion): Box3D
 * builds it as the hull of its turned corners, and the fluid sees a box posed root ⊗ part. An unturned collider is
 * exactly the old axis-aligned box, and a malformed turn fails.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { createEmptyScene } from "../../core/empty-scene";
import type { Quaternion, Vec3 } from "../../core/model";
import { initializeRigidBody, quaternionMultiply, quaternionRotate } from "../../core/rigid-body";
import { Box3DWorld } from "../adapters/box3d/world";
import type { EntityRecord } from "../contracts";
import { fluidBodyParts, shapeDescription, type BodyRecipe } from "../runtime/physics";
import { wheelRecipe } from "../../games/canal-digger/wheel";

const turn = (axis: Vec3, angle: number): Quaternion => {
  const s = Math.sin(angle / 2);
  return { x: axis.x * s, y: axis.y * s, z: axis.z * s, w: Math.cos(angle / 2) };
};
const entity = (orientation: Quaternion = { x: 0, y: 0, z: 0, w: 1 }): EntityRecord => ({
  id: "slab", kind: "test.slab", name: "Slab", version: 1, config: {}, behaviors: [],
  transform: { position_m: { x: 0, y: 3, z: 0 }, orientation },
});
const slab = { x: 0.44, y: 0.05, z: 0.3 }, density = 450, offset = { x: 0.1, y: -0.05, z: 0.02 };
const recipe = (orientation?: Quaternion): BodyRecipe => ({ shape: { shape: "box", dimensions_m: slab }, motion: "dynamic", density,
  friction: 0.5, colliders: [{ id: "paddle", offset_m: offset, dimensions_m: slab, ...(orientation ? { orientation } : {}) }] });
const scene = () => { const s = createEmptyScene({ extents_m: { x: 8, y: 6, z: 8 }, finestCellSize_m: 0.25 }); s.scenery = undefined; return s; };
const close = (actual: number, expected: number, tolerance = 1e-5, what = "") => assert.ok(Math.abs(actual - expected) <= tolerance, `${what} ${actual} != ${expected}`);

/** The angular velocity an angular impulse L gives a solid box of `size`, turned by q, about its centre: q I q^-1 w = L. */
function analyticSpin(size: Vec3, q: Quaternion, impulse: Vec3): Vec3 {
  const m = density * size.x * size.y * size.z;
  const I = { x: m * (size.y ** 2 + size.z ** 2) / 12, y: m * (size.x ** 2 + size.z ** 2) / 12, z: m * (size.x ** 2 + size.y ** 2) / 12 };
  const inverse = { x: -q.x, y: -q.y, z: -q.z, w: q.w }, local = quaternionRotate(inverse, impulse);
  return quaternionRotate(q, { x: local.x / I.x, y: local.y / I.y, z: local.z / I.z });
}

test("a turned collider's Box3D mass, centre and inertia are the analytic slab's", async () => {
  const q = turn({ x: 0, y: 0, z: 1 }, Math.PI / 6), world = await Box3DWorld.create(scene(), [{ entity: entity(), recipe: recipe(q) }], 7);
  try {
    const native = world.bodies.get("slab")!.native;
    close(native.getMass(), density * slab.x * slab.y * slab.z, 1e-6, "mass");
    const centre = native.getWorldCenterOfMass();
    close(centre.x, offset.x, 1e-6, "cx"); close(centre.y, 3 + offset.y, 1e-6, "cy"); close(centre.z, offset.z, 1e-6, "cz");
    const impulse = { x: 0.01, y: 0.004, z: 0.002 };
    native.applyAngularImpulse(impulse, true);
    const spin = native.getAngularVelocity(), expected = analyticSpin(slab, q, impulse);
    for (const k of ["x", "y", "z"] as const) close(spin[k], expected[k], 1e-3 * Math.hypot(expected.x, expected.y, expected.z), `w.${k}`);
  } finally { world.destroy(); }
});

test("the fluid sees a turned collider posed root ⊗ part, at the turned offset", () => {
  const q = turn({ x: 0, y: 0, z: 1 }, Math.PI / 4), rootTurn = turn({ x: 1, y: 0, z: 0 }, 0.7);
  const r = recipe(q), root = initializeRigidBody(shapeDescription(entity(rootTurn), r));
  root.angularVelocity_rad_s = { x: 0, y: 0, z: 2 };
  const [part] = fluidBodyParts(root, r);
  const want = quaternionMultiply(rootTurn, q), arm = quaternionRotate(rootTurn, offset);
  for (const k of ["x", "y", "z", "w"] as const) { close(part!.orientation[k], want[k], 1e-12, `q.${k}`); close(part!.description.orientation[k], want[k], 1e-12, `authored q.${k}`); }
  close(part!.position_m.x, arm.x, 1e-12); close(part!.position_m.y, 3 + arm.y, 1e-12); close(part!.position_m.z, arm.z, 1e-12);
  close(part!.linearVelocity_m_s.x, -2 * arm.y, 1e-12, "v = w x r"); close(part!.linearVelocity_m_s.y, 2 * arm.x, 1e-12, "v = w x r");
  assert.deepEqual(part!.description.dimensions_m, slab);
});

test("an unturned collider is exactly the old axis-aligned box; a four-arm wheel is the old crossed pair", async () => {
  const r = recipe(), root = initializeRigidBody(shapeDescription(entity(), r));
  const [part] = fluidBodyParts(root, r);
  assert.deepEqual(part!.orientation, root.orientation);
  assert.ok(!("orientation" in r.colliders![0]!));
  const wheel = wheelRecipe({ axis: "z", radius: 0.22, arms: 4, width: 0.3, paddle: 0.05, density: 450, friction_N_m: 0.02 });
  assert.deepEqual(wheel.colliders, [
    { id: "paddles-a", offset_m: { x: 0, y: 0, z: 0 }, dimensions_m: { x: 0.44, y: 0.05, z: 0.3 } },
    { id: "paddles-b", offset_m: { x: 0, y: 0, z: 0 }, dimensions_m: { x: 0.05, y: 0.44, z: 0.3 } },
  ]);
  const eight = wheelRecipe({ axis: "z", radius: 0.22, arms: 8, width: 0.3, paddle: 0.05, density: 450, friction_N_m: 0.02 });
  assert.equal(eight.colliders!.length, 4);
  const world = await Box3DWorld.create(scene(), [{ entity: entity(), recipe: r }], 7);
  try { close(world.bodies.get("slab")!.native.getMass(), density * slab.x * slab.y * slab.z, 1e-6); } finally { world.destroy(); }
});

test("a malformed collider turn fails explicitly", async () => {
  for (const bad of [{ x: 0, y: 0, z: 0, w: 2 }, { x: Number.NaN, y: 0, z: 0, w: 1 }, { x: 0, y: 0, z: 0, w: 0 }]) {
    assert.throws(() => shapeDescription(entity(), recipe(bad)), /finite unit quaternion/);
    await assert.rejects(Box3DWorld.create(scene(), [{ entity: entity(), recipe: recipe(bad) }], 7), /finite unit quaternion/);
  }
  assert.throws(() => wheelRecipe({ axis: "z", radius: 0.22, arms: 5, width: 0.3, paddle: 0.05, density: 450, friction_N_m: 0.02 }), /even whole number/);
});
