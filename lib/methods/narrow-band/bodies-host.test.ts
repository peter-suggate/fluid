/** RING.BODY_FIXED's host key (bodies-host.ts brickFixedBodyKey): which bodies keep last step's brick stamp. */
import assert from "node:assert/strict";
import test from "node:test";
import { brickFixedBodyKey } from "./bodies-host";
import { initializeRigidBody, type RigidBodyState } from "../../core/rigid-body";
import type { RigidBodyDescription } from "../../core/model";

const description = (extra: Partial<RigidBodyDescription> = {}): RigidBodyDescription => ({
  id: "b", shape: "box", dimensions_m: { x: 0.1, y: 0.1, z: 0.1 }, density_kg_m3: 500,
  position_m: { x: 0, y: 0.5, z: 0 }, orientation: { w: 1, x: 0, y: 0, z: 0 },
  linearVelocity_m_s: { x: 0, y: 0, z: 0 }, angularVelocity_rad_s: { x: 0, y: 0, z: 0 },
  restitution: 0.1, friction: 0.6, motion: "dynamic", ...extra,
} as RigidBodyDescription);
const state = (extra: Partial<RigidBodyDescription> = {}, kinematic = false): RigidBodyState => {
  const s = initializeRigidBody(description(extra)); if (kinematic) s.kinematic = true; return s;
};

test("brickFixedBodyKey: static scenery and an interactive world's kinematic body at rest are keyed by pose and velocity", () => {
  assert.ok(brickFixedBodyKey(state({ motion: "static" }), false));
  assert.ok(brickFixedBodyKey(state({ motion: "static" }), true));
  const basket = state({}, true);
  assert.equal(brickFixedBodyKey(basket, true), brickFixedBodyKey(state({}, true), true), "the same pose keys the same");
  const moved = state({}, true); moved.position_m = { ...moved.position_m, y: moved.position_m.y + 1e-7 };
  assert.notEqual(brickFixedBodyKey(moved, true), brickFixedBodyKey(basket, true), "any pose change is a new key");
  const spun = state({}, true); spun.angularVelocity_rad_s = { x: 0, y: 1e-9, z: 0 };
  assert.notEqual(brickFixedBodyKey(spun, true), brickFixedBodyKey(basket, true), "any velocity change is a new key");
});

test("brickFixedBodyKey: dynamic, held, plugin-posed and non-interactive kinematic bodies are never kept", () => {
  assert.equal(brickFixedBodyKey(state(), true), undefined, "a dynamic body");
  assert.equal(brickFixedBodyKey(state({}, true), false), undefined, "kinematic outside an interactive scene: the GPU integrates it");
  const held = state({ motion: "static" }); held.held = true;
  assert.equal(brickFixedBodyKey(held, true), undefined, "a held body");
  assert.equal(brickFixedBodyKey(state({ motion: "static", kinematic: true }), true), undefined, "a plugin-posed static body");
  assert.equal(brickFixedBodyKey(state({ motion: "static", prescribedMotion: { kind: "x" } as never }), true), undefined, "prescribed motion");
  assert.equal(brickFixedBodyKey(state({ prescribedMotion: { kind: "x" } as never }, true), true), undefined, "a kinematic body with prescribed motion");
});
