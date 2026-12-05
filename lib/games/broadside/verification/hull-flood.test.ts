/**
 * Broadside physics probe (lane B): one free box hull, one hole, on the brick engine.
 * The CPU test pins the cut hull's mass properties; the GPU test (WEBGPU_NODE_MODULE)
 * floats the intact hull and sinks the breached one through real pressure coupling.
 */
import assert from "node:assert/strict";
import test from "node:test";
import { cutMassProperties } from "../../../core/cut-mass";
import { initializeRigidBodies, type RigidBodyState } from "../../../core/rigid-body";
import { validateScene } from "../../../core/model";
import { createHullProbeScene, PROBE_HULL, probeRestY } from "./hull-probe-scene";
import { fluidLatticePagedCellVolumes } from "../../../core/initial-liquid-lattice";
import { closedFormLiquid } from "../../../methods/narrow-band/brick-initial";

const GPU = { skip: !process.env.WEBGPU_NODE_MODULE };

test("a box minus its hold weighs only its walls, with the shell's exact inertia", () => {
  const { size_m: d, hold, density_kg_m3: rho } = PROBE_HULL, h = hold.halfExtents_m;
  const m = cutMassProperties("box", d, rho, [hold]);
  const outer = d.x * d.y * d.z, inner = 8 * h.x * h.y * h.z;
  assert.ok(Math.abs(m.volume_m3 - (outer - inner)) < 1e-12);
  const Ix = rho * (outer * (d.y ** 2 + d.z ** 2) - inner * (4 * h.y ** 2 + 4 * h.z ** 2)) / 12;
  assert.ok(Math.abs(m.inertiaBody_kg_m2.x - Ix) < 1e-9 * Ix);
  assert.ok(Math.hypot(m.centerOfMass_m.x, m.centerOfMass_m.y, m.centerOfMass_m.z) < 1e-15);
  // A rotated cut takes the sampled path; it agrees with the exact one to the surface cells' share.
  const turned = cutMassProperties("box", d, rho, [{ ...hold, orientation: { w: Math.cos(1e-9), x: 0, y: Math.sin(1e-9), z: 0 } }]);
  assert.ok(Math.abs(turned.mass_kg / m.mass_kg - 1) < .02);
  for (const holed of [false, true]) assert.deepEqual(validateScene(createHullProbeScene(holed)), []);
  const [body] = initializeRigidBodies(createHullProbeScene(false).rigidBodies);
  assert.ok(Math.abs(body!.mass_kg - m.mass_kg) < 1e-9);
});

test("a free hull's hold starts dry: its uncut box displaces the initial liquid, the tank around it stays full", () => {
  const scene = createHullProbeScene(true), h = .05, b = scene.rigidBodies[0]!;
  assert.equal(closedFormLiquid(scene), false, "a cut body leaves the closed-form slab");
  const { volume } = fluidLatticePagedCellVolumes(scene, 32), [px, py] = volume.pages;
  const at = (x: number, y: number, z: number) => {
    const c = [Math.floor((x + 2) / h), Math.floor(y / h), Math.floor((z + 1.2) / h)];
    return volume.at.get((c[0]! >> 5) + px * ((c[1]! >> 5) + py * (c[2]! >> 5)))?.[(c[0]! & 31) + 32 * ((c[1]! & 31) + 32 * (c[2]! & 31))] ?? 0;
  };
  assert.equal(at(.3, b.position_m.y - .1, 0), 0, "the hold below the waterline is air");
  assert.equal(at(0, b.position_m.y - .1, .35), 0, "the breach is air");
  assert.equal(at(1.5, .3, 0), 1, "the open tank is liquid");
  assert.equal(at(.3, b.position_m.y - .5, 0), 1, "under the keel is liquid");
  // A static cut body keeps liquid in its notches.
  const fixed = createHullProbeScene(true); fixed.rigidBodies[0]!.motion = "static";
  assert.ok(fluidLatticePagedCellVolumes(fixed, 32).volume.at.size > 0);
});

interface Sample { t: number; y: number; roll: number; pitch: number; vy: number }

async function float(holed: boolean, steps: number): Promise<Sample[]> {
  const { withUniformDevice } = await import("../../../../tests/helpers/uniform-geometric");
  const { getMethod } = await import("../../../core/method-registry");
  const { resolveMethodValues } = await import("../../../core/method-contract");
  await import("../../../methods/index");
  const method = getMethod("uniform-narrow-band-flip"), scene = createHullProbeScene(holed);
  const values = resolveMethodValues(method, "balanced", { ...method.appDefaults, engine: "brick" });
  const out: Sample[] = [];
  await withUniformDevice(`broadside probe ${scene.sceneId}`, async device => {
    const s = await method.createSolverAsync!(device, scene, "balanced", values, undefined, () => {}) as import("../../../methods/narrow-band/brick-solver").BrickNBFlipSolver;
    try {
      assert.ok("brickEngine" in s, "the probe runs on the brick engine");
      await s.waitForSimulationReady?.();
      s.setPresentationEnabled?.(false);
      const bodies: RigidBodyState[] = initializeRigidBodies(scene.rigidBodies);
      const t0 = performance.now();
      for (let k = 1; k <= steps; k++) {
        while (!s.advanceTo(k / 60 + 1e-12, bodies)) {
          if (s.info.simulationFailure) throw new Error(`${scene.sceneId} step ${k}: ${s.info.simulationFailure.message}`);
          await new Promise<void>(r => setImmediate(r));
        }
        if (k % 6 === 0 || k === steps) {
          const f = new Float32Array((await s.rigidBodies!.save()).buffer);
          const [qw, qx, qy, qz] = [f[8]!, f[9]!, f[10]!, f[11]!];
          // Roll about the hull's long (x) axis and pitch about z, from the body's up vector.
          const up = { x: 2 * (qx * qy - qw * qz), y: 1 - 2 * (qx * qx + qz * qz), z: 2 * (qy * qz + qw * qx) };
          out.push({ t: k / 60, y: f[1]!, roll: Math.atan2(up.z, up.y), pitch: Math.atan2(-up.x, up.y), vy: f[13]! });
        }
      }
      const e = s.brickEngine;
      await e.fence(); await e.assertHealthy();
      console.log(`${scene.sceneId}: ${steps} steps in ${(performance.now() - t0).toFixed(0)} ms`);
    } finally { s.destroy(); }
  });
  return out;
}

test("probe (GPU): the intact hull floats at its hydrostatic draft; the breached hull floods, lists and sinks", GPU, async () => {
  const restY = probeRestY(), draft = PROBE_HULL.size_m.y / 2 - restY + .6;
  const intact = await float(false, 120);
  const holed = await float(true, 300);
  const fmt = (s: Sample) => `t ${s.t.toFixed(2)} y ${s.y.toFixed(4)} roll ${(s.roll * 180 / Math.PI).toFixed(2)} pitch ${(s.pitch * 180 / Math.PI).toFixed(2)} vy ${s.vy.toFixed(3)}`;
  console.log(`hydrostatic rest y ${restY.toFixed(4)} (draft ${draft.toFixed(4)} m)`);
  for (const s of intact) console.log(`intact ${fmt(s)}`);
  for (const s of holed) console.log(`holed  ${fmt(s)}`);
  const settled = intact.slice(-5), mean = settled.reduce((a, s) => a + s.y, 0) / settled.length;
  assert.ok(Math.abs(mean - restY) < .02, `intact hull settles at ${mean}, hydrostatics says ${restY}`);
  const last = holed.at(-1)!;
  assert.ok(last.y < restY - .1, `breached hull sinks below its intact rest height (${last.y} vs ${restY})`);
});
