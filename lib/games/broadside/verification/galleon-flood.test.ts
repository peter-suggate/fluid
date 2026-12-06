/**
 * Broadside physics probe for the galleon (lane B): the sampled-volume body on the brick engine at Broadside's
 * h = 12.5 cm. CPU: the scene validates and starts with a dry hold. GPU (WEBGPU_NODE_MODULE): the intact laden galleon
 * floats at its balance waterline; the holed one takes the sea in through its breach, rolls more freely and founders.
 * Its hold is one compartment across the beam, so the floodwater lies level and there is no steady list toward the
 * breach, only the free surface's lost stiffness.
 */
import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { validateScene } from "../../../core/model";
import { initializeRigidBodies, type RigidBodyState } from "../../../core/rigid-body";
import { decodeMeshVolume } from "../../../core/imported-assets/mesh-volume";
import { registerSampledBodyGeometry, SampledBodyGeometry } from "../../../core/sampled-body";
import { initialBodyEnvelopeDistance } from "../../../core/initial-liquid-lattice";
import { GALLEON } from "../ship";
import { createGalleonProbeScene, galleonProbeHole, galleonProbeRestY, GALLEON_PROBE_POOLS, GALLEON_PROBE_WATER_M } from "./galleon-probe-scene";

const GPU = { skip: !process.env.WEBGPU_NODE_MODULE };
let geometry: SampledBodyGeometry | undefined;
const galleon = () => geometry ??= registerSampledBodyGeometry(new SampledBodyGeometry(GALLEON.spec,
  decodeMeshVolume(gunzipSync(readFileSync(new URL("../../../../public/assets/galleons/sailing-galleon.fvx.gz", import.meta.url))), false)));

test("galleon probe: the scenes validate, the body weighs the geometry, its hold starts dry and the hole opens it", () => {
  const g = galleon();
  for (const holed of [false, true]) assert.deepEqual(validateScene(createGalleonProbeScene(holed)), []);
  const scene = createGalleonProbeScene(true), [body] = initializeRigidBodies(scene.rigidBodies);
  assert.ok(Math.abs(body!.mass_kg - g.massProperties(GALLEON.density_kg_m3, [galleonProbeHole()]).mass_kg) < 1e-9);
  const b = scene.rigidBodies[0]!, at = (x: number, y: number, z: number) => ({ x: b.position_m.x + x, y: b.position_m.y + y, z: b.position_m.z + z });
  const envelope = initialBodyEnvelopeDistance(scene)!;
  assert.ok(envelope(at(0, -0.1, 0.6)) < 0, "the hold below the waterline starts dry");
  assert.ok(envelope(at(0, 0, 3)) > 0 && envelope({ x: 1.3, y: 0.5, z: 0 }) > 0, "the tank around it is sea");
  // The hole opens the wall: the oak there is gone from the collision body and the visible surface alike.
  const wall = { x: 0.42, y: GALLEON.waterline_m - 0.13, z: 0.2 };
  assert.ok(g.distance(wall) < 0 && g.distance(wall, [galleonProbeHole()]) > 0 && g.surfaceDistance(wall, [galleonProbeHole()]) > 0);
  assert.equal(galleonProbeRestY(), GALLEON_PROBE_WATER_M - GALLEON.waterline_m);
});

interface Sample { t: number; y: number; roll: number; pitch: number; vy: number; freeboard: number }
interface Peaks { f: number; c: number; b: number; k: number; particles: number }

async function float(holed: boolean, steps: number): Promise<{ samples: Sample[]; peaks: Peaks }> {
  galleon();
  const { withUniformDevice } = await import("../../../../tests/helpers/uniform-geometric");
  const { getMethod } = await import("../../../core/method-registry");
  const { resolveMethodValues } = await import("../../../core/method-contract");
  const { H } = await import("../../../methods/narrow-band/brick-abi");
  await import("../../../methods/index");
  const method = getMethod("uniform-narrow-band-flip"), scene = createGalleonProbeScene(holed);
  const values = resolveMethodValues(method, "balanced", { ...method.appDefaults, engine: "brick" });
  const samples: Sample[] = [];
  let peaks: Peaks | undefined;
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
          // Roll about the keel (body z: toward +x, the breach's side, positive) and pitch about x, from the body's up.
          const up = { x: 2 * (qx * qy - qw * qz), y: 1 - 2 * (qx * qx + qz * qz), z: 2 * (qy * qz + qw * qx) };
          samples.push({ t: k / 60, y: f[1]!, roll: Math.atan2(up.x, up.y), pitch: Math.atan2(up.z, up.y), vy: f[13]!, freeboard: f[1]! + up.y * GALLEON.deck_y_m - GALLEON_PROBE_WATER_M });
        }
      }
      const e = s.brickEngine;
      await e.fence(); await e.assertHealthy();
      const h = await e.read("set", 0, 256);
      peaks = { f: h[H.PEAK_F]!, c: h[H.PEAK_C]!, b: h[H.PEAK_B]!, k: h[H.PEAK_K]!, particles: h[H.PEAK_PARTICLES]! };
      console.log(`${scene.sceneId}: ${steps} steps in ${(performance.now() - t0).toFixed(0)} ms; peaks ${JSON.stringify(peaks)} of pools ${JSON.stringify(GALLEON_PROBE_POOLS)}`);
    } finally { s.destroy(); }
  });
  return { samples, peaks: peaks! };
}

const fmt = (s: Sample) => `t ${s.t.toFixed(2)} y ${s.y.toFixed(4)} roll ${(s.roll * 180 / Math.PI).toFixed(2)} pitch ${(s.pitch * 180 / Math.PI).toFixed(2)} vy ${s.vy.toFixed(3)} deck ${s.freeboard.toFixed(3)}`;
const within = (peaks: Peaks) => {
  // The authored pools keep at least a quarter of headroom over every measured peak.
  for (const key of ["f", "c", "b", "k", "particles"] as const)
    assert.ok(peaks[key] <= 0.8 * GALLEON_PROBE_POOLS[key], `peak ${key} ${peaks[key]} leaves under 20% of pool ${GALLEON_PROBE_POOLS[key]}`);
};

/**
 * Tolerance on the rest height: 3 cm, a quarter cell at h = 12.5 cm. The balance waterline is exact on the geometry's
 * 2.2 cm envelope grid; the fluid sees the body through its 12.5 cm cells' faces, and a quarter cell of the free
 * surface is what the level set resolves (the box probe's 2 cm is two fifths of its 5 cm cell).
 */
test("galleon probe (GPU): the intact galleon floats at its balance waterline", GPU, async () => {
  const restY = galleonProbeRestY(), { samples, peaks } = await float(false, 120);
  console.log(`balance rest y ${restY.toFixed(4)}`);
  for (const s of samples) console.log(`intact ${fmt(s)}`);
  within(peaks);
  const settled = samples.slice(-5), mean = settled.reduce((a, s) => a + s.y, 0) / settled.length;
  assert.ok(Math.abs(mean - restY) < .03, `intact galleon settles at ${mean}, its balance waterline says ${restY}`);
  for (const s of settled) assert.ok(Math.abs(s.roll) < 3 * Math.PI / 180 && Math.abs(s.pitch) < 3 * Math.PI / 180, `upright: ${fmt(s)}`);
  // Its deck stays clear of the waterlogged band (0.12 m) even with the half-cell bias (0.132 m on 2026-12-06), and its
  // hold is dry, so the loss rule never sees an intact ship.
  for (const s of settled) assert.ok(s.freeboard > .12, `freeboard: ${fmt(s)}`);
});

test("galleon probe (GPU): the holed laden galleon takes the sea in through its breach and founders", GPU, async () => {
  const restY = galleonProbeRestY(), { samples, peaks } = await float(true, Number(process.env.HOLED_STEPS ?? 600));
  for (const s of samples) console.log(`holed  ${fmt(s)}`);
  within(peaks);
  const last = samples.at(-1)!, deepest = Math.min(...samples.map(s => s.y));
  assert.ok(deepest < restY - .05, `the flooding galleon settles below its intact rest (${deepest} vs ${restY})`);
  // Laden, it founders: its deck goes more than a quarter of the hull's depth under (the loss rule's line, 0.195 m;
  // 2026-12-06 it crossed at 7.2 s and hung 0.21-0.24 m under, the fully flooded prediction 0.24).
  const under = -(GALLEON.hull_m.max.y - GALLEON.hull_m.min.y) / 4, lowest = Math.min(...samples.map(s => s.freeboard));
  assert.ok(lowest < under, `the flooded galleon founders: deck ${lowest.toFixed(3)} against ${under.toFixed(3)}`);
  // One compartment across the beam: the floodwater lies level, so no steady list, but its free surface takes stiffness
  // from the roll. The intact hull stays within 1.3 degrees here (2026-12-05 run); the flooded one swings past 2.
  const roll = Math.max(...samples.map(s => Math.abs(s.roll)));
  assert.ok(roll > 2 * Math.PI / 180, `the flooded hull rolls more freely (peak ${(roll * 180 / Math.PI).toFixed(2)} deg, last ${fmt(last)})`);
});
