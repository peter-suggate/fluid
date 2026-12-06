/**
 * The cloth floor rule on the GPU (lib/cloth/floor-report.ts; report only): Broadside's two galleon sails, held by
 * swinging ship frames through the interactive step at the scene's standard Newton caps, end most steps within the f32
 * floor (sum_v |g_v|^2 <= sum_v gFloor_v^2, from the solver's gradient record), where the old |P g| <= 1e-4 |m g|
 * stop is out of f32's reach and passes no step. The rule reads state only: the solver's stop, caps and results are
 * unchanged. GPU; skips without WEBGPU_NODE_MODULE.
 */
import assert from 'node:assert/strict';
import test from 'node:test';
import { pathToFileURL } from 'node:url';
import { createProcessRetainedDawnGPU } from '../lib/harness/node-dawn-provider';
import { requiredFluidDeviceLimits } from '../lib/core/webgpu-device-limits';
import { ClothSystem, CLOTH_SCENE_STEP_S } from '../lib/cloth/system';
import { clothFloorReport } from '../lib/cloth/floor-report';
import { createEmptyScene } from '../lib/core/empty-scene';
import type { RigidBodyState } from '../lib/core/rigid-body';
import type { SceneDescription } from '../lib/core/model';
import type { FluidStepRequest } from '../lib/interaction/runtime/physics';
import type { ClothDocument } from '../lib/cloth/types';
import { galleonSailDocument } from '../lib/games/broadside/sails';

const gpu = !!process.env.WEBGPU_NODE_MODULE;
const STEPS = Number(process.env.CLOTH_FLOOR_STEPS ?? 120);

async function withDevice(run: (device: GPUDevice) => Promise<void>) {
  const dawn = await import(pathToFileURL(process.env.WEBGPU_NODE_MODULE!).href); Object.assign(globalThis, dawn.globals);
  const adapter = await createProcessRetainedDawnGPU(dawn, [`backend=${process.env.FLUID_WEBGPU_BACKEND ?? 'metal'}`]).requestAdapter(); assert.ok(adapter);
  const device = await adapter.requestDevice({ requiredFeatures: adapter.features.has('subgroups') ? ['subgroups'] : [], requiredLimits: requiredFluidDeviceLimits(adapter.limits) });
  const errors: string[] = []; device.addEventListener('uncapturederror', (e: Event) => { e.preventDefault(); const m = (e as GPUUncapturedErrorEvent).error.message; if (!errors.length) console.error(`first WebGPU error: ${m}`); errors.push(m); });
  try { await run(device); await device.queue.onSubmittedWorkDone(); assert.deepEqual(errors, []); } finally { device.destroy(); }
}

/** A ship frame the sails hang from (kinematic: an attachment frame that moves, no contact). */
function ship(id: string, p: readonly number[], v: readonly number[]): RigidBodyState {
  return { description: { id, shape: 'box', dimensions_m: { x: 0.1, y: 0.1, z: 0.1 }, motion: 'static' }, position_m: { x: p[0]!, y: p[1]!, z: p[2]! }, orientation: { w: 1, x: 0, y: 0, z: 0 },
    linearVelocity_m_s: { x: v[0]!, y: v[1]!, z: v[2]! }, angularVelocity_rad_s: { x: 0, y: 0, z: 0 }, angularMomentum_kg_m2_s: { x: 0, y: 0, z: 0 },
    mass_kg: 1, inverseMass_kg: 0, inertiaBody_kg_m2: { x: 1, y: 1, z: 1 }, inverseInertiaBody_kg_m2: { x: 0, y: 0, z: 0 }, netForce_N: { x: 0, y: 0, z: 0 } } as unknown as RigidBodyState;
}
/** The ships at tick k: each its own swing (a rolling sea's heave and surge). */
function ships(k: number): RigidBodyState[] {
  const t = k * CLOTH_SCENE_STEP_S, w = (f: number, a: number) => a * Math.sin(2 * Math.PI * f * t), dw = (f: number, a: number) => a * 2 * Math.PI * f * Math.cos(2 * Math.PI * f * t);
  return [ship('interactive:ship-a', [-2 + w(0.5, 0.1), 0, -1], [dw(0.5, 0.1), 0, 0]), ship('interactive:ship-b', [2, w(0.6, 0.08), -1 + w(0.4, 0.1)], [0, dw(0.6, 0.08), dw(0.4, 0.1)])];
}
/** Without water terms (no fluid solver here): the sails' materials without their `fluid` block. */
const dry = (d: ClothDocument): ClothDocument => ({ ...d, materials: d.materials.map(m => ({ ...m, fluid: undefined })) });

test('cloth floor rule: the galleon sails end most steps within the f32 floor at standard caps', { skip: !gpu }, async () => withDevice(async device => {
  const sails = [dry(galleonSailDocument('ship-a', { position_m: { x: -2, y: 0, z: -1 }, orientation: { w: 1, x: 0, y: 0, z: 0 } })),
    dry(galleonSailDocument('ship-b', { position_m: { x: 2, y: 0, z: -1 }, orientation: { w: 1, x: 0, y: 0, z: 0 } }))];
  const scene = createEmptyScene({ sceneId: 'cloth-floor-probe', extents_m: { x: 8, y: 3, z: 4 }, finestCellSize_m: 0.1 });
  scene.scenery = undefined;
  scene.interaction = { schemaVersion: 1, connections: [], entities: [{ id: 'probe', kind: 'probe', transform: { position_m: { x: 0, y: 0, z: 0 }, orientation: { w: 1, x: 0, y: 0, z: 0 } }, parameters: {} }] } as unknown as SceneDescription['interaction'];
  scene.cloth = sails;
  const system = await ClothSystem.create(device, scene, { liveOptimizations: true, statusInterval: 1 });
  try {
    const within = new Map(sails.map(d => [d.id, 0])), oldStop = new Map(sails.map(d => [d.id, 0])), excess = new Map<string, number[]>(sails.map(d => [d.id, []]));
    for (let k = 1; k <= STEPS; k++) {
      await system.stepCoupled({ dt_s: CLOTH_SCENE_STEP_S, time_s: k * CLOTH_SCENE_STEP_S, bodies: ships(k - 1) } as unknown as FluidStepRequest, undefined as never);
      assert.equal(system.failure, undefined, system.failure?.message);
      for (const d of sails) {
        const solver = system.solverFor(d.id)!, n = (await solver.readPositions()).length / 3;
        const r = clothFloorReport(await solver.readGradientRecord(), n, await solver.readUnsettledBodies(0));
        assert.ok(r.gradientNorm > 0 && r.floorNorm > 0, `${d.id} step ${k}: an empty gradient record`);
        if (r.converged) within.set(d.id, within.get(d.id)! + 1);
        // The old stop, for contrast: control[0] is the step's done flag (|P g| <= tol |m g| and every body settled).
        if ((await solver.readNewtonControl())[0]! > 0) oldStop.set(d.id, oldStop.get(d.id)! + 1);
        excess.get(d.id)!.push(r.gradientNorm / r.floorNorm);
      }
    }
    for (const d of sails) {
      const q = [...excess.get(d.id)!].sort((a, b) => a - b);
      console.log(`${d.id}: within the floor ${within.get(d.id)} of ${STEPS}, old stop ${oldStop.get(d.id)}; |g| / floor median ${q[q.length >> 1]!.toFixed(3)}, max ${q.at(-1)!.toFixed(3)}`);
      assert.ok(within.get(d.id)! >= 0.9 * STEPS, `${d.id}: within the floor on ${within.get(d.id)} of ${STEPS} steps`);
    }
  } finally { system.destroy(); }
}));
