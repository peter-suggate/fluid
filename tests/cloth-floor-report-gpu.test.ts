/**
 * The cloth floor stop on the GPU (Newton stop 'floor'; lib/cloth/floor-report.ts reads the same test back): Broadside's
 * two galleon sails, held by swinging ship frames through the interactive step at the scene's standard Newton caps, stop
 * within the f32 floor (sum_v |g_v|^2 <= sum_v gFloor_v^2) on most steps, sooner than the caps, at the pose the same
 * sails reach running every step to the caps (the 'tolerance' stop, whose 1e-4 |m g| is out of f32's reach).
 * GPU; skips without WEBGPU_NODE_MODULE.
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
import { prepareClothTopology } from '../lib/cloth/topology';
import { clothContactRadius } from '../lib/cloth/scene-contact';
import type { ClothTopologyData } from '../lib/cloth/types';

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

/** The two galleon sails, with the given Newton stop. */
const sailsWith = (stop: 'floor' | 'tolerance'): ClothDocument[] => (['ship-a', 'ship-b'] as const).map((id, i) => {
  const d = dry(galleonSailDocument(id, { position_m: { x: i ? 2 : -2, y: 0, z: -1 }, orientation: { w: 1, x: 0, y: 0, z: 0 } }));
  return { ...d, solver: { ...d.solver, newton: { ...d.solver!.newton!, stop } } };
});
async function sailSystem(device: GPUDevice, cloth: ClothDocument[]) {
  const scene = createEmptyScene({ sceneId: 'cloth-floor-probe', extents_m: { x: 8, y: 3, z: 4 }, finestCellSize_m: 0.1 });
  scene.scenery = undefined;
  scene.interaction = { schemaVersion: 1, connections: [], entities: [{ id: 'probe', kind: 'probe', transform: { position_m: { x: 0, y: 0, z: 0 }, orientation: { w: 1, x: 0, y: 0, z: 0 } }, parameters: {} }] } as unknown as SceneDescription['interaction'];
  scene.cloth = cloth;
  return ClothSystem.create(device, scene, { liveOptimizations: true, statusInterval: 1 });
}
/**
 * Copy one system's dynamic GPU state into others built from the same documents (same batches, same slot layout):
 * every storage arena and shared buffer of its batches (paired in order), solver and detector alike, but never the uniforms (the
 * documents' parameters, where the Newton stop lives) or a buffer nothing but the step writes (no COPY_DST: per-step
 * scratch, such as the combined indirect arguments). A test harness reach into the batches: uploadState is load
 * semantics (attachments and the clock begin again), so it can't restart a step mid-run.
 */
function copyDynamicState(device: GPUDevice, from: ClothSystem, to: readonly ClothSystem[]) {
  type B = { arenas: Map<string, { buffer: GPUBuffer }>; sharedBuffers: Map<string, GPUBuffer> };
  const batches = (s: ClothSystem) => [...(s as unknown as { batches: Map<string, B[]> }).batches.entries()];
  const buffers = (b: B) => [...[...b.arenas.entries()].map(([k, a]) => [k, a.buffer] as const), ...[...b.sharedBuffers.entries()].map(([k, v]) => [`shared ${k}`, v] as const)]
    .filter(([, g]) => !(g.usage & GPUBufferUsage.UNIFORM) && g.usage & GPUBufferUsage.COPY_DST);
  const encoder = device.createCommandEncoder({ label: 'Cloth state copy (test)' });
  // Paired in order (a batch's key carries its documents' solver settings, the stop included).
  const flat = (s: ClothSystem) => batches(s).flatMap(([, list]) => list);
  for (const target of to) {
    const dst = flat(target), src = flat(from); assert.equal(dst.length, src.length, 'the systems batch differently');
    src.forEach((b, i) => {
      const d = dst[i]!, key = i;
      const theirs = new Map(buffers(d));
      for (const [name, g] of buffers(b)) {
        const t = theirs.get(name)!; assert.ok(t && t.size === g.size, `batch ${key}: ${name} differs`);
        assert.ok(g.usage & GPUBufferUsage.COPY_SRC, `batch ${key}: ${name} can't be copied (no COPY_SRC)`);
        encoder.copyBufferToBuffer(g, 0, t, 0, g.size);
      }
    });
  }
  device.queue.submit([encoder.finish()]);
}

/**
 * One sail's step as the solver left it: positions, the floor report, Newton and PCG iterations, and the distance its
 * stopped state can be from the step's exact solution. The step minimises E with Hessian H >= M / h^2 (the inertia
 * term; the elastic and contact terms of the Newton model are PSD, and BDF2's inertia is 9/4 of it), so
 * ||x - x*||_M <= h^2 ||g||_{M^-1}: over the sail's mass that bounds the RMS displacement (over its lightest free vertex,
 * any single vertex's: a bound too loose to use, as it puts the whole norm on one vertex).
 */
async function stepFacts(system: ClothSystem, id: string, mass: Float64Array, groups: Uint32Array) {
  const solver = system.solverFor(id)!, x = await solver.readPositions(), c = await solver.readNewtonControl(), G = await solver.readGradientRecord();
  let gm = 0, M = 0, mMin = Infinity;
  for (let v = 0; v < mass.length; v++) if (!(groups[v]! > 0)) { gm += (G[4 * v]! ** 2 + G[4 * v + 1]! ** 2 + G[4 * v + 2]! ** 2) / mass[v]!; M += mass[v]!; mMin = Math.min(mMin, mass[v]!); }
  const bound = CLOTH_SCENE_STEP_S ** 2 * Math.sqrt(gm);
  return { x, report: clothFloorReport(G, x.length / 3, await solver.readUnsettledBodies(0)), newton: c[3]!, pcg: c[7]!, rms: bound / Math.sqrt(M), worst: bound / Math.sqrt(mMin) };
}

test('cloth floor stop: the galleon sails stop within the f32 floor at the standard caps, with the answer of running to the caps', { skip: !gpu }, async () => withDevice(async device => {
  // The same sails run to the caps (the 'tolerance' stop: 1e-4 |m g| is out of f32's reach, so every step runs all
  // iterations) on the ship motion. Before each step the capped system's GPU state is copied into a floor-stopped copy
  // and into a capped control, so all three take the same step from the same state: the stopped one against the capped
  // is the floor stop's own difference, and the control shows the copy carries the whole state.
  const capped = await sailSystem(device, sailsWith('tolerance')), stopped = await sailSystem(device, sailsWith('floor')), control = await sailSystem(device, sailsWith('tolerance'));
  const docs = sailsWith('floor'), ids = docs.map(d => d.id), radius = clothContactRadius(docs[0]!);
  const model = new Map(docs.map(d => { const t = prepareClothTopology((d.geometry as { data: ClothTopologyData }).data, d.materials); return [d.id, t] as const; }));
  try {
    const stats = new Map(ids.map(id => [id, { within: 0, cappedWithin: 0, dx: [] as number[], newton: [] as number[], pcg: [] as number[], cappedPcg: [] as number[], ratio: [] as number[], cappedRatio: [] as number[], worst: [] as number[], rms: [] as number[], cappedWorst: [] as number[], load: [] as number[] }]));
    for (let k = 1; k <= STEPS; k++) {
      const request = { dt_s: CLOTH_SCENE_STEP_S, time_s: k * CLOTH_SCENE_STEP_S, bodies: ships(k - 1) } as unknown as FluidStepRequest;
      copyDynamicState(device, capped, [stopped, control]);
      for (const system of [capped, stopped, control]) { await system.stepCoupled(request, undefined as never); assert.equal(system.failure, undefined, system.failure?.message); }
      for (const id of ids) {
        const t = model.get(id)!, a = await stepFacts(capped, id, t.mass_kg, t.groups), b = await stepFacts(stopped, id, t.mass_kg, t.groups), s = stats.get(id)!;
        const cx = await control.solverFor(id)!.readPositions();
        let dc = 0; for (let i = 0; i < a.x.length; i++) dc = Math.max(dc, Math.abs(a.x[i]! - cx[i]!));
        s.load.push(dc);
        // The bound on the steps each stop ends within the floor (the ones it certifies).
        if (b.report.converged) { s.worst.push(b.worst); s.rms.push(b.rms); }
        if (a.report.converged) s.cappedWorst.push(a.rms);
        assert.ok(a.report.gradientNorm > 0 && a.report.floorNorm > 0, `${id} step ${k}: an empty gradient record`);
        let dx = 0; for (let i = 0; i < a.x.length; i += 3) dx = Math.max(dx, Math.hypot(a.x[i]! - b.x[i]!, a.x[i + 1]! - b.x[i + 1]!, a.x[i + 2]! - b.x[i + 2]!));
        s.dx.push(dx); s.newton.push(b.newton); s.pcg.push(b.pcg); s.cappedPcg.push(a.pcg);
        s.ratio.push(b.report.gradientNorm / b.report.floorNorm); s.cappedRatio.push(a.report.gradientNorm / a.report.floorNorm);
        if (b.report.converged) s.within++;
        if (a.report.converged) s.cappedWithin++;
      }
    }
    const q = (v: number[], f: number) => v.length ? [...v].sort((x, y) => x - y)[Math.min(v.length - 1, Math.floor(f * v.length))]! : NaN;
    for (const id of ids) {
      const s = stats.get(id)!;
      console.log(`${id}: floor stop within the floor ${s.within} of ${STEPS} (run to the caps ${s.cappedWithin}); Newton median ${q(s.newton, 0.5)}, PCG median ${q(s.pcg, 0.5)} vs ${q(s.cappedPcg, 0.5)} at the caps; ` +
        `|g| / floor median ${q(s.ratio, 0.5).toFixed(3)} vs ${q(s.cappedRatio, 0.5).toFixed(3)}; on steps within the floor, RMS distance from the step's exact solution median ${q(s.rms, 0.5).toExponential(2)} max ${Math.max(...s.rms).toExponential(2)} m ` +
        `(at the caps max ${Math.max(...s.cappedWorst).toExponential(2)} m; the per-vertex bound, ${Math.max(...s.worst).toExponential(2)} m, is vacuous; contact radius ${radius} m); per step from the same state, max |dx| stopped vs capped: median ${q(s.dx, 0.5).toExponential(2)}, p90 ${q(s.dx, 0.9).toExponential(2)}, max ${Math.max(...s.dx).toExponential(2)} m (the copy's control: max ${Math.max(...s.load).toExponential(2)} m)`);
      // Within the floor on most steps, and stopping sooner there (fewer PCG iterations than the caps' 160).
      assert.ok(s.within >= 0.9 * STEPS, `${id}: the floor stop ends ${s.within} of ${STEPS} steps within the floor`);
      assert.ok(q(s.pcg, 0.5) < q(s.cappedPcg, 0.5), `${id}: the floor stop saves no PCG iterations (median ${q(s.pcg, 0.5)} vs ${q(s.cappedPcg, 0.5)})`);
      // The copy carries the whole state: the capped control, given the capped state, takes the capped step bit for bit.
      assert.equal(Math.max(...s.load), 0, `${id}: copying the capped state changes the capped step`);
      // The same answer per step: from the same state, the floor-stopped step lands within the contact radius of the
      // capped step at every vertex, so contact can't tell the two answers apart.
      assert.ok(Math.max(...s.dx) < radius, `${id}: a floor-stopped step lands ${Math.max(...s.dx).toExponential(2)} m from the capped step (contact radius ${radius} m)`);
    }
  } finally { capped.destroy(); stopped.destroy(); control.destroy(); }
}));
