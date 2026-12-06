/**
 * Exact batching of cloth documents (lib/cloth/batch.ts): every document runs the batched shaders, alone in a batch of
 * one or sharing every launch of a step with the other documents of its structure, and grouping never changes any
 * document's results. GPU; skips without WEBGPU_NODE_MODULE.
 * - Duck Net's net and Broadside's two galleon sails, coupled to moving bodies through the interactive step: the net
 *   (in its own batch) steps bit for bit with or without the sails' batch present, and each sail steps bit for bit in
 *   the pair's batch as in a batch of one ('off').
 * - Membership: a document leaves its batch (an edit rebuilds it in another) and another joins mid-run, first catching
 *   up while its batch-mate waits (the step mask); every document stays bit-identical to its solo run (a batch of one).
 * - A batch document reaches the certified fail-safe while its batch-mate, which does not, stays bit-identical.
 * - A sampled-volume body: its contact field rides in each sail's state slot; a duck sweeping through one sail steps
 *   both bit for bit in the pair's batch as in batches of one.
 */
import assert from 'node:assert/strict';
import test from 'node:test';
import { pathToFileURL } from 'node:url';
import { createProcessRetainedDawnGPU } from '../lib/harness/node-dawn-provider';
import { requiredFluidDeviceLimits } from '../lib/core/webgpu-device-limits';
import { ClothSystem, CLOTH_NEWTON_SCENE_DEFAULTS, CLOTH_SCENE_STEP_S, type ClothSystemOptions } from '../lib/cloth/system';
import { bridson2002RotatingSphere } from '../lib/cloth/scenes/bridson-2002';
import { bridson2002SceneDescription } from '../lib/cloth/scenes/bridson-2002/scene-description';
import { createEmptyScene } from '../lib/core/empty-scene';
import type { RigidBodyState } from '../lib/core/rigid-body';
import type { SceneDescription } from '../lib/core/model';
import type { FluidStepRequest } from '../lib/interaction/runtime/physics';
import type { ClothDocument, ClothSurfacePublication } from '../lib/cloth/types';
import { netClothDocument } from '../lib/games/duck-net/net-cloth';
import { galleonSailDocument } from '../lib/games/broadside/sails';
import { OGC_STATUS } from '../lib/cloth/contact/ogc-wgsl';
import { SAIL_GRID } from '../lib/games/broadside/sails';
import { RUBBER_DUCK } from '../lib/games/duck-net/duck';
import { loadDuckNetModels } from '../lib/games/duck-net/verification/models';

const gpu = !!process.env.WEBGPU_NODE_MODULE;
async function withDevice(run: (device: GPUDevice) => Promise<void>) {
  const dawn = await import(pathToFileURL(process.env.WEBGPU_NODE_MODULE!).href); Object.assign(globalThis, dawn.globals);
  const adapter = await createProcessRetainedDawnGPU(dawn, [`backend=${process.env.FLUID_WEBGPU_BACKEND ?? 'metal'}`]).requestAdapter(); assert.ok(adapter);
  const device = await adapter.requestDevice({ requiredFeatures: adapter.features.has('subgroups') ? ['subgroups'] : [], requiredLimits: requiredFluidDeviceLimits(adapter.limits) });
  const errors: string[] = []; device.addEventListener('uncapturederror', (e: Event) => { e.preventDefault(); const m = (e as GPUUncapturedErrorEvent).error.message; if (!errors.length) console.error(`first WebGPU error: ${m}`); errors.push(m); });
  try { await run(device); await device.queue.onSubmittedWorkDone(); assert.deepEqual(errors, []); } finally { device.destroy(); }
}

/** The pose of `id` in a publication list, as plain arrays. */
function poseOf(surfaces: readonly ClothSurfacePublication[], id: string): { tick: number; positions: number[]; velocities: number[] } {
  const s = surfaces.find(p => p.documentId === id);
  assert.ok(s, `no pose for ${id}`);
  return { tick: s.tick, positions: Array.from(s.positions_m), velocities: Array.from(s.velocities_m_s ?? []) };
}

// ---- Coupled documents: Duck Net's net and Broadside's sails held by moving bodies ----

/** A kinematic-free, non-contacting body the documents hang from (static motion: an attachment frame only). */
function bodyState(id: string, p: readonly number[], v: readonly number[]): RigidBodyState {
  return { description: { id, shape: 'box', dimensions_m: { x: 0.1, y: 0.1, z: 0.1 }, motion: 'static' }, position_m: { x: p[0]!, y: p[1]!, z: p[2]! }, orientation: { w: 1, x: 0, y: 0, z: 0 },
    linearVelocity_m_s: { x: v[0]!, y: v[1]!, z: v[2]! }, angularVelocity_rad_s: { x: 0, y: 0, z: 0 }, angularMomentum_kg_m2_s: { x: 0, y: 0, z: 0 },
    mass_kg: 1, inverseMass_kg: 0, inertiaBody_kg_m2: { x: 1, y: 1, z: 1 }, inverseInertiaBody_kg_m2: { x: 0, y: 0, z: 0 }, netForce_N: { x: 0, y: 0, z: 0 } } as unknown as RigidBodyState;
}
/** Without water terms (no fluid solver in these runs): the documents' materials without their `fluid` block. */
const dry = (d: ClothDocument): ClothDocument => ({ ...d, materials: d.materials.map(m => ({ ...m, fluid: undefined })) });

function coupledScene(cloth: ClothDocument[]): SceneDescription {
  const scene = createEmptyScene({ sceneId: 'cloth-batch-probe', extents_m: { x: 8, y: 3, z: 4 }, finestCellSize_m: 0.1 });
  scene.scenery = undefined;
  // An interactive scene (any entity): the documents' attachments run in the interactive step.
  scene.interaction = { schemaVersion: 1, connections: [], entities: [{ id: 'probe', kind: 'probe', transform: { position_m: { x: 0, y: 0, z: 0 }, orientation: { w: 1, x: 0, y: 0, z: 0 } }, parameters: {} }] } as unknown as SceneDescription['interaction'];
  scene.cloth = cloth;
  return scene;
}
const NET = () => dry(netClothDocument({ centre_m: [0, 1.2, 0], length_m: 0.45, width_m: 0.5, columns: 14, rows: 12, left: 'interactive:pole-left', right: 'interactive:pole-right' }));
const SAIL = (ship: string, x: number) => dry(galleonSailDocument(ship, { position_m: { x, y: 0, z: -1 }, orientation: { w: 1, x: 0, y: 0, z: 0 } }));

/** The bodies at tick k: each its own swing, so every document's motion differs. */
function bodies(k: number): RigidBodyState[] {
  const t = k * CLOTH_SCENE_STEP_S, w = (f: number, a: number) => a * Math.sin(2 * Math.PI * f * t), dw = (f: number, a: number) => a * 2 * Math.PI * f * Math.cos(2 * Math.PI * f * t);
  return [
    bodyState('interactive:pole-left', [0, 1.2 + w(0.9, 0.05), -0.25], [0, dw(0.9, 0.05), 0]),
    bodyState('interactive:pole-right', [w(0.7, 0.04), 1.2, 0.25], [dw(0.7, 0.04), 0, 0]),
    bodyState('interactive:ship-a', [-2 + w(0.5, 0.1), 0, -1], [dw(0.5, 0.1), 0, 0]),
    bodyState('interactive:ship-b', [2, w(0.6, 0.08), -1 + w(0.4, 0.1)], [0, dw(0.6, 0.08), dw(0.4, 0.1)]),
  ];
}

/** Another moving body in the world, which every document contacts: its scene entry and its state at tick k. */
interface ExtraBody { description: object; state: (k: number) => RigidBodyState }

async function runCoupled(device: GPUDevice, cloth: ClothDocument[], batching: ClothSystemOptions['batching'], ticks: number, every: number, extra?: ExtraBody) {
  const scene = coupledScene(cloth);
  if (extra) scene.rigidBodies = [extra.description as NonNullable<SceneDescription['rigidBodies']>[number]];
  const system = await ClothSystem.create(device, scene, { liveOptimizations: true, batching, statusInterval: 1 });
  const out: { poses: Map<string, ReturnType<typeof poseOf>>[]; reactions: string[]; batches: Map<string, object | undefined> } = { poses: [], reactions: [], batches: new Map() };
  try {
    for (const d of cloth) out.batches.set(d.id, system.contactFor(d.id)!.batchSlot?.batch);
    for (let k = 1; k <= ticks; k++) {
      const request = { dt_s: CLOTH_SCENE_STEP_S, time_s: k * CLOTH_SCENE_STEP_S, bodies: [...bodies(k - 1), ...(extra ? [extra.state(k - 1)] : [])] } as unknown as FluidStepRequest;
      const reactions = await system.stepCoupled(request, undefined as never);
      assert.equal(system.failure, undefined, system.failure?.message);
      out.reactions.push(JSON.stringify([...reactions].sort(([a], [b]) => a.localeCompare(b))));
      if (k % every === 0 || k === ticks) {
        await system.readPose();
        out.poses.push(new Map(cloth.map(d => [d.id, poseOf(system.surfaces, d.id)])));
      }
    }
    await device.queue.onSubmittedWorkDone();
    assert.equal(system.failure, undefined, system.failure?.message);
    return out;
  } finally { system.destroy(); }
}

function assertSameRuns(a: Awaited<ReturnType<typeof runCoupled>>, b: Awaited<ReturnType<typeof runCoupled>>, ids: readonly string[]) {
  assert.equal(a.poses.length, b.poses.length);
  a.poses.forEach((m, i) => {
    for (const id of ids) {
      const p = m.get(id)!, q = b.poses[i]!.get(id)!;
      assert.equal(p.tick, q.tick);
      assert.deepEqual(p.positions, q.positions, `${id} tick ${p.tick}: positions`);
      assert.deepEqual(p.velocities, q.velocities, `${id} tick ${p.tick}: velocities`);
    }
  });
  a.reactions.forEach((r, k) => assert.equal(r, b.reactions[k], `tick ${k + 1}: the bodies' reactions`));
}

const COUPLED_TICKS = Number(process.env.CLOTH_BATCH_TICKS ?? 60);

/** The bodies' reactions of a run restricted to `bodies` (a run with more documents loads more bodies). */
const reactionsOf = (run: Awaited<ReturnType<typeof runCoupled>>, ids: readonly string[]) =>
  run.reactions.map(r => JSON.stringify((JSON.parse(r) as [string, unknown][]).filter(([id]) => ids.includes(id))));

test("GPU batching: the net steps bit for bit with or without the sails' batch, and each sail in the pair's batch as in a batch of one", { skip: !gpu }, async () => withDevice(async device => {
  const docs = () => [NET(), SAIL('ship-a', -2), SAIL('ship-b', 2)];
  const net = await runCoupled(device, [NET()], 'auto', COUPLED_TICKS, 1);
  const all = await runCoupled(device, docs(), 'auto', COUPLED_TICKS, 1);
  const off = await runCoupled(device, docs(), 'off', COUPLED_TICKS, 1);
  // Batches: the net alone in its own (with or without the sails), the sails in one ('auto') or each in its own ('off').
  const [n, a, b] = ['net', 'ship-a-sails', 'ship-b-sails'].map(id => all.batches.get(id));
  assert.ok(net.batches.get('net') && n && a && b, 'every document runs in a batch');
  assert.equal(a, b, 'the two sails share one batch');
  assert.notEqual(n, a, 'the net runs in its own');
  assert.notEqual(off.batches.get('ship-a-sails'), off.batches.get('ship-b-sails'), "'off': each sail in a batch of one");
  // The net: alone vs beside the sails' batch.
  const poles = ['interactive:pole-left', 'interactive:pole-right'];
  assertSameRuns({ ...net, reactions: reactionsOf(net, poles) }, { ...all, reactions: reactionsOf(all, poles) }, ['net']);
  // The sails (and the net): the pair's batch vs batches of one.
  assertSameRuns(all, off, ['net', 'ship-a-sails', 'ship-b-sails']);
  // They move, and differently (the comparison is not of a resting state).
  const first = all.poses[0]!.get('net')!.positions, last = all.poses.at(-1)!.get('net')!.positions;
  assert.ok(first.some((x, i) => x !== last[i]), 'the net moves');
  const pa = all.poses.at(-1)!.get('ship-a-sails')!.positions, pb = all.poses.at(-1)!.get('ship-b-sails')!.positions;
  assert.ok(pa.some((x, i) => x - pb[i]! !== pa[0]! - pb[0]!), 'the two sails move differently');
}));

test("GPU batching with a sampled-volume body: both sails carry its contact field in their state slots, and the duck that sweeps through ship A's sail steps each bit for bit in the pair's batch as alone", { skip: !gpu }, async () => withDevice(async device => {
  loadDuckNetModels();
  // A kinematic rubber duck (about 11 cm, the sail's vertex spacing: contact is per vertex) crossing the first sail of
  // ship A at a vertex near its middle, along z at 0.8 m/s from 0.4 m before it: both sails contact it (a moving
  // sampled-volume body), so both pack the duck's slot and share the batch.
  const first = SAIL('ship-a', -2), rest = first.geometry.kind === 'inline' ? first.geometry.data.restPositions_m : [];
  const mid = (SAIL_GRID.rows >> 1) * SAIL_GRID.columns + (SAIL_GRID.columns >> 1), c = [0, 1, 2].map(a => rest[3 * mid + a]!);
  const description = { id: 'interactive:duck', name: 'Duck', shape: 'sampled-volume', sampledVolume: RUBBER_DUCK, motion: 'kinematic', dimensions_m: { x: 1, y: 1, z: 1 } };
  const duck: ExtraBody = { description, state: k => {
    const s = bodyState('interactive:duck', [c[0]!, c[1]!, c[2]! - 0.4 + 0.8 * k * CLOTH_SCENE_STEP_S], [0, 0, 0.8]);
    return { ...s, description: { ...s.description, ...description }, kinematic: true } as RigidBodyState;
  } };
  const docs = () => [SAIL('ship-a', -2), SAIL('ship-b', 2)];
  const all = await runCoupled(device, docs(), 'auto', COUPLED_TICKS, 1, duck);
  const off = await runCoupled(device, docs(), 'off', COUPLED_TICKS, 1, duck);
  assert.ok(all.batches.get('ship-a-sails') && all.batches.get('ship-a-sails') === all.batches.get('ship-b-sails'), 'the two sails share one batch');
  assert.notEqual(off.batches.get('ship-a-sails'), off.batches.get('ship-b-sails'), "'off': each sail in a batch of one");
  assertSameRuns(all, off, ['ship-a-sails', 'ship-b-sails']);
  // The duck meets the sail (a reaction on it), so the field is read, not only packed.
  const pushed = all.reactions.filter(r => (JSON.parse(r) as [string, { linear_N_s: number[] }][]).some(([id, x]) => id === 'interactive:duck' && Math.hypot(...x.linear_N_s) > 0)).length;
  console.log(`sampled batch: the duck pushed on ${pushed} of ${COUPLED_TICKS} ticks`);
  assert.ok(pushed > 0, 'the duck contacts the sail');
}));

// ---- Dry documents on the scene clock: membership and the fail-safe ----

/** A copy of `doc` as another document of the same structure: another id and initial velocity. */
function variant(doc: ClothDocument, id: string, velocity: readonly number[]): ClothDocument {
  if (doc.geometry.kind !== 'inline') throw new Error('inline geometry expected');
  const data = doc.geometry.data, N = data.restPositions_m.length / 3;
  return { ...doc, id, geometry: { kind: 'inline', data: { ...data, initialVelocities_m_s: Array.from({ length: 3 * N }, (_, i) => velocity[i % 3]!) } } };
}
const withCloth = (scene: SceneDescription, cloth: ClothDocument[]): SceneDescription => ({ ...scene, cloth });

/** Run `scene`'s cloth to `ticks` on its clock, collecting each document's pose by its own tick. */
async function soloRun(device: GPUDevice, scene: SceneDescription, id: string, ticks: number) {
  const system = await ClothSystem.create(device, scene, { liveOptimizations: true, batching: 'off', statusInterval: 1 });
  const poses = new Map<number, ReturnType<typeof poseOf>>();
  try {
    for (let k = 1; k <= ticks; k++) {
      const p = poseOf((await system.capture([k * CLOTH_SCENE_STEP_S]))[0]!, id);
      assert.equal(system.failure, undefined, system.failure?.message);
      poses.set(p.tick, p);
    }
    return poses;
  } finally { system.destroy(); }
}

test('GPU batching membership: a document leaves its batch and another joins mid-run (catching up while its batch-mate waits), every one bit-identical to its solo run', { skip: !gpu }, async () => withDevice(async device => {
  const base = bridson2002SceneDescription(bridson2002RotatingSphere({ nodesAcross: 16 }));
  const A = base.cloth![0]!, B = variant(A, 'B', [0.4, 0, 0]), C = variant(A, 'C', [0, 0, -0.4]);
  const T1 = 8, T2 = 20;
  const soloA = await soloRun(device, withCloth(base, [A]), A.id, T2);
  const soloB = await soloRun(device, withCloth(base, [B]), 'B', T1);
  const soloC = await soloRun(device, withCloth(base, [C]), 'C', T2);
  const system = await ClothSystem.create(device, withCloth(base, [A, B]), { liveOptimizations: true, statusInterval: 1 });
  const seen = { A: new Map<number, ReturnType<typeof poseOf>>(), B: new Map<number, ReturnType<typeof poseOf>>(), C: new Map<number, ReturnType<typeof poseOf>>() };
  const record = (surfaces: readonly ClothSurfacePublication[]) => {
    for (const [key, id] of [['A', A.id], ['B', 'B'], ['C', 'C']] as const) if (surfaces.some(s => s.documentId === id)) { const p = poseOf(surfaces, id); seen[key].set(p.tick, p); }
  };
  try {
    const batch = system.contactFor(A.id)!.batchSlot?.batch;
    assert.ok(batch, 'A and B are batched');
    assert.equal(system.contactFor('B')!.batchSlot?.batch, batch);
    for (let k = 1; k <= T1; k++) record((await system.capture([k * CLOTH_SCENE_STEP_S]))[0]!);
    // B is edited (its Newton caps: another structure, rebuilt alone from its live pose) and C is added.
    const newton = { ...CLOTH_NEWTON_SCENE_DEFAULTS, ...B.solver?.newton };
    const edited: ClothDocument = { ...B, solver: { ...B.solver, newton: { ...newton, iterations: newton.iterations + 1 } } };
    system.adopt(withCloth(base, [A, edited, C]));
    await system.settled();
    assert.equal(system.failure, undefined, system.failure?.message);
    assert.ok(system.contactFor('B')!.batchSlot && system.contactFor('B')!.batchSlot!.batch !== batch, 'the edited B runs in another batch');
    assert.equal(system.contactFor('C')!.batchSlot?.batch, batch, 'C joins A in the batch');
    assert.equal(system.contactFor(A.id)!.batchSlot?.batch, batch);
    // The clock: C catches up from tick 0 alone (A waits, masked out), then all step together.
    for (let k = 1; k <= T2; k++) {
      const surfaces = (await system.capture([k * CLOTH_SCENE_STEP_S]))[0]!;
      assert.equal(system.failure, undefined, JSON.stringify(system.failure));
      record(surfaces);
    }
  } finally { system.destroy(); }
  for (let t = 1; t <= T2; t++) {
    const a = seen.A.get(t);
    assert.ok(a, `A tick ${t} seen`);
    assert.deepEqual(a.positions, soloA.get(t)!.positions, `A tick ${t}: positions`);
    assert.deepEqual(a.velocities, soloA.get(t)!.velocities, `A tick ${t}: velocities`);
    const c = seen.C.get(t);
    if (c) { assert.deepEqual(c.positions, soloC.get(t)!.positions, `C tick ${t}: positions`); assert.deepEqual(c.velocities, soloC.get(t)!.velocities, `C tick ${t}: velocities`); }
  }
  for (let t = 1; t <= T1; t++) assert.deepEqual(seen.B.get(t)!.positions, soloB.get(t)!.positions, `B tick ${t} (batched, before the edit): positions`);
  assert.ok([...seen.C.keys()].filter(t => t <= T2).length >= T2 - T1, 'C was compared over its catch-up and after');
}));

test('GPU batching: a batch document reaches the certified fail-safe while its batch-mate, which does not, stays bit-identical to its solo run', { skip: !gpu }, async () => withDevice(async device => {
  const base = bridson2002SceneDescription(bridson2002RotatingSphere({ nodesAcross: 32 }));
  // A falls on the spinning sphere (the scene's fail-safe case, tick 41); B is thrown up first, fast enough to be still
  // clear of the sphere when A fails safe and over the ticks after (thrown at 4 m/s it lands first and fails safe at 40).
  const A = base.cloth![0]!, B = variant(A, 'B', [0, 8, 0]), TICKS = 90, AFTER = 4;
  const system = await ClothSystem.create(device, withCloth(base, [A, B]), { liveOptimizations: true, statusInterval: 1 });
  const seen: { a: ReturnType<typeof poseOf>; b: ReturnType<typeof poseOf> }[] = [];
  let entered = -1, bStatus = 0;
  try {
    const batch = system.contactFor(A.id)!.batchSlot?.batch;
    assert.ok(batch && system.contactFor('B')!.batchSlot?.batch === batch, 'A and B are batched');
    for (let k = 1; k <= TICKS && (entered < 0 || k <= entered + AFTER); k++) {
      const surfaces = (await system.capture([k * CLOTH_SCENE_STEP_S]))[0]!;
      assert.equal(system.failure, undefined, system.failure?.message);
      seen.push({ a: poseOf(surfaces, A.id), b: poseOf(surfaces, 'B') });
      const ca = await system.contactFor(A.id)!.readCounters(), cb = await system.contactFor('B')!.readCounters();
      bStatus |= cb.status;
      if (entered < 0 && ca.failSafeEntries > 0) {
        entered = k;
        assert.equal(cb.failSafeEntries, 0, 'B does not enter the fail-safe that step');
      }
    }
  } finally { system.destroy(); }
  assert.ok(entered > 0, `A reaches the certified fail-safe within ${TICKS} ticks`);
  assert.equal(bStatus & OGC_STATUS.failSafe, 0, 'B never reaches the fail-safe over the run');
  const ticks = seen.length;
  const soloA = await soloRun(device, withCloth(base, [A]), A.id, ticks), soloB = await soloRun(device, withCloth(base, [B]), 'B', ticks);
  for (const { a, b } of seen) {
    assert.deepEqual(a.positions, soloA.get(a.tick)!.positions, `A tick ${a.tick}: positions`);
    assert.deepEqual(b.positions, soloB.get(b.tick)!.positions, `B tick ${b.tick}: positions`);
    assert.deepEqual(b.velocities, soloB.get(b.tick)!.velocities, `B tick ${b.tick}: velocities`);
  }
  console.log(`fail-safe isolation: A entered the fail-safe at tick ${entered}; ${ticks} ticks compared`);
}));
