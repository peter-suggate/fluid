/**
 * The cloth's external terms (lib/cloth/external-wgsl.ts) on the GPU solver, each against its closed form (GPU; skips
 * without WEBGPU_NODE_MODULE):
 * - a sheet hanging from two moving frames by attachments follows them, and the frames carry exactly its weight
 *   (the summed reaction impulse is M g dt once it has settled); a saved and reloaded state keeps the attachments;
 * - a sheet dropped on a frame's sphere comes to rest on it outside the shape, the sphere carries its weight, and the
 *   contact's onset restarted the BDF2 history;
 * - normal drag carries a free sheet with a uniform stream along s(t) = s0 / (1 + s0 (c/m) t) (c/m is uniform on a
 *   uniform sheet), and buoyancy equal to the weight holds a wet sheet still;
 * - a light dynamic box (60 g, far past the explicit penalty's stability bound kc dt^2 n / m < 4) dropped on a sheet held
 *   at its corners settles on it, the harness stepping the box as Box3D does (v += g dt + J / m) from the cloth's
 *   reaction: it never rises above its release height (no energy from the coupling), no sheet vertex enters it, and
 *   it rests on the sagging sheet; and the joint Newton step's own checks: the corners carry box and sheet within 5%
 *   and the box's step lands on the pose the cloth solved for (block Gauss-Seidel, one body Newton step a cloth
 *   iteration, failed both: corners 2.6x the load at 16 iterations, 1.6x at 64, pose 1-5 mm apart);
 * - lagged friction (IPC's, the scene solids' model): a sheet on a flat frame box under gravity tilted by theta holds
 *   below the friction angle (tan theta < mu: it creeps under eps_v, and the box carries its downhill weight) and above
 *   it slides at the analytic a = g (sin theta - mu cos theta), the box taking mu N;
 * - invalid frames, vertices and settings fail explicitly, and dynamic bodies on a cloth past one PCG patch.
 */
import assert from 'node:assert/strict';
import test from 'node:test';
import { pathToFileURL } from 'node:url';
import { createProcessRetainedDawnGPU } from '../lib/harness/node-dawn-provider';
import { requiredFluidDeviceLimits } from '../lib/core/webgpu-device-limits';
import { clothGridData } from '../lib/cloth/grid';
import { prepareClothTopology } from '../lib/cloth/topology';
import type { ClothMaterial, ClothTopologyData, ClothVector } from '../lib/cloth/types';
import { buildClothSolverModel } from '../lib/cloth/oracle';
import { CLOTH_EXT_CUTS, CLOTH_EXT_FRAME, CLOTH_EXT_FRAME_RECORDS } from '../lib/cloth/external-wgsl';
import { ClothGPUSolver, type ClothExternalFrame, type ClothExternalVertex, type ClothFrameReaction } from '../lib/cloth/gpu-solver';
import { CLOTH_NEWTON_SCENE_DEFAULTS } from '../lib/cloth/newton-defaults';
import { clothSampledShape } from '../lib/cloth/coupling';
import { registerSampledBoxFixture } from '../lib/cloth/sampled-box-fixture';
import type { SolidBoxCut } from '../lib/core/solid-cuts';

const gpu = !!process.env.WEBGPU_NODE_MODULE;
const DT = 1 / 60, G = 9.81;
const net: ClothMaterial = { id: 'net', arealDensity_kg_m2: 0.2, stretchWarp_N_m: 400, stretchWeft_N_m: 400, shear_N_m: 40, poisson: 0.3,
  compressionRatio: 0.05, bending_N_m: 2e-5, damping_s: 0.002, thickness_m: 5e-4, strainLimit: 0.05 };
const IDENTITY = [0, 0, 0, 1] as const;

async function withDevice(run: (device: GPUDevice) => Promise<void>) {
  const dawn = await import(pathToFileURL(process.env.WEBGPU_NODE_MODULE!).href);
  Object.assign(globalThis, dawn.globals);
  const adapter = await createProcessRetainedDawnGPU(dawn, [`backend=${process.env.FLUID_WEBGPU_BACKEND ?? 'metal'}`]).requestAdapter();
  assert.ok(adapter);
  const device = await adapter.requestDevice({ requiredFeatures: adapter.features.has('subgroups') ? ['subgroups'] : [], requiredLimits: requiredFluidDeviceLimits(adapter.limits) });
  const errors: string[] = [];
  device.addEventListener('uncapturederror', (e: Event) => { e.preventDefault(); const m = (e as GPUUncapturedErrorEvent).error.message; if (!errors.length) console.error(m); errors.push(m); });
  try { await run(device); await device.queue.onSubmittedWorkDone(); assert.deepEqual(errors, []); }
  finally { device.destroy(); }
}

async function solverFor(device: GPUDevice, data: ClothTopologyData, gravity: ClothVector, origin: ClothVector, sampledSlots?: number[]) {
  const model = buildClothSolverModel(prepareClothTopology(data, [net]), [net], []);
  const solver = await ClothGPUSolver.create(device, model, { dt_s: DT, gravity_m_s2: gravity, integrator: 'bdf2', newton: { ...CLOTH_NEWTON_SCENE_DEFAULTS, iterations: 16 },
    origin_m: origin, external: { kc_N_m: 2000, radius_m: 2e-3, ...(sampledSlots ? { sampledSlots } : {}) } });
  const mass = Array.from(model.topology.mass_kg).reduce((a, b) => a + b, 0);
  return { solver, model, mass };
}

/** One step with `frames`, returning the frames' reactions. */
async function step(device: GPUDevice, solver: ClothGPUSolver, frames: ClothExternalFrame[], beginning: number[] = []): Promise<ClothFrameReaction[]> {
  solver.setExternalFrames(frames, beginning);
  const staging = device.createBuffer({ size: solver.frameTableBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = device.createCommandEncoder();
  solver.encodeSteps(encoder, 1);
  solver.encodeFrameReactions(encoder, staging);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const out = solver.decodeFrameReactions(staging.getMappedRange().slice(0), frames.length);
  staging.unmap(); staging.destroy();
  return out;
}

const frameAt = (start: ClothVector, velocity: ClothVector, shape: ClothExternalFrame['shape'] = { kind: 'sphere', radius_m: 0.01 }, contact = false): ClothExternalFrame => ({
  shape, contact, start: { position_m: start, orientation: IDENTITY },
  end: { position_m: [start[0] + velocity[0] * DT, start[1] + velocity[1] * DT, start[2] + velocity[2] * DT], orientation: IDENTITY } });

const centroid = (x: Float64Array) => { const c = [0, 0, 0]; for (let i = 0; i < x.length; i++) c[i % 3]! += 3 * x[i]! / x.length; return c; };

test('a sheet hung from two moving frames follows them, the frames carry its weight, and a reload keeps the attachments', { skip: !gpu }, async () => {
  await withDevice(async device => {
    const n = 10, data = clothGridData({ columns: n, rows: n, width_m: 0.3, height_m: 0.3, origin_m: [-0.15, 1, -0.15] });
    const { solver, mass } = await solverFor(device, data, [0, -G, 0], [0, 1, 0]);
    const corners = [0, n - 1];
    const vertices: (ClothExternalVertex | undefined)[] = Array.from({ length: n * n }, (_, v) => corners.includes(v) ? { frame: corners.indexOf(v), weight: 1 } : undefined);
    solver.setExternalVertices(vertices);
    const velocity: ClothVector = [0.2, 0, 0];
    // The frames sit 5 cm above the corners: each attachment begins where its vertex is, so the corners hang 5 cm below.
    let p = [[-0.15, 1.05, -0.15], [0.15, 1.05, -0.15]] as ClothVector[];
    const sums: number[] = [], xs: number[] = [];
    for (let s = 0; s < 300; s++) {
      if (s === 200) { const saved = await solver.readState(); solver.uploadState(saved.positions_m, saved.velocities_m_s, saved.solverState); }
      const frames = p.map(q => frameAt(q, s < 120 ? [0, 0, 0] : velocity));
      const r = await step(device, solver, frames);
      p = frames.map(f => f.end.position_m);
      if (s >= 100 && s < 120) sums.push(r[0]!.linear_N_s[1] + r[1]!.linear_N_s[1]);
      if (s >= 260) xs.push(r[0]!.linear_N_s[0] + r[1]!.linear_N_s[0]);
    }
    const mean = sums.reduce((a, b) => a + b, 0) / sums.length;
    // The cloth pulls its frames down by its weight.
    assert.ok(Math.abs(mean / (-mass * G * DT) - 1) < 0.03, `frames carry ${(-mean / DT).toFixed(4)} N of the sheet's ${(mass * G).toFixed(4)} N weight`);
    // In steady translation the frames pull with no net horizontal force (the sheet's x momentum is constant).
    const fx = xs.reduce((a, b) => a + b, 0) / xs.length / DT;
    assert.ok(Math.abs(fx) < 0.05 * mass * G, `horizontal pull ${fx.toFixed(4)} N in steady translation`);
    const state = await solver.readState(), v = centroid(state.velocities_m_s), c = centroid(state.positions_m);
    assert.ok(Math.abs(v[0]! - 0.2) < 0.01, `the sheet follows at ${v[0]!.toFixed(4)} m/s`);
    // Still hanging after the reload: the corners are at the frames, the sheet below them.
    for (const [k, vtx] of corners.entries()) for (let a = 0; a < 3; a++) assert.ok(Math.abs(state.positions_m[3 * vtx + a]! - p[k]![a]! + (a === 1 ? 0.05 : 0)) < 0.01, `corner ${vtx} at its anchor below its frame`);
    assert.ok(c[1]! < 1 - 0.05, `the sheet hangs below its frames (centroid y ${c[1]!.toFixed(3)})`);
    assert.equal((await solver.readStatus()).status, 0);
    solver.destroy();
  });
});

test('a sheet dropped on a frame box rests on it and the box carries its weight; on a sphere it stays outside, and the onset restarts BDF2', { skip: !gpu }, async () => {
  await withDevice(async device => {
    const n = 14, data = clothGridData({ columns: n, rows: n, width_m: 0.3, height_m: 0.3, origin_m: [-0.15, 0.15, -0.15] });
    // A flat top holds the sheet still (frictionless contact: a sphere's crown is an unstable rest).
    {
      const { solver, mass } = await solverFor(device, data, [0, -G, 0], [0, 0.15, 0]);
      solver.setExternalVertices(Array.from({ length: n * n }, () => undefined));
      const top = 0.05, box = frameAt([0, 0, 0], [0, 0, 0], { kind: 'box', halfExtents_m: [0.25, top, 0.25] }, true);
      const sums: number[] = [];
      for (let s = 0; s < 150; s++) {
        const r = await step(device, solver, [box]);
        if (s >= 120) sums.push(r[0]!.linear_N_s[1]);
      }
      const mean = sums.reduce((a, b) => a + b, 0) / sums.length;
      assert.ok(Math.abs(mean / (-mass * G * DT) - 1) < 0.03, `the box carries ${(-mean / DT).toFixed(4)} N of ${(mass * G).toFixed(4)} N`);
      const x = (await solver.readState()).positions_m;
      for (let v = 0; v < n * n; v++) {
        const y = x[3 * v + 1]! - top;
        assert.ok(y > 1.9e-3 && y < 2.001e-3, `vertex ${v} rests within the contact radius above the top (${(1000 * y).toFixed(3)} mm)`);
      }
      const status = await solver.readStatus();
      assert.equal(status.status, 0);
      assert.ok(status.restarts >= 1, `the contact onset restarted BDF2 (${status.restarts})`);
      solver.destroy();
    }
    {
      const { solver } = await solverFor(device, data, [0, -G, 0], [0, 0.15, 0]);
      solver.setExternalVertices(Array.from({ length: n * n }, () => undefined));
      const R = 0.08, ball = frameAt([0.02, 0, 0.01], [0, 0, 0], { kind: 'sphere', radius_m: R }, true);
      let least = Infinity;
      for (let s = 0; s < 45; s++) {
        await step(device, solver, [ball]);
        const x = (await solver.readState()).positions_m;
        for (let v = 0; v < n * n; v++) least = Math.min(least, Math.hypot(x[3 * v]! - 0.02, x[3 * v + 1]!, x[3 * v + 2]! - 0.01) - R);
      }
      assert.ok(least > -1e-3 && least < 2e-3, `the sheet touches the sphere and stays outside it (least distance ${(1000 * least).toFixed(3)} mm)`);
      assert.equal((await solver.readStatus()).status, 0);
      solver.destroy();
    }
  });
});

test('normal drag carries a free sheet with the stream as s0 / (1 + s0 (c/m) t), and buoyancy equal to its weight holds it', { skip: !gpu }, async () => {
  await withDevice(async device => {
    const n = 8, data = clothGridData({ columns: n, rows: n, width_m: 0.2, height_m: 0.2, origin_m: [0, 0.4, -0.1], warp: [0, 1, 0], weft: [0, 0, 1] });
    const u = 0.5, C = 0.001, rhoW = 1000;
    for (const mode of ['drag', 'buoyancy'] as const) {
      const { solver, model } = await solverFor(device, data, mode === 'drag' ? [0, 0, 0] : [0, -G, 0], [0, 0.5, 0]);
      // A vertex's area is its mass over the areal density: c = rho_w C A_v / 2.
      solver.setExternalVertices(Array.from({ length: n * n }, (_, v) => {
        const m = model.topology.mass_kg[v]!;
        return mode === 'drag' ? { normalDrag: rhoW * C * (m / net.arealDensity_kg_m2) / 2 } : { buoyancy_N: m * G };
      }));
      const fluid = new Float32Array(4 * solver.tables.stride);
      for (let v = 0; v < n * n; v++) fluid.set([mode === 'drag' ? u : 0, 0, 0, 1], 4 * v);
      device.queue.writeBuffer(solver.externalFluid.buffer, solver.externalFluid.offset!, fluid);
      const T = 60;
      for (let s = 0; s < T; s++) await step(device, solver, []);
      const v = centroid((await solver.readState()).velocities_m_s);
      if (mode === 'drag') {
        const k = rhoW * C / (2 * net.arealDensity_kg_m2), s = u / (1 + u * k * T * DT);
        assert.ok(Math.abs(v[0]! - (u - s)) < 0.02 * (u - s), `drag speed ${v[0]!.toFixed(5)} m/s against ${(u - s).toFixed(5)}`);
        assert.ok(Math.abs(v[1]!) < 1e-4 && Math.abs(v[2]!) < 1e-4);
      } else assert.ok(Math.hypot(...v) < 1e-4, `a neutrally buoyant sheet stays put (${Math.hypot(...v).toExponential(2)} m/s)`);
      solver.destroy();
    }
  });
});

/** The light box's drop: the harness steps the box as Box3D does from the cloth's reactions for 150 steps. */
/** The distance from p to the triangle abc (Ericson, Real-Time Collision Detection 5.1.5). */
function pointTriangle(p: number[], a: number[], b: number[], c: number[]) {
  const sub = (u: number[], v: number[]) => u.map((x, i) => x - v[i]!), dot = (u: number[], v: number[]) => u[0]! * v[0]! + u[1]! * v[1]! + u[2]! * v[2]!;
  const at = (q: number[]) => Math.hypot(...sub(p, q)), lerp = (u: number[], v: number[], t: number) => u.map((x, i) => x + t * (v[i]! - x));
  const ab = sub(b, a), ac = sub(c, a), ap = sub(p, a), d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0) return at(a);
  const bp = sub(p, b), d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3) return at(b);
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) return at(lerp(a, b, d1 / (d1 - d3)));
  const cp = sub(p, c), d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6) return at(c);
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) return at(lerp(a, c, d2 / (d2 - d6)));
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) return at(lerp(b, c, (d4 - d3) / ((d4 - d3) + (d5 - d6))));
  const den = 1 / (va + vb + vc), v = vb * den, w = vc * den;
  return at(a.map((x, i) => x + ab[i]! * v + ac[i]! * w));
}

test('a ball smaller than the sheet\'s cells, pushed into it between vertices, lifts it: no face enters the ball (body contact on faces, not vertices alone)', { skip: !gpu }, async () => {
  // Duck Net's failure: a 6 cm net cell around a 3 cm duck. Under vertex-only contact the faces cut 1-2 cm into the
  // duck and the player's sideways carry pushed it through the netting in about three steps.
  await withDevice(async device => {
    const n = 6, data = clothGridData({ columns: n, rows: n, width_m: 0.3, height_m: 0.3, origin_m: [-0.15, 0.15, -0.15] });
    const { solver } = await solverFor(device, data, [0, 0, 0], [0, 0.15, 0]);
    const corners = [0, n - 1, n * (n - 1), n * n - 1];
    solver.setExternalVertices(Array.from({ length: n * n }, (_, v) => corners.includes(v) ? { frame: corners.indexOf(v), weight: 1 } : undefined));
    const cornerFrames = corners.map(v => frameAt([data.restPositions_m[3 * v]!, data.restPositions_m[3 * v + 1]!, data.restPositions_m[3 * v + 2]!], [0, 0, 0], { kind: 'none' }));
    // The ball (radius 2 cm) under the middle cell, 4.2 cm from its nearest vertex: rising 0.5 m/s for 0.1 s, then held.
    const R = 0.02, c = [0.004, 0.15 - 0.03, 0.006], tri = data.triangles;
    let least = Infinity, crossed = false;
    for (let s = 0; s < 40; s++) {
      const v: ClothVector = [0, s < 6 ? 0.5 : 0, 0];
      await step(device, solver, [...cornerFrames, frameAt([c[0]!, c[1]!, c[2]!], v, { kind: 'sphere', radius_m: R }, true)]);
      c[1] = c[1]! + v[1] * DT;
      const x = (await solver.readState()).positions_m, P = (i: number) => [x[3 * i]!, x[3 * i + 1]!, x[3 * i + 2]!];
      for (let f = 0; f < tri.length / 3; f++) least = Math.min(least, pointTriangle(c, P(tri[3 * f]!), P(tri[3 * f + 1]!), P(tri[3 * f + 2]!)) - R);
      // The sheet's middle (the mean of the middle cell's vertices) stays above the ball's centre.
      const mid = [2 * n + 2, 2 * n + 3, 3 * n + 2, 3 * n + 3].reduce((a, i) => a + x[3 * i + 1]! / 4, 0);
      if (mid < c[1]!) crossed = true;
    }
    console.log('ball', JSON.stringify({ least_mm: +(1000 * least).toFixed(2), crossed }));
    assert.ok(!crossed, 'the ball stays under the sheet');
    assert.ok(least > -2e-3, `no face enters the ball past the penalty's overlap (least distance ${(1000 * least).toFixed(2)} mm)`);
    assert.equal((await solver.readStatus()).status, 0);
    solver.destroy();
  });
});

async function lightBoxDrop(device: GPUDevice, sampled = false) {
  const n = 14, data = clothGridData({ columns: n, rows: n, width_m: 0.3, height_m: 0.3, origin_m: [-0.15, 0.15, -0.15] });
  const m = 0.06, half: ClothVector = [0.04, 0.03, 0.04], I: ClothVector = [m * (half[1] ** 2 + half[2] ** 2) / 3, m * (half[0] ** 2 + half[2] ** 2) / 3, m * (half[0] ** 2 + half[1] ** 2) / 3];
  // The same box as a sampled-volume body: the fluid's collision grid at 2.5 mm.
  const fixture = sampled ? registerSampledBoxFixture('cloth-light-box', half, 0.005, 0.02, 0.01) : undefined;
  const shape: ClothExternalFrame['shape'] = fixture ? clothSampledShape(fixture.spec) : { kind: 'box', halfExtents_m: half };
  const { solver, mass: sheet } = await solverFor(device, data, [0, -G, 0], [0, 0.15, 0], fixture ? [(shape as { slot: number }).slot] : undefined);
  const corners = [0, n - 1, n * (n - 1), n * n - 1];
  solver.setExternalVertices(Array.from({ length: n * n }, (_, v) => corners.includes(v) ? { frame: corners.indexOf(v), weight: 1 } : undefined));
  const cornerFrames = corners.map(v => frameAt([data.restPositions_m[3 * v]!, data.restPositions_m[3 * v + 1]! + 0.01, data.restPositions_m[3 * v + 2]!], [0, 0, 0], { kind: 'none' }));
  let p: ClothVector = [0.01, 0.15 + half[1] + 0.02, -0.005], v: ClothVector = [0, 0, 0];
  const R = CLOTH_EXT_FRAME_RECORDS, F = CLOTH_EXT_FRAME, sums: number[] = [];
  let highest = -Infinity, deepest = Infinity, mismatch = 0, contact = -1;
  const speeds: number[] = [];
  for (let s = 0; s < 150; s++) {
    const predicted: ClothVector = [p[0] + v[0] * DT, p[1] + (v[1] - G * DT) * DT, p[2] + v[2] * DT];
    const box: ClothExternalFrame = { shape, contact: true, body: { mass_kg: m, inertia_kg_m2: I },
      start: { position_m: p, orientation: IDENTITY }, end: { position_m: predicted, orientation: IDENTITY } };
    solver.setExternalFrames([...cornerFrames, box]);
    const staging = device.createBuffer({ size: solver.frameTableBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder();
    solver.encodeSteps(encoder, 1); solver.encodeFrameReactions(encoder, staging);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const table = staging.getMappedRange().slice(0);
    staging.unmap(); staging.destroy();
    const r = solver.decodeFrameReactions(table, 5), J = r[4]!.linear_N_s, f = new Float32Array(table);
    // Box3D's step: the reaction impulse and gravity, then the position (symplectic Euler).
    v = [v[0] + J[0] / m, v[1] - G * DT + J[1] / m, v[2] + J[2] / m];
    p = [p[0] + v[0] * DT, p[1] + v[1] * DT, p[2] + v[2] * DT];
    // The cloth's solved end pose (cloth-local, origin y 0.15) is that step's.
    const solved = [0, 1, 2].map(a => f[4 * (R * 4 + F.end) + a]! + (a === 1 ? 0.15 : 0));
    mismatch = Math.max(mismatch, Math.hypot(...solved.map((c, a) => c - p[a]!)));
    if (contact < 0 && Math.hypot(...J) > 0) contact = s;
    if (contact >= 0 && s > contact + 3) highest = Math.max(highest, p[1]);
    // The sheet's vertices under the box's footprint stay below its bottom face (the box turns by a few mrad at most).
    const x = await solver.readPositions();
    for (let i = 0; i < x.length / 3; i++) if (Math.abs(x[3 * i]! - p[0]) < half[0] - 2e-3 && Math.abs(x[3 * i + 2]! - p[2]) < half[2] - 2e-3)
      deepest = Math.min(deepest, p[1] - half[1] - x[3 * i + 1]!);
    if (s >= 120) { sums.push(r.slice(0, 4).reduce((a, x) => a + x.linear_N_s[1], 0)); speeds.push(Math.hypot(...v)); }
  }
  const status = (await solver.readStatus()).status;
  solver.destroy();
  const mean = -sums.reduce((a, b) => a + b, 0) / sums.length / DT;
  return { p, half, contact, highest, deepest, mismatch, speeds, mean, weight: (m + sheet) * G, status };
}

test('a light dynamic box dropped on a sheet held at its corners settles on it without gaining energy or entering it', { skip: !gpu }, async () => {
  await withDevice(async device => {
    const { p, half, contact, highest, deepest, speeds, status } = await lightBoxDrop(device);
    assert.ok(contact > 0, 'the box reaches the sheet');
    assert.ok(highest < 0.15 + half[1] + 0.02, `the box never rises to its release height (highest centre ${highest.toFixed(4)} m)`);
    assert.ok(deepest > -1e-3, `no sheet vertex enters the box (deepest ${(1000 * deepest).toFixed(2)} mm past its bottom face)`);
    assert.ok(p[1] - half[1] < 0.15 && p[1] - half[1] > 0.15 - 0.1, `the box rests on the sagging sheet (bottom at y ${(p[1] - half[1]).toFixed(4)})`);
    const settled = speeds.reduce((a, b) => a + b, 0) / speeds.length;
    assert.ok(settled < 0.08, `the box settles (mean speed ${settled.toFixed(4)} m/s over the last 30 steps)`);
    assert.equal(status, 0);
  });
});

test('the light box: corners carry box and sheet, and the box lands on the pose the cloth solved for', { skip: !gpu }, async t => {
  await withDevice(async device => {
    const { mismatch, mean, weight } = await lightBoxDrop(device);
    t.diagnostic(`corners carry ${(mean / weight).toFixed(4)} x box and sheet; solved pose ${(1000 * mismatch).toFixed(4)} mm from the box's step`);
    assert.ok(Math.abs(mean / weight - 1) < 0.05, `the corners carry ${mean.toFixed(4)} N of box and sheet ${weight.toFixed(4)} N`);
    assert.ok(mismatch < 2e-4, `the cloth's solved pose is the box's own step (${(1000 * mismatch).toFixed(3)} mm apart)`);
  });
});

/** A sheet dropped on a box (`shape`, optional cuts) for 150 steps: its rest positions and the weight the box carries. */
async function sheetOnBox(device: GPUDevice, shape: ClothExternalFrame['shape'], cuts: SolidBoxCut[] = [], sampledSlots?: number[]) {
  const n = 14, data = clothGridData({ columns: n, rows: n, width_m: 0.3, height_m: 0.3, origin_m: [-0.15, 0.15, -0.15] });
  const { solver, mass } = await solverFor(device, data, [0, -G, 0], [0, 0.15, 0], sampledSlots);
  solver.setExternalVertices(Array.from({ length: n * n }, () => undefined));
  const box: ClothExternalFrame = { ...frameAt([0, 0, 0], [0, 0, 0], shape, true), ...(cuts.length ? { cuts } : {}) };
  const sums: number[] = [];
  for (let s = 0; s < 150; s++) {
    const r = await step(device, solver, [box]);
    if (s >= 120) sums.push(r[0]!.linear_N_s[1]);
  }
  const x = (await solver.readState()).positions_m, status = (await solver.readStatus()).status;
  solver.destroy();
  return { x, carried: -sums.reduce((a, b) => a + b, 0) / sums.length / DT, weight: mass * G, status, n };
}

test('a sheet on a sampled-volume box rests as on the analytic box within the grid cell, and a body cut opens the sampled surface', { skip: !gpu }, async t => {
  await withDevice(async device => {
    const half: ClothVector = [0.25, 0.05, 0.25], { spec, geometry } = registerSampledBoxFixture('cloth-rest-box', half, 0.01, 0.04, 0.02);
    const shape = clothSampledShape(spec), slots = [(shape as { slot: number }).slot], g = geometry.cell_m;
    const analytic = await sheetOnBox(device, { kind: 'box', halfExtents_m: half });
    const sampled = await sheetOnBox(device, shape, [], slots);
    assert.equal(sampled.status, 0);
    let worst = 0;
    for (let v = 0; v < sampled.n ** 2; v++) for (let a = 0; a < 3; a++) worst = Math.max(worst, Math.abs(sampled.x[3 * v + a]! - analytic.x[3 * v + a]!));
    assert.ok(worst < g, `the sheet rests within the grid cell of the analytic rest (${(1000 * worst).toFixed(3)} mm, cell ${(1000 * g).toFixed(1)} mm)`);
    assert.ok(Math.abs(sampled.carried / sampled.weight - 1) < 0.03, `the sampled box carries ${sampled.carried.toFixed(4)} N of ${sampled.weight.toFixed(4)} N`);
    // A cut takes a 2 cm deep, 10 cm wide pit out of the top (floor y 0.03): the sheet sags into it and stays out of it,
    // and rests on the top either side (a symmetric pit: frictionless contact has no net sideways push).
    const floor = 0.03, cut: SolidBoxCut = { center_m: { x: 0, y: half[1], z: 0 }, halfExtents_m: { x: 0.05, y: half[1] - floor, z: 0.3 }, orientation: { x: 0, y: 0, z: 0, w: 1 } };
    const opened = await sheetOnBox(device, shape, [cut], slots);
    assert.equal(opened.status, 0);
    let high = Infinity, low = Infinity;
    for (let v = 0; v < opened.n ** 2; v++) {
      const x = opened.x[3 * v]!, y = opened.x[3 * v + 1]!;
      if (Math.abs(x) > 0.1) high = Math.min(high, y - half[1]);
      if (Math.abs(x) < 0.02) low = Math.min(low, y - floor);
    }
    t.diagnostic(`sampled rest ${(1000 * worst).toFixed(3)} mm from the analytic rest (cell ${(1000 * g).toFixed(1)} mm); carries ${(sampled.carried / sampled.weight).toFixed(4)} x; cut pit: sides ${(1000 * high).toFixed(3)} mm, floor ${(1000 * low).toFixed(3)} mm`);
    assert.ok(Math.abs(high - 2e-3) < g, `either side rests on the top (${(1000 * high).toFixed(3)} mm above it)`);
    assert.ok(low < 0.5 * (half[1] - floor) && low > 1e-3 - g, `the sheet sags into the pit and rests outside its floor (${(1000 * low).toFixed(3)} mm above it)`);
  });
});

test('a light dynamic sampled-volume box on the sheet: corners carry box and sheet, and the box lands on the pose the cloth solved for', { skip: !gpu }, async t => {
  await withDevice(async device => {
    const { p, half, contact, highest, deepest, mismatch, mean, weight, status } = await lightBoxDrop(device, true);
    t.diagnostic(`corners carry ${(mean / weight).toFixed(4)} x box and sheet; solved pose ${(1000 * mismatch).toFixed(4)} mm from the box's step`);
    assert.equal(status, 0);
    assert.ok(contact > 0 && highest < 0.15 + half[1] + 0.02, `the box reaches the sheet and never rises to its release height (${highest.toFixed(4)} m)`);
    assert.ok(deepest > -1e-3, `no sheet vertex enters the box (deepest ${(1000 * deepest).toFixed(2)} mm past its bottom face)`);
    assert.ok(p[1] - half[1] < 0.15, 'the box rests on the sagging sheet');
    assert.ok(Math.abs(mean / weight - 1) < 0.05, `the corners carry ${mean.toFixed(4)} N of box and sheet ${weight.toFixed(4)} N`);
    assert.ok(mismatch < 2e-4, `the cloth's solved pose is the box's own step (${(1000 * mismatch).toFixed(3)} mm apart)`);
  });
});

/** A sheet laid at rest height on a wide flat frame box (friction `mu`) under gravity tilted by atan(tanTheta) along +x:
 * its centroid's x at every step and the box's reactions (the incline as a rotated gravity: the box stays flat). */
async function sheetOnIncline(device: GPUDevice, tanTheta: number, mu: number, steps: number) {
  const n = 14, top = 0.05, r = 2e-3, th = Math.atan(tanTheta);
  const data = clothGridData({ columns: n, rows: n, width_m: 0.3, height_m: 0.3, origin_m: [-1.3, top + r, -0.15] });
  const { solver, mass } = await solverFor(device, data, [G * Math.sin(th), -G * Math.cos(th), 0], [-1.15, top, 0]);
  solver.setExternalVertices(Array.from({ length: n * n }, () => undefined));
  const box: ClothExternalFrame = { ...frameAt([0, 0, 0], [0, 0, 0], { kind: 'box', halfExtents_m: [1.5, top, 0.25] }, true), friction: mu };
  const xs: number[] = [], reactions: ClothVector[] = [];
  for (let s = 0; s < steps; s++) {
    const out = await step(device, solver, [box]);
    reactions.push(out[0]!.linear_N_s as ClothVector);
    xs.push(centroid((await solver.readState()).positions_m)[0]!);
  }
  const status = (await solver.readStatus()).status;
  solver.destroy();
  return { xs, reactions, mass, th, status };
}
const meanAxis = (rs: ClothVector[], a: number) => rs.reduce((s, x) => s + x[a]!, 0) / rs.length;

test('lagged body friction: a sheet on a tilted box holds below the friction angle and slides at g (sin - mu cos) above it', { skip: !gpu }, async t => {
  await withDevice(async device => {
    const mu = 0.5;
    {
      // tan theta 0.3 < mu: static. Under eps_v the friction is f1(|u|) mu lambda with f1 rising to 1 at eps_v dt, so the
      // sheet holds at a creep of (1 - sqrt(1 - tan theta / mu)) eps_v (0.37 mm/s).
      const { xs, reactions, mass, th, status } = await sheetOnIncline(device, 0.3, mu, 90);
      const creep = (xs[89]! - xs[59]!) / (30 * DT), carried = meanAxis(reactions.slice(60), 0) / DT, weight = mass * G * Math.sin(th);
      t.diagnostic(`hold: creep ${(1000 * creep).toFixed(4)} mm/s; the box carries ${(carried / weight).toFixed(4)} x the downhill weight`);
      assert.ok(creep >= -1e-5 && creep < 1e-3, `below the friction angle the sheet holds (creeps ${(1000 * creep).toFixed(4)} mm/s, eps_v 1 mm/s)`);
      assert.ok(Math.abs(carried / weight - 1) < 0.03, `the box's friction carries the sheet's downhill weight (${carried.toFixed(6)} of ${weight.toFixed(6)} N)`);
      assert.equal(status, 0);
    }
    {
      // tan theta 0.6 > mu: it slides, at a constant acceleration (the second difference over 0.5 s spans).
      const { xs, reactions, mass, th, status } = await sheetOnIncline(device, 0.6, mu, 90);
      const span = 30 * DT, a = (xs[89]! - 2 * xs[59]! + xs[29]!) / (span * span), expected = G * (Math.sin(th) - mu * Math.cos(th));
      const drag = meanAxis(reactions.slice(60), 0) / DT, normal = mass * G * Math.cos(th);
      t.diagnostic(`slide: a ${a.toFixed(4)} of ${expected.toFixed(4)} m/s^2; the box takes ${(drag / (mu * normal)).toFixed(4)} x mu N`);
      assert.ok(Math.abs(a / expected - 1) < 0.03, `above the friction angle it slides at g (sin - mu cos) (${a.toFixed(4)} of ${expected.toFixed(4)} m/s^2)`);
      assert.ok(Math.abs(drag / (mu * normal) - 1) < 0.03, `the box takes mu N (${drag.toFixed(6)} of ${(mu * normal).toFixed(6)} N)`);
      assert.equal(status, 0);
    }
  });
});

test('external terms fail explicitly on invalid frames, vertices and solvers', { skip: !gpu }, async () => {
  await withDevice(async device => {
    const n = 4, data = clothGridData({ columns: n, rows: n, width_m: 0.1, height_m: 0.1, origin_m: [0, 0, 0] });
    const { solver } = await solverFor(device, data, [0, -G, 0], [0, 0, 0]);
    const none = Array.from({ length: n * n }, () => undefined);
    assert.throws(() => solver.setExternalVertices(none.slice(1)), /one entry per vertex/);
    assert.throws(() => solver.setExternalVertices(none.map((_, v) => v === 0 ? { frame: 99, weight: 1 } : undefined)), /not a frame slot/);
    assert.throws(() => solver.setExternalVertices(none.map((_, v) => v === 0 ? { frame: 0, weight: 0 } : undefined)), /weight/);
    solver.setExternalVertices(none.map((_, v) => v === 0 ? { frame: 0, weight: 1 } : undefined));
    assert.throws(() => solver.encodeSteps(device.createCommandEncoder(), 1), /setExternalFrames/);
    assert.throws(() => solver.setExternalFrames(Array.from({ length: 17 }, () => frameAt([0, 0, 0], [0, 0, 0]))), /at most 16/);
    assert.throws(() => solver.setExternalFrames([{ ...frameAt([0, 0, 0], [0, 0, 0]), shape: { kind: 'cup' } as never }]), /unknown shape kind/);
    assert.throws(() => solver.setExternalFrames([{ ...frameAt([0, 0, 0], [0, 0, 0]), friction: -0.1 }]), /friction must be finite and non-negative/);
    assert.throws(() => solver.setExternalFrames([{ ...frameAt([0, 0, 0], [0, 0, 0]), end: { position_m: [0, 0, 0], orientation: [0, 0, 0, 2] } }]), /unit quaternion/);
    // A sampled body the solver was not built with, a bad reach, too many cuts, a malformed cut.
    assert.throws(() => solver.setExternalFrames([frameAt([0, 0, 0], [0, 0, 0], { kind: 'sampled', slot: 0, reach_m: 0.1 }, true)]), /not in the solver's sampledSlots/);
    const cut: SolidBoxCut = { center_m: { x: 0, y: 0, z: 0 }, halfExtents_m: { x: 0.01, y: 0.01, z: 0.01 }, orientation: { x: 0, y: 0, z: 0, w: 1 } };
    assert.throws(() => solver.setExternalFrames([{ ...frameAt([0, 0, 0], [0, 0, 0]), cuts: Array.from({ length: CLOTH_EXT_CUTS + 1 }, () => cut) }]), /at most \d+ cuts/);
    assert.throws(() => solver.setExternalFrames([{ ...frameAt([0, 0, 0], [0, 0, 0]), cuts: [{ ...cut, halfExtents_m: { x: -1, y: 0.01, z: 0.01 } }] }]), /Invalid oriented solid box cut/);
    solver.destroy();
    {
      const fixture = registerSampledBoxFixture('cloth-fail-box', [0.02, 0.02, 0.02], 0.005, 0.02, 0.01), slot = (clothSampledShape(fixture.spec) as { slot: number }).slot;
      const { solver: s } = await solverFor(device, data, [0, -G, 0], [0, 0, 0], [slot]);
      s.setExternalVertices(none);
      assert.throws(() => s.setExternalFrames([frameAt([0, 0, 0], [0, 0, 0], { kind: 'sampled', slot, reach_m: 0 }, true)]), /reach must be positive/);
      s.setExternalFrames([frameAt([0, 0, 0], [0, 0, 0], { kind: 'sampled', slot, reach_m: 0.05 }, true)]);
      s.destroy();
      await assert.rejects(solverFor(device, data, [0, -G, 0], [0, 0, 0], [slot + 1000]), /no registered geometry/);
      await assert.rejects(solverFor(device, data, [0, -G, 0], [0, 0, 0], [-1]), /not a geometry slot/);
    }
    // The joint step sums a body's coupling inside the one-workgroup solve: past 256 vertices dynamic bodies fail.
    const wide = clothGridData({ columns: 17, rows: 17, width_m: 0.3, height_m: 0.3, origin_m: [0, 0, 0] });
    const { solver: big } = await solverFor(device, wide, [0, -G, 0], [0, 0, 0]);
    big.setExternalVertices(Array.from({ length: 17 * 17 }, () => undefined));
    assert.throws(() => big.setExternalFrames([{ ...frameAt([0, 0, 0], [0, 0, 0]), body: { mass_kg: 1, inertia_kg_m2: [1, 1, 1] } }]), /one-patch cloth/);
    big.setExternalFrames([frameAt([0, 0, 0], [0, 0, 0])]);
    big.destroy();
    const model = buildClothSolverModel(prepareClothTopology(data, [net]), [net], []);
    await assert.rejects(ClothGPUSolver.create(device, model, { dt_s: DT, gravity_m_s2: [0, -G, 0], integrator: 'bdf2', newton: { ...CLOTH_NEWTON_SCENE_DEFAULTS, trustRegion: 'hybrid' },
      origin_m: [0, 0, 0], external: { kc_N_m: 1, radius_m: 1e-3 } }), /line-search Newton/);
    const plain = await ClothGPUSolver.create(device, model, { dt_s: DT, gravity_m_s2: [0, -G, 0], integrator: 'bdf2', newton: CLOTH_NEWTON_SCENE_DEFAULTS, origin_m: [0, 0, 0] });
    assert.throws(() => plain.setExternalFrames([]), /built with external terms/);
    plain.destroy();
  });
});
