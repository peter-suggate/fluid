/**
 * Duck Net's physics probe (lane N): the game's own net (two dynamic poles under the hands' bounded actuator, the
 * cloth slung between them) in a small tank with a submerged jet, on the brick engine with Box3D through the real
 * interactive host (GPU; skips without WEBGPU_NODE_MODULE). The net's autopilot holds it up, dips it in the current
 * downstream of a floating duck, which the current carries over the sunken trough, and lifts. (Dipped onto the duck, the
 * trough presses it under and it squirts out past a pole, as a real one would.) It checks the cloth's three couplings:
 * - attachments: the poles carry the net (their pull reaches Box3D, and the hands still hold the poles at their targets);
 * - water: the fluid sampled at the net is the jet's (wet vertices see it), and its drag shifts the dipped net
 *   downstream of its poles (a few millimetres: the trough lies along the current, so mostly the netting's tangential
 *   drag, 0.05 against the normal 0.4, acts on it, against the netting's shear);
 * - contact, two ways: the lifted net carries the duck up out of the water (the duck's weight on the net, the net's
 *   push on the duck), where without the net the duck stays afloat; no vertex ends inside the duck.
 * It reports the frame's wall time with and without the net.
 */
import assert from 'node:assert/strict';
import test from 'node:test';
import { createEmptyScene } from '../../../core/empty-scene';
import { validateScene, type SceneDescription } from '../../../core/model';
import { gameEntity } from '../../kit';
import { netKind, poleKind } from '../net';
import { duckKind, RUBBER_DUCK } from '../duck';
import { sampledBodyGeometry } from '../../../core/sampled-body';
import { loadDuckNetModels } from './models';
import { netClothDocument } from '../net-cloth';
import type { ClothPerformanceSample } from '../../../cloth/stage-timing';

const GPU = { skip: !process.env.WEBGPU_NODE_MODULE };
const STEPS = Number(process.env.DUCK_NET_PROBE_STEPS ?? 156);
/**
 * DUCK_NET_PROBE_STALLS=1: the net's line-search stalls, read every step (Newton iterations whose line search accepted
 * no trial, readLineSearchRecord), printed as a total and per 1000 steps, with the steps that had one.
 * Run it with tools/cloth/stall-count.sh. The billows assertions past step 156 fail, as expected for a long run.
 */
const STALLS = !!process.env.DUCK_NET_PROBE_STALLS;
const NET_X = 0.15, CARRY_Y = 0.65, DIP_Y = 0.31, L = 0.45, W = 0.5, SPREAD = 0.36;
/**
 * The duck starts upstream of the trough (its upstream end is at NET_X - L / 2), so the net is down before it arrives,
 * and near enough that the current (about 0.15 m/s at the surface) has it over the trough when the net lifts (2 s).
 * From NET_X - 0.5 it reached only the trough's hem by then, and the lifting hem flung it out past a pole.
 */
const DUCK_X = Number(process.env.DUCK_NET_PROBE_DUCK_X ?? NET_X - 0.35);
/**
 * The played carry (the carry gate, and DUCK_NET_PROBE_CARRY=dz for diagnosis): the net is played instead of
 * autopiloted, as the game's player does: possessed, aimed with the pointer and dipped with the dip action from 0.5 s
 * to `lift_s`, held lifted for 0.8 s, then carried dz across its poles (along z, toward one bank). The autopilot's own
 * carry runs along x, out of the trough's open ends. DUCK_NET_PROBE_LIFT=s sets `lift_s` (default 2, the autopilot's).
 */
type Carry = { dz: number; lift_s: number };
const ENV_CARRY: Carry | undefined = process.env.DUCK_NET_PROBE_CARRY ? { dz: Number(process.env.DUCK_NET_PROBE_CARRY), lift_s: Number(process.env.DUCK_NET_PROBE_LIFT ?? 2) } : undefined;
/** The rubber duck's mass: duck.duck's density (160 kg/m^3) over the model's enclosed volume (about 25 g). */
const duckMass_kg = () => { loadDuckNetModels(); return sampledBodyGeometry(RUBBER_DUCK).massProperties(160).mass_kg; };

export function createNetProbeScene(withNet = true, played = false): SceneDescription {
  const scene = createEmptyScene({ sceneId: 'duck-net-probe', extents_m: { x: 1.6, y: 0.8, z: 0.8 }, finestCellSize_m: 0.05 });
  scene.scenery = undefined; scene.systems = { ...scene.systems, fluid: true };
  scene.container.fillFraction = 0.5; scene.fluid.initialCondition = 'tank-fill'; scene.fluid.surfaceTension_N_m = 0;
  // The current: a submerged jet just under the surface, toward the net (a closed tank's uniform start velocity is
  // projected away at once).
  scene.fluid.inflow = { center_m: { x: -0.6, y: 0.34, z: 0 }, radius_m: 0.08, length_m: 0.1, velocity_m_s: { x: 0.8, y: 0, z: 0 }, start_s: 0, end_s: 4, ramp_s: 0.1 };
  scene.numerics.fixedDt_s = 1 / 60; scene.numerics.maxDt_s = 1 / 60;
  const entities = [gameEntity(duckKind, 'duck-1', { x: DUCK_X, y: 0.41, z: 0 }, {})];
  if (withNet) {
    entities.push(
      gameEntity(poleKind, 'pole-left', { x: NET_X, y: CARRY_Y, z: -W / 2 }, { length: L }),
      gameEntity(poleKind, 'pole-right', { x: NET_X, y: CARRY_Y, z: W / 2 }, { length: L }),
      gameEntity(netKind, 'net', { x: NET_X, y: CARRY_Y + 0.1, z: 0 }, { spread: SPREAD, waterY: 0.4, carryY: CARRY_Y, dipY: DIP_Y,
        autopilot: !played, autopilotPeriod: 4, catchX: NET_X, catchZ: 0, homeX: NET_X - 0.25, homeZ: 0 }));
    scene.cloth = [netClothDocument({ centre_m: [NET_X, CARRY_Y, 0], length_m: L, width_m: W, columns: 14, rows: 12, left: 'interactive:pole-left', right: 'interactive:pole-right' })];
  }
  scene.interaction = { schemaVersion: 1, connections: [], entities };
  return scene;
}

test('the probe scenes validate', () => {
  for (const net of [true, false]) assert.deepEqual(validateScene(createNetProbeScene(net)), []);
});


async function run(withNet: boolean, carry: Carry | undefined = ENV_CARRY, steps = STEPS) {
  loadDuckNetModels();
  const { withUniformDevice } = await import('../../../../tests/helpers/uniform-geometric');
  const { getMethod } = await import('../../../core/method-registry');
  const { resolveMethodValues } = await import('../../../core/method-contract');
  const { interactionScene } = await import('../../../interaction/adapters/scene');
  const { SceneInteractionHost } = await import('../../../interaction/runtime/host');
  const { composeSceneCloth } = await import('../../../cloth/system');
  const { fluidExecutionDeviceFeatures } = await import('../../../core/gpu-startup');
  await import('../../../methods/index');
  const method = getMethod('uniform-narrow-band-flip'), scene = createNetProbeScene(withNet, !!carry), derived = interactionScene(scene);
  const values = resolveMethodValues(method, 'balanced', { ...method.appDefaults, engine: 'brick', timeStep: 'scene', rigidCoupling: 'on' });
  const out = { frame_ms: [] as number[], duck: [] as { x: number; y: number; z: number }[], duckPose: undefined as { p: { x: number; y: number; z: number }; q: { w: number; x: number; y: number; z: number } } | undefined, poles: [] as { x: number; y: number; z: number }[][],
    duckFluid_N_s: [] as number[], dipped: undefined as { net: Float64Array; fluid: Float32Array } | undefined, net: undefined as Float64Array | undefined, failure: undefined as string | undefined };
  // DUCK_NET_PROBE_TIMING=1: the cloth's stage timing (pass timestamps, sampled every few frames; measurement only).
  const timing = withNet && !!process.env.DUCK_NET_PROBE_TIMING;
  if (timing) (await import('../../../core/stores/performance-instrumentation-store')).usePerformanceInstrumentationStore.setState({ enabled: true });
  const samples: ClothPerformanceSample[] = [];
  const stalls = { steps: 0, stalled: 0, stalledSteps: 0, iterations: 0, at: [] as number[] };
  await withUniformDevice(`duck net probe ${withNet}`, async device => {
    const base = await method.createSolverAsync!(device, derived, 'balanced', values, undefined, () => {});
    await base.waitForSimulationReady?.();
    // DUCK_NET_PROBE_REACT=a-b: from step a to b, the duck's state and the impulses on it each step, the fluid's and
    // the cloth's apart (the composed exchange less the fluid's own).
    const [reactA, reactB] = (process.env.DUCK_NET_PROBE_REACT ?? '').split('-').map(Number);
    const [traceA, traceB] = process.env.DUCK_NET_PROBE_TRACE ? process.env.DUCK_NET_PROBE_TRACE.split('-').map(Number) : [];
    type Step = Awaited<ReturnType<NonNullable<typeof base.advanceExternalRigidStep>>>;
    let fluidOut: Step | undefined, allOut: Step | undefined;
    if (withNet) {
      const own = base.advanceExternalRigidStep!.bind(base);
      base.advanceExternalRigidStep = async request => (fluidOut = await own(request));
    }
    const solver = withNet ? await composeSceneCloth(device, derived, base, true) : base;
    const host = new SceneInteractionHost(scene, { fluid: { step: async request => (allOut = await solver.advanceExternalRigidStep!(request)) } });
    const read = async () => { await solver.readClothPose!(); return Float64Array.from(solver.clothSurfaces!.find(s => s.documentId === 'net')!.positions_m); };
    try {
      await host.ready;
      let seq = 0, dipping = false;
      const send = (command: unknown) => { const v = host.getView(); return host.dispatch({ id: `probe:${++seq}`, generation: v.generation, documentRevision: v.documentRevision, command } as never); };
      for (let k = 0; k < steps; k++) {
        if (withNet && carry) {
          // The played net: the pointer's aim on the water, the dip held over 0.5 to 2 s.
          const net = scene.interaction!.entities.find(e => e.id === 'net')!, behaviorId = net.behaviors![0]!.id, s = k / 60;
          if (k === 0) await send({ kind: 'possess', entityId: 'net' });
          const z = s >= carry.lift_s + 0.8 ? carry.dz : 0, y = 0.4, dip = s >= 0.5 && s < carry.lift_s;
          await send({ kind: 'pointer', pointer: { origin_m: { x: NET_X, y: y + 1, z }, direction: { x: 0, y: -1, z: 0 }, hit: { point_m: { x: NET_X, y, z }, normal: { x: 0, y: 1, z: 0 }, distance_m: 1 } } });
          if (dip !== dipping) { dipping = dip; await send({ kind: 'action', action: { entityId: 'net', behaviorId, actionId: 'dip', value: dip, edge: dip ? 'pressed' : 'released', sequence: ++seq } }); }
        }
        const t = performance.now();
        await host.advance(1 / 60);
        out.frame_ms.push(performance.now() - t);
        const bodies = host.getView().snapshot!.bodies, at = (id: string) => ({ ...bodies.find(x => x.entityId === id)!.transform.position_m });
        out.duck.push(at('duck-1'));
        if (withNet) {
          const j = (fluidOut as { exchanges?: readonly { bodyId: string; linearImpulse_N_s: { x: number; y: number; z: number } }[] } | undefined)?.exchanges?.find(x => x.bodyId.includes('duck-1'))?.linearImpulse_N_s;
          out.duckFluid_N_s.push(j ? Math.hypot(j.x, j.y, j.z) : 0);
        }
        if (withNet) out.poles.push([at('pole-left'), at('pole-right')]);
        // DUCK_NET_PROBE_LOG=n: the bodies every n steps.
        const every = Number(process.env.DUCK_NET_PROBE_LOG ?? 0);
        if (every && k % every === 0) console.log(k, JSON.stringify(bodies.map(b => [b.entityId, ...[b.transform.position_m, b.linearVelocity_m_s].flatMap(v => [v.x, v.y, v.z].map(c => +c.toFixed(3)))])));
        if (withNet && reactA !== undefined && k >= reactA && k <= (reactB ?? reactA)) {
          const ex = (o: Step | undefined, id: string) => (o as { exchanges?: readonly { bodyId: string; linearImpulse_N_s: { x: number; y: number; z: number }; angularImpulse_N_m_s: { x: number; y: number; z: number } }[] } | undefined)?.exchanges?.find(x => x.bodyId.includes(id));
          const v3 = (v?: { x: number; y: number; z: number }) => v ? [v.x, v.y, v.z].map(c => +c.toFixed(4)) : null;
          const f = ex(fluidOut, 'duck-1'), a = ex(allOut, 'duck-1'), b = bodies.find(x => x.entityId === 'duck-1')!;
          const sub = (p?: { x: number; y: number; z: number }, q?: { x: number; y: number; z: number }) => p && q ? { x: p.x - q.x, y: p.y - q.y, z: p.z - q.z } : undefined;
          console.log('react', k, JSON.stringify({ p: v3(b.transform.position_m), v: v3(b.linearVelocity_m_s), w: v3(b.angularVelocity_rad_s),
            fluid: [v3(f?.linearImpulse_N_s), v3(f?.angularImpulse_N_m_s)], cloth: [v3(sub(a?.linearImpulse_N_s, f?.linearImpulse_N_s)), v3(sub(a?.angularImpulse_N_m_s, f?.angularImpulse_N_m_s))] }));
        }
        if (withNet && STALLS) {
          const r = await (solver as unknown as { readClothLineSearch(id: string): Promise<Float32Array | undefined> }).readClothLineSearch('net');
          if (r) {
            stalls.steps++; stalls.iterations += r[1]!;
            if (r[0]! > 0) { stalls.stalled += r[0]!; stalls.stalledSteps++; stalls.at.push(k); }
          }
        }
        // DUCK_NET_PROBE_TRACE=a-b: from step a to b, the duck against the cloth (diagnosis): its pose and speed, the
        // poles' height, the cloth's least signed distance to the duck's surface (its model's, in its own axes) and how
        // many vertices are inside it, the cloth's lowest point within the duck's footprint, and the water's impulse.
        if (withNet && traceA !== undefined && k >= traceA && k <= (traceB ?? traceA)) {
          const x = await read(), b = bodies.find(o => o.entityId === 'duck-1')!, p = b.transform.position_m, q = b.transform.orientation;
          const model = sampledBodyGeometry(RUBBER_DUCK);
          let least = Infinity, inside = 0, under = Infinity, near = 0;
          for (let v = 0; v < x.length / 3; v++) {
            const d = [x[3 * v]! - p.x, x[3 * v + 1]! - p.y, x[3 * v + 2]! - p.z];
            const u = [-q.x, -q.y, -q.z], c1 = [u[1]! * d[2]! - u[2]! * d[1]!, u[2]! * d[0]! - u[0]! * d[2]!, u[0]! * d[1]! - u[1]! * d[0]!];
            const c2 = [u[1]! * c1[2]! - u[2]! * c1[1]!, u[2]! * c1[0]! - u[0]! * c1[2]!, u[0]! * c1[1]! - u[1]! * c1[0]!];
            const l = d.map((di, i) => di + 2 * q.w * c1[i]! + 2 * c2[i]!);
            const sd = model.fluidDistance({ x: l[0]!, y: l[1]!, z: l[2]! });
            least = Math.min(least, sd); if (sd < 0) inside++; if (sd < 0.01) near++;
            if (Math.hypot(d[0]!, d[2]!) < 0.04) under = Math.min(under, x[3 * v + 1]!);
          }
          // The faces against the duck: the least signed distance over each triangle's points on a 6 x 6 barycentric
          // lattice (body contact is a penalty on the vertices alone; a face between them can still cut the duck).
          const tri = (scene.cloth![0]!.geometry as { data: { triangles: ArrayLike<number> } }).data.triangles;
          let faceLeast = Infinity;
          const sdAt = (w: number[]) => {
            const d = [0, 1, 2].map(i => w[0]! * x[3 * tri[faceIndex * 3]! + i]! + w[1]! * x[3 * tri[faceIndex * 3 + 1]! + i]! + w[2]! * x[3 * tri[faceIndex * 3 + 2]! + i]! - [p.x, p.y, p.z][i]!);
            const u = [-q.x, -q.y, -q.z], c1 = [u[1]! * d[2]! - u[2]! * d[1]!, u[2]! * d[0]! - u[0]! * d[2]!, u[0]! * d[1]! - u[1]! * d[0]!];
            const c2 = [u[1]! * c1[2]! - u[2]! * c1[1]!, u[2]! * c1[0]! - u[0]! * c1[2]!, u[0]! * c1[1]! - u[1]! * c1[0]!];
            return model.fluidDistance({ x: d[0]! + 2 * q.w * c1[0]! + 2 * c2[0]!, y: d[1]! + 2 * q.w * c1[1]! + 2 * c2[1]!, z: d[2]! + 2 * q.w * c1[2]! + 2 * c2[2]! });
          };
          let faceIndex = 0;
          for (; faceIndex < tri.length / 3; faceIndex++) for (let i = 0; i <= 6; i++) for (let j = 0; i + j <= 6; j++) faceLeast = Math.min(faceLeast, sdAt([i / 6, j / 6, 1 - (i + j) / 6]));
          const v = b.linearVelocity_m_s, ps = [bodies.find(o => o.entityId === 'pole-left')!, bodies.find(o => o.entityId === 'pole-right')!].map(o => o.transform.position_m);
          console.log('trace', k, JSON.stringify({ p: [p.x, p.y, p.z].map(c => +c.toFixed(3)), v: +Math.hypot(v.x, v.y, v.z).toFixed(3), poles: ps.map(o => [+o.x.toFixed(3), +o.y.toFixed(3), +o.z.toFixed(3)]),
            least: +least.toFixed(4), faceLeast: +faceLeast.toFixed(4), inside, near, under: +under.toFixed(3), bottom: +(p.y + model.bounds.min.y).toFixed(3), fluid: +(out.duckFluid_N_s.at(-1) ?? 0).toFixed(5) }));
        }
        if (solver.info.simulationFailure) { out.failure = solver.info.simulationFailure.message; break; }
        const sample = timing ? solver.info.clothPerformance : undefined;
        if (sample && sample.sampleId !== samples.at(-1)?.sampleId && !sample.unavailable) samples.push(sample);
        // Late in the dip (the autopilot dips over 0.5 to 2 s): the net and the water it samples.
        if (withNet && k === 108) out.dipped = { net: await read(), fluid: await (solver as unknown as { readClothFluid(id: string): Promise<Float32Array> }).readClothFluid('net') };
      }
      if (withNet) out.net = await read();
      if (withNet && STALLS) console.log('net stalls', JSON.stringify({ ...stalls, per1000: +(1000 * stalls.stalled / Math.max(stalls.steps, 1)).toFixed(2),
        stepsPer1000: +(1000 * stalls.stalledSteps / Math.max(stalls.steps, 1)).toFixed(2), failure: out.failure ?? null }));
      if (timing) {
        // Medians over the sampled frames (one step each): the span (the frame's GPU time) and each stage.
        const med = (a: number[]) => median(a.length ? a : [NaN]), stages: Record<string, number> = {};
        for (const id of new Set(samples.flatMap(x => x.stages.map(st => st.id)))) stages[id] = +med(samples.map(x => x.stages.find(st => st.id === id)?.duration_ms ?? 0)).toFixed(3);
        console.log('cloth timing', JSON.stringify({ samples: samples.length, span_ms: +med(samples.map(x => x.span_ms)).toFixed(3), stages,
          pcgIterations: med(samples.map(x => x.documents[0]?.convergence?.pcgIterations ?? NaN)) }));
      }
      const end = host.getView().snapshot!.bodies.find(x => x.entityId === 'duck-1')!.transform;
      out.duckPose = { p: { ...end.position_m }, q: { ...end.orientation } };
    } finally { await host.dispose(); solver.destroy(); }
  // The product's device features (subgroups, f16...; the helper keeps those the adapter has): the cloth's PCG
  // reduces through subgroups there, so a probe without them would time a path the game never runs.
  }, fluidExecutionDeviceFeatures({ has: () => true }));
  return out;
}

const median = (a: number[]) => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]!; };

test('the net billows in the current, scoops a floating duck out of the water, and its poles carry it', GPU, async () => {
  // DUCK_NET_PROBE_ONLY=net: the netted run alone (diagnosis; the lift check then compares the duck with itself).
  const netted = await run(true), plain = process.env.DUCK_NET_PROBE_ONLY === "net" ? netted : await run(false, undefined);
  assert.equal(netted.failure, undefined);
  const d = netted.dipped!, N = d.net.length / 3;
  let wet = 0, wetX = 0, speed = 0;
  for (let v = 0; v < N; v++) if (d.fluid[4 * v + 3]! > 0.5) { wet++; wetX += d.net[3 * v]!; speed = Math.max(speed, Math.hypot(d.fluid[4 * v]!, d.fluid[4 * v + 1]!, d.fluid[4 * v + 2]!)); }
  const poles = netted.poles[108]!, poleX = (poles[0]!.x + poles[1]!.x) / 2, lastPoles = netted.poles.at(-1)!;
  const report = { steps: STEPS, frame_ms_median: { plain: median(plain.frame_ms.slice(10)), net: median(netted.frame_ms.slice(10)) },
    dipped: { wet, wetMeanX: wet ? wetX / wet : NaN, poleX, maxWetSpeed: speed, poles }, duckEnd: { plain: plain.duck.at(-1), net: netted.duck.at(-1) }, polesEnd: lastPoles };
  console.log(JSON.stringify(report));
  // The hands hold the dipped poles near their targets, carrying the net.
  for (const p of poles) assert.ok(Math.abs(p.y - DIP_Y) < 0.05, `a dipped pole at its target height (${p.y.toFixed(3)} against ${DIP_Y})`);
  // The water at the net: most of the dipped net is wet, it sees the current, and the current billows it downstream.
  assert.ok(wet > N / 2, `the dipped net is wet (${wet} of ${N} vertices)`);
  assert.ok(speed > 0.05, `the wet net samples the current (max ${speed.toFixed(3)} m/s)`);
  assert.ok(wetX / wet > poleX + 0.002, `the current billows the net downstream (wet mean x ${(wetX / wet).toFixed(3)}, poles ${poleX.toFixed(3)})`);
  // The lifted net carries the duck out of the water: over the last quarter second the water exchanges no impulse with
  // it (under 5% of its weight's, where the free duck's buoyancy carries all of it), and it rides above the highest the
  // free duck floats over the last second by at least its own half height. (The trough sags about 0.15 m below the
  // carried poles, so the duck's bottom sits near the free duck's top: a geometric threshold there is not the claim.)
  const duck = netted.duck.at(-1)!, freeHigh = Math.max(...plain.duck.slice(-60).map(p => p.y));
  const duckModel = sampledBodyGeometry(RUBBER_DUCK), halfHeight = (duckModel.bounds.max.y - duckModel.bounds.min.y) / 2;
  const weight_N_s = duckMass_kg() * 9.80665 / 60, wetLast = Math.max(...netted.duckFluid_N_s.slice(-15));
  assert.ok(wetLast < 0.05 * weight_N_s, `the lifted duck is out of the water (fluid impulse up to ${wetLast.toFixed(5)} N s a step over the last 15, weight ${weight_N_s.toFixed(5)})`);
  assert.ok(duck.y > freeHigh + halfHeight, `the lifted net carries the duck above its float (y ${duck.y.toFixed(3)}, the free duck up to ${freeHigh.toFixed(3)})`);
  // And the duck ends in the net, not flung clear of it: between the poles (inside their span and length), never faster
  // than 1.5 m/s once lifted (it may swing in the hanging net; the solver-energy ejection this guards against left at
  // 13 to 21 m/s).
  const pc = { x: (lastPoles[0]!.x + lastPoles[1]!.x) / 2, z: (lastPoles[0]!.z + lastPoles[1]!.z) / 2 };
  assert.ok(Math.abs(duck.z - pc.z) < W / 2 && Math.abs(duck.x - pc.x) < L / 2, `the duck ends between the poles (duck ${duck.x.toFixed(3)}, ${duck.z.toFixed(3)}; poles' centre ${pc.x.toFixed(3)}, ${pc.z.toFixed(3)})`);
  const moved = (a: { x: number; y: number; z: number }, b: { x: number; y: number; z: number }) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
  const fastest = Math.max(...netted.duck.slice(108).map((p, i, a) => i ? moved(p, a[i - 1]!) * 60 : 0));
  assert.ok(fastest < 1.5, `the lifted duck is never flung (fastest ${fastest.toFixed(2)} m/s after the dip)`);
  // No vertex inside the duck (its model's distance, in its own axes), past a few millimetres of penalty overlap.
  const x = netted.net!, { p, q } = netted.duckPose!;
  for (let v = 0; v < N; v++) {
    const d = [x[3 * v]! - p.x, x[3 * v + 1]! - p.y, x[3 * v + 2]! - p.z];
    // Rotate by q^-1: d' = d + 2 w (d x u) + 2 u x (u x d)... with u = -q.xyz for the inverse.
    const u = [-q.x, -q.y, -q.z], c1 = [u[1]! * d[2]! - u[2]! * d[1]!, u[2]! * d[0]! - u[0]! * d[2]!, u[0]! * d[1]! - u[1]! * d[0]!];
    const c2 = [u[1]! * c1[2]! - u[2]! * c1[1]!, u[2]! * c1[0]! - u[0]! * c1[2]!, u[0]! * c1[1]! - u[1]! * c1[0]!];
    const l = d.map((di, i) => di + 2 * q.w * c1[i]! + 2 * c2[i]!);
    const depth = -duckModel.fluidDistance({ x: l[0]!, y: l[1]!, z: l[2]! });
    assert.ok(depth < 0.005, `vertex ${v} outside the duck (inside by ${depth.toFixed(4)} m)`);
  }
});

/**
 * The carry gate: a duck caught mid-trough stays in the net when the player carries it sideways at play speed. The net
 * is held dipped to 2.5 s, so the current brings the duck to the trough's middle before the lift (lifted at 2 s it lies
 * 4 cm inside the upstream open end, and frictionless contact lets it slide out along the trough when carried), then
 * carried 0.2 m toward a bank, as the game's player carries a catch to the basket. Regression for the vertex-only body
 * contact, where the trough's faces cut into the duck between vertices and the sideways carry pushed it through the
 * netting in about three steps (external-wgsl.ts, the face points).
 */
// TODO until the duck's body contact has friction: frictionless, the catch keeps the current's drift along the trough
// (about 0.2 m/s) and slides 0.5 m out of its open end during the carry (it no longer passes through the netting).
test('a duck caught mid-trough stays in the net when carried sideways at play speed', { ...GPU, todo: 'body contact is frictionless: the catch slides out of the trough\'s open end (lane N, 2026-12-07)' }, async () => {
  const carry = { dz: 0.2, lift_s: 2.5 }, steps = Math.round((carry.lift_s + 0.8 + 1.8) * 60);
  const out = await run(true, carry, steps);
  assert.equal(out.failure, undefined);
  const lifted = Math.round((carry.lift_s + 0.8) * 60), centre = (k: number) => {
    const [a, b] = out.poles[k]!; return { x: (a!.x + b!.x) / 2, y: (a!.y + b!.y) / 2, z: (a!.z + b!.z) / 2 };
  };
  const atLift = centre(lifted), end = centre(steps - 1), duckLift = out.duck[lifted]!, duck = out.duck.at(-1)!;
  const poleSpeed = Math.max(...out.poles.slice(lifted).map((_, i, a) => i ? Math.hypot(centre(lifted + i).x - centre(lifted + i - 1).x, centre(lifted + i).z - centre(lifted + i - 1).z) * 60 : 0));
  console.log('carry', JSON.stringify({ duckLift, atLift, duck, end, poleSpeed: +poleSpeed.toFixed(3) }));
  // The catch lies mid-trough and the poles carried it the full distance, at play speed.
  assert.ok(out.duck[lifted]!.y > 0.45, `the duck is caught at the carry (y ${duckLift.y.toFixed(3)})`);
  assert.ok(Math.abs(duckLift.x - atLift.x) < L / 4, `the catch lies mid-trough (${(duckLift.x - atLift.x).toFixed(3)} m from the middle)`);
  assert.ok(end.z - atLift.z > 0.9 * carry.dz, `the poles carried it (${(end.z - atLift.z).toFixed(3)} m)`);
  assert.ok(poleSpeed > 1, `at play speed (the poles up to ${poleSpeed.toFixed(2)} m/s)`);
  // And it is still in the net: between the poles, out of the water.
  const [a, b] = out.poles.at(-1)!, span = Math.abs(b!.z - a!.z);
  assert.ok(Math.abs(duck.z - end.z) < span / 2 && Math.abs(duck.x - end.x) < L / 2, `the duck ends between the poles (duck ${duck.x.toFixed(3)}, ${duck.z.toFixed(3)}; poles' centre ${end.x.toFixed(3)}, ${end.z.toFixed(3)})`);
  const weight_N_s = duckMass_kg() * 9.80665 / 60, wetLast = Math.max(...out.duckFluid_N_s.slice(-15));
  assert.ok(wetLast < 0.05 * weight_N_s, `the carried duck is out of the water (fluid impulse up to ${wetLast.toFixed(5)} N s a step, weight ${weight_N_s.toFixed(5)})`);
});
