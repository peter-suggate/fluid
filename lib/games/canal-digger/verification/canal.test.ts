import assert from 'node:assert/strict';
import { test } from 'node:test';
import { validateScene } from '../../../core/model';
import { sceneDocument } from '../../../core/scene-definition';
import { getSceneDefinition } from '../../../core/scenes';
import { nbEngineChoice } from '../../../methods/narrow-band/brick-method';
import { interactionCatalog } from '../../../interaction/installed';
import { interactionScene } from '../../../interaction/adapters/scene';
import { SceneInteractionHost } from '../../../interaction/runtime/host';
import type { FluidStepRequest } from '../../../interaction/runtime/physics';
import type { InteractionCommand } from '../../../interaction/contracts';
import { gateState } from '../../kit';
import { strokeCentre } from '../digger';
import { CANAL_DIGGER_LEVELS, canalDiggerSceneId, createCanalDiggerScene } from '../scene';
import { canalTerrainPatches } from '../scene';
import { resolveMethodValues } from '../../../core/method-contract';
import { uniformNarrowBandMethod } from '../../../methods/uniform/uniform-narrow-band-method';
import { brickSceneSetup } from '../../../methods/narrow-band/brick-scene';
import { BRICK_STATIC_EDIT_K } from '../../../methods/narrow-band/brick-static.wgsl';

/** The K slots the brick engine builds for a scene, and the bricks its voxels cut (the K a live edit must fit). */
function brickK(scene: ReturnType<typeof sceneDocument>) {
  const values = resolveMethodValues(uniformNarrowBandMethod, 'balanced', { ...uniformNarrowBandMethod.appDefaults, timeStep: 'scene', rigidCoupling: 'on' });
  const built = brickSceneSetup(interactionScene(scene), values).setup!.capacities.k;
  const open = { ...scene, fluid: { ...scene.fluid, brickPools: { f: 1e6, c: 64, b: 4, k: 1, particles: 1024 } } };
  return { built, cut: brickSceneSetup(interactionScene(open), values).setup!.capacities.k - BRICK_STATIC_EDIT_K };
}

test('every Canal Digger level is a valid brick-engine scene whose plan the app can host', () => {
  for (const level of CANAL_DIGGER_LEVELS) {
    const scene = sceneDocument(getSceneDefinition(canalDiggerSceneId(level)));
    assert.deepEqual(validateScene(scene), [], `level ${level}`);
    assert.equal(nbEngineChoice(interactionScene(scene)).ran, 'brick', `level ${level}`);
    const plan = interactionCatalog.planDocument(scene.interaction!, interactionCatalog.hostCapabilities);
    for (const capability of plan.requiredHostCapabilities) assert.ok(['box3d', 'fluid-source', 'fluid-volume', 'scene', 'solid-edit'].includes(capability), capability);
    assert.equal(scene.fluid.inflow?.enabled, true, 'the gate switches an inflow authored on');
    assert.equal(scene.container.top, 'open');
  }
  const kinds = (level: 1 | 2 | 3) => createCanalDiggerScene(level).interaction!.entities.map(e => e.kind).sort();
  assert.deepEqual(kinds(1), ['canal.digger', 'game.fluid-gate', 'game.round', 'game.volume-sensor', 'game.volume-sensor']);
  assert.ok(kinds(2).includes('canal.water-wheel'));
  assert.ok(kinds(3).includes('canal.boat') && kinds(3).includes('game.goal-zone'));
});

test('terrain operations land on whole cells from the container corner', () => {
  const scene = createCanalDiggerScene(1);
  const [basin] = canalTerrainPatches(scene, [{ op: 'clear', min: [-1.75, 0.65, -0.15], max: [-1.45, 0.9, 0.15] }]);
  // 2.5 cm cells (CANAL_CELL_M) from the corner at (-2, 0, -1).
  assert.deepEqual(basin, { operation: 'clear', minimum: [10, 26, 34], maximumExclusive: [22, 36, 46] });
  assert.throws(() => canalTerrainPatches(scene, [{ op: 'fill', min: [0, 0, 0], max: [0, 1, 1] }]), /empty/);
  assert.throws(() => canalTerrainPatches(scene, [{ op: 'clear', min: [-1.74, 0.65, -0.15], max: [-1.45, 0.9, 0.15] }]), /lattice|cell/, 'a corner off the cell lattice');
});

test('a stroke stays in the dig area, a dig above bedrock, a wall clear of bodies', () => {
  const config = { digRadius: 0.1, buildRadius: 0.08, minX: -1, maxX: 1, minZ: -1, maxZ: 1, bedrockY: 0.2, maxY: 2 };
  const at = (x: number, y: number, bodies: { min: { x: number; y: number; z: number }; max: { x: number; y: number; z: number } }[] = []) => ({
    pointer: { origin_m: { x, y: y + 1, z: 0 }, direction: { x: 0, y: -1, z: 0 }, hit: { point_m: { x, y, z: 0 }, normal: { x: 0, y: 1, z: 0 }, distance_m: 1 } },
    snapshot: { bodies: bodies.map(bounds_m => ({ bounds_m })) } }) as never;
  assert.deepEqual(strokeCentre(at(0, 0.5), config, false), { x: 0, y: 0.5, z: 0 });
  assert.equal(strokeCentre(at(1.2, 0.5), config, false), undefined, 'outside the area');
  assert.equal(strokeCentre(at(0, 0.25), config, false), undefined, 'below bedrock');
  assert.ok(strokeCentre(at(0, 0.25), config, true), 'a wall may be built low');
  assert.ok(Math.abs(strokeCentre(at(0, 0.5), config, true)!.y - 0.548) < 1e-9, 'a wall grows out of the surface');
  const crate = [{ min: { x: -0.05, y: 0.4, z: -0.05 }, max: { x: 0.05, y: 0.6, z: 0.05 } }];
  assert.equal(strokeCentre(at(0, 0.5, crate), config, true), undefined, 'a wall never grows into a body');
  assert.ok(strokeCentre(at(0, 0.5, crate), config, false), 'a dig may open space beside one');
  // A drag works level: a dig into its own crater (or downhill) stays at the drag's first height, a wall on its own top too.
  assert.equal(strokeCentre(at(0, 0.4), config, false, 0.5)!.y, 0.5, 'a drag does not chase its own crater down');
  assert.equal(strokeCentre(at(0, 0.6), config, false, 0.5)!.y, 0.6, 'a dig follows rising ground');
  assert.equal(strokeCentre(at(0, 0.6), config, true, 0.548)!.y, 0.548, 'a wall does not climb its own top');
  assert.ok(Math.abs(strokeCentre(at(0, 0.4), config, true, 0.548)!.y - 0.448) < 1e-9, 'a wall follows the ground down into a ditch');
});

test('the gate runs in waves whose pauses shrink, and is always open without a duty cycle', () => {
  assert.deepEqual(gateState(5, 0, 0, 1, 0), { open: true, wave: 1 });
  const states = [0, 9.9, 10.1, 19.9, 20.1, 29.9, 30.1, 37.9, 38.1].map(t => gateState(t, 10, 10, 0.8, 4));
  assert.deepEqual(states.map(s => s.open), [true, true, false, false, true, true, false, false, true]);
  assert.deepEqual(states.map(s => s.wave), [1, 1, 1, 1, 2, 2, 2, 2, 3]);
});

test('the possessed digger turns a held button and the pointer surface into solid-edit strokes', async () => {
  const scene = createCanalDiggerScene(1), edits: { command: string; payload: any }[] = [], inflow: unknown[] = [];
  // The spring's gate rides on the steps (run state), each change once; it never reaches the binding.
  const fluid = { isReady: () => true, step: async (r: FluidStepRequest) => {
    if (r.inflow && JSON.stringify(r.inflow) !== JSON.stringify(inflow.at(-1))) inflow.push(r.inflow);
    return { exchanges: [], volumes: Object.fromEntries((r.volumeProbes ?? []).map(p => [p.id, 0])) };
  } };
  const h = new SceneInteractionHost(scene, { fluid, capabilities: {
    'solid-edit': { execute: (command, payload) => { edits.push({ command, payload }); } },
    'fluid-source': { execute: command => { throw new Error(`the binding was handed ${command}`); } },
    scene: { execute: () => undefined },
  } });
  let seq = 0;
  const send = (command: InteractionCommand) => { const v = h.getView(); return h.dispatch({ id: `canal:${++seq}`, generation: v.generation, documentRevision: v.documentRevision, command }); };
  try {
    await h.ready; await h.setRunning(true);
    assert.equal((await send({ kind: 'possess', entityId: 'digger' })).accepted, true);
    const hit = { point_m: { x: -1.2, y: 0.9, z: 0 }, normal: { x: 0, y: 1, z: 0 }, distance_m: 2 };
    await send({ kind: 'pointer', pointer: { origin_m: { x: -1.2, y: 2.9, z: 0 }, direction: { x: 0, y: -1, z: 0 }, hit } });
    const press = (actionId: string, value: boolean) => send({ kind: 'action', action: { entityId: 'digger', behaviorId: 'digger', actionId, value, edge: value ? 'pressed' : 'released', sequence: ++seq } });
    assert.equal((await press('dig', true)).accepted, true);
    for (let i = 0; i < 6; i++) await h.advance(1 / 60);
    await press('dig', false);
    assert.ok(edits.length >= 2 && edits.length <= 3, `rate-limited by interval_s: ${edits.length}`);
    assert.deepEqual(edits[0], { command: 'sphere', payload: { operation: 'clear', center_m: hit.point_m, radius_m: 0.11 } });
    // A drag keeps its level: when the pointer then hits the crater's floor the same drag digs no deeper; a new drag does.
    const floor = { ...hit, point_m: { ...hit.point_m, y: 0.79 } };
    assert.equal((await press('dig', true)).accepted, true);
    for (let i = 0; i < 3; i++) await h.advance(1 / 60);
    await send({ kind: 'pointer', pointer: { origin_m: { x: -1.2, y: 2.9, z: 0 }, direction: { x: 0, y: -1, z: 0 }, hit: floor } });
    for (let i = 0; i < 4; i++) await h.advance(1 / 60);
    assert.equal(edits.at(-1)!.payload.center_m.y, 0.9, 'a drag does not chase its own crater');
    await press('dig', false); await h.advance(1 / 60);
    assert.equal((await press('dig', true)).accepted, true);
    for (let i = 0; i < 4; i++) await h.advance(1 / 60);
    assert.equal(edits.at(-1)!.payload.center_m.y, 0.79, 'a new drag digs from the crater floor');
    await press('dig', false);
    await press('build', true);
    for (let i = 0; i < 4; i++) await h.advance(1 / 60);
    await press('build', false);
    assert.equal(edits.at(-1)!.payload.operation, 'fill');
    assert.equal(edits.at(-1)!.payload.materialId, 2);
    // Shift with the left drag builds too (a trackpad has no comfortable right drag), and the cursor says which.
    const cursor = () => h.getView().publications!.find(p => p.entityId === 'digger' && p.representation === 'game.cursor')?.value;
    await h.advance(1 / 60);
    assert.deepEqual(cursor(), { state: 'ready', label: 'Dig' }, 'a click would dig here');
    await press('buildMode', true); await h.advance(1 / 60);
    assert.deepEqual(cursor(), { state: 'ready', label: 'Build wall' }, 'with Shift held a click would build');
    const before = edits.length;
    await press('dig', true);
    for (let i = 0; i < 4; i++) await h.advance(1 / 60);
    await press('dig', false); await press('buildMode', false);
    assert.ok(edits.length > before && edits.slice(before).every(e => e.payload.operation === 'fill'), 'Shift+drag builds and never digs');
    await send({ kind: 'pointer', pointer: { origin_m: { x: 5, y: 2.9, z: 0 }, direction: { x: 0, y: -1, z: 0 }, hit: { ...hit, point_m: { x: 5, y: 0.9, z: 0 } } } });
    await h.advance(1 / 60);
    assert.deepEqual(cursor(), { state: 'blocked', label: "Can't dig here" }, 'outside the dig area the cursor says why');
    assert.deepEqual(inflow[0], { enabled: true }, 'the spring opens with the round');
  } finally { await h.dispose(); }
});

test('a game stroke in a scene with bodies reaches the solver as the scene it runs (bodies in the roster)', async () => {
  const { FluidLabRenderer } = await import('../../../core/webgpu-renderer');
  const document = createCanalDiggerScene(2), stroke = { ...document, solidVoxels: [...document.solidVoxels!, { operation: 'clear' as const, minimum: [30, 15, 20] as [number, number, number], maximumExclusive: [32, 18, 22] as [number, number, number] }] };
  const seen: { validated: any[]; applied: any[] } = { validated: [], applied: [] };
  const running = interactionScene(document);
  const solver = {
    validateLiveSolidEdit: (scene: any) => { seen.validated.push(scene); if (JSON.stringify(scene.rigidBodies) !== JSON.stringify(running.rigidBodies)) throw new Error('differs in more than its solids'); },
    applySceneUniforms: (scene: any) => { seen.applied.push(scene); }, stageSceneUpdate: () => undefined,
  };
  const renderer = Object.assign(Object.create(FluidLabRenderer.prototype), { lifecycle: { open: true }, gpuFluid: solver, pausedPresentationRevision: 0 });
  renderer.acceptLiveSolidEdit(stroke);
  assert.ok(running.rigidBodies.length > 0, 'the wheel is a body');
  assert.equal(seen.applied.length, 1);
  assert.deepEqual(seen.applied[0].rigidBodies, running.rigidBodies);
  assert.equal(seen.applied[0].solidVoxels.length, document.solidVoxels!.length + 1);
});

/**
 * An unplayed level must not win itself (GPU: PLAN=none, 2026-12-05). The undug terrain, as column tops, is filled
 * from the stream (a priority flood): F is the level each column's water stands at when every hollow on its way to
 * the stream has filled, so the spring's pit stands at its spill level S = F(spring). The flow over the spill crest
 * stands H = (Q / (1.7 L))^(2/3) higher (a broad-crested weir of crest length L). Water wets the spring's pool and
 * whatever it reaches at levels up to S + H, then runs on only to columns of equal or lower F. A flat terrace it reaches
 * floods whole, as the GPU sheet did. A goal bed must stay dry. The boat must meet a crest above S + H less its draft on
 * every route to the dock. Before level 1's overflow ditch the pit spilled onto the flat terrace, which drains into its
 * bed, and the GPU round filled the bed unplayed in 40 s.
 */
test('an unplayed round wins nothing: undug water spills to the stream and the boat stays in its pond', async () => {
  const { solidWorldForFluidLattice, sampleSolidWorld } = await import('../../../core/solid-world');
  const steps = [[1, 0], [-1, 0], [0, 1], [0, -1]] as const;
  for (const level of CANAL_DIGGER_LEVELS) {
    const scene = createCanalDiggerScene(level), h = scene.voxelDomain.finestCellSize_m, W = scene.container.width_m, D = scene.container.depth_m;
    const nx = Math.round(W / h), nz = Math.round(D / h), ny = Math.round(scene.container.height_m / h), world = solidWorldForFluidLattice(scene);
    const top = new Float64Array(nx * nz);
    for (let i = 0; i < nx; i++) for (let k = 0; k < nz; k++) {
      let j = ny - 1;
      while (j >= 0 && sampleSolidWorld(world, [i, j, k]).solidFraction < 0.5) j--;
      top[i * nz + k] = (j + 1) * h;
    }
    const cell = (x: number, z: number) => Math.floor((x + W / 2) / h) * nz + Math.floor((z + D / 2) / h);
    const footprint = (b: { x0: number; x1: number; z0: number; z1: number }) => {
      const cells: number[] = [];
      for (let x = b.x0 + h / 2; x < b.x1; x += h) for (let z = b.z0 + h / 2; z < b.z1; z += h) cells.push(cell(x, z));
      return cells;
    };
    const near = (c: number) => steps.map(([di, dk]) => [Math.floor(c / nz) + di, (c % nz) + dk] as const)
      .filter(([i, k]) => i >= 0 && k >= 0 && i < nx && k < nz).map(([i, k]) => i * nz + k);
    /** The least, over 4-connected routes from `from`, of the highest column top on the route (Dijkstra on max). */
    const minimax = (from: number[]) => {
      const best = new Float64Array(nx * nz).fill(Infinity), open = [...from];
      for (const c of from) best[c] = top[c]!;
      while (open.length) {
        open.sort((a, b) => best[b]! - best[a]!);
        const c = open.pop()!;
        for (const n of near(c)) { const v = Math.max(best[c]!, top[n]!); if (v < best[n]!) { best[n] = v; open.push(n); } }
      }
      return best;
    };
    const entities = scene.interaction!.entities, boxOf = (e: typeof entities[number]) => {
      const p = e.transform.position_m, c = e.config as Record<string, number>;
      return { x0: p.x - c.width! / 2, x1: p.x + c.width! / 2, z0: p.z - c.depth! / 2, z1: p.z + c.depth! / 2 };
    };
    const streamSensor = entities.find(e => e.id === 'stream');
    const stream = streamSensor ? boxOf(streamSensor) : { x0: 1.55, x1: 2, z0: -1, z1: 1 };  // level 3: the hillside's stream bed
    const F = minimax(footprint(stream)), inflow = scene.fluid.inflow!, spring = cell(inflow.center_m.x, inflow.center_m.z), S = F[spring]!;
    // The pool: columns below S that stand at S, joined to the spring. The crest: columns at S bordering it.
    const pool = new Set([spring]);
    for (const queue = [spring]; queue.length;) for (const n of near(queue.pop()!)) if (!pool.has(n) && top[n]! < S - 1e-9 && Math.abs(F[n]! - S) < 1e-9) { pool.add(n); queue.push(n); }
    let crest = 0;
    for (let c = 0; c < nx * nz; c++) if (Math.abs(top[c]! - S) < 1e-9 && near(c).some(n => pool.has(n))) crest++;
    assert.ok(crest > 0, `level ${level}: the spill crest borders the spring's pool`);
    const Q = Math.PI * inflow.radius_m ** 2 * Math.hypot(inflow.velocity_m_s.x, inflow.velocity_m_s.y, inflow.velocity_m_s.z);
    const H = (Q / (1.7 * crest * h)) ** (2 / 3);
    // Wet: the pool's surface up to S + H, then onward to equal or lower F only.
    const wet = new Set(pool), queue = [...pool];
    while (queue.length) {
      const c = queue.pop()!;
      for (const n of near(c)) {
        if (wet.has(n)) continue;
        const rises = pool.has(c) || F[c]! >= S - 1e-9 ? F[n]! <= S + H + 1e-9 && F[n]! >= S - 1e-9 : false;
        if (rises || F[n]! <= F[c]! + 1e-9) { wet.add(n); queue.push(n); }
      }
    }
    assert.ok(footprint(stream).some(c => wet.has(c)), `level ${level}: undug water reaches the stream`);
    for (const bed of entities.filter(e => e.kind === 'game.volume-sensor' && (e.config as Record<string, unknown>).role === 'goal'))
      assert.ok(!footprint(boxOf(bed)).some(c => wet.has(c)), `level ${level}: undug water (spill ${S.toFixed(3)} m + head ${H.toFixed(3)} m over ${crest} crest cells) reaches ${bed.id}`);
    const boat = entities.find(e => e.kind === 'canal.boat'), dock = entities.find(e => e.kind === 'game.goal-zone');
    if (boat && dock) {
      const b = boat.config as Record<string, number>, draft = b.height! * b.density! / 1000, p = boat.transform.position_m;
      const fromBoat = minimax([cell(p.x, p.z)]), reach = Math.min(...footprint(boxOf(dock)).map(c => fromBoat[c]!));
      assert.ok(reach > S + H - draft, `level ${level}: the boat (draft ${draft.toFixed(3)} m) meets a crest at ${reach.toFixed(3)} m on its way to the dock, above the highest overflow ${(S + H).toFixed(3)} m less its draft`);
    }
  }
});

test('each level\'s authored K pool fits every brick its voxels cut, with room for built walls', () => {
  // GPU 2026-12-05: pools authored f 259 clamped K to f, and the first dig was refused (415 cut bricks over 259 slots).
  for (const level of CANAL_DIGGER_LEVELS) {
    const scene = sceneDocument(getSceneDefinition(canalDiggerSceneId(level))), { built, cut } = brickK(scene);
    assert.equal(built, scene.fluid.brickPools!.k, `level ${level}: K is the authored pool`);
    assert.ok(built >= cut + BRICK_STATIC_EDIT_K, `level ${level}: K ${built} under ${cut} cut bricks + ${BRICK_STATIC_EDIT_K}`);
  }
});
