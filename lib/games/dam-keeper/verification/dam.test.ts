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
import type { BodySnapshot, InteractionCommand, JsonObject } from '../../../interaction/contracts';
import { RIVER_CALMS_S, bodyCovers, leakSpots, leaksRuntime, patchSeals, seeded, type Leak } from '../leaks';
import { nearestBag, patchCentre, throwVelocity } from '../keeper';
import { DAM_KEEPER_SCENE_ID, createDamKeeperScene } from '../scene';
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

const band = (): JsonObject => createDamKeeperScene().interaction!.entities.find(e => e.id === 'leaks')!.config;

test('Dam Keeper is a valid brick-engine scene whose plan the app can host, with at most four keys', () => {
  const scene = sceneDocument(getSceneDefinition(DAM_KEEPER_SCENE_ID));
  assert.deepEqual(validateScene(scene), []);
  assert.equal(nbEngineChoice(interactionScene(scene)).ran, 'brick');
  const plan = interactionCatalog.planDocument(scene.interaction!, interactionCatalog.hostCapabilities);
  for (const capability of plan.requiredHostCapabilities) assert.ok(['box3d', 'fluid-source', 'fluid-volume', 'scene', 'solid-edit'].includes(capability), capability);
  const kinds = scene.interaction!.entities.map(e => e.kind);
  for (const kind of ['game.round', 'game.fluid-gate', 'dam.leaks', 'dam.keeper', 'dam.sandbag', 'game.volume-sensor']) assert.ok(kinds.includes(kind), kind);
  const keys = new Set(scene.interaction!.entities.flatMap(e => e.behaviors.flatMap(b => interactionCatalog.behaviorType(b.type)?.actions ?? []))
    .flatMap(a => a.bindings).filter(b => b.device === 'keyboard').map(b => (b as { code: string }).code));
  assert.ok(keys.size <= 4, `keys: ${[...keys].join(', ')}`);
  const bub = interactionScene(scene).rigidBodies.find(b => b.appearance === 'bub');
  assert.ok(bub, 'Bub is drawn with his own skin');
  assert.ok(scene.interaction!.connections.some(c => c.source.entity === 'bub' && c.target.entity === 'leaks' && c.target.port === 'patch'));
});

test('leak spots are lattice squares in the band, clear of the buttresses; the schedule is seeded', () => {
  const c = band(), spots = leakSpots(c);
  assert.ok(spots.length >= 12, `${spots.length} spots`);
  for (const s of spots) {
    assert.ok(s.y >= 0.35 - 1e-9 && s.y + 0.1 <= 0.65 + 1e-9, `y ${s.y}`);
    assert.ok(Math.abs(s.z / 0.05 - Math.round(s.z / 0.05)) < 1e-6, `z ${s.z} on the lattice`);
    assert.ok(!(s.z + 0.1 > -0.55 && s.z < -0.35) && !(s.z + 0.1 > 0.35 && s.z < 0.55), `z ${s.z} clear of a buttress`);
  }
  const a = seeded(7), b = seeded(7);
  assert.deepEqual([a(), a(), a()], [b(), b(), b()]);
});

test('the river calms: no leak opens in the round\'s last RIVER_CALMS_S seconds', () => {
  // The scene's own schedule, with every leak sealed at once (maxOpen never holds one back), so leaks open as often
  // as the schedule allows right up to the calm.
  const scene = createDamKeeperScene(), round = scene.interaction!.entities.find(e => e.id === 'round')!.config, config: JsonObject = { ...band(), maxOpen: 32 };
  assert.equal(config.durationS, round.durationS, 'the leaks know the round\'s length');
  const runtime = leaksRuntime.create({ id: 'leaks' } as never, { id: 'leaks', type: 'dam.leaks', version: 1, config } as never);
  const opened: number[] = [], dt = 1 / 60, duration = Number(round.durationS);
  let t = 0, last: { y: number; z: number } | undefined;
  for (let i = 0; i < Math.round((duration + 5) / dt); i++) {
    t = (i + 1) * dt;
    const events = last ? [{ target: { port: 'patch' }, value: { x: -0.35, y: last.y + 0.05, z: last.z + 0.05, radius: 0.2 } }] : [];
    last = undefined;
    runtime.tick('before-physics' as never, { dt_s: dt, events, snapshot: { bodies: [] }, enqueue: () => undefined,
      emit: (port: string, value: any) => { if (port === 'leak') { opened.push(t); last = value; } } } as never);
  }
  assert.ok(opened.length >= 10, `leaks open through the round (${opened.length})`);
  assert.ok(opened.at(-1)! <= duration - RIVER_CALMS_S + 1e-9, `the last leak opens at ${opened.at(-1)} s, before the calm at ${duration - RIVER_CALMS_S} s`);
  assert.ok(opened.at(-1)! > duration - RIVER_CALMS_S - 6, 'and the schedule runs right up to it');
});

test('a patch seals a leak only when it encloses the whole tunnel cross-section', () => {
  const c = band(), leak: Leak = { id: 1, y: 0.45, z: 0.1, sealed: false };
  const mouth = { x: -0.35, y: 0.5, z: 0.15 };
  assert.ok(patchSeals(leak, c, mouth, 0.13), 'centred on the downstream mouth');
  assert.ok(patchSeals(leak, c, { ...mouth, x: -0.3 }, 0.13), 'just in front of the mouth');
  assert.ok(!patchSeals(leak, c, { ...mouth, y: 0.58 }, 0.13), 'too high: the bottom of the tunnel stays open');
  assert.ok(!patchSeals(leak, c, { ...mouth, x: -0.2 }, 0.13), 'too far out');
  assert.ok(!patchSeals(leak, c, mouth, 0.07), 'too small');
});

test('a resting sandbag over a whole mouth seals it; a moving one, a partial cover or a bag on edge does not', () => {
  const c = band(), leak: Leak = { id: 1, y: 0.45, z: 0.1, sealed: false };
  const flat = { x: 0, y: 0, z: 0, w: 1 }, onEnd = { x: 0, y: 0, z: Math.SQRT1_2, w: Math.SQRT1_2 }; // 90 degrees about z: length along y
  const bag = (x: number, y: number, z: number, orientation = flat, speed = 0) => ({ entityId: 'sandbag-1', linearVelocity_m_s: { x: speed, y: 0, z: 0 },
    transform: { position_m: { x, y, z }, orientation } }) as BodySnapshot;
  // A bag 0.14 x 0.08 x 0.11 standing on end against the upstream face (its 0.08 along x) spans the 0.1 square.
  assert.ok(bodyCovers(leak, c, bag(-0.6 - 0.04, 0.5, 0.15, onEnd)), 'upstream mouth');
  assert.ok(bodyCovers(leak, c, bag(-0.35 + 0.04, 0.5, 0.15, onEnd)), 'downstream mouth');
  assert.ok(!bodyCovers(leak, c, bag(-0.64, 0.5, 0.15, onEnd, 1)), 'still moving');
  assert.ok(!bodyCovers(leak, c, bag(-0.64, 0.55, 0.15, onEnd)), 'half the mouth');
  assert.ok(!bodyCovers(leak, c, bag(-0.64, 0.5, 0.15)), 'lying flat it is 0.08 high: the square shows above and below');
  assert.ok(!bodyCovers(leak, c, bag(-0.8, 0.5, 0.15, onEnd)), 'not against the face');
});

test('a throw lands on its target under gravity; the nearest bag in reach is picked', () => {
  const from = { x: 0.3, y: 0.35, z: 0.25 }, to = { x: -0.7, y: 0.8, z: 0.1 }, v = throwVelocity(from, to);
  const T = Math.min(0.9, Math.max(0.35, Math.hypot(to.x - from.x, to.y - from.y, to.z - from.z) / 3));
  assert.ok(Math.abs(from.x + v.x * T - to.x) < 1e-9 && Math.abs(from.y + v.y * T - 0.5 * 9.80665 * T * T - to.y) < 1e-9 && Math.abs(from.z + v.z * T - to.z) < 1e-9);
  const at = (entityId: string, x: number) => ({ entityId, transform: { position_m: { x, y: 0.35, z: 0 } } }) as BodySnapshot;
  const bodies = [at('sandbag-1', 0.5), at('sandbag-2', 0.2), at('crate', 0.05), at('sandbag-3', 2)];
  assert.equal(nearestBag(bodies, ['sandbag-1', 'sandbag-2', 'sandbag-3'], { x: 0, y: 0.35, z: 0 }, 0.6)?.entityId, 'sandbag-2');
  assert.equal(nearestBag(bodies, ['sandbag-3'], { x: 0, y: 0.35, z: 0 }, 0.6), undefined);
});

test('a patch lands only within reach of Bub and never into a body', () => {
  const config = { reach: 0.9, patchRadius: 0.13, radius: 0.07, height: 0.28 };
  const body = (entityId: string, x: number, y: number) => ({ entityId, transform: { position_m: { x, y, z: 0 } },
    bounds_m: { min: { x: x - 0.07, y: y - 0.14, z: -0.07 }, max: { x: x + 0.07, y: y + 0.14, z: 0.07 } } }) as BodySnapshot;
  const ctx = (hitX: number, bodies = [body('bub', 0.2, 0.44)]) => ({ entity: { id: 'bub' }, snapshot: { bodies },
    pointer: { origin_m: { x: 1, y: 0.5, z: 0 }, direction: { x: -1, y: 0, z: 0 }, hit: { point_m: { x: hitX, y: 0.5, z: 0 }, normal: { x: 1, y: 0, z: 0 }, distance_m: 1 } } }) as never;
  assert.deepEqual(patchCentre(ctx(-0.35), config), { x: -0.35, y: 0.5, z: 0 });
  assert.equal(patchCentre(ctx(-0.9), config), undefined, 'beyond reach');
  assert.equal(patchCentre(ctx(0.02), config), undefined, 'into Bub himself');
  assert.equal(patchCentre(ctx(-0.35, [body('bub', 0.2, 0.44), body('sandbag-1', -0.3, 0.5)]), config), undefined, 'into a sandbag');
});

test('in play: the river runs in waves, leaks open as local box cuts, and Bub patching one scores', async () => {
  const scene = createDamKeeperScene(), edits: { command: string; payload: any }[] = [], inflow: any[] = [];
  // Seed 7's first leak is at the meadow's -z end: Bub starts beside it (walking there is Box3D's character motor).
  const bub = scene.interaction!.entities.find(e => e.id === 'bub')!;
  Object.assign(bub, { transform: { ...bub.transform, position_m: { x: -0.15, y: 0.47, z: -0.55 } } });
  // A dry fluid: every body's exchange is zero (the world requires the whole roster each step).
  const zero = { x: 0, y: 0, z: 0 };
  const fluid = { isReady: () => true, step: async (r: FluidStepRequest) => ({
    exchanges: r.bodies.map(b => ({ generation: r.generation, tick: r.tick, solidRevision: r.solidRevision, bodyId: b.description.id,
      bodyGeneration: r.bodyGenerations?.[b.description.id] ?? 0, linearImpulse_N_s: zero, angularImpulse_N_m_s: zero, displacedVolume_m3: 0,
      fluidVelocity_m_s: zero, policy: 'pressure-traction' as const })),
    volumes: Object.fromEntries((r.volumeProbes ?? []).map(p => [p.id, 0])) }) };
  const h = new SceneInteractionHost(scene, { fluid, capabilities: {
    'solid-edit': { execute: (command, payload) => { edits.push({ command, payload }); } },
    'fluid-source': { execute: (_command, payload) => { inflow.push(payload); } },
    scene: { execute: () => undefined },
  } });
  let seq = 0;
  const send = (command: InteractionCommand) => { const v = h.getView(); return h.dispatch({ id: `dam:${++seq}`, generation: v.generation, documentRevision: v.documentRevision, command }); };
  try {
    await h.ready; await h.setRunning(true);
    for (let i = 0; i < 60 * 7; i++) await h.advance(1 / 60);
    assert.deepEqual(inflow[0], { enabled: true }, 'the river opens with the round');
    const cuts = edits.filter(e => e.command === 'box');
    assert.equal(cuts.length, 1, 'the first leak opens at firstS');
    const cut = cuts[0]!.payload;
    assert.equal(cut.operation, 'clear');
    assert.deepEqual([cut.min_m.x, cut.max_m.x], [-0.6, -0.35], 'through the dam, nowhere else');
    assert.ok(Math.abs(cut.max_m.y - cut.min_m.y - 0.1) < 1e-9 && Math.abs(cut.max_m.z - cut.min_m.z - 0.1) < 1e-9, 'two cells square');
    for (let i = 0; i < 60 * 5; i++) await h.advance(1 / 60);
    assert.deepEqual(inflow.at(-1), { enabled: false }, 'the first wave ends after onS');
    // Bub, possessed, patches the leak's downstream mouth.
    assert.equal((await send({ kind: 'possess', entityId: 'bub' })).accepted, true);
    const me = h.getView().snapshot!.bodies.find(b => b.entityId === 'bub')!.transform.position_m;
    const mouth = { x: -0.35, y: (cut.min_m.y + cut.max_m.y) / 2, z: (cut.min_m.z + cut.max_m.z) / 2 };
    assert.ok(Math.hypot(mouth.x - me.x, mouth.y - me.y, mouth.z - me.z) <= 0.9, `the mouth ${JSON.stringify(mouth)} is within Bub's reach`);
    await send({ kind: 'pointer', pointer: { origin_m: { x: 0.5, y: mouth.y, z: mouth.z }, direction: { x: -1, y: 0, z: 0 }, hit: { point_m: mouth, normal: { x: 1, y: 0, z: 0 }, distance_m: 0.85 } } });
    const press = (actionId: string, value: boolean) => send({ kind: 'action', action: { entityId: 'bub', behaviorId: 'keeper', actionId, value, edge: value ? 'pressed' : 'released', sequence: ++seq } });
    await press('patch', true);
    for (let i = 0; i < 3; i++) await h.advance(1 / 60);
    await press('patch', false);
    for (let i = 0; i < 3; i++) await h.advance(1 / 60);
    const fills = edits.filter(e => e.command === 'sphere' && e.payload.operation === 'fill');
    const hud = () => h.getView().publications!.find(p => p.representation === 'game.hud')!.value as any;
    assert.equal(fills.length, 1, 'one patch');
    assert.deepEqual(fills[0]!.payload.center_m, mouth);
    assert.equal(hud().score, 25, 'the sealed leak scores');
    assert.ok(hud().objectives.some((o: any) => o.id === 'leaks' && o.value === 1 && o.target === 1 && o.done));
    assert.equal(hud().status, 'play');
  } finally { await h.dispose(); }
});

test('the authored K pool fits every brick the voxels cut, with room for patches', () => {
  const scene = sceneDocument(getSceneDefinition(DAM_KEEPER_SCENE_ID)), { built, cut } = brickK(scene);
  assert.equal(built, scene.fluid.brickPools!.k, 'K is the authored pool');
  assert.ok(built >= cut + BRICK_STATIC_EDIT_K, `K ${built} under ${cut} cut bricks + ${BRICK_STATIC_EDIT_K}`);
});
