import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createEmptyScene } from '../../../core/empty-scene';
import { SceneInteractionHost } from '../../../interaction/runtime/host';
import type { FluidStepRequest } from '../../../interaction/runtime/physics';
import type { InteractionCommand, InteractionDocument } from '../../../interaction/contracts';
import { interactionCatalog } from '../../../interaction/installed';
import { fluidSourceCommand, fluidVolumeCommand, sceneCommand, solidEditCommand } from '../../../interaction/runtime/capabilities';
import { interactionCapabilityBindings, solidEditPatches } from '../../../core/simulation/interaction-capabilities';
import { gameDocument, gameEntity, gameHudState, roundKind, volumeSensorKind, parseControls } from '..';
import { roundRuntime } from '../round';
import { GAME_BUNDLES, gameScenes } from '../../registry';

const ports = (type: string) => {
  const plugin = interactionCatalog.behaviorType(type);
  return plugin && { inputs: (plugin.inputs ?? []).map(p => p.id), outputs: (plugin.outputs ?? []).map(p => p.id) };
};
function document(win = 'objectives'): InteractionDocument {
  return gameDocument([
    gameEntity(roundKind, 'round', { x: 0, y: 3, z: 0 }, { title: 'Test', durationS: 2, win, target: 50, next: 'water-box-dam-break' }),
    gameEntity(volumeSensorKind, 'bed', { x: 1, y: 0.25, z: 0 }, { label: 'Bed', target_m3: 0.01, points: 50, interval_s: 0 }),
  ], ports);
}
function scene(doc: InteractionDocument) {
  const s = createEmptyScene({ extents_m: { x: 4, y: 4, z: 4 }, finestCellSize_m: .25 });
  s.scenery = undefined; s.interaction = doc; s.systems = { ...s.systems, fluid: true };
  return s;
}
let seq = 0;
const send = (h: SceneInteractionHost, command: InteractionCommand) => {
  const v = h.getView();
  return h.dispatch({ id: `kit:${++seq}`, generation: v.generation, documentRevision: v.documentRevision, command });
};

test('a game plan names the host capabilities it lacks', async () => {
  const h = new SceneInteractionHost(scene(document()), { fluid: { step: async () => [], isReady: () => true } });
  await assert.rejects(h.ready, /Missing host capability: scene/);
  assert.equal(h.getView().readiness.state, 'unavailable');
  await h.dispose();
});

test('round, water sensor and HUD: probes go to the fluid step, volumes come back, the round is won and restarted', async () => {
  const requests: FluidStepRequest[] = [], commands: { command: string; payload: unknown }[] = [];
  let water = 0;
  const fluid = { isReady: () => true, step: async (request: FluidStepRequest) => {
    requests.push(request); water += 0.004;
    return { exchanges: [], volumes: Object.fromEntries((request.volumeProbes ?? []).map(p => [p.id, water])) };
  } };
  const h = new SceneInteractionHost(scene(document()), { fluid, capabilities: { scene: { execute: (command, payload) => { commands.push({ command, payload }); } } } });
  try {
    await h.ready;
    assert.deepEqual(h.hostCapabilities(), ['box3d', 'body-cut', 'fluid-volume', 'scene']);
    await h.setRunning(true);
    for (let i = 0; i < 4; i++) await h.advance(1 / 60);
    const probe = requests[0]!.volumeProbes![0]!;
    assert.equal(probe.id, 'bed/sensor/box');
    assert.deepEqual(probe.min_m, { x: 0.5, y: 0, z: -0.5 });
    assert.deepEqual(probe.max_m, { x: 1.5, y: 0.5, z: 0.5 });
    // Events reach the round on the tick after they are emitted.
    const hud = () => gameHudState(h.getView().publications!.find(p => p.representation === 'game.hud')!.value)!;
    assert.equal(hud().status, 'won');
    assert.equal(hud().score, 50);
    assert.deepEqual(hud().objectives.map(o => [o.id, o.done]), [['bed', true]]);
    assert.equal(hud().canAdvance, true);
    // A game-scoped action is driven with nothing controlled.
    const round = h.getView().document.entities.find(e => e.id === 'round')!;
    const press = (actionId: string, value: boolean) => send(h, { kind: 'action', action: { entityId: round.id, behaviorId: 'round', actionId, value, edge: value ? 'pressed' : 'released', sequence: ++seq } });
    assert.equal((await press('next', true)).accepted, true);
    await h.advance(1 / 60);
    await press('next', false);
    assert.equal((await press('restart', true)).accepted, true);
    await h.advance(1 / 60);
    assert.deepEqual(commands, [{ command: 'open', payload: { sceneId: 'water-box-dam-break' } }, { command: 'revert', payload: {} }]);
  } finally { await h.dispose(); }
});

test('a timed round is lost when the goal is not met, and a missing measurement is an explicit failure', async () => {
  const h = new SceneInteractionHost(scene(document('score')), { fluid: { isReady: () => true, step: async (r: FluidStepRequest) => ({ exchanges: [], volumes: Object.fromEntries((r.volumeProbes ?? []).map(p => [p.id, 0])) }) },
    capabilities: { scene: { execute: () => undefined } } });
  try {
    await h.ready; await h.setRunning(true);
    for (let i = 0; i < 121; i++) await h.advance(1 / 60);
    const state = gameHudState(h.getView().publications!.find(p => p.representation === 'game.hud')!.value)!;
    assert.equal(state.status, 'lost');
    assert.equal(state.timeLeft_s, 0);
    await h.setFluidDriver({ isReady: () => true, step: async () => [] });
    await assert.rejects(h.advance(1 / 60), /did not measure fluid-volume probe/);
  } finally { await h.dispose(); }
});

test('an objective is done when its behavior says so, not when its rounded value meets the target', () => {
  // Canal Digger 1 (GPU, 2026-12-05): a bed at 29.6 of 30 L reported value 30, and the round ended won before the
  // sensor's score arrived at the raw 30 L, so the bed's points were dropped. A sent `done` is authoritative.
  const round = roundRuntime.create({ id: 'round' } as never, { id: 'round', type: 'game.round', version: 1, config: { title: 'T', intro: '', controls: '', durationS: 60, target: 0,
    win: 'objectives', next: '', won: 'W', lost: 'L' } } as never);
  const emitted: { port: string; value: any }[] = [];
  const tick = (events: { port: string; value: unknown }[]) => round.tick('after-physics' as never, { dt_s: 1 / 60, events: events.map(e => ({ target: { port: e.port }, value: e.value })),
    input: { actions: [] }, entity: { id: 'round' }, behavior: { id: 'round' }, enqueue: () => undefined,
    emit: (port: string, value: any) => emitted.push({ port, value }), publish: (port: string, value: any) => emitted.push({ port, value }) } as never);
  const status = () => emitted.filter(e => e.port === 'hud').at(-1)?.value.status;
  tick([]);
  tick([{ port: 'objective', value: { id: 'bed', label: 'Bed', value: 30, target: 30, unit: 'L', done: false } }]);
  assert.equal(status(), 'play', 'a rounded 30 of 30 that its sensor has not held is not done');
  tick([{ port: 'score', value: 100 }, { port: 'objective', value: { id: 'bed', label: 'Bed', value: 30, target: 30, unit: 'L', done: true } }]);
  assert.equal(status(), 'won');
  assert.equal(emitted.filter(e => e.port === 'hud').at(-1)!.value.score, 100, 'the score that comes with the objective counts');
  tick([{ port: 'objective', value: { id: 'x', label: 'X', value: 2, target: 2 } }]);
  assert.equal(status(), 'won', 'an objective without done still counts by value');
});

test('the pointer channel validates samples', async () => {
  const h = new SceneInteractionHost(scene(document()), { fluid: { step: async () => [], isReady: () => true }, capabilities: { scene: { execute: () => undefined } } });
  try {
    await h.ready;
    assert.equal((await send(h, { kind: 'pointer', pointer: { origin_m: { x: 0, y: 2, z: 3 }, direction: { x: 0, y: 0, z: -1 }, hit: { point_m: { x: 0, y: 2, z: 0 }, normal: { x: 0, y: 0, z: 1 }, distance_m: 3 } } })).accepted, true);
    assert.match(JSON.stringify(await send(h, { kind: 'pointer', pointer: { origin_m: { x: 0, y: 2, z: 3 }, direction: { x: 0, y: 0, z: -2 } } })), /unit direction/);
    assert.equal((await send(h, { kind: 'pointer', pointer: null })).accepted, true);
  } finally { await h.dispose(); }
});

test('capability payloads are validated and unknown commands refused', () => {
  assert.throws(() => solidEditCommand('blast', {}), /unknown command/);
  assert.throws(() => solidEditCommand('sphere', { operation: 'clear', center_m: { x: 0, y: 0, z: 0 }, radius_m: 9 }), /radius_m/);
  assert.throws(() => solidEditCommand('box', { operation: 'fill', min_m: { x: 0, y: 0, z: 0 }, max_m: { x: 9, y: 1, z: 1 } }), /extent along x/);
  assert.throws(() => fluidSourceCommand('inflow', { enabled: 'yes' }), /enabled/);
  assert.throws(() => sceneCommand('open', {}), /sceneId/);
  assert.throws(() => fluidVolumeCommand('probe', { id: 'a', min_m: { x: 0, y: 0, z: 0 }, max_m: { x: 0, y: 1, z: 1 } }), /exceed/);
  assert.deepEqual(parseControls('Left drag: Dig | R'), [{ keys: 'Left drag', label: 'Dig' }, { keys: '', label: 'R' }]);
});

test('a game stroke is one local patch in the scene voxel frame; a cut keeps the scenery outside it', () => {
  const s = createEmptyScene({ extents_m: { x: 4, y: 4, z: 4 }, finestCellSize_m: .25 });
  const [cut] = solidEditPatches(s, solidEditCommand('sphere', { operation: 'clear', center_m: { x: 0, y: 1, z: 0 }, radius_m: 0.25 }));
  assert.equal(cut!.operation, 'clear'); assert.equal(cut!.affectsScenery, true); assert.equal(cut!.kind, 'ellipsoid');
  assert.deepEqual([...cut!.minimum], [7, 3, 7]); assert.deepEqual([...cut!.maximumExclusive], [9, 5, 9]);
  const [wall] = solidEditPatches(s, solidEditCommand('box', { operation: 'fill', min_m: { x: -0.5, y: 0, z: 0 }, max_m: { x: 0.5, y: 0.5, z: 0.25 }, materialId: 7 }));
  assert.deepEqual([...wall!.minimum], [6, 0, 8]); assert.deepEqual([...wall!.maximumExclusive], [10, 2, 9]);
  assert.equal(wall!.materialId, 7); assert.equal(wall!.affectsScenery, undefined);
});

test('solid edits asked for while one is being accepted are merged into the next publish', async () => {
  const s = createEmptyScene({ extents_m: { x: 4, y: 4, z: 4 }, finestCellSize_m: .25 });
  const published: number[] = [];
  let finish!: () => void;
  const bindings = interactionCapabilityBindings({
    scene: () => s, publishSolid: (_label, _base, patches) => { published.push(patches.length); return new Promise<void>(resolve => { finish = resolve; }); },
    fluid: () => undefined, revert: () => undefined, open: () => undefined, sceneExists: () => true,
    fail: reason => { throw new Error(reason); },
  });
  const dig = { operation: 'clear', center_m: { x: 0, y: 1, z: 0 }, radius_m: 0.2 };
  bindings['solid-edit']!.execute('sphere', dig); bindings['solid-edit']!.execute('sphere', dig); bindings['solid-edit']!.execute('sphere', dig);
  assert.deepEqual(published, [1]);
  finish(); await new Promise(resolve => setTimeout(resolve, 0));
  assert.deepEqual(published, [1, 2]);
  assert.throws(() => bindings['fluid-source']!.execute('inflow', { enabled: true }), /interaction host carries the inflow gate/, 'the river gate is run state on the steps, never a document write');
  assert.throws(() => bindings['scene']!.execute('rewind', {}), /unknown command/);
});

test('installed games: one catalog, no duplicate plugins, game scenes on their shelf', () => {
  for (const bundle of GAME_BUNDLES) {
    for (const kind of bundle.entities) assert.ok(interactionCatalog.entityKind(kind.id), kind.id);
    for (const behavior of bundle.behaviors) assert.ok(interactionCatalog.behaviorType(behavior.id), behavior.id);
  }
  assert.ok(interactionCatalog.hostCapabilities.includes('scene'));
  for (const definition of gameScenes) assert.ok(definition.shelf.length > 0);
});

test('a bearing holds a body on its axle: an off-centre push turns it about the axis, friction brings it to rest', async () => {
  const { Box3DWorld } = await import('../../../interaction/adapters/box3d/world');
  const s = createEmptyScene({ extents_m: { x: 4, y: 4, z: 4 }, finestCellSize_m: .25 });
  s.scenery = undefined; s.systems = { ...s.systems, fluid: false }; s.fluid.gravity_m_s2 = { x: 0, y: -9.81, z: 0 };
  const entity = { id: 'wheel', kind: 'test', name: 'wheel', version: 1, config: {}, behaviors: [],
    transform: { position_m: { x: 0, y: 2, z: 0 }, orientation: { x: 0, y: Math.SQRT1_2, z: 0, w: Math.SQRT1_2 } } };
  const recipe = { shape: { shape: 'box' as const, dimensions_m: { x: 0.8, y: 0.8, z: 0.2 } }, motion: 'dynamic' as const, density: 500, friction: 0.4,
    colliders: [{ id: 'a', offset_m: { x: 0, y: 0, z: 0 }, dimensions_m: { x: 0.8, y: 0.06, z: 0.2 } }, { id: 'b', offset_m: { x: 0, y: 0, z: 0 }, dimensions_m: { x: 0.06, y: 0.8, z: 0.2 } }],
    bearing: { axis: { x: 1, y: 0, z: 0 }, friction_N_m: 0.05 } };
  const world = await Box3DWorld.create(s, [{ entity, recipe }], 1);
  try {
    const body = world.bodies.get('wheel')!;
    world.command({ kind: 'impulse', bodyId: body.description.id, bodyGeneration: body.generation, linear_N_s: { x: 0, y: 0, z: 0 }, angular_N_m_s: { x: 0.5, y: 0.5, z: 0.5 } }, 1 / 60);
    world.step(1 / 60);
    const [spin] = world.snapshots();
    assert.ok(spin!.angularVelocity_rad_s.x > 0.5, 'turns about the axle');
    assert.ok(Math.abs(spin!.angularVelocity_rad_s.y) < 1e-3 && Math.abs(spin!.angularVelocity_rad_s.z) < 1e-3, 'and only about it');
    for (let i = 0; i < 600; i++) world.step(1 / 60);
    const [rest] = world.snapshots();
    assert.ok(Math.hypot(rest!.transform.position_m.x, rest!.transform.position_m.y - 2, rest!.transform.position_m.z) < 1e-3, 'gravity does not drop it off its axle');
    assert.ok(Math.abs(rest!.angularVelocity_rad_s.x) < 1e-3, 'bearing friction stops it');
  } finally { world.destroy(); }
  await assert.rejects(Box3DWorld.create(s, [{ entity, recipe: { ...recipe, motion: 'static' as const } }], 1), /Bearing on wheel needs a dynamic body/);
});
