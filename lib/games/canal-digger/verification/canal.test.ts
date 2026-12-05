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
  assert.deepEqual(basin, { operation: 'clear', minimum: [5, 13, 17], maximumExclusive: [11, 18, 23] });
  assert.throws(() => canalTerrainPatches(scene, [{ op: 'fill', min: [0, 0, 0], max: [0, 1, 1] }]), /empty/);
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
  const fluid = { isReady: () => true, step: async (r: FluidStepRequest) => ({ exchanges: [], volumes: Object.fromEntries((r.volumeProbes ?? []).map(p => [p.id, 0])) }) };
  const h = new SceneInteractionHost(scene, { fluid, capabilities: {
    'solid-edit': { execute: (command, payload) => { edits.push({ command, payload }); } },
    'fluid-source': { execute: (_command, payload) => { inflow.push(payload); } },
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
