/**
 * The cloth's step frames (CPU): which bodies yield to the cloth within its step and what they are predicted to do.
 * - a dynamic Box3D body carries its mass and inertia, and its predicted end is the world's own step without the cloth,
 *   p + (v + g dt) dt;
 * - a kinematic recipe (whose description still says `motion: "dynamic"`) is reported kinematic by the world and keeps
 *   its commanded path p + v dt, with no mass for the cloth to move; so does a held body;
 * - a frame list past the solver's capacity fails explicitly.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { createEmptyScene } from '../core/empty-scene';
import { interactionCatalog } from '../interaction/installed';
import { Box3DWorld } from '../interaction/adapters/box3d/world';
import type { BodyRecipe } from '../interaction/runtime/physics';
import { clothStepFrames, type ClothCouplingTerms } from './coupling';
import { CLOTH_EXT_FRAMES } from './external-wgsl';

const DT = 1 / 60, G = [0, -9.80665, 0] as const;
const terms: ClothCouplingTerms = { bodies: [], vertices: [], fluid: false };
const box = (motion: BodyRecipe['motion']): BodyRecipe => ({ shape: { shape: 'box', dimensions_m: { x: 0.2, y: 0.1, z: 0.1 } }, motion, density: 500, friction: 0.5 });

test('dynamic bodies yield to the cloth within its step; kinematic and held bodies keep their path', async () => {
  const scene = createEmptyScene({ extents_m: { x: 4, y: 3, z: 4 }, finestCellSize_m: 0.25 }); scene.scenery = undefined;
  const entity = (id: string, x: number) => interactionCatalog.createEntity({ id, kind: 'fluid.crate', transform: { position_m: { x, y: 1, z: 0 }, orientation: { x: 0, y: 0, z: 0, w: 1 } } });
  const world = await Box3DWorld.create(scene, [{ entity: entity('free', -1), recipe: box('dynamic') }, { entity: entity('driven', 1), recipe: box('kinematic') }], 1);
  try {
    const bodies = world.renderBodies(), free = bodies.find(b => b.description.id === 'interactive:free')!, driven = bodies.find(b => b.description.id === 'interactive:driven')!;
    assert.equal(driven.description.motion, 'dynamic', 'a kinematic recipe still reaches the fluid as a moving body');
    assert.equal(driven.kinematic, true);
    assert.ok(!free.kinematic);
    const moving = [free, driven].map(b => ({ ...b, linearVelocity_m_s: { x: 0.3, y: 0.1, z: 0 } }));
    const { frames, ids } = clothStepFrames(terms, moving, DT, [...G]);
    assert.deepEqual(ids, ['interactive:free', 'interactive:driven']);
    const [f, k] = frames;
    const mass = 500 * 0.2 * 0.1 * 0.1;
    assert.ok(f!.body && Math.abs(f!.body.mass_kg - mass) < 1e-9, `the free box's mass ${f!.body?.mass_kg} against ${mass}`);
    // Box inertia about its own axes: m (b^2 + c^2) / 12.
    const I = [mass * (0.01 + 0.01) / 12, mass * (0.04 + 0.01) / 12, mass * (0.04 + 0.01) / 12];
    f!.body!.inertia_kg_m2.forEach((c, i) => assert.ok(Math.abs(c - I[i]!) < 1e-9, `inertia ${i}: ${c} against ${I[i]}`));
    const p = free.position_m;
    assert.deepEqual(f!.end.position_m.map(c => +c.toFixed(12)), [p.x + 0.3 * DT, p.y + 0.1 * DT + G[1] * DT * DT, p.z].map(c => +c.toFixed(12)));
    assert.equal(k!.body, undefined, 'a kinematic body is not moved by the cloth');
    const q = driven.position_m;
    assert.deepEqual(k!.end.position_m.map(c => +c.toFixed(12)), [q.x + 0.3 * DT, q.y + 0.1 * DT, q.z].map(c => +c.toFixed(12)));
    const held = clothStepFrames(terms, [{ ...free, held: true }], DT, [...G]).frames[0]!;
    assert.equal(held.body, undefined, 'a held body follows the hand');
    assert.throws(() => clothStepFrames(terms, Array.from({ length: CLOTH_EXT_FRAMES + 1 }, (_, i) => ({ ...free, description: { ...free.description, id: `b${i}` } })), DT), /at most 16/);
  } finally { world.destroy(); }
});
