/**
 * Duck Net's physical bodies against the limits that hold them (lane N, 2026-12-08). Box3D's world refused more than
 * 12 physical bodies, a default older than the shared GPU rigid roster (GPU_RIGID_BODY_CAPACITY, 24), which the
 * raster, the fluid's coupling and the cut atlas all take; level 3 (two poles, the basket, nine ducks) sat at 12.
 * - Box3D takes the roster: GPU_RIGID_BODY_CAPACITY ducks build, one more fails explicitly.
 * - Every level, built as the host builds it, fits the roster and the net's contact frames (CLOTH_EXT_FRAMES).
 */
import assert from 'node:assert/strict';
import test from 'node:test';
import { GPU_RIGID_BODY_CAPACITY } from '../../../core/rigid-capacity';
import { interactionCatalog, interactionRuntimes } from '../../../interaction/installed';
import { Box3DWorld } from '../../../interaction/adapters/box3d/world';
import type { BodyRecipe } from '../../../interaction/runtime/physics';
import type { EntityRecord } from '../../../interaction/contracts';
import { CLOTH_EXT_FRAMES } from '../../../cloth/external-wgsl';
import { duckRuntime } from '../duck';
import { createDuckNetScene, DUCK_NET_LEVELS } from '../scene';
import { loadDuckNetModels } from './models';

loadDuckNetModels();
const planned = (level: 1 | 2 | 3) => {
  const scene = createDuckNetScene(level);
  scene.systems = { ...scene.systems, fluid: false };
  const plan = interactionCatalog.planDocument(scene.interaction!, interactionCatalog.hostCapabilities);
  // As the host builds them (runtime/host.ts): each entity's one body factory, if it has one.
  const entries = plan.document.entities.flatMap(entity => {
    const factory = entity.behaviors.map(b => interactionRuntimes.find(f => f.type === b.type)).find(f => f?.body);
    return factory ? [{ entity, recipe: factory.body!(entity) as BodyRecipe }] : [];
  });
  return { scene, plan, entries };
};

test('Box3D holds the shared GPU rigid roster of physical bodies, and one more fails explicitly', async () => {
  const { scene, plan } = planned(1);
  const duck = plan.document.entities.find(e => e.kind === 'duck.duck')!;
  const ducks = (n: number) => Array.from({ length: n }, (_, i) => {
    const entity: EntityRecord = { ...duck, id: `duck-r${i}`, transform: { ...duck.transform, position_m: { x: -1.5 + 0.2 * (i % 12), y: 0.9 + 0.2 * Math.floor(i / 12), z: 0.3 } } };
    return { entity, recipe: duckRuntime.body!(entity) };
  });
  const world = await Box3DWorld.create(scene, ducks(GPU_RIGID_BODY_CAPACITY), 1);
  try { assert.equal(world.renderBodies().length, GPU_RIGID_BODY_CAPACITY); } finally { world.destroy(); }
  await assert.rejects(Box3DWorld.create(scene, ducks(GPU_RIGID_BODY_CAPACITY + 1), 1), new RegExp(`support ${GPU_RIGID_BODY_CAPACITY} physical bodies per scene .* got ${GPU_RIGID_BODY_CAPACITY + 1}`));
});

test('every level builds within the rigid roster and the net\'s contact frames', async () => {
  for (const level of DUCK_NET_LEVELS) {
    const { scene, entries } = planned(level);
    const world = await Box3DWorld.create(scene, entries, 1);
    try {
      const bodies = world.renderBodies().length;
      assert.ok(bodies <= GPU_RIGID_BODY_CAPACITY, `level ${level}: ${bodies} physical bodies`);
      // The net's document contacts every physical body but its own poles (which it attaches to): within its frames.
      assert.ok(bodies <= CLOTH_EXT_FRAMES, `level ${level}: ${bodies} bodies against the net's ${CLOTH_EXT_FRAMES} frames`);
    } finally { world.destroy(); }
  }
});
