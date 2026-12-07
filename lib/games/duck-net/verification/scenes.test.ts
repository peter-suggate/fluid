/**
 * Duck Net's levels and ducks (CPU): every level is a valid brick-engine scene the app can host with the cloth
 * capability; its net is a coupled cloth held by the two poles; the ducks start afloat in the creek upstream of the
 * falls, the basket stands on the bank inside the net's reach; terrain is whole-cell fills only (the cloth's scene
 * contact supports fills); the duck skin draws inside the body's box without changing its collision shape, and an
 * unknown appearance or a duck skin on another shape fails validation; a tip raises the net's `tipPole`, so the catch
 * rolls out over the bank-side pole, which reaches over the basket, and an unknown `tipPole` fails validation.
 */
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { validateScene } from '../../../core/model';
import { sceneDocument } from '../../../core/scene-definition';
import { getSceneDefinition } from '../../../core/scenes';
import { nbEngineChoice } from '../../../methods/narrow-band/brick-method';
import { interactionCatalog } from '../../../interaction/installed';
import { interactionScene } from '../../../interaction/adapters/scene';
import { SceneInteractionHost } from '../../../interaction/runtime/host';
import { sceneClothCoupled } from '../../../cloth/coupling';
import { CLOTH_CONTAINER_SHELL_FRICTION, clothSolidSourceForScene } from '../../../cloth/contact/scene-solids';
import { clothSceneMovingSolids } from '../../../cloth/scene-contact';
import { solidVoxelShellForScene } from '../../../core/scene-lattice';
import { proceduralSolidField } from '../../../core/procedural-solid';
import { brickBoundaryImage } from '../../../methods/narrow-band/brick-boundary.wgsl';
import { rigidAppearanceSkin } from '../../../core/rigid-appearance';
import { ROCK_DUCK_RENDER_SHAPE, RUBBER_DUCK_RENDER_SHAPE } from '../../../core/rubber-duck-render';
import duckAsset from '../../../core/imported-assets/rubber-duck.generated.json';
import { duckRuntime, RUBBER_DUCK, STONE_DUCK } from '../duck';
import { NET_POLE, netKind, netRuntime, poleRuntime } from '../net';
import { sampledBodyGeometry } from '../../../core/sampled-body';
import { loadDuckNetModels } from './models';
import { brickSceneSetup } from '../../../methods/narrow-band/brick-scene';
import { BRICK_STATIC_EDIT_K } from '../../../methods/narrow-band/brick-static.wgsl';
import { uniformNarrowBandMethod } from '../../../methods/uniform/uniform-narrow-band-method';
import { resolveMethodValues } from '../../../core/method-contract';
import { DUCK_NET_LEVELS, ROCK_DUCK_DENSITY, createDuckNetScene, duckNetSceneId, duckNetTerrainPatches } from '../scene';
import data from '../duck-net.generated.json';

// The ducks' and poles' bodies are their models (the app's loader registers them before any body is built).
loadDuckNetModels();

test('every Duck Net level is a valid brick-engine scene whose plan the app hosts with the cloth', () => {
  for (const level of DUCK_NET_LEVELS) {
    const scene = sceneDocument(getSceneDefinition(duckNetSceneId(level)));
    assert.deepEqual(validateScene(scene), [], `level ${level}`);
    assert.equal(nbEngineChoice(interactionScene(scene)).ran, 'brick', `level ${level}`);
    assert.ok(sceneClothCoupled(scene), 'the net runs coupled to the world');
    const host = new SceneInteractionHost(scene, {});
    const capabilities = host.hostCapabilities(scene);
    assert.ok(capabilities.includes('cloth') && capabilities.includes('box3d'));
    // The app's host: the catalog's own capabilities (scene, ...) and this scene's (box3d, cloth, ...).
    const offered = [...new Set([...interactionCatalog.hostCapabilities, ...capabilities])];
    const plan = interactionCatalog.planDocument(scene.interaction!, offered);
    assert.ok(plan.requiredHostCapabilities.includes('cloth'), 'the net asks for the cloth');
    const [net] = scene.cloth!;
    const bodies = new Set(net!.attachments!.map(a => a.body));
    assert.deepEqual([...bodies].sort(), ['interactive:pole-left', 'interactive:pole-right']);
    assert.equal(net!.attachments!.length, 2 * 12, 'each pole holds its whole side edge');
    assert.equal(scene.container.top, 'open');
  }
  const ducks = (level: 1 | 2 | 3) => createDuckNetScene(level).interaction!.entities.filter(e => e.kind === 'duck.duck');
  assert.deepEqual([1, 2, 3].map(l => ducks(l as 1).length), [5, 7, 9]);
  assert.deepEqual([1, 2, 3].map(l => ducks(l as 1).filter(d => d.config.rock === true).length), [0, 2, 3]);
});

test('the net meets the creek\'s banks and bed with its own friction; a cloth without one fails the build', () => {
  for (const level of DUCK_NET_LEVELS) {
    const scene = createDuckNetScene(level), [net] = scene.cloth!;
    const mu = net!.solver!.solidFriction!;
    assert.ok(mu > 0, 'the net authors its friction on the box fills');
    assert.deepEqual(clothSceneMovingSolids(scene), [], 'the ducks and poles meet the net through its external terms, not as scene solids');
    const source = clothSolidSourceForScene(scene, { band_m: 0.01, boxFriction_mu: mu });
    const shell = solidVoxelShellForScene(scene).length;
    assert.equal(source.parts!.length, scene.solidVoxels.length, 'every solid is a contact part');
    assert.deepEqual([...new Set(source.parts!.map(p => p.mu))].sort(), [CLOTH_CONTAINER_SHELL_FRICTION, mu].sort());
    assert.equal(source.parts!.filter(p => p.mu === mu).length, scene.solidVoxels.length - shell, 'the terrain fills take the net\'s friction');
    assert.throws(() => clothSolidSourceForScene(scene, { band_m: 0.01 }), /no authored cloth friction/);
    assert.throws(() => clothSolidSourceForScene(scene, { band_m: 0.01, boxFriction_mu: -1 }), /non-negative/);
  }
});

test('the terrain fills are published as a voxel-collision boundary the fluid and the net both collide with', () => {
  for (const level of DUCK_NET_LEVELS) {
    const scene = createDuckNetScene(level), b = scene.solidBoundary!;
    const terrain = scene.solidVoxels.length - solidVoxelShellForScene(scene).length;
    assert.equal(b.collision, 'voxels', 'the voxels collide; the boundary\'s field is drawn only');
    assert.equal(b.patchCount, terrain, 'the prefix is exactly the authored terrain fills');
    assert.deepEqual(b.bricks, []);
    assert.ok(proceduralSolidField(scene), 'the prefix matches its patches (look.ts may replace the drawn bed)');
    assert.equal(brickBoundaryImage(scene), undefined, 'the fluid collides with the voxels, not a field');
    // The net reads the same voxels: the prefix's fills as lattice boxes with the net's friction, not an analytic stand-in.
    const mu = scene.cloth![0]!.solver!.solidFriction!;
    const source = clothSolidSourceForScene(scene, { band_m: 0.01, boxFriction_mu: mu });
    assert.ok(source.parts!.every(p => p.kind === 'lattice-box'));
    assert.equal(source.parts!.filter(p => p.mu === mu).length, b.patchCount);
    // A cut into the bed after the boundary is a clear the net must not silently ignore.
    const cut = { ...scene, solidVoxels: [...scene.solidVoxels, { operation: 'clear' as const, minimum: [10, 0, 10] as [number, number, number],
      maximumExclusive: [12, 4, 12] as [number, number, number], materialId: 0 }] };
    assert.throws(() => clothSolidSourceForScene(cut, { band_m: 0.01, boxFriction_mu: mu }), /solid edits under cloth are not supported/);
  }
});

test('the rubber ducks wait on the -z bank and the rock ducks lie in the creek, upstream of the net, the basket on the bank within the net\'s reach, the falls below the lip', () => {
  for (const level of DUCK_NET_LEVELS) {
    const authored = (data as unknown as { levels: { number: number; markers: any }[] }).levels.find(l => l.number === level)!.markers;
    const { creek, net, basket, falls } = authored;
    for (const d of authored.ducks) {
      // Rubber ducks are tossed into the spring one at a time (release.test.ts); until then they sit on the far bank.
      if (d.id.startsWith('rock')) assert.ok(Math.abs(d.p[2]) < creek.halfWidth - 0.05 && d.p[0] < net.maxX && d.p[1] > creek.water, `${d.id} in the creek upstream`);
      else assert.ok(d.p[2] < -creek.halfWidth && d.p[0] < net.maxX && d.p[1] > creek.bank, `${d.id} waits on the -z bank, upstream`);
    }
    assert.ok(basket.min[1] >= creek.bank - 1e-9 && basket.min[2] > creek.halfWidth, 'the basket stands on the bank');
    const bx = (basket.min[0] + basket.max[0]) / 2, bz = (basket.min[2] + basket.max[2]) / 2;
    assert.ok(bx >= net.minX && bx <= net.maxX && bz >= net.minZ && bz <= net.maxZ + 1e-9, 'the net reaches over the basket');
    assert.ok(falls.min[0] > creek.falls_x && falls.max[1] < creek.bed, 'the falls sensor is in the plunge pool, below the lip');
    assert.ok(net.carryY > creek.bank + 0.15, 'the carried net clears the banks');
  }
});

test('a tip raises the tipPole and drops the other, so the catch rolls out over the bank-side pole, which reaches over the basket; an unknown tipPole fails', () => {
  const tick = (config: Record<string, unknown>) => {
    const spread = config.spread as number, y = config.carryY as number, x = config.homeX as number, z = config.homeZ as number;
    const body = (entityId: string, bodyId: number, side: number) => ({ entityId, bodyId, bodyGeneration: 1,
      transform: { position_m: { x, y, z: z + side * spread / 2 }, orientation: { x: 0, y: 0, z: 0, w: 1 } },
      linearVelocity_m_s: { x: 0, y: 0, z: 0 }, angularVelocity_rad_s: { x: 0, y: 0, z: 0 } });
    const impulses: { bodyId: number; linear_N_s: { y: number } }[] = [];
    const ctx = { dt_s: 1 / 60, entity: { id: 'net' }, behavior: { id: 'net', config }, pointer: undefined,
      snapshot: { bodies: [body('pole-left', 1, -1), body('pole-right', 2, 1)] },
      input: { actions: [{ entityId: 'net', behaviorId: 'net', actionId: 'tip', value: true }] },
      enqueue: (command: any) => impulses.push(command) };
    netRuntime.create(undefined as any, undefined as any).tick('before-physics' as any, ctx as any);
    const lift = (id: number) => impulses.find(i => i.bodyId === id)!.linear_N_s.y;
    return { left: lift(1), right: lift(2) };
  };
  for (const level of DUCK_NET_LEVELS) {
    const entities = createDuckNetScene(level).interaction!.entities;
    const net = entities.find(e => e.id === 'net')!.config as Record<string, any>, basket = entities.find(e => e.id === 'basket')!.transform.position_m;
    assert.equal(net.tipPole, 'left', `level ${level}: the basket is on the +z bank, so the -z pole rises`);
    const lifted = tick(net);
    assert.ok(lifted.left > lifted.right, `level ${level}: tipping raises the left pole (${lifted.left} against ${lifted.right} N s)`);
    // The right pole (centre + spread / 2 at yaw 0) is the low edge: the net can put it over the bowl's centre.
    const centreZ = basket.z - net.spread / 2;
    assert.ok(basket.z > 0 && centreZ >= net.minZ && centreZ <= net.maxZ && basket.x >= net.minX && basket.x <= net.maxX,
      `level ${level}: the low pole reaches over the basket (centre z ${centreZ.toFixed(3)} in [${net.minZ}, ${net.maxZ}])`);
    // The low pole drops by tipDrop, so the cloth slackens over it rather than dragging the poles together.
    assert.ok(net.tipDrop > 0 && lifted.right < tick({ ...net, tipDrop: 0 }).right, `level ${level}: the low pole drops on a tip`);
    // Carried, the catch (about 0.11 m under the poles) clears the bank and the basket's rim; tipped, the raised pole
    // keeps the netting inside the container, the cloth's solid field (it fails on leaving it).
    const scene = createDuckNetScene(level), basketE = entities.find(e => e.id === 'basket')!, rim = basketE.transform.position_m.y + (basketE.config as any).rim;
    const bank = (data as any).levels.find((l: any) => l.number === level).markers.creek.bank;
    assert.ok(net.carryY - 0.11 > rim + 0.03 && net.carryY - 0.11 > bank + 0.1, `level ${level}: the carried catch clears the rim (${rim.toFixed(3)}) and the bank`);
    assert.ok(net.carryY + net.tipLift <= scene.container.height_m - 0.02, `level ${level}: a tip keeps the net inside the container`);
    assert.ok(net.carryY - net.tipDrop > rim - 0.05, `level ${level}: the low pole stays at the rim, over the bowl`);
    const right = tick({ ...net, tipPole: 'right' });
    assert.ok(right.right > right.left, `level ${level}: tipPole right raises the right pole`);
  }
  assert.ok(netKind.schema.validate({ ...netKind.schema.defaults, tipPole: 'up' }).length > 0, 'an unknown tipPole fails validation');
  assert.ok(netKind.schema.validate({ ...netKind.schema.defaults, tipDrop: -0.1 }).length > 0, 'a negative tipDrop fails validation');
});

test('terrain is whole-cell fills from the container corner, and anything else fails', () => {
  const scene = createDuckNetScene(1), h = scene.voxelDomain.finestCellSize_m;
  const [floor] = duckNetTerrainPatches(scene, [{ op: 'fill', min: [-1.6, 0, -0.72], max: [1.6, h, 0.72], material: 'terrain' }]);
  assert.deepEqual(floor, { operation: 'fill', minimum: [0, 0, 0], maximumExclusive: [80, 1, 36], materialId: 2 });
  assert.throws(() => duckNetTerrainPatches(scene, [{ op: 'clear', min: [0, 0, 0], max: [0.1, 0.1, 0.1] } as never]), /not a fill/);
  assert.throws(() => duckNetTerrainPatches(scene, [{ op: 'fill', min: [0, 0, 0], max: [0, 0.1, 0.1], material: 'terrain' }]), /empty/);
  assert.throws(() => duckNetTerrainPatches(scene, [{ op: 'fill', min: [0, 0, 0], max: [0.1, 0.1, 0.1], material: 'lava' as never }]), /not a voxel material/);
});

test('a duck is its model\'s sampled-volume body (rubber or stone), held by Box3D\'s proxy boxes; so is each net pole', () => {
  loadDuckNetModels();
  const scene = createDuckNetScene(2);
  for (const record of scene.interaction!.entities.filter(e => e.kind === 'duck.duck')) {
    const recipe = duckRuntime.body!(record.behaviors[0]! as never);
    const spec = record.config.rock === true ? STONE_DUCK : RUBBER_DUCK;
    assert.deepEqual(recipe.sampledVolume, spec);
    assert.equal(recipe.appearance, undefined, 'the model draws itself');
    assert.ok(recipe.colliders!.length > 0 && recipe.cuts!.length === 0);
    // Box3D's proxy weighs what the model does at the duck's density.
    const mass = recipe.colliders!.reduce((m, c) => m + c.density_kg_m3! * c.dimensions_m.x * c.dimensions_m.y * c.dimensions_m.z, 0);
    const model = sampledBodyGeometry(spec).massProperties(recipe.density!).mass_kg;
    assert.ok(Math.abs(mass - model) < 5e-3 * model, `proxy mass ${mass} against the model's ${model}`);
  }
  assert.ok(sampledBodyGeometry(RUBBER_DUCK).massProperties(160).mass_kg < sampledBodyGeometry(RUBBER_DUCK).massProperties(1000).mass_kg / 2, 'a rubber duck floats high');
  assert.ok(sampledBodyGeometry(STONE_DUCK).massProperties(ROCK_DUCK_DENSITY).mass_kg > sampledBodyGeometry(STONE_DUCK).massProperties(1000).mass_kg, 'a stone duck sinks');
  for (const record of scene.interaction!.entities.filter(e => e.kind === 'duck.pole')) {
    const recipe = poleRuntime.body!(record.behaviors[0]! as never);
    assert.deepEqual(recipe.sampledVolume, NET_POLE);
    assert.ok(recipe.colliders!.length > 0);
  }
  // The physics scene the fluid gets: each duck and pole once, as its geometry.
  const bodies = interactionScene(scene).rigidBodies.filter(b => b.id.startsWith('interactive:'));
  assert.equal(bodies.length, 7 + 2 + 1, 'seven ducks, two poles, the basket');
  for (const b of bodies) assert.equal(b.shape, 'sampled-volume', b.id);
  // A model nobody loaded fails explicitly, never an empty body.
  assert.throws(() => sampledBodyGeometry({ asset: 'brook-no-such-duck', scale: 1, shell_m: 0.05 }));
});

test('the renderer\'s duck skins: a duck skin on a box draws, on another shape fails', () => {
  const body = { id: 'd', name: 'd', shape: 'box' as const, dimensions_m: { x: 0.09, y: 0.07, z: 0.075 }, position_m: { x: 0, y: 1, z: 0 }, orientation: { w: 1, x: 0, y: 0, z: 0 },
    density_kg_m3: 160, friction: 0.6, restitution: 0.2, linearVelocity_m_s: { x: 0, y: 0, z: 0 }, angularVelocity_rad_s: { x: 0, y: 0, z: 0 }, motion: 'dynamic' as const };
  assert.deepEqual(rigidAppearanceSkin({ ...body, appearance: 'rubber-duck' })?.shape, RUBBER_DUCK_RENDER_SHAPE);
  assert.deepEqual(rigidAppearanceSkin({ ...body, appearance: 'rock-duck' })?.shape, ROCK_DUCK_RENDER_SHAPE);
  assert.deepEqual(rigidAppearanceSkin({ ...body, appearance: 'rubber-duck' })?.half, [0.045, 0.035, 0.0375]);
  // Every authored part lies inside the authored box (the renderer's bound and the body's box).
  for (const p of duckAsset.parts) {
    // The rotated ellipsoid's reach along axis i: |row i of R diag(d)| (q is w, x, y, z).
    const [w, x, y, z] = p.q as [number, number, number, number];
    const R = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]];
    for (let i = 0; i < 3; i++) {
      const reach = Math.hypot(...[0, 1, 2].map(j => R[i]![j]! * p.d[j]!));
      assert.ok(Math.abs(p.p[i]!) + reach <= duckAsset.extent[i]! + 1e-9, `${p.name} inside the duck box (axis ${i})`);
    }
  }
  const withDuck = (shape: 'sphere' | 'box', appearance: string) => {
    const s = createDuckNetScene(1);
    s.rigidBodies = [{ ...body, shape, appearance: appearance as 'rubber-duck' }];
    return validateScene(s).filter(e => /appearance/i.test(e));
  };
  assert.deepEqual(withDuck('box', 'rubber-duck'), []);
  assert.ok(withDuck('sphere', 'rubber-duck').length > 0, 'a duck skin needs a box body');
  assert.ok(withDuck('box', 'goose').length > 0, 'an unknown appearance fails');
});

test('each level\'s authored pools come from its played round, and K fits every brick its voxels cut', () => {
  // Pools from H.PEAK_* on played rounds plus 25% (scene.ts); K is the static cut bricks + 64 (brickSceneSetup's rule).
  const values = resolveMethodValues(uniformNarrowBandMethod, 'balanced', { ...uniformNarrowBandMethod.appDefaults, timeStep: 'scene', rigidCoupling: 'on' });
  for (const level of DUCK_NET_LEVELS) {
    const scene = sceneDocument(getSceneDefinition(duckNetSceneId(level))), pools = scene.fluid.brickPools!;
    const built = brickSceneSetup(interactionScene(scene), values).setup!.capacities;
    const open = { ...scene, fluid: { ...scene.fluid, brickPools: { f: 1e6, c: 64, b: 4, k: 1, particles: 1024 } } };
    const cut = brickSceneSetup(interactionScene(open), values).setup!.capacities.k - BRICK_STATIC_EDIT_K;
    assert.equal(built.k, pools.k, `level ${level}: K is the authored pool`);
    assert.ok(built.k >= cut + BRICK_STATIC_EDIT_K, `level ${level}: K ${built.k} under ${cut} cut bricks + ${BRICK_STATIC_EDIT_K}`);
    assert.ok(pools.particles < 40000 && pools.f < 320, `level ${level}: pools sized to the round, not the old 262144-particle guess`);
  }
});
