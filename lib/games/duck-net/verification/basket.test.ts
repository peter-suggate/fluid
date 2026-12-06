/**
 * Duck Net's basket (lane N, scenes request 1): the woven basket is the basket entity's sampled-volume body,
 * the scenes agent's `brook-race-basket` model held in place by Box3D (kinematic, at rest), and nothing else. The scenery leaves it out (look.ts), so there is one
 * basket: the fluid, the net, the raster and picking read its geometry, Box3D its proxy boxes (never drawn). Under the
 * AGENTS.md scene authoring contract it is checked for hit testing on the rim, a local cut that keeps the rest, and
 * save/load/undo. A duck dropped into it rests in its bowl, and a duck sliding across the bowl is stopped by the wall.
 */
import assert from 'node:assert/strict';
import test from 'node:test';
import { parseScene, serializeScene } from '../../../core/model';
import { sampledBodyGeometry, type SampledBodyGeometry } from '../../../core/sampled-body';
import { quaternionInverseRotate } from '../../../core/rigid-body';
import { interactionCatalog } from '../../../interaction/installed';
import { interactionScene } from '../../../interaction/adapters/scene';
import type { BodyRecipe } from '../../../interaction/runtime/physics';
import woodland from '../../../core/imported-assets/metadata/duck-net-woodland.json';
import { basketRuntime, duckRuntime, inBasketBowl, RACE_BASKET } from '../duck';
import { createDuckNetScene, DUCK_NET_LEVELS } from '../scene';
import { loadDuckNetModels } from './models';

loadDuckNetModels();
const basketModel = (): SampledBodyGeometry => sampledBodyGeometry(RACE_BASKET);
type V = { x: number; y: number; z: number };
const add = (a: V, b: V): V => ({ x: a.x + b.x, y: a.y + b.y, z: a.z + b.z });

/** A dry level's planned entities, for Box3D alone (no fluid). */
function plannedLevel(level: 1 | 2 | 3) {
  const scene = createDuckNetScene(level);
  scene.systems = { ...scene.systems, fluid: false };
  const plan = interactionCatalog.planDocument(scene.interaction!, interactionCatalog.hostCapabilities);
  const basket = plan.document.entities.find(e => e.kind === 'duck.basket')!;
  return { scene, plan, basket };
}

test('there is one basket: the basket entity\'s body, at the scenes agent\'s pose, and no scenery copy', () => {
  for (const level of DUCK_NET_LEVELS) {
    const scene = createDuckNetScene(level);
    const nodes = scene.scenery!.nodes.filter(n => JSON.stringify(n).includes(RACE_BASKET.asset));
    assert.deepEqual(nodes, [], `level ${level}: the scenery draws no basket`);
    const bodies = interactionScene(scene).rigidBodies.filter(b => b.sampledVolume?.asset === RACE_BASKET.asset);
    assert.equal(bodies.length, 1, `level ${level}: one basket body`);
    const [body] = bodies, placed = woodland.instances.find(i => i.asset === RACE_BASKET.asset && i.levels.includes(level))!;
    assert.equal(body!.id, 'interactive:basket');
    assert.equal(body!.shape, 'sampled-volume');
    assert.equal(body!.motion, 'dynamic', 'a moving body to the fluid and the rasters (Box3D holds it: kinematic)');
    assert.deepEqual([body!.position_m.x, body!.position_m.y, body!.position_m.z], placed.position, 'at the authored pose');
    assert.ok(Math.abs(body!.orientation.y - Math.sin(placed.yaw / 2)) < 1e-12);
    // The fluid gets the geometry once, never Box3D's proxy boxes (no duplicate collision mesh).
    assert.equal(interactionScene(scene).rigidBodies.filter(b => b.id.startsWith('interactive:basket')).length, 1);
    assert.equal(body!.renderHidden, undefined, 'the model draws itself (its proxies are not bodies of the scene)');
  }
  // The other scenery is untouched: every other woodland instance of the level is still drawn.
  const scene = createDuckNetScene(1), others = woodland.instances.filter(i => i.levels.includes(1) && i.asset !== RACE_BASKET.asset);
  assert.equal(scene.scenery!.nodes.filter(n => JSON.stringify(n).includes('brook-')).length, others.length);
});

test('rays meet the basket\'s rim and fall through its open bowl, on the model and on Box3D\'s proxy', async () => {
  const { Box3DWorld } = await import('../../../interaction/adapters/box3d/world');
  const { scene, basket } = plannedLevel(1);
  const recipe = basketRuntime.body!(basket), g = basketModel(), pose = basket.transform;
  const world = await Box3DWorld.create(scene, [{ entity: basket, recipe }], 1);
  try {
    const axis = { x: basket.config.axisX as number, z: basket.config.axisZ as number };
    let rimHits = 0, proxyRim = 0;
    // The rim: straight down onto the wall's top, wherever the wall stands (found outward from the axis just below
    // the rim; the bowl is not quite round about it).
    for (let k = 0; k < 16; k++) {
      const a = 2 * Math.PI * k / 16, d = { x: Math.cos(a), y: 0, z: Math.sin(a) };
      const wall = g.raycastWorld(pose.position_m, pose.orientation, add(pose.position_m, { x: axis.x, y: 0.09, z: axis.z }), d, 0.3);
      if (!wall) continue;
      const r = wall.t + 0.006, origin = add(pose.position_m, { x: axis.x + r * d.x, y: 0.5, z: axis.z + r * d.z }), down = { x: 0, y: -1, z: 0 };
      const hit = g.raycastWorld(pose.position_m, pose.orientation, origin, down, 1);
      const y = hit ? hit.point.y - pose.position_m.y : -1;
      if (y > 0.2) continue; // the handle, arching over the x axis
      assert.ok(y > 0.07 && y < 0.13, `rim ray ${k} meets the wall's top at local y ${y.toFixed(3)}`);
      if (world.ray(origin, down, 1)?.entityId === 'basket') proxyRim++;
      rimHits++;
    }
    assert.ok(rimHits >= 12, `${rimHits} of 16 rim rays meet the wall's top`);
    // Box3D's proxy is the wall to a block's resolution (4 cells, 4.5 cm): its top is ragged against the rim's...
    assert.ok(proxyRim >= rimHits / 2, `Box3D's proxy meets ${proxyRim} of the ${rimHits} rim rays`);
    // ...but it closes the wall: outward from the axis, wherever the model's wall stands, the proxy stops the ray.
    let walls = 0, closed = 0;
    for (const y of [0.02, 0.05, 0.08]) for (let k = 0; k < 24; k++) {
      const a = 2 * Math.PI * k / 24, o = add(pose.position_m, { x: axis.x, y, z: axis.z }), d = { x: Math.cos(a), y: 0, z: Math.sin(a) };
      if (!g.raycastWorld(pose.position_m, pose.orientation, o, d, 0.25)) continue;
      walls++; if (world.ray(o, d, 0.25)?.entityId === 'basket') closed++;
    }
    assert.ok(walls >= 66 && closed >= walls - 2, `the proxy closes the wall: ${closed} of ${walls} outward rays`);
    // The bowl: down its axis, past the rim's height, to its floor (no lid, on the model or the proxy).
    const centre = add(pose.position_m, { x: axis.x, y: 0.5, z: axis.z }), down = { x: 0, y: -1, z: 0 };
    const floor = g.raycastWorld(pose.position_m, pose.orientation, add(centre, { x: 0, y: -0.25, z: 0 }), down, 1)!;
    assert.ok(floor && floor.point.y - pose.position_m.y < -0.07, `the bowl is open to its floor (hit at ${(floor.point.y - pose.position_m.y).toFixed(3)})`);
    const proxyFloor = world.ray(add(centre, { x: 0, y: -0.25, z: 0 }), down, 1)!;
    assert.ok(proxyFloor.point.y - pose.position_m.y < 0.01, `Box3D's proxy has no lid over the bowl (hit at ${(proxyFloor.point.y - pose.position_m.y).toFixed(3)})`);
  } finally { world.destroy(); }
});

test('a cut opens the basket\'s wall locally, keeps the rest, and survives save, load and undo', async () => {
  const { Box3DWorld } = await import('../../../interaction/adapters/box3d/world');
  const { scene, basket } = plannedLevel(1);
  const recipe = basketRuntime.body!(basket), g = basketModel(), pose = basket.transform;
  const world = await Box3DWorld.create(scene, [{ entity: basket, recipe }], 1);
  try {
    const axis = { x: basket.config.axisX as number, z: basket.config.axisZ as number };
    // A shot across the bowl at the wall's height, from outside the -z side: it lands on the visible wall.
    const origin = add(pose.position_m, { x: axis.x, y: 0.06, z: axis.z - 0.6 });
    const hit = world.shoot({ command: 'shot', origin_m: origin, velocity_m_s: { x: 0, y: 0, z: 8 }, radius_m: 0.04, flight_s: 0.5 });
    assert.equal(hit.hull, 'basket', JSON.stringify(hit));
    const body = world.bodies.get('basket')!, cuts = body.description.cuts!;
    assert.equal(cuts.length, 1);
    const cut = cuts[0]!;
    assert.ok(Math.abs(g.surfaceDistance(cut.center_m)) < 0.01, `the cut is centred on the visible wall (${g.surfaceDistance(cut.center_m).toFixed(4)})`);
    // The fluid and the raster read the same live cut list.
    assert.equal(world.renderBodies().find(b => b.description.id === 'interactive:basket')!.description.cuts!.length, 1);
    // Through the cut, a ray finds the far wall (or the floor); outside it the wall still stops it at once.
    const toward = { x: 0, y: 0, z: 1 };
    const intact = g.raycastWorld(pose.position_m, pose.orientation, origin, toward, 2)!, opened = g.raycastWorld(pose.position_m, pose.orientation, origin, toward, 2, cuts)!;
    assert.ok(opened.t > intact.t + 0.15, `through the cut the ray crosses the bowl (${opened.t.toFixed(3)} against ${intact.t.toFixed(3)})`);
    // Everything outside the cut keeps its side of the surface and its distance where the cut is farther.
    const insideCut = (p: V) => Math.abs(p.x - cut.center_m.x) <= cut.halfExtents_m.x && Math.abs(p.y - cut.center_m.y) <= cut.halfExtents_m.y && Math.abs(p.z - cut.center_m.z) <= cut.halfExtents_m.z;
    let checked = 0;
    const { min, max } = g.bounds;
    for (let i = 0; i < 3000; i++) {
      const p = { x: min.x + (max.x - min.x) * ((i * 0.618034) % 1), y: min.y + (max.y - min.y) * ((i * 0.414214) % 1), z: min.z + (max.z - min.z) * ((i * 0.732051) % 1) };
      if (insideCut(p)) continue;
      const away = Math.max(Math.abs(p.x - cut.center_m.x) - cut.halfExtents_m.x, Math.abs(p.y - cut.center_m.y) - cut.halfExtents_m.y, Math.abs(p.z - cut.center_m.z) - cut.halfExtents_m.z);
      for (const [a, b] of [[g.surfaceDistance(p, cuts), g.surfaceDistance(p)], [g.fluidDistance(p, cuts), g.fluidDistance(p)]] as const) {
        assert.equal(a < 0, b < 0, `side changed outside the cut at ${JSON.stringify(p)}`);
        if (away > Math.abs(b)) assert.equal(a, b, `distance changed outside the cut at ${JSON.stringify(p)}`);
      }
      checked++;
    }
    assert.ok(checked > 2900, `${checked} points checked`);
    // Save and load: the level's document round-trips to the same basket body (spec, pose, proxy), and the live cut
    // body (what the fluid and the raster read) round-trips with its cut to the same geometry.
    const loaded = parseScene(serializeScene(scene)), loadedBasket = loaded.interaction!.entities.find(e => e.id === 'basket')!;
    assert.deepEqual(basketRuntime.body!(loadedBasket), recipe);
    assert.deepEqual(loadedBasket.transform, basket.transform);
    const description = world.renderBodies().find(b => b.description.id === 'interactive:basket')!.description;
    const reloaded = JSON.parse(JSON.stringify(description)) as typeof description, loadedCuts = reloaded.cuts!;
    assert.deepEqual(loadedCuts, cuts);
    assert.equal(sampledBodyGeometry(reloaded.sampledVolume!), g, 'the saved spec names the loaded geometry');
    for (const p of [cut.center_m, add(cut.center_m, { x: 0.03, y: 0, z: 0 }), { x: axis.x, y: 0.06, z: axis.z + 0.16 }])
      assert.equal(g.surfaceDistance(p, loadedCuts), g.surfaceDistance(p, cuts));
    // Undo: the cut list without its last entry is the intact basket.
    const undone = loadedCuts.slice(0, -1);
    for (const p of [cut.center_m, add(cut.center_m, { x: 0.02, y: 0.01, z: 0 })]) assert.equal(g.surfaceDistance(p, undone), g.surfaceDistance(p));
    assert.ok(g.surfaceDistance(cut.center_m, cuts) > 0 && g.massProperties(500, cuts).mass_kg < g.massProperties(500).mass_kg, 'the cut opened the wall');
  } finally { world.destroy(); }
});

test('a duck dropped into the basket rests in its bowl; one sliding across the bowl is stopped by the wall', async () => {
  const { Box3DWorld } = await import('../../../interaction/adapters/box3d/world');
  const { scene, plan, basket } = plannedLevel(1);
  const pose = basket.transform, axis = { x: basket.config.axisX as number, z: basket.config.axisZ as number };
  const duckEntity = plan.document.entities.find(e => e.kind === 'duck.duck')!;
  const run = async (withBasket: boolean, start: V, velocity: V) => {
    const duck = { ...duckEntity, transform: { ...duckEntity.transform, position_m: add(pose.position_m, start), orientation: { w: 1, x: 0, y: 0, z: 0 } } };
    const entries: { entity: typeof duck; recipe: BodyRecipe }[] = [{ entity: duck, recipe: { ...duckRuntime.body!(duck), linearVelocity_m_s: velocity } }];
    if (withBasket) entries.push({ entity: basket, recipe: basketRuntime.body!(basket) });
    const world = await Box3DWorld.create(scene, entries, 1);
    try {
      const native = world.bodies.get(duck.id)!.native;
      let minY = Infinity;
      for (let i = 0; i < 180; i++) { world.step(1 / 60); minY = Math.min(minY, native.getPosition().y - pose.position_m.y); }
      if (withBasket) {
        const held = world.bodies.get('basket')!.native.getPosition();
        assert.ok(Math.hypot(held.x - pose.position_m.x, held.y - pose.position_m.y, held.z - pose.position_m.z) < 1e-6, `Box3D holds the basket where it stands (moved to ${JSON.stringify(held)})`);
      }
      const p = native.getPosition(), v = native.getLinearVelocity();
      return { local: quaternionInverseRotate(pose.orientation, { x: p.x - pose.position_m.x, y: p.y - pose.position_m.y, z: p.z - pose.position_m.z }), speed: Math.hypot(v.x, v.y, v.z), minY };
    } finally { world.destroy(); }
  };
  // Dropped from 0.3 m above the rim into the middle of the bowl: it comes to rest inside, above the floor, below the rim.
  const dropped = await run(true, { x: axis.x, y: 0.4, z: axis.z }, { x: 0, y: 0, z: 0 });
  assert.ok(inBasketBowl(basket.config, dropped.local), `the dropped duck is in the bowl (${JSON.stringify(dropped.local)})`);
  assert.ok(dropped.local.y > -0.09 && dropped.local.y < 0.1, `it rests on the bowl's floor or the bank inside it (local y ${dropped.local.y.toFixed(3)})`);
  assert.ok(dropped.speed < 0.05, `it is at rest (${dropped.speed.toFixed(3)} m/s)`);
  // Slid across the bowl at 2.5 m/s: the wall stops it inside (without the basket it leaves the bowl).
  const slide = { x: axis.x - 0.05, y: 0.06, z: axis.z }, push = { x: 2.5, y: 0, z: 0 };
  const held = await run(true, slide, push), free = await run(false, slide, push);
  assert.ok(Math.abs(held.local.x - axis.x) < 0.2 && Math.abs(held.local.z - axis.z) < 0.2, `the wall holds the sliding duck (${JSON.stringify(held.local)})`);
  assert.ok(Math.abs(free.local.x - axis.x) > 0.25, `without the basket it slides out (${JSON.stringify(free.local)})`);
});
