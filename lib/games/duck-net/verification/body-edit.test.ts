/**
 * The editor on the entities' sampled bodies (lane N, 2026-12-08, the coordinator's ruling on the sampled-body gap).
 * Under the AGENTS.md scene authoring contract the drawn ducks, poles and basket are visible surfaces, so the editor's
 * shared picking (visibleToolSurface) must find them before the bank behind, and its carve strokes must cut them
 * locally, through the same geometry path the fluid, the raster and the cloth read:
 * - picking: a ray onto a duck meets the duck, nearer than the bank it would otherwise meet;
 * - a square-nib erase into the basket's wall is a body-local box cut held on the basket's entity (EntityRecord.cuts):
 *   the wall opens there, the rest of the basket keeps its surface, and every other body is untouched;
 * - save, load and undo: the cut round-trips through the document, and the document before the stroke is the intact
 *   basket;
 * - a round nib (an ellipsoid stroke) that meets a body fails explicitly (bodies take box cuts only), while one that
 *   meets no body carves as before;
 * - a played game's digs and impacts (`bodies: 'pass'`) and the render worker's replay leave the bodies to the round:
 *   no cut reaches the document, and a round nib is not refused;
 * - a stroke that would take a body past BODY_CUT_CAPACITY fails explicitly;
 * - on load, an unknown cut kind, a malformed box, or cuts on an entity whose body takes none fail explicitly; old
 *   documents (no cuts) load unchanged.
 */
import assert from 'node:assert/strict';
import test from 'node:test';
import { interactionCatalog } from '../../../interaction/installed';
import { interactionScene } from '../../../interaction/adapters/scene';
import { parseScene, serializeScene, type SceneDescription, type Vec3 } from '../../../core/model';
import { sampledBodyGeometry } from '../../../core/sampled-body';
import { sceneCellSizes_m } from '../../../core/scene-lattice';
import { sceneWithSolidStroke, type SolidWorldVoxelPatch } from '../../../core/solid-world';
import { subcellEllipsoidPatch } from '../../../core/solid-patch/ellipsoid-bounds';
import { visibleToolSurface } from '../../../core/voxel-editor/surface';
import { extendSolidEditScene } from '../../../core/voxel-editor/solid-edit-scene-cache';
import { BODY_CUT_CAPACITY } from '../../../core/solid-cuts';
import { shapeDescription } from '../../../interaction/runtime/physics';
import { RACE_BASKET, fallsRuntime } from '../duck';
import { createDuckNetScene } from '../scene';
import { loadDuckNetModels } from './models';
import { registerSceneMeshAssets } from '../../../../tools/blender/register-assets';

loadDuckNetModels();
void interactionCatalog;
const down = { x: 0, y: -1, z: 0 };
const bodyOf = (scene: SceneDescription, entityId: string) => interactionScene(scene).rigidBodies.find(b => b.id === `interactive:${entityId}`)!;
const entityOf = (scene: SceneDescription, id: string) => scene.interaction!.entities.find(e => e.id === id)!;
/** The stroke's lattice box: `size` cells about a point (as the pen stamps it). */
function cellsAbout(scene: SceneDescription, p: Vec3, size: number): [[number, number, number], [number, number, number]] {
  const cell = sceneCellSizes_m(scene), origin = [-scene.container.width_m / 2, 0, -scene.container.depth_m / 2];
  const min = (['x', 'y', 'z'] as const).map((a, i) => Math.round((p[a] - origin[i]!) / cell[i]! - size / 2)) as [number, number, number];
  return [min, [min[0] + size, min[1] + size, min[2] + size]];
}
/** A ray from outside the basket's -z side toward its axis, at the wall's mid height (its frame's y 0.06). */
function wallRay(scene: SceneDescription) {
  const pose = entityOf(scene, 'basket').transform.position_m;
  return { origin: { x: pose.x, y: pose.y + 0.06, z: pose.z - 0.6 }, direction: { x: 0, y: 0, z: 1 } };
}

test('picking meets a duck before the bank behind it', async () => {
  // The queued ducks sit under the bank's moss until the scenes agent clears the queue strip (progress-scenes.md,
  // Requests, 2026-12-08), where the moss is rightly the nearest surface; lift duck-1 clear of it, over the same bank.
  const built = createDuckNetScene(1), lifted = entityOf(built, 'duck-1');
  const scene = { ...built, interaction: { ...built.interaction!, entities: built.interaction!.entities.map(e => e === lifted ? { ...e, transform: { ...e.transform, position_m: { ...e.transform.position_m, y: e.transform.position_m.y + 0.18 } } } : e) } };
  await registerSceneMeshAssets(scene); // the bank is the woodland scenery's
  const duck = entityOf(scene, 'duck-1'), p = duck.transform.position_m;
  const ray = { origin: { x: p.x, y: p.y + 0.5, z: p.z }, direction: down };
  const hit = visibleToolSurface(scene, ray);
  assert.equal(hit?.entityId, 'duck-1', JSON.stringify(hit));
  assert.equal(hit!.rigidBodyId, 'interactive:duck-1');
  // Without the entities the same ray meets the bank, farther on.
  const bare = visibleToolSurface({ ...scene, interaction: { ...scene.interaction!, entities: [] } }, ray);
  assert.ok(bare && bare.entityId === undefined && bare.distance_m > hit!.distance_m + 0.02, `the bank lies behind the duck (${bare?.distance_m} vs ${hit!.distance_m})`);
  // The hit lies on the duck's drawn surface.
  const body = bodyOf(scene, 'duck-1'), g = sampledBodyGeometry(body.sampledVolume!);
  const local = { x: hit!.point.x - body.position_m.x, y: hit!.point.y - body.position_m.y, z: hit!.point.z - body.position_m.z };
  assert.ok(Math.abs(g.surfaceDistance(local)) < 0.003 || body.orientation.w !== 1, `on the surface (${g.surfaceDistance(local)})`);
});

test('a square-nib erase cuts the basket\'s wall locally, keeps everything else, and survives save, load and undo', () => {
  const base = createDuckNetScene(1), ray = wallRay(base);
  const hit = visibleToolSurface(base, ray)!;
  assert.equal(hit.entityId, 'basket', JSON.stringify(hit));
  const [minimum, maximumExclusive] = cellsAbout(base, hit.point, 2);
  const stroke: SolidWorldVoxelPatch = { operation: 'clear', minimum, maximumExclusive, affectsScenery: true };
  const edited = sceneWithSolidStroke(base, [stroke]);
  const cuts = entityOf(edited, 'basket').cuts!;
  assert.equal(cuts.length, 1, 'one cut on the basket');
  assert.equal(cuts[0]!.kind, 'box');
  assert.equal(entityOf(base, 'basket').cuts, undefined, 'the document before the stroke is untouched');
  for (const e of edited.interaction!.entities) if (e.id !== 'basket') assert.equal(e.cuts, undefined, `${e.id} keeps its body`);
  // The basket's body (what the fluid, the raster, Box3D and the cloth read) holds the cut, in its own frame.
  const body = bodyOf(edited, 'basket'), g = sampledBodyGeometry(RACE_BASKET), cut = body.cuts!.at(-1)!;
  assert.equal(body.cuts!.length, 1);
  assert.ok(g.surfaceDistance(cut.center_m, body.cuts) > 0 && g.surfaceDistance(cut.center_m) < 0.02, 'the wall opened where it was');
  // Picking sees the opening: the same ray now passes the near wall.
  const after = visibleToolSurface(edited, ray)!;
  assert.ok(after.distance_m > hit.distance_m + 0.01, `the ray passes the cut (${after.distance_m} vs ${hit.distance_m})`);
  // Everything outside the cut keeps its side and, farther than the cut, its distance.
  const inside = (p: Vec3) => (['x', 'y', 'z'] as const).every(a => Math.abs(p[a] - cut.center_m[a]) <= cut.halfExtents_m[a] * 1.8 + 1e-9);
  const { min, max } = g.bounds;
  let checked = 0;
  for (let i = 0; i < 3000; i++) {
    const p = { x: min.x + (max.x - min.x) * ((i * 0.618034) % 1), y: min.y + (max.y - min.y) * ((i * 0.414214) % 1), z: min.z + (max.z - min.z) * ((i * 0.732051) % 1) };
    if (inside(p)) continue;
    const a = g.surfaceDistance(p, body.cuts), b = g.surfaceDistance(p);
    assert.equal(a < 0, b < 0, `side changed outside the cut at ${JSON.stringify(p)}`);
    checked++;
  }
  assert.ok(checked > 2900, `${checked} points checked`);
  // Untouched fidelity: every other body is the same description as before the stroke.
  for (const b of interactionScene(base).rigidBodies) if (b.id !== 'interactive:basket') assert.deepEqual(bodyOf(edited, b.id.replace('interactive:', '')) ?? b, b, `${b.id} untouched`);
  // Save and load: the cut round-trips, and the loaded basket is the cut basket.
  const loaded = parseScene(serializeScene(edited));
  assert.deepEqual(entityOf(loaded, 'basket').cuts, cuts);
  assert.deepEqual(bodyOf(loaded, 'basket').cuts, body.cuts);
  for (const p of [cut.center_m, { x: 0, y: 0.06, z: 0.16 }]) assert.equal(g.surfaceDistance(p, bodyOf(loaded, 'basket').cuts), g.surfaceDistance(p, body.cuts));
  // Undo: the document before the stroke is the intact basket.
  assert.equal(bodyOf(base, 'basket').cuts!.length, 0);
  assert.equal(visibleToolSurface(base, ray)!.distance_m, hit.distance_m);
  // A second stroke appends to the same entity's cuts.
  const again = sceneWithSolidStroke(edited, [{ ...stroke, minimum: [minimum[0], minimum[1] + 2, minimum[2]], maximumExclusive: [maximumExclusive[0], maximumExclusive[1] + 2, maximumExclusive[2]] }]);
  assert.equal(entityOf(again, 'basket').cuts!.length, 2);
});

test('a round nib that meets a body fails explicitly; one that meets none carves as before', () => {
  const base = createDuckNetScene(1), hit = visibleToolSurface(base, wallRay(base))!;
  const [minimum, maximumExclusive] = cellsAbout(base, hit.point, 4);
  assert.throws(() => sceneWithSolidStroke(base, [{ ...subcellEllipsoidPatch(minimum, maximumExclusive, 'clear'), affectsScenery: true }]), /box cuts only/);
  // Far from every body (the far bank's corner): no body is involved, and the stroke lands.
  const far = cellsAbout(base, { x: 1.5, y: 0.75, z: 0.75 }, 4);
  const carved = sceneWithSolidStroke(base, [{ ...subcellEllipsoidPatch(far[0], far[1], 'clear'), affectsScenery: true }]);
  assert.equal(carved.solidVoxels.length, base.solidVoxels.length + 1);
  for (const e of carved.interaction!.entities) assert.equal(e.cuts, undefined);
});

test('a played game\'s strokes and the worker\'s replay leave the bodies to the round; a full body refuses another cut', () => {
  const base = createDuckNetScene(1), hit = visibleToolSurface(base, wallRay(base))!;
  const [minimum, maximumExclusive] = cellsAbout(base, hit.point, 2);
  const square: SolidWorldVoxelPatch = { operation: 'clear', minimum, maximumExclusive, affectsScenery: true };
  const round = { ...subcellEllipsoidPatch(...cellsAbout(base, hit.point, 4), 'clear'), affectsScenery: true };
  for (const [name, scene] of [
    ['a game dig', sceneWithSolidStroke(base, [square], { bodies: 'pass' })],
    ['a game\'s round dig', sceneWithSolidStroke(base, [round], { bodies: 'pass' })],
    ['the worker\'s replay', extendSolidEditScene(base, [square])],
  ] as const) {
    assert.equal(scene.interaction, base.interaction, `${name}: the entities are the document's own`);
    assert.equal(scene.solidVoxels.length, base.solidVoxels.length + 1, `${name}: the stroke lands`);
  }
  // A basket already at capacity refuses the next cut by name; one short of it takes it.
  const filler = { kind: 'box' as const, center_m: { x: 0, y: -0.3, z: 0 }, halfExtents_m: { x: 0.001, y: 0.001, z: 0.001 }, orientation: { w: 1, x: 0, y: 0, z: 0 } };
  const holding = (n: number) => ({ ...base, interaction: { ...base.interaction!, entities: base.interaction!.entities.map(e => e.id === 'basket' ? { ...e, cuts: Array(n).fill(filler) } : e) } });
  assert.throws(() => sceneWithSolidStroke(holding(BODY_CUT_CAPACITY), [square]), new RegExp(`holds ${BODY_CUT_CAPACITY} cuts, its capacity is ${BODY_CUT_CAPACITY}`));
  assert.equal(entityOf(sceneWithSolidStroke(holding(BODY_CUT_CAPACITY - 1), [square]), 'basket').cuts!.length, BODY_CUT_CAPACITY);
  // On load, more than the capacity fails explicitly.
  assert.throws(() => bodyOf(holding(BODY_CUT_CAPACITY + 1), 'basket'), /exceed/);
});

test('entity body cuts: unknown kinds, malformed boxes and cuts on a body that takes none fail explicitly; old documents load', () => {
  const scene = createDuckNetScene(1), doc = scene.interaction!;
  const box = { kind: 'box', center_m: { x: 0, y: 0.05, z: -0.15 }, halfExtents_m: { x: 0.03, y: 0.03, z: 0.03 }, orientation: { w: 1, x: 0, y: 0, z: 0 } };
  const withCuts = (id: string, cuts: unknown) => ({ ...doc, entities: doc.entities.map(e => e.id === id ? { ...e, cuts } : e) });
  assert.doesNotThrow(() => interactionCatalog.planDocument(doc, interactionCatalog.hostCapabilities), 'no cuts: loads as before');
  assert.doesNotThrow(() => interactionCatalog.planDocument(withCuts('basket', [box]), interactionCatalog.hostCapabilities));
  assert.throws(() => interactionCatalog.planDocument(withCuts('basket', [{ ...box, kind: 'sphere' }]), interactionCatalog.hostCapabilities), /unknown body cut kind "sphere"/);
  assert.throws(() => interactionCatalog.planDocument(withCuts('basket', [{ ...box, halfExtents_m: { x: 0, y: 0.03, z: 0.03 } }]), interactionCatalog.hostCapabilities), /malformed box cut/);
  assert.throws(() => interactionCatalog.planDocument(withCuts('basket', { 0: box }), interactionCatalog.hostCapabilities), /must be an array/);
  const falls = doc.entities.find(e => e.id === 'falls')!;
  assert.throws(() => shapeDescription({ ...falls, cuts: [box as never] }, fallsRuntime.body!(falls)), /takes no cuts/);
  assert.throws(() => parseScene(serializeScene({ ...scene, interaction: withCuts('basket', [{ ...box, kind: 'sphere' }]) as never })), /unknown body cut kind/);
});
