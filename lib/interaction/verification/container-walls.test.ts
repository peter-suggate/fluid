import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createEmptyScene } from '../../core/empty-scene';
import type { RigidBodyDescription, SceneDescription, Vec3 } from '../../core/model';
import { containerMirrorPlanes, containerWallPlanes } from '../../core/rigid-assembly-contact';
import { Box3DWorld, containerWallBoxes } from '../adapters/box3d/world';

// The interactive (Box3D) world's container walls: the rigid kernel's planes (containerWallPlanes) as static boxes
// wholly outside the container. Without them a native body left the tank the fluid's walls hold in.
const R = .1;
function tank(walls?: "none", top: "open" | "closed" = "open"): SceneDescription {
  const scene = createEmptyScene({ extents_m: { x: 2, y: 2, z: 2 }, finestCellSize_m: .25 });
  // The empty scene authors a one-cell voxel shell; drop it so only the container's own walls hold the ball.
  scene.scenery = undefined; scene.solidVoxels = []; scene.solidBoundary = undefined; scene.container.top = top;
  if (walls) scene.container.walls = walls;
  return scene;
}
function ball(position_m: Vec3, linearVelocity_m_s: Vec3): RigidBodyDescription {
  return { id: 'ball', name: 'Ball', shape: 'sphere', motion: 'dynamic', dimensions_m: { x: R, y: R, z: R }, position_m, orientation: { x: 0, y: 0, z: 0, w: 1 },
    density_kg_m3: 500, friction: .5, restitution: 0, linearVelocity_m_s, angularVelocity_rad_s: { x: 0, y: 0, z: 0 } };
}
async function run(scene: SceneDescription, seconds: number, between?: (world: Box3DWorld, t: number) => void) {
  const world = await Box3DWorld.create(scene, [], 1);
  const path: Vec3[] = [];
  try {
    for (let i = 0; i < Math.round(seconds * 60); i++) {
      between?.(world, i / 60);
      world.step(1 / 60);
      path.push({ ...world.snapshots()[0]!.transform.position_m });
    }
  } finally { world.destroy(); }
  return path;
}

test('container walls: the native boxes are the rigid kernel planes, outside the container, and "none" or free space has none', () => {
  const closed = tank(undefined, "closed").container;
  assert.deepEqual(containerWallPlanes(closed), containerMirrorPlanes(closed));
  assert.equal(containerWallPlanes(closed).length, 6);
  assert.equal(containerWallPlanes(tank().container).length, 5);
  assert.deepEqual(containerWallPlanes(tank("none").container), []);
  assert.deepEqual(containerWallPlanes({ ...closed, boundary: "free-space" }), []);
  assert.throws(() => containerWallPlanes({ ...closed, walls: "glass" }), /only omitted or "none"/);
  const boxes = containerWallBoxes(closed);
  // Every box's inner face lies on a kernel plane; each plane's boxes cover its face of the container and a margin
  // past it (sampled), and no box is large enough to upset Box3D (about 100 m across).
  const planes = containerWallPlanes(closed), lo = [-1, 0, -1], hi = [1, 2, 1];
  const face = (box: typeof boxes[number], k: number) => {
    const { normal, offset } = planes[k]!, c = [box.center.x, box.center.y, box.center.z], h = [box.half.x, box.half.y, box.half.z];
    return Math.abs(normal.reduce((sum, n, a) => sum + n * c[a]! + Math.abs(n) * h[a]!, 0) - offset) < 1e-9;
  };
  for (const box of boxes) {
    assert.equal(planes.filter((_, k) => face(box, k)).length, 1, 'each box lies against exactly one plane');
    assert.ok(Math.max(box.half.x, box.half.y, box.half.z) <= 20, 'no box exceeds the native size limit');
  }
  planes.forEach(({ normal }, k) => {
    const mine = boxes.filter(box => face(box, k)), [u, v] = [0, 1, 2].filter(a => normal[a] === 0) as [number, number];
    for (let i = 0; i <= 20; i++) for (let j = 0; j <= 20; j++) {
      const p = [0, 0, 0]; p[u] = lo[u]! - 1.5 + (hi[u]! - lo[u]! + 3) * i / 20; p[v] = lo[v]! - 1.5 + (hi[v]! - lo[v]! + 3) * j / 20;
      assert.ok(mine.some(({ center, half }) => [center.x, center.y, center.z].every((c, a) => a !== u && a !== v || Math.abs(p[a]! - c) <= [half.x, half.y, half.z][a]! + 1e-9)),
        `plane ${k}: its walls cover ${p[u]!.toFixed(2)}, ${p[v]!.toFixed(2)}`);
    }
  });
  const overlap = boxes.filter(({ center, half }) =>
    center.x - half.x < 1 - 1e-9 && center.x + half.x > -1 + 1e-9 && center.y - half.y < 2 - 1e-9 && center.y + half.y > 1e-9 && center.z - half.z < 1 - 1e-9 && center.z + half.z > -1 + 1e-9);
  assert.deepEqual(overlap, [], 'no wall box overlaps the interior');
});

test('container walls: a garden scene and a plain scene get exactly the rigid kernel planes', () => {
  for (const environment of ["garden", "stage"] as const) {
    const scene = createEmptyScene({ extents_m: { x: 6, y: 2, z: 4 }, finestCellSize_m: .25, environment });
    const planes = containerWallPlanes(scene.container);
    assert.deepEqual(planes, containerMirrorPlanes(scene.container), `${environment}: Box3D planes equal the kernel's`);
    assert.equal(planes.length, scene.container.top === "closed" ? 6 : 5);
  }
});

test('container walls: a body driven at each side stops at the wall and rests on the floor', async () => {
  const sides: [string, Vec3, (p: Vec3) => number][] = [
    ['-x', { x: -3, y: 0, z: 0 }, p => -p.x], ['+x', { x: 3, y: 0, z: 0 }, p => p.x],
    ['-z', { x: 0, y: 0, z: -3 }, p => -p.z], ['+z', { x: 0, y: 0, z: 3 }, p => p.z],
  ];
  for (const [name, velocity, outward] of sides) {
    const scene = tank(); scene.rigidBodies = [ball({ x: 0, y: .5, z: 0 }, velocity)];
    const path = await run(scene, 2);
    const reach = Math.max(...path.map(outward)), last = path.at(-1)!;
    assert.ok(reach <= 1 - R + .02, `${name}: the ball reached ${reach.toFixed(3)} m, past the wall at 1 m less its radius`);
    assert.ok(Math.min(...path.map(p => p.y)) >= R - .02, `${name}: it never sinks through the floor`);
    assert.ok(Math.abs(last.y - R) < .01, `${name}: it rests on the floor (y ${last.y.toFixed(4)})`);
  }
});

test('container walls: a body flush against a wall at t=0 is not pushed', async () => {
  const scene = tank(); scene.rigidBodies = [ball({ x: -1 + R, y: R, z: 1 - R }, { x: 0, y: 0, z: 0 })];
  const path = await run(scene, 1);
  for (const p of path) {
    assert.ok(Math.abs(p.x - (-1 + R)) < 1e-3 && Math.abs(p.z - (1 - R)) < 1e-3, `flush ball moved to ${JSON.stringify(p)}`);
    assert.ok(Math.abs(p.y - R) < 2e-3, `flush ball left the floor: ${p.y}`);
  }
});

test('container walls: a closed lid stops a rising body, and closing the top rebuilds the walls', async () => {
  const up = { x: 0, y: 8, z: 0 };
  const open = tank(); open.rigidBodies = [ball({ x: 0, y: 1, z: 0 }, up)];
  assert.ok(Math.max(...(await run(open, 1)).map(p => p.y)) > 3, 'an open top lets it rise past the rim');
  const closed = tank(undefined, "closed"); closed.rigidBodies = [ball({ x: 0, y: 1, z: 0 }, up)];
  assert.ok(Math.max(...(await run(closed, 1)).map(p => p.y)) <= 2 - R + .02, 'the closed lid stops it');
  // Admitted open, then the container's top closes (updateSolids): the lid is built before the ball arrives.
  const shut = tank(); shut.rigidBodies = [ball({ x: 0, y: 1, z: 0 }, up)];
  const later = tank(undefined, "closed"); later.rigidBodies = shut.rigidBodies;
  const rebuilt = await run(shut, 1, (world, t) => { if (t === 0) world.updateSolids(later); });
  assert.ok(Math.max(...rebuilt.map(p => p.y)) <= 2 - R + .02, 'the rebuilt walls carry the lid');
});

test('container walls: walls "none" lets a body pass the container side', async () => {
  const scene = tank("none"); scene.rigidBodies = [ball({ x: 0, y: .5, z: 0 }, { x: 3, y: 0, z: 0 })];
  const path = await run(scene, 1);
  assert.ok(path.at(-1)!.x > 1 + R, `the ball passes x = 1 (at ${path.at(-1)!.x.toFixed(3)})`);
});
