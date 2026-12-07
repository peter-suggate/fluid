import test from 'node:test';
import assert from 'node:assert/strict';
import { meshVolumeSurface } from '../lib/core/imported-assets/mesh-volume-surface';
import type { MeshVolume, MeshVolumeBrick } from '../lib/core/imported-assets/mesh-volume';

test('native triangle ordering preserves shared vertex addresses, winding and duplicate faces', async () => {
  const { prepareMeshVolumeSurfaces, reorderMeshVolumeTriangles } = await import('../lib/core/imported-assets/mesh-volume-surface');
  await prepareMeshVolumeSurfaces();
  // Deliberately sparse addresses: unused vertices must not shift the addresses
  // used by another LOD in the shared vertex buffer.
  const indices = new Uint32Array([10,30,50, 90,110,130, 50,30,70, 130,110,150, 10,30,50]);
  const triangles = (words: Uint32Array) => Array.from({ length: words.length / 3 }, (_, i) =>
    Array.from(words.subarray(i * 3, i * 3 + 3)).join(',')).sort();
  const before = triangles(indices);
  reorderMeshVolumeTriangles(indices);
  assert.deepEqual(triangles(indices), before, 'each oriented triangle retains its exact original indices');
  const empty = new Uint32Array();
  reorderMeshVolumeTriangles(empty);
  assert.equal(empty.length, 0);
});

test('native surface extraction shares brick seams and retains subcell geometry', () => {
  const bricks = new Map<string, MeshVolumeBrick>();
  for (let bx=0;bx<2;bx++) {
    const distance = new Float32Array(729);
    for(let z=0;z<9;z++) for(let y=0;y<9;y++) for(let x=0;x<9;x++) distance[x+9*(y+9*z)]=(y-3.25)*0.00625;
    const b: MeshVolumeBrick={origin:[bx*8,0,0],distance,geometricNormal:new Uint32Array(729),shadingNormal:new Uint32Array(729),material:new Uint32Array(729).fill(1)};
    bricks.set(b.origin.join(),b);
  }
  const volume: MeshVolume={header:{version:1,units:'metres',upAxis:'Y',asset:'plane',origin:[0,0,0],dimensions:[16,8,8],cellSize:0.00625,bandWidth:1,brickCount:2,brickCells:8,nodeStrideBytes:16,materials:[]},bricks};
  const mesh=meshVolumeSurface(volume);
  assert.equal(mesh.positions.length/3,4, "coplanar cells merge across brick seams");
  assert.equal(mesh.indices.length,6);
  for(let i=1;i<mesh.positions.length;i+=3) assert.ok(Math.abs(mesh.positions[i]!+0.75*0.00625)<1e-8);
  assert.ok([...mesh.indices].every(i=>i<mesh.positions.length/3));
  assert.equal(meshVolumeSurface(volume),mesh,'immutable assets reuse the extracted buffers');
  for(let i=0;i<mesh.indices.length;i+=3) assert.equal(new Set(mesh.indices.slice(i,i+3)).size,3);
});

test('curved native meshes keep their full resolution stream and outward winding', async () => {
  const {prepareMeshVolumeSurfaces}=await import('../lib/core/imported-assets/mesh-volume-surface');
  await prepareMeshVolumeSurfaces();
  const distance=new Float32Array(729);
  for(let z=0;z<9;z++)for(let y=0;y<9;y++)for(let x=0;x<9;x++)distance[x+9*(y+9*z)]=(Math.hypot(x-4,y-4,z-4)-2.7)*.00625;
  const brick:MeshVolumeBrick={origin:[0,0,0],distance,geometricNormal:new Uint32Array(729),shadingNormal:new Uint32Array(729),material:new Uint32Array(729).fill(1)};
  const volume:MeshVolume={header:{version:1,units:'metres',upAxis:'Y',asset:'sphere',origin:[0,0,0],dimensions:[8,8,8],cellSize:.00625,bandWidth:1,brickCount:1,brickCells:8,nodeStrideBytes:16,materials:[]},bricks:new Map([['0,0,0',brick]])};
  const mesh=meshVolumeSurface(volume), native=mesh.levels[0]!;
  assert.ok(mesh.levels.length<=7,"LOD header and levels fit the GPU instance record");
  assert.equal(native.first,0);assert.equal(native.error,0);assert.ok(native.count>100);
  for(let i=0;i<native.count;i+=3){
    const p=[0,1,2].map(j=>Array.from(mesh.positions.slice(mesh.indices[i+j]!*3,mesh.indices[i+j]!*3+3)));
    const a=p[1]!.map((v,j)=>v-p[0]![j]!),b=p[2]!.map((v,j)=>v-p[0]![j]!);
    const n=[a[1]!*b[2]!-a[2]!*b[1]!,a[2]!*b[0]!-a[0]!*b[2]!,a[0]!*b[1]!-a[1]!*b[0]!];
    assert.ok(n.reduce((s,v,j)=>s+v*p[0]![j]!,0)>0,'all native faces point out of the solid');
  }
  mesh.levels.forEach((level,i)=>{assert.equal(level.count%3,0);assert.ok(level.first+level.count<=mesh.indices.length);if(i)assert.ok(level.count<mesh.levels[i-1]!.count);});
});

test('native clusters tile a triangle list in place, keep every triangle exactly, and bound what they hold', async () => {
  const { clusterMeshSurfaceTriangles } = await import('../lib/core/imported-assets/mesh-volume-surface');
  // A 40 x 40 grid of quads, two triangles each, in a deliberately shuffled order.
  const n = 40, positions = new Float32Array((n + 1) * (n + 1) * 3), quads: number[][] = [];
  for (let y = 0; y <= n; y++) for (let x = 0; x <= n; x++) positions.set([x * .1, Math.sin(x + y) * .01, y * .1], (y * (n + 1) + x) * 3);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const a = y * (n + 1) + x; quads.push([a, a + 1, a + n + 1], [a + 1, a + n + 2, a + n + 1]); }
  for (let i = quads.length - 1, seed = 7; i > 0; i--) { seed = (seed * 1103515245 + 12345) >>> 0; const j = seed % (i + 1); [quads[i], quads[j]] = [quads[j]!, quads[i]!]; }
  const source = new Uint32Array(quads.flat());
  const triangles = (words: Uint32Array) => Array.from({ length: words.length / 3 }, (_, i) => Array.from(words.subarray(i * 3, i * 3 + 3)).join(','));
  for (const size of [128, 37, 1]) {
    const indices = source.slice(), clusters = clusterMeshSurfaceTriangles(positions, indices, size);
    assert.deepEqual(triangles(indices).sort(), triangles(source).sort(), 'every oriented triangle keeps its exact indices');
    let next = 0;
    for (const cluster of clusters) {
      assert.equal(cluster.first, next, 'clusters tile the list in order'); assert.ok(cluster.count >= 1 && cluster.count <= size);
      for (let k = cluster.first * 3; k < (cluster.first + cluster.count) * 3; k++) for (let j = 0; j < 3; j++)
        assert.ok(Math.abs(positions[indices[k]! * 3 + j]! - cluster.centre[j]!) < cluster.half[j]!, 'the box holds each vertex past rounding');
      next += cluster.count;
    }
    assert.equal(next, quads.length);
    const again = source.slice();
    assert.deepEqual(clusterMeshSurfaceTriangles(positions, again, size), clusters, 'the cut is deterministic');
    assert.deepEqual(again, indices);
    if (size === 128) {
      // Spatial: a cluster spans a small patch of the 4 m grid, never a long strip.
      assert.equal(clusters.length, Math.ceil(quads.length / 128));
      for (const cluster of clusters) assert.ok(Math.max(cluster.half[0], cluster.half[2]) < .65, `compact cluster ${JSON.stringify(cluster.half)}`);
    }
  }
  assert.deepEqual(clusterMeshSurfaceTriangles(positions, new Uint32Array()), []);
  assert.throws(() => clusterMeshSurfaceTriangles(positions, new Uint32Array(4)), /multiple of three/);
  assert.throws(() => clusterMeshSurfaceTriangles(positions, source.slice(), 0), /cluster size/);
});

test('native surfaces publish the clusters of their full-resolution level', async () => {
  const { prepareMeshVolumeSurfaces, MESH_SURFACE_CLUSTER_TRIANGLES } = await import('../lib/core/imported-assets/mesh-volume-surface');
  await prepareMeshVolumeSurfaces();
  const distance = new Float32Array(729);
  for (let z = 0; z < 9; z++) for (let y = 0; y < 9; y++) for (let x = 0; x < 9; x++) distance[x + 9 * (y + 9 * z)] = (Math.hypot(x - 4, y - 4, z - 4) - 3.1) * .00625;
  const brick: MeshVolumeBrick = { origin: [0, 0, 0], distance, geometricNormal: new Uint32Array(729), shadingNormal: new Uint32Array(729), material: new Uint32Array(729).fill(1) };
  const volume: MeshVolume = { header: { version: 1, units: 'metres', upAxis: 'Y', asset: 'ball', origin: [0, 0, 0], dimensions: [8, 8, 8], cellSize: .00625, bandWidth: 1, brickCount: 1, brickCells: 8, nodeStrideBytes: 16, materials: [] }, bricks: new Map([['0,0,0', brick]]) };
  const mesh = meshVolumeSurface(volume), native = mesh.levels[0]!;
  assert.ok(mesh.clusters.length > 1, 'the fixture needs more than one cluster');
  let next = 0;
  for (const cluster of mesh.clusters) {
    assert.equal(cluster.first, next); assert.ok(cluster.count <= MESH_SURFACE_CLUSTER_TRIANGLES);
    for (let k = native.first + cluster.first * 3; k < native.first + (cluster.first + cluster.count) * 3; k++) for (let j = 0; j < 3; j++)
      assert.ok(Math.abs(mesh.positions[mesh.indices[k]! * 3 + j]! - cluster.centre[j]!) < cluster.half[j]!);
    next += cluster.count;
  }
  assert.equal(next * 3, native.count, 'the clusters cover level zero exactly');
});
