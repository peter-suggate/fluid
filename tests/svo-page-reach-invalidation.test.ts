import assert from "node:assert/strict";
import test from "node:test";
import {
  SparseSceneProxyVoxelizer, planSparseSceneRegionCells,
  type SparseSceneAxisAlignedBounds, type SparseScenePrimitive,
} from "../lib/core/webgpu-sparse-scene-proxies";
import { createSolidWorld, type SolidWorld } from "../lib/core/solid-world";
import { SparseBrickOctreeGPU, packSparseBrickPlan, planSparseBrickOctree } from "../lib/svo/features/construction/sparse-brick-octree";
import { withUniformDevice } from "./helpers/uniform-geometric";

// A fitted page surface reads voxels up to four page cells away, so a revision
// that moves the page field invalidates that far past its bounds. One that
// leaves the page image and the boundary alone takes the DMC halo only.

/** A voxelizer with a page image, its writer and boundary scripted, and no GPU. */
function fixture(capacity = 2) {
  const params = {}, arena = {}, writes = new Map<object, ArrayBuffer>();
  const primitives: never[] = [];
  // What the next setSolidWorld's page write and boundary publication report.
  const next = { uploads: 0, pageCount: 3, boundaryBytes: 0 };
  const pages = { layout: { pageCapacity: 8 }, pageCount: 3,
    write() { this.pageCount = next.pageCount; return next.uploads; } };
  const voxelizer = Object.assign(Object.create(SparseSceneProxyVoxelizer.prototype), {
    options: { primitiveCapacity: 1, dirtyRegionCapacity: capacity, dirtyBrickCapacity: 64,
      candidatesPerDirtyBrick: 1, finestLevel: 2, cellSize: [1, 1, 1], surfaceDualMarchingCubes: true,
      solidWorldLattice: { origin_m: [0, 0, 0], cellSize_m: [2, 2, 2] } },
    tree: { brickSize: 8, leafCapacity: 64, sceneGeometryOffsetBytes: 0, sceneMaterialOwnerOffsetBytes: 0,
      topologyOffsetBytes: 0, bandedLaneWordOffsets: [0, 0, 0, 0, 0], payloadLayout: { bandedBlobWords: 0 } },
    device: { queue: { writeBuffer(buffer: object, _offset: number, data: ArrayBuffer | ArrayBufferView) {
      writes.set(buffer, data instanceof ArrayBuffer ? data.slice(0) :
        data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer);
    } } },
    paramsBuffer: params, maintenanceArena: arena, publishedPrimitives: primitives, publishedBounds: [],
    unfinishedDirtyRegions: [], chunksRemaining: 0, sceneRevision: 0,
    brickBudget: 1, candidateScratchBricks: 64, dualOffsetWords: 1, encodedFrames: 0,
    dirtyRegionOffsetWords: 0, clusterCapacity: 0, fieldProgramCapacity: 0,
    // The page image, its writer and the sampled boundary, as construction leaves them.
    solidWorldLayout: {}, solidWorldPages: pages,
    solidBoundaryPublication: { publish: () => next.boundaryBytes },
    pageFieldMoved: true,
  });
  const encoder = { clearBuffer() {}, beginComputePass() {
    return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} };
  } } as unknown as GPUCommandEncoder;
  const world = { pages: [] } as unknown as SolidWorld;
  let revision = 0;
  const publish = (dirtyRegions: SparseSceneAxisAlignedBounds[], budgeted = false) => {
    voxelizer.publish({ revision: ++revision, primitives, dirtyRegions, budgeted });
    const count = new Uint32Array(writes.get(params)!)[9]!;
    const data = new Float32Array(writes.get(arena)!);
    return Array.from({ length: count }, (_, i) => ({ minimum: Array.from(data.slice(i * 8, i * 8 + 3)),
      maximum: Array.from(data.slice(i * 8 + 4, i * 8 + 7)) }));
  };
  const setSolidWorld = (report: Partial<typeof next> = {}) => {
    Object.assign(next, { uploads: 0, pageCount: pages.pageCount, boundaryBytes: 0 }, report);
    voxelizer.setSolidWorld(world);
  };
  return { voxelizer, encoder, publish, setSolidWorld };
}

const region = (low: number, high: number): SparseSceneAxisAlignedBounds =>
  ({ minimum: [low, 0, 0], maximum: [high, 8, 8] });
// With the one-cell DMC halo, then with the four-page-cell reach (cells of 2) on top.
const halo = (low: number, high: number) => ({ minimum: [low - 1, -1, -1], maximum: [high + 1, 9, 9] });
const reach = (low: number, high: number) => ({ minimum: [low - 9, -9, -9], maximum: [high + 9, 17, 17] });

test("only a revision that moved the page image or the boundary takes the page reach", () => {
  const { voxelizer, encoder, publish, setSolidWorld } = fixture();
  const repair = (dirty: SparseSceneAxisAlignedBounds[]) => {
    const regions = publish(dirty);
    voxelizer.encodeMaintenance(encoder);
    assert.equal(voxelizer.chunksRemaining, 0);
    return regions;
  };
  assert.deepEqual(repair([region(0, 16)]), [reach(0, 16)], "the first publication covers the pages written at construction");
  assert.deepEqual(repair([region(24, 32)]), [halo(24, 32)], "a primitive-only revision");
  setSolidWorld();
  assert.deepEqual(repair([region(24, 32)]), [halo(24, 32)], "a world that kept every page by identity");
  setSolidWorld({ uploads: 2 });
  assert.deepEqual(repair([region(24, 32)]), [reach(24, 32)], "an added or rewritten page");
  assert.deepEqual(repair([region(24, 32)]), [halo(24, 32)], "the reach is the moving revision's only");
  setSolidWorld({ pageCount: 2 });
  assert.deepEqual(repair([region(24, 32)]), [reach(24, 32)], "a removed page uploads nothing yet moves the field");
  setSolidWorld({ boundaryBytes: 64 });
  assert.deepEqual(repair([region(24, 32)]), [reach(24, 32)], "a changed sampled boundary");
  // Moved twice before a publication: the reach is still owed.
  setSolidWorld({ uploads: 1 });
  setSolidWorld();
  assert.deepEqual(repair([region(24, 32)]), [reach(24, 32)], "a later unchanged write does not cancel an earlier move");
});

test("interrupted page-moving work keeps its reach and coalescing keeps it for the union", () => {
  const { voxelizer, encoder, publish, setSolidWorld } = fixture();
  publish([region(0, 16)], true);
  while (voxelizer.encodeMaintenance(encoder)) { /* finish construction's revision */ }
  setSolidWorld({ uploads: 1 });
  assert.deepEqual(publish([region(0, 16)], true), [reach(0, 16)]);
  voxelizer.encodeMaintenance(encoder);
  assert.ok(voxelizer.chunksRemaining > 0, "the budgeted revision is interrupted");
  setSolidWorld();
  assert.deepEqual(publish([region(24, 32)], true), [reach(0, 16), halo(24, 32)],
    "the carried region still owes its reach; the new primitive-only one does not");
  voxelizer.encodeMaintenance(encoder);
  assert.deepEqual(publish([region(40, 48)], true), [reach(0, 48)],
    "overflow coalesces to one region, which keeps the reach any part owed");
  while (voxelizer.encodeMaintenance(encoder)) { /* repair everything owed */ }
  assert.deepEqual(publish([region(40, 48)], true), [halo(40, 48)], "repaired work retires its reach");
});

test("a primitive-only revision within the page reach repairs exactly what a whole rebuild does", {
  skip: !process.env.WEBGPU_NODE_MODULE,
}, async () => {
  await withUniformDevice("page reach invalidation", async device => {
    const plan = planSparseBrickOctree([0, 1, 2, 3].map(x => ({ x, y: 0, z: 0 })), { brickSize: 8 });
    const packed = packSparseBrickPlan(plan);
    const tree = new SparseBrickOctreeGPU(device, { brickSize: 8, nodeCapacity: plan.nodes.length,
      leafCapacity: plan.leaves.length, payloadProfile: "dry" });
    device.queue.writeBuffer(tree.structure, tree.nodeOffsetBytes, packed.nodes);
    device.queue.writeBuffer(tree.structure, tree.leafOffsetBytes, packed.leaves);
    device.queue.writeBuffer(tree.control, 0, packed.counts.subarray(0, 4));
    // Four 8 cm bricks along x over 2 cm page cells. The slab of pages ends at
    // x = 12 cm; the box starts 8 cm from it, exactly the reach of four page cells.
    const cellSize = [.01, .01, .01] as const, worldOrigin = [0, 0, 0] as const;
    const lattice = { origin_m: worldOrigin, cellSize_m: [.02, .02, .02] as const };
    const slab = { operation: "fill" as const, minimum: [0, 0, 0] as const, maximumExclusive: [6, 2, 4] as const, materialId: 3 };
    const world = createSolidWorld([slab]);
    const voxelizer = new SparseSceneProxyVoxelizer(device, tree, { cellSize, worldOrigin, finestLevel: plan.maximumDepth,
      primitiveCapacity: 1, dirtyRegionCapacity: 2, dirtyBrickCapacity: 4, candidatesPerDirtyBrick: 1,
      solidWorldLattice: lattice, solidWorld: world, sculptCuts: [],
      recordIndex: { dimensions: [4, 1, 1], cellExtent_m: [.08, .08, .08] }, surfaceDualMarchingCubes: true });
    const internals = voxelizer as unknown as { dualOffsetWords: number; maintenanceArena: GPUBuffer };
    const dualOffsetBytes = internals.dualOffsetWords * 4;
    assert.ok(dualOffsetBytes > 0, "the fixture fits a dual grid");
    const read = async (buffer: GPUBuffer, offset: number, bytes: number) => {
      const stage = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(buffer, offset, stage, 0, bytes);
      device.queue.submit([encoder.finish()]);
      await stage.mapAsync(GPUMapMode.READ);
      const words = new Uint32Array(stage.getMappedRange().slice(0));
      stage.unmap(); stage.destroy();
      return words;
    };
    const snapshot = async () => ({
      geometry: await read(tree.payload, tree.sceneGeometryOffsetBytes, tree.sceneGeometryBytes),
      material: await read(tree.payload, tree.sceneMaterialOwnerOffsetBytes, tree.voxelCapacity * 4),
      dual: await read(internals.maintenanceArena, dualOffsetBytes, tree.voxelCapacity * 8),
    });
    type Snapshot = Awaited<ReturnType<typeof snapshot>>;
    const differing = (a: Snapshot, b: Snapshot) => Object.fromEntries((Object.keys(a) as (keyof Snapshot)[])
      .map(lane => [lane, a[lane].reduce((n, word, i) => n + (word === b[lane][i] ? 0 : 1), 0)]));
    const whole: SparseSceneAxisAlignedBounds = { minimum: [0, 0, 0], maximum: [.32, .08, .08] };
    let revision = 0;
    const publish = (primitives: readonly SparseScenePrimitive[], dirtyRegions: SparseSceneAxisAlignedBounds[]) => {
      voxelizer.publish({ primitives, dirtyRegions, revision: ++revision, budgeted: false });
      const encoder = device.createCommandEncoder();
      voxelizer.encodeMaintenance(encoder);
      device.queue.submit([encoder.finish()]);
      return voxelizer.indexStatus.regionCells;
    };
    const cells = (bounds: SparseSceneAxisAlignedBounds, by: number) => planSparseSceneRegionCells([{
      minimum: bounds.minimum.map(v => v - by) as unknown as SparseSceneAxisAlignedBounds["minimum"],
      maximum: bounds.maximum.map(v => v + by) as unknown as SparseSceneAxisAlignedBounds["maximum"],
    }], worldOrigin, cellSize, 8, plan.maximumDepth).cellCount;
    const box = (x: number): SparseScenePrimitive[] => [{ kind: "box", center: [x, .04, .04],
      halfExtents: [.02, .02, .02], materialId: 200, ownerId: 1 }];
    try {
      await voxelizer.initializePipelines();
      publish(box(.22), [whole]);
      const before = await snapshot();
      // The same world: every page is kept by identity, so the field did not move.
      voxelizer.setSolidWorld(world);
      const moved = box(.23), swept = { minimum: [.2, .02, .02], maximum: [.25, .06, .06] } as const;
      const primitiveCells = publish(moved, [swept]);
      assert.equal(primitiveCells, cells(swept, .01), "a primitive-only revision takes the DMC halo only");
      assert.ok(primitiveCells < cells(swept, .01 + .08), "the page reach would have dirtied more bricks");
      const repaired = await snapshot();
      assert.ok(Object.values(differing(before, repaired)).some(n => n > 0), "the move changed the scene");
      publish(moved, [whole]);
      assert.deepEqual(differing(repaired, await snapshot()), { geometry: 0, material: 0, dual: 0 },
        "the incremental repair equals a whole rebuild");
      // One more page cell of slab: the page field moves, and the repair takes the reach.
      voxelizer.setSolidWorld(createSolidWorld([slab, { ...slab, minimum: [6, 0, 0], maximumExclusive: [7, 2, 4] }]));
      const grown = { minimum: [.12, 0, 0], maximum: [.14, .04, .08] } as const;
      assert.equal(publish(moved, [grown]), cells(grown, .01 + .08), "a page-moving revision takes the reach");
      const regrown = await snapshot();
      assert.ok(Object.values(differing(repaired, regrown)).some(n => n > 0), "the grown slab changed the scene");
      publish(moved, [whole]);
      assert.deepEqual(differing(regrown, await snapshot()), { geometry: 0, material: 0, dual: 0 },
        "the page-moving repair equals a whole rebuild");
    } finally { voxelizer.destroy(); tree.destroy(); }
  });
});
