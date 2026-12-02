// The presentation's list copy (lane H3, 2026-12-01; brick-present.ts): the diff passes find the bricks whose inputs
// moved since the last copy and rewrite those alone, so the presented field must be the full rewrite's bit for bit.
//
// CPU: the diff kernel's text (the slot liveness, both pages of a moved slot, the 6^3 page halo and the 27 brick halo)
// and the full rewrite's switch.
//
// GPU (WEBGPU_NODE_MODULE): one engine, two presentations of it (the full rewrite, NB_BRICK_PRESENT_FULL's, and the
// list copy) copied after every presented step; a GPU compare checks every texel of vertexPhi and every `shown` word
// bit for bit. The cell fill (brick-present-fill.wgsl.ts, which the grid overlay computes on the fly and fill()
// densifies) is checked bit for bit against the volume presentVolume wrote until 2026-12-01 (REFERENCE_VOLUME, its
// full rewrite: a brick within one brick of a held one fills its cells, any other holds 0), every presented step:
// - a small lake built for the test (3 x 3 pages, 96^3 cells): deep C pages, a calm 4h surface away from a falling
//   ball (its splash: F bricks arriving and leaving), the seam between, and a static pillar through the surface (closed F
//   cells): 60 steps, the last 20 presented every other step (a copy over two steps' changes);
// - tests/brick-padded-dam.test.ts's padded dam (the box rule), 30 steps.
// Every few copies the water pipeline contours the list copy's vertexPhi twice, the full scan and the scan over the
// copy's surface blocks (BrickPresentation.surfaceBlocks), and the crossing cubes and triangles must be the same
// multisets.
// The tallies (F arrivals and leaves, the table's C, F and block words, closed cells) assert each event happened.
import assert from "node:assert/strict";
import test from "node:test";
import { BrickLayout, F_CLASS, NONE, REC, boxPadded } from "./brick-abi";
import { BrickEngine } from "./brick-engine";
import { BRICK_PRESENT_ALL_BLOCKS, BrickPresentation, WGSL_DIFF, brickPresentBlocks, brickPresentFullDefault, presentCommonWGSL } from "./brick-present";
import { levelSetFillWGSL } from "../../core/level-set-fill.wgsl";
import { solidVoxelsOnMovedLattice } from "../../core/scene-lattice";
import { brickSceneSetup } from "./brick-scene";
import { fluidStagesAt } from "./brick-fluid-stages";
import { compositeMGPCG } from "./brick-pressure-solver";
import { snapshot } from "./brick-readback";
import { getMethod } from "../../core/method-registry";
import { resolveMethodValues } from "../../core/method-contract";
import { sceneDocument } from "../../core/scene-definition";
import { getSceneDefinition } from "../../core/scenes";
import { DEEP_LAKE_CELL_M, DEEP_LAKE_SURFACE_CELLS, createDeepLakeScene, deepLakeId } from "../../core/deep-lake-scene";
import { LATTICE_PAGE_CELLS } from "../../core/scene-lattice-dimensions";
import { BRICK_PHI_KIND, BRICK_PHI_SLOT_MASK } from "./brick-present-phi.wgsl";
import "../index";

/** A buffer's words, read back. */
async function readWords(device: GPUDevice, buffer: GPUBuffer): Promise<Uint32Array> {
  const read = device.createBuffer({ size: buffer.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(buffer, 0, read, 0, buffer.size); device.queue.submit([enc.finish()]);
  await read.mapAsync(GPUMapMode.READ); const w = new Uint32Array(read.getMappedRange().slice(0)); read.unmap(); read.destroy();
  return w;
}

const GPU = { skip: !process.env.WEBGPU_NODE_MODULE };
const METHOD = "uniform-narrow-band-flip";

test("brick presentation: the diff passes' text (slot liveness, moved pages both ends, the halos) and the full switch", () => {
  const L = new BrickLayout({ lattice: [64, 64, 64], f: 64, c: 8, b: 1, k: 0, particles: 1 << 10 });
  const code = WGSL_DIFF(L, [64, 64, 64]);
  assert.match(code, /if\(nbCSlotOfPage\(nbKeyCoord\(k\)\)==s\)\{cur=k;\}/, "a C slot is live where the directory names it");
  assert.match(code, /if\(nbFSlotOfBrick\(nbKeyCoord\(k\)\)==s\)\{cur=k;\}/, "an F slot is live where FLAT names it");
  assert.match(code, /if\(cur!=NB_NONE\)\{presentMarkV\(4\*nbKeyCoord\(cur\)\+o\);\}\s*if\(old!=NB_NONE\)\{presentMarkV\(4\*nbKeyCoord\(old\)\+o\);\}/, "a moved page marks where it is and where it was");
  assert.match(code, /i<216u/, "a page's halo: bricks 4p - 1 .. 4p + 4");
  assert.match(code, /const NB_PV:vec3i=vec3i\(9,9,9\);/, "the vertex cover: the lattice's bricks and the upper vertex row");
  const was = process.env.NB_BRICK_PRESENT_FULL;
  try {
    delete process.env.NB_BRICK_PRESENT_FULL; assert.equal(brickPresentFullDefault(), false);
    process.env.NB_BRICK_PRESENT_FULL = "1"; assert.equal(brickPresentFullDefault(), true);
  } finally { if (was === undefined) delete process.env.NB_BRICK_PRESENT_FULL; else process.env.NB_BRICK_PRESENT_FULL = was; }
});

test("brick presentation: the h block pool holds every vertex brick up to the old texture's size, the surface extent past it, an authored pool as authored", () => {
  // The 4x lake's cover (65 x 29 x 65 vertex bricks) is under the bound: every vertex brick, as its texture held.
  assert.equal(brickPresentBlocks([512, 224, 512]), 65 * 29 * 65);
  assert.ok(65 * 29 * 65 <= BRICK_PRESENT_ALL_BLOCKS);
  // The 16x lake's (129 x 29 x 129, 482,589) is over it: the surface extent, at least the bound; its authored pool wins.
  assert.equal(brickPresentBlocks([1024, 224, 1024]), Math.max(BRICK_PRESENT_ALL_BLOCKS, 6 * 129 * 129 + 4 * 258 * 29));
  assert.equal(brickPresentBlocks([1024, 224, 1024], 130_660), 130_660);
  assert.equal(brickPresentBlocks([1024, 224, 1024], undefined, true), 129 * 29 * 129, "the full copy holds every vertex brick");
});

const engineFor = (scene: ReturnType<typeof sceneDocument>, definition: ReturnType<typeof getSceneDefinition>) => {
  const method = getMethod(METHOD), profile = definition.methodProfile, quality = profile?.methodId === METHOD ? profile.quality : "balanced";
  const values = resolveMethodValues(method, quality, { ...method.appDefaults, ...(profile?.methodId === METHOD ? profile.overrides : {}), engine: "brick" });
  const { setup: s, gaps } = brickSceneSetup(scene, values);
  assert.ok(s, gaps.join("; "));
  const create = (device: GPUDevice, label: string) => BrickEngine.create(device, {
    lattice: s.lattice, ...(s.box ? { box: s.box } : {}), ...(s.openTop ? { openTop: true } : {}), ...(s.openSides ? { openSides: true } : {}), farPhi: s.farPhi, h_m: s.h_m, dt_s: s.dt_s, gravity_mps2: s.gravity_mps2,
    capacities: s.capacities, liquid: s.liquid, initial: s.initial, ...(s.initialVelocity ? { initialVelocity: s.initialVelocity } : {}), ...(s.sources ? { sources: s.sources } : {}), liveDrops: true,
    solver: compositeMGPCG(), stages: fluidStagesAt(true), values: values as Record<string, unknown>, label, particles: { bandDepth: s.particleBandDepth },
    fluid: { density_kg_m3: s.density_kg_m3, viscosity_Pa_s: s.viscosity_Pa_s, surfaceTension_N_m: s.surfaceTension_N_m },
    ...(s.staticMask ? { staticMask: s.staticMask } : {}), ...(s.staticsDeferred ? { staticsDeferred: true } : {}), ...(s.terrain ? { terrain: s.terrain } : {}), ...(s.boundary ? { boundary: s.boundary } : {}),
    ...(s.bootBricks && s.bootPages ? { bootSet: { bricks: s.bootBricks, pages: s.bootPages } } : {}),
  });
  return { s, create };
};

// A bitwise compare of two presentations: mismatching texels of vertexPhi and of the fill against the reference volume,
// and words of `shown`, and the first mismatch's linear index in each.
const COMPARE = /* wgsl */`
@group(0) @binding(0) var a:texture_3d<f32>;
@group(0) @binding(1) var b:texture_3d<f32>;
@group(0) @binding(2) var<storage,read_write> out:array<atomic<u32>>;
@group(0) @binding(3) var<storage,read> sa:array<u32>;
@group(0) @binding(4) var<storage,read> sb:array<u32>;
@compute @workgroup_size(4,4,4) fn texels(@builtin(global_invocation_id) g:vec3u){
  let n=textureDimensions(a);if(any(g>=n)){return;}
  let x=bitcast<u32>(textureLoad(a,g,0).x);let y=bitcast<u32>(textureLoad(b,g,0).x);
  if(x!=y){atomicAdd(&out[0],1u);atomicMin(&out[1],g.x+n.x*(g.y+n.y*g.z));}
}
@compute @workgroup_size(64) fn words(@builtin(global_invocation_id) g:vec3u){
  if(g.x>=arrayLength(&sa)){return;}
  if(sa[g.x]!=sb[g.x]){atomicAdd(&out[0],1u);atomicMin(&out[1],g.x);}
}`;

async function comparer(device: GPUDevice, a: BrickPresentation, b: BrickPresentation) {
  const module = device.createShaderModule({ code: COMPARE });
  const [texels, words] = await Promise.all([
    device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint: "texels" } }),
    device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint: "words" } })]);
  const out = device.createBuffer({ size: 520, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  const read = device.createBuffer({ size: 24, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  // a binding a compare, at the storage offset alignment
  const slice = (i: number) => ({ buffer: out, offset: 256 * i, size: 8 });
  const tex = (t: GPUTexture, u: GPUTexture, i: number) => device.createBindGroup({ layout: texels.getBindGroupLayout(0), entries: [
    { binding: 0, resource: t.createView() }, { binding: 1, resource: u.createView() }, { binding: 2, resource: slice(i) }] });
  // The list copy keeps no vertex texture: its sparse presentation densified (brickPhiAt at every vertex) against the
  // full rewrite's texture.
  const dense = await b.densify(), reference = await referenceVolume(device, b), fill = await b.fill();
  const groups = [tex(a.vertexPhi!, dense, 0), tex(reference.volume, fill, 1)];
  const shown = device.createBindGroup({ layout: words.getBindGroupLayout(0), entries: [
    { binding: 2, resource: slice(2) }, { binding: 3, resource: { buffer: a.shown } }, { binding: 4, resource: { buffer: b.shown } }] });
  return {
    reference,
    async run(): Promise<{ vertex: [number, number]; volume: [number, number]; shown: [number, number] }> {
      for (let i = 0; i < 3; i++) device.queue.writeBuffer(out, 256 * i, new Uint32Array([0, NONE]));
      await b.densify(); reference.encode(); await b.fill();
      const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
      pass.setPipeline(texels);
      for (const [i, t] of [a.vertexPhi!, fill].entries()) { pass.setBindGroup(0, groups[i]!); pass.dispatchWorkgroups(Math.ceil(t.width / 4), Math.ceil(t.height / 4), Math.ceil(t.depthOrArrayLayers / 4)); }
      pass.setPipeline(words); pass.setBindGroup(0, shown); pass.dispatchWorkgroups(Math.ceil(a.shown.size / 4 / 64));
      pass.end(); for (let i = 0; i < 3; i++) enc.copyBufferToBuffer(out, 256 * i, read, 8 * i, 8); device.queue.submit([enc.finish()]);
      await read.mapAsync(GPUMapMode.READ); const w = new Uint32Array(read.getMappedRange().slice(0)); read.unmap();
      return { vertex: [w[0]!, w[1]!], volume: [w[2]!, w[3]!], shown: [w[4]!, w[5]!] };
    },
    destroy() { out.destroy(); read.destroy(); reference.destroy(); },
  };
}

/** presentVolume until 2026-12-01 (its full rewrite), the fill's reference: each brick within one brick of a held one
 * fills its cells from the presented vertices (0 past the box, 0 in a closed F cell), any other brick's cells are 0.
 * `closed` counts the cells whose fill the closed rule zeroed, `boxed` the padded box's cells with a liquid corner. */
const REFERENCE_VOLUME = (L: BrickLayout, cells: readonly number[], padded: boolean) => presentCommonWGSL(L, cells) + levelSetFillWGSL + /* wgsl */`
@group(0) @binding(6) var vertexPhi:texture_3d<f32>;
@group(0) @binding(7) var volume:texture_storage_3d<r32float,write>;
@group(0) @binding(8) var<storage,read_write> tally:array<atomic<u32>,2>;
var<workgroup> presentState:u32;
@compute @workgroup_size(64) fn presentVolume(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  let b=vec3i(wid);
  if(lid==0u){presentState=select(0u,1u,presentNear(b));}
  let held=workgroupUniformLoad(&presentState)!=0u;
  for(var j=0u;j<8u;j++){
    let v=8*b+nbLocalCoord(lid+64u*j);
    if(any(v>=NB_PRESENT_CELLS)){continue;}
    var f=0.0;
    if(held${padded ? "&&nbInBox(v)" : ""}){
      var c:array<f32,8>;var lo=1e30;var hi=-1e30;
      for(var k=0u;k<8u;k++){c[k]=textureLoad(vertexPhi,v+vec3i(i32(k&1u),i32((k>>1u)&1u),i32(k>>2u)),0).x;lo=min(lo,c[k]);hi=max(hi,c[k]);}
      if(hi<0.0){f=1.0;}else if(lo<0.0){f=fill(c);}
      let fs=nbFSlotOfBrick(b);
      if(f>0.0&&fs<NB_SEAM&&(phi[NB_PHI_F_FLAGS+NB_STRIDE*fs+nbLocal(v)]&NB_FLAG_OPEN)==0u){f=0.0;atomicAdd(&tally[0],1u);}
    }${padded ? `
    else if(held&&textureLoad(vertexPhi,v,0).x<0.0){atomicAdd(&tally[1],1u);}` : ""}
    textureStore(volume,v,vec4f(f,0.0,0.0,0.0));
  }
}`;

async function referenceVolume(device: GPUDevice, p: BrickPresentation) {
  const e = (p as unknown as { engine: BrickEngine }).engine, L = e.layout, cells = (p as unknown as { cells: readonly number[] }).cells;
  const module = device.createShaderModule({ code: REFERENCE_VOLUME(L, cells, boxPadded(L)) });
  const C = GPUShaderStage.COMPUTE, buffer = (binding: number, type: GPUBufferBindingType): GPUBindGroupLayoutEntry => ({ binding, visibility: C, buffer: { type } });
  const layout = device.createBindGroupLayout({ entries: [buffer(0, "uniform"), buffer(1, "read-only-storage"), buffer(2, "read-only-storage"), buffer(3, "read-only-storage"), buffer(4, "storage"), buffer(5, "read-only-storage"),
    { binding: 6, visibility: C, texture: { sampleType: "unfilterable-float", viewDimension: "3d" } }, { binding: 7, visibility: C, storageTexture: { access: "write-only", format: "r32float", viewDimension: "3d" } }, buffer(8, "storage")] });
  const pipeline = await device.createComputePipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }), compute: { module, entryPoint: "presentVolume" } });
  const volume = device.createTexture({ dimension: "3d", format: "r32float", size: [...cells], usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING });
  const params = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM }), shown = device.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE });
  const tally = device.createBuffer({ size: 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }), read = device.createBuffer({ size: 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const group = device.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: params } }, { binding: 1, resource: { buffer: e.buffer("set") } },
    { binding: 2, resource: { buffer: e.buffer("dir") } }, { binding: 3, resource: { buffer: e.buffer("phi") } }, { binding: 4, resource: { buffer: shown } }, { binding: 5, resource: { buffer: e.buffer("vel") } },
    { binding: 6, resource: (p.vertexPhi ?? await p.densify()).createView() }, { binding: 7, resource: volume.createView() }, { binding: 8, resource: { buffer: tally } }] });
  const bricks = cells.map(n => Math.ceil(n / 8)) as [number, number, number];
  return {
    volume,
    encode() { const enc = device.createCommandEncoder(), pass = enc.beginComputePass(); pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.dispatchWorkgroups(...bricks); pass.end(); device.queue.submit([enc.finish()]); },
    async tally(): Promise<{ closed: number; boxed: number }> {
      const enc = device.createCommandEncoder(); enc.copyBufferToBuffer(tally, 0, read, 0, 8); device.queue.submit([enc.finish()]);
      await read.mapAsync(GPUMapMode.READ); const w = new Uint32Array(read.getMappedRange().slice(0)); read.unmap(); return { closed: w[0]!, boxed: w[1]! };
    },
    destroy() { volume.destroy(); params.destroy(); shown.destroy(); tally.destroy(); read.destroy(); },
  };
}

/** The water pipeline's full scan and its scan over the list copy's blocks (surfaceBlocks), on the list copy's vertexPhi:
 * the crossing cubes and the triangles as multisets (order-free fingerprints: the worklist and the mesh take their
 * appends' order). */
/** The open edges of a mesh (welded at 1e-3 h): edges of non-degenerate triangles used once (their count and length in
 * h) and those used over twice; with a box (the h mesh's extent), the open edges off the tank's rim: both ends on one
 * face plane of the box, or the edge is a crack. */
function weldedOpenEdges(v: Float32Array, h_m: number, box?: { min: number[]; max: number[] }): { once: number; over: number; length: number; offRim: number } {
  const tol = 1e-3 * h_m, q = 1e-2 * h_m, cells = new Map<string, number[]>(), pts: number[] = [], id = new Int32Array(v.length / 8);
  for (let i = 0; i < id.length; i++) {
    const x = v[8 * i]!, y = v[8 * i + 1]!, z = v[8 * i + 2]!, cx = Math.round(x / q), cy = Math.round(y / q), cz = Math.round(z / q);
    let found = -1;
    for (let a = -1; a <= 1 && found < 0; a++) for (let b = -1; b <= 1 && found < 0; b++) for (let c = -1; c <= 1 && found < 0; c++)
      for (const j of cells.get(`${cx + a},${cy + b},${cz + c}`) ?? []) if (Math.abs(pts[3 * j]! - x) < tol && Math.abs(pts[3 * j + 1]! - y) < tol && Math.abs(pts[3 * j + 2]! - z) < tol) { found = j; break; }
    if (found < 0) { found = pts.length / 3; pts.push(x, y, z); const k = `${cx},${cy},${cz}`; (cells.get(k) ?? cells.set(k, []).get(k)!).push(found); }
    id[i] = found;
  }
  const count = new Map<number, number>(), n = pts.length / 3;
  for (let t = 0; t < id.length / 3; t++) {
    const a = id[3 * t]!, b = id[3 * t + 1]!, c = id[3 * t + 2]!;
    if (a === b || b === c || a === c) continue;
    for (const [i, j] of [[a, b], [b, c], [c, a]] as const) { const k = Math.min(i, j) * n + Math.max(i, j); count.set(k, (count.get(k) ?? 0) + 1); }
  }
  const onPlane = (i: number, a: number, x: number) => Math.abs(pts[3 * i + a]! - x) < tol;
  let once = 0, over = 0, length = 0, offRim = 0;
  for (const [k, c] of count) {
    if (c > 2) over++;
    if (c !== 1) continue;
    once++;
    const i = Math.floor(k / n), j = k % n;
    if (box) {
      let rim = false;
      for (let a = 0; a < 3; a++) for (const x of [box.min[a]!, box.max[a]!]) if (onPlane(i, a, x) && onPlane(j, a, x)) rim = true;
      if (!rim) offRim++;
    }
    length += Math.hypot(pts[3 * i]! - pts[3 * j]!, pts[3 * i + 1]! - pts[3 * j + 1]!, pts[3 * i + 2]! - pts[3 * j + 2]!) / h_m;
  }
  return { once, over, length, offRim };
}

async function classifier(device: GPUDevice, p: BrickPresentation, cells: readonly number[], h_m: number) {
  const { RasterWaterPipeline } = await import("../../core/webgpu-water-pipeline");
  const { GPU_RIGID_BODY_CAPACITY } = await import("../../core/rigid-capacity");
  const uniform = device.createBuffer({ size: 432, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const bodies = device.createBuffer({ size: GPU_RIGID_BODY_CAPACITY * 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.UNIFORM });
  const stub = device.createTexture({ size: [1, 1, 1], dimension: "3d", format: "r32float", usage: GPUTextureUsage.TEXTURE_BINDING });
  // Two pipelines: one on the densified vertices (the texture path every other source takes), one on the sparse
  // vertices as the solver binds them (brickPhi): their meshes must be the same, bit for bit.
  // A third, lod, contours the sparse vertices under the surface LOD (coarse blocks at 4h, transitions to h): its mesh
  // must close where the h mesh closes. The bit-for-bit pair runs at h (setSurfaceLod(false)).
  const water = new RasterWaterPipeline(device, "rgba8unorm", uniform, bodies), sparse = new RasterWaterPipeline(device, "rgba8unorm", uniform, bodies);
  const lod = new RasterWaterPipeline(device, "rgba8unorm", uniform, bodies);
  sparse.setSurfaceLod(false); lod.setSurfaceLod(true);
  await water.initialize(); await sparse.initialize(); await lod.initialize();
  const words = new Float32Array(108), [nx, ny, nz] = cells as [number, number, number];
  words.set([nx * h_m, ny * h_m, nz * h_m, 0], 12); words.set([nx, ny, nz, 1], 20);
  device.queue.writeBuffer(uniform, 0, words);
  // A capacity over any of these meshes (the comparison needs every triangle).
  water.setVolume(stub, { vertexPhi: p.vertexPhi ?? await p.densify(), contourVertexPhi: true, surfaceBlocks: p.surfaceBlocks, surfaceVertexCapacity: 3 << 20, cellSize_m: [h_m, h_m, h_m] });
  sparse.setVolume(stub, { brickPhi: p.phiSource, contourVertexPhi: true, surfaceBlocks: p.surfaceBlocks, surfaceVertexCapacity: 3 << 20, cellSize_m: [h_m, h_m, h_m] });
  lod.setVolume(stub, { brickPhi: p.phiSource, contourVertexPhi: true, surfaceBlocks: p.surfaceBlocks, surfaceVertexCapacity: 3 << 20, cellSize_m: [h_m, h_m, h_m] });
  // The open edges' length in h (a wall cap's edge on the floor spans 4h where the h mesh has four), those used over
  // twice, and those off the tank's rim (weldedOpenEdges).
  const openEdges = (v: Float32Array, box: { min: number[]; max: number[] }) => { const e = weldedOpenEdges(v, h_m, box); return { length: e.length, over: e.over, offRim: e.offRim }; };
  const fingerprint = (w: Uint32Array, stride: number) => {
    let a = 0, b = 0, c = 0;
    for (let i = 0; i < w.length; i += stride) {
      let h1 = 0x811c9dc5, h2 = 0x9e3779b9;
      for (let j = 0; j < stride; j++) { const x = w[i + j]!; h1 = Math.imul(h1 ^ x, 0x01000193); h2 = Math.imul(h2 ^ x, 0x85ebca6b); h2 ^= h2 >>> 13; }
      a = (a + h1) >>> 0; b = (b + h2) >>> 0; c = (c + Math.imul(h1, h2 | 1)) >>> 0;
    }
    return `${w.length / stride} ${a} ${b} ${c}`;
  };
  let lodSaved = 0, lodCaps = 0;
  const extract = async (classify: "full" | "blocks", w = water) => {
    const enc = device.createCommandEncoder(); w.encodeDenseSurfaceExtractionForQA(enc, nx, ny, nz, classify); device.queue.submit([enc.finish()]);
    const m = await w.readDenseSurfaceExtractionForQA();
    assert.equal(m.vertexAllocator, m.vertexCount, "the mesh fits");
    return { vertices: m.vertexCount, cubes: m.activeCubeCount, cubeSet: fingerprint(m.activeCubes, 2), triangles: fingerprint(new Uint32Array(m.vertices.buffer, m.vertices.byteOffset, m.vertices.length), 24) };
  };
  return {
    /** Both scans' meshes, asserted equal; the cubes and the listed blocks. */
    async run(name: string) {
      await p.densify();
      const full = await extract("full"), blocks = await extract("blocks"), sparseBlocks = await extract("blocks", sparse);
      assert.deepEqual(blocks, full, `${name}: the block scan's crossing cubes and triangles are the full scan's`);
      // The sparse read meets FAR, F and BLOCK words alone (presentReach; a C word reads NaN): the same mesh.
      assert.deepEqual(sparseBlocks, full, `${name}: on the sparse vertices (brickPhi), the block scan's mesh is the texture's`);
      // The LOD mesh: as closed as the h mesh (its only open edges the box's, the same length), no edge over two triangles.
      const enc = device.createCommandEncoder(); lod.encodeDenseSurfaceExtractionForQA(enc, nx, ny, nz, "blocks"); device.queue.submit([enc.finish()]);
      const m = await lod.readDenseSurfaceExtractionForQA(), h = await water.readDenseSurfaceExtractionForQA();
      assert.equal(m.vertexAllocator, m.vertexCount, `${name}: the LOD mesh fits`);
      const box = { min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity] };
      for (let i = 0; i < h.vertices.length; i += 8) for (let a = 0; a < 3; a++) { box.min[a] = Math.min(box.min[a]!, h.vertices[i + a]!); box.max[a] = Math.max(box.max[a]!, h.vertices[i + a]!); }
      const open = openEdges(m.vertices, box), reference = openEdges(h.vertices, box);
      assert.equal(open.offRim, reference.offRim, `${name}: the LOD mesh's open edges off the tank's rim (${open.offRim}) are the h mesh's (${reference.offRim}): no crack`);
      assert.equal(open.over, reference.over, `${name}: the LOD mesh's edges are shared by two triangles at most, as the h mesh's`);
      assert.ok(Math.abs(open.length - reference.length) <= 1e-3 * reference.length + 1e-2, `${name}: the LOD mesh's open edges (${open.length} h) are the h mesh's (${reference.length} h): transitions and wall caps close`);
      lodSaved = Math.max(lodSaved, h.vertexCount - m.vertexCount);
      // The wall caps (LOD_CAP, flags bit 18 of the tail entry's y >> 12) on this copy.
      let caps = 0; for (let i = 1; i < m.tail.length; i += 2) if ((m.tail[i]! & 0x40000000) !== 0) caps++;
      lodCaps = Math.max(lodCaps, caps);
      return full.cubes;
    },
    /** The most vertices the LOD saved on a copy. */
    get lodSaved() { return lodSaved; },
    /** The most wall caps on a copy. */
    get lodCaps() { return lodCaps; },
    destroy() { water.destroy(); sparse.destroy(); lod.destroy(); uniform.destroy(); bodies.destroy(); stub.destroy(); },
  };
}

interface Tally { kinds?: number[]; steps: number; presented: number; freed: number; moved: number; claimed: number; fIn: number; fOut: number; hfIn: number; hfOut: number; listV: number; bricks: number; closed: number; boxed: number; contours: number; cubes: number; lodSaved?: number; lodCaps?: number; blocks?: number; blockCap?: number }

/** Step `steps`, copying both presentations after each presented step and comparing them bit for bit. */
async function run(name: string, device: GPUDevice, e: BrickEngine, full: BrickPresentation, list: BrickPresentation, steps: number,
  o: { presented?: (k: number) => boolean; before?: (k: number) => void; hf?: boolean; contour?: { cells: readonly number[]; h_m: number; every: number } } = {}): Promise<Tally> {
  const cmp = await comparer(device, full, list);
  const contour = o.contour && await classifier(device, list, o.contour.cells, o.contour.h_m);
  const t: Tally = { steps, presented: 0, freed: 0, moved: 0, claimed: 0, fIn: 0, fOut: 0, hfIn: 0, hfOut: 0, listV: 0, bricks: full.shown.size / 4, closed: 0, boxed: 0, contours: 0, cubes: 0 };
  let keys = await list.slotKeys(), hf = new Set<number>();
  const where = (i: number, t: GPUTexture) => i === NONE ? "-" : `${i % t.width},${Math.floor(i / t.width) % t.height},${Math.floor(i / (t.width * t.height))}`;
  try {
    for (let k = 0; k <= steps; k++) {
      if (k > 0) { o.before?.(k); e.advance(1); }
      if (k > 0 && o.presented && !o.presented(k)) continue;
      const enc = device.createCommandEncoder(); full.encode(enc); list.encode(enc); device.queue.submit([enc.finish()]);
      const r = await cmp.run();
      assert.equal(r.vertex[0], 0, `${name} step ${k}: ${r.vertex[0]} vertexPhi texels differ from the full rewrite (first at ${where(r.vertex[1], full.vertexPhi!)})`);
      assert.equal(r.volume[0], 0, `${name} step ${k}: ${r.volume[0]} fill texels differ from presentVolume's (first at ${where(r.volume[1], cmp.reference.volume)})`);
      assert.equal(r.shown[0], 0, `${name} step ${k}: ${r.shown[0]} shown words differ from the full rewrite (first brick ${r.shown[1]})`);
      t.presented++;
      if (contour && (k % o.contour!.every === 0 || k === steps)) { t.contours++; t.cubes = Math.max(t.cubes, await contour.run(`${name} step ${k}`)); t.lodSaved = contour.lodSaved; t.lodCaps = contour.lodCaps; }
      if (k > 0) t.listV += (await list.listSize())!;
      // the slots' moves since the last copy
      const next = (await list.slotKeys())!, prev = keys!;
      const slotOf = (c: Uint32Array) => { const m = new Map<number, number>(); c.forEach((key, s) => { if (key !== NONE) m.set(key, s); }); return m; };
      const was = slotOf(prev.c), now = slotOf(next.c);
      for (const [key, s] of was) { if (!now.has(key)) t.freed++; else if (now.get(key) !== s) t.moved++; }
      for (const key of now.keys()) if (!was.has(key)) t.claimed++;
      next.f.forEach((key, s) => { const old = prev.f[s]!; if (key !== old) { if (key !== NONE) t.fIn++; if (old !== NONE) t.fOut++; } });
      keys = next;
      if (o.hf) {
        const sn = await snapshot(e), now = new Set<number>();
        for (const [key, cs] of sn.pages) if (sn.dir[e.layout.dir.crec + 32 * cs + REC.CLASS]! & F_CLASS.HF) now.add(key);
        for (const key of now) if (!hf.has(key)) t.hfIn++;
        for (const key of hf) if (!now.has(key)) t.hfOut++;
        hf = now;
      }
    }
    await e.assertHealthy();
    Object.assign(t, await cmp.reference.tally());
    // The control: a planted vertex texel and a planted `shown` word are each one mismatch (the reference and the fill
    // both read the list copy's vertices, so they still agree).
    const wet = await cmp.run(); assert.equal(wet.vertex[0] + wet.volume[0] + wet.shown[0], 0);
    // The planted vertex: a held block's first vertex (8b), written in the pool.
    const store = await readWords(device, list.phiStore), table = store.subarray(32, 32 + list.cells.map(n => Math.ceil((n + 1) / 8)).reduce((a, b) => a * b, 1)), pv = list.cells.map(n => Math.ceil((n + 1) / 8));
    t.kinds = [0, 0, 0, 0]; for (const word of table) t.kinds[word >>> 30]!++;
    const at = table.findIndex(word => word >>> 30 === BRICK_PHI_KIND.BLOCK);
    assert.ok(at >= 0, `${name}: some brick holds a block`);
    const pb = [at % pv[0]!, Math.floor(at / pv[0]!) % pv[1]!, Math.floor(at / (pv[0]! * pv[1]!))];
    device.queue.writeBuffer(list.phiStore, 4 * (store[31]! + 512 * (table[at]! & BRICK_PHI_SLOT_MASK)), new Float32Array([1234.5]));
    device.queue.writeBuffer(list.shown, 4 * 5, new Uint32Array([7]));
    const planted = await cmp.run(), w = full.vertexPhi!.width, h = full.vertexPhi!.height;
    assert.deepEqual([planted.vertex, planted.shown], [[1, 8 * pb[0]! + w * (8 * pb[1]! + h * 8 * pb[2]!)], [1, 5]], `${name}: the compare finds a planted difference`);
    const use = await list.blockUse(); t.blocks = Math.max(t.blocks ?? 0, use.peak); t.blockCap = list.blockCapacity;
    assert.equal(use.misses, 0, `${name}: the h block pool missed`);
  } finally { cmp.destroy(); contour?.destroy(); }
  return t;
}

const summary = (name: string, t: Tally) => `present list, ${name}: ${t.presented} copies over ${t.steps} steps bit-equal to the full rewrite, the fill to presentVolume's; ` +
  `pages claimed ${t.claimed}, freed ${t.freed}, moved ${t.moved}; F bricks in ${t.fIn}, out ${t.fOut}; HF entries ${t.hfIn}, leaves ${t.hfOut}; ` +
  `mean list ${(t.listV / t.steps).toFixed(0)} bricks of ${t.bricks}; closed cells zeroed ${t.closed}, liquid corners past the box ${t.boxed}; ` +
  `block scan equal to the full scan on ${t.contours} copies (up to ${t.cubes} crossing cubes; the LOD mesh closed, up to ${t.lodSaved} vertices fewer, up to ${t.lodCaps} wall caps); h blocks at most ${t.blocks} of ${t.blockCap}; table FAR/C/F/BLOCK ${t.kinds?.join('/')}`;

/** The small lake (3 x 3 pages, two liquid layers under one of air): deep C pages, the calm swell's 4h surface, a ball
 * falling into the middle page (F bricks and the seam about them) and a static pillar through the surface in an edge
 * page (closed F cells). Pools from the engine's defaults. */
function smallLake(): ReturnType<typeof sceneDocument> {
  const scene = createDeepLakeScene(1), P = LATTICE_PAGE_CELLS, page_m = P * DEEP_LAKE_CELL_M, surface_m = (P + DEEP_LAKE_SURFACE_CELLS) * DEEP_LAKE_CELL_M;
  scene.sceneId = "present-small-lake";
  scene.container = { ...scene.container, width_m: 3 * page_m, height_m: 3 * page_m, depth_m: 3 * page_m };
  scene.fluid.initialHeightField = { ...scene.fluid.initialHeightField!, baseHeight_m: surface_m };
  scene.fluid.initialLiquidVolumes = [{ shape: "sphere", center_m: { x: 0.2 * page_m, y: surface_m + 0.45, z: 0.1 * page_m }, radius_m: 0.2 }];
  delete scene.fluid.brickPools;
  scene.solidVoxels = [{ operation: "fill", minimum: [12, 0, 60], maximumExclusive: [20, 3 * P - 8, 68] }];
  return scene as ReturnType<typeof sceneDocument>;
}

test("brick presentation (GPU): the list copy is the full rewrite's bit for bit, every step, and the fill presentVolume's, on a small lake (C, F, seam, a static pillar) and a padded dam", GPU, async () => {
  const { withUniformDevice } = await import("../../../tests/helpers/uniform-geometric");
  const { fluidLatticeFarPhi } = await import("../../core/initial-liquid-lattice");
  await withUniformDevice("present list small lake", async device => {
    const definition = getSceneDefinition(deepLakeId(1)), scene = smallLake();
    const { s, create } = engineFor(scene, definition);
    const e = await create(device, "present-small-lake"), far = fluidLatticeFarPhi(scene), cells = s.presentCells ?? s.lattice;
    const full = await BrickPresentation.create(e, far, cells, true, true, true), list = await BrickPresentation.create(e, far, cells, true, true, false);
    try {
      assert.ok(s.staticMask, "static solids");
      const t = await run("small lake", device, e, full, list, 60, { presented: k => k <= 40 || k % 2 === 0, contour: { cells, h_m: s.h_m, every: 10 } });
      console.log(summary("small lake", t));
      assert.ok(t.fIn > 0 && t.fOut > 0, "F bricks arrived and left");
      assert.ok(t.closed > 0, "the closed rule zeroed liquid cells");
      const [, c, f, block] = t.kinds!;
      assert.ok(c! > 0 && f! > 0 && block! > 0, "the table holds C, F and block words (the C region, the F region and the seam)");
      assert.ok(t.lodCaps! > 0, "the deep walls are capped (nodal field)");
    } finally { full.destroy(); list.destroy(); e.destroy(); }
  });
  await withUniformDevice("present list padded dam", async device => {
    // tests/brick-padded-dam.test.ts's scene: a 24x16x24 box in a 32^3 lattice, the slab's front reaching its walls.
    const H_M = 0.025, definition = getSceneDefinition("minimal-power-dam-break-32"), base = structuredClone(sceneDocument(definition)), scene = structuredClone(base);
    scene.container = { ...scene.container, width_m: 24 * H_M, height_m: 16 * H_M, depth_m: 24 * H_M, fillFraction: 0 };
    scene.voxelDomain.finestCellSize_m = H_M; scene.solidVoxels = solidVoxelsOnMovedLattice(base, scene);
    scene.fluid.initialLiquidVolumes = [{ shape: "box", min_m: { x: -4 * H_M, y: 0, z: -12 * H_M }, max_m: { x: 4 * H_M, y: 12 * H_M, z: 12 * H_M } }];
    const { s, create } = engineFor(scene, definition);
    const e = await create(device, "present-padded"), far = fluidLatticeFarPhi(scene), cells = s.presentCells ?? s.lattice;
    const full = await BrickPresentation.create(e, far, cells, true, true, true), list = await BrickPresentation.create(e, far, cells, true, true, false);
    try {
      assert.ok(boxPadded(e.layout), "a padded lattice");
      const t = await run("padded dam", device, e, full, list, 30, { contour: { cells, h_m: s.h_m, every: 5 } });
      console.log(summary("padded dam", t));
    } finally { full.destroy(); list.destroy(); e.destroy(); }
  });
});

// ---- The coarse skip (b2, 2026-12-02): every consumer of the presenter LOD-on -----------------------------------
// With every LOD claim on (BrickPresentation.claimLod; a water pipeline claims through its brickPhi source), a brick
// that no h cube reads (every brick within 3 C-native, no boundary block within 1) is not walked: it keeps its C or
// FAR word, and the coarse cubes read C there. One LOD-off consumer (an h pipeline, a densify) keeps every brick
// walked. Gated here: the claims' AND (one LOD-on and one LOD-off pipeline share the presenter: inactive, and the
// walk is the full rewrite's, bit for bit, as the test above checks with the same pair); and, with the skip active,
// the walked bricks' vertices bit-equal to the inactive copy's, some brick skipped, the LOD mesh finite and as closed
// as the inactive one, within 0.1 h of it both ways (Hausdorff), and its normals in calm water within 1 degree of the
// h mesh's.

/** A 3D r32float texture's texels, read back (x fastest). */
async function readTexels(device: GPUDevice, t: GPUTexture): Promise<Float32Array> {
  const row = Math.ceil(4 * t.width / 256) * 256, buffer = device.createBuffer({ size: row * t.height * t.depthOrArrayLayers, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture: t }, { buffer, bytesPerRow: row, rowsPerImage: t.height }, [t.width, t.height, t.depthOrArrayLayers]); device.queue.submit([enc.finish()]);
  await buffer.mapAsync(GPUMapMode.READ); const raw = new Float32Array(buffer.getMappedRange().slice(0)); buffer.unmap(); buffer.destroy();
  const out = new Float32Array(t.width * t.height * t.depthOrArrayLayers), stride = row / 4;
  for (let z = 0; z < t.depthOrArrayLayers; z++) for (let y = 0; y < t.height; y++) out.set(raw.subarray(stride * (y + t.height * z), stride * (y + t.height * z) + t.width), t.width * (y + t.height * z));
  return out;
}

/** The closest point of triangle abc to p (Ericson, Real-Time Collision Detection 5.1.5) and its barycentrics. */
function closestOnTriangle(p: number[], a: number[], b: number[], c: number[]): { q: number[]; w: [number, number, number] } {
  const sub = (x: number[], y: number[]) => [x[0]! - y[0]!, x[1]! - y[1]!, x[2]! - y[2]!], dot = (x: number[], y: number[]) => x[0]! * y[0]! + x[1]! * y[1]! + x[2]! * y[2]!;
  const at = (u: number, v: number, w: number) => ({ q: [u * a[0]! + v * b[0]! + w * c[0]!, u * a[1]! + v * b[1]! + w * c[1]!, u * a[2]! + v * b[2]! + w * c[2]!], w: [u, v, w] as [number, number, number] });
  const ab = sub(b, a), ac = sub(c, a), ap = sub(p, a), d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0) return at(1, 0, 0);
  const bp = sub(p, b), d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3) return at(0, 1, 0);
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) { const v = d1 / (d1 - d3); return at(1 - v, v, 0); }
  const cp = sub(p, c), d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6) return at(0, 0, 1);
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) { const w = d2 / (d2 - d6); return at(1 - w, 0, w); }
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { const w = (d4 - d3) / ((d4 - d3) + (d5 - d6)); return at(0, 1 - w, w); }
  const denom = 1 / (va + vb + vc), v = vb * denom, w = vc * denom;
  return at(1 - v - w, v, w);
}

/** A mesh's nearest-surface queries (triangles hashed by their boxes on cells of `cell` metres): the distance from p
 * to the mesh within `cell` (Infinity past it) and the interpolated vertex normal there. */
function surfaceQuery(v: Float32Array, cell: number) {
  const grid = new Map<string, number[]>(), P = (i: number) => [v[8 * i]!, v[8 * i + 1]!, v[8 * i + 2]!];
  for (let t = 0; t < v.length / 24; t++) {
    const lo = [0, 1, 2].map(a => Math.floor(Math.min(v[24 * t + a]!, v[24 * t + 8 + a]!, v[24 * t + 16 + a]!) / cell));
    const hi = [0, 1, 2].map(a => Math.floor(Math.max(v[24 * t + a]!, v[24 * t + 8 + a]!, v[24 * t + 16 + a]!) / cell));
    for (let x = lo[0]!; x <= hi[0]!; x++) for (let y = lo[1]!; y <= hi[1]!; y++) for (let z = lo[2]!; z <= hi[2]!; z++) { const k = `${x},${y},${z}`; (grid.get(k) ?? grid.set(k, []).get(k)!).push(t); }
  }
  return (p: number[]): { d: number; n: number[] } => {
    let best = Infinity, n = [0, 0, 0]; const c = p.map(x => Math.floor(x / cell)), seen = new Set<number>();
    for (let x = -1; x <= 1; x++) for (let y = -1; y <= 1; y++) for (let z = -1; z <= 1; z++) for (const t of grid.get(`${c[0]! + x},${c[1]! + y},${c[2]! + z}`) ?? []) {
      if (seen.has(t)) continue; seen.add(t);
      const r = closestOnTriangle(p, P(3 * t), P(3 * t + 1), P(3 * t + 2)), d = Math.hypot(r.q[0]! - p[0]!, r.q[1]! - p[1]!, r.q[2]! - p[2]!);
      if (d < best) { best = d; n = [0, 1, 2].map(a => r.w[0] * v[24 * t + 4 + a]! + r.w[1] * v[24 * t + 12 + a]! + r.w[2] * v[24 * t + 20 + a]!); }
    }
    const l = Math.hypot(n[0]!, n[1]!, n[2]!) || 1;
    return { d: best, n: n.map(x => x / l) };
  };
}

/** A lake of `pages` x 3 x `pages` pages (smallLake's layers, no pillar), the ball falling into it or not. */
function skipLake(pages: number, ball: boolean): ReturnType<typeof sceneDocument> {
  const scene = smallLake(), P = LATTICE_PAGE_CELLS, page_m = P * DEEP_LAKE_CELL_M;
  scene.sceneId = `present-skip-lake-${pages}${ball ? "-ball" : ""}`;
  scene.container = { ...scene.container, width_m: pages * page_m, depth_m: pages * page_m };
  if (!ball) scene.fluid.initialLiquidVolumes = [];
  scene.solidVoxels = [];
  return scene;
}

test("brick presentation (GPU): the coarse skip runs only while every consumer is LOD-on; skipped, the walked bricks are bit-equal and the LOD mesh closed, within 0.1 h, its calm normals within 1 degree", GPU, async () => {
  const { withUniformDevice } = await import("../../../tests/helpers/uniform-geometric");
  const { fluidLatticeFarPhi } = await import("../../core/initial-liquid-lattice");
  const { RasterWaterPipeline } = await import("../../core/webgpu-water-pipeline");
  const { GPU_RIGID_BODY_CAPACITY } = await import("../../core/rigid-capacity");
  // gridInfo.w: 1 a nodal field (the 8 vertices about a cell), 2 a phi field (the app's: one vertex over the 4h band).
  for (const [name, ball, steps, mode] of ([["calm lake", false, 24, 1], ["calm lake, phi field", false, 12, 2], ["splash", true, 48, 1]] as const).filter(c => !process.env.SKIP_CASE || c[0] === process.env.SKIP_CASE)) await withUniformDevice(`present skip ${name}`, async device => {
    const definition = getSceneDefinition(deepLakeId(1)), scene = skipLake(4, ball);
    const { s, create } = engineFor(scene, definition);
    const e = await create(device, "present-skip"), far = fluidLatticeFarPhi(scene), cells = s.presentCells ?? s.lattice, h = s.h_m;
    const list = await BrickPresentation.create(e, far, cells, true, true, false);
    const uniform = device.createBuffer({ size: 432, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const bodies = device.createBuffer({ size: GPU_RIGID_BODY_CAPACITY * 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.UNIFORM });
    const stub = device.createTexture({ size: [1, 1, 1], dimension: "3d", format: "r32float", usage: GPUTextureUsage.TEXTURE_BINDING });
    const [nx, ny, nz] = cells as [number, number, number], words = new Float32Array(108);
    words.set([nx * h, ny * h, nz * h, 0], 12); words.set([nx, ny, nz, mode], 20); device.queue.writeBuffer(uniform, 0, words);
    const pipeline = async (lod: boolean) => {
      const w = new RasterWaterPipeline(device, "rgba8unorm", uniform, bodies); w.setSurfaceLod(lod); w.countReachReadsForQA(); await w.initialize();
      w.setVolume(stub, { brickPhi: list.phiSource, contourVertexPhi: true, surfaceBlocks: list.surfaceBlocks, surfaceVertexCapacity: 3 << 20, cellSize_m: [h, h, h] });
      return w;
    };
    const on = await pipeline(true), off = await pipeline(false);
    const mesh = async (w: InstanceType<typeof RasterWaterPipeline>) => {
      const enc = device.createCommandEncoder(); w.encodeDenseSurfaceExtractionForQA(enc, nx, ny, nz, "blocks"); device.queue.submit([enc.finish()]);
      const m = await w.readDenseSurfaceExtractionForQA(); assert.equal(m.vertexAllocator, m.vertexCount, `${name}: the mesh fits`);
      // A reach read that meets a C word reads NaN, which classes as liquid and places a crossing at its midpoint: the
      // mesh stays finite, so the reader counts such reads.
      assert.equal(m.cReads, 0, `${name}: no reach read of the extraction met a C word`);
      return m.vertices;
    };
    const copy = () => { const enc = device.createCommandEncoder(); list.encode(enc); device.queue.submit([enc.finish()]); };
    const pv = list.cells.map(n => Math.ceil((n + 1) / 8)) as [number, number, number];
    let skipped = 0, worst = 0, calm: number[] = [], checks = 0;
    try {
      // The AND of the claims: one LOD-on and one LOD-off pipeline share the presenter.
      assert.equal(list.lodActive, false, `${name}: one LOD-off consumer keeps the skip off`);
      off.setSurfaceLod(true); assert.equal(list.lodActive, true, `${name}: every consumer LOD-on: the skip on`);
      const third = await pipeline(false); assert.equal(list.lodActive, false, `${name}: a third, LOD-off consumer turns it off`);
      third.destroy(); assert.equal(list.lodActive, true, `${name}: its release turns it back on`);
      list.claimLod(list, false); assert.equal(list.lodActive, false, `${name}: a direct h claim (a densify's) turns it off`);
      // The skip runs between checks (its incremental copies: presentNative's flips, the class diff); at a check the
      // active copy's mesh, table and vertices, then an inactive copy of the same state (every brick relisted, walked).
      list.releaseLod(list); assert.equal(list.lodActive, true);
      for (let k = 0; k <= steps; k++) {
        if (k > 0) e.advance(1);
        copy();
        if (k === 0 || k % 6 !== 0) continue;
        const m1 = await mesh(on), t1 = (await readWords(device, list.phiStore)).slice(32, 32 + pv[0] * pv[1] * pv[2]);
        // densify claims nothing; it reads C words through C's walk (the full brickPhiAt).
        const d1 = await readTexels(device, await list.densify());
        // Inactive (the h pipeline LOD-off): today's LOD mesh, the h mesh, the vertices and the table.
        off.setSurfaceLod(false); assert.equal(list.lodActive, false); copy();
        const m0 = await mesh(on), href = await mesh(off), d0 = await readTexels(device, await list.densify());
        const t0 = (await readWords(device, list.phiStore)).slice(32, 32 + pv[0] * pv[1] * pv[2]);
        off.setSurfaceLod(true); assert.equal(list.lodActive, true); copy();
        checks++;
        // Walked bricks (BLOCK or F under the skip): their vertices are the inactive copy's, bit for bit.
        const [vx, vy, vz] = [nx + 1, ny + 1, nz + 1], b0 = new Uint32Array(d0.buffer), b1 = new Uint32Array(d1.buffer);
        let differ = 0;
        for (let i = 0; i < t1.length; i++) {
          const kind = t1[i]! >>> 30, was = t0[i]! >>> 30;
          if (was === BRICK_PHI_KIND.BLOCK && (kind === BRICK_PHI_KIND.C || kind === BRICK_PHI_KIND.FAR)) skipped++;
          if (kind !== BRICK_PHI_KIND.BLOCK && kind !== BRICK_PHI_KIND.F) continue;
          const bx = i % pv[0], by = Math.floor(i / pv[0]) % pv[1], bz = Math.floor(i / (pv[0] * pv[1]));
          for (let z = 8 * bz; z < Math.min(8 * bz + 8, vz); z++) for (let y = 8 * by; y < Math.min(8 * by + 8, vy); y++) for (let x = 8 * bx; x < Math.min(8 * bx + 8, vx); x++) {
            const j = x + vx * (y + vy * z); if (b0[j] !== b1[j]) differ++;
          }
        }
        assert.equal(differ, 0, `${name} step ${k}: ${differ} vertices of walked bricks differ from the inactive copy`);
        // The LOD mesh under the skip: finite, as closed as today's, within 0.1 h of it both ways.
        assert.ok(m1.every(Number.isFinite), `${name} step ${k}: the skipped LOD mesh is finite`);
        const edges = (m: Float32Array) => { const e = weldedOpenEdges(m, h); return { once: e.once, over: e.over }; };
        assert.deepEqual(edges(m1), edges(m0), `${name} step ${k}: the skipped LOD mesh's open and over-shared edges are today's`);
        for (const [a, b] of [[m1, m0], [m0, m1]] as const) {
          const q = surfaceQuery(b, h);
          for (let i = 0; i < a.length / 8; i++) worst = Math.max(worst, q([a[8 * i]!, a[8 * i + 1]!, a[8 * i + 2]!]).d / h);
        }
        // Calm water (the h mesh's normal within 10 degrees of up, 2 h from any splash bulge): the angle to the h mesh's.
        // A vertex the h mesh has too (the same point: an h crossing, e.g. a wall cube's copy of an edge whose top
        // copy is the h cube's) is compared with the h mesh's own normals there, the nearest of its copies; any other
        // with the nearest h triangle's. (At the walls the h scan's halo cubes carry a tilted fallback normal in both
        // meshes; the nearest triangle there is the top surface's.)
        const qh = surfaceQuery(href, h), at = (v: Float32Array, i: number) => [0, 1, 2].map(a => Math.round(v[8 * i + a]! / (1e-3 * h))).join(",");
        const copies = new Map<string, number[]>();
        for (let i = 0; i < href.length / 8; i++) { const k = at(href, i); (copies.get(k) ?? copies.set(k, []).get(k)!).push(i); }
        for (let i = 0; i < m1.length / 8; i++) {
          const r = qh([m1[8 * i]!, m1[8 * i + 1]!, m1[8 * i + 2]!]);
          if (r.d > 0.5 * h || r.n[1]! < Math.cos(Math.PI / 18)) continue;
          const dot = (n: ArrayLike<number>, o: number) => m1[8 * i + 4]! * n[o]! + m1[8 * i + 5]! * n[o + 1]! + m1[8 * i + 6]! * n[o + 2]!;
          const same = copies.get(at(m1, i));
          const c = Math.min(1, same ? Math.max(...same.map(j => dot(href, 8 * j + 4))) : dot(r.n, 0));
          calm.push(Math.acos(c) * 180 / Math.PI);
        }
      }
      calm.sort((a, b) => a - b);
      const pct = (p: number) => calm[Math.min(calm.length - 1, Math.floor(p * calm.length))] ?? 0;
      console.log(`present skip, ${name}: ${checks} checks, ${skipped} brick-copies skipped, Hausdorff ${worst.toFixed(4)} h, calm normals vs h mesh p50 ${pct(0.5).toFixed(3)} p99 ${pct(0.99).toFixed(3)} max ${pct(1).toFixed(3)} deg over ${calm.length}`);
      if (!ball) assert.ok(skipped > 0, `${name}: some brick was skipped`);
      assert.ok(worst <= 0.1, `${name}: Hausdorff ${worst} h over 0.1 h`);
      assert.ok(pct(0.99) <= 1, `${name}: calm normals p99 ${pct(0.99)} degrees over 1`);
    } finally { on.destroy(); off.destroy(); list.destroy(); e.destroy(); uniform.destroy(); bodies.destroy(); stub.destroy(); }
  });
});
