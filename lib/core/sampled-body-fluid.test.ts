/**
 * The sampled-volume body (the galleon) as the fluid and the solver see it: the brick engine's distance tables
 * (packSampledFluidTables, sampled by pbSampledDistance) against the CPU twin (SampledBodyGeometry.fluidDistance), a cut
 * opening the fluid's body locally, the support map and bounding radius holding the body, a scene carrying one through
 * save, load and undo, and the explicit refusals (an unloaded geometry, a spec without its shape, an unknown kind).
 * The AGENTS.md contract for the fluid half of the new representation (the raster half: sampled-body-raster.test.ts).
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { gunzipSync } from "node:zlib";
import { decodeMeshVolume } from "./imported-assets/mesh-volume";
import { cloneScene, defaultScene, validateScene, type Quaternion, type RigidBodyDescription, type SceneDescription, type Vec3 } from "./model";
import { registerSampledBodyGeometry, SampledBodyGeometry, sampledBodySlot, type SampledBodySpec } from "./sampled-body";
import { packSampledFluidTables, sampledFluidDistanceWGSL, SAMPLED_FLUID_HEADER_TEXELS } from "./sampled-body-gpu";
import { RIGID_BODY_CUT_ATLAS_WIDTH, type SolidBoxCut } from "./solid-cuts";
import { advanceRigidBodies, boundingRadius, initializeRigidBodies, initializeRigidBody, rigidSampledGeometry } from "./rigid-body";
import { rigidStateRecord } from "./webgpu-rigid-body";
import { sceneShapeCode } from "./scene-shape";

const SPEC: SampledBodySpec = { asset: "sailing-galleon", scale: 0.1, exclude: ["sail", "rope", "Tar-black pennant"], shell_m: 0.15, ballast: { below_m: -2.5, factor: 8 } };
let built: SampledBodyGeometry | undefined;
const galleon = () => built ??= registerSampledBodyGeometry(new SampledBodyGeometry(SPEC,
  decodeMeshVolume(gunzipSync(readFileSync(new URL("../../public/assets/galleons/sailing-galleon.fvx.gz", import.meta.url))), false)));
const identity: Quaternion = { w: 1, x: 0, y: 0, z: 0 };
const breach = (): SolidBoxCut => ({ center_m: { x: 0.5, y: -galleon().offset_m.y - 0.12, z: 0.2 }, halfExtents_m: { x: 0.2, y: 0.08, z: 0.08 }, orientation: identity });
const body = (cuts: SolidBoxCut[] = []): RigidBodyDescription => ({
  id: "galleon", name: "Galleon", shape: "sampled-volume", sampledVolume: SPEC, motion: "dynamic", dimensions_m: { x: 1, y: 1, z: 1 },
  density_kg_m3: 261, position_m: { x: 0, y: 1, z: 0 }, orientation: identity, linearVelocity_m_s: { x: 0, y: 0, z: 0 },
  angularVelocity_rad_s: { x: 0, y: 0, z: 0 }, restitution: 0, friction: 0.3, cuts,
});
/** Deterministic points: half in the body's box (near the surface, where the fluid reads it), half far outside. */
function points(count: number): Vec3[] {
  const g = galleon(), lo = g.bounds.min, hi = g.bounds.max, out: Vec3[] = [];
  let s = 12345;
  const r = () => (s = (s * 1103515245 + 12345) % 2147483648) / 2147483648;
  for (let i = 0; i < count; i++) {
    const pad = i % 2 ? 2 : 0;
    out.push({ x: lo.x - pad + r() * (hi.x - lo.x + 2 * pad), y: lo.y - pad + r() * (hi.y - lo.y + 2 * pad), z: lo.z - pad + r() * (hi.z - lo.z + 2 * pad) });
  }
  return out;
}
/** The fluid tables as the brick engine's bodyCuts array holds them: the cut atlas (zero here), then the tables. */
function cutsArray(): Float32Array<ArrayBuffer> {
  const slot = sampledBodySlot(SPEC), { data, packed } = packSampledFluidTables(new Set([slot]), slot + 1);
  assert.ok(packed.has(slot));
  const all = new Float32Array(4 * RIGID_BODY_CUT_ATLAS_WIDTH + data.length);
  all.set(data, 4 * RIGID_BODY_CUT_ATLAS_WIDTH);
  return all;
}
/** pbSampledDistance in f32 arithmetic order, read from the packed array (the CPU check of the packing). */
function packedDistance(cuts: Float32Array, slot: number, p: Vec3): number {
  const at = 4 * (RIGID_BODY_CUT_ATLAS_WIDTH + SAMPLED_FLUID_HEADER_TEXELS * slot), f = Math.fround;
  const h0 = cuts.subarray(at, at + 4), h1 = cuts.subarray(at + 4, at + 8), n = [h1[0]!, h1[1]!, h1[2]!].map(Math.round), base = Math.round(h1[3]!);
  const g = h0[3]!, q = [f((p.x - h0[0]!) / g - 0.5), f((p.y - h0[1]!) / g - 0.5), f((p.z - h0[2]!) / g - 0.5)];
  const c = q.map((v, a) => Math.min(Math.max(v, 0), n[a]! - 1)), outside = Math.hypot(q[0]! - c[0]!, q[1]! - c[1]!, q[2]! - c[2]!) * g;
  const i0 = c.map((v, a) => Math.min(Math.floor(v), n[a]! - 2)), fr = c.map((v, a) => v - i0[a]!);
  const sy = n[0]!, sz = n[0]! * n[1]!, i = i0[0]! + sy * i0[1]! + sz * i0[2]!;
  const cell = (k: number) => cuts[4 * base + k]!;
  const mix = (a: number, b: number, t: number) => a + (b - a) * t;
  const c00 = mix(cell(i), cell(i + 1), fr[0]!), c10 = mix(cell(i + sy), cell(i + sy + 1), fr[0]!);
  const c01 = mix(cell(i + sz), cell(i + sz + 1), fr[0]!), c11 = mix(cell(i + sy + sz), cell(i + sy + sz + 1), fr[0]!);
  return mix(mix(c00, c10, fr[1]!), mix(c01, c11, fr[1]!), fr[2]!) + outside;
}

test("sampled fluid tables: the packed grid read the GPU's way is the CPU twin, and a slot left unpacked reads absent", () => {
  const g = galleon(), slot = sampledBodySlot(SPEC), cuts = cutsArray();
  let worst = 0;
  for (const p of points(4000)) {
    const want = g.fluidDistance(p), got = packedDistance(cuts, slot, p);
    worst = Math.max(worst, Math.abs(got - want) / (1 + Math.abs(want)));
  }
  assert.ok(worst < 1e-5, `worst relative difference ${worst}`);
  // A slot the scene does not use gets a header with no grid: pbSampledDistance reads 1e20 (absent), and the host
  // refuses a body of that slot before upload (bodies-host.ts).
  const { data, packed } = packSampledFluidTables(new Set(), slot + 1);
  assert.equal(packed.size, 0);
  assert.deepEqual([...data.subarray(4 * SAMPLED_FLUID_HEADER_TEXELS * slot + 4, 4 * SAMPLED_FLUID_HEADER_TEXELS * slot + 8)], [0, 0, 0, 0]);
});

test("sampled fluid distance: near the hull it is the collision body's; far off a safe lower bound; a cut opens it locally", () => {
  const g = galleon(), cut = breach(), cell = g.cell_m, band = galleon().assetBricks.band * SPEC.scale;
  let near = 0;
  for (const p of points(8000)) {
    const exact = g.distance(p), fluid = g.fluidDistance(p);
    // Within the asset's narrow band (2 cm; past it the asset reads +band) the trilinear over the 2.2 cm grid is within
    // a cell of the collision body; past it the fluid still reads outside.
    if (exact < band - cell / 4) { near++; assert.ok(Math.abs(fluid - exact) < cell, `near ${JSON.stringify(p)}: ${fluid} vs ${exact}`); }
    else assert.ok(fluid > 0, `outside ${JSON.stringify(p)}: ${fluid}`);
    // The cut: inside it (padded by a cell) the fluid reads open; outside it, nothing changes, bit for bit.
    const opened = g.fluidDistance(p, [cut]);
    const d = { x: Math.abs(p.x - cut.center_m.x) - cut.halfExtents_m.x, y: Math.abs(p.y - cut.center_m.y) - cut.halfExtents_m.y, z: Math.abs(p.z - cut.center_m.z) - cut.halfExtents_m.z };
    if (Math.max(d.x, d.y, d.z) < 0) assert.ok(opened > 0, `in the cut ${JSON.stringify(p)} reads ${opened}`);
    if (Math.max(d.x, d.y, d.z) > Math.max(0, fluid)) assert.equal(opened, fluid, `outside the cut ${JSON.stringify(p)}`);
  }
  assert.ok(near > 150, `${near} samples in the band`);
  // The wall the breach crosses: solid intact, open once cut.
  const wall = { x: 0.45, y: cut.center_m.y, z: cut.center_m.z };
  assert.ok(g.fluidDistance(wall) < 0 && g.fluidDistance(wall, [cut]) > 0);
});

test("sampled support map and bounding radius hold every point of the body, in every direction", () => {
  const g = galleon(), R = g.boundingRadius_m;
  assert.equal(boundingRadius(body()), R);
  const dirs: Vec3[] = [];
  for (let i = 0; i < 64; i++) { const z = 1 - 2 * (i + .5) / 64, r = Math.sqrt(1 - z * z), a = i * 2.399963; dirs.push({ x: r * Math.cos(a), y: r * Math.sin(a), z }); }
  const support = dirs.map(d => g.supportRadius(d));
  let solid = 0;
  for (const p of points(20000)) {
    if (g.distance(p) > 0) continue;
    solid++;
    assert.ok(Math.hypot(p.x, p.y, p.z) <= R, `${JSON.stringify(p)} outside the bounding radius ${R}`);
    dirs.forEach((d, k) => assert.ok(p.x * d.x + p.y * d.y + p.z * d.z <= support[k]! + 1e-6, `support ${k} misses ${JSON.stringify(p)}`));
  }
  assert.ok(solid > 300, `${solid} solid samples`);
  const half = g.renderHalfExtent_m;
  assert.ok(half[0] > 0.5 && half[1] > 2 && half[2] > 2.5, `render half ${half}`);
});

test("a scene with a sampled-volume body saves, loads and undoes its cut exactly; the solver packs its slot", () => {
  const g = galleon(), scene: SceneDescription = cloneScene(defaultScene);
  scene.rigidBodies = [body()];
  assert.deepEqual(validateScene(scene), []);
  const saved = JSON.stringify(scene), loaded = JSON.parse(saved) as SceneDescription;
  assert.deepEqual(validateScene(loaded), []);
  assert.deepEqual(loaded.rigidBodies[0], scene.rigidBodies[0]);
  const [intact] = initializeRigidBodies(loaded.rigidBodies);
  assert.equal(rigidSampledGeometry(loaded.rigidBodies[0]!), g, "the saved spec names the loaded geometry");
  assert.ok(Math.abs(intact!.mass_kg - g.massProperties(261).mass_kg) < 1e-9);
  // An edit (a cut) and its undo.
  const edited = cloneScene(loaded); edited.rigidBodies[0] = { ...edited.rigidBodies[0]!, cuts: [breach()] };
  assert.deepEqual(validateScene(edited), []);
  const reloaded = JSON.parse(JSON.stringify(edited)) as SceneDescription;
  const cutBody = initializeRigidBody(reloaded.rigidBodies[0]!);
  assert.ok(Math.abs(cutBody.mass_kg - g.massProperties(261, [breach()]).mass_kg) < 1e-9 && cutBody.mass_kg < intact!.mass_kg);
  const undone = cloneScene(reloaded); undone.rigidBodies[0] = { ...undone.rigidBodies[0]!, cuts: reloaded.rigidBodies[0]!.cuts!.slice(0, -1) };
  assert.deepEqual(initializeRigidBody(undone.rigidBodies[0]!), intact);
  // The GPU record carries the shape's code and the geometry's slot in d.x.
  const record = rigidStateRecord(intact!, 1000, 0);
  assert.ok(record.includes(sceneShapeCode("sampled-volume")));
  assert.ok(record.includes(sampledBodySlot(SPEC)));
});

test("sampled bodies fail explicitly: an unloaded geometry, a shape without its spec, a spec without its shape, an unknown kind", () => {
  galleon();
  const unloaded = { ...body(), sampledVolume: { ...SPEC, scale: 0.2 } };
  assert.throws(() => initializeRigidBody(unloaded), /not loaded/);
  assert.throws(() => rigidSampledGeometry({ id: "x", shape: "sampled-volume" }), /needs its sampledVolume spec/);
  const scene: SceneDescription = cloneScene(defaultScene);
  scene.rigidBodies = [{ ...body(), sampledVolume: undefined }];
  assert.ok(validateScene(scene).some(e => /needs its sampledVolume spec/.test(e)));
  scene.rigidBodies = [{ ...body(), shape: "box" }];
  assert.ok(validateScene(scene).some(e => /only it may carry one/.test(e)));
  scene.rigidBodies = [{ ...body(), shape: "voxel-blob" as never, sampledVolume: undefined }];
  assert.ok(validateScene(scene).some(e => /Unsupported rigid shape voxel-blob/.test(e)));
  scene.rigidBodies = [{ ...body(), sampledVolume: { ...SPEC, shell_m: -1 } }];
  assert.ok(validateScene(scene).some(e => /shell_m/.test(e)));
});

test("a sampled hull meets a plane with the support against its normal: it rests on its keel, not its masttops", () => {
  const g = galleon(), scene = cloneScene(defaultScene);
  scene.container = { ...scene.container, width_m: 4, depth_m: 6, height_m: 6, top: "open", fillFraction: 0 };
  const [b] = initializeRigidBodies([{ ...body(), position_m: { x: 0, y: 1.2, z: 0 } }]);
  for (let k = 0; k < 120; k++) advanceRigidBodies([b!], scene, 1 / 60);
  // Its lowest point (the keel, the support against +y) on the floor; support(+y) is the masts' height above the centre.
  const keel = g.supportRadius({ x: 0, y: -1, z: 0 }), masts = g.supportRadius({ x: 0, y: 1, z: 0 });
  assert.ok(masts > 2 * keel, `keel ${keel} masts ${masts}`);
  assert.ok(Math.abs(b!.position_m.y - keel) < 0.02, `rests at ${b!.position_m.y}, keel reach ${keel}`);
});

test("the brick engine's sampled distance (GPU) is the CPU twin, point for point", { skip: !process.env.WEBGPU_NODE_MODULE }, async () => {
  const g = galleon(), slot = sampledBodySlot(SPEC), cuts = cutsArray(), list = points(8192);
  const { withUniformDevice } = await import("../../tests/helpers/uniform-geometric");
  await withUniformDevice("sampled fluid distance", async device => {
    const storage = (data: Float32Array<ArrayBuffer>, usage: number) => {
      const buffer = device.createBuffer({ size: Math.max(16, data.byteLength), usage: usage | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(buffer, 0, data); return buffer;
    };
    const pts = new Float32Array(4 * list.length);
    list.forEach((p, i) => pts.set([p.x, p.y, p.z, slot], 4 * i));
    const cutsBuffer = storage(cuts, GPUBufferUsage.STORAGE), pointBuffer = storage(pts, GPUBufferUsage.STORAGE);
    const out = device.createBuffer({ size: 4 * list.length, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const read = device.createBuffer({ size: 4 * list.length, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    try {
      const code = /* wgsl */`
@group(0) @binding(0) var<storage,read> bodyCuts:array<vec4f>;
@group(0) @binding(1) var<storage,read> points:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> distances:array<f32>;
${sampledFluidDistanceWGSL("bodyCuts")}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
 if(id.x>=arrayLength(&points)){return;}
 let p=points[id.x];distances[id.x]=pbSampledDistance(i32(round(p.w)),p.xyz);
}`;
      const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "main" } });
      const bind = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [cutsBuffer, pointBuffer, out].map((buffer, binding) => ({ binding, resource: { buffer } })) });
      const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
      pass.setPipeline(pipeline); pass.setBindGroup(0, bind); pass.dispatchWorkgroups(Math.ceil(list.length / 64)); pass.end();
      encoder.copyBufferToBuffer(out, 0, read, 0, 4 * list.length);
      device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const got = new Float32Array(read.getMappedRange().slice(0));
      read.unmap();
      let worst = 0, near = 0;
      list.forEach((p, i) => {
        const want = g.fluidDistance(p);
        worst = Math.max(worst, Math.abs(got[i]! - want) / (1 + Math.abs(want)));
        if (Math.abs(want) < 0.1) near++;
      });
      console.log(`sampled fluid distance: ${list.length} points (${near} within 0.1 m of the body), worst relative |GPU - CPU| ${worst.toExponential(3)}`);
      assert.ok(near > 200, `${near} points near the body`);
      assert.ok(worst < 1e-5, `worst relative difference ${worst}`);
    } finally { [cutsBuffer, pointBuffer, out, read].forEach(b => b.destroy()); }
  });
});
