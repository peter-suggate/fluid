/**
 * A moving sampled-volume body (the galleon at Broadside's toy scale) shades with the finish the same asset shows as
 * static scenery (lib/svo/features/materials/sampled-body-finish.wgsl.ts against sampled-surface-textures.wgsl.ts):
 * the finish tables after the raster's, the atlas tail the body's images take, and on the GPU the two evaluations at
 * every pixel the real rigid raster hits. A cut wall shows the palette (scenery's cut faces), nothing outside the cut
 * changes, and a geometry whose mapping is not its volume's fails explicitly.
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { gunzipSync } from "node:zlib";
import { decodeMeshVolume, type MeshVolume } from "../lib/core/imported-assets/mesh-volume";
import { attachSurfaceMapping } from "../lib/core/imported-assets/surface-mapping";
import { packMeshAsset, registerMeshAsset } from "../lib/core/imported-assets/asset-library";
import { sceneSurfaceTextureAtlas, meshSurfaceTextureAtlas } from "../lib/core/imported-assets/surface-texture-atlas";
import type { CameraState, Quaternion, RigidBodyDescription, Vec3 } from "../lib/core/model";
import { cameraBasis, cameraPosition } from "../lib/core/math";
import { viewportRayForPixel, VIEW_UNIFORM_BYTES, VIEW_UNIFORM_FLOATS } from "../lib/core/webgpu-camera";
import { RigidCutRenderAtlas, rigidCutRenderWGSL, SAMPLED_VOLUME_RENDER_TAG } from "../lib/core/rigid-cut-render";
import { packSampledRasterTables, SAMPLED_RASTER_HEADER_TEXELS, sampledBodySurfaceTextures, sampledBodyTextureLayout } from "../lib/core/sampled-body-gpu";
import { registerSampledBodyGeometry, SampledBodyGeometry, sampledBodySlot, type SampledBodySpec } from "../lib/core/sampled-body";
import { RIGID_BODY_CUT_ATLAS_WIDTH, type SolidBoxCut } from "../lib/core/solid-cuts";
import { GPU_RIGID_BODY_CAPACITY } from "../lib/core/rigid-capacity";
import { svoRigidRasterShader, svoRigidRasterInputBindGroupLayoutEntries } from "../lib/svo/features/primary-visibility/webgpu-svo-rigid-raster";
import { SVO_DRY_RIGID_MOTION_UNIFORM_BYTES } from "../lib/svo/pipeline/webgpu-svo-dry-scene";
import { sampledSurfaceTexturesWGSL } from "../lib/svo/features/materials/sampled-surface-textures.wgsl";
import { sampledBodyFinishWGSL } from "../lib/svo/features/materials/sampled-body-finish.wgsl";
import { SurfaceTextureAtlasGpu } from "../lib/svo/features/materials/surface-texture-atlas-gpu";

const ASSET = "sailing-galleon";
const SPEC: SampledBodySpec = { asset: ASSET, scale: 0.1, exclude: ["sail", "rope", "Tar-black pennant"], shell_m: 0.15, ballast: { below_m: -2.5, factor: 8 } };
const asset = (name: string) => readFileSync(new URL(`../public/assets/galleons/${name}`, import.meta.url));
let loaded: Promise<{ volume: MeshVolume; geometry: SampledBodyGeometry }> | undefined;
/** The galleon as the loader builds it: its FVX with the FVM companion attached, registered as scenery and as a body. */
const galleon = () => loaded ??= (async () => {
  const bytes = gunzipSync(asset("sailing-galleon.fvx.gz")), volume = decodeMeshVolume(bytes, false);
  await attachSurfaceMapping(volume, bytes, asset("sailing-galleon.fvm.gz"));
  registerMeshAsset(ASSET, volume);
  return { volume, geometry: registerSampledBodyGeometry(new SampledBodyGeometry(SPEC, volume)) };
})();
const identity: Quaternion = { w: 1, x: 0, y: 0, z: 0 };

test("finish tables: h3 names them; charts, materials and nodes are the FVM's records in the body's frame", async () => {
  const { volume, geometry: g } = await galleon(), mapping = volume.surfaceMapping!, slot = sampledBodySlot(SPEC);
  const finish = g.surfaceFinish()!, data = packSampledRasterTables(slot + 1), h = 4 * SAMPLED_RASTER_HEADER_TEXELS * slot;
  const M = mapping.header.materials.length, N = mapping.header.mappingCount, F = volume.header.materials.length;
  assert.deepEqual([data[h + 13], data[h + 14], data[h + 15]], [mapping.header.textureLayerCount, N + F, M + F], "suffix, charts, materials");
  const first = data[h + 12]! - RIGID_BODY_CUT_ATLAS_WIDTH;
  assert.ok(first >= data[h + 9]! - RIGID_BODY_CUT_ATLAS_WIDTH + Math.ceil(729 * g.assetBricks.nodes.length / 4), "the finish follows the raster's nodes");
  assert.deepEqual([...data.subarray(4 * first, 4 * first + finish.materials.length)], [...finish.materials]);
  // Materials pair FVM records with their FVX palette twin by name.
  mapping.header.materials.forEach((m, j) => {
    const twin = volume.header.materials.find(p => p.name === m.name)!;
    assert.ok(twin, `FVM material ${m.name} has an FVX twin`);
    assert.deepEqual([...finish.materials.subarray(16 * j + 12, 16 * j + 15)], twin.baseColorLinear.map(Math.fround));
    assert.equal(finish.materials[16 * j + 4], m.colorRoughnessLayer === 0xffffffff ? -1 : m.colorRoughnessLayer);
  });
  // A chart's rows take asset metres from the asset's origin: they agree with the FVM's at an absolute point.
  const records = new Float32Array(mapping.mappings.buffer), o = volume.header.origin, p = [1.5, 2.25, -3];
  for (const m of [1, 7, N - 1]) for (const row of [0, 4]) {
    const raw = records[16 * m + row]! * p[0]! + records[16 * m + row + 1]! * p[1]! + records[16 * m + row + 2]! * p[2]! + records[16 * m + row + 3]!;
    const mine = finish.mappings[12 * m + row]! * (p[0]! - o[0]) + finish.mappings[12 * m + row + 1]! * (p[1]! - o[1]) + finish.mappings[12 * m + row + 2]! * (p[2]! - o[2]) + finish.mappings[12 * m + row + 3]!;
    assert.ok(Math.abs(raw - mine) < 1e-4 * Math.max(1, Math.abs(raw)), `chart ${m} row ${row}: ${raw} vs ${mine}`);
    assert.equal(Math.abs(finish.mappings[12 * m + 11]!) - 1, mapping.mappings[16 * m + 12], "tangent w carries the material");
  }
  // Nodes: a charted node keeps its chart and a 12-bit normal; excluded materials (rigging, sails) take none.
  const exclude = new Set(SPEC.exclude!.map(n => volume.header.materials.findIndex(m => m.name === n) + 1));
  let charted = 0, excluded = 0, k = 0;
  for (const brick of volume.bricks.values()) {
    for (let n = 0; n < 729; n += 7) {
      const i = 729 * k + n, chart = mapping.nodes[2 * i]!, material = brick.material[n]!;
      if (exclude.has(material)) { if (chart) excluded++; assert.equal(finish.nodes[2 * i], 0); continue; }
      if (!chart) continue;
      charted++; assert.equal(finish.nodes[2 * i], chart);
      const w = mapping.nodes[2 * i + 1]!, q = finish.nodes[2 * i + 1]!;
      assert.ok(Math.abs((q % 4096) / 4095 - (w & 65535) / 65535) <= 0.5 / 4095 + 1e-9 && Math.abs(Math.floor(q / 4096) / 4095 - (w >>> 16) / 65535) <= 0.5 / 4095 + 1e-9);
    }
    k++;
  }
  assert.ok(charted > 10000 && excluded > 1000, `${charted} charted, ${excluded} excluded nodes sampled`);
  // The body's images: its asset's mapping is the atlas tail, counted back from the end, after the scenery's own.
  assert.deepEqual(sampledBodyTextureLayout().suffix[slot], mapping.header.textureLayerCount);
  const tail = sampledBodySurfaceTextures([slot]);
  assert.deepEqual(tail, [mapping]);
  assert.deepEqual(sampledBodySurfaceTextures([]), []);
  const scenery = meshSurfaceTextureAtlas([ASSET])!, scene = sceneSurfaceTextureAtlas([ASSET], tail)!;
  assert.equal(scene.layers, 2 * scenery.layers);
  assert.equal(sceneSurfaceTextureAtlas([ASSET], tail, scene), scene, "the same images keep the atlas object");
  assert.equal(sceneSurfaceTextureAtlas([ASSET], [], scenery), scenery);
  assert.notEqual(sceneSurfaceTextureAtlas([ASSET], [], scene), scene);
});

test("finish tables: a mapping that is not the volume's fails explicitly", async () => {
  const { volume } = await galleon(), mapping = volume.surfaceMapping!;
  const other = { ...volume, surfaceMapping: { ...mapping, header: { ...mapping.header, brickCount: mapping.header.brickCount - 1 } } };
  assert.throws(() => new SampledBodyGeometry({ ...SPEC, scale: 0.2 }, other), /surface mapping does not belong/);
  assert.throws(() => new SampledBodyGeometry({ ...SPEC, scale: 0.2 }, { ...volume, surfaceMapping: { ...mapping, header: { ...mapping.header, asset: "other" } } }), /surface mapping does not belong/);
  // Without a mapping the body keeps its own shading: no finish tables, h3 zero.
  const plain = new SampledBodyGeometry({ ...SPEC, scale: 0.3 }, { header: volume.header, bricks: volume.bricks });
  assert.equal(plain.surfaceFinish(), undefined);
});

const body = (position_m: Vec3, orientation: Quaternion, cuts: SolidBoxCut[]): RigidBodyDescription => ({
  id: "galleon", name: "Galleon", shape: "sampled-volume", sampledVolume: SPEC, motion: "dynamic", dimensions_m: { x: 1, y: 1, z: 1 },
  density_kg_m3: 261, position_m, orientation, linearVelocity_m_s: { x: 0, y: 0, z: 0 }, angularVelocity_rad_s: { x: 0, y: 0, z: 0 },
  restitution: 0, friction: 0.3, cuts,
});
const rotate = (q: Quaternion, v: Vec3): Vec3 => {
  const tx = 2 * (q.y * v.z - q.z * v.y), ty = 2 * (q.z * v.x - q.x * v.z), tz = 2 * (q.x * v.y - q.y * v.x);
  return { x: v.x + q.w * tx + q.y * tz - q.z * ty, y: v.y + q.w * ty + q.z * tx - q.x * tz, z: v.z + q.w * tz + q.x * ty - q.y * tx };
};
const srgb8 = (v: number) => Math.round(255 * Math.min(1, Math.max(0, v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055)));

test("the galleon as a body shades as the galleon as scenery: same base, roughness, metallic and normal at every hull pixel; a cut wall shows the palette", { skip: !process.env.WEBGPU_NODE_MODULE }, async () => {
  const { volume, geometry: g } = await galleon(), slot = sampledBodySlot(SPEC), h = volume.header;
  const { withUniformDevice } = await import("./helpers/uniform-geometric");
  await withUniformDevice("sampled body finish", async device => {
    const width = 128, height = 128, pixels = width * height;
    const uniform = device.createBuffer({ size: VIEW_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const bodies = device.createBuffer({ size: 64 * GPU_RIGID_BODY_CAPACITY, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const motion = device.createBuffer({ size: SVO_DRY_RIGID_MOTION_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM });
    const atlas = new RigidCutRenderAtlas(device), images = new SurfaceTextureAtlasGpu(device);
    const textures = (["rgba32uint", "rgba16uint", "rg32uint"] as const).map(format => device.createTexture({ size: [width, height], format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC }));
    const depth = device.createTexture({ size: [width, height], format: "depth32float", usage: GPUTextureUsage.RENDER_ATTACHMENT });
    const read = device.createBuffer({ size: pixels * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    // The scenery's arena: the asset packed as field programs pack it, its images first in the atlas (layer base 0).
    const arena = packMeshAsset(ASSET).slice(); arena[15] = 0;
    const data = device.createBuffer({ size: arena.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(data, 0, arena);
    images.publish(sceneSurfaceTextureAtlas([ASSET], sampledBodySurfaceTextures([slot])));
    const points = device.createBuffer({ size: pixels * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const pose = device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const output = device.createBuffer({ size: pixels * 6 * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const readOut = device.createBuffer({ size: output.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    try {
      const module = device.createShaderModule({ code: svoRigidRasterShader }), layout = device.createBindGroupLayout({ entries: svoRigidRasterInputBindGroupLayoutEntries() });
      const pipeline = await device.createRenderPipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }), vertex: { module, entryPoint: "rigidRasterVertex" },
        fragment: { module, entryPoint: "rigidRasterFragment", targets: [{ format: "rgba32uint" }, { format: "rgba16uint" }, { format: "rg32uint" }] },
        primitive: { topology: "triangle-list", cullMode: "none" }, depthStencil: { format: "depth32float", depthCompare: "greater", depthWriteEnabled: true } });
      const finishModule = device.createShaderModule({ code: /* wgsl */ `
struct Pose{position:vec4f,orientation:vec4f,offsetScale:vec4f,center:vec4f,flags:vec4f}
@group(0) @binding(0) var<storage,read> data:array<u32>;
@group(0) @binding(1) var<storage,read> points:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> output:array<vec4f>;
@group(0) @binding(3) var<uniform> pose:Pose;
@group(0) @binding(28) var surfaceTextureImages:texture_2d_array<f32>;
${rigidCutRenderWGSL(0, 15)}
fn drySceneWord(at:u32)->u32{return data[at];}
${sampledSurfaceTexturesWGSL}
${sampledBodyFinishWGSL}
fn qrotWxyz(q:vec4f,v:vec3f)->vec3f { let a=cross(q.yzw,v); return v+2.0*(q.x*a+cross(q.yzw,a)); }
fn qinvWxyz(q:vec4f,v:vec3f)->vec3f { return qrotWxyz(vec4f(q.x,-q.yzw),v); }
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
  let i=id.x;if(i>=arrayLength(&points)){return;}
  let point=points[i];for(var k=0u;k<6u;k++){output[6u*i+k]=vec4f(0);}
  if(point.w<=0.0){return;}
  let q=pose.orientation;let local=qinvWxyz(q,point.xyz-pose.position.xyz);
  let geometric=sampledRasterNormal(sampledRasterVolume(0u),local);
  // The body: program.ts's drySampledBodyFinish (body frame in, world normal out).
  let moving=sampledBodyImageSurface(0u,local,geometric,point.w,pose.flags.x>0.5);
  // The scenery: the same asset point in its centred frame, at the same pose, a pixel the same share of the asset.
  let scenery=sampledImageSurface(0u,(local+pose.offsetScale.xyz)/pose.offsetScale.w-pose.center.xyz,point.w/pose.offsetScale.w);
  output[6u*i]=vec4f(moving.base,moving.roughness);output[6u*i+1u]=vec4f(qrotWxyz(q,moving.normal),moving.metallic);
  output[6u*i+2u]=vec4f(f32(moving.valid),f32(moving.textured),0,0);
  output[6u*i+3u]=vec4f(scenery.base,scenery.roughness);output[6u*i+4u]=vec4f(qrotWxyz(q,scenery.normal),scenery.metallic);
  output[6u*i+5u]=vec4f(qrotWxyz(q,geometric),f32(scenery.valid));
}` });
      assert.deepEqual((await finishModule.getCompilationInfo()).messages.filter(m => m.type === "error").map(m => m.message), []);
      const finishPipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module: finishModule, entryPoint: "main" } });

      /** Raster the body (the real rigid pipeline), then evaluate body and scenery finish at each hit. */
      const shade = async (b: RigidBodyDescription, camera: CameraState, textured = true) => {
        const basis = cameraBasis(camera), view = new Float32Array(VIEW_UNIFORM_FLOATS);
        view.set([width, height, 0, 0, basis.position.x, basis.position.y, basis.position.z, camera.tanHalfFov ?? .4, camera.target_m.x, camera.target_m.y, camera.target_m.z, 1]); view[18] = 1;
        view.set([basis.right.x, basis.right.y, basis.right.z, 0], 104); device.queue.writeBuffer(uniform, 0, view);
        const half = g.renderHalfExtent_m, q = b.orientation;
        device.queue.writeBuffer(bodies, 0, new Float32Array([b.position_m.x, b.position_m.y, b.position_m.z, g.boundingRadius_m, ...half, SAMPLED_VOLUME_RENDER_TAG, q.w, q.x, q.y, q.z, .36, .24, .14, 0]));
        atlas.setBodies([b]);
        const group = device.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: uniform } }, { binding: 1, resource: { buffer: bodies } }, { binding: 14, resource: { buffer: motion } }, { binding: 15, resource: atlas.view }] });
        let encoder = device.createCommandEncoder();
        const pass = encoder.beginRenderPass({
          colorAttachments: textures.map(texture => ({ view: texture.createView(), clearValue: [0, 0, 0, 0], loadOp: "clear" as const, storeOp: "store" as const })),
          depthStencilAttachment: { view: depth.createView(), depthClearValue: 0, depthLoadOp: "clear", depthStoreOp: "store" } });
        pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.draw(36, 1); pass.end();
        encoder.copyTextureToBuffer({ texture: textures[2]! }, { buffer: read, bytesPerRow: width * 8 }, [width, height]); device.queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const raw = new Float32Array(read.getMappedRange().slice(0)); read.unmap();
        const t = Float32Array.from({ length: pixels }, (_, i) => raw[2 * i]!), world = new Float32Array(4 * pixels), tan = camera.tanHalfFov ?? .4;
        for (let i = 0; i < pixels; i++) {
          if (!(t[i]! > 0)) continue;
          const ray = viewportRayForPixel(camera, i % width, Math.floor(i / width), width, height);
          world.set([ray.origin.x + ray.direction.x * t[i]!, ray.origin.y + ray.direction.y * t[i]!, ray.origin.z + ray.direction.z * t[i]!, 2 * t[i]! * tan / height], 4 * i);
        }
        device.queue.writeBuffer(points, 0, world);
        const s = SPEC.scale, o = g.offset_m, center = h.origin.map((v, a) => v + h.dimensions[a]! * h.cellSize / 2);
        device.queue.writeBuffer(pose, 0, new Float32Array([b.position_m.x, b.position_m.y, b.position_m.z, 0, q.w, q.x, q.y, q.z, o.x, o.y, o.z, s, ...center, 0, textured ? 1 : 0, 0, 0, 0]));
        const finishGroup = device.createBindGroup({ layout: finishPipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: data } }, { binding: 1, resource: { buffer: points } },
          { binding: 2, resource: { buffer: output } }, { binding: 3, resource: { buffer: pose } }, { binding: 15, resource: atlas.view }, { binding: 28, resource: images.view }] });
        encoder = device.createCommandEncoder();
        const compute = encoder.beginComputePass(); compute.setPipeline(finishPipeline); compute.setBindGroup(0, finishGroup); compute.dispatchWorkgroups(Math.ceil(pixels / 64)); compute.end();
        encoder.copyBufferToBuffer(output, 0, readOut, 0, readOut.size); device.queue.submit([encoder.finish()]);
        await readOut.mapAsync(GPUMapMode.READ);
        const out = new Float32Array(readOut.getMappedRange().slice(0)); readOut.unmap();
        return { t, world, out };
      };
      /** The FVX materials (1-based, 0 air) at the hit cell's eight corners, from the volume itself. */
      const corners = (b: RigidBodyDescription, world: Float32Array, i: number): number[] => {
        const inv = { ...b.orientation, x: -b.orientation.x, y: -b.orientation.y, z: -b.orientation.z };
        const l = rotate(inv, { x: world[4 * i]! - b.position_m.x, y: world[4 * i + 1]! - b.position_m.y, z: world[4 * i + 2]! - b.position_m.z });
        const a = [l.x, l.y, l.z].map((v, k) => ((v + [g.offset_m.x, g.offset_m.y, g.offset_m.z][k]!) / SPEC.scale - h.origin[k]!) / h.cellSize);
        const cell = a.map((v, k) => Math.min(Math.max(Math.floor(v), 0), h.dimensions[k]! - 1)), brick = cell.map(v => v >> 3);
        const found = volume.bricks.get(brick.map(v => v * 8).join());
        return [0, 1, 2, 3, 4, 5, 6, 7].map(k => {
          const n = cell.map((v, j) => v - 8 * brick[j]! + ((k >> j) & 1));
          return found ? found.material[n[0]! + 9 * (n[1]! + 9 * n[2]!)]! : 0;
        });
      };
      /** The one material of a cell's solid corners (0 when they mix or there are none). */
      const sole = (materials: number[]) => { const solid = materials.filter(m => m); return solid.length && solid.every(m => m === solid[0]) ? solid[0]! : 0; };
      /** The material most of a cell's solid corners hold (at least five of the eight). */
      const majority = (materials: number[]) => { for (const m of materials) if (m && materials.filter(n => n === m).length >= 5) return m; return 0; };
      const materialIndex = (name: string) => h.materials.findIndex(m => m.name === name) + 1;
      const excluded = new Set(SPEC.exclude!.map(materialIndex)), hull = materialIndex("galleon_body0"), window = materialIndex("window"), lamp = materialIndex("lamp");
      const light = { x: .4, y: .8, z: .45 }, ll = Math.hypot(light.x, light.y, light.z);
      const shadeColor = (out: Float32Array, at: number) => {
        const n = { x: out[at + 4]!, y: out[at + 5]!, z: out[at + 6]! }, lambert = Math.max(0, (n.x * light.x + n.y * light.y + n.z * light.z) / ll);
        return [0, 1, 2].map(c => srgb8(out[at + c]! * (.25 + .75 * lambert)));
      };

      // Parity at Broadside's pose: yawed a quarter turn and moved, from a raised three-quarter view.
      const yaw = { w: Math.cos(Math.PI / 4), x: 0, y: Math.sin(Math.PI / 4), z: 0 };
      const posed = body({ x: .3, y: 1.2, z: -.2 }, yaw, []);
      const views: CameraState[] = [
        { azimuth_rad: .6, elevation_rad: .3, roll_rad: 0, distance_m: 6, target_m: { x: .3, y: 1.8, z: -.2 }, tanHalfFov: .4 },
        { azimuth_rad: 2.2, elevation_rad: .15, roll_rad: 0, distance_m: 2.5, target_m: { x: .3, y: 1.6, z: -.2 }, tanHalfFov: .4 },
      ];
      // The stern (body -z, world -x at this yaw), where the windows and the lamp are.
      const stern = { x: .3 - 1.4, y: 1.2 + .55, z: -.2 }, sternView: CameraState = { azimuth_rad: 0, elevation_rad: .12, roll_rad: 0, distance_m: 2, target_m: stern, tanHalfFov: .4 };
      sternView.azimuth_rad = Array.from({ length: 16 }, (_, k) => k * Math.PI / 8).reduce((best, a) => cameraPosition({ ...sternView, azimuth_rad: a }).x < cameraPosition({ ...sternView, azimuth_rad: best }).x ? a : best, 0);
      views.push(sternView);
      let hits = 0, both = 0, onlyOne = 0, rigging = 0, within = 0, worstColor = 0, worstNormal = 0, worstBase = 0, compared = 0;
      const groups = new Map<number, { sum: number[]; sq: number; n: number }>();
      for (const camera of views) {
        const { t, out, world } = await shade(posed, camera);
        for (let i = 0; i < pixels; i++) {
          if (!(t[i]! > 0)) continue;
          hits++;
          const at = 24 * i, bodyValid = out[at + 8]! > 0, sceneryValid = out[at + 23]! > 0, materials = corners(posed, world, i);
          // The body has no rigging or sails: a cell touching them shades without them, as scenery cannot.
          if (materials.some(m => excluded.has(m))) { rigging++; continue; }
          if (bodyValid !== sceneryValid) { onlyOne++; continue; }
          if (!bodyValid) continue;
          both++;
          const mb = shadeColor(out, at), ms = shadeColor(out.subarray(12), at);
          const dColor = Math.max(...mb.map((v, c) => Math.abs(v - ms[c]!)));
          const dBase = Math.max(...[0, 1, 2, 3].map(c => Math.abs(out[at + c]! - out[at + 12 + c]!)), Math.abs(out[at + 7]! - out[at + 19]!));
          const dNormal = Math.acos(Math.min(1, out[at + 4]! * out[at + 16]! + out[at + 5]! * out[at + 17]! + out[at + 6]! * out[at + 18]!));
          compared++; if (dColor <= 2) within++;
          worstColor = Math.max(worstColor, dColor); worstBase = Math.max(worstBase, dBase); worstNormal = Math.max(worstNormal, dNormal);
          const only = majority(materials);
          if (only) {
            const entry = groups.get(only) ?? { sum: [0, 0, 0], sq: 0, n: 0 };
            mb.forEach((v, c) => entry.sum[c]! += v); entry.sq += mb[0]! * mb[0]!; entry.n++; groups.set(only, entry);
          }
        }
      }
      const mean = (m: number) => { const e = groups.get(m)!; return e.sum.map(v => v / e.n); };
      const spread = (m: number) => { const e = groups.get(m)!, mu = e.sum[0]! / e.n; return Math.sqrt(Math.max(0, e.sq / e.n - mu * mu)); };
      console.log(`sampled body finish: ${hits} hits, ${both} compared, ${onlyOne} valid in one only, ${rigging} beside excluded rigging; ${within}/${compared} within 2/255 shaded, worst ${worstColor}/255, worst attribute ${worstBase.toExponential(2)}, worst normal ${(worstNormal * 180 / Math.PI).toFixed(3)} deg`);
      console.log(`sampled body finish groups: ${[...groups].map(([m, e]) => `${h.materials[m - 1]!.name} n=${e.n} mean=${mean(m).map(v => v.toFixed(0)).join("/")} spread=${spread(m).toFixed(1)}`).join("; ")}`);
      assert.ok(compared > 3000, `${compared} pixels compared`);
      assert.ok(onlyOne <= 0.002 * hits, `${onlyOne} of ${hits} pixels have a finish on one side only`);
      // 12-bit node normals (16 in the scenery arena) and f32 pose rounding: a shaded channel moves by at most a
      // couple of 8-bit steps; a texel boundary sampled either side of a rounded uv can move one pixel further.
      assert.ok(within >= 0.995 * compared, `${within} of ${compared} pixels within 2/255`);
      // The parts keep their own materials: the hull's texture is not the window's or the lamp's, and it varies.
      for (const m of [hull, window, lamp]) assert.ok((groups.get(m)?.n ?? 0) > 5, `${h.materials[m - 1]?.name}: ${groups.get(m)?.n ?? 0} pixels`);
      const distance = (a: number[], b: number[]) => Math.max(...a.map((v, c) => Math.abs(v - b[c]!)));
      assert.ok(distance(mean(hull), mean(window)) > 8 && distance(mean(hull), mean(lamp)) > 8, "hull, window and lamp differ");
      assert.ok(spread(hull) > 3, `the hull is textured (spread ${spread(hull)})`);
      assert.ok(distance(mean(hull), [srgb8(.36), srgb8(.24), srgb8(.14)]) > 4 || spread(hull) > 3, "the hull is not the body's single colour");

      // Surface textures off: the body shows the palette, as scenery does.
      {
        const { t, out, world } = await shade(posed, views[0]!, false);
        const palette = h.materials[hull - 1]!.baseColorLinear;
        let solid = 0, matched = 0;
        for (let i = 0; i < pixels; i++) {
          if (!(t[i]! > 0) || !(out[24 * i + 8]! > 0)) continue;
          assert.equal(out[24 * i + 9], 0, "untextured");
          if (sole(corners(posed, world, i)) !== hull) continue;
          solid++; if (palette.every((v, c) => Math.abs(out[24 * i + c]! - v) < 1e-5)) matched++;
        }
        assert.ok(solid > 500 && matched === solid, `${matched} of ${solid} all-hull pixels show the hull palette`);
      }

      // A cut: the bow off (body +z past 1.2 m), seen face on from ahead. Every wall of the galleon is a cell or two
      // thick, so the cut face is the cross-section of its planking and decks. The wall shows the palette and the
      // traced normal; nothing else changes.
      const cut: SolidBoxCut = { center_m: { x: 0, y: 1.5, z: 2.2 }, halfExtents_m: { x: 1.5, y: 2.5, z: 1 }, orientation: identity };
      const upright = body({ x: 0, y: 0, z: 0 }, identity, []), holed = body({ x: 0, y: 0, z: 0 }, identity, [cut]);
      const ahead: CameraState = { azimuth_rad: 0, elevation_rad: .2, roll_rad: 0, distance_m: 2.4, target_m: { x: 0, y: .6, z: 1.2 }, tanHalfFov: .35 };
      ahead.azimuth_rad = Array.from({ length: 16 }, (_, k) => k * Math.PI / 8).reduce((best, a) => cameraPosition({ ...ahead, azimuth_rad: a }).z > cameraPosition({ ...ahead, azimuth_rad: best }).z ? a : best, 0) + .2;
      const close = ahead;
      const before = await shade(upright, close), after = await shade(holed, close);
      let wall = 0, wallPalette = 0, wallNormal = 0, same = 0, changed = 0;
      const boxDistance = (p: Vec3) => Math.max(Math.abs(p.x - cut.center_m.x) - cut.halfExtents_m.x, Math.abs(p.y - cut.center_m.y) - cut.halfExtents_m.y, Math.abs(p.z - cut.center_m.z) - cut.halfExtents_m.z);
      for (let i = 0; i < pixels; i++) {
        if (!(after.t[i]! > 0)) continue;
        const at = 24 * i;
        if (before.t[i] === after.t[i]) {
          if ([...after.out.subarray(at, at + 12)].every((v, k) => v === before.out[at + k])) same++; else changed++;
          continue;
        }
        const p = { x: after.world[4 * i]!, y: after.world[4 * i + 1]!, z: after.world[4 * i + 2]! };
        // On the cut face: at the box's face (z = 1.2 m) with the face's traced normal (+z). An authored surface just
        // behind the face (a deck top or plank edge the face-on camera grazes) is within the band but not the face.
        if (Math.abs(boxDistance(p)) > 2e-3 || after.out[at + 22]! < 0.99 || !(after.out[at + 8]! > 0)) continue;
        if (sole(corners(holed, after.world, i)) !== hull) continue;
        wall++;
        const palette = h.materials[hull - 1]!.baseColorLinear;
        if (after.out[at + 9] === 0 && palette.every((v, c) => Math.abs(after.out[at + c]! - v) < 1e-5)) wallPalette++;
        if (Math.abs(after.out[at + 4]! * after.out[at + 20]! + after.out[at + 5]! * after.out[at + 21]! + after.out[at + 6]! * after.out[at + 22]! - 1) < 1e-5) wallNormal++;
      }
      console.log(`sampled body finish cut: ${wall} wall pixels (${wallPalette} palette, ${wallNormal} traced normal), ${same} unchanged pixels identical, ${changed} not`);
      // Pixels where the cut face meets an authored surface (within a thousandth of a cell) may read either.
      assert.ok(wall > 100, `${wall} wall pixels`);
      assert.ok(wallPalette >= 0.99 * wall, `${wallPalette} of ${wall}: a cut wall shows the interior palette, as scenery's cut faces`);
      assert.ok(wallNormal >= 0.99 * wall, `${wallNormal} of ${wall}: a cut wall keeps the traced normal`);
      assert.equal(changed, 0, "a pixel whose surface the cut did not move keeps its finish exactly");
      assert.ok(same > 1000);
    } finally {
      for (const b of [read, readOut]) if (b.mapState === "mapped") b.unmap();
      for (const b of [read, readOut, uniform, bodies, motion, data, points, pose, output]) b.destroy();
      for (const t of textures) t.destroy(); depth.destroy(); atlas.destroy(); images.destroy();
    }
  });
});
