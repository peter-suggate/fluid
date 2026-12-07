/**
 * The sampled-volume body (the galleon) in the moving-rigid raster (render tag 13, sampledSurfaceHit) against the CPU
 * oracle (SampledBodyGeometry.raycastWorld on the visible surface): the same nearest visible surface pixel by pixel, a
 * local cut opens raster and oracle together, and every pixel whose ray never enters the cut is bit-identical before
 * and after it (untouched fidelity). The AGENTS.md contract for the raster half of the new representation.
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { gunzipSync } from "node:zlib";
import { decodeMeshVolume } from "./imported-assets/mesh-volume";
import type { CameraState, Quaternion, RigidBodyDescription, Vec3 } from "./model";
import { cameraBasis, cameraPosition } from "./math";
import { cameraTanHalfFov, viewportRayForPixel, VIEW_UNIFORM_BYTES, VIEW_UNIFORM_FLOATS } from "./webgpu-camera";
import { RigidCutRenderAtlas, SAMPLED_VOLUME_RENDER_TAG } from "./rigid-cut-render";
import { packSampledRasterTables, SAMPLED_RASTER_HEADER_TEXELS } from "./sampled-body-gpu";
import { registerSampledBodyGeometry, SampledBodyGeometry, sampledBodySlot, type SampledBodySpec } from "./sampled-body";
import type { SolidBoxCut } from "./solid-cuts";
import { RIGID_BODY_CUT_ATLAS_WIDTH } from "./solid-cuts";
import { GPU_RIGID_BODY_CAPACITY } from "./rigid-capacity";
import { svoRigidRasterShader, svoRigidRasterInputBindGroupLayoutEntries } from "../svo/features/primary-visibility/webgpu-svo-rigid-raster";
import { SVO_DRY_RIGID_MOTION_UNIFORM_BYTES } from "../svo/pipeline/webgpu-svo-dry-scene";

const SPEC: SampledBodySpec = { asset: "sailing-galleon", scale: 0.1, exclude: ["sail", "rope", "Tar-black pennant"], shell_m: 0.15, ballast: { below_m: -2.5, factor: 8 } };
let built: SampledBodyGeometry | undefined;
const galleon = () => built ??= registerSampledBodyGeometry(new SampledBodyGeometry(SPEC,
  decodeMeshVolume(gunzipSync(readFileSync(new URL("../../public/assets/galleons/sailing-galleon.fvx.gz", import.meta.url))), false)));
const identity: Quaternion = { w: 1, x: 0, y: 0, z: 0 };
/** The breach of sampled-body.test.ts: the starboard (+x) side just below the waterline, amidships. */
const breach = (): SolidBoxCut => ({ center_m: { x: 0.5, y: -galleon().offset_m.y - 0.12, z: 0.2 }, halfExtents_m: { x: 0.2, y: 0.08, z: 0.08 }, orientation: identity });
const body = (position_m: Vec3, orientation: Quaternion, cuts: SolidBoxCut[]): RigidBodyDescription => ({
  id: "galleon", name: "Galleon", shape: "sampled-volume", sampledVolume: SPEC, motion: "dynamic", dimensions_m: { x: 1, y: 1, z: 1 },
  density_kg_m3: 261, position_m, orientation, linearVelocity_m_s: { x: 0, y: 0, z: 0 }, angularVelocity_rad_s: { x: 0, y: 0, z: 0 },
  restitution: 0, friction: 0.3, cuts,
});
const rotate = (q: Quaternion, v: Vec3): Vec3 => {
  const tx = 2 * (q.y * v.z - q.z * v.y), ty = 2 * (q.z * v.x - q.x * v.z), tz = 2 * (q.x * v.y - q.y * v.x);
  return { x: v.x + q.w * tx + q.y * tz - q.z * ty, y: v.y + q.w * ty + q.z * tx - q.x * tz, z: v.z + q.w * tz + q.x * ty - q.y * tx };
};
/** Whether a world ray passes within `pad` of a body-local cut box (rays that do not may not change). */
function rayTouchesCut(b: RigidBodyDescription, cut: SolidBoxCut, origin: Vec3, direction: Vec3, pad: number): boolean {
  const inv = { ...b.orientation, x: -b.orientation.x, y: -b.orientation.y, z: -b.orientation.z };
  const o = rotate(inv, { x: origin.x - b.position_m.x - 0, y: origin.y - b.position_m.y, z: origin.z - b.position_m.z }), d = rotate(inv, direction);
  let t0 = 0, t1 = Infinity;
  for (const a of ["x", "y", "z"] as const) {
    const lo = cut.center_m[a] - cut.halfExtents_m[a] - pad, hi = cut.center_m[a] + cut.halfExtents_m[a] + pad;
    if (Math.abs(d[a]) < 1e-12) { if (o[a] < lo || o[a] > hi) return false; continue; }
    let ta = (lo - o[a]) / d[a], tb = (hi - o[a]) / d[a]; if (ta > tb) [ta, tb] = [tb, ta];
    t0 = Math.max(t0, ta); t1 = Math.min(t1, tb);
  }
  return t0 <= t1;
}

test("sampled raster tables: the header names the geometry's box, bricks and nodes; the slot is the body's atlas w", () => {
  const g = galleon(), slot = sampledBodySlot(SPEC), data = packSampledRasterTables(slot + 1), h = 4 * SAMPLED_RASTER_HEADER_TEXELS * slot;
  const b = g.assetBricks, s = SPEC.scale;
  assert.ok(Math.abs(data[h]! - (b.origin[0] * s - g.offset_m.x)) < 1e-5 && Math.abs(data[h + 3]! - b.cell * s) < 1e-9);
  assert.deepEqual([data[h + 4], data[h + 5], data[h + 6]], [...b.dims]);
  assert.equal(data[h + 11], Math.fround(s), "h2.w carries the scale (the nodes are asset metres)");
  const index = data[h + 8]! - RIGID_BODY_CUT_ATLAS_WIDTH, nodes = data[h + 9]! - RIGID_BODY_CUT_ATLAS_WIDTH;
  const first = b.index.findIndex(v => v >= 0);
  assert.equal(data[4 * index + 2 * first], b.index[first]);
  assert.equal(data[4 * nodes + 729 * b.index[first]! + 100], Math.fround(b.nodes[b.index[first]!]![100]!));
});

/**
 * The moving-rigid raster (svoRigidRasterShader) of one sampled body into a square target (96 pixels by default): `render`
 * draws the body for a camera and returns each pixel's ray distance (0 for none). The caller destroys it.
 */
async function sampledRaster(device: GPUDevice, g: SampledBodyGeometry, size = 96) {
  const width = size, height = size;
  const uniform = device.createBuffer({ size: VIEW_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const bodies = device.createBuffer({ size: 64 * GPU_RIGID_BODY_CAPACITY, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const motion = device.createBuffer({ size: SVO_DRY_RIGID_MOTION_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM });
  const atlas = new RigidCutRenderAtlas(device);
  const textures = (["rgba32uint", "rgba16uint", "rg32uint"] as const).map(format => device.createTexture({ size: [width, height], format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC }));
  const depth = device.createTexture({ size: [width, height], format: "depth32float", usage: GPUTextureUsage.RENDER_ATTACHMENT });
  const read = device.createBuffer({ size: width * height * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const module = device.createShaderModule({ code: svoRigidRasterShader }), layout = device.createBindGroupLayout({ entries: svoRigidRasterInputBindGroupLayoutEntries() });
  const pipeline = await device.createRenderPipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }), vertex: { module, entryPoint: "rigidRasterVertex" },
      fragment: { module, entryPoint: "rigidRasterFragment", targets: [{ format: "rgba32uint" }, { format: "rgba16uint" }, { format: "rg32uint" }] },
      primitive: { topology: "triangle-list", cullMode: "none" }, depthStencil: { format: "depth32float", depthCompare: "greater", depthWriteEnabled: true } });
  const render = async (b: RigidBodyDescription, camera: CameraState): Promise<Float32Array> => {
    const basis = cameraBasis(camera), view = new Float32Array(VIEW_UNIFORM_FLOATS);
    view.set([width, height, 0, 0, basis.position.x, basis.position.y, basis.position.z, cameraTanHalfFov(camera), camera.target_m.x, camera.target_m.y, camera.target_m.z, 1]); view[18] = 1;
    view.set([basis.right.x, basis.right.y, basis.right.z, 0], 104); device.queue.writeBuffer(uniform, 0, view);
    const half = g.renderHalfExtent_m, q = b.orientation;
    device.queue.writeBuffer(bodies, 0, new Float32Array([b.position_m.x, b.position_m.y, b.position_m.z, g.boundingRadius_m, ...half, SAMPLED_VOLUME_RENDER_TAG, q.w, q.x, q.y, q.z, .36, .24, .14, 0]));
    atlas.setBodies([b]);
    // The atlas view is bound per render: a geometry registered after the atlas was made remakes its texture.
    const group = device.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: uniform } }, { binding: 1, resource: { buffer: bodies } }, { binding: 14, resource: { buffer: motion } }, { binding: 15, resource: atlas.view }] });
    const encoder = device.createCommandEncoder(), pass = encoder.beginRenderPass({
        colorAttachments: textures.map(texture => ({ view: texture.createView(), clearValue: [0, 0, 0, 0], loadOp: "clear" as const, storeOp: "store" as const })),
        depthStencilAttachment: { view: depth.createView(), depthClearValue: 0, depthLoadOp: "clear", depthStoreOp: "store" } });
    pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.draw(36, 1); pass.end();
    encoder.copyTextureToBuffer({ texture: textures[2]! }, { buffer: read, bytesPerRow: width * 8 }, [width, height]); device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const values = new Float32Array(read.getMappedRange().slice(0)); read.unmap();
    return Float32Array.from({ length: width * height }, (_, i) => values[2 * i]!);
  };
  const destroy = () => { if (read.mapState === "mapped") read.unmap(); read.destroy(); for (const t of textures) t.destroy(); depth.destroy(); atlas.destroy(); uniform.destroy(); bodies.destroy(); motion.destroy(); };
  return { render, destroy, width, height };
}

test("the galleon rasters the same nearest visible surface as its picking oracle; a cut opens both and leaves every other pixel bit-identical", { skip: !process.env.WEBGPU_NODE_MODULE }, async () => {
  const g = galleon();
  const { withUniformDevice } = await import("../../tests/helpers/uniform-geometric");
  await withUniformDevice("sampled body raster", async device => {
    const { render, destroy, width, height } = await sampledRaster(device, g);
    try {
      // Parity: the whole ship from a raised three-quarter view, yawed a quarter turn (Broadside's pose) and moved.
      const yaw = { w: Math.cos(Math.PI / 4), x: 0, y: Math.sin(Math.PI / 4), z: 0 };
      const posed = body({ x: .3, y: 1.2, z: -.2 }, yaw, []);
      const wide: CameraState = { azimuth_rad: .6, elevation_rad: .3, roll_rad: 0, distance_m: 6, target_m: { x: .3, y: 1.8, z: -.2 }, tanHalfFov: .4 };
      const image = await render(posed, wide);
      let hits = 0, misses = 0, worst = 0, disagree = 0, sum = 0;
      for (let y = 0; y < height; y += 2) for (let x = 0; x < width; x += 2) {
        const ray = viewportRayForPixel(wide, x, y, width, height), actual = image[x + width * y]!;
        const expected = g.raycastWorld(posed.position_m, yaw, ray.origin, ray.direction, 100);
        if (!expected || !(actual > 0)) { if (!!expected !== actual > 0) disagree++; else misses++; continue; }
        hits++; const error = Math.abs(actual - expected.t) / expected.t; worst = Math.max(worst, error); sum += error;
        if (error > 1e-3) disagree++;
      }
      console.log(`sampled raster parity: ${hits} hits, ${misses} misses, ${disagree} disagreeing pixels, worst |dt|/t ${worst.toExponential(2)}, mean ${(sum / Math.max(hits, 1)).toExponential(2)}`);
      // f32 against f64 tracing: a grazing ray can step past a sliver one side of the floor and not the other.
      assert.ok(hits > 300 && misses > 400, `${hits} hits ${misses} misses`);
      assert.ok(disagree <= 0.01 * (hits + misses), `${disagree} of ${hits + misses} pixels disagree`);

      // A local cut: close on the starboard side where the breach is, before and after.
      const cut = breach(), upright = body({ x: 0, y: 0, z: 0 }, identity, []), holed = body({ x: 0, y: 0, z: 0 }, identity, [cut]);
      const azimuth = [0, Math.PI / 2, Math.PI, -Math.PI / 2].reduce((best, a) => cameraPosition({ ...wide, azimuth_rad: a, elevation_rad: .1, distance_m: 1, target_m: { x: 0, y: 0, z: 0 } }).x
        > cameraPosition({ ...wide, azimuth_rad: best, elevation_rad: .1, distance_m: 1, target_m: { x: 0, y: 0, z: 0 } }).x ? a : best, 0);
      const close: CameraState = { azimuth_rad: azimuth + .15, elevation_rad: .1, roll_rad: 0, distance_m: 2.2, target_m: cut.center_m, tanHalfFov: .35 };
      const before = await render(upright, close), after = await render(holed, close);
      let carved = 0, untouched = 0, changedOutside = 0, cutDisagree = 0, cutRays = 0;
      for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
        const i = x + width * y, ray = viewportRayForPixel(close, x, y, width, height);
        const touches = rayTouchesCut(holed, cut, ray.origin, ray.direction, 0.01);
        if (!touches) { if (before[i] !== after[i]) changedOutside++; else if (after[i]! > 0) untouched++; continue; }
        if (before[i] !== after[i]) carved++;
        if ((x + y) % 3) continue;
        cutRays++;
        const expected = g.raycastWorld(holed.position_m, identity, ray.origin, ray.direction, 100, [cut]), actual = after[i]!;
        if (!!expected !== actual > 0 || (expected && Math.abs(actual - expected.t) > 1e-3 * expected.t)) cutDisagree++;
      }
      console.log(`sampled raster cut: ${carved} carved, ${untouched} untouched hits, ${changedOutside} changed outside the cut, ${cutDisagree}/${cutRays} oracle disagreements through the cut`);
      assert.equal(changedOutside, 0, "a cut changes only pixels whose rays enter it");
      assert.ok(carved > 20 && untouched > 1000, `${carved} carved, ${untouched} untouched`);
      assert.ok(cutDisagree <= Math.max(2, 0.02 * cutRays), `${cutDisagree} of ${cutRays} cut rays disagree with the oracle`);
    } finally { destroy(); }
  });
});

const DUCK: SampledBodySpec = { asset: "brook-rubber-duck", scale: 1, shell_m: 0.05 };
test("a small sampled body seen from 12 m rasters its oracle's surface: the empty-brick step survives f32 at camera distance", { skip: !process.env.WEBGPU_NODE_MODULE }, async () => {
  // The duck's cell is 1.4 mm, so a thousandth-cell step past a brick face (1.4e-7 m) is below one f32 ulp of t at
  // 12 m: before the step was floored at two ulps of t, most rays through its box stalled on a face to the step cap
  // and reported a miss.
  const g = registerSampledBodyGeometry(new SampledBodyGeometry(DUCK,
    decodeMeshVolume(gunzipSync(readFileSync(new URL("../../public/assets/duck-net/brook-rubber-duck.fvx.gz", import.meta.url))), false)));
  const { withUniformDevice } = await import("../../tests/helpers/uniform-geometric");
  await withUniformDevice("sampled body raster far", async device => {
    const { render, destroy, width, height } = await sampledRaster(device, g, 256);
    try {
      const yaw = { w: Math.cos(.4), x: 0, y: Math.sin(.4), z: 0 };
      const duck: RigidBodyDescription = { id: "duck", name: "Duck", shape: "sampled-volume", sampledVolume: DUCK, motion: "dynamic", dimensions_m: { x: .1, y: .1, z: .1 },
        density_kg_m3: 300, position_m: { x: 2.5, y: .4, z: -1.5 }, orientation: yaw, linearVelocity_m_s: { x: 0, y: 0, z: 0 }, angularVelocity_rad_s: { x: 0, y: 0, z: 0 },
        restitution: 0, friction: .3, cuts: [] };
      const far: CameraState = { azimuth_rad: .7, elevation_rad: .5, roll_rad: 0, distance_m: 12, target_m: duck.position_m, tanHalfFov: .02 };
      const image = await render(duck, far);
      let hits = 0, misses = 0, disagree = 0, rasterOnly = 0, oracleOnly = 0, depth = 0, worst = 0;
      for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
        const ray = viewportRayForPixel(far, x, y, width, height), actual = image[x + width * y]!;
        const expected = g.raycastWorld(duck.position_m, yaw, ray.origin, ray.direction, 100);
        if (!!expected !== actual > 0) { disagree++; if (expected) oracleOnly++; else rasterOnly++; continue; }
        if (!expected) { misses++; continue; }
        hits++; const e = Math.abs(actual - expected.t) / expected.t; worst = Math.max(worst, e); if (e > 1e-5) { disagree++; depth++; }
      }
      assert.ok(hits > 800 && misses > 1500, `${hits} hits ${misses} misses`);
      // Before the floor, a fifth of the duck's pixels stalled to a miss (218 of 1103); now none do.
      assert.ok(disagree <= 0.01 * hits, `${disagree} pixels disagree with the oracle against ${hits} hits (${oracleOnly} oracle-only, ${rasterOnly} raster-only, ${depth} depth; worst ${worst.toExponential(2)})`);
    } finally { destroy(); }
  });
});
