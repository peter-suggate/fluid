/**
 * A box with body-local cuts (a hull minus its hold and its breaches) as a visible surface: the CPU picking oracle
 * (intersectCutBox) and the moving-rigid raster (cutBoxSurfaceHit) find the same nearest visible surface, an uncut box
 * keeps its closed form, and a cut changes only the pixels its box covers (untouched fidelity).
 */
import test from "node:test";
import assert from "node:assert/strict";
import type { CameraState, RigidBodyDescription, Vec3 } from "../../../core/model";
import { cameraBasis } from "../../../core/math";
import { viewportRayForPixel, VIEW_UNIFORM_BYTES, VIEW_UNIFORM_FLOATS } from "../../../core/webgpu-camera";
import { sceneShape } from "../../../core/scene-shape";
import { RigidCutRenderAtlas } from "../../../core/rigid-cut-render";
import { intersectCutBox } from "../../../core/rounded-plate-ray";
import { svoRigidRasterShader, svoRigidRasterInputBindGroupLayoutEntries } from "../../../svo/features/primary-visibility/webgpu-svo-rigid-raster";
import { SVO_DRY_RIGID_MOTION_UNIFORM_BYTES } from "../../../svo/pipeline/webgpu-svo-dry-scene";
import { GPU_RIGID_BODY_CAPACITY } from "../../../core/rigid-capacity";
import { PROBE_HULL } from "./hull-probe-scene";

const hull = (cuts: RigidBodyDescription["cuts"], position_m: Vec3 = { x: 0, y: 0, z: 0 }): RigidBodyDescription => ({
  id: "hull", name: "Hull", shape: "box", motion: "dynamic", dimensions_m: { ...PROBE_HULL.size_m }, density_kg_m3: 1300,
  position_m, orientation: { x: 0, y: Math.sin(.31), z: 0, w: Math.cos(.31) }, linearVelocity_m_s: { x: 0, y: 0, z: 0 },
  angularVelocity_rad_s: { x: 0, y: 0, z: 0 }, restitution: 0, friction: .3, cuts,
});

test("cut box picking: outside the cuts the box's own faces, through a breach the hold's far wall", () => {
  const ray = (origin: Vec3, direction: Vec3) => ({ origin, direction });
  const plain = { ...hull([]), orientation: { x: 0, y: 0, z: 0, w: 1 } };
  const holed = { ...plain, cuts: [PROBE_HULL.hold, PROBE_HULL.hole] };
  // Down onto the deck: both hit the deck at y = 0.25, normal up.
  for (const body of [plain, holed]) {
    const hit = intersectCutBox(body, ray({ x: .3, y: 2, z: 0 }, { x: 0, y: -1, z: 0 }))!;
    assert.ok(Math.abs(hit.t_m - 1.75) < 1e-9 && hit.normal.y > .999);
  }
  // Along -z through the breach (x 0, y -0.1): past the hold to the inner face of the -z wall at z = -0.3.
  const through = intersectCutBox(holed, ray({ x: 0, y: -.1, z: 2 }, { x: 0, y: 0, z: -1 }))!;
  assert.ok(Math.abs(through.position_m.z + .3) < 1e-9 && through.normal.z > .999, JSON.stringify(through));
  // The same ray beside the breach meets the intact +z face.
  const beside = intersectCutBox(holed, ray({ x: .4, y: -.1, z: 2 }, { x: 0, y: 0, z: -1 }))!;
  assert.ok(Math.abs(beside.position_m.z - .4) < 1e-9 && beside.normal.z > .999);
  // From inside the hold, up: the deck's underside, normal down.
  const inside = intersectCutBox(holed, ray({ x: 0, y: 0, z: 0 }, { x: 0, y: 1, z: 0 }))!;
  assert.ok(Math.abs(inside.position_m.y - .2) < 1e-9 && inside.normal.y < -.999);
});

test("a box with local cuts rasters the same nearest visible surface as the picking oracle; uncut it keeps its closed form", { skip: !process.env.WEBGPU_NODE_MODULE }, async () => {
  const { withUniformDevice } = await import("../../../../tests/helpers/uniform-geometric");
  await withUniformDevice("cut box render", async device => {
    const width = 64, height = 64, uniform = device.createBuffer({ size: VIEW_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }), bodies = device.createBuffer({ size: 64 * GPU_RIGID_BODY_CAPACITY, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }), motion = device.createBuffer({ size: SVO_DRY_RIGID_MOTION_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM });
    const atlas = new RigidCutRenderAtlas(device), textures = (["rgba32uint", "rgba16uint", "rg32uint"] as const).map(format => device.createTexture({ size: [width, height], format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC })), depth = device.createTexture({ size: [width, height], format: "depth32float", usage: GPUTextureUsage.RENDER_ATTACHMENT }), read = device.createBuffer({ size: width * height * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    try {
      const module = device.createShaderModule({ code: svoRigidRasterShader }), layout = device.createBindGroupLayout({ entries: svoRigidRasterInputBindGroupLayoutEntries() });
      const pipeline = await device.createRenderPipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }), vertex: { module, entryPoint: "rigidRasterVertex" }, fragment: { module, entryPoint: "rigidRasterFragment", targets: [{ format: "rgba32uint" }, { format: "rgba16uint" }, { format: "rg32uint" }] }, primitive: { topology: "triangle-list", cullMode: "none" }, depthStencil: { format: "depth32float", depthCompare: "greater", depthWriteEnabled: true } });
      const group = device.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: uniform } }, { binding: 1, resource: { buffer: bodies } }, { binding: 14, resource: { buffer: motion } }, { binding: 15, resource: atlas.view }] });
      // The breach faces the camera's side (+z turned by the body's yaw); a second, rotated cut notches the deck edge.
      const notch = { center_m: { x: .6, y: .25, z: .2 }, halfExtents_m: { x: .15, y: .08, z: .3 }, orientation: { x: 0, y: Math.sin(.2), z: 0, w: Math.cos(.2) } };
      for (const cut of [false, true]) for (const moved of [false, true]) {
        const body = hull(cut ? [PROBE_HULL.hold, PROBE_HULL.hole, notch] : [], { x: moved ? .2 : 0, y: moved ? .1 : 0, z: 0 });
        const camera: CameraState = { azimuth_rad: .5, elevation_rad: .35, roll_rad: .1, distance_m: 3.2, target_m: body.position_m, tanHalfFov: .4 }, basis = cameraBasis(camera), view = new Float32Array(VIEW_UNIFORM_FLOATS);
        view.set([width, height, 0, 0, basis.position.x, basis.position.y, basis.position.z, .4, body.position_m.x, body.position_m.y, body.position_m.z, 1]); view[18] = 1; view.set([basis.right.x, basis.right.y, basis.right.z, 0], 104); device.queue.writeBuffer(uniform, 0, view);
        const shape = sceneShape(body.shape), half = shape.renderHalfExtent_m(body.dimensions_m), q = body.orientation;
        device.queue.writeBuffer(bodies, 0, new Float32Array([body.position_m.x, body.position_m.y, body.position_m.z, shape.boundingRadius_m(body.dimensions_m), ...half, 1, q.w, q.x, q.y, q.z, .24, .26, .29, 0])); atlas.setBodies([body]);
        const encoder = device.createCommandEncoder(), pass = encoder.beginRenderPass({ colorAttachments: textures.map(texture => ({ view: texture.createView(), clearValue: [0, 0, 0, 0], loadOp: "clear" as const, storeOp: "store" as const })), depthStencilAttachment: { view: depth.createView(), depthClearValue: 0, depthLoadOp: "clear", depthStoreOp: "store" } });
        pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.draw(36, 1); pass.end();
        encoder.copyTextureToBuffer({ texture: textures[2]! }, { buffer: read, bytesPerRow: width * 8 }, [width, height]); device.queue.submit([encoder.finish()]); await read.mapAsync(GPUMapMode.READ);
        const values = new Float32Array(read.getMappedRange()); let hits = 0, misses = 0, carved = 0, untouched = 0;
        for (let y = 4; y < 60; y += 2) for (let x = 4; x < 60; x += 2) {
          const ray = viewportRayForPixel(camera, x, y, width, height), expected = intersectCutBox(body, ray, 10), uncut = intersectCutBox({ ...body, cuts: [] }, ray, 10), actual = values[2 * (x + width * y)]!;
          if (expected?.t_m !== uncut?.t_m) carved++; else if (expected) untouched++;
          if (expected) { hits++; assert.ok(Math.abs(actual - expected.t_m) < 2e-5 * expected.t_m, `${cut}/${moved} pixel ${x},${y}: ${actual} vs ${expected.t_m}`); }
          else { misses++; assert.equal(actual, 0, `hidden surface at ${x},${y}`); }
        }
        assert.ok(hits > 50 && misses > 50, `${hits} hits ${misses} misses`);
        assert.ok(cut ? carved > 10 && untouched > 50 : carved === 0, `${carved} carved, ${untouched} untouched pixels`);
        read.unmap();
      }
    } finally { if (read.mapState === "mapped") read.unmap(); read.destroy(); for (const t of textures) t.destroy(); depth.destroy(); atlas.destroy(); uniform.destroy(); bodies.destroy(); motion.destroy(); }
  });
});
