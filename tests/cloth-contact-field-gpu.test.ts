/**
 * The cloth's contact field on the GPU (GPU; skips without WEBGPU_NODE_MODULE):
 * - extField (contact-field-wgsl.ts), read back over the duck's and the pole's packed fields, matches its Float64 twin
 *   sampleClothContactField (value and raw gradient) in the band, at points on cell faces, and past it (the bound);
 * - in the solver's state buffer the fields are uploaded once at create, sized then and never grown: after steps with
 *   three fresh cuts the region is bit-identical to the CPU pack (a cut uploads its cut records only).
 */
import assert from 'node:assert/strict';
import test from 'node:test';
import { withUniformDevice } from './helpers/uniform-geometric';
import { clothContactFieldWGSL } from '../lib/cloth/contact-field-wgsl';
import { clothContactField, packClothContactFields, sampleClothContactField, type ClothContactField } from '../lib/cloth/contact-field';
import { loadDuckNetModels } from '../lib/games/duck-net/verification/models';
import { RUBBER_DUCK } from '../lib/games/duck-net/duck';
import { NET_POLE } from '../lib/games/duck-net/net';
import { sampledBodyGeometry, sampledBodySlot, type SampledBodySpec } from '../lib/core/sampled-body';
import { clothGridData } from '../lib/cloth/grid';
import { prepareClothTopology } from '../lib/cloth/topology';
import { buildClothSolverModel } from '../lib/cloth/oracle';
import { ClothGPUSolver, type ClothExternalFrame } from '../lib/cloth/gpu-solver';
import { CLOTH_EXT_CUT_RECORDS } from '../lib/cloth/external-wgsl';
import { CLOTH_NEWTON_SCENE_DEFAULTS } from '../lib/cloth/newton-defaults';
import { clothSampledShape } from '../lib/cloth/coupling';
import { registerSampledBoxFixture } from '../lib/cloth/sampled-box-fixture';
import type { ClothMaterial } from '../lib/cloth/types';
import type { SolidBoxCut } from '../lib/core/solid-cuts';
import type { Vec3 } from '../lib/core/model';

const gpu = !!process.env.WEBGPU_NODE_MODULE;

function rng(seed: number) {
  return () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

async function readBuffer(device: GPUDevice, buffer: GPUBuffer, offset: number, bytes: number): Promise<ArrayBuffer> {
  const read = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const e = device.createCommandEncoder(); e.copyBufferToBuffer(buffer, offset, read, 0, bytes); device.queue.submit([e.finish()]);
  await read.mapAsync(GPUMapMode.READ); const out = read.getMappedRange().slice(0); read.unmap(); read.destroy();
  return out;
}

test('extField on the GPU matches its Float64 twin on the duck and the pole: in the band, on cell faces, and past it', { skip: !gpu }, async t => {
  loadDuckNetModels();
  const specs: [string, SampledBodySpec][] = [['duck', RUBBER_DUCK], ['pole', NET_POLE]];
  const slots = specs.map(([, s]) => sampledBodySlot(s)), { data } = packClothContactFields(slots, 0.002);
  // Points per body: in the band (d in [-3, 5] mm), half moved onto a cell face, and some anywhere in the padded box.
  const pts: { slot: number; p: Vec3; f: ClothContactField }[] = [];
  for (const [i, [, spec]] of specs.entries()) {
    const g = sampledBodyGeometry(spec), f = clothContactField(g), b = g.bounds, r = rng(3 + i), pad = 2 * f.cover_m;
    let band = 0;
    while (band < 3000) {
      const p = { x: b.min.x - pad + r() * (b.max.x - b.min.x + 2 * pad), y: b.min.y - pad + r() * (b.max.y - b.min.y + 2 * pad), z: b.min.z - pad + r() * (b.max.z - b.min.z + 2 * pad) };
      const s = sampleClothContactField(f, p);
      if (s.bound || s.d < -0.003 || s.d > 0.005) { if (pts.length % 7 === 0) pts.push({ slot: slots[i]!, p, f }); continue; }
      if (band % 2 === 0) { const a = band % 3, k = ['x', 'y', 'z'][a] as 'x' | 'y' | 'z'; p[k] = f.origin_m[a]! + Math.round((p[k] - f.origin_m[a]!) / f.cell_m) * f.cell_m; }
      pts.push({ slot: slots[i]!, p, f }); band++;
    }
  }
  await withUniformDevice('cloth contact field', async device => {
    const code = /* wgsl */`
@group(0) @binding(0) var<storage, read> state: array<vec4f>;
@group(0) @binding(1) var<storage, read> points: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> out: array<vec4f>;
fn fieldBase() -> u32 { return 0u; }
${clothContactFieldWGSL('fieldBase')}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= arrayLength(&points)) { return; }
  let q = points[id.x]; out[id.x] = extField(u32(q.w), q.xyz);
}`;
    const module = device.createShaderModule({ code }), info = await module.getCompilationInfo();
    assert.deepEqual(info.messages.filter(m => m.type === 'error').map(m => `${m.lineNum}:${m.message}`), []);
    const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const state = device.createBuffer({ size: data.byteLength, usage }), points = device.createBuffer({ size: 16 * pts.length, usage }), out = device.createBuffer({ size: 16 * pts.length, usage });
    device.queue.writeBuffer(state, 0, data);
    device.queue.writeBuffer(points, 0, new Float32Array(pts.flatMap(({ slot, p }) => [p.x, p.y, p.z, slot])));
    const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [state, points, out].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const e = device.createCommandEncoder(), pass = e.beginComputePass();
    pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.dispatchWorkgroups(Math.ceil(pts.length / 64)); pass.end();
    device.queue.submit([e.finish()]);
    const got = new Float32Array(await readBuffer(device, out, 0, 16 * pts.length));
    let dErr = 0, gErr = 0, bound = 0, inBand = 0;
    pts.forEach(({ p, f }, i) => {
      // The twin at the point the GPU read (its f32 coordinates).
      const q = { x: Math.fround(p.x), y: Math.fround(p.y), z: Math.fround(p.z) }, s = sampleClothContactField(f, q);
      if (s.bound) { bound++; assert.equal(got[4 * i + 3], Math.fround(s.d), `bound at ${JSON.stringify(q)}`); assert.deepEqual([...got.subarray(4 * i, 4 * i + 3)], [0, 0, 0]); return; }
      inBand++;
      dErr = Math.max(dErr, Math.abs(got[4 * i + 3]! - s.d) / f.cell_m);
      gErr = Math.max(gErr, Math.hypot(got[4 * i]! - s.gradient[0], got[4 * i + 1]! - s.gradient[1], got[4 * i + 2]! - s.gradient[2]));
    });
    t.diagnostic(`${inBand} band points: max |d_gpu - d| ${dErr.toExponential(2)} cells, max |grad_gpu - grad| ${gErr.toExponential(2)}; ${bound} bound points exact`);
    assert.ok(inBand > 5000 && bound > 100, `${inBand} ${bound}`);
    assert.ok(dErr < 1e-4, `value: ${dErr} cells`);
    assert.ok(gErr < 1e-3, `gradient: ${gErr}`);
    state.destroy(); points.destroy(); out.destroy();
  });
});

test('the solver uploads the contact fields once, sized at create: steps with three fresh cuts leave them bit-identical', { skip: !gpu }, async t => {
  const half: [number, number, number] = [0.25, 0.05, 0.25], { spec } = registerSampledBoxFixture('cloth-field-upload-box', half, 0.01, 0.04, 0.02);
  const shape = clothSampledShape(spec), slot = sampledBodySlot(spec), net: ClothMaterial = { id: 'net', arealDensity_kg_m2: 0.2, stretchWarp_N_m: 400, stretchWeft_N_m: 400,
    shear_N_m: 40, poisson: 0.3, compressionRatio: 0.05, bending_N_m: 2e-5, damping_s: 0.002, thickness_m: 5e-4, strainLimit: 0.05 };
  const n = 10, data = clothGridData({ columns: n, rows: n, width_m: 0.3, height_m: 0.3, origin_m: [-0.15, 0.06, -0.15] });
  const model = buildClothSolverModel(prepareClothTopology(data, [net]), [net], []);
  await withUniformDevice('cloth contact field upload', async device => {
    const solver = await ClothGPUSolver.create(device, model, { dt_s: 1 / 60, gravity_m_s2: [0, -9.81, 0], integrator: 'bdf2', newton: { ...CLOTH_NEWTON_SCENE_DEFAULTS, iterations: 8 },
      origin_m: [0, 0, 0], external: { kc_N_m: 2000, radius_m: 2e-3, sampledSlots: [slot] } });
    try {
      // The fields follow the cut records directly: no copy of the fluid's collision grids rides in the cloth's state.
      const fields = packClothContactFields([slot], 2e-3).data;
      const offset = 16 * (solver.tables.stateRecords + CLOTH_EXT_CUT_RECORDS), size = solver.state.size;
      assert.ok(offset + fields.byteLength <= size && size - (offset + fields.byteLength) < 256, `the fields end the state buffer (256-byte aligned), with no fluid-grid tail (${size - offset - fields.byteLength} bytes past them)`);
      const uploaded = await readBuffer(device, solver.state, offset, fields.byteLength);
      assert.equal(Buffer.compare(Buffer.from(uploaded), Buffer.from(fields.buffer)), 0, 'the uploaded fields are the CPU pack');
      solver.setExternalVertices(Array.from({ length: n * n }, () => undefined));
      const at = (x: number, z: number): SolidBoxCut => ({ center_m: { x, y: half[1], z }, halfExtents_m: { x: 0.04, y: 0.02, z: 0.04 }, orientation: { x: 0, y: 0, z: 0, w: 1 } });
      const frame = (cuts: SolidBoxCut[]): ClothExternalFrame => ({ shape, contact: true, ...(cuts.length ? { cuts } : {}),
        start: { position_m: [0, 0, 0], orientation: [0, 0, 0, 1] }, end: { position_m: [0, 0, 0], orientation: [0, 0, 0, 1] } });
      for (let s = 0; s < 20; s++) {
        // Three cuts land at once mid-run (step 10), as three guns' shots in one tick.
        solver.setExternalFrames([frame(s < 10 ? [] : [at(-0.1, 0), at(0, 0), at(0.1, 0.05)])]);
        const e = device.createCommandEncoder(); solver.encodeSteps(e, 1); device.queue.submit([e.finish()]);
      }
      await device.queue.onSubmittedWorkDone();
      assert.equal(solver.state.size, size, 'the state buffer never grew');
      const after = await readBuffer(device, solver.state, offset, fields.byteLength);
      assert.equal(Buffer.compare(Buffer.from(after), Buffer.from(fields.buffer)), 0, 'the fields are bit-identical after the cuts');
      t.diagnostic(`fields ${(fields.byteLength / 1e3).toFixed(1)} kB at byte ${offset} of a ${size}-byte state buffer; three cuts upload ${3 * 48} bytes of cut records`);
    } finally { solver.destroy(); }
  });
});
