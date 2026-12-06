import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { decodeMeshVolume } from "../lib/core/imported-assets/mesh-volume";
import { MESH_VOLUME_BLOCK_MINIMA, packMeshAsset, registerMeshAsset } from "../lib/core/imported-assets/asset-library";
import { meshVolumeWGSL } from "../lib/core/imported-assets/mesh-volume.wgsl";
import { withUniformDevice } from "./helpers/uniform-geometric";

const asset = "teak-lounger";
registerMeshAsset(asset, decodeMeshVolume(gunzipSync(readFileSync(new URL("../public/assets/pool-party/teak-lounger.fvx.gz", import.meta.url)))));

test("a packed volume flags its block minima and stores each stored block's smallest sample", () => {
  const words = packMeshAsset(asset), floats = new Float32Array(words.buffer);
  assert.equal((words[11]! & MESH_VOLUME_BLOCK_MINIMA) >>> 0, MESH_VOLUME_BLOCK_MINIMA);
  assert.equal(words[11]! & 0xffff, 16, "the directory still starts at word 16");
  const [bx, by, bz] = [words[8]!, words[9]!, words[10]!];
  let stored = 0, absent = 0;
  for (let i = 0; i < bx * by * bz; i++) {
    const relative = words[16 + 2 * i]!;
    if (relative === 0) { absent++; assert.ok(floats[17 + 2 * i]! >= floats[7]!, "an absent block keeps its clearance"); continue; }
    stored++;
    let minimum = Infinity;
    for (let n = 0; n < 729; n++) minimum = Math.min(minimum, floats[relative + 2 * n]!);
    assert.equal(floats[17 + 2 * i], minimum, `block ${i}`);
  }
  assert.ok(stored > 0 && absent > 0, "the fixture has stored and absent blocks");
});

test("no sampled point of a box lies below the box's lower bound, and a bound away from the surface is useful",
  { skip: !process.env.WEBGPU_NODE_MODULE }, async () => {
  await withUniformDevice("mesh volume lower bound", async device => {
    const image = packMeshAsset(asset), unflagged = image.slice(); unflagged[11] = 16;
    const words = new Uint32Array(image.length * 2); words.set(image, 0); words.set(unflagged, image.length);
    const floats = new Float32Array(image.buffer);
    const origin = [floats[0]!, floats[1]!, floats[2]!], h = floats[3]!, dims = [image[4]!, image[5]!, image[6]!];
    const extent = dims.map(d => d * h);
    let seed = 7;
    const random = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 2 ** 32; };
    // Boxes from a fraction of a cell to a few blocks, inside, straddling and outside the volume.
    const boxes: number[][] = [];
    for (let n = 0; n < 384; n++) {
      const size = h * (0.1 + 20 * random() ** 2);
      const lo = [0, 1, 2].map(a => origin[a]! - 0.2 * extent[a]! + 1.4 * extent[a]! * random());
      boxes.push([...lo, ...lo.map(v => v + size)]);
    }
    const SAMPLES = 125, count = boxes.length * SAMPLES;
    const queries = new Float32Array(count * 4), regions = new Float32Array(boxes.length * 8);
    boxes.forEach((b, i) => regions.set([b[0]!, b[1]!, b[2]!, 0, b[3]!, b[4]!, b[5]!, 0], i * 8));
    for (let i = 0; i < boxes.length; i++) for (let s = 0; s < SAMPLES; s++) {
      const b = boxes[i]!;
      // A 3^3 lattice over the box (its corners and faces), then random interior points.
      const t = s < 27 ? [s % 3, Math.floor(s / 3) % 3, Math.floor(s / 9)].map(v => v / 2) : [random(), random(), random()];
      queries.set([0, 1, 2].map(a => b[a]! + t[a]! * (b[a + 3]! - b[a]!)).concat(i), (i * SAMPLES + s) * 4);
    }
    const buffer = (data: ArrayBufferView, usage: number) => {
      const b = device.createBuffer({ size: data.byteLength, usage: usage | GPUBufferUsage.COPY_DST }); device.queue.writeBuffer(b, 0, data as BufferSource); return b; };
    const data = buffer(words, GPUBufferUsage.STORAGE), points = buffer(queries, GPUBufferUsage.STORAGE), boxBuffer = buffer(regions, GPUBufferUsage.STORAGE);
    const output = device.createBuffer({ size: count * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const read = device.createBuffer({ size: output.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    try {
      const module = device.createShaderModule({ code: `
@group(0) @binding(0) var<storage,read> data:array<u32>;
@group(0) @binding(1) var<storage,read> points:array<vec4f>;
@group(0) @binding(2) var<storage,read> boxes:array<vec4f>;
@group(0) @binding(3) var<storage,read_write> output:array<vec4f>;
fn loadWord(at:u32)->u32{return data[at];}
${meshVolumeWGSL("sampleVolume", "loadWord")}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
  if(id.x>=arrayLength(&points)){return;}
  let p=points[id.x];let box=u32(p.w);let lo=boxes[2u*box].xyz;let hi=boxes[2u*box+1u].xyz;
  output[id.x]=vec4f(sampleVolumeDistance(0u,p.xyz),sampleVolumeLower(0u,lo,hi),sampleVolumeLower(${image.length}u,lo,hi),0.);
}` });
      const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint: "main" } });
      const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [data, points, boxBuffer, output].map((b, binding) => ({ binding, resource: { buffer: b } })) });
      const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
      pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.dispatchWorkgroups(Math.ceil(count / 64)); pass.end();
      encoder.copyBufferToBuffer(output, 0, read, 0, output.size); device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const values = new Float32Array(read.getMappedRange().slice(0));
      let bounded = 0, clear = 0, outside = 0;
      for (let i = 0; i < boxes.length; i++) {
        const lower = values[i * SAMPLES * 4 + 1]!;
        if (lower > -1e19) bounded++;
        let nearest = Infinity;
        for (let s = 0; s < SAMPLES; s++) {
          const at = (i * SAMPLES + s) * 4, d = values[at]!;
          assert.equal(values[at + 1], lower, "one bound a box");
          assert.ok(d >= lower, `box ${i} sample ${s}: ${d} below its bound ${lower}`);
          assert.equal(values[at + 2], Math.fround(-1e20), "an image without the flag has no bound");
          nearest = Math.min(nearest, d);
        }
        // Useful: a box whose samples all stand well clear has a bound well clear too.
        if (nearest > 4 * h && lower > 0.5 * floats[7]!) clear++;
        if (boxes[i]!.some((v, a) => a < 3 ? v > origin[a]! + extent[a]! : v < origin[a - 3]!)) outside++;
      }
      assert.ok(bounded > 0.8 * boxes.length, `most boxes are bounded (${bounded} of ${boxes.length})`);
      assert.ok(clear > 0.2 * boxes.length, `bounds clear of the surface are positive (${clear} of ${boxes.length})`);
      assert.ok(outside > 0, "some boxes lie wholly outside the volume");
    } finally { if (read.mapState === "mapped") read.unmap(); for (const b of [read, output, data, points, boxBuffer]) b.destroy(); }
  });
});
