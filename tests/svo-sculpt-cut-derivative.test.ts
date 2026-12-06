import assert from "node:assert/strict";
import test from "node:test";
import { packSvoSculptCuts, svoSculptCutsWGSL } from "../lib/svo/features/scene-publication/svo-sculpt-cuts";
import { SCULPT_ARENA_WORDS } from "../lib/svo/features/scene-publication/svo-sculpt-substrate";
import { WebgpuSculptSubstrate } from "../lib/svo/features/scene-publication/webgpu-sculpt-substrate";
import type { SolidWorldVoxelPatch } from "../lib/core/solid-world";
import { subcellEllipsoidPatch } from "../lib/core/solid-patch/ellipsoid-bounds";
import { withUniformDevice } from "./helpers/uniform-geometric";

const lattice = { origin_m: [0, 0, 0] as const, cellSize_m: [.01, .01, .01] as const };
const box = (x: number): SolidWorldVoxelPatch => ({ operation: "clear", affectsScenery: true,
  minimum: [x, 0, 0], maximumExclusive: [x + 4, 4, 4] });
const cuts: SolidWorldVoxelPatch[] = [box(0), { ...subcellEllipsoidPatch([3.125, -2.125, 0], [8.125, 2.875, 5], "clear"), affectsScenery: true },
  { ...box(9), kind: "cylinder", axis: 1 }];

// Per point: the derivative under test, the six-evaluation central difference
// of svoSculptCutDistance it replaces with the union's value, the baked field's
// one-sided cell slope, and the nearest two records' distances.
const shader = `
@group(0) @binding(0) var<storage,read> arena:array<u32>;
@group(0) @binding(1) var<storage,read> points:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> results:array<vec4f>;
fn load(i:u32)->u32{return arena[i];}
${svoSculptCutsWGSL("load")}
@compute @workgroup_size(64) fn check(@builtin(global_invocation_id) id:vec3u){
  if(id.x>=arrayLength(&points)){return;}
  let p=points[id.x].xyz;let e=max(vec3f(${lattice.cellSize_m.join(",")})*.001,vec3f(1e-6));var difference=vec3f(0.0);
  for(var a=0u;a<3u;a+=1u){var high=p;var low=p;high[a]+=e[a];low[a]-=e[a];
    difference[a]=(svoSculptCutDistance(high)-svoSculptCutDistance(low))/(2.0*e[a]);}
  var first=1e20;var second=1e20;
  for(var i=0u;i<svoSculptCutCount();i+=1u){let d=svoSculptCutRecordDistance(i,p);if(d<first){second=first;first=d;}else if(d<second){second=d;}}
  var oneSided=vec3f(0.0);if(svoSculptBaked()){oneSided=sculptFieldDerivative(p).xyz;}
  results[id.x*4u]=svoSculptCutDerivative(p,e);
  results[id.x*4u+1u]=vec4f(difference,svoSculptCutDistance(p));
  results[id.x*4u+2u]=vec4f(oneSided,0.0);
  results[id.x*4u+3u]=vec4f(first,second,0.0,0.0);
}`;

test("the sculpt cut derivative is svoSculptCutDistance's central difference, baked or not, on and off the lattice knots", { skip: !process.env.WEBGPU_NODE_MODULE }, async () => {
  await withUniformDevice("sculpt cut derivative", async device => {
    let seed = 5;
    const random = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
    const h = lattice.cellSize_m[0];
    const span = (low: number, high: number) => low + (high - low) * random();
    // Interior points; knot points (cell centres, on 1–3 axes, page seams at 8 cells
    // included), where the trilinear slope jumps; and one beyond every page.
    const points = Array.from({ length: 384 }, () => [span(-.03, .15), span(-.04, .07), span(-.03, .08)]);
    for (let i = 0; i < 192; i += 1) {
      const point = [span(-.03, .15), span(-.04, .07), span(-.03, .08)];
      for (let a = 0; a < 3; a += 1) if (a === i % 3 || random() < .35) point[a] = (Math.floor(point[a]! / h) + .5) * h;
      points.push(point);
    }
    points.push([.085, .005, .005], [-.075, .045, .005], [.005, .005, .005], [2, 2, 2]);
    const knot = (i: number) => i >= 384;
    const data = new Float32Array(points.flatMap(p => [...p, 0]));
    const raw = packSvoSculptCuts(cuts, lattice);
    const baked = device.createBuffer({ size: SCULPT_ARENA_WORDS * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const records = device.createBuffer({ size: raw.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const input = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const output = device.createBuffer({ size: points.length * 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const read = device.createBuffer({ size: output.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    try {
      const field = new WebgpuSculptSubstrate(device); await field.initialize();
      field.publish(baked, 0, raw);
      device.queue.writeBuffer(records, 0, raw); device.queue.writeBuffer(input, 0, data);
      const module = device.createShaderModule({ code: shader });
      assert.deepEqual((await module.getCompilationInfo()).messages.filter(m => m.type === "error").map(m => m.message), []);
      const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint: "check" } });
      const query = async (arena: GPUBuffer) => {
        const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
          entries: [arena, input, output].map((buffer, binding) => ({ binding, resource: { buffer } })) });
        const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
        pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.dispatchWorkgroups(Math.ceil(points.length / 64)); pass.end();
        encoder.copyBufferToBuffer(output, 0, read, 0, read.size); device.queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ); const result = new Float32Array(read.getMappedRange()).slice(); read.unmap(); return result;
      };

      // Baked: one page lookup reproduces the six evaluations, blending both
      // cells' slopes where a probe crosses a knot plane.
      const fieldResults = await query(baked);
      let jumps = 0, inside = 0;
      points.forEach((_, i) => {
        const [gx, gy, gz, value, dx, dy, dz, distance, sx, sy, sz] = fieldResults.subarray(i * 16, i * 16 + 11);
        assert.ok(Math.abs(value! - distance!) <= 1e-7, `baked point ${i}: the value is svoSculptCutDistance's`);
        [gx, gy, gz].forEach((g, a) => assert.ok(Math.abs(g! - [dx, dy, dz][a]!) <= 2e-3,
          `baked point ${i} axis ${a}: ${g} against its central difference ${[dx, dy, dz][a]}`));
        if (distance! < 1.5 * h - 1e-6) inside += 1;
        if (knot(i) && [sx, sy, sz].some((s, a) => Math.abs(s! - [dx, dy, dz][a]!) > .05)) jumps += 1;
      });
      assert.ok(inside > 150, `${inside} baked points lie inside the band`);
      assert.ok(jumps > 20, `${jumps} knot points, where one cell's slope is not the difference, were compared`);

      // Records: the nearest record's difference, which is the union's wherever
      // no other record comes within the probes' reach.
      const analytic = await query(records);
      let compared = 0;
      points.forEach((_, i) => {
        const [gx, gy, gz, value, dx, dy, dz, distance] = analytic.subarray(i * 16, i * 16 + 8);
        const [first, second] = analytic.subarray(i * 16 + 12, i * 16 + 14);
        assert.equal(value, distance, `record point ${i}: the value is svoSculptCutDistance's`);
        assert.equal(value, first, `record point ${i}: the value is the nearest record's`);
        if (second! - first! < 1e-4) return;
        compared += 1;
        [gx, gy, gz].forEach((g, a) => assert.ok(Math.abs(g! - [dx, dy, dz][a]!) <= 2e-3,
          `record point ${i} axis ${a}: ${g} against its central difference ${[dx, dy, dz][a]}`));
      });
      assert.ok(compared > 500, `${compared} record points had one nearest record`);
    } finally { baked.destroy(); records.destroy(); input.destroy(); output.destroy(); read.destroy(); }
  });
});
