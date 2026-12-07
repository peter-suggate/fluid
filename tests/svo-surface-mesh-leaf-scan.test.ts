import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { SVO_SURFACE_MESH_STATE, svoSurfaceMeshWGSL } from "../lib/svo/features/primary-visibility/svo-surface-mesh";
import { withUniformDevice } from "./helpers/uniform-geometric";

// The detail selection is the mesh builder's leaf scan. It ran over the range
// table's whole capacity, which a live world reserves for every brick a player
// could ever add (868,714 slots on Canal Digger, of which a few thousand are
// published), on every presentation that was not reused. Prepare now sizes it:
// the whole table on a whole build, which clears every slot, and otherwise the
// most leaves the tree has published since, past which every table is clear.

const W = SVO_SURFACE_MESH_STATE;

test("the leaf scan dispatch and high-water words sit in spare state words", () => {
  assert.ok(W.extractDispatch + 3 <= W.selectDispatch);
  assert.ok(W.selectDispatch + 3 <= W.leafScanHighWater);
  assert.ok(W.leafScanHighWater < W.cullDispatch);
  assert.ok(W.cullDispatch < W.wordCount);
});

test("prepare plans the leaf scan and the selection is dispatched from that plan", () => {
  const source = svoSurfaceMeshWGSL(3, 128, true, true, false);
  const prepare = source.split("fn surfaceMeshPrepare(")[1]!.split("fn surfaceMeshIngest(")[0]!;
  // An unusable publication keeps the whole-table scan.
  const invalid = prepare.slice(0, prepare.indexOf("let p=(uniforms.cameraPosition"));
  assert.match(invalid, /meshSelectDispatch\(meshLeafCapacity\(\)\);\s*return;/);
  // A usable one plans after the presentation's flags settle, before the idle return.
  const flags = prepare.indexOf(`atomicStore(&meshState[${W.flags}],flags);`);
  const plan = prepare.indexOf("meshPlanLeafScan(");
  assert.ok(flags >= 0 && plan > flags && plan < prepare.indexOf("if(!building){return;}"));
  const host = readFileSync(new URL("../lib/svo/pipeline/webgpu-svo-dry-scene.ts", import.meta.url), "utf8");
  assert.match(host, /pipeline === pipelines\.select \? SVO_SURFACE_MESH_STATE\.selectDispatch/);
  assert.match(host, /"Voxel mesh detail selection", pipelines\.select\);/);
});

test("GPU leaf scan plan: whole table on a whole build, else the published high-water mark", { skip: !process.env.WEBGPU_NODE_MODULE }, async () => {
  const source = svoSurfaceMeshWGSL(3, 128, true, true, false);
  const helpers = `fn meshSelectDispatch(${source.split("fn meshSelectDispatch(")[1]!.split("@compute")[0]!}`;
  // markAll, published leaves, table capacity: one presentation each, in order.
  const steps: [boolean, number, number][] = [
    [true, 1000, 200_000], // whole build: every slot, and the mark starts at what is published
    [false, 1200, 200_000], // growth raises the mark
    [false, 900, 200_000], // a shrink keeps it: the freed slots' tables still need their scan
    [false, 0, 200_000],
    [false, 300_000, 200_000], // never past the table
    [true, 50, 200_000], // the next whole build clears the table and restarts the mark
    [false, 10, 200_000],
    [true, 7, 10_000_000], // past 65,535 workgroups the scan folds into y
  ];
  const expected = (groups: number) => [Math.min(groups, 65535), Math.max(1, Math.ceil(groups / 65535)), 1];
  const want = [
    [...expected(Math.ceil(200_000 / 64)), 1000],
    [...expected(Math.ceil(1200 / 64)), 1200],
    [...expected(Math.ceil(1200 / 64)), 1200],
    [...expected(Math.ceil(1200 / 64)), 1200],
    [...expected(Math.ceil(200_000 / 64)), 200_000],
    [...expected(Math.ceil(200_000 / 64)), 50],
    [...expected(1), 50],
    [...expected(Math.ceil(10_000_000 / 64)), 7],
  ];
  await withUniformDevice("mesh leaf scan plan", async device => {
    const module = device.createShaderModule({ code: /* wgsl */ `
@group(0) @binding(0) var<storage,read_write> meshState:array<atomic<u32>,${W.wordCount}>;
@group(0) @binding(1) var<storage,read_write> io:array<u32>;
var<private> capacity:u32;
fn meshLeafCapacity()->u32{return capacity;}
${helpers}
@compute @workgroup_size(1) fn plan(){
  for(var i=0u;i<${steps.length}u;i+=1u){
    capacity=io[3u*i+2u];
    meshPlanLeafScan(io[3u*i]!=0u,io[3u*i+1u]);
    let out=${3 * steps.length}u+4u*i;
    io[out]=atomicLoad(&meshState[${W.selectDispatch}]);io[out+1u]=atomicLoad(&meshState[${W.selectDispatch + 1}]);
    io[out+2u]=atomicLoad(&meshState[${W.selectDispatch + 2}]);io[out+3u]=atomicLoad(&meshState[${W.leafScanHighWater}]);
  }
}` });
    assert.deepEqual((await module.getCompilationInfo()).messages.filter(m => m.type === "error"), []);
    const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint: "plan" } });
    const state = device.createBuffer({ size: W.wordCount * 4, usage: GPUBufferUsage.STORAGE });
    const io = device.createBuffer({ size: steps.length * 7 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    const read = device.createBuffer({ size: io.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    try {
      device.queue.writeBuffer(io, 0, new Uint32Array(steps.flatMap(([markAll, published, capacity]) => [Number(markAll), published, capacity])));
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass(); pass.setPipeline(pipeline);
      pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [state, io].map((buffer, binding) => ({ binding, resource: { buffer } })) }));
      pass.dispatchWorkgroups(1); pass.end();
      encoder.copyBufferToBuffer(io, 0, read, 0, io.size);
      device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const words = new Uint32Array(read.getMappedRange()).slice(); read.unmap();
      steps.forEach((step, i) => assert.deepEqual([...words.subarray(3 * steps.length + 4 * i, 3 * steps.length + 4 * i + 4)], want[i], `step ${i} ${JSON.stringify(step)}`));
    } finally { state.destroy(); io.destroy(); read.destroy(); }
  });
});
