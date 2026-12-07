import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { SPARSE_BRICK_GPU_LAYOUT } from "../lib/svo/features/construction/sparse-brick-octree";
import { SVO_SURFACE_MESH_FLAGS, SVO_SURFACE_MESH_STATE, SVO_SURFACE_MESH_STATE_BYTES, svoSurfaceMeshWGSL } from "../lib/svo/features/primary-visibility/svo-surface-mesh";
import { withUniformDevice } from "./helpers/uniform-geometric";

// Detail selection scanned every published leaf slot on each presentation
// that was not reused: 0.9 ms of a Canal Digger edit frame, where the camera
// is still and the tree's topology does not move, so every brick but the
// ones the edit listed keeps the level it had. Publication now runs it over
// those worklist entries while nothing a table scan read has changed: the
// table's extent, the tree's mutation and published generations, the
// topology revision, the detail settings and, while detail is filtered, the
// camera terms of a footprint.

const W = SVO_SURFACE_MESH_STATE;
const F = SVO_SURFACE_MESH_FLAGS;

test("the selection key and worklist range sit in their own state words", () => {
  const words = [W.selectKey, W.selectKey + 12, W.selectKeyed, W.selectMode, W.selectRead, W.selectBegin, W.selectEnd];
  assert.ok(W.selectKey > W.candidateDispatch + 2);
  assert.ok(W.selectKey + 13 <= W.selectKeyed);
  assert.equal(new Set(words).size, words.length);
  assert.ok(Math.max(...words) < W.wordCount);
  assert.equal(SVO_SURFACE_MESH_STATE_BYTES, W.wordCount * 4);
});

test("publication plans the selection; prepare and completion restart its worklist cursor", () => {
  const source = svoSurfaceMeshWGSL(3, 128, true, true, false);
  const plan = source.split("fn meshPlanSelection(")[1]!.split("\n}\n")[0]!;
  // The key: table extent, the tree's generations, topology revision, detail
  // settings and the footprint's camera terms while detail is filtered.
  for (const term of ["meshLeafCapacity()", "arrayLength(&meshWork)", "svoControlLoad(3u)", "svoControlLoad(31u)", "dryPublicationWord(2u)",
    "bitcast<u32>(threshold)", "dry.meshFilter.z", "dry.meshFilter.w", "dryRasterPrimaryCamera()[0]", "uniforms.viewport.y", "cameraTanHalfFov()"]) {
    assert.ok(plan.includes(term), `the key holds ${term}`);
  }
  assert.match(plan, /if\(list\)\{meshSelectDispatch\(listed-read\);\}/);
  // A reused list with no filtered detail selects nothing: no workgroups.
  assert.match(plan, /if\(skip\)\{meshSelectDispatch\(0u\);/);
  const select = source.split("fn surfaceMeshSelect(")[1]!;
  assert.equal(select.split("\n")[1], `  if(atomicLoad(&meshState[${W.primaryListReuse}])!=0u&&dryMeshLodPixels()<=0.0){return;}`);
  // Those generations are the tree's control words that a scatter of brick
  // slots stamps with the revision it carries.
  assert.equal(SPARSE_BRICK_GPU_LAYOUT.controlWords.generation, 3);
  assert.equal(SPARSE_BRICK_GPU_LAYOUT.controlWords.mutationGeneration, 31);
  const mutation = readFileSync(new URL("../lib/core/webgpu-sparse-brick-topology-mutation.ts", import.meta.url), "utf8");
  const scatter = mutation.split("fn scatterTopology(")[1]!;
  assert.match(scatter.slice(0, scatter.indexOf("if(gid.x>=count){return;}")), /atomicStore\(&structure\[31\],params\.limits\.y\);atomicStore\(&structure\[3\],params\.limits\.y\);/);
  const publish = source.split("fn surfaceMeshPublish(")[1]!.split("\n}\n")[0]!;
  // The worklist is read before a completed build clears it.
  assert.ok(publish.indexOf(`let listed=atomicLoad(&meshState[${W.worklistCount}]);`) < publish.indexOf(`atomicStore(&meshState[${W.worklistCount}],0u)`));
  assert.match(publish, new RegExp(`if\\(meshPlanSelection\\(listed,settled,reuse&&dryMeshLodPixels\\(\\)<=0\\.0,\\(flags&${F.markAll}u\\)!=0u\\)\\)\\{\\s*for\\(var level=0u;level<8u;level\\+=1u\\)\\{atomicStore\\(&meshState\\[${W.lodBricks}u\\+level\\],0u\\);\\}`));
  const prepare = source.split("fn surfaceMeshPrepare(")[1]!.split("\n}\n")[0]!;
  assert.match(prepare, new RegExp(`if\\(\\(flags&${F.scanned}u\\)!=0u\\)\\{flags=0u;atomicStore\\(&meshState\\[${W.selectRead}\\],atomicLoad\\(&meshState\\[${W.worklistCount}\\]\\)\\);\\}`));
  assert.match(prepare, new RegExp(`atomicStore\\(&meshState\\[${W.worklistCount}\\],0u\\);atomicStore\\(&meshState\\[${W.processedBricks}\\],0u\\);atomicStore\\(&meshState\\[${W.selectRead}\\],0u\\);`));
});

// The production selection, planner and level choice over a mock tree of
// 4096 bricks, 1 in 7 not current. Two copies run the same presentations;
// one is made to scan the table every time. Their tables must agree word for
// word, while the list copy dispatches only the entries listed.
const LEAVES = 4096;
type Step = { eye: [number, number, number]; generation: number; list: number[]; settled?: boolean; mode: 0 | 1 };
const steps: Step[] = [
  { eye: [40, 30, -60], generation: 1, list: [], mode: 0 }, // no key yet
  { eye: [43, 31, -57], generation: 1, list: [], mode: 0 }, // a moved camera: hysteresis holds some levels off their fresh choice
  { eye: [43, 31, -57], generation: 1, list: [], mode: 1 }, // still: nothing listed, nothing selected
  { eye: [43, 31, -57], generation: 1, list: [], mode: 1 },
  { eye: [43, 31, -57], generation: 1, list: [], settled: true, mode: 1 }, // a completed build restarts the worklist
  { eye: [43, 31, -57], generation: 1, list: [], mode: 1 },
  { eye: [43, 31, -57], generation: 2, list: [], mode: 0 }, // a scatter of brick slots
  { eye: [44, 31, -57], generation: 2, list: [], mode: 0 }, // a camera move
];
const listed = (seed: number, count: number) => Array.from({ length: count }, (_, i) => (seed * 2654435761 + i * 40503) % LEAVES);
steps[2]!.list = [...listed(1, 300), 17, 17, 3]; // a brick listed twice, and a slot with no current brick
steps[4]!.list = listed(2, 200);
steps[5]!.list = listed(3, 150);
steps[6]!.list = listed(4, 100);
steps[7]!.list = listed(5, 100);

test("GPU selection over the listed bricks matches a table scan word for word", { skip: !process.env.WEBGPU_NODE_MODULE }, async () => {
  const source = svoSurfaceMeshWGSL(3, 128, true, true, false);
  const take = (name: string) => {
    const start = source.indexOf(`fn ${name}(`);
    assert.ok(start >= 0, name);
    return source.slice(start, source.indexOf("\n}\n", start) + 3);
  };
  const constants = ["MESH_CLAIM_WORD", "MESH_CLAIM_TOUCHING", "MESH_CLAIM_DIRTY", "MESH_COUNT_MASK"].map(name => {
    const line = source.split("\n").find(l => l.startsWith(`const ${name}:`));
    assert.ok(line, name);
    return line;
  }).join("\n");
  const code = /* wgsl */ `
@group(0) @binding(0) var<storage,read_write> meshState:array<atomic<u32>,${W.wordCount}>;
@group(0) @binding(1) var<storage,read_write> meshWork:array<atomic<u32>>;
@group(0) @binding(2) var<storage,read> io:array<u32>;
${constants}
const LIST:u32=${LEAVES * 10}u;
const SCRATCH:u32=LIST+${LEAVES}u;
fn meshTableAt(leaf:u32)->u32{return leaf*10u;}
fn meshEntrySlot(entry:u32)->u32{return entry%${LEAVES}u;}
fn meshListAt(slot:u32)->u32{return LIST+slot;}
fn meshScratchAt(slot:u32)->u32{return SCRATCH+slot*4u;}
fn meshLeafCapacity()->u32{return ${LEAVES}u;}
fn meshLeafCurrent(leaf:u32)->bool{return leaf%7u!=3u;}
struct MeshBrickBox { minimum:vec3u, maximum:vec3u }
fn meshLeafBox(leaf:u32)->MeshBrickBox{let base=vec3u(leaf%16u,(leaf/16u)%16u,leaf/256u)*8u;return MeshBrickBox(base,base+vec3u(8u));}
struct MeshHeld { held:bool, same:bool }
fn meshHeld(leaf:u32)->MeshHeld{return MeshHeld(true,true);}
fn meshClaimDirty(leaf:u32){}
struct Dry { meshFilter:vec4f }
const dry=Dry(vec4f(1.0,0.0,3.0,0.25));
struct Uniforms { viewport:vec4f }
const uniforms=Uniforms(vec4f(800.0,600.0,0.0,0.0));
fn cameraTanHalfFov()->f32{return 0.5;}
fn eye()->vec3f{return vec3f(bitcast<f32>(io[0]),bitcast<f32>(io[1]),bitcast<f32>(io[2]));}
fn dryRasterPrimaryCamera()->mat4x3f{return mat4x3f(eye(),vec3f(0.0),vec3f(0.0),vec3f(0.0));}
fn dryMeshLodPixels()->f32{return 24.0;}
fn meshLevelCount()->u32{return 4u;}
fn svoControlLoad(index:u32)->u32{return select(io[3],io[3]+7u,index==31u);}
fn dryPublicationWord(index:u32)->u32{return 5u;}
fn meshCellFootprint(base:vec3u,brickLattice:u32)->f32{
  let centre=vec3f(base)+vec3f(f32(brickLattice))*0.5;
  return 900.0/max(length(centre-eye()),1.0);
}
${take("meshSelectDispatch")}
${take("meshAppendWork")}
${take("meshSelectLevel")}
${take("meshSelectBrick")}
${take("meshPlanSelection")}
@compute @workgroup_size(64)
${take("surfaceMeshSelect")}
@compute @workgroup_size(64) fn listBricks(@builtin(global_invocation_id) id:vec3u){
  if(id.x<io[6]){meshAppendWork(io[8u+id.x]);}
  // The first presentation gives bricks quads, which the table scan counts.
  if(io[7]!=0u&&id.x<${LEAVES}u){atomicStore(&meshWork[meshTableAt(id.x)+1u],id.x%5u);}
}
@compute @workgroup_size(1) fn publish(){
  // Prepare plans the table scan; publication may replace it with the list.
  meshSelectDispatch(${LEAVES}u);
  if(io[4]!=0u){atomicStore(&meshState[${W.selectKeyed}],0u);}
  let listed=atomicLoad(&meshState[${W.worklistCount}]);
  let settled=io[5]!=0u;
  if(settled){atomicStore(&meshState[${W.worklistCount}],0u);}
  if(meshPlanSelection(listed,settled,false,false)){
    for(var level=0u;level<8u;level+=1u){atomicStore(&meshState[${W.lodBricks}u+level],0u);}
  }
}`;
  await withUniformDevice("mesh selection list", async device => {
    const module = device.createShaderModule({ code });
    assert.deepEqual((await module.getCompilationInfo()).messages.filter(m => m.type === "error").map(m => m.message), []);
    const pipelines = await Promise.all(["listBricks", "publish", "surfaceMeshSelect"].map(entryPoint =>
      device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint } })));
    const [listPipeline, publishPipeline, selectPipeline] = pipelines as [GPUComputePipeline, GPUComputePipeline, GPUComputePipeline];
    const ioWords = 8 + 512;
    const copies = ["table", "list"].map(() => {
      const state = device.createBuffer({ size: W.wordCount * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      const work = device.createBuffer({ size: (LEAVES * 15) * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      const io = device.createBuffer({ size: ioWords * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const indirect = device.createBuffer({ size: 12, usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST });
      const groups = pipelines.map(pipeline => device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
        entries: [state, work, io].map((buffer, binding) => ({ binding, resource: { buffer } })) }));
      return { state, work, io, indirect, groups };
    });
    const read = device.createBuffer({ size: 2 * (LEAVES * 10 + W.wordCount) * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    try {
      const tables: Uint32Array[][] = [];
      for (const [index, step] of steps.entries()) {
        const encoder = device.createCommandEncoder();
        copies.forEach((copy, scan) => {
          const words = new Uint32Array(ioWords);
          new Float32Array(words.buffer, 0, 3).set(step.eye);
          words[3] = step.generation; words[4] = scan === 0 ? 1 : 0; words[5] = step.settled ? 1 : 0;
          words[6] = step.list.length; words[7] = index === 0 ? 1 : 0; words.set(step.list, 8);
          device.queue.writeBuffer(copy.io, 0, words);
          const listing = Math.ceil((index === 0 ? LEAVES : step.list.length) / 64);
          for (const [pipeline, group, groups] of [[listPipeline, copy.groups[0]!, listing], [publishPipeline, copy.groups[1]!, 1]] as const) {
            if (groups === 0) continue;
            const pass = encoder.beginComputePass(); pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.dispatchWorkgroups(groups); pass.end();
          }
          encoder.copyBufferToBuffer(copy.state, W.selectDispatch * 4, copy.indirect, 0, 12);
          const pass = encoder.beginComputePass(); pass.setPipeline(selectPipeline); pass.setBindGroup(0, copy.groups[2]!);
          pass.dispatchWorkgroupsIndirect(copy.indirect, 0); pass.end();
          const at = scan * (LEAVES * 10 + W.wordCount) * 4;
          encoder.copyBufferToBuffer(copy.work, 0, read, at, LEAVES * 10 * 4);
          encoder.copyBufferToBuffer(copy.state, 0, read, at + LEAVES * 10 * 4, W.wordCount * 4);
        });
        device.queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const words = new Uint32Array(read.getMappedRange()).slice(); read.unmap();
        const [scanTable, listTable] = [0, 1].map(scan => words.subarray(scan * (LEAVES * 10 + W.wordCount), scan * (LEAVES * 10 + W.wordCount) + LEAVES * 10));
        const listState = words.subarray(LEAVES * 10 + W.wordCount + LEAVES * 10);
        tables.push([scanTable!.slice(), listTable!.slice(), listState.slice()]);
        assert.equal(listState[W.selectMode], step.mode, `step ${index} selection mode`);
        if (step.mode === 1) {
          const entries = listState[W.selectEnd]! - listState[W.selectBegin]!;
          assert.equal(entries, step.list.length, `step ${index} lists what was listed since the last selection`);
          assert.equal(listState[W.selectDispatch], Math.ceil(entries / 64), `step ${index} dispatches the entries`);
        }
        for (let leaf = 0; leaf < LEAVES; leaf++) for (let word = 4; word < 8; word++) {
          const at = leaf * 10 + word;
          if (scanTable![at] !== listTable![at]) assert.fail(`step ${index}: brick ${leaf} word ${word} is ${listTable![at]} listed, ${scanTable![at]} scanned`);
        }
      }
      // The listed bricks were chosen afresh: some land on a level other
      // than the one the hysteresis held, so leaving them out would differ.
      const before = tables[1]![0]!, after = tables[2]![0]!;
      const moved = steps[2]!.list.filter(leaf => leaf % 7 !== 3 && before[leaf * 10 + 4] !== after[leaf * 10 + 4]).length;
      assert.ok(moved > 0, "a listed brick's fresh level differs from its held one");
      const levels = new Set(Array.from({ length: LEAVES }, (_, leaf) => after[leaf * 10 + 4]));
      assert.ok(levels.size >= 3, `levels spread: ${[...levels]}`);
      // Counts are the last table scan's while the selection runs as a list.
      const counts = (state: Uint32Array) => [...state.subarray(W.lodBricks, W.lodBricks + 8)];
      assert.ok(counts(tables[1]![2]!).reduce((a, b) => a + b) > 0);
      assert.deepEqual(counts(tables[3]![2]!), counts(tables[1]![2]!));
      console.log(`select list: ${moved} of ${steps[2]!.list.length} listed bricks moved level; levels ${[...levels].sort().join(",")}`);
    } finally {
      for (const copy of copies) { copy.state.destroy(); copy.work.destroy(); copy.io.destroy(); copy.indirect.destroy(); }
      read.destroy();
    }
  });
});
