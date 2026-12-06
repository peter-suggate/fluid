import assert from "node:assert/strict";
import test from "node:test";
import {
  SVO_SURFACE_MESH_BUILD_BRICKS_UNDRAWN_MAXIMUM,
  SVO_SURFACE_MESH_JOB_MASK_WORDS,
  SVO_SURFACE_MESH_SCRATCH_WORDS,
  SVO_SURFACE_MESH_TABLE_WORDS,
  SVO_SURFACE_MESH_WORK_TABLE_OFFSET_WORDS,
  surfaceMeshJobsPerBrick,
  surfaceMeshWorkBytes,
  svoSurfaceMeshWGSL,
} from "../lib/svo/features/primary-visibility/svo-surface-mesh";
import { withUniformDevice } from "./helpers/uniform-geometric";

// The count phase marks the batch jobs that produced a face and the emit phase
// extracts only those. The mask must hold the largest batch, the emit phase
// must take its mark before it extracts, and a job past the mask must always
// extract: an unmarked job is one the count saw produce nothing.

test("the job mask holds the largest batch of dual marching cubes and voxel mesh bricks", () => {
  assert.ok(SVO_SURFACE_MESH_JOB_MASK_WORDS * 32 >= SVO_SURFACE_MESH_BUILD_BRICKS_UNDRAWN_MAXIMUM * surfaceMeshJobsPerBrick(8, true));
  assert.ok(SVO_SURFACE_MESH_JOB_MASK_WORDS * 32 >= SVO_SURFACE_MESH_BUILD_BRICKS_UNDRAWN_MAXIMUM * surfaceMeshJobsPerBrick(8, false));
  // A fixed tail after the per-leaf words: it scales with the batch, not the scene.
  const perLeaf = SVO_SURFACE_MESH_TABLE_WORDS + SVO_SURFACE_MESH_SCRATCH_WORDS + 1;
  assert.equal(surfaceMeshWorkBytes(1), (SVO_SURFACE_MESH_WORK_TABLE_OFFSET_WORDS + perLeaf + SVO_SURFACE_MESH_JOB_MASK_WORDS) * 4);
  assert.equal(surfaceMeshWorkBytes(1000) - surfaceMeshWorkBytes(999), perLeaf * 4);
});

test("count marks a job that produced a face and emit extracts only a job it takes", () => {
  for (const retainCasters of [false, true]) {
    const source = svoSurfaceMeshWGSL(3, 128, true, true, retainCasters);
    const count = source.split("fn surfaceMeshCount(")[1]!.split("fn surfaceMeshAllocate(")[0]!;
    assert.match(count, /if\(meshJobCount!=0u\)\{atomicAdd\(&meshWork\[meshScratchAt\(slot\)\],meshJobCount\);meshJobMark\(job\);\}/);
    const emit = source.split("fn surfaceMeshEmit(")[1]!.split("fn surfaceMeshPublish(")[0]!;
    const take = emit.indexOf("let marked=meshJobTake(job);");
    assert.ok(take >= 0, "emit takes each job's mark");
    // Every brick's first job still settles the brick's range.
    assert.ok(emit.indexOf("if(!marked&&local!=0u){continue;}") > take);
    const guard = emit.indexOf("if(!marked||!meshLeafCurrent(leaf)){continue;}");
    assert.ok(guard > take && guard < emit.indexOf("meshExtractJob(leaf,local);"), "only a marked job extracts");
  }
});

test("GPU job marks are taken once, cleared, and a job past the mask always extracts", { skip: !process.env.WEBGPU_NODE_MODULE }, async () => {
  const source = svoSurfaceMeshWGSL(3, 128, true, true, false);
  const helpers = `fn meshJobMaskAt(${source.split("fn meshJobMaskAt(")[1]!.split("fn meshStackAt(")[0]!}`;
  const maskWords = 4, jobs = 256;
  const marked = (job: number) => job % 7 === 3 || job % 13 === 0;
  await withUniformDevice("mesh job mask", async device => {
    const module = device.createShaderModule({ code: /* wgsl */ `
@group(0) @binding(0) var<storage,read_write> meshWork:array<atomic<u32>>;
@group(0) @binding(1) var<storage,read_write> taken:array<u32>;
const MESH_TABLE_OFFSET:u32=5u;
const MESH_JOB_MASK_WORDS:u32=${maskWords}u;
fn meshLeafCapacity()->u32{return 3u;}
${helpers}
@compute @workgroup_size(64) fn mark(@builtin(global_invocation_id) id:vec3u){
  if(id.x<${jobs}u&&(id.x%7u==3u||id.x%13u==0u)){meshJobMark(id.x);}
}
@compute @workgroup_size(64) fn take(@builtin(global_invocation_id) id:vec3u){
  if(id.x>=${jobs}u){return;}
  // The second take reads what the first left: marks within the mask are gone.
  taken[id.x]=select(0u,1u,meshJobTake(id.x));
  taken[${jobs}u+id.x]=select(0u,1u,meshJobTake(id.x));
}` });
    assert.deepEqual((await module.getCompilationInfo()).messages.filter(m => m.type === "error"), []);
    // One explicit layout: the mark entry point never reads taken, so an
    // automatic layout would leave its binding out.
    const groupLayout = device.createBindGroupLayout({ entries: [0, 1].map(binding => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" as const } })) });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [groupLayout] });
    const [markPipeline, takePipeline] = await Promise.all(["mark", "take"].map(entryPoint =>
      device.createComputePipelineAsync({ layout, compute: { module, entryPoint } })));
    const workWords = 5 + 3 * (SVO_SURFACE_MESH_TABLE_WORDS + SVO_SURFACE_MESH_SCRATCH_WORDS + 1) + maskWords;
    const work = device.createBuffer({ size: workWords * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const taken = device.createBuffer({ size: 2 * jobs * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const read = device.createBuffer({ size: 2 * jobs * 4 + workWords * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    try {
      const encoder = device.createCommandEncoder();
      for (const pipeline of [markPipeline!, takePipeline!]) {
        const group = device.createBindGroup({ layout: groupLayout, entries: [work, taken].map((buffer, binding) => ({ binding, resource: { buffer } })) });
        const pass = encoder.beginComputePass(); pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.dispatchWorkgroups(jobs / 64); pass.end();
      }
      encoder.copyBufferToBuffer(taken, 0, read, 0, taken.size);
      encoder.copyBufferToBuffer(work, 0, read, taken.size, work.size);
      device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const words = new Uint32Array(read.getMappedRange()).slice(); read.unmap();
      for (let job = 0; job < jobs; job++) {
        const inside = job < maskWords * 32;
        assert.equal(words[job], inside ? Number(marked(job)) : 1, `first take of job ${job}`);
        assert.equal(words[jobs + job], inside ? 0 : 1, `second take of job ${job}`);
      }
      // Nothing is written outside the mask, and the mask is left clear.
      assert.ok(words.subarray(2 * jobs).every(word => word === 0));
    } finally { work.destroy(); taken.destroy(); read.destroy(); }
  });
});
