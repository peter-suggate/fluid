import assert from "node:assert/strict";
import test from "node:test";
import { svoDualMarchingCubesMeshWGSL } from "../lib/svo/features/meshing/dual-marching-cubes-mesh";
import { surfaceMeshJobsPerBrick } from "../lib/svo/features/primary-visibility/svo-surface-mesh";
import { withUniformDevice } from "./helpers/uniform-geometric";

// The production dual marching cubes extractor over a small graded octree: a
// 4×4×4 grid of 8-unit brick slots whose inner 2×2×2 alternate between one
// coarse brick (cells of 2) and eight fine ones (cells of 1), the rest absent.
// A sphere crosses every inner slot boundary, so dual cells close across both
// gradings. Each dual cell has exactly one owner job: a missing one opens the
// surface and a repeated one doubles its edges.
const N = 4, SLOT = 8, SLOTS = 4, ROOT = SLOT * SLOTS;
const centre = [16.3, 15.6, 16.1] as const, radius = 4.6;

type Brick = { base: readonly [number, number, number]; scale: number; payload: number };
function layout() {
  const slots = new Uint32Array(SLOTS ** 3 * 4), bricks: Brick[] = [];
  let voxels = 0;
  for (let z = 0; z < SLOTS; z++) for (let y = 0; y < SLOTS; y++) for (let x = 0; x < SLOTS; x++) {
    const at = (x + SLOTS * (y + SLOTS * z)) * 4;
    if (Math.min(x, y, z) < 1 || Math.max(x, y, z) > 2) continue;
    const fine = (x + y + z) % 2 === 1;
    slots[at] = fine ? 2 : 1; slots[at + 1] = voxels;
    if (!fine) { bricks.push({ base: [x * SLOT, y * SLOT, z * SLOT], scale: 2, payload: voxels }); voxels += N ** 3; continue; }
    for (let o = 0; o < 8; o++) {
      bricks.push({ base: [x * SLOT + (o & 1) * N, y * SLOT + ((o >> 1) & 1) * N, z * SLOT + ((o >> 2) & 1) * N], scale: 1, payload: voxels });
      voxels += N ** 3;
    }
  }
  // Each voxel: its fitted point within the cell (the cell centre moved onto
  // the sphere, kept inside the cell) and its value; the sphere's normal.
  const dual = new Float32Array(voxels * 4), normals = new Float32Array(voxels * 4);
  for (const brick of bricks) for (let i = 0; i < N ** 3; i++) {
    const local = [i % N, (i / N | 0) % N, i / (N * N) | 0];
    const c = local.map((l, a) => brick.base[a]! + (l + .5) * brick.scale);
    const d = c.map((v, a) => v - centre[a]!), length = Math.hypot(...d);
    const v = brick.payload + i;
    for (let a = 0; a < 3; a++) {
      const onSurface = centre[a]! + radius * d[a]! / length;
      dual[v * 4 + a] = Math.min(.98, Math.max(.02, (onSurface - (brick.base[a]! + local[a]! * brick.scale)) / brick.scale));
      normals[v * 4 + a] = d[a]! / length;
    }
    dual[v * 4 + 3] = length - radius;
  }
  return { slots, bricks, dual, normals };
}

const harness = (extractor: string) => /* wgsl */ `
const SVO_INVALID:u32=0xffffffffu;
@group(0) @binding(0) var<storage,read> leaves:array<vec4u>;
@group(0) @binding(1) var<storage,read> slots:array<vec4u>;
@group(0) @binding(2) var<storage,read> dual:array<vec4f>;
@group(0) @binding(3) var<storage,read> normals:array<vec4f>;
struct Result { count:atomic<u32>, mixed:atomic<u32>, unsupported:atomic<u32>, pad:u32, triangles:array<vec4u> }
@group(0) @binding(4) var<storage,read_write> result:Result;
struct MeshRegion { origin:vec3f, size:f32, identity:u32, contour:u32, voxel:u32 }
fn meshRegionAt(p:vec3f)->MeshRegion{
  let root=${ROOT}.0;
  if(any(p<vec3f(0.0))||any(p>=vec3f(root))){return MeshRegion(vec3f(-root),root*3.0,0u,0u,SVO_INVALID);}
  let slot=vec3u(p/${SLOT}.0);let origin=vec3f(slot*${SLOT}u);
  let entry=slots[slot.x+${SLOTS}u*(slot.y+${SLOTS}u*slot.z)];
  if(entry.x==0u){return MeshRegion(origin,${SLOT}.0,0u,0u,SVO_INVALID);}
  var payload=entry.y;var brick=origin;var size=2.0;
  if(entry.x==2u){
    let octant=vec3u((p-origin)/${N}.0);
    payload+=(octant.x+2u*octant.y+4u*octant.z)*${N ** 3}u;brick+=vec3f(octant*${N}u);size=1.0;
  }
  let local=vec3u(clamp(floor((p-brick)/size),vec3f(0.0),vec3f(${N - 1}.0)));
  let voxel=payload+local.x+${N}u*(local.y+${N}u*local.z);
  return MeshRegion(brick+vec3f(local)*size,size,sceneIdentityAt(voxel),0u,voxel);
}
fn meshDcPoint(voxel:u32,origin:vec3f,size:f32)->vec3f{return origin+dual[voxel].xyz*size;}
fn meshDcWord(voxel:u32,word:u32)->u32{return select(0u,bitcast<u32>(dual[voxel].w),word==1u);}
fn sceneIdentityAt(voxel:u32)->u32{return select(0u,voxel+1u,dual[voxel].w<0.0);}
fn sceneIdentitySolid(identity:u32)->bool{return identity!=0u;}
fn sceneIdentityHasNormal(identity:u32)->bool{return identity!=0u;}
fn sceneIdentityNormal(identity:u32)->vec3f{return normals[identity-1u].xyz;}
fn meshDmcUnsupported(){atomicAdd(&result.unsupported,1u);}
fn meshDmcPackNormal(n:vec3f)->u32{let q=vec3u(round((n*.5+.5)*31.));return q.x|(q.y<<5u)|(q.z<<10u);}
fn meshPackFace(face:u32,level:u32,depth:u32)->u32{return depth;}
fn meshAppend(origin:vec3u,extent:vec3u,face:u32,identity:u32){
  let at=atomicAdd(&result.count,1u);
  if(2u*at+1u<arrayLength(&result.triangles)){result.triangles[2u*at]=vec4u(origin,identity);result.triangles[2u*at+1u]=vec4u(extent,face);}
}
${extractor.replace("fn dmcEmitMixed(vertex:vec3f,scale:u32,depth:u32,largest:f32){", "fn dmcEmitMixed(vertex:vec3f,scale:u32,depth:u32,largest:f32){atomicAdd(&result.mixed,1u);")}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u){
  let jobs=${surfaceMeshJobsPerBrick(N, true)}u;
  let brick=id.x/jobs;
  if(brick>=arrayLength(&leaves)/2u){return;}
  let a=leaves[2u*brick];let b=leaves[2u*brick+1u];
  meshDmcExtract(a.xyz,a.w,b.y,id.x%jobs,${N}u,b.x);
}`;

/** Runs the extractor over every brick; triangles as their three vertices in 1/256 lattice units, and the counters. */
async function extractDualMarchingCubes(device: GPUDevice, extractor: string) {
  const { slots, bricks, dual, normals } = layout();
  const leaves = new Uint32Array(bricks.length * 8);
  bricks.forEach((brick, i) => { leaves.set([...brick.base, brick.scale, brick.payload, brick.scale === 1 ? 1 : 0, 0, 0], i * 8); });
  const capacity = 1 << 16;
  const upload = (data: ArrayBufferView & { byteLength: number }) => {
    const buffer = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(buffer, 0, data as BufferSource); return buffer;
  };
  const inputs = [upload(leaves), upload(slots), upload(dual), upload(normals)];
  const result = device.createBuffer({ size: 16 + capacity * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  const read = device.createBuffer({ size: 16 + capacity * 32, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module: device.createShaderModule({ code: harness(extractor) }), entryPoint: "main" } });
    const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [...inputs, result].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const encoder = device.createCommandEncoder(); const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.dispatchWorkgroups(Math.ceil(bricks.length * surfaceMeshJobsPerBrick(N, true) / 64)); pass.end();
    encoder.copyBufferToBuffer(result, 0, read, 0, read.size); device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ); const words = new Uint32Array(read.getMappedRange().slice(0)); read.unmap();
    const [count, mixed, unsupported] = [words[0]!, words[1]!, words[2]!];
    assert.ok(count <= capacity, "the result holds every triangle");
    const triangles: [string, string, string][] = [];
    for (let t = 0; t < count; t++) {
      const record = words.subarray(4 + t * 8, 12 + t * 8), face = record[7]!, scale = 2 >> (face & 2047);
      const vertex = (j: number) => {
        const low = record[4 + j]!, high = (face >>> (11 + 6 * j)) & 63;
        return [0, 1, 2].map(a => (record[a]! & 0xffff) * 256 + (((low >>> (10 * a)) & 1023) | (((high >>> (2 * a)) & 3) << 10)) * scale).join(",");
      };
      triangles.push([vertex(0), vertex(1), vertex(2)]);
    }
    return { triangles, mixed, unsupported };
  } finally { for (const buffer of [...inputs, result, read]) buffer.destroy(); }
}

test("dual marching cubes extracts each dual cell once, closing a sphere across both gradings", { skip: !process.env.WEBGPU_NODE_MODULE }, async () => {
  await withUniformDevice("DMC mesh cells", async device => {
    const { triangles, mixed, unsupported } = await extractDualMarchingCubes(device, svoDualMarchingCubesMeshWGSL);
    assert.equal(unsupported, 0);
    assert.ok(mixed > 0, "coarse leaves meet fine ones on the surface");
    assert.ok(triangles.length > 200, `a sphere's worth of triangles (${triangles.length})`);
    const edges = new Map<string, number>();
    for (const [a, b, c] of triangles) for (const [p, q] of [[a, b], [b, c], [c, a]] as const) edges.set(`${p}|${q}`, (edges.get(`${p}|${q}`) ?? 0) + 1);
    for (const [edge, count] of edges) {
      const [p, q] = edge.split("|");
      assert.equal(count, 1, `edge ${edge} is used once in its direction`);
      assert.equal(edges.get(`${q}|${p}`), 1, `edge ${edge} is closed by its opposite`);
    }
  });
});
