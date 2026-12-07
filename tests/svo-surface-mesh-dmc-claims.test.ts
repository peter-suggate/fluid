import assert from "node:assert/strict";
import test from "node:test";
import { svoDualMarchingCubesMeshWGSL } from "../lib/svo/features/meshing/dual-marching-cubes-mesh";
import { surfaceMeshJobsPerBrick, svoSurfaceMeshWGSL } from "../lib/svo/features/primary-visibility/svo-surface-mesh";
import { withUniformDevice } from "./helpers/uniform-geometric";

// An edit re-extracts the bricks it finalized and the bricks those can change.
// Every brick touching a finalized one was listed, but a brick whose voxels
// changed in place reaches far fewer under dual marching cubes: the dual cells
// towards +axis, finer neighbours, and a neighbour of its size below it only
// where a coarser brick beyond that neighbour hands it a maximum face vertex.
//
// The graded octree of the extraction test (a 4×4×4 grid of 8-unit slots, the
// inner 2×2×2 alternating one coarse brick and eight fine ones, a sphere across
// every inner boundary) holds every one of those cases. The production
// extractor finds which bricks a brick's voxels reach: each brick in turn is
// filled solid and then emptied, and an owner whose triangles change depends
// on it. The production claim policy, over a walk of the same octree, must
// list every one.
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

// The extractor over every brick, each triangle tagged with the brick whose job emitted it.
const extraction = /* wgsl */ `
const SVO_INVALID:u32=0xffffffffu;
@group(0) @binding(0) var<storage,read> leaves:array<vec4u>;
@group(0) @binding(1) var<storage,read> slots:array<vec4u>;
@group(0) @binding(2) var<storage,read> dual:array<vec4f>;
@group(0) @binding(3) var<storage,read> normals:array<vec4f>;
struct Result { count:atomic<u32>, unsupported:atomic<u32>, loads:atomic<u32>, emits:atomic<u32>, triangles:array<vec4u> }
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
var<private> owner:u32;
fn meshAppend(origin:vec3u,extent:vec3u,face:u32,identity:u32){
  let at=atomicAdd(&result.count,1u);
  if(3u*at+2u<arrayLength(&result.triangles)){
    result.triangles[3u*at]=vec4u(origin,identity);result.triangles[3u*at+1u]=vec4u(extent,face);result.triangles[3u*at+2u]=vec4u(owner,0u,0u,0u);
  }
}
${svoDualMarchingCubesMeshWGSL
    .replace("fn dmcLoad(c:u32,voxel:u32,size:f32,origin:vec3f){", "fn dmcLoad(c:u32,voxel:u32,size:f32,origin:vec3f){atomicAdd(&result.loads,1u);")
    .replace("fn dmcEmit(origin:vec3f,scale:u32,depth:u32,mixed:bool){", "fn dmcEmit(origin:vec3f,scale:u32,depth:u32,mixed:bool){atomicAdd(&result.emits,1u);")}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u){
  let jobs=${surfaceMeshJobsPerBrick(N, true)}u;
  let brick=id.x/jobs;
  if(brick>=arrayLength(&leaves)/2u){return;}
  let a=leaves[2u*brick];let b=leaves[2u*brick+1u];
  owner=brick;
  meshDmcExtract(a.xyz,a.w,b.y,id.x%jobs,${N}u,b.x);
}`;

/** The production policy over a walk of the layout: plane 0 lists what it claims, plane 1 every touching brick. */
function claimsShader(count: number) {
  const mesh = svoSurfaceMeshWGSL(3, 128, true, true, false);
  const sizes = mesh.slice(mesh.indexOf("const MESH_BESIDE_ALL"), mesh.indexOf("\n", mesh.indexOf("const MESH_BESIDE_FINER")) + 1);
  const around = mesh.slice(mesh.indexOf("fn meshClaimAround("), mesh.indexOf("\n}\n", mesh.indexOf("fn meshClaimAround(")) + 3);
  assert.ok(sizes.includes("MESH_BESIDE_FINER") && around.includes("meshClaimNeighbours("), "the policy is spliced whole");
  return /* wgsl */ `
@group(0) @binding(0) var<storage,read> bricks:array<vec4u>;
@group(0) @binding(1) var<storage,read_write> claims:array<u32>;
@group(0) @binding(2) var<uniform> mode:vec4u;
${sizes}struct MeshHeld { held:bool, same:bool }
fn meshHeld(leaf:u32)->MeshHeld{return MeshHeld(true,mode.x!=0u);}
fn meshDmcEnabled()->bool{return mode.y!=0u;}
var<private> claimer:u32;var<private> plane:u32;
fn claim(brick:u32){claims[(plane*${count}u+claimer)*${count}u+brick]=1u;}
// The walk's contract over the layout: the coarser brick that holds the
// region beside, if any; else the region's own brick and finer ones touching.
fn meshClaimNeighbours(leaf:u32,direction:vec3i,sizes:u32)->bool{
  let me=bricks[leaf];let span=i32(me.w*${N}u);let base=vec3i(me.xyz);
  let low=base+direction*span;let high=low+vec3i(span);
  if(any(low<vec3i(0))||any(high>vec3i(${ROOT}))){return false;}
  for(var x=0u;x<${count}u;x+=1u){
    let b=bricks[x];let size=i32(b.w*${N}u);let corner=vec3i(b.xyz);
    if(size>span&&all(corner<=low)&&all(corner+vec3i(size)>=high)){if(sizes==MESH_BESIDE_ALL){claim(x);}return true;}
  }
  for(var x=0u;x<${count}u;x+=1u){
    let b=bricks[x];let size=i32(b.w*${N}u);let corner=vec3i(b.xyz);
    let inside=size<=span&&all(corner>=low)&&all(corner+vec3i(size)<=high);
    let touching=all(corner<=base+vec3i(span))&&all(corner+vec3i(size)>=base);
    if(inside&&touching&&(size<span||sizes<=MESH_BESIDE_SAME)){claim(x);}
  }
  return false;
}
${around}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u){
  if(id.x>=${count}u){return;}
  claimer=id.x;
  for(var k=0u;k<27u;k+=1u){
    if(k==13u){continue;}
    let side=vec3i(i32(k%3u),i32((k/3u)%3u),i32(k/9u))-vec3i(1);
    plane=0u;meshClaimAround(id.x,side);
    plane=1u;meshClaimNeighbours(id.x,side,MESH_BESIDE_ALL);
  }
}`;
}

async function readBack(device: GPUDevice, buffer: GPUBuffer) {
  const read = device.createBuffer({ size: buffer.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = device.createCommandEncoder(); encoder.copyBufferToBuffer(buffer, 0, read, 0, buffer.size); device.queue.submit([encoder.finish()]);
  await read.mapAsync(GPUMapMode.READ); const words = new Uint32Array(read.getMappedRange().slice(0)); read.unmap(); read.destroy();
  return words;
}

test("GPU DMC claims: a brick changed in place lists every brick its voxels reach, and fewer than all it touches", { skip: !process.env.WEBGPU_NODE_MODULE }, async () => {
  const { slots, bricks, dual, normals } = layout();
  const count = bricks.length;
  await withUniformDevice("DMC claims", async device => {
    const storage = (data: ArrayBufferView & { byteLength: number }, extra = 0) => {
      const buffer = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | extra });
      device.queue.writeBuffer(buffer, 0, data as BufferSource); return buffer;
    };
    const leaves = new Uint32Array(count * 8);
    bricks.forEach((brick, i) => { leaves.set([...brick.base, brick.scale, brick.payload, brick.scale === 1 ? 1 : 0, 0, 0], i * 8); });
    const capacity = 1 << 14;
    const leafBuffer = storage(leaves), slotBuffer = storage(slots), dualBuffer = storage(dual), normalBuffer = storage(normals);
    const result = device.createBuffer({ size: 16 + capacity * 48, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    const brickBuffer = storage(new Uint32Array(bricks.flatMap(brick => [...brick.base, brick.scale])));
    const claimBuffer = device.createBuffer({ size: 2 * count * count * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    const modeBuffer = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    try {
      const extract = await device.createComputePipelineAsync({ layout: "auto", compute: { module: device.createShaderModule({ code: extraction }), entryPoint: "main" } });
      const extractGroup = device.createBindGroup({ layout: extract.getBindGroupLayout(0), entries: [leafBuffer, slotBuffer, dualBuffer, normalBuffer, result].map((buffer, binding) => ({ binding, resource: { buffer } })) });
      /** Each owner's triangles, as a sorted list of their records, with the counters. */
      const run = async (values: Float32Array) => {
        device.queue.writeBuffer(dualBuffer, 0, values as BufferSource);
        device.queue.writeBuffer(result, 0, new Uint32Array(4));
        const encoder = device.createCommandEncoder(); const pass = encoder.beginComputePass();
        pass.setPipeline(extract); pass.setBindGroup(0, extractGroup); pass.dispatchWorkgroups(Math.ceil(count * surfaceMeshJobsPerBrick(N, true) / 64)); pass.end();
        device.queue.submit([encoder.finish()]);
        const words = await readBack(device, result);
        const [triangles, unsupported, loads, emits] = [words[0]!, words[1]!, words[2]!, words[3]!];
        assert.ok(triangles <= capacity, "the result holds every triangle");
        const owned: string[][] = Array.from({ length: count }, () => []);
        for (let t = 0; t < triangles; t++) owned[words[4 + t * 12 + 8]!]!.push(Array.from(words.subarray(4 + t * 12, 12 + t * 12)).join(","));
        return { owned: owned.map(list => list.sort().join(";")), triangles, unsupported, loads, emits };
      };
      const baseline = await run(dual);
      assert.equal(baseline.unsupported, 0);
      assert.ok(baseline.triangles > 200, `a sphere's worth of triangles (${baseline.triangles})`);
      // A dual cell that crosses no surface emits nothing, so only one that
      // does loads its eight leaves' fitted points, materials and normals.
      assert.equal(baseline.loads, 8 * baseline.emits, "leaves are loaded only for dual cells that emit");

      // Which owners each brick's voxels reach: solid with centred points, then air with offset ones.
      const reach = bricks.map(() => new Set<number>());
      for (let b = 0; b < count; b++) for (const [value, point] of [[-1, .5], [1, .25]] as const) {
        const values = dual.slice();
        for (let i = 0; i < N ** 3; i++) values.set([point, point, point, value], (bricks[b]!.payload + i) * 4);
        const changed = await run(values);
        assert.equal(changed.unsupported, 0);
        changed.owned.forEach((list, o) => { if (o !== b && list !== baseline.owned[o]) reach[b]!.add(o); });
      }

      const claims = await device.createComputePipelineAsync({ layout: "auto", compute: { module: device.createShaderModule({ code: claimsShader(count) }), entryPoint: "main" } });
      const claimGroup = device.createBindGroup({ layout: claims.getBindGroupLayout(0), entries: [brickBuffer, claimBuffer, modeBuffer].map((buffer, binding) => ({ binding, resource: { buffer } })) });
      const claimed = async (same: boolean, dmc: boolean) => {
        device.queue.writeBuffer(modeBuffer, 0, new Uint32Array([Number(same), Number(dmc), 0, 0]));
        device.queue.writeBuffer(claimBuffer, 0, new Uint32Array(2 * count * count));
        const encoder = device.createCommandEncoder(); const pass = encoder.beginComputePass();
        pass.setPipeline(claims); pass.setBindGroup(0, claimGroup); pass.dispatchWorkgroups(Math.ceil(count / 64)); pass.end();
        device.queue.submit([encoder.finish()]);
        const words = await readBack(device, claimBuffer);
        const sets = (plane: number) => bricks.map((_, b) => new Set(bricks.map((_, o) => o).filter(o => words[(plane * count + b) * count + o])));
        return { policy: sets(0), touching: sets(1) };
      };

      const { policy, touching } = await claimed(true, true);
      const brickOf = (b: number) => bricks[b]!.base.map(v => v / (N * bricks[b]!.scale));
      let sameBelow = 0, listed = 0, all = 0;
      for (let b = 0; b < count; b++) {
        for (const o of reach[b]!) {
          assert.ok(touching[b]!.has(o), `brick ${b} reaches ${o}, which touches it`);
          assert.ok(policy[b]!.has(o), `brick ${b} (${bricks[b]!.base}, scale ${bricks[b]!.scale}) reaches brick ${o} (${bricks[o]!.base}, scale ${bricks[o]!.scale}), which the policy does not list`);
          if (bricks[o]!.scale === bricks[b]!.scale && brickOf(o).some((v, a) => v < brickOf(b)[a]!)) sameBelow += 1;
        }
        for (const o of policy[b]!) assert.ok(touching[b]!.has(o), `brick ${b} lists only bricks that touch it`);
        listed += policy[b]!.size; all += touching[b]!.size;
      }
      assert.ok(sameBelow > 0, "some brick reaches a neighbour of its size below it, through a coarser brick beyond");
      console.log(`DMC claims: the policy lists ${listed} of the ${all} touching bricks; ${sameBelow} reached bricks of the same size below`);
      assert.ok(listed < all * 0.75, `the policy lists ${listed} of the ${all} touching bricks`);

      // A new or re-keyed brick, and the quad mesher, list every brick touching it.
      for (const [same, dmc] of [[false, true], [true, false]] as const) {
        const other = await claimed(same, dmc);
        other.policy.forEach((set, b) => assert.deepEqual([...set].sort(), [...other.touching[b]!].sort(), `same ${same}, dmc ${dmc}: brick ${b}`));
      }
    } finally {
      for (const buffer of [leafBuffer, slotBuffer, dualBuffer, normalBuffer, result, brickBuffer, claimBuffer, modeBuffer]) buffer.destroy();
    }
  });
});

test("a released or re-keyed brick lists every brick that touched it where it was", () => {
  const mesh = svoSurfaceMeshWGSL(3, 128, true, true, false);
  const dirty = mesh.slice(mesh.indexOf("fn meshClaimDirty("), mesh.indexOf("fn meshClaimTouching("));
  const moved = dirty.slice(dirty.indexOf("if(moved){"));
  assert.match(moved, /svoDecodeMorton\(held\.key\.x,held\.key\.y,depth\)/);
  assert.match(moved, /for\(var k=0u;k<27u;k\+=1u\)\{\s*if\(k!=13u\)\{meshClaimBeside\(origin,depth,[^;]*,MESH_BESIDE_ALL\);\}/);
  // The ingest hands every other direction of a current brick to the policy.
  const ingest = mesh.slice(mesh.indexOf("fn surfaceMeshIngest("), mesh.indexOf("fn surfaceMeshSchedule("));
  assert.match(ingest, /if\(direction==13u\)\{meshClaimDirty\(leaf\);continue;\}\s*if\(!meshLeafCurrent\(leaf\)\)\{continue;\}\s*meshClaimAround\(leaf,/);
});
