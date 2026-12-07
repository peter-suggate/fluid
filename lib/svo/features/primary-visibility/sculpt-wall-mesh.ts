import { SCULPT_PAGE_CAPACITY, type SculptBakePlan, type SculptPage } from "../scene-publication/svo-sculpt-substrate";

/** Fixed per-page budget; an overflowing page publishes its old exact field
 * proxy instead of truncating geometry. No count readback or host meshing. */
export const SCULPT_WALL_VERTEX_CAPACITY = 8190;
/** One thread per (cell, tetrahedron) of a page's 8³ cells. */
const SCULPT_WALL_GROUPS_PER_PAGE = 8 * 8 * 8 * 6 / 64;
/** Changed pages built together by one dispatch, into a staging region each. */
const SCULPT_WALL_BATCH_PAGES = 16;
export const sculptWallVertexLayout: GPUVertexBufferLayout = { arrayStride: 32, attributes: [
  { shaderLocation: 0, offset: 0, format: "float32x3" }, { shaderLocation: 1, offset: 12, format: "uint32" },
  { shaderLocation: 2, offset: 16, format: "float32x3" }, { shaderLocation: 3, offset: 28, format: "uint32" },
] };
export const sculptWallMeshWGSL = /* wgsl */ `
struct SculptWallVertex { world:vec3f,material:u32,normal:vec3f,owner:u32 }
@group(1) @binding(90) var<storage,read_write> sculptWallVertices:array<SculptWallVertex>;
@group(1) @binding(91) var<storage,read_write> sculptWallArgs:array<atomic<u32>>;
// A page's region of the bound arrays: a staging region in a batched build,
// or the page's own buffers, whose region is zero.
var<private> sculptWallVertexBase:u32;
var<private> sculptWallArgBase:u32;
fn sculptWallRegion(region:u32){sculptWallVertexBase=region*${SCULPT_WALL_VERTEX_CAPACITY}u;sculptWallArgBase=region*8u;}
struct SculptWallSource { distance:f32,primitive:u32 }
// A page's sources: the scene's sampled volumes, in record order, each with a
// lower bound on its distance anywhere in the page. Outside its grid box a
// volume's distance is at least the box distance, so a source whose bound
// exceeds the nearest found so far can neither win nor tie, and skipping it
// leaves every value and every election exactly as the full scan makes them.
const SCULPT_WALL_SOURCE_CAPACITY:u32=256u;
const SCULPT_WALL_ALWAYS:f32=-3.0e38;
var<workgroup> sculptWallSourceList:array<u32,SCULPT_WALL_SOURCE_CAPACITY>;
var<workgroup> sculptWallSourceLower:array<f32,SCULPT_WALL_SOURCE_CAPACITY>;
var<workgroup> sculptWallSourceCount:u32;
var<workgroup> sculptWallSourceTouching:u32;
var<private> sculptWallCulled:bool;
// The volume's grid box in its own frame, as the sampler reads it.
fn sculptWallVolumeBoxDistance(base:u32,p:vec3f)->f32{
  let origin=bitcast<vec3f>(vec3u(drySceneWord(base),drySceneWord(base+1u),drySceneWord(base+2u)));
  let h=bitcast<f32>(drySceneWord(base+3u));
  let dims=vec3f(vec3u(drySceneWord(base+4u),drySceneWord(base+5u),drySceneWord(base+6u)));
  return length(max(max(origin-p,p-(origin+dims*h)),vec3f(0)));
}
// Every lane calls this ahead of its first source query; the barriers are unconditional.
fn sculptWallLoadSources(lane:u32,low:vec3f,high:vec3f){
  let count=dry.metadata.x;
  sculptWallCulled=count<=SCULPT_WALL_SOURCE_CAPACITY;
  let centre=.5*(low+high);let radius=.5*length(high-low);
  if(sculptWallCulled){
    for(var i=lane;i<count;i+=64u){
      let record=dryPrimitive(i);let reference=svoPrimitiveFieldProgramReference(record);
      var lower=1.0e38;
      if(svoPrimitiveKind(record)==SVO_KIND_FIELD_PROGRAM&&reference>=DRY_SCENE_FIELD_PROGRAM_WORD_OFFSET&&drySceneWord(reference)==0xfffffffeu){
        // A bound reaches no further than the page's sphere, less rounding slack.
        let base=DRY_SCENE_FIELD_PROGRAM_WORD_OFFSET+drySceneWord(reference+1u);
        let gap=sculptWallVolumeBoxDistance(base,svoPrimitiveLocalPoint(record,centre))-radius;
        let slack=1e-5*(1.0+length(centre)+radius);
        lower=select(SCULPT_WALL_ALWAYS,gap-slack,gap-slack>0.0);
      }
      sculptWallSourceLower[i]=lower;
    }
  }
  workgroupBarrier();
  if(lane==0u&&sculptWallCulled){
    var n=0u;var touching=0u;
    for(var i=0u;i<count;i++){
      let lower=sculptWallSourceLower[i];if(lower>=1.0e38){continue;}
      sculptWallSourceList[n]=i;sculptWallSourceLower[n]=lower;n++;
      if(lower==SCULPT_WALL_ALWAYS){touching++;}
    }
    sculptWallSourceCount=n;sculptWallSourceTouching=touching;
  }
  workgroupBarrier();
}
fn sculptWallSource(world:vec3f)->SculptWallSource{
  var result=SculptWallSource(1e20,0xffffffffu);
  if(sculptWallCulled){
    for(var s=0u;s<sculptWallSourceCount;s++){
      if(sculptWallSourceLower[s]>result.distance){continue;}
      let i=sculptWallSourceList[s];let record=dryPrimitive(i);
      let reference=svoPrimitiveFieldProgramReference(record);
      let base=DRY_SCENE_FIELD_PROGRAM_WORD_OFFSET+drySceneWord(reference+1u);
      let d=dryFieldProgramBlockVolumeDistance(base,svoPrimitiveLocalPoint(record,world));
      if(d<result.distance){result=SculptWallSource(d,i);}
    }
    return result;
  }
  for(var i=0u;i<dry.metadata.x;i++){
    let record=dryPrimitive(i);if(svoPrimitiveKind(record)!=SVO_KIND_FIELD_PROGRAM){continue;}
    let reference=svoPrimitiveFieldProgramReference(record);
    if(reference<DRY_SCENE_FIELD_PROGRAM_WORD_OFFSET||drySceneWord(reference)!=0xfffffffeu){continue;}
    let base=DRY_SCENE_FIELD_PROGRAM_WORD_OFFSET+drySceneWord(reference+1u);
    let d=dryFieldProgramBlockVolumeDistance(base,svoPrimitiveLocalPoint(record,world));
    if(d<result.distance){result=SculptWallSource(d,i);}
  }return result;
}
fn sculptWallEmit(a:vec3f,b:vec3f,c:vec3f){
  if(length(cross(b-a,c-a))<1e-14){return;}
  let source=sculptWallSource((a+b+c)/3.0);if(source.primitive==0xffffffffu){return;}
  let record=dryPrimitive(source.primitive);let reference=svoPrimitiveFieldProgramReference(record);
  let surface=dryFieldProgramBlockSurface((reference-DRY_SCENE_FIELD_PROGRAM_WORD_OFFSET)/DRY_SCENE_FIELD_PROGRAM_BLOCK_WORDS,svoPrimitiveLocalPoint(record,(a+b+c)/3.0));
  let material=select(svoPrimitiveMaterialId(record),surface.material,surface.material!=0u)+8192u;
  let at=atomicAdd(&sculptWallArgs[sculptWallArgBase+4u],3u);if(at+3u>${SCULPT_WALL_VERTEX_CAPACITY}u){return;}
  let points=array<vec3f,3>(a,b,c);
  for(var i=0u;i<3u;i++){
    var normal=-svoSculptCutSample(points[i]).normal;
    if(dot(normal,normal)<0.5){normal=normalize(cross(b-a,c-a));}
    sculptWallVertices[sculptWallVertexBase+at+i]=SculptWallVertex(points[i],material,normal,svoPrimitiveOwnerId(record));
  }
}
fn sculptWallClip(a:vec3f,b:vec3f,c:vec3f){
  let input=array<vec3f,3>(a,b,c);
  let distance=array<f32,3>(sculptWallSource(a).distance,sculptWallSource(b).distance,sculptWallSource(c).distance);
  var polygon:array<vec3f,4>;var count=0u;
  for(var i=0u;i<3u;i++){
    let j=(i+1u)%3u;let inside=distance[i]<=0.0;let next=distance[j]<=0.0;
    if(inside){polygon[count]=input[i];count++;}
    if(inside!=next){polygon[count]=mix(input[i],input[j],clamp(distance[i]/(distance[i]-distance[j]),0.0,1.0));count++;}
  }
  for(var i=1u;i+1u<count;i++){sculptWallEmit(polygon[0],polygon[i],polygon[i+1u]);}
}
fn sculptWallEdge(a:vec4f,b:vec4f)->vec3f{return mix(a.xyz,b.xyz,clamp(a.w/(a.w-b.w),0.0,1.0));}
// ${SCULPT_WALL_GROUPS_PER_PAGE} workgroups per page; a workgroup's 64 threads share one tetrahedron.
@compute @workgroup_size(64) fn sculptWallBuild(@builtin(workgroup_id) wg:vec3u,@builtin(local_invocation_index) lane:u32){
  sculptWallRegion(wg.x/${SCULPT_WALL_GROUPS_PER_PAGE}u);
  let slot=atomicLoad(&sculptWallArgs[sculptWallArgBase+5u]);let bounds=importedCutBounds(slot);let h=sculptFieldCell();
  sculptWallLoadSources(lane,bounds[0],bounds[0]+8.0*h);
  // No volume's grid box reaches the page: every source is positive at every
  // point in it, so no clipped triangle survives.
  if(sculptWallCulled&&sculptWallSourceTouching==0u){return;}
  let thread=(wg.x%${SCULPT_WALL_GROUPS_PER_PAGE}u)*64u+lane;let index=thread%512u;let t=thread/512u;
  let cell=vec3u(index%8u,(index/8u)%8u,index/64u);
  var corners:array<vec4f,8>;var low=1e20;var high=-1e20;
  for(var i=0u;i<8u;i++){
    let p=cell+vec3u(i&1u,(i>>1u)&1u,i>>2u);let d=sculptFieldValue(slot,p);
    corners[i]=vec4f(bounds[0]+vec3f(p)*h,d);low=min(low,d);high=max(high,d);
  }
  if(low>=0.0||high<0.0){return;}
  let tetra=array<vec4u,6>(vec4u(0,1,3,7),vec4u(0,3,2,7),vec4u(0,2,6,7),vec4u(0,6,4,7),vec4u(0,4,5,7),vec4u(0,5,1,7));
  var inside:array<vec4f,4>;var outside:array<vec4f,4>;var ni=0u;var no=0u;
  for(var j=0u;j<4u;j++){let p=corners[tetra[t][j]];if(p.w<0.0){inside[ni]=p;ni++;}else{outside[no]=p;no++;}}
  if(ni==1u){sculptWallClip(sculptWallEdge(inside[0],outside[0]),sculptWallEdge(inside[0],outside[1]),sculptWallEdge(inside[0],outside[2]));}
  if(ni==3u){sculptWallClip(sculptWallEdge(outside[0],inside[0]),sculptWallEdge(outside[0],inside[1]),sculptWallEdge(outside[0],inside[2]));}
  if(ni==2u){let a=sculptWallEdge(inside[0],outside[0]);let b=sculptWallEdge(inside[0],outside[1]);let c=sculptWallEdge(inside[1],outside[1]);let d=sculptWallEdge(inside[1],outside[0]);sculptWallClip(a,b,c);sculptWallClip(a,c,d);}
}
// One workgroup per page region.
@compute @workgroup_size(1) fn sculptWallPublish(@builtin(workgroup_id) wg:vec3u){
  sculptWallRegion(wg.x);
  let count=atomicLoad(&sculptWallArgs[sculptWallArgBase+4u]);
  if(count<=${SCULPT_WALL_VERTEX_CAPACITY}u){atomicStore(&sculptWallArgs[sculptWallArgBase],count);return;}
  // Rare pathological page: publish a complete proxy, never a partial mesh.
  let slot=atomicLoad(&sculptWallArgs[sculptWallArgBase+5u]);
  for(var i=0u;i<36u;i++){sculptWallVertices[sculptWallVertexBase+i]=SculptWallVertex(importedCutProxy(i,slot),0xffffffffu,vec3f(0),slot);}
  atomicStore(&sculptWallArgs[sculptWallArgBase],36u);
}
`;

export const sculptWallPrimaryWGSL = /* wgsl */ `
struct SculptWallRasterVertex {
  @builtin(position) position:vec4f,@location(0) world:vec3f,@location(1) normal:vec3f,
  @location(2) @interpolate(flat) material:u32,@location(3) @interpolate(flat) owner:u32,
}
@vertex fn sculptWallVertex(@location(0) world:vec3f,@location(1) material:u32,@location(2) normal:vec3f,@location(3) owner:u32)->SculptWallRasterVertex{
  let camera=dryRasterPrimaryCamera();let relative=world-camera[0];let aspect=uniforms.viewport.x/max(uniforms.viewport.y,1.0);
  return SculptWallRasterVertex(vec4f(dot(relative,camera[2])/(aspect*cameraTanHalfFov()),dot(relative,camera[3])/cameraTanHalfFov(),DRY_REVERSED_Z_NEAR_M,dot(relative,camera[1])),world,normal,material,owner);
}
@fragment fn sculptWallFragment(input:SculptWallRasterVertex)->ImportedCutOut{
  let camera=dryRasterPrimaryCamera();let rd=normalize(input.world-camera[0]);
  var hit=DryHit(distance(input.world,camera[0]),normalize(input.normal),input.material,input.owner,SVO_FEATURE_SMOOTH,DRY_GBUFFER_FIELD_ANALYTIC,DRY_GBUFFER_MOTION_STATIC,1u,0.0,vec3u(0));
  if(input.material==0xffffffffu){hit=importedCutHit(input.owner,camera[0],rd,DRY_REVERSED_Z_NEAR_M/dot(rd,camera[1]),DRY_MISS);if(hit.t>=DRY_MISS){discard;}}
  let out=dryRasterPrimarySurface(hit,camera[0],rd,camera[1],SVO_GBUFFER_PRODUCER_SCENE_PRIMITIVE);
  return ImportedCutOut(out.packedSurface,out.identityMedia,out.geometry,out.opaqueIdentity,dryHardwareDepth(hit.t,rd,camera[1]));
}
`;

export interface SculptWallPipelines { build: GPUComputePipeline; publish: GPUComputePipeline }
/** A page's draw arguments are 32 bytes at slot * 32 in the one shared args buffer (offset): Dawn validates
 * indirect draws once per indirect buffer a render pass reads (a WriteBuffer and a compute pass each), so a buffer
 * per page cost a validation pass per dug page in every pass that draws the walls. */
interface CachedPage { page: SculptPage; vertices: GPUBuffer; args: GPUBuffer; offset: number }
/** Changed pages build together, into staging regions copied to their own buffers. */
interface Staging { vertices: GPUBuffer; args: GPUBuffer; seeds: GPUBuffer; group: GPUBindGroup }
export class SculptWallMesh {
  readonly layout: GPUBindGroupLayout;
  readonly pages = new Map<number, CachedPage>();
  revision = 0;
  builtPages = 0;
  private source?: unknown;
  private staging?: Staging;
  private args?: GPUBuffer;
  constructor(private readonly device: GPUDevice) {
    this.layout = device.createBindGroupLayout({ entries: [90, 91].map(binding => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" as const } })) });
  }
  async compile(module: GPUShaderModule, scene: GPUBindGroupLayout): Promise<SculptWallPipelines> {
    const layout = this.device.createPipelineLayout({ bindGroupLayouts: [scene, this.layout] });
    const [build, publish] = await Promise.all(["sculptWallBuild", "sculptWallPublish"].map(entryPoint =>
      this.device.createComputePipelineAsync({ label: entryPoint, layout, compute: { module, entryPoint } })));
    return { build: build!, publish: publish! };
  }
  encode(encoder: GPUCommandEncoder, plan: SculptBakePlan | undefined, source: unknown, scene: GPUBindGroup, pipelines: SculptWallPipelines): void {
    const live = new Set([...plan?.pages.values() ?? []].map(page => page.slot));
    for (const [slot, held] of this.pages) if (!live.has(slot)) { held.vertices.destroy(); this.pages.delete(slot); this.revision++; }
    const dirty: CachedPage[] = [];
    for (const page of plan?.pages.values() ?? []) {
      let held = this.pages.get(page.slot);
      if (!held) {
        const vertices = this.device.createBuffer({ label: "Cached sculpt wall triangles", size: SCULPT_WALL_VERTEX_CAPACITY * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
        if (page.slot >= SCULPT_PAGE_CAPACITY) throw new Error(`Sculpt wall page slot ${page.slot} is outside the ${SCULPT_PAGE_CAPACITY}-page args buffer`);
        const args = this.args ??= this.device.createBuffer({ label: "Cached sculpt wall draws", size: SCULPT_PAGE_CAPACITY * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
        held = { page, vertices, args, offset: page.slot * 32 }; this.pages.set(page.slot, held); this.revision++; dirty.push(held);
      } else if (held.page !== page || this.source !== source) { held.page = page; dirty.push(held); }
    }
    this.source = source;
    if (!dirty.length) return;
    // Each page's draw arguments start as (count 0, one instance, its slot).
    // They are seeded from one upload, since a queue write lands ahead of the
    // whole command buffer and a later batch reuses the staging regions.
    const staging = this.staging ??= this.createStaging();
    const seeds = new Uint32Array(dirty.length * 8);
    dirty.forEach((held, i) => { seeds[i * 8 + 1] = 1; seeds[i * 8 + 5] = held.page.slot; });
    this.device.queue.writeBuffer(staging.seeds, 0, seeds);
    const regionBytes = SCULPT_WALL_VERTEX_CAPACITY * 32;
    for (let first = 0; first < dirty.length; first += SCULPT_WALL_BATCH_PAGES) {
      const batch = dirty.slice(first, first + SCULPT_WALL_BATCH_PAGES);
      encoder.copyBufferToBuffer(staging.seeds, first * 32, staging.args, 0, batch.length * 32);
      const pass = encoder.beginComputePass({ label: "Cache changed sculpt wall triangles" });
      pass.setBindGroup(0, scene); pass.setBindGroup(1, staging.group);
      pass.setPipeline(pipelines.build); pass.dispatchWorkgroups(batch.length * SCULPT_WALL_GROUPS_PER_PAGE);
      pass.setPipeline(pipelines.publish); pass.dispatchWorkgroups(batch.length);
      pass.end();
      batch.forEach((held, region) => {
        encoder.copyBufferToBuffer(staging.args, region * 32, held.args, held.offset, 32);
        encoder.copyBufferToBuffer(staging.vertices, region * regionBytes, held.vertices, 0, regionBytes);
      });
    }
    this.builtPages += dirty.length;
  }
  private createStaging(): Staging {
    const vertices = this.device.createBuffer({ label: "Sculpt wall staging triangles", size: SCULPT_WALL_BATCH_PAGES * SCULPT_WALL_VERTEX_CAPACITY * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const args = this.device.createBuffer({ label: "Sculpt wall staging draws", size: SCULPT_WALL_BATCH_PAGES * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    const seeds = this.device.createBuffer({ label: "Sculpt wall draw seeds", size: SCULPT_PAGE_CAPACITY * 32, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    const group = this.device.createBindGroup({ layout: this.layout, entries: [{ binding: 90, resource: { buffer: vertices } }, { binding: 91, resource: { buffer: args } }] });
    return { vertices, args, seeds, group };
  }
  draw(pass: GPURenderPassEncoder | GPURenderBundleEncoder): void {
    for (const held of this.pages.values()) { pass.setVertexBuffer(0, held.vertices); pass.drawIndirect(held.args, held.offset); }
  }
  destroy(): void {
    for (const held of this.pages.values()) held.vertices.destroy(); this.pages.clear();
    this.args?.destroy(); this.args = undefined;
    if (this.staging) { this.staging.vertices.destroy(); this.staging.args.destroy(); this.staging.seeds.destroy(); this.staging = undefined; }
  }
}
