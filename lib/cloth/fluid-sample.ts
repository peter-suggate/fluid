/**
 * The water at the cloth (the external terms' drag and buoyancy, external-wgsl.ts): each vertex's fluid velocity and
 * wet fraction, sampled on the GPU from the brick engine's state before the cloth's step, into the solver's fluid
 * segment (ClothGPUSolver.externalFluid). One dispatch a document, a thread a vertex; nothing comes back to the CPU.
 *
 * - velocity: the MAC faces' trilinear interpolant at the vertex (each component on its own staggered grid: face a of
 *   cell c sits at plane c[a], the other two axes at the cell's centre), read through the engine's owner-resolving
 *   readers (nbFaceU: h faces where an h tile owns them, else the 4h tier's linear sample), the velocity the engine's
 *   last step left (with its extension into the air band);
 * - wet fraction: clamp(1/2 - phi, 0, 1) of the level set's trilinear interpolant at the vertex (phi in cells,
 *   negative in the liquid; nbVertexPhi): 1 a half cell into the water, 0 a half cell out, linear across the surface.
 *
 * The brick engine only: the uniform engine keeps its fields in packed textures on a device of its own, and fails here
 * explicitly. The reaction on the water is not applied (docs/plans/games/progress-lane-n.md: the cloth's drag on the
 * stream is a few per mille of the stream's momentum flux through the net).
 */
import { BrickNBFlipSolver } from '../methods/narrow-band/brick-solver';
import { boxWGSL, brickAbiWGSL, resolveBox, type BrickLayout } from '../methods/narrow-band/brick-abi';
import { brickOwnerWGSL } from '../methods/narrow-band/brick-owner.wgsl';
import { brickLowerOn, brickModuleCode } from '../methods/narrow-band/brick-lower';
import type { BrickEngine } from '../methods/narrow-band/brick-engine';
import type { GPUSolverInstance } from '../core/method-contract';
import type { ClothVector } from './types';

const WORKGROUP = 64;

export function clothFluidSampleWGSL(L: BrickLayout): string {
  return resolveBox(L, /* wgsl */`
${brickAbiWGSL(L, { set: { name: 'nbSet', atomic: false }, dir: { name: 'dir', atomic: false } })}
struct CfsParams { n: vec4u, frame: vec4f }
@group(0) @binding(0) var<storage,read> nbSet:array<u32>;
@group(0) @binding(1) var<storage,read> dir:array<u32>;
@group(0) @binding(2) var<storage,read> phi:array<u32>;
@group(0) @binding(3) var<storage,read> vel:array<f32>;
@group(0) @binding(4) var<storage,read> cfsPositions:array<vec4f>;
@group(0) @binding(5) var<storage,read_write> cfsOut:array<vec4f>;
@group(0) @binding(6) var<uniform> cfsP:CfsParams;
${brickOwnerWGSL({ phi: 'phi', vel: 'vel', box: boxWGSL(L) })}
// Trilinear sample of face component a at q (cells, on the face grid: the off axes already shifted by -1/2).
fn cfsFace(q:vec3f,a:u32)->f32{
  let b=floor(q);let t=q-b;let c=vec3i(b);var s=0.0;
  for(var k=0u;k<8u;k++){
    let o=vec3u(k&1u,(k>>1u)&1u,k>>2u);let w=select(vec3f(1.0)-t,t,o!=vec3u(0u));
    s+=w.x*w.y*w.z*nbFaceU(c+vec3i(o),a);
  }
  return s;
}
fn cfsPhi(p:vec3f)->f32{
  let b=floor(p);let t=p-b;let c=vec3i(b);var s=0.0;
  for(var k=0u;k<8u;k++){
    let o=vec3u(k&1u,(k>>1u)&1u,k>>2u);let w=select(vec3f(1.0)-t,t,o!=vec3u(0u));
    s+=w.x*w.y*w.z*nbVertexPhi(c+vec3i(o));
  }
  return s;
}
@compute @workgroup_size(${WORKGROUP}) fn clothFluidSample(@builtin(global_invocation_id) id:vec3u){
  let v=id.x;if(v>=cfsP.n.x){return;}
  // The vertex in the fluid lattice's cells: (cloth-local + cloth origin - fluid origin) / h.
  let p=(cfsPositions[v].xyz+cfsP.frame.xyz)*cfsP.frame.w;
  var u=vec3f(0.0);
  for(var a=0u;a<3u;a++){var q=p-vec3f(0.5);q[a]=p[a];u[a]=cfsFace(q,a);}
  let wet=clamp(0.5-cfsPhi(p),0.0,1.0);
  cfsOut[v]=vec4f(select(vec3f(0.0),u,wet>0.0),wet);
}
`);
}

/** The brick engine and its lattice frame behind a scene solver, or an explicit error. */
export function clothFluidSource(fluid: GPUSolverInstance): { engine: BrickEngine; origin_m: ClothVector; h_m: number } {
  if (!(fluid instanceof BrickNBFlipSolver)) throw new Error('Cloth drag and buoyancy sample the brick engine\'s water; this scene runs another fluid engine (unsupported)');
  const d = fluid.fluidDomain;
  if (!d) throw new Error('Cloth fluid sampling: the brick engine has no fluid domain');
  const h = d.cellSize_m[0];
  if (!(Math.abs(d.cellSize_m[1] - h) < 1e-12 * h && Math.abs(d.cellSize_m[2] - h) < 1e-12 * h)) throw new Error('Cloth fluid sampling needs cubic cells');
  return { engine: fluid.brickEngine, origin_m: [d.origin_m[0], d.origin_m[1], d.origin_m[2]], h_m: h };
}

/** One document's sampler: bound to its solver's positions and fluid segment at creation; `encode` before each step. */
export class ClothFluidSampler {
  private constructor(private readonly pipeline: GPUComputePipeline, private readonly group: GPUBindGroup, private readonly params: GPUBuffer, private readonly n: number) {}

  static async create(engine: BrickEngine, frame: { origin_m: ClothVector; h_m: number }, cloth: { origin_m: ClothVector; positions: GPUBuffer | GPUBufferBinding; fluid: GPUBufferBinding; vertexCount: number }, label = 'Cloth fluid sample'): Promise<ClothFluidSampler> {
    const d = engine.device;
    const code = brickModuleCode(label, clothFluidSampleWGSL(engine.layout), brickLowerOn(engine.options.lowerDynamicWrites));
    const module = d.createShaderModule({ label, code });
    const errors = (await module.getCompilationInfo()).messages.filter(m => m.type === 'error');
    if (errors.length) throw new Error(`Cloth fluid sample WGSL: ${errors.map(m => `${m.lineNum}:${m.linePos} ${m.message}`).join('; ')}`);
    // An explicit layout: the set pool is bound whether or not this layout's readers touch it.
    const ro = (binding: number): GPUBindGroupLayoutEntry => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } });
    const layout = d.createBindGroupLayout({ label, entries: [ro(0), ro(1), ro(2), ro(3), ro(4),
      { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }, { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }] });
    const pipeline = await d.createComputePipelineAsync({ label, layout: d.createPipelineLayout({ label, bindGroupLayouts: [layout] }), compute: { module, entryPoint: 'clothFluidSample' } });
    const params = d.createBuffer({ label: `${label} params`, size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const words = new ArrayBuffer(32);
    new Uint32Array(words, 0, 4).set([cloth.vertexCount, 0, 0, 0]);
    new Float32Array(words, 16, 4).set([0, 1, 2].map(a => cloth.origin_m[a]! - frame.origin_m[a]!).concat(1 / frame.h_m));
    d.queue.writeBuffer(params, 0, words);
    const group = d.createBindGroup({ label, layout, entries: [
      { binding: 0, resource: { buffer: engine.buffer('set') } }, { binding: 1, resource: { buffer: engine.buffer('dir') } },
      { binding: 2, resource: { buffer: engine.buffer('phi') } }, { binding: 3, resource: { buffer: engine.buffer('vel') } },
      { binding: 4, resource: 'buffer' in cloth.positions ? cloth.positions : { buffer: cloth.positions } }, { binding: 5, resource: cloth.fluid }, { binding: 6, resource: { buffer: params } }] });
    return new ClothFluidSampler(pipeline, group, params, cloth.vertexCount);
  }

  /** Sample into the solver's fluid segment: after the fluid's last step, before the cloth's step on the same queue. */
  encode(pass: GPUComputePassEncoder): void {
    pass.setPipeline(this.pipeline); pass.setBindGroup(0, this.group);
    pass.dispatchWorkgroups(Math.ceil(this.n / WORKGROUP));
  }

  destroy(): void { this.params.destroy(); }
}
