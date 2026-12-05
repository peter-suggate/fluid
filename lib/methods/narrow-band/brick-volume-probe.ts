/**
 * Liquid volume inside authored boxes, on the GPU (the games kit's `fluid-volume` sensor; docs/plans/games/PLAN.md).
 *
 * Each box is split across workgroups of 64 lanes, a chunk of BRICK_VOLUME_PROBE_CELLS cells each (at most
 * BRICK_VOLUME_PROBE_CHUNKS chunks a box): the presented cells whose centres lie inside it, summed through
 * brickCellFill (the presentation's own cell fraction, brick-present-fill.wgsl.ts: the six-tetrahedron fill of the
 * presented vertices, zero in a closed cell), times h^3; the chunks' partial sums are added on readback. One
 * workgroup a box ran a whole-tank box (90k cells) as one long workgroup, 61 ms. It reads the presentation the step's
 * present() left, so it is submitted after that copy. The work is the boxes' cells, never the lattice: a sensor costs
 * what it covers.
 */
import type { BrickEngine } from "./brick-engine";
import type { BrickPresentation } from "./brick-present";
import { brickLowerOn, brickModuleCode } from "./brick-lower";
import { brickFillWGSL } from "./brick-present-fill.wgsl";
import { brickPhiWGSL } from "./brick-present-phi.wgsl";

/** At most this many boxes a measurement: a game's sensors, not a field. */
export const BRICK_VOLUME_PROBE_CAPACITY = 32;
/** Cells a workgroup sums (8 a lane), and the most workgroups one box is split across. */
export const BRICK_VOLUME_PROBE_CELLS = 512;
export const BRICK_VOLUME_PROBE_CHUNKS = 256;

export interface BrickVolumeBox { readonly min_m: readonly [number, number, number]; readonly max_m: readonly [number, number, number] }

const n = { store: "vpStore", dir: "vpDir", pool: "vpPool", params: "vpParams" };
const KERNEL = () => `${brickPhiWGSL({ store: n.store, dir: n.dir, pool: n.pool })}
${brickFillWGSL({ ...n, vertex: "brickPhiAt" })}
@group(0) @binding(0) var<uniform> ${n.params}:BrickFillParams;
@group(0) @binding(1) var<storage,read> ${n.store}:array<u32>;
@group(0) @binding(2) var<storage,read> ${n.dir}:array<u32>;
@group(0) @binding(3) var<storage,read> ${n.pool}:array<u32>;
@group(0) @binding(4) var<storage,read> vpBoxes:array<vec4i>;
@group(0) @binding(5) var<storage,read_write> vpOut:array<f32>;
var<workgroup> vpPartial:array<f32,64>;
@compute @workgroup_size(64) fn probeVolume(@builtin(workgroup_id) w:vec3u,@builtin(num_workgroups) nw:vec3u,@builtin(local_invocation_index) l:u32){
  let lo=vpBoxes[2u*w.y].xyz;let hi=vpBoxes[2u*w.y+1u].xyz;
  let e=max(hi-lo,vec3i(0));let total=u32(e.x*e.y*e.z);
  var s=0.0;
  for(var k=w.x*64u+l;k<total;k+=64u*nw.x){
    let i=i32(k);
    s+=brickCellFill(lo+vec3i(i%e.x,(i/e.x)%e.y,i/(e.x*e.y)));
  }
  vpPartial[l]=s;workgroupBarrier();
  for(var stride=32u;stride>0u;stride>>=1u){if(l<stride){vpPartial[l]+=vpPartial[l+stride];}workgroupBarrier();}
  if(l==0u){vpOut[w.y*${BRICK_VOLUME_PROBE_CHUNKS}u+w.x]=vpPartial[0];}
}`;

export class BrickVolumeProbe {
  private readonly boxes: GPUBuffer;
  private readonly out: GPUBuffer;
  private readonly read: GPUBuffer;
  private reading = false;

  private constructor(private readonly engine: BrickEngine, private readonly pipeline: GPUComputePipeline, private readonly group: GPUBindGroup,
    buffers: { boxes: GPUBuffer; out: GPUBuffer; read: GPUBuffer }, private readonly frame: { origin_m: readonly number[]; h_m: number; cells: readonly number[] }) {
    this.boxes = buffers.boxes; this.out = buffers.out; this.read = buffers.read;
  }

  static async create(engine: BrickEngine, presentation: BrickPresentation, frame: { origin_m: readonly number[]; h_m: number; cells: readonly number[] }): Promise<BrickVolumeProbe> {
    const d = engine.device, label = "nb-brick.volumeProbe";
    const module = d.createShaderModule({ label, code: brickModuleCode(label, KERNEL(), brickLowerOn(engine.options.lowerDynamicWrites)) });
    const errors = (await module.getCompilationInfo()).messages.filter(m => m.type === "error");
    if (errors.length) throw new Error(`Brick volume probe WGSL: ${errors.map(m => `${m.lineNum}:${m.linePos} ${m.message}`).join("; ")}`);
    const pipeline = await d.createComputePipelineAsync({ label, layout: "auto", compute: { module, entryPoint: "probeVolume" } });
    const boxes = d.createBuffer({ label: `${label}.boxes`, size: 32 * BRICK_VOLUME_PROBE_CAPACITY, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const partials = 4 * BRICK_VOLUME_PROBE_CHUNKS * BRICK_VOLUME_PROBE_CAPACITY;
    const out = d.createBuffer({ label: `${label}.out`, size: partials, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const read = d.createBuffer({ label: `${label}.read`, size: partials, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const group = d.createBindGroup({ label, layout: pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: presentation.fillParams } }, { binding: 1, resource: { buffer: presentation.phiStore } },
      { binding: 2, resource: { buffer: engine.buffer("dir") } }, { binding: 3, resource: { buffer: engine.buffer("phi") } },
      { binding: 4, resource: { buffer: boxes } }, { binding: 5, resource: { buffer: out } }] });
    return new BrickVolumeProbe(engine, pipeline, group, { boxes, out, read }, frame);
  }

  /** The cells a box covers: those whose centres lie inside it, clipped to the presented cells (lo inclusive, hi exclusive). */
  cellBox(box: BrickVolumeBox): [number[], number[]] {
    const { origin_m: o, h_m: h, cells } = this.frame;
    const lo = [0, 1, 2].map(a => Math.min(cells[a]!, Math.max(0, Math.ceil((box.min_m[a]! - o[a]!) / h - 0.5))));
    const hi = [0, 1, 2].map(a => Math.min(cells[a]!, Math.max(lo[a]!, Math.floor((box.max_m[a]! - o[a]!) / h - 0.5) + 1)));
    return [lo, hi];
  }

  /** Submit one measurement of `boxes` after whatever the queue holds, and map it: volumes in m^3, in box order. */
  async measure(boxes: readonly BrickVolumeBox[]): Promise<number[]> {
    if (boxes.length === 0) return [];
    if (boxes.length > BRICK_VOLUME_PROBE_CAPACITY) throw new Error(`Brick volume probe: ${boxes.length} boxes exceed the capacity ${BRICK_VOLUME_PROBE_CAPACITY}`);
    if (this.reading) throw new Error("Brick volume probe: a measurement is already being read");
    const d = this.engine.device, words = new Int32Array(8 * boxes.length);
    let cells = 0;
    boxes.forEach((box, i) => {
      if (![...box.min_m, ...box.max_m].every(Number.isFinite)) throw new Error("Brick volume probe: a box needs finite corners");
      const [lo, hi] = this.cellBox(box);
      words.set([lo[0]!, lo[1]!, lo[2]!, 0, hi[0]!, hi[1]!, hi[2]!, 0], 8 * i);
      cells = Math.max(cells, (hi[0]! - lo[0]!) * (hi[1]! - lo[1]!) * (hi[2]! - lo[2]!));
    });
    // The largest box sets the chunks; a smaller box's spare chunks find no cells and write 0.
    const chunks = Math.max(1, Math.min(BRICK_VOLUME_PROBE_CHUNKS, Math.ceil(cells / BRICK_VOLUME_PROBE_CELLS)));
    const size = 4 * BRICK_VOLUME_PROBE_CHUNKS * boxes.length;
    d.queue.writeBuffer(this.boxes, 0, words);
    const enc = d.createCommandEncoder({ label: "nb-brick.volumeProbe" }), pass = enc.beginComputePass({ label: "nb-brick.volumeProbe" });
    pass.setPipeline(this.pipeline); pass.setBindGroup(0, this.group); pass.dispatchWorkgroups(chunks, boxes.length); pass.end();
    enc.copyBufferToBuffer(this.out, 0, this.read, 0, size);
    d.queue.submit([enc.finish()]);
    this.reading = true;
    try {
      await this.read.mapAsync(GPUMapMode.READ, 0, size);
      const partial = new Float32Array(this.read.getMappedRange(0, size).slice(0));
      this.read.unmap();
      const cell = this.frame.h_m ** 3;
      return boxes.map((_, b) => { let sum = 0; for (let c = 0; c < chunks; c++) sum += partial[b * BRICK_VOLUME_PROBE_CHUNKS + c]!; return sum * cell; });
    } finally { this.reading = false; }
  }

  destroy() { this.boxes.destroy(); this.out.destroy(); this.read.destroy(); }
}
