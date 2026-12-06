/**
 * The brick engine's detail engine: the scene run again at h / 2 or h / 4 by a nested brick engine, but only on a
 * mask of the parent's 4h tiles chosen every step on the GPU (brick-detail-alloc.wgsl.ts: the parent's surface
 * deformation heat under a fixed budget, plus the authored detail regions' tiles), driven by the parent at the mask's
 * edge (brick-detail.wgsl.ts's relaxation shell). A scene keeps its resolution and gains particle-scale fidelity
 * where its surface deforms fastest (a splash's crown, a sheet breaking on an obstacle) for a cost the budget bounds.
 *
 * - brickDetailSpecs: the scene's detail engine (brick-detail-regions.ts brickDetailPlan), its fine scene
 *   (brick-detail-scene.ts: the container at h / factor, empty), its setup and pools (the budget's, never the
 *   container's) and its coupling layout (BrickLayoutOptions.detail);
 * - BrickDetailAlloc: the allocator's six dispatches on the parent's layout, after every parent step (and one before
 *   the fine boot), into the fine engine's `src` (the slot map, lists and the parent's nodes) and `dir` (the mask).
 * The order a step (BrickNBFlipSolver.advanceTo): the parent's step, the allocator, the fine step. The fine engine
 * relaxes toward the parent's state at the step's end (t + dt) on its way from t: the shell is a boundary condition
 * taken at the new time, as an inflow's prescribed velocity is. One way: the parent runs as if the detail engine were
 * not there, and the renderer draws the fine surface on the on tiles in place of the parent's.
 *
 * The parent's rigid bodies are the fine engine's solids, one way (BrickDetailBodies): the parent integrates them and
 * the fine engine stamps them where they stand after the parent's step (the rigid state buffer itself, world metres,
 * so the fine lattice's own frame and h place them), its coupling off, so no fine pressure reaches a body.
 */
import type { SceneDescription } from "../../core/model";
import { fluidLatticeFarPhi } from "../../core/initial-liquid-lattice";
import { sceneLatticeDimensions } from "../../core/scene-lattice-dimensions";
import { brickDetailPlan, type DetailPlan } from "./brick-detail-regions";
import { brickDetailFrame, brickDetailSceneGaps, brickDetailSubScene } from "./brick-detail-scene";
import { DETAIL_ST, detailClaims, brickDetailAllocDispatches, brickDetailAllocWGSL, brickDetailAllocWords, brickDetailIdleDispatches } from "./brick-detail-alloc.wgsl";
import { DETAIL_META, brickDetailSrc, type BrickDetailLayout } from "./brick-detail.wgsl";
import { BrickEngine, type Vec3 } from "./brick-engine";
import type { BrickLayout } from "./brick-abi";
import { BrickPresentation } from "./brick-present";
import { BrickDetailSurface } from "./brick-detail-surface";
import type { PressureSolverFactory } from "./brick-pressure-slot";
import { fluidStages } from "./brick-fluid-stages";
import { brickStaticCutBricks } from "./brick-static.wgsl";
import { solidWorldForFluidLattice } from "../../core/solid-world";
import { brickSceneSetup, type BrickSceneSetup } from "./brick-scene";
import { ARGS, BODY_FLAG, H, LIST } from "./brick-abi";
import type { BrickBodiesBinding, BrickBodiesHeader } from "./bodies-binding.wgsl";
import { GPU_RIGID_EXCHANGE_BYTES } from "../../core/webgpu-eulerian";

export interface BrickDetailSpec {
  readonly plan: DetailPlan;
  /** The fine engine's setup (h / factor, the container's own scene, the budget's pools). */
  readonly setup: BrickSceneSetup;
  readonly layout: BrickDetailLayout;
  /** The container's low corner in the parent's world (m): both lattices' origin. */
  readonly low_m: readonly [number, number, number];
  readonly farPhi_m: number;
  /** The parent's rigid bodies are the fine engine's solids (BrickDetailBodies). */
  readonly bodies: boolean;
}

/** Receipts running with no candidate and no tile on before a detail engine idles (BrickDetail.idle). */
export const DETAIL_IDLE_CALM = 4;

/** The node slots: the active tiles' and their ring's (the inactive neighbours of a whole claim's block, (s + 2)³ − s³,
 * and of a lone authored tile, 26), the claims' bound (dtlMark never cuts a claim, dtlRing never overflows). */
export function detailSlots(budget: number, forced: number) {
  const { side, claims } = detailClaims(budget, forced);
  return budget + claims * ((side + 2) ** 3 - side ** 3) + Math.min(forced, budget) * 26;
}

/** The fine engine's pools from the budget: its storage follows the on tiles, never the container. */
export function brickDetailPools(layout: Pick<BrickDetailLayout, "factor" | "budget">, k: number, forced = 0) {
  const perPage = (32 / (4 * layout.factor)) ** 3, { side, claims, turn } = detailClaims(layout.budget, forced);
  // F: the bound on what the mask keeps (nbDtlBrickKeep: an on block of s tiles keeps its bricks and the layer past its
  // + sides, (s · factor / 2 + 1)³), over the claims' whole blocks (dtlMark never cuts one) and the claims a step adds
  // while the dropped ones' bricks are still held (the turn: a leaving slot is free only after the step's claims), and
  // over the authored tiles, a lone tile's each; and half more for a fresh tile's reach (resDetail grows its block by
  // the parent's flow): at budget 32 x4 of the claims' and the turn's 625 the measured peak was 675-705 on the dam
  // and 780 on the seep (2026-12-04).
  const block = (n: number) => (n * layout.factor / 2 + 1) ** 3;
  const f = Math.max(128, Math.ceil(1.5 * ((claims + turn) * block(side) + Math.min(forced, layout.budget) * block(1))));
  // C: a page each of the on tiles' 3³ blocks it meets (a block straddles up to eight pages) and of their ring.
  const c = Math.min(f, Math.max(128, Math.ceil(2 * layout.budget * Math.min(1, 64 / perPage))));
  return { f, c, b: 16, k: Math.min(k, f), particles: Math.max(4096, 400 * f), t: Math.min(512 * c, Math.max(4 * f, 8192)) };
}

/** The fine presentation's φ block pool: the fine engine's F pool (BrickDetail.create). */
export const detailPresentBlocks = (pools: { readonly f: number }) => pools.f;

/**
 * The scene's detail engine (one or none); an explicit refusal (throws) when the scene asks for detail the engine
 * cannot run (brickDetailSceneGaps, the fine setup's gaps).
 */
export function brickDetailSpecs(scene: SceneDescription, _setup: BrickSceneSetup, values: Readonly<Record<string, unknown>>): BrickDetailSpec[] {
  const cells = sceneLatticeDimensions(scene) as unknown as Vec3;
  const plan = brickDetailPlan(scene, cells);
  if (!plan) return [];
  const gaps = brickDetailSceneGaps(scene);
  if (gaps.length) throw new Error(`NB-FLIP brick engine cannot run scene "${scene.sceneId ?? "(unnamed)"}"'s detail: ${gaps.join("; ")}`);
  const budget = plan.budget + plan.forced.length;
  if (budget < 1) throw new Error("NB-FLIP detail engine: a budget of no tiles");
  const layout: BrickDetailLayout = { factor: plan.factor, tiles: plan.tiles, budget, slots: detailSlots(budget, plan.forced.length) };
  // The sub-scene's pools are the budget's (it boots empty, so its own rule would size them from no liquid): its K rule
  // (brickSceneSetup: the bricks the statics cut and the edit slack, at most F) then caps at the budget's F.
  const base = brickDetailSubScene(scene, plan.factor);
  const sub: SceneDescription = { ...base, fluid: { ...base.fluid, brickPools: brickDetailPools(layout, 0, plan.forced.length) } };
  const fine = brickSceneSetup(sub, values);
  if (!fine.setup || fine.gaps.length) throw new Error(`NB-FLIP detail engine: ${fine.gaps.join("; ")}`);
  // The parent's bodies are the fine engine's solids (BrickDetailBodies): a K slot a body brick, as the parent's rule
  // gives a scene with bodies and no authored K (brickSceneSetup's bodyK), so the budget's F.
  const bodies = (scene.rigidBodies?.length ?? 0) > 0;
  const pools = brickDetailPools(layout, fine.setup.capacities.k, plan.forced.length);
  const setup: BrickSceneSetup = { ...fine.setup, capacities: bodies ? { ...pools, k: pools.f } : pools };
  return [{ plan, setup, layout, low_m: brickDetailFrame(scene).low_m, farPhi_m: fluidLatticeFarPhi(sub), bodies }];
}

/** The allocator's lagged receipt: the step's candidates and active tiles (BrickDetail's idle test). */
export interface DetailAllocReceipt { readonly seq: number; readonly candidates: number; readonly active: number }
/** Receipt buffers in flight. */
const ALLOC_RECEIPTS = 4;
const ALLOC_RECEIPT_WORDS = 2;
const FULL_ORDER = ["dtlClear", "dtlReset", "dtlHeat", "dtlThreshold", "dtlMark", "dtlRing", "dtlNodes"] as const;
const IDLE_ORDER = ["dtlIdle", "dtlHeat"] as const;

/** The allocator: the mask, the slots and the parent's nodes, a pass after every parent step. */
export class BrickDetailAlloc {
  private group?: GPUBindGroup;
  private src?: GPUBuffer;
  private seq = 0;
  private readonly receipts: { buffer: GPUBuffer; busy: boolean }[] = [];
  /** The newest receipt read back (non-blocking, a step or two late). */
  receipt?: DetailAllocReceipt;
  private constructor(private readonly device: GPUDevice, private readonly parent: BrickEngine, private readonly pipelines: ReadonlyMap<string, [GPUComputePipeline, [number, number, number]]>, private readonly bindLayout: GPUBindGroupLayout, readonly state: GPUBuffer, private readonly forced: Uint32Array, private readonly forcedAt: number, private readonly metaAt: number) {
    for (let i = 0; i < ALLOC_RECEIPTS; i++) this.receipts.push({ buffer: device.createBuffer({ label: `nb-brick.detailAlloc.receipt${i}`, size: 4 * ALLOC_RECEIPT_WORDS, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), busy: false });
  }

  static async create(device: GPUDevice, parent: BrickEngine, spec: Pick<BrickDetailSpec, "plan" | "layout">): Promise<BrickDetailAlloc> {
    const forced = spec.plan.forced, o = { dt_s: parent.options.dt_s, h_m: parent.options.h_m, forced: forced.length };
    const code = brickDetailAllocWGSL(parent.layout, spec.layout, o), label = "nb-brick.detailAlloc";
    const module = device.createShaderModule({ label, code });
    const errors = (await module.getCompilationInfo()).messages.filter(m => m.type === "error");
    if (errors.length) throw new Error(`NB-FLIP detail allocator does not compile: ${errors.map(m => `${m.lineNum}:${m.linePos} ${m.message}`).join("; ")}`);
    const C = GPUShaderStage.COMPUTE;
    const layout = device.createBindGroupLayout({ label, entries: [
      ...[0, 1, 2, 3].map(binding => ({ binding, visibility: C, buffer: { type: "read-only-storage" as const } })),
      ...[4, 5, 6].map(binding => ({ binding, visibility: C, buffer: { type: "storage" as const } })),
      ...[7, 8].map(binding => ({ binding, visibility: C, buffer: { type: "read-only-storage" as const } }))] });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    const dispatches = { ...brickDetailAllocDispatches(parent.layout, spec.layout, forced.length), ...brickDetailIdleDispatches(parent.layout) };
    const pipelines = new Map(await Promise.all(Object.entries(dispatches).map(async ([entryPoint, groups]) =>
      [entryPoint, [await device.createComputePipelineAsync({ label: `${label}.${entryPoint}`, layout: pipelineLayout, compute: { module, entryPoint } }), groups]] as [string, [GPUComputePipeline, [number, number, number]]])));
    const words = brickDetailAllocWords(spec.layout, parent.layout, forced.length);
    const state = device.createBuffer({ label: `${label}.state`, size: 4 * words.words, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    return new BrickDetailAlloc(device, parent, pipelines, layout, state, forced, words.forced, brickDetailSrc(spec.layout).meta);
  }

  /** Bind the fine engine's `src` and `dir` (once, before the first encode), and write the authored tiles. */
  bind(src: GPUBuffer, dir: GPUBuffer, fine: BrickLayout) {
    const p = this.parent;
    this.src = src;
    this.group = this.device.createBindGroup({ label: "nb-brick.detailAlloc", layout: this.bindLayout, entries: [
      { binding: 0, resource: { buffer: p.buffer("set") } }, { binding: 1, resource: { buffer: p.buffer("dir") } },
      { binding: 2, resource: { buffer: p.buffer("phi") } }, { binding: 3, resource: { buffer: p.buffer("vel") } },
      { binding: 4, resource: { buffer: src } }, { binding: 5, resource: { buffer: dir } }, { binding: 6, resource: { buffer: this.state } },
      { binding: 7, resource: { buffer: p.buffer("pres") } }, { binding: 8, resource: { buffer: p.buffer("census") } }] });
    this.device.queue.writeBuffer(this.state, 4 * DETAIL_ST.DTL, new Uint32Array([fine.dir.dtl]));
    if (this.forced.length) this.device.queue.writeBuffer(this.state, 4 * this.forcedAt, new Uint32Array(this.forced));
  }

  /** The full step (the six dispatches), or the idle step (dtlIdle and dtlHeat: the candidates counted, nothing marked). */
  encode(encoder: GPUCommandEncoder, idle = false) {
    if (!this.group) throw new Error("NB-FLIP detail allocator: encoded before bind");
    const pass = encoder.beginComputePass({ label: idle ? "nb-brick.detailAlloc.idle" : "nb-brick.detailAlloc" });
    pass.setBindGroup(0, this.group);
    // dtlHeat over the parent's F list (its G1 arguments, as the live edit's restamp between steps), not its pool.
    const args = this.parent.buffer("args"), heatAt = 4 * (ARGS.PER_LIST * LIST.F_ALL + ARGS.G1);
    for (const name of idle ? IDLE_ORDER : FULL_ORDER) {
      const [pipeline, groups] = this.pipelines.get(name)!; pass.setPipeline(pipeline);
      if (name === "dtlHeat") pass.dispatchWorkgroupsIndirect(args, heatAt); else pass.dispatchWorkgroups(...groups);
    }
    pass.end();
  }

  /** Encode and submit alone, with a receipt when a buffer is free (read back without a fence). */
  submit(idle = false) {
    const enc = this.device.createCommandEncoder({ label: "nb-brick.detailAlloc" });
    this.encode(enc, idle);
    const seq = ++this.seq, r = this.receipts.find(x => !x.busy);
    if (r) {
      r.busy = true;
      enc.copyBufferToBuffer(this.state, 4 * DETAIL_ST.CAND, r.buffer, 0, 4);
      enc.copyBufferToBuffer(this.src!, 4 * (this.metaAt + DETAIL_META.ACTIVE), r.buffer, 4, 4);
    }
    this.device.queue.submit([enc.finish()]);
    if (r) r.buffer.mapAsync(GPUMapMode.READ).then(() => {
      const w = new Uint32Array(r.buffer.getMappedRange().slice(0));
      r.buffer.unmap(); r.busy = false;
      if (!this.receipt || this.receipt.seq < seq) this.receipt = { seq, candidates: w[0]!, active: w[1]! };
    }, () => { r.busy = false; });
  }

  destroy() { this.state.destroy(); for (const r of this.receipts) r.buffer.destroy(); }
}

/** What a detail engine shares with its parent's build. Not the stages: the fine engine runs all-h (fluidStages), as
 * its mask holds only tiles at the surface's deformation, where a 4h tier would own nothing and its census, coarse
 * level set and multigrid's coarse rows were a third of the fine step at a small budget. */
export interface BrickDetailBuild {
  readonly solver: PressureSolverFactory;
  readonly values: Readonly<Record<string, unknown>>;
}

/**
 * The parent's rigid bodies as the fine engine's solids, one way: the parent's rigid state, cut atlas and motor
 * records (the rigid system's buffers, bound read-only), placed by the fine lattice's own frame and h; the header the
 * parent's sync wrote for its step (the fine step follows it on the queue, after the parent's integrator, so the
 * stamp reads the poses at the step's end, as the shell reads the parent's state), with the coupling off: no couple,
 * no body rows in the fine pressure solve, no integrator. Its exchange is its own (never written with the coupling
 * off; the parent's is never bound).
 */
export class BrickDetailBodies implements BrickBodiesBinding {
  readonly exchange: GPUBuffer;
  constructor(device: GPUDevice, private readonly parent: BrickEngine, private readonly source: BrickBodiesBinding, readonly frame_m: readonly [number, number, number], readonly h_m: number) {
    this.exchange = device.createBuffer({ label: "nb-brick.detail rigid exchange (unused)", size: GPU_RIGID_EXCHANGE_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  }
  get openTop() { return this.source.openTop; }
  get density_kg_m3() { return this.source.density_kg_m3; }
  get bodies() { return this.source.bodies; }
  get cuts() { return this.source.cuts; }
  get motors() { return this.source.motors; }
  sync(_step: number): BrickBodiesHeader {
    const h = this.parent.bodiesHeader;
    if (!h) throw new Error("NB-FLIP detail engine: the parent has rigid bodies but no body header (its sync has not run)");
    return { count: h.count, flags: h.flags & ~BODY_FLAG.COUPLING, generation: h.generation, fixed: h.fixed ?? 0 };
  }
  integrate(): undefined { return undefined; }
  destroy() { this.exchange.destroy(); }
}

/** The detail engine: the fine brick engine, its allocator on the parent, and its presentation. */
export class BrickDetail {
  private constructor(readonly spec: BrickDetailSpec, readonly engine: BrickEngine, readonly alloc: BrickDetailAlloc, readonly presentation: BrickPresentation, readonly surface: BrickDetailSurface, private readonly bodies?: BrickDetailBodies) {}

  static async create(device: GPUDevice, parent: BrickEngine, spec: BrickDetailSpec, build: BrickDetailBuild): Promise<BrickDetail> {
    const s = spec.setup;
    if (Math.abs(s.dt_s - parent.options.dt_s) > 1e-12) throw new Error(`NB-FLIP detail engine: its step ${s.dt_s} s is not the parent's ${parent.options.dt_s} s`);
    const alloc = await BrickDetailAlloc.create(device, parent, spec);
    const source = parent.options.bodies;
    if (spec.bodies !== (source !== undefined)) throw new Error(`NB-FLIP detail engine: the scene ${spec.bodies ? "has" : "has no"} rigid bodies but the parent ${source ? "binds" : "binds none"}`);
    const bodies = source ? new BrickDetailBodies(device, parent, source, s.origin_m, s.h_m) : undefined;
    const engine = await BrickEngine.create(device, {
      lattice: s.lattice, ...(s.box ? { box: s.box } : {}), ...(s.openTop ? { openTop: true } : {}), ...(s.openSides ? { openSides: true } : {}),
      farPhi: s.farPhi, h_m: s.h_m, dt_s: s.dt_s, gravity_mps2: s.gravity_mps2, capacities: s.capacities, liquid: s.liquid, initial: s.initial, initialVelocity: s.initialVelocity,
      // No volume budget of its own: the fine engine's liquid is the parent's, held to it by the relaxation.
      solver: build.solver, stages: fluidStages, values: build.values, label: s.sceneId,
      fluid: { density_kg_m3: s.density_kg_m3, viscosity_Pa_s: s.viscosity_Pa_s, surfaceTension_N_m: s.surfaceTension_N_m },
      particles: { bandDepth: s.particleBandDepth },
      ...(s.staticMask ? { staticMask: s.staticMask } : {}), ...(s.staticsDeferred ? { staticsDeferred: true } : {}),
      ...(bodies ? { bodies } : {}),
      detail: spec.layout,
      primeDetail: (buffer, layout) => { alloc.bind(buffer("src"), buffer("dir"), layout); alloc.submit(); },
    });
    // The presentation's φ blocks (the presented bricks at the surface, and the coarse bricks about them) are the fine
    // engine's bricks: its F pool, never the container's surface estimate (brickPresentBlocks: 131072 blocks, 270 MB,
    // for a ×4 128³ dam, whose fine presentation peaked at 75 blocks with 464 F bricks). Past it, FAIL.PRESENT.
    const presentation = await BrickPresentation.create(engine, spec.farPhi_m, s.presentCells, undefined, undefined, undefined, detailPresentBlocks(s.capacities));
    const cells = (s.presentCells ?? s.lattice) as unknown as [number, number, number], d = spec.layout;
    const surface = await BrickDetailSurface.create(device, presentation, {
      cells, bricks: s.lattice.map(n => n >> 3) as unknown as [number, number, number], h_m: s.h_m, origin_m: spec.low_m, far_m: spec.farPhi_m,
      mask: { tiles: d.tiles, unit: 4 * d.factor, word: engine.layout.dir.dtl, budget: d.budget },
      active: { count: brickDetailSrc(d).meta + DETAIL_META.ACTIVE, keys: brickDetailSrc(d).keys },
    }, engine.buffer("dir"), engine.buffer("src"));
    return new BrickDetail(spec, engine, alloc, presentation, surface, bodies);
  }

  /** Idle: no tile on, no candidate and the fine engine empty in DETAIL_IDLE_CALM receipts running; the fine step,
   * its presentation and its mesh are skipped, the allocator measures the heat alone (BrickDetailAlloc.encode idle). */
  idle = false;
  private calm = 0;
  private seen = 0;
  private meshCleared = false;

  /** The step after the parent's: the mask and the parent's new state, then the fine step (one queue, in order); idle,
   * the heat alone. */
  advance() {
    this.watch();
    if (this.idle) { this.alloc.submit(true); return; }
    this.alloc.submit(); this.engine.advance(1);
  }

  /**
   * The idle test on the newest receipts (non-blocking, a step or two late). Enter: DETAIL_IDLE_CALM receipts running
   * with no candidate and no tile on, and the fine engine's newest receipt holding no F brick (its tiles' liquid
   * retired). Leave: the first receipt with a candidate (or a tile on), so the full step runs a step or two after the
   * heat appears and the tiles turn on then, fresh from the parent's state. Idle, the allocator leaves the mask and the
   * slot map as the last full step left them, the state the fine engine last read: the two never disagree. A tile the
   * full steps turned on after the entry's receipt (heat in the receipt's lag) holds frozen, undrawn, until the next
   * receipt shows it on and the full step resumes.
   */
  private watch() {
    const r = this.alloc.receipt;
    if (!r || r.seq === this.seen) return;
    const gap = r.seq - this.seen > 1; this.seen = r.seq;
    const quiet = r.candidates === 0 && r.active === 0;
    if (!quiet) { this.calm = 0; this.idle = false; return; }
    // Running receipts only: a step whose receipt was not taken (every buffer in flight) may have held a candidate.
    this.calm = gap ? 1 : this.calm + 1;
    const fine = this.engine.receipt;
    if (!this.idle && this.calm >= DETAIL_IDLE_CALM && fine && fine.header[H.LIVE_F] === 0) this.idle = true;
  }

  /** The live voxel edit's preflight on this engine (its own mask, the scene's patches refined): throws, changing nothing. */
  validateSolids(scene: SceneDescription) {
    const mask = this.spec.setup.staticMask;
    if (!mask) throw new Error("the detail engine was built with no static mask");
    const trial = mask.clone();
    try { trial.update(solidWorldForFluidLattice(brickDetailSubScene(scene, this.spec.plan.factor))); }
    catch (error) { throw new Error(`This voxel edit needs more of the detail engine's solid mask than it was built with (${error instanceof Error ? error.message : String(error)})`); }
    // A K slot is held by a resident brick alone (nbKTake takes it for an F slot; a leaving brick's F slot is not reused
    // in the step it gives the K slot back), so at most F cut bricks hold one at once: the edit fits when min(cut, F)
    // does. The count spans the whole fine lattice, buried bricks too, so a dig of a long channel cuts far more bricks
    // than the budget's tiles can ever make resident; its pools (brickDetailPools: K = min(the rule, F)) never run out.
    const cut = brickStaticCutBricks(trial), { k, f } = this.engine.layout.cap;
    if (Math.min(cut, f) > k) throw new Error(`This voxel edit cuts ${cut} of the detail engine's bricks, over its ${k} K slots`);
  }

  /** Fold the live voxel edit (validateSolids first) into this engine's mask and restamp what moved. */
  foldSolids(scene: SceneDescription) {
    const mask = this.spec.setup.staticMask!;
    const lo: [number, number, number] = [Infinity, Infinity, Infinity], hi: [number, number, number] = [-Infinity, -Infinity, -Infinity];
    const ranges = mask.update(solidWorldForFluidLattice(brickDetailSubScene(scene, this.spec.plan.factor)), (x, y, z) => {
      lo[0] = Math.min(lo[0], x); lo[1] = Math.min(lo[1], y); lo[2] = Math.min(lo[2], z);
      hi[0] = Math.max(hi[0], x + 1); hi[1] = Math.max(hi[1], y + 1); hi[2] = Math.max(hi[2], z + 1);
    });
    if (ranges && hi[0] > lo[0]) this.engine.restampStatics(mask.words, ranges, lo, hi);
  }

  /** The presentation's copy, then its mesh; idle, none (the mesh drawn empty once: nothing is on). */
  present(encoder: GPUCommandEncoder) {
    if (this.idle) { if (!this.meshCleared) { this.surface.clear(encoder); this.meshCleared = true; } return; }
    this.meshCleared = false;
    this.presentation.encode(encoder); this.surface.encode(encoder);
  }

  destroy() { this.surface.destroy(); this.presentation.destroy(); this.engine.destroy(); this.alloc.destroy(); this.bodies?.destroy(); }
}
