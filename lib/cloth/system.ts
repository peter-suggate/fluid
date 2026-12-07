import { clothExecutionSettings } from './execution-settings';
import type { OgcCandidateCacheOptions } from './contact/candidate-cache-wgsl';
/**
 * The scene's cloth system: every `SceneDescription.cloth` document runs in
 * its own Tier A `ClothGPUSolver`, one implicit step of `CLOTH_SCENE_STEP_S`
 * per scene-clock tick. There are no substeps; K is the only budget.
 *
 * In a dry scene the cloth owns the clock: each advance the renderer owes
 * steps every document once and moves `info.submittedTime_s` one tick. Beside
 * a fluid solver the cloth follows the fluid's submitted time, stepping
 * whole ticks to catch up (at most `CLOTH_CATCH_UP_STEPS` per advance).
 *
 * The renderer draws the solver's buffers in place. The pose is read back
 * only when something asks for it (`readPose`: a press that picks, an edit,
 * a capture), never on the step cadence; every few steps only the 4-byte
 * status words (the solver's and the contact detector's) are copied back,
 * so a non-finite step or a contact failure halts the scene. A failing status
 * word, a pending solid (`ClothDocument.pendingSolids`) the scene does not
 * declare as its moving solid, a solid world contact cannot follow or a
 * document the system cannot run halts the scene with an explicit
 * `SimulationFailure`.
 *
 * Every document runs with lane C2's OGC contact (`scene-contact.ts`): self
 * contact and the scene's solids, as one static field per solid world and
 * cloth frame, built at setup and on solid edits, never in a step. The
 * scene's moving solid (at most one rigid body with a prescribed pose track)
 * is baked once in its body frame; each frame uploads its poses at the
 * frame's step boundaries before the steps are encoded (an input upload, no
 * readback).
 *
 * An edited document (a cut, an undo) is rebuilt in place of the live one,
 * from the pose and solver state the edit carries; the clock waits for it.
 */
import type { GPUSolverInstance } from '../core/method-contract';
import type { RigidBodyDescription, SceneDescription } from '../core/model';
import type { SimulationFailure } from '../core/simulation-failure';
import { clothDocumentsKey } from './content-stamp';
import { ClothGPUSolver, type ClothContactLinAB, type ClothGPUState } from './gpu-solver';
import { CLOTH_BINDING, CLOTH_STATE, CLOTH_STATUS, CLOTH_STATUS_WORDS } from './gpu-solver-wgsl';
import { OgcContactDetector, ogcBatchable, type OgcCarriedState } from './contact/ogc-detector';
import type { ClothSolidField } from './contact/solid-field';
import { buildClothSolverModel, type ClothInitialGuess } from './oracle';
import type { ClothRenderSource } from './render';
import { CLOTH_BODY_POSES_PER_FRAME, CLOTH_CONTACT_FAILING, CLOTH_CONTACT_STATUS_OFFSET, CLOTH_SCENE_CONTACT, buildClothBodyField, buildClothSceneField, clothBodyPoses, clothContactFieldKey,
  clothContactRadius, clothContactStiffness, clothSceneMovingSolids, createClothSceneContact } from './scene-contact';
import { ICLOTH_FAILING, IClothCollision } from './icloth/icloth';
import { sceneClothSurface } from './scene-geometry';
import { prepareClothTopology } from './topology';
import type { ClothContactStateData, ClothDocument, ClothGrab, ClothSurfacePublication, ClothVector } from './types';
import { CLOTH_NEWTON_SCENE_DEFAULTS } from './newton-defaults';
import { ClothFrameTimer, ClothStagePasses, type ClothConvergence, type ClothDocumentFacts, type ClothPerformanceSample } from './stage-timing';
import { usePerformanceInstrumentationStore } from '../core/stores/performance-instrumentation-store';
import { fluidStepResult, type FluidStepRequest, type FluidStepResult } from '../interaction/runtime/physics';
import type { FluidExchange } from '../interaction/contracts';
import { addClothReactions, clothCoupled, clothCouplingTerms, clothSampledSlots, clothStepFrames, type ClothCouplingTerms } from './coupling';
import { ensureClothContactFieldBakes } from './contact-field-bake';
import { ClothFluidSampler, clothFluidSource } from './fluid-sample';
import type { ClothFrameReaction } from './gpu-solver';
import { CLOTH_BATCH_SLOTS, ClothBatch, ClothBatchMismatchError, type ClothBatchSlot } from './batch';

/** One implicit cloth step per 1/60 s frame. */
export const CLOTH_SCENE_STEP_S = 1 / 60;
/** Most steps a lagging document takes in one advance beside a fluid solver. */
export const CLOTH_CATCH_UP_STEPS = 4;
if (CLOTH_CATCH_UP_STEPS + 1 > CLOTH_BODY_POSES_PER_FRAME) throw new Error('A frame of cloth steps needs more moving-solid poses than the detector is authored for');
/** Steps between status-word reads (the non-finite watchdog; never the pose). */
export const CLOTH_STATUS_INTERVAL_STEPS = 4;
/** Least time between stage-timed frames (`ClothSystem.timing`): each costs a pass per stage change and a readback. */
export const CLOTH_TIMING_INTERVAL_MS = 250;
export { CLOTH_NEWTON_SCENE_DEFAULTS } from './newton-defaults';

let systemGenerations = 0, renderRevisions = 0;

/** The detector's carried state in world metres, as a pose's solver state saves it. */
function clothContactStateData(state: OgcCarriedState, origin: ClothVector): ClothContactStateData {
  const reference = Array.from(state.reference, (q, i) => (i & 3) === 3 ? q : q + origin[i & 3]!);
  return { reference, held: Array.from(state.held), ...(state.heldStart ? { heldStart: state.heldStart } : {}) };
}

/** A saved carried state in the detector's cloth frame at `origin`; one for another vertex count fails explicitly. */
function ogcCarriedState(data: ClothContactStateData, origin: ClothVector, vertexCount: number): OgcCarriedState {
  if (data.reference.length !== 4 * vertexCount || data.held.length !== vertexCount)
    throw new Error(`Cloth contact state covers ${data.held.length} vertices, the document has ${vertexCount}`);
  return { reference: Float32Array.from(data.reference, (q, i) => (i & 3) === 3 ? q : q - origin[i & 3]!), held: Uint32Array.from(data.held), ...(data.heldStart ? { heldStart: data.heldStart } : {}) };
}
const align = (n: number, a: number) => Math.ceil(n / a) * a;
/** A document's content apart from its execution settings (the Cloth card's tuning knobs). */
const documentKeyBesidesTuning = (document: ClothDocument) =>
  clothDocumentsKey([{ ...document, solver: { ...document.solver, newton: undefined, optimizations: undefined, contactBroadphase: undefined, contactVertexEvaluation: undefined, contactConflictReuse: undefined, lazyLineSearch: undefined, contactEdgeEvaluation: undefined, contactBvhLeafSize: undefined, contactSeparationCulling: undefined, multigrid: undefined, method: undefined, icloth: undefined } }]);

/** Asynchronous copy of the status words and, on request, the full dynamic state (pose, BDF2 history, duals, clock); one map in flight. */
class PoseMirror {
  private readonly staging: GPUBuffer;
  private readonly statusStaging: GPUBuffer;
  /** Staging offsets of the solver's state ranges, then the status words. */
  private readonly offsets: number[];
  busy = false;
  statusBusy = false;
  constructor(device: GPUDevice, private readonly solver: ClothGPUSolver, label: string, private readonly contact?: OgcContactDetector, private readonly icloth?: IClothCollision) {
    let at = 0;
    this.offsets = [...solver.stateRanges(), { size: 4 * CLOTH_STATUS_WORDS }].map(r => { const o = at; at += align(Math.max(r.size, 4), 256); return o; });
    this.staging = device.createBuffer({ label: `${label} pose mirror`, size: at, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    this.statusStaging = device.createBuffer({ label: `${label} status mirror`, size: 4 * CLOTH_STATUS_WORDS + 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  }
  encode(encoder: GPUCommandEncoder): boolean {
    if (this.busy) return false;
    this.solver.stateRanges().forEach((r, k) => { if (r.size) encoder.copyBufferToBuffer(r.buffer, r.offset, this.staging, this.offsets[k]!, r.size); });
    encoder.copyBufferToBuffer(this.solver.status, this.solver.statusOffset, this.staging, this.offsets.at(-1)!, 4 * CLOTH_STATUS_WORDS);
    this.busy = true;
    return true;
  }
  /** After the encoder holding `encode` is submitted. */
  async read(): Promise<{ state: ClothGPUState; status: number }> {
    try {
      await this.staging.mapAsync(GPUMapMode.READ);
      const all = this.staging.getMappedRange(), ranges = this.solver.stateRanges(), o = this.offsets;
      const state = this.solver.decodeState(ranges.map((r, k) => all.slice(o[k]!, o[k]! + r.size)));
      const status = new Uint32Array(all.slice(o.at(-1)!, o.at(-1)! + 4))[0]!;
      this.staging.unmap();
      return { state, status };
    } finally { this.busy = false; }
  }
  encodeStatus(encoder: GPUCommandEncoder): boolean {
    if (this.statusBusy) return false;
    encoder.copyBufferToBuffer(this.solver.status, this.solver.statusOffset, this.statusStaging, 0, 4 * CLOTH_STATUS_WORDS);
    if (this.contact) encoder.copyBufferToBuffer(this.contact.counters, this.contact.countersOffset + CLOTH_CONTACT_STATUS_OFFSET, this.statusStaging, 4 * CLOTH_STATUS_WORDS, 4);
    // I-Cloth's status word heads its constraint buffer.
    if (this.icloth) encoder.copyBufferToBuffer(this.icloth.cons, 0, this.statusStaging, 4 * CLOTH_STATUS_WORDS, 4);
    this.statusBusy = true;
    return true;
  }
  /** After the encoder holding `encodeStatus` is submitted: the solver's status word and the detector's (0 without contact). */
  async readStatus(): Promise<{ solver: number; contact: number; icloth: number }> {
    try {
      await this.statusStaging.mapAsync(GPUMapMode.READ);
      const words = new Uint32Array(this.statusStaging.getMappedRange().slice(0));
      this.statusStaging.unmap();
      return { solver: words[0]!, contact: this.contact ? words[CLOTH_STATUS_WORDS]! : 0, icloth: this.icloth ? words[CLOTH_STATUS_WORDS]! : 0 };
    } finally { this.statusBusy = false; }
  }
  destroy(): void { this.staging.destroy(); this.statusStaging.destroy(); }
}

interface Entry {
  readonly document: ClothDocument;
  /** The document and the scene's moving solid it was built against (`entryKey`). */
  readonly key: string;
  /** The document alone (`clothDocumentsKey`): equal across an edit of the moving solid only. */
  readonly documentKey: string;
  readonly solver: ClothGPUSolver;
  readonly mirror: PoseMirror;
  /** Method 'newton': the contact detector and the static field it holds (`fieldKey` names the solid world and frame it was built for). */
  readonly contact?: OgcContactDetector;
  /** Method 'icloth': I-Cloth's collision stage, which holds the same fields. */
  readonly icloth?: IClothCollision;
  field: ClothSolidField;
  fieldKey: string;
  /** The scene's moving solid, whose body-frame field the detector holds. */
  readonly body?: RigidBodyDescription;
  readonly origin: ClothVector;
  readonly revision: number;
  readonly topologyRevision: number;
  steps: number;
  sinceStatus: number;
  publication: ClothSurfacePublication;
  inflight?: Promise<void>;
  /** Batched (batch.ts): the document's slot; it steps with its batch's other live members, one launch for all. */
  readonly batch?: ClothBatchSlot;
  /** In an interactive scene: the external terms (coupling.ts), the frame table's readback, the water sampler. */
  readonly coupling?: { readonly terms: ClothCouplingTerms; readonly staging: GPUBuffer; sampler?: ClothFluidSampler };
}

export interface ClothSystemOptions {
  readonly label?: string;
  /** A/B and tests only, method 'icloth': drop its proximity records or its collision rounds (IClothConfig). */
  readonly iclothStages?: { readonly proximity?: boolean; readonly collisions?: boolean };
  /** Apply the live viewport optimization defaults; reference harnesses leave this false. */
  readonly liveOptimizations?: boolean;
  /** Steps between status-word reads; default `CLOTH_STATUS_INTERVAL_STEPS`. */
  readonly statusInterval?: number;
  /**
   * The contact detector's locality switch for every document (OgcContactConfig.locality; default the detector's,
   * OGC_LOCALITY_DEFAULT "topology+geometry"; "off" is the A/B baseline). An unknown value fails when the detector is built.
   */
  readonly contactLocality?: string;
  /** Experimental per-step candidate reuse. */
  readonly contactCandidateCache?: OgcCandidateCacheOptions;
  readonly multigrid?: boolean;
  readonly multigridAggregateSize?: number;
  readonly multigridFusedRows?: number;
  readonly contactSeparationCulling?: boolean;
  readonly contactBroadphase?: "grid" | "bvh";
  readonly contactBvhLeafSize?: number;
  readonly contactUniqueEdgePairs?: boolean;
  readonly contactBvhEdgePruning?: boolean;
  readonly contactEdgeStageCapacity?: number;
  readonly contactEdgeStageWorkgroupSize?: 32 | 64 | 128 | 256;
  readonly contactEdgeStageBlockSize?: 1 | 4 | 16;
  readonly contactEdgeStagePacket?: boolean;
  readonly contactConflictWitnesses?: boolean;
  readonly contactConflictWitnessSolids?: boolean;
  /** Contact list storage only; never truncates an overflowing list silently. */
  readonly contactEntryCapacity?: number;
  readonly contactMandatoryRedoCap?: number;
  readonly contactMacroCacheCapacity?: number;
  readonly contactMacroSpecialize?: boolean;
  readonly contactBvhVerify?: boolean;
  readonly contactMacroWholeStep?: boolean;
  readonly contactMacroSampleGeometry?: boolean;
  readonly contactDatPathEarlyExit?: boolean;
  readonly contactPairGeometryBuckets?: number;
  readonly contactPairDecisions?: boolean;
  readonly contactVertexStage?: boolean;
  readonly contactVertexStagePacket?: boolean;
  readonly lazyLineSearch?: 1 | 2;
  /** Newton's starting iterate (ClothGPUSolverOptions.initialGuess); default 'inertial'. */
  readonly initialGuess?: ClothInitialGuess;
  /**
   * The contact DAT's prediction: the inertial target ("target", default) or the solver's guess ("guess"). Not a live
   * default: with the adaptive guess the rotating sphere's whole run (ticks 20-231) was no faster and ended with 80 edges
   * past the strain limit (max 15.7%) against 1 (10.3%), though single steps from a checkpoint looked better.
   */
  readonly contactPrediction?: 'target' | 'guess' | 'none';
  /** OgcContactConfig.failSafeMemory (steps); default from clothExecutionSettings (7 live, 0 reference). */
  readonly contactFailSafeMemory?: number;
  /** Benchmark A/B only: the compiled contact linearization's pieces (ClothGPUSolverOptions.contactLinearizationAB). */
  readonly contactLinearizationAB?: ClothContactLinAB;
  /**
   * Exact batching (batch.ts). Every Newton document that takes the batched form (not multigrid, not the per-query
   * candidate cache, not the lean contact experiments) runs the batched shaders, alone in a batch of one or with the
   * other documents of its structure (`clothBatchKey`), whose steps then share every launch; its results are the same
   * either way. 'auto' (default) groups documents of one structure; 'off' gives each its own batch of one (A/B). A
   * document whose compiled configuration still differs from its batch's runs in a batch of its own.
   */
  readonly batching?: 'auto' | 'off';
}

/**
 * The structure documents must share to be batched: everything the compiled solver and detector are built from apart
 * from positions and frames (settings, materials, scripts, topology, attachment layout). Documents with the same key
 * are built into one batch; a remaining difference (a solid field of another size) is found when the document's
 * buffers or kernels are made (ClothBatchMismatchError) and that document then runs in a batch of its own.
 */
export function clothBatchKey(document: ClothDocument): string {
  const data = document.geometry.kind === 'inline' ? document.geometry.data : undefined;
  // Bodies by first occurrence: two ships' sails share a layout though they ride different hulls.
  const bodies = [...new Set((document.attachments ?? []).map(a => a.body))];
  return JSON.stringify({ solver: document.solver ?? null, materials: document.materials, scripts: document.scripts ?? [],
    attachments: (document.attachments ?? []).map(a => [bodies.indexOf(a.body), a.radius_m, a.weight ?? 1]), pendingSolids: (document.pendingSolids ?? []).length,
    vertices: data ? data.restPositions_m.length / 3 : -1, triangles: data ? Array.from(data.triangles) : [], triangleMaterials: data?.triangleMaterials ? Array.from(data.triangleMaterials) : [],
    seams: data ? JSON.stringify({ ...data, restPositions_m: undefined, initialPositions_m: undefined, initialVelocities_m_s: undefined, solverState: undefined, triangles: undefined, triangleMaterials: undefined }) : '' });
}

export class ClothSystem {
  readonly generation = ++systemGenerations;
  failure?: SimulationFailure;
  /** Reported (not failing) status bits, by name, with the scene time a status read first showed each: the
   * detector's roundCap and envelopeCap (it took its authored cap), so the scene's diagnostics show them. */
  readonly notes = new Map<string, number>();
  private readonly entries = new Map<string, Entry>();
  /** The batches documents of each structure (`clothBatchKey`) join while one has a free slot ('auto'). */
  private readonly batches = new Map<string, ClothBatch[]>();
  private readonly building = new Map<string, { key: string; ready: Promise<void> }>();
  private readonly statusInterval: number;
  private poseRead?: Promise<void>;
  /** A solid edit's field rebuild; the clock waits for it. */
  private solidUpdate?: Promise<void>;
  private solidVoxels: SceneDescription['solidVoxels'];
  /** Body-frame fields of moving solids, by body, shape and band: baked once, kept across cloth rebuilds. */
  private readonly bodyFields = new Map<string, ClothSolidField>();
  /** The held mouse grab: its press id and the entry it holds (none: that press was refused). */
  private grab?: { readonly id: number; readonly entry?: Entry };
  private destroyed = false;
  /**
   * Stage timing (the Cloth card): while on, a frame at most every `CLOTH_TIMING_INTERVAL_MS` is encoded one pass per
   * stage with pass timestamps, and its stage totals and last-step convergence land in `performance`. Measurement only.
   */
  timing = false;
  /** The newest stage-timed frame. */
  performance?: ClothPerformanceSample;
  private timingPending = false;
  private lastTimingAt_ms = -Infinity;
  private timingSamples = 0;

  private constructor(private readonly device: GPUDevice, private scene: SceneDescription, private readonly options: ClothSystemOptions) {
    this.statusInterval = options.statusInterval ?? CLOTH_STATUS_INTERVAL_STEPS;
    this.solidVoxels = scene.solidVoxels;
  }

  static async create(device: GPUDevice, scene: SceneDescription, options: ClothSystemOptions = {}): Promise<ClothSystem> {
    const system = new ClothSystem(device, scene, options);
    // 'auto': one batch per structure, with a spare slot for an edited document's rebuild (build makes more as needed).
    const counts = new Map<string, number>();
    if ((options.batching ?? 'auto') === 'auto') for (const d of scene.cloth ?? []) {
      if (!system.batchable(d)) continue;
      const key = clothBatchKey(d);
      counts.set(key, (counts.get(key) ?? 0) + 1);
    }
    for (const [key, n] of counts) system.batches.set(key, [new ClothBatch(device, Math.min(n + 1, CLOTH_BATCH_SLOTS), `${options.label ?? 'Cloth'} batch`)]);
    let entries: Entry[];
    try { entries = await Promise.all((scene.cloth ?? []).map(d => system.build(d, sceneClothSurface(scene, d.id)?.topologyRevision ?? 0))); }
    catch (error) { system.destroy(); throw error; }
    for (const e of entries) { system.entries.set(e.document.id, e); system.install(e); }
    return system;
  }

  /** Scene time every document has reached. */
  get time_s(): number {
    let t = Infinity;
    for (const e of this.entries.values()) t = Math.min(t, this.entryTime(e));
    return Number.isFinite(t) ? t : 0;
  }
  /** A document is being rebuilt after an edit; the clock waits for it. */
  get pending(): boolean { return this.building.size > 0 || !!this.solidUpdate; }

  /** The poses `readPose` last accepted, for picking, cuts and history; a document being rebuilt is left out. */
  get surfaces(): ClothSurfacePublication[] {
    return [...this.entries.values()].filter(e => !this.building.has(e.document.id)).map(e => e.publication);
  }

  get renderSources(): ClothRenderSource[] {
    return [...this.entries.values()].map(e => ({ document: e.document, positions: e.solver.positionsBinding, normals: e.solver.normals,
      triangles: e.solver.triangles, triangleCount: e.solver.T, origin_m: e.origin, revision: e.revision, tick: this.tick(e) }));
  }

  /** The live solver of a document (harnesses and diagnostics). */
  solverFor(documentId: string): ClothGPUSolver | undefined { return this.entries.get(documentId)?.solver; }
  /** The live contact detector of a document (harnesses and diagnostics). */
  contactFor(documentId: string): OgcContactDetector | undefined { return this.entries.get(documentId)?.contact; }
  /** The live I-Cloth collision stage of a document running method 'icloth' (harnesses and diagnostics). */
  iclothFor(documentId: string): IClothCollision | undefined { return this.entries.get(documentId)?.icloth; }

  private entryTime(e: Entry): number { return e.solver.startTime_s + e.steps * CLOTH_SCENE_STEP_S; }
  private tick(e: Entry): number { return Math.round(this.entryTime(e) / CLOTH_SCENE_STEP_S); }

  /** The field for a frame: a live entry's when it matches (a cut keeps its frame), else built now (seconds of CPU for a large scene). */
  private fieldFor(origin: ClothVector, r: number, solidFriction?: number): { field: ClothSolidField; fieldKey: string } {
    const fieldKey = clothContactFieldKey(this.scene, origin, r, solidFriction);
    for (const e of this.entries.values()) if (e.fieldKey === fieldKey) return { field: e.field, fieldKey };
    return { field: buildClothSceneField(this.scene, origin, r, solidFriction), fieldKey };
  }

  /** What an entry is built from: the document, and the scene's moving solid (its shape, cuts, friction and track). */
  private entryKey(document: ClothDocument): string {
    return JSON.stringify([clothDocumentsKey([document]), clothSceneMovingSolids(this.scene)[0] ?? null]);
  }

  /**
   * Build a document's entry. `start` (an edit of the moving solid only) starts it from that accepted pose, with
   * its BDF2 history, duals and clock, instead of the document's initial state.
   */
  private async build(document: ClothDocument, topologyRevision: number, frame?: ClothVector, start?: ClothSurfacePublication, alone = false): Promise<Entry> {
    const settings = document.solver ?? {};
    if (document.geometry.kind !== 'inline') throw new Error(`Cloth document '${document.id}' has an unsupported geometry kind`);
    const data = document.geometry.data, topology = prepareClothTopology(data, document.materials);
    const model = buildClothSolverModel(topology, document.materials, document.scripts ?? []);
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    data.restPositions_m.forEach((v, i) => { lo[i % 3] = Math.min(lo[i % 3]!, v); hi[i % 3] = Math.max(hi[i % 3]!, v); });
    // A rebuilt document keeps its frame, so its contact field is reused.
    const origin = frame ?? [0, 1, 2].map(a => (lo[a]! + hi[a]!) / 2) as unknown as ClothVector;
    const g = this.scene.fluid.gravity_m_s2, gravity: [number, number, number] = [g.x, g.y, g.z], label = `${this.options.label ?? 'Cloth'} ${document.id}`;
    const r = clothContactRadius(document), { field, fieldKey } = this.fieldFor(origin, r, settings.solidFriction);
    const body = clothSceneMovingSolids(this.scene)[0];
    let bodyField: ClothSolidField | undefined;
    if (body) {
      const key = JSON.stringify([body.id, body.shape, body.dimensions_m, body.friction, body.cuts ?? [], r]);
      bodyField = this.bodyFields.get(key) ?? buildClothBodyField(this.scene, body, r);
      this.bodyFields.set(key, bodyField);
    }
    const execution = clothExecutionSettings(settings, this.options.liveOptimizations);
    const newton = execution.newton;
    const method: string = execution.method;
    if (method !== 'newton' && method !== 'icloth') throw new Error(`Cloth document '${document.id}' names an unknown cloth method '${method}'`);
    // In an interactive scene: attachments to the world's bodies, contact with them and the water's drag (coupling.ts).
    const terms = clothCoupled(document, this.scene) ? clothCouplingTerms(document, this.scene, model.topology.groups) : undefined;
    if (terms && method === 'icloth') throw new Error(`Cloth document '${document.id}': method 'icloth' does not take the interactive world's bodies or water (use method 'newton')`);
    if (method === 'icloth') return this.buildICloth(document, topologyRevision, origin, model, field, fieldKey, body, bodyField, gravity, label, start);
    const candidateCache = this.options.contactCandidateCache ?? (this.options.contactBroadphase === undefined ? execution.candidateCache : undefined);
    const useExecutionEdges = this.options.contactBroadphase === undefined && !candidateCache && this.options.contactUniqueEdgePairs !== false;
    const stageCapacity = this.options.contactEdgeStageCapacity ?? (useExecutionEdges ? execution.edgeStageCapacity : undefined);
    const packet = this.options.contactEdgeStagePacket ?? (useExecutionEdges && !!stageCapacity && execution.edgeStagePacket && this.device.features.has('subgroups'));
    const vertexStage=this.options.contactVertexStage ?? (useExecutionEdges && !!stageCapacity && execution.vertexStage);
    const vertexPacket=this.options.contactVertexStagePacket ?? (vertexStage && execution.vertexStagePacket && this.device.features.has('subgroups'));
    const witnesses=this.options.contactConflictWitnesses ?? execution.conflictWitnesses;
    const solidWitnesses=this.options.contactConflictWitnessSolids ?? (witnesses && execution.solidWitnesses);
    const prediction = this.options.contactPrediction ?? 'target';
    // The document's buffers are a slot of a batch's: one of its structure with a free slot, or a batch of its own.
    const slot = this.batchable(document) ? this.reserveSlot(document, alone) : undefined;
    const contact = await createClothSceneContact(this.device, model, document, origin, field,
      CLOTH_SCENE_STEP_S, gravity, bodyField, true, this.options.contactLocality, candidateCache,
      this.options.contactSeparationCulling ?? execution.separationCulling,
      this.options.contactBroadphase ?? (candidateCache ? 'grid' : execution.contactBroadphase),
      this.options.contactBvhLeafSize ?? execution.bvhLeafSize,
      this.options.contactUniqueEdgePairs ?? execution.uniqueEdgePairs,
      this.options.contactBvhEdgePruning ?? (useExecutionEdges ? execution.bvhEdgePruning : false),
      stageCapacity, this.options.contactEdgeStageWorkgroupSize,
      this.options.contactEdgeStageBlockSize ?? (packet ? execution.edgeStageBlockSize : 1), packet, witnesses, vertexStage, vertexPacket, solidWitnesses,
      this.options.contactEntryCapacity ?? execution.contactEntryCapacity,
      this.options.contactMandatoryRedoCap ?? execution.mandatoryRedoCap,
      this.options.contactMacroCacheCapacity ?? (this.options.contactBroadphase === undefined && !candidateCache ? execution.macroCacheCapacity : undefined),
      this.options.contactMacroSpecialize, this.options.contactBvhVerify, this.options.contactMacroWholeStep, this.options.contactMacroSampleGeometry, this.options.contactDatPathEarlyExit, this.options.contactPairGeometryBuckets, this.options.contactPairDecisions, prediction,
      this.options.contactFailSafeMemory ?? execution.failSafeMemory, slot).catch((error: unknown) => {
      if (slot) slot.batch.release(slot.slot);
      // A structure the batch's buffers do not match after all (a solid field of another size): a batch of its own.
      if (slot && error instanceof ClothBatchMismatchError && !alone) return undefined;
      throw error;
    });
    if (!contact) return this.build(document, topologyRevision, frame, start, true);
    if (slot) {
      try { return await this.buildSolver(document, topologyRevision, origin, model, field, fieldKey, body, bodyField, gravity, label, execution, terms, r, prediction, contact, start, slot); }
      catch (error) {
        slot.batch.release(slot.slot);
        // A structure the batch's compiled configuration does not match after all: a batch of its own.
        if (error instanceof ClothBatchMismatchError && !alone) return this.build(document, topologyRevision, frame, start, true);
        throw error;
      }
    }
    return this.buildSolver(document, topologyRevision, origin, model, field, fieldKey, body, bodyField, gravity, label, execution, terms, r, prediction, contact, start);
  }

  /** Whether a document runs the batched form (batch.ts): a Newton document without multigrid, the per-query candidate
   * cache or the lean contact experiments. Any other runs the solver's own unbatched form. */
  private batchable(document: ClothDocument): boolean {
    const execution = clothExecutionSettings(document.solver ?? {}, this.options.liveOptimizations);
    if (execution.method !== 'newton' || (this.options.multigrid ?? execution.multigrid)) return false;
    const candidateCache = this.options.contactCandidateCache ?? (this.options.contactBroadphase === undefined ? execution.candidateCache : undefined);
    return ogcBatchable(!!candidateCache);
  }

  /** A slot for `document`: in a batch of its structure with a free one ('auto'), else in a new batch ('auto': with a
   * spare slot for a rebuild; 'off' or `alone`: a batch of one). */
  private reserveSlot(document: ClothDocument, alone: boolean): ClothBatchSlot {
    const label = `${this.options.label ?? 'Cloth'} batch`;
    if (alone || this.options.batching === 'off') return new ClothBatch(this.device, 1, label).reserve()!;
    const key = clothBatchKey(document), list = (this.batches.get(key) ?? []).filter(b => !b.destroyed);
    this.batches.set(key, list);
    for (const b of list) { const slot = b.reserve(); if (slot) return slot; }
    const batch = new ClothBatch(this.device, 2, label);
    list.push(batch);
    return batch.reserve()!;
  }

  /** The solver around a built detector (`build`), bound to it, and the entry. */
  private async buildSolver(document: ClothDocument, topologyRevision: number, origin: ClothVector, model: ReturnType<typeof buildClothSolverModel>, field: ClothSolidField, fieldKey: string,
    body: RigidBodyDescription | undefined, bodyField: ClothSolidField | undefined, gravity: [number, number, number], label: string, execution: ReturnType<typeof clothExecutionSettings>,
    terms: ClothCouplingTerms | undefined, r: number, prediction: 'target' | 'guess' | 'none', contact: OgcContactDetector, start?: ClothSurfacePublication, slot?: ClothBatchSlot): Promise<Entry> {
    const settings = document.solver ?? {}, data = document.geometry.kind === 'inline' ? document.geometry.data : undefined;
    if (!data) throw new Error(`Cloth document '${document.id}' has an unsupported geometry kind`);
    const newton = execution.newton;
    const hooks = contact.stepHooks;
    const sampledSlots = terms ? clothSampledSlots(this.scene, terms.bodies) : [];
    let solver: ClothGPUSolver;
    try {
      // The contacted bodies' baked contact fields load before the document attaches (contact-field-bake.ts): until
      // then the document waits (pending), never runs without its contact.
      if (sampledSlots.length) await ensureClothContactFieldBakes(sampledSlots);
      solver = await ClothGPUSolver.create(this.device, model, {
        origin_m: origin, dt_s: CLOTH_SCENE_STEP_S, gravity_m_s2: gravity,
        lazyLineSearch: this.options.lazyLineSearch ?? (execution.lazyLineSearch ? 1 : undefined), integrator: settings.integrator ?? 'bdf2', newton, multigrid: this.options.multigrid ?? execution.multigrid, multigridAggregateSize: this.options.multigridAggregateSize, multigridFusedRows: this.options.multigridFusedRows,
        // Newton starts at the inertial target y, the centre of contact's "target" certificates (free cloth needs no cut).
        initialGuess: this.options.initialGuess ?? 'inertial',
        positions_m: start?.positions_m ?? data.initialPositions_m, velocities_m_s: start ? start.velocities_m_s : data.initialVelocities_m_s,
        solverState: start ? start.solverState : data.solverState, label,
        // Contact pairs are global terms of H and g, the filter bounds each direction, re-detection runs between iterations.
        contact: { ...contact.solverContact(CLOTH_BINDING.contact, true), alpha: contact.alpha, state: contact.contactState },
        hooks: { afterFrame: hooks.afterFrame, filter: hooks.filter, afterNewtonStep: hooks.afterNewtonStep, beforeFinish: hooks.beforeFinish, stepEnd: hooks.stepEnd },
        ...(this.options.contactLinearizationAB ? { contactLinearizationAB: this.options.contactLinearizationAB } : {}),
        // The world's bodies meet the cloth at the scene contact's radius and stiffness.
        ...(terms ? { external: { kc_N_m: clothContactStiffness(document).kc_N_m, radius_m: r, sampledSlots } } : {}),
        ...(slot ? { batch: slot } : {}),
      });
      if (terms) solver.setExternalVertices(terms.vertices);
      const inputs = { positions: solver.positionsBinding, velocities: solver.velocities, stepStart: solver.stepStart, ...(prediction === 'target' ? { target: solver.inertialTarget } : {}), direction: solver.newtonDirection, control: solver.newtonControl };
      if (slot) await contact.bindBatched(inputs, solver.batchStrides!); else contact.bind(inputs);
      contact.setSolidField(field);
      if (bodyField) contact.setBodyField(bodyField);
      // The detector continues from the state carried with the pose (an undo, a load, a moving solid's edit).
      const carried = (start ? start.solverState : data.solverState)?.contact;
      if (carried) contact.writeCarriedState(ogcCarriedState(carried, origin, model.topology.vertexCount));
    } catch (error) { contact.destroy(); throw error; }
    const positions = Float64Array.from(start?.positions_m ?? data.initialPositions_m ?? data.restPositions_m);
    const velocities = start ? start.velocities_m_s : data.initialVelocities_m_s, solverState = start ? start.solverState : data.solverState;
    const coupling = terms ? { terms, staging: this.device.createBuffer({ label: `${label} frame reactions`, size: solver.frameTableBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }) } : undefined;
    const entry: Entry = { document, key: this.entryKey(document), documentKey: clothDocumentsKey([document]), solver, mirror: new PoseMirror(this.device, solver, label, contact), contact, field, fieldKey, body, origin,
      revision: ++renderRevisions, topologyRevision, steps: 0, sinceStatus: 0, ...(coupling ? { coupling } : {}), ...(slot ? { batch: slot } : {}),
      publication: { documentId: document.id, topology: data, positions_m: positions,
        ...(velocities ? { velocities_m_s: Float64Array.from(velocities) } : {}),
        ...(solverState ? { solverState } : {}),
        generation: this.generation, tick: 0, topologyRevision, time_s: solver.startTime_s } };
    entry.publication = { ...entry.publication, tick: this.tick(entry) };
    return entry;
  }

  /**
   * Method 'icloth' (lib/cloth/icloth): the same solver taking one implicit Euler step with I-Cloth's proximity terms
   * in the Newton system and no OGC contact, then the collision rounds in its beforeFinish hook. Nothing of the stage
   * is carried between steps, so the entry starts from a pose alone (a method switch rebuilds from the live pose).
   */
  private async buildICloth(document: ClothDocument, topologyRevision: number, origin: ClothVector, model: ReturnType<typeof buildClothSolverModel>, field: ClothSolidField, fieldKey: string,
    body: RigidBodyDescription | undefined, bodyField: ClothSolidField | undefined, gravity: [number, number, number], label: string, start?: ClothSurfacePublication): Promise<Entry> {
    const settings = document.solver ?? {}, data = document.geometry.data;
    if (data === undefined || document.geometry.kind !== 'inline') throw new Error(`Cloth document '${document.id}' has an unsupported geometry kind`);
    const execution = clothExecutionSettings(settings, this.options.liveOptimizations);
    if (execution.newton.trustRegion === 'hybrid') throw new Error(`Cloth document '${document.id}': method 'icloth' takes the line-search Newton (newton.trustRegion 'hybrid' is unsupported)`);
    // The proximity terms need neither the compiled OGC linearization nor its active set.
    const { contactLinearization: _lin, contactLinearizationRecords: _records, ...newton } = execution.newton;
    const icloth = await IClothCollision.create(this.device, model.topology, {
      r: clothContactRadius(document), kc: clothContactStiffness(document).kc_N_m, selfFriction: settings.selfFriction ?? 0, dt_s: CLOTH_SCENE_STEP_S,
      epsV_m_s: CLOTH_SCENE_CONTACT.epsV_m_s, rounds: execution.icloth.rounds, impactIterations: execution.icloth.impactIterations,
      stepsPerFrame: CLOTH_BODY_POSES_PER_FRAME - 1, body: !!body, label: `icloth ${document.id}`,
      ...(this.options.iclothStages ?? {}) });
    let solver: ClothGPUSolver;
    try {
      const hooks = icloth.stepHooks;
      solver = await ClothGPUSolver.create(this.device, model, {
        origin_m: origin, dt_s: CLOTH_SCENE_STEP_S, gravity_m_s2: gravity, integrator: settings.integrator ?? 'bdf2', newton,
        initialGuess: this.options.initialGuess ?? 'inertial',
        positions_m: start?.positions_m ?? data.initialPositions_m, velocities_m_s: start ? start.velocities_m_s : data.initialVelocities_m_s,
        solverState: start ? start.solverState : data.solverState, label,
        proximity: icloth.solverProximity(CLOTH_BINDING.proximity),
        hooks: { afterFrame: hooks.afterFrame, beforeFinish: hooks.beforeFinish },
      });
      icloth.bind({ positions: solver.positions, state: solver.state, stride: solver.tables.stride, xtSegment: CLOTH_STATE.xt, ySegment: CLOTH_STATE.y });
      icloth.setSolidField(field);
      if (bodyField) icloth.setBodyField(bodyField);
      // A pose saved mid-run carries the stage's contact state (the BDF2 restart reads it at the next step).
      const carried = (start ? start.solverState : data.solverState)?.contact;
      if (carried) icloth.restoreContactState(carried.held);
    } catch (error) { icloth.destroy(); throw error; }
    const positions = Float64Array.from(start?.positions_m ?? data.initialPositions_m ?? data.restPositions_m);
    const velocities = start ? start.velocities_m_s : data.initialVelocities_m_s, solverState = start ? start.solverState : data.solverState;
    const entry: Entry = { document, key: this.entryKey(document), documentKey: clothDocumentsKey([document]), solver, mirror: new PoseMirror(this.device, solver, label, undefined, icloth), icloth, field, fieldKey, body, origin,
      revision: ++renderRevisions, topologyRevision, steps: 0, sinceStatus: 0,
      publication: { documentId: document.id, topology: data, positions_m: positions,
        ...(velocities ? { velocities_m_s: Float64Array.from(velocities) } : {}),
        ...(solverState ? { solverState } : {}),
        generation: this.generation, tick: 0, topologyRevision, time_s: solver.startTime_s } };
    entry.publication = { ...entry.publication, tick: this.tick(entry) };
    return entry;
  }

  /**
   * Step every document to `target_s` in whole ticks (at most `maxSteps`
   * each), in one submission. Returns whether any step was encoded. A pending
   * solid the next step would pass, unless it is the scene's moving solid,
   * halts the system before it is encoded.
   */
  stepTo(target_s: number, maxSteps = 1): boolean {
    if (this.failure || this.destroyed || this.pending) return false;
    if (maxSteps + 1 > CLOTH_BODY_POSES_PER_FRAME) throw new Error(`Cloth frames take at most ${CLOTH_BODY_POSES_PER_FRAME - 1} steps`);
    const raw = this.device.createCommandEncoder({ label: 'Cloth system step' }), watched: Entry[] = [];
    const now = performance.now();
    const timer = this.timing && !this.timingPending && now - this.lastTimingAt_ms >= CLOTH_TIMING_INTERVAL_MS && ClothFrameTimer.supported(this.device)
      ? new ClothFrameTimer(this.device, raw) : undefined;
    const encoder = timer?.encoder ?? raw, timed: Entry[] = [];
    let stepped = false, steps = 0;
    const plans: { e: Entry; owed: number }[] = [];
    for (const e of this.entries.values()) {
      // An interactive scene's documents step with the world's (stepCoupled), never on the clock alone.
      if (e.coupling) continue;
      let owed = Math.min(maxSteps, Math.floor((target_s - this.entryTime(e)) / CLOTH_SCENE_STEP_S + 0.5));
      if (owed <= 0) continue;
      const next = this.entryTime(e) + owed * CLOTH_SCENE_STEP_S;
      const blocker = (e.document.pendingSolids ?? []).find(p => next > p.start_s + 1e-9 && p.id !== e.body?.id);
      if (blocker) {
        owed = Math.floor((blocker.start_s - this.entryTime(e)) / CLOTH_SCENE_STEP_S + 1e-9);
        if (owed <= 0) {
          this.fail('cloth-pending-solid', `moving cloth solid '${blocker.id}' is not the scene's moving solid (a rigid body with a prescribed pose track)`, 'ClothSystem.stepTo', e, [blocker.start_s]);
          return false;
        }
      }
      plans.push({ e, owed });
    }
    // A batch's live members step together (one launch serves them all); an unbatched document alone.
    for (const members of this.frameGroups(plans)) {
      // The moving solid's poses at this frame's step boundaries, uploaded before the frame's commands run.
      for (const { e, owed } of members) if (e.body) (e.contact ?? e.icloth!).setBodyPoses(clothBodyPoses(e.body, e.origin, this.entryTime(e), owed, CLOTH_SCENE_STEP_S));
      this.encodeFrame(members, encoder, !!timer, !timer);
      for (const { e, owed } of members) {
        e.steps += owed; e.sinceStatus += owed; stepped = true; steps += owed; timed.push(e);
        if (e.sinceStatus >= this.statusInterval && e.mirror.encodeStatus(encoder)) { e.sinceStatus = 0; watched.push(e); }
      }
    }
    if (!stepped) { if (timer) timer.resolve(raw); return false; }
    const sampled = !!timer && timer.resolve(raw);
    this.device.queue.submit([raw.finish()]);
    for (const e of watched) void this.watch(e);
    if (sampled) void this.publishTiming(timer!, timed, steps, now);
    return true;
  }

  /** Frame groups of `plans`: each batch's members together, in the order of their first member; others alone. */
  private frameGroups<T extends { e: Entry }>(plans: readonly T[]): T[][] {
    const groups = new Map<ClothBatch | Entry, T[]>();
    for (const p of plans) {
      const key = p.e.batch?.batch ?? p.e, group = groups.get(key);
      if (group) group.push(p); else groups.set(key, [p]);
    }
    return [...groups.values()];
  }

  /**
   * Encode a frame of `members` (`owed` steps each): one document alone, or a batch's live members, whose steps share
   * every launch. The detector's frame statistics restart, then the steps (its hooks run inside each). A timed frame
   * splits the pass at each stage change (ClothStagePasses), so each stage carries its own timestamps. `chunked`: the
   * frame is submitted in chunks at the steps' stage boundaries (ClothGPUSolver.encodeStep's split), so the GPU runs one
   * while the next is encoded (the queue writes made before the call precede it); else it is encoded into `encoder`.
   * A batch's members that owe fewer steps than others (or none: not live, or not stepping now) are masked out of the
   * launches of the steps they do not take (ClothBatch.encodeMask). `before` runs in the frame's first pass.
   */
  private encodeFrame(members: readonly { e: Entry; owed: number }[], encoder: GPUCommandEncoder, timed: boolean, chunked: boolean, before?: (pass: GPUComputePassEncoder) => void): void {
    const lead = members[0]!.e, batch = lead.batch?.batch;
    let chunk = chunked ? this.device.createCommandEncoder({ label: 'Cloth step chunk' }) : encoder;
    const begin = () => timed ? new ClothStagePasses(chunk).pass : chunk.beginComputePass({ label: 'Cloth step' });
    const split = chunked ? (p: GPUComputePassEncoder) => {
      p.end(); this.device.queue.submit([chunk.finish()]);
      chunk = this.device.createCommandEncoder({ label: 'Cloth step chunk' });
      return chunk.beginComputePass({ label: 'Cloth step' });
    } : undefined;
    const active = batch?.activeSlots ?? [];
    const stepping = (s: number) => {
      const slots = members.filter(m => m.owed > s).map(m => m.e.batch!.slot).sort((a, b) => a - b);
      return slots.length === active.length ? undefined : slots;
    };
    let mask = batch ? stepping(0) : undefined;
    if (batch) for (const m of members) if (!batch.isActive(m.e.batch!.slot)) throw new Error(`Cloth document '${m.e.document.id}' steps in a batch it is not live in`);
    if (mask) batch!.encodeMask(chunk, mask);
    let pass = begin();
    before?.(pass);
    if (batch) OgcContactDetector.encodeBatchFrameBegin(batch, pass);
    else if (lead.contact) lead.contact.encodeFrameBegin(pass); else lead.icloth!.encodeFrameBegin();
    const owed = Math.max(...members.map(m => m.owed));
    for (let s = 0; s < owed; s++) {
      if (batch && s > 0) {
        const next = stepping(s);
        if (String(next) !== String(mask)) { pass.end(); batch.encodeMask(chunk, next); mask = next; pass = begin(); }
      }
      pass = batch ? ClothGPUSolver.encodeBatchStep(batch, pass, split) : lead.solver.encodeStep(pass, split);
    }
    pass.end();
    if (mask) batch!.encodeMask(chunk, undefined);
    if (chunked) this.device.queue.submit([chunk.finish()]);
  }

  private releaseCoupling(e: Entry): void {
    if (!e.coupling) return;
    e.coupling.sampler?.destroy();
    // A readback still mapping is destroyed once it settles (destroying a buffer mid-map rejects that map).
    try { e.coupling.staging.destroy(); } catch { /* already gone with the device */ }
  }

  private couplingStep?: Promise<Map<string, ClothFrameReaction>>;

  /**
   * One cloth step in an interactive scene's step (withClothSystem's advanceExternalRigidStep), submitted before the
   * fluid's step on the same queue: per document its frames (the world's bodies over the step), the water sampled at
   * the step start (after the fluid's last step), exactly one implicit step, and its frames' reactions copied back.
   * Resolves to the reactions by body id once the GPU has run the step. A document being rebuilt sits the step out;
   * one that lags the world (after a rebuild) steps once a step until the clocks meet again... it never catches up in
   * a step (no substeps): its clock stays behind, which only its scripts read.
   */
  /** A coupled document's fluid samples (vec4 a vertex: water velocity, wet fraction), for harnesses. */
  async readFluidSamples(documentId: string): Promise<Float32Array> {
    const e = this.entries.get(documentId);
    if (!e?.coupling) throw new Error(`Cloth document '${documentId}' is not coupled to a world`);
    return e.solver.readExternalFluid();
  }

  async stepCoupled(request: FluidStepRequest, fluid: GPUSolverInstance): Promise<Map<string, ClothFrameReaction>> {
    const out = new Map<string, ClothFrameReaction>();
    if (this.failure || this.destroyed) return out;
    if (Math.abs(request.dt_s - CLOTH_SCENE_STEP_S) > 1e-9) throw new Error(`Cloth steps ${CLOTH_SCENE_STEP_S} s; the interactive world stepped ${request.dt_s} s`);
    if (this.couplingStep) throw new Error('Cloth coupled step already pending');
    const live = [...this.entries.values()].filter(e => e.coupling && !this.building.has(e.document.id) && this.entryTime(e) + CLOTH_SCENE_STEP_S <= request.time_s + 1e-7);
    // The water samplers compile once, at a document's first coupled step.
    for (const e of live) if (e.coupling!.terms.fluid && !e.coupling!.sampler) {
      const source = clothFluidSource(fluid);
      if (source.engine.device !== this.device) throw new Error('Cloth fluid sampling needs the fluid on the cloth\'s device');
      e.coupling!.sampler = await ClothFluidSampler.create(source.engine, source, { origin_m: e.origin, positions: e.solver.positions, fluid: e.solver.externalFluid, vertexCount: e.solver.N }, `Cloth ${e.document.id} water`);
    }
    if (this.failure || this.destroyed) return out;
    const raw = this.device.createCommandEncoder({ label: 'Cloth coupled step' }), stepped: { e: Entry; ids: string[] }[] = [], watched: Entry[] = [];
    // A sampled step's stage timing, as stepTo's (the Cloth card's measurement switch).
    const now = performance.now();
    const timer = this.timing && !this.timingPending && now - this.lastTimingAt_ms >= CLOTH_TIMING_INTERVAL_MS && ClothFrameTimer.supported(this.device)
      ? new ClothFrameTimer(this.device, raw) : undefined;
    const encoder = timer?.encoder ?? raw;
    const plans = live.filter(e => this.entries.get(e.document.id) === e).map(e => ({ e, owed: 1 }));
    // A batch's live members step together (one launch serves them all); an unbatched document alone.
    for (const members of this.frameGroups(plans)) {
      const ids = new Map<Entry, string[]>();
      for (const { e } of members) {
        const c = e.coupling!, step = clothStepFrames(c.terms, request.bodies, CLOTH_SCENE_STEP_S, [this.scene.fluid.gravity_m_s2.x, this.scene.fluid.gravity_m_s2.y, this.scene.fluid.gravity_m_s2.z]);
        e.solver.setExternalFrames(step.frames); ids.set(e, step.ids);
        if (e.body) e.contact!.setBodyPoses(clothBodyPoses(e.body, e.origin, this.entryTime(e), 1, CLOTH_SCENE_STEP_S));
      }
      // The water at each document, sampled in the frame's first pass, before its step.
      this.encodeFrame(members, encoder, !!timer, false, pass => { for (const { e } of members) e.coupling!.sampler?.encode(pass); });
      for (const { e } of members) {
        e.solver.encodeFrameReactions(encoder, e.coupling!.staging);
        e.steps++; e.sinceStatus++;
        if (e.sinceStatus >= this.statusInterval && e.mirror.encodeStatus(encoder)) { e.sinceStatus = 0; watched.push(e); }
        stepped.push({ e, ids: ids.get(e)! });
      }
    }
    if (!stepped.length) { if (timer) timer.resolve(raw); return out; }
    const sampled = !!timer && timer.resolve(raw);
    this.device.queue.submit([raw.finish()]);
    for (const e of watched) void this.watch(e);
    if (sampled) void this.publishTiming(timer!, stepped.map(s => s.e), stepped.length, now);
    const read = Promise.all(stepped.map(async ({ e, ids }) => {
      const staging = e.coupling!.staging;
      await staging.mapAsync(GPUMapMode.READ);
      try { addClothReactions(out, ids, e.solver.decodeFrameReactions(staging.getMappedRange(), ids.length)); }
      finally { staging.unmap(); }
    })).then(() => out);
    this.couplingStep = read;
    try { return await read; } finally { this.couplingStep = undefined; }
  }

  /** Read a timed frame's stage totals and its documents' last-step convergence into `performance`. */
  private async publishTiming(timer: ClothFrameTimer, entries: Entry[], steps: number, requested_ms: number): Promise<void> {
    this.timingPending = true; this.lastTimingAt_ms = requested_ms;
    try {
      const [reading, controls] = await Promise.all([timer.read(), Promise.all(entries.map(e => e.solver.readNewtonControl().catch(() => undefined)))]);
      if (this.destroyed) return;
      const documents = entries.map((e, k) => this.facts(e, controls[k]));
      const base = { sampleId: ++this.timingSamples, capturedAt_ms: performance.now(), steps, documents };
      this.performance = reading ? { ...base, ...reading }
        : { ...base, span_ms: 0, sum_ms: 0, stages: [], unavailable: 'The GPU returned no usable pass timestamps for the sampled frame.' };
    } catch (error) {
      if (!this.destroyed) this.performance = { sampleId: ++this.timingSamples, capturedAt_ms: performance.now(), steps, span_ms: 0, sum_ms: 0, stages: [], documents: [],
        unavailable: `Cloth stage timing failed: ${error instanceof Error ? error.message : String(error)}` };
    } finally { this.timingPending = false; }
  }

  /** What a document runs with, and (from its Newton control record) how its last step converged. */
  private facts(e: Entry, control?: Float32Array): ClothDocumentFacts {
    const newton = clothExecutionSettings(e.document.solver, this.options.liveOptimizations).newton;
    const convergence: ClothConvergence | undefined = control && {
      newtonIterations: control[3]!, pcgIterations: control[7]!,
      residual: control[6]! > 0 ? Math.sqrt(control[5]! / control[6]!) : NaN, alpha: control[2]!,
    };
    return { id: e.document.id, vertices: e.solver.N, triangles: e.solver.T, edges: e.solver.E,
      integrator: e.document.solver?.integrator ?? 'bdf2', newtonIterations: newton.iterations, pcgIterations: newton.pcgIterations,
      ...(newton.pcgTolerance !== undefined ? { pcgTolerance: newton.pcgTolerance } : {}),
      ...(newton.residualTolerance !== undefined ? { residualTolerance: newton.residualTolerance } : {}),
      trustRegion: newton.trustRegion ?? 'off', activeSet: newton.activeSet ?? 'on', contactRadius_m: clothContactRadius(e.document),
      ...(convergence ? { convergence } : {}) };
  }

  private async watch(e: Entry): Promise<void> {
    let status;
    try { status = await e.mirror.readStatus(); } catch { return; } // device lost or destroyed
    if (this.destroyed || this.entries.get(e.document.id) !== e) return;
    if (status.solver & CLOTH_STATUS.nonFinite) this.fail('cloth-non-finite', ClothGPUSolver.describeStatus(status.solver & CLOTH_STATUS.nonFinite).join('; '), 'finishStep', e, [status.solver]);
    if (status.solver & CLOTH_STATUS.unverifiedDone) this.fail('cloth-unverified-done', ClothGPUSolver.describeStatus(status.solver & CLOTH_STATUS.unverifiedDone).join('; '), 'finishStep', e, [status.solver]);
    if (status.solver & CLOTH_STATUS.frictionOverflow) this.fail('cloth-friction-overflow', ClothGPUSolver.describeStatus(status.solver & CLOTH_STATUS.frictionOverflow).join('; '), 'finishStep', e, [status.solver]);
    if (status.solver & CLOTH_STATUS.faceContactOverflow) this.fail('cloth-face-contact-overflow', ClothGPUSolver.describeStatus(status.solver & CLOTH_STATUS.faceContactOverflow).join('; '), 'finishStep', e, [status.solver]);
    const notes = OgcContactDetector.describeStatus(status.contact & ~CLOTH_CONTACT_FAILING);
    for (const name of notes) if (!this.notes.has(name)) this.notes.set(name, this.entryTime(e));
    if (status.contact & CLOTH_CONTACT_FAILING)
      this.fail('cloth-contact', `contact failed: ${OgcContactDetector.describeStatus(status.contact & CLOTH_CONTACT_FAILING).join('; ')}`, 'OgcContactDetector', e, [status.contact]);
    // I-Cloth: an iteration cap is a named note; a pool overflow or a step that ended with impacts left halts (the
    // stage has already stopped on the GPU: IClothCollision's guard).
    for (const name of IClothCollision.describe(status.icloth & ~ICLOTH_FAILING)) if (!this.notes.has(name)) this.notes.set(name, this.entryTime(e));
    if (status.icloth & ICLOTH_FAILING)
      this.fail('cloth-icloth', `collision handling failed: ${IClothCollision.describe(status.icloth & ICLOTH_FAILING).join('; ')}`, 'IClothCollision', e, [status.icloth]);
  }

  /**
   * The viewport's cloth grab (`ClothGrab`): a new press id holds the region on its document's live solver, the same id
   * moves it, null lets go. A press on a document being rebuilt, or on a topology other than the live one, is refused
   * for the whole press (it never starts late, mid-drag, with a jump); a rebuild during the press lets go. Input
   * uploads only (no readback, nothing in the step path). Returns whether the grab is held.
   */
  setGrab(grab: ClothGrab | null): boolean {
    const held = this.grab;
    const live = (e?: Entry) => !!e && !this.destroyed && this.entries.get(e.document.id) === e && !this.building.has(e.document.id);
    if (held && (!grab || grab.id !== held.id)) {
      if (live(held.entry)) held.entry!.solver.releaseGrab();
      this.grab = undefined;
    }
    if (!grab) return false;
    if (this.grab) {
      if (!live(this.grab.entry)) { this.grab = { id: grab.id }; return false; }
      this.grab.entry!.solver.moveGrab(grab.displacement_m);
      return true;
    }
    const e = this.entries.get(grab.documentId);
    if (!live(e) || e!.topologyRevision !== grab.topologyRevision || grab.displacement_m.some(c => c !== 0)) { this.grab = { id: grab.id }; return false; }
    e!.solver.setGrab(grab.vertices, grab.weights);
    e!.solver.moveGrab(grab.displacement_m);
    this.grab = { id: grab.id, entry: e };
    return true;
  }

  /**
   * Read every document's pose back now and publish it: what a press that
   * picks, an edit or a capture asks for. Concurrent requests share one read.
   */
  readPose(): Promise<void> {
    if (this.poseRead) return this.poseRead;
    const read = (async () => {
      await Promise.all([...this.entries.values()].map(e => e.inflight));
      if (this.destroyed) return;
      const encoder = this.device.createCommandEncoder({ label: 'Cloth pose read' }), entries = [...this.entries.values()].filter(e => e.mirror.encode(encoder));
      this.device.queue.submit([encoder.finish()]);
      // The detector's carried state at the same tick: its copy is submitted now, before any further step.
      const carried = entries.map(e => e.contact?.readCarriedState() ?? e.icloth?.readCarriedState());
      await Promise.all(entries.map((e, k) => (e.inflight = this.receive(e, this.entryTime(e), carried[k]!))));
    })().finally(() => { if (this.poseRead === read) this.poseRead = undefined; });
    return (this.poseRead = read);
  }

  private async receive(e: Entry, time_s: number, carried: Promise<OgcCarriedState> | undefined): Promise<void> {
    const tick = Math.round(time_s / CLOTH_SCENE_STEP_S);
    let read, contact;
    try { [read, contact] = await Promise.all([e.mirror.read(), carried]); } catch { return; } // device lost or destroyed: nothing to publish
    if (this.destroyed || this.entries.get(e.document.id) !== e) return;
    if (read.status & CLOTH_STATUS.nonFinite) { this.fail('cloth-non-finite', ClothGPUSolver.describeStatus(read.status).join('; '), 'finishStep', e, [read.status]); return; }
    if (tick < e.publication.tick) return;
    // The exact state at the pose: a cut or undo from it keeps the BDF2 history and the duals (remapped by vertex origin).
    const { positions_m, velocities_m_s } = read.state, solverState = { ...read.state.solverState, ...(contact ? { contact: clothContactStateData(contact, e.origin) } : {}) };
    e.publication = { documentId: e.document.id, topology: e.document.geometry.data, positions_m, velocities_m_s,
      solverState, generation: this.generation, tick, topologyRevision: e.topologyRevision, time_s };
  }

  private fail(code: string, message: string, kernel: string, e: Entry, operands: number[]): void {
    this.failure ??= { method: 'cloth', code, message: `${e.document.id}: ${message}`, kernel, frame: this.tick(e), generation: this.generation,
      ownerId: 0, operands, rawWords: operands, scene: this.scene.sceneId, time_s: this.entryTime(e) };
  }

  /**
   * Take a new revision of the scene. Documents whose content changed (a cut,
   * an undo) are rebuilt from the pose the edit carries; the live entry keeps
   * drawing until its replacement is ready. An edit of the moving solid alone
   * (a cut of it, a new track) rebakes its body-frame field and rebuilds the
   * entry from the live pose, read after the clock has stopped for it, so the
   * cloth carries on where it was. Roster changes rebuild the system.
   */
  adopt(scene: SceneDescription): void {
    this.scene = scene;
    if (scene.solidVoxels !== this.solidVoxels) { this.solidVoxels = scene.solidVoxels; this.followSolids(); }
    for (const document of scene.cloth ?? []) {
      const live = this.entries.get(document.id), key = this.entryKey(document);
      if (this.building.get(document.id)?.key === key || (!this.building.has(document.id) && live?.key === key)) continue;
      // An edit of the moving solid alone, or of the Newton-PCG settings alone, carries on from the live pose.
      const solidOnly = !!live && (live.documentKey === clothDocumentsKey([document])
        || documentKeyBesidesTuning(live.document) === documentKeyBesidesTuning(document));
      const topologyRevision = solidOnly ? live.topologyRevision
        : Math.max(sceneClothSurface(scene, document.id)?.topologyRevision ?? 0, live ? live.topologyRevision + 1 : 0);
      // `building` is set below, before any await, so no step is encoded between the edit and the pose read.
      const built = solidOnly
        ? this.readPose().then(() => {
          if (this.entries.get(document.id) !== live) throw new Error('the cloth was rebuilt while its moving solid was edited');
          if (live.publication.tick !== this.tick(live)) throw new Error(`the pose read for the moving solid's edit is at tick ${live.publication.tick}, the cloth at ${this.tick(live)}`);
          return this.build(document, topologyRevision, live.origin, live.publication);
        })
        : this.build(document, topologyRevision, live?.origin);
      const ready = built.then(entry => {
        if (this.destroyed || this.building.get(document.id)?.key !== key) { this.retire(entry); return; }
        const old = this.entries.get(document.id);
        this.entries.set(document.id, entry); this.building.delete(document.id);
        this.install(entry);
        if (old) this.retire(old);
      }, error => {
        if (this.building.get(document.id)?.key !== key) return;
        this.building.delete(document.id);
        const message = error instanceof Error ? error.message : String(error);
        this.failure ??= { method: 'cloth', code: 'cloth-rebuild', message: `${document.id}: ${message}`, kernel: 'ClothSystem.adopt', frame: 0,
          generation: this.generation, ownerId: 0, operands: [], rawWords: [], scene: scene.sceneId };
      });
      this.building.set(document.id, { key, ready });
    }
  }

  /**
   * A solid edit: rebuild each live document's field from the edited solid
   * world (after this call returns, off the step path) and upload it. A solid
   * contact cannot follow yet halts the scene; the clock waits meanwhile.
   */
  private followSolids(): void {
    const update: Promise<void> = Promise.resolve().then(() => {
      for (const e of this.entries.values()) {
        if (this.destroyed || this.failure) return;
        const key = clothContactFieldKey(this.scene, e.origin, clothContactRadius(e.document));
        if (key === e.fieldKey) continue;
        try {
          const field = buildClothSceneField(this.scene, e.origin, clothContactRadius(e.document));
          (e.contact ?? e.icloth!).setSolidField(field);
          e.field = field; e.fieldKey = key;
        } catch (error) { this.fail('cloth-solid-edit', error instanceof Error ? error.message : String(error), 'ClothSystem.adopt', e, []); return; }
      }
    }).finally(() => { if (this.solidUpdate === update) this.solidUpdate = undefined; });
    this.solidUpdate = update;
  }

  /** Resolves when every rebuild started by `adopt` has landed. */
  async settled(): Promise<void> {
    while (this.building.size || this.solidUpdate) await Promise.all([...this.building.values()].map(b => b.ready).concat(this.solidUpdate ?? []));
  }

  /** A built entry goes live: a batched one joins its batch's launches (the other members' slots are untouched). */
  private install(e: Entry): void {
    if (e.batch) e.batch.batch.activate(e.batch.slot);
  }

  private retire(e: Entry): void {
    // A batched entry leaves its batch's launches at once; its slot is freed once the work already submitted is done.
    if (e.batch) e.batch.batch.deactivate(e.batch.slot);
    // The renderer rebinds before its next draw; work already submitted finishes first.
    void this.device.queue.onSubmittedWorkDone().then(() => {
      e.solver.destroy(); e.mirror.destroy(); e.contact?.destroy(); e.icloth?.destroy(); this.releaseCoupling(e);
      if (e.batch) e.batch.batch.release(e.batch.slot);
    }, () => undefined);
  }

  /**
   * Lane S's capture hook: run the cloth on its own clock, exactly as the
   * scene does (one step per tick), and return the accepted pose of every
   * document at each requested scene time (rounded to the tick). Times must
   * not decrease. Rejects with the failure when the system halts first.
   */
  async capture(times_s: readonly number[]): Promise<ClothSurfacePublication[][]> {
    const frames: ClothSurfacePublication[][] = [];
    let last = -Infinity;
    for (const t of times_s) {
      if (!(t >= last)) throw new Error('Cloth capture times must not decrease');
      last = t;
      while (this.time_s + CLOTH_SCENE_STEP_S / 2 <= t) {
        if (!this.stepTo(this.time_s + CLOTH_SCENE_STEP_S)) break;
        await this.device.queue.onSubmittedWorkDone();
      }
      await this.readPose();
      if (this.failure) throw new Error(`Cloth capture halted at ${this.failure.time_s ?? 0} s: ${this.failure.message}`);
      frames.push(this.surfaces);
    }
    return frames;
  }

  destroy(): void {
    this.destroyed = true;
    for (const e of this.entries.values()) {
      e.solver.destroy(); e.mirror.destroy(); e.contact?.destroy(); e.icloth?.destroy(); this.releaseCoupling(e);
      if (e.batch) { e.batch.batch.deactivate(e.batch.slot); e.batch.batch.release(e.batch.slot); }
    }
    // A batch with a document still being built goes with that document's last slot (retire).
    for (const list of this.batches.values()) for (const batch of list) if (batch.empty) batch.destroy();
    this.entries.clear(); this.building.clear(); this.batches.clear();
  }
}

const OVERRIDDEN = new Set<PropertyKey>(['advanceTo', 'advanceExternalRigidStep', 'clothSurfaces', 'clothRenderSources', 'readClothPose', 'setClothGrab', 'readClothFluid', 'readClothLineSearch', 'destroy', 'stageSceneUpdate', 'applySceneUniforms', 'reseed']);

/**
 * The scene solver with the cloth system composed onto it. Everything the
 * base instance has (and only that) is forwarded, so the renderer's checks
 * for optional members still see the base solver; the cloth adds its clock,
 * its surfaces and render sources, and takes scene revisions alongside it.
 */
/** The cloth's reactions added to the fluid's exchange packets (a body the fluid does not exchange with is static or
 * kinematic to the world: its reaction has nowhere to go). */
export function mergeClothReactions(exchanges: readonly FluidExchange[], reactions: ReadonlyMap<string, ClothFrameReaction>): FluidExchange[] {
  return exchanges.map(x => {
    const r = reactions.get(x.bodyId);
    if (!r) return x;
    const l = x.linearImpulse_N_s, a = x.angularImpulse_N_m_s;
    return { ...x, linearImpulse_N_s: { x: l.x + r.linear_N_s[0], y: l.y + r.linear_N_s[1], z: l.z + r.linear_N_s[2] },
      angularImpulse_N_m_s: { x: a.x + r.angular_N_m_s[0], y: a.y + r.angular_N_m_s[1], z: a.z + r.angular_N_m_s[2] } };
  });
}

export function withClothSystem(base: GPUSolverInstance, cloth: ClothSystem, fluid: boolean): GPUSolverInstance {
  const clothSystem = cloth;
  const latch = () => {
    if (cloth.failure && !base.info.simulationFailure) base.info.simulationFailure = cloth.failure;
    base.info.clothNotes = [...cloth.notes].map(([name, t]) => `${name} since ${t.toFixed(3)} s`);
    if (cloth.performance) base.info.clothPerformance = cloth.performance;
  };
  // Stage timing rides the page's measurement switch (the Cloth card turns it on while open).
  const timing = () => { cloth.timing = usePerformanceInstrumentationStore.getState().enabled; };
  const overrides: Partial<GPUSolverInstance> & Record<string, unknown> = {
    advanceTo(time_s, bodies) {
      timing();
      if (fluid) {
        const advanced = base.advanceTo(time_s, bodies);
        cloth.stepTo(base.info.submittedTime_s ?? 0, CLOTH_CATCH_UP_STEPS);
        latch();
        return advanced;
      }
      base.advanceTo(time_s, bodies);
      const now = base.info.submittedTime_s ?? 0;
      if (time_s + 1e-9 < now + CLOTH_SCENE_STEP_S / 2) return false;
      const stepped = cloth.stepTo(now + CLOTH_SCENE_STEP_S);
      latch();
      if (!stepped) return false;
      base.info.submittedTime_s = base.info.simulatedTime_s = cloth.time_s;
      return true;
    },
    get clothSurfaces() { latch(); return cloth.surfaces; },
    get clothRenderSources() { return cloth.renderSources; },
    readClothPose: () => cloth.readPose().then(latch),
    setClothGrab: (grab: ClothGrab | null) => cloth.setGrab(grab),
    readClothFluid: (documentId: string) => cloth.readFluidSamples(documentId),
    // A harness read: the document's last step's line-search record (ClothGPUSolver.readLineSearchRecord).
    readClothLineSearch: (documentId: string) => cloth.solverFor(documentId)?.readLineSearchRecord(),
    destroy() { cloth.destroy(); base.destroy(); },
  };
  // An interactive scene: the cloth's step, submitted first (it samples the water the fluid's last step left), then the
  // fluid's; the cloth's reactions on the world's bodies join the fluid's exchange, one impulse a body per step.
  if (base.advanceExternalRigidStep) overrides.advanceExternalRigidStep = async (request: FluidStepRequest): Promise<FluidStepResult> => {
    timing();
    const cloth = clothSystem.stepCoupled(request, base);
    const result = fluidStepResult(await base.advanceExternalRigidStep!(request));
    const reactions = await cloth;
    latch();
    return { ...result, exchanges: mergeClothReactions(result.exchanges, reactions) };
  };
  if (base.stageSceneUpdate) overrides.stageSceneUpdate = (scene: SceneDescription) => { cloth.adopt(scene); base.stageSceneUpdate!(scene); };
  if (base.applySceneUniforms) overrides.applySceneUniforms = (scene: SceneDescription) => { cloth.adopt(scene); base.applySceneUniforms!(scene); };
  if (base.reseed) overrides.reseed = async (scene: SceneDescription) => {
    // Re-seeding restarts the clock at t = 0; the cloth system cannot rewind in place.
    if (scene.cloth?.length) return false;
    return base.reseed!(scene);
  };
  return new Proxy(base, {
    get(target, property) {
      if (OVERRIDDEN.has(property)) return Object.getOwnPropertyDescriptor(overrides, property)?.get?.call(overrides) ?? overrides[property as string];
      const value = Reflect.get(target, property, target);
      return typeof value === 'function' ? value.bind(target) : value;
    },
    has(target, property) { return OVERRIDDEN.has(property) ? property in overrides : Reflect.has(target, property); },
    set(target, property, value) { return Reflect.set(target, property, value, target); },
  });
}

/** Build the cloth system for a scene and compose it onto the scene's solver. */
export async function composeSceneCloth(device: GPUDevice, scene: SceneDescription, base: GPUSolverInstance, fluid: boolean): Promise<GPUSolverInstance> {
  let cloth: ClothSystem;
  try { cloth = await ClothSystem.create(device, scene, { liveOptimizations: true }); }
  catch (error) { base.destroy(); throw error; }
  return withClothSystem(base, cloth, fluid);
}
