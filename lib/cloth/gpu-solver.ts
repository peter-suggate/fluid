import { withLazyClothLineSearch } from './lazy-line-search';
import { CLOTH_MG_KERNELS, withClothMultigrid } from './multigrid';
/**
 * GPU cloth solver: one implicit step per `encodeStep`, at the scene dt, by Newton-PCG on the step's objective
 * (gpu-newton-wgsl.ts; caps and tolerances in `newton`). There are no substeps. Every per-step stage runs on the GPU
 * and nothing is read back: the step clock, the BDF2 bootstrap and its contact restart, attachment scripts and the
 * Newton and PCG stopping tests are evaluated in WGSL. Status and diagnostics land in a ring that harnesses read
 * asynchronously.
 *
 * Storage buffers (the M1 Max grants 10 per stage; C2's contact adds three):
 *   positions  vec4f[N]  the iterate x, cloth-local metres (xyz; w free). Shared with render and C2.
 *   state      vec4f     per-vertex segments (stride Np = N padded to 16 records, 256 B):
 *                          0 velocity at the step start (C2 binds `state` as its velocity input)
 *                          1 x_t, 2 v_{n-1}, 3 dx_{n-1}, 4 y, 5 x^, 6 pin offset p_{n+1} + alpha (x_t - p_n),
 *                          7 pin dual (lambda xyz, k), 8 vertex normal (render), 9 mouse grab
 *                        then per edge (lambda, k, stabilized limit), the damping tangent at x_t
 *                        (per face f0, f1 with D11, D22; damped scenes only), diagnostics partials, and the clock record (step, previous step, h~, BDF2).
 *   status     u32       sticky status bits, steps completed, the contact restart's words, the diagnostics ring
 *   topo       u32       CSR vertex-face/edge adjacency, bending rows (j, w_j), triangles (v0, v1, v2, material),
 *                        canonical edges (v0 < v1, f0, f1) and the bending stencil, each segment 256 B aligned so
 *                        render and C2 bind slices of it (bound twice: as u32 and as vec4u records, `topo4`)
 *   rest       vec4f     face Dm^-1, (area, damping), bending row (k, kd), edge (L, eps),
 *                        vertex (m, elastic, length, group), anchor, materials, scripts, bending diagonal
 *   nw         vec4f     the Newton-PCG work buffer (gpu-newton-wgsl.ts)
 * With `external` (external-wgsl.ts) the state buffer ends in the external region: four per-vertex segments (anchor,
 * terms, fluid sample, contact flag) and the frame table.
 */
import { writeBufferChunked } from '../methods/uniform/uniform-chunked-upload';
import type { ClothIntegrator, ClothNewtonSettings, ClothSolverStateData, ClothVector } from './types';
import { CLOTH_INITIAL_GUESS, type ClothInitialGuess, type ClothSolverModel } from './oracle';
import { clothNewtonSegmentCount, CLOTH_PROJECT_LANES, CLOTH_CONTACT_LIN_RECORDS, CLOTH_NEWTON_SEGMENTS, CLOTH_NEWTON_TRIAL_RECORDS, CLOTH_PCG_PARTIALS, CLOTH_PCG_SCALARS, CLOTH_CONTACT_LIN_ARGS, type ClothContactLinLayout, type ClothPCGLayout } from './gpu-newton-wgsl';
import {
  CLOTH_BINDING, CLOTH_DISPATCH_STRIDE, CLOTH_SCRIPT_KIND, CLOTH_SEGMENT_ALIGN, CLOTH_SLOT, CLOTH_STATE, CLOTH_STATE_SEGMENTS, CLOTH_STATUS,
  CLOTH_STATUS_RING_BASE, CLOTH_STATUS_RING_SLOTS, CLOTH_STATUS_WORD, CLOTH_STATUS_SLOT_WORDS, CLOTH_STATUS_WORDS, CLOTH_WORKGROUP, clothSolverWGSL,
} from './gpu-solver-wgsl';
import { CLOTH_EXT, CLOTH_EXT_CUT_RECORDS, CLOTH_EXT_CUTS, CLOTH_EXT_FACE_CAP, CLOTH_EXT_FACE_RECORDS, CLOTH_EXT_FRAME, CLOTH_EXT_FRAME_RECORDS, CLOTH_EXT_FRAMES, CLOTH_EXT_POINTS_PER_VERTEX, CLOTH_EXT_SEGMENTS, CLOTH_EXT_SHAPE, CLOTH_EXT_FRICTION_SLOTS, CLOTH_FRICTION_EPS_V_M_S } from './external-wgsl';
import { packSolidBoxCuts, type SolidBoxCut } from '../core/solid-cuts';
import { packClothContactFields } from './contact-field';
import { CLOTH_BATCH_SLOTS, type ClothBatch, type ClothBatchSlot, clothBatchCombineWGSL } from './batch';
import { clothBatchWGSL } from './batch-wgsl';

/** Storage buffers per stage the solver binds (topo counts twice, as topo and topo4); C2's contact adds three (its
 * block, the line-search filter output and the contact state). */
export const CLOTH_SOLVER_STORAGE_BUFFERS = 7;

export interface ClothSolverContact {
  /** ogcVertexBlockWGSL({group: 0, binding: CLOTH_BINDING.contact}). */
  readonly wgsl: string;
  /** OgcContactDetector.solverBuffer. */
  readonly buffer: GPUBuffer;
  /** Unread since the projected arc (Pi_v is ogcProject); kept only while callers still pass it. */
  readonly alpha?: GPUBuffer;
  /** The detector's per-vertex contact state (OgcContactDetector.contactState; bit 1, the contact switched on in the
   * last step), which restarts the cloth's BDF2 history (finishStep, and the step after). */
  readonly state: GPUBuffer;
  /** The detector verifies a candidate done at the end of the step (C2's radius-r query, OgcContactDetector.verifies):
   * Newton writes done 2 and the contact hook (afterNewtonStep) 1 (clean) or 0 (a missing pair, re-detection armed). */
  readonly verifies?: boolean;
  /** Batched: the slot strides (bytes) of the detector's arenas behind `buffer` and `state`. */
  readonly slotBytes?: number;
  readonly stateSlotBytes?: number;
}

/** I-Cloth's proximity terms (lib/cloth/icloth): penalty repulsion and lagged friction, global terms of the Newton
 * system with no projection, active set, restart or hooks of their own. One read-only storage buffer. */
export interface ClothSolverProximity {
  /** The block: pxVertexTerms, pxVertexHv, pxOwnedEnergy at group 0, CLOTH_BINDING.proximity. */
  readonly wgsl: string;
  readonly buffer: GPUBuffer;
  /** A per-vertex contact state under ClothSolverContact.state's contract (bit 1: the contact switched on in the step
   * that wrote it, before the solver's onsetScan): the BDF2 history restarts on it exactly as on the detector's. */
  readonly state?: GPUBuffer;
}

/** Points inside one step where another lane encodes work into the solver's
 * compute pass. They never advance time: C2's detection and truncation
 * rounds run here, between iterations of the one step. */
export interface ClothStepHooks {
  /** After the step frame (inertia target and initial guess are in place), before Newton iteration 1. With `split`
   * (encodeStep's), a long hook may cut its encoding the same way; it returns the pass it ended in. */
  afterFrame?(pass: GPUComputePassEncoder, split?: (pass: GPUComputePassEncoder) => GPUComputePassEncoder): GPUComputePassEncoder | void;
  /** After the last Newton iteration, before the diagnostics and the step's end. */
  beforeFinish?(pass: GPUComputePassEncoder): void;
  /** After the PCG solve wrote the direction d (`newtonDirection`), before the line search; C2 writes the filter's alpha here. */
  filter?(pass: GPUComputePassEncoder): void;
  /** After each Newton iteration moved the iterate; C2 decides and runs re-detection rounds here. */
  /** `last`: this is the step's final Newton iteration (n === newton.iterations - 1), where a verifying detector counts
   * a missing pair as the one-step lag instead of arming a round (ClothSolverContact.verifies). */
  afterNewtonStep?(pass: GPUComputePassEncoder, last: boolean): void;
  /** With contact: once per step after the last position update (and the diagnostics), before finishStep forms the
   * velocities and the BDF2 history; C2 writes the step's contact state here. */
  stepEnd?(pass: GPUComputePassEncoder): void;
}

export interface ClothGPUSolverOptions {
  readonly lazyLineSearch?: 1 | 2;
  /** Experimental aggregation V-cycle preconditioner. */
  readonly multigrid?: boolean;
  readonly multigridAggregateSize?: number;
  readonly multigridFusedRows?: number;
  /** World position of the cloth-local origin. */
  readonly origin_m: ClothVector;
  readonly dt_s: number;
  readonly gravity_m_s2: ClothVector;
  readonly integrator: ClothIntegrator;
  /** Newton-PCG caps and tolerances (tolerances default to CLOTH_NEWTON_DEFAULTS). */
  readonly newton: ClothNewtonOptions;
  /** Default 'inertial' (see ClothInitialGuess): the inertial target y, the centre of contact's "target" certificates. */
  readonly initialGuess?: ClothInitialGuess;
  /** World positions and velocities at the start (default: rest, zero). */
  readonly positions_m?: ArrayLike<number>;
  readonly velocities_m_s?: ArrayLike<number>;
  readonly solverState?: ClothSolverStateData;
  /** Write the diagnostics slot of every step (residual, strain, energies). */
  readonly diagnostics?: boolean;
  readonly contact?: ClothSolverContact;
  /** I-Cloth's proximity terms; never with `contact`, multigrid, the hybrid trust region or the lazy line search. */
  readonly proximity?: ClothSolverProximity;
  readonly hooks?: ClothStepHooks;
  readonly label?: string;
  /** 'newton', the only method (VBD and its two-level correction were removed in M4); any other value fails. */
  readonly method?: ClothSolverMethod;
  /** Benchmark and test A/B only, never a document setting: the compiled contact linearization's pieces against their
   * baselines (CLOTH_CONTACT_LIN_AB_DEFAULTS, the compiled modes' own). */
  readonly contactLinearizationAB?: ClothContactLinAB;
  /** The external terms (external-wgsl.ts): attachments to moving frames, contact with their shapes, drag and buoyancy.
   * Set the vertices with `setExternalVertices` and the frames each step with `setExternalFrames`. */
  readonly external?: ClothExternalOptions;
  /** Batched (batch.ts): the document's slot of a batch whose members share every launch. A batched document steps
   * with its batch (ClothGPUSolver.encodeBatchStep); its buffers are slots of the batch's arenas. */
  readonly batch?: ClothBatchSlot;
}

/** Doc uniform binding of a batched solver, and its status words: the conditional kernels' pending flags (grab
 * anchors, normals, attachment anchors) and the indirect overflow's own counts. */
const BATCH_DOC_BINDING = 15;
const BATCH_STATUS = { grab: 8, normals: 9, anchors: 10, own: 12 } as const;

/** The external terms' constants (ClothGPUSolverOptions.external). */
export interface ClothExternalOptions {
  /** The frame contact's penalty stiffness (N/m, a vertex's area: its contact points share it) and radius (m): the
   * document's own (clothContactStiffness, clothContactRadius). */
  readonly kc_N_m: number;
  readonly radius_m: number;
  /** Sampled-volume geometry slots (lib/core/sampled-body.ts) the frames may contact: their cloth contact fields
   * (`packClothContactFields`, derived from the body's own collision distance) are written once into the state buffer
   * after the cut region. A frame of a slot not listed here is refused. */
  readonly sampledSlots?: readonly number[];
}

/** A rigid frame over one step (world metres, quaternions xyzw): a body's pose at the step start and its predicted
 * pose at the step end. `shape` is what the cloth contacts (none: attachments only); `contact` false skips it. */
export interface ClothExternalFrame {
  readonly shape: { readonly kind: 'none' } | { readonly kind: 'sphere'; readonly radius_m: number } | { readonly kind: 'capsule' | 'cylinder'; readonly radius_m: number; readonly halfLength_m: number }
    | { readonly kind: 'box'; readonly halfExtents_m: ClothVector }
    /** A sampled-volume body: geometry slot `slot` (ClothExternalOptions.sampledSlots), `reach_m` the body-frame
     * distance from its origin to the farthest corner of its bounds. */
    | { readonly kind: 'sampled'; readonly slot: number; readonly reach_m: number };
  /** Body-local box cuts (the body description's `cuts`): the contact distance is max(d, -box) per cut, as the fluid's. */
  readonly cuts?: readonly SolidBoxCut[];
  readonly contact: boolean;
  readonly start: { readonly position_m: ClothVector; readonly orientation: readonly [number, number, number, number] };
  /** The body's predicted end pose (its own velocity over dt). A dynamic body's end pose then moves within the step. */
  readonly end: { readonly position_m: ClothVector; readonly orientation: readonly [number, number, number, number] };
  /** A dynamic body: its mass and principal inertia in its own axes, so its pose is six more unknowns of the cloth's
   * Newton step (the joint solve, external-wgsl.ts; a one-patch cloth only). Absent: kinematic, the end pose is given. */
  readonly body?: { readonly mass_kg: number; readonly inertia_kg_m2: ClothVector };
  /** The cloth's friction coefficient against the body's shape (the body's own, as the cloth on the scene's moving
   * solid; IPC lagged friction, external-wgsl.ts). Absent or 0: frictionless. */
  readonly friction?: number;
}

/** One vertex's external terms (ClothGPUSolver.setExternalVertices). */
export interface ClothExternalVertex {
  /** Attached to frame `frame` (its slot in setExternalFrames' list) with spring weight `weight` (> 0). */
  readonly frame?: number;
  readonly weight?: number;
  /** Drag coefficients at full wetness, c = rho_w C A_v / 2 (N s^2 / m^2), normal and tangential to the sheet. */
  readonly normalDrag?: number;
  readonly tangentialDrag?: number;
  /** Buoyancy at full wetness (N, against gravity). */
  readonly buoyancy_N?: number;
}

/** The reaction a step put on one frame: impulses over the step (world), the torque about the frame's start position. */
export interface ClothFrameReaction { readonly linear_N_s: ClothVector; readonly angular_N_m_s: ClothVector }

/** The compiled contact linearization's A/B knob (ClothGPUSolverOptions.contactLinearizationAB). */
export interface ClothContactLinAB {
  /** pcgStepOverflow: 'indirect' (default), exactly the patches from the first one the pool could not hold; 'grid',
   * every patch, the others exiting. */
  readonly overflow?: 'grid' | 'indirect';
  /** A partner outside the row's patch: 'staged' (default), nwLinBuild gives the patch's outside partners a slot each
   * and the product stages u there once a dispatch (a partner the table could not hold stays global); 'global', u
   * recomputed from the PCG segments at every use. */
  readonly partners?: 'global' | 'staged';
  /** Staged slots per PCG patch (default 256): a power of two from 4 to 512. */
  readonly stageSlots?: number;
}
export const CLOTH_CONTACT_LIN_AB_DEFAULTS = Object.freeze({ overflow: 'indirect' as 'grid' | 'indirect', partners: 'staged' as 'global' | 'staged', stageSlots: 256 });

export type ClothSolverMethod = 'newton';
export type ClothNewtonOptions = ClothNewtonSettings;
export const CLOTH_NEWTON_DEFAULTS = Object.freeze({ stop: 'tolerance' as 'floor' | 'tolerance', pcgTolerance: 1e-3, residualTolerance: 1e-4, velocityTolerance_m_s: 0, forcingMax: 0, trustRegion: 'off' as 'off' | 'hybrid', activeSet: 'on' as 'on' | 'off',
  contactLinearization: 'off' as 'off' | 'factorized' | 'blocks', contactLinearizationRecords: 32 });

export interface ClothStatusSlot {
  readonly step: number;
  readonly bdf2: boolean;
  /** |grad E| / |m g| of the step's variational problem at its last iterate. */
  readonly residual: number;
  readonly maxStrain: number;
  readonly kinetic_J: number;
  /** -sum m g . x in the cloth-local frame. */
  readonly potential_J: number;
  readonly elastic_J: number;
}

export interface ClothStatusReport {
  readonly status: number;
  readonly steps: number;
  /** Steps restarted as implicit Euler after a contact onset since the state was uploaded (Newton with contact). */
  readonly restarts: number;
  /** Ring slots in step order (only steps run with diagnostics on; the last CLOTH_STATUS_RING_SLOTS). */
  readonly slots: readonly ClothStatusSlot[];
}

export interface ClothGPUState {
  readonly positions_m: Float64Array;
  readonly velocities_m_s: Float64Array;
  readonly solverState: ClothSolverStateData;
}

/** Packed setup-time tables of a model (CPU, edit time only). */
export interface ClothGPUTables {
  readonly topo: Uint32Array<ArrayBuffer>;
  readonly rest: Float32Array<ArrayBuffer>;
  /** Word offsets of the triangle and edge segments in `topo` (256 B aligned). */
  readonly trianglesWord: number;
  readonly edgesWord: number;
  readonly params: Uint32Array<ArrayBuffer>;
  readonly strainLimited: boolean;
  readonly damped: boolean;
  /** State layout, in vec4 records. */
  readonly stride: number;
  readonly edgeDualRecord: number;
  readonly dampFaceRecord: number;
  readonly partialRecord: number;
  readonly clockRecord: number;
  readonly stateRecords: number;
  /** vec4 records of the Newton-PCG `nw` buffer. */
  readonly newtonRecords: number;
  /** The external region (records: its first segment, its frame table); -1 without external terms. */
  readonly externalRecord: number;
  readonly frameRecord: number;
  /** The compiled PCG layout (compileClothPCGPatches): the shaders' constants, the patch count (pcgStep workgroups). */
  readonly pcg: ClothPCGLayout & { readonly patches: number; readonly maxHalo: number };
}

const PARAM_WORDS = 80;
/** u32 words of the external block (Params.ext: region record, frame count, enabled, frame table record), then its
 * float words (Params.extK: kc, r, dt). */
const PARAM_EXT = 72, PARAM_EXTK = 76;
/** u32 words of the bending block (Params.bend: its diagonal's rest record in w). */
const PARAM_BEND = 44;
/** Float words of the params uniform: gravity xyz + dt, then the clock origin and the initial guess. */
const PARAM_GRAVITY = 36, PARAM_TIME = 40;
/** Float words of the mouse grab (Params.grab): displacement xyz, held flag. */
const PARAM_GRAB = 48;
/** u32 words of the Newton block (Params.newton0 .. newton4). */
const PARAM_NEWTON = 52;
/** The Newton words' base in the params (harness reads of the layout: +12, the PCG partials' first record). */
export const CLOTH_PARAM_NEWTON = PARAM_NEWTON;
const align = (n: number, a: number) => Math.ceil(n / a) * a;

/**
 * The bending stencil (Kirchhoff plate rows, topology `clothBendingRows`): bending is (k/2)|R_r x|^2 a row and its damping
 * (kd k / 2h~)|R_r (x - x^)|^2, so a vertex's bending gradient is sum_j Q_vj (x_j - x_v) (+ the damping counterpart
 * in u = x - x^ over h~) with Q = sum_r k w w^T and Qd = sum_r kd k w w^T over v's stencil neighbours j != v
 * (sum_j Q_vj = 0 a row, as the weights of a bending row sum to zero), and its Hessian (Q_vv + Qd_vv / h~) I. Per
 * vertex: CSR neighbours (j, Q_vj, Qd_vj) and the diagonal (Q_vv, Qd_vv), in Float64 at setup.
 */
export function clothBendingStencil(model: ClothSolverModel): { offsets: Uint32Array; columns: Uint32Array; q: Float64Array; qd: Float64Array; diagonal: Float64Array } {
  const t = model.topology, N = t.vertexCount;
  const rows: Map<number, [number, number]>[] = Array.from({ length: N }, () => new Map());
  const diagonal = new Float64Array(2 * N);
  for (let r = 0; r < t.bendRowCount; r++) {
    const k = t.bendStiffness_N_m3[r]!, kd = model.bendDamping_s[r]! * k, o0 = t.bendOffsets[r]!, o1 = t.bendOffsets[r + 1]!;
    for (let a = o0; a < o1; a++) {
      const va = t.bendVertices[a]!, wa = t.bendWeights[a]!;
      diagonal[2 * va] += k * wa * wa; diagonal[2 * va + 1] += kd * wa * wa;
      for (let b = o0; b < o1; b++) {
        const vb = t.bendVertices[b]!;
        if (b === a || vb === va) continue;
        const wb = t.bendWeights[b]!, entry = rows[va]!.get(vb) ?? [0, 0];
        entry[0] += k * wa * wb; entry[1] += kd * wa * wb; rows[va]!.set(vb, entry);
      }
    }
  }
  const offsets = new Uint32Array(N + 1);
  for (let v = 0; v < N; v++) offsets[v + 1] = offsets[v]! + rows[v]!.size;
  const columns = new Uint32Array(offsets[N]!), q = new Float64Array(offsets[N]!), qd = new Float64Array(offsets[N]!);
  rows.forEach((row, v) => {
    let o = offsets[v]!;
    for (const [j, [a, b]] of [...row].sort((x, y) => x[0] - y[0])) { columns[o] = j; q[o] = a; qd[o] = b; o++; }
  });
  return { offsets, columns, q, qd, diagonal };
}

/** Rows per PCG patch: one 256-thread workgroup per patch, one row per thread (gpu-newton-wgsl.ts, pcgStep). */
export const CLOTH_PCG_PATCH = 256;
/** Workgroup-memory vertices (vec3 as three f32 arrays) a patch can stage under a device's workgroup storage limit
 * (pcgStep also holds a 256-record reduction and its scalars: four vec4s, the control record, and pcgSolve's dynamic
 * frame mask and sum, 64 B): its rows and as much of its halo as fits; the rest of a halo is read through global memory. */
const CLOTH_PCG_SCALAR_BYTES = 192;
export function clothPCGSharedCap(workgroupStorageBytes: number): number {
  const cap = Math.floor((workgroupStorageBytes - 16 * CLOTH_PCG_PATCH - CLOTH_PCG_SCALAR_BYTES) / 12 / 32) * 32;
  if (cap < CLOTH_PCG_PATCH) throw new Error(`Cloth PCG needs ${12 * CLOTH_PCG_PATCH + 16 * CLOTH_PCG_PATCH + CLOTH_PCG_SCALAR_BYTES} B of workgroup storage; the device grants ${workgroupStorageBytes}`);
  return cap;
}
/** u32 words per patch in the patch table: K1, K2, halo count, halo word, block record, bending record, column word, rows. */
export const CLOTH_PCG_PATCH_WORDS = 8;
/** A compiled column at or above this bit is a global vertex index (outside the staged halo). */
export const CLOTH_PCG_GLOBAL = 0x80000000;

/**
 * The compiled topology of the assembled H (built once per topology revision, CPU, edit time): the vertices in the
 * Morton order of their rest positions fall into patches of CLOTH_PCG_PATCH rows (compact tiles, so a patch's halo
 * is its border; the vertex numbering itself is unchanged, `rows` and `vertexSlot` map between the two). Row v holds, in sliced-ELL order (slot s of lane l at s * PATCH + l),
 * K1 3x3 blocks (slot 0 the diagonal, then v's 1-ring neighbours by index: membrane, damping, strain edges and the
 * bending entries of the 1-ring) and K2 scalar entries (the bending stencil's 2-ring entries beyond the 1-ring), K1, K2
 * the patch's largest. A column is a patch-local index (rows 0..PATCH-1, then the patch's halo of outside columns, as
 * far as the staged workgroup memory holds) or CLOTH_PCG_GLOBAL | v. Per incidence the assembly reads the slot that
 * each corner of a face (faceSlots: three bytes), the other end of an edge (edgeSlots) and each bending stencil record
 * (stencilDest: a block slot, or bit 30 and the 2-ring index) lands in.
 */
export interface ClothPCGPatches {
  readonly patches: number;
  readonly shared: number;
  /** The vertex of each patch slot (p * PATCH + lane), and the slot of each vertex. */
  readonly rows: Uint32Array;
  readonly vertexSlot: Uint32Array;
  /** Per patch: K1, K2, halo count, halo offset (into halo), rows; block and bending records relative to their regions. */
  readonly table: Uint32Array;
  readonly halo: Uint32Array;
  /** Per patch, K1 * PATCH block columns then K2 * PATCH bending columns, local-encoded; relative word offsets in table. */
  readonly columns: Uint32Array;
  readonly faceSlots: Uint32Array;
  readonly edgeSlots: Uint32Array;
  readonly stencilDest: Uint32Array;
  /** vec4 records of the assembled blocks (3 per slot) and of the bending entries (one per two slots). */
  readonly blockRecords: number;
  readonly bendRecords: number;
  /** Largest K1 and K2 over the patches, and the largest halo (diagnostics). */
  readonly maxK1: number; readonly maxK2: number; readonly maxHalo: number;
}

export function compileClothPCGPatches(model: ClothSolverModel, stencil: ReturnType<typeof clothBendingStencil>, sharedCap = clothPCGSharedCap(16384)): ClothPCGPatches {
  const t = model.topology, N = t.vertexCount, PATCH = CLOTH_PCG_PATCH, patches = Math.max(1, Math.ceil(N / PATCH));
  // 1-ring by index (faces and edges share it: every edge is a face edge).
  const ring: number[][] = Array.from({ length: N }, () => []);
  for (let f = 0; f < t.faceCount; f++) for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) {
    const u = t.faces[3 * f + a]!, w = t.faces[3 * f + b]!;
    if (u !== w) ring[u]!.push(w);
  }
  for (let e = 0; e < t.edgeCount; e++) { const u = t.edges[4 * e]!, w = t.edges[4 * e + 1]!; ring[u]!.push(w); ring[w]!.push(u); }
  const slotOf: Map<number, number>[] = ring.map(r => new Map([...new Set(r)].sort((x, y) => x - y).map((j, i) => [j, i + 1])));
  const far: number[][] = Array.from({ length: N }, (_, v) => {
    const out: number[] = [];
    for (let o = stencil.offsets[v]!; o < stencil.offsets[v + 1]!; o++) { const j = stencil.columns[o]!; if (j !== v && !slotOf[v]!.has(j)) out.push(j); }
    return out;
  });
  const farIndex = far.map(list => new Map(list.map((j, i) => [j, i])));
  // Morton order (10 bits an axis) of the rest positions in their bounding box, ties by index.
  const x = t.data.restPositions_m, lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let v = 0; v < N; v++) for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a]!, x[3 * v + a]!); hi[a] = Math.max(hi[a]!, x[3 * v + a]!); }
  const spread = (q: number) => { let r = 0; for (let b = 0; b < 10; b++) r |= ((q >> b) & 1) << (3 * b); return r >>> 0; };
  const code = new Uint32Array(N);
  for (let v = 0; v < N; v++) {
    let c = 0;
    for (let a = 0; a < 3; a++) {
      const span = hi[a]! - lo[a]!, q = span > 0 ? Math.min(1023, Math.floor(1024 * (x[3 * v + a]! - lo[a]!) / span)) : 0;
      c |= spread(q) << a;
    }
    code[v] = c >>> 0;
  }
  const rows = Uint32Array.from({ length: N }, (_, v) => v).sort((a, b) => code[a]! - code[b]! || a - b);
  const vertexSlot = new Uint32Array(N);
  rows.forEach((v, slot) => { vertexSlot[v] = slot; });
  const patchOf = (v: number) => Math.floor(vertexSlot[v]! / PATCH);
  const table = new Uint32Array(CLOTH_PCG_PATCH_WORDS * patches), halos: number[][] = [], local: Map<number, number>[] = [];
  let maxK1 = 1, maxK2 = 0, maxHalo = 0;
  for (let p = 0; p < patches; p++) {
    const r0 = p * PATCH, r1 = Math.min(N, r0 + PATCH);
    let K1 = 1, K2 = 0;
    const outside = new Set<number>();
    for (let s = r0; s < r1; s++) {
      const v = rows[s]!;
      K1 = Math.max(K1, 1 + slotOf[v]!.size); K2 = Math.max(K2, far[v]!.length);
      for (const j of [...slotOf[v]!.keys(), ...far[v]!]) if (patchOf(j) !== p) outside.add(j);
    }
    K2 += K2 & 1; // bending entries pack two to a record
    const halo = [...outside].sort((x, y) => x - y);
    halos.push(halo); maxK1 = Math.max(maxK1, K1); maxK2 = Math.max(maxK2, K2); maxHalo = Math.max(maxHalo, halo.length);
    table.set([K1, K2, halo.length, 0, 0, 0, 0, r1 - r0], CLOTH_PCG_PATCH_WORDS * p);
  }
  const shared = Math.min(sharedCap, align(PATCH + maxHalo, 32));
  let haloWords = 0, columnWords = 0, blockRecords = 0, bendRecords = 0;
  for (let p = 0; p < patches; p++) {
    const w = CLOTH_PCG_PATCH_WORDS * p, K1 = table[w]!, K2 = table[w + 1]!;
    table[w + 3] = haloWords; haloWords += halos[p]!.length;
    table[w + 4] = blockRecords; blockRecords += 3 * K1 * PATCH;
    table[w + 5] = bendRecords; bendRecords += (K2 / 2) * PATCH;
    table[w + 6] = columnWords; columnWords += (K1 + K2) * PATCH;
    const map = new Map<number, number>();
    halos[p]!.forEach((j, h) => { if (PATCH + h < shared) map.set(j, PATCH + h); });
    local.push(map);
  }
  const halo = new Uint32Array(Math.max(haloWords, 1)), columns = new Uint32Array(Math.max(columnWords, 1));
  for (let p = 0; p < patches; p++) {
    const w = CLOTH_PCG_PATCH_WORDS * p, K1 = table[w]!, K2 = table[w + 1]!, r0 = p * PATCH, count = table[w + 7]!, c0 = table[w + 6]!;
    halo.set(halos[p]!, table[w + 3]);
    const enc = (j: number) => patchOf(j) === p ? vertexSlot[j]! - r0 : local[p]!.get(j) ?? (CLOTH_PCG_GLOBAL | j) >>> 0;
    for (let l = 0; l < PATCH; l++) {
      // Padding slots point at the row itself (lane l, or lane 0 past the last row) with zero blocks and weights.
      const self = l < count ? l : 0;
      for (let k = 0; k < K1; k++) columns[c0 + k * PATCH + l] = self;
      for (let k = 0; k < K2; k++) columns[c0 + (K1 + k) * PATCH + l] = self;
      if (l >= count) continue;
      const v = rows[r0 + l]!;
      for (const [j, k] of slotOf[v]!) columns[c0 + k * PATCH + l] = enc(j);
      far[v]!.forEach((j, k) => { columns[c0 + (K1 + k) * PATCH + l] = enc(j); });
    }
  }
  const faceSlots = new Uint32Array(Math.max(t.vertexFaces.length, 1));
  for (let v = 0; v < N; v++) for (let j = t.vertexFaceOffsets[v]!; j < t.vertexFaceOffsets[v + 1]!; j++) {
    const f = t.vertexFaces[j]! >>> 2;
    let word = 0;
    for (let c = 0; c < 3; c++) { const u = t.faces[3 * f + c]!; word |= (u === v ? 0 : slotOf[v]!.get(u)!) << (8 * c); }
    faceSlots[j] = word;
  }
  const edgeSlots = new Uint32Array(Math.max(t.vertexEdges.length, 1));
  for (let v = 0; v < N; v++) for (let j = t.vertexEdgeOffsets[v]!; j < t.vertexEdgeOffsets[v + 1]!; j++) {
    const e = t.vertexEdges[j]! >>> 2, u = t.edges[4 * e]!, w = t.edges[4 * e + 1]!;
    edgeSlots[j] = slotOf[v]!.get(u === v ? w : u)!;
  }
  const stencilDest = new Uint32Array(Math.max(stencil.columns.length, 1));
  for (let v = 0; v < N; v++) for (let o = stencil.offsets[v]!; o < stencil.offsets[v + 1]!; o++) {
    const j = stencil.columns[o]!, k = slotOf[v]!.get(j);
    stencilDest[o] = k !== undefined ? k : (0x40000000 | farIndex[v]!.get(j)!) >>> 0;
  }
  if (maxK1 > 255) throw new Error(`Cloth vertex valence ${maxK1 - 1} exceeds the compiled stencil's 255 slots`);
  return { patches, shared, rows, vertexSlot, table, halo, columns, faceSlots, edgeSlots, stencilDest, blockRecords, bendRecords, maxK1, maxK2, maxHalo };
}

export function packClothGPUTables(model: ClothSolverModel, origin: ClothVector, options: Pick<ClothGPUSolverOptions, 'dt_s' | 'gravity_m_s2' | 'integrator' | 'initialGuess' | 'contactLinearizationAB'> & { readonly contact?: unknown; readonly external?: ClothExternalOptions; readonly newton?: Pick<ClothNewtonSettings, 'contactLinearization' | 'contactLinearizationRecords'> }, time_s = 0, workgroupStorageBytes = 16384): ClothGPUTables {
  const t = model.topology, N = t.vertexCount, T = t.faceCount, E = t.edgeCount, M = model.materials.length, S = model.scripts.length;
  const triangles = new Uint32Array(4 * T);
  for (let f = 0; f < T; f++) triangles.set([t.faces[3 * f]!, t.faces[3 * f + 1]!, t.faces[3 * f + 2]!, t.faceMaterial[f]!], 4 * f);
  const stencil = clothBendingStencil(model);
  // The bending stencil as CSR records (j, Q_vj, Qd_vj, 0) in vertex order (Newton's H p).
  const stencilRecords = new Uint32Array(4 * Math.max(stencil.columns.length, 1)), stencilF = new Float32Array(stencilRecords.buffer);
  for (let o = 0; o < stencil.columns.length; o++) { stencilRecords[4 * o] = stencil.columns[o]!; stencilF[4 * o + 1] = stencil.q[o]!; stencilF[4 * o + 2] = stencil.qd[o]!; }
  // Bending rows relative to their own vertex: per row the offsets of its other entries, each a pair (j, w_j bits).
  const R = t.bendRowCount;
  const bendOffsets = Uint32Array.from(t.bendOffsets, (o, r) => o - Math.min(r, R)), bendEntries = new Uint32Array(2 * Math.max(t.bendVertices.length - R, 1)), bendF = new Float32Array(bendEntries.buffer);
  for (let r = 0, q = 0; r < R; r++) for (let o = t.bendOffsets[r]! + 1; o < t.bendOffsets[r + 1]!; o++, q++) { bendEntries[2 * q] = t.bendVertices[o]!; bendF[2 * q + 1] = t.bendWeights[o]!; }
  // The compiled contact linearization (newton.contactLinearization, with contact) and its pieces (the A/B knob's
  // defaults). Staged partners take 12 B of workgroup storage a slot in the kernels that read the records, out of the
  // PCG halo's budget.
  const linMode = options.contact ? options.newton?.contactLinearization ?? CLOTH_NEWTON_DEFAULTS.contactLinearization : 'off';
  if (linMode !== 'off' && CLOTH_CONTACT_LIN_RECORDS[linMode] === undefined) throw new Error(`Unknown cloth Newton contactLinearization ${String(linMode)}`);
  const linPerVertex = options.newton?.contactLinearizationRecords ?? CLOTH_NEWTON_DEFAULTS.contactLinearizationRecords;
  if (!(Number.isInteger(linPerVertex) && linPerVertex >= 1)) throw new Error(`Cloth Newton contactLinearizationRecords must be a positive integer, got ${String(linPerVertex)}`);
  const ab = options.contactLinearizationAB ?? {};
  for (const key of Object.keys(ab)) if (!(key in CLOTH_CONTACT_LIN_AB_DEFAULTS)) throw new Error(`Unknown cloth contactLinearizationAB key ${key}`);
  const linOverflow = ab.overflow ?? CLOTH_CONTACT_LIN_AB_DEFAULTS.overflow;
  if (linOverflow !== 'grid' && linOverflow !== 'indirect') throw new Error(`Unknown cloth contactLinearizationAB.overflow ${String(linOverflow)}`);
  const linPartners = ab.partners ?? CLOTH_CONTACT_LIN_AB_DEFAULTS.partners;
  if (linPartners !== 'global' && linPartners !== 'staged') throw new Error(`Unknown cloth contactLinearizationAB.partners ${String(linPartners)}`);
  const linSlots = ab.stageSlots ?? CLOTH_CONTACT_LIN_AB_DEFAULTS.stageSlots;
  if (!(Number.isInteger(linSlots) && linSlots >= 4 && linSlots <= 512 && (linSlots & (linSlots - 1)) === 0))
    throw new Error(`Cloth contactLinearizationAB.stageSlots must be a power of two from 4 to 512, got ${String(linSlots)}`);
  const staged = linMode !== 'off' && linPartners === 'staged';
  const pcg = compileClothPCGPatches(model, stencil, clothPCGSharedCap(workgroupStorageBytes - (staged ? 12 * linSlots : 0)));
  const parts = [t.vertexFaceOffsets, t.vertexFaces, bendOffsets, bendEntries, t.vertexEdgeOffsets, t.vertexEdges, triangles, t.edges, stencil.offsets, stencilRecords,
    pcg.table, pcg.halo, pcg.columns, pcg.faceSlots, pcg.edgeSlots, pcg.stencilDest, pcg.rows, pcg.vertexSlot];
  const topoBase: number[] = [];
  let words = 0;
  for (const p of parts) { words = align(words, 64); topoBase.push(words); words += p.length; }
  const topo = new Uint32Array(Math.max(align(words, 4), 4));
  parts.forEach((p, i) => topo.set(p, topoBase[i]));
  const restCounts = [T, T, R, E, N, N, 2 * M, 4 * S, N], restBase: number[] = [];
  let records = 0;
  for (const c of restCounts) { restBase.push(records); records += c; }
  const rest = new Float32Array(4 * Math.max(records, 1));
  for (let f = 0; f < T; f++) {
    rest.set(t.faceDmInv.subarray(4 * f, 4 * f + 4), 4 * (restBase[0]! + f));
    rest.set([t.faceArea_m2[f]!, model.faceDamping_s[f]!], 4 * (restBase[1]! + f));
  }
  for (let r = 0; r < R; r++) rest.set([t.bendStiffness_N_m3[r]!, model.bendDamping_s[r]!], 4 * (restBase[2]! + r));
  const diagonalRecord = restBase[8]!;
  for (let v = 0; v < N; v++) rest.set(stencil.diagonal.subarray(2 * v, 2 * v + 2), 4 * (diagonalRecord + v));
  let strainLimited = false;
  for (let e = 0; e < E; e++) { rest.set([t.edgeRestLength_m[e]!, model.edgeStrainLimit[e]!], 4 * (restBase[3]! + e)); strainLimited ||= model.edgeStrainLimit[e]! > 0; }
  const restPos = t.data.restPositions_m;
  for (let v = 0; v < N; v++) {
    if (t.groups[v]! >= 2 ** 24) throw new Error('Cloth attachment groups must be below 2^24');
    rest.set([t.mass_kg[v]!, model.elasticStiffness_N_m[v]!, model.vertexLength_m[v]!, t.groups[v]!], 4 * (restBase[4]! + v));
    rest.set([restPos[3 * v]! - origin[0], restPos[3 * v + 1]! - origin[1], restPos[3 * v + 2]! - origin[2]], 4 * (restBase[5]! + v));
  }
  model.membrane.forEach((c, m) => rest.set([c.c11, c.c22, c.c12, c.g, c.softWarp, c.softWeft, c.ratio, 0], 4 * (restBase[6]! + 2 * m)));
  model.scripts.forEach((s, i) => {
    const kind = CLOTH_SCRIPT_KIND[s.kind];
    if (kind === undefined) throw new Error(`Unknown cloth attachment script kind ${String(s.kind)}`);
    if (!(s.end_s > s.start_s)) throw new Error(`Cloth attachment script ${i} needs end_s > start_s`);
    if (s.kind === 'oscillate' && !(s.period_s! > 0)) throw new Error(`Cloth oscillate script ${i} needs a positive period`);
    if (s.kind === 'rotate' && !(Math.hypot(...s.vector) > 0 && Number.isFinite(s.angle_rad))) throw new Error(`Cloth rotate script ${i} needs an axis and an angle`);
    const o = s.origin_m ?? [0, 0, 0];
    rest.set([kind, s.group, s.start_s, s.end_s, ...s.vector, s.angle_rad ?? 0, o[0] - origin[0], o[1] - origin[1], o[2] - origin[2], s.period_s ?? 0,
      s.easing === 'cosine' ? 1 : 0, 0, 0, 0], 4 * (restBase[7]! + 4 * i));
  });
  let damped = false;
  for (let f = 0; f < T; f++) damped ||= model.faceDamping_s[f]! > 0;
  for (let r = 0; r < R; r++) damped ||= model.bendDamping_s[r]! > 0;
  const stride = align(N, CLOTH_SEGMENT_ALIGN), workgroups = Math.ceil(N / CLOTH_WORKGROUP);
  const edgeDualRecord = CLOTH_STATE_SEGMENTS * stride, dampFaceRecord = edgeDualRecord + align(E, CLOTH_SEGMENT_ALIGN);
  const partialRecord = dampFaceRecord + (damped ? align(2 * T, CLOTH_SEGMENT_ALIGN) : 0);
  const clockRecord = partialRecord + align(2 * workgroups, CLOTH_SEGMENT_ALIGN);
  const externalRecord = options.external ? clockRecord + CLOTH_SEGMENT_ALIGN : -1, frameRecord = options.external ? externalRecord + CLOTH_EXT_SEGMENTS * stride : -1;
  const stateRecords = options.external ? frameRecord + CLOTH_EXT_FRAMES * CLOTH_EXT_FRAME_RECORDS : clockRecord + CLOTH_SEGMENT_ALIGN;
  const params = new Uint32Array(PARAM_WORDS), paramsF = new Float32Array(params.buffer);
  // Params: n, topo0 (vertex faces, bending rows), topo1 (vertex edges), topo2 (triangles, edges, stencil offsets), rest0, rest1, flags, state0, state1.
  params.set([N, T, E, N, ...topoBase.slice(0, 4), topoBase[4]!, topoBase[5]!, 0, 0, topoBase[6]!, topoBase[7]!, topoBase[8]!, 0, ...restBase.slice(0, 8),
    S, options.integrator === 'bdf2' ? 1 : 0, strainLimited ? 1 : 0, workgroups, stride, edgeDualRecord, partialRecord, clockRecord, dampFaceRecord, 0, damped ? 1 : 0, 0]);
  const guess = CLOTH_INITIAL_GUESS[options.initialGuess ?? 'inertial'];
  if (guess === undefined) throw new Error(`Unknown cloth initial guess ${String(options.initialGuess)}`);
  paramsF.set([...options.gravity_m_s2, options.dt_s, time_s, 0, guess, 0], PARAM_GRAVITY);
  params.set([0, 0, 0, diagonalRecord], PARAM_BEND);
  if (options.external) {
    const x = options.external;
    if (!(x.kc_N_m > 0 && Number.isFinite(x.kc_N_m) && x.radius_m > 0 && Number.isFinite(x.radius_m))) throw new Error('Cloth external terms need a positive finite contact stiffness and radius');
    // The frame count is the live table's (ClothGPUSolver.setExternalFrames); none until frames are set.
    params.set([externalRecord, 0, 1, frameRecord], PARAM_EXT);
    // The penalty a contact point (vertex or face point): the areal stiffness the document authors (external-wgsl.ts).
    paramsF.set([x.kc_N_m / CLOTH_EXT_POINTS_PER_VERTEX, x.radius_m, options.dt_s, CLOTH_FRICTION_EPS_V_M_S * options.dt_s], PARAM_EXTK);
  }
  // nw: segments, face records, assembled blocks and bending entries, line-search partials, PCG partials and scalars, control.
  const newtonFaces = clothNewtonSegmentCount(!!options.contact) * stride, newtonBlocks = align(newtonFaces + 3 * T + (options.external ? CLOTH_EXT_FACE_RECORDS * T : 0), CLOTH_SEGMENT_ALIGN);
  const newtonBends = newtonBlocks + pcg.blockRecords, newtonPartials = align(newtonBends + pcg.bendRecords, CLOTH_SEGMENT_ALIGN);
  const pcgPartials = align(newtonPartials + CLOTH_NEWTON_TRIAL_RECORDS * workgroups, CLOTH_SEGMENT_ALIGN);
  const pcgScalars = pcgPartials + CLOTH_PCG_PARTIALS * pcg.patches;
  // The compiled contact linearization: a header per vertex, a total per patch, with staged partners the patches' slot
  // keys (four a record), the pool; before the control block, which stays last.
  const linHead = align(pcgScalars + CLOTH_PCG_SCALARS, CLOTH_SEGMENT_ALIGN), linPatch = linHead + stride;
  const linKeys = linPatch + pcg.patches, linPool = align(linKeys + (staged ? pcg.patches * linSlots / 4 : 0), CLOTH_SEGMENT_ALIGN);
  const contactLin: ClothContactLinLayout | undefined = linMode === 'off' ? undefined : { mode: linMode, head: linHead, patch: linPatch, pool: linPool, records: linPerVertex * N,
    overflow: linOverflow, ...(staged ? { staged: { keys: linKeys, slots: linSlots } } : {}),
    ...(linMode === 'factorized' ? { contrib: align(linPool + linPerVertex * N, CLOTH_SEGMENT_ALIGN) } : {}) };
  const newtonControl = align(contactLin ? (contactLin.contrib !== undefined ? contactLin.contrib + Math.ceil(contactLin.records / 6) : linPool + contactLin.records) : pcgScalars + CLOTH_PCG_SCALARS, CLOTH_SEGMENT_ALIGN);
  // The patch table's relative offsets become absolute: halo and columns (topo words), blocks and bending entries (nw records).
  for (let p = 0; p < pcg.patches; p++) {
    const w = topoBase[10]! + CLOTH_PCG_PATCH_WORDS * p;
    topo[w + 3]! += topoBase[11]!; topo[w + 4]! += newtonBlocks; topo[w + 5]! += newtonBends; topo[w + 6]! += topoBase[12]!;
  }
  params.set([newtonFaces, newtonPartials, workgroups, newtonControl, topoBase[9]! / 4], PARAM_NEWTON);
  params.set([topoBase[10]!, topoBase[13]!, topoBase[14]!, topoBase[15]!, pcgPartials, pcg.patches, pcgScalars, 0, topoBase[16]!, topoBase[17]!, 0, 0], PARAM_NEWTON + 8);
  return { topo, rest, trianglesWord: topoBase[6]!, edgesWord: topoBase[7]!, params, strainLimited, damped, stride, edgeDualRecord,
    dampFaceRecord, partialRecord, clockRecord, stateRecords, newtonRecords: newtonControl + CLOTH_SEGMENT_ALIGN, externalRecord, frameRecord,
    pcg: { shared: pcg.shared, maxK1: pcg.maxK1, maxK2: pcg.maxK2, patches: pcg.patches, maxHalo: pcg.maxHalo, ...(contactLin ? { contactLin } : {}) } };
}

const NEWTON_KERNELS = ['nwBeginStep', 'nwFaces', 'nwGradient', 'pcgStep', 'pcgSolve', 'nwTrial', 'nwModel', 'nwChoose', 'nwApply', 'nwEdgeDuals'] as const;
/** With contact: the projected arc's trial moves (after the filter hook, before nwTrial). */
const CONTACT_NEWTON_KERNELS = ['nwProject', 'nwAccept'] as const;
/** With newton.contactLinearization: the compiled contact records' count and build (after nwGradient). */
const CONTACT_LIN_KERNELS = ['nwLinCount', 'nwLinBuild'] as const;
/** With newton.contactLinearization: the PCG iteration's rows of the patches the pool could not hold (after pcgStep). */
const CONTACT_LIN_PCG_KERNELS = ['pcgStepOverflow'] as const;
/** With contact: the BDF2 restart's scans of C2's contact state. */
const RESTART_KERNELS = ['restartScan', 'onsetScan'] as const;
/** With external terms: an attachment's anchors, and the step end's frame reactions and contact onsets. */
const EXTERNAL_KERNELS = ['extNormals', 'extBegin', 'extEnd', 'extBodyPrep', 'extBodyDir', 'extFaceEval', 'extFrictionLag'] as const;
type Kernel = typeof EXTERNAL_KERNELS[number] | 'nwTrialHead' | 'nwTrialTail' | 'nwTrialHeadGate' | typeof CLOTH_MG_KERNELS[number] | 'grabBegin' | 'beginStep' | 'frameElements' | 'frame' | 'diagnose' | 'reduceDiagnostics' | 'finishStep' | typeof NEWTON_KERNELS[number] | typeof RESTART_KERNELS[number] | typeof CONTACT_NEWTON_KERNELS[number] | typeof CONTACT_LIN_KERNELS[number] | typeof CONTACT_LIN_PCG_KERNELS[number];
/** A batch's shared launch state (ClothGPUSolver.compileBatched). */
interface ClothSolverBatchShared {
  readonly pipelines: Record<Kernel, GPUComputePipeline>;
  readonly bindGroup: GPUBindGroup;
  readonly linGroup?: GPUBindGroup;
  readonly combine?: { readonly pipeline: GPUComputePipeline; readonly group: GPUBindGroup; readonly combined: GPUBuffer };
  /** nwLinBuild wrote the overflow counts since the last combine (encode order). */
  linDirty: boolean;
}
const KERNELS: readonly Kernel[] = ['grabBegin', 'beginStep', 'frameElements', 'frame', 'diagnose', 'reduceDiagnostics', 'finishStep', ...NEWTON_KERNELS];

export class ClothGPUSolver {
  readonly N: number; readonly T: number; readonly E: number;
  readonly positions: GPUBuffer; readonly state: GPUBuffer; readonly status: GPUBuffer; readonly topo: GPUBuffer;
  private readonly rest: GPUBuffer; private readonly params: GPUBuffer; private readonly dispatch: GPUBuffer;
  /** The Newton-PCG work buffer. */
  private readonly newtonWork: GPUBuffer;
  readonly method: ClothSolverMethod = 'newton';
  private readonly newton: Required<ClothNewtonOptions>;
  /** With contact: the BDF2 history restarts after a contact onset (restartScan, onsetScan). */
  private readonly restarts: boolean;
  readonly tables: ClothGPUTables;
  private pipelines!: Record<Kernel, GPUComputePipeline>;
  private bindGroup!: GPUBindGroup;
  /** The indirect overflow (the compiled modes' own): pcgStepOverflow's dispatch (16 B: workgroups, 1, 1, 0; copies for
   * harness reads and writes only) and its group. */
  private readonly linArgs?: GPUBuffer;
  private linArgsGroup?: GPUBindGroup;
  /** Scene time at clock step 0 (load and undo restart the step count). */
  private timeBase = 0;
  diagnostics: boolean;
  hooks: ClothStepHooks;
  /** A grab set since the last step: the next step first takes its anchors from the live pose (grabBegin). */
  private grabAnchorsPending = false;
  private grabHeld = false;
  /** External terms: the vertex segments as last set (uploadState zeroes the state buffer and restores them), the
   * live frame count, and whether the next step begins attachments (extBegin). */
  private externalVertices?: Float32Array<ArrayBuffer>;
  private externalFrames = 0;
  /** Whether any of the step's frames is a dynamic body (the joint step's extBodyPrep and extBodyDir run). */
  private externalDynamic = false;
  /** Whether the frames carry friction, and whether the friction slots hold last step's (extFrictionLag clears them). */
  private externalFriction = false;
  private externalFrictionLive = false;
  /** The sampled geometry slots whose contact fields are packed into the state buffer (ClothExternalOptions.sampledSlots). */
  private readonly sampledSlots: ReadonlySet<number>;
  private externalAnchorsPending = false;
  private externalNormalsPending = false;
  /** Every attachment begins at the next setExternalFrames (after setExternalVertices or a new state); a step encoded
   * before it fails explicitly rather than hold its vertices to anchors never taken. */
  private externalBeginAll = false;
  private externalAttached = false;
  /** Batched: the slot, each arena's byte offset of the slot, and the batch's shared launch state. */
  readonly batchSlot?: ClothBatchSlot;
  private readonly base = { positions: 0, state: 0, status: 0, topo: 0, newton: 0 };
  private slotBytes = { positions: 0, state: 0, status: 0, topo: 0, rest: 0, newton: 0 };
  private batched?: ClothSolverBatchShared;

  private constructor(private readonly device: GPUDevice, readonly model: ClothSolverModel, readonly options: ClothGPUSolverOptions) {
    const t = model.topology;
    this.N = t.vertexCount; this.T = t.faceCount; this.E = t.edgeCount;
    if (!(options.dt_s > 0)) throw new Error('Cloth solver needs a positive step');
    if (options.method !== undefined && options.method !== 'newton') throw new Error(`Unknown cloth solver method ${String(options.method)}`);
    const o = options.newton;
    if (!o || !(Number.isInteger(o.iterations) && o.iterations >= 1) || !(Number.isInteger(o.pcgIterations) && o.pcgIterations >= 1))
      throw new Error('Cloth Newton solver needs integer caps newton.iterations >= 1 and newton.pcgIterations >= 1');
    this.newton = { ...CLOTH_NEWTON_DEFAULTS, ...o };
    if (!(this.newton.pcgTolerance >= 0 && this.newton.residualTolerance >= 0 && this.newton.velocityTolerance_m_s >= 0)) throw new Error('Cloth Newton tolerances must be non-negative');
    if (this.newton.stop !== 'floor' && this.newton.stop !== 'tolerance') throw new Error(`Unknown cloth Newton stop ${String(this.newton.stop)}`);
    if (!(this.newton.forcingMax >= 0 && this.newton.forcingMax < 1)) throw new Error(`Cloth Newton forcingMax must be in [0, 1), got ${this.newton.forcingMax}`);
    if(this.options.lazyLineSearch && this.newton.trustRegion !== 'off') throw new Error('Lazy line search requires ordinary Armijo mode');
    if(this.options.lazyLineSearch !== undefined && ![1,2].includes(this.options.lazyLineSearch)) throw new Error('Unknown lazy line search prefix');
    if (this.newton.trustRegion !== 'off' && this.newton.trustRegion !== 'hybrid') throw new Error(`Unknown cloth Newton trustRegion ${String(this.newton.trustRegion)}`);
    if (options.multigrid && this.newton.trustRegion === 'hybrid') throw new Error('Cloth multigrid requires the PSD line-search operator; hybrid trust region is unsupported');
    if (this.newton.activeSet !== 'on' && this.newton.activeSet !== 'off') throw new Error(`Unknown cloth Newton activeSet ${String(this.newton.activeSet)}`);
    if (this.newton.contactLinearization !== 'off' && this.newton.contactLinearization !== 'factorized' && this.newton.contactLinearization !== 'blocks')
      throw new Error(`Unknown cloth Newton contactLinearization ${String(this.newton.contactLinearization)}`);
    // Contact enters Newton as global terms: its line-search filter bounds every direction and re-detection runs between iterations.
    if (options.contact && !(options.contact.state && options.hooks?.filter && options.hooks.afterNewtonStep && options.hooks.stepEnd))
      throw new Error('Cloth Newton solver with contact needs the contact state (contact.state) and hooks.filter, hooks.afterNewtonStep and hooks.stepEnd');
    // With contact: the contact records and the contact state (the per-stage limit is 10 storage buffers; nwLinCount and
    // nwLinBuild with the indirect overflow bind 7 + 2 + the args, within it).
    if (options.external && (options.proximity || this.newton.trustRegion !== 'off'))
      throw new Error('Cloth external terms take the line-search Newton with OGC contact or none (no I-Cloth proximity terms, no hybrid trust region)');
    if (options.proximity && (options.contact || options.multigrid || this.newton.trustRegion !== 'off' || options.lazyLineSearch))
      throw new Error('Cloth proximity terms take the line-search Newton alone: no OGC contact, multigrid, hybrid trust region or lazy line search');
    this.restarts = !!options.contact || !!options.proximity?.state;
    if (options.batch && (options.proximity || options.multigrid)) throw new Error('A batched cloth solver takes OGC contact or none (no I-Cloth proximity terms, no multigrid)');
    if (options.batch && options.contact && !(options.contact.slotBytes && options.contact.stateSlotBytes)) throw new Error('A batched cloth solver needs a batched detector (contact.slotBytes)');
    this.batchSlot = options.batch;
    const need = CLOTH_SOLVER_STORAGE_BUFFERS + (options.contact ? 3 : 0) + (options.proximity ? 1 : 0) + (options.proximity?.state ? 1 : 0);
    if (device.limits.maxStorageBuffersPerShaderStage < need)
      throw new Error(`Cloth solver needs ${need} storage buffers per stage; the device grants ${device.limits.maxStorageBuffersPerShaderStage}`);
    this.diagnostics = !!options.diagnostics; this.hooks = options.hooks ?? {};
    const packed = packClothGPUTables(model, options.origin_m, options, options.solverState?.time_s ?? 0, device.limits.maxComputeWorkgroupStorageSize);
    this.tables = options.multigrid ? withClothMultigrid(packed, model, options.multigridAggregateSize, options.multigridFusedRows) : packed;
    const label = options.label ?? 'Cloth', storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const batch = options.batch?.batch, slot = options.batch?.slot ?? 0;
    const make = (name: string, bytes: number, usage = storage, slotAlign = 256) => {
      if (!batch) return device.createBuffer({ label: `${label} ${name}`, size: Math.max(256, align(bytes, 256)), usage });
      const a = batch.arena('solver', name, bytes, usage, slotAlign);
      return a.buffer;
    };
    const stride = (bytes: number, slotAlign = 256) => batch ? Math.max(slotAlign, align(bytes, slotAlign)) : 0;
    this.positions = make('positions', 16 * this.tables.stride);
    // With external terms the state buffer ends with the frames' cut region and the sampled bodies' cloth contact
    // fields (extCutBase, extFieldBase; contact-field.ts): written here and by setExternalFrames, never by uploadState
    // (stateRecords only). The fields are sized here once and never grown; a cut writes only its cut records. In a
    // batch the region rides in the document's own state slot (every member of a batch packs the same slots).
    const sampledSlots = options.external?.sampledSlots ?? [];
    const fields = sampledSlots.length ? packClothContactFields(sampledSlots, options.external!.radius_m) : undefined;
    this.sampledSlots = new Set(sampledSlots);
    const tail = options.external ? CLOTH_EXT_CUT_RECORDS + (fields ? fields.data.length / 4 : 0) : 0;
    this.state = make('state', 16 * (this.tables.stateRecords + tail));
    if (fields) writeBufferChunked(device.queue, this.state, 16 * (this.tables.stateRecords + CLOTH_EXT_CUT_RECORDS), fields.data);
    this.status = make('status', 4 * CLOTH_STATUS_WORDS);
    this.topo = make('topology', 4 * this.tables.topo.length);
    this.rest = make('rest data', 4 * this.tables.rest.length);
    this.params = make('params', 4 * PARAM_WORDS, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 16);
    this.newtonWork = make('newton work', 16 * this.tables.newtonRecords);
    this.slotBytes = { positions: stride(16 * this.tables.stride), state: stride(16 * (this.tables.stateRecords + tail)), status: stride(4 * CLOTH_STATUS_WORDS),
      topo: stride(4 * this.tables.topo.length), rest: stride(4 * this.tables.rest.length), newton: stride(16 * this.tables.newtonRecords) };
    this.base = { positions: slot * this.slotBytes.positions, state: slot * this.slotBytes.state, status: slot * this.slotBytes.status, topo: slot * this.slotBytes.topo, newton: slot * this.slotBytes.newton };
    if (this.tables.pcg.contactLin?.overflow === 'indirect') {
      // One dimension of workgroups: the count is at most the patches.
      if (this.tables.pcg.patches > device.limits.maxComputeWorkgroupsPerDimension)
        throw new Error(`Cloth contact linearization's indirect overflow needs at most ${device.limits.maxComputeWorkgroupsPerDimension} PCG patches, got ${this.tables.pcg.patches}`);
      const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
      this.linArgs = batch ? batch.arena('solver', 'contact linearization args', 16, usage).buffer : device.createBuffer({ label: `${label} contact linearization args`, size: 16, usage });
    }
    {
      const P = new Uint32Array(this.tables.params.buffer, 4 * PARAM_NEWTON, 20), F = new Float32Array(P.buffer, P.byteOffset, 20);
      const g = options.gravity_m_s2, gg = g[0] ** 2 + g[1] ** 2 + g[2] ** 2;
      let m2 = 0; for (let v = 0; v < this.N; v++) if (!(t.groups[v]! > 0)) m2 += t.mass_kg[v]! ** 2;
      F[5] = this.newton.pcgTolerance ** 2; F[6] = this.newton.residualTolerance ** 2 * m2 * gg; F[15] = this.newton.velocityTolerance_m_s;
      F[18] = this.newton.forcingMax ** 2; P[19] = this.newton.stop === 'floor' ? 1 : 0;
    }
    // One dispatch record per PCG dispatch i = 0 .. pcgIterations: (0, N, i, 0).
    const dispatches = Math.max(this.newton.pcgIterations + 1, 2 * (this.tables.pcg.multigrid?.levels.length ?? 0) + 1);
    this.dispatch = batch ? batch.sharedBuffer('solver', 'dispatch records', CLOTH_DISPATCH_STRIDE * dispatches, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)
      : make('dispatch records', CLOTH_DISPATCH_STRIDE * dispatches, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    writeBufferChunked(device.queue, this.topo, 0, this.tables.topo);
    writeBufferChunked(device.queue, this.rest, 0, this.tables.rest);
    const records = new ArrayBuffer(CLOTH_DISPATCH_STRIDE * dispatches);
    for (let i = 0; i < dispatches; i++) new Uint32Array(records, CLOTH_DISPATCH_STRIDE * i, 4).set([0, this.N, i, 0]);
    writeBufferChunked(device.queue, this.dispatch, 0, new Uint8Array(records));
    this.uploadState(options.positions_m ?? t.data.restPositions_m, options.velocities_m_s, options.solverState);
  }

  static async create(device: GPUDevice, model: ClothSolverModel, options: ClothGPUSolverOptions): Promise<ClothGPUSolver> {
    const b = options.batch;
    if (b && b.batch.solvers[b.slot]) throw new Error(`Cloth batch slot ${b.slot} already holds a solver`);
    // A batched solver's queue writes and readbacks land in its own slot of every arena.
    const solver = new ClothGPUSolver(b ? b.batch.slotDevice(b.slot, 'solver') : device, model, options);
    await solver.compile();
    if (b) b.batch.solvers[b.slot] = solver;
    return solver;
  }

  /** Encode one step of every active document of `batch` into `pass` (one launch each serves them all). */
  static encodeBatchStep(batch: ClothBatch, pass: GPUComputePassEncoder, split?: (pass: GPUComputePassEncoder) => GPUComputePassEncoder): GPUComputePassEncoder {
    const lead = batch.activeSlots.map(s => batch.solvers[s] as ClothGPUSolver)[0];
    if (!lead) return pass;
    return lead.encodeStepAll(pass, split);
  }
  /** The documents a launch of this solver serves: the batch's active members, or itself. */
  private cohort(): ClothGPUSolver[] {
    const b = this.batchSlot;
    return b ? b.batch.activeSlots.map(s => b.batch.solvers[s] as ClothGPUSolver) : [this];
  }
  /** Byte offset of the slot in the status arena (0 unbatched): the status words a mirror copies. */
  get statusOffset(): number { return this.base.status; }
  /** A batched status word (the conditional kernels' pending flags). */
  private writeBatchStatus(word: number, value: number): void {
    if (this.batchSlot) this.device.queue.writeBuffer(this.status, 4 * word, new Uint32Array([value]));
  }

  get strainLimited(): boolean { return this.tables.strainLimited; }
  /** Slices other consumers bind: velocities (C2), normals and triangles (render), canonical edges (C2). */
  get velocities(): GPUBufferBinding { return { buffer: this.state, offset: this.base.state + 16 * CLOTH_STATE.velocity * this.tables.stride, size: 16 * this.tables.stride }; }
  get normals(): GPUBufferBinding { return { buffer: this.state, offset: this.base.state + 16 * CLOTH_STATE.normal * this.tables.stride, size: 16 * this.tables.stride }; }
  get triangles(): GPUBufferBinding { return { buffer: this.topo, offset: this.base.topo + 4 * this.tables.trianglesWord, size: 16 * Math.max(this.T, 1) }; }
  get edges(): GPUBufferBinding { return { buffer: this.topo, offset: this.base.topo + 4 * this.tables.edgesWord, size: 16 * Math.max(this.E, 1) }; }
  get positionsBinding(): GPUBufferBinding { return { buffer: this.positions, offset: this.base.positions, size: 16 * this.tables.stride }; }
  /** Batched: the slot strides (bytes) of the positions, state and Newton arenas (the detector's view of them). */
  get batchStrides(): { positions: number; state: number; newton: number } | undefined {
    return this.batchSlot ? { positions: this.slotBytes.positions, state: this.slotBytes.state, newton: this.slotBytes.newton } : undefined;
  }
  /** Scene time of clock step 0 (the uploaded state's clock). */
  get startTime_s(): number { return this.timeBase; }
  /** x_t of the step in flight (the positions at the start of the step); C2's detector binds it. */
  get stepStart(): GPUBufferBinding { return { buffer: this.state, offset: this.base.state + 16 * CLOTH_STATE.xt * this.tables.stride, size: 16 * this.tables.stride }; }
  /** The step's inertial target y (vec4 per vertex, cloth-local metres; a pinned vertex's is its attachment target), set by the frame pass. */
  get inertialTarget(): GPUBufferBinding { return { buffer: this.state, offset: this.base.state + 16 * CLOTH_STATE.y * this.tables.stride, size: 16 * this.tables.stride }; }
  /** Newton: the direction d of the iteration in flight (vec4 per vertex), which C2's line-search filter reads. */
  get newtonDirection(): GPUBufferBinding {
    return { buffer: this.newtonWork, offset: this.base.newton + 16 * CLOTH_NEWTON_SEGMENTS.d * this.tables.stride, size: 16 * this.tables.stride };
  }

  /** Newton: the control records C2's re-detection reads after each step: the first (vec4: done, PCG done, the accepted
   * step alpha, Newton iterations of the step) for its level, and control + 2 (the active set, and in .w the vertices a
   * travel bound holds at the accepted trial: the cap-aware done rule's signal for a new round). */
  get newtonControl(): GPUBufferBinding {
    return { buffer: this.newtonWork, offset: this.base.newton + 16 * (this.tables.newtonRecords - CLOTH_SEGMENT_ALIGN), size: 16 * 3 };
  }

  private kernelList(): readonly Kernel[] {
    const contact = this.options.contact;
    return [...KERNELS, ...(this.options.lazyLineSearch ? ['nwTrialHead','nwTrialHeadGate','nwTrialTail'] as const : []), ...(this.tables.pcg.multigrid ? CLOTH_MG_KERNELS : []), ...(contact ? [...RESTART_KERNELS, ...CONTACT_NEWTON_KERNELS] : this.restarts ? RESTART_KERNELS : []), ...(this.tables.pcg.contactLin ? [...CONTACT_LIN_KERNELS, ...CONTACT_LIN_PCG_KERNELS] : []), ...(this.options.external ? EXTERNAL_KERNELS : [])];
  }
  private solverSource(): string {
    const d = this.device, contact = this.options.contact, proximity = this.options.proximity;
    const subgroups = d.features.has('subgroups') && (d.adapterInfo?.subgroupMinSize ?? 0) >= 16;
    const baseSource = clothSolverWGSL({ contactBlock: contact?.wgsl, pcg: this.tables.pcg, subgroups, trustRegion: this.newton.trustRegion === 'hybrid', activeSet: this.newton.activeSet === 'on', verifies: !!contact?.verifies, external: !!this.options.external, ...(proximity ? { proximityBlock: proximity.wgsl, restartState: !!proximity.state } : {}) });
    return this.options.lazyLineSearch ? withLazyClothLineSearch(baseSource, this.options.lazyLineSearch) : baseSource;
  }

  /**
   * A batched solver's launch state, shared by the batch (built by its first member): the source rewritten for the
   * batch's slots (batch-wgsl.ts), one bind group over the arenas, and the indirect overflow's combine.
   */
  private async compileBatched(): Promise<void> {
    const b = this.batchSlot!.batch, d = this.device, B = CLOTH_BINDING, C = GPUShaderStage.COMPUTE, contact = this.options.contact;
    const source = this.solverSource(), kernels = this.kernelList(), lin = !!this.linArgs;
    const has = (name: string) => new RegExp(`\\bfn\\s+${name}\\s*\\(`).test(source);
    const status = (w: number) => `atomicLoad(&status[${w}u])`;
    const gates: Record<string, string> = {
      grabBegin: `if (${status(BATCH_STATUS.grab)} == 0u) { return; }`,
      beginStep: `atomicStore(&status[${BATCH_STATUS.grab}u], 0u); atomicStore(&status[${BATCH_STATUS.normals}u], 0u);`,
      nwBeginStep: `atomicStore(&status[${BATCH_STATUS.anchors}u], 0u);`,
      ...(this.options.external ? { extNormals: `if (${status(BATCH_STATUS.normals)} == 0u) { return; }`, extBegin: `if (${status(BATCH_STATUS.anchors)} == 0u) { return; }`, extEnd: 'if (P.ext.y == 0u) { return; }' } : {}),
    };
    for (const name of Object.keys(gates)) if (!has(name)) throw new Error(`Cloth batch: the solver source has no ${name}`);
    const o = BATCH_STATUS.own;
    const batchedSource = clothBatchWGSL(source, {
      capacity: CLOTH_BATCH_SLOTS, docBinding: BATCH_DOC_BINDING, uniforms: { [B.params]: 4 * PARAM_WORDS },
      arenas: { [B.positions]: { bytes: this.slotBytes.positions }, [B.state]: { bytes: this.slotBytes.state }, [B.status]: { bytes: this.slotBytes.status },
        [B.topo]: { bytes: this.slotBytes.topo }, [B.topo4]: { bytes: this.slotBytes.topo }, [B.rest]: { bytes: this.slotBytes.rest }, [B.newton]: { bytes: this.slotBytes.newton },
        ...(contact ? { [B.contact]: { bytes: contact.slotBytes! }, [B.contactState]: { bytes: contact.stateSlotBytes! } } : {}),
        ...(lin ? { [`${CLOTH_CONTACT_LIN_ARGS.group}:${CLOTH_CONTACT_LIN_ARGS.binding}`]: { bytes: 256 } } : {}) },
      gates, ...(lin ? { indirect: { pcgStepOverflow: `vec3u(${status(o)}, ${status(o + 1)}, ${status(o + 2)})` } } : {}),
    });
    const key = JSON.stringify({ source: batchedSource, slotBytes: this.slotBytes, N: this.N, T: this.T, E: this.E, strainLimited: this.tables.strainLimited, damped: this.tables.damped,
      patches: this.tables.pcg.patches, newton: this.newton, restarts: this.restarts, external: !!this.options.external, sampled: [...this.sampledSlots], lin, kernels,
      dispatch: this.dispatch.size, contact: contact ? [contact.slotBytes, contact.stateSlotBytes] : null });
    this.batched = await b.share('solver', key, async (): Promise<ClothSolverBatchShared> => {
      const storage = (binding: number, readOnly = false): GPUBindGroupLayoutEntry => ({ binding, visibility: C, buffer: { type: readOnly ? 'read-only-storage' : 'storage' } });
      const entries: GPUBindGroupLayoutEntry[] = [
        { binding: B.params, visibility: C, buffer: { type: 'uniform' } },
        { binding: B.dispatch, visibility: C, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 32 } },
        { binding: BATCH_DOC_BINDING, visibility: C, buffer: { type: 'uniform' } },
        storage(B.positions), storage(B.state), storage(B.status), storage(B.topo, true), storage(B.rest, true), storage(B.topo4, true), storage(B.newton)];
      if (contact) entries.push(storage(B.contact, true), storage(B.contactState, true));
      const layout = d.createBindGroupLayout({ label: 'Cloth batch solver bindings', entries });
      const buffer = (binding: number, buf: GPUBuffer, size?: number): GPUBindGroupEntry => ({ binding, resource: { buffer: buf, size } });
      const bindGroup = d.createBindGroup({ label: 'Cloth batch solver', layout, entries: [
        buffer(B.params, this.params), buffer(B.dispatch, this.dispatch, 32), buffer(BATCH_DOC_BINDING, b.docUniform), buffer(B.positions, this.positions), buffer(B.state, this.state),
        buffer(B.status, this.status), buffer(B.topo, this.topo), buffer(B.rest, this.rest), buffer(B.topo4, this.topo), buffer(B.newton, this.newtonWork),
        ...(contact ? [buffer(B.contact, contact.buffer), buffer(B.contactState, contact.state)] : [])] });
      const module = d.createShaderModule({ label: 'Cloth batch solver', code: batchedSource });
      const pipelineLayout = d.createPipelineLayout({ bindGroupLayouts: [layout] });
      let linLayout = pipelineLayout, linGroup: GPUBindGroup | undefined, combine: ClothSolverBatchShared['combine'];
      if (lin) {
        const group1 = d.createBindGroupLayout({ label: 'Cloth batch contact linearization args', entries: [storage(CLOTH_CONTACT_LIN_ARGS.binding)] });
        linLayout = d.createPipelineLayout({ bindGroupLayouts: [layout, group1] });
        linGroup = d.createBindGroup({ label: 'Cloth batch contact linearization args', layout: group1, entries: [buffer(CLOTH_CONTACT_LIN_ARGS.binding, this.linArgs!)] });
        // The overflow's dispatch: the largest count over the batch, each document's own in its status words.
        const combined = b.sharedBuffer('solver', 'contact linearization combined args', 16, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC);
        const code = clothBatchCombineWGSL([{ words: 64, first: 0, records: 1 }], { strideWords: this.slotBytes.status / 4, word: o, atomic: true });
        const cm = d.createShaderModule({ label: 'Cloth batch overflow combine', code });
        const pipeline = await d.createComputePipelineAsync({ label: 'Cloth pcgStepOverflow combine', layout: 'auto', compute: { module: cm, entryPoint: 'main' } });
        const group = d.createBindGroup({ label: 'Cloth batch overflow combine', layout: pipeline.getBindGroupLayout(0), entries: [
          buffer(0, this.linArgs!), buffer(1, combined), buffer(2, this.status), buffer(3, b.docUniform)] });
        combine = { pipeline, group, combined };
      }
      const linKernels = new Set<Kernel>(CONTACT_LIN_KERNELS);
      const built = await Promise.all(kernels.map(entryPoint => d.createComputePipelineAsync({ label: `Cloth ${entryPoint}`, layout: linKernels.has(entryPoint) ? linLayout : pipelineLayout, compute: { module, entryPoint } }).catch(async error => {
        const info = await module.getCompilationInfo();
        throw new Error(`Cloth batch ${entryPoint}: ${info.messages.map(m => `${m.lineNum}:${m.linePos} ${m.message}`).join("\n") || String(error)}`);
      })));
      const shared: ClothSolverBatchShared = { pipelines: Object.fromEntries(kernels.map((n, i) => [n, built[i]!])) as Record<Kernel, GPUComputePipeline>, bindGroup, ...(linGroup ? { linGroup } : {}), ...(combine ? { combine } : {}), linDirty: true };
      b.maskListeners.add(() => { shared.linDirty = true; });
      return shared;
    });
    this.pipelines = this.batched.pipelines; this.bindGroup = this.batched.bindGroup;
    if (this.batched.linGroup) this.linArgsGroup = this.batched.linGroup;
  }

  private async compile(): Promise<void> {
    if (this.batchSlot) return this.compileBatched();
    const d = this.device, B = CLOTH_BINDING, C = GPUShaderStage.COMPUTE;
    const storage = (binding: number, readOnly = false): GPUBindGroupLayoutEntry => ({ binding, visibility: C, buffer: { type: readOnly ? 'read-only-storage' : 'storage' } });
    const entries: GPUBindGroupLayoutEntry[] = [
      { binding: B.params, visibility: C, buffer: { type: 'uniform' } },
      { binding: B.dispatch, visibility: C, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 32 } },
      storage(B.positions), storage(B.state), storage(B.status), storage(B.topo, true), storage(B.rest, true), storage(B.topo4, true)];
    const contact = this.options.contact;
    entries.push(storage(B.newton));
    if (contact) entries.push(storage(B.contact, true), storage(B.contactState, true));
    const proximity = this.options.proximity;
    if (proximity) entries.push(storage(B.proximity, true));
    if (proximity?.state) entries.push(storage(B.contactState, true));
    const layout = d.createBindGroupLayout({ label: 'Cloth solver bindings', entries });
    const buffer = (binding: number, b: GPUBuffer, size?: number): GPUBindGroupEntry => ({ binding, resource: { buffer: b, size } });
    this.bindGroup = d.createBindGroup({ label: 'Cloth solver', layout, entries: [
      buffer(B.params, this.params), buffer(B.dispatch, this.dispatch, 32), buffer(B.positions, this.positions), buffer(B.state, this.state),
      buffer(B.status, this.status), buffer(B.topo, this.topo), buffer(B.rest, this.rest), buffer(B.topo4, this.topo),
      buffer(B.newton, this.newtonWork),
      ...(contact ? [buffer(B.contact, contact.buffer), buffer(B.contactState, contact.state)] : []),
      ...(proximity ? [buffer(B.proximity, proximity.buffer)] : []),
      ...(proximity?.state ? [buffer(B.contactState, proximity.state)] : [])] });
    // The PCG reductions take two subgroupAdds where the device has subgroups of at least 16 lanes (256 / 16 partials).
    const subgroups = d.features.has('subgroups') && (d.adapterInfo?.subgroupMinSize ?? 0) >= 16;
    const baseSource = clothSolverWGSL({ contactBlock: contact?.wgsl, pcg: this.tables.pcg, subgroups, trustRegion: this.newton.trustRegion === 'hybrid', activeSet: this.newton.activeSet === 'on', verifies: !!contact?.verifies, external: !!this.options.external, ...(proximity ? { proximityBlock: proximity.wgsl, restartState: !!proximity.state } : {}) });
    const module = d.createShaderModule({label:'Cloth solver',code:this.options.lazyLineSearch ? withLazyClothLineSearch(baseSource,this.options.lazyLineSearch) : baseSource});
    const pipelineLayout = d.createPipelineLayout({ bindGroupLayouts: [layout] });
    // The indirect overflow: group 1 (the linearization's) holds pcgStepOverflow's dispatch
    // count, bound by nwLinCount and nwLinBuild alone; pcgStepOverflow keeps the group-0 layout, so the args, its
    // indirect buffer, are outside its dispatch's usage scope.
    let linLayout = pipelineLayout;
    if (this.linArgs) {
      const group1 = d.createBindGroupLayout({ label: 'Cloth contact linearization args', entries: [storage(CLOTH_CONTACT_LIN_ARGS.binding)] });
      linLayout = d.createPipelineLayout({ bindGroupLayouts: [layout, group1] });
      this.linArgsGroup = d.createBindGroup({ label: 'Cloth contact linearization args', layout: group1, entries: [buffer(CLOTH_CONTACT_LIN_ARGS.binding, this.linArgs)] });
    }
    const kernels: readonly Kernel[] = [...KERNELS, ...(this.options.lazyLineSearch ? ['nwTrialHead','nwTrialHeadGate','nwTrialTail'] as const : []), ...(this.tables.pcg.multigrid ? CLOTH_MG_KERNELS : []), ...(contact ? [...RESTART_KERNELS, ...CONTACT_NEWTON_KERNELS] : this.restarts ? RESTART_KERNELS : []), ...(this.tables.pcg.contactLin ? [...CONTACT_LIN_KERNELS, ...CONTACT_LIN_PCG_KERNELS] : []), ...(this.options.external ? EXTERNAL_KERNELS : [])];
    const lin = new Set<Kernel>(CONTACT_LIN_KERNELS);
    const built = await Promise.all(kernels.map(entryPoint => d.createComputePipelineAsync({ label: `Cloth ${entryPoint}`, layout: lin.has(entryPoint) ? linLayout : pipelineLayout, compute: { module, entryPoint } }).catch(async error => {
      const info = await module.getCompilationInfo();
      throw new Error(`Cloth ${entryPoint}: ${info.messages.map(m => `${m.lineNum}:${m.linePos} ${m.message}`).join("\n") || String(error)}`);
    })));
    this.pipelines = Object.fromEntries(kernels.map((n, i) => [n, built[i]!])) as Record<Kernel, GPUComputePipeline>;
  }

  private run(pass: GPUComputePassEncoder, name: Kernel, workgroups: number, record = 0): void {
    if (workgroups <= 0) return;
    const batched = this.batched;
    if (batched) {
      const slots = this.batchSlot!.batch.slots;
      if (!slots) return;
      if (name === 'pcgStepOverflow') {
        // The overflow counts nwLinBuild wrote, combined over the batch once after their last write.
        const c = batched.combine!;
        if (batched.linDirty) { pass.setPipeline(c.pipeline); pass.setBindGroup(0, c.group); pass.dispatchWorkgroups(1); batched.linDirty = false; }
        pass.setPipeline(this.pipelines[name]); pass.setBindGroup(0, this.bindGroup, [CLOTH_DISPATCH_STRIDE * record]);
        pass.dispatchWorkgroupsIndirect(c.combined, 0);
        return;
      }
      pass.setPipeline(this.pipelines[name]);
      pass.setBindGroup(0, this.bindGroup, [CLOTH_DISPATCH_STRIDE * record]);
      if (name === 'nwLinCount' || name === 'nwLinBuild') { pass.setBindGroup(CLOTH_CONTACT_LIN_ARGS.group, this.linArgsGroup!); batched.linDirty = true; }
      const x = Math.min(workgroups, this.device.limits.maxComputeWorkgroupsPerDimension);
      pass.dispatchWorkgroups(x, Math.ceil(workgroups / x), slots);
      return;
    }
    pass.setPipeline(this.pipelines[name]);
    pass.setBindGroup(0, this.bindGroup, [CLOTH_DISPATCH_STRIDE * record]);
    if (this.linArgs) {
      if (name === 'nwLinCount' || name === 'nwLinBuild') pass.setBindGroup(CLOTH_CONTACT_LIN_ARGS.group, this.linArgsGroup!);
      // The patches from the first one the pool could not hold, as nwLinBuild counted them (none: no workgroup).
      else if (name === 'pcgStepOverflow') { pass.dispatchWorkgroupsIndirect(this.linArgs, 0); return; }
    }
    // One workgroup per vertex can exceed a dimension's limit; the kernel folds (x, y) back into one index.
    const x = Math.min(workgroups, this.device.limits.maxComputeWorkgroupsPerDimension);
    pass.dispatchWorkgroups(x, Math.ceil(workgroups / x));
  }
  private threads(n: number): number { return Math.ceil(n / CLOTH_WORKGROUP); }

  /** Whether a mouse grab is held (`setGrab`). */
  get grabbing(): boolean { return this.grabHeld; }

  /**
   * Hold a mouse grab: each listed vertex is pulled by the spring (k/2)|x - (a + D)|^2, where k is its weight times its
   * reference stiffness (m/h^2 + elastic, the scale an AVBD pin starts from), a is where the vertex is at the first
   * step that holds the grab (taken on the GPU, so the grab starts from the live pose) and D is the displacement
   * (`moveGrab`, starting at zero). An implicit energy term like the pins: no substeps, no clamps, stable at any
   * weight. Transient input: never saved or published; `uploadState` and `releaseGrab` drop it. Writes the grab
   * segment and the params uniform (input uploads, no readback); edit time per press, never per step.
   */
  setGrab(vertices: ArrayLike<number>, weights: ArrayLike<number>): void {
    if (vertices.length !== weights.length) throw new Error('Cloth grab needs one weight per vertex');
    if (!vertices.length) throw new Error('Cloth grab needs at least one vertex');
    const segment = new Float32Array(4 * this.tables.stride);
    for (let i = 0; i < vertices.length; i++) {
      const v = vertices[i]!, w = weights[i]!;
      if (!(Number.isInteger(v) && v >= 0 && v < this.N)) throw new Error(`Cloth grab vertex ${v} is not a vertex of this cloth (${this.N})`);
      if (!(w > 0 && Number.isFinite(w))) throw new Error(`Cloth grab weight ${w} must be positive and finite`);
      segment[4 * v + 3] = w;
    }
    writeBufferChunked(this.device.queue, this.state, 16 * CLOTH_STATE.grab * this.tables.stride, segment);
    this.grabAnchorsPending = true; this.grabHeld = true;
    this.writeBatchStatus(BATCH_STATUS.grab, 1);
    this.moveGrab([0, 0, 0]);
  }

  /** The held grab's displacement D from its anchors (metres; world and cloth frames differ by a translation only). */
  moveGrab(displacement_m: ClothVector): void {
    if (!this.grabHeld) return;
    if (!displacement_m.every(Number.isFinite)) throw new Error('Cloth grab displacement must be finite');
    this.device.queue.writeBuffer(this.params, 4 * PARAM_GRAB, new Float32Array([...displacement_m, 1]));
  }

  /** Let go: the cloth carries on with the velocity the grab gave it. */
  releaseGrab(): void {
    if (!this.grabHeld) return;
    this.grabHeld = false; this.grabAnchorsPending = false;
    this.writeBatchStatus(BATCH_STATUS.grab, 0);
    this.device.queue.writeBuffer(this.params, 4 * PARAM_GRAB, new Float32Array(4));
  }

  /** Whether the solver takes external terms (ClothGPUSolverOptions.external). */
  get external(): boolean { return !!this.options.external; }

  private externalSegment(k: number): number { return 16 * (this.tables.externalRecord + k * this.tables.stride); }
  private requireExternal(what: string): void { if (!this.options.external) throw new Error(`Cloth ${what} needs a solver built with external terms`); }

  /**
   * The vertices' external terms (`ClothExternalVertex`; one entry per vertex, undefined: none): attachments by frame
   * slot, drag coefficients and buoyancy. Every attachment set here begins at the next step (its anchors taken from the
   * live pose then, in the frames the next setExternalFrames gives). Edit time (setup, an attachment made or let go),
   * never per step; uploadState keeps them.
   */
  setExternalVertices(vertices: readonly (ClothExternalVertex | undefined)[]): void {
    this.requireExternal('external vertices');
    if (vertices.length !== this.N) throw new Error(`Cloth external terms need one entry per vertex (${this.N}), got ${vertices.length}`);
    const stride = this.tables.stride, data = new Float32Array(8 * stride);
    let attached = false;
    vertices.forEach((x, v) => {
      if (!x) return;
      const weight = x.weight ?? 0, drag = [x.normalDrag ?? 0, x.tangentialDrag ?? 0, x.buoyancy_N ?? 0];
      if (!drag.every(c => Number.isFinite(c)) || drag[0]! < 0 || drag[1]! < 0) throw new Error(`Cloth vertex ${v}: drag coefficients must be finite and non-negative, buoyancy finite`);
      if (x.frame !== undefined || weight !== 0) {
        if (!(Number.isInteger(x.frame) && x.frame! >= 0 && x.frame! < CLOTH_EXT_FRAMES)) throw new Error(`Cloth vertex ${v}: attachment frame ${String(x.frame)} is not a frame slot (0 to ${CLOTH_EXT_FRAMES - 1})`);
        if (!(weight > 0 && Number.isFinite(weight))) throw new Error(`Cloth vertex ${v}: attachment weight ${weight} must be positive and finite`);
        if (this.model.topology.groups[v]! > 0) throw new Error(`Cloth vertex ${v} is pinned by a script; it cannot also be attached to a frame`);
        data[4 * v + 3] = weight; data[4 * (stride + v)] = x.frame! + 1; attached = true;
      }
      data.set(drag, 4 * (stride + v) + 1);
    });
    this.externalVertices = data; this.externalAttached = attached; this.externalBeginAll = attached;
    writeBufferChunked(this.device.queue, this.state, this.externalSegment(CLOTH_EXT.attach), data);
  }

  /**
   * The frames over the next step, slot i = frames[i] (at most CLOTH_EXT_FRAMES), uploaded before the step is encoded
   * (an input upload). `beginning` lists the slots whose attachments begin this step (their anchors are taken at the
   * frame's start pose); after setExternalVertices or a new state every slot begins.
   */
  setExternalFrames(frames: readonly ClothExternalFrame[], beginning: readonly number[] = []): void {
    this.requireExternal('frames');
    if (frames.length > CLOTH_EXT_FRAMES) throw new Error(`Cloth external terms take at most ${CLOTH_EXT_FRAMES} frames, got ${frames.length}`);
    const o = this.options.origin_m, R = CLOTH_EXT_FRAME_RECORDS, F = CLOTH_EXT_FRAME, table = new Float32Array(4 * R * Math.max(frames.length, 1));
    const pending = new Set(beginning), cuts = new Float32Array(12 * CLOTH_EXT_CUTS);
    let dynamic = false, friction = false, cutCount = 0;
    if (this.externalBeginAll) { frames.forEach((_, i) => pending.add(i)); this.externalBeginAll = false; }
    frames.forEach((f, i) => {
      const unit = (q: readonly number[], what: string) => {
        const l = Math.hypot(...q);
        if (!(q.length === 4 && q.every(Number.isFinite) && Math.abs(l - 1) < 1e-3)) throw new Error(`Cloth frame ${i}: ${what} orientation must be a unit quaternion`);
        return q.map(c => c / l);
      };
      const at = (r: number) => 4 * (R * i + r), local = (p: ClothVector, what: string) => {
        if (!p.every(Number.isFinite)) throw new Error(`Cloth frame ${i}: ${what} position must be finite`);
        return [p[0] - o[0], p[1] - o[1], p[2] - o[2]];
      };
      let kind: number = CLOTH_EXT_SHAPE.none, dims = [0, 0, 0], reach = 0;
      const s = f.shape;
      if (s.kind === 'sphere') { kind = CLOTH_EXT_SHAPE.sphere; dims = [s.radius_m, 0, 0]; reach = s.radius_m; }
      else if (s.kind === 'capsule' || s.kind === 'cylinder') { kind = CLOTH_EXT_SHAPE[s.kind]; dims = [s.radius_m, s.halfLength_m, 0]; reach = Math.hypot(s.radius_m + (s.kind === 'capsule' ? s.halfLength_m : 0), s.kind === 'cylinder' ? s.halfLength_m : 0); }
      else if (s.kind === 'box') { kind = CLOTH_EXT_SHAPE.box; dims = [...s.halfExtents_m]; reach = Math.hypot(...s.halfExtents_m); }
      else if (s.kind === 'sampled') {
        if (!this.sampledSlots.has(s.slot)) throw new Error(`Cloth frame ${i}: sampled slot ${s.slot} is not in the solver's sampledSlots`);
        if (!(s.reach_m > 0 && Number.isFinite(s.reach_m))) throw new Error(`Cloth frame ${i}: a sampled body's reach must be positive and finite`);
        kind = CLOTH_EXT_SHAPE.sampled; dims = [s.slot, 0, 0]; reach = s.reach_m;
      }
      else if (s.kind !== 'none') throw new Error(`Cloth frame ${i}: unknown shape kind ${String((s as { kind: unknown }).kind)}`);
      if (!dims.every(d => d >= 0 && Number.isFinite(d)) || (kind !== CLOTH_EXT_SHAPE.none && kind !== CLOTH_EXT_SHAPE.sampled && !(dims[0]! > 0))) throw new Error(`Cloth frame ${i}: shape dimensions must be positive and finite`);
      table.set([...local(f.end.position_m, 'end'), kind], at(F.end));
      table.set(unit(f.end.orientation, 'end'), at(F.endOrientation));
      table.set([...dims, f.contact && kind !== CLOTH_EXT_SHAPE.none ? reach : 0], at(F.shape));
      table.set([...local(f.start.position_m, 'start'), pending.has(i) ? 1 : 0], at(F.start));
      table.set(unit(f.start.orientation, 'start'), at(F.startOrientation));
      if (f.body) {
        const { mass_kg: m, inertia_kg_m2: I } = f.body;
        if (!(m > 0 && Number.isFinite(m) && I.every(c => c > 0 && Number.isFinite(c)))) throw new Error(`Cloth frame ${i}: a body's mass and inertia must be positive and finite`);
        table.set([m, ...I], at(F.body)); dynamic = true;
      }
      if (f.friction !== undefined) {
        if (!(f.friction >= 0 && Number.isFinite(f.friction))) throw new Error(`Cloth frame ${i}: friction must be finite and non-negative, got ${f.friction}`);
        if (f.friction > 0 && f.contact && kind !== CLOTH_EXT_SHAPE.none) { table[at(F.cuts) + 2] = f.friction; friction = true; }
      }
      if (f.cuts?.length) {
        if (cutCount + f.cuts.length > CLOTH_EXT_CUTS) throw new Error(`Cloth frames take at most ${CLOTH_EXT_CUTS} cuts in all, frame ${i} brings the total to ${cutCount + f.cuts.length}`);
        cuts.set(packSolidBoxCuts(f.cuts), 12 * cutCount);
        table.set([3 * cutCount, f.cuts.length], at(F.cuts)); cutCount += f.cuts.length;
      }
      table.set(table.subarray(at(F.end), at(F.end) + 3), at(F.predicted));
      table.set(table.subarray(at(F.endOrientation), at(F.endOrientation) + 4), at(F.predictedOrientation));
    });
    // The joint step's body coupling is a low-rank term summed inside the one-workgroup solve (pcgSolve).
    if (dynamic && (this.tables.pcg.patches !== 1 || this.tables.pcg.multigrid))
      throw new Error(`Cloth frames with dynamic bodies need a one-patch cloth (pcgSolve, at most ${CLOTH_PCG_PATCH} vertices, no multigrid); this cloth has ${this.tables.pcg.patches} patches`);
    this.externalDynamic = dynamic; this.externalFriction = friction;
    for (const i of pending) if (!(Number.isInteger(i) && i >= 0 && i < frames.length)) throw new Error(`Cloth frame slot ${i} is not in the frame list`);
    this.device.queue.writeBuffer(this.state, 16 * this.tables.frameRecord, table);
    if (cutCount) this.device.queue.writeBuffer(this.state, 16 * this.tables.stateRecords, cuts, 0, 12 * cutCount);
    if (frames.length !== this.externalFrames) {
      this.externalFrames = frames.length;
      this.device.queue.writeBuffer(this.params, 4 * (PARAM_EXT + 1), new Uint32Array([frames.length]));
    }
    if (pending.size) { this.externalAnchorsPending = true; this.writeBatchStatus(BATCH_STATUS.anchors, 1); }
  }

  /** The fluid sample segment (vec4 per vertex: fluid velocity xyz m/s, wet fraction w) a fluid sampler writes before each step. */
  get externalFluid(): GPUBufferBinding {
    this.requireExternal('fluid sample');
    return { buffer: this.state, offset: this.base.state + this.externalSegment(CLOTH_EXT.fluid), size: 16 * this.tables.stride };
  }

  /** The fluid sample segment as the last sampler left it (harness reads; never a step path). */
  async readExternalFluid(): Promise<Float32Array> {
    this.requireExternal('fluid sample');
    return new Float32Array(await this.readRange(this.state, this.externalSegment(CLOTH_EXT.fluid), 16 * this.N));
  }

  /** Bytes of the frame table `encodeFrameReactions` copies. */
  get frameTableBytes(): number { return 16 * CLOTH_EXT_FRAME_RECORDS * CLOTH_EXT_FRAMES; }

  /** Copy the frame table (with the last step's reactions) into `staging` at `offset`, for `decodeFrameReactions`. */
  encodeFrameReactions(encoder: GPUCommandEncoder, staging: GPUBuffer, offset = 0): void {
    this.requireExternal('frame reactions');
    encoder.copyBufferToBuffer(this.state, this.base.state + 16 * this.tables.frameRecord, staging, offset, this.frameTableBytes);
  }

  /** The frames' reactions from the copied table: impulses in world axes; a kinematic frame's torque moved to its start
   * position, a dynamic body's about its centre of mass. */
  decodeFrameReactions(table: ArrayBuffer, frames: number): ClothFrameReaction[] {
    const f = new Float32Array(table), R = CLOTH_EXT_FRAME_RECORDS, F = CLOTH_EXT_FRAME, out: ClothFrameReaction[] = [];
    for (let i = 0; i < frames; i++) {
      const at = (r: number, c: number) => f[4 * (R * i + r) + c]!;
      const J: ClothVector = [at(F.linear, 0), at(F.linear, 1), at(F.linear, 2)];
      // A kinematic frame's torque about the start position: tau_start = tau_end + (p_end - p_start) x J. A dynamic body
      // takes J at its centre of mass and the angular impulse about it, which is extEnd's torque about the end pose's
      // centre (where the step held the body), so no moment is moved.
      const d = at(F.body, 0) > 0 ? [0, 0, 0] : [at(F.end, 0) - at(F.start, 0), at(F.end, 1) - at(F.start, 1), at(F.end, 2) - at(F.start, 2)];
      out.push({ linear_N_s: J, angular_N_m_s: [at(F.angular, 0) + d[1]! * J[2] - d[2]! * J[1], at(F.angular, 1) + d[2]! * J[0] - d[0]! * J[2], at(F.angular, 2) + d[0]! * J[1] - d[1]! * J[0]] });
    }
    return out;
  }

  /** Encode exactly one implicit step of length dt into `pass`. */
  private encodeMultigrid(pass: GPUComputePassEncoder, iteration: number) {
    const { levels, fusedLevel } = this.tables.pcg.multigrid!;
    this.run(pass, 'mgInit', this.threads(this.N), iteration);
    const smooth = (l: number) => {
      this.run(pass, 'mgSmooth', this.threads(levels[l]!.n), 2*l);
      this.run(pass, 'mgSmooth', this.threads(levels[l]!.n), 2*l+1);
    };
    for (let l = 0; l < fusedLevel; l++) { smooth(l); this.run(pass, 'mgRestrict', this.threads(levels[l+1]!.n), l); }
    this.run(pass, 'mgCoarseCycle', 1);
    for (let l = fusedLevel - 1; l >= 0; l--) { this.run(pass, 'mgProlong', this.threads(levels[l]!.n), l); smooth(l); }
    this.run(pass, 'mgFinish', this.threads(this.N));
  }

  /**
   * Encode one step into `pass`. With `split`, the step is cut at its stage boundaries (after the frame and its
   * mandatory contact round, then after each Newton iteration but the last): split ends the pass, submits what came
   * before and returns the pass to continue in, so the GPU runs a chunk while the next is encoded (the CPU's encode
   * was ~22 ms of a 200 ms 150^2 step, the GPU idle). The same dispatches in the same order. Returns the pass the
   * step ended in.
   */
  encodeStep(pass: GPUComputePassEncoder, split?: (pass: GPUComputePassEncoder) => GPUComputePassEncoder): GPUComputePassEncoder {
    if (this.batchSlot) throw new Error('A batched cloth document steps with its batch (ClothGPUSolver.encodeBatchStep)');
    return this.encodeStepAll(pass, split);
  }
  /** One step of every document a launch serves (this solver, or its batch's active members). The batch's members
   * share every dispatch: conditional kernels run when any member needs them, each member's own pending word gating
   * its workgroups; per-member settings that change the encoded sequence must agree. */
  private encodeStepAll(pass: GPUComputePassEncoder, split?: (pass: GPUComputePassEncoder) => GPUComputePassEncoder): GPUComputePassEncoder {
    const limited = this.tables.strainLimited, o = this.newton, W = this.threads(this.N), cohort = this.cohort();
    const any = (f: (s: ClothGPUSolver) => boolean) => cohort.some(f);
    const same = <T>(f: (s: ClothGPUSolver) => T, what: string): T => {
      const v = f(cohort[0]!);
      if (cohort.some(s => f(s) !== v)) throw new Error(`Batched cloth documents must agree on ${what} within a step`);
      return v;
    };
    const diagnostics = same(s => s.diagnostics, 'diagnostics'), encodeIterations = same(s => s.encodeIterations, 'encodeIterations');
    const externalDynamic = same(s => s.externalDynamic, 'dynamic external frames'), externalFrames = Math.max(...cohort.map(s => s.externalFrames));
    if (any(s => s.grabAnchorsPending)) { this.run(pass, 'grabBegin', W); for (const s of cohort) s.grabAnchorsPending = false; }
    if (this.restarts) this.run(pass, 'restartScan', W);
    if (any(s => s.externalBeginAll)) throw new Error('Cloth attachments begin in the frames of a setExternalFrames call; a step was encoded before one');
    if (any(s => s.externalNormalsPending)) { this.run(pass, 'extNormals', W); for (const s of cohort) s.externalNormalsPending = false; }
    this.run(pass, 'beginStep', 1);
    if (any(s => s.externalAnchorsPending)) { this.run(pass, 'extBegin', W); for (const s of cohort) s.externalAnchorsPending = false; }
    if (limited || this.tables.damped) this.run(pass, 'frameElements', this.threads(Math.max(limited ? this.E : 0, this.tables.damped ? this.T : 0)));
    this.run(pass, 'frame', W);
    // The body contact's lagged friction at the step start (x_t, the frames' start poses); once more after the frames
    // lose it, to clear the slots.
    if (this.options.external && any(s => s.externalFriction || s.externalFrictionLive)) {
      this.run(pass, 'extFrictionLag', W);
      for (const s of cohort) s.externalFrictionLive = s.externalFriction;
    }
    pass = this.hooks.afterFrame?.(pass, split) ?? pass;
    this.run(pass, 'nwBeginStep', 1);
    const its = Math.max(1, Math.min(o.iterations, encodeIterations ?? o.iterations));
    for (let n = 0; n < its; n++) {
      if (split) pass = split(pass);
      this.run(pass, 'nwFaces', this.threads(this.T));
      // Dynamic frames: each body's block of the joint system at this iterate (before the gradient's Schur right-hand side).
      if (this.options.external && externalDynamic) this.run(pass, 'extBodyPrep', externalFrames);
      this.run(pass, 'nwGradient', W);
      // The contact linearization at this iterate, compiled for every product of the iteration (pcgStep, nwModel).
      if (this.tables.pcg.contactLin) for (const name of CONTACT_LIN_KERNELS) this.run(pass, name, this.tables.pcg.patches);
      const mg = this.tables.pcg.multigrid;
      if (mg) {
        this.run(pass, 'mgAssemble', this.threads(mg.levels[0]!.blocks));
        for (let l = 1; l < mg.levels.length; l++) this.run(pass, 'mgCoarsen', this.threads(mg.levels[l]!.blocks), l);
        for (let l = 0; l < mg.levels.length; l++) this.run(pass, 'mgScale', this.threads(mg.levels[l]!.n), l);
      }
      // PCG: dispatch 0 starts the solve, dispatch i >= 1 takes iteration i (one dispatch each, Chronopoulos-Gear).
      // One patch (every vertex a row of one workgroup): the whole solve in one dispatch, its stop a loop break.
      if (this.tables.pcg.patches === 1 && !mg) this.run(pass, 'pcgSolve', 1, o.pcgIterations);
      else for (let i = 0; i <= o.pcgIterations; i++) {
        if (mg) { this.run(pass, 'pcgPrepare', this.tables.pcg.patches, i); this.encodeMultigrid(pass, i); }
        this.run(pass, 'pcgStep', this.tables.pcg.patches, i);
        // With compiled records: the same iteration's rows of the patches they could not hold (matrix-free).
        if (this.tables.pcg.contactLin) this.run(pass, 'pcgStepOverflow', this.tables.pcg.patches, i);
      }
      // Dynamic frames: the body directions from the cloth's (dp = -C^-1 (g_b + B^T dx)).
      if (this.options.external && externalDynamic) this.run(pass, 'extBodyDir', externalFrames);
      this.hooks.filter?.(pass);
      if (this.options.contact) this.run(pass, 'nwProject', this.threads(CLOTH_PROJECT_LANES * this.N));
      if(this.options.lazyLineSearch){this.run(pass,'nwTrialHead',W);this.run(pass,'nwTrialHeadGate',1);this.run(pass,'nwTrialTail',W);}
      else this.run(pass, 'nwTrial', W);
      // Trust-region iterations (newton.trustRegion 'hybrid'): s.H s of the projected step for the model's decrease.
      if (o.trustRegion === 'hybrid') this.run(pass, 'nwModel', this.tables.pcg.patches);
      this.run(pass, 'nwChoose', 1);
      // The accepted trial's active set and re-detection arming, at x (before the move).
      if (this.options.contact) this.run(pass, 'nwAccept', W);
      this.run(pass, 'nwApply', W);
      this.hooks.afterNewtonStep?.(pass, n === its - 1);
    }
    this.hooks.beforeFinish?.(pass);
    // The face points' body contact records at the final iterate (diagnose and extEnd read them; nwApply moved it).
    if (this.options.external && externalFrames) this.run(pass, 'extFaceEval', this.threads(this.T));
    if (diagnostics) {
      this.run(pass, 'diagnose', W);
      this.run(pass, 'reduceDiagnostics', 1);
    }
    this.hooks.stepEnd?.(pass);
    // The frames' reactions at the final pose, and the frame contacts' onsets (before finishStep reads the onset word).
    if (this.options.external && externalFrames) this.run(pass, 'extEnd', externalFrames + W);
    if (this.restarts) this.run(pass, 'onsetScan', W);
    // The strain limit's multipliers step once, from the step's final pose (after the diagnostics, whose residual is
    // the solve's own).
    if (limited) this.run(pass, 'nwEdgeDuals', this.threads(this.E));
    this.run(pass, 'finishStep', W);
    return pass;
  }

  /** Newton-PCG control records (harness reads; never a step path): done flag, PCG done, last step, Newton iterations
   * of the last step; then |g|^2 over free DOFs at its first and latest Newton iterate, |m g|^2 for scale (overwritten
   * here), and the step's PCG iterations; then with contact the last Newton iteration's active set (vertices with an
   * active normal, normals kept, normals released) and the vertices a travel bound held at its accepted trial; then the
   * trust region (control + 3: trust-region mode, radius), the step's globalisation counts (control + 4: consecutive
   * full line-search steps, trust-region iterations, of them rejected, the last ratio rho), the last direction (control
   * + 5: its squared preconditioner norm, whether its solve ended on the boundary) and the last trust-region iteration's
   * model (control + 6: g.s, s.H s, contact's share of s.H s, the energy change at s). */
  /** Execution-only counts, outside timed submissions. */
  async readLineSearchWork(): Promise<{heads:number;tails:number}|undefined> {
    if(!this.options.lazyLineSearch)return undefined;
    const at=this.tables.newtonRecords-CLOTH_SEGMENT_ALIGN+7;
    const data=new Float32Array(await this.readRange(this.newtonWork,16*at,16));
    return {heads:data[1]!,tails:data[2]!};
  }
  /** EXPERIMENT: Newton iterations encoded a step (at most newton.iterations): a host following the control record's
   * count keeps the early-exit dispatches of a step that stops sooner off the queue. Undefined: the cap. */
  encodeIterations?: number;

  /** The gradient record (harness reads; never a step path): per vertex g.xyz at the last nwGradient and
   * |g_v|^2 / gFloor_v^2 (0 for a zero floor), the input of clothFloorReport. */
  async readGradientRecord(): Promise<Float32Array> {
    return new Float32Array(await this.readRange(this.newtonWork, 16 * CLOTH_NEWTON_SEGMENTS.g * this.tables.stride, 16 * this.N));
  }

  /** Per external frame (first `frames`), whether the last step left it a dynamic body past both its Newton tolerance
   * and its own f32 floor (extBodyPrep's report flag; harness reads, for clothFloorReport). */
  async readUnsettledBodies(frames: number): Promise<boolean[]> {
    this.requireExternal('frame floor flags');
    if (!(Number.isInteger(frames) && frames >= 0 && frames <= CLOTH_EXT_FRAMES)) throw new Error(`Cloth frame count ${frames} is out of range`);
    const f = new Float32Array(await this.readRange(this.state, 16 * this.tables.frameRecord, 16 * CLOTH_EXT_FRAME_RECORDS * Math.max(frames, 1)));
    return Array.from({ length: frames }, (_, i) => f[4 * (CLOTH_EXT_FRAME_RECORDS * i + CLOTH_EXT_FRAME.body)]! > 0 && f[4 * (CLOTH_EXT_FRAME_RECORDS * i + CLOTH_EXT_FRAME.gradientAngular) + 3]! > 0);
  }

  async readNewtonControl(): Promise<Float32Array> {
    const L = this.tables.newtonRecords - CLOTH_SEGMENT_ALIGN;
    const out = new Float32Array(await this.readRange(this.newtonWork, 16 * L, 112));
    out[6] = new Float32Array(this.tables.params.buffer, 4 * PARAM_NEWTON, 8)[6]! / this.newton.residualTolerance ** 2;
    return out;
  }
  /** The last step's line-search record (a harness read, never a step path): Newton iterations whose line search
   * accepted no trial (stalls), iterations, the first iteration's alpha. */
  async readLineSearchRecord(): Promise<Float32Array> {
    const L = this.tables.newtonRecords - CLOTH_SEGMENT_ALIGN;
    return new Float32Array(await this.readRange(this.newtonWork, 16 * (L + 9), 16));
  }

  /** The compiled contact linearization as the last Newton iteration that ran left it (harness reads; never a step
   * path): the pool and what the rows asked of it, the items built (entries, or partner terms for 'blocks') and the
   * rows whose records did not fit, and the patches holding them (pcgStep leaves those patches' rows to the matrix-free
   * pcgStepOverflow; with the indirect overflow, the workgroups it dispatched). Undefined with the switch off. */
  async readContactLinearization(): Promise<{ mode: 'factorized' | 'blocks'; poolRecords: number; demandRecords: number; usedRecords: number; items: number; rows: number; fallbackRows: number; fallbackPatches: number; poolBytes: number; usedBytes: number; overflowWorkgroups?: number } | undefined> {
    const L = this.tables.pcg.contactLin;
    if (!L) return undefined;
    const per = CLOTH_CONTACT_LIN_RECORDS[L.mode], patches = this.tables.pcg.patches;
    const [head, patch, args] = await Promise.all([this.readRange(this.newtonWork, 16 * L.head, 16 * this.N), this.readRange(this.newtonWork, 16 * L.patch, 16 * patches),
      this.linArgs ? this.readRange(this.linArgs, 0, 16) : undefined]);
    const h = new Uint32Array(head), t = new Uint32Array(patch);
    let demandRecords = 0, items = 0, rows = 0, fallbackRows = 0, fallbackPatches = 0;
    for (let p = 0; p < patches; p++) { demandRecords += t[4 * p]!; if (t[4 * p + 1] === 0x7f000000) fallbackPatches++; }
    for (let v = 0; v < this.N; v++) {
      if (h[4 * v + 2] === 0) continue;
      rows++;
      // A row left on the matrix-free product keeps its entry count in y; a compiled one holds its items there.
      if (h[4 * v] === 0x7f000000) fallbackRows++; else items += h[4 * v + 1]!;
    }
    return { mode: L.mode, poolRecords: L.records, demandRecords, usedRecords: per * items, items, rows, fallbackRows, fallbackPatches, poolBytes: 16 * L.records, usedBytes: 16 * per * items,
      ...(args ? { overflowWorkgroups: new Uint32Array(args)[0]! } : {}) };
  }

  /** Encode `steps` steps in one compute pass of `encoder` (a batched solver: steps of its whole batch). */
  encodeSteps(encoder: GPUCommandEncoder, steps = 1): void {
    if (this.batchSlot) {
      const pass = encoder.beginComputePass({ label: 'Cloth batch step' });
      for (let s = 0; s < steps; s++) ClothGPUSolver.encodeBatchStep(this.batchSlot.batch, pass);
      pass.end();
      return;
    }
    const pass = encoder.beginComputePass({ label: 'Cloth step' });
    for (let s = 0; s < steps; s++) this.encodeStep(pass);
    pass.end();
  }

  step(steps = 1): void {
    const encoder = this.device.createCommandEncoder({ label: 'Cloth step' });
    this.encodeSteps(encoder, steps);
    this.device.queue.submit([encoder.finish()]);
  }

  /** Replace the dynamic state (load, undo, edit remap). World metres. Resets status and the step count. */
  uploadState(positions_m: ArrayLike<number>, velocities_m_s?: ArrayLike<number>, solverState?: ClothSolverStateData): void {
    const N = this.N, o = this.options.origin_m, q = this.device.queue, L = this.tables;
    if (positions_m.length !== 3 * N) throw new Error('Cloth state needs 3 position values per vertex');
    if (velocities_m_s && velocities_m_s.length !== 3 * N) throw new Error('Cloth state needs 3 velocity values per vertex');
    const x = new Float32Array(4 * L.stride), state = new Float32Array(4 * L.stateRecords);
    const at = (s: number, i: number) => 4 * (s * L.stride + i);
    for (let i = 0; i < N; i++) for (let c = 0; c < 3; c++) {
      x[4 * i + c] = positions_m[3 * i + c]! - o[c]!;
      state[at(CLOTH_STATE.velocity, i) + c] = velocities_m_s?.[3 * i + c] ?? 0;
    }
    if (solverState) {
      if (solverState.previousVelocities_m_s.length !== 3 * N || solverState.previousDisplacements_m.length !== 3 * N) throw new Error('Cloth solver state must cover every vertex');
      if (solverState.edgeDuals.length !== 2 * this.E) throw new Error('Cloth solver state needs (lambda, k) per edge');
      let p = 0;
      for (let i = 0; i < N; i++) {
        for (let c = 0; c < 3; c++) {
          state[at(CLOTH_STATE.vPrev, i) + c] = solverState.previousVelocities_m_s[3 * i + c]!;
          state[at(CLOTH_STATE.dxPrev, i) + c] = solverState.previousDisplacements_m[3 * i + c]!;
        }
        if (this.model.topology.groups[i]! > 0) {
          if (4 * p + 4 > solverState.pinDuals.length) throw new Error('Cloth solver state is missing pin duals');
          state.set(solverState.pinDuals.slice(4 * p, 4 * p + 4), at(CLOTH_STATE.pinDual, i)); p++;
        }
      }
      if (4 * p !== solverState.pinDuals.length) throw new Error('Cloth solver state has pin duals for a different pin set');
      for (let e = 0; e < this.E; e++) state.set([solverState.edgeDuals[2 * e]!, solverState.edgeDuals[2 * e + 1]!], 4 * (L.edgeDualRecord + e));
    }
    // Render normals of the uploaded pose; every step rewrites them at its end.
    const tri = this.model.topology.data.triangles, nrm = at(CLOTH_STATE.normal, 0);
    for (let f = 0; f < tri.length; f += 3) {
      const [a, b, c] = [tri[f]!, tri[f + 1]!, tri[f + 2]!], p = (v: number, k: number) => x[4 * v + k]!;
      const u = [0, 1, 2].map(k => p(b, k) - p(a, k)), w = [0, 1, 2].map(k => p(c, k) - p(a, k));
      const n = [u[1]! * w[2]! - u[2]! * w[1]!, u[2]! * w[0]! - u[0]! * w[2]!, u[0]! * w[1]! - u[1]! * w[0]!];
      for (const v of [a, b, c]) for (let k = 0; k < 3; k++) state[nrm + 4 * v + k]! += n[k]!;
    }
    for (let i = 0; i < N; i++) {
      const o4 = nrm + 4 * i, l = Math.hypot(state[o4]!, state[o4 + 1]!, state[o4 + 2]!);
      if (l > 0) for (let k = 0; k < 3; k++) state[o4 + k]! /= l; else state[o4 + 1] = 1;
    }
    state.set([0, solverState?.previousStep_s ?? 0, this.options.dt_s, 0], 4 * L.clockRecord);
    writeBufferChunked(q, this.positions, 0, x); writeBufferChunked(q, this.state, 0, state);
    this.timeBase = solverState?.time_s ?? 0;
    // A new state drops any grab (the params below hold none, the grab segment above is zero).
    this.grabHeld = false; this.grabAnchorsPending = false;
    const params = L.params.slice();
    new Float32Array(params.buffer)[PARAM_TIME] = this.timeBase;
    if (this.options.external) {
      // The external vertex terms survive a new state (the segments above are zero); attachments begin again from it.
      new Uint32Array(params.buffer)[PARAM_EXT + 1] = this.externalFrames;
      this.externalNormalsPending = true;
      if (this.externalVertices) { writeBufferChunked(q, this.state, this.externalSegment(CLOTH_EXT.attach), this.externalVertices); this.externalBeginAll = this.externalAttached; }
    }
    q.writeBuffer(this.params, 0, params);
    q.writeBuffer(this.status, 0, new Uint32Array(CLOTH_STATUS_WORDS));
    if (this.options.external) this.writeBatchStatus(BATCH_STATUS.normals, 1);
  }

  private read(buffer: GPUBuffer, bytes: number): Promise<ArrayBuffer> { return this.readRange(buffer, 0, bytes); }
  private async readRange(buffer: GPUBuffer, offset: number, bytes: number): Promise<ArrayBuffer> {
    const size = align(Math.max(bytes, 4), 4);
    const staging = this.device.createBuffer({ label: 'Cloth readback', size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, offset, staging, 0, size);
    this.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const out = staging.getMappedRange().slice(0);
    staging.unmap(); staging.destroy();
    return out;
  }

  /** World positions (harness, picking, save; never a step path). */
  async readPositions(): Promise<Float64Array> {
    const x = new Float32Array(await this.read(this.positions, 16 * this.N)), o = this.options.origin_m, out = new Float64Array(3 * this.N);
    for (let i = 0; i < this.N; i++) for (let c = 0; c < 3; c++) out[3 * i + c] = x[4 * i + c]! + o[c]!;
    return out;
  }

  /**
   * The buffer ranges that hold the full dynamic state, in `decodeState`'s order: positions, then the velocity, v_{n-1},
   * dx_{n-1} and pin-dual segments, the edge duals and the clock record. A pose mirror copies these to read the state
   * without a step-path readback.
   */
  stateRanges(slotRelative = false): readonly { readonly buffer: GPUBuffer; readonly offset: number; readonly size: number }[] {
    // Absolute offsets (a mirror's copies, in its own encoder); slot-relative for this solver's own reads.
    const L = this.tables, s = slotRelative ? 0 : this.base.state, p = slotRelative ? 0 : this.base.positions;
    const seg = (k: number) => ({ buffer: this.state, offset: s + 16 * k * L.stride, size: 16 * this.N });
    return [{ buffer: this.positions, offset: p, size: 16 * this.N }, seg(CLOTH_STATE.velocity), seg(CLOTH_STATE.vPrev), seg(CLOTH_STATE.dxPrev),
      seg(CLOTH_STATE.pinDual), { buffer: this.state, offset: s + 16 * L.edgeDualRecord, size: 16 * this.E }, { buffer: this.state, offset: s + 16 * L.clockRecord, size: 16 }];
  }

  /** The state from the bytes of `stateRanges`, one buffer per range (save, load, undo and the edit path's pose). */
  decodeState(parts: readonly ArrayBuffer[]): ClothGPUState {
    const N = this.N, o = this.options.origin_m;
    if (parts.length !== 7) throw new Error('Cloth state decode needs the 7 stateRanges');
    const [x, v, vp, dx, pin, edge, clock] = parts.map(b => new Float32Array(b)) as [Float32Array, Float32Array, Float32Array, Float32Array, Float32Array, Float32Array, Float32Array];
    const positions = new Float64Array(3 * N), velocities = new Float64Array(3 * N), vPrev: number[] = [], dxPrev: number[] = [], pinDuals: number[] = [];
    for (let i = 0; i < N; i++) {
      for (let c = 0; c < 3; c++) {
        positions[3 * i + c] = x[4 * i + c]! + o[c]!; velocities[3 * i + c] = v[4 * i + c]!;
        vPrev.push(vp[4 * i + c]!); dxPrev.push(dx[4 * i + c]!);
      }
      if (this.model.topology.groups[i]! > 0) pinDuals.push(...pin.subarray(4 * i, 4 * i + 4));
    }
    const edgeDuals: number[] = [];
    for (let k = 0; k < this.E; k++) edgeDuals.push(edge[4 * k]!, edge[4 * k + 1]!);
    return { positions_m: positions, velocities_m_s: velocities, solverState: { previousVelocities_m_s: vPrev, previousDisplacements_m: dxPrev,
      previousStep_s: clock[1]!, time_s: Math.fround(this.timeBase) + clock[0]! * this.options.dt_s, pinDuals, edgeDuals } };
  }

  /** The full dynamic state for save, load and undo. */
  async readState(): Promise<ClothGPUState> {
    return this.decodeState(await Promise.all(this.stateRanges(true).map(r => this.readRange(r.buffer, r.offset, r.size))));
  }

  async readStatus(): Promise<ClothStatusReport> {
    const words = new Uint32Array(await this.read(this.status, 4 * CLOTH_STATUS_WORDS)), floats = new Float32Array(words.buffer), slots: ClothStatusSlot[] = [];
    for (let s = 0; s < CLOTH_STATUS_RING_SLOTS; s++) {
      const b = CLOTH_STATUS_RING_BASE + s * CLOTH_STATUS_SLOT_WORDS;
      if (!words[b + CLOTH_SLOT.step]) continue;
      slots.push({ step: words[b + CLOTH_SLOT.step]! - 1, bdf2: words[b + CLOTH_SLOT.bdf2] === 1, residual: floats[b + CLOTH_SLOT.residual]!,
        maxStrain: floats[b + CLOTH_SLOT.maxStrain]!, kinetic_J: floats[b + CLOTH_SLOT.kinetic]!, potential_J: floats[b + CLOTH_SLOT.potential]!, elastic_J: floats[b + CLOTH_SLOT.elastic]! });
    }
    slots.sort((a, b) => a.step - b.step);
    return { status: words[0]!, steps: words[1]!, restarts: words[CLOTH_STATUS_WORD.restarts]!, slots };
  }

  static describeStatus(status: number): string[] {
    const out: string[] = [];
    if (status & CLOTH_STATUS.nonFinite) out.push('A cloth position or velocity became non-finite');
    if (status & CLOTH_STATUS.unverifiedDone) out.push('Newton ended a step at a candidate done the contact detector never verified');
    if (status & CLOTH_STATUS.frictionOverflow) out.push(`A cloth vertex touched more than ${CLOTH_EXT_FRICTION_SLOTS} frictional moving bodies at once (its friction slots)`);
    if (status & CLOTH_STATUS.faceContactOverflow) out.push(`A cloth face's points touched moving bodies more than ${CLOTH_EXT_FACE_CAP} times (its contact records' capacity)`);
    return out;
  }

  destroy(): void {
    // A batched solver's buffers are the batch's (ClothBatch.release frees its slot).
    if (this.batchSlot) return;
    for (const b of [this.positions, this.state, this.status, this.topo, this.rest, this.params, this.dispatch, this.newtonWork, ...(this.linArgs ? [this.linArgs] : [])]) b.destroy();
  }
}
