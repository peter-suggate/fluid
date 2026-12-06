import { pairGeometryLayout, pairGeometryResetWGSL } from './pair-geometry-cache';
import { ogcPairGeometryBoundsWGSL, OGC_LEAN_WGSL, OGC_REARM_WGSL } from './ogc-detector-wgsl';
import { OGC_HV_CACHE, OGC_LEAN, OGC_LEAN_LEVEL } from './ogc-wgsl';
const LEAN_UNTANGLE = Number(typeof process !== 'undefined' && process.env?.CLOTH_UNTANGLE || 0);
/** Whether a detector of this configuration takes the batched form (batch.ts): not the lean experiments, not the
 * per-query candidate cache. */
export function ogcBatchable(candidateCache: boolean): boolean { return !(OGC_LEAN || OGC_LEAN_LEVEL || LEAN_UNTANGLE || candidateCache); }
const LEAN_REDOS = Number(typeof process !== 'undefined' && process.env?.CLOTH_LEAN_REDOS || 6);
const LEAN_RELIST: number[] = (typeof process !== 'undefined' && process.env?.CLOTH_LEAN_RELIST || '2').split(',').map(Number);
import { macroCacheLayout, macroCacheResetWGSL } from './macro-cache';
import { ogcMacroBoundsWGSL } from './ogc-detector-wgsl';
import { buildOgcBVH, type OgcBVHLayout } from './bvh';
import { ogcBVHRefitWGSL } from './ogc-detector-wgsl';
import { candidateCacheWords, type OgcCandidateCacheLayout, type OgcCandidateCacheOptions } from './candidate-cache-wgsl';
/**
 * GPU OGC self-contact detector for triangle cloth (Chen et al. 2025).
 *
 * Owns the detection positions X = x_det, the per-vertex contact lists, the
 * DAT division pairs, the broad-phase hash grid, the truncation and the step's
 * re-detection decision. Per step, all on the GPU and with no readback:
 *
 *   encodeStepBegin + encodeDetection        mandatory round at x = x_t (stepStart)
 *   (solver initial guess) encodeTruncate
 *   per colour sweep: solver (ogcAccumulateVertexContact)
 *   per iteration:    encodeTruncate, encodeDecide + encodeDetection   indirect: zero workgroups
 *                                                      unless gamma_e N truncated
 *
 * The solver's positions are X + dX: dX accumulates across iterations, every
 * truncation cuts the accumulated dX, and a detection round commits it (DAT
 * Alg. 3). Truncation is Planar-DAT by default, or OGC's isotropic bound.
 *
 * Predicted-motion DAT (the default; `prediction: "none"` is Planar-DAT alone):
 * a free vertex is predicted to move w_v = v dt + g dt^2 over the step (or the
 * solver's initial guess minus x_t, `prediction: "guess"`), and its
 * query radius covers only the residual,
 *   r_q,v = clamp(max(rqBase, r + s rho_v), rqMax),
 * rho_v the last step's deviation from its own prediction. A vertex in contact,
 * truncated or in a conflict (in this step or the last) is held: w_v = 0 and
 * r_q,v = clamp(max(rqBase, r + s |w_v|), rqMax), capped (envelopeMeshCap) at
 * gamma_r h_min, h_min the rest mesh's least altitude, so no envelope pairs a primitive with
 * its own neighbourhood. Every vertex's residual is capped at 0.5 gamma_r r_q,v about its path
 * X + s w (one shared s), so a pair is dropped (DAT test, E12) when d(X) exceeds
 * thr + L, thr = 0.5 gamma_r (r_q,a + r_q,b) + sepEps + strays + rounding and L the
 * predictions' spread, or when a Lipschitz-sampled bound of the distance along the shared path
 * exceeds thr; the kept pairs are recorded once the swept boxes meet. Planes translate with the
 * predictions; a round whose predictions cross is redone with every one held.
 * Capacities are authored per scene; overflow, a round cap or an envelope cap
 * set the status word (OGC_STATUS), which the frame's owner reads off the step path.
 */
import { buildOgcTopology, type OgcMeshTopology, type OgcTopology } from "./ogc-topology";
import { OGC_FACE_RECORD_WORDS, buildOgcFaceRecords, buildOgcQueryOrder } from "./ogc-topology";
import { OGC_LOCALITY_DEFAULT, OGC_LOC_GEOMETRY_WGSL, ogcQueryBindings, parseOgcLocality, type OgcLocalityFlags } from "./ogc-detector-wgsl";
import {
  OGC_APPLY_WGSL, OGC_ARGS_WORDS, OGC_BOUND_WGSL, OGC_CELL_WGSL, ogcDecideWGSL, OGC_INTERSECT_WGSL, OGC_HV_CACHE_KERNEL_WGSL, ogcUntangleWGSL, ogcUntangleApplyWGSL, OGC_PARAM,
  OGC_PARAM_WORDS, ogcPlanesWGSL, OGC_FILTER_WGSL, OGC_FILTER_ALLOC_WGSL, OGC_FILTER_BEGIN_WGSL, OGC_CONTACT_STATE_WGSL, OGC_PREP_WGSL, OGC_QUERY_ROLES, OGC_REDO_LAST_WGSL, OGC_REDO_MANDATORY, OGC_REDO_ROUNDS, OGC_SHIFT_WORDS, ogcQueryWGSL, ogcCandidateCacheWGSL, OGC_REDO_WGSL, OGC_STEP_BEGIN_WGSL,
  ogcSolidWitnessProbeWGSL, ogcWitnessProbeWGSL, OGC_WITNESS_GATE_WGSL, ogcEdgeStageControlWGSL, ogcFrameBeginWGSL, ogcGridCountWGSL, ogcGridInsertWGSL, ogcScanWGSL, ogcVerifyArgsWGSL, ogcVerifyWGSL,
} from "./ogc-detector-wgsl";
import {
  OGC_COUNTER, OGC_COUNTER_WORDS, OGC_FRAME_COUNTERS, OGC_ROUND_LOG, OGC_ROUND_LOG_WORDS, OGC_POSE_WORDS, OGC_LEVEL_VEC4S, OGC_PROJECT_RECORD, OGC_STATUS, OGC_TRUNCATION, ogcVertexBlockWGSL,
  type OgcTruncationMode,
} from "./ogc-wgsl";
import { writeBufferChunked } from "../../methods/uniform/uniform-chunked-upload";
import { CLOTH_BATCH_SLOTS, type ClothBatch, type ClothBatchSlot, clothBatchCombineWGSL } from "../batch";
import { clothBatchWGSL } from "../batch-wgsl";
import { SOLID_HEADER_WORDS, SOLID_SAMPLE_WORDS, clothSolidSampleEdges, clothSolidSampleFacets, clothSolidSamples, type ClothSolidField } from "./solid-field";
import { OGC_NONE } from "./ogc-topology";

export interface OgcContactConfig {
  /** Experimental conservative broad-phase reuse; omitted keeps full searches. */
  candidateCache?: OgcCandidateCacheOptions;
  /** Conservative swept separating-axis rejection before exact cloth-cloth distances. */
  separationCulling?: boolean;
  broadphase?: "grid" | "bvh";
  /** Use the detection BVH for verification; omit unused planar detection grids. */
  bvhVerify?: boolean;
  /** Hardware tuning only: does not change the admitted face set. */
  bvhLeafSize?: number;
  /** Experimental: evaluate planar edge pairs once, writing both directed contact records. */
  uniqueEdgePairs?: boolean;
  /** Prune BVH subtrees containing no higher-ID owned edge; requires uniqueEdgePairs. */
  bvhEdgePruning?: boolean;
  /** Experimental compact edge candidate queue; overflow reruns the complete query. */
  edgeStageCapacity?: number;
  edgeStageWorkgroupSize?: 32 | 64 | 128 | 256;
  edgeStageBlockSize?: 1 | 4 | 16;
  edgeStagePacket?: boolean;
  /** Recheck previous actual conflicts before attempting a levelled full search. */
  conflictWitnesses?: boolean;
  conflictWitnessSolids?: boolean;
  vertexStage?: boolean;
  vertexStagePacket?: boolean;
  /** Offset radius: the physical cloth thickness (m). */
  r: number;
  /** Contact stiffness k_c of the activation (N/m). */
  kc: number;
  /** Friction coefficient and the static-dynamic transition velocity eps_v (m/s). */
  mu: number;
  epsV: number;
  /** The step (s). */
  dt: number;
  gravity: readonly [number, number, number];
  /** Query radius floor; with envelopeScale 0 it is the fixed r_q. */
  rqBase: number;
  /** Authored envelope cap; reaching it raises OGC_STATUS.envelopeCap. */
  rqMax: number;
  /**
   * Cap the envelope at gamma_r times the mesh's smallest rest triangle altitude h_min too (E12 iii; default off).
   * Two caps then sum to at most gamma_r^2 h_min, below the distance from any vertex to a primitive it is not
   * adjacent to in a sheet at its rest shape (at least its one-ring's altitude), so a resting sheet pairs with
   * nothing and a vertex's plane records are its genuine approaches, not its neighbourhood. Reaching the cap is
   * reported as OGC_STATUS.envelopeCap like rqMax: a longer motion takes more rounds, never a weaker certificate.
   */
  envelopeMeshCap?: boolean;
  /** Safety factor s on the inertial displacement; 0 gives the fixed envelope. */
  envelopeScale: number;
  /** OGC's gamma_p (0 < gamma_p < 0.5) and gamma_e. */
  gammaP?: number;
  gammaE?: number;
  /** Truncation scheme (default planar) and DAT's relaxation gamma_r in (0, 1) (default 0.9). */
  truncation?: OgcTruncationMode;
  gammaR?: number;
  /** Half-width of the empty band DAT keeps on each side of a plane (m); default from the coordinate scale. */
  separationEps?: number;
  /** Authored capacities: entries per vertex list, DAT pair slots, grid entries, hash buckets (power of two). */
  contactCapacity: number;
  /** Rescue completion budget; never weakens separation or accepts unresolved conflicts. */
  mandatoryRedoCap?: number;
  /**
   * Fail-safe memory (default 0, off): after a mandatory round's least-shift redos end in the fail-safe, this many
   * following steps start their mandatory round as the fail-safe (every prediction held, impact zones as usual), the
   * round those redos would end in, without them. Every (k+1)th step tries least shift again.
   */
  failSafeMemory?: number;
  /**
   * Least-shift redos of a step's mandatory round before the certified fail-safe (1 to OGC_REDO_ROUNDS; default
   * OGC_REDO_ROUNDS): the round takes redoRounds + 1 redo slots without a moving solid, the last of them the fail-safe,
   * so no slot ends a conflict short of it as heldConflict. A step without a conflict is bit-identical at every
   * count (its redo slots run empty); a conflicting one reaches the same certificate, only sooner, so its positions
   * agree within the solve's tolerance, not bit for bit.
   */
  redoRounds?: number;
  macroCacheCapacity?: number;
  macroSpecialize?: boolean;
  /** Reuse face IDs across Newton redetections while all current endpoints remain contained. */
  macroWholeStep?: boolean;
  macroSampleGeometry?: boolean;
  datPathEarlyExit?: boolean;
  pairGeometryBuckets?: number;
  pairDecisions?: boolean;
  pairCapacity: number;
  gridCapacity: number;
  bucketCount: number;
  /** Re-detection rounds allowed per step after the mandatory one. */
  roundCap: number;
  /** Words reserved for the static solid field image (solid-field.ts); 0 or absent: the cloth sees no solid. */
  solidCapacityWords?: number;
  /**
   * Static surface samples reserved for the solid's sharp features (solid-field.ts
   * clothSolidSamples), which meet the cloth's faces; a field with more fails at
   * setSolidField. Absent: 0.
   */
  solidSampleCapacity?: number;
  /**
   * One moving solid (one-way: its poses are prescribed). Words reserved for its
   * body-frame field image (solid-field.ts), its sharp-feature surface samples, and
   * the poses one frame uploads (its steps plus one; setBodyPoses). Planar truncation
   * only. In the solid's frame it is a static solid: its field, samples and hull edges
   * meet the cloth mapped into that frame at both ends of a round, with the curvature of
   * the cloth's straight world motion there added to the margins. A conflict with it moves its
   * cloth's predictions towards moving with it only as far as the pair needs (least shift, the
   * relative motion scaled in the solid's frame; OGC_REDO_WGSL); the fail-safe past the
   * least-shift redos carries the zones rigidly (counted and reported as failSafe).
   * Absent: no moving solid.
   */
  body?: { capacityWords: number; sampleCapacity: number; poseCapacity: number };
  /**
   * Predicted-motion DAT, predicting v dt + g dt^2 ("inertial", the default), the
   * solver's initial guess x_guess - x_t ("guess": needs `stepStart`, with the guess
   * in `positions` when the mandatory round runs), the solver's inertial target
   * y - x_t ("target": needs `stepStart` and `target`; the free-flight solution of
   * any implicit step, so a sheet in free flight is never truncated whatever the
   * solver's guess), or Planar-DAT with every prediction held ("none").
   */
  prediction?: OgcPrediction;
  /** The broad-phase cell's floor (m); default the larger of the mean edge length and rqBase. */
  cellSize?: number;
  /**
   * The round's cell above the floor: its largest envelope ("largest", the default)
   * or its cubic-mean envelope ("cubicMean"). Every primitive goes into every cell
   * its box touches either way; on the M1 Max the per-cell cost of a query outweighs
   * the candidates a larger cell adds (twist gate: 11 ms vs 44 ms a round).
   */
  cellRule?: OgcCellRule;
  /**
   * A Newton solver steps along whole directions (encodeFilter): the division planes are
   * placed once per round, at the clamped midpoint of the anchored support gap, so the
   * round's certificates stay fixed under the iterate; the filter kernels are compiled.
   * Absent: the per-truncation placement that follows the residual (the VBD sweeps).
   */
  newton?: boolean;
  /**
   * Plane records the line-search filter may hold at once for ogcProject (newton config): one per
   * cloth vertex of each DAT pair of the round. Default 16 per vertex; author it from the measured
   * peak (peakPlaneRecords). Overflow fails the step (planeRecordOverflow).
   */
  planeRecordCapacity?: number;
  /**
   * The metric of the solver's trial projection (solverContact; newton only): "off" (default) the exact Euclidean
   * projection, "hvv" the Newton solver's vertex block H_vv (nwVertexInv; ogc-wgsl.ts OGC_PROJECT_METRIC_WGSL).
   */
  projectionMetric?: OgcProjectionMetric;
  /**
   * Diagnosis only (newton only): "mandatory" freezes each step's contact set after its mandatory round (with its
   * redos): the decision never arms another round (ogcDecideWGSL's freeze), so the pair set and every vertex's
   * entries (readContactEntries) hold for all the step's Newton iterations. "off" (default): the kernels unchanged.
   */
  contactFreeze?: OgcContactFreeze;
  /**
   * Diagnosis only (newton only, and only with contactFreeze "mandatory"): "off" drops the trial projection's travel
   * bounds (the cap, the solid pieces' balls; ogc-wgsl.ts OGC_PROJECT_NO_TRAVEL_WGSL). "on" (default): unchanged.
   */
  travelBound?: OgcTravelBound;
  /**
   * The query kernels' locality switch (ogc-detector-wgsl.ts OGC_LOCALITY_PARTS; cloth-m1-max-locality Experiment 2):
   * "off" (the kernels and buffers of the baseline), or parts joined by "+": "topology" (compiled face records and
   * the query slots in the Morton order of the rest positions), "geometry" (round geometry records, one more pass a
   * round). Default OGC_LOCALITY_DEFAULT ("topology+geometry").
   * The same grid, traversal, tests and results; only where the queries load from. Anything else fails.
   */
  locality?: string;
}
export type OgcProjectionMetric = "off" | "hvv";
export type OgcContactFreeze = "off" | "mandatory";
export type OgcTravelBound = "on" | "off";

/**
 * One per-vertex contact entry as ogcEntryLin reads it (readContactEntries), decoded. Every entry's energy is the
 * barrier kappa(d; r, kc) (ogcActivation with params.x = r, params.y = kc) on a gap built from the current positions,
 * plus lagged friction (weights, normal and slip origin at the step start x_t) with coefficient muLambda:
 *   field / bodyField: vertex v against the static (moving) solid's field, d = phi(x_v) (the body's in its end-pose
 *     frame); muLambda is the entry's own (the solid's mu at x_det times lambda).
 *   vf: vertex `vertex` against face `face`'s Voronoi feature (`feature` 0-2 its vertex i, 3-5 its edge (i, i+1 mod 3)
 *     for i = feature - 3, 6 the face): the gap is x_p minus the feature's point (the vertex itself, the projection on
 *     the edge's line, or on the face's plane, unclamped barycentrics: ogcVtWeights), d = |gap|; muLambda = selfMu
 *     (params.z) times lambda.
 *   sampleFace: as vf with the point a solid surface sample (sample: its index, body: the moving solid's, posed at
 *     the step's end and its start for friction) in place of a cloth vertex; muLambda is the entry's own.
 *   hullFacet: vertex `vertex` against a hull facet of the samples (facet: its index in the static solid's or, body,
 *     the moving solid's clothSolidSampleFacets; its corners those samples, posed as sampleFace's), the feature
 *     the closest point's on the facet (as vf's), d = |gap|; muLambda is the entry's own (the samples' mu mixed
 *     barycentrically at detection).
 *   ee: edges e0 against e1, the gap (1 - s) x_a + s x_b - (1 - t) x_c - t x_d at the detection's parameters (s, t)
 *     (unorm16), d = |gap|; muLambda = selfMu times lambda.
 * The certified gap is not stored: the energy recomputes it from the positions. Plane records and solid pieces are
 * the projection's certificates, which the line-search filter re-places about each iterate from the round's pairs;
 * they are not part of the energy.
 */
export type OgcContactEntry =
  | { kind: "field" | "bodyField"; vertex: number; muLambda: number }
  | { kind: "vf"; vertex: number; face: number; feature: number; lambda: number }
  | { kind: "sampleFace"; sample: number; body: boolean; face: number; feature: number; muLambda: number }
  | { kind: "hullFacet"; vertex: number; facet: number; body: boolean; feature: number; muLambda: number }
  | { kind: "ee"; e0: number; e1: number; s: number; t: number; lambda: number };

/**
 * Decode one entry's four words (raw from readContactEntries) for a detector with N vertices, S static samples and
 * facetCapacity static hull-facet slots (the detector's facetCapacity; a facet slot past it is the moving solid's).
 */
export function decodeOgcContactEntry(w: ArrayLike<number>, N: number, S: number, facetCapacity = 0): OgcContactEntry {
  const x = w[0]! >>> 0, y = w[1]! >>> 0, z = w[2]! >>> 0, ww = w[3]! >>> 0;
  const f = new Float32Array(new Uint32Array([z]).buffer)[0]!;
  if (y === 0x70000000) return { kind: "field", vertex: x, muLambda: f };
  if (y === 0x70000001) return { kind: "bodyField", vertex: x, muLambda: f };
  if (y & 0x80000000) return { kind: "ee", e0: x, e1: y & 0x0fffffff, s: (ww & 0xffff) / 65535, t: (ww >>> 16) / 65535, lambda: f };
  const face = y & 0x0fffffff, feature = (y >>> 28) & 7;
  if (feature > 6) throw new Error(`OGC: unknown entry feature ${feature} (${x}, ${y}, ${z}, ${ww})`);
  if (ww === 1) { const i = x - N; if (i < 0) throw new Error(`OGC: sample entry with id ${x} < N`); return { kind: "sampleFace", sample: i < S ? i : i - S, body: i >= S, face, feature, muLambda: f }; }
  if (ww === 2) return { kind: "hullFacet", vertex: x, facet: face < facetCapacity ? face : face - facetCapacity, body: face >= facetCapacity, feature, muLambda: f };
  if (ww !== 0) throw new Error(`OGC: unknown entry word ${ww} (${x}, ${y}, ${z})`);
  return { kind: "vf", vertex: x, face, feature, lambda: f };
}

export const OGC_PREDICTION = { none: 0, inertial: 1, guess: 2, target: 3 } as const;

/** A rigid pose of the moving solid: x_world = R(orientation) x_body + position. */
/** The per-vertex detector state carried from one step to the next (readCarriedState). */
export interface OgcCarriedState {
  /** Per vertex: the reference predicted position (xyz) and residual rho_v (w; -1 before any step). */
  readonly reference: Float32Array;
  /** Per vertex: the held flags (bit 0: held in the step that wrote it; bit 1: held in it). */
  readonly held: Uint32Array;
  /** Fail-safe memory: the steps left that start held (OgcContactConfig.failSafeMemory; absent: 0). */
  readonly heldStart?: number;
}

export interface OgcBodyPose {
  position: readonly [number, number, number];
  /** Unit quaternion (x, y, z, w). */
  orientation: readonly [number, number, number, number];
}
export const OGC_CELL_RULE = { largest: 0, cubicMean: 1 } as const;
export type OgcCellRule = keyof typeof OGC_CELL_RULE;
export type OgcPrediction = keyof typeof OGC_PREDICTION;

export interface OgcSolverInputs {
  /** vec4<f32> per vertex, cloth-local metres (w is the solver's). */
  positions: GPUBuffer | GPUBufferBinding;
  /** vec4<f32> per vertex, m/s: the step's start velocity, for the envelope. */
  velocities: GPUBuffer | GPUBufferBinding;
  /**
   * vec4<f32> per vertex, cloth-local metres: the step start x_t, where the
   * mandatory round detects (the solver's initial guess is already in
   * `positions` by then). Absent: `positions` holds x_t when the round runs.
   */
  stepStart?: GPUBuffer | GPUBufferBinding;
  /** vec4<f32> per vertex, metres: a Newton solver's direction d for encodeFilter (newton config only). */
  direction?: GPUBuffer | GPUBufferBinding;
  /**
   * The Newton solver's control record (one vec4: done, PCG done, the accepted step alpha, the
   * step's Newton iterations; newton config only). Bound, re-detection is levelled: a round
   * predicts the rest of the Newton step it follows and its certificates move with the level
   * (ogcProjectTrial, which the solver's projection must then call with each trial's alpha).
   */
  control?: GPUBufferBinding;
  /**
   * vec4<f32> per vertex, cloth-local metres: the step's inertial target y (the minimizer
   * of the step's inertia term), in place when the mandatory round runs (prediction "target" only).
   */
  target?: GPUBuffer | GPUBufferBinding;
}

export interface OgcFrameCounters {
  status: number;
  steps: number;
  detections: number;
  redetections: number;
  decides: number;
  truncated: number;
  truncatedMax: number;
  pairEntries: number;
  pairMax: number;
  candidates: number;
  vfPairs: number;
  eePairs: number;
  envelopeCapHits: number;
  peakEnvelope: number;
  /** DAT division pairs recorded over the frame's rounds, the widest round's slots, and the persistent peak. */
  datPairs: number;
  framePeakPairSlots: number;
  peakPairSlots: number;
  /** Vertices cut by the 0.5 gamma_r r_q,v cap (or b_v), and pairs held for want of a separating plane. */
  capped: number;
  uncertified: number;
  /** Vertices with a static-solid entry over the frame's rounds, and truncations the solid bound made. */
  solidContacts: number;
  solidCut: number;
  /** Conflicting pairs, rounds redone held, and held vertices summed over the frame's mandatory rounds. */
  conflicts: number;
  redos: number;
  held: number;
  roundCapHits: number;
  peakContacts: number;
  peakGrid: number;
  intersections: number;
  cell: number;
  /** Sample-face contacts (static sharp-feature samples against cloth faces) over the frame's rounds. */
  sfPairs: number;
  /** Hull-facet contacts of the frame's rounds, and the solid representations the bound pass dropped for a nearer one. */
  hfPairs: number;
  hfDropped: number;
  /** Cloth faces reaching inside a solid (static or moving) at the last intersection count. */
  solidIntersections: number;
  /** Vertices with a moving-solid entry over the frame's rounds, and truncations its bound made. */
  bodyContacts: number;
  bodyCut: number;
  /**
   * A pair that conflicted in a held round (status heldConflict), ids as in the pair buffer: a
   * report-only example, four plain stores by whichever conflicting thread wrote last, so with
   * several conflicts at once its words may mix two of them. Nothing in a step reads it, and it
   * is the one counter outside the detector's bitwise determinism (the ladder's check skips it).
   */
  heldConflictPair: [number, number, number, number];
  /**
   * Impact zones with the moving solid: cloth vertices a conflict carried rigidly with it, summed
   * over the frame's steps, and the most in one step.
   */
  zoneVertices: number;
  zonePeak: number;
  /** The line-search filter over the frame's Newton iterations (newton config): vertices whose solid bounds it re-took about the iterate. */
  filterRebound: number;
  /** The filter's plane records (ogcProject): the frame's peak and the persistent peak (against planeRecordCapacity). */
  framePeakPlaneRecords: number;
  peakPlaneRecords: number;
  /** Over the frame: the rounds' longest prediction |w| and the longest direction |d| a line-search filter took (m). */
  maxPrediction: number;
  maxDirection: number;
  /** Over the frame: vertices the filters held because their plane records overflowed planeRecordCapacity, summed over
   * the filters, and the most in one filter. */
  planeRecordHeld: number;
  planeRecordHeldMax: number;
  /** Broad phase over the frame's rounds: bucket entries scanned, rejected for another cell's key (hash collisions),
   * rejected by box (or owned by another cell), and the longest single query's scan. */
  scanned: number; collisions: number; boxRejected: number; scanMax: number;
  separationRejected: number;
  pairDecisionHits:number; pairDecisionMisses:number;
  pairGeometryHits:number; pairGeometryMisses:number; pairGeometryCollisions:number;
  geometryHits:number; geometryMisses:number;
  macroBuilds:number; macroHits:number; macroOverflows:number; macroEscapes:number;
  bvhNodes: number; bvhFaceTests: number; edgeStageOverflows: number; packetNodeLoads: number; witnessSkips: number; witnessTests: number; heldStarts: number; failSafeEntries: number;
  /** Plane records the frame's line-search filters asked for, summed (each read at every trial of the ladder). */
  planeRecordsTotal: number;
  /** Levelled re-detection over the frame: its rounds, and those a conflict sent back unlevelled (w = 0). */
  levelled: number;
  levelFallback: number;
  /** Levelled rounds' conflicts: no plane at X, predictions closing (high 16 bits: with a solid in the pair). */
  levelConflicts: number[];
  /**
   * The end-of-step verification over the frame (newton config; OGC_VERIFY_WGSL): radius-r queries run, those at a
   * candidate done that found a pair within r with no entry (each armed a re-detection), their missing pairs, the
   * missing pairs accepted as a one-step lag at a step's last iteration (and the steps with any), and the vertices found
   * outside their round's grid boxes.
   */
  verifies: number; verifyMissing: number; missingPairs: number; lagPairs: number; lagSteps: number; uncovered: number;
}

interface Kernel { pipeline: GPUComputePipeline; bindGroup?: GPUBindGroup; bindings: number[]; override?: Record<number, "positions">; code?: string; writesArgs?: boolean }
/** A batched detector's doc uniform binding (batch.ts, batch-wgsl.ts). */
const BATCH_DOC_BINDING = 30;
/** A batch's shared launch state (OgcContactDetector.compileBatched). */
interface OgcBatchShared {
  readonly kernels: Map<string, Kernel & { bindGroup: GPUBindGroup }>;
  readonly combine: { readonly pipeline: GPUComputePipeline; readonly group: GPUBindGroup; readonly combined: GPUBuffer };
  /** An args, planes or verify record was written since the last combine (encode order). */
  dirty: boolean;
}

const WG = 64;
/** Each round kernel's indirect-argument slot; the query's roles share the query's. */
const DISPATCH = { prep: 0, cell: 1, count: 2, scan1: 3, scan2: 4, scan3: 5, insert: 6, queryVertex: 7, queryEdge: 7, querySample: 7, bound: 8 } as const;
/** The detection round's kernels in dispatch order (for profiling). */
export const OGC_ROUND_KERNELS = Object.keys(DISPATCH) as (keyof typeof DISPATCH)[];
/** The locality switch's round pass and the indirect slot it shares (prep's). */
const LOC_DISPATCH = { locGeometry: DISPATCH.prep, cacheBegin: DISPATCH.cell, cacheCheck: DISPATCH.count } as const;
type RoundKernel = "pairGeometryBounds" | "querySampleCached" | "macroBounds" | "vertexStageConsume" | "vertexStageFallback" | "witnessProbe" | "witnessGate" | "edgeStageReset" | "edgeStageArgs" | "edgeStageConsume" | "edgeStageFallback" | keyof typeof DISPATCH | keyof typeof LOC_DISPATCH | `bvh${number}` | "bvhTop";
/** Hull edges the contact buffer holds per authored surface sample (a sample's fan holds a few neighbours past it). */
export const OGC_HULL_EDGES_PER_SAMPLE = 8;
/**
 * Hull facets (clothSolidSampleFacets, one vec4 each: the three local sample ids) the detector stores per authored
 * sample; a scene's sample capacity covers its facets at this rate (scene-contact.ts sampleCapacity).
 */
export const OGC_HULL_FACETS_PER_SAMPLE = 2;
const FLOAT32_EPS = 2 ** -23;

export class OgcContactDetector {
  readonly N: number; readonly T: number; readonly E: number;
  readonly topology: OgcTopology;
  readonly params: GPUBuffer; readonly topo: GPUBuffer;
  /** x_det (xyz) and b_v (w), vec4<f32> per vertex. */
  readonly det: GPUBuffer;
  /** Predictions w_v (vec4 per vertex), then each vertex's predicted step end and residual estimate. */
  readonly pred: GPUBuffer;
  readonly work: GPUBuffer; readonly counts: GPUBuffer; readonly grid: GPUBuffer;
  /** Header, per-vertex counts and contact entries (see ogc-wgsl.ts). */
  readonly contacts: GPUBuffer;
  /** DAT division pairs, two vec4<u32> each (see ogc-detector-wgsl.ts). */
  readonly pairs: GPUBuffer;
  readonly mode: OgcTruncationMode;
  readonly prediction: OgcPrediction;
  readonly counters: GPUBuffer; readonly args: GPUBuffer;
  /** The planes dispatch's indirect args, written by the round's bound pass. */
  readonly planesArgs: GPUBuffer;
  /** The end-of-step verification's indirect args (newton config). */
  readonly verifyArgs: GPUBuffer;
  /**
   * The line-search filter's output (newton config): N + 1 f32 words, alpha_v of each vertex
   * and then alpha_min = min_v alpha_v. A 4-byte placeholder otherwise.
   */
  readonly alpha: GPUBuffer;
  /**
   * The contact state of every vertex at the end of the last step (encodeContactState, the
   * stepEnd hook): one u32 per vertex, bit 0 touching (a normal contact force on it at x_{n+1}),
   * bit 1 its contact onset (touching, and not at the end of the step before). Read only.
   */
  readonly contactState: GPUBuffer;
  private kernels = new Map<string, Kernel>();
  /** The locality switch in effect, and its buffers: face records then the query order (binding 24), round geometry records (25). */
  readonly locality: OgcLocalityFlags;
  readonly locBuffer?: GPUBuffer;
  readonly geoBuffer?: GPUBuffer;
  readonly candidateLayout?: OgcCandidateCacheLayout;
  readonly bvhLayout?: OgcBVHLayout;
  /** Bytes the locality switch adds: [face records, round geometry records, query order]. */
  readonly localityBytes: readonly [number, number, number];
  /** The detection round's kernels in dispatch order under the locality switch (OGC_ROUND_KERNELS when off). */
  readonly roundKernels: readonly RoundKernel[];
  /** The locality of a config that names none (OGC_LOCALITY_DEFAULT). Harness use only: a test run may set it to put every detector it builds under one value. */
  static defaultLocality: string = OGC_LOCALITY_DEFAULT;
  private readonly paramWords = new Uint32Array(OGC_PARAM_WORDS);
  /** The envelope cap in effect: rqMax, or with envelopeMeshCap the smaller of it and gamma_r h_min. */
  readonly rqTop: number;
  /** The truncation ratio gamma_r and the separation sepEps in effect (the DAT test's caps and margin). */
  readonly gammaR: number; readonly sepEps: number;

  private inputs?: OgcSolverInputs;
  /** Batched: the slot, the arenas' slot strides by name, and the batch's shared launch state. */
  readonly batchSlot?: ClothBatchSlot;
  private readonly slotBytes = new Map<GPUBuffer, number>();
  private batched?: OgcBatchShared;
  /** Words of the args, planes and verify records (the combined buffer's layout; own copies in counters at OGC_COUNTER_WORDS). */
  private readonly argsWords: number;

  private constructor(private readonly device: GPUDevice, topology: OgcTopology, readonly config: OgcContactConfig, coordinateScale: number, restPositions?: Float32Array, batch?: ClothBatchSlot) {
    this.batchSlot = batch;
    if (batch && (OGC_LEAN || OGC_LEAN_LEVEL || LEAN_UNTANGLE || config.candidateCache)) throw new Error("OGC: a batched detector takes neither the lean experiments nor the per-query candidate cache");
    const L = topology.layout;
    this.topology = topology;
    this.N = L.vertexCount; this.T = L.triangleCount; this.E = L.edgeCount;
    const { N, T, E } = this;
    const H = config.bucketCount;
    if (!(H > 0 && (H & (H - 1)) === 0)) throw new Error("OGC: bucketCount must be a power of two");
    const B1 = Math.ceil(H / 1024), B2 = Math.ceil(B1 / 1024);
    if (B2 > 1024) throw new Error("OGC: bucketCount above 2^30 needs a fourth scan level");
    for (const [name, wg] of [["vertices", Math.ceil(N / WG)], ["vertices+edges", Math.ceil((N + E) / WG)], ["faces", Math.ceil(T / WG)], ["buckets", B1]] as const)
      if (wg > 65535) throw new Error(`OGC: ${name} exceed one dispatch dimension`);
    const gammaP = config.gammaP ?? 0.45, gammaE = config.gammaE ?? 0.01;
    if (!(gammaP > 0 && gammaP < 0.5)) throw new Error("OGC: gamma_p must lie in (0, 0.5)");
    if (!(config.r > 0 && config.rqBase >= config.r && config.rqMax >= config.rqBase)) throw new Error("OGC: need 0 < r <= rqBase <= rqMax");
    if (!(Number.isSafeInteger(config.contactCapacity) && config.contactCapacity > 0 && config.pairCapacity > 0 && config.gridCapacity > 0 && config.roundCap >= 0)) throw new Error("OGC: capacities must be authored");
    const mode = config.truncation ?? "planar";
    if (!(mode in OGC_TRUNCATION)) throw new Error(`OGC: unknown truncation "${String(mode)}"`);
    this.mode = mode;
    const prediction = config.prediction ?? "inertial";
    if (!(prediction in OGC_PREDICTION)) throw new Error(`OGC: unknown prediction "${String(prediction)}"`);
    this.prediction = prediction;
    const metric = config.projectionMetric ?? "off";
    if (metric !== "off" && metric !== "hvv") throw new Error(`OGC: unknown projection metric "${String(metric)}"`);
    if (metric !== "off" && !config.newton) throw new Error("OGC: a projection metric needs the Newton filter (newton)");
    const freeze = config.contactFreeze ?? "off", travel = config.travelBound ?? "on";
    if (freeze !== "off" && freeze !== "mandatory") throw new Error(`OGC: unknown contact freeze "${String(freeze)}"`);
    if (travel !== "on" && travel !== "off") throw new Error(`OGC: unknown travel bound "${String(travel)}"`);
    if (freeze !== "off" && !config.newton) throw new Error("OGC: a contact freeze needs the Newton filter (newton)");
    if (travel === "off" && freeze !== "mandatory") throw new Error("OGC: travelBound off is diagnosis only and needs contactFreeze mandatory (no re-detection)");
    const cellRule = config.cellRule ?? "largest";
    if (!(cellRule in OGC_CELL_RULE)) throw new Error(`OGC: unknown cell rule "${String(cellRule)}"`);
    const cell = config.cellSize ?? Math.max(L.meanEdgeLength, config.rqBase);
    if (!(cell > 0)) throw new Error("OGC: cellSize must be positive");
    const gammaR = config.gammaR ?? 0.9;
    if (!(gammaR > 0 && gammaR < 1)) throw new Error("OGC: gamma_r must lie in (0, 1)");
    const rqTop = config.envelopeMeshCap ? Math.min(config.rqMax, gammaR * L.minAltitude) : config.rqMax;
    if (!(rqTop >= config.r)) throw new Error(`OGC: the envelope cap gamma_r h_min = ${rqTop} m is below the contact radius ${config.r} m (a finer mesh needs a smaller r)`);
    this.rqTop = rqTop;
    const sepEps = config.separationEps ?? Math.max(1e-6, 4 * FLOAT32_EPS * coordinateScale);
    if (!(sepEps > 0 && sepEps < 0.5 * config.r)) throw new Error("OGC: separationEps must lie in (0, r/2)");
    this.gammaR = gammaR; this.sepEps = sepEps;
    if (2 * config.pairCapacity * 16 > device.limits.maxStorageBufferBindingSize) throw new Error("OGC: pairCapacity exceeds one storage binding");
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const mk = (label: string, bytes: number, u = usage) => {
      if (!batch) return device.createBuffer({ label: `ogc ${label}`, size: Math.max(16, Math.ceil(bytes / 16) * 16), usage: u });
      // A uniform's slots are its WGSL array's (16 B padded); a storage arena's are 256 B aligned (binding offsets).
      const a = batch.batch.arena('detector', label, Math.max(16, Math.ceil(bytes / 16) * 16), u, label === "params" ? 16 : 256);
      this.slotBytes.set(a.buffer, a.stride);
      return a.buffer;
    };
    this.argsWords = OGC_ARGS_WORDS + (config.edgeStageCapacity ? 6 : 0);
    this.params = mk("params", 4 * OGC_PARAM_WORDS, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    this.topo = mk("topology", 4 * topology.words.length);
    if (config.redoRounds !== undefined && (!Number.isSafeInteger(config.redoRounds) || config.redoRounds < 1 || config.redoRounds > OGC_REDO_ROUNDS)) throw new Error(`OGC: redo rounds must be an integer from 1 to ${OGC_REDO_ROUNDS}`);
    if(config.failSafeMemory !== undefined && (!Number.isSafeInteger(config.failSafeMemory) || config.failSafeMemory < 0 || config.failSafeMemory > 1024)) throw new Error('OGC: fail-safe memory must be an integer from 0 to 1024 steps');
    if(config.mandatoryRedoCap !== undefined && (!Number.isSafeInteger(config.mandatoryRedoCap) || config.mandatoryRedoCap < OGC_REDO_MANDATORY || config.mandatoryRedoCap > 256)) throw new Error('Mandatory rescue budget must be an integer from32 to256');
    const sampleCap = config.solidSampleCapacity ?? 0;
    if (!(Number.isSafeInteger(sampleCap) && sampleCap >= 0)) throw new Error("OGC: solidSampleCapacity must be a whole number");
    this.solidSampleCapacity = sampleCap;
    const body = config.body;
    if (body) {
      for (const [k, v] of Object.entries(body)) if (!(Number.isSafeInteger(v) && v >= 0)) throw new Error(`OGC: body.${k} must be a whole number`);
      if (body.capacityWords < SOLID_HEADER_WORDS + 4) throw new Error("OGC: body.capacityWords cannot hold an empty solid image");
      if (body.poseCapacity < 2) throw new Error("OGC: body.poseCapacity must hold a step's start and end poses");
      if ((config.truncation ?? "planar") !== "planar") throw new Error("OGC: a moving solid needs planar truncation");
    }
    const bodySampleCap = body?.sampleCapacity ?? 0;
    this.bodySampleCapacity = bodySampleCap;
    this.det = mk("x_det", 16 * (N + sampleCap + bodySampleCap));
    this.pred = mk("predictions", 32 * N + 16 * bodySampleCap);
    const workWords=(body ? 28 : 16)*N+OGC_SHIFT_WORDS*N+T+E+(config.newton ? 5*N : 0);
    if(config.pairGeometryBuckets!==undefined && config.broadphase!=='bvh')throw new Error('Pair geometry reuse requires BVH');
    if(config.pairDecisions && config.pairGeometryBuckets===undefined)throw new Error("Pair decisions require a geometry cache");
    const pairGeometry=config.pairGeometryBuckets===undefined ? undefined : pairGeometryLayout(workWords,N,config.pairGeometryBuckets,config.pairDecisions);
    if(4*(workWords+(pairGeometry?.words??0))>device.limits.maxStorageBufferBindingSize)throw new Error('Pair geometry work exceeds storage binding limit');
    this.untangleOff = workWords+(pairGeometry?.words??0);
    this.work = mk("work",4*(this.untangleOff+4*N));
    this.counts = mk("grid counts", 4 * H);
    const local1Off = 0, sums1Off = H, local2Off = H + B1, sums2Off = H + 2 * B1, local3Off = H + 2 * B1 + B2, sums3Off = H + 2 * B1 + 2 * B2;
    // Entries of 8 words: face, cell key, the face's round box (wgsl GRID_READ_FNS).
    const entriesOff = Math.ceil((sums3Off + 1) / 8) * 8;
    if (4 * (entriesOff + 8 * config.gridCapacity) > device.limits.maxStorageBufferBindingSize) throw new Error("OGC: gridCapacity exceeds one storage binding");
    const gridWords = entriesOff + 8 * config.gridCapacity;
    let cacheWords = 0;
    if (config.broadphase && config.broadphase !== 'grid' && config.broadphase !== 'bvh') throw new Error('Unknown cloth broadphase');
    if (config.bvhEdgePruning && !config.uniqueEdgePairs) throw new Error('BVH edge pruning requires unique edge pairs');
    if(config.edgeStagePacket && (!config.edgeStageCapacity || !device.features.has('subgroups'))) throw new Error('Packet staging requires a staged queue and GPU subgroup support');
    if(config.conflictWitnessSolids && !config.conflictWitnesses) throw new Error('Solid witnesses require conflict witnesses');
    if(config.vertexStagePacket && (!config.vertexStage || !device.features.has('subgroups'))) throw new Error('Vertex packets require staged queries and subgroups');
    if(config.vertexStage && (!config.edgeStageCapacity || (config.truncation ?? 'planar') !== 'planar')) throw new Error('Vertex staging requires planar edge staging');
    if(config.edgeStageBlockSize !== undefined && ![1,4,16].includes(config.edgeStageBlockSize)) throw new Error('Unknown staged edge allocation block size');
    if(config.edgeStageWorkgroupSize !== undefined && ![32,64,128,256].includes(config.edgeStageWorkgroupSize)) throw new Error('Unknown staged edge workgroup size');
    if (config.edgeStageCapacity !== undefined && (!Number.isSafeInteger(config.edgeStageCapacity) || config.edgeStageCapacity < 1 || config.edgeStageCapacity > (config.edgeStageWorkgroupSize ?? 64) * 65535 || config.broadphase !== 'bvh' || !config.uniqueEdgePairs || (config.truncation ?? 'planar') !== 'planar')) throw new Error('Edge staging requires planar BVH, unique edge pairs, and a positive capacity');
    if(config.macroSampleGeometry && config.macroCacheCapacity === undefined)throw new Error("Geometry reuse requires a candidate cache capacity");
    if(config.macroWholeStep && config.macroCacheCapacity === undefined)throw new Error('Whole-step reuse requires a candidate cache capacity');
    if(config.macroCacheCapacity !== undefined && config.broadphase !== 'bvh')throw new Error('Mandatory candidate cache requires BVH');
    if (config.broadphase === 'bvh') {
      if (config.candidateCache) throw new Error('BVH and per-query candidate cache cannot be combined');
      if (!restPositions) throw new Error('BVH requires topology build positions');
      this.bvhLayout = { pairGeometry, datPathEarlyExit:config.datPathEarlyExit, ...buildOgcBVH(topology, restPositions, gridWords, config.bvhLeafSize, config.bvhEdgePruning), edgeStageCapacity: config.edgeStageCapacity, edgeStageWorkgroupSize: config.edgeStageWorkgroupSize, edgeStageBlockSize: config.edgeStageBlockSize, edgeStagePacket: config.edgeStagePacket, vertexStagePacket: config.vertexStagePacket };
      cacheWords = this.bvhLayout.words.length + 2 * (config.edgeStageCapacity ?? 0);
      if(config.macroCacheCapacity !== undefined){
        const queries=(sampleCap+bodySampleCap)*(1+OGC_HULL_EDGES_PER_SAMPLE+OGC_HULL_FACETS_PER_SAMPLE);
        if(queries){const macroCache=macroCacheLayout(cacheWords,N+sampleCap+bodySampleCap,queries,this.bvhLayout.nodes,T,config.macroCacheCapacity,config.macroWholeStep,config.macroSampleGeometry ? sampleCap+bodySampleCap : 0);
        this.bvhLayout={...this.bvhLayout,macroCache};cacheWords+=macroCache.words;}
      }
      if (4*(gridWords+cacheWords)>device.limits.maxStorageBufferBindingSize) throw new Error('Cloth BVH exceeds storage binding limit');
    }
    if (config.candidateCache) {
      const queries = N + E + (sampleCap + bodySampleCap) * (1 + OGC_HULL_EDGES_PER_SAMPLE + OGC_HULL_FACETS_PER_SAMPLE);
      cacheWords = candidateCacheWords(T, queries, config.candidateCache, H);
      this.candidateLayout = { ...config.candidateCache, gridWords, buckets: H };
      if (4 * (gridWords + cacheWords) > device.limits.maxStorageBufferBindingSize) throw new Error("OGC: grid plus candidate cache exceeds one storage binding");
    }
    this.grid = mk("grid", 4 * (gridWords + cacheWords));
    if (this.bvhLayout) writeBufferChunked(device.queue, this.grid, 4*gridWords, this.bvhLayout.words);
    // The header (vec4 0..3), the start and end poses (4..11), the hull facets' header (12), then the counts.
    const countsBase = 13, entriesBase = 13 + Math.ceil(N / 4);
    const solidWords = config.solidCapacityWords ?? 0;
    if (!(Number.isSafeInteger(solidWords) && solidWords >= 0)) throw new Error("OGC: solidCapacityWords must be a whole number");
    if (solidWords > 0 && solidWords < SOLID_HEADER_WORDS + 4) throw new Error("OGC: solidCapacityWords cannot hold an empty solid image");
    this.solidBase = solidWords > 0 ? 4 * (entriesBase + N * config.contactCapacity) : 0;
    this.solidCapacityWords = solidWords;
    if (sampleCap > 0 && !solidWords) throw new Error("OGC: solidSampleCapacity needs solidCapacityWords");
    this.sampleBase = Math.ceil((4 * (entriesBase + N * config.contactCapacity) + solidWords) / 4);
    // The samples' hull edges, two words each, OGC_HULL_EDGES_PER_SAMPLE per sample authored.
    const edgeVec4s = (cap: number) => Math.ceil(OGC_HULL_EDGES_PER_SAMPLE * cap / 2);
    this.edgeBase = this.sampleBase + sampleCap;
    // The samples' hull facets, one vec4 each (local ids a, b, c, 0), OGC_HULL_FACETS_PER_SAMPLE per sample authored.
    const facetVec4s = (cap: number) => OGC_HULL_FACETS_PER_SAMPLE * cap;
    this.facetBase = this.edgeBase + edgeVec4s(sampleCap);
    this.facetCapacity = facetVec4s(sampleCap);
    // The moving solid: its image (word offset), its body-frame samples, their hull edges and its pose table (vec4 offsets).
    this.bodyBase = body ? 4 * (this.facetBase + this.facetCapacity) : 0;
    this.bodySampleBase = body ? Math.ceil((this.bodyBase + body.capacityWords) / 4) : 0;
    this.bodyEdgeBase = body ? this.bodySampleBase + bodySampleCap : 0;
    this.bodyFacetBase = body ? this.bodyEdgeBase + edgeVec4s(bodySampleCap) : 0;
    this.poseTableBase = body ? this.bodyFacetBase + facetVec4s(bodySampleCap) : 0;
    this.poseCapacity = body?.poseCapacity ?? 0;
    const solidVec4s = body ? this.poseTableBase + 1 + (OGC_POSE_WORDS / 4) * body.poseCapacity : this.facetBase + this.facetCapacity;
    // The filter's records for ogcProject (newton config): a sub-header, each vertex's fixed
    // records and segment (first, count), and the plane records.
    const recCap = config.newton ? config.planeRecordCapacity ?? 16 * N : 0;
    if (!(Number.isSafeInteger(recCap) && recCap >= 0)) throw new Error("OGC: planeRecordCapacity must be a whole number");
    this.planeRecordCapacity = recCap;
    this.projBase = config.newton ? solidVec4s : 0;
    // The sub-header, then the level header (OGC_LEVEL), then the fixed records.
    const fixedBase = this.projBase + 1 + OGC_LEVEL_VEC4S, segBase = fixedBase + OGC_PROJECT_RECORD * N, recBase = segBase + Math.ceil(N / 2);
    // The records' far bits (one per slot, ogcRecordFar) follow the pool.
    const contactVec4s = config.newton ? recBase + recCap + Math.ceil(recCap / 128) : solidVec4s;
    this.hvCacheBase = OGC_HV_CACHE > 0 && OGC_LEAN_LEVEL >= 3 ? contactVec4s : 0;
    this.contacts = mk("contacts", 16 * (contactVec4s + (this.hvCacheBase ? N * (1 + 8 * OGC_HV_CACHE) : 0)));
    if (this.contacts.size > device.limits.maxStorageBufferBindingSize) throw new Error("OGC: the contact buffer exceeds one storage binding");
    this.pairs = mk("dat pairs", 32 * config.pairCapacity);
    // Batched: each document's own indirect records follow its counters (the combine copies them there).
    this.counters = mk("counters", 4 * (OGC_COUNTER_WORDS + (batch ? this.argsWords + 6 : 0)));
    this.args = mk("args", 4 * (OGC_ARGS_WORDS + (config.edgeStageCapacity ? 6 : 0)), GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
    this.planesArgs = mk("planes args", 12, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
    this.verifyArgs = mk("verify args", 12, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
    this.alpha = mk("filter alpha", config.newton ? 4 * (N + 1) : 4);
    this.contactState = mk("contact state", 4 * N);
    // The locality switch: additive buffers, none when off.
    const loc = this.locality = parseOgcLocality(config.locality ?? OgcContactDetector.defaultLocality);
    this.localityBytes = [loc.topology ? 4 * OGC_FACE_RECORD_WORDS * T : 0, loc.geometry ? 32 * (N + sampleCap + bodySampleCap) : 0, loc.topology ? 4 * (N + E) : 0];
    if (loc.topology) {
      this.locBuffer = mk("face records and query order", Math.max(16, this.localityBytes[0] + this.localityBytes[2]));
      if (this.locBuffer.size > device.limits.maxStorageBufferBindingSize) throw new Error("OGC: the locality buffer exceeds one storage binding");
      if (T) writeBufferChunked(device.queue, this.locBuffer, 0, buildOgcFaceRecords(topology));
      if (!restPositions) throw new Error("OGC: the locality switch's query order needs the build's positions");
      if (N + E) writeBufferChunked(device.queue, this.locBuffer, this.localityBytes[0], buildOgcQueryOrder(topology, restPositions));
    }
    if (loc.geometry) this.geoBuffer = mk("round geometry", this.localityBytes[1]);
    if (config.bvhVerify && (!this.bvhLayout || mode !== "planar")) throw new Error("BVH verification requires planar BVH detection");
    this.roundKernels = OGC_ROUND_KERNELS.flatMap((name): RoundKernel[] => {
      if (config.bvhVerify && ["count", "scan1", "scan2", "scan3"].includes(name)) return [];
      if (name === "cell" && config.conflictWitnesses) return config.conflictWitnessSolids ? [name,"witnessProbe"] : [name,"witnessProbe","witnessGate"];
      if(name === "querySample" && this.bvhLayout?.macroCache && config.macroSpecialize !== false)return [name,"querySampleCached"];
      if (name === "queryVertex" && config.vertexStage) return ["edgeStageReset",name,"edgeStageArgs","vertexStageConsume","vertexStageFallback"];
      if (name === "queryEdge" && config.edgeStageCapacity) return ["edgeStageReset",name,"edgeStageArgs","edgeStageConsume","edgeStageFallback"];
      if (name === "insert" && this.bvhLayout) return [...(config.bvhVerify ? [] : [name]), ...this.bvhLayout.levels.map((_,i): RoundKernel => `bvh${i}`).filter((_,i)=>i>this.bvhLayout!.fusedTop).reverse(), ...(this.bvhLayout.levels.length ? ["bvhTop" as const] : [])];
      if (name !== "prep") return [name];
      return [name, ...(pairGeometry ? ["pairGeometryBounds" as const] : []), ...(this.bvhLayout?.macroCache ? ["macroBounds" as const] : []), ...(loc.geometry ? ["locGeometry" as const] : []), ...(config.candidateCache ? ["cacheBegin", "cacheCheck"] as const : [])];
    });
    const w = this.paramWords, f = new Float32Array(w.buffer), P = OGC_PARAM;
    w[P.mandatoryRedoCap] = config.mandatoryRedoCap ?? OGC_REDO_MANDATORY;
    w[P.failSafeMemory] = config.failSafeMemory ?? 0;
    w[P.redoRounds] = config.redoRounds ?? 0;
    w[P.N] = N; w[P.T] = T; w[P.E] = E; w[P.H] = H;
    w[P.gridCap] = config.gridCapacity; w[P.contactCap] = config.contactCapacity; w[P.roundCap] = config.roundCap;
    w[P.exceedThreshold] = Math.max(1, Math.ceil(gammaE * N));
    f[P.r] = config.r; f[P.rqBase] = config.rqBase; f[P.rqMax] = config.rqMax; f[P.rqTop] = this.rqTop; f[P.envScale] = config.envelopeScale;
    f[P.gammaP] = gammaP; f[P.cellFloor] = cell; f[P.dt] = config.dt;
    f[P.intersectCell] = Math.max(L.meanEdgeLength, 1e-6);
    f.set(config.gravity, P.gravity);
    w[P.trisOff] = L.trisOffset; w[P.edgesOff] = L.edgesOffset; w[P.triEdgesOff] = L.triEdgesOffset;
    w[P.vtOffOff] = L.vtOffOffset; w[P.vtListOff] = L.vtListOffset; w[P.veOffOff] = L.veOffOffset; w[P.veListOff] = L.veListOffset;
    w[P.B1] = B1; w[P.B2] = B2;
    w[P.local1Off] = local1Off; w[P.sums1Off] = sums1Off; w[P.local2Off] = local2Off; w[P.sums2Off] = sums2Off;
    w[P.local3Off] = local3Off; w[P.sums3Off] = sums3Off; w[P.entriesOff] = entriesOff;
    w[P.countsOff] = 4 * countsBase; w[P.entriesBase] = 4 * entriesBase;
    w[P.dminTOff] = N; w[P.dminEOff] = N + T; w[P.envOff] = N + T + E;
    w[P.wgN] = Math.ceil(N / WG); w[P.wgT] = Math.ceil(T / WG); w[P.wgNE] = Math.ceil((N + E) / WG);
    w[P.wgS1] = B1; w[P.wgS2] = B2; f[P.kc] = config.kc;
    w[P.mode] = OGC_TRUNCATION[mode]; f[P.gammaR] = gammaR; w[P.pairCap] = config.pairCapacity;
    w[P.tvOff] = 2 * N + T + E; f[P.sepEps] = sepEps;
    w[P.solidBase] = this.solidBase; w[P.solidOff] = 3 * N + T + E;
    w[P.heldOff] = 7 * N + T + E; w[P.predict] = OGC_PREDICTION[prediction]; w[P.cellRule] = OGC_CELL_RULE[cellRule];
    w[P.bodyBase] = this.bodyBase; w[P.bodyOff] = body ? 8 * N + T + E : 0; w[P.SB] = 0; w[P.wgPrep] = Math.ceil(N / WG);
    w[P.edgeBase] = this.edgeBase; w[P.bodyEdgeBase] = this.bodyEdgeBase; w[P.SE] = 0; w[P.SEB] = 0;
    w[P.facetBase] = this.facetBase; w[P.bodyFacetBase] = this.bodyFacetBase; w[P.SF] = 0; w[P.SFB] = 0; w[P.facetCap] = this.facetCapacity;
    // The per-axis deviations D of the solids' terms (OgcTerms) follow the body's terms.
    w[P.solidDevOff] = (body ? 16 : 8) * N + T + E; w[P.bodyDevOff] = body ? 20 * N + T + E : 0;
    // The least shift's words of the mandatory round's redos (OGC_SHIFT_WORDS).
    w[P.scaleOff] = (body ? 24 : 12) * N + T + E;
    // The filter's re-bound origins (vec4 per vertex) follow the least shift's words.
    w[P.originOff] = (body ? 24 : 12) * N + OGC_SHIFT_WORDS * N + T + E;
    // The filter's per-vertex plane-record counts follow the origins; its records are in the contact buffer.
    w[P.recCountOff] = (body ? 28 : 16) * N + OGC_SHIFT_WORDS * N + T + E;
    w[P.fixedWord] = 4 * fixedBase; w[P.segWord] = 4 * segBase; w[P.recWord] = 4 * recBase; w[P.recCap] = recCap; w[P.newton] = config.newton ? 1 : 0;
    w[P.levelWord] = config.newton ? 4 * (this.projBase + 1) : 0; w[P.levelOn] = 0;
    // The filter's Newton targets x + d (vec4 per vertex) follow the record counts.
    w[P.targetOff] = config.newton ? w[P.recCountOff]! + N : 0;
    device.queue.writeBuffer(this.params, 0, w);
    // No step has measured a residual yet (w < 0): the first uses the inertial displacement.
    const pred0 = new Float32Array(8 * N);
    for (let v = 0; v < N; v++) pred0[4 * (N + v) + 3] = -1;
    writeBufferChunked(device.queue, this.pred, 0, pred0);
    writeBufferChunked(device.queue, this.topo, 0, topology.words);
    const hdr = new Uint32Array(16 + 2 * OGC_POSE_WORDS + 4), hf = new Float32Array(hdr.buffer);
    hdr[0] = N; hdr[1] = config.contactCapacity; hdr[2] = countsBase; hdr[3] = entriesBase;
    hf[4] = config.r; hf[5] = config.kc; hf[6] = config.mu; hf[7] = config.epsV * config.dt;
    hdr[8] = this.solidBase; hdr[9] = this.sampleBase; hdr[10] = 0; hdr[11] = this.projBase;
    hdr[12] = this.bodyBase; hdr[13] = this.bodySampleBase; hdr[14] = 0; hdr[15] = this.poseTableBase;
    // Identity poses until the owner uploads some (no step runs on them: the pose table is empty).
    for (const k of [0, 1]) { hf[16 + OGC_POSE_WORDS * k + 4] = 1; hf[16 + OGC_POSE_WORDS * k + 9] = 1; hf[16 + OGC_POSE_WORDS * k + 14] = 1; }
    // vec4 12: the static facets' vec4 offset and capacity (a facet entry's slot below it is static), the moving
    // solid's facets' offset (its slot k - capacity), 0.
    hdr[16 + 2 * OGC_POSE_WORDS] = this.facetBase; hdr[17 + 2 * OGC_POSE_WORDS] = this.facetCapacity; hdr[18 + 2 * OGC_POSE_WORDS] = this.bodyFacetBase; hdr[19 + 2 * OGC_POSE_WORDS] = this.hvCacheBase;
    device.queue.writeBuffer(this.contacts, 0, hdr);
    if (this.projBase) device.queue.writeBuffer(this.contacts, 16 * this.projBase, new Uint32Array([fixedBase, 4 * segBase, recBase, recCap]));
    // No solid until one is set: one empty slot, no bricks, an unbounded band.
    const empty = new Uint32Array(SOLID_HEADER_WORDS + 4), ef = new Float32Array(empty.buffer);
    ef[2] = 1; ef[3] = 3.0e38; empty[SOLID_HEADER_WORDS + 3] = OGC_NONE;
    if (this.solidBase) device.queue.writeBuffer(this.contacts, 4 * this.solidBase, empty);
    if (this.bodyBase) {
      device.queue.writeBuffer(this.contacts, 4 * this.bodyBase, empty);
      device.queue.writeBuffer(this.contacts, 16 * this.poseTableBase, new Uint32Array(4));
    }
  }

  /** The filter's records for ogcProject: their sub-header's vec4 (0: no newton config) and the plane records' capacity. */
  readonly projBase: number;
  readonly planeRecordCapacity: number;
  /** The moving solid: its image's word offset (0: none), its samples' and pose table's vec4 offsets, and capacities. */
  readonly bodyBase: number;
  readonly bodySampleBase: number;
  readonly poseTableBase: number;
  readonly bodySampleCapacity: number;
  readonly poseCapacity: number;
  bodySamples = 0;
  /** Radius about the body origin that holds every stored brick of the moving solid's field. */
  bodyReach = 0;
  private bodyField?: ClothSolidField;
  /** Whether the frame's poses were uploaded since the last frame began. */
  private posesPending = false;

  /**
   * Upload the moving solid's field, in its body frame (setup and edits of that
   * solid only; never in a step path), with its sharp features' surface samples.
   * Refuses an image or sample set beyond the authored capacity and a band too thin
   * for the envelope, as setSolidField does.
   */
  setBodyField(field: ClothSolidField) {
    // Either replacement can change hull connectivity and rebase moving-sample IDs.
    if(this.bvhLayout?.macroCache)this.device.queue.writeBuffer(this.counters,4*OGC_COUNTER.macroInvalid,new Uint32Array([1]));
    if(this.config.conflictWitnessSolids) this.device.queue.writeBuffer(this.counters,4*OGC_COUNTER.witnessCount,new Uint32Array(258));
    const body = this.config.body;
    if (!body) throw new Error("OGC: the detector was built without a moving solid (config.body)");
    if (field.words.length > body.capacityWords)
      throw new Error(`OGC: the moving solid's field needs ${field.words.length} words, the scene authored ${body.capacityWords}`);
    const need = this.config.r + 1.5 * field.maxLipschitz * this.config.rqMax;
    if (!(field.band >= need)) throw new Error(`OGC: the moving solid's band ${field.band} m is below r + 1.5 L_max rqMax = ${need} m`);
    writeBufferChunked(this.device.queue, this.contacts, 4 * this.bodyBase, field.words);
    const samples = clothSolidSamples(field, { r: this.config.r, edge: this.topology.layout.maxEdgeLength });
    const SB = samples.length / SOLID_SAMPLE_WORDS;
    if (SB > this.bodySampleCapacity)
      throw new Error(`OGC: the moving solid has ${SB} surface samples at its sharp features, the scene authored ${this.bodySampleCapacity} (body.sampleCapacity)`);
    if (SB) writeBufferChunked(this.device.queue, this.contacts, 16 * this.bodySampleBase, samples);
    this.bodySamples = SB;
    this.bodySampleEdges = this.uploadHullEdges(field, this.bodyEdgeBase, this.bodySampleCapacity, "the moving solid", "body.sampleCapacity");
    this.paramWords[OGC_PARAM.SEB] = this.bodySampleEdges;
    this.bodySampleFacets = this.uploadHullFacets(field, this.bodyFacetBase, this.bodySampleCapacity, "the moving solid", "body.sampleCapacity");
    this.paramWords[OGC_PARAM.SFB] = this.bodySampleFacets;
    this.bodyField = field;
    // Every stored brick lies within bodyReach of the body origin: a ball clear of it reads the band.
    const span = 8 * field.cell;
    let reach = 0;
    for (const key of field.bricks.keys()) {
      const b = key.split(",").map(Number);
      let far2 = 0;
      for (let a = 0; a < 3; a++) { const lo = field.origin[a]! + b[a]! * span; far2 += Math.max(lo * lo, (lo + span) ** 2); }
      reach = Math.max(reach, Math.sqrt(far2));
    }
    this.bodyReach = Math.fround(reach * (1 + 2 ** -20));
    new Float32Array(this.paramWords.buffer)[OGC_PARAM.bodyReach] = this.bodyReach;
    this.device.queue.writeBuffer(this.contacts, 56, new Uint32Array([SB]));
    this.paramWords[OGC_PARAM.SB] = SB;
    this.writeDispatchSizes();
  }

  /**
   * The moving solid's poses for the frame about to be encoded: one per step
   * boundary, poses[k] and poses[k + 1] bounding the frame's step k, so a frame of
   * n steps passes n + 1 (an input upload, like an attachment's time: no readback).
   * Every frame with a moving solid must pass them before encodeFrameBegin.
   */
  setBodyPoses(poses: readonly OgcBodyPose[]) {
    if (!this.config.body) throw new Error("OGC: the detector was built without a moving solid (config.body)");
    if (poses.length < 2 || poses.length > this.poseCapacity)
      throw new Error(`OGC: ${poses.length} moving-solid poses for a frame; it takes 2 to ${this.poseCapacity} (body.poseCapacity)`);
    const words = new Uint32Array(4 + OGC_POSE_WORDS * poses.length), f = new Float32Array(words.buffer);
    words[0] = poses.length;
    poses.forEach((p, k) => {
      const [x, y, z, w] = p.orientation, n = Math.hypot(x, y, z, w);
      if (!(n > 0) || Math.abs(n - 1) > 1e-6 || !p.position.every(Number.isFinite)) throw new Error(`OGC: moving-solid pose ${k} needs a finite position and a unit quaternion`);
      const b = 4 + OGC_POSE_WORDS * k;
      f.set(p.position, b);
      // Columns of R(q).
      f.set([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], b + 4);
      f.set([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], b + 8);
      f.set([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], b + 12);
    });
    this.device.queue.writeBuffer(this.contacts, 16 * this.poseTableBase, words);
    this.posesPending = true;
  }

  /** The samples' hull edges (clothSolidSampleEdges) into the contact buffer at vec4 `base`; returns their count. */
  private uploadHullEdges(field: ClothSolidField, base: number, sampleCapacity: number, what: string, knob: string): number {
    const edges = clothSolidSampleEdges(field, { r: this.config.r, edge: this.topology.layout.maxEdgeLength });
    const n = edges.length / 2;
    if (n > OGC_HULL_EDGES_PER_SAMPLE * sampleCapacity)
      throw new Error(`OGC: ${what}'s samples have ${n} hull edges, more than ${OGC_HULL_EDGES_PER_SAMPLE} per authored sample (${knob} ${sampleCapacity})`);
    if (n) writeBufferChunked(this.device.queue, this.contacts, 16 * base, edges);
    return n;
  }

  /** The samples' hull facets (clothSolidSampleFacets) into the contact buffer at vec4 `base`, one vec4 each; returns their count. */
  private uploadHullFacets(field: ClothSolidField, base: number, sampleCapacity: number, what: string, knob: string): number {
    const tri = clothSolidSampleFacets(field, { r: this.config.r, edge: this.topology.layout.maxEdgeLength });
    const n = tri.length / 3;
    if (n > OGC_HULL_FACETS_PER_SAMPLE * sampleCapacity)
      throw new Error(`OGC: ${what}'s samples have ${n} hull facets, more than ${OGC_HULL_FACETS_PER_SAMPLE} per authored sample (${knob} ${sampleCapacity})`);
    if (n) {
      const words = new Uint32Array(4 * n);
      for (let k = 0; k < n; k++) words.set(tri.subarray(3 * k, 3 * k + 3), 4 * k);
      writeBufferChunked(this.device.queue, this.contacts, 16 * base, words);
    }
    return n;
  }

  private writeDispatchSizes() {
    const S = this.solidSamples, SB = this.bodySamples, SE = this.solidSampleEdges + this.bodySampleEdges + this.solidSampleFacets + this.bodySampleFacets;
    if (Math.ceil((this.N + this.E + S + SB + SE) / WG) > 65535) throw new Error("OGC: vertices, edges, surface samples and their hull edges and facets exceed one dispatch dimension");
    this.paramWords[OGC_PARAM.wgNE] = Math.ceil((this.N + this.E + S + SB + SE) / WG);
    this.paramWords[OGC_PARAM.wgPrep] = Math.ceil((this.N + SB) / WG);
    this.device.queue.writeBuffer(this.params, 0, this.paramWords);
  }

  /** Word offset of the solid image in the contact buffer (0: no solid) and its authored capacity. */
  readonly solidBase: number;
  readonly solidCapacityWords: number;
  /** The surface samples: their vec4 offset in the contact buffer, authored capacity, and the current field's count. */
  readonly sampleBase: number;
  readonly solidSampleCapacity: number;
  solidSamples = 0;
  /** The samples' hull edges: vec4 offsets in the contact buffer and the current counts (static, moving). */
  readonly edgeBase: number;
  readonly bodyEdgeBase: number;
  solidSampleEdges = 0;
  bodySampleEdges = 0;
  /** The samples' hull facets: vec4 offsets in the contact buffer, the static ones' capacity, and the current counts. */
  readonly facetBase: number;
  readonly facetCapacity: number;
  readonly bodyFacetBase: number;
  solidSampleFacets = 0;
  bodySampleFacets = 0;

  /**
   * Upload the static solid field (setup and solid edits only; never in a step
   * path). Refuses an image beyond the authored capacity, and a band too thin
   * for the envelope: every missing brick must lie further than
   * r + 1.5 L_max rqMax from where a vertex's round can reach.
   */
  setSolidField(field: ClothSolidField) {
    // Either replacement can change hull connectivity and rebase moving-sample IDs.
    if(this.bvhLayout?.macroCache)this.device.queue.writeBuffer(this.counters,4*OGC_COUNTER.macroInvalid,new Uint32Array([1]));
    if(this.config.conflictWitnessSolids) this.device.queue.writeBuffer(this.counters,4*OGC_COUNTER.witnessCount,new Uint32Array(258));
    if (!this.solidBase) throw new Error("OGC: the detector was built without solidCapacityWords");
    if (field.words.length > this.solidCapacityWords)
      throw new Error(`OGC: the solid field needs ${field.words.length} words, the scene authored ${this.solidCapacityWords}`);
    const need = this.config.r + 1.5 * field.maxLipschitz * this.config.rqMax;
    if (!(field.band >= need)) throw new Error(`OGC: the solid field's band ${field.band} m is below r + 1.5 L_max rqMax = ${need} m`);
    writeBufferChunked(this.device.queue, this.contacts, 4 * this.solidBase, field.words);
    // The sharp features' surface samples, for this cloth's r and longest edge.
    const samples = clothSolidSamples(field, { r: this.config.r, edge: this.topology.layout.maxEdgeLength });
    const S = samples.length / SOLID_SAMPLE_WORDS;
    if (S > this.solidSampleCapacity)
      throw new Error(`OGC: the solid field has ${S} surface samples at its sharp features, the scene authored ${this.solidSampleCapacity} (solidSampleCapacity)`);
    if (S) {
      writeBufferChunked(this.device.queue, this.det, 16 * this.N, samples);
      writeBufferChunked(this.device.queue, this.contacts, 16 * this.sampleBase, samples);
    }
    this.solidSamples = S;
    this.solidSampleEdges = this.uploadHullEdges(field, this.edgeBase, this.solidSampleCapacity, "the solid field", "solidSampleCapacity");
    this.paramWords[OGC_PARAM.SE] = this.solidSampleEdges;
    this.solidSampleFacets = this.uploadHullFacets(field, this.facetBase, this.solidSampleCapacity, "the solid field", "solidSampleCapacity");
    this.paramWords[OGC_PARAM.SF] = this.solidSampleFacets;
    this.device.queue.writeBuffer(this.contacts, 40, new Uint32Array([S]));
    this.paramWords[OGC_PARAM.S] = S;
    this.writeDispatchSizes();
  }

  /**
   * Build the detector and compile its kernels (asynchronously, outside any
   * constructor). Without inputs, `bind` attaches the solver's buffers later:
   * the solver itself is built around `solverBuffer`.
   */
  static async create(device: GPUDevice, mesh: OgcMeshTopology, restPositions: Float32Array, config: OgcContactConfig, inputs?: OgcSolverInputs, batch?: ClothBatchSlot): Promise<OgcContactDetector> {
    let scale = 1;
    for (const c of restPositions) scale = Math.max(scale, Math.abs(c));
    if (batch && batch.batch.detectors[batch.slot]) throw new Error(`OGC: batch slot ${batch.slot} already holds a detector`);
    // A batched detector's queue writes and readbacks land in its own slot of every arena; it compiles at bindBatched,
    // once the solver's arenas (its inputs) exist.
    const d = new OgcContactDetector(batch ? batch.batch.slotDevice(batch.slot, 'detector') : device, buildOgcTopology(mesh, restPositions), config, scale, restPositions, batch);
    if (batch) { batch.batch.detectors[batch.slot] = d; return d; }
    await d.compile();
    if (inputs) d.bind(inputs);
    return d;
  }
  /** Byte offset of the slot in the counters arena (0 unbatched): where a mirror copies the status word from. */
  get countersOffset(): number { return this.batchSlot ? this.batchSlot.slot * this.slotBytes.get(this.counters)! : 0; }

  /** The buffer the solver kernel binds for ogcVertexBlockWGSL. */
  get solverBuffer(): GPUBuffer { return this.contacts; }

  /** metric: the host's fn(v) -> mat3x3<f32> returning H_vv^-1, the projection's metric (OgcVertexBlockOptions.metric). */
  static vertexBlockWGSL(group: number, binding: number, newton = false, metric?: string): string { return ogcVertexBlockWGSL({ group, binding, newton, ...(metric ? { metric } : {}) }); }

  /**
   * What the cloth solver's vertex kernel takes: the block at (group 0, binding) and the buffer it
   * reads; with newton, the global forms too (ogcVertexContactHvLanes, ogcContactEnergyOwnedLanes), and the trial
   * projection in the config's projectionMetric ("hvv": the solver's nwVertexInv). options.energyDifference 'move'
   * (newton.contactEnergyDifference) adds ogcContactEnergyDeltasOwnedLanes, the entries' energy changes formed from the
   * trial moves (the solver defines OGC_NEWTON_TRIALS, ogcXBase and ogcMove); 'absolute' (the default) leaves it out.
   */
  solverContact(binding: number, newton = false, options: { energyDifference?: "absolute" | "move" } = {}): { wgsl: string; buffer: GPUBuffer; verifies: boolean; slotBytes?: number; stateSlotBytes?: number } {
    const metric = newton && this.config.projectionMetric === "hvv" ? { metric: "nwVertexInv" } : {};
    const travel = newton && this.config.travelBound === "off" ? { travelBound: false } : {};
    const difference = options.energyDifference === undefined ? {} : { energyDifference: options.energyDifference };
    return { wgsl: ogcVertexBlockWGSL({ group: 0, binding, newton, ...metric, ...travel, ...difference }), buffer: this.contacts, verifies: !OGC_LEAN && newton && this.verifies,
      ...(this.batchSlot ? { slotBytes: this.slotBytes.get(this.contacts)!, stateSlotBytes: this.slotBytes.get(this.contactState)! } : {}) };
  }

  /**
   * The step hooks for one implicit step of the cloth solver (its ClothStepHooks):
   * the mandatory round and a truncation of the initial guess after the step
   * frame, and after every iteration a truncation of the iteration's accumulated
   * moves, the decision and the (indirect, usually empty) re-detection round.
   * Truncation runs once per iteration, not per colour: it cuts the accumulated
   * displacement against every plane and the solid bound before any detection or
   * commit, so it is as safe; colours within an iteration see untruncated
   * neighbours only in their Gauss-Seidel gradient (rotating sphere, 22.5K
   * vertices, K = 64: 622 -> 244 ms a tick, no intersections either way).
   */
  get stepHooks() {
    return {
      afterFrame: (pass: GPUComputePassEncoder, split?: (pass: GPUComputePassEncoder) => GPUComputePassEncoder) => {
        if (OGC_LEAN_LEVEL >= 2) { this.leanIteration = 0; this.encodeStepBegin(pass); this.leanStart = OGC_LEAN_LEVEL >= 3; pass = this.encodeDetection(pass, true, split); this.leanStart = false; this.run(pass, "lean", Math.ceil(this.N / WG)); this.hvCache(pass); return pass; }
        if (OGC_LEAN) { this.run(pass, "stepBegin", 1); this.run(pass, "lean", Math.ceil(this.N / WG)); return pass; }
        this.encodeStepBegin(pass); pass = this.encodeDetection(pass, true, split); this.encodeTruncate(pass); return pass;
      },
      afterIteration: (pass: GPUComputePassEncoder) => { this.encodeTruncate(pass); this.encodeDecide(pass); this.encodeDetection(pass, false); },
      // The solver's two-level correction moves every vertex at once: truncate that move too.
      afterCoarse: (pass: GPUComputePassEncoder) => { this.encodeTruncate(pass); },
      // A Newton solver (newton config): filter its direction, then after its step re-detect.
      filter: (pass: GPUComputePassEncoder) => { if (!OGC_LEAN) this.encodeFilter(pass); },
      beforeFinish: (pass: GPUComputePassEncoder) => {
        if (LEAN_UNTANGLE > 0) {
          const H = this.config.bucketCount, B1 = Math.ceil(H / 1024), B2 = Math.ceil(B1 / 1024), wgT = Math.max(1, Math.ceil(this.T / WG));
          this.run(pass, "xCount", wgT); this.run(pass, "scan1", B1); this.run(pass, "scan2", B2); this.run(pass, "scan3", 1);
          this.run(pass, "xInsert", wgT); this.run(pass, "xUntangle" as never, wgT); this.run(pass, "xUntangleApply" as never, Math.ceil(this.N / WG));
        }
        if (OGC_LEAN_LEVEL !== 2 && OGC_LEAN_LEVEL !== 4 && OGC_LEAN_LEVEL !== 6) return;
        if (this.bvhLayout?.pairGeometry) this.run(pass, "pairGeometryReset", Math.ceil(this.bvhLayout.pairGeometry.buckets / WG));
        if (this.bvhLayout?.macroCache) this.run(pass, "macroReset", Math.ceil(this.bvhLayout.macroCache.queries / WG));
        if (this.candidateLayout) this.run(pass, "cacheReset", 1);
        this.run(pass, "rearm", 1); this.encodeDetection(pass, true); this.encodeTruncate(pass);
      },
      afterNewtonStep: (pass: GPUComputePassEncoder, last = false) => {
        if (OGC_LEAN_LEVEL >= 5 && LEAN_RELIST.includes(++this.leanIteration) && !last) {
          if (this.bvhLayout?.pairGeometry) this.run(pass, "pairGeometryReset", Math.ceil(this.bvhLayout.pairGeometry.buckets / WG));
          if (this.bvhLayout?.macroCache) this.run(pass, "macroReset", Math.ceil(this.bvhLayout.macroCache.queries / WG));
          if (this.candidateLayout) this.run(pass, "cacheReset", 1);
          this.run(pass, "rearm", 1); this.leanStart = true; this.encodeDetection(pass, true); this.leanStart = false; this.run(pass, "lean", Math.ceil(this.N / WG));
          this.hvCache(pass);
          return;
        }
        if (OGC_LEAN_LEVEL >= 2) { if (!last) this.hvCache(pass); return; } if (OGC_LEAN) this.run(pass, "lean", Math.ceil(this.N / WG)); else this.encodeAfterNewtonStep(pass, last); },
      // Once per step, after the last position update and before velocities and history.
      stepEnd: (pass: GPUComputePassEncoder) => { if (OGC_LEAN_LEVEL !== 1) this.encodeContactState(pass); },
    };
  }

  private async compile() {
    const specs = this.kernelSpecs();
    await Promise.all(specs.map(async ([name, code, bindings, override]) => {
      const module = this.device.createShaderModule({ label: `ogc ${name}`, code });
      const pipeline = await this.device.createComputePipelineAsync({ label: `ogc ${name}`, layout: "auto", compute: { module, entryPoint: "main" } }).catch(async error => {
        const info = await module.getCompilationInfo();
        throw new Error(`ogc ${name}: ${info.messages.map(m => `${m.lineNum}:${m.linePos} ${m.message}`).join("\n") || String(error)}`);
      });
      this.kernels.set(name, { pipeline, bindings, override });
    }));
  }

  private kernelSpecs(): [string, string, number[], Record<number, "positions">?][] {
    const specs: [string, string, number[], Record<number, "positions">?][] = [
      ["prep", OGC_PREP_WGSL, [0, 2, 3, 4, 5, 8, 9, 13, 14, 15, 17]],
      ["cell", OGC_CELL_WGSL, [0, 9]],
      ["count", ogcGridCountWGSL(false), [0, 1, 4, 5, 6, 9, 14]],
      ["scan1", ogcScanWGSL(1), [0, 6, 7]],
      ["scan2", ogcScanWGSL(2), [0, 7]],
      ["scan3", ogcScanWGSL(3), [0, 7]],
      ["insert", ogcGridInsertWGSL(false), [0, 1, 4, 5, 6, 7, 9, 14]],
      ...OGC_QUERY_ROLES.map(role => [role, ogcQueryWGSL(role), [0, 1, 4, 5, 7, 8, 9, 11, 14]] as [string, string, number[]]),
      ["bound", OGC_BOUND_WGSL, [0, 1, 4, 5, 8, 9, 12]],
      ["stepBegin", OGC_STEP_BEGIN_WGSL, [0, 8, 9, 10]],
      ...(OGC_LEAN ? [["lean", OGC_LEAN_WGSL, [0, 2, 8, 9, 13]] as [string, string, number[]], ["rearm", OGC_REARM_WGSL, [0, 8, 9, 10]] as [string, string, number[]]] : []),
      ["decide", ogcDecideWGSL(!!this.config.newton, this.config.contactFreeze === "mandatory"), this.config.newton ? [0, 8, 9, 10, 19] : [0, 9, 10]],
      ["redo", OGC_REDO_WGSL, [0, 8, 9, 10]],
      ["redoLast", OGC_REDO_LAST_WGSL, [0, 9, 10]],
      ["frameBegin", ogcFrameBeginWGSL(OGC_FRAME_COUNTERS), [9]],
      ["planes", ogcPlanesWGSL(!!this.config.newton, "truncate"), [0, 2, 4, 5, 9, 11, 14]],
      ...(this.config.newton ? [
        ["filterBegin", OGC_FILTER_BEGIN_WGSL, [0, 8, 9, 16]],
        ["filterPlanes", ogcPlanesWGSL(true, "filter"), [0, 2, 4, 5, 8, 9, 11, 14, 15]],
        ["filterAlloc", OGC_FILTER_ALLOC_WGSL, [0, 5, 8, 9]],
        ["filterRecords", ogcPlanesWGSL(true, "records"), [0, 2, 4, 5, 8, 9, 11, 14, 15]],
        ["filter", OGC_FILTER_WGSL, [0, 2, 4, 5, 8, 9, 14, 15, 16]],
        ["verifyArgs", ogcVerifyArgsWGSL(false), [0, 9, 19, 20]],
        ["verifyArgsLast", ogcVerifyArgsWGSL(true), [0, 9, 19, 20]],
        ["verify", ogcVerifyWGSL(this.config.bvhVerify ? this.bvhLayout : undefined), [0, 1, 2, 4, 5, 7, 8, 9, 14]],
      ] as [string, string, number[]][] : []),
      ["apply", OGC_APPLY_WGSL, [0, 2, 4, 5, 8, 9, 14]],
      ["contactState", OGC_CONTACT_STATE_WGSL, [0, 1, 2, 5, 8, 13, 18]],
      // Intersection counting reads the solver's current positions where detection reads x_det.
      ["xCount", ogcGridCountWGSL(true), [0, 1, 4, 6, 9], { 4: "positions" }],
      ["xInsert", ogcGridInsertWGSL(true), [0, 1, 4, 6, 7, 9], { 4: "positions" }],
      ["xTest", OGC_INTERSECT_WGSL, [0, 1, 4, 7, 8, 9], { 4: "positions" }],
      ...(OGC_HV_CACHE > 0 && OGC_LEAN_LEVEL >= 3 ? [["hvCache", OGC_HV_CACHE_KERNEL_WGSL, [0, 1, 2, 8, 13]]] as never[] : []),
      ...(LEAN_UNTANGLE > 0 ? [["xUntangle", ogcUntangleWGSL(this.untangleOff), [0, 1, 4, 5, 7, 8, 9], { 4: "positions" }], ["xUntangleApply", ogcUntangleApplyWGSL(this.untangleOff, LEAN_UNTANGLE), [0, 4, 5], { 4: "positions" }]] as never[] : []),
    ];
    // The locality switch: the query roles' variants and its round pass (off: the specs above, untouched).
    const loc = this.locality;
    if (loc.topology || loc.geometry || this.config.separationCulling || this.config.uniqueEdgePairs || this.config.conflictWitnesses) {
      for (const spec of specs) if ((OGC_QUERY_ROLES as readonly string[]).includes(spec[0])) { spec[1] = ogcQueryWGSL(spec[0] as (typeof OGC_QUERY_ROLES)[number], loc, undefined, this.config.separationCulling, undefined, this.config.uniqueEdgePairs, undefined, this.config.conflictWitnesses ? "capture" : undefined,this.config.conflictWitnessSolids); spec[2] = ogcQueryBindings(loc); }
      if (loc.geometry) specs.push(["locGeometry", OGC_LOC_GEOMETRY_WGSL, [0, 4, 5, 14, 25]]);
    }
    if (this.candidateLayout) {
      const cache = this.candidateLayout;
      for (const spec of specs) if ((OGC_QUERY_ROLES as readonly string[]).includes(spec[0])) {
        spec[1] = ogcQueryWGSL(spec[0] as (typeof OGC_QUERY_ROLES)[number], loc, cache, this.config.separationCulling, undefined, this.config.uniqueEdgePairs, undefined, this.config.conflictWitnesses ? "capture" : undefined,this.config.conflictWitnessSolids);
        spec[2] = ogcQueryBindings(loc);
      }
      specs.push(["cacheReset", ogcCandidateCacheWGSL("reset", cache), [7]],
        ["cacheBegin", ogcCandidateCacheWGSL("begin", cache), [7]],
        ["cacheCheck", ogcCandidateCacheWGSL("check", cache), [0, 1, 4, 5, 7, 14]]);
    }
    if (this.bvhLayout) {
      const bvh=this.bvhLayout;
      if(bvh.pairGeometry)specs.push(["pairGeometryReset",pairGeometryResetWGSL(bvh.pairGeometry),[5]],["pairGeometryBounds",ogcPairGeometryBoundsWGSL(bvh.pairGeometry,this.locality.geometry),[0,4,5,9,10,...(bvh.pairGeometry.decisions ? [14] : [])]]);
      if(bvh.macroCache)specs.push(["macroBounds",ogcMacroBoundsWGSL(bvh),[0,4,5,7,8,9,10,14]], ["macroReset",macroCacheResetWGSL(bvh),[7,9]]);
      for (const spec of specs) if ((OGC_QUERY_ROLES as readonly string[]).includes(spec[0])) {
        spec[1]=ogcQueryWGSL(spec[0] as (typeof OGC_QUERY_ROLES)[number],loc,undefined,this.config.separationCulling,bvh,this.config.uniqueEdgePairs,undefined,this.config.conflictWitnesses ? "capture" : undefined,this.config.conflictWitnessSolids);
        spec[2]=ogcQueryBindings(loc);
      }
      if(bvh.macroCache && this.config.macroSpecialize !== false){
        const sample=specs.find(s=>s[0]==="querySample")!;
        const gate=(source:string,cached:boolean)=>{
          const marker="  if (64u * wg.x + 64u <= roleLo || 64u * wg.x >= roleHi) { return; }";
          if(!source.includes(marker))throw new Error('Missing query-role guard');
          return "var<workgroup> macroChoice:u32;\n"+source.replace(marker,marker+`
  if(li==0u){macroChoice=select(0u,1u,${this.config.macroWholeStep ? "" : "atomicLoad(&counters[OGC_ROUNDS])==0u && "}atomicLoad(&counters[1120u])==0u);}
  let useCache=workgroupUniformLoad(&macroChoice);
  if(useCache${cached ? '==' : '!='}0u){return;}
`);
        };
        specs.push(["querySampleCached",gate(sample[1],true),sample[2]]);
        sample[1]=gate(ogcQueryWGSL('querySample',loc,undefined,this.config.separationCulling,{...bvh,macroCache:undefined},this.config.uniqueEdgePairs,undefined,this.config.conflictWitnesses ? 'capture' : undefined,this.config.conflictWitnessSolids),false);
      }
      bvh.levels.forEach((_,level)=>{if(level>bvh.fusedTop)specs.push([`bvh${level}`,ogcBVHRefitWGSL(bvh,level),[0,1,4,5,7,...(bvh.macroCache ? [9] : []),10,14]]);});
      if(bvh.levels.length)specs.push(["bvhTop",ogcBVHRefitWGSL(bvh,-1),[0,1,4,5,7,...(bvh.macroCache ? [9] : []),10,14]]);
    }
    if(this.config.edgeStageCapacity){
      const capacity=this.config.edgeStageCapacity,bvh=this.bvhLayout!;
      const query=specs.find(s=>s[0]==="queryEdge")!;
      specs.push(["edgeStageFallback",query[1],query[2]]);
      query[1]=ogcQueryWGSL("queryEdge",loc,undefined,this.config.separationCulling,bvh,true,"collect",this.config.conflictWitnesses ? "capture" : undefined,this.config.conflictWitnessSolids);
      query[2]=ogcQueryBindings(loc).filter(b=>b!==8 && (!loc.geometry || (b!==4 && b!==14)));
      specs.push(["edgeStageConsume",ogcQueryWGSL("queryEdge",loc,undefined,this.config.separationCulling,bvh,true,"consume",this.config.conflictWitnesses ? "capture" : undefined,this.config.conflictWitnessSolids),ogcQueryBindings(loc).filter(b=>b!==24)],
        ["edgeStageReset",ogcEdgeStageControlWGSL(capacity,true),[9]],
        ["edgeStageArgs",ogcEdgeStageControlWGSL(capacity,false,this.config.edgeStageWorkgroupSize),[9,10]]);
    }
    if(this.config.vertexStage){
      const bvh=this.bvhLayout!,query=specs.find(s=>s[0]==="queryVertex")!;
      specs.push(["vertexStageFallback",query[1],query[2]]);
      query[1]=ogcQueryWGSL("queryVertex",loc,undefined,this.config.separationCulling,bvh,true,"collect",this.config.conflictWitnesses ? "capture" : undefined,this.config.conflictWitnessSolids);
      query[2]=ogcQueryBindings(loc).filter(b=>b!==8 && (!loc.topology || b!==1) && (!loc.geometry || (b!==4 && b!==14)));
      specs.push(["vertexStageConsume",ogcQueryWGSL("queryVertex",loc,undefined,this.config.separationCulling,bvh,true,"consume",this.config.conflictWitnesses ? "capture" : undefined,this.config.conflictWitnessSolids),ogcQueryBindings(loc).filter(b=>b!==24)]);
    }
    if(this.config.conflictWitnesses){
      specs.push(["witnessProbe",(this.config.conflictWitnessSolids ? ogcSolidWitnessProbeWGSL : ogcWitnessProbeWGSL)(loc,!!this.config.separationCulling),[0,4,8,9,10,14,...(loc.geometry?[25]:[5])]],
        ["witnessGate",OGC_WITNESS_GATE_WGSL,[9,10]]);
    }
    return specs;
  }

  /** Word (relative to the own copies at OGC_COUNTER_WORDS, and to the combined buffer) of an indirect kernel's record. */
  private indirectWord(name: string): number | undefined {
    if (name === "querySampleCached") return 21;
    if (name === "edgeStageConsume" || name === "vertexStageConsume") return 27;
    if (name === "edgeStageFallback" || name === "vertexStageFallback") return 30;
    if (name === "planes" || name === "filterPlanes" || name === "filterRecords") return this.argsWords;
    if (name === "verify") return this.argsWords + 3;
    const k = ({ ...DISPATCH, ...LOC_DISPATCH } as Record<string, number>)[name];
    return k === undefined ? undefined : 3 * k;
  }

  /**
   * A batched detector's launch state, shared by the batch (built by its first member, after the solver's arenas
   * exist): every kernel rewritten for the batch's slots (batch-wgsl.ts) and bound once over the arenas, the indirect
   * kernels gated by their own records, and the combine that forms each indirect launch's counts.
   */
  async bindBatched(inputs: OgcSolverInputs, strides: { positions: number; state: number; newton: number }) {
    const b = this.batchSlot!.batch, slot = this.batchSlot!.slot, d = this.device;
    if (this.inputs) throw new Error("OGC: the detector is already bound to a solver");
    this.validateInputs(inputs);
    this.inputs = inputs;
    b.setSolverStrides(strides.positions, strides.state, strides.newton);
    const res = (x: GPUBuffer | GPUBufferBinding): GPUBufferBinding => ("buffer" in x ? x : { buffer: x });
    // A solver input as the whole arena from slot 0's view: its offset within the slot, to the arena's end.
    const view = (x: GPUBuffer | GPUBufferBinding, stride: number): GPUBufferBinding => {
      const r = res(x), offset = (r.offset ?? 0) - slot * stride;
      if (offset < 0 || offset >= stride) throw new Error("OGC: a batched solver input lies outside its slot");
      return { buffer: r.buffer, offset, size: r.buffer.size - offset };
    };
    const own = (x: GPUBuffer): GPUBufferBinding => ({ buffer: x });
    const input = { positions: [view(inputs.positions, strides.positions), strides.positions] as const,
      velocities: [view(inputs.velocities, strides.state), strides.state] as const,
      stepStart: inputs.stepStart ? [view(inputs.stepStart, strides.state), strides.state] as const : undefined,
      direction: inputs.direction ? [view(inputs.direction, strides.newton), strides.newton] as const : undefined,
      target: inputs.target ? [view(inputs.target, strides.state), strides.state] as const : undefined,
      control: inputs.control ? [view(inputs.control, strides.newton), strides.newton] as const : undefined };
    const slots = (x: GPUBuffer) => this.slotBytes.get(x)!;
    const all: Record<number, readonly [GPUBufferBinding, number] | undefined> = {
      0: [own(this.params), slots(this.params)], 1: [own(this.topo), slots(this.topo)], 2: input.positions, 3: input.velocities, 4: [own(this.det), slots(this.det)], 5: [own(this.work), slots(this.work)],
      6: [own(this.counts), slots(this.counts)], 7: [own(this.grid), slots(this.grid)], 8: [own(this.contacts), slots(this.contacts)], 9: [own(this.counters), slots(this.counters)],
      10: [own(this.args), slots(this.args)], 11: [own(this.pairs), slots(this.pairs)], 12: [own(this.planesArgs), slots(this.planesArgs)],
      13: input.stepStart ?? input.positions, 14: [own(this.pred), slots(this.pred)], 15: input.direction ?? input.positions, 16: [own(this.alpha), slots(this.alpha)],
      17: input.target ?? input.positions, 18: [own(this.contactState), slots(this.contactState)], 19: input.control ?? [own(this.alpha), slots(this.alpha)],
      20: [own(this.verifyArgs), slots(this.verifyArgs)],
      24: this.locBuffer ? [own(this.locBuffer), slots(this.locBuffer)] : undefined, 25: this.geoBuffer ? [own(this.geoBuffer), slots(this.geoBuffer)] : undefined,
    };
    // arrayLength(&nwctl) (binding 19) as the unbatched binding has it: the control record, or the alpha placeholder.
    const controlLength = Math.floor((inputs.control ? inputs.control.size ?? 48 : Math.max(16, Math.ceil((this.config.newton ? 4 * (this.N + 1) : 4) / 16) * 16)) / 16);
    this.setLevelOn(inputs);
    const CW = OGC_COUNTER_WORDS, AW = this.argsWords;
    const specs = this.kernelSpecs();
    // The intersection count's scans run direct: their ungated twins.
    for (const name of ["scan1", "scan2", "scan3"]) { const sp = specs.find(x => x[0] === name); if (sp) specs.push([`direct:${name}`, sp[1], [...sp[2]]]); }
    const key = JSON.stringify({ specs: specs.map(x => [x[0], x[1], x[2], x[3] ?? null]), slots: [...this.slotBytes.values()], strides, controlLength, AW, rounds: this.roundKernels,
      N: this.N, T: this.T, E: this.E, bvh: this.bvhLayout ? { levels: this.bvhLayout.levels, fusedTop: this.bvhLayout.fusedTop, macro: this.bvhLayout.macroCache ?? null, pair: this.bvhLayout.pairGeometry ?? null } : null,
      config: { ...this.config, body: this.config.body ?? null } });
    this.batched = await b.share("detector", key, async (): Promise<OgcBatchShared> => {
      const kernels = new Map<string, Kernel & { bindGroup: GPUBindGroup }>();
      await Promise.all(specs.map(async ([name, source, bindingList, override]) => {
        const bindings = [...bindingList];
        let code = source;
        const word = name.startsWith("direct:") ? undefined : this.indirectWord(name);
        let ownExpr: string | undefined;
        if (word !== undefined) {
          // The kernel's own counts, from the copies the combine left after its counters.
          let counters = /@binding\(\s*9\s*\)\s*var\s*<[^>]*>\s*(\w+)\s*:\s*array\s*<\s*atomic/.exec(code)?.[1];
          if (!counters) {
            if (/@binding\(\s*9\s*\)/.test(code)) throw new Error(`OGC batch: kernel ${name} binds 9 as something other than the atomic counters`);
            counters = "ogcBatchCounters";
            code += `\n@group(0) @binding(9) var<storage, read_write> ${counters}: array<atomic<u32>>;\n`;
            bindings.push(9);
          }
          const at = (k: number) => `atomicLoad(&${counters}[${CW + word + k}u])`;
          ownExpr = `vec3u(${at(0)}, ${at(1)}, ${at(2)})`;
        }
        const arenas: Record<string, { bytes: number; length?: number }> = {};
        for (const i of bindings) if (!all[i]) throw new Error(`OGC batch: kernel ${name} binds ${i}, which a batched detector does not have`);
        for (const i of bindings) {
          if (i === 0) continue;
          const [, stride] = override?.[i] === "positions" ? all[2]! : all[i]!;
          arenas[i] = { bytes: stride, ...(i === 19 ? { length: controlLength } : {}) };
        }
        const batched = clothBatchWGSL(code, { capacity: CLOTH_BATCH_SLOTS, docBinding: BATCH_DOC_BINDING, uniforms: bindings.includes(0) ? { 0: 4 * OGC_PARAM_WORDS } : {}, arenas, ...(ownExpr ? { indirect: { main: ownExpr } } : {}) });
        const module = d.createShaderModule({ label: `ogc batch ${name}`, code: batched });
        const pipeline = await d.createComputePipelineAsync({ label: `ogc ${name.replace(/^direct:/, '')}`, layout: "auto", compute: { module, entryPoint: "main" } }).catch(async error => {
          const info = await module.getCompilationInfo();
          throw new Error(`ogc batch ${name}: ${info.messages.map(m => `${m.lineNum}:${m.linePos} ${m.message}`).join("\n") || String(error)}`);
        });
        const entries: GPUBindGroupEntry[] = bindings.map(i => ({ binding: i, resource: override?.[i] === "positions" ? all[2]![0] : all[i]![0] }));
        entries.push({ binding: BATCH_DOC_BINDING, resource: { buffer: b.docUniform } });
        const bindGroup = d.createBindGroup({ label: `ogc batch ${name}`, layout: pipeline.getBindGroupLayout(0), entries });
        // A kernel binding an indirect record writable may have written it: the next indirect launch combines first.
        const writesArgs = [10, 12, 20].some(i => new RegExp(`@binding\\(\\s*${i}\\s*\\)\\s*var\\s*<\\s*storage\\s*,\\s*read_write`).test(code));
        kernels.set(name, { pipeline, bindings, ...(override ? { override } : {}), bindGroup, writesArgs });
      }));
      const combined = b.sharedBuffer("detector", "combined args", 4 * (AW + 6), GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC);
      const code = clothBatchCombineWGSL([{ words: slots(this.args) / 4, first: 0, records: AW / 3 }, { words: slots(this.planesArgs) / 4, first: 0, records: 1 }, { words: slots(this.verifyArgs) / 4, first: 0, records: 1 }],
        { strideWords: slots(this.counters) / 4, word: CW, atomic: true });
      const cm = d.createShaderModule({ label: "ogc batch combine", code });
      const pipeline = await d.createComputePipelineAsync({ label: "ogc combine", layout: "auto", compute: { module: cm, entryPoint: "main" } });
      const group = d.createBindGroup({ label: "ogc batch combine", layout: pipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: this.args } }, { binding: 1, resource: { buffer: this.planesArgs } }, { binding: 2, resource: { buffer: this.verifyArgs } },
        { binding: 3, resource: { buffer: combined } }, { binding: 4, resource: { buffer: this.counters } }, { binding: 5, resource: { buffer: b.docUniform } }] });
      const shared: OgcBatchShared = { kernels, combine: { pipeline, group, combined }, dirty: true };
      b.maskListeners.add(() => { shared.dirty = true; });
      return shared;
    });
  }
  /** Mark the batch's combined records stale (a membership change, a CPU write of a record). */
  markBatchDirty(): void { if (this.batched) this.batched.dirty = true; }

  /** Attach the solver's positions and step-start velocities (once, at setup). */
  private validateInputs(inputs: OgcSolverInputs) {
    if (this.config.newton && !inputs.direction) throw new Error("OGC: a newton detector needs the solver's direction buffer");
    if (!this.config.newton && inputs.direction) throw new Error("OGC: a direction is bound only with the newton config");
    if (!this.config.newton && inputs.control) throw new Error("OGC: a Newton control record is bound only with the newton config");
    if (this.prediction === "guess" && !inputs.stepStart) throw new Error('OGC: prediction "guess" needs the solver\'s stepStart (x_t) with the guess in positions');
    if (this.prediction === "target" && !(inputs.stepStart && inputs.target)) throw new Error('OGC: prediction "target" needs the solver\'s stepStart (x_t) and its inertial target y');
    if (this.prediction !== "target" && inputs.target) throw new Error('OGC: a target is bound only with prediction "target"');
  }
  private setLevelOn(inputs: OgcSolverInputs) {
    // Levelled re-detection: with the solver's control, for planar predicted DAT (held or isotropic rounds predict 0).
    const levelOn = !!inputs.control && this.paramWords[OGC_PARAM.mode] === OGC_TRUNCATION.planar && this.paramWords[OGC_PARAM.predict] !== 0;
    this.paramWords[OGC_PARAM.levelOn] = levelOn ? 1 : 0;
    this.device.queue.writeBuffer(this.params, 4 * OGC_PARAM.levelOn, new Uint32Array([this.paramWords[OGC_PARAM.levelOn]!]));
  }
  bind(inputs: OgcSolverInputs) {
    if (this.batchSlot) throw new Error("OGC: a batched detector binds its solver with bindBatched");
    if (this.inputs) throw new Error("OGC: the detector is already bound to a solver");
    this.validateInputs(inputs);
    this.inputs = inputs;
    const res = (b: GPUBuffer | GPUBufferBinding): GPUBufferBinding => ("buffer" in b ? b : { buffer: b });
    const all: Record<number, GPUBufferBinding> = {
      0: res(this.params), 1: res(this.topo), 2: res(inputs.positions), 3: res(inputs.velocities), 4: res(this.det), 5: res(this.work),
      6: res(this.counts), 7: res(this.grid), 8: res(this.contacts), 9: res(this.counters), 10: res(this.args), 11: res(this.pairs), 12: res(this.planesArgs),
      13: res(inputs.stepStart ?? inputs.positions), 14: res(this.pred),
      15: res(inputs.direction ?? inputs.positions), 16: res(this.alpha), 17: res(inputs.target ?? inputs.positions),
      18: res(this.contactState), 19: res(inputs.control ?? this.alpha), 20: res(this.verifyArgs),
    };
    this.setLevelOn(inputs);
    if (this.locBuffer) all[24] = res(this.locBuffer);
    if (this.geoBuffer) all[25] = res(this.geoBuffer);
    for (const [name, k] of this.kernels) {
      k.bindGroup = this.device.createBindGroup({
        label: `ogc ${name}`, layout: k.pipeline.getBindGroupLayout(0),
        entries: k.bindings.map(i => ({ binding: i, resource: k.override?.[i] === "positions" ? all[2]! : all[i]! })),
      });
    }
  }

  private kernel(name: string): Kernel & { bindGroup: GPUBindGroup } {
    const k = this.kernels.get(name)!;
    if (!k.bindGroup) throw new Error("OGC: bind the solver's buffers before encoding");
    return k as Kernel & { bindGroup: GPUBindGroup };
  }

  private run(pass: GPUComputePassEncoder, name: string, workgroups: number) {
    if (this.batched) return this.runBatched(pass, name, workgroups);
    const k = this.kernel(name);
    pass.setPipeline(k.pipeline); pass.setBindGroup(0, k.bindGroup); pass.dispatchWorkgroups(workgroups);
  }
  /** A batched launch: direct with the batch's slots in z, or indirect from the combined records (formed first when a
   * record was written since the last combine); each document's workgroups gate on its own record. */
  private runBatched(pass: GPUComputePassEncoder, name: string, workgroups?: number) {
    const B = this.batched!, k = B.kernels.get(name), slots = this.batchSlot!.batch.slots;
    if (!k) throw new Error(`OGC batch: no kernel ${name}`);
    if (!slots) return;
    if (workgroups === undefined) {
      const word = this.indirectWord(name);
      if (word === undefined) throw new Error(`OGC batch: ${name} has no indirect record`);
      if (B.dirty) { pass.setPipeline(B.combine.pipeline); pass.setBindGroup(0, B.combine.group); pass.dispatchWorkgroups(1); B.dirty = false; }
      pass.setPipeline(k.pipeline); pass.setBindGroup(0, k.bindGroup); pass.dispatchWorkgroupsIndirect(B.combine.combined, 4 * word);
    } else {
      if (workgroups <= 0) return;
      pass.setPipeline(k.pipeline); pass.setBindGroup(0, k.bindGroup); pass.dispatchWorkgroups(workgroups, 1, slots);
    }
    if (k.writesArgs) B.dirty = true;
  }
  /** Encode the frame begin of every active document of `batch` (one launch serves them all). */
  static encodeBatchFrameBegin(batch: ClothBatch, pass: GPUComputePassEncoder) {
    const cohort = batch.activeSlots.map(s => batch.detectors[s] as OgcContactDetector);
    if (!cohort.length) return;
    for (const d of cohort) if (d.bodyField && !d.posesPending) throw new Error("OGC: a frame with a moving solid needs its poses (setBodyPoses) before it begins");
    if (cohort.some(d => !!d.bodyField !== !!cohort[0]!.bodyField)) throw new Error("OGC: batched detectors must agree on a moving solid");
    for (const d of cohort) d.posesPending = false;
    // Membership may have changed since the last frame: the next indirect launch combines afresh.
    cohort[0]!.markBatchDirty();
    cohort[0]!.run(pass, "frameBegin", 1);
  }
  private runIndirect(pass: GPUComputePassEncoder, name: RoundKernel) {
    if (this.batched) {
      // The direct round kernels keep their direct counts (the same for every document of the batch).
      if (name === 'pairGeometryBounds') return this.run(pass, name, Math.ceil(this.N / WG));
      if (name === 'macroBounds') return this.run(pass, name, Math.ceil(this.bvhLayout!.macroCache!.vertices / WG));
      if (name === 'witnessProbe' || name === 'witnessGate' || name === 'edgeStageReset' || name === 'edgeStageArgs' || name === 'bvhTop') return this.run(pass, name, 1);
      if (name.startsWith('bvh')) return this.run(pass, name, Math.ceil(this.bvhLayout!.levels[Number(name.slice(3))]!.count / WG));
      return this.runBatched(pass, name);
    }
    if(name==='querySampleCached'){const k=this.kernel(name);pass.setPipeline(k.pipeline);pass.setBindGroup(0,k.bindGroup);pass.dispatchWorkgroupsIndirect(this.args,84);return;}
    if(name==='pairGeometryBounds'){this.run(pass,name,Math.ceil(this.N/WG));return;}
    if(name==='macroBounds'){this.run(pass,name,Math.ceil(this.bvhLayout!.macroCache!.vertices/WG));return;}
    if(name==='witnessProbe'||name==='witnessGate'){this.run(pass,name,1);return;}
    if(name==='edgeStageReset'||name==='edgeStageArgs'){this.run(pass,name,1);return;}
    if(name==='edgeStageConsume'||name==='edgeStageFallback'||name==='vertexStageConsume'||name==='vertexStageFallback'){
      const k=this.kernel(name);pass.setPipeline(k.pipeline);pass.setBindGroup(0,k.bindGroup);
      pass.dispatchWorkgroupsIndirect(this.args,(name==='edgeStageConsume'||name==='vertexStageConsume')?108:120);return;
    }
    if (name === 'bvhTop') { this.run(pass,name,1); return; }
    if (name.startsWith('bvh')) { this.run(pass,name,Math.ceil(this.bvhLayout!.levels[Number(name.slice(3))]!.count/WG)); return; }
    const k = this.kernel(name);
    pass.setPipeline(k.pipeline); pass.setBindGroup(0, k.bindGroup); pass.dispatchWorkgroupsIndirect(this.args, 12 * { ...DISPATCH, ...LOC_DISPATCH }[name as keyof typeof DISPATCH | keyof typeof LOC_DISPATCH]);
  }

  /** Reset the per-frame statistics (status and peaks persist). */
  encodeFrameBegin(pass: GPUComputePassEncoder) {
    if (this.batchSlot) throw new Error("OGC: a batched detector's frame begins with its batch (OgcContactDetector.encodeBatchFrameBegin)");
    if (this.bodyField && !this.posesPending) throw new Error("OGC: a frame with a moving solid needs its poses (setBodyPoses) before it begins");
    this.posesPending = false;
    this.run(pass, "frameBegin", 1);
  }
  /** Start of a step: arm the mandatory detection round. */
  encodeStepBegin(pass: GPUComputePassEncoder) {
    if(this.bvhLayout?.pairGeometry)this.run(pass,"pairGeometryReset",Math.ceil(this.bvhLayout.pairGeometry.buckets/WG));
    if(this.bvhLayout?.macroCache)this.run(pass,"macroReset",Math.ceil(this.bvhLayout.macroCache.queries/WG));
    if (this.candidateLayout) this.run(pass, "cacheReset", 1);
    this.run(pass, "stepBegin", 1);
  }
  /**
   * One detection round, dispatched indirectly: zero workgroups unless armed;
   * then the redo decisions, each with the round again (zero workgroups unless the
   * last had a conflict). The step's mandatory round (after encodeStepBegin) needs the
   * mandatory count of redos; a later round (after encodeDecide) passes false.
   */
  /** With `split` (ClothGPUSolver.encodeStep's), the mandatory chain's redo slots are submitted in chunks of 16. */
  encodeDetection(pass: GPUComputePassEncoder, mandatory = true, split?: (pass: GPUComputePassEncoder) => GPUComputePassEncoder): GPUComputePassEncoder {
    for (const name of this.roundKernels) this.runIndirect(pass, name);
    // The mandatory round's least-shift redos and fail-safe (OGC_REDO_WGSL), with a moving solid its
    // impact zones too (redoCap, as the kernel counts it). A later round predicts 0 about the
    // iterate, the moving solid at rest at its end pose (a_v = 0 exactly): only its levelled form
    // can conflict, and its one redo (unlevelled) cannot; a conflict there fails as heldConflict.
    const slots = this.leanStart ? 0 : !mandatory ? 1 : OGC_LEAN_LEVEL >= 6 ? LEAN_REDOS : this.bodyField ? (this.config.mandatoryRedoCap ?? OGC_REDO_MANDATORY) : (this.config.redoRounds ?? OGC_REDO_ROUNDS) + 1;
    for (let k = 0; k < slots; k++) {
      if (split && k % 16 === 0) pass = split(pass);
      this.run(pass, "redo", 1);
      for (const name of this.roundKernels) this.runIndirect(pass, name);
    }
    if (!this.leanStart) this.run(pass, "redoLast", 1);
    return pass;
  }
  /** One kernel of a detection round, indirectly, or the redo decision (profiling only). */
  encodeRoundKernel(pass: GPUComputePassEncoder, name: RoundKernel | "redo") {
    if (name === "redo") this.run(pass, "redo", 1); else this.runIndirect(pass, name);
  }
  /** The truncation's two kernels, one at a time (profiling only). */
  encodeTruncateKernel(pass: GPUComputePassEncoder, name: "planes" | "apply") {
    if (name === "apply") { this.run(pass, "apply", Math.ceil(this.N / WG)); return; }
    if (this.batched) return this.runBatched(pass, "planes");
    const k = this.kernel("planes");
    pass.setPipeline(k.pipeline); pass.setBindGroup(0, k.bindGroup); pass.dispatchWorkgroupsIndirect(this.planesArgs, 0);
  }
  /** Between iterations: count the iteration's truncations and arm a round when gamma_e N were truncated. */
  /** EXPERIMENT (CLOTH_LEAN >= 3): the round being encoded only lists pair entries (no redos, no conflict failure). */
  private leanStart = false;
  private untangleOff = 0;
  private hvCacheBase = 0;
  private hvCache(pass: GPUComputePassEncoder) { if (this.hvCacheBase) this.run(pass, "hvCache" as never, Math.ceil(this.N / WG)); }
  private leanIteration = 0;
  encodeDecide(pass: GPUComputePassEncoder) { this.run(pass, "decide", 1); }
  /** Truncate the accumulated displacement x - x_det of every vertex: division planes (indirect), then apply. */
  encodeTruncate(pass: GPUComputePassEncoder) {
    if (this.batched) { this.runBatched(pass, "planes"); this.run(pass, "apply", Math.ceil(this.N / WG)); return; }
    const k = this.kernel("planes");
    pass.setPipeline(k.pipeline); pass.setBindGroup(0, k.bindGroup); pass.dispatchWorkgroupsIndirect(this.planesArgs, 0);
    this.run(pass, "apply", Math.ceil(this.N / WG));
  }
  /**
   * The line-search filter (newton config, OGC_FILTER_WGSL), once per Newton iteration, for the
   * iterate in positions (untouched) and the solver's direction d: the round's certificates of
   * each vertex for ogcProject, which projects the solver's trials onto them (the projected arc).
   * The planes pass counts each vertex's plane records (and reduces each plane's alpha into tv),
   * the allocation gives each vertex a contiguous segment, the records pass writes them, and the
   * filter re-takes the solid bounds a solid cuts d by about the iterate, writes each vertex's
   * fixed records (cap, solid pieces) and alpha_v = the largest alpha <= 1 with x + alpha d
   * inside every certificate into alpha[v], alpha_min into alpha[N]. Vertices bound below 1
   * count towards encodeDecide's re-detection, and each held at 0 arms it.
   */
  encodeFilter(pass: GPUComputePassEncoder) {
    if (!this.config.newton) throw new Error("OGC: encodeFilter needs the newton config");
    this.run(pass, "filterBegin", 1);
    for (const name of ["filterPlanes", "filterAlloc", "filterRecords"] as const) {
      if (name === "filterAlloc") { this.run(pass, name, Math.ceil(this.N / 256)); continue; }
      if (this.batched) { this.runBatched(pass, name); continue; }
      const k = this.kernel(name);
      pass.setPipeline(k.pipeline); pass.setBindGroup(0, k.bindGroup); pass.dispatchWorkgroupsIndirect(this.planesArgs, 0);
    }
    this.run(pass, "filter", Math.ceil(this.N / WG));
  }
  /**
   * After a Newton step x <- x + alpha d with alpha <= alpha_min: the decision, the (indirect,
   * usually empty) re-detection round and the truncation that re-anchors the iterate in a new
   * round's certificates (a no-op, to rounding, when no round ran: the iterate is certified).
   */
  /** The step's contact state (contactState), once per step after its final positions. */
  encodeContactState(pass: GPUComputePassEncoder) { this.run(pass, "contactState", Math.ceil(this.N / WG)); }
  encodeAfterNewtonStep(pass: GPUComputePassEncoder, last = false) {
    if (this.config.newton) this.encodeVerify(pass, last);
    this.encodeDecide(pass); this.encodeDetection(pass, false); this.encodeTruncate(pass);
  }
  /**
   * The end-of-step verification (newton config; Claude's ruling B on C2 RESULT 46 (1)): at a candidate done (the
   * solver's done word 2), and at the step's last iteration (`last`) when Newton is not done, one radius-r query at the
   * iterate over the round's grid (indirect: zero workgroups otherwise). The decision then writes done 1 (complete) or
   * 0 and arms a re-detection round (a pair within r with no entry); at the last iteration a missing pair is a counted
   * one-step lag (lagPairs), never done.
   */
  encodeVerify(pass: GPUComputePassEncoder, last = false) {
    this.run(pass, last ? "verifyArgsLast" : "verifyArgs", 1);
    if (this.batched) { this.runBatched(pass, "verify"); return; }
    const k = this.kernel("verify");
    pass.setPipeline(k.pipeline); pass.setBindGroup(0, k.bindGroup); pass.dispatchWorkgroupsIndirect(this.verifyArgs, 0);
  }
  /**
   * The solver verifies a candidate done through this detector (ClothSolverContact.verifies; newton config): Newton
   * writes done 2 and afterNewtonStep's decision turns it into 1 or 0.
   */
  get verifies(): boolean { return !!this.config.newton; }
  /** Count intersecting non-adjacent face pairs of the current positions (counter `intersections`). */
  encodeIntersectionCount(pass: GPUComputePassEncoder) {
    const H = this.config.bucketCount, B1 = Math.ceil(H / 1024), B2 = Math.ceil(B1 / 1024), wgT = Math.ceil(this.T / WG);
    this.run(pass, "xCount", Math.max(1, wgT));
    const scan = this.batched ? "direct:scan" : "scan";
    this.run(pass, `${scan}1`, B1); this.run(pass, `${scan}2`, B2); this.run(pass, `${scan}3`, 1);
    this.run(pass, "xInsert", Math.max(1, wgT)); this.run(pass, "xTest", Math.max(1, wgT));
  }

  /**
   * Harness and gate use only (never in a step path): count, at the current positions, the
   * intersecting non-adjacent face pairs and the faces reaching into the static solid (phi < 0 at a
   * lattice of four points per cell along the longest edge, every face), in their own submission.
   */
  async countIntersections(): Promise<{ intersections: number; solidIntersections: number; solidHit?: { face: number; body: boolean; phi: number } }> {
    const enc = this.device.createCommandEncoder();
    // Batched: this document's slot alone (its batch-mates' grids and counters are left as they are).
    const b = this.batchSlot;
    if (b) b.batch.encodeMask(enc, [b.slot]);
    const pass = enc.beginComputePass();
    this.encodeIntersectionCount(pass); pass.end();
    if (b) b.batch.encodeMask(enc, undefined);
    this.device.queue.submit([enc.finish()]);
    const c = await this.readCounters();
    const u = new Uint32Array(await this.readBuffer(this.counters, 4 * OGC_COUNTER.solidHitFace, 8)), w = u[0]!;
    const solidHit = w ? { face: (w & 0x7fffffff) - 1, body: (w & 0x80000000) !== 0, phi: new Float32Array(u.buffer)[1]! } : undefined;
    return { intersections: c.intersections, solidIntersections: c.solidIntersections, solidHit };
  }

  /**
   * The frame's round log (harness and gate use only): per detection round its longest
   * prediction and largest envelope, the candidates and DAT pairs it found and the held vertices
   * its prep counted, then its line-search filters: their count, the largest plane-record demand
   * (records the filter asked for, before the capacity) and the longest direction |d|.
   */
  async readRoundLog(): Promise<{ maxPrediction: number; maxEnvelope: number; candidates: number; datPairs: number; held: number; filters: number; planeRecords: number; maxDirection: number;
    scanned: number; collisions: number; boxRejected: number; planeRecordsTotal: number }[]> {
    const read = this.device.createBuffer({ size: 4 * OGC_COUNTER_WORDS, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.counters, 0, read, 0, 4 * OGC_COUNTER_WORDS);
    this.device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const u = new Uint32Array(read.getMappedRange().slice(0)), fl = new Float32Array(u.buffer);
    read.destroy();
    const C = OGC_COUNTER, n = Math.min(u[C.roundLogCount]!, OGC_ROUND_LOG), at = (i: number, k: number) => C.roundLog + OGC_ROUND_LOG_WORDS * i + k;
    // Candidates and pairs are found after the round's cell kernel (the next snapshot, or the frame's total, less this one);
    // its prep counted the held vertices before it (this snapshot less the last).
    const next = (i: number, k: number, total: number) => (i + 1 < n ? u[at(i + 1, k)]! : total) - u[at(i, k)]!;
    return Array.from({ length: n }, (_, i) => ({
      maxPrediction: fl[at(i, 0)]!, maxEnvelope: fl[at(i, 1)]!,
      candidates: next(i, 2, u[C.frameCandidates]!), datPairs: next(i, 3, u[C.frameDatPairs]!),
      held: u[at(i, 4)]! - (i ? u[at(i - 1, 4)]! : 0),
      filters: u[at(i, 5)]!, planeRecords: u[at(i, 6)]!, maxDirection: fl[at(i, 7)]!,
      scanned: next(i, 8, u[C.frameScanned]!), collisions: next(i, 9, u[C.frameCollisions]!), boxRejected: next(i, 10, u[C.frameBoxRejected]!),
      planeRecordsTotal: u[at(i, 11)]!,
    }));
  }

  /** Read the counters. Harness and gate use only: never in a step path. */
  async readCounters(): Promise<OgcFrameCounters> {
    const read = this.device.createBuffer({ size: 4 * OGC_COUNTER_WORDS, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.counters, 0, read, 0, 4 * OGC_COUNTER_WORDS);
    this.device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const u = new Uint32Array(read.getMappedRange().slice(0)), fl = new Float32Array(u.buffer);
    read.destroy();
    const C = OGC_COUNTER;
    return {
      status: u[C.status], steps: u[C.frameSteps], detections: u[C.frameDetections], redetections: u[C.frameRedetections],
      decides: u[C.frameDecides], truncated: u[C.frameTruncated], truncatedMax: u[C.frameTruncatedMax],
      pairEntries: u[C.framePairEntries], pairMax: u[C.framePairMax], candidates: u[C.frameCandidates],
      vfPairs: u[C.frameVfPairs], eePairs: u[C.frameEePairs], envelopeCapHits: u[C.frameEnvelopeCapHits],
      peakEnvelope: fl[C.framePeakEnvelope], roundCapHits: u[C.frameRoundCapHits], peakContacts: u[C.peakContacts],
      datPairs: u[C.frameDatPairs], framePeakPairSlots: u[C.framePeakPairSlots], peakPairSlots: u[C.peakPairSlots],
      capped: u[C.frameCapped], uncertified: u[C.frameUncertified],
      solidContacts: u[C.frameSolidContacts], solidCut: u[C.frameSolidCut],
      conflicts: u[C.frameConflicts], redos: u[C.frameRedos], held: u[C.frameHeld],
      peakGrid: u[C.peakGrid], intersections: u[C.intersections], cell: fl[C.cell],
      sfPairs: u[C.frameSfPairs], hfPairs: u[C.frameHfPairs], hfDropped: u[C.frameHfDropped], solidIntersections: u[C.solidIntersections],
      bodyContacts: u[C.frameBodyContacts], bodyCut: u[C.frameBodyCut],
      heldConflictPair: [u[C.heldConflictPair]!, u[C.heldConflictPair + 1]!, u[C.heldConflictPair + 2]!, u[C.heldConflictPair + 3]!],
      zoneVertices: u[C.frameZoneVertices]!, zonePeak: u[C.frameZonePeak]!,
      filterRebound: u[C.frameRebound]!, framePeakPlaneRecords: u[C.framePeakPlaneRecords]!, peakPlaneRecords: u[C.peakPlaneRecords]!,
      levelConflicts: [u[C.frameLevelConflicts]!, u[C.frameLevelConflicts + 1]!],
      maxPrediction: fl[C.frameMaxPrediction]!, maxDirection: fl[C.frameMaxDirection]!,
      planeRecordHeld: u[C.framePlaneRecordHeld]!, planeRecordHeldMax: u[C.framePlaneRecordHeldMax]!,
      pairDecisionHits:u[C.framePairDecisionHits]!,pairDecisionMisses:u[C.framePairDecisionMisses]!,
      pairGeometryHits:u[C.framePairGeometryHits]!,pairGeometryMisses:u[C.framePairGeometryMisses]!,pairGeometryCollisions:u[C.framePairGeometryCollisions]!,
      geometryHits:u[C.frameGeometryHits]!,geometryMisses:u[C.frameGeometryMisses]!,
      macroBuilds:u[C.frameMacroBuilds]!,macroHits:u[C.frameMacroHits]!,macroOverflows:u[C.frameMacroOverflows]!,macroEscapes:u[C.frameMacroEscapes]!,
      separationRejected: u[C.frameSeparationRejected]!, bvhNodes: u[C.frameBvhNodes]!, bvhFaceTests: u[C.frameBvhFaceTests]!, edgeStageOverflows: u[C.frameEdgeStageOverflow]!, packetNodeLoads: u[C.framePacketNodeLoads]!, witnessSkips: u[C.frameWitnessSkips]!, witnessTests: u[C.frameWitnessTests]!, heldStarts: u[C.frameHeldStarts]!, failSafeEntries: u[C.frameFailSafeEntries]!,
      scanned: u[C.frameScanned]!, collisions: u[C.frameCollisions]!, boxRejected: u[C.frameBoxRejected]!, scanMax: u[C.frameScanMax]!,
      planeRecordsTotal: u[C.framePlaneRecordsTotal]!,
      levelled: u[C.frameLevelled]!, levelFallback: u[C.frameLevelFallback]!,
      verifies: u[C.frameVerifies]!, verifyMissing: u[C.frameVerifyMissing]!, missingPairs: u[C.frameMissingPairs]!,
      lagPairs: u[C.frameLagPairs]!, lagSteps: u[C.frameLagSteps]!, uncovered: u[C.frameUncovered]!,
    };
  }

  /**
   * The last round's per-vertex state, for diagnosis (harness only, never in a
   * step path): x_det of the N vertices and S samples, each vertex's prediction w
   * and step length, its residual estimate rho, its envelope r_q and held flags,
   * and the round's broad-phase cell.
   */
  /**
   * The last round's DAT division pairs (harness reads; never a step path): ids as in the pair buffer
   * (a hole has x = OGC_NONE) and planes (n, certified gap), over its slots (pairSlots, at most pairCapacity).
   */
  async readPairs(): Promise<{ ids: Uint32Array; planes: Float32Array; slots: number }> {
    const counters = new Uint32Array(await this.readBuffer(this.counters, 0, 4 * OGC_COUNTER_WORDS));
    const slots = Math.min(counters[OGC_COUNTER.pairSlots]!, this.config.pairCapacity);
    const raw = slots ? await this.readBuffer(this.pairs, 0, 32 * slots) : new ArrayBuffer(0);
    const all = new Uint32Array(raw), ids = new Uint32Array(4 * slots), planes = new Float32Array(4 * slots);
    for (let k = 0; k < slots; k++) { ids.set(all.subarray(8 * k, 8 * k + 4), 4 * k); planes.set(new Float32Array(all.buffer, 32 * k + 16, 4), 4 * k); }
    return { ids, planes, slots };
  }
  /**
   * Every vertex's contact entries as the solver's energy reads them (harness reads after a step; never a step path):
   * header the contact buffer's vec4 0 (x = N, the first sample id; y the entries per vertex; z, w the counts' and
   * entries' vec4 offsets) and vec4 1 (params as f32 bits: r, kc, self mu, eps_v dt), counts per vertex (each
   * min(.., header.y), as ogcContactCount), entries N header.y raw vec4 words, vertex v's k-th at 4 (v header.y + k)
   * (decodeOgcContactEntry, with N, solidSamples and facetCapacity). With contactFreeze "mandatory" they are the mandatory round's.
   */
  async readContactEntries(): Promise<{ header: Uint32Array; counts: Uint32Array; entries: Uint32Array }> {
    const header = new Uint32Array(await this.readBuffer(this.contacts, 0, 32));
    const N = this.N, K = header[1]!;
    const raw = new Uint32Array(await this.readBuffer(this.contacts, 16 * header[2]!, 4 * N));
    const counts = raw.map(c => Math.min(c, K));
    const entries = new Uint32Array(await this.readBuffer(this.contacts, 16 * header[3]!, 16 * N * K));
    return { header, counts, entries };
  }
  /** Last step's cache work; readback for tests/profiling only. */
  async readCandidateCacheCounters() {
    if (!this.candidateLayout) return undefined;
    const h = new Uint32Array(await this.readBuffer(this.grid, 4 * this.candidateLayout.gridWords, 32));
    return { epoch: h[0]!, builds: h[2]!, hits: h[3]!, overflows: h[4]!, buildScans: h[5]!, resets: h[6]!, fallbacks: h[7]!, bytes: this.grid.size - 4 * this.candidateLayout.gridWords };
  }
  /** Harness-only inspection of the last staged candidate queue; never used by the live step. */
  async readEdgeStageCandidates(): Promise<{overflow:boolean; entries:Uint32Array} | undefined> {
    const b=this.bvhLayout;if(!b?.edgeStageCapacity)return undefined;
    const h=new Uint32Array(await this.readBuffer(this.counters,4*OGC_COUNTER.edgeStageCount,12));
    const overflow=h[2]!==0 || h[0]!>b.edgeStageCapacity;
    const n=Math.min(h[0]!,b.edgeStageCapacity);
    return {overflow,entries:new Uint32Array(n ? await this.readBuffer(this.grid,4*(b.gridWords+b.words.length),8*n) : new ArrayBuffer(0))};
  }
  private async readBuffer(src: GPUBuffer, offset: number, size: number): Promise<ArrayBuffer> {
    const read = this.device.createBuffer({ size: Math.ceil(size / 16) * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(src, offset, read, 0, Math.ceil(size / 4) * 4);
    this.device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const out = read.getMappedRange(0, Math.ceil(size / 4) * 4).slice(0);
    read.destroy();
    return out;
  }

  async readDiagnosis(): Promise<{ xdet: Float32Array; pred: Float32Array; rho: Float32Array; env: Float32Array; held: Uint32Array; cell: number }> {
    const N = this.N, T = this.T, E = this.E, S = this.solidSamples;
    const copies: [GPUBuffer, number, number][] = [[this.det, 0, 16 * (N + S + this.bodySampleCapacity)], [this.pred, 0, 32 * N + 16 * this.bodySampleCapacity], [this.work, 4 * (N + T + E), 4 * N], [this.work, 4 * (7 * N + T + E), 4 * N], [this.counters, 0, 4 * OGC_COUNTER_WORDS]];
    const reads = copies.map(([, , size]) => this.device.createBuffer({ size: Math.ceil(size / 16) * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }));
    const enc = this.device.createCommandEncoder();
    copies.forEach(([src, off, size], i) => enc.copyBufferToBuffer(src, off, reads[i]!, 0, Math.ceil(size / 4) * 4));
    this.device.queue.submit([enc.finish()]);
    const out = await Promise.all(reads.map(async (b, i) => { await b.mapAsync(GPUMapMode.READ); const a = b.getMappedRange(0, Math.ceil(copies[i]![2] / 4) * 4).slice(0); b.destroy(); return a; }));
    const pred = new Float32Array(out[1]!), rho = new Float32Array(N);
    for (let v = 0; v < N; v++) rho[v] = pred[4 * (N + v) + 3]!;
    return { xdet: new Float32Array(out[0]!), pred, rho, env: new Float32Array(out[2]!), held: new Uint32Array(out[3]!), cell: new Float32Array(out[4]!)[OGC_COUNTER.cell]! };
  }

  /**
   * The per-vertex state one step hands the next, which is part of the cloth's
   * published state (an undo or load restores it with the positions): each vertex's
   * reference prediction and residual rho_v (pred[N + v]: xyz the predicted end
   * position, w = rho_v, or -1 before any step), and its held flags (bit 0 held in
   * this step, which the next step reads as held in the last). Reading is off the step
   * path (the frame's owner publishes it); everything else the detector holds is
   * rebuilt by every step.
   */
  async readCarriedState(): Promise<OgcCarriedState> {
    const N = this.N, size = [16 * N, 4 * N, 4], src: [GPUBuffer, number][] = [[this.pred, 16 * N], [this.work, 4 * (7 * N + this.T + this.E)], [this.counters, 4 * OGC_COUNTER.heldStart]];
    const reads = size.map(s => this.device.createBuffer({ size: s, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }));
    const enc = this.device.createCommandEncoder();
    src.forEach(([b, off], i) => enc.copyBufferToBuffer(b, off, reads[i]!, 0, size[i]!));
    this.device.queue.submit([enc.finish()]);
    const out = await Promise.all(reads.map(async b => { await b.mapAsync(GPUMapMode.READ); const a = b.getMappedRange().slice(0); b.destroy(); return a; }));
    const heldStart = new Uint32Array(out[2]!)[0]!;
    return { reference: new Float32Array(out[0]!), held: new Uint32Array(out[1]!), ...(heldStart ? { heldStart } : {}) };
  }

  /** Restore the state readCarriedState returned (for this detector's vertex count), or, with none, the state before any step. */
  writeCarriedState(state?: OgcCarriedState) {
    const N = this.N;
    if (state && (state.reference.length !== 4 * N || state.held.length !== N))
      throw new Error(`OGC: carried state for ${state.held.length} vertices, the detector has ${N}`);
    const reference = state?.reference ?? (() => { const r = new Float32Array(4 * N); for (let v = 0; v < N; v++) r[4 * v + 3] = -1; return r; })();
    writeBufferChunked(this.device.queue, this.pred, 16 * N, reference);
    const held = state?.held ?? new Uint32Array(N);
    writeBufferChunked(this.device.queue, this.work, 4 * (7 * N + this.T + this.E), held);
    writeBufferChunked(this.device.queue, this.contactState, 0, held.map(f => (f >> 8) & 3));
    this.device.queue.writeBuffer(this.counters, 4 * OGC_COUNTER.heldStart, new Uint32Array([state?.heldStart ?? 0]));
  }

  /** Explain a status word. */
  static describeStatus(status: number): string[] {
    return (Object.entries(OGC_STATUS) as [string, number][]).filter(([, bit]) => status & bit).map(([name]) => name);
  }

  destroy() {
    // A batched detector's buffers are the batch's (ClothBatch.release frees its slot).
    if (this.batchSlot) return;
    for (const buffer of [this.params, this.topo, this.det, this.pred, this.work, this.counts, this.grid, this.contacts, this.pairs, this.counters, this.args, this.planesArgs, this.verifyArgs, this.alpha, this.contactState]) buffer.destroy();
    this.locBuffer?.destroy(); this.geoBuffer?.destroy();
  }
}
