/**
 * WGSL for OGC cloth self-contact (Chen et al. 2025, "Offset Geometric
 * Contact"): the shared geometry, the activation and friction, and the block
 * the solver's per-vertex VBD kernel includes to gather a vertex's contact
 * force, Hessian and energy. Truncation is a separate pass (ogc-detector-wgsl.ts).
 *
 * Contact entries (vec4<u32>, one list per vertex, written at detection):
 *   vertex-facet  x = contacting vertex v', y = face | feature << 28,
 *                 z = lagged normal force magnitude (f32 bits), w = 0
 *   edge-edge     x = own edge e, y = other edge | 1 << 31,
 *                 z = lagged normal force magnitude, w = pack2x16unorm(s, t)
 *   vertex-solid  x = v, y = OGC_SOLID_Y (feature 7, no face), z = lagged normal force, w = 0
 *   vertex-body   x = v, y = OGC_BODY_Y (feature 7, face 1): the moving solid, likewise
 *   sample-facet  x = N + s for surface sample s, y = face | feature << 28,
 *                 z = mu lambda (the solid's mu), w = 1; held by the face's feature vertices.
 *                 s < S is a static sample; S <= s < S + SB is the moving solid's sample s - S,
 *                 posed by the step's end pose.
 *   hull-facet    x = v, y = slot | feature << 28 (the samples' hull facet: static below the header's capacity, else
 *                 the moving solid's), z = mu lambda (the samples' mu), w = 2; held by v alone.
 * Feature: vertex k (0..2), edge (t[k], t[k+1]) (3..5), face interior (6), static solid (7).
 * Every entry is self-describing, so the gather never chases a second list.
 *
 * Contact buffer header (vec4<u32>): [0] (N, list capacity, counts base, entries base),
 * [1] (r, k_c, mu, eps_v dt) as f32, [2] (solid image word offset, 0 when none, the surface
 * samples' vec4 offset, their count S, 0); sample s is (x, y, z, mu) as f32.
 * [3] (the moving solid's image word offset, 0 when none, its body-frame samples' vec4
 * offset, their count SB, the pose table's vec4 offset), [4..7] the step's start pose and
 * [8..11] its end pose (OGC_POSE_WORDS each: centre, then the rotation's columns), which the
 * step's begin copies from the table the frame's owner uploads. [12] (the static hull facets' vec4 offset, their
 * capacity, the moving solid's facets' vec4 offset, 0); facet k is (a, b, c, 0), local sample ids.
 */
import { SOLID_CLEARANCE_CELLS, SOLID_HEADER_WORDS, SOLID_MU_SCALE, SOLID_MU_WORD } from "./solid-field";


/** Counter word indices (atomic<u32>) shared by the TS host and the WGSL. */
/** EXPERIMENT: solids as a penalty valid through penetration (no barrier, no certificate, no hold). */
/** EXPERIMENT: no cloth-cloth pairs or entries at all. */
export const OGC_NO_SELF = typeof process !== "undefined" && process.env?.CLOTH_NO_SELF === "1";
/** EXPERIMENT: the lean contact path: penalty entries only, no certificates, the projection the identity. */
const PEN_CAP = (typeof process !== "undefined" && process.env?.CLOTH_PEN_CAP ? Number(process.env.CLOTH_PEN_CAP) : 1.0e6).toExponential(3);
const PAIR_K = (typeof process !== "undefined" && process.env?.CLOTH_PAIR_K ? Number(process.env.CLOTH_PAIR_K) : 1).toExponential(3);
const PENV: Record<string, string | undefined> = typeof process !== "undefined" ? process.env ?? {} : {};
const EE_CLAMP_OFF = PENV.CLOTH_EE_CLAMP_OFF === '1';
const PAIR_SOFT = Number(PENV.CLOTH_PAIR_SOFT ?? 1).toFixed(6), PAIR_TAU = Number(PENV.CLOTH_PAIR_TAU ?? 0.5).toFixed(6), PAIR_DELTA = Number(PENV.CLOTH_PAIR_DELTA ?? 0);
const PAIR_HBAND = Number(PENV.CLOTH_PAIR_HBAND ?? 0);
const PAIR_C2 = Number(PENV.CLOTH_PAIR_C2 ?? 0);
const PEN_UNSIGNED = typeof process !== "undefined" && process.env?.CLOTH_PEN_UNSIGNED === "1";
const PAIR_DIAG = typeof process !== "undefined" && process.env?.CLOTH_PAIR_DIAG === "1";
const PAIR_MAJ = PAIR_DIAG || typeof process !== "undefined" && process.env?.CLOTH_PAIR_MAJ === "1";
/** Active entries cached per vertex for the Newton product (0: no cache). */
export const OGC_HV_CACHE = Number(typeof process !== "undefined" && process.env?.CLOTH_HV_CACHE || 0);
/** The cache kernel's body: the host has bound the contact buffer read_write as ogcContacts. */
export const OGC_HV_CACHE_WGSL = /* wgsl */`
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  let header = ogcContacts[0];
  if (v >= header.x) { return; }
  let cb = ogcContacts[12].w;
  if (cb == 0u) { return; }
  let params = bitcast<vec4<f32>>(ogcContacts[1]);
  let count = min(ogcContacts[header.z + (v >> 2u)][v & 3u], header.y);
  let base = header.w + v * header.y;
  let hb = cb + v * ${1 + 8 * OGC_HV_CACHE};
  let xv = ogcX(v);
  var n = 0u; var over = 0u;
  ${PAIR_DIAG ? `var S = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
  for (var i = 0u; i < count; i++) { S += ogcEvalEntry(v, xv, ogcContacts[base + i], params).h; }
  ogcContacts[hb + 1u] = bitcast<vec4<u32>>(vec4<f32>(S[0], 0.0)); ogcContacts[hb + 2u] = bitcast<vec4<u32>>(vec4<f32>(S[1], 0.0)); ogcContacts[hb + 3u] = bitcast<vec4<u32>>(vec4<f32>(S[2], 0.0));
  if (true) { ogcContacts[hb] = vec4<u32>(0u); return; }` : ""}
  for (var i = 0u; i < count; i++) {
    let l = ogcEntryLin(v, xv, ogcContacts[base + i], params);
    let A = l.wr * l.Mn; let B = l.wrl * l.Mf;
    let live = dot(abs(A[0]) + abs(A[1]) + abs(A[2]) + abs(B[0]) + abs(B[1]) + abs(B[2]), vec3<f32>(1.0)) != 0.0;
    if (!live) { continue; }
    if (n >= ${OGC_HV_CACHE}u) { over = 1u; break; }
    let b = hb + 1u + 8u * n;
    ogcContacts[b] = l.ids; ogcContacts[b + 1u] = bitcast<vec4<u32>>(l.wc); ogcContacts[b + 2u] = bitcast<vec4<u32>>(l.wlc);
    ogcContacts[b + 3u] = bitcast<vec4<u32>>(vec4<f32>(A[0], A[1].x)); ogcContacts[b + 4u] = bitcast<vec4<u32>>(vec4<f32>(A[1].yz, A[2].xy));
    ogcContacts[b + 5u] = bitcast<vec4<u32>>(vec4<f32>(A[2].z, B[0])); ogcContacts[b + 6u] = bitcast<vec4<u32>>(vec4<f32>(B[1], B[2].x));
    ogcContacts[b + 7u] = bitcast<vec4<u32>>(vec4<f32>(B[2].yz, 0.0, 0.0));
    n++;
  }
  ogcContacts[hb] = vec4<u32>(n, over, 0u, 0u);
}
`;
export const OGC_LEAN_LEVEL = typeof process !== "undefined" ? Number(process.env?.CLOTH_LEAN ?? 0) : 0;
/** Level 1: solids only, no rounds. Level 2: cloth pair entries from a round at the step start, and one certify-and-truncate round on the solved move at the step's end. */
export const OGC_LEAN = OGC_LEAN_LEVEL > 0;
/** Level 3: cloth pair entries from one round at the step start, as signed quadratic penalties (the side is the pair's at the step start); no certificate. */
export const OGC_PAIR_PENALTY = OGC_LEAN_LEVEL >= 3;
export const OGC_SOLID_PENALTY = OGC_LEAN || (typeof process !== "undefined" && process.env?.CLOTH_SOLID_PENALTY === "1");
const PAIR_STEP = typeof process !== "undefined" ? Number(process.env?.CLOTH_PAIR_STEP ?? 0) : 0;
const OGC_LEAN_PROJECT_WGSL = /* wgsl */`
struct OgcActive { q: vec3<f32>, held: bool, count: u32, n0: vec3<f32>, n1: vec3<f32>, n2: vec3<f32>, capOn: bool, nc: vec3<f32>, travel: bool }
fn ogcProjectTrial(v: u32, x: vec3<f32>, y: vec3<f32>, alpha: f32) -> vec3<f32> { return y; }
fn ogcProjectActive(v: u32, x: vec3<f32>, y: vec3<f32>, alpha: f32) -> OgcActive { var a: OgcActive; a.q = y; return a; }
fn ogcProject(v: u32, x: vec3<f32>, y: vec3<f32>) -> vec3<f32> { return y; }
`;
// The penalty pairs' arc: a listed pair out of range at the iterate (d >= r, so absent from Newton's model) lets its
// vertices close it to ${PAIR_STEP} r along the direction, no further: the vertex's fraction of alpha d is the least over
// its pairs (the linearised gap along the joint step). The pair is in range, and in the model, from the next iteration.
const OGC_LEAN_PROJECT_STEP_WGSL = /* wgsl */`
struct OgcActive { q: vec3<f32>, held: bool, count: u32, n0: vec3<f32>, n1: vec3<f32>, n2: vec3<f32>, capOn: bool, nc: vec3<f32>, travel: bool }
fn ogcProjectTrial(v: u32, x: vec3<f32>, y: vec3<f32>, alpha: f32) -> vec3<f32> {
  let header = ogcContacts[0];
  let r = bitcast<vec4<f32>>(ogcContacts[1]).x;
  let count = min(ogcContacts[header.z + (v >> 2u)][v & 3u], header.y);
  let base = header.w + v * header.y;
  var s = 1.0;
  for (var i = 0u; i < count; i++) {
    let ent = ogcContacts[base + i];
    if (ent.y == OGC_SOLID_Y || ent.y == OGC_BODY_Y) { continue; }
    let ee = (ent.y & OGC_EE_BIT) != 0u;
    if (!ee && ent.w != 0u) { continue; }
    var ids: vec4<u32>; var w: vec4<f32>; var X: array<vec3<f32>, 4>;
    if (ee) {
      ids = vec4<u32>(ogcEdgeVerts(ent.x), ogcEdgeVerts(ent.y & OGC_ID_MASK));
      for (var j = 0u; j < 4u; j++) { X[j] = ogcX(ids[j]); }
      let ss = ogcSegmentSegment(X[0], X[1], X[2], X[3]);
      w = vec4<f32>(1.0 - ss.x, ss.x, -(1.0 - ss.y), -ss.y);
    } else {
      ids = vec4<u32>(ent.x, ogcTri(ent.y & OGC_ID_MASK));
      for (var j = 0u; j < 4u; j++) { X[j] = ogcX(ids[j]); }
      w = vec4<f32>(1.0, -ogcClosestTriangle(X[0], X[1], X[2], X[3]).bary);
    }
    var gap = vec3<f32>(0.0);
    for (var j = 0u; j < 4u; j++) { gap += w[j] * X[j]; }
    let d0 = length(gap);
    if (d0 < r) { continue; }
    let n = gap / d0;
    var gd = 0.0;
    for (var j = 0u; j < 4u; j++) { gd += w[j] * dot(n, ogcStepDir(ids[j])); }
    gd *= alpha;
    let room = d0 - ${PAIR_STEP.toFixed(4)} * r;
    if (-gd > room) { s = min(s, room / -gd); }
  }
  return x + s * (y - x);
}
fn ogcProjectActive(v: u32, x: vec3<f32>, y: vec3<f32>, alpha: f32) -> OgcActive { var a: OgcActive; a.q = ogcProjectTrial(v, x, y, alpha); return a; }
fn ogcProject(v: u32, x: vec3<f32>, y: vec3<f32>) -> vec3<f32> { return y; }
`;

export const OGC_COUNTER = {
  exceed: 0, rounds: 1, status: 2, peakContacts: 3, peakGrid: 4, maxEnvelope: 5, cell: 6, invCell: 7,
  frameDetections: 8, frameSteps: 9, frameDecides: 10, frameTruncated: 11, frameTruncatedMax: 12,
  frameRedetections: 13, framePairEntries: 14, frameCandidates: 15, intersections: 16,
  frameEnvelopeCapHits: 17, framePeakEnvelope: 18, framePairMax: 19, frameRoundCapHits: 20,
  frameVfPairs: 21, frameEePairs: 22,
  /** DAT division pairs: slots reserved this round, their persistent peak, and per-frame stats. */
  pairSlots: 23, peakPairSlots: 24, frameDatPairs: 25, frameCapped: 26, frameUncertified: 27, framePeakPairSlots: 28,
  /** Vertices with a static-solid entry over the frame's rounds, and the truncations the solid bound made. */
  frameSolidContacts: 29, frameSolidCut: 30,
  /**
   * Predicted-motion DAT: the round's conflicting pairs (consumed by the redo
   * decision), the flag that holds every prediction for a redone round, and per
   * frame the conflicts, the redone rounds and the held vertices of mandatory rounds.
   */
  conflicts: 31, forceHeld: 32, frameConflicts: 33, frameRedos: 34, frameHeld: 35,
  /** The round's (r_q / rqMax)^3 summed in units of 1 / 1024 (the cell kernel's cubic mean; consumed by it). */
  envelopeSum: 36,
  /** Sample-face contacts of the frame's rounds (static surface samples against cloth faces). */
  frameSfPairs: 37,
  /** Cloth faces that reach inside the static solid (the intersection count's solid half). */
  solidIntersections: 38,
  /** The round's largest envelope (f32 bits, set by the cell kernel): every face's grid box is grown by it. */
  roundEnvelope: 39,
  /** Vertices with a moving-solid entry over the frame's rounds, and the truncations its bound made. */
  frameBodyContacts: 40, frameBodyCut: 41,
  /** A pair (words 42..45, ids as in the pair buffer: EE bit on an edge-edge pair) that conflicted in the held round. */
  heldConflictPair: 42,
  /**
   * Impact zones with the moving solid over the frame: cloth vertices a conflict carried with
   * it (each once per step), and the largest such zone of one step (all its zones together).
   */
  frameZoneVertices: 46, frameZonePeak: 47,
  /** The current step's zone vertices (each redo decision folds it into frameZonePeak; the step's begin clears it). */
  stepZone: 48,
  redoProgress: 49,
  /** The line-search filter: vertices it held at alpha_v = 0 (consumed by the decision, which then re-detects). */
  filterStalled: 50,
  /** The round's longest vertex prediction |w| (f32 bits; consumed by the cell kernel, which sizes the cell by it). */
  maxPrediction: 51,
  /** The line-search filter over the frame's Newton iterations: vertices whose solid bounds it re-took about the iterate. */
  frameRebound: 52,
  /**
   * The filter's plane records (ogcProject): this filter's total (its allocation counter), their
   * persistent peak against the authored planeRecordCapacity, and the frame's peak.
   */
  planeRecords: 53, peakPlaneRecords: 54, framePeakPlaneRecords: 55,
  /** Over the frame (f32 bits): the rounds' longest prediction |w|, and the longest direction |d| a line-search filter took. */
  frameMaxPrediction: 56, frameMaxDirection: 57,
  /** Over the frame: vertices the line-search filters held because their plane records overflowed the
   * authored planeRecordCapacity, summed over the filters, and the most in any one filter (the
   * filter's running count, restarted by each filter, is planeRecordHeld). */
  framePlaneRecordHeld: 59, framePlaneRecordHeldMax: 60, planeRecordHeld: 61,
  /**
   * Broad-phase attribution over the frame's rounds: grid entries the queries scanned in their
   * cells' hash buckets, those rejected for another cell's key (hash collisions), those whose box
   * missed the query's (or whose overlap another cell owns), and the longest scan of one query;
   * then the plane records every line-search filter asked for, summed (each is read by the
   * vertex's projection at every trial of the ladder).
   */
  frameScanned: 62, frameCollisions: 63, frameBoxRejected: 64, frameScanMax: 65, framePlaneRecordsTotal: 66,
  /**
   * Levelled re-detection (Newton with the solver's control bound): the frame's levelled rounds,
   * and those a conflict sent back to the unlevelled round (w = 0), which never conflicts.
   */
  frameLevelled: 67, frameLevelFallback: 68,
  /** The end-of-step verification (OGC_VERIFY_WGSL): the pairs within r its query found with no entry (and the vertices
   * outside the round's grid boxes), consumed by the decision. */
  verifyMissing: 69,
  /**
   * The intersection count's first face found inside a solid (report only): its id + 1, bit 31 set
   * when it is the moving solid's (0: none), and the field value at the lattice point that found it (f32 bits).
   */
  solidHitFace: 70, solidHitPhi: 71,
  /**
   * The frame's round log (harness diagnosis): rounds logged so far, then OGC_ROUND_LOG entries of
   * OGC_ROUND_LOG_WORDS from roundLog: at the round's cell kernel its longest prediction |w| and
   * largest envelope (f32 bits) and the frame's candidates, DAT pairs and held vertices so far;
   * then over the round's line-search filters their count, the largest plane-record demand and
   * the longest direction |d| (f32 bits). Rounds past OGC_ROUND_LOG go unlogged.
   */
  roundLogCount: 58,
  /**
   * Hull-facet contacts of the frame's rounds (cloth vertices within r of a sample-hull facet, static or moving), and
   * the static representations the bound pass dropped for a nearer one (a vertex keeps one per solid: its field entry
   * or its nearest facet entry, OGC_BOUND_WGSL).
   */
  frameHfPairs: 72, frameHfDropped: 73,
  /**
   * Levelled rounds' conflicts by cause (each sends its round back unlevelled): no plane at X (or
   * none past the pair's strays), and the predictions closing a pair below sepEps (two words). Each
   * word's high 16 bits count those with a solid's sample or hull primitive in the pair.
   */
  frameLevelConflicts: 74,
  /**
   * The end-of-step verification over the frame (OGC_VERIFY_WGSL): queries run (at a candidate done, and at a step's
   * last iteration when Newton is not done), those that found a pair within r with no entry at a candidate done (each
   * armed a re-detection), the missing pairs they found, the missing pairs accepted as a one-step lag (at the last
   * iteration, or with the contact set frozen) and the steps with any, and the vertices found outside their round's grid
   * boxes (counted as missing: the hash does not cover them). verifyMode is the decision's mode word of the query in flight
   * (0 none, 1 a candidate done, 2 the last iteration not done, 3 a candidate done at the last iteration).
   */
  frameVerifies: 76, frameVerifyMissing: 77, frameMissingPairs: 78, frameLagPairs: 79, frameLagSteps: 80, frameUncovered: 81,
  verifyMode: 82,
  frameSeparationRejected: 83,
  roundLog: 84,
  frameBvhNodes: 852, frameBvhFaceTests: 853,
  edgeStageCount: 854, frameEdgeStageOverflow: 855, edgeStageOverflow: 856, framePacketNodeLoads: 857,
  witnessCount: 858, witnessHit: 859, witnessPool: 860,
  frameWitnessSkips: 1116, frameWitnessTests: 1117,
  witnessClothCapture: 1118, witnessSolidCapture: 1119,
  framePairDecisionHits:1131, framePairDecisionMisses:1132,
  /**
   * Fail-safe memory: the steps left whose mandatory round starts as the fail-safe (heldStart, set when a mandatory
   * round's least-shift redos end in it), and whether this step's did (heldNow, at the step's begin).
   */
  heldStart:1133, heldNow:1134,
  /** The frame's steps whose mandatory round started as the fail-safe (fail-safe memory), and whose least shift ended there. */
  frameHeldStarts:1135, frameFailSafeEntries:1136, leanRelist:1137,
  framePairGeometryHits:1128, framePairGeometryMisses:1129, framePairGeometryCollisions:1130,
  macroGeometryInvalid:1125, frameGeometryHits:1126, frameGeometryMisses:1127,
  macroInvalid:1120,frameMacroBuilds:1121,frameMacroHits:1122,frameMacroOverflows:1123,frameMacroEscapes:1124,
} as const;
export const OGC_ROUND_LOG = 64;
export const OGC_ROUND_LOG_WORDS = 12;
export const OGC_COUNTER_WORDS = OGC_COUNTER.leanRelist + 1;
export const OGC_FRAME_COUNTERS: readonly number[] = [8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 25, 26, 27, 28, 29, 30, 33, 34, 35, 37, 40, 41, 46, 47, 52, 55, 56, 57, 58, 59, 60, 62, 63, 64, 65, 66, 67, 68, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 83, 852, 853, 855, 857, 1116, 1117,1121,1122,1123,1124,1126,1127,1128,1129,1130,1131,1132,1135,1136];
/** vec4 words of a vertex's fixed certificate record for ogcProject: the cap, (origin, q, D) per solid, then (w, 0). */
export const OGC_PROJECT_RECORD = 8;
/**
 * The level header (two vec4s after the projection sub-header): u = 1 - L (f32), flags, the Newton
 * iteration it last read, alpha_c (f32), then the last round's u when this one was armed (f32).
 */
export const OGC_LEVEL = { u: 0, flags: 1, iteration: 2, alpha: 3, lastU: 4 } as const;
export const OGC_LEVEL_VEC4S = 2;
/** Level flags: the round is levelled; the filter froze the level this iteration (a vertex that cannot follow it). */
export const OGC_LEVEL_FLAG = { levelled: 1, frozen: 2 } as const;

/** Status bits: every one is an explicit failure of the step it was raised in. */
export const OGC_STATUS = {
  /** A vertex's contact list overflowed its authored capacity. */
  contactOverflow: 1,
  /** The broad-phase grid overflowed its authored entry capacity. */
  gridOverflow: 2,
  /** Re-detection was needed after the step's authored round cap. */
  roundCap: 4,
  /** A vertex's velocity envelope reached the authored maximum query radius. */
  envelopeCap: 8,
  /** A non-finite position reached detection. */
  nonFinite: 16,
  /** The DAT division-pair list overflowed its authored capacity. */
  pairOverflow: 32,
  /** A pair within the envelope had no strictly separating plane; its four vertices were held. */
  uncertifiedPair: 64,
  /** A vertex was at or inside the static solid's surface at detection; it was held. */
  solidPenetration: 128,
  /** A vertex left the box the solid field covers, where the solid is not seen. */
  solidBounds: 256,
  /**
   * A vertex's prediction cannot keep both the moving solid's bound and the static
   * solid's: the static cut takes it back into the moving solid's (cloth pressed
   * between them, nearer than about 2 r).
   */
  bodySqueeze: 512,
  /** The round redone held still had crossing predictions: cloth the moving solid pushes together. */
  heldConflict: 1024,
  /** A step ran past the poses the frame's owner uploaded for the moving solid. */
  bodyPose: 2048,
  /** Two primitives of a contact pair coincided at detection (distance 0): no contact normal exists. */
  coincident: 4096,
  /**
   * Reported, not a failure: the least-shift redos of a step's mandatory round left a conflict,
   * so the fail-safe ran: the round redone with every prediction held (Planar-DAT) and, with a
   * moving solid, the conflicts' cloth carried rigidly with it (Bridson, Fedkiw, Anderson 2002,
   * sec. 7.4). Never the normal path: a scene that reports it is a finding.
   */
  failSafe: 8192,
  /** The filter's plane records (ogcProject) overflowed the authored planeRecordCapacity: the vertices past it were held. */
  planeRecordOverflow: 16384,
} as const;

/** Truncation schemes: Planar-DAT (Chen, Hsu, Ayman, Macklin 2026) and the isotropic OGC bound. */
export const OGC_TRUNCATION = { planar: 0, isotropic: 1 } as const;
export type OgcTruncationMode = keyof typeof OGC_TRUNCATION;

export const OGC_COUNTERS_WGSL = /* wgsl */`
const OGC_EXCEED = ${OGC_COUNTER.exceed}u;
const OGC_ROUNDS = ${OGC_COUNTER.rounds}u;
const OGC_STATUS_WORD = ${OGC_COUNTER.status}u;
const OGC_PEAK_CONTACTS = ${OGC_COUNTER.peakContacts}u;
const OGC_PEAK_GRID = ${OGC_COUNTER.peakGrid}u;
const OGC_MAX_ENVELOPE = ${OGC_COUNTER.maxEnvelope}u;
const OGC_MAX_PREDICTION = ${OGC_COUNTER.maxPrediction}u;
const OGC_CELL = ${OGC_COUNTER.cell}u;
const OGC_INV_CELL = ${OGC_COUNTER.invCell}u;
const OGC_F_DETECTIONS = ${OGC_COUNTER.frameDetections}u;
const OGC_F_STEPS = ${OGC_COUNTER.frameSteps}u;
const OGC_F_DECIDES = ${OGC_COUNTER.frameDecides}u;
const OGC_F_TRUNCATED = ${OGC_COUNTER.frameTruncated}u;
const OGC_F_TRUNCATED_MAX = ${OGC_COUNTER.frameTruncatedMax}u;
const OGC_F_REDETECTIONS = ${OGC_COUNTER.frameRedetections}u;
const OGC_F_PAIR_ENTRIES = ${OGC_COUNTER.framePairEntries}u;
const OGC_F_CANDIDATES = ${OGC_COUNTER.frameCandidates}u;
const OGC_INTERSECTIONS = ${OGC_COUNTER.intersections}u;
const OGC_F_ENVELOPE_CAP = ${OGC_COUNTER.frameEnvelopeCapHits}u;
const OGC_F_PEAK_ENVELOPE = ${OGC_COUNTER.framePeakEnvelope}u;
const OGC_F_MAX_PREDICTION = ${OGC_COUNTER.frameMaxPrediction}u;
const OGC_F_MAX_DIRECTION = ${OGC_COUNTER.frameMaxDirection}u;
const OGC_F_PLANE_RECORD_HELD = ${OGC_COUNTER.framePlaneRecordHeld}u;
const OGC_F_PLANE_RECORD_HELD_MAX = ${OGC_COUNTER.framePlaneRecordHeldMax}u;
const OGC_PLANE_RECORD_HELD = ${OGC_COUNTER.planeRecordHeld}u;
const OGC_F_SCANNED = ${OGC_COUNTER.frameScanned}u;
const OGC_F_COLLISIONS = ${OGC_COUNTER.frameCollisions}u;
const OGC_F_BOX_REJECTED = ${OGC_COUNTER.frameBoxRejected}u;
const OGC_F_SCAN_MAX = ${OGC_COUNTER.frameScanMax}u;
const OGC_F_PLANE_RECORDS_TOTAL = ${OGC_COUNTER.framePlaneRecordsTotal}u;
const OGC_F_LEVELLED = ${OGC_COUNTER.frameLevelled}u;
const OGC_F_LEVEL_FALLBACK = ${OGC_COUNTER.frameLevelFallback}u;
const OGC_F_LEVEL_CONFLICTS = ${OGC_COUNTER.frameLevelConflicts}u;
const OGC_VERIFY_MISSING = ${OGC_COUNTER.verifyMissing}u;
const OGC_VERIFY_MODE = ${OGC_COUNTER.verifyMode}u;
const OGC_F_VERIFIES = ${OGC_COUNTER.frameVerifies}u;
const OGC_F_VERIFY_MISSING = ${OGC_COUNTER.frameVerifyMissing}u;
const OGC_F_MISSING_PAIRS = ${OGC_COUNTER.frameMissingPairs}u;
const OGC_F_LAG_PAIRS = ${OGC_COUNTER.frameLagPairs}u;
const OGC_F_LAG_STEPS = ${OGC_COUNTER.frameLagSteps}u;
const OGC_F_UNCOVERED = ${OGC_COUNTER.frameUncovered}u;
const OGC_LEVELLED = ${OGC_LEVEL_FLAG.levelled}u;
const OGC_FROZEN = ${OGC_LEVEL_FLAG.frozen}u;
const OGC_ROUND_LOG_COUNT = ${OGC_COUNTER.roundLogCount}u;
const OGC_ROUND_LOG_BASE = ${OGC_COUNTER.roundLog}u;
const OGC_ROUND_LOG_N = ${OGC_ROUND_LOG}u;
const OGC_ROUND_LOG_W = ${OGC_ROUND_LOG_WORDS}u;
const OGC_F_PAIR_MAX = ${OGC_COUNTER.framePairMax}u;
const OGC_F_ROUND_CAP = ${OGC_COUNTER.frameRoundCapHits}u;
const OGC_F_VF_PAIRS = ${OGC_COUNTER.frameVfPairs}u;
const OGC_F_EE_PAIRS = ${OGC_COUNTER.frameEePairs}u;
const OGC_PAIR_SLOTS = ${OGC_COUNTER.pairSlots}u;
const OGC_PEAK_PAIR_SLOTS = ${OGC_COUNTER.peakPairSlots}u;
const OGC_F_DAT_PAIRS = ${OGC_COUNTER.frameDatPairs}u;
const OGC_F_CAPPED = ${OGC_COUNTER.frameCapped}u;
const OGC_F_UNCERTIFIED = ${OGC_COUNTER.frameUncertified}u;
const OGC_F_PEAK_PAIR_SLOTS = ${OGC_COUNTER.framePeakPairSlots}u;
const OGC_F_SOLID_CONTACTS = ${OGC_COUNTER.frameSolidContacts}u;
const OGC_F_SOLID_CUT = ${OGC_COUNTER.frameSolidCut}u;
const OGC_CONFLICTS = ${OGC_COUNTER.conflicts}u;
const OGC_FORCE_HELD = ${OGC_COUNTER.forceHeld}u;
const OGC_HELD_START = ${OGC_COUNTER.heldStart}u;
const OGC_HELD_NOW = ${OGC_COUNTER.heldNow}u;
const OGC_F_HELD_STARTS = ${OGC_COUNTER.frameHeldStarts}u;
const OGC_F_FAILSAFE_ENTRIES = ${OGC_COUNTER.frameFailSafeEntries}u;
const OGC_LEAN_RELIST = ${OGC_COUNTER.leanRelist}u;
const OGC_F_CONFLICTS = ${OGC_COUNTER.frameConflicts}u;
const OGC_F_REDOS = ${OGC_COUNTER.frameRedos}u;
const OGC_F_HELD = ${OGC_COUNTER.frameHeld}u;
const OGC_ENVELOPE_SUM = ${OGC_COUNTER.envelopeSum}u;
const OGC_F_SF_PAIRS = ${OGC_COUNTER.frameSfPairs}u;
const OGC_F_HF_PAIRS = ${OGC_COUNTER.frameHfPairs}u;
const OGC_WITNESS_CLOTH_CAPTURE = ${OGC_COUNTER.witnessClothCapture}u;
const OGC_WITNESS_SOLID_CAPTURE = ${OGC_COUNTER.witnessSolidCapture}u;
const OGC_WITNESS_COUNT = ${OGC_COUNTER.witnessCount}u;
const OGC_WITNESS_HIT = ${OGC_COUNTER.witnessHit}u;
const OGC_WITNESS_POOL = ${OGC_COUNTER.witnessPool}u;
const OGC_F_WITNESS_SKIPS = ${OGC_COUNTER.frameWitnessSkips}u;
const OGC_F_WITNESS_TESTS = ${OGC_COUNTER.frameWitnessTests}u;
const OGC_F_PACKET_NODE_LOADS = ${OGC_COUNTER.framePacketNodeLoads}u;
const OGC_EDGE_STAGE_OVERFLOW = ${OGC_COUNTER.edgeStageOverflow}u;
const OGC_EDGE_STAGE_COUNT = ${OGC_COUNTER.edgeStageCount}u;
const OGC_F_EDGE_STAGE_OVERFLOW = ${OGC_COUNTER.frameEdgeStageOverflow}u;
const OGC_F_BVH_NODES = ${OGC_COUNTER.frameBvhNodes}u;
const OGC_F_BVH_FACE_TESTS = ${OGC_COUNTER.frameBvhFaceTests}u;
const OGC_F_SEPARATION_REJECTED = ${OGC_COUNTER.frameSeparationRejected}u;
const OGC_F_HF_DROPPED = ${OGC_COUNTER.frameHfDropped}u;
const OGC_SOLID_INTERSECTIONS = ${OGC_COUNTER.solidIntersections}u;
const OGC_SOLID_HIT_FACE = ${OGC_COUNTER.solidHitFace}u;
const OGC_SOLID_HIT_PHI = ${OGC_COUNTER.solidHitPhi}u;
const OGC_ROUND_ENVELOPE = ${OGC_COUNTER.roundEnvelope}u;
const OGC_ST_SOLID_PENETRATION = ${OGC_STATUS.solidPenetration}u;
const OGC_ST_SOLID_BOUNDS = ${OGC_STATUS.solidBounds}u;
const OGC_ST_PAIR_OVERFLOW = ${OGC_STATUS.pairOverflow}u;
const OGC_ST_UNCERTIFIED = ${OGC_STATUS.uncertifiedPair}u;
const OGC_PLANAR = ${OGC_TRUNCATION.planar}u;
const OGC_ST_CONTACT_OVERFLOW = ${OGC_STATUS.contactOverflow}u;
const OGC_ST_GRID_OVERFLOW = ${OGC_STATUS.gridOverflow}u;
const OGC_ST_ROUND_CAP = ${OGC_STATUS.roundCap}u;
const OGC_ST_ENVELOPE_CAP = ${OGC_STATUS.envelopeCap}u;
const OGC_ST_NONFINITE = ${OGC_STATUS.nonFinite}u;
const OGC_ST_BODY_SQUEEZE = ${OGC_STATUS.bodySqueeze}u;
const OGC_ST_HELD_CONFLICT = ${OGC_STATUS.heldConflict}u;
const OGC_ST_BODY_POSE = ${OGC_STATUS.bodyPose}u;
const OGC_ST_COINCIDENT = ${OGC_STATUS.coincident}u;
const OGC_ST_FAIL_SAFE = ${OGC_STATUS.failSafe}u;
const OGC_F_BODY_CONTACTS = ${OGC_COUNTER.frameBodyContacts}u;
const OGC_F_BODY_CUT = ${OGC_COUNTER.frameBodyCut}u;
const OGC_HELD_PAIR = ${OGC_COUNTER.heldConflictPair}u;
const OGC_F_ZONE_VERTICES = ${OGC_COUNTER.frameZoneVertices}u;
const OGC_F_ZONE_PEAK = ${OGC_COUNTER.frameZonePeak}u;
const OGC_STEP_ZONE = ${OGC_COUNTER.stepZone}u;
const OGC_REDO_PROGRESS = ${OGC_COUNTER.redoProgress}u;
const OGC_FILTER_STALLED = ${OGC_COUNTER.filterStalled}u;
const OGC_F_REBOUND = ${OGC_COUNTER.frameRebound}u;
const OGC_PLANE_RECORDS = ${OGC_COUNTER.planeRecords}u;
const OGC_PEAK_PLANE_RECORDS = ${OGC_COUNTER.peakPlaneRecords}u;
const OGC_F_PEAK_PLANE_RECORDS = ${OGC_COUNTER.framePeakPlaneRecords}u;
const OGC_ST_PLANE_RECORD_OVERFLOW = ${OGC_STATUS.planeRecordOverflow}u;
`;

/** Geometry, activation and friction shared by detection, the vertex block and the tests. */
export const OGC_COMMON_WGSL = /* wgsl */`
const OGC_FACE = 6u;
const OGC_NONE = 0xffffffffu;
const OGC_EE_BIT = 0x80000000u;
const OGC_ID_MASK = 0x0fffffffu;

struct OgcTriClosest { bary: vec3<f32>, feature: u32 }

// Ericson's closest point on triangle abc to p, with its Voronoi feature.
fn ogcClosestTriangle(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> OgcTriClosest {
  let ab = b - a; let ac = c - a; let ap = p - a;
  let d1 = dot(ab, ap); let d2 = dot(ac, ap);
  if (d1 <= 0.0 && d2 <= 0.0) { return OgcTriClosest(vec3<f32>(1.0, 0.0, 0.0), 0u); }
  let bp = p - b; let d3 = dot(ab, bp); let d4 = dot(ac, bp);
  if (d3 >= 0.0 && d4 <= d3) { return OgcTriClosest(vec3<f32>(0.0, 1.0, 0.0), 1u); }
  let vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) { let v = d1 / (d1 - d3); return OgcTriClosest(vec3<f32>(1.0 - v, v, 0.0), 3u); }
  let cp = p - c; let d5 = dot(ab, cp); let d6 = dot(ac, cp);
  if (d6 >= 0.0 && d5 <= d6) { return OgcTriClosest(vec3<f32>(0.0, 0.0, 1.0), 2u); }
  let vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) { let w = d2 / (d2 - d6); return OgcTriClosest(vec3<f32>(1.0 - w, 0.0, w), 5u); }
  let va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0) {
    let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)); return OgcTriClosest(vec3<f32>(0.0, 1.0 - w, w), 4u);
  }
  let denom = 1.0 / (va + vb + vc);
  let v = vb * denom; let w = vc * denom;
  return OgcTriClosest(vec3<f32>(1.0 - v - w, v, w), OGC_FACE);
}

// Ericson's closest points between segments p0p1 and q0q1: (s, t, distance).
fn ogcSegmentSegment(p0: vec3<f32>, p1: vec3<f32>, q0: vec3<f32>, q1: vec3<f32>) -> vec3<f32> {
  let d1 = p1 - p0; let d2 = q1 - q0; let r = p0 - q0;
  let a = dot(d1, d1); let e = dot(d2, d2); let f = dot(d2, r);
  let c = dot(d1, r); let b = dot(d1, d2); let denom = a * e - b * b;
  var s = 0.0;
  if (denom > 0.0) { s = clamp((b * f - c * e) / denom, 0.0, 1.0); }
  var t = (b * s + f) / e;
  if (t < 0.0) { t = 0.0; s = clamp(-c / a, 0.0, 1.0); }
  else if (t > 1.0) { t = 1.0; s = clamp((b - c) / a, 0.0, 1.0); }
  return vec3<f32>(s, t, length(p0 + d1 * s - (q0 + d2 * t)));
}

// A solid's affine certificate on the motion u from its origin: f(u) = D.|u| - q.u <= 1 within
// the ball |u| <= R (q.w), with f convex, subadditive and positively homogeneous. The largest
// k <= 1 it keeps for base + k delta: room 1 - f(base) over f(delta), and the ball; none from a
// base outside the ball (the room is 0 from a base past f = 1). q = D = 0 is the plain ball.
fn ogcPieceScale(q: vec4<f32>, D: vec3<f32>, base: vec3<f32>, delta: vec3<f32>) -> f32 {
  // The prediction scale leaves a base on a ball's sphere to f32 rounding.
  if (dot(base, base) > q.w * q.w * (1.0 + 1.0e-5)) { return 0.0; }
  let room = max(1.0 - (dot(D, abs(base)) - dot(q.xyz, base)), 0.0);
  let den = dot(D, abs(delta)) - dot(q.xyz, delta);
  return min(select(1.0, room / den, den > room), ogcBallExit(base, delta, q.w));
}
// The largest scale k <= 1 of delta that one of a solid bound's certificates keeps for the motion
// base + k delta (OgcTerms: q, (D, rl)): the affine one (ogcPieceScale), or the Lipschitz ball
// |base + k delta| <= rl when it holds the base. No bound (q.w = 0) keeps all; an inside marker
// (q.w >= 1e38) allows no motion.
fn ogcCutScale(q: vec4<f32>, D4: vec4<f32>, base: vec3<f32>, delta: vec3<f32>) -> f32 {
  if (q.w >= 1.0e38) { return select(1.0, 0.0, any(delta != vec3<f32>(0.0))); }
  if (q.w == 0.0) { return 1.0; }
  var k = ogcPieceScale(q, D4.xyz, base, delta);
  if (k < 1.0 && dot(base, base) <= D4.w * D4.w * (1.0 + 1.0e-5)) { k = max(k, ogcBallExit(base, delta, D4.w)); }
  return k;
}
// The largest t <= 1 with |base + t delta| <= R, for a base within R.
fn ogcBallExit(base: vec3<f32>, delta: vec3<f32>, R: f32) -> f32 {
  let e = base + delta;
  let r2 = R * R;
  if (dot(e, e) <= r2) { return 1.0; }
  let dd = dot(delta, delta);
  let bd = dot(base, delta);
  return clamp((sqrt(max(bd * bd + dd * (r2 - dot(base, base)), 0.0)) - bd) / dd, 0.0, 1.0);
}

// EXPERIMENT (CLOTH_SOLID_PENALTY): a solid's activation, quadratic through penetration.
// The pair penalty: quadratic to depth PEN_CAP * r past contact, linear beyond (bounded force).
const OGC_PAIR_K: f32 = ${PAIR_K};
fn ogcPairAct(d: f32, r: f32, k: f32) -> vec3<f32> {
  ${PAIR_HBAND > 1 ? `// Anticipation: a listed pair within ${PAIR_HBAND} r, out of range, carries normal stiffness in Newton's model alone (no energy,
  // no force), ramping to 0 at the band's end: the model of a step that would bring it into range. The fixed point is unchanged.
  if (d >= r) { return vec3<f32>(0.0, 0.0, k * max(0.0, 1.0 - (d - r) / (${(PAIR_HBAND - 1).toFixed(4)} * r))); }` : ''}
  if (d >= r) { return vec3<f32>(0.0); }
  ${PAIR_C2 > 0 ? `// C2 onset: the stiffness ramps from 0 at r to kk over the band w, constant beyond (the force at d = 0 is k r, as the quadratic's).
  { let w = ${PAIR_C2.toFixed(6)} * r; let kk = k * r / (r - 0.5 * w); let p = r - d;
    if (p <= w) { return vec3<f32>(kk * p * p * p / (6.0 * w), -kk * p * p / (2.0 * w), kk * p / w); }
    let q = p - w;
    return vec3<f32>(kk * (w * w / 6.0 + 0.5 * w * q + 0.5 * q * q), -kk * (0.5 * w + q), kk); }` : ''}
  ${PAIR_DELTA > 0 ? `// Soft outer band, log stiffening from tau down to delta, then the quadratic that continues it through contact
  // and past it (the signed gap): C1, convex, finite everywhere.
  let ks = k * ${PAIR_SOFT}; let tau = ${PAIR_TAU} * r; let dl = ${PAIR_DELTA} * r;
  if (d >= tau) { return vec3<f32>(0.5 * ks * (r - d) * (r - d), -ks * (r - d), ks); }
  let k2 = ks * tau * (r - tau);
  let b = 0.5 * ks * (r - tau) * (r - tau) + k2 * log(tau);
  if (d >= dl) { return vec3<f32>(-k2 * log(d) + b, -k2 / d, k2 / (d * d)); }
  let f = k2 / dl; let h = k2 / (dl * dl); let q = dl - d;
  return vec3<f32>(-k2 * log(dl) + b + f * q + 0.5 * h * q * q, -f - h * q, h);` : `let m = (1.0 + ${PEN_CAP}) * r; let p = r - d;
  if (p <= m) { return vec3<f32>(0.5 * k * p * p, -k * p, k); }
  return vec3<f32>(0.5 * k * m * m + k * m * (p - m), -k * m, k);`}
}
fn ogcSolidAct(d: f32, r: f32, k: f32) -> vec3<f32> {
  ${OGC_SOLID_PENALTY ? "if (d >= r) { return vec3<f32>(0.0); } return vec3<f32>(0.5 * k * (r - d) * (r - d), -k * (r - d), k);" : "return ogcActivation(d, r, k);"}
}
// OGC's two-stage activation (eqs. 18-20) with tau = r/2: (g, g', g'').
fn ogcActivation(d: f32, r: f32, k: f32) -> vec3<f32> {
  if (d >= r) { return vec3<f32>(0.0); }
  let tau = 0.5 * r;
  if (d >= tau) { return vec3<f32>(0.5 * k * (r - d) * (r - d), -k * (r - d), k); }
  let k2 = k * tau * (r - tau);
  let b = 0.5 * k * (r - tau) * (r - tau) + k2 * log(tau);
  return vec3<f32>(-k2 * log(d) + b, -k2 / d, k2 / (d * d));
}

// IPC friction: f0 (energy) and f1(y)/y, with the transition width eps = eps_v * dt.
fn ogcFrictionF0(y: f32, eps: f32) -> f32 {
  if (y >= eps) { return y; }
  return -y * y * y / (3.0 * eps * eps) + y * y / eps + eps / 3.0;
}
fn ogcFrictionF1OverY(y: f32, eps: f32) -> f32 {
  if (y >= eps) { return 1.0 / y; }
  return 2.0 / eps - y / (eps * eps);
}
`;

/** Words of one pose in the contact buffer: the centre (xyz, 0), then the rotation's three columns. */
export const OGC_POSE_WORDS = 16;
/** Contact-buffer word of the step's start pose; its end pose follows. */
export const OGC_POSE_WORD = 16;

/**
 * Solid fields (solid-field.ts) as the GPU reads them: the static one, and the
 * moving one in its own body frame. The host defines
 *   fn ogcSolidBase() -> u32          word offset of the static image (0: no solid)
 *   fn ogcSolidWord(i: u32) -> u32    word i of the contact buffer holding them
 * The moving solid's image offset is header word 12 (0: none); the step's start
 * and end poses sit at OGC_POSE_WORD.
 */
export const OGC_SOLID_WGSL = /* wgsl */`
const OGC_SOLID_FEATURE = 7u;
const OGC_SOLID_Y = 0x70000000u;
const OGC_BODY_Y = 0x70000001u;
const OGC_SOLID_HEADER_WORDS = ${SOLID_HEADER_WORDS}u;
const OGC_POSE_WORD = ${OGC_POSE_WORD}u;
const OGC_POSE_WORDS = ${OGC_POSE_WORDS}u;
struct OgcSolidHeader { base: u32, mask: u32, cell: f32, band: f32, lmax: f32, origin: vec3<f32>, dims: vec3<u32> }
fn ogcSolidHeaderAt(b: u32) -> OgcSolidHeader {
  let w = vec4<u32>(ogcSolidWord(b), ogcSolidWord(b + 2u), ogcSolidWord(b + 3u), ogcSolidWord(b + 7u));
  return OgcSolidHeader(b, w.x, bitcast<f32>(w.y), bitcast<f32>(w.z), bitcast<f32>(w.w),
    bitcast<vec3<f32>>(vec3<u32>(ogcSolidWord(b + 4u), ogcSolidWord(b + 5u), ogcSolidWord(b + 6u))),
    vec3<u32>(ogcSolidWord(b + 8u), ogcSolidWord(b + 9u), ogcSolidWord(b + 10u)));
}
fn ogcSolidHeader() -> OgcSolidHeader { return ogcSolidHeaderAt(ogcSolidBase()); }
fn ogcBodyBase() -> u32 { return ogcSolidWord(12u); }
// A rigid pose: x_world = R x_body + c.
struct OgcPose { c: vec3<f32>, R: mat3x3<f32> }
fn ogcWordF(i: u32) -> f32 { return bitcast<f32>(ogcSolidWord(i)); }
fn ogcWordV(i: u32) -> vec3<f32> { return vec3<f32>(ogcWordF(i), ogcWordF(i + 1u), ogcWordF(i + 2u)); }
// k = 0: the step's start pose; k = 1: its end pose.
fn ogcPose(k: u32) -> OgcPose {
  let b = OGC_POSE_WORD + OGC_POSE_WORDS * k;
  return OgcPose(ogcWordV(b), mat3x3<f32>(ogcWordV(b + 4u), ogcWordV(b + 8u), ogcWordV(b + 12u)));
}
fn ogcToBody(p: OgcPose, x: vec3<f32>) -> vec3<f32> { return transpose(p.R) * (x - p.c); }
fn ogcToWorld(p: OgcPose, y: vec3<f32>) -> vec3<f32> { return p.R * y + p.c; }
// Absolute word offset of brick b's nodes, or OGC_NONE. The table is at most half full.
fn ogcSolidBrick(h: OgcSolidHeader, b: vec3<i32>) -> u32 {
  if (any(b < vec3<i32>(0)) || any(vec3<u32>(b) >= h.dims)) { return OGC_NONE; }
  let u = vec3<u32>(b);
  let base = h.base;
  var s = ((u.x * 73856093u) ^ (u.y * 19349663u) ^ (u.z * 83492791u)) & h.mask;
  loop {
    let at = base + OGC_SOLID_HEADER_WORDS + 4u * s;
    let rec = ogcSolidWord(at + 3u);
    if (rec == OGC_NONE) { return OGC_NONE; }
    if (ogcSolidWord(at) == u.x && ogcSolidWord(at + 1u) == u.y && ogcSolidWord(at + 2u) == u.z) { return base + rec; }
    s = (s + 1u) & h.mask;
  }
}
fn ogcSolidNode(rec: u32, i: vec3<u32>) -> f32 { return bitcast<f32>(ogcSolidWord(rec + i.x + 9u * (i.y + 9u * i.z))); }
fn ogcSolidCellOf(h: OgcSolidHeader, p: vec3<f32>) -> vec3<i32> { return vec3<i32>(floor((p - h.origin) / h.cell)); }

struct OgcSolidSample { phi: f32, grad: vec3<f32>, stored: bool }
// Trilinear phi (m) and its gradient; a point in no stored brick reads band (the field exceeds it there).
fn ogcSolidSample(h: OgcSolidHeader, p: vec3<f32>) -> OgcSolidSample {
  let q = (p - h.origin) / h.cell;
  let bq = floor(q * 0.125);
  let rec = ogcSolidBrick(h, vec3<i32>(bq));
  if (rec == OGC_NONE) { return OgcSolidSample(h.band, vec3<f32>(0.0), false); }
  let l = q - 8.0 * bq;
  let c = clamp(floor(l), vec3<f32>(0.0), vec3<f32>(7.0));
  let f = l - c;
  let ci = vec3<u32>(c);
  var phi = 0.0;
  var g = vec3<f32>(0.0);
  for (var k = 0u; k < 8u; k++) {
    let b = vec3<u32>(k & 1u, (k >> 1u) & 1u, k >> 2u);
    let bf = vec3<f32>(b);
    let w = mix(1.0 - f, f, bf);
    let v = ogcSolidNode(rec, ci + b);
    phi += v * w.x * w.y * w.z;
    g += v * (2.0 * bf - 1.0) * vec3<f32>(w.y * w.z, w.x * w.z, w.x * w.y);
  }
  return OgcSolidSample(phi, g / h.cell, true);
}

// A certified lower bound of the field at p, min(phi, band). Inside the lattice a missing brick
// reads band, which it exceeds (bricks are left out only when every node lies beyond band). Outside
// it the image holds nothing: a moving body's field is clear there (header word 12), but past a
// scene field's box the scene's shell or the rest of a solid may lie, so it bounds nothing (-3e38).
fn ogcSolidPhiLower(h: OgcSolidHeader, p: vec3<f32>) -> f32 {
  let b = floor((p - h.origin) / (8.0 * h.cell));
  if (any(b < vec3<f32>(0.0)) || any(b >= vec3<f32>(h.dims))) { return select(-3.0e38, h.band, ogcSolidWord(h.base + 12u) != 0u); }
  return min(ogcSolidSample(h, p).phi, h.band);
}

// The field at every point within rho of p is at least min(band, ogcSolidClearance(h, p) - rho)
// (solid-field.ts: K_b - |p - c_b| of p's clearance block, clamped into the table; -3e38
// for an image without the table).
fn ogcSolidClearance(h: OgcSolidHeader, p: vec3<f32>) -> f32 {
  let t = ogcSolidWord(h.base + 11u);
  if (t == 0u) { return -3.0e38; }
  let span = ${SOLID_CLEARANCE_CELLS}.0 * h.cell;
  let n = (8u / ${SOLID_CLEARANCE_CELLS}u) * h.dims;
  let b = vec3<u32>(clamp(floor((p - h.origin) / span), vec3<f32>(0.0), vec3<f32>(n - vec3<u32>(1u))));
  let c = h.origin + (vec3<f32>(b) + 0.5) * span;
  return bitcast<f32>(ogcSolidWord(h.base + t + b.x + n.x * (b.y + n.y * b.z))) - length(p - c);
}

// The friction coefficient of the node nearest p (0 outside the stored bricks).
fn ogcSolidMu(h: OgcSolidHeader, p: vec3<f32>) -> f32 {
  let q = (p - h.origin) / h.cell;
  let bq = floor(q * 0.125);
  let rec = ogcSolidBrick(h, vec3<i32>(bq));
  if (rec == OGC_NONE) { return 0.0; }
  let n = vec3<u32>(clamp(floor(q - 8.0 * bq + 0.5), vec3<f32>(0.0), vec3<f32>(8.0)));
  let i = n.x + 9u * (n.y + 9u * n.z);
  let w = ogcSolidWord(rec + ${SOLID_MU_WORD}u + (i >> 2u));
  return f32((w >> (8u * (i & 3u))) & 255u) * ${(1 / SOLID_MU_SCALE).toFixed(6)};
}

// Over the ball |d| <= rho around x0: phi(x0 + d) >= phi0 + g0.d - sum_a D_a |d_a|, with
// g0 the gradient at x0 and D_a the largest deviation of d phi / d x_a from g0_a over the
// cells the ball's box touches (over a cell it spans its four a-edge differences): the
// path integral of (grad - g0).d, axis by axis. far: the whole ball lies further than r from the solid and is free of
// it: either min(phi0, band) - L_max rho >= r, or the box touches a missing brick, where
// phi > band; the upload requires band >= r + 1.5 L_max rqMax with rho <= rqMax / 2.
// Cells outside the lattice read as a missing brick when the field's exterior is clear (header
// word 12: every part lies band inside the box, a moving body's field). Otherwise they are no
// missing bricks: the scene container's shell lies there, just past the box. They then add
// nothing to D: a path that leaves the lattice crosses its boundary in a stored cell (where the
// bound holds, and phi is 0 on a shell's face) or in a missing one, and a vertex outside the
// lattice fails the next round as OGC_ST_SOLID_BOUNDS.
struct OgcSolidBound { far: bool, phi0: f32, g0: vec3<f32>, D: vec3<f32> }
fn ogcSolidBallBound(h: OgcSolidHeader, x0: vec3<f32>, rho: f32, r: f32) -> OgcSolidBound {
  let s = ogcSolidSample(h, x0);
  var out = OgcSolidBound(true, s.phi, s.grad, vec3<f32>(0.0));
  if (ogcSolidPhiLower(h, x0) - h.lmax * rho >= r) { return out; }
  let c0 = ogcSolidCellOf(h, x0 - vec3<f32>(rho));
  let c1 = ogcSolidCellOf(h, x0 + vec3<f32>(rho));
  var lastBrick = vec3<i32>(-2147483647);
  var rec = OGC_NONE;
  var D = vec3<f32>(0.0);
  let inv = 1.0 / h.cell;
  let clearOutside = ogcSolidWord(h.base + 12u) != 0u;
  for (var cz = c0.z; cz <= c1.z; cz++) { for (var cy = c0.y; cy <= c1.y; cy++) { for (var cx = c0.x; cx <= c1.x; cx++) {
    let c = vec3<i32>(cx, cy, cz);
    let b = c >> vec3<u32>(3u);
    if (any(b < vec3<i32>(0)) || any(vec3<u32>(b) >= h.dims)) { if (clearOutside) { return out; } continue; }
    if (any(b != lastBrick)) { lastBrick = b; rec = ogcSolidBrick(h, b); }
    if (rec == OGC_NONE) { return out; }
    let l = vec3<u32>(c - 8 * b);
    var n: array<f32, 8>;
    for (var k = 0u; k < 8u; k++) { n[k] = ogcSolidNode(rec, l + vec3<u32>(k & 1u, (k >> 1u) & 1u, k >> 2u)); }
    // a-edges: corner pairs (k, k | bit a) over the four k without bit a.
    var lo = vec3<f32>(3.4e38); var hi = vec3<f32>(-3.4e38);
    for (var k = 0u; k < 8u; k++) {
      if ((k & 1u) == 0u) { let d = n[k | 1u] - n[k]; lo.x = min(lo.x, d); hi.x = max(hi.x, d); }
      if ((k & 2u) == 0u) { let d = n[k | 2u] - n[k]; lo.y = min(lo.y, d); hi.y = max(hi.y, d); }
      if ((k & 4u) == 0u) { let d = n[k | 4u] - n[k]; lo.z = min(lo.z, d); hi.z = max(hi.z, d); }
    }
    let dev = max(abs(hi * inv - s.grad), abs(s.grad - lo * inv));
    D = max(D, dev);
  } } }
  out.far = false;
  out.D = D;
  return out;
}
`;

export interface OgcVertexBlockOptions {
  /** Bind group the solver kernel puts the contact buffer in. */
  group: number;
  /** Binding of the contact buffer (read). */
  binding: number;
  /**
   * Also the global (Newton) forms, ogcVertexContactHvLanes and ogcContactEnergyOwnedLanes;
   * the host then defines fn ogcDir(i: u32) -> vec3<f32> too, the vector H multiplies.
   */
  newton?: boolean;
  /**
   * The projection's metric (the contact config's projectionMetric 'hvv'): the name of the host's fn(v: u32) ->
   * mat3x3<f32> returning H_vv^-1 (nwVertexInv, C1's Newton solver). The trial's projection then minimises
   * (q - y)^T H_vv (q - y) over the half-space certificates and the radial exit keeps the balls
   * (OGC_PROJECT_METRIC_WGSL). Omitted: the exact Euclidean projection above, and the block is the one without it.
   */
  metric?: string;
  /**
   * Diagnosis only (the document's solver.contactTravelBound 'off', allowed only with contactFreeze 'mandatory'): false
   * drops the projection's travel bounds, the round's cap and the solid pieces' balls, keeping only its half-spaces
   * (the plane records and each solid piece's orthant faces; OGC_PROJECT_NO_TRAVEL_WGSL). Omitted or true: the block
   * is the one without it.
   */
  travelBound?: boolean;  /**
   * The line search's contact energy (C1's newton.contactEnergyDifference; needs newton). 'move': the block adds
   * ogcContactEnergyDeltasOwnedLanes, each owned entry's energy change at every trial formed from the trial moves
   * themselves (OGC_ENERGY_DELTAS_WGSL; the host defines OGC_NEWTON_TRIALS, ogcXBase and ogcMove). Omitted or
   * 'absolute': the block is the one without it (the solver differences two absolute energies).
   */
  energyDifference?: 'absolute' | 'move';
}

/**
 * The block a solver's per-vertex kernel includes. The host defines, before
 * this block, the accessors
 *   fn ogcX(i: u32) -> vec3<f32>         current position of vertex i
 *   fn ogcXt(i: u32) -> vec3<f32>        position at the start of the step
 *   fn ogcTri(t: u32) -> vec3<u32>       face vertices
 *   fn ogcEdgeVerts(e: u32) -> vec2<u32> edge vertices
 * and binds OgcContactDetector.contacts at (group, binding).
 * Provided:
 *   ogcAccumulateVertexContact(v, xv, &f, &H)  force and PSD Hessian of v's contacts at xv
 *   ogcVertexContactEnergy(v, xv) -> f32       their energy, for the vertex line search
 * and their lane-split forms for a solver that spreads one vertex over several lanes:
 *   ogcVertexContactLanes(v, xv, first, stride, &f, &H) -> f32
 *       adds the force and Hessian of v's entries first, first + stride, ... and returns
 *       their energy
 *   ogcVertexContactEnergyLanes(v, xv, first, stride) -> f32
 *       the energy of those entries
 * The caller sums the lanes (first = 0 .. stride - 1); stride 1 from 0 is the whole block.
 */
/**
 * The projection of a trial point y of vertex v onto its certified set (the projected arc of a
 * Newton line search, Bertsekas' projected Newton): the intersection of the convex certificates
 * the detector's line-search filter recorded about the iterate x for this Newton iteration
 * (OGC_FILTER_WGSL and its plane records), each of which holds x. All are relative to the cap's
 * centre, the anchor c:
 *   the cap        |z| <= R;
 *   each DAT plane  m.z >= b, m = sigma n its side's unit normal and b = -gamma_r max(s0, 0)
 *                   (the slack keeps the truncation's own target); m = 0: no separating plane, held;
 *   each solid     f(u) = D.|u| - q.u <= 1 within |u| <= R (q.w), u = y - O (O its world
 *                   origin), in the moving solid's frame at the step's end pose for the moving
 *                   one (ogcPieceScale).
 * In the mandatory round and an unlevelled re-detection the anchor is c = X + w. A levelled
 * re-detection (OGC_DETECTOR_LEVEL) predicts the rest of the Newton direction it re-detected in,
 * and its sets form a family over the level a in [0, 1]: anchor c(a) = X + a w, each record's b
 * the larger of its placements at X and at X + w (so the plane at level a, linear in a between
 * the two, divides the pair: a pair separated at both ends is separated between), the solids
 * the world's (holding X and X + w, the prediction cut to them). {(a, y): y in S(a)} is
 * jointly convex, so a straight move between certified points at their levels stays certified.
 * Every vertex of a trial shares its level: a = L + alpha (1 - L) from the level L the iterate
 * has reached (u = 1 - a = U (1 - alpha), U = 1 - L in the level header); a vertex the filter
 * cannot move along (held, or no direction while it is predicted to move) freezes the level
 * for the iteration (a = L).
 * The trial's Euclidean projection onto that convex set, exactly (no alternating sweeps: they
 * stop at some point of the intersection that depends on the order the records are visited,
 * not at the nearest one). The set is an intersection of balls (the cap, each solid piece's
 * ball) and half-spaces (each plane record, each solid piece's orthant faces (D o s - q).u <= 1,
 * s in {-1, 1}^3, whose intersection is f(u) <= 1). In R^3 the nearest point p of a convex set
 * C = {g_i <= 0} has y - p in the cone of at most three active normals (Caratheodory), so p is
 * the nearest point to y of the boundary intersection M_W of some W, |W| <= 3, and M_W lies in
 * every C_i of W. The projection onto the intersection of a working set S is therefore the
 * nearest point among the feasible candidates nearest(M_W), W in S, |W| <= 3 (a feasible
 * candidate is in the set, so it is no nearer than the projection, which is one of them).
 * M_W in closed form: the first ball of W is a sphere and every other ball its radical plane
 * with it; the planes' affine set A (Gram-Schmidt on their normals) meets the sphere in the
 * sphere of A about proj_A(c) with radius^2 R^2 - |c - proj_A(c)|^2, and the nearest point is
 * radial from that centre through proj_A(y). Constraint generation over all the records: S
 * starts empty at y; while some certificate is violated by more than the f32 tolerance tau,
 * the most violated (ties by the record's bits) joins S and S becomes the active set W of the
 * new projection (|W| <= 3, so |S| <= 4 and 14 candidates). Each round projects onto a smaller
 * set than the last one's W, so the distance strictly increases and no W repeats: it ends in
 * finitely many rounds (OGC_PROJECT_ROUNDS bounds them under rounding). The candidates of S
 * are formed in the order of their records' bits, and every choice is a function of the
 * records' values, so the result is bit-identical for any order the records were appended in.
 * All of it is relative to the anchor c (the records' coordinates), so its rounding is that of
 * the trial's size, not of the world's. It aims at the set with every certificate pulled in by
 * 2 tau, tau = 2^-17 (R + |y - c|) (64 f32 ulps of the scale), and counts a candidate within tau
 * of that as feasible, so the f32 point lands inside the certificates themselves: from an anchor
 * microns off a face (b ~ 0 in contact), a point rounding past it would otherwise be cut back by
 * the distance over the anchor's, not by the rounding. Then the largest t <= 1 of the segment from
 * a point every certificate holds to that point that every certificate keeps (exactly, each
 * solid piece's piecewise-linear f included: ogcArcExit): the iterate x, or in a levelled round the anchor c(a) (x lies in S(L), not S(a)), so
 * the result is certified exactly. A trial every certificate keeps whole (the filter's own
 * test along the joint path from x) is returned bit-exactly, since a solver reads q != y as a
 * cut; a vertex held (an inside marker, a pair with no plane, records past their capacity)
 * does not move.
 */
const OGC_PROJECT_WGSL = /* wgsl */`
fn ogcProj4(i: u32) -> vec4<f32> { return bitcast<vec4<f32>>(ogcContacts[i]); }
// The largest t <= 1 keeping every certificate of the vertex's records at fb (and its n plane
// records from first) along a motion: zc + t ec relative to the anchor (the cap and the planes),
// xs + t es in the world (the solids). Each is evaluated exactly as the line-search filter
// evaluates it, so a trial the filter keeps whole is kept here bit for bit.
fn ogcArcScale(fb: u32, first: u32, n: u32, zc: vec3<f32>, ec: vec3<f32>, xs: vec3<f32>, es: vec3<f32>, Rb: mat3x3<f32>) -> f32 {
  let cap = ogcProj4(fb);
  var t = ogcBallExit(zc, ec, cap.w);
  for (var i = 0u; i < n; i++) {
    let r = ogcProj4(first + i);
    let s = dot(r.xyz, ec);
    if (s < 0.0) { t = min(t, clamp((dot(r.xyz, zc) - r.w) / -s, 0.0, 1.0)); }
  }
  let so = ogcProj4(fb + 1u);
  if (so.w != 0.0) { t = min(t, ogcPieceScale(ogcProj4(fb + 2u), ogcProj4(fb + 3u).xyz, xs - so.xyz, es)); }
  let bo = ogcProj4(fb + 4u);
  if (bo.w != 0.0) { t = min(t, ogcPieceScale(ogcProj4(fb + 5u), ogcProj4(fb + 6u).xyz, Rb * (xs - bo.xyz), Rb * es)); }
  return t;
}
// The largest t <= 1 with base + t e inside a solid piece (f(u) = D.|u| - q.u <= 1 within
// |u| <= R, q.w = R), exactly: f is convex and piecewise linear along the segment, linear between
// the (at most three) points where a component of u changes sign, so the crossing is a linear
// solve in the first piece past 1. (ogcPieceScale's subadditive f(base) + t f(e) bound, the
// filter's test, is conservative across orthants: it cuts a point on the piece's face short.)
fn ogcPieceF(q: vec4<f32>, D: vec3<f32>, u: vec3<f32>) -> f32 { return dot(D, abs(u)) - dot(q.xyz, u); }
fn ogcPieceExit(q: vec4<f32>, D: vec3<f32>, base: vec3<f32>, e: vec3<f32>) -> f32 {
  if (dot(base, base) > q.w * q.w * (1.0 + 1.0e-5)) { return 0.0; }
  let tb = ogcBallExit(base, e, q.w);
  var lo = 0.0;
  var flo = ogcPieceF(q, D, base);
  if (flo > 1.0) { return 0.0; }
  if (ogcPieceF(q, D, base + tb * e) <= 1.0) { return tb; }
  // The sign changes in (0, tb), ascending, then tb.
  var bp = vec3<f32>(tb);
  for (var i = 0u; i < 3u; i++) {
    if (e[i] != 0.0) { let t = -base[i] / e[i]; if (t > 0.0 && t < tb) { bp[i] = t; } }
  }
  let b0 = min(bp.x, min(bp.y, bp.z));
  let b2 = max(bp.x, max(bp.y, bp.z));
  let b1 = bp.x + bp.y + bp.z - b0 - b2;
  for (var i = 0u; i < 4u; i++) {
    let b = select(select(select(b0, b1, i == 1u), b2, i == 2u), tb, i == 3u);
    if (b <= lo) { continue; }
    let fb = ogcPieceF(q, D, base + b * e);
    if (fb > 1.0) { return lo + ((1.0 - flo) / (fb - flo)) * (b - lo); }
    lo = b; flo = fb;
  }
  return tb;
}
// ogcArcScale with each solid piece's exact exit (the projection's last step, from a point every
// certificate holds to the projected point, which the set holds to f32 rounding).
fn ogcArcExit(fb: u32, first: u32, n: u32, zc: vec3<f32>, ec: vec3<f32>, xs: vec3<f32>, es: vec3<f32>, Rb: mat3x3<f32>) -> f32 {
  let cap = ogcProj4(fb);
  var t = ogcBallExit(zc, ec, cap.w);
  for (var i = 0u; i < n; i++) {
    let r = ogcProj4(first + i);
    let s = dot(r.xyz, ec);
    if (s < 0.0) { t = min(t, clamp((dot(r.xyz, zc) - r.w) / -s, 0.0, 1.0)); }
  }
  let so = ogcProj4(fb + 1u);
  if (so.w != 0.0) { t = min(t, ogcPieceExit(ogcProj4(fb + 2u), ogcProj4(fb + 3u).xyz, xs - so.xyz, es)); }
  let bo = ogcProj4(fb + 4u);
  if (bo.w != 0.0) { t = min(t, ogcPieceExit(ogcProj4(fb + 5u), ogcProj4(fb + 6u).xyz, Rb * (xs - bo.xyz), Rb * es)); }
  return t;
}
// The exact projection's constraints, relative to the anchor c: a ball |z - n| <= beta, or a
// half-space n.z <= beta. Ids: a plane record's index (< n), else the cap, a solid's ball, or a
// solid's orthant face (the static solid's from OGC_CON_SOLID, the moving one's from OGC_CON_BODY,
// plus the orthant's sign bits).
const OGC_CON_SOLID = 0xffffffe0u;
const OGC_CON_BODY = 0xffffffe8u;
const OGC_CON_CAP = 0xfffffff0u;
const OGC_CON_SOLID_BALL = 0xfffffff1u;
const OGC_CON_BODY_BALL = 0xfffffff2u;
const OGC_PROJECT_ROUNDS = 32u;
// A normal whose part orthogonal to the earlier ones is below 8 f32 ulps of it is dependent on them.
const OGC_GS_FLOOR = 9.5367431640625e-7;
struct OgcCon { ball: bool, n: vec3<f32>, beta: f32 }
// The vertex's certificates: its plane records, the cap's radius, and each solid piece (origin
// relative to the anchor, q with its ball, D; the moving one's in its end-pose frame Rb).
struct OgcProjSet { first: u32, n: u32, R: f32, margin: f32, sOn: bool, so: vec3<f32>, sq: vec4<f32>, sD: vec3<f32>, bOn: bool, bo: vec3<f32>, bq: vec4<f32>, bD: vec3<f32>, Rb: mat3x3<f32> }
fn ogcOrthant(s: u32) -> vec3<f32> { return select(vec3<f32>(-1.0), vec3<f32>(1.0), (vec3<u32>(s) & vec3<u32>(1u, 2u, 4u)) != vec3<u32>(0u)); }
fn ogcOrthantOf(u: vec3<f32>) -> u32 { return select(0u, 1u, u.x >= 0.0) | select(0u, 2u, u.y >= 0.0) | select(0u, 4u, u.z >= 0.0); }
// Each pulled in by the margin (the set the projection aims at; ogcProjectExact).
fn ogcConOf(k: OgcProjSet, id: u32) -> OgcCon {
  if (id < k.n) { let r = ogcProj4(k.first + id); return OgcCon(false, -r.xyz, -r.w - k.margin * length(r.xyz)); }
  if (id == OGC_CON_CAP) { return OgcCon(true, vec3<f32>(0.0), max(k.R - k.margin, 0.0)); }
  if (id == OGC_CON_SOLID_BALL) { return OgcCon(true, k.so, max(k.sq.w - k.margin, 0.0)); }
  if (id == OGC_CON_BODY_BALL) { return OgcCon(true, k.bo, max(k.bq.w - k.margin, 0.0)); }
  if (id >= OGC_CON_BODY) {
    let g = transpose(k.Rb) * (k.bD * ogcOrthant(id - OGC_CON_BODY) - k.bq.xyz);
    return OgcCon(false, g, 1.0 + dot(g, k.bo) - k.margin * length(g));
  }
  let g = k.sD * ogcOrthant(id - OGC_CON_SOLID) - k.sq.xyz;
  return OgcCon(false, g, 1.0 + dot(g, k.so) - k.margin * length(g));
}
// The order of the working set: a record's bits, the fixed certificates after every record.
fn ogcConKey(k: OgcProjSet, id: u32) -> vec4<u32> {
  if (id < k.n) { return ogcContacts[k.first + id]; }
  return vec4<u32>(0xffffffffu, 0xffffffffu, 0xffffffffu, id);
}
fn ogcKeyLess(a: vec4<u32>, b: vec4<u32>) -> bool {
  if (a.x != b.x) { return a.x < b.x; }
  if (a.y != b.y) { return a.y < b.y; }
  if (a.z != b.z) { return a.z < b.z; }
  return a.w < b.w;
}
// The distance by which z violates the constraint (<= 0 inside). A face with no normal holds everywhere.
fn ogcConViol(c: OgcCon, z: vec3<f32>) -> f32 {
  if (c.ball) { return length(z - c.n) - c.beta; }
  let nn = dot(c.n, c.n);
  if (nn == 0.0) { return -3.0e38; }
  return (dot(c.n, z) - c.beta) * inverseSqrt(nn);
}
// The certificate z violates most by more than tau (ties by the record's bits), or OGC_NONE.
struct OgcWorst { id: u32, viol: f32, key: vec4<u32> }
fn ogcConsider(w: ptr<function, OgcWorst>, k: OgcProjSet, id: u32, viol: f32, tau: f32) {
  if (!(viol > tau)) { return; }
  let key = ogcConKey(k, id);
  if ((*w).id == OGC_NONE || viol > (*w).viol || (viol == (*w).viol && ogcKeyLess(key, (*w).key))) { *w = OgcWorst(id, viol, key); }
}
fn ogcMostViolated(k: OgcProjSet, z: vec3<f32>, tau: f32) -> u32 {
  var w = OgcWorst(OGC_NONE, 0.0, vec4<u32>(0u));
  for (var i = 0u; i < k.n; i++) { ogcConsider(&w, k, i, ogcConViol(ogcConOf(k, i), z), tau); }
  ogcConsider(&w, k, OGC_CON_CAP, ogcConViol(ogcConOf(k, OGC_CON_CAP), z), tau);
  if (k.sOn) {
    ogcConsider(&w, k, OGC_CON_SOLID_BALL, ogcConViol(ogcConOf(k, OGC_CON_SOLID_BALL), z), tau);
    let id = OGC_CON_SOLID + ogcOrthantOf(z - k.so);
    ogcConsider(&w, k, id, ogcConViol(ogcConOf(k, id), z), tau);
  }
  if (k.bOn) {
    ogcConsider(&w, k, OGC_CON_BODY_BALL, ogcConViol(ogcConOf(k, OGC_CON_BODY_BALL), z), tau);
    let id = OGC_CON_BODY + ogcOrthantOf(k.Rb * (z - k.bo));
    ogcConsider(&w, k, id, ogcConViol(ogcConOf(k, id), z), tau);
  }
  return w.id;
}
// The nearest point to y of the intersection of the m (<= 3) boundaries cs[0..m) (w = 0: empty
// or degenerate, which a smaller subset covers).
fn ogcNearest(cons: array<OgcCon, 4>, mask: u32, y: vec3<f32>) -> vec4<f32> {
  var cs = cons;
  var sph = OGC_NONE;
  for (var i = 0u; i < 4u; i++) { if ((mask & (1u << i)) != 0u && cs[i].ball && sph == OGC_NONE) { sph = i; } }
  var c0 = vec3<f32>(0.0); var R0 = 0.0;
  if (sph != OGC_NONE) { c0 = cs[sph].n; R0 = cs[sph].beta; }
  var e: array<vec3<f32>, 3>; var g: array<f32, 3>; var j = 0u;
  for (var i = 0u; i < 4u; i++) {
    if ((mask & (1u << i)) == 0u || i == sph) { continue; }
    var nn = cs[i].n; var bb = cs[i].beta;
    // A second ball: its radical plane with the sphere, |z - c0|^2 - R0^2 = |z - ci|^2 - Ri^2.
    if (cs[i].ball) { let d = cs[i].n - c0; nn = 2.0 * d; bb = dot(d, d) + 2.0 * dot(d, c0) + (R0 - cs[i].beta) * (R0 + cs[i].beta); }
    let l0 = length(nn);
    for (var l = 0u; l < j; l++) { let t = dot(nn, e[l]); nn -= t * e[l]; bb -= t * g[l]; }
    let L = length(nn);
    if (!(L > OGC_GS_FLOOR * l0)) { return vec4<f32>(0.0); }
    e[j] = nn / L; g[j] = bb / L; j++;
  }
  var py = y; var pc = c0;
  for (var l = 0u; l < j; l++) { py -= (dot(e[l], py) - g[l]) * e[l]; pc -= (dot(e[l], pc) - g[l]) * e[l]; }
  if (sph == OGC_NONE) { return vec4<f32>(py, 1.0); }
  let h = c0 - pc;
  let r2 = R0 * R0 - dot(h, h);
  let t = py - pc;
  let tl = length(t);
  if (r2 < 0.0 || !(tl > 0.0)) { return vec4<f32>(0.0); }
  return vec4<f32>(pc + (sqrt(r2) / tl) * t, 1.0);
}
// The exact projection of zy (relative to the anchor) onto the vertex's certificates, each pulled
// in by k.margin = 2 tau.
fn ogcProjectExact(k: OgcProjSet, zy: vec3<f32>) -> vec3<f32> {
  let tau = 0.5 * k.margin;
  var z = zy;
  var S: array<u32, 4>; var ns = 0u;
  for (var it = 0u; it < OGC_PROJECT_ROUNDS; it++) {
    let jn = ogcMostViolated(k, z, tau);
    if (jn == OGC_NONE) { break; }
    // Insert it in key order (one already in S, violated past tau, is rounding: stop there).
    let kj = ogcConKey(k, jn);
    var dup = false;
    for (var i = 0u; i < ns; i++) { dup = dup || S[i] == jn; }
    if (dup) { break; }
    var at = ns;
    while (at > 0u && ogcKeyLess(kj, ogcConKey(k, S[at - 1u]))) { S[at] = S[at - 1u]; at--; }
    S[at] = jn; ns++;
    var cs: array<OgcCon, 4>;
    for (var i = 0u; i < ns; i++) { cs[i] = ogcConOf(k, S[i]); }
    // The nearest feasible candidate (else the least violating one).
    var best = vec4<f32>(0.0); var bestMask = 0u; var bestD = 0.0; var bestV = 0.0;
    for (var mask = 1u; mask < (1u << ns); mask++) {
      if (countOneBits(mask) > 3u) { continue; }
      let q = ogcNearest(cs, mask, zy);
      if (q.w == 0.0) { continue; }
      var mv = -3.0e38;
      for (var i = 0u; i < ns; i++) { mv = max(mv, ogcConViol(cs[i], q.xyz)); }
      let dq = q.xyz - zy;
      let dist = dot(dq, dq);
      let ok = mv <= tau;
      if (bestMask == 0u || (ok && (bestV > tau || dist < bestD)) || (!ok && bestV > tau && mv < bestV)) {
        best = q; bestMask = mask; bestD = dist; bestV = mv;
      }
    }
    if (bestMask == 0u) { break; }
    z = best.xyz;
    var m = 0u;
    for (var i = 0u; i < ns; i++) { if ((bestMask & (1u << i)) != 0u) { S[m] = S[i]; m++; } }
    ns = m;
  }
  return z;
}
// A vertex's projection context at a trial's level: its records (fb, first, n), the level (U the
// iterate's, u the trial's), the anchors at the two levels (cx, c), the prediction w and the moving
// solid's end-pose turn Rb; held: the vertex does not move (no records, an inside marker, a pair
// with no plane, records past their capacity).
struct OgcTrialCtx { held: bool, fb: u32, first: u32, n: u32, levelled: bool, U: f32, u: f32, w: vec3<f32>, cx: vec3<f32>, c: vec3<f32>, Rb: mat3x3<f32> }
fn ogcTrialCtx(v: u32, alpha: f32) -> OgcTrialCtx {
  var t: OgcTrialCtx;
  t.held = true;
  let pb = ogcContacts[2].w;
  if (pb == 0u) { return t; }
  let ph = ogcContacts[pb];
  t.fb = ph.x + ${OGC_PROJECT_RECORD}u * v;
  t.n = ogcSolidWord(ph.y + 2u * v + 1u);
  if (t.n == OGC_NONE) { return t; }
  t.first = ph.z + ogcSolidWord(ph.y + 2u * v);
  if (ogcProj4(t.fb + 1u).w == 2.0 || ogcProj4(t.fb + 4u).w == 2.0) { return t; }
  for (var i = 0u; i < t.n; i++) {
    if (all(ogcProj4(t.first + i).xyz == vec3<f32>(0.0))) { return t; }
  }
  // The level: the iterate's (U = 1 - L) and the trial's (u = U (1 - alpha), U when frozen).
  let lh = ogcContacts[pb + 1u];
  t.levelled = (lh.y & ${OGC_LEVEL_FLAG.levelled}u) != 0u;
  t.U = select(0.0, bitcast<f32>(lh.x), t.levelled);
  t.u = select(t.U * (1.0 - alpha), t.U, (lh.y & ${OGC_LEVEL_FLAG.frozen}u) != 0u);
  t.Rb = transpose(ogcPose(1u).R);
  t.w = ogcProj4(t.fb + 7u).xyz;
  // The anchors at the iterate's level and the trial's: c1 - U w and c1 - u w (c1 = X + w).
  let c1 = ogcProj4(t.fb).xyz;
  t.cx = c1 - t.U * t.w;
  t.c = c1 - t.u * t.w;
  t.held = false;
  return t;
}
// The certificate set relative to the trial's anchor, each pulled in by margin.
fn ogcTrialSet(t: OgcTrialCtx, margin: f32) -> OgcProjSet {
  let so = ogcProj4(t.fb + 1u); let bo = ogcProj4(t.fb + 4u);
  return OgcProjSet(t.first, t.n, ogcProj4(t.fb).w, margin, so.w != 0.0, so.xyz - t.c, ogcProj4(t.fb + 2u), ogcProj4(t.fb + 3u).xyz,
    bo.w != 0.0, bo.xyz - t.c, ogcProj4(t.fb + 5u), ogcProj4(t.fb + 6u).xyz, t.Rb);
}
// The projection of the trial y = x + alpha d (alpha the trial's step) onto its level's set.
fn ogcProjectTrial(v: u32, x: vec3<f32>, y: vec3<f32>, alpha: f32) -> vec3<f32> { return ogcProjectAt(ogcTrialCtx(v, alpha), x, y); }
fn ogcProjectAt(t: OgcTrialCtx, x: vec3<f32>, y: vec3<f32>) -> vec3<f32> {
  if (t.held) { return x; }
  // A trial every certificate keeps whole along the joint path from (x, L) (the filter's own test) is the point itself.
  if (ogcArcScale(t.fb, t.first, t.n, x - t.cx, (y - x) - (t.U - t.u) * t.w, x, y - x, t.Rb) >= 1.0) { return y; }
  let zy = y - t.c;
  let p = t.c + ogcProjectExact(ogcTrialSet(t, 1.52587890625e-5 * (ogcProj4(t.fb).w + length(zy))), zy);
  // From the anchor c(a) in a levelled round (every certificate holds it: the cap's centre,
  // records with b <= 0, solids holding X and X + w), else from the iterate.
  let o = select(x, t.c, t.levelled);
  let e = p - o;
  return o + ogcArcExit(t.fb, t.first, t.n, o - t.c, e, o, e, t.Rb) * e;
}
/**
 * The projected trial q = ogcProjectTrial(v, x, y, alpha) and the outward unit normals of the
 * certificates binding it other than the cap (the cap is the round's trust region about the
 * anchor, not a contact): plane records, the solid pieces' balls and their eight orthant faces
 * (the piece D.|u| - q.u <= 1 is the eight half-spaces' intersection, so a point on an orthant
 * boundary reports each face meeting there), up to three linearly independent ones (Gram-Schmidt
 * at OGC_GS_FLOOR in the records' key order, then the static solid, then the moving one: the same
 * normals for any record order).
 * Binding: the true certificate's slack within tol = 4 tau + 2^-20 (|q|_inf + |c|_inf), tau =
 * 2^-17 (R + |y - c|) as the projection's: its point sits 2 tau inside the certificates its
 * working set holds, the final segment's exit puts the one it stops at within rounding of 0, and
 * q and c are world f32 positions (each component within 2^-24 of its magnitude, so z = q - c
 * within 2 sqrt(3) 2^-24 < 2^-21 of both). The final working set alone misses both ties and the
 * exit's constraint. capOn: the cap binds at q too, nc its outward unit normal (apart from the
 * three: the caller decides whether the round's trust region enters its active set). held: the
 * vertex does not move (q = x, count 0). Valid where the records are the iterate's: after the
 * round's filter, before the next re-detection.
 * travel: some certificate binding at q (any of them, not only the three kept) is a bound on the
 * round's travel rather than a contact there: the cap, a solid piece's ball, a solid's orthant
 * face where that solid's field at q is at least r (no barrier acts), or a plane record whose
 * pair the filter found at least r apart over every trial (its far bit). Newton's step stopped
 * by one is not converged: the round's certificates, not the physics, hold it.
 */
struct OgcActive { q: vec3<f32>, held: bool, count: u32, n0: vec3<f32>, n1: vec3<f32>, n2: vec3<f32>, capOn: bool, nc: vec3<f32>, travel: bool }
struct OgcActiveAcc { a: OgcActive, b0: vec3<f32>, b1: vec3<f32> }
fn ogcActiveAdd(s: ptr<function, OgcActiveAcc>, g: vec3<f32>) {
  if ((*s).a.count >= 3u) { return; }
  let l0 = length(g);
  if (!(l0 > 0.0)) { return; }
  let n = g / l0;
  var e = n;
  if ((*s).a.count > 0u) { e -= dot(e, (*s).b0) * (*s).b0; }
  if ((*s).a.count > 1u) { e -= dot(e, (*s).b1) * (*s).b1; }
  let L = length(e);
  if (!(L > OGC_GS_FLOOR)) { return; }
  if ((*s).a.count == 0u) { (*s).a.n0 = n; (*s).b0 = e / L; }
  else if ((*s).a.count == 1u) { (*s).a.n1 = n; (*s).b1 = e / L; }
  else { (*s).a.n2 = n; }
  (*s).a.count++;
}
// far: the solid's field at q is at least r, so a binding orthant face there is no contact.
fn ogcActiveFaces(s: ptr<function, OgcActiveAcc>, k: OgcProjSet, z: vec3<f32>, base: u32, ball: u32, tol: f32, far: bool) {
  let cb = ogcConOf(k, ball);
  if (ogcConViol(cb, z) >= -tol) { ogcActiveAdd(s, z - cb.n); (*s).a.travel = true; }
  for (var o = 0u; o < 8u; o++) {
    let c = ogcConOf(k, base + o);
    if (ogcConViol(c, z) >= -tol) { ogcActiveAdd(s, c.n); (*s).a.travel = (*s).a.travel || far; }
  }
}
// The filter's far bit of a vertex's plane record (vec4 index rec): its pair stays at least r apart
// over every trial. The bits follow the record pool, one per slot.
fn ogcRecordFar(rec: u32) -> bool {
  let ph = ogcContacts[ogcContacts[2].w];
  let slot = rec - ph.z;
  return (ogcSolidWord(4u * (ph.z + ph.w) + (slot >> 5u)) & (1u << (slot & 31u))) != 0u;
}
fn ogcProjectActive(v: u32, x: vec3<f32>, y: vec3<f32>, alpha: f32) -> OgcActive {
  var s: OgcActiveAcc;
  let t = ogcTrialCtx(v, alpha);
  s.a.q = ogcProjectAt(t, x, y);
  s.a.held = t.held;
  if (t.held) { return s.a; }
  let z = s.a.q - t.c;
  let aq = abs(s.a.q); let ac = abs(t.c);
  let tol = 3.0517578125e-5 * (ogcProj4(t.fb).w + length(y - t.c)) + 9.5367431640625e-7 * (max(aq.x, max(aq.y, aq.z)) + max(ac.x, max(ac.y, ac.z)));
  let k = ogcTrialSet(t, 0.0);
  // The binding records in key order (their bits, ogcConKey): the records pass appends a vertex's
  // records in any order, and which of near-dependent normals Gram-Schmidt keeps depends on it.
  // Records with equal bits are one plane.
  var last = vec4<u32>(0u); var seen = false;
  for (var r = 0u; r < k.n && s.a.count < 3u; r++) {
    var pick = OGC_NONE; var pk = vec4<u32>(0u);
    for (var i = 0u; i < k.n; i++) {
      let key = ogcConKey(k, i);
      if (seen && !ogcKeyLess(last, key)) { continue; }
      if (pick != OGC_NONE && !ogcKeyLess(key, pk)) { continue; }
      if (ogcConViol(ogcConOf(k, i), z) >= -tol) { pick = i; pk = key; }
    }
    if (pick == OGC_NONE) { break; }
    ogcActiveAdd(&s, ogcConOf(k, pick).n);
    last = pk; seen = true;
  }
  // Every binding record for travel, the three kept above or not.
  for (var i = 0u; i < k.n && !s.a.travel; i++) {
    if (ogcConViol(ogcConOf(k, i), z) >= -tol && ogcRecordFar(k.first + i)) { s.a.travel = true; }
  }
  let r = bitcast<vec4<f32>>(ogcContacts[1]).x;
  if (k.sOn) { ogcActiveFaces(&s, k, z, OGC_CON_SOLID, OGC_CON_SOLID_BALL, tol, ogcSolidSample(ogcSolidHeader(), s.a.q).phi >= r); }
  if (k.bOn) { ogcActiveFaces(&s, k, z, OGC_CON_BODY, OGC_CON_BODY_BALL, tol, ogcSolidSample(ogcSolidHeaderAt(ogcBodyBase()), ogcToBody(ogcPose(1u), s.a.q)).phi >= r); }
  let lz = length(z);
  s.a.capOn = lz >= k.R - tol && lz > 0.0;
  if (s.a.capOn) { s.a.nc = z / lz; s.a.travel = true; }
  return s.a;
}
// The mandatory round's and an unlevelled round's projection (no level: the trial's alpha is unread).
fn ogcProject(v: u32, x: vec3<f32>, y: vec3<f32>) -> vec3<f32> { return ogcProjectTrial(v, x, y, 1.0); }
`;

/**
 * The projection in the metric of Newton's vertex block (the contact config's projectionMetric 'hvv'; default 'off', the
 * exact Euclidean projection of OGC_PROJECT_WGSL, emitted unchanged). The host defines fn ogcMetricInv(v) -> H_vv^-1
 * (C1's nwVertexInv; a test its own). The trial's projection minimises (q - y)^T H_vv (q - y) over the vertex's
 * half-space certificates (the plane records, every orthant face of each solid piece: in the metric's coordinates they
 * stay half-spaces, the balls would not), the metric of Newton's own model for the vertex (C1's t25: the Euclidean
 * projection zeroed v16's barrier escape, the H_vv one let it out); then the radial exit from o (ogcArcExit, as the
 * Euclidean path's) keeps the balls (the cap, the pieces' balls) and certifies the point. It is the exact metric
 * projection onto the whole set wherever no ball binds there (the set is convex and o in it, so the segment to a
 * feasible point is kept whole), and continuous in alpha (the plane projection is continuous in y and in the anchor
 * c(a), and so is the gauge of a convex set about an interior point). Deterministic for any record order: the working
 * set is the Euclidean path's (constraint generation, ties by the records' bits, candidates in key order).
 * Numerics: M = 3 H^-1 / tr H^-1 (the argmin is scale-free; lambda_max(M) <= tr M = 3). Every candidate is solved in
 * z, never in M^-1's coordinates (that amplified the rounding by K^-1, M = K K^T, up to 100x at condition 1e4):
 * z = y - M N lambda with (N^T M N) lambda = N^T y - beta by Cholesky, one refinement step on the residual N^T z - beta
 * measured in z (a wedge of near-parallel faces in a stiff metric makes N^T M N ill-conditioned and z cancels the
 * large lambda M n: unrefined, a candidate missed its own faces past tau and the working set stopped at a wrong point,
 * up to 0.25 of the scale off at condition 1e3-1e4), and a candidate not on its own faces to tau after it is no
 * candidate (past 1 / f32's epsilon the refinement no longer converges; a smaller or other subset stands in). Its
 * metric distance is lambda . (N^T y - beta). Measured against the Float64 oracle (tests/cloth-contact-gpu.test.ts,
 * 4096 trials to condition 1e4): within 0.5 um of the exact point, or (a stiff wedge, where tau-perturbed faces move
 * the vertex by tau / sin(angle)) no worse in the metric's objective than the exact projection onto the set pulled
 * in by one more tau; 5.6e-5 of the scale R + |y - c| at most. A metric not positive definite to f32 holds the vertex.
 */
const OGC_PROJECT_METRIC_WGSL = /* wgsl */`
// The half-space certificate z violates most by more than tau (ties by the record's bits), or OGC_NONE: the plane
// records and every orthant face of each solid piece (the balls are the exit's).
fn ogcMostViolatedHalf(k: OgcProjSet, z: vec3<f32>, tau: f32) -> u32 {
  var worst = OgcWorst(OGC_NONE, 0.0, vec4<u32>(0u));
  for (var i = 0u; i < k.n; i++) { ogcConsider(&worst, k, i, ogcConViol(ogcConOf(k, i), z), tau); }
  if (k.sOn) { for (var o = 0u; o < 8u; o++) { ogcConsider(&worst, k, OGC_CON_SOLID + o, ogcConViol(ogcConOf(k, OGC_CON_SOLID + o), z), tau); } }
  if (k.bOn) { for (var o = 0u; o < 8u; o++) { ogcConsider(&worst, k, OGC_CON_BODY + o, ogcConViol(ogcConOf(k, OGC_CON_BODY + o), z), tau); } }
  return worst.id;
}
// The nearest point to y in the metric M^-1 (argmin (z - y)^T M^-1 (z - y)) of the intersection of the m (<= 3) plane
// boundaries cs[0..m) (ok false: empty or degenerate, a Cholesky pivot of N^T M N at or below OGC_GS_FLOOR^2 of its
// diagonal, or the solve lost it; a smaller subset covers it), with its metric distance.
struct OgcNear { ok: bool, z: vec3<f32>, dist: f32 }
fn ogcNearestMetric(cons: array<OgcCon, 4>, mask: u32, y: vec3<f32>, M: mat3x3<f32>, tau: f32) -> OgcNear {
  var none: OgcNear; none.ok = false;
  var n: array<vec3<f32>, 3>; var b: array<f32, 3>; var r: array<f32, 3>; var mn: array<vec3<f32>, 3>; var m = 0u;
  for (var i = 0u; i < 4u; i++) {
    if ((mask & (1u << i)) == 0u) { continue; }
    let l = length(cons[i].n);
    if (!(l > 0.0)) { return none; }
    n[m] = cons[i].n / l; b[m] = cons[i].beta / l; r[m] = dot(n[m], y) - b[m]; mn[m] = M * n[m]; m++;
  }
  // Cholesky of G = N^T M N (G_ij = n_i . M n_j), forward and back substitution.
  var L: array<array<f32, 3>, 3>;
  for (var i = 0u; i < m; i++) {
    for (var j = 0u; j <= i; j++) {
      var g = dot(n[i], mn[j]);
      for (var q = 0u; q < j; q++) { g -= L[i][q] * L[j][q]; }
      if (i == j) {
        if (!(g > OGC_GS_FLOOR * OGC_GS_FLOOR * dot(n[i], mn[i]))) { return none; }
        L[i][i] = sqrt(g);
      } else { L[i][j] = g / L[j][j]; }
    }
  }
  var u: array<f32, 3>;
  for (var i = 0u; i < m; i++) { var e = r[i]; for (var q = 0u; q < i; q++) { e -= L[i][q] * u[q]; } u[i] = e / L[i][i]; }
  var z = y;
  ogcCholBack(L, &u, m);
  for (var i = 0u; i < m; i++) { z -= u[i] * mn[i]; }
  // One refinement step on the residual measured in z.
  var lam = u;
  for (var i = 0u; i < m; i++) { var e = dot(n[i], z) - b[i]; for (var q = 0u; q < i; q++) { e -= L[i][q] * u[q]; } u[i] = e / L[i][i]; }
  ogcCholBack(L, &u, m);
  for (var i = 0u; i < m; i++) { z -= u[i] * mn[i]; lam[i] += u[i]; }
  // On its own faces to tau, or the solve has lost it.
  for (var i = 0u; i < m; i++) { if (!(abs(dot(n[i], z) - b[i]) <= tau)) { return none; } }
  // (z - y)^T M^-1 (z - y) = lambda^T G lambda = lambda . (N^T y - beta) on its faces.
  var dist = 0.0;
  for (var i = 0u; i < m; i++) { dist += lam[i] * r[i]; }
  return OgcNear(true, z, dist);
}
// Back substitution L^T x = u in place.
fn ogcCholBack(L: array<array<f32, 3>, 3>, u: ptr<function, array<f32, 3>>, m: u32) {
  for (var ii = 0u; ii < m; ii++) {
    let i = m - 1u - ii;
    var e = (*u)[i]; for (var q = i + 1u; q < m; q++) { e -= L[q][i] * (*u)[q]; }
    (*u)[i] = e / L[i][i];
  }
}
// The exact projection in the metric M^-1 of zy (relative to the anchor) onto the vertex's half-space certificates,
// each pulled in by k.margin = 2 tau, feasible to tau: the Euclidean path's working set (ogcProjectExact).
fn ogcProjectExactMetric(k: OgcProjSet, zy: vec3<f32>, tau: f32, M: mat3x3<f32>) -> vec3<f32> {
  var z = zy;
  var S: array<u32, 4>; var ns = 0u;
  for (var it = 0u; it < OGC_PROJECT_ROUNDS; it++) {
    let jn = ogcMostViolatedHalf(k, z, tau);
    if (jn == OGC_NONE) { break; }
    // Insert it in key order (one already in S, violated past tau, is rounding: stop there).
    let kj = ogcConKey(k, jn);
    var dup = false;
    for (var i = 0u; i < ns; i++) { dup = dup || S[i] == jn; }
    if (dup) { break; }
    var at = ns;
    while (at > 0u && ogcKeyLess(kj, ogcConKey(k, S[at - 1u]))) { S[at] = S[at - 1u]; at--; }
    S[at] = jn; ns++;
    var cs: array<OgcCon, 4>;
    for (var i = 0u; i < ns; i++) { cs[i] = ogcConOf(k, S[i]); }
    // The nearest feasible candidate (else the least violating one).
    var best = vec3<f32>(0.0); var bestMask = 0u; var bestD = 0.0; var bestV = 0.0;
    for (var mask = 1u; mask < (1u << ns); mask++) {
      if (countOneBits(mask) > 3u) { continue; }
      let q = ogcNearestMetric(cs, mask, zy, M, tau);
      if (!q.ok) { continue; }
      var mv = -3.0e38;
      for (var i = 0u; i < ns; i++) { mv = max(mv, ogcConViol(cs[i], q.z)); }
      let ok = mv <= tau;
      if (bestMask == 0u || (ok && (bestV > tau || q.dist < bestD)) || (!ok && bestV > tau && mv < bestV)) {
        best = q.z; bestMask = mask; bestD = q.dist; bestV = mv;
      }
    }
    if (bestMask == 0u) { break; }
    z = best;
    var m = 0u;
    for (var i = 0u; i < ns; i++) { if ((bestMask & (1u << i)) != 0u) { S[m] = S[i]; m++; } }
    ns = m;
  }
  return z;
}
// The metric at v: M = 3 H_vv^-1 / tr H_vv^-1; ok: M positive definite to f32 (its Cholesky pivots positive).
struct OgcMetric { ok: bool, M: mat3x3<f32> }
fn ogcMetricOf(v: u32) -> OgcMetric {
  let H = ogcMetricInv(v);
  var m: OgcMetric;
  m.ok = false;
  let tr = H[0][0] + H[1][1] + H[2][2];
  if (!(tr > 0.0)) { return m; }
  let M = (3.0 / tr) * H;
  if (!(M[0][0] > 0.0)) { return m; }
  let l10 = M[0][1] / sqrt(M[0][0]); let l20 = M[0][2] / sqrt(M[0][0]);
  let a11 = M[1][1] - l10 * l10;
  if (!(a11 > 0.0)) { return m; }
  let l21 = (M[1][2] - l20 * l10) / sqrt(a11);
  if (!(M[2][2] - l20 * l20 - l21 * l21 > 0.0)) { return m; }
  m.M = M;
  m.ok = true;
  return m;
}
// The projected trial in the metric, w = 1 where the vertex holds (t.held, or its metric not positive definite: x).
fn ogcProjectAtMetric(v: u32, t: OgcTrialCtx, x: vec3<f32>, y: vec3<f32>) -> vec4<f32> {
  if (t.held) { return vec4<f32>(x, 1.0); }
  // A trial every certificate keeps whole along the joint path from (x, L) (the filter's own test) is the point itself.
  if (ogcArcScale(t.fb, t.first, t.n, x - t.cx, (y - x) - (t.U - t.u) * t.w, x, y - x, t.Rb) >= 1.0) { return vec4<f32>(y, 0.0); }
  let met = ogcMetricOf(v);
  if (!met.ok) { return vec4<f32>(x, 1.0); }
  let zy = y - t.c;
  // tau = 2^-17 (R + |y - c|).
  let tau = 7.62939453125e-6 * (ogcProj4(t.fb).w + length(zy));
  let p = t.c + ogcProjectExactMetric(ogcTrialSet(t, 2.0 * tau), zy, tau, met.M);
  // From the anchor c(a) in a levelled round (every certificate holds it), else from the iterate.
  let o = select(x, t.c, t.levelled);
  let e = p - o;
  return vec4<f32>(o + ogcArcExit(t.fb, t.first, t.n, o - t.c, e, o, e, t.Rb) * e, 0.0);
}
`;

/**
 * Diagnosis only (stage (i) of C1's attribution: the frozen pair set with neither travel bounds nor the active set):
 * the projection without its travel bounds. The cap |z| <= R and each solid piece's ball |u| <= R bound how far the
 * round's certificates let a vertex travel, not a contact; without them the certified set is the intersection of the
 * half-spaces alone (each plane record, each solid piece's eight orthant faces, f(u) = D.|u| - q.u <= 1 unbounded
 * along any direction where it holds), still convex and holding the iterate, so the projection and its exit stay
 * exact on it. A piece the filter reduced to its plain ball (q = D = 0) then certifies nothing: the field's Lipschitz
 * ball is a travel bound too. ogcProjectActive reports no cap and never travel. Without the cap the re-detection's
 * soundness argument is gone, so a document may ask for it only with contactFreeze 'mandatory' (no re-detection).
 */
const OGC_PROJECT_NO_TRAVEL_WGSL = /* wgsl */`
// ogcPieceScale (the filter's subadditive bound) without the piece's ball.
fn ogcPieceScaleFaces(q: vec4<f32>, D: vec3<f32>, base: vec3<f32>, delta: vec3<f32>) -> f32 {
  let room = max(1.0 - (dot(D, abs(base)) - dot(q.xyz, base)), 0.0);
  let den = dot(D, abs(delta)) - dot(q.xyz, delta);
  return select(1.0, room / den, den > room);
}
// ogcPieceExit without the piece's ball: the largest t <= 1 with f(base + t e) <= 1, exactly.
fn ogcPieceExitFaces(q: vec4<f32>, D: vec3<f32>, base: vec3<f32>, e: vec3<f32>) -> f32 {
  var lo = 0.0;
  var flo = ogcPieceF(q, D, base);
  if (flo > 1.0) { return 0.0; }
  if (ogcPieceF(q, D, base + e) <= 1.0) { return 1.0; }
  var bp = vec3<f32>(1.0);
  for (var i = 0u; i < 3u; i++) {
    if (e[i] != 0.0) { let t = -base[i] / e[i]; if (t > 0.0 && t < 1.0) { bp[i] = t; } }
  }
  let b0 = min(bp.x, min(bp.y, bp.z));
  let b2 = max(bp.x, max(bp.y, bp.z));
  let b1 = bp.x + bp.y + bp.z - b0 - b2;
  for (var i = 0u; i < 4u; i++) {
    let b = select(select(select(b0, b1, i == 1u), b2, i == 2u), 1.0, i == 3u);
    if (b <= lo) { continue; }
    let fb = ogcPieceF(q, D, base + b * e);
    if (fb > 1.0) { return lo + ((1.0 - flo) / (fb - flo)) * (b - lo); }
    lo = b; flo = fb;
  }
  return 1.0;
}
`;

/** OGC_PROJECT_WGSL without its travel bounds (OGC_PROJECT_NO_TRAVEL_WGSL): every swap at its expected count. */
function ogcProjectNoTravelWGSL(): string {
  let s = OGC_PROJECT_WGSL;
  const swap = (from: string, to: string, count: number) => {
    if (s.split(from).length !== count + 1) throw new Error(`ogcProjectNoTravelWGSL: expected ${count} of ${JSON.stringify(from)}`);
    s = s.split(from).join(to);
  };
  // The cap in the arc's scale and exit.
  swap("  let cap = ogcProj4(fb);\n  var t = ogcBallExit(zc, ec, cap.w);\n", "  var t = 1.0;\n", 2);
  // The pieces' balls in the arc's scale and exit.
  swap("t = min(t, ogcPieceScale(", "t = min(t, ogcPieceScaleFaces(", 2);
  swap("t = min(t, ogcPieceExit(", "t = min(t, ogcPieceExitFaces(", 2);
  // The cap and the balls in the constraint generation.
  swap("  ogcConsider(&w, k, OGC_CON_CAP, ogcConViol(ogcConOf(k, OGC_CON_CAP), z), tau);\n", "", 1);
  swap("    ogcConsider(&w, k, OGC_CON_SOLID_BALL, ogcConViol(ogcConOf(k, OGC_CON_SOLID_BALL), z), tau);\n", "", 1);
  swap("    ogcConsider(&w, k, OGC_CON_BODY_BALL, ogcConViol(ogcConOf(k, OGC_CON_BODY_BALL), z), tau);\n", "", 1);
  // The active set: no ball, no cap, never travel.
  swap("  if (ogcConViol(cb, z) >= -tol) { ogcActiveAdd(s, z - cb.n); (*s).a.travel = true; }\n", "", 1);
  swap("{ ogcActiveAdd(s, c.n); (*s).a.travel = (*s).a.travel || far; }", "{ ogcActiveAdd(s, c.n); }", 1);
  swap("    if (ogcConViol(ogcConOf(k, i), z) >= -tol && ogcRecordFar(k.first + i)) { s.a.travel = true; }\n", "", 1);
  swap("  s.a.capOn = lz >= k.R - tol && lz > 0.0;\n", "  s.a.capOn = false;\n", 1);
  return s + OGC_PROJECT_NO_TRAVEL_WGSL;
}

/** OGC_PROJECT_WGSL with its projection in the metric (OGC_PROJECT_METRIC_WGSL): its two call sites, each exactly once. */
function ogcProjectMetricWGSL(base: string): string {
  let s = base;
  const swap = (from: string, to: string) => {
    if (s.split(from).length !== 2) throw new Error(`ogcProjectMetricWGSL: expected one ${JSON.stringify(from)}`);
    s = s.replace(from, to);
  };
  swap("{ return ogcProjectAt(ogcTrialCtx(v, alpha), x, y); }", "{ return ogcProjectAtMetric(v, ogcTrialCtx(v, alpha), x, y).xyz; }");
  swap("  s.a.q = ogcProjectAt(t, x, y);\n  s.a.held = t.held;\n  if (t.held) { return s.a; }",
    "  let pq = ogcProjectAtMetric(v, t, x, y);\n  s.a.q = pq.xyz;\n  s.a.held = pq.w != 0.0;\n  if (s.a.held) { return s.a; }");
  return s + OGC_PROJECT_METRIC_WGSL;
}

export function ogcVertexBlockWGSL(options: OgcVertexBlockOptions): string {
  const { group, binding, metric } = options;
  const difference = options.energyDifference ?? 'absolute';
  if (difference !== 'absolute' && difference !== 'move') throw new Error(`Unknown OGC contact energy difference ${String(difference)}`);
  if (difference === 'move' && !options.newton) throw new Error("OGC contact energy difference 'move' needs the Newton forms (newton)");
  const energyDeltas = difference === 'move';
  const project = OGC_LEAN ? (OGC_PAIR_PENALTY && PAIR_STEP > 0 && options.newton ? OGC_LEAN_PROJECT_STEP_WGSL : OGC_LEAN_PROJECT_WGSL) : options.travelBound === false ? ogcProjectNoTravelWGSL() : OGC_PROJECT_WGSL;
  return /* wgsl */`
${OGC_COMMON_WGSL}
@group(${group}) @binding(${binding}) var<storage, read> ogcContacts: array<vec4<u32>>;
fn ogcSolidBase() -> u32 { return ogcContacts[2].x; }
fn ogcSolidWord(i: u32) -> u32 { return ogcContacts[i >> 2u][i & 3u]; }
${OGC_SOLID_WGSL}
${metric && !OGC_LEAN ? `fn ogcMetricInv(v: u32) -> mat3x3<f32> { return ${metric}(v); }\n${ogcProjectMetricWGSL(project)}` : project}
// Surface sample at index i >= N (sample-facet entries): static below N + S, else the
// moving solid's body-frame sample posed at the step's end, and where it started the step.
fn ogcSampleRel(i: u32) -> u32 { return i - ogcContacts[0].x; }
fn ogcSampleLocal(i: u32) -> vec3<f32> {
  let s = ogcSampleRel(i); let S = ogcContacts[2].z;
  if (s < S) { return bitcast<vec3<f32>>(ogcContacts[ogcContacts[2].y + s].xyz); }
  return bitcast<vec3<f32>>(ogcContacts[ogcContacts[3].y + s - S].xyz);
}
fn ogcSamplePos(i: u32) -> vec3<f32> {
  if (ogcSampleRel(i) < ogcContacts[2].z) { return ogcSampleLocal(i); }
  return ogcToWorld(ogcPose(1u), ogcSampleLocal(i));
}
fn ogcSampleStart(i: u32) -> vec3<f32> {
  if (ogcSampleRel(i) < ogcContacts[2].z) { return ogcSampleLocal(i); }
  return ogcToWorld(ogcPose(0u), ogcSampleLocal(i));
}
// A hull-facet entry's samples (absolute ids, as a sample-facet entry's x): header vec4 12 is (the static facets' vec4
// offset, their capacity, the moving solid's facets' offset, 0); a slot past the capacity is the moving solid's.
fn ogcFacetSamples(slot: u32) -> vec3<u32> {
  let fh = ogcContacts[12];
  if (slot < fh.y) { return ogcContacts[fh.x + slot].xyz + vec3<u32>(ogcContacts[0].x); }
  return ogcContacts[fh.z + slot - fh.y].xyz + vec3<u32>(ogcContacts[0].x + ogcContacts[2].z);
}

struct OgcPairEval { f: vec3<f32>, h: mat3x3<f32>, e: f32 }

// One contact entry linearized for vertex v placed at xv (the others at ogcX). Its energy is
// the barrier kappa(d) on the gap g = sum_i w_i x_i (w at the current positions: the closest
// point, so its gradient is kappa' w n) plus lagged friction mu lambda f0(|u|) on the slip
// u = T sum_i wl_i (x_i - x_t,i), with the weights wl, the normal nl and T = I - nl nl^T all
// taken at the step start (IPC's lagged friction): u is linear in x, so the friction force is
// the exact gradient of its energy and a Newton line search sees one function. The Gauss-Newton
// Hessian is (w w^T) (x) Mn + (wl wl^T) (x) Mf, Mn = kappa'' n n^T and Mf = mu lambda (f1/|u|) T,
// PSD by construction. ids: the pair's vertices (a solid's sample, or none, past the cloth's);
// wc, wlc: the weights on the cloth vertices only (0 at a sample); wr, wrl: v's own weights;
// f: the force on v; e: the pair's energy. A field entry is the one-vertex case (w = (1)).
struct OgcPairLin { ids: vec4<u32>, wc: vec4<f32>, wlc: vec4<f32>, wr: f32, wrl: f32, f: vec3<f32>, Mn: mat3x3<f32>, Mf: mat3x3<f32>, e: f32 }

const OGC_I3 = mat3x3<f32>(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
const OGC_Z3 = mat3x3<f32>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

fn ogcUnitOr(g: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
  let l = length(g);
  return select(fallback, g / l, l > 1e-30);
}

// Friction on the slip dx (lagged weights already applied) with the lagged unit normal nl:
// adds to the pair its force on v (weight wrl), Mf and energy.
fn ogcFriction(out: ptr<function, OgcPairLin>, ml: f32, dx: vec3<f32>, nl: vec3<f32>, eps: f32) {
  let u = dx - nl * dot(nl, dx);
  let un = length(u);
  let fy = ogcFrictionF1OverY(un, eps);
  (*out).f -= (ml * (*out).wrl * fy) * u;
  (*out).Mf = (ml * fy) * (OGC_I3 - mat3x3<f32>(nl * nl.x, nl * nl.y, nl * nl.z));
  (*out).e += ml * ogcFrictionF0(un, eps);
}

// A vertex against a solid field at a point where it reads phi with world gradient g, having
// slipped dx against the solid's surface over the step, with the field's normal at the step
// start nl: the activation on phi with the Gauss-Newton Hessian kappa'' g g^T, and lagged
// friction on the tangential slip. phi <= 0 lies outside the barrier's domain: infinite energy.
fn ogcFieldEval(v: u32, phi: f32, g: vec3<f32>, dx: vec3<f32>, nl: vec3<f32>, ent: vec4<u32>, params: vec4<f32>) -> OgcPairLin {
  let one = vec4<f32>(1.0, 0.0, 0.0, 0.0);
  var out = OgcPairLin(vec4<u32>(v, OGC_NONE, OGC_NONE, OGC_NONE), one, one, 1.0, 1.0, vec3<f32>(0.0), OGC_Z3, OGC_Z3, 0.0);
  // Infinity from a runtime word (ent.w is 0): a constant one would not fold.
  ${OGC_SOLID_PENALTY ? "" : "if (!(phi > 0.0)) { out.e = bitcast<f32>(ent.w | 0x7f800000u); out.wr = 0.0; out.wrl = 0.0; return out; }"}
  let act = ogcSolidAct(phi, params.x, params.y);
  out.f = -act.y * g;
  out.Mn = act.z * mat3x3<f32>(g * g.x, g * g.y, g * g.z);
  out.e = act.x;
  // The entry carries mu lambda, mu the solid's own coefficient at x_det.
  let ml = bitcast<f32>(ent.z);
  if (ml > 0.0) { ogcFriction(&out, ml, dx, nl, params.w); }
  return out;
}

// Vertex v against the static solid: the slip is its whole step x - x_t, the lagged normal the field's at x_t.
fn ogcSolidLin(v: u32, xv: vec3<f32>, ent: vec4<u32>, params: vec4<f32>) -> OgcPairLin {
  let h = ogcSolidHeader();
  let s = ogcSolidSample(h, xv);
  let xt = ogcXt(v);
  var nl = vec3<f32>(0.0);
  if (bitcast<f32>(ent.z) > 0.0) { nl = ogcUnitOr(ogcSolidSample(h, xt).grad, ogcUnitOr(s.grad, vec3<f32>(0.0))); }
  return ogcFieldEval(v, s.phi, s.grad, xv - xt, nl, ent, params);
}

// Vertex v against the moving solid at its end pose: phi_body(R1^T (x - c1)) with
// gradient R1 grad phi_body, and the slip measured against the solid's material point
// that sat at x_t when the step began, carried rigidly to R1 R0^T (x_t - c0) + c1, whose
// field normal (turned to the end pose) is the lagged one.
fn ogcBodyLin(v: u32, xv: vec3<f32>, ent: vec4<u32>, params: vec4<f32>) -> OgcPairLin {
  let p1 = ogcPose(1u);
  let h = ogcSolidHeaderAt(ogcBodyBase());
  let s = ogcSolidSample(h, ogcToBody(p1, xv));
  let yt = ogcToBody(ogcPose(0u), ogcXt(v));
  let carried = ogcToWorld(p1, yt);
  var nl = vec3<f32>(0.0);
  if (bitcast<f32>(ent.z) > 0.0) { nl = p1.R * ogcUnitOr(ogcSolidSample(h, yt).grad, ogcUnitOr(s.grad, vec3<f32>(0.0))); }
  return ogcFieldEval(v, s.phi, p1.R * s.grad, xv - carried, nl, ent, params);
}

// The weights of point p against the feature of triangle (a, b, c): (1, -barycentrics).
fn ogcVtWeights(feature: u32, p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> vec4<f32> {
  var w = vec4<f32>(1.0, 0.0, 0.0, 0.0);
  var X = array<vec3<f32>, 3>(a, b, c);
  if (feature < 3u) {
    w[1u + feature] = -1.0;
  } else if (feature < OGC_FACE) {
    let i = feature - 3u; let j = (i + 1u) % 3u;
    let dir = X[j] - X[i];
    let s = dot(p - X[i], dir) / dot(dir, dir);
    w[1u + i] = -(1.0 - s); w[1u + j] = -s;
  } else {
    let v0 = b - a; let v1 = c - a; let v2 = p - a;
    let d00 = dot(v0, v0); let d01 = dot(v0, v1); let d11 = dot(v1, v1);
    let d20 = dot(v2, v0); let d21 = dot(v2, v1);
    let den = d00 * d11 - d01 * d01;
    let bv = (d11 * d20 - d01 * d21) / den; let bw = (d00 * d21 - d01 * d20) / den;
    w.y = -(1.0 - bv - bw); w.z = -bv; w.w = -bw;
  }
  return w;
}

${OGC_PAIR_PENALTY ? `// Whether a listed pair passed through itself between its listing pose A and the pose B: the four points' signed
// volume changes sign, and at the coplanar instant of the linear path between the poses (regula falsi on the cubic)
// the vertex lies on the face, or the edges meet inside both.
fn ogcPairVol(ee: bool, X: array<vec3<f32>, 4>) -> f32 {
  if (ee) { return dot(cross(X[1] - X[0], X[3] - X[2]), X[2] - X[0]); }
  return dot(cross(X[2] - X[1], X[3] - X[1]), X[0] - X[1]);
}
fn ogcSweptCross(ee: bool, A: array<vec3<f32>, 4>, B: array<vec3<f32>, 4>) -> bool {
  let f0 = ogcPairVol(ee, A); let f1 = ogcPairVol(ee, B);
  if (!(f0 * f1 < 0.0)) { return false; }
  var lo = 0.0; var hi = 1.0; var flo = f0; var fhi = f1;
  var X: array<vec3<f32>, 4>;
  var t = f0 / (f0 - f1);
  for (var it = 0u; it < 4u; it++) {
    for (var i = 0u; i < 4u; i++) { X[i] = mix(A[i], B[i], t); }
    let ft = ogcPairVol(ee, X);
    if (ft == 0.0) { break; }
    if (ft * flo > 0.0) { lo = t; flo = ft; } else { hi = t; fhi = ft; }
    t = lo + (hi - lo) * flo / (flo - fhi);
  }
  for (var i = 0u; i < 4u; i++) { X[i] = mix(A[i], B[i], t); }
  if (ee) {
    let ss = ogcSegmentSegment(X[0], X[1], X[2], X[3]);
    let da = ogcSegmentSegment(A[0], A[1], A[2], A[3]).z; let db = ogcSegmentSegment(B[0], B[1], B[2], B[3]).z;
    return ss.x > 0.0 && ss.x < 1.0 && ss.y > 0.0 && ss.y < 1.0 && ss.z < 0.2 * max(da, db);
  }
  return ogcClosestTriangle(X[0], X[1], X[2], X[3]).feature == OGC_FACE;
}
` : ""}
fn ogcEntryLin(v: u32, xv: vec3<f32>, ent: vec4<u32>, params: vec4<f32>) -> OgcPairLin {
  if (ent.y == OGC_SOLID_Y) { return ogcSolidLin(v, xv, ent, params); }
  if (ent.y == OGC_BODY_Y) { return ogcBodyLin(v, xv, ent, params); }
  var ids: vec4<u32>;
  var w: vec4<f32>;
  var wl: vec4<f32>;
  var X: array<vec3<f32>, 4>;
  var Xl: array<vec3<f32>, 4>;
  var cloth = vec4<f32>(1.0);
  var vtCrossed = false; var isEE = false;
  let sampled = ent.w == 1u && (ent.y & OGC_EE_BIT) == 0u;
  // A hull-facet entry: vertex v against a facet of the samples, carrying mu lambda as a sample-facet entry does.
  let facet = ent.w == 2u && (ent.y & OGC_EE_BIT) == 0u;
  if (facet) {
    let feature = (ent.y >> 28u) & 7u;
    ids = vec4<u32>(ent.x, ogcFacetSamples(ent.y & OGC_ID_MASK));
    X[0] = select(ogcX(ids[0]), xv, ids[0] == v); Xl[0] = ogcXt(ids[0]);
    for (var i = 1u; i < 4u; i++) { X[i] = ogcSamplePos(ids[i]); Xl[i] = ogcSampleStart(ids[i]); }
    cloth = vec4<f32>(1.0, 0.0, 0.0, 0.0);
    ${OGC_PAIR_PENALTY ? "let clp = ogcClosestTriangle(X[0], X[1], X[2], X[3]); w = vec4<f32>(1.0, -clp.bary); vtCrossed = ogcSweptCross(false, Xl, X);" : "w = ogcVtWeights(feature, X[0], X[1], X[2], X[3]);"}
    wl = ogcVtWeights(feature, Xl[0], Xl[1], Xl[2], Xl[3]);
  } else if ((ent.y & OGC_EE_BIT) == 0u) {
    let feature = (ent.y >> 28u) & 7u;
    ids = vec4<u32>(ent.x, ogcTri(ent.y & OGC_ID_MASK));
    for (var i = 1u; i < 4u; i++) { X[i] = select(ogcX(ids[i]), xv, ids[i] == v); Xl[i] = ogcXt(ids[i]); }
    if (sampled) { X[0] = ogcSamplePos(ent.x); Xl[0] = ogcSampleStart(ent.x); cloth.x = 0.0; }
    else { X[0] = select(ogcX(ids[0]), xv, ids[0] == v); Xl[0] = ogcXt(ids[0]); }
    ${OGC_PAIR_PENALTY ? "let clp = ogcClosestTriangle(X[0], X[1], X[2], X[3]); w = vec4<f32>(1.0, -clp.bary); vtCrossed = ogcSweptCross(false, Xl, X);" : "w = ogcVtWeights(feature, X[0], X[1], X[2], X[3]);"}
    wl = ogcVtWeights(feature, Xl[0], Xl[1], Xl[2], Xl[3]);
  } else {
    let e0 = ogcEdgeVerts(ent.x); let e1 = ogcEdgeVerts(ent.y & OGC_ID_MASK);
    ids = vec4<u32>(e0, e1);
    for (var i = 0u; i < 4u; i++) { X[i] = select(ogcX(ids[i]), xv, ids[i] == v); Xl[i] = ogcXt(ids[i]); }
    let st = unpack2x16unorm(ent.w);
    w = vec4<f32>(1.0 - st.x, st.x, -(1.0 - st.y), -st.y);
    wl = w;
    ${OGC_PAIR_PENALTY ? `isEE = true; let ss = ogcSegmentSegment(X[0], X[1], X[2], X[3]);
    w = vec4<f32>(1.0 - ss.x, ss.x, -(1.0 - ss.y), -ss.y);
    ${EE_CLAMP_OFF ? "if (!(ss.x > 0.0 && ss.x < 1.0 && ss.y > 0.0 && ss.y < 1.0)) { return OgcPairLin(ids, vec4<f32>(0.0), vec4<f32>(0.0), 0.0, 0.0, vec3<f32>(0.0), OGC_Z3, OGC_Z3, 0.0); }" : ""}` : ""}
  }
  var gap = vec3<f32>(0.0);
  var wr = 0.0;
  var wrl = 0.0;
  for (var i = 0u; i < 4u; i++) {
    gap += w[i] * X[i];
    wr += select(0.0, w[i], ids[i] == v);
    wrl += select(0.0, wl[i], ids[i] == v);
  }
${OGC_PAIR_PENALTY ? `
  var glp = vec3<f32>(0.0);
  for (var i = 0u; i < 4u; i++) { glp += wl[i] * Xl[i]; }
  let nlp = ogcUnitOr(glp, vec3<f32>(0.0, 1.0, 0.0));
  let d = length(gap);
  let side = select(1.0, -1.0, ${PEN_UNSIGNED ? "false && " : ""}((isEE && ogcSweptCross(true, Xl, X)) || vtCrossed));
  var n = nlp;
  if (d > 0.0) { n = side * gap / d; }
  let act = ogcPairAct(side * d, params.x, params.y * ${PAIR_K});` : `  let d = length(gap);
  // Coincident primitives (d = 0) lie outside the barrier's domain, like phi <= 0 above: infinite
  // energy and no direction to push along. Detection fails a coincident pair explicitly (OGC_STATUS.coincident).
  // The infinity is built from a runtime word (ent.w & 0 is 0), as in ogcFieldEval: a constant one would not fold.
  if (!(d > 0.0)) { return OgcPairLin(ids, vec4<f32>(0.0), vec4<f32>(0.0), 0.0, 0.0, vec3<f32>(0.0), OGC_Z3, OGC_Z3, bitcast<f32>(0x7f800000u | (ent.w & 0u))); }
  let n = gap / d;
  let act = ogcActivation(d, params.x, params.y);`}
  var out = OgcPairLin(ids, cloth * w, cloth * wl, wr, wrl, -act.y * wr * n, act.z * mat3x3<f32>(n * n.x, n * n.y, n * n.z), OGC_Z3, act.x);
  // A sample-facet entry carries mu lambda with the solid's own mu; its sample's own
  // motion over the step is the solid's (none for a static one).
  let ml = select(params.z * bitcast<f32>(ent.z), bitcast<f32>(ent.z), sampled || facet);
  if (ml > 0.0) {
    var dx = vec3<f32>(0.0);
    var gl = vec3<f32>(0.0);
    for (var i = 0u; i < 4u; i++) { dx += wl[i] * (X[i] - Xl[i]); gl += wl[i] * Xl[i]; }
    ogcFriction(&out, ml, dx, ogcUnitOr(gl, n), params.w);
  }
  return out;
}

// One contact entry evaluated for vertex v placed at xv: its force, its diagonal Hessian block
// wr^2 Mn + wrl^2 Mf, its energy.
fn ogcEvalEntry(v: u32, xv: vec3<f32>, ent: vec4<u32>, params: vec4<f32>) -> OgcPairEval {
  let l = ogcEntryLin(v, xv, ent, params);
  ${PAIR_MAJ ? `// Diagonal majorant of the pair's coupled Hessian: (sum_i w_i a_i)^2 <= (sum_j |w_j|) sum_i |w_i| a_i^2.
  let sw = abs(l.wc.x) + abs(l.wc.y) + abs(l.wc.z) + abs(l.wc.w); let swl = abs(l.wlc.x) + abs(l.wlc.y) + abs(l.wlc.z) + abs(l.wlc.w);
  return OgcPairEval(l.f, (max(sw, abs(l.wr)) * abs(l.wr)) * l.Mn + (max(swl, abs(l.wrl)) * abs(l.wrl)) * l.Mf, l.e);` : "return OgcPairEval(l.f, (l.wr * l.wr) * l.Mn + (l.wrl * l.wrl) * l.Mf, l.e);"}
}

fn ogcContactCount(v: u32) -> u32 {
  let header = ogcContacts[0];
  return min(ogcContacts[header.z + (v >> 2u)][v & 3u], header.y);
}

fn ogcVertexContactLanes(v: u32, xv: vec3<f32>, first: u32, stride: u32, f: ptr<function, vec3<f32>>, H: ptr<function, mat3x3<f32>>) -> f32 {
  let header = ogcContacts[0];
  let params = bitcast<vec4<f32>>(ogcContacts[1]);
  let count = min(ogcContacts[header.z + (v >> 2u)][v & 3u], header.y);
  let base = header.w + v * header.y;
  var e = 0.0;
  for (var i = first; i < count; i += stride) {
    let r = ogcEvalEntry(v, xv, ogcContacts[base + i], params);
    *f += r.f; *H += r.h; e += r.e;
  }
  return e;
}

fn ogcVertexContactEnergyLanes(v: u32, xv: vec3<f32>, first: u32, stride: u32) -> f32 {
  let header = ogcContacts[0];
  let params = bitcast<vec4<f32>>(ogcContacts[1]);
  let count = min(ogcContacts[header.z + (v >> 2u)][v & 3u], header.y);
  let base = header.w + v * header.y;
  var e = 0.0;
  for (var i = first; i < count; i += stride) { e += ogcEvalEntry(v, xv, ogcContacts[base + i], params).e; }
  return e;
}

fn ogcAccumulateVertexContact(v: u32, xv: vec3<f32>, f: ptr<function, vec3<f32>>, H: ptr<function, mat3x3<f32>>) {
  _ = ogcVertexContactLanes(v, xv, 0u, 1u, f, H);
}

fn ogcVertexContactEnergy(v: u32, xv: vec3<f32>) -> f32 { return ogcVertexContactEnergyLanes(v, xv, 0u, 1u); }
${options.newton ? OGC_NEWTON_BLOCK_WGSL : ""}${energyDeltas ? OGC_ENERGY_DELTAS_WGSL : ""}`;
}

/**
 * The global (Newton) forms over the same per-vertex entry lists. Every pair sits in the
 * list of each vertex it weighs on (VT: the vertex and its closest feature's vertices; EE:
 * both edges' vertices, one copy per edge; a field entry: its vertex; sample-face: the
 * face's feature vertices), so each is a gather: no scatter, no atomics.
 *   ogcVertexContactHvLanes(v, first, stride) -> vec3   (H p)_v = sum w_v Mn (sum_j w_j p_j)
 *       + wl_v Mf (sum_j wl_j p_j),
 *       with p = ogcDir (host accessor; a solid's sample reads none), linearized at ogcX
 *   ogcContactEnergyOwnedLanes(v, first, stride) -> f32 the energy of the entries v owns, at
 *       ogcX: summed over all vertices, every pair once
 */
const OGC_NEWTON_BLOCK_WGSL = /* wgsl */`
// The one holder of each pair that counts its energy: a field entry's vertex, a VT pair's
// vertex, a sample-face pair's least feature vertex, an EE pair's lower edge's first vertex.
fn ogcEntryOwned(v: u32, ent: vec4<u32>) -> bool {
  if (ent.y == OGC_SOLID_Y || ent.y == OGC_BODY_Y) { return true; }
  if ((ent.y & OGC_EE_BIT) != 0u) { return ent.x < (ent.y & OGC_ID_MASK) && v == ogcEdgeVerts(ent.x).x; }
  if (ent.w != 1u) { return v == ent.x; }
  let tri = ogcTri(ent.y & OGC_ID_MASK);
  let feature = (ent.y >> 28u) & 7u;
  if (feature < 3u) { return v == tri[feature]; }
  if (feature < OGC_FACE) { let i = feature - 3u; return v == min(tri[i], tri[(i + 1u) % 3u]); }
  return v == min(min(tri.x, tri.y), tri.z);
}

fn ogcVertexContactHvLanes(v: u32, first: u32, stride: u32) -> vec3<f32> {
  let header = ogcContacts[0];
  let params = bitcast<vec4<f32>>(ogcContacts[1]);
  let count = min(ogcContacts[header.z + (v >> 2u)][v & 3u], header.y);
  let base = header.w + v * header.y;
  let xv = ogcX(v);
  var out = vec3<f32>(0.0);
  // The entries' linearisation cached for this Newton iteration (OGC_HV_CACHE_WGSL): active entries only.
  let cb = ogcContacts[12].w;
  if (cb != 0u) {
    let hb = cb + v * ${1 + 8 * OGC_HV_CACHE};
    let h = ogcContacts[hb];
    ${PAIR_DIAG ? `if (true) {
      // The pairs' diagonal majorant alone (no coupling): one block per vertex.
      let s0 = bitcast<vec4<f32>>(ogcContacts[hb + 1u]); let s1 = bitcast<vec4<f32>>(ogcContacts[hb + 2u]); let s2 = bitcast<vec4<f32>>(ogcContacts[hb + 3u]);
      return mat3x3<f32>(s0.xyz, s1.xyz, s2.xyz) * ogcDir(v);
    }` : ""}
    if (h.y == 0u) {
      for (var i = first; i < h.x; i += stride) {
        let b = hb + 1u + 8u * i;
        let ids = ogcContacts[b]; let wc = bitcast<vec4<f32>>(ogcContacts[b + 1u]); let wlc = bitcast<vec4<f32>>(ogcContacts[b + 2u]);
        let c0 = bitcast<vec4<f32>>(ogcContacts[b + 3u]); let c1 = bitcast<vec4<f32>>(ogcContacts[b + 4u]); let c2 = bitcast<vec4<f32>>(ogcContacts[b + 5u]);
        let c3 = bitcast<vec4<f32>>(ogcContacts[b + 6u]); let c4 = bitcast<vec4<f32>>(ogcContacts[b + 7u]);
        var q = vec3<f32>(0.0); var ql = vec3<f32>(0.0);
        for (var k = 0u; k < 4u; k++) {
          if (wc[k] != 0.0 || wlc[k] != 0.0) { let p = ogcDir(ids[k]); q += wc[k] * p; ql += wlc[k] * p; }
        }
        out += mat3x3<f32>(c0.xyz, vec3<f32>(c0.w, c1.xy), vec3<f32>(c1.zw, c2.x)) * q + mat3x3<f32>(c2.yzw, c3.xyz, vec3<f32>(c3.w, c4.xy)) * ql;
      }
      return out;
    }
  }
  for (var i = first; i < count; i += stride) {
    let l = ogcEntryLin(v, xv, ogcContacts[base + i], params);
    var q = vec3<f32>(0.0); var ql = vec3<f32>(0.0);
    for (var k = 0u; k < 4u; k++) {
      if (l.wc[k] != 0.0 || l.wlc[k] != 0.0) { let p = ogcDir(l.ids[k]); q += l.wc[k] * p; ql += l.wlc[k] * p; }
    }
    out += l.wr * (l.Mn * q) + l.wrl * (l.Mf * ql);
  }
  return out;
}

fn ogcContactEnergyOwnedLanes(v: u32, first: u32, stride: u32) -> f32 {
  let header = ogcContacts[0];
  let params = bitcast<vec4<f32>>(ogcContacts[1]);
  let count = min(ogcContacts[header.z + (v >> 2u)][v & 3u], header.y);
  let base = header.w + v * header.y;
  let xv = ogcX(v);
  var e = 0.0;
  for (var i = first; i < count; i += stride) {
    let ent = ogcContacts[base + i];
    if (ogcEntryOwned(v, ent)) { e += ogcEvalEntry(v, xv, ent, params).e; }
  }
  return e;
}
`;

/**
 * newton.contactEnergyDifference 'move' (C1's line search): each owned entry's energy change at every trial, formed
 * from the trial moves m_i(k) (the host's ogcMove(i, k), x(k) = ogcXBase(i) + m_i(k)) instead of as the difference of
 * two absolute energies, whose f32 rounding (an ulp of E, of the field coordinates, of the 0.5 m positions) swamps
 * the change of a short trial. Per kind, in exact arithmetic the same change as ogcEntryLin's energy at x(k) less its
 * energy at x:
 *   field (static, moving)   phi's change along the move in the field's cell coordinates u = (x - lo) / h, fixed once
 *                            at the base (the moving solid's in its body frame: R1^T m), the trilinear difference
 *                            within each cell the path crosses as a telescoping product difference (each factor's
 *                            change is +-du exactly), and the band's jump where the path enters or leaves an unstored brick;
 *   pairs (VT, sample-face, hull facet, EE)   the gap in coordinates relative to an anchor vertex's base, so its
 *                            rounding is the pair's extent's, not the scene's; the weights' change through the feature's
 *                            free parameters (ogcPairWeightShift); |g| changes by dg (2 g0 + dg) / (|g0| + |g1|);
 *   barrier                  b(d0 + dd) - b(d0) in difference form: the quadratic stage -dd (2 r - d0 - d1) k / 2,
 *                            the log stage -k2 log1p(dd / d0) (a series below |x| 1/4), split at tau = r / 2 and r;
 *   friction                 the slip u0 + T m (the lagged T, weights and normal are x-independent), |u| changing by
 *                            du (2 u0 + du) / (|u0| + |u1|), f0's change in the same split form at eps.
 * A trial outside the barrier's domain (phi or d not above 0) is +infinity; a base outside it, NaN (as the absolute
 * difference inf - inf).
 *   ogcContactEnergyDeltasOwnedLanes(v, first, stride) -> array<vec2<f32>, OGC_NEWTON_TRIALS>
 *       per trial k (dE_k, |E0| + |E0 + dE_k|): the change of the energy of the entries v owns (ogcEntryOwned) over
 *       entries first, first + stride, ... and the absolute difference's rounding floor
 */
const OGC_ENERGY_DELTAS_WGSL = /* wgsl */`
fn ogcInfAt(word: u32) -> f32 { return bitcast<f32>(0x7f800000u | (word & 0u)); }
// log(1 + x): 2 atanh(x / (2 + x)) as a series where |x| < 1/4 (|s| < 1/7: 8 terms reach f32), else log.
fn ogcLog1p(x: f32) -> f32 {
  if (abs(x) >= 0.25) { return log(1.0 + x); }
  let s = x / (2.0 + x); let s2 = s * s;
  var t = 1.0 / 15.0;
  t = 1.0 / 13.0 + s2 * t; t = 1.0 / 11.0 + s2 * t; t = 1.0 / 9.0 + s2 * t; t = 1.0 / 7.0 + s2 * t;
  t = 1.0 / 5.0 + s2 * t; t = 1.0 / 3.0 + s2 * t; t = 1.0 + s2 * t;
  return 2.0 * s * t;
}
// b(d0 + dd) - b(d0), OGC's two-stage activation (ogcActivation), with d1 = d0 + dd > 0 and d0 > 0.
fn ogcActivationDelta(d0: f32, dd: f32, r: f32, k: f32) -> f32 {
  let d1 = d0 + dd;
  let tau = 0.5 * r;
  // The quadratic stage over [tau, r]: the clamped ends, the move itself where neither end is clamped.
  let a = clamp(d0, tau, r); let b = clamp(d1, tau, r);
  let qd = select(b - a, dd, a == d0 && b == d1);
  var e = -0.5 * k * qd * (2.0 * r - a - b);
  // The log stage below tau.
  let la = min(d0, tau); let lb = min(d1, tau);
  let ld = select(lb - la, dd, la == d0 && lb == d1);
  if (ld != 0.0) { e -= k * tau * (r - tau) * ogcLog1p(ld / la); }
  return e;
}
// f0(y0 + dy) - f0(y0) (ogcFrictionF0), split at eps likewise.
fn ogcFrictionF0Delta(y0: f32, dy: f32, eps: f32) -> f32 {
  let y1 = y0 + dy;
  let a = min(y0, eps); let b = min(y1, eps);
  let ld = select(b - a, dy, a == y0 && b == y1);
  var e = ld * ((a + b) / eps - (a * a + a * b + b * b) / (3.0 * eps * eps));
  let ua = max(y0, eps); let ub = max(y1, eps);
  e += select(ub - ua, dy, ua == y0 && ub == y1);
  return e;
}
// |u0 + du| - |u0|, both lengths known.
fn ogcLengthDelta(u0: vec3<f32>, du: vec3<f32>, l0: f32, l1: f32) -> f32 {
  let s = l0 + l1;
  if (!(s > 0.0)) { return 0.0; }
  return dot(du, 2.0 * u0 + du) / s;
}
// The brick holding global cell c (all eight of its nodes: a brick's 9^3 nodes span its 8^3 cells), or OGC_NONE.
fn ogcSolidCellRec(h: OgcSolidHeader, c: vec3<i32>) -> u32 { return ogcSolidBrick(h, c >> vec3<u32>(3u)); }
// phi at cell-local t in cell c, as ogcSolidSample reads it: trilinear in its brick, the band where none is stored.
fn ogcSolidCellValue(h: OgcSolidHeader, rec: u32, c: vec3<i32>, t: vec3<f32>) -> f32 {
  if (rec == OGC_NONE) { return h.band; }
  let ci = vec3<u32>(c - 8 * (c >> vec3<u32>(3u)));
  var e = 0.0;
  for (var j = 0u; j < 8u; j++) {
    let b = vec3<u32>(j & 1u, (j >> 1u) & 1u, j >> 2u);
    let w = mix(1.0 - t, t, vec3<f32>(b));
    e += ogcSolidNode(rec, ci + b) * w.x * w.y * w.z;
  }
  return e;
}
// The trilinear phi's change within cell c from t0 to t0 + dt (cell-local coordinates), as a telescoping product
// difference: per corner, w'x w'y w'z - wx wy wz = dwx w'y w'z + wx dwy w'z + wx wy dwz, each dw = +-dt exactly.
// None where no brick is stored (the band is constant).
fn ogcSolidCellDelta(h: OgcSolidHeader, rec: u32, c: vec3<i32>, t0: vec3<f32>, dt: vec3<f32>) -> f32 {
  if (rec == OGC_NONE) { return 0.0; }
  let ci = vec3<u32>(c - 8 * (c >> vec3<u32>(3u)));
  let t1 = t0 + dt;
  var e = 0.0;
  for (var j = 0u; j < 8u; j++) {
    let b = vec3<u32>(j & 1u, (j >> 1u) & 1u, j >> 2u);
    let bf = vec3<f32>(b);
    let w0 = mix(1.0 - t0, t0, bf); let w1 = mix(1.0 - t1, t1, bf);
    let dw = (2.0 * bf - 1.0) * dt;
    e += ogcSolidNode(rec, ci + b) * (dw.x * w1.y * w1.z + w0.x * dw.y * w1.z + w0.x * w0.y * dw.z);
  }
  return e;
}
// phi(q0 + dq) - phi(q0) in the field's cell coordinates q (q0 = (p - lo) / h at the base), segment by segment over
// every cell the straight path crosses. Stored bricks share their face nodes, so the segments telescope; where the
// path enters or leaves a brick that is not stored (the field reads band there) the jump at the crossing is added.
fn ogcSolidPhiDelta(h: OgcSolidHeader, q0: vec3<f32>, dq: vec3<f32>) -> f32 {
  var c = vec3<i32>(floor(q0));
  let c1 = vec3<i32>(floor(q0 + dq));
  let crossings = u32(abs(c1.x - c.x) + abs(c1.y - c.y) + abs(c1.z - c.z));
  let st = vec3<i32>(sign(dq));
  var rec = ogcSolidCellRec(h, c);
  var lam = 0.0;
  var e = 0.0;
  for (var s = 0u; s <= crossings; s++) {
    // Where the path leaves cell c along each axis (1: it ends in c).
    var next = vec3<f32>(1.0);
    for (var a = 0u; a < 3u; a++) {
      if (st[a] > 0) { next[a] = min(1.0, (f32(c[a] + 1) - q0[a]) / dq[a]); }
      else if (st[a] < 0) { next[a] = min(1.0, (f32(c[a]) - q0[a]) / dq[a]); }
    }
    var ln = min(min(next.x, next.y), next.z);
    if (s == crossings) { ln = 1.0; }
    let t0 = select(q0 + lam * dq, q0, lam == 0.0) - vec3<f32>(c);
    e += ogcSolidCellDelta(h, rec, c, t0, select((ln - lam) * dq, dq, lam == 0.0 && ln == 1.0));
    if (s == crossings) { break; }
    // Step into the next cell along the axis that leaves first (one axis per crossing).
    var ax = 0u;
    if (next.y < next[ax]) { ax = 1u; }
    if (next.z < next[ax]) { ax = 2u; }
    let cOld = c;
    c[ax] += st[ax];
    var recNew = rec;
    if (any((c >> vec3<u32>(3u)) != (cOld >> vec3<u32>(3u)))) { recNew = ogcSolidCellRec(h, c); }
    if ((rec == OGC_NONE) != (recNew == OGC_NONE)) {
      let at = q0 + ln * dq;
      var tOld = at - vec3<f32>(cOld); var tNew = at - vec3<f32>(c);
      tOld[ax] = select(0.0, 1.0, st[ax] > 0); tNew[ax] = select(1.0, 0.0, st[ax] > 0);
      e += ogcSolidCellValue(h, recNew, c, tNew) - ogcSolidCellValue(h, rec, cOld, tOld);
    }
    rec = recNew;
    lam = ln;
  }
  return e;
}
// One field entry's base (phi0 at the base, the solid's sample header and the base point in its cell coordinates).
struct OgcFieldBase { h: OgcSolidHeader, q0: vec3<f32>, phi0: f32, R: mat3x3<f32>, u0: vec3<f32>, nl: vec3<f32>, y0: f32, ml: f32 }
fn ogcFieldBaseOf(v: u32, ent: vec4<u32>) -> OgcFieldBase {
  let xb = ogcXBase(v);
  var h: OgcSolidHeader; var p: vec3<f32>; var R = OGC_I3; var dx: vec3<f32>; var nl = vec3<f32>(0.0);
  let ml = bitcast<f32>(ent.z);
  if (ent.y == OGC_SOLID_Y) {
    h = ogcSolidHeader(); p = xb;
    let xt = ogcXt(v);
    dx = xb - xt;
    if (ml > 0.0) { nl = ogcUnitOr(ogcSolidSample(h, xt).grad, ogcUnitOr(ogcSolidSample(h, xb).grad, vec3<f32>(0.0))); }
  } else {
    let p1 = ogcPose(1u);
    h = ogcSolidHeaderAt(ogcBodyBase()); p = ogcToBody(p1, xb); R = p1.R;
    let yt = ogcToBody(ogcPose(0u), ogcXt(v));
    dx = xb - ogcToWorld(p1, yt);
    if (ml > 0.0) { nl = p1.R * ogcUnitOr(ogcSolidSample(h, yt).grad, ogcUnitOr(ogcSolidSample(h, p).grad, vec3<f32>(0.0))); }
  }
  let u0 = dx - nl * dot(nl, dx);
  return OgcFieldBase(h, (p - h.origin) / h.cell, ogcSolidSample(h, p).phi, R, u0, nl, length(u0), ml);
}
// A pair entry's base: its ids, the recorded feature, its points relative to the anchor (the first cloth vertex's
// base), the lagged weights' slip and normal.
struct OgcPairBase { ids: vec4<u32>, kind: u32, feature: u32, st: vec2<f32>, R0: array<vec3<f32>, 4>, cloth: vec4<f32>, wl: vec4<f32>, u0: vec3<f32>, nl: vec3<f32>, y0: f32, ml: f32, sl: f32, Rl: array<vec3<f32>, 4> }
${OGC_PAIR_PENALTY ? `// The pair penalty's side (only its energy deltas call it; ogcSweptCross exists only with the pair penalty).
fn ogcPenSide(kind: u32, Rl: array<vec3<f32>, 4>, X: array<vec3<f32>, 4>) -> f32 {
  ${PEN_UNSIGNED ? "if (true) { return 1.0; }" : ""}
  return select(1.0, -1.0, ogcSweptCross(kind == 3u, Rl, X));
}` : ""}
// kind: 0 VT (cloth vertex, cloth face), 1 sample-face, 2 hull facet, 3 EE.
fn ogcPairWeights(b: OgcPairBase, X: array<vec3<f32>, 4>) -> vec4<f32> {
  ${OGC_PAIR_PENALTY ? `if (b.kind == 3u) { let ss = ogcSegmentSegment(X[0], X[1], X[2], X[3]); return vec4<f32>(1.0 - ss.x, ss.x, -(1.0 - ss.y), -ss.y); }
  return vec4<f32>(1.0, -ogcClosestTriangle(X[0], X[1], X[2], X[3]).bary);` : `if (b.kind == 3u) { return vec4<f32>(1.0 - b.st.x, b.st.x, -(1.0 - b.st.y), -b.st.y); }
  return ogcVtWeights(b.feature, X[0], X[1], X[2], X[3]);`}
}
// The closest point's free parameters on the recorded feature of face (a, b, c) for point p (ogcVtWeights' own): an
// edge's s (x), the face's barycentrics (bv, bw); none for a vertex feature.
fn ogcVtBary(feature: u32, p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> vec2<f32> {
  var X = array<vec3<f32>, 3>(a, b, c);
  if (feature < 3u) { return vec2<f32>(0.0); }
  if (feature < OGC_FACE) {
    let i = feature - 3u; let j = (i + 1u) % 3u;
    let dir = X[j] - X[i];
    return vec2<f32>(dot(p - X[i], dir) / dot(dir, dir), 0.0);
  }
  let v0 = b - a; let v1 = c - a; let v2 = p - a;
  let d00 = dot(v0, v0); let d01 = dot(v0, v1); let d11 = dot(v1, v1);
  let d20 = dot(v2, v0); let d21 = dot(v2, v1);
  let den = d00 * d11 - d01 * d01;
  return vec2<f32>((d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den);
}
// sum_i (w1_i - w0_i) R0_i, the gap's change from the weights' own change, formed from the change of the feature's free
// parameters along the feature's in-plane differences (an edge: ds (R_i - R_j); the face: dbv (R_a - R_b) + dbw (R_a - R_c)),
// so the weights' f32 rounding, which need not sum to the exact -1, cannot put d0 times an ulp into the normal change.
fn ogcPairWeightShift(b: OgcPairBase, R1: array<vec3<f32>, 4>) -> vec3<f32> {
  ${OGC_PAIR_PENALTY ? `{ let wa = ogcPairWeights(b, b.R0); let wb = ogcPairWeights(b, R1); var sh = vec3<f32>(0.0); for (var j = 0u; j < 4u; j++) { sh += (wb[j] - wa[j]) * b.R0[j]; } return sh; }` : ""}
  if (b.kind == 3u || b.feature < 3u) { return vec3<f32>(0.0); }
  let q0 = ogcVtBary(b.feature, b.R0[0], b.R0[1], b.R0[2], b.R0[3]);
  let q1 = ogcVtBary(b.feature, R1[0], R1[1], R1[2], R1[3]);
  let dq = q1 - q0;
  if (b.feature < OGC_FACE) { let i = b.feature - 3u; let j = (i + 1u) % 3u; return dq.x * (b.R0[1u + i] - b.R0[1u + j]); }
  return dq.x * (b.R0[1] - b.R0[2]) + dq.y * (b.R0[1] - b.R0[3]);
}
fn ogcPairBaseOf(ent: vec4<u32>, params: vec4<f32>) -> OgcPairBase {
  var b: OgcPairBase;
  var Xb: array<vec3<f32>, 4>;
  var Xl: array<vec3<f32>, 4>;
  b.feature = (ent.y >> 28u) & 7u;
  b.cloth = vec4<f32>(1.0);
  b.st = vec2<f32>(0.0);
  let sampled = ent.w == 1u && (ent.y & OGC_EE_BIT) == 0u;
  let facet = ent.w == 2u && (ent.y & OGC_EE_BIT) == 0u;
  if (facet) {
    b.kind = 2u; b.ids = vec4<u32>(ent.x, ogcFacetSamples(ent.y & OGC_ID_MASK)); b.cloth = vec4<f32>(1.0, 0.0, 0.0, 0.0);
    Xb[0] = ogcXBase(b.ids[0]); Xl[0] = ogcXt(b.ids[0]);
    for (var i = 1u; i < 4u; i++) { Xb[i] = ogcSamplePos(b.ids[i]); Xl[i] = ogcSampleStart(b.ids[i]); }
  } else if ((ent.y & OGC_EE_BIT) == 0u) {
    b.kind = select(0u, 1u, sampled); b.ids = vec4<u32>(ent.x, ogcTri(ent.y & OGC_ID_MASK));
    for (var i = 1u; i < 4u; i++) { Xb[i] = ogcXBase(b.ids[i]); Xl[i] = ogcXt(b.ids[i]); }
    if (sampled) { Xb[0] = ogcSamplePos(ent.x); Xl[0] = ogcSampleStart(ent.x); b.cloth.x = 0.0; }
    else { Xb[0] = ogcXBase(ent.x); Xl[0] = ogcXt(ent.x); }
  } else {
    b.kind = 3u; b.ids = vec4<u32>(ogcEdgeVerts(ent.x), ogcEdgeVerts(ent.y & OGC_ID_MASK));
    for (var i = 0u; i < 4u; i++) { Xb[i] = ogcXBase(b.ids[i]); Xl[i] = ogcXt(b.ids[i]); }
    b.st = unpack2x16unorm(ent.w);
  }
  // The anchor: the first cloth point's base (a sample-face pair's first face vertex).
  let A = Xb[select(0u, 1u, b.kind == 1u)];
  for (var i = 0u; i < 4u; i++) { b.R0[i] = Xb[i] - A; }
  // The lagged slip (x-independent weights wl and normal at the step start) at the base.
  let w0 = ogcPairWeights(b, b.R0);
  var g0 = vec3<f32>(0.0);
  for (var i = 0u; i < 4u; i++) { g0 += w0[i] * b.R0[i]; }
  b.wl = select(ogcVtWeights(b.feature, Xl[0], Xl[1], Xl[2], Xl[3]), ${OGC_PAIR_PENALTY ? "vec4<f32>(1.0 - b.st.x, b.st.x, -(1.0 - b.st.y), -b.st.y)" : "w0"}, b.kind == 3u);
  b.ml = select(params.z * bitcast<f32>(ent.z), bitcast<f32>(ent.z), sampled || facet);
  var dx = vec3<f32>(0.0); var gl = vec3<f32>(0.0);
  for (var i = 0u; i < 4u; i++) { dx += b.wl[i] * (Xb[i] - Xl[i]); gl += b.wl[i] * Xl[i]; }
  b.nl = ogcUnitOr(gl, ogcUnitOr(g0, vec3<f32>(0.0)));
  b.u0 = dx - b.nl * dot(b.nl, dx);
  b.y0 = length(b.u0);
  b.sl = dot(cross(Xl[2] - Xl[1], Xl[3] - Xl[1]), Xl[0] - Xl[1]);
  let Al = Xl[select(0u, 1u, b.kind == 1u)];
  for (var i = 0u; i < 4u; i++) { b.Rl[i] = Xl[i] - Al; }
  return b;
}
fn ogcContactEnergyDeltasOwnedLanes(v: u32, first: u32, stride: u32) -> array<vec2<f32>, OGC_NEWTON_TRIALS> {
  let header = ogcContacts[0];
  let params = bitcast<vec4<f32>>(ogcContacts[1]);
  let count = min(ogcContacts[header.z + (v >> 2u)][v & 3u], header.y);
  let base = header.w + v * header.y;
  let N = header.x;
  var dE = array<f32, OGC_NEWTON_TRIALS>();
  var E0 = 0.0;
  for (var i = first; i < count; i += stride) {
    let ent = ogcContacts[base + i];
    if (!ogcEntryOwned(v, ent)) { continue; }
    if (ent.y == OGC_SOLID_Y || ent.y == OGC_BODY_Y) {
      let f = ogcFieldBaseOf(v, ent);
      let ok0 = ${OGC_SOLID_PENALTY ? "true" : "f.phi0 > 0.0"};
      let e0 = select(ogcInfAt(ent.w), ogcSolidAct(f.phi0, params.x, params.y).x, ok0) + select(0.0, f.ml * ogcFrictionF0(f.y0, params.w), f.ml > 0.0);
      E0 += e0;
      for (var k = 0u; k < OGC_NEWTON_TRIALS; k++) {
        let m = ogcMove(v, k);
        let dphi = ogcSolidPhiDelta(f.h, f.q0, (transpose(f.R) * m) / f.h.cell);
        var de: f32;
        if (!ok0) { de = e0 - e0; }
        else if (${OGC_SOLID_PENALTY ? "false" : "!(f.phi0 + dphi > 0.0)"}) { de = ogcInfAt(ent.w); }
        else { ${OGC_SOLID_PENALTY ? "let pa = min(f.phi0, params.x); let pb = min(f.phi0 + dphi, params.x); de = 0.5 * params.y * (pa - pb) * (2.0 * params.x - pa - pb);" : "de = ogcActivationDelta(f.phi0, dphi, params.x, params.y);"} }
        if (f.ml > 0.0) {
          let du = m - f.nl * dot(f.nl, m);
          let y1 = length(f.u0 + du);
          de += f.ml * ogcFrictionF0Delta(f.y0, ogcLengthDelta(f.u0, du, f.y0, y1), params.w);
        }
        dE[k] += de;
      }
      continue;
    }
    let b = ogcPairBaseOf(ent, params);
    let w0 = ogcPairWeights(b, b.R0);
    var g0 = vec3<f32>(0.0);
    for (var j = 0u; j < 4u; j++) { g0 += w0[j] * b.R0[j]; }
    ${OGC_PAIR_PENALTY ? "let off0 = ${EE_CLAMP_OFF} && b.kind == 3u && !(w0.y > 0.0 && w0.y < 1.0 && w0.w < 0.0 && w0.w > -1.0); let d0 = select(ogcPenSide(b.kind, b.Rl, b.R0) * length(g0), 1.0e30, off0);" : "let d0 = length(g0);"}
    let ok0 = ${OGC_PAIR_PENALTY ? "true" : "d0 > 0.0"};
    let e0 = select(ogcInfAt(ent.w), ${OGC_PAIR_PENALTY ? "ogcSolidAct" : "ogcActivation"}(d0, params.x, params.y).x, ok0) + select(0.0, b.ml * ogcFrictionF0(b.y0, params.w), b.ml > 0.0);
    E0 += e0;
    for (var k = 0u; k < OGC_NEWTON_TRIALS; k++) {
      var M: array<vec3<f32>, 4>;
      var R1: array<vec3<f32>, 4>;
      for (var j = 0u; j < 4u; j++) {
        M[j] = select(vec3<f32>(0.0), ogcMove(b.ids[j], k), b.cloth[j] != 0.0 && b.ids[j] < N);
      }
      // Relative to the anchor's own move: the anchor stays at the origin.
      let mA = M[select(0u, 1u, b.kind == 1u)];
      for (var j = 0u; j < 4u; j++) { R1[j] = b.R0[j] + (M[j] - mA); }
      let w1 = ogcPairWeights(b, R1);
      var dg = ogcPairWeightShift(b, R1);
      for (var j = 0u; j < 4u; j++) { dg += w1[j] * (M[j] - mA); }
${OGC_PAIR_PENALTY ? `
      let off1 = ${EE_CLAMP_OFF} && b.kind == 3u && !(w1.y > 0.0 && w1.y < 1.0 && w1.w < 0.0 && w1.w > -1.0);
      let d1 = select(ogcPenSide(b.kind, b.Rl, R1) * length(g0 + dg), 1.0e30, off1);
      var de = ogcPairAct(d1, params.x, params.y * ${PAIR_K}).x - ogcPairAct(d0, params.x, params.y * ${PAIR_K}).x;` : `      let d1 = length(g0 + dg);
      var de: f32;
      if (!ok0) { de = e0 - e0; }
      else if (!(d1 > 0.0)) { de = ogcInfAt(ent.w); }
      else { de = ogcActivationDelta(d0, ogcLengthDelta(g0, dg, d0, d1), params.x, params.y); }`}
      if (b.ml > 0.0) {
        var dx = vec3<f32>(0.0);
        for (var j = 0u; j < 4u; j++) { dx += b.wl[j] * M[j]; }
        let du = dx - b.nl * dot(b.nl, dx);
        let y1 = length(b.u0 + du);
        de += b.ml * ogcFrictionF0Delta(b.y0, ogcLengthDelta(b.u0, du, b.y0, y1), params.w);
      }
      dE[k] += de;
    }
  }
  var out: array<vec2<f32>, OGC_NEWTON_TRIALS>;
  for (var k = 0u; k < OGC_NEWTON_TRIALS; k++) { out[k] = vec2<f32>(dE[k], abs(E0) + abs(E0 + dE[k])); }
  return out;
}
`;
