import { RIGID_BODY_CUT_ATLAS_WIDTH } from '../core/solid-cuts';
import { clothContactFieldWGSL } from './contact-field-wgsl';
/**
 * The cloth's external terms (ClothGPUSolverOptions.external): per-vertex energies the Newton solve takes like its
 * pins, coupling one cloth document to moving frames and to the water around it. All are global terms of the step's
 * objective G(x) (gradient, a PSD Hessian block on the vertex's diagonal, and the exact energy difference in the line
 * search), so they are implicit in the cloth, in the one step a frame (no substeps):
 *
 * - attachment: vertex v held to a point fixed in a moving frame (a rigid body), E = (k/2)|x - (R a + p)|^2 with
 *   k = weight x the vertex's reference stiffness (m/h~^2 + elastic, the mouse grab's scale) and a the vertex in the
 *   frame's coordinates, taken on the GPU from the live pose at the frame's start pose when the attachment begins
 *   (extBegin; a new attachment starts at zero stretch);
 * - body contact: a penalty E = (kc/2)(r - d)^2 while the signed distance d of x to a frame's shape (an analytic
 *   sphere, capsule, cylinder or box, or a sampled-volume body's cloth contact field: the C2 true distance to the
 *   collision surface the fluid's grid samples, contact-field.ts) less its solid box cuts is under the cloth's contact
 *   radius r, valid through penetration (no barrier: the frame is another solver's body, so no filter bounds the cloth
 *   against it), with Gauss-Newton Hessian kc n n^T, n = grad d (a sampled body's: the field's raw gradient, so force
 *   and energy agree in the line search; the omitted curvature term -kc pen grad^2 d is bounded by kc r |grad^2 d|).
 *   The same penalty holds each triangle's face points (extFaceWeights: its barycentric lattice of step 1/3 less the
 *   corners, the edge points at half weight since the edge's other face holds the other half), at x_p = sum w_i x_i:
 *   their gradient reaches the corners by w_i, their Gauss-Newton blocks are kc mu w_i w_j n n^T (the diagonal here,
 *   the rest through nwAssembleRow's face slots, extFaceBlocks), and the corner-0 vertex owns a face's energy, body
 *   sums and reaction. On the vertices alone a body rounder than the mesh sat between them, the faces inside it (Duck
 *   Net's 3 cm duck bottom on the net's 4 cm cells: 2 cm), and a sideways carry pushed it through the sheet in 3 steps;
 * - body friction: IPC's lagged friction on that contact, the model the scene's solids take (ogcFriction), lumped at
 *   the vertices: at the step start (extFrictionLag) each vertex's normal force lambda against a frame (its own
 *   point's kc pen and its faces' points' shares mu w_v kc pen, at the frame's start pose) and their lambda-weighted
 *   normal n are frozen with the vertex's position y in the body's coordinates; over the step
 *   D = mu lambda f0(|u|), u = T (x - (c + R y)), T = I - n n^T the slip against the body's material point that sat
 *   at the vertex when the step began, with the gradient mu lambda f1(|u|)/|u| u and the PSD Hessian
 *   mu lambda f1/|u| T (eps = eps_v dt). mu is the frame's (the body's own coefficient, as the cloth on the scene's
 *   moving solid). A dynamic body takes it in its joint blocks like the penalty (its point c + R y: Jacobian
 *   [I, -[R y]x]), so the friction's reaction is the body's and the pair conserves momentum;
 * - drag: netting's quadratic drag on the relative velocity w = v - u (Loland), normal and tangential to the sheet,
 *   f = -c_n |w_n| w_n - c_t |w_t| w_t with c = rho_w C A_v / 2 x the wet fraction, from the convex dissipation
 *   potential h~ (c_n |w_n|^3 + c_t |w_t|^3) / 3 in x (v = (x - x^) / h~, the step's own velocity; the normal frozen at
 *   the step start, the fluid velocity u and the wet fraction sampled at the step start: lane N's fluid sampler);
 * - buoyancy: the displaced water's weight rho_w g m_v / rho_material x the wet fraction, a constant force in the step.
 *
 * Frames are the poses of rigid bodies over the step (start and end; the end pose starts as the body's own prediction,
 * its velocity over dt, since the body integrates after the cloth). A dynamic body (a frame with mass) is six more
 * unknowns of the same Newton step: its objective is its inertia (M/dt^2 about the prediction) plus the attachment and
 * contact energies it shares with the cloth. Each Newton iteration solves the joint system
 *   [A B; B^T C] [dx; dp] = -[g_c; g_b]
 * by the Schur complement on the cloth: (A - B C^-1 B^T) dx = -g_c + B C^-1 g_b (extBodyPrep factors each body's 6x6 C
 * and stores C^-1 and C^-1 g_b; nwGradient adds B C^-1 g_b to the right-hand side; pcgSolve adds the low-rank product
 * -B C^-1 B^T u, its B^T u summed over the workgroup), then dp = -C^-1 (g_b + B^T dx) (extBodyDir). The line search
 * takes the joint energy along (x + alpha dx, body pose + alpha dp), and nwChoose moves the end pose with the cloth.
 * So a light body pressed by a stiff net, or a pole carrying it, takes the reaction the joint problem's solution gives
 * (block Gauss-Seidel, one body step per cloth iteration, did not converge at a stiff contact: kc n >> m/dt^2 left the
 * box's corners carrying 2.6x its weight and the probe's duck ejected at 6.5 m/s). After the step extEnd writes each frame's
 * reaction: a dynamic body's is the momentum change of its solved end pose, M (pose - prediction) / dt, which is dt F at
 * convergence and, at Newton's iteration cap, still moves the body exactly where the step put it; a kinematic frame's
 * is dt F (attachment springs and contact penalties at the step's final pose, the torque about the frame's end
 * position), summed deterministically (one workgroup a frame, no atomics). It also marks each vertex whose body contact switched
 * on, which restarts the BDF2 history exactly as an OGC contact onset does.
 *
 * Storage: no new binding (the solver's stages are at the M1's 10 storage buffers); the external region sits in the
 * solver's `state` buffer after its clock record: four per-vertex segments and the frame table, then (past the records
 * a new state rewrites) the live box cuts of the step's frames (CLOTH_EXT_CUT_RECORDS), then the sampled-volume bodies'
 * cloth contact fields (packClothContactFields: three header records a slot, then each field's brick index and its
 * bricks' B-spline coefficients; extFieldBase). The fluid's own grids are not copied: the cloth reads only its fields.
 * In a batch all of this rides in the document's own state slot. The fields are written once at create, sized
 * then and never grown; a cut changes only its cut records.
 */

/**
 * Contact points a vertex's area holds: the vertex and its share of its faces' points (extFaceWeights; two faces a
 * vertex, four point-equivalents a face: the 1/3-subdivided mesh's nine vertices to one). Each point's penalty is the
 * authored stiffness over this (Params.extK.x = kc / 9), so the contact's areal stiffness is the document's: a sheet
 * rests on a flat body at the vertex-only penetration (at the full kc a point, 9 points' stiffness pressed the rest to
 * 0.06 um, a few f32 ulps of the position, and the contact flickered on and off each step, restarting BDF2).
 */
export const CLOTH_EXT_POINTS_PER_VERTEX = 9;

/** Per-vertex segments of the external region (vec4 records, the solver's segment stride each). */
export const CLOTH_EXT = {
  /** Anchor in its frame's coordinates (xyz), attachment weight (w; 0: not attached). */
  attach: 0,
  /** Attachment frame slot + 1 (x; 0: none), drag coefficients c_n and c_t (N s^2 / m^2, at full wetness), buoyancy (w, N at full wetness). */
  term: 1,
  /** Fluid velocity at the vertex (xyz, m/s) and its wet fraction (w), written by the fluid sampler before each step. */
  fluid: 2,
  /** Whether the vertex touched a frame's shape at the end of the last step (x). */
  contact: 3,
  /** The body contact's lagged friction (extFrictionLag, every step's start): CLOTH_EXT_FRICTION_SLOTS slots of two
   * segments each, the lagged normal (xyz) and mu lambda (w, N), then the vertex's step-start position in the frame's
   * body coordinates (xyz) and the frame slot + 1 (w; 0: an empty slot). */
  friction: 4,
} as const;
/** Frames a vertex's lagged friction holds at once (more fail explicitly: CLOTH_STATUS_FRICTION_OVERFLOW). */
export const CLOTH_EXT_FRICTION_SLOTS = 3;
export const CLOTH_EXT_SEGMENTS = CLOTH_EXT.friction + 2 * CLOTH_EXT_FRICTION_SLOTS;
/** IPC's friction regularization eps_v (m/s; the scene contact's, CLOTH_SCENE_CONTACT.epsV_m_s): below it a sticking
 * contact creeps at about eps_v-scale speeds. */
export const CLOTH_FRICTION_EPS_V_M_S = 1e-3;
/** Status bit (word 0): a vertex touched more than CLOTH_EXT_FRICTION_SLOTS frictional frames at a step's start. */
export const CLOTH_STATUS_FRICTION_OVERFLOW = 8;
/** Contact records a face holds (two frames on each of its EXT_FACE_POINTS points), and vec4 records a face's take in the
 * Newton scratch (the contacts, then their tags four a record), after the face records (extFaceEvaluate). */
export const CLOTH_EXT_FACE_CAP = 14;
export const CLOTH_EXT_FACE_RECORDS = CLOTH_EXT_FACE_CAP + Math.ceil(CLOTH_EXT_FACE_CAP / 4);
/** Status bit (word 0): a face's points touched more than CLOTH_EXT_FACE_CAP times (the step's result is invalid). */
export const CLOTH_STATUS_FACE_OVERFLOW = 4;
/** Frames one document's table holds. */
export const CLOTH_EXT_FRAMES = 16;
/** vec4 records a frame. */
export const CLOTH_EXT_FRAME_RECORDS = 26;
/** Box cuts the step's frames hold together (the fluid's cut atlas's capacity, three records a cut). */
export const CLOTH_EXT_CUTS = Math.floor(RIGID_BODY_CUT_ATLAS_WIDTH / 3);
export const CLOTH_EXT_CUT_RECORDS = 3 * CLOTH_EXT_CUTS;
/** Records of a frame: end position (xyz, cloth-local) and shape kind (w); end orientation (quaternion xyzw); shape
 * dimensions (xyz) and contact reach (w, the shape's bounding radius; 0: no contact with this frame); start position
 * (xyz) and anchors pending (w: 1 the step that begins an attachment to it); start orientation; the reaction's linear
 * impulse (xyz, N s) and angular impulse about the end position (xyz, N m s), written by extEnd; the body's mass (x,
 * kg; 0: kinematic, its end pose given) and principal inertia in its own axes (yzw, kg m^2); the body's predicted end
 * position (its own velocity over dt) and orientation, about which its inertia acts. A dynamic body's Newton records
 * (extBodyPrep, extBodyDir; zero for a kinematic frame): C^-1 by 3x3 blocks, columns xyz (the linear block, the
 * linear-angular block, the angular block); its gradient g_b (linear xyz and w 1 while it is not stationary; angular
 * xyz); C^-1 g_b (linear, angular); and the iteration's direction dp (linear, angular); its box cuts (x: the first
 * cut's record in the cut region, y: the cut count; body coordinates, packSolidBoxCuts' three records a cut) and the
 * cloth's friction coefficient against the body (z; 0: frictionless). */
export const CLOTH_EXT_FRAME = { end: 0, endOrientation: 1, shape: 2, start: 3, startOrientation: 4, linear: 5, angular: 6, body: 7, predicted: 8, predictedOrientation: 9,
  inverseLinear: 10, inverseCross: 13, inverseAngular: 16, gradient: 19, gradientAngular: 20, rhs: 21, step: 23, cuts: 25 } as const;
/** Shape kinds: dimensions are a sphere's (radius), a capsule's (radius, half segment along y), a cylinder's (radius,
 * half height along y), a box's half extents, or a sampled-volume body's (x: its geometry slot in the sampled tables). */
export const CLOTH_EXT_SHAPE = { none: 0, sphere: 1, capsule: 2, cylinder: 3, box: 4, sampled: 5 } as const;

/** WGSL inside clothSolverWGSL (after pinTerms' helpers): extSystem, extEnergy, and the kernels extBegin and extEnd.
 * Reads the solver's Params P (ext: region record, frame count, enabled, frame table record; extK: kc, r, dt). */
export function clothExternalWGSL(workgroup: number, onsetWords: { readonly onset: number; readonly restart: number }): string {
  return /* wgsl */`
const EXT_ATT = ${CLOTH_EXT.attach}u; const EXT_TERM = ${CLOTH_EXT.term}u; const EXT_FLUID = ${CLOTH_EXT.fluid}u; const EXT_CONTACT = ${CLOTH_EXT.contact}u;
const EXT_FR = ${CLOTH_EXT_FRAME_RECORDS}u;
fn extSeg(s: u32, v: u32) -> u32 { return P.ext.x + s * P.state0.x + v; }
fn extFrame(f: u32, r: u32) -> vec4f { return state[P.ext.w + f * EXT_FR + r]; }
fn qRot(q: vec4f, v: vec3f) -> vec3f { let t = 2.0 * cross(q.xyz, v); return v + q.w * t + cross(q.xyz, t); }
fn qInvRot(q: vec4f, v: vec3f) -> vec3f { return qRot(vec4f(-q.xyz, q.w), v); }
// Signed distance (w) and outward unit normal (xyz) of point p in the shape's own coordinates.
fn extShape(kind: u32, dims: vec3f, p: vec3f) -> vec4f {
  if (kind == ${CLOTH_EXT_SHAPE.box}u) {
    let a = abs(p) - dims; let o = max(a, vec3f(0.0)); let lo = length(o);
    if (lo > 0.0) { return vec4f(sign(p) * o / lo, lo); }
    var n = vec3f(0.0);
    if (a.x >= a.y && a.x >= a.z) { n.x = select(-1.0, 1.0, p.x >= 0.0); }
    else if (a.y >= a.z) { n.y = select(-1.0, 1.0, p.y >= 0.0); }
    else { n.z = select(-1.0, 1.0, p.z >= 0.0); }
    return vec4f(n, max(a.x, max(a.y, a.z)));
  }
  if (kind == ${CLOTH_EXT_SHAPE.cylinder}u) {
    let rr = length(p.xz); let radial = select(vec3f(1.0, 0.0, 0.0), vec3f(p.x, 0.0, p.z) / rr, rr > 0.0);
    let q = vec2f(rr - dims.x, abs(p.y) - dims.y); let up = vec3f(0.0, select(-1.0, 1.0, p.y >= 0.0), 0.0);
    let o = max(q, vec2f(0.0)); let lo = length(o);
    if (lo > 0.0) { return vec4f((o.x * radial + o.y * up) / lo, lo); }
    return select(vec4f(up, q.y), vec4f(radial, q.x), q.x >= q.y);
  }
  var c = p;
  if (kind == ${CLOTH_EXT_SHAPE.capsule}u) { c.y -= clamp(p.y, -dims.y, dims.y); }
  let l = length(c);
  return vec4f(select(vec3f(0.0, 1.0, 0.0), c / l, l > 0.0), l - dims.x);
}
// The cut region and the sampled bodies' cloth contact fields, past the frame table (see Storage above).
fn extCutBase() -> u32 { return P.ext.w + ${CLOTH_EXT_FRAMES}u * EXT_FR; }
fn extFieldBase() -> u32 { return extCutBase() + ${CLOTH_EXT_CUT_RECORDS}u; }
${clothContactFieldWGSL('extFieldBase')}
// Frame f's shape at p (its own coordinates): the outward unit normal (xyz) and signed distance (w), its box cuts
// taken away (d = max(d, -d_cut), the fluid's applySolidBoxCuts; a cut that wins gives its own inward normal).
fn extFrameShape(f: u32, p: vec3f) -> vec4f {
  let kind = u32(extFrame(f, ${CLOTH_EXT_FRAME.end}u).w); let dims = extFrame(f, ${CLOTH_EXT_FRAME.shape}u).xyz;
  var sd: vec4f;
  // A sampled body: its contact field's raw gradient (|grad d| = 1 to the field's accuracy, not renormalized), so the
  // force -kc pen grad d, the Hessian kc grad d grad d^T, the body's torque and the coupling blocks are the exact
  // derivatives of the energy (kc/2) pen^2 the line search measures.
  if (kind == ${CLOTH_EXT_SHAPE.sampled}u) { sd = extField(u32(dims.x), p); }
  else { sd = extShape(kind, dims, p); }
  let cuts = extFrame(f, ${CLOTH_EXT_FRAME.cuts}u);
  for (var k = 0u; k < u32(cuts.y); k++) {
    let at = extCutBase() + u32(cuts.x) + 3u * k; let rot = state[at + 2u];
    let b = extShape(${CLOTH_EXT_SHAPE.box}u, state[at + 1u].xyz, qInvRot(rot, p - state[at].xyz));
    if (-b.w > sd.w) { sd = vec4f(-qRot(rot, b.xyz), -b.w); }
  }
  return sd;
}
// A frame's pose: position (cloth-local) and orientation.
struct ExtPose { p: vec3f, q: vec4f }
// A body twist or wrench: linear and angular parts.
struct ExtTwist { l: vec3f, a: vec3f }
fn extQuatMul(a: vec4f, b: vec4f) -> vec4f { return vec4f(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz)); }
// exp of a rotation vector as a unit quaternion.
fn extQuatExp(t: vec3f) -> vec4f { let an = length(t); return select(vec4f(0.0, 0.0, 0.0, 1.0), vec4f(t * (sin(0.5 * an) / an), cos(0.5 * an)), an > 1e-12); }
// The rotation vector of q qh^-1 (the shorter way round).
fn extRotVec(q: vec4f, qh: vec4f) -> vec3f {
  var e = vec4f(qh.w * q.xyz - q.w * qh.xyz - cross(q.xyz, qh.xyz), q.w * qh.w + dot(q.xyz, qh.xyz));
  if (e.w < 0.0) { e = -e; }
  let s = length(e.xyz); return select(vec3f(0.0), e.xyz * (2.0 * atan2(s, e.w) / s), s > 1e-12);
}
fn extDynamic(f: u32) -> bool { return extFrame(f, ${CLOTH_EXT_FRAME.body}u).x > 0.0; }
fn extTwistAt(f: u32, r: u32) -> ExtTwist { return ExtTwist(extFrame(f, r).xyz, extFrame(f, r + 1u).xyz); }
// Frame f's end pose moved by alpha times this iteration's direction dp (alpha 0, or a kinematic frame: the end pose).
fn extPose(f: u32, alpha: f32) -> ExtPose {
  let p = extFrame(f, ${CLOTH_EXT_FRAME.end}u).xyz; let q = extFrame(f, ${CLOTH_EXT_FRAME.endOrientation}u);
  if (alpha == 0.0 || !extDynamic(f)) { return ExtPose(p, q); }
  let dp = extTwistAt(f, ${CLOTH_EXT_FRAME.step}u);
  return ExtPose(p + alpha * dp.l, normalize(extQuatMul(extQuatExp(alpha * dp.a), q)));
}
// extPose in two parts, the position first: the line search tests a face's bounding sphere before it rotates the frame.
fn extPosAt(f: u32, alpha: f32) -> vec3f {
  let p = extFrame(f, ${CLOTH_EXT_FRAME.end}u).xyz;
  if (alpha == 0.0 || !extDynamic(f)) { return p; }
  return p + alpha * extFrame(f, ${CLOTH_EXT_FRAME.step}u).xyz;
}
fn extPoseFrom(f: u32, p: vec3f, alpha: f32) -> ExtPose {
  let q = extFrame(f, ${CLOTH_EXT_FRAME.endOrientation}u);
  if (alpha == 0.0 || !extDynamic(f)) { return ExtPose(p, q); }
  return ExtPose(p, normalize(extQuatMul(extQuatExp(alpha * extFrame(f, ${CLOTH_EXT_FRAME.step + 1}u).xyz), q)));
}
// Frame f at pose o: its contact with x (cloth-local), the outward normal and the penetration r - d (w > 0 in contact, else zero).
fn extContactPose(f: u32, x: vec3f, o: ExtPose) -> vec4f {
  let s = extFrame(f, ${CLOTH_EXT_FRAME.shape}u);
  if (!(s.w > 0.0)) { return vec4f(0.0); }
  let r = P.extK.y; let rel = x - o.p; let reach = s.w + r;
  if (dot(rel, rel) >= reach * reach) { return vec4f(0.0); }
  let sd = extFrameShape(f, qInvRot(o.q, rel));
  let pen = r - sd.w;
  if (!(pen > 0.0)) { return vec4f(0.0); }
  return vec4f(qRot(o.q, sd.xyz), pen);
}
fn extContactAt(f: u32, x: vec3f) -> vec4f { return extContactPose(f, x, extPose(f, 0.0)); }
// The lagged friction (extFrictionLag's slots): IPC's f0 and f1(y)/y at eps = eps_v dt (P.extK.w).
const EXT_FRIC = ${CLOTH_EXT.friction}u; const EXT_FRIC_SLOTS = ${CLOTH_EXT_FRICTION_SLOTS}u;
fn extF0(y: f32) -> f32 { let e = P.extK.w; if (y >= e) { return y; } return -y * y * y / (3.0 * e * e) + y * y / e + e / 3.0; }
fn extF1OverY(y: f32) -> f32 { let e = P.extK.w; if (y >= e) { return 1.0 / y; } return 2.0 / e - y / (e * e); }
struct ExtFric { n: vec3f, ml: f32, y: vec3f, f: u32 }
// Vertex v's friction slot s (f: the frame slot + 1; 0 empty, and the slots after it).
fn extFric(v: u32, s: u32) -> ExtFric {
  let a = state[extSeg(EXT_FRIC + 2u * s, v)]; let b = state[extSeg(EXT_FRIC + 2u * s + 1u, v)];
  return ExtFric(a.xyz, a.w, b.xyz, u32(b.w));
}
// The slot's arm R y from the frame's centre at pose o, and the tangential slip of x against that body point.
fn extFricArm(fr: ExtFric, o: ExtPose) -> vec3f { return qRot(o.q, fr.y); }
fn extFricSlip(fr: ExtFric, x: vec3f, o: ExtPose) -> vec3f { let d = x - o.p - extFricArm(fr, o); return d - fr.n * dot(fr.n, d); }
// Whether vertex v holds friction against frame f.
fn extFricHas(v: u32, f: u32) -> bool {
  for (var s = 0u; s < EXT_FRIC_SLOTS; s++) { let k = u32(state[extSeg(EXT_FRIC + 2u * s + 1u, v)].w); if (k == 0u) { break; } if (k == f + 1u) { return true; } }
  return false;
}
// A face's contact points (the corners contact as vertices): the barycentric lattice of step 1/3 less its corners,
// two points an edge (weight (w_0, w_1, w_2), mu 1/2: the edge's other face holds the other half; a boundary edge's
// points hold half) and the centroid (mu 1). Point spacing a third of the edges': a sphere of radius R presses at most
// (e/3)^2 / (8 R) between them (0.14 mm for the net's 5.6 cm diagonals on the duck's 3 cm bottom), against e^2 / (8 R).
const EXT_FACE_POINTS = 7u;
fn extFaceWeights(k: u32) -> vec4f {
  if (k == 6u) { return vec4f(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0); }
  let e = k / 2u; let s = f32(k % 2u); var w = vec3f(0.0);
  w[e] = (2.0 - s) / 3.0; w[(e + 1u) % 3u] = (1.0 + s) / 3.0;
  return vec4f(w, 0.5);
}
// Whether frame f's shape at position p can reach the face at a, b, c within the contact radius (bounding spheres).
fn extFaceNear(f: u32, a: vec3f, b: vec3f, c: vec3f, p: vec3f) -> bool {
  let reach = extFrame(f, ${CLOTH_EXT_FRAME.shape}u).w;
  if (!(reach > 0.0)) { return false; }
  let m = (a + b + c) * (1.0 / 3.0); let rf = sqrt(max(dot(a - m, a - m), max(dot(b - m, b - m), dot(c - m, c - m))));
  let d = m - p; let l = reach + P.extK.y + rf;
  return dot(d, d) < l * l;
}
// A face's contact records: its points in contact at the live iterate and the end poses, (n, pen) as extContactPose
// gives them, in frame-then-point order, with each one's tag q + 8 f. extFaceEvaluate writes them per face at the start
// of every Newton iteration (nwFaces) and before the step-end kernels (extFaceEval; the iterate moved), and every
// consumer at the iterate reads them: the shape (a sampled body's B-spline field) is evaluated once a point an
// iteration, not in each of the gradient's, the assembly's, the coupling's and the body sums' loops (inlined there it
// cost the probe's single-workgroup kernels 1.2 ms a step with no duck in contact). The count is the face record's
// last word; more than EXT_FACE_CAP contacts (two frames on every point) fail the step explicitly.
const EXT_FACE_CAP = ${CLOTH_EXT_FACE_CAP}u;
fn extFaceRecBase(face: u32) -> u32 { return P.newton0.x + 3u * P.n.y + ${CLOTH_EXT_FACE_RECORDS}u * face; }
fn extFaceCount(face: u32) -> u32 { return u32(nw[nwFaceRecord(face) + 2u].w); }
fn extFaceContact(face: u32, i: u32) -> vec4f { return nw[extFaceRecBase(face) + i]; }
fn extFaceTag(face: u32, i: u32) -> u32 { return u32(nw[extFaceRecBase(face) + EXT_FACE_CAP + i / 4u][i % 4u]); }
// Writes face face's records at corners a, b, c and returns their count (the caller stores it).
fn extFaceEvaluate(face: u32, a: vec3f, b: vec3f, c: vec3f) -> u32 {
  if (P.ext.z == 0u) { return 0u; }
  let base = extFaceRecBase(face); var n = 0u;
  for (var f = 0u; f < P.ext.y; f++) {
    let o = extPose(f, 0.0);
    if (!extFaceNear(f, a, b, c, o.p)) { continue; }
    for (var q = 0u; q < EXT_FACE_POINTS; q++) {
      let w = extFaceWeights(q); let cp = extContactPose(f, w.x * a + w.y * b + w.z * c, o);
      if (cp.w > 0.0) {
        if (n < EXT_FACE_CAP) { nw[base + n] = cp; nw[base + EXT_FACE_CAP + n / 4u][n % 4u] = f32(q + 8u * f); }
        n++;
      }
    }
  }
  if (n > EXT_FACE_CAP) { atomicOr(&status[0], ${CLOTH_STATUS_FACE_OVERFLOW}u); n = EXT_FACE_CAP; }
  return n;
}
// The step-end refresh (before diagnose and extEnd): the records at the final iterate.
@compute @workgroup_size(${workgroup}) fn extFaceEval(@builtin(global_invocation_id) id: vec3u) {
  let face = id.x;
  if (face >= P.n.y || P.ext.z == 0u) { return; }
  let t = tris(face);
  nw[nwFaceRecord(face) + 2u].w = f32(extFaceEvaluate(face, pos(t.x), pos(t.y), pos(t.z)));
}
// A face's contact energy at the iterate, from its records.
fn extFaceEnergy(face: u32) -> f32 {
  var e = 0.0;
  for (var i = 0u; i < extFaceCount(face); i++) {
    let w = extFaceWeights(extFaceTag(face, i) & 7u); let ct = extFaceContact(face, i);
    e += 0.5 * w.w * P.extK.x * ct.w * ct.w;
  }
  return e;
}
// The frames that can reach the face at a line-search trial: its corners moved by at most dmax, the frame's position
// by alpha dp (alpha <= 1; a rotation leaves the bounding sphere's centre in place). The trial's centroid is within
// dmax of a, b, c's and its corners within rf + 2 dmax of it, so this holds wherever extFaceNear does at any trial.
fn extFaceTrialMask(a: vec3f, b: vec3f, c: vec3f, dmax: f32) -> u32 {
  let m = (a + b + c) * (1.0 / 3.0); let rf = sqrt(max(dot(a - m, a - m), max(dot(b - m, b - m), dot(c - m, c - m))));
  var out = 0u;
  for (var f = 0u; f < P.ext.y; f++) {
    let reach = extFrame(f, ${CLOTH_EXT_FRAME.shape}u).w;
    if (!(reach > 0.0)) { continue; }
    var l = reach + P.extK.y + rf + 3.0 * dmax;
    if (extDynamic(f)) { l += length(extFrame(f, ${CLOTH_EXT_FRAME.step}u).xyz); }
    l = l * 1.001 + 1e-6;
    let d = m - extFrame(f, ${CLOTH_EXT_FRAME.end}u).xyz;
    if (dot(d, d) < l * l) { out |= 1u << f; }
  }
  return out;
}
// A face's contact energy, sum mu (kc/2) pen^2 over its points and the frames of mask (a superset of those near), at
// corners a, b, c and the frames at their end poses moved by alpha dp (the line search's trial).
fn extFaceEnergyAt(a: vec3f, b: vec3f, c: vec3f, alpha: f32, mask: u32) -> f32 {
  var e = 0.0; var bits = mask;
  while (bits != 0u) {
    let f = firstTrailingBit(bits); bits &= bits - 1u;
    let p = extPosAt(f, alpha);
    if (!extFaceNear(f, a, b, c, p)) { continue; }
    let o = extPoseFrom(f, p, alpha);
    for (var q = 0u; q < EXT_FACE_POINTS; q++) {
      let w = extFaceWeights(q); let ct = extContactPose(f, w.x * a + w.y * b + w.z * c, o);
      if (ct.w > 0.0) { e += 0.5 * w.w * P.extK.x * ct.w * ct.w; }
    }
  }
  return e;
}
// Vertex v (corner k of face t) against the face's other corners: the Gauss-Newton blocks sum mu w_k w_c kc n n^T of
// the face's points over every frame, at the live iterate (column c: corner c; nwAssembleRow adds c != k).
fn extFaceBlocks(face: u32, t: vec4u, k: u32) -> array<mat3x3f, 3> {
  var out = array<mat3x3f, 3>(mat3x3f(), mat3x3f(), mat3x3f());
  if (P.ext.z == 0u) { return out; }
  for (var i = 0u; i < extFaceCount(face); i++) {
    let w = extFaceWeights(extFaceTag(face, i) & 7u); let wk = w[k];
    if (wk == 0.0) { continue; }
    let ct = extFaceContact(face, i);
    let nn = (w.w * wk * P.extK.x) * outer(ct.xyz, ct.xyz);
    out[0] += w.x * nn; out[1] += w.y * nn; out[2] += w.z * nn;
  }
  return out;
}
// Whether any of vertex v's face points (weight w_v > 0) touches frame f at the live iterate.
fn extFaceTouches(f: u32, v: u32) -> bool {
  for (var j = topo[P.topo0.x + v]; j < topo[P.topo0.x + v + 1u]; j++) {
    let entry = topo[P.topo0.y + j]; let face = entry >> 2u; let k = entry & 3u;
    for (var i = 0u; i < extFaceCount(face); i++) {
      let tag = extFaceTag(face, i);
      if ((tag >> 3u) == f && extFaceWeights(tag & 7u)[k] > 0.0) { return true; }
    }
  }
  return false;
}
// Vertex v's attachment frame slot + 1 (0: not attached).
fn extAttachFrame(v: u32) -> u32 { return select(0u, u32(state[extSeg(EXT_TERM, v)].x), state[extSeg(EXT_ATT, v)].w > 0.0); }
// Vertex v's attachment: its target in its frame's end pose moved by alpha dp (xyz) and spring stiffness (w; 0: not attached).
fn extAttachAt(v: u32, alpha: f32) -> vec4f {
  let a = state[extSeg(EXT_ATT, v)];
  if (!(a.w > 0.0)) { return vec4f(0.0); }
  let o = extPose(u32(state[extSeg(EXT_TERM, v)].x) - 1u, alpha);
  return vec4f(qRot(o.q, a.xyz) + o.p, a.w * referenceStiffness(v));
}
fn extAttach(v: u32) -> vec4f { return extAttachAt(v, 0.0); }
// The coupling block B_vf (the joint Hessian's cloth-body block of vertex v and frame f, at the end pose): applied to
// a body twist z, each contact point's -s n (n.z_l + (r x n).z_a) about the point (s: kc at the vertex, mu w_v kc at
// a face point of v's) and attachment k (-z_l + r x z_a) about the target (extBlockApply, extCouple); B_vf^T u is
// extBlockT (extCoupleT). In parts: the attachment's arm from the frame's centre and stiffness (a; w 0: none), and
// the contacts' sums l = sum s n n^T and t = sum s n (r x n)^T. Fixed over a solve (the iterate and the end poses
// hold), so pcgSolve caches it per row.
struct ExtBlock { a: vec4f, l: mat3x3f, t: mat3x3f }
fn extBlock(f: u32, v: u32, x: vec3f) -> ExtBlock {
  var b = ExtBlock(vec4f(0.0), mat3x3f(), mat3x3f()); let c = extFrame(f, ${CLOTH_EXT_FRAME.end}u).xyz; let kc = P.extK.x; let rc = P.extK.y;
  if (extAttachFrame(v) == f + 1u) { let at = extAttach(v); b.a = vec4f(at.xyz - c, at.w); }
  let ct = extContactAt(f, x);
  if (ct.w > 0.0) { let n = ct.xyz; let nk = kc * n; b.l += outer(nk, n); b.t += outer(nk, cross(x - (rc - ct.w) * n - c, n)); }
  for (var j = topo[P.topo0.x + v]; j < topo[P.topo0.x + v + 1u]; j++) {
    let entry = topo[P.topo0.y + j]; let face = entry >> 2u; let k = entry & 3u;
    let cnt = extFaceCount(face);
    if (cnt == 0u) { continue; }
    let t = tris(face); let x0 = pos(t.x); let x1 = pos(t.y); let x2 = pos(t.z);
    for (var i = 0u; i < cnt; i++) {
      let tag = extFaceTag(face, i);
      if ((tag >> 3u) != f) { continue; }
      let w = extFaceWeights(tag & 7u); let wv = w[k];
      if (wv == 0.0) { continue; }
      let xp = w.x * x0 + w.y * x1 + w.z * x2; let cp = extFaceContact(face, i);
      let n = cp.xyz; let nk = (w.w * wv * kc) * n; b.l += outer(nk, n); b.t += outer(nk, cross(xp - (rc - cp.w) * n - c, n));
    }
  }
  // Friction: -Mf (z_l - [R y]x z_a), Mf = mu lambda f1/|u| T.
  for (var s = 0u; s < EXT_FRIC_SLOTS; s++) {
    let fr = extFric(v, s);
    if (fr.f == 0u) { break; }
    if (fr.f != f + 1u) { continue; }
    let o = extPose(f, 0.0); let Mf = (fr.ml * extF1OverY(length(extFricSlip(fr, x, o)))) * (IDENTITY - outer(fr.n, fr.n));
    b.l += Mf; b.t -= Mf * extCross(extFricArm(fr, o));
  }
  return b;
}
fn extBlockApply(b: ExtBlock, z: ExtTwist) -> vec3f { return b.a.w * (cross(b.a.xyz, z.a) - z.l) - b.l * z.l - b.t * z.a; }
fn extBlockT(b: ExtBlock, u: vec3f) -> ExtTwist { return ExtTwist(-b.a.w * u - b.l * u, -b.a.w * cross(b.a.xyz, u) - transpose(b.t) * u); }
fn extCouple(f: u32, v: u32, x: vec3f, z: ExtTwist) -> vec3f { return extBlockApply(extBlock(f, v, x), z); }
fn extCoupleT(f: u32, v: u32, x: vec3f, u: vec3f) -> ExtTwist { return extBlockT(extBlock(f, v, x), u); }
// Whether vertex v couples to frame f (attached to it, it or one of its face points touching its shape, or holding friction against it).
fn extCouples(f: u32, v: u32, x: vec3f) -> bool { return extAttachFrame(v) == f + 1u || extContactAt(f, x).w > 0.0 || extFaceTouches(f, v) || extFricHas(v, f); }
// C_f^-1 z (extBodyPrep's inverse; zero for a kinematic frame).
fn extInverse(f: u32, z: ExtTwist) -> ExtTwist {
  let b = P.ext.w + f * EXT_FR; let L = ${CLOTH_EXT_FRAME.inverseLinear}u; let X = ${CLOTH_EXT_FRAME.inverseCross}u; let A = ${CLOTH_EXT_FRAME.inverseAngular}u;
  let Cl = mat3x3f(state[b + L].xyz, state[b + L + 1u].xyz, state[b + L + 2u].xyz);
  let Cx = mat3x3f(state[b + X].xyz, state[b + X + 1u].xyz, state[b + X + 2u].xyz);
  let Ca = mat3x3f(state[b + A].xyz, state[b + A + 1u].xyz, state[b + A + 2u].xyz);
  return ExtTwist(Cl * z.l + Cx * z.a, transpose(Cx) * z.l + Ca * z.a);
}
// Dynamic frame f's inertia energy at pose o: (m |p - p^|^2 + theta^T Ih theta) / (2 dt^2), theta the rotation from
// the predicted orientation and Ih the world inertia there (fixed over the step, so the gradient is Ih theta / dt^2).
fn extInertia(f: u32, o: ExtPose) -> f32 {
  let body = extFrame(f, ${CLOTH_EXT_FRAME.body}u);
  if (!(body.x > 0.0)) { return 0.0; }
  let qh = extFrame(f, ${CLOTH_EXT_FRAME.predictedOrientation}u); let dl = o.p - extFrame(f, ${CLOTH_EXT_FRAME.predicted}u).xyz;
  let th = extRotVec(o.q, qh); let tb = qInvRot(qh, th); let dt = P.extK.z;
  return 0.5 * (body.x * dot(dl, dl) + dot(tb, body.yzw * tb)) / (dt * dt);
}
// The body's own length (torque against force in its stationarity and step tests): its contact reach, at least r.
fn extBodyLength(f: u32) -> f32 { return max(extFrame(f, ${CLOTH_EXT_FRAME.shape}u).w, P.extK.y); }
// Whether dynamic frame f's gradient is outside the residual tolerance (extBodyPrep's flag).
fn extUnsettled(f: u32) -> bool { return extFrame(f, ${CLOTH_EXT_FRAME.gradient}u).w > 0.0; }
fn extUp() -> vec3f { let g = P.gravity.xyz; let l = length(g); return select(vec3f(0.0, 1.0, 0.0), -g / l, l > 0.0); }
// The external terms' gradient and Hessian block at vertex v at xv.
fn extSystem(v: u32, xv: vec3f) -> System {
  var s = System(vec3f(0.0), mat3x3f());
  if (P.ext.z == 0u) { return s; }
  let at = extAttach(v);
  if (at.w > 0.0) { s.g += at.w * (xv - at.xyz); s.H += at.w * IDENTITY; }
  let kc = P.extK.x;
  for (var f = 0u; f < P.ext.y; f++) {
    let c = extContactAt(f, xv);
    if (c.w > 0.0) { s.g -= kc * c.w * c.xyz; s.H += kc * outer(c.xyz, c.xyz); }
  }
  // The face points of v's faces (their records at the live iterate pos, which xv is at every caller): their force's
  // share w_v and the diagonal block mu w_v^2 kc n n^T (the face's other corners: extFaceBlocks).
  for (var j = topo[P.topo0.x + v]; j < topo[P.topo0.x + v + 1u]; j++) {
    let entry = topo[P.topo0.y + j]; let face = entry >> 2u; let k = entry & 3u;
    for (var i = 0u; i < extFaceCount(face); i++) {
      let w = extFaceWeights(extFaceTag(face, i) & 7u); let wv = w[k];
      if (wv == 0.0) { continue; }
      let c = extFaceContact(face, i); let sk = w.w * wv * kc;
      s.g -= sk * c.w * c.xyz; s.H += (sk * wv) * outer(c.xyz, c.xyz);
    }
  }
  for (var k = 0u; k < EXT_FRIC_SLOTS; k++) {
    let fr = extFric(v, k);
    if (fr.f == 0u) { break; }
    let u = extFricSlip(fr, xv, extPose(fr.f - 1u, 0.0)); let fy = fr.ml * extF1OverY(length(u));
    s.g += fy * u; s.H += fy * (IDENTITY - outer(fr.n, fr.n));
  }
  let fl = state[extSeg(EXT_FLUID, v)];
  if (fl.w > 0.0) {
    let t = state[extSeg(EXT_TERM, v)]; let h = hEff();
    let w = (xv - state[seg(S_XHAT, v)].xyz) / h - fl.xyz; let n = state[seg(S_NORMAL, v)].xyz;
    let wn = dot(w, n); let wt = w - wn * n; let lt = length(wt);
    let cn = fl.w * t.y; let ct = fl.w * t.z;
    s.g += cn * abs(wn) * wn * n + ct * lt * wt - fl.w * t.w * extUp();
    var Ht = lt * (IDENTITY - outer(n, n));
    if (lt > 0.0) { Ht += outer(wt, wt) * (1.0 / lt); }
    s.H += (2.0 * cn * abs(wn) * outer(n, n) + ct * Ht) * (1.0 / h);
  }
  return s;
}
// The external terms' energy at vertex v at xv, the frames at their end poses moved by alpha dp (the line search's
// trial), measured from the step start x_t where a term is linear (buoyancy).
fn extEnergyAt(v: u32, xv: vec3f, alpha: f32) -> f32 {
  if (P.ext.z == 0u) { return 0.0; }
  var e = 0.0;
  let at = extAttachAt(v, alpha);
  if (at.w > 0.0) { let r = xv - at.xyz; e += 0.5 * at.w * dot(r, r); }
  let kc = P.extK.x;
  for (var f = 0u; f < P.ext.y; f++) { let c = extContactPose(f, xv, extPose(f, alpha)); if (c.w > 0.0) { e += 0.5 * kc * c.w * c.w; } }
  for (var k = 0u; k < EXT_FRIC_SLOTS; k++) {
    let fr = extFric(v, k);
    if (fr.f == 0u) { break; }
    e += fr.ml * extF0(length(extFricSlip(fr, xv, extPose(fr.f - 1u, alpha))));
  }
  let fl = state[extSeg(EXT_FLUID, v)];
  if (fl.w > 0.0) {
    let t = state[extSeg(EXT_TERM, v)]; let h = hEff();
    let w = (xv - state[seg(S_XHAT, v)].xyz) / h - fl.xyz; let n = state[seg(S_NORMAL, v)].xyz;
    let wn = dot(w, n); let lt = length(w - wn * n);
    e += h * fl.w * (t.y * abs(wn) * wn * wn + t.z * lt * lt * lt) / 3.0 - fl.w * t.w * dot(extUp(), xv - state[seg(S_XT, v)].xyz);
  }
  return e;
}
fn extEnergy(v: u32, xv: vec3f) -> f32 { return extEnergyAt(v, xv, 0.0); }

// A new state's first step (uploadState zeroes the normals finishStep keeps): the drag's sheet normals at the live pose.
@compute @workgroup_size(${workgroup}) fn extNormals(@builtin(global_invocation_id) id: vec3u) {
  let v = id.x;
  if (v >= P.n.x) { return; }
  state[seg(S_NORMAL, v)] = vec4f(vertexNormal(v), 0.0);
}

// An attachment's first step: each attached vertex's anchor is where the vertex is now (the step start), in its frame's
// start pose, so the attachment starts at zero stretch from the live pose (the mouse grab's grabBegin).
@compute @workgroup_size(${workgroup}) fn extBegin(@builtin(global_invocation_id) id: vec3u) {
  let v = id.x;
  if (v >= P.n.x || P.ext.z == 0u) { return; }
  let a = state[extSeg(EXT_ATT, v)];
  if (!(a.w > 0.0)) { return; }
  let f = u32(state[extSeg(EXT_TERM, v)].x) - 1u;
  let p0 = extFrame(f, ${CLOTH_EXT_FRAME.start}u);
  if (!(p0.w > 0.0)) { return; }
  state[extSeg(EXT_ATT, v)] = vec4f(qInvRot(extFrame(f, ${CLOTH_EXT_FRAME.startOrientation}u), positions[v].xyz - p0.xyz), a.w);
}

// Every step's start (after the frame pass wrote x_t): each vertex's lagged friction against the frames with a friction
// coefficient, at their start poses and the step-start positions: its normal force lambda (its own point's kc pen and
// its faces' points' shares mu w_v kc pen), their lambda-weighted normal, mu lambda, and x_t in the body's coordinates
// (the material point the slip is measured against). Slots fill in frame order; past CLOTH_EXT_FRICTION_SLOTS frames
// the step fails explicitly (status bit).
@compute @workgroup_size(${workgroup}) fn extFrictionLag(@builtin(global_invocation_id) id: vec3u) {
  let v = id.x;
  if (v >= P.n.x || P.ext.z == 0u) { return; }
  let x = state[seg(S_XT, v)].xyz; let kc = P.extK.x; var n = 0u;
  for (var f = 0u; f < P.ext.y; f++) {
    let mu = extFrame(f, ${CLOTH_EXT_FRAME.cuts}u).z;
    if (!(mu > 0.0) || !(extFrame(f, ${CLOTH_EXT_FRAME.shape}u).w > 0.0)) { continue; }
    let o = ExtPose(extFrame(f, ${CLOTH_EXT_FRAME.start}u).xyz, extFrame(f, ${CLOTH_EXT_FRAME.startOrientation}u));
    var lam = 0.0; var nl = vec3f(0.0);
    let c = extContactPose(f, x, o);
    if (c.w > 0.0) { lam += kc * c.w; nl += (kc * c.w) * c.xyz; }
    for (var j = topo[P.topo0.x + v]; j < topo[P.topo0.x + v + 1u]; j++) {
      let entry = topo[P.topo0.y + j]; let face = entry >> 2u; let k = entry & 3u; let t = tris(face);
      let a = state[seg(S_XT, t.x)].xyz; let b = state[seg(S_XT, t.y)].xyz; let cc = state[seg(S_XT, t.z)].xyz;
      if (!extFaceNear(f, a, b, cc, o.p)) { continue; }
      for (var q = 0u; q < EXT_FACE_POINTS; q++) {
        let w = extFaceWeights(q); let wv = w[k];
        if (wv == 0.0) { continue; }
        let cp = extContactPose(f, w.x * a + w.y * b + w.z * cc, o);
        if (cp.w > 0.0) { let l = w.w * wv * kc * cp.w; lam += l; nl += l * cp.xyz; }
      }
    }
    let ln = length(nl);
    if (!(lam > 0.0) || !(ln > 0.0)) { continue; }
    if (n < EXT_FRIC_SLOTS) {
      state[extSeg(EXT_FRIC + 2u * n, v)] = vec4f(nl / ln, mu * lam);
      state[extSeg(EXT_FRIC + 2u * n + 1u, v)] = vec4f(qInvRot(o.q, x - o.p), f32(f + 1u));
    }
    n++;
  }
  if (n > EXT_FRIC_SLOTS) { atomicOr(&status[0], ${CLOTH_STATUS_FRICTION_OVERFLOW}u); }
  for (var s = n; s < EXT_FRIC_SLOTS; s++) { state[extSeg(EXT_FRIC + 2u * s + 1u, v)] = vec4f(0.0); }
}

// Step end, after the last Newton iteration: workgroups [0, frames) write their frame's reaction (a kinematic frame:
// the attachment springs and the contact penalties at the final pose summed over every vertex, as impulses over the
// step, torque about the frame's end position; a dynamic body: the momentum change of its solved end pose); the rest take a vertex each, record whether it touches a frame and raise the BDF2 restart's onset
// (this step) and restart (the next) words where that contact switched on.
var<workgroup> extLin: array<vec3f, ${workgroup}>;
var<workgroup> extAng: array<vec3f, ${workgroup}>;
@compute @workgroup_size(${workgroup}) fn extEnd(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) lane: u32) {
  if (P.ext.z == 0u) { return; }
  if (wg.x >= P.ext.y) {
    let v = (wg.x - P.ext.y) * ${workgroup}u + lane;
    if (v < P.n.x) {
      let x = pos(v); var touching = false;
      for (var f = 0u; f < P.ext.y; f++) { if (extContactAt(f, x).w > 0.0 || extFaceTouches(f, v)) { touching = true; } }
      let was = state[extSeg(EXT_CONTACT, v)].x > 0.0;
      if (touching && !was) { atomicOr(&status[${onsetWords.onset}u], 1u); atomicOr(&status[${onsetWords.restart}u], 1u); }
      state[extSeg(EXT_CONTACT, v)] = vec4f(select(0.0, 1.0, touching), 0.0, 0.0, 0.0);
    }
    return;
  }
  let f = wg.x; let pe = extFrame(f, ${CLOTH_EXT_FRAME.end}u).xyz; let kc = P.extK.x; let r = P.extK.y;
  var lin = vec3f(0.0); var ang = vec3f(0.0);
  for (var v = lane; v < P.n.x; v += ${workgroup}u) {
    let x = pos(v);
    if (state[extSeg(EXT_ATT, v)].w > 0.0 && u32(state[extSeg(EXT_TERM, v)].x) == f + 1u) {
      let at = extAttach(v); let F = at.w * (x - at.xyz);
      lin += F; ang += cross(at.xyz - pe, F);
    }
    let c = extContactAt(f, x);
    if (c.w > 0.0) { let F = -kc * c.w * c.xyz; let xs = x - (r - c.w) * c.xyz; lin += F; ang += cross(xs - pe, F); }
    // The faces v owns (its corner 0): their points' penalties.
    // (Their records at the final iterate: extFaceEval runs before this.)
    for (var j = topo[P.topo0.x + v]; j < topo[P.topo0.x + v + 1u]; j++) {
      let entry = topo[P.topo0.y + j];
      if ((entry & 3u) != 0u) { continue; }
      let face = entry >> 2u; let cnt = extFaceCount(face);
      if (cnt == 0u) { continue; }
      let t = tris(face); let x0 = pos(t.x); let x1 = pos(t.y); let x2 = pos(t.z);
      for (var i = 0u; i < cnt; i++) {
        let tag = extFaceTag(face, i);
        if ((tag >> 3u) != f) { continue; }
        let w = extFaceWeights(tag & 7u); let xp = w.x * x0 + w.y * x1 + w.z * x2; let cp = extFaceContact(face, i);
        let F = -w.w * kc * cp.w * cp.xyz; lin += F; ang += cross(xp - (r - cp.w) * cp.xyz - pe, F);
      }
    }
    // Friction: the body takes the cloth's friction gradient at its material point c + R y.
    for (var s = 0u; s < EXT_FRIC_SLOTS; s++) {
      let fr = extFric(v, s);
      if (fr.f == 0u) { break; }
      if (fr.f != f + 1u) { continue; }
      let o = extPose(f, 0.0); let u = extFricSlip(fr, x, o); let F = (fr.ml * extF1OverY(length(u))) * u;
      lin += F; ang += cross(extFricArm(fr, o), F);
    }
  }
  extLin[lane] = lin; extAng[lane] = ang;
  workgroupBarrier();
  for (var stride = ${workgroup / 2}u; stride > 0u; stride >>= 1u) {
    if (lane < stride) { extLin[lane] += extLin[lane + stride]; extAng[lane] += extAng[lane + stride]; }
    workgroupBarrier();
  }
  if (lane == 0u) {
    let base = P.ext.w + f * EXT_FR; let dt = P.extK.z; let body = state[base + ${CLOTH_EXT_FRAME.body}u];
    if (body.x > 0.0) {
      // A dynamic body: the momentum change its solved end pose implies, M (pose - prediction) / dt (the inertia
      // term of its stationarity, which equals dt [F; tau] once Newton converges). The world then integrates it to
      // the pose the cloth solved for, as each cloth vertex's velocity comes from its solved position. The force at
      // the last iterate does not: Newton stops at its iteration cap, and there a stiff contact's force can be far from
      // stationary, which a light body takes whole (the probe's 76 g duck: 1.7 N s in one step, ejected at 21 m/s).
      let ph = state[base + ${CLOTH_EXT_FRAME.predicted}u].xyz; let qh = state[base + ${CLOTH_EXT_FRAME.predictedOrientation}u];
      let q = state[base + ${CLOTH_EXT_FRAME.endOrientation}u];
      let R = mat3x3f(qRot(qh, vec3f(1.0, 0.0, 0.0)), qRot(qh, vec3f(0.0, 1.0, 0.0)), qRot(qh, vec3f(0.0, 0.0, 1.0)));
      let Iw = R * mat3x3f(vec3f(body.y, 0.0, 0.0), vec3f(0.0, body.z, 0.0), vec3f(0.0, 0.0, body.w)) * transpose(R);
      state[base + ${CLOTH_EXT_FRAME.linear}u] = vec4f(body.x * (pe - ph) / dt, 0.0);
      state[base + ${CLOTH_EXT_FRAME.angular}u] = vec4f(Iw * extRotVec(q, qh) / dt, 0.0);
    } else {
      state[base + ${CLOTH_EXT_FRAME.linear}u] = vec4f(dt * extLin[0], 0.0);
      state[base + ${CLOTH_EXT_FRAME.angular}u] = vec4f(dt * extAng[0], 0.0);
    }
  }
}

// Before each Newton iteration's gradient: workgroup f sums dynamic frame f's share of the attachments and contacts at
// the iterate (its generalized force [F; tau] and their Gauss-Newton Hessian, over every vertex deterministically), and
// lane 0 forms the body's block of the joint system in its twist (dp, dtheta) about the end pose c, q:
//   C = M/dt^2 + H,  g_b = M/dt^2 [c - p^; theta(q qh^-1)] - [F; tau]
// with M = diag(m I, Ih) (Ih the world inertia at the predicted orientation, as extInertia), and stores C^-1 (by
// Cholesky), g_b with its stationarity flag, and C^-1 g_b. A kinematic frame stores zeros (no unknowns: B C^-1 vanishes).
var<workgroup> extBodyRed: array<array<vec4f, 7>, ${workgroup}>;
fn extCross(r: vec3f) -> mat3x3f { return mat3x3f(vec3f(0.0, r.z, -r.y), vec3f(-r.z, 0.0, r.x), vec3f(r.y, -r.x, 0.0)); }
@compute @workgroup_size(${workgroup}) fn extBodyPrep(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) lane: u32) {
  let f = wg.x;
  if (P.ext.z == 0u || f >= P.ext.y) { return; }
  // (A kinematic frame still runs the reduction: its mass is storage, so returning before the barriers would not be
  // uniform; it only skips the solve.)
  let base = P.ext.w + f * EXT_FR; let body = state[base + ${CLOTH_EXT_FRAME.body}u];
  let c = state[base + ${CLOTH_EXT_FRAME.end}u]; let q = state[base + ${CLOTH_EXT_FRAME.endOrientation}u]; let kc = P.extK.x; let rc = P.extK.y;
  // Lane sums: force (3), torque (3), and the 6x6 Hessian's blocks Hpp (6, symmetric), Hpt (9), Htt (6, symmetric).
  var F = vec3f(0.0); var T = vec3f(0.0); var Hpp = mat3x3f(); var Hpt = mat3x3f(); var Htt = mat3x3f();
  // The magnitudes the force and torque sums round against (the stationarity floor below): sum |F_v| + |tau_v| / L.
  let L = extBodyLength(f); var mag = 0.0;
  for (var v = lane; v < P.n.x; v += ${workgroup}u) {
    // (A pinned vertex is no unknown, but its attachment and contact still load the body.)
    let x = pos(v);
    if (extAttachFrame(v) == f + 1u) {
      let at = extAttach(v); let k = at.w; let r = at.xyz - c.xyz; let Fv = k * (x - at.xyz); let X = extCross(r);
      F += Fv; T += cross(r, Fv); mag += length(Fv) + length(cross(r, Fv)) / L;
      Hpp += k * IDENTITY; Hpt -= k * X; Htt -= k * (X * X);
    }
    let ct = extContactAt(f, x);
    if (ct.w > 0.0) {
      let n = ct.xyz; let r = x - (rc - ct.w) * n - c.xyz; let rn = cross(r, n);
      F -= kc * ct.w * n; T -= kc * ct.w * rn; mag += kc * ct.w * (length(n) + length(rn) / L);
      Hpp += kc * outer(n, n); Hpt += kc * outer(n, rn); Htt += kc * outer(rn, rn);
    }
    // The faces v owns (its corner 0): each point's penalty mu (kc/2) pen^2 on the body.
    for (var j = topo[P.topo0.x + v]; j < topo[P.topo0.x + v + 1u]; j++) {
      let entry = topo[P.topo0.y + j];
      if ((entry & 3u) != 0u) { continue; }
      let face = entry >> 2u; let cnt = extFaceCount(face);
      if (cnt == 0u) { continue; }
      let t = tris(face); let x0 = pos(t.x); let x1 = pos(t.y); let x2 = pos(t.z);
      for (var i = 0u; i < cnt; i++) {
        let tag = extFaceTag(face, i);
        if ((tag >> 3u) != f) { continue; }
        let w = extFaceWeights(tag & 7u); let xp = w.x * x0 + w.y * x1 + w.z * x2; let cp = extFaceContact(face, i);
        let n = cp.xyz; let r = xp - (rc - cp.w) * n - c.xyz; let rn = cross(r, n); let km = w.w * kc;
        F -= km * cp.w * n; T -= km * cp.w * rn; mag += km * cp.w * (length(n) + length(rn) / L);
        Hpp += km * outer(n, n); Hpt += km * outer(n, rn); Htt += km * outer(rn, rn);
      }
    }
    // Friction mu lambda f0(|T (x - c - R y)|): force g at the arm r = R y, blocks J^T Mf J with J = [I, -[r]x].
    for (var s = 0u; s < EXT_FRIC_SLOTS; s++) {
      let fr = extFric(v, s);
      if (fr.f == 0u) { break; }
      if (fr.f != f + 1u) { continue; }
      let o = ExtPose(c.xyz, q); let r = extFricArm(fr, o); let u = extFricSlip(fr, x, o); let fy = fr.ml * extF1OverY(length(u));
      let g = fy * u; let Mf = fy * (IDENTITY - outer(fr.n, fr.n)); let X = extCross(r); let rg = cross(r, g);
      F += g; T += rg; mag += length(g) + length(rg) / L;
      Hpp += Mf; Hpt -= Mf * X; Htt += transpose(X) * Mf * X;
    }
  }
  extBodyRed[lane][0] = vec4f(F, T.x); extBodyRed[lane][1] = vec4f(T.yz, Hpp[0].x, Hpp[0].y);
  extBodyRed[lane][2] = vec4f(Hpp[0].z, Hpp[1].y, Hpp[1].z, Hpp[2].z); extBodyRed[lane][3] = vec4f(Hpt[0], Hpt[1].x);
  extBodyRed[lane][4] = vec4f(Hpt[1].yz, Hpt[2].xy); extBodyRed[lane][5] = vec4f(Hpt[2].z, Htt[0].x, Htt[0].y, Htt[0].z);
  extBodyRed[lane][6] = vec4f(Htt[1].y, Htt[1].z, Htt[2].z, mag);
  workgroupBarrier();
  for (var stride = ${workgroup / 2}u; stride > 0u; stride >>= 1u) {
    if (lane < stride) { for (var k = 0u; k < 7u; k++) { extBodyRed[lane][k] += extBodyRed[lane + stride][k]; } }
    workgroupBarrier();
  }
  if (lane != 0u) { return; }
  if (!(body.x > 0.0)) {
    for (var k = ${CLOTH_EXT_FRAME.inverseLinear}u; k < ${CLOTH_EXT_FRAME.step + 2}u; k++) { state[base + k] = vec4f(0.0); }
    return;
  }
  let a = extBodyRed[0];
  let Fs = a[0].xyz; let Ts = vec3f(a[0].w, a[1].xy);
  let pp = mat3x3f(vec3f(a[1].z, a[1].w, a[2].x), vec3f(a[1].w, a[2].y, a[2].z), vec3f(a[2].x, a[2].z, a[2].w));
  let pt = mat3x3f(a[3].xyz, vec3f(a[3].w, a[4].xy), vec3f(a[4].zw, a[5].x));
  let tt = mat3x3f(vec3f(a[5].y, a[5].z, a[5].w), vec3f(a[5].z, a[6].x, a[6].y), vec3f(a[5].w, a[6].y, a[6].z));
  // Inertia about the prediction: m/dt^2 and Ih / dt^2 (the rotation's deviation as a rotation vector).
  let dt = P.extK.z; let w = 1.0 / (dt * dt);
  let ph = state[base + ${CLOTH_EXT_FRAME.predicted}u].xyz; let qh = state[base + ${CLOTH_EXT_FRAME.predictedOrientation}u];
  let theta = extRotVec(q, qh);
  let R = mat3x3f(qRot(qh, vec3f(1.0, 0.0, 0.0)), qRot(qh, vec3f(0.0, 1.0, 0.0)), qRot(qh, vec3f(0.0, 0.0, 1.0)));
  let Iw = R * mat3x3f(vec3f(body.y, 0.0, 0.0), vec3f(0.0, body.z, 0.0), vec3f(0.0, 0.0, body.w)) * transpose(R);
  let gl = body.x * w * (c.xyz - ph) - Fs; let ga = w * (Iw * theta) - Ts;
  // C, column-major in A[col * 6 + row], factored by Cholesky; then C^-1 column by column.
  var A: array<f32, 36>;
  for (var i = 0u; i < 3u; i++) {
    for (var j = 0u; j < 3u; j++) {
      A[j * 6u + i] = pp[j][i] + select(0.0, body.x * w, i == j);
      A[(j + 3u) * 6u + i] = pt[j][i];
      A[j * 6u + i + 3u] = pt[i][j];
      A[(j + 3u) * 6u + i + 3u] = tt[j][i] + w * Iw[j][i];
    }
  }
  for (var j = 0u; j < 6u; j++) {
    var d = A[j * 6u + j];
    for (var k = 0u; k < j; k++) { d -= A[k * 6u + j] * A[k * 6u + j]; }
    let l = sqrt(max(d, 1e-30)); A[j * 6u + j] = l;
    for (var i = j + 1u; i < 6u; i++) {
      var t = A[j * 6u + i];
      for (var k = 0u; k < j; k++) { t -= A[k * 6u + i] * A[k * 6u + j]; }
      A[j * 6u + i] = t / l;
    }
  }
  var inv: array<f32, 36>;
  for (var col = 0u; col < 6u; col++) {
    var b: array<f32, 6>;
    for (var i = 0u; i < 6u; i++) { b[i] = select(0.0, 1.0, i == col); }
    for (var i = 0u; i < 6u; i++) { var t = b[i]; for (var k = 0u; k < i; k++) { t -= A[k * 6u + i] * b[k]; } b[i] = t / A[i * 6u + i]; }
    for (var ii = 0u; ii < 6u; ii++) { let i = 5u - ii; var t = b[i]; for (var k = i + 1u; k < 6u; k++) { t -= A[i * 6u + k] * b[k]; } b[i] = t / A[i * 6u + i]; }
    for (var i = 0u; i < 6u; i++) { inv[col * 6u + i] = b[i]; }
  }
  // Blocks by columns: linear (rows 0-2, cols 0-2), cross (rows 0-2, cols 3-5), angular (rows 3-5, cols 3-5).
  for (var j = 0u; j < 3u; j++) {
    state[base + ${CLOTH_EXT_FRAME.inverseLinear}u + j] = vec4f(inv[j * 6u], inv[j * 6u + 1u], inv[j * 6u + 2u], 0.0);
    state[base + ${CLOTH_EXT_FRAME.inverseCross}u + j] = vec4f(inv[(j + 3u) * 6u], inv[(j + 3u) * 6u + 1u], inv[(j + 3u) * 6u + 2u], 0.0);
    state[base + ${CLOTH_EXT_FRAME.inverseAngular}u + j] = vec4f(inv[(j + 3u) * 6u + 3u], inv[(j + 3u) * 6u + 4u], inv[(j + 3u) * 6u + 5u], 0.0);
  }
  // Stationary: |g_l|^2 + |g_a / L|^2 within the Newton residual tolerance (the cloth's |P g|^2 test, newton1.z).
  let r2 = dot(gl, gl) + dot(ga, ga) / (L * L); let unsettled = r2 > bitcast<f32>(P.newton1.z);
  // Past the floor (gradientAngular .w, reported; the stop's flag under the 'floor' stop): past the tolerance AND past the body's
  // f32 floor, as the cloth's vertices (nwGradient's gFloor): 4 eps (|terms| + |C| |pose|), the terms the inertia's and
  // the summed forces' magnitudes (mag), the pose c and the rotation (a unit quaternion's, rounding at 1 rad). A heavy
  // body's tolerance (that of the cloth's weight) lies below what f32 resolves of its momentum balance.
  let Cpp = max(length(pp[0]), max(length(pp[1]), length(pp[2]))) + body.x * w;
  let Ctt = max(length(tt[0]), max(length(tt[1]), length(tt[2]))) + w * max(length(Iw[0]), max(length(Iw[1]), length(Iw[2])));
  let fl = 4.0 * EPS32 * (length(body.x * w * (c.xyz - ph)) + a[6].w + Cpp * length(c.xyz));
  let fa = 4.0 * EPS32 * (length(w * (Iw * theta)) + Ctt) / L;
  let pastFloor = unsettled && r2 > fl * fl + fa * fa;
  // The stop's flag (extUnsettled): past the tolerance alone under the 'tolerance' stop, past the floor too under 'floor'.
  state[base + ${CLOTH_EXT_FRAME.gradient}u] = vec4f(gl, select(0.0, 1.0, select(unsettled, pastFloor, P.newton4.w != 0u)));
  state[base + ${CLOTH_EXT_FRAME.gradientAngular}u] = vec4f(ga, select(0.0, 1.0, pastFloor));
  let z = extInverse(f, ExtTwist(gl, ga));
  state[base + ${CLOTH_EXT_FRAME.rhs}u] = vec4f(z.l, 0.0); state[base + ${CLOTH_EXT_FRAME.rhs + 1}u] = vec4f(z.a, 0.0);
  state[base + ${CLOTH_EXT_FRAME.step}u] = vec4f(0.0); state[base + ${CLOTH_EXT_FRAME.step + 1}u] = vec4f(0.0);
}
`;
}
