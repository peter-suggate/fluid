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
 * - body contact: a penalty E = (kc/2)(r - d)^2 while the signed distance d of x to a frame's analytic shape (sphere,
 *   capsule, cylinder, box) is under the cloth's contact radius r, valid through penetration (no barrier: the frame is
 *   another solver's body, so no filter bounds the cloth against it), with Gauss-Newton Hessian kc n n^T;
 * - drag: netting's quadratic drag on the relative velocity w = v - u (Loland), normal and tangential to the sheet,
 *   f = -c_n |w_n| w_n - c_t |w_t| w_t with c = rho_w C A_v / 2 x the wet fraction, from the convex dissipation
 *   potential h~ (c_n |w_n|^3 + c_t |w_t|^3) / 3 in x (v = (x - x^) / h~, the step's own velocity; the normal frozen at
 *   the step start, the fluid velocity u and the wet fraction sampled at the step start: lane N's fluid sampler);
 * - buoyancy: the displaced water's weight rho_w g m_v / rho_material x the wet fraction, a constant force in the step.
 *
 * Frames are the poses of rigid bodies over the step (start and end; the end pose starts as the body's own prediction,
 * its velocity over dt, since the body integrates after the cloth). A dynamic body (a frame with mass) is a block of
 * the same implicit step: after each Newton iteration extBody takes one Newton step of the body's own objective, its
 * inertia (M/dt^2 about the prediction) plus the attachment and contact energies at the cloth's iterate, and moves the
 * end pose (block Gauss-Seidel on the joint problem). So a light body pressed by a stiff net, or a pole carrying it,
 * yields within the step instead of taking the penalty explicitly (which is unstable once kc dt^2 / m is past a few). After the step extEnd sums each frame's reaction
 * impulse dt F (attachment springs and contact penalties at the step's final pose, the torque about the frame's end
 * position), deterministically (one workgroup a frame, no atomics), and marks each vertex whose body contact switched
 * on, which restarts the BDF2 history exactly as an OGC contact onset does.
 *
 * Storage: no new binding (the solver's stages are at the M1's 10 storage buffers); the external region sits in the
 * solver's `state` buffer after its clock record: four per-vertex segments and the frame table.
 */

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
} as const;
export const CLOTH_EXT_SEGMENTS = 4;
/** Frames one document's table holds. */
export const CLOTH_EXT_FRAMES = 16;
/** vec4 records a frame. */
export const CLOTH_EXT_FRAME_RECORDS = 10;
/** Records of a frame: end position (xyz, cloth-local) and shape kind (w); end orientation (quaternion xyzw); shape
 * dimensions (xyz) and contact reach (w, the shape's bounding radius; 0: no contact with this frame); start position
 * (xyz) and anchors pending (w: 1 the step that begins an attachment to it); start orientation; the reaction's linear
 * impulse (xyz, N s) and angular impulse about the end position (xyz, N m s), written by extEnd; the body's mass (x,
 * kg; 0: kinematic, its end pose given) and principal inertia in its own axes (yzw, kg m^2); the body's predicted end
 * position (its own velocity over dt) and orientation, from which extBody moves the end pose. */
export const CLOTH_EXT_FRAME = { end: 0, endOrientation: 1, shape: 2, start: 3, startOrientation: 4, linear: 5, angular: 6, body: 7, predicted: 8, predictedOrientation: 9 } as const;
/** Shape kinds: dimensions are a sphere's (radius), a capsule's (radius, half segment along y), a cylinder's (radius,
 * half height along y) or a box's half extents. */
export const CLOTH_EXT_SHAPE = { none: 0, sphere: 1, capsule: 2, cylinder: 3, box: 4 } as const;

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
// Frame f's contact with x (cloth-local): the outward normal and the penetration r - d (w > 0 in contact, else zero).
fn extContactAt(f: u32, x: vec3f) -> vec4f {
  let s = extFrame(f, ${CLOTH_EXT_FRAME.shape}u);
  if (!(s.w > 0.0)) { return vec4f(0.0); }
  let e = extFrame(f, ${CLOTH_EXT_FRAME.end}u); let r = P.extK.y; let rel = x - e.xyz; let reach = s.w + r;
  if (dot(rel, rel) >= reach * reach) { return vec4f(0.0); }
  let q = extFrame(f, ${CLOTH_EXT_FRAME.endOrientation}u); let sd = extShape(u32(e.w), s.xyz, qInvRot(q, rel));
  let pen = r - sd.w;
  if (!(pen > 0.0)) { return vec4f(0.0); }
  return vec4f(qRot(q, sd.xyz), pen);
}
// Vertex v's attachment: its target in the frame's end pose (xyz) and spring stiffness (w; 0: not attached).
fn extAttach(v: u32) -> vec4f {
  let a = state[extSeg(EXT_ATT, v)];
  if (!(a.w > 0.0)) { return vec4f(0.0); }
  let f = u32(state[extSeg(EXT_TERM, v)].x) - 1u;
  return vec4f(qRot(extFrame(f, ${CLOTH_EXT_FRAME.endOrientation}u), a.xyz) + extFrame(f, ${CLOTH_EXT_FRAME.end}u).xyz, a.w * referenceStiffness(v));
}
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
// The external terms' energy at vertex v at xv, measured from the step start x_t where a term is linear (buoyancy).
fn extEnergy(v: u32, xv: vec3f) -> f32 {
  if (P.ext.z == 0u) { return 0.0; }
  var e = 0.0;
  let at = extAttach(v);
  if (at.w > 0.0) { let r = xv - at.xyz; e += 0.5 * at.w * dot(r, r); }
  let kc = P.extK.x;
  for (var f = 0u; f < P.ext.y; f++) { let c = extContactAt(f, xv); if (c.w > 0.0) { e += 0.5 * kc * c.w * c.w; } }
  let fl = state[extSeg(EXT_FLUID, v)];
  if (fl.w > 0.0) {
    let t = state[extSeg(EXT_TERM, v)]; let h = hEff();
    let w = (xv - state[seg(S_XHAT, v)].xyz) / h - fl.xyz; let n = state[seg(S_NORMAL, v)].xyz;
    let wn = dot(w, n); let lt = length(w - wn * n);
    e += h * fl.w * (t.y * abs(wn) * wn * wn + t.z * lt * lt * lt) / 3.0 - fl.w * t.w * dot(extUp(), xv - state[seg(S_XT, v)].xyz);
  }
  return e;
}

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

// Step end, after the last Newton iteration: workgroups [0, frames) sum their frame's reaction over every vertex (the
// attachment springs and the contact penalties at the final pose, as impulses over the step, torque about the frame's
// end position); the rest take a vertex each, record whether it touches a frame and raise the BDF2 restart's onset
// (this step) and restart (the next) words where that contact switched on.
var<workgroup> extLin: array<vec3f, ${workgroup}>;
var<workgroup> extAng: array<vec3f, ${workgroup}>;
@compute @workgroup_size(${workgroup}) fn extEnd(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) lane: u32) {
  if (P.ext.z == 0u) { return; }
  if (wg.x >= P.ext.y) {
    let v = (wg.x - P.ext.y) * ${workgroup}u + lane;
    if (v < P.n.x) {
      let x = pos(v); var touching = false;
      for (var f = 0u; f < P.ext.y; f++) { if (extContactAt(f, x).w > 0.0) { touching = true; } }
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
  }
  extLin[lane] = lin; extAng[lane] = ang;
  workgroupBarrier();
  for (var stride = ${workgroup / 2}u; stride > 0u; stride >>= 1u) {
    if (lane < stride) { extLin[lane] += extLin[lane + stride]; extAng[lane] += extAng[lane + stride]; }
    workgroupBarrier();
  }
  if (lane == 0u) {
    let base = P.ext.w + f * EXT_FR; let dt = P.extK.z;
    state[base + ${CLOTH_EXT_FRAME.linear}u] = vec4f(dt * extLin[0], 0.0);
    state[base + ${CLOTH_EXT_FRAME.angular}u] = vec4f(dt * extAng[0], 0.0);
  }
}

// After each Newton iteration: workgroup f takes one Newton step of dynamic frame f's own objective at the cloth's
// iterate (block Gauss-Seidel), in the body's twist (dp, dtheta) about its current end pose c, q:
//   (M/dt^2 + H) [dp; dtheta] = [F; tau] - M/dt^2 [c - p^; theta(q q^-1)]
// with M = diag(m I, R I_body R^T), and F, tau, H the attachments' and contacts' generalized force on the body and
// their Gauss-Newton Hessian, summed over every vertex deterministically. A kinematic frame (mass 0) keeps its pose.
var<workgroup> extBodyRed: array<array<vec4f, 7>, ${workgroup}>;
fn extCross(r: vec3f) -> mat3x3f { return mat3x3f(vec3f(0.0, r.z, -r.y), vec3f(-r.z, 0.0, r.x), vec3f(r.y, -r.x, 0.0)); }
@compute @workgroup_size(${workgroup}) fn extBody(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) lane: u32) {
  let f = wg.x;
  if (P.ext.z == 0u || f >= P.ext.y) { return; }
  // (A kinematic frame still runs the reduction: its mass is storage, so returning before the barriers would not be
  // uniform; it only skips the solve.)
  let base = P.ext.w + f * EXT_FR; let body = state[base + ${CLOTH_EXT_FRAME.body}u];
  let c = state[base + ${CLOTH_EXT_FRAME.end}u]; let q = state[base + ${CLOTH_EXT_FRAME.endOrientation}u]; let kc = P.extK.x; let rc = P.extK.y;
  // Lane sums: force (3), torque (3), and the 6x6 Hessian's blocks Hpp (6, symmetric), Hpt (9), Htt (6, symmetric).
  var F = vec3f(0.0); var T = vec3f(0.0); var Hpp = mat3x3f(); var Hpt = mat3x3f(); var Htt = mat3x3f();
  for (var v = lane; v < P.n.x; v += ${workgroup}u) {
    let x = pos(v);
    if (state[extSeg(EXT_ATT, v)].w > 0.0 && u32(state[extSeg(EXT_TERM, v)].x) == f + 1u) {
      let at = extAttach(v); let k = at.w; let r = at.xyz - c.xyz; let Fv = k * (x - at.xyz); let X = extCross(r);
      F += Fv; T += cross(r, Fv);
      Hpp += k * IDENTITY; Hpt -= k * X; Htt -= k * (X * X);
    }
    let ct = extContactAt(f, x);
    if (ct.w > 0.0) {
      let n = ct.xyz; let r = x - (rc - ct.w) * n - c.xyz; let rn = cross(r, n);
      F -= kc * ct.w * n; T -= kc * ct.w * rn;
      Hpp += kc * outer(n, n); Hpt += kc * outer(n, rn); Htt += kc * outer(rn, rn);
    }
  }
  extBodyRed[lane][0] = vec4f(F, T.x); extBodyRed[lane][1] = vec4f(T.yz, Hpp[0].x, Hpp[0].y);
  extBodyRed[lane][2] = vec4f(Hpp[0].z, Hpp[1].y, Hpp[1].z, Hpp[2].z); extBodyRed[lane][3] = vec4f(Hpt[0], Hpt[1].x);
  extBodyRed[lane][4] = vec4f(Hpt[1].yz, Hpt[2].xy); extBodyRed[lane][5] = vec4f(Hpt[2].z, Htt[0].x, Htt[0].y, Htt[0].z);
  extBodyRed[lane][6] = vec4f(Htt[1].y, Htt[1].z, Htt[2].z, 0.0);
  workgroupBarrier();
  for (var stride = ${workgroup / 2}u; stride > 0u; stride >>= 1u) {
    if (lane < stride) { for (var k = 0u; k < 7u; k++) { extBodyRed[lane][k] += extBodyRed[lane + stride][k]; } }
    workgroupBarrier();
  }
  if (lane != 0u || !(body.x > 0.0)) { return; }
  let a = extBodyRed[0];
  let Fs = a[0].xyz; let Ts = vec3f(a[0].w, a[1].xy);
  let pp = mat3x3f(vec3f(a[1].z, a[1].w, a[2].x), vec3f(a[1].w, a[2].y, a[2].z), vec3f(a[2].x, a[2].z, a[2].w));
  let pt = mat3x3f(a[3].xyz, vec3f(a[3].w, a[4].xy), vec3f(a[4].zw, a[5].x));
  let tt = mat3x3f(vec3f(a[5].y, a[5].z, a[5].w), vec3f(a[5].z, a[6].x, a[6].y), vec3f(a[5].w, a[6].y, a[6].z));
  // Inertia about the prediction: m/dt^2 and R I_body R^T / dt^2 (the rotation's deviation as a rotation vector).
  let dt = P.extK.z; let w = 1.0 / (dt * dt);
  let ph = state[base + ${CLOTH_EXT_FRAME.predicted}u].xyz; let qh = state[base + ${CLOTH_EXT_FRAME.predictedOrientation}u];
  var e = vec4f(qh.w * q.xyz - q.w * qh.xyz - cross(q.xyz, qh.xyz), q.w * qh.w + dot(q.xyz, qh.xyz));
  if (e.w < 0.0) { e = -e; }
  let s = length(e.xyz); let theta = select(vec3f(0.0), e.xyz * (2.0 * atan2(s, e.w) / s), s > 1e-12);
  let R = mat3x3f(qRot(q, vec3f(1.0, 0.0, 0.0)), qRot(q, vec3f(0.0, 1.0, 0.0)), qRot(q, vec3f(0.0, 0.0, 1.0)));
  let Iw = R * mat3x3f(vec3f(body.y, 0.0, 0.0), vec3f(0.0, body.z, 0.0), vec3f(0.0, 0.0, body.w)) * transpose(R);
  // The 6x6 system, column-major in A[col * 6 + row], solved by Cholesky.
  var A: array<f32, 36>; var b: array<f32, 6>;
  let rp = Fs - body.x * w * (c.xyz - ph); let rt = Ts - w * (Iw * theta);
  for (var i = 0u; i < 3u; i++) {
    b[i] = rp[i]; b[i + 3u] = rt[i];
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
  for (var i = 0u; i < 6u; i++) { var t = b[i]; for (var k = 0u; k < i; k++) { t -= A[k * 6u + i] * b[k]; } b[i] = t / A[i * 6u + i]; }
  for (var ii = 0u; ii < 6u; ii++) { let i = 5u - ii; var t = b[i]; for (var k = i + 1u; k < 6u; k++) { t -= A[i * 6u + k] * b[k]; } b[i] = t / A[i * 6u + i]; }
  let dp = vec3f(b[0], b[1], b[2]); let dth = vec3f(b[3], b[4], b[5]); let an = length(dth);
  let dq = select(vec4f(0.0, 0.0, 0.0, 1.0), vec4f(dth * (sin(0.5 * an) / an), cos(0.5 * an)), an > 1e-12);
  let nq = vec4f(dq.w * q.xyz + q.w * dq.xyz + cross(dq.xyz, q.xyz), dq.w * q.w - dot(dq.xyz, q.xyz));
  state[base + ${CLOTH_EXT_FRAME.end}u] = vec4f(c.xyz + dp, c.w);
  state[base + ${CLOTH_EXT_FRAME.endOrientation}u] = normalize(nq);
}
`;
}
