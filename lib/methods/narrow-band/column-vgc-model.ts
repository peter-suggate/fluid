// The vertical-Galerkin column (VGC-3) Float64 reference: a test oracle for the column kernels (brick-column.wgsl.ts),
// never a CPU solve. Design: fluid-scratch/lod/c1/column-design.md; prototype col2d.mts (E2, go 2026-12-02).
//
// Calm water as columns on a horizontal grid of 4h cells (dx), per column c:
//   phi_c(y) = psi_c + sum_m chi_{c,m} F_m(y; eta_c),   F_m(y; e) = cosh(k_m y) / cosh(k_m e) - 1   (y from the floor)
// so F_m(eta) = 0 (psi is the surface potential) and F_m' = 0 at the floor. The discrete kinetic energy is
//   K = sum_c (a/2) int_lo^eta_c (sum_m chi F_m')^2 dy                         a = the column's footprint
//     + sum_faces (w/(2 dx)) int_lo^eta_f (phi_d(y) - phi_c(y))^2 dy           w = face width, eta_f = the faces' mean
//   lo = 0 at full depth. Truncated (yB > 0, a 16h plane): modes over [yB, eta], 16h FV cells below (two-point rows,
//   as the engine's composite rows), and per column the seam (a/2) T (phi_c(yB) - phi_cell)^2, T = 2/16h.
// The Hamiltonian is H = K + sum_c a g (eta_c - hs)^2 / 2; the interior unknowns w = (chi, 16h cells) minimise K given
// (psi, eta), one SPD solve per step. A step (the engine's order, one stage, no substeps):
//   z_e = 2 z^n - z^{n-1}                       (the extrapolated state; z^{n-1} = z^n on the first step)
//   psi' = psi - dt (g (eta - hs) + (1/a) dK/deta(z_e))          (partial at fixed psi, chi)
//   w'   = argmin K(eta^n; psi', w)
//   eta' = eta + (dt/a) dK/dpsi(z')                              (flux form: K sees psi only through face
//                                                                  differences, so the volume is exact)
// All integrals are closed form: with G_m = F_m + 1 = c_m (e^{k(y - e)} + e^{-k(y + e)}), c_m = 1/(1 + e^{-2 k e}),
// every product is a sum of exponentials, and dG/de = -k tanh(k e) G, so dK/deta needs only the same integrals.
// The x-z slice (slice: true, nz = 1) is the per-unit-width form of col2d.mts (footprint dx x 1, 16h cells 16h x 1).

export const VGC_KAPPAS: readonly number[] = [0.25, 1.2, 6];
export const VGC_D16 = 0.8;
export const VGC_G = 9.80665;

export interface VgcConfig {
  nx: number; nz: number; dx: number;
  /** Per-unit-width x-y slice (nz must be 1). */
  slice?: boolean;
  /** Mean surface height above the floor. */
  hs: number;
  /** The truncation plane (0 = full depth; otherwise a 16h plane, with 16h FV cells below). */
  yB: number;
  kappas?: readonly number[];
  dt?: number; g?: number;
}

export interface VgcModel {
  cfg: Required<VgcConfig>;
  nc: number; nm: number; n16: number; nr16: number; n: number;
  /** Column footprint, x-face width, z-face width (per unit length), 16h cell z width. */
  area: number; wx: number; wz: number; w16: number;
  eta: Float64Array;
  /** psi (nc) | chi (nc x nm, column-major by column) | 16h cells (n16, row 0 at the floor). */
  z: Float64Array;
  zPrev: Float64Array | undefined;
  steps: number;
}

export function createVgc(config: VgcConfig, eta0: ArrayLike<number>): VgcModel {
  const cfg: Required<VgcConfig> = { slice: false, kappas: VGC_KAPPAS, dt: 1 / 60, g: VGC_G, ...config };
  const { nx, nz, dx, slice, yB, hs } = cfg;
  if (!(nx >= 1 && nz >= 1 && Number.isInteger(nx) && Number.isInteger(nz))) throw new Error(`VGC: bad grid ${nx} x ${nz}`);
  if (slice && nz !== 1) throw new Error("VGC: a slice has nz = 1");
  if (!(hs > yB && yB >= 0)) throw new Error(`VGC: need 0 <= yB < hs (yB ${yB}, hs ${hs})`);
  const nr16 = Math.round(yB / VGC_D16);
  if (yB > 0) {
    if (Math.abs(yB / VGC_D16 - nr16) > 1e-9) throw new Error(`VGC: the truncation plane ${yB} is not a 16h plane`);
    const per = Math.round(VGC_D16 / dx);
    if (Math.abs(per * dx - VGC_D16) > 1e-12 || nx % per || (!slice && nz % per)) throw new Error("VGC: 16h cells need whole 4x4 column blocks");
  }
  if (eta0.length !== nx * nz) throw new Error(`VGC: eta0 has ${eta0.length} values, grid ${nx * nz}`);
  const nc = nx * nz, nm = cfg.kappas.length, per = Math.round(VGC_D16 / dx);
  const n16 = yB > 0 ? nr16 * (nx / per) * (slice ? 1 : nz / per) : 0;
  const wzc = slice ? 1 : dx;
  return {
    cfg, nc, nm, n16, nr16, n: nc * (1 + nm) + n16,
    area: dx * wzc, wx: wzc, wz: slice ? 0 : dx, w16: slice ? 1 : VGC_D16,
    eta: Float64Array.from(eta0), z: new Float64Array(nc * (1 + nm) + n16), zPrev: undefined, steps: 0,
  };
}

export const vgcChi = (m: VgcModel, c: number, k: number) => m.nc + c * m.nm + k;
/** The 16h cell under column c, row r (0 at the floor). */
export function vgcCell(m: VgcModel, c: number, r: number) {
  const per = Math.round(VGC_D16 / m.cfg.dx), bx = m.cfg.nx / per, ix = c % m.cfg.nx, iz = Math.floor(c / m.cfg.nx);
  return m.nc * (1 + m.nm) + (r * (m.cfg.slice ? 1 : m.cfg.nz / per) + Math.floor(iz / per)) * bx + Math.floor(ix / per);
}

/** int_lo^hi exp(s y + r) dy, with the exponent passed as (s, r) so that s y + r stays O(1) near the surface. */
function expInt(s: number, r: number, lo: number, hi: number) {
  return s === 0 ? (hi - lo) * Math.exp(r) : (Math.exp(s * hi + r) - Math.exp(s * lo + r)) / s;
}
const cOf = (k: number, e: number) => 1 / (1 + Math.exp(-2 * k * e));
/** G(y; e) = F + 1. */
export const vgcG = (k: number, y: number, e: number) => cOf(k, e) * (Math.exp(k * (y - e)) + Math.exp(-k * (y + e)));
/** S(y; e) = dG/dy. */
export const vgcS = (k: number, y: number, e: number) => k * cOf(k, e) * (Math.exp(k * (y - e)) - Math.exp(-k * (y + e)));
/** int_lo^hi G_a(y; ea) dy. */
function intG(k: number, e: number, lo: number, hi: number) {
  return cOf(k, e) * (expInt(k, -k * e, lo, hi) + expInt(-k, -k * e, lo, hi));
}
/** int_lo^hi G_a(y; ea) G_b(y; eb) dy (sign -1: S_a S_b / (ka kb)). */
function intGG(ka: number, ea: number, kb: number, eb: number, lo: number, hi: number, sign: 1 | -1) {
  const r = -ka * ea - kb * eb;
  return cOf(ka, ea) * cOf(kb, eb) * (expInt(ka + kb, r, lo, hi) + sign * expInt(ka - kb, r, lo, hi)
    + sign * expInt(kb - ka, r, lo, hi) + expInt(-ka - kb, r, lo, hi));
}
const lam = (k: number, e: number) => k * Math.tanh(k * e);

/**
 * One face's basis Gram over [lo, top]: basis g = [1, G_c(1..nm; ec), G_d(1..nm; ed)] and the face difference
 * phi_d - phi_c = sum_n coef_n g_n with coef = [p0_d - p0_c, -chi_c, chi_d], p0 = psi - sum chi.
 */
function faceGram(ks: readonly number[], ec: number, ed: number, lo: number, top: number) {
  const nm = ks.length, nb = 1 + 2 * nm, M = new Float64Array(nb * nb);
  const kOf = (n: number) => (n <= nm ? ks[n - 1]! : ks[n - 1 - nm]!), eOf = (n: number) => (n <= nm ? ec : ed);
  for (let a = 0; a < nb; a++) for (let b = a; b < nb; b++) {
    const v = a === 0 && b === 0 ? top - lo : a === 0 ? intG(kOf(b), eOf(b), lo, top) : intGG(kOf(a), eOf(a), kOf(b), eOf(b), lo, top, 1);
    M[a * nb + b] = v; M[b * nb + a] = v;
  }
  return M;
}
/** The face coefficient map coef = T u, u = [psi_c, chi_c, psi_d, chi_d]. */
function faceT(nm: number) {
  const nb = 1 + 2 * nm, nu = 2 + 2 * nm, T = new Float64Array(nb * nu);
  T[0 * nu + 0] = -1; T[0 * nu + 1 + nm] = 1;
  for (let k = 0; k < nm; k++) {
    T[0 * nu + 1 + k] = 1; T[0 * nu + 2 + nm + k] = -1; // p0 terms
    T[(1 + k) * nu + 1 + k] = -1; T[(1 + nm + k) * nu + 2 + nm + k] = 1;
  }
  return T;
}

type Face = { c: number; d: number; w: number };
function faces(m: VgcModel): Face[] {
  const { nx, nz } = m.cfg, out: Face[] = [];
  for (let iz = 0; iz < nz; iz++) for (let ix = 0; ix < nx; ix++) {
    const c = iz * nx + ix;
    if (ix + 1 < nx) out.push({ c, d: c + 1, w: m.wx });
    if (iz + 1 < nz) out.push({ c, d: c + nx, w: m.wz });
  }
  return out;
}
const colIds = (m: VgcModel, c: number) => [c, ...Array.from({ length: m.nm }, (_, k) => vgcChi(m, c, k))];
const top = (m: VgcModel, et: ArrayLike<number>, f: Face) => 0.5 * (et[f.c]! + et[f.d]!);

/** The dense kinetic-energy matrix A(eta): K = z^T A z / 2. */
export function vgcAssemble(m: VgcModel, et: ArrayLike<number> = m.eta): Float64Array {
  const { n, nm, nc } = m, ks = m.cfg.kappas, lo = m.cfg.yB, dx = m.cfg.dx, A = new Float64Array(n * n);
  const add = (a: number, b: number, v: number) => { A[a * n + b] += v; };
  for (let c = 0; c < nc; c++) { // vertical
    for (let a = 0; a < nm; a++) for (let b = 0; b < nm; b++) {
      add(vgcChi(m, c, a), vgcChi(m, c, b), m.area * ks[a]! * ks[b]! * intGG(ks[a]!, et[c]!, ks[b]!, et[c]!, lo, et[c]!, -1));
    }
  }
  const T = faceT(nm), nb = 1 + 2 * nm, nu = 2 + 2 * nm;
  for (const f of faces(m)) {
    const M = faceGram(ks, et[f.c]!, et[f.d]!, lo, top(m, et, f)), ids = [...colIds(m, f.c), ...colIds(m, f.d)], s = f.w / dx;
    for (let i = 0; i < nu; i++) for (let j = 0; j < nu; j++) {
      let v = 0; for (let a = 0; a < nb; a++) { const ta = T[a * nu + i]!; if (ta) for (let b = 0; b < nb; b++) v += ta * M[a * nb + b]! * T[b * nu + j]!; }
      if (v) add(ids[i]!, ids[j]!, s * v);
    }
  }
  if (m.n16) {
    const ts = m.area * 2 / VGC_D16;
    for (let c = 0; c < nc; c++) { // seam: phi_c(yB) = psi + sum chi F(yB) to the cell centre under it
      const ids = [...colIds(m, c), vgcCell(m, c, m.nr16 - 1)], bv = [1, ...ks.map((k) => vgcG(k, lo, et[c]!) - 1), -1];
      for (let a = 0; a < ids.length; a++) for (let b = 0; b < ids.length; b++) add(ids[a]!, ids[b]!, ts * bv[a]! * bv[b]!);
    }
    const pair = (a: number, b: number, t: number) => { add(a, a, t); add(b, b, t); add(a, b, -t); add(b, a, -t); };
    const per = Math.round(VGC_D16 / dx), bx = m.cfg.nx / per, bz = m.cfg.slice ? 1 : m.cfg.nz / per, id0 = nc * (1 + nm);
    for (let r = 0; r < m.nr16; r++) for (let j = 0; j < bz; j++) for (let i = 0; i < bx; i++) {
      const id = id0 + (r * bz + j) * bx + i;
      if (i + 1 < bx) pair(id, id + 1, m.w16);
      if (j + 1 < bz) pair(id, id + bx, VGC_D16);
      if (r + 1 < m.nr16) pair(id, id + bx * bz, m.w16);
    }
  }
  return A;
}

/** A(eta) z, matrix-free (face-local: for grids too large for vgcAssemble). */
export function vgcApply(m: VgcModel, z: ArrayLike<number>, et: ArrayLike<number> = m.eta): Float64Array {
  const { n, nm, nc } = m, ks = m.cfg.kappas, lo = m.cfg.yB, dx = m.cfg.dx, out = new Float64Array(n);
  for (let c = 0; c < nc; c++) for (let a = 0; a < nm; a++) for (let b = 0; b < nm; b++) {
    out[vgcChi(m, c, a)] += m.area * ks[a]! * ks[b]! * intGG(ks[a]!, et[c]!, ks[b]!, et[c]!, lo, et[c]!, -1) * z[vgcChi(m, c, b)]!;
  }
  const T = faceT(nm), nb = 1 + 2 * nm, nu = 2 + 2 * nm;
  for (const f of faces(m)) {
    const M = faceGram(ks, et[f.c]!, et[f.d]!, lo, top(m, et, f)), ids = [...colIds(m, f.c), ...colIds(m, f.d)], s = f.w / dx;
    const coef = new Float64Array(nb), r = new Float64Array(nb);
    for (let a = 0; a < nb; a++) for (let i = 0; i < nu; i++) coef[a] += T[a * nu + i]! * z[ids[i]!]!;
    for (let a = 0; a < nb; a++) for (let b = 0; b < nb; b++) r[a] += M[a * nb + b]! * coef[b]!;
    for (let i = 0; i < nu; i++) { let v = 0; for (let a = 0; a < nb; a++) v += T[a * nu + i]! * r[a]!; out[ids[i]!] += s * v; }
  }
  if (m.n16) throw new Error("VGC: vgcApply covers full depth only (the 16h cells are vgcAssemble's)");
  return out;
}

/** dK/deta_c at fixed (psi, chi, 16h cells), analytic. */
export function vgcDkDeta(m: VgcModel, z: ArrayLike<number>, et: ArrayLike<number> = m.eta): Float64Array {
  const { nm, nc } = m, ks = m.cfg.kappas, lo = m.cfg.yB, dx = m.cfg.dx, out = new Float64Array(nc);
  for (let c = 0; c < nc; c++) { // vertical: (a/2) [ (sum chi S(e))^2 - sum chi_a chi_b (lam_a + lam_b) V_ab ]
    const e = et[c]!; let top2 = 0, rest = 0;
    for (let a = 0; a < nm; a++) top2 += z[vgcChi(m, c, a)]! * vgcS(ks[a]!, e, e);
    for (let a = 0; a < nm; a++) for (let b = 0; b < nm; b++) {
      rest += z[vgcChi(m, c, a)]! * z[vgcChi(m, c, b)]! * (lam(ks[a]!, e) + lam(ks[b]!, e)) * ks[a]! * ks[b]! * intGG(ks[a]!, e, ks[b]!, e, lo, e, -1);
    }
    out[c] += 0.5 * m.area * (top2 * top2 - rest);
  }
  const T = faceT(nm), nb = 1 + 2 * nm, nu = 2 + 2 * nm;
  for (const f of faces(m)) {
    const ec = et[f.c]!, ed = et[f.d]!, t = top(m, et, f), M = faceGram(ks, ec, ed, lo, t), s = f.w / dx;
    const u = [...colIds(m, f.c), ...colIds(m, f.d)].map((id) => z[id]!);
    const coef = new Float64Array(nb); for (let a = 0; a < nb; a++) for (let i = 0; i < nu; i++) coef[a] += T[a * nu + i]! * u[i]!;
    let dt = coef[0]!; for (let a = 1; a < nb; a++) dt += coef[a]! * vgcG(ks[(a - 1) % nm]!, t, a <= nm ? ec : ed);
    const lc = (a: number) => (a >= 1 && a <= nm ? lam(ks[a - 1]!, ec) : 0), ld = (a: number) => (a > nm ? lam(ks[a - 1 - nm]!, ed) : 0);
    let rc = 0, rd = 0;
    for (let a = 0; a < nb; a++) for (let b = 0; b < nb; b++) { const q = coef[a]! * coef[b]! * M[a * nb + b]!; rc += (lc(a) + lc(b)) * q; rd += (ld(a) + ld(b)) * q; }
    out[f.c] += 0.5 * s * (0.5 * dt * dt - rc);
    out[f.d] += 0.5 * s * (0.5 * dt * dt - rd);
  }
  if (m.n16) {
    const ts = m.area * 2 / VGC_D16;
    for (let c = 0; c < nc; c++) {
      const e = et[c]!; let phiB = z[c]!, dphi = 0;
      for (let a = 0; a < nm; a++) { const G = vgcG(ks[a]!, lo, e); phiB += z[vgcChi(m, c, a)]! * (G - 1); dphi -= z[vgcChi(m, c, a)]! * lam(ks[a]!, e) * G; }
      out[c] += ts * (phiB - z[vgcCell(m, c, m.nr16 - 1)]!) * dphi;
    }
  }
  return out;
}

function cholesky(n: number, A: Float64Array) {
  for (let j = 0; j < n; j++) {
    let s = A[j * n + j]!; for (let k = 0; k < j; k++) s -= A[j * n + k]! ** 2;
    if (!(s > 0)) throw new Error(`VGC: the interior block is not SPD at ${j} (${s})`);
    const d = Math.sqrt(s); A[j * n + j] = d;
    for (let i = j + 1; i < n; i++) { let t = A[i * n + j]!; for (let k = 0; k < j; k++) t -= A[i * n + k]! * A[j * n + k]!; A[i * n + j] = t / d; }
  }
}
function cholSolve(n: number, L: Float64Array, b: Float64Array) {
  for (let i = 0; i < n; i++) { let s = b[i]!; for (let k = 0; k < i; k++) s -= L[i * n + k]! * b[k]!; b[i] = s / L[i * n + i]!; }
  for (let i = n - 1; i >= 0; i--) { let s = b[i]!; for (let k = i + 1; k < n; k++) s -= L[k * n + i]! * b[k]!; b[i] = s / L[i * n + i]!; }
}
/** Interior solve in place: w = argmin K given psi = z[0:nc]. */
export function vgcSolveInterior(m: VgcModel, A: Float64Array, z: Float64Array) {
  const { n, nc } = m, nw = n - nc, L = new Float64Array(nw * nw), r = new Float64Array(nw);
  for (let a = 0; a < nw; a++) {
    for (let b = 0; b < nw; b++) L[a * nw + b] = A[(nc + a) * n + nc + b]!;
    let s = 0; for (let b = 0; b < nc; b++) s -= A[(nc + a) * n + b]! * z[b]!; r[a] = s;
  }
  cholesky(nw, L); cholSolve(nw, L, r);
  z.set(r, nc);
}
export function vgcMul(A: Float64Array, z: ArrayLike<number>, rows: number, n: number) {
  const out = new Float64Array(rows);
  for (let a = 0; a < rows; a++) { let s = 0; for (let b = 0; b < n; b++) s += A[a * n + b]! * z[b]!; out[a] = s; }
  return out;
}

/** One step (see the header). */
export function vgcStep(m: VgcModel) {
  const { n, nc, area } = m, { dt, g, hs } = m.cfg, A = vgcAssemble(m), ze = new Float64Array(n);
  for (let a = 0; a < n; a++) ze[a] = 2 * m.z[a]! - (m.zPrev ? m.zPrev[a]! : m.z[a]!);
  m.zPrev = m.z.slice();
  const dK = vgcDkDeta(m, ze);
  for (let c = 0; c < nc; c++) m.z[c] = m.z[c]! - dt * (g * (m.eta[c]! - hs) + dK[c]! / area);
  vgcSolveInterior(m, A, m.z);
  const fl = vgcMul(A, m.z, nc, n);
  for (let c = 0; c < nc; c++) m.eta[c] += dt * fl[c]! / area;
  if (!m.eta.every(Number.isFinite)) throw new Error(`VGC: blew up at step ${m.steps + 1}`);
  m.steps++;
}

/** H at (eta, psi) with the optimal interior (one extra solve: a diagnostic). */
export function vgcEnergy(m: VgcModel) {
  const A = vgcAssemble(m), z = m.z.slice();
  vgcSolveInterior(m, A, z);
  const r = vgcMul(A, z, m.n, m.n); let E = 0;
  for (let a = 0; a < m.n; a++) E += 0.5 * z[a]! * r[a]!;
  for (let c = 0; c < m.nc; c++) E += 0.5 * m.cfg.g * m.area * (m.eta[c]! - m.cfg.hs) ** 2;
  return E;
}
export function vgcVolume(m: VgcModel) {
  let s = 0; for (let c = 0; c < m.nc; c++) s += (m.eta[c]! - m.cfg.hs) * m.area; return s;
}
