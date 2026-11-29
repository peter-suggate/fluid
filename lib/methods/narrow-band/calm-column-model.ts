/**
 * Float64 reference of the calm column (lane H, H1; design: lane S, fluid-scratch/lod/s/calm-surface-design.md §5).
 * It is a test oracle only, never a CPU solve: the GPU calm-column kernels are checked against it.
 *
 * The calm column is a restricted surface slab (Chentanez & Müller 2011's restricted tall-cell grid with the tall cell
 * replaced by a 16h interior):
 * - η, a heightfield at the 4h columns' centres, updated in flux form (exactly conservative);
 * - a 4h MAC slab from a 16h-aligned base `base` (at least K 4h cells under the lowest η) up through one air layer;
 * - a 16h MAC interior from the floor (y = 0) to the base. With `base` 0 there is none: the slab is the whole depth,
 *   and the model is the all-4h reference of the same scheme.
 * The domain is periodic in x and z (a patch of open water). There is no level set: a slab cell is liquid where its
 * centre is under its column's η, and every interior cell is liquid.
 *
 * A step (one a 1/60 s frame, no substeps; inviscid, no surface tension):
 * 1. advection: semi-Lagrangian (RK1 trace from the face, trilinear), each layer sampling its own faces only, clamped
 *    at its own vertical extent. A slab face whose trace dips past the base never reads the 16h interpolant (S §3.1:
 *    reading it collapses the swell);
 * 2. gravity on every vertical face but the floor; the seam's 16h face is the mean of its 16 slab subfaces;
 * 3. pressure: ghost fluid at η (θ from η, clamped at 1e-3; Gibou et al. 2002), the 4h/16h seam by the engine's
 *    two-point rule (a subface couples the 4h cell above to the 16h cell below at distance dy4/2 + dy16/2), solved
 *    to round-off by PCG, preconditioned by a banded Cholesky factor of a recent step's matrix (refactored when the
 *    liquid set changes or PCG slows);
 * 4. projection of every face with a liquid side, the seam's 16h face restricted again;
 * 5. air faces of the slab by constant extrapolation upward a column;
 * 6. η += dt (v_base dx² + Σ lateral column fluxes) / dx², a column's lateral flux the sum over its rows of the face
 *    flux, the partial top row weighted by its liquid fraction under the two columns' mean η.
 *
 * Promote and demote (the handoff to the 4h C tier's vertex level set):
 * - demote: η a column, the mean of its 4 vertex lines' φ crossings (the liquid volume of a column under the bilinear
 *   zero set), failing explicitly where a vertex line crosses zero other than once;
 * - promote: φ at the slab's 4h vertices, (y - η_v) / sqrt(1 + |∇η_v|²), η_v the vertex heights whose column means are η
 *   (the mean of a vertex's 4 columns, sharpened by two Richardson passes). The plain mean alone makes the round trip
 *   the [1 2 1]/4 filter an axis: 15% of a wave of 8 4h cells (0.19 h of the 1x lake's a); two passes leave 0.3%.
 * Both keep the volume exactly on the periodic patch.
 */

export const GRAVITY = 9.80665;
/** The least 4h liquid cells under the lowest η of a calm column (S §2 E2: K 6 is 1.6-3.3% of a against all-4h). */
export const CALM_K_MIN = 6;

export interface CalmColumnGrid {
  /** 4h columns an axis (periodic). With an interior (base > 0) both are multiples of 4. */
  readonly nx: number;
  readonly nz: number;
  /** The 4h cell (m). */
  readonly h4: number;
  /** The slab's base (m): a multiple of 4 h4 (the 16h planes), 0 for the all-4h reference. */
  readonly base: number;
  /** Slab layers (the K_CAP of the design: the liquid under η, the slope's span and at least one air layer). */
  readonly rows: number;
}

/** One MAC layer: cells nx x ny x nz of side dx from y0; faces U (x, at the cell's low x), V (y, ny + 1 a column),
 * W (z, at the cell's low z). Index (j nz + k) nx + i. */
export interface CalmLayer {
  readonly dx: number;
  readonly y0: number;
  readonly nx: number;
  readonly ny: number;
  readonly nz: number;
  u: Float64Array;
  v: Float64Array;
  w: Float64Array;
}

export interface CalmColumnState {
  readonly grid: CalmColumnGrid;
  /** η at the 4h column centres (m), index k nx + i. */
  readonly eta: Float64Array;
  /** layers[0] the 4h slab; layers[1] the 16h interior when base > 0. */
  readonly layers: CalmLayer[];
  /** The last solve's pressure (p dt / ρ... kept as p / ρ), a warm start: per layer per cell. */
  readonly p: Float64Array[];
  step: number;
  /** The last solve's PCG iterations. */
  iterations: number;
  /** The preconditioner: a banded Cholesky factor of a recent system, with the liquid set it was built on. */
  factor?: { key: string; n: number; band: number; l: Float64Array };
}

export interface CalmStepOptions {
  readonly dt: number;
  readonly gravity?: number;
  readonly advect?: boolean;
  /** PCG stop: max |r| <= tol x max |b| (default 1e-13). */
  readonly tol?: number;
}

/** The highest 16h plane at least k 4h cells under etaMin (the slab base rule). Throws if it is under the floor. */
export function calmBase(etaMin: number, h4: number, k = CALM_K_MIN): number {
  const h16 = 4 * h4, b = Math.floor((etaMin - k * h4) / h16 + 1e-9) * h16;
  if (!(b >= 0)) throw new Error(`calmBase: no 16h plane ${k} 4h cells under η ${etaMin} m`);
  return b;
}

const layer = (dx: number, y0: number, nx: number, ny: number, nz: number): CalmLayer =>
  ({ dx, y0, nx, ny, nz, u: new Float64Array(nx * ny * nz), v: new Float64Array(nx * (ny + 1) * nz), w: new Float64Array(nx * ny * nz) });

export function createCalmColumn(grid: CalmColumnGrid, eta: (x: number, z: number) => number): CalmColumnState {
  const { nx, nz, h4, base, rows } = grid;
  const h16 = 4 * h4, deep = Math.round(base / h16);
  if (Math.abs(deep * h16 - base) > 1e-9 * h16) throw new Error(`createCalmColumn: base ${base} m is not a 16h plane`);
  if (deep > 0 && (nx % 4 !== 0 || nz % 4 !== 0)) throw new Error("createCalmColumn: an interior needs nx, nz multiples of 4");
  const layers = [layer(h4, base, nx, rows, nz)];
  if (deep > 0) layers.push(layer(h16, 0, nx / 4, deep, nz / 4));
  const e = new Float64Array(nx * nz);
  for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) e[k * nx + i] = eta((i + 0.5) * h4, (k + 0.5) * h4);
  const state: CalmColumnState = { grid, eta: e, layers, p: layers.map(l => new Float64Array(l.nx * l.ny * l.nz)), step: 0, iterations: 0 };
  checkSpan(state);
  return state;
}

/** Every column has liquid in the slab's bottom row and air in its top row: a calm column outside that fails. */
function checkSpan(s: CalmColumnState) {
  const { h4, base, rows } = s.grid;
  for (const e of s.eta) {
    if (!(e > base + 0.5 * h4)) throw new Error(`calm column: η ${e} m is under the slab's bottom row (base ${base} m)`);
    if (!(e < base + (rows - 0.5) * h4)) throw new Error(`calm column: η ${e} m reaches the slab's top row (top ${base + rows * h4} m)`);
  }
}

const mod = (a: number, n: number) => ((a % n) + n) % n;

/** Trilinear sample of a face array on its own lattice (fractional coordinates), periodic in x/z, clamped in y. */
function sample(arr: Float64Array, nx: number, rows: number, nz: number, fx: number, fy: number, fz: number): number {
  fy = Math.min(Math.max(fy, 0), rows - 1);
  const i0 = Math.floor(fx), k0 = Math.floor(fz);
  let j0 = Math.floor(fy); if (j0 >= rows - 1) j0 = Math.max(rows - 2, 0);
  const tx = fx - i0, tz = fz - k0, ty = rows > 1 ? fy - j0 : 0;
  const ia = mod(i0, nx), ib = mod(i0 + 1, nx), ka = mod(k0, nz), kb = mod(k0 + 1, nz), jb = Math.min(j0 + 1, rows - 1);
  const a0 = (j0 * nz + ka) * nx, b0 = (j0 * nz + kb) * nx, a1 = (jb * nz + ka) * nx, b1 = (jb * nz + kb) * nx;
  const r0 = (1 - tz) * ((1 - tx) * arr[a0 + ia]! + tx * arr[a0 + ib]!) + tz * ((1 - tx) * arr[b0 + ia]! + tx * arr[b0 + ib]!);
  const r1 = (1 - tz) * ((1 - tx) * arr[a1 + ia]! + tx * arr[a1 + ib]!) + tz * ((1 - tx) * arr[b1 + ia]! + tx * arr[b1 + ib]!);
  return (1 - ty) * r0 + ty * r1;
}
const sampleU = (l: CalmLayer, x: number, y: number, z: number) => sample(l.u, l.nx, l.ny, l.nz, x / l.dx, (y - l.y0) / l.dx - 0.5, z / l.dx - 0.5);
const sampleV = (l: CalmLayer, x: number, y: number, z: number) => sample(l.v, l.nx, l.ny + 1, l.nz, x / l.dx - 0.5, (y - l.y0) / l.dx, z / l.dx - 0.5);
const sampleW = (l: CalmLayer, x: number, y: number, z: number) => sample(l.w, l.nx, l.ny, l.nz, x / l.dx - 0.5, (y - l.y0) / l.dx - 0.5, z / l.dx);

/** Semi-Lagrangian advection, each layer from its own faces. The interior's top (seam) faces and the floor are not
 * advected: the seam is its subfaces' mean and the floor a wall. */
export function calmAdvect(s: CalmColumnState, dt: number) {
  const last = s.layers.length - 1;
  s.layers.forEach((l, L) => {
    const { dx, y0, nx, ny, nz } = l, u = new Float64Array(l.u.length), v = new Float64Array(l.v.length), w = new Float64Array(l.w.length);
    for (let j = 0; j < ny; j++) for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) {
      const n = (j * nz + k) * nx + i, yc = y0 + (j + 0.5) * dx;
      { const x = i * dx, z = (k + 0.5) * dx; u[n] = sampleU(l, x - dt * l.u[n]!, yc - dt * sampleV(l, x, yc, z), z - dt * sampleW(l, x, yc, z)); }
      { const x = (i + 0.5) * dx, z = k * dx; w[n] = sampleW(l, x - dt * sampleU(l, x, yc, z), yc - dt * sampleV(l, x, yc, z), z - dt * l.w[n]!); }
    }
    const jLo = L === last ? 1 : 0, jHi = L === 0 ? ny : ny - 1;
    for (let j = 0; j <= ny; j++) for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) {
      const n = (j * nz + k) * nx + i;
      if (j < jLo || j > jHi) { v[n] = l.v[n]!; continue; }
      const x = (i + 0.5) * dx, y = y0 + j * dx, z = (k + 0.5) * dx;
      v[n] = sampleV(l, x - dt * sampleU(l, x, y, z), y - dt * l.v[n]!, z - dt * sampleW(l, x, y, z));
    }
    l.u = u; l.v = v; l.w = w;
  });
}

/** The seam's 16h faces: the mean of their 16 slab subfaces (the subfaces are authoritative). */
export function calmRestrictSeam(s: CalmColumnState) {
  if (s.layers.length < 2) return;
  const f = s.layers[0]!, c = s.layers[1]!;
  for (let k = 0; k < c.nz; k++) for (let i = 0; i < c.nx; i++) {
    let sum = 0;
    for (let b = 0; b < 4; b++) for (let a = 0; a < 4; a++) sum += f.v[(4 * k + b) * f.nx + 4 * i + a]!;
    c.v[(c.ny * c.nz + k) * c.nx + i] = sum / 16;
  }
}

/** A pressure face: a (lower / left / back, -1 none) and b (upper / right / front, -1 = ghost p 0); T = area / d. */
export interface CalmFace { readonly layer: number; readonly axis: 0 | 1 | 2; readonly index: number; readonly a: number; readonly b: number; readonly t: number; readonly d: number; readonly area: number }
export interface CalmSystem {
  /** dof of a cell per layer (-1 air). */
  readonly dof: Int32Array[];
  readonly n: number;
  readonly faces: CalmFace[];
}

const THETA_MIN = 1e-3;

/** The pressure system's faces over the liquid cells (dofs numbered layer by layer). */
export function calmSystem(s: CalmColumnState): CalmSystem {
  const { eta } = s, top = s.layers[0]!, ncx = top.nx;
  let n = 0;
  // numbered top-down (the slab's rows from its top, then the interior's), y slowest: the band is a row of columns
  const dof = s.layers.map((l, L) => {
    const d = new Int32Array(l.nx * l.ny * l.nz).fill(-1);
    for (let j = l.ny - 1; j >= 0; j--) for (let k = 0; k < l.nz; k++) for (let i = 0; i < l.nx; i++) {
      const liquid = L > 0 || l.y0 + (j + 0.5) * l.dx < eta[k * ncx + i]!;
      if (liquid) d[(j * l.nz + k) * l.nx + i] = n++;
    }
    return d;
  });
  const faces: CalmFace[] = [];
  s.layers.forEach((l, L) => {
    const { dx, y0, nx, ny, nz } = l, D = dof[L]!, area = dx * dx;
    const cell = (i: number, j: number, k: number) => D[(j * nz + mod(k, nz)) * nx + mod(i, nx)]!;
    for (let j = 0; j < ny; j++) for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) {
      const idx = (j * nz + k) * nx + i, c = cell(i, j, k), yc = y0 + (j + 0.5) * dx;
      for (const axis of [0, 2] as const) {
        const nb = axis === 0 ? cell(i - 1, j, k) : cell(i, j, k - 1);
        if (c < 0 && nb < 0) continue;
        let t = area / dx, d = dx;
        if (c < 0 || nb < 0) {
          // θ: the liquid centre's fraction of the way to the crossing, from the two columns' η (L 0 only: deep cells are all liquid)
          const en = axis === 0 ? eta[k * ncx + mod(i - 1, nx)]! : eta[mod(k - 1, nz) * ncx + i]!, ec = eta[k * ncx + i]!;
          const pn = yc - en, pc = yc - ec, th = nb >= 0 ? pn / (pn - pc) : pc / (pc - pn), tc = Math.max(th, THETA_MIN);
          t = area / (tc * dx); d = tc * dx;
        }
        faces.push({ layer: L, axis, index: idx, a: nb, b: c, t, d, area });
      }
      if (j > 0) {
        const cb = cell(i, j - 1, k);
        if (c >= 0 || cb >= 0) {
          let t = area / dx, d = dx;
          if (c < 0) { const tc = Math.max((eta[k * ncx + i]! - (yc - dx)) / dx, THETA_MIN); t = area / (tc * dx); d = tc * dx; }
          faces.push({ layer: L, axis: 1, index: (j * nz + k) * nx + i, a: cb, b: c, t, d, area });
        }
      }
    }
    if (L + 1 < s.layers.length) {
      // seam subfaces: the slab's row 0 over the interior's top row, two-point distance
      const lo = s.layers[L + 1]!, dLo = dof[L + 1]!, dseam = dx / 2 + lo.dx / 2;
      for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) {
        const a = dLo[((lo.ny - 1) * lo.nz + (k >> 2)) * lo.nx + (i >> 2)]!, b = D[k * nx + i]!;
        faces.push({ layer: L, axis: 1, index: k * nx + i, a, b, t: area / dseam, d: dseam, area });
      }
    }
  });
  return { dof, n, faces };
}

const faceArray = (l: CalmLayer, axis: 0 | 1 | 2) => axis === 0 ? l.u : axis === 1 ? l.v : l.w;

/** CSR of the SPD system sum_f T (p_c - p_n) = -(outflow of c) / dt. */
function assemble(sys: CalmSystem) {
  const n = sys.n, cap = 4 * sys.faces.length, tr = new Int32Array(cap), tc = new Int32Array(cap), tv = new Float64Array(cap);
  let m = 0;
  const put = (r: number, c: number, v: number) => { tr[m] = r; tc[m] = c; tv[m] = v; m++; };
  for (const f of sys.faces) {
    if (f.a >= 0 && f.b >= 0) { put(f.a, f.a, f.t); put(f.b, f.b, f.t); put(f.a, f.b, -f.t); put(f.b, f.a, -f.t); }
    else if (f.a >= 0) put(f.a, f.a, f.t);
    else if (f.b >= 0) put(f.b, f.b, f.t);
  }
  // counting sort by row, then merge duplicate columns within a row (rows hold at most 6 + 16 entries)
  const start = new Int32Array(n + 1);
  for (let q = 0; q < m; q++) start[tr[q]! + 1]++;
  for (let r = 0; r < n; r++) start[r + 1] += start[r]!;
  const fill = start.slice(0, n), oc = new Int32Array(m), ov = new Float64Array(m);
  for (let q = 0; q < m; q++) { const at = fill[tr[q]!]!++; oc[at] = tc[q]!; ov[at] = tv[q]!; }
  const ptr = new Int32Array(n + 1), col = new Int32Array(m), val = new Float64Array(m), diag = new Float64Array(n);
  let w = 0;
  for (let r = 0; r < n; r++) {
    const lo = w;
    for (let q = start[r]!; q < start[r + 1]!; q++) {
      const c = oc[q]!; let at = -1;
      for (let e = lo; e < w; e++) if (col[e] === c) { at = e; break; }
      if (at < 0) { col[w] = c; val[w] = ov[q]!; w++; } else val[at] += ov[q]!;
    }
    for (let e = lo; e < w; e++) if (col[e] === r) diag[r] = val[e]!;
    ptr[r + 1] = w;
  }
  return { ptr, col: col.subarray(0, w), val: val.subarray(0, w), diag };
}

/** Banded Cholesky of a CSR matrix (lower band, row-major, width band + 1). */
function bandFactor(A: ReturnType<typeof assemble>): { band: number; l: Float64Array } {
  const n = A.diag.length; let band = 0;
  for (let r = 0; r < n; r++) for (let q = A.ptr[r]!; q < A.ptr[r + 1]!; q++) band = Math.max(band, r - A.col[q]!);
  const w = band + 1, l = new Float64Array(n * w);
  for (let r = 0; r < n; r++) for (let q = A.ptr[r]!; q < A.ptr[r + 1]!; q++) { const c = A.col[q]!; if (c <= r) l[r * w + (r - c)] = A.val[q]!; }
  for (let i = 0; i < n; i++) for (let k = Math.min(band, i); k >= 0; k--) {
    const j = i - k; let s = l[i * w + k]!;
    for (let m = Math.max(0, i - band); m < j; m++) s -= l[i * w + (i - m)]! * l[j * w + (j - m)]!;
    if (k === 0) { if (!(s > 0)) throw new Error(`calm column: the pressure matrix is not SPD at row ${i}`); l[i * w] = Math.sqrt(s); }
    else l[i * w + k] = s / l[j * w]!;
  }
  return { band, l };
}
function bandSolve(n: number, band: number, l: Float64Array, x: Float64Array) {
  const w = band + 1;
  for (let i = 0; i < n; i++) { let s = x[i]!; for (let m = Math.max(0, i - band); m < i; m++) s -= l[i * w + (i - m)]! * x[m]!; x[i] = s / l[i * w]!; }
  for (let i = n - 1; i >= 0; i--) { let s = x[i]!; for (let m = i + 1; m <= Math.min(n - 1, i + band); m++) s -= l[m * w + (m - i)]! * x[m]!; x[i] = s / l[i * w]!; }
}

/** PCG (Saad 2003, Alg. 9.1) from x under the factor's solve; stops at max |r| <= tol max |b|. Returns the
 * iterations, or -1 where it stalled past 50 (the caller refactors). */
function pcg(A: ReturnType<typeof assemble>, M: { band: number; l: Float64Array }, b: Float64Array, x: Float64Array, tol: number): number {
  const n = b.length, { ptr, col, val } = A;
  const mul = (src: Float64Array, dst: Float64Array) => { for (let r = 0; r < n; r++) { let s = 0; for (let q = ptr[r]!; q < ptr[r + 1]!; q++) s += val[q]! * src[col[q]!]!; dst[r] = s; } };
  const prec = (r: Float64Array, z: Float64Array) => { z.set(r); bandSolve(n, M.band, M.l, z); };
  let bmax = 0; for (let i = 0; i < n; i++) bmax = Math.max(bmax, Math.abs(b[i]!));
  const stop = tol * bmax, r = new Float64Array(n), z = new Float64Array(n), p = new Float64Array(n), q = new Float64Array(n);
  const residual = () => { mul(x, r); let m = 0; for (let i = 0; i < n; i++) { r[i] = b[i]! - r[i]!; m = Math.max(m, Math.abs(r[i]!)); } return m; };
  if (residual() <= stop) return 0;
  prec(r, z); p.set(z);
  let rz = 0; for (let i = 0; i < n; i++) rz += r[i]! * z[i]!;
  for (let it = 1; it <= 50; it++) {
    mul(p, q); let pq = 0; for (let i = 0; i < n; i++) pq += p[i]! * q[i]!;
    const alpha = rz / pq; let m = 0;
    for (let i = 0; i < n; i++) { x[i] += alpha * p[i]!; r[i] -= alpha * q[i]!; m = Math.max(m, Math.abs(r[i]!)); }
    if (it % 10 === 0) m = residual();
    if (m <= stop) return it;
    prec(r, z); let rz2 = 0; for (let i = 0; i < n; i++) rz2 += r[i]! * z[i]!;
    const beta = rz2 / rz; rz = rz2;
    for (let i = 0; i < n; i++) p[i] = z[i]! + beta * p[i]!;
  }
  return -1;
}

/** Pressure and projection: solve, then u += -dt (p_b - p_a) / d on every face with a liquid side. */
export function calmProject(s: CalmColumnState, dt: number, tol = 1e-13): CalmSystem {
  calmRestrictSeam(s);
  const sys = calmSystem(s), b = new Float64Array(sys.n);
  for (const f of sys.faces) {
    const flux = f.area * faceArray(s.layers[f.layer]!, f.axis)[f.index]!; // + direction: out of a, into b
    if (f.a >= 0) b[f.a] -= flux / dt;
    if (f.b >= 0) b[f.b] += flux / dt;
  }
  // warm start from the last solve on cells liquid in both
  const x = new Float64Array(sys.n);
  sys.dof.forEach((d, L) => { const p = s.p[L]!; for (let c = 0; c < d.length; c++) if (d[c]! >= 0) x[d[c]!] = p[c]!; });
  const A = assemble(sys), key = sys.dof.map(d => d.join(",")).join("|");
  if (!s.factor || s.factor.key !== key) s.factor = { key, n: sys.n, ...bandFactor(A) };
  const x0 = Float64Array.from(x);
  let its = pcg(A, s.factor, b, x, tol);
  if (its < 0) { s.factor = { key, n: sys.n, ...bandFactor(A) }; x.set(x0); its = pcg(A, s.factor, b, x, tol); }
  if (its < 0) throw new Error("calm column: PCG did not converge under a fresh factor");
  s.iterations = its;
  sys.dof.forEach((d, L) => { const p = s.p[L]!; for (let c = 0; c < d.length; c++) p[c] = d[c]! >= 0 ? x[d[c]!]! : 0; });
  const P = (d: number) => d >= 0 ? x[d]! : 0;
  for (const f of sys.faces) faceArray(s.layers[f.layer]!, f.axis)[f.index] += -dt * (P(f.b) - P(f.a)) / f.d;
  calmRestrictSeam(s);
  return sys;
}

/** Air faces of the slab: a face with no liquid side takes the face below it (constant extrapolation upward). */
export function calmExtrapolate(s: CalmColumnState, sys: CalmSystem) {
  const l = s.layers[0]!, D = sys.dof[0]!, { nx, ny, nz } = l;
  const air = (i: number, j: number, k: number) => j >= ny || D[(j * nz + mod(k, nz)) * nx + mod(i, nx)]! < 0;
  for (let j = 1; j < ny; j++) for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) {
    const n = (j * nz + k) * nx + i, below = n - nz * nx;
    if (air(i, j, k) && air(i - 1, j, k)) l.u[n] = l.u[below]!;
    if (air(i, j, k) && air(i, j, k - 1)) l.w[n] = l.w[below]!;
  }
  for (let j = 1; j <= ny; j++) for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++)
    if (air(i, j - 1, k) && air(i, j, k)) l.v[(j * nz + k) * nx + i] = l.v[((j - 1) * nz + k) * nx + i]!;
}

/** η in flux form: dη = dt (v_base dx² + Q_in - Q_out) / dx², Q a column face's flux summed over the slab's rows, the
 * partial row weighted by its liquid fraction under the two columns' mean η. */
export function calmEta(s: CalmColumnState, dt: number) {
  const l = s.layers[0]!, { dx, y0, nx, ny, nz } = l, eta = s.eta;
  const qx = new Float64Array(nx * nz), qz = new Float64Array(nx * nz);
  for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) {
    const ex = 0.5 * (eta[k * nx + mod(i - 1, nx)]! + eta[k * nx + i]!), ez = 0.5 * (eta[mod(k - 1, nz) * nx + i]! + eta[k * nx + i]!);
    let a = 0, c = 0;
    for (let j = 0; j < ny; j++) {
      const yb = y0 + j * dx, n = (j * nz + k) * nx + i;
      a += Math.min(Math.max((ex - yb) / dx, 0), 1) * l.u[n]!;
      c += Math.min(Math.max((ez - yb) / dx, 0), 1) * l.w[n]!;
    }
    qx[k * nx + i] = a * dx * dx; qz[k * nx + i] = c * dx * dx;
  }
  const floor = s.layers.length === 1;
  for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) {
    const c = k * nx + i, vb = floor ? 0 : l.v[c]!;
    eta[c] += dt * (vb * dx * dx + qx[c]! - qx[k * nx + mod(i + 1, nx)]! + qz[c]! - qz[mod(k + 1, nz) * nx + i]!) / (dx * dx);
  }
}

/** One calm-column step (one 1/60 s frame). */
export function calmStep(s: CalmColumnState, o: CalmStepOptions) {
  const g = o.gravity ?? GRAVITY;
  if (o.advect !== false) calmAdvect(s, o.dt);
  s.layers.forEach((l, L) => {
    const jLo = L === s.layers.length - 1 ? 1 : 0, per = l.nx * l.nz;
    for (let q = jLo * per; q < l.v.length; q++) l.v[q] -= g * o.dt;
  });
  const sys = calmProject(s, o.dt, o.tol);
  calmExtrapolate(s, sys);
  calmEta(s, o.dt);
  checkSpan(s);
  s.step++;
}

/** Liquid volume above y = ref (m³): sum (η - ref) dx². */
export function calmVolume(s: CalmColumnState, ref = 0): number {
  const dx = s.grid.h4; let v = 0; for (const e of s.eta) v += (e - ref) * dx * dx; return v;
}

/** The largest |divergence| x dt over the liquid cells (1: a cell's volume a step), the ghost faces excluded. */
export function calmDivergence(s: CalmColumnState, sys: CalmSystem): number {
  const div = new Float64Array(sys.n);
  for (const f of sys.faces) {
    if (f.a < 0 || f.b < 0) continue; // a ghost face's flux (to the air) is unconstrained
    const flux = f.area * faceArray(s.layers[f.layer]!, f.axis)[f.index]!;
    if (f.a >= 0) div[f.a] += flux; if (f.b >= 0) div[f.b] -= flux;
  }
  return Math.max(0, ...Array.from(div, Math.abs));
}

/** The largest |u| over every face of every layer. */
export function calmMaxSpeed(s: CalmColumnState): number {
  let m = 0;
  for (const l of s.layers) for (const a of [l.u, l.v, l.w]) for (const x of a) m = Math.max(m, Math.abs(x));
  return m;
}

/** The fundamental's amplitude of η - mean against cos(kx x + kz z) shapes: 2 / N sum (η - η̄) cos. */
export function calmMode(s: CalmColumnState, shape: (x: number, z: number) => number): number {
  const { nx, nz, h4 } = s.grid; let mean = 0, c = 0, n2 = 0;
  for (const e of s.eta) mean += e; mean /= s.eta.length;
  for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) { const f = shape((i + 0.5) * h4, (k + 0.5) * h4); c += (s.eta[k * nx + i]! - mean) * f; n2 += f * f; }
  return c / n2;
}

/** Sharpening passes of the promote (Richardson on the vertex-to-column mean): the round trip's response to a mode
 * whose one-pass filter is c is 1 - (1 - c)^(passes + 1). */
export const CALM_PROMOTE_PASSES = 2;

/** The vertex heights of a promote: η_v whose bilinear column means (the C tier's liquid volume a column) reproduce η.
 * η_v = P η, then `passes` corrections η_v += P (η - A η_v), A the mean of a column's 4 vertices and P the mean of a
 * vertex's 4 columns (A = Pᵀ: both keep the total, so the volume is exact). Vertex (i, k) at (i dx, k dx), index k nx + i. */
export function calmVertexEta(grid: CalmColumnGrid, eta: ArrayLike<number>, passes = CALM_PROMOTE_PASSES): Float64Array {
  const { nx, nz } = grid, ev = new Float64Array(nx * nz), r = new Float64Array(nx * nz);
  const toVertex = (src: ArrayLike<number>, dst: Float64Array, add: boolean) => {
    for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) {
      const km = mod(k - 1, nz) * nx, k0 = k * nx, im = mod(i - 1, nx);
      const m = 0.25 * (src[km + im]! + src[km + i]! + src[k0 + im]! + src[k0 + i]!);
      dst[k0 + i] = add ? dst[k0 + i]! + m : m;
    }
  };
  toVertex(eta, ev, false);
  for (let pass = 0; pass < passes; pass++) {
    for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) {
      const k1 = mod(k + 1, nz) * nx, k0 = k * nx, i1 = mod(i + 1, nx);
      r[k0 + i] = eta[k0 + i]! - 0.25 * (ev[k0 + i]! + ev[k0 + i1]! + ev[k1 + i]! + ev[k1 + i1]!);
    }
    toVertex(r, ev, true);
  }
  return ev;
}

/** Promote: φ (m) at the slab's 4h vertices (i, j, k) at (i dx, base + j dx, k dx), j 0..rows, index (j nz + k) nx + i:
 * (y - η_v) / sqrt(1 + |∇η_v|²), η_v calmVertexEta's and ∇η_v its central difference. */
export function calmPromotePhi(s: CalmColumnState, passes = CALM_PROMOTE_PASSES): Float64Array {
  const { nx, nz, h4, base, rows } = s.grid, ev = calmVertexEta(s.grid, s.eta, passes), phi = new Float64Array(nx * nz * (rows + 1));
  for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) {
    const gx = 0.5 * (ev[k * nx + mod(i + 1, nx)]! - ev[k * nx + mod(i - 1, nx)]!) / h4;
    const gz = 0.5 * (ev[mod(k + 1, nz) * nx + i]! - ev[mod(k - 1, nz) * nx + i]!) / h4, norm = Math.sqrt(1 + gx * gx + gz * gz);
    for (let j = 0; j <= rows; j++) phi[(j * nz + k) * nx + i] = (base + j * h4 - ev[k * nx + i]!) / norm;
  }
  return phi;
}

/** Demote: η a column, the mean of its 4 vertex lines' φ crossings. Throws where a vertex line is not one crossing
 * (liquid under, air over): such a column is not calm. */
export function calmDemoteEta(grid: CalmColumnGrid, phi: ArrayLike<number>): Float64Array {
  const { nx, nz, h4, base, rows } = grid, cross = new Float64Array(nx * nz);
  for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) {
    let y = NaN, signs = 0;
    for (let j = 0; j < rows; j++) {
      const p0 = phi[(j * nz + k) * nx + i]!, p1 = phi[((j + 1) * nz + k) * nx + i]!;
      if ((p0 < 0) !== (p1 < 0)) { signs++; y = base + (j + p0 / (p0 - p1)) * h4; }
    }
    const lo = phi[k * nx + i]!, hi = phi[(rows * nz + k) * nx + i]!;
    if (signs !== 1 || !(lo < 0) || hi < 0) throw new Error(`calm column demote: vertex line (${i}, ${k}) crosses zero ${signs} times`);
    cross[k * nx + i] = y;
  }
  const eta = new Float64Array(nx * nz), at = (i: number, k: number) => cross[mod(k, nz) * nx + mod(i, nx)]!;
  for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) eta[k * nx + i] = 0.25 * (at(i, k) + at(i + 1, k) + at(i, k + 1) + at(i + 1, k + 1));
  return eta;
}
