// The calm column's Float64 reference (calm-column-model.ts; lane H, H1): a heightfield η over a 4h slab on a 16h
// interior, against the all-4h model of the same scheme (base 0). Lane S's 2D prototype (fluid-scratch/lod/s/proto2d.mts)
// measured the z-uniform swell at 1.59% of a against all-4h at 10 s (K 5.75) and A1 0.853 all-4h; the 3D model
// reproduces both (the swell is uniform in z, so the slice is exact for it).
import assert from "node:assert/strict";
import test from "node:test";
import {
  CALM_K_MIN, calmAdvect, calmBase, calmDemoteEta, calmMaxSpeed, calmMode, calmPromotePhi, calmStep, calmVertexEta, calmVolume,
  createCalmColumn, type CalmColumnGrid, type CalmColumnState,
} from "./calm-column-model";

const H4 = 0.2, DT = 1 / 60;
/** The deep lake's swell (lib/core/deep-lake-scene.ts at 4h): λ 6.4 m, a 0.05 m, depth 9.2 m, a standing cosine from rest. */
const LAKE = { depth: 9.2, lambda: 6.4, a: 0.05, top: 9.6 };
const k = 2 * Math.PI / LAKE.lambda;
const swell = (x: number) => Math.cos(k * x);

function run(grid: CalmColumnGrid, eta: (x: number, z: number) => number, steps: number) {
  const s = createCalmColumn(grid, eta), v0 = calmVolume(s);
  for (let n = 0; n < steps; n++) calmStep(s, { dt: DT });
  return { s, dv: calmVolume(s) - v0 };
}
const maxDiff = (a: ArrayLike<number>, b: ArrayLike<number>) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i]! - b[i]!)); return m; };

test("calm column: the base rule is the highest 16h plane K 4h cells under the lowest η; a misplaced base or span fails", () => {
  assert.equal(CALM_K_MIN, 6);
  assert.ok(Math.abs(calmBase(9.15, H4) - 7.2) < 1e-12); // (9.15 - 1.2) / 0.8 = 9.94 -> plane 9
  assert.ok(Math.abs(calmBase(9.2, H4, 5) - 8.0) < 1e-12);
  assert.throws(() => calmBase(0.5, H4), /no 16h plane/);
  assert.throws(() => createCalmColumn({ nx: 8, nz: 8, h4: H4, base: 7.6, rows: 10 }, () => 9.2), /not a 16h plane/);
  assert.throws(() => createCalmColumn({ nx: 6, nz: 8, h4: H4, base: 8, rows: 8 }, () => 9.2), /multiples of 4/);
  assert.throws(() => createCalmColumn({ nx: 8, nz: 8, h4: H4, base: 8, rows: 6 }, () => 9.2), /top row/);
  assert.throws(() => createCalmColumn({ nx: 8, nz: 8, h4: H4, base: 8, rows: 8 }, () => 8.05), /bottom row/);
});

test("calm column: hydrostatic rest is exact (1e-12) on the slab over the interior and on all-4h, η mid-cell", () => {
  for (const base of [8.0, 0]) {
    const { s, dv } = run({ nx: 8, nz: 8, h4: H4, base, rows: Math.round((LAKE.top - base) / H4) }, () => 9.27, 60);
    assert.ok(calmMaxSpeed(s) <= 1e-12, `base ${base}: max |u| ${calmMaxSpeed(s)}`);
    assert.ok(maxDiff(s.eta, new Float64Array(s.eta.length).fill(9.27)) <= 1e-12, `base ${base}: η moved`);
    assert.ok(Math.abs(dv) <= 1e-12, `base ${base}: volume ${dv}`);
  }
});

test("calm column: the lake's swell at 10 s is within 2% of a of all-4h (K 5.75), mass to 1e-12", () => {
  const steps = 600, eta = (x: number) => LAKE.depth + LAKE.a * swell(x), nx = Math.round(LAKE.lambda / H4);
  // all-4h (z-uniform: one column deep in z is the same field), and the slab from 8.0 m (5.75 cells under the trough) on 16h
  const ref = run({ nx, nz: 1, h4: H4, base: 0, rows: Math.round(LAKE.top / H4) }, eta, steps);
  const hf = run({ nx, nz: 4, h4: H4, base: 8.0, rows: 8 }, eta, steps);
  const a1Ref = calmMode(ref.s, swell) / LAKE.a, a1 = calmMode(hf.s, swell) / LAKE.a;
  const om = Math.sqrt(9.80665 * k * Math.tanh(k * LAKE.depth)), ana = Math.cos(om * steps * DT);
  // all-4h's own error against the analytic is S's 2D figure (bilinear semi-Lagrangian damping: A1 0.853 against 0.926)
  assert.ok(Math.abs(a1Ref - 0.8528) < 2e-3, `all-4h A1 ${a1Ref} (analytic ${ana})`);
  let vs4h = 0;
  for (let kk = 0; kk < 4; kk++) for (let i = 0; i < nx; i++) vs4h = Math.max(vs4h, Math.abs(hf.s.eta[kk * nx + i]! - ref.s.eta[i]!));
  assert.ok(vs4h / LAKE.a <= 0.02, `calm column vs all-4h ${(100 * vs4h / LAKE.a).toFixed(2)}% of a`);
  assert.ok(Math.abs(a1 - a1Ref) <= 0.02, `A1 ${a1} vs all-4h ${a1Ref}`);
  for (const r of [ref, hf]) assert.ok(Math.abs(r.dv) / (LAKE.a * nx * H4 * (r === ref ? 1 : 4) * H4) <= 1e-12, `mass ${r.dv}`);
  // z-uniform stays z-uniform
  for (let kk = 1; kk < 4; kk++) for (let i = 0; i < nx; i++) assert.ok(Math.abs(hf.s.eta[kk * nx + i]! - hf.s.eta[i]!) <= 1e-12);
});

test("calm column: x and z are the same (a swell along z is the swell along x transposed)", () => {
  const nx = 32, nz = 32, steps = 60;
  const ax = run({ nx, nz: 4, h4: H4, base: 8.0, rows: 8 }, x => LAKE.depth + LAKE.a * swell(x), steps).s;
  const az = run({ nx: 4, nz, h4: H4, base: 8.0, rows: 8 }, (_x, z) => LAKE.depth + LAKE.a * swell(z), steps).s;
  let m = 0;
  for (let kk = 0; kk < 4; kk++) for (let i = 0; i < nx; i++) m = Math.max(m, Math.abs(ax.eta[kk * nx + i]! - az.eta[i * 4 + kk]!));
  assert.ok(m <= 1e-12, `transposed η differs by ${m}`);
});

test("calm column: an oblique 3D standing wave on the slab (base rule) follows all-4h, mass to 1e-12", () => {
  const nx = 16, nz = 8, depth = 4.0, a = 0.05, steps = 300;
  const kx = 2 * Math.PI / (nx * H4), kz = 2 * Math.PI / (nz * H4), shape = (x: number, z: number) => Math.cos(kx * x) * Math.cos(kz * z);
  const eta = (x: number, z: number) => depth + a * shape(x, z), top = depth + 0.4;
  const ref = run({ nx, nz, h4: H4, base: 0, rows: Math.round(top / H4) }, eta, steps);
  const base = calmBase(depth - a, H4);
  const hf = run({ nx, nz, h4: H4, base, rows: Math.round((top - base) / H4) }, eta, steps);
  assert.ok(maxDiff(hf.s.eta, ref.s.eta) / a <= 0.005, `vs all-4h ${maxDiff(hf.s.eta, ref.s.eta) / a}`);
  assert.ok(Math.abs(calmMode(ref.s, shape) / a) > 0.3, "the wave is still there");
  for (const r of [ref, hf]) assert.ok(Math.abs(r.dv) / (a * nx * nz * H4 * H4) <= 1e-12, `mass ${r.dv}`);
});

test("calm column: a slab face's advection never reads the 16h interior (own-tier tracing at the base seam)", () => {
  const s = createCalmColumn({ nx: 8, nz: 8, h4: H4, base: 8.0, rows: 8 }, (x, z) => 9.2 + 0.05 * Math.cos(2 * Math.PI * (x + z) / 1.6));
  const slab = s.layers[0]!, deep = s.layers[1]!;
  for (const arr of [slab.u, slab.v, slab.w]) for (let q = 0; q < arr.length; q++) arr[q] = 0.3 * Math.sin(0.37 * q) - 0.2; // downward on average
  for (const arr of [deep.u, deep.v, deep.w]) arr.fill(Number.NaN);
  calmAdvect(s, DT);
  for (const arr of [slab.u, slab.v, slab.w]) for (const x of arr) assert.ok(Number.isFinite(x), "a slab face read the interior");
});

test("calm column: promote (φ from η) and demote (η from the φ crossings) round trip within 0.05 h, volume-exact", () => {
  const nx = 16, nz = 8, base = 8.0, rows = 8, h = H4 / 4;
  // a wave of 8 4h cells along z and 16 along x: the plain-mean promote's round trip moves it 0.19 h
  const shape = (x: number, z: number) => Math.cos(2 * Math.PI * x / 3.2) * Math.cos(2 * Math.PI * z / 1.6);
  const s: CalmColumnState = run({ nx, nz, h4: H4, base, rows }, (x, z) => 9.2 + 0.05 * shape(x, z), 30).s;
  const phi = calmPromotePhi(s), ev = calmVertexEta(s.grid, s.eta);
  // the zero set of each vertex line is its vertex height
  for (let kk = 0; kk < nz; kk++) for (let i = 0; i < nx; i++) for (let j = 0; j <= rows; j++)
    assert.equal(Math.sign(phi[(j * nz + kk) * nx + i]!), Math.sign(base + j * H4 - ev[kk * nx + i]!));
  const back = calmDemoteEta(s.grid, phi);
  assert.ok(maxDiff(back, s.eta) <= 0.05 * h, `round trip moved η by ${maxDiff(back, s.eta) / h} h`);
  assert.ok(maxDiff(calmDemoteEta(s.grid, calmPromotePhi(s, 0)), s.eta) > 0.1 * h, "the plain mean's round trip smooths");
  let v0 = 0, v1 = 0; for (let q = 0; q < back.length; q++) { v0 += s.eta[q]! - base; v1 += back[q]! - base; }
  assert.ok(Math.abs(v1 - v0) <= 1e-12 * Math.abs(v0), `round trip volume ${v1 - v0}`);
  // a droplet over a column (a second crossing) is not calm: demote fails explicitly
  const drop = Float64Array.from(phi); drop[((rows - 1) * nz + 3) * nx + 5] = -0.01;
  assert.throws(() => calmDemoteEta(s.grid, drop), /crosses zero 3 times/);
});
