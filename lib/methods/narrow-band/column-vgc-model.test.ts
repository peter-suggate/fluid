// The VGC-3 column oracle (column-vgc-model.ts). The x-y slice reproduces lane C1's E2 prototype (fluid-scratch/lod/c1/
// col2d.mts, MODE ext, Gauss-panel quadrature and a finite-difference dK/deta): the reference values below are that
// prototype's, and the closed-form oracle matches its whole 600-step series within 1e-10 of a (s0/cmp.mts).
import assert from "node:assert/strict";
import test from "node:test";
import {
  createVgc, vgcApply, vgcAssemble, vgcDkDeta, vgcMul, vgcEnergy, vgcStep, vgcVolume, type VgcConfig, type VgcModel,
} from "./column-vgc-model";

const HS = 9.2, DX = 0.2;
function swell(cfg: Omit<VgcConfig, "dx" | "hs">, lam: number, amp: number, alongZ = false) {
  const k = 2 * Math.PI / lam, eta: number[] = [];
  for (let iz = 0; iz < cfg.nz; iz++) for (let ix = 0; ix < cfg.nx; ix++) eta.push(HS + amp * Math.cos(k * ((alongZ ? iz : ix) + 0.5) * DX));
  return createVgc({ ...cfg, dx: DX, hs: HS }, eta);
}
function mode1(m: VgcModel, lam: number) {
  const k = 2 * Math.PI / lam, n = m.cfg.nx; let s = 0;
  for (let i = 0; i < n; i++) s += (m.eta[i]! - HS) * Math.cos(k * (i + 0.5) * DX);
  return 2 * s / n;
}

test("the slice reproduces the E2 prototype's standing swell (lambda 3.2, ak 0.15), full depth and truncated at 1.2 m", () => {
  const ref = { 0: [-0.076392958692355, 0.076085426569280, 0.022896409513600, 0.023193816562910],
    1.2: [-0.075416125350323, 0.071496200030716, 0.022896409513600, 0.023561873834521] } as const;
  for (const D of [0, 1.2] as const) {
    const m = swell({ nx: 8, nz: 1, slice: true, yB: D ? HS - D : 0 }, 3.2, 0.0764), v0 = vgcVolume(m);
    assert.ok(Math.abs(vgcEnergy(m) - ref[D][2]) < 1e-12);
    for (let s = 1; s <= 600; s++) {
      if (s === 600) assert.ok(Math.abs(vgcEnergy(m) - ref[D][3]) < 1e-11, `D ${D} energy at step 599`);
      vgcStep(m);
      if (s === 300) assert.ok(Math.abs(mode1(m, 3.2) - ref[D][0]) < 1e-10, `D ${D} A1 at 5 s`);
    }
    assert.ok(Math.abs(mode1(m, 3.2) - ref[D][1]) < 1e-10, `D ${D} A1 at 10 s ${mode1(m, 3.2)}`);
    assert.ok(Math.abs(vgcVolume(m) - v0) < 1e-13, "flux form keeps the volume");
  }
});

test("dK/deta is the exact partial of K = z^T A z / 2, and A is symmetric (3D, truncated)", () => {
  const m = swell({ nx: 4, nz: 4, yB: 8.0 }, 1.6, 0.05);
  for (let c = 0; c < m.nc; c++) m.eta[c] += 0.03 * Math.sin(1.7 * c);
  for (let a = 0; a < m.n; a++) m.z[a] = Math.cos(0.37 * a + 0.2) * (a < m.nc ? 1 : 0.3);
  const K = (et: Float64Array) => { const A = vgcAssemble(m, et); let s = 0; for (let a = 0; a < m.n; a++) for (let b = 0; b < m.n; b++) s += 0.5 * m.z[a]! * A[a * m.n + b]! * m.z[b]!; return s; };
  const A = vgcAssemble(m);
  for (let a = 0; a < m.n; a++) for (let b = 0; b < a; b++) assert.ok(Math.abs(A[a * m.n + b]! - A[b * m.n + a]!) < 1e-12);
  const dK = vgcDkDeta(m, m.z), h = 1e-5;
  for (let c = 0; c < m.nc; c++) {
    const p = m.eta.slice(), q = m.eta.slice(); p[c] += h; q[c] -= h;
    const fd = (K(p) - K(q)) / (2 * h);
    assert.ok(Math.abs(fd - dK[c]!) < 1e-7 * (1 + Math.abs(fd)), `column ${c}: ${dK[c]} vs ${fd}`);
  }
});

test("a z-uniform 3D swell is the slice (per unit width), full and truncated; a swell along z is its transpose", () => {
  for (const yB of [0, 8.0]) {
    const s = swell({ nx: 8, nz: 1, slice: true, yB }, 3.2, 0.05), x = swell({ nx: 8, nz: 4, yB }, 3.2, 0.05);
    const zz = swell({ nx: 4, nz: 8, yB }, 3.2, 0.05, true);
    for (let k = 0; k < 60; k++) { vgcStep(s); vgcStep(x); vgcStep(zz); }
    for (let iz = 0; iz < 4; iz++) for (let ix = 0; ix < 8; ix++) {
      assert.ok(Math.abs(x.eta[iz * 8 + ix]! - s.eta[ix]!) < 1e-12, `yB ${yB} x (${ix}, ${iz})`);
      assert.ok(Math.abs(zz.eta[ix * 4 + iz]! - s.eta[ix]!) < 1e-12, `yB ${yB} z (${iz}, ${ix})`);
    }
    assert.ok(Math.abs(vgcEnergy(x) - 4 * DX * vgcEnergy(s)) < 1e-12 * vgcEnergy(x));
  }
});

test("a 3D truncated hump keeps its volume, and its energy stays bounded (symplectic: no secular drift)", () => {
  const eta: number[] = [];
  for (let iz = 0; iz < 8; iz++) for (let ix = 0; ix < 8; ix++) eta.push(HS + 0.04 * Math.exp(-(((ix - 3.5) * DX) ** 2 + ((iz - 2) * DX) ** 2) / 0.18));
  const m = createVgc({ nx: 8, nz: 8, dx: DX, hs: HS, yB: 8.0 }, eta), v0 = vgcVolume(m), E: number[] = [];
  for (let k = 0; k < 120; k++) { E.push(vgcEnergy(m)); vgcStep(m); }
  assert.ok(Math.abs(vgcVolume(m) - v0) < 1e-13);
  // measured: instantaneous -2.7%..+2.3% (the step's O(omega dt) shadow-energy oscillation at the box's short modes),
  // 1 s window means within 0.3% over 6 s
  const mean = (a: number[]) => a.reduce((x, y) => x + y) / a.length;
  assert.ok(E.every((e) => Math.abs(e / E[0]! - 1) < 0.03));
  assert.ok(Math.abs(mean(E.slice(60)) / mean(E.slice(0, 60)) - 1) < 5e-3, `window means ${mean(E.slice(60)) / mean(E.slice(0, 60)) - 1}`);
});

test("vgcApply is A z (full depth, 3D)", () => {
  const m = swell({ nx: 4, nz: 4, yB: 0 }, 1.6, 0.05);
  for (let c = 0; c < m.nc; c++) m.eta[c] += 0.03 * Math.sin(1.7 * c);
  const z = Array.from({ length: m.n }, (_, a) => Math.cos(0.37 * a + 0.2));
  const want = vgcMul(vgcAssemble(m), z, m.n, m.n), got = vgcApply(m, z);
  for (let a = 0; a < m.n; a++) assert.ok(Math.abs(got[a]! - want[a]!) < 1e-11 * (1 + Math.abs(want[a]!)), `row ${a}`);
});

test("unsupported layouts fail explicitly", () => {
  assert.throws(() => createVgc({ nx: 8, nz: 1, dx: DX, hs: HS, yB: 7.9 }, new Array(8).fill(HS)), /16h plane/);
  assert.throws(() => createVgc({ nx: 6, nz: 4, dx: DX, hs: HS, yB: 8.0 }, new Array(24).fill(HS)), /4x4/);
  assert.throws(() => createVgc({ nx: 8, nz: 2, dx: DX, slice: true, hs: HS, yB: 0 }, new Array(16).fill(HS)), /slice/);
  assert.throws(() => createVgc({ nx: 8, nz: 1, dx: DX, hs: HS, yB: 0 }, new Array(7).fill(HS)), /eta0/);
});
