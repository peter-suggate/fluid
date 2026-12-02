// The vertical-Galerkin column on the brick engine (lane C1; column-design.md phase 1). S1: the layout's column
// records exist only with `column` (which needs `calm`); without it the set and the ABI text are those of the
// layout before the column (verified by hash at landing: fluid-scratch/lod/c1/s1/texthash.mts).
import assert from "node:assert/strict";
import test from "node:test";
import { BrickLayout, COL, COL_COEF_WORDS, COL_GLOBAL_WORDS, COL_MODES, COL_PAGE_WORDS, COL_WORDS, brickAbiWGSL } from "./brick-abi";
import { VGC_KAPPAS } from "./column-vgc-model";
import type { BrickPlacement } from "./brick-kernel";

const opts = { lattice: [128, 128, 128] as [number, number, number], f: 600, c: 40, b: 0, k: 0, particles: 1 << 16 };

test("column records: only on a layout with column, which needs calm; the flag-off set and text carry none", () => {
  assert.throws(() => new BrickLayout({ ...opts, column: true }), /calm/);
  const calm = new BrickLayout({ ...opts, calm: true }), col = new BrickLayout({ ...opts, calm: true, column: true });
  assert.equal(calm.column, false); assert.equal(col.column, true);
  assert.equal(COL_MODES, VGC_KAPPAS.length);
  assert.equal(COL.CHI - COL.Q_PREV, 128); assert.equal(COL.CHI_PREV - COL.CHI, 64 * COL_MODES); assert.equal(COL.COEF - COL.CHI_PREV, 64 * COL_MODES);
  assert.equal(COL.PAGE, COL.COEF + 64 * COL_COEF_WORDS); assert.equal(COL_WORDS, COL.PAGE + COL_PAGE_WORDS);
  assert.equal(calm.set.col, calm.set.reachMark, "no column words without the flag");
  assert.equal(calm.set.colGlobal, calm.set.reachMark);
  assert.equal(col.set.reachMark - col.set.col, Math.ceil(COL_WORDS * 40 / 64) * 64 + COL_GLOBAL_WORDS);
  assert.equal(col.set.words - calm.set.words, col.set.reachMark - col.set.col);
  assert.ok(!/NB_COL|NB_S_COL/.test(brickAbiWGSL(calm)));
  const text = brickAbiWGSL(col);
  for (const name of ["NB_S_COL", "NB_COL_WORDS", "NB_COL_Q", "NB_COL_CHI", "NB_COL_CHI_PREV", "NB_COL_COEF", "NB_COL_PAGE", "NB_S_COL_GLOBAL"]) assert.match(text, new RegExp(`const ${name}:`));
});

// S2 (GPU): the column alone on the 1x deep lake's pages: every page column a two-page slab based on y4 (its records
// written directly: the column kernels read only the calm KIND, LINK, ETA and the column record), full depth (the
// shapes anchored at the box floor), against the Float64 oracle (column-vgc-model.ts).
const GPU = { skip: !process.env.WEBGPU_NODE_MODULE };
const METHOD = "uniform-narrow-band-flip", BY = 4;
async function columnLake(device: GPUDevice) {
  const { getMethod } = await import("../../core/method-registry");
  const { resolveMethodValues } = await import("../../core/method-contract");
  const { sceneDocument } = await import("../../core/scene-definition");
  const { getSceneDefinition } = await import("../../core/scenes");
  const { deepLakeId } = await import("../../core/deep-lake-scene");
  const { brickSceneSetup } = await import("./brick-scene");
  const { BrickEngine } = await import("./brick-engine");
  const { compositeMGPCG } = await import("./brick-pressure-solver");
  const { fluidStagesAt } = await import("./brick-fluid-stages");
  await import("../index");
  const method = getMethod(METHOD), definition = getSceneDefinition(deepLakeId(1)), scene = sceneDocument(definition);
  (scene.fluid as { initialLiquidVolumes?: unknown[] }).initialLiquidVolumes = [];
  const profile = definition.methodProfile, quality = profile?.methodId === METHOD ? profile.quality : "balanced";
  const values = resolveMethodValues(method, quality, { ...method.appDefaults, ...(profile?.methodId === METHOD ? profile.overrides : {}), engine: "brick" });
  const { setup: s, gaps } = brickSceneSetup(scene, values);
  assert.ok(s, gaps.join("; "));
  const e = await BrickEngine.create(device, {
    lattice: s.lattice, ...(s.box ? { box: s.box } : {}), ...(s.openTop ? { openTop: true } : {}), farPhi: s.farPhi, h_m: s.h_m, dt_s: s.dt_s, gravity_mps2: s.gravity_mps2,
    capacities: s.capacities, liquid: s.liquid, initial: s.initial, ...(s.bootBricks && s.bootPages ? { bootSet: { bricks: s.bootBricks, pages: s.bootPages } } : {}),
    solver: compositeMGPCG(), stages: fluidStagesAt(true), values: values as Record<string, unknown>, label: "column-lake", particles: { bandDepth: s.particleBandDepth },
    fluid: { density_kg_m3: s.density_kg_m3, viscosity_Pa_s: s.viscosity_Pa_s, surfaceTension_N_m: s.surfaceTension_N_m }, calm: "manual", column: true,
  });
  return { e, s };
}

test("column (GPU, S2): kernels against the oracle at a 3D state, and a swell's 60 steps against the oracle's", GPU, async () => {
  const { withUniformDevice } = await import("../../../tests/helpers/uniform-geometric");
  const { snapshot } = await import("./brick-readback");
  const { CALM, CALM_KIND } = await import("./brick-calm.wgsl");
  const { brickColumnKernels, COLC, COL_FAIL } = await import("./brick-column.wgsl");
  const { H, LIST, CALM_WORDS } = await import("./brick-abi");
  const { createVgc, vgcApply, vgcDkDeta, vgcChi } = await import("./column-vgc-model");
  await withUniformDevice("column S2", async device => {
    const { e, s } = await columnLake(device);
    try {
      await e.assertHealthy();
      const L = e.layout, K = brickColumnKernels(L), snap = await snapshot(e), box = s.box ?? s.lattice;
      const T = 4 * s.h_m, NX = box[0] / 4, NZ = box[2] / 4, dt = s.dt_s, g = -s.gravity_mps2[1]!, y0 = 8 * BY * T;
      assert.equal(s.gravity_mps2[0], 0); assert.equal(s.gravity_mps2[2], 0);
      const slot = (px: number, py: number, pz: number) => snap.pages.get(px | (py << 10) | (pz << 20));
      const base: number[] = [], hf: number[] = [];
      for (let pz = 0; pz < NZ / 8; pz++) for (let px = 0; px < NX / 8; px++) {
        const b = slot(px, BY, pz), up = slot(px, BY + 1, pz);
        assert.ok(b !== undefined && up !== undefined, `page column ${px},${pz} has no y4/y5 pages`);
        base.push(b); hf.push(b, up);
        e.write("set", L.set.calm + CALM_WORDS * b + CALM.KIND, new Uint32Array([CALM_KIND.BASE2, up]));
        e.write("set", L.set.calm + CALM_WORDS * up + CALM.KIND, new Uint32Array([CALM_KIND.UPPER, b]));
      }
      e.write("set", L.set.lists[LIST.C_HF]!, new Uint32Array(hf));
      e.write("set", H.LIST_COUNT + LIST.C_HF, new Uint32Array([hf.length]));
      const W = L.set.col, CW = (await import("./brick-abi")).COL_WORDS, { COL, COL_COEF_WORDS } = await import("./brick-abi");
      const pagesG = { direct: [hf.length, 1, 1] as [number, number, number] };
      const bOf = (X: number, Z: number) => base[(Z >> 3) * (NX / 8) + (X >> 3)]!, lOf = (X: number, Z: number) => (Z & 7) * 8 + (X & 7);
      // host <-> record: eta (metres above the floor), q (x, z), chi, coefficient words
      const writeState = (eta: Float64Array, q: [Float64Array, Float64Array], chi: Float64Array) => {
        for (const b of base) e.write("set", W + CW * b, new Float32Array(COL.COEF));
        for (let Z = 0; Z < NZ; Z++) for (let X = 0; X < NX; X++) {
          const b = bOf(X, Z), l = lOf(X, Z), c = Z * NX + X;
          e.write("set", L.set.calm + CALM_WORDS * b + CALM.ETA + l, new Float32Array([(eta[c]! - y0) / T]));
          for (const k of [COL.Q, COL.Q_PREV]) { e.write("set", W + CW * b + k + l, new Float32Array([q[0][c]!])); e.write("set", W + CW * b + k + 64 + l, new Float32Array([q[1][c]!])); }
          for (const k of [COL.CHI, COL.CHI_PREV]) e.write("set", W + CW * b + k + 3 * l, new Float32Array([chi[3 * c]!, chi[3 * c + 1]!, chi[3 * c + 2]!]));
        }
      };
      const readAll = async () => { const set = await e.read("set"); return { u: set, f: new Float32Array(set.buffer) }; };
      const coef = (f: Float32Array, X: number, Z: number, k: number) => f[W + CW * bOf(X, Z) + COL.COEF + COL_COEF_WORDS * lOf(X, Z) + k]!;
      const fail = async () => { const h = await e.read("set", 0, 2); return [h[H.FAIL]!, h[H.FAIL_INFO]!]; };
      // ---- A: the kernels at a 3D state (eta, psi, chi smooth and oblique; q = d psi / dx)
      const m = createVgc({ nx: NX, nz: NZ, dx: T, hs: 9.2, yB: 0, dt, g }, Array.from({ length: NX * NZ }, (_, c) => {
        const x = (c % NX + 0.5) * T, z = (Math.floor(c / NX) + 0.5) * T;
        return 9.2 + 0.06 * Math.cos(1.9 * x + 0.4) * Math.cos(1.1 * z) + 0.02 * Math.sin(0.7 * x - 2.3 * z);
      }));
      for (let c = 0; c < m.nc; c++) {
        const x = (c % NX + 0.5) * T, z = (Math.floor(c / NX) + 0.5) * T;
        m.z[c] = 0.04 * Math.sin(1.3 * x - 0.6 * z) + 0.015 * Math.cos(2.9 * z);
        for (let k = 0; k < 3; k++) m.z[vgcChi(m, c, k)] = [0.05, -0.02, 0.004][k]! * Math.cos((1 + k) * 0.8 * x + 0.5 * z + k);
      }
      const q: [Float64Array, Float64Array] = [new Float64Array(m.nc), new Float64Array(m.nc)];
      for (let Z = 0; Z < NZ; Z++) for (let X = 0; X < NX; X++) {
        const c = Z * NX + X;
        if (X + 1 < NX) q[0][c] = (m.z[c + 1]! - m.z[c]!) / T;
        if (Z + 1 < NZ) q[1][c] = (m.z[c + NX]! - m.z[c]!) / T;
      }
      writeState(m.eta, q, m.z.subarray(m.nc));
      await e.run([{ kernel: K.colCoef, dispatch: pagesG }, { kernel: K.colPrep, dispatch: pagesG }, { kernel: K.colRes0, dispatch: pagesG }]);
      assert.deepEqual(await fail(), [0, 0]);
      let r1 = await readAll();
      const dK = vgcDkDeta(m, m.z), Az = vgcApply(m, m.z);
      let nErr = 0, nMax = 0, rErr = 0, rMax = 0;
      for (let Z = 0; Z < NZ; Z++) for (let X = 0; X < NX; X++) {
        const c = Z * NX + X, want = dK[c]! / m.area;
        nErr = Math.max(nErr, Math.abs(coef(r1.f, X, Z, COLC.N) - want)); nMax = Math.max(nMax, Math.abs(want));
        for (let k = 0; k < 3; k++) { const w = -Az[vgcChi(m, c, k)]!; rErr = Math.max(rErr, Math.abs(coef(r1.f, X, Z, COLC.R + k) - w)); rMax = Math.max(rMax, Math.abs(w)); }
      }
      // colAp at p = chi
      for (let Z = 0; Z < NZ; Z++) for (let X = 0; X < NX; X++) { const c = Z * NX + X; e.write("set", W + CW * bOf(X, Z) + COL.COEF + COL_COEF_WORDS * lOf(X, Z) + COLC.P, new Float32Array([m.z[vgcChi(m, c, 0)]!, m.z[vgcChi(m, c, 1)]!, m.z[vgcChi(m, c, 2)]!])); }
      await e.run([{ kernel: K.colAp, dispatch: pagesG }, { kernel: K.colEta, dispatch: pagesG }, { kernel: K.colKick, dispatch: pagesG }]);
      assert.deepEqual(await fail(), [0, 0]);
      r1 = await readAll();
      const zc = m.z.slice(); zc.fill(0, 0, m.nc); const Ac = vgcApply(m, zc);
      let aErr = 0, aMax = 0, eErr = 0, eMax = 0, qErr = 0, qMax = 0;
      for (let Z = 0; Z < NZ; Z++) for (let X = 0; X < NX; X++) {
        const c = Z * NX + X, b = bOf(X, Z), l = lOf(X, Z);
        for (let k = 0; k < 3; k++) { const w = Ac[vgcChi(m, c, k)]!; aErr = Math.max(aErr, Math.abs(coef(r1.f, X, Z, COLC.AP + k) - w)); aMax = Math.max(aMax, Math.abs(w)); }
        const dEta = dt * Az[c]! / m.area, got = (r1.f[L.set.calm + CALM_WORDS * b + CALM.ETA + l]! * T + y0) - m.eta[c]!;
        eErr = Math.max(eErr, Math.abs(got - dEta)); eMax = Math.max(eMax, Math.abs(dEta));
        // the kick on the +x face: psi' = psi - dt (g (eta - hs) + N), at the state's eta (colKick ran after colEta: its
        // eta is eta' there, so compare with eta' read back)
        if (X + 1 < NX) {
          const etaN = (c2: number, X2: number, Z2: number) => r1.f[L.set.calm + CALM_WORDS * bOf(X2, Z2) + CALM.ETA + lOf(X2, Z2)]! * T + y0 + 0 * c2;
          const w = q[0][c]! - dt * (g * (etaN(c + 1, X + 1, Z) - etaN(c, X, Z)) + (dK[c + 1]! - dK[c]!) / m.area) / T;
          qErr = Math.max(qErr, Math.abs(r1.f[W + CW * b + COL.Q + l]! - w)); qMax = Math.max(qMax, Math.abs(w - q[0][c]!));
        }
      }
      console.log(`column S2 A: N ${(nErr / nMax).toExponential(2)}, r ${(rErr / rMax).toExponential(2)}, Ap ${(aErr / aMax).toExponential(2)}, eta' ${(eErr / eMax).toExponential(2)}, q' ${(qErr / qMax).toExponential(2)} (max error / max value)`);
      assert.ok(nErr <= 1e-4 * nMax && rErr <= 1e-4 * rMax && aErr <= 1e-4 * aMax && eErr <= 1e-4 * eMax && qErr <= 1e-3 * qMax);
      // explicit failure: an unknown KIND on a base page
      e.write("set", L.set.calm + CALM_WORDS * base[0]! + CALM.KIND, new Uint32Array([9]));
      await e.run([{ kernel: K.colCoef, dispatch: pagesG }]);
      assert.deepEqual(await fail(), [1 << 8, COL_FAIL.KIND]);
      e.write("set", 0, new Uint32Array([0, 0]));
      e.write("set", L.set.calm + CALM_WORDS * base[0]! + CALM.KIND, new Uint32Array([CALM_KIND.BASE2]));
      // ---- B: a z-uniform swell along x (lambda 3.2 m, ak 0.15), 60 steps, against the oracle's slice
      const ITS = Number(process.env.COL_ITS ?? 120), lam = 3.2, amp = 0.0764, k = 2 * Math.PI / lam;
      const sl = createVgc({ nx: NX, nz: 1, dx: T, slice: true, hs: 9.2, yB: 0, dt, g }, Array.from({ length: NX }, (_, i) => 9.2 + amp * Math.cos(k * (i + 0.5) * T)));
      const eta0 = new Float64Array(NX * NZ).map((_, c) => sl.eta[c % NX]!);
      writeState(eta0, [new Float64Array(NX * NZ), new Float64Array(NX * NZ)], new Float64Array(3 * NX * NZ));
      const step: BrickPlacement[] = [{ kernel: K.colCoef, dispatch: pagesG }, { kernel: K.colPrep, dispatch: pagesG }, { kernel: K.colKick, dispatch: pagesG },
        { kernel: K.colRes0, dispatch: pagesG }, { kernel: K.colReduce, dispatch: { direct: [1, 1, 1] as [number, number, number] }, z: 0, w: 0 }];
      for (let i = 0; i < ITS; i++) {
        const par = i & 1;
        step.push({ kernel: K.colAp, dispatch: pagesG }, { kernel: K.colReduce, dispatch: { direct: [1, 1, 1] }, z: 1, w: 2 },
          { kernel: K.colUpd, dispatch: pagesG, z: par }, { kernel: K.colReduce, dispatch: { direct: [1, 1, 1] }, z: 0, w: 1 - par },
          { kernel: K.colDir, dispatch: pagesG, z: par });
      }
      step.push({ kernel: K.colEta, dispatch: pagesG });
      let rz0 = 0, rzN = 0, worst = 0, dvol = 0;
      for (let n = 1; n <= 60; n++) {
        await e.run(step);
        if (n === 1 || n === 60) { const gw = await e.read("set", L.set.colGlobal, 2); const gf = new Float32Array(gw.buffer); if (n === 1) rz0 = gf[0]!; rzN = gf[ITS & 1]!; }
        if (n % 20 === 0) {
          for (; sl.steps < n;) (await import("./column-vgc-model")).vgcStep(sl);
          const f = (await readAll()).f; let v = 0;
          for (let Z = 0; Z < NZ; Z++) for (let X = 0; X < NX; X++) {
            const got = f[L.set.calm + CALM_WORDS * bOf(X, Z) + CALM.ETA + lOf(X, Z)]! * T + y0;
            worst = Math.max(worst, Math.abs(got - sl.eta[X]!)); v += got - eta0[Z * NX + X]!;
          }
          dvol = Math.max(dvol, Math.abs(v / (NX * NZ)));
        }
      }
      assert.deepEqual(await fail(), [0, 0]);
      console.log(`column S2 B: 60 steps, ${ITS} block-Jacobi PCG iterations a step: eta vs the oracle ${(worst / amp).toExponential(2)} of a, mean eta drift ${dvol.toExponential(2)} m; step 60's last r.z / step 1's first ${(rzN / rz0).toExponential(2)}`);
      assert.ok(worst <= 1e-3 * amp, `eta ${worst / amp} of a off the oracle`);
    } finally { e.destroy(); }
  });
});
