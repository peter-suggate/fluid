// The vertical-Galerkin column on the brick engine (lane C1; column-design.md phase 1). S1: the layout's column
// records exist only with `column` (which needs `calm`); without it the set and the ABI text are those of the
// layout before the column (verified by hash at landing: fluid-scratch/lod/c1/s1/texthash.mts).
import assert from "node:assert/strict";
import test from "node:test";
import { BrickLayout, COL, COL_COEF_WORDS, COL_GLOBAL_WORDS, COL_MODES, COL_PAGE_WORDS, COL_WORDS, brickAbiWGSL, colMgWords } from "./brick-abi";
import { colCoefWord } from "./brick-column.wgsl";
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
  assert.equal(col.set.reachMark - col.set.col, Math.ceil(COL_WORDS * 40 / 64) * 64 + COL_GLOBAL_WORDS + colMgWords(col.box));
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
async function columnLake(device: GPUDevice, size: 1 | 4 | 16 = 1) {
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
  // the 16x lake is a probe size (createDeepLakeScene; not in the catalog): the 4x definition's method profile
  const { createDeepLakeScene } = await import("../../core/deep-lake-scene");
  const method = getMethod(METHOD), definition = getSceneDefinition(deepLakeId(size === 16 ? 4 : size)), scene = size === 16 ? createDeepLakeScene(16) : sceneDocument(definition);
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
      const coef = (f: Float32Array, X: number, Z: number, k: number) => f[W + CW * bOf(X, Z) + colCoefWord(lOf(X, Z), k)]!;
      const fail = async () => { await e.run([{ kernel: K.colFailMerge, dispatch: { direct: [1, 1, 1] } }]); const h = await e.read("set", 0, 2); return [h[H.FAIL]!, h[H.FAIL_INFO]!]; };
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
      for (let Z = 0; Z < NZ; Z++) for (let X = 0; X < NX; X++) { const c = Z * NX + X; for (let a = 0; a < 3; a++) e.write("set", W + CW * bOf(X, Z) + colCoefWord(lOf(X, Z), COLC.P + a), new Float32Array([m.z[vgcChi(m, c, a)]!])); }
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
      e.write("set", 0, new Uint32Array([0, 0])); e.write("colFail", 0, new Uint32Array([0, 0])); // the latch and the column kernels' own words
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

// S2b (GPU): the multigrid-preconditioned PCG (pressure-column.wgsl.ts) on the same all-column lake: every page
// column a two-page slab based on y4, the column records written directly. mgColumns builds the placements: setup
// (coefficients, N, the multigrid's levels and dense inverse), head (kick, r, z = V(r), r.z), iter(parity) (one PCG
// iteration), solve (head without the kick: a re-solve at the current state), eta.
async function mgColumns(e: import("./brick-engine").BrickEngine, s: { box?: readonly number[]; lattice: readonly number[]; h_m: number }, bj = false) {
  const { snapshot } = await import("./brick-readback");
  const { CALM, CALM_KIND } = await import("./brick-calm.wgsl");
  const { brickColumnKernels, COLC } = await import("./brick-column.wgsl");
  const { H, LIST, CALM_WORDS, COL, COL_WORDS: CW, COL_COEF_WORDS } = await import("./brick-abi");
  const L = e.layout, K = brickColumnKernels(L, { mg: true }), M = K.mg!, snap = await snapshot(e), box = s.box ?? s.lattice;
  const T = 4 * s.h_m, NX = box[0]! / 4, NZ = box[2]! / 4, y0 = 8 * BY * T, W = L.set.col;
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
  const pagesG = { direct: [hf.length, 1, 1] as [number, number, number] }, one = { direct: [1, 1, 1] as [number, number, number] };
  const G = (n: number) => ({ direct: [n, 1, 1] as [number, number, number] });
  const setup: BrickPlacement[] = [{ kernel: K.colCoef, dispatch: pagesG }, { kernel: K.colPrep, dispatch: pagesG }];
  for (let l = 1; l < M.tail; l++) setup.push({ kernel: M.colMgCoarse, dispatch: G(Math.ceil(M.nodes(l) / 64)), z: l, w: BY });
  setup.push({ kernel: M.colMgSetupTail, dispatch: one, w: BY });
  const vcycle: BrickPlacement[] = M.vcycle(BY);
  const start: BrickPlacement[] = [{ kernel: K.colRes0, dispatch: pagesG }, ...vcycle, { kernel: M.colRz, dispatch: pagesG, z: 1 }, { kernel: K.colReduce, dispatch: one, z: 0, w: 0 }];
  // bj: S2a's block-Jacobi PCG on the same placements' shape (the A/B for the multigrid)
  const KB = brickColumnKernels(L);
  if (bj) { setup.splice(2); start.splice(0, start.length, { kernel: KB.colRes0, dispatch: pagesG }, { kernel: KB.colReduce, dispatch: one, z: 0, w: 0 }); }
  const head: BrickPlacement[] = [...setup, { kernel: K.colKick, dispatch: pagesG, z: process.env.COL_GUESS === "prev" ? 0 : 1 }, ...start], solve: BrickPlacement[] = [...setup, ...start];
  const iter = (par: number): BrickPlacement[] => bj ? [{ kernel: KB.colAp, dispatch: pagesG }, { kernel: KB.colReduce, dispatch: one, z: 1, w: 2 },
    { kernel: KB.colUpd, dispatch: pagesG, z: par }, { kernel: KB.colReduce, dispatch: one, z: 0, w: 1 - par }, { kernel: KB.colDir, dispatch: pagesG, z: par }] : [{ kernel: K.colAp, dispatch: pagesG }, { kernel: K.colReduce, dispatch: one, z: 1, w: 2 },
    { kernel: K.colUpd, dispatch: pagesG, z: par }, ...vcycle, { kernel: M.colRz, dispatch: pagesG, z: 0 },
    { kernel: K.colReduce, dispatch: one, z: 0, w: 1 - par }, { kernel: K.colDir, dispatch: pagesG, z: par }];
  const eta: BrickPlacement[] = [{ kernel: K.colEta, dispatch: pagesG }, { kernel: K.colFailMerge, dispatch: one }];
  const bOf = (X: number, Z: number) => base[(Z >> 3) * (NX / 8) + (X >> 3)]!, lOf = (X: number, Z: number) => (Z & 7) * 8 + (X & 7);
  const lo = Math.min(...base), span = (Math.max(...base) + 1 - lo) * CW;
  return { L, K, M, COLC, CALM, CALM_WORDS, COL, CW, COL_COEF_WORDS, H, T, NX, NZ, y0, W, base, lo, span, bOf, lOf, setup, vcycle, head, solve, iter, eta, pagesG };
}

// Each step solves to the engine's tolerance (max|div| <= 0.05 1/s: a chi row's residual over T^2 int|F_m| dy at the
// mean depth, as E3's measure); warm = every step from chi^n. Cold: at the end, chi = 0 at the last state, solved to
// the tolerance and on to a relative residual 1e-6. A swell (env COL_LAM, COL_AK, COL_STEPS: default lambda 3.2,
// ak 0.15, 600 steps = 10 s) against the oracle's exact solves: eta, the period-mean energy (the oracle's H at the
// GPU's eta and psi, psi summed from q) and the mean eta.
test("column (GPU, S2b): multigrid PCG iterations, the swell against the oracle, energy and volume", GPU, async t => {
  const { withUniformDevice } = await import("../../../tests/helpers/uniform-geometric");
  const { createVgc, vgcStep, vgcEnergy } = await import("./column-vgc-model");
  await withUniformDevice("column S2b", async device => {
    const { e, s } = await columnLake(device);
    try {
      await e.assertHealthy();
      const C = await mgColumns(e, s, !!process.env.COL_BJ), { L, COL, CW, COLC, COL_COEF_WORDS, CALM, CALM_WORDS, T, NX, NZ, y0, W, base, lo, span, bOf, lOf } = C;
      const dt = s.dt_s, g = -s.gravity_mps2[1]!, hs = 9.2;
      const fail = async () => { await e.run([{ kernel: C.K.colFailMerge, dispatch: { direct: [1, 1, 1] } }]); const h = await e.read("set", 0, 2); return [h[C.H.FAIL]!, h[C.H.FAIL_INFO]!]; };
      // the divergence measure: the engine's per-cell one, |r_m| / T^3 (a 4h cell's divergence, 1/s); COL_SCALE=depth:
      // |r_m| / (T^2 int_0^hs |F_m| dy), the depth-averaged one (far looser: the swell loses energy at 0.05)
      const scale = process.env.COL_SCALE !== "depth" ? [1, 1, 1].map(v => v / (T * T * T)) : [0, 1, 2].map(m => { const k = VGC_KAPPAS[m]!, c = 1 / (1 + Math.exp(-2 * k * hs)); const ig = c * ((1 - Math.exp(-k * hs)) / k + (Math.exp(-k * hs) - Math.exp(-2 * k * hs)) / k); return 1 / (T * T * (hs - ig)); });
      const resid = async () => {
        const f = new Float32Array((await e.read("set", W + CW * lo, span)).buffer); let mx = 0, n2 = 0;
        for (const b of base) for (let l = 0; l < 64; l++) for (let m = 0; m < 3; m++) { const r = f[CW * (b - lo) + colCoefWord(l, COLC.R + m)]!; mx = Math.max(mx, Math.abs(r) * scale[m]!); n2 += r * r; }
        return { div: mx, norm: Math.sqrt(n2) };
      };
      const TOL = Number(process.env.COL_TOL ?? 0.05), CAP = 40;
      const solveTo = async (n: number, rel = 0, p0 = 0) => {
        let it = 0, r = await resid(); const r0 = r.norm, trace = [r.div];
        while (it < CAP && !(r.div <= TOL && r.norm <= rel * r0 + (rel ? 0 : Infinity))) {
          if (!Number.isFinite(r.div)) throw new Error(`step ${n} iteration ${it}: max|div| ${r.div}, fail ${await fail()}`);
          await e.run(C.iter((it + p0) & 1)); it++; r = await resid(); trace.push(r.div);
        }
        return { it, trace, rel: r.norm / r0 };
      };
      // the swell: eta^0 a z-uniform cosine along x, q = chi = 0 (walls at the box)
      const lam = Number(process.env.COL_LAM ?? 3.2), ak = Number(process.env.COL_AK ?? 0.15), steps = Number(process.env.COL_STEPS ?? 600), k = 2 * Math.PI / lam, amp = Number(process.env.COL_AMP ?? (process.env.COL_AK ? ak / k : 0.0764));
      const sl = createVgc({ nx: NX, nz: 1, dx: T, slice: true, hs, yB: 0, dt, g }, Array.from({ length: NX }, (_, i) => hs + amp * Math.cos(k * (i + 0.5) * T)));
      for (const b of base) e.write("set", W + CW * b, new Float32Array(COL.COEF));
      for (let Z = 0; Z < NZ; Z++) for (let X = 0; X < NX; X++) e.write("set", L.set.calm + CALM_WORDS * bOf(X, Z) + CALM.ETA + lOf(X, Z), new Float32Array([(sl.eta[X]! - y0) / T]));
      // GPU state readback: eta (all columns), row Z = 0's slice model (psi from q) for the energy
      const state = async () => {
        const fc = new Float32Array((await e.read("set", L.set.calm + CALM_WORDS * lo, (Math.max(...base) + 1 - lo) * CALM_WORDS)).buffer);
        const fq = new Float32Array((await e.read("set", W + CW * lo, span)).buffer);
        const eta = (X: number, Z: number) => fc[CALM_WORDS * (bOf(X, Z) - lo) + CALM.ETA + lOf(X, Z)]! * T + y0;
        let vol = 0, rowDev = 0; for (let Z = 0; Z < NZ; Z++) for (let X = 0; X < NX; X++) { vol += eta(X, Z) - hs; rowDev = Math.max(rowDev, Math.abs(eta(X, Z) - eta(X, 0))); }
        const m = createVgc({ nx: NX, nz: 1, dx: T, slice: true, hs, yB: 0, dt, g }, Array.from({ length: NX }, (_, X) => eta(X, 0)));
        for (let X = 1; X < NX; X++) m.z[X] = m.z[X - 1]! + T * fq[CW * (bOf(X - 1, 0) - lo) + COL.Q + lOf(X - 1, 0)]!;
        return { eta: Float64Array.from({ length: NX }, (_, X) => eta(X, 0)), meanEta: vol / (NX * NZ), rowDev, E: vgcEnergy(m) };
      };
      const vol0 = (await state()).meanEta;
      const its: number[] = [], Eg: number[] = [], Eo: number[] = [], tE: number[] = [], S1: number[] = [];
      // the swell's first mode on row 0 (2/N sum (eta - hs) cos k x), every step, for G1 (COL_DUMP: the series' file)
      const mode1 = async () => { const st = await state(); let a = 0; for (let X = 0; X < NX; X++) a += (st.eta[X]! - hs) * Math.cos(k * (X + 0.5) * T); S1.push(2 * a / NX); };
      await mode1();
      let worst = 0, dvol = 0, rowDev = 0; const rowT: number[] = [];
      const sample = async (n: number) => {
        for (; sl.steps < n;) vgcStep(sl);
        const st = await state(); Eg.push(st.E); Eo.push(vgcEnergy(sl)); tE.push(n);
        for (let X = 0; X < NX; X++) worst = Math.max(worst, Math.abs(st.eta[X]! - sl.eta[X]!));
        dvol = Math.max(dvol, Math.abs(st.meanEta - vol0)); rowDev = Math.max(rowDev, st.rowDev); rowT.push(st.rowDev);
      };
      await sample(0);
      // the V-cycle's symmetry and definiteness at the initial state: a.V(b) against b.V(a), a.V(a) > 0 (random a, b)
      if (!process.env.COL_BJ) {
        await e.run(C.setup);
        let seed = 7; const rnd = () => (seed = (seed * 1103515245 + 12345) >>> 0) / 2 ** 32 - 0.5;
        const vec = () => Float32Array.from({ length: 3 * NX * NZ }, rnd), va = vec(), vb = vec();
        const V = async (v: Float32Array) => {
          for (let Z = 0; Z < NZ; Z++) for (let X = 0; X < NX; X++) { const c = Z * NX + X; for (let a = 0; a < 3; a++) e.write("set", W + CW * bOf(X, Z) + colCoefWord(lOf(X, Z), COLC.R + a), v.slice(3 * c + a, 3 * c + a + 1)); }
          await e.run(C.vcycle);
          const f = new Float32Array((await e.read("set", W + CW * lo, span)).buffer);
          return Float64Array.from({ length: 3 * NX * NZ }, (_, i) => { const c = Math.floor(i / 3), X = c % NX, Z = Math.floor(c / NX); return f[CW * (bOf(X, Z) - lo) + colCoefWord(lOf(X, Z), COLC.Z + i % 3)]!; });
        };
        const dot = (x: ArrayLike<number>, y: ArrayLike<number>) => { let q = 0; for (let i = 0; i < x.length; i++) q += x[i]! * y[i]!; return q; };
        const Va = await V(va), Vb = await V(vb), ab = dot(vb, Va), ba = dot(va, Vb), Va2 = await V(va);
        console.log(`V-cycle repeat: ${Va.every((v, i) => Object.is(v, Va2[i])) ? "bitwise equal" : `differs at ${Va.findIndex((v, i) => !Object.is(v, Va2[i]))}`}`);
        console.log(`V-cycle: b.V(a) ${ab.toExponential(4)} a.V(b) ${ba.toExponential(4)} (asymmetry ${(Math.abs(ab - ba) / Math.sqrt(dot(va, Va) * dot(vb, Vb))).toExponential(2)}), a.V(a) ${dot(va, Va).toExponential(3)} b.V(b) ${dot(vb, Vb).toExponential(3)}`);
        if (process.env.COL_SYMONLY) return;
      }
      const every = Number(process.env.COL_SAMPLE ?? 5);
      for (let n = 1; n <= steps; n++) {
        await e.run(C.head);
        const fixed = Number(process.env.COL_FIXED ?? 0);
        const r = fixed ? await (async () => { const tr = [(await resid()).norm]; for (let i = 0; i < fixed; i++) { await e.run(C.iter(i & 1)); if (n <= 3 || n % 100 === 0) tr.push((await resid()).norm); } return { it: fixed, trace: tr.map(v => v / tr[0]!) }; })() : await solveTo(n);
        its.push(r.it);
        if (fixed && n % 100 === 0) console.log(`step ${n}: |r| / |r0| by iteration ${r.trace.map(v => v.toExponential(2)).join(" ")}`);
        if (n <= 3 || process.env.COL_DEBUG) console.log(`step ${n}: max|div| by iteration ${r.trace.map(v => v.toExponential(2)).join(" ")}`);
        await e.run(C.eta);
        await mode1();
        if (n % every === 0) await sample(n);
      }
      assert.deepEqual(await fail(), [0, 0]);
      // cold: chi = 0 at the last state (CHI_PREV keeps chi^n: colPrep's N only), solved without a kick
      for (const b of base) e.write("set", W + CW * b + COL.CHI, new Float32Array(3 * 64));
      await e.run(C.solve);
      const cold = await solveTo(steps + 1), coldTight = await solveTo(steps + 1, 1e-4 / cold.rel, cold.it);
      console.log(`cold: max|div| by iteration ${cold.trace.map(v => v.toExponential(2)).join(" ")}; on to a relative residual 1e-4 in ${cold.it + coldTight.it} iterations (reached ${(cold.rel * coldTight.rel).toExponential(2)})`);
      // period means: the first and the last whole periods (omega from the linear dispersion at the depth)
      const per = Math.round(2 * Math.PI / Math.sqrt(g * k * Math.tanh(k * hs)) / dt);
      const pm = (E: number[], a: number, b: number) => { const v = E.filter((_, i) => tE[i]! >= a && tE[i]! < b); return v.reduce((x, y) => x + y, 0) / v.length; };
      const last = Math.floor(steps / per) * per, dEg = pm(Eg, last - per, last) / pm(Eg, 0, per) - 1, dEo = pm(Eo, last - per, last) / pm(Eo, 0, per) - 1;
      const warm = its.slice(1), wMax = Math.max(...warm), wMean = warm.reduce((x, y) => x + y, 0) / warm.length;
      console.log(`column S2b: lambda ${lam} ak ${+(amp * k).toPrecision(3)}, ${steps} steps, NX ${NX} NZ ${NZ}, levels ${C.M.levels}, tolerance ${TOL}/s: PCG warm max ${wMax} mean ${wMean.toFixed(2)} (histogram ${JSON.stringify(warm.reduce((h: Record<number, number>, v) => (h[v] = (h[v] ?? 0) + 1, h), {}))}), cold ${cold.it}; eta vs the oracle ${(worst / amp).toExponential(2)} of a; period-mean energy drift GPU ${(100 * dEg).toFixed(4)}% oracle ${(100 * dEo).toFixed(4)}% (period ${per} steps, windows 0 and ${last - per}); mean eta drift ${dvol.toExponential(2)} m; z-uniformity ${rowDev.toExponential(2)} m`);
      assert.ok(cold.it <= 10, `cold PCG ${cold.it}`);
      if (process.env.COL_DUMP) (await import("node:fs")).writeFileSync(process.env.COL_DUMP, JSON.stringify({ lam, amp, dt, S1, its, dEg, dEo, rowDev, dvol }));
      // G1 (the default swell, 10 s): the first mode's last amplitude and phase against the all-h reference Rh, with the
      // all-4h reference R4's error as the allowance (lane S's proto2d via fluid-scratch/lod/c1/ref2d.mts, Float64:
      // Rh 14 zero crossings, the last at 9.687544 s, A 0.888514 a; R4 off by 18.04% and 0.4310 rad)
      if (lam === 3.2 && amp === 0.0764 && steps === 600) {
        const c = S1, tz: number[] = [];
        for (let n = 1; n < c.length; n++) if ((c[n - 1]! > 0) !== (c[n]! > 0) && c[n] !== c[n - 1]) tz.push((n - 1 + c[n - 1]! / (c[n - 1]! - c[n]!)) * dt);
        let nb = -1, best = -1;
        for (let n = Math.max(1, Math.floor(tz[tz.length - 1]! / dt) - Math.round(2 / dt)); n < c.length - 1; n++) { const v = Math.abs(c[n]!); if (v >= Math.abs(c[n - 1]!) && v >= Math.abs(c[n + 1]!)) { nb = n; best = v; } }
        const a0 = Math.abs(c[nb - 1]!), d0 = Math.abs(c[nb + 1]!), den = a0 - 2 * best + d0, sh = den !== 0 ? 0.5 * (a0 - d0) / den : 0, A = (best - 0.25 * (a0 - d0) * sh) / amp;
        const om = Math.sqrt(g * k * Math.tanh(k * hs)), dA = A / 0.888514 - 1, dph = om * (9.687544 - tz[13]!);
        console.log(`G1: A ${A.toFixed(4)} a (Rh 0.8885): dA ${(100 * dA).toFixed(2)}% <= 18.04%; dph ${dph.toFixed(4)} <= 0.4310 rad (${tz.length} crossings)`);
        assert.ok(tz.length >= 14 && Math.abs(dA) <= 0.1804 && Math.abs(dph) <= 0.4310, `G1: dA ${dA} dph ${dph}`);
      }
      // cross waves (z-uniformity): bounded by the tolerance, no growth: the max deviation over the last second against
      // the max over the second around 5 s
      const win = (a: number, b: number) => Math.max(...rowT.filter((_, i) => tE[i]! * dt >= a - 1e-9 && tE[i]! * dt <= b + 1e-9));
      if (steps >= 600) {
        const w0 = win(0, 1), w5 = win(4.5, 5.5), w10 = win(9, 10);
        console.log(`cross waves: max |eta - eta(row 0)| at 0-1 s ${w0.toExponential(2)} m, 4.5-5.5 s ${w5.toExponential(2)} m, 9-10 s ${w10.toExponential(2)} m`);
        await t.test("cross waves stay within 2x their 5 s level", { todo: "Fails on main: 0.00147 -> 0.00311 m (about 2.1x), and failed before dd07fbe3 too; the column work is parked (fluid-scratch/lod/c3/handoff.md)" }, () => {
          assert.ok(w10 <= 2 * w5, `cross waves grow: ${w5} -> ${w10}`);
        });
      }
      assert.ok(dvol <= 1e-6, `mean eta drift ${dvol} m`);
      assert.ok(wMax <= 3, `warm PCG up to ${wMax}`);
      // no energy growth (the loss at the tolerance is the coarse tier's kind of damping: reported, not gated)
      if (steps >= 2 * per) assert.ok(dEg <= 1e-3, `energy growth ${dEg}`);
    } finally { e.destroy(); }
  });
});

// S2b timing (env COL_TIME=1; COL_LAKE the lake size, default 4): the column step with 2 PCG iterations (E4's shape:
// setup, kick, r, V-cycle, 2 x (Ap, update, V-cycle, direction), eta), 20 steps a submission, the best of 5; then
// each group 20 times a submission. Run under fluid-gpu-run.sh timing.
test("column (GPU, S2b timing): the column step per 4h column against E4", { skip: !process.env.WEBGPU_NODE_MODULE || !process.env.COL_TIME }, async () => {
  const { withUniformDevice } = await import("../../../tests/helpers/uniform-geometric");
  await withUniformDevice("column S2b timing", async device => {
    const size = Number(process.env.COL_LAKE ?? 4) as 1 | 4 | 16, { e, s } = await columnLake(device, size);
    try {
      const C = await mgColumns(e, s), { L, COL, CW, CALM, CALM_WORDS, T, NX, NZ, y0, W, base, bOf, lOf } = C;
      for (const b of base) e.write("set", W + CW * b, new Float32Array(COL.COEF));
      for (let Z = 0; Z < NZ; Z++) for (let X = 0; X < NX; X++) e.write("set", L.set.calm + CALM_WORDS * bOf(X, Z) + CALM.ETA + lOf(X, Z), new Float32Array([(9.2 + 0.0764 * Math.cos(2 * Math.PI / 3.2 * (X + 0.5) * T) - y0) / T]));
      const step = [...C.head, ...C.iter(0), ...C.iter(1), ...C.eta];
      const time = async (pl: BrickPlacement[], reps: number) => {
        const chain = Array.from({ length: reps }, () => pl).flat(); await e.run(chain);
        let best = Infinity; for (let r = 0; r < 5; r++) { const t0 = performance.now(); await e.run(chain); best = Math.min(best, performance.now() - t0); }
        return best / reps;
      };
      const ms = await time(step, 20), cols = NX * NZ, e4 = 1.468 / 65536;
      // the whole-step chain's latch (the group loop below runs groups alone, e.g. eta without its solve, and latches
      // SPAN / PIVOT on the state it drives: reported separately, reset first)
      const hs = await e.read("set", 0, 2), stepFail = `${hs[0]} 0x${hs[1]!.toString(16)}`;
      e.write("set", 0, new Uint32Array([0, 0])); e.write("colFail", 0, new Uint32Array([0, 0])); // the latch and the column kernels' own words
      const groups: [string, BrickPlacement[]][] = [["setup (coef, prep, coarse, tail)", C.setup], ["kick", [C.head[C.setup.length]!]], ["V-cycle", C.vcycle],
        ["iteration less V-cycle", C.iter(0).filter(p => !C.vcycle.includes(p))], ["eta", C.eta]];
      const parts = [];
      for (const [name, pl] of groups) parts.push(`${name} ${(1e3 * await time(pl, 20)).toFixed(1)} us`);
      if (process.env.COL_TIME_EACH) for (const p of [...C.setup, ...C.vcycle]) parts.push(`${p.kernel.entry}${p.z ?? ""} ${(1e3 * await time([p], 20)).toFixed(1)}`);
      const h = await e.read("set", 0, 2);
      console.log(`column S2b timing: lake ${size}x, ${cols} 4h columns, ${step.length} dispatches a step: ${ms.toFixed(3)} ms a step, ${(1e6 * ms / cols).toFixed(1)} ns a column (E4 ${(1e6 * e4).toFixed(1)}: ratio ${(ms / cols / e4).toFixed(2)}); ${parts.join(", ")}; step-chain fail ${stepFail}; group-loop fail ${h[0]} 0x${h[1]!.toString(16)}`);
    } finally { e.destroy(); }
  });
});
