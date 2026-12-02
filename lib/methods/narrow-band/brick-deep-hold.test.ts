// The deep hold (lane L4, M3a; brick-region-heat.wgsl.ts regionStill, brick-set.wgsl.ts setLists): a C page is DEEP
// where its +-4-tile hood is interior liquid or a closed wall and its 16h cells' 4h faces pass the BULK16 linearity
// test, DEEP_HOLD.dwell heads running to enter and under DEEP_HOLD.leave x the threshold to stay. DEEP pages keep their
// velocity live (C_ACT), hold their level set and 4h seeds (off C_LS), and keep their census and certificate words.
//
// CPU: the placements (the level set on C_LS words, the seeds (uExt4Seed) and uExt4 on C_ACT's, the census and the
// certificate on C_ALL with the DEEP skip in their text), the class bit, and uExt4 writing no seed (its windows read
// their neighbours' seeds in the same dispatch).
//
// GPU (WEBGPU_NODE_MODULE), the 1x deep lake flat (no swell), at rest (no drop) and with its drop:
// - hydrostatic rest (no drop): DEEP pages appear after the dwell (all STILL too), at rest far under the BULK16 floor;
// - each step (both) against a Float64 oracle of the rule from the step's opening U and the head's hood bits: DEEP after the
//   step exactly when the rule (dwell, enter, stay, leave) says so, the dwell word as the rule counts it, and C_LS
//   exactly C_ACT less DEEP;
// - with the drop, a deep page on C_ACT disturbed (one interior face of its U kicked 1 m/s) leaves DEEP the same step, rejoins C_LS, and stays
//   out (its dwell restarts) for the following steps;
// - with the drop, save and restore with DEEP pages: the restored buffers equal the saved words and the steps after reproduce the
//   DEEP pages and C_LS of the same steps run straight on.
// - the 4h extension's seeds, no calm columns (the surface pages over the DEEP pages): with the drop, DEEP pages beside
//   C_LS pages, every C_ACT page's seeds poisoned before uExt4Seed, uExt4Seed..uExt4 leaves every buffer as unpoisoned
//   (no window reads a seed before this step's write), also with C_ACT's pages permuted (reversed; DEEP last), and
//   twice unpoisoned the same.
// - the 16h velocity (lane L5, M3b; inviscid, as the lake): each C_DEEP page's kept field its last field plus the
//   prolongation of its 16h means' change (tangentially constant, normal-linear), each 4h cell's divergence change its
//   16h cell's; a disturbance on the seam face the page above owns sends the page below out the same step.
import assert from "node:assert/strict";
import test from "node:test";
import { BRICK_STRIDE, BrickLayout, F_CLASS, H, LIST, REC } from "./brick-abi";
import { BrickEngine, type BrickEngineState } from "./brick-engine";
import type { BrickPlacement } from "./brick-kernel";
import { CENSUS, RG, brickCensusSchedule } from "./brick-census.wgsl";
import { BRICK_DEEP, DEEP_HOLD, brickRegionHeatSchedule } from "./brick-region-heat.wgsl";
import { fluidStagesAt } from "./brick-fluid-stages";
import { deepVelocity16 } from "./velocity-kernels.wgsl";
import { compositeMGPCG } from "./brick-pressure-solver";
import { brickSceneSetup, type BrickSceneSetup } from "./brick-scene";
import { snapshot } from "./brick-readback";
import { getMethod } from "../../core/method-registry";
import { resolveMethodValues } from "../../core/method-contract";
import { sceneDocument } from "../../core/scene-definition";
import { getSceneDefinition } from "../../core/scenes";
import { deepLakeId } from "../../core/deep-lake-scene";
import "../index";

const GPU = { skip: !process.env.WEBGPU_NODE_MODULE || !BRICK_DEEP };
const METHOD = "uniform-narrow-band-flip";

function lakeSetup(drop: boolean): { setup: BrickSceneSetup; values: Record<string, unknown> } {
  const method = getMethod(METHOD), definition = getSceneDefinition(deepLakeId(1)), scene = sceneDocument(definition);
  // The lake flat (no swell: the cosine's amplitude 0), with its drop or at rest.
  (scene.fluid.initialHeightField as { amplitude_m: number }).amplitude_m = 0;
  if (!drop) (scene.fluid as { initialLiquidVolumes?: unknown[] }).initialLiquidVolumes = [];
  const profile = definition.methodProfile, quality = profile?.methodId === METHOD ? profile.quality : "balanced";
  const values = resolveMethodValues(method, quality, { ...method.appDefaults, ...(profile?.methodId === METHOD ? profile.overrides : {}), engine: "brick" });
  const { setup, gaps } = brickSceneSetup(scene, values);
  assert.ok(setup, gaps.join("; "));
  return { setup, values: values as Record<string, unknown> };
}

test("deep hold: the class bit, C_LS's placements and the DEEP skips in the census, certificate and extension text", () => {
  assert.equal(F_CLASS.DEEP, 1 << 12);
  assert.equal(LIST.C_LS, 19);
  const L = new BrickLayout({ lattice: [128, 128, 128], f: 600, c: 40, b: 0, k: 0, particles: 1 << 16 });
  const code = new Map<string, string>();
  for (const p of brickCensusSchedule(L, k => ({ indirect: k }), LIST.C_ALL, LIST.F_ALL, true, true, true)) code.set(p.kernel.label, p.kernel.code);
  const heat = brickRegionHeatSchedule(L, {});
  for (const p of [...heat.head, ...heat.cert]) code.set(p.kernel.label, p.kernel.code);
  const stages = fluidStagesAt(true)({ layout: L, values: { volumeControlSeconds: 0 }, fluid: { viscosity_Pa_s: 1e-3, density_kg_m3: 1000, surfaceTension_N_m: 0 } } as never);
  for (const p of stages.tail) code.set(p.kernel.label, p.kernel.code);
  for (const label of ["regionDeep", "censusCoarse", "censusCubes", "censusImportance", "censusDecide", "certCoarse", "certError", "uExt4"])
    assert.ok(code.get(label)?.includes("NB_CLASS_DEEP"), `${label} reads the DEEP bit`);
  assert.equal(code.get("regionStill")?.includes("NB_CLASS_DEEP"), BRICK_DEEP);
  assert.equal(code.get("regionHeat")?.includes("RG_HOOD]="), BRICK_DEEP);
});

test("deep hold (GPU): the flat lake at rest and with its drop hold DEEP pages by the rule; a disturbed page leaves the same step; save/restore reproduces them", GPU, async () => {
  const { withUniformDevice } = await import("../../../tests/helpers/uniform-geometric");
  for (const drop of [false, true]) await withUniformDevice(`deep hold ${drop ? "drop" : "rest"}`, async device => {
    const { setup: s, values } = lakeSetup(drop);
    const N = s.lattice;
    // The lake's engine (no sources): the open top, the boot's set, the flat initial φ at rest and the drop's sphere.
    const e = await BrickEngine.create(device, {
      lattice: s.lattice, ...(s.box ? { box: s.box } : {}), ...(s.openTop ? { openTop: true } : {}), farPhi: s.farPhi, h_m: s.h_m, dt_s: s.dt_s, gravity_mps2: s.gravity_mps2,
      capacities: s.capacities, liquid: s.liquid, initial: s.initial, ...(s.bootBricks && s.bootPages ? { bootSet: { bricks: s.bootBricks, pages: s.bootPages } } : {}),
      solver: compositeMGPCG(), stages: fluidStagesAt(true), values, label: "deep-hold-lake", particles: { bandDepth: s.particleBandDepth },
      fluid: { density_kg_m3: s.density_kg_m3, viscosity_Pa_s: s.viscosity_Pa_s, surfaceTension_N_m: s.surfaceTension_N_m },
    });
    try {
      const L = e.layout, S = CENSUS.STRIDE, dt = s.dt_s, h = s.h_m;
      const deep16 = deepVelocity16(true, { viscosity_Pa_s: s.viscosity_Pa_s, density_kg_m3: s.density_kg_m3, surfaceTension_N_m: s.surfaceTension_N_m }, false);
      const floor = DEEP_HOLD.floorH * h / dt;
      const state = async () => {
        await e.fence();
        const s = await snapshot(e), census = await e.read("census");
        const U = await Promise.all([0, 1, 2].map(async a => new Float32Array((await e.read("vel", L.base("vel", "C", `U${a}`), L.cap.c * BRICK_STRIDE)).buffer)));
        const UP = await Promise.all([0, 1, 2].map(async a => new Float32Array((await e.read("vel", L.base("vel", "C", `UP${a}`), L.cap.c * BRICK_STRIDE)).buffer)));
        return { s, census, U, UP };
      };
      type State = Awaited<ReturnType<typeof state>>;
      const keyOf = (P: number[]) => P[0]! | (P[1]! << 10) | (P[2]! << 20);
      const pageOf = (key: number) => [key & 1023, (key >>> 10) & 1023, (key >>> 20) & 1023];
      const classOf = (x: State, cs: number) => x.s.dir[L.dir.crec + 32 * cs + REC.CLASS]!;
      const deepSet = (x: State) => new Set([...x.s.pages].filter(([, cs]) => (classOf(x, cs) & F_CLASS.DEEP) !== 0).map(([k]) => k));
      const listKeys = (x: State, k: number) => new Set(x.s.list(k).map(cs => x.s.dir[L.dir.crec + 32 * cs + REC.KEY]!));
      const reg = (cs: number, r: number) => S * cs + CENSUS.REG + RG.WORDS * r;
      const regionAt = (x: State, R: number[]) => {
        const cs = x.s.pages.get(keyOf(R.map(v => v >> 1))); if (cs === undefined) return undefined;
        return reg(cs, (R[0]! & 1) | ((R[1]! & 1) << 1) | ((R[2]! & 1) << 2));
      };
      const face = (x: State, T: number[], a: number) => {
        if (4 * T[a]! >= N[a]!) return 0;
        const cs = x.s.pages.get(keyOf(T.map(v => v >> 3)));
        if (cs === undefined) return Infinity;
        return x.U[a]![BRICK_STRIDE * cs + ((T[0]! & 7) | ((T[1]! & 7) << 3) | ((T[2]! & 7) << 6))]!;
      };
      // The rule's inputs for page P: hollow from the head's hood bits (after), the velocity ratio from the opening U (before).
      const hollow = (after: State, P: number[]) => {
        for (let l = 0; l < 64; l++) {
          const R = [2 * P[0]! - 1 + (l & 3), 2 * P[1]! - 1 + ((l >> 2) & 3), 2 * P[2]! - 1 + (l >> 4)];
          const beyond = R.some((v, a) => v < 0 || 16 * v >= N[a]!);
          if (beyond) { if (l === 21) return true; continue; }
          const at = regionAt(after, R);
          if (at === undefined || (after.census[at + RG.HOOD]! & 1) === 0) return true;
          if (R.every((v, a) => v >> 1 === P[a]) && after.census[at + RG.HEAT] !== 0) return true;
        }
        return false;
      };
      const ratio = (before: State, P: number[]) => {
        let worst = 0, fastest = 0;
        for (let r = 0; r < 8; r++) {
          const R = [2 * P[0]! + (r & 1), 2 * P[1]! + ((r >> 1) & 1), 2 * P[2]! + (r >> 2)];
          if (R.some((v, a) => 16 * v >= N[a]!)) continue;
          for (let a = 0; a < 3; a++) {
            const u = (a + 1) % 3, v = (a + 2) % 3, o = R.map(x => 4 * x);
            const at = (j: number, k: number) => { const T = [...o]; T[u]! += j & 3; T[v]! += j >> 2; T[a]! += k; return face(before, T, a); };
            let lo = 0, hi = 0, speed = 0;
            for (let j = 0; j < 16; j++) { const x = at(j, 0), y = at(j, 4); lo += x; hi += y; speed = Math.max(speed, Math.abs(x), Math.abs(y)); }
            lo /= 16; hi /= 16;
            let error = 0;
            for (let k = 1; k < 4; k++) for (let j = 0; j < 16; j++) { const x = at(j, k); error = Math.max(error, Math.abs(x - (lo + 0.25 * k * (hi - lo)))); speed = Math.max(speed, Math.abs(x)); }
            worst = Math.max(worst, error / (DEEP_HOLD.relative * speed + DEEP_HOLD.floorH * h / dt)); fastest = Math.max(fastest, speed);
          }
        }
        // M3b's test one level up: the twelve 16h lines (planes 0, 4 and 8 of the page's 16h face means).
        const mean16 = (T: number[], a: number) => {
          const u = (a + 1) % 3, v = (a + 2) % 3; let sum = 0;
          for (let j = 0; j < 16; j++) { const X = [...T]; X[u]! += j & 3; X[v]! += j >> 2; sum += face(before, X, a); }
          return sum / 16;
        };
        for (let l = 0; l < 12; l++) {
          const a = l >> 2, T = P.map(x => 8 * x); T[(a + 1) % 3]! += 4 * (l & 1); T[(a + 2) % 3]! += 4 * ((l >> 1) & 1);
          const lo = mean16(T, a); T[a]! += 4; const mid = mean16(T, a); T[a]! += 4; const hi = mean16(T, a);
          const error = Math.abs(mid - 0.5 * (lo + hi)), speed = Math.max(Math.abs(lo), Math.abs(mid), Math.abs(hi));
          worst = Math.max(worst, Number.isFinite(error) ? error / (DEEP_HOLD.relative * speed + DEEP_HOLD.floorH * h / dt) : Infinity);
        }
        return { ratio: Number.isFinite(worst) ? worst : Infinity, speed: fastest };
      };
      const dwellOf = (x: State, cs: number) => (x.census[reg(cs, 0) + RG.HOOD]! >>> 8) & 255;
      const checkStep = (before: State, after: State, tally: { pages: number; deep: number; borderline: number; churn: number }) => {
        // Pages that entered or left this step (the air's reach ring above the surface): the rule's inputs about them
        // changed inside the step, so a page whose hood (the pages P - 1..P + 1) holds one is not checked.
        const churn = [...after.s.pages.keys()].filter(k => !before.s.pages.has(k)).concat([...before.s.pages.keys()].filter(k => !after.s.pages.has(k))).map(pageOf);
        const near = (P: number[]) => churn.some(Q => Q.every((v, a) => Math.abs(v - P[a]!) <= 1));
        const ls = listKeys(after, LIST.C_LS), act = listKeys(after, LIST.C_ACT);
        for (const [key, cs] of after.s.pages) {
          const P = pageOf(key), was = before.s.pages.get(key) === cs && (classOf(before, cs) & F_CLASS.DEEP) !== 0, deep = (classOf(after, cs) & F_CLASS.DEEP) !== 0;
          const children = after.s.dir[L.dir.crec + 32 * cs + REC.C_CHILDREN]!;
          // C_LS is C_ACT less DEEP, and on a calm layout (calm on by default for the tiered stages) less HF.
          const hf = (classOf(after, cs) & F_CLASS.HF) !== 0;
          assert.equal(ls.has(key), act.has(key) && !deep && !hf, `page ${P}: C_LS ${ls.has(key)}, C_ACT ${act.has(key)}, DEEP ${deep}, HF ${hf}`);
          if (near(P) || before.s.pages.get(key) !== cs) { tally.churn++; continue; }
          const d0 = dwellOf(before, cs), d1 = dwellOf(after, cs);
          let want = false, dwell = 0;
          const r = ratio(before, P);
          // The reach (M3b): the fastest 4h face under DEEP_HOLD.reachCells h a step, else structurally out.
          // Calm columns: a page HF at the head's regionStill (before the step's certificate) is the slab's, never DEEP,
          // its dwell 0.
          const hfHead = before.s.pages.get(key) === cs && (classOf(before, cs) & F_CLASS.HF) !== 0;
          if (!hfHead && !hollow(after, P) && r.speed * dt <= DEEP_HOLD.reachCells * h) {
            const x = r.ratio;
            if (Math.abs(x - 1) < 1e-3 || Math.abs(x - DEEP_HOLD.leave) < 2e-3) { tally.borderline++; continue; }
            if (was) { want = x < DEEP_HOLD.leave; dwell = want ? d0 : 0; }
            else { dwell = x < 1 ? Math.min(d0 + 1, 255) : 0; want = dwell >= DEEP_HOLD.dwell; }
          }
          assert.equal(d1, dwell, `page ${P}: dwell ${d0} -> ${d1}, the rule's ${dwell}`);
          assert.equal(deep, want && children === 0, `page ${P}: DEEP ${was} -> ${deep}, the rule's ${want} (children ${children})`);
          tally.pages++; if (deep) tally.deep++;
        }
      };
      // The 16h velocity (M3b): each C_DEEP page's kept field after the step (U - UP: uExt4 publishes UP = U - the
      // keep on a DEEP page) is its own faces' last field (the last step's U, which uExt4 published as US) plus the
      // prolongation of its 16h means' change: the change constant across each 16h face on planes 0 and 4, linear along
      // the normal on planes 1..3 (between 0 and 4) and 5..7 (from 4 toward the page above's plane 0), so every 4h
      // cell's divergence change is its 16h cell's. Checked on pages C_DEEP both steps.
      const prolong = { faces: 0, cells: 0, worst: 0, div: 0, moved: 0 };
      const checkProlong = (before: State, x: State) => {
        const deepList = new Set(x.s.list(LIST.C_DEEP)), was = new Set(before.s.list(LIST.C_DEEP));
        for (const cs of deepList) {
          if (!was.has(cs)) continue;
          const P = pageOf(x.s.dir[L.dir.crec + 32 * cs + REC.KEY]!);
          const at = (t: number[]) => BRICK_STRIDE * cs + (t[0]! | (t[1]! << 3) | (t[2]! << 6));
          const change = (a: number, t: number[]) => { const i = at(t); return (x.U[a]![i]! - x.UP[a]![i]!) - before.U[a]![i]!; };
          const scale = (a: number) => { let m = 0; for (let i = 0; i < 512; i++) m = Math.max(m, Math.abs(x.U[a]![BRICK_STRIDE * cs + i]!)); return m; };
          for (let a = 0; a < 3; a++) {
            const u = (a + 1) % 3, v = (a + 2) % 3, tol = 1e-6 + 1e-5 * scale(a);
            for (let n = 0; n < 8; n++) for (let tu = 0; tu < 8; tu++) for (let tv = 0; tv < 8; tv++) {
              const t = [0, 0, 0]; t[a] = n; t[u] = tu; t[v] = tv;
              if (4 * (8 * P[a]! + n) === 0) continue; // the wall's face
              const got = change(a, t);
              const c0 = [...t]; c0[u] = tu & ~3; c0[v] = tv & ~3;
              let want: number;
              if ((n & 3) === 0) { want = change(a, c0); }
              else if (n < 4) { const lo = [...c0], hi = [...c0]; lo[a] = 0; hi[a] = 4; const f = n / 4; want = (1 - f) * change(a, lo) + f * change(a, hi); }
              else { const p4 = [...c0], p5 = [...c0]; p4[a] = 4; p5[a] = 5; const d = change(a, p5) - change(a, p4); want = change(a, p4) + (n - 4) * d; }
              prolong.faces++; prolong.worst = Math.max(prolong.worst, Math.abs(got - want) / tol); prolong.moved = Math.max(prolong.moved, Math.abs(got));
              assert.ok(Math.abs(got - want) <= tol, `page ${P} axis ${a} tile ${t}: change ${got}, the prolongation's ${want}`);
            }
          }
          // The divergence change of each 4h cell of the page's region-0 16h cells against its 16h cell's.
          for (let r = 0; r < 8; r++) for (let c = 0; c < 64; c++) {
            const o = [4 * (r & 1), 2 * (r & 2), (r & 4)], t = [o[0]! + (c & 3), o[1]! + ((c >> 2) & 3), o[2]! + (c >> 4)];
            let d4 = 0, d16 = 0, ok = true;
            for (let a = 0; a < 3 && ok; a++) {
              const up = [...t]; up[a]! += 1;
              const mLo = [...o], mHi = [...o]; mHi[a]! += 4;
              if (up[a]! < 8 && mHi[a]! < 8) { d4 += change(a, up) - change(a, t); d16 += (change(a, mHi) - change(a, mLo)) / 4; }
              else ok = false;
            }
            if (!ok) continue;
            prolong.cells++; prolong.div = Math.max(prolong.div, Math.abs(d4 - d16));
          }
        }
      };
      e.advance(2 * DEEP_HOLD.dwell); await e.assertHealthy();
      let prev = await state();
      const tally = { pages: 0, deep: 0, borderline: 0, churn: 0 };
      for (let step = 0; step < 8; step++) {
        e.advance(1);
        const cur = await state();
        checkStep(prev, cur, tally);
        if (deep16) checkProlong(prev, cur);
        prev = cur;
      }
      if (deep16) {
        console.log(`deep hold ${drop ? "drop" : "rest"} 16h prolongation: ${prolong.faces} faces, worst ${prolong.worst.toFixed(3)} of the tolerance, max |change| ${prolong.moved.toExponential(2)} m/s; ${prolong.cells} cells, max |div4 - div16| ${prolong.div.toExponential(2)} m/s`);
        if (drop) assert.ok(prolong.faces > 0 && prolong.cells > 0, "the drop's lake integrates C_DEEP pages at 16h");
        assert.ok(prolong.div <= 1e-5, "a 4h cell's divergence is its 16h cell's");
      }
      await e.assertHealthy();
      const deep = deepSet(prev), act = listKeys(prev, LIST.C_ACT), live = [...deep].filter(k => act.has(k));
      let rest = 0;
      for (const key of deep) { const cs = prev.s.pages.get(key)!; for (let a = 0; a < 3; a++) for (let i = 0; i < 512; i++) rest = Math.max(rest, Math.abs(prev.U[a]![BRICK_STRIDE * cs + i]!)); }
      console.log(`deep hold ${drop ? "drop" : "rest"}: ${prev.s.pages.size} pages, DEEP ${deep.size} (${live.length} on C_ACT; C_ACT ${act.size}, C_LS ${prev.s.header[H.LIST_COUNT + LIST.C_LS]}); oracle ${tally.pages} page-steps (${tally.deep} DEEP, ${tally.borderline} borderline and ${tally.churn} beside a page's churn skipped); DEEP pages' max |U| ${rest.toExponential(3)} m/s (BULK16 floor ${floor.toExponential(3)})`);
      assert.ok(deep.size > 0, "the deep lake holds DEEP pages");
      if (!drop) {
        // Hydrostatic rest: the tank's DEEP pages (here all STILL too: 1.4e-5 m/s after 68 steps, the still tank's own
        // residual) at rest.
        assert.ok(rest < 1e-2 * floor, `hydrostatic rest: DEEP pages' max |U| ${rest} under 1e-2 of the floor ${floor}`);
        await e.assertHealthy();
        return;
      }
      assert.ok(live.length > 0, "the drop's lake holds DEEP pages its step integrates (C_ACT)");

      // A disturbed deep page leaves the same step: one interior face (plane 3 of its region 0, axis y) kicked 1 m/s.
      const [victim] = live.filter(k => !hollow(prev, pageOf(k)));
      assert.ok(victim !== undefined);
      const vcs = prev.s.pages.get(victim)!, P = pageOf(victim), t = (3 | (3 << 3) | (3 << 6));
      const at = L.base("vel", "C", "U1") + BRICK_STRIDE * vcs + t;
      e.write("vel", at, new Float32Array([prev.U[1]![BRICK_STRIDE * vcs + t]! + 1.0]));
      const kicked = await state();
      assert.ok(ratio(kicked, P).ratio > DEEP_HOLD.leave, "the kick fails the stay threshold");
      e.advance(1);
      let cur = await state();
      assert.equal(classOf(cur, vcs) & F_CLASS.DEEP, 0, `the disturbed page ${P} leaves DEEP the same step`);
      assert.ok(listKeys(cur, LIST.C_LS).has(victim), "the disturbed page rejoins C_LS");
      assert.equal(dwellOf(cur, vcs), 0, "its dwell restarts");
      for (let step = 0; step < 4; step++) {
        e.advance(1); cur = await state();
        assert.equal(classOf(cur, vcs) & F_CLASS.DEEP, 0, `the disturbed page stays out for the dwell (step ${step + 1})`);
        assert.ok(dwellOf(cur, vcs) <= step + 1);
      }
      await e.assertHealthy();

      // The leave test is tier-invariant (M3b): a disturbance outside a DEEP page, on the 16h face the page above
      // owns (its plane 0, the page's plane 8: all 16 subfaces kicked 1 m/s), sends the page out the same step,
      // though the page's own 4h faces stay the prolongation's line.
      if (deep16) {
        const now = await state(), deepNow = deepSet(now), actNow = listKeys(now, LIST.C_ACT);
        const seamVictim = [...deepNow].find(k => {
          const Q = pageOf(k); Q[1]! += 1;
          return actNow.has(k) && !hollow(now, pageOf(k)) && 32 * Q[1]! < N[1]! && now.s.pages.has(keyOf(Q));
        });
        assert.ok(seamVictim !== undefined, "a C_DEEP page with a page above");
        const sP = pageOf(seamVictim), sQ = [...sP]; sQ[1]! += 1;
        const scs = now.s.pages.get(seamVictim)!, qcs = now.s.pages.get(keyOf(sQ))!;
        for (let j = 0; j < 16; j++) {
          const t = (j & 3) | (0 << 3) | ((j >> 2) << 6), at = L.base("vel", "C", "U1") + BRICK_STRIDE * qcs + t;
          e.write("vel", at, new Float32Array([now.U[1]![BRICK_STRIDE * qcs + t]! + 1.0]));
        }
        const seamKicked = await state();
        assert.ok(ratio(seamKicked, sP).ratio > DEEP_HOLD.leave, "the seam kick fails the victim's 16h stay threshold");
        e.advance(1); cur = await state();
        assert.equal(classOf(cur, scs) & F_CLASS.DEEP, 0, `the page ${sP} below a disturbed seam leaves DEEP the same step`);
        assert.ok(listKeys(cur, LIST.C_LS).has(seamVictim), "and rejoins C_LS");
        await e.assertHealthy();
      }

      // Save and restore with DEEP pages.
      const saved: BrickEngineState = await e.save();
      e.advance(6); const straight = await state();
      await e.restore(saved);
      for (const name of ["census", "set", "dir", "vel", "phi"]) assert.deepEqual(await e.read(name), saved.buffers.get(name), `restored ${name}`);
      e.advance(6); const replay = await state();
      assert.deepEqual([...deepSet(replay)].sort(), [...deepSet(straight)].sort(), "the restored steps hold the same DEEP pages");
      assert.deepEqual([...listKeys(replay, LIST.C_LS)].sort(), [...listKeys(straight, LIST.C_LS)].sort(), "and the same C_LS");
      console.log(`deep hold save/restore: DEEP ${deepSet(straight).size} pages straight and restored`);
      await e.assertHealthy();
    } finally { e.destroy(); }
  });
});

// Past the box as past the lattice (lane W3, 2026-12-01): a padded lake (its x walls at 0 and 48 in a 64-wide lattice,
// half a page short of the storage edge) holds DEEP pages at its box wall as at its storage edge. The deep hold's region
// words read the regions 16 cells wide from the lattice's 0, so the box wall's page (x 32..63) holds the box's last
// region (32..47) and a region wholly past it (48..63). Each read past the box: the interior bit took that page's
// corners up to the lattice's plane (NB_PHI_FAR past the box: never interior), the region wholly past the box was a
// lattice region (its hood bit 0, not a closed wall's), and the BULK16 test read faces past the wall. So no page of the
// box wall's column was ever DEEP, while the storage edge's column (a region past the lattice is a closed wall's) was.
// Now regions, corners and faces stop at the box's walls.
test("deep hold: past the box as past the lattice in the region words, the census's corner and the calm columns' slab velocity (padded text; unpadded unchanged)", async () => {
  const { BOX_TOKEN } = await import("./brick-abi");
  const { brickCensusKernels } = await import("./brick-census.wgsl");
  const { brickCalmVelocityKernels } = await import("./brick-calm.wgsl");
  const opts = { lattice: [32, 32, 32] as const, f: 125, c: 8, b: 0, k: 0, particles: 1024, calm: true };
  const P = new BrickLayout({ ...opts, box: [24, 16, 24] }), U = new BrickLayout({ ...opts });
  const kernels = (L: BrickLayout) => ([...Object.values(brickRegionHeatSchedule(L, {}).kernels), ...Object.values(brickCensusKernels(L)), ...Object.values(brickCalmVelocityKernels(L))] as unknown[])
    .filter((k): k is { label: string; code: string } => typeof (k as { code?: unknown })?.code === "string");
  const padded = kernels(P), plain = kernels(U), code = (label: string) => padded.find(k => k.label === label)!.code;
  for (const k of padded) assert.ok(!k.code.includes(BOX_TOKEN), `${k.label}: token unresolved`);
  for (const k of plain) assert.ok(!k.code.includes("NB_BOX") && !k.code.includes(BOX_TOKEN), `${k.label}: an unpadded kernel names the box`);
  // A region wholly past the box holds no tile (rgInLattice), the interior bit's corners stop at the box's plane, and the
  // deep pass's regions past it are past a closed wall, its faces on and past the box's plane the wall's 0.
  for (const label of ["regionHeat", "regionSpread", "regionStill", "certError"]) assert.match(code(label), /fn rgInLattice\(R:vec3i\)->bool\{return all\(R>=vec3i\(0\)\)&&all\(16\*R<NB_BOX\);\}/, label);
  assert.match(code("regionHeat"), /let n=clamp\(\(NB_BOX\+vec3i\(3\)\)\/4-o,vec3i\(0\),vec3i\(4\)\);/);
  assert.match(code("regionStill"), /let lo=R<vec3i\(0\);let hi=16\*R>=NB_BOX;/);
  assert.match(code("regionStill"), /fn rsFace\(T:vec3i,a:u32,cs:u32\)->f32\{\n  if\(4\*T\[a\]>=NB_BOX\[a\]\)\{return 0\.0;\}/);
  // censusDecide's corner reads far past the box, as nbCVertex and nbFVertex do (242e7c4f).
  assert.match(code("censusDecide"), /fn cdCornerPhi\(T:vec3i\)->f32\{\n  let v=4\*T;\n  if\(any\(v<vec3i\(0\)\)\|\|any\(v>NB_BOX\)\)\{return NB_PHI_FAR\*cH;\}/);
  // The calm columns' slab velocity: a corner past the box is far and a tile past it is not live, as past the lattice.
  for (const label of ["hfAdvect", "hfTransfer", "hfExtend"]) {
    assert.match(code(label), /if\(any\(v<vec3i\(0\)\)\|\|any\(4\*v>NB_BOX\)\)\{return NB_PHI_FAR;\}/, label);
    assert.match(code(label), /fn hvLive\(T:vec3i\)->bool\{\n  if\(any\(T<vec3i\(0\)\)\|\|any\(4\*T>=NB_BOX\)\)\{return false;\}/, label);
  }
  // Unpadded, the same rules at the lattice (the text before the box: NB_WALL_BOX resolves to NB_LATTICE).
  const plainCode = (label: string) => plain.find(k => k.label === label)!.code;
  assert.match(plainCode("regionHeat"), /all\(16\*R<NB_LATTICE\)/);
  assert.match(plainCode("hfExtend"), /any\(4\*T>=NB_LATTICE\)\)\{return false;\}/);
});

test("deep hold (GPU): a padded lake's box wall holds DEEP pages as its storage edge does (the regions past the box are past a closed wall)", GPU, async () => {
  const { withUniformDevice } = await import("../../../tests/helpers/uniform-geometric");
  await withUniformDevice("deep hold padded", async device => {
    const method = getMethod(METHOD), definition = getSceneDefinition(deepLakeId(1)), scene = sceneDocument(definition);
    (scene.fluid.initialHeightField as { amplitude_m: number }).amplitude_m = 0;
    (scene.fluid as { initialLiquidVolumes?: unknown[] }).initialLiquidVolumes = [];
    // A small lake (64 x 64 in x and z, 128 cells tall, the surface 24 cells into its third page, the open top's headroom above):
    // two page columns in x, the box wall's and the storage edge's, each a page's hood from the other.
    const cell = scene.voxelDomain.finestCellSize_m;
    scene.container = { ...scene.container, width_m: 48 * cell, height_m: 128 * cell, depth_m: 64 * cell };
    (scene.fluid.initialHeightField as { baseHeight_m: number }).baseHeight_m = 88 * cell;
    delete (scene.fluid as { brickPools?: unknown }).brickPools;
    const profile = definition.methodProfile, quality = profile?.methodId === METHOD ? profile.quality : "balanced";
    const values = resolveMethodValues(method, quality, { ...method.appDefaults, ...(profile?.methodId === METHOD ? profile.overrides : {}), engine: "brick" });
    const { setup: s, gaps } = brickSceneSetup(scene, values);
    assert.ok(s, gaps.join("; "));
    assert.deepEqual([s.lattice[0], s.lattice[2]], [64, 64]); assert.deepEqual([s.box?.[0], s.box?.[2]], [48, 64]);
    const e = await BrickEngine.create(device, {
      lattice: s.lattice, ...(s.box ? { box: s.box } : {}), ...(s.openTop ? { openTop: true } : {}), farPhi: s.farPhi, h_m: s.h_m, dt_s: s.dt_s, gravity_mps2: s.gravity_mps2,
      capacities: s.capacities, liquid: s.liquid, initial: s.initial, ...(s.bootBricks && s.bootPages ? { bootSet: { bricks: s.bootBricks, pages: s.bootPages } } : {}),
      solver: compositeMGPCG(), stages: fluidStagesAt(true), values, label: "deep-hold-padded", particles: { bandDepth: s.particleBandDepth },
      fluid: { density_kg_m3: s.density_kg_m3, viscosity_Pa_s: s.viscosity_Pa_s, surfaceTension_N_m: s.surfaceTension_N_m },
    });
    try {
      // The heat fades in 30 heads and the dwell takes 30 more (the rest test's 2 x dwell).
      e.advance(2 * DEEP_HOLD.dwell + 6); await e.assertHealthy(); await e.fence();
      const x = await snapshot(e), L = e.layout;
      const column = (px: number) => [...x.pages].filter(([k, cs]) => (k & 1023) === px && (x.dir[L.dir.crec + 32 * cs + REC.CLASS]! & F_CLASS.DEEP) !== 0)
        .map(([k]) => `${(k >>> 10) & 1023},${(k >>> 20) & 1023}`).sort();
      const edge = column(0), wall = column(1);
      console.log(`padded lake: DEEP pages (y,z) at the storage edge [${edge.join(" ")}], at the box wall [${wall.join(" ")}]`);
      assert.ok(edge.length > 0, "the storage edge's column holds DEEP pages");
      assert.deepEqual(wall, edge, "the box wall's column holds the storage edge's DEEP pages");
    } finally { e.destroy(); }
  });
});

test("deep hold: uExt4 writes no seed; uExt4Seed seeds the DEEP pages (C_ACT) a dispatch before uExt4's windows read them", () => {
  const L = new BrickLayout({ lattice: [128, 128, 128], f: 600, c: 40, b: 0, k: 0, particles: 1 << 16 });
  const stages = fluidStagesAt(true)({ layout: L, values: { volumeControlSeconds: 0 }, fluid: { viscosity_Pa_s: 0, density_kg_m3: 1000, surfaceTension_N_m: 0 } } as never);
  const tail = stages.tail.map(p => p.kernel), seed = tail.findIndex(k => k.label === "uExt4Seed"), ext = tail.findIndex(k => k.label === "uExt4");
  assert.ok(seed >= 0 && seed < ext, "uExt4Seed runs before uExt4");
  // fext4 region 0 (the seeds) is written by uExt4Seed (and hfExtend) alone: uExt4 stores region 1 (its state).
  assert.deepEqual([...tail[ext]!.code.matchAll(/x4Store\([^,]+,(\w+),/g)].map(m => m[1]), ["1u"]);
  assert.ok(tail[seed]!.code.includes("nbListSlot(NB_LIST_C_ACT,"), "uExt4Seed runs C_ACT's pages");
});

test("deep hold (GPU): no calm columns, the drop's DEEP pages beside C_LS pages; poisoned seeds before uExt4Seed leave uExt4Seed..uExt4 exact", GPU, async () => {
  const { withUniformDevice } = await import("../../../tests/helpers/uniform-geometric");
  await withUniformDevice("deep hold seeds", async device => {
    const { setup: s, values } = lakeSetup(true);
    const e = await BrickEngine.create(device, {
      lattice: s.lattice, ...(s.box ? { box: s.box } : {}), ...(s.openTop ? { openTop: true } : {}), farPhi: s.farPhi, h_m: s.h_m, dt_s: s.dt_s, gravity_mps2: s.gravity_mps2,
      capacities: s.capacities, liquid: s.liquid, initial: s.initial, ...(s.bootBricks && s.bootPages ? { bootSet: { bricks: s.bootBricks, pages: s.bootPages } } : {}),
      solver: compositeMGPCG(), stages: fluidStagesAt(true), values, label: "deep-hold-seeds", particles: { bandDepth: s.particleBandDepth }, calm: false,
      fluid: { density_kg_m3: s.density_kg_m3, viscosity_Pa_s: s.viscosity_Pa_s, surfaceTension_N_m: s.surfaceTension_N_m },
    });
    try {
      const L = e.layout;
      e.advance(2 * DEEP_HOLD.dwell + 4); await e.assertHealthy();
      const schedule = (e as unknown as { scheduleNow: { part1: BrickPlacement[]; part2: BrickPlacement[] } }).scheduleNow;
      const all = [...schedule.part1, ...schedule.part2];
      const i0 = all.findIndex(p => p.kernel.label === "uExt4Seed"), i1 = all.findIndex(p => p.kernel.label === "uExt4");
      assert.ok(i0 >= 0 && i1 > i0);
      // The state just before uExt4Seed: the step's placements up to it.
      const S0 = await e.save();
      await e.run(all.slice(0, i0)); await e.fence();
      const S1 = await e.save();
      const x = await snapshot(e), keyOf = (P: number[]) => P[0]! | (P[1]! << 10) | (P[2]! << 20);
      const classOf = (cs: number) => x.dir[L.dir.crec + 32 * cs + REC.CLASS]!, keyAt = (cs: number) => x.dir[L.dir.crec + 32 * cs + REC.KEY]!;
      const ls = new Set(x.list(LIST.C_LS).map(keyAt)), act = x.list(LIST.C_ACT), deep = act.filter(cs => (classOf(cs) & F_CLASS.DEEP) !== 0);
      const beside = deep.filter(cs => { const k = keyAt(cs), P = [k & 1023, (k >>> 10) & 1023, (k >>> 20) & 1023];
        for (let a = 0; a < 3; a++) for (const d of [-1, 1]) { const Q = [...P]; Q[a]! += d; if (Q[a]! >= 0 && ls.has(keyOf(Q))) return true; } return false; });
      assert.ok(beside.length > 0, `DEEP pages beside C_LS pages (${deep.length} DEEP on C_ACT)`);
      const words = async () => (await e.save()).buffers;
      // Poisoned, C_ACT's workgroups also run in a permuted page order (the list's words, put back after): a window that
      // read a seed the same dispatch writes would see the poison wherever its writer now runs later.
      const at = L.set.lists[LIST.C_ACT]!, order = Uint32Array.from(act);
      const span = async (poison: boolean, permute?: (o: Uint32Array<ArrayBuffer>) => Uint32Array<ArrayBuffer>) => {
        await e.restore(S1);
        if (poison) { const p = new Float32Array(4608); for (let i = 0; i < 4608; i += 3) { p[i] = 7; p[i + 1] = -7; p[i + 2] = 0; } for (const cs of act) e.write("fext4", cs * 9216, p); }
        if (permute) e.write("set", at, permute(order.slice()));
        await e.run(all.slice(i0, i1 + 1));
        if (permute) e.write("set", at, order.slice());
        await e.fence(); return words();
      };
      const diff = (u: ReadonlyMap<string, Uint32Array>, v: ReadonlyMap<string, Uint32Array>) => [...u].map(([n, a]) => { const b = v.get(n)!; let d = 0; for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) d++; return d ? `${n} ${d}` : ""; }).filter(Boolean);
      const a0 = await span(false), a1 = await span(false), b = await span(true);
      const reversed = await span(true, o => o.reverse()), deepLast = await span(true, o => Uint32Array.from([...o].sort((x, y) => ((classOf(x) & F_CLASS.DEEP) - (classOf(y) & F_CLASS.DEEP)) || x - y)));
      console.log(`deep hold seeds: ${deep.length} DEEP pages on C_ACT, ${beside.length} beside C_LS pages, ${act.length} C_ACT; poisoned ${diff(a0, b).join(", ") || "exact"}; reversed ${diff(a0, reversed).join(", ") || "exact"}; DEEP last ${diff(a0, deepLast).join(", ") || "exact"}`);
      assert.deepEqual(diff(a0, a1), [], "the span repeats exactly");
      assert.deepEqual(diff(a0, b), [], "no window reads a seed before this step's write");
      assert.deepEqual(diff(a0, reversed), [], "the span is independent of C_ACT's page order (reversed)");
      assert.deepEqual(diff(a0, deepLast), [], "the span is independent of C_ACT's page order (DEEP pages last)");
      await e.restore(S0);
    } finally { e.destroy(); }
  });
});
