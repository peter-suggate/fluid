// The deep hold (lane L4, M3a; brick-region-heat.wgsl.ts regionStill, brick-set.wgsl.ts setLists): a C page is DEEP
// where its +-4-tile hood is interior liquid or a closed wall and its 16h cells' 4h faces pass the BULK16 linearity
// test, DEEP_HOLD.dwell heads running to enter and under DEEP_HOLD.leave x the threshold to stay. DEEP pages keep their
// velocity live (C_ACT), hold their level set and 4h seeds (off C_LS), and keep their census and certificate words.
//
// CPU: the placements (the level set and the seeds on C_LS words, uExt4 on C_ACT's, the census and the certificate on
// C_ALL with the DEEP skip in their text) and the class bit.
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
import assert from "node:assert/strict";
import test from "node:test";
import { BRICK_STRIDE, BrickLayout, F_CLASS, H, LIST, REC } from "./brick-abi";
import { BrickEngine, type BrickEngineState } from "./brick-engine";
import { CENSUS, RG, brickCensusSchedule } from "./brick-census.wgsl";
import { BRICK_DEEP, DEEP_HOLD, brickRegionHeatSchedule } from "./brick-region-heat.wgsl";
import { fluidStagesAt } from "./brick-fluid-stages";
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
      const floor = DEEP_HOLD.floorH * h / dt;
      const state = async () => {
        await e.fence();
        const s = await snapshot(e), census = await e.read("census");
        const U = await Promise.all([0, 1, 2].map(async a => new Float32Array((await e.read("vel", L.base("vel", "C", `U${a}`), L.cap.c * BRICK_STRIDE)).buffer)));
        return { s, census, U };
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
          // C_LS is C_ACT less DEEP.
          assert.equal(ls.has(key), act.has(key) && !deep, `page ${P}: C_LS ${ls.has(key)}, C_ACT ${act.has(key)}, DEEP ${deep}`);
          if (near(P) || before.s.pages.get(key) !== cs) { tally.churn++; continue; }
          const d0 = dwellOf(before, cs), d1 = dwellOf(after, cs);
          let want = false, dwell = 0;
          if (!hollow(after, P)) {
            const x = ratio(before, P).ratio;
            if (Math.abs(x - 1) < 1e-3 || Math.abs(x - DEEP_HOLD.leave) < 2e-3) { tally.borderline++; continue; }
            if (was) { want = x < DEEP_HOLD.leave; dwell = want ? d0 : 0; }
            else { dwell = x < 1 ? Math.min(d0 + 1, 255) : 0; want = dwell >= DEEP_HOLD.dwell; }
          }
          assert.equal(d1, dwell, `page ${P}: dwell ${d0} -> ${d1}, the rule's ${dwell}`);
          assert.equal(deep, want && children === 0, `page ${P}: DEEP ${was} -> ${deep}, the rule's ${want} (children ${children})`);
          tally.pages++; if (deep) tally.deep++;
        }
      };
      e.advance(2 * DEEP_HOLD.dwell); await e.assertHealthy();
      let prev = await state();
      const tally = { pages: 0, deep: 0, borderline: 0, churn: 0 };
      for (let step = 0; step < 8; step++) {
        e.advance(1);
        const cur = await state();
        checkStep(prev, cur, tally);
        prev = cur;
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
