// DEEP16 pressure (lane L6, M3c; pressure-deep16.wgsl.ts): a DEEP page's 16h cells are its pressure rows (the old bulk
// tier's BULK16 rows: B-B 16, the 4h-16h seam subface 1.6, the native side's measured tangential start slope as the
// seam head), carried through L0..L3 and smoothed at L4; the page's 4h faces take the prolonged 16h correction.
//
// CPU: the switch reaches the kernels (the stages' 16h velocity says deep16; without it every kernel's PD_ON is false).
// The Float64 reference of the MG structure is pressure-composite-model.test.ts's deep test.
//
// GPU (WEBGPU_NODE_MODULE), the 1x deep lake:
// - hydrostatic rest (flat, no drop): DEEP16 pages appear with the DEEP hold, the solve at rest is a fixed point from
//   the step after (PCG 0 iterations: each cell opens at its 64 tiles' mean X, exact for a hydrostatic column), and
//   every C face's velocity is held to 1e-6 m/s over the following steps, seams and DEEP16 pages included;
// - seam consistency (the swell, no drop: a tilted free surface over 4h-16h seams on both orientations): each DEEP16
//   cell's net flux over its 96 subfaces, and each native row beside a DEEP16 page, is divergence-free to the solve's
//   tolerance after every step, from the one face velocity both rows' projections read; no FAIL latch.
import assert from "node:assert/strict";
import test from "node:test";
import { BRICK_STRIDE, BrickLayout, F_CLASS, H, REC, brickKeyCoord } from "./brick-abi";
import { BrickEngine } from "./brick-engine";
import { BRICK_DEEP } from "./brick-region-heat.wgsl";
import { fluidStagesAt } from "./brick-fluid-stages";
import { compositeMGPCG } from "./brick-pressure-solver";
import { MG_HEADER, MG_TOLERANCE } from "./pressure-mgpcg";
import { BRICK_DEEP16 } from "./pressure-deep16.wgsl";
import { brickSceneSetup } from "./brick-scene";
import { snapshot } from "./brick-readback";
import { getMethod } from "../../core/method-registry";
import { resolveMethodValues } from "../../core/method-contract";
import { sceneDocument } from "../../core/scene-definition";
import { getSceneDefinition } from "../../core/scenes";
import { deepLakeId } from "../../core/deep-lake-scene";
import "../index";

const GPU = { skip: !process.env.WEBGPU_NODE_MODULE || !BRICK_DEEP16 };
const METHOD = "uniform-narrow-band-flip";

function lakeSetup(swell: boolean) {
  const method = getMethod(METHOD), definition = getSceneDefinition(deepLakeId(1)), scene = sceneDocument(definition);
  if (!swell) (scene.fluid.initialHeightField as { amplitude_m: number }).amplitude_m = 0;
  (scene.fluid as { initialLiquidVolumes?: unknown[] }).initialLiquidVolumes = [];
  const profile = definition.methodProfile, quality = profile?.methodId === METHOD ? profile.quality : "balanced";
  const values = resolveMethodValues(method, quality, { ...method.appDefaults, ...(profile?.methodId === METHOD ? profile.overrides : {}), engine: "brick" });
  const { setup, gaps } = brickSceneSetup(scene, values);
  assert.ok(setup, gaps.join("; "));
  return { s: setup, values: values as Record<string, unknown> };
}

test("deep16: the stages' 16h velocity switches the composite's 16h rows on, and nothing else does", () => {
  const L = new BrickLayout({ lattice: [128, 64, 128], f: 128, c: 64, b: 0, k: 0, particles: 1024 });
  const codes = (deep16?: boolean) => {
    const s = compositeMGPCG()(L, deep16 ? { deep16 } : {});
    return [...(s.before ?? []), ...s.setup, ...s.finish, ...s.slot(0)].map(p => p.kernel.code);
  };
  const on = codes(true), off = codes();
  assert.ok(on.some(c => c.includes("const PD_ON:bool=true;")), "a kernel with the 16h rows on");
  assert.equal(on.some(c => c.includes("const PD_ON:bool=true;")), BRICK_DEEP16);
  assert.ok(off.every(c => !c.includes("const PD_ON:bool=true;")), "no kernel on without the context");
  for (const name of ["rcDeepPage", "pcDeepProject", "pcDeepPage", "pdCarry", "pdTileZ", "pdCellSum"]) assert.ok(on.some(c => c.includes(`fn ${name}(`)), name);
  const stages = fluidStagesAt(true)({ layout: L, values: { volumeControlSeconds: 0 }, fluid: { viscosity_Pa_s: 0, density_kg_m3: 1000, surfaceTension_N_m: 0 } } as never);
  assert.equal(stages.deep16 === true, BRICK_DEEP);
  const viscous = fluidStagesAt(true)({ layout: L, values: { volumeControlSeconds: 0 }, fluid: { viscosity_Pa_s: 1e-3, density_kg_m3: 1000, surfaceTension_N_m: 0 } } as never);
  assert.equal(viscous.deep16, undefined);
});

async function lakeEngine(device: GPUDevice, swell: boolean) {
  const { s, values } = lakeSetup(swell);
  const e = await BrickEngine.create(device, {
    lattice: s.lattice, ...(s.box ? { box: s.box } : {}), ...(s.openTop ? { openTop: true } : {}), farPhi: s.farPhi, h_m: s.h_m, dt_s: s.dt_s, gravity_mps2: s.gravity_mps2,
    capacities: s.capacities, liquid: s.liquid, initial: s.initial, ...(s.bootBricks && s.bootPages ? { bootSet: { bricks: s.bootBricks, pages: s.bootPages } } : {}),
    solver: compositeMGPCG(), stages: fluidStagesAt(true), values, label: "deep16-lake", particles: { bandDepth: s.particleBandDepth },
    fluid: { density_kg_m3: s.density_kg_m3, viscosity_Pa_s: s.viscosity_Pa_s, surfaceTension_N_m: s.surfaceTension_N_m },
  });
  const L = e.layout, TB = L.box.map(n => n / 4);
  const state = async () => {
    await e.fence();
    const sn = await snapshot(e), hd = await e.read("set", 0, 256);
    const U = await Promise.all([0, 1, 2].map(async a => new Float32Array((await e.read("vel", L.base("vel", "C", `U${a}`), L.cap.c * BRICK_STRIDE)).buffer)));
    const DIAG = new Float32Array((await e.read("pres", L.base("pres", "C", "DIAG"), L.cap.c * BRICK_STRIDE)).buffer);
    const pageOf = new Map<string, number>();
    for (const [key, cs] of sn.pages) pageOf.set(brickKeyCoord(key).join(","), cs);
    const rec = (cs: number, w: number) => sn.dir[L.dir.crec + 32 * cs + w]!;
    const inBox = (T: number[]) => T.every((v, a) => v >= 0 && v < TB[a]!);
    const slotOf = (T: number[]) => inBox(T) ? pageOf.get(T.map(v => v >> 3).join(",")) : undefined;
    const deep16 = new Set<number>();
    for (const [key, cs] of sn.pages) {
      const P = brickKeyCoord(key);
      if ((rec(cs, REC.CLASS) & F_CLASS.DEEP) && rec(cs, REC.C_CHILDREN) === 0 && P.every((p, a) => 4 * (8 * p + 7) < L.box[a]!)) deep16.add(cs);
    }
    const loc = (T: number[]) => (T[0]! & 7) | ((T[1]! & 7) << 3) | ((T[2]! & 7) << 6);
    // T's lower face along a (0 on the box wall, NaN off the resident pages).
    const u = (T: number[], a: number) => { if (T[a] === 0 || T[a] === TB[a]) return 0; const cs = slotOf(T); return cs === undefined ? NaN : U[a]![BRICK_STRIDE * cs + loc(T)]!; };
    // An h-owned tile (the C slot's CMASK bit), whose C faces are no flux.
    const tileH = (T: number[]) => { const cs = slotOf(T); if (cs === undefined) return false; const t = loc(T); return ((sn.dir[L.dir.cmask + 16 * cs + (t >> 5)]! >>> (t & 31)) & 1) !== 0; };
    return { sn, hd, U, DIAG, slotOf, deep16, u, loc, tileH };
  };
  return { e, L, TB, h: s.h_m, dt: s.dt_s, state };
}

test("deep16 (GPU): the flat lake at rest is a fixed point of the 16h rows, its faces held to 1e-6 m/s", GPU, async () => {
  const { withUniformDevice } = await import("../../../tests/helpers/uniform-geometric");
  await withUniformDevice("deep16 rest", async device => {
    const { e, state } = await lakeEngine(device, false);
    try {
      let onset = -1, first: Awaited<ReturnType<typeof state>> | undefined;
      for (let k = 1; k <= 45; k++) {
        e.advance(1);
        const x = await state();
        assert.equal(x.hd[H.FAIL], 0, `step ${k}: FAIL 0x${(x.hd[H.FAIL]! >>> 0).toString(16)}`);
        if (onset < 0 && x.deep16.size > 0) onset = k;
        if (onset > 0 && k >= onset + 2) {
          assert.equal(x.hd[MG_HEADER.ITERATIONS], 0, `step ${k}: PCG ${x.hd[MG_HEADER.ITERATIONS]} iterations at rest (DEEP16 from step ${onset})`);
          if (!first) first = x;
        }
      }
      assert.ok(onset > 0 && first, "DEEP16 pages appear at rest");
      const last = await state();
      let worst = 0, faces = 0;
      for (const [key, cs] of last.sn.pages) {
        if (first.sn.pages.get(key) !== cs) continue;
        for (let a = 0; a < 3; a++) for (let i = 0; i < 512; i++) {
          const j = BRICK_STRIDE * cs + i;
          worst = Math.max(worst, Math.abs(last.U[a]![j]! - first.U[a]![j]!)); faces++;
        }
      }
      assert.ok(last.deep16.size > 0, "DEEP16 pages stay");
      assert.ok(worst <= 1e-6, `max |U change| ${worst.toExponential(2)} m/s over ${faces} C faces`);
    } finally { e.destroy(); }
  });
});

test("deep16 (GPU): under the swell each DEEP16 cell and each native row beside one is divergence-free to the tolerance", GPU, async () => {
  const { withUniformDevice } = await import("../../../tests/helpers/uniform-geometric");
  await withUniformDevice("deep16 swell", async device => {
    const { e, TB, h, state } = await lakeEngine(device, true);
    try {
      let checked = 0, cells = 0, rows = 0, worstCell = 0, worstRow = 0;
      for (let k = 1; k <= 60; k++) {
        e.advance(1);
        if (k % 5 !== 0) continue;
        const x = await state();
        assert.equal(x.hd[H.FAIL], 0, `step ${k}: FAIL 0x${(x.hd[H.FAIL]! >>> 0).toString(16)}`);
        if (x.deep16.size === 0) continue;
        checked++;
        for (const [key, cs] of x.sn.pages) {
          const P = brickKeyCoord(key), deep = x.deep16.has(cs);
          if (deep) for (let c = 0; c < 8; c++) {
            const C = [8 * P[0]! + 4 * (c & 1), 8 * P[1]! + 4 * ((c >> 1) & 1), 8 * P[2]! + 4 * (c >> 2)];
            let flux = 0;
            for (let a = 0; a < 3; a++) for (let q = 0; q < 16; q++) {
              const lo = [...C]; lo[(a + 1) % 3]! += q & 3; lo[(a + 2) % 3]! += q >> 2; const hi = [...lo]; hi[a]! += 4;
              flux += x.u(hi, a) - x.u(lo, a);
            }
            const div = Math.abs(flux) / 16 / (16 * h);
            assert.ok(Number.isFinite(div), `cell ${C}: a face off the resident pages`);
            worstCell = Math.max(worstCell, div); cells++;
          }
          else for (let i = 0; i < 512; i++) {
            const T = [8 * P[0]! + (i & 7), 8 * P[1]! + ((i >> 3) & 7), 8 * P[2]! + (i >> 6)];
            if (!T.every((v, a) => v < TB[a]!) || !(x.DIAG[BRICK_STRIDE * cs + i]! > 0)) continue;
            let near = false, seamH = false, div = 0;
            for (let a = 0; a < 3; a++) {
              for (const d of [-1, 1]) { const n = [...T]; n[a]! += d; const ns = x.slotOf(n); if (ns !== undefined && x.deep16.has(ns)) near = true; if (x.tileH(n)) seamH = true; }
              const n = [...T]; n[a]! += 1; div += x.u(n, a) - x.u(T, a);
            }
            if (!near || seamH) continue;
            worstRow = Math.max(worstRow, Math.abs(div) / (4 * h)); rows++;
          }
        }
      }
      assert.ok(checked > 0 && cells > 0 && rows > 0, `DEEP16 seams under the swell (${checked} states, ${cells} cells, ${rows} rows)`);
      assert.ok(worstCell <= MG_TOLERANCE, `DEEP16 cell max |div| ${worstCell.toExponential(2)} 1/s (tolerance ${MG_TOLERANCE})`);
      assert.ok(worstRow <= MG_TOLERANCE, `seam native row max |div| ${worstRow.toExponential(2)} 1/s (tolerance ${MG_TOLERANCE})`);
    } finally { e.destroy(); }
  });
});
