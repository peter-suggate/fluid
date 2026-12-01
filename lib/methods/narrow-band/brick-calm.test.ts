// Calm columns (lane H, H2; brick-calm.wgsl.ts): the record, the class and list, and the handoff between the 4h C
// tier's vertex level set and a calm column's heightfield (the Float64 oracle is calm-column-model.ts).
//
// CPU: the ABI (HF, C_HF, the calm records only on a layout with `calm`), setLists' HF branch only there, and the
// kernels' explicit refusal without it.
//
// GPU (WEBGPU_NODE_MODULE), the 1x deep lake with its swell at the boot (no drop), every page column with no F child
// in its slab pages y4 and y5 demoted as a two-page slab:
// - demote: each column's η the mean of its 4 vertex lines' crossings of the C φ (a Float64 recount, 1e-5 tiles), the
//   slab pages HF (and not DEEP) with their KIND and LINK, and no failure; nothing else moves;
// - save and restore with HF pages: the restored set and directory are the demoted words;
// - promote: the slab pages' and the page above's φ rewritten so the columns' crossing means are η within 0.05 h
//   (the round trip), the zero set within 0.25 h of the boot's, the records and HF bits cleared, U bit-equal, every
//   other C page's φ bit-equal;
// - explicit failures: a one-page slab whose top is liquid (0x48460002), an unknown request (0x48460004);
// - the step (H3): the demoted lake 120 steps, every slab page still HF, no failure, each column's η within 10% of the
//   swell's amplitude of the full engine's crossings (the same lake undemoted), the boundary page columns (a side
//   neighbour not calm) within 2 points of the interior ones, and the slab's φ crossings within 0.05 h of η (measured
//   2026-11-30: interior 5.1%, boundary 6.0%, 0.017 h; before the shared lines were read as one value, 5.4% / 7.9% and
//   0.052 h).
//
// GPU, the certificate (calm true, H4): the 1x lake, 150 steps: every slab based on y5 (over the DEEP y4), most page
// columns demoted, the wet tile vertices the full engine's; a live drop over corner page column (1, 1): it promotes at
// once, and to 100 steps after it no column more than 2 page columns from it (its reach and the ring) promotes; the
// splash's wet vertices within 0.05% of the full engine's at +100. The seep, 120 steps: the reservoir demotes, no failure,
// and no static voxel in the slab span of an HF column or its ring columns (none over or past the wall).
//
// GPU, the body rule: a static box in the 1x lake refuses the page columns its swept bounds reach (slab span or ring)
// and only those.
//
// GPU, the census cut (lane H2: certCoarse and certError over C_LIVE, the census's page passes over C_RUN): the 1x
// lake's 150 steps and a drop's 100, the cut engine and a reference over C_ALL (NB_BRICK_LIVE=0) stepped from one
// state each step: every page's DEEP and HF bits equal every step (each entry and leave on the same step), and the
// census's band decisions, static bits and regions' tier, deep flag and replay mode equal a step in five and every
// step of the splash.
//
// GPU, the region passes' lean reads (lane H3: regionHeat's hood a vertex once, the page slots looked up once a page,
// regionStill's plain dir): the 1x lake's 150 steps and a drop's 100, and the dam's 60, the lean engine and a reference
// with the walks as before (NB_BRICK_REGION_LEAN=0) stepped from one state each step: every page's COLD, DEEP and HF bits
// and its regions' heat, bits, holds, tier, deep flag, replay mode and hood words equal every step, including steps where
// a page held DEEP or HF across the step has a neighbour whose class changed.
//
// GPU, the presentation (H5): the slab draws through the parent's presentation (no surface of its own, so the water
// mesh contract holds as the parent's): over the HF columns the presented crossing within 10% of the swell's amplitude
// of the full engine's, the presented volume within 0.05% (measured 2026-11-30: 3.2%, 0.0001%).
import assert from "node:assert/strict";
import test from "node:test";
import { BRICK_STRIDE, BrickLayout, CALM_WORDS, F_CLASS, H, LIST, REC } from "./brick-abi";
import { BrickEngine } from "./brick-engine";
import { CALM, CALM_FAIL, CALM_KIND, CALM_REQ, brickCalmKernels, brickCalmVelocityKernels } from "./brick-calm.wgsl";
import { brickSetKernels } from "./brick-set.wgsl";
import { brickRegionHeatSchedule } from "./brick-region-heat.wgsl";
import { fluidStagesAt } from "./brick-fluid-stages";
import { compositeMGPCG } from "./brick-pressure-solver";
import { brickSceneSetup } from "./brick-scene";
import { snapshot } from "./brick-readback";
import { getMethod } from "../../core/method-registry";
import { resolveMethodValues } from "../../core/method-contract";
import { sceneDocument } from "../../core/scene-definition";
import { getSceneDefinition } from "../../core/scenes";
import { deepLakeId } from "../../core/deep-lake-scene";
import "../index";

const GPU = { skip: !process.env.WEBGPU_NODE_MODULE };
const METHOD = "uniform-narrow-band-flip";


test("calm columns: HF, C_HF and the calm records only on a layout with calm; setLists' HF branch there; the kernels refuse without", () => {
  assert.equal(F_CLASS.HF, 1 << 13);
  assert.equal(LIST.C_HF, 21);
  const opts = { lattice: [128, 128, 128] as [number, number, number], f: 600, c: 40, b: 0, k: 0, particles: 1 << 16 };
  const off = new BrickLayout(opts), on = new BrickLayout({ ...opts, calm: true });
  assert.equal(off.set.listCap[LIST.C_HF], 0);
  assert.equal(on.set.listCap[LIST.C_HF], 40);
  assert.equal(LIST.C_VEL, 22); assert.equal(off.set.listCap[LIST.C_VEL], 0); assert.equal(on.set.listCap[LIST.C_VEL], 40);
  assert.equal(on.set.words - off.set.words >= CALM_WORDS * 40, true);
  assert.equal(brickSetKernels(off).setLists.code.includes("nbAppend(NB_LIST_C_HF"), false);
  assert.ok(brickSetKernels(on).setLists.code.includes("nbAppend(NB_LIST_C_HF,i)"));
  assert.throws(() => brickCalmKernels(off), /calm columns/);
  const k = brickCalmKernels(on);
  for (const kk of Object.values(k)) assert.ok(kk.code.includes(`NB_CALM_WORDS:u32=${CALM_WORDS}u`) || kk.code.includes("NB_CALM_WORDS"), kk.label);
  assert.equal(CALM.DWELL < CALM_WORDS, true);
  // The slab's lean velocity: an HF page is on C_HF alone (off C_VEL: uAdvect, uTransfer, uExt4Seed), uExt4 leaves it to
  // hfExtend, and the three passes refuse a layout without calm.
  assert.ok(!brickSetKernels(on).setLists.code.includes("nbAppend(NB_LIST_C_HF,i);nbAppend(NB_LIST_C_VEL,i);"));
  assert.throws(() => brickCalmVelocityKernels(off), /calm columns/);
  assert.deepEqual(Object.values(brickCalmVelocityKernels(on)).map(kk => kk.label), ["hfAdvect", "hfTransfer", "hfExtend"]);
  assert.ok(brickCalmVelocityKernels(on).hfExtend.bindings.some(b => b.name === "fext4"));
  // H4: the certificate is the head's only on calm true (after regionStill: the census's tiers), never on "manual"
  const manual = new BrickLayout({ ...opts, calm: "manual" });
  assert.equal(manual.calm, true); assert.equal(manual.calmCert, false); assert.equal(on.calmCert, true); assert.equal(off.calmCert, false);
  const head = (L: BrickLayout) => brickRegionHeatSchedule(L).head.map(p => p.kernel.label);
  assert.deepEqual(head(on).slice(head(on).indexOf("regionStill")), ["regionStill", "hfCertTest", "hfCertRing", "hfPromote", "hfPromoteClear", "hfDemote"]);
  assert.equal(head(manual).some(l => l.startsWith("hf")), false);
  assert.equal(head(off).some(l => l.startsWith("hf")), false);
  // The default (BrickEngineOptions.calm unset): on where the stage factory is tiered, which the factory states.
  assert.equal(fluidStagesAt(true).tiered, true);
  assert.equal(fluidStagesAt(false).tiered, false);
});

test("calm columns (GPU): calm is on by default for a tiered stage set; calm false and NB_BRICK_CALM=0 leave it off", GPU, async () => {
  const { withUniformDevice } = await import("../../../tests/helpers/uniform-geometric");
  const definition = getSceneDefinition(deepLakeId(1)), scene = sceneDocument(definition);
  await withUniformDevice("calm default", async device => {
    const { create } = calmScene(scene, definition);
    const was = process.env.NB_BRICK_CALM;
    const layoutOf = async (calm: boolean | undefined, env: string | undefined) => {
      if (env === undefined) delete process.env.NB_BRICK_CALM; else process.env.NB_BRICK_CALM = env;
      try { const e = await create(device, calm, "calm-default"); try { return [e.layout.calm, e.layout.calmCert]; } finally { e.destroy(); } }
      finally { if (was === undefined) delete process.env.NB_BRICK_CALM; else process.env.NB_BRICK_CALM = was; }
    };
    assert.deepEqual(await layoutOf(undefined, undefined), [true, true]);
    assert.deepEqual(await layoutOf(false, undefined), [false, false]);
    assert.deepEqual(await layoutOf(undefined, "0"), [false, false]);
  });
});

test("calm columns (GPU): the lake's slabs demote (η the crossings' mean) and promote back within 0.05 h; save/restore; explicit failures", GPU, async () => {
  const { withUniformDevice } = await import("../../../tests/helpers/uniform-geometric");
  await withUniformDevice("calm columns", async device => {
    const method = getMethod(METHOD), definition = getSceneDefinition(deepLakeId(1)), scene = sceneDocument(definition);
    (scene.fluid as { initialLiquidVolumes?: unknown[] }).initialLiquidVolumes = [];
    const profile = definition.methodProfile, quality = profile?.methodId === METHOD ? profile.quality : "balanced";
    const values = resolveMethodValues(method, quality, { ...method.appDefaults, ...(profile?.methodId === METHOD ? profile.overrides : {}), engine: "brick" });
    const { setup: s, gaps } = brickSceneSetup(scene, values);
    assert.ok(s, gaps.join("; "));
    // "manual": the records and the kernels, no certificate (this test drives the requests)
    const create = (calm: false | "manual", label: string) => BrickEngine.create(device, {
      lattice: s.lattice, ...(s.box ? { box: s.box } : {}), ...(s.openTop ? { openTop: true } : {}), farPhi: s.farPhi, h_m: s.h_m, dt_s: s.dt_s, gravity_mps2: s.gravity_mps2,
      capacities: s.capacities, liquid: s.liquid, initial: s.initial, ...(s.bootBricks && s.bootPages ? { bootSet: { bricks: s.bootBricks, pages: s.bootPages } } : {}),
      solver: compositeMGPCG(), stages: fluidStagesAt(true), values: values as Record<string, unknown>, label, particles: { bandDepth: s.particleBandDepth },
      fluid: { density_kg_m3: s.density_kg_m3, viscosity_Pa_s: s.viscosity_Pa_s, surfaceTension_N_m: s.surfaceTension_N_m }, calm,
    });
    // The full engine's crossings over pages y4 and y5 after STEPS (x + 1024 z, tiles above y4's floor).
    const STEPS = 120, ref = new Map<number, number>();
    {
      const r = await create(false, "calm-lake-ref");
      try {
        r.advance(STEPS); await r.assertHealthy();
        const L = r.layout, sn = await snapshot(r), phi = new Float32Array((await r.read("phi", L.base("phi", "C", "PHI"), L.cap.c * BRICK_STRIDE)).buffer);
        const at = (x: number, y: number, z: number) => { const cs = sn.pages.get((x >> 3) | ((y >> 3) << 10) | ((z >> 3) << 20)); return cs === undefined ? 16 : phi[BRICK_STRIDE * cs + ((x & 7) | ((y & 7) << 3) | ((z & 7) << 6))]!; };
        const line = (x: number, z: number) => { let p0 = at(x, 32, z), y = -1; for (let j = 0; j < 16; j++) { const p1 = at(x, 33 + j, z); if ((p0 < 0) !== (p1 < 0)) y = j + p0 / (p0 - p1); p0 = p1; } return y; };
        const nx = s.lattice[0] / 4, nz = s.lattice[2] / 4;
        for (let z = 0; z < nz; z++) for (let x = 0; x < nx; x++) {
          const xs = [x, Math.min(x + 1, nx - 1)], zs = [z, Math.min(z + 1, nz - 1)];
          ref.set(x + 1024 * z, 0.25 * (line(xs[0]!, zs[0]!) + line(xs[1]!, zs[0]!) + line(xs[0]!, zs[1]!) + line(xs[1]!, zs[1]!)));
        }
      } finally { r.destroy(); }
    }
    const e = await create("manual", "calm-lake");
    try {
      await e.assertHealthy();
      const L = e.layout, K = brickCalmKernels(L), N = s.lattice, nt = [N[0] / 4, N[2] / 4];
      const allG1 = { indirect: 12 * LIST.C_ALL };
      const phiBase = L.base("phi", "C", "PHI"), stride = BRICK_STRIDE, cap = L.cap.c;
      const readPhi = async () => new Float32Array((await e.read("phi", phiBase, cap * stride)).buffer);
      const readU = async () => Promise.all([0, 1, 2].map(a => e.read("vel", L.base("vel", "C", `U${a}`), cap * stride)));
      const readCalm = async () => e.read("set", L.set.calm, CALM_WORDS * cap);
      const fail = async () => { const h = await e.read("set", 0, 2); return [h[H.FAIL]!, h[H.FAIL_INFO]!]; };
      const clearFail = () => e.write("set", 0, new Uint32Array([0, 0]));
      const snap0 = await snapshot(e);
      const keyOf = (x: number, y: number, z: number) => x | (y << 10) | (z << 20);
      const slot = (x: number, y: number, z: number) => snap0.pages.get(keyOf(x, y, z));
      const classOf = (dir: Uint32Array, cs: number) => dir[L.dir.crec + 32 * cs + REC.CLASS]!;
      const children = (cs: number) => snap0.dir[L.dir.crec + 32 * cs + REC.C_CHILDREN]!;
      // φ at tile vertex (x, y, z): far air where no page is resident
      const phiAt = (phi: Float32Array, x: number, y: number, z: number) => {
        const cs = slot(x >> 3, y >> 3, z >> 3);
        return cs === undefined ? 16 : phi[stride * cs + ((x & 7) | ((y & 7) << 3) | ((z & 7) << 6))]!;
      };
      const lineCross = (phi: Float32Array, x: number, z: number, y0: number, n: number) => {
        if (slot(x >> 3, y0 >> 3, z >> 3) === undefined) { /* the high wall's mirror */ }
        let p0 = phiAt(phi, x, y0, z), y = -1, signs = 0; const lo = p0;
        for (let j = 0; j < n; j++) { const p1 = phiAt(phi, x, y0 + j + 1, z); if ((p0 < 0) !== (p1 < 0)) { signs++; y = j + p0 / (p0 - p1); } p0 = p1; }
        return signs === 1 && lo < 0 && p0 >= 0 ? y : -1;
      };
      const columnCross = (phi: Float32Array, x: number, z: number, y0: number, n: number) => {
        let sum = 0;
        for (let c = 0; c < 4; c++) {
          let qx = x + (c & 1), qz = z + (c >> 1);
          if ((c & 1) && slot(qx >> 3, y0 >> 3, z >> 3) === undefined) qx = x;
          if ((c >> 1) && slot(qx >> 3, y0 >> 3, qz >> 3) === undefined) qz = z;
          const y = lineCross(phi, qx, qz, y0, n); if (y < 0) return -1;
          sum += y;
        }
        return sum / 4;
      };
      // The slab columns: base page y4, pages y4 and y5 (the swell's surface 6 tiles into y5) with no F child.
      const BY = 4, cols: [number, number, number, number][] = [];
      for (let pz = 0; pz < nt[1]! / 8; pz++) for (let px = 0; px < nt[0]! / 8; px++) {
        const b = slot(px, BY, pz), u = slot(px, BY + 1, pz);
        if (b === undefined || u === undefined || slot(px, BY + 2, pz) === undefined) continue;
        if (children(b) || children(u)) continue;
        cols.push([px, pz, b, u]);
      }
      assert.ok(cols.length >= 16, `${cols.length} calm-able page columns of ${(nt[0]! / 8) * (nt[1]! / 8)}`);
      const phi0 = await readPhi(), U0 = await readU();
      // demote
      for (const [, , b] of cols) e.write("set", L.set.calm + CALM_WORDS * b + CALM.REQ, new Uint32Array([CALM_REQ.DEMOTE2]));
      await e.run([{ kernel: K.hfDemote, dispatch: allG1 }]);
      assert.deepEqual(await fail(), [0, 0]);
      const rec = await readCalm(), snap1 = await snapshot(e);
      let demoteErr = 0;
      for (const [px, pz, b, u] of cols) {
        assert.equal(rec[CALM_WORDS * b + CALM.KIND], CALM_KIND.BASE2); assert.equal(rec[CALM_WORDS * b + CALM.LINK], u);
        assert.equal(rec[CALM_WORDS * u + CALM.KIND], CALM_KIND.UPPER); assert.equal(rec[CALM_WORDS * u + CALM.LINK], b);
        assert.equal(rec[CALM_WORDS * b + CALM.REQ], 0);
        for (const cs of [b, u]) { assert.ok(classOf(snap1.dir, cs) & F_CLASS.HF); assert.equal(classOf(snap1.dir, cs) & F_CLASS.DEEP, 0); }
        const eta = new Float32Array(rec.buffer, 4 * (CALM_WORDS * b), 64);
        for (let l = 0; l < 64; l++) {
          const ref = columnCross(phi0, 8 * px + (l & 7), 8 * pz + (l >> 3), 8 * BY, 16);
          assert.ok(ref > 0, `column ${px},${pz}:${l} not calm on the CPU`);
          demoteErr = Math.max(demoteErr, Math.abs(eta[l]! - ref));
        }
      }
      assert.ok(demoteErr <= 1e-5, `demote η off the crossings' mean by ${demoteErr} tiles`);
      // save and restore with HF pages
      const saved = await e.save();
      const setD = saved.buffers.get("set")!, dirD = saved.buffers.get("dir")!;
      // promote, over slab and upper pages wiped to far air (so the round trip is promote's own writing), all but their
      // low-face vertex lines (local x or z 0): a C neighbour column's high lines, shared, which its halo η reads (at a
      // real head hfPhi's φ of η, the one value either side reads)
      const touched = new Set<number>();
      for (const [px, pz, b, u] of cols) { touched.add(b); touched.add(u); touched.add(slot(px, BY + 2, pz)!); }
      for (const cs of touched) {
        const w = phi0.slice(stride * cs, stride * cs + 512);
        for (let l = 0; l < 512; l++) if ((l & 7) !== 0 && ((l >> 6) & 7) !== 0) w[l] = 16;
        e.write("phi", phiBase + stride * cs, w);
      }
      for (const [, , b] of cols) e.write("set", L.set.calm + CALM_WORDS * b + CALM.REQ, new Uint32Array([CALM_REQ.PROMOTE]));
      await e.run([{ kernel: K.hfPromote, dispatch: allG1 }, { kernel: K.hfPromoteClear, dispatch: allG1 }]);
      assert.deepEqual(await fail(), [0, 0]);
      const phi1 = await readPhi(), U1 = await readU(), rec1 = await readCalm(), snap2 = await snapshot(e);
      for (let a = 0; a < 3; a++) assert.deepEqual(U1[a], U0[a], `U${a} moved`);
      for (const cs of snap0.pages.values()) if (!touched.has(cs))
        for (let l = 0; l < 512; l++) assert.equal(Object.is(phi1[stride * cs + l], phi0[stride * cs + l]), true, `φ of untouched page ${cs} moved`);
      let trip = 0, zero = 0;
      for (const [px, pz, b, u] of cols) {
        for (const cs of [b, u]) { assert.equal(classOf(snap2.dir, cs) & F_CLASS.HF, 0); for (let k = 0; k < CALM_WORDS; k++) assert.equal(rec1[CALM_WORDS * cs + k], 0); }
        const eta = new Float32Array(rec.buffer, 4 * (CALM_WORDS * b), 64);
        for (let l = 0; l < 64; l++) {
          const x = 8 * px + (l & 7), z = 8 * pz + (l >> 3);
          trip = Math.max(trip, Math.abs(columnCross(phi1, x, z, 8 * BY, 16) - eta[l]!));
          zero = Math.max(zero, Math.abs(lineCross(phi1, x, z, 8 * BY, 16) - lineCross(phi0, x, z, 8 * BY, 16)));
        }
      }
      console.log(`calm columns: ${cols.length} page columns; demote ${demoteErr.toExponential(2)} tiles; round trip ${(4 * trip).toExponential(2)} h; zero set vs boot ${(4 * zero).toExponential(2)} h`);
      assert.ok(4 * trip <= 0.05, `round trip moved η by ${4 * trip} h`);
      assert.ok(4 * zero <= 0.25, `the promoted zero set is ${4 * zero} h off the boot's`);
      // restore the demoted state: its set and directory words
      await e.restore(saved);
      assert.deepEqual(await e.read("set"), setD); assert.deepEqual(await e.read("dir"), dirD);
      // explicit failures (from the restored HF state: one more demote request on a promoted copy is not needed)
      const [px0, pz0, b0] = cols[0]!;
      e.write("set", L.set.calm + CALM_WORDS * b0 + CALM.REQ, new Uint32Array([7]));
      await e.run([{ kernel: K.hfDemote, dispatch: allG1 }]);
      assert.deepEqual(await fail(), [1 << 8, CALM_FAIL.KIND]); clearFail();
      await e.restore(saved);
      // a one-page slab from y5 whose top (y6's floor) is air but whose base is the surface page: demote the y4 page as one page (its top liquid)
      const y4 = slot(px0, BY, pz0)!; void y4;
      e.write("set", L.set.calm + CALM_WORDS * b0 + CALM.KIND, new Uint32Array([0]));
      e.write("set", L.set.calm + CALM_WORDS * b0 + CALM.REQ, new Uint32Array([CALM_REQ.DEMOTE1]));
      await e.run([{ kernel: K.hfDemote, dispatch: allG1 }]);
      assert.deepEqual(await fail(), [1 << 8, CALM_FAIL.NOT_CALM]); clearFail();
      // H3: the demoted lake steps (the slab's η and φ, the C tier's velocity): no failure, the columns' η follows the
      // full engine's crossings at the same columns, and the slab's φ crossings are η's
      await e.restore(saved);
      e.advance(STEPS); await e.assertHealthy();
      const recN = await readCalm(), phiN = await readPhi(), snapN = await snapshot(e);
      let follow = 0, own = 0, dv = 0, v0 = 0;
      const calmPC = new Set(cols.map(([px, pz]) => `${px},${pz}`)), npx = nt[0]! / 8, npz = nt[1]! / 8;
      const sideCalm = (px: number, pz: number) => ([[1, 0], [-1, 0], [0, 1], [0, -1]] as const).every(([dx, dz]) => {
        const qx = px + dx, qz = pz + dz; return qx < 0 || qz < 0 || qx >= npx || qz >= npz || calmPC.has(`${qx},${qz}`);
      });
      const by = { interior: 0, boundary: 0 };
      for (const [px, pz, b, u] of cols) {
        for (const cs of [b, u]) assert.ok(classOf(snapN.dir, cs) & F_CLASS.HF, "a slab page left HF");
        const eta = new Float32Array(recN.buffer, 4 * (CALM_WORDS * b), 64), eta0 = new Float32Array(rec.buffer, 4 * (CALM_WORDS * b), 64);
        for (let l = 0; l < 64; l++) {
          const x = 8 * px + (l & 7), z = 8 * pz + (l >> 3);
          const err = Math.abs(eta[l]! - ref.get(x + 1024 * z)!);
          follow = Math.max(follow, err);
          if (sideCalm(px, pz)) by.interior = Math.max(by.interior, err); else by.boundary = Math.max(by.boundary, err);
          own = Math.max(own, Math.abs(columnCross(phiN, x, z, 8 * BY, 16) - eta[l]!));
          dv += eta[l]! - eta0[l]!; v0 += eta0[l]!;
        }
      }
      const a = 0.25; // the swell's amplitude in tiles
      console.log(`calm columns: ${STEPS} steps; η vs the full engine ${(100 * follow / a).toFixed(2)}% of a (interior ${(100 * by.interior / a).toFixed(2)}%, boundary ${(100 * by.boundary / a).toFixed(2)}%); φ crossings vs η ${(4 * own).toFixed(4)} h; slab volume change ${(dv / (64 * cols.length)).toExponential(2)} tiles a column`);
      assert.ok(follow / a <= 0.1, `calm η vs the full engine: ${(100 * follow / a).toFixed(2)}% of a`);
      assert.ok(by.interior > 0 && by.boundary > 0, "both interior and boundary page columns");
      assert.ok((by.boundary - by.interior) / a <= 0.02, `boundary columns ${(100 * (by.boundary - by.interior) / a).toFixed(2)} points past the interior`);
      // the slab's high-face vertex lines next to a C column are the C page's own φ (hfPhi writes the slab's lines), and
      // the promote's two Richardson passes leave a residual (the round trip above): 0.05 h
      assert.ok(4 * own <= 0.05, `the slab's φ crossings are ${4 * own} h off η`);
    } finally { e.destroy(); }
  });
});

// The certificate's scene (calm true: the head tests, promotes and demotes): the engine as brick-solver.ts builds it.
const calmScene = (scene: ReturnType<typeof sceneDocument>, profileOf?: ReturnType<typeof getSceneDefinition>) => {
  const method = getMethod(METHOD), profile = profileOf?.methodProfile, quality = profile?.methodId === METHOD ? profile.quality : "balanced";
  const values = resolveMethodValues(method, quality, { ...method.appDefaults, ...(profile?.methodId === METHOD ? profile.overrides : {}), engine: "brick" });
  const { setup: s, gaps } = brickSceneSetup(scene, values);
  assert.ok(s, gaps.join("; "));
  const create = (device: GPUDevice, calm: boolean | undefined, label: string) => BrickEngine.create(device, {
    lattice: s.lattice, ...(s.box ? { box: s.box } : {}), ...(s.openTop ? { openTop: true } : {}), ...(s.openSides ? { openSides: true } : {}), farPhi: s.farPhi, h_m: s.h_m, dt_s: s.dt_s, gravity_mps2: s.gravity_mps2,
    capacities: s.capacities, liquid: s.liquid, initial: s.initial, ...(s.initialVelocity ? { initialVelocity: s.initialVelocity } : {}), ...(s.sources ? { sources: s.sources } : {}), liveDrops: true,
    solver: compositeMGPCG(), stages: fluidStagesAt(true), values: values as Record<string, unknown>, label, particles: { bandDepth: s.particleBandDepth },
    fluid: { density_kg_m3: s.density_kg_m3, viscosity_Pa_s: s.viscosity_Pa_s, surfaceTension_N_m: s.surfaceTension_N_m },
    ...(s.staticMask ? { staticMask: s.staticMask } : {}), ...(s.staticsDeferred ? { staticsDeferred: true } : {}), ...(s.terrain ? { terrain: s.terrain } : {}), ...(s.boundary ? { boundary: s.boundary } : {}),
    ...(s.bootBricks && s.bootPages ? { bootSet: { bricks: s.bootBricks, pages: s.bootPages } } : {}), ...(calm === undefined ? {} : { calm }),
  });
  return { s, create };
};
// The HF base page columns (x + 1024 z) and the base row, and the fail word.
const hfColumns = async (e: BrickEngine) => {
  const L = e.layout, sn = await snapshot(e), cols = new Map<number, number>();
  const rec = L.calm ? await e.read("set", L.set.calm, CALM_WORDS * L.cap.c) : new Uint32Array(0);
  if (L.calm) for (const [k, cs] of sn.pages) {
    const kind = rec[CALM_WORDS * cs + CALM.KIND]!;
    if ((sn.dir[L.dir.crec + 32 * cs + REC.CLASS]! & F_CLASS.HF) && (kind === CALM_KIND.BASE1 || kind === CALM_KIND.BASE2))
      cols.set((k & 1023) + 1024 * (k >> 20), (k >> 10) & 1023);
  }
  const h = await e.read("set", 0, 2), phi = new Float32Array((await e.read("phi", L.base("phi", "C", "PHI"), L.cap.c * BRICK_STRIDE)).buffer);
  let wet = 0; for (const cs of sn.pages.values()) for (let l = 0; l < 512; l++) if (phi[BRICK_STRIDE * cs + l]! < 0) wet++;
  return { cols, wet, fail: [h[H.FAIL]!, h[H.FAIL_INFO]!] };
};

test("calm columns (GPU): the certificate demotes the 1x lake's slabs (y5 over DEEP y4) and a drop promotes only its reach and ring", GPU, async () => {
  const { withUniformDevice } = await import("../../../tests/helpers/uniform-geometric");
  const { brickLiveDrop } = await import("./brick-source");
  const { DEEP_LAKE_DROP_RADIUS_M } = await import("../../core/deep-lake-scene");
  await withUniformDevice("calm certificate", async device => {
    const definition = getSceneDefinition(deepLakeId(1)), scene = sceneDocument(definition);
    const boot = (scene.fluid as { initialLiquidVolumes: { center_m: { y: number } }[] }).initialLiquidVolumes[0]!;
    (scene.fluid as { initialLiquidVolumes?: unknown[] }).initialLiquidVolumes = [];
    const { s, create } = calmScene(scene, definition);
    const ref = await create(device, false, "calm-cert-ref"), e = await create(device, true, "calm-cert");
    try {
      const STEPS = 150, DX = 1, DZ = 1;
      ref.advance(STEPS); e.advance(STEPS);
      const before = await hfColumns(e);
      assert.deepEqual(before.fail, [0, 0]);
      const npx = s.lattice[0] / 32, npz = s.lattice[2] / 32;
      // the lake's interior: every base on y5 (the expensive y4 placement refused), most page columns demoted
      for (const y of before.cols.values()) assert.equal(y, 5, "a slab based off y5");
      // (measured 2026-11-30: all 64 of the box's interior columns at step 120)
      assert.ok(before.cols.size >= 48, `${before.cols.size} of ${npx * npz} page columns demoted`);
      const refBefore = await hfColumns(ref);
      assert.ok(Math.abs(before.wet - refBefore.wet) <= 5e-4 * refBefore.wet, `the demoted lake's wet tile vertices: ${before.wet}, full ${refBefore.wet}`);
      // a drop over page column (DX, DZ)'s middle, the boot drop's height, in both
      const page_m = 32 * s.h_m, c = { x: s.origin_m[0] + (DX + 0.5) * page_m, y: boot.center_m.y, z: s.origin_m[2] + (DZ + 0.5) * page_m };
      for (const x of [ref, e]) x.queueDrop(brickLiveDrop({ centre_m: c, radius_m: DEEP_LAKE_DROP_RADIUS_M }, x.nextDropTime(), { lattice: s.lattice, ...(s.box ? { box: s.box } : {}), h_m: s.h_m, origin_m: s.origin_m }));
      // per step for 10 steps (a ripple's 0.6 m, under a page column): the promoted columns lie within the drop's
      // reach (its own column and the 8 the ball overlaps) plus the ring; every column 3 or more from it stays HF
      const far = [...before.cols.keys()].filter(k => Math.max(Math.abs((k % 1024) - DX), Math.abs((k >> 10) - DZ)) >= 3);
      assert.ok(far.length >= 16, `${far.length} distant page columns`);
      let promotedMost = 0;
      for (let k = 0; k < 10; k++) {
        ref.advance(1); e.advance(1);
        const o = await hfColumns(e);
        assert.deepEqual(o.fail, [0, 0]);
        if (k === 0) assert.ok(!o.cols.has(DX + 1024 * DZ), "the drop's own column not promoted at once");
        let promoted = 0;
        for (const key of before.cols.keys()) if (!o.cols.has(key)) {
          promoted++;
          const d = Math.max(Math.abs((key % 1024) - DX), Math.abs((key >> 10) - DZ));
          assert.ok(d <= 2, `drop +${k + 1}: page column ${key % 1024},${key >> 10} promoted, ${d} from the drop`);
        }
        promotedMost = Math.max(promotedMost, promoted);
        for (const key of far) assert.ok(o.cols.has(key), `drop +${k + 1}: distant page column ${key % 1024},${key >> 10} promoted`);
      }
      assert.ok(promotedMost > 0, "the drop promoted nothing");
      // to 100 steps after the drop (the splash settled; a ripple's 6 m, four page columns) the promoted columns stay
      // within the drop's 2 (measured 2026-11-30: the 16 of the corner's 5 x 5 from +30 on)
      let wa = 0, wb = 0;
      for (const [at, n] of [[30, 20], [60, 30], [100, 40]] as const) {
        ref.advance(n); e.advance(n);
        const o = await hfColumns(e);
        assert.deepEqual(o.fail, [0, 0]);
        for (const key of before.cols.keys()) if (!o.cols.has(key))
          assert.ok(Math.max(Math.abs((key % 1024) - DX), Math.abs((key >> 10) - DZ)) <= 2, `drop +${at}: page column ${key % 1024},${key >> 10} promoted`);
        wa = (await hfColumns(ref)).wet; wb = o.wet;
      }
      // the splash's volume at +100: the calm engine's wet tile vertices within 0.05% of the full engine's (measured
      // 2026-11-30: +34 of 196 517; the crown's count differs between the two runs by +260, -50, +78 at +10, +30, +60,
      // the full engine's own count moving 217 over the same steps)
      assert.ok(Math.abs(wb - wa) <= 5e-4 * wa, `wet tile vertices: calm ${wb}, full ${wa}`);
      console.log(`calm certificate: ${before.cols.size} of ${npx * npz} page columns demoted at step ${STEPS}; the drop promoted at most ${promotedMost} (${far.length} distant stay HF); wet ${wb} vs ${wa}`);
      await ref.assertHealthy(); await e.assertHealthy();
    } finally { ref.destroy(); e.destroy(); }
  });
});

test("calm columns (GPU): the seep's reservoir demotes, and no slab lies within a page column of the wall (throat, right chamber never HF)", GPU, async () => {
  const { withUniformDevice } = await import("../../../tests/helpers/uniform-geometric");
  const { createReservoirSeepScene } = await import("../../core/reservoir-seep-scene");
  const { solidOccupancyMaskVoxel } = await import("../../core/solid-occupancy-mask");
  await withUniformDevice("calm seep", async device => {
    const { s, create } = calmScene(createReservoirSeepScene());
    assert.ok(s.staticMask, "the seep's wall is a static mask");
    const box = s.box ?? s.lattice, words = s.staticMask.words;
    // the wall's low face (the fill spans the scene's every y and z but the throat's; the lattice pads above it)
    let wall = 0; while (wall < box[0] && !solidOccupancyMaskVoxel(words, wall, 0, 0)) wall++;
    assert.ok(wall < box[0], "no wall");
    const e = await create(device, true, "calm-seep");
    try {
      const ever = new Map<number, number>();
      for (let k = 0; k < 120; k += 10) {
        e.advance(10);
        const o = await hfColumns(e);
        assert.deepEqual(o.fail, [0, 0], `step ${k + 10}`);
        for (const [key, y] of o.cols) ever.set(key, y);
      }
      // no mask voxel in the slab span (base and upper page) of an HF column or its ring columns, and no HF column
      // over or past the wall
      for (const [key, y] of ever) {
        const px = key % 1024, pz = key >> 10;
        assert.ok(32 * (px + 2) <= wall, `HF page column ${px},${pz} within a page column of the wall (x ${wall})`);
        for (let z = Math.max(0, 32 * (pz - 1)); z < Math.min(box[2], 32 * (pz + 2)); z++)
          for (let yy = 32 * y; yy < Math.min(box[1], 32 * (y + 2)); yy++)
            for (let x = Math.max(0, 32 * (px - 1)); x < Math.min(box[0], 32 * (px + 2)); x++)
              assert.ok(!solidOccupancyMaskVoxel(words, x, yy, z), `HF page column ${px},${pz}: a static voxel ${x},${yy},${z} in its slab span`);
      }
      assert.ok(ever.size > 0, "the reservoir never demoted");
      console.log(`calm seep: ${ever.size} page columns ever HF, wall at x ${wall}`);
      await e.assertHealthy();
    } finally { e.destroy(); }
  });
});

test("calm columns (GPU): a body refuses the columns whose slab span or ring its swept bounds reach, and only those", GPU, async () => {
  const { withUniformDevice } = await import("../../../tests/helpers/uniform-geometric");
  await withUniformDevice("calm body", async device => {
    const definition = getSceneDefinition(deepLakeId(1)), scene = sceneDocument(definition);
    (scene.fluid as { initialLiquidVolumes?: unknown[] }).initialLiquidVolumes = [];
    // a static box over page column (BX, BZ)'s middle, 0.3 m over the still surface (y5 + 6 tiles): in the air over
    // the slab span, no F child under it
    const page_m = 1.6, BX = 5, BZ = 5, at = (p: number) => -6.4 + (p + 0.5) * page_m;
    (scene as { rigidBodies: unknown[] }).rigidBodies = [{
      id: "calm-body", name: "Hovering box", shape: "box", motion: "static", dimensions_m: { x: 0.4, y: 0.4, z: 0.4 }, density_kg_m3: 500,
      position_m: { x: at(BX), y: 9.2 + 0.5, z: at(BZ) }, orientation: { w: 1, x: 0, y: 0, z: 0 },
      linearVelocity_m_s: { x: 0, y: 0, z: 0 }, angularVelocity_rad_s: { x: 0, y: 0, z: 0 }, restitution: 0, friction: 0.5,
    }];
    // a scene with solids or bodies boots without the shape test's freed bricks (bootTieredSet): 4587 F bricks, so
    // the lake's authored F pool (3136) is raised for the test
    const fluid = scene.fluid as { brickPools?: { f: number } };
    assert.ok(fluid.brickPools, "the lake authors its pools");
    fluid.brickPools = { ...fluid.brickPools, f: 6144 };
    const method = getMethod(METHOD), profile = definition.methodProfile, quality = profile?.methodId === METHOD ? profile.quality : "balanced";
    const values = resolveMethodValues(method, quality, { ...method.appDefaults, ...(profile?.methodId === METHOD ? profile.overrides : {}), engine: "brick" });
    const was = process.env.NB_BRICK_CALM; process.env.NB_BRICK_CALM = "1";
    let solver: { brickEngine: BrickEngine; advanceTo(t: number, e: unknown[]): boolean; waitForSimulationReady?(): Promise<void>; destroy(): void };
    try { solver = await method.createSolverAsync!(device, scene, quality, values, undefined, () => {}) as never; }
    finally { if (was === undefined) delete process.env.NB_BRICK_CALM; else process.env.NB_BRICK_CALM = was; }
    try {
      await solver.waitForSimulationReady?.();
      const e = solver.brickEngine;
      assert.ok(e.layout.calmCert, "calm true through NB_BRICK_CALM");
      const ever = new Set<number>();
      let last = new Map<number, number>();
      // the body held where authored (as the probes drive bodies without a rigid solver): an empty roster is no body
      const { mooredMotorBodies } = await import("../../../tools/moored-motor-bodies");
      const pose = mooredMotorBodies(scene as never, 1 / 60);
      for (let k = 1; k <= 160; k++) {
        while (!solver.advanceTo(k / 60 + 1e-12, pose(k / 60))) await new Promise<void>(r => setImmediate(r));
        if (k % 10 === 0) { const o = await hfColumns(e); assert.deepEqual(o.fail, [0, 0], `step ${k}`); for (const key of o.cols.keys()) ever.add(key); last = o.cols; }
      }
      const d = (key: number) => Math.max(Math.abs((key % 1024) - BX), Math.abs((key >> 10) - BZ));
      // Refused: the columns whose own 3 x 3 box the body's swept sphere and reach meet (Chebyshev 1 of its column),
      // and through the ring (every in-box neighbour must pass) the next one out: none within 2 ever goes HF. Every
      // column 3 or more from it (39 of the lake's 64) demotes as the lake without the body (all 64 by step 150).
      for (const key of ever) assert.ok(d(key) >= 3, `page column ${key % 1024},${key >> 10} went HF ${d(key)} from the body`);
      const far = [...last.keys()].filter(key => d(key) >= 3).length;
      assert.equal(far, 39, `${far} of the 39 page columns 3 or more from the body HF at step 160`);
      console.log(`calm body: ${last.size} page columns HF at step 160, all 39 of those 3 or more from the body and none nearer (${ever.size} ever)`);
    } finally { solver.destroy(); }
  });
});

test("calm columns (GPU): the census cut (certCoarse and certError over C_LIVE, the census's page passes over C_RUN) leaves every DEEP and HF page's entry and leave, and the census's decisions, on the step they take over C_ALL (step for step from one state)", GPU, async () => {
  const { withUniformDevice } = await import("../../../tests/helpers/uniform-geometric");
  const { brickLiveDrop } = await import("./brick-source");
  const { DEEP_LAKE_DROP_RADIUS_M } = await import("../../core/deep-lake-scene");
  const { CENSUS, RG } = await import("./brick-census.wgsl");
  await withUniformDevice("calm cut", async device => {
    const definition = getSceneDefinition(deepLakeId(1)), scene = sceneDocument(definition);
    const boot = (scene.fluid as { initialLiquidVolumes: { center_m: { y: number } }[] }).initialLiquidVolumes[0]!;
    (scene.fluid as { initialLiquidVolumes?: unknown[] }).initialLiquidVolumes = [];
    const { s, create } = calmScene(scene, definition);
    // the reference: the certificate over C_ALL (NB_BRICK_LIVE=0, read when the schedule is built)
    const was = process.env.NB_BRICK_LIVE;
    process.env.NB_BRICK_LIVE = "0";
    let ref: BrickEngine;
    try { ref = await create(device, true, "calm-cut-ref"); } finally { if (was === undefined) delete process.env.NB_BRICK_LIVE; else process.env.NB_BRICK_LIVE = was; }
    const e = await create(device, true, "calm-cut");
    try {
      assert.ok(e.layout.calmCert && ref.layout.calmCert);
      const hold = F_CLASS.DEEP | F_CLASS.HF;
      const classes = async (x: BrickEngine) => { const sn = await snapshot(x), m = new Map<number, number>(); for (const [k, cs] of sn.pages) m.set(k, sn.dir[x.layout.dir.crec + 32 * cs + REC.CLASS]! & hold); return m; };
      let last = new Map<number, number>();
      const tally = { deepIn: 0, deepOut: 0, hfIn: 0, hfOut: 0 };
      // step for step from one state: the two engines' runs part after a splash (the scatter's float atomics), so the
      // reference restarts each step from the cut engine's state and both take the same step
      const step = async (k: number, drop?: () => void) => {
        await ref.restore(await e.save());
        drop?.();
        ref.advance(1); e.advance(1);
        const a = await classes(ref), b = await classes(e);
        assert.equal(b.size, a.size, `step ${k}: resident pages`);
        for (const [key, c] of a) {
          assert.equal(b.get(key), c, `step ${k}: page ${key & 1023},${(key >> 10) & 1023},${key >> 20} class ${b.get(key)} over C_LIVE, ${c} over C_ALL`);
          const p = last.get(key) ?? 0;
          if ((c & F_CLASS.DEEP) && !(p & F_CLASS.DEEP)) tally.deepIn++; if (!(c & F_CLASS.DEEP) && (p & F_CLASS.DEEP)) tally.deepOut++;
          if ((c & F_CLASS.HF) && !(p & F_CLASS.HF)) tally.hfIn++; if (!(c & F_CLASS.HF) && (p & F_CLASS.HF)) tally.hfOut++;
        }
        last = a;
        // the census's head products (from the one state, deterministic): every resident page's band decisions and
        // static bits (DEC, STAT) and its regions' tier, deep flag and replay mode; a step in five, and each step of the
        // splash (the leaves)
        if (k % 5 === 0 || (k > 150 && k <= 170)) {
          const ca = await ref.read("census"), cb = await e.read("census"), sa = await snapshot(ref);
          for (const [key, cs] of sa.pages) {
            const o = CENSUS.STRIDE * cs, at = `step ${k}: page ${key & 1023},${(key >> 10) & 1023},${key >> 20}`;
            for (let w = 0; w < 32; w++) assert.equal(cb[o + CENSUS.DEC + w], ca[o + CENSUS.DEC + w], `${at} DEC/STAT word ${w}`);
            for (let r = 0; r < 8; r++) for (const f of [RG.TIER, RG.DEEP, RG.MODE] as const)
              assert.equal(cb[o + CENSUS.REG + 32 * r + f], ca[o + CENSUS.REG + 32 * r + f], `${at} region ${r} word ${f}`);
          }
          compared++;
        }
      };
      let compared = 0;
      for (let k = 1; k <= 150; k++) await step(k);
      // a drop over page column (1, 1)'s middle (the certificate test's): its columns promote, the DEEP pages under
      // the splash leave
      const page_m = 32 * s.h_m, c = { x: s.origin_m[0] + 1.5 * page_m, y: boot.center_m.y, z: s.origin_m[2] + 1.5 * page_m };
      const atDrop = { ...tally };
      await step(151, () => { for (const x of [ref, e]) x.queueDrop(brickLiveDrop({ centre_m: c, radius_m: DEEP_LAKE_DROP_RADIUS_M }, x.nextDropTime(), { lattice: s.lattice, ...(s.box ? { box: s.box } : {}), h_m: s.h_m, origin_m: s.origin_m })); });
      for (let k = 152; k <= 250; k++) await step(k);
      const ha = await hfColumns(ref), hb = await hfColumns(e);
      assert.deepEqual(hb.fail, [0, 0]); assert.deepEqual(ha.fail, [0, 0]);
      console.log(`calm cut: 250 steps, every page's DEEP and HF the same each step, the census's decisions at ${compared} (entries ${tally.deepIn} DEEP, ${tally.hfIn} HF; leaves after the drop ${tally.deepOut - atDrop.deepOut} DEEP, ${tally.hfOut - atDrop.hfOut} HF); wet ${hb.wet} vs ${ha.wet}`);
      assert.ok(tally.deepIn > 0 && tally.hfIn > 0, "pages entered DEEP and HF");
      assert.ok(tally.hfOut - atDrop.hfOut > 0, "the drop made HF pages leave");
      await ref.assertHealthy(); await e.assertHealthy();
    } finally { ref.destroy(); e.destroy(); }
  });
});

test("calm columns (GPU): the region passes' lean reads (NB_BRICK_REGION_LEAN) leave every page's class and its regions' head words as the walks do, step for step from one state, on the lake through a drop and on the dam", GPU, async () => {
  const { withUniformDevice } = await import("../../../tests/helpers/uniform-geometric");
  const { brickLiveDrop } = await import("./brick-source");
  const { DEEP_LAKE_DROP_RADIUS_M } = await import("../../core/deep-lake-scene");
  const { CENSUS, RG } = await import("./brick-census.wgsl");
  const { brickRegionLean } = await import("./brick-region-heat.wgsl");
  assert.equal(brickRegionLean(), true, "the lean reads are the default");
  const CLASS = F_CLASS.COLD | F_CLASS.DEEP | F_CLASS.HF, HOLD = F_CLASS.DEEP | F_CLASS.HF;
  // The words the head's region passes write (regionHeat, regionSpread, regionStill, regionDeep), from the step's
  // starting state alone.
  const WORDS = [RG.HEAT, RG.DISP, RG.BITS, RG.HOLDS, RG.STILL, RG.TIER, RG.DEEP, RG.MODE, RG.HOOD] as const;
  const pair = async (device: GPUDevice, name: string, scene: ReturnType<typeof sceneDocument>, definition?: ReturnType<typeof getSceneDefinition>) => {
    const made = calmScene(scene, definition);
    const was = process.env.NB_BRICK_REGION_LEAN;
    process.env.NB_BRICK_REGION_LEAN = "0";
    let ref: BrickEngine;
    try { ref = await made.create(device, undefined, `${name}-walk`); } finally { if (was === undefined) delete process.env.NB_BRICK_REGION_LEAN; else process.env.NB_BRICK_REGION_LEAN = was; }
    return { s: made.s, ref, e: await made.create(device, undefined, `${name}-lean`) };
  };
  const run = async (name: string, ref: BrickEngine, e: BrickEngine, steps: number, drop?: { at: number; queue: (x: BrickEngine) => void }) => {
    const tally = { holdIn: 0, holdOut: 0, heldNeighbourFlip: 0, regions: 0, claimed: 0 };
    const classes = async (x: BrickEngine) => { const sn = await snapshot(x), m = new Map<number, number>(); for (const [k, cs] of sn.pages) m.set(k, sn.dir[x.layout.dir.crec + 32 * cs + REC.CLASS]! & CLASS); return { m, pages: sn.pages }; };
    let last = new Map<number, number>();
    for (let k = 1; k <= steps; k++) {
      await ref.restore(await e.save());
      if (drop?.at === k) { drop.queue(ref); drop.queue(e); }
      ref.advance(1); e.advance(1);
      const a = await classes(ref), b = await classes(e);
      assert.equal(b.m.size, a.m.size, `${name} step ${k}: resident pages`);
      for (const [key, c] of a.m) {
        assert.equal(b.m.get(key), c, `${name} step ${k}: page ${key & 1023},${(key >> 10) & 1023},${key >> 20} class ${b.m.get(key)} lean, ${c} walked`);
        const p = last.get(key) ?? 0;
        if ((c & HOLD) && !(p & HOLD)) tally.holdIn++;
        if (!(c & HOLD) && (p & HOLD)) tally.holdOut++;
        // a page held across the step with a neighbour whose class changed this step
        if ((c & HOLD) && (p & HOLD)) {
          const x = key & 1023, y = (key >> 10) & 1023, z = key >> 20;
          let flip = false;
          for (let n = 0; n < 27 && !flip; n++) {
            if (n === 13) continue;
            const q = (x + (n % 3) - 1) + ((y + Math.floor(n / 3) % 3 - 1) << 10) + ((z + Math.floor(n / 9) - 1) << 20);
            if (a.m.has(q) && last.has(q) && a.m.get(q) !== last.get(q)) flip = true;
          }
          if (flip) tally.heldNeighbourFlip++;
        }
      }
      last = a.m;
      const ca = await ref.read("census"), cb = await e.read("census");
      // The step's claims (certCoarse on C_ENTER, after the transfer) are not the head's: which pages enter follows the
      // particles, whose scatter's float atomics part two runs of one state (the walks against themselves part on the
      // dam's claims too). A region a claim reached (RG_PENDING 2 in either engine: tier, pending and an entering
      // page's reset) and its neighbours (certError's deep pass reads the claimed tiers) are left out.
      const rkey = (R: number[]) => R[0]! + 4096 * (R[1]! + 4096 * R[2]!);
      const claimed = new Set<number>();
      for (const [key, cs] of a.pages) for (let r = 0; r < 8; r++) {
        const o = CENSUS.STRIDE * cs + CENSUS.REG + RG.WORDS * r;
        if (ca[o + RG.PENDING] === 2 || cb[o + RG.PENDING] === 2) claimed.add(rkey([2 * (key & 1023) + (r & 1), 2 * ((key >> 10) & 1023) + ((r >> 1) & 1), 2 * (key >> 20) + (r >> 2)]));
      }
      for (const [key, cs] of a.pages) for (let r = 0; r < 8; r++) {
        const R = [2 * (key & 1023) + (r & 1), 2 * ((key >> 10) & 1023) + ((r >> 1) & 1), 2 * (key >> 20) + (r >> 2)];
        let near = false;
        for (let n = 0; n < 27 && !near; n++) near = claimed.has(rkey([R[0]! + (n % 3) - 1, R[1]! + (Math.floor(n / 3) % 3) - 1, R[2]! + Math.floor(n / 9) - 1]));
        if (near) { tally.claimed++; continue; }
        const o = CENSUS.STRIDE * cs + CENSUS.REG + RG.WORDS * r;
        for (const f of WORDS) assert.equal(cb[o + f], ca[o + f], `${name} step ${k}: page ${key & 1023},${(key >> 10) & 1023},${key >> 20} region ${r} word ${f}`);
        tally.regions++;
      }
    }
    await ref.assertHealthy(); await e.assertHealthy();
    return tally;
  };
  await withUniformDevice("region lean lake", async device => {
    const definition = getSceneDefinition(deepLakeId(1)), scene = sceneDocument(definition);
    const boot = (scene.fluid as { initialLiquidVolumes: { center_m: { y: number } }[] }).initialLiquidVolumes[0]!;
    (scene.fluid as { initialLiquidVolumes?: unknown[] }).initialLiquidVolumes = [];
    const { s, ref, e } = await pair(device, "lake", scene, definition);
    try {
      assert.ok(e.layout.calmCert && ref.layout.calmCert);
      // the certificate test's drop over page column (1, 1)'s middle at step 151
      const page_m = 32 * s.h_m, c = { x: s.origin_m[0] + 1.5 * page_m, y: boot.center_m.y, z: s.origin_m[2] + 1.5 * page_m };
      const queue = (x: BrickEngine) => x.queueDrop(brickLiveDrop({ centre_m: c, radius_m: DEEP_LAKE_DROP_RADIUS_M }, x.nextDropTime(), { lattice: s.lattice, ...(s.box ? { box: s.box } : {}), h_m: s.h_m, origin_m: s.origin_m }));
      const t = await run("lake", ref, e, 250, { at: 151, queue });
      console.log(`region lean, lake: 250 steps equal (${t.regions} region compares, ${t.claimed} at a claim); DEEP/HF entries ${t.holdIn}, leaves ${t.holdOut}; held pages with a neighbour's class changing ${t.heldNeighbourFlip}`);
      assert.ok(t.holdIn > 0 && t.holdOut > 0, "pages entered and left DEEP or HF");
      assert.ok(t.heldNeighbourFlip > 0, "a held page saw a neighbour's class change");
    } finally { ref.destroy(); e.destroy(); }
  });
  await withUniformDevice("region lean dam", async device => {
    const definition = getSceneDefinition("high-resolution-dam-break"), scene = sceneDocument(definition);
    const { ref, e } = await pair(device, "dam", scene, definition);
    try {
      const t = await run("dam", ref, e, 60);
      assert.ok(t.regions > 10 * t.claimed, "the claims leave most regions compared");
      console.log(`region lean, dam: 60 steps equal (${t.regions} region compares, ${t.claimed} at a claim); DEEP/HF entries ${t.holdIn}, leaves ${t.holdOut}`);
    } finally { ref.destroy(); e.destroy(); }
  });
});

// The presentation (H5): the slab draws through the parent's presentation (hfPhi writes η into the C φ every reader
// takes), so calm columns add no surface of their own and keep the water mesh contract (open at the floor and opaque
// solids, caps on the glass walls alone) by construction; this pins that the drawn surface is η's: over every HF column
// the presented vertex φ's crossing is the full engine's within 10% of the swell's amplitude, and the presented volume
// the full engine's within 0.05%.
test("calm columns (GPU): the presentation draws the slab's η: over the HF columns the presented surface is the full engine's", GPU, async () => {
  const { withUniformDevice } = await import("../../../tests/helpers/uniform-geometric");
  const { BrickPresentation } = await import("./brick-present");
  const { fluidLatticeFarPhi } = await import("../../core/initial-liquid-lattice");
  await withUniformDevice("calm present", async device => {
    const definition = getSceneDefinition(deepLakeId(1)), scene = sceneDocument(definition);
    (scene.fluid as { initialLiquidVolumes?: unknown[] }).initialLiquidVolumes = [];
    const { s, create } = calmScene(scene, definition);
    const ref = await create(device, false, "calm-present-ref"), e = await create(device, true, "calm-present");
    const far = fluidLatticeFarPhi(scene), cells = s.presentCells ?? s.lattice;
    const pa = await BrickPresentation.create(ref, far, cells), pb = await BrickPresentation.create(e, far, cells);
    try {
      ref.advance(150); e.advance(150);
      const { cols } = await hfColumns(e);
      assert.ok(cols.size >= 48, `${cols.size} HF page columns`);
      const enc = device.createCommandEncoder(); pa.encode(enc); pb.encode(enc); device.queue.submit([enc.finish()]);
      // the vertex φ (metres) along y at one lattice vertex column: its zero crossing in cells, from the top down
      const da = await pa.densify(), db = await pb.densify(), V = da, w = V.width, hh = V.height, row = Math.ceil(4 * w / 256) * 256;
      const slice = async (t: GPUTexture, z: number) => {
        const buf = device.createBuffer({ size: row * hh, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const c = device.createCommandEncoder(); c.copyTextureToBuffer({ texture: t, origin: [0, 0, z] }, { buffer: buf, bytesPerRow: row, rowsPerImage: hh }, [w, hh, 1]);
        device.queue.submit([c.finish()]); await buf.mapAsync(GPUMapMode.READ);
        const f = new Float32Array(buf.getMappedRange().slice(0)); buf.unmap(); buf.destroy(); return f;
      };
      const cross = (f: Float32Array, x: number) => {
        for (let y = hh - 2; y >= 0; y--) {
          const a = f[(row / 4) * y + x]!, b = f[(row / 4) * (y + 1) + x]!;
          if (a < 0 && b >= 0) return y + a / (a - b);
        }
        return -1;
      };
      // a vertex column a 4h tile (its middle), over every HF page column
      const amplitude = 1; // the swell's 0.25 tiles, in cells
      let worst = 0, n = 0;
      for (let z = 2; z < cells[2]!; z += 4) {
        const fa = await slice(da, z), fb = await slice(db, z);
        for (let x = 2; x < cells[0]!; x += 4) {
          if (!cols.has((x >> 5) + 1024 * (z >> 5))) continue;
          const ya = cross(fa, x), yb = cross(fb, x);
          assert.ok(ya >= 0 && yb >= 0, `vertex column ${x},${z}: no crossing (full ${ya}, calm ${yb})`);
          worst = Math.max(worst, Math.abs(yb - ya)); n++;
        }
      }
      // the presented volume (cells), the whole lake
      const sum = async (t: GPUTexture) => {
        let v = 0; const W = t.width, Hh = t.height, rw = Math.ceil(4 * W / 256) * 256;
        for (let z = 0; z < t.depthOrArrayLayers; z++) {
          const buf = device.createBuffer({ size: rw * Hh, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          const c = device.createCommandEncoder(); c.copyTextureToBuffer({ texture: t, origin: [0, 0, z] }, { buffer: buf, bytesPerRow: rw, rowsPerImage: Hh }, [W, Hh, 1]);
          device.queue.submit([c.finish()]); await buf.mapAsync(GPUMapMode.READ);
          const f = new Float32Array(buf.getMappedRange()); for (let y = 0; y < Hh; y++) for (let x = 0; x < W; x++) v += f[(rw / 4) * y + x]!;
          buf.unmap(); buf.destroy();
        }
        return v;
      };
      const va = await sum(await pa.fill()), vb = await sum(await pb.fill());
      console.log(`calm present: ${cols.size} HF page columns, ${n} vertex columns: the presented crossing ${(100 * worst / amplitude).toFixed(2)}% of a off the full engine's; volume ${vb.toFixed(1)} vs ${va.toFixed(1)} cells (${(1e2 * (vb / va - 1)).toFixed(4)}%)`);
      assert.ok(n >= 48 * 64, `${n} vertex columns`);
      assert.ok(worst / amplitude <= 0.1, `the presented surface over the HF columns is ${(100 * worst / amplitude).toFixed(2)}% of a off the full engine's`);
      assert.ok(Math.abs(vb - va) <= 5e-4 * va, `presented volume: calm ${vb}, full ${va}`);
      await ref.assertHealthy(); await e.assertHealthy();
    } finally { pa.destroy(); pb.destroy(); ref.destroy(); e.destroy(); }
  });
});
