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
import assert from "node:assert/strict";
import test from "node:test";
import { BRICK_STRIDE, BrickLayout, CALM_WORDS, F_CLASS, H, LIST, REC } from "./brick-abi";
import { BrickEngine } from "./brick-engine";
import { CALM, CALM_FAIL, CALM_KIND, CALM_REQ, brickCalmKernels } from "./brick-calm.wgsl";
import { brickSetKernels } from "./brick-set.wgsl";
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
    const create = (calm: boolean, label: string) => BrickEngine.create(device, {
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
    const e = await create(true, "calm-lake");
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
      console.log(`calm columns: ${cols.length} page columns; demote ${demoteErr.toExponential(2)} tiles; round trip ${(4 * trip).toFixed(4)} h; zero set vs boot ${(4 * zero).toFixed(4)} h`);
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
