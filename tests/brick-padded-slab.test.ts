// A small padded slab (lane W3, 2026-12-01): brick-padded-dam's question at a third of its cost. The box is 24 x 16 x 8
// in a 32^3 lattice: its low walls at the storage edge's 0, its high walls at the box, and its x wall at 24 half a
// region past the region boundary at 16, so the region grid (16 cells from the lattice's 0) is not mirror-symmetric
// about the box's centre, while the 4h tiles and 8h bricks are. The liquid is a slab across the middle of x, cells
// 8..16, full depth z, 12 cells tall: the scene is symmetric under x -> 24 - x, and it reaches both x walls by step 11.
//
// It is the cheap regression for the padded dam's step-13 demotion. In both scenes the census demotes a tile beside the
// slab's left foot one step before its mirror (step 13 here: h tiles per tile column 4,3,4,4,4,4, calm 0,2,0,0,0,0).
// That is the census certificate's own orientation, not the padding: a tile's canonical faces are its high faces
// (umSignedFaceExtent), so a tile and its mirror read different faces, and the same slab unpadded (32^3, the region
// grid symmetric) breaks the mirror too (step 14: h 13,16,13,16,16,8,16,16). An unpadded scene symmetric under
// x -> 32 - x (two such slabs at x 4..12 and 20..28, each foot 4 cells from a lattice wall) is off by 6.0% at step 18,
// its low-x foot reaching its wall first, as here. Past-box cells are in no census statistic
// (rgInLattice, rhCorner, rsBeyond, rsFace, cdCornerPhi and hvCorner/hvLive all stop at the box: brick-deep-hold.test.ts),
// so the residual mirror error is the lattice-oriented discretisation's. Here it peaks at 0.9% (step 16) against MIRROR.
//
// Each step (20 steps) the test checks: no FAIL latch; no pressure row past the box and every box face of a liquid h row
// WALL (assertPaddedPressure's observables); no liquid past the box; the x mirror within MIRROR of the liquid past the
// boot's; and that the slab reaches both x walls.
import assert from "node:assert/strict";
import test from "node:test";
import { sceneDocument } from "../lib/core/scene-definition";
import { getSceneDefinition } from "../lib/core/scenes";
import { resolveMethodValues } from "../lib/core/method-contract";
import { solidVoxelsOnMovedLattice } from "../lib/core/scene-lattice";
import { uniformNarrowBandMethod as method } from "../lib/methods/uniform/uniform-narrow-band-method";
import { createBrickSolver } from "../lib/methods/narrow-band/brick-method";
import { BrickPresentation } from "../lib/methods/narrow-band/brick-present";
import { CMASK_WORDS, SEAM } from "../lib/methods/narrow-band/brick-abi";
import { CENSUS } from "../lib/methods/narrow-band/brick-census.wgsl";
import { paddedPressure } from "./brick-padded-pressure";
import { withUniformDevice } from "./helpers/uniform-geometric";

const STEPS = 20, H_M = 0.025, BOX = [24, 16, 8] as const, MIRROR = Number(process.env.PADDED_SLAB_MIRROR ?? 0.02);

test("brick engine: a small padded slab (24x16x8 in 32^3) keeps its walls at the box and its x mirror, 20 steps", { skip: !process.env.WEBGPU_NODE_MODULE }, async t => {
  await withUniformDevice("brick padded slab", async device => {
    const definition = getSceneDefinition("minimal-power-dam-break-32"), base = structuredClone(sceneDocument(definition)), scene = structuredClone(base);
    scene.container = { ...scene.container, width_m: BOX[0] * H_M, height_m: BOX[1] * H_M, depth_m: BOX[2] * H_M, fillFraction: 0 };
    scene.voxelDomain.finestCellSize_m = H_M; scene.solidVoxels = solidVoxelsOnMovedLattice(base, scene);
    scene.fluid.initialLiquidVolumes = [{ shape: "box", min_m: { x: -4 * H_M, y: 0, z: -BOX[2] / 2 * H_M }, max_m: { x: 4 * H_M, y: 12 * H_M, z: BOX[2] / 2 * H_M } }];
    const profile = definition.methodProfile, quality = profile?.methodId === method.id ? profile.quality : "balanced";
    const values = resolveMethodValues(method, quality, { ...method.appDefaults, ...(profile?.methodId === method.id ? profile.overrides : {}), engine: "brick" });
    const dt = method.effectiveStep_s?.(scene, values) ?? scene.numerics.fixedDt_s!;
    const solver = await createBrickSolver(device, scene, values, quality);
    const e = solver.brickEngine, L = e.layout;
    // The volume fractions over the box's cells as column sums along x, and the volume past the box: a plain
    // presentation (smooth off), the tier authority's own surface (brick-padded-dam.test.ts).
    let plain: BrickPresentation | undefined;
    const columns = async () => {
      await e.fence();
      const o = (solver as unknown as { options: { farPhi_m: number; setup: { presentCells?: readonly number[] } } }).options;
      plain ??= await BrickPresentation.create(e, o.farPhi_m, o.setup.presentCells ?? L.lattice, true, false);
      const enc0 = device.createCommandEncoder(); plain.encode(enc0); device.queue.submit([enc0.finish()]);
      const tex = await plain.fill(), [w, hgt, dep] = [tex.width, tex.height, tex.depthOrArrayLayers], bpr = Math.ceil(4 * w / 256) * 256;
      const buf = device.createBuffer({ size: bpr * hgt * dep, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = device.createCommandEncoder(); enc.copyTextureToBuffer({ texture: tex }, { buffer: buf, bytesPerRow: bpr, rowsPerImage: hgt }, [w, hgt, dep]); device.queue.submit([enc.finish()]);
      await buf.mapAsync(GPUMapMode.READ); const f = new Float32Array(buf.getMappedRange().slice(0)); buf.unmap(); buf.destroy();
      const col = new Float64Array(BOX[0]); let past = 0, total = 0;
      for (let z = 0; z < dep; z++) for (let y = 0; y < hgt; y++) for (let x = 0; x < w; x++) {
        const v = f[(z * hgt + y) * bpr / 4 + x]!; total += v;
        if (x >= BOX[0] || y >= BOX[1] || z >= BOX[2]) past += v; else col[x] += v;
      }
      return { col, past, total };
    };
    const mirrorOf = (c: { col: Float64Array; total: number }) => { let m = 0; for (let x = 0; x < BOX[0] / 2; x++) m += Math.abs(c.col[x]! - c.col[BOX[0] - 1 - x]!); return m / c.total; };
    // The census's h tiles and calm demotions per tile column of page 0 (the box is one page): the diagnostics.
    const tiles = async () => {
      const dir = await e.read("dir"), census = await e.read("census"), cs = dir[L.dir.page]!, h = new Array(BOX[0] / 4).fill(0), calm = new Array(BOX[0] / 4).fill(0);
      if (cs >= SEAM) return { h, calm };
      const bit = (ws: Uint32Array, at: number, i: number) => (ws[at + (i >> 5)]! >>> (i & 31)) & 1, cm = L.dir.cmask + CMASK_WORDS * cs, o = CENSUS.STRIDE * cs;
      for (let i = 0; i < 512; i++) if ((i & 7) < BOX[0] / 4) { h[i & 7] += bit(dir, cm, i); calm[i & 7] += bit(census, o + CENSUS.CALM, i); }
      return { h, calm };
    };
    try {
      assert.deepEqual([...L.lattice], [32, 32, 32]); assert.deepEqual([...L.box], [...BOX]);
      const c0 = await columns();
      assert.equal(c0.past, 0, "the boot puts no liquid past the box");
      assert.ok(Math.abs(c0.total - 8 * 12 * BOX[2]) <= 0.02 * 8 * 12 * BOX[2], `the slab's volume ${c0.total}`);
      const mirror0 = mirrorOf(c0);
      let worst = 0, reached = 0;
      for (let step = 1; step <= STEPS; step++) {
        assert.ok(solver.advanceTo(step * dt, []), `step ${step} admitted`);
        await solver.awaitFrameCompletion?.(); await solver.assertSimulationHealthy?.();
        const m = await paddedPressure(e, H_M), c = await columns(), k = await tiles();
        const mirror = mirrorOf(c) - mirror0; worst = Math.max(worst, mirror);
        if (c.col[0]! > 1 && c.col[BOX[0] - 1]! > 1) reached ||= step;
        t.diagnostic(`step ${step}: h tiles per column ${k.h.join(",")}, calm ${k.calm.join(",")}; rows past the box ${m.pastBox}, stray walls ${m.strayWalls}; V past the box ${c.past.toExponential(2)}, mirror ${mirror.toExponential(2)}, walls' columns ${c.col[0]!.toFixed(1)} / ${c.col[BOX[0] - 1]!.toFixed(1)}`);
        assert.equal(m.pastBox, 0, `step ${step}: rows past the box`);
        assert.equal(m.openBoxFace, undefined, `step ${step}: a box face of a liquid h row is not WALL`);
        assert.equal(m.strayWalls, 0, `step ${step}: WALL faces off the box planes`);
        assert.equal(c.past, 0, `step ${step}: liquid past the box`);
        assert.ok(mirror <= MIRROR, `step ${step}: the x mirror is off by ${mirror} of the liquid past the boot's`);
      }
      assert.ok(reached > 0, "the slab reaches both x walls");
      t.diagnostic(`worst mirror past the boot's ${worst.toExponential(2)} (the boot's ${mirror0.toExponential(2)}); both walls reached at step ${reached}`);
    } finally { plain?.destroy(); solver.destroy(); }
  }, ["subgroups"]);
});
