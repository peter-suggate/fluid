// A step's result does not depend on which free F slot a brick takes (W4, 2026-12-02). The padded dam's slab (x
// 7.7..16.3 of a 24 x 16 x 24 box in a 32^3 lattice) moves its bricks between steps 1 and 2: every brick of step 1
// leaves and the next step's bricks pop the free stack, whose order the step's atomics set. lInit kept a slot's tile
// words, nearest cells and depths whenever the slot's last key matched, so a brick back in the slot it held before an
// absence inherited that earlier residency's words while one in another slot started from "nothing known": runs were
// two-valued from step 2 (PHI1 of one brick 1e-2 apart, the fill 1.05e-3 at 54 cells, the x mirror 8.4e-8 or 1.2e-5).
//
// The test saves the state after step 1, then runs steps 2 and 3 from it under permutations of the F free stack
// (as saved, reversed, rotated by half, pairs swapped) and requires the plain presentation's fill to agree within
// ROUND: the claims' own atomic order permutes summations (measured at most 1.0e-6 at 3 cells across boots).
import assert from "node:assert/strict";
import test from "node:test";
import { sceneDocument } from "../lib/core/scene-definition";
import { getSceneDefinition } from "../lib/core/scenes";
import { resolveMethodValues } from "../lib/core/method-contract";
import { solidVoxelsOnMovedLattice } from "../lib/core/scene-lattice";
import { uniformNarrowBandMethod as method } from "../lib/methods/uniform/uniform-narrow-band-method";
import { createBrickSolver } from "../lib/methods/narrow-band/brick-method";
import { BrickPresentation } from "../lib/methods/narrow-band/brick-present";
import { H } from "../lib/methods/narrow-band/brick-abi";
import { withUniformDevice } from "./helpers/uniform-geometric";

const H_M = 0.025, HALF = 4.3, WIDTH = 24, ROUND = 1e-5;

test("brick engine: a step's fill does not depend on the F free stack's order (a re-entering brick starts fresh in any slot)", { skip: !process.env.WEBGPU_NODE_MODULE }, async t => {
  await withUniformDevice("brick slot order", async device => {
    const definition = getSceneDefinition("minimal-power-dam-break-32"), base = structuredClone(sceneDocument(definition)), scene = structuredClone(base);
    scene.container = { ...scene.container, width_m: WIDTH * H_M, height_m: 16 * H_M, depth_m: 24 * H_M, fillFraction: 0 };
    scene.voxelDomain.finestCellSize_m = H_M; scene.solidVoxels = solidVoxelsOnMovedLattice(base, scene);
    scene.fluid.initialLiquidVolumes = [{ shape: "box", min_m: { x: -HALF * H_M, y: 0, z: -12 * H_M }, max_m: { x: HALF * H_M, y: 12 * H_M, z: 12 * H_M } }];
    const profile = definition.methodProfile, quality = profile?.methodId === method.id ? profile.quality : "balanced";
    const values = resolveMethodValues(method, quality, { ...method.appDefaults, ...(profile?.methodId === method.id ? profile.overrides : {}), engine: "brick" });
    const dt = method.effectiveStep_s?.(scene, values) ?? scene.numerics.fixedDt_s!;
    const solver = await createBrickSolver(device, scene, values, quality);
    const e = solver.brickEngine;
    const o = (solver as unknown as { options: { farPhi_m: number; setup: { presentCells?: readonly number[] } } }).options;
    const plain = await BrickPresentation.create(e, o.farPhi_m, o.setup.presentCells ?? e.layout.lattice, true, false);
    const fill = async () => {
      await e.fence();
      const enc0 = device.createCommandEncoder(); plain.encode(enc0); device.queue.submit([enc0.finish()]);
      const tex = await plain.fill(), [w, hgt, dep] = [tex.width, tex.height, tex.depthOrArrayLayers], bpr = Math.ceil(4 * w / 256) * 256;
      const buf = device.createBuffer({ size: bpr * hgt * dep, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = device.createCommandEncoder(); enc.copyTextureToBuffer({ texture: tex }, { buffer: buf, bytesPerRow: bpr, rowsPerImage: hgt }, [w, hgt, dep]); device.queue.submit([enc.finish()]);
      await buf.mapAsync(GPUMapMode.READ); const f = new Float32Array(buf.getMappedRange().slice(0)); buf.unmap(); buf.destroy();
      const out = new Float32Array(w * hgt * dep);
      for (let z = 0; z < dep; z++) for (let y = 0; y < hgt; y++) for (let x = 0; x < w; x++) out[(z * hgt + y) * w + x] = f[(z * hgt + y) * bpr / 4 + x]!;
      return out;
    };
    try {
      assert.ok(solver.advanceTo(dt, []), "step 1 admitted");
      await solver.awaitFrameCompletion?.();
      const saved = await e.save(), set = saved.buffers.get("set")!, at = e.layout.set.freeF, top = set[H.TOP_F]!;
      const free = [...set.subarray(at, at + top)];
      assert.ok(top >= 16, `the free stack holds ${top} F slots`);
      const orders: [string, number[]][] = [
        ["as saved", free], ["reversed", [...free].reverse()],
        ["rotated", [...free.slice(top >> 1), ...free.slice(0, top >> 1)]],
        ["pairs swapped", free.map((_, i) => free[(i ^ 1) < top ? i ^ 1 : i]!)],
      ];
      let ref: Float32Array | undefined;
      for (const [name, order] of orders) {
        const state = { ...saved, buffers: new Map(saved.buffers) }, words = new Uint32Array(set);
        words.set(order, at); state.buffers.set("set", words);
        await e.restore(state); e.advance(2);
        const f = await fill(); await solver.assertSimulationHealthy?.();
        if (!ref) { ref = f; continue; }
        let max = 0, n = 0; for (let i = 0; i < f.length; i++) { const d = Math.abs(f[i]! - ref[i]!); if (d > ROUND) n++; max = Math.max(max, d); }
        t.diagnostic(`${name}: fill at step 3 against the saved order: max ${max.toExponential(2)}, cells past ${ROUND} ${n}`);
        assert.ok(max <= ROUND, `${name}: the fill differs by ${max} (${n} cells) with the free stack permuted`);
      }
    } finally { plain.destroy(); solver.destroy(); }
  }, ["subgroups"]);
});
