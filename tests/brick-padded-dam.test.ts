// LANE E OWNS THIS FILE. A padded dam (M3 padding, lane E 2026-11-17): a 24 x 16 x 24 container in a 32^3 lattice.
// Its low walls are at the storage edge's 0 and its high walls at the box, 8 cells short of the lattice's edge.
//
// The liquid is a slab across the middle of x, x 7.7..16.3, at full depth z and 12 cells tall, so the scene is symmetric
// under x -> 24 - x. It collapses onto both x walls and reaches them by step 11. A wall at the box that differs from
// the wall at 0 breaks the mirror: a wall twice, a wall at the storage edge, or the padding open. The slab's x faces are
// off the vertex grid: on vertices (x 8..16) the faces' phi is exactly 0, and the tie's classification amplified
// roundoff into a 1.35e-2 h asymmetry of the traced velocity by step 3 (W4, 2026-12-02).
//
// Each step (30 steps, under the 60-step probe), the test checks:
// - no FAIL latch;
// - assertPaddedPressure (P's observables, not `still`): no pressure row past the box, and every box face of a liquid
//   h row is WALL, with no other WALL face;
// - the presentation volume past the box is 0;
// - the volume drift is under DRIFT. This bound is loose: the moving-liquid volume gain is lane F's named open fail,
//   an under-resolved sheet on the floor, not the padding. A loss may reach COARSE past it while the coarse tier holds
//   the slab: from step 1 the still slab is 4h alone (a47cda09), and a trilinear 4h phi under-fills the slab's corner
//   cells and its 0.3-cell slivers past the 4h lattice (-9.8% at step 5); the liquid regains it as h refines the front.
// And the x mirror, the column sums V(x) and V(23 - x) apart, as a fraction of the liquid, past the boot's:
// - exactly, while no particle exists (MIRROR_GRID; steps 1-5): the level set, the census, the fill and the pressure
//   alone, where the boundary bugs that broke the mirror showed (the fill's split, the redistance's start cell, the
//   census past the box: steps 1-3). Measured 8.4e-8 in most runs and 1.68e-5 in about one in four (2026-12-02: the
//   same two values, from step 2, on HEAD and every variant tried): a race in a grid kernel, open. MIRROR_GRID 5e-5
//   passes both while it is found, and stays three orders under the wall bugs below (6e-4 and up).
// - against an unpadded control afterwards (MARGIN). Particles are seeded on a jitter hashed from the absolute cell
//   and split along a hashed direction, and their order is the scatter's, so their sampling is not mirror-symmetric and
//   runs are not bitwise repeatable: a perturbation the collapse amplifies, most at the walls' impact. The control is
//   the same slab in a 32-cell box (unpadded in x, walls at the storage edges 0 and 32) under the same sampling: the
//   padded dam's worst mirror stays within MARGIN of the control's. Measured over two runs each: padded 2.12e-2 and
//   2.26e-2, the control 1.47e-2 and 1.24e-2 (its walls 4 cells farther; with mirror-symmetric seeding and splits, a
//   diagnostic, both reach about 1e-2). The wall bugs fixed so far broke the mirror by 6e-4 to 1e-1 within 3 steps.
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
import { paddedPressure } from "./brick-padded-pressure";
import { withUniformDevice } from "./helpers/uniform-geometric";

const STEPS = 30, H_M = 0.025, DRIFT = Number(process.env.PADDED_DAM_DRIFT ?? 0.1);
// The slab: x 7.7..16.3 of the 24-cell box (off the vertex grid, centred), 12 cells tall, the full depth.
const HALF = 4.3, SLAB = 2 * HALF * 12 * 24, COARSE = 0.065;
const MIRROR_GRID = Number(process.env.PADDED_DAM_MIRROR_GRID ?? 5e-5), MARGIN = Number(process.env.PADDED_DAM_MARGIN ?? 0.015);

interface Dam { readonly grid: number; readonly gridSteps: number; readonly late: number; readonly reached: number }

/** One dam in a box `width` cells wide in x (16 tall, 24 deep) in a 32^3 lattice: the padding checks every step, and
 *  the x mirror of the column sums past the boot's, its worst over the steps before any particle exists and over all. */
async function dam(device: GPUDevice, t: { diagnostic(m: string): void }, width: number): Promise<Dam> {
  const definition = getSceneDefinition("minimal-power-dam-break-32"), base = structuredClone(sceneDocument(definition)), scene = structuredClone(base);
  scene.container = { ...scene.container, width_m: width * H_M, height_m: 16 * H_M, depth_m: 24 * H_M, fillFraction: 0 };
  scene.voxelDomain.finestCellSize_m = H_M; scene.solidVoxels = solidVoxelsOnMovedLattice(base, scene);
  scene.fluid.initialLiquidVolumes = [{ shape: "box", min_m: { x: -HALF * H_M, y: 0, z: -12 * H_M }, max_m: { x: HALF * H_M, y: 12 * H_M, z: 12 * H_M } }];
  const profile = definition.methodProfile, quality = profile?.methodId === method.id ? profile.quality : "balanced";
  const values = resolveMethodValues(method, quality, { ...method.appDefaults, ...(profile?.methodId === method.id ? profile.overrides : {}), engine: "brick" });
  const dt = method.effectiveStep_s?.(scene, values) ?? scene.numerics.fixedDt_s!;
  const solver = await createBrickSolver(device, scene, values, quality);
  const e = solver.brickEngine;
  // The volume fractions over the container's cells, as column sums along x and the volume past the box: a plain
  // presentation (smooth off), the tier authority's own surface. The drawn copy's C1 tricubic (77895309) rounds the
  // slab's 4h corners and is no volume of the physics (2026-12-01: it read the boot's slab as 2351.6 cells, past
  // the 2% bound, with 48 in the column left of the slab and none right of it).
  let plain: BrickPresentation | undefined;
  const columns = async () => {
    await e.fence();
    const o = (solver as unknown as { options: { farPhi_m: number; setup: { presentCells?: readonly number[] } } }).options;
    plain ??= await BrickPresentation.create(e, o.farPhi_m, o.setup.presentCells ?? e.layout.lattice, true, false);
    const enc0 = device.createCommandEncoder(); plain.encode(enc0); device.queue.submit([enc0.finish()]);
    const tex = await plain.fill(), [w, hgt, dep] = [tex.width, tex.height, tex.depthOrArrayLayers], bpr = Math.ceil(4 * w / 256) * 256;
    const buf = device.createBuffer({ size: bpr * hgt * dep, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder(); enc.copyTextureToBuffer({ texture: tex }, { buffer: buf, bytesPerRow: bpr, rowsPerImage: hgt }, [w, hgt, dep]); device.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ); const f = new Float32Array(buf.getMappedRange().slice(0)); buf.unmap(); buf.destroy();
    const col = new Float64Array(width); let past = 0, total = 0;
    for (let z = 0; z < dep; z++) for (let y = 0; y < hgt; y++) for (let x = 0; x < w; x++) {
      const v = f[(z * hgt + y) * bpr / 4 + x]!; total += v;
      if (x >= width || y >= 16 || z >= 24) past += v; else col[x] += v;
    }
    let mirror = 0;
    for (let x = 0; x < width / 2; x++) mirror += Math.abs(col[x]! - col[width - 1 - x]!);
    return { col, past, total, mirror: mirror / total, dims: [w, hgt, dep] };
  };
  try {
    assert.deepEqual([...e.layout.lattice], [32, 32, 32]);
    if (width < 32) assert.deepEqual([...e.layout.box], [width, 16, 24]);
    const c0 = await columns();
    assert.deepEqual(c0.dims, [width, 16, 24], "the presentation spans the container (the renderer's tankCells), not the lattice");
    assert.deepEqual(solver.info.tankCells, [width, 16, 24]);
    t.diagnostic(`${width}: step 0: V ${c0.total.toFixed(1)}, past the box ${c0.past}, mirror ${c0.mirror.toExponential(2)}, columns ${[...c0.col].map(v => v.toFixed(0)).join(" ")}`);
    assert.equal(c0.past, 0, "the boot puts no liquid past the box");
    assert.ok(Math.abs(c0.total - SLAB) <= 0.02 * SLAB, `the slab's volume ${c0.total}`);
    // The boot's own asymmetry is the mirror's floor: what the walls may add is judged past it.
    let grid = 0, gridSteps = 0, late = 0, reached = 0, particles = false;
    for (let step = 1; step <= STEPS; step++) {
      assert.ok(solver.advanceTo(step * dt, []), `step ${step} admitted`);
      await solver.awaitFrameCompletion?.(); await solver.assertSimulationHealthy?.();
      const m = await paddedPressure(e, H_M), c = await columns();
      const mirror = c.mirror - c0.mirror; late = Math.max(late, mirror);
      const counts = await e.read("set", H.PCOUNT0, 2); particles ||= counts[0]! + counts[1]! > 0;
      if (!particles) { grid = late; gridSteps = step; }
      const drift = (c.total - c0.total) / c0.total, wall = c.col[0]! + c.col[width - 1]!;
      if (wall > 1) reached = reached || step;
      t.diagnostic(`${width}: step ${step}: rows h ${m.hRows} native ${m.nativeRows} past ${m.pastBox}, box faces ${m.boxFaces}, stray walls ${m.strayWalls}, peak |U| ${m.peak.toExponential(2)} m/s; V ${c.total.toFixed(1)} past the box ${c.past.toExponential(2)}, mirror ${mirror.toExponential(2)}, walls' columns ${c.col[0]!.toFixed(1)} / ${c.col[width - 1]!.toFixed(1)}, drift ${drift.toExponential(2)}`);
      assert.equal(m.pastBox, 0, `${width}: step ${step}: rows past the box`);
      assert.equal(m.openBoxFace, undefined, `${width}: step ${step}: a box face of a liquid h row is not WALL`);
      assert.equal(m.strayWalls, 0, `${width}: step ${step}: WALL faces off the box planes`);
      assert.equal(c.past, 0, `${width}: step ${step}: liquid past the box`);
      if (width < 32) assert.ok(drift <= DRIFT && drift >= -DRIFT - COARSE, `${width}: step ${step}: volume drift ${drift}`);
    }
    t.diagnostic(`${width}: worst mirror past the boot's ${grid.toExponential(2)} to step ${gridSteps} (no particle), ${late.toExponential(2)} to step ${STEPS} (the boot's ${c0.mirror.toExponential(2)}); the walls reached at step ${reached}`);
    return { grid, gridSteps, late, reached };
  } finally { plain?.destroy(); solver.destroy(); }
}

test("brick engine: a padded dam (24x16x24 in 32^3) keeps its walls at the box: none past it, the x mirror exact on the grid and within an unpadded control's with particles, 30 steps", { skip: !process.env.WEBGPU_NODE_MODULE }, async t => {
  await withUniformDevice("brick padded dam", async device => {
    const padded = await dam(device, t, 24), control = await dam(device, t, 32);
    assert.ok(padded.reached > 0, "the slab reaches both x walls");
    assert.ok(padded.gridSteps >= 3, `the grid-only steps before the first particle: ${padded.gridSteps}`);
    assert.ok(padded.grid <= MIRROR_GRID, `the x mirror is off by ${padded.grid} of the liquid past the boot's before any particle (${padded.gridSteps} steps)`);
    assert.ok(padded.late <= control.late + MARGIN, `the padded dam's worst mirror ${padded.late} against the unpadded control's ${control.late}`);
  }, ["subgroups"]);
});
