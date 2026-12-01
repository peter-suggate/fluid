/**
 * Every buffer a catalog scene's brick engine allocates fits the device (CPU: layouts and lane buffer sizes, no device).
 *
 * 2026-12-01: hero-garden-hose-x10 had no authored pools; the pool rule sized its particles at 75045233 (three times
 * its boot's seeds), a 7.2 GB parts buffer, over the device's 4 GB, and the engine's createBuffer failed without naming
 * the pool. BrickEngine.create now fails at the build, naming the buffer and the pools (assertBrickBuffersFit), and the
 * scene authors its pools from its measured peak. This holds the catalog's brick scenes under the target device's
 * limits, with the lane buffers its stage set and pressure solver add. A pool rule's capacities come from the scene's
 * boot (brickSceneSetup, 1 to 50 s a scene), so by default the setup runs for the switch cover only (brickCatalog: one
 * scene a layout and physics switch value), and every scene that authors its pools has its particle buffer, the
 * largest, checked from the authored pools without a setup: about a minute, 45 s of it building the catalog's
 * documents (catalogDocuments, once). NB_BUFFER_LIMITS=all sets up every catalog scene (about
 * 4 minutes: 147 scenes, the largest buffer 0.87 GB, cm12-figure-1's parts); NB_BUFFER_LIMITS=<id>,<id> those scenes.
 */
import assert from "node:assert/strict";
import test from "node:test";
import { brickCatalog, catalogDocuments } from "./brick-catalog-cover";
import { BrickLayout } from "./brick-abi";
import { assertBrickBuffersFit, brickBufferLimit, brickBuffersOver, brickLayoutBufferWords } from "./brick-engine";
import { fluidStagesAt } from "./brick-fluid-stages";
import { brickEngineLanes } from "./brick-method";
import { brickPressureSolver } from "./brick-pressure-solver";
import { brickSceneSetup } from "./brick-scene";
import { nbfParticleApic } from "./particles-formulas.wgsl";
import "../index";

/** The target device's limits as the app requests them (requiredFluidDeviceLimits: the adapter's): Dawn's Metal
 * adapter on the M1 Max, both 2^32 - 1 bytes (measured 2026-12-01). */
const DEVICE = { maxBufferSize: 4294967295, maxStorageBufferBindingSize: 4294967295 };

test("brick buffer limits: a pool past the device's limit fails at the build, naming the buffer and the pools", () => {
  const L = new BrickLayout({ lattice: [64, 64, 64], f: 64, c: 8, b: 16, k: 0, particles: 50_000_000 });
  const over = brickBuffersOver(brickLayoutBufferWords(L), brickBufferLimit(DEVICE));
  assert.deepEqual(over.map(s => s.split(" ")[0]), ["parts"]);
  assert.throws(() => assertBrickBuffersFit("probe", L, brickLayoutBufferWords(L), DEVICE), /probe's parts 4\.80 GB exceed the device's 4\.29 GB buffer limit \(pools f 64, c 8, k 0, particles 50000000/);
  const fits = new BrickLayout({ lattice: [64, 64, 64], f: 64, c: 8, b: 16, k: 0, particles: 1_000_000 });
  assertBrickBuffersFit("probe", fits, brickLayoutBufferWords(fits), DEVICE);
});

test("brick buffer limits: every authored pool's particle buffer fits the target device (no setup)", () => {
  const limit = brickBufferLimit(DEVICE), over: string[] = [];
  let authored = 0;
  for (const { id, scene, values } of catalogDocuments()) {
    const pools = scene.fluid.brickPools;
    if (!pools) continue;
    authored++;
    // The parts buffer depends on the particle pool and the record (APIC or not) alone, not the lattice.
    const L = new BrickLayout({ lattice: [32, 32, 32], f: 1, c: 1, b: 16, k: 0, particles: pools.particles, apic: nbfParticleApic(values) });
    const fail = brickBuffersOver([["parts", L.partsWords]], limit);
    if (fail.length) over.push(`${id}: ${fail.join(", ")}`);
  }
  assert.ok(authored >= 5, `the catalog authors brick pools (${authored} scenes)`);
  assert.deepEqual(over, [], `authored particle buffers over the device's ${(limit / 1e9).toFixed(2)} GB`);
});

test("brick buffer limits: the catalog's brick scenes fit the target device, their lane buffers too (the switch cover; NB_BUFFER_LIMITS=all for all)", () => {
  assert.deepEqual(brickEngineLanes(), [], "the stage set and the solver are registered");
  const limit = brickBufferLimit(DEVICE), over: string[] = [];
  let scenes = 0, largest = { bytes: 0, at: "" };
  for (const { id, scene, values } of brickCatalog(process.env.NB_BUFFER_LIMITS)) {
    const definition = { id };
    const { setup: s, gaps } = brickSceneSetup(scene, values);
    if (!s || gaps.length) continue;
    scenes++;
    const walls = s.staticMask ? { ...s.staticMask.walls, ...(s.terrain ? { terrain: { base: 0, columns: s.terrain.columns } } : {}), ...(s.boundary ? { boundary: { base: 0 } } : {}) } : undefined;
    const statics = walls !== undefined && !s.staticsDeferred;
    const layout = new BrickLayout({ lattice: s.lattice, farPhi: s.farPhi, ...(s.box ? { box: s.box } : {}), ...(s.openTop ? { openTop: true } : {}), ...(s.openSides ? { openSides: true } : {}), ...s.capacities, apic: nbfParticleApic(values), ...(statics && (s.terrain || s.boundary) ? { wallView: true } : {}) });
    const stages = fluidStagesAt(true)({ layout, dt_s: s.dt_s, h_m: s.h_m, gravity_mps2: s.gravity_mps2, values, fluid: { density_kg_m3: s.density_kg_m3, viscosity_Pa_s: s.viscosity_Pa_s, surfaceTension_N_m: s.surfaceTension_N_m }, particles: { bandDepth: s.particleBandDepth }, sources: s.sources, ...(statics ? { statics: true, staticWalls: walls } : {}) } as never);
    const solver = brickPressureSolver!(layout, { ...((scene.rigidBodies?.length ?? 0) > 0 ? { bodies: { frame_m: s.origin_m, h_m: s.h_m, density_kg_m3: s.density_kg_m3 } } : {}), ...(stages.deep16 ? { deep16: true } : {}) });
    const buffers = [...brickLayoutBufferWords(layout), ...Object.entries(solver.buffers), ...Object.entries(stages.buffers)];
    for (const [name, words] of buffers) if (4 * words > largest.bytes) largest = { bytes: 4 * words, at: `${definition.id} ${name}` };
    const fail = brickBuffersOver(buffers, limit);
    if (fail.length) over.push(`${definition.id}: ${fail.join(", ")} (particles ${s.capacities.particles}, f ${s.capacities.f})`);
  }
  console.log(`brick buffer limits: ${scenes} catalog scenes set up, largest buffer ${(largest.bytes / 1e9).toFixed(2)} GB (${largest.at})`);
  assert.ok(scenes >= 5, `the catalog holds scenes the brick engine runs (${scenes})`);
  assert.deepEqual(over, [], `buffers over the device's ${(limit / 1e9).toFixed(2)} GB`);
});
