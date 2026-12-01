/**
 * Every buffer a catalog scene's brick engine allocates fits the device (CPU: layouts and lane buffer sizes, no device).
 *
 * 2026-12-01: hero-garden-hose-x10 had no authored pools; the pool rule sized its particles at 75045233 (three times
 * its boot's seeds), a 7.2 GB parts buffer, over the device's 4 GB, and the engine's createBuffer failed without naming
 * the pool. BrickEngine.create now fails at the build, naming the buffer and the pools (assertBrickBuffersFit), and the
 * scene authors its pools from its measured peak. This holds every catalog scene the brick engine runs under the
 * target device's limits, with the lane buffers its stage set and pressure solver add.
 */
import assert from "node:assert/strict";
import test from "node:test";
import { getMethod } from "../../core/method-registry";
import { resolveMethodValues } from "../../core/method-contract";
import { sceneDocument } from "../../core/scene-definition";
import { SCENE_CATALOG } from "../../core/scenes";
import { BrickLayout } from "./brick-abi";
import { assertBrickBuffersFit, brickBufferLimit, brickBuffersOver, brickLayoutBufferWords } from "./brick-engine";
import { fluidStagesAt } from "./brick-fluid-stages";
import { brickEngineLanes } from "./brick-method";
import { brickPressureSolver } from "./brick-pressure-solver";
import { brickSceneSetup } from "./brick-scene";
import { nbfParticleApic } from "./particles-formulas.wgsl";
import "../index";

const METHOD = "uniform-narrow-band-flip";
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

test("brick buffer limits: every catalog scene the brick engine runs fits the target device, its lane buffers too", () => {
  assert.deepEqual(brickEngineLanes(), [], "the stage set and the solver are registered");
  const method = getMethod(METHOD), limit = brickBufferLimit(DEVICE), over: string[] = [];
  let scenes = 0, largest = { bytes: 0, at: "" };
  for (const definition of SCENE_CATALOG) {
    let scene: ReturnType<typeof sceneDocument>;
    try { scene = sceneDocument(definition); } catch { continue; }
    const profile = definition.methodProfile, quality = profile?.methodId === METHOD ? profile.quality : "balanced";
    const values = resolveMethodValues(method, quality, { ...method.appDefaults, ...(profile?.methodId === METHOD ? profile.overrides : {}), engine: "brick" });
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
  console.log(`brick buffer limits: ${scenes} catalog scenes, largest buffer ${(largest.bytes / 1e9).toFixed(2)} GB (${largest.at})`);
  assert.ok(scenes >= 40, `the catalog holds scenes the brick engine runs (${scenes})`);
  assert.deepEqual(over, [], `buffers over the device's ${(limit / 1e9).toFixed(2)} GB`);
});
