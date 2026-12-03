// The tier census option (scene.fluid.brickTiers.census, brick-census.wgsl.ts BrickTierCensus; lanes E1/E2 2026-12-04).
// "default" (or unset) is today's census, text unchanged; "splash" keeps h only where a crossing tile is thin or curved
// at R < 4h and drops the particle join as a tier reason (high-resolution-dam-break: median step 28.6 -> 17.4 ms);
// "splashFast" also keeps the join on fast tiles (18.8 ms; today's impact band, then splash's).
// - CPU: unset and "default" give the same census text on every schedule; the variants change only the tiered
//   censusImportance and censusDecide; an unknown kind (the retired "splashActive" too) fails in the kernel factory and
//   in validateScene.
// - GPU: the dam probe (high-resolution-dam-break's recipe on a 64^3 lattice, E1's probe), 240 steps (4 s) under each
//   kind: no FAIL, and once the water slows both variants hold far fewer F bricks than the default (median over steps
//   181..240: default 360, splash 0, splashFast 0; over 91..150 run to run splashFast varied 282-449 vs default ~505,
//   as its fast tiles follow the sloshing).
import assert from "node:assert/strict";
import test from "node:test";
import { getMethod } from "../../core/method-registry";
import { resolveMethodValues } from "../../core/method-contract";
import { createMinimalPowerDamBreakScene } from "../../core/scenes";
import { solidVoxelEditsForScene, solidVoxelShellForScene } from "../../core/scene-lattice";
import { validateScene, type SceneDescription } from "../../core/model";
import { BrickLayout, H } from "./brick-abi";
import { brickCensusKernels, brickCensusSchedule, brickTrigCensusSchedule, type BrickTierCensus } from "./brick-census.wgsl";
import type { BrickNBFlipSolver } from "./brick-solver";
import "../index";

const GPU = { skip: !process.env.WEBGPU_NODE_MODULE };
const METHOD = "uniform-narrow-band-flip";

test("tier census: unset and \"default\" give the same text; the variants change only tiered importance and decide; unknown kinds fail", () => {
  const L = new BrickLayout({ lattice: [64, 64, 64], f: 64, c: 8, b: 16, k: 16, particles: 1024 }), g1 = (k: number) => ({ indirect: k });
  const texts = (tiered: boolean, keep: boolean, heat: boolean, kind?: BrickTierCensus) => [
    ...brickCensusSchedule(L, g1, undefined, undefined, tiered, keep, heat, undefined, undefined, undefined, kind),
    ...brickTrigCensusSchedule(L, g1, undefined, undefined, tiered, undefined, undefined, undefined, kind),
  ].map(p => `${p.kernel.label}\n${p.kernel.code}`);
  for (const tiered of [true, false]) for (const keep of [false, true]) for (const heat of [false, true]) {
    const plain = texts(tiered, keep, heat);
    assert.deepEqual(texts(tiered, keep, heat, "default"), plain);
    for (const kind of ["splash", "splashFast"] as const) {
      const v = texts(tiered, keep, heat, kind), changed = new Set(v.filter((x, i) => x !== plain[i]).map(x => x.split("\n")[0]));
      assert.deepEqual([...changed].sort(), tiered ? ["censusDecide", "censusImportance"] : [], `${kind} tiered ${tiered}`);
    }
  }
  for (const kind of ["nope", "splashActive"]) assert.throws(() => brickCensusKernels(L, { tierCensus: kind as BrickTierCensus }), /unknown tier census/);
  const scene = createMinimalPowerDamBreakScene();
  scene.fluid.brickTiers = { census: "nope" as "splash" };
  assert.ok(validateScene(scene).some(e => e.includes("fluid.brickTiers.census")));
  scene.fluid.brickTiers = { census: "splashFast" };
  assert.ok(!validateScene(scene).some(e => e.includes("fluid.brickTiers.census")));
});

/** E1's dam probe: high-resolution-dam-break's recipe on a 64^3 lattice (lod/e1 e1scene.mts). */
function damProbe(census?: BrickTierCensus): SceneDescription {
  const scene = createMinimalPowerDamBreakScene(), core = 64;
  scene.solidVoxels = solidVoxelEditsForScene(scene);
  scene.sceneId = `tier-census-dam-${census ?? "unset"}`; scene.duration_s = 20; scene.fluid.dynamicViscosity_Pa_s = 0;
  scene.voxelDomain = { ...scene.voxelDomain, finestCellSize_m: scene.voxelDomain.finestCellSize_m * 16 / core };
  scene.solidVoxels = [...solidVoxelShellForScene(scene), ...scene.solidVoxels];
  scene.fluid.tiers = { ...scene.fluid.tiers, particlesPerFineCell: 4 };
  scene.fluid.brickTiers = { particleBandDepth: 2, ...(census ? { census } : {}) };
  const nb = core / 8 + 1, np = Math.ceil(core / 32) + 1;
  scene.fluid.brickPools = { f: nb ** 3, c: np ** 3, b: 16, k: 0, particles: Math.round(1_250_000 * (core / 128) ** 3 * 1.5) };
  const dt = 1 / 60;
  return { ...scene, numerics: { ...scene.numerics, fixedDt_s: dt, maxDt_s: dt } };
}

/** The probe's live F bricks at every step 1..steps (FAIL checked each step). */
async function fSeries(census: BrickTierCensus | undefined, steps: number): Promise<number[]> {
  const { withUniformDevice } = await import("../../../tests/helpers/uniform-geometric");
  const method = getMethod(METHOD), scene = damProbe(census), dt = 1 / 60;
  const values = resolveMethodValues(method, "balanced", { ...method.appDefaults, engine: "brick" });
  const F: number[] = [];
  await withUniformDevice(`tier census ${census ?? "unset"}`, async device => {
    const s = await method.createSolverAsync!(device, scene, "balanced", values, undefined, () => {}) as BrickNBFlipSolver;
    try {
      await s.waitForSimulationReady?.();
      s.setPresentationEnabled?.(false);
      for (let k = 1; k <= steps; k++) {
        while (!s.advanceTo(k * dt + 1e-12, [])) {
          if (s.info.simulationFailure) throw new Error(s.info.simulationFailure.message);
          await new Promise<void>(r => setImmediate(r));
        }
        const hd = await s.brickEngine.read("set", 0, 256);
        assert.equal(hd[H.FAIL], 0, `${census ?? "unset"}: FAIL 0x${(hd[H.FAIL]! >>> 0).toString(16)} at step ${k}`);
        F.push(hd[H.LIVE_F]!);
      }
      await s.brickEngine.fence(); await s.brickEngine.assertHealthy();
    } finally { s.destroy(); }
  });
  return F;
}

test("tier census (GPU): the dam probe runs clean under each kind; once the water slows both variants hold far fewer F bricks", GPU, async () => {
  const steps = 240, median = (a: number[]) => [...a].sort((x, y) => x - y)[a.length >> 1]!;
  const tail = (a: number[]) => median(a.slice(180));
  const base = await fSeries(undefined, steps), splash = await fSeries("splash", steps), fast = await fSeries("splashFast", steps);
  console.log(`dam probe 64^3, F median steps 181..${steps}: default ${tail(base)}, splash ${tail(splash)}, splashFast ${tail(fast)}`);
  assert.ok(tail(splash) < 0.5 * tail(base), `splash F ${tail(splash)} vs default ${tail(base)}: the option engages`);
  assert.ok(tail(fast) < 0.5 * tail(base), `splashFast F ${tail(fast)} vs default ${tail(base)}: the option engages`);
});
