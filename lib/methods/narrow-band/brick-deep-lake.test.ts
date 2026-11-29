/**
 * The deep-lake scaling family (lib/core/deep-lake-scene.ts, lane L 2026-11-29): the same deep lake at 1x, 4x and 16x
 * plan area, the benchmark a bulk tier must flatten. The CPU tests pin the family's shape and that the 1x boot fits its
 * authored pools (the 4x and 16x setups take minutes on the CPU, so only their documents are checked here). The GPU
 * test runs the 1x lake 120 steps (the drop's splash and the swell) with no FAIL latch.
 */
import assert from "node:assert/strict";
import test from "node:test";
import { getMethod } from "../../core/method-registry";
import { resolveMethodValues } from "../../core/method-contract";
import { sceneDocument } from "../../core/scene-definition";
import { getSceneDefinition } from "../../core/scenes";
import { validateScene } from "../../core/model";
import { DEEP_LAKE_CATALOG_SIZES, DEEP_LAKE_SIZES, createDeepLakeScene, deepLakeId } from "../../core/deep-lake-scene";
import { H } from "./brick-abi";
import { brickEngineGaps } from "./brick-method";
import { brickSceneSetup } from "./brick-scene";
import type { BrickNBFlipSolver } from "./brick-solver";
import "../index";

const GPU = { skip: !process.env.WEBGPU_NODE_MODULE };
const METHOD = "uniform-narrow-band-flip";

test("deep lake: every size is a valid page-aligned lake with authored pools; the catalog holds 1x and 4x", () => {
  for (const size of DEEP_LAKE_SIZES) {
    const scene = createDeepLakeScene(size);
    assert.deepEqual(validateScene(scene), [], deepLakeId(size));
    const side = 256 * Math.sqrt(size);
    assert.deepEqual([scene.container.width_m, scene.container.depth_m].map(v => Math.round(v / 0.05)), [side, side]);
    assert.equal(Math.round(scene.container.height_m / 0.05), 7 * 32);
    const pools = scene.fluid.brickPools;
    assert.ok(pools && pools.f > 0 && pools.c > 0 && pools.particles > 0, `${deepLakeId(size)} authors its pools`);
  }
  const pools = DEEP_LAKE_SIZES.map(size => createDeepLakeScene(size).fluid.brickPools!);
  for (let i = 1; i < pools.length; i++) assert.ok(pools[i]!.c > 3 * pools[i - 1]!.c, "the C pool grows with the plan");
  for (const size of DEEP_LAKE_CATALOG_SIZES) assert.equal(sceneDocument(getSceneDefinition(deepLakeId(size))).sceneId, deepLakeId(size));
  assert.throws(() => getSceneDefinition(deepLakeId(16)), "16x is a probe size, not in the catalog");
});

test("deep lake: the 1x lake builds on the brick engine and its boot fits the authored F pool", () => {
  const scene = sceneDocument(getSceneDefinition(deepLakeId(1)));
  assert.deepEqual(brickEngineGaps(scene, { timeStep: "sixtieth" }), []);
  const setup = brickSceneSetup(scene, { timeStep: "sixtieth" }).setup!;
  assert.deepEqual(setup.lattice, [256, 256, 256], "the open top's headroom page above the container's seven");
  const bricks = setup.bootBricks?.length ?? 0, pages = setup.bootPages?.length ?? 0;
  assert.ok(bricks > 0 && bricks + pages <= setup.capacities.f, `the boot's ${bricks} bricks and ${pages} pages fit f = ${setup.capacities.f}`);
});

test("deep lake (GPU): the 1x lake runs 120 steps, the splash included, with no FAIL latch", GPU, async () => {
  const { withUniformDevice } = await import("../../../tests/helpers/uniform-geometric");
  const method = getMethod(METHOD), definition = getSceneDefinition(deepLakeId(1)), scene = sceneDocument(definition);
  const profile = definition.methodProfile, quality = profile?.methodId === METHOD ? profile.quality : "balanced";
  const values = resolveMethodValues(method, quality, { ...method.appDefaults, ...(profile?.methodId === METHOD ? profile.overrides : {}), engine: "brick" });
  await withUniformDevice("deep lake 1x", async device => {
    const s = await method.createSolverAsync!(device, scene, quality, values, undefined, () => {}) as BrickNBFlipSolver;
    try {
      await s.waitForSimulationReady?.();
      s.setPresentationEnabled?.(false);
      const dt = 1 / 60;
      for (let k = 1; k <= 120; k++) {
        while (!s.advanceTo(k * dt + 1e-12, [])) {
          if (s.info.simulationFailure) throw new Error(s.info.simulationFailure.message);
          await new Promise<void>(r => setImmediate(r));
        }
      }
      const e = s.brickEngine;
      await e.fence(); await e.assertHealthy();
      const h = await e.read("set", 0, 256);
      assert.equal(h[H.FAIL], 0);
      console.log(`deep lake 1x step 120: F ${h[H.LIVE_F]} C ${h[H.LIVE_C]} C_ACT ${h[H.LIST_COUNT + 18]} particles ${Math.max(h[H.PCOUNT0]!, h[H.PCOUNT1]!)}`);
      assert.ok(h[H.LIVE_F]! > 0, "the splash holds fine bricks at step 120");
      assert.ok(h[H.LIVE_C]! >= 7 * 64, "every page of the plan's seven layers is live");
    } finally { s.destroy(); }
  });
});
