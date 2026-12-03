/**
 * dam-break-coarse-detail-32 (and the unlisted 64³ core, scenes.ts createDamBreakCoarseDetailScene): high-resolution-dam-break's tank and
 * column on a coarse core with the h/4 detail engine for the splash. On the CPU:
 * - the physical dam is the high-resolution one's (tank, fill, inviscid, particle band), only the core cell differs;
 * - the scene validates and runs on the brick engine, its detail engine builds (no gap) at h/4 on the core's 4h tiles,
 *   so the 32³ core's detail cell is high-resolution-dam-break's own 6.25 mm and the 64³ core's half of it;
 * - the core's pools are its lattice's bricks and pages (no run can take more), the fine engine's its budget's.
 */
import assert from "node:assert/strict";
import test from "node:test";
import { getMethod } from "../../core/method-registry";
import { resolveMethodValues } from "../../core/method-contract";
import { sceneDocument } from "../../core/scene-definition";
import { createDamBreakCoarseDetailScene, getSceneDefinition } from "../../core/scenes";
import { validateScene } from "../../core/model";
import { sceneLatticeDimensions } from "../../core/scene-lattice-dimensions";
import { brickSceneSetup } from "./brick-scene";
import { brickDetailPools, brickDetailSpecs } from "./brick-detail";
import "../index";

const METHOD = "uniform-narrow-band-flip";

test("the coarse-core dam: the high-resolution dam's physics on a 32³ or 64³ core, the splash at h/4", () => {
  const method = getMethod(METHOD), values = resolveMethodValues(method, "balanced", { ...method.appDefaults, engine: "brick" });
  const hr = sceneDocument(getSceneDefinition("high-resolution-dam-break"));
  for (const [core, budget, detail_m] of [[32, 256, 0.00625], [64, 512, 0.003125]] as const) {
    // The catalog lists the 32³ core; the 64³ one (fine REACH at the lid, t ~ 2 s) is the builder's alone.
    const scene = core === 32 ? sceneDocument(getSceneDefinition(`dam-break-coarse-detail-${core}`)) : createDamBreakCoarseDetailScene(core);
    assert.deepEqual(validateScene(scene), [], `${core}: the scene validates`);
    assert.deepEqual(sceneLatticeDimensions(scene), [core, core, core]);
    assert.deepEqual(scene.container, hr.container, "the high-resolution dam's tank and column");
    assert.equal(scene.fluid.dynamicViscosity_Pa_s, 0);
    assert.equal(scene.fluid.surfaceTension_N_m, hr.fluid.surfaceTension_N_m);
    assert.deepEqual(scene.fluid.brickTiers, hr.fluid.brickTiers);
    assert.equal(scene.fluid.tiers?.particlesPerFineCell, hr.fluid.tiers?.particlesPerFineCell);
    assert.deepEqual(scene.fluid.automaticDetail, { factor: 4, budget });
    const { setup, gaps } = brickSceneSetup(scene, values);
    assert.deepEqual(gaps, [], `${core}: the brick engine runs it`);
    const bricks = (core / 8 + 1) ** 3, pages = (core / 32 + 1) ** 3;
    assert.equal(setup!.capacities.f, bricks, "f: the core lattice's bricks");
    assert.equal(setup!.capacities.c, pages, "c: the core lattice's pages");
    const [spec, ...more] = brickDetailSpecs(scene, setup!, values);
    assert.equal(more.length, 0);
    assert.ok(spec, `${core}: one detail engine`);
    assert.ok(Math.abs(spec.setup.h_m - detail_m) < 1e-12, `${core}: detail cell ${detail_m} m`);
    assert.deepEqual(spec.layout.tiles, [core / 4, core / 4, core / 4], "the mask: the core's 4h tiles");
    assert.equal(spec.layout.budget, budget);
    assert.equal(spec.setup.capacities.f, brickDetailPools(spec.layout, 0).f, "the fine pools follow the budget");
    assert.equal(spec.bodies, false);
  }
});
