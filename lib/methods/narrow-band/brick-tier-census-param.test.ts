import test from "node:test";
import assert from "node:assert/strict";
import "../index";
import { getMethod } from "../../core/method-registry";
import { methodConfigurationImpact, } from "../../core/method-lifecycle";
import { resolveMethodValues } from "../../core/method-contract";
import { createHighResolutionDamBreakScene } from "../../core/scenes";
import { brickSceneSetup } from "./brick-scene";
import { withTierCensus } from "./brick-method";

// The Tune card's Tier census: the method keeps the choice (its normalizer drops unknown keys), a change
// rebuilds the solver, and the brick setup the solver is built from carries it over the scene's own census.
test("tier census param: kept by the normalizer, rebuilds, reaches the brick setup", () => {
  const method = getMethod("uniform-narrow-band-flip");
  assert.equal(resolveMethodValues(method, "balanced", {}).tierCensus, "scene");
  for (const choice of ["default", "splash", "splashFast"] as const) {
    const values = resolveMethodValues(method, "balanced", { tierCensus: choice });
    assert.equal(values.tierCensus, choice);
    assert.equal(methodConfigurationImpact(method, "balanced", {}, { tierCensus: choice }), "rebuild");
    const { setup } = brickSceneSetup(withTierCensus(createHighResolutionDamBreakScene(), values.tierCensus), values);
    assert.equal(setup?.tierCensus, choice === "default" ? undefined : choice);
  }
  const scene = createHighResolutionDamBreakScene();
  assert.equal(withTierCensus(scene, "scene"), scene);
});
