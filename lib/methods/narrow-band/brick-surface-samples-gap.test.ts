import test from "node:test";
import assert from "node:assert/strict";
import "../index";
import { getMethod } from "../../core/method-registry";
import { resolveMethodValues } from "../../core/method-contract";
import { createHighResolutionDamBreakScene } from "../../core/scenes";
import { nbEngineChoice } from "./brick-method";

// Surface particles "64" is a uniform-engine setting the brick kernels do not implement: "auto" must run such a
// scene on the uniform engine (a gap naming it), not pick brick and halt at creation. The default stays brick.
test("surfaceSamples 64: auto falls back to the uniform engine, naming the gap; 8 stays brick", () => {
  const method = getMethod("uniform-narrow-band-flip"), scene = createHighResolutionDamBreakScene();
  assert.equal(nbEngineChoice(scene, resolveMethodValues(method, "balanced", {})).ran, "brick");
  const choice = nbEngineChoice(scene, resolveMethodValues(method, "balanced", { surfaceSamples: "64" }));
  assert.equal(choice.ran, "uniform");
  assert.match(choice.gap ?? "", /surfaceSamples "64"/);
  assert.deepEqual(nbEngineChoice(scene, resolveMethodValues(method, "balanced", { surfaceSamples: "64", engine: "brick" })), { requested: "brick", ran: "brick" });
});
