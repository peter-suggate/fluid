/**
 * An interactive scene's first fluid step compiles nothing.
 *
 * Play opens once the solver reports ready, so a pipeline that the first step compiles is a hitch the player sees:
 * the games' liquid-volume sensors built their probe in the first step that asked for one, which held Canal Digger 1's
 * first step for 0.2-1 s after play had opened. Requires a GPU (WEBGPU_NODE_MODULE).
 */
import "../lib/methods";
import assert from "node:assert/strict";
import test from "node:test";
import { validateScene } from "../lib/core/model";
import { createEmptyScene } from "../lib/core/empty-scene";
import { gameEntity, volumeSensorKind } from "../lib/games/kit";

test("a brick solver built for an interactive scene steps its sensors without compiling", { skip: !process.env.WEBGPU_NODE_MODULE }, async () => {
  const { withUniformDevice } = await import("./helpers/uniform-geometric");
  const { getMethod } = await import("../lib/core/method-registry");
  const { resolveMethodValues } = await import("../lib/core/method-contract");
  const { interactionScene } = await import("../lib/interaction/adapters/scene");
  const { fluidExecutionDeviceFeatures } = await import("../lib/core/gpu-startup");
  const scene = createEmptyScene({ sceneId: "first-step-probe", extents_m: { x: 1, y: 0.6, z: 0.6 }, finestCellSize_m: 0.05 });
  scene.scenery = undefined; scene.systems = { ...scene.systems, fluid: true };
  scene.container.fillFraction = 0.2; scene.fluid.initialCondition = "tank-fill"; scene.fluid.surfaceTension_N_m = 0;
  scene.numerics.fixedDt_s = scene.numerics.maxDt_s = 1 / 60;
  scene.interaction = { schemaVersion: 1, connections: [], entities: [gameEntity(volumeSensorKind, "tank", { x: 0, y: 0.3, z: 0 }, { width: 1, height: 0.6, depth: 0.6 })] };
  assert.deepEqual(validateScene(scene), []);
  const method = getMethod("uniform-narrow-band-flip");
  const values = resolveMethodValues(method, "balanced", { ...method.appDefaults, engine: "brick", timeStep: "scene", rigidCoupling: "on" });
  const dt = 1 / 60, compiled: string[] = [], volumes: number[] = [];
  await withUniformDevice("interactive first step", async device => {
    const solver = await method.createSolverAsync!(device, interactionScene(scene), "balanced", values, undefined, () => {});
    const prototype = Object.getPrototypeOf(device) as Record<string, unknown>;
    const names = ["createShaderModule", "createComputePipeline", "createComputePipelineAsync", "createRenderPipeline", "createRenderPipelineAsync"];
    const originals = names.map(name => prototype[name] as (...args: unknown[]) => unknown);
    try {
      await solver.waitForSimulationReady?.();
      names.forEach((name, index) => { prototype[name] = function (this: GPUDevice, ...args: unknown[]) {
        compiled.push(`${name} ${(args[0] as { label?: string } | undefined)?.label ?? "?"}`); return originals[index]!.apply(this, args); }; });
      for (let k = 1; k <= 3; k++) {
        const result = await solver.advanceExternalRigidStep!({ generation: 1, tick: k, solidRevision: 0, time_s: k * dt, dt_s: dt, bodies: [],
          volumeProbes: [{ id: "tank", min_m: { x: -0.5, y: 0, z: -0.3 }, max_m: { x: 0.5, y: 0.6, z: 0.3 } }] });
        assert.equal(solver.info.simulationFailure, undefined);
        volumes.push((result as { volumes: Record<string, number> }).volumes.tank!);
      }
    } finally {
      names.forEach((name, index) => { prototype[name] = originals[index]; });
      solver.destroy();
    }
  }, fluidExecutionDeviceFeatures({ has: () => true }));
  assert.deepEqual(compiled, [], "the steps after ready compile no shader or pipeline");
  // A fifth of a 1 x 0.6 x 0.6 m tank: 72 L, as the presentation measures it.
  const filled = 0.2 * 1 * 0.6 * 0.6;
  for (const volume of volumes) assert.ok(Math.abs(volume - filled) < 0.25 * filled, `the sensor measures the tank (${(volume * 1e3).toFixed(1)} L of ${(filled * 1e3).toFixed(1)})`);
});
