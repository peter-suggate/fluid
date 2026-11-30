// The catalog's brick scenes build their pipelines (compile only: the solver is created, no step runs).
//
// 2026-12-01: every scene with surface tension (18 of the catalog: the water boxes, the garden hose and pond, the
// Bridson cloth scenes, the cloth analytics, brick-quad-dam-break) failed to start. uTransfer's capillary kick was
// inlined into each of its unrolled face loops' iterations, and the Metal compiler service exceeded its memory limit
// compiling it (llvm::CloneBasicBlock under "exceeded mem limit: ActiveSoft 500 MB"), so createComputePipelineAsync
// rejected and the scene never started. The kick is now its own kernel (uCapillary, velocity-kernels.wgsl.ts);
// brick-kernel-expansion.test.ts holds that shape on the CPU, and this runs the compiler.
//
// A kernel's compiled size follows its text's structure (the physics and layout switches: surface tension, viscosity,
// APIC, statics, bodies, sources, an open top or sides, detail), not its baked sizes, so by default one scene of each
// distinct switch set compiles (the first in catalog order). NB_CATALOG_COMPILE=all compiles every catalog scene the
// brick engine runs; NB_CATALOG_COMPILE=<id>,<id> those scenes. GPU only.
import assert from "node:assert/strict";
import test from "node:test";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { getMethod } from "../../core/method-registry";
import type { GPUQuality } from "../../core/gpu-quality";
import { resolveMethodValues } from "../../core/method-contract";
import { sceneDocument } from "../../core/scene-definition";
import { SCENE_CATALOG } from "../../core/scenes";
import { requiredFluidDeviceLimits } from "../../core/webgpu-device-limits";
import { managedGPUDevice } from "../../core/gpu-compilation-manager";
import { createProcessRetainedDawnGPU } from "../../harness/node-dawn-provider";
import { brickEngineGaps } from "./brick-method";
import { brickSceneSetup } from "./brick-scene";
import type { BrickNBFlipSolver } from "./brick-solver";
import "../index";

const GPU = { skip: !process.env.WEBGPU_NODE_MODULE };
const METHOD = "uniform-narrow-band-flip";

/** The catalog scenes the brick engine runs, with the switch set that shapes their kernels' text. */
function brickCatalog() {
  const method = getMethod(METHOD), out: { id: string; signature: string; scene: ReturnType<typeof sceneDocument>; quality: GPUQuality; values: ReturnType<typeof resolveMethodValues> }[] = [];
  for (const definition of SCENE_CATALOG) {
    let scene: ReturnType<typeof sceneDocument>;
    try { scene = sceneDocument(definition); } catch { continue; }
    const profile = definition.methodProfile, quality = profile?.methodId === METHOD ? profile.quality : "balanced";
    const values = resolveMethodValues(method, quality, { ...method.appDefaults, ...(profile?.methodId === METHOD ? profile.overrides : {}), engine: "brick" });
    if (brickEngineGaps(scene, values).length) continue;
    const s = brickSceneSetup(scene, values).setup!;
    const signature = JSON.stringify({
      tension: s.surfaceTension_N_m > 0, viscous: s.viscosity_Pa_s > 0, apic: values.particleTransfer, bodies: (scene.rigidBodies?.length ?? 0) > 0,
      statics: s.staticMask ? (s.staticsDeferred ? "deferred" : s.terrain ? "terrain" : s.boundary ? "boundary" : "mask") : "none",
      sources: s.sources !== undefined, openTop: s.openTop === true, openSides: s.openSides === true, padded: s.box !== undefined,
      detail: values.detailPolicy,
    });
    out.push({ id: definition.id, signature, scene, quality, values });
  }
  return out;
}

test("brick catalog compile (GPU): every brick scene's pipelines build (one scene a kernel switch set; NB_CATALOG_COMPILE=all for all)", GPU, async t => {
  const all = brickCatalog(), pick = process.env.NB_CATALOG_COMPILE;
  const seen = new Set<string>();
  const scenes = pick === "all" ? all : pick ? all.filter(s => pick.split(",").includes(s.id)) : all.filter(s => !seen.has(s.signature) && seen.add(s.signature));
  assert.ok(scenes.length > 0, "the catalog holds brick scenes");
  const dawn = await import(pathToFileURL(process.env.WEBGPU_NODE_MODULE ?? resolve("node_modules/webgpu/index.js")).href);
  Object.assign(globalThis, dawn.globals);
  const adapter = await createProcessRetainedDawnGPU(dawn, ["backend=metal"]).requestAdapter();
  assert.ok(adapter, "a Metal adapter");
  const raw = await adapter.requestDevice({ requiredFeatures: (["subgroups", "float32-filterable", "timestamp-query"] as GPUFeatureName[]).filter(f => adapter.features.has(f)), requiredLimits: requiredFluidDeviceLimits(adapter.limits) });
  const device = managedGPUDevice(raw, { requireWorkerRealm: false }), method = getMethod(METHOD), failed: string[] = [];
  try {
    for (const { id, scene, quality, values } of scenes) {
      const t0 = performance.now();
      try {
        const s = await method.createSolverAsync!(device, scene, quality, values, undefined, () => {}) as BrickNBFlipSolver;
        try {
          await s.waitForSimulationReady?.();
          if (s.info.simulationFailure) throw new Error(s.info.simulationFailure.message);
          const slow = Object.entries(s.brickEngine.compileMs).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([k, ms]) => `${k} ${(ms / 1000).toFixed(1)} s`);
          t.diagnostic(`${id}: built in ${((performance.now() - t0) / 1000).toFixed(1)} s; slowest ${slow.join(", ")}`);
        } finally { s.destroy(); }
      } catch (e) { failed.push(`${id}: ${(e as Error).message.slice(0, 240)}`); }
    }
  } finally { raw.destroy(); }
  assert.deepEqual(failed, [], `${failed.length} of ${scenes.length} scenes did not build their pipelines`);
});
