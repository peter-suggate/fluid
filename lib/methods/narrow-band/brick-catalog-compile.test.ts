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
// APIC, statics, bodies, sources, an open top or sides, padding, detail), not its baked sizes. By default one scene a
// switch value compiles: walking the catalog in order, a scene compiles when its document holds a switch value no
// compiled scene has yet (sceneSwitches, read from the document, so only those scenes pay the brick setup). Every
// value is then compiled at least once, in a few scenes and a few minutes; the full catalog held the GPU lock for
// 29 minutes (46 switch sets of 30 s each, after 7 minutes of setups; lane W2, 2026-12-01). NB_CATALOG_COMPILE=all
// compiles every catalog scene the brick engine runs; NB_CATALOG_COMPILE=<id>,<id> those scenes. GPU only.
import assert from "node:assert/strict";
import test from "node:test";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { getMethod } from "../../core/method-registry";
import type { GPUQuality } from "../../core/gpu-quality";
import { resolveMethodValues } from "../../core/method-contract";
import { sceneDocument } from "../../core/scene-definition";
import { SCENE_CATALOG } from "../../core/scenes";
import { sceneLatticeDimensions } from "../../core/scene-lattice-dimensions";
import { sceneHasTerrain } from "../../core/terrain";
import { requiredFluidDeviceLimits } from "../../core/webgpu-device-limits";
import { managedGPUDevice } from "../../core/gpu-compilation-manager";
import { createProcessRetainedDawnGPU } from "../../harness/node-dawn-provider";
import { brickEngineGaps } from "./brick-method";
import type { BrickNBFlipSolver } from "./brick-solver";
import "../index";

const GPU = { skip: !process.env.WEBGPU_NODE_MODULE };
const METHOD = "uniform-narrow-band-flip";

type CatalogScene = { id: string; scene: ReturnType<typeof sceneDocument>; quality: GPUQuality; values: ReturnType<typeof resolveMethodValues> };

/** A scene's kernel switches, as "name=value", from its document and method values alone (no brick setup). */
function sceneSwitches(scene: ReturnType<typeof sceneDocument>, values: Readonly<Record<string, unknown>>): string[] {
  const f = scene.fluid, c = scene.container, cells = sceneLatticeDimensions(scene);
  const boundary = scene.solidBoundary !== undefined && scene.solidBoundary.collision !== "voxels";
  return Object.entries({
    tension: (f.surfaceTension_N_m ?? 0) > 0, viscous: (f.dynamicViscosity_Pa_s ?? 0) > 0, apic: values.particleTransfer, detail: values.detailPolicy,
    bodies: (scene.rigidBodies?.length ?? 0) > 0, sources: (f.scheduledDrops?.length ?? 0) > 0 || f.inflow !== undefined,
    top: c.top, openWorld: c.walls === "none", terrain: sceneHasTerrain(scene), boundary, voxels: (scene.solidVoxels?.length ?? 0) > 0 && !boundary,
    padded: cells.some(n => n % 32 !== 0),
  }).map(([k, v]) => `${k}=${String(v)}`);
}

/** The catalog scenes the brick engine runs: every one (`all`), those named, or by default the first in catalog order
 * to hold each switch value (sceneSwitches). */
function brickCatalog(pick: string | undefined): CatalogScene[] {
  const method = getMethod(METHOD), out: CatalogScene[] = [], seen = new Set<string>(), named = pick && pick !== "all" ? new Set(pick.split(",")) : undefined;
  for (const definition of SCENE_CATALOG) {
    if (named && !named.has(definition.id)) continue;
    let scene: ReturnType<typeof sceneDocument>;
    try { scene = sceneDocument(definition); } catch { continue; }
    const profile = definition.methodProfile, quality = profile?.methodId === METHOD ? profile.quality : "balanced";
    const values = resolveMethodValues(method, quality, { ...method.appDefaults, ...(profile?.methodId === METHOD ? profile.overrides : {}), engine: "brick" });
    const switches = sceneSwitches(scene, values);
    if (!pick && switches.every(v => seen.has(v))) continue;
    if (brickEngineGaps(scene, values).length) continue;
    switches.forEach(v => seen.add(v));
    out.push({ id: definition.id, scene, quality, values });
  }
  return out;
}

test("brick catalog compile (GPU): the brick scenes' pipelines build (one scene a kernel switch value; NB_CATALOG_COMPILE=all for all)", GPU, async t => {
  const scenes = brickCatalog(process.env.NB_CATALOG_COMPILE);
  assert.ok(scenes.length > 0, "the catalog holds brick scenes");
  t.diagnostic(`compiling ${scenes.length} scenes: ${scenes.map(s => s.id).join(", ")}`);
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
