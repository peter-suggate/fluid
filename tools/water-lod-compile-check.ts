/** Cold Metal compile time of the water surface LOD's pipelines, failing past a bound.
 *
 * The LOD's kernels inline the field reads (brickPhiAt) and crossing() at each call site; with several sites in one
 * loop-heavy kernel the Metal compile ran for minutes on a cold cache (4ac8b172's polygoniseTransitionMain) while the
 * gates passed on the runner's warm per-slot cache. This compiles each entry point alone in a fresh Metal shader cache
 * of its own (FLUID_METAL_SHADER_CACHE, unless given) and exits 1 when one fails or takes over --bound seconds.
 * Run it whenever these kernels change (a GPU job: tools/gpu/fluid-gpu-run.sh check).
 *
 * WEBGPU_NODE_MODULE=$PWD/node_modules/webgpu/index.js tools/gpu/fluid-gpu-run.sh check \
 *   node --import tsx tools/water-lod-compile-check.ts [--bound=20] [--entry=<regex>] */
import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const options = process.argv.slice(2);
const option = (key: string) => options.find(a => a.startsWith(`--${key}=`))?.slice(key.length + 3);
for (const a of options) assert.ok(/^--(?:bound|entry)=.+$/.test(a), `Unknown option: ${a}`);
const bound_s = Number(option("bound") ?? 20), entryFilter = new RegExp(option("entry") ?? "");
process.env.FLUID_METAL_SHADER_CACHE ??= mkdtempSync(join(tmpdir(), "fluid-lod-compile-"));

const { requiredFluidDeviceLimits } = await import("../lib/core/webgpu-device-limits");
const { createProcessRetainedDawnGPU, nodeDawnOptions } = await import("../lib/harness/node-dawn-provider");
const { surfaceExtractionShader } = await import("../lib/core/webgpu-water-pipeline");
/** The extraction module's entry points that carry the surface LOD (the h scan's too: it skips the LOD's blocks). */
const entries = ["extractBlocksMain", "extractCoarseMain", "extractCapMain", "polygoniseMain", "polygoniseCoarseMain", "polygoniseTransitionMain", "polygoniseCapMain", "polygoniseCapSerialMain"].filter(e => entryFilter.test(e));
for (const e of entries) assert.ok(new RegExp(`fn ${e}\\(`).test(surfaceExtractionShader), `The extraction module has no entry point ${e}`);

const dawn = await import(pathToFileURL(process.env.WEBGPU_NODE_MODULE ?? resolve("node_modules/webgpu/index.js")).href);
Object.assign(globalThis, dawn.globals);
const gpu = createProcessRetainedDawnGPU(dawn, nodeDawnOptions(["backend=metal"]));
const adapter = await gpu.requestAdapter(); assert.ok(adapter);
const device: GPUDevice = await adapter.requestDevice({ requiredFeatures: [...(["subgroups", "float32-filterable"] as const).filter(f => adapter.features.has(f))],
  requiredLimits: requiredFluidDeviceLimits(adapter.limits) });
const module = device.createShaderModule({ code: surfaceExtractionShader, label: "water surface extraction" });
for (const m of (await module.getCompilationInfo()).messages) if (m.type === "error") assert.fail(`${m.lineNum}: ${m.message}`);
let failed = false;
for (const entryPoint of entries) {
  const start = performance.now();
  let error = "";
  // A compile past the bound may run for minutes: fail at the bound rather than wait for it.
  const watchdog = setTimeout(() => { console.log(JSON.stringify({ entryPoint, seconds: `> ${bound_s}`, bound_s, ok: false })); process.exit(1); }, bound_s * 1000);
  try { await device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint } }); } catch (e) { error = String((e as Error).message ?? e); }
  clearTimeout(watchdog);
  const seconds = (performance.now() - start) / 1000, over = seconds > bound_s;
  failed ||= over || error !== "";
  console.log(JSON.stringify({ entryPoint, seconds: Number(seconds.toFixed(2)), bound_s, ok: !over && !error, ...(error ? { error } : {}) }));
}
device.destroy();
process.exit(failed ? 1 : 0);
