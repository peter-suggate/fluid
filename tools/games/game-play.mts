/**
 * Lane G: play a game scene headless through the production renderer and the interaction host, as the app does:
 * SceneInteractionHost -> renderer.advanceInteractionFluid (the brick engine's external rigid step), host capabilities
 * bound with interactionCapabilityBindings (solid edits through renderer.acceptLiveSolidEdit, the inflow as a runtime
 * control), a scripted player (possess, pointer, actions), FluidLabRenderer.draw every tick. Reports per-frame wall
 * time (step + draw, fenced), the HUD, sensor volumes, body states and brick pool peaks; writes PNGs at chosen ticks.
 *
 *   SCENE=canal-digger-1 PLAN=canal1 TICKS=1500 SHOTS=600,1400 OUT=~/code/me/fluid-scratch/games/canal-digger \
 *     node --import tsx tools/games/game-play.mts
 *
 * R is the source tree played (default: the repo this file is in; point it at a `git archive` snapshot to play a fixed
 * revision). PLANS_MODULE is a path (default ./plans.mts beside this file). Outputs go to OUT, by default
 * ~/code/me/fluid-scratch/games/<scene>: the harness lives in the repo, scratch holds outputs only.
 * FLUID_WEBGPU_DAWN_FEATURES (e.g. use_user_defined_labels_in_backend) is passed to Dawn, for xctrace captures.
 */
import assert from "node:assert/strict";
import { mkdirSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { deflateSync } from "node:zlib";
const R = (process.env.R ?? fileURLToPath(new URL("../../", import.meta.url))).replace(/\/?$/, "/");
// PROFILE_TICKS=360,361: a CPU profile of the host's advance on those ticks (host-t<tick>.cpuprofile; 50 us sampling;
// the profiler's own stop costs ~110 ms, booked to the next row's host).
const { Session } = await import("node:inspector");
const inspector = new Session(); inspector.connect();
const profileTicks = new Set((process.env.PROFILE_TICKS ?? "").split(",").filter(Boolean).map(Number));
if (profileTicks.size) await new Promise<void>((ok, no) => inspector.post("Profiler.enable", (e: any) => e ? no(e) : inspector.post("Profiler.setSamplingInterval", { interval: 50 }, (e2: any) => e2 ? no(e2) : ok())));
await import(R + "lib/methods/index.ts");
const { FluidLabRenderer } = await import(R + "lib/core/webgpu-renderer.ts");
const { managedGPUDevice } = await import(R + "lib/core/gpu-compilation-manager.ts");
const { defaultCamera, markSceneRevision } = await import(R + "lib/core/model.ts");
const { getSceneDefinition, getScenePreset } = await import(R + "lib/core/scenes.ts");
const { sceneDocument } = await import(R + "lib/core/scene-definition.ts");
const { getMethod } = await import(R + "lib/core/method-registry.ts");
const { resolveMethodValues } = await import(R + "lib/core/method-contract.ts");
const { createProcessRetainedDawnGPU, paceDawnEventPolling } = await import(R + "lib/harness/node-dawn-provider.ts");
const { DEFAULT_SVO_LIGHTING_OPTIONS } = await import(R + "lib/svo/pipeline/svo-render-options.ts");
const { sceneRenderTuning } = await import(R + "lib/core/scene-render-profile.ts");
const { SceneInteractionHost } = await import(R + "lib/interaction/runtime/host.ts");
const { fluidStepResult } = await import(R + "lib/interaction/runtime/physics.ts");
const { interactionCapabilityBindings } = await import(R + "lib/core/simulation/interaction-capabilities.ts");
const { gameHudState } = await import(R + "lib/games/kit/index.ts");
const { PLANS } = await import(process.env.PLANS_MODULE ? pathToFileURL(resolve(process.env.PLANS_MODULE)).href : "./plans.mts");
// PASS_TRACE=1: the renderer's own sampled pass timestamps (one frame in twelve, encoder breaks on those frames only),
// folded to its render-frame stages; the report adds per-stage medians over the sampled frames (passTrace).
const { usePerformanceInstrumentationStore } = await import(R + "lib/core/stores/performance-instrumentation-store.ts");
const passTraces: { tick: number; span: number; total: number; phases: Record<string, number> }[] = [];
// PHYS_TRACE=1: the brick engine's sampled steps (hardware timestamps per phase seam, ~10 per second; a sampled step
// splits its parts into one compute pass per phase, so it runs a little slower than a plain one). PHYSTRACE line.
const physTraces: { total: number; phases: Record<string, number> }[] = [];
let physTraceSeen: unknown;
const pressureIterations = new Map<number, number>();

const sceneId = process.env.SCENE ?? "canal-digger-1", planName = process.env.PLAN ?? "none";
const ticks = Number(process.env.TICKS ?? 600), width = Number(process.env.W ?? 1200), height = Number(process.env.H ?? 720);
const shots = new Set((process.env.SHOTS ?? "").split(",").filter(Boolean).map(Number));
const outDir = resolve((process.env.OUT ?? `${process.env.HOME}/code/me/fluid-scratch/games/${sceneId}`).replace(/^~/, process.env.HOME!));
const drawEvery = Number(process.env.DRAW_EVERY ?? 1);
mkdirSync(outDir, { recursive: true });
if (typeof globalThis.requestAnimationFrame !== "function") {
  let next = 1;
  globalThis.requestAnimationFrame = callback => { const id = next++; setTimeout(() => callback(performance.now()), 0); return id; };
  globalThis.cancelAnimationFrame = () => undefined;
}
function writeBgraPng(path: string, pixels: Uint8Array, bytesPerRow: number): void {
  const crc = (bytes: Uint8Array) => { let v = 0xffffffff; for (const b of bytes) { v ^= b; for (let k = 0; k < 8; k++) v = (v >>> 1) ^ (v & 1 ? 0xedb88320 : 0); } return (v ^ 0xffffffff) >>> 0; };
  const chunk = (type: string, body: Uint8Array) => { const r = Buffer.alloc(body.length + 12); r.writeUInt32BE(body.length, 0); r.write(type, 4, "ascii"); r.set(body, 8); r.writeUInt32BE(crc(r.subarray(4, -4)), r.length - 4); return r; };
  const lines = Buffer.alloc(height * (width * 3 + 1));
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) { const s = y * bytesPerRow + x * 4, d = y * (width * 3 + 1) + 1 + x * 3; lines[d] = pixels[s + 2]!; lines[d + 1] = pixels[s + 1]!; lines[d + 2] = pixels[s]!; }
  const header = Buffer.alloc(13); header.writeUInt32BE(width, 0); header.writeUInt32BE(height, 4); header[8] = 8; header[9] = 2;
  writeFileSync(path, Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk("IHDR", header), chunk("IDAT", deflateSync(lines)), chunk("IEND", new Uint8Array())]));
}

const definition = getSceneDefinition(sceneId), preset = getScenePreset(sceneId);
const profile: any = definition.methodProfile ?? { methodId: "uniform-narrow-band-flip", quality: "balanced", overrides: {} };
const method = getMethod(profile.methodId), values = resolveMethodValues(method, profile.quality, { ...method.appDefaults, ...profile.overrides });
let scene = markSceneRevision(structuredClone(sceneDocument(definition)));
// PROBE_ROUND=1: a catalog scene with no interaction (a probe outside the games, e.g. hose-tank) gets one inert round
// (win "survive", an hour), so the brick engine's interactive step (external body authority) can play it. Nothing else
// in the scene changes; its authored inflow runs ungated.
if (process.env.PROBE_ROUND && !scene.interaction?.entities.length) {
  const { gameDocument, gameEntity } = await import(R + "lib/games/kit/document.ts") as typeof import("../../lib/games/kit/document");
  const { roundKind } = await import(R + "lib/games/kit/round.ts") as typeof import("../../lib/games/kit/round");
  scene = markSceneRevision({ ...scene, interaction: gameDocument([gameEntity(roundKind, "round", { x: 0, y: 0, z: 0 }, { title: "Probe", durationS: 3600, win: "survive" })], () => undefined) });
}
// Node has no page origin: serve the renderer's "/assets/..." fetches from the checkout's public/ (as the dev server does).
{ const { readFile } = await import("node:fs/promises"); const realFetch = globalThis.fetch;
  globalThis.fetch = (async (input: any, init?: any) => { const u = typeof input === "string" ? input : input?.url;
    if (typeof u === "string" && u.startsWith("/")) { try { return new Response(await readFile(resolve(R, "public" + u.split("?")[0]))); } catch { return new Response(null, { status: 404 }); } }
    return realFetch(input, init); }) as typeof fetch; }
await (await import(R + "tools/blender/register-assets.ts")).registerSceneMeshAssets(scene);
const errors: string[] = [];
// KTIMER=from:to: every compute dispatch on those ticks timed on the GPU (tools/gpu-kernel-timer.ts), one ktimer.json
// entry a tick (sum, dispatches, ms by label). Splitting serialises the passes: compare ticks, not wall time.
let ktimer: any; const ktRange = (process.env.KTIMER ?? "").split(":").map(Number); const ktLog: any[] = [];
let device: GPUDevice | undefined, swap: GPUTexture | undefined, failure: string | undefined, effective: any;
paceDawnEventPolling();
const dawn = await import(pathToFileURL(resolve(R, "node_modules/webgpu/index.js")).href); Object.assign(globalThis, dawn.globals);
const gpu = createProcessRetainedDawnGPU(dawn, ["backend=metal", ...(process.env.FLUID_WEBGPU_DAWN_FEATURES ? [`enable-dawn-features=${process.env.FLUID_WEBGPU_DAWN_FEATURES}`] : [])]), adapter = await gpu.requestAdapter(); assert.ok(adapter);
// QUEUELOG=1: the queue's order per tick (command buffers as their pass labels, writeBuffer target/size, mapAsync
// target) for serial-vs-pipelined comparison. Labels only: dispatch sizes are data and may legitimately vary.
const queueLog: string[][] = []; let queueTick = -1;
if (process.env.QUEUELOG) {
  const g = globalThis as any, passes = new WeakMap<object, string[]>(), buffers = new WeakMap<object, string[]>();
  const log = (e: string) => { (queueLog[queueTick + 1] ??= []).push(e); };
  // A render pass's label carries "[ind N]" for its N indirect draws (bundles' included): Dawn validates a pass's
  // indirect draws with a compute pass of its own, encoded at submit.
  // "val V": the pass's distinct (indirect buffer, draw type) pairs, Dawn's validation passes (one WriteBuffer and one
  // compute pass each; IndirectDrawMetadata's IndexedIndirectConfig key), with each buffer's label.
  const inds = new WeakMap<object, { list: string[]; at: number; n: number; keys: Map<object, Set<string>> }>(), bundleInds = new WeakMap<object, number>();
  const bundleKeys = new WeakMap<object, Map<object, Set<string>>>();
  const addKey = (m: Map<object, Set<string>>, buffer: object, k: string) => (m.get(buffer) ?? m.set(buffer, new Set()).get(buffer)!).add(k);
  for (const k of ["beginComputePass", "beginRenderPass"]) { const f = g.GPUCommandEncoder.prototype[k];
    g.GPUCommandEncoder.prototype[k] = function (d: any) { const list = passes.get(this) ?? passes.set(this, []).get(this)!; list.push(d?.label ?? "?"); const pass = f.call(this, d);
      if (k === "beginRenderPass") inds.set(pass, { list, at: list.length - 1, n: 0, keys: new Map() }); return pass; }; }
  for (const k of ["drawIndirect", "drawIndexedIndirect"]) {
    const f = g.GPURenderPassEncoder.prototype[k]; g.GPURenderPassEncoder.prototype[k] = function (...a: any[]) { const e = inds.get(this); if (e) { e.n++; addKey(e.keys, a[0], k); } return f.apply(this, a); };
    const fb = g.GPURenderBundleEncoder.prototype[k]; g.GPURenderBundleEncoder.prototype[k] = function (...a: any[]) {
      bundleInds.set(this, (bundleInds.get(this) ?? 0) + 1); addKey(bundleKeys.get(this) ?? bundleKeys.set(this, new Map()).get(this)!, a[0], k); return fb.apply(this, a); };
  }
  const bfin = g.GPURenderBundleEncoder.prototype.finish, bundleN = new WeakMap<object, number>();
  const bundleKeysOf = new WeakMap<object, Map<object, Set<string>>>();
  g.GPURenderBundleEncoder.prototype.finish = function (d: any) { const b = bfin.call(this, d); bundleN.set(b, bundleInds.get(this) ?? 0); bundleKeysOf.set(b, bundleKeys.get(this) ?? new Map()); return b; };
  const xb = g.GPURenderPassEncoder.prototype.executeBundles;
  g.GPURenderPassEncoder.prototype.executeBundles = function (bs: any[]) { const e = inds.get(this);
    if (e) for (const b of bs) { e.n += bundleN.get(b) ?? 0; for (const [buffer, ks] of bundleKeysOf.get(b) ?? []) for (const k of ks) addKey(e.keys, buffer, k); }
    return xb.call(this, bs); };
  const rend = g.GPURenderPassEncoder.prototype.end;
  g.GPURenderPassEncoder.prototype.end = function () { const e = inds.get(this);
    if (e?.n) { let v = 0; for (const ks of e.keys.values()) v += ks.size;
      e.list[e.at] += `[ind ${e.n}, val ${v}: ${[...e.keys].map(([b, ks]) => `${(b as any).label || "?"}${ks.size > 1 ? `x${ks.size}` : ""}`).join(" | ")}]`; }
    return rend.call(this); };
  for (const k of ["copyBufferToBuffer", "copyTextureToTexture", "copyBufferToTexture", "copyTextureToBuffer", "clearBuffer", "resolveQuerySet"]) { const f = g.GPUCommandEncoder.prototype[k];
    g.GPUCommandEncoder.prototype[k] = function (...a: any[]) { (passes.get(this) ?? passes.set(this, []).get(this)!).push(k); return f.apply(this, a); }; }
  const fin = g.GPUCommandEncoder.prototype.finish;
  g.GPUCommandEncoder.prototype.finish = function (d: any) { const cb = fin.call(this, d); buffers.set(cb, [this.label ?? "", ...(passes.get(this) ?? [])]); return cb; };
  const sub = g.GPUQueue.prototype.submit;
  g.GPUQueue.prototype.submit = function (cbs: any[]) { for (const cb of cbs) log("submit " + (buffers.get(cb) ?? ["?"]).join("|")); return sub.call(this, cbs); };
  const wb = g.GPUQueue.prototype.writeBuffer;
  g.GPUQueue.prototype.writeBuffer = function (b: any, o: number, data: any, ...r: any[]) { log(`write ${b.label} @${o}`); return wb.call(this, b, o, data, ...r); };
  const wt = g.GPUQueue.prototype.writeTexture;
  g.GPUQueue.prototype.writeTexture = function (t: any, ...r: any[]) { log(`writeTexture ${t.texture?.label}`); return wt.call(this, t, ...r); };
  const ma = g.GPUBuffer.prototype.mapAsync;
  g.GPUBuffer.prototype.mapAsync = function (...a: any[]) { log(`map ${this.label}`); return ma.apply(this, a); };
}
if (typeof navigator === "undefined") Object.defineProperty(globalThis, "navigator", { value: {}, configurable: true });
Object.defineProperty(navigator, "gpu", { configurable: true, value: {
  requestAdapter: async () => ({ features: adapter.features, limits: adapter.limits, info: adapter.info, requestDevice: async (d: GPUDeviceDescriptor) => {
    let dev = await adapter.requestDevice(d);
    if (process.env.KTIMER) { const { gpuKernelTimer } = await import(R + "tools/gpu-kernel-timer.ts"); ktimer = gpuKernelTimer(dev); dev = ktimer.device; }
    device = dev; managedGPUDevice(dev, { requireWorkerRealm: false });
    dev.addEventListener("uncapturederror", (e: any) => { e.preventDefault(); errors.push(e.error.message); console.error("GPU", e.error.message); });
    void dev.lost.then((info: GPUDeviceLostInfo) => { failure ??= `GPU lost: ${info.message}`; });
    return dev;
  } }), getPreferredCanvasFormat: () => "bgra8unorm" } });
const canvas = { width, height, getContext: (kind: string) => kind === "webgpu" ? {
  configure: () => { swap?.destroy(); swap = device!.createTexture({ size: [width, height], format: "bgra8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC }); },
  getCurrentTexture: () => swap!, unconfigure: () => {} } : null } as unknown as OffscreenCanvas;
const { sceneWithSolidStroke } = await import(R + 'lib/core/solid-world.ts');
const renderer = new FluidLabRenderer(canvas, (status: any) => { if (["unavailable", "lost", "blocked"].includes(status.state)) failure ??= status.label; }, () => {}, undefined, () => {}, (s: any) => { effective = s; });
const internals = renderer as any;
const camera = { ...defaultCamera, ...preset.camera, ...(process.env.CAMERA ? JSON.parse(process.env.CAMERA) : {}) };
let host: InstanceType<typeof SceneInteractionHost> | undefined, time_s = 0;
// SHOT_CAMERAS='{"name":{camera fields},...}': at each shot tick, the same state also drawn from each named camera (no
// step between; SHOT_SETTLE serial draws each, default 4, so temporal passes settle), as t<tick>-<name>.png.
const shotCameras = Object.entries(JSON.parse(process.env.SHOT_CAMERAS ?? "{}") as Record<string, object>);
let drawCamera = camera;
// SPLIT: per drawn tick, the scripted player, the host advance (of which the fluid step), the renderer's CPU encode,
// the wait for the GPU after the last submit (the render's GPU time: the step was already read back) and the yield.
let lastDraw = { cpu: 0, gpu: 0, yield: 0 };
const pipelined = process.env.PIPELINE === "1"; let serialDraw = true;
const split: { player: number; advance: number; step: number; cpu: number; gpu: number; yield: number; frame: number; period: number }[] = [];
let lastT0 = NaN, previousT0 = NaN;
// AHEAD=0: the renderer's surface extraction ahead (waterExtractionAhead) off for the run; AHEAD_AB=N: off and on in
// alternating N-tick blocks, the periods booked like SUBMIT_AB's (AHEAD_AB line). AHEAD_CHECK=1: at each shot tick, the
// frame and mesh as drawn against the same state extracted again inside the frame (AHEAD_CHECK line).
const aheadAB = Number(process.env.AHEAD_AB ?? 0), aheadPeriods = { on: [] as number[], off: [] as number[] };
if (process.env.AHEAD === "0") internals.waterExtractionAhead = false;
const submitAB = Number(process.env.SUBMIT_AB ?? 0), submitSeamsOn = internals.frameSubmitSeams, submitPeriods = { on: [] as number[], off: [] as number[] };
if (process.env.FRAME_SUBMIT_SEAMS === "none") internals.frameSubmitSeams = new Set();
// OVERLAY=motion|speed|fine|water: the particle layer composed over the frame at full opacity (whitewater pricing probe).
const gridOverlay = process.env.OVERLAY ? { axis: "z", position: 0, layers: { enabled: ["particles"], visible: true, opacity: { particles: Number(process.env.OVERLAY_OPACITY ?? 1) }, particles: process.env.OVERLAY } } : { axis: "off", position: 0 };
// MARKS=1: the CPU path from the fluid step's result to the render's first submit, per drawn tick (MARKS line at the end):
// fluid result -> advance returns (the host: Box3D, game logic), -> draw starts, -> the draw's first queue.submit.
const marks: { host: number; between: number; firstSubmit: number }[] = []; let drawStartAt = 0, lastDrawStart = 0, firstSubmitAt = 0;
let marksHooked = false;
const hookMarks = () => { if (marksHooked || process.env.MARKS !== "1") return; marksHooked = true;
  const q = device!.queue, submit = q.submit.bind(q); q.submit = (buffers: Iterable<GPUCommandBuffer>) => { if (!firstSubmitAt && drawStartAt) firstSubmitAt = performance.now(); return submit(buffers); }; };
const draw = async () => {
  if (failure) throw new Error(failure);
  hookMarks(); const drawStart = performance.now(); drawStartAt = lastDrawStart = drawStart; firstSubmitAt = 0;
  renderer.draw(time_s, scene, drawCamera, host?.currentBodies() ?? [], undefined,
    { methodId: method.id, quality: profile.quality, values, simulationEpoch: 0, inFlightDepth: 2 } as any,
    gridOverlay as any, preset.background, preset.presentationMode, "shaded", { ...DEFAULT_SVO_LIGHTING_OPTIONS } as any, undefined, { ...sceneRenderTuning(scene.renderProfile) } as any);
  const encoded = performance.now(); drawStartAt = 0;
  // PIPELINE=1 (the app's loop): the render is submitted, not awaited, so the next tick's step is queued behind it;
  // that step's own readback (Box3D needs it) is the only wait. No onSubmittedWorkDone, no setTimeout yield.
  if (pipelined && !serialDraw) { lastDraw = { cpu: encoded - drawStart, gpu: 0, yield: 0 }; if (errors.length) throw new Error(errors.join("\n")); return; }
  await device!.queue.onSubmittedWorkDone(); const done = performance.now(); await new Promise(r => setTimeout(r, 0));
  lastDraw = { cpu: encoded - drawStart, gpu: done - encoded, yield: performance.now() - done };
  if (errors.length) throw new Error(errors.join("\n"));
};
// GATE=t1,t2: at those ticks, after the normal frame (A, with whatever reuse it took), force a full dry re-render of the
// same state (B: invalidateStillFrame, same time and bodies, no step) and compare the presented pixels and the dry HDR
// target byte for byte. GATE_SELF=1 also forces A full (a determinism check of a double draw).
const readTexture = async (texture: any, bytesPerPixel: number) => {
  const w = texture.width, h = texture.height, stride = Math.ceil(w * bytesPerPixel / 256) * 256;
  const staging = device!.createBuffer({ size: stride * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const e = device!.createCommandEncoder(); e.copyTextureToBuffer({ texture }, { buffer: staging, bytesPerRow: stride }, [w, h]); device!.queue.submit([e.finish()]);
  await staging.mapAsync(GPUMapMode.READ); const out = new Uint8Array(staging.getMappedRange()).slice(); staging.unmap(); staging.destroy();
  return { w, h, stride, out };
};
const compare = (a: any, b: any, bpp: number) => {
  let n = 0, x0 = 1e9, y0 = 1e9, x1 = -1, y1 = -1, max = 0;
  for (let y = 0; y < a.h; y++) for (let x = 0; x < a.w; x++) { const o = y * a.stride + x * bpp; let d = 0; for (let k = 0; k < bpp; k++) d = Math.max(d, Math.abs(a.out[o + k] - b.out[o + k])); if (d) { n++; max = Math.max(max, d); x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); } }
  return { differing: n, max, box: n ? [x0, y0, x1, y1] : null };
};
// The 16-px tiles holding any changed pixel (DRYDELTA: the dry frame's change from the tick before a gate tick).
const tiles = (a: any, b: any, bpp: number) => {
  const tw = Math.ceil(a.w / 16), th = Math.ceil(a.h / 16), hit = new Uint8Array(tw * th);
  for (let y = 0; y < a.h; y++) for (let x = 0; x < a.w; x++) { const o = y * a.stride + x * bpp; for (let k = 0; k < bpp; k++) if (a.out[o + k] !== b.out[o + k]) { hit[(y >> 4) * tw + (x >> 4)] = 1; break; } }
  let n = 0; for (const v of hit) n += v; return { tiles: n, of: tw * th, fraction: +(n / (tw * th)).toFixed(3) };
};
let deltaBefore: any;
const shadeStats = { frames: 0, partial: 0, area: 0, declines: {} as Record<string, number>, temporal: {} as Record<string, number> };
const readWord = async (buffer: any, offset = 0) => { const st = device!.createBuffer({ size: 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }); const e = device!.createCommandEncoder(); e.copyBufferToBuffer(buffer, offset, st, 0, 4); device!.queue.submit([e.finish()]); await st.mapAsync(GPUMapMode.READ); const v = new Uint32Array(st.getMappedRange().slice(0))[0]; st.unmap(); st.destroy(); return v; };
const gateTicks = new Set(String(process.env.DRYGATE ?? "").split(",").filter(Boolean).map(Number));
const gate = async (tick: number) => {
  const d = internals.svoDryScenePipeline;
  const dryTex = () => d?.lastPickingTarget;
  if (process.env.DRYGATE_SELF) { d?.invalidateStillFrame(); await draw(); }
  const redraw = d?.primaryRedrawRect, reused = d?.staticPrimaryReuse?.statistics?.reusedFrames, shade = d?.bodyShadeRect;
  let guard: number[] | undefined;
  const args = d?.rasterAo?.rangeChangedDrawArgs;
  if (args) { const st = device!.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }); const e = device!.createCommandEncoder(); e.copyBufferToBuffer(args, 0, st, 0, 16); device!.queue.submit([e.finish()]); await st.mapAsync(GPUMapMode.READ); guard = Array.from(new Uint32Array(st.getMappedRange().slice(0))); st.unmap(); st.destroy(); }
  const ao = d?.rasterAo, temporal = ao?.temporalStatistics ? { ...ao.temporalStatistics, tiles: ao.temporalDecline === undefined && ao.temporalTileRequests ? await readWord(ao.temporalTileRequests) : undefined, changed: ao.temporalDecline === undefined && ao.temporalChangedTiles ? await readWord(ao.temporalChangedTiles, (2 * Math.ceil(width / 16) * Math.ceil(height / 16) - 1) * 4) : undefined, of: Math.ceil(width / 16) * Math.ceil(height / 16) } : undefined;
  const a = await readTexture(swap!, 4), ah = dryTex() ? await readTexture(dryTex(), 8) : undefined;
  if (deltaBefore && ah) console.log("DELTA", tick, JSON.stringify({ redraw, pixels: compare(deltaBefore, ah, 8), tiles: tiles(deltaBefore, ah, 8) }));
  d?.invalidateStillFrame(); await draw();
  const b = await readTexture(swap!, 4), bh = dryTex() ? await readTexture(dryTex(), 8) : undefined;
  console.log("GATE", tick, JSON.stringify({ redraw, shade, temporal, decline: d?.bodyShadeDecline, bodyShade: d?.bodyShade, guard, reused, present: compare(a, b, 4), dryHdr: ah && bh ? compare(ah, bh, 8) : "no target" }));
};
// AERATION_AB=1: at each shot tick, the same state drawn with whitewater off, on, off again (no step between): the
// second off proves the redraw is deterministic; the on/off change must lie inside the accumulated depth's footprint.
const aerationAB = async (tick: number) => {
  const { setWaterAeration } = await import(R + "lib/core/water-aeration.ts");
  const frame = async (on: boolean, name: string) => { setWaterAeration(on); const keep = serialDraw; serialDraw = true; await draw(); serialDraw = keep; await shoot(name); return readTexture(swap!, 4); };
  const off = await frame(false, `t${tick}-aer-off.png`), on = await frame(true, `t${tick}-aer-on.png`);
  const nz = async (t: any) => { if (!t) return null; const r = await readTexture(t, 8); let n = 0, mx = 0; for (let y = 0; y < r.h; y++) for (let x = 0; x < r.w; x++) { const o = y * r.stride + x * 8, a = r.out[o + 6]! | (r.out[o + 7]! << 8); if (a & 0x7fff) { n++; mx = Math.max(mx, a); } } return { n, maxHalfBits: mx }; };
  console.log("AER_MASKS", JSON.stringify({ aeration: await nz(internals.aerationOverlay?.motion), overlay: await nz(internals.particleOverlayPipeline?.motion) }));
  console.log("AER_DEBUG", JSON.stringify({ overlay: Boolean(internals.aerationOverlay), ready: internals.aerationOverlay?.ready, energy: Boolean(internals.gpuFluid?.particleSource?.motionEnergy),
    view: Boolean(internals.waterPipeline?.aerationView), encoder: Boolean(internals.waterPipeline?.aerationEncoder), failures: [...(internals.optionalPipelineFailures?.entries?.() ?? [])] }));
  const mask = internals.aerationOverlay?.motion ? await readTexture(internals.aerationOverlay.motion, 8) : undefined;
  if (mask) { const bgra = new Uint8Array(mask.w * mask.h * 4); for (let y = 0; y < mask.h; y++) for (let x = 0; x < mask.w; x++) { const o = y * mask.stride + x * 8, v = ((mask.out[o + 6]! | (mask.out[o + 7]! << 8)) & 0x7fff) ? 255 : 0; bgra.set([v, v, v, 255], (y * mask.w + x) * 4); } writeBgraPng(resolve(outDir, `t${tick}-aer-mask.png`), bgra, mask.w * 4); }
  const off2 = await frame(false, `t${tick}-aer-off2.png`); setWaterAeration(true);
  const foamAt = (x: number, y: number) => { if (!mask) return false; const mx = Math.floor((x + 0.5) * mask.w / off.w), my = Math.floor((y + 0.5) * mask.h / off.h);
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const X = mx + dx, Y = my + dy; if (X < 0 || Y < 0 || X >= mask.w || Y >= mask.h) continue; const o = Y * mask.stride + X * 8; if (((mask.out[o + 6]! | (mask.out[o + 7]! << 8)) & 0x7fff) !== 0) return true; } return false; };
  let outside = 0, inside = 0, foamPixels = 0;
  for (let y = 0; y < off.h; y++) for (let x = 0; x < off.w; x++) { const o = y * off.stride + x * 4; const changed = off.out[o] !== on.out[o] || off.out[o + 1] !== on.out[o + 1] || off.out[o + 2] !== on.out[o + 2]; const f = foamAt(x, y); if (f) foamPixels++; if (changed) { if (f) inside++; else outside++; } }
  console.log("AERATION_AB", JSON.stringify({ tick, offRedraw: compare(off, off2, 4), onVsOff: compare(off, on, 4), changedInsideFoam: inside, changedOutsideFoam: outside, foamFootprintPixels: foamPixels, mask: mask ? [mask.w, mask.h] : null }));
};
const shoot = async (name: string) => {
  const row = width * 4, stride = Math.ceil(row / 256) * 256, staging = device!.createBuffer({ size: stride * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const e = device!.createCommandEncoder(); e.copyTextureToBuffer({ texture: swap! }, { buffer: staging, bytesPerRow: stride }, [width, height]); device!.queue.submit([e.finish()]);
  await staging.mapAsync(GPUMapMode.READ); writeBgraPng(resolve(outDir, name), new Uint8Array(staging.getMappedRange()), stride); staging.unmap(); staging.destroy();
  console.log("SHOT", resolve(outDir, name));
};

await renderer.initialize();
await renderer.setSimulationRunning(false);
for (let i = 0; i < Number(process.env.WAIT_MAX ?? 30000) && !(internals.gpuFluid && internals.gpuFluid.simulationReady !== false && effective?.state === "active"); i++) {
  await draw(); await new Promise(r => setTimeout(r, 20)); if (i % 500 === 0) console.log("WAIT", i, effective?.state, effective?.label, Math.round(performance.now()));
}
assert.ok(internals.gpuFluid, "no solver");
for (let i = 0; i < 4; i++) await draw();
const solver = internals.gpuFluid, cap = solver.brickEngine?.layout?.cap;
console.log("SOLVER", JSON.stringify({ engine: solver.info.nbEngine, lattice: [solver.info.nx, solver.info.ny, solver.info.nz], cap, bytes: solver.info.allocatedBytes }));

// A row: the fluid step, the whole tick, the host's own advance (Box3D, the game: advance less the step), the draw
// (encode, the GPU wait after its last submit, the yield), the step's pressure iterations and brick counts, and the
// tick's start in epoch ms (to line a row up with an xctrace capture).
const rows: { tick: number; at: number; stepMs: number; frameMs: number; host: number; cpu: number; gpu: number; yield: number; pit?: number; liveF?: number; liveC?: number; particles?: number; volumes?: Record<string, number> }[] = [];
const edits: { tick: number; ms: number; patches: number; error?: string }[] = [];
const probeAllAB = Number(process.env.PROBE_ALL_AB ?? 0), probeAllPeriods = { every: [] as number[], sampled: [] as number[] };
const probeAllEvery = (t: number) => probeAllAB ? Math.floor(t / probeAllAB) % 2 === 1 : process.env.PROBE_ALL === "every";
let stepDoneAt = 0, stepMs = 0, tick = 0, all = { id: "probe/all", min_m: { x: -scene.container.width_m / 2, y: 0, z: -scene.container.depth_m / 2 }, max_m: { x: scene.container.width_m / 2, y: scene.container.height_m, z: scene.container.depth_m / 2 } };
const extraProbes = JSON.parse(process.env.EXTRA_PROBES ?? "[]") as typeof all[];
let peak = { f: 0, c: 0, particles: 0 }, lastVolumes: Record<string, number> = {}, fail: string | undefined;
const capabilityHost = {
  scene: () => scene,
  publishSolid: async (_label: string, base: any, patches: readonly any[]) => {
    const next = markSceneRevision(sceneWithSolidStroke(base, patches));
    const t = performance.now();
    try { renderer.acceptLiveSolidEdit(next); } catch (error) { edits.push({ tick, ms: performance.now() - t, patches: patches.length, error: String(error) }); throw error; }
    edits.push({ tick, ms: performance.now() - t, patches: patches.length });
    scene = next; await host!.replaceScene(next);
  },
  applyRuntimeControl: (patch: any) => { scene = markSceneRevision({ ...scene, ...patch }); },
  fluid: () => undefined, revert: () => { console.log("REVERT"); }, open: (id: string) => { console.log("OPEN", id); }, sceneExists: () => true,
  fail: (reason: string) => { fail ??= reason; console.log("FAIL", reason); },
};
host = new SceneInteractionHost(scene, {
  fluid: { isReady: () => true, step: async (request: any) => {
    const t = performance.now();
    // The whole-container probe is the harness's (the T lines, the rows' volumes, REPORT): the app never runs it. It costs a
    // full-box sum every step it rides (256 chunks for every box), so by default it rides only the ticks that read it.
    // PROBE_ALL=every: every tick (the harness before 2026-12-07); PROBE_ALL_AB=N: every and sampled in alternating
    // N-tick blocks of one run, the periods booked like SUBMIT_AB's (PROBE_ALL_AB line).
    const probeAll = probeAllEvery(tick) || tick % 60 === 59 || tick === ticks - 1;
    // EXTRA_PROBES='[{"id","min_m","max_m"},...]': more harness boxes, on the same ticks as the whole-container probe
    // (their volumes join the T line's `vol`).
    const result = fluidStepResult(await renderer.advanceInteractionFluid({ ...request, volumeProbes: [...(request.volumeProbes ?? []), ...(probeAll ? [all, ...extraProbes] : [])] }));
    stepDoneAt = performance.now(); stepMs = stepDoneAt - t; lastVolumes = { ...(result.volumes ?? {}) };
    if (probeAll && extraProbes.length) console.log("P", tick, JSON.stringify(Object.fromEntries(extraProbes.map(p => [p.id, +((result.volumes ?? {})[p.id] ?? NaN).toFixed(5)]))));
    if (process.env.PHYS_TRACE) { const it = solver.info.pressureIterations ?? -1; pressureIterations.set(it, (pressureIterations.get(it) ?? 0) + 1); }
    const b = solver.info.brickEngine; if (b) { peak.f = Math.max(peak.f, b.peakF, b.liveF); peak.c = Math.max(peak.c, b.liveC); peak.particles = Math.max(peak.particles, b.particles); }
    return result;
  } },
  capabilities: interactionCapabilityBindings(capabilityHost as any),
});
await host.ready; await host.setRunning(true);
let seq = 0;
const send = (command: any) => { const v = host!.getView(); return host!.dispatch({ id: `play:${++seq}`, generation: v.generation, documentRevision: v.documentRevision, command }); };
const player = PLANS[planName]?.(scene) ?? (() => undefined);
// The player's camera as the app's `view` command, for screen-relative walking: the UI sends it on change, and the host
// forgets it when it rebuilds the scene (a new generation), so it is sent again then.
const { cameraBasis } = await import(R + "lib/core/math.ts");
const basis = cameraBasis(camera), viewCamera = { position_m: basis.position, forward: basis.forward, right: basis.right };
let viewGeneration = -1;
const sendView = async () => { const g = host!.getView().generation; if (g === viewGeneration) return; viewGeneration = g;
  const r: any = await send({ kind: "view", camera: viewCamera }); if (r && r.accepted === false) console.log("VIEW REFUSED", JSON.stringify(r)); };
const hud = () => { const p = host!.getView().publications?.find((p: any) => p.representation === "game.hud"); return p && gameHudState(p.value); };
let finishedAt = -1;
serialDraw = false;
for (tick = 0; tick < ticks; tick++) {
  queueTick = tick; const t0 = performance.now(); if (tick) lastT0 = previousT0; previousT0 = t0;
  // SUBMIT_AB=N: the frame's split submit off and on in alternating N-tick blocks of one run; the period that holds a
  // tick's draw is booked to that tick's mode, skipping each block's first two ticks.
  if (probeAllAB) { const prev = tick - 1, block = Math.floor(prev / probeAllAB);
    if (prev >= probeAllAB && prev - block * probeAllAB >= 2 && Number.isFinite(lastT0)) (block % 2 ? probeAllPeriods.every : probeAllPeriods.sampled).push(t0 - lastT0); }
  if (aheadAB) { const prev = tick - 1, block = Math.floor(prev / aheadAB);
    if (prev >= aheadAB && prev - block * aheadAB >= 2 && Number.isFinite(lastT0)) (block % 2 ? aheadPeriods.on : aheadPeriods.off).push(t0 - lastT0);
    internals.waterExtractionAhead = Math.floor(tick / aheadAB) % 2 === 1; }
  if (submitAB) { const prev = tick - 1, block = Math.floor(prev / submitAB), mode = block % 2;
    if (prev >= submitAB && prev - block * submitAB >= 2 && Number.isFinite(lastT0)) (mode ? submitPeriods.on : submitPeriods.off).push(t0 - lastT0);
    internals.frameSubmitSeams = Math.floor(tick / submitAB) % 2 ? submitSeamsOn : new Set(); }
  if (ktimer) ktimer.enabled = tick >= ktRange[0]! && tick <= ktRange[1]!;
  await sendView();
  await player(tick, { send, nextSeq: () => ++seq, view: () => host!.getView(), scene: () => scene, camera: () => viewCamera });
  const t = performance.now();
  const profiling = profileTicks.has(tick);
  if (profiling) await new Promise<void>((ok, no) => inspector.post("Profiler.start", (e: any) => e ? no(e) : ok()));
  await host.advance(1 / 60); time_s += 1 / 60; const advanced = performance.now();
  if (profiling) { const { profile } = await new Promise<any>((ok, no) => inspector.post("Profiler.stop", (e: any, r: any) => e ? no(e) : ok(r)));
    writeFileSync(resolve(outDir, `host-t${tick}.cpuprofile`), JSON.stringify(profile)); }
  const aheadAtDraw: number = internals.waterPipeline?.framesExtractedAhead ?? 0;
  if (tick % drawEvery === 0 || shots.has(tick)) { await draw(); const r = internals.svoDryScenePipeline?.bodyShadeRect; shadeStats.frames++; if (r) { shadeStats.partial++; shadeStats.area += r.width * r.height / (width * height); } else { const k = String(internals.svoDryScenePipeline?.bodyShadeDecline ?? "none").split(" ")[0]; (shadeStats.declines as any)[k] = ((shadeStats.declines as any)[k] ?? 0) + 1; } const ao = internals.svoDryScenePipeline?.rasterAo; if (ao?.temporalStatistics) { const k = String(ao.temporalDecline ?? "temporal"); shadeStats.temporal[k] = (shadeStats.temporal[k] ?? 0) + 1; } }
  const drawn = tick % drawEvery === 0 || shots.has(tick), brick = solver.info.brickEngine;
  rows.push({ tick, at: performance.timeOrigin + t, stepMs, frameMs: performance.now() - t, host: advanced - t - stepMs, ...(drawn ? lastDraw : { cpu: 0, gpu: 0, yield: 0 }),
    pit: solver.info.pressureIterations, liveF: brick?.liveF, liveC: brick?.liveC, particles: brick?.particles, volumes: tick % 60 === 59 ? lastVolumes : undefined });
  if (ktimer?.enabled) { const k = await ktimer.collect(), by = [...k.byLabel.entries()].sort((a: any, b: any) => b[1] - a[1]);
    ktLog.push({ tick, total: by.reduce((a: number, e: any) => a + e[1], 0), dispatches: k.dispatches, untimed: k.untimed, byLabel: Object.fromEntries(by) });
    writeFileSync(resolve(outDir, "ktimer.json"), JSON.stringify(ktLog)); }
  if (process.env.MARKS === "1" && tick % drawEvery === 0 && !shots.has(tick) && firstSubmitAt) marks.push({ host: advanced - stepDoneAt, between: lastDrawStart - advanced, firstSubmit: firstSubmitAt - lastDrawStart });
  if (tick % drawEvery === 0 && !gateTicks.has(tick) && !shots.has(tick)) split.push({ player: t - t0, advance: advanced - t, step: stepMs, ...lastDraw, frame: performance.now() - t, period: t0 - lastT0 });
  if (shots.has(tick)) await shoot(`t${tick}.png`);
  if (shots.has(tick)) for (const [name, c] of shotCameras) {
    const keep: boolean = serialDraw; serialDraw = true; drawCamera = { ...camera, ...c };
    for (let k = 0; k < Number(process.env.SHOT_SETTLE ?? 4); k++) await draw();
    await shoot(`t${tick}-${name}.png`); drawCamera = camera; await draw(); serialDraw = keep;
  }
  if (process.env.AERATION_AB && shots.has(tick)) await aerationAB(tick);
  // SPREAD_AB=1: the same state drawn from the play camera and each SHOT_CAMERAS camera with the whitewater spread
  // (water-aeration.ts whitewaterSpread) off and on, no step between: t<tick>-<camera>-ww0.png / -ww1.png.
  if (process.env.SPREAD_AB && shots.has(tick)) {
    const { setWhitewaterSpread } = await import(R + "lib/core/water-aeration.ts");
    const keep: boolean = serialDraw; serialDraw = true;
    for (const [name, c] of [["play", {}], ...shotCameras] as [string, object][]) {
      drawCamera = { ...camera, ...c }; const arms: any[] = [];
      for (const on of [false, true]) { setWhitewaterSpread(on); for (let k = 0; k < Number(process.env.SHOT_SETTLE ?? 4); k++) await draw(); await shoot(`t${tick}-${name}-ww${on ? 1 : 0}.png`); arms.push(await readTexture(swap!, 4)); }
      console.log("SPREAD_AB", JSON.stringify({ tick, camera: name, onVsOff: compare(arms[0], arms[1], 4) }));
    }
    setWhitewaterSpread(true); drawCamera = camera; await draw(); serialDraw = keep;
  }
  if (process.env.AHEAD_CHECK === "1" && shots.has(tick)) {
    const W = internals.waterPipeline;
    const mesh = async () => { const n = W.indirectBuffer, v = W.vertexBuffer, c = device!.createBuffer({ size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), m = device!.createBuffer({ size: v.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const e = device!.createCommandEncoder(); e.copyBufferToBuffer(n, 0, c, 0, 4); e.copyBufferToBuffer(v, 0, m, 0, v.size); device!.queue.submit([e.finish()]);
      await Promise.all([c.mapAsync(GPUMapMode.READ), m.mapAsync(GPUMapMode.READ)]); const count = new Uint32Array(c.getMappedRange())[0]!, bytes = new Uint8Array(m.getMappedRange().slice(0, count * 32));
      c.destroy(); m.destroy(); const tris: string[] = []; for (let o = 0; o + 96 <= bytes.length; o += 96) tris.push(Buffer.from(bytes.subarray(o, o + 96)).toString("hex")); return tris.sort(); };
    const a = await readTexture(swap!, 4), ma = await mesh(), drawnAhead = W.framesExtractedAhead > aheadAtDraw;
    // b: the same state redrawn with the mesh kept (the redraw's own noise); c: redrawn after extracting inside the frame.
    const keep: boolean = serialDraw; serialDraw = true; await draw(); const b = await readTexture(swap!, 4);
    W.invalidateExtraction("ahead check"); await draw(); serialDraw = keep;
    const c = await readTexture(swap!, 4), mc = await mesh(); let same = 0; for (let i = 0; i < Math.min(ma.length, mc.length); i++) if (ma[i] === mc[i]) same++;
    console.log("AHEAD_CHECK", JSON.stringify({ tick, drawnAhead, triangles: [ma.length, mc.length], meshIdentical: ma.length === mc.length && same === ma.length, asDrawnVsRedraw: compare(a, b, 4), redrawVsInFrame: compare(b, c, 4) }));
  }
  // PIPE_AB=1 (snapshots with compositePipelineLegacy): the same state composited by the changed and the legacy pipeline.
  if (process.env.PIPE_AB && shots.has(tick)) {
    const F = process.env.AB_FIELD ?? "compositePipeline", wp = process.env.AB_OBJ === "renderer" ? internals : internals.waterPipeline, now = wp[F], legacy = wp[F + "Legacy"] ?? (F === "frameSubmitSeams" ? new Set() : undefined);
    if (!legacy) console.log("PIPE_AB no legacy pipeline"); else {
      const frame = async (p: any, name: string) => { wp[F] = p; const keep = serialDraw; serialDraw = true; await draw(); serialDraw = keep; await shoot(name); return readTexture(swap!, 4); };
      const a = await frame(now, `t${tick}-ab-new.png`), b = await frame(legacy, `t${tick}-ab-legacy.png`), a2 = await frame(now, `t${tick}-ab-new2.png`);
      wp[F] = now;
      console.log("PIPE_AB", JSON.stringify({ tick, newRedraw: compare(a, a2, 4), newVsLegacy: compare(a, b, 4) }));
    }
  }
  // EXTRACT_PARTS=tick:K: freeze at that tick and run the water pipeline's production extraction K times, each stage in
  // its own timestamped pass (sample, classify with the LOD's wall and coarse blocks, prepare, polygonise, and the LOD's
  // transition, wall cap and coarse cube kernels), then stop. Prints EXTRACT_PARTS with each stage's GPU p50/mean in ms
  // and the last extraction's counters. The mesh it writes is the frozen state's own.
  if (process.env.EXTRACT_PARTS && tick === Number(process.env.EXTRACT_PARTS.split(":")[0])) {
    const K = Number(process.env.EXTRACT_PARTS.split(":")[1] ?? 60), W = internals.waterPipeline, dev = device!;
    let dims: number[] | undefined; const encode = W.encode; W.encode = function (...a: any[]) { dims = a.slice(2, 5); return encode.apply(W, a); };
    W.invalidateExtraction("parts"); const keep = serialDraw; serialDraw = true; await draw(); W.encode = encode; assert.ok(dims, "EXTRACT_PARTS: the draw did not encode the water");
    const [nx, ny, nz] = dims as [number, number, number], names = ["sample", "classify", "prepare", "polygonise", "transition", "capEmit", "coarseCube", "capSerial"];
    const qs = dev.createQuerySet({ type: "timestamp", count: 2 * names.length });
    const res = dev.createBuffer({ size: 16 * names.length, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const rd = dev.createBuffer({ size: 16 * names.length, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const tw = (i: number) => ({ querySet: qs, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 });
    // EXTRACT_CAP_AB=1: odd iterations emit the wall caps with the serial reference (polygoniseCapSerialMain, a lane a
    // cap), timed as capSerial; the last two meshes (one of each) are compared as multisets of triangles, bit for bit.
    const capAB = process.env.EXTRACT_CAP_AB === "1", serialCap = capAB ? await dev.createComputePipelineAsync({ label: "cap emit serial (A/B)", layout: W.extractionPipelineLayout, compute: { module: W.extractionModule, entryPoint: "polygoniseCapSerialMain" } }) : undefined;
    const meshes: Uint8Array[] = [], meshCopy = capAB ? dev.createBuffer({ size: W.vertexBuffer.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }) : undefined;
    const ms: number[][] = names.map(() => []), counts = dev.createBuffer({ size: 44, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    for (let k = 0; k < K; k++) {
      const e = dev.createCommandEncoder({ label: "extract parts" });
      W.sampleContour(e, tw(0), undefined);
      const reset = W.indirectResetTemplate ??= W.createIndirectResetTemplate();
      e.copyBufferToBuffer(reset, 32, W.indirectBuffer, 0, 44); if (W.surfaceWindows) e.copyBufferToBuffer(reset, 32, W.surfaceWindows, 0, 4);
      W.clearWallPatchMarks(e, nx, ny, nz);
      let p = e.beginComputePass({ label: "parts classify", timestampWrites: tw(1) }); p.setBindGroup(0, W.extractBindGroup); W.dispatchDenseClassify(p, nx, ny, nz, W.surfaceClassify, false); p.end();
      p = e.beginComputePass({ label: "parts prepare", timestampWrites: tw(2) }); p.setPipeline(W.preparePipeline); p.setBindGroup(0, W.prepareBindGroup); p.dispatchWorkgroups(1); p.end();
      p = e.beginComputePass({ label: "parts polygonise", timestampWrites: tw(3) }); p.setPipeline(W.polygonisePipeline); p.setBindGroup(0, W.extractBindGroup); p.dispatchWorkgroupsIndirect(W.polygoniseDispatchBuffer, 0); p.end();
      // dispatchTransitions' three kernels (transition, wall cap emit, coarse cube), each in its own pass.
      if (W.surfaceClassify === "blocks" && W.surfaceLod && W.levelSetSource?.brickPhi) [[W.transitionPipeline, 12], capAB && k % 2 ? [serialCap, 12] : [W.capEmitPipeline, 36], [W.coarseCubePipeline, 24]].forEach(([pipe, at], i) => {
        const q = e.beginComputePass({ label: `parts ${names[4 + i]}`, timestampWrites: tw(i === 1 && capAB && k % 2 ? 7 : 4 + i) }); q.setPipeline(pipe); q.setBindGroup(0, W.extractBindGroup); q.dispatchWorkgroupsIndirect(W.polygoniseDispatchBuffer, at); q.end();
      });
      e.resolveQuerySet(qs, 0, 2 * names.length, res, 0); e.copyBufferToBuffer(res, 0, rd, 0, 16 * names.length);
      if (k === K - 1) e.copyBufferToBuffer(W.indirectBuffer, 0, counts, 0, 44);
      if (meshCopy && k >= K - 2) e.copyBufferToBuffer(W.vertexBuffer, 0, meshCopy, 0, W.vertexBuffer.size);
      dev.queue.submit([e.finish()]); await rd.mapAsync(GPUMapMode.READ); const t = new BigUint64Array(rd.getMappedRange().slice(0)); rd.unmap();
      if (meshCopy && k >= K - 2) { await meshCopy.mapAsync(GPUMapMode.READ); meshes.push(new Uint8Array(meshCopy.getMappedRange().slice(0))); meshCopy.unmap(); }
      // A stage that encodes nothing (no sampler, no LOD) leaves its pair at zero.
      if (k >= 5) names.forEach((_, i) => { if (capAB && (i === 5 && k % 2 || i === 7 && !(k % 2))) return; const d = Number(t[2 * i + 1]! - t[2 * i]!) / 1e6; if (t[2 * i + 1]! > 0n && d >= 0) ms[i]!.push(d); });
    }
    const st = (v: number[]) => { const s = [...v].sort((a, b) => a - b); return v.length ? { p50: +s[s.length >> 1]!.toFixed(3), mean: +(v.reduce((a, b) => a + b, 0) / v.length).toFixed(3), n: v.length } : null; };
    await counts.mapAsync(GPUMapMode.READ); const c = new Uint32Array(counts.getMappedRange().slice(0)); counts.unmap(); counts.destroy();
    // The extraction's counters (IndirectArgs): vertices, h cubes, transition records (mixed), plain coarse cubes.
    const cubes = { vertices: c[0], hCubes: c[4], allocated: c[5], mixed: c[8], cReads: c[9], coarse: c[10] };
    let capCheck: object | undefined;
    if (meshes.length === 2) {
      // Each mesh's triangles (96 bytes: three 32-byte vertices) as hex strings, sorted: the atomics order triangles anyhow.
      const tris = (m: Uint8Array) => { const out: string[] = []; for (let o = 0; o + 96 <= c[0]! * 32; o += 96) out.push(Buffer.from(m.subarray(o, o + 96)).toString("hex")); return out.sort(); };
      const [x, y] = meshes.map(tris) as [string[], string[]]; let same = 0; for (let i = 0; i < Math.min(x.length, y.length); i++) if (x[i] === y[i]) same++;
      capCheck = { triangles: [x.length, y.length], identical: x.length === y.length && same === x.length, sameSorted: same };
      meshCopy!.destroy();
    }
    console.log("EXTRACT_PARTS", JSON.stringify({ tick, grid: [nx, ny, nz], method: W.surfaceClassify, lod: !!W.surfaceLod, cubes, capCheck, ...Object.fromEntries(names.map((n, i) => [n, st(ms[i]!)])) }));
    W.invalidateExtraction("parts done"); serialDraw = keep; qs.destroy(); res.destroy(); rd.destroy();
    break;
  }
  // COMPOSITE_PROBE=a,b;c (with BENCH=tick:K, composite-probes.mts): freeze at the tick; for each ';'-separated group,
  // build a copy of the composite shader patched by the group's probes and draw the composite and the dry grade with it
  // on alternate redraws (K redraws a group). Prints COMPOSITE_PROBE per group: shipped and probe render GPU p50/mean,
  // and the group's last probe frame as probe-<group>.png beside the shipped bench-t<tick>.png.
  if (process.env.BENCH && process.env.COMPOSITE_PROBE && tick === Number(process.env.BENCH.split(":")[0])) {
    const K = Number(process.env.BENCH.split(":")[1] ?? 120), keep = serialDraw, W = internals.waterPipeline; serialDraw = true;
    const { compositeShader } = await import(R + "lib/core/webgpu-water-pipeline.ts"), { WATER_INTERFACE_DEPTH } = await import(R + "lib/core/water-interface-depth.ts");
    const { patchComposite } = await import(new URL("./composite-probes.mts", import.meta.url).href) as typeof import("./composite-probes.mjs");
    const d = W.lensCompositeDescriptor as GPURenderPipelineDescriptor, depth = (depthCompare: GPUCompareFunction) => ({ format: WATER_INTERFACE_DEPTH.format, depthWriteEnabled: false, depthCompare });
    if (!d?.fragment || W.reflectionMode === "environment") throw new Error("COMPOSITE_PROBE needs the shaded screen-space composite");
    const shipped = { compositePipeline: W.compositePipeline, dryCompositePipeline: W.dryCompositePipeline };
    const st = (v: number[]) => { const s = v.slice(5).sort((x, y) => x - y); return { p50: +s[s.length >> 1]!.toFixed(3), mean: +(s.reduce((x, y) => x + y, 0) / s.length).toFixed(3) }; };
    for (const group of process.env.COMPOSITE_PROBE.split(";").filter(Boolean)) {
      const names = group.split(",").filter(Boolean);
      const module = device!.createShaderModule({ label: `composite probe ${group}`, code: patchComposite(compositeShader, names) });
      const bad = (await module.getCompilationInfo()).messages.filter(m => m.type === "error");
      if (bad.length) throw new Error(`COMPOSITE_PROBE ${group}: ${bad.map(m => `${m.lineNum}:${m.linePos} ${m.message}`).join("; ")}`);
      const [compositePipeline, dryCompositePipeline] = await Promise.all([
        device!.createRenderPipelineAsync({ ...d, label: "Probe water optics", vertex: { ...d.vertex, module }, fragment: { ...d.fragment, module }, depthStencil: depth("less") }),
        device!.createRenderPipelineAsync({ ...d, label: "Probe dry grade", vertex: { ...d.vertex, module }, fragment: { ...d.fragment, module, entryPoint: "dryCompositeMain" }, depthStencil: depth("equal") })]);
      const base: number[] = [], probe: number[] = [];
      for (let k = 0; k < K; k++) {
        if (k % 2) { Object.assign(W, { compositePipeline, dryCompositePipeline }); await draw(); probe.push(lastDraw.gpu); Object.assign(W, shipped); if (k === K - 1) await shoot(`probe-${names.join("+")}.png`); }
        else { await draw(); base.push(lastDraw.gpu); }
      }
      const B = st(base), P = st(probe);
      console.log("COMPOSITE_PROBE", JSON.stringify({ tick, probe: group, pairs: probe.length, shipped: B, probed: P, saved: +(B.p50 - P.p50).toFixed(3) }));
    }
    await draw(); serialDraw = keep; await shoot(`bench-t${tick}.png`);
    break;
  }
  // DUMP_RECORDS=t1,t2,...: the live particle records at those ticks, in OUT/records-t<tick>.f32 (seven floats a
  // record: position in world m, velocity as stored, mass in eighths of a cell) with a .json header (origin, h, count).
  if (process.env.DUMP_RECORDS && process.env.DUMP_RECORDS.split(",").map(Number).includes(tick) && solver.brickEngine) {
    const e = solver.brickEngine, L = e.layout, dom = solver.fluidDomain, h = dom.cellSize_m[0];
    await e.fence();
    const bank = (await e.read("set", 2, 1))[0]! & 1, n = L.cap.particles, sw = L.particleStride;
    const raw = await e.read("parts", bank * n * sw, n * sw), f = new Float32Array(raw.buffer), out: number[] = [];
    for (let r = 0; r < n; r++) {
      const o = r * sw; if (!(f[o + 3]! > 0)) continue;
      out.push(dom.origin_m[0] + h * f[o]!, dom.origin_m[1] + h * f[o + 1]!, dom.origin_m[2] + h * f[o + 2]!, f[o + 4]!, f[o + 5]!, f[o + 6]!, (raw[o + 11]! & 7) + 1);
    }
    writeFileSync(resolve(outDir, `records-t${tick}.f32`), Buffer.from(new Float32Array(out).buffer));
    writeFileSync(resolve(outDir, `records-t${tick}.json`), JSON.stringify({ tick, origin_m: dom.origin_m, h_m: h, records: out.length / 7, bank }));
    console.log("DUMP_RECORDS", tick, out.length / 7);
  }
  // PCGAB=tick: the pressure range's fixed-state A/B (tools/games/pcg-ab.mts) at that tick; then stop.
  if (process.env.PCGAB && tick === Number(process.env.PCGAB)) { const ab = "./pcg-ab.mts"; await (await import(ab)).pcgAB(solver.brickEngine, R, tick); break; }
  // BENCH=tick:K: freeze at that tick and redraw the same state K times (serial), reporting the render's GPU wait; then stop.
  if (process.env.BENCH && tick === Number(process.env.BENCH.split(":")[0])) {
    const K = Number(process.env.BENCH.split(":")[1] ?? 120), g: number[] = [], keep = serialDraw; serialDraw = true;
    const F = process.env.AB_FIELD ?? "compositePipeline", wp = process.env.AB_OBJ === "renderer" ? internals : internals.waterPipeline, now = wp[F], legacy = process.env.BENCH_AB ? wp[F + "Legacy"] ?? (F === "frameSubmitSeams" ? new Set() : undefined) : undefined, gl: number[] = [];
    // BENCH_EXTRACT=1: every redraw extracts the surface again (a frozen redraw otherwise keeps the mesh). AB_SETTER=name
    // (with BENCH_AB): the legacy arm draws with waterPipeline[name](false), the new arm with [name](true).
    // AB_MODE=extract (with BENCH_AB): the new arm extracts again, the legacy arm keeps the mesh (the extraction's price).
    const W = internals.waterPipeline, setter = process.env.AB_SETTER, extractAB = process.env.AB_MODE === "extract";
    const reextract = (on: boolean) => { if (on) W.invalidateExtraction("bench"); };
    const benchLegacy = process.env.BENCH_AB && (setter || extractAB) ? {} : legacy;
    for (let k = 0; k < K; k++) {
      if (benchLegacy && k % 2) {
        if (setter) W[setter](false); else if (!extractAB) wp[F] = legacy;
        reextract(!!process.env.BENCH_EXTRACT && !extractAB); await draw(); gl.push(lastDraw.gpu);
        if (setter) W[setter](true); else if (!extractAB) wp[F] = now;
      } else { reextract(!!process.env.BENCH_EXTRACT || extractAB); await draw(); g.push(lastDraw.gpu); }
    }
    serialDraw = keep; await shoot(`bench-t${tick}.png`);
    if (gl.length) { const L = gl.slice(5).sort((a, b) => a - b), N = g.slice(5).sort((a, b) => a - b), m = (v: number[]) => +v[v.length >> 1]!.toFixed(3);
      console.log("BENCH_AB", JSON.stringify({ tick, pairs: gl.length, newP50: m(N), legacyP50: m(L), newMean: +(N.reduce((a, b) => a + b, 0) / N.length).toFixed(3), legacyMean: +(L.reduce((a, b) => a + b, 0) / L.length).toFixed(3) })); }
    const v = g.slice(legacy ? 5 : 10).sort((a, b) => a - b), q = (f: number) => +v[Math.min(v.length - 1, Math.floor(f * v.length))]!.toFixed(3);
    console.log("BENCH", JSON.stringify({ tick, K, probe: process.env.NB_PROBE ?? "", p10: q(.1), p50: q(.5), p90: q(.9), mean: +(v.reduce((a, b) => a + b, 0) / v.length).toFixed(3) }));
    break;
  }
  if (gateTicks.has(tick)) await gate(tick);
  if (process.env.DRYDELTA && gateTicks.has(tick + 1)) { const t = internals.svoDryScenePipeline?.lastPickingTarget; deltaBefore = t ? await readTexture(t, 8) : undefined; }
  if ((process.env.PASS_TRACE || process.env.PHYS_TRACE) && tick === 30) usePerformanceInstrumentationStore.getState().setEnabled(true);
  if (process.env.PHYS_TRACE) { const tr = solver.info.physicsTrace; if (tr && tr !== physTraceSeen) { physTraceSeen = tr; const phases: Record<string, number> = {};
    for (const p of tr.phases) phases[p.label] = (phases[p.label] ?? 0) + p.duration_ms; physTraces.push({ total: tr.total_ms, phases }); } }
  if (process.env.DRY_DEBUG && tick % 120 === 60) { const d = (renderer as any).svoDryScenePipeline; if (!d) console.log("DRYKEYS", Object.keys(renderer as any).filter(k => /svo|dry/i.test(k)).join(",")); if (d) console.log("DRY", tick, JSON.stringify({ body: d.bodyRect, prev: d.previousBodyRect, redraw: d.primaryRedrawRect, elig: d.dryFrameReuseEligibility, surfaceMesh: d.experiments?.surfaceMesh, rasterRigid: d.rasterRigidActive, fixedKey: d.fixedRigidKey, primaryStats: d.staticPrimaryReuse?.statistics, mismatch: d.staticPrimaryReuse?.lastMismatch, dryStats: d.dryFrameReuse?.statistics, viewValid: d.visibilityViewValid, still: d.renderTuning?.rasterStillViewReuse, vlc: d.experiments?.voxelLightCache, size: [d.targetWidth, d.targetHeight], cone: d.lightingOptions?.coneTracingMode, gi: d.lightingOptions?.globalIlluminationEnabled, spec: d.lightingOptions?.voxelSpecularReflectionsEnabled, derived: d.source?.derivedLightingContent })); }
  { const tr = (renderer as any).latestPresentationTrace; if (process.env.PASS_TRACE && tr && tr.sampleId !== passTraces.at(-1)?.tick) passTraces.push({ tick: tr.sampleId, span: tr.span_ms ?? tr.total_ms, total: tr.total_ms,
      phases: Object.fromEntries(tr.phases.map((p: any) => [p.label, p.duration_ms])) }); }
  if (tick % 120 === 119) {
    const h = hud(), bodies = host.getView().snapshot?.bodies ?? [];
    console.log("T", tick, JSON.stringify({ ...(solver.details?.length ? { detail: solver.details.map((d: any) => ({ idle: d.idle, cand: d.alloc?.receipt?.candidates, on: d.alloc?.receipt?.active, fineF: d.engine?.receipt?.header?.[12] })) } : {}), status: h?.status, score: h?.score, left: h?.timeLeftS, obj: h?.objectives?.map((o: any) => `${o.id}:${o.value}/${o.target}${o.done ? "!" : ""}`), vol: Object.fromEntries(Object.entries(lastVolumes).map(([k, v]) => [k, +v.toFixed(4)])),
      bodies: bodies.map((b: any) => ({ id: b.entityId, p: Object.values(b.transform.position_m).map((v: any) => +v.toFixed(3)), w: Object.values(b.angularVelocity_rad_s).map((v: any) => +v.toFixed(2)) })),
      peak, stepMs: +stepMs.toFixed(2), edits: edits.length, editErr: edits.filter(e => e.error).length }));
  }
  if (fail || host.getView().readiness?.state === "failed") break;
  const status = hud()?.status;
  if ((status === "won" || status === "lost") && finishedAt < 0) finishedAt = tick;
  if (finishedAt >= 0 && tick > finishedAt + Number(process.env.AFTER ?? 90)) break;
}
serialDraw = true; await device!.queue.onSubmittedWorkDone();
if (process.env.FINAL_SHOT !== "0") await shoot(`final.png`);
const sorted = (k: "stepMs" | "frameMs") => rows.slice(30).map(r => r[k]).sort((a, b) => a - b);
const pct = (a: number[], q: number) => +(a[Math.min(a.length - 1, Math.floor(a.length * q))] ?? NaN).toFixed(2);
const s = sorted("stepMs"), f = sorted("frameMs"), em = edits.map(e => e.ms).sort((a, b) => a - b);
const report = { sceneId, plan: planName, ticksRun: tick, hud: hud(), finishedAt, fail, readiness: host.getView().readiness,
  stepMs: { p50: pct(s, .5), p90: pct(s, .9), max: pct(s, 1) }, frameMs: { p50: pct(f, .5), p90: pct(f, .9), max: pct(f, 1), drawEvery },
  cap, peak, edits: { count: edits.length, refused: edits.filter(e => e.error).map(e => `${e.tick}: ${e.error}`).slice(0, 5), ms: { p50: pct(em, .5), max: pct(em, 1) } },
  volumes: lastVolumes, bodies: host.getView().snapshot?.bodies.map((b: any) => ({ id: b.entityId, p: b.transform.position_m, w: b.angularVelocity_rad_s })), gpuErrors: errors.length };
const passTrace = passTraces.length ? (() => { const labels = [...new Set(passTraces.flatMap(t => Object.keys(t.phases)))];
  const m = (v: number[]) => +([...v].sort((x, y) => x - y)[v.length >> 1] ?? NaN).toFixed(3);
  return { samples: passTraces.length, span: m(passTraces.map(t => t.span)), total: m(passTraces.map(t => t.total)), phases: Object.fromEntries(labels.map(l => [l, m(passTraces.map(t => t.phases[l] ?? 0))])) }; })() : undefined;
if (passTrace) console.log("PASSTRACE", JSON.stringify(passTrace));
// The engine's own latched pool peaks (brick-abi.ts H.PEAK_F..PEAK_PARTICLES, words 192-196), every run: authoring pools reads b and k too.
{ const hdr: ArrayLike<number> | undefined = solver.brickEngine?.receipt?.header;
  if (hdr) console.log("ENGINEPEAK", JSON.stringify({ f: hdr[192], c: hdr[193], b: hdr[194], k: hdr[195], particles: hdr[196], allocatedMB: +(solver.info.allocatedBytes / 2 ** 20).toFixed(1) })); }
if (physTraces.length) { const labels = [...new Set(physTraces.flatMap(t => Object.keys(t.phases)))], tail = physTraces.slice(Math.min(5, physTraces.length - 1));
  const m = (v: number[]) => +([...v].sort((x, y) => x - y)[v.length >> 1] ?? NaN).toFixed(3), mean = (v: number[]) => +(v.reduce((a, b) => a + b, 0) / v.length).toFixed(3);
  console.log("PHYSTRACE", JSON.stringify({ samples: tail.length, total: { p50: m(tail.map(t => t.total)), mean: mean(tail.map(t => t.total)) },
    phases: Object.fromEntries(labels.map(l => [l, { p50: m(tail.map(t => t.phases[l] ?? 0)), mean: mean(tail.map(t => t.phases[l] ?? 0)) }])) }));
  // The engine's own latched peaks (brick-abi.ts H.PEAK_F..PEAK_PARTICLES, words 192-196), every pool's.
  const hdr: ArrayLike<number> | undefined = solver.brickEngine?.receipt?.header, at = (i: number) => hdr?.[i];
  const info = solver.info; console.log("DOMAIN", JSON.stringify({ lattice: [info.nx, info.ny, info.nz], h: info.cellSize_m, cap, peak,
    enginePeak: hdr ? { f: at(192), c: at(193), b: at(194), k: at(195), particles: at(196) } : undefined, allocatedMB: +(info.allocatedBytes / 2 ** 20).toFixed(1),
    pressureIterations: Object.fromEntries([...pressureIterations].sort((a, b) => a[0] - b[0])), cappedFrames: info.uniformPressureCappedFrames })); }
if (split.length > 30) {
  const tail = split.slice(30), keys = Object.keys(tail[0]!) as (keyof typeof tail[0])[];
  const q = (k: keyof typeof tail[0], f: number) => { const v = tail.map(r => r[k]).sort((a, b) => a - b); return +v[Math.min(v.length - 1, Math.floor(f * v.length))]!.toFixed(2); };
  if (submitAB) { const q = (v: number[], f: number) => { const w = [...v].sort((x, y) => x - y); return +w[Math.min(w.length - 1, Math.floor(f * w.length))]!.toFixed(3); };
  console.log("SUBMIT_AB", JSON.stringify({ block: submitAB, on: { n: submitPeriods.on.length, p50: q(submitPeriods.on, .5), p90: q(submitPeriods.on, .9), mean: +(submitPeriods.on.reduce((a, b) => a + b, 0) / submitPeriods.on.length).toFixed(3) }, off: { n: submitPeriods.off.length, p50: q(submitPeriods.off, .5), p90: q(submitPeriods.off, .9), mean: +(submitPeriods.off.reduce((a, b) => a + b, 0) / submitPeriods.off.length).toFixed(3) } })); }
if (marks.length > 20) { const m = marks.slice(10), st = (k: keyof typeof m[0]) => { const v = m.map(r => r[k]).sort((a, b) => a - b); return { p50: +v[v.length >> 1]!.toFixed(3), mean: +(v.reduce((a, b) => a + b, 0) / v.length).toFixed(3), p90: +v[Math.floor(0.9 * v.length)]!.toFixed(3) }; };
  console.log("MARKS", JSON.stringify({ n: m.length, host: st("host"), between: st("between"), firstSubmit: st("firstSubmit") })); }
if (aheadAB) { const st = (v: number[]) => { const s = [...v].sort((a, b) => a - b); return { n: v.length, p50: +s[s.length >> 1]!.toFixed(3), p90: +s[Math.floor(0.9 * s.length)]!.toFixed(3), mean: +(v.reduce((a, b) => a + b, 0) / v.length).toFixed(3) }; };
  console.log("AHEAD_AB", JSON.stringify({ block: aheadAB, on: st(aheadPeriods.on), off: st(aheadPeriods.off) })); }
if (probeAllAB) { const st = (v: number[]) => { const s = [...v].sort((a, b) => a - b); return { n: v.length, p50: +s[s.length >> 1]!.toFixed(3), mean: +(v.reduce((a, b) => a + b, 0) / v.length).toFixed(3) }; };
  console.log("PROBE_ALL_AB", JSON.stringify({ block: probeAllAB, every: st(probeAllPeriods.every), sampled: st(probeAllPeriods.sampled) })); }
console.log("SPLIT", JSON.stringify(Object.fromEntries(keys.map(k => [k, { mean: +(tail.reduce((a, r) => a + r[k], 0) / tail.length).toFixed(2), p50: q(k, .5), p90: q(k, .9) }]))));
}
if (process.env.QUEUELOG) writeFileSync(resolve(outDir, "queue.log"), queueLog.map((l, i) => `## ${i - 1}\n${(l ?? []).join("\n")}`).join("\n") + "\n");
writeFileSync(resolve(outDir, `report-${planName}.json`), JSON.stringify({ ...report, rows }, null, 1));
console.log("AHEAD", JSON.stringify({ framesExtractedAhead: internals.waterPipeline?.framesExtractedAhead ?? 0, extractions: internals.waterPipeline?.extractionCount ?? 0 }));
console.log("SHADE", JSON.stringify({ ...shadeStats, meanArea: shadeStats.partial ? shadeStats.area / shadeStats.partial : 0 }));
console.log("REPORT", JSON.stringify(report));
await host.dispose(); renderer.destroy?.();
process.exit(0);
