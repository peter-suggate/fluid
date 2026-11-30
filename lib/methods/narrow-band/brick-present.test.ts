// The presentation's list copy (lane H3, 2026-12-01; brick-present.ts): the diff passes find the bricks whose inputs
// moved since the last copy and rewrite those alone, so the presented field must be the full rewrite's bit for bit.
//
// CPU: the diff kernel's text (the slot liveness, both pages of a moved slot, the 6^3 page halo and the 27 brick halo)
// and the full rewrite's switch.
//
// GPU (WEBGPU_NODE_MODULE): one engine, two presentations of it (the full rewrite, NB_BRICK_PRESENT_FULL's, and the
// list copy) copied after every presented step; a GPU compare checks every texel of vertexPhi and volume and every
// `shown` word bit for bit:
// - the 1x deep lake with a drop at step 151 (its splash: F bricks arriving and leaving) and calm columns on (the
//   certificate demotes the slabs to HF and the drop promotes its reach): 250 steps;
// - the dam's front (F-heavy: pages claimed, moved between slots and freed, F bricks arriving and leaving): 60 steps,
//   the last 30 presented every other step (a copy over two steps' changes).
// The tallies (pages freed, moved, F arrivals and leaves, HF entries and leaves) assert each event happened.
import assert from "node:assert/strict";
import test from "node:test";
import { BrickLayout, F_CLASS, NONE, REC } from "./brick-abi";
import { BrickEngine } from "./brick-engine";
import { BrickPresentation, WGSL_DIFF, brickPresentFullDefault } from "./brick-present";
import { brickSceneSetup } from "./brick-scene";
import { fluidStagesAt } from "./brick-fluid-stages";
import { compositeMGPCG } from "./brick-pressure-solver";
import { snapshot } from "./brick-readback";
import { getMethod } from "../../core/method-registry";
import { resolveMethodValues } from "../../core/method-contract";
import { sceneDocument } from "../../core/scene-definition";
import { getSceneDefinition } from "../../core/scenes";
import { deepLakeId } from "../../core/deep-lake-scene";
import "../index";

const GPU = { skip: !process.env.WEBGPU_NODE_MODULE };
const METHOD = "uniform-narrow-band-flip";

test("brick presentation: the diff passes' text (slot liveness, moved pages both ends, the halos) and the full switch", () => {
  const L = new BrickLayout({ lattice: [64, 64, 64], f: 64, c: 8, b: 1, k: 0, particles: 1 << 10 });
  const code = WGSL_DIFF(L, [64, 64, 64]);
  assert.match(code, /if\(nbCSlotOfPage\(nbKeyCoord\(k\)\)==s\)\{cur=k;\}/, "a C slot is live where the directory names it");
  assert.match(code, /if\(nbFSlotOfBrick\(nbKeyCoord\(k\)\)==s\)\{cur=k;\}/, "an F slot is live where FLAT names it");
  assert.match(code, /if\(cur!=NB_NONE\)\{presentMarkV\(4\*nbKeyCoord\(cur\)\+o\);\}\s*if\(old!=NB_NONE\)\{presentMarkV\(4\*nbKeyCoord\(old\)\+o\);\}/, "a moved page marks where it is and where it was");
  assert.match(code, /i<216u/, "a page's halo: bricks 4p - 1 .. 4p + 4");
  assert.match(code, /const NB_PV:vec3i=vec3i\(9,9,9\);/, "the vertex cover: the lattice's bricks and the upper vertex row");
  const was = process.env.NB_BRICK_PRESENT_FULL;
  try {
    delete process.env.NB_BRICK_PRESENT_FULL; assert.equal(brickPresentFullDefault(), false);
    process.env.NB_BRICK_PRESENT_FULL = "1"; assert.equal(brickPresentFullDefault(), true);
  } finally { if (was === undefined) delete process.env.NB_BRICK_PRESENT_FULL; else process.env.NB_BRICK_PRESENT_FULL = was; }
});

const engineFor = (scene: ReturnType<typeof sceneDocument>, definition: ReturnType<typeof getSceneDefinition>) => {
  const method = getMethod(METHOD), profile = definition.methodProfile, quality = profile?.methodId === METHOD ? profile.quality : "balanced";
  const values = resolveMethodValues(method, quality, { ...method.appDefaults, ...(profile?.methodId === METHOD ? profile.overrides : {}), engine: "brick" });
  const { setup: s, gaps } = brickSceneSetup(scene, values);
  assert.ok(s, gaps.join("; "));
  const create = (device: GPUDevice, label: string) => BrickEngine.create(device, {
    lattice: s.lattice, ...(s.box ? { box: s.box } : {}), ...(s.openTop ? { openTop: true } : {}), ...(s.openSides ? { openSides: true } : {}), farPhi: s.farPhi, h_m: s.h_m, dt_s: s.dt_s, gravity_mps2: s.gravity_mps2,
    capacities: s.capacities, liquid: s.liquid, initial: s.initial, ...(s.initialVelocity ? { initialVelocity: s.initialVelocity } : {}), ...(s.sources ? { sources: s.sources } : {}), liveDrops: true,
    solver: compositeMGPCG(), stages: fluidStagesAt(true), values: values as Record<string, unknown>, label, particles: { bandDepth: s.particleBandDepth },
    fluid: { density_kg_m3: s.density_kg_m3, viscosity_Pa_s: s.viscosity_Pa_s, surfaceTension_N_m: s.surfaceTension_N_m },
    ...(s.staticMask ? { staticMask: s.staticMask } : {}), ...(s.staticsDeferred ? { staticsDeferred: true } : {}), ...(s.terrain ? { terrain: s.terrain } : {}), ...(s.boundary ? { boundary: s.boundary } : {}),
    ...(s.bootBricks && s.bootPages ? { bootSet: { bricks: s.bootBricks, pages: s.bootPages } } : {}),
  });
  return { s, create };
};

// A bitwise compare of two presentations: mismatching texels of vertexPhi and volume and words of `shown`, and the
// first mismatch's linear index in each.
const COMPARE = /* wgsl */`
@group(0) @binding(0) var a:texture_3d<f32>;
@group(0) @binding(1) var b:texture_3d<f32>;
@group(0) @binding(2) var<storage,read_write> out:array<atomic<u32>>;
@group(0) @binding(3) var<storage,read> sa:array<u32>;
@group(0) @binding(4) var<storage,read> sb:array<u32>;
@compute @workgroup_size(4,4,4) fn texels(@builtin(global_invocation_id) g:vec3u){
  let n=textureDimensions(a);if(any(g>=n)){return;}
  let x=bitcast<u32>(textureLoad(a,g,0).x);let y=bitcast<u32>(textureLoad(b,g,0).x);
  if(x!=y){atomicAdd(&out[0],1u);atomicMin(&out[1],g.x+n.x*(g.y+n.y*g.z));}
}
@compute @workgroup_size(64) fn words(@builtin(global_invocation_id) g:vec3u){
  if(g.x>=arrayLength(&sa)){return;}
  if(sa[g.x]!=sb[g.x]){atomicAdd(&out[0],1u);atomicMin(&out[1],g.x);}
}`;

async function comparer(device: GPUDevice, a: BrickPresentation, b: BrickPresentation) {
  const module = device.createShaderModule({ code: COMPARE });
  const [texels, words] = await Promise.all([
    device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint: "texels" } }),
    device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint: "words" } })]);
  const out = device.createBuffer({ size: 520, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  const read = device.createBuffer({ size: 24, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  // a binding a compare, at the storage offset alignment
  const slice = (i: number) => ({ buffer: out, offset: 256 * i, size: 8 });
  const tex = (t: GPUTexture, u: GPUTexture, i: number) => device.createBindGroup({ layout: texels.getBindGroupLayout(0), entries: [
    { binding: 0, resource: t.createView() }, { binding: 1, resource: u.createView() }, { binding: 2, resource: slice(i) }] });
  const groups = [tex(a.vertexPhi, b.vertexPhi, 0), tex(a.volume, b.volume, 1)];
  const shown = device.createBindGroup({ layout: words.getBindGroupLayout(0), entries: [
    { binding: 2, resource: slice(2) }, { binding: 3, resource: { buffer: a.shown } }, { binding: 4, resource: { buffer: b.shown } }] });
  return {
    async run(): Promise<{ vertex: [number, number]; volume: [number, number]; shown: [number, number] }> {
      for (let i = 0; i < 3; i++) device.queue.writeBuffer(out, 256 * i, new Uint32Array([0, NONE]));
      const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
      pass.setPipeline(texels);
      for (const [i, t] of [a.vertexPhi, a.volume].entries()) { pass.setBindGroup(0, groups[i]!); pass.dispatchWorkgroups(Math.ceil(t.width / 4), Math.ceil(t.height / 4), Math.ceil(t.depthOrArrayLayers / 4)); }
      pass.setPipeline(words); pass.setBindGroup(0, shown); pass.dispatchWorkgroups(Math.ceil(a.shown.size / 4 / 64));
      pass.end(); for (let i = 0; i < 3; i++) enc.copyBufferToBuffer(out, 256 * i, read, 8 * i, 8); device.queue.submit([enc.finish()]);
      await read.mapAsync(GPUMapMode.READ); const w = new Uint32Array(read.getMappedRange().slice(0)); read.unmap();
      return { vertex: [w[0]!, w[1]!], volume: [w[2]!, w[3]!], shown: [w[4]!, w[5]!] };
    },
    destroy() { out.destroy(); read.destroy(); },
  };
}

interface Tally { steps: number; presented: number; freed: number; moved: number; claimed: number; fIn: number; fOut: number; hfIn: number; hfOut: number; listV: number; listC: number; bricks: number }

/** Step `steps`, copying both presentations after each presented step and comparing them bit for bit. */
async function run(name: string, device: GPUDevice, e: BrickEngine, full: BrickPresentation, list: BrickPresentation, steps: number,
  o: { presented?: (k: number) => boolean; before?: (k: number) => void; hf?: boolean } = {}): Promise<Tally> {
  const cmp = await comparer(device, full, list);
  const t: Tally = { steps, presented: 0, freed: 0, moved: 0, claimed: 0, fIn: 0, fOut: 0, hfIn: 0, hfOut: 0, listV: 0, listC: 0, bricks: full.shown.size / 4 };
  let keys = await list.slotKeys(), hf = new Set<number>();
  const where = (i: number, t: GPUTexture) => i === NONE ? "-" : `${i % t.width},${Math.floor(i / t.width) % t.height},${Math.floor(i / (t.width * t.height))}`;
  try {
    for (let k = 0; k <= steps; k++) {
      if (k > 0) { o.before?.(k); e.advance(1); }
      if (k > 0 && o.presented && !o.presented(k)) continue;
      const enc = device.createCommandEncoder(); full.encode(enc); list.encode(enc); device.queue.submit([enc.finish()]);
      const r = await cmp.run();
      assert.equal(r.vertex[0], 0, `${name} step ${k}: ${r.vertex[0]} vertexPhi texels differ from the full rewrite (first at ${where(r.vertex[1], full.vertexPhi)})`);
      assert.equal(r.volume[0], 0, `${name} step ${k}: ${r.volume[0]} volume texels differ from the full rewrite (first at ${where(r.volume[1], full.volume)})`);
      assert.equal(r.shown[0], 0, `${name} step ${k}: ${r.shown[0]} shown words differ from the full rewrite (first brick ${r.shown[1]})`);
      t.presented++;
      const sizes = (await list.listSizes())!;
      if (k > 0) { t.listV += sizes[0]; t.listC += sizes[1]; }
      // the slots' moves since the last copy
      const next = (await list.slotKeys())!, prev = keys!;
      const slotOf = (c: Uint32Array) => { const m = new Map<number, number>(); c.forEach((key, s) => { if (key !== NONE) m.set(key, s); }); return m; };
      const was = slotOf(prev.c), now = slotOf(next.c);
      for (const [key, s] of was) { if (!now.has(key)) t.freed++; else if (now.get(key) !== s) t.moved++; }
      for (const key of now.keys()) if (!was.has(key)) t.claimed++;
      next.f.forEach((key, s) => { const old = prev.f[s]!; if (key !== old) { if (key !== NONE) t.fIn++; if (old !== NONE) t.fOut++; } });
      keys = next;
      if (o.hf) {
        const sn = await snapshot(e), now = new Set<number>();
        for (const [key, cs] of sn.pages) if (sn.dir[e.layout.dir.crec + 32 * cs + REC.CLASS]! & F_CLASS.HF) now.add(key);
        for (const key of now) if (!hf.has(key)) t.hfIn++;
        for (const key of hf) if (!now.has(key)) t.hfOut++;
        hf = now;
      }
    }
    await e.assertHealthy();
    // The control: a planted texel in each texture and a planted `shown` word are each one mismatch.
    device.queue.writeTexture({ texture: list.vertexPhi, origin: [3, 2, 1] }, new Float32Array([1234.5]), { bytesPerRow: 4 }, [1, 1, 1]);
    device.queue.writeTexture({ texture: list.volume, origin: [1, 2, 3] }, new Float32Array([0.5]), { bytesPerRow: 4 }, [1, 1, 1]);
    device.queue.writeBuffer(list.shown, 4 * 5, new Uint32Array([7]));
    const planted = await cmp.run(), w = full.vertexPhi.width, h = full.vertexPhi.height, wv = full.volume.width, hv = full.volume.height;
    assert.deepEqual(planted, { vertex: [1, 3 + w * (2 + h * 1)], volume: [1, 1 + wv * (2 + hv * 3)], shown: [1, 5] }, `${name}: the compare finds a planted difference`);
  } finally { cmp.destroy(); }
  return t;
}

const summary = (name: string, t: Tally) => `present list, ${name}: ${t.presented} copies over ${t.steps} steps bit-equal to the full rewrite; ` +
  `pages claimed ${t.claimed}, freed ${t.freed}, moved ${t.moved}; F bricks in ${t.fIn}, out ${t.fOut}; HF entries ${t.hfIn}, leaves ${t.hfOut}; ` +
  `mean list ${(t.listV / t.steps).toFixed(0)} vertex / ${(t.listC / t.steps).toFixed(0)} volume bricks of ${t.bricks}`;

test("brick presentation (GPU): the list copy is the full rewrite's bit for bit, every step, on the lake's drop with calm columns and the dam's front", GPU, async () => {
  const { withUniformDevice } = await import("../../../tests/helpers/uniform-geometric");
  const { fluidLatticeFarPhi } = await import("../../core/initial-liquid-lattice");
  const { brickLiveDrop } = await import("./brick-source");
  const { DEEP_LAKE_DROP_RADIUS_M } = await import("../../core/deep-lake-scene");
  await withUniformDevice("present list lake", async device => {
    const definition = getSceneDefinition(deepLakeId(1)), scene = sceneDocument(definition);
    const boot = (scene.fluid as { initialLiquidVolumes: { center_m: { y: number } }[] }).initialLiquidVolumes[0]!;
    (scene.fluid as { initialLiquidVolumes?: unknown[] }).initialLiquidVolumes = [];
    const { s, create } = engineFor(scene, definition);
    const e = await create(device, "present-lake"), far = fluidLatticeFarPhi(scene), cells = s.presentCells ?? s.lattice;
    const full = await BrickPresentation.create(e, far, cells, true, true, true), list = await BrickPresentation.create(e, far, cells, true, true, false);
    try {
      assert.ok(e.layout.calmCert, "calm columns on (the certificate)");
      const page_m = 32 * s.h_m, c = { x: s.origin_m[0] + 1.5 * page_m, y: boot.center_m.y, z: s.origin_m[2] + 1.5 * page_m };
      const before = (k: number) => { if (k === 151) e.queueDrop(brickLiveDrop({ centre_m: c, radius_m: DEEP_LAKE_DROP_RADIUS_M }, e.nextDropTime(), { lattice: s.lattice, ...(s.box ? { box: s.box } : {}), h_m: s.h_m, origin_m: s.origin_m })); };
      const t = await run("lake", device, e, full, list, 250, { before, hf: true });
      console.log(summary("lake", t));
      assert.ok(t.hfIn > 0 && t.hfOut > 0, "calm columns demoted and promoted");
      assert.ok(t.fIn > 0 && t.fOut > 0, "F bricks arrived and left");
      // the slabs' φ follows η down to their floor (hfPhi) and the page under the surface page churns its deep C words, so
      // about 30% of the lake's bricks change every step (measured 2026-12-01)
      assert.ok(t.listV < t.bricks * t.steps / 2, "the lists follow the change, not the lattice");
    } finally { full.destroy(); list.destroy(); e.destroy(); }
  });
  await withUniformDevice("present list dam", async device => {
    const definition = getSceneDefinition("high-resolution-dam-break"), scene = sceneDocument(definition);
    const { s, create } = engineFor(scene, definition);
    const e = await create(device, "present-dam"), far = fluidLatticeFarPhi(scene), cells = s.presentCells ?? s.lattice;
    const full = await BrickPresentation.create(e, far, cells, true, true, true), list = await BrickPresentation.create(e, far, cells, true, true, false);
    try {
      const t = await run("dam", device, e, full, list, 60, { presented: k => k <= 30 || k % 2 === 0 });
      console.log(summary("dam", t));
      assert.ok(t.freed > 0 && t.claimed > 0, "pages claimed and freed");
      assert.ok(t.moved > 0 || t.freed > 0, "pages moved or freed");
      assert.ok(t.fIn > 0 && t.fOut > 0, "F bricks arrived and left");
    } finally { full.destroy(); list.destroy(); e.destroy(); }
  });
});
