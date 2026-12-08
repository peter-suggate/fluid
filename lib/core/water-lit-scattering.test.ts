/** The water body's in-scattering, lit (webgpu-lighting.ts waterScatterFluence, waterLitInScatter; the composite's
 * waterInScatter): a single-scattering albedo scatters the scene's sun and sky, each extinguished by the scatterer's
 * depth below the surface. The unlit model added the same radiance in sun, shade and night, so thick water read as a
 * fixed dark tint whatever lit the set. Probe: clean-water slabs under the default sky, in shade and at night, viewed
 * edge on and from above, at thicknesses from a centimetre to a metre. */
import assert from "node:assert/strict";
import test from "node:test";
import { compositeShader } from "./webgpu-water-pipeline";
import { packWaterSceneOptics, resolveWaterKeyLight, resolveWaterOptics, WATER_OPTICS, WATER_SCATTER_ALBEDO_DEFAULT, waterLitInScatter, waterScatterAlbedoFor, waterScatterFluence, type LinearRgb } from "./webgpu-lighting";

// The default environment preset (webgpu-environments.ts, preset 0): its sun, and its sky at the zenith (the sky's
// zenith colour plus the sun lobe's 15th-power term, as environmentLight(up) evaluates it).
const keyDirection: LinearRgb = [-0.45, 0.86, 0.28];
const key: LinearRgb = [1, 0.86, 0.62];
const lobe = Math.pow(0.86 / Math.hypot(...keyDirection), 15) * 0.22;
const sky: LinearRgb = [0.46 + lobe, 0.58 + 0.86 * lobe, 0.43 + 0.62 * lobe];
const scale = (v: LinearRgb, s: number): LinearRgb => [v[0] * s, v[1] * s, v[2] * s];
const absorption = WATER_OPTICS.absorption;

test("the optics resolve the in-scattering: lit only where a document authors an albedo; every other look unchanged", () => {
  // Opt-in: a document with no albedo keeps the unlit radiance it had (authored, or the table's), bit for bit.
  const none = resolveWaterOptics();
  assert.equal(none.scatterLit, false);
  assert.deepEqual(none.scatter, [...WATER_OPTICS.scatter]);
  assert.equal(none.aerationInBody, false, "the in-body aeration is opt-in too");
  assert.equal(resolveWaterOptics({ aerationInBody: true }).aerationInBody, true);
  const key = resolveWaterKeyLight();
  const packed = packWaterSceneOptics(none, key), legacyPacked = packWaterSceneOptics(resolveWaterOptics({ scatter: [0.009, 0.17, 0.14] }), key);
  assert.deepEqual([...packed.slice(4, 7)].map(v => +v.toFixed(6)), [...WATER_OPTICS.scatter].map(v => +v.toFixed(6)));
  assert.deepEqual([packed[30], packed[31], legacyPacked[30], legacyPacked[31]], [0, 0, 0, 0], "lane 7's flags off: the shader takes the unlit, overlay paths");
  const albedo = resolveWaterOptics({ scatterAlbedo: [0.1, 0.4, 0.5] });
  assert.equal(albedo.scatterLit, true); assert.deepEqual(albedo.scatter, [0.1, 0.4, 0.5]);
  const legacy = resolveWaterOptics({ scatter: [0.009, 0.17, 0.14] });
  assert.equal(legacy.scatterLit, false); assert.deepEqual(legacy.scatter, [0.009, 0.17, 0.14]);
  assert.equal(resolveWaterOptics({ scatter: [0.009, 0.17, 0.14], scatterAlbedo: [0.1, 0.4, 0.5] }).scatterLit, true, "the albedo wins");
  // An albedo of one or more (a medium that scatters more than it extinguishes) is refused: the look stays unlit.
  assert.equal(resolveWaterOptics({ scatterAlbedo: [0.1, 1, 0.5] }).scatterLit, false);
});

test("lit: the default albedo returns the unlit radiance under the default sky, and follows the set's light", () => {
  const deep = (F: ReturnType<typeof waterScatterFluence>, descent = 0, L = 1e3) => waterLitInScatter(WATER_SCATTER_ALBEDO_DEFAULT, absorption, F, L, descent);
  const lit = waterScatterFluence(keyDirection, key, sky, WATER_OPTICS.indexOfRefraction);
  // Calibration: a horizontal view into deep water under the default preset is the unlit table's radiance.
  deep(lit).forEach((v, c) => assert.ok(Math.abs(v - WATER_OPTICS.scatter[c]!) < 2e-4, `channel ${c}: ${v} against ${WATER_OPTICS.scatter[c]}`));
  // Shade (the sun blocked, the sky kept) and dusk (both at a quarter) take less; night (the sun set, no sky) none.
  const shade = waterScatterFluence(keyDirection, [0, 0, 0], sky, 1.333);
  const dusk = waterScatterFluence(keyDirection, scale(key, 0.25), scale(sky, 0.25), 1.333);
  const night = waterScatterFluence([0.3, -0.5, 0.1], key, [0, 0, 0], 1.333);
  const [s, d, n] = [deep(shade), deep(dusk), deep(night)];
  for (let c = 0; c < 3; c++) {
    assert.ok(s[c]! < 0.8 * WATER_OPTICS.scatter[c]!, `shade ${c}`);
    assert.ok(Math.abs(d[c]! - 0.25 * WATER_OPTICS.scatter[c]!) < 1e-4, `dusk ${c}: a quarter of the light, a quarter of the glow`);
    assert.equal(n[c], 0, `night ${c}`);
  }
  console.log("WATER_LIT_SCATTER", JSON.stringify({ albedo: WATER_SCATTER_ALBEDO_DEFAULT, deepEdgeOn: deep(lit).map(v => +v.toFixed(4)), shade: s.map(v => +v.toFixed(4)), dusk: d.map(v => +v.toFixed(4)) }));
});

test("conversion: a look's unlit scatter, converted, matches edge on; a still pool seen from the play camera is darker", () => {
  const F = waterScatterFluence(keyDirection, key, sky, 1.333);
  const converted = waterScatterAlbedoFor(WATER_OPTICS.scatter, F)!;
  converted.forEach((a, c) => assert.ok(Math.abs(a - WATER_SCATTER_ALBEDO_DEFAULT[c]!) < 5e-4, `the default's albedo, channel ${c}: ${a}`));
  assert.equal(waterScatterAlbedoFor(WATER_OPTICS.scatter, waterScatterFluence([0.3, -0.5, 0.1], key, [0, 0, 0], 1.333)), undefined, "no light, no albedo");
  // A still pool 0.3 m deep over a dark floor (a Canal pool), seen from a play camera's elevations: the converted look's
  // body glow against the unlit look's. The ray refracts in (cos θ_r from the elevation) and its in-water path to the
  // floor is depth / cos θ_r. This is why converting cannot be automatic: no albedo matches the unlit look at every
  // view or in every light (shade, deep water), so an unconverted look stays on the unlit path, unchanged, and each game
  // adopts the field after review. Measured: a shallow pool is within a few percent (red, the most absorbed, ~7 %); a
  // 3 m pool is 0.6 (red) to 0.9 (blue) of the unlit look.
  const ratios: Record<string, number[]> = {};
  for (const [depth, elevationDeg] of [[0.3, 15], [0.3, 35], [0.3, 55], [0.3, 90], [3, 55], [3, 90]] as const) {
    const e = elevationDeg * Math.PI / 180, cr = Math.sqrt(1 - Math.cos(e) ** 2 / (1.333 * 1.333)), L = depth / cr;
    const lit = waterLitInScatter(converted, WATER_OPTICS.absorption, F, L, cr);
    const unlit = WATER_OPTICS.scatter.map((s, c) => s * (1 - Math.exp(-WATER_OPTICS.absorption[c]! * L)));
    ratios[`${depth}m@${elevationDeg}deg`] = lit.map((v, c) => +(v / unlit[c]!).toFixed(3));
    lit.forEach((v, c) => assert.ok(v < unlit[c]! && v > 0.4 * unlit[c]!, `${depth} m at ${elevationDeg}°, channel ${c}: lit ${v} against unlit ${unlit[c]}`));
    if (depth === 0.3) lit.forEach((v, c) => assert.ok(v > 0.9 * unlit[c]!, `a shallow pool converts closely: ${elevationDeg}°, channel ${c}`));
  }
  console.log("WATER_LIT_STILL_POOL", JSON.stringify({ litOverUnlit: ratios }));
});

test("depth: deep water seen from above is darker than a sheet seen edge on; colour grows with thickness and converges", () => {
  const F = waterScatterFluence(keyDirection, key, sky, 1.333);
  const ab: LinearRgb = [7.2, 1.35, 1.65], albedo: LinearRgb = [0.03, 0.5, 0.45];
  const edgeOn = (L: number) => waterLitInScatter(albedo, ab, F, L, 0);
  const above = (L: number) => waterLitInScatter(albedo, ab, F, L, 1);
  // Deep: the light reaching a scatterer at depth d is down by e^(−σ g d), so a vertical view's glow is the
  // horizontal's over (1 + g): 1 / 2.09 for the sun (g = 1 / cos θ_r), 1 / 2.2 for the sky.
  const deepEdge = edgeOn(50), deepAbove = above(50);
  for (let c = 0; c < 3; c++) {
    const r = deepAbove[c]! / deepEdge[c]!;
    assert.ok(r > 1 / 2.25 && r < 1 / 2.05, `channel ${c}: from above ${r.toFixed(3)} of edge on`);
  }
  // Thickness: a centimetre sheet carries almost no body colour; it grows monotonically toward the deep limit.
  let last = [0, 0, 0];
  for (const L of [0.01, 0.03, 0.1, 0.3, 1, 3, 6]) {
    const v = edgeOn(L);
    v.forEach((x, c) => { assert.ok(x >= last[c]!, `monotone in thickness, channel ${c} at ${L} m`); assert.ok(x <= deepEdge[c]! + 1e-12); });
    last = v;
  }
  assert.ok(edgeOn(0.01)[1]! < 0.02 * deepEdge[1]!, "a 1 cm sheet: under 2 % of the deep glow");
  assert.ok(Math.abs(edgeOn(6)[1]! - deepEdge[1]!) < 1e-3 * deepEdge[1]!, "6 m of green converges to the deep glow");
});

// The composite's WGSL, lifted, evaluated on the GPU against the CPU model above.
const lift = (name: string) => {
  const at = compositeShader.indexOf(`fn ${name}(`);
  assert.ok(at >= 0, `composite holds ${name}`);
  const one = compositeShader.indexOf("\n", at);
  const head = compositeShader.slice(at, one);
  return head.endsWith("}") && head.split("{").length === head.split("}").length ? head : compositeShader.slice(at, compositeShader.indexOf("\n}\n", at) + 2);
};

test("the composite: every water leg goes through the lit body transmission", () => {
  assert.equal((compositeShader.match(/[^ ]unifiedAbsorbingTransmission\(/g) ?? []).length, 0, "no unlit leg left (the library's definition aside)");
  assert.ok(compositeShader.includes("return mix(environment,waterBodyTransmission(dry,hit.z,direction),traced);"), "the internal reflection's leg");
  assert.ok(compositeShader.includes("let refracted=waterBodyTransmission(transmitted,thickness,inside);"), "the rear interval");
  assert.ok(compositeShader.includes("aeratedBody(waterBodyTransmission(transmittedScene,thickness,inside),air)"), "the front interval");
});

test("GPU: the composite's waterInScatter is the CPU model", { skip: !process.env.WEBGPU_NODE_MODULE }, async () => {
  const { withUniformDevice } = await import("../../tests/helpers/uniform-geometric");
  const consts = ["WATER_SKY_TRANSMITTANCE", "WATER_SKY_PATH_PER_DEPTH"].map(n => { const m = new RegExp(`const ${n}:f32=[^;]+;`).exec(compositeShader); assert.ok(m); return m[0]; }).join("\n");
  const ab: LinearRgb = [7.2, 1.35, 1.65], albedo: LinearRgb = [0.03, 0.5, 0.45];
  // distance (m), direction x, y, z (unused: nought), unlit.
  const cases: [number, number, number, number, number][] = [[0.01, 1, 0, 0, 0], [0.1, 0, 1, 0, 0], [0.5, 0.6, -0.8, 0, 0], [2, 0, -1, 0, 0], [0.3, 0.2, -0.9, 0, 1]];
  await withUniformDevice("Water lit in-scattering", async device => {
    const code = `${consts}
fn waterIndexOfRefraction()->f32{return 1.333;}
fn waterKeyDirection()->vec3f{return vec3f(${keyDirection.join(",")});}
fn waterKeyColor()->vec3f{return vec3f(${key.join(",")});}
fn waterEnvironmentRadiance(direction:vec3f)->vec3f{return vec3f(${sky.join(",")});}
fn waterAbsorption()->vec3f{return vec3f(${ab.join(",")});}
fn waterScatter()->vec3f{return vec3f(${albedo.join(",")});}
var<private> lit:bool;
fn waterScatterLit()->bool{return lit;}
${lift("dielectricInterfaceReflectance")}
${lift("waterSunFluence")}
${lift("waterSkyFluence")}
${lift("waterInScatter")}
@group(0) @binding(0) var<storage,read> input:array<vec4f>;
@group(0) @binding(1) var<storage,read_write> output:array<vec4f>;
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id:vec3u){let c=input[id.x];lit=c.w>0.5;output[id.x]=vec4f(waterInScatter(c.x,normalize(vec3f(c.y,c.z,1e-6))),0.0);}`;
    const module = device.createShaderModule({ code });
    const info = await module.getCompilationInfo();
    assert.deepEqual(info.messages.filter(m => m.type === "error").map(m => m.message), []);
    // Each row: distance, the direction's x and y (z nought), lit.
    const rows = cases.map(([L, x, y, , unlit]) => [L, x, y, unlit ? 0 : 1]);
    const input = device.createBuffer({ size: rows.length * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(input, 0, new Float32Array(rows.flat()));
    const output = device.createBuffer({ size: rows.length * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const read = device.createBuffer({ size: rows.length * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint: "main" } });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: input } }, { binding: 1, resource: { buffer: output } }] }));
    pass.dispatchWorkgroups(rows.length); pass.end();
    encoder.copyBufferToBuffer(output, 0, read, 0, rows.length * 16);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const got = new Float32Array(read.getMappedRange().slice(0));
    read.unmap(); input.destroy(); output.destroy(); read.destroy();
    const F = waterScatterFluence(keyDirection, key, sky, 1.333);
    rows.forEach(([L, x, y, isLit], i) => {
      const dir = [x!, y!, 1e-6]; const n = Math.hypot(...dir); const descent = -dir[1]! / n;
      const want = isLit ? waterLitInScatter(albedo, ab, F, L!, descent) : albedo.map((w, c) => w * (1 - Math.exp(-ab[c]! * L!)));
      for (let c = 0; c < 3; c++) assert.ok(Math.abs(got[4 * i + c]! - want[c]!) < 1e-5 + 1e-4 * want[c]!, `case ${i} channel ${c}: GPU ${got[4 * i + c]} against ${want[c]}`);
    });
  });
});
