import assert from "node:assert/strict";
import test from "node:test";
import { compositeShader } from "../lib/core/webgpu-water-pipeline";
import { unifiedDisplayTransferShaderLibrary } from "../lib/core/webgpu-lighting";

// Production WGSL, lifted out of the layered water composite: the display finish, the aeration term and its constants.
const line = (pattern: RegExp) => {
  const found = pattern.exec(compositeShader);
  assert.ok(found, `composite shader holds ${pattern}`);
  return found[0];
};
const finish = line(/fn finish\(color:vec3f,ndc:vec2f\)->vec4f\{[^\n]+\}/);
const aerated = line(/fn aerated\(color:vec3f,ndc:vec2f\)->vec3f\{[^\n]+\}/);
const aerationCover = line(/fn aerationCover\(ndc:vec2f\)->f32\{[^\n]+\}/);
const aerationRadiance = line(/fn aerationRadiance\(\)->vec3f\{[^\n]+\}/);
const finishAerated = line(/fn finishAerated\(color:vec3f,ndc:vec2f\)->vec4f\{[^\n]+\}/);
const albedo = line(/const WATER_AERATION_ALBEDO:f32=[^;]+;/), cover = line(/const WATER_AERATION_COVER:f32=[^;]+;/);

test("every shaded composite return lights aeration; the wireframe view does not; a water pixel's air is in its body where the look opts in", () => {
  const main = compositeShader.slice(compositeShader.indexOf("@fragment fn fragmentMain("));
  const dry = compositeShader.slice(compositeShader.indexOf("@fragment fn dryCompositeMain("), compositeShader.indexOf("@fragment fn fragmentMain("));
  assert.equal((main.match(/return finish\(/g) ?? []).length, 2, "the wireframe background, and the water pixel aerated in its body (opt-in)");
  assert.match(main, /if\(wireframeOnly>\.5\)\{return finish\(scene\.rgb,ndc\);\}/);
  assert.equal((main.match(/return finishAerated\(/g) ?? []).length, 5, "the dry returns (spray over the dry scene), and the water pixel of a look that keeps the overlay");
  assert.match(dry, /return finishAerated\(/);
  // The water pixel of a look that opts in (aerationInBody): the bubbles scatter inside the transmitted light, then the
  // surface's Fresnel reflection and highlight go on top; the pixel is finished without a second, overlaid cloud. A
  // look that does not opt in has no cover in its body (aeratedBody(x, 0) returns x) and keeps the overlay, as before.
  assert.ok(main.includes("let air=select(0.0,aerationCover(ndc),waterAerationInBody());\n  let refracted=aeratedBody(waterBodyTransmission(transmittedScene,thickness,inside),air);"));
  assert.ok(main.indexOf("aeratedBody(waterBodyTransmission(") < main.indexOf("var water=mix(refracted,reflected,fresnel);"));
  assert.ok(main.indexOf("var water=mix(refracted,reflected,fresnel);") < main.indexOf("water+=waterKeyColor()*unifiedWaterSpecular("));
  assert.ok(main.includes("if(thinBoundaryFilm){water=mix(aeratedBody(transmittedScene,air),water,smoothstep(.015,.25,filmDensity));}\n  if(waterAerationInBody()){return finish(water,ndc);}\n  return finishAerated(water,ndc);\n}"));
  assert.match(compositeShader, /fn aeratedBody\(transmitted:vec3f,cover:f32\)->vec3f\{if\(!\(cover>0\.0\)\)\{return transmitted;\}/);
});

// The production vertex: uv has y one at the top, as VOut's does.
const vertex = `struct V{@builtin(position) position:vec4f,@location(0) uv:vec2f}
@vertex fn vertex(@builtin(vertex_index) i:u32)->V{let p=array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3))[i];return V(vec4f(p,0,1),p*.5+.5);}`;
const SIZE = 32;
/** Foam lies in texels [8,16) x [20,28) at this optical depth. */
const FOAM = { x0: 8, x1: 16, y0: 20, y1: 28, depth: 1.5 };
const half = (value: number) => value === 0 ? 0 : value === 1 ? 0x3c00 : value === 1.5 ? 0x3e00 : Number.NaN;
const key = [3, 2.8, 2.5], keyDirection = [0.3, 0.8, 0.2], sky = [0.4, 0.5, 0.7];

async function draw(device: GPUDevice, module: GPUShaderModule, entryPoint: string, raw: boolean, foam: GPUTexture, sampler: GPUSampler) {
  const format = raw ? "rgba32float" : "rgba8unorm";
  const target = device.createTexture({ size: [SIZE, SIZE], format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const pixelBytes = raw ? 16 : 4, pitch = Math.ceil(SIZE * pixelBytes / 256) * 256;
  const read = device.createBuffer({ size: pitch * SIZE, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const pipeline = await device.createRenderPipelineAsync({ layout: "auto", vertex: { module, entryPoint: "vertex" },
      fragment: { module, entryPoint, constants: { linearHdrOutput: raw ? 1 : 0 }, targets: [{ format }] } });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({ colorAttachments: [{ view: target.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 0 } }] });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
      ...(entryPoint === "current" ? [{ binding: 0, resource: foam.createView() }, { binding: 1, resource: sampler }] : []),
    ] }));
    pass.draw(3); pass.end();
    encoder.copyTextureToBuffer({ texture: target }, { buffer: read, bytesPerRow: pitch }, [SIZE, SIZE]);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const mapped = read.getMappedRange(), out = new Uint32Array(SIZE * SIZE * 4 / (raw ? 1 : 4));
    const words = pixelBytes / 4;
    for (let y = 0; y < SIZE; y++) out.set(new Uint32Array(mapped, y * pitch, SIZE * words), y * SIZE * words);
    read.unmap();
    return { bits: out, floats: new Float32Array(out.buffer) };
  } finally { read.destroy(); target.destroy(); }
}

test("GPU: the aerated composite is bit-identical where the whitewater depth is zero, and foam-lit where it is not", {
  skip: !process.env.WEBGPU_NODE_MODULE,
}, async () => {
  const { withUniformDevice } = await import("./helpers/uniform-geometric");
  await withUniformDevice("Water aeration composite", async device => {
    const module = device.createShaderModule({ code: `${unifiedDisplayTransferShaderLibrary}${vertex}
    override linearHdrOutput:f32=0;
    fn waterDisplayExposure()->f32{return 1.0;}fn waterDisplayToneCurve()->u32{return 0u;}fn waterDisplayWhiteBalance()->vec3f{return vec3f(1);}
    fn waterKeyColor()->vec3f{return vec3f(${key.join(",")});}
    fn waterKeyDirection()->vec3f{return vec3f(${keyDirection.join(",")});}
    fn waterEnvironmentRadiance(direction:vec3f)->vec3f{return vec3f(${sky.join(",")})*max(direction.y,0.0);}
    @group(0) @binding(0) var aerationDepth:texture_2d<f32>;
    @group(0) @binding(1) var linearSampler:sampler;
    ${albedo}${cover}
    ${finish}
    ${aerationCover}
    ${aerationRadiance}
    ${aerated}
    ${finishAerated}
    // An HDR answer that differs in every pixel and channel.
    fn answer(p:vec2f)->vec3f{return vec3f(fract(p.x*.37+p.y*.11),fract(p.y*.53+.2),fract((p.x+2.0*p.y)*.071))*vec3f(4.0,1.5,.6);}
    @fragment fn current(v:V)->@location(0) vec4f{return finishAerated(answer(v.position.xy),v.uv*2.0-1.0);}
    @fragment fn old(v:V)->@location(0) vec4f{return finish(answer(v.position.xy),v.uv*2.0-1.0);}` });
    const info = await module.getCompilationInfo();
    assert.deepEqual(info.messages.filter(m => m.type === "error").map(m => m.message), []);
    const sampler = device.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge" });
    const texture = (foamed: boolean) => {
      const t = device.createTexture({ size: [SIZE, SIZE], format: "rgba16float", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      const data = new Uint16Array(SIZE * SIZE * 4);
      if (foamed) for (let y = FOAM.y0; y < FOAM.y1; y++) for (let x = FOAM.x0; x < FOAM.x1; x++) data.set([half(1), half(1), half(1), half(FOAM.depth)], (y * SIZE + x) * 4);
      device.queue.writeTexture({ texture: t }, data, { bytesPerRow: SIZE * 8 }, [SIZE, SIZE]);
      return t;
    };
    const none = texture(false), foam = texture(true);
    try {
      for (const raw of [false, true]) {
        const old = await draw(device, module, "old", raw, none, sampler);
        // No whitewater anywhere: every pixel, bit for bit.
        assert.deepEqual((await draw(device, module, "current", raw, none, sampler)).bits, old.bits, `zero depth, ${raw ? "HDR" : "graded"}`);
        const lit = await draw(device, module, "current", raw, foam, sampler);
        const words = raw ? 4 : 1;
        let changed = 0;
        for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
          const at = (y * SIZE + x) * words;
          const same = Array.from({ length: words }, (_, c) => lit.bits[at + c] === old.bits[at + c]).every(Boolean);
          // A pixel whose bilinear footprint holds no foam texel (one texel of margin) is unchanged bit for bit.
          const clear = x < FOAM.x0 - 1 || x > FOAM.x1 || y < FOAM.y0 - 1 || y > FOAM.y1;
          if (clear) assert.ok(same, `pixel ${x},${y} with no whitewater changed (${raw ? "HDR" : "graded"})`);
          const inside = x > FOAM.x0 && x < FOAM.x1 - 1 && y > FOAM.y0 && y < FOAM.y1 - 1;
          if (inside) { assert.ok(!same, `foam pixel ${x},${y} unchanged`); changed++; }
          if (inside && raw) {
            // Diffuse foam facing the sky: albedo (key cos / pi + sky), over 0.8 (1 - e^-depth) of the pixel.
            const vignette = 1, coverage = 0.8 * (1 - Math.exp(-FOAM.depth));
            const p = [x + 0.5, y + 0.5], frac = (v: number) => v - Math.floor(v);
            const water = [frac(p[0]! * .37 + p[1]! * .11) * 4, frac(p[1]! * .53 + .2) * 1.5, frac((p[0]! + 2 * p[1]!) * .071) * .6];
            for (let c = 0; c < 3; c++) {
              const foamed = 0.8 * (key[c]! * keyDirection[1]! / Math.PI + sky[c]!);
              const expected = (water[c]! + (foamed - water[c]!) * coverage) * vignette;
              assert.ok(Math.abs(lit.floats[at + c]! - expected) < 2e-4 * Math.max(1, expected), `foam ${x},${y} channel ${c}: ${lit.floats[at + c]} vs ${expected}`);
            }
          }
        }
        assert.ok(changed > 0);
      }
    } finally { none.destroy(); foam.destroy(); }
  });
});
