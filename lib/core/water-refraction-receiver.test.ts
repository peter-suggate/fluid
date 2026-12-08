/** The water composite's refracted background: the light a refracted ray brings out of the water comes from where that
 * ray meets the dry scene (refractedReceiverUV, internalReflectionHit's march), not from a point a fixed 0.55 m along it.
 * A CPU mirror of the march on a thin fall a few centimetres in front of a wall (the Canal falls' geometry). */
import assert from "node:assert/strict";
import test from "node:test";
import { compositeShader } from "./webgpu-water-pipeline";

type V3 = [number, number, number];
const add = (a: V3, b: V3, s = 1): V3 => [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a: V3): V3 => { const l = Math.hypot(...a); return [a[0] / l, a[1] / l, a[2] / l]; };
const len = (a: V3) => Math.hypot(...a);
/** GLSL/WGSL refract: incident i, normal n facing it, eta = n1 / n2; zero past the critical angle. */
function refract(i: V3, n: V3, eta: number): V3 {
  const c = dot(n, i), k = 1 - eta * eta * (1 - c * c);
  return k < 0 ? [0, 0, 0] : add([eta * i[0], eta * i[1], eta * i[2]], n, -(eta * c + Math.sqrt(k)));
}

// A pinhole camera at the origin looking down +z, 60° vertical field, 1200 × 720 pixels; a wall at z = 1.2 m.
const W = 1200, H = 720, tanHalf = Math.tan(Math.PI / 6), aspect = W / H, wallZ = 1.2;
const project = (p: V3): [number, number] => [0.5 + 0.5 * p[0] / (p[2] * aspect * tanHalf), 0.5 - 0.5 * p[1] / (p[2] * tanHalf)];
const rayAt = (uv: [number, number]): V3 => norm([(2 * uv[0] - 1) * aspect * tanHalf, (1 - 2 * uv[1]) * tanHalf, 1]);
/** The dry scene's depth (radial distance) at a pixel: the wall. */
const dryDepth = (uv: [number, number]) => { const d = rayAt(uv); return wallZ / d[2]; };
const valid = (uv: [number, number]) => uv[0] >= 0 && uv[0] <= 1 && uv[1] >= 0 && uv[1] <= 1;

/** internalReflectionHit's march: geometrically growing steps from one cell, then bisection; (uv, valid). */
function receiver(origin: V3, dir: V3, cell: number): { uv: [number, number]; ok: boolean } {
  let lo = 0, hi = -1, t = Math.max(cell, 1e-4), overshoot = 0;
  for (let i = 0; i < 11; i++) {
    const p = add(origin, dir, t), uv = project(p);
    if (!valid(uv)) break;
    const behind = len(p) - dryDepth(uv);
    if (behind >= 0) { hi = t; overshoot = behind; break; }
    lo = t; t *= 2;
  }
  if (hi < 0) return { uv: [0, 0], ok: false };
  const bracket = hi - lo;
  for (let i = 0; i < 5; i++) { const mid = 0.5 * (lo + hi), p = add(origin, dir, mid), behind = len(p) - dryDepth(project(p)); if (behind >= 0) { hi = mid; overshoot = behind; } else lo = mid; }
  return { uv: project(add(origin, dir, hi)), ok: overshoot <= bracket };
}

test("the refracted background is the receiver's: a thin fall in front of a wall refracts the wall behind it", () => {
  assert.ok(compositeShader.includes("fn refractedReceiverUV(origin:vec3f,outgoing:vec3f,thickness:f32,cell:f32)->vec2f{\n  let hit=internalReflectionHit(origin,outgoing,cell);\n  if(hit.w>.5){return hit.xy;}"), "the receiver, by the internal reflection's march");
  assert.ok(compositeShader.includes("backgroundUV=refractedReceiverUV(exitPoint,outgoing,thickness,cellSize);}") && compositeShader.includes("let backgroundUV=refractedReceiverUV(back.xyz,outgoing,thickness,cellSize);"), "the front and the rear water interval");
  assert.ok(!compositeShader.includes("backgroundUV=project(exitPoint+outgoing*(.55+.45*thickness));}"), "no fixed throw where a receiver is found");
  // A fall 4 cm in front of the wall, 1 cm thick, its faces tilted by a wobble of up to 12° (a sparse stream's surface),
  // seen at pixels across the middle of the screen. Cell 2.5 cm (Canal's).
  const eta = 1.333, cell = 0.025, gap = 0.04, sheet = 0.01, px = (a: [number, number], b: [number, number]) => Math.hypot((a[0] - b[0]) * W, (a[1] - b[1]) * H);
  let marchErr = 0, marchShift = 0, throwShift = 0, n = 0;
  for (let k = 0; k < 64; k++) {
    const uv: [number, number] = [0.3 + 0.4 * ((k * 37) % 64) / 64, 0.3 + 0.4 * ((k * 11) % 64) / 64];
    const rd = rayAt(uv), zFront = wallZ - gap - sheet;
    const tilt = (s: number): V3 => norm([Math.sin(0.21 * Math.sin(1.7 * k + s)), Math.sin(0.21 * Math.cos(2.3 * k + s)), -1]);
    const front = add([0, 0, 0], rd, zFront / rd[2]), nIn = tilt(0), inside = norm(refract(rd, nIn, 1 / eta));
    const back = add(front, inside, sheet / inside[2]), nOut = tilt(1.1);
    // The exit's normal faces along the ray inside (the composite flips it so), and the ray refracts out (eta n2/n1).
    const exitN: V3 = dot(nOut, inside) < 0 ? [-nOut[0], -nOut[1], -nOut[2]] : nOut;
    const outgoing = refract(inside, [-exitN[0], -exitN[1], -exitN[2]], eta);
    if (len(outgoing) < 1e-5) continue;
    const out = norm(outgoing), thickness = len(add(back, front, -1));
    const truth = project(add(back, out, (wallZ - back[2]) / out[2]));
    const hit = receiver(back, out, cell);
    assert.ok(hit.ok, `pixel ${k}: the march finds the wall`);
    const thrown = project(add(back, out, 0.55 + 0.45 * thickness));
    marchErr = Math.max(marchErr, px(hit.uv, truth));
    marchShift += px(hit.uv, uv); throwShift += px(thrown, uv); n++;
  }
  console.log("REFRACTION_RECEIVER", JSON.stringify({ pixels: n, marchErrMaxPx: +marchErr.toFixed(2), meanShiftPx: { march: +(marchShift / n).toFixed(1), throw: +(throwShift / n).toFixed(1) } }));
  assert.ok(n > 50);
  assert.ok(marchErr < 1, `the march lands within a pixel of the receiver: ${marchErr.toFixed(2)} px`);
  // The wall's refracted image moves a few pixels with the wobble; the fixed throw moved it about ten times as far.
  assert.ok(throwShift > 5 * marchShift, `the throw's shift ${(throwShift / n).toFixed(1)} px against the receiver's ${(marchShift / n).toFixed(1)} px`);
});

test("one transmission path: a pixel whose exit was not found leaves through a slab's back face, not as the unrefracted dry pixel", () => {
  const main = compositeShader.slice(compositeShader.indexOf("@fragment fn fragmentMain("));
  assert.ok(main.includes("exitPoint=front.xyz+inside*thickness;exitN=-n;\n"), "the missing exit: a back face parallel to the front");
  assert.ok(!main.includes("transmittedScene=scene.rgb*causticModulation(textureUV);"), "no unrefracted fallback");
  assert.ok(main.includes("  }else{\n  if(!opaqueSolidExit){if(dot(exitN,inside)<0.0){exitN=-exitN;}"), "found or not, the exit refracts out through the receiver");
  // Through a slab the ray leaves parallel to the camera ray, shifted by the sheet: refract in, refract out.
  const eta = 1.333, rd = norm([0.3, -0.2, 1]), n = norm([0.2, 0.1, -1]);
  const inside = norm(refract(rd, n, 1 / eta)), out = norm(refract(inside, n, eta));
  assert.ok(Math.hypot(out[0] - rd[0], out[1] - rd[1], out[2] - rd[2]) < 1e-6, "the slab's outgoing ray is the camera ray's direction");
});
