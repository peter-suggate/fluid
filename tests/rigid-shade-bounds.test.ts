/**
 * The pixels a moving body can relight (the deferred lighting's partial re-shade): every point of each body's sphere
 * swept away from each directional light down to the domain floor projects inside the shadow bound; a grazing light or
 * a near-plane crossing takes the full frame; a grown sphere's points stay inside. Everything else a body can relight is
 * checked on the GPU (SvoRasterAo partial re-shade input guard).
 */
import assert from "node:assert/strict";
import test from "node:test";
import { rigidScreenBounds } from "../lib/svo/features/primary-visibility/rigid-screen-bounds";
import { expandScreenRect, rigidBoundingSpheres, rigidShadowScreenBounds } from "../lib/svo/features/primary-visibility/rigid-shade-bounds";

// Camera at (0, 3, 4) looking down 30 degrees toward -z.
const pitch = Math.PI / 6;
const view = { position: { x: 0, y: 3, z: 4 }, forward: { x: 0, y: -Math.sin(pitch), z: -Math.cos(pitch) },
  right: { x: 1, y: 0, z: 0 }, up: { x: 0, y: Math.cos(pitch), z: -Math.sin(pitch) } };
const tan = .5, W = 1200, H = 720;
const body = (x: number, y: number, z: number, r: number) => new Float32Array([x, y, z, r, r * .6, r * .6, r * .6, 0, 1, 0, 0, 0, 1, 1, 1, 0]);
const project = (p: { x: number; y: number; z: number }) => {
  const d = { x: p.x - view.position.x, y: p.y - view.position.y, z: p.z - view.position.z };
  const dot = (a: typeof d) => d.x * a.x + d.y * a.y + d.z * a.z, scale = .5 * H / tan / dot(view.forward);
  return { x: W / 2 + dot(view.right) * scale, y: H / 2 - dot(view.up) * scale };
};
const inside = (r: { x: number; y: number; width: number; height: number }, p: { x: number; y: number }) =>
  p.x >= r.x && p.x <= r.x + r.width && p.y >= r.y && p.y <= r.y + r.height;
const unit = (v: { x: number; y: number; z: number }) => { const l = Math.hypot(v.x, v.y, v.z); return { x: v.x / l, y: v.y / l, z: v.z / l }; };

test("every point of a body's sphere and its swept shadow projects inside the shadow bound", () => {
  const sun = unit({ x: -.45, y: .86, z: .28 }), centre = { x: .3, y: .5, z: 0 }, r = .2, floor = 0;
  const records = body(centre.x, centre.y, centre.z, r);
  const rect = rigidShadowScreenBounds(records, 1, view, tan, W, H, [sun], floor);
  const own = rigidScreenBounds(records, 1, view, tan, W, H);
  assert.ok(rect.width * rect.height > own.width * own.height, "the shadow widens the body's own bound");
  assert.ok(rect.x <= own.x && rect.y <= own.y && rect.x + rect.width >= own.x + own.width && rect.y + rect.height >= own.y + own.height);
  let seed = 7; const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const tEnd = (centre.y - floor) / sun.y;
  for (let i = 0; i < 4000; i++) {
    const t = random() * tEnd, u = unit({ x: random() - .5, y: random() - .5, z: random() - .5 }), s = r * Math.cbrt(random());
    const p = { x: centre.x - sun.x * t + u.x * s, y: centre.y - sun.y * t + u.y * s, z: centre.z - sun.z * t + u.z * s };
    assert.ok(inside(rect, project(p)), `swept point ${JSON.stringify(p)} outside ${JSON.stringify(rect)}`);
  }
  // Two bodies take the hull of both; no bodies take nothing.
  const both = new Float32Array([...records, ...body(-.8, .3, -.5, .1)]);
  const pair = rigidShadowScreenBounds(both, 2, view, tan, W, H, [sun], floor);
  assert.ok(inside(pair, project({ x: -.8, y: .3, z: -.5 })) && pair.width >= rect.width);
  assert.deepEqual(rigidShadowScreenBounds(records, 0, view, tan, W, H, [sun], floor), { x: 0, y: 0, width: 0, height: 0 });
});

test("a grazing light or a near-plane crossing takes the full frame", () => {
  const full = { x: 0, y: 0, width: W, height: H };
  assert.deepEqual(rigidShadowScreenBounds(body(0, .5, 0, .2), 1, view, tan, W, H, [{ x: 1, y: .01, z: 0 }], 0), full);
  assert.deepEqual(rigidShadowScreenBounds(body(0, .5, 0, .2), 1, view, tan, W, H, [{ x: 0, y: -1, z: 0 }], 0), full);
  assert.deepEqual(rigidShadowScreenBounds(body(0, 3, 3.9, .3), 1, view, tan, W, H, [{ x: 0, y: 1, z: 0 }], 0), full);
});

test("the shadow bound grows by the contact reach", () => {
  const sun = unit({ x: -.45, y: .86, z: .28 }), records = body(.3, .5, 0, .2);
  const plain = rigidShadowScreenBounds(records, 1, view, tan, W, H, [sun], 0);
  const grown = rigidShadowScreenBounds(records, 1, view, tan, W, H, [sun], 0, .15);
  assert.ok(grown.x < plain.x && grown.y < plain.y && grown.x + grown.width > plain.x + plain.width && grown.y + grown.height > plain.y + plain.height);
  assert.deepEqual(expandScreenRect({ x: 5, y: 700, width: 10, height: 10 }, 20, W, H), { x: 0, y: 680, width: 35, height: 40 });
  for (let a = 0; a < 64; a++) {
    const p = { x: .3 + .35 * Math.cos(a), y: .5 + .35 * Math.sin(a * 1.7), z: .35 * Math.sin(a) };
    if (Math.hypot(p.x - .3, p.y - .5, p.z) <= .35) assert.ok(inside(grown, project(p)));
  }
});

test("each body's bounding sphere is its record's centre and the larger of its radius and half-extent length", () => {
  const records = new Float32Array([...body(.3, .5, 0, .2), ...body(-1, 2, 3, .1)]);
  records[16 + 3] = .5; // a radius larger than the half-extent length
  const spheres = rigidBoundingSpheres(records, 2);
  assert.equal(spheres.length, 8);
  assert.deepEqual([...spheres.subarray(0, 3)].map((v) => +v.toFixed(5)), [.3, .5, 0]);
  assert.ok(Math.abs(spheres[3]! - Math.hypot(.12, .12, .12)) < 1e-6);
  assert.ok(Math.abs(spheres[7]! - .5) < 1e-6);
  assert.equal(rigidBoundingSpheres(records, 0).length, 0);
});
