/**
 * The camera-ray rigid trace (webgpu-rigid-raymarch.ts) skips a body's exact hit when the ray cannot meet the sphere
 * of radius positionRadius.w about its centre. That is exact only if every body's render surface lies inside that
 * sphere, for each producer of positionRadius.w: boundingRadius (scene shapes), a skin's radius (duck, seaweed) and
 * the robot's render radius. Sampled volumes are not culled by the sphere (their own brick index bounds them).
 */
import assert from "node:assert/strict";
import test from "node:test";
import { boundingRadius } from "./rigid-body";
import { sceneShapeRenderHalfExtent_m, type SceneShapeName } from "./scene-shape";
import { rigidAppearanceSkin } from "./rigid-appearance";
import type { RigidBodyDescription } from "./model";
import duck from "./imported-assets/rubber-duck.generated.json";
import seaweed from "./imported-assets/beach-seaweed.generated.json";
import bub from "../interaction/features/robot/bub.generated.json";
import { robotRenderExtent, robotRenderRadius } from "../interaction/features/robot/render";

const dims = [{ x: .3, y: .2, z: .1 }, { x: .05, y: .9, z: .4 }, { x: 1.2, y: .1, z: 2 }, { x: .2, y: .2, z: .2 }];

/** Farthest point of each shader's analytic surface from the body centre, in terms of the half extents it is given. */
const renderReach: Record<string, (h: readonly [number, number, number]) => number> = {
  sphere: h => h[0], // sphereRigidHit(radius half.x)
  box: h => Math.hypot(...h), // boxHit(-half, half)
  capsule: h => h[1] + h[0], // cylinder (radius half.x, |y| <= half.y) and end spheres at y = ±half.y
  cylinder: h => Math.hypot(h[0], h[1]), // capped cylinder, radius half.x, |y| <= half.y
  cup: h => Math.hypot(h[0], h[1]), // cupSurfaceHit: walls of radius half.x, |y| <= half.y
  "rounded-plate": h => Math.hypot(h[0] - h[1], h[2] - h[1]) + h[1], // core slab (half.x-r, 0, half.z-r) ⊕ sphere r = half.y
};

test("every analytic scene shape renders inside its bounding radius", () => {
  for (const shape of Object.keys(renderReach) as SceneShapeName[]) for (const d of dims) {
    const description = { shape, dimensions_m: d } as RigidBodyDescription;
    const reach = renderReach[shape]!(sceneShapeRenderHalfExtent_m(shape, d));
    assert.ok(reach <= boundingRadius(description) * (1 + 1e-12), `${shape} ${JSON.stringify(d)} reaches ${reach} > ${boundingRadius(description)}`);
  }
});

/** Axis-aligned reach of an ellipsoid with semi-axes d rotated by unit quaternion q = (w, x, y, z). */
function ellipsoidReach(d: readonly number[], q: readonly number[]): number[] {
  const [w, x, y, z] = q as [number, number, number, number];
  const m = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]];
  return m.map(row => Math.hypot(row[0]! * d[0]!, row[1]! * d[1]!, row[2]! * d[2]!));
}

test("duck and robot parts stay inside the authored box their render half extents scale", () => {
  // Scaled per axis to the body's half extents, a part inside the authored box stays inside the body's box, whose
  // half diagonal is the uploaded radius (the skin's hypot(half), the robot's hypot(extent)).
  for (const part of duck.parts) {
    const reach = ellipsoidReach(part.d, part.q);
    for (let a = 0; a < 3; a++) assert.ok(Math.abs(part.p[a]!) + reach[a]! <= duck.extent[a]! + 1e-9, `duck ${part.name} axis ${a}`);
  }
  const bubBox = [.38, .5, .38]; // bubHit scales parts by extent / (.38, .5, .38)
  for (const part of bub.parts)
    for (let a = 0; a < 3; a++) assert.ok(Math.abs(part.center[a]!) + part.radius[a]! <= bubBox[a]! + 1e-9, `bub ${part.name} axis ${a}`);
  const body = { description: { shape: "capsule", appearance: "bub", dimensions_m: { x: .2, y: .5, z: 0 } } } as never;
  assert.equal(robotRenderRadius(body), Math.hypot(...robotRenderExtent(body)!));
  const ducky = rigidAppearanceSkin({ shape: "box", appearance: "rubber-duck", dimensions_m: { x: .09, y: .07, z: .075 } } as RigidBodyDescription)!;
  assert.equal(ducky.radius, Math.hypot(...ducky.half));
});

test("seaweed blades stay inside the skin radius (drawn unscaled in body metres)", () => {
  const skin = rigidAppearanceSkin({ shape: "capsule", appearance: "seaweed", dimensions_m: { x: .1, y: .5, z: 0 } } as RigidBodyDescription)!;
  for (const part of seaweed.parts) {
    const reach = ellipsoidReach(part.d, part.q);
    assert.ok(Math.hypot(...part.p.map((p, a) => Math.abs(p) + reach[a]!)) <= skin.radius + 1e-9, `seaweed part reaches past ${skin.radius}`);
  }
});
