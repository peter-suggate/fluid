import type { Vec3 } from "../../../core/model";
import type { ScreenRect } from "./rigid-screen-bounds";

interface ViewBasis { position: Vec3; forward: Vec3; right: Vec3; up: Vec3 }

/**
 * The pixels a moving body can relight: each body's bounding sphere, grown by `grow_m` (the contact AO's world reach),
 * swept for every directional light along the direction away from the light down to the domain floor (the hull of the
 * sphere and its shadow). Perspective maps the swept capsule's hull to the hull of its two end discs, so their
 * enclosing rectangle bounds it. A grazing light, a sweep that leaves the front of the camera or a near-plane crossing
 * takes the full frame.
 */
export function rigidShadowScreenBounds(records: Float32Array, count: number, view: ViewBasis, tanHalfFov: number,
  width: number, height: number, towardLights: readonly Vec3[], floorY: number, grow_m = 0): ScreenRect {
  const full = { x: 0, y: 0, width, height };
  let left = width, top = height, right = 0, bottom = 0;
  const focal = .5 * height / tanHalfFov;
  const disc = (cx: number, cy: number, cz: number, radius: number): boolean => {
    const x = cx - view.position.x, y = cy - view.position.y, z = cz - view.position.z;
    const dot = (axis: Vec3) => x * axis.x + y * axis.y + z * axis.z;
    const depth = dot(view.forward);
    if (!(depth - radius > .001)) return false;
    for (const d of [depth - radius, depth + radius]) {
      const scale = focal / d, sx = width / 2 + dot(view.right) * scale, sy = height / 2 - dot(view.up) * scale;
      left = Math.min(left, Math.floor(sx - radius * scale) - 2);
      right = Math.max(right, Math.ceil(sx + radius * scale) + 2);
      top = Math.min(top, Math.floor(sy - radius * scale) - 2);
      bottom = Math.max(bottom, Math.ceil(sy + radius * scale) + 2);
    }
    return true;
  };
  for (let i = 0; i < count; i++) {
    const at = i * 16;
    const px = records[at]!, py = records[at + 1]!, pz = records[at + 2]!;
    const radius = Math.max(records[at + 3]!, Math.hypot(records[at + 4]!, records[at + 5]!, records[at + 6]!)) + grow_m;
    if (!disc(px, py, pz, radius)) return full;
    for (const light of towardLights) {
      if (!(light.y > .05)) return full;
      const t = Math.max(0, (py - floorY) / light.y);
      if (!disc(px - light.x * t, py - light.y * t, pz - light.z * t, radius)) return full;
    }
  }
  if (right <= left || bottom <= top) return { x: 0, y: 0, width: 0, height: 0 };
  left = Math.max(0, left); top = Math.max(0, top);
  return { x: left, y: top, width: Math.max(0, Math.min(width, right) - left), height: Math.max(0, Math.min(height, bottom) - top) };
}

/** Each body's bounding sphere from its GPU record (xyz centre, w the larger of its radius and half-extent length), as
 * rigidShadowScreenBounds bounds it. */
export function rigidBoundingSpheres(records: Float32Array, count: number): Float32Array {
  const spheres = new Float32Array(count * 4);
  for (let i = 0; i < count; i++) {
    const at = i * 16;
    spheres.set([records[at]!, records[at + 1]!, records[at + 2]!,
      Math.max(records[at + 3]!, Math.hypot(records[at + 4]!, records[at + 5]!, records[at + 6]!))], i * 4);
  }
  return spheres;
}

export function expandScreenRect(rect: ScreenRect, margin: number, width: number, height: number): ScreenRect {
  if (!rect.width || !rect.height) return rect;
  const x = Math.max(0, rect.x - margin), y = Math.max(0, rect.y - margin);
  return { x, y, width: Math.min(width, rect.x + rect.width + margin) - x, height: Math.min(height, rect.y + rect.height + margin) - y };
}
