import type { RigidShape, Vec3 } from "./model";
import { sceneShape } from "./scene-shape";
import { solidBoxCutDistance, type SolidBoxCut } from "./solid-cuts";

/** Mass properties of a primitive minus its body-local box cuts, about the body origin. */
export interface CutMassProperties {
  readonly volume_m3: number;
  readonly mass_kg: number;
  /** Diagonal of the inertia tensor about the body origin, in body axes. */
  readonly inertiaBody_kg_m2: Vec3;
  /** Centre of mass in body axes. The integrator takes the origin as the centre;
   * callers decide whether an offset this size is acceptable. */
  readonly centerOfMass_m: Vec3;
}

const identity = (c: SolidBoxCut) => c.orientation.w === 1 && c.orientation.x === 0 && c.orientation.y === 0 && c.orientation.z === 0;

/**
 * A box minus axis-aligned box cuts is integrated exactly: every face of the box
 * and of each cut is a breakpoint on its axis, so every compressed cell is
 * wholly solid or wholly removed and its centre decides it. Any other shape or
 * a rotated cut is integrated on a midpoint lattice of `samples` points along
 * the longest extent (the error is at most the surface cells' share).
 */
export function cutMassProperties(shape: RigidShape, d: Vec3, density: number, cuts: readonly SolidBoxCut[], samples = 160): CutMassProperties {
  const kind = sceneShape(shape), half = kind.renderHalfExtent_m(d);
  const exact = shape === "box" && cuts.every(identity);
  const axes: number[][] = [0, 1, 2].map(a => {
    const lo = -half[a]!, hi = half[a]!;
    if (!exact) {
      const longest = Math.max(...half), n = Math.max(8, Math.ceil(samples * half[a]! / longest));
      return Array.from({ length: n + 1 }, (_, i) => lo + (hi - lo) * i / n);
    }
    const points = new Set([lo, hi]);
    for (const c of cuts) {
      const center = [c.center_m.x, c.center_m.y, c.center_m.z][a]!, extent = [c.halfExtents_m.x, c.halfExtents_m.y, c.halfExtents_m.z][a]!;
      for (const p of [center - extent, center + extent]) if (p > lo && p < hi) points.add(p);
    }
    return [...points].sort((x, y) => x - y);
  });
  let volume = 0, mx = 0, my = 0, mz = 0, xx = 0, yy = 0, zz = 0;
  const [X, Y, Z] = axes as [number[], number[], number[]];
  for (let i = 0; i + 1 < X.length; i++) for (let j = 0; j + 1 < Y.length; j++) for (let k = 0; k + 1 < Z.length; k++) {
    const x0 = X[i]!, x1 = X[i + 1]!, y0 = Y[j]!, y1 = Y[j + 1]!, z0 = Z[k]!, z1 = Z[k + 1]!;
    const p = { x: (x0 + x1) / 2, y: (y0 + y1) / 2, z: (z0 + z1) / 2 };
    if (!kind.inside(d, p)) continue;
    if (cuts.some(c => solidBoxCutDistance(c, p) < 0)) continue;
    const v = (x1 - x0) * (y1 - y0) * (z1 - z0);
    // Exact second moments of the cell about the origin: ∫x² over [x0,x1] is (x1³ - x0³)/3.
    const sx = (x1 ** 3 - x0 ** 3) / 3 / (x1 - x0), sy = (y1 ** 3 - y0 ** 3) / 3 / (y1 - y0), sz = (z1 ** 3 - z0 ** 3) / 3 / (z1 - z0);
    volume += v; mx += v * p.x; my += v * p.y; mz += v * p.z; xx += v * sx; yy += v * sy; zz += v * sz;
  }
  if (!(volume > 0)) throw new Error("Body cuts remove the whole body: it has no mass");
  return {
    volume_m3: volume, mass_kg: density * volume,
    inertiaBody_kg_m2: { x: density * (yy + zz), y: density * (xx + zz), z: density * (xx + yy) },
    centerOfMass_m: { x: mx / volume, y: my / volume, z: mz / volume },
  };
}
