import type { MeshVolume } from "./imported-assets/mesh-volume";
import type { Quaternion, Vec3 } from "./model";
import { applySolidBoxCuts, validateSolidBoxCuts, type SolidBoxCut } from "./solid-cuts";

/**
 * A rigid body whose geometry is a sampled volume (an FVX narrow-band signed distance asset) in the body frame,
 * minus body-local box cuts. Every query applies the same cuts, so one edit opens every surface:
 * - `surfaceDistance` is what is seen and picked (and, once its GPU path lands, rastered): the authored surface;
 * - `distance` is the collision body: mass, the Box3D proxy and the fluid boundary read it. It is the surface plus an
 *   inward shell nobody sees (never a duplicate visible mesh: it lies inside the closed hull).
 *
 * The body is the authored surface (`visible`: the asset scaled, materials in `exclude` removed) united with a shell
 * `shell_m` deep inside the hull's envelope (the closed hull: the solid and every space the outside cannot reach),
 * grown inward from the envelope's boundary (the outside surface), so interior decks keep their authored planks. A plank thinner than a fluid cell is invisible to the fluid's face samples, so a toy-scale hull would
 * leak through its own walls; the shell gives every wall at least `shell_m` without moving the outside surface. The
 * envelope is also the dry hold the initial liquid leaves out.
 *
 * The body frame is the asset frame scaled by `scale` and shifted so the intact body's centre of mass is the origin
 * (the integrators take the origin as the centre).
 */
export interface SampledBodySpec {
  /** The FVX asset id (its header's `asset`). */
  readonly asset: string;
  /** Body metres per asset metre. */
  readonly scale: number;
  /** Asset material names the body leaves out (cloth and rigging another system owns). */
  readonly exclude?: readonly string[];
  /** The inward shell every wall of the closed hull gets, in body metres. */
  readonly shell_m: number;
  /** Ballast: the body below asset height `below_m` (asset metres) weighs `factor` times the body's density. */
  readonly ballast?: { readonly below_m: number; readonly factor: number };
}

export interface SampledBodyMass {
  readonly volume_m3: number;
  readonly mass_kg: number;
  /** About the body origin, in body axes. */
  readonly centerOfMass_m: Vec3;
  /** Diagonal of the inertia tensor about the body origin, body axes. */
  readonly inertiaBody_kg_m2: Vec3;
  /** Off-diagonal products (xy, yz, zx) about the origin; the integrators keep the diagonal. */
  readonly products_kg_m2: Vec3;
}

/** What a query reads: the visible surface (picking, the raster) or the collision body (the surface and its shell). */
export type SampledBodyField = "surface" | "body";
export interface SampledBodyHit { readonly t: number; readonly point: Vec3; readonly normal: Vec3 }
export interface SampledBodyProxyBox { readonly center_m: Vec3; readonly halfExtents_m: Vec3; readonly density_kg_m3: number }

type V3 = [number, number, number];
const SQRT3_2 = Math.sqrt(3) / 2;

export function validateSampledBodySpec(spec: SampledBodySpec): void {
  if (!spec || typeof spec.asset !== "string" || !spec.asset) throw new Error("A sampled body needs an asset id");
  if (!(Number.isFinite(spec.scale) && spec.scale > 0)) throw new Error(`Sampled body ${spec.asset}: scale must be positive`);
  if (!(Number.isFinite(spec.shell_m) && spec.shell_m > 0)) throw new Error(`Sampled body ${spec.asset}: shell_m must be positive`);
  if (spec.ballast !== undefined && !(Number.isFinite(spec.ballast.below_m) && Number.isFinite(spec.ballast.factor) && spec.ballast.factor > 0)) throw new Error(`Sampled body ${spec.asset}: ballast needs a height and a positive factor`);
  if (spec.exclude !== undefined && (!Array.isArray(spec.exclude) || !spec.exclude.every(m => typeof m === "string"))) throw new Error(`Sampled body ${spec.asset}: exclude must list material names`);
}

export function sampledBodyKey(spec: SampledBodySpec): string {
  return JSON.stringify([spec.asset, spec.scale, [...(spec.exclude ?? [])].sort(), spec.shell_m, spec.ballast ?? null]);
}

const geometries = new Map<string, SampledBodyGeometry>();
/** The loaded geometry of a spec. A spec whose asset was never loaded fails here, never as an empty body. */
export function sampledBodyGeometry(spec: SampledBodySpec): SampledBodyGeometry {
  validateSampledBodySpec(spec);
  const geometry = geometries.get(sampledBodyKey(spec));
  if (!geometry) throw new Error(`Sampled body asset ${spec.asset} (scale ${spec.scale}) is not loaded`);
  return geometry;
}
export function registerSampledBodyGeometry(geometry: SampledBodyGeometry): SampledBodyGeometry {
  geometries.set(sampledBodyKey(geometry.spec), geometry); return geometry;
}

/** Squared Euclidean distance transform along one line (Felzenszwalb & Huttenlocher 2012). */
function edt1(f: Float64Array, n: number, d: Float64Array, v: Int32Array, z: Float64Array) {
  let k = 0; v[0] = 0; z[0] = -Infinity; z[1] = Infinity;
  for (let q = 1; q < n; q++) {
    if (f[q] === Infinity) continue;
    if (f[v[k]!] === Infinity) { v[k] = q; continue; }
    let s = ((f[q]! + q * q) - (f[v[k]!]! + v[k]! * v[k]!)) / (2 * q - 2 * v[k]!);
    while (s <= z[k]!) { k--; s = ((f[q]! + q * q) - (f[v[k]!]! + v[k]! * v[k]!)) / (2 * q - 2 * v[k]!); }
    k++; v[k] = q; z[k] = s; z[k + 1] = Infinity;
  }
  if (f[v[0]!] === Infinity) { for (let q = 0; q < n; q++) d[q] = Infinity; return; }
  k = 0;
  for (let q = 0; q < n; q++) { while (z[k + 1]! < q) k++; d[q] = (q - v[k]!) ** 2 + f[v[k]!]!; }
}
/** Squared distance (in cells) from every cell to the nearest cell where `feature` is set. */
export function squaredDistanceTransform(feature: Uint8Array, n: readonly [number, number, number]): Float64Array {
  const [nx, ny, nz] = n, out = new Float64Array(nx * ny * nz);
  for (let i = 0; i < out.length; i++) out[i] = feature[i] ? 0 : Infinity;
  const m = Math.max(nx, ny, nz), f = new Float64Array(m), d = new Float64Array(m), v = new Int32Array(m), z = new Float64Array(m + 1);
  const pass = (len: number, count: number, index: (line: number, q: number) => number) => {
    for (let line = 0; line < count; line++) {
      for (let q = 0; q < len; q++) f[q] = out[index(line, q)]!;
      edt1(f, len, d, v, z);
      for (let q = 0; q < len; q++) out[index(line, q)] = d[q]!;
    }
  };
  pass(nx, ny * nz, (l, q) => q + nx * l);
  pass(ny, nx * nz, (l, q) => (l % nx) + nx * (q + ny * Math.floor(l / nx)));
  pass(nz, nx * ny, (l, q) => l + nx * ny * q);
  return out;
}

function rotate(q: Quaternion, v: Vec3): Vec3 {
  const tx = 2 * (q.y * v.z - q.z * v.y), ty = 2 * (q.z * v.x - q.x * v.z), tz = 2 * (q.x * v.y - q.y * v.x);
  return { x: v.x + q.w * tx + q.y * tz - q.z * ty, y: v.y + q.w * ty + q.z * tx - q.x * tz, z: v.z + q.w * tz + q.x * ty - q.y * tx };
}

export class SampledBodyGeometry {
  readonly spec: SampledBodySpec;
  /** Asset-scaled metres of the body origin (the intact centre of mass): body = scaled asset - offset. */
  readonly offset_m: Vec3;
  /** The body's bounds in the body frame (the envelope grid's, which holds every solid point). */
  readonly bounds: { readonly min: Vec3; readonly max: Vec3 };
  /** The envelope grid: cell size (body metres), cell counts and origin (asset-scaled metres of cell 0's corner). */
  readonly cell_m: number;
  readonly cells: readonly [number, number, number];
  private readonly gridOrigin: V3;
  /** Per cell centre: the authored surface's distance and the envelope's (body metres). */
  private readonly visibleAt: Float32Array;
  private readonly envelopeAt: Float32Array;
  // The asset's distance nodes (excluded materials masked out) behind a dense brick index.
  private readonly brickIndex: Int32Array;
  private readonly brickDims: V3;
  private readonly nodes: Float32Array[];
  private readonly assetOrigin: V3;
  private readonly assetCell: number;
  private readonly assetDims: V3;
  private readonly band: number;

  constructor(spec: SampledBodySpec, volume: Pick<MeshVolume, "header" | "bricks">) {
    validateSampledBodySpec(spec);
    if (volume.header.asset !== spec.asset) throw new Error(`Sampled body ${spec.asset}: the volume is ${volume.header.asset}`);
    const exclude = new Set<number>();
    for (const name of spec.exclude ?? []) {
      const index = volume.header.materials.findIndex(m => m.name === name);
      if (index < 0) throw new Error(`Sampled body ${spec.asset}: no material ${name}`);
      exclude.add(index + 1);
    }
    this.spec = spec;
    const h = volume.header;
    this.assetOrigin = [...h.origin] as V3; this.assetCell = h.cellSize; this.assetDims = [...h.dimensions] as V3; this.band = h.bandWidth;
    this.brickDims = h.dimensions.map(v => v / 8) as V3;
    this.brickIndex = new Int32Array(this.brickDims[0] * this.brickDims[1] * this.brickDims[2]).fill(-1);
    this.nodes = [];
    for (const brick of volume.bricks.values()) {
      let distance = brick.distance;
      if (exclude.size && brick.material.some(m => exclude.has(m))) distance = Float32Array.from(distance, (d, n) => exclude.has(brick.material[n]!) ? h.bandWidth : d);
      const [bx, by, bz] = brick.origin.map(v => v / 8);
      this.brickIndex[bx! + this.brickDims[0] * (by! + this.brickDims[1] * bz!)] = this.nodes.length;
      this.nodes.push(distance);
    }

    // The envelope grid over the asset's box (asset-scaled metres), padded by two cells.
    // The cell: a quarter of the shell, and small enough that its half diagonal stays inside the asset's band (an
    // out-of-band read is +band, so a wider solid test would read empty space as solid).
    const s = spec.scale, g = Math.min(spec.shell_m / 4, 0.95 * h.bandWidth * s / SQRT3_2);
    this.cell_m = g;
    const lo = h.origin.map(v => v * s - 2 * g), hi = h.origin.map((v, a) => (v + h.dimensions[a]! * h.cellSize) * s + 2 * g);
    const n = lo.map((v, a) => Math.ceil((hi[a]! - v) / g)) as V3;
    this.cells = n; this.gridOrigin = lo as V3;
    const count = n[0] * n[1] * n[2];
    this.visibleAt = new Float32Array(count);
    const solid = new Uint8Array(count);
    for (let k = 0, i = 0; k < n[2]; k++) for (let j = 0; j < n[1]; j++) for (let x = 0; x < n[0]; x++, i++) {
      const d = this.assetDistance((lo[0]! + (x + 0.5) * g) / s, (lo[1]! + (j + 0.5) * g) / s, (lo[2]! + (k + 0.5) * g) / s) * s;
      this.visibleAt[i] = d;
      // A plank thinner than a cell still blocks: a cell whose centre lies within its half diagonal of the surface (a
      // 6-separating digital wall for a plane of any orientation).
      if (d < SQRT3_2 * g) solid[i] = 1;
    }
    // The outside: every cell reachable from the padded boundary through free cells (6-connected).
    const outside = new Uint8Array(count), stack: number[] = [];
    const push = (i: number) => { if (!outside[i] && !solid[i]) { outside[i] = 1; stack.push(i); } };
    for (let k = 0; k < n[2]; k++) for (let j = 0; j < n[1]; j++) for (let x = 0; x < n[0]; x++)
      if (x === 0 || j === 0 || k === 0 || x === n[0] - 1 || j === n[1] - 1 || k === n[2] - 1) push(x + n[0] * (j + n[1] * k));
    while (stack.length) {
      const i = stack.pop()!, x = i % n[0], j = Math.floor(i / n[0]) % n[1], k = Math.floor(i / (n[0] * n[1]));
      if (x > 0) push(i - 1); if (x < n[0] - 1) push(i + 1);
      if (j > 0) push(i - n[0]); if (j < n[1] - 1) push(i + n[0]);
      if (k > 0) push(i - n[0] * n[1]); if (k < n[2] - 1) push(i + n[0] * n[1]);
    }
    const inside = Uint8Array.from(outside, v => 1 - v);
    const toInside = squaredDistanceTransform(inside, n), toOutside = squaredDistanceTransform(outside, n);
    // Signed distance to the envelope's cell boundary, eroded by the half diagonal the solid test grew it by.
    this.envelopeAt = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      const d = inside[i] ? -(Math.sqrt(toOutside[i]!) - 0.5) * g : (Math.sqrt(toInside[i]!) - 0.5) * g;
      this.envelopeAt[i] = d + SQRT3_2 * g;
    }
    this.offset_m = { x: 0, y: 0, z: 0 };
    this.bounds = { min: { x: lo[0]!, y: lo[1]!, z: lo[2]! }, max: { x: lo[0]! + n[0] * g, y: lo[1]! + n[1] * g, z: lo[2]! + n[2] * g } };
    const intact = this.massProperties(1, []);
    if (!(intact.volume_m3 > 0)) throw new Error(`Sampled body ${spec.asset}: no solid`);
    const c = intact.centerOfMass_m;
    (this as { offset_m: Vec3 }).offset_m = c;
    this.bounds = { min: { x: lo[0]! - c.x, y: lo[1]! - c.y, z: lo[2]! - c.z }, max: { x: lo[0]! + n[0] * g - c.x, y: lo[1]! + n[1] * g - c.y, z: lo[2]! + n[2] * g - c.z } };
  }

  /** The asset's own distance (asset metres) at an asset point, out-of-band and unbricked space reading +band. */
  private assetDistance(px: number, py: number, pz: number): number {
    const h = this.assetCell, D = this.assetDims;
    const qx = (px - this.assetOrigin[0]) / h, qy = (py - this.assetOrigin[1]) / h, qz = (pz - this.assetOrigin[2]) / h;
    if (!(qx >= 0 && qy >= 0 && qz >= 0 && qx <= D[0] && qy <= D[1] && qz <= D[2])) return this.band;
    const cx = Math.min(Math.floor(qx), D[0] - 1), cy = Math.min(Math.floor(qy), D[1] - 1), cz = Math.min(Math.floor(qz), D[2] - 1);
    const bx = cx >> 3, by = cy >> 3, bz = cz >> 3;
    const b = this.brickIndex[bx + this.brickDims[0] * (by + this.brickDims[1] * bz)]!;
    if (b < 0) return this.band;
    const v = this.nodes[b]!, lx = cx - 8 * bx, ly = cy - 8 * by, lz = cz - 8 * bz;
    const fx = qx - cx, fy = qy - cy, fz = qz - cz, i = lx + 9 * (ly + 9 * lz);
    const c00 = v[i]! * (1 - fx) + v[i + 1]! * fx, c10 = v[i + 9]! * (1 - fx) + v[i + 10]! * fx;
    const c01 = v[i + 81]! * (1 - fx) + v[i + 82]! * fx, c11 = v[i + 90]! * (1 - fx) + v[i + 91]! * fx;
    return (c00 * (1 - fy) + c10 * fy) * (1 - fz) + (c01 * (1 - fy) + c11 * fy) * fz;
  }
  /** Trilinear over the envelope grid's cell centres; past the grid, the distance to it plus its edge value. */
  private gridSample(field: Float32Array, sx: number, sy: number, sz: number): number {
    const g = this.cell_m, n = this.cells;
    const qx = (sx - this.gridOrigin[0]) / g - 0.5, qy = (sy - this.gridOrigin[1]) / g - 0.5, qz = (sz - this.gridOrigin[2]) / g - 0.5;
    const cx = Math.min(Math.max(qx, 0), n[0] - 1), cy = Math.min(Math.max(qy, 0), n[1] - 1), cz = Math.min(Math.max(qz, 0), n[2] - 1);
    const outside = Math.hypot(qx - cx, qy - cy, qz - cz) * g;
    const x0 = Math.min(Math.floor(cx), n[0] - 2), y0 = Math.min(Math.floor(cy), n[1] - 2), z0 = Math.min(Math.floor(cz), n[2] - 2);
    const fx = cx - x0, fy = cy - y0, fz = cz - z0, i = x0 + n[0] * (y0 + n[1] * z0), sY = n[0], sZ = n[0] * n[1];
    const c00 = field[i]! * (1 - fx) + field[i + 1]! * fx, c10 = field[i + sY]! * (1 - fx) + field[i + sY + 1]! * fx;
    const c01 = field[i + sZ]! * (1 - fx) + field[i + sZ + 1]! * fx, c11 = field[i + sY + sZ]! * (1 - fx) + field[i + sY + sZ + 1]! * fx;
    return (c00 * (1 - fy) + c10 * fy) * (1 - fz) + (c01 * (1 - fy) + c11 * fy) * fz + outside;
  }

  /** The authored surface's signed distance at a body point (body metres). */
  visibleDistance(p: Vec3): number {
    const s = this.spec.scale, o = this.offset_m;
    return this.assetDistance((p.x + o.x) / s, (p.y + o.y) / s, (p.z + o.z) / s) * s;
  }
  /** The closed hull's signed distance (the solid and the spaces the outside cannot reach). */
  envelopeDistance(p: Vec3, cuts?: readonly SolidBoxCut[]): number {
    const o = this.offset_m;
    return applySolidBoxCuts(this.gridSample(this.envelopeAt, p.x + o.x, p.y + o.y, p.z + o.z), cuts, p);
  }
  /** The body's signed distance at a body point: the authored surface and its inward shell, minus the cuts. */
  distance(p: Vec3, cuts?: readonly SolidBoxCut[]): number {
    const visible = this.visibleDistance(p);
    const o = this.offset_m, envelope = this.gridSample(this.envelopeAt, p.x + o.x, p.y + o.y, p.z + o.z);
    return applySolidBoxCuts(Math.min(visible, Math.max(envelope, -envelope - this.spec.shell_m)), cuts, p);
  }
  /** The surface the eye and the pointer see: the authored surface minus the cuts (the shell is collision only). */
  surfaceDistance(p: Vec3, cuts?: readonly SolidBoxCut[]): number { return applySolidBoxCuts(this.visibleDistance(p), cuts, p); }
  private field(field: SampledBodyField, cuts?: readonly SolidBoxCut[]): (p: Vec3) => number {
    return field === "body" ? p => this.distance(p, cuts) : p => this.surfaceDistance(p, cuts);
  }
  normal(p: Vec3, cuts?: readonly SolidBoxCut[], field: SampledBodyField = "surface"): Vec3 {
    const e = 0.25 * this.spec.scale * this.assetCell, f = this.field(field, cuts);
    const dx = f({ x: p.x + e, y: p.y, z: p.z }) - f({ x: p.x - e, y: p.y, z: p.z });
    const dy = f({ x: p.x, y: p.y + e, z: p.z }) - f({ x: p.x, y: p.y - e, z: p.z });
    const dz = f({ x: p.x, y: p.y, z: p.z + e }) - f({ x: p.x, y: p.y, z: p.z - e });
    const l = Math.hypot(dx, dy, dz) || 1;
    return { x: dx / l, y: dy / l, z: dz / l };
  }

  /**
   * The nearest surface along a body-frame ray (unit direction): sphere tracing with a floor step of a fifth of an
   * asset cell, the crossing refined by bisection. `field` picks what is traced: the visible surface (picking and the
   * raster, the default) or the collision body (the fluid's and Box3D's: the surface and its shell). A ray starting
   * inside hits at t = 0.
   */
  raycast(origin: Vec3, direction: Vec3, maximum_m = Infinity, cuts?: readonly SolidBoxCut[], field: SampledBodyField = "surface"): SampledBodyHit | null {
    const f = this.field(field, cuts);
    const b = this.bounds;
    let t0 = 0, t1 = maximum_m;
    for (const a of ["x", "y", "z"] as const) {
      const d = direction[a], o = origin[a];
      if (Math.abs(d) < 1e-15) { if (o < b.min[a] || o > b.max[a]) return null; continue; }
      let ta = (b.min[a] - o) / d, tb = (b.max[a] - o) / d; if (ta > tb) [ta, tb] = [tb, ta];
      t0 = Math.max(t0, ta); t1 = Math.min(t1, tb);
    }
    if (!(t0 <= t1)) return null;
    const at = (t: number): Vec3 => ({ x: origin.x + direction.x * t, y: origin.y + direction.y * t, z: origin.z + direction.z * t });
    const floor = 0.2 * this.spec.scale * this.assetCell;
    let t = t0, d = f(at(t));
    if (d <= 0) return { t, point: at(t), normal: this.normal(at(t), cuts, field) };
    while (t < t1) {
      const next = Math.min(t1, t + Math.max(0.8 * d, floor)), dn = f(at(next));
      if (dn <= 0) {
        let a = t, c = next;
        for (let i = 0; i < 30; i++) { const m = 0.5 * (a + c); if (f(at(m)) <= 0) c = m; else a = m; }
        return { t: c, point: at(c), normal: this.normal(at(c), cuts, field) };
      }
      if (next >= t1) break;
      t = next; d = dn;
    }
    return null;
  }

  /** The nearest surface along a world ray, for a body at a pose. */
  raycastWorld(position: Vec3, orientation: Quaternion, origin: Vec3, direction: Vec3, maximum_m = Infinity, cuts?: readonly SolidBoxCut[], field: SampledBodyField = "surface"): SampledBodyHit | null {
    const inverse = { w: orientation.w, x: -orientation.x, y: -orientation.y, z: -orientation.z };
    const local = rotate(inverse, { x: origin.x - position.x, y: origin.y - position.y, z: origin.z - position.z });
    const hit = this.raycast(local, rotate(inverse, direction), maximum_m, cuts, field);
    if (!hit) return null;
    const p = rotate(orientation, hit.point);
    return { t: hit.t, point: { x: p.x + position.x, y: p.y + position.y, z: p.z + position.z }, normal: rotate(orientation, hit.normal) };
  }

  /** The density factor of envelope-grid row j (ballast below its height, else 1). */
  private weightAt(j: number): number {
    const b = this.spec.ballast;
    return b && this.gridOrigin[1] + (j + 0.5) * this.cell_m < b.below_m * this.spec.scale ? b.factor : 1;
  }
  /**
   * Mass properties about the body origin, on the envelope grid's cells (ballast weighted): each cell's occupancy is the linear ramp of
   * the distance at its centre over one cell (1 at -g/2, 0 at +g/2), with its exact second moments.
   */
  massProperties(density_kg_m3: number, cuts: readonly SolidBoxCut[] = []): SampledBodyMass {
    validateSolidBoxCuts(cuts);
    const g = this.cell_m, n = this.cells, o = this.offset_m, shell = this.spec.shell_m, cellVolume = g ** 3, own = g * g / 12;
    let volume = 0, weight = 0, mx = 0, my = 0, mz = 0, xx = 0, yy = 0, zz = 0, xy = 0, yz = 0, zx = 0;
    for (let k = 0, i = 0; k < n[2]; k++) for (let j = 0; j < n[1]; j++) for (let x = 0; x < n[0]; x++, i++) {
      const visible = this.visibleAt[i]!;
      let d = Math.min(visible, Math.max(this.envelopeAt[i]!, -this.envelopeAt[i]! - shell));
      if (d >= 0.5 * g) continue;
      const p = { x: this.gridOrigin[0] + (x + 0.5) * g - o.x, y: this.gridOrigin[1] + (j + 0.5) * g - o.y, z: this.gridOrigin[2] + (k + 0.5) * g - o.z };
      if (cuts.length) { d = applySolidBoxCuts(d, cuts, p); if (d >= 0.5 * g) continue; }
      const v = cellVolume * Math.min(1, 0.5 - d / g);
      volume += v;
      const w = v * this.weightAt(j);
      weight += w; mx += w * p.x; my += w * p.y; mz += w * p.z;
      xx += w * (p.x * p.x + own); yy += w * (p.y * p.y + own); zz += w * (p.z * p.z + own);
      xy += w * p.x * p.y; yz += w * p.y * p.z; zx += w * p.z * p.x;
    }
    if (!(volume > 0)) throw new Error(`Sampled body ${this.spec.asset}: the cuts remove the whole body`);
    return {
      volume_m3: volume, mass_kg: density_kg_m3 * weight,
      centerOfMass_m: { x: mx / weight, y: my / weight, z: mz / weight },
      inertiaBody_kg_m2: { x: density_kg_m3 * (yy + zz), y: density_kg_m3 * (xx + zz), z: density_kg_m3 * (xx + yy) },
      products_kg_m2: { x: -density_kg_m3 * xy, y: -density_kg_m3 * yz, z: -density_kg_m3 * zx },
    };
  }

  /** The envelope's volume below a body-frame height (the water a floating hull displaces), cuts opening it. */
  envelopeVolumeBelow(y_m: number, cuts: readonly SolidBoxCut[] = []): number {
    const g = this.cell_m, n = this.cells, o = this.offset_m;
    let volume = 0;
    for (let k = 0, i = 0; k < n[2]; k++) for (let j = 0; j < n[1]; j++) for (let x = 0; x < n[0]; x++, i++) {
      const y = this.gridOrigin[1] + (j + 0.5) * g - o.y;
      const below = Math.min(1, Math.max(0, (y_m - (y - 0.5 * g)) / g));
      if (!below) continue;
      let d = this.envelopeAt[i]!;
      if (cuts.length) d = applySolidBoxCuts(d, cuts, { x: this.gridOrigin[0] + (x + 0.5) * g - o.x, y, z: this.gridOrigin[2] + (k + 0.5) * g - o.z });
      if (d < 0.5 * g) volume += g ** 3 * Math.min(1, 0.5 - d / g) * below;
    }
    return volume;
  }

  /**
   * Box3D's proxy: the body's cells merged into boxes of `block` envelope cells a side, greedily along z, then x, then
   * y, each box's density the body's times its solid fraction, so the boxes weigh what the body does. Contact sees the
   * body to a block's resolution; picking and cuts use `distance`.
   */
  proxyBoxes(density_kg_m3: number, block = 4): SampledBodyProxyBox[] {
    const g = this.cell_m, n = this.cells, B = block, m = n.map(v => Math.ceil(v / B)) as V3, o = this.offset_m, shell = this.spec.shell_m;
    const solid = new Float64Array(m[0] * m[1] * m[2]);
    for (let k = 0, i = 0; k < n[2]; k++) for (let j = 0; j < n[1]; j++) for (let x = 0; x < n[0]; x++, i++) {
      const visible = this.visibleAt[i]!, d = Math.min(visible, Math.max(this.envelopeAt[i]!, -this.envelopeAt[i]! - shell));
      if (d < 0.5 * g) solid[Math.floor(x / B) + m[0] * (Math.floor(j / B) + m[1] * Math.floor(k / B))] += g ** 3 * Math.min(1, 0.5 - d / g) * this.weightAt(j);
    }
    const blockVolume = (B * g) ** 3, used = new Uint8Array(solid.length), occupied = (i: number) => solid[i]! > 0.01 * blockVolume && !used[i];
    const id = (x: number, y: number, z: number) => x + m[0] * (y + m[1] * z);
    const boxes: SampledBodyProxyBox[] = [];
    for (let z = 0; z < m[2]; z++) for (let y = 0; y < m[1]; y++) for (let x = 0; x < m[0]; x++) {
      if (!occupied(id(x, y, z))) continue;
      let z1 = z; while (z1 + 1 < m[2] && occupied(id(x, y, z1 + 1))) z1++;
      const row = (xx: number, yy: number) => { for (let zz = z; zz <= z1; zz++) if (!occupied(id(xx, yy, zz))) return false; return true; };
      let x1 = x; while (x1 + 1 < m[0] && row(x1 + 1, y)) x1++;
      const slab = (yy: number) => { for (let xx = x; xx <= x1; xx++) if (!row(xx, yy)) return false; return true; };
      let y1 = y; while (y1 + 1 < m[1] && slab(y1 + 1)) y1++;
      let mass = 0;
      for (let zz = z; zz <= z1; zz++) for (let yy = y; yy <= y1; yy++) for (let xx = x; xx <= x1; xx++) { used[id(xx, yy, zz)] = 1; mass += solid[id(xx, yy, zz)]!; }
      const lo = [x, y, z].map((v, a) => this.gridOrigin[a]! + v * B * g), hi = [x1, y1, z1].map((v, a) => Math.min(this.gridOrigin[a]! + (v + 1) * B * g, this.gridOrigin[a]! + n[a]! * g));
      const half = { x: (hi[0]! - lo[0]!) / 2, y: (hi[1]! - lo[1]!) / 2, z: (hi[2]! - lo[2]!) / 2 };
      boxes.push({ center_m: { x: lo[0]! + half.x - o.x, y: lo[1]! + half.y - o.y, z: lo[2]! + half.z - o.z }, halfExtents_m: half,
        density_kg_m3: density_kg_m3 * mass / (8 * half.x * half.y * half.z) });
    }
    return boxes;
  }
}
