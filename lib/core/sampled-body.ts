import type { MeshVolume, MeshVolumeMaterial } from "./imported-assets/mesh-volume";
import type { SurfaceMapping } from "./imported-assets/surface-mapping";
import type { Quaternion, Vec3 } from "./model";
import { applySolidBoxCuts, solidBoxCutDistance, validateSolidBoxCuts, type SolidBoxCut } from "./solid-cuts";
import { convexHullVertices, type HullPoint } from "./convex-hull";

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

/** Mass properties from the unit-density sums (SampledBodyGeometry.massSums); a body cut away entirely fails. */
function sampledBodyMassFromSums(asset: string, s: Float64Array): SampledBodyMass {
  const volume = s[0]!, weight = s[1]!;
  if (!(volume > 0) || !(weight > 0)) throw new Error(`Sampled body ${asset}: the cuts remove the whole body`);
  return {
    volume_m3: volume, mass_kg: weight,
    centerOfMass_m: { x: s[2]! / weight, y: s[3]! / weight, z: s[4]! / weight },
    inertiaBody_kg_m2: { x: s[6]! + s[7]!, y: s[5]! + s[7]!, z: s[5]! + s[6]! },
    products_kg_m2: { x: -s[8]!, y: -s[9]!, z: -s[10]! },
  };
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
/** `SampledBodyGeometry.surfaceFinish`: the authored finish's GPU tables (floats; see there). */
export interface SampledBodyFinishTables {
  readonly nodes: Float32Array;
  readonly mappings: Float32Array;
  readonly materials: Float32Array;
  readonly mappingCount: number;
  readonly materialCount: number;
  /** The surface texture layers the asset's images take. */
  readonly textureLayers: number;
}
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
/** Registration order: a geometry's slot, the stable index every GPU table (the solver's support map, the fluid's
 * distance grid, the raster's bricks) keys it by. A slot is never reused while the process lives. */
const slots: SampledBodyGeometry[] = [];
/** The loaded geometry of a spec. A spec whose asset was never loaded fails here, never as an empty body. */
export function sampledBodyGeometry(spec: SampledBodySpec): SampledBodyGeometry {
  validateSampledBodySpec(spec);
  const geometry = geometries.get(sampledBodyKey(spec));
  if (!geometry) throw new Error(`Sampled body asset ${spec.asset} (scale ${spec.scale}) is not loaded`);
  return geometry;
}
export function registerSampledBodyGeometry(geometry: SampledBodyGeometry): SampledBodyGeometry {
  const key = sampledBodyKey(geometry.spec), existing = geometries.get(key);
  if (existing) return existing;
  geometries.set(key, geometry); slots.push(geometry); return geometry;
}
export function sampledBodyGeometryReady(spec: SampledBodySpec): boolean { return geometries.has(sampledBodyKey(spec)); }
/** Every registered geometry, by slot. A GPU program compiled now addresses exactly these. */
export function sampledBodySlots(): readonly SampledBodyGeometry[] { return slots; }
/** The GPU slot of a spec's registered geometry (throws when it is not loaded). */
export function sampledBodySlot(spec: SampledBodySpec): number { return slots.indexOf(sampledBodyGeometry(spec)); }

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
  private readonly assetMaterials: readonly MeshVolumeMaterial[];
  private supportCache?: { points: Float32Array; pad: number; bounding: number; renderHalf: V3 };
  private fluidCache?: Float32Array;
  private skipCache?: Float32Array;
  /** The asset's surface mapping companion (FVM: per-node UV charts and the texture atlas), when it has one. */
  readonly surfaceMapping?: SurfaceMapping;
  /** Per node, in `assetBricks.nodes` order, the asset's own material id (0 air): kept only beside a surface mapping,
   * for the finish of nodes no chart covers. */
  private readonly nodeMaterials?: Uint8Array | Uint16Array;
  private finishCache?: SampledBodyFinishTables;

  constructor(spec: SampledBodySpec, volume: Pick<MeshVolume, "header" | "bricks"> & Partial<Pick<MeshVolume, "surfaceMapping">>) {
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
    this.assetMaterials = h.materials;
    this.brickDims = h.dimensions.map(v => v / 8) as V3;
    this.brickIndex = new Int32Array(this.brickDims[0] * this.brickDims[1] * this.brickDims[2]).fill(-1);
    this.nodes = [];
    const mapping = volume.surfaceMapping;
    if (mapping) {
      if (mapping.header.asset !== spec.asset || mapping.header.brickCount !== volume.bricks.size || mapping.nodes.length !== 2 * 729 * volume.bricks.size)
        throw new Error(`Sampled body ${spec.asset}: the surface mapping does not belong to this volume`);
      this.surfaceMapping = mapping;
      this.nodeMaterials = h.materials.length < 256 ? new Uint8Array(729 * volume.bricks.size) : new Uint16Array(729 * volume.bricks.size);
    }
    for (const brick of volume.bricks.values()) {
      this.nodeMaterials?.set(brick.material, 729 * this.nodes.length);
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
    const intact = this.unitMassProperties([]); // uncached: the moments here are about the asset origin, before the offset
    if (!(intact.volume_m3 > 0)) throw new Error(`Sampled body ${spec.asset}: no solid`);
    const c = intact.centerOfMass_m;
    (this as { offset_m: Vec3 }).offset_m = c;
    this.bounds = { min: { x: lo[0]! - c.x, y: lo[1]! - c.y, z: lo[2]! - c.z }, max: { x: lo[0]! + n[0] * g - c.x, y: lo[1]! + n[1] * g - c.y, z: lo[2]! + n[2] * g - c.z } };
    // Built here, not on first use: init time is free, a frame is not (both cost a shot's frame 15-50 ms on the galleon).
    // The uncut body's sums about the body origin: every body sharing this geometry starts its cut sets from them.
    this.massUncut = this.massSums([]);
    this.brickSkip(); // the visible surface's ray acceleration (raycast)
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
  /**
   * `distance` at the body point (x, y, z) with no cuts, the same arithmetic (bit for bit), and its gradient into `g`:
   * the gradient of the branch the min/max picks, exact for its trilinear piece (zero where the asset reads its band
   * or the envelope's grid is clamped, plus the outward direction past the grid). One lookup for both, no allocation:
   * the cloth contact field's load build (lib/cloth/contact-field.ts) evaluates it millions of times.
   */
  distanceGradient(x: number, y: number, z: number, g: Float64Array): number {
    const s = this.spec.scale, o = this.offset_m;
    // The visible surface: assetDistance at the asset point, times the scale (its gradient is unitless either way).
    let visible: number, vx = 0, vy = 0, vz = 0;
    {
      const px = (x + o.x) / s, py = (y + o.y) / s, pz = (z + o.z) / s;
      const h = this.assetCell, D = this.assetDims;
      const qx = (px - this.assetOrigin[0]) / h, qy = (py - this.assetOrigin[1]) / h, qz = (pz - this.assetOrigin[2]) / h;
      let a = this.band;
      if (qx >= 0 && qy >= 0 && qz >= 0 && qx <= D[0] && qy <= D[1] && qz <= D[2]) {
        const cx = Math.min(Math.floor(qx), D[0] - 1), cy = Math.min(Math.floor(qy), D[1] - 1), cz = Math.min(Math.floor(qz), D[2] - 1);
        const bx = cx >> 3, by = cy >> 3, bz = cz >> 3;
        const b = this.brickIndex[bx + this.brickDims[0] * (by + this.brickDims[1] * bz)]!;
        if (b >= 0) {
          const v = this.nodes[b]!, lx = cx - 8 * bx, ly = cy - 8 * by, lz = cz - 8 * bz;
          const fx = qx - cx, fy = qy - cy, fz = qz - cz, i = lx + 9 * (ly + 9 * lz);
          const v000 = v[i]!, v100 = v[i + 1]!, v010 = v[i + 9]!, v110 = v[i + 10]!, v001 = v[i + 81]!, v101 = v[i + 82]!, v011 = v[i + 90]!, v111 = v[i + 91]!;
          const c00 = v000 * (1 - fx) + v100 * fx, c10 = v010 * (1 - fx) + v110 * fx;
          const c01 = v001 * (1 - fx) + v101 * fx, c11 = v011 * (1 - fx) + v111 * fx;
          const e0 = c00 * (1 - fy) + c10 * fy, e1 = c01 * (1 - fy) + c11 * fy;
          a = e0 * (1 - fz) + e1 * fz;
          vx = (((v100 - v000) * (1 - fy) + (v110 - v010) * fy) * (1 - fz) + ((v101 - v001) * (1 - fy) + (v111 - v011) * fy) * fz) / h;
          vy = ((c10 - c00) * (1 - fz) + (c11 - c01) * fz) / h;
          vz = (e1 - e0) / h;
        }
      }
      visible = a * s;
    }
    // The envelope: gridSample over its cell centres, plus the distance past the grid.
    let envelope: number, ex = 0, ey = 0, ez = 0;
    {
      const field = this.envelopeAt, gc = this.cell_m, n = this.cells;
      const qx = (x + o.x - this.gridOrigin[0]) / gc - 0.5, qy = (y + o.y - this.gridOrigin[1]) / gc - 0.5, qz = (z + o.z - this.gridOrigin[2]) / gc - 0.5;
      const cx = Math.min(Math.max(qx, 0), n[0] - 1), cy = Math.min(Math.max(qy, 0), n[1] - 1), cz = Math.min(Math.max(qz, 0), n[2] - 1);
      const ox = qx - cx, oy = qy - cy, oz = qz - cz, out = ox === 0 && oy === 0 && oz === 0 ? 0 : Math.hypot(ox, oy, oz); // (hypot is slow; inside the grid it is 0)
      const x0 = Math.min(Math.floor(cx), n[0] - 2), y0 = Math.min(Math.floor(cy), n[1] - 2), z0 = Math.min(Math.floor(cz), n[2] - 2);
      const fx = cx - x0, fy = cy - y0, fz = cz - z0, i = x0 + n[0] * (y0 + n[1] * z0), sY = n[0], sZ = n[0] * n[1];
      const v000 = field[i]!, v100 = field[i + 1]!, v010 = field[i + sY]!, v110 = field[i + sY + 1]!;
      const v001 = field[i + sZ]!, v101 = field[i + sZ + 1]!, v011 = field[i + sY + sZ]!, v111 = field[i + sY + sZ + 1]!;
      const c00 = v000 * (1 - fx) + v100 * fx, c10 = v010 * (1 - fx) + v110 * fx;
      const c01 = v001 * (1 - fx) + v101 * fx, c11 = v011 * (1 - fx) + v111 * fx;
      const e0 = c00 * (1 - fy) + c10 * fy, e1 = c01 * (1 - fy) + c11 * fy;
      envelope = e0 * (1 - fz) + e1 * fz + out * gc;
      if (ox === 0) ex = (((v100 - v000) * (1 - fy) + (v110 - v010) * fy) * (1 - fz) + ((v101 - v001) * (1 - fy) + (v111 - v011) * fy) * fz) / gc;
      if (oy === 0) ey = ((c10 - c00) * (1 - fz) + (c11 - c01) * fz) / gc;
      if (oz === 0) ez = (e1 - e0) / gc;
      if (out > 0) { ex += ox / out; ey += oy / out; ez += oz / out; }
    }
    const inner = -envelope - this.spec.shell_m;
    if (inner > envelope) { envelope = inner; ex = -ex; ey = -ey; ez = -ez; }
    if (envelope < visible) { g[0] = ex; g[1] = ey; g[2] = ez; return envelope; }
    g[0] = vx; g[1] = vy; g[2] = vz; return visible;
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
    if (field === "surface") return this.surfaceRaycast(origin, direction, maximum_m, cuts);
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
    // O(grid) for a new cut set (45-90 ms for the galleon), and asked several times a tick by the rigid host (Box3D's
    // body state, the upload, the render list): the unit-density sums are kept per cut set, the mass is linear in the
    // density, and a set one cut beyond a set held (a shot, a stroke) adds only the cells that cut reaches
    // (massSumsAfter).
    const unit = sampledBodyMassFromSums(this.spec.asset, this.unitMassSums(cuts));
    const r = density_kg_m3;
    return {
      volume_m3: unit.volume_m3, mass_kg: r * unit.mass_kg, centerOfMass_m: { ...unit.centerOfMass_m },
      inertiaBody_kg_m2: { x: r * unit.inertiaBody_kg_m2.x, y: r * unit.inertiaBody_kg_m2.y, z: r * unit.inertiaBody_kg_m2.z },
      products_kg_m2: { x: r * unit.products_kg_m2.x, y: r * unit.products_kg_m2.y, z: r * unit.products_kg_m2.z },
    };
  }
  /** The full integral over the whole grid: the reference, and every cut set's path but an appended one's. */
  fullMassProperties(density_kg_m3: number, cuts: readonly SolidBoxCut[] = []): SampledBodyMass {
    validateSolidBoxCuts(cuts);
    const unit = sampledBodyMassFromSums(this.spec.asset, this.massSums(cuts));
    const r = density_kg_m3;
    return { volume_m3: unit.volume_m3, mass_kg: r * unit.mass_kg, centerOfMass_m: unit.centerOfMass_m,
      inertiaBody_kg_m2: { x: r * unit.inertiaBody_kg_m2.x, y: r * unit.inertiaBody_kg_m2.y, z: r * unit.inertiaBody_kg_m2.z },
      products_kg_m2: { x: r * unit.products_kg_m2.x, y: r * unit.products_kg_m2.y, z: r * unit.products_kg_m2.z } };
  }
  private readonly massCache = new Map<string, Float64Array>();
  /** The uncut body's unit-density sums (computed at construction): never evicted. */
  private readonly massUncut: Float64Array;
  private readonly layerCache = new Map<string, Float64Array>();
  /**
   * The unit-density sums for a cut set: cached; else, when the set less its last cut is cached (a shot or a stroke
   * appends one cut; the uncut sums are always held), those sums updated by the last cut alone; else (load, a reorder,
   * an undo past the cache) the full integral. Keyed by cut set, not by body: bodies sharing this geometry (two
   * galleons) each extend their own sets. Nothing is ever subtracted out of a set, so a set's sums are at most its cut
   * count (BODY_CUT_CAPACITY) appends from a full integral, and an edit history cannot accumulate error.
   */
  private unitMassSums(cuts: readonly SolidBoxCut[]): Float64Array {
    if (!cuts.length) return this.massUncut;
    return this.cached(this.massCache, cuts, () => {
      const before = cuts.slice(0, -1), base = before.length ? this.massCache.get(JSON.stringify(before)) : this.massUncut;
      return base ? this.massSumsAfter(base, before, cuts[cuts.length - 1]!) : this.massSums(cuts);
    });
  }
  /** A small per-cut-set cache (the most recent sets: a hull's cuts only grow). */
  private cached<T>(cache: Map<string, T>, cuts: readonly SolidBoxCut[], make: () => T): T {
    const key = cuts.length ? JSON.stringify(cuts) : "";
    let value = cache.get(key);
    if (value === undefined) {
      value = make();
      if (cache.size >= 8) cache.delete(cache.keys().next().value!);
    } else cache.delete(key);
    cache.set(key, value);
    return value;
  }
  private unitMassProperties(cuts: readonly SolidBoxCut[]): SampledBodyMass {
    return sampledBodyMassFromSums(this.spec.asset, this.massSums(cuts));
  }
  /** A cell's uncut distance for the mass: inside the visible surface and within the shell under the envelope. */
  private massDistance(i: number): number {
    const visible = this.visibleAt[i]!;
    return Math.min(visible, Math.max(this.envelopeAt[i]!, -this.envelopeAt[i]! - this.spec.shell_m));
  }
  /** Adds `sign` times cell (x, j, k)'s contribution at distance d: its occupancy is the linear ramp of d over one cell
   * (1 at -g/2, 0 at +g/2), with its exact second moments. */
  private accumulate(sums: Float64Array, sign: number, x: number, j: number, k: number, d: number) {
    const g = this.cell_m;
    if (d >= 0.5 * g) return;
    const o = this.offset_m, own = g * g / 12;
    const px = this.gridOrigin[0] + (x + 0.5) * g - o.x, py = this.gridOrigin[1] + (j + 0.5) * g - o.y, pz = this.gridOrigin[2] + (k + 0.5) * g - o.z;
    const v = sign * g ** 3 * Math.min(1, 0.5 - d / g), w = v * this.weightAt(j);
    sums[0]! += v; sums[1]! += w; sums[2]! += w * px; sums[3]! += w * py; sums[4]! += w * pz;
    sums[5]! += w * (px * px + own); sums[6]! += w * (py * py + own); sums[7]! += w * (pz * pz + own);
    sums[8]! += w * px * py; sums[9]! += w * py * pz; sums[10]! += w * pz * px;
  }
  private cellPoint(x: number, j: number, k: number): Vec3 {
    const g = this.cell_m, o = this.offset_m;
    return { x: this.gridOrigin[0] + (x + 0.5) * g - o.x, y: this.gridOrigin[1] + (j + 0.5) * g - o.y, z: this.gridOrigin[2] + (k + 0.5) * g - o.z };
  }
  /** The full integral's unit-density sums (f64): volume, weight, first moments, then xx, yy, zz, xy, yz, zx. */
  private massSums(cuts: readonly SolidBoxCut[]): Float64Array {
    const n = this.cells, sums = new Float64Array(11);
    for (let k = 0, i = 0; k < n[2]; k++) for (let j = 0; j < n[1]; j++) for (let x = 0; x < n[0]; x++, i++) {
      let d = this.massDistance(i);
      if (d >= 0.5 * this.cell_m) continue;
      if (cuts.length) d = applySolidBoxCuts(d, cuts, this.cellPoint(x, j, k));
      this.accumulate(sums, 1, x, j, k, d);
    }
    return sums;
  }
  /** `sums` (the set `before`'s) with `cut` appended: only cells whose centre lies within half a cell of the cut's box
   * change (beyond, max(d, -sdf) leaves them empty or whole either way), and each is replaced exactly. */
  private massSumsAfter(sums: Float64Array, before: readonly SolidBoxCut[], cut: SolidBoxCut): Float64Array {
    const out = sums.slice(), g = this.cell_m, n = this.cells, o = this.offset_m, h = cut.halfExtents_m, q = cut.orientation;
    const reach = [0, 0, 0];
    for (const e of [{ x: h.x, y: 0, z: 0 }, { x: 0, y: h.y, z: 0 }, { x: 0, y: 0, z: h.z }]) {
      const w = rotate(q, e); reach[0]! += Math.abs(w.x); reach[1]! += Math.abs(w.y); reach[2]! += Math.abs(w.z);
    }
    const c = [cut.center_m.x + o.x, cut.center_m.y + o.y, cut.center_m.z + o.z];
    const lo = [0, 1, 2].map(a => Math.max(0, Math.floor((c[a]! - reach[a]! - 0.5 * g - this.gridOrigin[a]!) / g - 0.5) - 1));
    const hi = [0, 1, 2].map(a => Math.min(n[a]! - 1, Math.ceil((c[a]! + reach[a]! + 0.5 * g - this.gridOrigin[a]!) / g - 0.5) + 1));
    for (let k = lo[2]!; k <= hi[2]!; k++) for (let j = lo[1]!; j <= hi[1]!; j++) for (let x = lo[0]!; x <= hi[0]!; x++) {
      let d = this.massDistance(x + n[0] * (j + n[1] * k));
      if (d >= 0.5 * g) continue;
      const p = this.cellPoint(x, j, k);
      d = applySolidBoxCuts(d, before, p);
      const next = Math.max(d, -solidBoxCutDistance(cut, p));
      if (next === d) continue;
      this.accumulate(out, -1, x, j, k, d); this.accumulate(out, 1, x, j, k, next);
    }
    return out;
  }

  /** The envelope's volume below a body-frame height (the water a floating hull displaces), cuts opening it. */
  envelopeVolumeBelow(y_m: number, cuts: readonly SolidBoxCut[] = []): number {
    // Each cell's share is its layer's linear ramp in y_m, so the volume is a sum over layers of (the layer's envelope
    // volume, kept per cut set) times that ramp: O(layers) a call instead of O(grid).
    const g = this.cell_m, n = this.cells, o = this.offset_m;
    const layers = this.cached(this.layerCache, cuts, () => {
      const out = new Float64Array(n[1]);
      for (let k = 0, i = 0; k < n[2]; k++) for (let j = 0; j < n[1]; j++) for (let x = 0; x < n[0]; x++, i++) {
        let d = this.envelopeAt[i]!;
        if (cuts.length) d = applySolidBoxCuts(d, cuts, { x: this.gridOrigin[0] + (x + 0.5) * g - o.x, y: this.gridOrigin[1] + (j + 0.5) * g - o.y, z: this.gridOrigin[2] + (k + 0.5) * g - o.z });
        if (d < 0.5 * g) out[j] = out[j]! + g ** 3 * Math.min(1, 0.5 - d / g);
      }
      return out;
    });
    let volume = 0;
    for (let j = 0; j < n[1]; j++) {
      const y = this.gridOrigin[1] + (j + 0.5) * g - o.y;
      const below = Math.min(1, Math.max(0, (y_m - (y - 0.5 * g)) / g));
      if (below) volume += layers[j]! * below;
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

  // ---- the GPU tables -----------------------------------------------------

  /** The body's cells: within a half diagonal of the collision body (so every point of the surface and the shell lies
   * in one), by envelope-grid index. */
  private bodyAt(i: number): number { return Math.min(this.visibleAt[i]!, Math.max(this.envelopeAt[i]!, -this.envelopeAt[i]! - this.spec.shell_m)); }
  private support() {
    if (this.supportCache) return this.supportCache;
    const g = this.cell_m, n = this.cells, o = this.offset_m, pad = SQRT3_2 * g;
    // A vertex of the convex hull is the least or the greatest x of its own row (anything between is a convex
    // combination of the two), so the rows' extremes carry the hull exactly.
    const candidates: HullPoint[] = [];
    for (let k = 0; k < n[2]; k++) for (let j = 0; j < n[1]; j++) {
      let lo = -1, hi = -1;
      for (let x = 0, i = n[0] * (j + n[1] * k); x < n[0]; x++, i++) if (this.bodyAt(i) < pad) { if (lo < 0) lo = x; hi = x; }
      if (lo < 0) continue;
      const y = this.gridOrigin[1] + (j + 0.5) * g - o.y, z = this.gridOrigin[2] + (k + 0.5) * g - o.z;
      for (const x of lo === hi ? [lo] : [lo, hi]) candidates.push([this.gridOrigin[0] + (x + 0.5) * g - o.x, y, z]);
    }
    const hull = convexHullVertices(candidates).map(p => p.map(Math.fround) as unknown as HullPoint);
    const points = new Float32Array(hull.flat());
    let bounding = 0; const lo: V3 = [Infinity, Infinity, Infinity], hi: V3 = [-Infinity, -Infinity, -Infinity];
    for (const p of hull) { bounding = Math.max(bounding, Math.hypot(...p)); for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], p[a]!); hi[a] = Math.max(hi[a], p[a]!); } }
    const renderHalf = [0, 1, 2].map(a => Math.fround(Math.max(-lo[a]!, hi[a]!) + pad)) as V3;
    return this.supportCache = { points, pad: Math.fround(pad), bounding: Math.fround((bounding + pad) * (1 + 1e-6)), renderHalf };
  }
  /** The convex hull of the body's cells (body frame, f32-rounded xyz triples): with `supportPad_m`, its support map. */
  get supportPoints(): Float32Array { return this.support().points; }
  /** What every support point stands for: its cell's half diagonal. */
  get supportPad_m(): number { return this.support().pad; }
  /** The collision support map along a unit body-frame direction: every point of the body lies within it. */
  supportRadius(local: Vec3): number {
    const { points, pad } = this.support();
    let best = -Infinity;
    for (let i = 0; i < points.length; i += 3) best = Math.max(best, points[i]! * local.x + points[i + 1]! * local.y + points[i + 2]! * local.z);
    return best + pad;
  }
  private envelopeCache?: number;
  /** The intact envelope's volume (what the hull displaces fully submerged). */
  get envelopeVolume_m3(): number { return this.envelopeCache ??= this.envelopeVolumeBelow(Infinity); }
  /** Rotation-invariant radius about the body origin. */
  get boundingRadius_m(): number { return this.support().bounding; }
  /** Half-extents about the origin of the box holding the whole body (the raster's proxy). */
  get renderHalfExtent_m(): readonly [number, number, number] { return this.support().renderHalf; }

  /**
   * The fluid's grid: the collision body's distance at every envelope-grid cell centre, a conservative lower bound
   * past the asset's narrow band. The asset stores distance only within `band` of its surface (it reads +band beyond),
   * so far cells would all read as next to the body and every fluid tile near it; past a half diagonal, a cell takes the
   * larger of that and its distance to the nearest near cell less a half diagonal (every surface point lies in a near
   * cell). 1-Lipschitz up to the trilinear's own error, never over the true distance, so tile skips stay safe.
   */
  fluidGrid(): Float32Array {
    if (this.fluidCache) return this.fluidCache;
    const g = this.cell_m, n = this.cells, count = n[0] * n[1] * n[2], near = SQRT3_2 * g;
    const out = new Float32Array(count), feature = new Uint8Array(count);
    for (let i = 0; i < count; i++) { out[i] = this.bodyAt(i); if (out[i]! < near) feature[i] = 1; }
    const squared = squaredDistanceTransform(feature, n);
    for (let i = 0; i < count; i++) if (!feature[i]) out[i] = Math.max(out[i]!, (Math.sqrt(squared[i]!) - SQRT3_2) * g);
    return this.fluidCache = out;
  }
  /** The fluid's distance at a body point, exactly as the GPU samples it: trilinear over `fluidGrid`, minus the cuts. */
  fluidDistance(p: Vec3, cuts?: readonly SolidBoxCut[]): number {
    const o = this.offset_m;
    return applySolidBoxCuts(this.gridSample(this.fluidGrid(), p.x + o.x, p.y + o.y, p.z + o.z), cuts, p);
  }
  /** Where the envelope grid sits: asset-scaled metres of cell 0's corner. */
  get gridOrigin_m(): readonly [number, number, number] { return this.gridOrigin; }
  /** The envelope's signed distance at each grid cell centre (x fastest): envelopeDistance there, uncut. Read only. */
  get envelopeCells(): Readonly<Float32Array> { return this.envelopeAt; }

  /** The asset's bricks, for the raster: the dense index (-1 empty) and per-brick nodes (excluded materials masked). */
  get assetBricks(): { readonly index: Int32Array; readonly dims: readonly [number, number, number]; readonly nodes: readonly Float32Array[];
    readonly origin: readonly [number, number, number]; readonly cell: number; readonly band: number } {
    return { index: this.brickIndex, dims: this.brickDims, nodes: this.nodes, origin: this.assetOrigin, cell: this.assetCell, band: this.band };
  }
  /**
   * The authored finish of the visible surface as GPU tables (sampled-body-gpu.ts packs them after the raster's), or
   * undefined for an asset with no surface mapping. The same records static scenery reads from `packMeshAsset`, so a
   * moving body shades as the asset does placed as scenery (lib/svo/features/materials/sampled-body-finish.wgsl.ts):
   * - nodes: per node of `assetBricks.nodes`, its chart (a mapping record; 0 none) and the authored shading normal
   *   (octahedral, 12 bits a component; -1 when the node has no chart and uses the traced normal);
   * - mappings: per record three texels, the u row and the v row (taking asset metres relative to the asset's origin)
   *   and the tangent (xyz) with w = ±(material + 1), the sign the bitangent's;
   * - materials: per material four texels, the factor (rgb, roughness), the colour/normal layers (-1 none) with the
   *   normal strength and metallic, the image size (width, height, mip levels) with the palette metallic, and the
   *   palette colour and roughness (the FVX material of the same name: what static scenery shows without textures and
   *   on a cut face).
   * A node no chart covers takes a chart of its FVX material's palette (appended after the asset's records), so it
   * still shows its authored material, as static scenery's palette fallback does; a node of an excluded material takes
   * none (the body has no such surface).
   */
  surfaceFinish(): SampledBodyFinishTables | undefined {
    const mapping = this.surfaceMapping, materials = this.nodeMaterials;
    if (!mapping || !materials) return undefined;
    if (this.finishCache) return this.finishCache;
    const mh = mapping.header, palette = this.assetMaterials, fvm = mh.materials, M = fvm.length, N = mh.mappingCount, F = palette.length;
    if (N + F >= 1 << 24) throw new Error(`Sampled body ${this.spec.asset}: ${N + F} surface charts exceed the finish tables' 2^24`);
    const records = new Float32Array(mapping.mappings.buffer, mapping.mappings.byteOffset, mapping.mappings.length);
    const out = new Float32Array(12 * (N + F)), origin = this.assetOrigin;
    for (let m = 1; m < N; m++) {
      const at = 16 * m, to = 12 * m;
      for (const row of [0, 4]) {
        out.set(records.subarray(at + row, at + row + 4), to + row);
        out[to + row + 3] = records[at + row + 3]! + records[at + row]! * origin[0] + records[at + row + 1]! * origin[1] + records[at + row + 2]! * origin[2];
      }
      out.set(records.subarray(at + 8, at + 11), to + 8);
      out[to + 11] = Math.sign(records[at + 11]!) * (mapping.mappings[at + 12]! + 1);
    }
    for (let k = 0; k < F; k++) out.set([0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, M + k + 1], 12 * (N + k));
    const table = new Float32Array(16 * (M + F)), layer = (v: number) => v === 0xffffffff ? -1 : v;
    fvm.forEach((m, j) => {
      const twin = palette.find(p => p.name === m.name);
      table.set([...m.baseColorFactor, m.roughnessFactor, layer(m.colorRoughnessLayer), layer(m.normalLayer), m.normalStrength, m.metallicFactor,
        mh.textureWidth, mh.textureHeight, mh.mipLevelCount, twin ? twin.metallic : m.metallicFactor,
        ...(twin ? twin.baseColorLinear : m.baseColorFactor), twin ? twin.roughness : m.roughnessFactor], 16 * j);
    });
    palette.forEach((p, k) => table.set([...p.baseColorLinear, p.roughness, -1, -1, 1, p.metallic, 1, 1, 1, p.metallic, ...p.baseColorLinear, p.roughness], 16 * (M + k)));
    // The materials the body leaves out (cloth, rigging) have no surface on it: their nodes take no chart.
    const excluded = new Set((this.spec.exclude ?? []).map(name => palette.findIndex(p => p.name === name) + 1));
    const count = materials.length, nodes = new Float32Array(2 * count), words = mapping.nodes;
    for (let i = 0; i < count; i++) {
      const chart = words[2 * i]!, material = materials[i]!;
      if (excluded.has(material)) continue;
      if (chart) {
        const w = words[2 * i + 1]!;
        nodes[2 * i] = chart; nodes[2 * i + 1] = Math.round((w & 65535) * 4095 / 65535) + 4096 * Math.round((w >>> 16) * 4095 / 65535);
      } else if (material) { nodes[2 * i] = N + material - 1; nodes[2 * i + 1] = -1; }
    }
    return this.finishCache = { nodes, mappings: out, materials: table, mappingCount: N + F, materialCount: M + F, textureLayers: mh.textureLayerCount };
  }
  /** Per brick: a lower bound on the distance (body metres) from anywhere in an empty brick to any non-empty one. */
  brickSkip(): Float32Array {
    if (this.skipCache) return this.skipCache;
    const n = this.brickDims, feature = Uint8Array.from(this.brickIndex, b => b >= 0 ? 1 : 0);
    const squared = squaredDistanceTransform(feature, n), edge = 8 * this.assetCell * this.spec.scale;
    return this.skipCache = Float32Array.from(squared, (d2, i) => feature[i] ? 0 : Math.max(0, (Math.sqrt(d2) - Math.sqrt(3)) * edge));
  }
  /**
   * The visible surface along a body-frame ray, the raster's algorithm (its GPU twin is `sampledSurfaceHit`): clipped
   * to the asset's box, empty bricks are crossed in one step (to the brick's far face, or further by its skip
   * distance), occupied ones sphere traced with a floor of a fifth of an asset cell, the crossing bisected.
   */
  private surfaceRaycast(origin: Vec3, direction: Vec3, maximum_m: number, cuts?: readonly SolidBoxCut[]): SampledBodyHit | null {
    const s = this.spec.scale, o = this.offset_m, E = this.assetCell * s, B = 8 * E, D = this.assetDims, bd = this.brickDims;
    const lo = [this.assetOrigin[0] * s - o.x, this.assetOrigin[1] * s - o.y, this.assetOrigin[2] * s - o.z];
    const O = [origin.x, origin.y, origin.z], R = [direction.x, direction.y, direction.z];
    let t0 = 0, t1 = maximum_m;
    for (let a = 0; a < 3; a++) {
      const hi = lo[a]! + D[a]! * E;
      if (Math.abs(R[a]!) < 1e-15) { if (O[a]! < lo[a]! || O[a]! > hi) return null; continue; }
      let ta = (lo[a]! - O[a]!) / R[a]!, tb = (hi - O[a]!) / R[a]!; if (ta > tb) [ta, tb] = [tb, ta];
      t0 = Math.max(t0, ta); t1 = Math.min(t1, tb);
    }
    if (!(t0 <= t1)) return null;
    const at = (t: number): Vec3 => ({ x: O[0]! + R[0]! * t, y: O[1]! + R[1]! * t, z: O[2]! + R[2]! * t });
    const f = (t: number) => this.surfaceDistance(at(t), cuts), skip = this.brickSkip();
    const floor = 0.2 * E;
    const hit = (a: number, c: number): SampledBodyHit => {
      for (let i = 0; i < 30; i++) { const m = 0.5 * (a + c); if (f(m) <= 0) c = m; else a = m; }
      return { t: c, point: at(c), normal: this.normal(at(c), cuts, "surface") };
    };
    let t = t0, d = f(t);
    if (d <= 0) return { t, point: at(t), normal: this.normal(at(t), cuts, "surface") };
    while (t < t1) {
      const b = [0, 1, 2].map(a => Math.min(Math.max(Math.floor((O[a]! + R[a]! * t - lo[a]!) / B), 0), bd[a]! - 1));
      const brick = b[0]! + bd[0] * (b[1]! + bd[1] * b[2]!);
      let next: number;
      if (this.brickIndex[brick]! < 0) {
        let exit = Infinity;
        for (let a = 0; a < 3; a++) if (Math.abs(R[a]!) >= 1e-15) exit = Math.min(exit, (lo[a]! + (b[a]! + (R[a]! > 0 ? 1 : 0)) * B - O[a]!) / R[a]!);
        next = Math.max(exit, t + skip[brick]!) + 1e-4 * E;
      } else next = t + Math.max(0.8 * d, floor);
      next = Math.min(t1, next);
      const dn = f(next);
      if (dn <= 0) return hit(t, next);
      if (next >= t1) break;
      t = next; d = dn;
    }
    return null;
  }
}
