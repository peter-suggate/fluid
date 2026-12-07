/**
 * Box3D's collision proxy under a body's cuts (AGENTS.md: one edit opens every surface, with no duplicate collision
 * left inside the opening). A body's colliders are boxes; a cut is an oriented box (core/solid-cuts, the same list the
 * fluid, the raster, the cloth and picking read). A convex piece minus a box is exactly the union of at most six convex
 * pieces: the part beyond the cut's first face, then the part within it but beyond its second face, and so on, so
 * the pieces tile the remainder without overlap. Only pieces the cut overlaps are split; with the cut aligned to a box
 * the pieces are boxes again.
 *
 * Mass follows the geometry, not the proxy: `inertiaBox` is the uniform box with a body's mass, centre of mass and
 * inertia tensor, which Box3D (whose mass comes only from its shapes' densities) carries as one shape that collides with
 * nothing, while the proxy pieces carry contact alone.
 */
import type { Quaternion, Vec3 } from '../../../core/model';
import type { SolidBoxCut } from '../../../core/solid-cuts';

/** Inside: n . x <= d. */
export interface ProxyPlane { readonly n: Vec3; readonly d: number }
export interface ProxyPiece {
  readonly planes: readonly ProxyPlane[];
  readonly vertices: readonly Vec3[];
  readonly volume_m3: number;
  /** Set when the piece is a box aligned with the body's axes (Box3D takes it as a box, not a hull). */
  readonly box?: { readonly center_m: Vec3; readonly halfExtents_m: Vec3 };
}

/** The most collision pieces one body's proxy holds once cut: past it a cut fails, by name, rather than dropping. */
export const PROXY_PIECE_CAPACITY = 1024;
/** A piece thinner than this along every one of its faces' normals is no collision surface (Box3D's own linear slop is
 * 5 mm): such slivers, where a cut face lies on a proxy face, are not made. */
export const PROXY_SLIVER_M = 1e-5;

const dot = (a: Vec3, b: Vec3) => a.x * b.x + a.y * b.y + a.z * b.z;
const cross = (a: Vec3, b: Vec3): Vec3 => ({ x: a.y * b.z - a.z * b.y, y: a.z * b.x - a.x * b.z, z: a.x * b.y - a.y * b.x });
const scale = (a: Vec3, s: number): Vec3 => ({ x: a.x * s, y: a.y * s, z: a.z * s });
const add = (a: Vec3, b: Vec3): Vec3 => ({ x: a.x + b.x, y: a.y + b.y, z: a.z + b.z });
const sub = (a: Vec3, b: Vec3): Vec3 => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z });
function rotate(q: Quaternion, v: Vec3): Vec3 {
  const t = scale(cross(q, v), 2);
  return add(add(v, scale(t, q.w)), cross(q, t));
}
const AXES: readonly Vec3[] = [{ x: 1, y: 0, z: 0 }, { x: 0, y: 1, z: 0 }, { x: 0, y: 0, z: 1 }];

/** The six faces of an oriented box (its axes are `orientation`'s columns: points center + R u, |u| <= half). */
export function boxPlanes(center: Vec3, half: Vec3, orientation: Quaternion = { w: 1, x: 0, y: 0, z: 0 }): ProxyPlane[] {
  const h = [half.x, half.y, half.z];
  return AXES.flatMap((axis, a) => {
    const n = rotate(orientation, axis), c = dot(n, center);
    return [{ n, d: c + h[a]! }, { n: scale(n, -1), d: -c + h[a]! }];
  });
}
/** A cut's faces, in the frame its centre is given in (solidBoxCutDistance's convention). */
export const cutPlanes = (cut: SolidBoxCut) => boxPlanes(cut.center_m, cut.halfExtents_m, cut.orientation);

/** The convex polytope of `planes`, or undefined when it has no volume. */
export function convexPiece(planes: readonly ProxyPlane[]): ProxyPiece | undefined {
  const size = planes.reduce((s, p) => Math.max(s, Math.abs(p.d)), 1e-3), eps = 1e-9 * size;
  const vertices: Vec3[] = [];
  for (let i = 0; i < planes.length; i++) for (let j = i + 1; j < planes.length; j++) {
    const ij = cross(planes[i]!.n, planes[j]!.n);
    for (let k = j + 1; k < planes.length; k++) {
      const det = dot(planes[k]!.n, ij);
      if (Math.abs(det) < 1e-12) continue;
      const a = planes[i]!, b = planes[j]!, c = planes[k]!;
      const p = scale(add(add(scale(cross(b.n, c.n), a.d), scale(cross(c.n, a.n), b.d)), scale(ij, c.d)), 1 / det);
      if (planes.every(q => dot(q.n, p) <= q.d + eps) && !vertices.some(v => Math.abs(v.x - p.x) + Math.abs(v.y - p.y) + Math.abs(v.z - p.z) < 4 * eps)) vertices.push(p);
    }
  }
  if (vertices.length < 4) return undefined;
  // Thickness along every face normal it has: a sliver is no piece.
  const faces = planes.filter(q => vertices.filter(v => Math.abs(dot(q.n, v) - q.d) <= 4 * eps).length >= 3);
  if (faces.some(q => { let lo = Infinity, hi = -Infinity; for (const v of vertices) { const s = dot(q.n, v); lo = Math.min(lo, s); hi = Math.max(hi, s); } return hi - lo < PROXY_SLIVER_M; })) return undefined;
  // Volume: pyramids from the centroid over each face.
  const centroid = scale(vertices.reduce(add, { x: 0, y: 0, z: 0 }), 1 / vertices.length);
  let volume = 0;
  for (const q of faces) {
    const on = vertices.filter(v => Math.abs(dot(q.n, v) - q.d) <= 4 * eps);
    const c = scale(on.reduce(add, { x: 0, y: 0, z: 0 }), 1 / on.length);
    const u = Math.abs(q.n.x) < 0.9 ? cross(q.n, AXES[0]!) : cross(q.n, AXES[1]!), w = cross(q.n, u);
    const ring = on.map(v => ({ v, a: Math.atan2(dot(sub(v, c), w), dot(sub(v, c), u)) })).sort((x, y) => x.a - y.a).map(e => e.v);
    let area = 0;
    for (let i = 0; i < ring.length; i++) area += dot(q.n, cross(sub(ring[i]!, c), sub(ring[(i + 1) % ring.length]!, c))) / 2;
    volume += Math.abs(area) * (q.d - dot(q.n, centroid)) / 3;
  }
  if (!(volume > 0)) return undefined;
  const lo = { x: Math.min(...vertices.map(v => v.x)), y: Math.min(...vertices.map(v => v.y)), z: Math.min(...vertices.map(v => v.z)) };
  const hi = { x: Math.max(...vertices.map(v => v.x)), y: Math.max(...vertices.map(v => v.y)), z: Math.max(...vertices.map(v => v.z)) };
  const half = scale(sub(hi, lo), 0.5), aabb = 8 * half.x * half.y * half.z;
  const box = vertices.length === 8 && Math.abs(aabb - volume) <= 1e-9 * Math.max(aabb, 1e-12) + 1e-15 ? { center_m: scale(add(lo, hi), 0.5), halfExtents_m: half } : undefined;
  return { planes: faces, vertices, volume_m3: volume, ...(box ? { box } : {}) };
}

/** A collider box (body frame) as a piece. */
export function boxPiece(center: Vec3, half: Vec3, orientation?: Quaternion): ProxyPiece {
  const piece = convexPiece(boxPlanes(center, half, orientation));
  if (!piece) throw new Error(`Box3D proxy: a collider box of half extents ${JSON.stringify(half)} has no volume`);
  return piece;
}

/** The cut box's half reach along each axis (its turned half extents' bound). */
function cutReach(cut: SolidBoxCut): Vec3 {
  const h = cut.halfExtents_m, reach = { x: 0, y: 0, z: 0 };
  for (const e of [{ x: h.x, y: 0, z: 0 }, { x: 0, y: h.y, z: 0 }, { x: 0, y: 0, z: h.z }]) {
    const w = rotate(cut.orientation, e); reach.x += Math.abs(w.x); reach.y += Math.abs(w.y); reach.z += Math.abs(w.z);
  }
  return reach;
}

/** `piece` minus the cut: the piece itself when the cut misses it, else the pieces that tile the remainder. */
export function subtractCut(piece: ProxyPiece, cut: SolidBoxCut): ProxyPiece[] {
  // Bounds first: the cut's world box against the piece's vertices, so a shot pays only near where it lands.
  const r = cutReach(cut);
  for (const axis of ['x', 'y', 'z'] as const) {
    let lo = Infinity, hi = -Infinity;
    for (const v of piece.vertices) { lo = Math.min(lo, v[axis]); hi = Math.max(hi, v[axis]); }
    if (lo >= cut.center_m[axis] + r[axis] || hi <= cut.center_m[axis] - r[axis]) return [piece];
  }
  const faces = cutPlanes(cut);
  if (!convexPiece([...piece.planes, ...faces])) return [piece];
  const out: ProxyPiece[] = [];
  for (let j = 0; j < faces.length; j++) {
    const beyond = { n: scale(faces[j]!.n, -1), d: -faces[j]!.d };
    const part = convexPiece([...piece.planes, beyond, ...faces.slice(0, j)]);
    if (part) out.push(part);
  }
  return out;
}

/** Every collider piece under every cut, in order; past `capacity` pieces it fails explicitly, naming the body. */
export function cutProxy(owner: string, pieces: readonly ProxyPiece[], cuts: readonly SolidBoxCut[], capacity = PROXY_PIECE_CAPACITY): ProxyPiece[] {
  let current = [...pieces];
  for (const cut of cuts) {
    current = current.flatMap(p => subtractCut(p, cut));
    if (current.length > capacity) throw new Error(`Box3D proxy of ${owner}: its cuts split its collision boxes into ${current.length} pieces, past the ${capacity} a body holds (PROXY_PIECE_CAPACITY)`);
  }
  return current;
}

/** Mass properties about the body origin: inertia's diagonal and its products (core/sampled-body's convention). */
export interface BodyMassMoments { readonly mass_kg: number; readonly centerOfMass_m: Vec3; readonly inertiaBody_kg_m2: Vec3; readonly products_kg_m2: Vec3 }
/** The uniform box with this mass, centre of mass and inertia tensor: its centre, half extents, orientation (its axes
 * the principal axes) and density. A body whose principal moments break the triangle inequality has none: it fails. */
export function inertiaBox(owner: string, m: BodyMassMoments): { center_m: Vec3; halfExtents_m: Vec3; orientation: Quaternion; density_kg_m3: number; corners: Vec3[] } {
  const M = m.mass_kg, c = m.centerOfMass_m, I = m.inertiaBody_kg_m2, P = m.products_kg_m2;
  if (!(M > 0)) throw new Error(`Box3D mass of ${owner}: no mass (${M} kg)`);
  // The tensor about the origin, then about the centre of mass (parallel axis).
  const cc = dot(c, c);
  const T = [[I.x, P.x, P.z], [P.x, I.y, P.y], [P.z, P.y, I.z]];
  const cv = [c.x, c.y, c.z];
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) T[i]![j]! -= M * ((i === j ? cc : 0) - cv[i]! * cv[j]!);
  const { values, vectors } = symmetricEigen(T);
  const half = [0, 1, 2].map(a => { const s = values[(a + 1) % 3]! + values[(a + 2) % 3]! - values[a]!; return Math.sqrt(1.5 * s / M); });
  if (!half.every(h => h > 0 && Number.isFinite(h))) throw new Error(`Box3D mass of ${owner}: principal moments ${values.map(v => v.toExponential(3)).join(', ')} admit no uniform box`);
  // Columns of `vectors` are the principal axes; a right-handed frame.
  const ax = [0, 1, 2].map(a => ({ x: vectors[0]![a]!, y: vectors[1]![a]!, z: vectors[2]![a]! }));
  if (dot(cross(ax[0]!, ax[1]!), ax[2]!) < 0) ax[2] = scale(ax[2]!, -1);
  const orientation = matrixQuaternion(ax[0]!, ax[1]!, ax[2]!);
  const halfExtents_m = { x: half[0]!, y: half[1]!, z: half[2]! };
  const corners = [0, 1, 2, 3, 4, 5, 6, 7].map(i => add(c, add(add(scale(ax[0]!, i & 1 ? half[0]! : -half[0]!), scale(ax[1]!, i & 2 ? half[1]! : -half[1]!)), scale(ax[2]!, i & 4 ? half[2]! : -half[2]!))));
  return { center_m: { ...c }, halfExtents_m, orientation, density_kg_m3: M / (8 * half[0]! * half[1]! * half[2]!), corners };
}

/** Jacobi eigen-decomposition of a symmetric 3x3: eigenvalues and the eigenvectors as columns. */
function symmetricEigen(A: number[][]): { values: number[]; vectors: number[][] } {
  const a = A.map(r => [...r]), v = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let sweep = 0; sweep < 64; sweep++) {
    const off = a[0]![1]! ** 2 + a[0]![2]! ** 2 + a[1]![2]! ** 2;
    if (off <= 1e-30 * (a[0]![0]! ** 2 + a[1]![1]! ** 2 + a[2]![2]! ** 2)) break;
    for (const [p, q] of [[0, 1], [0, 2], [1, 2]] as const) {
      if (Math.abs(a[p]![q]!) < 1e-300) continue;
      const theta = (a[q]![q]! - a[p]![p]!) / (2 * a[p]![q]!);
      const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1)), cs = 1 / Math.sqrt(t * t + 1), sn = t * cs;
      for (let k = 0; k < 3; k++) { const kp = a[k]![p]!, kq = a[k]![q]!; a[k]![p] = cs * kp - sn * kq; a[k]![q] = sn * kp + cs * kq; }
      for (let k = 0; k < 3; k++) { const pk = a[p]![k]!, qk = a[q]![k]!; a[p]![k] = cs * pk - sn * qk; a[q]![k] = sn * pk + cs * qk; }
      for (let k = 0; k < 3; k++) { const kp = v[k]![p]!, kq = v[k]![q]!; v[k]![p] = cs * kp - sn * kq; v[k]![q] = sn * kp + cs * kq; }
    }
  }
  return { values: [a[0]![0]!, a[1]![1]!, a[2]![2]!], vectors: v };
}
/** The rotation whose columns are the orthonormal right-handed axes x, y, z. */
function matrixQuaternion(x: Vec3, y: Vec3, z: Vec3): Quaternion {
  const m00 = x.x, m11 = y.y, m22 = z.z, trace = m00 + m11 + m22;
  let q: Quaternion;
  if (trace > 0) { const s = Math.sqrt(trace + 1) * 2; q = { w: s / 4, x: (y.z - z.y) / s, y: (z.x - x.z) / s, z: (x.y - y.x) / s }; }
  else if (m00 > m11 && m00 > m22) { const s = Math.sqrt(1 + m00 - m11 - m22) * 2; q = { w: (y.z - z.y) / s, x: s / 4, y: (y.x + x.y) / s, z: (z.x + x.z) / s }; }
  else if (m11 > m22) { const s = Math.sqrt(1 + m11 - m00 - m22) * 2; q = { w: (z.x - x.z) / s, x: (y.x + x.y) / s, y: s / 4, z: (z.y + y.z) / s }; }
  else { const s = Math.sqrt(1 + m22 - m00 - m11) * 2; q = { w: (x.y - y.x) / s, x: (z.x + x.z) / s, y: (z.y + y.z) / s, z: s / 4 }; }
  const n = Math.hypot(q.w, q.x, q.y, q.z);
  return { w: q.w / n, x: q.x / n, y: q.y / n, z: q.z / n };
}
