/**
 * The cloth's contact field of a sampled-volume body: a smooth (C2) true signed distance to the body's own collision
 * surface, derived once at load from the body's immutable geometry slot (lib/core/sampled-body.ts). Cloth only: the
 * fluid keeps its grid (SampledBodyGeometry.fluidGrid) and nothing here changes it.
 *
 * Why: the fluid's grid is coarser than the asset's narrow band (the duck's 3.07 mm cell against a 2.8 mm band), so
 * its values sit clamped near +band and |grad d| in the cloth's contact band is 0.5-0.9; and trilinear is C0, so the
 * contact force jumps at every cell face, which stalls the Newton line search (alpha 0) on a kink a fraction of a
 * percent of a step away. Here the cloth reads |grad d| = 1 to the field's accuracy and a gradient that is continuous
 * (and a continuous Hessian) everywhere it touches.
 *
 * What it is (derived, not a second model):
 * - The zero set is the body's collision `distance` (the authored surface united with its inward shell, uncut) as the
 *   fluid's grid samples it: SampledBodyGeometry.distance, the same function, at the asset's own lattice.
 * - The fine cell is the asset's cell times the body's scale (times `cellFactor`): the lattice the asset's nodes
 *   already sit on, so nothing finer than the authored surface is invented. The factor is 1 (the asset's own
 *   resolution) unless the body is over the load budget (clothContactFieldCellFactor) and has no baked field.
 * - Baked fields (contact-field-bake.ts, declared in contact-field-bakes.json): a body too large to build at load
 *   ships this build's output as a derived file beside its voxel bake (the galleon, at the asset's own 10 mm cell),
 *   written by tools/cloth/bake-contact-field.mts and checked at load against the hash of everything the build reads
 *   (ensureClothContactFieldBakes; a cloth document waits to attach until it has loaded). A declared field that has
 *   not loaded, or a stale or unknown bake, fails explicitly: it is never built at load instead.
 * - The collision distance and its gradient come from one lookup (SampledBodyGeometry.distanceGradient, `distance`
 *   bit for bit), so the projections take its exact piecewise-trilinear gradient.
 * - Node values are Euclidean distances to that zero set, signed by the collision distance's own sign: nodes of the
 *   cells the zero set crosses take the foot of their closest point on it (Newton projection onto the zero set, then
 *   a tangential foot iteration), and closest points then propagate outward (a bucketed Dijkstra over the 26
 *   neighbours, each node keeping the nearest of its neighbours' closest points) to the computed band. So the band is
 *   extended by distances, never clamped: the asset's own band (two cells) is shorter than the cloth needs.
 * - Interpolation is the uniform cubic B-spline over the node lattice, its coefficients the cubic quasi-interpolant of
 *   the node values (c = Q_x Q_y Q_z f, Q = (-1, 8, -1) / 6: exact for cubics, O(h^4)): C2 across every cell face, so
 *   force and Hessian are continuous, with no global solve.
 * - Storage is sparse: 8^3-node bricks only where some node lies within `store` of the zero set, behind a dense brick
 *   index over the padded asset box (the asset's own brick lattice): memory scales with surface area. An absent brick
 *   reads the field's outside bound (+cover, "farther than cover") or its inside bound (-cover), gradient zero: the
 *   cloth only acts at d < r <= rMax < cover, so outside that bound never feeds contact.
 *
 * Coverage: the field is a true distance for |d| <= cover = rMax + 2 cells (`rMax_m`, the largest cloth contact radius
 * it serves; a document asking for more fails explicitly, packClothContactFields). Stored nodes reach store = cover +
 * 2 sqrt(3) cells (a cubic stencil's farthest node from its point) and computed nodes a further sqrt(3) cells (the
 * quasi-interpolant's own neighbours).
 *
 * Edits: a sampled body is edited only by body-local box cuts (SolidBoxCut, the body description's `cuts`), and the
 * cloth applies them analytically after this lookup (external-wgsl.ts extFrameShape: d = max(d, -d_box), the fluid's
 * applySolidBoxCuts). So a cut never re-derives any of this field: the region to re-derive is empty, the untouched field
 * is the whole field, bit for bit, and save, load and undo restore the cut list and with it the contact.
 */
import { SampledBodyGeometry, sampledBodySlots } from '../core/sampled-body';
import type { Vec3 } from '../core/model';
import bakeDeclarations from './contact-field-bakes.json';

/** The build's version: bump it with any change to buildClothContactField's output, so every bake goes stale. */
export const CLOTH_CONTACT_FIELD_BUILD_VERSION = 1;

/** The largest cloth contact radius the fields serve (the net's 2 mm; the sails take 1 mm). */
export const CLOTH_CONTACT_FIELD_RMAX_M = 0.002;
/** vec4 records of a slot's header in the packed fields. */
export const CLOTH_CONTACT_FIELD_HEADER_RECORDS = 3;
/** Brick index entries of absent bricks: farther than cover outside the body, or inside it. */
export const CLOTH_CONTACT_FIELD_OUTSIDE = -1;
export const CLOTH_CONTACT_FIELD_INSIDE = -2;
const B = 8, BN = 512, SQRT3 = Math.sqrt(3);

export interface ClothContactFieldOptions {
  /** The largest contact radius served (CLOTH_CONTACT_FIELD_RMAX_M). */
  readonly rMax_m?: number;
  /** The fine cell in asset cells (a positive integer: the asset's lattice or a coarser one on it); by default
   * clothContactFieldCellFactor's load budget. */
  readonly cellFactor?: number;
}
export interface ClothContactFieldBuild {
  readonly ms: number; readonly crossingCells: number; readonly seeds: number; readonly reachedNodes: number;
  readonly allocatedBricks: number; readonly storedBricks: number; readonly distanceCalls: number;
}
export interface ClothContactField {
  readonly asset: string;
  readonly cell_m: number;
  readonly rMax_m: number;
  /** |d| within which values are true distances. */
  readonly cover_m: number;
  /** |d| within which a node's brick is stored. */
  readonly store_m: number;
  /** Body-frame position of node (0, 0, 0). */
  readonly origin_m: readonly [number, number, number];
  /** Bricks per axis (8 cells each). */
  readonly bricks: readonly [number, number, number];
  /** Per brick: its ordinal in `coefficients` (512 each, x fastest), or OUTSIDE / INSIDE. */
  readonly index: Int32Array;
  readonly coefficients: Float32Array;
  readonly build: ClothContactFieldBuild;
}

type V3 = [number, number, number];

/**
 * The load budget: asset bricks (the authored surface's area, in 8-cell bricks) per field, at the field's cell. The
 * build's work is proportional to the surface's nodes (asset bricks / cellFactor^2): a body over the budget without a
 * bake takes the smallest cell factor that brings it under, so no field costs much more than about 0.8 s to build at
 * load. The duck (282) and the pole (232) build at the asset's own cell; the galleon (9058) is baked at its own 10 mm
 * cell (3.5 s to build; contact-field-bakes.json).
 */
export const CLOTH_CONTACT_FIELD_ASSET_BRICKS = 2560;
/** A body's baked field (contact-field-bake.ts): the voxel asset at one scale and shell, its options and its file. */
export interface ClothContactFieldBakeDeclaration {
  readonly asset: string; readonly scale: number; readonly shell_m: number;
  readonly rMax_m: number; readonly cellFactor: number;
  /** The bake's URL (beside the asset's voxel bake) and the SHA-256 of its uncompressed bytes. */
  readonly url: string; readonly sha256: string;
}
export const CLOTH_CONTACT_FIELD_BAKES: readonly ClothContactFieldBakeDeclaration[] = bakeDeclarations;
/** The geometry's declared bake, if any (by asset, scale and shell: the spec the field is derived from). */
export function clothContactFieldBake(geometry: SampledBodyGeometry): ClothContactFieldBakeDeclaration | undefined {
  const s = geometry.spec;
  return CLOTH_CONTACT_FIELD_BAKES.find(b => b.asset === s.asset && b.scale === s.scale && b.shell_m === s.shell_m);
}

/** The default cell factor of a geometry's field: its bake's, else the smallest that keeps it within
 * CLOTH_CONTACT_FIELD_ASSET_BRICKS. */
export function clothContactFieldCellFactor(geometry: SampledBodyGeometry): number {
  const bake = clothContactFieldBake(geometry);
  if (bake) return bake.cellFactor;
  let bricks = 0;
  for (const b of geometry.assetBricks.index) if (b >= 0) bricks++;
  return Math.max(1, Math.ceil(Math.sqrt(bricks / CLOTH_CONTACT_FIELD_ASSET_BRICKS)));
}

/** Build the field of one geometry (load time, CPU). Prefer `clothContactField`, which caches it. */
export function buildClothContactField(geometry: SampledBodyGeometry, options: ClothContactFieldOptions = {}): ClothContactField {
  if (!(geometry instanceof SampledBodyGeometry)) throw new Error(`Cloth contact field: unsupported body kind ${describe(geometry)}; only sampled-volume geometry derives one`);
  const t0 = performance.now();
  const rMax = options.rMax_m ?? CLOTH_CONTACT_FIELD_RMAX_M, factor = options.cellFactor ?? clothContactFieldCellFactor(geometry);
  if (!(rMax > 0 && Number.isFinite(rMax))) throw new Error(`Cloth contact field ${geometry.spec.asset}: rMax_m must be positive and finite`);
  if (!(Number.isInteger(factor) && factor >= 1)) throw new Error(`Cloth contact field ${geometry.spec.asset}: cellFactor must be a positive integer`);
  const a = geometry.assetBricks, s = geometry.spec.scale, h = a.cell * s * factor;
  const cover = rMax + 2 * h, store = cover + 2 * SQRT3 * h, compute = store + SQRT3 * h;
  const pad = Math.ceil(compute / (B * h)) + 1, o = geometry.offset_m;
  const assetLo: V3 = [a.origin[0] * s - o.x, a.origin[1] * s - o.y, a.origin[2] * s - o.z];
  const nb = [0, 1, 2].map(i => Math.ceil(a.dims[i]! * B * a.cell * s / (B * h) - 1e-9) + 2 * pad) as V3;
  const origin = assetLo.map(v => v - pad * B * h) as V3;
  const NX = B * nb[0], NY = B * nb[1], NZ = B * nb[2], nBricks = nb[0] * nb[1] * nb[2];
  let distanceCalls = 0;
  // The collision distance and its gradient (SampledBodyGeometry.distanceGradient: `distance` bit for bit, the gradient
  // of its trilinear piece) in one lookup; G holds the gradient of the latest evaluation.
  const G = new Float64Array(3);
  const phiAtPoint = (x: number, y: number, z: number) => { distanceCalls++; return geometry.distanceGradient(x, y, z, G); };
  // Sparse node storage by brick: phi (the collision distance at the node; NaN until asked), the propagated distance
  // and closest point's seed, per allocated brick.
  const slotOf = new Int32Array(nBricks).fill(-1);
  // Flat over allocated bricks (slot k's nodes at BN k), grown by doubling.
  let allocated = 0, capacity = 0;
  let phis = new Float64Array(0), dists = new Float32Array(0), seedsOf = new Int32Array(0), done = new Uint8Array(0);
  const brickOf = (I: number, J: number, K: number) => (I >> 3) + nb[0] * ((J >> 3) + nb[1] * (K >> 3));
  const local = (I: number, J: number, K: number) => (I & 7) + B * ((J & 7) + B * (K & 7));
  const alloc = (b: number) => {
    let k = slotOf[b]!;
    if (k < 0) {
      if (allocated === capacity) {
        capacity = Math.max(64, 2 * capacity);
        const p2 = new Float64Array(BN * capacity).fill(NaN), d2 = new Float32Array(BN * capacity).fill(Infinity), s2 = new Int32Array(BN * capacity).fill(-1), n2 = new Uint8Array(BN * capacity);
        p2.set(phis); d2.set(dists); s2.set(seedsOf); n2.set(done);
        phis = p2; dists = d2; seedsOf = s2; done = n2;
      }
      k = slotOf[b] = allocated++;
    }
    return k;
  };
  const phi = (I: number, J: number, K: number) => {
    const l = BN * alloc(brickOf(I, J, K)) + local(I, J, K);
    let v = phis[l]!;
    if (Number.isNaN(v)) v = phis[l] = phiAtPoint(origin[0] + I * h, origin[1] + J * h, origin[2] + K * h);
    return v;
  };

  // Candidate bricks for the zero set: min(visible, shell) is zero only where one of them is. The visible surface lies
  // in the asset's bricks (outside them it reads +band); the shell's zero set near envelope cells with |shell| < 2 g.
  const candidate = new Uint8Array(nBricks);
  const markBox = (lo: V3, hi: V3) => {
    const b0 = lo.map((v, i) => Math.max(0, Math.floor((v - origin[i]!) / (B * h)))), b1 = hi.map((v, i) => Math.min(nb[i]! - 1, Math.floor((v - origin[i]!) / (B * h))));
    for (let z = b0[2]!; z <= b1[2]!; z++) for (let y = b0[1]!; y <= b1[1]!; y++) for (let x = b0[0]!; x <= b1[0]!; x++) candidate[x + nb[0] * (y + nb[1] * z)] = 1;
  };
  const E = B * a.cell * s, eps = 1e-9 * h;
  for (let bz = 0; bz < a.dims[2]; bz++) for (let by = 0; by < a.dims[1]; by++) for (let bx = 0; bx < a.dims[0]; bx++) {
    if (a.index[bx + a.dims[0] * (by + a.dims[1] * bz)]! < 0) continue;
    const lo: V3 = [assetLo[0] + bx * E, assetLo[1] + by * E, assetLo[2] + bz * E];
    markBox(lo.map(v => v - eps) as V3, lo.map(v => v + E + eps) as V3);
  }
  {
    // (At a cell centre the envelope's trilinear reads that cell's value: envelopeDistance there.)
    const g = geometry.cell_m, n = geometry.cells, go = geometry.gridOrigin_m, shell = geometry.spec.shell_m, env = geometry.envelopeCells;
    for (let k = 0, c = 0; k < n[2]; k++) for (let j = 0; j < n[1]; j++) for (let i = 0; i < n[0]; i++, c++) {
      const e = env[c]!;
      if (Math.abs(Math.max(e, -e - shell)) >= 2 * g) continue;
      const x = go[0] + (i + 0.5) * g - o.x, y = go[1] + (j + 0.5) * g - o.y, z = go[2] + (k + 0.5) * g - o.z;
      markBox([x - 1.5 * g, y - 1.5 * g, z - 1.5 * g], [x + 1.5 * g, y + 1.5 * g, z + 1.5 * g]);
    }
  }

  // The zero set's cells (corners of both signs; phi <= 0 inside), the projection of each one's centre onto it, and
  // per corner node the nearest such projection.
  const hasCrossing = new Uint8Array(nBricks);
  const seedCp: number[] = [];
  /** Newton projection of a point onto phi = 0 (phi is the collision distance itself). */
  const project = (x: number, y: number, z: number): V3 | undefined => {
    let cx = x, cy = y, cz = z;
    for (let it = 0; it < 12; it++) {
      const f = phiAtPoint(cx, cy, cz);
      if (Math.abs(f) < 1e-9 * h) return [cx, cy, cz];
      const l2 = G[0]! * G[0]! + G[1]! * G[1]! + G[2]! * G[2]!;
      if (!(l2 > 1e-12)) return undefined;
      cx -= f * G[0]! / l2; cy -= f * G[1]! / l2; cz -= f * G[2]! / l2;
    }
    return Math.abs(phiAtPoint(cx, cy, cz)) < 1e-6 * h ? [cx, cy, cz] : undefined;
  };
  /** From a point c on the zero set, the foot of node x: alternately project x onto c's tangent plane and back. */
  const foot = (x: V3, c: V3): V3 => {
    let best = c, bd = (x[0] - c[0]) ** 2 + (x[1] - c[1]) ** 2 + (x[2] - c[2]) ** 2;
    for (let it = 0; it < 3; it++) {
      phiAtPoint(best[0], best[1], best[2]); // (best is on the zero set: its gradient)
      const l = Math.sqrt(G[0]! * G[0]! + G[1]! * G[1]! + G[2]! * G[2]!);
      if (!(l > 1e-6)) break;
      const nx = G[0]! / l, ny = G[1]! / l, nz = G[2]! / l, w = (x[0] - best[0]) * nx + (x[1] - best[1]) * ny + (x[2] - best[2]) * nz;
      const next = project(x[0] - w * nx, x[1] - w * ny, x[2] - w * nz);
      if (!next) break;
      const nd = (x[0] - next[0]) ** 2 + (x[1] - next[1]) ** 2 + (x[2] - next[2]) ** 2;
      if (!(nd < bd * (1 - 1e-12))) break;
      best = next; bd = nd;
    }
    return best;
  };
  const candidateCp = new Map<number, V3>(); // global node -> nearest cell-centre projection so far
  const nodeId = (I: number, J: number, K: number) => I + NX * (J + NY * K);
  let crossingCells = 0;
  const P9 = new Float64Array(729); // the brick's nodes and its +1 apron
  for (let b = 0; b < nBricks; b++) {
    if (!candidate[b]) continue;
    const bx = b % nb[0], by = Math.floor(b / nb[0]) % nb[1], bz = Math.floor(b / (nb[0] * nb[1]));
    let neg9 = 0;
    for (let kz = 0; kz < 9; kz++) for (let jy = 0; jy < 9; jy++) for (let ix = 0; ix < 9; ix++) {
      const I = B * bx + ix, J = B * by + jy, K = B * bz + kz;
      const v = I < NX && J < NY && K < NZ ? phi(I, J, K) : NaN;
      P9[ix + 9 * (jy + 9 * kz)] = v;
      if (v <= 0) neg9++;
    }
    if (neg9 === 0) continue; // no node inside: no cell of this brick crosses
    for (let kz = 0; kz < B; kz++) for (let jy = 0; jy < B; jy++) for (let ix = 0; ix < B; ix++) {
      const I = B * bx + ix, J = B * by + jy, K = B * bz + kz;
      if (I + 1 >= NX || J + 1 >= NY || K + 1 >= NZ) continue;
      const i9 = ix + 9 * (jy + 9 * kz);
      const neg = +(P9[i9]! <= 0) + +(P9[i9 + 1]! <= 0) + +(P9[i9 + 9]! <= 0) + +(P9[i9 + 10]! <= 0) + +(P9[i9 + 81]! <= 0) + +(P9[i9 + 82]! <= 0) + +(P9[i9 + 90]! <= 0) + +(P9[i9 + 91]! <= 0);
      if (neg === 0 || neg === 8) continue;
      crossingCells++; hasCrossing[b] = 1;
      const c0 = project(origin[0] + (I + 0.5) * h, origin[1] + (J + 0.5) * h, origin[2] + (K + 0.5) * h);
      for (let c = 0; c < 8; c++) {
        const II = I + (c & 1), JJ = J + ((c >> 1) & 1), KK = K + (c >> 2), id = nodeId(II, JJ, KK);
        // A corner on a neighbour brick's side: its brick has a crossing too (the sign of its own nodes changes there).
        hasCrossing[brickOf(II, JJ, KK)] = 1;
        const prev = candidateCp.get(id);
        if (!c0) { if (!prev) candidateCp.set(id, [NaN, NaN, NaN]); continue; }
        const x = [origin[0] + II * h, origin[1] + JJ * h, origin[2] + KK * h];
        if (!prev || Number.isNaN(prev[0]) || (x[0]! - c0[0]) ** 2 + (x[1]! - c0[1]) ** 2 + (x[2]! - c0[2]) ** 2 < (x[0]! - prev[0]) ** 2 + (x[1]! - prev[1]) ** 2 + (x[2]! - prev[2]) ** 2) candidateCp.set(id, c0);
      }
    }
  }
  if (!crossingCells) throw new Error(`Cloth contact field ${geometry.spec.asset}: the collision distance has no zero set`);

  // Seeds: each zero-set cell corner's own foot (its projection or the nearest centre projection, refined).
  const w = h / 16, nBuckets = Math.ceil(compute / w) + 2;
  const buckets: number[][] = Array.from({ length: nBuckets }, () => []);
  for (const [id, c0] of candidateCp) {
    const I = id % NX, J = Math.floor(id / NX) % NY, K = Math.floor(id / (NX * NY));
    const x: V3 = [origin[0] + I * h, origin[1] + J * h, origin[2] + K * h];
    const own = project(x[0], x[1], x[2]);
    let start: V3 | undefined = Number.isNaN(c0[0]) ? undefined : c0;
    if (own && (!start || (x[0] - own[0]) ** 2 + (x[1] - own[1]) ** 2 + (x[2] - own[2]) ** 2 < (x[0] - start[0]) ** 2 + (x[1] - start[1]) ** 2 + (x[2] - start[2]) ** 2)) start = own;
    if (!start) continue;
    const cp = foot(x, start), d = Math.sqrt((x[0] - cp[0]) ** 2 + (x[1] - cp[1]) ** 2 + (x[2] - cp[2]) ** 2);
    const k = alloc(brickOf(I, J, K)), l = local(I, J, K);
    if (Math.fround(d) < dists[BN * k + l]!) {
      const sd = seedCp.length / 3; seedCp.push(cp[0], cp[1], cp[2]);
      dists[BN * k + l] = d; seedsOf[BN * k + l] = sd;
      buckets[Math.min(nBuckets - 1, Math.floor(d / w))]!.push(id);
    }
  }
  const seeds = seedCp.length / 3;
  if (!seeds) throw new Error(`Cloth contact field ${geometry.spec.asset}: no closest point on the zero set`);

  // Closest-point propagation to the computed band (Dijkstra by buckets of h/16; a node keeps its nearest neighbour's
  // closest point).
  let reached = 0;
  {
    const compute2 = compute * compute, nb0 = nb[0], nb01 = nb[0] * nb[1];
    for (let q = 0; q < nBuckets; q++) {
      const list = buckets[q]!;
      for (let e = 0; e < list.length; e++) {
        const id = list[e]!, I = id % NX, JK = (id - I) / NX, J = JK % NY, K = (JK - J) / NY;
        const n = BN * slotOf[(I >> 3) + nb0 * (J >> 3) + nb01 * (K >> 3)]! + (I & 7) + B * (J & 7) + BN / B * (K & 7);
        if (done[n]) continue; // superseded: processed since with a nearer closest point
        done[n] = 1; reached++;
        const sd = seedsOf[n]!, cx = seedCp[3 * sd]!, cy = seedCp[3 * sd + 1]!, cz = seedCp[3 * sd + 2]!;
        const z0 = K > 0 ? -1 : 0, z1 = K + 1 < NZ ? 1 : 0, y0 = J > 0 ? -1 : 0, y1 = J + 1 < NY ? 1 : 0, x0 = I > 0 ? -1 : 0, x1 = I + 1 < NX ? 1 : 0;
        for (let nz = z0; nz <= z1; nz++) {
          const KK = K + nz, dz = origin[2] + KK * h - cz, dz2 = dz * dz;
          for (let ny = y0; ny <= y1; ny++) {
            const JJ = J + ny, dy = origin[1] + JJ * h - cy, dyz2 = dy * dy + dz2;
            if (dyz2 > compute2) continue;
            for (let nx = x0; nx <= x1; nx++) {
              if (!(nx | ny | nz)) continue;
              const II = I + nx, dx = origin[0] + II * h - cx, d2 = dx * dx + dyz2;
              if (d2 > compute2) continue;
              const d = Math.sqrt(d2);
              const bb = (II >> 3) + nb0 * (JJ >> 3) + nb01 * (KK >> 3);
              const nn = BN * (slotOf[bb]! >= 0 ? slotOf[bb]! : alloc(bb)) + (II & 7) + B * (JJ & 7) + BN / B * (KK & 7);
              // (Compared as stored: an f64 distance against its own f32 rounding would re-update forever.)
              if (!(Math.fround(d) < dists[nn]!)) continue;
              dists[nn] = d; seedsOf[nn] = sd; done[nn] = 0;
              buckets[Math.max(q, Math.min(nBuckets - 1, Math.floor(d / w)))]!.push(II + NX * (JJ + NY * KK));
            }
          }
        }
      }
      buckets[q] = [];
    }
  }

  // Signs: a brick no zero-set cell crosses has one sign throughout (phi at any of its nodes); a crossed brick takes
  // each node's own phi.
  const brickSign = new Int8Array(nBricks);
  const signOfBrick = (b: number) => {
    if (!brickSign[b]) {
      const bx = b % nb[0], by = Math.floor(b / nb[0]) % nb[1], bz = Math.floor(b / (nb[0] * nb[1]));
      const k = slotOf[b]!, l = local(4, 4, 4), v = k >= 0 && !Number.isNaN(phis[BN * k + l]!) ? phis[BN * k + l]! : phiAtPoint(origin[0] + (B * bx + 4) * h, origin[1] + (B * by + 4) * h, origin[2] + (B * bz + 4) * h);
      brickSign[b] = v <= 0 ? -1 : 1;
    }
    return brickSign[b]!;
  };
  const value = (I: number, J: number, K: number): number => {
    if (I < 0 || J < 0 || K < 0 || I >= NX || J >= NY || K >= NZ) return compute;
    const b = brickOf(I, J, K), k = slotOf[b]!, l = local(I, J, K);
    const sign = hasCrossing[b] ? (phi(I, J, K) <= 0 ? -1 : 1) : signOfBrick(b);
    if (k < 0 || seedsOf[BN * k + l]! < 0) return sign * compute;
    const sd = seedsOf[BN * k + l]!;
    const dx = origin[0] + I * h - seedCp[3 * sd]!, dy = origin[1] + J * h - seedCp[3 * sd + 1]!, dz = origin[2] + K * h - seedCp[3 * sd + 2]!;
    return sign * Math.min(compute, Math.sqrt(dx * dx + dy * dy + dz * dz));
  };

  // Stored bricks and their coefficients (the quasi-interpolant of the node values).
  const index = new Int32Array(nBricks);
  const stored: number[] = [];
  for (let b = 0; b < nBricks; b++) {
    const k = slotOf[b]!;
    let keep = false;
    if (k >= 0) { for (let l = BN * k; l < BN * k + BN; l++) if (dists[l]! <= store) { keep = true; break; } }
    if (keep) { index[b] = stored.length; stored.push(b); }
    else index[b] = signOfBrick(b) < 0 ? CLOTH_CONTACT_FIELD_INSIDE : CLOTH_CONTACT_FIELD_OUTSIDE;
  }
  const coefficients = new Float32Array(BN * stored.length), Q = [-1 / 6, 8 / 6, -1 / 6];
  stored.forEach((b, ord) => {
    const bx = b % nb[0], by = Math.floor(b / nb[0]) % nb[1], bz = Math.floor(b / (nb[0] * nb[1]));
    // The brick's nodes with a one-node apron (10^3), then Q applied along x, y and z.
    const A = 10, vals = new Float64Array(A * A * A);
    for (let z = 0; z < A; z++) for (let y = 0; y < A; y++) for (let x = 0; x < A; x++) vals[x + A * (y + A * z)] = value(B * bx + x - 1, B * by + y - 1, B * bz + z - 1);
    const qx = new Float64Array(A * A * A), qy = new Float64Array(A * A * A);
    for (let z = 0; z < A; z++) for (let y = 0; y < A; y++) for (let x = 1; x < A - 1; x++) { const i = x + A * (y + A * z); qx[i] = Q[0]! * vals[i - 1]! + Q[1]! * vals[i]! + Q[2]! * vals[i + 1]!; }
    for (let z = 0; z < A; z++) for (let y = 1; y < A - 1; y++) for (let x = 1; x < A - 1; x++) { const i = x + A * (y + A * z); qy[i] = Q[0]! * qx[i - A]! + Q[1]! * qx[i]! + Q[2]! * qx[i + A]!; }
    for (let z = 1; z < A - 1; z++) for (let y = 1; y < A - 1; y++) for (let x = 1; x < A - 1; x++) {
      const i = x + A * (y + A * z);
      coefficients[BN * ord + (x - 1) + B * ((y - 1) + B * (z - 1))] = Q[0]! * qy[i - A * A]! + Q[1]! * qy[i]! + Q[2]! * qy[i + A * A]!;
    }
  });
  return {
    asset: geometry.spec.asset, cell_m: h, rMax_m: rMax, cover_m: cover, store_m: store, origin_m: origin, bricks: nb, index, coefficients,
    build: { ms: performance.now() - t0, crossingCells, seeds, reachedNodes: reached, allocatedBricks: allocated, storedBricks: stored.length, distanceCalls },
  };
}

function describe(x: unknown): string {
  const o = x as { spec?: { asset?: unknown }; constructor?: { name?: string } } | null;
  return o?.spec?.asset !== undefined ? `'${String(o.spec.asset)}'` : `${o?.constructor?.name ?? typeof x}`;
}

const cache = new WeakMap<SampledBodyGeometry, Map<string, ClothContactField>>();
const cacheKey = (geometry: SampledBodyGeometry, options: ClothContactFieldOptions) =>
  JSON.stringify([options.rMax_m ?? CLOTH_CONTACT_FIELD_RMAX_M, options.cellFactor ?? clothContactFieldCellFactor(geometry)]);
/** Whether `options` name the geometry's declared bake (its rMax and cell factor). */
function bakedOptions(geometry: SampledBodyGeometry, options: ClothContactFieldOptions): ClothContactFieldBakeDeclaration | undefined {
  const bake = clothContactFieldBake(geometry);
  return bake && cacheKey(geometry, options) === JSON.stringify([bake.rMax_m, bake.cellFactor]) ? bake : undefined;
}
/**
 * The geometry's field (built once per geometry and options; geometry is immutable once registered). A field the
 * geometry's bake declares comes only from that bake (ensureClothContactFieldBakes): asked for before it has loaded,
 * it fails rather than build for seconds at load.
 */
export function clothContactField(geometry: SampledBodyGeometry, options: ClothContactFieldOptions = {}): ClothContactField {
  if (!(geometry instanceof SampledBodyGeometry)) throw new Error(`Cloth contact field: unsupported body kind ${describe(geometry)}; only sampled-volume geometry derives one`);
  const key = cacheKey(geometry, options);
  let byKey = cache.get(geometry);
  if (!byKey) cache.set(geometry, byKey = new Map());
  let field = byKey.get(key);
  if (!field) {
    const bake = bakedOptions(geometry, options);
    if (bake) throw new Error(`Cloth contact field ${geometry.spec.asset}: its baked field (${bake.url}) has not loaded (ensureClothContactFieldBakes)`);
    byKey.set(key, field = buildClothContactField(geometry, options));
  }
  return field;
}
/** Whether the geometry's field for `options` is ready without a build (cached, or its bake loaded). */
export function clothContactFieldLoaded(geometry: SampledBodyGeometry, options: ClothContactFieldOptions = {}): boolean {
  return !!cache.get(geometry)?.get(cacheKey(geometry, options));
}
/** Install a verified baked field as the geometry's field for its declared options (contact-field-bake.ts only). */
export function installClothContactFieldBake(geometry: SampledBodyGeometry, field: ClothContactField): void {
  const bake = clothContactFieldBake(geometry);
  if (!bake) throw new Error(`Cloth contact field ${geometry.spec.asset}: no bake is declared for this body`);
  const options = { rMax_m: bake.rMax_m, cellFactor: bake.cellFactor };
  let byKey = cache.get(geometry);
  if (!byKey) cache.set(geometry, byKey = new Map());
  byKey.set(cacheKey(geometry, options), field);
}

/**
 * The packed fields of the given geometry slots, for the cloth's state buffer (after its cut records: extFieldBase).
 * Per slot of [0, count) a three-record header: (origin of node 0, body frame; cell), (bricks per axis; index record), (data record, cover, 0, 1 when packed), the records relative to
 * the region's start; then each packed slot's brick index (four entries a record: ordinal, or -1 outside, -2 inside)
 * and its bricks' coefficients (128 records a brick). A slot not asked for gets an empty header. A document whose
 * contact radius exceeds a field's rMax, or a slot with no registered geometry, fails here.
 */
export function packClothContactFields(slots: readonly number[], radius_m: number, options: ClothContactFieldOptions = {}): { data: Float32Array<ArrayBuffer>; fields: ReadonlyMap<number, ClothContactField> } {
  const all = sampledBodySlots(), count = slots.length ? Math.max(...slots) + 1 : 0;
  const fields = new Map<number, ClothContactField>();
  for (const slot of slots) {
    if (!(Number.isInteger(slot) && slot >= 0)) throw new Error(`Cloth contact field: slot ${slot} is not a geometry slot`);
    const geometry = all[slot];
    if (!geometry) throw new Error(`Cloth contact field: slot ${slot} has no registered geometry`);
    const field = clothContactField(geometry, options);
    if (!(radius_m <= field.rMax_m)) throw new Error(`Cloth contact radius ${radius_m} m exceeds the contact field of ${field.asset} (slot ${slot}), which covers ${field.rMax_m} m: raise CLOTH_CONTACT_FIELD_RMAX_M`);
    fields.set(slot, field);
  }
  let records = CLOTH_CONTACT_FIELD_HEADER_RECORDS * count;
  const at = new Map<number, { index: number; data: number }>();
  for (const [slot, f] of [...fields].sort((x, y) => x[0] - y[0])) {
    const index = records; records += Math.ceil(f.index.length / 4);
    const data = records; records += f.coefficients.length / 4;
    at.set(slot, { index, data });
  }
  if (records >= 2 ** 24) throw new Error(`Cloth contact fields need ${records} records, past the f32 offsets' 2^24`);
  const out = new Float32Array(4 * Math.max(records, 1));
  for (const [slot, f] of fields) {
    const p = at.get(slot)!, hdr = 4 * CLOTH_CONTACT_FIELD_HEADER_RECORDS * slot;
    out.set([...f.origin_m, f.cell_m, ...f.bricks, p.index, p.data, f.cover_m, 0, 1], hdr);
    out.set(f.index, 4 * p.index);
    out.set(f.coefficients, 4 * p.data);
  }
  return { data: out, fields };
}

export interface ClothContactFieldSample {
  /** Signed distance (the bound when `bound`). */
  readonly d: number;
  readonly gradient: readonly [number, number, number];
  /** Symmetric Hessian (xx, yy, zz, xy, yz, zx). */
  readonly hessian: readonly [number, number, number, number, number, number];
  /** Whether the point lies past the stored band (d is the outside or inside bound, gradient zero). */
  readonly bound: boolean;
}
const bspline = (t: number): V3 & [number] => { const u = 1 - t, t2 = t * t, t3 = t2 * t; return [u * u * u / 6, (3 * t3 - 6 * t2 + 4) / 6, (-3 * t3 + 3 * t2 + 3 * t + 1) / 6, t3 / 6] as V3 & [number]; };
const bspline1 = (t: number) => { const u = 1 - t; return [-u * u / 2, (3 * t * t - 4 * t) / 2, (-3 * t * t + 2 * t + 1) / 2, t * t / 2]; };
const bspline2 = (t: number) => [1 - t, 3 * t - 2, 1 - 3 * t, t];
/**
 * The field at a body-frame point, in Float64 from the f32 coefficients: the CPU twin of extField (contact-field-wgsl.ts)
 * and the test oracle (value, gradient and Hessian of the same spline).
 */
export function sampleClothContactField(field: ClothContactField, p: Vec3): ClothContactFieldSample {
  const h = field.cell_m, nb = field.bricks, o = field.origin_m;
  const q = [(p.x - o[0]) / h, (p.y - o[1]) / h, (p.z - o[2]) / h], c = q.map(Math.floor), t = q.map((v, i) => v - c[i]!);
  const i0 = c.map(v => v - 1);
  const bound = (inside: boolean): ClothContactFieldSample => ({ d: inside ? -field.cover_m : field.cover_m, gradient: [0, 0, 0], hessian: [0, 0, 0, 0, 0, 0], bound: true });
  if (i0.some((v, i) => v < 0 || v + 3 >= B * nb[i]!)) return bound(false);
  const b0 = i0.map(v => v >> 3);
  const bases = new Array<number>(8).fill(-1);
  let absent = false, inside = false;
  for (let m = 0; m < 8; m++) {
    const off = [m & 1, (m >> 1) & 1, m >> 2];
    if (off.some((v, i) => v > ((i0[i]! + 3) >> 3) - b0[i]!)) continue;
    const e = field.index[(b0[0]! + off[0]!) + nb[0] * ((b0[1]! + off[1]!) + nb[1] * (b0[2]! + off[2]!))]!;
    if (e < 0) { absent = true; inside ||= e === CLOTH_CONTACT_FIELD_INSIDE; } else bases[m] = BN * e;
  }
  if (absent) return bound(inside);
  const W = t.map(bspline), D1 = t.map(bspline1), D2 = t.map(bspline2);
  let d = 0, gx = 0, gy = 0, gz = 0, hxx = 0, hyy = 0, hzz = 0, hxy = 0, hyz = 0, hzx = 0;
  for (let kz = 0; kz < 4; kz++) {
    const gzI = i0[2]! + kz, oz = (gzI >> 3) - b0[2]!, lz = gzI & 7;
    for (let jy = 0; jy < 4; jy++) {
      const gyI = i0[1]! + jy, oy = (gyI >> 3) - b0[1]!, ly = gyI & 7;
      let r = 0, rx = 0, rxx = 0;
      for (let ix = 0; ix < 4; ix++) {
        const gxI = i0[0]! + ix, ox = (gxI >> 3) - b0[0]!, lx = gxI & 7;
        const v = field.coefficients[bases[ox + 2 * oy + 4 * oz]! + lx + B * (ly + B * lz)]!;
        r += W[0]![ix]! * v; rx += D1[0]![ix]! * v; rxx += D2[0]![ix]! * v;
      }
      const wy = W[1]![jy]!, dy = D1[1]![jy]!, ddy = D2[1]![jy]!, wz = W[2]![kz]!, dz = D1[2]![kz]!, ddz = D2[2]![kz]!;
      d += wz * wy * r; gx += wz * wy * rx; gy += wz * dy * r; gz += dz * wy * r;
      hxx += wz * wy * rxx; hyy += wz * ddy * r; hzz += ddz * wy * r; hxy += wz * dy * rx; hyz += dz * dy * r; hzx += dz * wy * rx;
    }
  }
  return { d, gradient: [gx / h, gy / h, gz / h], hessian: [hxx / (h * h), hyy / (h * h), hzz / (h * h), hxy / (h * h), hyz / (h * h), hzx / (h * h)], bound: false };
}
