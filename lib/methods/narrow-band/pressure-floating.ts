/**
 * The Float64 mirror of pressure-floating.wgsl.ts (a detail engine's floating components) on level-0 rows keyed by
 * packed cell (pressure-model.ts FineRows): the rows' connected components by their couplings, a component's anchor
 * (a row whose A 1 is above FLOAT_EXCESS of its diagonal), and on each component without one its data made compatible
 * (its mean RHS taken from each row) and its gauge pinned at its root (its least row) to the parent's pressure g: the
 * root's diagonal doubles and its RHS gains diagonal x g. With compatible data the pin is exact: x_root = g and A x = b.
 */
import { FLOAT_EXCESS } from "./pressure-floating.wgsl";
import { packCell, unpackCell, type FineRows } from "./pressure-model";
import type { CompositeRows } from "./pressure-composite-model";

export interface FloatingRows extends FineRows { readonly rhs: ArrayLike<number> }
export interface FloatingComponent {
  /** The root: the component's least row index. */
  readonly root: number;
  readonly rows: number;
  readonly anchored: boolean;
  /** The component's RHS sum. */
  readonly sum: number;
}
export interface FloatingResult {
  readonly diag: Float64Array;
  readonly rhs: Float64Array;
  /** Each row's component root. */
  readonly root: Int32Array;
  readonly components: readonly FloatingComponent[];
}

const AX = [[1, 0, 0], [0, 1, 0], [0, 0, 1]] as const;

/** The rows' components and, on each floating one, the compatible data and the pin to gauge(root). */
export function anchorFloating(rows: FloatingRows, gauge: (row: number) => number, excess = FLOAT_EXCESS): FloatingResult {
  const n = rows.keys.length, index = new Map<number, number>();
  rows.keys.forEach((k, i) => { if (rows.diag[i]! > 0) index.set(k, i); });
  const parent = Int32Array.from({ length: n }, (_, i) => i);
  const find = (x: number) => { while (parent[x] !== x) { parent[x] = parent[parent[x]!]!; x = parent[x]!; } return x; };
  const lower = (i: number, a: number) => { const [x, y, z] = unpackCell(rows.keys[i]!), d = AX[a]!; return index.get(packCell(x - d[0], y - d[1], z - d[2])); };
  const upper = (i: number, a: number) => { const [x, y, z] = unpackCell(rows.keys[i]!), d = AX[a]!; return index.get(packCell(x + d[0], y + d[1], z + d[2])); };
  for (const i of index.values()) for (let a = 0; a < 3; a++) {
    if (!rows.k[a]![i]) continue;
    const j = lower(i, a); if (j === undefined) continue;
    const ri = find(i), rj = find(j); if (ri !== rj) parent[Math.max(ri, rj)] = Math.min(ri, rj);
  }
  const root = new Int32Array(n).fill(-1), acc = new Map<number, { rows: number; anchored: boolean; sum: number }>();
  for (const i of index.values()) {
    const r = find(i); root[i] = r;
    let e = rows.diag[i]!;
    for (let a = 0; a < 3; a++) {
      if (rows.k[a]![i] && lower(i, a) !== undefined) e -= rows.k[a]![i]!;
      const u = upper(i, a); if (u !== undefined) e -= rows.k[a]![u]!;
    }
    const c = acc.get(r) ?? { rows: 0, anchored: false, sum: 0 };
    c.rows++; c.anchored ||= e > excess * rows.diag[i]!; c.sum += rows.rhs[i]!;
    acc.set(r, c);
  }
  const diag = Float64Array.from(rows.diag as ArrayLike<number>), rhs = Float64Array.from(rows.rhs as ArrayLike<number>);
  for (const i of index.values()) {
    const r = root[i]!, c = acc.get(r)!;
    if (c.anchored) continue;
    rhs[i]! -= c.sum / c.rows;
    if (i === r) { rhs[i]! += diag[i]! * gauge(i); diag[i]! *= 2; }
  }
  return { diag, rhs, root, components: [...acc].map(([r, c]) => ({ root: r, ...c })) };
}

/**
 * The Float64 mirror of pressure-floating-composite.wgsl.ts (the brick engine's floating components) on composite rows
 * (pressure-composite-model.ts CompositeRows: h rows, native 4h rows, DEEP16 rows). Rows couple as the model links them
 * (an h row's K to the h or native row below, its KU to the native row above, a native row's K to the native or deep
 * row below, a deep row's K to the deep row below and its seams to native tiles). A row's anchor is its A 1 above
 * FLOAT_EXCESS of its diagonal: hard when that holds without its separated walls' couplings (`sep`), else a separated
 * wall's (a Dirichlet face of the guess's active set). A component with no anchor floats: each row loses m w (m the
 * component's RHS over its weight, w an h row's open fraction `frac` or 1, a native row 64, a deep row 4096) and its root
 * (the least row in h, native, deep order: an h row when it has one) is pinned to its start X: diagonal doubled, RHS
 * plus diagonal x X. A component with no hard anchor is FROZEN (its walls keep the guess's state for the solve).
 *
 * A dynamic body's rows (`bodies`, pmgBodyJ's words: a row's face areas against the body in quarters of h^2) anchor a
 * component whose J^T 1 is nonzero for that body (A' = A + (1/h) J M~ J^T, 1^T A' 1 = (1/h) |J^T 1|^2_M~ > 0): a free
 * body's when its quarters' sum L or their moments T = sum (c - c0) x q about its own cell are nonzero (exact integers),
 * a bearing's (M~ = inv s s^T) when |sum inv s.j_c| exceeds FLOAT_EXCESS of sum |inv s.j_c|. A static body is a wall.
 */
type V3 = [number, number, number];
export type CompositeKind = "f" | "n" | "d";
/** Per-kind arrays (h, native, deep) of a composite system's rows. */
export interface CompositeVectors { readonly f: ArrayLike<number>; readonly n: ArrayLike<number>; readonly d?: ArrayLike<number> }
export interface CompositeFloatingInput {
  readonly rhs: CompositeVectors;
  /** The start X (the gauge's target at a root). */
  readonly start: CompositeVectors;
  /** The separated walls' couplings each row holds on its diagonal (default none). */
  readonly sep?: Partial<CompositeVectors>;
  /** The h rows' open fractions (default 1). */
  readonly frac?: ArrayLike<number>;
  /** The rigid bodies coupled to h rows. */
  readonly bodies?: readonly CompositeBody[];
}
export interface CompositeBody {
  /** A free dynamic body (M~ SPD), a static or held one (a wall: no rows), or a bearing: inv s.j_c of a face. */
  readonly kind: "free" | "static" | { readonly bearing: (row: number, q: V3) => number };
  /** Its faces on h rows: the row and its face areas in quarters of h^2. */
  readonly faces: readonly { readonly row: number; readonly q: V3 }[];
  /** Its own cell (the moments' origin). */
  readonly cell: V3;
}
export interface CompositeFloatingComponent {
  readonly root: { readonly kind: CompositeKind; readonly row: number };
  readonly rows: number;
  readonly anchor: "hard" | "body" | "wall" | "none";
  readonly sum: number;
  readonly weight: number;
}
export interface CompositeFloatingResult {
  /** The rows with the pinned diagonals (couplings as built). */
  readonly rows: CompositeRows;
  readonly rhs: { readonly f: Float64Array; readonly n: Float64Array; readonly d?: Float64Array };
  /** Each row's component (an index into components), per kind. */
  readonly component: { readonly f: Int32Array; readonly n: Int32Array; readonly d?: Int32Array };
  /** Rows whose walls keep the guess's state (a component without a hard anchor). */
  readonly frozen: { readonly f: Uint8Array; readonly n: Uint8Array; readonly d?: Uint8Array };
  readonly components: readonly CompositeFloatingComponent[];
}

export const COMPOSITE_WEIGHT = { n: 64, d: 4096 } as const;

export function anchorFloatingComposite(rows: CompositeRows, input: CompositeFloatingInput, excess = FLOAT_EXCESS): CompositeFloatingResult {
  const F = rows.f, N = rows.n, D = rows.d, nf = F.cells.length, nn = N.tiles.length, nd = D?.cells.length ?? 0, n = nf + nn + nd;
  const pk = (c: V3) => packCell(c[0], c[1], c[2]);
  const fi = new Map(F.cells.map((c, s) => [pk(c), s])), ni = new Map(N.tiles.map((t, s) => [pk(t), nf + s])), di = new Map((D?.cells ?? []).map((c, s) => [pk(c), nf + nn + s]));
  const shr = (c: V3, k: number): V3 => [c[0] >> k, c[1] >> k, c[2] >> k];
  const lo = (c: V3, a: number): V3 => { const q: V3 = [c[0], c[1], c[2]]; q[a]! -= 1; return q; };
  const up = (c: V3, a: number): V3 => { const q: V3 = [c[0], c[1], c[2]]; q[a]! += 1; return q; };
  const diag = (i: number) => i < nf ? F.diag[i]! : i < nf + nn ? N.diag[i - nf]! : D!.diag[i - nf - nn]!;
  // The links (i, j, w), each once: as the model reads them.
  const links: [number, number, number][] = [];
  const native = (c: V3) => ni.get(pk(shr(c, 2)));
  F.cells.forEach((c, s) => {
    for (let a = 0; a < 3; a++) {
      const wl = F.k[a]![s]!;
      if (wl) { const q = lo(c, a), j = native(q) ?? fi.get(pk(q)); if (j === undefined) throw new Error(`Floating: h row ${c} couples below to no row`); links.push([s, j, wl]); }
      const wu = F.ku[a]![s]!;
      if (wu) { const j = native(up(c, a)); if (j === undefined) throw new Error(`Floating: h row ${c} couples above to no native row`); links.push([s, j, wu]); }
    }
  });
  N.tiles.forEach((t, s) => {
    for (let a = 0; a < 3; a++) {
      const w = N.k[a]![s]!; if (!w) continue;
      const q = lo(t, a), j = ni.get(pk(q)) ?? di.get(pk(shr(q, 2)));
      if (j === undefined) throw new Error(`Floating: native row ${t} couples below to no row`);
      links.push([nf + s, j, w]);
    }
  });
  D?.cells.forEach((c, s) => {
    for (let a = 0; a < 3; a++) {
      const w = D.k[a]![s]!; if (!w) continue;
      const j = di.get(pk(lo(c, a))); if (j === undefined) throw new Error(`Floating: deep row ${c} couples below to no deep row`);
      links.push([nf + nn + s, j, w]);
    }
  });
  for (const e of D?.seam ?? []) { const j = ni.get(pk(e.tile)); if (j === undefined) throw new Error(`Floating: a deep seam to no native row ${e.tile}`); links.push([nf + nn + e.cell, j, e.w]); }
  const parent = Int32Array.from({ length: n }, (_, i) => i);
  const find = (x: number) => { while (parent[x] !== x) { parent[x] = parent[parent[x]!]!; x = parent[x]!; } return x; };
  const e = Float64Array.from({ length: n }, (_, i) => diag(i));
  for (const [i, j, w] of links) {
    e[i]! -= w; e[j]! -= w;
    const ri = find(i), rj = find(j); if (ri !== rj) parent[Math.max(ri, rj)] = Math.min(ri, rj);
  }
  const get = (v: Partial<CompositeVectors> | undefined, i: number) => {
    if (!v) return 0;
    const a = i < nf ? v.f : i < nf + nn ? v.n : v.d, k = i < nf ? i : i < nf + nn ? i - nf : i - nf - nn;
    return a ? a[k]! : 0;
  };
  const weight = (i: number) => i < nf ? (input.frac ? input.frac[i]! : 1) : i < nf + nn ? COMPOSITE_WEIGHT.n : COMPOSITE_WEIGHT.d;
  const acc = new Map<number, { rows: number; hard: boolean; body: boolean; wall: boolean; sum: number; weight: number }>();
  for (let i = 0; i < n; i++) {
    const r = find(i), d = diag(i), c = acc.get(r) ?? { rows: 0, hard: false, body: false, wall: false, sum: 0, weight: 0 };
    c.rows++; c.sum += get(input.rhs, i); c.weight += weight(i);
    if (e[i]! - get(input.sep, i) > excess * d) c.hard = true; else if (e[i]! > excess * d) c.wall = true;
    acc.set(r, c);
  }
  // The bodies' J^T 1 on each component.
  const bodyAnchored = new Set<number>();
  for (const body of input.bodies ?? []) {
    if (body.kind === "static") continue;
    const per = new Map<number, { L: V3; T: V3; v: number; s: number }>();
    for (const { row, q } of body.faces) {
      if (row < 0 || row >= nf) throw new Error(`Floating: a body face on no h row (${row})`);
      const r = find(row), t = per.get(r) ?? { L: [0, 0, 0], T: [0, 0, 0], v: 0, s: 0 }, c = F.cells[row]!;
      const d: V3 = [c[0] - body.cell[0], c[1] - body.cell[1], c[2] - body.cell[2]];
      const m: V3 = [d[1] * q[2] - d[2] * q[1], d[2] * q[0] - d[0] * q[2], d[0] * q[1] - d[1] * q[0]];
      for (let a = 0; a < 3; a++) { t.L[a]! += q[a]!; t.T[a]! += m[a]!; }
      if (typeof body.kind === "object") { const v = body.kind.bearing(row, q); t.v += v; t.s += Math.abs(v); }
      per.set(r, t);
    }
    for (const [r, t] of per) {
      const on = typeof body.kind === "object" ? Math.abs(t.v) > excess * t.s : t.L.some(x => x !== 0) || t.T.some(x => x !== 0);
      if (on) bodyAnchored.add(r);
    }
  }
  for (const r of bodyAnchored) { const c = acc.get(r)!; if (!c.hard) { c.hard = true; c.body = true; } }
  const roots = [...acc.keys()].sort((p, q) => p - q), cid = new Map(roots.map((r, k) => [r, k]));
  const outDiag = Float64Array.from({ length: n }, (_, i) => diag(i)), outRhs = Float64Array.from({ length: n }, (_, i) => get(input.rhs, i));
  const comp = new Int32Array(n), frozen = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const r = find(i), c = acc.get(r)!; comp[i] = cid.get(r)!;
    if (c.hard) continue;
    frozen[i] = 1;
    if (c.wall) continue;
    if (!(c.weight > 0)) throw new Error(`Floating: a component of ${c.rows} rows with no volume`);
    outRhs[i]! -= c.sum / c.weight * weight(i);
    if (i === r) { outRhs[i]! += outDiag[i]! * get(input.start, i); outDiag[i]! *= 2; }
  }
  const kindOf = (i: number): { kind: CompositeKind; row: number } => i < nf ? { kind: "f", row: i } : i < nf + nn ? { kind: "n", row: i - nf } : { kind: "d", row: i - nf - nn };
  const split = <T extends Float64Array | Int32Array | Uint8Array>(v: T) => ({ f: v.slice(0, nf) as T, n: v.slice(nf, nf + nn) as T, ...(D ? { d: v.slice(nf + nn) as T } : {}) });
  const dg = split(outDiag);
  return {
    rows: { f: { ...F, diag: dg.f }, n: { ...N, diag: dg.n }, ...(D ? { d: { ...D, diag: dg.d! } } : {}) },
    rhs: split(outRhs), component: split(comp), frozen: split(frozen),
    components: roots.map(r => { const c = acc.get(r)!; return { root: kindOf(r), rows: c.rows, anchor: c.body ? "body" : c.hard ? "hard" : c.wall ? "wall" : "none", sum: c.sum, weight: c.weight } as const; }),
  };
}
