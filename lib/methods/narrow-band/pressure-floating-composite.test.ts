// The brick engine's floating components (pressure-floating-composite.wgsl.ts) by their Float64 mirror
// (pressure-floating.ts anchorFloatingComposite) on composite systems: h rows with native 4h rows (seams both ways) and
// DEEP16 rows. A sealed component (no air face, its walls attached) is singular with incompatible data; the mirror's
// volume-weighted projection makes it exactly compatible, its root's pin to the start X fixes the gauge exactly
// (x_root = X_root), the solution is the Neumann problem's (A x = b - m w row by row), a different start moves it by a
// constant, and the composite V-cycle PCG converges on it. A component held only by separated walls keeps its data and
// is frozen; an air-anchored one is untouched. A dynamic body in a component's wall (J^T 1 != 0) anchors it: the
// monolithic A' = A + (1/h) J M~ J^T is nonsingular there and its data stay as built; a body wholly inside a sealed
// component (J^T 1 = 0, B 1 = 0) leaves it floating, and the projection and pin solve A' exactly.
import assert from "node:assert/strict";
import test from "node:test";
import { CompositePressureModel, type CompositeRows } from "./pressure-composite-model";
import { COMPOSITE_WEIGHT, anchorFloatingComposite, type CompositeBody, type CompositeFloatingInput, type CompositeKind } from "./pressure-floating";

type V3 = [number, number, number];
type Cell = "liquid" | "air" | "solid";
const unit = (a: number): V3 => [a === 0 ? 1 : 0, a === 1 ? 1 : 0, a === 2 ? 1 : 0];
const add = (u: V3, v: V3, s = 1): V3 => [u[0] + s * v[0], u[1] + s * v[1], u[2] + s * v[2]];
const shr = (c: V3, n: number): V3 => [c[0] >> n, c[1] >> n, c[2] >> n];
const hash = (c: V3, k: number) => { const s = Math.sin(12.9898 * c[0] + 78.233 * c[1] + 37.719 * c[2] + 4.581 * k) * 43758.5453; return s - Math.floor(s); };

interface Spec {
  readonly N: V3;
  /** An h cell's content (native and deep regions must be liquid). */
  cell(c: V3): Cell;
  nativeTile(t: V3): boolean;
  /** A 16h cell that is a DEEP16 row. */
  deepCell?(d: V3): boolean;
  /** Whether a box face of an h cell (or of a native tile, with tile = true) is a separated wall. */
  separated?(c: V3, a: number, sign: number, tile: boolean): boolean;
}
interface Built { rows: CompositeRows; sep: { f: Float64Array; n: Float64Array; d: Float64Array } }

/** The rows of a spec, as rowsF / rowsC / the DEEP16 rows build them (the composite model's synthetic systems' rules):
 * an h-h face 1, an h-native seam 0.32..0.48 on the h side, native-native 4, a deep-deep face 16, a deep subface 1.6,
 * an air face's ghost 2 on the diagonal, a separated wall's coupling (0.5 h, 2 native) on the diagonal, an attached
 * wall and a solid face nothing. */
function build(s: Spec): Built {
  const { N } = s, deepCell = s.deepCell ?? (() => false);
  const inside = (c: V3) => c.every((v, a) => v >= 0 && v < N[a]!);
  const tileIn = (t: V3) => t.every((v, a) => v >= 0 && 4 * v < N[a]!);
  const deepAt = (t: V3) => tileIn(t) && deepCell(shr(t, 2));
  const nativeAt = (t: V3) => tileIn(t) && !deepAt(t) && s.nativeTile(t);
  const coarse = (c: V3) => nativeAt(shr(c, 2)) || deepAt(shr(c, 2));
  const cells: V3[] = [], tiles: V3[] = [], deep: V3[] = [];
  for (let z = 0; z < N[2]; z++) for (let y = 0; y < N[1]; y++) for (let x = 0; x < N[0]; x++) { const c: V3 = [x, y, z]; if (s.cell(c) === "liquid" && !coarse(c)) cells.push(c); }
  for (let z = 0; 4 * z < N[2]; z++) for (let y = 0; 4 * y < N[1]; y++) for (let x = 0; 4 * x < N[0]; x++) if (nativeAt([x, y, z])) tiles.push([x, y, z]);
  for (let z = 0; 16 * z < N[2]; z++) for (let y = 0; 16 * y < N[1]; y++) for (let x = 0; 16 * x < N[0]; x++) if (deepAt([4 * x, 4 * y, 4 * z])) deep.push([x, y, z]);
  const fd = new Float64Array(cells.length), fk = [0, 1, 2].map(() => new Float64Array(cells.length)), fku = [0, 1, 2].map(() => new Float64Array(cells.length));
  const nd = new Float64Array(tiles.length), nk = [0, 1, 2].map(() => new Float64Array(tiles.length));
  const dd = new Float64Array(deep.length), dk = [0, 1, 2].map(() => new Float64Array(deep.length)), seam: { cell: number; tile: V3; w: number }[] = [];
  const sep = { f: new Float64Array(cells.length), n: new Float64Array(tiles.length), d: new Float64Array(deep.length) };
  const nIndex = new Map(tiles.map((t, i) => [t.join(","), i])), dIndex = new Map(deep.map((d, i) => [d.join(","), i]));
  cells.forEach((c, i) => {
    for (let a = 0; a < 3; a++) for (const sign of [-1, 1]) {
      const q = add(c, unit(a), sign);
      if (!inside(q)) { if (s.separated?.(c, a, sign, false)) { fd[i]! += 0.5; sep.f[i]! += 0.5; } continue; }
      if (deepAt(shr(q, 2))) throw new Error("spec: an h row beside a deep cell");
      if (nativeAt(shr(q, 2))) {
        const ch = 0.4 * (0.8 + 0.4 * hash(sign < 0 ? c : q, a)); fd[i]! += ch;
        if (sign < 0) fk[a]![i] = ch; else fku[a]![i] = ch;
        nd[nIndex.get(shr(q, 2).join(","))!]! += ch;
        continue;
      }
      const k = s.cell(q);
      if (k === "liquid") { fd[i]! += 1; if (sign < 0) fk[a]![i] = 1; } else if (k === "air") fd[i]! += 2;
    }
  });
  tiles.forEach((t, i) => {
    for (let a = 0; a < 3; a++) for (const sign of [-1, 1]) {
      const n = add(t, unit(a), sign), j = nIndex.get(n.join(","));
      if (j !== undefined) { nd[i]! += 4; if (sign < 0) nk[a]![i] = 4; }
      else if (deepAt(n)) { nd[i]! += 1.6; if (sign < 0) nk[a]![i] = 1.6; else seam.push({ cell: dIndex.get(shr(n, 2).join(","))!, tile: t, w: 1.6 }); }
      else if (!tileIn(n) && s.separated?.(t, a, sign, true)) { nd[i]! += 2; sep.n[i]! += 2; }
    }
  });
  deep.forEach((d, i) => {
    for (let a = 0; a < 3; a++) for (const sign of [-1, 1]) {
      const n = add(d, unit(a), sign);
      if (dIndex.has(n.join(","))) { dd[i]! += 16; if (sign < 0) dk[a]![i] = 16; continue; }
      for (let v = 0; v < 4; v++) for (let u = 0; u < 4; u++) {
        const t: V3 = [4 * d[0], 4 * d[1], 4 * d[2]]; t[a] = sign < 0 ? 4 * d[a]! - 1 : 4 * d[a]! + 4; t[(a + 1) % 3] += u; t[(a + 2) % 3] += v;
        if (nIndex.has(t.join(","))) dd[i]! += 1.6;
      }
    }
  });
  return { rows: { f: { cells, diag: fd, k: fk, ku: fku }, n: { tiles, diag: nd, k: nk }, ...(deep.length ? { d: { cells: deep, diag: dd, k: dk, seam } } : {}) }, sep };
}

/** The RHS (band-equivalent: native 64, deep 4096), a start X, and open fractions (every 7th h row half open). */
function input(b: Built, startShift = 0): CompositeFloatingInput {
  const R = b.rows, wave = (i: number, k: number) => 1e-3 * Math.sin(0.37 * i + k) + 3e-5;
  return {
    rhs: { f: R.f.cells.map((_, i) => wave(i, 0)), n: R.n.tiles.map((_, i) => COMPOSITE_WEIGHT.n * wave(i, 1)), d: (R.d?.cells ?? []).map((_, i) => COMPOSITE_WEIGHT.d * wave(i, 2)) },
    start: { f: R.f.cells.map((_, i) => 0.2 + 0.01 * Math.cos(i) + startShift), n: R.n.tiles.map((_, i) => 0.25 + 0.01 * Math.sin(i) + startShift), d: (R.d?.cells ?? []).map(() => 0.3 + startShift) },
    sep: b.sep, frac: R.f.cells.map((_, i) => i % 7 === 3 ? 0.5 : 1),
  };
}

/** The model's index of each row (h, native, deep order). */
function modelIndex(M: CompositePressureModel, R: CompositeRows): number[] {
  return [...R.f.cells.map(c => M.rowOf(c, false)!), ...R.n.tiles.map(t => M.rowOf(t, true)!), ...(R.d?.cells ?? []).map(c => M.rowOfDeep(c)!)];
}
const flat = (v: { f: ArrayLike<number>; n: ArrayLike<number>; d?: ArrayLike<number> }) => [...Array.from(v.f), ...Array.from(v.n), ...Array.from(v.d ?? [])];

/** Solve the anchored system; check compatibility, the pin, the Neumann rows and convergence. Returns x by row order. */
function solveChecked(b: Built, inp: CompositeFloatingInput, label: string) {
  const R = b.rows, out = anchorFloatingComposite(R, inp), M = new CompositePressureModel(out.rows), idx = modelIndex(M, R);
  const n = idx.length, B = new Float64Array(n), rhs = flat(out.rhs), rhs0 = flat(inp.rhs), comp = flat(out.component), start = flat(inp.start);
  const frac = Array.from(inp.frac ?? []), w = (i: number) => i < R.f.cells.length ? frac[i] ?? 1 : i < R.f.cells.length + R.n.tiles.length ? COMPOSITE_WEIGHT.n : COMPOSITE_WEIGHT.d;
  const order = (k: CompositeKind, row: number) => k === "f" ? row : k === "n" ? R.f.cells.length + row : R.f.cells.length + R.n.tiles.length + row;
  idx.forEach((m, i) => { B[m] = rhs[i]!; });
  const { x, iterations, residual } = M.solve(B, new Float64Array(n), 1e-12, 200);
  console.log(`# ${label}: ${R.f.cells.length} h, ${R.n.tiles.length} native, ${R.d?.cells.length ?? 0} deep rows, ${out.components.length} components (${out.components.map(c => c.anchor).join(", ")}), ${iterations} iterations, residual ${residual.toExponential(2)}`);
  assert.ok(residual <= 1e-12, `${label}: PCG converges (${residual})`);
  const Ax = M.apply(x), diag0 = flat({ f: R.f.diag, n: R.n.diag, d: R.d?.diag ?? [] });
  out.components.forEach((c, k) => {
    const root = order(c.root.kind, c.root.row), rows = comp.map((v, i) => v === k ? i : -1).filter(i => i >= 0);
    assert.equal(rows.length, c.rows);
    assert.ok(rows.every(i => i >= root), "the root is the component's least row");
    if (c.anchor !== "none") { for (const i of rows) assert.equal(rhs[i], rhs0[i], `${label}: an anchored component's data as built`); return; }
    const m = c.sum / c.weight;
    let sum = 0, scale = 0;
    for (const i of rows) {
      // The original operator (the pinned one less the root's added diagonal) on x: A x = b - m w on every row.
      const pin = i === root ? diag0[i]! * x[idx[i]!]! : 0;
      assert.ok(Math.abs(Ax[idx[i]!]! - pin - (rhs0[i]! - m * w(i))) <= 1e-10 * Math.max(1, Math.abs(rhs0[i]!)), `${label}: row ${i}: A x = b - m w`);
      sum += rhs[i]! - (i === root ? diag0[i]! * start[i]! : 0); scale += Math.abs(rhs0[i]!);
    }
    assert.ok(Math.abs(sum) <= 1e-14 * scale, `${label}: compatible data (${sum} of ${scale})`);
    assert.ok(Math.abs(x[idx[root]!]! - start[root]!) <= 1e-10, `${label}: x_root = X_root (${x[idx[root]!]} against ${start[root]})`);
  });
  return { out, x: idx.map(m => x[m]!), comp };
}

// A: a sealed block with native tiles (seams on all their faces), beside an air-anchored block across a solid column.
const SEALED_A: Spec = {
  N: [24, 12, 12],
  cell: c => c[0] === 12 ? "solid" : c[0] > 12 && c[1] >= 9 ? "air" : "liquid",
  nativeTile: t => t[0] >= 1 && t[0] <= 2 && t[1] <= 1 && t[2] <= 1,
};

test("composite floating: a sealed h + native component is singular, the projection and pin solve it exactly", () => {
  const b = build(SEALED_A), inp = input(b);
  {
    // As built: PCG on the singular, incompatible system does not converge (the engine's capped solves).
    const M = new CompositePressureModel(b.rows), idx = modelIndex(M, b.rows), B = new Float64Array(idx.length), r0 = flat(inp.rhs);
    idx.forEach((m, i) => { B[m] = r0[i]!; });
    const raw = M.solve(B, new Float64Array(idx.length), 1e-12, 60);
    console.log(`# as built: ${raw.iterations} iterations, residual ${raw.residual.toExponential(2)}`);
    assert.ok(!(raw.residual <= 1e-6), `the sealed system as built converged (${raw.residual})`);
  }
  const { out, x, comp } = solveChecked(b, inp, "sealed h + native");
  assert.deepEqual(out.components.map(c => c.anchor), ["none", "hard"]);
  assert.equal(out.components[0]!.root.kind, "f");
  assert.ok(out.rows.n.tiles.length > 0 && Array.from(out.component.n).every(c => c === 0), "the native rows are in the sealed component");
  assert.ok(Math.abs(out.components[0]!.sum) > 1e-3, "the sealed component's data were incompatible");
  // The frozen rows are the sealed component's.
  assert.deepEqual([...flat(out.frozen)], comp.map(c => c === 0 ? 1 : 0));
  // A different start moves the sealed component by a constant and leaves the anchored one.
  const { x: x2 } = solveChecked(b, input(b, 0.75), "sealed h + native, start + 0.75");
  x.forEach((v, i) => assert.ok(Math.abs(x2[i]! - v - (comp[i] === 0 ? 0.75 : 0)) <= 1e-9, `row ${i}: the gauge moves x by a constant on its component`));
});

test("composite floating: a component held only by separated walls keeps its data and is frozen", () => {
  const b = build({ ...SEALED_A, separated: (c, a, sign) => a === 0 && sign < 0 && c[0] === 0 }), inp = input(b);
  const { out } = solveChecked(b, inp, "separated walls");
  assert.deepEqual(out.components.map(c => c.anchor), ["wall", "hard"]);
  const R = b.rows;
  for (let i = 0; i < R.f.cells.length; i++) { assert.equal(out.rows.f.diag[i], R.f.diag[i]); assert.equal(out.frozen.f[i], out.component.f[i] === 0 ? 1 : 0); }
  for (let i = 0; i < R.n.tiles.length; i++) assert.equal(out.rows.n.diag[i], R.n.diag[i]);
});

test("composite floating: a sealed system with DEEP16 rows (deep, native and h rows in one component)", () => {
  // syntheticDeep's tiers (pressure-composite-model.test.ts) with no air (liquid to the lid, every wall attached), the
  // native 16h cell at the origin so deep rows meet native tiles on both sides (a native K into a deep row, a deep seam).
  const b = build({
    N: [32, 40, 32], cell: () => "liquid",
    deepCell: d => d[1] === 0 && d[0] <= 1 && d[2] <= 1 && !(d[0] === 0 && d[2] === 0),
    nativeTile: t => t[1] < 8,
  });
  assert.ok(b.rows.d && b.rows.d.cells.length === 3 && b.rows.d.seam.length > 0);
  const { out } = solveChecked(b, input(b), "sealed deep");
  assert.deepEqual(out.components.map(c => c.anchor), ["none"]);
  assert.equal(out.components[0]!.rows, b.rows.f.cells.length + b.rows.n.tiles.length + 3);
  assert.equal(out.components[0]!.weight, b.rows.f.cells.reduce((s, _, i) => s + (i % 7 === 3 ? 0.5 : 1), 0) + 64 * b.rows.n.tiles.length + 4096 * 3);
});

test("composite floating: an air-anchored system is untouched", () => {
  const b = build({ ...SEALED_A, cell: c => c[1] >= 10 ? "air" : "liquid" }), inp = input(b);
  const out = anchorFloatingComposite(b.rows, inp);
  assert.deepEqual(out.components.map(c => c.anchor), ["hard"]);
  assert.deepEqual(Array.from(out.rhs.f), Array.from(inp.rhs.f));
  assert.deepEqual(Array.from(out.rows.f.diag), Array.from(b.rows.f.diag));
  assert.ok(Array.from(out.frozen.f).every(v => v === 0) && Array.from(out.frozen.n).every(v => v === 0));
});

// Rigid bodies (pmgBodyJ's rows): a body of h cells (solid to the fluid), its faces on the liquid h rows beside it in
// quarters of h^2 (pbCoupleBody: + along a where the cell's upper face is the body's, - where its lower face is), and
// the monolithic term B = (1/h) J M~ J^T (h = 1) with j_c = [a_c; (c - X) x a_c], M~ = diag(1/m, 1/I).
function bodyOf(b: Built, inBody: (c: V3) => boolean, cell: V3, kind: CompositeBody["kind"] = "free"): CompositeBody {
  const faces: { row: number; q: V3 }[] = [];
  b.rows.f.cells.forEach((c, row) => {
    const q: V3 = [0, 0, 0];
    for (let a = 0; a < 3; a++) { if (inBody(add(c, unit(a)))) q[a] += 4; if (inBody(add(c, unit(a), -1))) q[a] -= 4; }
    if (q.some(v => v !== 0)) faces.push({ row, q });
  });
  return { kind, faces, cell };
}
/** Jacobi PCG on A' = (the anchored rows' A) + B, Float64; returns x by row order with A' x. */
function solveMonolithic(b: Built, out: ReturnType<typeof anchorFloatingComposite>, rhsRows: number[], body: CompositeBody, mass: number, inertia: number) {
  const M = new CompositePressureModel(out.rows), idx = modelIndex(M, b.rows), n = idx.length;
  const X = body.cell.map(v => v + 0.5);
  const js = body.faces.map(({ row, q }) => { const c = b.rows.f.cells[row]!.map((v, k) => v + 0.5 - X[k]!), a = q.map(v => v / 4); return { m: idx[row]!, j: [a[0]!, a[1]!, a[2]!, c[1]! * a[2]! - c[2]! * a[1]!, c[2]! * a[0]! - c[0]! * a[2]!, c[0]! * a[1]! - c[1]! * a[0]!] }; });
  const minv = [1 / mass, 1 / mass, 1 / mass, 1 / inertia, 1 / inertia, 1 / inertia];
  const apply = (x: Float64Array) => {
    const y = M.apply(x), g = [0, 0, 0, 0, 0, 0];
    for (const { m, j } of js) for (let k = 0; k < 6; k++) g[k]! += j[k]! * x[m]!;
    for (const { m, j } of js) { let s = 0; for (let k = 0; k < 6; k++) s += j[k]! * minv[k]! * g[k]!; y[m]! += s; }
    return y;
  };
  const dg = flat({ f: out.rows.f.diag, n: out.rows.n.diag, d: out.rows.d?.diag ?? [] }), D = new Float64Array(n), B = new Float64Array(n);
  idx.forEach((m, i) => { D[m] = dg[i]!; B[m] = rhsRows[i]!; });
  const x = new Float64Array(n), r = Float64Array.from(B), z = r.map((v, i) => v / D[i]!), p = Float64Array.from(z);
  let rz = r.reduce((s, v, i) => s + v * z[i]!, 0), its = 0;
  const bn = Math.sqrt(B.reduce((s, v) => s + v * v, 0));
  for (; its < 5000 && Math.sqrt(r.reduce((s, v) => s + v * v, 0)) > 1e-13 * bn; its++) {
    const q = apply(p), alpha = rz / p.reduce((s, v, i) => s + v * q[i]!, 0);
    for (let i = 0; i < n; i++) { x[i]! += alpha * p[i]!; r[i]! -= alpha * q[i]!; z[i] = r[i]! / D[i]!; }
    const rz2 = r.reduce((s, v, i) => s + v * z[i]!, 0), beta = rz2 / rz; rz = rz2;
    for (let i = 0; i < n; i++) p[i] = z[i]! + beta * p[i]!;
  }
  const Ax = apply(x), res = Math.sqrt(Ax.reduce((s, v, i) => s + (v - B[i]!) ** 2, 0)) / bn;
  return { x: idx.map(m => x[m]!), Ax: idx.map(m => Ax[m]!), its, res };
}

// The sealed block of SEALED_A (x < 12, liquid to its lid at y = 12) under a body: its top layer (y = 11) the body.
const LID = (c: V3) => c[0] < 12 && c[1] === 11 && c[2] >= 0 && c[2] < 12;
const LIDDED: Spec = { ...SEALED_A, cell: c => LID(c) ? "solid" : SEALED_A.cell(c) };

test("composite floating: a dynamic body in a sealed component's wall anchors it (data as built, A' solves)", () => {
  const b = build(LIDDED), inp0 = input(b), body = bodyOf(b, LID, [6, 11, 6]);
  assert.ok(body.faces.length === 144 && body.faces.every(f => f.q[1] === 4), "the lid's faces: the rows under it, + y");
  const out = anchorFloatingComposite(b.rows, { ...inp0, bodies: [body] });
  assert.deepEqual(out.components.map(c => c.anchor), ["body", "hard"]);
  assert.deepEqual(flat(out.rhs), flat(inp0.rhs), "no projection");
  assert.deepEqual(flat({ f: out.rows.f.diag, n: out.rows.n.diag }), flat({ f: b.rows.f.diag, n: b.rows.n.diag }), "no pin");
  assert.ok(flat(out.frozen).every(v => v === 0), "nothing frozen");
  // The monolithic system is nonsingular on the sealed block (1^T B 1 = |J^T 1|^2 / m > 0): the data as built solve.
  const { its, res } = solveMonolithic(b, out, flat(inp0.rhs), body, 144, 2e4);
  console.log(`# body lid: ${its} Jacobi-PCG iterations, relative residual ${res.toExponential(2)}`);
  assert.ok(res <= 1e-12, `A' x = b (${res})`);
  // The same lid static (held, fixed: a wall) leaves the block floating.
  const held = anchorFloatingComposite(b.rows, { ...inp0, bodies: [{ ...body, kind: "static" }] });
  assert.deepEqual(held.components.map(c => c.anchor), ["none", "hard"]);
  // A bearing about the lid's z axis through its centre: s.j_c sums to zero on the symmetric lid (no anchor) ...
  const lidCells = b.rows.f.cells, bearing = (x0: number) => (row: number, q: V3) => (lidCells[row]![0] + 0.5 - x0) * q[1] / 4;
  assert.deepEqual(anchorFloatingComposite(b.rows, { ...inp0, bodies: [{ ...body, kind: { bearing: bearing(6) } }] }).components.map(c => c.anchor), ["none", "hard"]);
  // ... and anchors it off its centre.
  assert.deepEqual(anchorFloatingComposite(b.rows, { ...inp0, bodies: [{ ...body, kind: { bearing: bearing(2) } }] }).components.map(c => c.anchor), ["body", "hard"]);
});

test("composite floating: a dynamic body wholly inside a sealed component leaves it floating, pinned, A' exact", () => {
  // A 2 x 2 x 2 body in the sealed block's h layers (y >= 8), liquid all round it.
  const BOX = (c: V3) => c[0] >= 6 && c[0] <= 7 && c[1] >= 9 && c[1] <= 10 && c[2] >= 6 && c[2] <= 7;
  const b = build({ ...SEALED_A, cell: c => BOX(c) ? "solid" : SEALED_A.cell(c) }), inp0 = input(b), body = bodyOf(b, BOX, [6, 9, 6]);
  assert.equal(body.faces.length, 24);
  const out = anchorFloatingComposite(b.rows, { ...inp0, bodies: [body] });
  assert.deepEqual(out.components.map(c => c.anchor), ["none", "hard"], "J^T 1 = 0: the body is no anchor");
  const c0 = out.components[0]!, m = c0.sum / c0.weight, R = b.rows, nf = R.f.cells.length, nn = R.n.tiles.length;
  const rhs = flat(out.rhs), rhs0 = flat(inp0.rhs), start = flat(inp0.start), comp = flat(out.component), root = c0.root.row;
  const diag0 = flat({ f: R.f.diag, n: R.n.diag }), w = (i: number) => i < nf ? (inp0.frac![i]!) : COMPOSITE_WEIGHT.n;
  const { x, Ax, its, res } = solveMonolithic(b, out, rhs, body, 8, 10);
  console.log(`# body inside: ${its} Jacobi-PCG iterations, relative residual ${res.toExponential(2)}`);
  assert.ok(res <= 1e-12, `A' x = b' (${res})`);
  let sum = 0, scale = 0;
  for (let i = 0; i < nf + nn; i++) {
    if (comp[i] !== 0) { assert.equal(rhs[i], rhs0[i]); continue; }
    const pin = i === root ? diag0[i]! * x[i]! : 0;
    assert.ok(Math.abs(Ax[i]! - pin - (rhs0[i]! - m * w(i))) <= 1e-10 * Math.max(1, Math.abs(rhs0[i]!)), `row ${i}: A' x = b - m w`);
    sum += rhs[i]! - (i === root ? diag0[i]! * start[i]! : 0); scale += Math.abs(rhs0[i]!);
  }
  assert.ok(Math.abs(sum) <= 1e-14 * scale, `compatible data (${sum} of ${scale})`);
  assert.ok(Math.abs(x[root]! - start[root]!) <= 1e-10, `x_root = X_root (${x[root]} against ${start[root]})`);
});
