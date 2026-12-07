/**
 * Box3D's collision proxy under cuts (adapters/box3d/cut-proxy.ts; lane N, 2026-12-08, the coordinator's ruling that
 * the collision boxes open with every other surface):
 * - a box minus a cut is tiled exactly by at most six convex pieces that leave the cut empty and never overlap;
 * - an aligned cut leaves boxes, a turned one hulls; a cut that misses leaves the piece itself, one that swallows it
 *   leaves nothing;
 * - past the piece capacity a cut fails by name rather than dropping;
 * - the inertia box carries a body's mass, centre of mass and full inertia tensor (products included).
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import type { Quaternion, Vec3 } from "../../core/model";
import type { SolidBoxCut } from "../../core/solid-cuts";
import { quaternionRotate } from "../../core/rigid-body";
import { boxPiece, convexPiece, cutPlanes, cutProxy, inertiaBox, subtractCut, type ProxyPiece } from "../adapters/box3d/cut-proxy";

const identity: Quaternion = { w: 1, x: 0, y: 0, z: 0 };
const turn = (axis: Vec3, angle: number): Quaternion => {
  const n = Math.hypot(axis.x, axis.y, axis.z), s = Math.sin(angle / 2) / n;
  return { w: Math.cos(angle / 2), x: axis.x * s, y: axis.y * s, z: axis.z * s };
};
const inside = (piece: ProxyPiece, p: Vec3, slack = 0) => piece.planes.every(q => q.n.x * p.x + q.n.y * p.y + q.n.z * p.z <= q.d + slack);
const inCut = (cut: SolidBoxCut, p: Vec3) => {
  const inverse = { w: cut.orientation.w, x: -cut.orientation.x, y: -cut.orientation.y, z: -cut.orientation.z };
  const u = quaternionRotate(inverse, { x: p.x - cut.center_m.x, y: p.y - cut.center_m.y, z: p.z - cut.center_m.z });
  return Math.abs(u.x) < cut.halfExtents_m.x && Math.abs(u.y) < cut.halfExtents_m.y && Math.abs(u.z) < cut.halfExtents_m.z;
};
/** A deterministic stream in [0, 1). */
function random(seed: number) { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 2 ** 32); }
const overlap = (a: ProxyPiece, b: ProxyPiece) => convexPiece([...a.planes, ...b.planes])?.volume_m3 ?? 0;

/** Every sample point of the box: outside the cut it lies in exactly one piece, inside the cut in none. */
function assertTiles(box: ProxyPiece, cut: SolidBoxCut, pieces: readonly ProxyPiece[], lo: Vec3, hi: Vec3) {
  const next = random(7);
  for (let i = 0; i < 4000; i++) {
    const p = { x: lo.x + (hi.x - lo.x) * next(), y: lo.y + (hi.y - lo.y) * next(), z: lo.z + (hi.z - lo.z) * next() };
    if (!inside(box, p)) continue;
    const holders = pieces.filter(piece => inside(piece, p, 1e-12)).length;
    if (inCut(cut, p)) assert.equal(pieces.filter(piece => inside(piece, p, -1e-9)).length, 0, `a piece inside the cut at ${JSON.stringify(p)}`);
    else assert.ok(holders >= 1 && holders <= 2, `${holders} pieces hold ${JSON.stringify(p)}`); // 2 only on a shared face
  }
  for (let i = 0; i < pieces.length; i++) for (let j = i + 1; j < pieces.length; j++) assert.ok(overlap(pieces[i]!, pieces[j]!) < 1e-12, `pieces ${i} and ${j} overlap`);
}

test("an aligned cut through a box's face leaves boxes that tile the rest exactly", () => {
  const box = boxPiece({ x: 0.1, y: 0, z: 0 }, { x: 0.3, y: 0.2, z: 0.1 });
  const cut: SolidBoxCut = { center_m: { x: 0.1, y: 0.05, z: -0.1 }, halfExtents_m: { x: 0.05, y: 0.05, z: 0.05 }, orientation: identity };
  const pieces = subtractCut(box, cut);
  assert.ok(pieces.length >= 1 && pieces.length <= 6, `${pieces.length} pieces`);
  assert.ok(pieces.every(p => p.box), "an aligned cut leaves boxes");
  const removed = 0.1 * 0.1 * 0.05; // the cut is half in the box (its z from -0.15 to -0.05, the box's from -0.1)
  const sum = pieces.reduce((v, p) => v + p.volume_m3, 0);
  assert.ok(Math.abs(sum - (box.volume_m3 - removed)) < 1e-12, `volume ${sum} vs ${box.volume_m3 - removed}`);
  assertTiles(box, cut, pieces, { x: -0.2, y: -0.2, z: -0.1 }, { x: 0.4, y: 0.2, z: 0.1 });
});

test("a turned cut leaves hulls that tile the rest exactly", () => {
  const box = boxPiece({ x: 0, y: 0, z: 0 }, { x: 0.2, y: 0.2, z: 0.2 }, turn({ x: 0, y: 1, z: 0 }, 0.3));
  const cut: SolidBoxCut = { center_m: { x: 0.15, y: 0.1, z: 0.05 }, halfExtents_m: { x: 0.08, y: 0.06, z: 0.1 }, orientation: turn({ x: 1, y: 2, z: 0.5 }, 0.9) };
  const pieces = subtractCut(box, cut);
  assert.ok(pieces.length >= 2 && pieces.length <= 6, `${pieces.length} pieces`);
  assert.ok(pieces.some(p => !p.box), "a turned cut leaves hulls");
  const removed = convexPiece([...box.planes, ...cutPlanes(cut)])!.volume_m3, sum = pieces.reduce((v, p) => v + p.volume_m3, 0);
  assert.ok(removed > 0 && Math.abs(sum + removed - box.volume_m3) < 1e-12, `volume ${sum} + ${removed} vs ${box.volume_m3}`);
  assertTiles(box, cut, pieces, { x: -0.3, y: -0.3, z: -0.3 }, { x: 0.3, y: 0.3, z: 0.3 });
});

test("a cut that misses leaves the piece itself; one that swallows it leaves nothing", () => {
  const box = boxPiece({ x: 0, y: 0, z: 0 }, { x: 0.1, y: 0.1, z: 0.1 });
  assert.deepEqual(subtractCut(box, { center_m: { x: 0.5, y: 0, z: 0 }, halfExtents_m: { x: 0.1, y: 0.1, z: 0.1 }, orientation: identity }), [box]);
  assert.equal(subtractCut(box, { center_m: { x: 0.5, y: 0, z: 0 }, halfExtents_m: { x: 0.1, y: 0.1, z: 0.1 }, orientation: identity })[0], box);
  // Touching face to face is no overlap either.
  assert.equal(subtractCut(box, { center_m: { x: 0.2, y: 0, z: 0 }, halfExtents_m: { x: 0.1, y: 0.1, z: 0.1 }, orientation: identity })[0], box);
  assert.deepEqual(subtractCut(box, { center_m: { x: 0, y: 0, z: 0 }, halfExtents_m: { x: 0.2, y: 0.2, z: 0.2 }, orientation: turn({ x: 0, y: 0, z: 1 }, 0.2) }), []);
});

test("past the piece capacity a cut fails by name", () => {
  const box = boxPiece({ x: 0, y: 0, z: 0 }, { x: 0.5, y: 0.5, z: 0.5 });
  const cuts: SolidBoxCut[] = [-0.3, 0, 0.3].map(x => ({ center_m: { x, y: 0, z: 0 }, halfExtents_m: { x: 0.05, y: 0.05, z: 0.05 }, orientation: identity }));
  const all = cutProxy("crate", [box], cuts);
  assert.ok(all.length > 6, `${all.length} pieces`);
  assert.throws(() => cutProxy("crate", [box], cuts, all.length - 1), /Box3D proxy of crate: .*PROXY_PIECE_CAPACITY/);
});

test("the inertia box carries the mass, centre of mass and full inertia tensor", () => {
  // A solid box, turned and off the origin: its tensor about the origin (products included) is the input.
  const M = 3.2, size = { x: 0.4, y: 0.25, z: 0.1 }, q = turn({ x: 1, y: -0.4, z: 0.7 }, 0.8), c = { x: 0.12, y: -0.05, z: 0.3 };
  const principal = [M * (size.y ** 2 + size.z ** 2) / 12, M * (size.x ** 2 + size.z ** 2) / 12, M * (size.x ** 2 + size.y ** 2) / 12];
  const axes = [{ x: 1, y: 0, z: 0 }, { x: 0, y: 1, z: 0 }, { x: 0, y: 0, z: 1 }].map(a => quaternionRotate(q, a));
  const cv = [c.x, c.y, c.z];
  const tensor = (k: number[], r: Vec3[], centre: number[], mass: number) => [0, 1, 2].map(i => [0, 1, 2].map(j => {
    const comp = (v: Vec3, n: number) => [v.x, v.y, v.z][n]!;
    let t = 0; for (let a = 0; a < 3; a++) t += k[a]! * comp(r[a]!, i) * comp(r[a]!, j);
    return t + mass * ((i === j ? centre.reduce((s, x) => s + x * x, 0) : 0) - centre[i]! * centre[j]!);
  }));
  const T = tensor(principal, axes, cv, M);
  const result = inertiaBox("slab", { mass_kg: M, centerOfMass_m: c, inertiaBody_kg_m2: { x: T[0]![0]!, y: T[1]![1]!, z: T[2]![2]! }, products_kg_m2: { x: T[0]![1]!, y: T[1]![2]!, z: T[2]![0]! } });
  const h = result.halfExtents_m, volume = 8 * h.x * h.y * h.z;
  assert.ok(Math.abs(result.density_kg_m3 * volume - M) < 1e-12, "mass");
  const back = tensor([M * (4 * h.y ** 2 + 4 * h.z ** 2) / 12, M * (4 * h.x ** 2 + 4 * h.z ** 2) / 12, M * (4 * h.x ** 2 + 4 * h.y ** 2) / 12],
    [{ x: 1, y: 0, z: 0 }, { x: 0, y: 1, z: 0 }, { x: 0, y: 0, z: 1 }].map(a => quaternionRotate(result.orientation, a)), cv, M);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) assert.ok(Math.abs(back[i]![j]! - T[i]![j]!) < 1e-12, `I[${i}][${j}] ${back[i]![j]} vs ${T[i]![j]}`);
  // Its corners are the same box (the hull Box3D is given).
  const centroid = result.corners.reduce((s, p) => ({ x: s.x + p.x / 8, y: s.y + p.y / 8, z: s.z + p.z / 8 }), { x: 0, y: 0, z: 0 });
  for (const k of ["x", "y", "z"] as const) assert.ok(Math.abs(centroid[k] - c[k]) < 1e-12, `corner centroid ${k}`);
  assert.ok([h.x, h.y, h.z].map(v => 2 * v).sort().every((v, i) => Math.abs(v - [size.x, size.y, size.z].sort()[i]!) < 1e-9), "a solid box's inertia box is itself");
  assert.throws(() => inertiaBox("rod", { mass_kg: 1, centerOfMass_m: c, inertiaBody_kg_m2: { x: 1, y: 0.1, z: 0.1 }, products_kg_m2: { x: 0, y: 0, z: 0 } }), /Box3D mass of rod/);
});
