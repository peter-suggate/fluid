/**
 * The sampled body's mass integral, updated by appended cuts (lane N, 2026-12-08, the coordinator's ruling: a shot
 * paid the whole galleon's O(grid) integral, 42-91 ms, inside the firing frame). A cut set one cut beyond a set already
 * held (the uncut body's always is) adds only the cells that cut reaches; everything else (load, a reorder, an undo past
 * the cache) is the full integral, which stays the reference. In f64, after 1, 8 and 32 cuts, overlapping ones and one past the grid's edge included,
 * the updated mass, centre of mass and inertia equal the full integral to 1e-9; bodies sharing the geometry each extend
 * their own sets.
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { gunzipSync } from "node:zlib";
import { decodeMeshVolume } from "./imported-assets/mesh-volume";
import type { Quaternion } from "./model";
import { SampledBodyGeometry, type SampledBodyMass, type SampledBodySpec } from "./sampled-body";
import type { SolidBoxCut } from "./solid-cuts";

/** Broadside's galleon as the core tests build it (sampled-body.test.ts), ballast included. */
const SPEC: SampledBodySpec = { asset: "sailing-galleon", scale: 0.1, exclude: ["sail", "rope", "Tar-black pennant"], shell_m: 0.15, ballast: { below_m: -2.5, factor: 8 } };
const volume = decodeMeshVolume(gunzipSync(readFileSync(new URL("../../public/assets/galleons/sailing-galleon.fvx.gz", import.meta.url))), false);
/** A fresh geometry: no cache shared with any other test. */
const fresh = () => new SampledBodyGeometry(SPEC, volume);
function random(seed: number) { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 2 ** 32); }

/** 32 cuts over the hull: random boxes and turns, every fourth overlapping the one before, and one past the grid's edge. */
function cuts(g: SampledBodyGeometry): SolidBoxCut[] {
  const next = random(11), boxes = g.proxyBoxes(1, 8);
  const out: SolidBoxCut[] = [];
  for (let i = 0; i < 32; i++) {
    const half = { x: 0.05 + 0.2 * next(), y: 0.05 + 0.2 * next(), z: 0.05 + 0.2 * next() };
    const axis = { x: next() - 0.5, y: next() - 0.5, z: next() - 0.5 }, n = Math.hypot(axis.x, axis.y, axis.z), a = 3 * next(), s = Math.sin(a / 2) / n;
    const orientation: Quaternion = i % 3 === 0 ? { w: 1, x: 0, y: 0, z: 0 } : { w: Math.cos(a / 2), x: axis.x * s, y: axis.y * s, z: axis.z * s };
    let center;
    if (i % 4 === 3) { const p = out[i - 1]!.center_m; center = { x: p.x + 0.1 * (next() - 0.5), y: p.y + 0.1 * (next() - 0.5), z: p.z + 0.1 * (next() - 0.5) }; }
    else { const b = boxes[Math.floor(next() * boxes.length)]!; center = { ...b.center_m }; }
    out.push({ center_m: center, halfExtents_m: half, orientation });
  }
  // Over the bow's furthest block and past the grid's edge in z: the grid's last cells are cut, and the rest of the
  // box lies outside the grid.
  const bow = boxes.reduce((a, b) => b.center_m.z + b.halfExtents_m.z > a.center_m.z + a.halfExtents_m.z ? b : a), edge = g.bounds.max.z;
  out[20] = { center_m: { x: bow.center_m.x, y: bow.center_m.y, z: edge }, halfExtents_m: { x: 0.2, y: 0.2, z: edge - bow.center_m.z + 0.1 }, orientation: { w: 1, x: 0, y: 0, z: 0 } };
  return out;
}

function assertSame(a: SampledBodyMass, b: SampledBodyMass, what: string, tolerance = 1e-9) {
  const rel = (x: number, y: number, scale: number) => Math.abs(x - y) / scale;
  assert.ok(rel(a.mass_kg, b.mass_kg, b.mass_kg) <= tolerance, `${what}: mass ${a.mass_kg} vs ${b.mass_kg}`);
  assert.ok(rel(a.volume_m3, b.volume_m3, b.volume_m3) <= tolerance, `${what}: volume`);
  const length = Math.sqrt(Math.max(b.inertiaBody_kg_m2.x, b.inertiaBody_kg_m2.y, b.inertiaBody_kg_m2.z) / b.mass_kg);
  const inertia = Math.max(b.inertiaBody_kg_m2.x, b.inertiaBody_kg_m2.y, b.inertiaBody_kg_m2.z);
  for (const k of ["x", "y", "z"] as const) {
    assert.ok(rel(a.centerOfMass_m[k], b.centerOfMass_m[k], length) <= tolerance, `${what}: centre ${k} ${a.centerOfMass_m[k]} vs ${b.centerOfMass_m[k]}`);
    assert.ok(rel(a.inertiaBody_kg_m2[k], b.inertiaBody_kg_m2[k], inertia) <= tolerance, `${what}: inertia ${k}`);
    assert.ok(rel(a.products_kg_m2[k], b.products_kg_m2[k], inertia) <= tolerance, `${what}: product ${k}`);
  }
}

test("appended cuts update the mass integral to the full integral's value (1, 8 and 32 cuts)", () => {
  const g = fresh(), all = cuts(g), reference = fresh();
  g.massProperties(261); // the uncut body: the full integral
  for (let n = 1; n <= all.length; n++) {
    const updated = g.massProperties(261, all.slice(0, n));
    if (n === 1 || n === 8 || n === 32) assertSame(updated, reference.fullMassProperties(261, all.slice(0, n)), `${n} cuts`);
  }
  // The grid-edge and overlapping cuts each took mass (none is a no-op that would test nothing).
  for (const i of [3, 20]) assert.ok(reference.fullMassProperties(1, all.slice(0, i + 1)).mass_kg < reference.fullMassProperties(1, all.slice(0, i)).mass_kg, `cut ${i} takes mass`);
});

test("undo, load and any set that does not extend the last one are the full integral exactly", () => {
  const g = fresh(), all = cuts(g), reference = fresh();
  for (let n = 0; n <= all.length; n++) g.massProperties(261, all.slice(0, n));
  // Undo past the cache (it holds the 8 most recent sets): rebuilt from the full integral, never by subtraction.
  assert.deepEqual(g.massProperties(261, all.slice(0, 3)), reference.fullMassProperties(261, all.slice(0, 3)));
  // Load (a fresh geometry): the full integral.
  assert.deepEqual(fresh().massProperties(261, all.slice(0, 12)), reference.fullMassProperties(261, all.slice(0, 12)));
  // A different set (reordered): the full integral.
  const other = [all[5]!, all[2]!];
  assert.deepEqual(g.massProperties(261, other), reference.fullMassProperties(261, other));
  // An appended cut after an undo updates from the undone set, not from the longer one.
  assertSame(g.massProperties(261, [...other, all[9]!]), reference.fullMassProperties(261, [...other, all[9]!]), "after undo");
});

test("bodies sharing a geometry each extend their own cut sets (two galleons trading shots)", () => {
  const g = fresh(), all = cuts(g), reference = fresh();
  const a = all.slice(0, 6), b = all.slice(6, 12);
  let full = 0;
  const geometry = g as unknown as { massSums: (c: readonly SolidBoxCut[]) => Float64Array };
  const massSums = geometry.massSums.bind(g);
  geometry.massSums = c => { full++; return massSums(c); };
  // Interleaved, as a broadside lands: three on one ship, three on the other, with the host asking both every tick.
  for (let round = 0; round < 2; round++) for (const [ship, other] of [[a, b], [b, a]] as const) for (let i = 3 * round; i < 3 * round + 3; i++) {
    g.massProperties(261, ship.slice(0, i + 1));
    g.massProperties(261, other.slice(0, 3 * round + (ship === a ? 0 : 3)));
  }
  assert.equal(full, 0, "every appended cut updated the sums; none ran the full integral");
  assertSame(g.massProperties(261, a), reference.fullMassProperties(261, a), "ship a");
  assertSame(g.massProperties(261, b), reference.fullMassProperties(261, b), "ship b");
});
