/**
 * The sampled-volume rigid body (sampled-body.ts) against the scene authoring contract (AGENTS.md): nearest-surface
 * hit testing, local edits that keep everything outside the cut, untouched visual fidelity, save/load/undo, and
 * explicit failure for what it does not know. The asset is the galleon at toy scale (Broadside's hull).
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { gunzipSync } from "node:zlib";
import { decodeMeshVolume, type MeshVolume } from "./imported-assets/mesh-volume";
import type { Vec3 } from "./model";
import { registerSampledBodyGeometry, sampledBodyGeometry, SampledBodyGeometry, squaredDistanceTransform, type SampledBodySpec } from "./sampled-body";
import type { SolidBoxCut } from "./solid-cuts";

const SPEC: SampledBodySpec = { asset: "sailing-galleon", scale: 0.1, exclude: ["sail", "rope", "Tar-black pennant"], shell_m: 0.15, ballast: { below_m: -2.5, factor: 8 } };
let volume: MeshVolume | undefined;
const galleonVolume = () => volume ??= decodeMeshVolume(gunzipSync(readFileSync(new URL("../../public/assets/galleons/sailing-galleon.fvx.gz", import.meta.url))), false);
let built: SampledBodyGeometry | undefined;
const galleon = () => built ??= registerSampledBodyGeometry(new SampledBodyGeometry(SPEC, galleonVolume()));
/** The authored waterline (asset y = 0) in the body frame. */
const waterline = () => -galleon().offset_m.y;
const identity = { w: 1, x: 0, y: 0, z: 0 };
/** A breach in the starboard (+x) side just below the waterline, amidships. */
const breach = (): SolidBoxCut => ({ center_m: { x: 0.5, y: waterline() - 0.12, z: 0.2 }, halfExtents_m: { x: 0.2, y: 0.08, z: 0.08 }, orientation: identity });
const insideBox = (c: SolidBoxCut, p: Vec3, pad = 0) => Math.abs(p.x - c.center_m.x) <= c.halfExtents_m.x + pad && Math.abs(p.y - c.center_m.y) <= c.halfExtents_m.y + pad && Math.abs(p.z - c.center_m.z) <= c.halfExtents_m.z + pad;

test("sampled body: the distance transform is exact on a line and a corner", () => {
  const f = new Uint8Array(5 * 4 * 3); f[0] = 1;
  const d = squaredDistanceTransform(f, [5, 4, 3]);
  for (let z = 0; z < 3; z++) for (let y = 0; y < 4; y++) for (let x = 0; x < 5; x++) assert.equal(d[x + 5 * (y + 4 * z)], x * x + y * y + z * z);
});

test("sampled body: the hull is closed, its hold dry, and every wall below the waterline at least the shell thick", () => {
  const g = galleon(), wl = waterline();
  const solid = g.massProperties(1).volume_m3, envelope = g.envelopeVolumeBelow(Infinity);
  assert.ok(envelope - solid > 0.4, `hold ${(envelope - solid).toFixed(3)} m^3 (envelope ${envelope.toFixed(3)}, solid ${solid.toFixed(3)})`);
  // A point in the hold: inside the envelope, outside the body.
  const hold = { x: 0, y: wl - 0.12, z: 0.2 };
  assert.ok(g.envelopeDistance(hold) < 0 && g.distance(hold) > 0, "the hold is enclosed air");
  // Across the hull below the waterline, the outer wall the water meets is at least 0.9 shell thick on both sides.
  for (const z of [-1.2, -0.4, 0.2, 0.8]) for (const y of [wl - 0.25, wl - 0.12, wl - 0.03]) {
    const runs: [number, number][] = []; let start: number | undefined;
    for (let x = -0.8; x <= 0.8; x += 0.002) {
      const inside = g.distance({ x, y, z }) < 0;
      if (inside && start === undefined) start = x;
      if (!inside && start !== undefined) { runs.push([start, x]); start = undefined; }
    }
    assert.ok(runs.length >= 1, `no hull at y ${y.toFixed(2)} z ${z}`);
    const first = runs[0]!, last = runs[runs.length - 1]!;
    assert.ok(first[1] - first[0] >= 0.9 * SPEC.shell_m && last[1] - last[0] >= 0.9 * SPEC.shell_m, `walls ${runs.map(r => (r[1] - r[0]).toFixed(3)).join(" ")} at y ${y.toFixed(2)} z ${z}`);
  }
});

test("sampled body: picking finds the authored surface, and the collision shell lies inside the closed hull", () => {
  const g = galleon(), wl = waterline();
  let hits = 0;
  for (const view of ["side", "top", "bow"] as const) for (let i = 0; i < 16; i++) for (let j = 0; j < 16; j++) {
    const u = (i + 0.5) / 16, v = (j + 0.5) / 16;
    const [origin, direction] = view === "side" ? [{ x: -2, y: wl - 0.5 + 1.4 * v, z: -2.3 + 4.6 * u }, { x: 1, y: 0, z: 0 }]
      : view === "top" ? [{ x: -0.7 + 1.4 * u, y: 3, z: -2.3 + 4.6 * v }, { x: 0, y: -1, z: 0 }]
        : [{ x: -0.7 + 1.4 * u, y: wl - 0.5 + 1.4 * v, z: 3 }, { x: 0, y: 0, z: -1 }];
    const hit = g.raycast(origin, direction);
    if (!hit) continue;
    hits++;
    // The nearest visible surface: on it, and nothing visible before it along the ray.
    assert.ok(Math.abs(g.surfaceDistance(hit.point)) < 1e-3, `${view} ${i},${j}: off the surface`);
    for (let t = 0; t < hit.t - 0.01; t += 0.005) assert.ok(g.surfaceDistance({ x: origin.x + direction.x * t, y: origin.y + direction.y * t, z: origin.z + direction.z * t }) > 0, `${view} ${i},${j}: surface before the hit`);
    const n = hit.normal; assert.ok(n.x * direction.x + n.y * direction.y + n.z * direction.z < 0.2, `${view} ${i},${j}: normal faces away`);
  }
  assert.ok(hits > 300, `${hits} hits`);
  // The shell (collision, not surface) never lies outside the closed hull.
  let shell = 0;
  for (let i = 0; i < 20000; i++) {
    const p = { x: -0.7 + 1.4 * ((i * 0.618034) % 1), y: wl - 0.5 + 1.2 * ((i * 0.414214) % 1), z: -2.3 + 4.6 * ((i * 0.732051) % 1) };
    if (g.distance(p) < 0 && g.surfaceDistance(p) > 0) { shell++; assert.ok(g.envelopeDistance(p) < 0, `shell outside the hull at ${JSON.stringify(p)}`); }
  }
  assert.ok(shell > 500, `${shell} shell samples`);
});

test("sampled body: a cut opens the hull locally: hit testing reaches inside, everything outside the cut is unchanged", () => {
  const g = galleon(), cut = breach(), cuts = [cut];
  // Through the breach the nearest surface is now inside the hull, beyond the intact wall.
  const origin = { x: 2, y: cut.center_m.y, z: cut.center_m.z }, direction = { x: -1, y: 0, z: 0 };
  for (const field of ["surface", "body"] as const) {
    const intact = g.raycast(origin, direction, Infinity, undefined, field)!, opened = g.raycast(origin, direction, Infinity, cuts, field)!;
    assert.ok(opened.t > intact.t + 0.1, `${field}: breach hit ${opened.t.toFixed(3)} vs intact wall ${intact.t.toFixed(3)}`);
  }
  // One edit opens the surface, the collision body and the closed hull (the hold now meets the sea).
  const skin = g.raycast(origin, direction)!, wall = { x: skin.point.x - 0.004, y: skin.point.y, z: skin.point.z };
  assert.ok(g.surfaceDistance(wall) < 0 && g.distance(wall) < 0, "the intact wall is solid");
  assert.ok(g.surfaceDistance(wall, cuts) > 0 && g.distance(wall, cuts) > 0 && g.envelopeDistance(wall, cuts) > 0, "the wall inside the cut is open");
  // Local edit: outside the cut nothing changes: every point keeps its side of every surface, and its distance
  // wherever the cut is farther than the surface (max(d, -cut) = d there).
  let checked = 0;
  for (let i = 0; i < 4000; i++) {
    const p = { x: -0.8 + 1.6 * ((i * 0.618034) % 1), y: waterline() - 0.6 + 1.6 * ((i * 0.414214) % 1), z: -2.4 + 4.8 * ((i * 0.732051) % 1) };
    if (insideBox(cut, p)) continue;
    for (const [a, b] of [[g.distance(p, cuts), g.distance(p)], [g.surfaceDistance(p, cuts), g.surfaceDistance(p)]] as const) {
      assert.equal(a < 0, b < 0, `side changed outside the cut at ${JSON.stringify(p)}`);
      const away = -Math.max(Math.abs(p.x - cut.center_m.x) - cut.halfExtents_m.x, Math.abs(p.y - cut.center_m.y) - cut.halfExtents_m.y, Math.abs(p.z - cut.center_m.z) - cut.halfExtents_m.z);
      if (-away > Math.abs(b)) assert.equal(a, b, `distance changed outside the cut at ${JSON.stringify(p)}`);
    }
    checked++;
  }
  assert.ok(checked > 3900);
  // Untouched fidelity: a side image's pixels whose rays miss the cut box are identical after the cut.
  let same = 0, changed = 0;
  for (let i = 0; i < 32; i++) for (let j = 0; j < 32; j++) {
    const o = { x: 2, y: cut.center_m.y - 0.4 + 0.8 * (j + 0.5) / 32, z: cut.center_m.z - 0.4 + 0.8 * (i + 0.5) / 32 };
    const a = g.raycast(o, direction), b = g.raycast(o, direction, Infinity, cuts);
    const throughCut = Math.abs(o.y - cut.center_m.y) <= cut.halfExtents_m.y && Math.abs(o.z - cut.center_m.z) <= cut.halfExtents_m.z;
    if (throughCut) { if (a?.t !== b?.t) changed++; continue; }
    assert.deepEqual(b, a, `pixel ${i},${j} changed outside the cut`); same++;
  }
  assert.ok(same > 900 && changed > 0, `${same} untouched pixels, ${changed} opened`);
});

test("sampled body: save, load and undo restore the body exactly", () => {
  const g = galleon(), cut = breach();
  const document = JSON.parse(JSON.stringify({ sampledVolume: SPEC, cuts: [cut], density_kg_m3: 261 })) as { sampledVolume: SampledBodySpec; cuts: SolidBoxCut[]; density_kg_m3: number };
  const loaded = sampledBodyGeometry(document.sampledVolume);
  assert.equal(loaded, g, "the saved spec names the loaded geometry");
  const probe = { x: cut.center_m.x - 0.05, y: cut.center_m.y, z: cut.center_m.z };
  assert.notEqual(g.distance(probe, [cut]), g.distance(probe), "the probe is in the cut wall");
  assert.equal(loaded.distance(probe, document.cuts), g.distance(probe, [cut]));
  assert.deepEqual(loaded.massProperties(261, document.cuts), g.massProperties(261, [cut]));
  // Undo: the cut list without its last entry is the intact body.
  const undone = document.cuts.slice(0, -1);
  assert.equal(loaded.distance(probe, undone), g.distance(probe));
  assert.deepEqual(loaded.massProperties(261, undone), g.massProperties(261));
  assert.ok(g.massProperties(261, [cut]).mass_kg < g.massProperties(261).mass_kg, "the cut removes mass");
});

test("sampled body: the origin is the centre of mass, the proxy boxes weigh what the body does", () => {
  const g = galleon(), m = g.massProperties(261);
  for (const v of Object.values(m.centerOfMass_m)) assert.ok(Math.abs(v) < 1e-9, `centre ${JSON.stringify(m.centerOfMass_m)}`);
  const boxes = g.proxyBoxes(261, 8);
  let mass = 0; const c = [0, 0, 0];
  for (const b of boxes) { const h = b.halfExtents_m, w = 8 * h.x * h.y * h.z * b.density_kg_m3; mass += w; c[0] += w * b.center_m.x; c[1] += w * b.center_m.y; c[2] += w * b.center_m.z; }
  assert.ok(boxes.length <= 128, `${boxes.length} boxes`);
  assert.ok(Math.abs(mass / m.mass_kg - 1) < 0.005, `proxy ${mass} kg vs ${m.mass_kg} kg`);
  assert.ok(Math.hypot(c[0]! / mass, c[1]! / mass, c[2]! / mass) < 0.02, `proxy centre ${c.map(v => (v / mass).toFixed(4))}`);
});

test("sampled body: the per-cut-set caches answer what the grid sums do, for any density, height and cut set", () => {
  const g = galleon(), cuts = [breach()];
  // The O(grid) sums, written out here as the oracle (the cell occupancy ramp of massProperties / envelopeVolumeBelow).
  const n = g.cells, h = g.cell_m, o = g.offset_m, origin = g.gridOrigin_m;
  const brute = (y_m: number, cut: readonly SolidBoxCut[]) => {
    let v = 0;
    for (let k = 0; k < n[2]; k++) for (let j = 0; j < n[1]; j++) for (let x = 0; x < n[0]; x++) {
      const p = { x: origin[0] + (x + 0.5) * h - o.x, y: origin[1] + (j + 0.5) * h - o.y, z: origin[2] + (k + 0.5) * h - o.z };
      const below = Math.min(1, Math.max(0, (y_m - (p.y - 0.5 * h)) / h)); if (!below) continue;
      const d = g.envelopeDistance(p, cut); if (d < 0.5 * h) v += h ** 3 * Math.min(1, 0.5 - d / h) * below;
    }
    return v;
  };
  for (const cut of [[], cuts]) for (const y of [-0.3, 0.0374, 0.41, Infinity]) {
    const a = g.envelopeVolumeBelow(y, cut), b = brute(y, cut);
    assert.ok(Math.abs(a - b) <= 1e-9 * Math.max(1, b), `below ${y} (${cut.length} cuts): ${a} vs ${b}`);
  }
  for (const cut of [[], cuts, []]) {
    const unit = g.massProperties(1, cut), heavy = g.massProperties(261, cut), again = g.massProperties(261, cut);
    assert.deepEqual(again, heavy, "a repeated call answers the same");
    assert.ok(Math.abs(heavy.mass_kg - 261 * unit.mass_kg) <= 1e-9 * heavy.mass_kg && Math.abs(heavy.inertiaBody_kg_m2.y - 261 * unit.inertiaBody_kg_m2.y) <= 1e-9 * heavy.inertiaBody_kg_m2.y, "linear in density");
    heavy.centerOfMass_m.x += 1; // a caller's copy: mutating it leaves the cache alone
    assert.notEqual(g.massProperties(261, cut).centerOfMass_m.x, heavy.centerOfMass_m.x);
  }
  assert.ok(g.massProperties(1, cuts).mass_kg < g.massProperties(1).mass_kg, "the cut removes material");
});

test("sampled body: unknown assets, materials and malformed specs fail explicitly", () => {
  assert.throws(() => sampledBodyGeometry({ ...SPEC, asset: "no-such-asset" }), /not loaded/);
  assert.throws(() => sampledBodyGeometry({ ...SPEC, scale: 0.2 }), /not loaded/);
  assert.throws(() => sampledBodyGeometry({ ...SPEC, scale: -1 }), /scale/);
  assert.throws(() => sampledBodyGeometry({ ...SPEC, shell_m: 0 }), /shell/);
  assert.throws(() => new SampledBodyGeometry({ ...SPEC, exclude: ["velvet"] }, galleonVolume()), /no material velvet/);
  assert.throws(() => new SampledBodyGeometry({ ...SPEC, asset: "other" }, galleonVolume()), /the volume is sailing-galleon/);
  assert.throws(() => galleon().massProperties(1, [{ center_m: { x: 0, y: 0, z: 0 }, halfExtents_m: { x: 9, y: 9, z: 9 }, orientation: identity }]), /remove the whole body/);
});
