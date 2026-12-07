/**
 * The cloth's contact field of a sampled-volume body (contact-field.ts), CPU Float64 (the GPU twin's readback:
 * tests/cloth-contact-field-gpu.test.ts):
 * - exactness on the duck, the pole and the galleon (its baked field, at its own 10 mm cell): the spline's analytic gradient and Hessian against central differences of its
 *   value (and of its gradient), at points straddling cell faces too, and value, gradient and Hessian continuous across
 *   the faces (C2); the contact energy (kc/2) pen^2's analytic gradient -kc pen grad d against differences of the energy,
 *   and its exact Hessian kc (grad d grad d^T - pen Hess d) against differences of that gradient, with the size of the
 *   curvature term the solver's Gauss-Newton Hessian omits (kc pen |Hess d|, bounded by kc r |Hess d|);
 * - a true distance: |grad d| in the cloth's contact band against the fluid grid's (the old field) on the duck, the pole
 *   and the galleon, and the field's zero set the collision distance's;
 * - edits: a body-local cut stays analytic on top of the field (d = max(d, -d_box), applySolidBoxCuts): across a fresh
 *   cut the contact reads open, outside it nothing changes bit for bit, and the packed field (the cloth state's
 *   contents) is bit-identical with or without cuts, so a cut re-derives nothing; a scene carrying a cut duck saves,
 *   loads and undoes its contact exactly;
 * - explicit failures: an unknown kind, a contact radius past rMax, a slot without geometry, bad options.
 */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { gunzipSync } from 'node:zlib';
import { decodeMeshVolume } from '../core/imported-assets/mesh-volume';
import { cloneScene, defaultScene, validateScene, type RigidBodyDescription, type SceneDescription, type Vec3 } from '../core/model';
import { initializeRigidBody } from '../core/rigid-body';
import { registerSampledBodyGeometry, SampledBodyGeometry, sampledBodyGeometry, sampledBodySlot, type SampledBodySpec } from '../core/sampled-body';
import { applySolidBoxCuts, type SolidBoxCut } from '../core/solid-cuts';
import { loadDuckNetModels } from '../games/duck-net/verification/models';
import { RUBBER_DUCK } from '../games/duck-net/duck';
import { NET_POLE } from '../games/duck-net/net';
import { GALLEON } from '../games/broadside/ship';
import { clothBodyShape, clothStepFrames } from './coupling';
import { registerClothContactFieldBake } from './contact-field-bake';
import {
  buildClothContactField, clothContactField, clothContactFieldCellFactor, CLOTH_CONTACT_FIELD_RMAX_M, packClothContactFields, sampleClothContactField, type ClothContactField,
} from './contact-field';

const KC = 2.136e4, R = 0.002; // the net's contact stiffness and radius
loadDuckNetModels();
// The galleon and its baked field (contact-field-bake.ts: declared at its own 10 mm cell; the field is never built at load).
const galleonGeometry = registerSampledBodyGeometry(new SampledBodyGeometry(GALLEON.spec,
  decodeMeshVolume(gunzipSync(readFileSync(new URL('../../public/assets/galleons/sailing-galleon.fvx.gz', import.meta.url))), false)));
await registerClothContactFieldBake(galleonGeometry, gunzipSync(readFileSync(new URL('../../public/assets/galleons/sailing-galleon.cloth-field.bin.gz', import.meta.url))));
const galleon = () => galleonGeometry;

function rng(seed: number) {
  return () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
/** Points of the field's stored band with d in [lo, hi), uniform over the geometry's bounds padded by cover. */
function bandPoints(g: SampledBodyGeometry, f: ClothContactField, count: number, lo: number, hi: number, seed = 7): Vec3[] {
  const r = rng(seed), b = g.bounds, pad = f.cover_m, out: Vec3[] = [];
  for (let tries = 0; out.length < count && tries < 4000 * count; tries++) {
    const p = { x: b.min.x - pad + r() * (b.max.x - b.min.x + 2 * pad), y: b.min.y - pad + r() * (b.max.y - b.min.y + 2 * pad), z: b.min.z - pad + r() * (b.max.z - b.min.z + 2 * pad) };
    const s = sampleClothContactField(f, p);
    if (!s.bound && s.d >= lo && s.d < hi) out.push(p);
  }
  assert.equal(out.length, count, `${f.asset}: ${out.length} of ${count} points in [${lo}, ${hi})`);
  return out;
}
const add = (p: Vec3, a: number, e: number): Vec3 => ({ x: p.x + (a === 0 ? e : 0), y: p.y + (a === 1 ? e : 0), z: p.z + (a === 2 ? e : 0) });
const comp = (p: Vec3, a: number) => a === 0 ? p.x : a === 1 ? p.y : p.z;
/** Full symmetric 3x3 of a (xx, yy, zz, xy, yz, zx) Hessian. */
const full = (h: readonly number[]) => [[h[0]!, h[3]!, h[5]!], [h[3]!, h[1]!, h[4]!], [h[5]!, h[4]!, h[2]!]];
const frob = (m: number[][]) => Math.hypot(...m.flat());
const quantile = (xs: number[], q: number) => { const s = [...xs].sort((a, b) => a - b); return s[Math.floor(q * (s.length - 1))]!; };

// The galleon at its default cell factor (1: its own 10 mm cell, from its bake) as well.
for (const [name, geometry] of [['duck', () => sampledBodyGeometry(RUBBER_DUCK)], ['pole', () => sampledBodyGeometry(NET_POLE)], ['galleon', galleon]] as const) {
  test(`contact field (${name}): analytic gradient and Hessian match differences, across cell faces too, and are continuous there`, t => {
    const g = geometry(), f = clothContactField(g), h = f.cell_m, e = 1e-5 * h;
    const pts = bandPoints(g, f, 300, -R, f.rMax_m + h);
    // Half the points moved onto a cell face (each axis in turn), where the cubic pieces meet.
    const onFace = pts.map((p, i) => {
      if (i % 2) return p;
      const a = i % 3, o = f.origin_m[a]!, k = Math.round((comp(p, a) - o) / h);
      return add(p, a, o + k * h - comp(p, a));
    });
    let gradErr = 0, hessErr = 0, jumpD = 0, jumpG = 0, jumpH = 0, scaleH = 0, faces = 0;
    for (const [i, p] of onFace.entries()) {
      const s = sampleClothContactField(f, p);
      if (s.bound) continue;
      const H = full(s.hessian);
      scaleH = Math.max(scaleH, frob(H));
      for (let a = 0; a < 3; a++) {
        const sp = sampleClothContactField(f, add(p, a, e)), sm = sampleClothContactField(f, add(p, a, -e));
        if (sp.bound || sm.bound) continue;
        gradErr = Math.max(gradErr, Math.abs((sp.d - sm.d) / (2 * e) - s.gradient[a]!));
        // The gradient's difference over a tenth of e: on a face its truncation is e |third-derivative jump| / 2, which
        // the galleon's 20 mm cell (|D3| h^2 up to ~2) brings to 1e-5 per cell at e; the gradient's f64 rounding over 2e/10 stays ~1e-10.
        const eh = 0.1 * e, hp = sampleClothContactField(f, add(p, a, eh)), hm = sampleClothContactField(f, add(p, a, -eh));
        for (let b = 0; b < 3; b++) hessErr = Math.max(hessErr, Math.abs((hp.gradient[b]! - hm.gradient[b]!) / (2 * eh) - H[a]![b]!) * h);
      }
      if (i % 2 === 0) {
        // Either side of the face, 1e-9 cells apart: value, gradient and Hessian agree (C2; only the third derivative jumps).
        const a = i % 3, dl = 1e-9 * h, L = sampleClothContactField(f, add(p, a, -dl)), U = sampleClothContactField(f, add(p, a, dl));
        if (L.bound || U.bound) continue;
        faces++;
        jumpD = Math.max(jumpD, Math.abs(U.d - L.d) / h);
        jumpG = Math.max(jumpG, Math.hypot(...U.gradient.map((v, k) => v - L.gradient[k]!)));
        jumpH = Math.max(jumpH, frob(full(U.hessian).map((r, x) => r.map((v, y) => v - full(L.hessian)[x]![y]!))) * h);
      }
    }
    t.diagnostic(`${name}: cell ${(1e3 * h).toFixed(2)} mm; max |grad - FD| ${gradErr.toExponential(2)}; max |Hess - FD| h ${hessErr.toExponential(2)}; `
      + `over ${faces} faces jumps: d/h ${jumpD.toExponential(2)}, grad ${jumpG.toExponential(2)}, Hess h ${jumpH.toExponential(2)} (|Hess| h up to ${(scaleH * h).toFixed(3)})`);
    assert.ok(faces > 100, `${faces} face points`);
    assert.ok(gradErr < 1e-6, `gradient against differences: ${gradErr}`);
    assert.ok(hessErr < 1e-5, `Hessian against differences of the gradient: ${hessErr} (per cell)`);
    assert.ok(jumpD < 1e-8 && jumpG < 1e-6 && jumpH < 1e-5, `continuous across faces: ${jumpD}, ${jumpG}, ${jumpH}`);
  });

  test(`contact field (${name}): the contact energy's gradient and exact Hessian match differences; the omitted curvature term is bounded`, t => {
    const g = geometry(), f = clothContactField(g), e = 1e-5 * f.cell_m;
    const energy = (p: Vec3) => { const s = sampleClothContactField(f, p), pen = R - s.d; return pen > 0 ? 0.5 * KC * pen * pen : 0; };
    const force = (p: Vec3) => { const s = sampleClothContactField(f, p), pen = R - s.d; return s.gradient.map(v => pen > 0 ? -KC * pen * v : 0); };
    let gradRel = 0, exactRel = 0, ratio: number[] = [], omitted = 0, bound = 0;
    // Penetrating points (0 < pen <= r + 1 mm: d in [-1 mm, r)), kept off the kink at pen = 0 by e.
    for (const p of bandPoints(g, f, 300, -0.001, R - 4 * e, 11)) {
      const s = sampleClothContactField(f, p), pen = R - s.d, gd = s.gradient, Hd = full(s.hessian);
      const grad = force(p), exact = [0, 1, 2].map(a => [0, 1, 2].map(b => KC * (gd[a]! * gd[b]! - pen * Hd[a]![b]!)));
      const gn = [0, 1, 2].map(a => [0, 1, 2].map(b => KC * gd[a]! * gd[b]!));
      const fdGrad = [0, 1, 2].map(a => (energy(add(p, a, e)) - energy(add(p, a, -e))) / (2 * e));
      const fdHess = [0, 1, 2].map(a => { const up = force(add(p, a, e)), dn = force(add(p, a, -e)); return [0, 1, 2].map(b => (up[b]! - dn[b]!) / (2 * e)); });
      gradRel = Math.max(gradRel, Math.hypot(...fdGrad.map((v, a) => v - grad[a]!)) / Math.max(Math.hypot(...grad), 1e-12));
      exactRel = Math.max(exactRel, frob(fdHess.map((r, a) => r.map((v, b) => v - exact[a]![b]!))) / frob(exact));
      const gap = frob(exact.map((r, a) => r.map((v, b) => v - gn[a]![b]!)));
      ratio.push(gap / frob(gn)); omitted = Math.max(omitted, gap); bound = Math.max(bound, KC * (R + 0.001) * frob(Hd));
    }
    t.diagnostic(`${name}: energy gradient rel err ${gradRel.toExponential(2)}; exact Hessian rel err ${exactRel.toExponential(2)}; `
      + `omitted kc pen |Hess d| / |GN|: p50 ${quantile(ratio, 0.5).toFixed(4)} p99 ${quantile(ratio, 0.99).toFixed(4)} max ${Math.max(...ratio).toFixed(4)} (max ${omitted.toFixed(1)} N/m)`);
    assert.ok(gradRel < 1e-5, `energy gradient: ${gradRel}`);
    assert.ok(exactRel < 1e-4, `exact Hessian: ${exactRel}`);
    assert.ok(omitted <= bound, 'the omitted term is kc pen |Hess d| <= kc (r + depth) |Hess d|');
  });
}

test('contact field: |grad d| is one in the contact band (the fluid grid read 0.4-0.9) on the duck, the pole and the galleon; its zero set is the collision distance\'s', t => {
  for (const [name, g] of [['duck', sampledBodyGeometry(RUBBER_DUCK)], ['pole', sampledBodyGeometry(NET_POLE)], ['galleon', galleon()]] as const) {
    const f = clothContactField(g), now: number[] = [], resolved: number[] = [], old: number[] = [];
    let zeroErr = 0;
    for (const p of bandPoints(g, f, name === 'galleon' ? 600 : 1500, 0, R, 23)) {
      const s = sampleClothContactField(f, p), l = Math.hypot(...s.gradient);
      now.push(l);
      const e = 1e-5, fd = (a: number) => (g.fluidDistance(add(p, a, e)) - g.fluidDistance(add(p, a, -e))) / (2 * e);
      old.push(Math.hypot(fd(0), fd(1), fd(2)));
      // Points where the collision distance itself is smooth at the field's cell (its central difference over a
      // quarter cell has unit length): no medial axis within a quarter cell, which a C2 spline of that cell cannot follow.
      const q = 0.25 * f.cell_m, dq = (a: number) => (g.distance(add(p, a, q)) - g.distance(add(p, a, -q))) / (2 * q);
      if (Math.hypot(dq(0), dq(1), dq(2)) >= 0.9) resolved.push(l);
    }
    // Where the collision distance crosses zero, the field reads within a fraction of its cell of zero.
    for (const p of bandPoints(g, f, name === 'galleon' ? 100 : 200, -0.25 * f.cell_m, 0.25 * f.cell_m, 29)) {
      const s = sampleClothContactField(f, p), d = g.distance(p);
      if (Math.abs(d) < 0.05 * f.cell_m) zeroErr = Math.max(zeroErr, Math.abs(s.d - d) / f.cell_m);
    }
    const q = (xs: number[]) => [0.01, 0.1, 0.5, 0.9, 0.99].map(v => quantile(xs, v).toFixed(3)).join('/');
    const factor = clothContactFieldCellFactor(g);
    t.diagnostic(`${name} (cell ${(1e3 * f.cell_m).toFixed(1)} mm, factor ${factor}, ${(f.coefficients.byteLength / 1e6).toFixed(2)} MB, ${(f.build.ms / 1e3).toFixed(2)} s): |grad d| over d in [0, r) p1/p10/p50/p90/p99 `
      + `new ${q(now)} (${resolved.length} of ${now.length} off a quarter cell of the medial axis: ${q(resolved)}) old ${q(old)}; |field - distance| at its zeros ${zeroErr.toFixed(3)} cells`);
    assert.ok(quantile(resolved, 0.1) > 0.9 && quantile(now, 0.5) > 0.97 && quantile(now, 0.5) < 1.03 && quantile(now, 0.9) < 1.06, `${name}: new |grad d| ${q(now)}, resolved ${q(resolved)}`);
    // Over every band point, at the asset's own cell (the galleon's baked 10 mm included).
    assert.equal(factor, 1, `${name}: the asset's own cell`);
    assert.ok(quantile(now, 0.1) > 0.9, `${name}: new |grad d| p10 over all band points ${q(now)}`);
    assert.ok(quantile(old, 0.5) < 0.9, `${name}: the fluid grid's |grad d| is below one (${q(old)}): the reason for the field`);
    assert.ok(zeroErr < 0.5, `${name}: zero set ${zeroErr} cells off`);
  }
});

test('contact field: the cell factor is the asset\'s own for the duck and the pole (load budget) and the galleon (its bake)', () => {
  assert.equal(clothContactFieldCellFactor(sampledBodyGeometry(RUBBER_DUCK)), 1);
  assert.equal(clothContactFieldCellFactor(sampledBodyGeometry(NET_POLE)), 1);
  assert.equal(clothContactFieldCellFactor(galleon()), 1);
  assert.equal(clothContactField(galleon()).cell_m, galleon().assetBricks.cell * GALLEON.spec.scale);
});

const identity = { x: 0, y: 0, z: 0, w: 1 }, zero = { x: 0, y: 0, z: 0 };
const duckBody = (cuts: SolidBoxCut[] = []): RigidBodyDescription => ({ id: 'duck', name: 'Duck', shape: 'sampled-volume', sampledVolume: RUBBER_DUCK, motion: 'dynamic',
  dimensions_m: { x: 1, y: 1, z: 1 }, density_kg_m3: 300, position_m: { x: 0, y: 1, z: 0 }, orientation: identity, linearVelocity_m_s: zero, angularVelocity_rad_s: zero,
  restitution: 0, friction: 0.3, ...(cuts.length ? { cuts } : {}) });
/** A 2 cm cube cut into the duck's side at its widest (body +x), through the wall. */
function duckBreach(): SolidBoxCut {
  const g = sampledBodyGeometry(RUBBER_DUCK), c = { x: 0.5 * (g.bounds.min.x + g.bounds.max.x), y: 0.5 * (g.bounds.min.y + g.bounds.max.y), z: 0.5 * (g.bounds.min.z + g.bounds.max.z) };
  let x = c.x; while (g.distance({ ...c, x }) < 0 && x < g.bounds.max.x) x += 1e-4;
  return { center_m: { ...c, x }, halfExtents_m: { x: 0.01, y: 0.01, z: 0.01 }, orientation: identity };
}
const boxDistance = (cut: SolidBoxCut, p: Vec3) => Math.max(Math.abs(p.x - cut.center_m.x) - cut.halfExtents_m.x, Math.abs(p.y - cut.center_m.y) - cut.halfExtents_m.y, Math.abs(p.z - cut.center_m.z) - cut.halfExtents_m.z);

test('contact field: a cut stays analytic on top of it; across a fresh cut the contact reads open, outside it nothing changes, and the packed field is bit-identical', t => {
  const g = sampledBodyGeometry(RUBBER_DUCK), slot = sampledBodySlot(RUBBER_DUCK), f = clothContactField(g), cut = duckBreach();
  const before = packClothContactFields([slot], R).data.slice();
  // The contact distance the GPU composes (external-wgsl.ts extFrameShape): the field, then max(d, -d_box) per cut.
  const contact = (p: Vec3, cuts: SolidBoxCut[]) => applySolidBoxCuts(sampleClothContactField(f, p).d, cuts, p);
  const r = rng(31);
  let opened = 0, kept = 0, wall = 0;
  for (let i = 0; i < 20000; i++) {
    const p = { x: cut.center_m.x + (r() - 0.5) * 0.04, y: cut.center_m.y + (r() - 0.5) * 0.04, z: cut.center_m.z + (r() - 0.5) * 0.04 };
    const intact = contact(p, []), cutd = contact(p, [cut]), box = boxDistance(cut, p);
    if (box < -R) { assert.ok(cutd >= -box - 1e-12 && cutd > R, `in the cut ${JSON.stringify(p)} reads ${cutd}`); opened++; if (intact < R) wall++; }
    if (box > Math.max(0, -intact)) { assert.equal(cutd, intact, `outside the cut ${JSON.stringify(p)}`); kept++; }
  }
  t.diagnostic(`${opened} points inside the cut read open (${wall} of them in contact with the intact wall), ${kept} outside it unchanged bit for bit`);
  assert.ok(opened > 500 && wall > 50 && kept > 5000, `${opened} ${wall} ${kept}`);
  // The step frame carries the cut list; the field it reads is the same bytes as before (nothing re-derived).
  const body = initializeRigidBody(duckBody([cut, { ...cut, center_m: { ...cut.center_m, y: cut.center_m.y + 0.015 } }, { ...cut, center_m: { ...cut.center_m, z: cut.center_m.z - 0.015 } }]));
  const frame = clothStepFrames({ bodies: [], vertices: [], fluid: false }, [body], 1 / 60).frames[0]!;
  assert.equal(frame.cuts?.length, 3, 'three cuts in one tick reach the frame');
  assert.deepEqual(frame.shape, clothBodyShape(duckBody()), 'the same shape and slot');
  const after = packClothContactFields([slot], R).data;
  assert.equal(Buffer.compare(Buffer.from(before.buffer), Buffer.from(after.buffer)), 0, 'the packed field is bit-identical after the cuts');
});

test('contact field: a scene with a cut duck saves, loads and undoes its contact exactly', () => {
  const g = sampledBodyGeometry(RUBBER_DUCK), f = clothContactField(g), scene: SceneDescription = cloneScene(defaultScene), cut = duckBreach();
  scene.rigidBodies = [duckBody()];
  assert.deepEqual(validateScene(scene), []);
  const framesOf = (s: SceneDescription) => clothStepFrames({ bodies: [], vertices: [], fluid: false }, s.rigidBodies.map(b => initializeRigidBody(b)), 1 / 60).frames;
  const contactOf = (s: SceneDescription) => {
    const fr = framesOf(s)[0]!, cuts = [...(fr.cuts ?? [])], r = rng(5), out: number[] = [];
    for (let i = 0; i < 2000; i++) { const p = { x: cut.center_m.x + (r() - 0.5) * 0.03, y: cut.center_m.y + (r() - 0.5) * 0.03, z: cut.center_m.z + (r() - 0.5) * 0.03 }; out.push(applySolidBoxCuts(sampleClothContactField(f, p).d, cuts, p)); }
    return out;
  };
  const intact = contactOf(scene);
  const edited = cloneScene(scene); edited.rigidBodies[0] = duckBody([cut]);
  assert.deepEqual(validateScene(edited), []);
  const reloaded = JSON.parse(JSON.stringify(edited)) as SceneDescription;
  assert.deepEqual(framesOf(reloaded), framesOf(edited), 'the loaded scene gives the same frames, cuts included');
  const cutContact = contactOf(reloaded);
  assert.deepEqual(cutContact, contactOf(edited));
  assert.notDeepEqual(cutContact, intact, 'the cut changes the contact');
  const undone = cloneScene(reloaded); undone.rigidBodies[0] = { ...undone.rigidBodies[0]!, cuts: reloaded.rigidBodies[0]!.cuts!.slice(0, -1) };
  assert.deepEqual(contactOf(undone), intact, 'undo restores the contact exactly');
});

test('contact field: unknown kinds, radii past rMax, slots without geometry and bad options fail explicitly', () => {
  const slot = sampledBodySlot(RUBBER_DUCK), g = sampledBodyGeometry(RUBBER_DUCK);
  assert.throws(() => buildClothContactField({ spec: { asset: 'voxel-blob' } } as never), /unsupported body kind 'voxel-blob'/);
  assert.throws(() => clothContactField(new Map() as never), /unsupported body kind Map/);
  assert.throws(() => packClothContactFields([slot], CLOTH_CONTACT_FIELD_RMAX_M * 1.5), /exceeds the contact field of brook-rubber-duck .* raise CLOTH_CONTACT_FIELD_RMAX_M/);
  assert.throws(() => packClothContactFields([1e6], R), /slot 1000000 has no registered geometry/);
  assert.throws(() => packClothContactFields([-1], R), /not a geometry slot/);
  assert.throws(() => buildClothContactField(g, { cellFactor: 1.5 }), /cellFactor/);
  assert.throws(() => buildClothContactField(g, { rMax_m: 0 }), /rMax_m/);
  assert.throws(() => clothBodyShape({ ...duckBody(), shape: 'voxel-blob' as never }), /not supported/);
  // A spec without its loaded geometry has no field either (the body fails before the cloth packs it).
  const unloaded: SampledBodySpec = { ...RUBBER_DUCK, scale: 3 };
  assert.throws(() => clothBodyShape({ ...duckBody(), sampledVolume: unloaded }), /is not loaded/);
});
