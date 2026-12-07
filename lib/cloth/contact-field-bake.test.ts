/**
 * Baked cloth contact fields (contact-field-bake.ts), CPU:
 * - the shipped galleon bake is buildClothContactField's output bit for bit (the regression that catches a build change
 *   without a rebake), built from the geometry the loader registers (its inputs hash with and without the surface
 *   mapping attached), and is what the load installs: one fetch per realm, then the cache;
 * - a declared field never builds at load: asked for before its bake has loaded it fails; a stale, foreign or unknown
 *   bake fails explicitly (another file, another format version, another build version, other geometry: a galleon
 *   with other ballast, an undeclared body), and a failed load keeps failing;
 * - save, load and undo of a cut galleon leave the baked field untouched (cuts are analytic on top of it).
 */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { gunzipSync } from 'node:zlib';
import { decodeMeshVolume } from '../core/imported-assets/mesh-volume';
import { fetchMeshVolume } from '../core/imported-assets/mesh-volume-loader';
import { meshAssetUrl } from '../core/imported-assets/asset-library';
import { sha256 } from '../core/imported-assets/surface-mapping';
import { cloneScene, defaultScene, validateScene, type RigidBodyDescription, type SceneDescription } from '../core/model';
import { initializeRigidBody } from '../core/rigid-body';
import { registerSampledBodyGeometry, SampledBodyGeometry, sampledBodyGeometry, sampledBodySlot, type SampledBodySpec } from '../core/sampled-body';
import { applySolidBoxCuts } from '../core/solid-cuts';
import { GALLEON } from '../games/broadside/ship';
import { RUBBER_DUCK } from '../games/duck-net/duck';
import { loadDuckNetModels } from '../games/duck-net/verification/models';
import { clothStepFrames } from './coupling';
import {
  buildClothContactField, clothContactField, clothContactFieldBake, clothContactFieldLoaded, packClothContactFields, sampleClothContactField,
} from './contact-field';
import {
  clothContactFieldInputsSha256, decodeClothContactFieldBake, encodeClothContactFieldBake, ensureClothContactFieldBakes, registerClothContactFieldBake,
} from './contact-field-bake';

const root = new URL('../../', import.meta.url);
const file = (url: string) => readFileSync(new URL(`public${url}`, root));
/** The dev server's "/assets/..." from public/, counting requests. */
let requests = 0;
const fileFetch = (async (url: string) => { requests++; return new Response(file(url)); }) as unknown as typeof fetch;
const missing = (async () => new Response(null, { status: 404 })) as unknown as typeof fetch;

const galleon = registerSampledBodyGeometry(new SampledBodyGeometry(GALLEON.spec, decodeMeshVolume(gunzipSync(file(meshAssetUrl(GALLEON.spec.asset))), false)));
const declared = clothContactFieldBake(galleon)!;
const options = { rMax_m: declared.rMax_m, cellFactor: declared.cellFactor };
const bytes = new Uint8Array(gunzipSync(file(declared.url)));

test('the galleon bake is the runtime build bit for bit, from the geometry the loader registers, and loads once', async t => {
  assert.ok(declared, 'the galleon declares a bake');
  assert.equal(declared.cellFactor, 1, 'at its own 10 mm cell');
  const { header, field } = decodeClothContactFieldBake(bytes);
  const built = buildClothContactField(galleon, options);
  for (const k of ['asset', 'cell_m', 'rMax_m', 'cover_m', 'store_m', 'origin_m', 'bricks'] as const) assert.deepEqual(field[k], built[k], k);
  const { ms: _bakeMs, ...bakeStats } = field.build, { ms: _buildMs, ...buildStats } = built.build;
  assert.deepEqual(bakeStats, buildStats, 'the same build');
  assert.equal(Buffer.compare(Buffer.from(field.index.buffer, field.index.byteOffset, field.index.byteLength), Buffer.from(built.index.buffer)), 0, 'brick index bit for bit');
  assert.equal(Buffer.compare(Buffer.from(field.coefficients.buffer, field.coefficients.byteOffset, field.coefficients.byteLength), Buffer.from(built.coefficients.buffer)), 0, 'coefficients bit for bit');
  // The loader's geometry (sampled-body-loader.ts: fetchMeshVolume, its surface mapping attached) reads the same inputs.
  const loaded = new SampledBodyGeometry(GALLEON.spec, await fetchMeshVolume(meshAssetUrl(GALLEON.spec.asset), fileFetch));
  assert.equal(await clothContactFieldInputsSha256(loaded, options), header.inputsSha256, "the loader's geometry");
  assert.equal(await clothContactFieldInputsSha256(galleon, options), header.inputsSha256, 'the decoded geometry');
  // The load: not ready before, one fetch, then the cache (and the field the solver packs).
  const slot = sampledBodySlot(GALLEON.spec);
  assert.equal(clothContactFieldLoaded(galleon, options), false);
  assert.throws(() => packClothContactFields([slot], 0.002), /baked field \(\/assets\/galleons\/sailing-galleon\.cloth-field\.bin\.gz\) has not loaded/);
  requests = 0;
  const t0 = performance.now();
  await ensureClothContactFieldBakes([slot, slot], fileFetch);
  const ms = performance.now() - t0;
  assert.equal(requests, 1);
  await ensureClothContactFieldBakes([slot], fileFetch);
  assert.equal(requests, 1, 'loaded once');
  const installed = clothContactField(galleon);
  assert.equal(Buffer.compare(Buffer.from(installed.coefficients.buffer, installed.coefficients.byteOffset, installed.coefficients.byteLength), Buffer.from(built.coefficients.buffer)), 0);
  assert.equal(packClothContactFields([slot], 0.002).fields.get(slot), installed);
  t.diagnostic(`bake ${(bytes.byteLength / 1e6).toFixed(2)} MB raw, ${(file(declared.url).byteLength / 1e6).toFixed(2)} MB gzipped; load (read, gunzip, two SHA-256, decode) ${ms.toFixed(0)} ms against a ${(built.build.ms / 1e3).toFixed(2)} s build`);
});

test('a declared field never builds at load; stale, foreign and unknown bakes fail explicitly', async () => {
  // A galleon with other ballast: the same declaration (asset, scale, shell), other geometry (its offset and spec).
  const ballasted: SampledBodySpec = { ...GALLEON.spec, ballast: { below_m: -2.5, factor: 1 } };
  const other = registerSampledBodyGeometry(new SampledBodyGeometry(ballasted, decodeMeshVolume(gunzipSync(file(meshAssetUrl(GALLEON.spec.asset))), false)));
  assert.equal(clothContactFieldBake(other), declared);
  assert.throws(() => clothContactField(other), /baked field .* has not loaded/);
  await assert.rejects(registerClothContactFieldBake(other, bytes), /built from other geometry than the loaded sailing-galleon/);
  // A failed load keeps failing (as a sampled body's own load).
  const slot = sampledBodySlot(ballasted);
  await assert.rejects(ensureClothContactFieldBakes([slot], missing), /cloth-field\.bin\.gz: HTTP 404/);
  await assert.rejects(ensureClothContactFieldBakes([slot], fileFetch), /HTTP 404/);
  // Another file; an undeclared body.
  const tampered = bytes.slice(); tampered[tampered.length - 1]! ^= 1;
  await assert.rejects(registerClothContactFieldBake(galleon, tampered), /SHA-256 is not the declared one/);
  loadDuckNetModels();
  await assert.rejects(registerClothContactFieldBake(sampledBodyGeometry(RUBBER_DUCK), bytes), /none is declared for brook-rubber-duck/);
  // Unknown formats.
  const bad = bytes.slice(); bad[0] = 0x58;
  assert.throws(() => decodeClothContactFieldBake(bad), /unknown file \(bad magic\)/);
  assert.throws(() => decodeClothContactFieldBake(bytes.subarray(0, bytes.byteLength - 4)), /payload length/);
  const { header, field } = decodeClothContactFieldBake(bytes);
  const reheader = (h: object) => {
    const text = new TextEncoder().encode(JSON.stringify(h).padEnd(Math.ceil(JSON.stringify(h).length / 4) * 4)), payload = bytes.subarray(8 + new DataView(bytes.buffer).getUint32(4, true));
    const out = new Uint8Array(8 + text.byteLength + payload.byteLength); out.set(bytes.subarray(0, 4)); new DataView(out.buffer).setUint32(4, text.byteLength, true); out.set(text, 8); out.set(payload, 8 + text.byteLength);
    return out;
  };
  assert.throws(() => decodeClothContactFieldBake(reheader({ ...header, version: 2 })), /unknown version 2/);
  assert.throws(() => decodeClothContactFieldBake(reheader({ ...header, bricks: [1, 1, 1] })), /payload length/);
  // A bake from another build version or for other inputs, under a declaration that names it (its own SHA-256).
  const swap = async (b: Uint8Array, run: () => Promise<unknown>) => {
    const d = declared as { sha256: string }, keep = d.sha256;
    d.sha256 = await sha256(b);
    try { await run(); } finally { d.sha256 = keep; }
  };
  const fresh = new SampledBodyGeometry(GALLEON.spec, decodeMeshVolume(gunzipSync(file(meshAssetUrl(GALLEON.spec.asset))), false));
  const older = reheader({ ...header, buildVersion: header.buildVersion + 1 });
  await swap(older, () => assert.rejects(registerClothContactFieldBake(fresh, older), /built by field build 2, this is 1/));
  const foreign = encodeClothContactFieldBake(field, fresh, options, '0'.repeat(64));
  await swap(foreign, () => assert.rejects(registerClothContactFieldBake(fresh, foreign), /built from other geometry/));
  const coarse = reheader({ ...header, cellFactor: 2 });
  await swap(coarse, () => assert.rejects(registerClothContactFieldBake(fresh, coarse), /not its declaration/));
});

test('save, load and undo of a cut galleon leave its baked field untouched', async () => {
  await registerClothContactFieldBake(galleon, bytes);
  const f = clothContactField(galleon), slot = sampledBodySlot(GALLEON.spec), packed = packClothContactFields([slot], 0.002).data.slice();
  const identity = { x: 0, y: 0, z: 0, w: 1 }, zero = { x: 0, y: 0, z: 0 }, b = galleon.bounds;
  const cut = { center_m: { x: b.max.x, y: 0.5 * (b.min.y + b.max.y), z: 0 }, halfExtents_m: { x: 0.3, y: 0.3, z: 0.3 }, orientation: identity };
  const body = (cuts: typeof cut[] = []): RigidBodyDescription => ({ id: 'galleon', name: 'Galleon', shape: 'sampled-volume', sampledVolume: GALLEON.spec, motion: 'dynamic',
    dimensions_m: { x: 1, y: 1, z: 1 }, density_kg_m3: GALLEON.density_kg_m3, position_m: { x: 0, y: 1, z: 0 }, orientation: identity, linearVelocity_m_s: zero, angularVelocity_rad_s: zero,
    restitution: 0, friction: 0.3, ...(cuts.length ? { cuts } : {}) });
  const scene: SceneDescription = cloneScene(defaultScene);
  scene.rigidBodies = [body()];
  assert.deepEqual(validateScene(scene), []);
  const contactOf = (s: SceneDescription) => {
    const fr = clothStepFrames({ bodies: [], vertices: [], fluid: false }, s.rigidBodies.map(x => initializeRigidBody(x)), 1 / 60).frames[0]!, cuts = [...(fr.cuts ?? [])], out: number[] = [];
    for (let i = 0; i < 400; i++) { const p = { x: cut.center_m.x - 0.3 + 0.6 * ((i * 37) % 400) / 400, y: cut.center_m.y - 0.3 + 0.6 * ((i * 91) % 400) / 400, z: -0.3 + 0.6 * i / 400 }; out.push(applySolidBoxCuts(sampleClothContactField(f, p).d, cuts, p)); }
    return out;
  };
  const intact = contactOf(scene), edited = cloneScene(scene); edited.rigidBodies[0] = body([cut]);
  const reloaded = JSON.parse(JSON.stringify(edited)) as SceneDescription;
  assert.ok(!JSON.stringify(reloaded).includes('coefficients'), 'the scene carries no field');
  assert.deepEqual(contactOf(reloaded), contactOf(edited));
  assert.notDeepEqual(contactOf(reloaded), intact, 'the cut opens the contact');
  const undone = cloneScene(reloaded); undone.rigidBodies[0] = body();
  assert.deepEqual(contactOf(undone), intact, 'undo restores it exactly');
  assert.equal(clothContactField(galleon), f, 'the same baked field throughout');
  assert.equal(Buffer.compare(Buffer.from(packed.buffer), Buffer.from(packClothContactFields([slot], 0.002).data.buffer)), 0, 'packed bit for bit');
});
