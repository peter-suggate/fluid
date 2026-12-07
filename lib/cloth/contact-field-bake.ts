/**
 * Baked cloth contact fields: a sampled body's field (contact-field.ts) built ahead of time and shipped as a derived
 * file beside its voxel bake, so a body too large to build at load (the galleon: 3.5 s at its own 10 mm cell) costs a
 * fetch and two hashes instead.
 *
 * The file is buildClothContactField's output, bit for bit: "FCF1", a little-endian u32 header length, the JSON header
 * (space-padded to 4 bytes), then the brick index (Int32, x fastest) and the stored bricks' coefficients (Float32,
 * 512 a brick). tools/cloth/bake-contact-field.mts writes it and records its SHA-256 in contact-field-bakes.json.
 *
 * What a load checks (registerClothContactFieldBake), each failing explicitly:
 * - the file's SHA-256 is the declared one (a stale or foreign file);
 * - its magic, version and layout are this format's (an unknown bake);
 * - it was built for the declared asset, scale, shell, rMax and cell factor by this build version
 *   (CLOTH_CONTACT_FIELD_BUILD_VERSION: a bake from an older build);
 * - the SHA-256 of everything the build reads from the loaded geometry (clothContactFieldInputsSha256: the asset's
 *   bricks and nodes, the envelope grid, the spec and the body offset) is the one it was built from (a re-baked asset
 *   or a changed envelope derivation).
 * Cuts stay analytic on top of the field (external-wgsl.ts), so a baked field stays exact after any edit, and save,
 * load and undo never touch it.
 */
import { SampledBodyGeometry, sampledBodySlots } from '../core/sampled-body';
import { sha256 } from '../core/imported-assets/surface-mapping';
import {
  clothContactFieldBake, clothContactFieldLoaded, installClothContactFieldBake, CLOTH_CONTACT_FIELD_BUILD_VERSION,
  type ClothContactField, type ClothContactFieldOptions,
} from './contact-field';

const MAGIC = 'FCF1', FORMAT_VERSION = 1, BN = 512;

export interface ClothContactFieldBakeHeader {
  readonly version: 1; readonly buildVersion: number;
  readonly asset: string; readonly scale: number; readonly shell_m: number; readonly rMax_m: number; readonly cellFactor: number;
  /** clothContactFieldInputsSha256 of the geometry the field was built from. */
  readonly inputsSha256: string;
  readonly cell_m: number; readonly cover_m: number; readonly store_m: number;
  readonly origin_m: readonly [number, number, number]; readonly bricks: readonly [number, number, number];
  readonly storedBricks: number;
  readonly build: ClothContactField['build'];
}

/** The bytes buildClothContactField reads from `geometry` for `options`, in one canonical order. */
function inputBytes(geometry: SampledBodyGeometry, options: Required<ClothContactFieldOptions>): Uint8Array<ArrayBuffer> {
  const a = geometry.assetBricks, env = geometry.envelopeCells;
  const head = new TextEncoder().encode(JSON.stringify({
    buildVersion: CLOTH_CONTACT_FIELD_BUILD_VERSION, spec: geometry.spec, options, offset_m: geometry.offset_m,
    asset: { dims: a.dims, origin: a.origin, cell: a.cell, band: a.band, bricks: a.nodes.length },
    envelope: { cells: geometry.cells, cell_m: geometry.cell_m, origin: geometry.gridOrigin_m },
  }));
  const parts: Uint8Array[] = [head, new Uint8Array(a.index.buffer, a.index.byteOffset, a.index.byteLength),
    ...a.nodes.map(n => new Uint8Array(n.buffer, n.byteOffset, n.byteLength)), new Uint8Array(env.buffer, env.byteOffset, env.byteLength)];
  const out = new Uint8Array(parts.reduce((s, p) => s + p.byteLength, 0));
  let at = 0;
  for (const p of parts) { out.set(p, at); at += p.byteLength; }
  return out;
}
/** SHA-256 of everything the build reads from the geometry (its asset bricks and nodes, envelope grid, spec, offset). */
export function clothContactFieldInputsSha256(geometry: SampledBodyGeometry, options: Required<ClothContactFieldOptions>): Promise<string> {
  return sha256(inputBytes(geometry, options));
}

/** A field as a bake file (tools/cloth/bake-contact-field.mts). */
export function encodeClothContactFieldBake(field: ClothContactField, geometry: SampledBodyGeometry, options: Required<ClothContactFieldOptions>, inputsSha256: string): Uint8Array<ArrayBuffer> {
  if (field.asset !== geometry.spec.asset) throw new Error(`Cloth contact field bake: field of ${field.asset} for geometry ${geometry.spec.asset}`);
  const header: ClothContactFieldBakeHeader = {
    version: FORMAT_VERSION, buildVersion: CLOTH_CONTACT_FIELD_BUILD_VERSION, asset: field.asset, scale: geometry.spec.scale, shell_m: geometry.spec.shell_m,
    rMax_m: options.rMax_m, cellFactor: options.cellFactor, inputsSha256, cell_m: field.cell_m, cover_m: field.cover_m, store_m: field.store_m,
    origin_m: field.origin_m, bricks: field.bricks, storedBricks: field.coefficients.length / BN, build: field.build,
  };
  let json = JSON.stringify(header);
  json += ' '.repeat((4 - (new TextEncoder().encode(json).byteLength % 4)) % 4);
  const text = new TextEncoder().encode(json), offset = 8 + text.byteLength;
  const out = new Uint8Array(offset + field.index.byteLength + field.coefficients.byteLength);
  out.set(new TextEncoder().encode(MAGIC), 0);
  new DataView(out.buffer).setUint32(4, text.byteLength, true);
  out.set(text, 8);
  out.set(new Uint8Array(field.index.buffer, field.index.byteOffset, field.index.byteLength), offset);
  out.set(new Uint8Array(field.coefficients.buffer, field.coefficients.byteOffset, field.coefficients.byteLength), offset + field.index.byteLength);
  return out;
}

/** A bake file's header and field; anything not this format's fails. */
export function decodeClothContactFieldBake(bytes: Uint8Array): { header: ClothContactFieldBakeHeader; field: ClothContactField } {
  if (bytes.byteLength < 8 || new TextDecoder().decode(bytes.subarray(0, 4)) !== MAGIC) throw new Error('Cloth contact field bake: unknown file (bad magic)');
  const length = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(4, true);
  if (length % 4 || 8 + length > bytes.byteLength) throw new Error('Cloth contact field bake: truncated header');
  let h: ClothContactFieldBakeHeader;
  try { h = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + length))) as ClothContactFieldBakeHeader; }
  catch { throw new Error('Cloth contact field bake: unreadable header'); }
  const num = (v: unknown) => typeof v === 'number' && Number.isFinite(v), int = (v: unknown) => Number.isSafeInteger(v) && (v as number) >= 0;
  const v3 = (v: unknown, ok: (x: unknown) => boolean) => Array.isArray(v) && v.length === 3 && v.every(ok);
  if (!h || h.version !== FORMAT_VERSION) throw new Error(`Cloth contact field bake: unknown version ${String(h?.version)}`);
  if (typeof h.asset !== 'string' || !num(h.scale) || !num(h.shell_m) || !num(h.rMax_m) || !int(h.cellFactor) || !int(h.buildVersion)
    || typeof h.inputsSha256 !== 'string' || !/^[0-9a-f]{64}$/.test(h.inputsSha256) || !num(h.cell_m) || !num(h.cover_m) || !num(h.store_m)
    || !v3(h.origin_m, num) || !v3(h.bricks, int) || !int(h.storedBricks) || typeof h.build !== 'object' || !h.build) throw new Error('Cloth contact field bake: invalid header');
  const nBricks = h.bricks[0] * h.bricks[1] * h.bricks[2], offset = 8 + length;
  if (bytes.byteLength !== offset + 4 * nBricks + 4 * BN * h.storedBricks) throw new Error('Cloth contact field bake: payload length does not match its header');
  const payload = new Uint8Array(bytes.subarray(offset)); // a copy: a Node Buffer's slice is a view into a shared pool
  const index = new Int32Array(payload.buffer, 0, nBricks), coefficients = new Float32Array(payload.buffer, 4 * nBricks, BN * h.storedBricks);
  for (const b of index) if (!(b >= -2 && b < h.storedBricks)) throw new Error('Cloth contact field bake: brick index out of range');
  const field: ClothContactField = {
    asset: h.asset, cell_m: h.cell_m, rMax_m: h.rMax_m, cover_m: h.cover_m, store_m: h.store_m,
    origin_m: [...h.origin_m] as [number, number, number], bricks: [...h.bricks] as [number, number, number], index, coefficients, build: h.build,
  };
  return { header: h, field };
}

/** Verify a bake file against the geometry's declaration and its own inputs, then make it the geometry's field. */
export async function registerClothContactFieldBake(geometry: SampledBodyGeometry, bytes: Uint8Array): Promise<ClothContactField> {
  const bake = clothContactFieldBake(geometry);
  if (!bake) throw new Error(`Cloth contact field bake: none is declared for ${geometry.spec.asset} (contact-field-bakes.json)`);
  const where = `Cloth contact field bake ${bake.url}`, rebake = 'rebake it (tools/cloth/bake-contact-field.mts)';
  if (await sha256(bytes) !== bake.sha256) throw new Error(`${where}: its SHA-256 is not the declared one (a stale or foreign file): ${rebake}`);
  const { header: h, field } = decodeClothContactFieldBake(bytes);
  if (h.asset !== bake.asset || h.scale !== bake.scale || h.shell_m !== bake.shell_m || h.rMax_m !== bake.rMax_m || h.cellFactor !== bake.cellFactor)
    throw new Error(`${where}: built for ${h.asset} (scale ${h.scale}, shell ${h.shell_m}, rMax ${h.rMax_m}, cell factor ${h.cellFactor}), not its declaration`);
  if (h.buildVersion !== CLOTH_CONTACT_FIELD_BUILD_VERSION) throw new Error(`${where}: built by field build ${h.buildVersion}, this is ${CLOTH_CONTACT_FIELD_BUILD_VERSION}: ${rebake}`);
  if (await clothContactFieldInputsSha256(geometry, { rMax_m: bake.rMax_m, cellFactor: bake.cellFactor }) !== h.inputsSha256)
    throw new Error(`${where}: built from other geometry than the loaded ${geometry.spec.asset} (its asset or envelope changed): ${rebake}`);
  installClothContactFieldBake(geometry, field);
  return field;
}

async function gunzipIfNeeded(bytes: Uint8Array): Promise<Uint8Array> {
  if (!(bytes[0] === 0x1f && bytes[1] === 0x8b)) return bytes;
  const stream = new Blob([new Uint8Array(bytes)]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}
const loads = new WeakMap<SampledBodyGeometry, Promise<void>>();
/**
 * Load the declared bakes of these geometry slots' bodies (each once per realm; a failed load rejects every caller).
 * The cloth system awaits it before a document that contacts them attaches (system.ts), so the document waits for
 * its contact rather than running without it.
 */
export async function ensureClothContactFieldBakes(slots: readonly number[], request: typeof fetch = fetch): Promise<void> {
  const all = sampledBodySlots(), waits: Promise<void>[] = [];
  for (const slot of new Set(slots)) {
    const geometry = all[slot];
    if (!geometry) throw new Error(`Cloth contact field: slot ${slot} has no registered geometry`);
    const bake = clothContactFieldBake(geometry);
    if (!bake || clothContactFieldLoaded(geometry, { rMax_m: bake.rMax_m, cellFactor: bake.cellFactor })) continue;
    let load = loads.get(geometry);
    if (!load) {
      load = (async () => {
        const response = await request(bake.url);
        if (!response.ok) throw new Error(`Cloth contact field bake ${bake.url}: HTTP ${response.status}`);
        await registerClothContactFieldBake(geometry, await gunzipIfNeeded(new Uint8Array(await response.arrayBuffer())));
      })();
      loads.set(geometry, load);
    }
    waits.push(load);
  }
  await Promise.all(waits);
}
