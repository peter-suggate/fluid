/**
 * Bake the cloth contact fields declared in lib/cloth/contact-field-bakes.json (lib/cloth/contact-field-bake.ts): each
 * declared body's field, built here exactly as the runtime would (buildClothContactField on the geometry the loader
 * registers), written gzipped beside its voxel bake under public/, and its SHA-256 recorded in the declaration.
 *
 *   node --import tsx tools/cloth/bake-contact-field.mts [asset ...]
 *
 * Rerun after the asset's voxel bake, its spec (scale, shell, exclude, ballast), the envelope derivation or the field
 * build changes (with CLOTH_CONTACT_FIELD_BUILD_VERSION bumped): a load refuses a bake whose inputs no longer match.
 */
import { readFile, writeFile } from 'node:fs/promises';
import { gzipSync } from 'node:zlib';
import { fetchMeshVolume } from '../../lib/core/imported-assets/mesh-volume-loader';
import { meshAssetUrl } from '../../lib/core/imported-assets/asset-library';
import { sha256 } from '../../lib/core/imported-assets/surface-mapping';
import { SampledBodyGeometry, type SampledBodySpec } from '../../lib/core/sampled-body';
import { buildClothContactField, CLOTH_CONTACT_FIELD_BAKES } from '../../lib/cloth/contact-field';
import { clothContactFieldInputsSha256, decodeClothContactFieldBake, encodeClothContactFieldBake } from '../../lib/cloth/contact-field-bake';
import { GALLEON } from '../../lib/games/broadside/ship';

/** The specs of the bodies that may declare a bake (a declaration names its asset, scale and shell). */
const SPECS: readonly SampledBodySpec[] = [GALLEON.spec];
const root = new URL('../../', import.meta.url);
/** The dev server's "/assets/..." from public/. */
const fileFetch = (async (url: string) => new Response(await readFile(new URL(`public${url}`, root)))) as unknown as typeof fetch;

const only = process.argv.slice(2), declarations = CLOTH_CONTACT_FIELD_BAKES.map(d => ({ ...d }));
for (const d of declarations) {
  if (only.length && !only.includes(d.asset)) continue;
  const spec = SPECS.find(s => s.asset === d.asset && s.scale === d.scale && s.shell_m === d.shell_m);
  if (!spec) throw new Error(`No known spec for the bake of ${d.asset} (scale ${d.scale}, shell ${d.shell_m}): add it to SPECS`);
  // The geometry as the loader registers it (lib/core/sampled-body-loader.ts).
  const geometry = new SampledBodyGeometry(spec, await fetchMeshVolume(meshAssetUrl(d.asset), fileFetch));
  const options = { rMax_m: d.rMax_m, cellFactor: d.cellFactor };
  const field = buildClothContactField(geometry, options), inputs = await clothContactFieldInputsSha256(geometry, options);
  const bytes = encodeClothContactFieldBake(field, geometry, options, inputs);
  decodeClothContactFieldBake(bytes);
  d.sha256 = await sha256(bytes);
  await writeFile(new URL(`public${d.url}`, root), gzipSync(bytes, { level: 9 }));
  console.log(`${d.asset}: ${(field.build.ms / 1e3).toFixed(2)} s build, ${field.build.storedBricks} bricks, ${(bytes.byteLength / 1e6).toFixed(2)} MB raw -> public${d.url}; sha256 ${d.sha256}`);
}
await writeFile(new URL('lib/cloth/contact-field-bakes.json', root), JSON.stringify(declarations, null, 2) + '\n');
