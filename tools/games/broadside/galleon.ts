/** Lane B tools: the galleon's sampled geometry, loaded from the published bake as the app's loader does. */
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { decodeMeshVolume } from "../../../lib/core/imported-assets/mesh-volume";
import { registerSampledBodyGeometry, SampledBodyGeometry, type SampledBodySpec } from "../../../lib/core/sampled-body";
import { GALLEON } from "../../../lib/games/broadside/ship";

const bake = () => decodeMeshVolume(gunzipSync(readFileSync(new URL("../../../public/assets/galleons/sailing-galleon.fvx.gz", import.meta.url))), false);
let volume: ReturnType<typeof bake> | undefined;

/** The galleon at `spec` (default: the shipped spec), unregistered. */
export function galleonGeometry(spec: Partial<SampledBodySpec> = {}): SampledBodyGeometry {
  return new SampledBodyGeometry({ ...GALLEON.spec, ...spec }, volume ??= bake());
}

/** Registers the shipped galleon, as sampled-body-loader.ts does before Box3D or the fluid see a ship. */
export function registerGalleon(): SampledBodyGeometry {
  return registerSampledBodyGeometry(galleonGeometry());
}

/** The body-frame y at which the sea's displaced envelope weighs `mass_kg` (fresh water, 1000 kg/m^3). */
export function floatWaterline(g: SampledBodyGeometry, mass_kg: number, lo = -0.3, hi = 0.6): number {
  for (let i = 0; i < 60; i++) { const mid = (lo + hi) / 2; if (1000 * g.envelopeVolumeBelow(mid) < mass_kg) lo = mid; else hi = mid; }
  return lo;
}

/** The solid (oak, cut shell) volume below body-frame y, on the envelope grid: what the sea displaces with the hold flooded. */
export function solidVolumeBelow(g: SampledBodyGeometry, y: number, shell_m = GALLEON.spec.shell_m ?? 0.15): number {
  const f = g as unknown as { cells: readonly [number, number, number]; cell_m: number; offset_m: { y: number }; gridOrigin: readonly number[]; visibleAt: Float32Array; envelopeAt: Float32Array };
  const [nx, ny, nz] = f.cells, c = f.cell_m;
  let v = 0;
  for (let k = 0, i = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let x = 0; x < nx; x++, i++) {
    if (f.gridOrigin[1]! + (j + 0.5) * c - f.offset_m.y > y) continue;
    const d = Math.min(f.visibleAt[i]!, Math.max(f.envelopeAt[i]!, -f.envelopeAt[i]! - shell_m));
    if (d < 0.5 * c) v += c ** 3 * Math.min(1, 0.5 - d / c);
  }
  return v;
}
