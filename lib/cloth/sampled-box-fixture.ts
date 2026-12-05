/**
 * Test fixture: an analytic box as a sampled-volume asset (lib/core/sampled-body.ts), so cloth contact against the
 * sampled grid can be compared with the same box as an analytic shape. The FVX bricks hold the box's exact signed
 * distance at every node (clamped to the band, as the importer stores it), one material.
 */
import type { MeshVolume, MeshVolumeBrick } from '../core/imported-assets/mesh-volume';
import { registerSampledBodyGeometry, SampledBodyGeometry, type SampledBodySpec } from '../core/sampled-body';

type V3 = readonly [number, number, number];

/** Register (once per asset id) a box of half extents `half` centred on the asset origin, sampled at `cell` with a
 * `band`-wide narrow band; `shell_m` sets the body's grid (its cell is shell / 4 at most). */
export function registerSampledBoxFixture(asset: string, half: V3, cell: number, band: number, shell_m: number): { spec: SampledBodySpec; geometry: SampledBodyGeometry } {
  const spec: SampledBodySpec = { asset, scale: 1, shell_m };
  const reach = half.map(h => h + band + 2 * cell);
  const dims = reach.map(r => 8 * Math.ceil(2 * r / cell / 8)) as unknown as V3;
  const origin = dims.map(n => -n * cell / 2) as unknown as V3;
  const bricks = new Map<string, MeshVolumeBrick>();
  const sdf = (p: number[]) => {
    const a = p.map((c, i) => Math.abs(c) - half[i]!), o = a.map(v => Math.max(v, 0));
    return Math.hypot(o[0]!, o[1]!, o[2]!) + Math.min(Math.max(a[0]!, a[1]!, a[2]!), 0);
  };
  for (let bz = 0; bz < dims[2] / 8; bz++) for (let by = 0; by < dims[1] / 8; by++) for (let bx = 0; bx < dims[0] / 8; bx++) {
    const distance = new Float32Array(729);
    for (let k = 0, i = 0; k < 9; k++) for (let j = 0; j < 9; j++) for (let x = 0; x < 9; x++, i++)
      distance[i] = Math.min(sdf([origin[0] + (8 * bx + x) * cell, origin[1] + (8 * by + j) * cell, origin[2] + (8 * bz + k) * cell]), band);
    bricks.set(`${bx},${by},${bz}`, { origin: [8 * bx, 8 * by, 8 * bz], distance, geometricNormal: new Uint32Array(729), shadingNormal: new Uint32Array(729), material: new Uint32Array(729).fill(1) });
  }
  const volume: Pick<MeshVolume, 'header' | 'bricks'> = {
    header: { version: 1, units: 'metres', upAxis: 'Y', asset, origin, dimensions: dims, cellSize: cell, bandWidth: band, brickCount: bricks.size,
      brickCells: 8, nodeStrideBytes: 16, materials: [{ name: 'box', baseColorLinear: [0.5, 0.5, 0.5], roughness: 0.5, metallic: 0 }] },
    bricks,
  };
  return { spec, geometry: registerSampledBodyGeometry(new SampledBodyGeometry(spec, volume)) };
}
