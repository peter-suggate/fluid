import { RIGID_BODY_CUT_ATLAS_WIDTH } from "./solid-cuts";
import { sampledBodySlots, type SampledBodyGeometry } from "./sampled-body";
import type { SurfaceMapping } from "./imported-assets/surface-mapping";

/**
 * The GPU tables of sampled-volume bodies (lib/core/sampled-body.ts), keyed by geometry slot. Both sit after the
 * 2048-texel body-cut atlas in the buffer or texture that already carries it, so one binding still serves every body:
 *
 * - the fluid's (`packSampledFluidTables`, the brick engine's `bodyCuts` storage array): per slot a two-texel header,
 *   (grid origin in the body frame, cell) and (cell counts, first texel), then the dense distance grid of
 *   `SampledBodyGeometry.fluidGrid`, four cells a texel; sampled trilinearly by `pbSampledDistance`;
 * - the raster's (`packSampledRasterTables`, rows 1.. of the RigidCutRenderAtlas texture): per slot a four-texel header,
 *   (h2.w is the scale: the nodes are asset metres), the dense brick index with each brick's skip distance (two bricks a texel), and the asset's nodes (excluded
 *   materials masked), 729 a brick as a flat float stream; traced by `sampledSurfaceHit`, the GPU twin of
 *   `SampledBodyGeometry.raycast` on the surface. A geometry with a surface mapping then has its finish tables
 *   (`SampledBodyGeometry.surfaceFinish`: materials, four texels each; charts, three; nodes, two floats each) and its
 *   header's h3 names them: (first texel, the surface texture layer suffix, chart count, material count), all zero
 *   for none. Its images are the last layers of the scene's surface texture atlas (`sampledBodySurfaceTextures`):
 *   its layers start `suffix` layers before the atlas's end (sampled-body-finish.wgsl.ts).
 */
export const SAMPLED_FLUID_HEADER_TEXELS = 2;
export const SAMPLED_RASTER_HEADER_TEXELS = 4;

/** The fluid tables for `count` slots (every registered one when omitted). Slots outside `used` get a header with no
 * grid (zero cells): the host refuses a body of such a slot before an upload (`sampledFluidSlotPacked`). */
export function packSampledFluidTables(used: ReadonlySet<number>, count = sampledBodySlots().length): { data: Float32Array<ArrayBuffer>; packed: ReadonlySet<number> } {
  const geometries = sampledBodySlots().slice(0, count);
  let texels = SAMPLED_FLUID_HEADER_TEXELS * geometries.length;
  const bases = geometries.map((g, slot) => {
    if (!used.has(slot)) return -1;
    const base = RIGID_BODY_CUT_ATLAS_WIDTH + texels, n = g.cells;
    texels += Math.ceil(n[0] * n[1] * n[2] / 4);
    return base;
  });
  const data = new Float32Array(4 * texels);
  const packed = new Set<number>();
  geometries.forEach((g, slot) => {
    const h = 4 * SAMPLED_FLUID_HEADER_TEXELS * slot, o = g.offset_m, origin = g.gridOrigin_m, base = bases[slot]!;
    data.set([origin[0] - o.x, origin[1] - o.y, origin[2] - o.z, g.cell_m], h);
    if (base < 0) return;
    data.set([...g.cells, base], h + 4);
    data.set(g.fluidGrid(), 4 * (base - RIGID_BODY_CUT_ATLAS_WIDTH));
    packed.add(slot);
  });
  return { data, packed };
}

/** WGSL: the body-frame fluid distance of slot `slot` (no cuts), read from `cuts` (an `array<vec4f>` holding the atlas
 * and then `packSampledFluidTables`). The CPU twin is `SampledBodyGeometry.fluidDistance`. */
export function sampledFluidDistanceWGSL(cuts: string): string {
  return /* wgsl */`
const PB_SAMPLED_BASE:u32=${RIGID_BODY_CUT_ATLAS_WIDTH}u;
fn pbSampledCell(base:u32,index:u32)->f32{return ${cuts}[base+(index>>2u)][index&3u];}
fn pbSampledDistance(slot:i32,local:vec3f)->f32{
 let at=PB_SAMPLED_BASE+${SAMPLED_FLUID_HEADER_TEXELS}u*u32(max(slot,0));
 let h0=${cuts}[at];let h1=${cuts}[at+1u];
 let n=vec3i(round(h1.xyz));if(n.x<2||n.y<2||n.z<2){return 1e20;}
 let g=h0.w;let q=(local-h0.xyz)/g-0.5;let top=vec3f(n-vec3i(1));
 let c=clamp(q,vec3f(0.0),top);let outside=length(q-c)*g;
 let i0=min(vec3i(floor(c)),n-vec3i(2));let f=c-vec3f(i0);
 let sy=u32(n.x);let sz=u32(n.x*n.y);let i=u32(i0.x)+sy*u32(i0.y)+sz*u32(i0.z);let base=u32(round(h1.w));
 let c00=mix(pbSampledCell(base,i),pbSampledCell(base,i+1u),f.x);
 let c10=mix(pbSampledCell(base,i+sy),pbSampledCell(base,i+sy+1u),f.x);
 let c01=mix(pbSampledCell(base,i+sz),pbSampledCell(base,i+sz+1u),f.x);
 let c11=mix(pbSampledCell(base,i+sy+sz),pbSampledCell(base,i+sy+sz+1u),f.x);
 return mix(mix(c00,c10,f.y),mix(c01,c11,f.y),f.z)+outside;
}`;
}

/**
 * Where the sampled geometries' surface images sit in a scene's surface texture atlas. Each distinct asset with a
 * surface mapping, in the order of its first slot, takes its layers counted back from the atlas's end: asset 0 last,
 * asset 1 just before it, and so on. A slot's `suffix` (its asset's layers plus every earlier asset's) is therefore
 * fixed once its asset is registered, whatever the scene's static layers or later registrations, and the shader
 * finds the asset's first layer as `textureNumLayers - suffix`.
 */
export function sampledBodyTextureLayout(count = sampledBodySlots().length): { readonly suffix: readonly number[]; readonly assetOfSlot: readonly number[]; readonly mappings: readonly SurfaceMapping[] } {
  const mappings: SurfaceMapping[] = [], assets: string[] = [], suffixOfAsset: number[] = [];
  const assetOfSlot = sampledBodySlots().slice(0, count).map(g => {
    const mapping = g.surfaceMapping;
    if (!mapping) return -1;
    let at = assets.indexOf(g.spec.asset);
    if (at < 0) {
      at = assets.push(g.spec.asset) - 1; mappings.push(mapping);
      suffixOfAsset.push((suffixOfAsset.at(-1) ?? 0) + mapping.header.textureLayerCount);
    }
    return at;
  });
  return { suffix: assetOfSlot.map(a => a < 0 ? 0 : suffixOfAsset[a]!), assetOfSlot, mappings };
}
/**
 * The surface images a scene's sampled bodies need, as the tail of its surface texture atlas (append them after the
 * static scenery's): every mapped asset up to the last one a body in `slots` uses, last asset first, so that each sits
 * where `sampledBodyTextureLayout` says. Empty when no body's asset has a surface mapping.
 */
export function sampledBodySurfaceTextures(slots: Iterable<number>): SurfaceMapping[] {
  const layout = sampledBodyTextureLayout();
  let last = -1;
  for (const slot of slots) last = Math.max(last, layout.assetOfSlot[slot] ?? -1);
  return layout.mappings.slice(0, last + 1).reverse();
}

/** The raster tables for every registered slot, as texels after the atlas row (texel 0 is the row-1 start). */
export function packSampledRasterTables(count = sampledBodySlots().length): Float32Array<ArrayBuffer> {
  const geometries = sampledBodySlots().slice(0, count), textures = sampledBodyTextureLayout(count);
  let texels = SAMPLED_RASTER_HEADER_TEXELS * geometries.length;
  const layout = geometries.map(g => {
    const b = g.assetBricks, bricks = b.dims[0] * b.dims[1] * b.dims[2];
    const index = texels; texels += Math.ceil(bricks / 2);
    const nodes = texels; texels += Math.ceil(729 * b.nodes.length / 4);
    const finish = g.surfaceFinish();
    const finishAt = texels;
    if (finish) texels += finish.materials.length / 4 + finish.mappings.length / 4 + Math.ceil(finish.nodes.length / 4);
    return { index, nodes, finish, finishAt };
  });
  const data = new Float32Array(4 * texels), start = RIGID_BODY_CUT_ATLAS_WIDTH;
  geometries.forEach((g: SampledBodyGeometry, slot) => {
    const b = g.assetBricks, s = g.spec.scale, o = g.offset_m, { index, nodes, finish, finishAt } = layout[slot]!, h = 4 * SAMPLED_RASTER_HEADER_TEXELS * slot;
    data.set([b.origin[0] * s - o.x, b.origin[1] * s - o.y, b.origin[2] * s - o.z, b.cell * s], h);
    data.set([b.dims[0], b.dims[1], b.dims[2], b.band * s], h + 4);
    data.set([start + index, start + nodes, 0.2 * b.cell * s, s], h + 8);
    const skip = g.brickSkip();
    for (let i = 0; i < b.index.length; i++) { data[4 * index + 2 * i] = b.index[i]!; data[4 * index + 2 * i + 1] = skip[i]!; }
    b.nodes.forEach((brick, k) => data.set(brick, 4 * nodes + 729 * k));
    if (!finish) return;
    if (finish.textureLayers !== (textures.mappings[textures.assetOfSlot[slot]!]?.header.textureLayerCount)) throw new Error(`Sampled body ${g.spec.asset}: its surface images are not the ones its asset registered`);
    data.set([start + finishAt, textures.suffix[slot]!, finish.mappingCount, finish.materialCount], h + 12);
    data.set(finish.materials, 4 * finishAt);
    data.set(finish.mappings, 4 * finishAt + finish.materials.length);
    data.set(finish.nodes, 4 * finishAt + finish.materials.length + finish.mappings.length);
  });
  return data;
}
