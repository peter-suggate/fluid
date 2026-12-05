import { meshAssetVolume } from "./asset-library";
import type { SurfaceMapping } from "./surface-mapping";

export interface SurfaceTextureAtlas {
  readonly mappings: readonly SurfaceMapping[];
  readonly width: number; readonly height: number; readonly layers: number; readonly mipLevels: number;
}
/** Deduplicated in the same first-use order as field-program packing. Images
 * keep their native dimensions in the upper-left of each layer; periodic
 * sampling uses those dimensions, so differently sized images never bleed. */
export function meshSurfaceTextureAtlas(assets: Iterable<string>): SurfaceTextureAtlas | undefined {
  return sceneSurfaceTextureAtlas(assets);
}
/**
 * A scene's atlas: the static scenery's images (`meshSurfaceTextureAtlas`, whose layer offsets field-program packing
 * assumes), then `tail`, the moving sampled bodies' images (`sampledBodySurfaceTextures`, lib/core/sampled-body-gpu.ts:
 * they are found counted back from the atlas's end). `previous` comes back unchanged when it holds the same images in
 * the same order, so a publication that changed nothing here keeps its atlas (and the renderer its texture).
 */
export function sceneSurfaceTextureAtlas(assets: Iterable<string>, tail: readonly SurfaceMapping[] = [], previous?: SurfaceTextureAtlas): SurfaceTextureAtlas | undefined {
  const mappings=[...[...new Set(assets)].flatMap(id=>{
    const mapping=meshAssetVolume(id).surfaceMapping; return mapping ? [mapping] : [];
  }), ...tail];
  if(previous && previous.mappings.length===mappings.length && previous.mappings.every((m,i)=>m===mappings[i])) return previous;
  if(!mappings.length) return undefined;
  return {mappings,width:Math.max(...mappings.map(m=>m.header.textureWidth)),
    height:Math.max(...mappings.map(m=>m.header.textureHeight)),
    layers:mappings.reduce((sum,m)=>sum+m.header.textureLayerCount,0),
    mipLevels:Math.max(...mappings.map(m=>m.header.mipLevelCount))};
}
