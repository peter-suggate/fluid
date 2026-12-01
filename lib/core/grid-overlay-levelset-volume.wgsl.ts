import { uniformMixedPresentationWGSL } from "../methods/uniform/uniform-mixed-presentation.wgsl";
import type { DenseLevelSetVolumeConsumerSource } from "./levelset-consumer-abi";
import { brickFillWGSL } from "../methods/narrow-band/brick-present-fill.wgsl";
import { brickPhiWGSL } from "../methods/narrow-band/brick-present-phi.wgsl";

/** global: the dense publication enable flag (x), the on-the-fly cell fill's flag (y,
 * DenseLevelSetVolumeConsumerSource.cellFill), the brick vertices' flag (z, brickPhi); reserved: the cell size used by
 * field views (x, f32), the brick presentation's presented cells (yzw). */
export const GRID_OVERLAY_LSV_UNIFORM_WORDS = 8;
export function gridOverlayLevelSetVolumeUniform(source?: DenseLevelSetVolumeConsumerSource): Uint32Array<ArrayBuffer> {
  const words = new Uint32Array(GRID_OVERLAY_LSV_UNIFORM_WORDS);
  if (source) {
    words[0] = 2; words[1] = source.cellFill ? 1 : 0; new Float32Array(words.buffer)[4] = Math.min(...source.cellSize_m);
    if (source.brickPhi) { words[2] = 1; words.set(source.brickPhi.cells, 5); }
  }
  return words;
}

export const gridOverlayLevelSetVolumeWGSL = /* wgsl */ `
struct GridOverlayLevelSetVolumeParams { global:vec4u, reserved:vec4u, }
@group(0) @binding(20) var<uniform> sliceLsvP:GridOverlayLevelSetVolumeParams;
// 21: the nodal phi of a dense source; under the mixed presentation the
// detail field (any texture while the solver holds no h-tile capacity).
// 25: the mixed presentation's 4h vertex base (any texture otherwise).
@group(0) @binding(21) var sliceDensePhi:texture_3d<f32>;
@group(0) @binding(22) var sliceDenseOpen:texture_3d<f32>;
@group(0) @binding(25) var sliceCoarsePhi:texture_3d<f32>;
// 28-30: a source that fills on the fly (cellFill): BrickFillParams, the engine's directory and phi pool (a
// zero uniform and empty buffers otherwise).
@group(0) @binding(28) var<uniform> sliceFillP:BrickFillParams;
@group(0) @binding(29) var<storage,read> sliceFillDir:array<u32>;
@group(0) @binding(30) var<storage,read> sliceFillPool:array<u32>;
// 31: the brick presentation's sparse vertex store (brickPhi) in place of the vertex texture at 21; its directory and
// phi pool are 29-30, the engine's (an empty buffer otherwise).
@group(0) @binding(31) var<storage,read> sliceBrickStore:array<u32>;
${brickPhiWGSL({ store: "sliceBrickStore", dir: "sliceFillDir", pool: "sliceFillPool" })}
fn sliceBrickOn()->bool{return sliceLsvP.global.z!=0u;}
// A raw nodal source's vertex (metres) and its vertex extent: the texel at 21, or the brick vertex that texel held.
fn sliceDenseVertex(v:vec3i)->f32{if(sliceBrickOn()){return brickPhiAt(v);}return textureLoad(sliceDensePhi,v,0).x;}
fn sliceDenseVertexDims()->vec3i{if(sliceBrickOn()){return vec3i(sliceLsvP.reserved.yzw)+vec3i(1);}return vec3i(textureDimensions(sliceDensePhi));}
${brickFillWGSL({ vertex: "sliceDenseVertex", dir: "sliceFillDir", pool: "sliceFillPool", params: "sliceFillP" })}
// The source publishes no cell volume: fluidSample, densitySample and sliceVolumeFill read brickCellFill.
fn sliceFillOn()->bool{return sliceLsvP.global.y!=0u;}
${uniformMixedPresentationWGSL(17,"sliceDensePhi","sliceCoarsePhi","mixedTopology")}
fn sliceDenseLevelSetPhi(position:vec3f)->vec2f{
  // The mixed lattice is the base's; a raw nodal field's is its texture's.
  var dims=sliceDenseVertexDims()-vec3i(1);
  if(umPresentationEnabled()){let phi=umSampleVertex(position);return vec2f(phi/max(bitcast<f32>(sliceLsvP.reserved.x),1e-12),select(0.0,1.0,sliceLsvFinite(phi)));}
  if(any(position<vec3f(0))||any(position>vec3f(dims))){return vec2f(0);}
  let base=min(vec3i(floor(position)),dims-vec3i(1));let t=position-vec3f(base);var phi=0.0;
  for(var k=0u;k<8u;k++){let o=vec3i(i32(k&1u),i32((k>>1u)&1u),i32((k>>2u)&1u));
    let w=select(vec3f(1)-t,t,o==vec3i(1));phi+=w.x*w.y*w.z*sliceDenseVertex(base+o);}
  return vec2f(phi/max(bitcast<f32>(sliceLsvP.reserved.x),1e-12),select(0.0,1.0,sliceLsvFinite(phi)));
}
fn sliceLsvFinite(value:f32)->bool{return value==value&&abs(value)<=3.402823466e38;}
fn sliceLsvEnabled()->bool{return sliceLsvP.global.x!=0u;}
fn sliceLevelSetPhi(positionFine:vec3f)->vec2f{
  if(!sliceLsvEnabled()){return vec2f(0);}
  return sliceDenseLevelSetPhi(positionFine);
}
fn sliceVolumeFill(cell:vec3i)->vec2f{
if(sliceLsvP.global.x==2u){
    if(sliceFillOn()){
      // The volume and open fraction textures' values, computed: the extent is the presented cells, the capacity 1 in
      // the box and 0 past it.
      if(any(cell<vec3i(0))||any(vec3u(cell)>=sliceFillP.cells.xyz)){return vec2f(0);}
      let capacity=select(0.0,1.0,sliceFillP.cells.w==0u||all(vec3u(cell)<sliceFillP.box.xyz));
      let volume=brickCellFill(cell);
      let valid=capacity>0.0&&sliceLsvFinite(volume)&&volume>=-1e-6;
      return vec2f(max(volume,0.0)/max(capacity,1e-20),select(0.0,1.0,valid));
    }
    if(!umPresentationEnabled()&&(any(cell<vec3i(0))||any(cell>=vec3i(udrCellDims(densityField))))){return vec2f(0);}
    // A mixed owner's V is over its own capacity, at the texel udrLoadCell
    // resolves the cell to (an h cell's, a 4h tile's); the fields may be
    // packed. A cell with nothing stored has no V.
    var capacity=1.0;
    if(umPresentationEnabled()){if(!umCellPresent(cell)){return vec2f(0);}}
    else{capacity=textureLoad(sliceDenseOpen,cell,0).x;}
    let volume=udrLoadCell(densityField,densityBase,cell).x;
    let valid=capacity>0.0&&sliceLsvFinite(volume)&&volume>=-1e-6;
    return vec2f(max(volume,0.0)/max(capacity,1e-20),select(0.0,1.0,valid));
  }
  return vec2f(0);
}
`;
