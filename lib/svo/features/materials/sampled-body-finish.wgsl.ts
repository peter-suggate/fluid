import { RIGID_BODY_CUT_ATLAS_WIDTH } from "../../../core/solid-cuts";
import { SAMPLED_RASTER_HEADER_TEXELS } from "../../../core/sampled-body-gpu";

/**
 * The authored finish of a moving sampled-volume body (shape tag 13): the shading attributes static scenery reads
 * for the same asset (`sampledImageSurface`, sampled-surface-textures.wgsl.ts, and the palette of
 * `sampledMaterialPbr`), evaluated in the body's frame from the tables `packSampledRasterTables` appends after its
 * raster tables (lib/core/sampled-body-gpu.ts; `SampledBodyGeometry.surfaceFinish`).
 *
 * The hit is already accepted (the raster's or the traced march's); this never re-marches. Per pixel it reads one
 * header, the brick index entry of the hit's cell, the eight corner nodes' charts, one chart and one material per
 * distinct material among them, and the images static scenery samples (same filter, same LOD), so a body and the
 * same asset placed as scenery at the same pose shade alike. Differences left are the node normal's precision
 * (12 bits a component here, 16 in the scenery arena) and f32 rounding of the pose.
 *
 * - `textured` false (surface textures off, as static scenery's flag) gives the palette: what scenery shows then.
 * - A point on a cut wall (the body has cuts and there the cut bounds the body, not the asset's surface) gives the palette and
 *   no authored normal, as scenery's cut faces show their interior materials.
 * - A body with no finish tables (h3 zero), a point outside its grid or in an empty brick, or images the scene's
 *   surface atlas does not hold is `valid` 0: the caller keeps its own body shading.
 *
 * Needs `rigidCutRenderWGSL` (rigidSurfaceCuts, sampledRaster*), `sampledSurfaceTexturesWGSL`
 * (surfaceTextureSample) and the `surfaceTextureImages` binding.
 */
export const sampledBodyFinishWGSL = /* wgsl */ `
struct SampledBodyFinish{base:vec3f,roughness:f32,normal:vec3f,metallic:f32,valid:u32,textured:u32}
fn sampledBodyFinishOct(word:f32)->vec3f{
  let w=u32(word);let xy=vec2f(f32(w&4095u),f32(w>>12u))/4095.0*2.0-1.0;
  var n=vec3f(xy,1.0-abs(xy.x)-abs(xy.y));
  if(n.z<0.0){n=vec3f((vec2f(1)-abs(n.yx))*select(vec2f(-1),vec2f(1),n.xy>=vec2f(0)),n.z);}
  return normalize(n);
}
struct SampledBodyFinishSample{base:vec3f,roughness:f32,normal:vec3f,metallic:f32}
// One chart's attributes at p (asset metres from the asset's origin): sampledImageMapped's arithmetic, or the
// chart material's palette twin when untextured.
fn sampledBodyFinishMapped(materials:u32,mappings:u32,layerBase:u32,p:vec3f,footprint:f32,chart:u32,sourceNormal:vec3f,textured:bool)->SampledBodyFinishSample{
  var result:SampledBodyFinishSample;
  var normal=normalize(sourceNormal);let map=mappings+3u*chart;
  let tangentRow=sampledRasterTexel(map+2u);let material=materials+4u*(u32(round(abs(tangentRow.w)))-1u);
  let r1=sampledRasterTexel(material+1u);let r2=sampledRasterTexel(material+2u);
  if(!textured){let palette=sampledRasterTexel(material+3u);result.base=palette.xyz;result.roughness=palette.w;result.metallic=r2.w;result.normal=normal;return result;}
  let u=sampledRasterTexel(map);let v=sampledRasterTexel(map+1u);let factor=sampledRasterTexel(material);
  let size=vec2u(round(r2.xy));let levels=u32(round(r2.z));
  let uv=vec2f(dot(u,vec4f(p,1)),dot(v,vec4f(p,1)));
  let du=u.xyz*f32(size.x);let dv=v.xyz*f32(size.y);let aa=dot(du,du);let bb=dot(dv,dv);let ab=dot(du,dv);
  let jacobian=sqrt(max(0.0,.5*(aa+bb+sqrt((aa-bb)*(aa-bb)+4.0*ab*ab))));
  let lod=log2(max(1.0,footprint*jacobian));
  result.base=factor.xyz;result.roughness=factor.w;result.metallic=r1.w;
  if(r1.x>=0.0){let texel=surfaceTextureSample(uv,layerBase+u32(round(r1.x)),size,lod,levels);result.base*=texel.rgb;result.roughness*=texel.a;}
  if(r1.y>=0.0){
    let tangentRaw=tangentRow.xyz-normal*dot(tangentRow.xyz,normal);
    if(dot(tangentRaw,tangentRaw)>1e-12){
      let tangent=normalize(tangentRaw);let bitangent=cross(normal,tangent)*sign(tangentRow.w);
      let texel=surfaceTextureSample(uv,layerBase+u32(round(r1.y)),size,lod,levels).rgb*2.0-1.0;
      let perturbed=tangent*texel.x*r1.z+bitangent*texel.y*r1.z+normal*texel.z;
      if(dot(perturbed,perturbed)>1e-12){normal=normalize(perturbed);}
    }
  }
  result.normal=normal;return result;
}
fn sampledBodyFinishNode(nodes:u32,i:u32)->vec2f{let e=sampledRasterTexel(nodes+(i>>1u));return select(e.xy,e.zw,(i&1u)==1u);}
// local: the body-frame point; geometricNormal: the hit's body-frame normal; footprint: one pixel's width (metres) there.
fn sampledBodyImageSurface(bodyIndex:u32,local:vec3f,geometricNormal:vec3f,footprint:f32,texturedIn:bool)->SampledBodyFinish{
  var result:SampledBodyFinish;
  let body=textureLoad(rigidSurfaceCuts,vec2i(i32(bodyIndex),0),0);
  let header=sampledRasterTexel(${RIGID_BODY_CUT_ATLAS_WIDTH}u+${SAMPLED_RASTER_HEADER_TEXELS}u*u32(round(body.w))+3u);
  if(header.x<=0.0){return result;}
  let v=sampledRasterVolume(bodyIndex);
  let suffix=u32(round(header.y));let layers=textureNumLayers(surfaceTextureImages);
  if(texturedIn&&suffix>layers){return result;}
  let layerBase=layers-min(suffix,layers);
  let q=(local-v.origin)/v.cell;let n=v.dims*8;
  if(any(q<vec3f(0))||any(q>vec3f(n))){return result;}
  let cell=min(vec3i(floor(q)),n-vec3i(1));let b=cell>>vec3u(3u);let entry=sampledRasterBrick(v,b);
  if(entry.x<0.0){return result;}
  let materials=u32(round(header.x));let mappings=materials+4u*u32(round(header.w));let nodes=mappings+3u*u32(round(header.z));
  let l=cell-8*b;let f=q-vec3f(cell);let first=u32(round(entry.x))*729u+u32(l.x+9*(l.y+9*l.z));
  let normal0=normalize(geometricNormal);
  // A cut wall: here the cut, not the asset's own surface, bounds the body: the uncut field is inside by more than the
  // march's refinement tolerance (a thousandth of a cell) where the cuts' term is zero. Imported walls are often a
  // cell or two thick, so the test is which term dominates, not how deep the asset's field is.
  var textured=texturedIn;var wall=false;
  if(v.cutCount>0u){
    var asset=0.0;
    for(var k=0u;k<8u;k++){
      let corner=vec3u(k&1u,(k>>1u)&1u,k>>2u);let w3=select(vec3f(1)-f,f,corner!=vec3u(0));
      asset+=w3.x*w3.y*w3.z*sampledRasterNode(v,first+corner.x+9u*corner.y+81u*corner.z);
    }
    wall=asset*v.scale<sampledRasterCuts(v,local,-1e30)-1e-3*v.cell;textured=textured&&!wall;
  }
  let p=(local-v.origin)/v.scale;let assetFootprint=footprint/v.scale;
  // Group the corners by material, the strongest chart of each (sampledImageSurface). A node with no authored chart
  // (palette fallback, normal -1) only counts where no authored chart does, as scenery's palette fallback.
  var groupCount=0u;var materialOf:array<u32,8>;var charts:array<u32,8>;var weights:array<f32,8>;
  var strongest:array<f32,8>;var normals:array<vec3f,8>;var fallback:array<bool,8>;var authored=false;
  for(var k=0u;k<8u;k++){
    let corner=vec3u(k&1u,(k>>1u)&1u,k>>2u);let node=sampledBodyFinishNode(nodes,first+corner.x+9u*corner.y+81u*corner.z);
    if(node.x<=0.0){continue;}
    let w3=select(vec3f(1)-f,f,corner!=vec3u(0));let w=w3.x*w3.y*w3.z;
    if(w<=0.0){continue;}
    let chart=u32(round(node.x));let isFallback=node.y<0.0;
    let material=u32(round(abs(sampledRasterTexel(mappings+3u*chart+2u).w)));
    var group=groupCount;
    for(var candidate=0u;candidate<groupCount;candidate++){if(materialOf[candidate]==material){group=candidate;break;}}
    if(group==groupCount){materialOf[group]=material;fallback[group]=isFallback;groupCount+=1u;}
    if(w>strongest[group]){strongest[group]=w;charts[group]=chart;}
    authored=authored||!isFallback;
    weights[group]+=w;normals[group]+=w*select(sampledBodyFinishOct(node.y),normal0,isFallback||wall);
  }
  var total=0.0;
  for(var group=0u;group<groupCount;group++){
    if(textured&&authored&&fallback[group]){continue;}
    if(weights[group]<=0.0||dot(normals[group],normals[group])<1e-12){continue;}
    let sampled=sampledBodyFinishMapped(materials,mappings,layerBase,p,assetFootprint,charts[group],normals[group],textured);
    let weight=weights[group];
    result.base+=sampled.base*weight;result.roughness+=sampled.roughness*weight;
    result.metallic+=sampled.metallic*weight;result.normal+=sampled.normal*weight;total+=weight;
  }
  if(total<=0.0||dot(result.normal,result.normal)<1e-12){return SampledBodyFinish();}
  result.base/=total;result.roughness/=total;result.metallic/=total;
  result.normal=select(normalize(result.normal),normal0,!textured);result.valid=1u;result.textured=select(0u,1u,textured);
  return result;
}
`;
