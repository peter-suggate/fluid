import { sculptWallVertexLayout } from "../primary-visibility/sculpt-wall-mesh";
import { rasterHorizonBudgetWGSL, rasterHorizonRangeProducerWGSL, rasterHorizonImportanceWGSL, rasterAoImportanceMipWGSL } from "./raster-ao-budget";
export { rasterHorizonBudgetWGSL } from "./raster-ao-budget";
import { RASTER_MAX_LOCAL_SHADOW_VIEWS, RASTER_LIGHTING_PARAM_BYTES, RASTER_LOCAL_LOOKUP_WORD, RASTER_LOCAL_LAYOUT_WORD, RASTER_POINT_SHADOW_SIZE, rasterLocalShadowViews, rasterLocalMapsComplete, rasterShadowTile, rasterShadowAtlasWGSL, type RasterLocalShadowView } from "./raster-local-shadows";
import { rasterLightVisibilityWGSL } from "./raster-light-visibility";
import { importedSurfaceShadowWGSL, importedSurfaceShadowCullWGSL, importedSurfaceShadowCullRecords, NATIVE_SHADOW_ARGUMENT_WORDS, NATIVE_CLUSTER_ARGUMENT_WORDS, type ImportedSurfaceShadowGroup, type ImportedSurfaceShadowClusters } from "./imported-surface-shadow";
import { MESH_SURFACE_CLUSTER_TRIANGLES } from "../../../core/imported-assets/mesh-volume-surface";
import { SVO_SURFACE_MESH_MODE, SVO_SURFACE_MESH_STATE as M } from "../primary-visibility/svo-surface-mesh";

/** Preview backend. Fixed world-space coverage is deliberately independent of the camera. */
export const SVO_RASTER_SHADOW_SIZE = 2048;
/**
 * Quads one partial redraw of the shadow maps can list: the casters over the
 * rectangle an edit's bricks land in. A redraw that would list more draws the
 * whole arena and lets each vertex test its own quad.
 */
export const SVO_RASTER_SHADOW_CASTER_CAPACITY = 1 << 22;
/** How the shadow passes of a frame redraw their maps; the cache check decides it on the GPU. */
const REDRAW = Object.freeze({ nothing: 0, whole: 1, listed: 2, tested: 3 } as const);
/** Words of the cache buffer: two indirect draws, the revisions last drawn, then the caster list's count and overflow flag. */
const CACHE = Object.freeze({ clearDraw: 0, casterDraw: 4, revisions: 8, listed: 16, overflowed: 17, bytes: 128 } as const);
/**
 * A GPU-resident triangle mesh whose pose changes every step (cloth). The
 * cached maps are kept in a twin texture while one exists; each moved frame
 * copies them into the sampled maps and draws the casters' triangles over
 * them, so static casters are never redrawn for a moving one.
 */
export interface RasterTriangleCaster {
  readonly key: string;
  /** array<vec4f>: caster-local positions (xyz). */
  readonly positions: GPUBufferBinding;
  /** array<vec4u>: vertex indices (xyz). */
  readonly triangles: GPUBufferBinding;
  readonly triangleCount: number;
  readonly origin_m: readonly number[];
  /** Changes whenever the buffers are replaced. */
  readonly revision: number;
  /** Changes whenever the pose changes. */
  readonly tick: number;
}
/** What a body frame's temporal tile reuse needs (encode): this frame's serial, and when the primary was retained, its
 * redraw rectangle (full-resolution pixels), every body sphere now and last frame (xyz centre, w radius) and the
 * direction toward every light (all directional). */
export interface RasterTemporalFrame {
  readonly serial: number;
  readonly inputs?: { readonly redraw: { x: number; y: number; width: number; height: number }; readonly spheres: Float32Array;
    readonly lights: readonly { x: number; y: number; z: number }[] };
}
/** One asset group of native shadow casters: its instances, its level-zero range and clusters, and its mesh, readable as storage. */
export type NativeShadowCasterGroup = ImportedSurfaceShadowGroup & ImportedSurfaceShadowClusters & { readonly vertices: GPUBuffer; readonly indices: GPUBuffer };
export interface RasterAoPipelines {
  shadow: GPURenderPipeline;
  nativeShadow?: GPURenderPipeline;
  /** Zero each layer's native caster counts, then keep the instances that cast into that layer's redraw. */
  nativeCullReset?: GPUComputePipeline;
  nativeCull?: GPUComputePipeline;
  /** Keep the clusters of the instances that cast into a layer's redraw only in part, and draw them: plain, then tested. */
  nativeClusterCull?: GPUComputePipeline;
  nativeClusterPlain?: GPURenderPipeline;
  nativeCluster?: GPURenderPipeline;
  /** Moving triangle casters (cloth), drawn over a copy of the cached maps. */
  triangleShadow?: GPURenderPipeline;
  nativeCut?: GPURenderPipeline;
  nativeCachedCut?: GPURenderPipeline;
  terrain: GPURenderPipeline;
  casters: GPUComputePipeline;
  ao: GPUComputePipeline;
  aoRange: GPUComputePipeline;
  aoTiled: GPUComputePipeline;
  classify: GPUComputePipeline;
  finalize: GPUComputePipeline;
  lights: GPUComputePipeline;
  lightEdges: GPUComputePipeline;
  exactEdges: GPUComputePipeline;
  exactContact: GPUComputePipeline;
  inlineEdges: GPUComputePipeline;
  exactFinalize: GPUComputePipeline;
  mappedLights?: GPUComputePipeline;
  /** Temporal tile reuse: the per-tile dirty test, its dilated tile list and dispatch, and the moving casters' cells. */
  temporalSelf?: GPUComputePipeline;
  temporalList?: GPUComputePipeline;
  temporalFinalize?: GPUComputePipeline;
  casterMask?: GPUComputePipeline;
  mappedExactEdges?: GPUComputePipeline;
  mappedInlineEdges?: GPUComputePipeline;
}

const paramsWGSL = /* wgsl */ `
struct RasterSpot { positionNear:vec4f, directionTan:vec4f, rangeRadiusIndex:vec4f }
// control.w: low 8 bits visibility flags; high 16 bits shadow-map width.
struct RasterLightingParams { control:vec4u, farCenterExtent:vec4f, depthCell:vec4f, sun:vec4f, spots:array<RasterSpot,${RASTER_MAX_LOCAL_SHADOW_VIEWS}>, lightSlots:array<vec4u,32>, localLayout:vec4u }
@group(2) @binding(0) var<uniform> rasterLighting:RasterLightingParams;
${rasterShadowAtlasWGSL}
fn rasterShadowMapSize()->f32{return rasterMapResolution(rasterLighting.control.y);}
@group(2) @binding(21) var<uniform> rasterAoRange:vec4u;
@group(2) @binding(23) var rasterAoImportance:texture_2d<f32>;
`;

/** Depth across a planar receiver is affine in shadow-map UV, including a
 * perspective map's post-divide depth. Both blocker search and filtering must
 * compare against that plane, not the centre pixel's constant depth. */
export const rasterReceiverPlaneWGSL = /* wgsl */ `
// Hardware comparison filtering uses one reference depth for four texels.
// Cover that footprint's slope as well as correcting the offset between taps.
fn rasterReceiverFootprintBias(gradient:vec2f,size:f32)->f32{
  return dot(abs(gradient),vec2f(1.0/size));
}
fn rasterSunReceiverGradient(normal:vec3f,extent:f32,depthSpan:f32)->vec2f{
  if(abs(normal.z)<1e-6){return vec2f(0);}
  return vec2f(normal.x,-normal.y)*(2.0*extent/(normal.z*depthSpan));
}
fn rasterSpotReceiverGradient(normal:vec3f,planeDistance:f32,near:f32,far:f32,tanHalfAngle:f32)->vec2f{
  if(abs(planeDistance)<1e-6){return vec2f(0);}
  return vec2f(normal.x,-normal.y)*(-2.0*tanHalfAngle*near*far/((far-near)*planeDistance));
}
`;

/** Shared by the caster and receiver: conventional [0,1] shadow depth, reversed camera depth unchanged. */
export function rasterAoConsumerWGSL(precomputed=false,waterShadows=false):string { return /* wgsl */ `
${paramsWGSL}
${rasterReceiverPlaneWGSL}
const RASTER_VISIBILITY_WATER_SHADOWS:bool=${waterShadows};
// Complete map coverage proves scalar solid visibility. Liquid attenuation
// and unsupported lights retain all three transmission channels.
fn rasterVisibilityMonochrome()->bool{return !RASTER_VISIBILITY_WATER_SHADOWS&&(rasterLighting.control.w&4u)!=0u;}
@group(2) @binding(1) var rasterSunDepth:texture_depth_2d_array;
@group(2) @binding(2) var rasterSunSampler:sampler;
@group(2) @binding(3) var rasterContact:texture_2d<f32>;
@group(2) @binding(5) var rasterShadowVisibility:texture_2d<f32>;
var<private> rasterResolvedVisibility:vec2f;
var<private> rasterPixel:vec2f;
fn rasterSunDirection()->vec3f{return normalize(rasterLighting.sun.xyz);}
// Compare each bilinear texel with the receiver plane at that texel. Hardware
// PCF uses one depth for all four, requiring a slope-sized bias that discards
// close blockers. This retains the same four-texel footprint without that bias.
fn rasterLoadShadow(c:vec2i,layer:u32)->f32{
  let tile=rasterAtlasTile(layer);let size=i32(rasterMapResolution(layer));
  return textureLoad(rasterSunDepth,vec2i(tile.xy)+clamp(c,vec2i(0),vec2i(size-1)),i32(tile.z),0);
}
// WGSL gather returns bottom-left, bottom-right, top-right, top-left.
// Address the exact quad centre; the receiver's fractional weights remain
// explicit. Borders use clamped loads to keep neighbouring atlas tiles out.
fn rasterShadowQuad(base:vec2i,layer:u32)->vec4f{
  let size=i32(rasterMapResolution(layer));
  if(all(base>=vec2i(0))&&all(base+vec2i(1)<vec2i(size))){
    let tile=rasterAtlasTile(layer);
    let uv=(vec2f(tile.xy)+vec2f(base)+1.0)/vec2f(textureDimensions(rasterSunDepth));
    return textureGather(rasterSunDepth,rasterSunSampler,uv,i32(tile.z)).wzxy;
  }
  return vec4f(rasterLoadShadow(base,layer),rasterLoadShadow(base+vec2i(1,0),layer),
    rasterLoadShadow(base+vec2i(0,1),layer),rasterLoadShadow(base+vec2i(1),layer));
}
fn rasterCompareReceiverPlane(uv:vec2f,layer:i32,depth:f32,gradient:vec2f)->f32{
  let size=rasterMapResolution(u32(layer));let q=uv*size-.5;
  let base=vec2i(floor(q));let f=fract(q);var visibility=0.0;
  let quad=rasterShadowQuad(base,u32(layer));
  for(var y=0;y<2;y++){for(var x=0;x<2;x++){
    let c=clamp(base+vec2i(x,y),vec2i(0),vec2i(i32(rasterMapResolution(u32(layer)))-1));
    let offset=(vec2f(c)+.5)/size-uv;
    let receiver=depth+dot(gradient,offset);
    let weight=select(1.0-f.x,f.x,x==1)*select(1.0-f.y,f.y,y==1);
    visibility+=weight*select(0.0,1.0,receiver<=quad[u32(y*2+x)]);
  }}return visibility;
}
fn rasterSunBasis()->mat3x3f{
  let sun=rasterSunDirection();let helper=select(vec3f(0,1,0),vec3f(1,0,0),abs(sun.y)>.95);
  let right=normalize(cross(helper,sun));return mat3x3f(right,cross(sun,right),sun);
}
// App world coordinates center X/Z around zero; only Y starts at the floor.
fn rasterMapCenter(layer:u32)->vec3f{return select(vec3f(0,uniforms.container.y*.5,0),rasterLighting.farCenterExtent.xyz,layer==1u);}
fn rasterMapExtent(layer:u32)->f32{return select(max(length(uniforms.container.xyz)*.7,.1),rasterLighting.farCenterExtent.w,layer==1u);}
fn rasterShadowPosition(world:vec3f,layer:u32)->vec3f{
  let basis=rasterSunBasis();let delta=world-rasterMapCenter(layer);let extent=rasterMapExtent(layer);
  return vec3f(dot(delta,basis[0])/extent,dot(delta,basis[1])/extent,.5-dot(delta,basis[2])/rasterLighting.depthCell.x);
}
fn rasterSpotBasis(spot:RasterSpot)->mat3x3f{
  let forward=spot.directionTan.xyz;let helper=select(vec3f(0,1,0),vec3f(1,0,0),abs(forward.y)>.95);
  let right=normalize(cross(forward,helper));return mat3x3f(right,cross(right,forward),forward);
}
fn rasterSpotClip(world:vec3f,spot:RasterSpot)->vec4f{
  let basis=rasterSpotBasis(spot);let delta=world-spot.positionNear.xyz;
  let z=dot(delta,basis[2]);let near=spot.positionNear.w;let far=spot.rangeRadiusIndex.x;
  return vec4f(dot(delta,basis[0])/spot.directionTan.w,dot(delta,basis[1])/spot.directionTan.w,far*(z-near)/(far-near),z);
}
fn rasterSpotDistance(depth:f32,spot:RasterSpot)->f32{
  let near=spot.positionNear.w;let far=spot.rangeRadiusIndex.x;
  return near*far/max(far-depth*(far-near),1e-6);
}
// The blocker search must include the same local bilinear support used by
// filtering. A single centre texel can be clear while a neighboring leaf has
// nonzero comparison weight, incorrectly triggering the no-blocker shortcut.
// Weight the four local texels as one search sample; retain the outer disk.
fn rasterLocalBlocker(uv:vec2f,layer:u32,depth:f32,gradient:vec2f)->vec2f{
  let size=rasterMapResolution(layer);let q=uv*size-.5;
  let base=vec2i(floor(q));let f=fract(q);var result=vec2f(0);
  let quad=rasterShadowQuad(base,layer);
  for(var y=0;y<2;y++){for(var x=0;x<2;x++){
    let c=clamp(base+vec2i(x,y),vec2i(0),vec2i(i32(size)-1));
    let weight=select(1.0-f.x,f.x,x==1)*select(1.0-f.y,f.y,y==1);
    let raw=quad[u32(y*2+x)];
    let offset=(vec2f(c)+.5)/size-uv;
    if(weight>0.0&&raw<1.0&&raw-dot(gradient,offset)<depth){
      var blockerDepth=raw;
      if(layer>=2u){blockerDepth=rasterSpotDistance(raw,rasterLighting.spots[layer-2u]);}
      result+=vec2f(blockerDepth,1.0)*weight;
    }
  }}return result;
}
fn rasterSpotVisibility(position:vec3f,normal:vec3f,slot:u32)->f32{
  let spot=rasterLighting.spots[slot];let basis=rasterSpotBasis(spot);
  let distance=dot(position-spot.positionNear.xyz,basis[2]);
  let texel=2.0*max(distance,spot.positionNear.w)*spot.directionTan.w/rasterMapResolution(slot+2u);
  let biased=position;
  let clip=rasterSpotClip(biased,spot);if(clip.w<=spot.positionNear.w){return 1.0;}
  let p=clip.xyz/clip.w;let uv=p.xy*vec2f(.5,-.5)+.5;
  if(any(uv<vec2f(0))||any(uv>vec2f(1))||p.z>=1.0){return 1.0;}
  let offsets=array<vec2f,12>(vec2f(0,0),vec2f(-.32,.23),vec2f(.25,-.39),vec2f(-.43,-.32),vec2f(.60,.15),vec2f(-.09,.67),vec2f(-.69,.12),vec2f(.09,-.76),vec2f(.55,.63),vec2f(-.57,.62),vec2f(-.64,-.64),vec2f(.79,-.48));
  let lightNormal=transpose(basis)*normal;
  let gradient=rasterSpotReceiverGradient(lightNormal,dot(normal,biased-spot.positionNear.xyz),
    spot.positionNear.w,spot.rangeRadiusIndex.x,spot.directionTan.w);
  let receiver=max(spot.positionNear.w,clip.w-rasterLighting.depthCell.y*max(dry.tuningRays0.x,0.0));
  let depth=spot.rangeRadiusIndex.x*(receiver-spot.positionNear.w)/((spot.rangeRadiusIndex.x-spot.positionNear.w)*receiver)
    -2e-7;
  // Point lights already use hard shadows. One receiver-plane corrected
  // bilinear lookup preserves that model without a per-pixel native ray.
  // An area emitter's cube faces carry its disc radius in the light's lookup.
  var radius=spot.rangeRadiusIndex.y;
  if(spot.rangeRadiusIndex.w>0.0){
    radius=bitcast<f32>(rasterLighting.lightSlots[u32(spot.rangeRadiusIndex.z)].w);
    if(!(radius>0.0)){return rasterCompareReceiverPlane(uv,i32(slot+2u),depth,gradient);}
  }
  // Compare against the receiver plane, but measure the blocker at its actual
  // depth. A slope-corrected depth is not a physical occluder distance.
  // Perspective depth is nonlinear. Recover axial blocker distance before
  // estimating the finite emitter's contact-hardening penumbra in world units.
  let search=clamp(radius/max(texel,1e-6)*(clip.w-spot.positionNear.w)/spot.positionNear.w,2.0,96.0);
  let local=rasterLocalBlocker(uv,slot+2u,depth,gradient);
  var blocker=local.x;var count=local.y;
  for(var i=1u;i<12u;i++){
    let c=clamp(vec2i(uv*rasterMapResolution(slot+2u)+offsets[i]*search),vec2i(0),vec2i(i32(rasterMapResolution(slot+2u))-1));
    let offset=(vec2f(c)+.5)/rasterMapResolution(slot+2u)-uv;
    let raw=rasterLoadShadow(c,slot+2u);if(raw>=1.0){continue;}
    let d=raw-dot(gradient,offset);
    if(d<depth){blocker+=rasterSpotDistance(raw,spot);count+=1.0;}
  }
  if(count==0.0){return 1.0;}
  let blockerDistance=blocker/count;
  let penumbra=clamp(radius*(clip.w-blockerDistance)/max(blockerDistance*texel,1e-6),1.0,96.0);
  var visibility=0.0;
  for(var i=0u;i<12u;i++){
    let offset=offsets[i]*penumbra/rasterMapResolution(slot+2u);
    visibility+=rasterCompareReceiverPlane(uv+offset,i32(slot+2u),depth+dot(gradient,offset),gradient);
  }return visibility/12.0;
}
fn rasterPcf(position:vec3f,normal:vec3f,layer:u32)->f32{
  let texel=2.0*rasterMapExtent(layer)/f32(textureDimensions(rasterSunDepth).x);
  // The receiver stays on its actual surface. Global voxel / shadow-texel
  // normal offsets can step completely through finer imported leaf geometry.
  let biased=position;
  let p=rasterShadowPosition(biased,layer);let uv=p.xy*vec2f(.5,-.5)+.5;
  if(any(uv<vec2f(0))||any(uv>vec2f(1))||p.z<=0.0||p.z>=1.0){return 1.0;}
  // Blocker search and a bounded PCSS filter retain contact hardening. The
  // softness control is the same angular diameter used by the cone reference.
  let offsets=array<vec2f,12>(vec2f(0,0),vec2f(-.32,.23),vec2f(.25,-.39),vec2f(-.43,-.32),vec2f(.60,.15),vec2f(-.09,.67),vec2f(-.69,.12),vec2f(.09,-.76),vec2f(.55,.63),vec2f(-.57,.62),vec2f(-.64,-.64),vec2f(.79,-.48));
  let angular=tan(dry.tuningRays1.y*.5);
  let search=max(2.0,length(uniforms.container.xyz)*angular/texel);
  let gradient=rasterSunReceiverGradient(transpose(rasterSunBasis())*normal,rasterMapExtent(layer),rasterLighting.depthCell.x);
  // Preserve the explicit user bias; only a depth32 rounding allowance is
  // automatic. Plane correction handles slope instead of erasing contacts.
  let bias=max(2e-7,rasterLighting.depthCell.y*max(dry.tuningRays0.x,0.0)/rasterLighting.depthCell.x);
  let local=rasterLocalBlocker(uv,layer,p.z-bias,gradient);
  var blocker=local.x;var count=local.y;
  for(var i=1u;i<12u;i++){
    let c=clamp(vec2i(uv*f32(textureDimensions(rasterSunDepth).x)+offsets[i]*search),vec2i(0),vec2i(i32(textureDimensions(rasterSunDepth).x)-1));
    let offset=(vec2f(c)+.5)/f32(textureDimensions(rasterSunDepth).x)-uv;
    let raw=textureLoad(rasterSunDepth,c,i32(layer),0);if(raw>=1.0){continue;}
    let d=raw-dot(gradient,offset);
    if(d<p.z-bias){blocker+=raw;count+=1.0;}
  }
  if(count==0.0){return 1.0;}
  let penumbra=clamp((p.z-blocker/count)*rasterLighting.depthCell.x*angular/texel,1.0,48.0);
  let disk=array<vec2f,24>(vec2f(0.144338,0.000000),vec2f(-0.184342,0.168873),vec2f(0.028217,-0.321513),vec2f(0.232351,0.303061),vec2f(-0.426393,-0.075423),vec2f(0.403917,-0.256939),vec2f(-0.135102,0.502574),vec2f(-0.257655,-0.496099),vec2f(0.559008,0.204149),vec2f(-0.581555,0.240057),vec2f(0.280348,-0.599087),vec2f(0.207170,0.660490),vec2f(-0.624412,-0.361860),vec2f(0.732507,-0.161040),vec2f(-0.447038,0.635865),vec2f(-0.103276,-0.796974),vec2f(0.634013,0.534347),vec2f(-0.853183,0.035282),vec2f(0.622332,-0.619303),vec2f(-0.041636,0.900426),vec2f(-0.592151,-0.709594),vec2f(0.938032,0.126211),vec2f(-0.794793,0.552996),vec2f(0.217183,-0.965401));
  var visibility=0.0;
  for(var i=0u;i<24u;i++){
    let offset=disk[i]*penumbra/f32(textureDimensions(rasterSunDepth).x);
    visibility+=rasterCompareReceiverPlane(uv+offset,i32(layer),p.z+dot(gradient,offset)-bias,gradient);
  }return visibility/24.0;
}
fn rasterSunVisibility(position:vec3f,normal:vec3f)->f32{
  let near=rasterShadowPosition(position,0u);let edge=max(abs(near.x),abs(near.y));
  if(edge<.85){return rasterPcf(position,normal,0u);}
  let far=rasterPcf(position,normal,1u);if(edge>=.98){return far;}
  return mix(rasterPcf(position,normal,0u),far,smoothstep(.85,.98,edge));
}
fn rasterOctEncode(n:vec3f)->vec2f{
  let p=n/max(abs(n.x)+abs(n.y)+abs(n.z),1e-6);
  return select((1.0-abs(p.yx))*select(vec2f(-1),vec2f(1),p.xy>=vec2f(0)),p.xy,p.z>=0.0);
}
fn rasterOctDecode(p:vec2f)->vec3f{
  var n=vec3f(p,1.0-abs(p.x)-abs(p.y));let t=clamp(-n.z,0.0,1.0);
  n.x+=select(t,-t,n.x>=0.0);n.y+=select(t,-t,n.y>=0.0);return normalize(n);
}
fn rasterVisibilityAt(position:vec3f,normal:vec3f)->vec2f{
  ${precomputed ? "return rasterLoadVisibilityGuide();" : `if((rasterLighting.control.w&1u)!=0u){return rasterLoadVisibilityGuide();}
  let depth=length(position-uniforms.cameraPosition.xyz);let q=rasterPixel*.5-.75;let base=vec2i(floor(q));let f=fract(q);
  var total=vec2f(0.0);var weight=0.0;let dims=vec2i(textureDimensions(rasterContact));
  for(var y=0;y<2;y++){for(var x=0;x<2;x++){
    let c=clamp(base+vec2i(x,y),vec2i(0),dims-1);let v=textureLoad(rasterContact,c,0);
    let bilinear=select(1.0-f.x,f.x,x==1)*select(1.0-f.y,f.y,y==1);
    let tolerance=max(depth*.005,rasterLighting.depthCell.y*.5);
    let w=bilinear*exp(-abs(v.y-depth)/max(tolerance,1e-4))*pow(max(dot(normal,rasterOctDecode(v.zw)),0.0),8.0);
    total+=vec2f(v.x,textureLoad(rasterShadowVisibility,c,0).x)*w;weight+=w;
  }}
  if(weight>1e-4){return total/weight;}
  // A subpixel voxel face may be absent from all four reduced samples. Fully
  // lit is not a valid reconstruction there: it punches white pinholes into
  // both shadows and AO. Evaluate only those receivers at their actual pixel.
  var contact=1.0;var shadow=1.0;
  if((dry.materialPublication.w&1u)!=0u){contact=min(rasterHorizonVisibility(rasterPixel,position,normal),rasterCoarseVisibility(position,normal));}
  if((dry.materialPublication.w&2u)!=0u){shadow=rasterSunVisibility(position,normal);}
  return vec2f(contact,shadow);`}
}
fn rasterContactVisibility()->vec3f{
  if((dry.materialPublication.w&1u)==0u){return vec3f(1);}
  // Contrast the existing horizon/coarse result, without adding visibility
  // work. Open sky stays at one, and the AO strength switch still wins.
  let visibility=pow(clamp(rasterResolvedVisibility.x,0.0,1.0),max(1.0,rasterLighting.depthCell.z));
  return vec3f(mix(1.0,visibility,dry.tuningRays0.w));
}
${rasterLightVisibilityWGSL}
`; }

/** Local estimator shared with the GPU reconstruction regression fixture. */
export const rasterHorizonWGSL = /* wgsl */ `
${rasterHorizonBudgetWGSL}
${rasterHorizonImportanceWGSL}
fn rasterWorldAt(pixel:vec2f,depth:f32)->vec3f{
  let camera=dryRasterPrimaryCamera();let ndc=pixel/uniforms.viewport.xy*vec2f(2,-2)+vec2f(-1,1);
  return camera[0]+normalize(camera[1]+camera[2]*ndc.x*uniforms.viewport.x/max(uniforms.viewport.y,1.0)*cameraTanHalfFov()+camera[3]*ndc.y*cameraTanHalfFov())*depth;
}
// Stable local contact AO, shared by the reduced pass and uncovered receivers.
// Integrate the maximum obscured elevation per azimuth. Squaring each horizon
// erased moderate contact angles; apply contrast to visibility after averaging.
fn rasterHorizonVisibility(pixel:vec2f,position:vec3f,normal:vec3f)->f32{
  let fullDims=vec2i(textureDimensions(drySplitGeometryRead));
  let radius=dryContactVisibilityRadius();
  let receiverDistance=length(position-uniforms.cameraPosition.xyz);let radiusSquared=radius*radius;
  let viewDepth=dot(position-uniforms.cameraPosition.xyz,normalize(uniforms.cameraTarget.xyz-uniforms.cameraPosition.xyz));
  let footprint=rasterHorizonProjectedRadius(radius,viewDepth,uniforms.viewport.y,cameraTanHalfFov());
  let projected=clamp(footprint,2.0,160.0);
  let farTaps=u32(clamp(rasterLighting.depthCell.w,0.0,36.0));
  let stride=f32(rasterVisibilityStride());
  let budget=rasterHorizonReceiverBudget(pixel/stride,projected/stride,farTaps,rasterHorizonRange(rasterAoRange.xy));
  if(farTaps==0u&&budget==0.0){return 1.0;}
  var occlusion=0.0;
  // Six azimuths with nested quadratic distance samples. A small tangent bias prevents
  // the receiver plane and fitted-normal noise from darkening themselves.
  for(var direction=0u;direction<6u;direction++){
    let angle=(f32(direction)+.5)*6.28318530718/6.0;let axis=vec2f(cos(angle),sin(angle));var horizon=0.0;
    for(var step=1u;step<=6u;step++){
      let stepWeight=rasterHorizonStepWeight(direction,step,budget,farTaps);if(stepWeight==0.0){continue;}
      let fraction=f32(step)/6.0;let tap=vec2i(round(pixel-.5+axis*max(1.0,projected*fraction*fraction)));
      if(any(tap<vec2i(0))||any(tap>=fullDims)){continue;}
      let sample=drySplitGeometryAt(tap);if(!(sample.w<DRY_MISS)){continue;}
      if((rasterLighting.control.w&1u)!=0u){
        // Reverse triangle inequality: no direction reconstruction is needed
        // when radial separation alone proves the tap is outside the AO ball.
        if(abs(sample.w-receiverDistance)>radius+1e-4){continue;}
        let delta=rasterWorldAt(vec2f(tap)+.5,sample.w)-position;
        let distanceSquared=dot(delta,delta);let height=dot(normal,delta);
        // Back-hemisphere samples cannot raise the horizon. This also avoids
        // a square root and normalization over large coplanar receivers.
        if(height<=0.0||distanceSquared<1e-10||distanceSquared>=radiusSquared){continue;}
        let cosine=max(height*inverseSqrt(distanceSquared)-.08,0.0);
        horizon=max(horizon,cosine*(1.0-distanceSquared/radiusSquared)*stepWeight);continue;
      }
      let delta=rasterWorldAt(vec2f(tap)+.5,sample.w)-position;let distance=length(delta);
      if(distance<1e-5||distance>=radius){continue;}
      let cosine=max(dot(normal,delta/distance)-.08,0.0);
      horizon=max(horizon,cosine*(1.0-distance*distance/(radius*radius))*stepWeight);
    }occlusion+=horizon;
  }
  return pow(clamp(1.0-occlusion/6.0,0.0,1.0),2.0);
}
`;

/** Bounded world-opacity lookups, with no screen dependency or temporal history. */
export const rasterCoarseAoWGSL = /* wgsl */ `
fn rasterCoarseVisibility(position:vec3f,normal:vec3f)->f32{
  let strength=rasterLighting.sun.w;
  if(strength<=0.0||!dryNodeMipReady()){return 1.0;}
  let cell=max(dry.mapping.cellSize.x,max(dry.mapping.cellSize.y,dry.mapping.cellSize.z));
  let minimumVoxel=cell*exp2(f32(dryNodeMipOpacityLevelFloor()));
  let radius=max(minimumVoxel*4.0,dryContactVisibilityRadius());
  let helper=select(vec3f(0,1,0),vec3f(1,0,0),abs(normal.y)>.9);
  let tangent=normalize(cross(helper,normal));let bitangent=cross(normal,tangent);
  let origin=position+normal*cell*.5;
  var visibility=0.0;
  for(var direction=0u;direction<3u;direction++){
    let angle=(f32(direction)+.5)*2.09439510239;
    let ray=normalize(normal+(tangent*cos(angle)+bitangent*sin(angle))*1.25);
    var transmission=1.0;
    var nearbyVisibility=1.0;
    var cache=DryNodeMipPageCache(vec3u(0u),0xffffffffu,vec3u(0u),0u,0u,0xffffffffu,0u);
    for(var shell=0u;shell<2u;shell++){
      // Use six of the former eight lookups: one nearby contact sample and one
      // broad canopy sample per azimuth, rather than adding another AO pass.
      let distance=radius*select(2.0,2.0/3.0,shell==0u);
      // A trilinear opacity lookup includes whole mip voxels, extending up to
      // 1.5 voxel widths from the query point on each axis. Keep that support
      // in front of the receiver plane, including on diagonal walls.
      let clearance=dot(normal,ray)*distance+cell*.5;
      let diameter=min(distance*.8,clearance*.9/(1.5*dot(abs(normal),vec3f(1))));
      let lod=max(0.0,floor(log2(diameter/cell)));
      if(minimumVoxel>diameter){continue;}
      let sample=dryNodeMipAt(origin+ray*distance,lod,&cache);
      if(sample.valid==0u){return 1.0;}
      // Mean occupancy retains the gaps between leaves. Max occupancy would
      // turn a sparse canopy into an opaque shell.
      let density=clamp(sample.sample.solidMean,0.0,1.0);
      if(shell==0u){nearbyVisibility=1.0-density*(2.0/3.0);}
      else{
        // Distant dense surfaces cannot supply a reliable horizon from one
        // volume tap. Keep the broad term for sparse canopy only.
        let sparseWeight=1.0-smoothstep(.15,.5,density);
        transmission=mix(1.0,exp(-density*distance/(cell*exp2(lod))*2.0),sparseWeight);
      }
    }
    visibility+=min(nearbyVisibility,transmission);
  }
  return mix(1.0,visibility/3.0,strength);
}
`;

/**
 * The input guard of a partial deferred re-shade (webgpu-svo-dry-scene.ts). Only the pixels inside `shade` are relit;
 * the rest keep last frame's lighting, so nothing they read may have changed. Drawn geometry changes only inside the
 * shade (the retained primary's redraw), so the rest can differ only through the visibility the material shader reads:
 * its own guide texel, and the atlas texels of its reduced quad and exact coordinate in every light layer (as
 * rasterLoadVisibilityGuide and the light loaders address them). Each pixel outside the shade compares exactly those
 * with last frame's copies; any difference redraws the whole frame through the indirect draw.
 */
const rasterShadeGuardWGSL = /* wgsl */ `
@group(2) @binding(25) var<uniform> rasterShadeRect:vec4i;
@group(2) @binding(26) var<storage,read_write> rasterShadeFullFrame:array<atomic<u32>,4>;
@group(2) @binding(27) var rasterShadeGuideNow:texture_2d<u32>;
@group(2) @binding(28) var rasterShadeGuidePrevious:texture_2d<u32>;
@group(2) @binding(29) var rasterShadeLightNow:texture_2d_array<u32>;
@group(2) @binding(30) var rasterShadeLightPrevious:texture_2d_array<u32>;
fn rasterShadeLightChanged(c:vec2i,layer:i32)->bool{
  return textureLoad(rasterShadeLightNow,c,layer,0).x!=textureLoad(rasterShadeLightPrevious,c,layer,0).x;
}
@compute @workgroup_size(8,8) fn rasterShadeGuardMain(@builtin(global_invocation_id) id:vec3u){
  let dims=vec2i(textureDimensions(rasterShadeGuideNow));let pixel=vec2i(id.xy);
  if(any(pixel>=dims)){return;}
  if(all(pixel>=rasterShadeRect.xy)&&all(pixel<rasterShadeRect.zw)){return;}
  var changed=any(textureLoad(rasterShadeGuideNow,pixel,0).xy!=textureLoad(rasterShadeGuidePrevious,pixel,0).xy);
  let stride=f32(rasterVisibilityStride());let base=vec2i(floor((vec2f(pixel)+.5-(floor(stride*.5)+.5))/stride));
  // The consumer clamps its quad to the reduced lattice; a gathered quad reads the atlas unclamped.
  let reduced=(dims+vec2i(i32(stride))-1)/i32(stride);let atlas=vec2i(textureDimensions(rasterShadeLightNow));
  let exact=rasterAtlasCoordinate(pixel);
  for(var layer=0;layer<i32(textureNumLayers(rasterShadeLightNow));layer++){
    changed=changed||rasterShadeLightChanged(exact,layer);
    for(var y=0;y<2;y++){for(var x=0;x<2;x++){
      let c=base+vec2i(x,y);
      changed=changed||rasterShadeLightChanged(clamp(c,vec2i(0),reduced-1),layer)||rasterShadeLightChanged(clamp(c,vec2i(0),atlas-1),layer);
    }}
  }
  if(changed){atomicMax(&rasterShadeFullFrame[0],3u);atomicMax(&rasterShadeFullFrame[1],1u);}
}
`;

/** Cells per side of a sun map's caster coverage grid (RASTER_TEMPORAL_MASK_WORDS per layer). */
const RASTER_TEMPORAL_MASK_GRID = 64;
const RASTER_TEMPORAL_MASK_WORDS = RASTER_TEMPORAL_MASK_GRID * RASTER_TEMPORAL_MASK_GRID * 2;
const RASTER_TEMPORAL_MAX_SPHERES = 64;
const RASTER_TEMPORAL_MAX_LIGHTS = 4;
/** redraw vec4i, counts vec4u, lights, spheres. */
const RASTER_TEMPORAL_PARAM_BYTES = 32 + 16 * (RASTER_TEMPORAL_MAX_LIGHTS + RASTER_TEMPORAL_MAX_SPHERES);

/**
 * Temporal tile reuse of the shadow filtering and AO producers. A frame whose view, parameters and static shadow maps
 * are unchanged from the last produced frame, and whose primary was retained outside its redraw rectangle, recomputes
 * only the 16x16 tiles whose inputs can have changed. All other tiles keep last frame's outputs, which are what a full
 * recompute would write (unwritten misses included: no path writes them). A pixel is dirty when, for what the producers
 * read for it:
 * - its drawn geometry or any geometry its horizon AO taps reach (its projected radius, as rasterHorizonVisibility
 *   computes it) lies in the redraw rectangle, or its AO importance texels (level zero and the footprint mip) cover the
 *   reduced quads the redraw changes;
 * - its sun-map footprint (blocker search, PCSS disk and bilinear support, both sun layers) meets a cell the moving
 *   triangle casters cover now or covered last frame (rasterCasterMaskMain);
 * - its ray toward any directional light meets a rigid body's sphere now or last frame (the body ray test);
 * - the AO footprint normalisation changed (the range guard), or the seam refinement is on: then every tile is.
 * The edge producer reads the reduced quad around each pixel, so a dirty tile also dirties its eight neighbours.
 */
const rasterTemporalTilesWGSL = /* wgsl */ `
struct RasterTemporal { redraw:vec4i, counts:vec4u, lights:array<vec4f,${RASTER_TEMPORAL_MAX_LIGHTS}>, spheres:array<vec4f,${RASTER_TEMPORAL_MAX_SPHERES}> }
@group(2) @binding(31) var<uniform> rasterTemporal:RasterTemporal;
@group(2) @binding(32) var<storage,read> rasterCasterMaskNow:array<u32>;
@group(2) @binding(33) var<storage,read> rasterCasterMaskPrevious:array<u32>;
@group(2) @binding(34) var<storage,read_write> rasterTemporalSelf:array<u32>;
@group(2) @binding(35) var<storage,read> rasterTemporalRangeChanged:array<u32,4>;
var<workgroup> rasterTemporalDirty:atomic<u32>;
var<workgroup> rasterTemporalBounds:array<atomic<i32>,8>;
// Chebyshev pixel distance from c to the half-open rectangle [r.xy, r.zw); zero inside.
fn rasterTemporalRectDistance(c:vec2i,r:vec4i)->i32{let d=max(max(r.xy-c,c-(r.zw-1)),vec2i(0));return max(d.x,d.y);}
fn rasterTemporalPixelDirty(c:vec2i,changedLo:vec2i,changedHi:vec2i)->bool{
  let redraw=rasterTemporal.redraw;
  // Geometry, identity and the reduced quads around the redrawn pixels.
  if(rasterTemporalRectDistance(c,redraw)<=4){return true;}
  let g=drySplitGeometryAt(c);if(!(g.w<DRY_MISS)||dot(g.xyz,g.xyz)<.1){return false;}
  let pixel=vec2f(c)+.5;let position=rasterWorldAt(pixel,g.w);
  if((dry.materialPublication.w&1u)!=0u){
    let radius=dryContactVisibilityRadius();
    let viewDepth=dot(position-uniforms.cameraPosition.xyz,normalize(uniforms.cameraTarget.xyz-uniforms.cameraPosition.xyz));
    let projected=clamp(rasterHorizonProjectedRadius(radius,viewDepth,uniforms.viewport.y,cameraTanHalfFov()),2.0,160.0);
    if(f32(rasterTemporalRectDistance(c,redraw))<=projected+2.0){return true;}
    let stride=f32(rasterVisibilityStride());let coordinate=pixel/stride;
    if(all(vec2i(coordinate)>=changedLo)&&all(vec2i(coordinate)<=changedHi)){return true;}
    if(u32(clamp(rasterLighting.depthCell.w,0.0,36.0))<24u){
      let support=projected/stride+.5;
      let level=min(u32(ceil(log2(max(1.0,2.0*support)))),textureNumLevels(rasterAoImportance)-1u);
      let scale=i32(exp2(f32(level)));let dims=vec2i(textureDimensions(rasterAoImportance,level));
      let lo=clamp(vec2i(floor((coordinate-support)/f32(scale))),vec2i(0),dims-1);
      let hi=clamp(vec2i(floor((coordinate+support)/f32(scale))),vec2i(0),dims-1);
      if(all(hi>=min(changedLo/scale,dims-1))&&all(lo<=min(changedHi/scale,dims-1))){return true;}
    }
  }
  let cell=max(dry.mapping.cellSize.x,max(dry.mapping.cellSize.y,dry.mapping.cellSize.z));
  for(var s=0u;s<rasterTemporal.counts.x;s++){
    let sphere=rasterTemporal.spheres[s];let r=sphere.w*1.02+4.0*cell;let o=sphere.xyz-position;let o2=dot(o,o);
    if(o2<=r*r){return true;}
    for(var l=0u;l<rasterTemporal.counts.y;l++){
      let t=dot(o,rasterTemporal.lights[l].xyz);
      if(t>=0.0&&o2-t*t<=r*r){return true;}
    }
  }
  if((dry.materialPublication.w&2u)!=0u){
    let size=f32(rasterLighting.control.w>>16u);
    for(var layer=0u;layer<2u;layer++){
      let p=rasterShadowPosition(position,layer);
      let t=vec2i(clamp(floor((p.xy*vec2f(.5,-.5)+.5)*size),vec2f(-1e6),vec2f(1e6)));
      atomicMin(&rasterTemporalBounds[layer*4u],t.x);atomicMin(&rasterTemporalBounds[layer*4u+1u],t.y);
      atomicMax(&rasterTemporalBounds[layer*4u+2u],t.x);atomicMax(&rasterTemporalBounds[layer*4u+3u],t.y);
    }
  }
  return false;
}
@compute @workgroup_size(8,8) fn rasterTemporalSelfMain(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_id) local:vec3u,@builtin(local_invocation_index) lane:u32){
  if(lane==0u){
    atomicStore(&rasterTemporalDirty,select(0u,1u,rasterTemporalRangeChanged[0]!=0u||(dry.materialPublication.w&128u)!=0u));
    for(var i=0u;i<2u;i++){atomicStore(&rasterTemporalBounds[i*4u],0x7fffffff);atomicStore(&rasterTemporalBounds[i*4u+1u],0x7fffffff);
      atomicStore(&rasterTemporalBounds[i*4u+2u],-0x7fffffff);atomicStore(&rasterTemporalBounds[i*4u+3u],-0x7fffffff);}
  }
  workgroupBarrier();
  let dims=vec2i(textureDimensions(drySplitGeometryRead));
  // The importance texels the redraw can change: each reduced texel's importance reads its aligned 2x2 reduced quad.
  let redraw=rasterTemporal.redraw;
  let changedLo=max(vec2i(0),redraw.xy/2-vec2i(1))&vec2i(~1);let changedHi=(redraw.zw/2+vec2i(1))|vec2i(1);
  let origin=(vec2i(group.xy)*8+vec2i(local.xy))*2;var dirty=false;
  for(var y=0;y<2;y++){for(var x=0;x<2;x++){
    let c=origin+vec2i(x,y);if(any(c>=dims)){continue;}
    dirty=dirty||rasterTemporalPixelDirty(c,changedLo,changedHi);
  }}
  if(dirty){atomicStore(&rasterTemporalDirty,1u);}
  workgroupBarrier();
  if(atomicLoad(&rasterTemporalDirty)==0u&&(dry.materialPublication.w&2u)!=0u){
    // The tile's sun-map footprint: blocker search (0.79 of the search radius), the PCSS disk (at most 48 texels)
    // and the bilinear quads, against the caster cells changed since last frame.
    let size=f32(rasterLighting.control.w>>16u);let cellTexels=max(1,i32(size)/${RASTER_TEMPORAL_MASK_GRID});
    for(var layer=0u;layer<2u;layer++){
      let lo=vec2i(atomicLoad(&rasterTemporalBounds[layer*4u]),atomicLoad(&rasterTemporalBounds[layer*4u+1u]));
      let hi=vec2i(atomicLoad(&rasterTemporalBounds[layer*4u+2u]),atomicLoad(&rasterTemporalBounds[layer*4u+3u]));
      if(any(hi<lo)){continue;}
      let texel=2.0*rasterMapExtent(layer)/size;
      let search=max(2.0,length(uniforms.container.xyz)*tan(dry.tuningRays1.y*.5)/texel);
      let reach=i32(ceil(max(search,48.0)))+4;
      let cellLo=clamp(max(lo-vec2i(reach),vec2i(0))/cellTexels,vec2i(0),vec2i(${RASTER_TEMPORAL_MASK_GRID - 1}));
      let cellHi=clamp(max(hi+vec2i(reach),vec2i(0))/cellTexels,vec2i(0),vec2i(${RASTER_TEMPORAL_MASK_GRID - 1}));
      let span=cellHi-cellLo+1;let count=u32(span.x*span.y);
      for(var i=lane;i<count;i+=64u){
        let cell=cellLo+vec2i(i32(i)%span.x,i32(i)/span.x);
        let word=layer*${RASTER_TEMPORAL_MASK_GRID * RASTER_TEMPORAL_MASK_GRID}u+u32(cell.y*${RASTER_TEMPORAL_MASK_GRID}+cell.x);
        if((rasterCasterMaskNow[word]|rasterCasterMaskPrevious[word])!=0u){atomicStore(&rasterTemporalDirty,1u);}
      }
    }
  }
  workgroupBarrier();
  if(lane==0u){rasterTemporalSelf[group.y*((u32(dims.x)+15u)/16u)+group.x]=atomicLoad(&rasterTemporalDirty);}
}
// The edge producer reads the reduced quad around each pixel, one reduced texel into the neighbouring tiles.
@compute @workgroup_size(64) fn rasterTemporalListMain(@builtin(global_invocation_id) id:vec3u){
  let dims=textureDimensions(drySplitGeometryRead);let columns=(dims.x+15u)/16u;let rows=(dims.y+15u)/16u;
  if(id.x>=columns*rows){return;}
  let tile=vec2i(i32(id.x%columns),i32(id.x/columns));var dirty=false;
  for(var y=-1;y<=1;y++){for(var x=-1;x<=1;x++){
    let n=tile+vec2i(x,y);if(any(n<vec2i(0))||n.x>=i32(columns)||n.y>=i32(rows)){continue;}
    dirty=dirty||rasterTemporalSelf[u32(n.y)*columns+u32(n.x)]!=0u;
  }}
  if(dirty){let index=atomicAdd(&rasterTileRequestsOutput[0],1u);atomicStore(&rasterTileRequestsOutput[4u+index],id.x);}
}
`;

export function rasterAoProducerWGSL(backdrop: boolean): string {
  return /* wgsl */ `
@group(2) @binding(4) var rasterContactOutput:texture_storage_2d<rgba16float,write>;
@group(2) @binding(6) var rasterShadowOutput:texture_storage_2d<r32float,write>;
// What this frame's shadow passes redraw, written by the cache check: the
// whole maps, or the box of finest cells the mesh re-extracted bricks in. The
// box's casters are drawn from a list, or tested a vertex at a time when
// there are too many to list.
struct RasterShadowRedraw { minimum:vec4u, maximum:vec4u }
@group(2) @binding(7) var<uniform> rasterShadowRedraw:RasterShadowRedraw;
@group(2) @binding(8) var<storage,read_write> rasterShadowCasterOutput:array<u32>;
@group(2) @binding(9) var<storage,read_write> rasterShadowCache:array<atomic<u32>>;
@group(2) @binding(10) var<storage,read> rasterShadowCasters:array<u32>;
fn rasterShadowRedrawWhole()->bool{return rasterShadowRedraw.minimum.w==${REDRAW.whole}u;}
// A rectangle of a map that holds a box: xy its centre, zw its half size. A
// sun map is an affine view, so the box's centre and half extent project to
// it. A spot map is a perspective one, bounded here through the box's sphere.
fn rasterShadowRectangle(centre:vec3f,half:vec3f,layer:u32)->vec4f{
  if(layer<2u){
    let basis=rasterSunBasis();let extent=rasterMapExtent(layer);
    return vec4f(rasterShadowPosition(centre,layer).xy,dot(abs(basis[0]),half)/extent,dot(abs(basis[1]),half)/extent);
  }
  let spot=rasterLighting.spots[layer-2u];let basis=rasterSpotBasis(spot);let delta=centre-spot.positionNear.xyz;
  let radius=length(half);let depth=dot(delta,basis[2]);
  // A sphere that reaches the light's near plane may land anywhere in the map.
  if(depth-radius<=spot.positionNear.w){return vec4f(0,0,1,1);}
  let across=vec2f(dot(delta,basis[0]),dot(delta,basis[1]));
  let near=(depth-radius)*spot.directionTan.w;let far=(depth+radius)*spot.directionTan.w;
  let low=min((across-radius)/near,(across-radius)/far);let high=max((across+radius)/near,(across+radius)/far);
  return vec4f((low+high)*.5,(high-low)*.5);
}
// The redrawn box in world space, a margin past the bricks: a smooth surface
// moves vertices of the bricks around the ones it re-extracts.
fn rasterShadowRedrawCentre()->vec3f{
  return dry.mapping.worldOrigin+(vec3f(rasterShadowRedraw.minimum.xyz)+vec3f(rasterShadowRedraw.maximum.xyz))*.5*dry.mapping.cellSize;
}
fn rasterShadowRedrawHalf()->vec3f{
  return (vec3f(rasterShadowRedraw.maximum.xyz-rasterShadowRedraw.minimum.xyz)*.5+vec3f(2.0))*dry.mapping.cellSize;
}
// The rectangle a partial redraw clears: the redraw's, two texels wider each
// way for rasterization. Every caster over it must be drawn again.
fn rasterShadowClearedRectangle(layer:u32)->vec4f{
  let redraw=rasterShadowRectangle(rasterShadowRedrawCentre(),rasterShadowRedrawHalf(),layer);
  return vec4f(redraw.xy,redraw.zw+vec2f(4.0/rasterShadowMapSize()));
}
// Whether a quad casts into the redrawn rectangle of a map.
fn rasterShadowCasterRedrawn(quad:SurfaceQuad,layer:u32)->bool{
  // A triangle's points are offsets from its origin: up to eight extents for
  // a dual one, and half an extent past its cell for an inflated contour.
  var span=vec3f(meshQuadExtent(quad));var middle=vec3f(meshQuadOrigin(quad))+span*.5;
  if(meshDualTriangle(quad)){middle=vec3f(meshQuadOrigin(quad))+span*4.0;span*=8.0;}else if(meshTriangle(quad)){span*=2.0;}
  let caster=rasterShadowRectangle(dry.mapping.worldOrigin+middle*dry.mapping.cellSize,span*.5*dry.mapping.cellSize,layer);
  let redraw=rasterShadowClearedRectangle(layer);
  return all(abs(caster.xy-redraw.xy)<=caster.zw+redraw.zw);
}
// List the casters of a partial redraw: the quads over the redrawn rectangle
// of any map. A fixed direct dispatch over the arena's capacity, so the
// passes that follow run a vertex shader for those quads and no others.
var<workgroup> rasterShadowCasterCount:atomic<u32>;
var<workgroup> rasterShadowCasterBase:u32;
@compute @workgroup_size(64)
fn rasterShadowCastersMain(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
  if(lane==0u){atomicStore(&rasterShadowCasterCount,0u);}
  workgroupBarrier();
  let index=id.x+id.y*65535u*64u;
  var listed=false;
  if(rasterShadowRedraw.minimum.w==${REDRAW.listed}u&&index<meshHeader[${M.frontCursor}]){
    let quad=meshDrawnQuad(index);
    if(!meshQuadDead(quad)&&meshQuadLevel(quad.face)==0u){
      for(var layer=0u;layer<2u+rasterLighting.control.z;layer+=1u){listed=listed||rasterShadowCasterRedrawn(quad,layer);}
    }
  }
  var rank=0u;if(listed){rank=atomicAdd(&rasterShadowCasterCount,1u);}
  workgroupBarrier();
  if(lane==0u){
    let count=atomicLoad(&rasterShadowCasterCount);
    rasterShadowCasterBase=0u;
    if(count!=0u){
      rasterShadowCasterBase=atomicAdd(&rasterShadowCache[${CACHE.listed}],count);
      // Past the list the redraw falls back to testing every quad's vertices.
      if(rasterShadowCasterBase+count>arrayLength(&rasterShadowCasterOutput)){
        atomicStore(&rasterShadowCache[${CACHE.overflowed}],1u);rasterShadowCasterBase=0xffffffffu;
      }
    }
  }
  workgroupBarrier();
  if(listed&&rasterShadowCasterBase!=0xffffffffu){rasterShadowCasterOutput[rasterShadowCasterBase+rank]=index;}
}
@vertex fn rasterShadowVertex(@builtin(vertex_index) vertex:u32,@builtin(instance_index) instance:u32)->@builtin(position) vec4f{
  // A whole redraw deliberately enumerates the complete front arena, never camera-visible indices.
  let mode=rasterShadowRedraw.minimum.w;
  var drawn=instance;if(mode==${REDRAW.listed}u){drawn=rasterShadowCasters[instance];}
  let quad=meshDrawnQuad(drawn);let face=meshQuadFace(quad.face);let axis=face/2u;let u=(axis+1u)%3u;let v=(axis+2u)%3u;
  let corners=array<vec2u,4>(vec2u(1,0),vec2u(1,1),vec2u(0,0),vec2u(0,1));
  let corner=select(corners[vertex],corners[vertex].yx,(face&1u)==0u);var lattice=meshQuadOrigin(quad);lattice[u]+=corner.x*quad.extent[u];lattice[v]+=corner.y*quad.extent[v];
  var world=dry.mapping.worldOrigin+vec3f(lattice)*dry.mapping.cellSize;
  if(meshTriangle(quad)){world=dry.mapping.worldOrigin+(vec3f(meshQuadOrigin(quad))+meshTrianglePoint(quad,min(vertex,2u))*vec3f(meshQuadExtent(quad)))*dry.mapping.cellSize;}
  let layer=rasterLighting.control.y;
  var clip=vec4f(rasterShadowPosition(world,min(layer,1u)),1);
  if(layer>=2u){clip=rasterSpotClip(world,rasterLighting.spots[layer-2u]);}
  // Level zero is the complete geometric surface; other levels duplicate it.
  if(meshQuadDead(quad)||meshQuadLevel(quad.face)!=0u){return vec4f(0,0,0,1);}
  // Only the redrawn rectangle was cleared, so only casters over it are drawn
  // again. One that also reaches outside it writes there what is already there.
  if(mode!=${REDRAW.whole}u&&!rasterShadowCasterRedrawn(quad,layer)){return vec4f(0,0,0,1);}
  return clip;
}
struct RasterTriangleCaster { origin:vec4f }
@group(3) @binding(0) var<storage,read> rasterCasterPositions:array<vec4f>;
@group(3) @binding(1) var<storage,read> rasterCasterTriangles:array<vec4u>;
@group(3) @binding(2) var<uniform> rasterTriangleCaster:RasterTriangleCaster;
struct RasterTriangleShadowVertex { @builtin(position) position:vec4f, @location(0) world:vec3f }
@vertex fn rasterTriangleShadowVertex(@builtin(vertex_index) vertex:u32)->RasterTriangleShadowVertex{
  let world=rasterCasterPositions[rasterCasterTriangles[vertex/3u][vertex%3u]].xyz+rasterTriangleCaster.origin.xyz;
  let layer=rasterLighting.control.y;
  if(layer>=2u){return RasterTriangleShadowVertex(rasterSpotClip(world,rasterLighting.spots[layer-2u]),world);}
  return RasterTriangleShadowVertex(vec4f(rasterShadowPosition(world,layer),1),world);
}
// The sun-map cells a moving triangle caster can draw into this frame (temporal tile reuse): each triangle's texel
// box in both sun layers, one texel wider for rasterization, marks the cells it meets. origin.w is the triangle count.
@group(1) @binding(60) var<storage,read_write> rasterCasterMaskOutput:array<atomic<u32>>;
@compute @workgroup_size(64) fn rasterCasterMaskMain(@builtin(global_invocation_id) id:vec3u){
  let triangle=id.y*65535u*64u+id.x;if(f32(triangle)>=rasterTriangleCaster.origin.w){return;}
  let size=f32(rasterLighting.control.w>>16u);let cellTexels=max(1.0,floor(size/${RASTER_TEMPORAL_MASK_GRID}.0));
  for(var layer=0u;layer<2u;layer++){
    var lo=vec2f(1e9);var hi=vec2f(-1e9);
    for(var v=0u;v<3u;v++){
      let world=rasterCasterPositions[rasterCasterTriangles[triangle][v]].xyz+rasterTriangleCaster.origin.xyz;
      let t=(rasterShadowPosition(world,layer).xy*vec2f(.5,-.5)+.5)*size;lo=min(lo,t);hi=max(hi,t);
    }
    if(any(hi< vec2f(-1.0))||any(lo>vec2f(size+1.0))){continue;}
    let cellLo=vec2i(clamp(floor((lo-1.0)/cellTexels),vec2f(0),vec2f(${RASTER_TEMPORAL_MASK_GRID - 1})));
    let cellHi=vec2i(clamp(floor((hi+1.0)/cellTexels),vec2f(0),vec2f(${RASTER_TEMPORAL_MASK_GRID - 1})));
    for(var y=cellLo.y;y<=cellHi.y;y++){for(var x=cellLo.x;x<=cellHi.x;x++){
      atomicStore(&rasterCasterMaskOutput[layer*${RASTER_TEMPORAL_MASK_GRID * RASTER_TEMPORAL_MASK_GRID}u+u32(y*${RASTER_TEMPORAL_MASK_GRID}+x)],1u);
    }}
  }
}
@fragment fn rasterTriangleShadowFragment(input:RasterTriangleShadowVertex)->@builtin(frag_depth) f32{
  let layer=rasterLighting.control.y;
  if(layer>=2u){let spot=rasterLighting.spots[layer-2u];if(spot.rangeRadiusIndex.w>0.0&&distance(input.world,spot.positionNear.xyz)<=spot.rangeRadiusIndex.y){discard;}}
  return input.position.z;
}
@vertex fn rasterShadowClearVertex(@builtin(vertex_index) vertex:u32)->@builtin(position) vec4f{
  let p=array<vec2f,6>(vec2f(-1,-1),vec2f(1,-1),vec2f(-1,1),vec2f(-1,1),vec2f(1,-1),vec2f(1,1));
  let layer=rasterLighting.control.y;
  if(rasterShadowRedrawWhole()){return vec4f(p[vertex],1,1);}
  let cleared=rasterShadowClearedRectangle(layer);
  return vec4f(cleared.xy+p[vertex]*cleared.zw,1,1);
}
// Cull only the same radial emitter envelope excluded by direct-light rays.
@fragment fn rasterShadowOpaqueFragment(@builtin(position) pixel:vec4f)->@builtin(frag_depth) f32{
  let layer=rasterLighting.control.y;
  if(layer>=2u){let spot=rasterLighting.spots[layer-2u];if(spot.rangeRadiusIndex.w>0.0){
    let uv=(pixel.xy-vec2f(rasterAtlasTile(layer).xy))/rasterShadowMapSize()*2.0-1.0;
    let distance=rasterSpotDistance(pixel.z,spot)*sqrt(1.0+dot(uv,uv));
    if(distance<=spot.rangeRadiusIndex.y){discard;}
  }}return pixel.z;
}
@fragment fn rasterShadowTerrain(@builtin(position) pixel:vec4f)->@builtin(frag_depth) f32{
  ${backdrop ? `if(backdropTerrainLevels()==0u){return 1.0;}
  let layer=rasterLighting.control.y;let uv=(pixel.xy-vec2f(rasterAtlasTile(layer).xy))/rasterShadowMapSize()*vec2f(2,-2)+vec2f(-1,1);
  if(layer>=2u){
    let spot=rasterLighting.spots[layer-2u];let basis=rasterSpotBasis(spot);
    let ray=normalize(basis[2]+(basis[0]*uv.x+basis[1]*uv.y)*spot.directionTan.w);
    let cosine=dot(ray,basis[2]);
    let start=select(spot.positionNear.w/cosine,max(spot.positionNear.w/cosine,spot.rangeRadiusIndex.y),spot.rangeRadiusIndex.w>0.0);
    let hit=backdropTerrainSmoothTrace(spot.positionNear.xyz,ray,start,spot.rangeRadiusIndex.x/cosine);
    if(hit.t>=0.0){let clip=rasterSpotClip(spot.positionNear.xyz+ray*hit.t,spot);return clamp(clip.z/clip.w,0.0,1.0);}return 1.0;
  }
  let basis=rasterSunBasis();let origin=rasterMapCenter(layer)+(basis[0]*uv.x+basis[1]*uv.y)*rasterMapExtent(layer)+basis[2]*rasterLighting.depthCell.x*.5;
  let hit=backdropTerrainSmoothTrace(origin,-basis[2],0.0,rasterLighting.depthCell.x);
  if(hit.t>=0.0){return clamp(hit.t/rasterLighting.depthCell.x,0.0,1.0);}` : ""}
  return 1.0;
}
${importedSurfaceShadowWGSL}
${importedSurfaceShadowCullWGSL}
${rasterHorizonWGSL}
${rasterHorizonRangeProducerWGSL}
${rasterShadeGuardWGSL}
${rasterTemporalTilesWGSL}
${rasterCoarseAoWGSL}
fn rasterContactAt(id:vec3u)->f32{
  let dims=textureDimensions(rasterContactOutput);if(any(id.xy>=dims)){return 1.0;}
  let fullDims=vec2i(textureDimensions(drySplitGeometryRead));
  let stride=i32(rasterVisibilityStride());let coord=min(vec2i(id.xy)*stride+vec2i(stride/2),fullDims-1);let g=drySplitGeometryAt(coord);let pixel=vec2f(coord)+.5;
  if(!(g.w<DRY_MISS)||dot(g.xyz,g.xyz)<.1){textureStore(rasterContactOutput,vec2i(id.xy),vec4f(1,65504,0,0));textureStore(rasterShadowOutput,vec2i(id.xy),vec4f(1));return 1.0;}
  let normal=normalize(g.xyz);let position=rasterWorldAt(pixel,g.w);
  var contact=1.0;
  if((dry.materialPublication.w&1u)!=0u){contact=min(rasterHorizonVisibility(pixel,position,normal),rasterCoarseVisibility(position,normal));}
  var shadow=1.0;
  if((dry.materialPublication.w&2u)!=0u){shadow=rasterSunVisibility(position,dryGeometricNormal(rasterVisibilityHit(coord,g)));}
  textureStore(rasterShadowOutput,vec2i(id.xy),vec4f(shadow));
  textureStore(rasterContactOutput,vec2i(id.xy),vec4f(contact,min(g.w,65504.0),rasterOctEncode(normal)));
  return shadow;
}
@compute @workgroup_size(8,8) fn rasterContactMain(@builtin(global_invocation_id) id:vec3u){rasterContactAt(id);}
@compute @workgroup_size(8,8) fn rasterContactTiledMain(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_id) local:vec3u){rasterContactAt(vec3u(rasterQueuedCoordinate(group,local),0u));}
`;
}

const cacheWGSL = /* wgsl */ `
struct Params { control:vec4u, farCenterExtent:vec4f, depthCell:vec4f, sun:vec4f }
struct Redraw { minimum:vec4u, maximum:vec4u }
@group(0) @binding(0) var<storage,read_write> mesh:array<u32>;
@group(0) @binding(1) var<uniform> params:Params;
@group(0) @binding(2) var<storage,read_write> cache:array<u32>;
@group(0) @binding(3) var<storage,read_write> redraw:Redraw;
fn shadowBoxMinimum(slot:u32)->vec3u{let base=${M.shadowBoxes}u+slot*6u;return ~vec3u(mesh[base],mesh[base+1u],mesh[base+2u]);}
fn shadowBoxMaximum(slot:u32)->vec3u{let base=${M.shadowBoxes}u+slot*6u;return vec3u(mesh[base+3u],mesh[base+4u],mesh[base+5u]);}
@compute @workgroup_size(1) fn main(){
  let building=mesh[${M.building}]!=0u;
  // The maps are drawn whole when what they view changed, and while and after
  // the mesh is built whole.
  let wholeWords=array<u32,3>(params.control.x,mesh[${M.wholeBuilds}],mesh[${M.usable}]);
  var whole=building&&mesh[${M.mode}]==${SVO_SURFACE_MESH_MODE.initial}u;
  for(var i=0u;i<3u;i++){whole=whole||cache[${CACHE.revisions}u+i]!=wholeWords[i];cache[${CACHE.revisions}u+i]=wholeWords[i];}
  // An edit's build redraws the box of the bricks it extracts, on every frame
  // it emits into the drawn arena and once more when it is over.
  let partWords=array<u32,5>(mesh[${M.topologyRevision}],mesh[${M.geometryRevision}],mesh[${M.frontCursor}],mesh[${M.builds}],mesh[${M.consumedMaintenanceRevision}]);
  var changed=building;
  for(var i=0u;i<5u;i++){changed=changed||cache[${CACHE.revisions + 3}u+i]!=partWords[i];cache[${CACHE.revisions + 3}u+i]=partWords[i];}
  let minimum=min(shadowBoxMinimum(0u),shadowBoxMinimum(1u));let maximum=max(shadowBoxMaximum(0u),shadowBoxMaximum(1u));
  let boxed=!whole&&changed&&all(minimum<=maximum);
  // The box of a build that is over has now been drawn. A claim made since
  // belongs to the next build and is in the other box.
  let drawn=${M.shadowBoxes}u+((mesh[${M.builds}]+select(0u,1u,building))&1u)*6u;
  for(var i=0u;i<6u;i++){mesh[drawn+i]=0u;}
  var mode=${REDRAW.nothing}u;if(whole){mode=${REDRAW.whole}u;}else if(boxed){mode=${REDRAW.listed}u;}
  redraw.minimum=vec4u(minimum,mode);redraw.maximum=vec4u(maximum,0u);
  // Clearing is an indirect draw so unchanged maps can use load. A listed
  // redraw's caster count is the list's, stored once the list is made.
  cache[${CACHE.clearDraw}]=6u;cache[${CACHE.clearDraw + 1}]=select(0u,1u,whole||boxed);cache[${CACHE.clearDraw + 2}]=0u;cache[${CACHE.clearDraw + 3}]=0u;
  cache[${CACHE.casterDraw}]=4u;cache[${CACHE.casterDraw + 1}]=select(0u,mesh[${M.frontCursor}],whole);cache[${CACHE.casterDraw + 2}]=0u;cache[${CACHE.casterDraw + 3}]=0u;
  cache[${CACHE.listed}]=0u;cache[${CACHE.overflowed}]=0u;
}
@compute @workgroup_size(1) fn resolve(){
  if(redraw.minimum.w!=${REDRAW.listed}u){return;}
  if(cache[${CACHE.overflowed}]!=0u){redraw.minimum.w=${REDRAW.tested}u;cache[${CACHE.casterDraw + 1}]=mesh[${M.frontCursor}];return;}
  cache[${CACHE.casterDraw + 1}]=cache[${CACHE.listed}];
}
`;

export class SvoRasterAo {
  readonly consumerLayout: GPUBindGroupLayout;
  readonly shadowLayout: GPUBindGroupLayout;
  readonly aoLayout: GPUBindGroupLayout;
  private readonly lightLayout: GPUBindGroupLayout;
  private readonly classifyLayout: GPUBindGroupLayout;
  private classifyGroup?: GPUBindGroup;
  private tileRequests?: GPUBuffer;
  private tileIndirect?: GPUBuffer;
  private readonly temporalLayout: GPUBindGroupLayout;
  private readonly casterMaskLayout: GPUBindGroupLayout;
  /** Sun-map cells the moving triangle casters cover: [casterMaskParity] now, the other at the last caster redraw. */
  private readonly casterMasks: GPUBuffer[];
  private readonly casterMaskGroups: GPUBindGroup[];
  private casterMaskParity = 0;
  private readonly temporalParams: GPUBuffer;
  private readonly temporalWords = new ArrayBuffer(RASTER_TEMPORAL_PARAM_BYTES);
  private temporalSelf?: GPUBuffer;
  private temporalGroups: GPUBindGroup[] = [];
  /** Whether the params' control word carries the tile-list bit for a temporal frame. */
  private temporalControl = false;
  /** The serial and producer flags of the last frame whose visibility was produced, whole or by tiles. */
  private lastProducedSerial?: number;
  private lastProducedFlags?: string;
  private temporalFrames = 0;
  /** Why the last body frame produced every tile (diagnostics); undefined when it reused tiles. */
  temporalDecline?: string;
  /** Tile requests of the last temporal frame: [count, ...] (diagnostics). */
  get temporalTileRequests():GPUBuffer|undefined{return this.tileRequests;}
  private exactRequests?: GPUBuffer;
  private exactIndirect?: GPUBuffer;
  readonly params: GPUBuffer;
  readonly aoRange: GPUBuffer;
  /** A draw's indirect arguments: three vertices when this frame's visible AO footprint range differs from the
   * last one this producer computed, else none. The range scales every receiver's contact taps, so a deferred
   * lighting pass that re-shades only part of the frame redraws all of it through these arguments. */
  readonly rangeChangedDrawArgs: GPUBuffer;
  private readonly aoRangePrevious: GPUBuffer;
  private readonly shadeGuardLayout: GPUBindGroupLayout;
  private readonly shadeGuardParams: GPUBuffer;
  private shadeGuardPipeline?: GPUComputePipeline;
  private readonly shadeGuardWords = new Int32Array(4);
  /** Last frame's guide and light atlas, for the partial re-shade input guard. */
  private shadeHistory?: { guide: GPUTexture; light: GPUTexture; group: GPUBindGroup; source: GPUTexture };
  private shadeHistoryValid = false;
  private rangeGuard?: { pipeline: GPUComputePipeline; group: GPUBindGroup };
  shadow: GPUTexture;
  readonly cache: GPUBuffer;
  /** What the shadow passes of a frame redraw; written by the cache check on the GPU. */
  private readonly redraw: GPUBuffer;
  /** Arena indices of the quads a partial redraw draws, listed on the GPU. */
  private readonly casters: GPUBuffer;
  private readonly casterLayout: GPUBindGroupLayout;
  private readonly casterGroup: GPUBindGroup;
  private readonly cacheLayout: GPUBindGroupLayout;
  readonly sampler: GPUSampler;
  private cachePipeline?: GPUComputePipeline;
  private resolvePipeline?: GPUComputePipeline;
  private cacheCompile?: Promise<[GPUComputePipeline, GPUComputePipeline]>;
  private cacheGroup?: GPUBindGroup;
  private meshState?: GPUBuffer;
  private shadowGroups: GPUBindGroup[];
  private shadowViews: GPUTextureView[];
  private ao?: GPUTexture;
  private aoImportance?: GPUTexture;
  aoImportanceView?: GPUTextureView;
  private readonly importanceMipLayout: GPUBindGroupLayout;
  private importanceMipPipeline?: GPUComputePipeline;
  private importanceMipGroups: GPUBindGroup[] = [];
  private shadowVisibility?: GPUTexture;
  private aoGroup?: GPUBindGroup;
  private lightGroup?: GPUBindGroup;
  private lightVisibility?: GPUTexture;
  private guide?: GPUTexture;
  private visibilityLayers = 1;
  private visibilityWaterShadows = false;
  private get storedVisibilityLayers():number{return this.mapsComplete&&!this.visibilityWaterShadows?Math.ceil(this.visibilityLayers/3):this.visibilityLayers;}
  private fullWidth = 0;
  private fullHeight = 0;
  private visibilityCacheKey?: string;
  private visibilityReusedFrames = 0;
  private visibilityProducedFrames = 0;
  private visibilityLastFrameReused = false;
  get visibilityCacheStatistics() {
    return { reusedFrames:this.visibilityReusedFrames, producedFrames:this.visibilityProducedFrames,
      lastFrameReused:this.visibilityLastFrameReused };
  }
  invalidateVisibility():void { this.visibilityCacheKey=undefined;this.lastProducedSerial=undefined; }
  visibilityEnabled = true;
  visibilityQueueEnabled = true;
  private shadowResolution = SVO_RASTER_SHADOW_SIZE;
  private get visibilityControl():number{return (this.shadowResolution << 16) | (this.mapsComplete ? 4 : 0) | (this.visibilityEnabled ? 1+(this.visibilityTilingEnabled||this.temporalControl?2:0) : 0);}
  // The measured M1 Max scenes favour coherent empty-lane exits over a
  // separate compaction dispatch. Keep compaction opt-in for sparse workloads.
  private visibilityTilingEnabled = false;
  consumer?: GPUBindGroup;
  private key = "";
  private generation = 0;
  private renderedSettledKey?: string;
  private coarseAoStrength = 0;
  private aoContrast = 1;
  private farAoTaps = 0;
  private shadowLayerCount = 2;
  private localViews: RasterLocalShadowView[] = [];
  private mapsComplete = false;
  private spotCount = 0;
  private shadowPhysicalLayers = 2;
  /** Native casters per asset group: its level-zero index range and clusters, its range of instance records, and its mesh. */
  private nativeGroups: readonly NativeShadowCasterGroup[] = [];
  private nativeRecords: Uint32Array = new Uint32Array();
  /** Instances times clusters of their asset, over all groups. */
  private nativePairs = 0;
  /**
   * Per layer and asset group, one indexed indirect record whose instance count
   * the cull writes; after all of those, per route (plain, tested) one cluster
   * indirect record each.
   */
  nativeDrawArguments?: GPUBuffer;
  /**
   * Per layer, the instance records the cull kept whole, at each group's first
   * instance; after all of those, per route (plain, tested) and layer the
   * clusters it kept, at each group's first pair.
   */
  nativeCulledInstances?: GPUBuffer;
  private nativeCullRecords?: GPUBuffer;
  private nativeCullLayers = 0;
  private nativeCullGroup?: GPUBindGroup;
  private readonly nativeCullLayout: GPUBindGroupLayout;
  /** A group's mesh as the cluster draw reads it: positions and indices. */
  private readonly nativeClusterLayout: GPUBindGroupLayout;
  private nativeClusterGroups: (GPUBindGroup | undefined)[] = [];

  constructor(private readonly device: GPUDevice) {
    this.aoRange=device.createBuffer({label:"Visible AO footprint range",size:16,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC});
    this.aoRangePrevious=device.createBuffer({label:"Previous visible AO footprint range",size:16,usage:GPUBufferUsage.STORAGE});
    this.rangeChangedDrawArgs=device.createBuffer({label:"AO range change full-frame draw",size:16,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.INDIRECT|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC});
    this.shadeGuardLayout=device.createBindGroupLayout({label:"Partial re-shade input guard",entries:[
      {binding:25,visibility:GPUShaderStage.COMPUTE,buffer:{type:"uniform"}},{binding:26,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}},
      {binding:27,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:"uint"}},{binding:28,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:"uint"}},
      {binding:29,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:"uint",viewDimension:"2d-array"}},{binding:30,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:"uint",viewDimension:"2d-array"}}]});
    this.shadeGuardParams=device.createBuffer({label:"Partial re-shade rectangle",size:16,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
    this.temporalLayout=device.createBindGroupLayout({label:"Temporal visibility tiles",entries:[
      {binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:"uniform"}},{binding:17,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}},
      {binding:23,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:"unfilterable-float"}},{binding:31,visibility:GPUShaderStage.COMPUTE,buffer:{type:"uniform"}},
      {binding:32,visibility:GPUShaderStage.COMPUTE,buffer:{type:"read-only-storage"}},{binding:33,visibility:GPUShaderStage.COMPUTE,buffer:{type:"read-only-storage"}},
      {binding:34,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}},{binding:35,visibility:GPUShaderStage.COMPUTE,buffer:{type:"read-only-storage"}}]});
    this.casterMaskLayout=device.createBindGroupLayout({label:"Moving caster sun-map cells",entries:[{binding:60,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}}]});
    this.casterMasks=[0,1].map(i=>device.createBuffer({label:`Moving caster sun-map cells ${i}`,size:RASTER_TEMPORAL_MASK_WORDS*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}));
    this.casterMaskGroups=this.casterMasks.map(buffer=>device.createBindGroup({layout:this.casterMaskLayout,entries:[{binding:60,resource:{buffer}}]}));
    this.temporalParams=device.createBuffer({label:"Temporal visibility tiles",size:RASTER_TEMPORAL_PARAM_BYTES,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
    this.importanceMipLayout=device.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:"unfilterable-float"}},{binding:1,visibility:GPUShaderStage.COMPUTE,storageTexture:{access:"write-only",format:"r32float"}}]});
    this.params=device.createBuffer({label:"Raster lighting parameters",size:(2+RASTER_MAX_LOCAL_SHADOW_VIEWS)*RASTER_LIGHTING_PARAM_BYTES,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
    this.cache=device.createBuffer({label:"Raster shadow cache generations and indirect draws",size:CACHE.bytes,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.INDIRECT|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST});
    const uniform:GPUBindGroupLayoutEntry={binding:0,visibility:GPUShaderStage.VERTEX|GPUShaderStage.FRAGMENT|GPUShaderStage.COMPUTE,buffer:{type:"uniform"}};
    const aoRange:GPUBindGroupLayoutEntry={binding:21,visibility:GPUShaderStage.FRAGMENT|GPUShaderStage.COMPUTE,buffer:{type:"uniform"}};
    this.consumerLayout=device.createBindGroupLayout({label:"Raster lighting consumer",entries:[uniform,aoRange,{binding:23,visibility:GPUShaderStage.FRAGMENT|GPUShaderStage.COMPUTE,texture:{sampleType:"unfilterable-float"}},
      {binding:1,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:"depth",viewDimension:"2d-array"}},
      {binding:2,visibility:GPUShaderStage.FRAGMENT,sampler:{type:"non-filtering"}},
      {binding:3,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:"unfilterable-float"}},
      {binding:5,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:"unfilterable-float"}},
      {binding:14,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:"uint",viewDimension:"2d-array"}},
      {binding:19,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:"uint"}}]});
    this.lightLayout=device.createBindGroupLayout({label:"All-light visibility producer",entries:[uniform,aoRange,{binding:23,visibility:GPUShaderStage.FRAGMENT|GPUShaderStage.COMPUTE,texture:{sampleType:"unfilterable-float"}},
      {binding:1,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:"depth",viewDimension:"2d-array"}},
      {binding:2,visibility:GPUShaderStage.COMPUTE,sampler:{type:"non-filtering"}},
      {binding:3,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:"unfilterable-float"}},
      {binding:5,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:"unfilterable-float"}},
      {binding:15,visibility:GPUShaderStage.COMPUTE,storageTexture:{access:"write-only",format:"r32uint",viewDimension:"2d-array"}},
      {binding:18,visibility:GPUShaderStage.COMPUTE,storageTexture:{access:"write-only",format:"rg32uint"}},
      {binding:16,visibility:GPUShaderStage.COMPUTE,buffer:{type:"read-only-storage"}},
      {binding:20,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}}]});
    this.classifyLayout=device.createBindGroupLayout({entries:[uniform,{binding:17,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}}, {binding:22,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}}, {binding:24,visibility:GPUShaderStage.COMPUTE,storageTexture:{access:"write-only",format:"r32float"}}]});
    this.redraw=device.createBuffer({label:"Raster shadow redraw box",size:32,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.STORAGE});
    this.casters=device.createBuffer({label:"Raster shadow redraw casters",size:SVO_RASTER_SHADOW_CASTER_CAPACITY*4,usage:GPUBufferUsage.STORAGE});
    const redrawn:GPUBindGroupLayoutEntry={binding:7,visibility:GPUShaderStage.VERTEX|GPUShaderStage.COMPUTE,buffer:{type:"uniform"}};
    this.shadowLayout=device.createBindGroupLayout({entries:[uniform,redrawn,{binding:10,visibility:GPUShaderStage.VERTEX,buffer:{type:"read-only-storage"}}]});
    this.casterLayout=device.createBindGroupLayout({entries:[uniform,redrawn,
      {binding:8,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}},{binding:9,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}}]});
    this.casterGroup=device.createBindGroup({layout:this.casterLayout,entries:[{binding:0,resource:{buffer:this.params,offset:0,size:RASTER_LIGHTING_PARAM_BYTES}},
      {binding:7,resource:{buffer:this.redraw}},{binding:8,resource:{buffer:this.casters}},{binding:9,resource:{buffer:this.cache}}]});
    this.cacheLayout=device.createBindGroupLayout({entries:[
      {binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}},{binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:"uniform"}},
      {binding:2,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}},{binding:3,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}}]});
    const storage={type:"read-only-storage" as const};
    this.triangleCasterLayout=device.createBindGroupLayout({label:"Raster triangle caster",entries:[
      {binding:0,visibility:GPUShaderStage.VERTEX|GPUShaderStage.COMPUTE,buffer:storage},{binding:1,visibility:GPUShaderStage.VERTEX|GPUShaderStage.COMPUTE,buffer:storage},
      {binding:2,visibility:GPUShaderStage.VERTEX|GPUShaderStage.COMPUTE,buffer:{type:"uniform"}}]});
    this.emptyLayout=device.createBindGroupLayout({label:"Raster triangle caster (no mesh arena)",entries:[]});
    this.nativeCullLayout=device.createBindGroupLayout({label:"Native shadow caster cull",entries:[
      {binding:40,visibility:GPUShaderStage.COMPUTE,buffer:{type:"read-only-storage"}},
      {binding:41,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}},{binding:42,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}}]});
    this.nativeClusterLayout=device.createBindGroupLayout({label:"Native shadow cluster mesh",entries:[
      {binding:43,visibility:GPUShaderStage.VERTEX,buffer:{type:"read-only-storage"}},{binding:44,visibility:GPUShaderStage.VERTEX,buffer:{type:"read-only-storage"}}]});
    this.emptyGroup=device.createBindGroup({layout:this.emptyLayout,entries:[]});
    this.aoLayout=device.createBindGroupLayout({entries:[uniform,aoRange,{binding:23,visibility:GPUShaderStage.FRAGMENT|GPUShaderStage.COMPUTE,texture:{sampleType:"unfilterable-float"}},
      {binding:1,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:"depth",viewDimension:"2d-array"}},
      {binding:2,visibility:GPUShaderStage.COMPUTE,sampler:{type:"non-filtering"}},
      {binding:4,visibility:GPUShaderStage.COMPUTE,storageTexture:{access:"write-only",format:"rgba16float"}},
      {binding:6,visibility:GPUShaderStage.COMPUTE,storageTexture:{access:"write-only",format:"r32float"}},
      {binding:16,visibility:GPUShaderStage.COMPUTE,buffer:{type:"read-only-storage"}}]});
    this.shadow=device.createTexture({label:"Cached world-space sun shadows",size:[SVO_RASTER_SHADOW_SIZE,SVO_RASTER_SHADOW_SIZE,2],format:"depth32float",usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});
    this.shadowViews=this.sampledShadowViews=[0,1].map(baseArrayLayer=>this.shadow.createView({dimension:"2d",baseArrayLayer,arrayLayerCount:1}));
    this.shadowGroups=Array.from({length:2+RASTER_MAX_LOCAL_SHADOW_VIEWS},(_,i)=>i).map(layer=>device.createBindGroup({layout:this.shadowLayout,entries:[{binding:0,resource:{buffer:this.params,offset:layer*RASTER_LIGHTING_PARAM_BYTES,size:RASTER_LIGHTING_PARAM_BYTES}},{binding:7,resource:{buffer:this.redraw}},{binding:10,resource:{buffer:this.casters}}]}));
    this.sampler=device.createSampler({});
  }
  async compile(module:GPUShaderModule,scene:GPUBindGroupLayout,mesh:GPUBindGroupLayout,split:GPUBindGroupLayout,nativeShadows=true,mappedModule?:GPUShaderModule):Promise<RasterAoPipelines>{
    this.importanceMipPipeline ??= await this.device.createComputePipelineAsync({label:"AO importance bounds",layout:this.device.createPipelineLayout({bindGroupLayouts:[this.importanceMipLayout]}),compute:{module:this.device.createShaderModule({code:rasterAoImportanceMipWGSL}),entryPoint:"main"}});
    this.rangeGuard ??= await this.createRangeGuard();
    const cacheModule=()=>this.device.createShaderModule({code:cacheWGSL});
    const cacheLayout=()=>this.device.createPipelineLayout({bindGroupLayouts:[this.cacheLayout]});
    this.cacheCompile ??= (()=>{const module=cacheModule(),layout=cacheLayout();return Promise.all([
      this.device.createComputePipelineAsync({label:"Raster shadow invalidation",layout,compute:{module,entryPoint:"main"}}),
      this.device.createComputePipelineAsync({label:"Raster shadow caster count",layout,compute:{module,entryPoint:"resolve"}})]);})();
    [this.cachePipeline,this.resolvePipeline] = await this.cacheCompile;
    const layout=this.device.createPipelineLayout({bindGroupLayouts:[scene,mesh,this.shadowLayout]});
    const [shadow,terrain,casters,ao,nativeShadow,nativeCut,lights,lightEdges,aoTiled,classify,finalize,exactEdges,exactFinalize,inlineEdges,exactContact,aoRange]=await Promise.all([
      this.device.createRenderPipelineAsync({label:"Raster shadow casters",layout,vertex:{module,entryPoint:"rasterShadowVertex"},fragment:{module,entryPoint:"rasterShadowOpaqueFragment",targets:[]},primitive:{topology:"triangle-strip",cullMode:"none"},depthStencil:{format:"depth32float",depthWriteEnabled:true,depthCompare:"less"}}),
      this.device.createRenderPipelineAsync({label:"Raster shadow terrain and clear",layout,vertex:{module,entryPoint:"rasterShadowClearVertex"},fragment:{module,entryPoint:"rasterShadowTerrain",targets:[]},primitive:{topology:"triangle-list"},depthStencil:{format:"depth32float",depthWriteEnabled:true,depthCompare:"always"}}),
      this.device.createComputePipelineAsync({label:"Raster shadow redraw casters",layout:this.device.createPipelineLayout({bindGroupLayouts:[scene,mesh,this.casterLayout]}),compute:{module,entryPoint:"rasterShadowCastersMain"}}),
      this.device.createComputePipelineAsync({label:"Horizon contact AO",layout:this.device.createPipelineLayout({bindGroupLayouts:[scene,split,this.aoLayout]}),compute:{module,entryPoint:"rasterContactMain"}}),
      nativeShadows ? this.device.createRenderPipelineAsync({label:"Native asset full-detail shadow casters",layout,
        vertex:{module,entryPoint:"rasterNativeShadowVertex",buffers:[
          {arrayStride:12,attributes:[{shaderLocation:0,offset:0,format:"float32x3"}]},
          {arrayStride:8,stepMode:"instance",attributes:[{shaderLocation:1,offset:0,format:"uint32"}]},
        ]},fragment:{module,entryPoint:"rasterNativeShadowFragment",targets:[]},primitive:{topology:"triangle-list",cullMode:"none"},depthStencil:{format:"depth32float",depthWriteEnabled:true,depthCompare:"less"}}) : undefined,
      nativeShadows ? this.device.createRenderPipelineAsync({label:"Live native CSG shadow walls",layout,
        vertex:{module,entryPoint:"rasterNativeCutVertex"},fragment:{module,entryPoint:"rasterNativeCutFragment",targets:[]},
        primitive:{topology:"triangle-list",cullMode:"none"},depthStencil:{format:"depth32float",depthWriteEnabled:true,depthCompare:"less"}}) : undefined,
      this.device.createComputePipelineAsync({label:"Reduced all-light visibility",layout:this.device.createPipelineLayout({bindGroupLayouts:[scene,split,this.lightLayout]}),compute:{module,entryPoint:"rasterLightsMain"}}),
      this.device.createComputePipelineAsync({label:"Resolve visibility and exact edges",layout:this.device.createPipelineLayout({bindGroupLayouts:[scene,split,this.lightLayout]}),compute:{module,entryPoint:"rasterLightEdgesMain"}}),
      this.device.createComputePipelineAsync({label:"Tiled horizon contact AO",layout:this.device.createPipelineLayout({bindGroupLayouts:[scene,split,this.aoLayout]}),compute:{module,entryPoint:"rasterContactTiledMain"}}),
      this.device.createComputePipelineAsync({label:"Classify occupied visibility tiles",layout:this.device.createPipelineLayout({bindGroupLayouts:[scene,split,this.classifyLayout]}),compute:{module,entryPoint:"rasterClassifyTiles"}}),
      this.device.createComputePipelineAsync({label:"Finalize visibility tile dispatch",layout:this.device.createPipelineLayout({bindGroupLayouts:[scene,split,this.classifyLayout]}),compute:{module,entryPoint:"rasterFinalizeTiles"}}),
      this.device.createComputePipelineAsync({label:"Exact visibility exceptions",layout:this.device.createPipelineLayout({bindGroupLayouts:[scene,split,this.lightLayout]}),compute:{module,entryPoint:"rasterExactEdgesMain"}}),
      this.device.createComputePipelineAsync({label:"Exact visibility dispatch",layout:this.device.createPipelineLayout({bindGroupLayouts:[scene,split,this.lightLayout]}),compute:{module,entryPoint:"rasterExactFinalize"}}),
      this.device.createComputePipelineAsync({label:"Inline visibility reference",layout:this.device.createPipelineLayout({bindGroupLayouts:[scene,split,this.lightLayout]}),compute:{module,entryPoint:"rasterInlineEdgesMain"}}),
      this.device.createComputePipelineAsync({label:"Exact receiver contact AO",layout:this.device.createPipelineLayout({bindGroupLayouts:[scene,split,this.lightLayout]}),compute:{module,entryPoint:"rasterExactContactMain"}}),
      this.device.createComputePipelineAsync({label:"Normalize visible AO footprint",layout:this.device.createPipelineLayout({bindGroupLayouts:[scene,split,this.classifyLayout]}),compute:{module,entryPoint:"rasterAoRangeMain"}}),
    ]);
    const mapped=mappedModule?await Promise.all(["rasterLightsMain","rasterExactEdgesMain","rasterInlineEdgesMain"].map(entryPoint=>this.device.createComputePipelineAsync({label:`Cached-map ${entryPoint}`,layout:this.device.createPipelineLayout({bindGroupLayouts:[scene,split,this.lightLayout]}),compute:{module:mappedModule,entryPoint}}))):[];
    const cullLayout=this.device.createPipelineLayout({bindGroupLayouts:[scene,this.emptyLayout,this.shadowLayout,this.nativeCullLayout]});
    const [nativeCullReset,nativeCull,nativeClusterCull]=nativeShadows?await Promise.all(["rasterNativeCullReset","rasterNativeCullMain","rasterNativeClusterCullMain"].map(entryPoint=>
      this.device.createComputePipelineAsync({label:`Native shadow caster ${({rasterNativeCullReset:"cull reset",rasterNativeCullMain:"cull",rasterNativeClusterCullMain:"cluster cull"})[entryPoint]}`,layout:cullLayout,compute:{module,entryPoint}}))):[];
    // The mesh arena's group stays empty, as for moving triangle casters: the
    // vertex stage's storage-buffer budget holds the cluster mesh instead.
    // A plain cluster needs no fragment stage: its depth is the rasterized one.
    const clusterPipeline=(label:string,tested:boolean)=>this.device.createRenderPipelineAsync({label,
      layout:this.device.createPipelineLayout({bindGroupLayouts:[scene,this.emptyLayout,this.shadowLayout,this.nativeClusterLayout]}),
      vertex:{module,entryPoint:"rasterNativeClusterVertex",buffers:[{arrayStride:8,stepMode:"instance",attributes:[{shaderLocation:0,offset:0,format:"uint32x2"}]}]},
      ...(tested?{fragment:{module,entryPoint:"rasterNativeShadowFragment",targets:[]}}:{}),
      primitive:{topology:"triangle-list",cullMode:"none"},depthStencil:{format:"depth32float",depthWriteEnabled:true,depthCompare:"less"}});
    const [nativeClusterPlain,nativeCluster] = nativeShadows ? await Promise.all([clusterPipeline("Native asset shadow caster clusters (plain)",false),clusterPipeline("Native asset shadow caster clusters (tested)",true)]) : [];
    const nativeCachedCut = nativeShadows ? await this.device.createRenderPipelineAsync({label:"Cached sculpt wall shadow triangles",layout,
      vertex:{module,entryPoint:"rasterCachedWallVertex",buffers:[sculptWallVertexLayout]},fragment:{module,entryPoint:"rasterCachedWallFragment",targets:[]},
      primitive:{topology:"triangle-list",cullMode:"none"},depthStencil:{format:"depth32float",depthWriteEnabled:true,depthCompare:"less"}}) : undefined;
    this.shadeGuardPipeline = await this.device.createComputePipelineAsync({label:"Partial re-shade input guard",
      layout:this.device.createPipelineLayout({bindGroupLayouts:[scene,split,this.shadeGuardLayout]}),compute:{module,entryPoint:"rasterShadeGuardMain"}});
    const triangleShadow = await this.device.createRenderPipelineAsync({label:"Moving triangle shadow casters",
      // The mesh arena's group stays empty: the vertex stage's storage-buffer
      // budget has no room for it beside the caster's own two buffers.
      layout:this.device.createPipelineLayout({bindGroupLayouts:[scene,this.emptyLayout,this.shadowLayout,this.triangleCasterLayout]}),
      vertex:{module,entryPoint:"rasterTriangleShadowVertex"},fragment:{module,entryPoint:"rasterTriangleShadowFragment",targets:[]},
      primitive:{topology:"triangle-list",cullMode:"none"},depthStencil:{format:"depth32float",depthWriteEnabled:true,depthCompare:"less"}});
    const temporalLayout=this.device.createPipelineLayout({bindGroupLayouts:[scene,split,this.temporalLayout]});
    const [temporalSelf,temporalList,temporalFinalize,casterMask]=await Promise.all([
      this.device.createComputePipelineAsync({label:"Temporal visibility dirty tiles",layout:temporalLayout,compute:{module,entryPoint:"rasterTemporalSelfMain"}}),
      this.device.createComputePipelineAsync({label:"Temporal visibility tile list",layout:temporalLayout,compute:{module,entryPoint:"rasterTemporalListMain"}}),
      this.device.createComputePipelineAsync({label:"Temporal visibility tile dispatch",layout:temporalLayout,compute:{module,entryPoint:"rasterFinalizeTiles"}}),
      this.device.createComputePipelineAsync({label:"Moving caster sun-map cells",layout:this.device.createPipelineLayout({bindGroupLayouts:[scene,this.casterMaskLayout,this.shadowLayout,this.triangleCasterLayout]}),compute:{module,entryPoint:"rasterCasterMaskMain"}}),
    ]);
    return {temporalSelf,temporalList,temporalFinalize,casterMask,triangleShadow,shadow,terrain,casters,ao,nativeShadow,nativeCullReset,nativeCull,nativeClusterCull,nativeClusterPlain,nativeCluster,nativeCut,nativeCachedCut,lights,lightEdges,aoTiled,classify,finalize,exactEdges,exactFinalize,inlineEdges,exactContact,aoRange,mappedLights:mapped[0],mappedExactEdges:mapped[1],mappedInlineEdges:mapped[2]};
  }
  private readonly triangleCasterLayout: GPUBindGroupLayout;
  private readonly emptyLayout: GPUBindGroupLayout;
  private readonly emptyGroup: GPUBindGroup;
  private shadowTwin?: GPUTexture;
  private sampledShadowViews: GPUTextureView[] = [];
  private readonly triangleCasters = new Map<string, { source: RasterTriangleCaster; uniform: GPUBuffer; group: GPUBindGroup }>();
  private triangleCasterKey = "";
  private renderedCasterKey?: string;
  /** Bind this frame's moving triangle casters; unchanged buffers keep their bind groups. */
  setTriangleCasters(sources: readonly RasterTriangleCaster[]): void {
    const had = this.triangleCasters.size > 0;
    const live = new Set(sources.map(source => source.key));
    for (const [key, caster] of this.triangleCasters) if (!live.has(key)) { caster.uniform.destroy(); this.triangleCasters.delete(key); }
    const same = (a: GPUBufferBinding, b: GPUBufferBinding) => a.buffer === b.buffer && (a.offset ?? 0) === (b.offset ?? 0) && a.size === b.size;
    for (const source of sources) {
      const old = this.triangleCasters.get(source.key);
      const uniform = old?.uniform ?? this.device.createBuffer({ label: "Raster triangle caster", size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      // w: the triangle count, for the moving casters' sun-map cells (rasterCasterMaskMain).
      if (!old || old.source.origin_m.some((v, i) => v !== source.origin_m[i]) || old.source.triangleCount !== source.triangleCount)
        this.device.queue.writeBuffer(uniform, 0, new Float32Array([...source.origin_m.slice(0, 3), source.triangleCount]));
      if (old && old.source.revision === source.revision && same(old.source.positions, source.positions) && same(old.source.triangles, source.triangles)) { old.source = source; continue; }
      const group = this.device.createBindGroup({ label: "Raster triangle caster", layout: this.triangleCasterLayout, entries: [
        { binding: 0, resource: source.positions }, { binding: 1, resource: source.triangles }, { binding: 2, resource: { buffer: uniform } }] });
      this.triangleCasters.set(source.key, { source, uniform, group });
    }
    this.triangleCasterKey = sources.map(source => `${source.key}:${source.revision}:${source.tick}`).join("|");
    // Entering or leaving the twin regime redraws the static maps whole: the
    // twin starts empty, and the sampled maps last held a caster's pose.
    if ((this.triangleCasters.size > 0) !== had) {
      this.replaceCachedTwin(); this.updateShadowViews(); this.generation++;
      for (let layer = 0; layer < this.shadowLayerCount; layer++) this.device.queue.writeBuffer(this.params, layer * RASTER_LIGHTING_PARAM_BYTES, new Uint32Array([this.generation]));
    }
  }
  /** Membership/asset changes alter caster geometry even when the camera does not move. */
  invalidateNativeGeometry():void{
    this.generation++;this.renderedSettledKey=undefined;
    for(let layer=0;layer<this.shadowLayerCount;layer++)this.device.queue.writeBuffer(this.params,layer*RASTER_LIGHTING_PARAM_BYTES,new Uint32Array([this.generation]));
  }
  /**
   * Full-detail native casters: per asset group its level-zero index range and
   * clusters, its mesh, and its range of `records` (primitive, radius bits per
   * instance). Every layer gets its own culled copy, sized for the layers the
   * maps hold now.
   */
  setNativeCasters(groups:readonly NativeShadowCasterGroup[],records:Uint32Array):void{
    this.releaseNativeCasters();this.nativeGroups=groups;this.nativeRecords=records;this.sizeNativeCasters();
  }
  private releaseNativeCasters():void{
    this.nativeDrawArguments?.destroy();this.nativeCulledInstances?.destroy();this.nativeCullRecords?.destroy();
    this.nativeDrawArguments=this.nativeCulledInstances=this.nativeCullRecords=this.nativeCullGroup=undefined;this.nativeCullLayers=0;
    this.nativeClusterGroups=[];this.nativePairs=0;
  }
  /** Bytes of the per-layer native caster buffers. */
  get nativeCasterBytes():number{return (this.nativeDrawArguments?.size??0)+(this.nativeCulledInstances?.size??0)+(this.nativeCullRecords?.size??0);}
  private sizeNativeCasters():void{
    const layers=this.shadowLayerCount,instances=this.nativeRecords.length/2,groups=this.nativeGroups.length;
    if(!groups||!instances||this.nativeCullLayers===layers)return;
    this.releaseNativeCasters();this.nativeCullLayers=layers;
    const records=importedSurfaceShadowCullRecords(this.nativeGroups,this.nativeRecords,layers);
    const pairs=this.nativePairs=records[3]!,clusterArgs=layers*groups*NATIVE_SHADOW_ARGUMENT_WORDS;
    const args=new Uint32Array(clusterArgs+2*layers*groups*NATIVE_CLUSTER_ARGUMENT_WORDS);
    for(let layer=0;layer<layers;layer++)this.nativeGroups.forEach((group,index)=>args.set([group.indexCount,0,group.firstIndex,0,0],(layer*groups+index)*NATIVE_SHADOW_ARGUMENT_WORDS));
    for(let record=0;record<2*layers*groups;record++)args.set([MESH_SURFACE_CLUSTER_TRIANGLES*3,0,0,0],clusterArgs+record*NATIVE_CLUSTER_ARGUMENT_WORDS);
    const upload=(label:string,data:Uint32Array<ArrayBuffer>,usage:number)=>{const buffer=this.device.createBuffer({label,size:data.byteLength,usage,mappedAtCreation:true});new Uint32Array(buffer.getMappedRange()).set(data);buffer.unmap();return buffer;};
    this.nativeDrawArguments=upload("Native shadow culled indexed and cluster arguments",args,GPUBufferUsage.STORAGE|GPUBufferUsage.INDIRECT|GPUBufferUsage.COPY_SRC);
    this.nativeCullRecords=upload("Native shadow caster cull records",records,GPUBufferUsage.STORAGE);
    this.nativeCulledInstances=this.device.createBuffer({label:"Native shadow culled instance and cluster records",size:layers*(instances+2*pairs)*8,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_SRC});
    this.nativeCullGroup=this.device.createBindGroup({layout:this.nativeCullLayout,entries:[{binding:40,resource:{buffer:this.nativeCullRecords}},
      {binding:41,resource:{buffer:this.nativeCulledInstances}},{binding:42,resource:{buffer:this.nativeDrawArguments}}]});
    this.nativeClusterGroups=this.nativeGroups.map(group=>group.clusters.length?this.device.createBindGroup({label:`${group.asset} shadow cluster mesh`,layout:this.nativeClusterLayout,
      entries:[{binding:43,resource:{buffer:group.vertices}},{binding:44,resource:{buffer:group.indices}}]}):undefined);
  }
  /** Draws one layer's culled native casters; `bindMesh` binds a group's asset vertices and indices. */
  drawNativeCasters(pass:GPURenderPassEncoder,layer:number,bindMesh:(group:number)=>void):void{
    if(!this.nativeCulledInstances||!this.nativeDrawArguments||layer>=this.nativeCullLayers)return;
    const instances=this.nativeRecords.length/2;
    this.nativeGroups.forEach((group,index)=>{
      bindMesh(index);
      pass.setVertexBuffer(1,this.nativeCulledInstances!,(layer*instances+group.firstInstance)*8,group.instanceCount*8);
      pass.drawIndexedIndirect(this.nativeDrawArguments!,(layer*this.nativeGroups.length+index)*NATIVE_SHADOW_ARGUMENT_WORDS*4);
    });
  }
  /**
   * Draws the clusters one layer's cull kept on one route (0 plain, 1 tested),
   * a group at a time, with that route's pipeline set. Its layout leaves the
   * mesh arena's group empty; the caller rebinds that group after.
   */
  private drawNativeClusters(pass:GPURenderPassEncoder,layer:number,route:number):void{
    if(!this.nativeCulledInstances||!this.nativeDrawArguments||layer>=this.nativeCullLayers||!this.nativePairs)return;
    const layers=this.nativeCullLayers,instances=this.nativeRecords.length/2,groups=this.nativeGroups.length;
    pass.setBindGroup(1,this.emptyGroup);
    let first=0;
    this.nativeGroups.forEach((group,index)=>{
      const pairs=group.instanceCount*group.clusters.length,bind=this.nativeClusterGroups[index];
      if(pairs&&bind){
        pass.setBindGroup(3,bind);
        pass.setVertexBuffer(0,this.nativeCulledInstances!,(layers*instances+(route*layers+layer)*this.nativePairs+first)*8,pairs*8);
        pass.drawIndirect(this.nativeDrawArguments!,(layers*groups*NATIVE_SHADOW_ARGUMENT_WORDS+((route*layers+layer)*groups+index)*NATIVE_CLUSTER_ARGUMENT_WORDS)*4);
      }
      first+=pairs;
    });
  }
  /**
   * The views the maps are drawn from. A map is redrawn whole only when its
   * view changes: what casts into it is the mesh's to report, and a light's or
   * a material's colour casts nothing.
   */
  update(origin:readonly number[],extent:readonly number[],cellSize:readonly number[],direction:readonly number[],lights?:Uint32Array):void{
    const spots=rasterLocalShadowViews(lights,{origin,extent});
    const priorComplete=this.mapsComplete;
    this.mapsComplete=rasterLocalMapsComplete(lights,spots);
    if(this.mapsComplete!==priorComplete){
      this.invalidateVisibility();
      if(this.fullWidth)this.ensureSize(this.fullWidth,this.fullHeight);
      for(let layer=0;layer<this.shadowLayerCount;layer++)this.device.queue.writeBuffer(this.params,layer*RASTER_LIGHTING_PARAM_BYTES+12,new Uint32Array([this.visibilityControl]));
    }
    const key=[...origin,...extent,...cellSize,...direction,...spots.flatMap(spot=>[...spot.position,spot.near,...spot.direction,spot.tanHalfAngle,spot.far,spot.radius,spot.index,spot.pointFace,spot.penumbraRadius??0])].join(",");if(key===this.key)return;
    this.key=key;this.generation++;
    const radius=Math.max(.1,Math.hypot(...extent)*.5);
    this.localViews=spots;this.spotCount=spots.filter(spot=>spot.pointFace<0).length;
    this.shadowLayerCount=2+spots.length;
    // Native casters, when there are any, take a culled copy for each layer the maps hold now.
    this.updateShadowLayout();if(this.nativeCullLayers)this.sizeNativeCasters();
    for(let layer=0;layer<this.shadowLayerCount;layer++){
      const buffer=new ArrayBuffer(RASTER_LIGHTING_PARAM_BYTES),f=new Float32Array(buffer),u=new Uint32Array(buffer);
      u.set([this.generation,layer,spots.length,this.visibilityControl]);f.set(origin.map((v,i)=>v+extent[i]*.5),4);f[7]=radius*1.02;
      f[8]=radius*4;f[9]=Math.max(...cellSize);f[10]=this.aoContrast;f[11]=this.farAoTaps;f.set(direction,12);f[15]=this.coarseAoStrength;
      for(let slot=0;slot<spots.length;slot++){
        const spot=spots[slot]!,offset=16+slot*12;
        f.set([...spot.position,spot.near,...spot.direction,spot.tanHalfAngle,spot.far,spot.radius,spot.index,spot.pointFace+1],offset);
        if(spot.pointFace<0||spot.pointFace%6===0){u.set([slot+1,spot.pointFace<0?1:6,0,0],RASTER_LOCAL_LOOKUP_WORD+spot.index*4);f[RASTER_LOCAL_LOOKUP_WORD+spot.index*4+3]=spot.penumbraRadius??0;}
      }
      u.set([this.spotCount,this.shadowResolution/RASTER_POINT_SHADOW_SIZE,RASTER_POINT_SHADOW_SIZE,0],RASTER_LOCAL_LAYOUT_WORD);
      this.device.queue.writeBuffer(this.params,layer*RASTER_LIGHTING_PARAM_BYTES,buffer);
    }
  }
  /** A presentation-only change: preserve screen targets, native casters and simulation. */
  setShadowResolution(requested:number):void{
    const resolution=requested===4096 && this.device.limits.maxTextureDimension2D>=4096 ? 4096 : SVO_RASTER_SHADOW_SIZE;
    if(resolution===this.shadowResolution)return;
    this.shadowResolution=resolution;
    this.updateShadowLayout(true);
    this.invalidateNativeGeometry();
    for(let layer=0;layer<this.shadowLayerCount;layer++)this.device.queue.writeBuffer(this.params,layer*RASTER_LIGHTING_PARAM_BYTES+RASTER_LOCAL_LAYOUT_WORD*4,new Uint32Array([this.spotCount,this.shadowResolution/RASTER_POINT_SHADOW_SIZE,RASTER_POINT_SHADOW_SIZE,0]));
    for(let layer=0;layer<this.shadowLayerCount;layer++)this.device.queue.writeBuffer(this.params,layer*RASTER_LIGHTING_PARAM_BYTES+12,new Uint32Array([this.visibilityControl]));
  }
  private updateShadowLayout(force=false):void{
    const across=this.shadowResolution/RASTER_POINT_SHADOW_SIZE;
    const count=2+this.spotCount+Math.ceil((this.localViews.length-this.spotCount)/(across*across));
    if(force||count!==this.shadowPhysicalLayers){this.shadowPhysicalLayers=count;this.replaceShadowTexture();}
    else this.updateShadowViews();
  }
  /** The twin the static passes draw into while a triangle caster exists. */
  private replaceCachedTwin():void{
    this.shadowTwin?.destroy();this.shadowTwin=undefined;this.renderedCasterKey=undefined;
    if(this.triangleCasters.size)this.shadowTwin=this.device.createTexture({label:"Cached shadow maps under moving casters",size:[this.shadowResolution,this.shadowResolution,this.shadowPhysicalLayers],format:"depth32float",usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC});
  }
  private updateShadowViews():void{
    const tile=(layer:number)=>rasterShadowTile(this.localViews[layer-2],layer,this.spotCount,this.shadowResolution).layer;
    this.sampledShadowViews=Array.from({length:this.shadowLayerCount},(_,layer)=>this.shadow.createView({dimension:"2d",baseArrayLayer:tile(layer),arrayLayerCount:1}));
    this.shadowViews=this.shadowTwin?Array.from({length:this.shadowLayerCount},(_,layer)=>this.shadowTwin!.createView({dimension:"2d",baseArrayLayer:tile(layer),arrayLayerCount:1})):this.sampledShadowViews;
  }
  private replaceShadowTexture():void{
    const previous=this.shadow;
    this.shadow=this.device.createTexture({label:"Cached sun and local shadow atlas",size:[this.shadowResolution,this.shadowResolution,this.shadowPhysicalLayers],format:"depth32float",usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});
    this.replaceCachedTwin();
    this.updateShadowViews();
    this.invalidateVisibility();
    if(this.ao)this.bindScreenTargets();
    previous.destroy();
  }
  setCoarseAoStrength(strength:number):void{
    if(strength===this.coarseAoStrength)return;
    this.invalidateVisibility();this.coarseAoStrength=strength;
    for(let layer=0;layer<this.shadowLayerCount;layer++)this.device.queue.writeBuffer(this.params,layer*RASTER_LIGHTING_PARAM_BYTES+60,new Float32Array([strength]));
  }
  setFarAoTaps(taps:number):void{
    if(taps===this.farAoTaps)return;
    this.invalidateVisibility();this.farAoTaps=taps;
    for(let layer=0;layer<this.shadowLayerCount;layer++)this.device.queue.writeBuffer(this.params,layer*RASTER_LIGHTING_PARAM_BYTES+44,new Float32Array([taps]));
  }
  setAoContrast(contrast:number):void{
    if(contrast===this.aoContrast)return;
    this.invalidateVisibility();this.aoContrast=contrast;
    for(let layer=0;layer<this.shadowLayerCount;layer++)this.device.queue.writeBuffer(this.params,layer*RASTER_LIGHTING_PARAM_BYTES+40,new Float32Array([contrast]));
  }
  ensureSize(width:number,height:number):void{
    const fullWidth=width,fullHeight=height;
    const stride=2;
    width=Math.ceil(width/stride);height=Math.ceil(height/stride);
    if(this.consumer&&this.fullWidth===fullWidth&&this.fullHeight===fullHeight&&this.ao?.width===width&&this.ao?.height===height&&this.lightVisibility?.depthOrArrayLayers===this.storedVisibilityLayers)return;
    this.invalidateVisibility();this.fullWidth=fullWidth;this.fullHeight=fullHeight;
    this.exactRequests?.destroy();this.exactIndirect?.destroy();
    this.exactRequests=this.device.createBuffer({label:"Unrepresented visibility receivers",size:(4+fullWidth*fullHeight*2)*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST});
    this.exactIndirect=this.device.createBuffer({label:"Exact visibility indirect dispatch",size:12,usage:GPUBufferUsage.INDIRECT|GPUBufferUsage.COPY_DST});
    this.tileRequests?.destroy();this.tileIndirect?.destroy();
    this.tileRequests=this.device.createBuffer({label:"Occupied lighting tiles",size:(4+Math.ceil(fullWidth/16)*Math.ceil(fullHeight/16))*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST});
    this.tileIndirect=this.device.createBuffer({label:"Lighting tile indirect dispatch",size:12,usage:GPUBufferUsage.INDIRECT|GPUBufferUsage.COPY_DST});
    this.temporalSelf?.destroy();
    this.temporalSelf=this.device.createBuffer({label:"Temporal visibility dirty tiles",size:Math.max(4,Math.ceil(fullWidth/16)*Math.ceil(fullHeight/16)*4),usage:GPUBufferUsage.STORAGE});
    this.aoImportance?.destroy();this.aoImportance=this.device.createTexture({label:"Screen-space AO importance",size:[width,height],mipLevelCount:Math.min(9,1+Math.floor(Math.log2(Math.max(width,height)))),format:"r32float",usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.STORAGE_BINDING});
    this.aoImportanceView=this.aoImportance.createView();
    this.importanceMipGroups=Array.from({length:this.aoImportance.mipLevelCount-1},(_,i)=>this.device.createBindGroup({layout:this.importanceMipLayout,entries:[
      {binding:0,resource:this.aoImportance!.createView({baseMipLevel:i,mipLevelCount:1})},
      {binding:1,resource:this.aoImportance!.createView({baseMipLevel:i+1,mipLevelCount:1})},
    ]}));
    this.classifyGroup=this.device.createBindGroup({layout:this.classifyLayout,entries:[{binding:0,resource:{buffer:this.params,offset:0,size:RASTER_LIGHTING_PARAM_BYTES}},{binding:17,resource:{buffer:this.tileRequests}},{binding:22,resource:{buffer:this.aoRange}},{binding:24,resource:this.aoImportance.createView({baseMipLevel:0,mipLevelCount:1})}]});
    this.temporalGroups=[0,1].map(parity=>this.device.createBindGroup({label:"Temporal visibility tiles",layout:this.temporalLayout,entries:[
      {binding:0,resource:{buffer:this.params,offset:0,size:RASTER_LIGHTING_PARAM_BYTES}},{binding:17,resource:{buffer:this.tileRequests!}},
      {binding:23,resource:this.aoImportanceView!},{binding:31,resource:{buffer:this.temporalParams}},
      {binding:32,resource:{buffer:this.casterMasks[parity]!}},{binding:33,resource:{buffer:this.casterMasks[1-parity]!}},
      {binding:34,resource:{buffer:this.temporalSelf!}},{binding:35,resource:{buffer:this.rangeChangedDrawArgs}}]}));
    this.lightVisibility?.destroy();this.lightVisibility=this.device.createTexture({label:"Current-frame all-light visibility RGB10",size:[fullWidth,fullHeight,this.storedVisibilityLayers],format:"r32uint",usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.STORAGE_BINDING|GPUTextureUsage.COPY_SRC});
    this.guide?.destroy();this.guide=this.device.createTexture({label:"Resolved visibility reconstruction",size:[fullWidth,fullHeight],format:"rg32uint",usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.STORAGE_BINDING|GPUTextureUsage.COPY_SRC});
    this.ao?.destroy();this.ao=this.device.createTexture({label:"Half-resolution sun visibility and horizon AO",size:[width,height],format:"rgba16float",usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.STORAGE_BINDING});
    this.shadowVisibility?.destroy();this.shadowVisibility=this.device.createTexture({label:"Half-resolution sun visibility",size:[width,height],format:"r32float",usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.STORAGE_BINDING});
    this.bindScreenTargets();
  }
  private bindScreenTargets():void{
    const uniform={buffer:this.params,offset:0,size:RASTER_LIGHTING_PARAM_BYTES};const view=this.ao!.createView();const shadowView=this.shadowVisibility!.createView();
    this.aoGroup=this.device.createBindGroup({layout:this.aoLayout,entries:[{binding:23,resource:this.aoImportanceView!},{binding:21,resource:{buffer:this.aoRange}},{binding:0,resource:uniform},{binding:1,resource:this.shadow.createView({dimension:"2d-array"})},{binding:2,resource:this.sampler},{binding:4,resource:view},{binding:6,resource:shadowView},{binding:16,resource:{buffer:this.tileRequests!}}]});
    const common:GPUBindGroupEntry[]=[{binding:23,resource:this.aoImportanceView!},{binding:21,resource:{buffer:this.aoRange}},{binding:0,resource:uniform},{binding:1,resource:this.shadow.createView({dimension:"2d-array"})},{binding:2,resource:this.sampler},{binding:3,resource:view},{binding:5,resource:shadowView}];
    const lightView=this.lightVisibility!.createView({dimension:"2d-array"});
    this.consumer=this.device.createBindGroup({layout:this.consumerLayout,entries:[...common,{binding:14,resource:lightView},{binding:19,resource:this.guide!.createView()}]});
    this.lightGroup=this.device.createBindGroup({layout:this.lightLayout,entries:[...common,{binding:15,resource:lightView},{binding:18,resource:this.guide!.createView()},{binding:16,resource:{buffer:this.tileRequests!}},{binding:20,resource:{buffer:this.exactRequests!}}]});
  }
  setVisibilityEnabled(enabled:boolean):void{
    if(this.visibilityEnabled===enabled)return;
    this.invalidateVisibility();this.visibilityEnabled=enabled;
    if(this.fullWidth)this.ensureSize(this.fullWidth,this.fullHeight);
    for(let layer=0;layer<this.shadowLayerCount;layer++)this.device.queue.writeBuffer(this.params,layer*RASTER_LIGHTING_PARAM_BYTES+12,new Uint32Array([this.visibilityControl]));
  }
  setVisibilityTilingEnabled(enabled:boolean):void{
    if(this.visibilityTilingEnabled===enabled)return;
    this.invalidateVisibility();this.visibilityTilingEnabled=enabled;
    for(let layer=0;layer<this.shadowLayerCount;layer++)this.device.queue.writeBuffer(this.params,layer*RASTER_LIGHTING_PARAM_BYTES+12,new Uint32Array([this.visibilityControl]));
  }
  setVisibilityLayers(layers:number,waterShadows=false):void{
    if(this.visibilityLayers===layers&&this.visibilityWaterShadows===waterShadows)return;
    this.invalidateVisibility();this.visibilityLayers=layers;this.visibilityWaterShadows=waterShadows;
    if(this.fullWidth)this.ensureSize(this.fullWidth,this.fullHeight);
  }
  private readonly aoPassDescriptor: GPUComputePassDescriptor = { label: "Half-resolution sun visibility and horizon AO" };
  private renderedSettledGeneration = -1;

  encode(encoder:GPUCommandEncoder,pipelines:RasterAoPipelines,scene:GPUBindGroup,mesh:GPUBindGroup,split:GPUBindGroup,state:GPUBuffer,arenaQuads:number,aoEnabled:boolean,shadowsEnabled:boolean,shadowComplete?:()=>void,aoComplete?:()=>void,settledMeshKey?:string,drawNative?:(pass:GPURenderPassEncoder,layer:number,cutPipeline?:GPURenderPipeline,cachedPipeline?:GPURenderPipeline)=>void,receiverKey?:string,partialShade?:{shade?:{x:number;y:number;width:number;height:number};temporal?:RasterTemporalFrame}):void{
    if(state!==this.meshState){this.renderedSettledKey=undefined;this.meshState=state;this.cacheGroup=this.device.createBindGroup({layout:this.cacheLayout,entries:[{binding:0,resource:{buffer:state}},{binding:1,resource:{buffer:this.params,offset:0,size:64}},{binding:2,resource:{buffer:this.cache}},{binding:3,resource:{buffer:this.redraw}}]});}
    const settledKey=settledMeshKey;
    const staticReuse=settledKey!==undefined&&settledKey===this.renderedSettledKey&&this.renderedSettledGeneration===this.generation;
    // A moving caster alone copies the cached maps and draws itself over them;
    // its pose is part of what the sampled maps show.
    const casterRedraw=shadowsEnabled&&this.shadowTwin!==undefined&&pipelines.triangleShadow!==undefined&&(!staticReuse||this.triangleCasterKey!==this.renderedCasterKey);
    const reuse=staticReuse&&!casterRedraw;
    if(!shadowsEnabled)this.renderedSettledKey=undefined;
    if(shadowsEnabled&&!staticReuse){
    const invalidation=encoder.beginComputePass({label:"Raster shadow cache check"});invalidation.setPipeline(this.cachePipeline!);invalidation.setBindGroup(0,this.cacheGroup!);invalidation.dispatchWorkgroups(1);invalidation.end();
    if(pipelines.nativeCull&&pipelines.nativeCullReset&&this.nativeCullGroup&&drawNative){
      // The instances that cast into each layer's redraw; the cache check above wrote the redraw.
      const cull=encoder.beginComputePass({label:"Native shadow caster cull"});
      cull.setBindGroup(0,scene);cull.setBindGroup(1,this.emptyGroup);cull.setBindGroup(2,this.shadowGroups[0]!);cull.setBindGroup(3,this.nativeCullGroup);
      cull.setPipeline(pipelines.nativeCullReset);cull.dispatchWorkgroups(Math.ceil(this.nativeCullLayers*this.nativeGroups.length/64));
      cull.setPipeline(pipelines.nativeCull);
      const groups=Math.ceil(this.nativeRecords.length/2/64);
      for(let layer=0;layer<this.shadowLayerCount;layer++){cull.setBindGroup(2,this.shadowGroups[layer]!);cull.dispatchWorkgroups(groups);}
      if(pipelines.nativeClusterCull&&this.nativePairs){
        // The clusters of the instances only part of which casts into a layer's redraw.
        cull.setPipeline(pipelines.nativeClusterCull);
        const pairGroups=Math.ceil(this.nativePairs/64);
        for(let layer=0;layer<this.shadowLayerCount;layer++){cull.setBindGroup(2,this.shadowGroups[layer]!);cull.dispatchWorkgroups(Math.min(pairGroups,65535),Math.ceil(pairGroups/65535));}
      }
      cull.end();
    }
    // The casters of a partial redraw, then their count for the draws below.
    const groups=Math.ceil(arenaQuads/64);
    const list=encoder.beginComputePass({label:"Raster shadow redraw casters"});list.setPipeline(pipelines.casters);list.setBindGroup(0,scene);list.setBindGroup(1,mesh);list.setBindGroup(2,this.casterGroup);list.dispatchWorkgroups(Math.min(groups,65535),Math.max(1,Math.ceil(groups/65535)));list.end();
    const counted=encoder.beginComputePass({label:"Raster shadow caster count"});counted.setPipeline(this.resolvePipeline!);counted.setBindGroup(0,this.cacheGroup!);counted.dispatchWorkgroups(1);counted.end();
    // Keep all tiles of a physical attachment in one pass. A separate pass per
    // cube face forces tile-based GPUs to load/store the entire atlas layer,
    // even when GPU invalidation has reduced every indirect draw to zero.
    for(let layer=0;layer<this.shadowLayerCount;){
      const physical=rasterShadowTile(this.localViews[layer-2],layer,this.spotCount,this.shadowResolution).layer;
      const pass=encoder.beginRenderPass({label:layer<2?`Cached sun shadow ${layer}`:`Cached local shadow atlas ${physical}`,colorAttachments:[],depthStencilAttachment:{view:this.shadowViews[layer],depthLoadOp:"load",depthStoreOp:"store"}});
      pass.setBindGroup(0,scene);pass.setBindGroup(1,mesh);
      do{
        const tile=rasterShadowTile(this.localViews[layer-2],layer,this.spotCount,this.shadowResolution);
        pass.setViewport(tile.x,tile.y,tile.size,tile.size,0,1);pass.setScissorRect(tile.x,tile.y,tile.size,tile.size);
        pass.setBindGroup(2,this.shadowGroups[layer]);pass.setPipeline(pipelines.terrain);pass.drawIndirect(this.cache,0);pass.setPipeline(pipelines.shadow);pass.drawIndirect(this.cache,16);
        if(pipelines.nativeShadow&&drawNative){
          pass.setPipeline(pipelines.nativeShadow);drawNative(pass,layer,pipelines.nativeCut,pipelines.nativeCachedCut);
          if(pipelines.nativeClusterPlain&&pipelines.nativeCluster&&this.nativePairs){
            pass.setPipeline(pipelines.nativeClusterPlain);this.drawNativeClusters(pass,layer,0);
            pass.setPipeline(pipelines.nativeCluster);this.drawNativeClusters(pass,layer,1);pass.setBindGroup(1,mesh);
          }
        }
        layer++;
      }while(layer<this.shadowLayerCount&&rasterShadowTile(this.localViews[layer-2],layer,this.spotCount,this.shadowResolution).layer===physical);
      pass.end();
    }
    this.renderedSettledKey=settledKey;this.renderedSettledGeneration=this.generation;
    }else if(shadowsEnabled){
      encoder.clearBuffer(this.cache,0,32);
    }
    const triangleShadow=pipelines.triangleShadow;
    if(casterRedraw&&this.shadowTwin&&triangleShadow){
      // The cells the casters cover now; the other mask keeps those of the last redraw, still in the maps until now.
      if(pipelines.casterMask){
        this.casterMaskParity^=1;encoder.clearBuffer(this.casterMasks[this.casterMaskParity]!);
        const mask=encoder.beginComputePass({label:"Moving caster sun-map cells"});mask.setPipeline(pipelines.casterMask);
        mask.setBindGroup(0,scene);mask.setBindGroup(1,this.casterMaskGroups[this.casterMaskParity]!);mask.setBindGroup(2,this.shadowGroups[0]!);
        for(const caster of this.triangleCasters.values()){
          const groups=Math.ceil(caster.source.triangleCount/64);if(!groups)continue;
          mask.setBindGroup(3,caster.group);mask.dispatchWorkgroups(Math.min(groups,65535),Math.ceil(groups/65535));
        }
        mask.end();
      }
      encoder.copyTextureToTexture({texture:this.shadowTwin},{texture:this.shadow},[this.shadowResolution,this.shadowResolution,this.shadowPhysicalLayers]);
      for(let layer=0;layer<this.shadowLayerCount;){
        const physical=rasterShadowTile(this.localViews[layer-2],layer,this.spotCount,this.shadowResolution).layer;
        const pass=encoder.beginRenderPass({label:`Moving shadow casters ${physical}`,colorAttachments:[],depthStencilAttachment:{view:this.sampledShadowViews[layer]!,depthLoadOp:"load",depthStoreOp:"store"}});
        pass.setPipeline(triangleShadow);pass.setBindGroup(0,scene);pass.setBindGroup(1,this.emptyGroup);
        do{
          const tile=rasterShadowTile(this.localViews[layer-2],layer,this.spotCount,this.shadowResolution);
          pass.setViewport(tile.x,tile.y,tile.size,tile.size,0,1);pass.setScissorRect(tile.x,tile.y,tile.size,tile.size);
          pass.setBindGroup(2,this.shadowGroups[layer]);
          for(const caster of this.triangleCasters.values()){pass.setBindGroup(3,caster.group);pass.draw(3*caster.source.triangleCount);}
          layer++;
        }while(layer<this.shadowLayerCount&&rasterShadowTile(this.localViews[layer-2],layer,this.spotCount,this.shadowResolution).layer===physical);
        pass.end();
      }
      this.renderedCasterKey=this.triangleCasterKey;
    }
    if(shadowsEnabled)shadowComplete?.();
    // Reuse only after an unchanged, settled shadow publication and an explicit
    // complete receiver-input key. Moving views always execute all producers.
    const reuseVisibility=this.visibilityEnabled&&reuse&&receiverKey!==undefined&&receiverKey===this.visibilityCacheKey;
    this.visibilityCacheKey=receiverKey;
    this.visibilityLastFrameReused=reuseVisibility;
    // The guards only raise the full-frame draw; a reused visibility frame changed nothing, so it stays at zero.
    if(partialShade)encoder.clearBuffer(this.rangeChangedDrawArgs);
    const produces=(aoEnabled||shadowsEnabled)&&this.visibilityEnabled;
    const temporal=partialShade?.temporal;
    const flags=`${aoEnabled}:${shadowsEnabled}:${this.mapsComplete}:${this.storedVisibilityLayers}:${this.visibilityQueueEnabled}`;
    // Reuse tiles only after the frame just before this one produced every output, under the same flags, with the
    // static maps unchanged since (staticReuse: only the moving casters redrew) and only sun maps.
    this.temporalDecline=!temporal?.inputs?"inputs":!produces?"off":!pipelines.temporalSelf||!pipelines.temporalList||!pipelines.temporalFinalize||!pipelines.casterMask||!this.temporalSelf?"pipelines"
      :this.visibilityTilingEnabled?"tiling":!this.visibilityQueueEnabled?"queue":!staticReuse?"shadows":this.shadowLayerCount!==2||this.spotCount?"local maps"
      :this.lastProducedSerial===undefined||this.lastProducedSerial!==temporal.serial-1?"history":this.lastProducedFlags!==flags?"flags"
      :temporal.inputs.spheres.length>4*RASTER_TEMPORAL_MAX_SPHERES||temporal.inputs.lights.length>RASTER_TEMPORAL_MAX_LIGHTS?"bodies"
      :aoEnabled&&this.farAoTaps<36&&!this.rangeGuard?"range":undefined;
    const temporalFrame=!reuseVisibility&&this.temporalDecline===undefined;
    this.lastProducedSerial=produces&&!reuseVisibility?temporal?.serial:undefined;this.lastProducedFlags=flags;
    this.setTemporalControl(temporalFrame);
    if(reuseVisibility){this.visibilityReusedFrames++;return;}
    this.visibilityProducedFrames++;
    if(aoEnabled&&this.farAoTaps<36){
      encoder.clearBuffer(this.aoRange);
      const range=encoder.beginComputePass({label:"Normalize visible AO footprint"});
      range.setPipeline(pipelines.aoRange);range.setBindGroup(0,scene);range.setBindGroup(1,split);range.setBindGroup(2,this.classifyGroup!);
      range.dispatchWorkgroups(Math.ceil(this.ao!.width/16),Math.ceil(this.ao!.height/16));range.end();
      const guard=this.rangeGuard;
      if(guard){const changed=encoder.beginComputePass({label:"AO footprint range change"});changed.setPipeline(guard.pipeline);changed.setBindGroup(0,guard.group);changed.dispatchWorkgroups(1);changed.end();}
      if(this.farAoTaps<24){
        const bounds=encoder.beginComputePass({label:"Build AO importance bounds"});bounds.setPipeline(this.importanceMipPipeline!);
        this.importanceMipGroups.forEach((group,i)=>{bounds.setBindGroup(0,group);bounds.dispatchWorkgroups(Math.ceil(Math.max(1,this.ao!.width>>(i+1))/8),Math.ceil(Math.max(1,this.ao!.height>>(i+1))/8));});bounds.end();
      }
    }
    const tiled=this.visibilityTilingEnabled||temporalFrame;
    if(temporalFrame&&temporal?.inputs){
      this.temporalFrames++;
      const {redraw,spheres,lights}=temporal.inputs,words=this.temporalWords;
      new Int32Array(words,0,4).set([redraw.x,redraw.y,redraw.x+redraw.width,redraw.y+redraw.height]);
      new Uint32Array(words,16,4).set([spheres.length/4,lights.length,0,0]);
      const floats=new Float32Array(words,32);floats.fill(0);
      lights.forEach((light,i)=>floats.set([light.x,light.y,light.z,0],i*4));
      floats.set(spheres,RASTER_TEMPORAL_MAX_LIGHTS*4);
      this.device.queue.writeBuffer(this.temporalParams,0,words);
      encoder.clearBuffer(this.tileRequests!,0,4);
      const pass=encoder.beginComputePass({label:"Temporal visibility tiles"});
      pass.setBindGroup(0,scene);pass.setBindGroup(1,split);pass.setBindGroup(2,this.temporalGroups[this.casterMaskParity]!);
      const columns=Math.ceil(this.fullWidth/16),rows=Math.ceil(this.fullHeight/16);
      pass.setPipeline(pipelines.temporalSelf!);pass.dispatchWorkgroups(columns,rows);
      pass.setPipeline(pipelines.temporalList!);pass.dispatchWorkgroups(Math.ceil(columns*rows/64));
      pass.setPipeline(pipelines.temporalFinalize!);pass.dispatchWorkgroups(1);pass.end();
      encoder.copyBufferToBuffer(this.tileRequests!,4,this.tileIndirect!,0,12);
    }
    if((aoEnabled||shadowsEnabled)&&this.visibilityEnabled&&this.visibilityTilingEnabled){
      encoder.clearBuffer(this.tileRequests!,0,4);
      const pass=encoder.beginComputePass({label:"Classify occupied visibility tiles"});
      pass.setBindGroup(0,scene);pass.setBindGroup(1,split);pass.setBindGroup(2,this.classifyGroup!);
      pass.setPipeline(pipelines.classify);pass.dispatchWorkgroups(Math.ceil(this.fullWidth/16),Math.ceil(this.fullHeight/16));
      pass.setPipeline(pipelines.finalize);pass.dispatchWorkgroups(1);pass.end();
      encoder.copyBufferToBuffer(this.tileRequests!,4,this.tileIndirect!,0,12);
    }
    if(aoEnabled||shadowsEnabled){const ao=encoder.beginComputePass(this.aoPassDescriptor);ao.setPipeline(this.visibilityEnabled?pipelines.aoTiled:pipelines.ao);ao.setBindGroup(0,scene);ao.setBindGroup(1,split);ao.setBindGroup(2,this.aoGroup!);if(this.visibilityEnabled&&tiled)ao.dispatchWorkgroupsIndirect(this.tileIndirect!,0);else ao.dispatchWorkgroups(Math.ceil(this.ao!.width/8),Math.ceil(this.ao!.height/8));ao.end();}
    if((aoEnabled||shadowsEnabled)&&this.visibilityEnabled){
      encoder.clearBuffer(this.exactRequests!,0,4);
      for(const [pipeline,label] of [
        [this.mapsComplete&&pipelines.mappedLights?pipelines.mappedLights:pipelines.lights,"Reduced all-light visibility"],
        [this.visibilityQueueEnabled?pipelines.lightEdges:this.mapsComplete&&pipelines.mappedInlineEdges?pipelines.mappedInlineEdges:pipelines.inlineEdges,"Resolve visibility and exact edges"],
      ] as const){
        if(label==="Reduced all-light visibility"&&!shadowsEnabled)continue;
        const pass=encoder.beginComputePass({label});pass.setPipeline(pipeline);pass.setBindGroup(0,scene);pass.setBindGroup(1,split);pass.setBindGroup(2,this.lightGroup!);if(tiled&&pipeline!==pipelines.inlineEdges&&pipeline!==pipelines.mappedInlineEdges)pass.dispatchWorkgroupsIndirect(this.tileIndirect!,0);else pass.dispatchWorkgroups(Math.ceil((label!=="Reduced all-light visibility"?Math.ceil(this.fullWidth/2):this.ao!.width)/8),Math.ceil((label!=="Reduced all-light visibility"?Math.ceil(this.fullHeight/2):this.ao!.height)/8));pass.end();
      }
    }
    if((aoEnabled||shadowsEnabled)&&this.visibilityEnabled&&this.visibilityQueueEnabled){
      const size=encoder.beginComputePass({label:"Prepare exact visibility exceptions"});
      size.setPipeline(pipelines.exactFinalize);size.setBindGroup(0,scene);size.setBindGroup(1,split);size.setBindGroup(2,this.lightGroup!);size.dispatchWorkgroups(1);size.end();
      encoder.copyBufferToBuffer(this.exactRequests!,4,this.exactIndirect!,0,12);
      if(aoEnabled){
        const contact=encoder.beginComputePass({label:"Exact receiver contact AO"});
        contact.setPipeline(pipelines.exactContact);contact.setBindGroup(0,scene);contact.setBindGroup(1,split);contact.setBindGroup(2,this.lightGroup!);contact.dispatchWorkgroupsIndirect(this.exactIndirect!,0);contact.end();
      }
      const exact=encoder.beginComputePass({label:"Exact visibility exceptions"});
      exact.setPipeline(this.mapsComplete&&pipelines.mappedExactEdges?pipelines.mappedExactEdges:pipelines.exactEdges);exact.setBindGroup(0,scene);exact.setBindGroup(1,split);exact.setBindGroup(2,this.lightGroup!);exact.dispatchWorkgroupsIndirect(this.exactIndirect!,0);exact.end();
    }
    // A partial re-shade's guard compares this frame's visibility with the last copy, then keeps this frame's.
    const produced=(aoEnabled||shadowsEnabled)&&this.visibilityEnabled;
    if(partialShade&&produced&&this.shadeGuardPipeline){
      const history=this.shadeHistoryFor();
      if(partialShade.shade&&this.shadeHistoryValid){
        const{shade}=partialShade;this.shadeGuardWords.set([shade.x,shade.y,shade.x+shade.width,shade.y+shade.height]);
        this.device.queue.writeBuffer(this.shadeGuardParams,0,this.shadeGuardWords);
        const guard=encoder.beginComputePass({label:"Partial re-shade input guard"});guard.setPipeline(this.shadeGuardPipeline);guard.setBindGroup(0,scene);guard.setBindGroup(1,split);guard.setBindGroup(2,history.group);
        guard.dispatchWorkgroups(Math.ceil(this.fullWidth/8),Math.ceil(this.fullHeight/8));guard.end();
      }
      encoder.copyTextureToTexture({texture:this.guide!},{texture:history.guide},[this.fullWidth,this.fullHeight]);
      encoder.copyTextureToTexture({texture:this.lightVisibility!},{texture:history.light},[this.fullWidth,this.fullHeight,this.lightVisibility!.depthOrArrayLayers]);
      this.shadeHistoryValid=true;
    }else if(produced)this.shadeHistoryValid=false;
    if(aoEnabled||shadowsEnabled)aoComplete?.();
  }
  /** The params' control word carries the tile-list bit only on a temporal frame (rasterQueuedCoordinate). */
  private setTemporalControl(enabled:boolean):void{
    if(Boolean(this.temporalControl)===enabled)return;
    this.temporalControl=enabled;
    for(let layer=0;layer<this.shadowLayerCount;layer++)this.device.queue.writeBuffer(this.params,layer*RASTER_LIGHTING_PARAM_BYTES+12,new Uint32Array([this.visibilityControl]));
  }
  get temporalStatistics(){return {frames:this.temporalFrames,decline:this.temporalDecline};}
  /** Whether a partial re-shade can be guarded this frame (rangeChangedDrawArgs): the guards are compiled and last
   * frame's visibility was kept. */
  get partialShadeReady():boolean{return this.rangeGuard!==undefined&&this.shadeGuardPipeline!==undefined&&this.shadeHistoryValid&&this.shadeHistory?.source===this.guide;}
  private shadeHistoryFor():{guide:GPUTexture;light:GPUTexture;group:GPUBindGroup;source:GPUTexture}{
    const guide=this.guide!,light=this.lightVisibility!;
    if(this.shadeHistory?.source===guide&&this.shadeHistory.light.depthOrArrayLayers===light.depthOrArrayLayers)return this.shadeHistory;
    this.shadeHistory?.guide.destroy();this.shadeHistory?.light.destroy();this.shadeHistoryValid=false;
    const usage=GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST;
    const previousGuide=this.device.createTexture({label:"Previous visibility reconstruction",size:[guide.width,guide.height],format:guide.format,usage});
    const previousLight=this.device.createTexture({label:"Previous all-light visibility",size:[light.width,light.height,light.depthOrArrayLayers],format:light.format,usage});
    const group=this.device.createBindGroup({label:"Partial re-shade input guard",layout:this.shadeGuardLayout,entries:[
      {binding:25,resource:{buffer:this.shadeGuardParams}},{binding:26,resource:{buffer:this.rangeChangedDrawArgs}},
      {binding:27,resource:guide.createView()},{binding:28,resource:previousGuide.createView()},
      {binding:29,resource:light.createView({dimension:"2d-array"})},{binding:30,resource:previousLight.createView({dimension:"2d-array"})}]});
    return this.shadeHistory={guide:previousGuide,light:previousLight,group,source:guide};
  }
  private async createRangeGuard():Promise<{pipeline:GPUComputePipeline;group:GPUBindGroup}>{
    const pipeline=await this.device.createComputePipelineAsync({label:"AO footprint range change",layout:"auto",compute:{entryPoint:"main",module:this.device.createShaderModule({code:/* wgsl */`
@group(0) @binding(0) var<storage,read> current:array<u32,4>;
@group(0) @binding(1) var<storage,read_write> previous:array<u32,4>;
@group(0) @binding(2) var<storage,read_write> draw:array<u32,4>;
@compute @workgroup_size(1) fn main(){
  var changed=false;
  for(var i=0u;i<4u;i++){if(current[i]!=previous[i]){changed=true;}previous[i]=current[i];}
  draw[0]=select(0u,3u,changed);draw[1]=select(0u,1u,changed);draw[2]=0u;draw[3]=0u;
}`})}});
    return {pipeline,group:this.device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:this.aoRange}},{binding:1,resource:{buffer:this.aoRangePrevious}},{binding:2,resource:{buffer:this.rangeChangedDrawArgs}}]})};
  }
  destroy():void{this.temporalParams.destroy();this.temporalSelf?.destroy();for(const mask of this.casterMasks)mask.destroy();this.shadeGuardParams.destroy();this.shadeHistory?.guide.destroy();this.shadeHistory?.light.destroy();this.aoRangePrevious.destroy();this.rangeChangedDrawArgs.destroy();this.shadowTwin?.destroy();for(const caster of this.triangleCasters.values())caster.uniform.destroy();this.triangleCasters.clear();this.aoImportance?.destroy();this.aoRange.destroy();this.nativeDrawArguments?.destroy();this.nativeCulledInstances?.destroy();this.nativeCullRecords?.destroy();this.params.destroy();this.cache.destroy();this.redraw.destroy();this.casters.destroy();this.shadow.destroy();this.ao?.destroy();this.shadowVisibility?.destroy();this.lightVisibility?.destroy();this.guide?.destroy();this.tileRequests?.destroy();this.tileIndirect?.destroy();this.exactRequests?.destroy();this.exactIndirect?.destroy();}
}
