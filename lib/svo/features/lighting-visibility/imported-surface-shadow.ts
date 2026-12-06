/** Finest imported surfaces are shared by primary visibility and shadow maps.
 * Every instance is retained here: camera-selected LOD/visibility is never a
 * valid caster list, because an off-camera tree can shade a visible receiver. */
export interface ImportedSurfaceShadowGroup {
  readonly asset: string;
  readonly firstInstance: number;
  readonly instanceCount: number;
}

export function importedSurfaceShadowInstances(
  instances: readonly { readonly asset: string; readonly index: number }[],
  radiusFor: (asset: string) => number,
): { readonly groups: readonly ImportedSurfaceShadowGroup[]; readonly records: Uint32Array<ArrayBuffer> } {
  const byAsset = new Map<string, number[]>();
  for (const instance of instances) {
    if (!Number.isInteger(instance.index) || instance.index < 0 || instance.index > 0xffffffff) throw new RangeError("Invalid native shadow primitive identity");
    let entries = byAsset.get(instance.asset);
    if (!entries) { entries = []; byAsset.set(instance.asset, entries); }
    entries.push(instance.index);
  }
  const records = new Uint32Array(instances.length * 2), floats = new Float32Array(records.buffer);
  const groups: ImportedSurfaceShadowGroup[] = [];
  let offset = 0;
  for (const [asset, indices] of byAsset) {
    const radius = radiusFor(asset);
    if (!Number.isFinite(radius) || radius <= 0) throw new RangeError(`Invalid native shadow radius for ${asset}`);
    groups.push({ asset, firstInstance: offset, instanceCount: indices.length });
    for (const index of indices) { records[offset * 2] = index; floats[offset * 2 + 1] = radius; offset++; }
  }
  return { groups, records };
}

/** Appended to the shadow producer, sharing its exact sun/spot projection and
 * edit rectangle. Level zero is the complete native mesh, with no camera LOD. */
export const importedSurfaceShadowWGSL = /* wgsl */ `
fn rasterNativeCasterVisible(centre:vec3f,radius:f32,layer:u32)->bool{
  let mode=rasterShadowRedraw.minimum.w;
  if(mode==0u){return false;}
  if(layer>=2u){
    let spot=rasterLighting.spots[layer-2u];
    let depth=dot(centre-spot.positionNear.xyz,spot.directionTan.xyz);
    if(depth+radius<spot.positionNear.w||depth-radius>spot.rangeRadiusIndex.x){return false;}
  }else{
    let z=rasterShadowPosition(centre,layer).z;let reach=radius/rasterLighting.depthCell.x;
    if(z+reach<0.0||z-reach>1.0){return false;}
  }
  let bounds=rasterShadowRectangle(centre,vec3f(radius),layer);
  if(any(abs(bounds.xy)>vec2f(1.0)+bounds.zw)){return false;}
  if(!rasterShadowRedrawWhole()){
    let redraw=rasterShadowRectangle(rasterShadowRedrawCentre(),rasterShadowRedrawHalf(),layer);
    if(any(abs(bounds.xy-redraw.xy)>bounds.zw+redraw.zw)){return false;}
  }
  return true;
}
struct RasterNativeShadowVertex { @builtin(position) position:vec4f, @location(0) world:vec3f }
// Only instances the cull kept for this layer reach here: each already casts into its redraw.
@vertex fn rasterNativeShadowVertex(@location(0) local:vec3f,@location(1) primitive:u32)->RasterNativeShadowVertex{
  let record=dryPrimitive(primitive);let layer=rasterLighting.control.y;
  let world=svoPrimitiveCenter_m(record)+svoQuaternionRotate(record.orientation,local);
  if(layer>=2u){return RasterNativeShadowVertex(rasterSpotClip(world,rasterLighting.spots[layer-2u]),world);}
  return RasterNativeShadowVertex(vec4f(rasterShadowPosition(world,layer),1),world);
}
@fragment fn rasterNativeShadowFragment(input:RasterNativeShadowVertex)->@builtin(frag_depth) f32{
  if(importedSurfaceRemoved(input.world,0xffffffffu)){discard;}
  let layer=rasterLighting.control.y;
  if(layer>=2u){let spot=rasterLighting.spots[layer-2u];if(spot.rangeRadiusIndex.w>0.0&&distance(input.world,spot.positionNear.xyz)<=spot.rangeRadiusIndex.y){discard;}}
  return input.position.z;
}
struct RasterNativeCutVertex { @builtin(position) position:vec4f, @location(0) @interpolate(flat) cut:u32, @location(1) world:vec3f }
@vertex fn rasterNativeCutVertex(@builtin(vertex_index) vertex:u32,@builtin(instance_index) cut:u32)->RasterNativeCutVertex{
  let bounds=importedCutBounds(cut);let layer=rasterLighting.control.y;
  if(!rasterNativeCasterVisible(.5*(bounds[0]+bounds[1]),.5*length(bounds[1]-bounds[0]),layer)){return RasterNativeCutVertex(vec4f(2,2,2,1),cut,vec3f(0));}
  let world=importedCutProxy(vertex,cut);
  if(layer>=2u){return RasterNativeCutVertex(rasterSpotClip(world,rasterLighting.spots[layer-2u]),cut,world);}
  return RasterNativeCutVertex(vec4f(rasterShadowPosition(world,layer),1),cut,world);
}
fn rasterNativeCutDepth(input:RasterNativeCutVertex)->f32{
  let layer=rasterLighting.control.y;
  if(layer>=2u){
    let spot=rasterLighting.spots[layer-2u];let basis=rasterSpotBasis(spot);
    let ray=normalize(input.world-spot.positionNear.xyz);let cosine=dot(ray,basis[2]);
    let start=select(spot.positionNear.w/cosine,max(spot.positionNear.w/cosine,spot.rangeRadiusIndex.y),spot.rangeRadiusIndex.w>0.0);
    let hit=importedCutHit(input.cut,spot.positionNear.xyz,ray,start,spot.rangeRadiusIndex.x/cosine);
    if(hit.t>=DRY_MISS){discard;}let clip=rasterSpotClip(spot.positionNear.xyz+ray*hit.t,spot);return clamp(clip.z/clip.w,0.0,1.0);
  }
  let basis=rasterSunBasis();let centre=rasterMapCenter(layer);
  let origin=input.world+basis[2]*(rasterLighting.depthCell.x*.5-dot(input.world-centre,basis[2]));
  let hit=importedCutHit(input.cut,origin,-basis[2],0.0,rasterLighting.depthCell.x);
  if(hit.t>=DRY_MISS){discard;}return clamp(hit.t/rasterLighting.depthCell.x,0.0,1.0);
}
@fragment fn rasterNativeCutFragment(input:RasterNativeCutVertex)->@builtin(frag_depth) f32{return rasterNativeCutDepth(input);}
struct RasterCachedWallVertex { @builtin(position) position:vec4f,@location(0) world:vec3f,@location(1) @interpolate(flat) material:u32,@location(2) @interpolate(flat) owner:u32 }
@vertex fn rasterCachedWallVertex(@location(0) world:vec3f,@location(1) material:u32,@location(2) normal:vec3f,@location(3) owner:u32)->RasterCachedWallVertex{
  let layer=rasterLighting.control.y;
  if(rasterShadowRedraw.minimum.w==0u){return RasterCachedWallVertex(vec4f(2,2,2,1),world,material,owner);}
  if(layer>=2u){return RasterCachedWallVertex(rasterSpotClip(world,rasterLighting.spots[layer-2u]),world,material,owner);}
  return RasterCachedWallVertex(vec4f(rasterShadowPosition(world,layer),1),world,material,owner);
}
@fragment fn rasterCachedWallFragment(input:RasterCachedWallVertex)->@builtin(frag_depth) f32{
  if(input.material==0xffffffffu){return rasterNativeCutDepth(RasterNativeCutVertex(input.position,input.owner,input.world));}
  let layer=rasterLighting.control.y;
  if(layer>=2u){let spot=rasterLighting.spots[layer-2u];if(spot.rangeRadiusIndex.w>0.0&&distance(input.world,spot.positionNear.xyz)<=spot.rangeRadiusIndex.y){discard;}}
  return input.position.z;
}
`;

/** Words of one native caster indexed indirect record: index count, instance count, first index, base vertex, first instance. */
export const NATIVE_SHADOW_ARGUMENT_WORDS = 5;

/**
 * Native caster cull, appended after importedSurfaceShadowWGSL. A partial
 * redraw used to run every vertex of every native instance only to reject it
 * in the vertex stage; the sphere test now runs once an instance, per layer,
 * and the draws take only what it keeps.
 *
 * Records: a header (instances, asset groups, layers), then per instance its
 * primitive, radius bits, asset group and the group's first instance. Each
 * layer owns a copy of the instance range and one indexed indirect record per
 * group, whose instance count the reset zeroes and the cull counts. Draw order
 * within a group follows the atomics; a depth-only "less" map is the same
 * whatever the order.
 */
export const importedSurfaceShadowCullWGSL = /* wgsl */ `
@group(3) @binding(40) var<storage,read> rasterNativeCullRecords:array<vec4u>;
@group(3) @binding(41) var<storage,read_write> rasterNativeCulled:array<vec2u>;
@group(3) @binding(42) var<storage,read_write> rasterNativeCullArgs:array<atomic<u32>>;
@compute @workgroup_size(64) fn rasterNativeCullReset(@builtin(global_invocation_id) id:vec3u){
  let header=rasterNativeCullRecords[0u];
  if(id.x<header.y*header.z){atomicStore(&rasterNativeCullArgs[id.x*${NATIVE_SHADOW_ARGUMENT_WORDS}u+1u],0u);}
}
@compute @workgroup_size(64) fn rasterNativeCullMain(@builtin(global_invocation_id) id:vec3u){
  let header=rasterNativeCullRecords[0u];let layer=rasterLighting.control.y;
  if(id.x>=header.x||layer>=header.z){return;}
  let instance=rasterNativeCullRecords[1u+id.x];
  if(!rasterNativeCasterVisible(svoPrimitiveCenter_m(dryPrimitive(instance.x)),bitcast<f32>(instance.y),layer)){return;}
  let slot=atomicAdd(&rasterNativeCullArgs[(layer*header.y+instance.z)*${NATIVE_SHADOW_ARGUMENT_WORDS}u+1u],1u);
  rasterNativeCulled[layer*header.x+instance.w+slot]=instance.xy;
}`;

/** The cull's records for `importedSurfaceShadowCullWGSL`, from `importedSurfaceShadowInstances`. */
export function importedSurfaceShadowCullRecords(groups: readonly ImportedSurfaceShadowGroup[], records: Uint32Array, layers: number): Uint32Array<ArrayBuffer> {
  const instances = records.length / 2, out = new Uint32Array((1 + instances) * 4);
  out.set([instances, groups.length, layers, 0]);
  groups.forEach((group, index) => {
    for (let i = group.firstInstance; i < group.firstInstance + group.instanceCount; i++)
      out.set([records[i * 2]!, records[i * 2 + 1]!, index, group.firstInstance], (1 + i) * 4);
  });
  return out;
}
