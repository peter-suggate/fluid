import type { MeshSurfaceCluster } from "../../../core/imported-assets/mesh-volume-surface";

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
// How a caster meets this layer's redraw: 0 it casts nothing there, 1 in
// part, 2 wholly, so every part of it would be kept. \`half\` is the half size
// of its world box, \`radius\` the radius of a sphere that holds the box.
fn rasterNativeCasterCoverage(centre:vec3f,half:vec3f,radius:f32,layer:u32)->u32{
  let mode=rasterShadowRedraw.minimum.w;
  if(mode==0u){return 0u;}
  if(layer>=2u){
    let spot=rasterLighting.spots[layer-2u];
    let depth=dot(centre-spot.positionNear.xyz,spot.directionTan.xyz);
    if(depth+radius<spot.positionNear.w||depth-radius>spot.rangeRadiusIndex.x){return 0u;}
  }else{
    let z=rasterShadowPosition(centre,layer).z;let reach=radius/rasterLighting.depthCell.x;
    if(z+reach<0.0||z-reach>1.0){return 0u;}
  }
  let bounds=rasterShadowRectangle(centre,half,layer);
  if(any(abs(bounds.xy)>vec2f(1.0)+bounds.zw)){return 0u;}
  if(rasterShadowRedrawWhole()){return 2u;}
  let redraw=rasterShadowClearedRectangle(layer);
  let gap=abs(bounds.xy-redraw.xy);
  if(any(gap>bounds.zw+redraw.zw)){return 0u;}
  return select(1u,2u,all(gap+bounds.zw<=redraw.zw));
}
fn rasterNativeCasterVisible(centre:vec3f,radius:f32,layer:u32)->bool{return rasterNativeCasterCoverage(centre,vec3f(radius),radius,layer)!=0u;}
// Whether some point of a world box may be cut away or lie in a light's
// emitter envelope: only there does the caster fragment discard. A box that
// meets neither draws with no fragment stage, so a texel it cannot change
// fails the depth test before shading. Baked cuts are tested by their page
// boxes. A cut record's distance is negative only inside its shape and never
// exceeds the true distance to it, so a box whose centre is at least its
// half-diagonal from the shape holds no point the record removes.
fn rasterNativeBoxTested(centre:vec3f,half:vec3f,layer:u32)->bool{
  let reach=half+vec3f(1e-4);
  if(layer>=2u){
    let spot=rasterLighting.spots[layer-2u];
    if(spot.rangeRadiusIndex.w>0.0&&length(max(abs(spot.positionNear.xyz-centre)-reach,vec3f(0)))<=spot.rangeRadiusIndex.y){return true;}
  }
  let baked=svoSculptBaked();
  for(var i=0u;i<svoSculptCutCount();i++){
    let bounds=importedCutBounds(i);
    if(any(centre+reach<bounds[0])||any(centre-reach>bounds[1])){continue;}
    if(baked||svoSculptCutRecordDistance(i,centre)<length(reach)){return true;}
  }
  return false;
}
struct RasterNativeShadowVertex { @builtin(position) position:vec4f, @location(0) world:vec3f }
fn rasterNativeShadowAt(primitive:u32,local:vec3f)->RasterNativeShadowVertex{
  let record=dryPrimitive(primitive);let layer=rasterLighting.control.y;
  let world=svoPrimitiveCenter_m(record)+svoQuaternionRotate(record.orientation,local);
  if(layer>=2u){return RasterNativeShadowVertex(rasterSpotClip(world,rasterLighting.spots[layer-2u]),world);}
  return RasterNativeShadowVertex(vec4f(rasterShadowPosition(world,layer),1),world);
}
// Only instances the cull kept whole for this layer reach here.
@vertex fn rasterNativeShadowVertex(@location(0) local:vec3f,@location(1) primitive:u32)->RasterNativeShadowVertex{return rasterNativeShadowAt(primitive,local);}
@group(3) @binding(43) var<storage,read> rasterNativeClusterPositions:array<f32>;
@group(3) @binding(44) var<storage,read> rasterNativeClusterIndices:array<u32>;
// One instance of this draw is one kept cluster of one primitive: x the
// primitive, y the cluster's first triangle above eight bits of its triangle
// count less one. Vertices past the count collapse outside the map.
@vertex fn rasterNativeClusterVertex(@builtin(vertex_index) vertex:u32,@location(0) cluster:vec2u)->RasterNativeShadowVertex{
  if(vertex/3u>(cluster.y&255u)){return RasterNativeShadowVertex(vec4f(2,2,2,1),vec3f(0));}
  let index=rasterNativeClusterIndices[(cluster.y>>8u)*3u+vertex]*3u;
  return rasterNativeShadowAt(cluster.x,vec3f(rasterNativeClusterPositions[index],rasterNativeClusterPositions[index+1u],rasterNativeClusterPositions[index+2u]));
}
// The rasterized depth is the caster's, so the fragment only discards.
@fragment fn rasterNativeShadowFragment(input:RasterNativeShadowVertex){
  if(importedSurfaceRemoved(input.world,0xffffffffu)){discard;}
  let layer=rasterLighting.control.y;
  if(layer>=2u){let spot=rasterLighting.spots[layer-2u];if(spot.rangeRadiusIndex.w>0.0&&distance(input.world,spot.positionNear.xyz)<=spot.rangeRadiusIndex.y){discard;}}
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
/** Words of one native cluster indirect record: vertex count, instance count, first vertex, first instance. */
export const NATIVE_CLUSTER_ARGUMENT_WORDS = 4;

/**
 * Native caster cull, appended after importedSurfaceShadowWGSL. A partial
 * redraw used to run every vertex of every native instance only to reject it
 * in the vertex stage; the tests now run before the draws, which take only
 * what they keep.
 *
 * An instance that casts wholly into a layer's redraw (every one, in a whole
 * redraw) is kept whole and drawn from its indexed mesh. One that casts only
 * in part, such as a ground or a ridge under a small dig, is drawn a cluster
 * at a time: each of its level-zero clusters whose box casts into the redraw
 * is kept, and the rest of the instance is not drawn at all. A kept cluster
 * whose box meets no cut and no emitter envelope (rasterNativeBoxTested) takes
 * the plain route, drawn with no fragment stage; the rest take the tested
 * route through the discarding fragment.
 *
 * Records, as vec4u: a header (instances, asset groups, layers, cluster
 * pairs); per instance its primitive, radius bits, asset group and the group's
 * first instance; per group its first pair, cluster count, first cluster and
 * first instance; per cluster its source-space centre bits and draw word, then
 * its half size bits. A pair is one instance and one cluster of its asset,
 * numbered instance-major within each group.
 *
 * Each layer owns a copy of the instance range in the culled records, and per
 * route a copy of the pair range (all instance ranges first, then the plain
 * route's pair ranges, then the tested route's). In the arguments each layer
 * has per group an indexed record, then per route a cluster record (all
 * indexed records first, then the plain route's, then the tested route's).
 * The reset zeroes their instance counts and the culls count them. Draw order
 * within a group follows the atomics; a depth-only "less" map is the same
 * whatever the order.
 */
export const importedSurfaceShadowCullWGSL = /* wgsl */ `
@group(3) @binding(40) var<storage,read> rasterNativeCullRecords:array<vec4u>;
@group(3) @binding(41) var<storage,read_write> rasterNativeCulled:array<vec2u>;
@group(3) @binding(42) var<storage,read_write> rasterNativeCullArgs:array<atomic<u32>>;
@compute @workgroup_size(64) fn rasterNativeCullReset(@builtin(global_invocation_id) id:vec3u){
  let header=rasterNativeCullRecords[0u];
  if(id.x<header.y*header.z){
    atomicStore(&rasterNativeCullArgs[id.x*${NATIVE_SHADOW_ARGUMENT_WORDS}u+1u],0u);
    for(var route=0u;route<2u;route++){atomicStore(&rasterNativeCullArgs[header.y*header.z*${NATIVE_SHADOW_ARGUMENT_WORDS}u+(route*header.y*header.z+id.x)*${NATIVE_CLUSTER_ARGUMENT_WORDS}u+1u],0u);}
  }
}
@compute @workgroup_size(64) fn rasterNativeCullMain(@builtin(global_invocation_id) id:vec3u){
  let header=rasterNativeCullRecords[0u];let layer=rasterLighting.control.y;
  if(id.x>=header.x||layer>=header.z){return;}
  let instance=rasterNativeCullRecords[1u+id.x];let radius=bitcast<f32>(instance.y);
  if(rasterNativeCasterCoverage(svoPrimitiveCenter_m(dryPrimitive(instance.x)),vec3f(radius),radius,layer)!=2u){return;}
  let slot=atomicAdd(&rasterNativeCullArgs[(layer*header.y+instance.z)*${NATIVE_SHADOW_ARGUMENT_WORDS}u+1u],1u);
  rasterNativeCulled[layer*header.x+instance.w+slot]=instance.xy;
}
@compute @workgroup_size(64) fn rasterNativeClusterCullMain(@builtin(global_invocation_id) id:vec3u){
  let header=rasterNativeCullRecords[0u];let layer=rasterLighting.control.y;
  let pair=id.y*65535u*64u+id.x;
  if(pair>=header.w||layer>=header.z){return;}
  // The last group whose first pair is at or before this one owns it; a group with no pairs never does.
  let groups=1u+header.x;var low=0u;var high=header.y;
  loop{if(high-low<=1u){break;}let middle=(low+high)/2u;if(rasterNativeCullRecords[groups+middle].x<=pair){low=middle;}else{high=middle;}}
  let group=rasterNativeCullRecords[groups+low];let local=pair-group.x;
  let instance=rasterNativeCullRecords[1u+group.w+local/group.y];let radius=bitcast<f32>(instance.y);
  let record=dryPrimitive(instance.x);let origin=svoPrimitiveCenter_m(record);
  if(rasterNativeCasterCoverage(origin,vec3f(radius),radius,layer)!=1u){return;}
  let at=groups+header.y+(group.z+local%group.y)*2u;let cluster=rasterNativeCullRecords[at];let size=bitcast<vec3f>(rasterNativeCullRecords[at+1u].xyz);
  let q=record.orientation;
  let half=abs(svoQuaternionRotate(q,vec3f(size.x,0,0)))+abs(svoQuaternionRotate(q,vec3f(0,size.y,0)))+abs(svoQuaternionRotate(q,vec3f(0,0,size.z)));
  let centre=origin+svoQuaternionRotate(q,bitcast<vec3f>(cluster.xyz));
  if(rasterNativeCasterCoverage(centre,half,length(size),layer)==0u){return;}
  let route=select(0u,1u,rasterNativeBoxTested(centre,half,layer));
  let slot=atomicAdd(&rasterNativeCullArgs[header.y*header.z*${NATIVE_SHADOW_ARGUMENT_WORDS}u+((route*header.z+layer)*header.y+instance.z)*${NATIVE_CLUSTER_ARGUMENT_WORDS}u+1u],1u);
  rasterNativeCulled[header.x*header.z+(route*header.z+layer)*header.w+group.x+slot]=vec2u(instance.x,cluster.w);
}`;

/** An asset group's level-zero range in its index buffer and that range's clusters. */
export interface ImportedSurfaceShadowClusters { readonly firstIndex: number; readonly indexCount: number; readonly clusters: readonly MeshSurfaceCluster[] }

/**
 * The cull's records for `importedSurfaceShadowCullWGSL`, from
 * `importedSurfaceShadowInstances` and, per group, the clusters of its level
 * zero. The clusters must cover the level exactly, at most 256 triangles each:
 * a part they missed would never be drawn.
 */
export function importedSurfaceShadowCullRecords(groups: readonly (ImportedSurfaceShadowGroup & ImportedSurfaceShadowClusters)[], records: Uint32Array, layers: number): Uint32Array<ArrayBuffer> {
  const instances = records.length / 2, clusterCount = groups.reduce((sum, group) => sum + group.clusters.length, 0);
  const out = new Uint32Array((1 + instances + groups.length + clusterCount * 2) * 4), floats = new Float32Array(out.buffer);
  let pairs = 0, cluster = 0;
  groups.forEach((group, index) => {
    if (group.firstIndex % 3 || group.indexCount % 3) throw new RangeError(`Native shadow group ${group.asset} is not whole triangles`);
    let next = group.firstIndex / 3;
    for (const part of group.clusters) {
      if (!Number.isInteger(part.count) || part.count < 1 || part.count > 256 || part.first !== next - group.firstIndex / 3) throw new RangeError(`Native shadow clusters of ${group.asset} do not tile its level zero`);
      if (next >= 1 << 24) throw new RangeError(`Native shadow mesh ${group.asset} exceeds the cluster draw word`);
      const at = (1 + instances + groups.length + cluster * 2) * 4;
      floats.set(part.centre, at); out[at + 3] = (next << 8 | part.count - 1) >>> 0; floats.set(part.half, at + 4);
      next += part.count; cluster++;
    }
    if ((next - group.firstIndex / 3) * 3 !== group.indexCount) throw new RangeError(`Native shadow clusters of ${group.asset} do not tile its level zero`);
    out.set([pairs, group.clusters.length, cluster - group.clusters.length, group.firstInstance], (1 + instances + index) * 4);
    for (let i = group.firstInstance; i < group.firstInstance + group.instanceCount; i++)
      out.set([records[i * 2]!, records[i * 2 + 1]!, index, group.firstInstance], (1 + i) * 4);
    pairs += group.instanceCount * group.clusters.length;
  });
  out.set([instances, groups.length, layers, pairs]);
  return out;
}
