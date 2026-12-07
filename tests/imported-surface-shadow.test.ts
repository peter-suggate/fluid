import assert from "node:assert/strict";
import test from "node:test";
import { importedSurfaceShadowCullRecords, importedSurfaceShadowCullWGSL, importedSurfaceShadowInstances, NATIVE_CLUSTER_ARGUMENT_WORDS, NATIVE_SHADOW_ARGUMENT_WORDS } from "../lib/svo/features/lighting-visibility/imported-surface-shadow";
import { SvoRasterAo } from "../lib/svo/features/lighting-visibility/svo-raster-ao";

test("native shadows group the complete instance population independently of camera LOD", () => {
  const plan = importedSurfaceShadowInstances([
    {asset:"tree",index:8}, {asset:"rock",index:2}, {asset:"tree",index:0xffffffff},
    {asset:"fern",index:0}, {asset:"rock",index:51},
  ], asset => ({tree:12,rock:3,fern:.5})[asset]!);
  assert.deepEqual(plan.groups, [
    {asset:"tree",firstInstance:0,instanceCount:2},
    {asset:"rock",firstInstance:2,instanceCount:2},
    {asset:"fern",firstInstance:4,instanceCount:1},
  ]);
  assert.deepEqual([...plan.records].filter((_,i)=>i%2===0), [8,0xffffffff,2,51,0]);
  assert.deepEqual([...new Float32Array(plan.records.buffer)].filter((_,i)=>i%2===1), [12,12,3,3,.5]);
  assert.equal(plan.records.byteLength, 5*8);
  assert.deepEqual(importedSurfaceShadowInstances([], ()=>{throw Error("empty has no assets");}).groups, []);
});

test("native shadow records reject malformed identities and unbounded casters", () => {
  for (const index of [-1,.1,NaN,Infinity,0x100000000])
    assert.throws(()=>importedSurfaceShadowInstances([{asset:"a",index}],()=>1), /identity/);
  for (const radius of [0,-1,NaN,Infinity])
    assert.throws(()=>importedSurfaceShadowInstances([{asset:"a",index:0}],()=>radius), /radius/);
});

test("native sun and spot casters share the settled cache and invalidate on membership changes", () => {
  let nativeDraws=0, shadowPasses=0, writes=0, cacheClears=0;
  const pass={setViewport(){},setScissorRect(){},setPipeline(){},setBindGroup(){},dispatchWorkgroups(){},drawIndirect(){},end(){}};
  const encoder={beginComputePass:()=>pass,beginRenderPass:()=>{shadowPasses++;return pass;},clearBuffer:()=>cacheClears++};
  const state={};
  const ao=Object.assign(Object.create(SvoRasterAo.prototype), {
    device:{queue:{writeBuffer:()=>writes++}}, generation:7, shadowLayerCount:4, localViews:[],spotCount:2,shadowResolution:2048,
    meshState:state, cacheGroup:{}, cache:{}, params:{}, ao:{width:8,height:8},
    shadowGroups:[{},{},{},{}], shadowViews:[{},{},{},{}],
  });
  const pipelines:{shadow:object;nativeShadow?:object;terrain:object;casters:object;ao:object}={shadow:{},nativeShadow:{},terrain:{},casters:{},ao:{}};
  const render=(key:string)=>ao.encode(encoder,pipelines,{},{},{},state,64,false,true,undefined,undefined,key,()=>nativeDraws++);
  render("initial"); assert.equal(nativeDraws,4,"both sun maps and both spots receive all native groups");
  render("initial"); assert.equal(nativeDraws,4); assert.equal(cacheClears,1);
  ao.invalidateNativeGeometry(); assert.equal(writes,4,"each light layer receives the new generation");
  render("initial"); assert.equal(nativeDraws,8,"same settled mesh key cannot hide changed native geometry");
  render("edited"); assert.equal(nativeDraws,12,"new mesh generation redraws native and edited voxel casters together");
  assert.equal(shadowPasses,12);
  delete pipelines.nativeShadow;
  render("reference"); assert.equal(nativeDraws,12,"reference proxy shadow path never double draws native geometry");
});

test("GPU native caster bounds retain sun/spot edge intersections and reject only disjoint geometry", {skip:!process.env.WEBGPU_NODE_MODULE}, async () => {
  const {withUniformDevice}=await import("./helpers/uniform-geometric");
  const {readMixedBuffer}=await import("./helpers/uniform-mixed-native-fields");
  const {importedSurfaceShadowWGSL}=await import("../lib/svo/features/lighting-visibility/imported-surface-shadow");
  // Simple analytic projections isolate the production caster decision from
  // camera state. Full production projections also compile in the scene smoke.
  // Last column: 0 casts nowhere in the redraw, 1 casts in part, 2 wholly.
  // A partial redraw clears its rectangle widened by .05 here: a caster over
  // that margin alone still casts (x = 2.4), as the clear erased it there.
  const cases=[
    [0,0,5,1, 0,1,2], [10.5,0,5,1, 0,1,2], [12,0,5,1, 0,1,0],
    [0,0,12,1, 0,1,0], [0,0,5,1, 0,0,0],
    [0,0,5,1, 0,2,2], [1.5,0,5,1, 0,2,1], [2.4,0,5,1, 0,2,1], [2.6,0,5,1, 0,2,0], [5,0,5,1, 0,2,0],
    [0,0,5,1, 2,1,2], [0,0,-3,1, 2,1,0], [0,0,22,1, 2,1,0],
    [0,0,.3,1, 2,1,2], [5.5,0,5,1, 2,1,2], [12,0,5,1, 2,1,0],
  ];
  await withUniformDevice("Native shadow caster bounds",async device=>{
    const input=device.createBuffer({size:cases.length*32,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
    const output=device.createBuffer({size:cases.length*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
    const packed=new Float32Array(cases.length*8);
    cases.forEach((c,i)=>packed.set(c.slice(0,6),i*8));device.queue.writeBuffer(input,0,packed);
    const module=device.createShaderModule({code:`
struct Spot {positionNear:vec4f,directionTan:vec4f,rangeRadiusIndex:vec4f}
struct Lighting {control:vec4u,depthCell:vec4f,spots:array<Spot,2>}
struct Redraw {minimum:vec4u}
struct Primitive {orientation:vec4f}
var<private> rasterLighting:Lighting;var<private> rasterShadowRedraw:Redraw;
fn dryPrimitive(i:u32)->Primitive{return Primitive(vec4f(0,0,0,1));}
fn svoPrimitiveCenter_m(p:Primitive)->vec3f{return vec3f(0);}
fn svoQuaternionRotate(q:vec4f,p:vec3f)->vec3f{return p;}
fn rasterShadowPosition(p:vec3f,l:u32)->vec3f{return p/10.;}
fn rasterSpotClip(p:vec3f,s:Spot)->vec4f{return vec4f(p,1);}
fn rasterShadowRedrawWhole()->bool{return rasterShadowRedraw.minimum.w==1u;}
fn rasterShadowRedrawCentre()->vec3f{return vec3f(0,0,5);}
fn rasterShadowRedrawHalf()->vec3f{return vec3f(1);}
fn rasterShadowRectangle(c:vec3f,h:vec3f,l:u32)->vec4f{
 if(l<2u){return vec4f(c.xy/10.,h.xy/10.);}
 let r=length(h);if(c.z-r<=.1){return vec4f(0,0,1,1);}
 let lo=min((c.xy-r)/(c.z-r),(c.xy-r)/(c.z+r));
 let hi=max((c.xy+r)/(c.z-r),(c.xy+r)/(c.z+r));return vec4f((lo+hi)*.5,(hi-lo)*.5);
}
fn rasterShadowClearedRectangle(l:u32)->vec4f{let r=rasterShadowRectangle(rasterShadowRedrawCentre(),rasterShadowRedrawHalf(),l);return vec4f(r.xy,r.zw+vec2f(.05));}
fn svoSculptBaked()->bool{return false;}
fn svoSculptCutCount()->u32{return 0u;}
fn importedCutBounds(i:u32)->mat2x3f{return mat2x3f(vec3f(0),vec3f(0));}
fn svoSculptCutRecordDistance(i:u32,p:vec3f)->f32{return 1.;}
${importedSurfaceShadowWGSL.split("struct RasterNativeShadowVertex")[0]}
struct Case {centreRadius:vec4f,layerMode:vec4f}
@group(0) @binding(0) var<storage,read> cases:array<Case>;
@group(0) @binding(1) var<storage,read_write> result:array<u32>;
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id:vec3u){
 let c=cases[id.x];rasterLighting.depthCell=vec4f(10,0,0,0);
 rasterLighting.spots[0]=Spot(vec4f(0,0,0,.1),vec4f(0,0,1,1),vec4f(20,0,0,0));
 rasterShadowRedraw.minimum.w=u32(c.layerMode.y);
 let coverage=rasterNativeCasterCoverage(c.centreRadius.xyz,vec3f(c.centreRadius.w),c.centreRadius.w,u32(c.layerMode.x));
 result[id.x]=select(coverage,99u,rasterNativeCasterVisible(c.centreRadius.xyz,c.centreRadius.w,u32(c.layerMode.x))!=(coverage!=0u));
}`});
    const pipeline=await device.createComputePipelineAsync({layout:"auto",compute:{module,entryPoint:"main"}});
    const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:input}},{binding:1,resource:{buffer:output}}]});
    const encoder=device.createCommandEncoder(),pass=encoder.beginComputePass();
    pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(cases.length);pass.end();device.queue.submit([encoder.finish()]);
    try {assert.deepEqual([...new Uint32Array((await readMixedBuffer(device,output)).buffer)],cases.map(c=>c[6]));}
    finally {input.destroy();output.destroy();}
  });
});

const bits = (value:number) => new Uint32Array(new Float32Array([value]).buffer)[0]!;
const cluster = (first:number,count:number,centre:[number,number,number],half:[number,number,number]) => ({first,count,centre,half});

test("native caster cull records carry each instance's group, and each group's clusters with their draw words", () => {
  const plan = importedSurfaceShadowInstances([{asset:"tree",index:8},{asset:"rock",index:2},{asset:"tree",index:9}], asset => ({tree:12,rock:3})[asset]!);
  const clusters = {tree:[cluster(0,128,[1,2,3],[.5,.25,4]),cluster(128,5,[-1,0,0],[1,1,1])],rock:[cluster(0,7,[0,1,0],[2,2,2])]} as Record<string,ReturnType<typeof cluster>[]>;
  const groups = plan.groups.map((group,g)=>({...group,firstIndex:[300,6000][g]!,indexCount:[133*3,7*3][g]!,clusters:clusters[group.asset]!}));
  const records = importedSurfaceShadowCullRecords(groups, plan.records, 3);
  assert.deepEqual([...records.subarray(0,4)], [3,2,3,2*2+1], "header: instances, groups, layers, instance-cluster pairs");
  assert.deepEqual([...records.subarray(4,16)], [8,bits(12),0,0, 9,bits(12),0,0, 2,bits(3),1,2], "instances: primitive, radius, group, its first instance");
  assert.deepEqual([...records.subarray(16,24)], [0,2,0,0, 4,1,2,2], "groups: first pair, cluster count, first cluster, first instance");
  // A draw word holds the cluster's absolute first triangle above its count less one.
  assert.deepEqual([...records.subarray(24)], [
    bits(1),bits(2),bits(3),(100<<8|127)>>>0, bits(.5),bits(.25),bits(4),0,
    bits(-1),bits(0),bits(0),(228<<8|4)>>>0, bits(1),bits(1),bits(1),0,
    bits(0),bits(1),bits(0),(2000<<8|6)>>>0, bits(2),bits(2),bits(2),0,
  ]);
});

test("native caster cull records refuse clusters that do not tile level zero or overflow the draw word", () => {
  const plan = importedSurfaceShadowInstances([{asset:"a",index:0}], () => 1);
  const records = (part:Partial<{firstIndex:number;indexCount:number}>,parts:ReturnType<typeof cluster>[]) =>
    importedSurfaceShadowCullRecords([{...plan.groups[0]!,firstIndex:0,indexCount:30,...part,clusters:parts}],plan.records,2);
  assert.doesNotThrow(()=>records({},[cluster(0,4,[0,0,0],[1,1,1]),cluster(4,6,[0,0,0],[1,1,1])]));
  for (const parts of [
    [cluster(0,4,[0,0,0],[1,1,1])],
    [cluster(0,4,[0,0,0],[1,1,1]),cluster(5,5,[0,0,0],[1,1,1])],
    [cluster(0,4,[0,0,0],[1,1,1]),cluster(4,7,[0,0,0],[1,1,1])],
    [cluster(0,10,[0,0,0],[1,1,1]),cluster(10,0,[0,0,0],[1,1,1])],
  ]) assert.throws(()=>records({},parts),/tile/);
  assert.throws(()=>records({indexCount:300*3},[cluster(0,257,[0,0,0],[1,1,1]),cluster(257,43,[0,0,0],[1,1,1])]),/tile/,"at most 256 triangles a cluster");
  assert.throws(()=>records({firstIndex:1},[cluster(0,10,[0,0,0],[1,1,1])]),/whole triangles/);
  assert.throws(()=>records({firstIndex:3*(1<<24)},[cluster(0,10,[0,0,0],[1,1,1])]),/draw word/);
});

test("GPU native cluster routing tests only boxes that may meet a cut or an emitter envelope", {skip:!process.env.WEBGPU_NODE_MODULE}, async () => {
  const {withUniformDevice}=await import("./helpers/uniform-geometric");
  const {readMixedBuffer}=await import("./helpers/uniform-mixed-native-fields");
  const {importedSurfaceShadowWGSL}=await import("../lib/svo/features/lighting-visibility/imported-surface-shadow");
  const {svoSculptCutsWGSL}=await import("../lib/svo/features/scene-publication/svo-sculpt-cuts");
  const {SCULPT_BAKED_TAG}=await import("../lib/svo/features/scene-publication/svo-sculpt-substrate");
  // Cut records: lo, kind, hi, padding. Kind 1 box, 2 ellipsoid, 3+axis cylinder.
  const cuts=(baked:boolean,records:[number[],number,number[]][])=>{
    const words=new Uint32Array(4+records.length*8),floats=new Float32Array(words.buffer);
    words[0]=records.length;if(baked)words[1]=SCULPT_BAKED_TAG;
    records.forEach(([lo,kind,hi],i)=>{floats.set(lo,4+i*8);words[7+i*8]=kind;floats.set(hi,8+i*8);});
    return words;
  };
  const live=cuts(false,[[[-1,-1,-1],2,[1,1,1]],[[3,0,0],1,[4,1,1]],[[-6,-1,-6],4,[-4,1,-4]]]);
  const pages=cuts(true,[[[0,0,0],1,[.4,.4,.4]]]);
  // centre, half, layer, expected route. Layer 2 has an emitter envelope of
  // radius 2 at (20,0,0); layer 3's light has none.
  const cases:[number[],number[],number,number][]=[
    [[10,10,10],[.5,.5,.5],0,0],
    [[.9,.9,.9],[.05,.05,.05],0,0], // inside the sphere's bounds, outside the sphere
    [[0,0,0],[.2,.2,.2],0,1], [[1,0,0],[.1,.1,.1],0,1], [[4.05,.5,.5],[.1,.1,.1],0,1],
    [[-4.1,0,-4.1],[.05,.05,.05],0,0], // inside the cylinder's bounds, outside the cylinder
    [[-5,0,-5],[.1,2,.1],0,1],
    [[21.5,0,0],[.1,.1,.1],2,1], [[21.5,0,0],[.1,.1,.1],0,0], [[21.5,0,0],[.1,.1,.1],3,0], [[22.5,0,0],[.1,.1,.1],2,0],
  ];
  const baked:[number[],number[],number,number][]=[[[.5,.2,.2],[.15,.15,.15],0,1],[[.9,.2,.2],[.15,.15,.15],0,0],[[.9,.9,.9],[.05,.05,.05],0,0]];
  await withUniformDevice("Native cluster routing",async device=>{
    const module=device.createShaderModule({code:`
struct Spot {positionNear:vec4f,directionTan:vec4f,rangeRadiusIndex:vec4f}
struct Lighting {control:vec4u,depthCell:vec4f,spots:array<Spot,2>}
struct Redraw {minimum:vec4u}
var<private> rasterLighting:Lighting;var<private> rasterShadowRedraw:Redraw;
@group(0) @binding(0) var<storage,read> cutWords:array<u32>;
@group(0) @binding(1) var<storage,read> boxes:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> result:array<u32>;
fn drySculptCutWord(i:u32)->u32{return cutWords[i];}
${svoSculptCutsWGSL("drySculptCutWord")}
fn importedCutBounds(cut:u32)->mat2x3f{
  let at=4u+cut*8u;
  return mat2x3f(bitcast<vec3f>(vec3u(cutWords[at],cutWords[at+1u],cutWords[at+2u])),bitcast<vec3f>(vec3u(cutWords[at+4u],cutWords[at+5u],cutWords[at+6u])));
}
fn rasterShadowPosition(p:vec3f,l:u32)->vec3f{return p;}
fn rasterShadowRedrawWhole()->bool{return true;}
fn rasterShadowRectangle(c:vec3f,h:vec3f,l:u32)->vec4f{return vec4f(0);}
fn rasterShadowClearedRectangle(l:u32)->vec4f{return vec4f(0);}
${importedSurfaceShadowWGSL.split("struct RasterNativeShadowVertex")[0]}
// Whether the caster fragment would discard some lattice point of the box:
// a live cut removes it, or it lies in the layer's emitter envelope.
fn discards(centre:vec3f,half:vec3f,layer:u32)->bool{
  for(var z=0u;z<=8u;z++){for(var y=0u;y<=8u;y++){for(var x=0u;x<=8u;x++){
    let p=centre+half*(vec3f(f32(x),f32(y),f32(z))/4.0-1.0);
    if(layer>=2u){let spot=rasterLighting.spots[layer-2u];if(spot.rangeRadiusIndex.w>0.0&&distance(p,spot.positionNear.xyz)<=spot.rangeRadiusIndex.y){return true;}}
    if(!svoSculptBaked()){for(var i=0u;i<svoSculptCutCount();i++){
      let bounds=importedCutBounds(i);if(all(p>=bounds[0])&&all(p<=bounds[1])&&svoSculptCutRecordDistance(i,p)<-1e-6){return true;}
    }}
  }}}
  return false;
}
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id:vec3u){
  rasterLighting.spots[0]=Spot(vec4f(20,0,0,.1),vec4f(1,0,0,1),vec4f(50,2,0,1));
  rasterLighting.spots[1]=Spot(vec4f(20,0,0,.1),vec4f(1,0,0,1),vec4f(50,2,0,0));
  let centre=boxes[id.x*2u].xyz;let layer=u32(boxes[id.x*2u].w);let half=boxes[id.x*2u+1u].xyz;
  result[id.x]=select(0u,1u,rasterNativeBoxTested(centre,half,layer))|select(0u,2u,discards(centre,half,layer));
}`});
    assert.deepEqual((await module.getCompilationInfo()).messages.filter(m=>m.type==="error"),[]);
    const pipeline=await device.createComputePipelineAsync({layout:"auto",compute:{module,entryPoint:"main"}});
    const route=async(words:Uint32Array<ArrayBuffer>,list:typeof cases)=>{
      const cutBuffer=device.createBuffer({size:words.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
      const boxBuffer=device.createBuffer({size:list.length*32,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
      const output=device.createBuffer({size:list.length*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
      try{
        device.queue.writeBuffer(cutBuffer,0,words);
        device.queue.writeBuffer(boxBuffer,0,new Float32Array(list.flatMap(([c,h,layer])=>[...c,layer,...h,0])));
        const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[cutBuffer,boxBuffer,output].map((buffer,binding)=>({binding,resource:{buffer}}))});
        const encoder=device.createCommandEncoder(),pass=encoder.beginComputePass();
        pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(list.length);pass.end();device.queue.submit([encoder.finish()]);
        return [...new Uint32Array((await readMixedBuffer(device,output)).buffer)];
      }finally{cutBuffer.destroy();boxBuffer.destroy();output.destroy();}
    };
    const liveRoutes=await route(live,cases);
    assert.deepEqual(liveRoutes.map(r=>r&1),cases.map(c=>c[3]),"live cut routes");
    liveRoutes.forEach((r,i)=>assert.ok(r&1||!(r&2),`case ${i}: a box whose fragment discards takes the tested route`));
    assert.ok(liveRoutes.some(r=>r&2),"the lattice reaches removed and enveloped points");
    assert.deepEqual((await route(pages,baked)).map(r=>r&1),baked.map(c=>c[3]),"baked cuts route by their page boxes");
  });
});

test("GPU native caster cull keeps, per layer and group, the whole instances and the routed clusters that cast there", {skip:!process.env.WEBGPU_NODE_MODULE}, async () => {
  const {withUniformDevice}=await import("./helpers/uniform-geometric");
  const {readMixedBuffer}=await import("./helpers/uniform-mixed-native-fields");
  await withUniformDevice("Native shadow caster cull",async device=>{
    const raster=new SvoRasterAo(device);const internal=raster as unknown as Record<string,any>;
    // Two sun layers. Stub geometry: layer L redraws the slab |x - 10 L| <= 3.
    // A box wholly inside it casts wholly, one that meets it casts in part. A
    // kept cluster whose centre lies past x = 10 L takes the tested route.
    raster.update([-32,0,-40],[64,8,80],[.25,.25,.25],[0,1,0]);
    const instances=Array.from({length:150},(_,i)=>({asset:["tree","rock","fern"][i%3]!,index:i}));
    const radiusOf={tree:4,rock:2,fern:1} as Record<string,number>;
    const clustersOf={
      tree:[cluster(0,100,[-3,0,0],[1,1,1]),cluster(100,128,[0,0,0],[1,1,1]),cluster(228,5,[3,0,0],[1,1,1])],
      rock:[cluster(0,9,[-1,0,0],[1,.5,.5]),cluster(9,9,[1,0,0],[1,.5,.5])],
      fern:[cluster(0,1,[0,0,0],[1,1,1])],
    } as Record<string,ReturnType<typeof cluster>[]>;
    const plan=importedSurfaceShadowInstances(instances,asset=>radiusOf[asset]!);
    const mesh=[0,1].map(()=>device.createBuffer({size:16,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.VERTEX|GPUBufferUsage.INDEX}));
    const groups=plan.groups.map((group,g)=>{const clusters=clustersOf[group.asset]!;
      return {...group,firstIndex:3000*g,indexCount:3*clusters.reduce((n,c)=>n+c.count,0),clusters,vertices:mesh[0]!,indices:mesh[1]!};});
    raster.setNativeCasters(groups,plan.records);
    const module=device.createShaderModule({code:`
struct Lighting {control:vec4u}
@group(2) @binding(0) var<uniform> rasterLighting:Lighting;
@group(0) @binding(0) var<storage,read> centres:array<vec4f>;
struct Primitive {centre:vec3f,orientation:vec4f}
fn dryPrimitive(i:u32)->Primitive{return Primitive(centres[i].xyz,vec4f(0,0,0,1));}
fn svoPrimitiveCenter_m(p:Primitive)->vec3f{return p.centre;}
fn svoQuaternionRotate(q:vec4f,p:vec3f)->vec3f{return p;}
fn rasterNativeCasterCoverage(c:vec3f,half:vec3f,r:f32,layer:u32)->u32{
  let lo=c.x-half.x-f32(layer)*10.;let hi=c.x+half.x-f32(layer)*10.;
  if(hi< -3.||lo>3.){return 0u;}return select(1u,2u,lo>=-3.&&hi<=3.);
}
fn rasterNativeBoxTested(c:vec3f,half:vec3f,layer:u32)->bool{return c.x>f32(layer)*10.;}
${importedSurfaceShadowCullWGSL}`});
    assert.deepEqual((await module.getCompilationInfo()).messages.filter(m=>m.type==="error"),[]);
    const centresLayout=device.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:"read-only-storage"}}]});
    const lightLayout=device.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:"uniform"}}]});
    const emptyLayout=device.createBindGroupLayout({entries:[]});
    const layout=device.createPipelineLayout({bindGroupLayouts:[centresLayout,emptyLayout,lightLayout,internal.nativeCullLayout]});
    const [reset,cull,clusterCull]=await Promise.all(["rasterNativeCullReset","rasterNativeCullMain","rasterNativeClusterCullMain"].map(entryPoint=>device.createComputePipelineAsync({layout,compute:{module,entryPoint}})));
    const centres=device.createBuffer({size:instances.length*16,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
    const lights=[0,1].map(layer=>{const buffer=device.createBuffer({size:16,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});device.queue.writeBuffer(buffer,0,new Uint32Array([0,layer,0,0]));return buffer;});
    const empty=device.createBindGroup({layout:emptyLayout,entries:[]});
    const coverage=(x:number,half:number,layer:number)=>{const lo=x-half-layer*10,hi=x+half-layer*10;return hi< -3||lo>3?0:lo>=-3&&hi<=3?2:1;};
    const pairs=internal.nativePairs as number;assert.equal(pairs,50*3+50*2+50);
    try {
      const centresGroup=device.createBindGroup({layout:centresLayout,entries:[{binding:0,resource:{buffer:centres}}]});
      const lightGroups=lights.map(buffer=>device.createBindGroup({layout:lightLayout,entries:[{binding:0,resource:{buffer}}]}));
      let kept={whole:0,plain:0,tested:0};
      // Two rounds over moved casters: the second round's counts must not inherit the first's.
      for(const shift of [0,7]){
        const at=instances.map((_,i)=>((i*37+shift*11)%60)/2-5);
        device.queue.writeBuffer(centres,0,new Float32Array(at.flatMap(x=>[x,0,0,0])));
        const encoder=device.createCommandEncoder(),pass=encoder.beginComputePass();
        pass.setBindGroup(0,centresGroup);pass.setBindGroup(1,empty);pass.setBindGroup(2,lightGroups[0]!);pass.setBindGroup(3,internal.nativeCullGroup);
        pass.setPipeline(reset!);pass.dispatchWorkgroups(1);pass.setPipeline(cull!);
        for(const layer of [0,1]){pass.setBindGroup(2,lightGroups[layer]!);pass.dispatchWorkgroups(Math.ceil(instances.length/64));}
        pass.setPipeline(clusterCull!);
        for(const layer of [0,1]){pass.setBindGroup(2,lightGroups[layer]!);pass.dispatchWorkgroups(Math.ceil(pairs/64));}
        pass.end();device.queue.submit([encoder.finish()]);
        const args=new Uint32Array((await readMixedBuffer(device,raster.nativeDrawArguments!)).buffer);
        const culled=new Uint32Array((await readMixedBuffer(device,raster.nativeCulledInstances!)).buffer);
        let firstPair=0;
        groups.forEach((group,g)=>{
          for(const layer of [0,1]){
            const record=args.subarray((layer*groups.length+g)*NATIVE_SHADOW_ARGUMENT_WORDS,(layer*groups.length+g+1)*NATIVE_SHADOW_ARGUMENT_WORDS);
            const whole:number[]=[],routed:[string[],string[]]=[[],[]];
            for(let i=group.firstInstance;i<group.firstInstance+group.instanceCount;i++){
              const primitive=plan.records[i*2]!,x=at[primitive]!,instance=coverage(x,radiusOf[group.asset]!,layer);
              if(instance===2)whole.push(primitive);
              if(instance===1)for(const part of group.clusters){
                if(!coverage(x+part.centre[0],part.half[0],layer))continue;
                routed[x+part.centre[0]>layer*10?1:0].push(`${primitive}:${(group.firstIndex/3+part.first)<<8|part.count-1}`);
              }
            }
            assert.deepEqual([...record],[group.indexCount,whole.length,group.firstIndex,0,0],`layer ${layer} ${group.asset} indexed record`);
            const base=(layer*instances.length+group.firstInstance)*2;
            assert.deepEqual(Array.from({length:whole.length},(_,k)=>culled[base+k*2]!).sort((a,b)=>a-b),whole.sort((a,b)=>a-b),`layer ${layer} ${group.asset} whole instances`);
            routed.forEach((expected,route)=>{
              // The plain route's regions for every layer come first, then the tested route's.
              const at=route*2+layer;
              const clusterRecord=args.subarray(2*groups.length*NATIVE_SHADOW_ARGUMENT_WORDS+(at*groups.length+g)*NATIVE_CLUSTER_ARGUMENT_WORDS,2*groups.length*NATIVE_SHADOW_ARGUMENT_WORDS+(at*groups.length+g+1)*NATIVE_CLUSTER_ARGUMENT_WORDS);
              assert.deepEqual([...clusterRecord],[384,expected.length,0,0],`layer ${layer} ${group.asset} route ${route} cluster record`);
              const start=(2*instances.length+at*pairs+firstPair)*2;
              const got=Array.from({length:expected.length},(_,k)=>`${culled[start+k*2]}:${culled[start+k*2+1]}`);
              assert.deepEqual(got.sort(),expected.sort(),`layer ${layer} ${group.asset} route ${route} clusters`);
            });
            kept.whole+=whole.length;kept.plain+=routed[0].length;kept.tested+=routed[1].length;
          }
          firstPair+=group.instanceCount*group.clusters.length;
        });
      }
      assert.ok(kept.whole>0&&kept.plain>0&&kept.tested>0,`the fixture exercises every route ${JSON.stringify(kept)}`);
    } finally {centres.destroy();for(const buffer of [...lights,...mesh])buffer.destroy();raster.destroy();}
  });
});

test("moving a light invalidates cached native shadows while identical light publications retain them", () => {
  let writes=0;
  const shadow=Object.assign(Object.create(SvoRasterAo.prototype),{
    device:{queue:{writeBuffer:()=>writes++}},generation:0,key:"",shadowLayerCount:2,mapsComplete:false,
    shadow:{depthOrArrayLayers:2,createView:()=>({})},shadowPhysicalLayers:2,shadowResolution:2048,localViews:[],spotCount:0,params:{},coarseAoStrength:0,aoContrast:1,
  });
  const update=(direction:number[])=>shadow.update([-40,0,-48],[80,35,96],[.125,.125,.125],direction);
  update([0,1,0]);assert.equal(shadow.generation,1);assert.equal(writes,2);
  update([0,1,0]);assert.equal(shadow.generation,1);assert.equal(writes,2);
  update([1,1,0]);assert.equal(shadow.generation,2);assert.equal(writes,4);
});
