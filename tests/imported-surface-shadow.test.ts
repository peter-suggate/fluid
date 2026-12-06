import assert from "node:assert/strict";
import test from "node:test";
import { importedSurfaceShadowCullRecords, importedSurfaceShadowCullWGSL, importedSurfaceShadowInstances, NATIVE_SHADOW_ARGUMENT_WORDS } from "../lib/svo/features/lighting-visibility/imported-surface-shadow";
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
  const cases=[
    [0,0,5,1, 0,1,1], [10.5,0,5,1, 0,1,1], [12,0,5,1, 0,1,0],
    [0,0,12,1, 0,1,0], [0,0,5,1, 0,0,0],
    [0,0,5,1, 0,2,1], [5,0,5,1, 0,2,0],
    [0,0,5,1, 2,1,1], [0,0,-3,1, 2,1,0], [0,0,22,1, 2,1,0],
    [0,0,.3,1, 2,1,1], [5.5,0,5,1, 2,1,1], [12,0,5,1, 2,1,0],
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
${importedSurfaceShadowWGSL.split("struct RasterNativeShadowVertex")[0]}
struct Case {centreRadius:vec4f,layerMode:vec4f}
@group(0) @binding(0) var<storage,read> cases:array<Case>;
@group(0) @binding(1) var<storage,read_write> result:array<u32>;
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id:vec3u){
 let c=cases[id.x];rasterLighting.depthCell=vec4f(10,0,0,0);
 rasterLighting.spots[0]=Spot(vec4f(0,0,0,.1),vec4f(0,0,1,1),vec4f(20,0,0,0));
 rasterShadowRedraw.minimum.w=u32(c.layerMode.y);
 result[id.x]=select(0u,1u,rasterNativeCasterVisible(c.centreRadius.xyz,c.centreRadius.w,u32(c.layerMode.x)));
}`});
    const pipeline=await device.createComputePipelineAsync({layout:"auto",compute:{module,entryPoint:"main"}});
    const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:input}},{binding:1,resource:{buffer:output}}]});
    const encoder=device.createCommandEncoder(),pass=encoder.beginComputePass();
    pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(cases.length);pass.end();device.queue.submit([encoder.finish()]);
    try {assert.deepEqual([...new Uint32Array((await readMixedBuffer(device,output)).buffer)],cases.map(c=>c[6]));}
    finally {input.destroy();output.destroy();}
  });
});

test("native caster cull records carry each instance's group and the group's first instance", () => {
  const plan = importedSurfaceShadowInstances([{asset:"tree",index:8},{asset:"rock",index:2},{asset:"tree",index:9}], asset => ({tree:12,rock:3})[asset]!);
  const records = importedSurfaceShadowCullRecords(plan.groups, plan.records, 3);
  assert.deepEqual([...records.subarray(0,4)], [3,2,3,0], "header: instances, groups, layers");
  const radius = (r:number) => new Uint32Array(new Float32Array([r]).buffer)[0]!;
  assert.deepEqual([...records.subarray(4)], [8,radius(12),0,0, 9,radius(12),0,0, 2,radius(3),1,2]);
});

test("GPU native caster cull keeps, per layer and group, exactly the instances that cast there", {skip:!process.env.WEBGPU_NODE_MODULE}, async () => {
  const {withUniformDevice}=await import("./helpers/uniform-geometric");
  const {readMixedBuffer}=await import("./helpers/uniform-mixed-native-fields");
  await withUniformDevice("Native shadow caster cull",async device=>{
    const raster=new SvoRasterAo(device);const internal=raster as unknown as Record<string,any>;
    // Two sun layers. Stub geometry: an instance casts into layer L when its centre lies within its radius of x = 10 L.
    raster.update([-32,0,-40],[64,8,80],[.25,.25,.25],[0,1,0]);
    const instances=Array.from({length:150},(_,i)=>({asset:["tree","rock","fern"][i%3]!,index:i}));
    const radiusOf={tree:4,rock:2,fern:1} as Record<string,number>;
    const plan=importedSurfaceShadowInstances(instances,asset=>radiusOf[asset]!);
    raster.setNativeCasters(plan.groups.map((group,i)=>({...group,indexCount:30+i,firstIndex:100*i})),plan.records);
    const module=device.createShaderModule({code:`
struct Lighting {control:vec4u}
@group(2) @binding(0) var<uniform> rasterLighting:Lighting;
@group(0) @binding(0) var<storage,read> centres:array<vec4f>;
struct Primitive {centre:vec3f}
fn dryPrimitive(i:u32)->Primitive{return Primitive(centres[i].xyz);}
fn svoPrimitiveCenter_m(p:Primitive)->vec3f{return p.centre;}
fn rasterNativeCasterVisible(c:vec3f,r:f32,layer:u32)->bool{return abs(c.x-f32(layer)*10.)<=r;}
${importedSurfaceShadowCullWGSL}`});
    assert.deepEqual((await module.getCompilationInfo()).messages.filter(m=>m.type==="error"),[]);
    const centresLayout=device.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:"read-only-storage"}}]});
    const lightLayout=device.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:"uniform"}}]});
    const emptyLayout=device.createBindGroupLayout({entries:[]});
    const layout=device.createPipelineLayout({bindGroupLayouts:[centresLayout,emptyLayout,lightLayout,internal.nativeCullLayout]});
    const [reset,cull]=await Promise.all(["rasterNativeCullReset","rasterNativeCullMain"].map(entryPoint=>device.createComputePipelineAsync({layout,compute:{module,entryPoint}})));
    const centres=device.createBuffer({size:instances.length*16,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
    const lights=[0,1].map(layer=>{const buffer=device.createBuffer({size:16,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});device.queue.writeBuffer(buffer,0,new Uint32Array([0,layer,0,0]));return buffer;});
    const empty=device.createBindGroup({layout:emptyLayout,entries:[]});
    try {
      const centresGroup=device.createBindGroup({layout:centresLayout,entries:[{binding:0,resource:{buffer:centres}}]});
      const lightGroups=lights.map(buffer=>device.createBindGroup({layout:lightLayout,entries:[{binding:0,resource:{buffer}}]}));
      // Two rounds over moved casters: the second round's counts must not inherit the first's.
      for(const shift of [0,7]){
        const at=instances.map((_,i)=>((i*37+shift*11)%60)/2-5);
        device.queue.writeBuffer(centres,0,new Float32Array(at.flatMap(x=>[x,0,0,0])));
        const encoder=device.createCommandEncoder(),pass=encoder.beginComputePass();
        pass.setBindGroup(0,centresGroup);pass.setBindGroup(1,empty);pass.setBindGroup(2,lightGroups[0]!);pass.setBindGroup(3,internal.nativeCullGroup);
        pass.setPipeline(reset!);pass.dispatchWorkgroups(1);pass.setPipeline(cull!);
        for(const layer of [0,1]){pass.setBindGroup(2,lightGroups[layer]!);pass.dispatchWorkgroups(Math.ceil(instances.length/64));}
        pass.end();device.queue.submit([encoder.finish()]);
        const args=new Uint32Array((await readMixedBuffer(device,raster.nativeDrawArguments!)).buffer);
        const culled=new Uint32Array((await readMixedBuffer(device,raster.nativeCulledInstances!)).buffer);
        for(const layer of [0,1]) plan.groups.forEach((group,g)=>{
          const record=args.subarray((layer*plan.groups.length+g)*NATIVE_SHADOW_ARGUMENT_WORDS,(layer*plan.groups.length+g+1)*NATIVE_SHADOW_ARGUMENT_WORDS);
          const expected=[];
          for(let i=group.firstInstance;i<group.firstInstance+group.instanceCount;i++){
            const primitive=plan.records[i*2]!;if(Math.abs(at[primitive]!-layer*10)<=radiusOf[group.asset]!)expected.push(primitive);
          }
          assert.deepEqual([...record],[30+g,expected.length,100*g,0,0],`layer ${layer} ${group.asset} indirect record`);
          const base=(layer*instances.length+group.firstInstance)*2;
          const kept=Array.from({length:expected.length},(_,k)=>culled[base+k*2]!);
          assert.deepEqual(kept.sort((a,b)=>a-b),expected.sort((a,b)=>a-b),`layer ${layer} ${group.asset} kept instances`);
          for(let k=0;k<expected.length;k++)assert.equal(culled[base+k*2+1],new Uint32Array(new Float32Array([radiusOf[group.asset]!]).buffer)[0],"radius travels with the instance");
        });
      }
    } finally {centres.destroy();for(const buffer of lights)buffer.destroy();raster.destroy();}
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
