import assert from "node:assert/strict";
import test from "node:test";
import { DRY_FRAME_PENDING_MESH_RECEIPT, ExactDryFrameReuse, canReuseDryFrame, type DryFrameReuseEligibility, type DryFrameReuseKey } from "../lib/svo/features/lighting-visibility/dry-frame-reuse";
const eligible:DryFrameReuseEligibility={enabled:true,viewValid:true,splitReady:true,meshReady:true,derivedSettled:true,hasBodies:false,waterShadows:false,diagnostic:false,evolvingVisibilityCache:false};
function key():DryFrameReuseKey{return {viewRevision:1,parameterRevision:2,controlRevision:1,sourceRevision:3,sceneRevision:4,meshReceipt:"complete:5",sceneMaintenanceActivity:6,derivedContentRevision:7,source:{},scene:{},bindings:{},pipeline:{},optimizedPipeline:{},precomputedPipeline:{},target:{},gBuffer:{}};}
test("exact dry frame reuse requires static settled deterministic inputs",()=>{
 assert.equal(canReuseDryFrame(eligible),true);
 for(const name of Object.keys(eligible) as (keyof DryFrameReuseEligibility)[]){assert.equal(canReuseDryFrame({...eligible,[name]:!eligible[name]}),false,name);}
});
test("exact dry frame reuse invalidates every consumed revision and resource",()=>{
 const base=key();
 for(const field of Object.keys(base) as (keyof DryFrameReuseKey)[]){
  const cache=new ExactDryFrameReuse();assert.equal(cache.matches(base),false);cache.publish(base);assert.equal(cache.matches({...base}),true);
  const old=base[field];const changed=typeof old==="object"?{}:typeof old==="number"?old+1:old+":changed";
  assert.equal(cache.matches({...base,[field]:changed}),false,field);
 }
});
test("unknown eligibility withdraws retained imagery; only completed encode publishes",()=>{
 const cache=new ExactDryFrameReuse(),base=key();cache.publish(base);assert.equal(cache.matches(undefined),false);assert.equal(cache.matches(base),false);
 cache.publish(base);assert.equal(cache.matches({...base,derivedContentRevision:base.derivedContentRevision+1}),false,"same hierarchy generation with a new feedback write invalidates");
 assert.equal(cache.matches(base),true);assert.deepEqual(cache.statistics,{reusedFrames:1,renderedFrames:2,retained:true});
});

test("production tuning fast paths invalidate exact frames for band, LOD, filters and reuse changes",async()=>{
 const {SparseVoxelDrySceneRenderer}=await import("../lib/svo/pipeline/webgpu-svo-dry-scene");
 const {DEFAULT_SVO_RENDER_TUNING}=await import("../lib/svo/pipeline/svo-render-tuning");
 for(const delta of [
  {rasterShadowResolution:4096 as const},
  {nearFieldBandPixels:DEFAULT_SVO_RENDER_TUNING.nearFieldBandPixels+1},
  {surfaceMeshLodPixels:DEFAULT_SVO_RENDER_TUNING.surfaceMeshLodPixels+1},
  {surfaceMeshNormalStrength:DEFAULT_SVO_RENDER_TUNING.surfaceMeshNormalStrength===1?.5:1},
  {surfaceMeshFilteringEnabled:!DEFAULT_SVO_RENDER_TUNING.surfaceMeshFilteringEnabled},
  {rasterStillViewReuse:!DEFAULT_SVO_RENDER_TUNING.rasterStillViewReuse},
 ]){
  const receiver={renderTuning:{...DEFAULT_SVO_RENDER_TUNING},dryFrameControlRevision:0,lightingOptions:{},writeBandParams(){},writeLodParams(){}};
  const tuning={...DEFAULT_SVO_RENDER_TUNING,...delta};
  SparseVoxelDrySceneRenderer.prototype.setRenderTuning.call(receiver as never,tuning);
  assert.equal(receiver.dryFrameControlRevision,1,JSON.stringify(delta));
  SparseVoxelDrySceneRenderer.prototype.setRenderTuning.call(receiver as never,tuning);
  assert.equal(receiver.dryFrameControlRevision,1,"unchanged tuning preserves cache eligibility");
 }
});


test("production view withdrawal invalidates dry target ownership across fluid-only presentation",async()=>{
 const {SparseVoxelDrySceneRenderer}=await import("../lib/svo/pipeline/webgpu-svo-dry-scene");
 const dryFrameReuse=new ExactDryFrameReuse(),base=key();dryFrameReuse.publish(base);
 const receiver={dryFrameReuse,visibilityViewValid:true};
 SparseVoxelDrySceneRenderer.prototype.setRasterVisibilityView.call(receiver as never,undefined);
 assert.equal(receiver.visibilityViewValid,false);assert.equal(dryFrameReuse.matches(base),false);
});

test("a roster nothing can move keeps a still dry frame; its drawn state keys it",async()=>{
 const {createBodyDescription,initializeRigidBody}=await import("../lib/core/rigid-body");
 const {fixedRigidPresentationKey,rigidRosterHasFixedPoses}=await import("../lib/core/dry-rigid-poses");
 const {SparseVoxelDrySceneRenderer}=await import("../lib/svo/pipeline/webgpu-svo-dry-scene");
 const fixed=initializeRigidBody({...createBodyDescription("box",1,1),motion:"static"});
 const key=fixedRigidPresentationKey([fixed],undefined);
 assert.ok(key!==undefined&&rigidRosterHasFixedPoses([])&&rigidRosterHasFixedPoses([fixed]));
 for(const [name,body] of [
  ["dynamic",initializeRigidBody({...fixed.description,motion:"dynamic"})],
  ["held",{...fixed,held:true}],
  ["kinematic",{...fixed,description:{...fixed.description,kinematic:true}}],
  ["hinged",{...fixed,description:{...fixed.description,springHingeZ:{pivot_m:{x:0,y:0,z:0},stiffness_Nm_rad:1,damping_Nms_rad:0,limits_rad:[-1,1]}}}],
 ] as const)assert.equal(fixedRigidPresentationKey([fixed,body as never],undefined),undefined,name);
 assert.notEqual(fixedRigidPresentationKey([{...fixed,position_m:{...fixed.position_m,x:fixed.position_m.x+1e-6}}],undefined),key,"pose");
 assert.notEqual(fixedRigidPresentationKey([fixed],fixed.description.id),key,"selection");
 assert.notEqual(fixedRigidPresentationKey([{...fixed,description:{...fixed.description,renderHidden:true}}],undefined),key,"hidden");
 const receiver={dryFrameControlRevision:0,fixedRigidKey:undefined as string|undefined,fixedRigidDescriptions:[]};
 const set=(k:string|undefined,d:readonly unknown[])=>SparseVoxelDrySceneRenderer.prototype.setFixedRigidPresentation.call(receiver as never,k,d as never);
 set(key,[fixed.description]);assert.equal(receiver.dryFrameControlRevision,1);
 set(key,[fixed.description]);assert.equal(receiver.dryFrameControlRevision,1,"unchanged roster keeps the frame");
 set(key,[{...fixed.description}]);assert.equal(receiver.dryFrameControlRevision,2,"an edited description redraws");
 set(undefined,[]);assert.equal(receiver.dryFrameControlRevision,3,"a movable roster withdraws");
});

test("a frame drawn while the mesh receipt was pending is reused only once a receipt copied at or before it confirms it",()=>{
 const base=key(),pending={...base,meshReceipt:DRY_FRAME_PENDING_MESH_RECEIPT};
 // An edit lands at presentation 10; the frame at 11 is drawn before the receipt copied at 10 arrives.
 const cache=new ExactDryFrameReuse();assert.equal(cache.matches(pending),false,"a pending key never matches");
 cache.publish(pending,11);
 assert.equal(cache.matches(base),false,"unconfirmed: the frame may show a build still running");
 cache.publish(pending,11);cache.confirmPendingMesh("complete:5",12);
 assert.equal(cache.matches(base),false,"a receipt copied after the frame cannot vouch for what it drew");
 cache.publish(pending,11);cache.confirmPendingMesh("complete:5",10);
 assert.equal(cache.matches(base),true,"a receipt copied at or before the frame confirms it");
 cache.publish(pending,11);cache.confirmPendingMesh("complete:6",11);
 assert.equal(cache.matches(base),false,"the confirmed receipt is still compared");
 cache.publish(pending,11);cache.confirmPendingMesh("complete:5",11);
 assert.equal(cache.matches({...base,sceneMaintenanceActivity:7}),false,"other fields are still compared");
 cache.publish(base);cache.confirmPendingMesh("complete:6",0);
 assert.equal(cache.matches(base),true,"a confirmed key is not rewritten by a later receipt");
 cache.publish(pending,11);cache.invalidate();cache.confirmPendingMesh("complete:5",10);
 assert.equal(cache.matches(base),false,"invalidation drops the pending frame");
});
