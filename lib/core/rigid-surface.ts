import type {RigidBodyDescription,SceneDescription,Vec3,Quaternion} from './model';
import {quaternionInverseRotate,quaternionMultiply,quaternionRotate,rigidSampledGeometry} from './rigid-body';
import type {EntityBodyCut} from '../interaction/contracts';
import {intersectCutSphere,intersectRoundedPlate} from './rounded-plate-ray';
import type {EditorRay} from './editor-entity';
import {BODY_CUT_CAPACITY,packRigidBodyCutAtlas,type SolidBoxCut} from './solid-cuts';
export interface RigidSurfacePose {readonly id:string;readonly position_m:Vec3;readonly orientation:Quaternion}
const publications=new WeakMap<SceneDescription,readonly RigidSurfacePose[]>();
export function publishSceneRigidSurfaces(scene:SceneDescription,poses:readonly RigidSurfacePose[]):void{publications.set(scene,poses);}
export function copySceneRigidSurfaces(from:SceneDescription,to:SceneDescription):void{const poses=publications.get(from);if(poses)publications.set(to,poses);}
function surfaceDescription(scene:SceneDescription,index:number){const body=scene.rigidBodies[index]!,pose=publications.get(scene)?.find(p=>p.id===body.id);return pose?{...body,position_m:pose.position_m,orientation:pose.orientation}:body;}
/** Rigid bodies that are shared local editing surfaces: every rounded plate,
 * and in a dry scene (no fluid solver) every sphere whose pose is static or
 * prescribed. A fluid scene's spheres keep their object tool: the fluid's
 * rigid boundary does not take local cuts of spheres. */
export function rigidBodyIsEditableSurface(scene:Pick<SceneDescription,'systems'>,body:SceneDescription['rigidBodies'][number]):boolean{
 if(body.renderHidden)return false;
 return body.shape==='rounded-plate'||(body.shape==='sphere'&&body.motion==='static'&&scene.systems?.fluid===false);
}
/** The same exact primitive and local cuts that production SVO publishes,
 * at the pose of the drawn frame. Other rigid families keep their existing
 * object tool. */
export function roundedPlateSurfaceAt(scene:SceneDescription,ray:EditorRay,maximum_m=Infinity){
 let best:ReturnType<typeof intersectRoundedPlate>=null,bodyId:string|undefined;
 scene.rigidBodies.forEach((body,index)=>{if(!rigidBodyIsEditableSurface(scene,body))return;const posed=surfaceDescription(scene,index),hit=body.shape==='sphere'?intersectCutSphere(posed,ray,best?.t_m??maximum_m):intersectRoundedPlate(posed,ray,best?.t_m??maximum_m);if(hit&&hit.t_m<=(best?.t_m??maximum_m)){best=hit;bodyId=body.id;}});
 return best?{hit:best as NonNullable<ReturnType<typeof intersectRoundedPlate>>,bodyId:bodyId!}:undefined;
}
export interface RigidSurfaceCut {readonly kind:string;readonly box:{readonly minimum_m:readonly number[];readonly maximum_m:readonly number[]}}
export function sceneWithRoundedPlateCuts(scene:SceneDescription,strokes:readonly RigidSurfaceCut[]):SceneDescription{
 if(!strokes.length)return scene;let changed=false;
 const rigidBodies=scene.rigidBodies.map((body,index)=>{
  if(!rigidBodyIsEditableSurface(scene,body))return body;
  const pose=surfaceDescription(scene,index),cuts=[...(body.cuts??[])];
  for(const {kind,box} of strokes){
   const center={x:(box.minimum_m[0]!+box.maximum_m[0]!)/2,y:(box.minimum_m[1]!+box.maximum_m[1]!)/2,z:(box.minimum_m[2]!+box.maximum_m[2]!)/2},half={x:(box.maximum_m[0]!-box.minimum_m[0]!)/2,y:(box.maximum_m[1]!-box.minimum_m[1]!)/2,z:(box.maximum_m[2]!-box.minimum_m[2]!)/2};
   const radius=body.shape==='sphere'?body.dimensions_m.x:Math.hypot(body.dimensions_m.x,body.dimensions_m.z)+body.dimensions_m.y;
   if(Math.hypot(Math.max(0,Math.abs(pose.position_m.x-center.x)-half.x),Math.max(0,Math.abs(pose.position_m.y-center.y)-half.y),Math.max(0,Math.abs(pose.position_m.z-center.z)-half.z))>radius)continue;
   const family=body.shape==='sphere'?'Sphere':'Rounded plate';
   if(kind!=='box')throw new Error(`${family} ${kind} cuts require an exact supported primitive`);
   if(body.motion!=='static')throw new Error(`${family} local cuts currently require a prescribed or static body`);
   const inverse={w:pose.orientation.w,x:-pose.orientation.x,y:-pose.orientation.y,z:-pose.orientation.z};
   const cut:SolidBoxCut={center_m:quaternionInverseRotate(pose.orientation,{x:center.x-pose.position_m.x,y:center.y-pose.position_m.y,z:center.z-pose.position_m.z}),halfExtents_m:half,orientation:quaternionMultiply(inverse,{w:1,x:0,y:0,z:0})};
   cuts.push(cut);changed=true;
  }
  return cuts.length===(body.cuts?.length??0)?body:{...body,cuts};
 });
 if(!changed)return scene;packRigidBodyCutAtlas(rigidBodies);const result={...scene,rigidBodies};copySceneRigidSurfaces(scene,result);return result;
}

/** A body a scene's interaction entities add (the drawn ducks, poles, baskets and hulls), with the entity that owns it.
 * interaction/adapters/scene registers the derivation (the document scene holds the entities, not the bodies), so
 * picking and strokes reach these bodies through the same shared path as the scene's own. */
export interface InteractiveSurfaceBody {readonly entityId:string;readonly body:RigidBodyDescription}
let interactiveBodies:((scene:SceneDescription)=>readonly InteractiveSurfaceBody[])|undefined;
export function registerInteractiveSurfaceBodies(derive:(scene:SceneDescription)=>readonly InteractiveSurfaceBody[]):void{interactiveBodies=derive;}
/** The visible sampled-volume bodies of a scene's entities, at the pose of the drawn frame when one is published. */
function sampledEntityBodies(scene:SceneDescription):InteractiveSurfaceBody[]{
 const poses=publications.get(scene);
 return (interactiveBodies?.(scene)??[]).filter(b=>b.body.shape==='sampled-volume'&&!b.body.renderHidden).map(b=>{
  const pose=poses?.find(p=>p.id===b.body.id);
  return pose?{entityId:b.entityId,body:{...b.body,position_m:pose.position_m,orientation:pose.orientation}}:b;
 });
}
/** The nearest visible surface of an entity's sampled body along a ray: its authored surface minus its cuts, as the
 * raster draws it (SampledBodyGeometry.raycastWorld). */
export function sampledBodySurfaceAt(scene:SceneDescription,ray:EditorRay,maximum_m=Infinity):{readonly t_m:number;readonly position_m:Vec3;readonly normal:Vec3;readonly bodyId:string;readonly entityId:string}|undefined{
 let best:ReturnType<typeof sampledBodySurfaceAt>;
 for(const {entityId,body} of sampledEntityBodies(scene)){
  const hit=rigidSampledGeometry(body).raycastWorld(body.position_m,body.orientation,ray.origin,ray.direction,best?.t_m??maximum_m,body.cuts);
  if(hit&&hit.t<=(best?.t_m??maximum_m))best={t_m:hit.t,position_m:hit.point,normal:hit.normal,bodyId:body.id,entityId};
 }
 return best;
}
/** Whether a body-frame box meets the body's visible solid: the surface distance is 1-Lipschitz, so a box whose
 * centre is farther than its half diagonal holds none, and a box with a solid centre holds some; else split it. */
function boxMeetsSurface(distance:(p:Vec3)=>number,center:Vec3,half:Vec3,orientation:Quaternion,floor_m:number):boolean{
 const d=distance(center),r=Math.hypot(half.x,half.y,half.z);
 if(d>r)return false;if(d<=0)return true;if(r<floor_m)return false;
 const h={x:half.x/2,y:half.y/2,z:half.z/2};
 for(let i=0;i<8;i++){const o=quaternionRotate(orientation,{x:i&1?h.x:-h.x,y:i&2?h.y:-h.y,z:i&4?h.z:-h.z});
  if(boxMeetsSurface(distance,{x:center.x+o.x,y:center.y+o.y,z:center.z+o.z},h,orientation,floor_m))return true;}
 return false;
}
/** A carve stroke through entities' sampled bodies: each body the stroke's box meets takes it as a body-local box cut
 * on its entity (EntityRecord.cuts), which the fluid, the raster, the cloth and picking read from the body; the rest of
 * the body keeps its geometry. Only box strokes: a body takes box cuts only, so any other stroke that meets one fails
 * explicitly, as does a stroke into a body that takes no cuts. */
export function sceneWithEntityBodyCuts(scene:SceneDescription,strokes:readonly RigidSurfaceCut[]):SceneDescription{
 if(!strokes.length||!scene.interaction?.entities.length)return scene;
 const added=new Map<string,EntityBodyCut[]>();
 for(const {entityId,body} of sampledEntityBodies(scene)){
  const geometry=rigidSampledGeometry(body),inverse={w:body.orientation.w,x:-body.orientation.x,y:-body.orientation.y,z:-body.orientation.z};
  const own:EntityBodyCut[]=[];
  for(const {kind,box} of strokes){
   const center={x:(box.minimum_m[0]!+box.maximum_m[0]!)/2,y:(box.minimum_m[1]!+box.maximum_m[1]!)/2,z:(box.minimum_m[2]!+box.maximum_m[2]!)/2},half={x:(box.maximum_m[0]!-box.minimum_m[0]!)/2,y:(box.maximum_m[1]!-box.minimum_m[1]!)/2,z:(box.maximum_m[2]!-box.minimum_m[2]!)/2};
   const local=quaternionInverseRotate(body.orientation,{x:center.x-body.position_m.x,y:center.y-body.position_m.y,z:center.z-body.position_m.z});
   const cuts=[...(body.cuts??[]),...own];
   if(!boxMeetsSurface(p=>geometry.surfaceDistance(p,cuts),local,half,inverse,geometry.cell_m/4))continue;
   if(kind!=='box')throw new Error(`${body.name??entityId}: the body takes box cuts only; use a square nib to cut it (a ${kind} stroke would need a bounding-box substitute)`);
   if(!body.cuts)throw new Error(`${body.name??entityId}: this body takes no cuts`);
   if(body.cuts.length+own.length+1>BODY_CUT_CAPACITY)throw new Error(`${body.name??entityId}: the body holds ${body.cuts.length+own.length} cuts, its capacity is ${BODY_CUT_CAPACITY}; this stroke cannot open it further`);
   // Stored as plain JSON numbers (no -0), so a saved and loaded cut is the same record.
   const plain=<T extends object>(v:T):T=>Object.fromEntries(Object.entries(v).map(([k,x])=>[k,(x as number)+0])) as T;
   own.push({kind:'box',center_m:plain(local),halfExtents_m:plain(half),orientation:plain(inverse)});
  }
  if(own.length)added.set(entityId,own);
 }
 if(!added.size)return scene;
 const entities=scene.interaction.entities.map(e=>{const own=added.get(e.id);return own?{...e,cuts:[...(e.cuts??[]),...own]}:e;});
 const result={...scene,interaction:{...scene.interaction,entities}};copySceneRigidSurfaces(scene,result);return result;
}
