import { rigidCutRenderWGSL, SAMPLED_VOLUME_RENDER_TAG } from "./rigid-cut-render";
import { GPU_RIGID_BODY_CAPACITY } from "./rigid-capacity";
import { seaweedShaderLibrary } from "./seaweed-render";
import { rubberDuckShaderLibrary } from "./rubber-duck-render";
import { robotShaderLibrary } from '../interaction/features/robot/render';
import { cameraApertureShaderLibrary } from "./webgpu-camera";
import { environmentShaderLibrary } from "./webgpu-environments";
import { unifiedLightingShaderLibrary, waterSceneOpticsShaderLibrary } from "./webgpu-lighting";

/**
 * Analytic intersection of the rigid roster, shared by every raster-path pass
 * that has to answer "what body is along this ray?".
 *
 * The including shader must expose the standard `u: Uniforms` binding — only
 * `options.z`, the body count, is read — and a `bodies: array<BodyGPU,${GPU_RIGID_BODY_CAPACITY}>`
 * binding whose element layout is (positionRadius, halfSizeShape, orientation,
 * colorSelected). Both are the conventions `environmentShaderLibrary` already
 * establishes, and both are already true of every shader that binds the
 * renderer's rigid buffer.
 *
 * `boxHit` lives here rather than beside its callers because `bodyRigidHit` is
 * its first consumer and WGSL requires declaration before use; a shader that
 * wants the slab test for its own tank bounds gets it from the same include.
 */
export function rigidBodyRaymarchWGSL(cutBinding = 9): string { return /* wgsl */ `
${rigidCutRenderWGSL(0, cutBinding)}
${robotShaderLibrary}
${seaweedShaderLibrary}
${rubberDuckShaderLibrary}
fn boxHit(ro:vec3f,rd:vec3f,mn:vec3f,mx:vec3f)->vec2f{let inv=1.0/rd;let a=(mn-ro)*inv;let b=(mx-ro)*inv;let near3=min(a,b);let far3=max(a,b);return vec2f(max(max(near3.x,near3.y),near3.z),min(min(far3.x,far3.y),far3.z));}
fn qrot(q:vec4f,v:vec3f)->vec3f{let a=cross(q.yzw,v);return v+2.0*(q.x*a+cross(q.yzw,a));}
fn qinv(q:vec4f,v:vec3f)->vec3f{return qrot(vec4f(q.x,-q.yzw),v);}
struct RigidHit { t:f32, n:vec3f }
/** A hit that also names the body, for a caller that has to shade it. */
struct RigidPick { t:f32, n:vec3f, index:u32 }
fn sphereRigidHit(ro:vec3f,rd:vec3f,center:vec3f,radius:f32)->RigidHit{
  let oc=ro-center;let b=dot(oc,rd);let discriminant=b*b-dot(oc,oc)+radius*radius;
  if(discriminant<0.0){return RigidHit(1e20,vec3f(0,1,0));}
  let root=sqrt(discriminant);var t=-b-root;if(t<=1e-4){t=-b+root;}
  if(t<=1e-4){return RigidHit(1e20,vec3f(0,1,0));}
  return RigidHit(t,normalize(ro+rd*t-center));
}
fn cylinderRigidHit(ro:vec3f,rd:vec3f,radius:f32,halfHeight:f32,capped:bool)->RigidHit{
  var best=RigidHit(1e20,vec3f(0,1,0));let a=dot(rd.xz,rd.xz);
  if(a>1e-8){let b=dot(ro.xz,rd.xz);let c=dot(ro.xz,ro.xz)-radius*radius;let discriminant=b*b-a*c;
    if(discriminant>=0.0){let root=sqrt(discriminant);var t=(-b-root)/a;if(t<=1e-4){t=(-b+root)/a;}let y=ro.y+rd.y*t;
      if(t>1e-4&&abs(y)<=halfHeight){let p=ro+rd*t;best=RigidHit(t,normalize(vec3f(p.x,0,p.z)));}}}
  if(capped&&abs(rd.y)>1e-8){for(var side=-1.0;side<=1.0;side+=2.0){let t=(side*halfHeight-ro.y)/rd.y;let p=ro+rd*t;
    if(t>1e-4&&t<best.t&&dot(p.xz,p.xz)<=radius*radius){best=RigidHit(t,vec3f(0,side,0));}}}
  return best;
}
// tMax bounds the sampled volume's march (it never steps past it); every other
// shape is closed form and ignores it.
fn bodyRigidHitBefore(ro:vec3f,rd:vec3f,body:BodyGPU,bodyIndex:u32,tMax:f32)->RigidHit{
  if(body.colorSelected.w<0.0){return RigidHit(1e20,vec3f(0,1,0));}
  let o=qinv(body.orientation,ro-body.positionRadius.xyz);let d=qinv(body.orientation,rd);let shape=i32(round(body.halfSizeShape.w));var hit=RigidHit(1e20,vec3f(0,1,0));
  if(shape==0&&rigidSurfaceCutCount(bodyIndex)>0u){let sphere=cutSphereSurfaceHit(o,d,body.halfSizeShape.x,bodyIndex);hit=RigidHit(sphere.t,sphere.normal);}
  else if(shape==1&&rigidSurfaceCutCount(bodyIndex)>0u){let box=cutBoxSurfaceHit(o,d,body.halfSizeShape.xyz,bodyIndex);hit=RigidHit(box.t,box.normal);}
  else if(shape==0){hit=sphereRigidHit(o,d,vec3f(0),body.halfSizeShape.x);}
  else if(shape==1){let interval=boxHit(o,d,-body.halfSizeShape.xyz,body.halfSizeShape.xyz);var t=interval.x;if(t<=1e-4){t=interval.y;}
    if(t>1e-4&&interval.x<=interval.y){let p=o+d*t;let q=abs(p/max(body.halfSizeShape.xyz,vec3f(1e-5)));var n=vec3f(0,0,sign(p.z));
      if(q.x>=q.y&&q.x>=q.z){n=vec3f(sign(p.x),0,0);}else if(q.y>=q.z){n=vec3f(0,sign(p.y),0);}hit=RigidHit(t,n);}}
  else if(shape==2){hit=cylinderRigidHit(o,d,body.halfSizeShape.x,body.halfSizeShape.y,false);let upper=sphereRigidHit(o,d,vec3f(0,body.halfSizeShape.y,0),body.halfSizeShape.x);let lower=sphereRigidHit(o,d,vec3f(0,-body.halfSizeShape.y,0),body.halfSizeShape.x);if(upper.t<hit.t){hit=upper;}if(lower.t<hit.t){hit=lower;}}
  else if(shape==4){let cup=cupSurfaceHit(o,d,body.halfSizeShape.x,body.halfSizeShape.y,bodyIndex);hit=RigidHit(cup.t,cup.normal);}
  else if(shape==5){let robot=bubHit(o,d,body.halfSizeShape.xyz);hit=RigidHit(robot.t,robot.normal);}
  else if(shape==10){let plate=roundedPlateSurfaceHit(o,d,body.halfSizeShape.xyz,bodyIndex);hit=RigidHit(plate.t,plate.normal);}
  else if(shape==${SAMPLED_VOLUME_RENDER_TAG}){let sampled=sampledSurfaceHit(o,d,bodyIndex,tMax);hit=RigidHit(select(1e20,sampled.t,sampled.t>1e-4),sampled.normal);}
  else if(shape==9){let weed=seaweedHit(o,d);hit=RigidHit(weed.t,weed.normal);}
  else if(shape==11||shape==12){let duck=duckHit(o,d,body.halfSizeShape.xyz);hit=RigidHit(duck.t,duck.normal);}
  else{hit=cylinderRigidHit(o,d,body.halfSizeShape.x,body.halfSizeShape.y,true);}
  return RigidHit(hit.t,normalize(qrot(body.orientation,hit.n)));
}
/** False proves the ray meets no point within positionRadius.w of the body centre for t in [lo,hi], so no
 * analytic body surface either: every producer of positionRadius.w bounds its render shape (rigid-render-bounds.test.ts).
 * Sampled volumes are not bounded by it; callers keep their own test for them. */
fn rigidBoundMeets(ro:vec3f,rd:vec3f,s:vec4f,lo:f32,hi:f32)->bool{let r=s.w*1.001+1e-4;let c=s.xyz-ro;let a=dot(rd,rd);let b=dot(c,rd);let disc=b*b-a*(dot(c,c)-r*r);if(disc<0.0){return false;}let root=sqrt(disc);return (b+root)/a>=lo&&(b-root)/a<=hi;}
fn bodyRigidHit(ro:vec3f,rd:vec3f,body:BodyGPU,bodyIndex:u32)->RigidHit{return bodyRigidHitBefore(ro,rd,body,bodyIndex,1e20);}
/** The nearest body hit before tMax (t 1e20 when none); each body is tested only up to the nearest hit so far. */
fn pickNearestRigidBefore(ro:vec3f,rd:vec3f,tMax:f32)->RigidPick{var best=RigidPick(min(tMax,1e20),vec3f(0,1,0),0u);var found=false;for(var i=0u;i<${GPU_RIGID_BODY_CAPACITY}u;i+=1u){if(i>=u32(round(u.options.z))){break;}if(i32(round(bodies[i].halfSizeShape.w))!=${SAMPLED_VOLUME_RENDER_TAG}&&!rigidBoundMeets(ro,rd,bodies[i].positionRadius,0.0,best.t)){continue;}let hit=bodyRigidHitBefore(ro,rd,bodies[i],i,best.t);if(hit.t<best.t){best=RigidPick(hit.t,hit.n,i);found=true;}}if(!found){return RigidPick(1e20,vec3f(0,1,0),0u);}return best;}
fn pickNearestRigid(ro:vec3f,rd:vec3f)->RigidPick{return pickNearestRigidBefore(ro,rd,1e20);}
fn nearestRigidBefore(ro:vec3f,rd:vec3f,tMax:f32)->RigidHit{let pick=pickNearestRigidBefore(ro,rd,tMax);return RigidHit(pick.t,pick.n);}
/**
 * False proves that nearestRigidBefore(ro,rd,tMax).t, for any tMax, does not lie in [lo,hi]: no body's own hit does.
 * A sampled volume answers from its brick index alone (sampledRasterSegmentMayHit), so a ray whose window crosses no
 * occupied brick skips the march; every other shape is tested exactly once its bounding sphere meets [lo,hi]. True means "march".
 */
fn rigidHitMayLieWithin(ro:vec3f,rd:vec3f,lo:f32,hi:f32)->bool{
  for(var i=0u;i<${GPU_RIGID_BODY_CAPACITY}u;i+=1u){if(i>=u32(round(u.options.z))){break;}let body=bodies[i];if(body.colorSelected.w<0.0){continue;}
    if(i32(round(body.halfSizeShape.w))==${SAMPLED_VOLUME_RENDER_TAG}){if(sampledRasterSegmentMayHit(qinv(body.orientation,ro-body.positionRadius.xyz),qinv(body.orientation,rd),i,max(lo,0.0),hi)){return true;}}
    else{if(!rigidBoundMeets(ro,rd,body.positionRadius,lo,hi)){continue;}let t=bodyRigidHitBefore(ro,rd,body,i,1e20).t;if(t>=lo&&t<=hi){return true;}}}
  return false;
}
fn nearestRigid(ro:vec3f,rd:vec3f)->RigidHit{return nearestRigidBefore(ro,rd,1e20);}
`; }
export const rigidBodyRaymarchShaderLibrary = rigidBodyRaymarchWGSL();

/**
 * Beyond this the pick missed every body. Mirrors the marcher's own sentinel.
 *
 * Interpolated through `toExponential`, never through the default number
 * formatting: `String(1e19)` is "10000000000000000000", which WGSL reads as an
 * abstract-int literal too large to represent and rejects at compile time.
 */
export const RIGID_SCENE_MISS_DISTANCE_M = 1e19;

/**
 * How a body's surface answers light on the fluid-only path.
 *
 * A dielectric with a slightly soft finish, matching what the SVO path's
 * published per-shape records land on for the same palette. Nothing here is
 * scene-authored: a fluid-only scene has no material publication to read, and
 * inventing one would put a second material authority beside the SVO's.
 */
export const RIGID_SCENE_SURFACE = Object.freeze({
  roughness: 0.42,
  dielectricF0: 0.04,
  /** The SVO path's selection tint, so a selected body reads the same in both. */
  selectionEmission: [0.12, 0.42, 0.32] as const,
});

/**
 * The rigid roster drawn into the dry-scene attachment, for scenes that run no
 * dry scene at all.
 *
 * A `fluid-only` presentation has no SVO world, so `webgpu-svo-rigid-raster` —
 * the only other thing that draws a body — never runs, and the attachment the
 * optical composite reads is a flat clear. The composite consults the roster
 * for contact and for the interior exit, but it never *shades* one: a body
 * outside the water was therefore invisible, which made dropping one into a
 * tank a thing you could only see once it landed.
 *
 * This is the whole of the fix and deliberately not more. It writes the same
 * two things the SVO dry scene writes — linear radiance in RGB, ray distance in
 * alpha — so `resolvedDrySceneDepth` sorts bodies against the water with no
 * change to the composite, and refraction picks them up through the ordinary
 * `sceneTexture` read. Twelve analytic primitives and one fullscreen triangle:
 * a fluid-only scene stays a fluid-only scene.
 */
export const fluidOnlyRigidSceneShader = /* wgsl */ `
struct Uniforms { viewport:vec4f, cameraPosition:vec4f, cameraTarget:vec4f, container:vec4f, options:vec4f, gridInfo:vec4f, debug:vec4f, environment:vec4f, terrainMeta:vec4f, terrainFeatures:array<vec4f,16>, cameraBasisPadding:array<vec4f,1>, cameraBasisRight:vec4f }
struct BodyGPU { positionRadius:vec4f, halfSizeShape:vec4f, orientation:vec4f, colorSelected:vec4f }
@group(0) @binding(0) var<uniform> u:Uniforms;
@group(0) @binding(1) var<storage,read> bodies:array<BodyGPU,${GPU_RIGID_BODY_CAPACITY}>;
${waterSceneOpticsShaderLibrary(0, 2, 3)}
${cameraApertureShaderLibrary("u")}
${rigidBodyRaymarchWGSL(4)}
${environmentShaderLibrary}
${unifiedLightingShaderLibrary}
// The same key the water shades with, resolved the same way: an authored
// document light wins, otherwise the environment preset's sun. Without this the
// highlight on a floating body would disagree with the highlight on the water
// it is floating in.
fn rigidKeyDirection()->vec3f{return select(environmentLightDirection(),waterAuthoredKeyDirection(),waterKeyAuthored());}
fn rigidKeyColor()->vec3f{return select(environmentLightColor(),waterKeyRadiance(),waterKeyAuthored());}
struct VOut{@builtin(position) position:vec4f,@location(0) uv:vec2f}
@vertex fn vertexMain(@builtin(vertex_index)i:u32)->VOut{var p=array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3));var o:VOut;o.position=vec4f(p[i],0,1);o.uv=p[i]*.5+.5;return o;}
@fragment fn fragmentMain(input:VOut)->@location(0) vec4f{
  let ndc=input.uv*2.0-1.0;let ro=u.cameraPosition.xyz;
  let forward=normalize(u.cameraTarget.xyz-ro);let right=cameraRightDirection(forward);let up=normalize(cross(right,forward));
  let aperture=cameraTanHalfFov();
  let rd=normalize(forward+right*ndc.x*u.viewport.x/max(u.viewport.y,1.0)*aperture+up*ndc.y*aperture);
  let pick=pickNearestRigid(ro,rd);
  // A miss keeps the attachment's clear: the background belongs to whoever
  // cleared it, and writing one here would make this pass the backdrop's
  // author as well as the roster's.
  if(pick.t>=${RIGID_SCENE_MISS_DISTANCE_M.toExponential()}){discard;}
  let body=bodies[pick.index];
  let position=ro+rd*pick.t;
  var base=clamp(body.colorSelected.xyz,vec3f(0.0),vec3f(1.0));
  if(i32(round(body.halfSizeShape.w))==5){base=bubColor(qinv(body.orientation,position-body.positionRadius.xyz),body.halfSizeShape.xyz);}
  if(i32(round(body.halfSizeShape.w))==9){base=seaweedColor(qinv(body.orientation,position-body.positionRadius.xyz));}
  let duckShape=i32(round(body.halfSizeShape.w));if(duckShape==11||duckShape==12){base=duckColor(qinv(body.orientation,position-body.positionRadius.xyz),body.halfSizeShape.xyz,duckShape);}
  let emissive=body.colorSelected.w*vec3f(${RIGID_SCENE_SURFACE.selectionEmission.join(",")});
  let f0=vec3f(${RIGID_SCENE_SURFACE.dielectricF0});
   let roughness=select(select(${RIGID_SCENE_SURFACE.roughness},SEAWEED_ROUGHNESS,i32(round(body.halfSizeShape.w))==9),duckRoughness(duckShape),duckShape==11||duckShape==12);
   let material=unifiedMaterial(base,roughness,emissive,0.0,f0,1.0,vec3f(0.0),0.0);
  let viewDirection=normalize(-rd);
  let direct=shadeUnifiedSurface(material,unifiedLightingInput(pick.n,viewDirection,rigidKeyDirection(),rigidKeyColor()));
  // Uniform incoming radiance L leaves a diffuse surface at albedo*L, so the
  // environment term is not divided by pi the way the direct lobe is.
  let environmentBrdf=unifiedEnvironmentBrdf(max(dot(pick.n,viewDirection),0.0),${RIGID_SCENE_SURFACE.roughness},f0);
  let diffuseEnergy=max(vec3f(0.0),vec3f(1.0)-environmentBrdf);
  let ambient=base*diffuseEnergy*environmentLight(pick.n)*environmentContactShadow(position,pick.n);
  let reflected=environmentLight(reflect(rd,pick.n))*environmentBrdf;
  return vec4f(max(direct+ambient+reflected,vec3f(0.0)),pick.t);
}
`;
