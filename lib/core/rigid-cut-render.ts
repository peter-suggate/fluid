import { workshopMaterials } from "./workshop-materials";
import { cupWallThickness_m } from "./scene-shape";
import { rigidBodyHasFixedPose, type RigidBodyDescription } from './model';
import {GPU_RIGID_BODY_CAPACITY} from './rigid-capacity';
import {packRigidBodyCutAtlas,RIGID_BODY_CUT_ATLAS_WIDTH,solidBoxCutWGSL} from './solid-cuts';
import {sampledBodySlot,sampledBodySlots} from './sampled-body';
import {packSampledRasterTables,SAMPLED_RASTER_HEADER_TEXELS} from './sampled-body-gpu';

// Fixed cups are published by the static SVO. The signed wall distinguishes
// those owners in the SVO pass while sharing the physical thickness with other paths.

/** Stable renderer derivative of the same body-local cuts used by native
 * collision and shared picking. Row 0 is the cut atlas (a texel per body:
 * first cut texel, cut count, finish id, cup wall — or, for a sampled-volume
 * body, its geometry slot); rows 1.. hold every registered sampled geometry's
 * raster tables (sampled-body-gpu.ts). Updating a roster never changes the
 * texture, except when a body names a geometry registered after it was made:
 * then it is remade with every current slot, `view` changes, and setBodies
 * returns true so bind groups holding the old view are rebuilt. */
export class RigidCutRenderAtlas {
 private current:GPUTexture;
 private currentView:GPUTextureView;
 /** The sampled geometries (slots 0..n-1) the texture's rows carry. */
 private sampledSlots=0;
 private key='';
 private atlas=new Float32Array(RIGID_BODY_CUT_ATLAS_WIDTH*4);
 constructor(private readonly device:GPUDevice){
  const made=this.make();this.current=made.texture;this.currentView=made.view;this.setBodies([]);
 }
 get texture():GPUTexture{return this.current;}
 get view():GPUTextureView{return this.currentView;}
 /** Texture rows after the cut atlas (the sampled geometries' tables). */
 get sampledRows():number{return this.current.height-1;}
 private make(){
  const count=sampledBodySlots().length,tables=count?packSampledRasterTables(count):new Float32Array(0);
  const rows=Math.ceil(tables.length/4/RIGID_BODY_CUT_ATLAS_WIDTH);
  const texture=this.device.createTexture({label:'Shared rigid surface cuts',size:[RIGID_BODY_CUT_ATLAS_WIDTH,1+rows],format:'rgba32float',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});
  if(rows){const padded=new Float32Array(rows*RIGID_BODY_CUT_ATLAS_WIDTH*4);padded.set(tables);
   this.device.queue.writeTexture({texture,origin:[0,1]},padded,{bytesPerRow:RIGID_BODY_CUT_ATLAS_WIDTH*16,rowsPerImage:rows},[RIGID_BODY_CUT_ATLAS_WIDTH,rows]);}
  this.sampledSlots=count;
  return {texture,view:texture.createView()};
 }
 setBodies(bodies:readonly (Pick<RigidBodyDescription,'cuts'> & Partial<RigidBodyDescription>)[]):boolean{
  const slots=bodies.map(b=>b.shape==='sampled-volume' ? (b.sampledVolume ? sampledBodySlot(b.sampledVolume) : (()=>{throw new Error(`Body ${b.id}: a sampled-volume body needs its sampledVolume spec`);})()) : -1);
  const key=JSON.stringify(bodies.map((b,i)=>[b.cuts,b.finish,b.shape==='cup' && rigidBodyHasFixedPose(b),b.shape==='cup'&&b.dimensions_m ? cupWallThickness_m(b.dimensions_m) : 0,slots[i]]));
  let remade=false;
  if(slots.some(slot=>slot>=this.sampledSlots)){
   const old=this.current,made=this.make();this.current=made.texture;this.currentView=made.view;old.destroy();remade=true;
   this.device.queue.writeTexture({texture:this.current},this.atlas,{bytesPerRow:RIGID_BODY_CUT_ATLAS_WIDTH*16},[RIGID_BODY_CUT_ATLAS_WIDTH,1]);
  }
  if(key===this.key)return remade;
  const data=packRigidBodyCutAtlas(bodies,GPU_RIGID_BODY_CAPACITY);
  bodies.forEach((b,i)=>{
    data[4*i+2]=b.finish ? workshopMaterials[b.finish].id : 0;
    data[4*i+3]=slots[i]!>=0 ? slots[i]! : b.shape==="cup" && b.dimensions_m ? (rigidBodyHasFixedPose(b) ? -1 : 1)*cupWallThickness_m(b.dimensions_m) : 0;
  });
  this.device.queue.writeTexture({texture:this.current},data,{bytesPerRow:RIGID_BODY_CUT_ATLAS_WIDTH*16},[RIGID_BODY_CUT_ATLAS_WIDTH,1]);this.key=key;this.atlas=data;return true;
 }
 destroy():void{this.current.destroy();}
}

/** All display paths use tag10 for rounded plates; physical tag5 remains
 * independent of the renderer's pre-existing robot tag5. */
export const ROUNDED_PLATE_RENDER_TAG=10;
/** Display tag of a sampled-volume body (physical tag 6 is the paddleboat skin's display tag). */
export const SAMPLED_VOLUME_RENDER_TAG=13;
export function rigidCutRenderWGSL(group:number,binding:number):string{return /* wgsl */`
@group(${group}) @binding(${binding}) var rigidSurfaceCuts:texture_2d<f32>;
${solidBoxCutWGSL.replaceAll('solidBoxCutDistance','rigidSurfaceBoxCutDistance')}
fn roundedPlateSurfaceDistance(p:vec3f,half:vec3f,bodyIndex:u32)->f32{
 let radius=half.y;let core=vec3f(max(0.0,half.x-radius),0.0,max(0.0,half.z-radius));let q=abs(p)-core;
 var distance=length(max(q,vec3f(0.0)))+min(max(q.x,max(q.y,q.z)),0.0)-radius;
 let header=textureLoad(rigidSurfaceCuts,vec2i(i32(bodyIndex),0),0);
 for(var j=0u;j<u32(header.y);j++){let at=i32(u32(header.x)+3u*j);
  let center=textureLoad(rigidSurfaceCuts,vec2i(at,0),0).xyz;let extent=textureLoad(rigidSurfaceCuts,vec2i(at+1,0),0).xyz;let rotation=textureLoad(rigidSurfaceCuts,vec2i(at+2,0),0);
  distance=max(distance,-rigidSurfaceBoxCutDistance(p,center,extent,rotation));
 }return distance;
}
struct RoundedPlateSurfaceHit{t:f32,normal:vec3f}
// The two cylinder walls, solid bottom, cavity floor, and annular rim are the
// same surfaces as cupDistance_m. Both roots matter for rays inside the cup.
fn cupSurfaceHit(o:vec3f,d:vec3f,r:f32,h:f32,index:u32)->RoundedPlateSurfaceHit{
 let wall=abs(textureLoad(rigidSurfaceCuts,vec2i(i32(index),0),0).w);
 let inner=r-wall;let floorY=-h+wall;var best=RoundedPlateSurfaceHit(1e20,vec3f(0,1,0));
 let a=dot(d.xz,d.xz);let b=dot(o.xz,d.xz);
 if(a>1e-12){
  for(var j=0;j<2;j++){
   let radius=select(r,inner,j==1);let low=select(-h,floorY,j==1);
   let discr=b*b-a*(dot(o.xz,o.xz)-radius*radius);
   if(discr<0.0){continue;}
   for(var k=0;k<2;k++){let root=sqrt(discr);let t=(-b+select(-root,root,k==1))/a;let p=o+t*d;
    if(t>1e-5&&t<best.t&&p.y>=low&&p.y<=h){best=RoundedPlateSurfaceHit(t,normalize(vec3f(p.x,0,p.z))*select(1.0,-1.0,j==1));}}
  }
 }
 if(abs(d.y)>1e-9){
  for(var j=0;j<3;j++){let y=select(select(-h,h,j==1),floorY,j==2);
   let t=(y-o.y)/d.y;let p=o.xz+t*d.xz;let r2=dot(p,p);
   if(t>1e-5&&t<best.t&&r2<=select(r*r,inner*inner,j==2)&&(j!=1||r2>=inner*inner)){
    best=RoundedPlateSurfaceHit(t,vec3f(0,select(1.0,-1.0,j==0),0));}}
 }
 return best;
}
fn roundedPlateSurfaceCandidate(origin:vec3f,direction:vec3f,half:vec3f,bodyIndex:u32,t:f32,normal:vec3f,best:RoundedPlateSurfaceHit)->RoundedPlateSurfaceHit{
 let epsilon=max(2e-8,max(half.x,half.z)*2e-6);
 if(t<1e-6||t>=best.t){return best;}
 // The primitive patch contributes only where it survives every local cut.
 if(abs(roundedPlateSurfaceDistance(origin+t*direction,half,bodyIndex))>epsilon){return best;}
 return RoundedPlateSurfaceHit(t,normal);
}
fn roundedPlateSurfaceRotate(q:vec4f,p:vec3f)->vec3f{return p+2.0*cross(q.xyz,cross(q.xyz,p)+q.w*p);}
fn roundedPlateSurfaceHit(origin:vec3f,direction:vec3f,half:vec3f,bodyIndex:u32)->RoundedPlateSurfaceHit{
 var best=RoundedPlateSurfaceHit(1e20,vec3f(0,1,0));
 let radius=half.y;let core=vec3f(max(0.0,half.x-radius),0.0,max(0.0,half.z-radius));let epsilon=max(2e-8,max(half.x,half.z)*2e-6);
 var low=0.0;var high=1e20;
 for(var a=0u;a<3u;a++){
  if(abs(direction[a])<1e-12){if(abs(origin[a])>half[a]){return best;}}
  else{let x=(-half[a]-origin[a])/direction[a];let y=(half[a]-origin[a])/direction[a];low=max(low,min(x,y));high=min(high,max(x,y));}
 }if(high<low){return best;}
 // The Minkowski sum of a rectangle and sphere has two planar patches,
 // four half cylinders and four quarter spheres. Enumerate both roots of
 // every curved patch, since a cut may remove its nearer intersection.
 if(abs(direction.y)>1e-12){for(var side=-1.0;side<=1.0;side+=2.0){
  let t=(side*radius-origin.y)/direction.y;let p=origin+t*direction;
  if(abs(p.x)<=core.x+epsilon&&abs(p.z)<=core.z+epsilon){best=roundedPlateSurfaceCandidate(origin,direction,half,bodyIndex,t,vec3f(0,side,0),best);}
 }}
 for(var axis=0u;axis<=2u;axis+=2u){let radial=2u-axis;
  let a=direction.y*direction.y+direction[radial]*direction[radial];if(a<1e-20){continue;}
  for(var side=-1.0;side<=1.0;side+=2.0){
   let offset=vec2f(origin.y,origin[radial]-side*core[radial]);let d=vec2f(direction.y,direction[radial]);
   let center=-dot(offset,d)/a;let closest=offset+center*d;let radiusTerm=(radius*radius-dot(closest,closest))/a;if(radiusTerm<0.0){continue;}
   let root=sqrt(max(0.0,radiusTerm));
   for(var signRoot=-1.0;signRoot<=1.0;signRoot+=2.0){let t=center+signRoot*root;let p=origin+t*direction;
    if(abs(p[axis])<=core[axis]+epsilon&&side*p[radial]>=core[radial]-epsilon){var n=vec3f(0);n.y=p.y;n[radial]=p[radial]-side*core[radial];best=roundedPlateSurfaceCandidate(origin,direction,half,bodyIndex,t,normalize(n),best);}
   }
  }
 }
 let directionSquared=dot(direction,direction);
 for(var sx=-1.0;sx<=1.0;sx+=2.0){for(var sz=-1.0;sz<=1.0;sz+=2.0){
  let sphereCenter=vec3f(sx*core.x,0,sz*core.z);let offset=origin-sphereCenter;let center=-dot(offset,direction)/directionSquared;let closest=offset+center*direction;let radiusTerm=(radius*radius-dot(closest,closest))/directionSquared;if(radiusTerm<0.0){continue;}
  let root=sqrt(max(0.0,radiusTerm));for(var signRoot=-1.0;signRoot<=1.0;signRoot+=2.0){let t=center+signRoot*root;let p=origin+t*direction;
   if(sx*p.x>=core.x-epsilon&&sz*p.z>=core.z-epsilon){best=roundedPlateSurfaceCandidate(origin,direction,half,bodyIndex,t,normalize(p-sphereCenter),best);}
  }
 }}
 // Subtraction exposes inward-facing box planes. The same finite candidates
 // and CSG classification preserve overlaps between any number of cuts.
 let header=textureLoad(rigidSurfaceCuts,vec2i(i32(bodyIndex),0),0);
 for(var j=0u;j<u32(header.y);j++){let at=i32(u32(header.x)+3u*j);
  let center=textureLoad(rigidSurfaceCuts,vec2i(at,0),0).xyz;let extent=textureLoad(rigidSurfaceCuts,vec2i(at+1,0),0).xyz;let rotation=textureLoad(rigidSurfaceCuts,vec2i(at+2,0),0);let inverse=vec4f(-rotation.xyz,rotation.w);
  let o=roundedPlateSurfaceRotate(inverse,origin-center);let d=roundedPlateSurfaceRotate(inverse,direction);
  for(var axis=0u;axis<3u;axis++){if(abs(d[axis])<1e-12){continue;}
   for(var side=-1.0;side<=1.0;side+=2.0){let t=(side*extent[axis]-o[axis])/d[axis];let p=o+t*d;
    if(all(abs(p)<=extent+vec3f(epsilon))){var n=vec3f(0);n[axis]=-side;best=roundedPlateSurfaceCandidate(origin,direction,half,bodyIndex,t,roundedPlateSurfaceRotate(rotation,n),best);}
   }
  }
 }return best;
}
// A box minus its body-local cuts (a hull minus its hold and its breaches): the six face rectangles and every cut's
// planes, each kept only where it lies on the cut solid's surface (intersectCutBox is the CPU oracle).
fn cutBoxSurfaceDistance(p:vec3f,half:vec3f,bodyIndex:u32)->f32{
 let q=abs(p)-half;var distance=length(max(q,vec3f(0.0)))+min(max(q.x,max(q.y,q.z)),0.0);
 let header=textureLoad(rigidSurfaceCuts,vec2i(i32(bodyIndex),0),0);
 for(var j=0u;j<u32(header.y);j++){let at=i32(u32(header.x)+3u*j);
  let center=textureLoad(rigidSurfaceCuts,vec2i(at,0),0).xyz;let extent=textureLoad(rigidSurfaceCuts,vec2i(at+1,0),0).xyz;let rotation=textureLoad(rigidSurfaceCuts,vec2i(at+2,0),0);
  distance=max(distance,-rigidSurfaceBoxCutDistance(p,center,extent,rotation));
 }return distance;
}
fn cutBoxSurfaceCandidate(origin:vec3f,direction:vec3f,half:vec3f,bodyIndex:u32,t:f32,normal:vec3f,best:RoundedPlateSurfaceHit)->RoundedPlateSurfaceHit{
 let epsilon=max(2e-8,max(half.x,max(half.y,half.z))*2e-6);
 if(t<1e-6||t>=best.t){return best;}
 if(abs(cutBoxSurfaceDistance(origin+t*direction,half,bodyIndex))>epsilon){return best;}
 return RoundedPlateSurfaceHit(t,normal);
}
fn cutBoxSurfaceHit(origin:vec3f,direction:vec3f,half:vec3f,bodyIndex:u32)->RoundedPlateSurfaceHit{
 var best=RoundedPlateSurfaceHit(1e20,vec3f(0,1,0));let epsilon=max(2e-8,max(half.x,max(half.y,half.z))*2e-6);
 for(var axis=0u;axis<3u;axis++){if(abs(direction[axis])<1e-12){continue;}
  for(var side=-1.0;side<=1.0;side+=2.0){let t=(side*half[axis]-origin[axis])/direction[axis];let p=origin+t*direction;
   if(all(abs(p)<=half+vec3f(epsilon))){var n=vec3f(0);n[axis]=side;best=cutBoxSurfaceCandidate(origin,direction,half,bodyIndex,t,n,best);}
  }
 }
 let header=textureLoad(rigidSurfaceCuts,vec2i(i32(bodyIndex),0),0);
 for(var j=0u;j<u32(header.y);j++){let at=i32(u32(header.x)+3u*j);
  let center=textureLoad(rigidSurfaceCuts,vec2i(at,0),0).xyz;let extent=textureLoad(rigidSurfaceCuts,vec2i(at+1,0),0).xyz;let rotation=textureLoad(rigidSurfaceCuts,vec2i(at+2,0),0);let inverse=vec4f(-rotation.xyz,rotation.w);
  let o=roundedPlateSurfaceRotate(inverse,origin-center);let d=roundedPlateSurfaceRotate(inverse,direction);
  for(var axis=0u;axis<3u;axis++){if(abs(d[axis])<1e-12){continue;}
   for(var side=-1.0;side<=1.0;side+=2.0){let t=(side*extent[axis]-o[axis])/d[axis];let p=o+t*d;
    if(all(abs(p)<=extent+vec3f(epsilon))){var n=vec3f(0);n[axis]=-side;best=cutBoxSurfaceCandidate(origin,direction,half,bodyIndex,t,roundedPlateSurfaceRotate(rotation,n),best);}
   }
  }
 }return best;
}
// A sampled-volume body (render tag 13): its geometry's asset bricks in rows
// 1.. (sampled-body-gpu.ts), the slot in the body's header w. The GPU twin of
// SampledBodyGeometry.raycast on the visible surface (surfaceRaycast), step for
// step: clipped to the asset box, empty bricks crossed in one step (to the
// brick's far face or its skip distance), occupied ones sphere traced with a
// floor of a fifth of an asset cell; the body's cuts as
// roundedPlateSurfaceDistance applies them. Two things differ from the CPU
// twin, neither changing which crossing is found:
// - a point in an empty brick reads +band (the cuts can only raise it), so it
//   can never be a crossing and the march never evaluates it: crossing a run
//   of empty bricks costs one brick-index texel per brick;
// - the crossing is refined by Illinois regula falsi on the traced field, not
//   by 30 bisections: the bracket [inside, outside] is kept throughout and the
//   refinement stops when it is narrower than a thousandth of an asset cell
//   (or two f32 ulps of t), so the hit lies within that of the field's zero.
// Visibility callers that only need "is there a hit before tMax" call
// sampledSurfaceOccludes (no refinement unless the bracket straddles a limit,
// no normal); callers that only need the distance call sampledSurfaceDistance
// (no normal). Every entry takes maxT and never marches past it.
struct SampledVolumeRaster{origin:vec3f,cell:f32,dims:vec3i,band:f32,indexBase:u32,nodeBase:u32,floorStep:f32,scale:f32,cutBase:u32,cutCount:u32}
fn sampledRasterTexel(at:u32)->vec4f{return textureLoad(rigidSurfaceCuts,vec2i(i32(at%${RIGID_BODY_CUT_ATLAS_WIDTH}u),i32(at/${RIGID_BODY_CUT_ATLAS_WIDTH}u)),0);}
fn sampledRasterVolume(bodyIndex:u32)->SampledVolumeRaster{
 let body=textureLoad(rigidSurfaceCuts,vec2i(i32(bodyIndex),0),0);
 let slot=u32(round(body.w));let at=${RIGID_BODY_CUT_ATLAS_WIDTH}u+${SAMPLED_RASTER_HEADER_TEXELS}u*slot;
 let h0=sampledRasterTexel(at);let h1=sampledRasterTexel(at+1u);let h2=sampledRasterTexel(at+2u);
 return SampledVolumeRaster(h0.xyz,h0.w,vec3i(round(h1.xyz)),h1.w,u32(round(h2.x)),u32(round(h2.y)),h2.z,h2.w,u32(body.x),u32(body.y));
}
fn sampledRasterNode(v:SampledVolumeRaster,f:u32)->f32{return sampledRasterTexel(v.nodeBase+(f>>2u))[f&3u];}
fn sampledRasterBrick(v:SampledVolumeRaster,b:vec3i)->vec2f{
 let i=u32(b.x+v.dims.x*(b.y+v.dims.y*b.z));let e=sampledRasterTexel(v.indexBase+(i>>1u));return select(e.xy,e.zw,(i&1u)==1u);
}
fn sampledRasterCuts(v:SampledVolumeRaster,p:vec3f,asset:f32)->f32{
 var distance=asset;
 for(var j=0u;j<v.cutCount;j++){let at=i32(v.cutBase+3u*j);
  let center=textureLoad(rigidSurfaceCuts,vec2i(at,0),0).xyz;let extent=textureLoad(rigidSurfaceCuts,vec2i(at+1,0),0).xyz;let rotation=textureLoad(rigidSurfaceCuts,vec2i(at+2,0),0);
  distance=max(distance,-rigidSurfaceBoxCutDistance(p,center,extent,rotation));
 }return distance;
}
// One read of the traced field at p: the brick holding p's cell (clamped to
// the grid: the march's brick), its index entry (slot, skip) and, when the
// brick is occupied, the distance with the cuts. An empty brick reports +band
// without the cuts: the march only needs to know it is no crossing.
struct SampledRasterProbe{distance:f32,slot:f32,skip:f32,brick:vec3i}
fn sampledRasterProbe(v:SampledVolumeRaster,p:vec3f)->SampledRasterProbe{
 let q=(p-v.origin)/v.cell;let n=v.dims*8;
 let b=clamp(vec3i(floor(q*0.125)),vec3i(0),v.dims-vec3i(1));let entry=sampledRasterBrick(v,b);
 if(entry.x<0.0){return SampledRasterProbe(v.band,entry.x,entry.y,b);}
 var distance=v.band;
 if(all(q>=vec3f(0.0))&&all(q<=vec3f(n))){
  let c=min(vec3i(floor(q)),n-vec3i(1));let l=c-8*b;let f=q-vec3f(c);let i=u32(entry.x)*729u+u32(l.x+9*(l.y+9*l.z));
  let c00=mix(sampledRasterNode(v,i),sampledRasterNode(v,i+1u),f.x);let c10=mix(sampledRasterNode(v,i+9u),sampledRasterNode(v,i+10u),f.x);
  let c01=mix(sampledRasterNode(v,i+81u),sampledRasterNode(v,i+82u),f.x);let c11=mix(sampledRasterNode(v,i+90u),sampledRasterNode(v,i+91u),f.x);
  distance=mix(mix(c00,c10,f.y),mix(c01,c11,f.y),f.z)*v.scale;
 }
 return SampledRasterProbe(sampledRasterCuts(v,p,distance),entry.x,entry.y,b);
}
fn sampledRasterDistance(v:SampledVolumeRaster,p:vec3f)->f32{
 let probe=sampledRasterProbe(v,p);return select(probe.distance,sampledRasterCuts(v,p,v.band),probe.slot<0.0);
}
fn sampledRasterNormal(v:SampledVolumeRaster,p:vec3f)->vec3f{
 let e=0.25*v.cell;
 let g=vec3f(sampledRasterDistance(v,p+vec3f(e,0,0))-sampledRasterDistance(v,p-vec3f(e,0,0)),
  sampledRasterDistance(v,p+vec3f(0,e,0))-sampledRasterDistance(v,p-vec3f(0,e,0)),
  sampledRasterDistance(v,p+vec3f(0,0,e))-sampledRasterDistance(v,p-vec3f(0,0,e)));
 let l=length(g);return select(vec3f(0,1,0),g/l,l>0.0);
}
const SAMPLED_RASTER_MAX_STEPS:u32=2048u;
const SAMPLED_RASTER_REFINE_STEPS:u32=24u;
// The first crossing along a ray: state 0 none before maxT, 1 the ray starts
// inside (at a), 2 the field changes sign in (a,c] with fa>0>=fc.
struct SampledRasterSpan{state:u32,a:f32,c:f32,fa:f32,fc:f32}
fn sampledRasterMarch(v:SampledVolumeRaster,o:vec3f,d:vec3f,maxT:f32)->SampledRasterSpan{
 let miss=SampledRasterSpan(0u,0.0,0.0,0.0,0.0);
 let E=v.cell;let B=8.0*E;let lo=v.origin;let hi=lo+vec3f(v.dims*8)*E;
 var t0=0.0;var t1=maxT;
 for(var a=0u;a<3u;a++){
  if(abs(d[a])<1e-15){if(o[a]<lo[a]||o[a]>hi[a]){return miss;}continue;}
  let ta=(lo[a]-o[a])/d[a];let tb=(hi[a]-o[a])/d[a];t0=max(t0,min(ta,tb));t1=min(t1,max(ta,tb));
 }
 if(!(t0<=t1)){return miss;}
 var t=t0;var here=sampledRasterProbe(v,o+d*t);
 if(here.slot>=0.0&&here.distance<=0.0){return SampledRasterSpan(1u,t,t,here.distance,here.distance);}
 for(var iteration=0u;iteration<SAMPLED_RASTER_MAX_STEPS&&t<t1;iteration++){
  var next=0.0;
  if(here.slot<0.0){
   var leave=1e30;
   for(var a=0u;a<3u;a++){if(abs(d[a])>=1e-15){leave=min(leave,(lo[a]+(f32(here.brick[a])+select(0.0,1.0,d[a]>0.0))*B-o[a])/d[a]);}}
   // The step past the brick face is at least two f32 ulps of t: at camera distances (a few metres) a thousandth-cell
   // nudge rounds away, and a face that rounding puts behind the point would then hold the march until its step cap
   // (a capped march reports a miss, even when the body is there).
   next=max(leave,t+here.skip)+max(1e-4*E,2.4e-7*abs(t));
  }else{next=t+max(0.8*here.distance,v.floorStep);}
  next=min(t1,next);
  let ahead=sampledRasterProbe(v,o+d*next);
  if(ahead.slot>=0.0&&ahead.distance<=0.0){
   // A bracket opened from an empty brick: its outside end reads +band with the cuts.
   let fa=select(here.distance,sampledRasterCuts(v,o+d*t,v.band),here.slot<0.0);
   return SampledRasterSpan(2u,t,next,fa,ahead.distance);
  }
  if(next>=t1){break;}
  t=next;here=ahead;
 }
 return miss;
}
// The bracketed crossing to within max(a thousandth of an asset cell, two f32
// ulps of t): Illinois regula falsi keeps an inside end c (field <= 0) and an
// outside end a, and returns c, as the CPU twin's bisection does; a secant
// point that rounds onto an end is replaced by the midpoint, so every step narrows.
fn sampledRasterRefine(v:SampledVolumeRaster,o:vec3f,d:vec3f,span:SampledRasterSpan)->f32{
 if(span.state!=2u){return span.a;}
 var a=span.a;var c=span.c;var fa=span.fa;var fc=span.fc;var side=0;
 let tolerance=max(1e-3*v.cell,2.4e-7*abs(c));
 for(var i=0u;i<SAMPLED_RASTER_REFINE_STEPS&&c-a>tolerance&&fc<0.0;i++){
  var m=a+(c-a)*(fa/(fa-fc));if(!(m>a&&m<c)){m=0.5*(a+c);}let fm=sampledRasterDistance(v,o+d*m);
  if(fm<=0.0){c=m;fc=fm;if(side<0){fa*=0.5;}side=-1;}else{a=m;fa=fm;if(side>0){fc*=0.5;}side=1;}
 }
 return c;
}
fn sampledSurfaceHit(o:vec3f,d:vec3f,bodyIndex:u32,maxT:f32)->RoundedPlateSurfaceHit{
 let v=sampledRasterVolume(bodyIndex);let span=sampledRasterMarch(v,o,d,maxT);
 if(span.state==0u){return RoundedPlateSurfaceHit(1e20,vec3f(0,1,0));}
 let t=sampledRasterRefine(v,o,d,span);return RoundedPlateSurfaceHit(t,sampledRasterNormal(v,o+d*t));
}
/** The hit distance alone (1e20 for none before maxT): sampledSurfaceHit without the normal. */
fn sampledSurfaceDistance(o:vec3f,d:vec3f,bodyIndex:u32,maxT:f32)->f32{
 let v=sampledRasterVolume(bodyIndex);let span=sampledRasterMarch(v,o,d,maxT);
 if(span.state==0u){return 1e20;}return sampledRasterRefine(v,o,d,span);
}
/** Whether sampledSurfaceHit's distance t has tMin<t<tMax: refined only when the first crossing's bracket straddles a limit. */
fn sampledSurfaceOccludes(o:vec3f,d:vec3f,bodyIndex:u32,tMin:f32,tMax:f32)->bool{
 let v=sampledRasterVolume(bodyIndex);let span=sampledRasterMarch(v,o,d,tMax);
 if(span.state==0u){return false;}
 if(span.state==1u){return span.a>tMin&&span.a<tMax;}
 if(span.a>=tMin&&span.c<tMax){return true;}
 let t=sampledRasterRefine(v,o,d,span);return t>tMin&&t<tMax;
}
/**
 * Whether the segment o+d*t, lo<=t<=hi, may touch an occupied brick: every brick in the padded box of its end points is
 * read from the index (at most 64; a larger box answers true). False proves that sampledSurfaceHit's distance, for any
 * maxT, is not in [lo,hi]: the march reports a hit only at a point whose distance is <= 0, an empty brick reads +band
 * and the cuts only raise the distance, so the reported point lies in an occupied brick.
 */
fn sampledRasterSegmentMayHit(o:vec3f,d:vec3f,bodyIndex:u32,lo:f32,hi:f32)->bool{
 let v=sampledRasterVolume(bodyIndex);let s=1.0/(8.0*v.cell);let a=(o+d*lo-v.origin)*s;let b=(o+d*hi-v.origin)*s;
 let low=clamp(vec3i(floor(min(a,b)-vec3f(1e-3))),vec3i(0),v.dims-vec3i(1));let high=clamp(vec3i(floor(max(a,b)+vec3f(1e-3))),vec3i(0),v.dims-vec3i(1));
 let n=high-low+vec3i(1);if(n.x*n.y*n.z>64){return true;}
 for(var z=low.z;z<=high.z;z++){for(var y=low.y;y<=high.y;y++){for(var x=low.x;x<=high.x;x++){if(sampledRasterBrick(v,vec3i(x,y,z)).x>=0.0){return true;}}}}
 return false;
}
fn rigidSurfaceCutCount(bodyIndex:u32)->u32{return u32(textureLoad(rigidSurfaceCuts,vec2i(i32(bodyIndex),0),0).y);}
// A sphere is the rounded plate with no core (the rectangle shrinks to its
// centre), so a sphere with local cuts takes the same exact patches and cut
// planes. An uncut sphere keeps its own closed form.
fn cutSphereSurfaceHit(origin:vec3f,direction:vec3f,radius:f32,bodyIndex:u32)->RoundedPlateSurfaceHit{return roundedPlateSurfaceHit(origin,direction,vec3f(radius),bodyIndex);}
`;}
