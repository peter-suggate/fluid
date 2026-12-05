import asset from "./imported-assets/rubber-duck.generated.json";
import type { RigidBodyDescription } from "./model";

/** Duck Net's ducks (tools/blender/duck_net.py): a glossy rubber duck (shape 11) and the same duck in stone (shape 12),
 * drawn analytically from Blender-authored ellipsoids inside the body's box. The body stays a Box3D box: these change
 * neither its collision shape nor its displaced volume. */
export const RUBBER_DUCK_RENDER_SHAPE = 11;
export const ROCK_DUCK_RENDER_SHAPE = 12;
export const DUCK_APPEARANCES = ["rubber-duck", "rock-duck"] as const;

export function rubberDuckSkin(body: RigidBodyDescription) {
  const shape = body.appearance === "rubber-duck" ? RUBBER_DUCK_RENDER_SHAPE : body.appearance === "rock-duck" ? ROCK_DUCK_RENDER_SHAPE : 0;
  if (!shape) return undefined;
  // The parts are authored in the default duck box; a duck body of another size scales them (render half extents).
  const d = body.dimensions_m, half: [number, number, number] = [d.x / 2, d.y / 2, d.z / 2];
  return { shape, half, radius: Math.hypot(...half) };
}

const vec = (values: readonly number[]) => `vec${values.length}f(${values.map(v => v.toFixed(8)).join(",")})`;
/** Parts whose colour is the vinyl's (stone on a rock duck); the beak and eyes keep theirs. */
const SHELL = new Set(["body", "tail", "breast", "head", "wing left", "wing right"]);
/** The ellipsoids in body-local metres, scaled from the authored box to the body's (`half`). The bounding sphere test
 * keeps unrelated primary and shadow rays cheap. */
export const rubberDuckShaderLibrary = /* wgsl */ `
struct DuckPart { center:vec3f, half:vec3f, rotation:vec4f, color:vec4f }
struct DuckHit { t:f32, normal:vec3f }
const DUCK_ROUGHNESS:f32=${asset.roughness};
const ROCK_DUCK_ROUGHNESS:f32=0.7;
const DUCK_AUTHORED_HALF=${vec(asset.extent)};
const DUCK_STONE=${vec(asset.stone)};
const DUCK_PARTS=array<DuckPart,${asset.parts.length}>(${asset.parts.map(p => `DuckPart(${vec(p.p)},${vec(p.d)},${vec(p.q)},${vec([...p.color, SHELL.has(p.name) ? 1 : 0])})`).join(",")});
fn duckRotate(q:vec4f,p:vec3f)->vec3f {return p+2.0*cross(q.yzw,cross(q.yzw,p)+q.x*p);}
fn duckHit(origin:vec3f,direction:vec3f,half:vec3f)->DuckHit {
 var best=DuckHit(1e20,vec3f(0,1,0));
 // In the authored box's units: scale the ray, then return t along the unscaled ray and the normal back.
 let s=half/DUCK_AUTHORED_HALF;let o=origin/s;let dd=direction/s;
 let projected=dot(-o,dd)/dot(dd,dd);let closest=o+dd*max(0.0,projected);
 if(dot(closest,closest)>${(Math.hypot(...asset.extent) ** 2).toFixed(8)}){return best;}
 for(var i=0u;i<${asset.parts.length}u;i++){
  let p=DUCK_PARTS[i];let inverse=vec4f(p.rotation.x,-p.rotation.yzw);
  let ro=duckRotate(inverse,o-p.center);let rd=duckRotate(inverse,dd);
  let a=ro/p.half;let b=rd/p.half;let aa=dot(b,b);let ab=dot(a,b);let discriminant=ab*ab-aa*(dot(a,a)-1.0);
  if(discriminant<0.0){continue;}let root=sqrt(discriminant);var t=(-ab-root)/aa;if(t<=1e-6){t=(-ab+root)/aa;}
  if(t>1e-6&&t<best.t){best=DuckHit(t,normalize(duckRotate(p.rotation,(ro+rd*t)/(p.half*p.half))/s));}
 }return best;
}
fn duckColor(position:vec3f,half:vec3f,shape:i32)->vec3f {
 let o=position/(half/DUCK_AUTHORED_HALF);
 var best=1e20;var color=DUCK_PARTS[0].color;
 for(var i=0u;i<${asset.parts.length}u;i++){
  let p=DUCK_PARTS[i];let local=duckRotate(vec4f(p.rotation.x,-p.rotation.yzw),o-p.center);
  let distance=abs(length(local/p.half)-1.0)*min(p.half.x,min(p.half.y,p.half.z));
  if(distance<best){best=distance;color=p.color;}
 }
 return select(color.xyz,DUCK_STONE,shape==${ROCK_DUCK_RENDER_SHAPE}&&color.w>0.5);
}
fn duckRoughness(shape:i32)->f32 {return select(DUCK_ROUGHNESS,ROCK_DUCK_ROUGHNESS,shape==${ROCK_DUCK_RENDER_SHAPE});}
`;
