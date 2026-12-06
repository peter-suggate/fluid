/** Equal non-air corners have an unambiguous material. Keep the accumulated
 * distance and normal arithmetic identical to the general election path. */
export const meshVolumeUniformMaterialWGSL = /* wgsl */ `if(ids[0]!=0u&&${Array.from({length:7},(_,i)=>`ids[${i+1}]==ids[0]`).join("&&")}){
    result.material=ids[0];result.distance=value;if(dot(normal,normal)>1e-12){result.normal=normalize(normal);}return result;
  }`;

/** Sampler shared by every host of the field-program arena. Pointers within a
 * volume are relative to its header, so the same image works in both arenas.
 * Marching uses the scalar entry point; only an accepted surface decodes PBR. */
/** The flag {@link MESH_VOLUME_BLOCK_MINIMA} (asset-library) as WGSL reads it: kept literal here so the sampler module
 * stays free of the library's loaders. A test pins the two together. */
const MESH_VOLUME_BLOCK_MINIMA_WGSL = 0x8000_0000;
/** The most blocks a region bound reads before it gives up: a DMC tile spans one to eight. */
const MESH_VOLUME_LOWER_BLOCKS = 27;

export function meshVolumeWGSL(name: string, load: string, cacheDistance = false): string {
  const sampler = (distanceOnly: boolean) => /* wgsl */ `
fn ${distanceOnly ? `${name}Distance` : name}(base:u32,p:vec3f)->${distanceOnly ? "f32" : `${name}Value`}{
  let origin=vec3f(bitcast<f32>(${load}(base)),bitcast<f32>(${load}(base+1u)),bitcast<f32>(${load}(base+2u)));
  let h=bitcast<f32>(${load}(base+3u));
  let dims=vec3u(${load}(base+4u),${load}(base+5u),${load}(base+6u));
  let band=bitcast<f32>(${load}(base+7u));
  ${distanceOnly ? "" : `var result=${name}Value(band,vec3f(0,1,0),0u);`}
  let q=(p-origin)/h;
  if(any(q<vec3f(0))||any(q>vec3f(dims))){${distanceOnly ? "return" : "result.distance="} max(band,length(max(max(origin-p,p-(origin+vec3f(dims)*h)),vec3f(0))));${distanceOnly ? "" : "return result;"}}
  let cell=min(vec3u(floor(q)),dims-vec3u(1));let b=cell>>vec3u(3);
  let bd=vec3u(${load}(base+8u),${load}(base+9u),${load}(base+10u));
  let directory=base+16u+2u*(b.x+bd.x*(b.y+bd.y*b.z));
  let relative=${load}(directory);
  if(relative==0u){${distanceOnly ? "return" : "result.distance="} bitcast<f32>(${load}(directory+1u));${distanceOnly ? "" : "return result;"}}
  ${distanceOnly && cacheDistance ? `let reuse=${name}DistanceHeld&&${name}DistanceBase==base&&all(${name}DistanceCell==cell);` : ""}
  let c=cell&vec3u(7);let f=q-vec3f(cell);var value=0.0;${distanceOnly ? "" : "var normal=vec3f(0);var ids:array<u32,8>;var votes:array<f32,8>;"}
  for(var i=0u;i<8u;i++){
    let corner=vec3u(i&1u,(i>>1u)&1u,i>>2u);let n=c+corner;
    let at=base+relative+2u*(n.x+9u*(n.y+9u*n.z));
    ${distanceOnly && cacheDistance ? `var d=0.;if(reuse){d=${name}DistanceCorners[i];}else{d=bitcast<f32>(${load}(at));${name}DistanceCorners[i]=d;}` : `let d=bitcast<f32>(${load}(at));`}${distanceOnly ? "" : `let identity=${load}(at+1u);let m=identity>>16u;`}
    let weights=select(vec3f(1)-f,f,corner!=vec3u(0));let w=weights.x*weights.y*weights.z;
    value+=w*d;
    ${distanceOnly ? "" : `ids[i]=m;votes[i]=w;
    if(m!=0u){normal+=w*${name}Normal(identity);}`}
  }
  ${distanceOnly && cacheDistance ? `${name}DistanceHeld=true;${name}DistanceBase=base;${name}DistanceCell=cell;` : ""}
  ${distanceOnly ? "return value;" : `${meshVolumeUniformMaterialWGSL}var best=-1.0;
  // Constant indices avoid dynamic local-array access in material election.
  // Preserve the original corner order, addition order and first-wins ties.
  ${Array.from({ length: 8 }, (_, i) => `
  if(ids[${i}]!=0u){
    var vote=0.0;
    ${Array.from({ length: 8 }, (_, j) => `if(ids[${j}]==ids[${i}]){vote+=votes[${j}];}`).join("\n    ")}
    if(vote>best){best=vote;result.material=ids[${i}];}
  }`).join("\n")}
  result.distance=value;if(dot(normal,normal)>1e-12){result.normal=normalize(normal);}return result;`}
}
`;
  return /* wgsl */ `
struct ${name}Value { distance:f32, normal:vec3f, material:u32 }
${cacheDistance ? `// Consecutive finite-difference probes usually share one trilinear cell.
// Cache only its immutable scalar corners; recompute weights for each point.
var<private> ${name}DistanceHeld:bool;
var<private> ${name}DistanceBase:u32;
var<private> ${name}DistanceCell:vec3u;
var<private> ${name}DistanceCorners:array<f32,8>;` : ""}
fn ${name}Normal(word:u32)->vec3f{
  let p=vec2f(f32(word&255u),f32((word>>8u)&255u))/255.0*2.0-1.0;
  var n=vec3f(p,1.0-abs(p.x)-abs(p.y));
  if(n.z<0.0){n=vec3f((1.0-abs(p.yx))*select(vec2f(-1),vec2f(1),p>=vec2f(0)),n.z);}
  return normalize(n);
}
${sampler(true)}
${sampler(false)}
// No point of the local box lo..hi samples below this, or -1e20 when the image
// carries no block minima or the box spans too many blocks to read. Outside the
// volume the scalar sampler answers at least the band; a stored block's
// trilinear values are convex combinations of its samples, so its smallest one
// bounds them; an absent block is its constant.
fn ${name}Lower(base:u32,lo:vec3f,hi:vec3f)->f32{
  if((${load}(base+11u)&${MESH_VOLUME_BLOCK_MINIMA_WGSL}u)==0u){return -1e20;}
  let origin=vec3f(bitcast<f32>(${load}(base)),bitcast<f32>(${load}(base+1u)),bitcast<f32>(${load}(base+2u)));
  let h=bitcast<f32>(${load}(base+3u));
  let dims=vec3u(${load}(base+4u),${load}(base+5u),${load}(base+6u));
  let band=bitcast<f32>(${load}(base+7u));
  // The sampler tests a point against its box in cells; a thousandth of a cell
  // of slack keeps rounding on that face from calling a sampled point exterior here.
  let upper=origin+vec3f(dims)*h;let slack=vec3f(1e-3*h);
  if(any(hi<origin)||any(lo>upper+slack)){return max(band,length(max(max(origin-hi,lo-upper),vec3f(0))));}
  var low=select(1e20,band,any(lo<origin+slack)||any(hi>upper-slack));
  let first=min(vec3u(max(floor((lo-origin)/h),vec3f(0))),dims-vec3u(1))>>vec3u(3);
  let last=min(vec3u(max(floor((hi-origin)/h),vec3f(0))),dims-vec3u(1))>>vec3u(3);
  let span=last-first+vec3u(1);
  if(span.x*span.y*span.z>${MESH_VOLUME_LOWER_BLOCKS}u){return -1e20;}
  let bd=vec3u(${load}(base+8u),${load}(base+9u),${load}(base+10u));
  for(var z=first.z;z<=last.z;z++){for(var y=first.y;y<=last.y;y++){for(var x=first.x;x<=last.x;x++){
    low=min(low,bitcast<f32>(${load}(base+17u+2u*(x+bd.x*(y+bd.y*z)))));
  }}}
  // Room for the sampler's own rounding: its weights and sums carry a few ulps
  // of the block's largest sample, which a band and two block widths bound.
  return low-1e-5*(abs(low)+band+16.*h);
}
`;
}
