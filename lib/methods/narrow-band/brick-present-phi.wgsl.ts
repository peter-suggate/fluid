/**
 * A brick presentation vertex's φ (metres), from the sparse presentation (lane P2, 2026-12-01; brick-present.ts). The
 * presentation keeps no lattice-sized vertex texture: each vertex brick b (vertices 8b .. 8b + 7) has a table word,
 * and only the bricks whose presented values are not a plain read of the pools hold an h block (512 floats):
 * - FAR: every vertex far_m (no held brick, or every vertex air).
 * - C: a held brick no F slot holds, off the surface and off the vertex-row shell: q is the tier authority's trilinear
 *   of its 4h candidate tile's C corners (presentStaged, nbVertexPhi's walk term for term), p = q h, far past air.
 * - F: a held brick an F slot holds, off the surface: q is its PHI word, p = q h, far past air.
 * - BLOCK: the slot's 512 presented values (the coarse surface's tricubic blend, the vertex-row shell, a brick under
 *   presentVertices' general walk).
 * brickPhiAt(v) is the texel vertexPhi held until then, bit for bit (brick-present.test.ts densifies it every copy).
 * Reach: C's walk (a candidate search and a trilinear over the directory) inlined at a consumer's load sites costs its
 * hot kernels their occupancy (the water classify 2.0 -> 8.0 ms and polygonise 7.6 -> 16.6 ms on the 4x lake, though
 * C is rarely read there). So every copy ends with presentReach: each brick in the 27 about a listed surface block
 * (surfaceBlocks, the water's whole reach: cubes, the normal stencil, the contact refine) that is C becomes a BLOCK
 * holding C's values (marked REACH; the next copy that walks it keeps it a block if it is still marked). A reach
 * consumer (brickPhiWGSL reach) reads FAR, F and BLOCK only; a C word there is a broken contract and reads NaN.
 * C and F read the pools as they stand: the solver presents after every step, so between a copy and the next step
 * they hold the words the copy read.
 *
 * The layout reaches the module as runtime words (BrickPhiParams, brickPhiParams in brick-present.ts), so a consumer
 * compiled once (the water pipeline, the grid overlay) reads any engine's pools.
 */

/** The store's first words (BrickPhiParams, brickPhiParams in brick-present.ts): 0-3 far_m, h_m, NB_PHI_AIR_C,
 * NB_PHI_FAR (f32 bits); 4-7 the vertex bricks an axis, FLAT's first directory word; 8-11 the presented cells, the
 * PAGE directory's first word; 12-15 the lattice, CMASK's first directory word; 16-19 FLAT's window masks, its y
 * shift; 20-23 FLAT's z shift, the slot stride, the F PHI channel's first word, SEAM; 24-27 the page window masks,
 * NONE; 28-31 the page y and z shifts, the C PHI channel's first word, the blocks' first word. The table follows at
 * word 32 (a word a vertex brick), then the blocks. */
export const BRICK_PHI_PARAM_WORDS = 32;
/** A table word: the kind in bits 30-31, a BLOCK's slot in bits 0-28, bit 29 REACH (presentReach marked the block). */
export const BRICK_PHI_KIND = { FAR: 0, C: 1, F: 2, BLOCK: 3 } as const;
export const BRICK_PHI_SLOT_MASK = 0x1fffffff;
export const BRICK_PHI_REACH = 0x20000000;

/** Names: the store (array<u32>: params, table, blocks), the directory and the phi pool (array<u32>). The functions
 * are bp*-prefixed, brickPhiAt the entry. One store binding, so a consumer adds three storage buffers.
 * - params: a uniform array<vec4u, 8> holding the store's first 32 words (BrickPresentation.phiParams), read in place of
 *   the store's: a kernel that writes storage cannot keep the store's layout words across its stores, a uniform's it can.
 * - reach: brickPhiAt without C's walk (a consumer inside presentReach's reach); a C word reads NaN.
 * - coarse: bpCoarse and brickPhiC alone (presentReach's own: its store is atomic), params required. */
export const brickPhiWGSL = (n: { store?: string; dir: string; pool: string; params?: string; reach?: boolean; coarse?: boolean }) => {
  if (n.coarse ? !n.params || n.reach : !n.store) throw new Error("brickPhiWGSL: the coarse walk alone reads uniform params; brickPhiAt reads a store");
  return `
fn bpU(i:u32)->u32{return ${n.params ? `${n.params}[i>>2u][i&3u]` : `${n.store}[i]`};}
fn bpU3(i:u32)->vec3u{return vec3u(bpU(i),bpU(i+1u),bpU(i+2u));}
fn bpLocal(c:vec3i)->u32{return u32((c.x&7)|((c.y&7)<<3u)|((c.z&7)<<6u));}
fn bpCSlotOfPage(p:vec3i)->u32{
  let q=vec3u(p)&bpU3(24u);let w=${n.dir}[bpU(11u)+(q.x|(q.y<<bpU(28u))|(q.z<<bpU(29u)))];
  return select(bpU(27u),w,w<bpU(23u));
}
// nbVertexRead4's candidate: a lattice tile of a resident page, 4h-owned (its CMASK bit clear).
fn bpCandidate(t:vec3i)->bool{
  if(any(t<vec3i(0))||any(4*t>=vec3i(bpU3(12u)))){return false;}
  let cs=bpCSlotOfPage(t>>vec3u(3u));if(cs==bpU(27u)){return false;}
  let i=bpLocal(t);return ((${n.dir}[bpU(15u)+16u*cs+(i>>5u)]>>(i&31u))&1u)==0u;
}
// nbCVertex: far outside the lattice, C air where no page holds the corner.
fn bpCVertex(T:vec3i)->f32{
  if(any(T<vec3i(0))||any(4*T>vec3i(bpU3(12u)))){return bitcast<f32>(bpU(3u));}
  let cs=bpCSlotOfPage(T>>vec3u(3u));if(cs==bpU(27u)){return bitcast<f32>(bpU(2u));}
  return bitcast<f32>(${n.pool}[bpU(30u)+bpU(21u)*cs+bpLocal(T)]);
}
// presentStaged's value: the first candidate about v, then its trilinear in the same order of terms.
fn bpCoarse(v:vec3i)->f32{
  let tA=v>>vec3u(2u);let inside=(v-4*tA)!=vec3i(0);var T=vec3i(-1);
  for(var k=0u;k<8u;k++){
    let corner=vec3u(k&1u,(k>>1u)&1u,k>>2u);
    if(any(inside&(corner==vec3u(0u)))){continue;}
    let t=tA+vec3i(corner)-vec3i(1);
    if(bpCandidate(t)){T=t;break;}
  }
  if(T.x<0){return bitcast<f32>(bpU(2u));}
  let o=4*T;let t=vec3f(v-o)/4.0;var values:array<f32,8>;
  for(var k=0u;k<8u;k++){
    let corner=vec3u(k&1u,(k>>1u)&1u,k>>2u);let w=select(vec3f(1)-t,t,corner!=vec3u(0));let weight=w.x*w.y*w.z;
    if(weight>0.0){values[k]=weight*bpCVertex(T+vec3i(corner));}
  }
  return ((values[0]+values[5])+(values[1]+values[4]))+((values[2]+values[7])+(values[3]+values[6]));
}
// A q's presented φ (metres): far_m past air.
fn bpPresented(q:f32)->f32{var p=bitcast<f32>(bpU(0u));if(q<bitcast<f32>(bpU(2u))){p=q*bitcast<f32>(bpU(1u));}return p;}
${n.coarse ? `// A C brick's presented φ at vertex v (brickPhiAt's C kind).
fn brickPhiC(v:vec3i)->f32{return bpPresented(bpCoarse(v));}` : `// The presented φ (metres) at vertex v (0 .. cells an axis; far_m elsewhere).
fn brickPhiAt(v:vec3i)->f32{
  let far=bitcast<f32>(bpU(0u));
  if(any(v<vec3i(0))||any(v>vec3i(bpU3(8u)))){return far;}
  let b=vec3u(v>>vec3u(3u));let pv=bpU3(4u);let w=${n.store}[32u+b.x+pv.x*(b.y+pv.y*b.z)];let kind=w>>30u;
  if(kind==${BRICK_PHI_KIND.BLOCK}u){return bitcast<f32>(${n.store}[bpU(31u)+512u*(w&${BRICK_PHI_SLOT_MASK}u)+bpLocal(v)]);}
  if(kind==${BRICK_PHI_KIND.FAR}u){return far;}
  var q=bitcast<f32>(bpU(2u));
  if(kind==${BRICK_PHI_KIND.F}u){
    let f=b&bpU3(16u);let s=${n.dir}[bpU(7u)+(f.x|(f.y<<bpU(19u))|(f.z<<bpU(20u)))];
    if(s<bpU(23u)){q=bitcast<f32>(${n.pool}[bpU(22u)+bpU(21u)*s+bpLocal(v)]);}
  }else{${n.reach ? "return bitcast<f32>(bpU(0u)|0x7fc00000u);" : "q=bpCoarse(v);"}}
  return bpPresented(q);
}`}`;
};
