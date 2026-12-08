/**
 * The particle skin (brick-detail-skin.ts): the parent's thin liquid drawn from its own particles at h / 4, on the
 * 4h tiles where its level set draws nothing for liquid the particles hold, with no fine simulation. Presentation
 * side: five dispatches after the parent's presentation copy (its vertexPhi, the field the parent's mesh contours),
 * one pass, on the parent's layout.
 *
 * - skClear: last frame's on tiles off (its keys' bits), the counters reset, this frame's parent step taken (the set's
 *   STEP word: the steps the parent completed).
 * - skThin: a workgroup a parent F brick. The thin trigger (brick-detail-alloc.wgsl.ts's, on the drawn φ): over the
 *   h cells that hold records, the particles' volume (n / 8 cells, eight records a cell) less the drawn level set's
 *   (clamp(1/2 − φ̄, 0, 1), φ̄ the cell's eight presented vertices' mean in h), counted where it is
 *   DETAIL_THIN_SHARE of the particles' or more; its mean over τ = DETAIL_HEAT_TAU (an exponential average, the
 *   steps a tile is not listed count 0); a tile whose mean is DETAIL_THIN_MIN cells or more (a tile on last frame:
 *   down to 2^(−DETAIL_HOLD_BINS / 4) of it) is thin. The same sum over its surface cells alone (a presented vertex
 *   in air) this frame is kept beside the mean, for its neighbours' claim (SKIN_CLAIM_CELLS: a resolved surface's
 *   sums to its sampling deficit and claims nothing). A resolved surface sums to its sampling noise and is never
 *   thin; a stream or sheet thinner than a cell is (its vertices straddle it, all air or nearly).
 * - skMark: a thread a thin tile: it and its neighbours (26) whose surface cells hold undrawn liquid this frame, net,
 *   on, so the skin carries a thin feature into the tiles where it meets the parent's drawn surface (a stream's notch
 *   and its landing in a pool); and a neighbour that the skin's surface crossed into last frame where the parent's is
 *   air (skMesh's continuation mark), so a feature the parent's level set lost carries on whole across the tiles.
 *   At most the budget's tiles (past it: counted, left off, so the parent's mesh draws them).
 * - skField: a workgroup an on tile. The tile's φ at h / 4 on its vertices and a vertex apron (−1 .. 4·4 + 1): the
 *   Zhu–Bridson surface of the undrawn particles (records outside the drawn liquid, φ > 0 at the record),
 *   φ = |x − x̄| − r (x̄ the kernel-weighted mean of their smoothed centres, SKIN_SMOOTH; k(s) = (1 − s²)³, r a
 *   record's sphere of its volume h³ / 8), each record's kernel anisotropic (Yu–Turk's: an ellipsoid of its
 *   neighbours' spread within SKIN_RADIUS, SKIN_ANISO_*). SK_NOZB where no kernel reaches. Then the tile's offset δ
 *   (SKIN_OFFSET_MAX): the level φ = δ whose volume over the tile's own fine cubes, outside the parent's liquid, is
 *   the tile's share of the records' (SKIN_MASS_HALF), kept with that share in the tile's record.
 * - skMesh unites them: min(φ_zb − δ̄, φ_parent), δ̄ the 3³ tiles' offsets blended by their shares, φ_parent
 *   trilinear on the parent's presented vertices. Where no particle is undrawn it is the parent's φ alone, so a
 *   resolved surface keeps its shape; on an h edge the parent's φ is linear, as its mesh takes it, so the two meshes
 *   meet at a face's crossings.
 *   The tile's particles are gathered once (the apron's cells' runs, SKIN_LIST of them; past it counted, dropped;
 *   a cell whose eight presented vertices are all liquid reads none), filed by cell, each record's kernel taken once;
 *   a lane takes a 2 × 2 × 2 block of vertices, summing only the occupied cells within a kernel's reach of it, each
 *   record's terms shared by the block's eight; the parent's vertices under the tile are staged once.
 * - skMesh: a workgroup an on tile (its united field staged): marching cubes of the tile's field at h / 4 (its 16³ cubes, and the cubes one
 *   past the container's capped faces that it owns), in the water's SurfaceVertex layout, into a pool the water
 *   draws in place of the parent's mesh on the on tiles (the clip by the ON plane). The mesh contract is the parent's
 *   and the detail engine's (brick-detail-surface.ts): side walls and lid capped (air past them), the floor open, and
 *   a static solid or body inside wrapped by the field alone, as the parent's level set wraps it (its source has no
 *   solid contour, so neither mesh has contact faces, w 2: the composite verifies a contact by the opaque surface
 *   behind a face, verifiedWaterSolidContact).
 *
 * Every store is the budget's or the parent's pools' (the trigger's mean is a C slot's tiles', tagged with the tile),
 * but the ON plane (a bit a container 4h tile, the renderer's clip). A frame with no thin tile costs skClear,
 * skThin (∝ the parent's F bricks) and three early-exit dispatches: 0.09 ms on the teaser (2026-11-29, M1 Max GPU
 * timestamps). The awning (its three weir streams, the bowls' spill and the canopy's rain splashes, 140–185 on
 * tiles): 1.1–1.3 ms, skField 3.2–3.3 µs a tile, skMesh 3.0–3.5 (2026-11-29; the isotropic kernel a vertex a lane was
 * 5.1–5.6 µs a tile). The surface cells' claim (SKIN_CLAIM_CELLS, 2026-12-01): 86–119 on tiles at steps 120 and 300,
 * 0.85–1.22 ms (least of the repeats; 1.00–1.27 at 122–179 on tiles under the claim before), the GPU 91 % busy with
 * the app, two alternating rounds.
 */
import { brickPhiWGSL } from "./brick-present-phi.wgsl";
import { BrickLayout, brickAbiWGSL, foldArgs, resolveBox } from "./brick-abi";
import { NBF_PARTICLE_STRUCT_APIC, NBF_PARTICLE_STRUCT_FLIP } from "./particles-formulas.wgsl";
import { marchingCubesLookupWGSL } from "../../core/marching-cubes-lookup.wgsl";
import { DETAIL_HEAT_TAU, DETAIL_HOLD_BINS, DETAIL_THIN_MIN, DETAIL_THIN_RECORDS, DETAIL_THIN_SHARE } from "./brick-detail-alloc.wgsl";

/** Fine vertices a parent cell an axis: the skin is drawn at h / 4. */
export const SKIN_FACTOR = 4;
/** The Zhu–Bridson kernel's radius (h). 2026-11-29 go/no-go on monsoon-market-awning (fluid-scratch/lod/skin-proto.mts):
 * at 1 h the weir streams drew as columns of lumps; at 2 h smooth, and the skin's volume past the parent's 87–97 % of
 * the undrawn records' (130 of 134 h³ at t = 5, 86 of 99 at t = 1.17). */
export const SKIN_RADIUS = 2;
/** The anisotropic kernel (Yu–Turk's, a record's): its neighbours' spread within SKIN_RADIUS, the least axes lifted by
 * 1 / SKIN_ANISO_RATIO² of its most (its radii at most √(1 + ratio²) apart), scaled to a SKIN_ANISO_RADIUS sphere's
 * volume. An isotropic 2 h kernel draws a stream thinner than a cell as a tube of about a record's radius (0.75 of a
 * 3-records-an-h stream's volume): a stream's kernels stretch along it and keep its width (0.97; 0.95–1.09 on wider
 * random and lattice streams; fluid-scratch/lod/d2/zb-pp.mts, 2026-11-29). */
export const SKIN_ANISO_RATIO = 2;
export const SKIN_ANISO_RADIUS = 1.1;
/** The least neighbours (kernel-weighted within SKIN_RADIUS, the record itself 1) of a record the skin draws: a
 * droplet of four records (h³ / 2, a sphere of h / 2: two of the mesh's h / 4 cells) or a stream of two records an h.
 * Smaller spray is drawn by neither surface: at h / 4 its sphere (a record's is 0.31 h) is a few facets, which drew
 * as dark specks (2026-11-29, the teaser at t = 2). */
export const SKIN_MIN_NEIGHBOURS = 3;
/** The centres' smoothing (Yu & Turk 2013, "Reconstructing surfaces of particle-based fluids using anisotropic
 * kernels", their λ): the field's mean takes each record at x + λ (x̄ − x), x̄ its neighbours' kernel-weighted mean
 * within SKIN_RADIUS (itself included). A record's own weight stays at its own position, so the gather is unchanged.
 * Sparse records jitter across a thin stream by as much as its width (the Canal L1 fall at h = 2.5 cm, 2026-12-08:
 * 6–20 records a 2.5 cm drop, the stream about 1.2 h across, the records' spread across it 0.4–1 h), and each one
 * raised its own knob, drawn as faceted foil; smoothed, they lie along the stream's centre line. Smoothing shrinks
 * the surface (to 0.48 of the records' volume on that fall), which SKIN_OFFSET_MAX's offset restores. */
export const SKIN_SMOOTH = 0.9;
/** The surface's offset (h), a tile's (skField): the Zhu–Bridson surface is drawn at φ = δ, δ chosen so that the
 * field's volume outside the drawn liquid over the tile's own fine cubes equals its share of the drawn records' (their
 * mass, h³ / 8 each, split by SKIN_MASS_HALF); blended between tiles by skMesh (trilinear on the tiles' centres,
 * weighted by their shares). The smoothed
 * centres with it drew that fall as a round, continuous stream thinning as it falls, 1.04 of its records' volume
 * (fluid-scratch zbproto.mjs, 2026-12-08), against 1.39 for the knobbed surface. At most this: a feature thicker than
 * about 2 (SKIN_RECORD_RADIUS + SKIN_OFFSET_MAX) h is the level set's to draw, and the surface never reaches past the
 * kernels (liquid is drawn only where records are). */
export const SKIN_OFFSET_MAX = 1;
/** A record's share of each tile (skField's offset target): its mass split by the overlap of a cube of this half-width
 * (h) about its smoothed centre with the tile, h / 4 being its own volume (h³ / 8) as a cube. Every tile its surface
 * reaches then holds a share: by the records' cells alone, a tile holding part of a neighbour's droplet drew it at the
 * blended offset with nothing counted for it, and droplets of four records straddling tiles drew 1.28 of their
 * volume (1.01 so; the old skin 0.30). Each record's shares sum to its mass. */
export const SKIN_MASS_HALF = 0.25;
/** The continuation: skMesh marks a neighbour (its record's word 7, the step's and the tile's hash) where the united
 * surface holds liquid on their shared boundary's vertices and the parent's is air, and skMark turns a thin tile's
 * neighbour so marked last frame on (any tile of a fine brick: one the feature's records do not reach draws its end,
 * rounded, from the apron's). The ON plane switches meshes at a tile off: where the skin drew the particles' volume and
 * the parent's thinned level set drew less, the Canal L1 fall ended in a shelf at that face (y 0.6 m, t1000,
 * 2026-12-08), the next tile's net undrawn volume short of the claim. An unmarked neighbour's boundary vertices take
 * the parent's sign in the united field, so the two meshes meet within a fine cell (h / 4). A frame late: the mark is
 * the last frame's mesh. A hand-over instead (the records' surface mixed into the parent's within 1 h of a tile off)
 * tapered a stream into a parent that had lost it: the fall stopped short of its pool and broke mid-fall (t1000, t1300),
 * and mixing a thin feature's φ with the parent's air erased it near any off tile's edge. */
export const SKIN_CONTINUE_WORD = 7;
/** The claim: the net undrawn volume (cells) of a thin tile's neighbour's surface cells (those with a presented vertex
 * in air), Σ (n / 8 − clamp(1/2 − φ̄, 0, 1)), for it to be turned on with the thin tile: the trigger's hold level
 * (DETAIL_THIN_MIN · 2^(−DETAIL_HOLD_BINS / 4)), as the neighbour continues a feature already found; a neighbour on last
 * frame down to the hold of that. The surface cells' sum is the liquid the drawn surface misses there, net: a resolved
 * surface's sampling noise sums to its deficit (−0.3 to −8 cells on the awning's canopy pond and bowls, a cell's
 * records short of its fill), while a stream entering a pool keeps its excess over the pool's deficit (+0.8 to +2.3 at
 * the side weir streams' landings, 2026-12-01 at step 300). The deep cells are left out: their noise is the pool's,
 * not the surface's. The positive part with a quarter-of-the-records share, the claim before, drew a third of each
 * side stream: their landings held 4.6–5.1 cells of positive excess beside the bowls' 26 cells of records (6.5 needed),
 * so the skin stopped at the last thin tile and the landing tile's level set drew nothing below it. Counting undrawn
 * records instead (8, a cell's) claimed the canopy pond's rain-splash tiles (10–27 records each) and drew their
 * surface at h / 4: 2.4× the skin's vertices for nothing the parent did not draw. */
export const SKIN_CLAIM_CELLS = DETAIL_THIN_MIN * Math.pow(2, -DETAIL_HOLD_BINS / 4);
/** A kernel's longest radius (h): a stream's (one axis, the others lifted). */
export const SKIN_REACH = SKIN_ANISO_RADIUS * Math.cbrt(1 + SKIN_ANISO_RATIO ** 2);
if (SKIN_REACH > SKIN_RADIUS) throw new Error("the particle skin's anisotropic kernel reaches past its gather");
/** A record's sphere (h): its volume h³ / 8 (eight records a cell). */
export const SKIN_RECORD_RADIUS = Math.cbrt(3 / (4 * Math.PI) / DETAIL_THIN_RECORDS);
/** The cells past a tile whose records reach its vertices (the apron's vertices sit h / 4 past the tile). */
export const SKIN_APRON = Math.ceil(SKIN_RADIUS + 1 / SKIN_FACTOR);
/** Vertices a tile's field an axis: the tile's 4·4 + 1 and one apron vertex a side (the normals' differences). */
export const SKIN_V = 4 * SKIN_FACTOR + 3;
/** The least distance (h, an axis) from the apron's corner to a field vertex. */
const SKIN_A_MIN_CORNER = SKIN_APRON - 1 / SKIN_FACTOR;
/** The undrawn records a tile gathers (workgroup memory; the awning's most was 185, 2026-11-29). */
export const SKIN_LIST = 1024;
/** The skin's default budget (on tiles). */
export const SKIN_DEFAULT_BUDGET = 128;
/** The state words: counters, then the frame's step and the last frame's. */
export const SKIN_ST = { ACTIVE: 0, THIN: 1, OVER: 2, STEP: 3, PREV_STEP: 4, LIST_OVER: 5, MISMATCH: 6 } as const;
/** Words a tile's trigger record: its mean (f32), the step it was taken, its tag (tile + 1), its surface cells' net
 * undrawn volume this step (f32, SKIN_CLAIM_CELLS), the step it was last on, (skField's, on that step) its
 * surface's offset δ (f32, h) and its drawn records' mass (f32), and its continuation mark (SKIN_CONTINUE_WORD). */
export const SKIN_TILE_WORDS = 8;
const ST_WORDS = 16, FIXED = 256;

export interface BrickSkinLayout {
  /** The presented cells (the container's; the parent's vertexPhi is these + 1 an axis). */
  readonly cells: readonly [number, number, number];
  /** On tiles at most. */
  readonly budget: number;
}

export const skinTiles = (s: Pick<BrickSkinLayout, "cells">) => s.cells.map(n => Math.ceil(n / 4)) as unknown as [number, number, number];

/** The skin's state buffer (u32 words): its counters, the on keys, the thin keys, the ON plane, the trigger's records. */
export function brickSkinWords(L: Pick<BrickLayout, "cap">, s: BrickSkinLayout) {
  const t = skinTiles(s), plane = Math.ceil(t[0] * t[1] * t[2] / 32);
  const st = 0, keys = ST_WORDS, thin = keys + s.budget, on = thin + s.budget, store = on + plane;
  return { st, keys, thin, on, plane, store, words: store + 512 * L.cap.c * SKIN_TILE_WORDS };
}

export interface BrickSkinOptions {
  readonly dt_s: number;
  readonly h_m: number;
  /** The parent's particle runs (fluid-grid.wgsl.ts fluidLayout's fcell.RUN). */
  readonly runAt: number;
  /** The lattice's corner in world metres (the presented vertex 0). */
  readonly origin_m: readonly [number, number, number];
  /** The presentation's far value (m), past the presented cells. */
  readonly far_m: number;
}


/** skField's text: the field's records, their kernels, and a lane a block of 2 × 2 × 2 of its vertices. */
function skFieldWGSL(G: number): string {
  const ST = SKIN_ST, G_ROWS = G * G;
  if (G > 32 || G ** 3 > 1024) throw new Error("the particle skin's apron: its rows are a word's bits, its cells 1024 at most");
  if (SKIN_A_MIN_CORNER <= SKIN_REACH) throw new Error("the particle skin's dropped records are within a vertex's reach");
  const NB = Math.ceil(SKIN_V / 2), C = [0, 1, 2, 3, 4, 5, 6, 7].map(c => [c & 1, (c >> 1) & 1, c >> 2] as const);
  // The record's kernel at corner c of the block (δ = c / F): s = (d − δ)ᵀ G (d − δ) = s0 − 2 δ·g + δᵀ G δ.
  const sc = ([i, j, k]: readonly [number, number, number]) => ["s0", i && "hx", j && "hy", k && "hz", i && j && "exy", i && k && "exz", j && k && "eyz"].filter(Boolean).join("+");
  const rows = (body: string) => `let span=((2u<<u32(ch.x))-1u)&~((1u<<u32(cl.x))-1u);
    for(var cz=cl.z;cz<=ch.z;cz++){for(var cy=cl.y;cy<=ch.y;cy++){
      let rw=u32(cy+SK_G*cz);let bits=wgSum[rw]&span;if(bits==0u){continue;}
      let row=u32(SK_G)*rw;let k0=row+firstTrailingBit(bits);
      let first=select(0u,atomicLoad(&wgCell[max(k0,1u)-1u]),k0>0u);let last=atomicLoad(&wgCell[row+firstLeadingBit(bits)]);
      for(var i=first;i<last;i++){${body}}
    }}`;
  return /* wgsl */`
var<workgroup> wgTile:u32;
var<workgroup> wgN:atomic<u32>;
var<workgroup> wgCell:array<atomic<u32>,1024>;
var<workgroup> wgRowA:array<atomic<u32>,${G_ROWS}>;
var<workgroup> wgSum:array<u32,256>;
var<workgroup> wgMass:atomic<u32>;
var<workgroup> wgRaw:array<vec2u,${SKIN_LIST}>;
var<workgroup> wgPos:array<vec2u,${SKIN_LIST}>;
var<workgroup> wgG2:array<u32,${SKIN_LIST}>;
var<workgroup> wgDisp:array<u32,${SKIN_LIST}>;
var<workgroup> wgDelta:f32;
var<workgroup> wgPhi:array<f32,343>;
// A record at q (the apron's frame, cells [0, SK_G)) of apron cell k: 16 bits a coordinate, the cell beside z (10
// bits) and the record's mass less one (3 bits) above it.
fn skPack(q:vec3f,k:u32,mass:u32)->vec2u{let u=vec3u(round(clamp(q/f32(SK_G),vec3f(0.0),vec3f(1.0))*65535.0));return vec2u(u.x|(u.y<<16u),u.z|((k|((mass-1u)<<10u))<<16u));}
// A record's smoothed centre's displacement (h, each axis within ±SK_R): 10 bits an axis.
fn skDispPack(d:vec3f)->u32{let u=vec3u(clamp(round((d/(2.0*SK_R)+0.5)*1023.0),vec3f(0.0),vec3f(1023.0)));return u.x|(u.y<<10u)|(u.z<<20u);}
fn skDispUnpack(w:u32)->vec3f{return (vec3f(f32(w&1023u),f32((w>>10u)&1023u),f32(w>>20u))/1023.0-0.5)*(2.0*SK_R);}
fn skUnpack(r:vec2u)->vec3f{return vec3f(unpack2x16unorm(r.x),f32(r.y&0xffffu)/65535.0)*f32(SK_G);}
// The parent's φ at the tile's fine vertex m (−1 .. 4·4 + 1), trilinear on the staged vertices.
fn skParent(m:vec3i)->f32{
  let pv=vec3f(m)/f32(SK_F)+1.0;let pb=vec3i(floor(pv));let pf=pv-vec3f(pb);var phi=0.0;
  for(var e=0u;e<8u;e++){
    let o3=vec3u(e&1u,(e>>1u)&1u,e>>2u);let c=vec3u(pb)+o3;
    phi+=select(1.0-pf.x,pf.x,o3.x==1u)*select(1.0-pf.y,pf.y,o3.y==1u)*select(1.0-pf.z,pf.z,o3.z==1u)*wgPhi[c.x+7u*(c.y+7u*c.z)];
  }
  return phi;
}
// A symmetric 3×3's largest eigenvalue (the trigonometric closed form).
// The parent's φ at pv (its presented vertices' frame less the tile's 4T − 1), trilinear on the staged vertices.
fn skParentF(pv:vec3f)->f32{
  let pb=vec3i(floor(pv));let pf=pv-vec3f(pb);var phi=0.0;
  for(var e=0u;e<8u;e++){
    let o3=vec3u(e&1u,(e>>1u)&1u,e>>2u);let c=vec3u(pb)+o3;
    phi+=select(1.0-pf.x,pf.x,o3.x==1u)*select(1.0-pf.y,pf.y,o3.y==1u)*select(1.0-pf.z,pf.z,o3.z==1u)*wgPhi[c.x+7u*(c.y+7u*c.z)];
  }
  return phi;
}
fn skLambdaMax(c00:f32,c01:f32,c02:f32,c11:f32,c12:f32,c22:f32)->f32{
  let q=(c00+c11+c22)/3.0;let p2=(c00-q)*(c00-q)+(c11-q)*(c11-q)+(c22-q)*(c22-q)+2.0*(c01*c01+c02*c02+c12*c12);
  if(p2<1e-20){return q;}
  let p=sqrt(p2/6.0);let b00=(c00-q)/p;let b11=(c11-q)/p;let b22=(c22-q)/p;let b01=c01/p;let b02=c02/p;let b12=c12/p;
  let r=clamp(0.5*(b00*(b11*b22-b12*b12)-b01*(b01*b22-b12*b02)+b02*(b01*b12-b11*b02)),-1.0,1.0);
  return q+2.0*p*cos(acos(r)/3.0);
}
@compute @workgroup_size(256) fn skField(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lane:u32){
  let j=wid.x;
  if(lane==0u){wgTile=select(0u,skSt(SK_KEYS+j)+1u,j<min(skSt(${ST.ACTIVE}u),SK_B));atomicStore(&wgN,0u);atomicStore(&wgMass,0u);}
  for(var k=lane;k<1024u;k+=256u){atomicStore(&wgCell[k],0u);}
  if(lane<${G_ROWS}u){atomicStore(&wgRowA[lane],0u);}
  let t=workgroupUniformLoad(&wgTile);if(t==0u){return;}
  let T=skTile(t-1u);let lo=4*T-vec3i(SK_A);let bank=nbSet[NB_H_STEP]&1u;
  // The apron's undrawn records (outside the drawn liquid where they stand), counted by cell.
  for(var k=lane;k<u32(SK_G*SK_G*SK_G);k+=256u){
    let c=lo+vec3i(i32(k)%SK_G,(i32(k)/SK_G)%SK_G,i32(k)/(SK_G*SK_G));
    if(any(c<vec3i(0))||any(c>=SK_CELLS)){continue;}
    let s=skFSlot(c>>vec3u(3u));if(s==NB_NONE){continue;}
    let r=skRun(s,nbLocal(c));if(r.y<=r.x){continue;}
    var cv:array<f32,8>;var top=-1e30;
    for(var e=0u;e<8u;e++){cv[e]=skVertexPhi(c+vec3i(i32(e&1u),i32((e>>1u)&1u),i32(e>>2u)));top=max(top,cv[e]);}
    if(top<=0.0){continue;}
    for(var q=r.x;q<r.y;q++){
      let p=parts[bank*NB_PCAP+q];if(!(p.position.w>0.0)){continue;}
      let x=p.position.xyz;
      if(any(vec3i(floor(x))!=c)){atomicAdd(&sk[${ST.MISMATCH}u],1u);continue;}
      let f=x-vec3f(c);
      let phi=mix(mix(mix(cv[0],cv[1],f.x),mix(cv[2],cv[3],f.x),f.y),mix(mix(cv[4],cv[5],f.x),mix(cv[6],cv[7],f.x),f.y),f.z);
      if(phi<=0.0){continue;}
      let n=atomicAdd(&wgN,1u);
      if(n<SK_LIST){wgRaw[n]=skPack(x-vec3f(lo),k,(bitcast<u32>(p.before.w)&7u)+1u);atomicAdd(&wgCell[k],1u);}else{atomicAdd(&sk[${ST.LIST_OVER}u],1u);}
    }
  }
  workgroupBarrier();
  // The cells' starts (an exclusive scan, four cells a lane) and each row's occupied cells (a bit a cell), then each
  // record filed at its cell's (by cell, x fastest).
  var c4:array<u32,4>;var own=0u;
  for(var e=0u;e<4u;e++){let k=4u*lane+e;c4[e]=atomicLoad(&wgCell[k]);own+=c4[e];if(c4[e]>0u){atomicOr(&wgRowA[k/u32(SK_G)],1u<<(k%u32(SK_G)));}}
  wgSum[lane]=own;workgroupBarrier();
  for(var d=1u;d<256u;d*=2u){let v=select(0u,wgSum[max(lane,d)-d],lane>=d);workgroupBarrier();wgSum[lane]+=v;workgroupBarrier();}
  var run=wgSum[lane]-own;
  for(var e=0u;e<4u;e++){atomicStore(&wgCell[4u*lane+e],run);run+=c4[e];}
  workgroupBarrier();
  let n=min(atomicLoad(&wgN),SK_LIST);
  for(var i=lane;i<n;i+=256u){let r=wgRaw[i];wgPos[atomicAdd(&wgCell[(r.y>>16u)&1023u],1u)]=r;}
  // The parent's presented vertices under the tile's (4T − 1 .. 4T + 5, 7³).
  for(var k=lane;k<343u;k+=256u){wgPhi[k]=skVertexPhi(4*T-vec3i(1)+vec3i(i32(k%7u),i32((k/7u)%7u),i32(k/49u)));}
  workgroupBarrier();
  // Each cell's counter is now its end (cell k's end is cell k + 1's start); the rows' bits (in wgSum, free), read plainly.
  if(lane<${G_ROWS}u){wgSum[lane]=atomicLoad(&wgRowA[lane]);}
  workgroupBarrier();
  // Each record's kernel (Yu–Turk's anisotropy): its neighbours' spread within SK_R, the least axes lifted by
  // 1 / SK_KR² of its most, scaled to a SK_RV sphere's volume: G = det(Cs)^(1/3) / SK_RV² · Cs⁻¹ (in wgRaw, free, and
  // wgG2, f16: G00 G11 | G22 G01 | G02 G12).
  for(var r=lane;r<n;r+=256u){
    let y0=skUnpack(wgPos[r]);
    let cl=max(vec3i(floor(y0-SK_R)),vec3i(0));let ch=min(vec3i(floor(y0+SK_R)),vec3i(SK_G-1));
    var W=0.0;var m1=vec3f(0.0);var mxx=vec3f(0.0);var mxy=vec3f(0.0);
    ${rows(`
        let d=skUnpack(wgPos[i])-y0;let a=max(1.0-dot(d,d)/(SK_R*SK_R),0.0);let wv=a*a*a;
        W+=wv;m1+=wv*d;mxx+=wv*d*d;mxy+=wv*vec3f(d.x*d.y,d.x*d.z,d.y*d.z);
      `)}
    let mu=m1/W;let cxx=mxx/W-mu*mu;let cxy=mxy/W-vec3f(mu.x*mu.y,mu.x*mu.z,mu.y*mu.z);
    // Cs / λmax (G is the same for any scale of Cs).
    let lm=max(skLambdaMax(cxx.x,cxy.x,cxy.y,cxx.y,cxy.z,cxx.z),1e-12);
    let c=cxx/lm+vec3f(1.0/(SK_KR*SK_KR));let o=cxy/lm;
    let jd=vec3f(c.y*c.z-o.z*o.z,c.x*c.z-o.y*o.y,c.x*c.y-o.x*o.x);
    let jo=vec3f(o.y*o.z-o.x*c.z,o.x*o.z-o.y*c.y,o.x*o.y-c.x*o.z);
    let det=c.x*jd.x+o.x*jo.x+o.y*jo.y;let k=pow(det,1.0/3.0)/(SK_RV*SK_RV*det);
    // A record with fewer than SK_WMIN neighbours (kernel-weighted, itself 1) is flagged (G00 < 0).
    let gd=k*jd*vec3f(select(1.0,-1.0,W<SK_WMIN),1.0,1.0);let go=k*jo;
    // Its smoothed centre (Yu–Turk's: x + λ (x̄ − x), x̄ its neighbours' kernel-weighted mean), the field's mean's; and
    // its share of the tile's drawn mass (SKIN_MASS_HALF's cube about that centre over the tile's own cells, the
    // offset's target), in 1 / SK_MQ.
    wgDisp[r]=skDispPack(SK_LAM*mu);
    let yc=y0+skDispUnpack(wgDisp[r]);
    let ov=clamp(min(yc+SK_MH,vec3f(f32(SK_A+4)))-max(yc-SK_MH,vec3f(f32(SK_A))),vec3f(0.0),vec3f(2.0*SK_MH))/(2.0*SK_MH);
    if(W>=SK_WMIN&&ov.x*ov.y*ov.z>0.0){atomicAdd(&wgMass,u32(round(ov.x*ov.y*ov.z*f32(((wgPos[r].y>>26u)+1u)*SK_MQ))));}
    wgRaw[r]=vec2u(pack2x16float(gd.xy),pack2x16float(vec2f(gd.z,go.x)));wgG2[r]=pack2x16float(go.yz);
  }
  workgroupBarrier();
  // A flagged record is moved to the apron's corner (in its cell's run still): every vertex is more than its reach
  // from it, so it draws nothing.
  for(var r=lane;r<n;r+=256u){
    let g=unpack2x16float(wgRaw[r].x);
    if(g.x<0.0){wgRaw[r].x=pack2x16float(vec2f(-g.x,g.y));wgPos[r]=vec2u(0u,wgPos[r].y&0xffff0000u);}
  }
  workgroupBarrier();
  // A lane a block of 2 × 2 × 2 of the field's vertices (${NB}³ blocks over its ${SKIN_V}³, the last layer past it): a
  // vertex sums the records within its kernels' reach of it (the block's cells, a row (x) at a time: a row's occupied
  // cells are one span), each record's terms shared by the block's eight; its field the Zhu–Bridson φ of the records'
  // smoothed centres (SK_NOZB where no kernel reaches it), the union with the parent's taken by skMesh. Where the
  // parent's φ is −(SK_RP + SK_DMAX) or less the union is the parent's, whatever the records (a record's surface is
  // −SK_RP − δ at the deepest, δ ≤ SK_DMAX).
  let base=u32(SK_V*SK_V*SK_V)*j;
  for(var b=lane;b<${NB ** 3}u;b+=256u){
    let bm=2*vec3i(i32(b%${NB}u),i32((b/${NB}u)%${NB}u),i32(b/${NB * NB}u))-vec3i(1);
    ${C.map(([i, j, k], c) => `let p${c}=skParent(bm+vec3i(${i},${j},${k}));`).join("")}
    ${C.map((_, c) => `var P${c}=vec4f(0.0);`).join("")}
    if(max(max(max(p0,p1),max(p2,p3)),max(max(p4,p5),max(p6,p7)))>-(SK_RP+SK_DMAX)){
      let q0=f32(SK_A)+vec3f(bm)/f32(SK_F);
      let cl=max(vec3i(floor(q0-SK_REACH)),vec3i(0));let ch=min(vec3i(floor(q0+1.0/f32(SK_F)+SK_REACH)),vec3i(SK_G-1));
      ${rows(`
        let d=skUnpack(wgPos[i])-q0;let d4=vec4f(d+skDispUnpack(wgDisp[i]),1.0);
        let ga=unpack2x16float(wgRaw[i].x);let gb=unpack2x16float(wgRaw[i].y);let gc=unpack2x16float(wgG2[i]);
        let g=vec3f(ga.x*d.x+gb.y*d.y+gc.x*d.z,gb.y*d.x+ga.y*d.y+gc.y*d.z,gc.x*d.x+gc.y*d.y+gb.x*d.z);
        let hx=SK_DF*SK_DF*ga.x-2.0*SK_DF*g.x;let hy=SK_DF*SK_DF*ga.y-2.0*SK_DF*g.y;let hz=SK_DF*SK_DF*gb.x-2.0*SK_DF*g.z;
        let exy=2.0*SK_DF*SK_DF*gb.y;let exz=2.0*SK_DF*SK_DF*gc.x;let eyz=2.0*SK_DF*SK_DF*gc.y;
        let s0=dot(d,g);
        ${C.map((o, c) => `{let a=max(1.0-(${sc(o)}),0.0);P${c}+=(a*a*a)*d4;}`).join("\n        ")}
      `)}
    }
    ${C.map(([i, j, k], c) => `{let m=bm+vec3i(${i},${j},${k});if(all(m<vec3i(SK_V-1))){var phi=SK_NOZB;if(P${c}.w>0.0){phi=length(P${c}.xyz/P${c}.w-SK_DF*vec3f(${i}.0,${j}.0,${k}.0))-SK_RP;}field[base+u32(m.x+1+SK_V*(m.y+1+SK_V*(m.z+1)))]=phi;}}`).join("\n    ")}
  }
  // The tile's offset δ (the surface at φ = δ): the field's volume outside the drawn liquid over the tile's own fine
  // cubes equal to its share of the drawn records' (eight cubes, (h / 4)³ each, a unit of mass). A cube's volume at δ is its fill,
  // clamp(1/2 − F (φ̄ − δ), 0, 1), φ̄ its corners' mean (the trilinear field's mean over it, as the mesh takes it: the
  // vertices alone over-fill a stream three cubes across by an eighth); a cube counts where the parent's φ at its
  // centre is air. The cubes' means are binned (SK_HB bins over [−SK_RP, SK_DMAX + 1/(2F)]), each lane sums the fill
  // at one δ of SK_HB over [−SK_RP − 1/(2F), SK_DMAX], and δ is interpolated where the sum crosses the records'
  // volume; SK_DMAX where it never does. Kept with its share in the tile's record for skMesh's blend.
  storageBarrier();workgroupBarrier();
  atomicStore(&wgCell[lane],0u);if(lane==0u){wgDelta=SK_DMAX;}
  workgroupBarrier();
  for(var v=lane;v<4096u;v+=256u){
    let m=vec3i(i32(v&15u),i32((v>>4u)&15u),i32(v>>8u));var z=0.0;
    for(var e=0u;e<8u;e++){let c=m+vec3i(i32(e&1u),i32((e>>1u)&1u),i32(e>>2u));z+=field[base+u32(c.x+1+SK_V*(c.y+1+SK_V*(c.z+1)))];}
    z*=0.125;
    if(z<SK_DMAX+0.5/f32(SK_F)&&skParentF((vec3f(m)+0.5)/f32(SK_F)+1.0)>0.0){atomicAdd(&wgCell[u32(clamp((z+SK_RP)/SK_BW,0.0,f32(SK_HB-1u)))],1u);}
  }
  workgroupBarrier();
  let mass=f32(atomicLoad(&wgMass))/f32(SK_MQ);let want=8.0*mass;
  let step=(SK_DMAX+SK_RP+0.5/f32(SK_F))/f32(SK_HB-1u);let delta=-SK_RP-0.5/f32(SK_F)+f32(lane)*step;
  var fill=0.0;
  for(var k=0u;k<SK_HB;k++){let c=atomicLoad(&wgCell[k]);if(c>0u){fill+=f32(c)*clamp(0.5-f32(SK_F)*(-SK_RP+(f32(k)+0.5)*SK_BW-delta),0.0,1.0);}}
  wgSum[lane]=bitcast<u32>(fill);workgroupBarrier();
  let below=select(-1.0,bitcast<f32>(wgSum[max(lane,1u)-1u]),lane>0u);
  if(want>0.0&&below<want&&fill>=want){wgDelta=select(delta,delta-step*(fill-want)/max(fill-below,1e-6),lane>0u);}
  workgroupBarrier();
  if(lane==0u){
    let at=skRecord(T);
    if(at!=NB_NONE&&atomicLoad(&sk[at+2u])==t){atomicStore(&sk[at+5u],bitcast<u32>(wgDelta));atomicStore(&sk[at+6u],bitcast<u32>(mass));}
  }
}`;
}

/** The skin's WGSL on the parent's layout: skClear, skThin, skMark, skField, skMesh. */
export function brickSkinWGSL(L: BrickLayout, s: BrickSkinLayout, o: BrickSkinOptions): string {
  const w = brickSkinWords(L, s), t = skinTiles(s), A = SKIN_APRON, G = 4 + 2 * A, F = SKIN_FACTOR, V = SKIN_V, ST = SKIN_ST;
  const iv = (v: readonly number[]) => `vec3i(${v.join(",")})`;
  // A face is capped (air past it) where it is closed and not the floor (brick-detail-surface.ts's rule).
  const closed = (a: number, side: number) => !(a === 1 && side === 0);
  const b3 = (side: number) => `vec3<bool>(${[0, 1, 2].map(a => closed(a, side)).join(",")})`;
  return resolveBox(L, /* wgsl */`
${brickAbiWGSL(L, { set: { name: "nbSet", atomic: false }, dir: { name: "dir", atomic: false } })}
${L.apic ? NBF_PARTICLE_STRUCT_APIC : NBF_PARTICLE_STRUCT_FLIP}
struct SurfaceVertex { position:vec4f, normal:vec4f }
${marchingCubesLookupWGSL}
@group(0) @binding(0) var<storage,read> nbSet:array<u32>;
@group(0) @binding(1) var<storage,read> dir:array<u32>;
@group(0) @binding(2) var<storage,read> fcell:array<u32>;
@group(0) @binding(3) var<storage,read> parts:array<Particle>;
@group(0) @binding(4) var<storage,read> skPhiStore:array<u32>;
@group(0) @binding(5) var<storage,read_write> sk:array<atomic<u32>>;
@group(0) @binding(6) var<storage,read_write> field:array<f32>;
@group(0) @binding(7) var<storage,read_write> args:array<atomic<u32>,8>;
@group(0) @binding(8) var<storage,read_write> vertices:array<SurfaceVertex>;
@group(0) @binding(9) var<storage,read> skPhiPool:array<u32>;
${brickPhiWGSL({ store: "skPhiStore", dir: "dir", pool: "skPhiPool" })}
override capacity:u32=3u;
const SK_CELLS:vec3i=${iv(s.cells)};const SK_TILES:vec3i=${iv(t)};const SK_B:u32=${s.budget}u;
const SK_KEYS:u32=${w.keys}u;const SK_THIN:u32=${w.thin}u;const SK_ON:u32=${w.on}u;const SK_STORE:u32=${w.store}u;const SK_TW:u32=${SKIN_TILE_WORDS}u;
const SK_HM:f32=${o.h_m};const SK_DT:f32=${o.dt_s};const SK_TAU:f32=${DETAIL_HEAT_TAU};const SK_TMIN:f32=${DETAIL_THIN_MIN.toFixed(4)};
const SK_SHARE:f32=${DETAIL_THIN_SHARE};const SK_CLAIM:f32=${SKIN_CLAIM_CELLS.toFixed(6)};const SK_REC:f32=${DETAIL_THIN_RECORDS}.0;const SK_FIX:f32=${FIXED}.0;const SK_HOLD:f32=${Math.pow(2, -DETAIL_HOLD_BINS / 4).toFixed(6)};
const SK_RUN:u32=${o.runAt}u;const SK_R:f32=${SKIN_RADIUS.toFixed(4)};const SK_RP:f32=${SKIN_RECORD_RADIUS.toFixed(6)};
const SK_LAM:f32=${SKIN_SMOOTH.toFixed(4)};const SK_DMAX:f32=${SKIN_OFFSET_MAX.toFixed(4)};const SK_HB:u32=256u;const SK_BW:f32=${((SKIN_OFFSET_MAX + SKIN_RECORD_RADIUS + 0.5 / F) / 256).toFixed(8)};const SK_NOZB:f32=1e4;const SK_MH:f32=${SKIN_MASS_HALF.toFixed(4)};const SK_MQ:u32=4096u;
const SK_LIST:u32=${SKIN_LIST}u;const SK_DF:f32=${(1 / F).toFixed(6)};const SK_REACH:f32=${SKIN_REACH.toFixed(6)};const SK_KR:f32=${SKIN_ANISO_RATIO.toFixed(4)};const SK_WMIN:f32=${SKIN_MIN_NEIGHBOURS.toFixed(4)};const SK_RV:f32=${SKIN_ANISO_RADIUS.toFixed(4)};const SK_G:i32=${G};const SK_A:i32=${A};const SK_V:i32=${V};const SK_F:i32=${F};
const SK_FC:vec3i=${F}*SK_CELLS;const SK_FH:f32=${o.h_m / F};const SK_ORIGIN:vec3f=vec3f(${o.origin_m.join(",")});const SK_FAR:f32=${o.far_m};
const SK_CLOSED_LO:vec3<bool>=${b3(0)};const SK_CLOSED_HI:vec3<bool>=${b3(1)};
fn skSt(k:u32)->u32{return atomicLoad(&sk[k]);}
fn skTileIn(T:vec3i)->bool{return all(T>=vec3i(0))&&all(T<SK_TILES);}
fn skIdx(T:vec3i)->u32{return u32(T.x+SK_TILES.x*(T.y+SK_TILES.y*T.z));}
fn skTile(i:u32)->vec3i{let n=vec3u(SK_TILES);return vec3i(i32(i%n.x),i32((i/n.x)%n.y),i32(i/(n.x*n.y)));}
fn skOn(i:u32)->bool{return ((skSt(SK_ON+(i>>5u))>>(i&31u))&1u)!=0u;}
// The trigger record of tile T (its C slot's tiles; NB_NONE off the parent's pages).
fn skRecord(T:vec3i)->u32{
  let p=T>>vec3u(3u);let cs=nbCSlotOfPage(p);
  if(cs==NB_NONE||nbCRec(cs,NB_REC_KEY)!=nbKey(p)){return NB_NONE;}
  let q=vec3u(T&vec3i(7));return SK_STORE+SK_TW*(512u*cs+(q.x|(q.y<<3u)|(q.z<<6u)));
}
// The parent's drawn φ (h) at presented vertex v.
fn skVertexPhi(v:vec3i)->f32{return brickPhiAt(clamp(v,vec3i(0),SK_CELLS))/SK_HM;}
// The F slot of brick b that holds it (the directory's window is toroidal: the slot's key decides), or NB_NONE.
fn skFSlot(b:vec3i)->u32{
  if(any(b<vec3i(0))||any(8*b>=NB_LATTICE)){return NB_NONE;}
  let s=nbFSlotOfBrick(b);if(s==NB_NONE||nbFRec(s,NB_REC_KEY)!=nbKey(b)){return NB_NONE;}return s;
}
// Cell l of F slot s's run in the bank the last rebin filed, held to the slot's bin (fgRun's rule).
fn skRun(s:u32,l:u32)->vec2u{
  let count=nbSet[NB_S_BIN_COUNT+s];if(count==0u){return vec2u(0u);}
  let bs=min(nbSet[NB_S_BIN_START+s],NB_PCAP);let be=bs+min(count,NB_PCAP-bs);
  let start=clamp(fcell[SK_RUN+512u*s+l],bs,be);var end=be;if(l<511u){end=clamp(fcell[SK_RUN+512u*s+l+1u],bs,be);}
  return vec2u(start,max(start,end));
}

@compute @workgroup_size(256) fn skClear(@builtin(local_invocation_index) lane:u32){
  let n=min(skSt(${ST.ACTIVE}u),SK_B);
  for(var j=lane;j<n;j+=256u){let i=skSt(SK_KEYS+j);atomicAnd(&sk[SK_ON+(i>>5u)],~(1u<<(i&31u)));}
  storageBarrier();workgroupBarrier();
  if(lane==0u){
    atomicStore(&sk[${ST.PREV_STEP}u],skSt(${ST.STEP}u));atomicStore(&sk[${ST.STEP}u],nbSet[NB_H_STEP]);
    for(var k=0u;k<3u;k++){atomicStore(&sk[k],0u);}
    atomicStore(&sk[${ST.LIST_OVER}u],0u);atomicStore(&sk[${ST.MISMATCH}u],0u);
  }
}

var<workgroup> wgGo:u32;
var<workgroup> wgU:array<atomic<i32>,8>;
var<workgroup> wgS:array<atomic<i32>,8>;
var<workgroup> wgR:array<atomic<u32>,8>;
@compute @workgroup_size(64) fn skThin(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lane:u32){
  let g=nbGroup(wid);
  if(lane==0u){wgGo=select(0u,1u,g<nbListCount(NB_LIST_F_ALL));}
  if(lane<8u){atomicStore(&wgU[lane],0);atomicStore(&wgS[lane],0);atomicStore(&wgR[lane],0u);}
  if(workgroupUniformLoad(&wgGo)==0u){return;}
  let s=nbListSlot(NB_LIST_F_ALL,g);let o=nbFOrigin(s);
  for(var j=0u;j<8u;j++){
    let l=lane+64u*j;let c=o+vec3i(i32(l&7u),i32((l>>3u)&7u),i32(l>>6u));
    if(any(c>=SK_CELLS)){continue;}
    let r=skRun(s,l);if(r.y<=r.x){continue;}
    var mean=0.0;var top=-1e30;
    for(var k=0u;k<8u;k++){let v=skVertexPhi(c+vec3i(i32(k&1u),i32((k>>1u)&1u),i32(k>>2u)));mean+=v;top=max(top,v);}
    let d=f32(r.y-r.x)/SK_REC-clamp(0.5-0.125*mean,0.0,1.0);
    let t=(l&7u)/4u+2u*(((l>>3u)&7u)/4u)+4u*((l>>6u)/4u);
    let fd=i32(round(SK_FIX*d));
    atomicAdd(&wgR[t],r.y-r.x);atomicAdd(&wgU[t],fd);
    // The surface cells' (a presented vertex in air) net undrawn volume, for the neighbours' claim.
    if(top>0.0){atomicAdd(&wgS[t],fd);}
  }
  workgroupBarrier();
  if(lane>=8u){return;}
  let T=(o>>vec3u(2u))+vec3i(i32(lane&1u),i32((lane>>1u)&1u),i32(lane>>2u));
  if(!skTileIn(T)){return;}
  let i=skIdx(T);let step=skSt(${ST.STEP}u);let prev=skSt(${ST.PREV_STEP}u);
  let u=f32(atomicLoad(&wgU[lane]))/SK_FIX;let surf=f32(atomicLoad(&wgS[lane]))/SK_FIX;
  var mean=select(0.0,u,u>=SK_SHARE*f32(atomicLoad(&wgR[lane]))/SK_REC)*(1.0-exp(-SK_DT/SK_TAU));
  var was=false;
  let at=skRecord(T);
  if(at!=NB_NONE){
    if(atomicLoad(&sk[at+2u])==i+1u){
      let last=atomicLoad(&sk[at+1u]);
      if(last!=step){mean+=bitcast<f32>(atomicLoad(&sk[at]))*exp(-f32(step-last)*SK_DT/SK_TAU);}else{mean=bitcast<f32>(atomicLoad(&sk[at]));}
      was=atomicLoad(&sk[at+4u])==prev;
    }else{atomicStore(&sk[at+4u],0xffffffffu);}
    atomicStore(&sk[at],bitcast<u32>(mean));atomicStore(&sk[at+1u],step);atomicStore(&sk[at+2u],i+1u);atomicStore(&sk[at+3u],bitcast<u32>(surf));
  }
  // Hysteresis: a tile on last frame stays thin down to 2^(−DETAIL_HOLD_BINS/4) of the least mean.
  if(!(mean>0.0&&mean>=SK_TMIN*select(1.0,SK_HOLD,was))){return;}
  let k=atomicAdd(&sk[${ST.THIN}u],1u);if(k<SK_B){atomicStore(&sk[SK_THIN+k],i);}
}

// The continuation mark (SKIN_CONTINUE_WORD): the step's and the tile's hash, so a record slot passed to another tile
// carries none.
fn skCont(step:u32,i:u32)->u32{return (step*0x9e3779b1u)^((i+1u)*0x85ebca77u);}
fn skActivate(Q:vec3i){
  let i=skIdx(Q);let bit=1u<<(i&31u);
  let old=atomicOr(&sk[SK_ON+(i>>5u)],bit);if((old&bit)!=0u){return;}
  let n=atomicAdd(&sk[${ST.ACTIVE}u],1u);
  if(n>=SK_B){atomicAnd(&sk[SK_ON+(i>>5u)],~bit);atomicAdd(&sk[${ST.OVER}u],1u);return;}
  atomicStore(&sk[SK_KEYS+n],i);
  let at=skRecord(Q);if(at!=NB_NONE&&atomicLoad(&sk[at+2u])==i+1u){atomicStore(&sk[at+4u],skSt(${ST.STEP}u));}
}
@compute @workgroup_size(64) fn skMark(@builtin(global_invocation_id) gid:vec3u){
  let j=gid.x;if(j>=min(skSt(${ST.THIN}u),SK_B)){return;}
  let T=skTile(skSt(SK_THIN+j));let step=skSt(${ST.STEP}u);let prev=skSt(${ST.PREV_STEP}u);
  for(var k=0;k<27;k++){
    let Q=T+vec3i(k%3-1,(k/3)%3-1,k/9-1);if(!skTileIn(Q)){continue;}
    if(k!=13){
      // A neighbour whose surface cells hold undrawn liquid this step, net (SKIN_CLAIM_CELLS; a tile on last frame
      // down to SK_HOLD of it): a thin feature's continuation, its landing in a resolved pool among them.
      let at=skRecord(Q);
      // Or one the skin's surface crossed into last frame where the parent's is air (SKIN_CONTINUE_WORD).
      if(at==NB_NONE||atomicLoad(&sk[at+2u])!=skIdx(Q)+1u||atomicLoad(&sk[at+1u])!=step){continue;}
      let cont=atomicLoad(&sk[at+${SKIN_CONTINUE_WORD}u])==skCont(prev,skIdx(Q));
      if(!cont&&!(bitcast<f32>(atomicLoad(&sk[at+3u]))>=SK_CLAIM*select(1.0,SK_HOLD,atomicLoad(&sk[at+4u])==prev))){continue;}
    }
    skActivate(Q);
  }
}

${skFieldWGSL(G)}

var<workgroup> wgCount:atomic<u32>;
var<workgroup> wgBase:u32;
var<workgroup> wgF:array<f32,${V ** 3}>;
var<workgroup> wgOff:array<vec2f,27>;
var<workgroup> wgCross:atomic<u32>;
// The neighbours (bit q.x + 3 q.y + 9 q.z, not the tile's own) sharing the tile's boundary vertex m (0 .. 16 an axis).
fn skFaces(m:vec3i)->u32{
  let a=select(vec3u(0u),vec3u(1u),m==vec3i(0))|vec3u(2u)|select(vec3u(0u),vec3u(4u),m==vec3i(16));
  var b=0u;
  for(var q=0u;q<27u;q++){if(((a.x>>(q%3u))&(a.y>>((q/3u)%3u))&(a.z>>(q/9u))&1u)!=0u){b|=1u<<q;}}
  return b&~(1u<<13u);
}
// The offset at the tile's fine vertex m (−1 .. 4·4 + 1): the 3³ tiles' about T (their δ, staged in wgOff with their
// shares of the drawn mass, nought off this step), trilinear between the tiles' centres, each weighted by its share.
fn skOffset(m:vec3i)->f32{
  let u=vec3f(m)/16.0-0.5;let l=vec3i(floor(u));let f=u-vec3f(l);var a=0.0;var w=0.0;
  for(var e=0u;e<8u;e++){
    let o3=vec3i(i32(e&1u),i32((e>>1u)&1u),i32(e>>2u));let q=clamp(l+o3,vec3i(-1),vec3i(1))+vec3i(1);
    let x=select(1.0-f.x,f.x,o3.x==1)*select(1.0-f.y,f.y,o3.y==1)*select(1.0-f.z,f.z,o3.z==1)*wgOff[q.x+3*q.y+9*q.z].y;
    a+=x*wgOff[q.x+3*q.y+9*q.z].x;w+=x;
  }
  return select(0.0,a/w,w>0.0);
}
// Fine vertex v (global, h / 4) of the tile (its field staged in wgF): its field, air past a capped face.
fn skFine(j:u32,T:vec3i,v:vec3i)->f32{
  if(any((v<vec3i(0))&SK_CLOSED_LO)||any((v>SK_FC)&SK_CLOSED_HI)){return SK_FAR/SK_HM;}
  let m=clamp(v-16*T+vec3i(1),vec3i(0),vec3i(SK_V-1));
  return wgF[u32(m.x+SK_V*(m.y+SK_V*m.z))];
}
// The field's gradient across an edge, at its crossing: each transverse axis's central difference at the two endpoints,
// smoothed by a 3 × 3 binomial (1 2 1 by 1 2 1, over 16) across that axis (along the edge and along the other transverse
// axis), then mixed to the crossing. The records' surface is bumpy at h / 4 (a sparse stream's records jitter by its
// width), and central differences alone shaded each bump as a facet. The component along the edge is the edge's own
// difference (skVertex), so it is not computed here. The two endpoints share their reads: 32 a crossing (the 8
// transverse neighbours' columns of 4 along the edge), where each endpoint's full smoothed gradient would take 54. The
// stencil reaches one vertex an axis, the field's apron, so a face vertex's normal is the same from both tiles.
fn skEdgeNormal(j:u32,T:vec3i,pa:vec3i,A:vec3i,t:f32)->vec3f{
  let ax=abs(A);let B=vec3i(ax.z,ax.x,ax.y);let C=vec3i(ax.y,ax.z,ax.x);
  var b0=0.0;var b1=0.0;var c0=0.0;var c1=0.0;
  for(var u=-1;u<=1;u++){for(var w=-1;w<=1;w++){
    if(u==0&&w==0){continue;}
    let q=pa+u*B+w*C;let fm=skFine(j,T,q-A);let f0=skFine(j,T,q);let f1=skFine(j,T,q+A);let f2=skFine(j,T,q+2*A);
    let sa=fm+2.0*f0+f1;let sb=f0+2.0*f1+f2;
    if(u!=0){let k=f32(u*(2-abs(w)));b0+=k*sa;b1+=k*sb;}
    if(w!=0){let k=f32(w*(2-abs(u)));c0+=k*sa;c1+=k*sb;}
  }}
  return (mix(b0,b1,t)*vec3f(B)+mix(c0,c1,t)*vec3f(C))/16.0;
}
const SK_CORNER=array<vec3i,8>(vec3i(0,0,0),vec3i(1,0,0),vec3i(1,1,0),vec3i(0,1,0),vec3i(0,0,1),vec3i(1,0,1),vec3i(1,1,1),vec3i(0,1,1));
// Cube c (global) is the tile's: inside the fine cells, or one past them on a capped face, and its clamped cell's tile is T.
fn skCube(T:vec3i,c:vec3i)->bool{
  let lo=select(vec3i(0),vec3i(-1),SK_CLOSED_LO);let hi=SK_FC+select(vec3i(0),vec3i(1),SK_CLOSED_HI);
  if(!(all(c>=lo)&&all(c<hi))){return false;}
  return all(min(clamp(c,vec3i(0),SK_FC-vec3i(1))>>vec3u(4u),SK_TILES-vec3i(1))==T);
}
fn skCase(j:u32,T:vec3i,c:vec3i,value:ptr<function,array<f32,8>>)->u32{
  for(var k=0u;k<8u;k++){(*value)[k]=0.5-f32(SK_F)*skFine(j,T,c+SK_CORNER[k]);}
  return mcCase(value);
}
fn skVertex(j:u32,T:vec3i,c:vec3i,edge:u32,value:ptr<function,array<f32,8>>)->SurfaceVertex{
  let a=MC_EDGE_A[edge];let b=MC_EDGE_B[edge];let pa=c+SK_CORNER[a];let pb=c+SK_CORNER[b];
  let fa=(*value)[a]-0.5;let fb=(*value)[b]-0.5;
  let t=clamp(fa/select(fa-fb,1e-12,abs(fa-fb)<1e-12),0.0,1.0);
  // The gradient's component along the edge is the edge's own difference (exact, its sign the crossing's; the case's
  // values, fa − fb = F (φb − φa)); the others the endpoints' central differences, mixed (a sheet under two fine cells
  // thick confounds those alone).
  let d=vec3f(pb-pa);var nn=skEdgeNormal(j,T,pa,pb-pa,t)+d*(2.0*(fa-fb)/f32(SK_F));
  if(dot(nn,nn)<1e-20){nn=vec3f(0.0,1.0,0.0);}
  return SurfaceVertex(vec4f(SK_ORIGIN+mix(vec3f(pa),vec3f(pb),t)*SK_FH,1.0),vec4f(normalize(nn),0.0));
}
@compute @workgroup_size(256) fn skMesh(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lane:u32){
  let j=wid.x;
  if(lane==0u){wgTile=select(0u,skSt(SK_KEYS+j)+1u,j<min(skSt(${ST.ACTIVE}u),SK_B));atomicStore(&wgCount,0u);atomicStore(&wgCross,0u);}
  let t=workgroupUniformLoad(&wgTile);if(t==0u){return;}
  let T=skTile(t-1u);let o=16*T-vec3i(1);
  // The parent's vertices under the tile, and the neighbours' offsets and shares (a tile on this step's).
  for(var k=lane;k<343u;k+=256u){wgPhi[k]=skVertexPhi(4*T-vec3i(1)+vec3i(i32(k%7u),i32((k/7u)%7u),i32(k/49u)));}
  if(lane<27u){
    let Q=T+vec3i(i32(lane%3u)-1,i32((lane/3u)%3u)-1,i32(lane/9u)-1);var dm=vec2f(0.0);
    if(skTileIn(Q)){let at=skRecord(Q);if(at!=NB_NONE&&atomicLoad(&sk[at+2u])==skIdx(Q)+1u&&atomicLoad(&sk[at+4u])==skSt(${ST.STEP}u)){dm=vec2f(bitcast<f32>(atomicLoad(&sk[at+5u])),bitcast<f32>(atomicLoad(&sk[at+6u])));}}
    wgOff[lane]=dm;
  }
  workgroupBarrier();
  // The field: the parent's φ united with the records' surface at the blended offset; the neighbours whose shared
  // boundary it holds where the parent's is air, marked for the next frame's claim (SKIN_CONTINUE_WORD).
  for(var v=lane;v<u32(SK_V*SK_V*SK_V);v+=256u){
    let m=vec3i(i32(v%u32(SK_V)),i32((v/u32(SK_V))%u32(SK_V)),i32(v/u32(SK_V*SK_V)))-vec3i(1);
    let z=field[u32(SK_V*SK_V*SK_V)*j+v];var phi=skParent(m);
    if(z<0.5*SK_NOZB){
      let s=z-skOffset(m);
      if(s<0.0&&phi>0.0&&all(m>=vec3i(0))&&all(m<=vec3i(16))&&(any(m==vec3i(0))||any(m==vec3i(16)))){atomicOr(&wgCross,skFaces(m));}
      phi=min(phi,s);
    }
    wgF[v]=phi;
  }
  workgroupBarrier();
  if(lane<27u&&((atomicLoad(&wgCross)>>lane)&1u)!=0u){
    let Q=T+vec3i(i32(lane%3u)-1,i32((lane/3u)%3u)-1,i32(lane/9u)-1);
    if(skTileIn(Q)){let at=skRecord(Q);let i=skIdx(Q);let step=skSt(${ST.STEP}u);if(at!=NB_NONE&&atomicLoad(&sk[at+2u])==i+1u&&atomicLoad(&sk[at+1u])==step){atomicStore(&sk[at+${SKIN_CONTINUE_WORD}u],skCont(step,i));}}
  }
  // The tile's cubes and the capped layer past it: 18³ candidates, the tile's own by skCube.
  var count=0u;var cases:array<u32,23>;
  for(var k=lane;k<5832u;k+=256u){
    var cubeCase=0u;
    let c=o+vec3i(i32(k%18u),i32((k/18u)%18u),i32(k/324u));
    if(skCube(T,c)){var value:array<f32,8>;cubeCase=skCase(j,T,c,&value);count+=mcIndexCount(cubeCase);}
    cases[k/256u]=cubeCase;
  }
  let offset=atomicAdd(&wgCount,count);
  workgroupBarrier();
  if(lane==0u){
    let total=atomicLoad(&wgCount);var b=0xffffffffu;
    if(total>0u){let r=atomicAdd(&args[4],total);if(r+total<=capacity){b=r;atomicAdd(&args[0],total);}else{atomicOr(&args[5],1u);}}
    wgBase=b;
  }
  let b=workgroupUniformLoad(&wgBase);if(b==0xffffffffu){return;}
  var at=b+offset;
  for(var k=lane;k<5832u;k+=256u){
    if(mcIndexCount(cases[k/256u])==0u){continue;}
    let c=o+vec3i(i32(k%18u),i32((k/18u)%18u),i32(k/324u));
    var value:array<f32,8>;let cubeCase=skCase(j,T,c,&value);let nt=mcIndexCount(cubeCase);
    for(var q=0u;q<nt;q+=3u){
      let va=skVertex(j,T,c,mcEdge(cubeCase,q),&value);let vb=skVertex(j,T,c,mcEdge(cubeCase,q+1u),&value);let vc=skVertex(j,T,c,mcEdge(cubeCase,q+2u),&value);
      // The table's winding (outward, counter-clockwise seen from the air), not the normals' vote.
      vertices[at]=va;vertices[at+1u]=vb;vertices[at+2u]=vc;
      at+=3u;
    }
  }
}`);
}

/** The skin's dispatches, in order. */
export function brickSkinDispatches(L: Pick<BrickLayout, "cap">, s: BrickSkinLayout): [string, [number, number, number]][] {
  return [["skClear", [1, 1, 1]], ["skThin", foldArgs(Math.max(1, L.cap.f))], ["skMark", [Math.ceil(s.budget / 64), 1, 1]], ["skField", [s.budget, 1, 1]], ["skMesh", [s.budget, 1, 1]]];
}
