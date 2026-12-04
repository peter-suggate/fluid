/**
 * The detail engine's allocator (brick-detail.ts), the parent side: every parent step, which mask tiles the fine
 * engine runs (brick-detail.wgsl.ts), chosen from the parent's census under a fixed budget, and the parent's state
 * about them. Six dispatches on the parent's layout, one pass, after the parent's step and before the fine one:
 *
 * - dtlClear: the last step's mask off (its actives' bits), its slot map and its seeds kept as the previous ones, the
 *   counters reset;
 * - dtlHeat: a workgroup a parent F brick (the F list's arguments). The candidates are the tiles the parent's census
 *   requires at h (its REQ bits: under the splash census a crossing tile that is thin or curved at R < 4h) with a
 *   surface cell this step (liquid within DETAIL_SURFACE cells of φ = 0): the features the parent draws worst. A
 *   tile's heat, its rank, is the deformation a step at its surface, dt ‖∇u‖ (the velocity gradient's Frobenius norm,
 *   its face differences between liquid cells: the air's extended velocity is no flow), its root mean square over the
 *   tile's surface cells (robust: one noisy cell does not rank a tile), held with a decay H = max(raw, H_last e^(−Δt/τ))
 *   counted only over the steps the tile holds water: a sheet that leaves a tile and comes back keeps its rank. Thin
 *   tiles (the census's thin trigger, its TRIG bit 8 + j) rank above every curved one, each class in four heat bins an
 *   octave from DETAIL_HEAT_LOW. A seed of the last DETAIL_MIN_ON steps keeps its place while its tile holds water (the
 *   top bin), and goes at once when its water leaves; an older seed competes as a candidate DETAIL_HOLD_BINS bins up;
 * - dtlThreshold: the histogram's cut, the hottest bins whose seeds fit the claims (the budget's whole claims,
 *   detailClaims), and the quota of the first bin that does not fit whole (its incumbents first, then its first
 *   newcomers to come);
 * - dtlMark: each chosen seed claims a whole block of DETAIL side tiles (detailClaimSide: 3³ about it, else the 2³ or
 *   the lone tile toward its surface's centroid; the side shrinks with the budget so that DETAIL_CLAIMS_MIN claims
 *   fit), never a cut claim: the seeds are at most the claims, so the claimed tiles fit the budget, and the fine
 *   engine's bricks are bounded by the claims' blocks (brickDetailPools); and the authored tiles (forced) on: a slot
 *   each in the map;
 * - dtlRing: each active's since (its activation step: fresh while under DETAIL_FRESH steps), core bit, and ring (its
 *   inactive container neighbours, a slot each for the nodes the edge's faces read); the tiles turned on (fresh list)
 *   and off (gone list) this step;
 * - dtlNodes: the parent's φ and faces on every slot's block that is not core (a core tile never reads them), and
 *   every active slot's parent pressure (its tile's C X: a floating component's gauge, pressure-floating.wgsl.ts).
 * Every store is the budget's size or the parent's pools' (the heat is a C slot's tiles', tagged with the tile), none
 * the container's but the mask's bit planes (3 bits a 4h tile).
 *
 * A brick is measured only where one of its tiles is required, census-triggered (NB_S_TRIG) or a seed; a brick with
 * none exits at once.
 *
 * Idle (BrickDetail: nothing on, no candidate, the fine engine empty, as its lagged receipts show): dtlIdle and dtlHeat
 * alone, the candidates counted and nothing marked, so the fine engine and its presentation need not run.
 */
import { BrickLayout, boxWGSL, brickAbiWGSL, foldArgs, resolveBox } from "./brick-abi";
import { brickOwnerWGSL } from "./brick-owner.wgsl";
import { CENSUS } from "./brick-census.wgsl";
import { DETAIL_BLOCK, DETAIL_FRESH, DETAIL_HASH_WGSL, DETAIL_META, brickDetailHash, brickDetailPlaneWords, brickDetailSrc, type BrickDetailLayout } from "./brick-detail.wgsl";

/** A cell is the parent's surface within this many cells (|φ| in h). */
export const DETAIL_SURFACE = 1.5;
/** The heat bins' floor: dt ‖∇u‖ = 1/64 (the deformation's Courant number at the parent's cell). A candidate is
 * admitted by the census (required) and a surface cell, never by its heat: the heat only ranks. */
export const DETAIL_HEAT_LOW = 1 / 64;
/** The heat's memory (s): a tile's rank decays with this e-folding over the steps it holds water. */
export const DETAIL_HEAT_TAU = 0.25;
/** A class's heat bins (four an octave above DETAIL_HEAT_LOW): the curved tiles', then the thin tiles'. */
export const DETAIL_BINS = 64;
/** Every bin: the curved class's, the thin class's, and the young seeds' (the top bin). */
export const DETAIL_ALL_BINS = 2 * DETAIL_BINS + 1;
/** A heat record's words (a C slot's tile): the heat and the tile + 1. */
export const DETAIL_HEAT_WORDS = 2;
/** A seed record's words: the tile + 1, its seed step, its claim's direction bits. */
export const DETAIL_SEED_WORDS = 3;
/** A seed keeps its place this many steps while its tile holds water (the fine engine's start from the parent's
 * state, DETAIL_FRESH steps of it, is paid once per claim, not per flicker). */
export const DETAIL_MIN_ON = 6;
/** The claims the budget holds at least: a claim's side is the largest (3, 2, 1) whose cube fits this many times. */
export const DETAIL_CLAIMS_MIN = 2;
/** The heat bins (a quarter octave each) an older seed gains: a newcomer must be 2^(HOLD/4) hotter to take its place. */
export const DETAIL_HOLD_BINS = 3;
/** The least undrawn volume (h cells: the particles' less the level set's, over a tile's cells with records) that
 * makes a tile thin: a cell's liquid (the particle skin's thin trigger, brick-detail-skin.wgsl.ts). */
export const DETAIL_THIN_MIN = 1;
/** The least share of a tile's particle volume undrawn that makes it thin (monsoon-market-awning, 2026-11-29: its
 * weir streams' tiles 0.3-1, the pond's and the bowls' resolved surfaces under 0.1 with 0.8-2.3 cells undrawn). */
export const DETAIL_THIN_SHARE = 0.25;
/** Records a cell of liquid (NBF_PARTICLE_SETTINGS.surfaceSamples). */
export const DETAIL_THIN_RECORDS = 8;
/** Σ raw² fixed point (a workgroup's u32 sums; a cell's raw held to 64, 64 cells a tile: under 2^28). */
const SQ_FIXED = 1024;

/** A claim's side (tiles an axis) for a heat budget: the largest of 3, 2, 1 that fits DETAIL_CLAIMS_MIN times. */
export function detailClaimSide(heatBudget: number): 1 | 2 | 3 {
  for (const s of [3, 2] as const) if (DETAIL_CLAIMS_MIN * s ** 3 <= heatBudget) return s;
  return 1;
}
/** The budget's claims: their side, how many whole claims fit the budget less the authored tiles, and the turn: the
 * claims a step may add past them (a dropped claim's bricks are free only after the step's claims, brickDetailPools),
 * a quarter of them, at least one. A step's new seeds are at most claims + turn less the last step's seeds. */
export function detailClaims(budget: number, forced: number) {
  const heat = Math.max(0, budget - forced), side = detailClaimSide(heat), claims = Math.floor(heat / side ** 3);
  return { side, claims, turn: claims > 0 ? Math.max(1, Math.ceil(claims / 4)) : 0 };
}

/** The allocator state's words (its own buffer). */
export function brickDetailAllocWords(d: BrickDetailLayout, parent: Pick<BrickLayout, "cap">, forced: number) {
  const cand = 8 * parent.cap.f, hash = brickDetailHash(d), seedWords = DETAIL_SEED_WORDS * Math.max(1, detailClaims(d.budget, forced).claims);
  const st = 0, hist = 16, histHeld = hist + DETAIL_ALL_BINS, candT = histHeld + DETAIL_ALL_BINS, candB = candT + cand, phash = candB + cand, pkeys = phash + 2 * hash;
  const psince = pkeys + d.budget, since = psince + d.budget, seeds = since + d.budget, pseeds = seeds + seedWords, heat = pseeds + seedWords;
  const forcedAt = heat + DETAIL_HEAT_WORDS * 512 * parent.cap.c;
  return { st, hist, histHeld, candT, candB, cand, phash, pkeys, psince, since, seeds, pseeds, heat, forced: forcedAt, words: forcedAt + Math.max(1, forced) };
}
/** The state words (ST). */
export const DETAIL_ST = { STEP: 0, CAND: 1, SELECTED: 2, PREV_ACTIVE: 3, PREV_SELECTED: 4, THRESHOLD: 5, QUOTA: 6, DTL: 8, TAKEN: 9, NEW: 10, QUOTA_NEW: 11, TAKEN_NEW: 12 } as const;

export interface BrickDetailAllocOptions {
  readonly dt_s: number;
  readonly h_m: number;
  /** The authored tiles (always on). */
  readonly forced: number;
}

/** The allocator's WGSL on the parent's layout: entry points dtlClear, dtlIdle, dtlHeat, dtlThreshold, dtlMark, dtlRing,
 * dtlNodes. Binds the parent's set, dir, φ, faces, pressure and census (its REQ bits), and the fine engine's src and dir. */
export function brickDetailAllocWGSL(parent: BrickLayout, d: BrickDetailLayout, o: BrickDetailAllocOptions): string {
  const s = brickDetailSrc(d), a = brickDetailAllocWords(d, parent, o.forced), H = brickDetailHash(d), M = DETAIL_META, ST = DETAIL_ST;
  const block3 = DETAIL_BLOCK ** 3, claims = detailClaims(d.budget, o.forced);
  return resolveBox(parent, /* wgsl */`
${brickAbiWGSL(parent, { set: { name: "nbSet", atomic: false }, dir: { name: "dir", atomic: false } })}
@group(0) @binding(0) var<storage,read> nbSet:array<u32>;
@group(0) @binding(1) var<storage,read> dir:array<u32>;
@group(0) @binding(2) var<storage,read> phi:array<u32>;
@group(0) @binding(3) var<storage,read> vel:array<f32>;
@group(0) @binding(4) var<storage,read_write> src:array<atomic<u32>>;
@group(0) @binding(5) var<storage,read_write> fdir:array<atomic<u32>>;
@group(0) @binding(6) var<storage,read_write> al:array<atomic<u32>>;
@group(0) @binding(7) var<storage,read> pres:array<f32>;
@group(0) @binding(8) var<storage,read> census:array<u32>;
${brickOwnerWGSL({ phi: "phi", vel: "vel", box: boxWGSL(parent) })}
${DETAIL_HASH_WGSL(H)}
const DT_TILES:vec3i=vec3i(${d.tiles.join(",")});const DT_B:u32=${d.budget}u;const DT_S:u32=${d.slots}u;const DT_H:u32=${H}u;
const DT_NF:u32=${o.forced}u;const DT_CAND:u32=${a.cand}u;const DT_SIDE:u32=${claims.side}u;const DT_SEEDS:u32=${claims.claims}u;const DT_NEWCAP:u32=${claims.claims + claims.turn}u;
const DT_PLANE:u32=${brickDetailPlaneWords(d)}u;const DT_R:f32=${d.factor}.0;
const DT_DT:f32=${o.dt_s};const DT_HM:f32=${o.h_m};const DT_TAU:f32=${DETAIL_HEAT_TAU};const DT_HLO:f32=${DETAIL_HEAT_LOW};const DT_SURF:f32=${DETAIL_SURFACE};
const DT_NBINS:u32=${DETAIL_ALL_BINS}u;const DT_HBINS:u32=${DETAIL_BINS}u;const DT_HW:u32=${DETAIL_HEAT_WORDS}u;const DT_SW:u32=${DETAIL_SEED_WORDS}u;
const DT_MINON:u32=${DETAIL_MIN_ON}u;const DT_HOLD:f32=${DETAIL_HOLD_BINS}.0;const DT_SQFIX:f32=${SQ_FIXED}.0;
const DT_CS:u32=${CENSUS.STRIDE}u;const DT_REQ:u32=${CENSUS.REQ}u;
const S_META:u32=${s.meta}u;const S_MAP:u32=${s.map}u;const S_KEYS:u32=${s.keys}u;const S_FRESH:u32=${s.fresh}u;const S_GONE:u32=${s.gone}u;const S_NODES:u32=${s.nodes}u;const S_PX:u32=${s.px}u;
const A_ST:u32=${a.st}u;const A_HIST:u32=${a.hist}u;const A_HISTH:u32=${a.histHeld}u;const A_CT:u32=${a.candT}u;const A_CB:u32=${a.candB}u;const A_PHASH:u32=${a.phash}u;
const A_PKEYS:u32=${a.pkeys}u;const A_PSINCE:u32=${a.psince}u;const A_SINCE:u32=${a.since}u;const A_SEEDS:u32=${a.seeds}u;const A_PSEEDS:u32=${a.pseeds}u;const A_HEAT:u32=${a.heat}u;const A_FORCED:u32=${a.forced}u;
fn dtIn(T:vec3i)->bool{return all(T>=vec3i(0))&&all(T<DT_TILES);}
fn dtIdx(T:vec3i)->u32{return u32(T.x+DT_TILES.x*(T.y+DT_TILES.y*T.z));}
fn dtTile(i:u32)->vec3i{let n=vec3u(DT_TILES);return vec3i(i32(i%n.x),i32((i/n.x)%n.y),i32(i/(n.x*n.y)));}
fn dtSt(k:u32)->u32{return atomicLoad(&al[A_ST+k]);}
// The parent's pressure on 4h tile T: its C X (projectC writes an h tile's as its liquid rows' mean), 0 off the pages.
fn dtParentX(T:vec3i)->f32{
  let p=T>>vec3u(3u);let cs=nbCSlotOfPage(p);
  if(cs==NB_NONE||nbCRec(cs,NB_REC_KEY)!=nbKey(p)){return 0.0;}
  return pres[NB_PRES_C_X+NB_STRIDE*cs+nbLocal(T)];
}
// The census's required bit of 4h tile T (its page's REQ words, censusImportance), false off the pages.
fn dtRequired(T:vec3i)->bool{
  let p=T>>vec3u(3u);let cs=nbCSlotOfPage(p);
  if(cs==NB_NONE||nbCRec(cs,NB_REC_KEY)!=nbKey(p)){return false;}
  let t=nbTileIndex(T);
  return ((census[DT_CS*cs+DT_REQ+(t>>5u)]>>(t&31u))&1u)!=0u;
}
fn dtMeta(k:u32)->u32{return atomicLoad(&src[S_META+k]);}
// The fine engine's mask planes in its dir (ST.DTL, written at bind).
fn dtDtl()->u32{return atomicLoad(&al[A_ST+${ST.DTL}u]);}
fn dtBit(p:u32,i:u32)->bool{return ((atomicLoad(&fdir[dtDtl()+p*DT_PLANE+(i>>5u)])>>(i&31u))&1u)!=0u;}
fn dtSetBit(p:u32,i:u32){atomicOr(&fdir[dtDtl()+p*DT_PLANE+(i>>5u)],1u<<(i&31u));}
fn dtClearBits(i:u32){let m=~(1u<<(i&31u));for(var p=0u;p<3u;p++){atomicAnd(&fdir[dtDtl()+p*DT_PLANE+(i>>5u)],m);}}
// Insert tile i into the slot map: its entry and whether this call put it there (false: it was there).
fn dtInsert(i:u32)->vec2u{
  var e=nbDtlHash(i);var k=0u;
  loop{
    if(k>=DT_H){return vec2u(NB_NONE,0u);}
    let r=atomicCompareExchangeWeak(&src[S_MAP+2u*e],0u,i+1u);
    if(r.exchanged){return vec2u(e,1u);}
    if(r.old_value==i+1u){return vec2u(e,0u);}
    if(r.old_value!=0u){e=(e+1u)&(DT_H-1u);k++;}
  }
}
// Tile i's slot in the previous step's map, NB_NONE without one.
fn dtPrevSlot(i:u32)->u32{
  var e=nbDtlHash(i);
  for(var k=0u;k<DT_H;k++){
    let key=atomicLoad(&al[A_PHASH+2u*e]);
    if(key==i+1u){return atomicLoad(&al[A_PHASH+2u*e+1u]);}
    if(key==0u){return NB_NONE;}
    e=(e+1u)&(DT_H-1u);
  }
  return NB_NONE;
}
// Tile i's record among the last step's seeds (at most the claims: a short list), NB_NONE if it was none.
fn dtPrevSeed(i:u32)->u32{
  let n=min(dtSt(${ST.PREV_SELECTED}u),DT_SEEDS);
  for(var k=0u;k<n;k++){if(atomicLoad(&al[A_PSEEDS+DT_SW*k])==i+1u){return k;}}
  return NB_NONE;
}

@compute @workgroup_size(64) fn dtlClear(@builtin(global_invocation_id) g:vec3u){
  let j=g.x;
  if(j<dtSt(${ST.PREV_ACTIVE}u)){
    let i=atomicLoad(&src[S_KEYS+j]);dtClearBits(i);
    atomicStore(&al[A_PKEYS+j],i);atomicStore(&al[A_PSINCE+j],atomicLoad(&al[A_SINCE+j]));
  }
  if(j<DT_SW*min(dtSt(${ST.SELECTED}u),DT_SEEDS)){atomicStore(&al[A_PSEEDS+j],atomicLoad(&al[A_SEEDS+j]));}
  if(j<DT_H){
    atomicStore(&al[A_PHASH+2u*j],atomicLoad(&src[S_MAP+2u*j]));atomicStore(&al[A_PHASH+2u*j+1u],atomicLoad(&src[S_MAP+2u*j+1u]));
    atomicStore(&src[S_MAP+2u*j],0u);
  }
  if(j<DT_NBINS){atomicStore(&al[A_HIST+j],0u);atomicStore(&al[A_HISTH+j],0u);}
}
// The counters after every thread's copies (dtlClear reads SELECTED for the seeds' copy): its own dispatch.
@compute @workgroup_size(1) fn dtlReset(){
  for(var k=0u;k<8u;k++){atomicStore(&src[S_META+k],0u);}
  atomicStore(&al[A_ST+${ST.PREV_SELECTED}u],min(dtSt(${ST.SELECTED}u),DT_SEEDS));
  atomicStore(&al[A_ST+${ST.CAND}u],0u);atomicStore(&al[A_ST+${ST.SELECTED}u],0u);atomicStore(&al[A_ST+${ST.TAKEN}u],0u);atomicStore(&al[A_ST+${ST.TAKEN_NEW}u],0u);atomicStore(&al[A_ST+${ST.NEW}u],0u);atomicAdd(&al[A_ST+${ST.STEP}u],1u);
}

// The idle step (BrickDetail's idle mode: no tile on, no candidate, the fine engine empty): the heat alone, its
// counters reset; the mask, the slot map and the previous step's words are left as the last full step left them, the
// state the fine engine (not stepped while idle) last read.
@compute @workgroup_size(64) fn dtlIdle(@builtin(global_invocation_id) g:vec3u){
  let j=g.x;
  if(j<DT_NBINS){atomicStore(&al[A_HIST+j],0u);atomicStore(&al[A_HISTH+j],0u);}
  if(j==0u){atomicStore(&al[A_ST+${ST.CAND}u],0u);atomicAdd(&al[A_ST+${ST.STEP}u],1u);}
}

var<workgroup> wgGo:u32;
var<workgroup> wgGoBits:atomic<u32>;
var<workgroup> wgWet:atomic<u32>;
var<workgroup> wgN:atomic<u32>;
var<workgroup> wgSq:array<atomic<u32>,8>;
var<workgroup> wgNs:array<atomic<u32>,8>;
var<workgroup> wgCen:array<atomic<u32>,24>;
var<workgroup> wgCells:array<u32,512>;
// The face and the vertex φ (h) by their owners (brick-owner.wgsl.ts): an F brick's storage holds them only where an
// h tile owns them; a tiered parent's 4h tiles inside an F brick leave it stale, and read raw it was a falling drop's
// heat.
fn dtFace(c:vec3i,a:u32)->f32{return nbFaceU(c,a);}
fn dtPhi(c:vec3i)->f32{return nbVertexPhi(c);}
@compute @workgroup_size(64) fn dtlHeat(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lane:u32){
  let g=nbGroup(wid);let live=g<nbListCount(NB_LIST_F_ALL);
  var s=0u;var o=vec3i(0);var trig=0u;if(live){s=nbListSlot(NB_LIST_F_ALL,g);o=nbFOrigin(s);trig=nbSet[NB_S_TRIG+s];}
  // Lane j < 8 holds tile j's census bits and its last seed record (the tail is the same lane's).
  var T=vec3i(0);var req=false;var ps=NB_NONE;
  if(live&&lane<8u){
    T=(o>>vec3u(2u))+vec3i(i32(lane&1u),i32((lane>>1u)&1u),i32(lane>>2u));
    if(dtIn(T)){
      req=dtRequired(T);ps=dtPrevSeed(dtIdx(T));
      if(req||ps!=NB_NONE||(((trig>>lane)|(trig>>(8u+lane)))&1u)!=0u){atomicOr(&wgGoBits,1u<<lane);}
    }
  }
  workgroupBarrier();
  if(lane==0u){wgGo=atomicLoad(&wgGoBits);}
  let go=workgroupUniformLoad(&wgGo);
  if(go==0u){return;}
  // The surface cells first, listed, then the lanes share them: a surface lies on few of a brick's cells, scattered
  // over the lanes' eight, and walked in place every lane waited on its SIMD's slowest (0.28 of 0.36 ms a step on
  // cm12-figure-6's parent, 2026-11-23). A tile holds water where a cell's φ is under 0.
  for(var j=0u;j<8u;j++){
    let l=lane+64u*j;let c=o+vec3i(i32(l&7u),i32((l>>3u)&7u),i32(l>>6u));
    let tl=(l&7u)/4u+2u*(((l>>3u)&7u)/4u)+4u*((l>>6u)/4u);
    if(((go>>tl)&1u)==0u||!nbInWallBox(c)){continue;}
    let p=dtPhi(c);
    if(p>=0.0){continue;}
    atomicOr(&wgWet,1u<<tl);
    if(p<=-DT_SURF||!nbCellOwnerH(c)){continue;}
    wgCells[atomicAdd(&wgN,1u)]=l;
  }
  workgroupBarrier();
  let n=atomicLoad(&wgN);
  for(var k=lane;k<n;k+=64u){
    let l=wgCells[k];let q=vec3i(i32(l&7u),i32((l>>3u)&7u),i32(l>>6u));let c=o+q;
    // The liquid's own gradient: a difference across b only to a liquid vertex, along a's own axis too (face a of
    // c + e_a has c + e_a for its corner; past the surface it is an air cell's face, which holds no flow, and the
    // difference would read a falling drop's speed as deformation).
    var sum=0.0;var wet=vec3<bool>(true);
    for(var b=0u;b<3u;b++){var e=vec3i(0);e[b]=1;wet[b]=nbInWallBox(c+e)&&dtPhi(c+e)<0.0;}
    for(var a=0u;a<3u;a++){
      let u0=dtFace(c,a);
      for(var b=0u;b<3u;b++){if(!wet[b]){continue;}var e=vec3i(0);e[b]=1;let du=dtFace(c+e,a)-u0;sum+=du*du;}
    }
    let raw=min(DT_DT*sqrt(sum)/DT_HM,64.0);
    let t=q>>vec3u(2u);let tl=u32(t.x+2*t.y+4*t.z);
    atomicAdd(&wgSq[tl],u32(round(raw*raw*DT_SQFIX)));atomicAdd(&wgNs[tl],1u);
    for(var a=0u;a<3u;a++){atomicAdd(&wgCen[3u*tl+a],u32(q[a]&3));}
  }
  workgroupBarrier();
  if(lane>=8u||((go>>lane)&1u)==0u){return;}
  let i=dtIdx(T);let step=dtSt(${ST.STEP}u);let ns=atomicLoad(&wgNs[lane]);
  // Water: a liquid vertex (the fine engine starts a tile from the parent's φ; spray records alone are not its liquid).
  let wet=((atomicLoad(&wgWet)>>lane)&1u)!=0u;
  var heat=0.0;if(ns>0u){heat=sqrt(f32(atomicLoad(&wgSq[lane]))/(DT_SQFIX*f32(ns)));}
  // The held heat decays over the steps the tile holds water only (a dry tile keeps its record as it was).
  let cs=nbCSlotOfPage(T>>vec3u(3u));
  if(cs!=NB_NONE){
    let at=A_HEAT+DT_HW*(512u*cs+nbTileIndex(T));
    var last=0.0;if(atomicLoad(&al[at+1u])==i+1u){last=bitcast<f32>(atomicLoad(&al[at]));}
    if(wet){heat=max(heat,last*exp(-DT_DT/DT_TAU));atomicStore(&al[at],bitcast<u32>(heat));atomicStore(&al[at+1u],i+1u);}
    else{heat=last;}
  }
  // The claim's direction (a side-2 or side-1 claim): toward the surface cells' centroid in the tile, a young seed's own.
  var dirs=0u;
  if(ns>0u){for(var a=0u;a<3u;a++){if(2u*atomicLoad(&wgCen[3u*lane+a])>=3u*ns){dirs|=1u<<a;}}}
  var bin=0u;
  if(ps!=NB_NONE&&step-atomicLoad(&al[A_PSEEDS+DT_SW*ps+1u])<DT_MINON){
    // A young seed: its place while its tile holds water, gone at once when it does not.
    if(!wet){return;}
    bin=DT_NBINS-1u;dirs=atomicLoad(&al[A_PSEEDS+DT_SW*ps+2u]);
  } else {
    if(!req||ns==0u){return;}
    let thin=((trig>>(8u+lane))&1u)!=0u;
    let hb=clamp(4.0*log2(max(heat,1.0e-30)/DT_HLO)+select(0.0,DT_HOLD,ps!=NB_NONE),0.0,f32(DT_HBINS-1u));
    bin=u32(hb)+select(0u,DT_HBINS,thin);
  }
  let k=atomicAdd(&al[A_ST+${ST.CAND}u],1u);
  if(k<DT_CAND){atomicStore(&al[A_CT+k],i);atomicStore(&al[A_CB+k],bin|(dirs<<16u));atomicAdd(&al[A_HIST+bin],1u);if(ps!=NB_NONE){atomicAdd(&al[A_HISTH+bin],1u);}}
}

@compute @workgroup_size(1) fn dtlThreshold(){
  // The bins whose seeds fit the claims whole, hottest first; the first that does not takes its quota (dtlMark, first come).
  var cut=DT_NBINS;var sum=0u;var quota=0u;
  for(var b=i32(DT_NBINS)-1;b>=0;b--){
    let n=atomicLoad(&al[A_HIST+u32(b)]);
    if(sum+n>DT_SEEDS){quota=DT_SEEDS-sum;break;}
    sum+=n;cut=u32(b);
  }
  // The partial bin's quota goes to its incumbents (last step's seeds) first, so the mask holds still at the budget.
  var held=0u;if(cut>0u&&cut<=DT_NBINS){held=min(quota,atomicLoad(&al[A_HISTH+cut-1u]));}
  atomicStore(&al[A_ST+${ST.THRESHOLD}u],cut);atomicStore(&al[A_ST+${ST.QUOTA}u],held);atomicStore(&al[A_ST+${ST.QUOTA_NEW}u],quota-held);
  atomicStore(&src[S_META+${M.THRESHOLD}u],cut);atomicStore(&src[S_META+${M.HOT}u],dtSt(${ST.CAND}u));
}

fn dtActivate(i:u32){
  let r=dtInsert(i);if(r.y==0u){return;}
  let k=atomicAdd(&src[S_META+${M.ACTIVE}u],1u);
  if(k<DT_B){atomicStore(&src[S_KEYS+k],i);atomicStore(&src[S_MAP+2u*r.x+1u],k);dtSetBit(0u,i);}
  else{atomicStore(&src[S_MAP+2u*r.x+1u],NB_NONE);atomicAdd(&src[S_META+${M.OVERFLOW}u],1u);}
}
@compute @workgroup_size(64) fn dtlMark(@builtin(global_invocation_id) g:vec3u){
  let j=g.x;
  if(j<min(dtSt(${ST.CAND}u),DT_CAND)){
    let word=atomicLoad(&al[A_CB+j]);let bin=word&0xffffu;let cut=dtSt(${ST.THRESHOLD}u);let i=atomicLoad(&al[A_CT+j]);
    let ps=dtPrevSeed(i);
    if(bin<cut){
      if(bin+1u!=cut){return;}
      if(ps!=NB_NONE){if(atomicAdd(&al[A_ST+${ST.TAKEN}u],1u)>=dtSt(${ST.QUOTA}u)){return;}}
      else if(atomicAdd(&al[A_ST+${ST.TAKEN_NEW}u],1u)>=dtSt(${ST.QUOTA_NEW}u)){return;}
    }
    // A newcomer within the turn: the last step's seeds' bricks (kept or dropped) and the new ones' fit the pool.
    if(ps==NB_NONE&&atomicAdd(&al[A_ST+${ST.NEW}u],1u)+dtSt(${ST.PREV_SELECTED}u)>=DT_NEWCAP){return;}
    let k=atomicAdd(&al[A_ST+${ST.SELECTED}u],1u);if(k>=DT_SEEDS){return;}
    let step=dtSt(${ST.STEP}u);let dirs=word>>16u;
    var since=step;if(ps!=NB_NONE){since=atomicLoad(&al[A_PSEEDS+DT_SW*ps+1u]);}
    atomicStore(&al[A_SEEDS+DT_SW*k],i+1u);atomicStore(&al[A_SEEDS+DT_SW*k+1u],since);atomicStore(&al[A_SEEDS+DT_SW*k+2u],dirs);
    // The whole claim: 3³ about the seed, or the 2³ (1) block toward its surface (turned inward at the container's walls).
    let T=dtTile(i);
    if(DT_SIDE==3u){for(var q=0u;q<27u;q++){let Q=T+nbNeighbourOffset(q);if(dtIn(Q)){dtActivate(dtIdx(Q));}}return;}
    var e=vec3i(0);
    for(var a=0u;a<3u;a++){e[a]=select(-1,1,((dirs>>a)&1u)!=0u);var Q=T;Q[a]+=e[a];if(!dtIn(Q)){e[a]=-e[a];}}
    for(var q=0u;q<DT_SIDE*DT_SIDE*DT_SIDE;q++){
      let Q=T+e*vec3i(i32(q&1u),i32((q>>1u)&1u),i32(q>>2u));
      if(dtIn(Q)){dtActivate(dtIdx(Q));}
    }
    return;
  }
  if(j>=DT_CAND&&j-DT_CAND<DT_NF){dtActivate(atomicLoad(&al[A_FORCED+j-DT_CAND]));}
}

@compute @workgroup_size(64) fn dtlRing(@builtin(global_invocation_id) g:vec3u){
  let j=g.x;let step=dtSt(${ST.STEP}u);
  if(j<min(dtMeta(${M.ACTIVE}u),DT_B)){
    let i=atomicLoad(&src[S_KEYS+j]);let T=dtTile(i);
    let ps=dtPrevSlot(i);let was=ps<dtSt(${ST.PREV_ACTIVE}u);
    let since=select(step,atomicLoad(&al[A_PSINCE+min(ps,DT_B-1u)]),was);
    atomicStore(&al[A_SINCE+j],since);
    if(!was){let f=atomicAdd(&src[S_META+${M.FRESH}u],1u);if(f<DT_B){atomicStore(&src[S_FRESH+f],i);}}
    let fresh=step-since<${DETAIL_FRESH}u;
    if(fresh){dtSetBit(1u,i);}
    // Core is on, not fresh, every in-container neighbour on: a fresh tile reads its node block (α 0, the parent's
    // state), so dtlNodes must write it. A fresh core tile (a new claim's centre) once read an unwritten block: φ 0
    // and velocity 0 over the whole tile, a plateau the advection keeps (the dam's 100 mm blocks, lod/d1 2026-12-04).
    var core=!fresh;
    for(var k=0u;k<27u;k++){
      let Q=T+nbNeighbourOffset(k);if(!dtIn(Q)){continue;}
      let q=dtIdx(Q);if(q==i||dtBit(0u,q)){continue;}
      core=false;
      let r=dtInsert(q);if(r.y==0u){continue;}
      let n=atomicAdd(&src[S_META+${M.RING}u],1u);
      if(DT_B+n<DT_S){atomicStore(&src[S_KEYS+DT_B+n],q);atomicStore(&src[S_MAP+2u*r.x+1u],DT_B+n);}
      else{atomicStore(&src[S_MAP+2u*r.x+1u],NB_NONE);atomicAdd(&src[S_META+${M.OVERFLOW}u],1u);}
    }
    if(core){dtSetBit(2u,i);}
  }
  if(j<dtSt(${ST.PREV_ACTIVE}u)){
    let i=atomicLoad(&al[A_PKEYS+j]);
    if(!dtBit(0u,i)){let k=atomicAdd(&src[S_META+${M.GONE}u],1u);if(k<DT_B){atomicStore(&src[S_GONE+k],i);}}
  }
}

@compute @workgroup_size(64) fn dtlNodes(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lane:u32){
  let slot=nbGroup(wid);
  if(slot==0u&&lane==0u){
    atomicStore(&al[A_ST+${ST.PREV_ACTIVE}u],min(dtMeta(${M.ACTIVE}u),DT_B));
    atomicStore(&src[S_META+${M.STEP}u],dtSt(${ST.STEP}u));
  }
  if(slot<DT_B){if(slot>=min(dtMeta(${M.ACTIVE}u),DT_B)){return;}}
  else if(slot>=DT_B+min(dtMeta(${M.RING}u),DT_S-DT_B)){return;}
  let i=atomicLoad(&src[S_KEYS+slot]);
  if(slot<DT_B&&lane==0u){atomicStore(&src[S_PX+slot],bitcast<u32>(dtParentX(dtTile(i))));}
  if(slot<DT_B&&dtBit(2u,i)){return;}
  let base=4*dtTile(i)-vec3i(1);
  for(var n=lane;n<${block3}u;n+=64u){
    let v=base+vec3i(i32(n%${DETAIL_BLOCK}u),i32((n/${DETAIL_BLOCK}u)%${DETAIL_BLOCK}u),i32(n/${DETAIL_BLOCK ** 2}u));
    let at=S_NODES+4u*(${block3}u*slot+n);
    atomicStore(&src[at],bitcast<u32>(nbVertexPhi(v)*DT_R));
    for(var a=0u;a<3u;a++){atomicStore(&src[at+1u+a],bitcast<u32>(nbFaceU(v,a)));}
  }
}`);
}

/** The idle step's dispatches (BrickDetailAlloc.encode idle): the heat alone. */
export function brickDetailIdleDispatches(parent: Pick<BrickLayout, "cap">): Record<string, [number, number, number]> {
  return { dtlIdle: [Math.ceil(DETAIL_ALL_BINS / 64), 1, 1], dtlHeat: foldArgs(Math.max(1, parent.cap.f)) };
}

/** The allocator's dispatches (workgroups), in order. */
export function brickDetailAllocDispatches(parent: Pick<BrickLayout, "cap">, d: BrickDetailLayout, forced: number): Record<string, [number, number, number]> {
  const a = brickDetailAllocWords(d, parent, forced), H = brickDetailHash(d);
  const g = (n: number): [number, number, number] => [Math.max(1, Math.ceil(n / 64)), 1, 1];
  return {
    dtlClear: g(Math.max(H, d.budget, DETAIL_SEED_WORDS * Math.max(1, detailClaims(d.budget, forced).claims), DETAIL_ALL_BINS)),
    dtlReset: [1, 1, 1],
    // Its pool's bound; encoded indirectly over the parent's F list (BrickDetailAlloc.encode).
    dtlHeat: foldArgs(Math.max(1, parent.cap.f)),
    dtlThreshold: [1, 1, 1],
    dtlMark: g(a.cand + forced),
    dtlRing: g(d.budget),
    dtlNodes: foldArgs(d.slots),
  };
}
