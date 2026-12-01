/**
 * The real D (lane E, before M3): NB-FLIP's uniform-region heat, spread and deep tiers on the brick engine, with the
 * frame plan's certificate they read (localSpeed and tileError). The old modules, as resolved for the dam
 * (fluid-scratch/lane-f/wgsl-dam: 035-Uniform_region_work_heat.wgsl heat l.1000, spread l.1139, deep l.1170;
 * 009-Uniform_mixed_frame_plan.wgsl seedJob l.2122, dilate0..2 l.2162; uniform-mixed-frame-plan.ts localSpeed l.269,
 * tileErrorOf l.357), error mode, coldSurface "still", holds on. The words are the census buffer's (brick-census.wgsl.ts
 * CENSUS.TC, HEAT4, REG; RG a region's), the header's H 249..255 (CENSUS_H).
 *
 * Passes, a step's head (tiered only; all-h keeps D = 0, it has no tiers to hold):
 * - regionHeat (after censusBegin): heat, a workgroup a region (C_ALL X8: workgroup r is octant r of the page), a lane a
 *   tile (the activity heat's max), lane 0 the region's state. Separate: the spread reads every neighbour's heat.
 * - regionSpread: spread, a lane a region (C_ALL G8: eight pages a workgroup). Separate: the deep pass reads every
 *   neighbour's tier.
 * - the head's deep runs in censusCoarse (cfg.w = 1), which already follows the spread's barrier.
 * - censusDecide keeps a deep tile's CC_DECIDED and CC_STATIC bits and updates the activity heat (HEAT4).
 * After the transfer (the old frame computes its certificate on the remapped velocity):
 * - certCoarse: localSpeed of the 4h tiles, a workgroup a region (C_ALL X8), a lane a tile; its workgroups e below
 *   C_ENTER's count also take entering page e's claim (rhPromote HOT of the 4^3 regions about it, its own regions'
 *   state reset as the old free region's, its activity heat 0). Separate from certFine: F_ALL's X8 triple is another
 *   list (one launch would need an F-then-C X8 triple).
 * - certFine: localSpeed of the h tiles, a workgroup a tile (F_ALL X8), a lane a cell (its 125 vertices staged once).
 * - certError: the support closure (seedJob's liquid seed and the three separable dilations, here on a region's
 *   10^3-tile neighbourhood in workgroup memory), tileErrorOf with its packed copy (CENSUS.DEF: the deformation and
 *   error, the page key + 1 as the block word, the width; the next step's census reads it, tuDeformation) and the
 *   heat's per-region reductions (a workgroup a region, C_ALL X8, a lane a tile), then the deep pass after the claims
 *   (lane 0). Separate: it reads its neighbours' certFine and certCoarse words.
 * All-h (no heat, D = 0) runs certFine and certError with cfg.w = 1 at the transfer's place: the packed copy alone.
 * setTransferList (cfg.w = 1) promotes each listed tile's region WARM (the remap's rhPromoteWarm).
 *
 * Verbatim: every rule and its arithmetic. Deviations, all stated:
 * - No cold freeze (coordinator, 2026-11-15): umColdError and umColdTermOf are identically 0, so the discarded
 *   correction, the frozen speed and the cold acceleration term are 0 (rhColdSpeed 0: rhBulkAcceleration adds
 *   0 x gradient, which keeps its NaN for an infinite gradient as the old sum did).
 * - pressureDelta is lane P's PDELTA (pmgC, brick-abi.md "PDELTA"), Delta(p / rho), so the heat's factor is dt^2 / h^2
 *   (the old dt^2 / (rho h^2) on Delta p). Without P's composite solver it is +Inf: every relevant region fails HOT.
 * - The residual floor is the brick solver's tolerance, 0.05 1/s (the old band's min(target, 0.05)).
 * - The host force (rh.force: an invalidation or a generation change) is the first heat after boot (HEAT_FORCED = 0);
 *   scene edits and bodies fail at M2 (censusBegin): trigger 8 never fires. Trigger 16 is this step's drop (lane F's
 *   M4, brick-source.wgsl.ts nbSourceRegion); inflow is not ported.
 * - The activity heat (the old particleHeat) is one word a tile, every tile's (HEAT4), updated in censusDecide by
 *   the old rule (lHeatNow's: max(max(0, H - 4 dt), 2 where the need rule triggers)); on tiles with an F slot it is the
 *   same rule on the same TRIG as F's FT_H, which restarts when F initialises a slot, where HEAT4 continues.
 * - A free region's reset (heat's live == 0 branch) runs when its page enters (certCoarse on C_ENTER), the only time a
 *   free region becomes live; the region's own claim promotion is the same words' HOT.
 * - Open masks are all cells (no solids at M2, as the census's umCensusOpenCells): the reader is the support closure.
 * - Counters only where they feed a decision or a gate (HEAT_DEEP, HEAT_COLD); the diagnostic state words 9..15 drop.
 * - Regions are the lattice's (rgInLattice): a page beyond it (the reach ring across a closed wall) holds no lattice
 *   tile, and its regions take no heat, spread, deep or count, as the old region lattice had none there. Past the box's
 *   walls is past the lattice (lane W3, 2026-12-01): a region wholly in a padded lattice's padding is none either.
 */
import { BRICK_SOURCE_BINDING, BRICK_SOURCE_WGSL } from "./brick-source.wgsl";
import { ARGS, BOX_TOKEN, BrickLayout, LIST } from "./brick-abi";
import { brickCalmCertSchedule } from "./brick-calm.wgsl";
import type { BrickBodiesFrame } from "./bodies-binding.wgsl";
import { CFG, type BrickBinding, type BrickKernel } from "./brick-kernel";
import { CENSUS, CENSUS_FORMULAS, CENSUS_HOOKS, CENSUS_OWNER, CENSUS_REGION, censusKernel, censusPlanWGSL } from "./brick-census.wgsl";
import { uniformTileFineDefectWGSL, uniformTileSurfaceRateWGSL } from "../uniform/uniform-tile-update-error";

const setRW: BrickBinding = { name: "set", kind: "rw", type: "array<atomic<u32>>" };
const dirRO: BrickBinding = { name: "dir", kind: "ro", type: "array<u32>" };
const velRO: BrickBinding = { name: "vel", kind: "ro", type: "array<f32>" };
const phiRO: BrickBinding = { name: "phi", kind: "ro", type: "array<u32>" };
const censusRW: BrickBinding = { name: "census", kind: "rw", type: "array<u32>" };
const pmgRO: BrickBinding = { name: "pmgC", kind: "ro", type: "array<f32>" };
const dirRW: BrickBinding = { name: "dir", kind: "rw", type: "array<atomic<u32>>" };
// regionStill's dir with the lean reads: read-write but not atomic. Its only writes are each workgroup's own page's CLASS
// word (lane 0), which no other workgroup of the pass reads, so every load (page words, records) takes the plain path.
const dirPlainRW: BrickBinding = { name: "dir", kind: "rw", type: "array<u32>" };
/** RG.BITS' still bit (still-tank A): regionHeat's, a region nothing triggered whose still test held. */
export const RG_STILL_BIT = 32768;
/** Still-tank A on (default). NB_BRICK_STILL=0 (the A/B gates) leaves regionStill out: no page is STILL, so C_ACT is
 * C_ALL and every pass runs as before. */
export const BRICK_STILL = !(typeof process !== "undefined" && process.env?.NB_BRICK_STILL === "0");
/** Deep hold (lane L4, M3a) on (default, with still-tank A). NB_BRICK_DEEP=0 (the A/B gates) emits none of its words or
 * tests: no page is DEEP, C_LS is C_ACT and every pass runs as before. */
export const BRICK_DEEP = BRICK_STILL && !(typeof process !== "undefined" && process.env?.NB_BRICK_DEEP === "0");
/** The deep hold's rule: DEEP_DWELL consecutive heads under the BULK16 velocity threshold to enter, under
 * DEEP_LEAVE x the threshold to stay (uniform-bulk-tier.ts bulkScan's test: 0.1 speed + 0.002 h / dt). */
export const DEEP_HOLD = { dwell: 30, leave: 2, relative: 0.1, floorH: 0.002, reachCells: 8 } as const;

/** The heat's constants (uniform-region-heat.ts): the fade (2 / 0.5 s), the freeze budgets, the still words. */
export const REGION_HEAT = { fadeSeconds: 0.5, residual: 0.05, stillRoundoff: 256, stillH: 0.01, holdFrames: 2 } as const;

export interface RegionHeatOptions {
  /** pmgC's PDELTA word (mgLayout(L).PDELTA) when the solver publishes it; absent: pressureDelta is +Inf. */
  readonly pdelta?: number;
  /** The scene's rigid bodies' frame: the calm certificate's body rule (brick-calm.wgsl.ts CALM_CERT) binds them. */
  readonly bodies?: BrickBodiesFrame;
}

/** The region passes' lean reads (lane H3), on by default. They compute the same words with fewer, independent reads:
 * regionHeat's hood takes each of a region's 125 tile corners once (not each tile's eight: up to 512), regionSpread and
 * regionStill look a page's slot up once for all its regions (not one walk a region), and regionStill reads dir plainly.
 * NB_BRICK_REGION_LEAN=0 (the step-for-step regression's reference) builds the walks as before; read at each build. */
export function brickRegionLean(): boolean {
  return !(typeof process !== "undefined" && process.env?.NB_BRICK_REGION_LEAN === "0");
}

/** The certificate's page list (the census cut, lane H2): C_LIVE, or C_ALL with NB_BRICK_LIVE=0 (read at each build,
 * so one process can A/B it). */
export function brickCertList(): number {
  return typeof process !== "undefined" && process.env?.NB_BRICK_LIVE === "0" ? LIST.C_ALL : LIST.C_LIVE;
}

export function brickRegionHeatKernels(L: BrickLayout, opt: RegionHeatOptions = {}) {
  const base = [CFG, setRW, dirRO, velRO, phiRO, censusRW];
  const SHARED = CENSUS_OWNER + CENSUS_HOOKS + CENSUS_FORMULAS + censusPlanWGSL() + CENSUS_REGION;
  const k = (label: string, body: string, extra: readonly BrickBinding[] = []): BrickKernel => censusKernel(L, label, [...base, ...extra], SHARED + body);
  const lean = brickRegionLean();

  // The census cut (lane H2): certCoarse and certError run over C_LIVE (C_ALL less the HOLD pages, whose words they
  // hold); NB_BRICK_LIVE=0 (the A/B regressions) runs them over C_ALL as before.
  const CERT_LIST = brickCertList() === LIST.C_LIVE ? "NB_LIST_C_LIVE" : "NB_LIST_C_ALL";
  // heat (l.1000): a workgroup a region, a lane a tile (the activity heat's max), lane 0 the region.
  const pd = opt.pdelta;
  const regionHeat = k("regionHeat", BRICK_SOURCE_WGSL + /* wgsl */`
const RH_UNKNOWN:f32=3.0e38;
const RH_MAX:f32=3.402823e38;
const RH_ONE_FRAME:u32=0x227u;
const RH_WARM_FRAME:u32=0x5c0u;
const RH_HELD_HOT:u32=0x26u;
const RH_HELD_WARM:u32=0x1c0u;
const RH_HOLD_FRAMES:u32=${REGION_HEAT.holdFrames}u;
const RH_RESIDUAL:f32=${REGION_HEAT.residual};
const RH_STILL:u32=${RG_STILL_BIT}u;
fn rhFreezeBudget(submerged:bool,fine:bool)->f32{return select(select(0.08,0.02,fine),0.08,submerged);}
fn rhSpeed(word:u32)->f32{
  if(word==0u){return 0.0;}if(word==0xffffffffu){return 3.402823e38;}
  return abs(bitcast<f32>(select(~word,word^0x80000000u,(word&0x80000000u)!=0u)));
}
fn rhF(w:u32)->f32{return bitcast<f32>(census[w]);}
// pressureDelta (lane P's PDELTA), +Inf where it is not published (a runtime word: WGSL refuses a constant Inf).
fn rhPressureDelta(cs:u32,r:u32)->f32{${pd === undefined ? "return bitcast<f32>(0x7f800000u|(census[rgAt(cs,r)+RG_KEY]&0u));" : `return pmgC[${pd}u+8u*cs+r];`}}
var<workgroup> wgGo:u32;
var<workgroup> hParticle:atomic<u32>;
var<workgroup> hLive:atomic<u32>;
var<workgroup> hFine:atomic<u32>;${BRICK_DEEP ? `
var<workgroup> hHollow:atomic<u32>;
// Deep hold: tile i of slot cs is interior: 4h (no h bit, no F brick), open${L.staticTiles ? ", no static tile" : ""}, its eight C corners under 0.
// rhOpen is all but the corners.
fn rhOpen(cs:u32,i:u32)->bool{
  let t=xTileOf(cs,i);
  if(nbTileH(cs,i)||nbFSlotOfBrick(t>>vec3u(1u))<NB_SEAM||(phi[NB_PHI_C_FLAGS+NB_STRIDE*cs+i]&NB_FLAG_OPEN)==0u){return false;}${L.staticTiles ? `
  if(nbTileClosed(t)||nbTileInexact(t)){return false;}` : ""}
  return true;
}${lean ? `
var<workgroup> hStop:u32;
// The region is hollow where one of its tiles is not interior: where a tile is not open, or where a corner of one of
// its tiles is not under 0. Its tiles' corners are its 5^3 vertices (each tile's eight overlap), so each is read once:
// vertex m (x fastest) of the region whose first tile is o and whose lattice tiles are o + [0, n), a corner of one of
// them where it lies in o + [0, n] (true: no corner, nothing to test).
fn rhCorner(o:vec3i,n:vec3i,m:u32)->bool{
  let d=vec3i(i32(m%5u),i32((m/5u)%5u),i32(m/25u));
  if(m>=125u||any(n<=vec3i(0))||any(d>n)){return true;}
  return ncLoadCorner(4*(o+d))<0.0;
}` : `
fn rhInterior(cs:u32,i:u32)->bool{
  if(!rhOpen(cs,i)){return false;}
  let t=xTileOf(cs,i);
  for(var k=0u;k<8u;k++){if(!(ncLoadCorner(4*(t+vec3i(i32(k&1u),i32((k>>1u)&1u),i32(k>>2u))))<0.0)){return false;}}
  return true;
}`}` : ""}
@compute @workgroup_size(64) fn regionHeat(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lane:u32){
  ncInit();
  let g=nbGroup(wid);let e=g>>3u;let r=g&7u;
  if(lane==0u){wgGo=select(0u,1u,e<nbListCount(NB_LIST_C_ALL));atomicStore(&hParticle,0u);atomicStore(&hLive,0u);atomicStore(&hFine,0u);${BRICK_DEEP ? "atomicStore(&hHollow,0u);" : ""}}
  if(workgroupUniformLoad(&wgGo)==0u){return;}
  let cs=nbListSlot(NB_LIST_C_ALL,e);
  {let i=rgTile(r,lane);if(nbTileInLattice(xTileOf(cs,i))){
    atomicMax(&hParticle,census[NC_S*cs+RG_HEAT4+i]);atomicAdd(&hLive,1u);if(nbTileH(cs,i)){atomicStore(&hFine,1u);}${BRICK_DEEP ? `
    if(!${lean ? "rhOpen" : "rhInterior"}(cs,i)){atomicStore(&hHollow,1u);}` : ""}
  }}
  workgroupBarrier();${BRICK_DEEP && lean ? `
  // The corners, the even vertices and then the odd, each half only while the region is not already hollow.
  {let o=xTileOf(cs,rgTile(r,0u));let n=clamp((${BOX_TOKEN}+vec3i(3))/4-o,vec3i(0),vec3i(4));
   for(var b=0u;b<2u;b++){
     if(lane==0u){hStop=atomicLoad(&hHollow);}
     if(workgroupUniformLoad(&hStop)!=0u){break;}
     if(!rhCorner(o,n,2u*lane+b)){atomicStore(&hHollow,1u);}
     workgroupBarrier();
   }}` : ""}
  if(lane!=0u||!rgInLattice(rgCoord(cs,r))){return;}
  let dt=ncDt();let hInverse=1.0/ncH();
  let gv=vec3f(nbRingF(cfg.x,NB_RING_GRAVITY),nbRingF(cfg.x,NB_RING_GRAVITY+1u),nbRingF(cfg.x,NB_RING_GRAVITY+2u));
  let gl=length(gv);let down=select(vec3f(0.0),gv/gl,gl>0.0);
  let pressureFactor=dt*dt*hInverse*hInverse;
  let horizon=${REGION_HEAT.fadeSeconds}/max(dt,1e-30);
  let stillStep=${REGION_HEAT.stillRoundoff}.0*exp2(-23.0)*dt*dt*gl*hInverse;
  let at=rgAt(cs,r);let key=rgKey(cs);${BRICK_DEEP ? `
  // Deep hold: the region's interior bit (RG_HOOD bit 0; the dwell bits stand).
  census[at+RG_HOOD]=(census[at+RG_HOOD]&~1u)|select(1u,0u,atomicLoad(&hHollow)!=0u);` : ""}
  // The certificate (certError's reductions), or none: no certificate of this page yet (it entered after the last
  // one) is the old invalid tile, unknown error and every live tile a class 2 reader.
  let valid=census[at+RG_CKEY]==key;
  var error=RH_MAX;var normal=RH_MAX;var acceleration=RH_MAX;var relevant=atomicLoad(&hLive);var readerClass=2u;var fine=atomicLoad(&hFine)!=0u;
  if(valid){
    error=rhF(at+RG_ERROR);normal=rhF(at+RG_RATE);acceleration=rhF(at+RG_ACCEL);
    relevant=census[at+RG_RELEVANT];readerClass=census[at+RG_CLASS];fine=census[at+RG_FINE]!=0u;
  }
  let submerged=readerClass==1u;
  var trigger=0u;
  if(atomicLoad(&nbSet[NB_H_HEAT_FORCED])==0u){trigger|=1u;}
  if(census[at+RG_KEY]!=key){trigger|=2u;}
  census[at+RG_KEY]=key;
  {let pending=census[at+RG_PENDING];if(pending>=2u){trigger|=4u;}else if(pending!=0u){trigger|=256u;}census[at+RG_PENDING]=0u;}
  // A region this step's drop reaches (l.377, lane F's M4): its centre within the region's half diagonal and a tile.
  if(nbSourceRegion(rgCoord(cs,r))){trigger|=16u;}
  // A region that ran non-COLD last step was refreshed then.
  let refreshed=census[at+RG_TIER]!=0u;
  var displacement=rhF(at+RG_DISP);if(refreshed){displacement=0.0;}
  // Still-tank A: a region nothing triggered is still (RH_STILL), the old COLD freeze's: the coldSurface test
  // (256 ulps a step, 0.01 h since the last trigger) at the surface, the freeze budget on the displacement (its frozen
  // term the discarded correction below) where submerged. regionStill freezes a page whose 3^3 pages' regions are all
  // COLD and still.
  // Still-tank A: the discarded correction of the region's last projection as a STILL page (pressureProjectC; 0 where
  // it was live), read once.
  let discarded=rhF(at+RG_FROZEN);census[at+RG_FROZEN]=0u;
  var speed=0.0;if(valid){for(var k=0u;k<6u;k++){speed=max(speed,rhSpeed(census[at+RG_VEL+k]));}}
  var detail=2.0;
  if(!(error<RH_UNKNOWN)){trigger|=32u;}else{detail=dt*error*hInverse/0.08;if(detail>1.0){trigger|=2048u;}}
  var dp=rhPressureDelta(cs,r);
  if((census[at+RG_BITS]&RH_ONE_FRAME)!=0u){dp=0.0;}
  var projected=0.0;
  if(!(speed<=RH_UNKNOWN)||!(dp<=RH_UNKNOWN)){if(relevant!=0u){trigger|=32u;}}
  else{
    if(relevant!=0u){
      let surface=dt*normal*hInverse;
      let momentum=dt*sqrt(max(0.0,2.0*acceleration*displacement*hInverse))+dt*dt*acceleration*hInverse;
      let pressure=pressureFactor*dp;let frozen=dt*(discarded+select(0.0,0.0,submerged))*hInverse;
      let floor=RH_RESIDUAL*dt;
      displacement+=max(0.0,surface+momentum+pressure+frozen-floor);
      if(refreshed){let n=horizon;projected=n*max(0.0,surface+pressure+frozen-floor)+0.5*n*n*momentum;}
      // coldSurface "still": the head H is the liquid's extent along gravity at the last spread.
      {let along=i32(round(dot(vec3f(rgCoord(cs,r)),down)));
       atomicMax(&nbSet[NB_H_STILL_HIGH],u32(32768+along));atomicMax(&nbSet[NB_H_STILL_LOW],u32(32768-along));
       atomicMax(&nbSet[NB_H_STILL_TRAVEL],bitcast<u32>(min(dt*speed*hInverse,3.0e38)));}
      let head=16.0*f32(max(1u,atomicLoad(&nbSet[NB_H_STILL_EXTENT])));
      let omitted=surface+momentum+pressure+frozen;let still=rhF(at+RG_STILL)+omitted;
      census[at+RG_STILL]=bitcast<u32>(still);
      if(!submerged&&(!(omitted<=stillStep*head)||!(still<=${REGION_HEAT.stillH}))){trigger|=64u;}
    }
    if(max(displacement,projected)>rhFreezeBudget(submerged,fine)){trigger|=64u;}
  }
  {
    let held=census[at+RG_HOLDS];let hotLeft=held&65535u;let warmLeft=held>>16u;
    if(hotLeft>0u){trigger|=512u;}if(warmLeft>0u){trigger|=1024u;}
    let nextHot=select(hotLeft-min(hotLeft,1u),RH_HOLD_FRAMES,(trigger&RH_HELD_HOT)!=0u);
    let nextWarm=select(warmLeft-min(warmLeft,1u),RH_HOLD_FRAMES,(trigger&RH_HELD_WARM)!=0u);
    census[at+RG_HOLDS]=nextHot|(nextWarm<<16u);
  }
  if(trigger!=0u){displacement=0.0;census[at+RG_STILL]=0u;}
  var value=max(0.0,rhF(at+RG_HEAT)-(2.0/${REGION_HEAT.fadeSeconds})*dt);
  if((trigger&24u)!=0u){value=2.0;}
  if((trigger&2048u)!=0u){value=max(value,min(2.0,1.0+5.0*(detail-1.0)));}
  value=max(value,bitcast<f32>(atomicLoad(&hParticle)));
  if(relevant==0u&&(trigger&24u)==0u){value=0.0;}
  census[at+RG_HEAT]=bitcast<u32>(value);census[at+RG_DISP]=bitcast<u32>(displacement);
  census[at+RG_BITS]=trigger|select(0u,4096u,relevant!=0u)|select(0u,8192u,submerged)|select(0u,16384u,fine)|select(0u,RH_STILL,trigger==0u);
}`, pd === undefined ? [BRICK_SOURCE_BINDING] : [pmgRO, BRICK_SOURCE_BINDING]);

  // spread (l.1139): a lane a region, eight pages a workgroup (G8: lane = 8 page + region).
  const regionSpread = k("regionSpread", /* wgsl */`
fn rhLevel(at:u32)->f32{
  let bits=census[at+RG_BITS];var level=bitcast<f32>(census[at+RG_HEAT]);
  if((bits&0x227u)!=0u){level=2.0;}else if((bits&0x5c0u)!=0u){level=max(level,0.75);}
  return level;
}
@compute @workgroup_size(64) fn regionSpread(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  let g=nbGroup(wid);
  if(g==0u&&lid==0u){
    let high=atomicLoad(&nbSet[NB_H_STILL_HIGH]);let low=atomicLoad(&nbSet[NB_H_STILL_LOW]);
    if(high!=0u){atomicStore(&nbSet[NB_H_STILL_EXTENT],high+low-65535u);}
    atomicStore(&nbSet[NB_H_HEAT_FORCED],1u);
  }
  let e=8u*g+(lid>>3u);if(e>=nbListCount(NB_LIST_C_ALL)){return;}
  let cs=nbListSlot(NB_LIST_C_ALL,e);let r=lid&7u;let at=rgAt(cs,r);
  let c=rgCoord(cs,r);if(!rgInLattice(c)){return;}
  let own=rhLevel(at);var level=own;
  let bits=census[at+RG_BITS];
  let stillSurface=(bits&12288u)==4096u;
  if(stillSurface&&!(bitcast<f32>(atomicLoad(&nbSet[NB_H_STILL_TRAVEL]))<16.0)){level=max(level,0.5);}
  let halo=(bits&4096u)!=0u&&(bits&8192u)==0u&&(bits&16384u)!=0u;${lean ? `
  // The 3^3 regions about c lie in the 2^3 pages from (c - 1) / 2: each page's slot looked up once (rgOf's walk).
  let lo=(c-vec3i(1))>>vec3u(1u);var ps:array<u32,8>;
  for(var j=0u;j<8u;j++){ps[j]=nbCSlotOfPage(lo+vec3i(i32(j&1u),i32((j>>1u)&1u),i32(j>>2u)));}` : ""}
  for(var k=0u;k<27u;k++){
    if(k==13u){continue;}${lean ? `
    let R=c+vec3i(i32(k%3u),i32((k/3u)%3u),i32(k/9u))-vec3i(1);if(!rgInLattice(R)){continue;}
    let J=(R>>vec3u(1u))-lo;let s=ps[u32(J.x)|(u32(J.y)<<1u)|(u32(J.z)<<2u)];if(s==NB_NONE){continue;}
    let n=rgAt(s,u32(R.x&1)|(u32(R.y&1)<<1u)|(u32(R.z&1)<<2u));` : `
    let n=rgOf(c+vec3i(i32(k%3u),i32((k/3u)%3u),i32(k/9u))-vec3i(1));if(n==NB_NONE){continue;}`}
    let nl=rhLevel(n);
    if(stillSurface&&nl>0.0){level=max(level,0.5);}
    if(nl>=1.0&&halo){level=max(level,0.5*nl);}
  }
  let tier=select(select(0u,1u,level>0.0),2u,own>=1.0);
  census[at+RG_TIER]=tier;
  if(tier==0u){atomicAdd(&nbSet[NB_H_HEAT_COLD],1u);}
}`);

  // regionStill's own CLASS word (w), plain with the lean reads.
  const dirW = lean ? "dir[w]" : "atomicLoad(&dir[w])";
  const dirOr = (b: string) => lean ? `dir[w]|=${b};` : `atomicOr(&dir[w],${b});`;
  const dirAnd = (b: string) => lean ? `dir[w]&=~${b};` : `atomicAnd(&dir[w],~${b});`;
  // regionStill (still-tank A): a workgroup a page of C_ALL, after the spread. The page is still where every region
  // of the 3^3 pages about it (its own eight among them; an absent page or a region beyond the lattice holds none) is
  // COLD (RG_TIER 0) and still (RH_STILL: nothing triggered, the still test held) and none of those pages has an F
  // child: the C record's COLD class bit, which setLists turns into STILL (off C_ACT) on a page with no F child that
  // is not entering.
  // Past the box is past the lattice (lane W3, 2026-12-01, as 242e7c4f's tiles): the deep pass's walls are the box's
  // (BOX_TOKEN; NB_LATTICE where the box is the lattice, the text unchanged). A region wholly past the box's walls is
  // past a closed wall (rsBeyond 1, rgInLattice false), and a face on or past the box's plane is the wall's 0 (rsFace).
  // regionHeat's interior bit takes a region's corners up to the box's plane, not the lattice's. Before, a padded box
  // wall's page never went DEEP: its hood's straddling region read corners past the box (far: not interior), and the
  // region wholly past it was a lattice region with no interior bit (brick-deep-hold.test.ts, the padded lake).
  const regionStill = censusKernel(L, "regionStill", [CFG, setRW, lean ? dirPlainRW : dirRW, velRO, phiRO, censusRW], SHARED + /* wgsl */`
var<workgroup> wgGo:u32;
var<workgroup> wgWarm:atomic<u32>;${BRICK_DEEP ? `
var<workgroup> wgHollow:atomic<u32>;
var<workgroup> wgRatio:atomic<u32>;
var<workgroup> wgSpeed:atomic<u32>;
var<workgroup> wgError16:atomic<u32>;
var<workgroup> wgSpeed16:atomic<u32>;
// Region R beyond the lattice: 0 inside, 1 past a closed wall, 2 past an open side${L.openTop || L.openSides ? "" : " (none here)"}.
fn rsBeyond(R:vec3i)->u32{
  let lo=R<vec3i(0);let hi=16*R>=${BOX_TOKEN};
  if(!any(lo)&&!any(hi)){return 0u;}${L.openTop ? `
  if(hi.y){return 2u;}` : ""}${L.openSides ? `
  if(lo.x||hi.x||lo.z||hi.z){return 2u;}` : ""}
  return 1u;
}
// U along a at tile T's lower face (m/s), cs the slot of T's page (nbCSlotOfPage(T / 8), the caller's lookup); a face
// on the lattice's upper plane is the closed wall's, 0.
fn rsFace(T:vec3i,a:u32,cs:u32)->f32{
  if(4*T[a]>=${BOX_TOKEN}[a]){return 0.0;}
  if(cs==NB_NONE){return 3.0e38;}
  let q=vec3u(T&vec3i(7));
  return vel[NB_VEL_C_U0+NB_STRIDE*(cs+a*NB_CCAP)+(q.x|(q.y<<3u)|(q.z<<6u))];
}
// The BULK16 test of region R's 4h faces along a (bulkScan): planes 1..3 against the line between the means of planes 0
// and 4, as a fraction of 0.1 speed + 0.002 h / dt; x the ratio, y the largest |U| of its five planes.
// s0 the slot of R's page, s4 that of its plane 4 (the next page along a where R is the upper octant along a).
fn rsLinear(R:vec3i,a:u32,s0:u32,s4:u32)->vec2f{
  let o=4*R;let u=(a+1u)%3u;let v=(a+2u)%3u;
  var mean=vec2f(0.0);var speed=0.0;
  for(var j=0u;j<16u;j++){
    var T=o;T[u]+=i32(j&3u);T[v]+=i32(j>>2u);
    let lo=rsFace(T,a,s0);T[a]+=4;let hi=rsFace(T,a,s4);
    mean+=vec2f(lo,hi);speed=max(speed,max(abs(lo),abs(hi)));
  }
  mean/=16.0;
  var error=0.0;
  for(var k=1;k<4;k++){
    let line=mean.x+0.25*f32(k)*(mean.y-mean.x);
    for(var j=0u;j<16u;j++){
      var T=o;T[u]+=i32(j&3u);T[v]+=i32(j>>2u);T[a]+=k;
      let x=rsFace(T,a,s0);error=max(error,abs(x-line));speed=max(speed,abs(x));
    }
  }
  let ratio=error/(${DEEP_HOLD.relative}*speed+${DEEP_HOLD.floorH}*ncH()/ncDt());
  return vec2f(select(3.0e38,ratio,ratio>=0.0&&ratio<3.0e38),select(3.0e38,speed,speed<3.0e38));
}
// The 16h face mean (lane L5, M3b) over tile T along a (T the 16h face's low tangential corner): its 16 4h faces' mean.
fn rsMean16(T:vec3i,a:u32,cs:u32)->f32{
  let u=(a+1u)%3u;let v=(a+2u)%3u;var s=0.0;
  for(var j=0u;j<16u;j++){var X=T;X[u]+=i32(j&3u);X[v]+=i32(j>>2u);s+=rsFace(X,a,cs);}
  return s/16.0;
}
// The BULK16 test one level up (pBulkRows' leave test, tier-invariant: the 16h means are the 4h faces' restriction,
// whether the page's faces are 4h or the 16h prolongation): line l (axis l / 4, its tangential 16h cell l & 3) of page P
// at tile o, its middle mean (plane 4) against the mean of its outer two (planes 0 and 8); x the error, y the largest
// |mean| of the three.
// s0 the slot of the page at o, s8 that of the next page along a (plane 8).
fn rsLine16(o:vec3i,l:u32,s0:u32,s8:u32)->vec2f{
  let a=l/4u;var T=o;T[(a+1u)%3u]+=4*i32(l&1u);T[(a+2u)%3u]+=4*i32((l>>1u)&1u);
  let lo=rsMean16(T,a,s0);T[a]+=4;let mid=rsMean16(T,a,s0);T[a]+=4;let hi=rsMean16(T,a,s8);
  let error=abs(mid-0.5*(lo+hi));let speed=max(abs(lo),max(abs(mid),abs(hi)));
  return vec2f(select(3.0e38,error,error>=0.0&&error<3.0e38),select(3.0e38,speed,speed<3.0e38));
}` : ""}
@compute @workgroup_size(64) fn regionStill(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lane:u32){
  ${BRICK_DEEP ? "ncInit();" : ""}let g=nbGroup(wid);
  if(lane==0u){wgGo=select(0u,1u,g<nbListCount(NB_LIST_C_ALL));atomicStore(&wgWarm,0u);${BRICK_DEEP ? "atomicStore(&wgHollow,0u);atomicStore(&wgRatio,0u);atomicStore(&wgSpeed,0u);atomicStore(&wgError16,0u);atomicStore(&wgSpeed16,0u);" : ""}}
  if(workgroupUniformLoad(&wgGo)==0u){return;}
  let cs=nbListSlot(NB_LIST_C_ALL,g);let P=nbKeyCoord(nbCRec(cs,NB_REC_KEY));${L.detail ? (() => {
    const n = 32 / (4 * L.detail.factor);
    // A detail engine's shell and fresh tiles (brick-detail.wgsl.ts) follow the parent every step: a page holding one
    // (an on tile that is not core) is never still (its faces' relaxed velocity and φ are rewritten each step).
    return `
  if(lane<${n ** 3}u){let T=nbDtlTileOf(32*P)+vec3i(i32(lane%${n}u),i32((lane/${n}u)%${n}u),i32(lane/${n * n}u));
   if(nbDtlBit(0u,T)&&!nbDtlBit(2u,T)){atomicStore(&wgWarm,1u);}}`;
  })() : ""}
${lean ? `  if(lane<54u){
    // Lane l: page l % 27 of the 27 (its slot looked up once), its regions 4 (l / 27) .. + 3.
    let q=P+nbNeighbourOffset(lane%27u);let qs=nbCSlotOfPage(q);let half=lane/27u;
    // A page with an F child (its h bricks, their particles and seams) in the 27 keeps the page live.
    if(half==0u&&all(q>=vec3i(0))&&all(32*q<=NB_LATTICE)&&qs!=NB_NONE&&nbCRec(qs,NB_REC_C_CHILDREN)!=0u){atomicStore(&wgWarm,1u);}
    for(var j=0u;j<4u;j++){
      let r=4u*half+j;if(qs==NB_NONE||!rgInLattice(2*q+vec3i(i32(r&1u),i32((r>>1u)&1u),i32(r>>2u)))){continue;}
      let at=rgAt(qs,r);
      if(census[at+RG_TIER]!=0u||(census[at+RG_BITS]&${RG_STILL_BIT}u)==0u){atomicStore(&wgWarm,1u);}
    }
  }` : `  if(lane<27u){
    let q=P+nbNeighbourOffset(lane);
    // A page with an F child (its h bricks, their particles and seams) in the 27 keeps the page live.
    if(all(q>=vec3i(0))&&all(32*q<=NB_LATTICE)){let qs=nbCSlotOfPage(q);if(qs!=NB_NONE&&nbCRec(qs,NB_REC_C_CHILDREN)!=0u){atomicStore(&wgWarm,1u);}}
    for(var r=0u;r<8u;r++){
      let at=rgOf(2*q+vec3i(i32(r&1u),i32((r>>1u)&1u),i32(r>>2u)));if(at==NB_NONE){continue;}
      if(census[at+RG_TIER]!=0u||(census[at+RG_BITS]&${RG_STILL_BIT}u)==0u){atomicStore(&wgWarm,1u);}
    }
  }`}${BRICK_DEEP ? `
  // Deep hold: the page's +-4-tile hood (its 4^3 regions from 2P - 1) is interior or past a closed wall, its own region 0
  // in the lattice, and its own regions hold no heat (their tiles' HEAT4 stand while it is DEEP).
  {let R=2*P-vec3i(1)+vec3i(i32(lane&3u),i32((lane>>2u)&3u),i32(lane>>4u));let beyond=rsBeyond(R);
   if(beyond==2u||(lane==21u&&beyond!=0u)){atomicStore(&wgHollow,1u);}
   else if(beyond==0u){let at=rgOf(R);
    if(at==NB_NONE||(census[at+RG_HOOD]&1u)==0u||(all((R>>vec3u(1u))==P)&&census[at+RG_HEAT]!=0u)){atomicStore(&wgHollow,1u);}}}
  workgroupBarrier();
  // Its eight regions' faces, a lane a region and axis.
  if(lane<24u&&atomicLoad(&wgHollow)==0u){
    let R=2*P+vec3i(i32((lane/3u)&1u),i32(((lane/3u)>>1u)&1u),i32((lane/3u)>>2u));let a=lane%3u;
    var E=vec3i(0);E[a]=R[a]&1;
    if(rgInLattice(R)){let x=rsLinear(R,a,nbCSlotOfPage(P),nbCSlotOfPage(P+E));atomicMax(&wgRatio,bitcast<u32>(x.x));atomicMax(&wgSpeed,bitcast<u32>(x.y));}
  }
  // Its twelve 16h lines (M3b's tier-invariant test), a lane a line.
  if(lane>=32u&&lane<44u&&atomicLoad(&wgHollow)==0u){var E=vec3i(0);E[(lane-32u)/4u]=1;let x=rsLine16(8*P,lane-32u,nbCSlotOfPage(P),nbCSlotOfPage(P+E));atomicMax(&wgError16,bitcast<u32>(x.x));atomicMax(&wgSpeed16,bitcast<u32>(x.y));}` : ""}
  workgroupBarrier();
  if(lane==0u){
    let w=NB_D_CREC+32u*cs+NB_REC_CLASS;
    if(atomicLoad(&wgWarm)==0u){${dirOr("NB_CLASS_COLD")}}else{${dirAnd("NB_CLASS_COLD")}}${BRICK_DEEP ? `
    // Deep hold: enter after ${DEEP_HOLD.dwell} heads under the threshold, stay under ${DEEP_HOLD.leave}x it, leave at once on a hood or
    // velocity failure (the dwell restarts). A DEEP page's census is skipped: its reach is this pass's (|U| dt / h).
    // The 16h velocity (M3b): the 4h ratio and the 16h lines' (0.1 x their speed plus the floor) both under the
    // threshold, and the fastest face under ${DEEP_HOLD.reachCells} h a step (the old bulk tier's reach: a 16h trace then moves under
    // half a 16h cell) as a structural test.
    let floor16=${DEEP_HOLD.floorH}*ncH()/ncDt();
    let ratio16=bitcast<f32>(atomicLoad(&wgError16))/(${DEEP_HOLD.relative}*bitcast<f32>(atomicLoad(&wgSpeed16))+floor16);
    let was=(${dirW}&NB_CLASS_DEEP)!=0u;
    let hollow=atomicLoad(&wgHollow)!=0u||!(bitcast<f32>(atomicLoad(&wgSpeed))*ncDt()<=${DEEP_HOLD.reachCells}.0*ncH());
    let ratio=max(bitcast<f32>(atomicLoad(&wgRatio)),select(3.0e38,ratio16,ratio16>=0.0&&ratio16<3.0e38));let d=rgAt(cs,0u)+RG_HOOD;
    var dwell=(census[d]>>8u)&255u;var deep=false;
    if(hollow){dwell=0u;}
    else if(was){deep=ratio<${DEEP_HOLD.leave}.0;if(!deep){dwell=0u;}}
    else{dwell=select(0u,min(dwell+1u,255u),ratio<1.0);deep=dwell>=${DEEP_HOLD.dwell}u;}
    ${L.calm ? `// Calm columns: an HF page is the slab's, never DEEP.
    if((${dirW}&NB_CLASS_HF)!=0u){deep=false;dwell=0u;}
    ` : ""}census[d]=(census[d]&~0xff00u)|(dwell<<8u);
    if(deep){${dirOr("NB_CLASS_DEEP")}atomicMax(&nbSet[NB_H_CENSUS_REACH],bitcast<u32>(bitcast<f32>(atomicLoad(&wgSpeed))*ncDt()/ncH()));}
    else if(was){${dirAnd("NB_CLASS_DEEP")}}` : ""}
    // The census cut (lane H2): a HOLD page's regions take no certError deep pass (C_LIVE), so their deep epoch can
    // miss a claim's warm tier: their replay stamp is invalid while they hold, and the first regionDeep after the page
    // leaves recomputes (mode 2) rather than replay words the hold kept.
    if((${dirW}&NB_CLASS_HOLD)!=0u){for(var r=0u;r<8u;r++){census[rgAt(cs,r)+RG_STAMP]=0u;}}
  }
}`);

  // Still-tank A: page P's certificate inputs (its faces and its φ) are unchanged since the last certificate (HELD),
  // or absent (no resident page there, or none in the lattice: nothing to read; an entering one is not HELD).
  const STILL_PAGE = /* wgsl */`
fn rhPageHeld(P:vec3i)->bool{
  if(any(P<vec3i(0))||any(32*P>NB_LATTICE)){return true;}
  let s=nbCSlotOfPage(P);if(s==NB_NONE){return true;}
  return (nbCRec(s,NB_REC_CLASS)&NB_CLASS_HELD)!=0u;
}
`;
  // certCoarse: localSpeed of a region's 4h tiles (a lane a tile), and entering page e's claim (C_ENTER).
  const TC = STILL_PAGE + /* wgsl */`
fn tcStore(cs:u32,i:u32,average:vec3f,defect:f32,speed:f32,width:u32,span:f32,rate:f32,bits:u32,hi:vec3u,lo:vec3u){
  let o=NC_S*cs+RG_TC+16u*i;
  census[o]=bitcast<u32>(average.x);census[o+1u]=bitcast<u32>(average.y);census[o+2u]=bitcast<u32>(average.z);
  census[o+3u]=bitcast<u32>(defect);census[o+4u]=bitcast<u32>(speed);census[o+5u]=width;census[o+6u]=bitcast<u32>(span);
  census[o+7u]=bitcast<u32>(rate);census[o+8u]=bits;
  for(var a=0u;a<3u;a++){census[o+9u+a]=hi[a];census[o+12u+a]=lo[a];}
}
// localSpeed's speed (l.329) of a tile's tileVelocity words.
fn tcSpeed(hi:vec3u,lo:vec3u)->f32{
  var speed=0.0;
  for(var a=0u;a<3u;a++){
    if(hi[a]==0xffffffffu||lo[a]==0xffffffffu){speed=NC_PLAN_MAX;}
    else{speed=max(speed,max(abs(ncOrderValue(hi[a])),abs(ncOrderValue(lo[a]))));}
  }
  return speed;
}
${uniformTileSurfaceRateWGSL}`;
  const certCoarse = k("certCoarse", TC + /* wgsl */`
var<workgroup> wgGo:u32;
@compute @workgroup_size(64) fn certCoarse(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lane:u32){
  ncInit();
  let g=nbGroup(wid);let e=g>>3u;let r=g&7u;
  if(lane==0u){wgGo=select(0u,1u,e<nbListCount(${CERT_LIST}));}
  if(workgroupUniformLoad(&wgGo)==0u){return;}
  // The claim of entering page e (C_ENTER is part of C_LIVE, an entering page is never HOLD, so its count is at most
  // C_LIVE's): rhPromote HOT of the
  // regions in the 27-region neighbourhood of each of its 8 (the 4^3 box from 2p - 1), workgroup r its 8 of them;
  // its own regions start as the old free region (no identity, no heat, no displacement, no holds) promoted HOT.
  if(e<nbListCount(NB_LIST_C_ENTER)){
    let ps=nbListSlot(NB_LIST_C_ENTER,e);let p=nbKeyCoord(nbCRec(ps,NB_REC_KEY));
    census[NC_S*ps+RG_HEAT4+64u*r+lane]=0u;
    if(lane<8u){
      let b=8u*r+lane;let R=2*p-vec3i(1)+vec3i(i32(b&3u),i32((b>>2u)&3u),i32(b>>4u));
      let at=rgOf(R);
      if(at!=NB_NONE){
        if(all((R>>vec3u(1u))==p)){
          census[at+RG_HEAT]=0u;census[at+RG_DISP]=0u;census[at+RG_KEY]=0u;census[at+RG_BITS]=0u;census[at+RG_HOLDS]=0u;census[at+RG_FROZEN]=0u;
          census[at+RG_STILL]=0u;census[at+RG_DEEP]=0u;census[at+RG_HOOD]=0u;
        }
        census[at+RG_PENDING]=2u;census[at+RG_TIER]=2u;
      }
    }
  }
  let cs=nbListSlot(${CERT_LIST},e);${BRICK_DEEP ? `
  // Deep hold: a DEEP page's certificate words stand (as a held page's).
  if((nbCRec(cs,NB_REC_CLASS)&NB_CLASS_DEEP)!=0u){return;}` : ""}${L.calm ? `
  // Calm columns: an HF page's certificate words stand (its surface is the slab's η; brick-calm.wgsl.ts).
  if((nbCRec(cs,NB_REC_CLASS)&NB_CLASS_HF)!=0u){return;}` : ""}
  let i=rgTile(r,lane);let t=xTileOf(cs,i);
  if(!nbTileInLattice(t)||nbTileH(cs,i)){return;}
  // Still-tank A: a tile reads its faces and corners from the tiles t + {0,1}^3. Where every page of them is held
  // (a STILL page's φ and faces), its words stand, exactly (the old COLD region's replay).
  {var held=true;for(var k=0u;k<8u&&held;k++){held=rhPageHeld((t+vec3i(i32(k&1u),i32((k>>1u)&1u),i32(k>>2u)))>>vec3u(3u));}
   if(held){return;}}
  // localSpeed (l.283) of the tile's one 4h owner, umLoadCorner8 its corners.
  let origin=4*t;let h=ncH();
  var mean=vec3f(0.0);var hi=vec3u(0u);var lo=vec3u(0u);var boundary=false;var fastest=0u;
  for(var a=0u;a<3u;a++){
    let x=ncExtent4(origin,a);mean[a]=0.5*x.x+0.5*x.y;hi[a]=ncPlanHigh(x);lo[a]=ncPlanLow(x);
    if(ncLowOpen(origin,a)||x.z==0.0){boundary=true;}
    fastest=max(fastest,select(0x7f800000u,bitcast<u32>(max(abs(x.x),abs(x.y))),x.z!=0.0));
  }
  var corners:array<f32,8>;var wet=false;
  for(var k=0u;k<8u;k++){corners[k]=ncLoadCorner(origin+4*vec3i(ncCorner(k,2u)));if(corners[k]<0.0){wet=true;}}
  let rate=tuSurfaceRate(corners,mean,h,4u,true).x;
  let shallow=tuReaderClass(corners,h,ncDt(),bitcast<f32>(fastest),true)==2.0;
  let span=ncPlanSpan(hi,lo);
  var average=vec3f(0.0);average+=mean/1.0;
  // Not an h owner: the enclosing constant model's error.
  let defect=max(0.0,0.5*span);
  tcStore(cs,i,average,select(-1.0,defect,wet),tcSpeed(hi,lo),4u,span,rate,select(0u,1u,wet)|select(0u,2u,shallow),hi,lo);
}`);

  // certFine: localSpeed of an h tile (F_ALL X8, workgroup j the brick's tile j), a lane a cell.
  const certFine = k("certFine", TC + /* wgsl */`
fn umCorner(k:u32,side:u32)->vec3u{return ncCorner(k,side);}
var<workgroup> wgGo:u32;
var<workgroup> planValues:array<vec3f,64>;
var<workgroup> planDefect:array<f32,64>;
var<workgroup> planPhi:array<f32,125>;
var<workgroup> cVel:array<atomic<u32>,6>;
var<workgroup> cBits:atomic<u32>;
var<workgroup> cRate:atomic<u32>;
${uniformTileFineDefectWGSL}
@compute @workgroup_size(64) fn certFine(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lane:u32){
  ncInit();
  let g=nbGroup(wid);let e=g>>3u;let j=g&7u;
  if(lane==0u){
    wgGo=0u;
    if(e<nbListCount(NB_LIST_F_ALL)){
      let t=2*nbKeyCoord(nbFRec(nbListSlot(NB_LIST_F_ALL,e),NB_REC_KEY))+vec3i(ncCorner(j,2u));
      wgGo=select(0u,1u,nbTileInLattice(t)&&nbTileOwnerH(t));
    }
    for(var k=0u;k<6u;k++){atomicStore(&cVel[k],0u);}atomicStore(&cBits,0u);atomicStore(&cRate,0u);
  }
  if(workgroupUniformLoad(&wgGo)==0u){return;}
  let t=2*nbKeyCoord(nbFRec(nbListSlot(NB_LIST_F_ALL,e),NB_REC_KEY))+vec3i(ncCorner(j,2u));
  let base=4*t;let h=ncH();
  for(var k=lane;k<125u;k+=64u){planPhi[k]=ncLoadFine(base+vec3i(ncCorner(k,5u)));}
  workgroupBarrier();
  let l=ncCorner(lane,4u);let origin=base+vec3i(l);
  var fastest=0u;var bits=0u;
  for(var a=0u;a<3u;a++){
    let x=ncExtent1(origin,a);planValues[lane][a]=0.5*x.x+0.5*x.y;
    if(ncLowOpen(origin,a)||x.z==0.0){bits|=4u;}
    atomicMax(&cVel[a],ncPlanHigh(x));atomicMax(&cVel[3u+a],ncPlanLow(x));
    fastest=max(fastest,select(0x7f800000u,bitcast<u32>(max(abs(x.x),abs(x.y))),x.z!=0.0));
  }
  var corners:array<f32,8>;
  for(var k=0u;k<8u;k++){let q=l+ncCorner(k,2u);corners[k]=planPhi[q.x+5u*q.y+25u*q.z];if(corners[k]<0.0){bits|=1u;}}
  atomicMax(&cRate,bitcast<u32>(tuSurfaceRate(corners,planValues[lane],h,1u,true).x));
  if(tuReaderClass(corners,h,ncDt(),bitcast<f32>(fastest),true)==2.0){bits|=2u;}
  if(bits!=0u){atomicOr(&cBits,bits);}
  workgroupBarrier();
  planDefect[lane]=tuFineDefect(lane);
  workgroupBarrier();
  if(lane!=0u){return;}
  var average=vec3f(0.0);var defect=0.0;
  for(var i=0u;i<64u;i++){average+=planValues[i]/64.0;defect=max(defect,planDefect[i]);}
  var hi=vec3u(0u);var lo=vec3u(0u);for(var a=0u;a<3u;a++){hi[a]=atomicLoad(&cVel[a]);lo[a]=atomicLoad(&cVel[3u+a]);}
  let span=ncPlanSpan(hi,lo);let seen=atomicLoad(&cBits);
  if((seen&4u)!=0u){defect=max(defect,0.5*span);}
  let cs=nbCSlotOfPage(t>>vec3u(3u));
  tcStore(cs,ncTileLocal(t),average,select(-1.0,defect,(seen&1u)!=0u),tcSpeed(hi,lo),1u,span,bitcast<f32>(atomicLoad(&cRate)),seen&3u,hi,lo);
}`);

  // certError: the support closure (seed: a liquid vertex, TC bit 1; dilate0..2: within 2 tiles both bits, the shell
  // at 3 bit 1 only, on stored intermediates), tileErrorOf, the region's reductions, then the deep pass after the claims.
  const certError = k("certError", STILL_PAGE + /* wgsl */`
var<workgroup> wgGo:u32;
// The region's 10^3 tile neighbourhood (from 4R - 3): bits 0..1 the seed flags, bit 2 stored (a resident page's tile
// in the lattice: umKeyStored); then the x pass on 4 x 10 x 10, the y pass on 4 x 4 x 10. Four entries a word (entry
// k in bits 8 (k & 3)), a lane a word: 1.6 KB of workgroup memory, not 6.2 (GPU-shape M5, m4-clist.md §6: ~8 groups a
// core at 6.2 KB under a 1024-thread cap, ~18 at 1.6; frozen paddleboats 0.24 -> 0.21 ms, dam 0.11 -> 0.10, bit for bit).
var<workgroup> sSeed:array<u32,250>;
var<workgroup> sX:array<u32,100>;
var<workgroup> sY:array<u32,40>;
fn ceSeed(c:u32)->u32{return (sSeed[c>>2u]>>(8u*(c&3u)))&255u;}
fn ceX(c:u32)->u32{return (sX[c>>2u]>>(8u*(c&3u)))&255u;}
fn ceY(c:u32)->u32{return (sY[c>>2u]>>(8u*(c&3u)))&255u;}
var<workgroup> eErr:atomic<u32>;var<workgroup> eRate:atomic<u32>;var<workgroup> eAcc:atomic<u32>;
var<workgroup> eRel:atomic<u32>;var<workgroup> eClass:atomic<u32>;var<workgroup> eFine:atomic<u32>;
var<workgroup> eVel:array<atomic<u32>,6>;
fn ceDilate(s:u32,d:i32)->u32{if((s&4u)==0u){return 0u;}return select((s&1u)<<1u,s&3u,abs(d)<=2);}
fn ceMean(T:vec3i)->vec3f{
  let o=NC_S*nbCSlotOfPage(T>>vec3u(3u))+RG_TC+16u*ncTileLocal(T);
  return vec3f(bitcast<f32>(census[o]),bitcast<f32>(census[o+1u]),bitcast<f32>(census[o+2u]));
}
@compute @workgroup_size(64) fn certError(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lane:u32){
  ncInit();
  let g=nbGroup(wid);let e=g>>3u;let r=g&7u;
  if(lane==0u){
    wgGo=select(0u,1u,e<nbListCount(${CERT_LIST}));
    atomicStore(&eErr,0u);atomicStore(&eRate,0u);atomicStore(&eAcc,0u);atomicStore(&eRel,0u);atomicStore(&eClass,0u);atomicStore(&eFine,0u);
  }
  if(lane<6u){atomicStore(&eVel[lane],0u);}
  if(workgroupUniformLoad(&wgGo)==0u){return;}
  let cs=nbListSlot(${CERT_LIST},e);
  // Still-tank A: the region's words read the tiles of its 10^3 box from 4R - 3 and their faces (to 4R + 7): the 2^3
  // pages about its octant's corner. Where all are held, every tile word it reads stands (certCoarse kept them), so
  // its words stand too; only the second deep pass runs (the claims may have promoted a neighbour).
  if(lane==0u){
    var held=cfg.w!=1u;let R=rgCoord(cs,r);
    for(var k=0u;k<8u&&held;k++){let lo=(4*R-vec3i(3))>>vec3u(3u);let hi=(4*R+vec3i(7))>>vec3u(3u);
      held=rhPageHeld(select(lo,hi,vec3<bool>((k&1u)!=0u,(k&2u)!=0u,(k&4u)!=0u)));}${BRICK_DEEP ? `
    // Deep hold: a DEEP page's region words stand too.
    if(cfg.w!=1u&&(nbCRec(cs,NB_REC_CLASS)&NB_CLASS_DEEP)!=0u){held=true;}` : ""}${L.calm ? `
    // Calm columns: an HF page's region words stand too.
    if(cfg.w!=1u&&(nbCRec(cs,NB_REC_CLASS)&NB_CLASS_HF)!=0u){held=true;}` : ""}
    wgGo=select(1u,2u,held);
  }
  if(workgroupUniformLoad(&wgGo)==2u){if(lane==0u){rgDeep(cs,r,false);}return;}
  let origin=4*rgCoord(cs,r)-vec3i(3);
  for(var m=lane;m<250u;m+=64u){var word=0u;for(var b=0u;b<4u;b++){let k=4u*m+b;
    let T=origin+vec3i(i32(k%10u),i32((k/10u)%10u),i32(k/100u));var w=0u;
    if(nbTileInLattice(T)){
      let ps=nbCSlotOfPage(T>>vec3u(3u));
      if(ps!=NB_NONE){w=4u|select(0u,3u,(census[NC_S*ps+RG_TC+16u*ncTileLocal(T)+8u]&1u)!=0u);}
    }
    word|=w<<(8u*b);}
    sSeed[m]=word;
  }
  workgroupBarrier();
  for(var m=lane;m<100u;m+=64u){var word=0u;for(var b=0u;b<4u;b++){let k=4u*m+b;
    let c=3u+(k%4u)+10u*(k/4u);var f=0u;
    if((ceSeed(c)&4u)!=0u){f=4u;for(var d=-3;d<=3;d++){f|=ceDilate(ceSeed(u32(i32(c)+d)),d);}}
    word|=f<<(8u*b);}
    sX[m]=word;
  }
  workgroupBarrier();
  for(var m=lane;m<40u;m+=64u){var word=0u;for(var b=0u;b<4u;b++){let k=4u*m+b;
    let c=(k%4u)+4u*(3u+((k/4u)%4u)+10u*(k/16u));var f=0u;
    if((ceX(c)&4u)!=0u){f=4u;for(var d=-3;d<=3;d++){f|=ceDilate(ceX(u32(i32(c)+4*d)),d);}}
    word|=f<<(8u*b);}
    sY[m]=word;
  }
  workgroupBarrier();
  let i=rgTile(r,lane);let t=xTileOf(cs,i);
  if(nbTileInLattice(t)){
    let c=(lane&15u)+16u*(3u+(lane>>4u));var support=0u;
    for(var d=-3;d<=3;d++){support|=ceDilate(ceY(u32(i32(c)+16*d)),d);}
    let o=NC_S*cs+RG_TC+16u*i;let h=ncH();
    let bits=census[o+8u];let width=census[o+5u];
    // tuReaderClass: 0 unused, 1 submerged, 2 surface (open: every cell at M2).
    let cls=select(0u,select(1u,2u,(bits&2u)!=0u),(support&3u)!=0u);
    // tileErrorOf (l.357).
    let defect=bitcast<f32>(census[o+3u]);let dry=defect==-1.0;
    var error=select(defect,0.0,dry);var error4=0.0;let centre=vec3f(bitcast<f32>(census[o]),bitcast<f32>(census[o+1u]),bitcast<f32>(census[o+2u]));
    var gradient=0.0;let speed=bitcast<f32>(census[o+4u]);var carried=speed;
    for(var axis=0u;axis<3u;axis++){
      var dd=vec3i(0);dd[axis]=1;let lo=t-dd;let hi=t+dd;
      if(ncTileState(lo)!=0u||ncTileState(hi)!=0u){continue;}
      let below=ceMean(lo);let above=ceMean(hi);
      let second=abs(above-2.0*centre+below)/8.0;if(width==4u&&!dry){error=max(error,second.x+second.y+second.z);}
      if(!dry){error4=max(error4,second.x+second.y+second.z);}
      let variation=max(abs(above-centre),abs(centre-below));
      carried=max(carried,max(max(abs(below.x),max(abs(below.y),abs(below.z))),max(abs(above.x),max(abs(above.y),abs(above.z)))));
      gradient+=max(variation.x,max(variation.y,variation.z))/(4.0*h);
    }
    if(!(error>=0.0&&error<3.0e38)||!(speed<3.0e38)){error=3.402823e38;}
    if(!(error4>=0.0&&error4<3.0e38)||!(speed<3.0e38)){error4=3.402823e38;}
    let span=bitcast<f32>(census[o+6u]);
    // The velocity change across one tile (m/s), cleared for a reader of class 0, saturated with the error.
    var deformation=max(4.0*h*gradient,span);
    if(cls==0u){error=0.0;error4=0.0;gradient=0.0;deformation=0.0;}else{gradient=max(gradient,span/h);}
    // R2 (lane E, coordinator 2026-11-16): TC word 15, the error this tile would read as a width-4 owner (tileErrorOf's
    // second difference of the mean velocity, from the same data), so an h tile is calm only by the test it meets as 4h.
    census[o+15u]=bitcast<u32>(error4);
    if(!(error<3.0e38)||!(deformation<3.0e38)){deformation=3.402823e38;}
    // The packed copy (the old NB_UPDATE_ERRORS): deformation, error, the block word (the page key + 1), the width.
    {let d=NC_S*cs+${CENSUS.DEF}u+4u*i;census[d]=bitcast<u32>(deformation);census[d+1u]=bitcast<u32>(error);census[d+2u]=rgKey(cs);census[d+3u]=bitcast<u32>(f32(width));}
    // The heat's rhBulkAcceleration with no frozen speed: acceleration + 0 x gradient.
    let acceleration=carried*gradient+0.0*gradient;
    atomicMax(&eErr,bitcast<u32>(error));atomicMax(&eRate,census[o+7u]);atomicMax(&eAcc,bitcast<u32>(acceleration));
    if(cls>0u){atomicAdd(&eRel,1u);}atomicMax(&eClass,cls);if(cls>0u&&width==1u){atomicStore(&eFine,1u);}
    for(var k=0u;k<6u;k++){atomicMax(&eVel[k],census[o+9u+k]);}
  }
  // cfg.w = 1 (all-h: no region heat, D = 0): the certificate's packed copy alone, for the census's need rule.
  if(cfg.w==1u){return;}
  workgroupBarrier();
  if(lane==0u){
    let at=rgAt(cs,r);
    census[at+RG_CKEY]=rgKey(cs);
    for(var k=0u;k<6u;k++){census[at+RG_VEL+k]=atomicLoad(&eVel[k]);}
    census[at+RG_RATE]=atomicLoad(&eRate);census[at+RG_ACCEL]=atomicLoad(&eAcc);census[at+RG_ERROR]=atomicLoad(&eErr);
    census[at+RG_RELEVANT]=atomicLoad(&eRel);census[at+RG_CLASS]=atomicLoad(&eClass);census[at+RG_FINE]=atomicLoad(&eFine);
    // encodeDeep after the claims' promotions (the epochs count both deep passes, as the old frame's).
    rgDeep(cs,r,false);
  }
}`);

  return { regionHeat, regionSpread, regionStill, certCoarse, certFine, certError };
}

/** The real D's placements: `head` after censusBegin (the census's own passes follow), `cert` after the transfer
 * (before the churn lists clear: certCoarse reads C_ENTER). */
export function brickRegionHeatSchedule(L: BrickLayout, opt: RegionHeatOptions = {}) {
  const h = brickRegionHeatKernels(L, opt);
  const x8 = (k: number) => ({ indirect: ARGS.PER_LIST * k + ARGS.X8 });
  return {
    kernels: h,
    head: [
      { kernel: h.regionHeat, dispatch: x8(LIST.C_ALL) },
      { kernel: h.regionSpread, dispatch: { indirect: ARGS.PER_LIST * LIST.C_ALL + ARGS.G8 } },
      ...(BRICK_STILL ? [{ kernel: h.regionStill, dispatch: { indirect: ARGS.PER_LIST * LIST.C_ALL + ARGS.G1 } }] : []),
      // Calm columns (H4): the certificate's test, ring, promotes and demotes, on the census's final tiers.
      ...(L.calmCert ? brickCalmCertSchedule(L, opt.bodies) : []),
    ],
    cert: [
      { kernel: h.certCoarse, dispatch: x8(brickCertList()) },
      { kernel: h.certFine, dispatch: x8(LIST.F_ALL) },
      { kernel: h.certError, dispatch: x8(brickCertList()) },
    ],
  };
}
