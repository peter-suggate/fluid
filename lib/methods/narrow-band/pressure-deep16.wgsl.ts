/**
 * DEEP16 pressure (lane L6, M3c): a DEEP page's 16h rows in place of its 4h rows, the old bulk tier's BULK16 rows
 * (uniform-pressure-arena.ts N_BULKN, nBulkLink; docs/plans/bulk16-plan-2026-10-28.md) on the composite.
 *
 * A DEEP16 page is a C record with the DEEP class and no F child (setLists' C_DEEP: its velocity is the 16h trace,
 * velocity-kernels.wgsl.ts uDeep16) whose tiles are all inside the wall box. Each of its 16h cells (2^3 a page, 4^3
 * tiles each) is one row, in the physical finite-volume units of the native rows
 * (X = p dt / rho, couplings area / (spacing h)):
 * - a 16h face to another DEEP16 cell couples 16 (256 h^2 over 16 h), its flux the 16h face mean;
 * - a 16h face to native 4h tiles is 16 subfaces of 1.6 each (16 h^2 over the 10 h centre distance: the old 25.6 per
 *   V/h4^2), each subface its own 4h face's flux;
 * - a wall face is Neumann (attached: the native wall's c lift nets out, so it carries nothing);
 * - its RHS is -16 h sum_subfaces sign u + 4096 h^2 rate, and its residual counts over 4096 (4096 h rows' worth).
 * The seam head (nBulkLink / nBulkHead): across a native-16h subface the native row's pressure is carried to the 16h
 * cell's tangential centre along the native side's own measured tangential slope of its start pressure (central over
 * its open native neighbours, one-sided at an edge, none without one), times its tile offset from the 16h centre on
 * each tangential axis. Both rows and the projection use the one difference (x_t - head_t) - X16. Not rho g: the
 * old engine's rule, as a falling or accelerating liquid has no hydrostatic slope.
 * The row's vectors live in pres C at its origin tile (4i, 4j, 4k of the page's tiles); the page's other tiles hold
 * DIAG 0, and K[a] = 1.6 on a cell's low-face tiles beside a native tile (the native neighbour's upper coupling).
 * X between steps is every tile's pressure (the projection writes X16 along the cell's 16h slopes at each tile), so
 * the rows open a cell at the mean of its 64 tiles' X: a page entering DEEP16 starts from its 4h solution's cell mean
 * (exact for a hydrostatic column), and the solve's X16 is copied to the origin's B for the projection.
 */
import { BRICK_DEEP } from "./brick-region-heat.wgsl";

/** On by default with the deep hold; NB_BRICK_DEEP16=0 keeps the DEEP pages' 4h rows (the A/B gates). */
export const BRICK_DEEP16 = BRICK_DEEP && !(typeof process !== "undefined" && process.env?.NB_BRICK_DEEP16 === "0");

/** DEEP16 pages in their own 64-lane launches beside the native pages' (pressureRowsD, pmgCoarsenD, pressureProjectD),
 * so the native kernels' workgroup arrays and 512-lane reductions are not theirs; NB_DEEP16_SPLIT=0 keeps them in the
 * native kernels' workgroups (the A/B). */
export const DEEP16_SPLIT = !(typeof process !== "undefined" && process.env?.NB_DEEP16_SPLIT === "0");

/** The seam subface's coupling (16 h^2 over a 10 h spacing, over h): NP_N.BULKN's. */
export const DEEP16_SEAM = 1.6;

/** The class test and the tile helpers (dir and the box only). */
export const deep16CoreWGSL = (on: boolean) => /* wgsl */`
const PD_ON:bool=${on};
const PD_SEAM:f32=${DEEP16_SEAM.toFixed(1)};
fn pdTileIn(T:vec3i)->bool{return all(T>=vec3i(0))&&all(4*T<NB_WALL_BOX);}
// The C slot of tile T's page (resident, the key matching), or NONE; T need not be in the box.
fn pdSlot(T:vec3i)->u32{
  if(!pdTileIn(T)){return NB_NONE;}
  let q=T>>vec3u(3u);let s=nbCSlotOfPage(q);if(s==NB_NONE){return NB_NONE;}
  return select(NB_NONE,s,nbCRec(s,NB_REC_KEY)==nbKey(q));
}
fn pdDeep16(cs:u32)->bool{
  if(!PD_ON||cs>=NB_SEAM){return false;}
  if((nbCRec(cs,NB_REC_CLASS)&NB_CLASS_DEEP)==0u||nbCRec(cs,NB_REC_C_CHILDREN)!=0u){return false;}
  // Every tile in the box (so every cell, and no wall face stored on the page above's tiles is the page's own).
  return all(4*(8*nbKeyCoord(nbCRec(cs,NB_REC_KEY))+vec3i(7))<NB_WALL_BOX);
}
// The origin tile (local index) of the 16h cell holding local tile i.
fn pdOrigin(i:u32)->u32{let c=vec3u(i&7u,(i>>3u)&7u,i>>6u)&vec3u(4u);return c.x|(c.y<<3u)|(c.z<<6u);}
fn pdUnit(a:u32)->vec3i{var e=vec3i(0);e[a]=1;return e;}
// Subface sq (0..15) of the 16h face (a): tile base + sq's tangential offsets.
fn pdSub(base:vec3i,a:u32,sq:u32)->vec3i{return base+i32(sq&3u)*pdUnit((a+1u)%3u)+i32(sq>>2u)*pdUnit((a+2u)%3u);}
`;

/** The pressure helpers (bind pres): the open native row, the seam head, a DEEP16 cell's X, the seam gradient. */
export const DEEP16_PRES_WGSL = /* wgsl */`
// A native row (nBulkOpen): a resident 4h tile of a page that is not DEEP16, with a row (DIAG > 0).
fn pdOpen(T:vec3i)->bool{
  let s=pdSlot(T);if(s==NB_NONE){return false;}
  let i=nbLocal(T);
  return !nbTileH(s,i)&&!pdDeep16(s)&&pres[NB_PRES_C_DIAG+NB_STRIDE*s+i]>0.0;
}
fn pdStart(T:vec3i)->f32{return pres[NB_PRES_C_B+NB_STRIDE*pdSlot(T)+nbLocal(T)];}
// nBulkHead(native T, normal a): T's start slope on each tangential axis (per tile; central over open native
// neighbours, one-sided at an edge, none without one) times T's offset from its 16h cell's centre (tiles).
fn pdHead(T:vec3i,a:u32)->f32{
  let own=pdStart(T);var head=0.0;
  for(var b=0u;b<3u;b++){
    if(b==a){continue;}
    var rise=0.0;var count=0.0;
    for(var sd=0u;sd<2u;sd++){
      var n=T;if(sd==0u){n[b]-=1;}else{n[b]+=1;}
      if(pdOpen(n)){rise+=select(-1.0,1.0,sd==1u)*(pdStart(n)-own);count+=1.0;}
    }
    if(count>0.0){head+=rise/count*(f32(T[b]&3)-1.5);}
  }
  return head;
}
// X16 of the DEEP16 cell holding tile T (its page s): in the solve the origin tile's X (the PCG vector); after it
// (pmgFinishC's copy) the origin's B, as the projection writes every tile's X, the origin's too.
fn pdX16(s:u32,T:vec3i)->f32{return pres[NB_PRES_C_X+NB_STRIDE*s+pdOrigin(nbLocal(T))];}
fn pdX16B(s:u32,T:vec3i)->f32{return pres[NB_PRES_C_B+NB_STRIDE*s+pdOrigin(nbLocal(T))];}
// The native tile T's value toward a 16h cell across its face (a) at X16: X16 + head, so c (x_T - that) is the
// subface's difference (x_T - head) - X16.
fn pdSeen(x16:f32,T:vec3i,a:u32)->f32{return x16+pdHead(T,a);}
// The gradient (X_high - X_low) / (10 h) across the seam subface between native tile T and the 16h cell at X16,
// the cell on the high side when deepHigh.
fn pdSeamG(T:vec3i,x16:f32,a:u32,h:f32,deepHigh:bool)->f32{
  let xt=pres[NB_PRES_C_X+NB_STRIDE*pdSlot(T)+nbLocal(T)]-pdHead(T,a);
  return select(xt-x16,x16-xt,deepHigh)/(10.0*h);
}
`;
