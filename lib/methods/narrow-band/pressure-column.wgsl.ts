/**
 * The column solve's multigrid preconditioner (lanes C1/C2, column-design.md phase 1 S2b; the E4 benchmark's shape,
 * fluid-scratch/lod/c1/colbench.mts run 3): z = V(r) for the block 5-point chi system of brick-column.wgsl.ts.
 *
 * Levels on the box's 4h column grid: level 0 is the columns themselves (their records: D, the faces' -Pcd blocks,
 * r, z), levels 1.. aggregate 2 x 2 (piecewise-constant prolongation, Galerkin: D_P = sum D_c + the internal pairs'
 * C + C^T, C_P = the two crossing C's), stored by node in the set (BrickLayout set.colMg), down to a dense level of at
 * most 16 nodes (48 unknowns) inverted in place by Gauss-Jordan. A column whose page is no column base
 * is an identity row (D = I, no coupling, b = 0); a coarse node aggregates only its active children (none: identity).
 *
 * The V-cycle is symmetric (PCG needs it): the pre-smoother is 2 red-black block Gauss-Seidel sweeps (exact 3 x 3
 * solves) over the level from x = 0, the post-smoother its adjoint (the colours in reverse order); each workgroup
 * recomputes a ring around its tile so its tile is exactly the global sweeps' (mgTile). The post-smoother reads the pre-smoothed x and writes its result elsewhere (no tile reads a value another
 * tile of the same launch writes): level 0 pre-smooths into CF_AP (free between colUpd and the next colAp) and
 * post-smooths into CF_Z; a coarse level pre-smooths into X and post-smooths into B (its b is spent); the dense
 * level's x is X.
 *   colMgCoarse (cfg.z = l)  level l < MG_T's blocks from level l - 1's, a lane a node
 *   colMgSetupTail           one workgroup: levels MG_T..'s blocks, then the dense level's inverse
 *   colMgPre                 level 0: the pre-smoother on r
 *   colMgRestrict (cfg.z = l) level l < MG_T's right side: level l - 1's residuals (each once), summed by 2 x 2
 *   colMgRS (cfg.z = l)      the pre-smoother at level 0 < l < MG_T on that right side
 *   colMgTail                one workgroup: levels MG_T.. down, the dense level, and back up (post-smoothed)
 *   colMgPost (cfg.z = l)    the post-smoother at l < MG_T (level 0: into z)
 * The tile kernels run 256 lanes, a node of the 16 x 16 region (tile and ring) a lane, its blocks in registers; MG_T is
 * the first level of at most 256 nodes, where one workgroup holds the level.
 * cfg.w on every multigrid launch: the column bases' page row (S2: the slabs share one row).
 */
import { BrickLayout, COL_MG_NODE_WORDS, colMgLevels } from "./brick-abi";

/** Words a coarse node: D (sym 6), Cx and Cz (mat3x3 column-major: A_{n, n+x}, A_{n, n+z}), Dinv (sym 6), x (the
 * pre-smoothed x; the dense level's solution), b (the right side, then the post-smoothed x), ACT (1: any active
 * child). */
export const MG_NODE = { D: 0, CX: 6, CZ: 15, DINV: 24, X: 30, B: 33, ACT: 36, WORDS: COL_MG_NODE_WORDS } as const;
if (MG_NODE.ACT >= MG_NODE.WORDS) throw new Error("MG_NODE overflows COL_MG_NODE_WORDS");

export interface ColMgPlan {
  readonly widths: readonly (readonly [number, number])[];
  /** Word offsets (in set.colMg) of levels 1.. (index l; offsets[0] unused: level 0 is the records), then the dense
   * inverse (row-major n x n). */
  readonly offsets: readonly number[];
  readonly dense: number;
  readonly words: number;
  /** The first level the tail kernels run (the first of at most 256 nodes). */
  readonly tail: number;
}

/** The levels' widths and offsets (colMgLevels' widths, level 0 the box's columns). */
export function colMgPlan(L: BrickLayout): ColMgPlan {
  const widths = colMgLevels(L.box), offsets = [0];
  if (widths.length < 2) throw new Error("Brick engine: the column multigrid needs a box over 16 4h columns");
  let o = 0;
  for (let l = 1; l < widths.length; l++) { offsets.push(o); o += widths[l]![0] * widths[l]![1] * MG_NODE.WORDS; }
  const top = widths[widths.length - 1]!, n = 3 * top[0] * top[1];
  let tail = 1; while (widths[tail]![0] * widths[tail]![1] > 256) tail++;
  return { widths, offsets, dense: o, words: o + n * n, tail };
}

/** The multigrid WGSL (appended to brick-column.wgsl.ts's COL_WGSL in its modules). */
export function colMgWGSL(L: BrickLayout): string {
  const p = colMgPlan(L), LD = p.widths.length - 1, top = p.widths[LD]!, ND = top[0] * top[1], n = 3 * ND;
  const sel = (vals: readonly number[], fmt: (v: number) => string) => vals.slice(1).reduce((acc: string, v, k) => `select(${acc},${fmt(v)},l==${k + 1}u)`, fmt(vals[0]!));
  const N = MG_NODE;
  return /* wgsl */`
const MG_LD:u32=${LD}u;const MG_T:u32=${p.tail}u;const MG_ND:u32=${ND}u;const MG_N:u32=${n}u;const MG_DENSE:u32=${p.dense}u;
fn mgW(l:u32)->vec2i{return vec2i(${sel(p.widths.map(w => w[0]), v => `${v}`)},${sel(p.widths.map(w => w[1]), v => `${v}`)});}
fn mgOff(l:u32)->u32{return ${sel(p.offsets, v => `${v}u`)};}
fn mgF(i:u32)->f32{return bitcast<f32>(atomicLoad(&nbSet[NB_S_COL_MG+i]));}
fn mgPut(i:u32,v:f32){atomicStore(&nbSet[NB_S_COL_MG+i],bitcast<u32>(v));}
fn mgIn(l:u32,X:i32,Z:i32)->bool{let w=mgW(l);return X>=0&&Z>=0&&X<w.x&&Z<w.y;}
fn mgNode(l:u32,X:i32,Z:i32)->u32{return mgOff(l)+u32(Z*mgW(l).x+X);}
// a level's word stride (word-major nodes: word w of node n at mgOff(l) + w mgCnt(l) + n)
fn mgCnt(l:u32)->u32{let w=mgW(l);return u32(w.x*w.y);}
var<private> mgPy:i32;
// level 0: the column's base slot (NB_NONE: past the box, or no column base: an identity row)
fn mg0(X:i32,Z:i32)->u32{
  if(!mgIn(0u,X,Z)){return NB_NONE;}
  let s=nbCSlotOfPage(vec3i(X>>3u,mgPy,Z>>3u));if(s==NB_NONE){return NB_NONE;}
  let k=atomicLoad(&nbSet[NB_S_CALM+NB_CALM_WORDS*s+COL_KIND]);
  return select(NB_NONE,s,k==COL_BASE1||k==COL_BASE2);}
fn mgAct(l:u32,X:i32,Z:i32)->bool{
  if(!mgIn(l,X,Z)){return false;}
  if(l==0u){return mg0(X,Z)!=NB_NONE;}
  return atomicLoad(&nbSet[NB_S_COL_MG+mgNode(l,X,Z)+${N.ACT}u*mgCnt(l)])!=0u;}
fn mgV3(i:u32,t:u32)->vec3f{return vec3f(mgF(i),mgF(i+t),mgF(i+2u*t));}
fn mgPut3(i:u32,t:u32,v:vec3f){mgPut(i,v.x);mgPut(i+t,v.y);mgPut(i+2u*t,v.z);}
fn mgSymAt(i:u32,t:u32)->mat3x3f{let a=mgF(i);let b=mgF(i+t);let c=mgF(i+2u*t);let d=mgF(i+3u*t);let e=mgF(i+4u*t);let g=mgF(i+5u*t);return mat3x3f(a,b,c,b,d,e,c,e,g);}
fn mgSymPut(i:u32,t:u32,m:mat3x3f){mgPut(i,m[0][0]);mgPut(i+t,m[0][1]);mgPut(i+2u*t,m[0][2]);mgPut(i+3u*t,m[1][1]);mgPut(i+4u*t,m[1][2]);mgPut(i+5u*t,m[2][2]);}
fn mgMatAt(i:u32,t:u32)->mat3x3f{return mat3x3f(mgV3(i,t),mgV3(i+3u*t,t),mgV3(i+6u*t,t));}
fn mgMatPut(i:u32,t:u32,m:mat3x3f){mgPut3(i,t,m[0]);mgPut3(i+3u*t,t,m[1]);mgPut3(i+6u*t,t,m[2]);}
// a face's Pcd (as ColFace.mt) without the face's other words
fn colMtAt(s:u32,l:u32,o:u32)->mat3x3f{return mat3x3f(colC3(s,l,o+19u),colC3(s,l,o+22u),colC3(s,l,o+25u));}
const MG_I=mat3x3f(1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0);
fn mgD(l:u32,X:i32,Z:i32)->mat3x3f{
  if(l==0u){let s=mg0(X,Z);if(s==NB_NONE){return MG_I;}return colSym(s,colLane(X,Z),CF_D);}
  return mgSymAt(mgNode(l,X,Z)+${N.D}u*mgCnt(l),mgCnt(l));}
fn mgDinv(l:u32,X:i32,Z:i32)->mat3x3f{
  if(l==0u){let s=mg0(X,Z);if(s==NB_NONE){return MG_I;}return colSym(s,colLane(X,Z),CF_DINV);}
  return mgSymAt(mgNode(l,X,Z)+${N.DINV}u*mgCnt(l),mgCnt(l));}
// A_{(X,Z),(X+1,Z)} (a = 0) or A_{(X,Z),(X,Z+1)} (a = 1); zero past the level or at an identity row (level 0: the
// record's -Pcd^T, as colApply's)
fn mgC(l:u32,X:i32,Z:i32,a:u32)->mat3x3f{
  if(!mgIn(l,X,Z)){return mat3x3f();}
  if(l==0u){let s=mg0(X,Z);if(s==NB_NONE){return mat3x3f();}
    let q=select(vec2i(X+1,Z),vec2i(X,Z+1),a==1u);if(mg0(q.x,q.y)==NB_NONE){return mat3x3f();}
    return (-1.0)*transpose(colMtAt(s,colLane(X,Z),select(CF_FX,CF_FZ,a==1u)));}
  return mgMatAt(mgNode(l,X,Z)+select(${N.CX}u,${N.CZ}u,a==1u)*mgCnt(l),mgCnt(l));}
// the pre-smoothed x (level 0: CF_AP), the post-smoothed x (level 0: CF_Z; coarse: B; dense: X), b (level 0: CF_R)
fn mgX(l:u32,X:i32,Z:i32)->vec3f{
  if(!mgIn(l,X,Z)){return vec3f(0.0);}
  if(l==0u){let s=mg0(X,Z);if(s==NB_NONE){return vec3f(0.0);}return colC3(s,colLane(X,Z),CF_AP);}
  return mgV3(mgNode(l,X,Z)+${N.X}u*mgCnt(l),mgCnt(l));}
fn mgXPost(l:u32,X:i32,Z:i32)->vec3f{
  if(l==MG_LD){return mgX(l,X,Z);}
  if(!mgIn(l,X,Z)){return vec3f(0.0);}
  return mgV3(mgNode(l,X,Z)+${N.B}u*mgCnt(l),mgCnt(l));}
fn mgB(l:u32,X:i32,Z:i32)->vec3f{
  if(!mgIn(l,X,Z)){return vec3f(0.0);}
  if(l==0u){let s=mg0(X,Z);if(s==NB_NONE){return vec3f(0.0);}return colC3(s,colLane(X,Z),CF_R);}
  return mgV3(mgNode(l,X,Z)+${N.B}u*mgCnt(l),mgCnt(l));}
fn mgOffd(l:u32,X:i32,Z:i32,xm:vec3f,xp:vec3f,zm:vec3f,zp:vec3f)->vec3f{
  return mgC(l,X,Z,0u)*xp+transpose(mgC(l,X-1,Z,0u))*xm+mgC(l,X,Z,1u)*zp+transpose(mgC(l,X,Z-1,1u))*zm;}
// A_{c,q} at level 0 from the slots s (of c = (X, Z)) and sq (of q = c + x (a = 0) or + z): -Pcd^T of c's face
fn mgC0(s:u32,sq:u32,X:i32,Z:i32,a:u32)->mat3x3f{
  if(s==NB_NONE||sq==NB_NONE){return mat3x3f();}
  return (-1.0)*transpose(colMtAt(s,colLane(X,Z),select(CF_FX,CF_FZ,a==1u)));}
fn mgX0(s:u32,X:i32,Z:i32)->vec3f{if(s==NB_NONE){return vec3f(0.0);}return colC3(s,colLane(X,Z),CF_AP);}
// b - A x at level 0 (each of the 5 slots looked up once)
fn mgResid0(X:i32,Z:i32)->vec3f{
  let s=mg0(X,Z);if(s==NB_NONE){return vec3f(0.0);}
  let sxp=mg0(X+1,Z);let sxm=mg0(X-1,Z);let szp=mg0(X,Z+1);let szm=mg0(X,Z-1);let c=colLane(X,Z);
  return colC3(s,c,CF_R)-colSym(s,c,CF_D)*colC3(s,c,CF_AP)
    -mgC0(s,sxp,X,Z,0u)*mgX0(sxp,X+1,Z)-transpose(mgC0(sxm,s,X-1,Z,0u))*mgX0(sxm,X-1,Z)
    -mgC0(s,szp,X,Z,1u)*mgX0(szp,X,Z+1)-transpose(mgC0(szm,s,X,Z-1,1u))*mgX0(szm,X,Z-1);}
// b - A x at level l with the pre-smoothed x
fn mgResid(l:u32,X:i32,Z:i32)->vec3f{
  if(l==0u){return mgResid0(X,Z);}
  if(!mgIn(l,X,Z)){return vec3f(0.0);}
  return mgB(l,X,Z)-mgD(l,X,Z)*mgX(l,X,Z)-mgOffd(l,X,Z,mgX(l,X-1,Z),mgX(l,X+1,Z),mgX(l,X,Z-1),mgX(l,X,Z+1));}
// The tile smoother: 2 red-black sweeps of exact 3 x 3 block solves, exactly the level's global red-black Gauss-Seidel:
// a workgroup runs its 8 x 8 tile and a ring MG_R = 3 wide around it (red-black information travels one node a half
// sweep, and a node outside the region is wrong only from the second half sweep on), plus a frozen outer ring, in
// workgroup memory, and writes its tile. mode 0: x from 0, b given (level 0: r; coarse: colMgRestrict's); 2 (post): x from the pre-smoothed x + the parent's post-smoothed x, the colours in reverse order (the
// pre-smoothing's adjoint, so the V-cycle is symmetric).
const MG_R:i32=3;const MG_E:u32=16u;
var<workgroup> mgTx:array<vec3f,256>;
var<workgroup> mgSl:array<u32,256>;
fn mgTile(l:u32,wid:u32,lid:u32,mode:u32){
  let w=mgW(l);let tw=(w.x+7)/8;let TX=i32(wid)%tw*8;let TZ=i32(wid)/tw*8;
  let ix=lid%MG_E;let iz=lid/MG_E;let X=TX-MG_R-1+i32(ix);let Z=TZ-MG_R-1+i32(iz);
  let inside=mgIn(l,X,Z);let inner=inside&&ix>0u&&iz>0u&&ix<MG_E-1u&&iz<MG_E-1u;
  var v=vec3f(0.0);var b=vec3f(0.0);var Di=mat3x3f();var Cxp=mat3x3f();var Cxm=mat3x3f();var Czp=mat3x3f();var Czm=mat3x3f();
  var s=NB_NONE;
  if(l==0u){
    if(inside){s=mg0(X,Z);}
    mgSl[lid]=s;workgroupBarrier();
    if(inside&&mode==2u){v=mgX0(s,X,Z)+mgXPost(1u,X>>1u,Z>>1u);}
    if(inner){
      if(s==NB_NONE){Di=MG_I;}else{let c=colLane(X,Z);b=colC3(s,c,CF_R);Di=colSym(s,c,CF_DINV);}
      let sxp=mgSl[lid+1u];let sxm=mgSl[lid-1u];let szp=mgSl[lid+MG_E];let szm=mgSl[lid-MG_E];
      Cxp=mgC0(s,sxp,X,Z,0u);Cxm=transpose(mgC0(sxm,s,X-1,Z,0u));Czp=mgC0(s,szp,X,Z,1u);Czm=transpose(mgC0(szm,s,X,Z-1,1u));}
  }else{
    if(inside&&mode==2u){v=mgX(l,X,Z)+mgXPost(l+1u,X>>1u,Z>>1u);}
    if(inner){
      b=mgB(l,X,Z);
      Di=mgDinv(l,X,Z);Cxp=mgC(l,X,Z,0u);Cxm=transpose(mgC(l,X-1,Z,0u));Czp=mgC(l,X,Z,1u);Czm=transpose(mgC(l,X,Z-1,1u));}}
  mgTx[lid]=v;
  workgroupBarrier();
  let flip=select(0u,1u,mode==2u);let par=u32((X+Z)&1);
  for(var sw=0u;sw<4u;sw++){
    if(inner&&par==((sw+flip)&1u)){mgTx[lid]=Di*(b-Cxp*mgTx[lid+1u]-Cxm*mgTx[lid-1u]-Czp*mgTx[lid+MG_E]-Czm*mgTx[lid-MG_E]);}
    workgroupBarrier();}
  let tx=i32(ix)-MG_R-1;let tz=i32(iz)-MG_R-1;
  if(inside&&tx>=0&&tz>=0&&tx<8&&tz<8){
    let x=mgTx[lid];
    if(l==0u){if(s!=NB_NONE){colC3Put(s,colLane(X,Z),select(CF_AP,CF_Z,mode==2u),x);}}
    else{let t=mgCnt(l);mgPut3(mgNode(l,X,Z)+select(${N.X}u,${N.B}u,mode==2u)*t,t,x);}}}
// The restriction to level l (cfg.z), a workgroup an 8 x 8 tile of level l: a lane a child (16 x 16 of level l - 1)
// computes its residual once (b - A x with the pre-smoothed x), and a lane a node sums its 4 children's into B.
var<workgroup> mgRr:array<vec3f,256>;
fn mgRestrict(l:u32,wid:u32,lid:u32){
  let w=mgW(l);let tw=(w.x+7)/8;let TX=i32(wid)%tw*8;let TZ=i32(wid)/tw*8;
  let cx=2*TX+i32(lid%16u);let cz=2*TZ+i32(lid/16u);
  mgRr[lid]=mgResid(l-1u,cx,cz);
  workgroupBarrier();
  if(lid<64u){let X=TX+i32(lid%8u);let Z=TZ+i32(lid/8u);
    if(mgIn(l,X,Z)){let k=2u*(lid/8u)*16u+2u*(lid%8u);let t=mgCnt(l);mgPut3(mgNode(l,X,Z)+${N.B}u*t,t,mgRr[k]+mgRr[k+1u]+mgRr[k+16u]+mgRr[k+17u]);}}}
// The tail: levels MG_T.. (each at most 256 nodes) in one 256-lane workgroup, a node a lane, the same red-black sweeps
// directly on the level (storageBarrier between half sweeps): down (b from the children's residuals, pre-smoothing
// into X), the dense level, up (x = X + the parent's post-smoothed x into B, the adjoint sweeps on B).
fn mgCoarseNode(l:u32,i:u32){
  let w=mgW(l);let X=i32(i)%w.x;let Z=i32(i)/w.x;let k=l-1u;let x0=2*X;let z0=2*Z;
  if(k==0u){mgCoarseNode0(l,i,X,Z);return;}
  var D=mat3x3f();var act=false;
  for(var c=0;c<4;c++){let cx=x0+(c&1);let cz=z0+(c>>1);if(mgAct(k,cx,cz)){D+=mgD(k,cx,cz);act=true;}}
  let a=mgC(k,x0,z0,0u);let b=mgC(k,x0,z0+1,0u);let c=mgC(k,x0,z0,1u);let d=mgC(k,x0+1,z0,1u);
  D+=a+transpose(a)+b+transpose(b)+c+transpose(c)+d+transpose(d);
  var Cx=mgC(k,x0+1,z0,0u)+mgC(k,x0+1,z0+1,0u);var Cz=mgC(k,x0,z0+1,1u)+mgC(k,x0+1,z0+1,1u);
  if(!act){D=MG_I;Cx=mat3x3f();Cz=mat3x3f();}
  let o=mgNode(l,X,Z);let t=mgCnt(l);
  mgSymPut(o+${N.D}u*t,t,D);mgSymPut(o+${N.DINV}u*t,t,colInv3(D));mgMatPut(o+${N.CX}u*t,t,Cx);mgMatPut(o+${N.CZ}u*t,t,Cz);
  atomicStore(&nbSet[NB_S_COL_MG+o+${N.ACT}u*t],select(0u,1u,act));}
// level 1's node from the columns (each of the 8 slots looked up once): as mgCoarseNode
fn mgCoarseNode0(l:u32,i:u32,X:i32,Z:i32){
  let x0=2*X;let z0=2*Z;
  let s00=mg0(x0,z0);let s10=mg0(x0+1,z0);let s01=mg0(x0,z0+1);let s11=mg0(x0+1,z0+1);
  let s20=mg0(x0+2,z0);let s21=mg0(x0+2,z0+1);let s02=mg0(x0,z0+2);let s12=mg0(x0+1,z0+2);
  var D=mat3x3f();let act=s00!=NB_NONE||s10!=NB_NONE||s01!=NB_NONE||s11!=NB_NONE;
  if(s00!=NB_NONE){D+=colSym(s00,colLane(x0,z0),CF_D);}if(s10!=NB_NONE){D+=colSym(s10,colLane(x0+1,z0),CF_D);}
  if(s01!=NB_NONE){D+=colSym(s01,colLane(x0,z0+1),CF_D);}if(s11!=NB_NONE){D+=colSym(s11,colLane(x0+1,z0+1),CF_D);}
  let a=mgC0(s00,s10,x0,z0,0u);let b=mgC0(s01,s11,x0,z0+1,0u);let c=mgC0(s00,s01,x0,z0,1u);let d=mgC0(s10,s11,x0+1,z0,1u);
  D+=a+transpose(a)+b+transpose(b)+c+transpose(c)+d+transpose(d);
  var Cx=mgC0(s10,s20,x0+1,z0,0u)+mgC0(s11,s21,x0+1,z0+1,0u);var Cz=mgC0(s01,s02,x0,z0+1,1u)+mgC0(s11,s12,x0+1,z0+1,1u);
  if(!act){D=MG_I;Cx=mat3x3f();Cz=mat3x3f();}
  let o=mgNode(l,X,Z);let t=mgCnt(l);
  mgSymPut(o+${N.D}u*t,t,D);mgSymPut(o+${N.DINV}u*t,t,colInv3(D));mgMatPut(o+${N.CX}u*t,t,Cx);mgMatPut(o+${N.CZ}u*t,t,Cz);
  atomicStore(&nbSet[NB_S_COL_MG+o+${N.ACT}u*t],select(0u,1u,act));}
fn mgBv(l:u32,X:i32,Z:i32)->vec3f{if(!mgIn(l,X,Z)){return vec3f(0.0);}return mgV3(mgNode(l,X,Z)+${N.B}u*mgCnt(l),mgCnt(l));}
fn mgTailLevel(l:u32,lid:u32,up:bool){
  let w=mgW(l);let on=lid<u32(w.x*w.y);let X=i32(lid)%w.x;let Z=i32(lid)/w.x;let o=mgNode(l,X,Z);let t=mgCnt(l);
  var b=vec3f(0.0);var Di=mat3x3f();var Cxp=mat3x3f();var Cxm=mat3x3f();var Czp=mat3x3f();var Czm=mat3x3f();
  if(on){
    Di=mgDinv(l,X,Z);Cxp=mgC(l,X,Z,0u);Cxm=transpose(mgC(l,X-1,Z,0u));Czp=mgC(l,X,Z,1u);Czm=transpose(mgC(l,X,Z-1,1u));
    if(up){b=mgB(l,X,Z);mgPut3(o+${N.B}u*t,t,mgX(l,X,Z)+mgXPost(l+1u,X>>1u,Z>>1u));}
    else{for(var c=0;c<4;c++){b+=mgResid(l-1u,2*X+(c&1),2*Z+(c>>1));}mgPut3(o+${N.B}u*t,t,b);mgPut3(o+${N.X}u*t,t,vec3f(0.0));}}
  storageBarrier();
  let flip=select(0u,1u,up);let par=u32((X+Z)&1);let at=select(${N.X}u,${N.B}u,up)*t;
  for(var sw=0u;sw<4u;sw++){
    if(on&&par==((sw+flip)&1u)){
      let xp=select(mgX(l,X+1,Z),mgBv(l,X+1,Z),up);let xm=select(mgX(l,X-1,Z),mgBv(l,X-1,Z),up);
      let zp=select(mgX(l,X,Z+1),mgBv(l,X,Z+1),up);let zm=select(mgX(l,X,Z-1),mgBv(l,X,Z-1),up);
      mgPut3(o+at,t,Di*(b-Cxp*xp-Cxm*xm-Czp*zp-Czm*zm));}
    storageBarrier();}}
`;
}

/** The multigrid kernels' entry points (bodies; brick-column.wgsl.ts wraps them in its modules). */
/** gate (S3, in the composite solve's slots): the set word of the solve's open flag (MG_HEADER.OPEN); a closed slot's
 * V-cycle launches exit (their direct dispatches stay in every slot). */
export function colMgEntries(L: BrickLayout, gate?: number) {
  const p = colMgPlan(L), LD = p.widths.length - 1, ND = p.widths[LD]![0] * p.widths[LD]![1], n = 3 * ND;
  const tiles = (l: number) => Math.ceil(p.widths[l]![0] / 8) * Math.ceil(p.widths[l]![1] / 8);
  const nodes = (l: number) => p.widths[l]![0] * p.widths[l]![1];
  const PY = "mgPy=i32(cfg.w);", N = MG_NODE;
  const GY = gate === undefined ? PY : `if(lid==0u){mgGo=atomicLoad(&nbSet[${gate >>> 0}u]);}if(workgroupUniformLoad(&mgGo)==0u){return;}${PY}`;
  const GV = gate === undefined ? "" : "var<workgroup> mgGo:u32;\n";
  return {
    LD, tiles, nodes, T: p.tail,
    coarse: /* wgsl */`
@compute @workgroup_size(64) fn colMgCoarse(@builtin(global_invocation_id) gid:vec3u){
  ${PY}let w=mgW(cfg.z);if(gid.x>=u32(w.x*w.y)){return;}mgCoarseNode(cfg.z,gid.x);
}`,
    // the tail's setup: levels MG_T..MG_LD's blocks, then the dense level's inverse by in-place Gauss-Jordan,
    // element-parallel (pivot k: row k and column k staged, then every element at once; 2 barriers a pivot)
    setupTail: /* wgsl */`
var<workgroup> mgGj:array<f32,${n * n}>;
var<workgroup> mgRk:array<f32,${n}>;
var<workgroup> mgCk:array<f32,${n}>;
@compute @workgroup_size(256) fn colMgSetupTail(@builtin(local_invocation_index) lid:u32){
  ${PY}
  for(var l=MG_T;l<=MG_LD;l++){let w=mgW(l);if(lid<u32(w.x*w.y)){mgCoarseNode(l,lid);}storageBarrier();}
  let n=MG_N;let w=mgW(MG_LD);
  for(var e=lid;e<n*n;e+=256u){mgGj[e]=0.0;}
  workgroupBarrier();
  if(lid<n){
    let r=lid;let nd=r/3u;let a=r%3u;let X=i32(nd)%w.x;let Z=i32(nd)/w.x;let D=mgD(MG_LD,X,Z);
    for(var b=0u;b<3u;b++){mgGj[r*n+3u*nd+b]=D[b][a];}
    if(X+1<w.x){let C=mgC(MG_LD,X,Z,0u);for(var b=0u;b<3u;b++){mgGj[r*n+3u*(nd+1u)+b]=C[b][a];}}
    if(X>0){let C=mgC(MG_LD,X-1,Z,0u);for(var b=0u;b<3u;b++){mgGj[r*n+3u*(nd-1u)+b]=C[a][b];}}
    if(Z+1<w.y){let C=mgC(MG_LD,X,Z,1u);for(var b=0u;b<3u;b++){mgGj[r*n+3u*(nd+u32(w.x))+b]=C[b][a];}}
    if(Z>0){let C=mgC(MG_LD,X,Z-1,1u);for(var b=0u;b<3u;b++){mgGj[r*n+3u*(nd-u32(w.x))+b]=C[a][b];}}}
  workgroupBarrier();
  for(var k=0u;k<n;k++){
    if(lid<n){mgRk[lid]=mgGj[k*n+lid];mgCk[lid]=mgGj[lid*n+k];}
    workgroupBarrier();
    let p=mgCk[k];if(lid==0u&&!(p>0.0)){nbFail(NB_FAIL_PIVOT,0x434f0100u+k);}let q=1.0/p;
    for(var e=lid;e<n*n;e+=256u){
      let i=e/n;let j=e%n;var v=mgGj[e];
      if(i==k&&j==k){v=q;}else if(i==k){v*=q;}else if(j==k){v=-v*q;}else{v-=mgCk[i]*mgRk[j]*q;}
      mgGj[e]=v;}
    workgroupBarrier();}
  for(var e=lid;e<n*n;e+=256u){mgPut(MG_DENSE+e,mgGj[e]);}
}`,
    pre: /* wgsl */`
${GV}@compute @workgroup_size(256) fn colMgPre(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){${GY}mgTile(0u,wid.x,lid,0u);}`,
    restrict: /* wgsl */`
${GV}@compute @workgroup_size(256) fn colMgRestrict(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){${GY}mgRestrict(cfg.z,wid.x,lid);}`,
    rs: /* wgsl */`
${GV}@compute @workgroup_size(256) fn colMgRS(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){${GY}mgTile(cfg.z,wid.x,lid,0u);}`,
    post: /* wgsl */`
${GV}@compute @workgroup_size(256) fn colMgPost(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){${GY}mgTile(cfg.z,wid.x,lid,2u);}`,
    tail: /* wgsl */`
var<workgroup> mgDb:array<f32,${n}>;
${GV}@compute @workgroup_size(256) fn colMgTail(@builtin(local_invocation_index) lid:u32){
  ${GY}
  for(var l=MG_T;l<MG_LD;l++){mgTailLevel(l,lid,false);}
  let w=mgW(MG_LD);
  if(lid<MG_ND){let X=i32(lid)%w.x;let Z=i32(lid)/w.x;var b=vec3f(0.0);
    for(var c=0;c<4;c++){b+=mgResid(MG_LD-1u,2*X+(c&1),2*Z+(c>>1));}
    mgDb[3u*lid]=b.x;mgDb[3u*lid+1u]=b.y;mgDb[3u*lid+2u]=b.z;}
  workgroupBarrier();
  if(lid<MG_N){var a=0.0;for(var j=0u;j<MG_N;j++){a+=mgF(MG_DENSE+lid*MG_N+j)*mgDb[j];}mgPut(mgNode(MG_LD,i32(lid/3u)%w.x,i32(lid/3u)/w.x)+(${N.X}u+lid%3u)*MG_ND,a);}
  storageBarrier();
  for(var q=0u;q<MG_LD-MG_T;q++){mgTailLevel(MG_LD-1u-q,lid,true);}
}`,
  };
}
