/**
 * The column solve's multigrid preconditioner (lanes C1/C2, column-design.md phase 1 S2b; the E4 benchmark's shape,
 * fluid-scratch/lod/c1/colbench.mts run 3): z = V(r) for the block 5-point chi system of brick-column.wgsl.ts.
 *
 * Levels on the box's 4h column grid: level 0 is the columns themselves (their records: D, the faces' -Pcd blocks,
 * r, z), levels 1.. aggregate 2 x 2 (piecewise-constant prolongation, Galerkin: D_P = sum D_c + the internal pairs'
 * C + C^T, C_P = the two crossing C's), stored by node in the set (BrickLayout set.colMg), down to a dense level of at
 * most 16 nodes (48 unknowns) inverted in place by Gauss-Jordan, a row a lane. A column whose page is no column base
 * is an identity row (D = I, no coupling, b = 0); a coarse node aggregates only its active children (none: identity).
 *
 * The V-cycle is symmetric (PCG needs it): the pre-smoother is 2 red-black block Gauss-Seidel sweeps (exact 3 x 3
 * solves) over the level from x = 0, the post-smoother its adjoint (the colours in reverse order); each workgroup
 * recomputes a ring around its tile so its tile is exactly the global sweeps' (mgTile). The post-smoother reads the pre-smoothed x and writes its result elsewhere (no tile reads a value another
 * tile of the same launch writes): level 0 pre-smooths into CF_AP (free between colUpd and the next colAp) and
 * post-smooths into CF_Z; a coarse level pre-smooths into X and post-smooths into B (its b is spent); the dense
 * level's x is X.
 *   colMgCoarse (cfg.z = l)  level l's blocks from level l - 1's, a lane a node; colMgDenseInv after the last
 *   colMgPre                 level 0: the pre-smoother on r
 *   colMgRS (cfg.z = l)      level l's right side from level l - 1's residuals, then the pre-smoother
 *   colMgDense               the dense level's right side and x = A^{-1} b
 *   colMgPost (cfg.z = l)    the post-smoother (level 0: into z)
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
}

/** The levels' widths and offsets (colMgLevels' widths, level 0 the box's columns). */
export function colMgPlan(L: BrickLayout): ColMgPlan {
  const widths = colMgLevels(L.box), offsets = [0];
  if (widths.length < 2) throw new Error("Brick engine: the column multigrid needs a box over 16 4h columns");
  let o = 0;
  for (let l = 1; l < widths.length; l++) { offsets.push(o); o += widths[l]![0] * widths[l]![1] * MG_NODE.WORDS; }
  const top = widths[widths.length - 1]!, n = 3 * top[0] * top[1];
  return { widths, offsets, dense: o, words: o + n * n };
}

/** The multigrid WGSL (appended to brick-column.wgsl.ts's COL_WGSL in its modules). */
export function colMgWGSL(L: BrickLayout): string {
  const p = colMgPlan(L), LD = p.widths.length - 1, top = p.widths[LD]!, ND = top[0] * top[1], n = 3 * ND;
  const sel = (vals: readonly number[], fmt: (v: number) => string) => vals.slice(1).reduce((acc: string, v, k) => `select(${acc},${fmt(v)},l==${k + 1}u)`, fmt(vals[0]!));
  const N = MG_NODE;
  return /* wgsl */`
const MG_LD:u32=${LD}u;const MG_ND:u32=${ND}u;const MG_N:u32=${n}u;const MG_DENSE:u32=${p.dense}u;
fn mgW(l:u32)->vec2i{return vec2i(${sel(p.widths.map(w => w[0]), v => `${v}`)},${sel(p.widths.map(w => w[1]), v => `${v}`)});}
fn mgOff(l:u32)->u32{return ${sel(p.offsets, v => `${v}u`)};}
fn mgF(i:u32)->f32{return bitcast<f32>(atomicLoad(&nbSet[NB_S_COL_MG+i]));}
fn mgPut(i:u32,v:f32){atomicStore(&nbSet[NB_S_COL_MG+i],bitcast<u32>(v));}
fn mgIn(l:u32,X:i32,Z:i32)->bool{let w=mgW(l);return X>=0&&Z>=0&&X<w.x&&Z<w.y;}
fn mgNode(l:u32,X:i32,Z:i32)->u32{return mgOff(l)+u32(Z*mgW(l).x+X)*${N.WORDS}u;}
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
  return atomicLoad(&nbSet[NB_S_COL_MG+mgNode(l,X,Z)+${N.ACT}u])!=0u;}
fn mgV3(i:u32)->vec3f{return vec3f(mgF(i),mgF(i+1u),mgF(i+2u));}
fn mgPut3(i:u32,v:vec3f){mgPut(i,v.x);mgPut(i+1u,v.y);mgPut(i+2u,v.z);}
fn mgSymAt(i:u32)->mat3x3f{let a=mgF(i);let b=mgF(i+1u);let c=mgF(i+2u);let d=mgF(i+3u);let e=mgF(i+4u);let g=mgF(i+5u);return mat3x3f(a,b,c,b,d,e,c,e,g);}
fn mgSymPut(i:u32,m:mat3x3f){mgPut(i,m[0][0]);mgPut(i+1u,m[0][1]);mgPut(i+2u,m[0][2]);mgPut(i+3u,m[1][1]);mgPut(i+4u,m[1][2]);mgPut(i+5u,m[2][2]);}
fn mgMatAt(i:u32)->mat3x3f{return mat3x3f(mgV3(i),mgV3(i+3u),mgV3(i+6u));}
fn mgMatPut(i:u32,m:mat3x3f){mgPut3(i,m[0]);mgPut3(i+3u,m[1]);mgPut3(i+6u,m[2]);}
// a face's Pcd (as ColFace.mt) without the face's other words
fn colMtAt(s:u32,l:u32,o:u32)->mat3x3f{return mat3x3f(colC3(s,l,o+19u),colC3(s,l,o+22u),colC3(s,l,o+25u));}
const MG_I=mat3x3f(1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0);
fn mgD(l:u32,X:i32,Z:i32)->mat3x3f{
  if(l==0u){let s=mg0(X,Z);if(s==NB_NONE){return MG_I;}return colSym(s,colLane(X,Z),CF_D);}
  return mgSymAt(mgNode(l,X,Z)+${N.D}u);}
fn mgDinv(l:u32,X:i32,Z:i32)->mat3x3f{
  if(l==0u){let s=mg0(X,Z);if(s==NB_NONE){return MG_I;}return colSym(s,colLane(X,Z),CF_DINV);}
  return mgSymAt(mgNode(l,X,Z)+${N.DINV}u);}
// A_{(X,Z),(X+1,Z)} (a = 0) or A_{(X,Z),(X,Z+1)} (a = 1); zero past the level or at an identity row (level 0: the
// record's -Pcd^T, as colApply's)
fn mgC(l:u32,X:i32,Z:i32,a:u32)->mat3x3f{
  if(!mgIn(l,X,Z)){return mat3x3f();}
  if(l==0u){let s=mg0(X,Z);if(s==NB_NONE){return mat3x3f();}
    let q=select(vec2i(X+1,Z),vec2i(X,Z+1),a==1u);if(mg0(q.x,q.y)==NB_NONE){return mat3x3f();}
    return (-1.0)*transpose(colMtAt(s,colLane(X,Z),select(CF_FX,CF_FZ,a==1u)));}
  return mgMatAt(mgNode(l,X,Z)+select(${N.CX}u,${N.CZ}u,a==1u));}
// the pre-smoothed x (level 0: CF_AP), the post-smoothed x (level 0: CF_Z; coarse: B; dense: X), b (level 0: CF_R)
fn mgX(l:u32,X:i32,Z:i32)->vec3f{
  if(!mgIn(l,X,Z)){return vec3f(0.0);}
  if(l==0u){let s=mg0(X,Z);if(s==NB_NONE){return vec3f(0.0);}return colC3(s,colLane(X,Z),CF_AP);}
  return mgV3(mgNode(l,X,Z)+${N.X}u);}
fn mgXPost(l:u32,X:i32,Z:i32)->vec3f{
  if(l==MG_LD){return mgX(l,X,Z);}
  if(!mgIn(l,X,Z)){return vec3f(0.0);}
  return mgV3(mgNode(l,X,Z)+${N.B}u);}
fn mgB(l:u32,X:i32,Z:i32)->vec3f{
  if(!mgIn(l,X,Z)){return vec3f(0.0);}
  if(l==0u){let s=mg0(X,Z);if(s==NB_NONE){return vec3f(0.0);}return colC3(s,colLane(X,Z),CF_R);}
  return mgV3(mgNode(l,X,Z)+${N.B}u);}
fn mgOffd(l:u32,X:i32,Z:i32,xm:vec3f,xp:vec3f,zm:vec3f,zp:vec3f)->vec3f{
  return mgC(l,X,Z,0u)*xp+transpose(mgC(l,X-1,Z,0u))*xm+mgC(l,X,Z,1u)*zp+transpose(mgC(l,X,Z-1,1u))*zm;}
// b - A x at level l with the pre-smoothed x
fn mgResid(l:u32,X:i32,Z:i32)->vec3f{
  if(!mgIn(l,X,Z)){return vec3f(0.0);}
  return mgB(l,X,Z)-mgD(l,X,Z)*mgX(l,X,Z)-mgOffd(l,X,Z,mgX(l,X-1,Z),mgX(l,X+1,Z),mgX(l,X,Z-1),mgX(l,X,Z+1));}
// The tile smoother: 2 red-black sweeps of exact 3 x 3 block solves, exactly the level's global red-black Gauss-Seidel:
// a workgroup runs its 8 x 8 tile and a ring MG_R = 3 wide around it (red-black information travels one node a half
// sweep, and a node outside the region is wrong only from the second half sweep on), plus a frozen outer ring, in
// workgroup memory, and writes its tile. mode 0: x from 0, b given; 1: b from the children's residuals (level l - 1),
// then as 0; 2 (post): x from the pre-smoothed x + the parent's post-smoothed x, the colours in reverse order (the
// pre-smoothing's adjoint, so the V-cycle is symmetric).
const MG_R:i32=3;const MG_E:u32=16u;
var<workgroup> mgTx:array<vec3f,256>;
var<workgroup> mgTb:array<vec3f,256>;
fn mgTile(l:u32,wid:u32,lid:u32,mode:u32){
  let w=mgW(l);let tw=(w.x+7)/8;let TX=i32(wid)%tw*8;let TZ=i32(wid)/tw*8;let OX=TX-MG_R-1;let OZ=TZ-MG_R-1;
  for(var i=lid;i<MG_E*MG_E;i+=64u){
    let ix=i%MG_E;let iz=i/MG_E;let X=OX+i32(ix);let Z=OZ+i32(iz);var v=vec3f(0.0);var b=vec3f(0.0);
    if(mgIn(l,X,Z)){
      if(mode==2u){v=mgX(l,X,Z)+mgXPost(l+1u,X>>1u,Z>>1u);}
      if(ix>0u&&iz>0u&&ix<MG_E-1u&&iz<MG_E-1u){
        if(mode==1u){for(var c=0;c<4;c++){b+=mgResid(l-1u,2*X+(c&1),2*Z+(c>>1));}}else{b=mgB(l,X,Z);}}}
    mgTx[i]=v;mgTb[i]=b;}
  workgroupBarrier();
  let flip=select(0u,1u,mode==2u);
  for(var sw=0u;sw<4u;sw++){
    for(var i=lid;i<MG_E*MG_E;i+=64u){
      let ix=i%MG_E;let iz=i/MG_E;let X=OX+i32(ix);let Z=OZ+i32(iz);
      if(ix>0u&&iz>0u&&ix<MG_E-1u&&iz<MG_E-1u&&mgIn(l,X,Z)&&u32((X+Z)&1)==((sw+flip)&1u)){
        let a=mgTb[i]-mgC(l,X,Z,0u)*mgTx[i+1u]-transpose(mgC(l,X-1,Z,0u))*mgTx[i-1u]-mgC(l,X,Z,1u)*mgTx[i+MG_E]-transpose(mgC(l,X,Z-1,1u))*mgTx[i-MG_E];
        mgTx[i]=mgDinv(l,X,Z)*a;}}
    workgroupBarrier();}
  let X=TX+i32(lid%8u);let Z=TZ+i32(lid/8u);
  if(mgIn(l,X,Z)){
    let i=u32(Z-OZ)*MG_E+u32(X-OX);let v=mgTx[i];
    if(mode==1u){mgPut3(mgNode(l,X,Z)+${N.B}u,mgTb[i]);}
    if(l==0u){let s=mg0(X,Z);if(s!=NB_NONE){colC3Put(s,colLane(X,Z),select(CF_AP,CF_Z,mode==2u),v);}}
    else{mgPut3(mgNode(l,X,Z)+select(${N.X}u,${N.B}u,mode==2u),v);}}}
`;
}

/** The multigrid kernels' entry points (bodies; brick-column.wgsl.ts wraps them in its modules). */
export function colMgEntries(L: BrickLayout) {
  const p = colMgPlan(L), LD = p.widths.length - 1, ND = p.widths[LD]![0] * p.widths[LD]![1], n = 3 * ND, S = n + 1;
  const tiles = (l: number) => Math.ceil(p.widths[l]![0] / 8) * Math.ceil(p.widths[l]![1] / 8);
  const nodes = (l: number) => p.widths[l]![0] * p.widths[l]![1];
  const PY = "mgPy=i32(cfg.w);", N = MG_NODE;
  return {
    LD, tiles, nodes,
    coarse: /* wgsl */`
@compute @workgroup_size(64) fn colMgCoarse(@builtin(global_invocation_id) gid:vec3u){
  ${PY}let l=cfg.z;let w=mgW(l);if(gid.x>=u32(w.x*w.y)){return;}
  let X=i32(gid.x)%w.x;let Z=i32(gid.x)/w.x;let k=l-1u;let x0=2*X;let z0=2*Z;
  var D=mat3x3f();var act=false;
  for(var c=0;c<4;c++){let cx=x0+(c&1);let cz=z0+(c>>1);if(mgAct(k,cx,cz)){D+=mgD(k,cx,cz);act=true;}}
  let a=mgC(k,x0,z0,0u);let b=mgC(k,x0,z0+1,0u);let c=mgC(k,x0,z0,1u);let d=mgC(k,x0+1,z0,1u);
  D+=a+transpose(a)+b+transpose(b)+c+transpose(c)+d+transpose(d);
  var Cx=mgC(k,x0+1,z0,0u)+mgC(k,x0+1,z0+1,0u);var Cz=mgC(k,x0,z0+1,1u)+mgC(k,x0+1,z0+1,1u);
  if(!act){D=MG_I;Cx=mat3x3f();Cz=mat3x3f();}
  let o=mgNode(l,X,Z);
  mgSymPut(o+${N.D}u,D);mgSymPut(o+${N.DINV}u,colInv3(D));mgMatPut(o+${N.CX}u,Cx);mgMatPut(o+${N.CZ}u,Cz);
  atomicStore(&nbSet[NB_S_COL_MG+o+${N.ACT}u],select(0u,1u,act));
}`,
    // In place: lane r holds row r. Pivot k: every other row eliminates column k against the raw row k (a_ij -=
    // a_ik a_kj / a_kk, a_ik = -a_ik / a_kk); row k is scaled by 1 / a_kk at the next pivot (its lane is idle at k,
    // and no lane reads row k after it), so one barrier a pivot.
    denseInv: /* wgsl */`
var<workgroup> mgGj:array<f32,${n * S}>;
@compute @workgroup_size(64) fn colMgDenseInv(@builtin(local_invocation_index) lid:u32){
  ${PY}let n=MG_N;let S=${S}u;let w=mgW(MG_LD);let r=lid;
  if(r<n){
    for(var c=0u;c<n;c++){mgGj[r*S+c]=0.0;}
    let nd=r/3u;let a=r%3u;let X=i32(nd)%w.x;let Z=i32(nd)/w.x;let D=mgD(MG_LD,X,Z);
    for(var b=0u;b<3u;b++){mgGj[r*S+3u*nd+b]=D[b][a];}
    if(X+1<w.x){let C=mgC(MG_LD,X,Z,0u);for(var b=0u;b<3u;b++){mgGj[r*S+3u*(nd+1u)+b]=C[b][a];}}
    if(X>0){let C=mgC(MG_LD,X-1,Z,0u);for(var b=0u;b<3u;b++){mgGj[r*S+3u*(nd-1u)+b]=C[a][b];}}
    if(Z+1<w.y){let C=mgC(MG_LD,X,Z,1u);for(var b=0u;b<3u;b++){mgGj[r*S+3u*(nd+u32(w.x))+b]=C[b][a];}}
    if(Z>0){let C=mgC(MG_LD,X,Z-1,1u);for(var b=0u;b<3u;b++){mgGj[r*S+3u*(nd-u32(w.x))+b]=C[a][b];}}}
  workgroupBarrier();
  for(var k=0u;k<n;k++){
    if(r<n&&r!=k){
      if(k>0u&&r==k-1u){let d=1.0/mgGj[r*S+r];for(var c=0u;c<n;c++){mgGj[r*S+c]*=d;}mgGj[r*S+r]=d;}
      let piv=mgGj[k*S+k];if(r==select(0u,1u,k==0u)&&!(piv>0.0)){nbFail(NB_FAIL_PIVOT,0x434f0100u+k);}
      let fk=mgGj[r*S+k]/piv;
      for(var c=0u;c<n;c++){mgGj[r*S+c]-=fk*mgGj[k*S+c];}
      mgGj[r*S+k]=-fk;}
    workgroupBarrier();}
  if(r==n-1u){let d=1.0/mgGj[r*S+r];for(var c=0u;c<n;c++){mgGj[r*S+c]*=d;}mgGj[r*S+r]=d;}
  if(r<n){for(var j=0u;j<n;j++){mgPut(MG_DENSE+r*n+j,mgGj[r*S+j]);}}
}`,
    pre: /* wgsl */`
@compute @workgroup_size(64) fn colMgPre(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){${PY}mgTile(0u,wid.x,lid,0u);}`,
    rs: /* wgsl */`
@compute @workgroup_size(64) fn colMgRS(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){${PY}mgTile(cfg.z,wid.x,lid,1u);}`,
    post: /* wgsl */`
@compute @workgroup_size(64) fn colMgPost(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){${PY}mgTile(cfg.z,wid.x,lid,2u);}`,
    dense: /* wgsl */`
var<workgroup> mgDb:array<f32,${n}>;
@compute @workgroup_size(64) fn colMgDense(@builtin(local_invocation_index) lid:u32){
  ${PY}let w=mgW(MG_LD);
  if(lid<MG_ND){let X=i32(lid)%w.x;let Z=i32(lid)/w.x;var b=vec3f(0.0);
    for(var c=0;c<4;c++){b+=mgResid(MG_LD-1u,2*X+(c&1),2*Z+(c>>1));}
    mgDb[3u*lid]=b.x;mgDb[3u*lid+1u]=b.y;mgDb[3u*lid+2u]=b.z;}
  workgroupBarrier();
  if(lid<MG_N){var a=0.0;for(var j=0u;j<MG_N;j++){a+=mgF(MG_DENSE+lid*MG_N+j)*mgDb[j];}mgPut(mgNode(MG_LD,i32(lid/3u)%w.x,i32(lid/3u)/w.x)+${N.X}u+lid%3u,a);}
}`,
  };
}
