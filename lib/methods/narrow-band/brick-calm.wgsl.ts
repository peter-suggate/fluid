/**
 * Calm columns (lane H; lane S's design, fluid-scratch/lod/s/calm-surface-design.md §5): the record, and the handoff
 * between a calm column's heightfield and the 4h C tier's vertex level set. The Float64 oracle is
 * calm-column-model.ts (calmDemoteEta, calmVertexEta, calmPromotePhi).
 *
 * A calm column is a page column's slab: one or two C pages from a base page (a page floor, so a 16h plane) up through
 * the surface and at least one 4h air layer, over whatever lies below (DEEP, STILL or C pages: the seam is a page face).
 * The slab's pages keep their C slots and C storage in place (their 4h faces are the slab's velocity), carry
 * F_CLASS.HF, and list on C_ACT and C_HF (brick-set.wgsl.ts setLists): their velocity is the C tier's (uAdvect,
 * uTransfer, the composite MG's C rows, the projection and uExt4 on C_ACT; uExt4Seed on C_LS then C_HF), their
 * surface the slab's η, written into their C φ each step (hfEta, hfPhi) so every reader of φ (the pressure's
 * ghost fluid, the neighbours' level set, the tier resolve, presentation) sees it. The surface is η at the column's 8 x 8 4h
 * columns, in the base page's record:
 *
 *   calm record (CALM_WORDS a C slot at NB_S_CALM, BrickLayout.set.calm; only on a layout with `calm`)
 *   - ETA (64 words, f32 bits): η of 4h column x | z << 3, in 4h tiles above the base page's floor (the base page's
 *     own frame keeps f32 precision: S §7);
 *   - KIND: NONE, BASE1 / BASE2 (the base page of a one- or two-page slab), UPPER (a two-page slab's upper page);
 *   - LINK: a base's upper slot (NONE for one page), an upper's base slot;
 *   - REQ: a handoff request on a base page, DEMOTE1 / DEMOTE2 (C -> HF, as a base of one or two pages) or PROMOTE;
 *   - DWELL: the certificate's dwell (H4).
 *   An unknown KIND or REQ latches FAIL.UNSUPPORTED (0x48460004).
 *
 * Kernels (a workgroup a C_ALL page, 64 lanes; a page without a request returns):
 * - hfDemote (C -> HF): a slab page with an F child latches 0x48460003; DEEP gives way to HF. η a column, the mean of its 4 vertex lines' φ crossings over the slab's span (the liquid
 *   volume of a column under the bilinear zero set), so the slab's U is the C faces unchanged. A vertex line that does
 *   not cross exactly once (liquid at the base, air at the top) latches 0x48460002: the column is not calm. A vertex
 *   line past the box's high wall (its page holds no slot) is the line inside it (the wall's mirror).
 * - hfPromote (HF -> C): φ at the slab's 4h vertices and the page above's, (y - η_v) / sqrt(1 + |∇η_v|²) in h,
 *   capped at NB_PHI_AIR_C (the C tier's far air); η_v the vertex heights whose bilinear column means are η (the mean
 *   of a vertex's 4 columns sharpened by CALM_PROMOTE_PASSES Richardson passes, calmVertexEta). Its halo columns read
 *   their own column's η: an HF neighbour's record, or a C neighbour's crossings (0x48460005 where it has none in the
 *   span), read from PHI (outside the step's levelAdvect every page's newest φ; hfPhi's PHI1 rule is the step's); the
 *   box's walls mirror. The vertex lines on the slab's high
 *   faces are the neighbour pages': a C neighbour keeps its own φ there. U is untouched.
 * - The step (after lcAdvect): hfEta, η in flux form into NEW, and the slab pages' opening φ copied into PHI1; then
 *   hfPhi, hfPromote's φ from NEW over the slab. The vertex lines a slab and a C column share are one value each: the
 *   slab's low-face lines are the slab's (hfPhi writes them), its high-face lines the C page's (lcAdvect). A C halo
 *   column reads all 4 of its lines, the slab's from the slab's opening copy in PHI1 (hfPhi rewrites PHI; reading the
 *   line it does not hold as its own other line put that column's η half a column off, 7-9% of a on the 1x lake's
 *   boundary columns against 5% inside), its own from the advected PHI1 (PHI still holds the step's opening φ until
 *   lcCouple: a step's lag).
 * - hfPromoteClear: the promoted pages' records and HF bits cleared (after hfPromote, so no halo read races a clear).
 */
import { BOX_TOKEN, BrickLayout, CALM_WORDS, NONE, brickAbiWGSL, resolveBox } from "./brick-abi";
import { CFG, type BrickBinding, type BrickKernel, declareBindings } from "./brick-kernel";
import { CALM_PROMOTE_PASSES } from "./calm-column-model";

/** Calm record words (a C slot, CALM_WORDS). */
export const CALM = { ETA: 0, NEW: 64, KIND: 128, LINK: 129, REQ: 130, DWELL: 131 } as const;
export const CALM_KIND = { NONE: 0, BASE1: 1, BASE2: 2, UPPER: 3 } as const;
export const CALM_REQ = { NONE: 0, DEMOTE1: 1, DEMOTE2: 2, PROMOTE: 3 } as const;
/** FAIL_INFO words of the calm column's UNSUPPORTED latches. */
export const CALM_FAIL = {
  /** A demote's vertex line does not cross zero exactly once in the slab's span. */ NOT_CALM: 0x48460002,
  /** An HF page holds an F child. */ CHILD: 0x48460003,
  /** An unknown record KIND or REQ, or a two-page slab with no upper page. */ KIND: 0x48460004,
  /** A promote's C neighbour column has no crossing in the slab's span. */ HALO: 0x48460005,
  /** A step's η left the slab's span (under half a tile, or within a tile of its top); H4 promotes instead. */ SPAN: 0x48460006,
} as const;
if (CALM.DWELL >= CALM_WORDS) throw new Error("calm record overflows CALM_WORDS");

const setRW: BrickBinding = { name: "set", kind: "rw", type: "array<atomic<u32>>" };
const dirRW: BrickBinding = { name: "dir", kind: "rw", type: "array<atomic<u32>>" };
const phiRW: BrickBinding = { name: "phi", kind: "rw", type: "array<u32>" };
const velRO: BrickBinding = { name: "vel", kind: "ro", type: "array<u32>" };

const u = (n: number) => `${n >>> 0}u`;
const CALM_WGSL = /* wgsl */`
// The channel hfVertexPhi reads: PHI (hfEta, hfDemote, hfPromote: outside levelAdvect PHI is every page's newest φ) or,
// with hfAdvected (hfPhi), PHI1 wherever it holds the step's newest φ: the advected φ of a C_LS page (lcAdvect, before
// lcCouple publishes it), an HF page's copy of its opening φ (hfEta), PHI on a STILL or DEEP page (held: its PHI1 is
// stale).
var<private> hfAdvected:bool=false;
const HF_ETA:u32=${u(CALM.ETA)};const HF_NEW:u32=${u(CALM.NEW)};const HF_FAIL_SPAN:u32=${u(CALM_FAIL.SPAN)};const HF_KIND:u32=${u(CALM.KIND)};const HF_LINK:u32=${u(CALM.LINK)};const HF_REQ:u32=${u(CALM.REQ)};
const HF_BASE1:u32=${u(CALM_KIND.BASE1)};const HF_BASE2:u32=${u(CALM_KIND.BASE2)};const HF_UPPER:u32=${u(CALM_KIND.UPPER)};
const HF_DEMOTE1:u32=${u(CALM_REQ.DEMOTE1)};const HF_DEMOTE2:u32=${u(CALM_REQ.DEMOTE2)};const HF_PROMOTE:u32=${u(CALM_REQ.PROMOTE)};
const HF_FAIL_NOT_CALM:u32=${u(CALM_FAIL.NOT_CALM)};const HF_FAIL_CHILD:u32=${u(CALM_FAIL.CHILD)};const HF_FAIL_KIND:u32=${u(CALM_FAIL.KIND)};const HF_FAIL_HALO:u32=${u(CALM_FAIL.HALO)};
// A page's C slot inside the box (the page window is toroidal: a page past a wall is never a slot's)
fn hfSlot(p:vec3i)->u32{if(any(p<vec3i(0))||any(32*p>=${BOX_TOKEN})){return NB_NONE;}return nbCSlotOfPage(p);}
fn hfAt(s:u32,k:u32)->u32{return NB_S_CALM+NB_CALM_WORDS*s+k;}
// HF on, DEEP off (a slab page is the slab's, never C_DEEP's)
fn hfClass(s:u32){let r=NB_D_CREC+32u*s+NB_REC_CLASS;atomicAnd(&dir[r],~NB_CLASS_DEEP);atomicOr(&dir[r],NB_CLASS_HF);}
fn hfWord(s:u32,k:u32)->u32{return atomicLoad(&nbSet[hfAt(s,k)]);}
fn hfPut(s:u32,k:u32,v:u32){atomicStore(&nbSet[hfAt(s,k)],v);}
// The box's 4h columns an axis (x, z): the walls are at their ends.
fn hfTiles()->vec2i{return vec2i(${BOX_TOKEN}.x/4,${BOX_TOKEN}.z/4);}
// Vertex φ (h) at tile vertex t: its page's C PHI (PHI1 by hfAdvected's rule); a page no C slot holds is far air.
fn hfVertexPhi(t:vec3i)->f32{
  let s=hfSlot(t>>vec3u(3u));
  if(s==NB_NONE){return NB_PHI_AIR_C;}
  if(hfAdvected&&(nbCRec(s,NB_REC_CLASS)&(NB_CLASS_STILL|NB_CLASS_DEEP))==0u){return bitcast<f32>(phi[NB_PHI_C_PHI1+NB_STRIDE*s+nbLocal(t)]);}
  return bitcast<f32>(phi[NB_PHI_C_PHI+NB_STRIDE*s+nbLocal(t)]);
}
// A vertex line's crossing (tiles above y0) over vertices y0 .. y0 + n; -1 where it does not cross exactly once with
// liquid at y0 and air at y0 + n.
fn hfLineCross(x:i32,z:i32,y0:i32,n:i32)->f32{
  var p0=hfVertexPhi(vec3i(x,y0,z));var y=-1.0;var signs=0u;
  let lo=p0;
  for(var j=0;j<n;j++){
    let p1=hfVertexPhi(vec3i(x,y0+j+1,z));
    if((p0<0.0)!=(p1<0.0)){signs++;y=f32(j)+p0/(p0-p1);}
    p0=p1;
  }
  if(signs!=1u||!(lo<0.0)||p0<0.0){return -1.0;}
  return y;
}
// A vertex line's x (or z) inside the box: the line on the high wall, when its page holds no slot, is the one inside.
fn hfLineOut(t:vec3i)->bool{return hfSlot(t>>vec3u(3u))==NB_NONE;}
fn hfLineIn(x:i32,z:i32,y0:i32,a:i32,b:i32)->vec2i{
  var q=vec2i(x+a,z+b);
  if(a==1&&hfLineOut(vec3i(q.x,y0,z))){q.x=x;}
  if(b==1&&hfLineOut(vec3i(q.x,y0,q.y))){q.y=z;}
  return q;
}
// A 4h column's η (tiles above y0) from its 4 vertex lines' crossings over y0 .. y0 + n; -1 where one does not cross once.
// A C column beside a slab reads its high lines in the slab's page (the slab's vertices: the shared line's one value).
fn hfColumnCross(x:i32,z:i32,y0:i32,n:i32)->f32{
  var sum=0.0;
  for(var c=0;c<4;c++){
    let q=hfLineIn(x,z,y0,c&1,c>>1u);
    let y=hfLineCross(q.x,q.y,y0,n);
    if(y<0.0){return -1.0;}
    sum+=y;
  }
  return 0.25*sum;
}
// A request's slab: 1 or 2 pages, from the record's REQ or KIND; 0 none; latches an unknown value.
fn hfReqPages(s:u32)->u32{
  let r=hfWord(s,HF_REQ);
  if(r==HF_DEMOTE1){return 1u;}if(r==HF_DEMOTE2){return 2u;}
  if(r!=0u&&r!=HF_PROMOTE){nbFail(NB_FAIL_UNSUPPORTED,HF_FAIL_KIND);}
  return 0u;
}
fn hfKindPages(s:u32)->u32{
  let k=hfWord(s,HF_KIND);
  if(k==HF_BASE1){return 1u;}if(k==HF_BASE2){return 2u;}
  if(k!=0u&&k!=HF_UPPER){nbFail(NB_FAIL_UNSUPPORTED,HF_FAIL_KIND);}
  return 0u;
}
// A column's η (tiles above y0) for a halo or a face: an HF record's bank src (ETA, or NEW in the step's hfPhi), a
// neighbour slab's a page higher, or a C column's crossings over y0 .. y0 + n (0x48460005 where it has none).
fn hfColumnEta(cx0:i32,cz0:i32,y0:i32,n:i32,src:u32)->f32{
  let c=hfColumnEtaOr(cx0,cz0,y0,n,src);
  if(c<0.0){nbFail(NB_FAIL_UNSUPPORTED,HF_FAIL_HALO);return 0.5*f32(n);}
  return c;
}
// hfColumnEta's value, -1 where a C column has no single crossing (the certificate's test: no latch).
fn hfColumnEtaOr(cx0:i32,cz0:i32,y0:i32,n:i32,src:u32)->f32{
  // the box's walls mirror the columns past them
  let nt=hfTiles();
  var cx=cx0;var cz=cz0;
  if(cx<0){cx=-1-cx;}if(cx>=nt.x){cx=2*nt.x-1-cx;}
  if(cz<0){cz=-1-cz;}if(cz>=nt.y){cz=2*nt.y-1-cz;}
  let q=hfSlot(vec3i(cx>>3u,y0>>3u,cz>>3u));
  let at=u32((cx&7)|((cz&7)<<3u));
  if(q!=NB_NONE){
    let k=hfWord(q,HF_KIND);
    if(k==HF_BASE1||k==HF_BASE2){return bitcast<f32>(hfWord(q,src+at));}
    if(k==HF_UPPER){return bitcast<f32>(hfWord(hfWord(q,HF_LINK),src+at))-8.0;}
  }
  // a neighbour slab based a page higher (its record frame 8 tiles up)
  let q1=hfSlot(vec3i(cx>>3u,(y0>>3u)+1,cz>>3u));
  if(q1!=NB_NONE){let k=hfWord(q1,HF_KIND);if(k==HF_BASE1||k==HF_BASE2){return bitcast<f32>(hfWord(q1,src+at))+8.0;}}
  return hfColumnCross(cx,cz,y0,n);
}
`;

const kernel = (L: BrickLayout, label: string, body: string, vel = false): BrickKernel => {
  const bindings = vel ? [CFG, setRW, dirRW, phiRW, velRO] : [CFG, setRW, dirRW, phiRW];
  const code = [brickAbiWGSL(L, { set: { name: "nbSet", atomic: true }, dir: { name: "dir", atomic: true } }), declareBindings(bindings), CALM_WGSL, body].join("\n");
  return { label, entry: label, code: resolveBox(L, code), bindings };
};

/** The calm column's handoff kernels (dispatch: C_ALL's G1). Throws on a layout without `calm`. */
export function brickCalmKernels(L: BrickLayout) {
  if (!L.calm) throw new Error("Brick engine: the calm-column kernels need a layout with calm columns (BrickLayoutOptions.calm)");
  const hfDemote = kernel(L, "hfDemote", /* wgsl */`
@compute @workgroup_size(64) fn hfDemote(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  let g=nbGroup(wid);if(g>=nbListCount(NB_LIST_C_ALL)){return;}
  let s=nbListSlot(NB_LIST_C_ALL,g);let pages=hfReqPages(s);if(pages==0u){return;}
  let P=nbKeyCoord(nbCRec(s,NB_REC_KEY));
  var up=NB_NONE;
  if(pages==2u){up=hfSlot(P+vec3i(0,1,0));if(up==NB_NONE){if(lid==0u){nbFail(NB_FAIL_UNSUPPORTED,HF_FAIL_KIND);}return;}}
  // a slab page holds no F child (the full engine owns that surface)
  if(nbCRec(s,NB_REC_C_CHILDREN)!=0u||(up!=NB_NONE&&nbCRec(up,NB_REC_C_CHILDREN)!=0u)){if(lid==0u){nbFail(NB_FAIL_UNSUPPORTED,HF_FAIL_CHILD);}return;}
  let x=8*P.x+i32(lid&7u);let z=8*P.z+i32(lid>>3u);
  let eta=hfColumnCross(x,z,8*P.y,8*i32(pages));
  if(eta<0.0){nbFail(NB_FAIL_UNSUPPORTED,HF_FAIL_NOT_CALM);}else{hfPut(s,HF_ETA+lid,bitcast<u32>(eta));}
  if(lid==0u){
    hfPut(s,HF_KIND,select(HF_BASE1,HF_BASE2,pages==2u));hfPut(s,HF_LINK,up);hfPut(s,HF_REQ,0u);
    hfClass(s);
    if(up!=NB_NONE){hfPut(up,HF_KIND,HF_UPPER);hfPut(up,HF_LINK,s);hfClass(up);}
  }
}`);
  // The promote's patch: the page column's 8 x 8 4h columns and a halo of 4 (16 x 16), patch (i, k) the column
  // 8 P.x - 4 + i, 8 P.z - 4 + k, and vertex (i, k) its low corner. Validity after each pass (i and k alike): the
  // vertex mean 1..15, a residual 1..14, then 2..14 and 2..13, then 3..13 after two passes: the page's vertices 4..11
  // and their central differences 3..12.
  if (CALM_PROMOTE_PASSES !== 2) throw new Error("hfPromote's halo is sized for two passes");
  const phiKernel = (step: boolean) => kernel(L, step ? "hfPhi" : "hfPromote", /* wgsl */`
const HF_SRC:u32=${step ? "HF_NEW" : "HF_ETA"};
var<workgroup> wE:array<f32,256>;var<workgroup> wV:array<f32,256>;var<workgroup> wR:array<f32,256>;var<workgroup> wGo:u32;
fn hfA(i:u32)->f32{return 0.25*(wV[i]+wV[i+1u]+wV[i+16u]+wV[i+17u]);} // a column's mean of its 4 vertices
fn hfP(i:u32)->f32{return 0.25*(wR[i-17u]+wR[i-16u]+wR[i-1u]+wR[i]);} // a vertex's mean of its 4 columns
@compute @workgroup_size(64) fn ${step ? "hfPhi" : "hfPromote"}(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  let g=nbGroup(wid);
  var s=NB_NONE;var pages=0u;
  hfAdvected=${step ? "true" : "false"};
  ${step ? `// the step: every slab's base page on C_HF (an upper page's base writes it)
  if(lid==0u){wGo=0u;if(g<nbListCount(NB_LIST_C_HF)){s=nbListSlot(NB_LIST_C_HF,g);wGo=hfKindPages(s);}}
  pages=workgroupUniformLoad(&wGo);
  if(pages==0u){return;}
  s=nbListSlot(NB_LIST_C_HF,g);` : `if(lid==0u){wGo=0u;if(g<nbListCount(NB_LIST_C_ALL)){s=nbListSlot(NB_LIST_C_ALL,g);let r=hfWord(s,HF_REQ);if(r==HF_PROMOTE){wGo=hfKindPages(s);if(wGo==0u){nbFail(NB_FAIL_UNSUPPORTED,HF_FAIL_KIND);}}}}
  pages=workgroupUniformLoad(&wGo);
  if(pages==0u){return;}
  s=nbListSlot(NB_LIST_C_ALL,g);`}
  let P=nbKeyCoord(nbCRec(s,NB_REC_KEY));let y0=8*P.y;let n=8*i32(pages);
  for(var q=0u;q<4u;q++){let i=lid+64u*q;wE[i]=hfColumnEta(8*P.x-4+i32(i&15u),8*P.z-4+i32(i>>4u),y0,n,HF_SRC);}
  workgroupBarrier();
  for(var q=0u;q<4u;q++){let i=lid+64u*q;let a=i&15u;let b=i>>4u;if(a>=1u&&b>=1u){wR[i]=wE[i];}else{wR[i]=0.0;}}
  workgroupBarrier();
  for(var q=0u;q<4u;q++){let i=lid+64u*q;let a=i&15u;let b=i>>4u;wV[i]=select(0.0,0.25*(wE[i-17u]+wE[i-16u]+wE[i-1u]+wE[i]),a>=1u&&b>=1u);}
  workgroupBarrier();
  for(var it=0u;it<2u;it++){
    for(var q=0u;q<4u;q++){let i=lid+64u*q;let a=i&15u;let b=i>>4u;if(a>=1u&&a<=14u&&b>=1u&&b<=14u){wR[i]=wE[i]-hfA(i);}}
    workgroupBarrier();
    var nv:array<f32,4>;
    for(var q=0u;q<4u;q++){let i=lid+64u*q;let a=i&15u;let b=i>>4u;nv[q]=wV[i];if(a>=2u&&a<=14u&&b>=2u&&b<=14u){nv[q]+=hfP(i);}}
    workgroupBarrier();
    for(var q=0u;q<4u;q++){wV[lid+64u*q]=nv[q];}
    workgroupBarrier();
  }
  // φ (h) at the page column's vertex line (x, z): its slab pages' and the page above's 8 vertices each
  let x=lid&7u;let z=lid>>3u;let i=(x+4u)+16u*(z+4u);
  let ev=wV[i];let gx=0.5*(wV[i+1u]-wV[i-1u]);let gz=0.5*(wV[i+16u]-wV[i-16u]);let inv=inverseSqrt(1.0+gx*gx+gz*gz);
  for(var pg=0;pg<=i32(pages);pg++){
    let q=hfSlot(P+vec3i(0,pg,0));if(q==NB_NONE){continue;}
    for(var j=0;j<8;j++){
      let y=f32(8*pg+j);
      phi[NB_PHI_C_PHI+NB_STRIDE*q+nbLocal(vec3i(i32(x),j,i32(z)))]=bitcast<u32>(min(4.0*(y-ev)*inv,NB_PHI_AIR_C));
    }
  }${step ? `
  // the step's η is the record's now (no lane of this pass reads ETA: the halo reads NEW)
  hfPut(s,HF_ETA+lid,hfWord(s,HF_NEW+lid));` : ""}
}`);
  const hfPromote = phiKernel(false), hfPhi = phiKernel(true);
  // The step's η (S §5.2, calmEta): the flux form over the slab's 4h faces of the opening extended velocity US (as
  // the C level set's advection reads it), a face's wetted fraction from the mean η of its two columns, the bottom
  // face's v the inflow from below. A column's neighbour η is calmColumnEta's (an HF record's ETA, a C column's
  // crossings); the box's walls mirror (their faces' US is the wall's zero). Into NEW: hfPhi reads it.
  const hfEta = kernel(L, "hfEta", /* wgsl */`
var<workgroup> wGo:u32;
fn hfUS(t:vec3i,a:u32)->f32{
  if(any(t<vec3i(0))){return 0.0;}
  let q=hfSlot(t>>vec3u(3u));
  if(q==NB_NONE){return 0.0;}
  return bitcast<f32>(vel[NB_VEL_C_US0+a*(NB_VEL_C_US1-NB_VEL_C_US0)+NB_STRIDE*q+nbLocal(t)]);
}
// Σ over the slab's tiles of a face's wetted fraction (η e in tiles above y0) times its US along a
fn hfFlux(t:vec2i,y0:i32,n:i32,e:f32,a:u32)->f32{
  var q=0.0;
  for(var j=0;j<n;j++){let f=clamp(e-f32(j),0.0,1.0);if(f>0.0){q+=f*hfUS(vec3i(t.x,y0+j,t.y),a);}}
  return q;
}
@compute @workgroup_size(64) fn hfEta(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  let g=nbGroup(wid);
  var s=NB_NONE;
  if(lid==0u){wGo=0u;if(g<nbListCount(NB_LIST_C_HF)){s=nbListSlot(NB_LIST_C_HF,g);wGo=hfKindPages(s);}}
  let pages=workgroupUniformLoad(&wGo);
  if(pages==0u){return;}
  s=nbListSlot(NB_LIST_C_HF,g);
  let P=nbKeyCoord(nbCRec(s,NB_REC_KEY));let y0=8*P.y;let n=8*i32(pages);
  let x=8*P.x+i32(lid&7u);let z=8*P.z+i32(lid>>3u);
  let e=bitcast<f32>(hfWord(s,HF_ETA+lid));
  let ex0=0.5*(e+hfColumnEta(x-1,z,y0,n,HF_ETA));let ex1=0.5*(e+hfColumnEta(x+1,z,y0,n,HF_ETA));
  let ez0=0.5*(e+hfColumnEta(x,z-1,y0,n,HF_ETA));let ez1=0.5*(e+hfColumnEta(x,z+1,y0,n,HF_ETA));
  let flux=hfUS(vec3i(x,y0,z),1u)+hfFlux(vec2i(x,z),y0,n,ex0,0u)-hfFlux(vec2i(x+1,z),y0,n,ex1,0u)+hfFlux(vec2i(x,z),y0,n,ez0,2u)-hfFlux(vec2i(x,z+1),y0,n,ez1,2u);
  let next=e+nbRingF(cfg.x,NB_RING_DT)/(4.0*nbRingF(cfg.x,NB_RING_H))*flux;
  // the slab keeps liquid at its base and an air layer at its top (H4's certificate promotes before either fails)
  if(!(next>0.5&&next<f32(n)-1.0)){nbFail(NB_FAIL_UNSUPPORTED,HF_FAIL_SPAN);}
  hfPut(s,HF_NEW+lid,bitcast<u32>(next));
  // the slab pages' opening φ into PHI1, the shared lines' value hfPhi's C halo columns read (hfPhi rewrites PHI; no
  // pass of this one reads PHI1)
  for(var pg=0u;pg<pages;pg++){
    let q=select(s,hfWord(s,HF_LINK),pg==1u);
    for(var j=0u;j<8u;j++){let i=NB_STRIDE*q+lid+64u*j;phi[NB_PHI_C_PHI1+i]=phi[NB_PHI_C_PHI+i];}
  }
}`, true);

  const hfPromoteClear = kernel(L, "hfPromoteClear", /* wgsl */`
@compute @workgroup_size(64) fn hfPromoteClear(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  let g=nbGroup(wid);if(g>=nbListCount(NB_LIST_C_ALL)||lid!=0u){return;}
  let s=nbListSlot(NB_LIST_C_ALL,g);if(hfWord(s,HF_REQ)!=HF_PROMOTE){return;}
  let up=hfWord(s,HF_LINK);
  for(var k=0u;k<NB_CALM_WORDS;k++){hfPut(s,k,0u);}
  atomicAnd(&dir[NB_D_CREC+32u*s+NB_REC_CLASS],~NB_CLASS_HF);
  if(up!=NB_NONE){for(var k=0u;k<NB_CALM_WORDS;k++){hfPut(up,k,0u);}atomicAnd(&dir[NB_D_CREC+32u*up+NB_REC_CLASS],~NB_CLASS_HF);}
}`);
  return { hfDemote, hfPromote, hfPromoteClear, hfEta, hfPhi };
}

/** The NONE word, for readers of LINK. */
export const CALM_LINK_NONE = NONE;
