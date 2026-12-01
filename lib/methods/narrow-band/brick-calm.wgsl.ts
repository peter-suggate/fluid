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
 * - hfCertTest, hfCertRing (H4, on a layout with calm true; CALM_CERT): the certificate, in the head after the
 *   census's tiers (brick-region-heat.wgsl.ts's head), its requests run there by hfPromote, hfPromoteClear and
 *   hfDemote. Its test refuses every case the latches above catch, so a real step never fires one.
 */
import { ARGS, BOX_TOKEN, BrickLayout, CALM_WORDS, LIST, NONE, brickAbiWGSL, resolveBox } from "./brick-abi";
import { CENSUS, RG } from "./brick-census.wgsl";
import { BRICK_SOURCE_BINDING, BRICK_SOURCE_WGSL } from "./brick-source.wgsl";
import { CFG, type BrickBinding, type BrickKernel, declareBindings } from "./brick-kernel";
import { BODIES_RO, BODY_CUTS_RO, pbBrickBodiesWGSL, type BrickBodiesFrame } from "./bodies-binding.wgsl";
import { CALM_PROMOTE_PASSES } from "./calm-column-model";
import { nbfMomentumWGSL, nbfVolumeWGSL } from "./velocity-formulas.wgsl";
import { levelSetFillWGSL } from "../../core/level-set-fill.wgsl";
import { geometricPlaneBoxWGSL } from "../../core/geometric-plane-box.wgsl";

/** Calm record words (a C slot, CALM_WORDS). */
export const CALM = { ETA: 0, NEW: 64, KIND: 128, LINK: 129, REQ: 130, DWELL: 131, TEST: 132 } as const;
/** The certificate (H4, hfCertTest and hfCertRing): a page column demotes after DWELL heads whose test and whose
 * 1-page-column ring's tests pass, and promotes at the first head either fails. The test, on the 4h tier's state that
 * a slab and a C column both keep (the C φ and U), so it reads the same whichever the column is: every vertex line
 * of the page column crosses zero once over the slab and the two pages above, the crossing at least LO tiles above
 * the slab's base and HI under its top (the step's SPAN latch's 0.5 and 1 plus REACH: a step moves η under REACH
 * tiles); to enter, every crossing under LO tiles into the base's upper page (the surface's own page is the base);
 * the slope between neighbouring lines at most SLOPE; the slab's faces under REACH 4h tiles a step; every slab tile
 * open (and with static tiles, neither closed nor inexact) and 4h; no F child and no region of heat 1 or more (RG_HEAT:
 * a source's, particles' or the certificate's detail trigger, which want the column finer; not the tier, whose 2 is
 * also the census's bookkeeping: an entering page's claims, held hot frames) in the page column's slab rows and the two
 * above; no rigid body's swept bounds plus REACH and a tile within the slab span (and the two pages above) of the
 * column or its ring columns (the swept bounding sphere: speed and spin over the stamp horizon). The slab has no solid handling: a static cut lives in an F brick
 * (the brick rule's h, and with static tiles an inexact tile's), so the F child test and the ring keep it a column
 * away, and a closed or inexact tile fails its column's tile test, so none lies in the slab span of the column or its
 * ring columns (only a column past the box's wall passes unseen, the box's wall being the slab's own closed face).
 * A ring column that is no base (a C column, DEEP below it or not, a slab's upper page) passes with no hazard at the
 * base's row (TEST 2: no F child, heat, source region, closed or inexact tile, entering or leaving): it is the slab's
 * side boundary, and failing it would chain promotions along the slabs' edge a page column a head (a promoted column
 * with no DEEP page under it failing its neighbours'). The ring is the margin (a drop's reach, its claims' pages, an F
 * child's column): a test over the 3 x 3 columns as well would be two columns of margin, and a drop would promote the
 * slabs four page columns from its own. A base is a page over a DEEP page, not
 * itself DEEP or STILL, with the page above it (the slab's upper page) resident: the slab is the surface's page and the
 * page over it where the surface lies low in its page (the lake's), so the air band lies in the slab and the page
 * below keeps its 16h hold. */
export const CALM_CERT = { dwell: 30, lo: 1, hi: 1.5, slope: 0.25, reach: 0.5 } as const;
export const CALM_KIND = { NONE: 0, BASE1: 1, BASE2: 2, UPPER: 3 } as const;
export const CALM_REQ = { NONE: 0, DEMOTE1: 1, DEMOTE2: 2, PROMOTE: 3 } as const;
/** FAIL_INFO words of the calm column's UNSUPPORTED latches. */
export const CALM_FAIL = {
  /** A demote's vertex line does not cross zero exactly once in the slab's span. */ NOT_CALM: 0x48460002,
  /** An HF page holds an F child. */ CHILD: 0x48460003,
  /** An unknown record KIND or REQ, or a two-page slab with no upper page. */ KIND: 0x48460004,
  /** A promote's C neighbour column has no crossing in the slab's span. */ HALO: 0x48460005,
  /** A step's η left the slab's span (under half a tile, or within a tile of its top); H4 promotes instead. */ SPAN: 0x48460006,
  /** A slab face's trace did not end (a NaN dt or velocity: nbfMomentumTrace's fatal case). */ TRACE: 0x48460007,
} as const;
if (CALM.TEST >= CALM_WORDS) throw new Error("calm record overflows CALM_WORDS");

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
const HF_ETA:u32=${u(CALM.ETA)};const HF_NEW:u32=${u(CALM.NEW)};const HF_FAIL_SPAN:u32=${u(CALM_FAIL.SPAN)};const HF_FAIL_TRACE:u32=${u(CALM_FAIL.TRACE)};const HF_KIND:u32=${u(CALM.KIND)};const HF_LINK:u32=${u(CALM.LINK)};const HF_REQ:u32=${u(CALM.REQ)};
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

const censusRO: BrickBinding = { name: "census", kind: "ro", type: "array<u32>" };
const kernel = (L: BrickLayout, label: string, body: string, vel = false, cert = false, extra: BrickBinding[] = []): BrickKernel => {
  const bindings = [CFG, setRW, dirRW, phiRW, ...(vel ? [velRO] : []), ...(cert ? [censusRO, BRICK_SOURCE_BINDING] : []), ...extra];
  const code = [brickAbiWGSL(L, { set: { name: "nbSet", atomic: true }, dir: { name: "dir", atomic: true } }), declareBindings(bindings), CALM_WGSL, body].join("\n");
  return { label, entry: label, code: resolveBox(L, code), bindings };
};

/** The slab velocity's shared helpers (brickCalmVelocityKernels). Past the box is past the lattice (nbCVertex's rule,
 * 242e7c4f; lane W3 2026-12-01): hvCorner reads far and hvLive is false past the box's walls (BOX_TOKEN), so a
 * padded lattice's padding is no surface; an unpadded lattice's text is unchanged (the token resolves to NB_LATTICE). */
const HV_WGSL = /* wgsl */`
fn hvDt()->f32{return nbRingF(cfg.x,NB_RING_DT);}
fn hvH()->f32{return nbRingF(cfg.x,NB_RING_H);}
fn hvBoxTiles()->vec3i{return ${BOX_TOKEN}/4;}
fn hvInBox(T:vec3i)->bool{return all(T>=vec3i(0))&&all(T<hvBoxTiles());}
fn hvUnit(a:u32)->vec3i{var e=vec3i(0);e[a]=1;return e;}
fn hvAt(base:u32,cs:u32,a:u32,j:u32)->u32{return base+NB_STRIDE*(cs+a*NB_CCAP)+j;}
// face (T, a)'s channel word; a face no box page holds (past the walls, or absent) is 0
fn hvFace(base:u32,T:vec3i,a:u32)->f32{let q=hfSlot(T>>vec3u(3u));if(q==NB_NONE||any(T<vec3i(0))){return 0.0;}return vel[hvAt(base,q,a,nbLocal(T))];}
// fgFaceOpen at a tile's lower face: inside the box, off its walls
fn hvOpen(T:vec3i,a:u32)->bool{var t=T;t[a]=0;return hvInBox(t)&&T[a]>0&&T[a]<hvBoxTiles()[a];}
// tile T's corner k (h): the C vertex (foCVertex's: PHI, far past the lattice, air where no page holds it)
fn hvCorner(T:vec3i,k:u32)->f32{
  let v=T+vec3i(i32(k&1u),i32((k>>1u)&1u),i32(k>>2u));
  if(any(v<vec3i(0))||any(4*v>${BOX_TOKEN})){return NB_PHI_FAR;}
  let q=nbCSlotOfPage(v>>vec3u(3u));if(q==NB_NONE){return NB_PHI_AIR_C;}
  return bitcast<f32>(phi[NB_PHI_C_PHI+NB_STRIDE*q+nbLocal(v)]);
}
fn hvCentre(T:vec3i)->f32{var m=0.0;for(var k=0u;k<8u;k++){m+=hvCorner(T,k);}return 0.125*m;}
// vLive4: in the lattice, a corner (or so the centre) under 0
fn hvLive(T:vec3i)->bool{
  if(any(T<vec3i(0))||any(4*T>=${BOX_TOKEN})){return false;}
  var m=hvCorner(T,0u);for(var k=1u;k<8u;k++){m=min(m,hvCorner(T,k));}
  return m<0.0;
}
// vOcc4: nbfOccupancy of the 4h centre at width 4
fn hvOcc(T:vec3i)->f32{return clamp(0.5-hvCentre(T)/16.0,0.0,1.0);}
`;

/** The calm column's handoff kernels (dispatch: C_ALL's G1). Throws on a layout without `calm`. `bodies`: the scene's
 * rigid bodies' frame (the certificate's body rule binds them). */
export function brickCalmKernels(L: BrickLayout, opt: { readonly bodies?: BrickBodiesFrame } = {}) {
  const bodies = opt.bodies;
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
  // The certificate (CALM_CERT), a workgroup a C_ALL page. hfCertTest: a base's test into TEST (1 pass, 0 fail; on
  // any other page 2 with no hazard at its row, else 0, and a C page's DWELL restarts); hfCertRing: a base's own TEST 1
  // and its 8 neighbours' 1 or 2 (at its row; a page column past the box's wall passes, a non-resident one inside
  // fails), the dwell and the request.
  const CERT = /* wgsl */`
const HF_TEST:u32=${u(CALM.TEST)};const HF_DWELL:u32=${u(CALM.DWELL)};
// A page's slab pages if it is a certificate base (an HF base's KIND; a C page over a DEEP page, neither DEEP nor
// STILL, its two pages above resident: two), else 0.
fn hfCertPages(s:u32)->u32{
  let cls=nbCRec(s,NB_REC_CLASS);
  if((cls&NB_CLASS_HF)!=0u){let k=hfWord(s,HF_KIND);return select(select(0u,1u,k==HF_BASE1),2u,k==HF_BASE2);}
  if((cls&(NB_CLASS_DEEP|NB_CLASS_STILL|NB_CLASS_ENTERING|NB_CLASS_LEAVING))!=0u){return 0u;}
  let P=nbKeyCoord(nbCRec(s,NB_REC_KEY));
  let b=hfSlot(P-vec3i(0,1,0));
  if(b==NB_NONE||(nbCRec(b,NB_REC_CLASS)&NB_CLASS_DEEP)==0u){return 0u;}
  if(hfSlot(P+vec3i(0,1,0))==NB_NONE){return 0u;}
  return 2u;
}
// A page column inside the box (its 4h columns' range)
fn hfInBox(P:vec3i)->bool{return all(vec2i(P.x,P.z)>=vec2i(0))&&all(8*vec2i(P.x,P.z)<hfTiles());}
`;
  const hfCertTest = kernel(L, "hfCertTest", BRICK_SOURCE_WGSL + CERT + (bodies ? pbBrickBodiesWGSL(bodies) + /* wgsl */`
// The body rule: a body whose swept bounds (its bounding sphere, moved by its speed and its spin's rim speed over the
// stamp horizon) plus a slab step's REACH and a tile of slack reach the box (lattice cells) refuses the column; an
// inverted body (solid outside its shape) refuses every column.
fn hfBodyNear(lo:vec3i,hi:vec3i)->bool{
  let h=pbH();let low=pbWorldCell(lo)-0.5*h;let high=pbWorldCell(hi)-0.5*h;let tile=4.0*max(h.x,max(h.y,h.z));
  for(var i=0u;i<pbBrickBodyCount();i++){
    let b=bodies[i];if(b.positionShape.w<0.0){return true;}
    let c=b.positionShape.xyz;let r=max(b.dimensions.w,0.0);
    let swept=r+(length(b.linearVelocity.xyz)+length(b.angularVelocity.xyz)*r)*max(pbBrickHorizon(),nbRingF(cfg.x,NB_RING_DT));
    if(distance(clamp(c,low,high),c)<=swept+tile*(1.0+${CALM_CERT.reach})){return true;}
  }
  return false;
}
` : "") + /* wgsl */`
var<workgroup> wGo:u32;var<workgroup> wY:array<f32,81>;var<workgroup> wBad:atomic<u32>;var<workgroup> wU:atomic<u32>;
@compute @workgroup_size(64) fn hfCertTest(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  let g=nbGroup(wid);
  var s=NB_NONE;
  if(lid==0u){wGo=0u;atomicStore(&wBad,0u);atomicStore(&wU,0u);
    if(g<nbListCount(NB_LIST_C_ALL)){s=nbListSlot(NB_LIST_C_ALL,g);wGo=hfCertPages(s)|0x100u;
      if((wGo&0xffu)==0u&&(nbCRec(s,NB_REC_CLASS)&NB_CLASS_HF)==0u){hfPut(s,HF_DWELL,0u);}}}
  let go=workgroupUniformLoad(&wGo);let pages=go&0xffu;
  if(go==0u){return;}
  s=nbListSlot(NB_LIST_C_ALL,g);
  let P=nbKeyCoord(nbCRec(s,NB_REC_KEY));let y0=8*P.y;let n=8*i32(pages);
  let hf=(nbCRec(s,NB_REC_CLASS)&NB_CLASS_HF)!=0u;
  // not a base: TEST 2 with no hazard at its row for a neighbour's ring (the base's rows: the page, the one above and
  // the two over them; no F child, region of heat 1 or more, source region${L.staticTiles ? ", closed or inexact tile" : ""}; not entering or
  // leaving), else 0. A C column beside a slab is its side boundary, not a reason to promote it.
  if(pages==0u){
    if(lid==0u&&(nbCRec(s,NB_REC_CLASS)&(NB_CLASS_ENTERING|NB_CLASS_LEAVING))!=0u){atomicStore(&wBad,1u);}
    if(lid<4u){
      let Q=P+vec3i(0,i32(lid),0);
      for(var r=0u;r<8u;r++){if(nbSourceRegion(2*Q+vec3i(i32(r&1u),i32((r>>1u)&1u),i32(r>>2u)))){atomicStore(&wBad,1u);}}
      let q=hfSlot(Q);
      if(q!=NB_NONE){
        if(nbCRec(q,NB_REC_C_CHILDREN)!=0u){atomicStore(&wBad,1u);}
        if((nbCRec(q,NB_REC_CLASS)&NB_CLASS_HF)==0u){
          for(var r=0u;r<8u;r++){if(census[${u(CENSUS.STRIDE)}*q+${u(CENSUS.REG)}+${u(RG.WORDS)}*r+${u(RG.HEAT)}]>=0x3f800000u){atomicStore(&wBad,1u);}}
        }
      }
    }${L.staticTiles ? `
    for(var pg=0;pg<2;pg++){
      for(var j=0u;j<8u;j++){let t=8*(P+vec3i(0,pg,0))+nbLocalCoord(lid+64u*j);if(all(t<NB_TILES)&&(nbTileClosed(t)||nbTileInexact(t))){atomicStore(&wBad,1u);}}
    }` : ""}
    workgroupBarrier();
    if(lid==0u){hfPut(s,HF_TEST,select(0u,2u,atomicLoad(&wBad)==0u));}
    return;
  }
  // the 9 x 9 vertex lines (a line past the box's high wall is the one inside it), over the slab and two pages above
  for(var i=lid;i<81u;i+=64u){
    let lx=i32(i%9u);let lz=i32(i/9u);var q=vec2i(8*P.x+lx,8*P.z+lz);
    if(lx==8&&hfLineOut(vec3i(q.x,y0,q.y))){q.x-=1;}
    if(lz==8&&hfLineOut(vec3i(q.x,y0,q.y))){q.y-=1;}
    let y=hfLineCross(q.x,q.y,y0,n+16);
    if(!(y>=${CALM_CERT.lo.toFixed(1)}&&y<=f32(n)-${CALM_CERT.hi.toFixed(1)})){atomicStore(&wBad,1u);}
    // entering: the crossings start in the base page (under LO into the page above), so of the two placements over a
    // DEEP page only the surface's own page is a base; a slab keeps its placement while the span rule holds
    if(!hf&&!(y<${(8 + CALM_CERT.lo).toFixed(1)})){atomicStore(&wBad,1u);}
    wY[i]=y;
  }
  // the slab's tiles: open${L.staticTiles ? ", neither closed nor inexact" : ""}, 4h; the fastest face
  for(var pg=0u;pg<pages;pg++){
    let q=hfSlot(P+vec3i(0,i32(pg),0));
    for(var j=0u;j<8u;j++){
      let l=lid+64u*j;
      if((phi[NB_PHI_C_FLAGS+NB_STRIDE*q+l]&NB_FLAG_OPEN)==0u||nbTileH(q,l)){atomicStore(&wBad,1u);}${L.staticTiles ? `
      {let t=8*(P+vec3i(0,i32(pg),0))+nbLocalCoord(l);if(nbTileClosed(t)||nbTileInexact(t)){atomicStore(&wBad,1u);}}` : ""}
      for(var a=0u;a<3u;a++){
        let v=abs(bitcast<f32>(vel[NB_VEL_C_U0+a*(NB_VEL_C_U1-NB_VEL_C_U0)+NB_STRIDE*q+l]));
        atomicMax(&wU,select(0x7f800000u,bitcast<u32>(v),v<3.0e38));
      }
    }
  }
  // no F child, no region of heat 1 or more (RG_HEAT) and no region a source reaches this step (a live drop: the head's claim) in
  // the page column's slab rows and the two above (an HF page's regions are the census's held words: its own test is
  // the lines'). The column's own: hfCertRing's ring is the one page column of margin about it.
  if(lid<pages+2u){
    let Q=P+vec3i(0,i32(lid),0);
    for(var r=0u;r<8u;r++){if(nbSourceRegion(2*Q+vec3i(i32(r&1u),i32((r>>1u)&1u),i32(r>>2u)))){atomicStore(&wBad,1u);}}
    let q=hfSlot(Q);
    if(q!=NB_NONE){
      if(nbCRec(q,NB_REC_C_CHILDREN)!=0u){atomicStore(&wBad,1u);}
      if((nbCRec(q,NB_REC_CLASS)&NB_CLASS_HF)==0u){
        for(var r=0u;r<8u;r++){if(census[${u(CENSUS.STRIDE)}*q+${u(CENSUS.REG)}+${u(RG.WORDS)}*r+${u(RG.HEAT)}]>=0x3f800000u){atomicStore(&wBad,1u);}}
      }
    }
  }
  workgroupBarrier();
  // the slope between neighbouring lines (a lane a column: its low line's to the +x and +z lines)
  {let i=(lid&7u)+9u*(lid>>3u);
   if(!(abs(wY[i+1u]-wY[i])<=${CALM_CERT.slope}&&abs(wY[i+9u]-wY[i])<=${CALM_CERT.slope})){atomicStore(&wBad,1u);}}
  workgroupBarrier();
  if(lid==0u){
    let reach=bitcast<f32>(atomicLoad(&wU))*nbRingF(cfg.x,NB_RING_DT)/(4.0*nbRingF(cfg.x,NB_RING_H));
    // no body near the slab span of the column or its ring (the slab has no solid handling)${bodies ? `
    let lo=8*vec3i(P.x-1,P.y,P.z-1);let hi=8*vec3i(P.x+2,P.y+i32(pages)+2,P.z+2);
    let near=hfBodyNear(4*lo,4*hi);` : `
    let near=false;`}
    hfPut(s,HF_TEST,select(0u,1u,atomicLoad(&wBad)==0u&&reach<=${CALM_CERT.reach}&&!near));
  }
}`, true, true, bodies ? [BODIES_RO, BODY_CUTS_RO] : []);
  const hfCertRing = kernel(L, "hfCertRing", CERT + /* wgsl */`
@compute @workgroup_size(64) fn hfCertRing(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  let g=nbGroup(wid);if(g>=nbListCount(NB_LIST_C_ALL)||lid!=0u){return;}
  let s=nbListSlot(NB_LIST_C_ALL,g);let pages=hfCertPages(s);if(pages==0u){return;}
  let P=nbKeyCoord(nbCRec(s,NB_REC_KEY));
  var ok=hfWord(s,HF_TEST)==1u;
  for(var k=0u;k<9u&&ok;k++){
    if(k==4u){continue;}
    let Q=P+vec3i(i32(k%3u)-1,0,i32(k/3u)-1);
    if(!hfInBox(Q)){continue;}
    let q=hfSlot(Q);
    ok=q!=NB_NONE&&(hfWord(q,HF_TEST)==1u||hfWord(q,HF_TEST)==2u);
  }
  if((nbCRec(s,NB_REC_CLASS)&NB_CLASS_HF)!=0u){if(!ok){hfPut(s,HF_REQ,HF_PROMOTE);}return;}
  let dwell=select(0u,hfWord(s,HF_DWELL)+1u,ok);
  if(dwell>=${CALM_CERT.dwell}u){hfPut(s,HF_DWELL,0u);hfPut(s,HF_REQ,select(HF_DEMOTE1,HF_DEMOTE2,pages==2u));}
  else{hfPut(s,HF_DWELL,dwell);}
}`);
  return { hfDemote, hfPromote, hfPromoteClear, hfEta, hfPhi, hfCertTest, hfCertRing };
}

/** The slab's lean velocity (S §5; lane H2's cost directive): an HF page leaves C_VEL (uAdvect, uTransfer, uExt4Seed)
 * and uExt4, and takes the C engine's 4h rules at its own tier from three passes over C_HF, a workgroup a page:
 * - hfAdvect (velocity-advect): UP of each of the page's faces is nbfMomentumTrace's departure (the same midpoint
 *   segments) in tile units through US, sampled trilinearly on the 4h faces (a tangential tap held at the box's last
 *   tile, a normal one at its walls' zero), where the face is open and a tile beside it live (vLive4); else 0. The
 *   certificate's reach (under REACH tiles a step) makes it one segment.
 * - hfTransfer (velocity-transfer): vcTransferPage's rules with no record to resolve (no F child within the
 *   certificate's ring, so no particle reaches a slab face): UP kept, gravity on a face where either tile's
 *   occupancy (vOcc4) or, failing both, coarse mass (vCoarseMass) holds, US = U = the value, the KICK bits.
 * - hfExtend (tail-extend, before uExt4; a workgroup a base, a lane a 4h column and axis): a face whose either tile
 *   is a liquid owner (its 4h centre under -0.001) or that is closed is its own seed (x4SeedCoarse's); the air faces
 *   over it take the last such face's pair up the column (the per-column constant extrapolation), so US is the
 *   value and UP its delta (ufxPublish4's), and fext4's seeds and state hold the pair as sources for a C neighbour's
 *   sweep (uExt4 reads its window's seeds) and the h finish. */
export function brickCalmVelocityKernels(L: BrickLayout) {
  if (!L.calm) throw new Error("Brick engine: the slab's velocity needs a layout with calm columns (BrickLayoutOptions.calm)");
  const velRW: BrickBinding = { name: "vel", kind: "rw", type: "array<f32>" };
  const fext4: BrickBinding = { name: "fext4", kind: "rw", type: "array<f32>" };
  const vk = (label: string, body: string, ext = false): BrickKernel => {
    const bindings = [CFG, setRW, dirRW, phiRW, velRW, ...(ext ? [fext4] : [])];
    const code = [brickAbiWGSL(L, { set: { name: "nbSet", atomic: true }, dir: { name: "dir", atomic: true } }), declareBindings(bindings), CALM_WGSL, HV_WGSL, body].join("\n");
    return { label, entry: label, code: resolveBox(L, code), bindings };
  };
  const hfAdvect = vk("hfAdvect", nbfMomentumWGSL + /* wgsl */`
// US along a at the tile-unit point q (trilinear on the 4h faces)
fn hvSample(q:vec3f,a:u32)->f32{
  let nt=hvBoxTiles();
  var g=q-vec3f(0.5);g[a]=q[a];
  var hi=vec3f(nt-vec3i(1));hi[a]=f32(nt[a]);
  g=clamp(g,vec3f(0.0),hi);
  let b=min(vec3i(floor(g)),max(vec3i(hi)-vec3i(1),vec3i(0)));let f=g-vec3f(b);
  var v=0.0;
  for(var k=0u;k<8u;k++){
    let o=vec3i(i32(k&1u),i32((k>>1u)&1u),i32(k>>2u));
    let w=select(1.0-f.x,f.x,o.x==1)*select(1.0-f.y,f.y,o.y==1)*select(1.0-f.z,f.z,o.z==1);
    if(w>0.0){v+=w*hvFace(NB_VEL_C_US0,b+o,a);}
  }
  return v;
}
fn nbxMomentumSample(q:vec3f,a0:u32,a1:u32)->vec3f{var v=vec3f(0.0);for(var a=a0;a<a1;a++){v[a]=hvSample(q,a);}return v;}
fn nbxMomentumHeld(q:vec3f)->vec3f{return clamp(q,vec3f(0.0),vec3f(hvBoxTiles()));}
fn nbxTraceCapped(){}
fn nbxTraceFatal(){nbFail(NB_FAIL_UNSUPPORTED,HF_FAIL_TRACE);}
@compute @workgroup_size(256) fn hfAdvect(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  let g=nbGroup(wid);if(g>=nbListCount(NB_LIST_C_HF)){return;}
  let s=nbListSlot(NB_LIST_C_HF,g);let O=nbCOrigin(s)>>vec3u(2u);
  let dt=hvDt();let h4=vec3f(4.0*hvH());
  for(var r=0u;r<2u;r++){
    let j=lid+256u*r;let T=O+nbLocalCoord(j);let live=hvLive(T);
    for(var a=0u;a<3u;a++){
      var u=0.0;
      if(hvOpen(T,a)&&(live||hvLive(T-hvUnit(a)))){var q=vec3f(T)+vec3f(0.5);q[a]=f32(T[a]);u=nbfMomentumTrace(q,a,dt,h4);}
      vel[hvAt(NB_VEL_C_UP0,s,a,j)]=u;
    }
  }
}`);
  const hfTransfer = vk("hfTransfer", levelSetFillWGSL + geometricPlaneBoxWGSL + nbfVolumeWGSL + /* wgsl */`
fn hvCoarseMass(T:vec3i)->bool{
  if(!hvInBox(T)){return false;}
  var v:array<f32,8>;var negative=0u;
  for(var k=0u;k<8u;k++){v[k]=hvCorner(T,k);negative+=select(0u,1u,v[k]<0.0);}
  if(negative==0u){return false;}
  return select(nbfCellFill(v),1.0,negative==8u)*64.0>0.05;
}
@compute @workgroup_size(256) fn hfTransfer(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  let g=nbGroup(wid);if(g>=nbListCount(NB_LIST_C_HF)){return;}
  let s=nbListSlot(NB_LIST_C_HF,g);let O=nbCOrigin(s)>>vec3u(2u);
  let dt=hvDt();let gravity=vec3f(nbRingF(cfg.x,NB_RING_GRAVITY),nbRingF(cfg.x,NB_RING_GRAVITY+1u),nbRingF(cfg.x,NB_RING_GRAVITY+2u));
  for(var r=0u;r<2u;r++){
    let j=lid+256u*r;let T=O+nbLocalCoord(j);let occ=hvOcc(T);var kick=0u;
    for(var a=0u;a<3u;a++){
      let iu=hvAt(NB_VEL_C_UP0,s,a,j);
      if(!hvOpen(T,a)){vel[iu]=0.0;vel[hvAt(NB_VEL_C_U0,s,a,j)]=0.0;vel[hvAt(NB_VEL_C_US0,s,a,j)]=0.0;continue;}
      let B=T-hvUnit(a);let occB=hvOcc(B);var value=vel[iu];
      if(occB>1e-5||occ>1e-5||hvCoarseMass(B)||hvCoarseMass(T)){value+=dt*gravity[a];kick|=NB_FLAG_KICK0<<a;}
      vel[hvAt(NB_VEL_C_US0,s,a,j)]=value;vel[hvAt(NB_VEL_C_U0,s,a,j)]=value;
    }
    let fw=NB_PHI_C_FLAGS+NB_STRIDE*s+j;phi[fw]=(phi[fw]&~(7u*NB_FLAG_KICK0))|kick;
  }
}`);
  const hfExtend = vk("hfExtend", /* wgsl */`
fn hvX4(cs:u32,j:u32,a:u32,v:vec3f){for(var region=0u;region<2u;region++){let i=cs*${2 * 512 * 3 * 3}u+region*4608u+9u*j+3u*a;fext4[i]=v.x;fext4[i+1u]=v.y;fext4[i+2u]=v.z;}}
fn hvOwner(T:vec3i)->bool{return hvInBox(T)&&hvCentre(T)< -0.001;}
@compute @workgroup_size(192) fn hfExtend(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  let g=nbGroup(wid);
  var s=NB_NONE;var pages=0u;
  if(g<nbListCount(NB_LIST_C_HF)){s=nbListSlot(NB_LIST_C_HF,g);pages=hfKindPages(s);}
  if(pages==0u){return;}
  let P=nbKeyCoord(nbCRec(s,NB_REC_KEY));let up=hfWord(s,HF_LINK);
  let a=lid/64u;let c=lid&63u;let x=8*P.x+i32(c&7u);let z=8*P.z+i32(c>>3u);
  var last=vec3f(0.0,0.0,-1.0);
  for(var k=0;k<8*i32(pages);k++){
    let T=vec3i(x,8*P.y+k,z);let cs=select(s,up,k>=8);let j=nbLocal(T);
    let B=T-hvUnit(a);
    var seed=vec3f(0.0,0.0,-1.0);
    let pair=vec2f(vel[hvAt(NB_VEL_C_U0,cs,a,j)],vel[hvAt(NB_VEL_C_UP0,cs,a,j)]);
    if(!hvInBox(B)){seed=vec3f(0.0,0.0,-1.0);}
    else if(!hvOpen(T,a)){seed=vec3f(pair,-1.0);}
    else if(hvOwner(B)||hvOwner(T)){seed=vec3f(pair,0.0);last=seed;}
    else if(last.z>=0.0){seed=last;}
    vel[hvAt(NB_VEL_C_US0,cs,a,j)]=seed.x;vel[hvAt(NB_VEL_C_UP0,cs,a,j)]=seed.x-seed.y;
    hvX4(cs,j,a,seed);
  }
}`, true);
  return { hfAdvect, hfTransfer, hfExtend };
}

/** The certificate's head placements (brick-region-heat.wgsl.ts brickRegionHeatSchedule's head, after regionStill:
 * the census's tiers are final for the head, and the census passes after it skip the HF pages): the test, the ring
 * and its requests, then the promotes (their halos read the records before the clear) and the demotes (whose lines
 * on a promoted neighbour's faces read its new φ). A workgroup a C_ALL page. */
export function brickCalmCertSchedule(L: BrickLayout, bodies?: BrickBodiesFrame) {
  const k = brickCalmKernels(L, bodies ? { bodies } : {}), g1 = { indirect: ARGS.PER_LIST * LIST.C_ALL + ARGS.G1 };
  return [k.hfCertTest, k.hfCertRing, k.hfPromote, k.hfPromoteClear, k.hfDemote].map(kernel => ({ kernel, dispatch: g1 }));
}

/** The NONE word, for readers of LINK. */
export const CALM_LINK_NONE = NONE;
