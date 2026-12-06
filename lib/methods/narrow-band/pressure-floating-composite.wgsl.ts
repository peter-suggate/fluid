/**
 * The brick engine's floating components: the composite pressure rows' connected components (h rows, pres F, and the
 * C rows, pres C: the native 4h rows and the DEEP16 rows) that no Dirichlet face reaches, each given compatible data
 * and a gauge before the multigrid setup. pressure-floating.wgsl.ts is the detail engine's all-h version (gauged by its
 * parent); the Float64 mirror of this one is pressure-floating.ts anchorFloatingComposite.
 *
 * A liquid region the walls and solids seal (a game's fill stroke closing over moving water, the last air of a closed
 * chamber displaced) has rows summing to zero, A 1 = 0 on the component: the operator is singular there, the aggregation
 * keeps the constant (P 1 = 1) so every coarse level is singular on its aggregates, and the RHS sums to the
 * discretisation's flux mismatch, so it is incompatible: PCG caps every step, loses conjugacy (p.q < 0) and the
 * velocities blow up (the sealed dam's FAIL 0x450 info 0x4c540000 at step 35, dam-break-boxes' corner chamber).
 *
 * The Neumann problem's two conditions, exactly:
 * - Compatible data: each row i of the component loses m w_i, m = sum(b) / sum(w), w_i the row's volume in h cells
 *   (an h row's open fraction FRAC, a native row 64, a DEEP16 row 4096). The rows' RHS are -h^2 div scaled by the same
 *   volumes (a native row is band-equivalent, -64 h^2 div), so this is a uniform divergence m / h^2 over the pocket's
 *   liquid: the volume source lane F's rate already writes, h^2 rate capacity a row, and sum(b - m w) = 0.
 * - The gauge: the pocket's pressure level is undetermined by an incompressible liquid in rigid walls, so it is set by
 *   its history. The root (the component's least row id: an h row when it has one) is pinned to its own start X, the
 *   pressure it held at the end of the last step (rowsF / rowsC write the warm start into X; pmgGuess writes Z): its
 *   diagonal doubles and its RHS gains diagonal x X. Summing the pinned system over the component gives
 *   d (x_root - X_root) = sum(b - m w) = 0, so x_root = X_root and A x = b - m w on every row; the faces' velocities
 *   (projectF / projectC, from the face cache and the rows' couplings, which the pin is not) are the Neumann
 *   solution's. A pocket sealed while pressurised keeps its pressure, continuous in time (a moving root carries the
 *   pressure of the cell it moves to, the flow's own continuity). The pin gives every component a Dirichlet row, so
 *   every level's aggregates are nonsingular.
 *
 * Anchors (rows whose A 1 is above FLOAT_EXCESS of their diagonal: an air face, a coupling to a cell with no row) are
 * of two kinds. A separated wall (FLAGS bit 8 + a, decided by the build and pmgWallsG at the guess; Chentanez & Mueller
 * 2012) is a Dirichlet face too, a cavity at zero pressure, so a component whose rows' excess is all separated walls is
 * not singular and its data stay as built; but the walls' one re-decision at the first slot (pmgWallsF / pmgWallsC)
 * could attach its last separated wall and leave the solve singular mid-Krylov. A row of a component without a hard
 * anchor (floating, or held only by separated walls) is marked FROZEN (FLAGS bit 11) and its walls are not re-decided
 * in this solve: the guess's decision is the active set (the HIK step taken once), the system stays nonsingular, and
 * the next step's guess decides again. A floating component's walls are all attached (any constant above the walls'
 * lift is in the complementarity's solution set, so all-attached is always feasible).
 *
 * Rigid bodies (the monolithic coupling, A' = A + (1/h) J M~ J^T, pmgBodyJ's words): 1^T A' 1 = (1/h) |J^T 1|^2_M~, so
 * a component is nonsingular in A' exactly when some dynamic body's J^T 1 on it (its rows' face areas, the 6-vector of
 * force and torque a unit pressure on the component puts on the body) is nonzero in M~'s range. The face areas are
 * quarters of h^2 (pbCoupleBody), so for a free body (M~ SPD) the test is exact in integers: the quarters' sum L and
 * their moments T = sum (c - c0) x q about the body's own cell c0, either nonzero. A closed body surface telescopes to
 * L = T = 0: a body wholly inside a pocket leaves it floating, and the projection and pin are exact for A' (B 1 = 0).
 * A bearing (M~ = inv s s^T, one axial degree) anchors when |sum inv s.j_c| > FLOAT_EXCESS sum |inv s.j_c| (the same
 * scale-free cancellation test as the rows' A 1); a held bearing (inv = 0), a fixed or a static body adds nothing (it
 * is a wall). A body-anchored component is hard: data as built, no pin, not FROZEN.
 *
 * Four pieces, every row of the setup's bricks and of C_ALL's pages in one launch each (MG_GATE.FL: C_ALL's pages, then
 * the row bricks, 512 lanes, a lane a row), after pmgWallsG and before setupF, with pres as scratch: a row's label in D,
 * its local root's weight sum in Q and RHS sum in R, a C row's coupling sum in Z (all rewritten by setupF and coarsenC):
 * - pmgFloatCLocal (pres plain): a workgroup's rows united within it by a union-find in workgroup memory (a brick's h
 *   rows by their lower K, a page's C rows by its tiles' K, a DEEP16 row's tiles to its origin), each row's A 1 less its
 *   separated walls' couplings giving its anchor bits (31 hard, 30 separated wall), and at each local root (the least
 *   row of a local component: LOCAL, bit 29) its rows' anchors, weight and RHS; every other row's label names its local
 *   root. A local root with a hard anchor is joined to the ground at once (its label's parent all ones) and sums
 *   nothing: the common case (a brick or page touching the air) costs no global work after this. An h row's A 1 is from
 *   its own and its upper neighbours' couplings. A C row's from its tiles' K and the K of the C tiles above them, and
 *   the h rows across its seam faces: a row no neighbouring tile may hold h cells of is decided here (Z = -1); another
 *   keeps its in-page sum in Z for the h side to complete;
 * - pmgFloatCHook (atomic): the couplings that leave a workgroup unite its local roots in the global union-find (a
 *   lock-free union-find: the larger root hooks to the smaller by CAS, finds halve their paths, a root reaching the
 *   ground takes it; Jaiganesh & Burtscher 2018, ECL-CC; finds start only at local roots): an h row's lower K across
 *   its brick's low faces and its K and KU into C rows (adding the coupling into the C row's Z), a C tile's K across
 *   its page's low faces; a lane leaves a (local root, local root) link its predecessor along the face already takes.
 *   Workgroup 0 clears the body table;
 * - pmgFloatCSum (atomic): each local root not joined to the ground adds its sums and anchors into its global root and
 *   sets GO (pmgTop FL+4); an undecided C row's anchors from DIAG - Z go to its root; with bodies, the body bricks' h
 *   rows add J^T 1 into the (body, root) table (open addressing by CAS, FL_BODY_ENTRIES; full latches
 *   NB_FAIL_UNSUPPORTED FLOAT_FAIL_BODIES);
 * - pmgFloatCFix (pres plain), only when GO is set (a step with every component on the ground returns at once): the
 *   table's anchored roots are hard; a workgroup's local roots walk to their global root once for its rows; FROZEN set
 *   or cleared on every row; a floating component's rows take m w off, and its root the pin. The walls' slot
 *   re-decision (pmgWallsF / pmgWallsC) honours FROZEN only under GO, so a step without Fix ignores stale flags;
 * - pmgSetupClear writes the launch's arguments and the row bricks' count (pmgTop FL), and zeroes FL's counters and GO.
 * Sum and Fix stay two launches: a grid-wide completion counter is not exact under WebGPU's memory model (no ordering
 * across workgroups within a dispatch), and setupF and coarsenC are register-bound; Fix's early exit costs a launch.
 * Labels are row ids + 1 in bits 0..26 (0 a root, all ones the ground): an h row 512 slot + cell, a C row 512 (F cap +
 * C slot) + tile; a C row's separated wall count in bits 27..28.
 */
import { type BrickLayout, brickAbiWGSL } from "./brick-abi";
import { CFG, type BrickBinding, type BrickKernel, type BrickPlacement, declareBindings } from "./brick-kernel";
import { FLOAT_EXCESS } from "./pressure-floating.wgsl";
import { P_FLAG, P_WALL_C, pressureResolveBox } from "./pressure-composite.wgsl";
import { NP_K } from "./pressure-rows.wgsl";
import { deep16CoreWGSL } from "./pressure-deep16.wgsl";

/** pmgTop FL's words: [0] the row bricks' count of the FL launch, [1] the step's floating components, [2] their rows,
 * [3] the components held only by separated walls (FROZEN, data as built), [4] GO: a component this step with no
 * ground-linked root (pmgFloatCSum; pmgFloatCFix runs, and the walls honour FROZEN, only when set), then the body table
 * (FL_BODY_ENTRIES entries of FL_BODY_WORDS: key, J^T 1's integer quarters L and T, a hinge's V and S, flags). */
export const FL_GO = 4, FL_TABLE = 5, FL_BODY_ENTRIES = 64, FL_BODY_WORDS = 10;
export const FL_WORDS = FL_TABLE + FL_BODY_ENTRIES * FL_BODY_WORDS;
/** A DEEP16 row's and a native row's volumes in h cells (their RHS's band-equivalent scale). */
export const FL_W_NATIVE = 64, FL_W_DEEP = 4096;
/** Row ids (512 (F cap + C cap)) and the ground (all ones) must fit the labels' 27 bits. */
export const FL_ID_BITS = 27;

/** The monolithic body coupling's WGSL (pressure-mgpcg.ts' MB and body helpers: mbBrick, mbWord, mbV, MB_Q, mbHinge)
 * and the bindings it reads (pmgB, the bodies, their cuts, the motors). */
export interface FloatingCompositeBodies { readonly wgsl: string; readonly bindings: readonly BrickBinding[]; readonly capacity: number }
export interface FloatingCompositeOptions {
  /** The setup's bricks: the live lists' HB (pmgF HBL), or F_ALL. */
  readonly live: boolean;
  /** pmgF's HBL word (mgLayout(L).HBL). */
  readonly hbl: number;
  /** pmgTop's FL word (mgTopLayout FL). */
  readonly fl: number;
  /** The launch's indirect arguments (MG_GATE.FL). */
  readonly gate: number;
  /** The cuts: FRAC weights and the walls' face cache (pmgF FC). */
  readonly cuts: boolean;
  readonly fc?: number;
  /** DEEP16 rows on the C pages (pressure-deep16.wgsl.ts). */
  readonly deep16: boolean;
  /** The implicit rigid bodies' rows (MGPCGOptions.bodies): a component whose rows' J^T 1 is nonzero for a dynamic body
   * is anchored by it (A' 1 = A 1 + (1/h) J M~ J^T 1, 1^T A' 1 = (1/h) |J^T 1|^2_M~ > 0). */
  readonly bodies?: FloatingCompositeBodies;
}

const presA: BrickBinding = { name: "pres", kind: "rw", type: "array<atomic<u32>>" };
const presP: BrickBinding = { name: "pres", kind: "rw", type: "array<u32>" };
const setRW: BrickBinding = { name: "set", kind: "rw", type: "array<atomic<u32>>" };
const dirRO: BrickBinding = { name: "dir", kind: "ro", type: "array<u32>" };
const fRO: BrickBinding = { name: "pmgF", kind: "ro", type: "array<f32>" };
const topRW: BrickBinding = { name: "pmgTop", kind: "rw", type: "array<atomic<u32>>" };
const phiRO: BrickBinding = { name: "phi", kind: "ro", type: "array<u32>" };
const phiRW: BrickBinding = { name: "phi", kind: "rw", type: "array<u32>" };
const cutRO: BrickBinding = { name: "cut", kind: "ro", type: "array<f32>" };

/** The brick engine's floating-component placements (pmgFloatCLocal, Hook, Sum, Fix), or none on a detail layout. */
export function pressureFloatingCompositePlacements(L: BrickLayout, o: FloatingCompositeOptions): BrickPlacement[] {
  if (L.detail) return [];
  if (512 * (L.cap.f + L.cap.c) >= 2 ** FL_ID_BITS - 1) throw new Error(`Floating components: ${L.cap.f} + ${L.cap.c} slots overflow the labels' ${FL_ID_BITS} bits`);
  if (o.cuts && o.fc === undefined) throw new Error("Floating components: the cuts need the face cache's offset");
  if (o.bodies && !o.cuts) throw new Error("Floating components: the bodies' rows need the cuts");
  if (o.bodies && o.bodies.capacity >= 31) throw new Error(`Floating components: ${o.bodies.capacity} bodies overflow the body table's keys`);
  const u = (n: number) => `${n >>> 0}u`;
  // atomic: pres bound as atomic words (the hooks and the sums), else plain (a launch whose only writes are its own rows').
  const COMMON = (atomic: boolean) => /* wgsl */`
const FL_EXCESS:f32=${FLOAT_EXCESS};const FL_C0:u32=512u*NB_FCAP;const FL_IDM:u32=${u(2 ** FL_ID_BITS - 1)};const FL_GROUND:u32=0xfffffffeu;
const FL_HARD:u32=0x80000000u;const FL_SOFT:u32=0x40000000u;const FL_ANC:u32=0xc0000000u;const FL_LOCAL:u32=0x20000000u;
const FL_FROZEN:u32=${u(P_FLAG.FROZEN)};const FL_WALL0:u32=${u(P_FLAG.WALL0)};
const FL_T:u32=${u(o.fl)};const FL_HBL:u32=${u(o.hbl)};${o.cuts ? `const FL_FC:u32=${u(o.fc!)};` : ""}
const FL_GO:u32=${u(FL_GO)};const FL_TAB:u32=${u(o.fl + FL_TABLE)};const FL_TE:u32=${u(FL_BODY_ENTRIES)};const FL_TW:u32=${u(FL_BODY_WORDS)};
const FL_WN:f32=${FL_W_NATIVE.toFixed(1)};const FL_WD:f32=${FL_W_DEEP.toFixed(1)};
const FL_WALL_F:f32=${P_WALL_C.F.toFixed(1)};const FL_WALL_C:f32=${P_WALL_C.C.toFixed(1)};const FL_K_WALL:u32=${u(NP_K.WALL + 1)};
var<workgroup> wNC0:u32;var<workgroup> wNF:u32;var<workgroup> wGo:u32;
// The F part's 27 neighbour bricks (F slots), their pages' C slots, the 8-bit masks of their tiles that are not h-owned
// (flI4 order) and their pages' DEEP16 bit; the C part's 27 neighbour pages (wNC) and DEEP16 bits (wND).
var<workgroup> wN:array<u32,27>;var<workgroup> wNC:array<u32,27>;var<workgroup> wNM:array<u32,27>;var<workgroup> wND:array<u32,27>;
fn flUnit(a:u32)->vec3i{var e=vec3i(0);e[a]=1;return e;}
fn flC4(i:u32)->vec3i{return vec3i(i32(i&1u),i32((i>>1u)&1u),i32(i>>2u));}
fn flI4(c:vec3i)->u32{return u32((c.x&1)|((c.y&1)<<1u)|((c.z&1)<<2u));}
fn flTileIn(t:vec3i)->bool{return all(t>=vec3i(0))&&all(4*t<NB_WALL_BOX);}
fn flPageSlot(p:vec3i)->u32{
  if(any(p<vec3i(0))||any(4*p>=NB_BRICKS)){return NB_NONE;}
  let cs=nbCSlotOfPage(p);if(cs==NB_NONE){return NB_NONE;}
  return select(NB_NONE,cs,nbCRec(cs,NB_REC_KEY)==nbKey(p));
}
${atomic ? `fn flW(at:u32)->u32{return atomicLoad(&pres[at]);}
fn flSet(at:u32,v:u32){atomicStore(&pres[at],v);}
fn flAddF(at:u32,v:f32){
  var old=atomicLoad(&pres[at]);
  loop{let r=atomicCompareExchangeWeak(&pres[at],old,bitcast<u32>(bitcast<f32>(old)+v));if(r.exchanged){return;}old=r.old_value;}
}` : `fn flW(at:u32)->u32{return pres[at];}
fn flSet(at:u32,v:u32){pres[at]=v;}`}
fn flF(at:u32)->f32{return bitcast<f32>(flW(at));}
fn flPut(at:u32,v:f32){flSet(at,bitcast<u32>(v));}
// A row's word of a channel (its F plane for an h row, its C plane for a C row).
fn flAt(chF:u32,chC:u32,id:u32)->u32{
  if(id<FL_C0){return chF+NB_STRIDE*(id>>9u)+(id&511u);}
  let r=id-FL_C0;return chC+NB_STRIDE*(r>>9u)+(r&511u);
}
fn flLbl(id:u32)->u32{return flAt(NB_PRES_F_D,NB_PRES_C_D,id);}
fn flAcc(id:u32)->u32{return flAt(NB_PRES_F_Q,NB_PRES_C_Q,id);}
fn flSum(id:u32)->u32{return flAt(NB_PRES_F_R,NB_PRES_C_R,id);}
fn flDiagF(s:u32,l:u32)->f32{return flF(NB_PRES_F_DIAG+NB_STRIDE*s+l);}
fn flDiagC(cs:u32,i:u32)->f32{return flF(NB_PRES_C_DIAG+NB_STRIDE*cs+i);}
fn flKF(a:u32,s:u32,l:u32)->f32{return flF(NB_PRES_F_K0+NB_STRIDE*(s+a*NB_FCAP)+l);}
fn flKUF(a:u32,s:u32,l:u32)->f32{return flF(NB_PRES_F_KU0+NB_STRIDE*(s+a*NB_FCAP)+l);}
fn flKC(a:u32,cs:u32,i:u32)->f32{return flF(NB_PRES_C_K0+NB_STRIDE*(cs+a*NB_CCAP)+i);}
// The global union-find. A label: bits 0..26 the parent's id + 1 (0 a root; all ones the ground, the one node every
// hard-anchored component joins), bits 27, 28 a C row's separated walls, bit 29 LOCAL (a workgroup's local root,
// pmgFloatCLocal), bits 30, 31 the anchors (SOFT, HARD) of the rows it gathered. Flags are kept through every link and
// halving. A find returns a root's id or FL_GROUND.
fn flRoot(x:u32)->u32{var c=x;loop{let p=flW(flLbl(c))&FL_IDM;if(p==0u){return c;}if(p==FL_IDM){return FL_GROUND;}c=p-1u;}}
// The local root of row x (its label names it until the local root hooks). Every find starts at one, so no row but a
// local root is ever re-parented (pmgFloatCFix reads a row's local root from its label).
fn flLocalRoot(x:u32)->u32{let w=flW(flLbl(x));return select((w&FL_IDM)-1u,x,(w&FL_LOCAL)!=0u);}
${atomic ? `fn flFind(x:u32)->u32{
  var c=x;
  loop{
    let wc=flW(flLbl(c));let p=wc&FL_IDM;if(p==0u){return c;}if(p==FL_IDM){return FL_GROUND;}
    let q=flW(flLbl(p-1u))&FL_IDM;if(q==0u){return p-1u;}
    flSet(flLbl(c),(wc&~FL_IDM)|q);if(q==FL_IDM){return FL_GROUND;}c=q-1u;
  }
}
// Unite a's and b's components: the larger root hooks to the smaller, a root to the ground (CAS on the root's word,
// which only its own hook changes).
fn flUnion(a:u32,b:u32){
  loop{
    let ra=flFind(a);let rb=flFind(b);if(ra==rb){return;}
    var hi=max(ra,rb);var to=min(ra,rb)+1u;if(ra==FL_GROUND||rb==FL_GROUND){hi=min(ra,rb);to=FL_IDM;}
    let w=flW(flLbl(hi));if((w&FL_IDM)!=0u){continue;}
    if(atomicCompareExchangeWeak(&pres[flLbl(hi)],w,w|to).exchanged){return;}
  }
}` : ""}
// The F part's stage (lanes 0..26).
fn flStageF(slot:u32,lid:u32){
  if(lid<27u){
    let n=nbFRec(slot,lid);wN[lid]=select(NB_NONE,n,n<NB_SEAM);
    let bn=nbKeyCoord(nbFRec(slot,NB_REC_KEY))+nbNeighbourOffset(lid);
    var cs=NB_NONE;var m=0u;
    if(all(bn>=vec3i(0))){cs=flPageSlot(bn>>vec3u(2u));}
    if(cs!=NB_NONE){for(var j=0u;j<8u;j++){let t=2*bn+flC4(j);if(flTileIn(t)&&!nbTileH(cs,nbLocal(t))){m|=1u<<j;}}}
    wNC[lid]=cs;wNM[lid]=m;wND[lid]=select(0u,1u,cs!=NB_NONE&&pdDeep16(cs));
  }
}
fn flSlotAt(b:vec3i,c:vec3i)->u32{let d=(c>>vec3u(3u))-b;if(any(d<vec3i(-1))||any(d>vec3i(1))){return NB_NONE;}return wN[nbNeighbourIndex(d)];}
// Whether h cell c lies in a tile that is not h-owned (a native or DEEP16 page's tile).
fn flNatCell(b:vec3i,c:vec3i)->bool{
  let d=(c>>vec3u(3u))-b;if(any(d<vec3i(-1))||any(d>vec3i(1))){return false;}
  return ((wNM[nbNeighbourIndex(d)]>>flI4(c>>vec3u(2u)))&1u)!=0u;
}
// The C row holding cell c's tile (flNatCell), or NONE: a DEEP16 page's 16h cell row at its origin tile.
fn flCRowOfCell(b:vec3i,c:vec3i)->u32{
  let k=nbNeighbourIndex((c>>vec3u(3u))-b);let cs=wNC[k];
  var i=nbLocal(c>>vec3u(2u));if(wND[k]!=0u){i=pdOrigin(i);}
  return select(NB_NONE,FL_C0+512u*cs+i,flDiagC(cs,i)>0.0);
}
// The h row at cell c, or NONE.
fn flHRow(b:vec3i,c:vec3i)->u32{
  let s=flSlotAt(b,c);if(s==NB_NONE){return NB_NONE;}
  let l=nbLocal(c);return select(NB_NONE,512u*s+l,flDiagF(s,l)>0.0);
}
// The row across h row c's lower face a (its K couples to it), or NONE (a coupling to no row: a ghost at 0, an anchor).
fn flLower(b:vec3i,c:vec3i,a:u32)->u32{
  let n=c-flUnit(a);
  if(flNatCell(b,n)){return flCRowOfCell(b,n);}
  return flHRow(b,n);
}
// The C part's stage: the page's 27 neighbour pages (self at 13) and their DEEP16 bits.
fn flStageC(cs:u32,lid:u32){
  if(lid<27u){
    let q=select(flPageSlot(nbKeyCoord(nbCRec(cs,NB_REC_KEY))+nbNeighbourOffset(lid)),cs,lid==13u);
    wNC[lid]=q;wND[lid]=select(0u,1u,q!=NB_NONE&&pdDeep16(q));
  }
}
// The C row holding tile T (seen from page p), or NONE: an h tile, no page, no row.
fn flCRowOfTile(p:vec3i,T:vec3i)->u32{
  if(!flTileIn(T)){return NB_NONE;}
  let d=(T>>vec3u(3u))-p;if(any(d<vec3i(-1))||any(d>vec3i(1))){return NB_NONE;}
  let k=nbNeighbourIndex(d);let cs=wNC[k];if(cs==NB_NONE){return NB_NONE;}
  var i=nbLocal(T);if(nbTileH(cs,i)){return NB_NONE;}
  if(wND[k]!=0u){i=pdOrigin(i);}
  return select(NB_NONE,FL_C0+512u*cs+i,flDiagC(cs,i)>0.0);
}
fn flWallFace(c:vec3i,a:u32,n:i32)->i32{if(c[a]==0){return -1;}if(c[a]==n-1){return 1;}return 0;}
`;
  const head = (cBody: string, fBody: string, pre = "") => /* wgsl */`
  if(lid==0u){wNC0=nbListCount(NB_LIST_C_ALL);wNF=atomicLoad(&pmgTop[FL_T]);}${pre}
  let g=nbGroup(wid);let nC=workgroupUniformLoad(&wNC0);let nF=workgroupUniformLoad(&wNF);
  if(g<nC){
    let cs=nbListSlot(NB_LIST_C_ALL,g);let i=lid;
    let p=nbKeyCoord(nbCRec(cs,NB_REC_KEY));let T=8*p+nbLocalCoord(i);
${cBody}
  }else{
    let j=g-nC;if(j>=nF){return;}
    let slot=${o.live ? "u32(pmgF[FL_HBL+j])" : "nbListSlot(NB_LIST_F_ALL,j)"};let l=lid;
    let o=nbFOrigin(slot);let b=o>>vec3u(3u);let c=o+nbLocalCoord(l);
${fBody}
  }`;
  const deep = deep16CoreWGSL(o.deep16);
  const kernel = (name: string, atomic: boolean, bindings: readonly BrickBinding[], body: string, extra = ""): BrickKernel => ({
    label: name, entry: name, bindings,
    code: pressureResolveBox(L, [brickAbiWGSL(L, { set: { name: "nbSet", atomic: true }, dir: { name: "dir", atomic: false } }), declareBindings(bindings), deep, COMMON(atomic), extra, /* wgsl */`
@compute @workgroup_size(512) fn ${name}(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
${body}
}`].join("\n")),
  });
  const cutB = o.cuts ? [cutRO] : [];
  // An h row's weight: its open fraction (rowsF's capacity), 1 off the cut bricks.
  const weightF = `fn flWeightF(slot:u32,l:u32)->f32{${o.cuts ? "let k=nbFRec(slot,NB_REC_CUT);if(k==NB_NONE){return 1.0;}return cut[NB_CUT_FRAC+NB_STRIDE*k+l];" : "return 1.0;"}}`;

  // The separated walls' couplings of an h row and of a native row, as pmgWallsF / pmgWallsC hold them (the guess's
  // decision: pmgWallsG decided the h walls, the build the native walls).
  const sepF = /* wgsl */`
fn flSepF(slot:u32,l:u32,c:vec3i)->f32{
  var sw=0.0;
  ${o.cuts ? `for(var fk=0u;fk<6u;fk++){
    let a=fk/2u;let side=select(-1,1,(fk&1u)==1u);
    if(((u32(pmgF[FL_FC+NB_STRIDE*(7u*slot+6u)+l])>>(4u*fk))&15u)!=FL_K_WALL){continue;}
    let wc=pmgF[FL_FC+NB_STRIDE*(7u*slot+fk)+l];` : `for(var a=0u;a<3u;a++){
    let side=flWallFace(c,a,NB_WALL_BOX[a]);if(side==0){continue;}
    let wc=FL_WALL_F;`}
    var sc=c;if(side>0){sc[a]+=1;}
    let s=nbFSlotOfCell(sc);if(s>=NB_SEAM){continue;}
    if((phi[NB_PHI_F_FLAGS+NB_STRIDE*s+nbLocal(sc)]&(FL_WALL0<<a))!=0u){sw+=wc;}
  }
  return sw;
}`;
  // A native row's separated walls (each FL_WALL_C), counted.
  const sepC = /* wgsl */`
fn flSepC(cs:u32,i:u32,T:vec3i)->u32{
  if(flF(NB_PRES_C_PPHI+NB_STRIDE*cs+i)< -4.0){return 0u;}
  var n=0u;
  for(var a=0u;a<3u;a++){
    let side=flWallFace(T,a,(NB_WALL_BOX[a]+3)/4);if(side==0){continue;}
    var Ts=T;if(side>0){Ts[a]+=1;}
    let ws=nbCSlotOfPage(Ts>>vec3u(3u));if(ws==NB_NONE){continue;}
    if((phi[NB_PHI_C_FLAGS+NB_STRIDE*ws+nbLocal(Ts)]&(FL_WALL0<<a))!=0u){n+=1u;}
  }
  return n;
}`;
  const anchorBits = "select(select(0u,FL_SOFT,e>FL_EXCESS*d),FL_HARD,e-sw>FL_EXCESS*d)";

  // The local phase's shared pieces: a union-find over the workgroup's 512 lanes, the anchors and the sums of each
  // local root, and the lead (least) local root's sums by the tree.
  const localShared = /* wgsl */`
var<workgroup> wP:array<atomic<u32>,512>;var<workgroup> wA:array<atomic<u32>,512>;var<workgroup> wE:array<atomic<u32>,512>;
var<workgroup> wQ:array<atomic<u32>,512>;var<workgroup> wR:array<atomic<u32>,512>;
var<workgroup> wS:array<vec2f,512>;var<workgroup> wLead:atomic<u32>;var<workgroup> wLeadU:u32;var<workgroup> wLeadH:u32;
fn wFind(x:u32)->u32{var c=x;loop{let p=atomicLoad(&wP[c]);if(p==c){return c;}let q=atomicLoad(&wP[p]);if(q==p){return p;}atomicStore(&wP[c],q);c=q;}}
fn wUnion(a:u32,b:u32){loop{let ra=wFind(a);let rb=wFind(b);if(ra==rb){return;}let hi=max(ra,rb);let lo=min(ra,rb);if(atomicCompareExchangeWeak(&wP[hi],hi,lo).exchanged){return;}}}
fn wAddF(p:ptr<workgroup,array<atomic<u32>,512>>,i:u32,v:f32){var old=atomicLoad(&(*p)[i]);loop{let r=atomicCompareExchangeWeak(&(*p)[i],old,bitcast<u32>(bitcast<f32>(old)+v));if(r.exchanged){return;}old=r.old_value;}}
fn wClear(l:u32){atomicStore(&wP[l],NB_NONE);atomicStore(&wA[l],0u);atomicStore(&wE[l],0u);atomicStore(&wQ[l],0u);atomicStore(&wR[l],0u);}
// A tile's page (within the stage) and whether h cells may hold it: (C slot, local index, 1 if h-owned or on no page:
// the h side's flNatCell sees a C tile only on a page), or (NONE, 0, 0) outside the box.
fn flTilePage(p:vec3i,T:vec3i)->vec3u{
  if(!flTileIn(T)){return vec3u(NB_NONE,0u,0u);}
  let d=(T>>vec3u(3u))-p;let k=nbNeighbourIndex(d);let cs=wNC[k];if(cs==NB_NONE){return vec3u(NB_NONE,0u,1u);}
  let i=nbLocal(T);return vec3u(cs,i,select(0u,1u,nbTileH(cs,i)));
}`;
  // The local tail: each row lane (isRow, local index me, global id base + me, label bits xb) with its anchors (anc),
  // weight and RHS (acc) at its local root; a hard local root joins the ground (its sums are never read), the lead's
  // sums by the tree, any other's by CAS adds; labels written (a local root's LOCAL | its anchors, any other row's its
  // local root + 1, a lane without a row 0).
  const localTail = /* wgsl */`
    var lr=NB_NONE;
    if(isRow){lr=wFind(me);if(anc!=0u){atomicOr(&wA[lr],anc);}atomicMin(&wLead,lr);}
    workgroupBarrier();
    if(lid==0u){let ld=atomicLoad(&wLead);wLeadU=ld;wLeadH=select(1u,atomicLoad(&wA[ld])&FL_HARD,ld!=NB_NONE);}
    let lead=workgroupUniformLoad(&wLeadU);
    var lw=0u;if(isRow){lw=atomicLoad(&wA[lr]);}
    if(workgroupUniformLoad(&wLeadH)==0u){
      var mine=vec2f(0.0);
      if(isRow&&lr==lead){mine=acc;}
      wS[lid]=mine;workgroupBarrier();
      for(var s=256u;s>0u;s>>=1u){if(lid<s){wS[lid]+=wS[lid+s];}workgroupBarrier();}
    }
    if(isRow&&lr!=lead&&(lw&FL_HARD)==0u){wAddF(&wQ,lr,acc.x);wAddF(&wR,lr,acc.y);}
    workgroupBarrier();
    var lbl=0u;
    if(isRow){
      if(lr==me){
        lbl=FL_LOCAL|lw|xb;
        if((lw&FL_HARD)!=0u){lbl|=FL_IDM;}
        else{
          var q=vec2f(bitcast<f32>(atomicLoad(&wQ[me])),bitcast<f32>(atomicLoad(&wR[me])));if(me==lead){q=wS[0];}
          pres[accAt]=bitcast<u32>(q.x);pres[sumAt]=bitcast<u32>(q.y);
        }
      }else{lbl=base+lr+1u+xb;}
    }
    pres[lblAt]=lbl;`;

  // Local (pres plain): a workgroup's rows united within it (a brick's h rows by their lower K, a page's C rows by their
  // tiles' K), each row's anchors, and at each local root its rows' anchors, weight and RHS. An h row's A 1 is from its
  // own and its upper neighbours' couplings (final). A C row's is from its tiles' K and the K of the C tiles above them:
  // final when no tile beside it may hold h cells (pres C Z -1), else the h rows' seam couplings are still to come
  // (pmgFloatCHook adds them to Z) and its anchors are pmgFloatCSum's; its separated walls ride in its label (bits 27, 28).
  const local = kernel("pmgFloatCLocal", false, [CFG, setRW, dirRO, presP, fRO, topRW, phiRO, ...cutB], head(/* wgsl */`
    flStageC(cs,lid);wClear(i);
    if(lid==0u){atomicStore(&wLead,NB_NONE);wGo=select(0u,1u,(any(p==vec3i(0))||any(32*(p+vec3i(1))>=NB_WALL_BOX))&&!pdDeep16(cs));}
    workgroupBarrier();
    let dp=wND[13]!=0u;let own=select(i,pdOrigin(i),dp);let li=T&vec3i(7);
    let row=flTileIn(T)&&!nbTileH(cs,i)&&flDiagC(cs,own)>0.0;let isRow=row&&own==i;let me=i;
    if(isRow){atomicStore(&wP[i],i);}
    workgroupBarrier();
    if(row){
      var sub=0.0;var seamy=0u;
      for(var a=0u;a<3u;a++){
        let k=flKC(a,cs,i);
        if(k!=0.0){let n=flCRowOfTile(p,T-flUnit(a));if(n!=NB_NONE){sub+=k;if(li[a]>0){wUnion(own,(n-FL_C0)&511u);}}}
        let tu=flTilePage(p,T+flUnit(a));
        if(tu.z!=0u){seamy=1u;}
        else if(tu.x!=NB_NONE){let ku=flKC(a,tu.x,tu.y);if(ku!=0.0){var ou=tu.y;if(pdDeep16(tu.x)){ou=pdOrigin(ou);}if(flDiagC(tu.x,ou)>0.0){sub+=ku;}}}
        if(flTilePage(p,T-flUnit(a)).z!=0u){seamy=1u;}
      }
      wAddF(&wE,own,sub);if(seamy!=0u){atomicOr(&wQ[own],1u);}
    }
    workgroupBarrier();
    let go=workgroupUniformLoad(&wGo)!=0u;
    var anc=0u;var acc=vec2f(0.0);var xb=0u;let at=NB_STRIDE*cs+i;
    if(isRow){
      let d=flDiagC(cs,i);let sub=bitcast<f32>(atomicLoad(&wE[i]));
      var nw=0u;if(go){nw=flSepC(cs,i,T);}
      xb=nw<<27u;
      if(atomicLoad(&wQ[i])!=0u){pres[NB_PRES_C_Z+at]=bitcast<u32>(sub);}
      else{let e=d-sub;let sw=FL_WALL_C*f32(nw);anc=${anchorBits};pres[NB_PRES_C_Z+at]=bitcast<u32>(-1.0);}
      acc=vec2f(select(FL_WN,FL_WD,dp),flF(NB_PRES_C_RHS+at));
    }
    workgroupBarrier();
    if(isRow){atomicStore(&wQ[i],0u);}
    let base=FL_C0+512u*cs;let lblAt=NB_PRES_C_D+at;let accAt=NB_PRES_C_Q+at;let sumAt=NB_PRES_C_R+at;
${localTail}`, /* wgsl */`
    flStageF(slot,lid);wClear(l);
    let d=flDiagF(slot,l);let row=d>0.0;let isRow=row;let me=l;let at=NB_STRIDE*slot+l;let lc=nbLocalCoord(l);let xb=0u;
    if(row){atomicStore(&wP[l],l);}
    if(lid==0u){atomicStore(&wLead,NB_NONE);wGo=select(0u,1u,${o.cuts ? "any(o==vec3i(0))||any(o+vec3i(8)>=NB_WALL_BOX)||(nbFRec(slot,NB_REC_CLASS)&NB_CLASS_CUT_STATIC)!=0u" : "any(o==vec3i(0))||any(o+vec3i(8)>=NB_WALL_BOX)"});}
    workgroupBarrier();
    if(row){for(var a=0u;a<3u;a++){
      if(lc[a]>0&&flKF(a,slot,l)!=0.0&&!flNatCell(b,c-flUnit(a))){let ln=l-(1u<<(3u*a));if(flDiagF(slot,ln)>0.0){wUnion(l,ln);}}
    }}
    workgroupBarrier();
    let go=workgroupUniformLoad(&wGo)!=0u;
    var anc=0u;var acc=vec2f(0.0);
    if(row){
      // A 1: the diagonal less the couplings to rows (pApply's terms with x = 1 on the rows), and the separated walls'.
      var e=d;
      for(var a=0u;a<3u;a++){
        let k=flKF(a,slot,l);if(k!=0.0&&flLower(b,c,a)!=NB_NONE){e-=k;}
        let cu=c+flUnit(a);
        if(flNatCell(b,cu)){let ku=flKUF(a,slot,l);if(ku!=0.0&&flCRowOfCell(b,cu)!=NB_NONE){e-=ku;}}
        else{let n=flHRow(b,cu);if(n!=NB_NONE){e-=flKF(a,n>>9u,n&511u);}}
      }
      var sw=0.0;if(go){sw=flSepF(slot,l,c);}
      anc=${anchorBits};
      acc=vec2f(flWeightF(slot,l),flF(NB_PRES_F_RHS+at));
    }
    let base=512u*slot;let lblAt=NB_PRES_F_D+at;let accAt=NB_PRES_F_Q+at;let sumAt=NB_PRES_F_R+at;
${localTail}`), localShared + "\n" + weightF + "\n" + sepF + "\n" + sepC);

  // Hook: the couplings that leave a workgroup unite their local roots in the global union-find (the larger root hooks
  // to the smaller, any to the ground, by CAS; finds halve their paths; Jaiganesh & Burtscher 2018, ECL-CC; every find
  // starts at a local root): an h row's lower K across its brick's low faces and its K and KU into C rows (each also
  // added to the C row's Z: its seam couplings), a C tile's K across its page's low faces. A lane leaves a (local root,
  // local root) link its predecessor along the face already takes. Workgroup 0 clears the body table.
  const dedupe = (pre = "", post = "") => /* wgsl */`
    wX[lid]=n;${pre}workgroupBarrier();${post}
    if(n!=NB_NONE){
      let u=(a+1u)%3u;let v=(a+2u)%3u;var dup=false;
      if(lq[u]>0){let q=lid-(1u<<(3u*u));dup=wX[q]==n&&wL[q]==lr;}
      if(!dup&&lq[v]>0){let q=lid-(1u<<(3u*v));dup=wX[q]==n&&wL[q]==lr;}
      if(!dup){flUnion(lr,n);}
    }
    workgroupBarrier();`;
  const hook = kernel("pmgFloatCHook", true, [CFG, setRW, dirRO, presA, fRO, topRW], head(/* wgsl */`
    flStageC(cs,lid);workgroupBarrier();
    let dp=wND[13]!=0u;let own=select(i,pdOrigin(i),dp);let lq=T&vec3i(7);
    let row=flTileIn(T)&&!nbTileH(cs,i)&&flDiagC(cs,own)>0.0;
    var lr=NB_NONE;if(row){lr=flLocalRoot(FL_C0+512u*cs+own);}
    wL[lid]=lr;
    for(var a=0u;a<3u;a++){
      var n=NB_NONE;
      if(row&&lq[a]==0){let k=flKC(a,cs,i);if(k!=0.0){let m=flCRowOfTile(p,T-flUnit(a));if(m!=NB_NONE){n=flLocalRoot(m);}}}
${dedupe()}
    }`, /* wgsl */`
    flStageF(slot,lid);
    let row=flDiagF(slot,l)>0.0;let lq=nbLocalCoord(l);
    var lr=NB_NONE;if(row){lr=flLocalRoot(512u*slot+l);}
    wL[lid]=lr;workgroupBarrier();
    for(var kind=0u;kind<6u;kind++){
      let a=kind%3u;var n=NB_NONE;var seam=0.0;
      let ca=select(c+flUnit(a),c-flUnit(a),kind<3u);let nat=flNatCell(b,ca);
      if(row){
        if(kind<3u){
          if(lq[a]==0||nat){let k=flKF(a,slot,l);if(k!=0.0){let m=flLower(b,c,a);if(m!=NB_NONE){n=flLocalRoot(m);if(nat){seam=k;}}}}
        }else if(nat){let ku=flKUF(a,slot,l);if(ku!=0.0){let m=flCRowOfCell(b,ca);if(m!=NB_NONE){n=flLocalRoot(m);seam=ku;}}}
      }
      // The seam couplings into a native tile's row: a 4 x 4 patch of h cells shares it, so its corner lane adds the
      // patch's sum (one atomic add a patch, not sixteen on one word).
${dedupe("wK[lid]=seam;", `
      let su=(a+1u)%3u;let sv=(a+2u)%3u;
      if(nat&&(lq[su]&3)==0&&(lq[sv]&3)==0){
        var sum=0.0;for(var q=0u;q<16u;q++){sum+=wK[lid+((q&3u)<<(3u*su))+((q>>2u)<<(3u*sv))];}
        if(sum!=0.0){let m=flCRowOfCell(b,ca);if(m!=NB_NONE){flAddF(flAt(0u,NB_PRES_C_Z,m),sum);}}
      }`)}
    }`, o.bodies ? `\n  if(nbGroup(wid)==0u){for(var t=lid;t<FL_TE*FL_TW;t+=512u){atomicStore(&pmgTop[FL_TAB+t],0u);}}` : ""), "var<workgroup> wX:array<u32,512>;var<workgroup> wL:array<u32,512>;var<workgroup> wK:array<f32,512>;");

  // Sum: each local root not joined to the ground adds its weight, RHS and anchors into its global root (the global
  // root's own are in place) and sets GO; a C row whose anchors waited on its seams takes them (A 1 = DIAG - Z) into its
  // root; with bodies, each row of a body brick in a component not joined to the ground adds its J^T 1 for each of its
  // dynamic bodies into the body table under (body, root): the face areas' integer quarters q summed (L) with their
  // moments about the body's own cell (T = sum (c - c0) x q, exact: J^T 1 = 0 exactly when L = T = 0), and a bearing's
  // V = sum inv s.j_c with its scale S = sum |inv s.j_c| (M~ = inv s s^T: 1^T B 1 = 0 exactly when s.J^T 1 = 0).
  const sumBodies = o.bodies ? /* wgsl */`
fn flIx(c:vec3i,q:vec3i)->vec3i{return vec3i(c.y*q.z-c.z*q.y,c.z*q.x-c.x*q.z,c.x*q.y-c.y*q.x);}
fn flTopAddF(at:u32,v:f32){var old=atomicLoad(&pmgTop[at]);loop{let r=atomicCompareExchangeWeak(&pmgTop[at],old,bitcast<u32>(bitcast<f32>(old)+v));if(r.exchanged){return;}old=r.old_value;}}
// The body table's entry for key (body + 1) << 27 | root, claimed by CAS (linear probing), or NONE (latched: the table
// holds FL_TE (body, component) pairs of the components not joined to the ground).
fn flEntry(key:u32)->u32{
  var e=(key*2654435761u)>>${32 - Math.log2(FL_BODY_ENTRIES)}u;
  for(var t=0u;t<FL_TE;t++){
    let at=FL_TAB+FL_TW*e;
    loop{let r=atomicCompareExchangeWeak(&pmgTop[at],0u,key);if(r.exchanged||r.old_value==key){return at;}if(r.old_value!=0u){break;}}
    e=(e+1u)%FL_TE;
  }
  nbFail(NB_FAIL_UNSUPPORTED,${u(FLOAT_FAIL_BODIES)});return NB_NONE;
}
fn flBodyRow(kb:u32,l:u32,c:vec3i,id:u32){
  var r=NB_NONE;let h=nbRingF(cfg.x,NB_RING_H);
  for(var t=0u;t<MB_JW;t++){
    let w=mbWord(kb,l,t);let ib=(w>>12u)&31u;if(ib==0u){continue;}
    if(r==NB_NONE){r=flFind(flLocalRoot(id));}
    if(r==FL_GROUND){return;}
    let at=flEntry((ib<<27u)|r);if(at==NB_NONE){return;}
    let i=ib-1u;let q=vec3i(i32(w&15u),i32((w>>4u)&15u),i32((w>>8u)&15u))-4;let Q=mbV(MB_Q+4u*i);
    let tq=flIx(c-vec3i(round(-Q/h)),q);
    for(var k=0u;k<3u;k++){atomicAdd(&pmgTop[at+1u+k],bitcast<u32>(q[k]));atomicAdd(&pmgTop[at+4u+k],bitcast<u32>(tq[k]));}
    let hg=mbHinge(i);
    if(hg.on){
      atomicOr(&pmgTop[at+9u],1u);
      let a=0.25*vec3f(q)*(h*h);let v=hg.inv*(dot(a,cross(vec3f(0.0,0.0,1.0),hg.arm))+cross(h*vec3f(c)+Q,a).z);
      if(v!=0.0){flTopAddF(at+7u,v);flTopAddF(at+8u,abs(v));}
    }
  }
}` : "";
  const sumLocal = /* wgsl */`
    var r=NB_NONE;
    if((w&FL_LOCAL)!=0u){
      r=flFind(id);
      if(r!=FL_GROUND){
        atomicStore(&pmgTop[FL_T+FL_GO],1u);
        if(r!=id){flAddF(flAcc(r),flF(flAcc(id)));flAddF(flSum(r),flF(flSum(id)));if((w&FL_ANC)!=0u){atomicOr(&pres[flLbl(r)],w&FL_ANC);}}
      }
    }`;
  const sum = kernel("pmgFloatCSum", true, [CFG, setRW, dirRO, presA, fRO, topRW, ...(o.bodies?.bindings ?? [])], head(/* wgsl */`
    let id=FL_C0+512u*cs+i;let at=NB_STRIDE*cs+i;let w=flW(flLbl(id));
${sumLocal}
    let dp=pdDeep16(cs);
    if(flTileIn(T)&&!nbTileH(cs,i)&&(!dp||pdOrigin(i)==i)&&flDiagC(cs,i)>0.0){
      let z=flF(NB_PRES_C_Z+at);
      if(z>=0.0){
        let d=flDiagC(cs,i);let e=d-z;let sw=FL_WALL_C*f32((w>>27u)&3u);let anc=${anchorBits};
        if(anc!=0u){if(r==NB_NONE){r=flFind(flLocalRoot(id));}if(r!=FL_GROUND){atomicOr(&pres[flLbl(r)],anc);}}
      }
    }`, /* wgsl */`
    let id=512u*slot+l;let w=flW(flLbl(id));
${sumLocal}${o.bodies ? `
    if(lid==0u){wGo=mbBrick(slot);}
    let kb=workgroupUniformLoad(&wGo);
    if(kb!=NB_NONE&&flDiagF(slot,l)>0.0){flBodyRow(kb,l,c,id);}` : ""}`), (o.bodies ? o.bodies.wgsl : "") + sumBodies);

  // Fix (pres plain, when GO): FROZEN set or cleared on every row (the walls' slot re-decision skips a FROZEN row while
  // GO holds), and on a floating component's rows the compatible data and the root's pin to its own start X. A
  // component joined to the ground, or holding an anchor, or whose rows' J^T 1 is nonzero for a dynamic body (the body
  // table's entry: a free body's L or T nonzero, a bearing's |V| above FL_EXCESS of its S), is hard. A workgroup's
  // local roots walk to their global roots once for its rows. pmgTop FL + 1..3 count the floating components, their
  // rows and the components held by separated walls alone.
  const fixRow = /* wgsl */`
    workgroupBarrier();
    if(isRow){
      let lr=select(((lbl&FL_IDM)-1u)&511u,me,(lbl&FL_LOCAL)!=0u);
      let r=wRR[lr];let lw=wRF[lr];let m=wRM[lr];
      let hard=(lw&FL_HARD)!=0u;let floating=(lw&FL_ANC)==0u;
      let fl=(phi[fw]&~FL_FROZEN)|select(FL_FROZEN,0u,hard);if(fl!=phi[fw]){phi[fw]=fl;}
      if(floating){
        var rhs=flF(at+rhsCh)-m*w;
        if(id==r){rhs+=d*flF(at+xCh);flPut(at+diagCh,2.0*d);atomicAdd(&pmgTop[FL_T+1u],1u);}
        flPut(at+rhsCh,rhs);atomicAdd(&pmgTop[FL_T+2u],1u);
      }else if(!hard&&id==r){atomicAdd(&pmgTop[FL_T+3u],1u);}
    }`;
  const fixRoot = /* wgsl */`if(isRow&&(lbl&FL_LOCAL)!=0u){
      let r=flRoot(id);var lw=FL_HARD;var m=0.0;
      if(r!=FL_GROUND){lw=pres[flLbl(r)];${o.bodies ? "for(var k=0u;k<wNB;k++){if(wBR[k]==r){lw|=FL_HARD;}}" : ""}m=flM(r,lw);}
      wRR[me]=r;wRF[me]=lw;wRM[me]=m;
    }`;
  const fixPre = /* wgsl */`
  if(lid==0u){wGo=atomicLoad(&pmgTop[FL_T+FL_GO]);}
  if(workgroupUniformLoad(&wGo)==0u){return;}${o.bodies ? `
  // The body table's components a dynamic body anchors, compacted.
  if(lid==0u){atomicStore(&wNBA,0u);}
  workgroupBarrier();
  if(lid<FL_TE){
    let at=FL_TAB+FL_TW*lid;let key=atomicLoad(&pmgTop[at]);
    if(key!=0u){
      var on=false;
      if((atomicLoad(&pmgTop[at+9u])&1u)!=0u){on=abs(bitcast<f32>(atomicLoad(&pmgTop[at+7u])))>FL_EXCESS*bitcast<f32>(atomicLoad(&pmgTop[at+8u]));}
      else{for(var k=1u;k<7u;k++){if(atomicLoad(&pmgTop[at+k])!=0u){on=true;}}}
      if(on){wBR[atomicAdd(&wNBA,1u)]=key&FL_IDM;}
    }
  }
  workgroupBarrier();
  if(lid==0u){wNB=atomicLoad(&wNBA);}
  workgroupBarrier();` : ""}`;
  const fixM = /* wgsl */`var<workgroup> wRR:array<u32,512>;var<workgroup> wRF:array<u32,512>;var<workgroup> wRM:array<f32,512>;
${o.bodies ? "var<workgroup> wBR:array<u32,64>;var<workgroup> wNBA:atomic<u32>;var<workgroup> wNB:u32;" : ""}
fn flM(r:u32,lw:u32)->f32{
  if((lw&FL_ANC)!=0u){return 0.0;}
  let sw=flF(flAcc(r));if(!(sw>0.0)){nbFail(NB_FAIL_UNSUPPORTED,${u(FLOAT_FAIL_WEIGHT)});return 0.0;}
  return flF(flSum(r))/sw;
}`;
  const fix = kernel("pmgFloatCFix", false, [CFG, setRW, dirRO, presP, fRO, topRW, phiRW, ...cutB], head(/* wgsl */`
    let at=NB_STRIDE*cs+i;let fw=NB_PHI_C_FLAGS+at;let id=FL_C0+512u*cs+i;let me=i;
    let rhsCh=NB_PRES_C_RHS;let xCh=NB_PRES_C_X;let diagCh=NB_PRES_C_DIAG;
    let dp=pdDeep16(cs);let isRow=flTileIn(T)&&!nbTileH(cs,i)&&(!dp||pdOrigin(i)==i)&&flDiagC(cs,i)>0.0;
    let d=flDiagC(cs,i);let w=select(FL_WN,FL_WD,dp);let lbl=pres[NB_PRES_C_D+at];
    ${fixRoot}
${fixRow}`, /* wgsl */`
    let at=NB_STRIDE*slot+l;let fw=NB_PHI_F_FLAGS+at;let id=512u*slot+l;let me=l;
    let rhsCh=NB_PRES_F_RHS;let xCh=NB_PRES_F_X;let diagCh=NB_PRES_F_DIAG;
    let d=flDiagF(slot,l);let isRow=d>0.0;let lbl=pres[NB_PRES_F_D+at];
    ${fixRoot}
    var w=0.0;if(isRow){w=flWeightF(slot,l);}
${fixRow}`, fixPre), weightF + "\n" + fixM);

  const dispatch = { indirect: o.gate };
  return [local, hook, sum, fix].map(kernel => ({ kernel, dispatch }));
}

/** NB_H_FAIL_INFO of a floating component whose rows' weights sum to no volume (a row of liquid with no open
 * fraction; the rows' build latches those first, so this is a defect, never a silent division). */
export const FLOAT_FAIL_WEIGHT = 0x464c5754;
/** NB_H_FAIL_INFO when the body table is full: more than FL_BODY_ENTRIES (dynamic body, component) pairs among the
 * components not joined to the ground in one step. */
export const FLOAT_FAIL_BODIES = 0x464c4244;
