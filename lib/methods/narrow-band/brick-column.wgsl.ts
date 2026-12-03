/**
 * The vertical-Galerkin column (VGC-3; lane C1, column-design.md phase 1): the calm slab's pages carry, per 4h column,
 * phi(y) = psi + sum_m chi_m F_m(y; eta), F_m = cosh(k_m y)/cosh(k_m eta) - 1, and step the discrete Hamiltonian of
 * column-vgc-model.ts (the Float64 oracle these kernels match). State on the slab's base page (BrickLayout COL): the
 * +x and +z face velocities q = dpsi/dx (Q, Q_PREV), the modes chi (CHI, CHI_PREV); eta is the calm record's ETA
 * (tiles above the base page's floor). Units inside: metres, seconds; y from the shapes' anchor.
 *
 * S2 (this slice): the column alone, full depth (the shapes anchored at the box floor, the integrals from it: the
 * slab's base page floor sits 8 P.y tiles above it), every face neighbour inside the box a column base on the same
 * page row (else COL_FAIL.NEIGHBOUR), walls at the box. The coupling to the composite solve (the seam to the 16h
 * cells, the lateral interface to C cells) is S3.
 *
 * A step, a workgroup a C_HF page (an UPPER page exits; any KIND but BASE1, BASE2, UPPER latches COL_FAIL.KIND):
 *   colCoef  per column at eta^n: the owned faces' (+x, +z) integrals in the F basis (h, int F, int FF, F at the
 *            face top) and the vertical Gram V = int F' F'
 *   colPrep  N = (1/a) dK/deta at the extrapolated state (2 z^n - z^{n-1}), and the diagonal block's inverse
 *   colKick  q' = q - dt (g d eta + d N)/dx on the owned faces; Q_PREV, CHI_PREV take q^n, chi^n
 *   colRes0, then iterations of colAp, colUpd, colDir (with colReduce between): block-Jacobi PCG on chi given q'
 *            (warm from chi^n); the multigrid preconditioner replaces block Jacobi later in phase 1
 *   colEta   eta += (dt/a) sum of the faces' fluxes int (phi_d - phi_c) dy (flux form: the volume is exact)
 */
import { BOX_TOKEN, BrickLayout, COL, COL_COEF_WORDS, COL_GLOBAL_WORDS, brickAbiWGSL, resolveBox } from "./brick-abi";
import { CFG, type BrickBinding, type BrickKernel, type BrickPlacement, declareBindings } from "./brick-kernel";
import { CALM, CALM_KIND } from "./brick-calm.wgsl";
import { VGC_KAPPAS } from "./column-vgc-model";
import { colMgEntries, colMgWGSL } from "./pressure-column.wgsl";

/** FAIL_INFO words of the column's UNSUPPORTED latches. */
export const COL_FAIL = {
  /** A C_HF page's calm KIND is none of BASE1, BASE2, UPPER. */ KIND: 0x434f0001,
  /** A column face's neighbour inside the box is not a column base on the same page row (S2: no C neighbour). */ NEIGHBOUR: 0x434f0002,
  /** A step's eta left the slab's span (under half a tile, or within a tile of its top). */ SPAN: 0x434f0003,
  /** Gravity is not along -y. */ GRAVITY: 0x434f0004,
} as const;
/** A column's coefficient words (COL_COEF_WORDS): two owned faces (FACE_WORDS each), V, Dinv, D, N and the PCG's r,
 * p, Ap, the multigrid's z. A face: h, int F_c (3), int F_d (3), int F_c F_c (sym 6), int F_d F_d (sym 6), int F_c F_d (row-major 9),
 * F_c and F_d at the face top (3 + 3). */
export const COLC = { FX: 0, FZ: 34, V: 68, DINV: 74, N: 80, R: 81, P: 84, AP: 87, D: 90, Z: 96 } as const;
export const COL_FACE_WORDS = 34;
/** A column's coefficient word k (COLC) on its base page's record, lane l: word-major (COL.COEF + 64 k + l), so a
 * page's 64 lanes read and write each word contiguously. */
export const colCoefWord = (l: number, k: number) => COL.COEF + 64 * k + l;
/** COL.PAGE words: the page's partials; COLG: the global scalars (r.z by parity at 0 and 1, p.Ap at 2). */
export const COL_PAGE = { RZ: 0, PAP: 1 } as const;
export const COLG = { RZ0: 0, RZ1: 1, PAP: 2 } as const;
if (COLC.Z + 3 > COL_COEF_WORDS) throw new Error("the column coefficients overflow COL_COEF_WORDS");
if (COLG.PAP >= COL_GLOBAL_WORDS) throw new Error("COLG overflows COL_GLOBAL_WORDS");

const setRW: BrickBinding = { name: "set", kind: "rw", type: "array<atomic<u32>>" };
const dirRW: BrickBinding = { name: "dir", kind: "rw", type: "array<atomic<u32>>" };
const setPlain: BrickBinding = { name: "set", kind: "rw", type: "array<u32>" };
/** The column kernels' latch (BrickEngine's colFail buffer, 4 words: FAIL bits, FAIL_INFO): the set is bound plain
 * there, and WebGPU refuses a second, aliasing writable binding of it, so nbFail latches here (first info wins, as
 * the set's) and colFailMerge ORs it into the set's header. */
const colFailRW: BrickBinding = { name: "colFail", kind: "rw", type: "array<atomic<u32>>" };
const COL_FAIL_WGSL = "fn nbFail(bits:u32,info:u32){if((atomicOr(&colFail[0],bits)&bits)!=bits){atomicCompareExchangeWeak(&colFail[1],0u,info);}}";
const u = (n: number) => `${n >>> 0}u`;
/** The column WGSL's set accesses (written for an atomic set, as the composite solve's modules bind it) on the
 * column kernels' plain set: atomicLoad(&nbSet[i]) -> nbSet[i], atomicStore(&nbSet[i],v) -> nbSet[i]=v. */
function plainSet(code: string): string {
  const close = (t: string, i: number) => { let d = 0; for (let j = i; j < t.length; j++) { if (t[j] === "(") d++; else if (t[j] === ")") { if (d === 0) return j; d--; } } throw new Error("plainSet"); };
  let out = "", i = 0;
  for (;;) {
    const a = code.indexOf("atomicLoad(&nbSet[", i), b = code.indexOf("atomicStore(&nbSet[", i);
    const k = a < 0 ? b : b < 0 ? a : Math.min(a, b);
    if (k < 0) return out + code.slice(i);
    const load = k === a, open = k + (load ? 11 : 12), end = close(code, open + 1);
    const inner = code.slice(open + 1, end);
    if (load) out += code.slice(i, k) + inner;
    else { let d = 0, c = -1; for (let j = 0; j < inner.length; j++) { const ch = inner[j]; if (ch === "(" || ch === "[") d++; else if (ch === ")" || ch === "]") d--; else if (ch === "," && d === 0) { c = j; break; } } out += code.slice(i, k) + inner.slice(0, c) + "=" + inner.slice(c + 1); }
    i = end + 1;
  }
}
const f = (x: number) => (Number.isInteger(x) ? `${x}.0` : `${x}`);

const COL_WGSL = /* wgsl */`
const COL_KIND:u32=${u(CALM.KIND)};const COL_ETA:u32=${u(CALM.ETA)};
const COL_BASE1:u32=${u(CALM_KIND.BASE1)};const COL_BASE2:u32=${u(CALM_KIND.BASE2)};const COL_UPPER:u32=${u(CALM_KIND.UPPER)};
const COL_FAIL_KIND:u32=${u(COL_FAIL.KIND)};const COL_FAIL_NEIGHBOUR:u32=${u(COL_FAIL.NEIGHBOUR)};const COL_FAIL_SPAN:u32=${u(COL_FAIL.SPAN)};const COL_FAIL_GRAVITY:u32=${u(COL_FAIL.GRAVITY)};
const CF_FX:u32=${u(COLC.FX)};const CF_FZ:u32=${u(COLC.FZ)};const CF_V:u32=${u(COLC.V)};const CF_DINV:u32=${u(COLC.DINV)};const CF_N:u32=${u(COLC.N)};
const CF_Z:u32=${u(COLC.Z)};const CF_R:u32=${u(COLC.R)};const CF_P:u32=${u(COLC.P)};const CF_AP:u32=${u(COLC.AP)};const CF_D:u32=${u(COLC.D)};
const CP_RZ:u32=${u(COL_PAGE.RZ)};const CP_PAP:u32=${u(COL_PAGE.PAP)};const CG_PAP:u32=${u(COLG.PAP)};
var<private> COLK:array<f32,3>=array<f32,3>(${VGC_KAPPAS.map(f).join(",")});
var<private> COL_S6:array<u32,9>=array<u32,9>(0u,1u,2u,1u,3u,4u,2u,4u,5u);
fn colT()->f32{return 4.0*nbRingF(cfg.x,NB_RING_H);}
fn colDt()->f32{return nbRingF(cfg.x,NB_RING_DT);}
fn colG()->f32{
  let gx=nbRingF(cfg.x,NB_RING_GRAVITY);let gz=nbRingF(cfg.x,NB_RING_GRAVITY+2u);
  if(gx!=0.0||gz!=0.0){nbFail(NB_FAIL_UNSUPPORTED,COL_FAIL_GRAVITY);}
  return -nbRingF(cfg.x,NB_RING_GRAVITY+1u);}
fn colAt(s:u32,k:u32)->u32{return NB_S_COL+NB_COL_WORDS*s+k;}
fn colF(s:u32,k:u32)->f32{return bitcast<f32>(atomicLoad(&nbSet[colAt(s,k)]));}
fn colPut(s:u32,k:u32,v:f32){atomicStore(&nbSet[colAt(s,k)],bitcast<u32>(v));}
fn colC(s:u32,l:u32,k:u32)->f32{return colF(s,NB_COL_COEF+64u*k+l);}
fn colCPut(s:u32,l:u32,k:u32,v:f32){colPut(s,NB_COL_COEF+64u*k+l,v);}
fn colC3(s:u32,l:u32,k:u32)->vec3f{return vec3f(colC(s,l,k),colC(s,l,k+1u),colC(s,l,k+2u));}
fn colC3Put(s:u32,l:u32,k:u32,v:vec3f){colCPut(s,l,k,v.x);colCPut(s,l,k+1u,v.y);colCPut(s,l,k+2u,v.z);}
fn colSym(s:u32,l:u32,k:u32)->mat3x3f{
  let a=colC(s,l,k);let b=colC(s,l,k+1u);let c=colC(s,l,k+2u);let d=colC(s,l,k+3u);let e=colC(s,l,k+4u);let g=colC(s,l,k+5u);
  return mat3x3f(a,b,c,b,d,e,c,e,g);}
fn colSymPut(s:u32,l:u32,k:u32,m:mat3x3f){
  colCPut(s,l,k,m[0][0]);colCPut(s,l,k+1u,m[0][1]);colCPut(s,l,k+2u,m[0][2]);colCPut(s,l,k+3u,m[1][1]);colCPut(s,l,k+4u,m[1][2]);colCPut(s,l,k+5u,m[2][2]);}
// The modes and the face velocities, and their extrapolation 2 z^n - z^{n-1}
fn colChi(s:u32,l:u32)->vec3f{return vec3f(colF(s,NB_COL_CHI+3u*l),colF(s,NB_COL_CHI+3u*l+1u),colF(s,NB_COL_CHI+3u*l+2u));}
fn colChiPrev(s:u32,l:u32)->vec3f{return vec3f(colF(s,NB_COL_CHI_PREV+3u*l),colF(s,NB_COL_CHI_PREV+3u*l+1u),colF(s,NB_COL_CHI_PREV+3u*l+2u));}
fn colChiPut(s:u32,l:u32,v:vec3f){colPut(s,NB_COL_CHI+3u*l,v.x);colPut(s,NB_COL_CHI+3u*l+1u,v.y);colPut(s,NB_COL_CHI+3u*l+2u,v.z);}
fn colChiE(s:u32,l:u32)->vec3f{return 2.0*colChi(s,l)-colChiPrev(s,l);}
fn colQ(s:u32,l:u32,a:u32)->f32{return colF(s,NB_COL_Q+64u*a+l);}
fn colQE(s:u32,l:u32,a:u32)->f32{return 2.0*colQ(s,l,a)-colF(s,NB_COL_Q_PREV+64u*a+l);}
// A page's slab pages by its calm KIND: BASE1 1, BASE2 2, UPPER 0; any other latches (and reads 0)
fn colPages(s:u32)->u32{
  let k=atomicLoad(&nbSet[NB_S_CALM+NB_CALM_WORDS*s+COL_KIND]);
  if(k==COL_BASE1){return 1u;} if(k==COL_BASE2){return 2u;} if(k==COL_UPPER){return 0u;}
  nbFail(NB_FAIL_UNSUPPORTED,COL_FAIL_KIND);return 0u;}
// The column (X, Z)'s base slot on page row py: NB_NONE past the box's walls; inside the box it is a column base on
// the same row (else COL_FAIL.NEIGHBOUR, and NB_NONE)
fn colNb(X:i32,Z:i32,py:i32)->u32{
  let nt=vec2i(${BOX_TOKEN}.x/4,${BOX_TOKEN}.z/4);
  if(X<0||Z<0||X>=nt.x||Z>=nt.y){return NB_NONE;}
  let s=nbCSlotOfPage(vec3i(X>>3,py,Z>>3));
  if(s==NB_NONE){nbFail(NB_FAIL_UNSUPPORTED,COL_FAIL_NEIGHBOUR);return NB_NONE;}
  if(colPages(s)==0u){nbFail(NB_FAIL_UNSUPPORTED,COL_FAIL_NEIGHBOUR);return NB_NONE;}
  return s;}
fn colLane(X:i32,Z:i32)->u32{return u32((Z&7)*8+(X&7));}
// eta in metres above the shapes' anchor (S2: the box floor; the base page's floor is 8 P.y tiles up)
fn colE(s:u32,l:u32,py:i32)->f32{return (f32(8*py)+bitcast<f32>(atomicLoad(&nbSet[NB_S_CALM+NB_CALM_WORDS*s+COL_ETA+l])))*colT();}
fn colLo()->f32{return 0.0;}
// ---- closed-form shape integrals (column-vgc-model.ts): G = F + 1 = c (e^{k(y-e)} + e^{-k(y+e)}), c = 1/(1 + e^{-2ke})
fn colXi(s:f32,x1:f32,x0:f32,w:f32,zero:bool)->f32{if(zero){return w*exp(x1);}return (exp(x1)-exp(x0))/s;}
fn colCof(k:f32,e:f32)->f32{return 1.0/(1.0+exp(-2.0*k*e));}
fn colIG(k:f32,e:f32,lo:f32,t:f32)->f32{return colCof(k,e)*((exp(k*(t-e))-exp(k*(lo-e)))/k+(exp(-k*(lo+e))-exp(-k*(t+e)))/k);}
// int_lo^t G_a(y; ea) G_b(y; eb) dy (sg 1), or the same with the cross terms negated (sg -1: S_a S_b / (ka kb), S = dG/dy)
fn colIGG(ka:f32,ea:f32,kb:f32,eb:f32,lo:f32,t:f32,sg:f32,same:bool)->f32{
  let w=t-lo;
  let pp=colXi(ka+kb,ka*(t-ea)+kb*(t-eb),ka*(lo-ea)+kb*(lo-eb),w,false);
  let pm=colXi(ka-kb,ka*(t-ea)-kb*(t+eb),ka*(lo-ea)-kb*(lo+eb),w,same);
  let mp=colXi(kb-ka,-ka*(t+ea)+kb*(t-eb),-ka*(lo+ea)+kb*(lo-eb),w,same);
  let mm=colXi(-ka-kb,-ka*(t+ea)-kb*(t+eb),-ka*(lo+ea)-kb*(lo+eb),w,false);
  return colCof(ka,ea)*colCof(kb,eb)*(pp+sg*(pm+mp)+mm);}
fn colGv(k:f32,y:f32,e:f32)->f32{return colCof(k,e)*(exp(k*(y-e))+exp(-k*(y+e)));}
// k tanh(k e), e > 0; tanh as 1 - 2/(e^{2x} + 1) (the built-in's (e^{2x} - 1)/(e^{2x} + 1) is inf/inf = NaN past x ~ 44
// on Metal: the deep mode's k e reaches 55 at 9.2 m)
fn colTanh(x:f32)->f32{return 1.0-2.0/(exp(2.0*x)+1.0);}
fn colLam(e:f32)->vec3f{return vec3f(COLK[0]*colTanh(COLK[0]*e),COLK[1]*colTanh(COLK[1]*e),COLK[2]*colTanh(COLK[2]*e));}
// A face (c | d), loaded: pcd row-major in the record, so transpose(mt) v = Pcd v and mt v = Pcd^T v
struct ColFace{h:f32,ic:vec3f,id:vec3f,pcc:mat3x3f,pdd:mat3x3f,mt:mat3x3f,ftc:vec3f,ftd:vec3f}
fn colFace(s:u32,l:u32,o:u32)->ColFace{
  var r:ColFace;r.h=colC(s,l,o);r.ic=colC3(s,l,o+1u);r.id=colC3(s,l,o+4u);r.pcc=colSym(s,l,o+7u);r.pdd=colSym(s,l,o+13u);
  r.mt=mat3x3f(colC3(s,l,o+19u),colC3(s,l,o+22u),colC3(s,l,o+25u));r.ftc=colC3(s,l,o+28u);r.ftd=colC3(s,l,o+31u);return r;}
// The face's flux int (phi_d - phi_c) dy, qT = q dx
fn colFlux(F:ColFace,qT:f32,xc:vec3f,xd:vec3f)->f32{return F.h*qT+dot(F.id,xd)-dot(F.ic,xc);}
// dK_face/de_c (.x) and dK_face/de_d (.y) at (qT, xc, xd); lc, ld: k tanh(k e) of either side
fn colFaceDe(F:ColFace,qT:f32,xc:vec3f,xd:vec3f,lc:vec3f,ld:vec3f)->vec2f{
  let Qf=colFlux(F,qT,xc,xd);let dt=qT+dot(F.ftd,xd)-dot(F.ftc,xc);
  let dfc=qT*F.ic+transpose(F.mt)*xd-F.pcc*xc;let dfd=qT*F.id+F.pdd*xd-F.mt*xc;
  return vec2f(0.25*dt*dt+dot(xc*lc,dfc+vec3f(Qf)),0.25*dt*dt-dot(xd*ld,dfd+vec3f(Qf)));}
fn colInv3(m:mat3x3f)->mat3x3f{
  let c0=cross(m[1],m[2]);let c1=cross(m[2],m[0]);let c2=cross(m[0],m[1]);let det=dot(m[0],c0);
  return transpose(mat3x3f(c0,c1,c2))*(1.0/det);}
var<workgroup> wColGo:u32;
var<workgroup> wColSum:array<f32,64>;
fn colSum(lid:u32,v:f32)->f32{wColSum[lid]=v;workgroupBarrier();for(var k=32u;k>0u;k>>=1u){if(lid<k){wColSum[lid]+=wColSum[lid+k];}workgroupBarrier();}return wColSum[0];}
`;

/** The column kernels; mg: the PCG preconditioned by pressure-column.wgsl.ts's V-cycle (z in CF_Z) in place of
 * block Jacobi, and the multigrid's kernels. */
export function brickColumnKernels(L: BrickLayout, opt: { readonly mg?: boolean } = {}) {
  const mg = opt.mg === true, MG = mg ? colMgWGSL(L) : "";
  if (!L.column) throw new Error("Brick engine: the column kernels need a layout with column (BrickLayoutOptions.column)");
  const kernel = (label: string, body: string, cfgZ?: readonly [number, number]): BrickKernel => {
    // the set plain (array<u32>: atomic loads cost the column's kernels about 0.65 ms a step at 16x), the latch in
    // colFail (colFailMerge carries it into the set's header)
    const bindings = [CFG, setPlain, dirRW, colFailRW];
    const code = [brickAbiWGSL(L, { set: { name: "nbSet", atomic: false }, dir: { name: "dir", atomic: true } }), declareBindings(bindings), COL_FAIL_WGSL, plainSet([COL_WGSL, MG, body].join("\n"))].join("\n");
    return { label, entry: label, code: resolveBox(L, code), bindings, ...(cfgZ ? { cfgZ } : {}) };
  };
  // The per-page preamble: the workgroup's base slot (or return), its page, the lane's column and its neighbours'
  // slots (NB_NONE at a wall).
  const head = (name: string, extra = "") => /* wgsl */`
@compute @workgroup_size(64) fn ${name}(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  let g=nbGroup(wid);
  if(lid==0u){wColGo=0u;if(g<nbListCount(NB_LIST_C_HF)){wColGo=colPages(nbListSlot(NB_LIST_C_HF,g));}}
  let pages=workgroupUniformLoad(&wColGo);
  if(pages==0u){return;}
  let s=nbListSlot(NB_LIST_C_HF,g);let P=nbKeyCoord(nbCRec(s,NB_REC_KEY));let py=P.y;
  let X=8*P.x+i32(lid&7u);let Z=8*P.z+i32(lid>>3u);let l=lid;
  let sx=colNb(X+1,Z,py);let sz=colNb(X,Z+1,py);let lx=colLane(X+1,Z);let lz=colLane(X,Z+1);
  let smx=colNb(X-1,Z,py);let smz=colNb(X,Z-1,py);let lmx=colLane(X-1,Z);let lmz=colLane(X,Z-1);
  let T=colT();let area=T*T;${extra}`;
  // (A p)_c for the block 5-point operator: D p_c - Pcd(own +x) p_{+x} - Pcd(own +z) p_{+z} - Pcd^T(-x face) p_{-x} - ..
  const applyA = (read: (sl: string) => string) => /* wgsl */`
fn colApply(s:u32,l:u32,sx:u32,lx:u32,sz:u32,lz:u32,smx:u32,lmx:u32,smz:u32,lmz:u32)->vec3f{
  var r=colSym(s,l,CF_D)*${read("s,l")};
  if(sx!=NB_NONE){r-=transpose(colFace(s,l,CF_FX).mt)*${read("sx,lx")};}
  if(sz!=NB_NONE){r-=transpose(colFace(s,l,CF_FZ).mt)*${read("sz,lz")};}
  if(smx!=NB_NONE){r-=colFace(smx,lmx,CF_FX).mt*${read("smx,lmx")};}
  if(smz!=NB_NONE){r-=colFace(smz,lmz,CF_FZ).mt*${read("smz,lmz")};}
  return r;}`;

  const colCoef = kernel("colCoef", /* wgsl */`
fn colFaceWrite(s:u32,l:u32,o:u32,ec:f32,ed:f32,lo:f32){
  let t=0.5*(ec+ed);let h=t-lo;
  var gc:vec3f;var gd:vec3f;
  for(var a=0u;a<3u;a++){gc[a]=colIG(COLK[a],ec,lo,t);gd[a]=colIG(COLK[a],ed,lo,t);}
  colCPut(s,l,o,h);colC3Put(s,l,o+1u,gc-vec3f(h));colC3Put(s,l,o+4u,gd-vec3f(h));
  var pcc:mat3x3f;var pdd:mat3x3f;
  for(var a=0u;a<3u;a++){for(var b=0u;b<3u;b++){
    pcc[b][a]=colIGG(COLK[a],ec,COLK[b],ec,lo,t,1.0,a==b)-gc[a]-gc[b]+h;
    pdd[b][a]=colIGG(COLK[a],ed,COLK[b],ed,lo,t,1.0,a==b)-gd[a]-gd[b]+h;
    colCPut(s,l,o+19u+3u*a+b,colIGG(COLK[a],ec,COLK[b],ed,lo,t,1.0,a==b)-gc[a]-gd[b]+h);}}
  colSymPut(s,l,o+7u,pcc);colSymPut(s,l,o+13u,pdd);
  for(var a=0u;a<3u;a++){colCPut(s,l,o+28u+a,colGv(COLK[a],t,ec)-1.0);colCPut(s,l,o+31u+a,colGv(COLK[a],t,ed)-1.0);}}
fn colFaceWall(s:u32,l:u32,o:u32){for(var k=0u;k<${COL_FACE_WORDS}u;k++){colCPut(s,l,o+k,0.0);}}
${head("colCoef")}
  let e=colE(s,l,py);let lo=colLo();
  if(sx!=NB_NONE){colFaceWrite(s,l,CF_FX,e,colE(sx,lx,py),lo);}else{colFaceWall(s,l,CF_FX);}
  if(sz!=NB_NONE){colFaceWrite(s,l,CF_FZ,e,colE(sz,lz,py),lo);}else{colFaceWall(s,l,CF_FZ);}
  var v:mat3x3f;
  for(var a=0u;a<3u;a++){for(var b=0u;b<3u;b++){v[b][a]=COLK[a]*COLK[b]*colIGG(COLK[a],e,COLK[b],e,lo,e,-1.0,a==b);}}
  colSymPut(s,l,CF_V,v);
}`);

  const colPrep = kernel("colPrep", /* wgsl */`
${head("colPrep")}
  let e=colE(s,l,py);let lc=colLam(e);let xc=colChiE(s,l);
  let V=colSym(s,l,CF_V);var D=area*V;
  // vertical: (a/2) [ (sum chi lam)^2 - chi^T (lam_a + lam_b) V chi ]
  let w=dot(xc,lc);var dK=0.5*area*(w*w-2.0*dot(xc*lc,V*xc));
  if(sx!=NB_NONE){let F=colFace(s,l,CF_FX);D+=F.pcc;dK+=colFaceDe(F,colQE(s,l,0u)*T,xc,colChiE(sx,lx),lc,colLam(colE(sx,lx,py))).x;}
  if(sz!=NB_NONE){let F=colFace(s,l,CF_FZ);D+=F.pcc;dK+=colFaceDe(F,colQE(s,l,1u)*T,xc,colChiE(sz,lz),lc,colLam(colE(sz,lz,py))).x;}
  if(smx!=NB_NONE){let F=colFace(smx,lmx,CF_FX);D+=F.pdd;dK+=colFaceDe(F,colQE(smx,lmx,0u)*T,colChiE(smx,lmx),xc,colLam(colE(smx,lmx,py)),lc).y;}
  if(smz!=NB_NONE){let F=colFace(smz,lmz,CF_FZ);D+=F.pdd;dK+=colFaceDe(F,colQE(smz,lmz,1u)*T,colChiE(smz,lmz),xc,colLam(colE(smz,lmz,py)),lc).y;}
  colSymPut(s,l,CF_D,D);colSymPut(s,l,CF_DINV,colInv3(D));colCPut(s,l,CF_N,dK/area);
}`);

  const colKick = kernel("colKick", /* wgsl */`
${head("colKick")}
  let e=colE(s,l,py);let n=colC(s,l,CF_N);let gdt=colDt();let gg=colG();
  for(var a=0u;a<2u;a++){
    let sd=select(sx,sz,a==1u);let ld=select(lx,lz,a==1u);
    let q=colQ(s,l,a);colPut(s,NB_COL_Q_PREV+64u*a+l,q);
    var qn=0.0;
    if(sd!=NB_NONE){qn=q-gdt*(gg*(colE(sd,ld,py)-e)+colC(sd,ld,CF_N)-n)/T;}
    colPut(s,NB_COL_Q+64u*a+l,qn);}
  // the solve's start: chi extrapolated (2 chi^n - chi^{n-1}), a guess only (the PCG converges to the same chi)
  let x=colChi(s,l);let xs=select(x,2.0*x-colChiPrev(s,l),cfg.z==1u);
  colPut(s,NB_COL_CHI_PREV+3u*l,x.x);colPut(s,NB_COL_CHI_PREV+3u*l+1u,x.y);colPut(s,NB_COL_CHI_PREV+3u*l+2u,x.z);colChiPut(s,l,xs);
}`, [0, 1]);

  // r = b - A chi (b from q'), p = z = Dinv r, the page's r.z
  const colRes0 = kernel("colRes0", applyA(sl => `colChi(${sl})`) + /* wgsl */`
${head("colRes0")}
  var b=vec3f(0.0);
  if(sx!=NB_NONE){b+=colQ(s,l,0u)*T*colFace(s,l,CF_FX).ic;}
  if(sz!=NB_NONE){b+=colQ(s,l,1u)*T*colFace(s,l,CF_FZ).ic;}
  if(smx!=NB_NONE){b-=colQ(smx,lmx,0u)*T*colFace(smx,lmx,CF_FX).id;}
  if(smz!=NB_NONE){b-=colQ(smz,lmz,1u)*T*colFace(smz,lmz,CF_FZ).id;}
  let r=b-colApply(s,l,sx,lx,sz,lz,smx,lmx,smz,lmz);colC3Put(s,l,CF_R,r);${mg ? "" : `
  let z=colSym(s,l,CF_DINV)*r;colC3Put(s,l,CF_P,z);
  let rz=colSum(lid,dot(r,z));if(lid==0u){colPut(s,NB_COL_PAGE+CP_RZ,rz);}`}
}`);

  const colAp = kernel("colAp", applyA(sl => `colC3(${sl},CF_P)`) + /* wgsl */`
${head("colAp")}
  let ap=colApply(s,l,sx,lx,sz,lz,smx,lmx,smz,lmz);colC3Put(s,l,CF_AP,ap);
  let pap=colSum(lid,dot(colC3(s,l,CF_P),ap));if(lid==0u){colPut(s,NB_COL_PAGE+CP_PAP,pap);}
}`);

  // cfg.z the parity: r.z_old at COLG[z], the new r.z into COLG[1 - z] (colReduce)
  const colUpd = kernel("colUpd", /* wgsl */`
${head("colUpd")}
  let rz=bitcast<f32>(atomicLoad(&nbSet[NB_S_COL_GLOBAL+cfg.z]));let pap=bitcast<f32>(atomicLoad(&nbSet[NB_S_COL_GLOBAL+CG_PAP]));
  let al=select(0.0,rz/pap,pap>0.0);
  colChiPut(s,l,colChi(s,l)+al*colC3(s,l,CF_P));
  let r=colC3(s,l,CF_R)-al*colC3(s,l,CF_AP);colC3Put(s,l,CF_R,r);${mg ? "" : `
  let rzn=colSum(lid,dot(r,colSym(s,l,CF_DINV)*r));if(lid==0u){colPut(s,NB_COL_PAGE+CP_RZ,rzn);}`}
}`, [0, 1]);
  const colDir = kernel("colDir", /* wgsl */`
${head("colDir")}
  let rz=bitcast<f32>(atomicLoad(&nbSet[NB_S_COL_GLOBAL+cfg.z]));let rzn=bitcast<f32>(atomicLoad(&nbSet[NB_S_COL_GLOBAL+1u-cfg.z]));
  let be=select(0.0,rzn/rz,rz>0.0);
  let z=${mg ? "colC3(s,l,CF_Z)" : "colSym(s,l,CF_DINV)*colC3(s,l,CF_R)"};colC3Put(s,l,CF_P,z+be*colC3(s,l,CF_P));
}`, [0, 1]);
  // One workgroup: the C_HF base pages' COL.PAGE word cfg.z summed into COLG[cfg.w]
  const colReduce = kernel("colReduce", /* wgsl */`
var<workgroup> wRed:array<f32,256>;
@compute @workgroup_size(256) fn colReduce(@builtin(local_invocation_index) lid:u32){
  let n=nbListCount(NB_LIST_C_HF);var acc=0.0;
  for(var e=lid;e<n;e+=256u){let s=nbListSlot(NB_LIST_C_HF,e);if(colPages(s)!=0u){acc+=colF(s,NB_COL_PAGE+cfg.z);}}
  wRed[lid]=acc;workgroupBarrier();
  for(var k=128u;k>0u;k>>=1u){if(lid<k){wRed[lid]+=wRed[lid+k];}workgroupBarrier();}
  if(lid==0u){atomicStore(&nbSet[NB_S_COL_GLOBAL+cfg.w],bitcast<u32>(wRed[0]));}
}`, [0, 1]);

  const colEta = kernel("colEta", /* wgsl */`
${head("colEta")}
  let xc=colChi(s,l);var fl=0.0;
  if(sx!=NB_NONE){fl-=colFlux(colFace(s,l,CF_FX),colQ(s,l,0u)*T,xc,colChi(sx,lx));}
  if(sz!=NB_NONE){fl-=colFlux(colFace(s,l,CF_FZ),colQ(s,l,1u)*T,xc,colChi(sz,lz));}
  if(smx!=NB_NONE){fl+=colFlux(colFace(smx,lmx,CF_FX),colQ(smx,lmx,0u)*T,colChi(smx,lmx),xc);}
  if(smz!=NB_NONE){fl+=colFlux(colFace(smz,lmz,CF_FZ),colQ(smz,lmz,1u)*T,colChi(smz,lmz),xc);}
  let at=NB_S_CALM+NB_CALM_WORDS*s+COL_ETA+l;
  let next=bitcast<f32>(atomicLoad(&nbSet[at]))+colDt()*fl/(area*T);
  if(!(next>0.5&&next<f32(8u*pages)-1.0)){nbFail(NB_FAIL_UNSUPPORTED,COL_FAIL_SPAN);}
  atomicStore(&nbSet[at],bitcast<u32>(next));
}`);
  // One lane: the column kernels' latch (colFail) into the set's header; once a step, after the column's kernels.
  const colFailMerge: BrickKernel = {
    label: "colFailMerge", entry: "colFailMerge", bindings: [CFG, setRW, dirRW, colFailRW],
    code: resolveBox(L, [brickAbiWGSL(L, { set: { name: "nbSet", atomic: true }, dir: { name: "dir", atomic: true } }), declareBindings([CFG, setRW, dirRW, colFailRW]), /* wgsl */`
@compute @workgroup_size(1) fn colFailMerge(){
  let b=atomicLoad(&colFail[0]);if(b!=0u){nbFail(b,atomicLoad(&colFail[1]));}
}`].join("\n")),
  };
  const base = { colCoef, colPrep, colKick, colRes0, colAp, colUpd, colDir, colReduce, colEta, colFailMerge };
  if (!mg) return { ...base, mg: undefined };
  // the multigrid: r.z with z = V(r) (cfg.z 1: p = z too), and the V-cycle's kernels (cfg.w the bases' page row)
  const colRz = kernel("colRz", /* wgsl */`
${head("colRz")}
  let z=colC3(s,l,CF_Z);if(cfg.z==1u){colC3Put(s,l,CF_P,z);}
  let rz=colSum(lid,dot(colC3(s,l,CF_R),z));if(lid==0u){colPut(s,NB_COL_PAGE+CP_RZ,rz);}
}`, [0, 1]);
  const e = colMgEntries(L);
  const mgk = {
    colRz, levels: e.LD, tiles: e.tiles, nodes: e.nodes,
    tail: e.T, colMgCoarse: kernel("colMgCoarse", e.coarse, [1, Math.max(1, e.T - 1)]), colMgSetupTail: kernel("colMgSetupTail", e.setupTail),
    colMgPre: kernel("colMgPre", e.pre), colMgRestrict: kernel("colMgRestrict", e.restrict, [1, Math.max(1, e.T - 1)]), colMgRS: kernel("colMgRS", e.rs, [1, Math.max(1, e.T - 1)]),
    colMgTail: kernel("colMgTail", e.tail), colMgPost: kernel("colMgPost", e.post, [0, Math.max(0, e.T - 1)]),
  };
  /** The V-cycle's placements on the column bases' page row (cfg.w). */
  const vcycle = (row: number): BrickPlacement[] => {
    const G = (n: number) => ({ direct: [n, 1, 1] as [number, number, number] });
    const v: BrickPlacement[] = [{ kernel: mgk.colMgPre, dispatch: G(e.tiles(0)), w: row }];
    for (let l = 1; l < e.T; l++) v.push({ kernel: mgk.colMgRestrict, dispatch: G(e.tiles(l)), z: l, w: row }, { kernel: mgk.colMgRS, dispatch: G(e.tiles(l)), z: l, w: row });
    v.push({ kernel: mgk.colMgTail, dispatch: G(1), w: row });
    for (let l = e.T - 1; l >= 0; l--) v.push({ kernel: mgk.colMgPost, dispatch: G(e.tiles(l)), z: l, w: row });
    return v;
  };
  return { ...base, mg: { ...mgk, vcycle } };
}
