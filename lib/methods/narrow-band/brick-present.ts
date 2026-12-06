/**
 * The brick engine's interim presentation (design §2.10, coordinator ruling
 * 7.1(3)): one copy a frame from the pools into the dense textures the
 * renderer contours today, until its brick path lands (M6).
 *
 * - `vertexPhi` (r32float, lattice + 1 an axis, metres): phi at vertices,
 *   read through the tier authority (brick-owner.wgsl.ts nbVertexPhi): F where
 *   no incident tile is 4h-owned, else the 4h tile's interpolant of its C
 *   corners. Near the surface the drawn φ is presentVertex's: the limited tricubic
 *   of the tile corners at 4h-owned vertices, F's blended into it over the tile
 *   before a 4h tile at h-owned ones, so neither tier's surface creases. Where no page holds a vertex, or the vertex holds air at or past PHI_AIR_C (an absent slot's value,
 *   brick-owner.wgsl.ts, and an entering slot's), it is the scene's far value.
 * - `shown` (a word a lattice brick): nonzero where the copy wrote the brick.
 * There is no cell volume (lane P1, 2026-12-01). A cell's liquid fraction, the
 * six-tetrahedron fill of its eight corner phi, 0 past the box and in a closed F
 * cell, is brickCellFill (brick-present-fill.wgsl.ts): the grid overlay, its one
 * renderer reader, computes it on the fly, and tools and tests densify it
 * (fill()). Until then presentVolume wrote it every frame with an open fraction
 * texture beside it (1 in the box, 0 past it) that only the overlay read;
 * brick-present.test.ts checks the fill against presentVolume's bit for bit.
 * The textures span the presented cells (`cells`, BrickSolverSetup.presentCells:
 * the container's), not the padded lattice. The renderer's dense surface maps its
 * grid (tankCells) onto the scene's container and reads container / tankCells as
 * the cell size, as the old engine reports (tankCells: its container's cells).
 * Until 2026-11-19 they spanned the lattice, so a padded lattice drew the water
 * squashed toward the floor by container / lattice (reservoir-seep: 256 / 288 in y,
 * the jet 7 cells under its particles). An open top's headroom past the container
 * is not presented (the dense renderer draws the container alone).
 * On a padded lattice a cell past the box holds no liquid (its fill 0),
 * as the old engine's cells behind its shell hold none; its vertices keep
 * their stored air (the vertex row on the box's planes is the wall's).
 *
 * One pass, one workgroup a brick (8^3 cells): `presentVertices` writes the
 * brick's vertices, plus the vertex row past the lattice's upper faces (the
 * extra brick layer), and its `shown` word. A brick is held when an F slot holds it or a C page holds its page, and it
 * is written when a brick within one brick is held (shared-face vertices take
 * a neighbour page's authority); a brick shown last frame and no longer written
 * goes back to far once.
 *
 * The work is proportional to change (lane H3, 2026-12-01). The full rewrite ran
 * a workgroup a lattice brick every frame: on the 16x lake (549k bricks, nearly
 * all held) it was ~110 ms of GPU an advance, the whole field rewritten to the
 * same bits. A brick's presented words are a function of the C words and tile
 * bits of the bricks within one brick, the directory's holds there and the F
 * slots there (presentDeps), so two diff passes find the bricks whose inputs
 * moved since the last copy:
 * - `presentDiffC`, a workgroup a C slot: the slot's page key (live where the
 *   directory names the slot) against the last copy's, then its 512 corner
 *   words and 16 tile-mask words against the copy's snapshot. A moved, freed
 *   or new page marks its bricks and their halo (6^3); a changed word marks
 *   its brick's 27. A corner word whose old and new values lie on one side of
 *   +-PRESENT_SKIP (both at or above 4.001, or both at or below -4.001: the
 *   calm slab's deep drift, ~80% of the 16x lake's changed words) marks only
 *   the 27 whose table word is a BLOCK or a walked FAR / C word: a brick that
 *   took presentVertices' skip path wrote outputs that are functions of its
 *   corners' classes alone, and the readers evaluate C bricks on demand (the
 *   16x lake's list 131.9k -> ~83k bricks a copy). The snapshot is then the
 *   slot's words.
 * - `presentDiffF`, a lane an F slot: a held F brick's words are not
 *   snapshotted, so a held F brick and its 27 are marked every frame, and a
 *   brick an F slot left since the last copy once.
 * The marks dedupe on a stamp a brick into the vertex list; `presentVertices`
 * runs over it (indirect, the fold rule) and clears each brick's stamp, so the
 * stamps are clear between frames. The textures outside the lists keep the bits the full
 * rewrite would write again (brick-present.test.ts checks every presented
 * texel and `shown`, step by step, against the full rewrite: a drop on the 1x
 * lake, a dam front, calm promote and demote, pages moved and freed, F bricks
 * arriving and leaving). NB_BRICK_PRESENT_FULL=1 builds the full rewrite.
 * The list passes also stage their reads: the near test a lane a neighbour; a
 * brick no F slot holds runs nbVertexPhi's walk on its 64 tiles' candidate
 * bits and C corners staged a lane each (presentStaged, the same expression).
 * The full rewrite keeps the plain reads, so the test compares two
 * independent paths.
 * The lists are about a third of the lake's bricks a step, not the surface's
 * few percent: a calm slab's φ follows η down to its floor (hfPhi) and the
 * pages under the surface move their deep C words every step. Presented φ stays
 * exact there: the renderer reads deep magnitudes at the container's walls
 * (the parent mesh's wall-face normals, the detail surface's and skin's cap
 * faces), so a band clamp would change the image (audit 2026-12-01).
 *
 * Until 2026-11-16 the copy read F bricks only, one workgroup a pool slot. On
 * the tiered dam a 4h-owned region with no F brick then showed as far air
 * (grey holes along the floor), and a 4h-owned tile whose F brick stayed
 * resident (reach, margins) showed its stale F phi (stair banding on the side
 * faces). The textures are allocated once, at the lattice's size: that is the
 * interim cost the ruling allows, and `shown` (a word a lattice brick) is part
 * of it. The copy is encoded outside the step's submissions.
 */
import { brickLowerOn, brickModuleCode } from "./brick-lower";
import { BRICK_CELLS, BRICK_STRIDE, BrickLayout, CMASK_WORDS, FAIL, FLAG, NONE, PHI_AIR, PHI_AIR_C, SEAM, boxPadded, boxWGSL, brickAbiWGSL, foldArgs } from "./brick-abi";
import { uploadWords, type BrickEngine } from "./brick-engine";
import { brickOwnerWGSL } from "./brick-owner.wgsl";
import { BRICK_FILL_PARAM_WORDS, brickFillWGSL } from "./brick-present-fill.wgsl";
import { BRICK_PHI_KIND, BRICK_PHI_PARAM_WORDS, BRICK_PHI_REACH, BRICK_PHI_SLOT_MASK, brickPhiWGSL } from "./brick-present-phi.wgsl";
import { WATER_THIN_SHEET_DILATION } from "../../core/water-thin-sheets";
import { type BrickPhiLodClaims, SURFACE_BLOCK_FOLD, SURFACE_BLOCK_HEADER_WORDS, surfaceBlockCapacity, surfaceBlockWords, surfaceCoarseHeader, surfaceWallHeader } from "../../core/levelset-consumer-abi";

const bricksPerAxis = (L: BrickLayout) => L.lattice.map(n => n >> 3) as unknown as readonly [number, number, number];

/** Workgroups an axis: presentVertices covers vertices 0..cells, presentVolume cells 0..cells-1 (one a brick). */
const coverVertices = (cells: readonly number[]) => cells.map(n => Math.ceil((n + 1) / 8));
const coverCells = (cells: readonly number[]) => cells.map(n => Math.ceil(n / 8));

const COMMON = (L: BrickLayout, cells: readonly number[]) => /* wgsl */`
${brickAbiWGSL(L, { set: { name: "nbSet", atomic: false }, dir: { name: "dir", atomic: false } })}
struct PresentParams { far_m:f32, h_m:f32, ringStart:u32, pad1:f32 }
const NB_PRESENT_BRICKS:vec3i=vec3i(${bricksPerAxis(L).join(",")});
// The presented cells (the textures' extent: cells, and cells + 1 vertices).
const NB_PRESENT_CELLS:vec3i=vec3i(${cells.join(",")});
@group(0) @binding(0) var<uniform> params:PresentParams;
@group(0) @binding(1) var<storage,read> nbSet:array<u32>;
@group(0) @binding(2) var<storage,read> dir:array<u32>;
@group(0) @binding(3) var<storage,read> phi:array<u32>;
@group(0) @binding(4) var<storage,read_write> shown:array<u32>;
@group(0) @binding(5) var<storage,read> vel:array<f32>;
fn presentIndex(b:vec3i)->u32{let n=NB_PRESENT_BRICKS;return u32(b.x+n.x*(b.y+n.y*b.z));}
// An F slot holds the brick, or a C page holds its page (a 4h-owned region with no F brick reads C).
fn presentHeld(b:vec3i)->bool{if(any(b<vec3i(0))){return false;}return nbFSlotOfBrick(b)<NB_SEAM||nbCSlotOfPage(b>>vec3u(2u))!=NB_NONE;}
// A brick within one brick of a held one: its vertices on shared faces take a neighbour page's authority (a
// vertex's incident tiles lie within one cell), and its cells' upper corners are the next brick's vertices.
fn presentNear(b:vec3i)->bool{
  for(var k=0;k<27;k++){if(presentHeld(b+vec3i(k%3,(k/3)%3,k/9)-vec3i(1))){return true;}}
  return false;
}
// The list copy's presentNear: lane k < 27 tests neighbour k; 1 where any is held. Called from uniform control flow
// (two barriers). The full rewrite keeps lane 0's walk (the reference, as before the list copy).
var<workgroup> presentNearAny:atomic<u32>;
fn presentNearLanes(b:vec3i,lid:u32)->u32{
  if(lid==0u){atomicStore(&presentNearAny,0u);}
  workgroupBarrier();
  if(lid<27u&&presentHeld(b+vec3i(i32(lid%3u),i32((lid/3u)%3u),i32(lid/9u))-vec3i(1))){atomicOr(&presentNearAny,1u);}
  workgroupBarrier();
  return atomicLoad(&presentNearAny);
}
// The bricks presentVertices covers (vertices 0..cells, a brick an axis; the list copy's stamp a brick), and those
// whose cells are presented (cells 0..cells-1: the bricks with a \`shown\` word).
const NB_PV:vec3i=vec3i(${coverVertices(cells).join(",")});
const NB_PC:vec3i=vec3i(${coverCells(cells).join(",")});
fn presentVIndex(b:vec3i)->u32{return u32(b.x+NB_PV.x*(b.y+NB_PV.y*b.z));}
${SIGNS}`;

/** The common declarations (the test's reference fill kernel builds on them). */
export const presentCommonWGSL = (L: BrickLayout, cells: readonly number[]) => COMMON(L, cells);

/** A list's append (brick-present lists: words 0..2 the indirect dispatch under the fold rule, 3 the count, then a
 * brick key an entry): stamp i dedupes, so a brick enters at most once a frame and the list never outgrows its bricks. */
const APPEND = (fn: string, list: string) => /* wgsl */`
fn ${fn}(b:vec3i,i:u32){
  if(atomicLoad(&stamps[i])!=0u){return;}
  if(atomicExchange(&stamps[i],1u)!=0u){return;}
  let n=atomicAdd(&${list}[3],1u);
  atomicStore(&${list}[4u+n],nbKey(b));
  atomicMax(&${list}[0],min(n+1u,NB_FOLD));
  atomicMax(&${list}[1],n/NB_FOLD+1u);
}`;

/** The diff passes (list mode): presentDiffC (a workgroup a C slot) and presentDiffF (a lane an F slot) mark the vertex
 * list. `snap`: the C slots' page keys (CCAP), the F slots' brick keys (FCAP), then a C slot's 512 corner words and
 * 16 tile-mask words (PS_SLOT a slot) as the last copy read them. */
export const WGSL_DIFF = (L: BrickLayout, cells: readonly number[]) => `${brickAbiWGSL(L, { dir: { name: "dir", atomic: false } })}
const NB_PV:vec3i=vec3i(${coverVertices(cells).join(",")});
fn presentVIndex(b:vec3i)->u32{return u32(b.x+NB_PV.x*(b.y+NB_PV.y*b.z));}
@group(0) @binding(0) var<storage,read> dir:array<u32>;
@group(0) @binding(1) var<storage,read> phi:array<u32>;
@group(0) @binding(2) var<storage,read_write> snap:array<u32>;
@group(0) @binding(3) var<storage,read_write> stamps:array<atomic<u32>>;
@group(0) @binding(4) var<storage,read_write> listV:array<atomic<u32>>;
@group(0) @binding(5) var<storage,read> phiStore:array<u32>;
const PS_KEYF:u32=NB_CCAP;
const PS_WORDS:u32=NB_CCAP+NB_FCAP;
const PS_SLOT:u32=${PS_SLOT}u;
${APPEND("presentAppendV", "listV")}
fn presentMarkV(b:vec3i){if(any(b<vec3i(0))||any(b>=NB_PV)){return;}presentAppendV(b,presentVIndex(b));}
// A brick's presented words read the bricks within one brick (presentDeps): a change at brick c marks its 27.
fn presentHalo(c:vec3i){for(var k=0;k<27;k++){presentMarkV(c+vec3i(k%3,(k/3)%3,k/9)-vec3i(1));}}
const PRESENT_SKIP:f32=${PRESENT_SKIP};
const PR_TABLE:u32=${BRICK_PHI_PARAM_WORDS}u;
const PR_WALKED:u32=${PRESENT_WALKED}u;
// A corner word that stays on one side of +-PRESENT_SKIP moves only the bricks that hold values or walked: the 27's
// BLOCK words and walked FAR / C words (the last copy's table). A skip-path brick's outputs are its corners' classes'.
fn presentHaloB(c:vec3i){
  for(var k=0;k<27;k++){
    let b=c+vec3i(k%3,(k/3)%3,k/9)-vec3i(1);if(any(b<vec3i(0))||any(b>=NB_PV)){continue;}
    let i=presentVIndex(b);let w=phiStore[PR_TABLE+i];
    if((w>>30u)==${BRICK_PHI_KIND.BLOCK}u||(w&PR_WALKED)!=0u){presentAppendV(b,i);}
  }
}
var<workgroup> dcKeys:vec2u;
var<workgroup> dcMask:array<atomic<u32>,2>;
var<workgroup> dcFar:array<atomic<u32>,2>;
@compute @workgroup_size(64) fn presentDiffC(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  let s=nbGroup(wid);
  if(lid==0u){
    // The slot's page: live where the directory names this slot (a freed slot keeps a stale record).
    var cur=NB_NONE;var old=NB_NONE;
    if(s<NB_CCAP){let k=nbCRec(s,NB_REC_KEY);if(nbCSlotOfPage(nbKeyCoord(k))==s){cur=k;}old=snap[s];}
    dcKeys=vec2u(cur,old);atomicStore(&dcMask[0],0u);atomicStore(&dcMask[1],0u);atomicStore(&dcFar[0],0u);atomicStore(&dcFar[1],0u);
  }
  let keys=workgroupUniformLoad(&dcKeys);let cur=keys.x;let old=keys.y;
  if(cur==NB_NONE&&old==NB_NONE){return;}
  let base=PS_WORDS+PS_SLOT*s;
  if(cur!=old){
    // A page held, freed or moved: its bricks and their halo (bricks 4p - 1 .. 4p + 4), where it is and where it was.
    for(var i=lid;i<216u;i+=64u){
      let o=vec3i(i32(i%6u),i32((i/6u)%6u),i32(i/36u))-vec3i(1);
      if(cur!=NB_NONE){presentMarkV(4*nbKeyCoord(cur)+o);}
      if(old!=NB_NONE){presentMarkV(4*nbKeyCoord(old)+o);}
    }
    if(cur!=NB_NONE){
      for(var i=lid;i<512u;i+=64u){snap[base+i]=phi[NB_PHI_C_PHI+NB_STRIDE*s+i];}
      if(lid<16u){snap[base+512u+lid]=dir[NB_D_CMASK+16u*s+lid];}
    }
    if(lid==0u){snap[s]=cur;}
    return;
  }
  // The same page: a changed corner word (tile i's lower corner) or tile bit marks tile i's brick; a corner word that
  // stayed on one side of +-PRESENT_SKIP (dcFar) only its value-holding bricks (presentHaloB).
  for(var i=lid;i<512u;i+=64u){
    let w=phi[NB_PHI_C_PHI+NB_STRIDE*s+i];let o=snap[base+i];
    if(o!=w){
      snap[base+i]=w;let t=vec3u(i&7u,(i>>3u)&7u,i>>6u)>>vec3u(1u);let j=t.x|(t.y<<2u)|(t.z<<4u);
      let a=bitcast<f32>(o);let n=bitcast<f32>(w);
      if((a>=PRESENT_SKIP&&n>=PRESENT_SKIP)||(a<=-PRESENT_SKIP&&n<=-PRESENT_SKIP)){atomicOr(&dcFar[j>>5u],1u<<(j&31u));}
      else{atomicOr(&dcMask[j>>5u],1u<<(j&31u));}
    }
  }
  if(lid<16u){
    let w=dir[NB_D_CMASK+16u*s+lid];var d=w^snap[base+512u+lid];
    if(d!=0u){snap[base+512u+lid]=w;}
    loop{
      if(d==0u){break;}
      let i=32u*lid+firstTrailingBit(d);d&=d-1u;
      let t=vec3u(i&7u,(i>>3u)&7u,i>>6u)>>vec3u(1u);let j=t.x|(t.y<<2u)|(t.z<<4u);atomicOr(&dcMask[j>>5u],1u<<(j&31u));
    }
  }
  workgroupBarrier();
  let c=4*nbKeyCoord(cur)+vec3i(i32(lid&3u),i32((lid>>2u)&3u),i32(lid>>4u));let bit=1u<<(lid&31u);
  if((atomicLoad(&dcMask[lid>>5u])&bit)!=0u){presentHalo(c);}
  else if((atomicLoad(&dcFar[lid>>5u])&bit)!=0u){presentHaloB(c);}
}
// A held F brick's words are not snapshotted: it and its 27 every frame; a brick an F slot left, once.
@compute @workgroup_size(64) fn presentDiffF(@builtin(global_invocation_id) g:vec3u){
  let s=g.x;if(s>=NB_FCAP){return;}
  let k=nbFRec(s,NB_REC_KEY);var cur=NB_NONE;
  if(nbFSlotOfBrick(nbKeyCoord(k))==s){cur=k;}
  let old=snap[PS_KEYF+s];
  if(cur!=NB_NONE){presentHalo(nbKeyCoord(cur));}
  if(old!=cur){if(old!=NB_NONE){presentHalo(nbKeyCoord(old));}snap[PS_KEYF+s]=cur;}
}`;

const PS_SLOT = BRICK_CELLS + CMASK_WORDS;

/** The skip threshold (h units): a C corner at or past +-PRESENT_SKIP reads as its side's class in presentVertices'
 * skip test, and a change that keeps a corner word on one side of it moves no skip-path brick's outputs. */
const PRESENT_SKIP = "4.001";
/** A FAR or C table word's bit 28 (BLOCK words hold their slot there): presentVertices walked the brick (it did not take
 * the skip path). The readers decode the kind alone (brick-present-phi.wgsl.ts). */
const PRESENT_WALKED = 0x10000000;
/** A surface block key's bit 31 (with bit 30, coarse): the coarse block has a face or edge neighbour short of coarse,
 * so the water's transition cubes in it read presented vertices at h (presentReach reaches about it). */
const PRESENT_TRANSITION = 0x80000000;
/** The coarse mask's face and edge neighbours (offsets with one or two nonzero axes): the transitions' neighbours
 * (webgpu-water-pipeline.ts lodTransitionFlags); a corner neighbour alone makes none. */
const PRESENT_FACE_EDGE = Array.from({ length: 27 }, (_, d) => [d % 3, Math.floor(d / 3) % 3, Math.floor(d / 9)].filter(x => x !== 1).length)
  .reduce((m, n, d) => (n === 1 || n === 2 ? m | (1 << d) : m), 0) >>> 0;
/** A signs word's bit 29 (LOD on): the brick holds a value short of far air (a candidate tile about it): its table word
 * is C, not FAR, where presentVertices does not walk it. Bit 30 is PRESENT_C_NATIVE. */
const PRESENT_LIVE = 0x20000000;
/** A signs word of far air everywhere (presentSignBits of far: class 2 for the brick and its six face layers). */
const PRESENT_SIGNS_FAR = 0b10101010101010;
/** The staged walk inputs of a brick b no F slot holds (presentVertices and presentNative): a lane a tile of 2b - 1 ..
 * 2b + 2, its candidate bit (nbVertexRead4's test: in the lattice, a resident page's, 4h-owned) and its lower C corner. */
const STAGE_WGSL = /* wgsl */`
var<workgroup> presentCand:array<u32,64>;
var<workgroup> presentCornerC:array<f32,64>;
fn presentStage(b:vec3i,lid:u32){
  let t=2*b-vec3i(1)+vec3i(i32(lid&3u),i32((lid>>2u)&3u),i32(lid>>4u));
  presentCand[lid]=select(0u,1u,nbTileInLattice(t)&&nbCSlotOfPage(t>>vec3u(3u))!=NB_NONE&&!nbTileOwnerH(t));
  presentCornerC[lid]=nbCVertex(t);
}
fn presentStagedIndex(t:vec3i,b:vec3i)->u32{let i=vec3u(t-(2*b-vec3i(1)));return i.x+4u*(i.y+4u*i.z);}
`;

/** The surface blocks (BrickPresentation.surfaceBlocks; DenseLevelSetVolumeConsumerSource.surfaceBlocks). The water
 * pipeline's full scan contours vertexPhi's nodal field: the value at contour lattice point p is
 * 0.5 - 0.125 * (the sum of the vertices p - 1 .. p) / h + d, d the pipeline's thin-sheet dilation, live, anywhere
 * from 0 to D = WATER_THIN_SHEET_DILATION (water-thin-sheets.ts), 0 on the halo planes (x or z at 0 or n + 1, y at
 * n + 1), and y = 0 repeats y = 1; a cube at base c crosses where its eight corner values are neither all at least 0.5
 * nor all below it, and its corners read vertices c - 1 .. c + 1. A vertex is classed by its written φ for every such
 * d at once: at or below 0 it makes a value of at least 0.5 (every term non-positive, d non-negative), above
 * (PRESENT_SIGN_MARGIN + D) h one below 0.5 (eight such make 0.125 Σ / h - d at least 1.25e-6, far over 0.5's half
 * ulp, 2^-26), and between the two (or NaN) either, so the list holds the blocks of the undilated contour and of the
 * dilated one alike.
 * - `signs`, a word a vertex brick (presentVertices writes it with the brick's vertices, so a brick off the list
 *   keeps its word with its texels): two bits (bit 0 a vertex can make 0.5 or more, bit 1 one can make less) for the
 *   brick's vertices, then two for each face's vertex layer (face 2a + s: axis a, s = 0 the low layer, local 0; 1 the
 *   high, local 7), at bit 2 + 2 face.
 * - `presentBlocks`, a lane a block K of cubes 8K .. 8K + 7: their vertices are 8K - 1 .. 8K + 8, brick K's own and
 *   one layer of each neighbour's (a face neighbour's facing layer; an edge or corner neighbour's vertices lie in its
 *   layer facing K on its first offset axis, so that layer's bits cover them), and a halo plane among the lattice
 *   points 8K .. 8K + 8 adds a value below 0.5. Where both bits are set the block is listed. A block whose cubes
 *   cross has both, so the list holds every crossing cube's block, and the classifier's own test on the listed
 *   blocks' cubes takes the full scan's set. */
const PRESENT_SIGN_MARGIN = 1e-5;
const SIGNS = /* wgsl */`
fn presentSignBits(p:f32,l:vec3i)->u32{
  var c=select(0u,1u,p<=0.0)|select(0u,2u,p>${PRESENT_SIGN_MARGIN+WATER_THIN_SHEET_DILATION}*params.h_m);
  if(c==0u){c=3u;}
  var bits=c;
  for(var a=0;a<3;a++){
    if(l[a]==0){bits|=c<<(2u+4u*u32(a));}
    if(l[a]==7){bits|=c<<(4u+4u*u32(a));}
  }
  return bits;
}`;

/** The block list (see SIGNS): a lane a block over the vertex bricks. */
const WGSL_BLOCKS = (cells: readonly number[]) => /* wgsl */`
const NB_PV:vec3i=vec3i(${coverVertices(cells).join(",")});
const NB_PRESENT_CELLS:vec3i=vec3i(${cells.join(",")});
const SB_FOLD:u32=${SURFACE_BLOCK_FOLD}u;
// The coarse list's header (surfaceCoarseHeader: past every vertex brick's key), its entries after it.
const SB_COARSE:u32=${surfaceCoarseHeader(coverVertices(cells).reduce((a, b) => a * b, 1))}u;
// The wall list's header (surfaceWallHeader: past the coarse list), its keys after it.
const SB_WALL:u32=${surfaceWallHeader(coverVertices(cells).reduce((a, b) => a * b, 1))}u;
const PRESENT_C_NATIVE:u32=0x40000000u;
const PRESENT_TRANSITION:u32=${PRESENT_TRANSITION}u;
const PRESENT_FACE_EDGE:u32=${PRESENT_FACE_EDGE}u;
fn presentVIndex(b:vec3i)->u32{return u32(b.x+NB_PV.x*(b.y+NB_PV.y*b.z));}
@group(0) @binding(0) var<storage,read> signs:array<u32>;
@group(0) @binding(1) var<storage,read_write> blocks:array<atomic<u32>>;
var<workgroup> pbCount:atomic<u32>;
var<workgroup> pbBase:u32;
var<workgroup> pbCoarseCount:atomic<u32>;
var<workgroup> pbCoarseBase:u32;
var<workgroup> pbWallCount:atomic<u32>;
var<workgroup> pbWallBase:u32;
// presentBlocks takes a 4^3 tile of blocks a workgroup: the signs of bricks K0 - 2 .. K0 + 5 (K0 the tile's first
// block) are read once into workgroup memory (past the cover: no class bits, C-native), then the coarse eligibility of
// blocks K0 - 1 .. K0 + 4 once, and each lane takes its own block's list test and coarse mask from them.
var<workgroup> pbSigns:array<u32,512>;
// Blocks K0 - 1 .. K0 + 4: coarse-eligible (N and its 26 neighbours C-native, N off the halo planes and the floor).
var<workgroup> pbEligible:array<u32,216>;
@compute @workgroup_size(4,4,4) fn presentBlocks(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_id) local:vec3u,@builtin(local_invocation_index) lid:u32){
  if(lid==0u){atomicStore(&pbCount,0u);atomicStore(&pbCoarseCount,0u);atomicStore(&pbWallCount,0u);}
  let K0=4*vec3i(wid);
  for(var i=lid;i<512u;i+=64u){
    let N=K0-vec3i(2)+vec3i(i32(i&7u),i32((i>>3u)&7u),i32(i>>6u));
    var w=PRESENT_C_NATIVE;if(all(N>=vec3i(0))&&all(N<NB_PV)){w=signs[presentVIndex(N)];}
    pbSigns[i]=w;
  }
  workgroupBarrier();
  for(var i=lid;i<216u;i+=64u){
    let l=vec3i(i32(i%6u),i32((i/6u)%6u),i32(i/36u));let N=K0-vec3i(1)+l;
    var ok=all(N>vec3i(0,0,0))&&all(N<NB_PV)&&!any(8*N+vec3i(8)>=NB_PRESENT_CELLS+vec3i(1));
    for(var e=0;e<27&&ok;e++){let m=l+vec3i(e%3,(e/3)%3,e/9);if((pbSigns[u32(m.x+8*(m.y+8*m.z))]&PRESENT_C_NATIVE)==0u){ok=false;}}
    pbEligible[i]=select(0u,1u,ok);
  }
  workgroupBarrier();
  let K=K0+vec3i(local);var listed=false;var wall=false;var coarseBit=0u;var coarseMask=0u;
  if(all(K<NB_PV)){
    let s0=vec3i(local)+vec3i(2);
    var c=pbSigns[u32(s0.x+8*(s0.y+8*s0.z))]&3u;
    for(var k=0;k<27;k++){
      let o=vec3i(k%3,(k/3)%3,k/9)-vec3i(1);let N=K+o;
      if(all(o==vec3i(0))||any(N<vec3i(0))||any(N>=NB_PV)){continue;}
      var a=0;if(o.x==0){a=1;if(o.y==0){a=2;}}
      // The neighbour's layer facing K: its high layer below K on axis a, its low layer above.
      let face=u32(2*a+select(0,1,o[a]<0));let m=s0+o;
      c|=(pbSigns[u32(m.x+8*(m.y+8*m.z))]>>(2u+2u*face))&3u;
    }
    // The halo planes among lattice points 8K .. 8K + 8 (value 0, below 0.5).
    let hi=8*K+vec3i(8)>=NB_PRESENT_CELLS+vec3i(1);
    if(K.x==0||K.z==0||any(hi)){c|=2u;}
    listed=c==3u;
    // A listed block on an x or z halo plane holds the water's wall caps (webgpu-water-pipeline.ts, extractCapMain).
    wall=listed&&(K.x==0||K.z==0||hi.x||hi.z);
    if(listed){
      // The water's 4h cubes (webgpu-water-pipeline.ts, surface LOD): block N is coarse when N and its 26 neighbours
      // are C-native (no F slot, all 4h-owned, no solid tile about them; presentVertices), N off the halo planes and
      // the floor (pbEligible; past the cover counts as C-native, as N's own test is in the cover). The key's bit 30 is
      // K's; the mask a bit for each of the 27 about K (offset d + 1, x fastest).
      for(var d=0;d<27;d++){
        let m=vec3i(local)+vec3i(d%3,(d/3)%3,d/9);
        if(pbEligible[u32(m.x+6*(m.y+6*m.z))]!=0u){coarseMask|=1u<<u32(d);}
      }
      // A coarse block with a face or edge neighbour short of coarse holds transition cubes, whose h faces and split
      // edges read presented vertices at h (the reach read, presentReach): bit 31 (PRESENT_TRANSITION).
      if((coarseMask&(1u<<13u))!=0u){coarseBit=PRESENT_C_NATIVE|select(0u,PRESENT_TRANSITION,(coarseMask&PRESENT_FACE_EDGE)!=PRESENT_FACE_EDGE);}
    }
  }
  var slot=0u;var coarseSlot=0u;var wallSlot=0u;
  if(listed){slot=atomicAdd(&pbCount,1u);}
  if(wall){wallSlot=atomicAdd(&pbWallCount,1u);}
  if(coarseBit!=0u){coarseSlot=atomicAdd(&pbCoarseCount,1u);}
  workgroupBarrier();
  if(lid==0u){
    let n=atomicLoad(&pbCount);var base=0u;
    if(n>0u){
      base=atomicAdd(&blocks[3],n);let end=base+n;
      atomicMax(&blocks[0],8u*min(end,SB_FOLD));atomicMax(&blocks[1],(end-1u)/SB_FOLD+1u);
    }
    pbBase=base;
    // The coarse list's dispatch: a 64-lane workgroup for eight coarse blocks (an octant a lane), rows of SB_FOLD.
    let m=atomicLoad(&pbCoarseCount);var coarseBase=0u;
    if(m>0u){
      coarseBase=atomicAdd(&blocks[SB_COARSE+3u],m);let groups=(coarseBase+m+7u)/8u;
      atomicMax(&blocks[SB_COARSE],min(groups,SB_FOLD));atomicMax(&blocks[SB_COARSE+1u],(groups-1u)/SB_FOLD+1u);
    }
    pbCoarseBase=coarseBase;
    // The wall list's dispatch: the keys' (eight workgroups a block).
    let w=atomicLoad(&pbWallCount);var wallBase=0u;
    if(w>0u){
      wallBase=atomicAdd(&blocks[SB_WALL+3u],w);let end=wallBase+w;
      atomicMax(&blocks[SB_WALL],8u*min(end,SB_FOLD));atomicMax(&blocks[SB_WALL+1u],(end-1u)/SB_FOLD+1u);
    }
    pbWallBase=wallBase;
  }
  workgroupBarrier();
  if(listed){
    atomicStore(&blocks[${SURFACE_BLOCK_HEADER_WORDS}u+pbBase+slot],u32(K.x)|(u32(K.y)<<10u)|(u32(K.z)<<20u)|coarseBit);
  }
  if(coarseBit!=0u){
    let at=SB_COARSE+${SURFACE_BLOCK_HEADER_WORDS}u+2u*(pbCoarseBase+coarseSlot);
    atomicStore(&blocks[at],u32(K.x)|(u32(K.y)<<10u)|(u32(K.z)<<20u));atomicStore(&blocks[at+1u],coarseMask);
  }
  if(wall){atomicStore(&blocks[SB_WALL+${SURFACE_BLOCK_HEADER_WORDS}u+pbWallBase+wallSlot],u32(K.x)|(u32(K.y)<<10u)|(u32(K.z)<<20u));}
}`;

/**
 * presentReach (brick-present-phi.wgsl.ts, reach): after presentBlocks, eight workgroups a listed surface block K (the
 * blocks' own indirect arguments), octant o taking the bricks N = K + offset i of the 27 with i = o mod 8. A C brick N
 * becomes a BLOCK (a slot from the ring, the table word swapped in), its 512 values brickPhiC's (the C kind's value,
 * bit for bit); a BLOCK is marked REACH. The water's reads (the cubes of K and their normal stencils and contact
 * refines, vertices 8K - 3 .. 8K + 12) then meet FAR, F and BLOCK words alone.
 */
const WGSL_REACH = (L: BrickLayout, cells: readonly number[], blockCap: number) => /* wgsl */`
${brickAbiWGSL(L, { set: { name: "nbSet", atomic: true }, dir: { name: "dir", atomic: false } })}
struct PresentParams { far_m:f32, h_m:f32, ringStart:u32, pad1:f32 }
@group(0) @binding(0) var<uniform> params:PresentParams;
@group(0) @binding(1) var<storage,read_write> nbSet:array<atomic<u32>>;
@group(0) @binding(2) var<storage,read> dir:array<u32>;
@group(0) @binding(3) var<storage,read> phi:array<u32>;
@group(0) @binding(4) var<uniform> reachParams:array<vec4u,${BRICK_PHI_PARAM_WORDS / 4}>;
@group(0) @binding(5) var<storage,read> surfaceBlocks:array<u32>;
@group(0) @binding(6) var<storage,read_write> phiStore:array<atomic<u32>>;
@group(0) @binding(7) var<storage,read_write> phiRing:array<atomic<u32>>;
${brickPhiWGSL({ dir: "dir", pool: "phi", params: "reachParams", coarse: true })}
const NB_PV:vec3i=vec3i(${coverVertices(cells).join(",")});
const PR_CAP:u32=${blockCap}u;
const PR_TABLE:u32=${BRICK_PHI_PARAM_WORDS}u;
const PR_BLOCKS:u32=${phiBlockBase(cells)}u;
const PR_REACH:u32=${BRICK_PHI_REACH}u;
const PRESENT_C_NATIVE:u32=0x40000000u;
const PRESENT_TRANSITION:u32=${PRESENT_TRANSITION}u;
const PR_NONE:u32=0xffffffffu;
const PR_CLAIM:u32=${(BRICK_PHI_KIND.BLOCK << 30 | BRICK_PHI_REACH | BRICK_PHI_SLOT_MASK) >>> 0}u;
var<workgroup> reachBlock:vec4i;
var<workgroup> reachSlot:u32;
@compute @workgroup_size(64) fn presentReach(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  if(lid==0u){
    let entry=wid.y*${SURFACE_BLOCK_FOLD}u+(wid.x>>3u);var g=vec4i(0);
    if(entry<surfaceBlocks[3]){
      // Under the surface LOD a coarse block reads the C field, not the presented vertices: no reach, unless it holds
      // transition cubes (PRESENT_TRANSITION), whose h faces and split edges read the vertices about it at h.
      let key=surfaceBlocks[${SURFACE_BLOCK_HEADER_WORDS}u+entry];
      if(!(params.pad1>0.5&&(key&(PRESENT_C_NATIVE|PRESENT_TRANSITION))==PRESENT_C_NATIVE)){g=vec4i(i32(key&1023u),i32((key>>10u)&1023u),i32((key>>20u)&1023u),1);}
    }
    reachBlock=g;
  }
  let K=workgroupUniformLoad(&reachBlock);
  if(K.w==0){return;}
  for(var i=wid.x&7u;i<27u;i+=8u){
    let N=K.xyz+vec3i(i32(i%3u),i32((i/3u)%3u),i32(i/9u))-vec3i(1);
    if(lid==0u){
      var won=PR_NONE;
      if(all(N>=vec3i(0))&&all(N<NB_PV)){
        let t=PR_TABLE+u32(N.x+NB_PV.x*(N.y+NB_PV.y*N.z));
        var old=atomicLoad(&phiStore[t]);
        loop{
          let kind=old>>30u;
          if(kind==${BRICK_PHI_KIND.BLOCK}u){if((old&PR_REACH)==0u){atomicOr(&phiStore[t],PR_REACH);}break;}
          if(kind!=${BRICK_PHI_KIND.C}u){break;}
          // Claim the word first (a block word, its slot the mask: the workgroups about N then see a block), then take a
          // slot: one pop per promoted brick.
          let r=atomicCompareExchangeWeak(&phiStore[t],old,PR_CLAIM);
          if(!r.exchanged){old=r.old_value;continue;}
          let k=atomicAdd(&phiRing[0],1u);let start=params.ringStart;
          if(k<start){
            won=atomicLoad(&phiRing[4u+k%(2u*PR_CAP)]);atomicMax(&phiRing[3],PR_CAP-(start-k-1u));
            atomicStore(&phiStore[t],${BRICK_PHI_KIND.BLOCK << 30 >>> 0}u|PR_REACH|won);
          }else{
            atomicStore(&phiStore[t],old);atomicAdd(&phiRing[2],1u);
            atomicOr(&nbSet[NB_H_FAIL],${FAIL.PRESENT}u);atomicStore(&nbSet[NB_H_FAIL_INFO],u32(N.x)|(u32(N.y)<<10u)|(u32(N.z)<<20u));
          }
          break;
        }
      }
      reachSlot=won;
    }
    let slot=workgroupUniformLoad(&reachSlot);
    if(slot!=PR_NONE){
      let far=bitcast<f32>(bpU(0u));let top=vec3i(bpU3(8u));
      for(var j=0u;j<8u;j++){
        let l=lid+64u*j;let v=8*N+vec3i(i32(l&7u),i32((l>>3u)&7u),i32(l>>6u));
        var p=far;if(all(v<=top)){p=brickPhiC(v);}
        atomicStore(&phiStore[PR_BLOCKS+512u*slot+l],bitcast<u32>(p));
      }
    }
  }
}`;

/** The list-mode bindings past the shared six: presentVertices reads the vertex list and clears its stamps. */
const LIST_VERTICES = /* wgsl */`
@group(0) @binding(8) var<storage,read> listV:array<u32>;
@group(0) @binding(9) var<storage,read_write> stamps:array<atomic<u32>>;
var<workgroup> presentBrick:vec4i;`;

const WGSL_VERTICES = (L: BrickLayout, cells: readonly number[], directF: boolean, smooth: boolean, list: boolean, blockCap: number) => COMMON(L, cells).replace("var<storage,read> nbSet", "var<storage,read_write> nbSet") + brickOwnerWGSL({ phi: "phi", vel: "vel", box: boxWGSL(L) }) + (list ? LIST_VERTICES : "") + /* wgsl */`
${list ? "" : "@group(0) @binding(6) var vertexPhi:texture_storage_3d<r32float,write>;\n"}@group(0) @binding(7) var<storage,read_write> signs:array<u32>;
// The sparse presentation (brick-present-phi.wgsl.ts): a table word a vertex brick, the h block pool, and its free
// ring (head, tail, misses, the peak in use, then 2 cap slots; pops this copy take only slots pushed before it, at
// most the tail it started with, ringStart).
@group(0) @binding(10) var<storage,read_write> phiStore:array<u32>;
@group(0) @binding(12) var<storage,read_write> phiRing:array<atomic<u32>>;
const PR_CAP:u32=${blockCap}u;
const PRESENT_SKIP:f32=${PRESENT_SKIP};
const PR_TABLE:u32=${BRICK_PHI_PARAM_WORDS}u;
const PR_BLOCKS:u32=${phiBlockBase(cells)}u;
const PR_REACH:u32=${BRICK_PHI_REACH}u;
const PRESENT_C_NATIVE:u32=0x40000000u;
const PRESENT_LIVE:u32=${PRESENT_LIVE}u;
var<workgroup> presentLive:atomic<u32>;
var<workgroup> presentWalkAny:atomic<u32>;
var<workgroup> presentSkipAny:atomic<u32>;
var<workgroup> presentSkip:u32;
var<workgroup> presentWord:u32;
// Brick b's table word for this copy, its block taken from the ring or returned to it. A brick reads the pools as they
// stand where it can (brick-present-phi.wgsl.ts): F where an F slot holds it, C where it is staged (a lattice brick no
// F slot holds); a brick near the surface (the coarse blend), on the vertex-row shell (b at NB_PC on an axis: its
// state can skip a later copy with stale words) or under the general walk keeps its values in a block, and so does a
// C brick this copy walked (walked) whose block presentReach marked last copy (REACH: still in the water's reach).
fn presentPlace(b:vec3i,live:bool,surface:bool,fs:u32,walked:bool)->u32{
  let i=PR_TABLE+presentVIndex(b);let old=phiStore[i];let had=(old>>30u)==${BRICK_PHI_KIND.BLOCK}u;
  var w=0u;
  if(live){
    if(surface||any(b>=NB_PC)||${directF && list ? "false" : "fs==NB_NONE"}){w=${BRICK_PHI_KIND.BLOCK << 30 >>> 0}u;}
    else if(fs!=NB_NONE){w=${BRICK_PHI_KIND.F << 30 >>> 0}u;}
    else if(walked&&had&&(old&PR_REACH)!=0u){w=${BRICK_PHI_KIND.BLOCK << 30 >>> 0}u;}
    else{w=${BRICK_PHI_KIND.C << 30 >>> 0}u;}
  }
  // A walked FAR or C brick says so (presentDiffC's far-to-far marks reach it).
  if(walked&&(w>>30u)<=${BRICK_PHI_KIND.C}u){w|=${PRESENT_WALKED}u;}
  if((w>>30u)==${BRICK_PHI_KIND.BLOCK}u){
    if(had){w=old&~PR_REACH;}
    else{
      let k=atomicAdd(&phiRing[0],1u);let start=params.ringStart;
      if(k<start){w|=atomicLoad(&phiRing[4u+k%(2u*PR_CAP)]);atomicMax(&phiRing[3],PR_CAP-(start-k-1u));}
      else{w=0u;atomicAdd(&phiRing[2],1u);nbSet[NB_H_FAIL]|=${FAIL.PRESENT}u;nbSet[NB_H_FAIL_INFO]=u32(b.x)|(u32(b.y)<<10u)|(u32(b.z)<<20u);}
    }
  }else if(had){let j=atomicAdd(&phiRing[1],1u);atomicStore(&phiRing[4u+j%(2u*PR_CAP)],old&${BRICK_PHI_SLOT_MASK}u);}
  phiStore[i]=w;
  return w;
}
var<workgroup> presentState:u32;
var<workgroup> presentSignsAny:atomic<u32>;
var<workgroup> presentSolidNear:atomic<u32>;
var<workgroup> presentSlot:u32;
// Catmull-Rom weights of the four taps about a cell at fraction t.
fn presentCR(t:f32)->vec4f{let t2=t*t;let t3=t2*t;return 0.5*vec4f(-t3+2.0*t2-t,3.0*t3-5.0*t2+2.0,-3.0*t3+4.0*t2+t,t3-t2);}
// The brick's tile-corner values (the authority's nbVertexPhi(4T), h units) for T in 2b - 1 .. 2b + 3 (the cubic's taps
// about the brick's tiles 2b .. 2b + 1),
// clamped to the lattice's corners, and its tiles' coarse bits (resident and 4h-owned, bit
// x + 4 (y + 4 z) of t - (2b - 1)) for t in 2b - 1 .. 2b + 2 (the tiles about each vertex's own).
var<workgroup> presentCorner:array<f32,125>;
var<workgroup> presentSurfaceAny:atomic<u32>;
var<workgroup> presentSurface:u32;
var<workgroup> presentCoarseAny:array<atomic<u32>,2>;
var<workgroup> presentCoarse:vec2u;
fn presentCornerAt(T:vec3i,b:vec3i)->f32{let i=T-(2*b-vec3i(1));return presentCorner[i.x+5*(i.y+5*i.z)];}
// The coarse surface at the brick's vertices (presentCubicStage): the tricubic Catmull-Rom of
// the tile corners about each vertex's tile (v >> 2, at fraction (v & 3) / 4: on a tile face the next tile's cubic
// at 0 is this one's at 1), evaluated an axis at a time: presentAxisX (8 vertex columns by 5 x 5 corner rows),
// presentAxisY (8 x 8 by 5), then presentAxisX again (the brick's 8^3 vertices). It takes the corner values, reproduces a plane and has a continuous slope
// across tile faces. presentVertex limits it to the tile's eight corners, so a far-air tap (an absent page's 16)
// cannot ripple the surface.
var<workgroup> presentAxisX:array<f32,512>;
var<workgroup> presentAxisY:array<f32,320>;
fn presentCubicStage(lid:u32){
  for(var i=lid;i<200u;i+=64u){
    let x=i%8u;let r=i/8u;let w=presentCR(f32(x&3u)/4.0);let c=(x>>2u)+5u*r;
    presentAxisX[i]=w.x*presentCorner[c]+w.y*presentCorner[c+1u]+w.z*presentCorner[c+2u]+w.w*presentCorner[c+3u];
  }
  workgroupBarrier();
  for(var i=lid;i<320u;i+=64u){
    let x=i%8u;let y=(i/8u)%8u;let z=i/64u;let w=presentCR(f32(y&3u)/4.0);let c=x+8u*((y>>2u)+5u*z);
    presentAxisY[i]=w.x*presentAxisX[c]+w.y*presentAxisX[c+8u]+w.z*presentAxisX[c+16u]+w.w*presentAxisX[c+24u];
  }
  workgroupBarrier();
  for(var i=lid;i<512u;i+=64u){
    let z=i/64u;let w=presentCR(f32(z&3u)/4.0);let c=(i%64u)+64u*(z>>2u);
    presentAxisX[i]=w.x*presentAxisY[c]+w.y*presentAxisY[c+64u]+w.z*presentAxisY[c+128u]+w.w*presentAxisY[c+192u];
  }
  workgroupBarrier();
}
fn presentCubic(v:vec3i,b:vec3i)->f32{
  let l=vec3u(v-8*b);let sum=presentAxisX[l.x+8u*(l.y+8u*l.z)];
  let t=v>>vec3u(2u);var lo=3e38;var hi=-3e38;
  for(var k=0u;k<8u;k++){let x=presentCornerAt(t+vec3i(i32(k&1u),i32((k>>1u)&1u),i32(k>>2u)),b);lo=min(lo,x);hi=max(hi,x);}
  return clamp(sum,lo,hi);
}
// The presented φ at v (q: the tier authority's, nbVertexPhi; h units). The physics' 4h interpolant is trilinear, so
// a 4h surface is faceted (its slope jumps on every tile face: the long dam's calm 4h water drew a grid of creases,
// |second difference| to 0.16 cells on the faces and 0 inside, 2026-11-23), and an h patch in 4h water steps by its
// detail one cell inside its boundary, where F's own surface meets the 4h interpolant its faces hold (0.1-0.3 cells).
// Near the surface (|φ| under a tile) v shows the coarse surface (presentCubic) blended into q by the distance d from
// v to the nearest 4h-owned tile (presentCoarse; smoothstep over a tile): at a 4h-owned vertex (an incident tile is
// 4h-owned, d = 0) the coarse surface, at an h vertex a tile or more from one F's φ, and between the two tiers meet
// with matching value and slope. A tile corner shows q either way (the cubic takes the corner values, and q is the
// corner's authority word, F's where F owns it), so nbVertexCoarse's fine-corner rule needs no test here. The physics
// is untouched: this is the drawn surface alone.
fn presentVertex(v:vec3i,q:f32,b:vec3i,mask:vec2u)->f32{
  if(abs(q)>=4.0){return q;}
  var d=4.0;let own=v>>vec3u(2u);
  // v in a 4h-owned tile (its own, or every tile about the brick 4h-owned): the coarse surface, no scan.
  let o=vec3u(own-(2*b-vec3i(1)));let ob=o.x+4u*(o.y+4u*o.z);
  if(all(mask==vec2u(0xffffffffu))||((mask[ob>>5u]>>(ob&31u))&1u)!=0u){return presentCubic(v,b);}
  for(var k=0u;k<27u;k++){
    let n=own+vec3i(i32(k%3u),i32((k/3u)%3u),i32(k/9u))-vec3i(1);let i=n-(2*b-vec3i(1));
    if(any(i<vec3i(0))||any(i>vec3i(3))){continue;}
    let bit=u32(i.x+4*(i.y+4*i.z));if(((mask[bit>>5u]>>(bit&31u))&1u)==0u){continue;}
    let gap=max(max(4*n-v,v-4*n-vec3i(4)),vec3i(0));d=min(d,length(vec3f(gap)));if(d==0.0){break;}
  }
  if(d>=4.0){return q;}
  // The blend hides the h/4h seam; it never moves F's surface: where the cubic and F's φ disagree in sign, F's φ.
  let c=presentCubic(v,b);
  if((c<0.0)!=(q<0.0)){return q;}
  return mix(c,q,smoothstep(0.0,4.0,d));
}
${directF && list ? `// nbVertexPhi at a vertex of a brick b no F slot holds (not an edge brick), its walk's inputs staged (presentStage, a lane each): the
// candidate bits of tiles 2b - 1 .. 2b + 2 (nbVertexRead4's test: in the lattice, a resident page's, 4h-owned) and the
// C corners there (nbCVertex). With no F slot at b, nbVertexCoarse is nbVertexRead4 (its F-corner rule needs b's slot)
// and no candidate leaves nbFVertex's air; the interpolant is nbVertexPhi's expression term for term, so the value is
// its bits (brick-present.test.ts).
${STAGE_WGSL}fn presentStaged(v:vec3i,b:vec3i)->f32{
  let tA=v>>vec3u(2u);let inside=(v-4*tA)!=vec3i(0);var T=vec3i(-1);
  for(var k=0u;k<8u;k++){
    let corner=vec3u(k&1u,(k>>1u)&1u,k>>2u);
    if(any(inside&(corner==vec3u(0u)))){continue;}
    let t=tA+vec3i(corner)-vec3i(1);
    if(presentCand[presentStagedIndex(t,b)]!=0u){T=t;break;}
  }
  if(T.x<0){return NB_PHI_AIR_C;}
  let o=4*T;let t=vec3f(v-o)/4.0;var values:array<f32,8>;
  for(var k=0u;k<8u;k++){
    let corner=vec3u(k&1u,(k>>1u)&1u,k>>2u);let w=select(vec3f(1)-t,t,corner!=vec3u(0));let weight=w.x*w.y*w.z;
    if(weight>0.0){values[k]=weight*presentCornerC[presentStagedIndex(T+vec3i(corner),b)];}
  }
  return ((values[0]+values[5])+(values[1]+values[4]))+((values[2]+values[7])+(values[3]+values[6]));
}
` : ""}@compute @workgroup_size(64) fn presentVertices(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
${list ? `  // The vertex list's brick; its stamp cleared.
  if(lid==0u){
    let g=nbGroup(wid);var o=vec4i(0);
    if(g<listV[3]){let c=nbKeyCoord(listV[4u+g]);o=vec4i(c,1);atomicStore(&stamps[presentVIndex(c)],0u);}
    presentBrick=o;
  }
  let pb=workgroupUniformLoad(&presentBrick);if(pb.w==0){return;}
  let b=pb.xyz;let edge=any(b>=NB_PRESENT_BRICKS);
` : `  let b=vec3i(wid);let edge=any(b>=NB_PRESENT_BRICKS);
`}  // The extra layer past the upper faces holds only the vertex row N: always written (a 2D shell of workgroups).
  ${list ? "let nearBit=presentNearLanes(b,lid);" : ""}
  if(lid==0u){
    let nearB=${list ? "nearBit" : "select(0u,1u,presentNear(b))"};
    presentState=select(nearB|select(0u,2u,shown[presentIndex(b)]!=0u),1u,edge);
    // A brick of presented cells is shown while it is near a held one (its vertices written; any other brick's are far).
    if(!edge&&all(b<NB_PC)){shown[presentIndex(b)]=nearB;}
    // ${directF ? "A brick an F slot holds reads its PHI words: each is nbVertexPhi's value, the owned vertices F's own and the others lResolve's (the step's last PHI writer before it is lcPublish, and lResolve follows; brick-fluid-stages.ts)." : "Every vertex through nbVertexPhi."}
    presentSlot=NB_NONE;atomicStore(&presentSignsAny,0u);atomicStore(&presentLive,0u);atomicStore(&presentSkipAny,0u);atomicStore(&presentWalkAny,0u);${smooth ? "atomicStore(&presentSurfaceAny,0u);atomicStore(&presentCoarseAny[0],0u);atomicStore(&presentCoarseAny[1],0u);" : ""}${directF ? "if(!edge){let s=nbFSlotOfBrick(b);if(s<NB_SEAM){presentSlot=s;}}" : ""}
  }
  let state=workgroupUniformLoad(&presentState);let held=(state&1u)!=0u;let fs=workgroupUniformLoad(&presentSlot);
  if(state==0u){return;}
  // Each lane's eight vertices' authority φ (h units; PHI_AIR_C where nothing holds one). The coarse surface's taps are
  // staged only in a brick with a vertex near the surface, so a buried or dry brick costs the plain copy.
${directF && list ? `  // A lattice brick no F slot holds: nbVertexPhi's walk with its inputs staged a lane each (presentStaged). An edge
  // brick (the vertex row past the presented cells; inside the lattice where the box is padded, so an F slot may hold
  // it, and its vertices take nbVertexCoarse's F-corner rule) walks.
  let staged=held&&fs==NB_NONE&&!edge;
${smooth ? `  // The surface LOD (params.pad1, every consumer's contour LOD-on: BrickPresentation.claimLod): a brick no listed h
  // block reads is not walked. The h blocks are the listed blocks short of coarse (presentBlocks: a coarse block's
  // 125 bricks about it are C-native, and it is off the halo planes and the floor), and they read the bricks within
  // one block of them (their cubes, normal stencils and contact refines, vertices 8K - 3 .. 8K + 12; the transition
  // cubes' h faces). So b is walked when a brick within three of it is not C-native (presentNative's bit, written
  // this copy for every listed brick before this pass) or a block within one of it is on the halo planes or floor.
  let lodOn=params.pad1>0.5;
  if(lodOn){
    for(var i=lid;i<343u;i+=64u){
      let N=b+vec3i(i32(i%7u),i32((i/7u)%7u),i32(i/49u))-vec3i(3);
      if(all(N>=vec3i(0))&&all(N<NB_PV)&&(signs[presentVIndex(N)]&PRESENT_C_NATIVE)==0u){atomicOr(&presentWalkAny,1u);}
    }
    if(lid<27u){
      let N=b+vec3i(i32(lid%3u),i32((lid/3u)%3u),i32(lid/9u))-vec3i(1);
      if(any(N<=vec3i(0))||any(N>=NB_PV)||any(8*N+vec3i(8)>=NB_PRESENT_CELLS+vec3i(1))){atomicOr(&presentWalkAny,1u);}
    }
  }
  if(workgroupUniformLoad(&presentWalkAny)==0u&&lodOn){
    // Its signs are presentNative's (the C classes), its table word C or FAR (the coarse surface reads the C field).
    if(lid==0u){presentPlace(b,(signs[presentVIndex(b)]&PRESENT_LIVE)!=0u,false,fs,false);}
    return;
  }
` : ""}  if(staged){presentStage(b,lid);}
  workgroupBarrier();
  // A staged brick whose vertices' walk can only reach C corners at or past +-PRESENT_SKIP (each vertex's q a convex
  // blend of its candidate tile's corners, or C air with no candidate) holds no vertex near the surface: its table word
  // is C (FAR with no candidate tile about it) and brickPhiAt evaluates its vertices on demand, so the brick skips the
  // vertex walk, its signs those of its class. A lane a staged corner: used when a candidate tile among 2b - 1 .. 2b + 1
  // touches it; bits 1 / 2 a used corner short of + / - PRESENT_SKIP, 4 one of the brick's own tiles no candidate (a
  // vertex there could read C air), 8 a candidate tile.
  if(staged){
    let ci=vec3i(i32(lid&3u),i32((lid>>2u)&3u),i32(lid>>4u));var used=false;
    for(var k=0u;k<8u;k++){
      let ti=ci-vec3i(i32(k&1u),i32((k>>1u)&1u),i32(k>>2u));
      if(all(ti>=vec3i(0))&&all(ti<=vec3i(2))&&presentCand[u32(ti.x+4*(ti.y+4*ti.z))]!=0u){used=true;}
    }
    let c=presentCornerC[lid];var f=0u;
    if(used&&!(c>=PRESENT_SKIP)){f|=1u;}
    if(used&&!(c<=-PRESENT_SKIP)){f|=2u;}
    if(all(ci>=vec3i(1))&&all(ci<=vec3i(2))&&presentCand[lid]==0u){f|=4u;}
    if(all(ci<=vec3i(2))&&presentCand[lid]!=0u){f|=8u;}
    if(f!=0u){atomicOr(&presentSkipAny,f);}
  }
  workgroupBarrier();
  if(lid==0u){
    let f=atomicLoad(&presentSkipAny);
    presentSkip=select(select(0u,2u,(f&6u)==0u),1u,(f&1u)==0u)|select(0u,4u,(f&8u)!=0u);
    // A REACH block is walked: its values stay a block (presentPlace).
    if(!staged||any(b>=NB_PC)||(phiStore[PR_TABLE+presentVIndex(b)]&PR_REACH)!=0u){presentSkip=0u;}
  }
  let skip=workgroupUniformLoad(&presentSkip);
  if((skip&3u)!=0u){
    if(lid==0u){presentPlace(b,(skip&3u)==2u||(skip&4u)!=0u,false,fs,false);}
    let p=select(params.h_m,-params.h_m,(skip&3u)==2u);var bits=0u;
    for(var j=0u;j<8u;j++){let v=8*b+nbLocalCoord(lid+64u*j);if(all(v<=NB_PRESENT_CELLS)){bits|=presentSignBits(p,v-8*b);}}
    atomicOr(&presentSignsAny,bits);
    workgroupBarrier();
    if(lid==0u){
      let i=presentVIndex(b);var cn=PRESENT_C_NATIVE;${smooth ? "if(params.pad1>0.5){cn=signs[i]&PRESENT_C_NATIVE;}" : ""}
      signs[i]=atomicLoad(&presentSignsAny)|cn|select(0u,PRESENT_LIVE,(skip&3u)==2u||(skip&4u)!=0u);
    }
    return;
  }
` : ""}  var qs:array<f32,8>;var near=false;var live=false;
  for(var j=0u;j<8u;j++){
    let v=8*b+nbLocalCoord(lid+64u*j);var q=NB_PHI_AIR_C;
    if(held&&all(v<=NB_PRESENT_CELLS)){if(fs!=NB_NONE){q=bitcast<f32>(phi[NB_PHI_F_PHI+NB_STRIDE*fs+nbLocal(v)]);}else{${directF && list ? "if(staged){q=presentStaged(v,b);}else{q=nbVertexPhi(v);}" : "q=nbVertexPhi(v);"}}}
    qs[j]=q;near=near||abs(q)<4.0;live=live||q<NB_PHI_AIR_C;
  }
  if(live){atomicOr(&presentLive,1u);}
${smooth ? `  // The brick's tiles' coarse bits first; the corners and the cubic only where a 4h tile lies about it (an h region's
  // inner bricks present F's φ as it is).
  if(near){atomicOr(&presentSurfaceAny,1u);}
  workgroupBarrier();
  if(lid==0u){presentSurface=atomicLoad(&presentSurfaceAny);}
  if(workgroupUniformLoad(&presentSurface)!=0u){
    let t=2*b-vec3i(1)+vec3i(i32(lid&3u),i32((lid>>2u)&3u),i32(lid>>4u));
    let coarse=select(0u,1u,nbTileInLattice(t)&&nbCSlotOfPage(t>>vec3u(3u))!=NB_NONE&&!nbTileOwnerH(t));
    if(coarse!=0u){atomicOr(&presentSurfaceAny,2u);atomicOr(&presentCoarseAny[lid>>5u],1u<<(lid&31u));}
  }
  workgroupBarrier();
  if(lid==0u){presentSurface=atomicLoad(&presentSurfaceAny);presentCoarse=vec2u(atomicLoad(&presentCoarseAny[0]),atomicLoad(&presentCoarseAny[1]));}
  let mask=workgroupUniformLoad(&presentCoarse);
  let surface=workgroupUniformLoad(&presentSurface)==3u;
  let nearB=(workgroupUniformLoad(&presentSurface)&1u)!=0u;
  if(surface){
    // The authority, not the C word: no C kernel writes a corner only h tiles touch (levelset-coarse.wgsl.ts: such a
    // vertex is F's and never read as C), so its C word is stale. The cubic's taps and its clamp reach such corners in an
    // h tile beside a 4h one and a tile past the seam in the 4h tile: the calm figure-7 pour at 12.5 s drew a ring
    // there, 1-cell rms Laplacian 0.4-0.5 h against the authority's 0.1-0.25 (A2, 2026-11-27). Where a 4h tile reads
    // the corner nbVertexPhi is its C word (C-owned, or F's copy, lcMirror), bit for bit.
    for(var i=lid;i<125u;i+=64u){let T=2*b-vec3i(1)+vec3i(i32(i%5u),i32((i/5u)%5u),i32(i/25u));presentCorner[i]=nbVertexPhi(4*clamp(T,vec3i(0),NB_LATTICE>>vec3u(2u)));}
    workgroupBarrier();
    presentCubicStage(lid);
  }
` : ""}  workgroupBarrier();
  if(lid==0u){presentWord=presentPlace(b,atomicLoad(&presentLive)!=0u,${smooth ? "surface" : "false"},fs,true);}
  let word=workgroupUniformLoad(&presentWord);let block=PR_BLOCKS+512u*(word&${BRICK_PHI_SLOT_MASK}u);let blocked=(word>>30u)==${BRICK_PHI_KIND.BLOCK}u;
  var bits=0u;
  for(var j=0u;j<8u;j++){
    let v=8*b+nbLocalCoord(lid+64u*j);
    if(any(v>NB_PRESENT_CELLS)){continue;}
    let q=qs[j];var p=params.far_m;
    if(q<NB_PHI_AIR_C){p=${smooth ? "select(q,presentVertex(v,q,b,mask),surface)" : "q"}*params.h_m;}
    ${list ? "" : "textureStore(vertexPhi,v,vec4f(p,0.0,0.0,0.0));"}
    if(blocked){phiStore[block+nbLocal(v)]=bitcast<u32>(p);}
    bits|=presentSignBits(p,v-8*b);
  }
  atomicOr(&presentSignsAny,bits);
  ${smooth ? `// A coarse cube reads the C lattice linearly: a closed or inexact 4h tile in or about the brick (its 4^3 tiles from
  // 2b - 1) keeps it h (a solid's face is sharp at h).
  ${L.staticTiles ? `{let t=2*b-vec3i(1)+vec3i(i32(lid&3u),i32((lid>>2u)&3u),i32(lid>>4u));if(all(t>=vec3i(0))&&all(t<NB_TILES)&&(nbTileClosed(t)||nbTileInexact(t))){atomicOr(&presentSolidNear,1u);}}` : ""}` : ""}
  workgroupBarrier();
  // 3D go/no-go: the brick is C-native (no F slot, not an edge brick, and a near brick's tiles about it all 4h-owned).
  let cn=${smooth ? "fs==NB_NONE&&!edge&&(!nearB||all(mask==vec2u(0xffffffffu)))&&atomicLoad(&presentSolidNear)==0u" : "false"};
  if(lid==0u){
    let i=presentVIndex(b);var c=select(0u,PRESENT_C_NATIVE,cn);${smooth && directF && list ? "if(params.pad1>0.5){c=signs[i]&PRESENT_C_NATIVE;}" : ""}
    signs[i]=atomicLoad(&presentSignsAny)|c|select(0u,PRESENT_LIVE,atomicLoad(&presentLive)!=0u);
  }
}`;

/**
 * presentNative (the surface LOD, list copy): a workgroup a listed brick, before presentVertices. Its C-native bit
 * (PRESENT_C_NATIVE) decides which bricks presentVertices walks, so it is written for every listed brick first:
 * no F slot, not an edge brick, inside the presented cells, no closed or inexact tile about it, and either every
 * tile about it 4h-owned or its corners all past +-PRESENT_SKIP on one side (the skip path's test). That implies
 * the walk's C-native bit (a skip-path brick holds no vertex near the surface). Its signs word takes the classes of
 * its used C corners (a vertex's value a convex blend of one candidate tile's corners): a superset of the C field's
 * signs, the brick and its face layers, and LIVE where a candidate tile touches it. A walk overwrites them. A brick
 * whose bit flips changes the walk of the bricks within three of it: they join the list (presentVertices reads its
 * count after this pass; this pass is dispatched from a copy of the list's header, so it covers the diff's bricks).
 */
const WGSL_NATIVE = (L: BrickLayout, cells: readonly number[]) => COMMON(L, cells) + brickOwnerWGSL({ phi: "phi", vel: "vel", box: boxWGSL(L) }) + /* wgsl */`
@group(0) @binding(7) var<storage,read_write> signs:array<u32>;
@group(0) @binding(8) var<storage,read_write> listV:array<atomic<u32>>;
@group(0) @binding(9) var<storage,read_write> stamps:array<atomic<u32>>;
@group(0) @binding(11) var<storage,read> nativeArgs:array<u32>;
const PRESENT_SKIP:f32=${PRESENT_SKIP};
const PRESENT_C_NATIVE:u32=0x40000000u;
const PRESENT_LIVE:u32=${PRESENT_LIVE}u;
const PRESENT_SIGNS_FAR:u32=${PRESENT_SIGNS_FAR}u;
${APPEND("presentAppendV", "listV")}
${STAGE_WGSL}
var<workgroup> pnBrick:vec4i;
var<workgroup> pnState:u32;
var<workgroup> pnSlot:u32;
var<workgroup> pnFlip:u32;
var<workgroup> pnFlags:atomic<u32>;
var<workgroup> pnBits:atomic<u32>;
var<workgroup> pnSolid:atomic<u32>;
@compute @workgroup_size(64) fn presentNative(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  if(lid==0u){
    let g=nbGroup(wid);var o=vec4i(0);
    if(g<nativeArgs[3]){o=vec4i(nbKeyCoord(atomicLoad(&listV[4u+g])),1);}
    pnBrick=o;
  }
  let pb=workgroupUniformLoad(&pnBrick);if(pb.w==0){return;}
  let b=pb.xyz;let edge=any(b>=NB_PRESENT_BRICKS);
  // presentVertices' state, as it will read it (shown is the last copy's until presentVertices writes it).
  let nearBit=presentNearLanes(b,lid);
  if(lid==0u){
    pnState=select(nearBit|select(0u,2u,shown[presentIndex(b)]!=0u),1u,edge);
    var s=NB_NONE;if(!edge){let f=nbFSlotOfBrick(b);if(f<NB_SEAM){s=f;}}
    pnSlot=s;atomicStore(&pnFlags,0u);atomicStore(&pnBits,0u);atomicStore(&pnSolid,0u);
  }
  let state=workgroupUniformLoad(&pnState);let fs=workgroupUniformLoad(&pnSlot);
  if(state==0u){return;}
  let held=(state&1u)!=0u;let staged=held&&fs==NB_NONE&&!edge;
  let ci=vec3i(i32(lid&3u),i32((lid>>2u)&3u),i32(lid>>4u));
  if(staged){presentStage(b,lid);}
  ${L.staticTiles ? `{let t=2*b-vec3i(1)+ci;if(all(t>=vec3i(0))&&all(t<NB_TILES)&&(nbTileClosed(t)||nbTileInexact(t))){atomicOr(&pnSolid,1u);}}` : ""}
  workgroupBarrier();
  if(staged){
    // A lane a staged corner (presentVertices' skip flags: 1 / 2 a used corner short of + / - PRESENT_SKIP, 4 an own
    // tile no candidate, 8 a candidate tile; 16 a tile about the brick not a candidate).
    var used=false;
    for(var k=0u;k<8u;k++){
      let ti=ci-vec3i(i32(k&1u),i32((k>>1u)&1u),i32(k>>2u));
      if(all(ti>=vec3i(0))&&all(ti<=vec3i(2))&&presentCand[u32(ti.x+4*(ti.y+4*ti.z))]!=0u){used=true;}
    }
    let c=presentCornerC[lid];var f=0u;
    if(used&&!(c>=PRESENT_SKIP)){f|=1u;}
    if(used&&!(c<=-PRESENT_SKIP)){f|=2u;}
    if(all(ci>=vec3i(1))&&all(ci<=vec3i(2))&&presentCand[lid]==0u){f|=4u;}
    if(all(ci<=vec3i(2))&&presentCand[lid]!=0u){f|=8u;}
    if(presentCand[lid]==0u){f|=16u;}
    var bits=0u;
    if(used){
      // presentSignBits' classes (1 at or below 0, 2 above D + the margin, 3 between) of the corner, for the brick and
      // for the face layers whose vertices a tile with this corner can hold (low face: corners 0..2 an axis, high: 2..3).
      var k=select(0u,1u,c<=0.0)|select(0u,2u,c>${PRESENT_SIGN_MARGIN+WATER_THIN_SHEET_DILATION});
      if(c>0.0&&c<=${PRESENT_SIGN_MARGIN+WATER_THIN_SHEET_DILATION}){k=3u;}
      bits=k;
      for(var a=0;a<3;a++){
        if(ci[a]<=2){bits|=k<<(2u+4u*u32(a));}
        if(ci[a]>=2){bits|=k<<(4u+4u*u32(a));}
      }
    }
    if(f!=0u){atomicOr(&pnFlags,f);}
    if(bits!=0u){atomicOr(&pnBits,bits);}
  }
  workgroupBarrier();
  if(lid==0u){
    let i=presentVIndex(b);let old=signs[i];
    let base=fs==NB_NONE&&!edge&&all(b<NB_PC)&&atomicLoad(&pnSolid)==0u;
    var cn=false;var w=old&~(PRESENT_C_NATIVE|PRESENT_LIVE);
    if(staged){
      let f=atomicLoad(&pnFlags);
      cn=base&&((f&16u)==0u||(f&1u)==0u||(f&6u)==0u);
      // A vertex with no candidate tile reads far air (class 2 everywhere).
      w=atomicLoad(&pnBits)|select(0u,PRESENT_SIGNS_FAR,(f&4u)!=0u||(f&8u)==0u)|select(0u,PRESENT_LIVE,(f&8u)!=0u);
    }else if(!held){cn=base;w=PRESENT_SIGNS_FAR;}
    signs[i]=w|select(0u,PRESENT_C_NATIVE,cn);
    pnFlip=select(0u,1u,((old&PRESENT_C_NATIVE)!=0u)!=cn);
  }
  if(workgroupUniformLoad(&pnFlip)!=0u){
    for(var i=lid;i<343u;i+=64u){
      let N=b+vec3i(i32(i%7u),i32((i/7u)%7u),i32(i/49u))-vec3i(3);
      if(all(N>=vec3i(0))&&all(N<NB_PV)){presentAppendV(N,presentVIndex(N));}
    }
  }
}`;

/** The cell fill's parameters (brick-present-fill.wgsl.ts BrickFillParams) for a layout and its presented cells. */
export function brickFillParams(L: BrickLayout, cells: readonly number[]): Uint32Array<ArrayBuffer> {
  const w = new Uint32Array(BRICK_FILL_PARAM_WORDS), b = L.windowBits;
  w.set([cells[0]!, cells[1]!, cells[2]!, boxPadded(L) ? 1 : 0], 0);
  w.set([L.box[0]!, L.box[1]!, L.box[2]!, L.dir.flat], 4);
  w.set([4 * L.window[0]! - 1, 4 * L.window[1]! - 1, 4 * L.window[2]! - 1, b[0] + 2], 8);
  w.set([b[0] + b[1] + 4, BRICK_STRIDE, L.base("phi", "F", "FLAGS"), SEAM], 12);
  w.set([FLAG.OPEN, 0, 0, 0], 16);
  return w;
}

/** NB_BRICK_PRESENT_FULL=1: the full rewrite (a workgroup a lattice brick every frame), the list copy's reference. */
/** The sparse presentation's parameters (brick-present-phi.wgsl.ts BrickPhiParams) for a layout, its presented cells,
 * far phi and cell size. */
export function brickPhiParams(L: BrickLayout, cells: readonly number[], far_m: number, h_m: number): Uint32Array<ArrayBuffer> {
  const w = new Uint32Array(BRICK_PHI_PARAM_WORDS), f = new Float32Array(w.buffer), b = L.windowBits, pv = coverVertices(cells);
  f.set([far_m, h_m, PHI_AIR_C, L.farPhi], 0);
  w.set([pv[0]!, pv[1]!, pv[2]!, L.dir.flat], 4);
  w.set([cells[0]!, cells[1]!, cells[2]!, L.dir.page], 8);
  w.set([L.lattice[0]!, L.lattice[1]!, L.lattice[2]!, L.dir.cmask], 12);
  w.set([4 * L.window[0]! - 1, 4 * L.window[1]! - 1, 4 * L.window[2]! - 1, b[0] + 2], 16);
  w.set([b[0] + b[1] + 4, BRICK_STRIDE, L.base("phi", "F", "PHI"), SEAM], 20);
  w.set([L.window[0]! - 1, L.window[1]! - 1, L.window[2]! - 1, NONE], 24);
  w.set([b[0], b[0] + b[1], L.base("phi", "C", "PHI"), phiBlockBase(cells)], 28);
  return w;
}

/** The store's first block word: the params, then the table (a word a vertex brick), rounded to 64 words. */
export const phiBlockBase = (cells: readonly number[]) => Math.ceil((BRICK_PHI_PARAM_WORDS + coverVertices(cells).reduce((a, b) => a * b, 1)) / 64) * 64;

/**
 * The h block pool's capacity (blocks of 512 vertices, 2 KiB each): the scene's authored brickPools.present (its
 * measured peak plus headroom), else every vertex brick on a cover of at most BRICK_PRESENT_ALL_BLOCKS (256 MiB, the
 * vertex texture every copy wrote until 2026-12-01: no scene pays more than it did, and none can run out), else the
 * container's surface extent in bricks, six floor layers and four wall layers (the surface's blocks and presentReach's
 * bricks about them; the 4x and 16x lakes peak at 31.7k and 104.5k over 240 steps, 4.9 x z + 3.2 (x + z) y at 16x).
 * Only the 16x lake's cover is over the bound, and it authors its pool; a splashing scene over it should too. The full
 * copy (the reference: every live brick no F slot holds is a block) takes every vertex brick. Fixed at creation; a copy
 * that needs more fails the engine loudly (FAIL.PRESENT).
 */
export const BRICK_PRESENT_ALL_BLOCKS = 131072;
export function brickPresentBlocks(cells: readonly number[], authored?: number, full = false): number {
  if (authored !== undefined) return authored;
  const [x, y, z] = coverVertices(cells) as [number, number, number], all = x * y * z;
  if (full) return all;
  return all <= BRICK_PRESENT_ALL_BLOCKS ? all : Math.min(all, Math.max(BRICK_PRESENT_ALL_BLOCKS, 6 * x * z + 4 * (x + z) * y));
}

/** The densified vertices (tools and tests, BrickPresentation.densify): brickPhiAt at every vertex. */
const DENSIFY_KERNEL = (n: { store: string; dir: string; pool: string }) => `${brickPhiWGSL(n)}
@group(0) @binding(1) var<storage,read> ${n.store}:array<u32>;
@group(0) @binding(3) var<storage,read> ${n.dir}:array<u32>;
@group(0) @binding(4) var<storage,read> ${n.pool}:array<u32>;
@group(0) @binding(5) var presentDenseOut:texture_storage_3d<r32float,write>;
@compute @workgroup_size(4,4,4) fn presentDensify(@builtin(global_invocation_id) g:vec3u){
  if(any(g>bpU3(8u))){return;}
  textureStore(presentDenseOut,vec3i(g),vec4f(brickPhiAt(vec3i(g)),0.0,0.0,0.0));
}`;

export const brickPresentFullDefault = (): boolean => typeof process !== "undefined" && process.env?.NB_BRICK_PRESENT_FULL === "1";

/** The list copy's buffers (absent under the full rewrite). */
interface PresentLists {
  readonly snap: GPUBuffer; readonly stamps: GPUBuffer; readonly listV: GPUBuffer; readonly reset: GPUBuffer;
  readonly diff: readonly [GPUComputePipeline, GPUComputePipeline]; readonly diffGroup: GPUBindGroup;
  /** The surface LOD's presentNative (smooth, direct F): its pipeline and group, and its copy of listV's header. */
  readonly native?: { readonly pipeline: GPUComputePipeline; readonly group: GPUBindGroup; readonly args: GPUBuffer };
}

/** The densified fill (tools and tests, BrickPresentation.fill): created on first use. */
const FILL_KERNEL = (n: { store: string; dir: string; pool: string; params: string }) => `${brickPhiWGSL({ store: n.store, dir: n.dir, pool: n.pool })}
${brickFillWGSL({ ...n, vertex: "brickPhiAt" })}
@group(0) @binding(0) var<uniform> ${n.params}:BrickFillParams;
@group(0) @binding(1) var<storage,read> ${n.store}:array<u32>;
@group(0) @binding(2) var<storage,read> ${n.dir}:array<u32>;
@group(0) @binding(3) var<storage,read> ${n.pool}:array<u32>;
@group(0) @binding(4) var presentFillOut:texture_storage_3d<r32float,write>;
@compute @workgroup_size(4,4,4) fn presentFill(@builtin(global_invocation_id) g:vec3u){
  if(any(g>=${n.params}.cells.xyz)){return;}
  textureStore(presentFillOut,vec3i(g),vec4f(brickCellFill(vec3i(g)),0.0,0.0,0.0));
}`;

export class BrickPresentation {
  /** The full rewrite's dense vertex texture (the reference); absent under the list copy (densify draws it). */
  readonly vertexPhi?: GPUTexture;
  /** The sparse presentation's store (brick-present-phi.wgsl.ts; DenseLevelSetVolumeConsumerSource.brickPhi): its
   * params, the table and the h block pool. */
  readonly phiStore: GPUBuffer;
  /** The store's first words (brickPhiParams), fixed at creation: a consumer may hold them in a uniform
   * (brickPhiWGSL params), as presentReach does (phiParamsUniform). */
  readonly phiParams: Uint32Array<ArrayBuffer>;
  private readonly phiParamsUniform: GPUBuffer;
  private readonly reach: { readonly pipeline: GPUComputePipeline; readonly group: GPUBindGroup };
  /** The h block pool's capacity in blocks (brickPresentBlocks). */
  readonly blockCapacity: number;
  private readonly phiRing: GPUBuffer;
  /** A word a lattice brick: nonzero where this frame's copy wrote the brick (elsewhere its vertices hold far air). */
  readonly shown: GPUBuffer;
  /** The cell fill's parameters (brickFillWGSL, a uniform): consumers that fill on the fly bind it with the
   * directory and the phi pool. */
  readonly fillParams: GPUBuffer;
  /** The blocks of contour cubes that may cross vertexPhi's contour (SIGNS; DenseLevelSetVolumeConsumerSource.surfaceBlocks),
   * listed by every copy from `signs`, a word a vertex brick. */
  readonly surfaceBlocks: GPUBuffer;
  private readonly signs: GPUBuffer;
  private readonly blocksReset: GPUBuffer;
  private readonly blocks: { readonly pipeline: GPUComputePipeline; readonly group: GPUBindGroup };
  private readonly params: GPUBuffer;
  private readonly groups: readonly [GPUBindGroup];
  private readonly pipelines: readonly [GPUComputePipeline];
  private readonly lists?: PresentLists;
  private densified?: { readonly texture: GPUTexture; readonly pipeline: GPUComputePipeline; readonly group: GPUBindGroup };
  private dense?: { readonly texture: GPUTexture; readonly pipeline: GPUComputePipeline; readonly group: GPUBindGroup };
  /** Bytes of the textures and buffers (the interim cost). */
  readonly bytes: number;

  private constructor(private readonly engine: BrickEngine, far_m: number, readonly cells: readonly number[], layouts: readonly GPUBindGroupLayout[], pipelines: readonly GPUComputePipeline[], blockCap: number) {
    const d = engine.device, n = cells, U = GPUTextureUsage, B = GPUBufferUsage, L = engine.layout;
    const size = n.map(v => v + 1), list = pipelines.length >= 5, native = pipelines.length === 6;
    if (!list) {
      const vertexPhi = d.createTexture({ label: "nb-brick.present.vertexPhi", dimension: "3d", format: "r32float", size, usage: U.TEXTURE_BINDING | U.STORAGE_BINDING | U.COPY_DST | U.COPY_SRC });
      // Once: far phi everywhere (slab by slab, one slab's staging).
      const slab = new Float32Array(size[0]! * size[1]!).fill(far_m);
      for (let z = 0; z < size[2]!; z++) d.queue.writeTexture({ texture: vertexPhi, origin: [0, 0, z] }, slab, { bytesPerRow: 4 * size[0]!, rowsPerImage: size[1]! }, [size[0]!, size[1]!, 1]);
      this.vertexPhi = vertexPhi;
    }
    const bricks = bricksPerAxis(L).reduce((a, b) => a * b, 1);
    this.shown = d.createBuffer({ label: "nb-brick.present.shown", size: 4 * bricks, usage: B.STORAGE | B.COPY_DST | B.COPY_SRC });
    this.params = d.createBuffer({ label: "nb-brick.present.params", size: 16, usage: B.UNIFORM | B.COPY_DST });
    d.queue.writeBuffer(this.params, 0, new Float32Array([far_m, engine.options.h_m, 0, 0]));
    this.fillParams = d.createBuffer({ label: "nb-brick.present.fillParams", size: 4 * BRICK_FILL_PARAM_WORDS, usage: B.UNIFORM | B.COPY_DST });
    d.queue.writeBuffer(this.fillParams, 0, brickFillParams(L, n));
    this.pipelines = [pipelines[0]!];
    const pv = coverVertices(n), pvBricks = pv.reduce((a, b) => a * b, 1);
    // The sparse presentation: every brick FAR (the table zero), every block on the ring.
    this.blockCapacity = blockCap;
    this.phiStore = d.createBuffer({ label: "nb-brick.present.phiStore", size: 4 * (phiBlockBase(n) + 512 * blockCap), usage: B.STORAGE | B.COPY_DST | B.COPY_SRC });
    this.phiParams = brickPhiParams(L, n, far_m, engine.options.h_m);
    uploadWords(d.queue, this.phiStore, 0, this.phiParams);
    this.phiParamsUniform = d.createBuffer({ label: "nb-brick.present.phiParams", size: 4 * BRICK_PHI_PARAM_WORDS, usage: B.UNIFORM | B.COPY_DST });
    d.queue.writeBuffer(this.phiParamsUniform, 0, this.phiParams);
    this.phiRing = d.createBuffer({ label: "nb-brick.present.phiRing", size: 4 * (4 + 2 * blockCap), usage: B.STORAGE | B.COPY_DST | B.COPY_SRC });
    { const ring = new Uint32Array(4 + 2 * blockCap); ring[1] = blockCap; for (let i = 0; i < blockCap; i++) ring[4 + i] = i; uploadWords(d.queue, this.phiRing, 0, ring); }
    const phiEntries = [{ binding: 10, resource: { buffer: this.phiStore } },
      { binding: 12, resource: { buffer: this.phiRing } }];
    // Far everywhere at first: every vertex above the margin.
    this.signs = d.createBuffer({ label: "nb-brick.present.signs", size: 4 * pvBricks, usage: B.STORAGE | B.COPY_DST | B.COPY_SRC });
    uploadWords(d.queue, this.signs, 0, new Uint32Array(pvBricks).fill(0b10101010101010));
    this.surfaceBlocks = d.createBuffer({ label: "nb-brick.present.surfaceBlocks", size: 4 * surfaceBlockWords(pvBricks), usage: B.STORAGE | B.INDIRECT | B.COPY_DST | B.COPY_SRC });
    this.blocksReset = d.createBuffer({ label: "nb-brick.present.surfaceBlocksReset", size: 16, usage: B.COPY_SRC | B.COPY_DST });
    d.queue.writeBuffer(this.blocksReset, 0, new Uint32Array([0, 0, 1, 0]));
    this.blocks = { pipeline: pipelines[list ? 3 : 1]!, group: d.createBindGroup({ label: "nb-brick.presentBlocks", layout: layouts[list ? 2 : 1]!, entries: [
      { binding: 0, resource: { buffer: this.signs } }, { binding: 1, resource: { buffer: this.surfaceBlocks } }] }) };
    this.reach = { pipeline: pipelines[list ? 4 : 2]!, group: d.createBindGroup({ label: "nb-brick.presentReach", layout: layouts[list ? 3 : 2]!, entries: [
      { binding: 0, resource: { buffer: this.params } }, { binding: 1, resource: { buffer: engine.buffer("set") } },
      { binding: 2, resource: { buffer: engine.buffer("dir") } }, { binding: 3, resource: { buffer: engine.buffer("phi") } },
      { binding: 4, resource: { buffer: this.phiParamsUniform } }, { binding: 5, resource: { buffer: this.surfaceBlocks } },
      { binding: 6, resource: { buffer: this.phiStore } }, { binding: 7, resource: { buffer: this.phiRing } }] }) };
    const shared = [
      { binding: 0, resource: { buffer: this.params } }, { binding: 1, resource: { buffer: engine.buffer("set") } },
      { binding: 2, resource: { buffer: engine.buffer("dir") } }, { binding: 3, resource: { buffer: engine.buffer("phi") } },
      { binding: 4, resource: { buffer: this.shown } }, { binding: 5, resource: { buffer: engine.buffer("vel") } }];
    const texels = (s: readonly number[]) => s.reduce((a, b) => a * b, 1);
    let listBytes = 0;
    if (list) {
      const cap = L.cap;
      const buffer = (label: string, words: number, usage: number) => { listBytes += 4 * words; return d.createBuffer({ label: `nb-brick.present.${label}`, size: 4 * words, usage }); };
      const snap = buffer("snap", cap.c + cap.f + PS_SLOT * cap.c, B.STORAGE | B.COPY_DST | B.COPY_SRC);
      // The last copy read no slot: every live slot differs on the first frame (the full copy).
      uploadWords(d.queue, snap, 0, new Uint32Array(cap.c + cap.f).fill(NONE));
      const stamps = buffer("stamps", pvBricks, B.STORAGE);
      const listV = buffer("listV", 4 + pvBricks, B.STORAGE | B.INDIRECT | B.COPY_DST | B.COPY_SRC);
      const reset = buffer("reset", 4, B.COPY_SRC | B.COPY_DST);
      d.queue.writeBuffer(reset, 0, new Uint32Array([0, 0, 1, 0]));
      const diffGroup = d.createBindGroup({ label: "nb-brick.presentDiff", layout: layouts[1]!, entries: [
        { binding: 0, resource: { buffer: engine.buffer("dir") } }, { binding: 1, resource: { buffer: engine.buffer("phi") } },
        { binding: 2, resource: { buffer: snap } }, { binding: 3, resource: { buffer: stamps } }, { binding: 4, resource: { buffer: listV } },
        { binding: 5, resource: { buffer: this.phiStore } }] });
      let nativeLists: PresentLists["native"];
      if (native) {
        const args = buffer("nativeArgs", 4, B.STORAGE | B.INDIRECT | B.COPY_DST);
        nativeLists = { pipeline: pipelines[5]!, args, group: d.createBindGroup({ label: "nb-brick.presentNative", layout: layouts[layouts.length - 1]!, entries: [...shared,
          { binding: 7, resource: { buffer: this.signs } }, { binding: 8, resource: { buffer: listV } }, { binding: 9, resource: { buffer: stamps } }, { binding: 11, resource: { buffer: args } }] }) };
      }
      this.lists = { snap, stamps, listV, reset, diff: [pipelines[1]!, pipelines[2]!], diffGroup, ...(nativeLists ? { native: nativeLists } : {}) };
      this.groups = [d.createBindGroup({ label: "nb-brick.presentVertices", layout: layouts[0]!, entries: [...shared,
        { binding: 7, resource: { buffer: this.signs } }, { binding: 8, resource: { buffer: listV } }, { binding: 9, resource: { buffer: stamps } }, ...phiEntries] })];
    } else this.groups = [d.createBindGroup({ label: "nb-brick.presentVertices", layout: layouts[0]!, entries: [...shared, { binding: 6, resource: this.vertexPhi!.createView() }, { binding: 7, resource: { buffer: this.signs } }, ...phiEntries] })];
    this.bytes = 4 * ((list ? 0 : texels(size)) + bricks + BRICK_FILL_PARAM_WORDS + 6 * pvBricks + 3 * SURFACE_BLOCK_HEADER_WORDS + 4 + phiBlockBase(n) + 512 * blockCap - pvBricks + 4 + 2 * blockCap + 4 + BRICK_PHI_PARAM_WORDS) + listBytes;
  }

  /** `cells`: the presented cells from the lattice's corner (default the lattice), at most the lattice an axis. */
  /** `directF` false reads every vertex through nbVertexPhi (the reference the direct read is checked against). */
  /** `smooth` false presents the tier authority's φ itself (presentVertex off): a volume read of the physics' surface. */
  /** `full` true rewrites every lattice brick every frame (the list copy's reference; NB_BRICK_PRESENT_FULL=1). */
  /** `blocks`: the h block pool's capacity (brickPresentBlocks: the scene's brickPools.present, else the rule). */
  static async create(engine: BrickEngine, far_m: number, cells: readonly number[] = engine.layout.lattice, directF = true, smooth = true, full = brickPresentFullDefault(), blockPool?: number): Promise<BrickPresentation> {
    if (!(far_m >= PHI_AIR * engine.options.h_m)) throw new Error(`Brick presentation: far phi ${far_m} m must be at least the band's air value`);
    if (engine.layout.lattice.some(v => v % 8 !== 0)) throw new Error(`Brick presentation: the lattice ${engine.layout.lattice.join("x")} is not whole bricks`);
    if (cells.length !== 3 || cells.some((n, a) => !Number.isInteger(n) || n < 1 || n > engine.layout.lattice[a]!)) throw new Error(`Brick presentation: the presented cells ${cells.join("x")} are not within the lattice ${engine.layout.lattice.join("x")}`);
    if (coverVertices(cells).some(v => v > 1024)) throw new Error(`Brick presentation: ${cells.join("x")} cells is over the surface blocks' 1024 blocks an axis (a key's 10 bits)`);
    const d = engine.device, B = GPUShaderStage.COMPUTE, list = !full, lod = list && directF && smooth;
    const ro = (binding: number): GPUBindGroupLayoutEntry => ({ binding, visibility: B, buffer: { type: "read-only-storage" } });
    const rw = (binding: number): GPUBindGroupLayoutEntry => ({ binding, visibility: B, buffer: { type: "storage" } });
    const shared: GPUBindGroupLayoutEntry[] = [{ binding: 0, visibility: B, buffer: { type: "uniform" } }, rw(1), ro(2), ro(3), rw(4), ro(5)];
    const blockCap = brickPresentBlocks(cells, blockPool, full);
    if (!(Number.isInteger(blockCap) && blockCap >= 1 && blockCap <= BRICK_PHI_SLOT_MASK)) throw new Error(`Brick presentation: the h block pool ${blockCap} is not a positive whole count`);
    const storage = (binding: number): GPUBindGroupLayoutEntry => ({ binding, visibility: B, storageTexture: { access: "write-only", format: "r32float", viewDimension: "3d" } });
    const layouts = [
      d.createBindGroupLayout({ label: "nb-brick.presentVertices", entries: [...shared, ...(list ? [] : [storage(6)]), rw(7), ...(list ? [ro(8), rw(9)] : []), rw(10), rw(12)] }),
      ...(list ? [d.createBindGroupLayout({ label: "nb-brick.presentDiff", entries: [ro(0), ro(1), rw(2), rw(3), rw(4), ro(5)] })] : []),
      d.createBindGroupLayout({ label: "nb-brick.presentBlocks", entries: [ro(0), rw(1)] }),
      d.createBindGroupLayout({ label: "nb-brick.presentReach", entries: [{ binding: 0, visibility: B, buffer: { type: "uniform" } }, rw(1), ro(2), ro(3), { binding: 4, visibility: B, buffer: { type: "uniform" } }, ro(5), rw(6), rw(7)] }),
      ...(lod ? [d.createBindGroupLayout({ label: "nb-brick.presentNative", entries: [shared[0]!, ro(1), ro(2), ro(3), rw(4), ro(5), rw(7), rw(8), rw(9), ro(11)] })] : [])];
    const [vertices, blocks, reach, diff, nativeModule] = await Promise.all([
      presentModule(engine, "nb-brick.presentVertices", WGSL_VERTICES(engine.layout, cells, directF, smooth, list, blockCap)),
      presentModule(engine, "nb-brick.presentBlocks", WGSL_BLOCKS(cells)),
      presentModule(engine, "nb-brick.presentReach", WGSL_REACH(engine.layout, cells, blockCap)),
      ...(list ? [presentModule(engine, "nb-brick.presentDiff", WGSL_DIFF(engine.layout, cells))] : []),
      ...(lod ? [presentModule(engine, "nb-brick.presentNative", WGSL_NATIVE(engine.layout, cells))] : [])]);
    const pipeline = (label: string, layout: GPUBindGroupLayout, module: GPUShaderModule, entryPoint: string) =>
      d.createComputePipelineAsync({ label, layout: d.createPipelineLayout({ bindGroupLayouts: [layout] }), compute: { module, entryPoint } });
    const pipelines = await Promise.all([
      pipeline("nb-brick.presentVertices", layouts[0]!, vertices!, "presentVertices"),
      ...(list ? [pipeline("nb-brick.presentDiffC", layouts[1]!, diff!, "presentDiffC"), pipeline("nb-brick.presentDiffF", layouts[1]!, diff!, "presentDiffF")] : []),
      pipeline("nb-brick.presentBlocks", layouts[list ? 2 : 1]!, blocks!, "presentBlocks"),
      pipeline("nb-brick.presentReach", layouts[list ? 3 : 2]!, reach!, "presentReach"),
      ...(lod ? [pipeline("nb-brick.presentNative", layouts[4]!, nativeModule!, "presentNative")] : [])]);
    return new BrickPresentation(engine, far_m, cells, layouts, pipelines, blockCap);
  }

  /** Encode the copy. Full: the vertices, a workgroup a brick over the lattice plus one extra brick layer for the
   * upper vertex row. List: the diff passes over the pools, then the vertices over their list (indirect). */
  encode(encoder: GPUCommandEncoder) {
    const l = this.lists, [vx, vy, vz] = coverVertices(this.cells);
    encoder.copyBufferToBuffer(this.blocksReset, 0, this.surfaceBlocks, 0, 16);
    const keys = surfaceBlockCapacity(this.surfaceBlocks.size / 4);
    encoder.copyBufferToBuffer(this.blocksReset, 0, this.surfaceBlocks, 4 * surfaceCoarseHeader(keys), 16);
    encoder.copyBufferToBuffer(this.blocksReset, 0, this.surfaceBlocks, 4 * surfaceWallHeader(keys), 16);
    encoder.copyBufferToBuffer(this.phiRing, 4, this.params, 8, 4);
    const listBlocks = (pass: GPUComputePassEncoder) => {
      pass.setPipeline(this.blocks.pipeline); pass.setBindGroup(0, this.blocks.group); pass.dispatchWorkgroups(Math.ceil(vx! / 4), Math.ceil(vy! / 4), Math.ceil(vz! / 4));
      pass.setPipeline(this.reach.pipeline); pass.setBindGroup(0, this.reach.group); pass.dispatchWorkgroupsIndirect(this.surfaceBlocks, 0);
    };
    if (!l) {
      const pass = encoder.beginComputePass({ label: "nb-brick.present" });
      pass.setPipeline(this.pipelines[0]); pass.setBindGroup(0, this.groups[0]); pass.dispatchWorkgroups(vx!, vy!, vz!);
      listBlocks(pass); pass.end();
      return;
    }
    encoder.copyBufferToBuffer(l.reset, 0, l.listV, 0, 16);
    const cap = this.engine.layout.cap, [cx, cy] = foldArgs(cap.c), split = typeof process !== "undefined" && process.env?.NB_PRESENT_SPLIT === "1";   // benches: the diff and the vertices timed apart
    let pass = encoder.beginComputePass({ label: split ? "nb-brick.present.diff" : "nb-brick.present" });
    pass.setBindGroup(0, l.diffGroup);
    if (cap.c > 0) { pass.setPipeline(l.diff[0]); pass.dispatchWorkgroups(cx, cy); }
    if (cap.f > 0) { pass.setPipeline(l.diff[1]); pass.dispatchWorkgroups(Math.ceil(cap.f / 64)); }
    if (l.native && this.lodActive) {
      // presentNative appends to the list it walks: it is dispatched from a copy of the diff's header.
      pass.end(); encoder.copyBufferToBuffer(l.listV, 0, l.native.args, 0, 16);
      pass = encoder.beginComputePass({ label: split ? "nb-brick.present.native" : "nb-brick.present" });
      pass.setPipeline(l.native.pipeline); pass.setBindGroup(0, l.native.group); pass.dispatchWorkgroupsIndirect(l.native.args, 0);
    }
    if (split) { pass.end(); pass = encoder.beginComputePass({ label: "nb-brick.present.vertices" }); }
    pass.setPipeline(this.pipelines[0]); pass.setBindGroup(0, this.groups[0]); pass.dispatchWorkgroupsIndirect(l.listV, 0);
    if (split) { pass.end(); pass = encoder.beginComputePass({ label: "nb-brick.present.blocks" }); }
    listBlocks(pass); pass.end();
  }

  /**
   * The cells' liquid fractions, densified (tools and tests: CPU readers, the reference compares): brickCellFill of
   * the presented vertices as they stand, into a texture of the presented cells. The texture and its kernel are
   * created on the first call and kept; the renderer never calls this (the grid overlay fills on the fly).
   */
  async fill(): Promise<GPUTexture> {
    const d = this.engine.device;
    if (!this.densified) {
      const names = { store: "presentFillS", dir: "presentFillDir", pool: "presentFillPool", params: "presentFillP" };
      const module = await presentModule(this.engine, "nb-brick.presentFill", FILL_KERNEL(names));
      const pipeline = await d.createComputePipelineAsync({ label: "nb-brick.presentFill", layout: "auto", compute: { module, entryPoint: "presentFill" } });
      const texture = d.createTexture({ label: "nb-brick.present.fill", dimension: "3d", format: "r32float", size: [...this.cells], usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC });
      const group = d.createBindGroup({ label: "nb-brick.presentFill", layout: pipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: this.fillParams } }, { binding: 1, resource: { buffer: this.phiStore } },
        { binding: 2, resource: { buffer: this.engine.buffer("dir") } }, { binding: 3, resource: { buffer: this.engine.buffer("phi") } }, { binding: 4, resource: texture.createView() }] });
      this.densified = { texture, pipeline, group };
    }
    const { texture, pipeline, group } = this.densified, enc = d.createCommandEncoder(), pass = enc.beginComputePass({ label: "nb-brick.presentFill" });
    pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.dispatchWorkgroups(...(this.cells.map(v => Math.ceil(v / 4)) as [number, number, number])); pass.end();
    d.queue.submit([enc.finish()]);
    return texture;
  }

  /**
   * The presented vertices, densified (tools and tests: CPU readers, the reference compares): brickPhiAt at every
   * vertex as the pools stand, into a texture of the presented cells + 1. Created on the first call and kept; the
   * renderer never calls this (its consumers read brickPhiAt).
   */
  async densify(): Promise<GPUTexture> {
    const d = this.engine.device;
    if (!this.dense) {
      const names = { store: "presentDenseS", dir: "presentDenseDir", pool: "presentDensePool" };
      const module = await presentModule(this.engine, "nb-brick.presentDensify", DENSIFY_KERNEL(names));
      const pipeline = await d.createComputePipelineAsync({ label: "nb-brick.presentDensify", layout: "auto", compute: { module, entryPoint: "presentDensify" } });
      const texture = d.createTexture({ label: "nb-brick.present.dense", dimension: "3d", format: "r32float", size: this.cells.map(v => v + 1), usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC });
      const group = d.createBindGroup({ label: "nb-brick.presentDensify", layout: pipeline.getBindGroupLayout(0), entries: [
        { binding: 1, resource: { buffer: this.phiStore } }, { binding: 3, resource: { buffer: this.engine.buffer("dir") } }, { binding: 4, resource: { buffer: this.engine.buffer("phi") } }, { binding: 5, resource: texture.createView() }] });
      this.dense = { texture, pipeline, group };
    }
    const { texture, pipeline, group } = this.dense, enc = d.createCommandEncoder(), pass = enc.beginComputePass({ label: "nb-brick.presentDensify" });
    pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.dispatchWorkgroups(...(this.cells.map(v => Math.ceil((v + 1) / 4)) as [number, number, number])); pass.end();
    d.queue.submit([enc.finish()]);
    return texture;
  }

  /**
   * The surface LOD's consumers (BrickPhiLodClaims): each contour of this presentation says whether it contours
   * coarse blocks from the C field (true) or reads every listed block's presented vertices at h (false). The
   * presentation skips the bricks no h block reads only while at least one consumer has claimed and every claim is
   * true; any h claim, or none, walks every listed brick (the reference). A change takes effect from the next copy,
   * which relists every brick (the diff's snapshot forgotten).
   */
  private readonly lodClaims = new Map<object, boolean>();
  private lodOn = false;
  /** Whether the copies skip the bricks only coarse blocks read (every claim LOD-on, a list copy with the cubic). */
  get lodActive(): boolean { return this.lodOn; }
  claimLod(owner: object, lod: boolean) { this.lodClaims.set(owner, lod); this.updateLod(); }
  releaseLod(owner: object) { this.lodClaims.delete(owner); this.updateLod(); }
  private updateLod() {
    const on = !!this.lists?.native && this.lodClaims.size > 0 && [...this.lodClaims.values()].every(v => v);
    if (on === this.lodOn) return;
    this.lodOn = on;
    const d = this.engine.device, l = this.lists!, cap = this.engine.layout.cap;
    d.queue.writeBuffer(this.params, 12, new Float32Array([on ? 1 : 0]));
    // Every live slot differs from the snapshot: the next copy lists every brick about a held page or F brick.
    uploadWords(d.queue, l.snap, 0, new Uint32Array(cap.c + cap.f).fill(NONE));
  }

  /** The sparse vertices as a consumer binds them (DenseLevelSetVolumeConsumerSource.brickPhi): the store, the
   * engine's directory and phi pool, the presented cells, and the LOD claims. */
  get phiSource(): { store: GPUBuffer; dir: GPUBuffer; pool: GPUBuffer; cells: [number, number, number]; params: Uint32Array<ArrayBuffer>; lod: BrickPhiLodClaims } {
    return { params: this.phiParams, store: this.phiStore, dir: this.engine.buffer("dir"), pool: this.engine.buffer("phi"), cells: [this.cells[0]!, this.cells[1]!, this.cells[2]!], lod: this.lodClaimsHandle };
  }
  private readonly lodClaimsHandle: BrickPhiLodClaims = { claim: (owner, lod) => this.claimLod(owner, lod), release: owner => this.releaseLod(owner) };

  /** The h block pool's ring header (tests and benches): head, tail, misses, and the peak in use (an upper bound). */
  async blockUse(): Promise<{ inUse: number; peak: number; misses: number }> {
    const d = this.engine.device, buf = d.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }), enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.phiRing, 0, buf, 0, 16); d.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ); const w = new Uint32Array(buf.getMappedRange().slice(0)); buf.unmap(); buf.destroy();
    return { inUse: this.blockCapacity - (w[1]! - w[0]!), peak: w[3]!, misses: w[2]! };
  }

  /** The list copy's last vertex list size (bricks), read back (tests and benches). */
  async listSize(): Promise<number | undefined> {
    const l = this.lists; if (!l) return undefined;
    const d = this.engine.device, buf = d.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }), enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(l.listV, 0, buf, 0, 16); d.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ); const w = new Uint32Array(buf.getMappedRange().slice(0)); buf.unmap(); buf.destroy();
    return w[3]!;
  }

  /** The list copy's slot keys as its last diff read them (C slots' page keys, F slots' brick keys; NONE free). */
  async slotKeys(): Promise<{ c: Uint32Array; f: Uint32Array } | undefined> {
    const l = this.lists; if (!l) return undefined;
    const cap = this.engine.layout.cap, n = 4 * (cap.c + cap.f), d = this.engine.device;
    const buf = d.createBuffer({ size: n, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }), enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(l.snap, 0, buf, 0, n); d.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ); const w = new Uint32Array(buf.getMappedRange().slice(0)); buf.unmap(); buf.destroy();
    return { c: w.subarray(0, cap.c), f: w.subarray(cap.c) };
  }

  destroy() {
    this.vertexPhi?.destroy(); this.dense?.texture.destroy(); this.phiStore.destroy(); this.phiRing.destroy();
    this.shown.destroy(); this.params.destroy(); this.fillParams.destroy(); this.densified?.texture.destroy();
    this.signs.destroy(); this.surfaceBlocks.destroy(); this.blocksReset.destroy(); this.phiParamsUniform.destroy();
    const l = this.lists; if (l) { l.snap.destroy(); l.stamps.destroy(); l.listV.destroy(); l.reset.destroy(); }
  }
}

/** A presentation module, compiled through the engine's lowering; its WGSL errors thrown. */
async function presentModule(engine: BrickEngine, label: string, code: string): Promise<GPUShaderModule> {
  const module = engine.device.createShaderModule({ label, code: brickModuleCode(label, code, brickLowerOn(engine.options.lowerDynamicWrites)) });
  const errors = (await module.getCompilationInfo()).messages.filter(m => m.type === "error");
  if (errors.length) throw new Error(`Brick presentation WGSL (${label}): ${errors.map(m => `${m.lineNum}:${m.linePos} ${m.message}`).join("; ")}`);
  return module;
}
