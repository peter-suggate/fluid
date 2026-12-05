/**
 * The brick ABI of NB-FLIP's brick engine (docs/plans/nbflip-port/brick-abi.md, lane E).
 *
 * Every constant of the ABI doc lives here, and brickAbiWGSL() gives every
 * kernel the same constants and accessors. Changes go through lane E: the doc
 * and this file change together.
 *
 * Storage: sparse 8^3 bricks of kinds F (h), C (a page at 4h), B (BULK16) and
 * K (a static-solid cut), each slot at a stride of 520 words in channel-major
 * pools; a two-level directory (a toroidal window of page words, then 64 child
 * words a C slot); 32-word records; lists in slot order with indirect
 * arguments; particle bins per F slot.
 */
import { DETAIL_PLANES, brickDetailMaskWGSL, brickDetailPlaneWords, type BrickDetailLayout } from "./brick-detail.wgsl";
import { nbfParticleStride } from "./particles-formulas.wgsl";

/** Words a brick slot of a channel: 512 cells and 8 words of padding, so the
 * 27 neighbours of a brick do not alias the same cache sets (the arena
 * measured 2.5x slower staging at 512). */
export const BRICK_STRIDE = 520;
export const BRICK_CELLS = 512;
export const RECORD_WORDS = 32;
export const CHILD_WORDS = 64;
export const CMASK_WORDS = 16;
/** The none word: not resident (directory, child, neighbour, cut slot). */
export const NONE = 0xffffffff;
/** Neighbour word kinds (bit 31 set): SEAM | cslot, BULK | bslot; NONE. */
export const SEAM = 0x80000000;
export const BULK = 0xa0000000;
/** A page word mid-claim inside setUpdate. */
export const CLAIM = 0xc0000000;
export const SLOT_MASK = 0x1fffffff;

/** The window's most pages an axis (keys carry 10 bits an axis). */
export const WINDOW_MAX_PAGES = 1024;

/** Vertex phi (h) of stored air within the redistance reach (the old engine's "past the reach a vertex keeps its
 * sign at six cells"). Entering F bricks and C pages take PHI_AIR_C, and the boot the uncapped analytic distance
 * (bootPhi). */
export const PHI_AIR = 6;
/** Vertex phi (h) of an F brick or C page that enters as air: the old far-air value, nbAirStore's 16 max h (which lcClear also
 * writes) and the least AIR an old page claim takes (UniformPageInitialiseOptions.near, 16 MAX_H). The old claim's AIR
 * itself is the field's empty value, the box's far φ; this one does not depend on the box (the 4x-wider dam). */
export const PHI_AIR_C = 16;
/** φ (h) where no slot stores a vertex: the old vertex field's empty value, fluidLatticeFarPhi in h (the lattice's largest extent). */
export const phiFar = (lattice: readonly number[]) => Math.max(...lattice);
/** The longest surface trace in h cells (levelset-formulas.wgsl.ts nbfSurfaceTrace, NB_TRACE_CELLS): the lattice's
 * largest extent (lcAdvect's 4h trace takes the same distance, a quarter of it in its cells). A trace is held inside the walls, so it never needs more at any cell size: the same distance for a
 * 128³ parent (128 h) and its h/4 detail engine (512 cells), where a bare 128 cells tripped at a quarter of the
 * parent's speed (15 m/s at 1.56 mm on high-resolution-dam-break's impact). Longer is a runaway or non-finite
 * velocity, fatal (FAIL.SEGMENTS): gravity alone keeps a fall under it in any container over 2g/60² = 5.4 mm. */
export const traceCells = (lattice: readonly number[]) => Math.max(1, ...lattice);
/** The reach box's stencil margin in cells (brick-abi.md §5.4): with no travel
 * it gives the design's one-brick ring, and never more than
 * ceil(bound dt / 8h) + 1 bricks. */
export const REACH_MARGIN = 7;
/** A candidate key's flag (bit 31): the residency request already took its directory word NONE -> CLAIM. */
export const KEY_CLAIMED = 0x80000000;
/** A candidate key's page-only flag: setClaimPages claims the key's page and setClaimBricks skips it. */
export const KEY_PAGE = 0x40000000;
/** Words an F slot of the particle support (NB_S_PSUPPORT, brick-abi.md §5.4): the support mask of the brick's 8
 * tiles, then six travel maxima (-xyz, +xyz; f32 bits, cells), then a pad. */
export const PSUPPORT_WORDS = 8;
/** Words an F slot of the velocity bound (NB_S_BOUND_F, brick-abi.md §5.4): per axis and side, the largest speed toward
 * that side (f32 bits, m/s, atomicMax): word a the largest max(-u_a, 0), word 3 + a the largest max(u_a, 0). The head's
 * residency grows each side of a source box by its own side's bound (the old localSpeed's signed per-axis reach,
 * umSignedFaceExtent; seep's per-axis CFL band, S2j). */
export const BOUND_WORDS = 6;
/** lcRetireLong's deferred entries a C slot (levelset-coarse.wgsl.ts): a vertex's projections and crossing scan go to
 * lcProj and lcScan while one is free, and run in place past them. */
export const LC_SCAN_PER_C = 64;
/** censusDecide's candidate mask words a C slot (216 bits, the 6^3 bricks about a page). */
export const CAND_MASK_WORDS = 8;

/** Bricks an axis that hold the lattice's vertices 0..n (the skirt included). */
export const bricksPerAxis = (lattice: readonly number[]): [number, number, number] => lattice.map(n => Math.floor(n / 8) + 1) as [number, number, number];

export const RING_SLOTS = 4;
export const RING_WORDS = 256;
export const HEADER_WORDS = 256;

/** Control header words (set buffer, brick-abi.md §5.1). */
export const H = {
  FAIL: 0, FAIL_INFO: 1, STEP: 2, STATE: 3,
  TOP_F: 4, TOP_C: 5, TOP_B: 6, TOP_K: 7,
  HIGH_F: 8, HIGH_C: 9, HIGH_B: 10, HIGH_K: 11,
  LIVE_F: 12, LIVE_C: 13, LIVE_B: 14, LIVE_K: 15,
  REFUSED_F: 16, REFUSED_C: 17, REFUSED_B: 18, REFUSED_K: 19,
  PCOUNT0: 20, PCOUNT1: 21, P_OVERFLOW: 22, P_UNBINNED: 23,
  N_ENTER_F: 24, N_LEAVE_F: 25, N_ENTER_C: 26, N_LEAVE_C: 27, N_CAND: 28, N_CHANGED: 29,
  /** setTransfer's listed tiles: appended, then the count its jobs run (brick-abi.md §2.5). */
  N_TLIST: 30, N_TLIST_RUN: 31,
  LIST_COUNT: 32,
  LANE_F: 64, LANE_P: 128,
  PEAK_F: 192, PEAK_C: 193, PEAK_B: 194, PEAK_K: 195, PEAK_PARTICLES: 196, PEAK_CAND: 197,
  /** R2's band tiles made 4h this census (brick-census.wgsl.ts ncCalm; a counter, read by probes). */
  CENSUS_CALM: 198,
  /** Of CENSUS_CALM (probe counters): moving (dt |u| / h over the budget, TC's speed), a zero error word, crossing. */
  CENSUS_CALM_MOVING: 199, CENSUS_CALM_ZERO: 200, CENSUS_CALM_CROSSING: 201,
  /** The re-entry seed's probe counters (particles-kernels.wgsl.ts pSeed cfg.w = 2; zeroed with CENSUS_CALM at
   * censusBegin): tiles h now and 4h at the last rebin, those of them seeded none, h tiles in a brick fresh at this
   * head (no last rebin, no re-entry seed), and the records written. */
  REENTRY_TILES: 202, REENTRY_EMPTY: 203, REENTRY_FRESH: 204, REENTRY_SEEDS: 205,
  /** R2's hysteresis (probe counter, zeroed with CENSUS_CALM): calm h tiles kept h, not calm at the last head. */
  CENSUS_CALM_HELD: 206,
  /** The re-entry seed's gates (probe counters, zeroed with CENSUS_CALM): cells of re-entering tiles, and those
   * outside the band by the stored φ, or already holding their goal or mass. */
  REENTRY_CELLS: 207, REENTRY_NO_DEPTH: 210, REENTRY_FULL: 211,
  /** setCensus's counters (brick-abi.md §5.1; brick-census.wgsl.ts CENSUS_H). */
  CENSUS_CLAMPED: 224, CENSUS_CAND: 225, CENSUS_REACH: 226, CENSUS_CROSSING: 227,
  CENSUS_REQUIRED: 228, CENSUS_BAND: 229, CENSUS_REFINED: 230, CENSUS_TRIGGERED: 231,
  /** The release port (levelset-release.wgsl.ts; brick-abi.md §5.1), two copies alternating by the ring parity
   * (cfg.y): the plan's speed (f32 bits, m/s; nrReach), and 6 words each of the face directions' released wall reach
   * (f32 bits, cells; nrWallReach). */
  REL_SPEED0: 232, REL_SPEED1: 233, WALL_REACH0: 234, WALL_REACH1: 240,
  /** The head's residency (brick-residency.wgsl.ts; brick-abi.md §5.4): the largest region radius this census, in
   * tiles (the old pageSeed's closure radius), and the bricks and pages its request claimed. */
  RES_RADIUS: 246, RES_CLAIMED_F: 247, RES_CLAIMED_C: 248,
  /* 249..255: the real D's region heat words, REGION_H (brick-census.wgsl.ts; brick-abi.md §5.1). */
} as const;

/** Latched failure bits (H.FAIL), brick-abi.md §8. */
export const FAIL = {
  POOL_F: 1 << 0, POOL_C: 1 << 1, POOL_B: 1 << 2, POOL_K: 1 << 3,
  PARTICLES: 1 << 4, REACH: 1 << 5, LIST: 1 << 6, WINDOW: 1 << 7, UNSUPPORTED: 1 << 8,
  PIVOT: 1 << 9, SEGMENTS: 1 << 10,
  /** A tier change needs storage no resident brick or page holds (brick-abi.md §2.5). */
  TIER: 1 << 11,
  /** The presentation's h block pool (brick-present.ts; scene.fluid.brickPools.present) is full: a brick off the
   * pools' plain read found no block (info: the vertex brick's key). */
  PRESENT: 1 << 12,
} as const;
export const FAIL_POOL = FAIL.POOL_F | FAIL.POOL_C | FAIL.POOL_B | FAIL.POOL_K;
/** Reported, non-fatal state bits (H.STATE). */
export const STATE = { PRESSURE_CAP: 1 } as const;

/** F record word 31 (and C record word 31: LIQUID, SURFACE, SEAM, COLD, ENTERING, LEAVING). */
export const F_CLASS = {
  LIQUID: 1 << 0, SURFACE: 1 << 1, PARTICLES: 1 << 2, NEAR_SOLID: 1 << 3, NEAR_BODY: 1 << 4,
  SEAM: 1 << 5, SKIRT: 1 << 6, COLD: 1 << 7, CHANGED: 1 << 8,
  /** E (A5): the brick's cells meet a static solid; set by solidStamp, and the brick holds a K slot. */
  CUT_STATIC: 1 << 9,
  /** Still-tank A (a C record): setLists' still page, COLD (regionStill's) with no F child and not entering. It is off
   * C_ACT: its level set, velocity and census hold, and the solve reads its faces as F + g dt (FLAG.KICK0). */
  STILL: 1 << 10,
  /** Still-tank A: STILL at this setLists and the one before (head k: part 2 of step k - 1, whose writes it gated), so
   * nothing has written the page's faces or φ since the last certificate: certCoarse and certError keep its words. */
  HELD: 1 << 11,
  /** Deep hold (lane L4, M3a; a C record): regionStill's deep page. Its ±4-tile hood is interior liquid or a closed wall
   * (no surface, solid, h tile or F brick there) and its 16h cells' 4h faces are linear between their planes 0 and 4
   * (the BULK16 velocity test), for DEEP_DWELL heads to enter, at twice the threshold to stay. Its velocity stays live
   * (C_ACT); its level set and its seeds' sweep hold (off C_LS), and the census and the certificate keep its words. */
  DEEP: 1 << 12,
  /** Calm column (lane H, H2; brick-calm.wgsl.ts; a C record, only on a layout with `calm`): the page is one of a calm
   * column's slab pages. The column's surface is a heightfield η (the base page's calm record) over the 4h faces in the
   * page's own C storage: no level set, census, certificate or extension. It is on C_ACT and C_HF, never on C_LS or
   * C_DEEP; the census and the certificate hold its words (NB_CLASS_HOLD), and regionStill never makes it DEEP. */
  HF: 1 << 13,
  /** P (A2): NEAR_BODY last step, kept one step so the clean-up pass clears the body's cut. */
  BODY_WAS: 1 << 24,
  ENTERING: 1 << 30, LEAVING: 2 ** 31,
} as const;
/** A5: a brick holds a K slot while any of these is set (setKRelease returns it otherwise). */
export const K_HOLD = F_CLASS.CUT_STATIC | F_CLASS.NEAR_BODY | F_CLASS.BODY_WAS;
/** Record words (F and C). */
export const REC = { SELF: 13, PARENT: 27, MASK: 28, KEY: 29, CUT: 30, CLASS: 31, C_CHILDREN: 27, C_LIQUID_TILES: 28 } as const;

/** FLAGS channel bits (cell, u32). */
/** KICK0 << a (C FLAGS, still-tank A): uTransfer's gravity rule held on the tile's lower face along a at its last
 * transfer (nbfGravityFace), which the solve applies to a STILL page's held face (u* = F + g dt). */
/** A detail engine's cell flag (brick-detail.wgsl.ts): OPEN withheld because the cell's mask tile is inactive, restored
 * when it activates (detailRefresh). Emitted on a detail layout only. */
export const FLAG_DTL_OUT = 1 << 20;
export const FLAG = { OPEN: 1, LIQUID: 2, BAND: 4, VALID0: 8, VALID1: 16, VALID2: 32, OWNER_H: 64, KICK0: 1 << 12, STATIC_SHUT: 1 << 13, INSIDE: 1 << 14 } as const;

/** Lists (brick-abi.md §5.5): index, kind. */
export const LIST = {
  F_ALL: 0, F_LIQ: 1, F_SURF: 2, F_PART: 3, F_SEAM: 4, F_SOLID: 5, F_BODY: 6, F_COLD: 7,
  F_ENTER: 8, F_LEAVE: 9, F_CHANGED: 10,
  C_ALL: 11, C_LIQ: 12, C_SEAM: 13, C_ENTER: 14, C_LEAVE: 15,
  B_ALL: 16,
  /** The active F bricks (brick-abi.md §5.5): F_ACT(t) ∪ F_ACT(t - 1), the dilated active class (ACT below). */
  F_ACT: 17,
  /** The active C pages (still-tank A, lane F): C_ALL less the still pages (a C record whose class holds COLD,
   * regionStill's, with no F child and not entering). The still pages' per-page work (the level set, the velocity's
   * advection, transfer and extension, the census and the certificate) runs over this list; the solve, the gravity and
   * the projection still span C_ALL (the old COLD freeze: the root pressure spans frozen regions). */
  C_ACT: 18,
  /** The level-set pages (deep hold, M3a): C_ACT less the DEEP pages. The C level set (lcAdvect, lcCouple, lcRetire,
   * lcClear, lcPublish, lDilateC) and the 4h extension's seeds (uExt4Seed) run over it; uExt4 stays on C_ACT. */
  C_LS: 19,
  /** The 16h velocity pages (lane L5, M3b): the DEEP pages of C_ACT. Their 4h faces are the prolongation of 16h face
   * means advected at 16h (velocity-kernels.wgsl.ts uDeep16 and uDeep16Kick); uAdvect and uTransfer run C_LS. */
  C_DEEP: 20,
  /** The calm-column pages (lane H, H2): the HF pages of C_ACT. Capacity 0 on a layout without `calm`. */
  C_HF: 21,
  /** The pages of the 4h velocity (lane H): C_LS's and C_HF's (C_ACT less C_DEEP), the pages-first list of uAdvect,
   * uTransfer and uExt4Seed where the 16h velocity takes the DEEP pages. Capacity 0 on a layout without `calm`. */
  C_VEL: 22,
  /** The live pages (lane H2, the census cut): C_ALL less the HOLD pages (NB_CLASS_HOLD: DEEP, and HF on a calm
   * layout), by the class setLists leaves. certCoarse and certError run over it: a HOLD page's certificate words stand,
   * and its regions' deep pass is censusRun's (regionStill invalidates their replay stamp while it holds). */
  C_LIVE: 23,
  /** The census's pages (lane H2, the census cut): C_ALL less the HOLD pages at the head's end (after regionStill and
   * the calm certificate, the last class changes before the census), built by censusRun at each tiered head with the
   * real D. regionDeep, censusCoarse, censusCubes, censusImportance and censusDecide run over it: the pages they would
   * run on over C_ALL (a HOLD page exits them at once), without a workgroup a HOLD page. */
  C_RUN: 24,
  /** lAdvect's full bricks (tiered, lane V1): the F bricks that hold an h-owned tile (the F record's MASK bits 0-7,
   * setTransfer's commit) or lie in a page no C slot holds. A vertex of a brick bounds one of its own tiles, its
   * authority unless h-owned, past the box or in a non-resident page (nbVertexRead4), so in an F_HC brick F owns only
   * the tile corners an h-owned tile below touches (nbVertexCoarse's corner rule), in an F_HS brick any of its
   * vertices, and in any other none. Built by part 2's setLists, after the head's commit (the step's ownership); the
   * head's setLists builds them from the last step's, and no part 1 pass reads them. Empty all h (lAdvect over F_ALL). */
  F_H: 25,
  /** lAdvect's skirt bricks (tiered, lane V1): the other F bricks with a tile past the box. lAdvectS copies their
   * vertices past the box (no trace), lAdvectP traces those in it, packed 64 a workgroup. Built with F_H. */
  F_HS: 26,
  /** lAdvect's corner bricks (tiered, lane V1): the rest with an h-owned tile among the 19 tiles below and behind their
   * own (tile offsets -1..1 with a -1): lAdvectC traces their eight tile corners, eight bricks a workgroup. */
  F_HC: 27,
} as const;
export const LIST_SLOTS = 32;
export type ListName = keyof typeof LIST;
const listKind = (k: number): "F" | "C" | "B" => k <= 10 ? "F" : k <= 15 ? "C" : k === 16 ? "B" : k >= 18 && k <= 24 ? "C" : "F";
/** The last list index with entries (F_HC); list slots above it have capacity 0, and C_HF and C_VEL too without `calm`. */
const LAST_LIST = 27;

/** Indirect arguments: 12 words a list (G1, G8, G64, X8: eight workgroups an entry), then FC_* at 384 (F_ALL's bricks, then
 * C_ALL's pages), FA_* at 400 (F_ACT's bricks, then C_ALL's pages) and FCA_* at 412 (F_ALL's bricks, then C_ACT's
 * pages), FCA2_G1 at 421 (C_ACT's pages twice, then F_ALL's bricks: uAdvect's and uTransfer's pages first, a page over two
 * workgroups), C_ACT4_G1 at 424 (C_ACT's pages four times: uExt4Seed, a page over four workgroups) and C_ALL2_G1
 * at 427 (C_ALL's pages twice: pressureRowsC, a page over two) and C_ACT2_G1 at 430 (C_ACT's pages twice: lcAdvect,
 * a page over two workgroups of four z planes), C_LS2_G1 at 433 and C_LS4_G1 at 436 (C_LS's pages twice and four times:
 * lcAdvect and uExt4Seed on the level-set pages), C_VEL4_G1 at 442 (C_VEL's pages four times: uExt4Seed on a calm layout) and FCL2_G1 at 439 (C_LS's pages twice, then F_ALL's bricks, at least
 * one workgroup: uAdvect's and uTransfer's pages less the 16h velocity's). Lanes: P from 512, F from 2048. */
export const ARGS = { PER_LIST: 12, G1: 0, G8: 3, G64: 6, X8: 9, FC_G1: 384, FC_G8: 387, FC_G64: 390, XFER_G1: 396, FA_G1: 400, FA_G8: 403, FA_G64: 406, FCA_G1: 412, FCA_G8: 415, FCA_G64: 418, FCA2_G1: 421, C_ACT4_G1: 424, C_ALL2_G1: 427, C_ACT2_G1: 430, C_LS2_G1: 433, C_LS4_G1: 436, FCL2_G1: 439, C_VEL4_G1: 442, LANE_P: 512, LANE_F: 2048, WORDS: 4096 } as const;
/** The end of the list arguments a stage may dispatch from, below the lanes' regions (the last triple's last word + 1). */
export const ARGS_LIST_END = ARGS.C_VEL4_G1 + 3;

/**
 * The active class (brick-abi.md §5.5), a word an F slot (set region ACT):
 * - TILES (bits 0..7, bit j tile j): setMark's ACTIVE tiles of this step: an h-owned tile (tiered; all-h every tile
 *   is h, so the criterion is dropped), a φ < 0 vertex through the tier authority, a particle in the tile (TILE_OCC
 *   bits 0..7, this step's rebin), or heat (F's FT_H or FT_T nonzero, or the census's TRIG bit: lHeatNow's max);
 * - NOW: F_ACT(t), set by setMark on every resident brick within ACT_DILATION tiles (Chebyshev, at tile precision) of
 *   an ACTIVE tile;
 * - PREV: F_ACT(t - 1), the head's setLists moving NOW down (and clearing TILES, NOW and RES);
 * - RES (bits 10..17): the head residency's owner sources (resMark): the tiles with an h owner (tiered), a φ < 0
 *   vertex or a particle;
 * - SEED (bits 18..25): the head residency's seed sources: the tiles with heat or the census's TRIG bit. A tile
 *   ACTIVE only by its 4h corners is in neither (4h storage, which the residency requests by page).
 * F_ACT lists NOW | PREV (part 2) and, at the head, NOW | PREV or an entering brick.
 */
export const ACT = { TILES: 0xff, NOW: 1 << 8, PREV: 1 << 9, RES: 0xff << 10, SEED: 0xff << 18 } as const;
/** F_ACT's dilation of the ACTIVE tiles, in 4h tiles (12 cells; brick-abi.md §5.5). */
export const ACT_DILATION = 3;
/** Workgroups a dimension under the fold rule: x = min(n, FOLD), y = ceil(n / FOLD). */
export const FOLD = 32768;

/** Channels of each pool (brick-abi.md §2.3). pres is lane P's; cut is K-indexed. */
export const POOLS = {
  vel: ["U0", "U1", "U2", "UP0", "UP1", "UP2", "US0", "US1", "US2"],
  phi: ["PHI", "PHI1", "FLAGS"],
  pres: ["X", "R", "Z", "D", "Q", "RHS", "DIAG", "K0", "K1", "K2", "KU0", "KU1", "KU2", "PPHI", "B"],
  /** K-indexed: the open fraction and lower-face apertures (static and body), the body's face velocities W (A1), then
   * one BMASK word a K slot after the channels (cutBmask). */
  cut: ["FRAC", "AP0", "AP1", "AP2", "W0", "W1", "W2"],
} as const;
export type PoolName = keyof typeof POOLS;
/**
 * C-only channels: a C slot's planes after the pool's F and C regions, with no F plane. pres TH0..TH2: the marched
 * θ of a native tile's lower face along a where one side is a liquid native row and the other is not (or 1 across two
 * wet roots), written by pressureRowsC and read by pressureProjectC's ghost faces in the same step (lane A4, 2026-12-02).
 */
export const POOLS_C: { readonly [P in PoolName]?: readonly string[] } = { pres: ["TH0", "TH1", "TH2"] };

/** Param ring slot words (brick-abi.md §5.2). Words 64-191 are the rigid bodies' header (A3, m5-bodies-design §7.2):
 * the poses themselves are the rigid state buffer, bound read-only as `bodies` (BrickBodiesBinding). BODY_COUNT u32
 * (the present bodies, at most the rigid capacity), BODY_FLAGS u32 (BODY_FLAG), BODY_HORIZON f32 (the stamp horizon,
 * dt s), BODY_CELL f32 (the cell volume, m^3), BODY_GEN u32 (the roster generation: bumped when the roster or a body's
 * shape changes), BODY_FIXED u32 (bit i: body i is fixed scenery whose pose, velocity and shape equal the last step's,
 * and no solid edit or restore came between, so bodyStamp may keep a NEAR_BODY brick's stamp; lane E 2026-11-29);
 * 70-191 spare (P). FLAGS bit BODIES is the "bodies present" gate (BODY_COUNT > 0). */
export const RING = {
  STEP: 0, DT: 1, TIME: 2, FLAGS: 3, GRAVITY: 4, H: 7,
  VOLUME: 8, SOURCES: 16, BODY_COUNT: 64, BODY_FLAGS: 65, BODY_HORIZON: 66, BODY_CELL: 67, BODY_GEN: 68, BODY_FIXED: 69, EDITS: 192, EDIT_COUNT: 222,
} as const;
/** RING.BODY_FLAGS bits: the rigid coupling runs, a body has cuts, a body is inverted (its solid outside its shape). */
export const BODY_FLAG = { COUPLING: 1, CUTS: 2, INVERTED: 4 } as const;
export const RING_FLAG = { SOLID_EDIT: 1, BODIES: 2 } as const;

/** Per-scene capacities (scene.fluid.brickPools). */
export interface BrickCapacities {
  /** F bricks. */ readonly f: number;
  /** C pages. */ readonly c: number;
  /** B (BULK16) pages; 0 until M3. */ readonly b: number;
  /** K (cut) bricks. */ readonly k: number;
  /** Particles a bank. */ readonly particles: number;
  /** setTransfer's listed tiles a step (default 2 f; over it latches FAIL.LIST). */ readonly t?: number;
}

export interface BrickLayoutOptions extends BrickCapacities {
  /** The lattice in h cells. */
  readonly lattice: readonly [number, number, number];
  /** APIC records (24 floats: FLIP's 12 and the affine rows, particles-formulas.wgsl.ts nbfParticleRecordApicWGSL)
   * instead of FLIP's 12 (particleTransfer "apic"). The banks keep the capacity's record count. */
  readonly apic?: boolean;
  /** NB_PHI_FAR in h, where it is not the lattice's largest extent: a padded container's lattice is its own cells,
   * and the old engine's far φ is its page-rounded lattice's (fluidLatticeFarPhi; brick-scene.ts). */
  readonly farPhi?: number;
  /** The container's cells, where the box rule's walls are (brick-static.wgsl.ts), when the lattice is padded past it
   * to whole pages (the old engine's padding, behind its shell). Absent: the lattice itself (every current scene). */
  readonly box?: readonly [number, number, number];
  /** An open top (brick-scene.ts BRICK_OPEN_TOP_HEADROOM): the box's y is the lattice's, its top brick layer is the
   * headroom's last, and liquid there latches (setMark). Absent: closed. */
  readonly openTop?: boolean;
  /** An open world (brick-scene.ts BRICK_OPEN_WORLD_MARGIN): the lattice's x and z sides are the margin's, its outer
   * brick layers are the margin's last, and liquid there latches (setMark). Absent: the sides are the scene's walls. */
  readonly openSides?: boolean;
  /** The static mask's tiles (brick-static-tiles.ts): two bit planes in dir, closed and inexact, a bit a lattice tile.
   * A closed tile is the box rule's solid (resolveBox). Absent: the box rule alone (the text unchanged). */
  readonly staticTiles?: boolean;
  /** The grid's wall view: the scene's statics have terrain or a procedural boundary, so lWall
   * (levelset-kernels.wgsl.ts) runs, and between it and the next step's advection the PHI channel's PHI1 of a NEAR_SOLID
   * F brick holds the liquid continued through the walls' contact layer, which the pressure reads in place of PHI
   * (brickOwnerWGSL view). Absent: PHI1 is the level set's scratch alone (the text unchanged). */
  readonly wallView?: boolean;
  /** A detail engine's coupling to its parent (brick-detail.wgsl.ts): the relaxation shell's hooks and the parent's
   * nodes in `src`. Absent: no hook (the text unchanged). */
  readonly detail?: BrickDetailLayout;
  /** Calm columns (lane H; brick-calm.wgsl.ts): the set's calm records (CALM_WORDS a C slot), C_HF's capacity and the
   * HF branch of setLists. Absent: none of them (the text unchanged but for the ABI's constants). true: the
   * certificate (brick-calm.wgsl.ts CALM_CERT) demotes and promotes the columns at every head; "manual": no
   * certificate, the requests are the caller's (tests and tools). */
  readonly calm?: boolean | "manual";
  /** The vertical-Galerkin column (lane C1; brick-column.wgsl.ts, column-vgc-model.ts): the calm slabs' pages carry
   * the VGC-3 column state (COL_WORDS a C slot, on the slab's base page) in place of the slab's 4h velocity.
   * Requires `calm`. Absent: no record and no constant (the text unchanged). */
  readonly column?: boolean;
}

/** Words a C slot of the calm records (brick-calm.wgsl.ts CALM). */
export const CALM_WORDS = 136;
/** The column record (BrickLayoutOptions.column), a C slot, used on a slab's base page; a 4h column c = z * 8 + x of
 * the page: Q the +x (c) and +z (64 + c) face velocities dpsi/dx, CHI the modes (3 c + m), the _PREV words their
 * values a step back (the kick's extrapolation), COEF COL_COEF_WORDS a column (brick-column.wgsl.ts), PAGE the page's
 * reduction partials (COL_PAGE_WORDS). */
export const COL = { Q: 0, Q_PREV: 128, CHI: 256, CHI_PREV: 448, COEF: 640, PAGE: 640 + 64 * 100 } as const;
/** The column record's modes (column-vgc-model.ts VGC_KAPPAS). */
export const COL_MODES = 3;
export const COL_COEF_WORDS = 100;
export const COL_PAGE_WORDS = 16;
export const COL_WORDS = COL.PAGE + COL_PAGE_WORDS;
/** The column solve's global scalars (brick-column.wgsl.ts COLG), on a layout with `column`. */
export const COL_GLOBAL_WORDS = 64;
if (COL.PAGE !== COL.COEF + 64 * COL_COEF_WORDS) throw new Error("COL.PAGE follows the coefficients");
/** Words a node of the column multigrid's levels 1.. (pressure-column.wgsl.ts MG_NODE). */
export const COL_MG_NODE_WORDS = 40;
/** The column multigrid's level widths in nodes (pressure-column.wgsl.ts): level 0 the box's 4h columns, each next
 * level 2 x 2 aggregated (rounded up), the last (dense) level the first with at most 48 unknowns (3 a node: its
 * in-place Gauss-Jordan holds 48 x 49 floats in workgroup memory, inside WebGPU's 16 KB minimum). */
export function colMgLevels(box: readonly number[]): [number, number][] {
  const w: [number, number][] = [[box[0]! / 4, box[2]! / 4]];
  while (3 * w[w.length - 1]![0] * w[w.length - 1]![1] > 48) { const [x, z] = w[w.length - 1]!; w.push([Math.ceil(x / 2), Math.ceil(z / 2)]); }
  return w;
}
/** Words of the column multigrid's levels 1.. (COL_MG_NODE_WORDS a node) and the dense level's inverse. */
export function colMgWords(box: readonly number[]): number {
  const w = colMgLevels(box), top = w[w.length - 1]!, n = 3 * top[0] * top[1];
  return w.slice(1).reduce((a, [x, z]) => a + COL_MG_NODE_WORDS * x * z, 0) + n * n;
}

const align64 = (n: number) => Math.ceil(n / 64) * 64;
const pow2AtLeast = (n: number) => { let p = 1; while (p < n) p *= 2; return p; };

/** The window in pages an axis: a power of two, at least the lattice's pages plus one (the skirt). */
export function windowPages(lattice: readonly number[]): [number, number, number] {
  const w = lattice.map(n => pow2AtLeast(Math.floor(n / 32) + 1)) as [number, number, number];
  if (w.some(n => n > WINDOW_MAX_PAGES)) throw new Error(`Brick engine: a window of ${w.join("x")} pages, over ${WINDOW_MAX_PAGES} an axis`);
  return w;
}

/** Whether the lattice is padded past the box (BrickLayoutOptions.box). */
export const boxPadded = (L: Pick<BrickLayout, "lattice" | "box">) => L.box.some((n, a) => n !== L.lattice[a]);
/**
 * The box hook (M3 padding): the WGSL vec3i of the box rule's walls, for a kernel that puts a wall plane at the
 * domain's high faces. It is "NB_LATTICE" where the box is the lattice, so an unpadded scene's text is byte-identical,
 * and "NB_BOX" (brickAbiWGSL emits it) where the lattice is padded to whole pages. A wall is at the box exactly once:
 * a kernel that reads this for its walls has none at the storage edge as well. Its low faces are 0 either way.
 */
export const boxWGSL = (L: Pick<BrickLayout, "lattice" | "box">) => boxPadded(L) ? "NB_BOX" : "NB_LATTICE";
/** The token a module-level WGSL string writes for the walls (brickOwnerWGSL({ box: BOX_TOKEN }), a kernel's own wall
 * planes); a kernel builder resolves it with its layout (resolveBox). An unresolved token fails at engine creation. */
export const BOX_TOKEN = "NB_WALL_BOX";
// With the static tiles (BrickLayout.staticTiles) a closed tile is a wall to the 4h tier: its tile test
// (nbTileInWallBox) and its cell test (nbInWallC: a cell read for its 4h tile's data) read it (nbTileInWallS,
// nbInWallS). The full-resolution tier's cell test (nbInWallBox) keeps the box: its cells see the voxels through the
// mask. Without the static tiles nbInWallC is nbInWallBox.
// A detail engine's walls are its mask's too (brick-detail.wgsl.ts): a cell of an inactive mask tile is past the box
// (nbInDtl, nbInDtlC, nbTileInDtl), and nbInDtlBox / nbTileInDtlBox name the container's own test.
export const resolveBox = (L: Pick<BrickLayout, "lattice" | "box"> & { readonly staticTiles?: boolean; readonly detail?: BrickDetailLayout }, code: string) => {
  const cell = boxPadded(L) ? "nbInBox(" : "nbInLattice(", tile = L.staticTiles ? "nbTileInWallS(" : boxPadded(L) ? "nbTileInBox(" : "nbTileInLattice(";
  const plain = code.replaceAll(BOX_TOKEN, boxWGSL(L));
  if (!L.detail) return plain.replaceAll("nbInWallBox(", cell).replaceAll("nbInWallC(", L.staticTiles ? "nbInWallS(" : cell).replaceAll("nbTileInWallBox(", tile);
  return plain.replaceAll("nbInWallBox(", "nbInDtl(").replaceAll("nbInWallC(", "nbInDtlC(").replaceAll("nbTileInWallBox(", "nbTileInDtl(")
    .replaceAll("nbInDtlBox(", cell).replaceAll("nbInDtlBoxC(", L.staticTiles ? "nbInWallS(" : cell).replaceAll("nbTileInDtlBox(", tile);
};

/** The ABI's concrete layout for one scene: every region's word offset and every buffer's size. */
export class BrickLayout {
  readonly cap: Required<BrickCapacities>;
  readonly lattice: readonly [number, number, number];
  /** NB_PHI_FAR in h (BrickLayoutOptions.farPhi). */
  readonly farPhi: number;
  /** The box rule's box (BrickLayoutOptions.box): the walls. The lattice is storage; a wall is at the box, once. */
  readonly box: readonly [number, number, number];
  readonly staticTiles: boolean;
  /** BrickLayoutOptions.wallView. */
  readonly wallView: boolean;
  /** BrickLayoutOptions.openTop. */
  readonly openTop: boolean;
  /** BrickLayoutOptions.detail. */
  readonly detail?: BrickDetailLayout;
  /** BrickLayoutOptions.calm: the calm records and kernels (true or "manual"). */
  readonly calm: boolean;
  /** BrickLayoutOptions.calm true: the certificate runs at every head. */
  readonly calmCert: boolean;
  /** BrickLayoutOptions.column. */
  readonly column: boolean;
  /** BrickLayoutOptions.openSides. */
  readonly openSides: boolean;
  readonly window: readonly [number, number, number];
  readonly windowBits: readonly [number, number, number];
  /** BrickLayoutOptions.apic. */
  readonly apic: boolean;
  readonly particleStride: number;
  /** set buffer regions (words). */
  readonly set: {
    readonly ring: number; readonly freeF: number; readonly freeC: number; readonly freeB: number; readonly freeK: number;
    /** boundF: BOUND_WORDS an F slot (the signed per-axis velocity bound); boundC: a word a C slot. */
    readonly markF: number; readonly markC: number; readonly cand: number; readonly boundF: number; readonly boundC: number;
    readonly binStart: number; readonly binCount: number; readonly binCursor: number;
    /** The move's liquid cells (pLiquid, 16 words an F slot, bit l cell l: fgLiquidCell of the opening φ). */
    readonly pLiquid: number;
    /** Tiers (§2.5): the census's wanted h tiles (16 words a C slot), lane F's tile occupancy and the census's trigger bits (a word an F slot, bit j tile j). */
    readonly want: number; readonly tileOcc: number; readonly trig: number;
    /** setTransfer's listed tiles: 2 words an entry (C slot << 9 | tile, flags), cap.t entries. */
    readonly tlist: number;
    readonly lists: readonly number[]; readonly listCap: readonly number[];
    /** The 4h tiles' far-air gate (16 words a C slot, bit j tile j): written by lcClear, read by the next step's advect (§5.4). */
    readonly airGate: number;
    /** The release port (§5.4): the tiles' reach words (512 words a C slot each: nrReach's local, the spread's two
     * halves; the final is reach1), the step they were made for (a word a C slot: ring step + 1), and the released wall
     * face tiles (384 words a C slot, 64 a face direction). */
    readonly reach0: number; readonly reach1: number; readonly reachStep: number; readonly wallTile: number;
    /** The particle support (§5.4): PSUPPORT_WORDS an F slot, accumulated by F's pJoin, read and cleared by the head's resMark. */
    readonly psupport: number;
    /** censusDecide's candidate bricks a page (CAND_MASK_WORDS a C slot, bit e of the 6^3 bricks about it): set by atomicOr, so
     * each is listed once a page across the page's eight workgroups; cleared by censusImportance. */
    readonly candMask: number;
    /** The active class (ACT): a word an F slot, written by setMark and the head's setLists, zeroed by setClaimBricks. */
    readonly act: number;
    /** lcRetire's listed vertices (levelset-coarse.wgsl.ts lcRetireLong): 512 words a C slot, an entry a C vertex
     * (C slot << 10 | vertex << 1 | coarse), lcRetire's appends in any order. */
    readonly lcLong: number;
    /** lcRetireLong's deferred entries (levelset-coarse.wgsl.ts lcProj, lcScan): 4 words each (the list word, the
     * start flags, the projections' and the scan's distances as f32 bits under atomicMin), LC_SCAN_PER_C a C slot. */
    readonly lcScan: number;
    /** The calm records (brick-calm.wgsl.ts CALM): CALM_WORDS a C slot, on a layout with `calm` (else none). */
    readonly calm: number;
    /** The column records (COL): COL_WORDS a C slot, on a layout with `column` (else none). */
    readonly col: number;
    /** The column solve's global scalars (COL_GLOBAL_WORDS), on a layout with `column` (else none). */
    readonly colGlobal: number;
    /** The column multigrid's levels (colMgWords of the box), on a layout with `column` (else none). */
    readonly colMg: number;
    /** The release spread's targets (§5.4; levelset-release.wgsl.ts nrMark): 3 words a C slot, word k the ring step + 1 where
     * this step's spread pass k (x, y, z) writes the page (the readers' pages dilated by the passes' windows). */
    readonly reachMark: number;
    readonly words: number;
  };
  /** dir buffer regions (words). */
  readonly dir: { readonly page: number; readonly child: number; readonly flat: number; readonly frec: number; readonly crec: number; readonly cmask: number; readonly closed: number; readonly inexact: number; readonly dtl: number; readonly words: number };
  /** Words of each pool. */
  readonly poolWords: Readonly<Record<PoolName, number>>;
  readonly partsWords: number;
  /** setTransfer's face scratch: 384 floats a listed tile and face channel (U, US): positive faces, then low-wall rows. */
  readonly xferWords: number;

  constructor(options: BrickLayoutOptions) {
    const { f, c, b, k, particles } = options;
    for (const [name, v] of Object.entries({ f, c, b, k, particles }))
      if (!Number.isInteger(v) || v < (name === "b" || name === "k" ? 0 : 1)) throw new Error(`Brick engine: capacity ${name} = ${v}`);
    if (f >= SLOT_MASK || c >= SLOT_MASK) throw new Error("Brick engine: slot capacity over 2^29");
    const t = options.t ?? 2 * f;
    if (!Number.isInteger(t) || t < 1) throw new Error(`Brick engine: capacity t = ${t}`);
    this.cap = { f, c, b, k, particles, t };
    this.lattice = [...options.lattice] as [number, number, number];
    this.farPhi = options.farPhi ?? phiFar(options.lattice);
    this.box = [...(options.box ?? options.lattice)] as [number, number, number];
    this.staticTiles = options.staticTiles === true;
    this.wallView = options.wallView === true;
    this.openTop = options.openTop === true;
    if (options.detail) this.detail = options.detail;
    this.openSides = options.openSides === true;
    this.calm = options.calm === true || options.calm === "manual";
    this.calmCert = options.calm === true;
    this.column = options.column === true;
    if (this.column && !this.calm) throw new Error("Brick engine: the column layout needs the calm records (BrickLayoutOptions.calm)");
    if (this.openSides && this.box.some((n, a) => a !== 1 && n !== this.lattice[a])) throw new Error(`Brick engine: an open world's box ${this.box.join("x")} holds the lattice's sides ${this.lattice.join("x")}`);
    if (this.openTop && this.box[1] !== this.lattice[1]) throw new Error(`Brick engine: an open top's box ${this.box.join("x")} holds the lattice's height ${this.lattice[1]}`);
    if (this.box.some((n, a) => !Number.isInteger(n) || n < 1 || n > this.lattice[a]!)) throw new Error(`Brick engine: box ${this.box.join("x")} is not inside the lattice ${this.lattice.join("x")}`);
    this.window = windowPages(options.lattice);
    this.windowBits = this.window.map(n => Math.log2(n)) as [number, number, number];
    // fgPack (fluid-grid.wgsl.ts) packs a cell's coordinates in one word, each axis its window's cell bits.
    if (this.windowBits.reduce((a, b) => a + b, 0) + 15 > 32) throw new Error(`Brick engine: a window of ${this.window.join("x")} pages packs a cell in more than 32 bits (fgPack)`);
    this.apic = options.apic === true;
    this.particleStride = nbfParticleStride(this.apic);
    let at = HEADER_WORDS;
    const take = (n: number) => { const o = at; at += align64(n); return o; };
    const ring = take(RING_SLOTS * RING_WORDS);
    const freeF = take(f), freeC = take(c), freeB = take(Math.max(b, 1)), freeK = take(Math.max(k, 1));
    const markF = take(f), markC = take(c), cand = take(f), boundF = take(BOUND_WORDS * f), boundC = take(c);
    const binStart = take(f), binCount = take(f), binCursor = take(f);
    const pLiquid = take(16 * f);
    const want = take(CMASK_WORDS * c), tileOcc = take(f), trig = take(f), tlist = take(2 * t);
    const listCap: number[] = [], lists: number[] = [];
    for (let j = 0; j < LIST_SLOTS; j++) {
      const kind = listKind(j), n = j > LAST_LIST || ((j === LIST.C_HF || j === LIST.C_VEL) && !this.calm) ? 0 : kind === "F" ? f : kind === "C" ? c : b;
      listCap.push(n); lists.push(take(Math.max(n, 1)));
    }
    const airGate = take(CMASK_WORDS * c);
    const reach0 = take(512 * c), reach1 = take(512 * c), reachStep = take(c), wallTile = take(384 * c);
    const psupport = take(PSUPPORT_WORDS * f);
    const candMask = take(CAND_MASK_WORDS * c);
    const act = take(f);
    const lcLong = take(512 * c);
    const lcScan = take(4 * LC_SCAN_PER_C * c);
    const calm = take(this.calm ? CALM_WORDS * c : 0);
    const col = take(this.column ? COL_WORDS * c : 0), colGlobal = take(this.column ? COL_GLOBAL_WORDS : 0), colMg = take(this.column ? colMgWords(this.box) : 0);
    const reachMark = take(3 * c);
    this.set = { ring, freeF, freeC, freeB, freeK, markF, markC, cand, boundF, boundC, binStart, binCount, binCursor, pLiquid, want, tileOcc, trig, tlist, lists, listCap, airGate, reach0, reach1, reachStep, wallTile, psupport, candMask, act, lcLong, lcScan, calm, col, colGlobal, colMg, reachMark, words: at };
    const pageWords = this.window[0] * this.window[1] * this.window[2];
    let d = 0;
    const dtake = (n: number) => { const o = d; d += align64(n); return o; };
    // FLAT (brick-abi.md §3): the walk page -> child resolved, a word a window brick (the window in bricks, 4 W an
    // axis, toroidal as the page window): the F slot, or NONE. 64 words a page word: it scales with the page table,
    // never the lattice. It lies before CMASK, so the build's NONE fill covers it.
    const page = dtake(pageWords), child = dtake(CHILD_WORDS * c), flat = dtake(CHILD_WORDS * pageWords), frec = dtake(RECORD_WORDS * f), crec = dtake(RECORD_WORDS * c), cmask = dtake(CMASK_WORDS * c);
    // The static tiles' two planes (closed, then inexact), each a bit a lattice tile.
    const plane = Math.ceil(this.lattice.reduce((a, n) => a * Math.ceil(n / 4), 1) / 32);
    const closed = this.staticTiles ? dtake(2 * plane) : 0;
    // A detail engine's mask planes (brick-detail.wgsl.ts DETAIL_PLANES: on, fresh, core), each a bit a mask tile.
    const dtl = this.detail ? dtake(DETAIL_PLANES * brickDetailPlaneWords(this.detail)) : 0;
    this.dir = { page, child, flat, frec, crec, cmask, closed, inexact: closed + (this.staticTiles ? plane : 0), dtl, words: d };
    const fc = (n: number) => n * BRICK_STRIDE * (f + c);
    const cOnly = (pool: PoolName) => (POOLS_C[pool]?.length ?? 0) * BRICK_STRIDE * c;
    this.poolWords = { vel: fc(POOLS.vel.length), phi: fc(POOLS.phi.length), pres: fc(POOLS.pres.length) + cOnly("pres"), cut: POOLS.cut.length * BRICK_STRIDE * Math.max(k, 1) + Math.max(k, 1) };
    this.partsWords = 2 * particles * this.particleStride;
    this.xferWords = 2 * 384 * t;
  }

  /** The cut pool's BMASK region (A1): one word a K slot, after the channels. */
  get cutBmask(): number { return POOLS.cut.length * this.cap.k * BRICK_STRIDE; }

  /** A channel's first word in its pool (brick-abi.md §2.2). */
  base(pool: PoolName, kind: "F" | "C" | "K", channel: string): number {
    const names: readonly string[] = POOLS[pool], ch = names.indexOf(channel);
    const co = POOLS_C[pool]?.indexOf(channel) ?? -1;
    if (ch < 0 && co >= 0) {
      if (kind !== "C") throw new Error(`Brick engine: channel ${channel} of pool ${pool} is C-only`);
      return names.length * (this.cap.f + this.cap.c) * BRICK_STRIDE + co * this.cap.c * BRICK_STRIDE;
    }
    if (ch < 0) throw new Error(`Brick engine: no channel ${channel} in pool ${pool}`);
    if (pool === "cut") { if (kind !== "K") throw new Error("Brick engine: the cut pool is K-indexed"); return ch * this.cap.k * BRICK_STRIDE; }
    if (kind === "K") throw new Error(`Brick engine: pool ${pool} has no K region`);
    return kind === "F" ? ch * this.cap.f * BRICK_STRIDE : names.length * this.cap.f * BRICK_STRIDE + ch * this.cap.c * BRICK_STRIDE;
  }

  pageIndex(px: number, py: number, pz: number): number {
    const [wx, wy, wz] = this.window, [bx, by] = this.windowBits;
    return (px & (wx - 1)) | ((py & (wy - 1)) << bx) | ((pz & (wz - 1)) << (bx + by));
  }

  /** Brick b's FLAT word (nbFlatIndex): b in the window of bricks (4 W an axis, toroidal), x fastest. */
  flatIndex(bx: number, by: number, bz: number): number {
    const [wx, wy, wz] = this.window, [ex, ey] = this.windowBits;
    return this.dir.flat + ((bx & (4 * wx - 1)) | ((by & (4 * wy - 1)) << (ex + 2)) | ((bz & (4 * wz - 1)) << (ex + ey + 4)));
  }

  /** FLAT words that differ from the walk page -> child (0 when the writers kept it): brick-abi.md §3. */
  flatMismatches(dir: Uint32Array): { count: number; first?: string } {
    const d = this.dir, [wx, wy, wz] = this.window, [ex, ey] = this.windowBits;
    let count = 0, first: string | undefined;
    for (let pi = 0; pi < wx * wy * wz; pi++) {
      const pw = dir[d.page + pi]!, px = pi & (wx - 1), py = (pi >> ex) & (wy - 1), pz = pi >> (ex + ey);
      for (let bl = 0; bl < CHILD_WORDS; bl++) {
        let walk = NONE;
        if (pw < SEAM) { const ch = dir[d.child + CHILD_WORDS * pw + bl]!; if (ch < SEAM) walk = ch; }
        const flat = dir[this.flatIndex(4 * px + (bl & 3), 4 * py + ((bl >> 2) & 3), 4 * pz + (bl >> 4))]!;
        if (flat !== walk) { count++; first ??= `page ${pi} brick ${bl}: flat ${flat}, walk ${walk}`; }
      }
    }
    return first === undefined ? { count } : { count, first };
  }

  /** Bytes the engine's core buffers take (set, dir, args, pools, particle banks). */
  get bytes(): number {
    return 4 * (this.set.words + this.dir.words + ARGS.WORDS + Object.values(this.poolWords).reduce((a, b) => a + b, 0) + this.partsWords + this.xferWords);
  }
}

export const brickKey = (bx: number, by: number, bz: number) => ((bx & 1023) | ((by & 1023) << 10) | ((bz & 1023) << 20)) >>> 0;
export const brickKeyCoord = (key: number): [number, number, number] => [key & 1023, (key >>> 10) & 1023, (key >>> 20) & 1023];
export const brickLocal = (bx: number, by: number, bz: number) => (bx & 3) | ((by & 3) << 2) | ((bz & 3) << 4);
export const cellLocal = (x: number, y: number, z: number) => (x & 7) | ((y & 7) << 3) | ((z & 7) << 6);
/** Neighbour index of an offset in (-1..1)^3. */
export const neighbourIndex = (dx: number, dy: number, dz: number) => (dx + 1) + 3 * (dy + 1) + 9 * (dz + 1);

export interface BrickAbiWGSLOptions {
  /** The set buffer's WGSL name, and whether this module binds it as array<atomic<u32>>. */
  readonly set?: { readonly name: string; readonly atomic: boolean };
  /** The dir buffer's WGSL name, and whether atomic. */
  readonly dir?: { readonly name: string; readonly atomic: boolean };
}

const u = (n: number) => `${n >>> 0}u`;

/** The ABI's constants and accessors for a kernel module. Declares no bindings:
 * the module declares set and dir under the names given here. */
export function brickAbiWGSL(layout: BrickLayout, options: BrickAbiWGSLOptions = {}): string {
  const L = layout, s = L.set, d = L.dir;
  const ld = (buf: { name: string; atomic: boolean }, at: string) => buf.atomic ? `atomicLoad(&${buf.name}[${at}])` : `${buf.name}[${at}]`;
  const lines: string[] = [];
  const c = (name: string, v: number) => lines.push(`const ${name}:u32=${u(v)};`);
  c("NB_STRIDE", BRICK_STRIDE); c("NB_NONE", NONE); c("NB_SEAM", SEAM); c("NB_BULK", BULK); c("NB_CLAIM", CLAIM); c("NB_SLOT_MASK", SLOT_MASK);
  c("NB_FCAP", L.cap.f); c("NB_CCAP", L.cap.c); c("NB_BCAP", L.cap.b); c("NB_KCAP", L.cap.k); c("NB_PCAP", L.cap.particles);
  c("NB_PSTRIDE", L.particleStride); c("NB_FOLD", FOLD);
  lines.push(`const NB_LATTICE:vec3i=vec3i(${L.lattice.join(",")});`);
  lines.push(`const NB_BRICKS:vec3i=vec3i(${bricksPerAxis(L.lattice).join(",")});`);
  // The box (the walls) only where it is not the lattice: an unpadded scene's text is unchanged (boxWGSL names it).
  if (boxPadded(L)) lines.push(`const NB_BOX:vec3i=vec3i(${L.box.join(",")});\nfn nbInBox(c:vec3i)->bool{return all(c>=vec3i(0))&&all(c<NB_BOX);}\nfn nbTileInBox(t:vec3i)->bool{return all(t>=vec3i(0))&&all(4*t<NB_BOX);}`);
  lines.push(`const NB_PHI_AIR:f32=${PHI_AIR.toFixed(1)};`);
  lines.push(`const NB_PHI_AIR_C:f32=${PHI_AIR_C.toFixed(1)};`);
  // φ (h) where nothing is stored: the old vertex field's empty value, fluidLatticeFarPhi (the lattice's largest
  // extent; lib/core/initial-liquid-lattice.ts), in h. Stored air is NB_PHI_AIR on F, NB_PHI_AIR_C on C (setInit).
  lines.push(`const NB_PHI_FAR:f32=${L.farPhi.toFixed(1)};`);
  lines.push(`const NB_TRACE_CELLS:u32=${traceCells(L.lattice)}u;`);
  lines.push(`const NB_REACH_MARGIN:f32=${REACH_MARGIN.toFixed(1)};`);
  c("NB_KEY_PAGE", KEY_PAGE);
  lines.push(`const NB_WINDOW:vec3u=vec3u(${L.window.map(n => u(n)).join(",")});`);
  lines.push(`const NB_WINDOW_BITS:vec3u=vec3u(${L.windowBits.map(n => u(n)).join(",")});`);
  for (const [name, v] of Object.entries(H)) c(`NB_H_${name}`, v);
  for (const [name, v] of Object.entries(FAIL)) c(`NB_FAIL_${name}`, v);
  for (const [name, v] of Object.entries(STATE)) c(`NB_STATE_${name}`, v);
  for (const [name, v] of Object.entries(F_CLASS)) c(`NB_CLASS_${name}`, v);
  // The held pages' class (the census keeps their words): DEEP, and on a calm layout HF (brick-calm.wgsl.ts).
  c("NB_CLASS_HOLD", F_CLASS.DEEP | (L.calm ? F_CLASS.HF : 0));
  c("NB_CLASS_K_HOLD", K_HOLD); c("NB_CUT_BMASK", L.cutBmask);
  for (const [name, v] of Object.entries(REC)) c(`NB_REC_${name}`, v);
  for (const [name, v] of Object.entries(FLAG)) c(`NB_FLAG_${name}`, v);
  for (const [name, v] of Object.entries(LIST)) c(`NB_LIST_${name}`, v);
  for (const [name, v] of Object.entries(ARGS)) c(`NB_ARGS_${name}`, v);
  for (const [name, v] of Object.entries(RING)) c(`NB_RING_${name}`, v);
  for (const [name, v] of Object.entries(RING_FLAG)) c(`NB_RING_FLAG_${name}`, v);
  for (const [name, v] of Object.entries(BODY_FLAG)) c(`NB_BODY_FLAG_${name}`, v);
  c("NB_RING_BASE", s.ring); c("NB_RING_WORDS", RING_WORDS);
  c("NB_S_FREE_F", s.freeF); c("NB_S_FREE_C", s.freeC); c("NB_S_FREE_B", s.freeB); c("NB_S_FREE_K", s.freeK);
  c("NB_S_MARK_F", s.markF); c("NB_S_MARK_C", s.markC); c("NB_S_CAND", s.cand); c("NB_S_BOUND_F", s.boundF); c("NB_BOUND_WORDS", BOUND_WORDS); c("NB_S_BOUND_C", s.boundC);
  c("NB_S_BIN_START", s.binStart); c("NB_S_BIN_COUNT", s.binCount); c("NB_S_BIN_CURSOR", s.binCursor); c("NB_S_P_LIQUID", s.pLiquid);
  c("NB_S_WANT", s.want); c("NB_S_TILE_OCC", s.tileOcc); c("NB_S_TRIG", s.trig); c("NB_S_TLIST", s.tlist); c("NB_TCAP", L.cap.t); c("NB_S_AIR_GATE", s.airGate);
  c("NB_S_REACH0", s.reach0); c("NB_S_REACH1", s.reach1); c("NB_S_REACH_STEP", s.reachStep); c("NB_S_WALL_TILE", s.wallTile);
  c("NB_S_PSUPPORT", s.psupport); c("NB_S_CAND_MASK", s.candMask); c("NB_CAND_MASK_WORDS", CAND_MASK_WORDS); c("NB_PSUPPORT_WORDS", PSUPPORT_WORDS); c("NB_KEY_CLAIMED", KEY_CLAIMED);
  c("NB_S_LC_LONG", s.lcLong); c("NB_LC_LONG_CAP", 512 * L.cap.c);
  c("NB_S_LC_SCAN", s.lcScan); c("NB_LC_SCAN_CAP", LC_SCAN_PER_C * L.cap.c);
  if (L.calm) { c("NB_S_CALM", s.calm); c("NB_CALM_WORDS", CALM_WORDS); }
  if (L.column) { c("NB_S_COL", s.col); c("NB_COL_WORDS", COL_WORDS); for (const [name, v] of Object.entries(COL)) c(`NB_COL_${name}`, v); c("NB_COL_COEF_WORDS", COL_COEF_WORDS); c("NB_S_COL_GLOBAL", s.colGlobal); c("NB_S_COL_MG", s.colMg); }
  c("NB_S_REACH_MARK", s.reachMark);
  c("NB_S_ACT", s.act); for (const [name, v] of Object.entries(ACT)) c(`NB_ACT_${name}`, v); c("NB_ACT_DILATION", ACT_DILATION);
  lines.push(`const NB_S_LIST=array<u32,${LIST_SLOTS}>(${s.lists.map(u).join(",")});`);
  lines.push(`const NB_S_LIST_CAP=array<u32,${LIST_SLOTS}>(${s.listCap.map(u).join(",")});`);
  c("NB_D_PAGE", d.page); c("NB_D_CHILD", d.child); c("NB_D_FLAT", d.flat); c("NB_D_FREC", d.frec); c("NB_D_CREC", d.crec); c("NB_D_CMASK", d.cmask);
  if (L.staticTiles) { c("NB_D_CLOSED", d.closed); c("NB_D_INEXACT", d.inexact); }
  if (L.detail) { c("NB_D_DTL", d.dtl); c("NB_FLAG_DTL_OUT", FLAG_DTL_OUT); }
  for (const pool of Object.keys(POOLS) as PoolName[]) {
    for (const ch of POOLS[pool]) {
      if (pool === "cut") c(`NB_${pool.toUpperCase()}_${ch}`, L.base(pool, "K", ch));
      else { c(`NB_${pool.toUpperCase()}_F_${ch}`, L.base(pool, "F", ch)); c(`NB_${pool.toUpperCase()}_C_${ch}`, L.base(pool, "C", ch)); }
    }
    for (const ch of POOLS_C[pool] ?? []) c(`NB_${pool.toUpperCase()}_C_${ch}`, L.base(pool, "C", ch));
  }
  lines.push(/* wgsl */`
// A slot's word of a channel (base: a channel constant above).
fn nbAt(base:u32,slot:u32,local:u32)->u32{return base+NB_STRIDE*slot+local;}
fn nbLocal(c:vec3i)->u32{return u32((c.x&7)|((c.y&7)<<3u)|((c.z&7)<<6u));}
fn nbLocalCoord(l:u32)->vec3i{return vec3i(i32(l&7u),i32((l>>3u)&7u),i32(l>>6u));}
fn nbBrickLocal(b:vec3i)->u32{return u32((b.x&3)|((b.y&3)<<2u)|((b.z&3)<<4u));}
// A page's brick at brickLocal j (nbBrickLocal inverted), from the page's first brick.
fn nbBrickOfLocal(j:u32)->vec3u{return vec3u(j&3u,(j>>2u)&3u,j>>4u);}
fn nbKey(b:vec3i)->u32{return u32(b.x&1023)|(u32(b.y&1023)<<10u)|(u32(b.z&1023)<<20u);}
fn nbKeyCoord(k:u32)->vec3i{return vec3i(i32(k&1023u),i32((k>>10u)&1023u),i32((k>>20u)&1023u));}
fn nbPageIndex(p:vec3i)->u32{let q=vec3u(p)&(NB_WINDOW-vec3u(1u));return q.x|(q.y<<NB_WINDOW_BITS.x)|(q.z<<(NB_WINDOW_BITS.x+NB_WINDOW_BITS.y));}
fn nbNeighbourIndex(o:vec3i)->u32{return u32((o.x+1)+3*(o.y+1)+9*(o.z+1));}
fn nbNeighbourOffset(n:u32)->vec3i{return vec3i(i32(n%3u),i32((n/3u)%3u),i32(n/9u))-vec3i(1);}
// The fold rule: a list-indirect kernel's group index.
fn nbGroup(wid:vec3u)->u32{return wid.x+NB_FOLD*wid.y;}
// Inside the lattice (the box rule's domain; skirts lie beyond it on a + axis).
fn nbInLattice(c:vec3i)->bool{return all(c>=vec3i(0))&&all(c<NB_LATTICE);}
// A brick coordinate that can hold a slot (vertices 0..lattice, the skirt included).
fn nbBrickInRange(b:vec3i)->bool{return all(b>=vec3i(0))&&all(b<NB_BRICKS);}
`);
  if (options.dir) {
    const D = options.dir;
    lines.push(/* wgsl */`
fn nbPageWord(p:vec3i)->u32{return ${ld(D, "NB_D_PAGE+nbPageIndex(p)")};}
// The C slot of page p, or NB_NONE (air, or a BULK16 page).
fn nbCSlotOfPage(p:vec3i)->u32{let w=nbPageWord(p);return select(NB_NONE,w,w<NB_SEAM);}
fn nbChild(cslot:u32,brickLocal:u32)->u32{return ${ld(D, "NB_D_CHILD+64u*cslot+brickLocal")};}
// Brick b's FLAT word: the walk nbCSlotOfPage then nbChild, resolved (brick-abi.md §3). b in the window of bricks
// (4 NB_WINDOW an axis, toroidal as nbPageIndex), x fastest: 3 masks and 2 shifts, no page index or brickLocal.
fn nbFlatIndex(b:vec3i)->u32{let q=vec3u(b)&(4u*NB_WINDOW-vec3u(1u));return NB_D_FLAT+(q.x|(q.y<<(NB_WINDOW_BITS.x+2u))|(q.z<<(NB_WINDOW_BITS.x+NB_WINDOW_BITS.y+4u)));}
// The F slot of brick b, or NB_NONE: one load of FLAT, which the set's writers keep equal to the walk (setFlatCheck).
// Callers apply the box rule first (no negative coordinates).
fn nbFSlotOfBrick(b:vec3i)->u32{return ${ld(D, "nbFlatIndex(b)")};}
fn nbFSlotOfCell(c:vec3i)->u32{return nbFSlotOfBrick(c>>vec3u(3u));}
fn nbFRec(slot:u32,k:u32)->u32{return ${ld(D, "NB_D_FREC+32u*slot+k")};}
fn nbCRec(slot:u32,k:u32)->u32{return ${ld(D, "NB_D_CREC+32u*slot+k")};}
fn nbFOrigin(slot:u32)->vec3i{return 8*nbKeyCoord(nbFRec(slot,NB_REC_KEY));}
fn nbCOrigin(slot:u32)->vec3i{return 32*nbKeyCoord(nbCRec(slot,NB_REC_KEY));}
// Tile t (C local) of C slot cslot is h-owned.
fn nbTileH(cslot:u32,t:u32)->bool{return ((${ld(D, "NB_D_CMASK+16u*cslot+(t>>5u)")}>>(t&31u))&1u)!=0u;}${L.staticTiles ? `
// The static tiles (brick-static-tiles.ts): bit i = t.x + T.x (t.y + T.y t.z) of a plane. Callers pass a lattice tile.
const NB_TILES:vec3i=(NB_LATTICE+vec3i(3))/4;
fn nbStaticTileBit(plane:u32,t:vec3i)->bool{let i=u32(t.x+NB_TILES.x*(t.y+NB_TILES.y*t.z));return ((${ld(D, "plane+(i>>5u)")}>>(i&31u))&1u)!=0u;}
// A closed tile (every cell a mask voxel): the box rule's solid.
fn nbTileClosed(t:vec3i)->bool{return nbStaticTileBit(NB_D_CLOSED,t);}
// An inexact tile near the voxels: the static need's support.
fn nbTileInexact(t:vec3i)->bool{return nbStaticTileBit(NB_D_INEXACT,t);}
fn nbInWallS(c:vec3i)->bool{return all(c>=vec3i(0))&&all(c<${boxWGSL(L)})&&!nbTileClosed(c>>vec3u(2u));}
fn nbTileInWallS(t:vec3i)->bool{return all(t>=vec3i(0))&&all(4*t<${boxWGSL(L)})&&!nbTileClosed(t);}` : ""}${L.detail ? brickDetailMaskWGSL(L, at => ld(D, at)) : ""}
`);
  }
  if (options.set) {
    const S = options.set;
    lines.push(/* wgsl */`
fn nbSetWord(i:u32)->u32{return ${ld(S, "i")};}
fn nbRing(slot:u32,k:u32)->u32{return ${ld(S, "NB_RING_BASE+NB_RING_WORDS*slot+k")};}
fn nbRingF(slot:u32,k:u32)->f32{return bitcast<f32>(nbRing(slot,k));}
fn nbListCount(k:u32)->u32{return min(${ld(S, "NB_H_LIST_COUNT+k")},NB_S_LIST_CAP[k]);}
fn nbListSlot(k:u32,e:u32)->u32{return ${ld(S, "NB_S_LIST[k]+e")};}
`);
    if (S.atomic) lines.push(/* wgsl */`
fn nbFail(bits:u32,info:u32){if((atomicOr(&${S.name}[NB_H_FAIL],bits)&bits)!=bits){atomicCompareExchangeWeak(&${S.name}[NB_H_FAIL_INFO],0u,info);}}
`);
  }
  return lines.join("\n");
}

/** Indirect argument triple of n workgroups under the fold rule. */
export const foldArgs = (n: number): [number, number, number] => n === 0 ? [0, 1, 1] : [Math.min(n, FOLD), Math.ceil(n / FOLD), 1];
