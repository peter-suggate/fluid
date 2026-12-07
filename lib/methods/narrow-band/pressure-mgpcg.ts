/**
 * Lane P's pool MGPCG: the pressure solver at the slot of brick-abi.md §6.1.
 *
 * Conjugate gradients (Saad 2003, Iterative Methods for Sparse Linear
 * Systems, Alg. 9.1) preconditioned by one symmetric multigrid V-cycle
 * (McAdams, Sifakis & Teran 2010), over an aggregation hierarchy on the
 * engine's own slots. Its Float64 reference is pressure-model.ts with
 * `levels: 8`; tests/pressure-mgpcg.test.ts checks one GPU V-cycle and the
 * converged X against it.
 *
 * Hierarchy (level l aggregates c >> l; Galerkin A_c = P^T A P / OC, OC 2,
 * Braess 1995; an aggregate beside a carried row OC_CARRY_H / OC_CARRY_C,
 * pressure-model.ts):
 * - L0: the F bricks' cells, `pres` (X R Z D Q RHS DIAG K0-2), with two
 *   smoothing planes W0 and W1 in `pmgF`;
 * - L1 (2h): 64 rows an F slot, in `pmgF`;
 * - L2 (4h, a tile), L3 (8h, a brick), L4 (16h) and L5 (32h, a page): 512,
 *   64, 8 and 1 rows a C slot, in `pmgC`. Level 2 holds every tile of a
 *   page, so C rows merge there when the tiers land (design §2.7);
 * - L6 (64h) .. LT: compact rows in `pmgTop`, rebuilt each step by
 *   `pmgCoarsenTop`. LT is the coarsest, at most 64 rows, inverted once a
 *   step by Gauss-Jordan without pivoting (Trottenberg, Oosterlee & Schuller
 *   2001, sec. 2.5; Golub & Van Loan 2013, sec. 4.2): a pivot <= 0 latches
 *   FAIL.PIVOT. T is fixed from the lattice when the solver is built, never
 *   at run time (mgTop): 7 for every catalog scene, more for a lattice whose
 *   L7 could hold more than 64 rows, so no level can overflow.
 *
 * Smoothers (pressure-model.ts):
 * - L0: the staggered block Schwarz of Smith, Bjorstad & Gropp 1996 (ch. 1-2),
 *   as the seep's shiftSmoothKernel: red-black Gauss-Seidel over the bricks,
 *   then over the 8^3 blocks shifted by (4, 0, 4), then the bricks, each block
 *   staged as a 10^3 tile with its halo frozen at the pass's entry. A shifted
 *   block is run by the first of its four bricks (x fastest) whose quadrant in
 *   it holds a row; a block holding no row is not listed (it has nothing to
 *   smooth).
 * - L1-L6: block red-black Gauss-Seidel over blocks of side max(2, 8 >> l).
 * - Post-smoothing applies the adjoint (the same palindromic passes, each
 *   block's colours reversed), so the V-cycle is symmetric positive definite.
 *
 * PCG, one iteration a slot:
 * - The check runs before the V-cycle: `pmgCoarsenTop` opens slot 0 only
 *   when max|r0| is above tolerance, and each slot's `pmgCheck` opens the
 *   next one the same way.
 * - Every residual is the true one, r = b - A (x + alpha p), computed from
 *   x and p rather than by the recurrence r - alpha q (residual replacement
 *   at every iteration, van der Vorst & Ye 2000). The recurrence drifted on
 *   the arena: lane P1's finding, 2026-11-15. The x update itself is applied
 *   by the next slot's `pmgDirection` (before p changes) or by `pmgFinish`.
 * - q = A z + beta q (= A p), so p never needs a halo in its own pass.
 * - Dot products are fixed-order sums: each producer workgroup writes its
 *   partial to its own word and every reader folds the words in index order
 *   (pFixed), so they all see the same value and no float atomic orders it.
 *
 * Gates (P's args region, MG_GATE): F at 512 (the row bricks' G1 or 0), C at 515 (C_ALL's
 * G1 or 0), ONE at 518, the walls' WF and WC at 521 and 524, S at 527 (the shifted blocks,
 * pmgTop SB, for L0's S passes: a workgroup a block, listed once a step by pmgCoarsenTop) and FC at
 * 530 (C_ALL's pages then the row bricks: pmgDirection and pmgUpdate run their h and native halves
 * in one launch). Header words: MG_HEADER.
 *
 * The tolerance is a divergence bound in 1/s: the solve stops when
 * max|r| <= tol h^2, since r = -h^2 div (the bring-up CG's rule). A native
 * row's residual counts over 64, its band equivalent.
 *
 * Composite rows (pressure-composite.wgsl.ts; the Float64 reference is
 * pressure-composite-model.ts). The unknowns are the h rows (pres F) and the
 * native 4h rows (pres C, DIAG > 0). An h row's K[a] couples to the h row
 * c - e_a or to the native row of its tile; its KU[a] to the native row of
 * c + e_a's tile. A native row's K[a] couples to the native row T - e_a, and
 * its seams are its h neighbours' K and KU, gathered (pSeam*), so the matrix
 * is symmetric. A cell of a 4h-owned tile inside an F brick has DIAG 0, and
 * every reader takes its value from pres C (pNatAt), never from its F slot.
 * The hierarchy is the composite model's, A_c = W^-1 P^T A P W^-1 with W 1 on
 * a carried row and, on an aggregated one, sqrt(OC), or sqrt(OC_CARRY_H) on an
 * h aggregate with a child linked to a native row (pmgSetupF's wCarry) and
 * sqrt(OC_CARRY_C) on an L3 or L4 aggregate with a child linked to a DEEP16 row
 * (pmgCoarsenC's wCarryC). So every carried row's link to an aggregate is over
 * sqrt(OC_CARRY_H) (P_SOCCH) or sqrt(OC_CARRY_C) (P_SOCCC):
 * - L0 and L1 smooth the h rows and their 2h aggregates only. A native row is
 *   carried: 0 in pre-smoothing, its L2 EPOST in post-smoothing. An F1 row's
 *   link to a native row is the children's seams over P_SOCCH (L1 KU holds
 *   the upper one).
 * - L2 is every tile: an h tile's aggregate, and a native row unscaled (its
 *   DIAG and native K; the link to an F2 tile below is that tile's L2 KU).
 *   A native row's L2 right side is its residual after the h pre-smoothing,
 *   r + sum_m ch(m) (e0(m) + e1(m/2)/P_SOCCH). L2 smooths in a page kernel
 *   over the page's 2^3 tile blocks, and L2 -> L3 aggregates there.
 * - A native row's z is its L2 EPOST. Its PCG vectors (X R Z D Q) are pres C's,
 *   run by page kernels beside the brick kernels; their dots share pmgRed.
 */
import { ARGS, BRICK_STRIDE, BrickLayout, FOLD, F_CLASS, LIST, brickAbiWGSL } from "./brick-abi";
import { CFG, type BrickBinding, type BrickKernel, type BrickPlacement, declareBindings } from "./brick-kernel";
import type { PressureSolver } from "./brick-pressure-slot";
import { FINE_ORDER, OC, OC_CARRY_C, OC_CARRY_H } from "./pressure-model";
import { P_FLAG, P_WALL_C, pressureCompositeKernels, pressureResolveBox } from "./pressure-composite.wgsl";
import { NP_K } from "./pressure-rows.wgsl";
import { DEEP16_PRES_WGSL, DEEP16_SPLIT, deep16CoreWGSL } from "./pressure-deep16.wgsl";
import { pressureFloatingPlacements } from "./pressure-floating.wgsl";
import { FL_GO, FL_WORDS, pressureFloatingCompositePlacements } from "./pressure-floating-composite.wgsl";
import { BODIES_RO, BODY_CUTS_RO, BODY_MOTORS_RO, PB_MOTOR_WGSL, pbBrickBodiesWGSL, type BrickBodiesFrame } from "./bodies-binding.wgsl";
import { pbBodyCoupleWGSL } from "./bodies-shapes.wgsl";
import { GPU_RIGID_BODY_CAPACITY } from "../../core/rigid-capacity";

const P_WALL0 = P_FLAG.WALL0, WALL_F = P_WALL_C.F.toFixed(1), WALL_C = P_WALL_C.C.toFixed(1);

/** A cell's body words in pmgB's MB_J (pmgBodyJ). A cell beside a pile of boxes with sub-cell gaps touches up to four
 *  (a 2x2 pile's shared corner); a fifth distinct owner at one cell latches UNSUPPORTED 0xb4. */
export const MB_JW = 4;
/** pmgB's MB_J offset (u32 words) for a K pool of kcap slots: K slot k, cell l, word t at MB_J + MB_JW (512 k + l) + t,
 *  each word 0 (none) or a body's quarter face areas with body + 1 in bits 12..16. */
export function mgpcgBodyWordsAt(kcap: number): number {
  const NB = GPU_RIGID_BODY_CAPACITY;
  return 4 * NB + 18 * NB + kcap + 6 * NB * kcap;
}

export const MG_GATE = { F: ARGS.LANE_P, C: ARGS.LANE_P + 3, ONE: ARGS.LANE_P + 6, WF: ARGS.LANE_P + 9, WC: ARGS.LANE_P + 12, S: ARGS.LANE_P + 15, FC: ARGS.LANE_P + 18,
  /** The live lists' indirect arguments (pmgListArgs, from pressureRowsList's counts): HB, HP, ZL (pmgF HBL, HPL, ZLL). */
  HB: ARGS.LANE_P + 21, HP: ARGS.LANE_P + 24, ZL: ARGS.LANE_P + 27,
  /** The wide top's gates (MGPCGOptions.topWide), TW + 3 j: j 0 pmgTopL4's (L5 rows / 8), j = l - 4 the L(l) passes'
   * (L(l + 1) rows / 8: a workgroup an eight parents' blocks), 0 when the slot is closed. */
  TW: ARGS.LANE_P + 30,
  /** The rigid coupling's per-slot passes (pmgBodyGate, after pmgBodyJ): BZ pmgBodyZ's (F_BODY's G1 triple) and BF
   * pmgBodyFold's ([body capacity, 1, 1]) while the solve holds an implicit body, else no workgroup. */
  BZ: ARGS.LANE_P + 96, BF: ARGS.LANE_P + 99,
  /** The native smoothers' pages (pmgCoarsenTop's lists, pmgTop NLP and NLS): NP the pages whose native rows touch no
   * seam (the kernels built without the seam sums), NS those that do; no workgroup when the slot is closed. */
  NP: ARGS.LANE_P + 90, NS: ARGS.LANE_P + 93,
  /** The floating components' launch (pressure-floating-composite.wgsl.ts; pmgSetupClear): C_ALL's pages, then the
   * setup's row bricks. */
  FL: ARGS.LANE_P + 102 } as const;
/** P's header words (set 128..191). */
export const MG_HEADER = {
  OPEN: 128, RMAX: 129, RZ: 130, ALPHA: 131, ITERATIONS: 132, CAPPED: 133, RMAX0: 134, TOTAL: 135,
  N5: 136, N6: 137, N7: 138, RLAST: 139, FLIPS: 140, WALLS: 141, DECIDES: 142, RMAXW: 143,
  /** The step's residual history in 1/s (max|r|/h^2): HIST the initial residual, HIST+1+k after slot k (up to 42 slots). */
  HIST: 144,
  /** The native rows' stop scale (f32, tol / nBound; the old root's nStopScale): the native rows' initial max|r| during
   * the setup (pmgCoarsenC's reduction), then the scale pmgCoarsenTop's gate writes for the slots. */
  NSCALE: 187,
  /** MGPCGOptions.audit: the solve's end against its wall state, 4 words: h wall faces whose state is not their final
   * ghost's complementarity (x + lift >= 0 attached), h wall faces, the same two for native rows. */
  AUDIT: 188,
} as const;
/**
 * A detail engine's encoded slots (PCG iterations at most a step). Its solve meets the parent's prescribed velocity on
 * the mask edge and fresh tiles every step, and its iterations have a tail the parent's 8 cut below tolerance: dam x4
 * budget 32, 181 steps, 15 capped at 8 (mean 4.15), 2 at 16 (mean 4.54), the same frame time (empty slots exit).
 */
export const MG_DETAIL_SLOTS = 16;
/** Slots the history words cover (144..186). */
export const MG_HIST_SLOTS = 42;
/**
 * The stopping tolerance, 1/s: max|div| <= 0.05 over the rows (a native row's over 64), the seep's
 * PRESSURE_TOLERANCE and the old engine's h band target (UNIFORM_PRESSURE_ARENA_RETURNS_RESIDUAL), an
 * absolute max-norm bound as TallCells' (Chentanez & Mueller 2011). The earlier 1e-3 sat below the float32
 * PCG's attainable accuracy on the dam (its true residual stalls at 2e-3 - 1e-2 1/s; Greenbaum 1997), so every
 * dam step ran to the cap.
 */
export const MG_TOLERANCE = 0.05;
/**
 * The walls' default policy: the build's decision at the warm start, a decision at the Jacobi guess (pmgWallsG, before
 * the setup, so it costs no restart), then one re-decision at the first slot's iterate, after which the system is
 * fixed and PCG converges on it. An inexact primal-dual active set (Hintermueller, Ito & Kunisch 2002, the semismooth
 * Newton step taken at an inexact iterate; Chentanez & Mueller 2012 decide between converged solves): each
 * re-decision restarts the Krylov space, and the restarts were the iteration driver. Tiered dam, 30 steps, steps
 * 16-30 (lane P, 2026-11-15; tools/probe-pressure-active-set.ts for the old engine), before the guess: every
 * converged solve deciding, 12.6 its a step and 0% of h wall faces inconsistent with the final x; the build alone,
 * 7.67 its and 15.5%; one re-decision within 10 / 100 / 1000 x tolerance, 9.67 / 8.27 / 7.87 its and 1.5 / 1.6 /
 * 1.5%. The old engine leaves 9-11% of its band wall faces (and up to 36% of native ones) inconsistent.
 * With the guess (24 steps, steps 13-24, the inconsistent share summed over the steps; 2026-11-16): within 1000 x
 * tolerance, 7.50 its (2 runs) and 1.1-1.5%, as the guess's first slot is within 50 1/s only in calm steps; the
 * build alone 6.17 its and 12.2%; the guess's decision alone 6.08 and 8.3%; the guess's decision then one at the
 * first slot (this policy, MG_WALL_LOOSE Infinity) 7.08 and 0.80%; the first slot without the guess's 7.08 (2 runs)
 * and 1.4-1.5%. Without the guess: 8.00 its with 3 steps capped at 8, and 1.26%.
 */
export const MG_WALL_DECISIONS = 1, MG_WALL_LOOSE = Infinity;
/**
 * The native smoothers' plain and seam pages in one launch a smoother by default while the C pool holds at most this
 * many pages (MGPCGOptions.nativeMerge). A launch costs about 3-5 us in situ, gated to zero or not: Dawn validates every
 * indirect dispatch with a one-workgroup dispatch of its own, and a closed slot still encodes all of its launches
 * (docs/plans/gpu-shape/m7-dispatch.md §1). The seam kernels on a plain page are the plain kernels' sums with a zero
 * seam term, at the seam kernels' footprint: 0.09 ms a kernel over the 16x lake's 7623 pages (the A4 split,
 * 2026-12-02), about 12 ns a page, so the merge pays below about 250-400 pages.
 */
export const MG_NATIVE_MERGE_PAGES = 256;
/** L0's Schwarz passes by default (MGPCGOptions.fineOrder). */
export const MG_FINE_ORDER: "BS" | "BSB" = FINE_ORDER;
/** The CG scalars (r.z, p.q) folded once a slot by a one-workgroup kernel each (pmgFoldRZ, pmgFoldPQ) rather than by
 * every workgroup of pmgDirection / pmgUpdate; NB_PCG_FOLD=0 restores the per-workgroup folds (the A/B). */
export const PCG_FOLD1 = !(typeof process !== "undefined" && process.env?.NB_PCG_FOLD === "0");
/**
 * The wide top by default when the C pool exceeds MG_TOP_NARROW_PAGES pages (MGPCGOptions.topWide); at or under it, and
 * with NB_TOP_WIDE=0 at any size, the one-workgroup pmgTopCycle. L5 holds at most a row a C slot, so a pool of at most
 * 1024 pages keeps a lane a row in pmgTopCycle's 1024 lanes, and its one launch beats the wide top's six dependent
 * launches of a few workgroups each: in situ on high-resolution-dam-break s54 (125 pages, L5 ~52 rows), the narrow top
 * cost 0.27 ms a step against the wide's 0.58 (5 live slots); on deep-lake-4x 300 (2759 pages, L5 1536) the wide top
 * stays faster, 0.26 against 0.43 (lane P5, 2026-12-04).
 */
export const MG_TOP_NARROW_PAGES = 1024;
export const MG_TOP_WIDE = !(typeof process !== "undefined" && process.env?.NB_TOP_WIDE === "0");
/** The eight-level top's row caps (L6, L7), and the dense level's at every top: Gauss-Jordan in one workgroup. */
export const MG_ROWS6 = 512, MG_ROWS7 = 64;
/**
 * The compact top's levels, fixed when the solver is built from the lattice (never at run time). Every row lives in a
 * page holding a lattice cell (a row is a liquid cell or a native tile inside the box), so level l >= 5 has at most
 * R_l = prod_a ceil(P_a / 2^(l-5)) rows, P_a = ceil(lattice_a / 32) the lattice's pages. The dense level T is the first
 * l >= 7 with R_T <= MG_ROWS7, so it always fits the inverse.
 * - T = 7 (every catalog scene): L6 holds at most 8 R_7 <= 512 = MG_ROWS6 rows, found by the workgroup hashes; the
 *   eight levels of the original top.
 * - T >= 8 (a lattice wider than 128 pages' worth: the 16x deep lake): L6 .. L(T-1) are smoothed levels at their
 *   bounds R_l, and each level's rows are numbered from a direct table IX_l over its bounded coordinates in pmgTop
 *   (R_l words; too large for the workgroup), in index order. Their counts above L7 are pmgTop's N words.
 */
export interface MGTop {
  /** The dense level (the coarsest). */
  readonly top: number;
  /** Row caps of L6 .. L(top), in order: the smoothed levels' then the dense level's (MG_ROWS7). */
  readonly caps: readonly number[];
  /** T >= 8: each level's coordinate bound, L6 .. L(top) (rows within ceil(P / 2^(l-5)) an axis). */
  readonly bounds?: readonly (readonly [number, number, number])[];
}
export function mgTop(lattice: readonly number[]): MGTop {
  const pages = lattice.map(n => Math.ceil(n / 32));
  const bound = (l: number) => pages.map(p => Math.max(1, Math.ceil(p / 2 ** (l - 5)))) as [number, number, number];
  const rows = (l: number) => bound(l).reduce((a, b) => a * b, 1);
  let top = 7;
  while (rows(top) > MG_ROWS7) top++;
  if (top === 7) return { top, caps: [MG_ROWS6, MG_ROWS7] };
  const levels = Array.from({ length: top - 5 }, (_, k) => 6 + k);
  return { top, caps: levels.map(l => l === top ? MG_ROWS7 : rows(l)), bounds: levels.map(bound) };
}
/** Levels of the hierarchy (L0 .. L(top)): the Float64 reference's `levels` (pressure-model.ts). */
export const mgLevels = (lattice: readonly number[]) => mgTop(lattice).top + 1;
/** pmgTopCycle's workgroup vectors' budget, bytes (of WebGPU's 16 KB minimum maxComputeWorkgroupStorageSize). */
const MG_TOP_WG_BYTES = 16384;
const HS6 = 1024, HS7 = 256;
/**
 * Level channels: D, K0..2 (the lower couplings), B, EPRE, EPOST, KU0..2 (L1 and L2: an aggregate's
 * upper link to a native row). L5's KU0 holds the page's native row count. L2 alone has NC channels: the
 * native rows' own passes at L0 and L1 (pressure-composite-model.ts nativeGS) keep N0 (L0 pre), R1 (the
 * row's L1 RHS), N1 (L1 pre), N1P (L1 post) and N0P (L0 post, the row's z) at the row's L2 index.
 */
const CH = { D: 0, K: 1, B: 4, EPRE: 5, EPOST: 6, KU: 7, N: 10, N0: 10, R1: 11, N1: 12, N1P: 13, N0P: 14, NC: 15 } as const;

/**
 * pmgTop's words. RBN, RB and RBF are the row bricks: the F slots holding an h row (RBF[slot] nonzero, set by pmgSetupF
 * over F_ALL: the mask of the brick's 4x8x4 x-z quadrants that hold a row, which the shifted blocks read), listed in RB (RBN of them) by pmgCoarsenTop. P owns this list and reads no F_LIQ: on the tiered
 * dam 613 of 3492 F bricks hold an h row (the rest are the native tiles' bricks).
 */
export function mgTopLayout(C: number, F: number, top: MGTop = mgTop([0, 0, 0])) {
  let at = 0;
  const take = (n: number) => { const o = at; at += n; return o; };
  const T = top.top, rd = top.caps.at(-1)!, levels: Record<string, number> = {};
  const l5 = { SLOT5: take(C), IDX5: take(C), PAR5: take(C), NBR5: take(6 * C), C5: take(6 * C), D5: take(C), B5: take(C), E5: take(C), F5: take(C), P5: take(C), R5: take(C) };
  // The smoothed levels L6 .. L(T-1), then the dense level T.
  top.caps.slice(0, -1).forEach((r, k) => {
    const l = 6 + k;
    for (const [n, w] of [["KEY", 1], ["PAR", 1], ["NBR", 6], ["C", 6], ["D", 1], ["B", 1], ["E", 1], ["F", 1], ["P", 1], ["R", 1], ["CH", 8]] as const) levels[`${n}${l}`] = take(w * r);
  });
  for (const [n, w] of [["KEY", 1], ["CH", 8], ["B", 1], ["E", 1]] as const) levels[`${n}${T}`] = take(w * rd);
  const t = {
    ...l5, ...levels, INV: take(rd * rd),
    RBN: take(1), RB: take(F), RBF: take(F), SBN: take(1), SB: take(4 * F),
    /** The live lists' counts HB, HP, ZL, RL (pressureRowsList appends, pmgListArgs moves them on and zeroes them). */
    HBN: take(4),
    /**
     * The live lists' certificates, a slot each (pressureRowsList): the brick's key and parent C slot at its last
     * pass, and step + 2 of the last step it left with its zero rows written (ZS) or its FLAGS bits 7-10 clear (FS),
     * 0 when its rows or flags may since be written (it was on HB / HP); the next step (step + 1) finds them so.
     */
    ZK: take(F), ZC: take(F), ZS: take(F), FS: take(F),
    /** pmgPressureDelta's history, a C slot each step parity: the page key and step + 1 of its last publish. */
    PHW: take(4 * C),
    /** DRYL's count (projectF appends, projectDry reads, pmgListArgs zeroes it for the step's projection). */
    DRYN: take(1),
    /**
     * The native smoothers' pages (pmgCoarsenTop, from C_ALL): NLN the two counts, NLP the C_ALL indices of the pages
     * with native rows and no seam face (P_SEAMN 0), NLS those with seam faces. A DEEP16 page (DEEP16_SPLIT) is on
     * neither: pmgDeepPost runs it.
     */
    NLN: take(2), NLP: take(C), NLS: take(C),
    /** The floating components (pressure-floating-composite.wgsl.ts FL_WORDS): the setup's row bricks (pmgListArgs on the
     * live path), then the step's floating components, their rows, the components held by separated walls alone. */
    FL: take(FL_WORDS),
  };
  // T >= 8: the direct tables IX_l (L6 .. LT; a level's bounded coordinates, x fastest: NONE, or the row) and the
  // counts N_l of L8 .. LT (the header holds N5 .. N7).
  const deep: Record<string, number> = {};
  top.bounds?.forEach((b, k) => { deep[`IX${6 + k}`] = take(b[0] * b[1] * b[2]); });
  for (let l = 8; l <= T; l++) deep[`N${l}`] = take(1);
  // The level words by name (KEY6, IX8, N8 ...: the levels mgTop builds), with the fixed ones typed.
  return { ...t, ...deep, words: at } as typeof t & { readonly words: number } & Readonly<Record<string, number | undefined>>;
}

/** pmgF's and pmgC's words (brick-abi.md §2.3: "MG levels above 4h are P's own"). */
export function mgLayout(L: BrickLayout) {
  const F = L.cap.f, C = L.cap.c;
  const W0 = 0, W1 = BRICK_STRIDE * F, L1 = 2 * BRICK_STRIDE * F;
  const L2 = 0, L3 = L2 + CH.NC * 512 * C, L4 = L3 + CH.N * 64 * C, L5 = L4 + CH.N * 8 * C;
  // PDELTA (lane E's region heat reads it; brick-abi.md "PDELTA"): 8 words a C slot, the f32 region pressure change of
  // pmgPressureDelta, Delta(p / rho) in m^2/s^2, +Inf unknown. PH: its history, a tile's p / rho a C slot each step parity.
  const PDELTA = L5 + CH.N * C, PH = PDELTA + 8 * C;
  // The seam list (pmgCoarsenC, once a step; every native pass's seam sum reads it), exact f32 integers: a page's
  // native rows' seam faces in tile then face order, SEAML (tile << 3 | face) and SEAMF (the F slot holding the h tile's
  // seam layer across the face), up to 6 a tile; SEAMT a tile's first entry << 3 | its count; SEAMN the page's count.
  const SEAMT = PH + 2 * 512 * C, SEAML = SEAMT + 512 * C, SEAMF = SEAML + 3072 * C, SEAMN = SEAMF + 3072 * C;
  // STG (pmgF) and QSTG (pmgC): a brick's 27-neighbour stage (pStage: F slots, their pages' C slots, native-tile masks)
  // and a page's 27 neighbour pages (qStage), as exact f32 integers (-1 none), written once a step by pmgSetupF over
  // F_ALL and pmgCoarsenC over C_ALL; every slot pass then stages in one load instead of the directory chain.
  // RKU (pmgF): an h cell's upper couplings as pRow reads them (KU[a] to a native row, else the h neighbour's K[a]),
  // 3 x 512 a slot, written once a step by pmgSetupF over F_ALL's live bricks; every L0 pass's pRow then loads its
  // row in one round of independent loads instead of the neighbour slot's chain.
  // FC (pmgF): the face cache of pressure-composite.wgsl.ts (rowsF writes, projectF reads), 7 x BRICK_STRIDE a slot.
  // The live lists (pressureRowsList over F_ALL, once a step, before the solve's setup; mgLive), F slots as exact f32
  // integers in append order: HBL the bricks with an h-owned tile (the h rows' bricks: tileRoots, rowsF, setupF and
  // finish run over it), HPL those with an h-owned tile in the brick or across its lower faces (an h face stored
  // there: projectF runs over it), ZLL the bricks off HB whose zero rows are not certified (pressureRowsZero), RLL
  // those off HP whose FLAGS bits are not (pressureProjectRest), and RLN RL's count. DRY, a word an F slot:
  // projectF's flag of an HP brick with a dry seam face (projectDry's work, pressure-composite.wgsl.ts); DRYL those
  // bricks, F slots in append order (top DRYN their count): projectDry's list.
  const STG = L1 + CH.N * 64 * F, RKU = STG + 81 * F, FC = RKU + 3 * BRICK_STRIDE * F, QSTG = SEAMN + C;
  const HBL = FC + 7 * BRICK_STRIDE * F, HPL = HBL + F, ZLL = HPL + F, RLL = ZLL + F, RLN = RLL + F, DRY = RLN + 1, DRYL = DRY + F;
  return { W0, W1, L1, STG, RKU, FC, HBL, HPL, ZLL, RLL, RLN, DRY, DRYL, fWords: DRYL + F, L2, L3, L4, L5, PDELTA, PH, SEAMT, SEAML, SEAMF, SEAMN, QSTG, cWords: QSTG + 27 * C, top: mgTopLayout(C, F, mgTop(L.lattice)) };
}

/** coarsenD's and directionD's pdDeep16 of the 27 staged pages (qN), once a workgroup (lanes 0..26) in place of a
 * record read a subface; qDeep(p, c) is pdDeep16(qPage(p, c, 3)) for a tile c whose qPage is not NONE. */
const Q_DEEP_WGSL = /* wgsl */`
var<workgroup> qD:array<u32,27>;
fn qDeep(p:vec3i,c:vec3i)->bool{return qD[nbNeighbourIndex((c>>vec3u(3u))-p)]!=0u;}
`;
const setRW: BrickBinding = { name: "set", kind: "rw", type: "array<atomic<u32>>" };
const dirRO: BrickBinding = { name: "dir", kind: "ro", type: "array<u32>" };
const presRW: BrickBinding = { name: "pres", kind: "rw", type: "array<f32>" };
const fRW: BrickBinding = { name: "pmgF", kind: "rw", type: "array<f32>" };
const cRW: BrickBinding = { name: "pmgC", kind: "rw", type: "array<f32>" };
const topRW: BrickBinding = { name: "pmgTop", kind: "rw", type: "array<u32>" };
const redRW: BrickBinding = { name: "pmgRed", kind: "rw", type: "array<f32>" };
const argsRW: BrickBinding = { name: "args", kind: "rw", type: "array<u32>" };
const phiRW: BrickBinding = { name: "phi", kind: "rw", type: "array<u32>" };
const velRO: BrickBinding = { name: "vel", kind: "ro", type: "array<f32>" };

export interface MGPCGOptions {
  /** DEEP16 (lane L6, M3c; pressure-deep16.wgsl.ts): a DEEP page's 16h rows, carried by L0 to L3 and its L4 rows.
   * Only with the 16h velocity (velocity-kernels.wgsl.ts deepVelocity16), which the engine's context says. */
  readonly deep16?: boolean;
  /**
   * The top's V-cycle (L5 .. LT, then L4's post-smoothing) across many workgroups instead of pmgTopCycle's one: each
   * smoothed level's red-black passes are block-local (a row's pre-smoothing sees only its parent's other children,
   * its post-smoothing a frozen halo), so a 64-lane workgroup runs eight parents' blocks in workgroup memory, a level a
   * launch down (its right side from its children's residuals) and a launch up; the dense level one workgroup, and
   * L4's post-smoothing eight pages a workgroup. The sums are pmgTopCycle's, term for term. Default: wide when the
   * C pool exceeds MG_TOP_NARROW_PAGES (and MG_TOP_WIDE).
   */
  readonly topWide?: boolean;
  /**
   * The native smoothers' plain and seam pages in one launch a smoother: pmgCoarsenTop files every native page on the
   * seam list (NLS) and each slot places only the seam kernels, whose seam sum over a plain page's no faces is 0, the
   * plain kernels' term. Default: while the C pool holds at most MG_NATIVE_MERGE_PAGES pages.
   */
  readonly nativeMerge?: boolean;
  /** Encoded slots (PCG iterations) at most a step; brick-abi.md §6.1 says 8. */
  readonly slots?: number;
  /** Divergence tolerance, 1/s. */
  readonly tolerance?: number;
  /** Red-black sweeps inside a level 0 Schwarz block (pressure-model.ts fineSweeps). */
  readonly fineSweeps?: number;
  /**
   * L0's Schwarz passes (pressure-model.ts fineOrder): "BS" the bricks then the shifted blocks, the adjoint (shifted
   * blocks, bricks) after the coarse correction, as the seep's pcgUpdate/pcgShiftDown | pcgShiftUp/pcgPrecond; "BSB"
   * the palindrome bricks, shifted blocks, bricks on both sides.
   */
  readonly fineOrder?: "BS" | "BSB";
  /** Red-black sweeps inside a coarse block (pressure-model.ts coarseSweeps). */
  readonly coarseSweeps?: number;
  /** Red-black sweeps of the native rows' own passes at L0 and L1 (pressure-composite-model.ts nativeSweeps). */
  readonly nativeSweeps?: number;
  /**
   * The separating walls' outer loop (the composite rows' lattice walls, FLAGS bits 8-10): each converged solve
   * re-decides every wall face from its iterate and restarts PCG when a state changes. Off for rows without the
   * wall state (the pool tests' synthetic systems).
   */
  readonly walls?: boolean;
  /**
   * The walls' re-decisions a solve may take after the build's (MG_WALL_DECISIONS, default 1; Infinity decides at
   * every converged solve until no state changes, the exact complementarity; 0 keeps the build's state, start + lift
   * >= 0, as the old engine freezes its state at the Krylov start).
   */
  readonly wallDecisions?: number;
  /** A re-decision is taken at the first slot whose max|r| is within wallLoose x tolerance (MG_WALL_LOOSE; Infinity, the first slot). */
  readonly wallLoose?: number;
  /**
   * The Jacobi guess (default true): before the setup, every h row's start takes one Jacobi step, x0 + D^-1 (b - A x0)
   * (Saad 2003 §4.1; the seep's pcgGuess). Native rows keep their start.
   */
  readonly guess?: boolean;
  /**
   * With the guess, the walls and a re-decision left (wallDecisions > 0): the build's wall state is decided again at the
   * guess, before the setup (pmgWallsG; default true). It does not count as a re-decision.
   */
  readonly guessWalls?: boolean;
  /** Count the end's inconsistent wall faces into MG_HEADER.AUDIT (a diagnostic pass in the finish). */
  readonly audit?: boolean;
  /**
   * The live lists (default mgLive(L)): the h rows' kernels over HB / HP instead of F_ALL. The engine pairs a solver
   * with a face cache with pressureOperatorKernels' live operator and project, so false is for tests (the F_ALL path).
   */
  readonly live?: boolean;
  /**
   * The cuts (default off; M5 design §5): the h rows read the K slots' FRAC / AP / W (pressure-composite.wgsl.ts), and
   * the walls' re-decision takes a wall face's coupling (its aperture V) and kind from the face cache, skipping a
   * closed one. Off, every kernel's text is the cut-free solver's.
   */
  readonly cuts?: boolean;
  /**
   * The monolithic rigid coupling (lane P, 2026-11-17; Batty, Bertails & Bridson 2007, "A fast variational framework
   * for accurate solid-fluid coupling", the rigid bodies' rows): the scene's bodies' frame, or off. The explicit
   * coupling (couple's impulse rho J^T X from a solve that saw the bodies at V_n) has the added-mass mode
   * lambda = -m_a / m, unstable for a light flat hull at any dt (the paddleboat's -1.55 a step). On, every dynamic body
   * (material.z 1, inverseMassInertia.x > 0) is implicit in the solve: A' = A + (1/h) J M~ J^T, J's row j_c =
   * [a_c; (r_c - X) x a_c] couple's face areas a_c (pbCoupleBody, a liquid row with FRAC > 1e-5), M~ =
   * diag(imi.x I, R diag(imi.yzw) R^T) the integrator's (rigidKicked: dV = imi.x / rho I, dL = I, w = I^-1 L), and the
   * RHS's V_n becomes V* = V_n + g dt (RHS -= (1/h) j_c.(g dt, 0)). Couple's impulse from the final X then gives the
   * integrator V_n+1 = V* + M^-1 rho J^T X, the velocity the solve's divergence assumed. The multigrid stays on A (a
   * valid SPD preconditioner of A'), and the rank-6-a-body term costs one J^T y reduction a slot (pmgBodyZ, pmgBodyFold).
   * Fixed, held and motor-attached bodies stay explicit (the stamp's W). Needs the cuts (a body brick's K slot).
   * Undefined, every kernel's text is the solver's without bodies.
   */
  readonly bodies?: BrickBodiesFrame;
}

/**
 * The live lists need one indirect dimension (an append's count is the x word): F's capacity within the fold.
 * Above it the h rows' kernels stay on F_ALL.
 */
export const mgLive = (L: BrickLayout) => L.cap.f <= FOLD;

/** The live path's parts, for the composite (brick-pressure-solver.ts) to place around its native rows. */
export interface MGPCGLive {
  /** The lists' arguments from rowsList's counts and the zero rows off HB (the setup's head). */
  readonly args: readonly BrickPlacement[];
  /** tileRoots over HB (the composite's: before rowsF). */
  readonly tileRoots: readonly BrickPlacement[];
  /** rowsF over HB (the setup's head). */
  readonly rows: readonly BrickPlacement[];
  /** projectF over HP (the finish's tail). */
  readonly project: readonly BrickPlacement[];
  /** pressureRowsList: the engine's operator (pressureOperatorKernels), F_ALL G1. */
  readonly rowsList: BrickKernel;
}

/** The kick's pressure in a step's dt units (boot only, after the kick's solves): X is in its solve's dt units
 * (U = US - grad X / h), and the kick solves at dt/2 (the old host's kickMixedFrame), so step 1's warm starts (poStart's
 * X, poTileStartR's C X) and its seam heads read twice the kick's X: the old arena's starts are dt-free pressures. Every
 * F and C X word of the pools, zero rows staying zero; a lane a word, the groups in rows of 65535 (any pool size). */
export function pressureKickScaleKernel(L: BrickLayout): BrickKernel {
  const f = L.cap.f * BRICK_STRIDE, c = L.cap.c * BRICK_STRIDE;
  return { label: "pmgKickScale", entry: "pmgKickScale", bindings: [CFG, setRW, presRW], code: [brickAbiWGSL(L, { set: { name: "nbSet", atomic: true } }), declareBindings([CFG, setRW, presRW]), /* wgsl */`
@compute @workgroup_size(256) fn pmgKickScale(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  let i=256u*(wid.x+65535u*wid.y)+lid;
  if(i<${f}u){pres[NB_PRES_F_X+i]*=2.0;}
  else if(i<${f + c}u){pres[NB_PRES_C_X+i-${f}u]*=2.0;}
}`].join("\n") };
}
export const pressureKickScaleGroups = (L: BrickLayout): [number, number, number] => {
  const g = Math.ceil((L.cap.f + L.cap.c) * BRICK_STRIDE / 256);
  return [Math.min(g, 65535), Math.ceil(g / 65535), 1];
};

export function poolMGPCG(L: BrickLayout, options: MGPCGOptions = {}): PressureSolver & { readonly publish: readonly BrickPlacement[]; readonly live?: MGPCGLive; readonly core: { readonly setup: readonly BrickPlacement[]; readonly finish: readonly BrickPlacement[] } } {
  const slots = options.slots ?? (L.detail ? MG_DETAIL_SLOTS : 8), tol = options.tolerance ?? MG_TOLERANCE, bsb = (options.fineOrder ?? MG_FINE_ORDER) === "BSB";
  if (options.fineOrder !== undefined && options.fineOrder !== "BS" && options.fineOrder !== "BSB") throw new Error(`Pool MGPCG: fine order ${String(options.fineOrder)}`);
  // The h rows' pre-smoothed plane: W0 after BSB's last brick pass (pmgPreU), W1 after BS's shifted pass (pmgPreS).
  const PRE = bsb ? "P_W0" : "P_W1";
  const fineSweeps = options.fineSweeps ?? 3, coarseSweeps = options.coarseSweeps ?? 2, nativeSweeps = options.nativeSweeps ?? 2, walls = options.walls ?? false, guessOn = options.guess ?? true, guessWalls0 = options.guessWalls ?? true;
  if (!Number.isInteger(slots) || slots < 1) throw new Error(`Pool MGPCG: ${slots} slots`);
  const tolBits = new Uint32Array(new Float32Array([tol]).buffer)[0]!;
  const wallDecisions = Math.min(options.wallDecisions ?? MG_WALL_DECISIONS, 0xffffffff), wallLoose = options.wallLoose ?? MG_WALL_LOOSE, audit = options.audit ?? false, cuts = options.cuts ?? L.cap.k > 0;
  if (!(wallDecisions >= 0) || !(wallLoose >= 1)) throw new Error(`Pool MGPCG: walls policy ${wallDecisions}/${wallLoose}`);
  const guessWalls = guessOn && walls && wallDecisions > 0 && guessWalls0;
  const M = mgLayout(L), T = M.top, TOP = mgTop(L.lattice), TL = TOP.top, deepTop = TL > 7;
  const D16 = deep16CoreWGSL(options.deep16 === true);
  // DEEP16 pages' setup and projection in their own 64-lane launches (DEEP16_SPLIT).
  const split = options.deep16 === true && DEEP16_SPLIT;
  const fold1 = PCG_FOLD1;
  const nativeMerge = options.nativeMerge ?? L.cap.c <= MG_NATIVE_MERGE_PAGES;
  // DEEP16 pages' PCG vectors in their own 64-lane launches (pmgDirectionD, pmgUpdateD), with the folds' scalars.
  const splitPCG = split && fold1;
  const u = (n: number) => `${n >>> 0}u`;
  const wide = options.topWide ?? (MG_TOP_WIDE && L.cap.c > MG_TOP_NARROW_PAGES);
  // Level l's row count in the slot (L5 the pages with rows; L6 .. L7 the header's, L8 .. pmgTop's N words).
  const topCount = (l: number) => l === 5 ? "min(atomicLoad(&nbSet[PH_N5]),NB_CCAP)" : `min(${l <= 7 ? `atomicLoad(&nbSet[PH_N${l}])` : `pmgTop[T_N${l}]`},P_ROWS${l})`;
  const live = options.live ?? mgLive(L);
  const bodies = options.bodies;
  if (bodies && !cuts) throw new Error("Pool MGPCG: the monolithic rigid coupling needs the cuts (a body brick's K slot)");
  if (bodies && !(bodies.h_m > 0)) throw new Error(`Pool MGPCG: body frame h ${bodies.h_m}`);
  if (MG_GATE.TW + 3 * Math.max(1, mgTop(L.lattice).top - 3) > MG_GATE.BZ) throw new Error(`Pool MGPCG: the wide top's ${mgTop(L.lattice).top} levels' gates reach the body gates`);
  if (live && !mgLive(L)) throw new Error(`Pool MGPCG: live lists with ${L.cap.f} F slots (fold ${FOLD})`);
  // A brick kernel's head over F_ALL, or (live) over HB's exact arguments: no count test.
  const fHead = (wcount = "") => live
    ? `${wcount ? `if(lid==0u){${wcount}}` : ""}let g=nbGroup(wid);let slot=u32(pmgF[P_HBL+g]);`
    : `if(lid==0u){wCount=nbListCount(NB_LIST_F_ALL);${wcount}}\n  let g=nbGroup(wid);if(g>=workgroupUniformLoad(&wCount)){return;}\n  let slot=nbListSlot(NB_LIST_F_ALL,g);`;

  const COMMON = [
    ...Object.entries(MG_HEADER).map(([n, v]) => `const PH_${n}:u32=${u(v)};`),
    ...Object.entries(MG_GATE).map(([n, v]) => `const P_GATE_${n}:u32=${u(v)};`),
    ...Object.entries(CH).map(([n, v]) => `const CH_${n}:u32=${u(v)};`),
    ...Object.entries(T).filter(([n]) => n !== "words").map(([n, v]) => `const T_${n}:u32=${u(v!)};`),
    // The aggregation's over-correction (pressure-model.ts): P_OC and P_SOC (its root, an aggregated row's W) on every
    // level, and an aggregate with a child coupled to a carried row (pressure-composite-model.ts) takes P_OCCH (the h
    // levels, a native or DEEP16 row) or P_OCCC (L2 -> L3 and L3 -> L4, a DEEP16 row). A carried row's link to an
    // aggregate is over that aggregate's root, which is so always P_SOCCH or P_SOCCC.
    `const P_OC:f32=${OC.toFixed(6)};const P_SOC:f32=${Math.sqrt(OC).toFixed(7)};const P_OCCH:f32=${OC_CARRY_H.toFixed(6)};const P_SOCCH:f32=${Math.sqrt(OC_CARRY_H).toFixed(7)};const P_OCCC:f32=${OC_CARRY_C.toFixed(6)};const P_SOCCC:f32=${Math.sqrt(OC_CARRY_C).toFixed(7)};`,
    `const P_W0:u32=${u(M.W0)};const P_W1:u32=${u(M.W1)};const P_L1:u32=${u(M.L1)};`,
    `const P_SEAMT:u32=${u(M.SEAMT)};const P_SEAML:u32=${u(M.SEAML)};const P_SEAMF:u32=${u(M.SEAMF)};const P_SEAMN:u32=${u(M.SEAMN)};`,
    `const P_STG:u32=${u(M.STG)};const P_RKU:u32=${u(M.RKU)};const P_QSTG:u32=${u(M.QSTG)};`,
    `${cuts ? `const P_FC:u32=${u(M.FC)};` : ""}const P_HBL:u32=${u(M.HBL)};const P_HPL:u32=${u(M.HPL)};const P_ZLL:u32=${u(M.ZLL)};const P_RLL:u32=${u(M.RLL)};const P_RLN:u32=${u(M.RLN)};`,
    `const P_L2:u32=${u(M.L2)};const P_L3:u32=${u(M.L3)};const P_L4:u32=${u(M.L4)};const P_L5:u32=${u(M.L5)};`,
    `const P_FS2:u32=${u(2 * fineSweeps)};const P_CS2:u32=${u(2 * coarseSweeps)};const P_NS2:u32=${u(2 * nativeSweeps)};const P_SLOTS:u32=${u(slots)};`,
    TOP.caps.map((r, k) => `const P_ROWS${6 + k}:u32=${u(r)};`).join(""),
    /* wgsl */`
fn pUnit(a:u32)->vec3i{var e=vec3i(0);e[a]=1;return e;}
fn pPar(c:vec3i)->u32{return u32((c.x+c.y+c.z)&1);}
// Local indices: 4 a side (L1 in a brick, L3 in a page), 2 a side (L4 in a page, children).
fn pI1(c:vec3i)->u32{return u32((c.x&3)|((c.y&3)<<2u)|((c.z&3)<<4u));}
fn pC1(i:u32)->vec3i{return vec3i(i32(i&3u),i32((i>>2u)&3u),i32(i>>4u));}
fn pI4(c:vec3i)->u32{return u32((c.x&1)|((c.y&1)<<1u)|((c.z&1)<<2u));}
fn pC4(i:u32)->vec3i{return vec3i(i32(i&1u),i32((i>>1u)&1u),i32(i>>2u));}
fn pL1(ch:u32,s:u32,i:u32)->u32{return P_L1+(ch*NB_FCAP+s)*64u+i;}
fn pL2(ch:u32,s:u32,i:u32)->u32{return P_L2+(ch*NB_CCAP+s)*512u+i;}
fn pL3(ch:u32,s:u32,i:u32)->u32{return P_L3+(ch*NB_CCAP+s)*64u+i;}
fn pL4(ch:u32,s:u32,i:u32)->u32{return P_L4+(ch*NB_CCAP+s)*8u+i;}
// L4's spare channel (L4 has no KU): pmgDown3's parts of the page's L4 residual, pmgTopCycle's L5 RHS.
const CH4R:u32=${u(CH.KU)};
fn pL5(ch:u32,s:u32)->u32{return P_L5+ch*NB_CCAP+s;}
`].join("\n");

  // Helpers by what they bind (WGSL resolves every function, used or not).
  const PRES = /* wgsl */`
fn pDiag(s:u32,l:u32)->f32{return pres[NB_PRES_F_DIAG+NB_STRIDE*s+l];}
fn pK(a:u32,s:u32,l:u32)->f32{return pres[NB_PRES_F_K0+NB_STRIDE*(s+a*NB_FCAP)+l];}
fn pKU(a:u32,s:u32,l:u32)->f32{return pres[NB_PRES_F_KU0+NB_STRIDE*(s+a*NB_FCAP)+l];}
fn pCK(a:u32,cs:u32,i:u32)->f32{return pres[NB_PRES_C_K0+NB_STRIDE*(cs+a*NB_CCAP)+i];}
fn pP(ch:u32,s:u32,l:u32)->f32{return pres[ch+NB_STRIDE*s+l];}
`;
  const PAGE = /* wgsl */`
  // The C slot of page p, or NONE: a page outside the lattice's bricks, or the
  // window's other page at the same index (the key must match). C records'
  // neighbour words are not maintained in M1, so pages are found by the directory.
  fn pPageSlot(p:vec3i)->u32{
    if(any(p<vec3i(0))||any(4*p>=NB_BRICKS)){return NB_NONE;}
    let cs=nbCSlotOfPage(p);if(cs==NB_NONE){return NB_NONE;}
    if(nbCRec(cs,NB_REC_KEY)!=nbKey(p)){return NB_NONE;}
    return cs;
  }
  fn pTileIn(t:vec3i)->bool{return all(t>=vec3i(0))&&all(4*t<NB_WALL_BOX);}
  // The C slot of tile t when it is 4h-owned (a native tile of a resident page), or NONE.
  fn pNativeTile(t:vec3i)->u32{
    if(!pTileIn(t)){return NB_NONE;}
    let cs=pPageSlot(t>>vec3u(3u));if(cs==NB_NONE){return NB_NONE;}
    return select(cs,NB_NONE,nbTileH(cs,nbLocal(t)));
  }
  `;
  // A brick's 27 neighbours, NONE unless a live F slot (every live slot holds rows: the operator's zero rows off the
  // liquid, so P reads no F_LIQ or LIQUID class); and each one's native tiles
  // (8 bits, pI4 order) with its page's C slot.
  const STAGE = /* wgsl */`
var<workgroup> pN:array<u32,27>;
var<workgroup> pNC:array<u32,27>;
var<workgroup> pNM:array<u32,27>;
fn pStage(slot:u32,lid:u32){
  if(lid<27u){
    let n=nbFRec(slot,lid);pN[lid]=select(NB_NONE,n,n<NB_SEAM);
    let bn=nbKeyCoord(nbFRec(slot,NB_REC_KEY))+nbNeighbourOffset(lid);
    var cs=NB_NONE;var m=0u;
    if(all(bn>=vec3i(0))){cs=pPageSlot(bn>>vec3u(2u));}
    if(cs!=NB_NONE){for(var j=0u;j<8u;j++){let t=2*bn+pC4(j);if(pTileIn(t)&&!nbTileH(cs,nbLocal(t))){m|=1u<<j;}}}
    pNC[lid]=cs;pNM[lid]=m;
  }
}
fn pSlotAt(b:vec3i,c:vec3i)->u32{let d=(c>>vec3u(3u))-b;if(any(d<vec3i(-1))||any(d>vec3i(1))){return NB_NONE;}return pN[nbNeighbourIndex(d)];}
// The C slot holding h cell c's native row (c in a 4h-owned tile), or NONE; the row is pres C's at nbLocal(c >> 2).
fn pNatAt(b:vec3i,c:vec3i)->u32{
  let d=(c>>vec3u(3u))-b;if(any(d<vec3i(-1))||any(d>vec3i(1))){return NB_NONE;}
  let i=nbNeighbourIndex(d);if(((pNM[i]>>pI4(c>>vec3u(2u)))&1u)==0u){return NB_NONE;}
  return pNC[i];
}
`;
  // A page's 27 neighbour pages (C slots), NONE otherwise; self at 13.
  // The stage cache (P_STG, P_QSTG): written by the setup's staging kernels, read by every later pass of the step.
  const STAGEK = /* wgsl */`
fn pStageW(slot:u32,lid:u32){
  if(lid<27u){let at=P_STG+81u*slot+lid;pmgF[at]=select(f32(pN[lid]),-1.0,pN[lid]==NB_NONE);pmgF[at+27u]=select(f32(pNC[lid]),-1.0,pNC[lid]==NB_NONE);pmgF[at+54u]=f32(pNM[lid]);}
}
fn pStageK(slot:u32,lid:u32){
  if(lid<27u){let at=P_STG+81u*slot+lid;let n=pmgF[at];let c=pmgF[at+27u];pN[lid]=select(u32(n),NB_NONE,n<0.0);pNC[lid]=select(u32(c),NB_NONE,c<0.0);pNM[lid]=u32(pmgF[at+54u]);}
}`;
  const CSTAGEK = /* wgsl */`
fn qStageW(cs:u32,lid:u32){if(lid<27u){pmgC[P_QSTG+27u*cs+lid]=select(f32(qN[lid]),-1.0,qN[lid]==NB_NONE);}}
fn qStageK(cs:u32,lid:u32){if(lid<27u){let v=pmgC[P_QSTG+27u*cs+lid];qN[lid]=select(u32(v),NB_NONE,v<0.0);}}`;
  const CSTAGE = /* wgsl */`
var<workgroup> qN:array<u32,27>;
var<workgroup> wKids:u32;
fn qStage(cs:u32,lid:u32){if(lid<27u){qN[lid]=select(pPageSlot(nbKeyCoord(nbCRec(cs,NB_REC_KEY))+nbNeighbourOffset(lid)),cs,lid==13u);}}
// The C slot of the page holding a level cell c (cells a page side = 1 << sh), seen from page p.
fn qPage(p:vec3i,c:vec3i,sh:u32)->u32{let d=(c>>vec3u(sh))-p;if(any(d<vec3i(-1))||any(d>vec3i(1))){return NB_NONE;}return qN[nbNeighbourIndex(d)];}
`;
  // The CG scalars, summed in a fixed order (no float atomics, so the sum is the code's and never the arrivals'): a
  // producer workgroup g writes its pSum512 partial to its own word (R_ZF + g for pmgPostZ's row brick g, R_ZC + g for
  // pmgNativePost0's page g, R_Q + g for pmgDirection's workgroup g), and a consumer workgroup folds the words in index
  // order (pFixed). Every consumer workgroup runs the same fold on the same words, so it reads the same value; its
  // first row brick's workgroup stores it (pFixedWriter: R_RZ by pmgDirection, R_PQ by pmgUpdate) for the later kernels' reads. Lane E traced the
  // dam's run-to-run spread to the old CAS adds into 64 bins (alpha and beta moved in the last bits at step 0).
  const RED = /* wgsl */`
const R_RZ:u32=0u;const R_PQ:u32=1u;const R_ZF:u32=8u;const R_ZC:u32=${u(8 + L.cap.f)};const R_Q:u32=${u(8 + L.cap.f + L.cap.c)};
`;
  // Every lane: the sum of words base..base+n then base2..base2+n2, lane j folding j, j + 512, ... in order and
  // pSum512 folding the lanes. A 512-lane workgroup in uniform control flow (four barriers).
  const FIXED = /* wgsl */`
var<workgroup> wFix:f32;
fn pFixed(lid:u32,base:u32,n:u32,base2:u32,n2:u32)->f32{
  var s=0.0;for(var i=lid;i<n;i+=512u){s+=pmgRed[base+i];}for(var i=lid;i<n2;i+=512u){s+=pmgRed[base2+i];}
  let t=pSum512(lid,s);if(lid==0u){wFix=t;}return workgroupUniformLoad(&wFix);
}
// The workgroup of a C | F launch (pmgDirection, pmgUpdate) that stores the fold: the first row brick's, which always
// runs it (a page without native rows returns before it); with no row bricks, every page's (the same value).
fn pFixedWriter(g:u32,nC:u32,nF:u32)->bool{return select(true,g==nC,nF>0u);}
`;
  const REDUCE512 = /* wgsl */`
// Lane 0's sum of the workgroup's 512 values (other lanes get 0): 64 lanes fold 8 each, 8 lanes fold those 8 each,
// then lane 0 folds the 8: a chain of 24 loads behind three barriers, where lane 0's fold of 32 behind 32 lanes' of 16
// (48 loads) held the workgroup resident (a halving tree takes ten barriers). A next call writes wRed after this
// call's second barrier (the 64 lanes' reads before it), wRed2 after its first and wRed3 after its second.
var<workgroup> wRed:array<f32,512>;var<workgroup> wRed2:array<f32,64>;var<workgroup> wRed3:array<f32,8>;
// DEEP16 (pressure-deep16.wgsl.ts): the sum of v over the 64 tiles of lane lid's 16h cell (a page's 2^3 cells of 4^3
// tiles), returned to every lane of the cell and left in wRed3[cell] (pI4 of the cell) until the next reduction: a
// cell's 96 subface terms a tile each (a boundary tile holds up to three), not a lane a cell's 96 in a row.
fn pdCellSum(lid:u32,v:f32)->f32{
  wRed[lid]=v;workgroupBarrier();
  if(lid<64u){
    let o=4*pC4(lid>>3u);var s=0.0;
    for(var k=0u;k<8u;k++){let m=8u*(lid&7u)+k;let q=o+vec3i(i32(m&3u),i32((m>>2u)&3u),i32(m>>4u));s+=wRed[u32(q.x)|(u32(q.y)<<3u)|(u32(q.z)<<6u)];}
    wRed2[lid]=s;
  }
  workgroupBarrier();
  if(lid<8u){var s=0.0;for(var k=0u;k<8u;k++){s+=wRed2[8u*lid+k];}wRed3[lid]=s;}
  workgroupBarrier();
  let r=wRed3[pI4(nbLocalCoord(lid)>>vec3u(2u))];
  workgroupBarrier();
  return r;
}
fn pSum512(lid:u32,v:f32)->f32{
  wRed[lid]=v;workgroupBarrier();
  if(lid<64u){var s=0.0;for(var j=0u;j<8u;j++){s+=wRed[64u*j+lid];}wRed2[lid]=s;}
  workgroupBarrier();
  if(lid<8u){var s=0.0;for(var j=0u;j<8u;j++){s+=wRed2[8u*j+lid];}wRed3[lid]=s;}
  workgroupBarrier();
  var r=0.0;if(lid==0u){for(var j=0u;j<8u;j++){r+=wRed3[j];}}return r;
}
// Lane 0's max of the workgroup's 512 values, each >= 0 (other lanes get 0): a workgroup atomic max of the f32 bits
// (order-preserving for non-negative floats, so the value is the fold's exactly), two barriers and no serial fold
// (lane 0's fold of 32 behind 32 lanes' of 16 cost setupF 85 of its 455 us on the tiered dam, three calls a brick).
var<workgroup> wMaxA:atomic<u32>;
fn pMax512(lid:u32,v:f32)->f32{
  if(lid==0u){atomicStore(&wMaxA,0u);}workgroupBarrier();
  if(v>0.0){atomicMax(&wMaxA,bitcast<u32>(v));}
  workgroupBarrier();
  var r=0.0;if(lid==0u){r=bitcast<f32>(atomicLoad(&wMaxA));}return r;
}
// The OR of v over the workgroup, at lane 0 (wMaxA's word: no other workgroup memory).
fn pOr512(lid:u32,v:u32)->u32{
  workgroupBarrier();if(lid==0u){atomicStore(&wMaxA,0u);}workgroupBarrier();
  if(v!=0u){atomicOr(&wMaxA,v);}
  workgroupBarrier();
  var r=0u;if(lid==0u){r=atomicLoad(&wMaxA);}return r;
}
`;
  const GATE = /* wgsl */`${wide ? `
// The wide top's gates (MG_GATE.TW): j 0 L4's (L5 rows / 8), j = l - 4 level l's (L(l + 1) rows / 8).
fn pTopGate(j:u32,n:u32,open:bool){let g=(n+7u)/8u;args[P_GATE_TW+3u*j]=select(0u,g,open&&g>0u);args[P_GATE_TW+3u*j+1u]=1u;args[P_GATE_TW+3u*j+2u]=1u;}
fn pTopGates(open:bool){${Array.from({ length: TL - 4 }, (_, j) => `pTopGate(${u(j)},${topCount(j === 0 ? 5 : j + 5)},open);`).join("")}}` : ""}
// The F gate runs the row bricks (pmgTop RB, RBN of them) under the fold rule.
fn pGate(open:bool){
  let c=NB_ARGS_PER_LIST*NB_LIST_C_ALL+NB_ARGS_G1;let n=min(pmgTop[T_RBN],NB_FCAP);
  args[P_GATE_F]=select(0u,min(n,NB_FOLD),open&&n>0u);args[P_GATE_F+1u]=max(1u,(n+NB_FOLD-1u)/NB_FOLD);args[P_GATE_F+2u]=1u;
  args[P_GATE_C]=select(0u,args[c],open);args[P_GATE_C+1u]=args[c+1u];args[P_GATE_C+2u]=1u;
  let m=min(pmgTop[T_SBN],4u*NB_FCAP);let fc=n+nbListCount(NB_LIST_C_ALL);
  args[P_GATE_FC]=select(0u,min(fc,NB_FOLD),open&&fc>0u);args[P_GATE_FC+1u]=max(1u,(fc+NB_FOLD-1u)/NB_FOLD);args[P_GATE_FC+2u]=1u;
  args[P_GATE_S]=select(0u,min(m,NB_FOLD),open&&m>0u);args[P_GATE_S+1u]=max(1u,(m+NB_FOLD-1u)/NB_FOLD);args[P_GATE_S+2u]=1u;
  args[P_GATE_ONE]=select(0u,1u,open);args[P_GATE_ONE+1u]=1u;args[P_GATE_ONE+2u]=1u;${wide ? "pTopGates(open);" : ""}
  let np=pmgTop[T_NLN];let ns=pmgTop[T_NLN+1u];
  args[P_GATE_NP]=select(0u,min(np,NB_FOLD),open&&np>0u);args[P_GATE_NP+1u]=max(1u,(np+NB_FOLD-1u)/NB_FOLD);args[P_GATE_NP+2u]=1u;
  args[P_GATE_NS]=select(0u,min(ns,NB_FOLD),open&&ns>0u);args[P_GATE_NS+1u]=max(1u,(ns+NB_FOLD-1u)/NB_FOLD);args[P_GATE_NS+2u]=1u;
  atomicStore(&nbSet[PH_OPEN],select(0u,1u,open));
}
fn pTolR()->f32{let h=nbRingF(cfg.x,NB_RING_H);return bitcast<f32>(cfg.w)*h*h;}
/** History word k (0 the initial residual, k after slot k-1) in 1/s; the rest of the step's words cleared at k 0. */
fn pHist(k:u32,rmax:u32){
  let h=nbRingF(cfg.x,NB_RING_H);
  if(k==0u){for(var j=1u;j<=${MG_HIST_SLOTS}u;j++){atomicStore(&nbSet[PH_HIST+j],0u);}}
  if(k<=${MG_HIST_SLOTS}u){atomicStore(&nbSet[PH_HIST+k],bitcast<u32>(bitcast<f32>(rmax)/(h*h)));}
}
`;
  // (A v)(c) at a fine row, v given by an expression of (slot, local); a native neighbour's value
  // by nat(C slot, tile index), or 0 when nat is omitted (pre-smoothing: native rows are carried at 0).
  // (A v)(c) at h row c (slot s, local l), the tested form: a neighbour's value is read only where its coupling is
  // nonzero and the neighbour exists. (pmgUpdate's residual is a tile stencil instead; pmgSetupF and pmgDown0 measured
  // slower with every load issued first, 852 -> 1453 and 90 -> 128 us.)
  const fineApply = (name: string, v: (s: string, l: string) => string, nat?: (cs: string, i: string) => string) => /* wgsl */`
fn ${name}(b:vec3i,c:vec3i,s:u32,l:u32)->f32{
  let d=pDiag(s,l);if(d<=0.0){return 0.0;}
  var r=d*(${v("s", "l")});
  for(var a=0u;a<3u;a++){
    let e=pUnit(a);
    let kl=pK(a,s,l);
    if(kl!=0.0){
      let cn=c-e;let nn=pNatAt(b,cn);
      if(nn!=NB_NONE){${nat ? `r-=kl*(${nat("nn", "nbLocal(cn>>vec3u(2u))")});` : ""}}
      else{let sn=pSlotAt(b,cn);if(sn!=NB_NONE){let ln=nbLocal(cn);r-=kl*(${v("sn", "ln")});}}
    }
    let cu=c+e;let nu=pNatAt(b,cu);
    if(nu!=NB_NONE){${nat ? `let ku=pKU(a,s,l);if(ku!=0.0){r-=ku*(${nat("nu", "nbLocal(cu>>vec3u(2u))")});}` : ""}}
    else{let su=pSlotAt(b,cu);if(su!=NB_NONE){let lu=nbLocal(cu);let ku=pK(a,su,lu);if(ku!=0.0){r-=ku*(${v("su", "lu")});}}}
  }
  return r;
}`;
  // The seam sums of a page's native rows: over row T's seam subfaces m (the 16 h cells of an h tile beside each of its
  // seam faces), sum ch(m) v(m), ch the h row's own coupling to T (its K[a] when T is below m, its KU[a] when T is
  // above). The page's seam list (pmgCoarsenC) is spread over the workgroup: 32 faces a round, a lane a subface (its
  // coupling and value loads independent of every other lane's), each face's 16 products summed in subface order, then
  // each row's lane adds its faces' sums in list (face) order. A lane walked its row's faces' 16 subfaces alone before,
  // the slowest row's chain the whole pass. v2 gives a second sum over the same couplings (vec2f).
  // Called by every lane in uniform control flow (n = pSeamN); lane lid gets tile lid's sum (0 off the native rows).
  const SEAM = /* wgsl */`
var<workgroup> wSV:array<f32,512>;var<workgroup> wSF:array<f32,32>;var<workgroup> wSV2:array<vec2f,512>;var<workgroup> wSF2:array<vec2f,32>;
var<workgroup> wSN:u32;
fn pSeamN(cs:u32,lid:u32)->u32{if(lid==0u){wSN=min(u32(pmgC[P_SEAMN+cs]),3072u);}return workgroupUniformLoad(&wSN);}`;
  const seamSum = (name: string, v: (s: string, l: string, m: string) => string, v2?: (s: string, l: string, m: string) => string) => {
    const ty = v2 ? "vec2f" : "f32", zero = `${ty}(0.0)`, ws = v2 ? "wSV2" : "wSV", wf = v2 ? "wSF2" : "wSF";
    const val = v2 ? `vec2f(${v("fs", "l", "m")},${v2("fs", "l", "m")})` : `(${v("fs", "l", "m")})`;
    return /* wgsl */`
fn ${name}(p:vec3i,cs:u32,lid:u32,n:u32)->${ty}{
  let rng=u32(pmgC[P_SEAMT+512u*cs+lid]);let st=rng>>3u;let ct=rng&7u;
  var mine=${zero};
  for(var c0=0u;c0<n;c0+=32u){
    let e=c0+(lid>>4u);var x=${zero};
    if(e<n){
      let ent=u32(pmgC[P_SEAML+3072u*cs+e]);let fs=u32(pmgC[P_SEAMF+3072u*cs+e]);
      let f=ent&7u;let a=f/2u;let up=(f&1u)==1u;let ea=pUnit(a);let T=8*p+nbLocalCoord(ent>>3u);
      var layer=4*select(T-ea,T+ea,up);if(!up){layer[a]+=3;}
      let q=lid&15u;let m=layer+i32(q&3u)*pUnit((a+1u)%3u)+i32(q>>2u)*pUnit((a+2u)%3u);let l=nbLocal(m);
      let ch=select(pKU(a,fs,l),pK(a,fs,l),up);
      x=select(${zero},ch*${val},ch!=0.0);
    }
    ${ws}[lid]=x;
    workgroupBarrier();
    if(lid<32u){var t=${zero};for(var j=0u;j<16u;j++){t+=${ws}[16u*lid+j];}${wf}[lid]=t;}
    workgroupBarrier();
    for(var k=max(st,c0);k<min(st+ct,c0+32u);k++){mine+=${wf}[k-c0];}
  }
  return mine;
}`;
  };
  // pmgCoarsenC's seam list. Across face f of tile T (a native row): the F slot of the h tile's seam layer, else NONE
  // (no tile, no page, a native neighbour, or no F brick).
  const SEAM_BUILD = /* wgsl */`
fn pSeamBrick(T:vec3i,f:u32)->u32{
  let a=f/2u;let up=(f&1u)==1u;let e=pUnit(a);let Tn=select(T-e,T+e,up);
  if(!pTileIn(Tn)){return NB_NONE;}
  let cn=pPageSlot(Tn>>vec3u(3u));
  if(cn==NB_NONE||!nbTileH(cn,nbLocal(Tn))){return NB_NONE;}
  var layer=4*Tn;if(!up){layer[a]+=3;}
  let c=nbChild(cn,nbBrickLocal(layer>>vec3u(3u)));return select(NB_NONE,c,c<NB_SEAM);
}
// Exclusive prefix sum over the workgroup's 512 lanes (wRed; every lane in uniform control flow); wSN the total.
fn pScan512(lid:u32,v:u32)->u32{
  wRed[lid]=f32(v);workgroupBarrier();
  for(var off=1u;off<512u;off*=2u){var t=0.0;if(lid>=off){t=wRed[lid-off];}workgroupBarrier();wRed[lid]+=t;workgroupBarrier();}
  if(lid==0u){wSN=u32(wRed[511u]);}
  return u32(wRed[lid])-v;
}`;
  // (A v)(T) at a native row: v native by vn(C slot, tile index); sm the row's seam sum of v on the h rows (seamSum).
  const nativeApplyFn = (name: string, vn: (cs: string, i: string) => string) => /* wgsl */`
fn ${name}(p:vec3i,cs:u32,i:u32,T:vec3i,sm:f32)->f32{
  var r=pP(NB_PRES_C_DIAG,cs,i)*(${vn("cs", "i")});
  for(var a=0u;a<3u;a++){
    let e=pUnit(a);
    let kl=pCK(a,cs,i);if(kl!=0.0){let Tl=T-e;let sl=qPage(p,Tl,3u);if(sl!=NB_NONE){let il=nbLocal(Tl);r-=kl*(${vn("sl", "il")});}}
    let Tu=T+e;let su=qPage(p,Tu,3u);if(su!=NB_NONE){let iu=nbLocal(Tu);let ku=pCK(a,su,iu);if(ku!=0.0){r-=ku*(${vn("su", "iu")});}}
  }
  return r-sm;
}`;
  const nativeApply = (name: string, seam: string, vn: (cs: string, i: string) => string, vf: (s: string, l: string, m: string) => string) => seamSum(seam, vf) + nativeApplyFn(name, vn);
  // A native row's A x in face-difference form, the old engine's (uniform-pressure-arena.ts pNative: rhs += c (x_n -
  // start)): (D - sum k) x_i + sum k (x_i - x_n), the seam's faces in the same form. x is the total pressure, so
  // D x - sum k x_n cancels the hydrostatic part in f32 and leaves eps |D| |x| of noise in every residual (at rest
  // 1e-3 1/s band-eq on the 1 cm tank, ten times the native floor nBound reaches for); a face difference is the
  // neighbour step, exact to eps of itself. The seam sum carries (sum ch (x_f - x_i), sum ch).
  // nb (DEEP16): a neighbour's value by (slot, tile index, tile, axis), default vn's.
  const nativeApplyDiff = (name: string, seam: string, vn: (cs: string, i: string) => string, vf: (s: string, l: string, m: string) => string,
    nb: (s: string, i: string, t: string, a: string) => string = (s, i) => vn(s, i)) =>
    seamSum(seam, (s, l, m) => `(${vf(s, l, m)})-(${vn("cs", "(ent>>3u)")})`, () => "1.0") + /* wgsl */`
fn ${name}(p:vec3i,cs:u32,i:u32,T:vec3i,sm:vec2f)->f32{
  let xi=${vn("cs", "i")};var ks=sm.y;var r=0.0;
  for(var a=0u;a<3u;a++){
    let e=pUnit(a);
    let kl=pCK(a,cs,i);if(kl!=0.0){let Tl=T-e;let sl=qPage(p,Tl,3u);if(sl!=NB_NONE){let il=nbLocal(Tl);r+=kl*(xi-(${nb("sl", "il", "Tl", "a")}));ks+=kl;}}
    let Tu=T+e;let su=qPage(p,Tu,3u);if(su!=NB_NONE){let iu=nbLocal(Tu);let ku=pCK(a,su,iu);if(ku!=0.0){r+=ku*(xi-(${nb("su", "iu", "Tu", "a")}));ks+=ku;}}
  }
  return (pP(NB_PRES_C_DIAG,cs,i)-ks)*xi+r-sm.x;
}`;
  // Level 0 tiles: a block of 8^3 rows with a one-cell halo, smoothed in place.
  const TILE = /* wgsl */`
var<workgroup> tp:array<f32,1000>;
fn pTi(lc:vec3i)->u32{return u32(lc.x+1)+10u*(u32(lc.y+1)+10u*u32(lc.z+1));}
fn pTileQ(o:vec3i,t:u32)->vec3i{return o-vec3i(1)+vec3i(i32(t%10u),i32((t/10u)%10u),i32(t/100u));}
struct PRow{d:f32,kl:vec3f,ku:vec3f}
// The upper couplings of h cell c (slot s, local l): KU[a] to a native row, else the h neighbour's K[a] (pmgSetupF
// writes them to RKU, which pRow reads).
fn pRowKU(b:vec3i,c:vec3i,s:u32,l:u32)->vec3f{
  var ku=vec3f(0.0);
  for(var a=0u;a<3u;a++){
    let cu=c+pUnit(a);
    if(pNatAt(b,cu)!=NB_NONE){ku[a]=pKU(a,s,l);}
    else{let su=pSlotAt(b,cu);if(su!=NB_NONE){ku[a]=pK(a,su,nbLocal(cu));}}
  }
  return ku;
}
fn pRow(b:vec3i,c:vec3i)->PRow{
  var r=PRow(0.0,vec3f(0.0),vec3f(0.0));let s=pSlotAt(b,c);if(s==NB_NONE){return r;}
  let l=nbLocal(c);let d=pDiag(s,l);
  let kl=vec3f(pK(0u,s,l),pK(1u,s,l),pK(2u,s,l));
  let at=P_RKU+3u*NB_STRIDE*s+l;let ku=vec3f(pmgF[at],pmgF[at+NB_STRIDE],pmgF[at+2u*NB_STRIDE]);
  if(d<=0.0){return r;}
  r.d=d;r.kl=kl;r.ku=ku;
  return r;
}
// Red-black Gauss-Seidel on tp, the halo frozen; black first when rev (the adjoint).
fn pSmooth(row:PRow,c:vec3i,ti:u32,rhs:f32,rev:bool){
  let red=pPar(c);
  for(var p=0u;p<P_FS2;p++){
    let colour=select(p&1u,1u-(p&1u),rev);
    if(row.d>0.0&&red==colour){
      tp[ti]=(rhs+row.kl.x*tp[ti-1u]+row.ku.x*tp[ti+1u]+row.kl.y*tp[ti-10u]+row.ku.y*tp[ti+10u]+row.kl.z*tp[ti-100u]+row.ku.z*tp[ti+100u])/row.d;
    }
    workgroupBarrier();
  }
}
fn pTileZero(lid:u32){for(var t=lid;t<1000u;t+=512u){tp[t]=0.0;}workgroupBarrier();}
`;
  // A row brick (pmgTop RB): the slot's brick kernels.
  const rowHead = /* wgsl */`
  if(lid==0u){wCount=min(pmgTop[T_RBN],NB_FCAP);}
  let g=nbGroup(wid);if(g>=workgroupUniformLoad(&wCount)){return;}
  let slot=pmgTop[T_RB+g];pStageK(slot,lid);workgroupBarrier();
  let o=nbFOrigin(slot);let b=o>>vec3u(3u);`;
  // A shifted block (pmgTop SB, SBN of them): the L0 S passes; k picks the block from its owner brick.
  const shiftHead = /* wgsl */`
  if(lid==0u){wCount=min(pmgTop[T_SBN],4u*NB_FCAP);}
  let g=nbGroup(wid);if(g>=workgroupUniformLoad(&wCount)){return;}
  let e=pmgTop[T_SB+g];let slot=e>>2u;let k=e&3u;pStageK(slot,lid);workgroupBarrier();
  let o=nbFOrigin(slot);let b=o>>vec3u(3u);`;
  // A page of C_ALL. "all" keeps every page; "rows" returns when the page has no rows (L5 D 0);
  // "native" when it has no native rows (L5 KU0, the count coarsenC writes).
  const capDirect = L.cap.c <= 1024;
  // direct: dispatched at the C capacity (capDirect), not the C gate's indirect args: a closed slot (PH_OPEN 0) keeps no page.
  // deepSkip (DEEP16_SPLIT): a DEEP16 page returns at once, before skip. Its L2 / L3 words on the V-cycle's way down
  // are the constants pmgCoarsenD wrote (no row: N0, R1, N1, B, EPRE 0), and pmgDeepPost writes its way up.
  const pageHead = (keep: "all" | "rows" | "native" = "rows", skip = "", direct = false, deepSkip = false) => /* wgsl */`
  if(lid==0u){wCount=${direct ? "select(0u,nbListCount(NB_LIST_C_ALL),atomicLoad(&nbSet[PH_OPEN])!=0u)" : "nbListCount(NB_LIST_C_ALL)"};}
  let g=nbGroup(wid);if(g>=workgroupUniformLoad(&wCount)){return;}
  let cs=nbListSlot(NB_LIST_C_ALL,g);${deepSkip && split ? `
  if(lid==0u){wKids=select(0u,1u,pdDeep16(cs));}if(workgroupUniformLoad(&wKids)!=0u){return;}` : ""}
  ${keep === "all" ? "" : `if(lid==0u){wKids=select(0u,1u,pmgC[pL5(${keep === "rows" ? "CH_D" : "CH_KU"},cs)]>0.0);}if(workgroupUniformLoad(&wKids)==0u){${skip}return;}`}
  ${keep === "all" ? "qStage" : "qStageK"}(cs,lid);workgroupBarrier();
  let p=nbKeyCoord(nbCRec(cs,NB_REC_KEY));`;

  type Part = "pres" | "stage" | "cstage" | "red" | "reduce" | "gate" | "tile" | "seam";
  const kernel = (label: string, bindings: readonly BrickBinding[], parts: readonly Part[], body: string): BrickKernel => {
    const has = (n: string) => bindings.some(b => b.name === n);
    const abi = brickAbiWGSL(L, { set: { name: "nbSet", atomic: true }, ...(has("dir") ? { dir: { name: "dir", atomic: false } } : {}) });
    const src: Record<Part, string> = { pres: PRES, stage: STAGE + (has("pmgF") ? STAGEK : ""), cstage: CSTAGE + (has("pmgC") ? CSTAGEK : ""), red: RED + (parts.includes("reduce") ? FIXED : ""), reduce: REDUCE512, gate: GATE, tile: TILE, seam: SEAM };
    const page = parts.includes("stage") || parts.includes("cstage") ? [PAGE, "var<workgroup> wCount:u32;"] : [];
    const deep = has("dir") ? [D16, ...(parts.includes("pres") ? [DEEP16_PRES_WGSL] : [])] : [];
    return { label, entry: label, bindings, code: pressureResolveBox(L, [abi, declareBindings(bindings), COMMON, ...deep, ...page, ...parts.map(p => src[p]), body].join("\n")) };
  };
  const FB = [CFG, setRW, dirRO, presRW, fRW, cRW]; // brick kernels
  const FBT = [...FB, topRW]; // brick kernels over the row bricks
  const CB = [CFG, setRW, dirRO, cRW]; // page kernels
  const CBP = [CFG, setRW, dirRO, presRW, cRW]; // page kernels on the native rows

  // ---- the monolithic rigid coupling (MGPCGOptions.bodies) -------------------------------------------------------------
  // pmgB (u32 words, floats as bits): MB_Q a body's arm origin Q (pbWorldCell(c) - X = h c + Q, couple's arm); MB_W its
  // W = M~ J^T y vectors (Wz this slot's z, Wx the iterate x, Wd the direction d; linear then angular); MB_MK a K slot's
  // marker (step + 1 when its brick holds a dynamic body's rows this step: pmgBodyJ's); MB_P a K slot's J^T z partials
  // (6 a body); MB_J a K slot's cells, MB_JW words a cell, each a body's face areas a_c / h^2 in quarters (pbBodyFaceFraction
  // is a multiple of 0.25, so the word is exact) and body + 1 (0 none). The words a_c, Q and M~ are fixed in a step, so
  // B = (1/h) J M~ J^T is one symmetric operator for every product the solve takes.
  const NB = GPU_RIGID_BODY_CAPACITY, KCAP = L.cap.k;
  const MB_W = 4 * NB, MB_MK = MB_W + 18 * NB, MB_P = MB_MK + KCAP, MB_J = mgpcgBodyWordsAt(KCAP), MB_WORDS = MB_J + 512 * MB_JW * KCAP;
  const bRW: BrickBinding = { name: "pmgB", kind: "rw", type: "array<u32>" };
  const cutRO: BrickBinding = { name: "cut", kind: "ro", type: "array<f32>" };
  const MB_B = bodies ? [bRW] : [];
  // A Z bearing's constraint needs the motor records and the density the rigid records are scaled by.
  const hinges = bodies?.density_kg_m3 !== undefined, MB_M = hinges ? [BODY_MOTORS_RO] : [];
  const MB = bodies ? /* wgsl */`
const MB_N:u32=${u(NB)};const MB_JW:u32=${u(MB_JW)};const MB_Q:u32=0u;const MB_W:u32=${u(MB_W)};const MB_MK:u32=${u(MB_MK)};const MB_P:u32=${u(MB_P)};const MB_J:u32=${u(MB_J)};
const MB_WZ:u32=0u;const MB_WX:u32=6u;const MB_WD:u32=12u;
fn mbF(i:u32)->f32{return bitcast<f32>(pmgB[i]);}
fn mbV(i:u32)->vec3f{return vec3f(mbF(i),mbF(i+1u),mbF(i+2u));}
// Brick slot's K slot when it holds this step's body rows (pmgBodyJ's marker), else NONE.
fn mbBrick(slot:u32)->u32{
  let k=nbFRec(slot,NB_REC_CUT);if(k==NB_NONE){return NB_NONE;}
  return select(NB_NONE,k,pmgB[MB_MK+k]==nbRing(cfg.x,NB_RING_STEP)+1u);
}
fn mbArea(w:u32)->vec3f{return vec3f(f32(i32(w&15u)-4),f32(i32((w>>4u)&15u)-4),f32(i32((w>>8u)&15u)-4))*0.25;}
fn mbWord(k:u32,l:u32,t:u32)->u32{return pmgB[MB_J+MB_JW*(512u*k+l)+t];}
// (B y)_c: (1/h) sum over cell (k, l)'s bodies of j_c . (W_o + alpha W_o2) (o2 = o: W_o alone); 0 off the body rows.
fn mbApply(k:u32,l:u32,c:vec3i,o:u32,alpha:f32,o2:u32)->f32{
  if(k==NB_NONE){return 0.0;}
  let h=nbRingF(cfg.x,NB_RING_H);var s=0.0;
  for(var t=0u;t<MB_JW;t++){
    let w=mbWord(k,l,t);let ib=(w>>12u)&31u;if(ib==0u){continue;}
    let i=ib-1u;let a=mbArea(w)*(h*h);let arm=h*vec3f(c)+mbV(MB_Q+4u*i);let base=MB_W+18u*i;
    var lin=mbV(base+o);var ang=mbV(base+o+3u);
    if(o2!=o){lin+=alpha*mbV(base+o2);ang+=alpha*mbV(base+o2+3u);}
    s+=dot(a,lin)+dot(cross(arm,a),ang);
  }
  return s/h;
}
// Lanes 0-5: the workgroup's sums of (lin, ang) in a fixed order (pSum512's tree, six at once); other lanes 0. A
// 512-lane workgroup in uniform control flow (three barriers); a next call's writes follow this call's reads.
var<workgroup> mbS6:array<f32,3072>;var<workgroup> mbS2:array<f32,384>;var<workgroup> mbS3:array<f32,48>;
fn mbSum6(lid:u32,lin:vec3f,ang:vec3f)->f32{
  mbS6[lid]=lin.x;mbS6[512u+lid]=lin.y;mbS6[1024u+lid]=lin.z;mbS6[1536u+lid]=ang.x;mbS6[2048u+lid]=ang.y;mbS6[2560u+lid]=ang.z;
  workgroupBarrier();
  if(lid<384u){let cc=lid/64u;let j=lid%64u;var s=0.0;for(var m=0u;m<8u;m++){s+=mbS6[512u*cc+64u*m+j];}mbS2[lid]=s;}
  workgroupBarrier();
  if(lid<48u){let cc=lid/8u;let j=lid%8u;var s=0.0;for(var m=0u;m<8u;m++){s+=mbS2[64u*cc+8u*m+j];}mbS3[lid]=s;}
  workgroupBarrier();
  var r=0.0;if(lid<6u){for(var m=0u;m<8u;m++){r+=mbS3[8u*lid+m];}}
  return r;
}
` : "";
  // The body kernels' rigid state: the bodies' poses (pbBrickBodiesWGSL: the ring's gate, couple's shape queries).
  const mbBodies = bodies ? pbBrickBodiesWGSL(bodies) + "\n" + /* wgsl */`
// A dynamic body with mass: the integrator's (rigidIsDynamic; a held or fixed body integrates nothing).
fn mbImplicit(i:u32)->bool{let b=bodies[i];return b.material.z>0.5&&b.material.z<1.5&&b.inverseMassInertia.x>0.0;}
// The implicit body whose rows a body's faces are: itself, or the dynamic parent a motor attaches it to (its faces
// move with the parent, plus the motor's prescribed turn, which the stamp's W carries), else MB_N (explicit).
fn mbOwner(i:u32)->u32{
  if(mbImplicit(i)){return i;}${hinges ? `
  let m=bodyMotors[i];if(m.pivotParent.w>0.5){let p=u32(m.pivotParent.w)-1u;if(p<${u(NB)}&&mbImplicit(p)){return p;}}` : ""}
  return ${u(NB)};
}
// The solve's bodies: the ring's gate with the coupling on, past the boot (the kick has no couple; step 0 is the boot's ring).
fn mbOn()->bool{return pbBrickBodiesOn()&&(nbRing(cfg.x,NB_RING_BODY_FLAGS)&NB_BODY_FLAG_COUPLING)!=0u&&nbRing(cfg.x,NB_RING_STEP)>0u;}
// A Z bearing (springHingeZ, the integrator's rigidKicked): the body turns about its axle and nothing else, so its
// row of M~ is s s^T / (I + c dt) with s = [z x arm; z] (arm the centre from the axle, I about the axle), and its V* is
// the bearing's own step without the fluid, w* = (I w - k (theta - neutral) dt) / (I + c dt), no gravity (the bearing
// carries the weight). A step that ends on an end stop is held there: no row, V* the stop's.
${hinges ? PB_MOTOR_WGSL : ""}
struct MBHinge{on:bool,arm:vec3f,inv:f32,dw:f32}
fn mbHinge(i:u32)->MBHinge{
  var out=MBHinge(false,vec3f(0.0),0.0,0.0);${hinges ? `
  let m=bodyMotors[i];if(m.pivotParent.w>-0.5){return out;}
  let b=bodies[i];let dt=nbRingF(cfg.x,NB_RING_DT);let rho=${Math.fround(bodies!.density_kg_m3!).toPrecision(9)};
  let arm=b.positionShape.xyz-m.pivotParent.xyz;
  let inertia=1.0/max(b.inverseMassInertia.w,1e-9)+dot(arm.xy,arm.xy)/b.inverseMassInertia.x;
  let raw=2.0*atan2(b.orientation.w,b.orientation.x)-m.offsetPhase.w;let theta=atan2(sin(raw),cos(raw));
  let w=b.angularVelocity.z;let den=inertia+m.axisSpeed.y*dt/rho;
  var ws=(inertia*w-m.axisSpeed.x*(theta-m.orientation.x)*dt/rho)/den;var inv=1.0/den;
  let next=theta+dt*ws;let held=clamp(next,m.axisSpeed.z,m.axisSpeed.w);
  if(held!=next){ws=(held-theta)/dt;inv=0.0;}
  out=MBHinge(true,arm,inv,ws-w);` : ""}
  return out;
}
` : "";
  // pmgBodyJ (the setup's head, after the rows; F_BODY, a workgroup a brick, as couple): a body brick's (K slot,
  // BMASK != 0) cells' face areas against its dynamic bodies, the RHS's V* (RHS -= dt h (a_c / h^2) . g) and the K
  // slot's marker; workgroup 0 writes the bodies' arm origins. A third dynamic body at one cell latches (0xb4).
  const bodyJ = bodies && kernel("pmgBodyJ", [CFG, setRW, dirRO, presRW, cutRO, BODIES_RO, BODY_CUTS_RO, bRW, ...MB_M], [], MB + mbBodies + pbBodyCoupleWGSL + /* wgsl */`
var<workgroup> mbHead:vec4u;var<workgroup> mbAny:atomic<u32>;
@compute @workgroup_size(512) fn pmgBodyJ(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  let e=nbGroup(wid);
  if(lid==0u){
    var head=vec4u(0u,0u,NB_NONE,0u);
    if(mbOn()&&e<nbListCount(NB_LIST_F_BODY)){
      let s=nbListSlot(NB_LIST_F_BODY,e);let k=nbFRec(s,NB_REC_CUT);
      if(k!=NB_NONE){
        let mask=bitcast<u32>(cut[NB_CUT_BMASK+k])&pbBodyMaskAll();var dyn=0u;
        var rem=mask;while(rem!=0u){let i=firstTrailingBit(rem);rem&=rem-1u;if(mbOwner(i)<MB_N){dyn|=1u<<i;}}
        head=vec4u(1u,s,k,dyn);
      }
    }
    mbHead=head;atomicStore(&mbAny,0u);
  }
  if(e==0u&&lid<pbBodyCount()){let q=pbWorldCell(vec3i(0))-pbBodyPositionOf(lid);pmgB[MB_Q+4u*lid]=bitcast<u32>(q.x);pmgB[MB_Q+4u*lid+1u]=bitcast<u32>(q.y);pmgB[MB_Q+4u*lid+2u]=bitcast<u32>(q.z);}
  let head=workgroupUniformLoad(&mbHead);
  if(head.x==0u){return;}
  let s=head.y;let k=head.z;let c=nbFOrigin(s)+nbLocalCoord(lid);let at=NB_STRIDE*s+lid;
  var w=array<u32,MB_JW>();var n=0u;var dRhs=0.0;
  if(head.w!=0u&&pres[NB_PRES_F_DIAG+at]>0.0&&cut[NB_CUT_FRAC+NB_STRIDE*k+lid]>1e-5){
    let h=nbRingF(cfg.x,NB_RING_H);let dt=nbRingF(cfg.x,NB_RING_DT);
    let g=vec3f(nbRingF(cfg.x,NB_RING_GRAVITY),nbRingF(cfg.x,NB_RING_GRAVITY+1u),nbRingF(cfg.x,NB_RING_GRAVITY+2u));
    var rem=head.w;
    while(rem!=0u){
      let i=firstTrailingBit(rem);rem&=rem-1u;
      let r=pbCoupleBody(i,c,1.0,0.0,1.0);if(!r.near){continue;}
      let q=vec3i(round(r.reaction*(4.0/(h*h))));
      if(all(q==vec3i(0))){continue;}
      // The row is the owner's: a motor-attached body's faces are its parent's (arms about the parent's centre).
      let o=mbOwner(i);
      // Merge into the owner's word (motor children share their parent's), else take the next free word.
      var merged=false;
      for(var t=0u;t<n;t++){
        if(((w[t]>>12u)&31u)!=o+1u){continue;}
        let m=vec3i(i32(w[t]&15u),i32((w[t]>>4u)&15u),i32((w[t]>>8u)&15u))-4+q;
        if(all(m>=vec3i(-4))&&all(m<=vec3i(11))){w[t]=u32(m.x+4)|(u32(m.y+4)<<4u)|(u32(m.z+4)<<8u)|((o+1u)<<12u);merged=true;}
        break;
      }
      if(!merged){
        if(n<MB_JW){w[n]=u32(q.x+4)|(u32(q.y+4)<<4u)|(u32(q.z+4)<<8u)|((o+1u)<<12u);n+=1u;}
        else{nbFail(NB_FAIL_UNSUPPORTED,0xb4000000u|nbFRec(s,NB_REC_KEY));}
      }
      let hg=mbHinge(o);
      if(hg.on){let a=0.25*vec3f(q)*(h*h);let z=vec3f(0.0,0.0,1.0);dRhs-=hg.dw*(dot(a,cross(z,hg.arm))+cross(pbWorldCell(c)-pbBodyPositionOf(o),a).z)/h;}
      else{dRhs-=dt*h*dot(0.25*vec3f(q),g);}
    }
  }
  for(var t=0u;t<MB_JW;t++){pmgB[MB_J+MB_JW*(512u*k+lid)+t]=w[t];}
  if(w[0]!=0u){atomicOr(&mbAny,1u);}
  if(dRhs!=0.0){pres[NB_PRES_F_RHS+at]+=dRhs;}
  workgroupBarrier();
  if(lid==0u){pmgB[MB_MK+k]=select(0u,nbRing(cfg.x,NB_RING_STEP)+1u,atomicLoad(&mbAny)!=0u);}
}`);
  // pmgBodyZ (F_BODY): a marked brick's J^T y partials (y = pres F Z: the guess in the setup, a slot's z after
  // pmgPostZ), 6 a body, into its K slot's MB_P words (0 for a body without rows there). open: a slot's (PH_OPEN).
  const bodyZKernel = (open: boolean) => bodies && kernel(open ? "pmgBodyZ" : "pmgBodyZ0", [CFG, setRW, dirRO, presRW, bRW], [], MB + /* wgsl */`
var<workgroup> mbHead2:vec2u;var<workgroup> mbMaskA:atomic<u32>;var<workgroup> mbMask:u32;var<workgroup> mbCount:u32;
@compute @workgroup_size(512) fn ${open ? "pmgBodyZ" : "pmgBodyZ0"}(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  let e=nbGroup(wid);
  if(lid==0u){
    var k=NB_NONE;var s=0u;
    if(${open ? "atomicLoad(&nbSet[PH_OPEN])!=0u&&" : ""}e<nbListCount(NB_LIST_F_BODY)){s=nbListSlot(NB_LIST_F_BODY,e);k=mbBrick(s);}
    mbHead2=vec2u(k,s);atomicStore(&mbMaskA,0u);
  }
  let hd=workgroupUniformLoad(&mbHead2);let k=hd.x;
  if(k==NB_NONE){return;}
  let s=hd.y;let c=nbFOrigin(s)+nbLocalCoord(lid);let y=pres[NB_PRES_F_Z+NB_STRIDE*s+lid];let h=nbRingF(cfg.x,NB_RING_H);
  var ib=array<u32,MB_JW>();var a=array<vec3f,MB_JW>();var tq=array<vec3f,MB_JW>();
  for(var t=0u;t<MB_JW;t++){
    let wt=mbWord(k,lid,t);ib[t]=(wt>>12u)&31u;
    if(ib[t]!=0u){atomicOr(&mbMaskA,1u<<(ib[t]-1u));a[t]=mbArea(wt)*(h*h*y);tq[t]=cross(h*vec3f(c)+mbV(MB_Q+4u*(ib[t]-1u)),a[t]);}
  }
  workgroupBarrier();
  if(lid==0u){mbMask=atomicLoad(&mbMaskA);mbCount=min(nbRing(cfg.x,NB_RING_BODY_COUNT),MB_N);}
  let mask=workgroupUniformLoad(&mbMask);
  let n=workgroupUniformLoad(&mbCount);
  for(var i=0u;i<n;i++){
    let base=MB_P+6u*(MB_N*k+i);
    if(((mask>>i)&1u)==0u){if(lid<6u){pmgB[base+lid]=0u;}continue;}
    var lin=vec3f(0.0);var ang=vec3f(0.0);
    for(var t=0u;t<MB_JW;t++){if(ib[t]==i+1u){lin+=a[t];ang+=tq[t];}}
    let v=mbSum6(lid,lin,ang);
    if(lid<6u){pmgB[base+lid]=bitcast<u32>(v);}
  }
}`);
  // pmgBodyGate (one lane, the setup's, after pmgBodyJ): the slots' pmgBodyZ and pmgBodyFold dispatch only while the
  // solve holds an implicit body (mbOn and mbImplicit, pmgBodyJ's tests): with none, pmgBodyJ marks no K slot, so every
  // pmgBodyZ workgroup returns at mbBrick and every pmgBodyFold writes W = M~ 0 = 0 over the zeros pmgBodyFold0 left,
  // the same words with no launch. The awning's five static bodies launched 472 empty 512-lane workgroups a slot.
  const bodyGate = bodies && kernel("pmgBodyGate", [CFG, setRW, dirRO, argsRW, BODIES_RO, BODY_CUTS_RO, ...MB_M], [], mbBodies + /* wgsl */`
@compute @workgroup_size(1) fn pmgBodyGate(){
  var on=false;
  if(mbOn()){for(var i=0u;i<pbBodyCount();i++){if(mbImplicit(i)){on=true;}}}
  let f=NB_ARGS_PER_LIST*NB_LIST_F_BODY+NB_ARGS_G1;
  args[P_GATE_BZ]=select(0u,args[f],on);args[P_GATE_BZ+1u]=select(1u,args[f+1u],on);args[P_GATE_BZ+2u]=1u;
  args[P_GATE_BF]=select(0u,${u(NB)},on);args[P_GATE_BF+1u]=1u;args[P_GATE_BF+2u]=1u;
}`);
  // pmgBodyFold (a workgroup a body): J^T y over F_BODY's marked bricks in list order, then W = M~ J^T y. The setup's
  // (init): Wx from the guess, Wz = Wd = 0. A slot's: Wz; x += alpha_old d and d = z + beta d (pmgDirection's, beta
  // from the same fold of r.z and PH_RZ) carried on the W vectors, so pmgDirection and pmgUpdate take B z and
  // B (x + alpha d) without another reduction.
  const bodyFoldKernel = (init: boolean) => bodies && kernel(init ? "pmgBodyFold0" : "pmgBodyFold", [CFG, setRW, dirRO, topRW, redRW, bRW, BODIES_RO, BODY_CUTS_RO, ...MB_M], init ? [] : ["red", "reduce"], MB + mbBodies + /* wgsl */`
var<workgroup> mbG:array<f32,6>;var<workgroup> mbCount:u32;${init ? "" : "var<workgroup> wOpenB:u32;var<workgroup> wNF:u32;var<workgroup> wNC:u32;"}
@compute @workgroup_size(512) fn ${init ? "pmgBodyFold0" : "pmgBodyFold"}(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  let i=wid.x;${init ? "" : `
  if(lid==0u){wOpenB=atomicLoad(&nbSet[PH_OPEN]);wNF=min(pmgTop[T_RBN],NB_FCAP);wNC=nbListCount(NB_LIST_C_ALL);}
  if(workgroupUniformLoad(&wOpenB)==0u){return;}
  let rz=pFixed(lid,R_ZF,workgroupUniformLoad(&wNF),R_ZC,workgroupUniformLoad(&wNC));`}
  if(lid==0u){mbCount=pbBodyCount();}
  if(i>=workgroupUniformLoad(&mbCount)){return;}
  let n=nbListCount(NB_LIST_F_BODY);
  var lin=vec3f(0.0);var ang=vec3f(0.0);
  for(var e=lid;e<n;e+=512u){let k=mbBrick(nbListSlot(NB_LIST_F_BODY,e));if(k!=NB_NONE){let b=MB_P+6u*(MB_N*k+i);lin+=mbV(b);ang+=mbV(b+3u);}}
  let v=mbSum6(lid,lin,ang);
  if(lid<6u){mbG[lid]=v;}
  workgroupBarrier();
  if(lid==0u){
    var wl=vec3f(0.0);var wa=vec3f(0.0);
    if(mbImplicit(i)){
      let b=bodies[i];let q=b.orientation;
      let hg=mbHinge(i);
      if(hg.on){
        let dw=hg.inv*(mbG[5]+cross(hg.arm,vec3f(mbG[0],mbG[1],mbG[2])).z);
        wl=dw*cross(vec3f(0.0,0.0,1.0),hg.arm);wa=vec3f(0.0,0.0,dw);
      }else{
        wl=b.inverseMassInertia.x*vec3f(mbG[0],mbG[1],mbG[2]);
        wa=pbQuatRotate(q,b.inverseMassInertia.yzw*pbQuatRotate(vec4f(q.x,-q.yzw),vec3f(mbG[3],mbG[4],mbG[5])));
      }
    }
    let base=MB_W+18u*i;${init ? `
    for(var j=0u;j<18u;j++){pmgB[base+j]=0u;}
    pmgB[base+MB_WX]=bitcast<u32>(wl.x);pmgB[base+MB_WX+1u]=bitcast<u32>(wl.y);pmgB[base+MB_WX+2u]=bitcast<u32>(wl.z);
    pmgB[base+MB_WX+3u]=bitcast<u32>(wa.x);pmgB[base+MB_WX+4u]=bitcast<u32>(wa.y);pmgB[base+MB_WX+5u]=bitcast<u32>(wa.z);` : `
    var beta=0.0;
    if(cfg.z>0u){let old=bitcast<f32>(atomicLoad(&nbSet[PH_RZ]));beta=select(0.0,rz/old,old!=0.0);}
    let alpha=bitcast<f32>(atomicLoad(&nbSet[PH_ALPHA]));
    var wz=array<f32,6>(wl.x,wl.y,wl.z,wa.x,wa.y,wa.z);
    for(var j=0u;j<6u;j++){
      let d=mbF(base+MB_WD+j);
      pmgB[base+MB_WZ+j]=bitcast<u32>(wz[j]);
      pmgB[base+MB_WX+j]=bitcast<u32>(mbF(base+MB_WX+j)+alpha*d);
      pmgB[base+MB_WD+j]=bitcast<u32>(wz[j]+beta*d);
    }`}
  }
}`);

  // ---- setup ---------------------------------------------------------------
  // The floating components' launch (brick engine: pressure-floating-composite.wgsl.ts), C_ALL's pages then the setup's
  // row bricks (HB's count from pmgListArgs, or F_ALL's), and their counters zeroed.
  const floating = !L.detail;
  const setupClear = kernel("pmgSetupClear", [CFG, setRW, redRW, ...(floating ? [argsRW, topRW] : [])], [], /* wgsl */`
@compute @workgroup_size(128) fn pmgSetupClear(@builtin(local_invocation_index) lid:u32){
  if(lid<8u){pmgRed[lid]=0.0;}${floating ? `
  if(lid>0u&&lid<=${FL_GO}u){pmgTop[T_FL+lid]=0u;}
  if(lid==0u){
    let n=nbListCount(NB_LIST_C_ALL)+${live ? "pmgTop[T_FL]" : "nbListCount(NB_LIST_F_ALL)"};${live ? "" : "pmgTop[T_FL]=nbListCount(NB_LIST_F_ALL);"}
    args[P_GATE_FL]=min(n,NB_FOLD);args[P_GATE_FL+1u]=max(1u,(n+NB_FOLD-1u)/NB_FOLD);args[P_GATE_FL+2u]=1u;
  }` : ""}
  if(lid==0u){
    atomicStore(&nbSet[PH_RMAX],0u);atomicStore(&nbSet[PH_ALPHA],0u);atomicStore(&nbSet[PH_RZ],0u);
    atomicStore(&nbSet[PH_ITERATIONS],0u);atomicStore(&nbSet[PH_OPEN],0u);
    atomicStore(&nbSet[PH_FLIPS],0u);atomicStore(&nbSet[PH_WALLS],0u);atomicStore(&nbSet[PH_DECIDES],0u);atomicStore(&nbSet[PH_RMAXW],0u);atomicStore(&nbSet[PH_NSCALE],0u);
    for(var j=0u;j<4u;j++){atomicStore(&nbSet[PH_AUDIT+j],0u);}
    atomicAnd(&nbSet[NB_H_STATE],~NB_STATE_PRESSURE_CAP);
  }
}`);

  // setupF (a brick of F_ALL): r = b - A x, max|r|, D and Q cleared, the first brick pass from zero into W0, the brick's
  // L1 and L2 rows aggregated, and the stage cache (P_STG). A brick without a row and without a coupling (on the tiered
  // dam ~5 in 6 of F_ALL: the native tiles' bricks) has all of these 0, so it writes its zeros and returns before the
  // stage, the apply, the pass and the aggregation (bitwise the full path's values: every sum is of zeros).
  // pmgGuess (a brick of the setup's rows, before setupF): Z = x0 + D^-1 (b - A x0) on the h rows, x0 elsewhere (Saad
  // 2003 §4.1, the seep's pcgGuess). A row's ghost-fluid diagonal changes with the surface, and a warm row whose
  // diagonal grew starts with a residual of about D x0: on the tiered dam (steps 16-22) the start's max|r| is 1e5-3e5
  // 1/s on the surface rows, 1.2e3-1.5e3 after the step, and the composite model took 6.2 PCG iterations from it where
  // it took 8.0 from x0. Native rows keep x0 (their apply needs the seam list, which coarsenC builds after the setup;
  // the model's iterations were the same as with them stepped). setupF reads Z for its residual and writes X = Z, and
  // the stage it would build (pStageW) is this kernel's.
  const guess = kernel("pmgGuess", FBT, ["pres", "stage"],
    fineApply("pApplyG", (s, l) => `pres[NB_PRES_F_X+NB_STRIDE*${s}+${l}]`, (cs, i) => `pres[NB_PRES_C_X+NB_STRIDE*${cs}+${i}]`) + /* wgsl */`
var<workgroup> wGLiveA:atomic<u32>;var<workgroup> wGLive:u32;
@compute @workgroup_size(512) fn pmgGuess(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  ${fHead("atomicStore(&wGLiveA,0u);")}let o=nbFOrigin(slot);let b=o>>vec3u(3u);
  let l=lid;let at=NB_STRIDE*slot+l;let d=pDiag(slot,l);
  // setupF's live test (a row or a coupling): a brick without either is setupF's early return, which reads neither Z
  // nor the stage, so it writes neither (the F_ALL path then leaves the bricks off HB as the live path does).
  workgroupBarrier();
  if(d>0.0||any(vec3f(pK(0u,slot,l),pK(1u,slot,l),pK(2u,slot,l))!=vec3f(0.0))||any(vec3f(pKU(0u,slot,l),pKU(1u,slot,l),pKU(2u,slot,l))!=vec3f(0.0))){atomicOr(&wGLiveA,1u);}
  workgroupBarrier();
  if(lid==0u){wGLive=atomicLoad(&wGLiveA);}
  if(workgroupUniformLoad(&wGLive)==0u){return;}
  pStage(slot,lid);workgroupBarrier();
  pStageW(slot,lid);
  var x=pres[NB_PRES_F_X+at];
  if(d>0.0){x+=(pP(NB_PRES_F_RHS,slot,l)-pApplyG(b,o+nbLocalCoord(l),slot,l))/d;}
  pres[NB_PRES_F_Z+at]=x;
}`);
  const X0 = guessOn ? "NB_PRES_F_Z" : "NB_PRES_F_X";
  const setupF = kernel("pmgSetupF", [...FBT, ...MB_B], ["pres", "stage", "reduce", "tile"],
    fineApply("pApplyR", (s, l) => `pres[${X0}+NB_STRIDE*${s}+${l}]`, (cs, i) => `pres[NB_PRES_C_X+NB_STRIDE*${cs}+${i}]`) + MB + /* wgsl */`
var<workgroup> wD:array<f32,512>;var<workgroup> wK:array<vec3f,512>;var<workgroup> wKU:array<vec3f,512>;var<workgroup> w1D:array<f32,64>;var<workgroup> w1K:array<vec3f,64>;var<workgroup> w1KU:array<vec3f,64>;
var<workgroup> wLive:u32;
// The aggregates with a child coupled to a carried row: [0] [1] this brick's L1 (bit pI1), [2] its tiles (bit pI4), [3 + a]
// the brick below along a's L1 aggregates at c1[a] 3 (bit c1[a+1] + 4 c1[a+2]) and tiles at c2[a] 1 (bit 16 + c2[a+1] + 2 c2[a+2]).
var<workgroup> wCarry:array<atomic<u32>,6>;
// Whether h row c (slot s, local l, seen from brick b) links to a carried row: a native (or DEEP16) row below or above.
fn pCarryLinks(b:vec3i,c:vec3i,s:u32,l:u32)->bool{
  for(var a=0u;a<3u;a++){let e=pUnit(a);
    if(pNatAt(b,c-e)!=NB_NONE&&pK(a,s,l)!=0.0){return true;}
    if(pNatAt(b,c+e)!=NB_NONE&&pKU(a,s,l)!=0.0){return true;}}
  return false;
}
fn pCarryBit(w:u32,bit:u32)->bool{return ((atomicLoad(&wCarry[w])>>bit)&1u)!=0u;}
// An h aggregate's W squared: P_OCCH with a child coupled to a carried row, else P_OC.
fn pOcH(carry:bool)->f32{return select(P_OC,P_OCCH,carry);}
@compute @workgroup_size(512) fn pmgSetupF(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  ${fHead()}let o=nbFOrigin(slot);let b=o>>vec3u(3u);
  let l=lid;let d=pDiag(slot,l);
  let kl=vec3f(pK(0u,slot,l),pK(1u,slot,l),pK(2u,slot,l));let kh=vec3f(pKU(0u,slot,l),pKU(1u,slot,l),pKU(2u,slot,l));
  let rows=pMax512(lid,select(0.0,1.0,d>0.0));
  let links=pMax512(lid,select(0.0,1.0,any(kl!=vec3f(0.0))||any(kh!=vec3f(0.0))));
  // RBF: the brick's row quadrants (bit (x >> 2 & 1) | (z >> 2 & 1) << 1 of a row's local cell), 0 with no row: the
  // shifted blocks (pmgCoarsenTop SB) each cover one quadrant of four bricks, and list only those holding a row.
  let quad=pOr512(lid,select(0u,1u<<(((u32(nbLocalCoord(l).x)>>2u)&1u)|(((u32(nbLocalCoord(l).z)>>2u)&1u)<<1u)),d>0.0));
  if(lid==0u){pmgTop[T_RBF+slot]=quad;wLive=select(0u,1u,rows>0.0||links>0.0);}
  let at=NB_STRIDE*slot+l;
  pres[NB_PRES_F_D+at]=0.0;pres[NB_PRES_F_Q+at]=0.0;
  let cs=nbFRec(slot,NB_REC_PARENT);
  if(workgroupUniformLoad(&wLive)==0u){
    pres[NB_PRES_F_R+at]=0.0;
    if(lid<64u){pmgF[pL1(CH_D,slot,lid)]=0.0;for(var a=0u;a<3u;a++){pmgF[pL1(CH_K+a,slot,lid)]=0.0;pmgF[pL1(CH_KU+a,slot,lid)]=0.0;}}
    if(lid<8u){let i2=nbLocal((o>>vec3u(2u))+pC4(lid));pmgC[pL2(CH_D,cs,i2)]=0.0;for(var a=0u;a<3u;a++){pmgC[pL2(CH_K+a,cs,i2)]=0.0;pmgC[pL2(CH_KU+a,cs,i2)]=0.0;}}
    return;
  }
  ${guessOn ? "pStageK(slot,lid);workgroupBarrier();pres[NB_PRES_F_X+at]=pres[NB_PRES_F_Z+at];" : "pStage(slot,lid);workgroupBarrier();\n  pStageW(slot,lid);"}
  let lc=nbLocalCoord(l);let c=o+lc;let ti=pTi(lc);
  {let ku=pRowKU(b,c,slot,l);let ra=P_RKU+3u*NB_STRIDE*slot+l;pmgF[ra]=ku.x;pmgF[ra+NB_STRIDE]=ku.y;pmgF[ra+2u*NB_STRIDE]=ku.z;}
  var r=0.0;
  if(d>0.0){r=pP(NB_PRES_F_RHS,slot,l)-pApplyR(b,c,slot,l)${bodies ? "-mbApply(mbBrick(slot),l,c,MB_WX,0.0,MB_WX)" : ""};}
  pres[NB_PRES_F_R+at]=r;
  let rmax=pMax512(lid,abs(r));
  if(lid==0u){atomicMax(&nbSet[PH_RMAX],bitcast<u32>(rmax));}
  // The first brick pass of the next V-cycle: from zero, so its halo is zero.
  pTileZero(lid);
  let row=pRow(b,c);
  pSmooth(row,c,ti,r,false);
  if(row.d>0.0){pmgF[P_W0+NB_STRIDE*slot+l]=tp[ti];}
  // Galerkin aggregation over 2^3 children, A_c = W^-1 P^T A P W^-1 (W per aggregate, 1 on a native row; the
  // composite model): a child's lower coupling is internal (subtracted twice from D) when its coordinate along a is
  // odd, else it crosses to the parent's lower neighbour, an aggregate (over both W) or a native row (over this W).
  // Upper links (KU) reach native rows only.
  // L2 -> L3 runs in pmgCoarsenC, beside the native rows. W is per aggregate (pOcH): this brick's rows' carried links,
  // and the brick below along a's two (L1) and four (tiles) layers of rows next to this brick.
  if(lid<6u){atomicStore(&wCarry[lid],0u);}
  workgroupBarrier();
  if(d>0.0&&pCarryLinks(b,c,slot,l)){let i1=pI1(lc>>vec3u(1u));atomicOr(&wCarry[i1>>5u],1u<<(i1&31u));atomicOr(&wCarry[2],1u<<pI4(lc>>vec3u(2u)));}
  for(var j=lid;j<768u;j+=512u){
    let a=j>>8u;let r=j&255u;let u=(a+1u)%3u;let v=(a+2u)%3u;
    var q=vec3i(0);q[a]=4+i32(r>>6u);q[u]=i32(r&7u);q[v]=i32((r>>3u)&7u);
    let cn=o-8*pUnit(a)+q;let sn=pSlotAt(b,cn);
    if(sn!=NB_NONE){
      let ln=nbLocal(cn);
      if(pDiag(sn,ln)>0.0&&pCarryLinks(b,cn,sn,ln)){
        var bits=1u<<(16u+u32(q[u]>>2u)+2u*u32(q[v]>>2u));
        if(q[a]>=6){bits|=1u<<(u32(q[u]>>1u)+4u*u32(q[v]>>1u));}
        atomicOr(&wCarry[3u+a],bits);
      }
    }
  }
  wD[l]=max(d,0.0);wK[l]=kl;wKU[l]=kh;
  workgroupBarrier();
  if(lid<64u){
    let c1=pC1(lid);var D=0.0;var K=vec3f(0.0);var KU=vec3f(0.0);
    for(var m=0u;m<8u;m++){
      let q=2*c1+pC4(m);let i=nbLocal(q);D+=wD[i];
      for(var a=0u;a<3u;a++){let w=wK[i][a];if((q[a]&1)==1){D-=2.0*w;KU[a]+=wKU[i][a];}else{K[a]+=w;}}
    }
    let g1=(o>>vec3u(1u))+c1;let oc=pOcH(pCarryBit(lid>>5u,lid&31u));let sw=sqrt(oc);
    for(var a=0u;a<3u;a++){
      var wn=1.0;
      if(pNatAt(b,2*(g1-pUnit(a)))==NB_NONE){
        let u=(a+1u)%3u;let v=(a+2u)%3u;
        if(c1[a]>0){let n=pI1(c1-pUnit(a));wn=sqrt(pOcH(pCarryBit(n>>5u,n&31u)));}
        else{wn=sqrt(pOcH(pCarryBit(3u+a,u32(c1[u])+4u*u32(c1[v]))));}
      }
      K[a]/=sw*wn;
    }
    D/=oc;KU/=sw;w1D[lid]=D;w1K[lid]=K;w1KU[lid]=KU;
    pmgF[pL1(CH_D,slot,lid)]=D;for(var a=0u;a<3u;a++){pmgF[pL1(CH_K+a,slot,lid)]=K[a];pmgF[pL1(CH_KU+a,slot,lid)]=KU[a];}
  }
  workgroupBarrier();
  if(lid<8u){
    let c2=pC4(lid);var D=0.0;var K=vec3f(0.0);var KU=vec3f(0.0);
    for(var m=0u;m<8u;m++){
      let q=2*c2+pC4(m);let i=pI1(q);D+=w1D[i];
      for(var a=0u;a<3u;a++){let w=w1K[i][a];if((q[a]&1)==1){D-=2.0*w;KU[a]+=w1KU[i][a];}else{K[a]+=w;}}
    }
    let T=(o>>vec3u(2u))+c2;let oc=pOcH(pCarryBit(2u,lid));let sw=sqrt(oc);
    for(var a=0u;a<3u;a++){
      var wn=1.0;
      if(pNatAt(b,4*(T-pUnit(a)))==NB_NONE){
        let u=(a+1u)%3u;let v=(a+2u)%3u;
        if(c2[a]>0){wn=sqrt(pOcH(pCarryBit(2u,pI4(c2-pUnit(a)))));}
        else{wn=sqrt(pOcH(pCarryBit(3u+a,16u+u32(c2[u])+2u*u32(c2[v]))));}
      }
      K[a]/=sw*wn;
    }
    D/=oc;KU/=sw;
    let i2=nbLocal(T);
    pmgC[pL2(CH_D,cs,i2)]=D;for(var a=0u;a<3u;a++){pmgC[pL2(CH_K+a,cs,i2)]=K[a];pmgC[pL2(CH_KU+a,cs,i2)]=KU[a];}
  }
}`);

  // ---- the live lists (mgLive) -------------------------------------------------------------------------------------
  // On the tiered dam 2879 of F_ALL's 3492 bricks hold no h-owned tile (the native interior), yet each launched a
  // workgroup of rowsF (512 lanes, 30 KB of shared memory), setupF and projectF, which returned at once: those
  // kernels' residency held a core to a few workgroups, so the empty ones cost 296 / 171 / 202 us a step (measured,
  // the kernels returning at their heads over F_ALL), and their zero rows were rewritten every step.
  // pressureRowsList (the engine's operator over F_ALL G1: a lane a brick, so 1 in 64 workgroups works) appends
  // - HB: a brick with an h-owned tile (the h rows' kernels' own test, nbTileOwnerH);
  // - HP: one with an h-owned tile among the 3^3 from its origin tile - 1 (projectF's: HB is a subset);
  // - ZL: off HB without a certificate that its zero rows hold since the last step: rowsF's B X RHS DIAG PPHI K KU,
  //   setupF's D Q R, the L1 rows and the 8 L2 rows (pressureRowsZero writes them, the values the F_ALL path's heads
  //   wrote). Only lane P writes these rows of a brick (setInit zeroes an entering one's pres), and off HB none of P's
  //   kernels does, so a brick that was off HB the step before (same key, same parent C slot) still holds them;
  // - RL: off HP without a certificate that its FLAGS bits 7-10 are clear since the last step (pressureProjectRest
  //   clears them, the engine's project; only projectF on HP and the rows on HB write them);
  // and writes the CUT latch and RBF 0 off HB. HB's bricks run the h rows' kernels unchanged, so the rows, the solve
  // and the projection are the F_ALL path's bit for bit (the composite live lists' GPU test). The append order varies;
  // no reduction reads it (RB is coarsenTop's).
  // The counts go through pmgTop, not the arguments: rowsList is dispatched from the arguments buffer (F_ALL G1), which
  // a dispatch may not also bind writable. pmgListArgs (one lane, after rowsList) moves them on and zeroes the counts
  // for the next step's appends (a step's operator and setup always run together, so the counts are 0 between steps).
  const topA: BrickBinding = { name: "pmgTop", kind: "rw", type: "array<atomic<u32>>" };
  const listArgs = kernel("pmgListArgs", [CFG, setRW, fRW, argsRW, topA], [], /* wgsl */`
@compute @workgroup_size(1) fn pmgListArgs(){
  for(var k=0u;k<4u;k++){
    // Each list holds at most F_ALL's bricks (NB_FCAP words): a larger count is a fault, latched, and the dispatch is
    // held to the list (the engine's indirect bound, lane E, 2026-11-17).
    var n=atomicLoad(&pmgTop[T_HBN+k]);atomicStore(&pmgTop[T_HBN+k],0u);
    if(n>NB_FCAP){nbFail(NB_FAIL_LIST,0x50000000u|(k<<24u)|min(n,0xffffffu));n=NB_FCAP;}
    if(k==3u){pmgF[P_RLN]=f32(n);continue;}
    let a=P_GATE_HB+3u*k;args[a]=min(n,NB_FOLD);args[a+1u]=max(1u,(n+NB_FOLD-1u)/NB_FOLD);args[a+2u]=1u;
    if(k==0u){atomicStore(&pmgTop[T_FL],n);}
  }
  atomicStore(&pmgTop[T_DRYN],0u);
}`);
  const rowsList = kernel("pressureRowsList", [CFG, setRW, dirRO, fRW, topA], [], /* wgsl */`
var<workgroup> wCount:u32;var<workgroup> wN:array<atomic<u32>,4>;var<workgroup> wB:array<u32,4>;
// nbTileOwnerH (brick-owner.wgsl.ts), the h rows' kernels' test: a lattice tile of a resident page, h-owned.
fn pOwnerT(t:vec3i)->bool{
  if(!(all(t>=vec3i(0))&&all(4*t<NB_LATTICE))){return false;}
  let cs=nbCSlotOfPage(t>>vec3u(3u));if(cs==NB_NONE){return false;}
  let q=vec3u(t&vec3i(7));return nbTileH(cs,q.x|(q.y<<3u)|(q.z<<6u));
}
@compute @workgroup_size(64) fn pressureRowsList(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  if(lid==0u){wCount=nbListCount(NB_LIST_F_ALL);}
  if(lid<4u){atomicStore(&wN[lid],0u);}
  let n=workgroupUniformLoad(&wCount);let e0=64u*nbGroup(wid);if(e0>=n){return;}
  let e=e0+lid;var bits=0u;var slot=0u;
  if(e<n){
    slot=nbListSlot(NB_LIST_F_ALL,e);let T0=nbFOrigin(slot)>>vec3u(2u);
    // Bit 0 HB (the brick's own tiles, d in 1..2), bit 1 HP.
    for(var i=0u;i<27u;i++){
      let d=vec3i(i32(i%3u),i32((i/3u)%3u),i32(i/9u));
      if(pOwnerT(T0-vec3i(1)+d)){bits|=2u;if(all(d>=vec3i(1))){bits|=1u;}}
    }
    let key=nbFRec(slot,NB_REC_KEY);let cs=nbFRec(slot,NB_REC_PARENT);let step=nbRing(cfg.x,NB_RING_STEP);
    let same=atomicLoad(&pmgTop[T_ZK+slot])==key&&atomicLoad(&pmgTop[T_ZC+slot])==cs;
    atomicStore(&pmgTop[T_ZK+slot],key);atomicStore(&pmgTop[T_ZC+slot],cs);
    if((bits&1u)==0u){
      ${cuts ? `// A brick of 4h tiles only may hold a cut, a static one's or a body's dry brick (lane E's static rule, lane A2's
      // body rule, cdBodyHeld); a liquid native row in one latches in rowsC.` : "if(nbFRec(slot,NB_REC_CUT)!=NB_NONE){nbFail(NB_FAIL_UNSUPPORTED,key);}"}
      atomicStore(&pmgTop[T_RBF+slot],0u);
      if(!(same&&atomicLoad(&pmgTop[T_ZS+slot])==step+1u)){bits|=4u;}
      atomicStore(&pmgTop[T_ZS+slot],step+2u);
    } else {atomicStore(&pmgTop[T_ZS+slot],0u);}
    if((bits&2u)==0u){
      if(!(same&&atomicLoad(&pmgTop[T_FS+slot])==step+1u)){bits|=8u;}
      atomicStore(&pmgTop[T_FS+slot],step+2u);
    } else {atomicStore(&pmgTop[T_FS+slot],0u);}
  }
  var at=vec4u(0u);
  for(var k=0u;k<4u;k++){if(((bits>>k)&1u)!=0u){at[k]=atomicAdd(&wN[k],1u);}}
  workgroupBarrier();
  if(lid<4u){wB[lid]=atomicAdd(&pmgTop[T_HBN+lid],atomicLoad(&wN[lid]));}
  workgroupBarrier();
  var lists=array<u32,4>(P_HBL,P_HPL,P_ZLL,P_RLL);
  for(var k=0u;k<4u;k++){if(((bits>>k)&1u)!=0u&&wB[k]+at[k]<NB_FCAP){pmgF[lists[k]+wB[k]+at[k]]=f32(slot);}}
}`);
  // pressureRowsZero: a workgroup a brick of ZL (setup, before the rows): the zero rows off HB.
  const rowsZero = kernel("pressureRowsZero", [CFG, setRW, dirRO, presRW, fRW, cRW], [], /* wgsl */`
@compute @workgroup_size(64) fn pressureRowsZero(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  let slot=u32(pmgF[P_ZLL+nbGroup(wid)]);
  for(var j=0u;j<8u;j++){
    let at=NB_STRIDE*slot+lid+64u*j;
    pres[NB_PRES_F_B+at]=0.0;pres[NB_PRES_F_X+at]=0.0;pres[NB_PRES_F_RHS+at]=0.0;pres[NB_PRES_F_DIAG+at]=0.0;pres[NB_PRES_F_PPHI+at]=0.0;
    pres[NB_PRES_F_K0+at]=0.0;pres[NB_PRES_F_K1+at]=0.0;pres[NB_PRES_F_K2+at]=0.0;pres[NB_PRES_F_KU0+at]=0.0;pres[NB_PRES_F_KU1+at]=0.0;pres[NB_PRES_F_KU2+at]=0.0;
    pres[NB_PRES_F_D+at]=0.0;pres[NB_PRES_F_Q+at]=0.0;pres[NB_PRES_F_R+at]=0.0;
  }
  pmgF[pL1(CH_D,slot,lid)]=0.0;for(var a=0u;a<3u;a++){pmgF[pL1(CH_K+a,slot,lid)]=0.0;pmgF[pL1(CH_KU+a,slot,lid)]=0.0;}
  if(lid<8u){
    let cs=nbFRec(slot,NB_REC_PARENT);let i2=nbLocal((nbFOrigin(slot)>>vec3u(2u))+pC4(lid));
    pmgC[pL2(CH_D,cs,i2)]=0.0;for(var a=0u;a<3u;a++){pmgC[pL2(CH_K+a,cs,i2)]=0.0;pmgC[pL2(CH_KU+a,cs,i2)]=0.0;}
  }
}`);
  // The h rows' kernels over the lists (labels "operator" and "project", the F_ALL path's areas): rowsF and
  // tileRoots on HB, projectF on HP.
  const KL = live ? pressureCompositeKernels(L, { rowsF: ["operator", "nbOperator"], projectF: ["project", "project"] }, { faces: M.FC, live: { hb: M.HBL, hp: M.HPL, rl: M.RLL, rln: M.RLN, dry: M.DRY, dryl: M.DRYL, dryn: M.top.DRYN }, cuts }) : undefined;

  // A live F slot holds the brick of tile T (seen from page p), so setupF (over F_ALL) wrote T's L2 row.
  const LIQUID_TILE = /* wgsl */`
fn pLiquidTile(p:vec3i,T:vec3i)->bool{
  let s=qPage(p,T,3u);if(s==NB_NONE){return false;}
  return nbChild(s,nbBrickLocal(T>>vec3u(1u)))<NB_SEAM;
}`;
  // Per page, a lane a tile: a native row's setup residual r = b - A x (max |r|/64), D = Q = 0, and its
  // L2 row (DIAG and the native K, or the F2 tile below's KU); an h tile without a liquid F brick is
  // cleared. Then L2 -> L3 -> L4 -> L5, and the page's native row count in L5 KU0.
  const coarsenC = kernel("pmgCoarsenC", CBP, ["pres", "cstage", "reduce", "seam"], LIQUID_TILE + SEAM_BUILD +
    nativeApplyDiff("pApplyNX", "pSeamX", (cs, i) => `pres[NB_PRES_C_X+NB_STRIDE*${cs}+${i}]`, (s, l) => `pres[NB_PRES_F_X+NB_STRIDE*${s}+${l}]`, (s, i, t, a) => `pcNbrX(${s},${i},${t},T,${a})`) + /* wgsl */`
var<workgroup> w2D:array<f32,512>;var<workgroup> w2K:array<vec3f,512>;var<workgroup> wNat:atomic<u32>;
var<workgroup> w3D:array<f32,64>;var<workgroup> w3K:array<vec3f,64>;var<workgroup> w4D:array<f32,8>;var<workgroup> w4K:array<vec3f,8>;
var<workgroup> wDeep:u32;var<workgroup> wLow:array<u32,3>;var<workgroup> wSeamA:atomic<u32>;var<workgroup> wSeamU:u32;
// The aggregates with a child coupled to a carried DEEP16 row (pmgSetupF's wCarry, a level up): [0] [1] this page's L3
// (bit pI1), [2] its L4 (bit pI4), [3 + a] the page below along a's L3 at c3[a] 3 and L4 at c4[a] 1; wDeepNb: a DEEP16
// page among the 26 neighbours (else no row here is coupled to one).
var<workgroup> wCarryC:array<atomic<u32>,6>;var<workgroup> wDeepNb:atomic<u32>;
// Whether native tile T (page slot s, local i, seen from page p) is coupled to a DEEP16 row: its own lower link into a
// DEEP16 page, or a DEEP16 page's lower link into it (pressure-deep16.wgsl.ts' seam K). An h tile never is: the DEEP
// hood keeps h tiles off a DEEP16 page, and rowsD (and rcDeepPage) latch FAIL on an h tile across a 16h face, so the
// oracle's rule (a child linked to a carried row) flags native tiles only (brick-deep16.test.ts, the splash).
fn pcCarryC(p:vec3i,T:vec3i,s:u32,i:u32)->bool{
  if(nbTileH(s,i)||!(pres[NB_PRES_C_DIAG+NB_STRIDE*s+i]>0.0)){return false;}
  for(var a=0u;a<3u;a++){
    let e=pUnit(a);
    if(pTileIn(T-e)){let sl=qPage(p,T-e,3u);if(sl!=NB_NONE&&pdDeep16(sl)&&pCK(a,s,i)!=0.0){return true;}}
    if(pTileIn(T+e)){let su=qPage(p,T+e,3u);if(su!=NB_NONE&&pdDeep16(su)&&pCK(a,su,nbLocal(T+e))!=0.0){return true;}}
  }
  return false;
}
fn pcCarryBit(w:u32,bit:u32)->bool{return ((atomicLoad(&wCarryC[w])>>bit)&1u)!=0u;}
// A 4h-and-up aggregate's W squared: P_OCCC with a child coupled to a DEEP16 row, else P_OC.
fn pOcC(carry:bool)->f32{return select(P_OC,P_OCCC,carry);}
// A native row's neighbour X: a DEEP16 cell's X16 carried by the row's own seam head (pressure-deep16.wgsl.ts).
fn pcNbrX(s:u32,i:u32,Tn:vec3i,T:vec3i,a:u32)->f32{if(pdDeep16(s)){return pdSeen(pdX16(s,Tn),T,a);}return pres[NB_PRES_C_X+NB_STRIDE*s+i];}
// A DEEP16 page (pressure-deep16.wgsl.ts; pressure-composite-model.ts's deep rows): its tiles carry nothing (L2 D 0,
// the seam K, EPRE N0 N1 0, PCG vectors 0 off the origins), its L3 rows D 0 and the exiting L2 K over P_SOCCC (the
// carried row's link to an aggregate), its L4 rows the 16h rows themselves (D the row's, K 16 to a DEEP16 cell or the
// L3 links over P_SOCCC to a native page's aggregate), L5 from them; each row's residual in face-difference form
// (b - sum k (X16 - x_n), x_n a DEEP16 cell's X16 or the native tile's x - head) over 4096.
fn pcDeepPage(p:vec3i,cs:u32,i:u32){
  let tl=nbLocalCoord(i);let at=NB_STRIDE*cs+i;let origin=all((tl&vec3i(3))==vec3i(0));
  let K=vec3f(pCK(0u,cs,i),pCK(1u,cs,i),pCK(2u,cs,i));
  if(!origin){pres[NB_PRES_C_R+at]=0.0;}
  pres[NB_PRES_C_D+at]=0.0;pres[NB_PRES_C_Q+at]=0.0;pmgC[P_SEAMT+512u*cs+i]=0.0;if(i==0u){pmgC[P_SEAMN+cs]=0.0;}
  pmgC[pL2(CH_D,cs,i)]=0.0;pmgC[pL2(CH_B,cs,i)]=0.0;pmgC[pL2(CH_EPRE,cs,i)]=0.0;pmgC[pL2(CH_N0,cs,i)]=0.0;pmgC[pL2(CH_N1,cs,i)]=0.0;pmgC[pL2(CH_R1,cs,i)]=0.0;
  for(var a=0u;a<3u;a++){pmgC[pL2(CH_K+a,cs,i)]=K[a];}
  w2K[i]=K;
  workgroupBarrier();
  if(i<64u){
    let c3=pC1(i);var K3=vec3f(0.0);
    for(var m=0u;m<8u;m++){let q=2*c3+pC4(m);let k=nbLocal(q);for(var a=0u;a<3u;a++){if((q[a]&1)==0){K3[a]+=w2K[k][a];}}}
    K3/=P_SOCCC;w3K[i]=K3;
    pmgC[pL3(CH_D,cs,i)]=0.0;pmgC[pL3(CH_B,cs,i)]=0.0;pmgC[pL3(CH_EPRE,cs,i)]=0.0;for(var a=0u;a<3u;a++){pmgC[pL3(CH_K+a,cs,i)]=K3[a];}
  }
  // A x at the cell (face-difference form with the seam heads): a boundary tile's subface terms (up to three faces),
  // summed over the cell's 64 tiles (pdCellSum).
  var axt=0.0;
  {
    let T=8*p+tl;let x16=pres[NB_PRES_C_X+NB_STRIDE*cs+nbLocal(8*p+4*(tl>>vec3u(2u)))];
    for(var f=0u;f<6u;f++){
      let a=f/2u;let side=f&1u;if((tl[a]&3)!=select(0,3,side==1u)){continue;}
      let e=pUnit(a);var Tn=T-e;if(side==1u){Tn=T+e;}
      if(!pTileIn(Tn)){continue;}
      let sn=qPage(p,Tn,3u);if(sn==NB_NONE){continue;}
      if(pdDeep16(sn)){axt+=x16-pdX16(sn,Tn);}
      else{let it=nbLocal(Tn);if(!nbTileH(sn,it)&&pres[NB_PRES_C_DIAG+NB_STRIDE*sn+it]>0.0){axt+=PD_SEAM*(x16-(pres[NB_PRES_C_X+NB_STRIDE*sn+it]-pdHead(Tn,a)));}}
    }
  }
  pdCellSum(i,axt);
  var r=0.0;
  if(i<8u){
    let c4=pC4(i);let Tc=8*p+4*c4;let o=NB_STRIDE*cs+nbLocal(Tc);
    let D4=pres[NB_PRES_C_DIAG+o];var K4=vec3f(0.0);let ax=wRed3[i];
    for(var a=0u;a<3u;a++){
      let Tn=Tc-pUnit(a);
      if(!pTileIn(Tn)){continue;}
      let sn=qPage(p,Tn,3u);if(sn==NB_NONE){continue;}
      if(pdDeep16(sn)){K4[a]=16.0;}
      else{var s=0.0;for(var q=0u;q<4u;q++){var c3=2*c4;c3[(a+1u)%3u]+=i32(q&1u);c3[(a+2u)%3u]+=i32(q>>1u);s+=w3K[pI1(c3)][a];}K4[a]=s/P_SOCCC;}
    }
    if(D4>0.0){r=pres[NB_PRES_C_RHS+o]-ax;atomicAdd(&wNat,1u);}
    pres[NB_PRES_C_R+o]=r;
    w4D[i]=D4;w4K[i]=K4;
    pmgC[pL4(CH_D,cs,i)]=D4;for(var a=0u;a<3u;a++){pmgC[pL4(CH_K+a,cs,i)]=K4[a];}
  }
  let rmax=pMax512(i,abs(r)/4096.0);
  if(i==0u){atomicMax(&nbSet[PH_RMAX],bitcast<u32>(rmax));atomicMax(&nbSet[PH_NSCALE],bitcast<u32>(rmax));}
  workgroupBarrier();
  if(i==0u){
    var D5=0.0;var K5=vec3f(0.0);
    for(var m=0u;m<8u;m++){let q=pC4(m);D5+=w4D[m];for(var a=0u;a<3u;a++){let w=w4K[m][a];if((q[a]&1)==1){D5-=2.0*w;}else{K5[a]+=w;}}}
    D5/=P_OC;K5/=P_OC;
    pmgC[pL5(CH_D,cs)]=D5;for(var a=0u;a<3u;a++){pmgC[pL5(CH_K+a,cs)]=K5[a];}
    pmgC[pL5(CH_KU,cs)]=f32(atomicLoad(&wNat));
  }
}
@compute @workgroup_size(512) fn pmgCoarsenC(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){${pageHead("all")}
  qStageW(cs,lid);
  if(lid==0u){atomicStore(&wNat,0u);atomicStore(&wSeamA,0u);atomicStore(&wDeepNb,0u);wDeep=select(0u,1u,pdDeep16(cs));}
  if(lid<6u){atomicStore(&wCarryC[lid],0u);}
  workgroupBarrier();
  if(workgroupUniformLoad(&wDeep)!=0u){${split ? "return;" : "pcDeepPage(p,cs,lid);return;"}}
  // A DEEP16 page below along a: this page's lower-face links to its carried 16h rows are over this aggregate's W only.
  if(lid<3u){let s=qPage(p,8*p-pUnit(lid),3u);wLow[lid]=select(0u,1u,s!=NB_NONE&&pdDeep16(s));}
  if(lid<27u&&lid!=13u){let s=qN[lid];if(s!=NB_NONE&&pdDeep16(s)){atomicOr(&wDeepNb,1u);}}
  let i=lid;let tl=nbLocalCoord(i);let T=8*p+tl;
  // The seam list: a native row's seam faces, listed in tile then face order (an exclusive scan of the counts).
  let nat=pTileIn(T)&&!nbTileH(cs,i);
  var D0=0.0;if(nat){D0=pP(NB_PRES_C_DIAG,cs,i);}
  var fsv:array<u32,6>;var cnt=0u;
  for(var f=0u;f<6u;f++){fsv[f]=NB_NONE;if(nat&&D0>0.0){fsv[f]=pSeamBrick(T,f);if(fsv[f]!=NB_NONE){cnt++;}}}
  // A page with no seam face (most pages) skips the scan: every offset 0 and the count 0, as the scan gives them.
  if(cnt>0u){atomicOr(&wSeamA,1u);}
  workgroupBarrier();
  if(lid==0u){wSeamU=atomicLoad(&wSeamA);}
  var st=0u;
  if(workgroupUniformLoad(&wSeamU)!=0u){st=pScan512(lid,cnt);}else if(lid==0u){wSN=0u;}
  var k=st;
  for(var f=0u;f<6u;f++){if(fsv[f]!=NB_NONE){pmgC[P_SEAML+3072u*cs+k]=f32((i<<3u)|f);pmgC[P_SEAMF+3072u*cs+k]=f32(fsv[f]);k++;}}
  pmgC[P_SEAMT+512u*cs+i]=f32((st<<3u)|cnt);
  let n=workgroupUniformLoad(&wSN);
  if(lid==0u){pmgC[P_SEAMN+cs]=f32(n);}
  storageBarrier();workgroupBarrier();
  let sm=pSeamX(p,cs,lid,n);
  var D=0.0;var K=vec3f(0.0);var r=0.0;
  if(nat){
    let at=NB_STRIDE*cs+i;
    D=D0;
    if(D>0.0){
      atomicAdd(&wNat,1u);
      for(var a=0u;a<3u;a++){
        let Tl=T-pUnit(a);
        if(pNativeTile(Tl)!=NB_NONE){K[a]=pCK(a,cs,i);}
        else if(pTileIn(Tl)&&pLiquidTile(p,Tl)){K[a]=pmgC[pL2(CH_KU+a,qPage(p,Tl,3u),nbLocal(Tl))];}
      }
      r=pP(NB_PRES_C_RHS,cs,i)-pApplyNX(p,cs,i,T,sm);
    }
    pres[NB_PRES_C_R+at]=r;pres[NB_PRES_C_D+at]=0.0;pres[NB_PRES_C_Q+at]=0.0;
    pmgC[pL2(CH_D,cs,i)]=D;for(var a=0u;a<3u;a++){pmgC[pL2(CH_K+a,cs,i)]=K[a];}
  }
  else if(pLiquidTile(p,T)){D=pmgC[pL2(CH_D,cs,i)];K=vec3f(pmgC[pL2(CH_K,cs,i)],pmgC[pL2(CH_K+1u,cs,i)],pmgC[pL2(CH_K+2u,cs,i)]);}
  else{pmgC[pL2(CH_D,cs,i)]=0.0;for(var a=0u;a<3u;a++){pmgC[pL2(CH_K+a,cs,i)]=0.0;}}
  // W per aggregate (pOcC), beside a DEEP16 page only: this page's rows, and the page below along a's four layers of
  // tiles next to this page.
  if(atomicLoad(&wDeepNb)!=0u){
    if(nat&&pcCarryC(p,T,cs,i)){let i3=pI1(tl>>vec3u(1u));atomicOr(&wCarryC[i3>>5u],1u<<(i3&31u));atomicOr(&wCarryC[2],1u<<pI4(tl>>vec3u(2u)));}
    for(var j=lid;j<768u;j+=512u){
      let a=j>>8u;let r=j&255u;let u=(a+1u)%3u;let v=(a+2u)%3u;
      var q=vec3i(0);q[a]=4+i32(r>>6u);q[u]=i32(r&7u);q[v]=i32((r>>3u)&7u);
      let Tn=8*(p-pUnit(a))+q;
      if(!pTileIn(Tn)){continue;}
      let sn=qPage(p,Tn,3u);
      if(sn==NB_NONE||pdDeep16(sn)){continue;}
      if(pcCarryC(p,Tn,sn,nbLocal(Tn))){
        var bits=1u<<(16u+u32(q[u]>>2u)+2u*u32(q[v]>>2u));
        if(q[a]>=6){bits|=1u<<(u32(q[u]>>1u)+4u*u32(q[v]>>1u));}
        atomicOr(&wCarryC[3u+a],bits);
      }
    }
  }
  w2D[i]=max(D,0.0);w2K[i]=K;
  let rmax=pMax512(lid,abs(r)/64.0);
  if(lid==0u){atomicMax(&nbSet[PH_RMAX],bitcast<u32>(rmax));atomicMax(&nbSet[PH_NSCALE],bitcast<u32>(rmax));}
  if(lid<64u){
    let c3=pC1(lid);var D3=0.0;var K3=vec3f(0.0);
    for(var m=0u;m<8u;m++){let q=2*c3+pC4(m);let k=nbLocal(q);D3+=w2D[k];for(var a=0u;a<3u;a++){let w=w2K[k][a];if((q[a]&1)==1){D3-=2.0*w;}else{K3[a]+=w;}}}
    let oc=pOcC(pcCarryBit(lid>>5u,lid&31u));let sw=sqrt(oc);D3/=oc;
    for(var a=0u;a<3u;a++){
      var wn=1.0;let u=(a+1u)%3u;let v=(a+2u)%3u;
      if(c3[a]>0){let n=pI1(c3-pUnit(a));wn=sqrt(pOcC(pcCarryBit(n>>5u,n&31u)));}
      else if(wLow[a]==0u){wn=sqrt(pOcC(pcCarryBit(3u+a,u32(c3[u])+4u*u32(c3[v]))));}
      K3[a]/=sw*wn;
    }
    w3D[lid]=D3;w3K[lid]=K3;
    pmgC[pL3(CH_D,cs,lid)]=D3;for(var a=0u;a<3u;a++){pmgC[pL3(CH_K+a,cs,lid)]=K3[a];}
  }
  workgroupBarrier();
  if(lid<8u){
    let c4=pC4(lid);var D4=0.0;var K4=vec3f(0.0);
    for(var m=0u;m<8u;m++){let q=2*c4+pC4(m);let i=pI1(q);D4+=w3D[i];for(var a=0u;a<3u;a++){let w=w3K[i][a];if((q[a]&1)==1){D4-=2.0*w;}else{K4[a]+=w;}}}
    let oc=pOcC(pcCarryBit(2u,lid));let sw=sqrt(oc);D4/=oc;
    for(var a=0u;a<3u;a++){
      var wn=1.0;let u=(a+1u)%3u;let v=(a+2u)%3u;
      if(c4[a]>0){wn=sqrt(pOcC(pcCarryBit(2u,pI4(c4-pUnit(a)))));}
      else if(wLow[a]==0u){wn=sqrt(pOcC(pcCarryBit(3u+a,16u+u32(c4[u])+2u*u32(c4[v]))));}
      K4[a]/=sw*wn;
    }
    w4D[lid]=D4;w4K[lid]=K4;
    pmgC[pL4(CH_D,cs,lid)]=D4;for(var a=0u;a<3u;a++){pmgC[pL4(CH_K+a,cs,lid)]=K4[a];}
  }
  workgroupBarrier();
  if(lid==0u){
    var D5=0.0;var K5=vec3f(0.0);
    for(var m=0u;m<8u;m++){let q=pC4(m);D5+=w4D[m];for(var a=0u;a<3u;a++){let w=w4K[m][a];if((q[a]&1)==1){D5-=2.0*w;}else{K5[a]+=w;}}}
    D5/=P_OC;K5/=P_OC;
    pmgC[pL5(CH_D,cs)]=D5;for(var a=0u;a<3u;a++){pmgC[pL5(CH_K+a,cs)]=K5[a];}
    pmgC[pL5(CH_KU,cs)]=f32(atomicLoad(&wNat));
  }
}`);

  // A DEEP16 page's coarsening (pcDeepPage's rows, term for term) in its own 64-lane launch over C_ALL (DEEP16_SPLIT):
  // the tiles' words a lane every 64th tile (in lane order), and a cell's 96 subface terms eight lanes' 12 (cell lid / 8)
  // summed in registers, and the native kernel's workgroup arrays (seam scan, 512-lane reductions) are not
  // this one's. A native page returns at once.
  const coarsenD = split ? kernel("pmgCoarsenD", CBP, ["pres", "cstage"], /* wgsl */`
var<workgroup> dGo:u32;var<workgroup> dN:atomic<u32>;var<workgroup> dK3:array<vec3f,64>;var<workgroup> dS:array<f32,64>;
var<workgroup> dD4:array<f32,8>;var<workgroup> dK4:array<vec3f,8>;var<workgroup> dR:array<f32,8>;
${Q_DEEP_WGSL}@compute @workgroup_size(64) fn pmgCoarsenD(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  if(lid==0u){wCount=nbListCount(NB_LIST_C_ALL);}
  let g=nbGroup(wid);if(g>=workgroupUniformLoad(&wCount)){return;}
  let cs=nbListSlot(NB_LIST_C_ALL,g);
  if(lid==0u){dGo=select(0u,1u,pdDeep16(cs));atomicStore(&dN,0u);}
  if(workgroupUniformLoad(&dGo)==0u){return;}
  qStage(cs,lid);workgroupBarrier();if(lid<27u){qD[lid]=select(0u,1u,pdDeep16(qN[lid]));}workgroupBarrier();
  let p=nbKeyCoord(nbCRec(cs,NB_REC_KEY));
  // The tiles' words, a lane every 64th tile (stores in lane order).
  for(var j=0u;j<8u;j++){
    let i=lid+64u*j;let at=NB_STRIDE*cs+i;let tl=nbLocalCoord(i);
    if(any((tl&vec3i(3))!=vec3i(0))){pres[NB_PRES_C_R+at]=0.0;}
    pres[NB_PRES_C_D+at]=0.0;pres[NB_PRES_C_Q+at]=0.0;pmgC[P_SEAMT+512u*cs+i]=0.0;
    pmgC[pL2(CH_D,cs,i)]=0.0;pmgC[pL2(CH_B,cs,i)]=0.0;pmgC[pL2(CH_EPRE,cs,i)]=0.0;pmgC[pL2(CH_N0,cs,i)]=0.0;pmgC[pL2(CH_N1,cs,i)]=0.0;pmgC[pL2(CH_R1,cs,i)]=0.0;
    for(var a=0u;a<3u;a++){pmgC[pL2(CH_K+a,cs,i)]=pCK(a,cs,i);}
  }
  // A x at the cell (face-difference form with the seam heads): lane part's 12 of cell c's 96 subface terms.
  let c=lid>>3u;let part=lid&7u;let cl=pC4(c);
  let x16=pres[NB_PRES_C_X+NB_STRIDE*cs+nbLocal(4*cl)];
  var axt=0.0;
  for(var j=0u;j<12u;j++){
    let t=12u*part+j;let f=t/16u;let a=f/2u;let side=f&1u;
    var base=8*p+4*cl;if(side==1u){base[a]+=3;}
    let T=pdSub(base,a,t%16u);let e=pUnit(a);var Tn=T-e;if(side==1u){Tn=T+e;}
    if(!pTileIn(Tn)){continue;}
    let sn=qPage(p,Tn,3u);if(sn==NB_NONE){continue;}
    if(qDeep(p,Tn)){axt+=x16-pdX16(sn,Tn);}
    else{let it=nbLocal(Tn);if(!nbTileH(sn,it)&&pres[NB_PRES_C_DIAG+NB_STRIDE*sn+it]>0.0){axt+=PD_SEAM*(x16-(pres[NB_PRES_C_X+NB_STRIDE*sn+it]-pdHead(Tn,a)));}}
  }
  if(lid==0u){pmgC[P_SEAMN+cs]=0.0;}
  {
    let c3=pC1(lid);var K3=vec3f(0.0);
    for(var m=0u;m<8u;m++){let q=2*c3+pC4(m);let k=nbLocal(q);for(var a=0u;a<3u;a++){if((q[a]&1)==0){K3[a]+=pCK(a,cs,k);}}}
    K3/=P_SOCCC;dK3[lid]=K3;
    pmgC[pL3(CH_D,cs,lid)]=0.0;pmgC[pL3(CH_B,cs,lid)]=0.0;pmgC[pL3(CH_EPRE,cs,lid)]=0.0;for(var a=0u;a<3u;a++){pmgC[pL3(CH_K+a,cs,lid)]=K3[a];}
  }
  dS[lid]=axt;
  workgroupBarrier();
  if(lid<8u){
    var ax=0.0;for(var k=0u;k<8u;k++){ax+=dS[8u*lid+k];}
    let c4=pC4(lid);let Tc=8*p+4*c4;let o=NB_STRIDE*cs+nbLocal(Tc);
    let D4=pres[NB_PRES_C_DIAG+o];var K4=vec3f(0.0);
    for(var a=0u;a<3u;a++){
      let Tn=Tc-pUnit(a);
      if(!pTileIn(Tn)){continue;}
      let sn=qPage(p,Tn,3u);if(sn==NB_NONE){continue;}
      if(qDeep(p,Tn)){K4[a]=16.0;}
      else{var s=0.0;for(var q=0u;q<4u;q++){var c3=2*c4;c3[(a+1u)%3u]+=i32(q&1u);c3[(a+2u)%3u]+=i32(q>>1u);s+=dK3[pI1(c3)][a];}K4[a]=s/P_SOCCC;}
    }
    var r=0.0;if(D4>0.0){r=pres[NB_PRES_C_RHS+o]-ax;atomicAdd(&dN,1u);}
    pres[NB_PRES_C_R+o]=r;
    dD4[lid]=D4;dK4[lid]=K4;dR[lid]=abs(r)/4096.0;
    pmgC[pL4(CH_D,cs,lid)]=D4;for(var a=0u;a<3u;a++){pmgC[pL4(CH_K+a,cs,lid)]=K4[a];}
  }
  workgroupBarrier();
  if(lid==0u){
    var rmax=0.0;var D5=0.0;var K5=vec3f(0.0);
    for(var m=0u;m<8u;m++){rmax=max(rmax,dR[m]);let q=pC4(m);D5+=dD4[m];for(var a=0u;a<3u;a++){let w=dK4[m][a];if((q[a]&1)==1){D5-=2.0*w;}else{K5[a]+=w;}}}
    atomicMax(&nbSet[PH_RMAX],bitcast<u32>(rmax));atomicMax(&nbSet[PH_NSCALE],bitcast<u32>(rmax));
    D5/=P_OC;K5/=P_OC;
    pmgC[pL5(CH_D,cs)]=D5;for(var a=0u;a<3u;a++){pmgC[pL5(CH_K+a,cs)]=K5[a];}
    pmgC[pL5(CH_KU,cs)]=f32(atomicLoad(&dN));
  }
}`) : undefined;

  const TOPCOMMON = PAGE + /* wgsl */`
fn tF(i:u32)->f32{return bitcast<f32>(pmgTop[i]);}
fn tS(i:u32,v:f32){pmgTop[i]=bitcast<u32>(v);}
fn sbwb(){storageBarrier();workgroupBarrier();}
fn tPage(cs:u32)->vec3i{return nbKeyCoord(nbCRec(cs,NB_REC_KEY));}
// The C slot across face (a, +-1) of page cs, or NONE.
fn tNbr(cs:u32,a:u32,up:bool)->u32{return pPageSlot(tPage(cs)+select(-pUnit(a),pUnit(a),up));}
`;
  const hashInsert = (name: string, keys: string, size: number) => /* wgsl */`
// Linear probing; returns the position (bit 31 set: inserted here), or NONE when full.
fn ${name}(key:u32)->u32{
  var h=(key*2654435761u)>>${32 - Math.log2(size)}u;var probes=0u;
  loop{
    if(probes>=${size}u){return NB_NONE;}
    let r=atomicCompareExchangeWeak(&${keys}[h],NB_NONE,key);
    if(r.exchanged){return h|0x80000000u;}
    if(r.old_value==key){return h;}
    if(r.old_value!=NB_NONE){h=(h+1u)&${size - 1}u;probes++;}
  }
}`;

  // One workgroup: L5 rows (one a page), L6 .. LT (mgTop: T = 7 by hashing keys, T >= 8 numbered from the direct
  // tables), their Galerkin operators, LT's inverse, and slot 0's gate (the check before the first V-cycle).
  const coarsenHead = /* wgsl */`@compute @workgroup_size(1024) fn pmgCoarsenTop(@builtin(local_invocation_index) t:u32){
  // The row bricks: F_ALL's slots with an h row (RBF, pmgSetupF's), listed for the slot's brick kernels.
  if(t==0u){atomicStore(&wRB,0u);atomicStore(&wSB,0u);}
  workgroupBarrier();
  let nF=nbListCount(NB_LIST_F_ALL);
  for(var e=t;e<nF;e+=1024u){
    let sl=nbListSlot(NB_LIST_F_ALL,e);if(pmgTop[T_RBF+sl]==0u){continue;}
    pmgTop[T_RB+atomicAdd(&wRB,1u)]=sl;
    // The shifted blocks (L0's S passes): block q, origin 8q - (4, 0, 4), holds bricks (qx-1..qx, b.y, qz-1..qz) and is
    // run by its first brick (x fastest) whose quadrant in it holds a row, listed as (slot << 2) | k for
    // q = (b.x + (k & 1), b.y, b.z + (k >> 1)); a block none of whose quadrants holds a row has nothing to smooth, and is
    // not listed (on the tiered dam at s54, 611 blocks against 1136 when every block touching a row brick ran).
    for(var k=0u;k<4u;k++){
      var own=false;
      for(var m=0u;m<4u;m++){
        let d=vec3i(i32(k&1u)-1+i32(m&1u),0,i32(k>>1u)-1+i32(m>>1u));let n=nbFRec(sl,nbNeighbourIndex(d));
        // Brick n's quadrant in block q: its upper x half when it is the block's lower x brick, and so for z.
        let qb=select(0u,1u,(m&1u)==0u)|select(0u,2u,(m>>1u)==0u);
        if(n<NB_SEAM&&((pmgTop[T_RBF+n]>>qb)&1u)!=0u){own=all(d==vec3i(0));break;}
      }
      if(own){pmgTop[T_SB+atomicAdd(&wSB,1u)]=(sl<<2u)|k;}
    }
  }
  workgroupBarrier();
  if(t==0u){pmgTop[T_RBN]=atomicLoad(&wRB);pmgTop[T_SBN]=atomicLoad(&wSB);}
`;
  // The native smoothers' lists (NLP, NLS: a page with native rows, L5 KU, by whether it holds seam faces, read as
  // pSeamN reads them), and the r.z word (R_ZC + e) of a page on neither, which pmgNativePost0 does not write: 0.
  const coarsenL5 = /* wgsl */`  if(t<4u){atomicStore(&cN[t],0u);}
  if(t<2u){atomicStore(&wNL[t],0u);}
  if(t==0u){wNC=nbListCount(NB_LIST_C_ALL);}
  let nC=workgroupUniformLoad(&wNC);
  for(var e=t;e<nC;e+=1024u){
    let cs=nbListSlot(NB_LIST_C_ALL,e);
    if(pmgC[pL5(CH_D,cs)]>0.0){let i=atomicAdd(&cN[0],1u);pmgTop[T_SLOT5+i]=cs;pmgTop[T_IDX5+cs]=i;}else{pmgTop[T_IDX5+cs]=NB_NONE;}
    ${split ? "if(!pdDeep16(cs)){" : "{"}
      if(pmgC[pL5(CH_KU,cs)]>0.0){
        let k=${nativeMerge ? "1u" : "select(0u,1u,min(u32(pmgC[P_SEAMN+cs]),3072u)>0u)"};let j=atomicAdd(&wNL[k],1u);pmgTop[select(T_NLP,T_NLS,k==1u)+j]=e;
      }else{pmgRed[R_ZC+e]=0.0;}
    }
  }
  sbwb();
  if(t==0u){wN5=atomicLoad(&cN[0]);pmgTop[T_NLN]=atomicLoad(&wNL[0]);pmgTop[T_NLN+1u]=atomicLoad(&wNL[1]);}
  let n5=workgroupUniformLoad(&wN5);
`;
  // The dense level T: its operator, row R by lane R, Gauss-Jordan, and the gate.
  const deepCounts = Array.from({ length: TL - 7 }, (_, k) => `pmgTop[T_N${8 + k}]=n${8 + k};`).join("");
  const coarsenDense = /* wgsl */`  // L${TL}: the dense operator, row R by lane R.
  if(t<n${TL}){
    var D=0.0;
    for(var k=0u;k<8u;k++){
      let r=pmgTop[T_CH${TL}+8u*t+k];if(r==NB_NONE){continue;}
      D+=tF(T_D${TL - 1}+r);
      for(var f=0u;f<6u;f++){
        let j=pmgTop[T_NBR${TL - 1}+6u*r+f];let w=tF(T_C${TL - 1}+6u*r+f);if(j==NB_NONE||w==0.0){continue;}
        let pj=pmgTop[T_PAR${TL - 1}+j];
        if(pj==t){if((f&1u)==0u){D-=2.0*w;}}else{gA[t*P_ROWS${TL}+pj]-=w/P_OC;}
      }
    }
    gA[t*P_ROWS${TL}+t]=D/P_OC;
  }
  workgroupBarrier();
  // Gauss-Jordan without pivoting (SPD), four entries a lane.
  for(var pv=0u;pv<n${TL};pv++){
    let app=gA[pv*P_ROWS${TL}+pv];
    var a:array<f32,4>;var aip:array<f32,4>;var apj:array<f32,4>;
    for(var m=0u;m<4u;m++){let e=t+1024u*m;let i=e/P_ROWS${TL};let j=e%P_ROWS${TL};a[m]=gA[e];aip[m]=gA[i*P_ROWS${TL}+pv];apj[m]=gA[pv*P_ROWS${TL}+j];}
    workgroupBarrier();
    if(t==0u&&!(app>0.0)){nbFail(NB_FAIL_PIVOT,pv);}
    let rp=1.0/app;
    for(var m=0u;m<4u;m++){
      let e=t+1024u*m;let i=e/P_ROWS${TL};let j=e%P_ROWS${TL};
      var v=a[m]-aip[m]*apj[m]*rp;
      if(i==pv&&j==pv){v=rp;}else if(i==pv){v=apj[m]*rp;}else if(j==pv){v=-aip[m]*rp;}
      gA[e]=v;
    }
    workgroupBarrier();
  }
  for(var e=t;e<${MG_ROWS7 * MG_ROWS7}u;e+=1024u){tS(T_INV+e,gA[e]);}
  if(t==0u){
    let rmax=atomicExchange(&nbSet[PH_RMAX],0u);
    atomicStore(&nbSet[PH_RMAX0],rmax);atomicStore(&nbSet[PH_RLAST],rmax);pHist(0u,rmax);
    atomicStore(&nbSet[PH_N5],n5);atomicStore(&nbSet[PH_N6],n6);atomicStore(&nbSet[PH_N7],n7);${deepCounts}
    // The native rows' bound (the old root's nBound, uniform-pressure-arena.ts): the tolerance, or a tenth of their
    // initial max|r| down to the floor nFloor (1e-4 1/s, band-equivalent), whichever is smaller. The slots count a
    // native row's residual times tol / nBound (nStopScale), so one threshold stops both; a native start above the
    // floor always runs (it is met only at a tenth of itself), so the stored pressure's imbalance cannot accumulate
    // under the tolerance at rest (the old tank's natives sit at f32 round-off).
    let tolR=pTolR();let hh=nbRingF(cfg.x,NB_RING_H);let floorR=1e-4*hh*hh;let nr=bitcast<f32>(atomicLoad(&nbSet[PH_NSCALE]));
    let nb=min(tolR,max(0.1*nr,floorR));atomicStore(&nbSet[PH_NSCALE],bitcast<u32>(select(1.0,tolR/nb,nb>0.0&&nb<tolR)));
    pGate(bitcast<f32>(rmax)>tolR||nr>floorR);
  }
}`;
  // T >= 8: level l's rows are the parents of L(l-1)'s, marked in IX_l (NONE at the head) and numbered in index order
  // (tNumber), so no level can overflow its table; a row outside its level's bound (no lattice page) latches
  // FAIL.UNSUPPORTED (l << 24 | 0xf00000).
  const childCoord = (l: number) => l === 5 ? "tPage(pmgTop[T_SLOT5+i])" : `nbKeyCoord(pmgTop[T_KEY${l}+i])`;
  const deepNumber = (l: number) => /* wgsl */`
  // L${l}'s rows.
  for(var i=t;i<n${l - 1};i+=1024u){let q=${childCoord(l - 1)}>>vec3u(1u);if(any(q>=P_IXB${l})){atomicOr(&cN[3],1u);}else{pmgTop[T_IX${l}+tIx(q,P_IXB${l})]=0u;}}
  sbwb();
  if(t==0u){wF=atomicLoad(&cN[3]);}
  if(workgroupUniformLoad(&wF)!=0u){if(t==0u){nbFail(NB_FAIL_UNSUPPORTED,${u((l << 24) | 0xf00000)});pGate(false);}return;}
  let n${l}=tNumber(T_IX${l},${u(TOP.bounds ? TOP.bounds[l - 6]!.reduce((a, b) => a * b, 1) : 0)},T_KEY${l},P_IXB${l},t);
  for(var i=t;i<n${l - 1};i+=1024u){pmgTop[T_PAR${l - 1}+i]=pmgTop[T_IX${l}+tIx(${childCoord(l - 1)}>>vec3u(1u),P_IXB${l})];}
  for(var j=t;j<8u*n${l};j+=1024u){pmgTop[T_CH${l}+j]=NB_NONE;}
  sbwb();
  for(var i=t;i<n${l - 1};i+=1024u){pmgTop[T_CH${l}+8u*pmgTop[T_PAR${l - 1}+i]+pI4(${childCoord(l - 1)})]=i;}
  sbwb();`;
  // A smoothed level's rows (l >= 6): D, and the six couplings (lower faces crossing out of the row, then upper).
  const deepOperator = (l: number) => /* wgsl */`
  // L${l} rows: D, and the six couplings (lower faces crossing out of the row, then upper).
  for(var r=t;r<n${l};r+=1024u){
    var D=0.0;var K=array<f32,6>(0.0,0.0,0.0,0.0,0.0,0.0);var nb=array<u32,6>(NB_NONE,NB_NONE,NB_NONE,NB_NONE,NB_NONE,NB_NONE);
    for(var k=0u;k<8u;k++){
      let i=pmgTop[T_CH${l}+8u*r+k];if(i==NB_NONE){continue;}
      D+=tF(T_D${l - 1}+i);
      for(var f=0u;f<6u;f++){
        let j=pmgTop[T_NBR${l - 1}+6u*i+f];let w=tF(T_C${l - 1}+6u*i+f);if(j==NB_NONE||w==0.0){continue;}
        let pj=pmgTop[T_PAR${l - 1}+j];
        if(pj==r){if((f&1u)==0u){D-=2.0*w;}}else{K[f]+=w;nb[f]=pj;}
      }
    }
    tS(T_D${l}+r,D/P_OC);
    for(var f=0u;f<6u;f++){pmgTop[T_NBR${l}+6u*r+f]=select(NB_NONE,nb[f],K[f]!=0.0);tS(T_C${l}+6u*r+f,K[f]/P_OC);}
  }
  sbwb();`;
  const deepLevels = Array.from({ length: TL - 5 }, (_, k) => 6 + k);
  const coarsenTop = kernel("pmgCoarsenTop", [CFG, setRW, dirRO, cRW, topRW, argsRW, redRW], ["red", "gate"], TOPCOMMON + (!deepTop ? /* wgsl */`
var<workgroup> hk6:array<atomic<u32>,${HS6}>;var<workgroup> hv6:array<u32,${HS6}>;
var<workgroup> hk7:array<atomic<u32>,${HS7}>;var<workgroup> hv7:array<u32,${HS7}>;
var<workgroup> cN:array<atomic<u32>,4>;
var<workgroup> gA:array<f32,${MG_ROWS7 * MG_ROWS7}>;
var<workgroup> wNC:u32;var<workgroup> wN5:u32;var<workgroup> wN6:u32;var<workgroup> wN7:u32;var<workgroup> wRB:atomic<u32>;var<workgroup> wSB:atomic<u32>;var<workgroup> wNL:array<atomic<u32>,2>;
${hashInsert("hIns6", "hk6", HS6)}
${hashInsert("hIns7", "hk7", HS7)}
` + coarsenHead + /* wgsl */`  for(var j=t;j<${HS6}u;j+=1024u){atomicStore(&hk6[j],NB_NONE);}
  if(t<${HS7}u){atomicStore(&hk7[t],NB_NONE);}
` + coarsenL5 + /* wgsl */`  for(var i=t;i<n5;i+=1024u){
    let k6=nbKey(tPage(pmgTop[T_SLOT5+i])>>vec3u(1u));let h=hIns6(k6);
    if(h==NB_NONE){atomicOr(&cN[3],1u);pmgTop[T_PAR5+i]=0u;}
    else{let hp=h&0x7fffffffu;if(h!=hp){let r=atomicAdd(&cN[1],1u);hv6[hp]=r;if(r<P_ROWS6){pmgTop[T_KEY6+r]=k6;}}pmgTop[T_PAR5+i]=hp;}
  }
  sbwb();
  if(t==0u){wN6=select(atomicLoad(&cN[1]),P_ROWS6+1u,atomicLoad(&cN[3])!=0u);}
  let n6=workgroupUniformLoad(&wN6);
  if(n6>P_ROWS6){if(t==0u){nbFail(NB_FAIL_UNSUPPORTED,0x6000000u|n6);pGate(false);}return;}
  for(var i=t;i<n5;i+=1024u){
    pmgTop[T_PAR5+i]=hv6[pmgTop[T_PAR5+i]];
    let cs=pmgTop[T_SLOT5+i];tS(T_D5+i,pmgC[pL5(CH_D,cs)]);
    for(var a=0u;a<3u;a++){
      let wl=tNbr(cs,a,false);var jl=NB_NONE;if(wl!=NB_NONE){jl=pmgTop[T_IDX5+wl];}
      pmgTop[T_NBR5+6u*i+2u*a]=jl;tS(T_C5+6u*i+2u*a,select(0.0,pmgC[pL5(CH_K+a,cs)],jl!=NB_NONE));
      let wu=tNbr(cs,a,true);var ju=NB_NONE;if(wu!=NB_NONE){ju=pmgTop[T_IDX5+wu];}
      pmgTop[T_NBR5+6u*i+2u*a+1u]=ju;var ku=0.0;if(ju!=NB_NONE){ku=pmgC[pL5(CH_K+a,wu)];}tS(T_C5+6u*i+2u*a+1u,ku);
    }
  }
  for(var j=t;j<8u*n6;j+=1024u){pmgTop[T_CH6+j]=NB_NONE;}
  sbwb();
  for(var i=t;i<n5;i+=1024u){pmgTop[T_CH6+8u*pmgTop[T_PAR5+i]+pI4(tPage(pmgTop[T_SLOT5+i]))]=i;}
  sbwb();
  // L6 rows: D, and the six couplings (lower faces crossing out of the row, then upper).
  for(var r=t;r<n6;r+=1024u){
    var D=0.0;var K=array<f32,6>(0.0,0.0,0.0,0.0,0.0,0.0);var nb=array<u32,6>(NB_NONE,NB_NONE,NB_NONE,NB_NONE,NB_NONE,NB_NONE);
    for(var k=0u;k<8u;k++){
      let i=pmgTop[T_CH6+8u*r+k];if(i==NB_NONE){continue;}
      D+=tF(T_D5+i);
      for(var f=0u;f<6u;f++){
        let j=pmgTop[T_NBR5+6u*i+f];let w=tF(T_C5+6u*i+f);if(j==NB_NONE||w==0.0){continue;}
        let pj=pmgTop[T_PAR5+j];
        if(pj==r){if((f&1u)==0u){D-=2.0*w;}}else{K[f]+=w;nb[f]=pj;}
      }
    }
    tS(T_D6+r,D/P_OC);
    for(var f=0u;f<6u;f++){pmgTop[T_NBR6+6u*r+f]=select(NB_NONE,nb[f],K[f]!=0.0);tS(T_C6+6u*r+f,K[f]/P_OC);}
    let k7=nbKey(nbKeyCoord(pmgTop[T_KEY6+r])>>vec3u(1u));let h=hIns7(k7);
    if(h==NB_NONE){atomicOr(&cN[3],2u);pmgTop[T_PAR6+r]=0u;}
    else{let hp=h&0x7fffffffu;if(h!=hp){let q=atomicAdd(&cN[2],1u);hv7[hp]=q;if(q<P_ROWS7){pmgTop[T_KEY7+q]=k7;}}pmgTop[T_PAR6+r]=hp;}
  }
  sbwb();
  if(t==0u){wN7=select(atomicLoad(&cN[2]),P_ROWS7+1u,atomicLoad(&cN[3])!=0u);}
  let n7=workgroupUniformLoad(&wN7);
  if(n7>P_ROWS7){if(t==0u){nbFail(NB_FAIL_UNSUPPORTED,0x7000000u|n7);pGate(false);}return;}
  for(var r=t;r<n6;r+=1024u){pmgTop[T_PAR6+r]=hv7[pmgTop[T_PAR6+r]];}
  for(var j=t;j<8u*n7;j+=1024u){pmgTop[T_CH7+j]=NB_NONE;}
  for(var e=t;e<${MG_ROWS7 * MG_ROWS7}u;e+=1024u){let i=e/P_ROWS7;let j=e%P_ROWS7;gA[e]=select(0.0,1.0,i==j&&i>=n7);}
  sbwb();
  for(var r=t;r<n6;r+=1024u){pmgTop[T_CH7+8u*pmgTop[T_PAR6+r]+pI4(nbKeyCoord(pmgTop[T_KEY6+r]))]=r;}
  sbwb();
` : /* wgsl */`
var<workgroup> cN:array<atomic<u32>,4>;
var<workgroup> gA:array<f32,${MG_ROWS7 * MG_ROWS7}>;
var<workgroup> wNC:u32;var<workgroup> wN5:u32;var<workgroup> wF:u32;var<workgroup> wT:u32;var<workgroup> wRB:atomic<u32>;var<workgroup> wSB:atomic<u32>;var<workgroup> wNL:array<atomic<u32>,2>;
var<workgroup> wScan:array<u32,1024>;
${deepLevels.map(l => `const P_IXB${l}:vec3i=vec3i(${TOP.bounds![l - 6]!.join(",")});`).join("")}
fn tIx(q:vec3i,b:vec3i)->u32{return u32(q.x+b.x*(q.y+b.y*q.z));}
// The marked words (0, not NONE) of direct table ix (n words, bound b) numbered in index order: word j becomes its row
// and KEY[row] its key (nbKey of j's coordinates). Returns the count. One workgroup, uniform.
fn tNumber(ix:u32,n:u32,key:u32,b:vec3i,t:u32)->u32{
  let per=(n+1023u)/1024u;let a=min(t*per,n);let e=min(a+per,n);
  var c=0u;for(var j=a;j<e;j++){if(pmgTop[ix+j]!=NB_NONE){c++;}}
  wScan[t]=c;workgroupBarrier();
  for(var o=1u;o<1024u;o<<=1u){var v=0u;if(t>=o){v=wScan[t-o];}workgroupBarrier();wScan[t]+=v;workgroupBarrier();}
  var r=wScan[t]-c;let bx=u32(b.x);let by=u32(b.y);
  for(var j=a;j<e;j++){if(pmgTop[ix+j]!=NB_NONE){pmgTop[ix+j]=r;pmgTop[key+r]=nbKey(vec3i(i32(j%bx),i32((j/bx)%by),i32(j/(bx*by))));r++;}}
  if(t==1023u){wT=wScan[1023];}
  storageBarrier();
  return workgroupUniformLoad(&wT);
}
` + coarsenHead + /* wgsl */`${deepLevels.map(l => `  for(var j=t;j<${u(TOP.bounds![l - 6]!.reduce((a, b) => a * b, 1))};j+=1024u){pmgTop[T_IX${l}+j]=NB_NONE;}`).join("\n")}
` + coarsenL5 + deepNumber(6) + /* wgsl */`
  for(var i=t;i<n5;i+=1024u){
    let cs=pmgTop[T_SLOT5+i];tS(T_D5+i,pmgC[pL5(CH_D,cs)]);
    for(var a=0u;a<3u;a++){
      let wl=tNbr(cs,a,false);var jl=NB_NONE;if(wl!=NB_NONE){jl=pmgTop[T_IDX5+wl];}
      pmgTop[T_NBR5+6u*i+2u*a]=jl;tS(T_C5+6u*i+2u*a,select(0.0,pmgC[pL5(CH_K+a,cs)],jl!=NB_NONE));
      let wu=tNbr(cs,a,true);var ju=NB_NONE;if(wu!=NB_NONE){ju=pmgTop[T_IDX5+wu];}
      pmgTop[T_NBR5+6u*i+2u*a+1u]=ju;var ku=0.0;if(ju!=NB_NONE){ku=pmgC[pL5(CH_K+a,wu)];}tS(T_C5+6u*i+2u*a+1u,ku);
    }
  }
  sbwb();
` + deepLevels.slice(0, -1).map(l => (l > 6 ? deepNumber(l) : "") + deepOperator(l)).join("") + deepNumber(TL) + /* wgsl */`
  for(var e=t;e<${MG_ROWS7 * MG_ROWS7}u;e+=1024u){let i=e/P_ROWS${TL};let j=e%P_ROWS${TL};gA[e]=select(0.0,1.0,i==j&&i>=n${TL});}
  workgroupBarrier();
`) + coarsenDense);

  // ---- the slot ------------------------------------------------------------
  // Level 0 passes: the bricks (U) or the shifted blocks (S), from plane src to dst.
  const fineKernel = (label: string, o: { shift: boolean; src: "W0" | "W1"; prolong?: boolean; dst: "W0" | "W1" | "Z"; post: boolean; dot?: boolean }) => {
    const plane = (p: "W0" | "W1") => p === "W0" ? "P_W0" : "P_W1";
    const read = `pmgF[${plane(o.src)}+NB_STRIDE*s+l]` + (o.prolong ? `+pmgF[pL1(CH_EPOST,s,pI1(q>>vec3u(1u)))]` : "");
    const write = o.dst === "Z" ? `pres[NB_PRES_F_Z+NB_STRIDE*s+nbLocal(c)]` : `pmgF[${plane(o.dst)}+NB_STRIDE*s+nbLocal(c)]`;
    return kernel(label, o.dot ? [...FBT, redRW] : FBT, ["pres", "stage", "tile", ...(o.dot ? ["reduce" as const, "red" as const] : [])], /* wgsl */`
@compute @workgroup_size(512) fn ${label}(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){${o.shift ? shiftHead : rowHead}
  let lc=nbLocalCoord(lid);let ti=pTi(lc);var dotv=0.0;
  {
    ${o.shift ? /* wgsl */`
    // Block q (origin 8q - (4,0,4)) holds bricks (qx-1..qx, b.y, qz-1..qz); its first row brick runs it (pmgTop SB).
    let ob=8*vec3i(b.x+i32(k&1u),b.y,b.z+i32(k>>1u))-vec3i(4,0,4);` : "let ob=o;"}
    // A native cell holds its row's carried value: 0 before its own pass (pmgNativePre0), N0P after (pmgNativePost0).
    for(var t=lid;t<1000u;t+=512u){
      let q=pTileQ(ob,t);var v=0.0;let nq=pNatAt(b,q);
      if(nq!=NB_NONE){${o.post ? "v=pmgC[pL2(CH_N0P,nq,nbLocal(q>>vec3u(2u)))];" : ""}}
      else{let s=pSlotAt(b,q);if(s!=NB_NONE){let l=nbLocal(q);v=${read};}}
      tp[t]=v;
    }
    workgroupBarrier();
    let c=ob+lc;let row=pRow(b,c);let s=pSlotAt(b,c);
    var rhs=0.0;if(row.d>0.0){rhs=pP(NB_PRES_F_R,s,nbLocal(c));}
    pSmooth(row,c,ti,rhs,${o.post});
    if(row.d>0.0){${write}=tp[ti];${o.dot ? "dotv+=rhs*tp[ti];" : ""}}
    ${o.dst === "Z" ? `else if(s!=NB_NONE){${write}=0.0;}` : ""}
  }
  ${o.dot ? "let sum=pSum512(lid,dotv);if(lid==0u){pmgRed[R_ZF+g]=sum;}" : ""}
}`);
  };
  const preS = fineKernel("pmgPreS", { shift: true, src: "W0", dst: "W1", post: false });
  const preU = fineKernel("pmgPreU", { shift: false, src: "W1", dst: "W0", post: false });
  const postU = fineKernel("pmgPostU", { shift: false, src: "W0", prolong: true, dst: "W1", post: true });
  // BS: post-smoothing opens with the shifted pass, from the pre-smoothed W1 plus the prolonged L1 correction.
  const postS = fineKernel("pmgPostS", { shift: true, src: "W1", prolong: !bsb, dst: "W0", post: true });
  const postZ = fineKernel("pmgPostZ", { shift: false, src: "W0", dst: "Z", post: true, dot: true });

  // Red-black passes inside a coarse block. Caller loops; `cur` is the workgroup vector.
  const coarsePasses = (rev: boolean, cond: string, update: string) => /* wgsl */`
  for(var ps=0u;ps<P_CS2;ps++){
    let colour=${rev ? "1u-(ps&1u)" : "ps&1u"};
    if(${cond}&&par==colour){${update}}
    workgroupBarrier();
  }`;

  // D0: the level 0 residual restricted to L1 (the native rows at their pass's N0), and L1's pre-smoothing (the
  // brick, zero halo; the native rows carried at 0).
  const down0 = kernel("pmgDown0", FBT, ["pres", "stage"], fineApply("pApplyW0", (s, l) => `pmgF[${PRE}+NB_STRIDE*${s}+${l}]`, (cs, i) => `pmgC[pL2(CH_N0,${cs},${i})]`) + /* wgsl */`
var<workgroup> wD:array<f32,512>;var<workgroup> wE:array<f32,64>;
@compute @workgroup_size(512) fn pmgDown0(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){${rowHead}
  let l=lid;let c=o+nbLocalCoord(l);
  var res=0.0;if(pDiag(slot,l)>0.0){res=pP(NB_PRES_F_R,slot,l)-pApplyW0(b,c,slot,l);}
  wD[l]=res;
  if(lid<64u){wE[lid]=0.0;}
  workgroupBarrier();
  let c1=pC1(lid&63u);let par=pPar((o>>vec3u(1u))+c1);
  var b1=0.0;var D=0.0;var K=vec3f(0.0);var KU=vec3f(0.0);
  if(lid<64u){
    for(var m=0u;m<8u;m++){b1+=wD[nbLocal(2*c1+pC4(m))];}
    D=pmgF[pL1(CH_D,slot,lid)];
    for(var a=0u;a<3u;a++){
      if(c1[a]>0){K[a]=pmgF[pL1(CH_K+a,slot,lid)];}
      if(c1[a]<3){KU[a]=pmgF[pL1(CH_K+a,slot,pI1(c1+pUnit(a)))];}
    }
  }
  ${coarsePasses(false, "lid<64u&&D>0.0", `var s=b1;for(var a=0u;a<3u;a++){let e=pUnit(a);if(K[a]!=0.0){s+=K[a]*wE[pI1(c1-e)];}if(KU[a]!=0.0){s+=KU[a]*wE[pI1(c1+e)];}}wE[lid]=s/D;`)}
  if(lid<64u){pmgF[pL1(CH_B,slot,lid)]=b1;pmgF[pL1(CH_EPRE,slot,lid)]=wE[lid];}
}`);

  // D1: the L1 residual restricted to the brick's 8 tiles' L2 B (a native row's is pmgDown1C's); a native
  // neighbour at its L1 pass's N1, across the aggregate's K (below) or KU (above).
  const down1 = kernel("pmgDown1", FBT, ["stage"], /* wgsl */`
var<workgroup> wR:array<f32,64>;
// The L1 row c (global 2h) lives in the brick holding fine cell 2c.
fn pV1(b:vec3i,c:vec3i,ch:u32)->f32{let s=pSlotAt(b,2*c);if(s==NB_NONE){return 0.0;}return pmgF[pL1(ch,s,pI1(c))];}
@compute @workgroup_size(64) fn pmgDown1(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){${rowHead}
  let c1=(o>>vec3u(1u))+pC1(lid);let D1=pmgF[pL1(CH_D,slot,lid)];
  var r=0.0;
  if(D1>0.0){
    r=pmgF[pL1(CH_B,slot,lid)]-D1*pmgF[pL1(CH_EPRE,slot,lid)];
    for(var a=0u;a<3u;a++){
      let e=pUnit(a);let kl=pmgF[pL1(CH_K+a,slot,lid)];
      if(kl!=0.0){let cn=2*(c1-e);let nn=pNatAt(b,cn);if(nn!=NB_NONE){r+=kl*pmgC[pL2(CH_N1,nn,nbLocal(cn>>vec3u(2u)))];}else{r+=kl*pV1(b,c1-e,CH_EPRE);}}
      let cu=2*(c1+e);let nu=pNatAt(b,cu);
      if(nu!=NB_NONE){let ku=pmgF[pL1(CH_KU+a,slot,lid)];if(ku!=0.0){r+=ku*pmgC[pL2(CH_N1,nu,nbLocal(cu>>vec3u(2u)))];}}
      else{let ku=pV1(b,c1+e,CH_K+a);if(ku!=0.0){r+=ku*pV1(b,c1+e,CH_EPRE);}}
    }
  }
  wR[lid]=r;
  workgroupBarrier();
  if(lid<8u){
    let c2l=pC4(lid);var b2=0.0;
    for(var m=0u;m<8u;m++){b2+=wR[pI1(2*c2l+pC4(m))];}
    pmgC[pL2(CH_B,nbFRec(slot,NB_REC_PARENT),nbLocal((o>>vec3u(2u))+c2l))]=b2;
  }
}`);

  // D1C (a page): a native row's L2 B, its L1 residual R1 - A1 e1 (e1 its N1 and the h aggregates' EPRE; the L1
  // seam link is the h rows' seams over P_SOCCH), then L2's pre-smoothing over every tile, 2^3 tile blocks (the
  // bricks), zero halo.
  const down1C = kernel("pmgDown1C", FB, ["pres", "cstage", "seam"],
    nativeApply("pApplyN1", "pSeamE1", (cs, i) => `pmgC[pL2(CH_N1,${cs},${i})]`, (s, l, m) => `pmgF[pL1(CH_EPRE,${s},pI1(${m}>>vec3u(1u)))]/P_SOCCH`) + /* wgsl */`
var<workgroup> wE:array<f32,512>;
@compute @workgroup_size(512) fn pmgDown1C(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){${pageHead("rows", "", false, true)}
  let c2l=nbLocalCoord(lid);let T=8*p+c2l;let par=pPar(T);
  let sm=pSeamE1(p,cs,lid,pSeamN(cs,lid));
  let D=pmgC[pL2(CH_D,cs,lid)];var b2=0.0;
  if(D>0.0){
    if(pTileIn(T)&&!nbTileH(cs,lid)){b2=pmgC[pL2(CH_R1,cs,lid)]-pApplyN1(p,cs,lid,T,sm);pmgC[pL2(CH_B,cs,lid)]=b2;}
    else{b2=pmgC[pL2(CH_B,cs,lid)];}
  }
  var K=vec3f(0.0);var KU=vec3f(0.0);
  for(var a=0u;a<3u;a++){
    if((c2l[a]&1)==1){K[a]=pmgC[pL2(CH_K+a,cs,lid)];}
    else{KU[a]=pmgC[pL2(CH_K+a,cs,nbLocal(c2l+pUnit(a)))];}
  }
  wE[lid]=0.0;
  workgroupBarrier();
  ${coarsePasses(false, "D>0.0", `var s=b2;for(var a=0u;a<3u;a++){let e=pUnit(a);if(K[a]!=0.0){s+=K[a]*wE[nbLocal(c2l-e)];}if(KU[a]!=0.0){s+=KU[a]*wE[nbLocal(c2l+e)];}}wE[lid]=s/D;`)}
  pmgC[pL2(CH_EPRE,cs,lid)]=wE[lid];
}`);

  // Values of a page level by global level coordinate (cells a page side 1 << sh).
  const pageValue = (fn: string, at: string, sh: number, local: string) => /* wgsl */`
fn ${fn}(p:vec3i,c:vec3i,ch:u32)->f32{let s=qPage(p,c,${sh}u);if(s==NB_NONE){return 0.0;}return pmgC[${at}(ch,s,${local})];}`;
  const V2 = pageValue("pV2", "pL2", 3, "nbLocal(c)"), V3 = pageValue("pV3", "pL3", 2, "pI1(c)"), V4 = pageValue("pV4", "pL4", 1, "pI4(c)");

  // D2 (a page): the L2 residual restricted to L3, and L3's pre-smoothing (16h blocks, zero halo).
  const down2 = kernel("pmgDown2", CB, ["cstage"], V2 + /* wgsl */`
var<workgroup> wR:array<f32,512>;var<workgroup> wE:array<f32,64>;
@compute @workgroup_size(512) fn pmgDown2(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){${pageHead("rows", "", false, true)}
  let c2=8*p+nbLocalCoord(lid);let D2=pmgC[pL2(CH_D,cs,lid)];
  var r=0.0;
  if(D2>0.0){
    r=pmgC[pL2(CH_B,cs,lid)]-D2*pmgC[pL2(CH_EPRE,cs,lid)];
    for(var a=0u;a<3u;a++){
      let e=pUnit(a);let kl=pmgC[pL2(CH_K+a,cs,lid)];
      if(kl!=0.0){r+=kl*pV2(p,c2-e,CH_EPRE);}
      let ku=pV2(p,c2+e,CH_K+a);if(ku!=0.0){r+=ku*pV2(p,c2+e,CH_EPRE);}
    }
  }
  wR[lid]=r;if(lid<64u){wE[lid]=0.0;}
  workgroupBarrier();
  let c3l=pC1(lid&63u);let par=pPar(4*p+c3l);
  var b3=0.0;var D=0.0;var K=vec3f(0.0);var KU=vec3f(0.0);
  if(lid<64u){
    for(var m=0u;m<8u;m++){b3+=wR[nbLocal(2*c3l+pC4(m))];}
    D=pmgC[pL3(CH_D,cs,lid)];
    for(var a=0u;a<3u;a++){
      if((c3l[a]&1)==1){K[a]=pmgC[pL3(CH_K+a,cs,lid)];}
      else{KU[a]=pmgC[pL3(CH_K+a,cs,pI1(c3l+pUnit(a)))];}
    }
  }
  ${coarsePasses(false, "lid<64u&&D>0.0", `var s=b3;for(var a=0u;a<3u;a++){let e=pUnit(a);if(K[a]!=0.0){s+=K[a]*wE[pI1(c3l-e)];}if(KU[a]!=0.0){s+=KU[a]*wE[pI1(c3l+e)];}}wE[lid]=s/D;`)}
  if(lid<64u){pmgC[pL3(CH_B,cs,lid)]=b3;pmgC[pL3(CH_EPRE,cs,lid)]=wE[lid];}
}`);

  // D3 (a page): the L3 residual restricted to L4, L4's pre-smoothing (the page, zero halo), and the parts of the L4
  // residual (CH4R) that the top sums into the page's L5 row: at 0 the page's own part (its rows' residuals with the
  // couplings inside the page, in cell order), and at 1 + 2a + s (s 1 the upper side) the couplings across its face
  // (a, s) times its E there, which the page across adds. The single-workgroup top then reads 13 words a page, not
  // the 8 cells' 170-odd scattered loads (fill-the-GPU: the gather moves onto the pages' workgroups).
  // A DEEP16 page's L4 rows (pressure-deep16.wgsl.ts) take their carried residual: the row's r plus each seam
  // subface's 1.6 times its native tile's corrections so far (N0 + N1 + L2 EPRE, and its L3 aggregate's EPRE across the
  // carried link 1.6 / P_SOCCC); a lane a cell's 12 subfaces.
  const down3 = kernel("pmgDown3", CBP, ["pres", "cstage"], V3 + V4 + /* wgsl */`
var<workgroup> wR:array<f32,64>;var<workgroup> wE:array<f32,8>;var<workgroup> wDp:u32;var<workgroup> wCarry:array<f32,64>;
fn pdCarry(p:vec3i,cs:u32,lid:u32)->f32{
  let k=lid>>3u;let j=lid&7u;let Tc=8*p+4*pC4(k);var s=0.0;
  if(j==0u){s=pres[NB_PRES_C_R+NB_STRIDE*cs+nbLocal(Tc)];}
  for(var t=12u*j;t<12u*j+12u;t++){
    let f=t/16u;let a=f/2u;let e=pUnit(a);
    var Tn=Tc-e;if((f&1u)==1u){Tn=Tc+4*e;}
    if(!pTileIn(Tn)){continue;}
    let sn=qPage(p,Tn,3u);if(sn==NB_NONE||pdDeep16(sn)){continue;}
    let Tt=pdSub(Tn,a,t%16u);let it=nbLocal(Tt);
    if(nbTileH(sn,it)||!(pres[NB_PRES_C_DIAG+NB_STRIDE*sn+it]>0.0)){continue;}
    s+=PD_SEAM*(pmgC[pL2(CH_N0,sn,it)]+pmgC[pL2(CH_N1,sn,it)]+pmgC[pL2(CH_EPRE,sn,it)])+PD_SEAM/P_SOCCC*pmgC[pL3(CH_EPRE,sn,pI1(nbLocalCoord(it)>>vec3u(1u)))];
  }
  return s;
}
@compute @workgroup_size(64) fn pmgDown3(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){${pageHead("rows", "", capDirect)}
  if(lid==0u){wDp=select(0u,1u,pdDeep16(cs));}
  var cy=0.0;if(workgroupUniformLoad(&wDp)!=0u){cy=pdCarry(p,cs,lid);}
  wCarry[lid]=cy;
  let c3=4*p+pC1(lid);let D3=pmgC[pL3(CH_D,cs,lid)];
  var r=0.0;
  if(D3>0.0){
    r=pmgC[pL3(CH_B,cs,lid)]-D3*pmgC[pL3(CH_EPRE,cs,lid)];
    for(var a=0u;a<3u;a++){
      let e=pUnit(a);let kl=pmgC[pL3(CH_K+a,cs,lid)];
      if(kl!=0.0){r+=kl*pV3(p,c3-e,CH_EPRE);}
      let ku=pV3(p,c3+e,CH_K+a);if(ku!=0.0){r+=ku*pV3(p,c3+e,CH_EPRE);}
    }
  }
  wR[lid]=r;if(lid<8u){wE[lid]=0.0;}
  workgroupBarrier();
  let c4l=pC4(lid&7u);let par=pPar(2*p+c4l);
  var b4=0.0;var D=0.0;var K=vec3f(0.0);var KU=vec3f(0.0);
  if(lid<8u){
    for(var m=0u;m<8u;m++){b4+=wR[pI1(2*c4l+pC4(m))]+wCarry[8u*lid+m];}
    D=pmgC[pL4(CH_D,cs,lid)];
    for(var a=0u;a<3u;a++){
      if(c4l[a]==1){K[a]=pmgC[pL4(CH_K+a,cs,lid)];}
      else{KU[a]=pmgC[pL4(CH_K+a,cs,pI4(c4l+pUnit(a)))];}
    }
  }
  ${coarsePasses(false, "lid<8u&&D>0.0", `var s=b4;for(var a=0u;a<3u;a++){let e=pUnit(a);if(K[a]!=0.0){s+=K[a]*wE[pI4(c4l-e)];}if(KU[a]!=0.0){s+=KU[a]*wE[pI4(c4l+e)];}}wE[lid]=s/D;`)}
  if(lid<8u){pmgC[pL4(CH_B,cs,lid)]=b4;pmgC[pL4(CH_EPRE,cs,lid)]=wE[lid];}
  if(lid<8u){
    var r=0.0;
    if(D>0.0){r=b4-D*wE[lid];for(var a=0u;a<3u;a++){let e=pUnit(a);if(K[a]!=0.0){r+=K[a]*wE[pI4(c4l-e)];}if(KU[a]!=0.0){r+=KU[a]*wE[pI4(c4l+e)];}}}
    wR[lid]=r;
    for(var a=0u;a<3u;a++){
      let e=pUnit(a);var w=0.0;
      if(c4l[a]==0){w=pmgC[pL4(CH_K+a,cs,lid)];}else{w=pV4(p,2*p+c4l+e,CH_K+a);}
      wR[8u+3u*lid+a]=w*wE[lid];
    }
  }
  workgroupBarrier();
  if(lid<7u){
    var s=0.0;
    if(lid==0u){for(var k=0u;k<8u;k++){s+=wR[k];}}
    else{let a=(lid-1u)>>1u;let side=i32((lid-1u)&1u);for(var k=0u;k<8u;k++){if(pC4(k)[a]==side){s+=wR[8u+3u*k+a];}}}
    pmgC[pL4(CH4R,cs,lid)]=s;
  }
}`);

  // The compact levels' red-black passes (one workgroup; frozen halo = F array, or 0 when pre). When every row of
  // L5 and L6 has its own lane (C and MG_ROWS6 <= 1024), the lane holds its row's links (D, colour, the six
  // neighbours, couplings and same-parent bits; topLinks) in registers for the whole cycle, so a pass reads only the
  // vectors; the sums are the uncached loop's, term for term.
  const sparseCaps = TOP.caps.slice(0, -1), sparseLevels = sparseCaps.map((_, k) => 6 + k), denseCap = TOP.caps.at(-1)!;
  const topCached = L.cap.c <= 1024 && sparseCaps.every(r => r <= 1024);
  const topLinks = (lv: number, n: string, parOf: string) => !topCached ? "" : /* wgsl */`
  var l${lv}D=0.0;var l${lv}c=2u;var l${lv}j=array<u32,6>(NB_NONE,NB_NONE,NB_NONE,NB_NONE,NB_NONE,NB_NONE);var l${lv}w=array<f32,6>();var l${lv}m=0u;
  if(t<${n}){
    let i=t;l${lv}D=tF(T_D${lv}+i);l${lv}c=${parOf};let pi=pmgTop[T_PAR${lv}+i];
    for(var f=0u;f<6u;f++){
      let j=pmgTop[T_NBR${lv}+6u*i+f];l${lv}j[f]=j;
      if(j!=NB_NONE){l${lv}w[f]=tF(T_C${lv}+6u*i+f);if(pmgTop[T_PAR${lv}+j]==pi){l${lv}m|=1u<<f;}}
    }
  }`;
  const topPasses = (lv: number, rev: boolean, n: string, parOf: string) => topCached ? /* wgsl */`
  for(var ps=0u;ps<P_CS2;ps++){
    let colour=${rev ? "1u-(ps&1u)" : "ps&1u"};
    if(l${lv}D>0.0&&l${lv}c==colour){
      var s=tF(T_B${lv}+t);
      for(var f=0u;f<6u;f++){
        let j=l${lv}j[f];if(j==NB_NONE){continue;}
        if((l${lv}m&(1u<<f))!=0u){s+=l${lv}w[f]*tF(T_E${lv}+j);}${rev ? `else{s+=l${lv}w[f]*tF(T_F${lv}+j);}` : ""}
      }
      tS(T_E${lv}+t,s/l${lv}D);
    }
    tbar();
  }` : /* wgsl */`
  for(var ps=0u;ps<P_CS2;ps++){
    let colour=${rev ? "1u-(ps&1u)" : "ps&1u"};
    for(var i=t;i<${n};i+=1024u){
      let D=tF(T_D${lv}+i);
      if(D>0.0&&${parOf}==colour){
        var s=tF(T_B${lv}+i);let pi=pmgTop[T_PAR${lv}+i];
        for(var f=0u;f<6u;f++){
          let j=pmgTop[T_NBR${lv}+6u*i+f];if(j==NB_NONE){continue;}
          let w=tF(T_C${lv}+6u*i+f);
          if(pmgTop[T_PAR${lv}+j]==pi){s+=w*tF(T_E${lv}+j);}${rev ? `else{s+=w*tF(T_F${lv}+j);}` : ""}
        }
        tS(T_E${lv}+i,s/D);
      }
    }
    tbar();
  }`;
  const topResidual = (lv: number, n: string) => topCached ? /* wgsl */`
  if(t<${n}){
    let e=tF(T_E${lv}+t);tS(T_P${lv}+t,e);
    var r=tF(T_B${lv}+t)-l${lv}D*e;
    for(var f=0u;f<6u;f++){let j=l${lv}j[f];if(j!=NB_NONE){r+=l${lv}w[f]*tF(T_E${lv}+j);}}
    tS(T_R${lv}+t,r);
  }
  tbar();` : /* wgsl */`
  for(var i=t;i<${n};i+=1024u){
    let e=tF(T_E${lv}+i);tS(T_P${lv}+i,e);
    var r=tF(T_B${lv}+i)-tF(T_D${lv}+i)*e;
    for(var f=0u;f<6u;f++){let j=pmgTop[T_NBR${lv}+6u*i+f];if(j!=NB_NONE){r+=tF(T_C${lv}+6u*i+f)*tF(T_E${lv}+j);}}
    tS(T_R${lv}+i,r);
  }
  tbar();`;

  // Top (one workgroup): L4's residual into L5, L5..L7 (exact), and L4's post-smoothing. The compact levels' vectors
  // (B, E, F, P, R of L5 and L6; B, E of L7) live only inside this kernel, so they are held in workgroup memory
  // (wv; 4 (5 C + 5 ROWS6 + 2 ROWS7) bytes, 14.6 KB at C 192) instead of pmgTop when they fit: every pass of the one
  // workgroup then reads them at threadgroup latency, not device memory's. pmgTop keeps their words (the larger pools').
  const C = L.cap.c, sparseWords = 5 * sparseCaps.reduce((a, b) => a + b, 0), wvWords = 5 * C + sparseWords + 2 * denseCap, wvFits = 4 * wvWords <= MG_TOP_WG_BYTES;
  const wvAt: Record<string, number> = {};
  // Each vector's level 5 then its smoothed levels' words (the declarations' order).
  const sparseAt = sparseCaps.map((_, j) => 5 * C + 5 * sparseCaps.slice(0, j).reduce((a, r) => a + r, 0));
  ["B", "E", "F", "P", "R"].forEach((x, k) => { wvAt[`${x}5`] = k * C; sparseCaps.forEach((r, j) => { wvAt[`${x}${6 + j}`] = sparseAt[j]! + k * r; }); });
  wvAt[`B${TL}`] = 5 * C + sparseWords; wvAt[`E${TL}`] = wvAt[`B${TL}`]! + denseCap;
  const topVectors = (code: string) => !wvFits ? "fn tbar(){storageBarrier();workgroupBarrier();}" + code : /* wgsl */`
var<workgroup> wv:array<f32,${wvWords}>;
fn tbar(){workgroupBarrier();}
fn vF(i:u32)->f32{return wv[i];}
fn vS(i:u32,v:f32){wv[i]=v;}
${Object.entries(wvAt).map(([n, v]) => `const V_${n}:u32=${u(v)};`).join("")}
` + code.replace(/t([FS])\(T_([BEFPR]\d+)\+/g, (_m, fs: string, n: string) => {
    if (wvAt[n] === undefined) throw new Error(`pmgTopCycle: no workgroup vector ${n}`);
    return `v${fs}(V_${n}+`;
  });
  // The L4 post-smoothing's cells a lane each, their E in wv's L6 words, when they fit (8 C lanes and words).
  const l4Cached = wvFits && 8 * C <= 1024 && 8 * C <= 5 * sparseCaps[0]!;
  // Level l's right side from its children's residuals (l - 1); the dense level's rows are q, a smoothed level's r.
  const restrictTo = (l: number) => {
    const [o, c] = l === TL ? ["q", "r"] : ["r", "i"];
    return `for(var ${o}=t;${o}<n${l};${o}+=1024u){var s=0.0;for(var k=0u;k<8u;k++){let ${c}=pmgTop[T_CH${l}+8u*${o}+k];if(${c}!=NB_NONE){s+=tF(T_R${l - 1}+${c});}}tS(T_B${l}+${o},s);}`;
  };
  const top = kernel("pmgTopCycle", [CFG, setRW, dirRO, cRW, topRW], [], TOPCOMMON + topVectors(/* wgsl */`
${[5, ...sparseLevels, TL].map(l => `var<workgroup> wN${l}:u32;`).join("")}
fn par5(i:u32)->u32{return pPar(tPage(pmgTop[T_SLOT5+i]));}
${sparseLevels.map(l => `fn par${l}(r:u32)->u32{return pPar(nbKeyCoord(pmgTop[T_KEY${l}+r]));}`).join("\n")}
// L4 cell k of page cs: the page holding the neighbour across (a, up) (from the page's stage cache, QSTG, whose
// index steps 1, 3, 9 along x, y, z are nbNeighbourOffset's), and its local index.
fn l4Nbr(cs:u32,k:u32,a:u32,up:bool)->vec2u{
  let c=pC4(k);var d=c;if(up){d[a]+=1;}else{d[a]-=1;}
  if(d[a]>=0&&d[a]<=1){return vec2u(cs,pI4(d));}
  let st=select(select(9u,3u,a==1u),1u,a==0u);let v=pmgC[P_QSTG+27u*cs+select(13u-st,13u+st,up)];
  return vec2u(select(u32(v),NB_NONE,v<0.0),pI4(d));
}
@compute @workgroup_size(1024) fn pmgTopCycle(@builtin(local_invocation_index) t:u32){
  // A direct dispatch (one workgroup, no indirect validation): a closed slot (PH_OPEN 0) returns, wN5 NB_NONE.
  if(t==0u){wN5=select(NB_NONE,min(atomicLoad(&nbSet[PH_N5]),NB_CCAP),atomicLoad(&nbSet[PH_OPEN])!=0u);${[...sparseLevels, TL].map(l => `wN${l}=min(${l <= 7 ? `atomicLoad(&nbSet[PH_N${l}])` : `pmgTop[T_N${l}]`},P_ROWS${l});`).join("")}}
  let n5=workgroupUniformLoad(&wN5);if(n5==NB_NONE){return;}${[...sparseLevels, TL].map(l => `let n${l}=workgroupUniformLoad(&wN${l});`).join("")}
${[5, ...sparseLevels].map(l => topLinks(l, `n${l}`, `par${l}(i)`)).join("\n")}
  // L4's residual into each L5 row: the page's own part and its face neighbours' (pmgDown3's CH4R; a page across
  // with no rows, IDX5 NONE, has no part this step).
  for(var i=t;i<n5;i+=1024u){
    let cs=pmgTop[T_SLOT5+i];var sum=pmgC[pL4(CH4R,cs,0u)];
    for(var a=0u;a<3u;a++){
      let st=select(select(9u,3u,a==1u),1u,a==0u);
      for(var s=0u;s<2u;s++){
        let v=pmgC[P_QSTG+27u*cs+select(13u-st,13u+st,s==1u)];
        if(v>=0.0){let q=u32(v);if(pmgTop[T_IDX5+q]!=NB_NONE){sum+=pmgC[pL4(CH4R,q,2u+2u*a-s)];}}
      }
    }
    tS(T_B5+i,sum);tS(T_E5+i,0.0);
  }
${sparseLevels.map(l => `  for(var r=t;r<n${l};r+=1024u){tS(T_E${l}+r,0.0);}`).join("\n")}
  sbwb();
${[5, ...sparseLevels].map(l => /* wgsl */`  ${topPasses(l, false, `n${l}`, `par${l}(i)`)}
  ${topResidual(l, `n${l}`)}
  ${restrictTo(l + 1)}
  sbwb();`).join("\n")}
  // L${TL}: one product with the inverse.
  for(var q=t;q<n${TL};q+=1024u){var s=0.0;for(var j=0u;j<n${TL};j++){s+=tF(T_INV+q*P_ROWS${TL}+j)*tF(T_B${TL}+j);}tS(T_E${TL}+q,s);}
  sbwb();
${[...sparseLevels].reverse().map(l => /* wgsl */`  for(var r=t;r<n${l};r+=1024u){let e=tF(T_P${l}+r)+tF(T_E${l + 1}+pmgTop[T_PAR${l}+r]);tS(T_E${l}+r,e);tS(T_F${l}+r,e);}
  sbwb();
  ${topPasses(l, true, `n${l}`, `par${l}(i)`)}`).join("\n")}
  for(var i=t;i<n5;i+=1024u){let e=tF(T_P5+i)+tF(T_E6+pmgTop[T_PAR5+i]);tS(T_E5+i,e);tS(T_F5+i,e);}
  sbwb();
  ${topPasses(5, true, "n5", "par5(i)")}
${l4Cached ? /* wgsl */`
  // L4 post-smoothing, a page a block, a lane a cell: the lane keeps its row's couplings and frozen halo (EPRE + the
  // page across's L5 value) in registers and the page's E in workgroup memory (wv's L6 words, dead by now), so the
  // passes read no device memory; the sums are the device loop's, term for term.
  var cD=0.0;var cB=0.0;var cw=array<f32,6>();var cv=array<f32,6>();var cj=array<u32,6>(NB_NONE,NB_NONE,NB_NONE,NB_NONE,NB_NONE,NB_NONE);
  var cs=0u;var k=0u;
  if(t<8u*n5){
    let i=t/8u;k=t%8u;cs=pmgTop[T_SLOT5+i];let e5=tF(T_E5+i);
    if(k==0u){pmgC[pL5(CH_EPOST,cs)]=e5;}
    wv[V_B6+t]=pmgC[pL4(CH_EPRE,cs,k)]+e5;
    cD=pmgC[pL4(CH_D,cs,k)];cB=pmgC[pL4(CH_B,cs,k)];
    for(var a=0u;a<3u;a++){
      for(var up=0u;up<2u;up++){
        let f=2u*a+up;let n=l4Nbr(cs,k,a,up==1u);if(n.x==NB_NONE){continue;}
        var w4=0.0;if(up==1u){w4=pmgC[pL4(CH_K+a,n.x,n.y)];}else{w4=pmgC[pL4(CH_K+a,cs,k)];}
        if(w4==0.0){continue;}
        cw[f]=w4;
        if(n.x==cs){cj[f]=8u*i+n.y;}else{let jn=pmgTop[T_IDX5+n.x];if(jn!=NB_NONE){cv[f]=pmgC[pL4(CH_EPRE,n.x,n.y)]+tF(T_E5+jn);}}
      }
    }
  }
  workgroupBarrier();
  for(var ps=0u;ps<P_CS2;ps++){
    let colour=1u-(ps&1u);
    if(cD>0.0&&pPar(pC4(k))==colour){
      var s=cB;
      for(var f=0u;f<6u;f++){if(cw[f]==0.0){continue;}var v=cv[f];if(cj[f]!=NB_NONE){v=wv[V_B6+cj[f]];}s+=cw[f]*v;}
      wv[V_B6+t]=s/cD;
    }
    workgroupBarrier();
  }
  if(t<8u*n5){pmgC[pL4(CH_EPOST,cs,k)]=wv[V_B6+t];}
` : `
  // L4 post-smoothing, a page a block: the entry is EPRE + the page's L5 value.
  for(var w=t;w<8u*n5;w+=1024u){let i=w/8u;let k=w%8u;let cs=pmgTop[T_SLOT5+i];pmgC[pL5(CH_EPOST,cs)]=tF(T_E5+i);pmgC[pL4(CH_EPOST,cs,k)]=pmgC[pL4(CH_EPRE,cs,k)]+tF(T_E5+i);}
  sbwb();
  for(var ps=0u;ps<P_CS2;ps++){
    let colour=1u-(ps&1u);
    for(var w=t;w<8u*n5;w+=1024u){
      let i=w/8u;let k=w%8u;let cs=pmgTop[T_SLOT5+i];
      let D4=pmgC[pL4(CH_D,cs,k)];
      if(D4>0.0&&pPar(pC4(k))==colour){
        var s=pmgC[pL4(CH_B,cs,k)];
        for(var a=0u;a<3u;a++){
          for(var up=0u;up<2u;up++){
            let n=l4Nbr(cs,k,a,up==1u);if(n.x==NB_NONE){continue;}
            var w4=0.0;if(up==1u){w4=pmgC[pL4(CH_K+a,n.x,n.y)];}else{w4=pmgC[pL4(CH_K+a,cs,k)];}
            if(w4==0.0){continue;}
            var v=0.0;
            if(n.x==cs){v=pmgC[pL4(CH_EPOST,cs,n.y)];}
            else{let jn=pmgTop[T_IDX5+n.x];if(jn!=NB_NONE){v=pmgC[pL4(CH_EPRE,n.x,n.y)]+tF(T_E5+jn);}}
            s+=w4*v;
          }
        }
        pmgC[pL4(CH_EPOST,cs,k)]=s/D4;
      }
    }
    sbwb();
  }
`}
}`));

  // The wide top (MGPCGOptions.topWide): pmgTopCycle's V-cycle a level a launch. A workgroup of 64 lanes is eight
  // L(l + 1) rows' blocks, a lane each child (its CH word k): level l's pre-smoothing reads only same-parent neighbours
  // and its post-smoothing a frozen halo (P + the parent level's E across), so each block's passes run in workgroup
  // memory with no other block's. Down l: the right side (L5: L4's residual parts, CH4R; above: the children's
  // residuals, read from their final E), the pre-passes, E = P. Dense: the children's residuals and the product with
  // the inverse. Up l: E = P + the parent's E, the post-passes. L4: the post-smoothing, eight pages a workgroup.
  const topWideKernels = (() => {
    if (!wide) return undefined;
    if (TOP.caps.at(-1) !== 64) throw new Error(`pmgTop wide: the dense level's ${TOP.caps.at(-1)} rows are not a 64-lane workgroup`);
    const smoothed = [5, ...sparseLevels];
    const head = TOPCOMMON + /* wgsl */`
var<workgroup> wI:array<u32,64>;var<workgroup> wE:array<f32,64>;
fn par5(i:u32)->u32{return pPar(tPage(pmgTop[T_SLOT5+i]));}
${sparseLevels.map(l => `fn par${l}(r:u32)->u32{return pPar(nbKeyCoord(pmgTop[T_KEY${l}+r]));}`).join("\n")}
${smoothed.map(l => `// L${l} row c's residual from its final E (pmgTopCycle's topResidual, term for term).
fn tR${l}(c:u32)->f32{let e=tF(T_E${l}+c);var r=tF(T_B${l}+c)-tF(T_D${l}+c)*e;for(var f=0u;f<6u;f++){let j=pmgTop[T_NBR${l}+6u*c+f];if(j!=NB_NONE){r+=tF(T_C${l}+6u*c+f)*tF(T_E${l}+j);}}return r;}`).join("\n")}
`;
    const block = (l: number) => /* wgsl */`
  let g=8u*wid.x+(t>>3u);let base=t&~7u;var i=NB_NONE;
  if(g<${topCount(l + 1)}){i=pmgTop[T_CH${l + 1}+8u*g+(t&7u)];}
  wI[t]=i;`;
    // The row's links: same-parent neighbours by lane (sm), the others (hm) with their halo value hv when post.
    const links = (l: number, post: boolean) => /* wgsl */`
  var D=0.0;var col=2u;var jj=array<u32,6>(NB_NONE,NB_NONE,NB_NONE,NB_NONE,NB_NONE,NB_NONE);var w=array<f32,6>();${post ? "var hv=array<f32,6>();var hm=0u;" : ""}
  if(i!=NB_NONE){
    D=tF(T_D${l}+i);col=par${l}(i);let pi=pmgTop[T_PAR${l}+i];
    for(var f=0u;f<6u;f++){
      let j=pmgTop[T_NBR${l}+6u*i+f];if(j==NB_NONE){continue;}
      let pj=pmgTop[T_PAR${l}+j];
      if(pj==pi){w[f]=tF(T_C${l}+6u*i+f);for(var m=0u;m<8u;m++){if(wI[base+m]==j){jj[f]=base+m;}}}${post ? `
      else{w[f]=tF(T_C${l}+6u*i+f);hv[f]=tF(T_P${l}+j)+tF(T_E${l + 1}+pj);hm|=1u<<f;}` : ""}
    }
  }`;
    const passes = (post: boolean) => /* wgsl */`
  for(var ps=0u;ps<P_CS2;ps++){
    let colour=${post ? "1u-(ps&1u)" : "ps&1u"};
    if(D>0.0&&col==colour){
      var s=b;
      for(var f=0u;f<6u;f++){let m=jj[f];if(m!=NB_NONE){s+=w[f]*wE[m];}${post ? "else if((hm&(1u<<f))!=0u){s+=w[f]*hv[f];}" : ""}}
      wE[t]=s/D;
    }
    workgroupBarrier();
  }`;
    const rhs = (l: number) => l === 5 ? /* wgsl */`
    // L4's residual into the L5 row: the page's own part and its face neighbours' (pmgDown3's CH4R).
    let cs=pmgTop[T_SLOT5+i];b=pmgC[pL4(CH4R,cs,0u)];
    for(var a=0u;a<3u;a++){
      let st=select(select(9u,3u,a==1u),1u,a==0u);
      for(var sd=0u;sd<2u;sd++){
        let v=pmgC[P_QSTG+27u*cs+select(13u-st,13u+st,sd==1u)];
        if(v>=0.0){let q=u32(v);if(pmgTop[T_IDX5+q]!=NB_NONE){b+=pmgC[pL4(CH4R,q,2u+2u*a-sd)];}}
      }
    }` : `
    for(var k=0u;k<8u;k++){let c=pmgTop[T_CH${l}+8u*i+k];if(c!=NB_NONE){b+=tR${l - 1}(c);}}`;
    const B = [CFG, setRW, dirRO, cRW, topRW];
    const down = smoothed.map(l => kernel(`pmgTopDown${l}`, B, [], head + /* wgsl */`
@compute @workgroup_size(64) fn pmgTopDown${l}(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) t:u32){${block(l)}
  var b=0.0;
  if(i!=NB_NONE){${rhs(l)}
    tS(T_B${l}+i,b);
  }
  wE[t]=0.0;
  workgroupBarrier();${links(l, false)}${passes(false)}
  if(i!=NB_NONE){let e=wE[t];tS(T_E${l}+i,e);tS(T_P${l}+i,e);}
}`));
    const dense = kernel("pmgTopDense", B, [], head + /* wgsl */`
var<workgroup> wB:array<f32,64>;
@compute @workgroup_size(64) fn pmgTopDense(@builtin(local_invocation_index) t:u32){
  let n=${topCount(TL)};var b=0.0;
  if(t<n){for(var k=0u;k<8u;k++){let c=pmgTop[T_CH${TL}+8u*t+k];if(c!=NB_NONE){b+=tR${TL - 1}(c);}}tS(T_B${TL}+t,b);}
  wB[t]=b;
  workgroupBarrier();
  if(t<n){var s=0.0;for(var j=0u;j<n;j++){s+=tF(T_INV+t*P_ROWS${TL}+j)*wB[j];}tS(T_E${TL}+t,s);}
}`);
    const up = smoothed.map(l => kernel(`pmgTopUp${l}`, B, [], head + /* wgsl */`
@compute @workgroup_size(64) fn pmgTopUp${l}(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) t:u32){${block(l)}
  workgroupBarrier();${links(l, true)}
  var b=0.0;var e=0.0;
  if(i!=NB_NONE){b=tF(T_B${l}+i);e=tF(T_P${l}+i)+tF(T_E${l + 1}+pmgTop[T_PAR${l}+i]);}
  wE[t]=e;
  workgroupBarrier();${passes(true)}
  if(i!=NB_NONE){tS(T_E${l}+i,wE[t]);}
}`));
    const l4 = kernel("pmgTopL4", B, [], head + /* wgsl */`
fn l4Nbr(cs:u32,k:u32,a:u32,up:bool)->vec2u{
  let c=pC4(k);var d=c;if(up){d[a]+=1;}else{d[a]-=1;}
  if(d[a]>=0&&d[a]<=1){return vec2u(cs,pI4(d));}
  let st=select(select(9u,3u,a==1u),1u,a==0u);let v=pmgC[P_QSTG+27u*cs+select(13u-st,13u+st,up)];
  return vec2u(select(u32(v),NB_NONE,v<0.0),pI4(d));
}
@compute @workgroup_size(64) fn pmgTopL4(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) t:u32){
  // L4 post-smoothing, a page eight lanes (pmgTopCycle's, term for term): the entry is EPRE + the page's L5 value, the
  // frozen halo EPRE + the page across's.
  let i=8u*wid.x+(t>>3u);let k=t&7u;
  var cD=0.0;var cB=0.0;var cw=array<f32,6>();var cv=array<f32,6>();var cj=array<u32,6>(NB_NONE,NB_NONE,NB_NONE,NB_NONE,NB_NONE,NB_NONE);
  var cs=0u;var e=0.0;let live=i<${topCount(5)};
  if(live){
    cs=pmgTop[T_SLOT5+i];let e5=tF(T_E5+i);
    if(k==0u){pmgC[pL5(CH_EPOST,cs)]=e5;}
    e=pmgC[pL4(CH_EPRE,cs,k)]+e5;cD=pmgC[pL4(CH_D,cs,k)];cB=pmgC[pL4(CH_B,cs,k)];
    for(var a=0u;a<3u;a++){
      for(var up=0u;up<2u;up++){
        let f=2u*a+up;let n=l4Nbr(cs,k,a,up==1u);if(n.x==NB_NONE){continue;}
        var w4=0.0;if(up==1u){w4=pmgC[pL4(CH_K+a,n.x,n.y)];}else{w4=pmgC[pL4(CH_K+a,cs,k)];}
        if(w4==0.0){continue;}
        cw[f]=w4;
        if(n.x==cs){cj[f]=(t&~7u)+n.y;}else{let jn=pmgTop[T_IDX5+n.x];if(jn!=NB_NONE){cv[f]=pmgC[pL4(CH_EPRE,n.x,n.y)]+tF(T_E5+jn);}}
      }
    }
  }
  wE[t]=e;
  workgroupBarrier();
  for(var ps=0u;ps<P_CS2;ps++){
    let colour=1u-(ps&1u);
    if(cD>0.0&&pPar(pC4(k))==colour){
      var s=cB;
      for(var f=0u;f<6u;f++){if(cw[f]==0.0){continue;}var v=cv[f];if(cj[f]!=NB_NONE){v=wE[cj[f]];}s+=cw[f]*v;}
      wE[t]=s/cD;
    }
    workgroupBarrier();
  }
  if(live){pmgC[pL4(CH_EPOST,cs,k)]=wE[t];}
}`);
    return { down, dense, up, l4, levels: smoothed };
  })();

  // U3 (a page): L3 post-smoothing, 16h blocks; the frozen halo is EPRE + the parent's L4 EPOST.
  const up3 = kernel("pmgUp3", CB, ["cstage"], V3 + V4 + /* wgsl */`
var<workgroup> wE:array<f32,64>;
fn pEntry3(p:vec3i,c:vec3i)->f32{return pV3(p,c,CH_EPRE)+pV4(p,c>>vec3u(1u),CH_EPOST);}
@compute @workgroup_size(64) fn pmgUp3(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){${pageHead("rows", "", capDirect)}
  let c3l=pC1(lid);let c3=4*p+c3l;let par=pPar(c3);
  let D=pmgC[pL3(CH_D,cs,lid)];let b3=pmgC[pL3(CH_B,cs,lid)];
  wE[lid]=pmgC[pL3(CH_EPRE,cs,lid)]+pmgC[pL4(CH_EPOST,cs,pI4(c3l>>vec3u(1u)))];
  var K=vec3f(0.0);var KU=vec3f(0.0);var H=vec3f(0.0);var HU=vec3f(0.0);
  for(var a=0u;a<3u;a++){
    let e=pUnit(a);K[a]=pmgC[pL3(CH_K+a,cs,lid)];KU[a]=pV3(p,c3+e,CH_K+a);
    if((c3l[a]&1)==0&&K[a]!=0.0){H[a]=pEntry3(p,c3-e);}
    if((c3l[a]&1)==1&&KU[a]!=0.0){HU[a]=pEntry3(p,c3+e);}
  }
  workgroupBarrier();
  ${coarsePasses(true, "D>0.0", `var s=b3;for(var a=0u;a<3u;a++){let e=pUnit(a);if((c3l[a]&1)==1){s+=K[a]*wE[pI1(c3l-e)];}else{s+=K[a]*H[a];}if((c3l[a]&1)==0){s+=KU[a]*wE[pI1(c3l+e)];}else{s+=KU[a]*HU[a];}}wE[lid]=s/D;`)}
  pmgC[pL3(CH_EPOST,cs,lid)]=wE[lid];
}`);

  // U2 (a page): L2 post-smoothing, brick blocks (2^3); the frozen halo is EPRE + the parent's L3 EPOST.
  const up2 = kernel("pmgUp2", CB, ["cstage"], V2 + V3 + /* wgsl */`
var<workgroup> wE:array<f32,512>;
fn pEntry2(p:vec3i,c:vec3i)->f32{return pV2(p,c,CH_EPRE)+pV3(p,c>>vec3u(1u),CH_EPOST);}
@compute @workgroup_size(512) fn pmgUp2(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){${pageHead("rows", "", false, true)}
  let c2l=nbLocalCoord(lid);let c2=8*p+c2l;let par=pPar(c2);
  let D=pmgC[pL2(CH_D,cs,lid)];let b2=pmgC[pL2(CH_B,cs,lid)];
  wE[lid]=pmgC[pL2(CH_EPRE,cs,lid)]+pmgC[pL3(CH_EPOST,cs,pI1(c2l>>vec3u(1u)))];
  var K=vec3f(0.0);var KU=vec3f(0.0);var H=vec3f(0.0);var HU=vec3f(0.0);
  for(var a=0u;a<3u;a++){
    let e=pUnit(a);K[a]=pmgC[pL2(CH_K+a,cs,lid)];KU[a]=pV2(p,c2+e,CH_K+a);
    if((c2l[a]&1)==0&&K[a]!=0.0){H[a]=pEntry2(p,c2-e);}
    if((c2l[a]&1)==1&&KU[a]!=0.0){HU[a]=pEntry2(p,c2+e);}
  }
  workgroupBarrier();
  ${coarsePasses(true, "D>0.0", `var s=b2;for(var a=0u;a<3u;a++){let e=pUnit(a);if((c2l[a]&1)==1){s+=K[a]*wE[nbLocal(c2l-e)];}else{s+=K[a]*H[a];}if((c2l[a]&1)==0){s+=KU[a]*wE[nbLocal(c2l+e)];}else{s+=KU[a]*HU[a];}}wE[lid]=s/D;`)}
  pmgC[pL2(CH_EPOST,cs,lid)]=wE[lid];
}`);

  // U1 (a brick): L1 post-smoothing, the brick a block; the frozen halo is EPRE + the parent's L2 EPOST.
  const up1 = kernel("pmgUp1", FBT, ["stage"], /* wgsl */`
var<workgroup> wE:array<f32,64>;
fn pV1(b:vec3i,c:vec3i,ch:u32)->f32{let s=pSlotAt(b,2*c);if(s==NB_NONE){return 0.0;}return pmgF[pL1(ch,s,pI1(c))];}
// An L1 row's entry value: EPRE + the parent's L2 EPOST; a native row's carried value, its L1 post pass's N1P.
fn pEntry1(b:vec3i,c:vec3i)->f32{
  let n=pNatAt(b,2*c);if(n!=NB_NONE){return pmgC[pL2(CH_N1P,n,nbLocal(c>>vec3u(1u)))];}
  let s=pSlotAt(b,2*c);if(s==NB_NONE){return 0.0;}return pmgF[pL1(CH_EPRE,s,pI1(c))]+pmgC[pL2(CH_EPOST,nbFRec(s,NB_REC_PARENT),nbLocal(c>>vec3u(1u)))];
}
@compute @workgroup_size(64) fn pmgUp1(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){${rowHead}
  let c1l=pC1(lid);let c1=(o>>vec3u(1u))+c1l;let par=pPar(c1);
  let D=pmgF[pL1(CH_D,slot,lid)];let b1=pmgF[pL1(CH_B,slot,lid)];
  wE[lid]=pEntry1(b,c1);
  var K=vec3f(0.0);var KU=vec3f(0.0);var H=vec3f(0.0);var HU=vec3f(0.0);
  for(var a=0u;a<3u;a++){
    let e=pUnit(a);K[a]=pmgF[pL1(CH_K+a,slot,lid)];
    if(pNatAt(b,2*(c1+e))!=NB_NONE){KU[a]=pmgF[pL1(CH_KU+a,slot,lid)];}else{KU[a]=pV1(b,c1+e,CH_K+a);}
    if(c1l[a]==0&&K[a]!=0.0){H[a]=pEntry1(b,c1-e);}
    if(c1l[a]==3&&KU[a]!=0.0){HU[a]=pEntry1(b,c1+e);}
  }
  workgroupBarrier();
  ${coarsePasses(true, "D>0.0", `var s=b1;for(var a=0u;a<3u;a++){let e=pUnit(a);if(c1l[a]>0){s+=K[a]*wE[pI1(c1l-e)];}else{s+=K[a]*H[a];}if(c1l[a]<3){s+=KU[a]*wE[pI1(c1l+e)];}else{s+=KU[a]*HU[a];}}wE[lid]=s/D;`)}
  pmgF[pL1(CH_EPOST,slot,lid)]=wE[lid];
}`);

  // The native rows' own passes at L0 and L1 (pressure-composite-model.ts nativeGS: FAC's composite-grid smoother,
  // McCormick & Thomas 1986). The h passes carry the native rows; each pass then relaxes them on their own level:
  // block red-black GS in 2^3-tile blocks (a page a workgroup, a lane a tile), the h rows and the other blocks'
  // native rows frozen at the pass's entry (frozen, by C slot and tile). rhs is the row's RHS plus its frozen
  // seam sum; colours reversed after the coarse correction (the adjoint, so the V-cycle stays SPD).
  const NATIVE = /* wgsl */`
var<workgroup> wN:array<f32,512>;
// The C slot of tile T when native, seen from page p (as pNativeTile, by the staged pages), or NONE.
fn pNatQ(p:vec3i,T:vec3i)->u32{if(!pTileIn(T)){return NB_NONE;}let s=qPage(p,T,3u);if(s==NB_NONE){return NB_NONE;}return select(s,NB_NONE,nbTileH(s,nbLocal(T)));}`;
  const nativePass = (rev: boolean, entry: string, frozen: (cs: string, i: string) => string) => /* wgsl */`
  var s0=rhs;var K=vec3f(0.0);
  if(row){
    for(var a=0u;a<3u;a++){
      let e=pUnit(a);let lowIn=(c2l[a]&1)==1;
      let Tl=T-e;let nl=pNatQ(p,Tl);
      if(nl!=NB_NONE){let kl=pCK(a,cs,lid);if(kl!=0.0){if(lowIn){K[a]=kl;}else{s0+=kl*(${frozen("nl", "nbLocal(Tl)")});}}}
      let Tu=T+e;let nu=pNatQ(p,Tu);
      if(nu!=NB_NONE){let iu=nbLocal(Tu);let ku=pCK(a,nu,iu);if(ku!=0.0){if(!lowIn){K[a]=ku;}else{s0+=ku*(${frozen("nu", "iu")});}}}
    }
  }
  wN[lid]=${entry};
  workgroupBarrier();
  for(var ps=0u;ps<P_NS2;ps++){
    let colour=${rev ? "1u-(ps&1u)" : "ps&1u"};
    if(row&&par==colour){var s=s0;for(var a=0u;a<3u;a++){if(K[a]!=0.0){let e=pUnit(a);s+=K[a]*wN[nbLocal(select(c2l+e,c2l-e,(c2l[a]&1)==1))];}}wN[lid]=s/D;}
    workgroupBarrier();
  }
  let v=select(0.0,wN[lid],row||deep);`;
  // A page of the native lists (pmgCoarsenTop: NLS when seam, else NLP; MG_GATE.NS / NP), g its C_ALL index. A plain
  // page's kernels are built without the seam sums (P_SEAMN 0: each sum is 0) and their workgroup arrays and barriers,
  // which cost 0.09 ms a kernel on the 16x lake by their presence alone; the lists also skip C_ALL's pages without
  // native rows (6586 empty 512-lane workgroups a launch there). Lane A4, 2026-12-02.
  const nativeHead = (seam: boolean) => /* wgsl */`
  if(lid==0u){wCount=pmgTop[T_NLN+${seam ? "1u" : "0u"}];}
  let gl=nbGroup(wid);if(gl>=workgroupUniformLoad(&wCount)){return;}
  let g=pmgTop[${seam ? "T_NLS" : "T_NLP"}+gl];let cs=nbListSlot(NB_LIST_C_ALL,g);
  qStageK(cs,lid);workgroupBarrier();
  let p=nbKeyCoord(nbCRec(cs,NB_REC_KEY));
  let c2l=nbLocalCoord(lid);let T=8*p+c2l;let par=pPar(T);
  // A DEEP16 page's tiles are no native rows: they carry their entry (the 16h row's broadcast correction).
  let deep=pdDeep16(cs);let D=pP(NB_PRES_C_DIAG,cs,lid);let row=pTileIn(T)&&!nbTileH(cs,lid)&&D>0.0&&!deep;let ns=${seam ? "pSeamN(cs,lid)" : "0u"};`;
  const cN = (ch: string) => (cs: string, i: string) => `pmgC[pL2(${ch},${cs},${i})]`;
  const w0 = (s: string, l: string) => `pmgF[${PRE}+NB_STRIDE*${s}+${l}]`;
  const e1 = (ch: string, s: string, m: string) => `pmgF[pL1(${ch},${s},pI1(${m}>>vec3u(1u)))]`;
  const nativeKernels = (seam: boolean) => {
    const sx = seam ? "Seam" : "";
    const parts = (more: Part[] = []): Part[] => ["pres", "cstage", ...more, ...(seam ? ["seam" as const] : [])];
    const sum: typeof seamSum = (name, v, v2) => seam ? seamSum(name, v, v2) : /* wgsl */`
fn ${name}(p:vec3i,cs:u32,lid:u32,n:u32)->${v2 ? "vec2f" : "f32"}{return ${v2 ? "vec2f" : "f32"}(0.0);}`;
    const NB = [...FB, topRW];
    // L0 pre (after the h rows' last pre pass): from 0, the h rows at their pre-smoothed plane (PRE). Writes N0.
    const pre0 = kernel(`pmgNativePre0${sx}`, NB, parts(), NATIVE + sum("pSeamW0", (s, l) => w0(s, l)) + /* wgsl */`
@compute @workgroup_size(512) fn pmgNativePre0${sx}(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){${nativeHead(seam)}
  let sm=pSeamW0(p,cs,lid,ns);
  var rhs=0.0;if(row){rhs=pP(NB_PRES_C_R,cs,lid)+sm;}
  ${nativePass(false, "0.0", () => "0.0")}
  pmgC[pL2(CH_N0,cs,lid)]=v;
}`);
    // L1 pre (after pmgDown0): the row's L1 RHS R1 = r - A0 e0 (e0 its N0 and the h rows' W0), then its pass from 0, the
    // h aggregates at their L1 EPRE (the seams over P_SOCCH). Writes R1 and N1.
    const pre1 = kernel(`pmgNativePre1${sx}`, NB, parts(), NATIVE +
      nativeApplyFn("pApplyN0", cN("CH_N0")) + sum("pSeamPre1", (s, l) => w0(s, l), (s, l, m) => `${e1("CH_EPRE", s, m)}/P_SOCCH`) + /* wgsl */`
@compute @workgroup_size(512) fn pmgNativePre1${sx}(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){${nativeHead(seam)}
  let sm=pSeamPre1(p,cs,lid,ns);
  var r1=0.0;var rhs=0.0;if(row){r1=pP(NB_PRES_C_R,cs,lid)-pApplyN0(p,cs,lid,T,sm.x);rhs=r1+sm.y;}
  ${nativePass(false, "0.0", () => "0.0")}
  pmgC[pL2(CH_R1,cs,lid)]=r1;pmgC[pL2(CH_N1,cs,lid)]=v;
}`);
    // L1 post (after pmgUp2): entry N1 + the row's L2 EPOST, the h aggregates at EPRE + their parent's L2 EPOST. Writes N1P.
    const post1 = kernel(`pmgNativePost1${sx}`, NB, parts(), NATIVE +
      sum("pSeamP1", (s, l, m) => `(${e1("CH_EPRE", s, m)}+pmgC[pL2(CH_EPOST,nbFRec(${s},NB_REC_PARENT),nbLocal(${m}>>vec3u(2u)))])/P_SOCCH`) + /* wgsl */`
@compute @workgroup_size(512) fn pmgNativePost1${sx}(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){${nativeHead(seam)}
  let sm=pSeamP1(p,cs,lid,ns);
  var rhs=0.0;if(row){rhs=pmgC[pL2(CH_R1,cs,lid)]+sm;}
  ${nativePass(true, "pmgC[pL2(CH_N1,cs,lid)]+pmgC[pL2(CH_EPOST,cs,lid)]", (c, i) => `pmgC[pL2(CH_N1,${c},${i})]+pmgC[pL2(CH_EPOST,${c},${i})]`)}
  pmgC[pL2(CH_N1P,cs,lid)]=v;
}`);
    // L0 post (after pmgUp1): entry N0 + N1P, the h rows at PRE + their L1 EPOST. Writes N0P, the row's z, and r.z into
    // the dot's slots (R_ZC + g; pmgCoarsenTop zeroes the words of the pages on neither list).
    const post0 = kernel(`pmgNativePost0${sx}`, [...NB, redRW], parts(["reduce", "red"]), NATIVE +
      sum("pSeamP0", (s, l, m) => `${w0(s, l)}+${e1("CH_EPOST", s, m)}`) + /* wgsl */`
@compute @workgroup_size(512) fn pmgNativePost0${sx}(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){${nativeHead(seam)}
  let sm=pSeamP0(p,cs,lid,ns);
  var rhs=0.0;if(row){rhs=pP(NB_PRES_C_R,cs,lid)+sm;}
  ${nativePass(true, "pmgC[pL2(CH_N0,cs,lid)]+pmgC[pL2(CH_N1P,cs,lid)]", (c, i) => `pmgC[pL2(CH_N0,${c},${i})]+pmgC[pL2(CH_N1P,${c},${i})]`)}
  pmgC[pL2(CH_N0P,cs,lid)]=v;
  var dotv=0.0;
  if(pTileIn(T)&&!nbTileH(cs,lid)){pres[NB_PRES_C_Z+NB_STRIDE*cs+lid]=v;if(row||(deep&&D>0.0)){dotv=pP(NB_PRES_C_R,cs,lid)*v;}}
  let sum=pSum512(lid,dotv);if(lid==0u){pmgRed[R_ZC+g]=sum;}
}`);
    return { pre0, pre1, post1, post0 };
  };
  const natPlain = nativeKernels(false), natSeam = nativeKernels(true);

  // DEEP16_SPLIT: a DEEP16 page's V-cycle way up (after pmgUp3, before pmgUp2), a page a 64-lane workgroup over C_ALL
  // (MG_GATE.C). Its tiles carry their 16h cell's correction, no row smoothing them: pmgUp2's EPOST is EPRE (0) + the
  // L3 EPOST, pmgNativePost1's N1P N1 (0) + EPOST, pmgNativePost0's N0P N0 (0) + N1P and z that value at every tile,
  // the same words in the same sums; r.z over the 8 origin rows into R_ZC + g (pmgNativePost0's word for the page).
  const deepPost = split ? kernel("pmgDeepPost", [...CBP, redRW], ["pres", "cstage", "red"], /* wgsl */`
var<workgroup> dGo:u32;var<workgroup> dR:array<f32,8>;
@compute @workgroup_size(64) fn pmgDeepPost(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  let g=nbGroup(wid);
  // dGo: 1 a DEEP16 page with rows, 2 one without (its r.z word 0, as pmgNativePost0's skip).
  if(lid==0u){dGo=0u;if(g<nbListCount(NB_LIST_C_ALL)){let s=nbListSlot(NB_LIST_C_ALL,g);if(pdDeep16(s)){dGo=select(2u,1u,pmgC[pL5(CH_KU,s)]>0.0);if(dGo==2u){pmgRed[R_ZC+g]=0.0;}}}}
  if(workgroupUniformLoad(&dGo)!=1u){return;}
  let cs=nbListSlot(NB_LIST_C_ALL,g);
  for(var j=0u;j<8u;j++){
    let i=lid+64u*j;let c2l=nbLocalCoord(i);
    let ep=pmgC[pL2(CH_EPRE,cs,i)]+pmgC[pL3(CH_EPOST,cs,pI1(c2l>>vec3u(1u)))];
    let n1p=pmgC[pL2(CH_N1,cs,i)]+ep;let v=pmgC[pL2(CH_N0,cs,i)]+n1p;
    pmgC[pL2(CH_EPOST,cs,i)]=ep;pmgC[pL2(CH_N1P,cs,i)]=n1p;pmgC[pL2(CH_N0P,cs,i)]=v;
    pres[NB_PRES_C_Z+NB_STRIDE*cs+i]=v;
  }
  if(lid<8u){
    let i=nbLocal(4*pC4(lid));var d=0.0;
    if(pP(NB_PRES_C_DIAG,cs,i)>0.0){
      // The origin's z (its own lane's store above is another lane's): the same sums.
      let ep=pmgC[pL2(CH_EPRE,cs,i)]+pmgC[pL3(CH_EPOST,cs,pI1(nbLocalCoord(i)>>vec3u(1u)))];
      d=pP(NB_PRES_C_R,cs,i)*(pmgC[pL2(CH_N0,cs,i)]+(pmgC[pL2(CH_N1,cs,i)]+ep));
    }
    dR[lid]=d;
  }
  workgroupBarrier();
  if(lid==0u){var t=0.0;for(var k=0u;k<8u;k++){t+=dR[k];}pmgRed[R_ZC+g]=t;}
}`) : undefined;

  // The CG scalars' folds (PCG_FOLD1), one 512-lane workgroup each (MG_GATE.ONE): r.z over pmgPostZ's and
  // pmgNativePost0's partials into R_RZ before pmgDirection, p.q over pmgDirection's into R_PQ before pmgUpdate, by
  // pFixed (the same words in the same order, so the same value). pmgDirection's and pmgUpdate's every workgroup
  // folded all C_ALL + row-brick partials itself: (pages + bricks)^2 loads a launch, 58 M at 16x's 7623 pages.
  const foldKernel = (label: string, rz: boolean) => fold1 ? kernel(label, [CFG, setRW, topRW, redRW], ["red", "reduce"], /* wgsl */`
var<workgroup> wNF:u32;var<workgroup> wNC:u32;
@compute @workgroup_size(512) fn ${label}(@builtin(local_invocation_index) lid:u32){
  if(lid==0u){wNF=min(pmgTop[T_RBN],NB_FCAP);wNC=nbListCount(NB_LIST_C_ALL);}
  let nF=workgroupUniformLoad(&wNF);let nC=workgroupUniformLoad(&wNC);
  ${rz ? "let v=pFixed(lid,R_ZF,nF,R_ZC,nC);if(lid==0u){pmgRed[R_RZ]=v;}" : "let v=pFixed(lid,R_Q,nC+nF,0u,0u);if(lid==0u){pmgRed[R_PQ]=v;}"}
}`) : undefined;
  const foldRZ = foldKernel("pmgFoldRZ", true), foldPQ = foldKernel("pmgFoldPQ", false);

  // C | F in one dispatch (MG_GATE.FC: C_ALL's pages, then the row bricks): workgroup g < C_ALL's count runs page g's
  // native rows (a page without native rows returns), the rest row brick g - count's h rows. The halves are
  // independent (each writes only its own rows and its own dot partial), so one launch replaces two; the
  // pages, few and each long (the seam sums), go first so the bricks' waves run beside them rather than after.
  // head: the CG scalar's fold (pFixed), once in the entry in uniform control flow, after a C workgroup without native
  // rows has returned (skipC, its partial's zero); its F and C halves read the result from private variables.
  const fusedFC = (label: string, decl: string, head: string, fBody: string, cBody: string, skipC: string, tile = false) =>
    kernel(label, [...FBT, redRW, ...MB_B], ["pres", "stage", "cstage", "reduce", "red", "seam", ...(tile ? ["tile" as const] : [])], decl + /* wgsl */`
var<workgroup> wCountC:u32;
fn ${label}F(g:u32,lid:u32){
  let slot=pmgTop[T_RB+g];pStageK(slot,lid);workgroupBarrier();
  let o=nbFOrigin(slot);let b=o>>vec3u(3u);
${fBody}
}
fn ${label}C(g:u32,lid:u32){
  let cs=nbListSlot(NB_LIST_C_ALL,g);
  qStageK(cs,lid);workgroupBarrier();
  let p=nbKeyCoord(nbCRec(cs,NB_REC_KEY));
${cBody}
}
@compute @workgroup_size(512) fn ${label}(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  if(lid==0u){wCount=min(pmgTop[T_RBN],NB_FCAP);wCountC=nbListCount(NB_LIST_C_ALL);}
  let g=nbGroup(wid);let nF=workgroupUniformLoad(&wCount);let nC=workgroupUniformLoad(&wCountC);
  if(g>=nC+nF){return;}
  if(g<nC){
    if(lid==0u){let s=nbListSlot(NB_LIST_C_ALL,g);wKids=select(0u,1u,pmgC[pL5(CH_KU,s)]>0.0${splitPCG ? "&&!pdDeep16(s)" : ""});}
    if(workgroupUniformLoad(&wKids)==0u){${skipC}return;}
  }
${head}
  if(g<nC){${label}C(g,lid);}else{${label}F(g-nC,lid);}
}`);

  // Direction: x += alpha_(k-1) p (deferred from the last update), p = z + beta p, q = A z + beta q, p.q; the native
  // rows' PCG vectors a page a workgroup, a lane a tile.
  const zN = (cs: string, i: string) => `pres[NB_PRES_C_Z+NB_STRIDE*${cs}+${i}]`, zF = (s: string, l: string) => `pres[NB_PRES_F_Z+NB_STRIDE*${s}+${l}]`;
  // r.z over pmgPostZ's row bricks then pmgNativePost0's pages; beta against the last slot's (PH_RZ, the check's).
  const betaHead = /* wgsl */`
  ${fold1 ? "if(lid==0u){let rz=pmgRed[R_RZ];" : `let rz=pFixed(lid,R_ZF,nF,R_ZC,nC);
  if(lid==0u){`}
    var beta=0.0;
    if(cfg.z>0u){let old=bitcast<f32>(atomicLoad(&nbSet[PH_RZ]));beta=select(0.0,rz/old,old!=0.0);}
    wBeta=beta;wAlphaOld=bitcast<f32>(atomicLoad(&nbSet[PH_ALPHA]));
    ${fold1 ? "" : "if(pFixedWriter(g,nC,nF)){pmgRed[R_RZ]=rz;}"}
  }
  pBeta=workgroupUniformLoad(&wBeta);pAlphaOld=workgroupUniformLoad(&wAlphaOld);`;
  const betaLets = /* wgsl */`
  let beta=pBeta;let alpha=pAlphaOld;`;
  const direction = fusedFC("pmgDirection",
    fineApply("pApplyZ", zF, zN) + nativeApply("pApplyNZ", "pSeamZ", zN, zF) + MB + /* wgsl */`
// A DEEP16 row's A z at its origin tile T (pressure-deep16.wgsl.ts): D z - 16 z across a 16h face, - 1.6 z_t across
// each seam subface (z broadcast over a DEEP16 page's tiles).
// A DEEP16 page's tile T (lane i): its subface terms of -sum c z across its 16h cell's faces (up to three), which
// pdCellSum folds over the cell's 64 tiles for the origin's (A z) = D z + that sum.
var<workgroup> wPD:u32;
fn pdTileZ(p:vec3i,cs:u32,i:u32,T:vec3i)->f32{
  let tl=nbLocalCoord(i);var r=0.0;
  for(var f=0u;f<6u;f++){
    let a=f/2u;let side=f&1u;if((tl[a]&3)!=select(0,3,side==1u)){continue;}
    let e=pUnit(a);var Tn=T-e;if(side==1u){Tn=T+e;}
    if(!pTileIn(Tn)){continue;}
    let sn=qPage(p,Tn,3u);if(sn==NB_NONE){continue;}
    if(pdDeep16(sn)){r-=pP(NB_PRES_C_Z,sn,pdOrigin(nbLocal(Tn)));continue;}
    let it=nbLocal(Tn);
    if(!nbTileH(sn,it)&&pP(NB_PRES_C_DIAG,sn,it)>0.0){r-=PD_SEAM*pP(NB_PRES_C_Z,sn,it);}
  }
  return r;
}` + `\nvar<workgroup> wBeta:f32;var<workgroup> wAlphaOld:f32;var<private> pBeta:f32;var<private> pAlphaOld:f32;`, betaHead, betaLets + /* wgsl */`
  let l=lid;let c=o+nbLocalCoord(l);let at=NB_STRIDE*slot+l;
  var pq=0.0;
  if(pDiag(slot,l)>0.0){
    let dOld=pres[NB_PRES_F_D+at];
    pres[NB_PRES_F_X+at]+=alpha*dOld;
    let dn=pres[NB_PRES_F_Z+at]+beta*dOld;
    let q=pApplyZ(b,c,slot,l)+beta*pres[NB_PRES_F_Q+at]${bodies ? "+mbApply(mbBrick(slot),l,c,MB_WZ,0.0,MB_WZ)" : ""};
    pres[NB_PRES_F_D+at]=dn;pres[NB_PRES_F_Q+at]=q;pq=dn*q;
  }else{pres[NB_PRES_F_D+at]=0.0;pres[NB_PRES_F_Q+at]=0.0;}
  let sum=pSum512(lid,pq);if(lid==0u){pmgRed[R_Q+wCountC+g]=sum;}`, betaLets + /* wgsl */`
  let T=8*p+nbLocalCoord(lid);let at=NB_STRIDE*cs+lid;
  let sm=pSeamZ(p,cs,lid,pSeamN(cs,lid));
  if(lid==0u){wPD=select(0u,1u,pdDeep16(cs));}
  let deep=workgroupUniformLoad(&wPD)!=0u;
  var dz=0.0;if(deep){dz=pdCellSum(lid,pdTileZ(p,cs,lid,T));}
  var pq=0.0;
  if(pTileIn(T)&&!nbTileH(cs,lid)&&pP(NB_PRES_C_DIAG,cs,lid)>0.0){
    let dOld=pres[NB_PRES_C_D+at];
    pres[NB_PRES_C_X+at]+=alpha*dOld;
    let dn=pres[NB_PRES_C_Z+at]+beta*dOld;
    var az=0.0;if(deep){az=pP(NB_PRES_C_DIAG,cs,lid)*pP(NB_PRES_C_Z,cs,lid)+dz;}else{az=pApplyNZ(p,cs,lid,T,sm);}
    let q=az+beta*pres[NB_PRES_C_Q+at];
    pres[NB_PRES_C_D+at]=dn;pres[NB_PRES_C_Q+at]=q;pq=dn*q;
  }
  let sum=pSum512(lid,pq);if(lid==0u){pmgRed[R_Q+g]=sum;}`, "if(lid==0u){pmgRed[R_Q+g]=0.0;}");

  // Update: r = b - A (x + alpha p) and max|r| (a native row's over 64); the h rows' first V-cycle pass from zero into W0.
  // p.q over pmgDirection's workgroups; r.z the direction's (R_RZ).
  const alphaHead = fold1 ? /* wgsl */`
  if(lid==0u){let rz=pmgRed[R_RZ];let pq=pmgRed[R_PQ];wAlpha=select(0.0,rz/pq,pq!=0.0);}
  pAlpha=workgroupUniformLoad(&wAlpha);` : /* wgsl */`
  let pq=pFixed(lid,R_Q,nC+nF,0u,0u);
  if(lid==0u){let rz=pmgRed[R_RZ];wAlpha=select(0.0,rz/pq,pq!=0.0);if(pFixedWriter(g,nC,nF)){pmgRed[R_PQ]=pq;}}
  pAlpha=workgroupUniformLoad(&wAlpha);`;
  const xF = (s: string, l: string) => `pres[NB_PRES_F_X+NB_STRIDE*${s}+${l}]+pAlpha*pres[NB_PRES_F_D+NB_STRIDE*${s}+${l}]`;
  const xN = (cs: string, i: string) => `pres[NB_PRES_C_X+NB_STRIDE*${cs}+${i}]+pAlpha*pres[NB_PRES_C_D+NB_STRIDE*${cs}+${i}]`;
  const update = fusedFC("pmgUpdate",
    `var<private> pAlpha:f32;var<workgroup> wAlpha:f32;\n` + MB + (bodies ? /* wgsl */`
// The bodies' W_x + alpha W_d (lin, ang; 6 a body) and centres (4 a body), staged once a workgroup as mbApply forms them.
var<workgroup> wMB:array<f32,${10 * NB}>;
fn mbStage(lid:u32,alpha:f32){
  for(var i=lid;i<${10 * NB}u;i+=512u){
    if(i<${6 * NB}u){let bi=i/6u;let j=i%6u;let base=MB_W+18u*bi;wMB[i]=mbF(base+MB_WX+j)+alpha*mbF(base+MB_WD+j);}
    else{wMB[i]=mbF(MB_Q+i-${6 * NB}u);}
  }
  workgroupBarrier();
}
// mbApply(k,l,c,MB_WX,alpha,MB_WD) from the staged bodies.
fn mbApplyW(k:u32,l:u32,c:vec3i)->f32{
  if(k==NB_NONE){return 0.0;}
  let h=nbRingF(cfg.x,NB_RING_H);var s=0.0;
  for(var t=0u;t<MB_JW;t++){
    let w=mbWord(k,l,t);let ib=(w>>12u)&31u;if(ib==0u){continue;}
    let i=ib-1u;let a=mbArea(w)*(h*h);let q=${6 * NB}u+4u*i;let arm=h*vec3f(c)+vec3f(wMB[q],wMB[q+1u],wMB[q+2u]);
    let lin=vec3f(wMB[6u*i],wMB[6u*i+1u],wMB[6u*i+2u]);let ang=vec3f(wMB[6u*i+3u],wMB[6u*i+4u],wMB[6u*i+5u]);
    s+=dot(a,lin)+dot(cross(arm,a),ang);
  }
  return s/h;
}` : ""), alphaHead, /* wgsl */`
  // x + alpha p on the brick and its one-cell halo (h rows from F, native rows from C; 0 off the band) in the tile, the
  // values pApplyR's eager gather read, so the residual is a tile stencil and the group holds 96 in flight, not 64. The
  // row's couplings load beside the tile and the smoothing reuses them. A missing neighbour reads 0 (its RKU is 0); the
  // couplings are still tested, as nothing keeps a non-row cell's x + alpha p finite (untested, paddleboats diverged).
  let l=lid;let lc=nbLocalCoord(l);let c=o+lc;let ti=pTi(lc);
  ${bodies ? "mbStage(lid,pAlpha);" : ""}
  for(var t=lid;t<1000u;t+=512u){
    let q=pTileQ(o,t);var v=0.0;let nq=pNatAt(b,q);
    if(nq!=NB_NONE){v=${xN("nq", "nbLocal(q>>vec3u(2u))")};}
    else{let sq=pSlotAt(b,q);if(sq!=NB_NONE){v=${xF("sq", "nbLocal(q)")};}}
    tp[t]=v;
  }
  ${bodies ? /* wgsl */`workgroupBarrier();
  let mb=mbApplyW(mbBrick(slot),l,c);
  let d=pDiag(slot,l);let kl=vec3f(pK(0u,slot,l),pK(1u,slot,l),pK(2u,slot,l));
  let ra=P_RKU+3u*NB_STRIDE*slot+l;let ku=vec3f(pmgF[ra],pmgF[ra+NB_STRIDE],pmgF[ra+2u*NB_STRIDE]);` : /* wgsl */`let d=pDiag(slot,l);let kl=vec3f(pK(0u,slot,l),pK(1u,slot,l),pK(2u,slot,l));
  let ra=P_RKU+3u*NB_STRIDE*slot+l;let ku=vec3f(pmgF[ra],pmgF[ra+NB_STRIDE],pmgF[ra+2u*NB_STRIDE]);
  workgroupBarrier();`}
  var r=0.0;
  if(d>0.0){
    var ax=d*tp[ti];
    for(var a=0u;a<3u;a++){
      let off=select(select(100u,10u,a==1u),1u,a==0u);
      if(kl[a]!=0.0){ax-=kl[a]*tp[ti-off];}
      if(ku[a]!=0.0){ax-=ku[a]*tp[ti+off];}
    }
    r=pP(NB_PRES_F_RHS,slot,l)-ax${bodies ? "-mb" : ""};
  }
  pres[NB_PRES_F_R+NB_STRIDE*slot+l]=r;
  let rmax=pMax512(lid,abs(r));
  if(lid==0u){atomicMax(&nbSet[PH_RMAX],bitcast<u32>(rmax));}
  pTileZero(lid);
  var row=PRow(0.0,vec3f(0.0),vec3f(0.0));if(d>0.0){row.d=d;row.kl=kl;row.ku=ku;}
  pSmooth(row,c,ti,r,false);
  if(row.d>0.0){pmgF[P_W0+NB_STRIDE*slot+l]=tp[ti];}`, /* wgsl */`
  let T=8*p+nbLocalCoord(lid);
  // A native row solves for its correction from the step's start (the old engine's pNative: PN_X 0, the start in
  // PN_B): its residual is the start's, formed once in face-difference form (pmgCoarsenC), less alpha A d (Q). Recomputing
  // b - A x from the total pressure reads the f32 quantisation of x (ulp(x) D, 1e-4 1/s band-eq on the 1 cm tank's
  // 2.5 m column), the floor nBound asks the natives to reach.
  var r=0.0;
  if(pTileIn(T)&&!nbTileH(cs,lid)&&pP(NB_PRES_C_DIAG,cs,lid)>0.0){
    let at=NB_STRIDE*cs+lid;r=pres[NB_PRES_C_R+at]-pAlpha*pres[NB_PRES_C_Q+at];pres[NB_PRES_C_R+at]=r;
  }
  // A DEEP16 row's residual counts over 4096 (its 64 tiles' worth).
  if(pdDeep16(cs)){r=r/64.0;}
  let rmax=pMax512(lid,abs(r)/64.0*bitcast<f32>(atomicLoad(&nbSet[PH_NSCALE])));
  if(lid==0u){atomicMax(&nbSet[PH_RMAX],bitcast<u32>(rmax));}`, "", true);
  // DEEP16_SPLIT with PCG_FOLD1: a DEEP16 page's direction and update, pmgDirection's and pmgUpdate's deep rows term for
  // term, a page a 64-lane workgroup over C_ALL (MG_GATE.C; a native page, or one without rows, returns). Direction:
  // a cell's 96 subface terms of -sum c z (pdTileZ's) eight lanes' 12 (cell lid / 8); lane c of 8 then forms its
  // origin row's x, d, q and d.q, and lane 0 sums the eight into R_Q + g, the word pmgDirection's C half left 0 for
  // the page. Update: the 8 origin rows' r = R - alpha Q, counted over 4096, into PH_RMAX.
  const deepPCG = (label: string, dir: boolean) => splitPCG ? kernel(label, [...CBP, redRW], ["pres", "cstage", "red"], /* wgsl */`
var<workgroup> dGo:u32;var<workgroup> dB:vec2f;var<workgroup> dS:array<f32,64>;var<workgroup> dQ:array<f32,8>;
${dir ? Q_DEEP_WGSL : ""}@compute @workgroup_size(64) fn ${label}(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  let g=nbGroup(wid);
  if(lid==0u){
    dGo=0u;
    if(g<nbListCount(NB_LIST_C_ALL)){let s=nbListSlot(NB_LIST_C_ALL,g);dGo=select(0u,1u,pdDeep16(s)&&pmgC[pL5(CH_KU,s)]>0.0);}
    ${dir ? `let rz=pmgRed[R_RZ];var beta=0.0;
    if(cfg.z>0u){let old=bitcast<f32>(atomicLoad(&nbSet[PH_RZ]));beta=select(0.0,rz/old,old!=0.0);}
    dB=vec2f(beta,bitcast<f32>(atomicLoad(&nbSet[PH_ALPHA])));` : `let rz=pmgRed[R_RZ];let pq=pmgRed[R_PQ];dB=vec2f(select(0.0,rz/pq,pq!=0.0),0.0);`}
  }
  if(workgroupUniformLoad(&dGo)==0u){return;}
  let cs=nbListSlot(NB_LIST_C_ALL,g);let B=workgroupUniformLoad(&dB);
  ${dir ? `qStageK(cs,lid);workgroupBarrier();if(lid<27u){qD[lid]=select(0u,1u,pdDeep16(qN[lid]));}workgroupBarrier();
  let p=nbKeyCoord(nbCRec(cs,NB_REC_KEY));
  {
    let c=lid>>3u;let part=lid&7u;let cl=pC4(c);var r=0.0;
    for(var j=0u;j<12u;j++){
      let t=12u*part+j;let f=t/16u;let a=f/2u;let side=f&1u;
      var base=8*p+4*cl;if(side==1u){base[a]+=3;}
      let T=pdSub(base,a,t%16u);let e=pUnit(a);var Tn=T-e;if(side==1u){Tn=T+e;}
      if(!pTileIn(Tn)){continue;}
      let sn=qPage(p,Tn,3u);if(sn==NB_NONE){continue;}
      if(qDeep(p,Tn)){r-=pP(NB_PRES_C_Z,sn,pdOrigin(nbLocal(Tn)));continue;}
      let it=nbLocal(Tn);
      if(!nbTileH(sn,it)&&pP(NB_PRES_C_DIAG,sn,it)>0.0){r-=PD_SEAM*pP(NB_PRES_C_Z,sn,it);}
    }
    dS[lid]=r;
  }
  workgroupBarrier();
  if(lid<8u){
    var dz=0.0;for(var k=0u;k<8u;k++){dz+=dS[8u*lid+k];}
    let tl=4*pC4(lid);let T=8*p+tl;let i=nbLocal(tl);let at=NB_STRIDE*cs+i;var pq=0.0;
    if(pTileIn(T)&&!nbTileH(cs,i)&&pP(NB_PRES_C_DIAG,cs,i)>0.0){
      let beta=B.x;let alpha=B.y;let dOld=pres[NB_PRES_C_D+at];
      pres[NB_PRES_C_X+at]+=alpha*dOld;
      let dn=pres[NB_PRES_C_Z+at]+beta*dOld;
      let q=pP(NB_PRES_C_DIAG,cs,i)*pP(NB_PRES_C_Z,cs,i)+dz+beta*pres[NB_PRES_C_Q+at];
      pres[NB_PRES_C_D+at]=dn;pres[NB_PRES_C_Q+at]=q;pq=dn*q;
    }
    dQ[lid]=pq;
  }
  workgroupBarrier();
  if(lid==0u){var t=0.0;for(var k=0u;k<8u;k++){t+=dQ[k];}pmgRed[R_Q+g]=t;}` : `let p=nbKeyCoord(nbCRec(cs,NB_REC_KEY));
  if(lid<8u){
    let tl=4*pC4(lid);let T=8*p+tl;let i=nbLocal(tl);var r=0.0;
    if(pTileIn(T)&&!nbTileH(cs,i)&&pP(NB_PRES_C_DIAG,cs,i)>0.0){
      let at=NB_STRIDE*cs+i;r=pres[NB_PRES_C_R+at]-B.x*pres[NB_PRES_C_Q+at];pres[NB_PRES_C_R+at]=r;
    }
    dQ[lid]=abs(r/64.0)/64.0*bitcast<f32>(atomicLoad(&nbSet[PH_NSCALE]));
  }
  workgroupBarrier();
  if(lid==0u){var m=0.0;for(var k=0u;k<8u;k++){m=max(m,dQ[k]);}atomicMax(&nbSet[PH_RMAX],bitcast<u32>(m));}`}
}`) : undefined;
  const directionD = deepPCG("pmgDirectionD", true), updateD = deepPCG("pmgUpdateD", false);
  const finishC = kernel("pmgFinishC", CBP, ["pres", "cstage"], /* wgsl */`
var<workgroup> wAlpha:f32;
@compute @workgroup_size(512) fn pmgFinishC(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){${pageHead("native")}
  if(lid==0u){wAlpha=bitcast<f32>(atomicLoad(&nbSet[PH_ALPHA]));}
  let alpha=workgroupUniformLoad(&wAlpha);
  let T=8*p+nbLocalCoord(lid);let at=NB_STRIDE*cs+lid;
  if(pTileIn(T)&&!nbTileH(cs,lid)&&pP(NB_PRES_C_DIAG,cs,lid)>0.0){
    let x=pres[NB_PRES_C_X+at]+alpha*pres[NB_PRES_C_D+at];pres[NB_PRES_C_X+at]=x;
    // A DEEP16 row's X16 for the projection (pressure-deep16.wgsl.ts pdX16B), which rewrites every tile's X.
    if(pdDeep16(cs)){pres[NB_PRES_C_B+at]=x;}
  }
}`);

  // The separating walls' outer loop (Chentanez & Mueller 2012, "A multigrid fluid pressure solver handling
  // separating solid boundary conditions"; the decision rule is the primal-dual active set of Hintermueller, Ito &
  // Kunisch 2002, a semismooth Newton step on the wall's ghost max(x + lift, 0)). After a slot's update, while the solve
  // has re-decisions left (wallDecisions, MG_WALL_DECISIONS), when its max|r| is within wallLoose x tolerance or at the
  // last slot (a capped solve ends on its final iterate's state, as the old projection's max(x + lift, 0) at the final
  // x), every lattice wall face of a liquid row is re-decided at the iterate x + alpha p:
  // attached when x + lift >= 0, else separated. A face that changes state moves its coupling c between the RHS
  // (c lift) and the diagonal (c), and its row's residual becomes r + dRHS - dDIAG (x + alpha p): the coupling is
  // diagonal only, so no other row's residual moves. The state is FLAGS bit 8+a at the face's storage (the cell or
  // tile itself on plane 0, the skirt cell or tile N/4 on plane N), which the rows' build set. pmgCheck then
  // restarts PCG (beta 0) when any face changed and the new max|r| (PH_RMAXW) is above tolerance.
  // Where the old engine differs: it takes max(x + lift, -base) at every residual and smoothing evaluation of the
  // V-cycles and freezes the state at the Krylov start; here a solve's system is fixed until it converges (a
  // Krylov method on a fixed SPD matrix), and the state changes only between converged solves. The coarse levels
  // keep the setup's aggregates of the build's diagonal: the V-cycle stays symmetric positive definite (a symmetric
  // smoother on the current L0 rows and any SPD coarse correction), so it is still a valid preconditioner.
  // A changed brick's first V-cycle pass (W0, written by pmgUpdate from r) is recomputed from the new r and rows.
  // pmgWallsG (guessAt) takes the same decision at the Jacobi guess, before the setup forms r and the aggregates, so it
  // restarts nothing.
  // A row's wall side along a (-1 plane 0, +1 plane N, 0 none) on n rows an axis; the tolerance (cfg.w, as pTolR).
  // A detail engine's coupled box faces are prescribed (pressure-composite.wgsl.ts pressureDetailFaces), never walls.
  const coupled = 0 as number;
  const wallSign = /* wgsl */`fn pWallFace(c:vec3i,a:u32,n:i32)->i32{${coupled ? `let m=${coupled}u;if(c[a]==0){return select(-1,0,((m>>(2u*a))&1u)!=0u);}if(c[a]==n-1){return select(1,0,((m>>(2u*a+1u))&1u)!=0u);}return 0;` : "if(c[a]==0){return -1;}if(c[a]==n-1){return 1;}return 0;"}}
fn pWallTol()->f32{let h=nbRingF(cfg.x,NB_RING_H);return bitcast<f32>(cfg.w)*h*h;}`;
  // audit: the finish's diagnostic count at the final iterate x + alpha p (PH_ALPHA), over F_ALL's row bricks; no state changes.
  // guess: the decision at the Jacobi guess (pmgGuess's Z, before setupF, which forms r from the decided rows), over the
  // setup's rows; it moves the rows' DIAG and RHS only, and counts its flips into PH_WALLS.
  const wallsFKernel = (audit: boolean, guessAt = false) => kernel(audit ? "pmgAuditF" : guessAt ? "pmgWallsG" : "pmgWallsF", [CFG, setRW, dirRO, presRW, fRW, topRW, redRW, phiRW, velRO], /* 8 storage: no pmgC */ ["pres", "stage", "reduce", "tile", "red"], wallSign + /* wgsl */`
var<workgroup> wGo:u32;var<workgroup> wAlpha:f32;var<workgroup> wFlips:atomic<u32>;var<workgroup> wAud:array<atomic<u32>,2>;
@compute @workgroup_size(512) fn ${audit ? "pmgAuditF" : guessAt ? "pmgWallsG" : "pmgWallsF"}(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  ${guessAt ? fHead() : `if(lid==0u){wCount=${audit ? "nbListCount(NB_LIST_F_ALL)" : "min(pmgTop[T_RBN],NB_FCAP)"};}
  let g=nbGroup(wid);if(g>=workgroupUniformLoad(&wCount)){return;}
  let slot=${audit ? "nbListSlot(NB_LIST_F_ALL,g)" : "pmgTop[T_RB+g]"};`}let o=nbFOrigin(slot);let b=o>>vec3u(3u);
  if(lid==0u){
    let edge=any(o==vec3i(0))||any(o+vec3i(8)>=NB_WALL_BOX);
    wGo=select(0u,1u,${cuts ? "(edge||(nbFRec(slot,NB_REC_CLASS)&NB_CLASS_CUT_STATIC)!=0u)" : "edge"}${audit ? "&&pmgTop[T_RBF+slot]!=0u" : ""});
    ${audit ? "wAlpha=bitcast<f32>(atomicLoad(&nbSet[PH_ALPHA]));atomicStore(&wAud[0],0u);atomicStore(&wAud[1],0u);" : guessAt ? "wAlpha=0.0;" : "let rz=pmgRed[R_RZ];let pq=pmgRed[R_PQ];wAlpha=select(0.0,rz/pq,pq!=0.0);"}
    atomicStore(&wFlips,0u);
  }
  if(workgroupUniformLoad(&wGo)==0u){return;}
  ${guessAt ? "" : "pStageK(slot,lid);workgroupBarrier();"}
  let alpha=workgroupUniformLoad(&wAlpha);
  let l=lid;let lc=nbLocalCoord(l);let c=o+lc;let at=NB_STRIDE*slot+l;let h=nbRingF(cfg.x,NB_RING_H);
  var r=${guessAt ? "0.0" : "pres[NB_PRES_F_R+at]"};
  // A FROZEN row (a component no hard anchor holds: pressure-floating-composite.wgsl.ts; the flag holds only while this
  // step's GO is set, which pmgFloatCFix's rewrite of every row's flag follows) keeps the guess's walls.
  if(pDiag(slot,l)>0.0${!guessAt && !audit && !L.detail ? `&&(pmgTop[T_FL+${FL_GO}u]==0u||(phi[NB_PHI_F_FLAGS+at]&${P_FLAG.FROZEN}u)==0u)` : ""}){
    let x=${guessAt ? "pres[NB_PRES_F_Z+at]" : "pres[NB_PRES_F_X+at]+alpha*pres[NB_PRES_F_D+at]"};
    var dd=0.0;var db=0.0;var flips=0u;
    ${cuts ? `// The cuts: every face of the row, the box's and a static solid's (option (b): the static cut bricks), by its
    // kind and coupling from rowsF's face cache (a wall face's word is its V); a closed one (A <= 1e-6) has no state.
    for(var fk=0u;fk<6u;fk++){
      let a=fk/2u;let side=select(-1,1,(fk&1u)==1u);
      if(` : `for(var a=0u;a<3u;a++){
      let side=pWallFace(c,a,NB_WALL_BOX[a]);if(side==0){continue;}`}${cuts ? `((u32(pmgF[P_FC+NB_STRIDE*(7u*slot+6u)+l])>>(4u*fk))&15u)!=${NP_K.WALL + 1}u){continue;}
      let wc=pmgF[P_FC+NB_STRIDE*(7u*slot+fk)+l];` : ""}
      var sc=c;if(side>0){sc[a]+=1;}
      let s=nbFSlotOfCell(sc);if(s>=NB_SEAM){continue;}
      let w=NB_PHI_F_FLAGS+NB_STRIDE*s+nbLocal(sc);let bit=${P_WALL0}u<<a;
      // npLift(f, 1, US, h, 1): the face's forced velocity as a pressure in the slot units.
      let lift=f32(side)*vel[NB_VEL_F_US0+NB_STRIDE*(s+a*NB_FCAP)+nbLocal(sc)]*h;
      let attached=x+lift>=0.0;
      ${audit ? "atomicAdd(&wAud[1],1u);if(attached==((phi[w]&bit)!=0u)){atomicAdd(&wAud[0],1u);}" : `if(attached==((phi[w]&bit)!=0u)){
        if(attached){dd-=${cuts ? "wc" : WALL_F};db+=${cuts ? "wc" : WALL_F}*lift;}else{dd+=${cuts ? "wc" : WALL_F};db-=${cuts ? "wc" : WALL_F}*lift;}
        phi[w]=(phi[w]&~bit)|select(bit,0u,attached);flips++;
      }`}
    }
    if(flips>0u){
      pres[NB_PRES_F_DIAG+at]+=dd;pres[NB_PRES_F_RHS+at]+=db;${guessAt ? "" : "r=r+db-dd*x;pres[NB_PRES_F_R+at]=r;"}
      atomicAdd(&wFlips,flips);
    }
  }
  workgroupBarrier();
  ${audit ? "if(lid==0u){atomicAdd(&nbSet[PH_AUDIT],atomicLoad(&wAud[0]));atomicAdd(&nbSet[PH_AUDIT+1u],atomicLoad(&wAud[1]));}" : ""}${guessAt ? `
  if(lid==0u){let n=atomicLoad(&wFlips);if(n>0u){atomicAdd(&nbSet[PH_WALLS],n);}}
}` : ""}
${guessAt ? "" : `
  if(lid==0u){let n=atomicLoad(&wFlips);if(n>0u){atomicAdd(&nbSet[PH_FLIPS],n);}wGo=n;}
  if(workgroupUniformLoad(&wGo)==0u){return;}
  storageBarrier();
  let rmax=pMax512(lid,abs(r));
  if(lid==0u){atomicMax(&nbSet[PH_RMAXW],bitcast<u32>(rmax));}
  // pmgUpdate's first brick pass, again from the new r and rows.
  let ti=pTi(lc);
  pTileZero(lid);
  let row=pRow(b,c);
  pSmooth(row,c,ti,r,false);
  if(row.d>0.0){pmgF[P_W0+at]=tp[ti];}
}`}`);
  const wallsF = wallsFKernel(false);
  // The native rows' walls (rowsC's root wall slot, c = 4 0.5, lift = sign 4h US; N_HELD, rootPhi < -4, never
  // separates), a page a workgroup, a lane a tile.
  const wallsCKernel = (audit: boolean) => kernel(audit ? "pmgAuditC" : "pmgWallsC", [...CBP, redRW, phiRW, velRO, ...(!audit && !L.detail ? [topRW] : [])], ["pres", "cstage", "reduce", "red"], wallSign + /* wgsl */`
var<workgroup> wGo:u32;var<workgroup> wAlpha:f32;var<workgroup> wFlips:atomic<u32>;var<workgroup> wAud:array<atomic<u32>,2>;
@compute @workgroup_size(512) fn ${audit ? "pmgAuditC" : "pmgWallsC"}(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){${pageHead("native")}
  if(lid==0u){
    let edge=any(p==vec3i(0))||any(32*(p+vec3i(1))>=NB_WALL_BOX);
    // A DEEP16 page has no 4h wall faces (Neumann; pressure-deep16.wgsl.ts).
    wGo=select(0u,1u,edge&&!pdDeep16(cs));
    ${audit ? "wAlpha=bitcast<f32>(atomicLoad(&nbSet[PH_ALPHA]));atomicStore(&wAud[0],0u);atomicStore(&wAud[1],0u);" : "let rz=pmgRed[R_RZ];let pq=pmgRed[R_PQ];wAlpha=select(0.0,rz/pq,pq!=0.0);"}
    atomicStore(&wFlips,0u);
  }
  if(workgroupUniformLoad(&wGo)==0u){return;}
  let alpha=workgroupUniformLoad(&wAlpha);
  let T=8*p+nbLocalCoord(lid);let at=NB_STRIDE*cs+lid;let h=nbRingF(cfg.x,NB_RING_H);
  var r=0.0;
  if(pTileIn(T)&&!nbTileH(cs,lid)&&pP(NB_PRES_C_DIAG,cs,lid)>0.0){
    r=pres[NB_PRES_C_R+at];
    if(!(pres[NB_PRES_C_PPHI+at]< -4.0)${!audit && !L.detail ? `&&(pmgTop[T_FL+${FL_GO}u]==0u||(phi[NB_PHI_C_FLAGS+at]&${P_FLAG.FROZEN}u)==0u)` : ""}){
      let x=pres[NB_PRES_C_X+at]+alpha*pres[NB_PRES_C_D+at];
      var dd=0.0;var db=0.0;var flips=0u;
      for(var a=0u;a<3u;a++){
        let side=pWallFace(T,a,(NB_WALL_BOX[a]+3)/4);if(side==0){continue;}
        var Ts=T;if(side>0){Ts[a]+=1;}
        let ws=nbCSlotOfPage(Ts>>vec3u(3u));if(ws==NB_NONE){continue;}
        let w=NB_PHI_C_FLAGS+NB_STRIDE*ws+nbLocal(Ts);let bit=${P_WALL0}u<<a;
        let lift=f32(side)*4.0*h*vel[NB_VEL_C_US0+NB_STRIDE*(ws+a*NB_CCAP)+nbLocal(Ts)];
        let attached=x+lift>=0.0;
        ${audit ? "atomicAdd(&wAud[1],1u);if(attached==((phi[w]&bit)!=0u)){atomicAdd(&wAud[0],1u);}" : `if(attached==((phi[w]&bit)!=0u)){
          if(attached){dd-=${WALL_C};db+=${WALL_C}*lift;}else{dd+=${WALL_C};db-=${WALL_C}*lift;}
          phi[w]=(phi[w]&~bit)|select(bit,0u,attached);flips++;
        }`}
      }
      if(flips>0u){
        pres[NB_PRES_C_DIAG+at]+=dd;pres[NB_PRES_C_RHS+at]+=db;r=r+db-dd*x;pres[NB_PRES_C_R+at]=r;
        atomicAdd(&wFlips,flips);
      }
    }
  }
  workgroupBarrier();
  ${audit ? "if(lid==0u){atomicAdd(&nbSet[PH_AUDIT+2u],atomicLoad(&wAud[0]));atomicAdd(&nbSet[PH_AUDIT+3u],atomicLoad(&wAud[1]));}" : ""}
  if(lid==0u){let n=atomicLoad(&wFlips);if(n>0u){atomicAdd(&nbSet[PH_FLIPS],n);}wGo=n;}
  if(workgroupUniformLoad(&wGo)==0u){return;}
  let rmax=pMax512(lid,abs(r)/64.0*bitcast<f32>(atomicLoad(&nbSet[PH_NSCALE])));
  if(lid==0u){atomicMax(&nbSet[PH_RMAXW],bitcast<u32>(rmax));}
}`);

  const wallsC = wallsCKernel(false);
  // The walls' gate (one workgroup, after pmgUpdate): WF and WC carry the row bricks' and C_ALL's G1 when this slot decides
  // (open, a re-decision left, and max|r| within wallLoose x tolerance or the last slot), else 0, so a slot that doesn't
  // decide launches nothing.
  const wallGate = kernel("pmgWallGate", [CFG, setRW, argsRW, topRW], [], wallSign + /* wgsl */`
@compute @workgroup_size(1) fn pmgWallGate(){
  let decide=atomicLoad(&nbSet[PH_OPEN])!=0u&&atomicLoad(&nbSet[PH_DECIDES])<${u(wallDecisions)}
    &&(${Number.isFinite(wallLoose) ? `bitcast<f32>(atomicLoad(&nbSet[PH_RMAX]))<=${wallLoose.toFixed(6)}*pWallTol()` : "true"}||cfg.z+1u>=P_SLOTS);
  if(decide){atomicAdd(&nbSet[PH_DECIDES],1u);}
  let c=NB_ARGS_PER_LIST*NB_LIST_C_ALL+NB_ARGS_G1;let n=min(pmgTop[T_RBN],NB_FCAP);
  args[P_GATE_WF]=select(0u,min(n,NB_FOLD),decide&&n>0u);args[P_GATE_WF+1u]=max(1u,(n+NB_FOLD-1u)/NB_FOLD);args[P_GATE_WF+2u]=1u;
  args[P_GATE_WC]=select(0u,args[c],decide);args[P_GATE_WC+1u]=args[c+1u];args[P_GATE_WC+2u]=1u;
}`);

  // Check: one workgroup, every slot; a closed slot's writes nothing.
  const check = kernel("pmgCheck", [CFG, setRW, redRW, argsRW, topRW], ["red", "gate"], /* wgsl */`
var<workgroup> wOpen:u32;
@compute @workgroup_size(64) fn pmgCheck(@builtin(local_invocation_index) lid:u32){
  if(lid==0u){wOpen=atomicLoad(&nbSet[PH_OPEN]);}
  if(workgroupUniformLoad(&wOpen)==0u){return;}
  if(lid==0u){
    let rz=pmgRed[R_RZ];let pq=pmgRed[R_PQ];let alpha=select(0.0,rz/pq,pq!=0.0);
    atomicStore(&nbSet[PH_RZ],bitcast<u32>(rz));atomicStore(&nbSet[PH_ALPHA],bitcast<u32>(alpha));
    // max|r| over the update's rows and, after a wall change, the changed bricks' and pages' new residuals
    // (PH_RMAXW, kept apart so every walls workgroup decides on the update's max). Non-negative floats order as u32.
    let rmax=max(atomicExchange(&nbSet[PH_RMAX],0u),atomicExchange(&nbSet[PH_RMAXW],0u));atomicStore(&nbSet[PH_RLAST],rmax);pHist(cfg.z+1u,rmax);
    atomicAdd(&nbSet[PH_ITERATIONS],1u);atomicAdd(&nbSet[PH_TOTAL],1u);
    // The walls' outer loop (pmgWallsF/C) changed the system at a converged iterate: PCG restarts from it
    // (beta 0 at the next slot); alpha stays, since the deferred x += alpha p is the iterate the walls decided at.
    let flips=atomicExchange(&nbSet[PH_FLIPS],0u);
    if(flips>0u){atomicStore(&nbSet[PH_RZ],0u);atomicAdd(&nbSet[PH_WALLS],flips);}
    if(bitcast<f32>(rmax)<=pTolR()){pGate(false);}
    else if(cfg.z+1u>=P_SLOTS){atomicOr(&nbSet[NB_H_STATE],NB_STATE_PRESSURE_CAP);atomicAdd(&nbSet[PH_CAPPED],1u);pGate(false);}
    else{pGate(true);}
  }
}`);

  // Finish: the last update's x += alpha p.
  const finish = kernel("pmgFinish", live ? [CFG, setRW, dirRO, presRW, fRW] : [CFG, setRW, dirRO, presRW], ["pres", "stage"], /* wgsl */`
var<workgroup> wAlpha:f32;
@compute @workgroup_size(512) fn pmgFinish(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){
  // No neighbour is read: no stage.
  ${fHead("wAlpha=bitcast<f32>(atomicLoad(&nbSet[PH_ALPHA]));")}
  let alpha=workgroupUniformLoad(&wAlpha);
  let at=NB_STRIDE*slot+lid;
  if(pDiag(slot,lid)>0.0){pres[NB_PRES_F_X+at]+=alpha*pres[NB_PRES_F_D+at];}
}`);

  const list = (k: number) => ({ indirect: ARGS.PER_LIST * k + ARGS.G1 });
  const gF = (kernel: BrickKernel, z: number): BrickPlacement => ({ kernel, dispatch: { indirect: MG_GATE.F }, z });
  const gC = (kernel: BrickKernel, z: number): BrickPlacement => ({ kernel, dispatch: { indirect: MG_GATE.C }, z });
  // A 64-lane C page pass (pmgDown3, pmgUp3) direct at the C capacity while that is at most 1024 pages: Dawn validates
  // every indirect dispatch with a dispatch of its own (≈ 5 us), more than ≤ 1024 empty 64-lane workgroups cost
  // (docs/plans/gpu-shape/m7-dispatch.md); its pageHead gates on PH_OPEN instead.
  const cCap = (kernel: BrickKernel, z: number): BrickPlacement => capDirect ? { kernel, dispatch: { direct: [Math.min(L.cap.c, FOLD), Math.ceil(L.cap.c / FOLD), 1] }, z } : gC(kernel, z);
  const gFC = (kernel: BrickKernel, z: number): BrickPlacement => ({ kernel, dispatch: { indirect: MG_GATE.FC }, z });
  const gS = (kernel: BrickKernel, z: number): BrickPlacement => ({ kernel, dispatch: { indirect: MG_GATE.S }, z });
  // A native smoother: its plain pages' kernel, then its seam pages' (pmgCoarsenTop's lists, disjoint, a page each);
  // merged (nativeMerge), the seam kernel over every native page (NLS holds them all, NLP none).
  const gN = (n: keyof typeof natPlain, z: number): BrickPlacement[] => nativeMerge ? [{ kernel: natSeam[n], dispatch: { indirect: MG_GATE.NS }, z }] : [
    { kernel: natPlain[n], dispatch: { indirect: MG_GATE.NP }, z }, { kernel: natSeam[n], dispatch: { indirect: MG_GATE.NS }, z }];
  // ---- the region pressure change (lane E's region heat, brick-abi.md "PDELTA") ----------------------------------
  // The old engine's per-region pressureDelta (uniform-mixed-region-dynamics.ts publishPressure), on the composite's
  // root grid: a tile's value v = X / dt = p / rho (pres C X after pmgProjectC: a native row's X, an h tile's mean of its
  // liquid h rows' X, 0 off the liquid) and its change since the last publish dv; per axis the larger over the two
  // stored neighbours n of |dv - dv(n)| / 4 (the 4h root spacing), summed over the axes; a region (an octant of the
  // page, r = (x >> 2) | ((y >> 2) << 1) | ((z >> 2) << 2) of the tile's C local) takes the max over its tiles, as f32
  // bits (non-negative floats order as u32). A tile without history (no publish the step before at this C slot for this
  // page, its own or a neighbour's) makes its region +Inf: unknown fails hot. A region with no tile in the lattice is
  // +Inf (not stored). The history is double-buffered by step parity (pmgC PH: v a tile; pmgTop PHW: the page key and step + 1 a slot), so
  // the pass reads the previous step's half while it writes its own; one workgroup a page writes its 8 words.
  const pressureDelta = kernel("pmgPressureDelta", [CFG, setRW, dirRO, presRW, cRW, topRW], ["pres", "cstage"], /* wgsl */`
const P_PDELTA:u32=${u(M.PDELTA)};const P_PH:u32=${u(M.PH)};
var<workgroup> wReg:array<atomic<u32>,8>;var<workgroup> wIn:array<atomic<u32>,8>;
fn pHistV(par:u32,cs:u32,i:u32)->u32{return P_PH+(par*NB_CCAP+cs)*512u+i;}
fn pHistW(par:u32,cs:u32,k:u32)->u32{return T_PHW+(par*NB_CCAP+cs)*2u+k;}
fn pKnown(par:u32,cs:u32,step:u32)->bool{
  return pmgTop[pHistW(par,cs,0u)]==nbCRec(cs,NB_REC_KEY)&&pmgTop[pHistW(par,cs,1u)]==step;
}
@compute @workgroup_size(512) fn pmgPressureDelta(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){${pageHead("all")}
  if(lid<8u){atomicStore(&wReg[lid],0u);atomicStore(&wIn[lid],0u);}
  workgroupBarrier();
  let step=nbRing(cfg.x,NB_RING_STEP);let dt=nbRingF(cfg.x,NB_RING_DT);
  let par=step&1u;let prev=1u-par;
  let lc=nbLocalCoord(lid);let T=8*p+lc;let r=u32((lc.x>>2u)|((lc.y>>2u)<<1u)|((lc.z>>2u)<<2u));
  let v=pres[NB_PRES_C_X+NB_STRIDE*cs+lid]/dt;
  if(pTileIn(T)){
    atomicStore(&wIn[r],1u);
    // A slot's history is its page's from the step before: the publish writes step + 1 (0 never published).
    var known=pKnown(prev,cs,step);
    let dv=v-pmgC[pHistV(prev,cs,lid)];
    var delta=0.0;
    for(var a=0u;a<3u;a++){
      var edge=0.0;
      for(var sd=0u;sd<2u;sd++){
        var n=T;if(sd==0u){n[a]-=1;}else{n[a]+=1;}
        if(!pTileIn(n)){continue;}
        let ns=qPage(p,n,3u);if(ns==NB_NONE){continue;}
        let ni=nbLocal(n);
        known=known&&pKnown(prev,ns,step);
        let dn=pres[NB_PRES_C_X+NB_STRIDE*ns+ni]/dt-pmgC[pHistV(prev,ns,ni)];
        edge=max(edge,abs(dv-dn)*0.25);
      }
      delta+=edge;
    }
    let bits=select(0x7f800000u,bitcast<u32>(delta),known&&delta<=3.4e38);
    atomicMax(&wReg[r],bits);
  }
  workgroupBarrier();
  // Every reader of this step's half reads the previous step's, so the writes below race with none of them.
  pmgC[pHistV(par,cs,lid)]=v;
  if(lid<8u){pmgC[P_PDELTA+8u*cs+lid]=bitcast<f32>(select(0x7f800000u,atomicLoad(&wReg[lid]),atomicLoad(&wIn[lid])!=0u));}
  if(lid==0u){pmgTop[pHistW(par,cs,0u)]=nbCRec(cs,NB_REC_KEY);pmgTop[pHistW(par,cs,1u)]=step+1u;}
}`);

  const hb = { indirect: MG_GATE.HB }, fRows = live ? hb : list(LIST.F_ALL);
  const bodyZ0 = bodyZKernel(false), bodyZ = bodyZKernel(true), bodyFold0 = bodyFoldKernel(true), bodyFold = bodyFoldKernel(false);
  const lv: MGPCGLive | undefined = KL && {
    args: [{ kernel: listArgs, dispatch: { direct: [1, 1, 1] } }, { kernel: rowsZero, dispatch: { indirect: MG_GATE.ZL } }],
    tileRoots: [{ kernel: KL.tileRoots, dispatch: hb }],
    rows: [{ kernel: KL.rowsF, dispatch: hb }],
    project: [{ kernel: KL.projectF, dispatch: { indirect: MG_GATE.HP } }, { kernel: KL.projectDry!, dispatch: { indirect: MG_GATE.HP } }],
    rowsList,
  };
  const core = {
    setup: [
      { kernel: setupClear, dispatch: { direct: [1, 1, 1] } },
      // The bodies' rows and the RHS's V* before the guess reads the RHS; J^T of the guess before setupF's r.
      ...(bodyJ ? [{ kernel: bodyJ, dispatch: list(LIST.F_BODY) }] : []),
      ...(bodyGate ? [{ kernel: bodyGate, dispatch: { direct: [1, 1, 1] as [number, number, number] } }] : []),
      ...(guessOn ? [{ kernel: guess, dispatch: fRows }] : []),
      ...(guessWalls ? [{ kernel: wallsFKernel(false, true), dispatch: fRows }] : []),
      // A detail engine's floating components (pressure-floating.wgsl.ts): compatible data and the parent's gauge on
      // each component no Dirichlet face reaches, from the decided rows, before setupF forms r and the aggregates.
      ...pressureFloatingPlacements(L, { live, hbl: M.HBL, dispatch: fRows }),
      // The brick engine's (pressure-floating-composite.wgsl.ts): the h and C rows' components no Dirichlet face reaches
      // take compatible data and their root's pin to its start X; the rows of a component no hard anchor holds are
      // FROZEN (the walls' slot re-decision keeps the guess's state).
      ...pressureFloatingCompositePlacements(L, { live, hbl: M.HBL, fl: T.FL, gate: MG_GATE.FL, cuts, ...(cuts ? { fc: M.FC } : {}), deep16: options.deep16 === true,
        ...(bodies ? { bodies: { wgsl: MB + mbBodies, bindings: [bRW, BODIES_RO, BODY_CUTS_RO, ...MB_M], capacity: NB } } : {}) }),
      ...(bodyZ0 && bodyFold0 ? [{ kernel: bodyZ0, dispatch: list(LIST.F_BODY) }, { kernel: bodyFold0, dispatch: { direct: [NB, 1, 1] as [number, number, number] } }] : []),
      { kernel: setupF, dispatch: fRows },
      { kernel: coarsenC, dispatch: list(LIST.C_ALL) },
      ...(coarsenD ? [{ kernel: coarsenD, dispatch: list(LIST.C_ALL) }] : []),
      { kernel: coarsenTop, dispatch: { direct: [1, 1, 1] }, w: tolBits },
    ] as BrickPlacement[],
    finish: [...(audit && walls ? [{ kernel: wallsFKernel(true), dispatch: list(LIST.F_ALL) }, { kernel: wallsCKernel(true), dispatch: list(LIST.C_ALL) }] : []),
      { kernel: finish, dispatch: fRows }, { kernel: finishC, dispatch: list(LIST.C_ALL) }] as BrickPlacement[],
  };
  return {
    label: "pool MGPCG (lane P)",
    bringUp: false,
    slots,
    // Live: after the engine's operator (pressureRowsList) the lists' arguments and rowsF open the setup, and projectF
    // closes the finish (before the engine's project, pressureProjectRest: the F_ALL path's order).
    setup: lv ? [...lv.args, ...lv.rows, ...core.setup] : core.setup,
    slot: (k: number) => [
      gS(preS, k), ...(bsb ? [gF(preU, k)] : []), ...gN("pre0", k), gF(down0, k), ...gN("pre1", k), gF(down1, k), gC(down1C, k), gC(down2, k), cCap(down3, k),
      ...(topWideKernels ? [
        ...topWideKernels.down.map((kernel, j) => ({ kernel, dispatch: { indirect: MG_GATE.TW + 3 * (j + 1) }, z: k })),
        { kernel: topWideKernels.dense, dispatch: { indirect: MG_GATE.ONE }, z: k },
        ...topWideKernels.up.map((kernel, j) => ({ kernel, dispatch: { indirect: MG_GATE.TW + 3 * (j + 1) }, z: k })).reverse(),
        { kernel: topWideKernels.l4, dispatch: { indirect: MG_GATE.TW }, z: k },
      ] as BrickPlacement[] : [{ kernel: top, dispatch: { direct: [1, 1, 1] }, z: k } as BrickPlacement]),
      cCap(up3, k), ...(deepPost ? [gC(deepPost, k)] : []), gC(up2, k), ...gN("post1", k), gF(up1, k), ...gN("post0", k), ...(bsb ? [gF(postU, k)] : []), gS(postS, k), gF(postZ, k),
      ...(bodyZ && bodyFold ? [{ kernel: bodyZ, dispatch: { indirect: MG_GATE.BZ }, z: k }, { kernel: bodyFold, dispatch: { indirect: MG_GATE.BF }, z: k }] : []),
      ...(foldRZ ? [{ kernel: foldRZ, dispatch: { indirect: MG_GATE.ONE }, z: k }] : []), gFC(direction, k), ...(directionD ? [gC(directionD, k)] : []),
      ...(foldPQ ? [{ kernel: foldPQ, dispatch: { indirect: MG_GATE.ONE }, z: k }] : []), gFC(update, k), ...(updateD ? [gC(updateD, k)] : []),
      // A slot that can never decide encodes no walls: with wallLoose Infinity, slot k decides exactly when k < wallDecisions
      // (every open slot before it decided; a closed slot k closes every later one).
      ...(walls && (Number.isFinite(wallLoose) || k < wallDecisions) ? [{ kernel: wallGate, dispatch: { direct: [1, 1, 1] }, z: k, w: tolBits } as BrickPlacement,
        { kernel: wallsF, dispatch: { indirect: MG_GATE.WF }, z: k }, { kernel: wallsC, dispatch: { indirect: MG_GATE.WC }, z: k }] : []),
      { kernel: check, dispatch: { direct: [1, 1, 1] }, z: k, w: tolBits },
    ],
    finish: lv ? [...core.finish, ...lv.project] : core.finish,
    live: lv,
    core,
    // After the composite's native projection (pmgProjectC writes an h tile's C X): compositeMGPCG places it.
    publish: [{ kernel: pressureDelta, dispatch: list(LIST.C_ALL) }],
    buffers: { pmgF: M.fWords, pmgC: M.cWords, pmgTop: T.words, pmgRed: 8 + 2 * (L.cap.f + L.cap.c), ...(bodies ? { pmgB: MB_WORDS } : {}) },
    receipt: { iterations: MG_HEADER.ITERATIONS, capped: MG_HEADER.CAPPED },
  };
}
