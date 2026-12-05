/** lDilate's absent tiles (tiered): a tile no F slot holds is a source by its eight C corners (lDilateC, DIL4), in
 * place of lTiles' and lClear's flags over its 64 cells. The rule is exact only if, for every tile whose h vertices
 * are its 4h interpolant (foVertexPhi, umVertexFrom4's f32 arithmetic), the corner rule gives lTiles' air seed and
 * occupancy and lClear's crossing cells. That is checked here over random and degenerate corners. The schedule
 * test checks that each round's lDilateC runs after its sources' writers and before the round's x pass. */
import test from "node:test";
import assert from "node:assert/strict";
import { ARGS, BrickLayout, LIST } from "./brick-abi";
import { fluidStagesAt } from "./brick-fluid-stages";
import { BRICK_DEEP } from "./brick-region-heat.wgsl";
import { fluidLayout } from "./fluid-grid.wgsl";

const f32 = Math.fround;

/** foVertexPhi at local vertex (i, j, k) (0..4) of a 4h tile with corners c (corner order x + 2y + 4z), in f32. */
const vertexPhi = (c: readonly number[], i: number, j: number, k: number) => {
  const t = [i, j, k].map(x => f32(x / 4)), values = new Array<number>(8).fill(0);
  for (let n = 0; n < 8; n++) {
    const w = [0, 1, 2].map(a => ((n >> a) & 1) ? t[a]! : f32(1 - t[a]!));
    const weight = f32(f32(w[0]! * w[1]!) * w[2]!);
    if (weight > 0) values[n] = f32(weight * c[n]!);
  }
  const s = (a: number, b: number) => f32(values[a]! + values[b]!);
  return f32(f32(s(0, 5) + s(1, 4)) + f32(s(2, 7) + s(3, 6)));
};

/** lTiles' air seed and occupancy, and lClear's crossing (raw values: its clear raises only positives), over the
 * tile's 64 cells. */
const cellRule = (c: readonly number[]) => {
  const v: number[][][] = [];
  for (let i = 0; i <= 4; i++) { v[i] = []; for (let j = 0; j <= 4; j++) { v[i]![j] = []; for (let k = 0; k <= 4; k++) v[i]![j]![k] = vertexPhi(c, i, j, k); } }
  let seed = false, occupied = false, crossing = false;
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) for (let k = 0; k < 4; k++) {
    let low = Infinity, high = -Infinity;
    for (let n = 0; n < 8; n++) { const x = v[i + (n & 1)]![j + ((n >> 1) & 1)]![k + (n >> 2)]!; low = Math.min(low, x); high = Math.max(high, x); }
    if (low <= 0) seed = true;
    if (low < 0) occupied = true;
    if (low <= 0 && high >= 0 && low < high) crossing = true;
  }
  return { seed, occupied, crossing };
};

/** lDilateC's corner rule (dSource). */
const cornerRule = (c: readonly number[]) => {
  const le = c.some(x => x <= 0), lt = c.some(x => x < 0), ge = c.some(x => x >= 0), zero = c.every(x => x === 0);
  return { seed: le, occupied: lt, crossing: le && ge && !zero };
};

test("lDilateC: a 4h tile's corner rule gives lTiles' and lClear's flags over its cells", () => {
  let seed = 0x2545f491;
  const random = () => { seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5; return (seed >>> 0) / 2 ** 32; };
  const pick = () => {
    const r = random();
    if (r < 0.15) return 0;
    if (r < 0.2) return random() < 0.5 ? -0 : 16;
    if (r < 0.3) return f32((random() - 0.5) * 1e-3);
    return f32((random() - 0.5) * 40);
  };
  const cases: number[][] = [
    [0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0, 0, -1], [-1, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 1, 1, 1], [-1, -1, -1, -1, -1, -1, -1, -1], [1, 1, 1, 1, 1, 1, 1, 0], [-2, 2, 2, -2, 2, -2, -2, 2],
    [f32(1e-6), 1, 1, 1, 1, 1, 1, -f32(1e-6)], [16, 16, 16, 16, 16, 16, 16, -0],
  ];
  // A third mixed, a third with no corner under 0, a third with none over 0 (zeros and tiny values in each).
  for (let n = 0; n < 6000; n++) { const side = n % 3; cases.push(Array.from({ length: 8 }, () => { const x = pick(); return side === 0 ? x : side === 1 ? Math.abs(x) : -Math.abs(x); })); }
  let crossings = 0;
  for (const c of cases) {
    const want = cellRule(c), got = cornerRule(c);
    assert.deepEqual(got, want, `corners ${c.join(",")}`);
    if (want.crossing) crossings++;
  }
  assert.ok(crossings > 2000 && crossings < cases.length - 500, `${crossings} crossing tiles of ${cases.length}`);
});

test("lDilateC: each round's runs after its sources' writers and before the round's x pass (tiered only)", () => {
  const L = new BrickLayout({ lattice: [128, 128, 128], f: 600, c: 40, b: 0, k: 0, particles: 1 << 16 });
  assert.equal(fluidLayout(L, { tiered: false }).fcell.LIQ + 16 * 600, fluidLayout(L, { tiered: false }).fcell.DIL4);
  assert.equal(fluidLayout(L, { tiered: true }).fcell.RES - fluidLayout(L, { tiered: true }).fcell.DIL4, 512 * 40);
  assert.equal(fluidLayout(L, { tiered: true }).fcell.words - fluidLayout(L, { tiered: true }).fcell.RES, 40 + 600);
  for (const tiered of [false, true]) {
    const stages = fluidStagesAt(tiered)({ layout: L, values: { volumeControlSeconds: 0 }, fluid: { viscosity_Pa_s: 0, density_kg_m3: 1000, surfaceTension_N_m: 0 } } as never) as unknown as Record<string, unknown>;
    type P = { kernel: { label: string; code: string }; z?: number; w?: number };
    for (const name of ["levelSet", "boot"]) {
      const list = stages[name] as P[];
      const at = (label: string, z?: number, w?: number) => list.findIndex(p => p.kernel.label === label && (z === undefined || (p.z ?? 0) === z) && (w === undefined || (p.w ?? 0) === w));
      const readers = list.filter(p => p.kernel.code.includes("FC_DIL4+")).map(p => p.kernel.label);
      if (!tiered) { assert.equal(at("lDilateC"), -1, `${name}: all h runs no lDilateC`); continue; }
      // levelset-coarse deviation 10 (lcNearKnown): lcCouple reads the last step's crossing flags (the dilation its
      // FT_DIST and FC_NEAR came from), so before round 1; lcRetire (and lcRetireLong, its listed vertices' build) and
      // lcPublish's module this step's, after round 2 (lcProj, lcScan and lcScanFin, lcRetireLong's deferred work, carry the
      // module). The boot runs neither lcCouple nor lcRetire.
      const coarse = ["lcCouple", "lcRetire", "lcRetireLong", "lcProj", "lcScan", "lcScanFin", "lcPublish"].filter(l => at(l) >= 0);
      assert.deepEqual([...new Set(readers)], ["lcCouple", "lDilateC", "lDilate", "lcRetire", "lcRetireLong", "lcProj", "lcScan", "lcScanFin", "lcPublish"].filter(l => l.startsWith("lD") || coarse.includes(l)), `${name}: DIL4's writer and readers`);
      if (name === "levelSet") assert.equal(coarse.length, 7, "levelSet runs lcCouple, lcRetire, lcRetireLong, lcProj, lcScan, lcScanFin and lcPublish");
      const c1 = at("lDilateC", 0, 1), c2 = at("lDilateC", 0, 2);
      if (at("lcCouple") >= 0) assert.ok(at("lcCouple") < c1, `${name}: lcCouple before round 1`);
      for (const l of ["lcRetire", "lcRetireLong", "lcPublish"]) if (at(l) >= 0) assert.ok(at(l) > at("lDilate", 2, 2), `${name}: ${l} after round 2`);
      assert.ok(at("lTiles") < c1 && c1 < at("lDilate", 0, 1), `${name}: round 1 lDilateC after lTiles, before the x pass`);
      assert.ok(at("lClear") < c2 && at("lcClear") < c2 && c2 < at("lDilate", 0, 2), `${name}: round 2 lDilateC after lClear and lcClear, before the x pass`);
      // Nothing between a round's lDilateC and its last pass writes φ or the tile flags.
      for (const [from, to] of [[c1, at("lDilate", 2, 1)], [c2, at("lDilate", 2, 2)]] as const)
        for (const p of list.slice(from + 1, to)) assert.equal(p.kernel.label, "lDilate", `${name}: ${p.kernel.label} inside a round`);
    }
  }
});

test("fcell binds read-only, with plain loads, in every kernel that writes none of it", () => {
  const L = new BrickLayout({ lattice: [128, 128, 128], f: 600, c: 40, b: 0, k: 0, particles: 1 << 16 });
  for (const tiered of [false, true]) {
    const stages = fluidStagesAt(tiered)({ layout: L, values: { volumeControlSeconds: 0 }, fluid: { viscosity_Pa_s: 0, density_kg_m3: 1000, surfaceTension_N_m: 0 } } as never) as unknown as Record<string, unknown>;
    type K = { label: string; code: string; bindings: { name: string; kind: string; type: string }[] };
    const kernels = new Map<string, K>();
    const walk = (x: unknown): void => { if (Array.isArray(x)) x.forEach(walk); else if (x && typeof x === "object") { const k = (x as { kernel?: K }).kernel; if (k) kernels.set(k.label, k); else Object.values(x).forEach(walk); } };
    walk(stages);
    for (const k of kernels.values()) {
      const b = k.bindings.find(x => x.name === "fcell"); if (!b) continue;
      const writes = /fcStore|atomic\w*\(&fcell\[/.test(k.code);
      assert.equal(b.kind, writes ? "rw" : "ro", `${k.label} (tiered ${tiered})`);
      if (!writes) assert.ok(b.type === "array<u32>" && !k.code.includes("&fcell["), `${k.label}: plain loads`);
    }
    for (const label of ["uAdvect", "lAdvect", "uExtend", "pSeed"]) assert.equal(kernels.get(label)?.bindings.find(x => x.name === "fcell")?.kind, "ro", `${label} (tiered ${tiered})`);
  }
});

// The union's cell-count bound (narrowBandWallBoundWGSL) counts only present, open cells: !umCellPresent(c) ||
// !nbParticleCellOpen(c) skips the rest. Read as an open cell holding no records, a closed floor cell put a
// one-layer floor film's vertices at φ >= 0, the film never became liquid and its records stayed ballistic (the
// trough's -15%, 2026-11-17). Both unions (lUnion; lcUnion where tiered) skip a resident cell with FLAGS.OPEN
// clear (solidStamp: a static voxel; a body's stamp), as they skip the cells past the wall box.
test("the union bound skips closed cells as the old bound's nbParticleCellOpen", () => {
  const L = new BrickLayout({ lattice: [128, 128, 128], f: 600, c: 40, b: 0, k: 0, particles: 1 << 16 });
  for (const tiered of [false, true]) {
    const stages = fluidStagesAt(tiered)({ layout: L, values: { volumeControlSeconds: 0 }, fluid: { viscosity_Pa_s: 0, density_kg_m3: 1000, surfaceTension_N_m: 0 } } as never) as unknown as Record<string, unknown>;
    type K = { label: string; code: string };
    const kernels: K[] = [];
    const walk = (x: unknown): void => { if (Array.isArray(x)) x.forEach(walk); else if (x && typeof x === "object") { const k = (x as { kernel?: K }).kernel; if (k) kernels.push(k); else Object.values(x).forEach(walk); } };
    walk(stages);
    const unions = kernels.filter(k => k.code.includes("nbfUnionBound(particle,bulk,held,open,"));
    assert.ok(unions.length >= 1, `a union kernel (tiered ${tiered})`);
    for (const k of unions) {
      const loop = k.code.slice(k.code.indexOf("var held=0u;var open=0u;"), k.code.indexOf("particle=nbfUnionBound("));
      assert.match(loop, /if\(!nbIn(Box|Lattice)\(cc\)\)\{continue;\}/, `${k.label}: the wall box (tiered ${tiered})`);
      assert.match(loop, /\(phi\[NB_PHI_F_FLAGS\+NB_STRIDE\*cs\+nbLocal\(cc\)\]&NB_FLAG_OPEN\)==0u\)\{continue;\}/, `${k.label}: a closed cell (tiered ${tiered})`);
      assert.ok(loop.indexOf("NB_FLAG_OPEN") < loop.indexOf("open++"), `${k.label}: skipped before it counts (tiered ${tiered})`);
    }
  }
});

test("the redistance's crossings are open cells outside body bricks (arenaCross: umCellOpen > 1e-5)", () => {
  const L = new BrickLayout({ lattice: [128, 128, 128], f: 600, c: 40, b: 0, k: 0, particles: 1 << 16 });
  for (const tiered of [false, true]) {
    const stages = fluidStagesAt(tiered)({ layout: L, values: { volumeControlSeconds: 0 }, fluid: { viscosity_Pa_s: 0, density_kg_m3: 1000, surfaceTension_N_m: 0 } } as never) as unknown as Record<string, unknown>;
    type K = { label: string; code: string };
    const kernels: K[] = [];
    const walk = (x: unknown): void => { if (Array.isArray(x)) x.forEach(walk); else if (x && typeof x === "object") { const k = (x as { kernel?: K }).kernel; if (k) kernels.push(k); else Object.values(x).forEach(walk); } };
    walk(stages);
    const clear = kernels.find(k => k.label === "lClear");
    assert.ok(clear, `lClear (tiered ${tiered})`);
    assert.match(clear.code, /if\(low<=0\.0&&high>=0\.0&&low<high&&\(bodyBrick\|\|\(phi\[NB_PHI_F_FLAGS\+NB_STRIDE\*slot\+l\]&NB_FLAG_OPEN\)!=0u\)\)\{atomicOr\(&wMask/, `lClear: an open crossing (tiered ${tiered})`);
    // A body brick keeps its closed cells as crossings (umVertexBuried, the exclusion's partner, is not ported).
    assert.match(clear.code, /let bodyBrick=\(nbFRec\(slot,NB_REC_CLASS\)&\(NB_CLASS_NEAR_BODY\|NB_CLASS_BODY_WAS\)\)!=0u;/, `lClear: the body brick rule (tiered ${tiered})`);
  }
});

// eddd223e moved lDilateC's dispatch to C_ACT (pagesAct) but left its count and slots on C_ALL: with STILL pages
// (C_ACT < C_ALL) it ran C_ALL's first |C_ACT| entries. Every list placement's C pages are the list its dispatch
// counts: a kernel on a C_ACT word (C_ACT's own, FCA, FCA2, C_ACT4, C_ACT2) reads C_ACT's count and slots only, one on a
// C_LS word (C_LS's own, C_LS2, C_LS4: the deep hold's level-set pages) C_LS's only, one on a C_ALL word (C_ALL's own,
// FC, FA, C_ALL2) C_ALL's only.
// The 16h velocity (lane L5, M3b): inviscid, uAdvect and uTransfer run C_LS's pages (FCL2) and uDeep16, uDeep16Kick
// C_DEEP's; viscous, C_ACT's.
for (const viscosity_Pa_s of [1e-3, 0]) test(`every tiered fluid placement reads the C list its dispatch counts (C_ACT, C_LS, C_DEEP or C_ALL), viscosity ${viscosity_Pa_s}`, () => {
  const L = new BrickLayout({ lattice: [128, 128, 128], f: 600, c: 40, b: 0, k: 0, particles: 1 << 16 });
  const stages = fluidStagesAt(true)({ layout: L, values: { volumeControlSeconds: 0 }, fluid: { viscosity_Pa_s, density_kg_m3: 1000, surfaceTension_N_m: 0 } } as never);
  const deep16 = viscosity_Pa_s === 0 && BRICK_DEEP;
  type P = { kernel: { label: string; code: string }; dispatch: { indirect?: number } };
  const s = stages as unknown as { move: P[]; rebin: P[]; levelSet: P[]; velocity: P[]; tail: P[]; boot: P[]; kick: { force: P[]; after: P[]; seed: P[] } };
  const all = [...s.move, ...s.rebin, ...s.levelSet, ...s.velocity, ...s.tail, ...s.boot, ...s.kick.force, ...s.kick.after, ...s.kick.seed];
  const span = (from: number, n: number) => (w: number) => w >= from && w < from + n;
  const act = [span(ARGS.PER_LIST * LIST.C_ACT, ARGS.PER_LIST), span(ARGS.FCA_G1, 9), span(ARGS.FCA2_G1, 3), span(ARGS.C_ACT4_G1, 3), span(ARGS.C_ACT2_G1, 3)];
  const ls = [span(ARGS.PER_LIST * LIST.C_LS, ARGS.PER_LIST), span(ARGS.C_LS2_G1, 3), span(ARGS.C_LS4_G1, 3), span(ARGS.FCL2_G1, 3)];
  const deep = [span(ARGS.PER_LIST * LIST.C_DEEP, ARGS.PER_LIST)];
  const whole = [span(ARGS.PER_LIST * LIST.C_ALL, ARGS.PER_LIST), span(ARGS.FC_G1, 9), span(ARGS.FA_G1, 9), span(ARGS.C_ALL2_G1, 3)];
  const seen = new Set<string>();
  for (const p of all) {
    const w = p.dispatch.indirect;
    if (w === undefined) continue;
    const want = act.some(f => f(w)) ? "C_ACT" : ls.some(f => f(w)) ? "C_LS" : deep.some(f => f(w)) ? "C_DEEP" : whole.some(f => f(w)) ? "C_ALL" : undefined;
    if (!want) continue;
    const reads = new Set([...p.kernel.code.matchAll(/nbList(?:Count|Slot)\(NB_LIST_(C_ALL|C_ACT|C_LS|C_DEEP)\b/g)].map(m => m[1]));
    assert.deepEqual([...reads], [want], `${p.kernel.label} (args word ${w}) reads ${[...reads].join(", ") || "no C list"}, its dispatch counts ${want}`);
    seen.add(`${p.kernel.label}:${want}`);
  }
  // uExt4Seed seeds every C_ACT page (the DEEP pages included) a dispatch before uExt4 reads them.
  for (const l of ["uExt4Seed", "uExt4", ...(deep16 ? [] : ["uAdvect", "uTransfer", "uViscous"])]) assert.ok(seen.has(`${l}:C_ACT`), `${l} is on a C_ACT word`);
  for (const l of deep16 ? ["uAdvect", "uTransfer"] : []) assert.ok(seen.has(`${l}:C_LS`), `${l} is on a C_LS word`);
  for (const l of deep16 ? ["uDeep16", "uDeep16Kick"] : []) assert.ok(seen.has(`${l}:C_DEEP`), `${l} is on a C_DEEP word`);
  assert.equal(all.some(p => p.kernel.label === "uDeep16"), deep16);
  for (const l of ["lDilateC", "lcAdvect", "lcCouple", "lcRetire", "lcClear", "lcPublish"]) assert.ok(seen.has(`${l}:C_LS`), `${l} is on a C_LS word`);
});

// lAdvect's lists (tiered, lane V1; brick-abi.ts LIST.F_H, F_HS, F_HC): lAdvect over F_H, lAdvectS and lAdvectP over
// F_HS, lAdvectC over F_HC, each reading the list its dispatch counts and each with lAdvect's vertex text; all h,
// lAdvect alone over F_ALL. setLists builds the three lists tiered only. The exactness (every vertex F owns lies in
// one of them, its value lAdvect's) is checked word for word on frozen dam, awning-probe and dam-break-boxes states.
test("tiered lAdvect runs over F_H, F_HS and F_HC, each kernel on the list it reads, with lAdvect's vertex text", () => {
  const L = new BrickLayout({ lattice: [128, 128, 128], f: 600, c: 40, b: 0, k: 0, particles: 1 << 16 });
  type P = { kernel: { label: string; code: string }; dispatch: { indirect?: number } };
  const at = (tiered: boolean) => (fluidStagesAt(tiered)({ layout: L, values: { volumeControlSeconds: 0 }, fluid: { viscosity_Pa_s: 0, density_kg_m3: 1000, surfaceTension_N_m: 0 } } as never) as unknown as { levelSet: P[] }).levelSet;
  const vertex = "if(lVertexIn(v)){value=lAdvected(v,dt,h);}";
  const want: [string, number, number][] = [["lAdvect", LIST.F_H, ARGS.X8], ["lAdvectS", LIST.F_HS, ARGS.X8], ["lAdvectP", LIST.F_HS, ARGS.X8], ["lAdvectC", LIST.F_HC, ARGS.G8]];
  const tiered = at(true), labels = tiered.map(p => p.kernel.label), i0 = labels.indexOf("lAdvect");
  assert.deepEqual(labels.slice(i0, i0 + 4), want.map(w => w[0]));
  for (const [label, list, arg] of want) {
    const p = tiered.find(q => q.kernel.label === label)!;
    assert.equal(p.dispatch.indirect, ARGS.PER_LIST * list + arg, `${label}'s dispatch`);
    const reads = new Set([...p.kernel.code.matchAll(/nbList(?:Count|Slot)\(NB_LIST_(F_[A-Z_]+)\b/g)].map(m => m[1]));
    assert.deepEqual([...reads], [Object.entries(LIST).find(([, k]) => k === list)![0]], `${label} reads its dispatch's list`);
    assert.equal(p.kernel.code.split(vertex).length, 2, `${label} has lAdvect's vertex text once`);
  }
  const plain = at(false);
  assert.deepEqual(plain.filter(p => p.kernel.label.startsWith("lAdvect")).map(p => [p.kernel.label, p.dispatch.indirect]), [["lAdvect", ARGS.PER_LIST * LIST.F_ALL + ARGS.X8]]);
});
