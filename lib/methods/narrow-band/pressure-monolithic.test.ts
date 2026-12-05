/**
 * LANE P OWNS THIS FILE. The brick engine's monolithic body coupling in the MG-PCG (pressure-mgpcg.ts options.bodies,
 * brick-pressure-solver.ts compositeMGPCG; lane P 2026-11-17, the coordinator's order: A' = A + (1/h) J M~ J^T for the
 * dynamic bodies, the MG preconditioner on A). CPU only (kernel text).
 * - Without a bodies frame the solver is the one before the change: no body kernel, no pmgB buffer, no mb text.
 * - With a bodies frame: J (setup), Z and the per-body fold (setup and every slot), and the operator's B term in setupF,
 *   direction and update; at most 8 storage buffers a kernel.
 */
import assert from "node:assert/strict";
import test from "node:test";
import { ARGS, BrickLayout } from "./brick-abi";
import { compositeMGPCG } from "./brick-pressure-solver";
import { MB_JW, MG_GATE, mgpcgBodyWordsAt } from "./pressure-mgpcg";
import type { BrickPlacement } from "./brick-kernel";

function placements(bodies: boolean, monolithic = true, density?: number): { all: BrickPlacement[]; buffers: Record<string, number> } {
  const L = new BrickLayout({ lattice: [64, 32, 32], f: 125, c: 8, b: 16, k: 18, particles: 1024 });
  const s = compositeMGPCG({ monolithic })(L, bodies ? { bodies: { frame_m: [-0.8, 0, -0.4], h_m: 0.025, ...(density ? { density_kg_m3: density } : {}) } } : {});
  const all: BrickPlacement[] = [...(s.before ?? []), ...s.setup, ...s.finish];
  for (let i = 0; i < s.slots; i++) all.push(...s.slot(i));
  return { all, buffers: { ...(s.buffers as Record<string, number> | undefined) } };
}
const labels = (all: BrickPlacement[]) => new Set(all.map(p => p.kernel.label.split(" / ").pop()!.split(":").pop()!));

test("monolithic coupling: no bodies frame, no body term", () => {
  for (const { all, buffers } of [placements(false), placements(true, false)]) {
    for (const p of all) {
      assert.ok(!/pmgBody/.test(p.kernel.label), `no body kernel (${p.kernel.label})`);
      assert.ok(!/\bmbApplyW?\b|\bmbStage\b|\bpmgB\b/.test(p.kernel.code), `no body term in ${p.kernel.label}`);
    }
    assert.ok(!("pmgB" in buffers), "no pmgB buffer");
  }
});

test("monolithic coupling: a bodies frame adds J, Z, the fold and the operator's B term", () => {
  const { all, buffers } = placements(true), names = labels(all);
  for (const k of ["pmgBodyJ", "pmgBodyZ0", "pmgBodyFold0", "pmgBodyZ", "pmgBodyFold"]) assert.ok(names.has(k), `kernel ${k}`);
  assert.ok((buffers.pmgB ?? 0) > 0, "the pmgB buffer");
  const code = all.map(p => p.kernel.code).join("\n");
  assert.ok(code.includes("-mbApply(mbBrick(slot),l,c,MB_WX,0.0,MB_WX)"), "setupF: r = b - A x - B x");
  assert.ok(code.includes("+mbApply(mbBrick(slot),l,c,MB_WZ,0.0,MB_WZ)"), "direction: q = A z + B z");
  assert.ok(code.includes("mbStage(lid,pAlpha);") && code.includes("let mb=mbApplyW(mbBrick(slot),l,c);") && code.includes("-ax-mb;"), "update: r -= B (x + alpha d), the bodies staged");
  for (const p of all) {
    const storage = p.kernel.bindings.filter(b => b.kind !== "uniform").length;
    assert.ok(storage <= 8, `${p.kernel.label}: ${storage} storage buffers`);
  }
});

test("monolithic coupling: a Z bearing's body turns about its axle only in the solve", () => {
  // With the density, J's RHS and the fold read the motor records: a bearing's row is s s^T / (I + c dt), its V* the
  // sprung step with no gravity. Without it (a frame with no rigid system) the kernels are the free bodies'.
  const hinged = placements(true, true, 1000).all, free = placements(true).all;
  const of = (all: BrickPlacement[], k: string) => all.find(p => p.kernel.label.split(" / ").pop()!.split(":").pop() === k)!.kernel;
  for (const k of ["pmgBodyJ", "pmgBodyFold0", "pmgBodyFold"]) {
    assert.ok(of(hinged, k).bindings.some(b => b.name === "bodyMotors"), `${k} binds the motor records`);
    assert.ok(of(hinged, k).code.includes("let m=bodyMotors[i];if(m.pivotParent.w>-0.5){return out;}"), `${k} reads the bearing`);
    assert.ok(!of(free, k).bindings.some(b => b.name === "bodyMotors") && !of(free, k).code.includes("bodyMotors"), `${k} without the density`);
    assert.ok(of(hinged, k).bindings.filter(b => b.kind !== "uniform").length <= 8, `${k}: at most 8 storage buffers`);
  }
  assert.ok(of(hinged, "pmgBodyFold").code.includes("let dw=hg.inv*(mbG[5]+cross(hg.arm,vec3f(mbG[0],mbG[1],mbG[2])).z);"), "the fold's axle row");
  assert.ok(of(hinged, "pmgBodyJ").code.includes("if(hg.on){") && of(hinged, "pmgBodyJ").code.includes("else{dRhs-=dt*h*dot(0.25*vec3f(q),g);}"), "J's V*: the bearing's step, gravity for a free body");
});

test("monolithic coupling: the slots' Z and fold launch through pmgBodyGate's words, set after J", () => {
  // With no implicit body pmgBodyJ marks no K slot, so Z and the fold are no-ops: pmgBodyGate (one lane, in the setup
  // after J) writes no workgroup for them then, decided on the GPU from the roster.
  const L = new BrickLayout({ lattice: [64, 32, 32], f: 125, c: 8, b: 16, k: 18, particles: 1024 });
  const s = compositeMGPCG({ monolithic: true })(L, { bodies: { frame_m: [-0.8, 0, -0.4], h_m: 0.025 } });
  const name = (p: BrickPlacement) => p.kernel.label.split(" / ").pop()!.split(":").pop()!;
  const setup = s.setup.map(name), j = setup.indexOf("pmgBodyJ"), g = setup.indexOf("pmgBodyGate");
  assert.ok(j >= 0 && g === j + 1, `the gate right after J (${j}, ${g})`);
  const gate = s.setup[g]!;
  assert.deepEqual(gate.dispatch, { direct: [1, 1, 1] }, "one lane");
  assert.ok(gate.kernel.code.includes("if(mbOn()){for(var i=0u;i<pbBodyCount();i++){if(mbImplicit(i)){on=true;}}}"), "J's tests");
  for (let i = 0; i < s.slots; i++) {
    const slot = s.slot(i);
    assert.deepEqual(slot.find(p => name(p) === "pmgBodyZ")!.dispatch, { indirect: MG_GATE.BZ }, `slot ${i}: Z`);
    assert.deepEqual(slot.find(p => name(p) === "pmgBodyFold")!.dispatch, { indirect: MG_GATE.BF }, `slot ${i}: fold`);
  }
  const words = Object.entries(MG_GATE).filter(([k]) => k !== "BZ" && k !== "BF").map(([, w]) => w);
  for (const w of words) assert.ok(w + 3 <= MG_GATE.BZ || w >= MG_GATE.BF + 3, `gate word ${w} clear of the body gates`);
  assert.ok(MG_GATE.BZ + 3 <= MG_GATE.BF && MG_GATE.BF + 3 <= ARGS.LANE_F, "inside lane P");
});

test("monolithic coupling: a motor-attached body's faces are its implicit parent's rows", () => {
  // A paddle's blades move with their free hull: their face rows are the hull's (arms about its centre, its V*), so the
  // hull's blade traction is implicit too. A motor child of a parent that is not implicit (fixed, held) stays explicit,
  // the solve unchanged. Without the density (no motor records) only the body itself is its owner.
  const hinged = placements(true, true, 1000).all, free = placements(true).all;
  const of = (all: BrickPlacement[], k: string) => all.find(p => p.kernel.label.split(" / ").pop()!.split(":").pop() === k)!.kernel;
  const j = of(hinged, "pmgBodyJ").code;
  assert.ok(j.includes("let m=bodyMotors[i];if(m.pivotParent.w>0.5){let p=u32(m.pivotParent.w)-1u;"), "the owner reads the motor's parent");
  assert.ok(j.includes("&&mbImplicit(p)){return p;}"), "only an implicit parent owns a child's rows");
  assert.ok(j.includes("if(mbOwner(i)<MB_N){dyn|=1u<<i;}") && j.includes("let o=mbOwner(i);"), "J tags the rows with the owner");
  assert.ok(j.includes("((o+1u)<<12u)") && j.includes("let hg=mbHinge(o);"), "the word and V* are the owner's");
  assert.ok(!of(free, "pmgBodyJ").code.includes("bodyMotors"), "no motor read without the density");
});

test("monolithic coupling: a cell's row holds MB_JW (4) bodies; only a fifth distinct owner latches 0xb4", () => {
  // Dam Keeper (2026-12-05): a flooded sandbag pile with sub-cell gaps put three or four bags on one cell's faces, and
  // the old two-word row latched UNSUPPORTED 0xb4 mid-round (pmgBodyJ). Verified on the GPU with that pile
  // (3bf60976^'s layout): 0xb4 with two words, a clean round with four.
  assert.equal(MB_JW, 4);
  const { all, buffers } = placements(true);
  const j = all.find(p => p.kernel.label.split(" / ").pop()!.split(":").pop() === "pmgBodyJ")!.kernel.code;
  assert.ok(j.includes("var w=array<u32,MB_JW>();") && j.includes("if(n<MB_JW){w[n]="), "J fills MB_JW words a cell");
  assert.ok(j.includes("else{nbFail(NB_FAIL_UNSUPPORTED,0xb4000000u|"), "and latches only past them");
  assert.ok(j.includes("for(var t=0u;t<n;t++){") && j.includes("if(((w[t]>>12u)&31u)!=o+1u){continue;}"), "a body merges into its owner's word, wherever it is");
  const code = all.map(p => p.kernel.code).join("\n");
  assert.ok(!code.includes("2u*(512u*k+"), "no reader keeps the two-word stride");
  const kcap = (buffers.pmgB! - mgpcgBodyWordsAt(0)) / (145 + 512 * MB_JW);
  assert.ok(Number.isInteger(kcap) && kcap > 0, `pmgB sized for MB_JW words a cell (K ${kcap})`);
});
