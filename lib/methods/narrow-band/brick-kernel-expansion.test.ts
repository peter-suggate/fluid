// The brick fluid stages' kernels stay out of the Metal compiler's cliff (CPU: kernel text, no device).
//
// 2026-12-01: every catalog scene with surface tension failed to start. uTransfer inlined nbfCapillary (two
// curvatures over a face's 16 finer normals, a slope over up to 288 thin-domain samples) into its unrolled face
// loops, and MTLCompilerService ran past its memory limit (over 7 GB and 4 minutes on water-box-tank-fill without
// finishing). Hoisting the calls into one lane-strided loop a path still took 66 s and 3.6 GB: inside uTransfer every
// added copy is costly. The kick is now its own kernel, uCapillary, with one call of nbfCapillary for the F and C
// faces alike: 3.4 s and 0.2 GB, and uTransfer without it 7 s and 0.5 GB (Tint's MSL through MTLCompilerService on the
// CPU). These tests hold that structure: with a surface tension no capillary call in uTransfer and exactly one in
// uCapillary (without one, uTransfer's text is unchanged and its call dead). The expansion
// (wgslExpansion: characters once inlined and unrolled) is a coarse guard only; it does not rank compile cost
// (uTransfer's hoisted 5.2e7 never built, uCapillary's 4.7e8 builds in seconds). brick-catalog-compile.test.ts runs
// the compiler on the device.
import assert from "node:assert/strict";
import test from "node:test";
import { getMethod } from "../../core/method-registry";
import { resolveMethodValues } from "../../core/method-contract";
import { sceneDocument } from "../../core/scene-definition";
import { SCENE_CATALOG } from "../../core/scenes";
import { wgslExpansion } from "../../core/wgsl-expansion";
import { BrickLayout } from "./brick-abi";
import { fluidStagesAt } from "./brick-fluid-stages";
import { brickEngineGaps } from "./brick-method";
import { brickSceneSetup } from "./brick-scene";
import { nbfParticleApic } from "./particles-formulas.wgsl";
import "../index";

const METHOD = "uniform-narrow-band-flip";
/** Any brick fluid-stage kernel's expansion: twice the largest that builds today (uCapillary 4.7e8; lAdvect,
 * lcAdvect and phiSolid 3.5e8), under the old uTransfer's 4.2e9. */
const KERNEL_BUDGET = 1e9;
/** nbfCapillary's calls in a kernel's text (its definition aside). */
const capillaryCalls = (code: string) => code.split("nbfCapillary(").length - 1 - (code.includes("fn nbfCapillary(") ? 1 : 0);

/** Every compute kernel (an object with WGSL code and an entry) a stage set holds, by label. */
function kernelsOf(stages: unknown): Map<string, { code: string; entry: string }> {
  const out = new Map<string, { code: string; entry: string }>(), seen = new Set<unknown>();
  const walk = (o: unknown) => {
    if (!o || typeof o !== "object" || seen.has(o)) return;
    seen.add(o);
    const k = o as { code?: unknown; entry?: unknown; label?: unknown };
    if (typeof k.code === "string" && typeof k.entry === "string") out.set(String(k.label ?? k.entry), { code: k.code, entry: k.entry });
    for (const v of Object.values(o)) walk(v);
  };
  walk(stages);
  return out;
}

/** A stage set's kernels' expansions (memoized by text in `memo`), with any over budget, and any break of the
 * capillary's structure (`tension`: the set's sigma > 0), named in `over`. */
function measure(stages: unknown, at: string, tension: boolean, memo: Map<string, number>, over: string[], largest: { size: number; at: string }): void {
  const kernels = kernelsOf(stages);
  for (const [label, k] of kernels) {
    let size = memo.get(k.code);
    if (size === undefined) { size = wgslExpansion(k.code, [k.entry]).get(k.entry)!; memo.set(k.code, size); }
    if (size > largest.size) Object.assign(largest, { size, at: `${at} ${label}` });
    if (size > KERNEL_BUDGET) over.push(`${at} ${label}: ${size.toExponential(2)} > ${KERNEL_BUDGET.toExponential(0)}`);
    // Without a surface tension uTransfer keeps its text (its call is dead: V_TENSION false).
    const calls = capillaryCalls(k.code), dead = !tension && label === "uTransfer" && k.code.includes("const V_TENSION:bool=false;");
    if (!dead && calls !== (label === "uCapillary" ? 1 : 0)) over.push(`${at} ${label}: ${calls} calls of nbfCapillary`);
  }
  if (!kernels.has("uTransfer")) over.push(`${at}: no uTransfer`);
  if (kernels.has("uCapillary") !== tension) over.push(`${at}: uCapillary ${tension ? "missing" : "without a surface tension"}`);
}

test("brick fluid-stage kernels stay within budget, the capillary kick in uCapillary alone, across the physics switches (tension, viscosity, APIC, statics; tiered and all h)", () => {
  const memo = new Map<string, number>(), over: string[] = [], largest = { size: 0, at: "" };
  let sets = 0;
  for (const tiered of [true, false]) for (const apic of [false, true]) for (const sigma of [0, 0.072]) for (const mu of [0, 0.001002]) for (const statics of [false, true]) {
    const layout = new BrickLayout({ lattice: [128, 64, 96], box: [120, 40, 88], f: 1024, c: 64, b: 16, k: 256, particles: 65536, apic });
    const stages = fluidStagesAt(tiered)({ layout, dt_s: 1 / 60, h_m: 0.02, gravity_mps2: [0, -9.81, 0], values: { volumeControlSeconds: 0, particleTransfer: apic ? "apic" : "flip" }, fluid: { viscosity_Pa_s: mu, density_kg_m3: 1000, surfaceTension_N_m: sigma }, statics });
    const at = `${tiered ? "tiered" : "all h"}${apic ? " apic" : ""}${sigma > 0 ? " tension" : ""}${mu > 0 ? " viscous" : ""}${statics ? " statics" : ""}`;
    measure(stages, at, sigma > 0, memo, over, largest);
    sets++;
  }
  console.log(`kernel expansion: ${sets} stage sets, ${memo.size} distinct kernels, largest ${largest.size.toExponential(2)} (${largest.at})`);
  assert.deepEqual(over, []);
});

test("the catalog's scenes with surface tension take the capillary kick in uCapillary alone, within budget (their layouts, statics and sources)", () => {
  const method = getMethod(METHOD), memo = new Map<string, number>(), over: string[] = [], largest = { size: 0, at: "" };
  let scenes = 0;
  for (const definition of SCENE_CATALOG) {
    let scene: ReturnType<typeof sceneDocument>;
    try { scene = sceneDocument(definition); } catch { continue; }
    if (!((scene.fluid?.surfaceTension_N_m ?? 0) > 0)) continue;
    const profile = definition.methodProfile, quality = profile?.methodId === METHOD ? profile.quality : "balanced";
    const values = resolveMethodValues(method, quality, { ...method.appDefaults, ...(profile?.methodId === METHOD ? profile.overrides : {}), engine: "brick" });
    if (brickEngineGaps(scene, values).length) continue;
    const s = brickSceneSetup(scene, values).setup!;
    scenes++;
    const walls = s.staticMask ? { ...s.staticMask.walls, ...(s.terrain ? { terrain: { base: 0, columns: s.terrain.columns } } : {}), ...(s.boundary ? { boundary: { base: 0 } } : {}) } : undefined;
    const statics = walls !== undefined && !s.staticsDeferred;
    const layout = new BrickLayout({ lattice: s.lattice, farPhi: s.farPhi, ...(s.box ? { box: s.box } : {}), ...(s.openTop ? { openTop: true } : {}), ...(s.openSides ? { openSides: true } : {}), ...s.capacities, apic: nbfParticleApic(values), ...(statics && (s.terrain || s.boundary) ? { wallView: true } : {}) });
    const stages = fluidStagesAt(true)({ layout, dt_s: s.dt_s, h_m: s.h_m, gravity_mps2: s.gravity_mps2, values, fluid: { density_kg_m3: s.density_kg_m3, viscosity_Pa_s: s.viscosity_Pa_s, surfaceTension_N_m: s.surfaceTension_N_m }, particles: { bandDepth: s.particleBandDepth }, sources: s.sources, ...(statics ? { statics: true, staticWalls: walls } : {}) } as never);
    measure(stages, definition.id, true, memo, over, largest);
  }
  console.log(`kernel expansion: ${scenes} catalog scenes with surface tension, largest ${largest.size.toExponential(2)} (${largest.at})`);
  assert.ok(scenes >= 10, `the catalog holds scenes with surface tension the brick engine runs (${scenes})`);
  assert.deepEqual(over, []);
});
