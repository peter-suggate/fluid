/**
 * NB-FLIP's engine switch (lane E). The narrow-band-flip method id takes
 * `engine: "auto" | "uniform" | "brick"`:
 * - "auto" (the default, the user's direction 2026-11-17) runs the brick
 *   engine where the scene has no gaps, and the old engine otherwise;
 * - "uniform" runs the old engine;
 * - "brick" runs the brick engine in lib/methods/narrow-band/, and refuses
 *   a scene with gaps, naming every gap.
 * The solver's info.nbEngine names the engine that ran, and for the old
 * engine under "auto", the first gap. The gaps are:
 * - the scene's (brick-scene.ts brickSceneSetup: a feature the engine does not
 *   read yet, such as an open world's moving window; no scene list, every
 *   other scene runs on the brick engine, 2026-11-18);
 * - the lanes': F's stages and P's solver register in their own files
 *   (brick-fluid-stages.ts, brick-pressure-solver.ts). The bring-up CG never
 *   registers.
 */
import { brickSkinSpec } from "./brick-detail-skin";
import { brickDetailSpecs } from "./brick-detail";
import type { SceneDescription } from "../../core/model";
import type { GPUQuality } from "../../core/gpu-quality";
import { fluidLatticeFarPhi } from "../../core/initial-liquid-lattice";
import { BrickLayout } from "./brick-abi";
import { brickFluidStages } from "./brick-fluid-stages";
import { brickPressureSolver } from "./brick-pressure-solver";
import type { PressureSolverFactory } from "./brick-pressure-slot";
import { brickSceneSetup } from "./brick-scene";
import { BrickNBFlipSolver } from "./brick-solver";
import type { BrickStagesFactory } from "./brick-stages";
import type { NBEngineStatus } from "../../core/webgpu-eulerian";
import type { BrickCensusHold } from "./brick-census.wgsl";

export const NB_ENGINES = ["auto", "uniform", "brick"] as const;
export type NBEngine = typeof NB_ENGINES[number];

export const nbEngine = (value: unknown): NBEngine => {
  if (value === undefined || value === "auto") return "auto";
  if (value === "uniform" || value === "brick") return value;
  throw new Error(`NB-FLIP: unknown engine ${JSON.stringify(value)} (expected ${NB_ENGINES.join(" or ")})`);
};

/** The registered lane stages and solver (lane-owned registration files), or what is missing. */
export function brickEngineLanes(fluid: BrickStagesFactory | undefined = brickFluidStages, pressure: PressureSolverFactory | undefined = brickPressureSolver): string[] {
  const gaps: string[] = [];
  if (!fluid) gaps.push("lane F's stages (particles, level set, velocity) are not registered (brick-fluid-stages.ts)");
  if (!pressure) gaps.push("lane P's pressure solver is not registered (brick-pressure-solver.ts)");
  return gaps;
}

/** Why the brick engine cannot run this scene yet; empty when it can. */
export function brickEngineGaps(scene: SceneDescription, values: Readonly<Record<string, unknown>> = {}): string[] {
  return [...brickSceneSetup(scene, values).gaps, ...brickEngineLanes()];
}

/** The refusal for a scene the brick engine cannot run, naming every gap. */
export function brickEngineRefusal(scene: SceneDescription, values: Readonly<Record<string, unknown>> = {}): Error {
  const gaps = brickEngineGaps(scene, values);
  return new Error(`NB-FLIP brick engine cannot run scene "${scene.sceneId ?? "(unnamed)"}": ${gaps.join("; ")}. Run it with engine "uniform".`);
}

/** The engine a scene runs on: "auto" takes brick exactly when the scene has no gaps. */
export function nbEngineChoice(scene: SceneDescription, values: Readonly<Record<string, unknown>> = {}): NBEngineStatus {
  const requested = nbEngine(values.engine);
  if (requested !== "auto") return { requested, ran: requested };
  const gaps = brickEngineGaps(scene, values);
  return gaps.length ? { requested, ran: "uniform", gap: gaps[0], gaps: gaps.length } : { requested, ran: "brick" };
}

/** The status line: the engine that ran, and why "auto" did not take brick. */
export const nbEngineStatusText = (s: NBEngineStatus) =>
  s.ran === "brick" ? `Brick${s.requested === "auto" ? " (auto)" : ""}`
    : `Uniform${s.requested === "auto" ? ` (auto: ${s.gap}${(s.gaps ?? 1) > 1 ? `; ${s.gaps! - 1} more` : ""})` : ""}`;

/** The method's Tier census choice over the scene's fluid.brickTiers.census; "scene" (or absent) keeps the scene's. */
export function withTierCensus(scene: SceneDescription, choice: unknown): SceneDescription {
  if (choice !== "default" && choice !== "splash" && choice !== "splashFast") return scene;
  return { ...scene, fluid: { ...scene.fluid, brickTiers: { ...scene.fluid.brickTiers, census: choice } } };
}

/** The app's brick solver for a scene, or the explicit refusal. */
/** `test` is test and diagnostic only (BrickSolverOptions.censusHold); no scene passes it. */
export async function createBrickSolver(device: GPUDevice, authored: SceneDescription, values: Readonly<Record<string, unknown>>, quality: GPUQuality, test: { readonly censusHold?: BrickCensusHold } = {}): Promise<BrickNBFlipSolver> {
  const scene = withTierCensus(authored, values.tierCensus);
  const { setup, gaps } = brickSceneSetup(scene, values), lanes = brickEngineLanes();
  if (!setup || gaps.length || lanes.length || !brickFluidStages || !brickPressureSolver) throw new Error(`NB-FLIP brick engine cannot run scene "${scene.sceneId ?? "(unnamed)"}": ${[...gaps, ...lanes].join("; ")}. Run it with engine "uniform".`);
  const stages = brickFluidStages, solver = brickPressureSolver;
  const probe = solver(new BrickLayout({ lattice: setup.lattice, farPhi: setup.farPhi, ...setup.capacities }));
  if (probe.bringUp) throw new Error("NB-FLIP brick engine: the registered pressure solver is the bring-up CG, which no scene may run (coordinator ruling, 2026-11-15)");
  const detail = brickDetailSpecs(scene, setup, values);
  const skin = brickSkinSpec(scene, (setup.presentCells ?? setup.lattice) as unknown as [number, number, number], setup.origin_m, fluidLatticeFarPhi(scene));
  return BrickNBFlipSolver.create(device, { setup, stages, solver, values, quality, farPhi_m: fluidLatticeFarPhi(scene), ...(test.censusHold ? { censusHold: test.censusHold } : {}), rigid: scene, ...(detail.length ? { detail } : {}), ...(skin ? { skin } : {}), ...(scene.fluid.brickPools?.mesh !== undefined ? { surfaceVertices: scene.fluid.brickPools.mesh } : {}), ...(scene.fluid.brickPools?.present !== undefined ? { presentBlocks: scene.fluid.brickPools.present } : {}) });
}
