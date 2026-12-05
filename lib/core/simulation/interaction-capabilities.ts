/**
 * The controller's host capability bindings (lib/interaction/runtime/capabilities.ts): what a game behavior's
 * `{ kind: "host" }` command does in the app.
 *
 * - solid-edit: one stroke through the pane's voxel-editor host (sessionToolHost + publishSolidPatches), exactly the
 *   path a pen stroke and a Broadside impact take: the renderer preflights it live, the document records it, and the
 *   interaction host folds the new solids into Box3D (replaceScene's solid-only path). Strokes asked for while one is
 *   still being accepted are merged into the next publish, so a held dig never queues a backlog.
 * - fluid-source: the scene's inflow gate and aim as a runtime control (no reset, no history), or a live ball of
 *   liquid through the fluid driver.
 * - scene: revert to the authored scene (the round's reset) or open another catalog scene (the next level), after
 *   the step that asked has finished.
 */
import type { SceneDescription } from "../model";
import { sceneCellSizes_m } from "../scene-lattice";
import type { SolidWorldCoordinate as Cell, SolidWorldVoxelPatch } from "../solid-world";
import { subcellEllipsoidPatch } from "../solid-patch/ellipsoid-bounds";
import { DEFAULT_VOXEL_MATERIAL_ID } from "../voxel-palette";
import type { InteractionFluidDriver } from "../../interaction/runtime/physics";
import { FLUID_SOURCE_CAPABILITY, SCENE_CAPABILITY, SOLID_EDIT_CAPABILITY, fluidSourceCommand, sceneCommand, solidEditCommand,
  type HostCapabilityBindings, type SolidEditCommand } from "../../interaction/runtime/capabilities";

/** A stroke's patches in the scene's voxel frame (cells from the container's -x, floor, -z corner). */
export function solidEditPatches(scene: SceneDescription, edit: SolidEditCommand): SolidWorldVoxelPatch[] {
  const cell = sceneCellSizes_m(scene), origin = [-scene.container.width_m / 2, 0, -scene.container.depth_m / 2];
  const axes = ["x", "y", "z"] as const;
  const keep = edit.operation === "clear" ? { affectsScenery: true } : { materialId: edit.materialId ?? DEFAULT_VOXEL_MATERIAL_ID };
  if (edit.command === "sphere") {
    // Eighth-cell centres, as the pen's nib: no whole-voxel stair steps, no new operand for every pointer jitter.
    const centre = axes.map((a, i) => Math.round((edit.center_m[a] - origin[i]!) / cell[i]! * 8) / 8);
    const radius = axes.map((_, i) => edit.radius_m / cell[i]!);
    return [{ ...subcellEllipsoidPatch(centre.map((v, i) => v - radius[i]!) as unknown as Cell, centre.map((v, i) => v + radius[i]!) as unknown as Cell, edit.operation), ...keep }];
  }
  const minimum = axes.map((a, i) => Math.round((edit.min_m[a] - origin[i]!) / cell[i]!)) as unknown as Cell;
  const maximumExclusive = axes.map((a, i) => Math.max(minimum[i]! + 1, Math.round((edit.max_m[a] - origin[i]!) / cell[i]!))) as unknown as Cell;
  return [{ operation: edit.operation, minimum, maximumExclusive, ...keep }];
}

export interface InteractionCapabilityHost {
  scene(): SceneDescription;
  /** Publish patches as one recorded solid edit (sessionToolHost + publishSolidPatches); resolves when written. */
  publishSolid(label: string, base: SceneDescription, patches: readonly SolidWorldVoxelPatch[]): Promise<unknown>;
  applyRuntimeControl(patch: Partial<SceneDescription>): void;
  fluid(): InteractionFluidDriver | undefined;
  revert(): void;
  open(sceneId: string): void;
  sceneExists(sceneId: string): boolean;
  /** A capability that failed after the command was admitted: the run stops and says why. */
  fail(reason: string): void;
}

export function interactionCapabilityBindings(host: InteractionCapabilityHost): HostCapabilityBindings {
  let queued: SolidWorldVoxelPatch[] = [], inFlight = false;
  const flushSolid = () => {
    if (inFlight || queued.length === 0) return;
    const base = host.scene(), patches = queued;
    queued = []; inFlight = true;
    host.publishSolid("Game edit", base, patches).catch(error => host.fail(`Game edit refused: ${error instanceof Error ? error.message : String(error)}`))
      .finally(() => { inFlight = false; flushSolid(); });
  };
  const later = (run: () => void) => setTimeout(run, 0);
  return {
    [SOLID_EDIT_CAPABILITY]: { execute: (command, payload) => {
      queued.push(...solidEditPatches(host.scene(), solidEditCommand(command, payload)));
      flushSolid();
    } },
    [FLUID_SOURCE_CAPABILITY]: { execute: (command, payload) => {
      const c = fluidSourceCommand(command, payload);
      if (c.command === "add") {
        const fluid = host.fluid();
        if (!fluid?.editFluid) throw new Error("Host capability fluid-source: this pane's fluid takes no live edit");
        void fluid.editFluid({ operation: "add", shape: "ball", center_m: c.center_m, radius_m: c.radius_m })
          .then(result => { if (!result.accepted) host.fail(`Fluid source refused: ${result.reason ?? "no reason given"}`); },
            error => host.fail(`Fluid source failed: ${error instanceof Error ? error.message : String(error)}`));
        return;
      }
      const scene = host.scene(), inflow = scene.fluid.inflow;
      if (!inflow) throw new Error("Host capability fluid-source: the scene has no inflow to gate");
      const next = { ...inflow, enabled: c.enabled, ...(c.center_m ? { center_m: c.center_m } : {}) };
      if (JSON.stringify(next) !== JSON.stringify(inflow)) host.applyRuntimeControl({ fluid: { ...scene.fluid, inflow: next } });
    } },
    [SCENE_CAPABILITY]: { execute: (command, payload) => {
      const c = sceneCommand(command, payload);
      if (c.command === "open" && !host.sceneExists(c.sceneId)) throw new Error(`Host capability scene: no scene ${JSON.stringify(c.sceneId)} in this build`);
      // After the step that asked: the reset rebuilds the very host that is stepping.
      later(() => c.command === "revert" ? host.revert() : host.open(c.sceneId));
    } },
  };
}
