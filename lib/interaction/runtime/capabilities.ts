/**
 * Host capability plugins (docs/plans/games/PLAN.md, lane G's game kit).
 *
 * A behavior names what it needs from the host in `requiresHost`; the catalog refuses a plan whose host lacks one
 * ("Missing host capability"). The interaction host always offers `box3d`, offers `fluid-volume` while the scene's
 * fluid runs, and offers each capability its owner binds (InteractionHostOptions.capabilities). A behavior drives a
 * capability by enqueueing `{ kind: "host", capability, command, payload }`; the host checks the behavior declared
 * the capability, validates the payload here, and hands it to the binding. Unknown capabilities, commands and
 * payload shapes fail explicitly.
 *
 * - `solid-edit`: a local voxel stroke through the shared voxel-editor path (sessionToolHost + publishSolidPatches),
 *   so digging cuts exactly the surface that is drawn and keeps everything outside the stroke (AGENTS.md).
 * - `fluid-source`: the scene's inflow gate and aim (a live control on both engines), and adding a ball of liquid.
 * - `scene`: revert to the authored scene (a round's reset) or open another scene of the catalog (a level).
 * - `fluid-volume`: the liquid volume (m^3) inside authored boxes, measured by the fluid step itself; results come
 *   back as the behavior's `observations["fluid-volume"]`, by probe id.
 */
import type { Vec3 } from "../../core/model";
import type { JsonValue } from "../contracts";

export const BOX3D_CAPABILITY = "box3d";
export const FLUID_VOLUME_CAPABILITY = "fluid-volume";
export const SOLID_EDIT_CAPABILITY = "solid-edit";
export const FLUID_SOURCE_CAPABILITY = "fluid-source";
export const SCENE_CAPABILITY = "scene";

export type SolidEditCommand =
  | { readonly command: "sphere"; readonly operation: "clear" | "fill"; readonly center_m: Vec3; readonly radius_m: number; readonly materialId?: number }
  | { readonly command: "box"; readonly operation: "clear" | "fill"; readonly min_m: Vec3; readonly max_m: Vec3; readonly materialId?: number };
export type FluidSourceCommand =
  | { readonly command: "inflow"; readonly enabled: boolean; readonly center_m?: Vec3 }
  | { readonly command: "add"; readonly center_m: Vec3; readonly radius_m: number };
export type SceneCommand =
  | { readonly command: "revert" }
  | { readonly command: "open"; readonly sceneId: string };

/** The owner's side of a capability: apply one validated command. Asynchronous effects (a solid edit, a scene
 * reopened) land on a later tick; a binding that cannot apply a command reports it, which halts the run. */
export interface HostCapabilityBinding { execute(command: string, payload: JsonValue): void }
export type HostCapabilityBindings = Readonly<Record<string, HostCapabilityBinding>>;

const fail = (capability: string, why: string): never => { throw new Error(`Host capability ${capability}: ${why}`); };
const object = (capability: string, payload: JsonValue): Record<string, JsonValue> =>
  payload && typeof payload === "object" && !Array.isArray(payload) ? payload as Record<string, JsonValue> : fail(capability, "payload must be an object");
const vec = (capability: string, value: JsonValue | undefined, name: string): Vec3 => {
  const v = value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, JsonValue> : undefined;
  if (!v || ![v.x, v.y, v.z].every(n => typeof n === "number" && Number.isFinite(n))) fail(capability, `${name} must be a finite {x, y, z}`);
  return { x: v!.x as number, y: v!.y as number, z: v!.z as number };
};
const positive = (capability: string, value: JsonValue | undefined, name: string, max: number): number =>
  typeof value === "number" && value > 0 && value <= max ? value : fail(capability, `${name} must be in (0, ${max}]`);
const operation = (capability: string, value: JsonValue | undefined) =>
  value === "clear" || value === "fill" ? value : fail(capability, `operation must be "clear" or "fill"`);
const material = (capability: string, value: JsonValue | undefined) =>
  value === undefined ? {} : Number.isInteger(value) && (value as number) >= 0 && (value as number) < 256 ? { materialId: value as number } : fail(capability, "materialId must be an integer in [0, 256)");

/** A game stroke is a local edit: at most this extent a command (metres), never a whole-scene replacement. */
export const SOLID_EDIT_MAX_EXTENT_M = 4;

export function solidEditCommand(command: string, payload: JsonValue): SolidEditCommand {
  const c = SOLID_EDIT_CAPABILITY, p = object(c, payload);
  if (command === "sphere") return { command, operation: operation(c, p.operation), center_m: vec(c, p.center_m, "center_m"), radius_m: positive(c, p.radius_m, "radius_m", SOLID_EDIT_MAX_EXTENT_M / 2), ...material(c, p.materialId) };
  if (command === "box") {
    const min_m = vec(c, p.min_m, "min_m"), max_m = vec(c, p.max_m, "max_m");
    for (const axis of ["x", "y", "z"] as const) {
      const extent = max_m[axis] - min_m[axis];
      if (!(extent > 0 && extent <= SOLID_EDIT_MAX_EXTENT_M)) fail(c, `box extent along ${axis} must be in (0, ${SOLID_EDIT_MAX_EXTENT_M}] m`);
    }
    return { command, operation: operation(c, p.operation), min_m, max_m, ...material(c, p.materialId) };
  }
  return fail(c, `unknown command ${JSON.stringify(command)}`);
}

export function fluidSourceCommand(command: string, payload: JsonValue): FluidSourceCommand {
  const c = FLUID_SOURCE_CAPABILITY, p = object(c, payload);
  if (command === "inflow") {
    if (typeof p.enabled !== "boolean") fail(c, "enabled must be a boolean");
    return { command, enabled: p.enabled as boolean, ...(p.center_m !== undefined ? { center_m: vec(c, p.center_m, "center_m") } : {}) };
  }
  if (command === "add") return { command, center_m: vec(c, p.center_m, "center_m"), radius_m: positive(c, p.radius_m, "radius_m", 1) };
  return fail(c, `unknown command ${JSON.stringify(command)}`);
}

export function sceneCommand(command: string, payload: JsonValue): SceneCommand {
  const c = SCENE_CAPABILITY;
  if (command === "revert") return { command };
  if (command === "open") {
    const p = object(c, payload);
    return typeof p.sceneId === "string" && p.sceneId ? { command, sceneId: p.sceneId } : fail(c, "sceneId must be a scene id");
  }
  return fail(c, `unknown command ${JSON.stringify(command)}`);
}

/** At most this many probes a behavior, and the box limits, so a sensor stays a sensor. */
export const FLUID_VOLUME_MAX_PROBES = 16;
export interface FluidVolumeProbeCommand { readonly id: string; readonly min_m: Vec3; readonly max_m: Vec3 }
/** `probe` asks this tick's fluid step to measure one box; the payload names it `id` (unique within the behavior). */
export function fluidVolumeCommand(command: string, payload: JsonValue): FluidVolumeProbeCommand {
  const c = FLUID_VOLUME_CAPABILITY;
  if (command !== "probe") return fail(c, `unknown command ${JSON.stringify(command)}`);
  const p = object(c, payload);
  if (typeof p.id !== "string" || !/^[A-Za-z0-9_.-]{1,64}$/.test(p.id)) fail(c, "id must be 1-64 characters of [A-Za-z0-9_.-]");
  const min_m = vec(c, p.min_m, "min_m"), max_m = vec(c, p.max_m, "max_m");
  if (!(["x", "y", "z"] as const).every(a => max_m[a] > min_m[a])) fail(c, "max_m must exceed min_m on every axis");
  return { id: p.id as string, min_m, max_m };
}

/** The payload validators of the capabilities the kit defines; a bound capability outside this list validates itself. */
export const KIT_CAPABILITY_COMMANDS: Readonly<Record<string, (command: string, payload: JsonValue) => unknown>> = {
  [SOLID_EDIT_CAPABILITY]: solidEditCommand,
  [FLUID_SOURCE_CAPABILITY]: fluidSourceCommand,
  [SCENE_CAPABILITY]: sceneCommand,
  [FLUID_VOLUME_CAPABILITY]: fluidVolumeCommand,
};
