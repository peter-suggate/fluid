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
 * - `fluid-source`: the scene's inflow gate and aim, run state the interaction host carries on its fluid steps
 *   (FluidStepRequest.inflow, never the document), and a ball of liquid added through the owner's binding.
 * - `scene`: revert to the authored scene (a round's reset) or open another scene of the catalog (a level).
 * - `fluid-volume`: the liquid volume (m^3) inside authored boxes, measured by the fluid step itself; results come
 *   back as the behavior's `observations["fluid-volume"]`, by probe id.
 * - `body-cut` (lane B): a ballistic shot that opens a local cut in the moving hull it lands on (BodyCutShot); offered
 *   with Box3D, its hits come back as `observations["body-cut"]`.
 * - `cloth` (lane N): the scene's cloth runs coupled to the world (lib/cloth/coupling.ts): attachments to moving bodies,
 *   two-way contact with Box3D's moving bodies, and the water's drag and buoyancy. Offered when the scene's cloth has
 *   attachments or water terms; it takes no commands yet (the cloth's behaviour is its document).
 */
import type { Vec3 } from "../../core/model";
import type { JsonValue } from "../contracts";

export const BOX3D_CAPABILITY = "box3d";
export const FLUID_VOLUME_CAPABILITY = "fluid-volume";
export const SOLID_EDIT_CAPABILITY = "solid-edit";
export const FLUID_SOURCE_CAPABILITY = "fluid-source";
export const SCENE_CAPABILITY = "scene";
/** Local cuts on a moving hull (BodyRecipe.cuts): the host flies a shot and opens the hull where it lands. */
export const BODY_CUT_CAPABILITY = "body-cut";
/** The scene's cloth coupled to the interactive world (attachments, contact with moving bodies, water). */
export const CLOTH_CAPABILITY = "cloth";

export type SolidEditCommand =
  | { readonly command: "sphere"; readonly operation: "clear" | "fill"; readonly center_m: Vec3; readonly radius_m: number; readonly materialId?: number }
  | { readonly command: "box"; readonly operation: "clear" | "fill"; readonly min_m: Vec3; readonly max_m: Vec3; readonly materialId?: number };
export type FluidSourceCommand =
  | { readonly command: "inflow"; readonly enabled: boolean; readonly center_m?: Vec3 }
  | { readonly command: "add"; readonly center_m: Vec3; readonly radius_m: number };
export type SceneCommand =
  | { readonly command: "revert" }
  | { readonly command: "open"; readonly sceneId: string };

/** A ballistic shot under the scene's gravity, flown against Box3D's shapes from `origin_m` for at most `flight_s`; it
 * stops at the water (`surface_y_m`) or the first body it meets, and where that body is a hull it opens an
 * axis-aligned (body-local) cube of half-size `radius_m` about the hit, through the shared cut path (the fluid's
 * boundary and the drawn surface open together). `exclude` is the firing hull. */
export interface BodyCutShot { readonly command: "shot"; readonly origin_m: Vec3; readonly velocity_m_s: Vec3; readonly radius_m: number; readonly flight_s: number; readonly surface_y_m?: number; readonly exclude?: string }
/** What a shot did, reported as the behavior's `observations["body-cut"]` on its next tick. `full`: the hull it struck
 * already held BODY_CUT_CAPACITY cuts (authored and shot), so this one opened nothing. */
export interface BodyCutHit { readonly hull?: string; readonly entityId?: string; readonly point_m: Vec3; readonly time_s: number; readonly full?: true }
export const BODY_CUT_MAX_RADIUS_M = 1;
export const BODY_CUT_MAX_FLIGHT_S = 6;
export function bodyCutCommand(command: string, payload: JsonValue): BodyCutShot {
  const c = BODY_CUT_CAPABILITY, p = object(c, payload);
  if (command !== "shot") return fail(c, `unknown command ${JSON.stringify(command)}`);
  if (p.exclude !== undefined && typeof p.exclude !== "string") fail(c, "exclude must be an entity id");
  if (p.surface_y_m !== undefined && !(typeof p.surface_y_m === "number" && Number.isFinite(p.surface_y_m))) fail(c, "surface_y_m must be finite");
  return { command, origin_m: vec(c, p.origin_m, "origin_m"), velocity_m_s: vec(c, p.velocity_m_s, "velocity_m_s"), radius_m: positive(c, p.radius_m, "radius_m", BODY_CUT_MAX_RADIUS_M),
    flight_s: positive(c, p.flight_s, "flight_s", BODY_CUT_MAX_FLIGHT_S), ...(p.surface_y_m !== undefined ? { surface_y_m: p.surface_y_m as number } : {}), ...(p.exclude !== undefined ? { exclude: p.exclude as string } : {}) };
}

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
  [BODY_CUT_CAPABILITY]: bodyCutCommand,
  [CLOTH_CAPABILITY]: (command: string) => fail(CLOTH_CAPABILITY, `unknown command ${JSON.stringify(command)}`),
};
