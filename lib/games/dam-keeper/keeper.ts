/**
 * Bub the dam keeper: the pool robot's body (a character capsule with Bub's Blender skin) driven by four keys, and
 * two mouse buttons for the work. WASD or the arrows walk him relative to the screen (up walks away from the camera)
 * and he turns to face the way he walks: the character motor's world-frame command (lib/games/kit/controls.ts).
 * Left click patches: a stone sphere filled at the pointer's nearest visible surface, if it is within Bub's reach
 * and grows into no body; the patch is also sent on the `patch` output, for the leaks to judge. Right click throws
 * the nearest sandbag within pick-up reach on a ballistic arc to the pointer's surface (an impulse on its body).
 * The `cursor` output says what a click under the pointer would do, or why it would not (out of reach).
 */
import type { BehaviorPlugin, BehaviorTickContext, BodySnapshot, EntityKindPlugin, JsonValue } from "../../interaction/contracts";
import type { PhysicsBehaviorFactory } from "../../interaction/runtime/physics";
import { BOX3D_CAPABILITY, SOLID_EDIT_CAPABILITY } from "../../interaction/runtime/capabilities";
import type { Vec3 } from "../../core/model";
import { changePublisher, CURSOR_REPRESENTATION, gameEditor, gameSchema, MOVE_BINDINGS, num, pressed, screenMove, str, type GameCursor, type SettingRule } from "../kit";
import { PATCH_REPRESENTATION } from "./leaks";

export const KEEPER_KIND = "dam.keeper";
export const KEEPER_BEHAVIOR = "dam.keeper";
const GRAVITY = 9.80665;
const rules: Record<string, SettingRule> = {
  radius: { min: 0.03, max: 1 }, height: { min: 0.1, max: 3 }, speed: { min: 0.1, max: 10 }, turnRate: { min: 0.1, max: 10 },
  acceleration: { min: 1, max: 100 }, density: { min: 100, max: 3000 }, stepHeight: { min: 0, max: 0.5 }, maxSlope: { min: 0, max: 80 },
  reach: { min: 0.1, max: 5 }, patchRadius: { min: 0.03, max: 0.5 }, material: { min: 1, max: 255 }, interval_s: { min: 0, max: 2 },
  pickup: { min: 0.1, max: 3 }, bags: { maxLength: 400 }, bagMass_kg: { min: 0.01, max: 100 }, throwRange: { min: 0.1, max: 10 },
};
// turnRate is kept for saved documents: the motor now turns Bub toward the way he walks.
const schema = gameSchema({ radius: 0.07, height: 0.28, speed: 0.8, turnRate: 2.6, acceleration: 12, density: 650, stepHeight: 0.06, maxSlope: 50,
  reach: 0.9, patchRadius: 0.13, material: 2, interval_s: 0.25, pickup: 0.6, bags: "", bagMass_kg: 1.97, throwRange: 2.5 }, rules);

export const keeperBehavior: BehaviorPlugin = {
  id: KEEPER_BEHAVIOR, schema, editor: gameEditor("Dam keeper", "Dam Keeper", 0, schema, rules),
  provides: ["transform", "controllable"], requiresHost: [BOX3D_CAPABILITY, SOLID_EDIT_CAPABILITY], phases: [{ phase: "intent" }],
  outputs: [{ id: "patch", representation: PATCH_REPRESENTATION, lifetime: "frame" }, { id: "cursor", representation: CURSOR_REPRESENTATION, lifetime: "frame" }],
  actions: [
    { id: "move", label: "Walk", kind: "axis2", bindings: MOVE_BINDINGS },
    { id: "patch", label: "Patch", kind: "button", bindings: [{ device: "pointer-button", button: 0, value: true }] },
    { id: "throw", label: "Throw sandbag", kind: "button", bindings: [{ device: "pointer-button", button: 2, value: true }] },
  ],
};
export const keeperKind: EntityKindPlugin = {
  id: KEEPER_KIND, schema, editor: { ...gameEditor("Bub · dam keeper", "Dam Keeper", 0, schema, rules), hint: "WASD or the arrows walk (up the screen walks away from you), left click patches, right click throws a sandbag." },
  placement: { alignment: "upright", overlap: "reject" }, requires: ["transform", "controllable"],
  preview: config => ({ shape: "capsule", radius_m: num(config, "radius"), height_m: num(config, "height") }),
  compose: config => [{ id: "keeper", type: KEEPER_BEHAVIOR, version: schema.version, config }],
};

const sub = (a: Vec3, b: Vec3) => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z });
const len = (a: Vec3) => Math.hypot(a.x, a.y, a.z);

/** Where a patch lands, or why it cannot: no surface under the pointer (no reason), beyond reach, or into a body. */
export function patchAt(ctx: Pick<BehaviorTickContext, "pointer" | "snapshot" | "entity">, config: Record<string, unknown>): { readonly at: Vec3 } | { readonly why: string } {
  const hit = ctx.pointer?.hit, me = ctx.snapshot.bodies.find(b => b.entityId === ctx.entity.id);
  if (!hit || !me) return { why: "" };
  const c = config as Record<string, number>, r = c.patchRadius!, at = hit.point_m;
  if (len(sub(at, me.transform.position_m)) > c.reach!) return { why: "Too far to patch: walk closer" };
  // The sphere (and a centimetre) must miss Bub's own capsule (upright: the character motor keeps it so) and every
  // other body's bounds (Box3D's loose bounds: conservative); filled stone around a body would embed it.
  const p = me.transform.position_m, segment = Math.max(0, c.height! / 2 - c.radius!);
  const along = Math.max(-segment, Math.min(segment, at.y - p.y));
  if (Math.hypot(at.x - p.x, at.y - p.y - along, at.z - p.z) < r + c.radius! + 0.01) return { why: "Too close to Bub" };
  for (const body of ctx.snapshot.bodies) {
    if (body === me) continue;
    const b = body.bounds_m, gap = (a: "x" | "y" | "z") => Math.max(b.min[a] - at[a], 0, at[a] - b.max[a]);
    if (Math.hypot(gap("x"), gap("y"), gap("z")) < r + 0.01) return { why: "Something is in the way" };
  }
  return { at: { ...at } };
}
/** Where a patch lands, or undefined: no surface under the pointer, beyond reach, or into a body. */
export function patchCentre(ctx: Pick<BehaviorTickContext, "pointer" | "snapshot" | "entity">, config: Record<string, unknown>): Vec3 | undefined {
  const result = patchAt(ctx, config);
  return "at" in result ? result.at : undefined;
}

/** The velocity that carries a body from `from` to `to` under gravity in a flight time set by the distance. */
export function throwVelocity(from: Vec3, to: Vec3): Vec3 {
  const d = sub(to, from), T = Math.min(0.9, Math.max(0.35, len(d) / 3));
  return { x: d.x / T, y: d.y / T + 0.5 * GRAVITY * T, z: d.z / T };
}

/** The nearest named sandbag within pick-up reach of the keeper. */
export function nearestBag(bodies: readonly BodySnapshot[], bags: readonly string[], at: Vec3, pickup: number): BodySnapshot | undefined {
  let best: BodySnapshot | undefined, distance = pickup;
  for (const body of bodies) if (bags.includes(body.entityId)) {
    const d = len(sub(body.transform.position_m, at));
    if (d <= distance) { best = body; distance = d; }
  }
  return best;
}

/** What a click under the pointer would do: patch there (or why not), and throw the sandbag Bub can reach. */
export function keeperCursor(ctx: Pick<BehaviorTickContext, "pointer" | "snapshot" | "entity">, config: Record<string, unknown>): GameCursor | undefined {
  if (!ctx.pointer?.hit) return undefined;
  const c = config as Record<string, number | string>, patch = patchAt(ctx, config), me = ctx.snapshot.bodies.find(b => b.entityId === ctx.entity.id);
  const target = ctx.pointer.hit.point_m, bags = String(c.bags).split(",").filter(Boolean);
  const bag = me && len(sub(target, me.transform.position_m)) <= Number(c.throwRange) ? nearestBag(ctx.snapshot.bodies, bags, me.transform.position_m, Number(c.pickup)) : undefined;
  const parts = ["at" in patch ? "Click: patch" : patch.why, bag ? "Right-click: throw sandbag" : ""].filter(Boolean);
  return parts.length ? { state: "at" in patch || bag ? "ready" : "blocked", label: parts.join(" · ") } : undefined;
}

export const keeperRuntime: PhysicsBehaviorFactory = {
  type: KEEPER_BEHAVIOR,
  body: e => ({ shape: { shape: "capsule", radius_m: num(e.config, "radius"), height_m: num(e.config, "height") }, motion: "dynamic",
    density: num(e.config, "density"), friction: 0.15, appearance: "bub",
    character: { speed: num(e.config, "speed"), jumpHeight: 0, acceleration: num(e.config, "acceleration"), maxSlope: num(e.config, "maxSlope"), stepHeight: num(e.config, "stepHeight") } }),
  create: entity => {
    let wait = 0;
    const publish = changePublisher();
    return { tick: (_phase, ctx) => {
      const c = ctx.behavior.config, mine = ctx.input.actions.filter(a => a.entityId === entity.id && a.behaviorId === ctx.behavior.id);
      const move = mine.find(a => a.actionId === "move")?.value;
      const stick: [number, number] = Array.isArray(move) ? [move[0]!, move[1]!] : [0, 0];
      // No turn: the motor faces Bub along his walk.
      ctx.enqueue({ kind: "character-move", entityId: entity.id, velocity_m_s: screenMove(stick, ctx.camera, num(c, "speed")), jump: false });
      publish(ctx, "cursor", (keeperCursor(ctx, c) ?? null) as unknown as JsonValue);
      wait -= ctx.dt_s;
      if (wait > 0) return;
      if (pressed(ctx, "patch")) {
        const at = patchCentre(ctx, c);
        if (at) {
          wait = num(c, "interval_s");
          const radius = num(c, "patchRadius");
          ctx.enqueue({ kind: "host", capability: SOLID_EDIT_CAPABILITY, command: "sphere", payload: { operation: "fill", center_m: { ...at }, radius_m: radius, materialId: num(c, "material") } });
          ctx.emit("patch", { ...at, radius });
        }
      } else if (pressed(ctx, "throw")) {
        const me = ctx.snapshot.bodies.find(b => b.entityId === entity.id), target = ctx.pointer?.hit?.point_m;
        const bag = me && target && len(sub(target, me.transform.position_m)) <= num(c, "throwRange")
          ? nearestBag(ctx.snapshot.bodies, str(c, "bags").split(",").filter(Boolean), me.transform.position_m, num(c, "pickup")) : undefined;
        if (bag && target) {
          wait = num(c, "interval_s");
          const v = throwVelocity(bag.transform.position_m, target), u = bag.linearVelocity_m_s, m = num(c, "bagMass_kg");
          ctx.enqueue({ kind: "impulse", bodyId: bag.bodyId, bodyGeneration: bag.bodyGeneration,
            linear_N_s: { x: m * (v.x - u.x), y: m * (v.y - u.y), z: m * (v.z - u.z) }, angular_N_m_s: { x: 0, y: 0, z: 0 } });
        }
      }
    }, dispose() {} };
  },
};
