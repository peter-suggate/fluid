/**
 * The digger: the player's hands on the hillside. It has no body; it reads the pointer's nearest visible surface
 * (ctx.pointer, the editor's own query) and turns a held button into local voxel strokes through the `solid-edit`
 * host capability. Left drag digs a sphere out of whatever is drawn under the pointer; right drag, or Shift with the
 * left drag (a trackpad has no comfortable right drag), builds a stone sphere onto it. The `cursor` output says
 * which a click would do where the pointer is, or why it would not (outside the dig area, bedrock, a body). Strokes stay inside the authored dig area and above its bedrock, walls never grow into a body, and strokes are spaced
 * along the drag so a held button is a channel, not a flood of edits. A drag works level from where it starts: a dig never
 * goes below its first stroke's centre and a wall never rises above it, so a drag cannot chase its own crater down (or
 * climb its own wall) and the channel one drag cuts is one spade deep. Drag again to dig deeper.
 */
import type { BehaviorPlugin, BehaviorTickContext, EntityKindPlugin, JsonValue } from "../../interaction/contracts";
import type { PhysicsBehaviorFactory } from "../../interaction/runtime/physics";
import { SOLID_EDIT_CAPABILITY } from "../../interaction/runtime/capabilities";
import type { Vec3 } from "../../core/model";
import { changePublisher, CURSOR_REPRESENTATION, gameEditor, gameSchema, held, num, type GameCursor, type SettingRule } from "../kit";

export const DIGGER_KIND = "canal.digger";
export const DIGGER_BEHAVIOR = "canal.digger";
const rules: Record<string, SettingRule> = {
  digRadius: { min: 0.03, max: 0.5 }, buildRadius: { min: 0.03, max: 0.5 }, spacing: { min: 0.01, max: 0.5 }, interval_s: { min: 0, max: 1 },
  minX: { min: -50, max: 50 }, maxX: { min: -50, max: 50 }, minZ: { min: -50, max: 50 }, maxZ: { min: -50, max: 50 },
  bedrockY: { min: 0, max: 50 }, maxY: { min: 0, max: 50 }, material: { min: 1, max: 255 },
};
const schema = gameSchema({ digRadius: 0.11, buildRadius: 0.08, spacing: 0.05, interval_s: 0.05,
  minX: -1, maxX: 1, minZ: -1, maxZ: 1, bedrockY: 0.1, maxY: 2, material: 2 }, rules);

export const diggerBehavior: BehaviorPlugin = {
  id: DIGGER_BEHAVIOR, schema, editor: gameEditor("Digger", "Canal Digger", 0, schema, rules),
  provides: ["controllable"], requiresHost: [SOLID_EDIT_CAPABILITY], phases: [{ phase: "before-physics" }],
  outputs: [{ id: "cursor", representation: CURSOR_REPRESENTATION, lifetime: "frame" }],
  actions: [
    { id: "dig", label: "Dig", kind: "button", bindings: [{ device: "pointer-button", button: 0, value: true }] },
    { id: "build", label: "Build wall", kind: "button", bindings: [{ device: "pointer-button", button: 2, value: true }] },
    // Held with the left button, the dig builds instead.
    { id: "buildMode", label: "Build instead", kind: "button", bindings: [{ device: "keyboard", code: "ShiftLeft", value: true }, { device: "keyboard", code: "ShiftRight", value: true }] },
  ],
};
export const diggerKind: EntityKindPlugin = {
  id: DIGGER_KIND, schema, editor: gameEditor("Digger", "Canal Digger", 0, schema, rules),
  placement: { alignment: "upright", overlap: "allow" },
  preview: () => ({ shape: "sphere", radius_m: 0.05 }),
  compose: config => [{ id: "digger", type: DIGGER_BEHAVIOR, version: schema.version, config }],
};

/**
 * Where a stroke lands, or why it does not: outside the dig area, below bedrock (a dig), or touching a body (a wall).
 * `level` is the drag's first centre height: a dig is held at or above it and a wall at or below it.
 */
export function strokeCentre(ctx: Pick<BehaviorTickContext, "pointer" | "snapshot">, config: Record<string, unknown>, build: boolean, level?: number): Vec3 | undefined {
  const result = strokeAt(ctx, config, build, level);
  return "at" in result ? result.at : undefined;
}
/** strokeCentre, with the reason a stroke cannot land (empty when no surface is under the pointer). */
export function strokeAt(ctx: Pick<BehaviorTickContext, "pointer" | "snapshot">, config: Record<string, unknown>, build: boolean, level?: number): { readonly at: Vec3 } | { readonly why: string } {
  const hit = ctx.pointer?.hit;
  if (!hit) return { why: "" };
  const c = config as Record<string, number>, r = build ? c.buildRadius! : c.digRadius!;
  // A wall grows out of the surface; a dig is centred on it.
  const at = build ? { x: hit.point_m.x + hit.normal.x * r * 0.6, y: hit.point_m.y + hit.normal.y * r * 0.6, z: hit.point_m.z + hit.normal.z * r * 0.6 } : { ...hit.point_m };
  if (level !== undefined) at.y = build ? Math.min(at.y, level) : Math.max(at.y, level);
  if (at.x < c.minX! || at.x > c.maxX! || at.z < c.minZ! || at.z > c.maxZ! || at.y > c.maxY!) return { why: build ? "Can't build here" : "Can't dig here" };
  if (!build && at.y - r < c.bedrockY!) return { why: "Bedrock: can't dig deeper" };
  // A wall never grows into a body (it would embed it); a dig only opens space, so it may run beside one.
  if (build) for (const body of ctx.snapshot.bodies) {
    const b = body.bounds_m, m = r + 0.02;
    if (at.x > b.min.x - m && at.x < b.max.x + m && at.y > b.min.y - m && at.y < b.max.y + m && at.z > b.min.z - m && at.z < b.max.z + m) return { why: "Too close to the boat" };
  }
  return { at };
}

/** What a stroke at the pointer would do: dig, or build while Shift is held. */
export function diggerCursor(ctx: Pick<BehaviorTickContext, "pointer" | "snapshot">, config: Record<string, unknown>, build: boolean): GameCursor | undefined {
  const result = strokeAt(ctx, config, build);
  if ("at" in result) return { state: "ready", label: build ? "Build wall" : "Dig" };
  return result.why ? { state: "blocked", label: result.why } : undefined;
}

export const diggerRuntime: PhysicsBehaviorFactory = { type: DIGGER_BEHAVIOR, create: () => {
  let last: Vec3 | undefined, lastBuild = false, wait = 0, level: number | undefined;
  const publish = changePublisher();
  return { tick: (_phase, ctx) => {
    const c = ctx.behavior.config, shift = held(ctx, "buildMode"), left = held(ctx, "dig");
    const dig = left && !shift, build = !dig && (held(ctx, "build") || left && shift);
    // While a stroke is held, the cursor says what it is doing; otherwise what a left click would do.
    publish(ctx, "cursor", (diggerCursor(ctx, c, build || !dig && shift) ?? null) as unknown as JsonValue);
    wait -= ctx.dt_s;
    if (!dig && !build) { last = undefined; level = undefined; return; }
    if (last && lastBuild !== build) level = undefined;
    const at = strokeCentre(ctx, c, build, level);
    if (!at || wait > 0) return;
    // Space a wall's strokes along the drag; a dig is rate-limited by the interval alone.
    if (last && lastBuild === build && Math.hypot(at.x - last.x, at.y - last.y, at.z - last.z) < num(c, "spacing") && build) return;
    last = at; lastBuild = build; level ??= at.y; wait = num(c, "interval_s");
    ctx.enqueue({ kind: "host", capability: SOLID_EDIT_CAPABILITY, command: "sphere", payload: build
      ? { operation: "fill", center_m: { ...at }, radius_m: num(c, "buildRadius"), materialId: num(c, "material") }
      : { operation: "clear", center_m: { ...at }, radius_m: num(c, "digRadius") } });
  }, dispose() {} };
} };
