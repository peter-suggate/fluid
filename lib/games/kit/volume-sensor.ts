/**
 * A liquid volume sensor: an authored axis-aligned box whose water the fluid step measures (the `fluid-volume` host
 * capability; the brick engine sums its presented cell fill over the box). Its role turns the volume into the round's
 * inputs:
 * - goal: `objective` progress toward target_m3, and `score` +points the first time it holds the target;
 * - penalty: `score` -points for every target_m3 of water that reaches it (spills), never refunded;
 * - flood: `outcome` lost once it holds target_m3 (a village under water).
 * It also emits `volume` (m^3) on every measured change, for any other behavior to read.
 */
import type { BehaviorPlugin, EntityKindPlugin, JsonValue } from "../../interaction/contracts";
import type { PhysicsBehaviorFactory } from "../../interaction/runtime/physics";
import { FLUID_VOLUME_CAPABILITY } from "../../interaction/runtime/capabilities";
import { roundPorts } from "./round";
import { gameEditor, gameSchema, num, str, type SettingRule } from "./schema";

export const VOLUME_SENSOR_KIND = "game.volume-sensor";
export const VOLUME_SENSOR_BEHAVIOR = "game.volume-sensor";
const rules: Record<string, SettingRule> = {
  width: { min: 0.05, max: 20 }, height: { min: 0.05, max: 20 }, depth: { min: 0.05, max: 20 },
  target_m3: { min: 1e-6, max: 1000 }, points: { min: 0, max: 1e5 }, interval_s: { min: 0, max: 5 },
  role: { choices: ["goal", "penalty", "flood"] }, label: { maxLength: 60 },
};
const schema = gameSchema({ label: "Basin", role: "goal", width: 1, height: 0.5, depth: 1, target_m3: 0.05, points: 100, interval_s: 0.1 }, rules);
const volumePort = { id: "volume", representation: "game.volume", lifetime: "frame" as const, unit: "m3" };

export const volumeSensorBehavior: BehaviorPlugin = {
  id: VOLUME_SENSOR_BEHAVIOR, schema, editor: gameEditor("Water sensor", "Game", 1, schema, rules),
  requiresHost: [FLUID_VOLUME_CAPABILITY], phases: [{ phase: "before-physics" }, { phase: "after-physics" }],
  outputs: [roundPorts.score, roundPorts.objective, roundPorts.outcome, volumePort],
};

export const volumeSensorKind: EntityKindPlugin = {
  id: VOLUME_SENSOR_KIND, schema, editor: gameEditor("Water sensor", "Game", 1, schema, rules),
  placement: { alignment: "upright", overlap: "allow" },
  preview: config => ({ shape: "box", dimensions_m: { x: num(config, "width"), y: num(config, "height"), z: num(config, "depth") } }),
  compose: config => [{ id: "sensor", type: VOLUME_SENSOR_BEHAVIOR, version: schema.version, config }],
};

export const volumeSensorRuntime: PhysicsBehaviorFactory = { type: VOLUME_SENSOR_BEHAVIOR, create: (entity, behavior) => {
  const q = entity.transform.orientation;
  if (Math.abs(q.x) > 1e-6 || Math.abs(q.y) > 1e-6 || Math.abs(q.z) > 1e-6) throw new Error(`Water sensor ${entity.id} is an axis-aligned box: author it unrotated`);
  const c = behavior.config, p = entity.transform.position_m, role = str(c, "role"), label = str(c, "label");
  const half = { x: num(c, "width") / 2, y: num(c, "height") / 2, z: num(c, "depth") / 2 }, target = num(c, "target_m3"), points = num(c, "points");
  const box = { min_m: { x: p.x - half.x, y: p.y - half.y, z: p.z - half.z }, max_m: { x: p.x + half.x, y: p.y + half.y, z: p.z + half.z } };
  let wait = 0, volume = -1, reached = false, charged = 0, flooded = false, reported = -1;
  return { tick: (phase, ctx) => {
    if (phase === "before-physics") {
      wait -= ctx.dt_s;
      if (wait <= 0) { wait += num(c, "interval_s"); ctx.enqueue({ kind: "host", capability: FLUID_VOLUME_CAPABILITY, command: "probe", payload: { id: "box", ...box } }); }
      return;
    }
    const measured = (ctx.observations?.[FLUID_VOLUME_CAPABILITY] as Record<string, JsonValue> | undefined)?.box;
    if (typeof measured !== "number" || measured === volume) return;
    volume = measured;
    ctx.emit("volume", volume);
    if (role === "goal") {
      if (!reached && volume >= target) { reached = true; ctx.emit("score", points); }
      // Progress in hundredths of the target: the HUD moves when the water does, not on every last millilitre. The
      // litres are floored, so the HUD never shows the target before it is held (and scored).
      const step = Math.min(100, Math.floor(100 * volume / target));
      if (step !== reported) { reported = step; ctx.emit("objective", { id: entity.id, label, value: Math.floor(volume * 1000), target: Math.round(target * 1000), unit: "L", done: volume >= target }); }
    } else if (role === "penalty") {
      const lost = Math.floor(volume / target);
      if (lost > charged) { ctx.emit("score", -points * (lost - charged)); charged = lost; }
    } else if (!flooded && volume >= target) { flooded = true; ctx.emit("outcome", { result: "lost", message: `${label} flooded` }); }
  }, dispose() {} };
} };
