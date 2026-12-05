/**
 * A water wheel: `arms` teak paddles (arms/2 slabs through the axle, turned evenly about it, on one body) on a
 * frictional bearing (BodyRecipe.bearing, a Box3D revolute joint). Few thick paddles lock in a slow stream: the
 * buoyancy of the dipped arms swings more torque than the current gives, so the default is eight. Nothing drives it
 * but the water's pressure on its paddles, through the fluid exchange. Its objective is to keep turning: seconds spent above `minSpeed` (rad/s) accumulate toward `spinS`, scored once.
 */
import type { BehaviorPlugin, EntityKindPlugin } from "../../interaction/contracts";
import type { BodyRecipe, PhysicsBehaviorFactory } from "../../interaction/runtime/physics";
import { BOX3D_CAPABILITY } from "../../interaction/runtime/capabilities";
import { gameEditor, gameSchema, num, roundPorts, str, type SettingRule } from "../kit";

export const WHEEL_KIND = "canal.water-wheel";
export const WHEEL_BEHAVIOR = "canal.water-wheel";
const rules: Record<string, SettingRule> = {
  radius: { min: 0.05, max: 2 }, arms: { min: 4, max: 16 }, width: { min: 0.05, max: 2 }, paddle: { min: 0.02, max: 0.5 }, density: { min: 50, max: 3000 },
  friction_N_m: { min: 0, max: 100 }, axis: { choices: ["x", "z"] }, minSpeed: { min: 0, max: 100 }, spinS: { min: 0.1, max: 600 },
  points: { min: 0, max: 1e5 }, label: { maxLength: 60 },
};
const schema = gameSchema({ label: "Water wheel", axis: "z", radius: 0.22, arms: 8, width: 0.3, paddle: 0.05, density: 450, friction_N_m: 0.02,
  minSpeed: 1, spinS: 4, points: 100 }, rules);

export const wheelBehavior: BehaviorPlugin = {
  id: WHEEL_BEHAVIOR, schema, editor: gameEditor("Water wheel", "Canal Digger", 1, schema, rules),
  provides: ["transform"], requiresHost: [BOX3D_CAPABILITY], phases: [{ phase: "after-physics" }],
  outputs: [roundPorts.score, roundPorts.objective],
};
/** The paddle slabs: arms/2 of them, each spanning the wheel's diameter, turned k * 360/arms degrees about the axle.
 * The 0 and 90 degree slabs are axis-aligned boxes (no orientation), so a four-arm wheel is the old crossed pair. */
const slabs = (config: Record<string, unknown>) => {
  const c = config as Record<string, number> & { axis: string }, d = 2 * c.radius!, w = c.width!, t = c.paddle!;
  const arms = c.arms ?? 4;
  if (!Number.isInteger(arms) || arms < 4 || arms % 2) throw new Error(`Water wheel: arms must be an even whole number of at least 4 (got ${arms})`);
  const n = arms / 2, z = c.axis === "z", flat = z ? { x: d, y: t, z: w } : { x: w, y: t, z: d }, upright = z ? { x: t, y: d, z: w } : { x: w, y: d, z: t };
  return Array.from({ length: n }, (_, k) => {
    if (k === 0) return { dimensions_m: flat };
    if (2 * k === n) return { dimensions_m: upright };
    const half = k * Math.PI / n / 2, s = Math.sin(half);
    return { dimensions_m: flat, orientation: { x: z ? 0 : s, y: 0, z: z ? s : 0, w: Math.cos(half) } };
  });
};
const bounds = (config: Record<string, unknown>) => {
  const c = config as Record<string, number> & { axis: string }, d = 2 * c.radius!;
  return c.axis === "z" ? { x: d, y: d, z: c.width! } : { x: c.width!, y: d, z: d };
};
export const wheelKind: EntityKindPlugin = {
  id: WHEEL_KIND, schema, editor: gameEditor("Water wheel", "Canal Digger", 1, schema, rules),
  placement: { alignment: "upright", overlap: "reject" },
  preview: config => ({ shape: "box", dimensions_m: bounds(config) }),
  compose: config => [{ id: "wheel", type: WHEEL_BEHAVIOR, version: schema.version, config }],
};
export function wheelRecipe(config: Record<string, unknown>): BodyRecipe {
  const c = config as Record<string, number> & { axis: string }, zero = { x: 0, y: 0, z: 0 };
  const colliders = slabs(config).map((slab, k) => ({ id: `paddles-${String.fromCharCode(97 + k)}`, offset_m: zero, ...slab }));
  return { shape: { shape: "box", dimensions_m: bounds(config) },
    motion: "dynamic", density: c.density!, friction: 0.5, restitution: 0, finish: "teak", colliders,
    bearing: { axis: c.axis === "z" ? { x: 0, y: 0, z: 1 } : { x: 1, y: 0, z: 0 }, friction_N_m: c.friction_N_m! } };
}
export const wheelRuntime: PhysicsBehaviorFactory = {
  type: WHEEL_BEHAVIOR,
  body: entity => {
    const q = entity.transform.orientation;
    if (Math.abs(q.x) > 1e-6 || Math.abs(q.y) > 1e-6 || Math.abs(q.z) > 1e-6) throw new Error(`Water wheel ${entity.id}: author it unrotated and choose its axis`);
    return wheelRecipe(entity.config);
  },
  create: entity => {
    let spun = 0, reported = -1, done = false;
    return { tick: (_phase, ctx) => {
      const c = ctx.behavior.config, body = ctx.snapshot.bodies.find(b => b.entityId === entity.id);
      if (!body) return;
      const w = body.angularVelocity_rad_s, speed = Math.abs(str(c, "axis") === "z" ? w.z : w.x), target = num(c, "spinS");
      if (!done && speed >= num(c, "minSpeed")) spun = Math.min(target, spun + ctx.dt_s);
      const tenth = Math.floor(spun * 10);
      if (tenth !== reported) { reported = tenth; ctx.emit("objective", { id: entity.id, label: str(c, "label"), value: tenth / 10, target, unit: "s", done: spun >= target }); }
      if (!done && spun >= target) { done = true; ctx.emit("score", num(c, "points")); }
    }, dispose() {} };
  },
};
