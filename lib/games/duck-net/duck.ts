/**
 * The ducks and where they end up.
 *
 * - `duck.duck`: a free floating body, the scenes agent's rubber duck (or stone duck) model as a sampled-volume body
 *   (lib/core/sampled-body.ts): the fluid, the net, the raster and picking all read its signed distance grid, and Box3D
 *   holds it by the grid's proxy boxes. Its mass is `density` times the model's enclosed volume (a hollow rubber duck's
 *   mean density; solid stone for a rock duck). A rubber duck is light and rides high; a rock duck (`rock: true`) is
 *   denser than water, sinks, and weighs the net down. `length`, `height` and `width` size the editor's preview only.
 *   Released ducks: with `release_s` > 0 the duck waits where it is placed (at rest on the bank) and, on the first
 *   tick at or after `release_s`, is tossed: one impulse m (toss - v) gives it the velocity (`tossX`, `tossY`,
 *   `tossZ`) that the level computed to land it at the spring (scene.ts). m is the body's own mass, its proxy boxes'
 *   (as Box3D holds it). `release_s` 0: in play from the start, no toss.
 * - `duck.basket`: the woven basket on the bank, the scenes agent's model as a sampled-volume body that Box3D holds in
 *   place (kinematic, at rest: the GPU scene draws sampled bodies only on the moving-body path). It is not also
 *   scenery: look.ts leaves it out. The fluid, the net, Box3D (its proxy boxes), the raster, picking and cuts all
 *   read the one body. Each duck whose centre comes into its bowl (`width` x `depth` about the bowl's axis at
 *   `axisX`, `axisZ`, between `floor` and `rim`, in the basket's frame) scores once (`points`, or `rockPoints` for a
 *   rock duck) and counts toward the "Ducks landed" objective; a duck that falls out again keeps its score.
 * - `duck.falls`: a sensor below the waterfall: each duck that reaches it is lost (the "Ducks lost" meter), and losing
 *   `maxLost` ends the round.
 *
 * A duck's kind is its entity's: the basket and the falls know rock ducks by the ids the scene gives them (`rockPrefix`).
 */
import type { BehaviorPlugin, EntityKindPlugin, JsonObject } from "../../interaction/contracts";
import type { BodyRecipe, PhysicsBehaviorFactory } from "../../interaction/runtime/physics";
import { BOX3D_CAPABILITY } from "../../interaction/runtime/capabilities";
import { sampledBodyGeometry, type SampledBodySpec } from "../../core/sampled-body";
import { quaternionInverseRotate } from "../../core/rigid-body";
import type { Vec3 } from "../../core/model";
import { gameEditor, gameSchema, num, roundPorts, str, type SettingRule } from "../kit";

export const DUCK_KIND = "duck.duck";
export const DUCK_BEHAVIOR = "duck.duck";
export const BASKET_KIND = "duck.basket";
export const BASKET_BEHAVIOR = "duck.basket";
export const FALLS_KIND = "duck.falls";
export const FALLS_BEHAVIOR = "duck.falls";

const duckRules: Record<string, SettingRule> = { length: { min: 0.01, max: 1 }, height: { min: 0.01, max: 1 }, width: { min: 0.01, max: 1 }, density: { min: 20, max: 5000 },
  release_s: { min: 0, max: 3600 }, tossX: { min: -20, max: 20 }, tossY: { min: -20, max: 20 }, tossZ: { min: -20, max: 20 } };
const duckSchema = gameSchema({ length: 0.09, height: 0.07, width: 0.075, density: 160, rock: false, release_s: 0, tossX: 0, tossY: 0, tossZ: 0 }, duckRules);
export const duckDimensions = (config: JsonObject) => ({ x: num(config, "length"), y: num(config, "height"), z: num(config, "width") });

export const duckBehavior: BehaviorPlugin = {
  id: DUCK_BEHAVIOR, schema: duckSchema, editor: gameEditor("Duck", "Duck Net", 2, duckSchema, duckRules),
  provides: ["transform"], requiresHost: [BOX3D_CAPABILITY], phases: [{ phase: "before-physics" }],
};
export const duckKind: EntityKindPlugin = {
  id: DUCK_KIND, schema: duckSchema, editor: gameEditor("Duck", "Duck Net", 2, duckSchema, duckRules),
  placement: { alignment: "surface", overlap: "reject" },
  preview: config => ({ shape: "box", dimensions_m: duckDimensions(config) }),
  compose: config => [{ id: "duck", type: DUCK_BEHAVIOR, version: duckSchema.version, config }],
};
/** The ducks' models (public/assets/duck-net, the scenes agent's): one shape, rubber and stone finishes, at their
 * authored size (11.4 x 9.2 x 10.4 cm). The grid's cell is shell / 4 at most (about 3 mm here). */
export const RUBBER_DUCK: SampledBodySpec = { asset: "brook-rubber-duck", scale: 1, shell_m: 0.05 };
export const STONE_DUCK: SampledBodySpec = { asset: "brook-stone-duck", scale: 1, shell_m: 0.05 };
/** Proxy boxes per side of Box3D's blocks (SampledBodyGeometry.proxyBoxes), in grid cells. */
const DUCK_PROXY_BLOCK = 4;
export const duckSpec = (config: JsonObject): SampledBodySpec => config.rock === true ? STONE_DUCK : RUBBER_DUCK;

/** Box3D's proxy for a sampled model at `density` (its geometry must be loaded: the runtimes' `sampledBodies`). */
export function sampledProxyColliders(spec: SampledBodySpec, density: number, block: number): NonNullable<BodyRecipe["colliders"]> {
  return sampledBodyGeometry(spec).proxyBoxes(density, block).map((box, i) => ({
    id: `proxy-${i}`, offset_m: { ...box.center_m }, density_kg_m3: box.density_kg_m3,
    dimensions_m: { x: 2 * box.halfExtents_m.x, y: 2 * box.halfExtents_m.y, z: 2 * box.halfExtents_m.z } }));
}

/** A duck's mass as Box3D holds it: its proxy boxes' density times volume. */
export function duckMass(config: JsonObject): number {
  return sampledProxyColliders(duckSpec(config), num(config, "density"), DUCK_PROXY_BLOCK)
    .reduce((m, b) => m + (b.density_kg_m3 ?? num(config, "density")) * b.dimensions_m.x * b.dimensions_m.y * b.dimensions_m.z, 0);
}

export const duckRuntime: PhysicsBehaviorFactory = {
  type: DUCK_BEHAVIOR,
  sampledBodies: [RUBBER_DUCK, STONE_DUCK],
  body: e => {
    const spec = duckSpec(e.config), density = num(e.config, "density");
    return { shape: { shape: "box", dimensions_m: duckDimensions(e.config) }, sampledVolume: spec, motion: "dynamic", density,
      friction: 0.6, restitution: 0.2, colliders: sampledProxyColliders(spec, density, DUCK_PROXY_BLOCK), cuts: [] };
  },
  create: entity => {
    let released = false;
    return { tick: (_phase, ctx) => {
      const c = ctx.behavior.config, at = num(c, "release_s");
      if (released || at <= 0 || ctx.snapshot.time_s + 1e-9 < at) return;
      released = true;
      const body = ctx.snapshot.bodies.find(b => b.entityId === entity.id);
      if (!body) throw new Error(`Duck '${entity.id}' is released at ${at} s but has no body`);
      const m = duckMass(c), v = body.linearVelocity_m_s;
      ctx.enqueue({ kind: "impulse", bodyId: body.bodyId, bodyGeneration: body.bodyGeneration,
        linear_N_s: { x: m * (num(c, "tossX") - v.x), y: m * (num(c, "tossY") - v.y), z: m * (num(c, "tossZ") - v.z) }, angular_N_m_s: { x: 0, y: 0, z: 0 } });
    }, dispose() {} };
  },
};

const zoneRules: Record<string, SettingRule> = {
  width: { min: 0.05, max: 20 }, height: { min: 0.05, max: 20 }, depth: { min: 0.05, max: 20 },
  points: { min: -1e4, max: 1e4 }, rockPoints: { min: -1e4, max: 1e4 }, target: { min: 0, max: 1000 }, maxLost: { min: 0, max: 1000 },
  visitorPrefix: { maxLength: 40 }, rockPrefix: { maxLength: 40 }, label: { maxLength: 60 },
};
/** The woven basket's model (public/assets/duck-net, the scenes agent's), at its authored size (51 cm across). */
export const RACE_BASKET: SampledBodySpec = { asset: "brook-race-basket", scale: 1, shell_m: 0.05 };
const BASKET_PROXY_BLOCK = 4;
const basketRules: Record<string, SettingRule> = { ...zoneRules, axisX: { min: -1, max: 1 }, axisZ: { min: -1, max: 1 }, floor: { min: -1, max: 1 }, rim: { min: -1, max: 1 },
  density: { min: 100, max: 3000 } };
/** The bowl, measured on the model: its floor's top at -0.085 m, its rim at 0.105 m, its wall 0.14 to 0.16 m out from
 * the axis (the handle arches over it); the bank fills it up to about 0 where it stands. */
const basketSchema = gameSchema({ label: "Ducks landed", width: 0.26, depth: 0.26, axisX: 0.015, axisZ: 0.018, floor: -0.09, rim: 0.12, density: 500,
  points: 10, rockPoints: -5, target: 5, visitorPrefix: "duck", rockPrefix: "rock" }, basketRules);
const bowlBox = (config: JsonObject) => ({ x: num(config, "width"), y: num(config, "rim") - num(config, "floor"), z: num(config, "depth") });
/** Whether a body-frame point lies in the basket's bowl. */
export function inBasketBowl(config: JsonObject, local: Vec3): boolean {
  return Math.abs(local.x - num(config, "axisX")) < num(config, "width") / 2 && Math.abs(local.z - num(config, "axisZ")) < num(config, "depth") / 2
    && local.y > num(config, "floor") && local.y < num(config, "rim");
}
const fallsSchema = gameSchema({ label: "Ducks lost", width: 0.5, height: 0.4, depth: 0.5, maxLost: 5, visitorPrefix: "duck", rockPrefix: "rock" }, zoneRules);
const zoneBox = (config: JsonObject) => ({ x: num(config, "width"), y: num(config, "height"), z: num(config, "depth") });
const isDuck = (config: JsonObject, id: string) => id.startsWith(str(config, "visitorPrefix")) || id.startsWith(str(config, "rockPrefix"));

export const basketBehavior: BehaviorPlugin = {
  id: BASKET_BEHAVIOR, schema: basketSchema, editor: gameEditor("Duck basket", "Duck Net", 3, basketSchema, basketRules),
  provides: ["transform"], requiresHost: [BOX3D_CAPABILITY], phases: [{ phase: "after-physics" }],
  outputs: [roundPorts.score, roundPorts.objective],
};
export const basketKind: EntityKindPlugin = {
  id: BASKET_KIND, schema: basketSchema, editor: gameEditor("Duck basket", "Duck Net", 3, basketSchema, basketRules),
  placement: { alignment: "upright", overlap: "allow" },
  preview: config => ({ shape: "box", dimensions_m: bowlBox(config) }),
  compose: config => [{ id: "basket", type: BASKET_BEHAVIOR, version: basketSchema.version, config }],
};
export const basketRuntime: PhysicsBehaviorFactory = {
  type: BASKET_BEHAVIOR,
  sampledBodies: [RACE_BASKET],
  body: e => ({ shape: { shape: "box", dimensions_m: bowlBox(e.config) }, sampledVolume: RACE_BASKET, motion: "kinematic", density: num(e.config, "density"),
    friction: 0.6, restitution: 0.1, colliders: sampledProxyColliders(RACE_BASKET, num(e.config, "density"), BASKET_PROXY_BLOCK), cuts: [] }),
  create: entity => {
    const landed = new Set<string>();
    let announced = false;
    return { tick: (_phase, ctx) => {
      const c = ctx.behavior.config, objective = () => ({ id: entity.id, label: str(c, "label"), value: [...landed].filter(id => !id.startsWith(str(c, "rockPrefix"))).length, target: num(c, "target") });
      if (!announced) { announced = true; ctx.emit("objective", objective()); }
      let changed = false;
      const self = ctx.snapshot.bodies.find(b => b.entityId === entity.id)?.transform ?? entity.transform, o = self.position_m;
      for (const b of ctx.snapshot.bodies) {
        if (landed.has(b.entityId) || !isDuck(c, b.entityId)) continue;
        const p = b.transform.position_m;
        if (!inBasketBowl(c, quaternionInverseRotate(self.orientation, { x: p.x - o.x, y: p.y - o.y, z: p.z - o.z }))) continue;
        landed.add(b.entityId); changed = true;
        ctx.emit("score", b.entityId.startsWith(str(c, "rockPrefix")) ? num(c, "rockPoints") : num(c, "points"));
      }
      if (changed) ctx.emit("objective", objective());
    }, dispose() { landed.clear(); } };
  },
};

export const fallsBehavior: BehaviorPlugin = {
  id: FALLS_BEHAVIOR, schema: fallsSchema, editor: gameEditor("Waterfall drop", "Duck Net", 4, fallsSchema, zoneRules),
  provides: ["transform"], requiresHost: [BOX3D_CAPABILITY], phases: [{ phase: "after-physics" }],
  outputs: [roundPorts.objective, roundPorts.outcome],
};
export const fallsKind: EntityKindPlugin = {
  id: FALLS_KIND, schema: fallsSchema, editor: gameEditor("Waterfall drop", "Duck Net", 4, fallsSchema, zoneRules),
  placement: { alignment: "upright", overlap: "allow" },
  preview: config => ({ shape: "box", dimensions_m: zoneBox(config) }),
  compose: config => [{ id: "falls", type: FALLS_BEHAVIOR, version: fallsSchema.version, config }],
};
export const fallsRuntime: PhysicsBehaviorFactory = {
  type: FALLS_BEHAVIOR,
  body: e => ({ shape: { shape: "box", dimensions_m: zoneBox(e.config) }, motion: "static", sensor: true, density: 1000, friction: 0 }),
  create: entity => {
    const lost = new Set<string>();
    let announced = false, over = false;
    return { tick: (_phase, ctx) => {
      const c = ctx.behavior.config, max = num(c, "maxLost");
      // A meter that fills as ducks are lost: never "done", so it never wins an objectives round.
      const meter = () => ({ id: entity.id, label: str(c, "label"), value: [...lost].filter(id => !id.startsWith(str(c, "rockPrefix"))).length, target: max, done: false });
      if (!announced) { announced = true; ctx.emit("objective", meter()); }
      let changed = false;
      for (const s of ctx.sensors ?? []) {
        if (s.sensorEntityId !== entity.id || !s.entered || lost.has(s.visitorEntityId) || !isDuck(c, s.visitorEntityId)) continue;
        lost.add(s.visitorEntityId); changed = true;
      }
      if (!changed) return;
      const m = meter();
      ctx.emit("objective", m);
      if (!over && max > 0 && m.value >= max) { over = true; ctx.emit("outcome", { result: "lost", message: "Too many ducks went over the falls." }); }
    }, dispose() { lost.clear(); } };
  },
};
