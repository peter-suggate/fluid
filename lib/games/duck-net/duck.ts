/**
 * The ducks and where they end up.
 *
 * - `duck.duck`: a free floating body, drawn as a glossy rubber duck (or a stone one) inside its box (a Box3D box the water lifts and carries, and the net contacts; a box because a
 *   floating box rights itself, as a weighted rubber duck does, where a sphere would roll). A rubber duck is light and
 *   rides high; a rock duck (`rock: true`) is denser than water, sinks, and weighs the net down.
 * - `duck.basket`: a Box3D sensor box on the bank. Each duck that enters it scores once (`points`, or `rockPoints` for
 *   a rock duck) and counts toward the "Ducks landed" objective; a duck that falls out again keeps its score.
 * - `duck.falls`: a sensor below the waterfall: each duck that reaches it is lost (the "Ducks lost" meter), and losing
 *   `maxLost` ends the round.
 *
 * A duck's kind is its entity's: the sensors know rock ducks by the ids the scene gives them (`rockPrefix`).
 */
import type { BehaviorPlugin, EntityKindPlugin, JsonObject } from "../../interaction/contracts";
import type { PhysicsBehaviorFactory } from "../../interaction/runtime/physics";
import { BOX3D_CAPABILITY } from "../../interaction/runtime/capabilities";
import { gameEditor, gameSchema, num, roundPorts, str, type SettingRule } from "../kit";

export const DUCK_KIND = "duck.duck";
export const DUCK_BEHAVIOR = "duck.duck";
export const BASKET_KIND = "duck.basket";
export const BASKET_BEHAVIOR = "duck.basket";
export const FALLS_KIND = "duck.falls";
export const FALLS_BEHAVIOR = "duck.falls";

const duckRules: Record<string, SettingRule> = { length: { min: 0.01, max: 1 }, height: { min: 0.01, max: 1 }, width: { min: 0.01, max: 1 }, density: { min: 20, max: 5000 } };
const duckSchema = gameSchema({ length: 0.09, height: 0.07, width: 0.075, density: 160, rock: false }, duckRules);
export const duckDimensions = (config: JsonObject) => ({ x: num(config, "length"), y: num(config, "height"), z: num(config, "width") });

export const duckBehavior: BehaviorPlugin = {
  id: DUCK_BEHAVIOR, schema: duckSchema, editor: gameEditor("Duck", "Duck Net", 2, duckSchema, duckRules),
  provides: ["transform"], requiresHost: [BOX3D_CAPABILITY], phases: [],
};
export const duckKind: EntityKindPlugin = {
  id: DUCK_KIND, schema: duckSchema, editor: gameEditor("Duck", "Duck Net", 2, duckSchema, duckRules),
  placement: { alignment: "surface", overlap: "reject" },
  preview: config => ({ shape: "box", dimensions_m: duckDimensions(config) }),
  compose: config => [{ id: "duck", type: DUCK_BEHAVIOR, version: duckSchema.version, config }],
};
export const duckRuntime: PhysicsBehaviorFactory = {
  type: DUCK_BEHAVIOR,
  body: e => ({ shape: { shape: "box", dimensions_m: duckDimensions(e.config) }, motion: "dynamic", density: num(e.config, "density"),
    friction: 0.6, restitution: 0.2, appearance: e.config.rock === true ? "rock-duck" : "rubber-duck" }),
  create: () => ({ tick() {}, dispose() {} }),
};

const zoneRules: Record<string, SettingRule> = {
  width: { min: 0.05, max: 20 }, height: { min: 0.05, max: 20 }, depth: { min: 0.05, max: 20 },
  points: { min: -1e4, max: 1e4 }, rockPoints: { min: -1e4, max: 1e4 }, target: { min: 0, max: 1000 }, maxLost: { min: 0, max: 1000 },
  visitorPrefix: { maxLength: 40 }, rockPrefix: { maxLength: 40 }, label: { maxLength: 60 },
};
const basketSchema = gameSchema({ label: "Ducks landed", width: 0.5, height: 0.4, depth: 0.5, points: 10, rockPoints: -5, target: 5, visitorPrefix: "duck", rockPrefix: "rock" }, zoneRules);
const fallsSchema = gameSchema({ label: "Ducks lost", width: 0.5, height: 0.4, depth: 0.5, maxLost: 5, visitorPrefix: "duck", rockPrefix: "rock" }, zoneRules);
const zoneBox = (config: JsonObject) => ({ x: num(config, "width"), y: num(config, "height"), z: num(config, "depth") });
const isDuck = (config: JsonObject, id: string) => id.startsWith(str(config, "visitorPrefix")) || id.startsWith(str(config, "rockPrefix"));

export const basketBehavior: BehaviorPlugin = {
  id: BASKET_BEHAVIOR, schema: basketSchema, editor: gameEditor("Duck basket", "Duck Net", 3, basketSchema, zoneRules),
  provides: ["transform"], requiresHost: [BOX3D_CAPABILITY], phases: [{ phase: "after-physics" }],
  outputs: [roundPorts.score, roundPorts.objective],
};
export const basketKind: EntityKindPlugin = {
  id: BASKET_KIND, schema: basketSchema, editor: gameEditor("Duck basket", "Duck Net", 3, basketSchema, zoneRules),
  placement: { alignment: "upright", overlap: "allow" },
  preview: config => ({ shape: "box", dimensions_m: zoneBox(config) }),
  compose: config => [{ id: "basket", type: BASKET_BEHAVIOR, version: basketSchema.version, config }],
};
export const basketRuntime: PhysicsBehaviorFactory = {
  type: BASKET_BEHAVIOR,
  body: e => ({ shape: { shape: "box", dimensions_m: zoneBox(e.config) }, motion: "static", sensor: true, density: 1000, friction: 0 }),
  create: entity => {
    const landed = new Set<string>();
    let announced = false;
    return { tick: (_phase, ctx) => {
      const c = ctx.behavior.config, objective = () => ({ id: entity.id, label: str(c, "label"), value: [...landed].filter(id => !id.startsWith(str(c, "rockPrefix"))).length, target: num(c, "target") });
      if (!announced) { announced = true; ctx.emit("objective", objective()); }
      let changed = false;
      for (const s of ctx.sensors ?? []) {
        if (s.sensorEntityId !== entity.id || !s.entered || landed.has(s.visitorEntityId) || !isDuck(c, s.visitorEntityId)) continue;
        landed.add(s.visitorEntityId); changed = true;
        ctx.emit("score", s.visitorEntityId.startsWith(str(c, "rockPrefix")) ? num(c, "rockPoints") : num(c, "points"));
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
