/**
 * A goal zone: a Box3D sensor box that completes an objective (and scores once) when a named entity, or any body,
 * enters it: a boat reaching its dock, a duck in the net's basket. Box3D reports the contact; nothing is polled.
 */
import type { BehaviorPlugin, EntityKindPlugin } from "../../interaction/contracts";
import type { PhysicsBehaviorFactory } from "../../interaction/runtime/physics";
import { BOX3D_CAPABILITY } from "../../interaction/runtime/capabilities";
import { roundPorts } from "./round";
import { gameEditor, gameSchema, num, str, type SettingRule } from "./schema";

export const GOAL_ZONE_KIND = "game.goal-zone";
export const GOAL_ZONE_BEHAVIOR = "game.goal-zone";
const rules: Record<string, SettingRule> = {
  width: { min: 0.05, max: 20 }, height: { min: 0.05, max: 20 }, depth: { min: 0.05, max: 20 },
  points: { min: 0, max: 1e5 }, label: { maxLength: 60 }, visitor: { maxLength: 120 },
};
const schema = gameSchema({ label: "Goal", visitor: "", width: 0.5, height: 0.5, depth: 0.5, points: 100 }, rules);

export const goalZoneBehavior: BehaviorPlugin = {
  id: GOAL_ZONE_BEHAVIOR, schema, editor: gameEditor("Goal zone", "Game", 2, schema, rules),
  provides: ["transform"], requiresHost: [BOX3D_CAPABILITY], phases: [{ phase: "after-physics" }],
  outputs: [roundPorts.score, roundPorts.objective],
};
export const goalZoneKind: EntityKindPlugin = {
  id: GOAL_ZONE_KIND, schema, editor: gameEditor("Goal zone", "Game", 2, schema, rules),
  placement: { alignment: "upright", overlap: "allow" },
  preview: config => ({ shape: "box", dimensions_m: { x: num(config, "width"), y: num(config, "height"), z: num(config, "depth") } }),
  compose: config => [{ id: "zone", type: GOAL_ZONE_BEHAVIOR, version: schema.version, config }],
};
export const goalZoneRuntime: PhysicsBehaviorFactory = {
  type: GOAL_ZONE_BEHAVIOR,
  body: e => ({ shape: { shape: "box", dimensions_m: { x: num(e.config, "width"), y: num(e.config, "height"), z: num(e.config, "depth") } }, motion: "static", sensor: true, density: 1000, friction: 0 }),
  create: entity => {
    let done = false, announced = false;
    return { tick: (_phase, ctx) => {
      const c = ctx.behavior.config, visitor = str(c, "visitor"), label = str(c, "label");
      if (!announced) { announced = true; ctx.emit("objective", { id: entity.id, label, value: 0, target: 1, done: false }); }
      if (done) return;
      if ((ctx.sensors ?? []).some(s => s.sensorEntityId === entity.id && s.entered && (!visitor || s.visitorEntityId === visitor))) {
        done = true;
        ctx.emit("objective", { id: entity.id, label, value: 1, target: 1, done: true });
        ctx.emit("score", num(c, "points"));
      }
    }, dispose() {} };
  },
};
