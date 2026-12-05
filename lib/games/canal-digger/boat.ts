/** A little teak boat: a free floating box, carried by whatever current the player digs. Nothing steers it. */
import type { BehaviorPlugin, EntityKindPlugin } from "../../interaction/contracts";
import type { PhysicsBehaviorFactory } from "../../interaction/runtime/physics";
import { BOX3D_CAPABILITY } from "../../interaction/runtime/capabilities";
import { gameEditor, gameSchema, num, type SettingRule } from "../kit";

export const BOAT_KIND = "canal.boat";
export const BOAT_BEHAVIOR = "canal.boat";
const rules: Record<string, SettingRule> = { length: { min: 0.05, max: 3 }, height: { min: 0.03, max: 1 }, beam: { min: 0.05, max: 2 }, density: { min: 50, max: 990 } };
const schema = gameSchema({ length: 0.32, height: 0.1, beam: 0.18, density: 420 }, rules);
const dims = (config: Record<string, unknown>) => ({ x: num(config as never, "length"), y: num(config as never, "height"), z: num(config as never, "beam") });

export const boatBehavior: BehaviorPlugin = {
  id: BOAT_BEHAVIOR, schema, editor: gameEditor("Boat", "Canal Digger", 2, schema, rules),
  provides: ["transform"], requiresHost: [BOX3D_CAPABILITY], phases: [],
};
export const boatKind: EntityKindPlugin = {
  id: BOAT_KIND, schema, editor: gameEditor("Boat", "Canal Digger", 2, schema, rules),
  placement: { alignment: "surface", overlap: "reject" },
  preview: config => ({ shape: "box", dimensions_m: dims(config) }),
  compose: config => [{ id: "boat", type: BOAT_BEHAVIOR, version: schema.version, config }],
};
export const boatRuntime: PhysicsBehaviorFactory = {
  type: BOAT_BEHAVIOR,
  body: entity => ({ shape: { shape: "box", dimensions_m: dims(entity.config) }, motion: "dynamic", density: num(entity.config, "density"), friction: 0.3, restitution: 0.05, finish: "teak" }),
  create: () => ({ tick() {}, dispose() {} }),
};
