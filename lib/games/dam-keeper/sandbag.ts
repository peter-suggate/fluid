/** A sandbag: a dense free box (saffron canvas). It sinks in water; resting over a leak's mouth, it seals it. */
import type { BehaviorPlugin, EntityKindPlugin } from "../../interaction/contracts";
import type { PhysicsBehaviorFactory } from "../../interaction/runtime/physics";
import { BOX3D_CAPABILITY } from "../../interaction/runtime/capabilities";
import { gameEditor, gameSchema, num, type SettingRule } from "../kit";

export const SANDBAG_KIND = "dam.sandbag";
export const SANDBAG_BEHAVIOR = "dam.sandbag";
const rules: Record<string, SettingRule> = { length: { min: 0.03, max: 1 }, height: { min: 0.02, max: 1 }, width: { min: 0.03, max: 1 }, density: { min: 1001, max: 3000 } };
const schema = gameSchema({ length: 0.14, height: 0.08, width: 0.11, density: 1600 }, rules);
const dims = (config: Record<string, unknown>) => ({ x: num(config as never, "length"), y: num(config as never, "height"), z: num(config as never, "width") });
/** Its mass, for the keeper's throw (density times volume, as Box3D computes it for a box). */
export const sandbagMass = (config: Record<string, unknown>) => { const d = dims(config); return num(config as never, "density") * d.x * d.y * d.z; };

export const sandbagBehavior: BehaviorPlugin = {
  id: SANDBAG_BEHAVIOR, schema, editor: gameEditor("Sandbag", "Dam Keeper", 2, schema, rules),
  provides: ["transform"], requiresHost: [BOX3D_CAPABILITY], phases: [],
};
export const sandbagKind: EntityKindPlugin = {
  id: SANDBAG_KIND, schema, editor: gameEditor("Sandbag", "Dam Keeper", 2, schema, rules),
  placement: { alignment: "surface", overlap: "reject" },
  preview: config => ({ shape: "box", dimensions_m: dims(config) }),
  compose: config => [{ id: "sandbag", type: SANDBAG_BEHAVIOR, version: schema.version, config }],
};
export const sandbagRuntime: PhysicsBehaviorFactory = {
  type: SANDBAG_BEHAVIOR,
  body: entity => ({ shape: { shape: "box", dimensions_m: dims(entity.config) }, motion: "dynamic", density: num(entity.config, "density"), friction: 0.8, restitution: 0, finish: "saffron" }),
  create: () => ({ tick() {}, dispose() {} }),
};
