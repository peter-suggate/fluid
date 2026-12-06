/** Lane G's game kit: the round, the water sensor, the goal zone, the fluid gate and the HUD data every game shares (docs/plans/games/progress-lane-g.md). */
import type { GameBundle } from "./bundle";
import { roundBehavior, roundKind, roundRuntime } from "./round";
import { volumeSensorBehavior, volumeSensorKind, volumeSensorRuntime } from "./volume-sensor";
import { goalZoneBehavior, goalZoneKind, goalZoneRuntime } from "./goal-zone";
import { fluidGateBehavior, fluidGateKind, fluidGateRuntime } from "./fluid-gate";

export const gameKitBundle: GameBundle = {
  id: "game-kit", label: "Game kit",
  entities: [roundKind, volumeSensorKind, goalZoneKind, fluidGateKind],
  behaviors: [roundBehavior, volumeSensorBehavior, goalZoneBehavior, fluidGateBehavior],
  runtimes: [roundRuntime, volumeSensorRuntime, goalZoneRuntime, fluidGateRuntime],
  scenes: [],
};
export * from "./bundle";
export * from "./document";
export * from "./hud";
export * from "./controls";
export * from "./round";
export * from "./schema";
export * from "./volume-sensor";
export * from "./goal-zone";
export * from "./fluid-gate";
