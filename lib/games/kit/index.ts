/** Lane G's game kit: the round, the water sensor and the HUD data every game shares (docs/plans/games/progress-lane-g.md). */
import type { GameBundle } from "./bundle";
import { roundBehavior, roundKind, roundRuntime } from "./round";
import { volumeSensorBehavior, volumeSensorKind, volumeSensorRuntime } from "./volume-sensor";

export const gameKitBundle: GameBundle = {
  id: "game-kit", label: "Game kit",
  entities: [roundKind, volumeSensorKind],
  behaviors: [roundBehavior, volumeSensorBehavior],
  runtimes: [roundRuntime, volumeSensorRuntime],
  scenes: [],
};
export * from "./bundle";
export * from "./document";
export * from "./hud";
export * from "./round";
export * from "./schema";
export * from "./volume-sensor";
