/**
 * Canal Digger (lane G, G2): dig and build voxel channels to lead a spring to a water wheel and crop beds, then
 * float a boat to its dock. Three short levels; all rules are plugins (this package and the game kit).
 */
import type { GameBundle } from "../kit";
import { GAMES_SHELF } from "../kit";
import { canalBehaviors, canalEntities, canalRuntimes } from "./plugins";
import { CANAL_DIGGER_LEVELS, canalDiggerSceneId, createCanalDiggerScene } from "./scene";

const NAMES = { 1: "First furrow", 2: "Wheel and walls", 3: "Boat run" } as const;
const BLURBS = {
  1: "Dig a channel from a hillside spring to a cabbage bed. Left drag digs, right drag builds.",
  2: "Wall off a leaking ditch, turn a water wheel, and water two beds before the season ends.",
  3: "Dig a canal wide enough to float a little boat from the spring pond to its dock.",
} as const;

export const canalDiggerBundle: GameBundle = {
  id: "canal-digger", label: "Canal Digger",
  entities: canalEntities, behaviors: canalBehaviors, runtimes: canalRuntimes,
  scenes: CANAL_DIGGER_LEVELS.map(level => ({
    id: canalDiggerSceneId(level), name: `Canal Digger ${level} · ${NAMES[level]}`, blurb: BLURBS[level],
    audience: "explore" as const, shelf: GAMES_SHELF, environment: "garden" as const, containerShell: "authored" as const,
    build: () => createCanalDiggerScene(level),
    camera: { target_m: { x: -0.1, y: 0.45, z: 0 }, distance_m: 5.2, elevation_rad: 0.62, azimuth_rad: 0.25 },
  })),
};
export { createCanalDiggerScene, canalDiggerSceneId, CANAL_DIGGER_LEVELS } from "./scene";
