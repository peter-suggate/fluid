/**
 * Canal Digger (lane G, G2): dig and build voxel channels to lead a spring to a water wheel and crop beds, then
 * float a boat to its dock. One scene in three modes (its levels, SceneModes): the library shows one card, and the
 * game's cards switch levels. All rules are plugins (this package and the game kit).
 */
import type { GameBundle } from "../kit";
import { GAMES_SHELF } from "../kit";
import { sceneWithModes } from "../../core/scene-modes";
import { canalBehaviors, canalEntities, canalRuntimes } from "./plugins";
import { CANAL_DIGGER_LEVELS, canalDiggerSceneId, createCanalDiggerScene } from "./scene";
import { canalPresentation } from "./look";

export const CANAL_DIGGER_SCENE_ID = "canal-digger";
const NAMES = { 1: "First furrow", 2: "Wheel and walls", 3: "Boat run" } as const;
const BLURBS = {
  1: "Dig a channel from a hillside spring to a cabbage bed. Left drag digs, right drag builds.",
  2: "Wall off a leaking ditch, turn a water wheel, and water two beds before the season ends.",
  3: "Dig a canal wide enough to float a little boat from the spring pond to its dock.",
} as const;

export const canalDiggerBundle: GameBundle = {
  id: "canal-digger", label: "Canal Digger",
  entities: canalEntities, behaviors: canalBehaviors, runtimes: canalRuntimes,
  scenes: sceneWithModes({
    id: CANAL_DIGGER_SCENE_ID, name: "Canal Digger",
    blurb: "Dig and wall channels in a hillside to lead a spring to the crops, turn a water wheel and float a boat home. Three levels; left drag digs, right drag builds.",
    audience: "explore", shelf: GAMES_SHELF, ...canalPresentation,
  }, CANAL_DIGGER_LEVELS.map(level => ({
    id: canalDiggerSceneId(level), name: NAMES[level], blurb: BLURBS[level],
    build: () => createCanalDiggerScene(level),
  }))),
};
export { createCanalDiggerScene, canalDiggerSceneId, CANAL_DIGGER_LEVELS } from "./scene";
