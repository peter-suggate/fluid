/**
 * Dam Keeper (lane G, G3): a reservoir rises in waves behind an old stone dam that springs leaks (local voxel cuts);
 * Bub patches them or throws sandbags over their mouths before the village below floods. All rules are plugins
 * (this package and the game kit).
 */
import type { GameBundle } from "../kit";
import { GAMES_SHELF } from "../kit";
import { damBehaviors, damEntities, damRuntimes } from "./plugins";
import { DAM_KEEPER_SCENE_ID, createDamKeeperScene } from "./scene";
import { damPresentation } from "./look";

export const damKeeperBundle: GameBundle = {
  id: "dam-keeper", label: "Dam Keeper",
  entities: damEntities, behaviors: damBehaviors, runtimes: damRuntimes,
  scenes: [{
    id: DAM_KEEPER_SCENE_ID, name: "Dam Keeper", blurb: "Patch the leaks in an old stone dam as the river rises in waves, before the village floods. W/S/A/D walk Bub; click to patch, right click to throw a sandbag.",
    audience: "explore" as const, shelf: GAMES_SHELF, ...damPresentation,
    build: createDamKeeperScene,
  }],
};
export { createDamKeeperScene, DAM_KEEPER_SCENE_ID, DAM_CONTROLS } from "./scene";
