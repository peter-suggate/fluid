/**
 * Duck Net (lane N): hold a cloth net between two poles and scoop rubber ducks out of a creek before they go over the
 * falls. The net is real cloth coupled to the world (lib/cloth/coupling.ts: poles hold its edges, the water drags it,
 * ducks and net push each other); every rule is a plugin of this package or the game kit.
 */
import type { GameBundle } from "../kit";
import { GAMES_SHELF } from "../kit";
import { duckNetBehaviors, duckNetEntities, duckNetRuntimes } from "./plugins";
import { DUCK_NET_LEVELS, createDuckNetScene, duckNetSceneId } from "./scene";
import { duckNetPresentation } from "./look";

const NAMES = { 1: "Rubber duck race", 2: "Rocks in the stream", 3: "Spring flood" } as const;
const BLURBS = {
  1: "Rubber ducks race down a sunny creek toward the falls. Scoop them up with a cloth net and tip them into the basket.",
  2: "Stone ducks sink and drag the net down, and a boulder splits the stream. Save the rubber ones.",
  3: "A fast spring and two boulders churn the creek. Turn the net to catch the ducks as they swing past.",
} as const;

export const duckNetBundle: GameBundle = {
  id: "duck-net", label: "Duck Net",
  entities: duckNetEntities, behaviors: duckNetBehaviors, runtimes: duckNetRuntimes,
  scenes: DUCK_NET_LEVELS.map(level => ({
    id: duckNetSceneId(level), name: `Duck Net ${level} · ${NAMES[level]}`, blurb: BLURBS[level],
    audience: "explore" as const, shelf: GAMES_SHELF, ...duckNetPresentation,
    build: () => createDuckNetScene(level),
  })),
};
export { createDuckNetScene, duckNetSceneId, DUCK_NET_LEVELS } from "./scene";
