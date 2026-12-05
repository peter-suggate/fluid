/**
 * Duck Net (lane N): hold a cloth net between two poles and scoop rubber ducks out of a creek before they go over the
 * falls. The net is real cloth coupled to the world (lib/cloth/coupling.ts: poles hold its edges, the water drags it,
 * ducks and net push each other); every rule is a plugin of this package or the game kit.
 */
import type { GameBundle } from "../kit";
import { duckNetBehaviors, duckNetEntities, duckNetRuntimes } from "./plugins";

export const duckNetBundle: GameBundle = {
  id: "duck-net", label: "Duck Net",
  entities: duckNetEntities, behaviors: duckNetBehaviors, runtimes: duckNetRuntimes,
  scenes: [],
};
