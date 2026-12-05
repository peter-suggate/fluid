/**
 * Installed games (docs/plans/games/PLAN.md). Each lane adds its bundle here, one line; nothing else in the app
 * names a game. lib/interaction/installed.ts composes these plugins with the core features, and lib/core/scenes.ts
 * shelves their scenes.
 */
import type { GameBundle } from "./kit/bundle";
import { gameKitBundle } from "./kit";
import { broadsideBundle } from "./broadside";
import { canalDiggerBundle } from "./canal-digger";
import { damKeeperBundle } from "./dam-keeper";
import { duckNetBundle } from "./duck-net";

export const GAME_BUNDLES: readonly GameBundle[] = Object.freeze([
  gameKitBundle,
  canalDiggerBundle,
  damKeeperBundle,
  broadsideBundle,
  duckNetBundle,
]);

function unique<T>(items: readonly T[], key: (item: T) => string, what: string): readonly T[] {
  const seen = new Set<string>();
  for (const item of items) { const k = key(item); if (seen.has(k)) throw new Error(`Two games install ${what} ${k}`); seen.add(k); }
  return items;
}
unique(GAME_BUNDLES, b => b.id, "the bundle");
export const gameEntityKinds = unique(GAME_BUNDLES.flatMap(b => b.entities), p => p.id, "entity kind");
export const gameBehaviors = unique(GAME_BUNDLES.flatMap(b => b.behaviors), p => p.id, "behavior");
export const gameRuntimes = unique(GAME_BUNDLES.flatMap(b => b.runtimes), r => r.type, "runtime");
export const gameScenes = unique(GAME_BUNDLES.flatMap(b => b.scenes), s => s.id, "scene");
