/**
 * A game, as one plugin bundle (docs/plans/games/PLAN.md). Everything a game adds is here: its entity kinds, its
 * behaviors and their runtimes, and its scenes. lib/games/registry.ts installs bundles; lib/interaction/installed.ts
 * composes them with the core features, and lib/core/scenes.ts shelves their scenes. Nothing in the host, UI,
 * renderer or solver names a game.
 */
import type { BehaviorPlugin, EntityKindPlugin } from "../../interaction/contracts";
import type { PhysicsBehaviorFactory } from "../../interaction/runtime/physics";
import type { SceneDefinition } from "../../core/scene-definition";

export interface GameBundle {
  readonly id: string;
  readonly label: string;
  readonly entities: readonly EntityKindPlugin[];
  readonly behaviors: readonly BehaviorPlugin[];
  readonly runtimes: readonly PhysicsBehaviorFactory[];
  /** Shelved under "Games" unless a definition names its own shelf. A game with several levels authors them as one
   * scene's modes (sceneWithModes, lib/core/scene-modes.ts), so the library shows the game as one card. */
  readonly scenes: readonly SceneDefinition[];
}

/** The shelf the scene library shows game scenes on. */
export const GAMES_SHELF = "Games";
