/** Duck Net's plugins: the net (its controller and two poles), the ducks, the basket and the waterfall's drop. */
import { netBehavior, netKind, netRuntime, poleBehavior, poleKind, poleRuntime } from "./net";
import { basketBehavior, basketKind, basketRuntime, duckBehavior, duckKind, duckRuntime, fallsBehavior, fallsKind, fallsRuntime } from "./duck";

export const duckNetEntities = [netKind, poleKind, duckKind, basketKind, fallsKind];
export const duckNetBehaviors = [netBehavior, poleBehavior, duckBehavior, basketBehavior, fallsBehavior];
export const duckNetRuntimes = [netRuntime, poleRuntime, duckRuntime, basketRuntime, fallsRuntime];
