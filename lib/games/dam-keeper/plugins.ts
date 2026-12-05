/** Dam Keeper's plugins: Bub the keeper, the dam's leaks and the sandbags. */
import { keeperBehavior, keeperKind, keeperRuntime } from "./keeper";
import { leaksBehavior, leaksKind, leaksRuntime } from "./leaks";
import { sandbagBehavior, sandbagKind, sandbagRuntime } from "./sandbag";

export const damEntities = [keeperKind, leaksKind, sandbagKind];
export const damBehaviors = [keeperBehavior, leaksBehavior, sandbagBehavior];
export const damRuntimes = [keeperRuntime, leaksRuntime, sandbagRuntime];
