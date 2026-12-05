/** Canal Digger's plugins: the digger (the player's hands), the water wheel and the boat. */
import { diggerBehavior, diggerKind, diggerRuntime } from "./digger";
import { wheelBehavior, wheelKind, wheelRuntime } from "./wheel";
import { boatBehavior, boatKind, boatRuntime } from "./boat";

export const canalEntities = [diggerKind, wheelKind, boatKind];
export const canalBehaviors = [diggerBehavior, wheelBehavior, boatBehavior];
export const canalRuntimes = [diggerRuntime, wheelRuntime, boatRuntime];
