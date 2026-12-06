/**
 * The games' shared control conventions (docs/plans/games/controls.md), so every game reads the same way:
 *
 * - Movement is WASD and the arrow keys together (MOVE_BINDINGS), relative to the screen: up walks away from the
 *   camera, and a character turns to face the way it walks (screenMove; the character motor's world-frame command).
 * - The left button is a game's main action and the right its second one; the app keeps Q/E (turn the view), the
 *   wheel (zoom), Alt or middle drag (orbit), Esc (pause), Enter/Space (start, resume, next) and R (restart) for
 *   itself, so games do not bind those (APP_KEYS).
 * - A behavior that acts where the pointer is can say what a click would do there, or why it would not
 *   (CURSOR_REPRESENTATION), and a behavior with state the player needs to see (a sail setting, a reload) can publish
 *   one short line (STATUS_REPRESENTATION). The UI draws both for any behavior; it never names a game.
 */
import type { CameraSample, InputBinding, JsonObject, JsonValue } from "../../interaction/contracts";
import type { Vec3 } from "../../core/model";

/** WASD and the arrow keys as an axis2 move action's bindings: x right, y down the screen (W is [0, -1]). */
export const MOVE_BINDINGS: readonly InputBinding[] = Object.freeze([
  { device: "keyboard", code: "KeyW", value: [0, -1] }, { device: "keyboard", code: "KeyS", value: [0, 1] },
  { device: "keyboard", code: "KeyA", value: [-1, 0] }, { device: "keyboard", code: "KeyD", value: [1, 0] },
  { device: "keyboard", code: "ArrowUp", value: [0, -1] }, { device: "keyboard", code: "ArrowDown", value: [0, 1] },
  { device: "keyboard", code: "ArrowLeft", value: [-1, 0] }, { device: "keyboard", code: "ArrowRight", value: [1, 0] },
] satisfies InputBinding[]);

/** Keys the app owns while a game runs (the camera, pause and the round's cards): no game binds them. */
export const APP_KEYS: readonly string[] = Object.freeze(["KeyQ", "KeyE", "KeyR", "Escape", "Tab"]);

/**
 * A move stick as a world velocity on the ground, relative to the camera: +x walks toward the screen's right and -y
 * (W, up) away from the viewer, each along the ground under the camera. Diagonals are no faster than straight lines.
 * Without a camera the view is taken as looking along -z (the editor's default framing).
 */
export function screenMove(move: readonly [number, number], camera: Pick<CameraSample, "right"> | undefined, speed: number): Vec3 {
  const r = camera?.right ?? { x: 1, y: 0, z: 0 }, flat = Math.hypot(r.x, r.z);
  if (flat < 1e-6) return { x: 0, y: 0, z: 0 };
  const right = { x: r.x / flat, z: r.z / flat }, ahead = { x: right.z, z: -right.x };
  const [x, y] = move, along = -y, stick = Math.hypot(x, along), k = stick > 1 ? speed / stick : speed;
  return { x: (right.x * x + ahead.x * along) * k, y: 0, z: (right.z * x + ahead.z * along) * k };
}

/** What a click at the pointer would do ("ready") or why it would not ("blocked"), drawn beside the cursor. */
export const CURSOR_REPRESENTATION = "game.cursor";
export interface GameCursor { readonly state: "ready" | "blocked"; readonly label: string }
/** One short line of state for the HUD, beside its entity's name. */
export const STATUS_REPRESENTATION = "game.status";

const isObject = (v: JsonValue | undefined): v is JsonObject => Boolean(v) && typeof v === "object" && !Array.isArray(v);
export function gameCursor(value: JsonValue): GameCursor | undefined {
  if (!isObject(value) || (value.state !== "ready" && value.state !== "blocked") || typeof value.label !== "string" || !value.label) return undefined;
  return { state: value.state, label: value.label };
}

/**
 * Publish only what changed (a publication repaints the UI): `publish(ctx, port, value)` with this tick's context,
 * whose publish belongs to the tick that calls it.
 */
export function changePublisher() {
  const last = new Map<string, string>();
  return (ctx: { publish(port: string, value: JsonValue): void }, port: string, value: JsonValue) => {
    const json = JSON.stringify(value);
    if (last.get(port) === json) return;
    last.set(port, json);
    ctx.publish(port, value);
  };
}
