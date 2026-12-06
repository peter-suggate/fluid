/**
 * The round: intro, play, won or lost, and reset (docs/plans/games/PLAN.md, lane G's kit).
 *
 * One `game.round` entity per game scene. Before the scene runs the HUD shows its card (title, intro, controls);
 * the first tick starts play. Other behaviors drive it through connections: `score` (a number added to the score),
 * `objective` (one objective's progress, by id) and `outcome` ({ result: "won" | "lost", message }). It ends by its
 * `win` rule or its timer, emits `phase` ("play", "won", "lost") on every change, and publishes the HUD state.
 * Restart reverts the authored scene through the `scene` host capability (the app's own revert, the save/load
 * path); Next opens the authored next level. Both are game-scoped actions: HUD buttons, no keys.
 */
import type { ActionSample, BehaviorPlugin, BehaviorTickContext, EntityKindPlugin, JsonObject, JsonValue } from "../../interaction/contracts";
import type { PhysicsBehaviorFactory } from "../../interaction/runtime/physics";
import { SCENE_CAPABILITY } from "../../interaction/runtime/capabilities";
import { GAME_HUD_REPRESENTATION, HUD_SCORE_PORT, type GameHudState, type GameObjective } from "./hud";
import { gameEditor, gameSchema, num, str, type SettingRule } from "./schema";

export const ROUND_KIND = "game.round";
export const ROUND_BEHAVIOR = "game.round";
export const PHASE_REPRESENTATION = "game.phase";
export const SCORE_REPRESENTATION = "game.score";
export const OBJECTIVE_REPRESENTATION = "game.objective";
export const OUTCOME_REPRESENTATION = "game.outcome";
export type RoundPhase = "play" | "won" | "lost";

const rules: Record<string, SettingRule> = {
  durationS: { min: 0, max: 3600 }, target: { min: 0, max: 1e6 },
  win: { choices: ["score", "objectives", "survive"] }, title: { maxLength: 80 }, intro: { maxLength: 400 },
  controls: { maxLength: 200 }, next: { maxLength: 120 }, won: { maxLength: 160 }, lost: { maxLength: 160 },
};
const schema = gameSchema({ title: "Game", intro: "", controls: "", durationS: 120, target: 0, win: "score", next: "", won: "Well done!", lost: "Out of time." }, rules);

export const roundPorts = {
  score: { id: HUD_SCORE_PORT, representation: SCORE_REPRESENTATION, lifetime: "frame" as const },
  objective: { id: "objective", representation: OBJECTIVE_REPRESENTATION, lifetime: "frame" as const },
  outcome: { id: "outcome", representation: OUTCOME_REPRESENTATION, lifetime: "frame" as const },
  phase: { id: "phase", representation: PHASE_REPRESENTATION, lifetime: "frame" as const },
  hud: { id: "hud", representation: GAME_HUD_REPRESENTATION, lifetime: "frame" as const },
};

export const roundBehavior: BehaviorPlugin = {
  id: ROUND_BEHAVIOR, schema, editor: gameEditor("Round", "Game", 0, schema, rules),
  provides: ["game.round"], requiresHost: [SCENE_CAPABILITY], phases: [{ phase: "after-physics" }],
  actions: [
    { id: "restart", label: "Restart", kind: "button", scope: "game", bindings: [] },
    { id: "next", label: "Next level", kind: "button", scope: "game", bindings: [] },
  ],
  inputs: [roundPorts.score, roundPorts.objective, roundPorts.outcome],
  outputs: [roundPorts.phase, roundPorts.hud],
};

export const roundKind: EntityKindPlugin = {
  id: ROUND_KIND, schema, editor: gameEditor("Game round", "Game", 0, schema, rules),
  placement: { alignment: "upright", overlap: "allow" },
  preview: () => ({ shape: "box", dimensions_m: { x: 0.3, y: 0.3, z: 0.3 } }),
  compose: config => [{ id: "round", type: ROUND_BEHAVIOR, version: schema.version, config }],
};

export const pressed = (ctx: BehaviorTickContext, actionId: string) => ctx.input.actions.some((a: ActionSample) =>
  a.entityId === ctx.entity.id && a.behaviorId === ctx.behavior.id && a.actionId === actionId && a.edge === "pressed");
export const held = (ctx: BehaviorTickContext, actionId: string) => ctx.input.actions.some((a: ActionSample) =>
  a.entityId === ctx.entity.id && a.behaviorId === ctx.behavior.id && a.actionId === actionId && a.value === true);

const isObject = (v: JsonValue): v is JsonObject => Boolean(v) && typeof v === "object" && !Array.isArray(v);

export const roundRuntime: PhysicsBehaviorFactory = { type: ROUND_BEHAVIOR, create: (_entity, behavior) => {
  const config = behavior.config, duration = num(config, "durationS"), target = num(config, "target"), win = str(config, "win"), next = str(config, "next");
  let status: RoundPhase = "play", score = 0, elapsed = 0, started = false, message = "", last = "";
  const objectives = new Map<string, GameObjective>();
  const end = (result: RoundPhase, why: string) => { if (status === "play") { status = result; message = why; } };
  return { tick: (_phase, ctx) => {
    const before = status;
    for (const event of ctx.events) {
      if (event.target.port === "score" && typeof event.value === "number" && Number.isFinite(event.value)) { if (status === "play") score += event.value; }
      else if (event.target.port === "objective" && isObject(event.value) && typeof event.value.id === "string" && typeof event.value.label === "string"
        && typeof event.value.value === "number" && typeof event.value.target === "number") {
        const o = event.value;
        objectives.set(o.id as string, { id: o.id as string, label: o.label as string, value: o.value as number, target: o.target as number, done: typeof o.done === "boolean" ? o.done : (o.value as number) >= (o.target as number), ...(typeof o.unit === "string" ? { unit: o.unit } : {}) });
      } else if (event.target.port === "outcome" && isObject(event.value) && (event.value.result === "won" || event.value.result === "lost")) {
        end(event.value.result, typeof event.value.message === "string" ? event.value.message : str(config, event.value.result));
      }
    }
    if (pressed(ctx, "restart")) ctx.enqueue({ kind: "host", capability: SCENE_CAPABILITY, command: "revert", payload: {} });
    if (pressed(ctx, "next") && status === "won" && next) ctx.enqueue({ kind: "host", capability: SCENE_CAPABILITY, command: "open", payload: { sceneId: next } });
    if (status === "play") {
      elapsed += ctx.dt_s;
      if (win === "score" && target > 0 && score >= target) end("won", str(config, "won"));
      if (win === "objectives" && objectives.size > 0 && [...objectives.values()].every(o => o.done)) end("won", str(config, "won"));
      if (duration > 0 && elapsed >= duration) {
        if (win === "survive") end("won", str(config, "won"));
        else end("lost", str(config, "lost"));
      }
    }
    if (!started || status !== before) { started = true; ctx.emit("phase", status); }
    const state: GameHudState = { status, score: Math.round(score), objectives: [...objectives.values()], canAdvance: status === "won" && next !== "",
      ...(target > 0 ? { target } : {}), ...(duration > 0 ? { timeLeft_s: Math.max(0, Math.ceil(duration - elapsed)) } : {}), ...(message ? { message } : {}) };
    const json = JSON.stringify(state);
    if (json !== last) { last = json; ctx.publish("hud", state as unknown as JsonValue); }
  }, dispose() { objectives.clear(); } };
} };
