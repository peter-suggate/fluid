/**
 * The generic game HUD's data (representation "game.hud"): a round behavior publishes its dynamic state on an output
 * of this representation, and the interactive UI draws it with the round's static config (title, intro, controls).
 * Any behavior can publish it; the UI knows the representation, never the game.
 */
import type { JsonObject, JsonValue } from "../../interaction/contracts";

export const GAME_HUD_REPRESENTATION = "game.hud";

export interface GameObjective { readonly id: string; readonly label: string; readonly value: number; readonly target: number; readonly unit?: string; readonly done: boolean }
export interface GameHudState {
  readonly status: "play" | "won" | "lost";
  readonly score: number;
  readonly target?: number;
  readonly timeLeft_s?: number;
  readonly message?: string;
  readonly objectives: readonly GameObjective[];
  /** A next level is authored and open to the player now. */
  readonly canAdvance: boolean;
}
/** The static half, read from the round's config before anything has run (the intro card). */
export interface GameHudCard {
  readonly title: string;
  readonly intro: string;
  readonly controls: readonly { readonly keys: string; readonly label: string }[];
}

/** "Left drag: Dig | Right drag: Build" as legend rows. */
export function parseControls(text: string): GameHudCard["controls"] {
  return text.split("|").map(item => item.trim()).filter(Boolean).map(item => {
    const at = item.indexOf(":");
    return at < 0 ? { keys: "", label: item } : { keys: item.slice(0, at).trim(), label: item.slice(at + 1).trim() };
  });
}

const isObject = (v: JsonValue | undefined): v is JsonObject => Boolean(v) && typeof v === "object" && !Array.isArray(v);
/** A published value as HUD state, or undefined when it is not one (the UI then draws nothing for it). */
export function gameHudState(value: JsonValue): GameHudState | undefined {
  if (!isObject(value) || !["play", "won", "lost"].includes(value.status as string) || typeof value.score !== "number" || !Array.isArray(value.objectives)) return undefined;
  const objectives = (value.objectives as readonly JsonValue[]).filter(isObject).filter(o => typeof o.id === "string" && typeof o.label === "string"
    && typeof o.value === "number" && typeof o.target === "number").map(o => ({ id: o.id as string, label: o.label as string, value: o.value as number,
    target: o.target as number, done: o.done === true, ...(typeof o.unit === "string" ? { unit: o.unit } : {}) }));
  return { status: value.status as GameHudState["status"], score: value.score, objectives, canAdvance: value.canAdvance === true,
    ...(typeof value.target === "number" ? { target: value.target } : {}),
    ...(typeof value.timeLeft_s === "number" ? { timeLeft_s: value.timeLeft_s } : {}),
    ...(typeof value.message === "string" ? { message: value.message } : {}) };
}
