/**
 * A fluid gate: the scene's inflow, driven through the `fluid-source` host capability. It opens when the round plays
 * and shuts when it ends; with a duty cycle it runs in waves, each `onS` long, separated by pauses that shrink by
 * `pauseScale` per wave (a reservoir that fills faster and faster). The scene authors its inflow enabled: the gate
 * only switches it, it never changes the nozzle.
 */
import type { BehaviorPlugin, EntityKindPlugin, JsonValue } from "../../interaction/contracts";
import type { PhysicsBehaviorFactory } from "../../interaction/runtime/physics";
import { FLUID_SOURCE_CAPABILITY } from "../../interaction/runtime/capabilities";
import { roundPorts } from "./round";
import { gameEditor, gameSchema, num, type SettingRule } from "./schema";

export const FLUID_GATE_KIND = "game.fluid-gate";
export const FLUID_GATE_BEHAVIOR = "game.fluid-gate";
const rules: Record<string, SettingRule> = { onS: { min: 0, max: 600 }, pauseS: { min: 0, max: 600 }, pauseScale: { min: 0.05, max: 1 }, minPauseS: { min: 0, max: 600 } };
const schema = gameSchema({ onS: 0, pauseS: 0, pauseScale: 1, minPauseS: 0 }, rules);
const wavePort = { id: "wave", representation: "game.wave", lifetime: "frame" as const };

export const fluidGateBehavior: BehaviorPlugin = {
  id: FLUID_GATE_BEHAVIOR, schema, editor: gameEditor("Fluid gate", "Game", 3, schema, rules),
  requiresHost: [FLUID_SOURCE_CAPABILITY], phases: [{ phase: "before-physics" }],
  inputs: [roundPorts.phase], outputs: [wavePort],
};
export const fluidGateKind: EntityKindPlugin = {
  id: FLUID_GATE_KIND, schema, editor: gameEditor("Fluid gate", "Game", 3, schema, rules),
  placement: { alignment: "upright", overlap: "allow" },
  preview: () => ({ shape: "box", dimensions_m: { x: 0.2, y: 0.2, z: 0.2 } }),
  compose: config => [{ id: "gate", type: FLUID_GATE_BEHAVIOR, version: schema.version, config }],
};

/** Whether the gate is open `t` seconds into play, and which wave it is in (1-based; pauses shrink each wave). */
export function gateState(t: number, onS: number, pauseS: number, pauseScale: number, minPauseS: number): { open: boolean; wave: number } {
  if (!(onS > 0 && pauseS > 0)) return { open: true, wave: 1 };
  let start = 0, pause = pauseS;
  for (let wave = 1; wave < 10_000; wave++) {
    if (t < start + onS) return { open: true, wave };
    if (t < start + onS + pause) return { open: false, wave };
    start += onS + pause; pause = Math.max(minPauseS, pause * pauseScale);
  }
  return { open: true, wave: 10_000 };
}

export const fluidGateRuntime: PhysicsBehaviorFactory = { type: FLUID_GATE_BEHAVIOR, create: () => {
  let phase: JsonValue = "play", t = 0, open: boolean | undefined, wave = 0;
  return { tick: (_phase, ctx) => {
    for (const event of ctx.events) if (event.target.port === roundPorts.phase.id) phase = event.value;
    const c = ctx.behavior.config, state = gateState(t, num(c, "onS"), num(c, "pauseS"), num(c, "pauseScale"), num(c, "minPauseS"));
    const want = phase === "play" && state.open;
    if (want !== open) { open = want; ctx.enqueue({ kind: "host", capability: FLUID_SOURCE_CAPABILITY, command: "inflow", payload: { enabled: want } }); }
    if (phase === "play" && state.wave !== wave) { wave = state.wave; ctx.emit("wave", wave); }
    if (phase === "play") t += ctx.dt_s;
  }, dispose() {} };
} };
