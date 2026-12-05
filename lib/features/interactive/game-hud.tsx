/**
 * The generic game HUD (lane G's kit): drawn for any behavior that publishes "game.hud" (lib/games/kit/hud.ts).
 *
 * Before the scene runs it is the round's card: title, intro, the controls legend and Play, which takes control of
 * the scene's player (the first controllable entity) and runs. While it runs it is a bar: score, timer and each
 * objective's progress; at the end, the message with Again (and Next, when a next level is authored). Those two are
 * the round's game-scoped actions, pressed through the input router like any other action. Nothing here names a game.
 */
import { useEffect, useRef } from "react";
import type { InteractionView, JsonObject } from "../../interaction";
import { GAME_HUD_REPRESENTATION, gameHudState, parseControls, type GameHudCard } from "../../games/kit/hud";
import type { InteractionPane } from "./pane";

function hudSource(pane: InteractionPane, view: InteractionView) {
  for (const entity of view.document.entities) for (const behavior of entity.behaviors) {
    const plugin = pane.catalog.behaviorType(behavior.type);
    if (plugin?.outputs?.some(port => port.representation === GAME_HUD_REPRESENTATION)) return { entity, behavior, plugin };
  }
  return undefined;
}

const text = (config: JsonObject, key: string) => typeof config[key] === "string" ? config[key] as string : "";
const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

export function GameHud({ pane, view }: { pane: InteractionPane; view: InteractionView }) {
  const source = hudSource(pane, view);
  const release = useRef<(() => void) | undefined>(undefined);
  useEffect(() => () => release.current?.(), []);
  if (!source) return null;
  const card: GameHudCard = { title: text(source.behavior.config, "title") || source.entity.name, intro: text(source.behavior.config, "intro"),
    controls: parseControls(text(source.behavior.config, "controls")) };
  const publication = view.publications?.find(p => p.entityId === source.entity.id && p.behaviorId === source.behavior.id && p.representation === GAME_HUD_REPRESENTATION);
  const state = publication ? gameHudState(publication.value) : undefined;
  const player = view.controlCandidates.find(c => c.availability.available)?.entityId;
  const ready = view.readiness.state === "ready";
  /** A game action is a button press through the router: down now, up on the next frame. */
  const press = (actionId: string) => {
    if (!pane.router.virtual(source.entity.id, source.behavior.id, actionId, true)) return;
    pane.pumpInput();
    const frame = requestAnimationFrame(() => { pane.router.virtual(source.entity.id, source.behavior.id, actionId, false); pane.pumpInput(); release.current = undefined; });
    release.current = () => cancelAnimationFrame(frame);
  };
  const legend = card.controls.length > 0 && <ul className="game-hud-controls">
    {card.controls.map(c => <li key={`${c.keys}:${c.label}`}>{c.keys && <kbd>{c.keys}</kbd>}<span>{c.label}</span></li>)}
  </ul>;

  if (!view.running && (!state || state.status === "play")) {
    return <div className="game-hud-card" role="dialog" aria-label={card.title} data-testid="game-hud-card">
      <h2>{card.title}</h2>
      {card.intro && <p>{card.intro}</p>}
      {legend}
      <button type="button" className="game-hud-play" data-testid="game-hud-play" disabled={!ready}
        onClick={() => void (player ? pane.control(player) : pane.transport("play"))}>
        {ready ? state ? "Resume" : "Play" : view.readiness.reasons[0] ?? "Preparing…"}
      </button>
    </div>;
  }
  return <>
    <div className="game-hud-bar" role="status" aria-live="polite" data-testid="game-hud-bar">
      <strong>{card.title}</strong>
      {state && <span className="game-hud-score" data-testid="game-hud-score">{state.score}{state.target !== undefined ? ` / ${state.target}` : ""} pts</span>}
      {state?.timeLeft_s !== undefined && <span className={`game-hud-timer${state.timeLeft_s <= 10 ? " is-low" : ""}`}>{clock(state.timeLeft_s)}</span>}
      {state?.objectives.map(o => <span key={o.id} className={`game-hud-objective${o.done ? " is-done" : ""}`}>
        <span>{o.label}</span>
        <meter min={0} max={o.target} value={Math.min(o.value, o.target)} />
        <small>{o.value}/{o.target}{o.unit ? ` ${o.unit}` : ""}</small>
      </span>)}
      {legend}
    </div>
    {state && state.status !== "play" && <div className={`game-hud-card is-${state.status}`} role="dialog" data-testid="game-hud-result">
      <h2>{state.status === "won" ? "You did it!" : "Round over"}</h2>
      {state.message && <p>{state.message}</p>}
      <p className="game-hud-final">{state.score} points</p>
      <div className="game-hud-actions">
        <button type="button" data-testid="game-hud-restart" onClick={() => press("restart")}>Again</button>
        {state.canAdvance && <button type="button" className="game-hud-play" data-testid="game-hud-next" onClick={() => press("next")}>Next level</button>}
      </div>
    </div>}
  </>;
}
