/**
 * The generic game HUD (lane G's kit): drawn for any behavior that publishes "game.hud" (lib/games/kit/hud.ts).
 *
 * Before the scene runs it is the round's card: title, intro, the controls legend and Play, which takes control of
 * the scene's player (the first controllable entity) and runs. While the scene prepares, the card says what it is
 * waiting on (the pane's activity, as the transport card would). While it runs it is a bar (score, timer, each
 * objective's progress and any "game.status" lines) over a legend strip at the bottom; at the end, the message with
 * Again (and Next, when a next level is authored). Esc pauses into a card with Resume and Restart. Again and Next are
 * the round's game-scoped actions, pressed through the input router like any other action. Again and Restart revert
 * the scene and then play it straight away, without its intro card. A scene with modes (a game's levels, SceneModes)
 * lists them on every card, so a level is one click (or its number key) from any card, never a trip to the library.
 *
 * While the HUD is up the game owns the screen: the editor's chrome is hidden (`.game-hud-screen` in globals.css) and
 * a card's backdrop keeps clicks off the scene. "Edit the scene" on the intro and pause cards hands the screen back.
 * A round that is playing pauses when the window loses focus. A scored game keeps its best score in this browser.
 *
 * The keyboard follows the games' conventions (docs/plans/games/controls.md): Enter or Space plays, resumes or goes
 * on, R restarts from a card, Esc pauses (and resumes), and 1-9 on a card open that mode. A result card ignores keys for its first second, so a fire
 * key still held from the last shot cannot skip it. The layer asks `keys` first and claims what it handles.
 * Nothing here names a game.
 */
import { Fragment, useEffect, useRef, useState, type MutableRefObject } from "react";
import type { InteractionView, JsonObject } from "../../interaction";
import { GAME_HUD_REPRESENTATION, gameHudState, keyCaps, parseControls, scoreFed, type GameControl, type GameHudCard } from "../../games/kit/hud";
import { STATUS_REPRESENTATION } from "../../games/kit/controls";
import { useSession } from "../../core/session/session-context";
import { ActivityIndicator } from "../../../components/ActivityIndicator";
import { usePaneActivity } from "../../../components/pane-activity";
import type { InteractionPane } from "./pane";
import type { SceneMode } from "../../core/scene-modes";

/** The behavior whose "game.hud" output this pane draws, if the scene is a game. */
export function gameHudSource(pane: InteractionPane, view: InteractionView) {
  for (const entity of view.document.entities) for (const behavior of entity.behaviors) {
    const plugin = pane.catalog.behaviorType(behavior.type);
    if (plugin?.outputs?.some(port => port.representation === GAME_HUD_REPRESENTATION)) return { entity, behavior, plugin };
  }
  return undefined;
}

/** The modes of the scene the HUD is drawn in (a game's levels; SceneModes), the open one, and how to open another. */
export interface GameHudModes {
  readonly current: string;
  readonly modes: readonly SceneMode[];
  readonly open: (modeId: string) => void;
}

/** The layer's keyboard hook: handle a key for the HUD, returning whether it was the HUD's. */
export type GameHudKeys = (code: string, repeat: boolean) => boolean;

/** The app's own keys in a game, appended to every game's legend (the camera and the pause). */
export const APP_CONTROLS: readonly GameControl[] = Object.freeze([
  { keys: "Q/E", label: "Turn view" }, { keys: "Scroll", label: "Zoom" }, { keys: "Alt+Drag", label: "Orbit" }, { keys: "Esc", label: "Pause" },
]);
const RESULT_KEY_DELAY_MS = 1000;

// ---- best scores: per scene and HUD entity, kept in this browser ---------------------------

/** What a best score is kept under. */
export const bestScoreKey = (sceneId: string, entityId: string) => `fluid.game.best:${sceneId}/${entityId}`;
export interface BestScore {
  readonly value?: number;
  /** The round just played set it. */
  readonly fresh: boolean;
}
type ScoreStore = Pick<Storage, "getItem" | "setItem">;

export function readBest(store: ScoreStore | undefined, key: string): number | undefined {
  try {
    const raw = store?.getItem(key);
    const value = raw === null || raw === undefined ? NaN : Number(raw);
    return Number.isFinite(value) ? value : undefined;
  } catch { return undefined; }
}

/** Record a finished round's score: a best is a score above the last best, and only a score above zero counts. */
export function recordBest(store: ScoreStore | undefined, key: string, score: number): BestScore {
  const best = readBest(store, key);
  if (!Number.isFinite(score) || score <= 0 || (best !== undefined && score <= best)) return { value: best, fresh: false };
  try { store?.setItem(key, String(score)); } catch { /* the best still shows for this visit */ }
  return { value: score, fresh: true };
}

const browserStore = (): ScoreStore | undefined => {
  try { return typeof window === "undefined" ? undefined : window.localStorage; } catch { return undefined; }
};

// ---- drawing ------------------------------------------------------------------------------

const text = (config: JsonObject, key: string) => typeof config[key] === "string" ? config[key] as string : "";
const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

function Caps({ keys }: { keys: string }) {
  return <span className="game-hud-caps">{keyCaps(keys).map((chord, i) => <Fragment key={i}>
    {i > 0 && <span className="game-hud-or">/</span>}
    {chord.map((cap, j) => <Fragment key={j}>{j > 0 && <span className="game-hud-plus">+</span>}<kbd>{cap}</kbd></Fragment>)}
  </Fragment>)}</span>;
}

/** Legend rows: a heading starts a new row (a player's own keys); an unnamed heading only breaks the row. */
export function Legend({ controls, className }: { controls: readonly GameControl[]; className: string }) {
  const rows: GameControl[][] = [[]];
  for (const control of controls) { if (control.heading && rows.at(-1)!.length) rows.push([]); if (!control.heading || control.label) rows.at(-1)!.push(control); }
  return <div className={className}>{rows.filter(row => row.length).map((row, r) => <ul key={r} className="game-hud-controls">
    {row.map(c => c.heading
      ? <li key={`#${c.label}`} className="game-hud-heading">{c.label}</li>
      : <li key={`${c.keys}:${c.label}`}>{c.keys && <Caps keys={c.keys} />}<span>{c.label}</span></li>)}
  </ul>)}</div>;
}
/** The app's keys on a card: a row of their own under the game's. */
const ROW_BREAK: GameControl = { keys: "", label: "", heading: true };

/** The scene's modes on a card: numbered (their keys), the open one marked; choosing another opens it. */
function ModePicker({ modes }: { modes: GameHudModes }) {
  return <div className="game-hud-modes" role="group" aria-label="Game mode" data-testid="game-hud-modes">
    {modes.modes.map((mode, i) => {
      const current = mode.id === modes.current;
      return <button key={mode.id} type="button" aria-pressed={current} data-testid={`game-hud-mode-${mode.id}`}
        onClick={() => { if (!current) modes.open(mode.id); }}>
        {i < 9 && <kbd>{i + 1}</kbd>}{mode.name}
      </button>;
    })}
  </div>;
}
/** A card's number key as the mode it opens, if it names another mode. */
const modeForKey = (modes: GameHudModes | undefined, code: string) => {
  const digit = /^(?:Digit|Numpad)([1-9])$/.exec(code)?.[1];
  const mode = digit ? modes?.modes[Number(digit) - 1] : undefined;
  return mode && mode.id !== modes!.current ? mode : undefined;
};

/** What the scene is waiting on before it can be played: the pane's activity, else the host's reason. */
function GameLoading({ readiness }: { readiness: InteractionView["readiness"] }) {
  const activity = usePaneActivity(useSession());
  const failed = readiness.state === "failed" || readiness.state === "unavailable";
  if (!failed && activity.entries.length > 0) return <ActivityIndicator title={activity.title} entries={activity.entries} />;
  return <p className={`game-hud-wait${failed ? " is-failed" : ""}`} role="status">{readiness.reasons[0] ?? "Getting the scene ready…"}</p>;
}

export function GameHud({ pane, view, keys, modes }: { pane: InteractionPane; view: InteractionView; keys?: MutableRefObject<GameHudKeys | undefined>; modes?: GameHudModes }) {
  const source = gameHudSource(pane, view);
  const sceneId = useSession().scene((scene) => scene.presetId);
  const release = useRef<(() => void) | undefined>(undefined);
  const [left, setLeft] = useState(false);
  const resultAt = useRef<number | undefined>(undefined);
  /** Again or Restart was pressed: play the reverted scene as soon as it is ready, without its intro card. */
  const replay = useRef(false);
  /** Pauses a round that is playing; called when the window loses focus. */
  const pauseIfPlaying = useRef<() => void>(() => {});
  useEffect(() => () => release.current?.(), []);
  useEffect(() => { if (view.running) setLeft(false); }, [view.running]);

  const publication = source && view.publications?.find(p => p.entityId === source.entity.id && p.behaviorId === source.behavior.id && p.representation === GAME_HUD_REPRESENTATION);
  const state = publication ? gameHudState(publication.value) : undefined;
  const ended = Boolean(state && state.status !== "play");
  if (!ended) resultAt.current = undefined;
  else resultAt.current ??= performance.now();
  const player = view.controlCandidates.find(c => c.availability.available)?.entityId;
  const ready = view.readiness.state === "ready";
  const paused = !view.running && Boolean(state) && !ended;
  const intro = !view.running && !state;
  const scored = source !== undefined && scoreFed(view.document, source.entity.id, source.behavior.id);
  const bestKey = source && scored ? bestScoreKey(sceneId, source.entity.id) : undefined;
  const [best, setBest] = useState<BestScore | undefined>(undefined);
  // The stored best on a new round; the round's own score once it ends (recorded once, as it ends).
  useEffect(() => {
    if (!bestKey) { setBest(undefined); return; }
    setBest(ended && state ? recordBest(browserStore(), bestKey, state.score) : { value: readBest(browserStore(), bestKey), fresh: false });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ended, bestKey]);

  /** A game action is a button press through the router: down now, up on the next frame. */
  const press = (actionId: string) => {
    if (!source || !pane.router.virtual(source.entity.id, source.behavior.id, actionId, true)) return;
    replay.current = actionId === "restart";
    pane.pumpInput();
    const frame = requestAnimationFrame(() => { pane.router.virtual(source.entity.id, source.behavior.id, actionId, false); pane.pumpInput(); release.current = undefined; });
    release.current = () => cancelAnimationFrame(frame);
  };
  const play = () => { if (ready) void (player ? pane.control(player) : pane.transport("play")); };
  const pause = () => {
    if (typeof document !== "undefined" && document.pointerLockElement) document.exitPointerLock();
    void pane.transport("pause");
  };
  /** Restart from a paused card: the round's restart is an input, and input needs the scene running. */
  const restart = async () => {
    if (!view.running) {
      if (!ready) return;
      const result = await (player ? pane.control(player) : pane.transport("play"));
      if (!result.accepted) return;
    }
    requestAnimationFrame(() => press("restart"));
  };
  const leave = () => { replay.current = false; setLeft(true); void pane.release(); };
  pauseIfPlaying.current = () => { if (view.running && state && !ended && !left) pause(); };

  // Again: the revert lands as an intro card, and the scene plays once it is ready.
  useEffect(() => {
    if (intro && ready && replay.current && !left) { replay.current = false; play(); }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [intro, ready, left]);
  // A round playing in a window that has lost focus pauses: keys and clicks have gone elsewhere.
  useEffect(() => {
    const away = () => pauseIfPlaying.current();
    const hidden = () => { if (document.visibilityState !== "visible") away(); };
    window.addEventListener("blur", away);
    document.addEventListener("visibilitychange", hidden);
    return () => { window.removeEventListener("blur", away); document.removeEventListener("visibilitychange", hidden); };
  }, []);

  if (keys) keys.current = !source ? undefined : (code, repeat) => {
    const confirm = code === "Enter" || code === "NumpadEnter" || code === "Space";
    const mode = modeForKey(modes, code);
    if (left) return false;
    if (intro) {
      if (!mode && !confirm) return false;
      if (!repeat) { if (mode) modes!.open(mode.id); else play(); }
      return true;
    }
    if (paused) {
      if (!mode && !confirm && code !== "Escape" && code !== "KeyR") return false;
      if (!repeat) { if (mode) modes!.open(mode.id); else if (code === "KeyR") void restart(); else play(); }
      return true;
    }
    if (ended && view.running) {
      if (!confirm && code !== "KeyR" && !mode) return false;
      if (!repeat && performance.now() - (resultAt.current ?? 0) >= RESULT_KEY_DELAY_MS) {
        if (mode) modes!.open(mode.id);
        else press(code !== "KeyR" && state!.canAdvance ? "next" : "restart");
      }
      return true;
    }
    if (view.running && code === "Escape") { if (!repeat) pause(); return true; }
    return false;
  };
  if (!source) return null;

  const card: GameHudCard = { title: text(source.behavior.config, "title") || source.entity.name, intro: text(source.behavior.config, "intro"),
    controls: parseControls(text(source.behavior.config, "controls")) };
  const legend = (className: string) => <Legend className={className} controls={[...card.controls, ROW_BREAK, ...APP_CONTROLS]} />;
  const failed = view.readiness.state === "failed" || view.readiness.state === "unavailable";

  if (left && !view.running) return null;
  if (intro || paused) {
    return <div className="game-hud-screen" data-game-screen={paused ? "paused" : "intro"} data-testid="game-hud-screen">
      <div className="game-hud-backdrop" aria-hidden />
      <div className="game-hud-card" role="dialog" aria-label={card.title} data-testid={paused ? "game-hud-paused" : "game-hud-card"}>
        {paused ? <><small className="game-hud-eyebrow">{card.title}</small><h2>Paused</h2></> : <h2>{card.title}</h2>}
        {modes && <ModePicker modes={modes} />}
        {!paused && card.intro && <p>{card.intro}</p>}
        {legend("game-hud-legend")}
        {!paused && best?.value !== undefined && <p className="game-hud-best" data-testid="game-hud-best">Best: {best.value} points</p>}
        {!ready && <GameLoading readiness={view.readiness} />}
        <div className="game-hud-actions">
          <button type="button" className="game-hud-play" data-testid="game-hud-play" disabled={!ready} onClick={play}>
            {ready ? <>{paused ? "Resume" : "Play"} <kbd>Enter</kbd></> : failed ? "Can't start" : "Loading…"}
          </button>
          {paused && <button type="button" data-testid="game-hud-restart" disabled={!ready} onClick={() => void restart()}>Restart <kbd>R</kbd></button>}
        </div>
        <button type="button" className="game-hud-leave" data-testid="game-hud-leave" onClick={leave}>{paused ? "Leave the game to edit the scene" : "Edit the scene instead"}</button>
      </div>
    </div>;
  }

  const statuses = new Map<string, string[]>();
  for (const p of view.publications ?? []) {
    if (p.representation !== STATUS_REPRESENTATION || typeof p.value !== "string" || !p.value) continue;
    statuses.set(p.entityId, [...statuses.get(p.entityId) ?? [], p.value]);
  }
  const name = (entityId: string) => view.document.entities.find(e => e.id === entityId)?.name ?? entityId;
  return <div className="game-hud-screen" data-game-screen={ended ? state!.status : "play"} data-testid="game-hud-screen">
    <div className="game-hud-bar" role="status" aria-live="polite" data-testid="game-hud-bar">
      <strong>{card.title}</strong>
      {state && scored && <span className="game-hud-score" data-testid="game-hud-score">{state.score}{state.target !== undefined ? ` / ${state.target}` : ""} pts</span>}
      {state?.timeLeft_s !== undefined && <span className={`game-hud-timer${state.timeLeft_s <= 10 ? " is-low" : ""}`}>{clock(state.timeLeft_s)}</span>}
      {state?.objectives.map(o => <span key={o.id} className={`game-hud-objective${o.done ? " is-done" : ""}`}>
        <span>{o.label}</span>
        <meter min={0} max={o.target} value={Math.min(o.value, o.target)} />
        <small>{o.value}/{o.target}{o.unit ? ` ${o.unit}` : ""}</small>
      </span>)}
      {[...statuses].map(([entityId, lines]) => <span key={entityId} className="game-hud-status" data-testid="game-hud-status">
        <b>{name(entityId)}</b> {lines.join(" · ")}
      </span>)}
    </div>
    {!ended && <Legend className="game-hud-strip" controls={[...card.controls, { keys: "Esc", label: "Pause" }]} />}
    {state && ended && <>
      <div className="game-hud-backdrop" aria-hidden />
      <div className={`game-hud-card is-${state.status}`} role="dialog" data-testid="game-hud-result">
        <h2>{state.status === "won" ? "You did it!" : "Round over"}</h2>
        {state.message && <p>{state.message}</p>}
        {scored && <p className="game-hud-final" data-testid="game-hud-final">{state.score} points</p>}
        {scored && best?.fresh && <p className="game-hud-best is-new" data-testid="game-hud-best">New best!</p>}
        {scored && best && !best.fresh && best.value !== undefined && <p className="game-hud-best" data-testid="game-hud-best">Best: {best.value} points</p>}
        <div className="game-hud-actions">
          <button type="button" className={state.canAdvance ? "" : "game-hud-play"} data-testid="game-hud-restart" onClick={() => press("restart")}>Again <kbd>{state.canAdvance ? "R" : "Enter"}</kbd></button>
          {state.canAdvance && <button type="button" className="game-hud-play" data-testid="game-hud-next" onClick={() => press("next")}>Next level <kbd>Enter</kbd></button>}
        </div>
        {modes && <ModePicker modes={modes} />}
      </div>
    </>}
  </div>;
}
