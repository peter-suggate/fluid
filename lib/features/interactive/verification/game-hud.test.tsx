import "../../../methods";
import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { sceneDocument } from "../../../core/scene-definition";
import { interactionCatalog } from "../../../interaction/installed";
import type { InteractionView, JsonValue } from "../../../interaction/contracts";
import { GAME_HUD_REPRESENTATION, scoreFed } from "../../../games/kit/hud";
import { gameScenes } from "../../../games/registry";
import { sceneModesFor } from "../../../core/scenes";
import { GameHud, bestScoreKey, gameHudSource, readBest, recordBest, type GameHudKeys, type GameHudModes } from "../game-hud";
import type { InteractionPane } from "../pane";

const pane = { catalog: interactionCatalog } as unknown as InteractionPane;
const definition = (prefix: string) => {
  const found = gameScenes.find(d => d.id.startsWith(prefix));
  assert.ok(found, `a ${prefix} scene`);
  return found;
};
function viewOf(prefix: string, overrides: Partial<InteractionView> = {}, hud?: JsonValue): InteractionView {
  const document = sceneDocument(definition(prefix)).interaction!;
  const base: InteractionView = { generation: 0, documentRevision: 0, document, readiness: { state: "ready", reasons: [] }, running: false, context: "edit", controlCandidates: [] };
  const source = gameHudSource(pane, base)!;
  return { ...base, ...overrides,
    ...(hud === undefined ? {} : { publications: [{ entityId: source.entity.id, behaviorId: source.behavior.id, port: "hud", representation: GAME_HUD_REPRESENTATION, value: hud }] }) };
}
const draw = (view: InteractionView, modes?: GameHudModes, keys?: { current: GameHudKeys | undefined }) =>
  renderToStaticMarkup(createElement(GameHud, { pane, view, modes, keys }));

test('a best score is a finished round above the last best, above zero, kept per scene and HUD entity', () => {
  const kept = new Map<string, string>();
  const store = { getItem: (k: string) => kept.get(k) ?? null, setItem: (k: string, v: string) => { kept.set(k, v); } };
  const key = bestScoreKey('dam-keeper', 'round');
  assert.equal(key, 'fluid.game.best:dam-keeper/round');
  assert.equal(readBest(store, key), undefined);
  assert.deepEqual(recordBest(store, key, 0), { value: undefined, fresh: false }, 'nothing scored is no best');
  assert.deepEqual(recordBest(store, key, 30), { value: 30, fresh: true });
  assert.deepEqual(recordBest(store, key, 20), { value: 30, fresh: false });
  assert.deepEqual(recordBest(store, key, 30), { value: 30, fresh: false }, 'a tie is not a new best');
  assert.deepEqual(recordBest(store, key, 45), { value: 45, fresh: true });
  assert.equal(readBest(store, bestScoreKey('dam-keeper', 'other')), undefined);
  kept.set(key, 'junk');
  assert.equal(readBest(store, key), undefined, 'an unreadable entry is no best');
  const denied = { getItem: () => { throw new Error('denied'); }, setItem: () => { throw new Error('denied'); } };
  assert.equal(readBest(denied, key), undefined);
  assert.deepEqual(recordBest(denied, key, 10), { value: 10, fresh: true }, 'a denied store still shows the best for this visit');
  assert.equal(readBest(undefined, key), undefined);
});

test('a game keeps score only where its document feeds the HUD source a score: the duel keeps none', () => {
  for (const scene of gameScenes) {
    const view = viewOf(scene.id);
    const source = gameHudSource(pane, view);
    assert.ok(source, `${scene.id} has a HUD source`);
    assert.equal(scoreFed(view.document, source.entity.id, source.behavior.id), !scene.id.startsWith('broadside'), scene.id);
  }
});

test('the intro card owns the screen: a backdrop, Play once ready, a way back to the editor, and the loading state while it prepares', () => {
  const ready = draw(viewOf('dam-keeper'));
  assert.match(ready, /data-game-screen="intro"/);
  assert.match(ready, /class="game-hud-backdrop"/);
  assert.match(ready, /Play <kbd>Enter<\/kbd>/);
  assert.match(ready, /Edit the scene instead/);
  assert.doesNotMatch(ready, /game-hud-wait/);
  const preparing = draw(viewOf('dam-keeper', { readiness: { state: 'preparing', reasons: ['Waiting for fluid adapter to be ready'] } }));
  assert.match(preparing, /disabled="">Loading…<\/button>/);
  assert.match(preparing, /Waiting for fluid adapter to be ready/, 'with no pane activity, the host says what it waits on');
  const failed = draw(viewOf('dam-keeper', { readiness: { state: 'failed', reasons: ['Simulation stopped'] } }));
  assert.match(failed, /Can&#x27;t start/);
  assert.match(failed, /game-hud-wait is-failed[^>]*>Simulation stopped/);
});

test('playing shows the score only in a scored game; the result card shows points only there', () => {
  const play = { status: 'play', score: 0, objectives: [], canAdvance: false, timeLeft_s: 60 } as JsonValue;
  const dam = draw(viewOf('dam-keeper', { running: true, context: 'play' }, play));
  assert.match(dam, /data-game-screen="play"/);
  assert.match(dam, /data-testid="game-hud-score">0 pts/);
  assert.doesNotMatch(dam, /game-hud-backdrop/, 'play leaves the scene clickable');
  const duel = draw(viewOf('broadside', { running: true }, play));
  assert.doesNotMatch(duel, /pts/);
  const won = { status: 'won', score: 0, objectives: [], canAdvance: false, message: 'Jackdaw founders. Player 2 wins the broadside!' } as JsonValue;
  const duelOver = draw(viewOf('broadside', { running: true }, won));
  assert.match(duelOver, /data-game-screen="won"/);
  assert.match(duelOver, /Player 2 wins the broadside!/);
  assert.match(duelOver, /class="game-hud-backdrop"/, 'the result card keeps clicks off the scene');
  assert.doesNotMatch(duelOver, /points/);
  const lost = { status: 'lost', score: 40, objectives: [], canAdvance: false, message: 'The village is flooded.' } as JsonValue;
  assert.match(draw(viewOf('dam-keeper', { running: true }, lost)), /data-testid="game-hud-final">40 points/);
});

test('the pause card offers Resume, Restart and Leave over a backdrop', () => {
  const paused = draw(viewOf('canal-digger', { running: false }, { status: 'play', score: 5, objectives: [], canAdvance: false } as JsonValue));
  assert.match(paused, /data-game-screen="paused"/);
  assert.match(paused, /Resume <kbd>Enter<\/kbd>/);
  assert.match(paused, /Restart <kbd>R<\/kbd>/);
  assert.match(paused, /Leave the game to edit the scene/);
  assert.match(paused, /class="game-hud-backdrop"/);
});

test('a scene with modes lists them on every card, the open one marked; a number key on a card opens another', () => {
  const opened: string[] = [];
  const modes: GameHudModes = { current: 'canal-digger-1', modes: sceneModesFor('canal-digger-1')!.modes, open: id => { opened.push(id); } };
  const keys: { current: GameHudKeys | undefined } = { current: undefined };
  const intro = draw(viewOf('canal-digger'), modes, keys);
  assert.match(intro, /role="group" aria-label="Game mode" data-testid="game-hud-modes"/);
  assert.match(intro, /aria-pressed="true" data-testid="game-hud-mode-canal-digger-1"><kbd>1<\/kbd>First furrow/);
  assert.match(intro, /aria-pressed="false" data-testid="game-hud-mode-canal-digger-2"><kbd>2<\/kbd>Wheel and walls/);
  assert.match(intro, /data-testid="game-hud-mode-canal-digger-3"><kbd>3<\/kbd>Boat run/);
  assert.equal(keys.current!('Digit1', false), false, 'the open mode is no key of the HUD');
  assert.equal(keys.current!('Digit9', false), false, 'nor is a mode the scene lacks');
  assert.equal(keys.current!('Digit3', true), true);
  assert.deepEqual(opened, [], 'a held key opens nothing');
  assert.equal(keys.current!('Numpad2', false), true);
  assert.deepEqual(opened, ['canal-digger-2']);
  const paused = draw(viewOf('canal-digger', { running: false }, { status: 'play', score: 5, objectives: [], canAdvance: false } as JsonValue), modes, keys);
  assert.match(paused, /data-game-screen="paused"[\s\S]*data-testid="game-hud-modes"/);
  assert.equal(keys.current!('Digit3', false), true);
  assert.deepEqual(opened, ['canal-digger-2', 'canal-digger-3']);
  const lost = draw(viewOf('canal-digger', { running: true }, { status: 'lost', score: 5, objectives: [], canAdvance: false } as JsonValue), modes, keys);
  assert.match(lost, /data-testid="game-hud-result"[\s\S]*data-testid="game-hud-modes"/);
  assert.equal(keys.current!('Digit2', false), true, 'a result card claims a mode key');
  assert.deepEqual(opened, ['canal-digger-2', 'canal-digger-3'], 'but ignores it for its first second');
  assert.doesNotMatch(draw(viewOf('dam-keeper')), /game-hud-modes/, 'a scene without modes lists none');
});
