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
import { GameHud, bestScoreKey, gameHudSource, readBest, recordBest } from "../game-hud";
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
const draw = (view: InteractionView) => renderToStaticMarkup(createElement(GameHud, { pane, view }));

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
