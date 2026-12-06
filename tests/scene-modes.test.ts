/**
 * A scene played in several modes (lib/core/scene-modes.ts): a game's levels are one scene. The library shows one
 * card per game, opening its first level; every level keeps its own stable id (URLs, saves, lanes, best scores); and
 * the catalog refuses modes that disagree with the definitions carrying them.
 */
import "../lib/methods";
import assert from "node:assert/strict";
import { test } from "node:test";
import { createEmptyScene } from "../lib/core/empty-scene";
import { defineScene, sceneCardIsCurrent, sceneLibraryCards, type SceneDefinition } from "../lib/core/scene-definition";
import { sceneModeErrors, sceneWithModes, type SceneModeSource } from "../lib/core/scene-modes";
import { SCENE_CATALOG, findSceneDefinition, sceneCatalogCards, sceneModesFor } from "../lib/core/scenes";
import { GAME_BUNDLES } from "../lib/games/registry";

const scene = { id: "pond", name: "Pond", blurb: "A pond in two moods.", audience: "explore", shelf: "Test", environment: "stage" } as const;
const mode = (id: string, name: string): SceneModeSource => ({ id, name, blurb: `${name}.`, build: () => createEmptyScene({ sceneId: id }) });
const pond = () => sceneWithModes(scene, [mode("pond-calm", "Calm"), mode("pond-storm", "Storm")]);

test("a scene's modes are definitions sharing one record, named for the scene and the mode", () => {
  const [calm, storm] = pond();
  assert.equal(calm!.id, "pond-calm");
  assert.equal(calm!.name, "Pond · Calm");
  assert.equal(storm!.blurb, "Storm.");
  assert.equal(calm!.modes, storm!.modes, "one record");
  assert.deepEqual(calm!.modes, { id: "pond", name: "Pond", blurb: "A pond in two moods.", modes: [{ id: "pond-calm", name: "Calm" }, { id: "pond-storm", name: "Storm" }] });
  assert.equal(calm!.shelf, "Test", "the rest is the scene's");
  assert.deepEqual(pond().map(defineScene).map(d => d.id), ["pond-calm", "pond-storm"]);
  assert.deepEqual(sceneModeErrors(pond()), []);
});

test("the library shows a scene's modes as one card that opens its first mode and is current in any of them", () => {
  const cards = sceneLibraryCards([...pond(), defineScene({ ...scene, id: "lake", name: "Lake", build: () => createEmptyScene({ sceneId: "lake" }) })]);
  assert.deepEqual(cards.map(c => c.id), ["pond", "lake"]);
  const [card] = cards;
  assert.equal(card!.name, "Pond");
  assert.equal(card!.blurb, "A pond in two moods.");
  assert.deepEqual(card!.modeIds, ["pond-calm", "pond-storm"]);
  assert.equal(card!.open().presetId, "pond-calm");
  assert.ok(sceneCardIsCurrent(card!, "pond-storm"));
  assert.ok(sceneCardIsCurrent(card!, "pond-calm"));
  assert.ok(!sceneCardIsCurrent(card!, "lake"));
  assert.ok(sceneCardIsCurrent(cards[1]!, "lake"));
});

test("modes that disagree with the catalog fail explicitly", () => {
  const [calm, storm] = pond();
  assert.match(sceneModeErrors([calm!]).join(), /lists modes pond-calm, pond-storm but the catalog holds pond-calm/);
  assert.match(sceneModeErrors([storm!, calm!]).join(), /in that order/);
  assert.match(sceneModeErrors([calm!, { ...storm!, modes: { ...storm!.modes! } }]).join(), /do not share one record/);
  const clash: SceneDefinition = { ...scene, build: () => createEmptyScene({ sceneId: "pond" }) };
  assert.match(sceneModeErrors([clash, calm!, storm!]).join(), /names both a definition and a scene with modes/);
  assert.throws(() => defineScene(sceneWithModes(scene, [mode("pond-calm", "Calm")])[0]!), /at least two modes/);
  assert.throws(() => defineScene(sceneWithModes(scene, [mode("pond-calm", "Calm"), mode("pond-calm", "Again")])[0]!), /lists a mode twice/);
  assert.throws(() => defineScene({ ...calm!, id: "pond-elsewhere" }), /does not list its mode pond-elsewhere/);
  assert.throws(() => defineScene(sceneWithModes(scene, [mode("pond-calm", "Calm"), mode("pond-storm", " ")])[0]!), /every mode needs a name/);
});

test("every installed game is one card in the library; its levels keep their own ids", () => {
  for (const bundle of GAME_BUNDLES) {
    if (!bundle.scenes.length) continue;
    const ids = bundle.scenes.map(s => s.id);
    const cards = sceneCatalogCards.filter(c => [c.id, ...c.modeIds ?? []].some(id => ids.includes(id)));
    assert.equal(cards.length, 1, `${bundle.label} has one library card, not ${cards.map(c => c.id).join(", ")}`);
    for (const id of ids) assert.ok(findSceneDefinition(id), `${id} still opens`);
  }
  const canal = sceneCatalogCards.find(c => c.id === "canal-digger");
  assert.ok(canal, "a Canal Digger card");
  assert.equal(canal.name, "Canal Digger");
  assert.deepEqual(canal.modeIds, ["canal-digger-1", "canal-digger-2", "canal-digger-3"]);
  assert.deepEqual(sceneCatalogCards.find(c => c.id === "duck-net")?.modeIds, ["duck-net-1", "duck-net-2", "duck-net-3"]);
  assert.ok(!sceneCatalogCards.some(c => /^(canal-digger|duck-net)-\d$/.test(c.id)), "no per-level cards");
  assert.deepEqual(sceneModesFor("canal-digger-2")?.modes.map(m => m.name), ["First furrow", "Wheel and walls", "Boat run"]);
  assert.equal(findSceneDefinition("canal-digger-3")?.name, "Canal Digger · Boat run");
  assert.equal(sceneModesFor("dam-keeper"), undefined, "a one-level game has no modes");
  assert.equal(findSceneDefinition("canal-digger"), undefined, "the scene id names a card, never a document");
  assert.deepEqual(sceneModeErrors(SCENE_CATALOG), []);
});
