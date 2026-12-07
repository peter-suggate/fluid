/**
 * Duck Net's scoring bowl against the basket model (lane N, 2026-12-08): the basket entity scores a duck whose centre
 * comes into its bowl box, so the box must sit in the model's bowl. basketBowlFit measures the model (the floor's top
 * and the rim down columns, the walls' inner faces out from the axis, the interior's solid fraction) and the basket's
 * body fails to build when they disagree past BASKET_FIT, so a re-authored model or an edited bowl cannot drift apart
 * silently.
 * - Every level's basket fits, and its body builds.
 * - A bowl moved, widened, narrowed, raised or sunk against the model fails, by name, and its body refuses to build.
 * - Over the bowl, nothing stands more than BASKET_FIT.clearance_m above the rim: the net's low pole must pass over
 *   the bowl to tip a catch in. A todo until the scenes agent takes the bow handle off brook-race-basket
 *   (progress-scenes.md, Requests, 2026-12-08): the bow stands to about 0.29 m in the basket's frame.
 */
import assert from 'node:assert/strict';
import test from 'node:test';
import { interactionCatalog } from '../../../interaction/installed';
import { BASKET_FIT, basketBowlFit, basketKind, basketRuntime } from '../duck';
import { createDuckNetScene, DUCK_NET_LEVELS } from '../scene';
import { loadDuckNetModels } from './models';

loadDuckNetModels();
void interactionCatalog; // the installed catalog first: the games' modules import one another through it
const basketOf = (level: 1 | 2 | 3) => createDuckNetScene(level).interaction!.entities.find(e => e.id === 'basket')!;

test('every level\'s scoring bowl sits in the basket model\'s bowl, and its body builds', () => {
  for (const level of DUCK_NET_LEVELS) {
    const basket = basketOf(level), fit = basketBowlFit(basket.config);
    assert.deepEqual(fit.problems, [], `level ${level}: ${JSON.stringify(fit)}`);
    const c = basket.config as Record<string, number>;
    assert.ok(Math.abs(fit.floor_m - c.floor!) <= BASKET_FIT.level_m && Math.abs(fit.rim_m - c.rim!) <= BASKET_FIT.level_m, `level ${level}: floor and rim`);
    for (const f of fit.faces_m) assert.ok(f >= -BASKET_FIT.faceIn_m && f <= BASKET_FIT.faceOut_m, `level ${level}: wall face ${f}`);
    assert.ok(fit.solidInside <= BASKET_FIT.solid, `level ${level}: the bowl is open (${fit.solidInside})`);
    assert.doesNotThrow(() => basketRuntime.body!(basket), `level ${level}: the body builds`);
  }
});

test('a bowl that disagrees with the model fails explicitly, and the basket\'s body refuses to build', () => {
  const basket = basketOf(1), base = basket.config as Record<string, number>;
  const cases: [Record<string, number>, RegExp][] = [
    [{ axisX: 0.1 }, /-x wall .*\+x wall/], [{ axisZ: -0.1 }, /-z wall .*\+z wall/],
    [{ width: 0.4 }, /-x wall/], [{ depth: 0.18 }, /\+z wall/],
    [{ floor: -0.2 }, /floor top/], [{ rim: 0.16 }, /rim is at/], [{ floor: 0.02, rim: 0.3 }, /no rim|no wall/],
  ];
  for (const [change, why] of cases) {
    const config = { ...base, ...change }, fit = basketBowlFit(config);
    assert.ok(fit.problems.length > 0 && why.test(fit.problems.join('; ')), `${JSON.stringify(change)}: ${JSON.stringify(fit.problems)}`);
    assert.deepEqual(basketKind.schema.validate(config), [], `${JSON.stringify(change)} is a valid setting: only the model check catches it`);
    assert.throws(() => basketRuntime.body!({ ...basket, config }), /brook-race-basket model and the entity's scoring bowl disagree/, `${JSON.stringify(change)}: the body fails`);
  }
});

test('nothing stands over the bowl more than the clearance above its rim, where the net\'s pole passes to tip a catch in',
  { todo: 'the scenes agent takes the bow handle off brook-race-basket (progress-scenes.md, Requests, 2026-12-08)' }, () => {
  for (const level of DUCK_NET_LEVELS) {
    const fit = basketBowlFit(basketOf(level).config);
    assert.equal(fit.overBowl_m, null, `level ${level}: solid over the bowl up to ${fit.overBowl_m?.toFixed(3)} m in the basket's frame`);
  }
});
