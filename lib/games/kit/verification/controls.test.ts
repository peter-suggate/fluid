import assert from 'node:assert/strict';
import { test } from 'node:test';
import { sceneDocument } from '../../../core/scene-definition';
import { interactionCatalog } from '../../../interaction/installed';
import type { InputBinding, JsonValue } from '../../../interaction/contracts';
import { APP_KEYS, MOVE_BINDINGS, changePublisher, gameCursor, keyCaps, parseControls, screenMove } from '..';
import { gameBehaviors, gameScenes } from '../../registry';

const near = (a: { x: number; y: number; z: number }, b: { x: number; y: number; z: number }) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z) < 1e-9;

test('screen-relative movement: up walks away from the camera along the ground, right to its right, diagonals no faster', () => {
  // Without a camera the view looks along -z (the editor's framing).
  assert.ok(near(screenMove([0, -1], undefined, 2), { x: 0, y: 0, z: -2 }), 'W walks into the screen');
  assert.ok(near(screenMove([1, 0], undefined, 2), { x: 2, y: 0, z: 0 }), 'D walks right');
  assert.ok(near(screenMove([0, 1], undefined, 2), { x: 0, y: 0, z: 2 }), 'S walks toward the viewer');
  // A camera looking along +x has +z on its right.
  const east = { right: { x: 0, y: 0, z: 1 } };
  assert.ok(near(screenMove([0, -1], east, 1), { x: 1, y: 0, z: 0 }));
  assert.ok(near(screenMove([1, 0], east, 1), { x: 0, y: 0, z: 1 }));
  const diagonal = screenMove([1, -1], east, 1);
  assert.ok(Math.abs(Math.hypot(diagonal.x, diagonal.z) - 1) < 1e-9, 'a diagonal is as fast as a straight line');
  assert.ok(near(screenMove([0.5, 0], undefined, 2), { x: 1, y: 0, z: 0 }), 'a partial stick walks slower');
  // A rolled or tilted camera's right is flattened onto the ground.
  assert.ok(near(screenMove([1, 0], { right: { x: 0.6, y: 0.8, z: 0 } }, 1), { x: 1, y: 0, z: 0 }));
  assert.ok(near(screenMove([1, 0], { right: { x: 0, y: 1, z: 0 } }, 1), { x: 0, y: 0, z: 0 }), 'no ground direction, no walk');
  assert.deepEqual(MOVE_BINDINGS.map(b => (b as { code: string }).code), ['KeyW', 'KeyS', 'KeyA', 'KeyD', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight']);
});

test('legend text: headings start a player\'s row; keys read as alternatives of chords', () => {
  assert.deepEqual(parseControls('#Player 1 | A/D: Steer | Esc'), [{ keys: '', label: 'Player 1', heading: true }, { keys: 'A/D', label: 'Steer' }, { keys: '', label: 'Esc' }]);
  assert.deepEqual(keyCaps('A/D'), [['A'], ['D']]);
  assert.deepEqual(keyCaps('Shift+Drag/Right drag'), [['Shift', 'Drag'], ['Right drag']]);
  assert.deepEqual(keyCaps('Enter/Right Shift'), [['Enter'], ['Right Shift']]);
  assert.deepEqual(keyCaps('/'), [['/']]);
  assert.deepEqual(keyCaps(''), []);
});

test('cursor and status publications: only valid cursors are drawn; a value is published when it changes', () => {
  assert.deepEqual(gameCursor({ state: 'ready', label: 'Dig' }), { state: 'ready', label: 'Dig' });
  for (const bad of [null, 'Dig', { state: 'maybe', label: 'Dig' }, { state: 'ready', label: '' }, { state: 'blocked' }] as JsonValue[]) assert.equal(gameCursor(bad), undefined, JSON.stringify(bad));
  const publish = changePublisher(), seen: [string, JsonValue][] = [];
  const tick = () => ({ publish: (port: string, value: JsonValue) => { seen.push([port, value]); } });
  publish(tick(), 'status', 'Half sail'); publish(tick(), 'status', 'Half sail'); publish(tick(), 'cursor', null);
  publish(tick(), 'status', 'Full sail'); publish(tick(), 'cursor', null);
  assert.deepEqual(seen, [['status', 'Half sail'], ['cursor', null], ['status', 'Full sail']]);
});

/** Legend caps and the bindings they stand for. Unknown caps fail: the legend must say keys the app can read. */
const KEY_CAPS: Record<string, readonly string[]> = {
  WASD: ['KeyW', 'KeyA', 'KeyS', 'KeyD'], Arrows: ['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'],
  '←': ['ArrowLeft'], '→': ['ArrowRight'], '↑': ['ArrowUp'], '↓': ['ArrowDown'],
  Space: ['Space'], Enter: ['Enter'], Shift: ['ShiftLeft', 'ShiftRight'], 'Right Shift': ['ShiftRight'],
};
const POINTER_CAPS: Record<string, number | undefined> = { Mouse: undefined, Click: 0, Drag: 0, 'Right-click': 2, 'Right drag': 2 };
const ARROW_TWIN: Record<string, string> = { ArrowUp: 'KeyW', ArrowLeft: 'KeyA', ArrowDown: 'KeyS', ArrowRight: 'KeyD' };
const capCodes = (cap: string) => KEY_CAPS[cap] ?? (/^[A-Z]$/.test(cap) ? [`Key${cap}`] : undefined);

test('every game legend says exactly the keys its scene binds, and no game binds the app\'s own keys', () => {
  for (const behavior of gameBehaviors) for (const action of behavior.actions ?? []) for (const binding of action.bindings) {
    if (binding.device === 'keyboard') assert.ok(!APP_KEYS.includes(binding.code), `${behavior.id}.${action.id} binds the app's ${binding.code}`);
  }
  assert.ok(gameScenes.length >= 4);
  for (const definition of gameScenes) {
    const document = sceneDocument(definition).interaction!;
    const round = document.entities.find(e => e.kind === 'game.round');
    assert.ok(round, `${definition.id} has a round`);
    const bindings: InputBinding[] = document.entities.flatMap(e => e.behaviors.flatMap(b => interactionCatalog.behaviorType(b.type)?.actions ?? [])).flatMap(a => a.bindings);
    const codes = new Set(bindings.flatMap(b => b.device === 'keyboard' ? [b.code] : []));
    const buttons = new Set<number>(bindings.flatMap(b => b.device === 'pointer-button' ? [b.button] : []));
    const said = new Set<string>(), saidButtons = new Set<number>();
    for (const control of parseControls(String(round!.config.controls ?? ''))) for (const chord of keyCaps(control.keys)) for (const cap of chord) {
      const keys = capCodes(cap);
      if (keys) {
        for (const code of keys) { assert.ok(codes.has(code), `${definition.id}: the legend says ${cap} (${control.label}) but nothing binds ${code}`); said.add(code); }
      } else {
        assert.ok(cap in POINTER_CAPS, `${definition.id}: unknown legend cap "${cap}"`);
        const button = POINTER_CAPS[cap];
        if (button !== undefined) { assert.ok(buttons.has(button), `${definition.id}: the legend says ${cap} but nothing binds button ${button}`); saidButtons.add(button); }
      }
    }
    for (const code of codes) assert.ok(said.has(code) || (ARROW_TWIN[code] !== undefined && said.has(ARROW_TWIN[code]!)), `${definition.id}: ${code} is bound but the legend never says it`);
    for (const button of buttons) assert.ok(saidButtons.has(button), `${definition.id}: button ${button} is bound but the legend never says it`);
  }
});
