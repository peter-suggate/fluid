import { test } from 'node:test';
import assert from 'node:assert/strict';
import { clothFloorReport } from './floor-report';

const record = (rows: [number, number, number, number][]) => new Float32Array(rows.flat());

test('floor report: converged when |g| is within the floor norm, though single vertices may sit past their own floor', () => {
  // Vertex 0 at twice its floor (ratio 4), vertex 1 well inside (ratio 1/16): |g|^2 = 4 + 1, floors^2 = 1 + 16.
  const r = clothFloorReport(record([[2, 0, 0, 4], [0, 1, 0, 1 / 16]]), 2);
  assert.equal(r.over, 1);
  assert.ok(r.converged && r.excess < 0);
  assert.ok(Math.abs(r.gradientNorm - Math.sqrt(5)) < 1e-6 && Math.abs(r.floorNorm - Math.sqrt(17)) < 1e-5);
});

test('floor report: every vertex at its floor is the boundary; past it, or a zero floor, is not converged', () => {
  assert.ok(clothFloorReport(record([[1, 0, 0, 1], [0, 0, 3, 1]]), 2).converged);
  assert.ok(!clothFloorReport(record([[3, 0, 0, 9], [0, 1, 0, 0.25]]), 2).converged);
  // A zero floor (ratio 0) counts its gradient whole, with no floor to offset it.
  assert.ok(!clothFloorReport(record([[1e-3, 0, 0, 0]]), 1).converged);
  assert.ok(clothFloorReport(record([[0, 0, 0, 0]]), 1).converged);
});

test('floor report: an unsettled dynamic body keeps the step unconverged', () => {
  const g = record([[0, 0, 0, 0.5]]);
  assert.ok(clothFloorReport(g, 1, [false, false]).converged);
  const r = clothFloorReport(g, 1, [false, true]);
  assert.ok(!r.converged && r.unsettledBodies === 1);
});

test('floor report: a short record or a broken ratio fails explicitly', () => {
  assert.throws(() => clothFloorReport(new Float32Array(4), 2), /holds 1 vertices, not 2/);
  assert.throws(() => clothFloorReport(record([[0, 0, 0, NaN]]), 1), /floor ratio is NaN/);
});

test('floor stop: an unknown Newton stop is refused; the default and the net keep the tolerance stop', async () => {
  const { validateClothDocument } = await import('./topology');
  const { netClothDocument, NET_NEWTON } = await import('../games/duck-net/net-cloth');
  const net = netClothDocument({ centre_m: [0, 1.2, 0], length_m: 0.45, width_m: 0.5, columns: 14, rows: 12, left: 'interactive:pole-left', right: 'interactive:pole-right' });
  assert.deepEqual(validateClothDocument(net), []);
  assert.equal(NET_NEWTON.stop, 'tolerance');
  // The engine default is the old stop, so documents that name none (every gate and catalog scene) are unchanged.
  const { CLOTH_NEWTON_DEFAULTS } = await import('./gpu-solver');
  assert.equal(CLOTH_NEWTON_DEFAULTS.stop, 'tolerance');
  for (const stop of ['floor', 'tolerance'] as const) assert.deepEqual(validateClothDocument({ ...net, solver: { ...net.solver, newton: { ...net.solver!.newton!, stop } } }), []);
  const bad = { ...net, solver: { ...net.solver, newton: { ...net.solver!.newton!, stop: 'cap' as never } } };
  assert.ok(validateClothDocument(bad).some(e => /Unknown cloth Newton stop cap/.test(e)));
});
