/**
 * Duck Net's pacing (lane N, 2026-12-08 ruling): the spring wells up through the bed at the level's flux, and the ducks
 * wait on the bank and are tossed into the spring one at a time.
 * - The spring: the scene's inflow carries exactly the level's `spring_L_s` (the nozzle's discrete aperture is scaled to
 *   the disc's area), its disc lies in the creek's bed at the head, and an invalid flux fails.
 * - The release schedule: the rubber ducks in id order, the first at `first_s` and then one every `interval_s`; each
 *   waits on the -z bank out of the net's reach, and its toss lands it on the spring. The rock ducks lie in the creek.
 * - The duck's runtime: nothing before its `release_s`, then one impulse m (toss - v) with m its proxy boxes' mass, and
 *   nothing after; `release_s` 0 never tosses; an out-of-range or unknown setting fails validation.
 */
import assert from 'node:assert/strict';
import test from 'node:test';
import { createInflowGridBoundary } from '../../../core/inflow-boundary';
import { sceneLatticeDimensions } from '../../../core/scene-lattice';
import type { BehaviorTickContext, BodySnapshot, PhysicsCommand } from '../../../interaction/contracts';
import { duckKind, duckMass, duckRuntime } from '../duck';
import { createDuckNetScene, DUCK_NET_LANDING_Z, DUCK_NET_LEVELS, DUCK_NET_ROUNDS, DUCK_NET_TOSS_S, duckNetSpring } from '../scene';
import data from '../duck-net.generated.json';
import { loadDuckNetModels } from './models';

loadDuckNetModels();
const markers = (level: number) => (data as any).levels.find((l: any) => l.number === level).markers;

test('the spring carries the level\'s flux up through its disc in the creek bed; an invalid flux fails', () => {
  for (const level of DUCK_NET_LEVELS) {
    const scene = createDuckNetScene(level), inflow = scene.fluid.inflow!, round = DUCK_NET_ROUNDS[level], creek = markers(level).creek;
    const speed = Math.hypot(inflow.velocity_m_s.x, inflow.velocity_m_s.y, inflow.velocity_m_s.z);
    assert.ok(inflow.velocity_m_s.y > 0 && inflow.velocity_m_s.x === 0 && inflow.velocity_m_s.z === 0, `level ${level}: the spring wells straight up`);
    assert.ok(Math.abs(Math.PI * inflow.radius_m ** 2 * speed * 1000 - round.spring_L_s) < 1e-12, `level ${level}: pi r^2 |v| is the config's flux`);
    assert.equal(inflow.end_s, round.durationS, `level ${level}: the spring runs for the round`);
    // The nozzle as the engines discretize it: its aperture scaled to the disc, so its flow is the config's.
    const grid = createInflowGridBoundary(inflow, scene.container, sceneLatticeDimensions(scene));
    assert.equal(grid.axis, 1, `level ${level}: the nozzle's face is horizontal`);
    assert.ok(Math.abs(grid.rawProjectedArea_m2 * grid.apertureScale * speed * 1000 - round.spring_L_s) < 1e-9, `level ${level}: the discrete aperture carries the flux`);
    assert.ok(Math.abs(grid.flowRate_m3_s * 1000 - round.spring_L_s) < 1e-12, `level ${level}: the nozzle's flow rate`);
    // The disc is inside the creek: between the head's wall and the weir, within the banks, at the bed.
    const c = inflow.center_m, r = inflow.radius_m;
    assert.ok(c.x - r >= -scene.container.width_m / 2 - 1e-9 && c.x + r < creek.falls_x, `level ${level}: the disc lies along the creek`);
    assert.ok(Math.abs(c.z) + r <= creek.halfWidth, `level ${level}: the disc lies between the banks`);
    assert.ok(Math.abs(c.y - inflow.length_m / 2 - creek.bed) < 1e-9, `level ${level}: the nozzle opens at the bed`);
  }
  const spring = markers(1).spring;
  for (const bad of [0, -1, Number.NaN, Number.POSITIVE_INFINITY]) assert.throws(() => duckNetSpring(spring, bad, 45), /spring flux/, `flux ${bad} fails`);
});

test('the ducks wait on the bank out of the net\'s reach and are released in id order, one every interval, each tossed to land on the spring', () => {
  for (const level of DUCK_NET_LEVELS) {
    const scene = createDuckNetScene(level), round = DUCK_NET_ROUNDS[level], m = markers(level), g = scene.fluid.gravity_m_s2.y;
    const entities = scene.interaction!.entities, net = entities.find(e => e.id === 'net')!.config as any;
    const all = m.ducks.map((d: any) => entities.find(e => e.id === d.id)!), ducks = all.filter((e: any) => !e.config.rock);
    assert.equal(all.length, m.ducks.length);
    assert.equal(ducks.length, all.filter((e: any) => e.id.startsWith('duck-')).length, `level ${level}: the rubber ducks are the duck- ids`);
    // The rock ducks lie in the creek from the start (they sink): never tossed, never onto the spring's disc.
    for (const e of all.filter((e: any) => e.config.rock)) {
      const p = e.transform.position_m, c = e.config;
      assert.ok(c.release_s === 0 && Math.abs(p.z) < m.creek.halfWidth - 0.05 && p.x > m.spring.center[0] + m.spring.radius, `level ${level} ${e.id}: in the creek downstream of the spring, from the start`);
      assert.deepEqual(duckKind.schema.validate(c), [], `level ${level} ${e.id}: its config validates`);
    }
    ducks.forEach((e: any, k: number) => {
      const c = e.config, p = e.transform.position_m;
      assert.equal(c.release_s, round.release.first_s + k * round.release.interval_s, `level ${level} ${e.id}: released at first + k interval`);
      assert.deepEqual(duckKind.schema.validate(c), [], `level ${level} ${e.id}: its config validates`);
      assert.ok(p.y > m.creek.bank && p.z < -m.creek.halfWidth, `level ${level} ${e.id}: waits on the -z bank`);
      assert.ok(p.z + 0.06 < net.minZ - net.spread / 2, `level ${level} ${e.id}: out of the net's reach`);
      // The toss, flown ballistically for DUCK_NET_TOSS_S, ends on the spring at the water.
      const t = DUCK_NET_TOSS_S, end = { x: p.x + c.tossX * t, y: p.y + c.tossY * t + 0.5 * g * t * t, z: p.z + c.tossZ * t };
      assert.ok(Math.abs(end.x - m.spring.center[0]) < 1e-9 && Math.abs(end.y - m.creek.water) < 1e-9 && Math.abs(end.z - DUCK_NET_LANDING_Z) < 1e-9,
        `level ${level} ${e.id}: lands on the spring (${JSON.stringify(end)})`);
    });
    const last = round.release.first_s + (ducks.length - 1) * round.release.interval_s;
    assert.ok(last < round.durationS - 10, `level ${level}: the last duck (${last} s) is in the water well before the round ends`);
  }
});

test('a duck does nothing before its release, then takes one impulse m (toss - v), and nothing after; invalid settings fail', () => {
  const config = { ...duckKind.schema.defaults, release_s: 3, tossX: 0.5, tossY: 1.5, tossZ: 0.9 } as any;
  const entity = { id: 'duck-1' } as any, body: BodySnapshot = { entityId: 'duck-1', bodyId: 'interactive:duck-1', bodyGeneration: 2, authority: 'dynamic',
    transform: { position_m: { x: 0, y: 0.77, z: -0.37 }, orientation: { w: 1, x: 0, y: 0, z: 0 } }, linearVelocity_m_s: { x: 0.01, y: -0.02, z: 0 },
    angularVelocity_rad_s: { x: 0, y: 0, z: 0 }, shapeId: 'duck', bounds_m: { min: { x: 0, y: 0, z: 0 }, max: { x: 0, y: 0, z: 0 } } };
  const run = (cfg: any, times: number[]) => {
    const runtime = duckRuntime.create(entity, { id: 'duck', type: 'duck.duck', version: 1, config: cfg } as any), out: { t: number; c: PhysicsCommand }[] = [];
    for (const t of times) runtime.tick('before-physics', { behavior: { config: cfg }, snapshot: { time_s: t, bodies: [body] }, enqueue: (c: PhysicsCommand) => out.push({ t, c }) } as unknown as BehaviorTickContext);
    return out;
  };
  const times = Array.from({ length: 300 }, (_, i) => i / 60);
  const out = run(config, times);
  assert.equal(out.length, 1, 'one toss');
  assert.ok(Math.abs(out[0]!.t - 3) < 1e-9, 'at the first tick at its release time');
  const c = out[0]!.c as Extract<PhysicsCommand, { kind: 'impulse' }>, m = duckMass(config);
  assert.ok(m > 0.01 && m < 0.2, `a rubber duck's proxy mass ${m} kg`);
  assert.equal(c.kind, 'impulse'); assert.equal(c.bodyId, body.bodyId); assert.equal(c.bodyGeneration, body.bodyGeneration);
  assert.ok(Math.abs(c.linear_N_s.x - m * (0.5 - 0.01)) < 1e-12 && Math.abs(c.linear_N_s.y - m * (1.5 + 0.02)) < 1e-12 && Math.abs(c.linear_N_s.z - m * 0.9) < 1e-12, 'm (toss - v)');
  assert.deepEqual(c.angular_N_m_s, { x: 0, y: 0, z: 0 });
  assert.equal(run({ ...config, release_s: 0 }, times).length, 0, 'release_s 0: in play from the start, never tossed');
  const rock = { ...config, rock: true, density: 2400 };
  assert.ok(duckMass(rock) > 10 * m, 'a rock duck is tossed with its own (stone) mass');
  for (const bad of [{ release_s: -1 }, { tossY: 50 }, { releaseAt: 2 }]) assert.ok(duckKind.schema.validate({ ...config, ...bad }).length > 0, `${JSON.stringify(bad)} fails validation`);
});
