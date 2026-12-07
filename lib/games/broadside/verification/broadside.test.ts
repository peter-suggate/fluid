/**
 * Broadside's bundle on the CPU: the scene plans and validates, both galleons reach the fluid as sampled-volume bodies
 * whose holds start dry, Box3D weighs exactly the geometry, the helm's forces are the sail's and the rudder's, a
 * broadside flies toward the enemy and a shot opens a local cut in the hull it lands on (and nothing else).
 */
import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { validateScene } from "../../../core/model";
import { decodeMeshVolume } from "../../../core/imported-assets/mesh-volume";
import { registerSampledBodyGeometry, SampledBodyGeometry } from "../../../core/sampled-body";
import { initialBodyEnvelopeDistance } from "../../../core/initial-liquid-lattice";
import { quaternionInverseRotate, quaternionRotate } from "../../../core/rigid-body";
import { interactionCatalog } from "../../../interaction/installed";
import { interactionScene } from "../../../interaction/adapters/scene";
import { bodyCutCommand, FLUID_VOLUME_CAPABILITY, SCENE_CAPABILITY } from "../../../interaction/runtime/capabilities";
import { roundRuntime } from "../../kit";
import { GAME_BUNDLES } from "../../registry";
import { ViewportInputRouter } from "../../../features/interactive/input-router";
import { clothCouplingTerms, sceneClothCoupled } from "../../../cloth/coupling";
import { validateClothDocument } from "../../../cloth/topology";
import { ARENA, BROADSIDE_KEYS, BROADSIDE_POOLS, BROADSIDE_SCENE_ID, GALLEON_SAILS, SAIL_GRID, broadside, broadsideBundle, broadsideSailDocuments, cannonRuntime, createBroadsideScene, deckFreeboard, foundered, GALLEON, lossMessage, rippleTimes, waterlogged, galleonHeading, galleonHold, galleonRestY, helmRuntime, helmWrench, hullRuntime, SINK_HOLD_S, WATERLOGGED_S } from "..";

const turn = (yaw: number) => ({ x: 0, y: Math.sin(yaw / 2), z: 0, w: Math.cos(yaw / 2) });
/** The galleon's geometry, loaded from the published bake as the app's loader would (sampled-body-loader.ts). */
let geometry: SampledBodyGeometry | undefined;
const galleon = () => geometry ??= registerSampledBodyGeometry(new SampledBodyGeometry(GALLEON.spec,
  decodeMeshVolume(gunzipSync(readFileSync(new URL("../../../../public/assets/galleons/sailing-galleon.fvx.gz", import.meta.url))), false)));

test("Broadside installs as one bundle, and its arena plans, validates and hands the fluid two dry galleons", () => {
  galleon();
  assert.ok(GAME_BUNDLES.includes(broadsideBundle));
  assert.equal(broadsideBundle.scenes[0]!.id, BROADSIDE_SCENE_ID);
  const scene = createBroadsideScene();
  assert.deepEqual(validateScene(scene), []);
  assert.deepEqual(scene.fluid.brickPools, BROADSIDE_POOLS, "the authored pools reach the fluid (no runtime growth)");
  const plan = interactionCatalog.planDocument(scene.interaction, interactionCatalog.hostCapabilities);
  assert.deepEqual(plan.document.entities.map(e => e.id).sort(), ["jackdaw", "kestrel", "round"]);
  // The round's phase reaches each ship's helm and guns; the hulls' outcomes and hold meters reach the round.
  assert.equal(plan.document.connections.filter(c => c.source.port === "phase").length, 4);
  assert.equal(plan.document.connections.filter(c => c.target.entity === "round").length, 4);
  const physics = interactionScene(scene), hulls = physics.rigidBodies.filter(b => b.id.startsWith("interactive:"));
  assert.equal(hulls.length, 2, "each galleon reaches the fluid once, as its geometry, never as its Box3D proxy");
  for (const hull of hulls) {
    assert.equal(hull.shape, "sampled-volume");
    assert.deepEqual(hull.sampledVolume, GALLEON.spec);
    assert.deepEqual(hull.cuts, []);
    assert.equal(hull.motion, "dynamic");
    assert.ok(Math.abs(hull.position_m.y + GALLEON.waterline_m - ARENA.waterline_m) < 1e-12, "released at its waterline");
  }
  // The galleon's envelope displaces the t = 0 sea: its hold starts dry (a point in the lower hold, world frame).
  const envelope = initialBodyEnvelopeDistance(physics)!, jackdaw = hulls.find(h => h.id === "interactive:jackdaw")!;
  const hold = galleonHold().center_m, at = quaternionRotate(jackdaw.orientation, hold);
  const holdPoint = { x: jackdaw.position_m.x + at.x, y: jackdaw.position_m.y + at.y, z: jackdaw.position_m.z + at.z };
  assert.ok(galleon().distance(hold) > 0 && hold.y < GALLEON.waterline_m, "the probe point is hold below the sea, not oak");
  assert.ok(envelope(holdPoint) < 0);
  assert.ok(envelope({ x: 0, y: 1, z: 0 }) > 0);
  // The legend names both players' keys; at most four keys each.
  const round = plan.document.entities.find(e => e.id === "round")!;
  assert.match(String(round.config.controls), /^#Player 1 · Jackdaw \| A\/D: Steer .* \| #Player 2 · Kestrel \| /);
});

test("the laden galleon floats at its balance waterline and its proxy weighs what the geometry weighs", () => {
  const g = galleon(), mass = g.massProperties(GALLEON.density_kg_m3).mass_kg;
  // Laden with its bilge stores it weighs 1500 kg (the user's 1450-1550 kg window, 2026-12-06), and the body frame's
  // origin, from which every GALLEON figure is measured, is that laden centre of mass.
  assert.ok(Math.abs(mass - 1500) < 1, `laden mass ${mass}`);
  for (const a of ["x", "y", "z"] as const) assert.ok(Math.abs(g.offset_m[a] - GALLEON.centerOfMass_m[a]) < 5e-4, `centre of mass ${a}: ${g.offset_m[a]} vs ${GALLEON.centerOfMass_m[a]}`);
  // The balance waterline: the envelope below it holds the ship's mass of sea, to a millimetre. The stores sink it
  // 0.19 m below the authored waterline (asset y = 0), leaving 0.153 m of freeboard to the main deck.
  const below = (y: number) => 1000 * g.envelopeVolumeBelow(y);
  assert.ok(below(GALLEON.waterline_m - 1e-3) < mass && below(GALLEON.waterline_m + 1e-3) > mass, `mass ${mass}, sea below ${below(GALLEON.waterline_m)}`);
  assert.ok(Math.abs(GALLEON.waterline_m + g.offset_m.y - 0.189) < 1e-3, `laden waterline at asset y ${GALLEON.waterline_m + g.offset_m.y}`);
  assert.ok(Math.abs(GALLEON.deck_y_m - GALLEON.waterline_m - 0.153) < 1e-3, `freeboard ${GALLEON.deck_y_m - GALLEON.waterline_m}`);
  assert.equal(galleonRestY(1.25), 1.25 - GALLEON.waterline_m);
  // (Flooded, the collision body's oak, its 0.15 m shell included, still displaces 1.45 m^3 below the deck line; the
  // stores are what carry a fully flooded ship's deck 0.24 m under. docs/plans/games/progress-lane-b.md has the probe.)
  const recipe = helmRuntime.body!({ id: "s", kind: "broadside.ship", name: "s", version: 1, config: {}, behaviors: [], transform: { position_m: { x: 0, y: 0, z: 0 }, orientation: turn(0) } });
  assert.deepEqual(recipe.cuts, []);
  assert.deepEqual(recipe.sampledVolume, GALLEON.spec);
  const proxy = recipe.colliders!.reduce((m, c) => m + c.dimensions_m.x * c.dimensions_m.y * c.dimensions_m.z * c.density_kg_m3!, 0);
  // Box3D's blocks weigh the geometry to 0.2% (proxyBoxes: each block's solid fraction at its own density).
  assert.ok(Math.abs(proxy - mass) < 2e-3 * mass, `proxy ${proxy} vs geometry ${mass}`);
  // The app's loader loads what the recipe builds on before the recipe is asked for.
  assert.deepEqual(helmRuntime.sampledBodies, [GALLEON.spec]);
  // The hull meter's probe is hold: inside the envelope everywhere.
  const h = galleonHold();
  for (const sx of [-1, 1]) for (const sy of [-1, 1]) for (const sz of [-1, 1])
    assert.ok(g.envelopeDistance({ x: h.center_m.x + sx * h.halfExtents_m.x, y: h.center_m.y + sy * h.halfExtents_m.y, z: h.center_m.z + sz * h.halfExtents_m.z }) < 0);
});

test("helm: the sail drives along the heading and heels the hull; the rudder needs way on", () => {
  // Heading -z (a quarter turn from +x toward -z): the bow (body +z) points along world -z.
  const q = galleonHeading(Math.PI / 2), ahead = { x: 0, y: 0, z: -1 };
  const sail = helmWrench(q, { x: 0, y: 0, z: 0 }, 1, 0, 200, 130);
  assert.ok(Math.abs(sail.force_N.x - ahead.x * 200) < 1e-9 && Math.abs(sail.force_N.z - ahead.z * 200) < 1e-9);
  // The pull at the sails' centre of effort heels the hull about its keel (here world z) by its height.
  assert.ok(Math.abs(Math.abs(sail.torque_N_m.x) - 200 * GALLEON.sailEffort_m.y) < 1e-9 && Math.abs(sail.torque_N_m.y) < 1e-9);
  const still = helmWrench(q, { x: 0, y: 0, z: 0 }, 0, 1, 200, 130);
  assert.equal(Math.hypot(still.torque_N_m.x, still.torque_N_m.y, still.torque_N_m.z), 0, "no rudder force at rest");
  const east = galleonHeading(0), moving = helmWrench(east, { x: 2, y: 0, z: 0 }, 0, 1, 200, 130), fast = helmWrench(east, { x: 4, y: 0, z: 0 }, 0, 1, 200, 130);
  // Starboard helm turns the bow to starboard (+z for a bow on +x): a negative yaw rate about +y.
  assert.ok(moving.torque_N_m.y < 0);
  assert.ok(Math.abs(fast.torque_N_m.y / moving.torque_N_m.y - 4) < 1e-9, "rudder lift grows as the square of the speed");
});

test("keys reach the ships: the router's samples hoist the sail a level per press and fire the guns", () => {
  // The app's route: ViewportInputRouter addresses each sample to the behavior that declares the action, the host holds
  // axis values (no edge) and passes a button's edge for one tick, and a runtime reads only its own behavior's samples.
  const scene = createBroadsideScene(), document = interactionCatalog.planDocument(scene.interaction, interactionCatalog.hostCapabilities).document;
  const router = new ViewportInputRouter(interactionCatalog);
  router.update({ generation: 1, documentRevision: 1, document, readiness: { state: "ready", reasons: [] }, running: true, context: "play", controlCandidates: [] } as never);
  const jackdaw = document.entities.find(e => e.id === "jackdaw")!, at = (id: string) => ({ x: id === "jackdaw" ? -2.2 : 2.2, y: galleonRestY(), z: id === "jackdaw" ? -2.2 : 2.2 });
  const bodies = ["jackdaw", "kestrel"].map((id, i) => ({ entityId: id, bodyId: i + 1, bodyGeneration: 1, transform: { position_m: at(id), orientation: galleonHeading(i * Math.PI) }, linearVelocity_m_s: { x: 0, y: 0, z: 0 }, angularVelocity_rad_s: { x: 0, y: 0, z: 0 } }));
  const run = (factory: typeof helmRuntime, behaviorId: string) => {
    const behavior = jackdaw.behaviors.find(b => b.id === behaviorId)!, instance = factory.create(jackdaw, behavior), out: any[] = [], status: string[] = [];
    let held: any[] = [];
    const tick = (fresh: any[]) => {
      // The host's frame: what is held (edge dropped) plus this tick's fresh samples.
      const actions = [...held.filter(h => !fresh.some(f => f.actionId === h.actionId && f.behaviorId === h.behaviorId && f.entityId === h.entityId)), ...fresh];
      held = actions.filter(a => a.edge !== "released").map(a => ({ ...a, edge: undefined }));
      const commands: any[] = [];
      instance.tick("intent", { dt_s: 1 / 60, entity: jackdaw, behavior, input: { actions }, snapshot: { bodies }, events: [], enqueue: (c: any) => commands.push(c),
        publish: (port: string, value: string) => { assert.equal(port, "status"); status.push(value); } } as never);
      out.push(commands); return commands;
    };
    return { tick, out, status };
  };
  const helm = run(helmRuntime, "helm"), cannon = run(cannonRuntime, "cannon");
  const press = (code: string, down: boolean) => { router.key(code, down); return router.sample().map((s, i) => ({ ...s, sequence: i + 1 })); };
  const thrust = (commands: any[]) => { const c = commands.find(c => c.kind === "impulse"); return c ? Math.hypot(c.linear_N_s.x, c.linear_N_s.z) * 60 : 0; };
  const both = (samples: any[]) => ({ helm: helm.tick(samples), cannon: cannon.tick(samples) });
  assert.equal(thrust(both([]).helm), 0, "furled at the start");
  assert.deepEqual([helm.status.at(-1), cannon.status.at(-1)], ["Sail furled: W to hoist", "Guns ready"], "each ship says what its keys will do");
  let step = both(press(BROADSIDE_KEYS[1].hoist, true));
  assert.ok(Math.abs(thrust(step.helm) - 100) < 1e-6, `W hoists to half sail: ${thrust(step.helm)} N`);
  for (let i = 0; i < 5; i++) step = both([]);
  assert.ok(Math.abs(thrust(step.helm) - 100) < 1e-6, "holding W stays at half sail");
  both(press(BROADSIDE_KEYS[1].hoist, false));
  step = both(press(BROADSIDE_KEYS[1].hoist, true));
  assert.ok(Math.abs(thrust(step.helm) - 200) < 1e-6, `a second press sets full sail: ${thrust(step.helm)} N`);
  assert.deepEqual(helm.status, ["Sail furled: W to hoist", "Half sail", "Full sail"], "the status is published when it changes, not every tick");
  assert.ok(Math.abs(thrust(both(press(BROADSIDE_KEYS[2].hoist, true)).helm) - 200) < 1e-6, "player 2's keys leave Jackdaw alone");
  assert.equal(cannon.out.flat().length, 0, "no shot before fire");
  // Space fires Jackdaw's broadside, rippled bow to stern: one gun at the press, the next ripple_s later, and so on.
  const shots = (commands: any[]) => commands.filter(c => c.kind === "host" && c.command === "shot").length;
  const ripple_s = (jackdaw.behaviors.find(b => b.id === "cannon")!.config as Record<string, number>).ripple_s!;
  const volley = [shots(both(press(BROADSIDE_KEYS[1].fire, true)).cannon)];
  for (let i = 0; i < 60; i++) volley.push(shots(both([]).cannon));
  const fireTicks = volley.flatMap((n, t) => Array(n).fill(t));
  assert.deepEqual(fireTicks, rippleTimes(ripple_s).map(t => Math.round(t * 60)), `Space fires Jackdaw's broadside, rippled: ticks ${fireTicks}`);
  assert.ok(ripple_s * 60 >= 1 && (GALLEON.guns_z_m.length - 1) * ripple_s <= .2, "a gun or none a tick, the broadside within 0.2 s");
  assert.equal(both([]).cannon.length, 0, "holding fire does not refire");
  assert.match(cannon.status.at(-1)!, /^Reloading \d+ s$/, "the guns say they are reloading");
  for (let i = 0; i < 60 * 30 && cannon.status.at(-1) !== "Guns ready"; i++) both([]);
  assert.equal(cannon.status.at(-1), "Guns ready", "and when they are ready again");
  // Player 2's fire is Enter or Right Shift (beside the arrows, for a hand that has no Enter key in reach).
  both(press(BROADSIDE_KEYS[1].fire, false));
  const kestrel = document.entities.find(e => e.id === "kestrel")!;
  const p2fire = interactionCatalog.behaviorType(kestrel.behaviors.find(b => b.id === "cannon")!.type)!.actions!.find(a => a.id.endsWith("-fire") && a.id.startsWith("p2"))!;
  assert.deepEqual(p2fire.bindings.map(b => (b as { code: string }).code), ["Enter", "ShiftRight"]);
  assert.equal(both(press("ShiftRight", true)).cannon.length, 0, "Right Shift is player 2's, not Jackdaw's");
});

test("sails: each galleon's two courses are one cloth patch held by its own yards and sheets, clear of its masts", () => {
  const scene = createBroadsideScene(), g = galleon();
  assert.deepEqual(scene.cloth, broadsideSailDocuments(scene), "the scene carries both galleons' sails (index.ts)");
  assert.ok(sceneClothCoupled(scene), "the sails run coupled to the world");
  assert.deepEqual(scene.cloth!.map(d => d.id), ["jackdaw-sails", "kestrel-sails"]);
  const { columns, rows } = SAIL_GRID, perSail = columns * rows;
  for (const doc of scene.cloth!) {
    assert.deepEqual(validateClothDocument(doc), [], doc.id);
    const data = doc.geometry.kind === "inline" ? doc.geometry.data : assert.fail("inline");
    const n = data.restPositions_m.length / 3;
    assert.ok(n <= 256, `${doc.id}: one PCG patch (${n} vertices)`);
    const ship = scene.interaction!.entities.find(e => `${e.id}-sails` === doc.id)!, pose = ship.transform;
    assert.ok(doc.attachments!.every(a => a.body === `interactive:${ship.id}`), "held by its own ship only");
    const terms = clothCouplingTerms(doc, scene, new Array(n).fill(0));
    assert.deepEqual(terms.bodies, [`interactive:${ship.id}`]);
    // Held: each sail's yard row and its two sheet corners, nothing else.
    const held = terms.vertices.flatMap((t, v) => t?.frame !== undefined ? [v] : []);
    const want = GALLEON_SAILS.flatMap((_, s) => [...Array.from({ length: columns }, (_, i) => s * perSail + i), s * perSail + (rows - 1) * columns, s * perSail + perSail - 1]);
    assert.deepEqual(held, want);
    // The canvas stands clear of the ship's oak (a document never contacts its own body, so it must not start inside it).
    for (let v = 0; v < n; v++) {
      const w = { x: data.restPositions_m[3 * v]! - pose.position_m.x, y: data.restPositions_m[3 * v + 1]! - pose.position_m.y, z: data.restPositions_m[3 * v + 2]! - pose.position_m.z };
      const local = quaternionInverseRotate(pose.orientation, w);
      assert.ok(g.surfaceDistance(local) > 0.01, `${doc.id} vertex ${v} at ${JSON.stringify(local)} is ${g.surfaceDistance(local)} m from the oak`);
    }
    // The cloth's solid field covers the container lattice and a vertex outside it fails the step (solidBounds), so the
    // whole rig starts inside the domain with room above it for the canvas to lift.
    const c = scene.container;
    for (let v = 0; v < n; v++) {
      const [x, y, z] = [0, 1, 2].map(a => data.restPositions_m[3 * v + a]!);
      assert.ok(Math.abs(x!) < c.width_m / 2 - .5 && Math.abs(z!) < c.depth_m / 2 - .5 && y! > 0 && y! < c.height_m - .3,
        `${doc.id} vertex ${v} at ${x!.toFixed(2)}, ${y!.toFixed(2)}, ${z!.toFixed(2)} lies inside the ${c.width_m} x ${c.height_m} x ${c.depth_m} m domain`);
    }
  }
});

test("cannons: a broadside leaves the side facing the enemy; founder rules", () => {
  const g = galleon(), pose = { position_m: { x: 0, y: 1, z: 0 }, orientation: galleonHeading(0) };
  for (const target of [{ x: 0, y: 1, z: 5 }, { x: 1, y: 1, z: -5 }]) {
    const guns = broadside(pose, { x: 0, y: 0, z: 0 }, target, 14, 4);
    assert.equal(guns.length, GALLEON.guns_z_m.length);
    for (const gun of guns) {
      assert.ok(Math.sign(gun.velocity_m_s.z) === Math.sign(target.z) && Math.sign(gun.origin_m.z) === Math.sign(target.z));
      assert.ok(gun.velocity_m_s.y > 0 && gun.origin_m.y > pose.position_m.y + GALLEON.deck_y_m);
      // Each muzzle is clear of the ship's own oak (a shot never starts inside its hull).
      const o = gun.origin_m, local = quaternionInverseRotate(pose.orientation, { x: o.x - pose.position_m.x, y: o.y - pose.position_m.y, z: o.z - pose.position_m.z });
      assert.ok(g.distance(local) > 0, JSON.stringify(local));
      assert.doesNotThrow(() => bodyCutCommand("shot", { ...gun, radius_m: .2, flight_s: 3 } as never));
    }
  }
  const rest = { position_m: { x: 0, y: galleonRestY(), z: 0 }, orientation: galleonHeading(0) };
  assert.equal(foundered(rest, ARENA.waterline_m, 75), false);
  assert.equal(foundered({ ...rest, position_m: { ...rest.position_m, y: ARENA.waterline_m - 1 } }, ARENA.waterline_m, 75), true, "deck under");
  assert.equal(foundered({ ...rest, position_m: { ...rest.position_m, y: galleonRestY() - .3 } }, ARENA.waterline_m, 75), false, "deck awash, not yet under");
  // Waterlogged: the deck within 0.12 m of the sea with a hold at least half full. The intact laden ship rides 0.153 m
  // clear with a dry hold; a flooded one hanging at the edge of foundering is waterlogged.
  assert.ok(Math.abs(deckFreeboard(rest, ARENA.waterline_m) - .153) < 1e-3);
  const low = { ...rest, position_m: { ...rest.position_m, y: galleonRestY() - .05 } };
  assert.equal(waterlogged(rest, ARENA.waterline_m, .12, 0), false, "intact");
  assert.equal(waterlogged(rest, ARENA.waterline_m, .12, 1), false, "a full hold but the deck well clear");
  assert.equal(waterlogged(low, ARENA.waterline_m, .12, .1), false, "bobbing 5 cm low with a dry hold");
  assert.equal(waterlogged(low, ARENA.waterline_m, .12, .6), true, "low and flooding");
  assert.equal(lossMessage("Kestrel", "waterlogged", 2), "Kestrel is waterlogged and strikes her colours. Player 1 wins the broadside!");
  assert.equal(lossMessage("Jackdaw", "founders", 1), "Jackdaw founders. Player 2 wins the broadside!");
  assert.equal(foundered({ ...rest, orientation: { x: Math.sin(.7), y: 0, z: 0, w: Math.cos(.7) } }, ARENA.waterline_m, 75), true, "capsized past 75 degrees");
  assert.throws(() => bodyCutCommand("shot", { origin_m: { x: 0, y: 0, z: 0 }, velocity_m_s: { x: 1, y: 0, z: 0 }, radius_m: 5, flight_s: 1 }), /radius_m/);
  assert.throws(() => bodyCutCommand("blast", {}), /unknown command/);
});

test("the loss: decided when a ship strikes, play stops, the round ends when it founders or after SINK_HOLD_S, then resets", () => {
  galleon();
  const scene = createBroadsideScene(), document = interactionCatalog.planDocument(scene.interaction, interactionCatalog.hostCapabilities).document;
  const entity = (id: string) => document.entities.find(e => e.id === id)!;
  // Every hull's strike is wired to both ships' helms and guns and to the other hull.
  for (const from of ["jackdaw", "kestrel"]) for (const [to, behavior] of [["jackdaw", "helm"], ["jackdaw", "cannon"], ["kestrel", "helm"], ["kestrel", "cannon"], [from === "jackdaw" ? "kestrel" : "jackdaw", "hull"]])
    assert.ok(document.connections.some(c => c.source.entity === from && c.source.port === "struck" && c.target.entity === to && c.target.behavior === behavior), `${from} -> ${to}.${behavior}`);
  const rest = galleonRestY(), dt = 1 / 60, hold = galleonHold().halfExtents_m, capacity = 8 * hold.x * hold.y * hold.z;
  const at = (id: string, y: number, i: number) => ({ entityId: id, bodyId: i + 1, bodyGeneration: 1, transform: { position_m: { x: id === "jackdaw" ? -2.2 : 2.2, y, z: id === "jackdaw" ? -2.2 : 2.2 }, orientation: galleonHeading(i * Math.PI) }, linearVelocity_m_s: { x: 0, y: 0, z: 0 }, angularVelocity_rad_s: { x: 0, y: 0, z: 0 } });
  // Two hulls ticked after physics; each tick's `struck` emissions reach the other hull on the next tick, as connections do.
  const round = (pose: (tick: number) => { jackdaw: { y: number; hold: number }; kestrel: { y: number; hold: number } }, ticks: number) => {
    const ids = ["jackdaw", "kestrel"] as const, hulls = ids.map(id => { const e = entity(id), b = e.behaviors.find(x => x.id === "hull")!; return { id, e, b, run: hullRuntime.create(e, b) }; });
    const log: { tick: number; id: string; port: string; value: any }[] = [];
    let inbox: Record<string, any[]> = { jackdaw: [], kestrel: [] };
    for (let tick = 0; tick < ticks; tick++) {
      const p = pose(tick), bodies = ids.map((id, i) => at(id, p[id].y, i)), next: Record<string, any[]> = { jackdaw: [], kestrel: [] };
      for (const h of hulls) h.run.tick("after-physics", { dt_s: dt, entity: h.e, behavior: h.b, input: { actions: [] }, snapshot: { bodies }, events: inbox[h.id],
        observations: { [FLUID_VOLUME_CAPABILITY]: { hold: p[h.id].hold } }, enqueue: () => {}, publish: () => {},
        emit: (port: string, value: any) => { log.push({ tick, id: h.id, port, value }); if (port === "struck") for (const o of ids) if (o !== h.id) next[o]!.push({ target: { port }, value }); } } as never);
      inbox = next;
    }
    return log.filter(l => l.port !== "objective");
  };
  const intact = { y: rest, hold: 0 }, flooded = { y: rest - .05, hold: .7 * capacity };
  const trip = Math.ceil(WATERLOGGED_S / dt) - 1, cap = Math.round(SINK_HOLD_S / dt);
  // Kestrel waterlogged from the start, hanging short of the founder line: it strikes after WATERLOGGED_S, and the round
  // ends SINK_HOLD_S later with the message decided at the strike. Jackdaw, beaten, reports nothing.
  const hang = round(() => ({ jackdaw: intact, kestrel: flooded }), trip + cap + 30);
  assert.equal(hang.length, 2, JSON.stringify(hang));
  const message = "Kestrel is waterlogged and strikes her colours. Player 1 wins the broadside!";
  assert.deepEqual([hang[0]!.id, hang[0]!.port, hang[0]!.value.message], ["kestrel", "struck", message]);
  assert.ok(Math.abs(hang[0]!.tick - trip) <= 1, `struck at tick ${hang[0]!.tick}`);
  assert.deepEqual([hang[1]!.id, hang[1]!.port, hang[1]!.value], ["kestrel", "outcome", { result: "won", message }]);
  assert.ok(Math.abs(hang[1]!.tick - hang[0]!.tick - cap) <= 1, `held ${hang[1]!.tick - hang[0]!.tick} ticks`);
  // The same strike, then the deck goes under the founder line 3 s into the hold: the round ends there, still waterlogged.
  const under = 3 / dt, sinks = round(t => ({ jackdaw: intact, kestrel: t > trip + under ? { y: rest - .6, hold: capacity } : flooded }), trip + cap + 30);
  assert.deepEqual(sinks.map(l => [l.id, l.port]), [["kestrel", "struck"], ["kestrel", "outcome"]]);
  assert.equal(sinks[1]!.value.message, message, "the result was decided at the strike");
  assert.ok(Math.abs(sinks[1]!.tick - (trip + under + 1)) <= 1, `ended at tick ${sinks[1]!.tick}`);
  // Both waterlogged on the same tick: the lower deck loses, and only it ends the round.
  const both = round(() => ({ jackdaw: { y: rest - .04, hold: .7 * capacity }, kestrel: flooded }), trip + cap + 30);
  assert.deepEqual(both.filter(l => l.port === "outcome").map(l => [l.id, l.value.message]), [["kestrel", message]]);
  // A strike stops play: the helm furls and steers nothing, the guns stay silent.
  const ship = entity("jackdaw"), bodies = ["jackdaw", "kestrel"].map((id, i) => at(id, rest, i)), struck = [{ target: { port: "struck" }, value: hang[0]!.value }];
  const fire = [{ entityId: "jackdaw", behaviorId: "cannon", actionId: "p1-fire", value: true, edge: "pressed", sequence: 1 }];
  const helm = helmRuntime.create(ship, ship.behaviors.find(b => b.id === "helm")!), cannon = cannonRuntime.create(ship, ship.behaviors.find(b => b.id === "cannon")!);
  const tick = (run: typeof helm, id: string, actions: any[], events: any[]) => { const out: any[] = [];
    run.tick("intent", { dt_s: dt, entity: ship, behavior: ship.behaviors.find(b => b.id === id)!, input: { actions }, snapshot: { bodies }, events, enqueue: (c: any) => out.push(c), publish: () => {} } as never); return out; };
  tick(helm, "helm", [{ entityId: "jackdaw", behaviorId: "helm", actionId: "p1-sail", value: 1, sequence: 1 }], []);
  assert.ok(tick(helm, "helm", [], []).some(c => c.kind === "impulse"), "under sail before the strike");
  assert.equal(tick(helm, "helm", [], struck).length, 0, "furled once a ship strikes");
  assert.equal(tick(cannon, "cannon", fire, struck).length, 0, "no broadside after a strike");
  // A broadside going off when the ship strikes falls silent: the guns still to fire stay silent.
  const rippling = cannonRuntime.create(ship, ship.behaviors.find(b => b.id === "cannon")!);
  assert.equal(tick(rippling, "cannon", fire, []).length, 1, "the first gun fires at the press");
  tick(rippling, "cannon", [], struck);
  for (let i = 0; i < 60; i++) assert.equal(tick(rippling, "cannon", [], []).length, 0, "no gun after the strike");
  // The round takes the held outcome, shows it, and Restart reverts the scene; a fresh hull starts in play.
  const r = entity("round"), rb = r.behaviors[0]!, rr = roundRuntime.create(r, rb), hud: any[] = [], commands: any[] = [];
  const rt = (events: any[], actions: any[] = []) => rr.tick("after-physics", { dt_s: dt, entity: r, behavior: rb, input: { actions }, events, enqueue: (c: any) => commands.push(c), emit: () => {}, publish: (_p: string, v: any) => hud.push(v) } as never);
  rt([]); rt([{ target: { port: "outcome" }, value: hang[1]!.value }]);
  assert.deepEqual([hud.at(-1).status, hud.at(-1).message], ["won", message]);
  rt([], [{ entityId: "round", behaviorId: rb.id, actionId: "restart", value: true, edge: "pressed", sequence: 1 }]);
  assert.deepEqual(commands.at(-1), { kind: "host", capability: SCENE_CAPABILITY, command: "revert", payload: {} });
  assert.equal(round(() => ({ jackdaw: intact, kestrel: intact }), 120).length, 0, "after the revert, intact ships play on");
});

test("body-cut: a shot opens a body-local cut in the galleon it lands on, keeps the rest, and stops at the sea", async () => {
  const { Box3DWorld } = await import("../../../interaction/adapters/box3d/world");
  const g = galleon(), scene = createBroadsideScene();
  scene.systems = { ...scene.systems, fluid: false };
  const plan = interactionCatalog.planDocument(scene.interaction, interactionCatalog.hostCapabilities);
  const ships = plan.document.entities.filter(e => e.kind === "broadside.ship").map(entity => ({ entity, recipe: helmRuntime.body!(entity) }));
  const world = await Box3DWorld.create(scene, ships, 1);
  try {
    const [jackdaw, kestrel] = ["jackdaw", "kestrel"].map(id => world.bodies.get(id)!);
    // Box3D weighs the geometry (oak and ballast).
    const mass = g.massProperties(GALLEON.density_kg_m3).mass_kg;
    assert.ok(Math.abs(jackdaw!.native.getMass() - mass) < 2e-3 * mass, `${jackdaw!.native.getMass()} vs ${mass}`);
    const pose = { position_m: jackdaw!.native.getPosition(), orientation: jackdaw!.native.getRotation() };
    const target = kestrel!.native.getPosition();
    // A flat shot from Jackdaw's side, abreast of Kestrel (the ships start staggered), lands on Kestrel's facing side
    // between the sea and the deck, in the laden ship's 0.153 m of freeboard (it drops 0.28 m on the way).
    const flat = broadside(pose, { x: 0, y: 0, z: 0 }, target, 14, 0)[1]!, gun = { ...flat, origin_m: { ...flat.origin_m, x: target.x, y: ARENA.waterline_m + .36 } };
    const hit = world.shoot({ command: "shot", ...gun, radius_m: .2, flight_s: 3, surface_y_m: ARENA.waterline_m, exclude: "jackdaw" });
    assert.equal(hit.hull, "kestrel", JSON.stringify({ hit, gun, target }));
    const cuts = kestrel!.description.cuts!;
    assert.equal(cuts.length, 1, "one breach");
    const breach = cuts[0]!;
    // Kestrel's bow points along -x: its starboard (body -x) faces Jackdaw. The breach is centred where the shot meets
    // the authored hull (the visible surface, not Box3D's proxy blocks), at the shot's height.
    assert.ok(breach.center_m.x < -0.3 && breach.center_m.x > -0.6, JSON.stringify(breach));
    assert.ok(Math.abs(g.surfaceDistance(breach.center_m)) < 0.01, `surface distance ${g.surfaceDistance(breach.center_m)}`);
    assert.ok(breach.center_m.y > GALLEON.waterline_m && breach.center_m.y < GALLEON.deck_y_m, JSON.stringify(breach));
    assert.ok(Math.abs(hit.point_m.y - target.y - breach.center_m.y) < 1e-6, "the reported point is the breach's");
    assert.deepEqual(breach.halfExtents_m, { x: .2, y: .2, z: .2 });
    assert.equal(jackdaw!.description.cuts!.length, 0, "the shooter is untouched");
    // The fluid and the renderer read the same live cut list.
    const parts = world.renderBodies().find(b => b.description.id === "interactive:kestrel")!;
    assert.equal(parts.description.cuts!.length, 1);
    // Fired straight down from above the sea beside the ships, a shot stops at the water.
    const splash = world.shoot({ command: "shot", origin_m: { x: 0, y: 2, z: 0 }, velocity_m_s: { x: 0, y: -5, z: 0 }, radius_m: .2, flight_s: 3, surface_y_m: ARENA.waterline_m });
    assert.equal(splash.hull, undefined);
    assert.ok(Math.abs(splash.point_m.y - ARENA.waterline_m) < 1e-9);
  } finally { world.destroy(); }
});

test("cannons: at the schema's elevation a broadside across the sailing lanes holes the enemy below the waterline", async () => {
  const { Box3DWorld } = await import("../../../interaction/adapters/box3d/world");
  galleon();
  const scene = createBroadsideScene(), y = galleonRestY();
  scene.systems = { ...scene.systems, fluid: false };
  // Abeam 4.4 m apart, centre to centre: the lanes the ships start in (z = -2.2 and 2.2).
  const lane = { jackdaw: { z: -2.2, heading: 0 }, kestrel: { z: 2.2, heading: Math.PI } } as Record<string, { z: number; heading: number }>;
  scene.interaction = { ...scene.interaction!, entities: scene.interaction!.entities.map(e => lane[e.id]
    ? { ...e, transform: { position_m: { x: 0, y, z: lane[e.id]!.z }, orientation: galleonHeading(lane[e.id]!.heading) } } : e) };
  const plan = interactionCatalog.planDocument(scene.interaction, interactionCatalog.hostCapabilities);
  const ships = plan.document.entities.filter(e => e.kind === "broadside.ship").map(entity => ({ entity, recipe: helmRuntime.body!(entity) }));
  const config = ships[0]!.entity.behaviors.find(b => b.type === "broadside.cannon")!.config as Record<string, number>;
  const world = await Box3DWorld.create(scene, ships, 1);
  try {
    const [jackdaw, kestrel] = ["jackdaw", "kestrel"].map(id => world.bodies.get(id)!);
    const pose = { position_m: jackdaw!.native.getPosition(), orientation: jackdaw!.native.getRotation() };
    for (const gun of broadside(pose, { x: 0, y: 0, z: 0 }, kestrel!.native.getPosition(), config.muzzle_m_s!, config.elevation_deg!)) {
      const hit = world.shoot({ command: "shot", ...gun, radius_m: config.shotRadius_m!, flight_s: 3, surface_y_m: ARENA.waterline_m, exclude: "jackdaw" });
      assert.equal(hit.hull, "kestrel", JSON.stringify(hit));
      const over = hit.point_m.y - ARENA.waterline_m;
      assert.ok(over > -config.shotRadius_m! && over < config.shotRadius_m!, `the cut straddles the sea: ${over.toFixed(3)} m over it`);
    }
    assert.equal(kestrel!.description.cuts!.length, 3);
  } finally { world.destroy(); }
});

test("body-cut and sails: three cuts in one tick over the rail keep the sails' anchors; the other ship's sails contact the cut hull", async () => {
  const { Box3DWorld } = await import("../../../interaction/adapters/box3d/world");
  const { clothStepFrames } = await import("../../../cloth/coupling");
  galleon();
  const scene = createBroadsideScene();
  scene.systems = { ...scene.systems, fluid: false };
  const plan = interactionCatalog.planDocument(scene.interaction, interactionCatalog.hostCapabilities);
  const ships = plan.document.entities.filter(e => e.kind === "broadside.ship").map(entity => ({ entity, recipe: helmRuntime.body!(entity) }));
  const world = await Box3DWorld.create(scene, ships, 1);
  try {
    const docs = broadsideSailDocuments(scene), mine = docs.find(d => d.id === "kestrel-sails")!, theirs = docs.find(d => d.id === "jackdaw-sails")!;
    const n = (d: typeof mine) => (d.geometry.kind === "inline" ? d.geometry.data.restPositions_m.length : 0) / 3;
    const terms = clothCouplingTerms(mine, scene, new Array(n(mine)).fill(0)), other = clothCouplingTerms(theirs, scene, new Array(n(theirs)).fill(0));
    const before = clothStepFrames(terms, world.renderBodies(), 1 / 60);
    const kestrel = world.bodies.get("kestrel")!, pose = scene.interaction!.entities.find(e => e.id === "kestrel")!.transform;
    // Three shots in one tick (three guns; cubes of the schema's shotRadius_m, 0.2 m), centred on the anchors of the
    // lower course's two sheets and its yard's port end: each takes the rail (and oak) the canvas is tied to.
    const anchors = mine.attachments!.map(a => quaternionInverseRotate(pose.orientation, { x: a.rest_m[0] - pose.position_m.x, y: a.rest_m[1] - pose.position_m.y, z: a.rest_m[2] - pose.position_m.z }));
    const lowest = [...anchors].sort((a, b) => a.y - b.y), r = .2;
    const centres = [lowest[0]!, lowest[1]!, anchors[0]!];
    kestrel.description = { ...kestrel.description, cuts: [...(kestrel.description.cuts ?? []), ...centres.map(c => ({ center_m: c, halfExtents_m: { x: r, y: r, z: r }, orientation: { w: 1, x: 0, y: 0, z: 0 } }))] };
    assert.equal(kestrel.description.cuts!.length, 3);
    // The attachments are frame terms, not contact: the same vertices held by the same frame with the same weights, and
    // the ship's frame (its pose, from which the anchors are taken) carries no shape and no cuts, before and after.
    assert.deepEqual(clothCouplingTerms(mine, scene, new Array(n(mine)).fill(0)), terms, "no anchor dropped or moved");
    const after = clothStepFrames(terms, world.renderBodies(), 1 / 60);
    assert.deepEqual(after.ids, before.ids);
    assert.equal(after.ids[0], "interactive:kestrel");
    // Its pose (start and end) is untouched; only its mass and inertia drop by the oak the cuts took.
    const { body: was, ...wasRest } = before.frames[0]!, { body: now, ...nowRest } = after.frames[0]!;
    assert.deepEqual(nowRest, wasRest, "the attachment frame's pose and terms are untouched by the cuts");
    assert.ok(now!.mass_kg < was!.mass_kg && now!.mass_kg > .99 * was!.mass_kg, `${now!.mass_kg} kg against ${was!.mass_kg} kg`);
    assert.equal(after.frames[0]!.contact, false);
    assert.equal(after.frames[0]!.shape.kind, "none");
    assert.equal(after.frames[0]!.cuts, undefined);
    // Jackdaw's sails contact Kestrel through its sampled field and the three cuts (uploaded as cut records only).
    const seen = clothStepFrames(other, world.renderBodies(), 1 / 60), k = seen.ids.indexOf("interactive:kestrel");
    assert.ok(k > 0 && seen.frames[k]!.contact && seen.frames[k]!.shape.kind === "sampled");
    assert.deepEqual(seen.frames[k]!.cuts, kestrel.description.cuts);
  } finally { world.destroy(); }
});

test("arena shell: the open top takes the lid away, so the native world neither wedges the galleons nor lets them leave", async () => {
  const { Box3DWorld } = await import("../../../interaction/adapters/box3d/world");
  const { sceneLatticeDimensions, solidVoxelShellForScene } = await import("../../../core/scene-lattice");
  galleon();
  const scene = createBroadsideScene(), ny = sceneLatticeDimensions(scene)[1];
  // The shell is the open-topped one, exactly: nothing solid at or above the rim, where the mastheads stand.
  assert.deepEqual(scene.solidVoxels, [...solidVoxelShellForScene(scene)]);
  assert.ok(scene.solidVoxels.every(p => p.minimum[1] < ny), "no lid over an open top");
  scene.systems = { ...scene.systems, fluid: false };
  const plan = interactionCatalog.planDocument(scene.interaction, interactionCatalog.hostCapabilities);
  const ships = plan.document.entities.filter(e => e.kind === "broadside.ship").map(entity => ({ entity, recipe: helmRuntime.body!(entity) }));
  const world = await Box3DWorld.create(scene, ships, 1);
  try {
    // With no sea, a galleon falls to the floor (a lid left at the rim held it up by its masts at y ~1.1), and driven
    // at 3 m/s into the +x wall it stops there: its stem never passes the wall at 6 m and ends held against it.
    // Jackdaw's bow is its body +z, turned onto world +x: its stem is its colliders' furthest corner at the pose it is in
    // (driven into the wall it pitches, by how much its inertia says; its centre's rebound is that pitch, not the wall).
    const jackdaw = world.bodies.get("jackdaw")!.native, start = jackdaw.getPosition().y;
    const stemAt = () => {
      const p = jackdaw.getPosition(), q = jackdaw.getRotation();
      let x = -Infinity;
      for (const c of ships[0]!.recipe.colliders!) for (const sx of [-1, 1]) for (const sy of [-1, 1]) for (const sz of [-1, 1])
        x = Math.max(x, p.x + quaternionRotate(q, { x: c.offset_m.x + sx * c.dimensions_m.x / 2, y: c.offset_m.y + sy * c.dimensions_m.y / 2, z: c.offset_m.z + sz * c.dimensions_m.z / 2 }).x);
      return x;
    };
    let furthest = -Infinity;
    for (let i = 0; i < 240; i++) {
      const v = jackdaw.getLinearVelocity();
      jackdaw.setLinearVelocity({ x: 3, y: v.y, z: v.z });
      world.step(1 / 60);
      furthest = Math.max(furthest, stemAt());
    }
    assert.ok(jackdaw.getPosition().y < start - .4, `the galleon reaches the floor (y ${jackdaw.getPosition().y.toFixed(3)} from ${start.toFixed(3)})`);
    const wall = .5 * ARENA.width_m, stem = stemAt();
    // Box3D's soft contact lets the corner in at the first impact while the test re-drives it at 3 m/s every step (4.4 cm
    // here). The shell's wall is one cell (ARENA.cell_m) thick outside x = 6: through is past its middle.
    assert.ok(furthest < wall + ARENA.cell_m / 2, `the stem never goes through the wall (furthest x ${furthest.toFixed(4)}, wall ${wall})`);
    assert.ok(stem > wall - .02 && stem <= wall + .02, `held against the wall: stem at x ${stem.toFixed(4)} (wall ${wall})`);
  } finally { world.destroy(); }
});
