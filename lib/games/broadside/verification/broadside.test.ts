/**
 * Broadside's bundle on the CPU: the scene plans and validates, both hulls reach the fluid as cut boxes that start
 * dry, Box3D weighs exactly the shell, the helm's forces are the sail's and the rudder's, a broadside flies toward the
 * enemy and a shot opens a local cut in the hull it lands on (and nothing else).
 */
import assert from "node:assert/strict";
import test from "node:test";
import { validateScene } from "../../../core/model";
import { cutMassProperties } from "../../../core/cut-mass";
import { initialBodyEnvelopeDistance } from "../../../core/initial-liquid-lattice";
import { interactionCatalog } from "../../../interaction/installed";
import { interactionScene } from "../../../interaction/adapters/scene";
import { bodyCutCommand } from "../../../interaction/runtime/capabilities";
import { GAME_BUNDLES } from "../../registry";
import { ARENA, BROADSIDE_SCENE_ID, broadside, broadsideBundle, createBroadsideScene, foundered, helmRuntime, helmWrench, HULL, hullHold, hullRestY, hullWalls } from "..";

const turn = (yaw: number) => ({ x: 0, y: Math.sin(yaw / 2), z: 0, w: Math.cos(yaw / 2) });

test("Broadside installs as one bundle, and its arena plans, validates and hands the fluid two dry cut hulls", () => {
  assert.ok(GAME_BUNDLES.includes(broadsideBundle));
  assert.equal(broadsideBundle.scenes[0]!.id, BROADSIDE_SCENE_ID);
  const scene = createBroadsideScene();
  assert.deepEqual(validateScene(scene), []);
  const plan = interactionCatalog.planDocument(scene.interaction, interactionCatalog.hostCapabilities);
  assert.deepEqual(plan.document.entities.map(e => e.id).sort(), ["jackdaw", "kestrel", "round"]);
  // The round's phase reaches each ship's helm and guns; the hulls' outcomes and hold meters reach the round.
  assert.equal(plan.document.connections.filter(c => c.source.port === "phase").length, 4);
  assert.equal(plan.document.connections.filter(c => c.target.entity === "round").length, 4);
  const physics = interactionScene(scene), hulls = physics.rigidBodies.filter(b => b.id.startsWith("interactive:"));
  assert.equal(hulls.length, 2, "each hull reaches the fluid once, as its cut box, never as its Box3D walls");
  for (const hull of hulls) {
    assert.equal(hull.shape, "box");
    assert.deepEqual(hull.cuts, [hullHold()]);
    assert.equal(hull.motion, "dynamic");
  }
  // A free cut hull's box displaces the t = 0 sea: its hold starts dry.
  const envelope = initialBodyEnvelopeDistance(physics)!;
  assert.ok(envelope(hulls[0]!.position_m) < 0);
  assert.ok(envelope({ x: 0, y: 1, z: 0 }) > 0);
  // The legend names both players' keys; at most four keys each.
  const round = plan.document.entities.find(e => e.id === "round")!;
  assert.match(String(round.config.controls), /Player 1: A\/D steer .* Player 2: /);
});

test("the hull floats with a third of its height clear and its walls weigh exactly the shell", () => {
  const d = HULL.size_m, shell = cutMassProperties("box", d, HULL.density_kg_m3, [hullHold()]);
  const walls = hullWalls().reduce((v, w) => v + w.dimensions_m.x * w.dimensions_m.y * w.dimensions_m.z, 0);
  assert.ok(Math.abs(walls - shell.volume_m3) < 1e-12, `walls ${walls} vs shell ${shell.volume_m3}`);
  const draft = ARENA.waterline_m - (hullRestY() - d.y / 2);
  assert.ok(draft > .6 * d.y && draft < .7 * d.y, `draft ${draft}`);
  // A flooded hold outweighs the intact reserve, and the shell alone is denser than the sea: it founders.
  const hold = 8 * hullHold().halfExtents_m.x * hullHold().halfExtents_m.y * hullHold().halfExtents_m.z;
  assert.ok(hold > d.x * d.z * (d.y - draft) && HULL.density_kg_m3 > 1000);
  const recipe = helmRuntime.body!({ id: "s", kind: "broadside.ship", name: "s", version: 1, config: {}, behaviors: [], transform: { position_m: { x: 0, y: 0, z: 0 }, orientation: turn(0) } });
  assert.deepEqual(recipe.cuts, [hullHold()]);
  assert.equal(recipe.colliders!.length, 6);
});

test("helm: the sail drives along the heading and heels the hull; the rudder needs way on", () => {
  const q = turn(Math.PI / 2), ahead = { x: 0, y: 0, z: -1 };
  const sail = helmWrench(q, { x: 0, y: 0, z: 0 }, 1, 0, 2000, 900);
  assert.ok(Math.abs(sail.force_N.x - ahead.x * 2000) < 1e-9 && Math.abs(sail.force_N.z - ahead.z * 2000) < 1e-9);
  // The pull at the mast head heels the hull about its keel (x body axis, -z.. here world x).
  assert.ok(Math.abs(sail.torque_N_m.x) > 2000 * HULL.mastHeight_m * .99 && Math.abs(sail.torque_N_m.y) < 1e-9);
  const still = helmWrench(q, { x: 0, y: 0, z: 0 }, 0, 1, 2000, 900);
  assert.equal(Math.hypot(still.torque_N_m.x, still.torque_N_m.y, still.torque_N_m.z), 0, "no rudder force at rest");
  const moving = helmWrench(turn(0), { x: 2, y: 0, z: 0 }, 0, 1, 2000, 900), fast = helmWrench(turn(0), { x: 4, y: 0, z: 0 }, 0, 1, 2000, 900);
  // Starboard helm turns the bow to starboard (+z): a negative yaw rate about +y for a bow on +x.
  assert.ok(moving.torque_N_m.y < 0);
  assert.ok(Math.abs(fast.torque_N_m.y / moving.torque_N_m.y - 4) < 1e-9, "rudder lift grows as the square of the speed");
});

test("cannons: a broadside leaves the side facing the enemy; founder rules", () => {
  const pose = { position_m: { x: 0, y: 1, z: 0 }, orientation: turn(0) };
  for (const target of [{ x: 0, y: 1, z: 5 }, { x: 1, y: 1, z: -5 }]) {
    const guns = broadside(pose, { x: 0, y: 0, z: 0 }, target, 14, 4);
    assert.equal(guns.length, HULL.guns_x_m.length);
    for (const gun of guns) {
      assert.ok(Math.sign(gun.velocity_m_s.z) === Math.sign(target.z) && Math.sign(gun.origin_m.z) === Math.sign(target.z));
      assert.ok(gun.velocity_m_s.y > 0 && gun.origin_m.y > pose.position_m.y + HULL.size_m.y / 2);
      assert.doesNotThrow(() => bodyCutCommand("shot", { ...gun, radius_m: .2, flight_s: 3 } as never));
    }
  }
  const rest = { position_m: { x: 0, y: hullRestY(), z: 0 }, orientation: turn(0) };
  assert.equal(foundered(rest, ARENA.waterline_m, 75), false);
  assert.equal(foundered({ ...rest, position_m: { ...rest.position_m, y: ARENA.waterline_m - 1 } }, ARENA.waterline_m, 75), true, "deck under");
  assert.equal(foundered({ ...rest, orientation: { x: Math.sin(.7), y: 0, z: 0, w: Math.cos(.7) } }, ARENA.waterline_m, 75), true, "capsized past 75 degrees");
  assert.throws(() => bodyCutCommand("shot", { origin_m: { x: 0, y: 0, z: 0 }, velocity_m_s: { x: 1, y: 0, z: 0 }, radius_m: 5, flight_s: 1 }), /radius_m/);
  assert.throws(() => bodyCutCommand("blast", {}), /unknown command/);
});

test("body-cut: a shot opens a body-local cut in the hull it lands on, keeps the rest, and stops at the sea", async () => {
  const { Box3DWorld } = await import("../../../interaction/adapters/box3d/world");
  const scene = createBroadsideScene();
  scene.systems = { ...scene.systems, fluid: false };
  const plan = interactionCatalog.planDocument(scene.interaction, interactionCatalog.hostCapabilities);
  const ships = plan.document.entities.filter(e => e.kind === "broadside.ship").map(entity => ({ entity, recipe: helmRuntime.body!(entity) }));
  const world = await Box3DWorld.create(scene, ships, 1);
  try {
    const [jackdaw, kestrel] = ["jackdaw", "kestrel"].map(id => world.bodies.get(id)!);
    // Box3D weighs the shell.
    assert.ok(Math.abs(jackdaw!.native.getMass() - cutMassProperties("box", HULL.size_m, HULL.density_kg_m3, [hullHold()]).mass_kg) < 1e-3 * jackdaw!.native.getMass());
    const pose = { position_m: jackdaw!.native.getPosition(), orientation: jackdaw!.native.getRotation() };
    const target = kestrel!.native.getPosition();
    // A flat shot from Jackdaw's side, abreast of Kestrel (the ships start staggered) and at its waterline, lands on
    // its facing side. (From the rail the same shot clears Kestrel's low rail and lands on its deck.)
    const flat = broadside(pose, { x: 0, y: 0, z: 0 }, target, 14, 0)[1]!, gun = { ...flat, origin_m: { ...flat.origin_m, x: target.x, y: ARENA.waterline_m + .15 } };
    const hit = world.shoot({ command: "shot", ...gun, radius_m: .2, flight_s: 3, surface_y_m: ARENA.waterline_m, exclude: "jackdaw" });
    assert.equal(hit.hull, "kestrel", JSON.stringify({ hit, gun, target }));
    const cuts = kestrel!.description.cuts!;
    assert.equal(cuts.length, 2, "the hold and one breach");
    assert.deepEqual(cuts[0], hullHold(), "the authored hold is kept");
    const breach = cuts[1]!;
    // Kestrel faces -x (half a turn about y): Jackdaw's shot meets its local +z side (world -z).
    assert.ok(Math.abs(Math.abs(breach.center_m.z) - HULL.size_m.z / 2) < .02, JSON.stringify(breach));
    assert.deepEqual(breach.halfExtents_m, { x: .2, y: .2, z: .2 });
    assert.equal(jackdaw!.description.cuts!.length, 1, "the shooter is untouched");
    // The fluid and the renderer read the same live cut list.
    const parts = world.renderBodies().find(b => b.description.id === "interactive:kestrel")!;
    assert.equal(parts.description.cuts!.length, 2);
    // Fired straight down from above the sea beside the ships, a shot stops at the water.
    const splash = world.shoot({ command: "shot", origin_m: { x: 0, y: 2, z: 0 }, velocity_m_s: { x: 0, y: -5, z: 0 }, radius_m: .2, flight_s: 3, surface_y_m: ARENA.waterline_m });
    assert.equal(splash.hull, undefined);
    assert.ok(Math.abs(splash.point_m.y - ARENA.waterline_m) < 1e-9);
  } finally { world.destroy(); }
});
