/**
 * Broadside's ship (lane B, docs/plans/games/PLAN.md): one free hull and three behaviors.
 *
 * - The hull is the sailing galleon, a sampled-volume body (lib/core/sampled-body.ts) minus its live cuts
 *   (BodyRecipe.cuts, empty until a shot lands). The fluid, the raster and picking read the galleon's own geometry; Box3D
 *   owns the body through its proxy boxes (SampledBodyGeometry.proxyBoxes), which weigh what the geometry weighs. Water
 *   meets the authored hull and, once a shot opens a breach, pours through it into the hold. Nothing scripts a sink:
 *   the flood's weight reaches the hull through the pressure coupling.
 * - `broadside.helm`: the sail (furled, half, full) drives the hull along its heading with a force at the mast head,
 *   so a full sail heels it; the rudder turns it with a lift that grows with the square of the speed through the water.
 * - `broadside.cannon`: a broadside from the side facing the enemy, rippled bow to stern `ripple_s` apart. Each gun's
 *   shot flies through the `body-cut` host capability, which opens a local cut where it lands on a hull.
 * - `broadside.hull`: the hold's water (a `fluid-volume` probe) on the HUD, and the ship's loss. A ship strikes when it
 *   founders (deck under), capsizes, or is waterlogged (half-full hold, deck within `waterlogged_m` of the sea, for 1 s).
 *   That decides the loser at once and stops play (`struck`). The round's outcome waits until the struck ship founders
 *   or SINK_HOLD_S passes, so the sinking is shown.
 *
 * Keys are plugin configuration (BROADSIDE_KEYS): two players on one keyboard, every action game-scoped, and each ship
 * obeys its own player's actions.
 */
import type { ActionDefinition, BehaviorPlugin, BehaviorTickContext, BodySnapshot, EntityKindPlugin, JsonValue } from "../../interaction/contracts";
import type { BodyRecipe, PhysicsBehaviorFactory } from "../../interaction/runtime/physics";
import { BODY_CUT_CAPABILITY, FLUID_VOLUME_CAPABILITY } from "../../interaction/runtime/capabilities";
import { quaternionRotate } from "../../core/rigid-body";
import type { Quaternion, Vec3 } from "../../core/model";
import type { SolidBoxCut } from "../../core/solid-cuts";
import { sampledBodyGeometry, type SampledBodySpec } from "../../core/sampled-body";
import { changePublisher, gameEditor, gameSchema, num, roundPorts, STATUS_REPRESENTATION, str, type SettingRule } from "../kit";

export const SHIP_KIND = "broadside.ship";
export const HELM_BEHAVIOR = "broadside.helm";
export const CANNON_BEHAVIOR = "broadside.cannon";
export const HULL_BEHAVIOR = "broadside.hull";

/**
 * The key map (plugin configuration): steer, sail up/down, fire, per player. Player 2's right hand rests on the
 * arrows, so Right Shift (just above them) fires as well as Enter. `legend` is the HUD's (lib/games/kit/hud.ts).
 */
export const BROADSIDE_KEYS = {
  1: { port: "KeyA", starboard: "KeyD", hoist: "KeyW", furl: "KeyS", fire: "Space", fireAlso: [] as readonly string[], hoistLabel: "W",
    legend: "A/D: Steer | W/S: Sail up/down | Space: Fire" },
  2: { port: "ArrowLeft", starboard: "ArrowRight", hoist: "ArrowUp", furl: "ArrowDown", fire: "Enter", fireAlso: ["ShiftRight"] as readonly string[], hoistLabel: "↑",
    legend: "←/→: Steer | ↑/↓: Sail up/down | Enter/Right Shift: Fire" },
} as const;
export type BroadsidePlayer = keyof typeof BROADSIDE_KEYS;

/**
 * The laden galleon's centre of mass in the scaled asset frame (SampledBodyGeometry.offset_m for GALLEON.spec): the
 * body frame's origin. Every body-frame figure below is an asset-frame figure less this, so a change to the ship's
 * mass moves them with it (verification/broadside.test.ts asserts it against the geometry).
 */
const LADEN_COM_m = { x: -0.0005, y: -0.1433, z: -0.1833 } as const;
// The centreline stays the body's x = 0: the centre of mass lies within 0.5 mm of it (the mesh is not quite symmetric).
const fromAsset = (v: Vec3): Vec3 => ({ x: v.x, y: v.y - LADEN_COM_m.y, z: v.z - LADEN_COM_m.z });

/**
 * The galleon, body-local (the body frame of SampledBodyGeometry: the laden centre of mass at the origin), z along the
 * keel (+z the bow), y up, +x to port. At a tenth of the asset's size it is 3.6 m from stern to bow, 1 m in the beam,
 * and its main deck stands at asset y 0.342. Sails, rigging and the pennant are cloth's, not the body's.
 * - Mass: oak at 261 kg/m^3, and the bilge below asset height -2.5 m (scaled -0.25 m, the lowest 0.248 m^3 of solid)
 *   carries the ship's stores: pig-iron and stone ballast and shot, stowed where real ballast sits, at a mean
 *   4458 kg/m^3 (17.08 times the oak). Together 1500 kg, about 590 kg of it the stores beyond the oak they replace.
 * - The laden ship rides 0.19 m below the authored waterline (asset y = 0): the envelope below body y 0.3323 (asset
 *   0.189) holds exactly its mass of sea (GALLEON.waterline_m, asserted against the geometry). Freeboard to the main
 *   deck is 0.153 m.
 * - The hull's walls are 0.15 m thick (shell_m): thinner than 1.2 fluid cells at Broadside's h = 12.5 cm they leak.
 *   Their oak displaces 1.45 m^3 below the deck line, so the stores are what let a flooded ship go under. Fully
 *   flooded, the ship's solid holds it with its deck 0.24 m under the sea, so a holed ship founders.
 *   (progress-lane-b.md, 2026-12-06: the user chose laden ships with a waterlogged loss rule.)
 */
export const GALLEON = {
  spec: { asset: "sailing-galleon", scale: 0.1, exclude: ["sail", "rope", "Tar-black pennant"], shell_m: 0.15,
    ballast: { below_m: -2.5, factor: 17.08 } } satisfies SampledBodySpec as SampledBodySpec,
  density_kg_m3: 261,
  /** The laden centre of mass, scaled asset frame (the body frame's origin). */
  centerOfMass_m: LADEN_COM_m,
  /** The balance waterline, body y (the sea's surface on the upright intact ship). */
  waterline_m: 0.3323,
  /** The hull's box, body frame (keel to main deck, stern to bow; the masts and bowsprit stand clear of it). */
  hull_m: { min: fromAsset({ x: -0.5, y: -0.418, z: -1.779 }), max: fromAsset({ x: 0.5, y: 0.362, z: 1.821 }) },
  deck_y_m: fromAsset({ x: 0, y: 0.342, z: 0 }).y,
  /** Where the sails' pull acts: the centre of effort, above the main mast. */
  sailEffort_m: fromAsset({ x: 0, y: 1.562, z: 0.021 }),
  /** The rudder's lever arm: the sternpost. */
  stern_z_m: fromAsset({ x: 0, y: 0, z: -1.779 }).z,
  /** Guns along each rail: body z, at `gunHeight_m` over the centre, `gunReach_m` out from the keel. */
  guns_z_m: [-0.379, 0.221, 0.821].map(z => fromAsset({ x: 0, y: 0, z }).z),
  gunHeight_m: fromAsset({ x: 0, y: 0.462, z: 0 }).y,
  gunReach_m: 0.55,
  /** Proxy boxes per side of Box3D's blocks (SampledBodyGeometry.proxyBoxes), in envelope cells. */
  proxyBlock: 8,
} as const;
/** Yaw (about +y) that sails the galleon's bow (+z body) along world heading `heading` (radians from +x toward -z). */
export function galleonHeading(heading: number): Quaternion {
  const yaw = heading + Math.PI / 2;
  return { x: 0, y: Math.sin(yaw / 2), z: 0, w: Math.cos(yaw / 2) };
}
/** The lower hold, body frame: the probe the hull's meter measures (inside the envelope, clear of the oak walls). */
export function galleonHold(): SolidBoxCut {
  return { center_m: fromAsset({ x: 0, y: -0.013, z: -0.179 }), halfExtents_m: { x: 0.25, y: 0.175, z: 1.2 }, orientation: { w: 1, x: 0, y: 0, z: 0 } };
}
/** Box3D's proxy (the geometry must be loaded: lib/core/sampled-body-loader.ts, `sampledBodies` below). */
export function galleonColliders(): NonNullable<BodyRecipe["colliders"]> {
  return sampledBodyGeometry(GALLEON.spec).proxyBoxes(GALLEON.density_kg_m3, GALLEON.proxyBlock).map((box, i) => ({
    id: `proxy-${i}`, offset_m: { ...box.center_m }, density_kg_m3: box.density_kg_m3,
    dimensions_m: { x: 2 * box.halfExtents_m.x, y: 2 * box.halfExtents_m.y, z: 2 * box.halfExtents_m.z } }));
}
const hullSize = (): Vec3 => ({ x: GALLEON.hull_m.max.x - GALLEON.hull_m.min.x, y: GALLEON.hull_m.max.y - GALLEON.hull_m.min.y, z: GALLEON.hull_m.max.z - GALLEON.hull_m.min.z });

const rules: Record<string, SettingRule> = {
  player: { choices: ["1", "2"] }, name: { maxLength: 40 }, enemy: { maxLength: 80 },
  sailForce_N: { min: 0, max: 1e5 }, rudderLift_N_s2_m2: { min: 0, max: 1e5 },
  muzzle_m_s: { min: 1, max: 60 }, elevation_deg: { min: -10, max: 45 }, reload_s: { min: .2, max: 30 }, ripple_s: { min: 0, max: .5 }, shotRadius_m: { min: .05, max: 1 },
  waterline_m: { min: -100, max: 100 }, capsize_deg: { min: 10, max: 120 }, waterlogged_m: { min: 0, max: 1 },
};
/** Elevation 2 deg: from the guns, 0.27 m over the sea, a 14 m/s shot reaches the enemy's waterline across the cove's
 * sailing lanes. Box3D sweep: abeam at 3.5-5 m centre to centre it lands 0.02-0.21 m over the sea, so the shot's
 * 0.2 m cut opens below the waterline; closer it holes the topsides. At -6 deg it fell into the sea short of 3 m, and
 * the ships sail 4.4 m apart. */
const schema = gameSchema({ player: "1", name: "Jackdaw", enemy: "kestrel", sailForce_N: 200, rudderLift_N_s2_m2: 130,
  muzzle_m_s: 14, elevation_deg: 2, reload_s: 4, ripple_s: .05, shotRadius_m: .2, waterline_m: 1, capsize_deg: 75, waterlogged_m: .12 }, rules);
const player = (ctx: BehaviorTickContext): BroadsidePlayer => (str(ctx.entity.config, "player") === "2" ? 2 : 1);
const playing = (phase: { value: string }) => phase.value === "play";

/**
 * Each action is declared on the behavior that reads it: the input router addresses a sample to the declaring
 * behavior (entity, behavior, action), and a runtime only sees samples addressed to its own behavior id. The helm reads
 * steer and sail; the cannons read fire.
 */
function helmActionsFor(p: BroadsidePlayer): ActionDefinition[] {
  const k = BROADSIDE_KEYS[p];
  return [
    { id: `p${p}-steer`, label: `Player ${p} steer`, kind: "axis1", scope: "game", bindings: [{ device: "keyboard", code: k.port, value: -1 }, { device: "keyboard", code: k.starboard, value: 1 }] },
    { id: `p${p}-sail`, label: `Player ${p} sail`, kind: "axis1", scope: "game", bindings: [{ device: "keyboard", code: k.hoist, value: 1 }, { device: "keyboard", code: k.furl, value: -1 }] },
  ];
}
function cannonActionsFor(p: BroadsidePlayer): ActionDefinition[] {
  const k = BROADSIDE_KEYS[p];
  return [{ id: `p${p}-fire`, label: `Player ${p} fire`, kind: "button", scope: "game", bindings: [k.fire, ...k.fireAlso].map(code => ({ device: "keyboard" as const, code, value: true })) }];
}
const phaseInput = { ...roundPorts.phase };
/** A ship has struck (its loss rule tripped): `{ entity, at_s, freeboard_m, message }` from its hull to both ships'
 * helms, cannons and hulls. Play stops at once: both helms furl and both guns fall silent while the loser sinks. The
 * round's end waits on the loser's hull (hullRuntime). */
export const STRUCK_REPRESENTATION = "broadside.struck";
export const struckPort = { id: "struck", representation: STRUCK_REPRESENTATION, lifetime: "frame" as const };
/** The sail setting and the guns' reload, as a line on the HUD beside the ship's name. */
const statusOutput = { id: "status", representation: STATUS_REPRESENTATION, lifetime: "frame" as const };

export const helmBehavior: BehaviorPlugin = {
  id: HELM_BEHAVIOR, schema, editor: gameEditor("Helm", "Broadside", 0, schema, rules), requiresHost: ["box3d"],
  phases: [{ phase: "intent" }], inputs: [phaseInput, struckPort], outputs: [statusOutput], actions: [...helmActionsFor(1), ...helmActionsFor(2)],
};
export const cannonBehavior: BehaviorPlugin = {
  id: CANNON_BEHAVIOR, schema, editor: gameEditor("Cannons", "Broadside", 1, schema, rules), requiresHost: ["box3d", BODY_CUT_CAPABILITY],
  phases: [{ phase: "intent" }], inputs: [phaseInput, struckPort], outputs: [statusOutput], actions: [...cannonActionsFor(1), ...cannonActionsFor(2)],
};
export const hullBehavior: BehaviorPlugin = {
  id: HULL_BEHAVIOR, schema, editor: gameEditor("Hull", "Broadside", 2, schema, rules), requiresHost: ["box3d", FLUID_VOLUME_CAPABILITY],
  phases: [{ phase: "before-physics" }, { phase: "after-physics" }], inputs: [struckPort], outputs: [roundPorts.objective, roundPorts.outcome, struckPort],
};
export const shipKind: EntityKindPlugin = {
  id: SHIP_KIND, schema, editor: gameEditor("Ship", "Broadside", 0, schema, rules),
  placement: { alignment: "upright", overlap: "reject" },
  preview: () => ({ shape: "box", dimensions_m: hullSize() }),
  compose: config => [
    { id: "helm", type: HELM_BEHAVIOR, version: schema.version, config },
    { id: "cannon", type: CANNON_BEHAVIOR, version: schema.version, config },
    { id: "hull", type: HULL_BEHAVIOR, version: schema.version, config },
  ],
};

const body = (ctx: BehaviorTickContext, id = ctx.entity.id): BodySnapshot | undefined => ctx.snapshot?.bodies.find(b => b.entityId === id);
const rotate = (q: Quaternion, v: Vec3) => quaternionRotate(q, v);
const cross = (a: Vec3, b: Vec3): Vec3 => ({ x: a.y * b.z - a.z * b.y, y: a.z * b.x - a.x * b.z, z: a.x * b.y - a.y * b.x });
const dot = (a: Vec3, b: Vec3) => a.x * b.x + a.y * b.y + a.z * b.z;
const scale = (a: Vec3, s: number): Vec3 => ({ x: a.x * s, y: a.y * s, z: a.z * s });
const add = (a: Vec3, b: Vec3): Vec3 => ({ x: a.x + b.x, y: a.y + b.y, z: a.z + b.z });
const axis = (ctx: BehaviorTickContext, id: string) => {
  const v = ctx.input.actions.find(a => a.entityId === ctx.entity.id && a.behaviorId === ctx.behavior.id && a.actionId === id)?.value;
  return typeof v === "number" ? v : 0;
};
const pressedNow = (ctx: BehaviorTickContext, id: string) => ctx.input.actions.some(a => a.entityId === ctx.entity.id && a.behaviorId === ctx.behavior.id && a.actionId === id && a.edge === "pressed");
const roundPhase = (ctx: BehaviorTickContext, phase: { value: string }) => {
  for (const e of ctx.events) {
    if (e.target.port === "phase" && typeof e.value === "string") phase.value = e.value;
    else if (e.target.port === struckPort.id && phase.value === "play") phase.value = "struck";
  }
};

/** Sail settings: furled, half, full (a fraction of sailForce_N). */
export const SAIL_LEVELS = [0, .5, 1] as const;
/** The helm's HUD line per sail setting: a furled ship has no way on, so its rudder cannot turn it yet. */
export const sailStatus = (sail: number, p: BroadsidePlayer) => sail === 0 ? `Sail furled: ${BROADSIDE_KEYS[p].hoistLabel} to hoist` : sail === 1 ? "Half sail" : "Full sail";
/** The guns' HUD line. */
export const gunStatus = (reload_s: number) => reload_s > 0 ? `Reloading ${Math.ceil(reload_s)} s` : "Guns ready";

/** The helm's force and torque this tick, world frame, about the hull's centre: pure, for the tests. */
export function helmWrench(q: Quaternion, v: Vec3, sail: number, steer: number, sailForce_N: number, rudderLift: number): { force_N: Vec3; torque_N_m: Vec3 } {
  // Bow +z, starboard -x (the right hand of a helmsman facing the bow with +y up).
  const ahead = rotate(q, { x: 0, y: 0, z: 1 }), starboard = rotate(q, { x: -1, y: 0, z: 0 });
  // The sail pulls at its centre of effort: forward drive, and a heel moment from the height it acts at.
  const thrust = scale(ahead, sail * sailForce_N), effort = rotate(q, GALLEON.sailEffort_m);
  // The rudder at the stern: a side force growing as the square of the speed through the water, so a ship at rest
  // cannot turn; its moment about the centre turns the bow toward `steer` (+1 starboard).
  const u = dot(v, ahead), lift = scale(starboard, -steer * rudderLift * u * Math.abs(u)), stern = scale(ahead, GALLEON.stern_z_m);
  return { force_N: add(thrust, lift), torque_N_m: add(cross(effort, thrust), cross(stern, lift)) };
}

export const helmRuntime: PhysicsBehaviorFactory = {
  type: HELM_BEHAVIOR,
  sampledBodies: [GALLEON.spec],
  body: () => ({ shape: { shape: "box", dimensions_m: hullSize() }, sampledVolume: GALLEON.spec, motion: "dynamic", density: GALLEON.density_kg_m3,
    friction: .4, restitution: .05, colliders: galleonColliders(), cuts: [] }),
  create: () => {
    const phase = { value: "play" };
    // The sail steps one level per press: an axis sample carries no edge (only buttons do), so the step is taken where
    // the held axis leaves rest or reverses.
    let sail = 0, held = 0;
    const publish = changePublisher();
    return { tick: (_p, ctx) => {
      roundPhase(ctx, phase);
      const b = body(ctx); if (!b) return;
      const p = player(ctx), c = ctx.entity.config, press = Math.sign(axis(ctx, `p${p}-sail`));
      if (playing(phase)) {
        if (press !== 0 && press !== held) sail = Math.max(0, Math.min(SAIL_LEVELS.length - 1, sail + press));
      } else sail = 0;
      held = press;
      publish(ctx, "status", sailStatus(sail, p));
      const steer = playing(phase) ? axis(ctx, `p${p}-steer`) : 0;
      const w = helmWrench(b.transform.orientation, b.linearVelocity_m_s, SAIL_LEVELS[sail]!, steer, num(c, "sailForce_N"), num(c, "rudderLift_N_s2_m2"));
      if (Math.hypot(w.force_N.x, w.force_N.y, w.force_N.z) + Math.hypot(w.torque_N_m.x, w.torque_N_m.y, w.torque_N_m.z) === 0) return;
      ctx.enqueue({ kind: "impulse", bodyId: b.bodyId, bodyGeneration: b.bodyGeneration, linear_N_s: scale(w.force_N, ctx.dt_s), angular_N_m_s: scale(w.torque_N_m, ctx.dt_s) });
    }, dispose() {} };
  },
};

/** The guns' muzzles and shot velocities for a broadside toward `target_m`, world frame: pure, for the tests. */
export function broadside(pose: { position_m: Vec3; orientation: Quaternion }, velocity_m_s: Vec3, target_m: Vec3, muzzle_m_s: number, elevation_deg: number) {
  const q = pose.orientation, side = rotate(q, { x: 1, y: 0, z: 0 }), to = { x: target_m.x - pose.position_m.x, y: 0, z: target_m.z - pose.position_m.z };
  const facing = dot(to, side) >= 0 ? 1 : -1, out = scale(side, facing), flat = Math.hypot(out.x, out.z) || 1;
  const e = elevation_deg * Math.PI / 180, dir = { x: out.x / flat * Math.cos(e), y: Math.sin(e), z: out.z / flat * Math.cos(e) };
  return GALLEON.guns_z_m.map(z => {
    const local = { x: facing * GALLEON.gunReach_m, y: GALLEON.gunHeight_m, z };
    return { origin_m: add(pose.position_m, rotate(q, local)), velocity_m_s: add(velocity_m_s, scale(dir, muzzle_m_s)) };
  });
}

/** The time after the fire press at which each gun (GALLEON.guns_z_m's order, bow first) goes off: a rippled
 * broadside, `ripple_s` apart. The guns are fired in turn, as they often were, rather than all on one tick; each shot
 * leaves from the ship as it is when that gun fires. Pure, for the tests. */
export const rippleTimes = (ripple_s: number): number[] => GALLEON.guns_z_m.map((_, i) => i * ripple_s);

export const cannonRuntime: PhysicsBehaviorFactory = {
  type: CANNON_BEHAVIOR,
  create: () => {
    const phase = { value: "play" };
    // `since` is the time since the fire press while a broadside is going off (undefined between broadsides); `next`
    // is the next gun to fire.
    let reload = 0, since: number | undefined, next = 0;
    const publish = changePublisher();
    return { tick: (_p, ctx) => {
      roundPhase(ctx, phase);
      reload = Math.max(0, reload - ctx.dt_s);
      publish(ctx, "status", gunStatus(reload));
      const c = ctx.entity.config, b = body(ctx), enemy = body(ctx, str(c, "enemy"));
      // A strike silences the guns still to fire.
      if (!playing(phase)) since = undefined;
      if (!b || !enemy || !playing(phase)) return;
      if (since === undefined && reload <= 0 && pressedNow(ctx, `p${player(ctx)}-fire`)) { reload = num(c, "reload_s"); since = 0; next = 0; }
      if (since === undefined) return;
      const times = rippleTimes(num(c, "ripple_s"));
      const guns = broadside(b.transform, b.linearVelocity_m_s, enemy.transform.position_m, num(c, "muzzle_m_s"), num(c, "elevation_deg"));
      // Half a tick's tolerance: a gun due on this tick fires on it, whatever the rounding of the summed dt.
      for (; next < times.length && times[next]! <= since + ctx.dt_s / 2; next++)
        ctx.enqueue({ kind: "host", capability: BODY_CUT_CAPABILITY, command: "shot", payload: { ...guns[next]!, radius_m: num(c, "shotRadius_m"), flight_s: 3, surface_y_m: num(c, "waterline_m"), exclude: ctx.entity.id } as unknown as JsonValue });
      since = next < times.length ? since + ctx.dt_s : undefined;
    }, dispose() {} };
  },
};

/** The main deck's height over the sea, at the deck's centre (a heel or a pitch lowers it only by their cosine). */
export function deckFreeboard(pose: { position_m: Vec3; orientation: Quaternion }, waterline_m: number): number {
  return add(pose.position_m, scale(rotate(pose.orientation, { x: 0, y: 1, z: 0 }), GALLEON.deck_y_m)).y - waterline_m;
}
/** The main deck is under when it is 0.2 m below the sea (a quarter of the hull's depth); capsized past capsize_deg. */
export function foundered(pose: { position_m: Vec3; orientation: Quaternion }, waterline_m: number, capsize_deg: number): boolean {
  const up = rotate(pose.orientation, { x: 0, y: 1, z: 0 });
  return deckFreeboard(pose, waterline_m) < -hullSize().y / 4 || up.y < Math.cos(capsize_deg * Math.PI / 180);
}
/** Waterlogged: a hold at least half full of sea and the deck within `waterlogged_m` of it. The intact laden ship
 * rides 0.153 m clear with a dry hold, so its bobbing never meets both; a flooded ship that hangs between this and
 * foundering still ends the round once it has stayed so for WATERLOGGED_S. */
export function waterlogged(pose: { position_m: Vec3; orientation: Quaternion }, waterline_m: number, waterlogged_m: number, holdFraction: number): boolean {
  return holdFraction >= 0.5 && deckFreeboard(pose, waterline_m) < waterlogged_m;
}
export const WATERLOGGED_S = 1;
/** The longest the round's end waits on a struck ship to founder (user, 2026-12-07: "show the sinking"). It is the
 * probe's breach-to-founder time: the holed galleon crosses the founder line 7.0-7.2 s after the breach
 * (galleon-flood.test.ts, 1.25 m tank). A ship strikes no earlier than its breach, so one that sinks like the probe's
 * founders within the hold. A ship that hangs waterlogged, short of foundering, ends the round at the cap. */
export const SINK_HOLD_S = 7.2;
/** The round's message for a lost ship, and who wins it. */
export function lossMessage(name: string, loss: "founders" | "capsizes" | "waterlogged", player: BroadsidePlayer): string {
  const what = loss === "waterlogged" ? "is waterlogged and strikes her colours" : loss;
  return `${name} ${what}. Player ${player === 1 ? 2 : 1} wins the broadside!`;
}

export const hullRuntime: PhysicsBehaviorFactory = {
  type: HULL_BEHAVIOR,
  create: () => {
    let wait = 0, reported = -1, holdFraction = 0, logged = 0, clock = 0, ended = false, beaten = false;
    // This ship's strike: decided when its rule trips, announced at once, and handed to the round when it founders or
    // SINK_HOLD_S has passed. `beaten`: the other ship struck first, so this one only sails on to the end.
    let struck: { at_s: number; freeboard_m: number; message: string } | undefined;
    const holdBox = galleonHold(), hold = holdBox.halfExtents_m, capacity_L = Math.round(8 * hold.x * hold.y * hold.z * 1000);
    return { tick: (phase, ctx) => {
      const b = body(ctx); if (!b) return;
      const c = ctx.entity.config, name = str(c, "name");
      if (phase === "before-physics") {
        wait -= ctx.dt_s; if (wait > 0) return; wait += .25;
        // The hold's water, measured over the world box that holds the hold at this pose (a listing hull's box
        // grows; the measurement reads the hold and a sliver of the sea at its corners).
        const q = b.transform.orientation, p = add(b.transform.position_m, rotate(q, holdBox.center_m)), e = { x: 0, y: 0, z: 0 };
        for (const [i, a] of (["x", "y", "z"] as const).entries()) {
          const unit = { x: i === 0 ? 1 : 0, y: i === 1 ? 1 : 0, z: i === 2 ? 1 : 0 }, col = rotate(q, unit);
          e.x += Math.abs(col.x) * hold[a]; e.y += Math.abs(col.y) * hold[a]; e.z += Math.abs(col.z) * hold[a];
        }
        ctx.enqueue({ kind: "host", capability: FLUID_VOLUME_CAPABILITY, command: "probe", payload: { id: "hold", min_m: { x: p.x - e.x, y: p.y - e.y, z: p.z - e.z }, max_m: { x: p.x + e.x, y: p.y + e.y, z: p.z + e.z } } });
        return;
      }
      const measured = (ctx.observations?.[FLUID_VOLUME_CAPABILITY] as Record<string, JsonValue> | undefined)?.hold;
      if (typeof measured === "number") {
        holdFraction = measured * 1000 / capacity_L;
        const litres = Math.min(capacity_L, Math.round(measured * 1000 / 50) * 50);
        if (litres !== reported) { reported = litres; ctx.emit("objective", { id: ctx.entity.id, label: `${name} hold`, value: litres, target: capacity_L, unit: "L", done: false }); }
      }
      clock += ctx.dt_s;
      if (ended || beaten) return;
      const sea = num(c, "waterline_m"), capsize = num(c, "capsize_deg"), up = rotate(b.transform.orientation, { x: 0, y: 1, z: 0 });
      // The other ship's strike. Both striking on one tick: the lower deck loses (then the entity id, so both hulls agree).
      for (const e of ctx.events) {
        const v = e.target.port === struckPort.id ? e.value as { entity?: unknown; at_s?: unknown; freeboard_m?: unknown } | null : null;
        if (!v || typeof v !== "object" || v.entity === ctx.entity.id || typeof v.at_s !== "number" || typeof v.freeboard_m !== "number") continue;
        const theirs = { at_s: v.at_s, freeboard_m: v.freeboard_m, entity: String(v.entity) };
        if (!struck || theirs.at_s < struck.at_s || (theirs.at_s === struck.at_s
          && (theirs.freeboard_m < struck.freeboard_m || (theirs.freeboard_m === struck.freeboard_m && theirs.entity < ctx.entity.id)))) { struck = undefined; beaten = true; return; }
      }
      const sunk = foundered(b.transform, sea, capsize);
      if (!struck) {
        logged = waterlogged(b.transform, sea, num(c, "waterlogged_m"), holdFraction) ? logged + ctx.dt_s : 0;
        const loss = sunk ? (up.y < Math.cos(capsize * Math.PI / 180) ? "capsizes" : "founders") : logged >= WATERLOGGED_S ? "waterlogged" : undefined;
        if (!loss) return;
        struck = { at_s: clock, freeboard_m: deckFreeboard(b.transform, sea), message: lossMessage(name, loss, player(ctx)) };
        ctx.emit(struckPort.id, { entity: ctx.entity.id, ...struck });
        // A ship already under (founders, capsizes) has nothing left to show: wait one tick for a tie, then end.
        if (sunk) return;
      }
      if (sunk || clock - struck.at_s >= SINK_HOLD_S) { ended = true; ctx.emit("outcome", { result: "won", message: struck.message }); }
    }, dispose() {} };
  },
};
