/**
 * Broadside's ship (lane B, docs/plans/games/PLAN.md): one free hull and three behaviors.
 *
 * - The hull is a box minus its sealed hold (BodyRecipe.cuts). Box3D owns the body, and its mass and contact are the
 *   hull's five walls (colliders), so it weighs exactly the shell (cut-mass.ts). The fluid and the renderer see the box
 *   minus its cuts, so water meets the outer skin and, once a shot opens a breach, pours through it into the hold.
 *   Nothing scripts a sink: the flood's weight reaches the hull through the pressure coupling.
 * - `broadside.helm`: the sail (furled, half, full) drives the hull along its heading with a force at the mast head,
 *   so a full sail heels it; the rudder turns it with a lift that grows with the square of the speed through the water.
 * - `broadside.cannon`: a broadside from the side facing the enemy. Each gun's shot flies through the `body-cut` host
 *   capability, which opens a local cut where it lands on a hull.
 * - `broadside.hull`: the hold's water (a `fluid-volume` probe) on the HUD, and the round's outcome when the deck goes
 *   under or the hull capsizes.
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
import { gameEditor, gameSchema, num, roundPorts, str, type SettingRule } from "../kit";

export const SHIP_KIND = "broadside.ship";
export const HELM_BEHAVIOR = "broadside.helm";
export const CANNON_BEHAVIOR = "broadside.cannon";
export const HULL_BEHAVIOR = "broadside.hull";

/** The key map (plugin configuration): steer, sail up/down, fire, per player. */
export const BROADSIDE_KEYS = {
  1: { port: "KeyA", starboard: "KeyD", hoist: "KeyW", furl: "KeyS", fire: "Space", label: "A/D steer · W/S sail · Space fire" },
  2: { port: "ArrowLeft", starboard: "ArrowRight", hoist: "ArrowUp", furl: "ArrowDown", fire: "Enter", label: "←/→ steer · ↑/↓ sail · Enter fire" },
} as const;
export type BroadsidePlayer = keyof typeof BROADSIDE_KEYS;

/**
 * The hull, body-local, x along the keel (+x the bow), y up. Walls two cells thick at h = 12.5 cm. The shell's
 * density (oak and ballast) is above water's, so a hold that floods to the sea sinks the ship; intact, the hull
 * floats with a third of its height clear (draft 0.83 of 1.25 m), and its hold (3.9 m^3) outweighs that reserve.
 */
export const HULL = {
  size_m: { x: 4, y: 1.25, z: 2 },
  wall_m: .25,
  density_kg_m3: 1100,
  mastHeight_m: 2.5,
  /** Guns along each rail, local x, on the deck. */
  guns_x_m: [-1.2, 0, 1.2],
  gunHeight_m: .15,
} as const;
export function hullHold(): SolidBoxCut {
  const { size_m: d, wall_m: w } = HULL;
  return { center_m: { x: 0, y: 0, z: 0 }, halfExtents_m: { x: d.x / 2 - w, y: d.y / 2 - w, z: d.z / 2 - w }, orientation: { w: 1, x: 0, y: 0, z: 0 } };
}
/** The shell as Box3D boxes that partition it: keel and deck slabs, then the sides and ends between them. */
export function hullWalls(): NonNullable<BodyRecipe["colliders"]> {
  const { size_m: d, wall_m: w } = HULL, inner = d.y - 2 * w;
  return [
    { id: "keel", offset_m: { x: 0, y: -(d.y - w) / 2, z: 0 }, dimensions_m: { x: d.x, y: w, z: d.z } },
    { id: "deck", offset_m: { x: 0, y: (d.y - w) / 2, z: 0 }, dimensions_m: { x: d.x, y: w, z: d.z } },
    { id: "port", offset_m: { x: 0, y: 0, z: -(d.z - w) / 2 }, dimensions_m: { x: d.x, y: inner, z: w } },
    { id: "starboard", offset_m: { x: 0, y: 0, z: (d.z - w) / 2 }, dimensions_m: { x: d.x, y: inner, z: w } },
    { id: "stern", offset_m: { x: -(d.x - w) / 2, y: 0, z: 0 }, dimensions_m: { x: w, y: inner, z: d.z - 2 * w } },
    { id: "bow", offset_m: { x: (d.x - w) / 2, y: 0, z: 0 }, dimensions_m: { x: w, y: inner, z: d.z - 2 * w } },
  ];
}

const rules: Record<string, SettingRule> = {
  player: { choices: ["1", "2"] }, name: { maxLength: 40 }, enemy: { maxLength: 80 },
  sailForce_N: { min: 0, max: 1e5 }, rudderLift_N_s2_m2: { min: 0, max: 1e5 },
  muzzle_m_s: { min: 1, max: 60 }, elevation_deg: { min: -10, max: 45 }, reload_s: { min: .2, max: 30 }, shotRadius_m: { min: .05, max: 1 },
  waterline_m: { min: -100, max: 100 }, capsize_deg: { min: 10, max: 120 },
};
const schema = gameSchema({ player: "1", name: "Jackdaw", enemy: "kestrel", sailForce_N: 2200, rudderLift_N_s2_m2: 900,
  muzzle_m_s: 14, elevation_deg: -6, reload_s: 4, shotRadius_m: .2, waterline_m: 1, capsize_deg: 75 }, rules);
const player = (ctx: BehaviorTickContext): BroadsidePlayer => (str(ctx.entity.config, "player") === "2" ? 2 : 1);
const playing = (phase: { value: string }) => phase.value === "play";

function actionsFor(p: BroadsidePlayer): ActionDefinition[] {
  const k = BROADSIDE_KEYS[p];
  return [
    { id: `p${p}-steer`, label: `Player ${p} steer`, kind: "axis1", scope: "game", bindings: [{ device: "keyboard", code: k.port, value: -1 }, { device: "keyboard", code: k.starboard, value: 1 }] },
    { id: `p${p}-sail`, label: `Player ${p} sail`, kind: "axis1", scope: "game", bindings: [{ device: "keyboard", code: k.hoist, value: 1 }, { device: "keyboard", code: k.furl, value: -1 }] },
    { id: `p${p}-fire`, label: `Player ${p} fire`, kind: "button", scope: "game", bindings: [{ device: "keyboard", code: k.fire, value: true }] },
  ];
}
const phaseInput = { ...roundPorts.phase };

export const helmBehavior: BehaviorPlugin = {
  id: HELM_BEHAVIOR, schema, editor: gameEditor("Helm", "Broadside", 0, schema, rules), requiresHost: ["box3d"],
  phases: [{ phase: "intent" }], inputs: [phaseInput], actions: [...actionsFor(1), ...actionsFor(2)],
};
export const cannonBehavior: BehaviorPlugin = {
  id: CANNON_BEHAVIOR, schema, editor: gameEditor("Cannons", "Broadside", 1, schema, rules), requiresHost: ["box3d", BODY_CUT_CAPABILITY],
  phases: [{ phase: "intent" }], inputs: [phaseInput],
};
export const hullBehavior: BehaviorPlugin = {
  id: HULL_BEHAVIOR, schema, editor: gameEditor("Hull", "Broadside", 2, schema, rules), requiresHost: ["box3d", FLUID_VOLUME_CAPABILITY],
  phases: [{ phase: "before-physics" }, { phase: "after-physics" }], outputs: [roundPorts.objective, roundPorts.outcome],
};
export const shipKind: EntityKindPlugin = {
  id: SHIP_KIND, schema, editor: gameEditor("Ship", "Broadside", 0, schema, rules),
  placement: { alignment: "upright", overlap: "reject" },
  preview: () => ({ shape: "box", dimensions_m: { ...HULL.size_m } }),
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
  for (const e of ctx.events) if (e.target.port === "phase" && typeof e.value === "string") phase.value = e.value;
};

/** Sail settings: furled, half, full (a fraction of sailForce_N). */
export const SAIL_LEVELS = [0, .5, 1] as const;

/** The helm's force and torque this tick, world frame, about the hull's centre: pure, for the tests. */
export function helmWrench(q: Quaternion, v: Vec3, sail: number, steer: number, sailForce_N: number, rudderLift: number): { force_N: Vec3; torque_N_m: Vec3 } {
  const ahead = rotate(q, { x: 1, y: 0, z: 0 }), up = rotate(q, { x: 0, y: 1, z: 0 }), side = rotate(q, { x: 0, y: 0, z: 1 });
  // The sail pulls at the mast head: forward drive, and a heel moment from the height it acts at.
  const thrust = scale(ahead, sail * sailForce_N), mast = scale(up, HULL.mastHeight_m);
  // The rudder at the stern: a side force growing as the square of the speed through the water, so a ship at rest
  // cannot turn; its moment about the centre turns the bow toward `steer` (+1 starboard).
  const u = dot(v, ahead), lift = scale(side, -steer * rudderLift * u * Math.abs(u)), stern = scale(ahead, -HULL.size_m.x / 2);
  return { force_N: add(thrust, lift), torque_N_m: add(cross(mast, thrust), cross(stern, lift)) };
}

export const helmRuntime: PhysicsBehaviorFactory = {
  type: HELM_BEHAVIOR,
  body: entity => ({ shape: { shape: "box", dimensions_m: { ...HULL.size_m } }, motion: "dynamic", density: HULL.density_kg_m3, friction: .4, restitution: .05,
    colliders: hullWalls(), cuts: [hullHold()] }),
  create: () => {
    const phase = { value: "play" };
    let sail = 0;
    return { tick: (_p, ctx) => {
      roundPhase(ctx, phase);
      const b = body(ctx); if (!b) return;
      const p = player(ctx), c = ctx.entity.config;
      if (playing(phase)) {
        if (pressedNow(ctx, `p${p}-sail`)) sail = Math.max(0, Math.min(SAIL_LEVELS.length - 1, sail + Math.sign(axis(ctx, `p${p}-sail`))));
      } else sail = 0;
      const steer = playing(phase) ? axis(ctx, `p${p}-steer`) : 0;
      const w = helmWrench(b.transform.orientation, b.linearVelocity_m_s, SAIL_LEVELS[sail]!, steer, num(c, "sailForce_N"), num(c, "rudderLift_N_s2_m2"));
      if (Math.hypot(w.force_N.x, w.force_N.y, w.force_N.z) + Math.hypot(w.torque_N_m.x, w.torque_N_m.y, w.torque_N_m.z) === 0) return;
      ctx.enqueue({ kind: "impulse", bodyId: b.bodyId, bodyGeneration: b.bodyGeneration, linear_N_s: scale(w.force_N, ctx.dt_s), angular_N_m_s: scale(w.torque_N_m, ctx.dt_s) });
    }, dispose() {} };
  },
};

/** The guns' muzzles and shot velocities for a broadside toward `target_m`, world frame: pure, for the tests. */
export function broadside(pose: { position_m: Vec3; orientation: Quaternion }, velocity_m_s: Vec3, target_m: Vec3, muzzle_m_s: number, elevation_deg: number) {
  const q = pose.orientation, side = rotate(q, { x: 0, y: 0, z: 1 }), to = { x: target_m.x - pose.position_m.x, y: 0, z: target_m.z - pose.position_m.z };
  const facing = dot(to, side) >= 0 ? 1 : -1, out = scale(side, facing), flat = Math.hypot(out.x, out.z) || 1;
  const e = elevation_deg * Math.PI / 180, dir = { x: out.x / flat * Math.cos(e), y: Math.sin(e), z: out.z / flat * Math.cos(e) };
  return HULL.guns_x_m.map(x => {
    const local = { x, y: HULL.size_m.y / 2 + HULL.gunHeight_m, z: facing * (HULL.size_m.z / 2 + .05) };
    return { origin_m: add(pose.position_m, rotate(q, local)), velocity_m_s: add(velocity_m_s, scale(dir, muzzle_m_s)) };
  });
}

export const cannonRuntime: PhysicsBehaviorFactory = {
  type: CANNON_BEHAVIOR,
  create: () => {
    const phase = { value: "play" };
    let reload = 0;
    return { tick: (_p, ctx) => {
      roundPhase(ctx, phase);
      reload = Math.max(0, reload - ctx.dt_s);
      const c = ctx.entity.config, b = body(ctx), enemy = body(ctx, str(c, "enemy"));
      if (!b || !enemy || !playing(phase) || reload > 0 || !pressedNow(ctx, `p${player(ctx)}-fire`)) return;
      reload = num(c, "reload_s");
      for (const gun of broadside(b.transform, b.linearVelocity_m_s, enemy.transform.position_m, num(c, "muzzle_m_s"), num(c, "elevation_deg")))
        ctx.enqueue({ kind: "host", capability: BODY_CUT_CAPABILITY, command: "shot", payload: { ...gun, radius_m: num(c, "shotRadius_m"), flight_s: 3, surface_y_m: num(c, "waterline_m"), exclude: ctx.entity.id } as unknown as JsonValue });
    }, dispose() {} };
  },
};

/** The deck is under when its centre is below the sea by a quarter of the hull's height; capsized past capsize_deg. */
export function foundered(pose: { position_m: Vec3; orientation: Quaternion }, waterline_m: number, capsize_deg: number): boolean {
  const up = rotate(pose.orientation, { x: 0, y: 1, z: 0 }), deck = add(pose.position_m, scale(up, HULL.size_m.y / 2));
  return deck.y < waterline_m - HULL.size_m.y / 4 || up.y < Math.cos(capsize_deg * Math.PI / 180);
}

export const hullRuntime: PhysicsBehaviorFactory = {
  type: HULL_BEHAVIOR,
  create: () => {
    let wait = 0, reported = -1, sunk = false;
    const hold = hullHold().halfExtents_m, capacity_L = Math.round(8 * hold.x * hold.y * hold.z * 1000);
    return { tick: (phase, ctx) => {
      const b = body(ctx); if (!b) return;
      const c = ctx.entity.config, name = str(c, "name");
      if (phase === "before-physics") {
        wait -= ctx.dt_s; if (wait > 0) return; wait += .25;
        // The hold's water, measured over the world box that holds the hold at this pose (a listing hull's box
        // grows; the measurement reads the hold and a sliver of the sea at its corners).
        const p = b.transform.position_m, q = b.transform.orientation, e = { x: 0, y: 0, z: 0 };
        for (const [i, a] of (["x", "y", "z"] as const).entries()) {
          const unit = { x: i === 0 ? 1 : 0, y: i === 1 ? 1 : 0, z: i === 2 ? 1 : 0 }, col = rotate(q, unit);
          e.x += Math.abs(col.x) * hold[a]; e.y += Math.abs(col.y) * hold[a]; e.z += Math.abs(col.z) * hold[a];
        }
        ctx.enqueue({ kind: "host", capability: FLUID_VOLUME_CAPABILITY, command: "probe", payload: { id: "hold", min_m: { x: p.x - e.x, y: p.y - e.y, z: p.z - e.z }, max_m: { x: p.x + e.x, y: p.y + e.y, z: p.z + e.z } } });
        return;
      }
      const measured = (ctx.observations?.[FLUID_VOLUME_CAPABILITY] as Record<string, JsonValue> | undefined)?.hold;
      if (typeof measured === "number") {
        const litres = Math.min(capacity_L, Math.round(measured * 1000 / 50) * 50);
        if (litres !== reported) { reported = litres; ctx.emit("objective", { id: ctx.entity.id, label: `${name} hold`, value: litres, target: capacity_L, unit: "L", done: false }); }
      }
      if (!sunk && foundered(b.transform, num(c, "waterline_m"), num(c, "capsize_deg"))) {
        sunk = true;
        const winner = Number(str(c, "player")) === 1 ? 2 : 1;
        ctx.emit("outcome", { result: "won", message: `${name} founders. Player ${winner} wins the broadside!` });
      }
    }, dispose() {} };
  },
};
