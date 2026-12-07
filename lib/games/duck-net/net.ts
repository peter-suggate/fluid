/**
 * The net: two wooden poles and the cloth slung between them (the scene's cloth document holds each pole's edge by
 * attachments, lib/cloth/coupling.ts). The poles are dynamic Box3D bodies; the player's hands are a bounded actuator
 * on each, so the cloth's pull (and whatever lies in it) reaches the poles through the cloth's reaction impulses, and a
 * rock duck in the net is heavier than the hands can hold up.
 *
 * - `duck.pole`: one pole, the scenes agent's net pole model (along its local x) as a sampled-volume body: the fluid,
 *   the cloth, the raster and picking read its signed distance grid, Box3D its proxy boxes. `length` and `thickness`
 *   size the editor's preview only. No logic of its own.
 * - `duck.net`: the controller (controllable, no body). The mouse ray on the water's plane sets where the net is, a
 *   held left button (or Space) dips it, a held right button (or Shift) tips it (the `tipPole` rises by `tipLift`, "right" or
 *   "left", and the other drops by `tipDrop`, so the catch rolls out over the low one) and A/D or the arrows turn it. Each tick it asks each pole for the velocity that closes on its target within `response_s`
 *   (at most `maxSpeed`), holds it up against gravity, and caps the whole impulse at `maxForce` dt: a force the
 *   cloth's reaction then opposes, never a pose written over the physics.
 * - `autopilot`: a scripted sweep for captures and probes (dip upstream, lift, carry to `homeX/homeZ`, tip), the same
 *   actuator and the same targets a player would set.
 *
 * The poles' density and the scene's gravity are the controller's settings (poleDensity, gravityY): the scene authors
 * them with the poles'. Their mass and inertia are the model's (SampledBodyGeometry.massProperties).
 *
 * The net needs the `cloth` host capability: its cloth must run coupled to the world (attachments, drag, contact).
 */
import type { BehaviorPlugin, BehaviorTickContext, BodySnapshot, EntityKindPlugin, JsonObject } from "../../interaction/contracts";
import type { PhysicsBehaviorFactory } from "../../interaction/runtime/physics";
import { sampledBodyGeometry, type SampledBodySpec } from "../../core/sampled-body";
import { sampledProxyColliders } from "./duck";
import { BOX3D_CAPABILITY, CLOTH_CAPABILITY } from "../../interaction/runtime/capabilities";
import type { Vec3 } from "../../core/model";
import { gameEditor, gameSchema, held, num, str, type SettingRule } from "../kit";

export const POLE_KIND = "duck.pole";
export const POLE_BEHAVIOR = "duck.pole";
export const NET_KIND = "duck.net";
export const NET_BEHAVIOR = "duck.net";

const poleRules: Record<string, SettingRule> = { length: { min: 0.1, max: 3 }, thickness: { min: 0.01, max: 0.2 }, density: { min: 100, max: 3000 } };
const poleSchema = gameSchema({ length: 0.652, thickness: 0.089, density: 650 }, poleRules);
/** The net pole's model (public/assets/duck-net, the scenes agent's), at its authored size: 65 cm along x, 9 cm across. */
export const NET_POLE: SampledBodySpec = { asset: "brook-net-pole", scale: 1, shell_m: 0.05 };
const POLE_PROXY_BLOCK = 4;
export const poleDimensions = (config: JsonObject): Vec3 => ({ x: num(config, "length"), y: num(config, "thickness"), z: num(config, "thickness") });

export const poleBehavior: BehaviorPlugin = {
  id: POLE_BEHAVIOR, schema: poleSchema, editor: gameEditor("Net pole", "Duck Net", 1, poleSchema, poleRules),
  provides: ["transform"], requiresHost: [BOX3D_CAPABILITY], phases: [],
};
export const poleKind: EntityKindPlugin = {
  id: POLE_KIND, schema: poleSchema, editor: gameEditor("Net pole", "Duck Net", 1, poleSchema, poleRules),
  placement: { alignment: "upright", overlap: "allow" },
  preview: config => ({ shape: "box", dimensions_m: poleDimensions(config) }),
  compose: config => [{ id: "pole", type: POLE_BEHAVIOR, version: poleSchema.version, config }],
};
export const poleRuntime: PhysicsBehaviorFactory = {
  type: POLE_BEHAVIOR,
  sampledBodies: [NET_POLE],
  body: e => ({ shape: { shape: "box", dimensions_m: poleDimensions(e.config) }, sampledVolume: NET_POLE, motion: "dynamic", density: num(e.config, "density"),
    friction: 0.5, restitution: 0, colliders: sampledProxyColliders(NET_POLE, num(e.config, "density"), POLE_PROXY_BLOCK), cuts: [] }),
  create: () => ({ tick() {}, dispose() {} }),
};

const netRules: Record<string, SettingRule> = {
  left: { maxLength: 80 }, right: { maxLength: 80 }, spread: { min: 0.05, max: 3 },
  waterY: { min: 0, max: 50 }, carryY: { min: 0, max: 50 }, dipY: { min: 0, max: 50 }, tipLift: { min: 0, max: 2 }, tipDrop: { min: 0, max: 2 }, tipPole: { choices: ["right", "left"] },
  minX: { min: -50, max: 50 }, maxX: { min: -50, max: 50 }, minZ: { min: -50, max: 50 }, maxZ: { min: -50, max: 50 },
  turnRate: { min: 0, max: 10 }, yaw: { min: -7, max: 7 }, maxSpeed: { min: 0.05, max: 10 }, response_s: { min: 0.02, max: 2 },
  maxForce: { min: 0.1, max: 1000 }, maxTorque: { min: 0.01, max: 100 },
  homeX: { min: -50, max: 50 }, homeZ: { min: -50, max: 50 }, catchX: { min: -50, max: 50 }, catchZ: { min: -50, max: 50 },
  autopilotPeriod: { min: 1, max: 120 }, poleDensity: { min: 100, max: 3000 }, gravityY: { min: -100, max: 0 },
};
const netSchema = gameSchema({ left: "pole-left", right: "pole-right", spread: 0.36, waterY: 0.3, carryY: 0.55, dipY: 0.3, tipLift: 0.3, tipDrop: 0, tipPole: "right",
  minX: -1, maxX: 1, minZ: -1, maxZ: 1, turnRate: 1.6, yaw: 0, maxSpeed: 1.6, response_s: 0.06, maxForce: 9, maxTorque: 1.5,
  autopilot: false, homeX: 0, homeZ: 0, catchX: 0, catchZ: 0, autopilotPeriod: 12, poleDensity: 650, gravityY: -9.80665 }, netRules);

export const netBehavior: BehaviorPlugin = {
  id: NET_BEHAVIOR, schema: netSchema, editor: gameEditor("Duck net", "Duck Net", 0, netSchema, netRules),
  provides: ["controllable"], requiresHost: [BOX3D_CAPABILITY, CLOTH_CAPABILITY], phases: [{ phase: "before-physics" }],
  actions: [
    // Each mouse hold has a key beside it: a trackpad holds a key more easily than a button while the pointer moves.
    { id: "dip", label: "Dip the net", kind: "button", bindings: [{ device: "pointer-button", button: 0, value: true }, { device: "keyboard", code: "Space", value: true }] },
    { id: "tip", label: "Tip the net", kind: "button", bindings: [{ device: "pointer-button", button: 2, value: true }, { device: "keyboard", code: "ShiftLeft", value: true }, { device: "keyboard", code: "ShiftRight", value: true }] },
    { id: "turnLeft", label: "Turn left", kind: "button", bindings: [{ device: "keyboard", code: "KeyA", value: true }, { device: "keyboard", code: "ArrowLeft", value: true }] },
    { id: "turnRight", label: "Turn right", kind: "button", bindings: [{ device: "keyboard", code: "KeyD", value: true }, { device: "keyboard", code: "ArrowRight", value: true }] },
  ],
};
export const netKind: EntityKindPlugin = {
  id: NET_KIND, schema: netSchema, editor: gameEditor("Duck net", "Duck Net", 0, netSchema, netRules),
  placement: { alignment: "upright", overlap: "allow" },
  preview: () => ({ shape: "sphere", radius_m: 0.05 }),
  compose: config => [{ id: "net", type: NET_BEHAVIOR, version: netSchema.version, config }],
};
export const NET_CONTROLS = "Mouse: Move the net | Click/Space: Hold to dip | Right-click/Shift: Hold to tip | A/D: Turn the net";

type Quat = { x: number; y: number; z: number; w: number };
const yawQuat = (yaw: number): Quat => ({ x: 0, y: Math.sin(yaw / 2), z: 0, w: Math.cos(yaw / 2) });
const rotate = (q: Quat, v: Vec3): Vec3 => {
  const tx = 2 * (q.y * v.z - q.z * v.y), ty = 2 * (q.z * v.x - q.x * v.z), tz = 2 * (q.x * v.y - q.y * v.x);
  return { x: v.x + q.w * tx + q.y * tz - q.z * ty, y: v.y + q.w * ty + q.z * tx - q.x * tz, z: v.z + q.w * tz + q.x * ty - q.y * tx };
};
const conj = (q: Quat): Quat => ({ x: -q.x, y: -q.y, z: -q.z, w: q.w });
const mul = (a: Quat, b: Quat): Quat => ({
  x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
  z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z });
const clampLength = (v: Vec3, max: number): Vec3 => { const l = Math.hypot(v.x, v.y, v.z); return l > max ? { x: v.x * max / l, y: v.y * max / l, z: v.z * max / l } : v; };

/** Where the net is aimed and how it is held, from the player's input (or the autopilot) this tick. */
export interface NetPose { readonly centre: Vec3; readonly yaw: number; readonly tip: boolean }

/** The scripted sweep over one `autopilotPeriod` (as eighths of 12 s): wait over the catch point, dip, lift, carry home,
 * tip, back. `t` is seconds since play began. */
export function autopilotPose(c: JsonObject, t: number): { x: number; z: number; dip: boolean; tip: boolean } {
  const phase = (t % num(c, "autopilotPeriod")) * 12 / num(c, "autopilotPeriod");
  if (phase < 1.5) return { x: num(c, "catchX"), z: num(c, "catchZ"), dip: false, tip: false };
  if (phase < 6) return { x: num(c, "catchX"), z: num(c, "catchZ"), dip: true, tip: false };
  if (phase < 9) return { x: num(c, "homeX"), z: num(c, "homeZ"), dip: false, tip: false };
  return { x: num(c, "homeX"), z: num(c, "homeZ"), dip: false, tip: true };
}

/** The impulse (and angular impulse) the hands give one pole this tick, toward its target, capped by their strength. */
export function poleImpulse(body: BodySnapshot, target: Vec3, orientation: Quat, mass: { mass_kg: number; inertiaBody_kg_m2: Vec3 }, gravity: Vec3, c: JsonObject, dt: number) {
  const m = mass.mass_kg, p = body.transform.position_m, v = body.linearVelocity_m_s, tau = num(c, "response_s");
  const want = clampLength({ x: (target.x - p.x) / tau, y: (target.y - p.y) / tau, z: (target.z - p.z) / tau }, num(c, "maxSpeed"));
  // Close the velocity gap and hold the pole up: one impulse, within what the hands can give in dt.
  const linear = clampLength({ x: m * (want.x - v.x - gravity.x * dt), y: m * (want.y - v.y - gravity.y * dt), z: m * (want.z - v.z - gravity.z * dt) }, num(c, "maxForce") * dt);
  // The rotation that takes the pole to its target orientation, as a rotation vector, closed over the same time.
  let e = mul(orientation, conj(body.transform.orientation));
  if (e.w < 0) e = { x: -e.x, y: -e.y, z: -e.z, w: -e.w };
  const s = Math.hypot(e.x, e.y, e.z), angle = 2 * Math.atan2(s, e.w), k = s > 1e-9 ? angle / s / tau : 0;
  const w = body.angularVelocity_rad_s, dw = { x: e.x * k - w.x, y: e.y * k - w.y, z: e.z * k - w.z };
  // The pole's inertia in the world: R diag(I) R^T dw.
  const q = body.transform.orientation as Quat, local = rotate(conj(q), dw);
  const I = mass.inertiaBody_kg_m2;
  const angular = clampLength(rotate(q, { x: I.x * local.x, y: I.y * local.y, z: I.z * local.z }), num(c, "maxTorque") * dt);
  return { linear, angular };
}

export const netRuntime: PhysicsBehaviorFactory = { type: NET_BEHAVIOR, create: () => {
  let aim: { x: number; z: number } | undefined, yaw: number | undefined, t = 0;
  return { tick: (_phase, ctx: BehaviorTickContext) => {
    const c = ctx.behavior.config, dt = ctx.dt_s;
    t += dt; yaw ??= num(c, "yaw");
    const bodies = [str(c, "left"), str(c, "right")].map(id => ctx.snapshot.bodies.find(b => b.entityId === id));
    if (bodies.some(b => !b)) throw new Error(`Duck net: poles '${str(c, "left")}' and '${str(c, "right")}' must both be bodies of the world`);
    let dip: boolean, tip: boolean;
    if (c.autopilot === true) {
      const a = autopilotPose(c, t); aim = { x: a.x, z: a.z }; dip = a.dip; tip = a.tip;
    } else {
      // The mouse ray on the water's plane.
      const r = ctx.pointer;
      if (r && Math.abs(r.direction.y) > 1e-6) {
        const s = (num(c, "waterY") - r.origin_m.y) / r.direction.y;
        if (s > 0) aim = { x: r.origin_m.x + r.direction.x * s, z: r.origin_m.z + r.direction.z * s };
      }
      dip = held(ctx, "dip"); tip = held(ctx, "tip");
      yaw += ((held(ctx, "turnLeft") ? 1 : 0) - (held(ctx, "turnRight") ? 1 : 0)) * num(c, "turnRate") * dt;
    }
    const mid = bodies.map(b => b!.transform.position_m);
    aim ??= { x: (mid[0]!.x + mid[1]!.x) / 2, z: (mid[0]!.z + mid[1]!.z) / 2 };
    const centre = { x: Math.min(num(c, "maxX"), Math.max(num(c, "minX"), aim.x)), y: dip ? num(c, "dipY") : num(c, "carryY"), z: Math.min(num(c, "maxZ"), Math.max(num(c, "minZ"), aim.z)) };
    const q = yawQuat(yaw), across = rotate(q, { x: 0, y: 0, z: num(c, "spread") / 2 });
    const raised = str(c, "tipPole") === "left" ? 0 : 1;
    const gravity = { x: 0, y: num(c, "gravityY"), z: 0 }, mass = sampledBodyGeometry(NET_POLE).massProperties(num(c, "poleDensity"));
    bodies.forEach((body, side) => {
      const sign = side ? 1 : -1, target = { x: centre.x + sign * across.x, y: centre.y + (tip ? (side === raised ? num(c, "tipLift") : -num(c, "tipDrop")) : 0), z: centre.z + sign * across.z };
      const { linear, angular } = poleImpulse(body!, target, q, mass, gravity, c, dt);
      ctx.enqueue({ kind: "impulse", bodyId: body!.bodyId, bodyGeneration: body!.bodyGeneration, linear_N_s: linear, angular_N_m_s: angular });
    });
  }, dispose() {} };
} };
