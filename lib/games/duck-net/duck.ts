/**
 * The ducks and where they end up.
 *
 * - `duck.duck`: a free floating body, the scenes agent's rubber duck (or stone duck) model as a sampled-volume body
 *   (lib/core/sampled-body.ts): the fluid, the net, the raster and picking all read its signed distance grid, and Box3D
 *   holds it by the grid's proxy boxes. Its mass is `density` times the model's enclosed volume (a hollow rubber duck's
 *   mean density; solid stone for a rock duck). A rubber duck is light and rides high; a rock duck (`rock: true`) is
 *   denser than water, sinks, and weighs the net down. `length`, `height` and `width` size the editor's preview only.
 *   Released ducks: with `release_s` > 0 the duck waits where it is placed (at rest on the bank) and, on the first
 *   tick at or after `release_s`, is tossed: one impulse m (toss - v) gives it the velocity (`tossX`, `tossY`,
 *   `tossZ`) that the level computed to land it at the spring (scene.ts). m is the body's own mass, its proxy boxes'
 *   (as Box3D holds it). `release_s` 0: in play from the start, no toss.
 * - `duck.basket`: the woven basket on the bank, the scenes agent's model as a sampled-volume body that Box3D holds in
 *   place (kinematic, at rest: the GPU scene draws sampled bodies only on the moving-body path). It is not also
 *   scenery: look.ts leaves it out. The fluid, the net, Box3D (its proxy boxes), the raster, picking and cuts all
 *   read the one body. Each duck whose centre comes into its bowl (`width` x `depth` about the bowl's axis at
 *   `axisX`, `axisZ`, between `floor` and `rim`, in the basket's frame) scores once (`points`, or `rockPoints` for a
 *   rock duck) and counts toward the "Ducks landed" objective; a duck that falls out again keeps its score.
 * - `duck.falls`: a sensor below the waterfall: each duck that reaches it is lost (the "Ducks lost" meter), and losing
 *   `maxLost` ends the round.
 *
 * A duck's kind is its entity's: the basket and the falls know rock ducks by the ids the scene gives them (`rockPrefix`).
 */
import type { BehaviorPlugin, EntityKindPlugin, JsonObject } from "../../interaction/contracts";
import type { BodyRecipe, PhysicsBehaviorFactory } from "../../interaction/runtime/physics";
import { BOX3D_CAPABILITY } from "../../interaction/runtime/capabilities";
import { sampledBodyGeometry, type SampledBodySpec } from "../../core/sampled-body";
import { quaternionInverseRotate } from "../../core/rigid-body";
import type { Vec3 } from "../../core/model";
import { gameEditor, gameSchema, num, roundPorts, str, type SettingRule } from "../kit";

export const DUCK_KIND = "duck.duck";
export const DUCK_BEHAVIOR = "duck.duck";
export const BASKET_KIND = "duck.basket";
export const BASKET_BEHAVIOR = "duck.basket";
export const FALLS_KIND = "duck.falls";
export const FALLS_BEHAVIOR = "duck.falls";

const duckRules: Record<string, SettingRule> = { length: { min: 0.01, max: 1 }, height: { min: 0.01, max: 1 }, width: { min: 0.01, max: 1 }, density: { min: 20, max: 5000 },
  release_s: { min: 0, max: 3600 }, tossX: { min: -20, max: 20 }, tossY: { min: -20, max: 20 }, tossZ: { min: -20, max: 20 } };
const duckSchema = gameSchema({ length: 0.09, height: 0.07, width: 0.075, density: 160, rock: false, release_s: 0, tossX: 0, tossY: 0, tossZ: 0 }, duckRules);
export const duckDimensions = (config: JsonObject) => ({ x: num(config, "length"), y: num(config, "height"), z: num(config, "width") });

export const duckBehavior: BehaviorPlugin = {
  id: DUCK_BEHAVIOR, schema: duckSchema, editor: gameEditor("Duck", "Duck Net", 2, duckSchema, duckRules),
  provides: ["transform"], requiresHost: [BOX3D_CAPABILITY], phases: [{ phase: "before-physics" }],
};
export const duckKind: EntityKindPlugin = {
  id: DUCK_KIND, schema: duckSchema, editor: gameEditor("Duck", "Duck Net", 2, duckSchema, duckRules),
  placement: { alignment: "surface", overlap: "reject" },
  preview: config => ({ shape: "box", dimensions_m: duckDimensions(config) }),
  compose: config => [{ id: "duck", type: DUCK_BEHAVIOR, version: duckSchema.version, config }],
};
/** The ducks' models (public/assets/duck-net, the scenes agent's): one shape, rubber and stone finishes, at their
 * authored size (11.4 x 9.2 x 10.4 cm). The grid's cell is shell / 4 at most (about 3 mm here). */
export const RUBBER_DUCK: SampledBodySpec = { asset: "brook-rubber-duck", scale: 1, shell_m: 0.05 };
export const STONE_DUCK: SampledBodySpec = { asset: "brook-stone-duck", scale: 1, shell_m: 0.05 };
/** Proxy boxes per side of Box3D's blocks (SampledBodyGeometry.proxyBoxes), in grid cells. */
const DUCK_PROXY_BLOCK = 4;
export const duckSpec = (config: JsonObject): SampledBodySpec => config.rock === true ? STONE_DUCK : RUBBER_DUCK;

/** Box3D's proxy for a sampled model at `density` (its geometry must be loaded: the runtimes' `sampledBodies`). */
export function sampledProxyColliders(spec: SampledBodySpec, density: number, block: number): NonNullable<BodyRecipe["colliders"]> {
  return sampledBodyGeometry(spec).proxyBoxes(density, block).map((box, i) => ({
    id: `proxy-${i}`, offset_m: { ...box.center_m }, density_kg_m3: box.density_kg_m3,
    dimensions_m: { x: 2 * box.halfExtents_m.x, y: 2 * box.halfExtents_m.y, z: 2 * box.halfExtents_m.z } }));
}

/** A duck's mass as Box3D holds it: its proxy boxes' density times volume. */
export function duckMass(config: JsonObject): number {
  return sampledProxyColliders(duckSpec(config), num(config, "density"), DUCK_PROXY_BLOCK)
    .reduce((m, b) => m + (b.density_kg_m3 ?? num(config, "density")) * b.dimensions_m.x * b.dimensions_m.y * b.dimensions_m.z, 0);
}

export const duckRuntime: PhysicsBehaviorFactory = {
  type: DUCK_BEHAVIOR,
  sampledBodies: [RUBBER_DUCK, STONE_DUCK],
  body: e => {
    const spec = duckSpec(e.config), density = num(e.config, "density");
    return { shape: { shape: "box", dimensions_m: duckDimensions(e.config) }, sampledVolume: spec, motion: "dynamic", density,
      friction: 0.6, restitution: 0.2, colliders: sampledProxyColliders(spec, density, DUCK_PROXY_BLOCK), cuts: [] };
  },
  create: entity => {
    let released = false;
    return { tick: (_phase, ctx) => {
      const c = ctx.behavior.config, at = num(c, "release_s");
      if (released || at <= 0 || ctx.snapshot.time_s + 1e-9 < at) return;
      released = true;
      const body = ctx.snapshot.bodies.find(b => b.entityId === entity.id);
      if (!body) throw new Error(`Duck '${entity.id}' is released at ${at} s but has no body`);
      const m = duckMass(c), v = body.linearVelocity_m_s;
      ctx.enqueue({ kind: "impulse", bodyId: body.bodyId, bodyGeneration: body.bodyGeneration,
        linear_N_s: { x: m * (num(c, "tossX") - v.x), y: m * (num(c, "tossY") - v.y), z: m * (num(c, "tossZ") - v.z) }, angular_N_m_s: { x: 0, y: 0, z: 0 } });
    }, dispose() {} };
  },
};

const zoneRules: Record<string, SettingRule> = {
  width: { min: 0.05, max: 20 }, height: { min: 0.05, max: 20 }, depth: { min: 0.05, max: 20 },
  points: { min: -1e4, max: 1e4 }, rockPoints: { min: -1e4, max: 1e4 }, target: { min: 0, max: 1000 }, maxLost: { min: 0, max: 1000 },
  visitorPrefix: { maxLength: 40 }, rockPrefix: { maxLength: 40 }, label: { maxLength: 60 },
};
/** The woven basket's model (public/assets/duck-net, the scenes agent's), at its authored size (51 cm across). */
export const RACE_BASKET: SampledBodySpec = { asset: "brook-race-basket", scale: 1, shell_m: 0.05 };
const BASKET_PROXY_BLOCK = 4;
const basketRules: Record<string, SettingRule> = { ...zoneRules, axisX: { min: -1, max: 1 }, axisZ: { min: -1, max: 1 }, floor: { min: -1, max: 1 }, rim: { min: -1, max: 1 },
  density: { min: 100, max: 3000 } };
/** The bowl, measured on the model (basketBowlFit, which the body checks): its floor's top at -0.09 m, its rim at
 * about 0.10 m, its walls' inner faces 0.158 m (x) and 0.164 m (z) out from the axis at (0, 0). The model's bounds are
 * centred off the axis (0.015, 0.018): the handle leans over the bowl toward -z. The bank fills it up to about 0
 * where it stands. */
const basketSchema = gameSchema({ label: "Ducks landed", width: 0.26, depth: 0.26, axisX: 0, axisZ: 0, floor: -0.09, rim: 0.11, density: 500,
  points: 10, rockPoints: -5, target: 5, visitorPrefix: "duck", rockPrefix: "rock" }, basketRules);
const bowlBox = (config: JsonObject) => ({ x: num(config, "width"), y: num(config, "rim") - num(config, "floor"), z: num(config, "depth") });
/** Whether a body-frame point lies in the basket's bowl. */
export function inBasketBowl(config: JsonObject, local: Vec3): boolean {
  return Math.abs(local.x - num(config, "axisX")) < num(config, "width") / 2 && Math.abs(local.z - num(config, "axisZ")) < num(config, "depth") / 2
    && local.y > num(config, "floor") && local.y < num(config, "rim");
}
/** How far the model's bowl may sit from the entity's: the floor's top and the rim within `level_m` of `floor` and
 * `rim`; each wall's inner face between `faceIn_m` inside and `faceOut_m` outside the bowl box's side (a duck's centre
 * stays a duck's half-width off the wall, so the box may stop short of it, but must never run past it, where a duck
 * outside the basket would count); at most `solid` of the bowl's interior solid. `clearance_m`: the height over the rim
 * the net's pole needs free above the bowl's footprint to tip a catch in. */
export const BASKET_FIT = { level_m: 0.025, faceIn_m: 0.02, faceOut_m: 0.05, solid: 0.02, clearance_m: 0.06 };
export interface BasketBowlFit {
  /** The model's bowl, measured in the basket's frame: the floor's top and the rim (medians), and each wall's inner face
   * as its distance out from the bowl box's side (-x, +x, -z, +z; negative: the wall stands inside the box). */
  floor_m: number; rim_m: number; faces_m: [number, number, number, number];
  /** The solid fraction of the bowl's interior, and the highest solid over its footprint more than `clearance_m`
   * above the rim (null when it is clear). */
  solidInside: number; overBowl_m: number | null;
  /** Where the model and the entity's bowl disagree past BASKET_FIT (empty: they agree). */
  problems: string[];
}
const STEP_M = 0.004;
const median = (v: number[]) => { const s = [...v].sort((a, b) => a - b); return s.length ? s[s.length >> 1]! : NaN; };
/**
 * Measures `geometry`'s bowl against the entity's (`config`): the floor's top and the rim by scanning down columns,
 * the walls by scanning out from the axis at mid-height, the interior and the space over the bowl by sampling. The
 * basket's body fails to build when they disagree (basketRuntime.body), so neither side can drift alone. The space
 * over the bowl (a handle the net cannot pass) is measured but not a fit problem: it is the scene's reachability.
 */
export function basketBowlFit(config: JsonObject, geometry = sampledBodyGeometry(RACE_BASKET)): BasketBowlFit {
  const ax = num(config, "axisX"), az = num(config, "axisZ"), hx = num(config, "width") / 2, hz = num(config, "depth") / 2;
  const floor = num(config, "floor"), rim = num(config, "rim"), top = geometry.bounds.max.y + geometry.cell_m;
  const solid = (x: number, y: number, z: number) => geometry.distance({ x, y, z }) < 0;
  /** The first solid scanning down from `from` to `to` (NaN: none). */
  const down = (x: number, z: number, from: number, to: number) => { for (let y = from; y >= to; y -= STEP_M) if (solid(x, y, z)) return y; return NaN; };
  const grid = (inset: number, n: number) => {
    const out: [number, number][] = [];
    for (let i = 0; i < n; i++) for (let k = 0; k < n; k++) out.push([ax - hx + inset + (2 * (hx - inset) * (i + 0.5)) / n, az - hz + inset + (2 * (hz - inset) * (k + 0.5)) / n]);
    return out;
  };
  // The floor: down the inner columns from just under the rim (a handle above it cannot hide the floor).
  const floorTop = median(grid(0.03, 8).map(([x, z]) => down(x, z, rim - 0.01, floor - 0.2)).filter(Number.isFinite));
  // The walls: out from the axis at the bowl's mid-height, across each side's middle half.
  const midY = (Math.max(floor, floorTop) + rim) / 2, faces: [number, number, number, number] = [NaN, NaN, NaN, NaN], rims: number[] = [];
  const sides = [{ u: { x: -1, z: 0 }, h: hx, t: hz }, { u: { x: 1, z: 0 }, h: hx, t: hz }, { u: { x: 0, z: -1 }, h: hz, t: hx }, { u: { x: 0, z: 1 }, h: hz, t: hx }];
  sides.forEach(({ u, h, t }, s) => {
    const offsets: number[] = [];
    for (let j = -2; j <= 2; j++) {
      const v = (j / 4) * t, px = (r: number) => ax + u.x * r + (u.z !== 0 ? v : 0), pz = (r: number) => az + u.z * r + (u.x !== 0 ? v : 0);
      for (let r = 0; r <= h + 0.15; r += STEP_M / 2) if (solid(px(r), midY, pz(r))) {
        offsets.push(r - h);
        // The rim: the wall's top, down from well over the configured rim, just into the wall.
        const y = down(px(r + 0.01), pz(r + 0.01), rim + 0.1, midY);
        if (Number.isFinite(y)) rims.push(y);
        break;
      }
    }
    faces[s] = median(offsets);
  });
  const rimTop = median(rims);
  // The interior: inside the box, off its walls, floor and rim.
  let inside = 0, n = 0;
  for (const [x, z] of grid(0.02, 10)) for (let y = floor + 0.02; y <= rim - 0.01; y += 0.02) { n++; if (solid(x, y, z)) inside++; }
  // Over the bowl: the highest solid over the box's footprint above rim + clearance.
  let over: number | null = null;
  for (const [x, z] of grid(0.005, 24)) { const y = down(x, z, top, rim + BASKET_FIT.clearance_m); if (Number.isFinite(y) && (over === null || y > over)) over = y; }
  const problems: string[] = [];
  const at = (v: number) => v.toFixed(3);
  if (!Number.isFinite(floorTop)) problems.push(`no floor under the bowl down to ${at(floor - 0.2)} m`);
  else if (Math.abs(floorTop - floor) > BASKET_FIT.level_m) problems.push(`the model's floor top is at ${at(floorTop)} m, the bowl's floor at ${at(floor)} m`);
  if (!Number.isFinite(rimTop)) problems.push("no rim found on the bowl's walls");
  else if (Math.abs(rimTop - rim) > BASKET_FIT.level_m) problems.push(`the model's rim is at ${at(rimTop)} m, the bowl's at ${at(rim)} m`);
  ["-x", "+x", "-z", "+z"].forEach((name, s) => {
    const f = faces[s]!;
    if (!Number.isFinite(f)) problems.push(`no wall on the bowl's ${name} side within 0.15 m of the box`);
    else if (f < -BASKET_FIT.faceIn_m || f > BASKET_FIT.faceOut_m) problems.push(`the model's ${name} wall is ${at(f)} m out from the bowl box's side`);
  });
  if (inside / n > BASKET_FIT.solid) problems.push(`${inside} of ${n} samples inside the bowl are solid`);
  return { floor_m: floorTop, rim_m: rimTop, faces_m: faces, solidInside: inside / n, overBowl_m: over, problems };
}
const fitChecked = new Map<string, string[]>();
/** Fails explicitly when the basket model and the entity's bowl disagree (memoised per model and bowl). */
export function assertBasketBowlFits(config: JsonObject): void {
  const key = JSON.stringify([RACE_BASKET, ...["axisX", "axisZ", "width", "depth", "floor", "rim"].map(k => num(config, k))]);
  let problems = fitChecked.get(key);
  if (!problems) { problems = basketBowlFit(config).problems; fitChecked.set(key, problems); }
  if (problems.length) throw new Error(`duck.basket: the ${RACE_BASKET.asset} model and the entity's scoring bowl disagree: ${problems.join("; ")}`);
}
const fallsSchema = gameSchema({ label: "Ducks lost", width: 0.5, height: 0.4, depth: 0.5, maxLost: 5, visitorPrefix: "duck", rockPrefix: "rock" }, zoneRules);
const zoneBox = (config: JsonObject) => ({ x: num(config, "width"), y: num(config, "height"), z: num(config, "depth") });
const isDuck = (config: JsonObject, id: string) => id.startsWith(str(config, "visitorPrefix")) || id.startsWith(str(config, "rockPrefix"));

export const basketBehavior: BehaviorPlugin = {
  id: BASKET_BEHAVIOR, schema: basketSchema, editor: gameEditor("Duck basket", "Duck Net", 3, basketSchema, basketRules),
  provides: ["transform"], requiresHost: [BOX3D_CAPABILITY], phases: [{ phase: "after-physics" }],
  outputs: [roundPorts.score, roundPorts.objective],
};
export const basketKind: EntityKindPlugin = {
  id: BASKET_KIND, schema: basketSchema, editor: gameEditor("Duck basket", "Duck Net", 3, basketSchema, basketRules),
  placement: { alignment: "upright", overlap: "allow" },
  preview: config => ({ shape: "box", dimensions_m: bowlBox(config) }),
  compose: config => [{ id: "basket", type: BASKET_BEHAVIOR, version: basketSchema.version, config }],
};
export const basketRuntime: PhysicsBehaviorFactory = {
  type: BASKET_BEHAVIOR,
  sampledBodies: [RACE_BASKET],
  body: e => {
    assertBasketBowlFits(e.config);
    return { shape: { shape: "box", dimensions_m: bowlBox(e.config) }, sampledVolume: RACE_BASKET, motion: "kinematic", density: num(e.config, "density"),
      friction: 0.6, restitution: 0.1, colliders: sampledProxyColliders(RACE_BASKET, num(e.config, "density"), BASKET_PROXY_BLOCK), cuts: [] };
  },
  create: entity => {
    const landed = new Set<string>();
    let announced = false;
    return { tick: (_phase, ctx) => {
      const c = ctx.behavior.config, objective = () => ({ id: entity.id, label: str(c, "label"), value: [...landed].filter(id => !id.startsWith(str(c, "rockPrefix"))).length, target: num(c, "target") });
      if (!announced) { announced = true; ctx.emit("objective", objective()); }
      let changed = false;
      const self = ctx.snapshot.bodies.find(b => b.entityId === entity.id)?.transform ?? entity.transform, o = self.position_m;
      for (const b of ctx.snapshot.bodies) {
        if (landed.has(b.entityId) || !isDuck(c, b.entityId)) continue;
        const p = b.transform.position_m;
        if (!inBasketBowl(c, quaternionInverseRotate(self.orientation, { x: p.x - o.x, y: p.y - o.y, z: p.z - o.z }))) continue;
        landed.add(b.entityId); changed = true;
        ctx.emit("score", b.entityId.startsWith(str(c, "rockPrefix")) ? num(c, "rockPoints") : num(c, "points"));
      }
      if (changed) ctx.emit("objective", objective());
    }, dispose() { landed.clear(); } };
  },
};

export const fallsBehavior: BehaviorPlugin = {
  id: FALLS_BEHAVIOR, schema: fallsSchema, editor: gameEditor("Waterfall drop", "Duck Net", 4, fallsSchema, zoneRules),
  provides: ["transform"], requiresHost: [BOX3D_CAPABILITY], phases: [{ phase: "after-physics" }],
  outputs: [roundPorts.objective, roundPorts.outcome],
};
export const fallsKind: EntityKindPlugin = {
  id: FALLS_KIND, schema: fallsSchema, editor: gameEditor("Waterfall drop", "Duck Net", 4, fallsSchema, zoneRules),
  placement: { alignment: "upright", overlap: "allow" },
  preview: config => ({ shape: "box", dimensions_m: zoneBox(config) }),
  compose: config => [{ id: "falls", type: FALLS_BEHAVIOR, version: fallsSchema.version, config }],
};
export const fallsRuntime: PhysicsBehaviorFactory = {
  type: FALLS_BEHAVIOR,
  body: e => ({ shape: { shape: "box", dimensions_m: zoneBox(e.config) }, motion: "static", sensor: true, density: 1000, friction: 0 }),
  create: entity => {
    const lost = new Set<string>();
    let announced = false, over = false;
    return { tick: (_phase, ctx) => {
      const c = ctx.behavior.config, max = num(c, "maxLost");
      // A meter that fills as ducks are lost: never "done", so it never wins an objectives round.
      const meter = () => ({ id: entity.id, label: str(c, "label"), value: [...lost].filter(id => !id.startsWith(str(c, "rockPrefix"))).length, target: max, done: false });
      if (!announced) { announced = true; ctx.emit("objective", meter()); }
      let changed = false;
      for (const s of ctx.sensors ?? []) {
        if (s.sensorEntityId !== entity.id || !s.entered || lost.has(s.visitorEntityId) || !isDuck(c, s.visitorEntityId)) continue;
        lost.add(s.visitorEntityId); changed = true;
      }
      if (!changed) return;
      const m = meter();
      ctx.emit("objective", m);
      if (!over && max > 0 && m.value >= max) { over = true; ctx.emit("outcome", { result: "lost", message: "Too many ducks went over the falls." }); }
    }, dispose() { lost.clear(); } };
  },
};
