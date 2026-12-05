/**
 * The dam's leaks: on a schedule that quickens, a leak opens at a seeded random spot in the authored leak band, a
 * square tunnel through the dam cleared by a local solid edit (the `solid-edit` host capability's box). The water
 * finds it by itself. A leak is sealed when the keeper's patch (its `patch` input: a filled sphere) encloses the
 * tunnel's whole cross-section somewhere along it, or when a sandbag (its oriented box, not its loose bounds) rests
 * against either face over the whole mouth. Each seal scores; the objective counts the leaks sealed of those opened.
 * No leak opens in the round's last RIVER_CALMS_S seconds.
 */
import type { BehaviorPlugin, BodySnapshot, EntityKindPlugin, JsonObject, JsonValue } from "../../interaction/contracts";
import type { PhysicsBehaviorFactory } from "../../interaction/runtime/physics";
import { SOLID_EDIT_CAPABILITY } from "../../interaction/runtime/capabilities";
import type { Quaternion as Quat, Vec3 } from "../../core/model";
import { gameEditor, gameSchema, num, roundPorts, str, type SettingRule } from "../kit";

export const LEAKS_KIND = "dam.leaks";
export const LEAKS_BEHAVIOR = "dam.leaks";
export const PATCH_REPRESENTATION = "dam.patch";
/**
 * The river calms before the round ends: no new leak opens in its last 10 s. This is a fairness rule, not a
 * difficulty knob. A leak opened at the round's highest head a few seconds before the end floods the village faster
 * than any keeper can walk to it (the scripted keeper's run: 90 L in 5 s against the village's 10 L), so it would
 * decide the round by its timing alone. The round's intro promises the same: "Keep the village dry until the river
 * calms."
 */
export const RIVER_CALMS_S = 10;
const rules: Record<string, SettingRule> = {
  xMin: { min: -50, max: 50 }, xMax: { min: -50, max: 50 }, yMin: { min: 0, max: 50 }, yMax: { min: 0, max: 50 },
  zMin: { min: -50, max: 50 }, zMax: { min: -50, max: 50 }, size: { min: 0.02, max: 1 }, cell: { min: 0.005, max: 1 },
  firstS: { min: 0, max: 600 }, intervalS: { min: 0.5, max: 600 }, intervalScale: { min: 0.1, max: 1 }, minIntervalS: { min: 0.5, max: 600 },
  maxOpen: { min: 1, max: 32 }, durationS: { min: 1, max: 3600 }, seed: { min: 0, max: 2 ** 31 }, points: { min: 0, max: 1e5 }, restSpeed: { min: 0, max: 10 },
  bags: { maxLength: 400 }, bagLength: { min: 0.01, max: 1 }, bagHeight: { min: 0.01, max: 1 }, bagWidth: { min: 0.01, max: 1 },
  avoidZ: { maxLength: 400 }, label: { maxLength: 60 },
};
const schema = gameSchema({ label: "Leaks sealed", xMin: -0.6, xMax: -0.35, yMin: 0.35, yMax: 0.65, zMin: -0.75, zMax: 0.75, size: 0.1, cell: 0.05,
  firstS: 6, intervalS: 14, intervalScale: 0.85, minIntervalS: 5, maxOpen: 4, durationS: 120, seed: 1, points: 25, restSpeed: 0.3, bags: "", bagLength: 0.14, bagHeight: 0.08, bagWidth: 0.11, avoidZ: "" }, rules);
const patchPort = { id: "patch", representation: PATCH_REPRESENTATION, lifetime: "frame" as const };
const leakPort = { id: "leak", representation: "dam.leak", lifetime: "frame" as const };

export const leaksBehavior: BehaviorPlugin = {
  id: LEAKS_BEHAVIOR, schema, editor: gameEditor("Dam leaks", "Dam Keeper", 1, schema, rules),
  requiresHost: [SOLID_EDIT_CAPABILITY], phases: [{ phase: "before-physics" }],
  inputs: [roundPorts.phase, patchPort], outputs: [roundPorts.score, roundPorts.objective, leakPort],
};
export const leaksKind: EntityKindPlugin = {
  id: LEAKS_KIND, schema, editor: gameEditor("Dam leaks", "Dam Keeper", 1, schema, rules),
  placement: { alignment: "upright", overlap: "allow" },
  preview: () => ({ shape: "box", dimensions_m: { x: 0.2, y: 0.2, z: 0.2 } }),
  compose: config => [{ id: "leaks", type: LEAKS_BEHAVIOR, version: schema.version, config }],
};

/** A leak: a tunnel along x through the dam, its square cross-section [y, y + size] x [z, z + size]. */
export interface Leak { readonly id: number; readonly y: number; readonly z: number; sealed: boolean }

/** mulberry32: a small seeded generator, so a round's leaks are the same every play of the same seed. */
export function seeded(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** The candidate spots: lattice-aligned squares in the band, clear of the avoided z spans (the buttresses). */
export function leakSpots(c: JsonObject): { y: number; z: number }[] {
  const size = num(c, "size"), cell = num(c, "cell"), spots: { y: number; z: number }[] = [];
  const avoid = str(c, "avoidZ").split(";").filter(Boolean).map(span => span.split(",").map(Number) as [number, number]);
  const snap = (v: number) => Math.round(v / cell) * cell;
  for (let y = snap(num(c, "yMin")); y + size <= num(c, "yMax") + 1e-9; y = snap(y + size))
    for (let z = snap(num(c, "zMin")); z + size <= num(c, "zMax") + 1e-9; z = snap(z + size))
      if (!avoid.some(([a, b]) => z + size > a && z < b)) spots.push({ y: Number(y.toFixed(6)), z: Number(z.toFixed(6)) });
  if (spots.length === 0) throw new Error("Dam leaks: the leak band holds no spot");
  return spots;
}

/** Whether a filled sphere encloses the leak's whole cross-section at some x along the tunnel (it seals it). */
export function patchSeals(leak: Leak, c: JsonObject, centre: Vec3, radius: number): boolean {
  const half = num(c, "size") / 2, cy = leak.y + half, cz = leak.z + half;
  const dx = Math.max(num(c, "xMin") - centre.x, 0, centre.x - num(c, "xMax"));
  const reach = radius ** 2 - dx ** 2;
  if (reach <= 0) return false;
  // The farthest corner of the square from the sphere's axis-line footprint must lie inside the slice's circle.
  const fy = Math.abs(centre.y - cy) + half, fz = Math.abs(centre.z - cz) + half;
  return fy * fy + fz * fz <= reach;
}

const rotate = (q: Quat, v: Vec3): Vec3 => {
  const tx = 2 * (q.y * v.z - q.z * v.y), ty = 2 * (q.z * v.x - q.x * v.z), tz = 2 * (q.x * v.y - q.y * v.x);
  return { x: v.x + q.w * tx + (q.y * tz - q.z * ty), y: v.y + q.w * ty + (q.z * tx - q.x * tz), z: v.z + q.w * tz + (q.x * ty - q.y * tx) };
};
/** Whether a sandbag at rest covers either mouth of the leak: the four corners of the mouth's square, a centimetre and a
 * half out from that face, all lie inside the bag's oriented box (half a centimetre of give). */
export function bodyCovers(leak: Leak, c: JsonObject, body: BodySnapshot): boolean {
  const s = num(c, "size"), v = body.linearVelocity_m_s, out = 0.015, give = 0.005;
  if (Math.hypot(v.x, v.y, v.z) > num(c, "restSpeed")) return false;
  const q = body.transform.orientation, p = body.transform.position_m;
  const half = [num(c, "bagLength") / 2, num(c, "bagHeight") / 2, num(c, "bagWidth") / 2];
  const axes = [rotate(q, { x: 1, y: 0, z: 0 }), rotate(q, { x: 0, y: 1, z: 0 }), rotate(q, { x: 0, y: 0, z: 1 })];
  const inside = (x: number, y: number, z: number) => axes.every((a, i) => Math.abs((x - p.x) * a.x + (y - p.y) * a.y + (z - p.z) * a.z) <= half[i]! + give);
  const covers = (x: number) => [[0, 0], [0, s], [s, 0], [s, s]].every(([dy, dz]) => inside(x, leak.y + dy!, leak.z + dz!));
  return covers(num(c, "xMin") - out) || covers(num(c, "xMax") + out);
}

const isPatch = (v: JsonValue): v is { x: number; y: number; z: number; radius: number } & JsonObject =>
  Boolean(v) && typeof v === "object" && !Array.isArray(v) && ["x", "y", "z", "radius"].every(k => typeof (v as JsonObject)[k] === "number");

export const leaksRuntime: PhysicsBehaviorFactory = { type: LEAKS_BEHAVIOR, create: (_entity, behavior) => {
  const c = behavior.config, spots = leakSpots(c), random = seeded(num(c, "seed")), leaks: Leak[] = [], bags = str(c, "bags").split(",").filter(Boolean);
  let phase: JsonValue = "play", t = 0, next = num(c, "firstS"), interval = num(c, "intervalS"), sealed = 0, reported = "";
  return { tick: (_phase, ctx) => {
    const patches: { x: number; y: number; z: number; radius: number }[] = [];
    for (const event of ctx.events) {
      if (event.target.port === roundPorts.phase.id) phase = event.value;
      else if (event.target.port === patchPort.id && isPatch(event.value)) patches.push(event.value);
    }
    const seal = (leak: Leak) => { leak.sealed = true; sealed++; if (phase === "play") ctx.emit("score", num(c, "points")); };
    for (const leak of leaks) if (!leak.sealed) {
      if (patches.some(p => patchSeals(leak, c, p, p.radius))) seal(leak);
      else if (ctx.snapshot.bodies.some(b => bags.includes(b.entityId) && bodyCovers(leak, c, b))) seal(leak);
    }
    if (phase === "play") {
      t += ctx.dt_s;
      const open = leaks.filter(l => !l.sealed);
      if (t >= next && open.length < num(c, "maxOpen") && t <= num(c, "durationS") - RIVER_CALMS_S) {
        // A spot whose square is not already an open leak; the tunnel is cut through the whole dam.
        const free = spots.filter(s => !open.some(l => l.y === s.y && l.z === s.z));
        const spot = free[Math.min(free.length - 1, Math.floor(random() * free.length))]!, size = num(c, "size");
        const leak: Leak = { id: leaks.length + 1, y: spot.y, z: spot.z, sealed: false };
        leaks.push(leak);
        ctx.enqueue({ kind: "host", capability: SOLID_EDIT_CAPABILITY, command: "box", payload: { operation: "clear",
          min_m: { x: num(c, "xMin"), y: spot.y, z: spot.z }, max_m: { x: num(c, "xMax"), y: spot.y + size, z: spot.z + size } } });
        ctx.emit("leak", { id: leak.id, y: spot.y, z: spot.z });
        next = t + interval; interval = Math.max(num(c, "minIntervalS"), interval * num(c, "intervalScale"));
      }
    }
    const open = leaks.length - sealed, key = `${sealed}/${leaks.length}`;
    if (key !== reported) { reported = key; ctx.emit("objective", { id: "leaks", label: str(c, "label"), value: sealed, target: leaks.length, unit: open > 0 ? `${open} open` : "", done: open === 0 }); }
  }, dispose() { leaks.length = 0; } };
} };
