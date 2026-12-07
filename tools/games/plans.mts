/**
 * Scripted players for game-play.mts. The pointer's hit is the top of the column under (x, z) in a cell model of the
 * scene's box patches, updated with each stroke the player makes (as the editor's visible-surface query would see it,
 * less the scenery props, which these paths avoid).
 */
type Io = { send: (command: any) => Promise<any>; nextSeq: () => number; view: () => any; scene?: () => any; camera?: () => { right: { x: number; y: number; z: number } } | undefined };

/**
 * The move stick that walks toward world (dx, dz) at `speed` (0..1) under the screen-relative controls (kit
 * screenMove): x along the camera's right on the ground, -y along the ground away from the viewer. Without a camera
 * the view looks along -z, as the behavior assumes.
 */
function screenStick(io: Io, dx: number, dz: number, speed: number): [number, number] {
  const r = io.camera?.()?.right ?? { x: 1, y: 0, z: 0 }, flat = Math.hypot(r.x, r.z), d = Math.hypot(dx, dz);
  if (flat < 1e-6 || d < 1e-9) return [0, 0];
  const rx = r.x / flat, rz = r.z / flat, ux = dx / d, uz = dz / d;
  return [(ux * rx + uz * rz) * speed, -(ux * rz - uz * rx) * speed];
}
type Stroke = { action: "dig" | "build"; x: number; z: number; radius: number };
export type Player = (tick: number, io: Io) => Promise<void>;

function columns(scene: any) {
  const h = scene.voxelDomain.finestCellSize_m, W = scene.container.width_m, D = scene.container.depth_m, Hh = scene.container.height_m;
  const nx = Math.round(W / h), ny = Math.round(Hh / h), nz = Math.round(D / h), solid = new Uint8Array(nx * ny * nz);
  const at = (i: number, j: number, k: number) => (k * ny + j) * nx + i;
  for (const p of scene.solidVoxels ?? []) {
    if (!p.minimum || !p.maximumExclusive || (p.operation !== "fill" && p.operation !== "clear")) continue;
    for (let k = Math.max(0, p.minimum[2]); k < Math.min(nz, p.maximumExclusive[2]); k++) for (let j = Math.max(0, p.minimum[1]); j < Math.min(ny, p.maximumExclusive[1]); j++)
      for (let i = Math.max(0, p.minimum[0]); i < Math.min(nx, p.maximumExclusive[0]); i++) solid[at(i, j, k)] = p.operation === "fill" ? 1 : 0;
  }
  const ox = -W / 2, oz = -D / 2;
  return {
    top(x: number, z: number) {
      const i = Math.floor((x - ox) / h), k = Math.floor((z - oz) / h);
      for (let j = ny - 1; j >= 0; j--) if (solid[at(i, j, k)]) return (j + 1) * h;
      return 0;
    },
    sphere(c: { x: number; y: number; z: number }, r: number, value: 0 | 1) {
      for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const x = ox + (i + .5) * h, y = (j + .5) * h, z = oz + (k + .5) * h;
        if ((x - c.x) ** 2 + (y - c.y) ** 2 + (z - c.z) ** 2 <= r * r) solid[at(i, j, k)] = value;
      }
    },
  };
}

const line = (action: Stroke["action"], radius: number, x0: number, z0: number, x1: number, z1: number, step = .05): Stroke[] => {
  const n = Math.max(1, Math.round(Math.hypot(x1 - x0, z1 - z0) / step));
  return Array.from({ length: n + 1 }, (_, s) => ({ action, radius, x: x0 + (x1 - x0) * s / n, z: z0 + (z1 - z0) * s / n }));
};

/**
 * Possess the digger, then each line is one drag: aim at the column top, hold the button 4 ticks a stroke (interval_s .05
 * = 3 ticks), and release between lines. The model mirrors the digger's level rule: a drag's dig centre never drops
 * below its first, a wall's never rises above its first.
 */
function strokes(start: number, lines: Stroke[][]): (scene: any) => Player {
  return scene => {
    const model = columns(scene); let held: string | undefined, li = 0, si = -1, until = start, level: number | undefined;
    return async (tick, io) => {
      if (tick === 0) await io.send({ kind: "possess", entityId: "digger" });
      if (tick < until) return;
      const press = (actionId: string, value: boolean) => io.send({ kind: "action", action: { entityId: "digger", behaviorId: "digger", actionId, value, edge: value ? "pressed" : "released", sequence: io.nextSeq() } });
      until = tick + 4; si++;
      if (si >= (lines[li]?.length ?? 0)) { if (held) { await press(held, false); held = undefined; } li++; si = -1; level = undefined; if (li >= lines.length) until = Infinity; else until = tick + 2; return; }
      const s = lines[li]![si]!;
      const top = model.top(s.x, s.z), point_m = { x: s.x, y: top, z: s.z };
      const r = await io.send({ kind: "pointer", pointer: { origin_m: { x: s.x, y: top + 2, z: s.z }, direction: { x: 0, y: -1, z: 0 }, hit: { point_m, normal: { x: 0, y: 1, z: 0 }, distance_m: 2 } } });
      if (!r.accepted) console.log("POINTER REFUSED", JSON.stringify(r));
      if (held !== s.action) { if (held) await press(held, false); await press(s.action, true); held = s.action; }
      if (s.action === "dig") { const y = Math.max(top, level ?? -Infinity); level ??= y; model.sphere({ ...point_m, y }, s.radius, 0); }
      else { const y = Math.min(top + s.radius * .6, level ?? Infinity); level ??= y; model.sphere({ ...point_m, y }, s.radius, 1); }
    };
  };
}

const D1 = .11, B = .08, D3 = .15;

/**
 * Dam Keeper: possess Bub; each new leak (a clear patch through the dam in the live scene's solidVoxels) is walked
 * to on the meadow at x STAND and patched at the dam's downstream face. Steering is the player's own: the move axis
 * relative to the screen (screenStick, the controls of 89def43c3), from Bub's snapshot position and the camera the
 * harness sends as the app's `view` command. The plan throws if no leak is sealed by DAM_SEAL_BY (720).
 */
type Idle = (tick: number, io: any, me: any, last: { y: number; z: number } | undefined) => Promise<boolean>;
function damKeeper(scene0: any, idle?: Idle): Player {
  const h = scene0.voxelDomain.finestCellSize_m, D = scene0.container.depth_m, known = scene0.solidVoxels.length;
  const STAND = -0.08, FACE = -0.35, leaks: { y: number; z: number; done: boolean }[] = [];
  let seen = known, wait = 0, phase: "walk" | "aim" | "release" | "rest" = "walk";
  const sealBy = Number(process.env.DAM_SEAL_BY ?? 720), track: { x: number; z: number }[] = [];
  return async (tick, io) => {
    // A plan that walks nowhere still produces timings, of a flooded round. Fail instead: by SEAL_BY the HUD's
    // "leaks" objective must show a sealed leak (the published game.hud, as the UI reads it).
    if (tick === sealBy) {
      const hud = io.view().publications?.find((p: any) => p.representation === "game.hud")?.value;
      const sealed = hud?.objectives?.find((o: any) => o.id === "leaks")?.value ?? 0;
      if (!(sealed > 0)) throw new Error(`dam plan: no leak sealed by tick ${sealBy} (HUD ${JSON.stringify(hud?.objectives)}); the plan is not playing`);
      console.log("DAM SEALED", tick, sealed);
    }
    if (tick === 0) { await io.send({ kind: "possess", entityId: "bub" }); return; }
    const act = (actionId: string, value: any, edge?: "pressed" | "released") => io.send({ kind: "action", action: { entityId: "bub", behaviorId: "keeper", actionId, value, ...(edge ? { edge } : {}), sequence: io.nextSeq() } });
    const sv = io.scene!().solidVoxels as any[];
    for (; seen < sv.length; seen++) { const p = sv[seen]; if (p.operation === "clear" && p.affectsScenery && p.maximumExclusive[0] - p.minimum[0] >= 4 && p.maximumExclusive[1] - p.minimum[1] === 2) { leaks.push({ y: p.minimum[1] * h + h, z: p.minimum[2] * h - D / 2 + h, done: false }); console.log("LEAK", tick, JSON.stringify(leaks.at(-1))); } }
    const target = leaks.find(l => !l.done);
    if (wait > 0) { wait--; return; }
    const me = io.view().snapshot?.bodies.find((b: any) => b.entityId === "bub");
    if (!target && me && idle && phase !== "aim" && phase !== "release" && await idle(tick, io, me, leaks.at(-1))) { phase = "walk"; return; }
    if (!target || !me) { if (phase !== "rest") { await act("move", [0, 0]); phase = "rest"; } return; }
    if (phase === "rest") phase = "walk";
    const p = me.transform.position_m;
    if (phase === "walk") {
      const dx = STAND - p.x, dz = target.z - p.z, dist = Math.hypot(dx, dz);
      // Arrived, or stalled near the stand (the meadow's collision can hold Bub a few cm off it; the patch reaches 0.9 m).
      track.push({ x: p.x, z: p.z }); if (track.length > 15) track.shift();
      const stalled = track.length === 15 && Math.hypot(p.x - track[0]!.x, p.z - track[0]!.z) < 0.003 && dist < 0.12;
      if (dist < 0.04 || stalled) { await act("move", [0, 0]); phase = "aim"; wait = 6; track.length = 0; console.log("AIM", tick, stalled ? "stalled" : "arrived", "dist", +dist.toFixed(3)); return; }
      await act("move", screenStick(io, dx, dz, Math.min(1, dist / 0.25 + 0.15)));
      return;
    }
    if (phase === "aim") {
      const hit = { point_m: { x: FACE, y: target.y, z: target.z }, normal: { x: 1, y: 0, z: 0 }, distance_m: Math.abs(p.x - FACE) };
      const r = await io.send({ kind: "pointer", pointer: { origin_m: { x: p.x, y: target.y, z: target.z }, direction: { x: -1, y: 0, z: 0 }, hit } });
      if (!r.accepted) console.log("POINTER REFUSED", JSON.stringify(r));
      await act("patch", true, "pressed"); phase = "release"; return;
    }
    if (phase === "release") { await act("patch", false, "released"); target.done = true; phase = "walk"; wait = 20; console.log("PATCHED", tick, JSON.stringify(target), "bub", [p.x, p.y, p.z].map((v: number) => +v.toFixed(3))); }
  };
}

/**
 * Dam Keeper with throws: Bub patches every leak as `dam` does. Whenever no leak waits, it walks behind the next
 * sandbag (on its far side from the dam, 0.25 m off, within the keeper's 0.6 m pick-up) and throws it at the foot of
 * the last leak's downstream mouth, so the six bags pile against the dam where the next outflows run (the
 * many-bodies-per-cell case 0xb4 latched before 4e72ca9a).
 */
function damThrow(scene0: any): Player {
  const FACE = -0.35, bags = ["sandbag-1", "sandbag-2", "sandbag-3", "sandbag-4", "sandbag-5", "sandbag-6"];
  let i = 0, wait = 0, step: "walk" | "aim" | "release" = "walk";
  const idle: Idle = async (tick, io, me, last) => {
    if (!last || i >= bags.length) return false;
    if (wait > 0) { wait--; return true; }
    const act = (actionId: string, value: any, edge?: "pressed" | "released") => io.send({ kind: "action", action: { entityId: "bub", behaviorId: "keeper", actionId, value, ...(edge ? { edge } : {}), sequence: io.nextSeq() } });
    const bag = io.view().snapshot?.bodies.find((b: any) => b.entityId === bags[i]);
    if (!bag) { i++; return true; }
    const p = me.transform.position_m, b = bag.transform.position_m;
    if (step === "walk") {
      const dx = b.x + 0.25 - p.x, dz = b.z - p.z, dist = Math.hypot(dx, dz);
      if (dist < 0.06) { await act("move", [0, 0]); step = "aim"; wait = 6; return true; }
      await act("move", screenStick(io, dx, dz, Math.min(1, dist / 0.25 + 0.15)));
      return true;
    }
    if (step === "aim") {
      const at = { x: FACE + 0.08, y: last.y - 0.05, z: last.z + (i % 2 ? 0.07 : -0.07) };
      const r = await io.send({ kind: "pointer", pointer: { origin_m: { x: at.x, y: at.y + 1, z: at.z }, direction: { x: 0, y: -1, z: 0 }, hit: { point_m: at, normal: { x: 0, y: 1, z: 0 }, distance_m: 1 } } });
      if (!r.accepted) console.log("POINTER REFUSED", JSON.stringify(r));
      await act("throw", true, "pressed"); step = "release"; return true;
    }
    await act("throw", false, "released");
    console.log("THROW", tick, bags[i], "bag", [b.x, b.y, b.z].map((v: number) => +v.toFixed(3)), "bub", [p.x, p.z].map((v: number) => +v.toFixed(3)), "at", JSON.stringify(last));
    i++; step = "walk"; wait = 30; return true;
  };
  return damKeeper(scene0, idle);
}

export const PLANS: Record<string, (scene: any) => Player> = {
  none: () => async () => undefined,
  // Level 1: through the basin's east rim and along the top terrace to its edge, twice (the second pass deepens).
  canal1: strokes(20, [line("dig", D1, -1.42, 0, -.84, 0), line("dig", D1, -1.42, 0, -.84, 0)]),
  // Level 2: wall off the decoy ditch (two rows), dig to the wheel, then from the tailrace to the mid edge and on to both beds.
  // Level 2 with an authored notch at the lip (x -0.95..-0.8): the headrace stops short of it.
  canal2n: strokes(10, [
    line("build", B, -1.68, .3, -1.52, .3, .04), line("build", B, -1.68, .3, -1.52, .3, .04), line("build", B, -1.68, .36, -1.52, .36, .04),
    line("dig", D1, -1.42, 0, -.96, 0), line("dig", D1, -1.42, 0, -.96, 0),
    line("dig", D1, -.12, 0, .58, 0), line("dig", D1, -.12, 0, .58, 0),
    line("dig", D1, .64, 0, .95, 0), line("dig", D1, .95, 0, .95, -.3), line("dig", D1, .95, 0, .95, .2),
  ]),
  // Level 2, undershot: one drag of the tail, so its floor (about y 0.44) holds the race under the wheel about 10 cm deep.
  canal2u: strokes(10, [
    line("build", B, -1.68, .3, -1.52, .3, .04), line("build", B, -1.68, .3, -1.52, .3, .04), line("build", B, -1.68, .36, -1.52, .36, .04),
    line("dig", D1, -1.42, 0, -.84, 0), line("dig", D1, -1.42, 0, -.84, 0),
    line("dig", D1, .06, 0, .58, 0),
    line("dig", D1, .64, 0, .95, 0), line("dig", D1, .95, 0, .95, -.3), line("dig", D1, .95, 0, .95, .2),
  ]),
  canal2: strokes(10, [
    line("build", B, -1.68, .3, -1.52, .3, .04), line("build", B, -1.68, .3, -1.52, .3, .04), line("build", B, -1.68, .36, -1.52, .36, .04),
    line("dig", D1, -1.42, 0, -.84, 0), line("dig", D1, -1.42, 0, -.84, 0),
    line("dig", D1, -.12, 0, .58, 0),
    line("dig", D1, .64, 0, .95, 0), line("dig", D1, .95, 0, .95, -.3), line("dig", D1, .95, 0, .95, .2),
  ]),
  dam: damKeeper,
  damThrow,
  // Level 3, legs first from the terrace (so the level rule takes the terrace, not the berm), then the berm cut twice.
  canal3b: strokes(10, [
    line("dig", D3, -1.58, -.2, -1.58, .56), line("dig", D3, -1.42, -.2, -1.42, .56),
    line("dig", D3, -1.5, .5, -1.12, .5), line("dig", D3, -1.5, .64, -1.12, .64),
    line("dig", D3, -1.58, -.32, -1.42, -.32), line("dig", D3, -1.58, -.26, -1.42, -.26),
    line("dig", D3, -1.58, -.32, -1.42, -.32), line("dig", D3, -1.58, -.26, -1.42, -.26),
  ]),
  // Level 3, one drag per leg (a narrow canal runs fast), each drag starting on undug terrace; the berm cut twice.
  canal3c: strokes(10, [
    line("dig", D3, -1.5, -.2, -1.5, .57),
    line("dig", D3, -1.22, .57, -1.5, .57),
    line("dig", D3, -1.6, -.3, -1.4, -.3), line("dig", D3, -1.6, -.3, -1.4, -.3),
  ]),
  // Level 3, every drag starting on undug terrace so none chains deeper (floor 0.75 throughout): three north legs
  // across the berm (a channel some 0.45 m wide, wider than the 0.32 m boat is long), then two east legs to the dock.
  canal3d: strokes(10, [
    line("dig", D3, -1.68, .62, -1.68, -.34), line("dig", D3, -1.53, .62, -1.53, -.34), line("dig", D3, -1.38, .62, -1.38, -.34),
    line("dig", D3, -1.2, .5, -1.55, .5), line("dig", D3, -1.2, .65, -1.55, .65),
  ]),
  // Level 3: a wide north leg out of the spring pond (two lines, the rim twice), then a wide east leg into the dock.
  canal3: strokes(10, [
    line("dig", D3, -1.58, -.3, -1.58, .56), line("dig", D3, -1.42, -.3, -1.42, .56),
    line("dig", D3, -1.58, -.32, -1.42, -.32), line("dig", D3, -1.58, -.26, -1.42, -.26),
    line("dig", D3, -1.5, .5, -1.12, .5), line("dig", D3, -1.5, .64, -1.12, .64),
  ]),
};
