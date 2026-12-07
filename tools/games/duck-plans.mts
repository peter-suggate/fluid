/**
 * Lane N: scripted Duck Net players for game-play.mts (PLANS_MODULE=tools/games/duck-plans.mts PLAN=duck).
 * `duck` plays the net through the player's own inputs (possess, the pointer ray, the dip and tip buttons) on the
 * sweep the net's autopilot scripts (lib/games/duck-net/net.ts autopilotPose): wait over the catch point, dip, lift,
 * carry home, tip, once every `PERIOD_S` (12 s). The plan is read from the scene's net entity, so every level plays.
 * `hunt` plays to score, as a player would: it picks the nearest reachable rubber duck, dips the net upstream of it,
 * scoops along +x (the net's open ends face x: the poles run along it), lifts, carries until the bank-side pole is
 * over the basket's bowl (steadily, at CARRY_M_S, default 0.35 m/s) and tips (the scene's `tipPole` rises and the other
 * drops, so the catch rolls out over the low pole). A missed scoop goes back to picking. It logs
 * each phase change as `HUNT tick phase {...}`.
 * `drift` plays nothing and logs every duck's x, z and y once a second (`DRIFT t [[id, x, z, y], ...]`): the creek's current.
 */
type Io = { send: (command: any) => Promise<any>; nextSeq: () => number; view?: () => any };
export type Player = (tick: number, io: Io) => Promise<void>;

function duck(scene: any): Player {
  const net = scene.interaction?.entities?.find((e: any) => e.id === "net");
  if (!net) throw new Error(`duck plan: scene ${scene.sceneId} has no 'net' entity`);
  const c = net.config, behaviorId = net.behaviors?.[0]?.id;
  if (typeof behaviorId !== "string") throw new Error("duck plan: the net entity has no behavior");
  const period = Number(process.env.PERIOD_S ?? 12), dt = 1 / 60;
  let held = { dip: false, tip: false };
  return async (tick, io) => {
    if (tick === 0) { await io.send({ kind: "possess", entityId: "net" }); return; }
    const phase = ((tick * dt) % period) * 12 / period;
    const home = phase >= 6, want = { dip: phase >= 1.5 && phase < 6, tip: phase >= 9 };
    const x = home ? c.homeX : c.catchX, z = home ? c.homeZ : c.catchZ, y = c.waterY;
    await io.send({ kind: "pointer", pointer: { origin_m: { x, y: y + 1, z }, direction: { x: 0, y: -1, z: 0 },
      hit: { point_m: { x, y, z }, normal: { x: 0, y: 1, z: 0 }, distance_m: 1 } } });
    for (const actionId of ["dip", "tip"] as const) if (want[actionId] !== held[actionId])
      await io.send({ kind: "action", action: { entityId: "net", behaviorId, actionId, value: want[actionId],
        edge: want[actionId] ? "pressed" : "released", sequence: io.nextSeq() } });
    held = want;
  };
}

function hunt(scene: any): Player {
  const entities = scene.interaction?.entities ?? [];
  const net = entities.find((e: any) => e.id === "net"), basket = entities.find((e: any) => e.id === "basket");
  if (!net || !basket) throw new Error(`hunt plan: scene ${scene.sceneId} needs 'net' and 'basket' entities`);
  const c = net.config, behaviorId = net.behaviors?.[0]?.id, half = c.spread / 2, dt = 1 / 60;
  if (typeof behaviorId !== "string") throw new Error("hunt plan: the net entity has no behavior");
  // The pole that stays low on a tip is the one the catch rolls over: put it over the bowl's centre.
  const low = c.tipPole === "left" ? 1 : -1, bp = basket.transform.position_m;
  const drop = { x: bp.x, z: Math.min(c.maxZ, Math.max(c.minZ, bp.z - low * half)) };
  const carrySpeed = Number(process.env.CARRY_M_S ?? 0.35);
  const clampX = (x: number) => Math.min(c.maxX, Math.max(c.minX, x)), clampZ = (z: number) => Math.min(c.maxZ, Math.max(c.minZ, z));
  let phase = "start", since = 0, target: string | undefined, aim = { x: c.homeX, z: c.homeZ };
  const held = { dip: false, tip: false };
  return async (tick, io) => {
    if (tick === 0) { await io.send({ kind: "possess", entityId: "net" }); return; }
    const bodies: any[] = io.view?.()?.snapshot?.bodies ?? [];
    const at = (id: string) => bodies.find(b => b.entityId === id)?.transform.position_m;
    const poles = [at(c.left), at(c.right)];
    const mid = poles[0] && poles[1] ? { x: (poles[0].x + poles[1].x) / 2, y: (poles[0].y + poles[1].y) / 2, z: (poles[0].z + poles[1].z) / 2 } : undefined;
    const t = (tick - since) * dt, near = (p: { x: number; z: number }, r = 0.04) => !!mid && Math.hypot(mid.x - p.x, mid.z - p.z) < r;
    const go = (next: string, info: any = {}) => { phase = next; since = tick; console.log("HUNT", tick, next, JSON.stringify(info)); };
    const duckAt = target ? at(target) : undefined;
    const want = { dip: false, tip: false };
    if (phase === "start" || phase === "pick") {
      // Floating rubber ducks the net can get upstream of, nearest the net first.
      const free = bodies.filter(b => /^duck-/.test(b.entityId) && b.transform.position_m.y < 0.68 && b.transform.position_m.x - 0.3 >= c.minX + 0.02
        && b.transform.position_m.x <= c.maxX && b.transform.position_m.z <= c.maxZ + half && b.transform.position_m.z >= c.minZ - half);
      free.sort((a, b) => Math.hypot(a.transform.position_m.x - (mid?.x ?? 0), a.transform.position_m.z - (mid?.z ?? 0)) - Math.hypot(b.transform.position_m.x - (mid?.x ?? 0), b.transform.position_m.z - (mid?.z ?? 0)));
      if (free[0]) { target = free[0].entityId; const p = free[0].transform.position_m; aim = { x: clampX(p.x - 0.3), z: clampZ(p.z) }; go("approach", { target, p }); }
    } else if (phase === "approach") {
      if (!duckAt) go("pick"); else {
        aim = { x: clampX(duckAt.x - 0.3), z: clampZ(duckAt.z) };
        // Dip only upstream of the duck: from downstream the net would push it away.
        if (near(aim)) go("dip", { mid, duck: duckAt });
        else if (t > 2) { if (mid && mid.x < duckAt.x - 0.15) go("dip", { mid, duck: duckAt }); else { go("pick", { unreachable: target, duck: duckAt }); target = undefined; } }
      }
    } else if (phase === "dip") {
      want.dip = true; if (t > 0.6) go("scoop", { mid, duck: duckAt });
    } else if (phase === "scoop") {
      want.dip = true; if (duckAt) aim = { x: clampX(duckAt.x + 0.04), z: clampZ(duckAt.z) };
      if ((duckAt && near(aim, 0.05)) || t > 2) go("lift", { mid, duck: duckAt });
    } else if (phase === "lift") {
      // A miss goes straight back to picking, as a player would, rather than carrying an empty net home.
      if (t > 0.8) { if (duckAt && duckAt.y > 0.66) go("carry", { mid, duck: duckAt }); else { go("pick", { missed: target, duck: duckAt }); target = undefined; } }
    } else if (phase === "carry") {
      // Steadily, as a player carries a catch in an open-ended net: the aim walks to the drop at CARRY_M_S. Swung there
      // in one go (about 1.4 m/s) the catch lags and slides out of the trailing end.
      if (tick === since + 1 && mid) aim = { x: mid.x, z: mid.z };
      const dx = drop.x - aim.x, dz = drop.z - aim.z, d = Math.hypot(dx, dz), s = Math.min(1, carrySpeed * dt / Math.max(d, 1e-9));
      aim = { x: aim.x + s * dx, z: aim.z + s * dz };
      if ((tick - since) % 20 === 0) console.log("HUNT", tick, "carrying", JSON.stringify({ mid, duck: duckAt }));
      if ((near(drop, 0.05) && t > 0.6) || t > 6) go("tip", { mid, duck: duckAt });
    } else if (phase === "tip") {
      // As a player would: steer so the catch itself, not the poles' middle, is over the bowl.
      aim = duckAt && mid ? { x: clampX(mid.x + 0.5 * (bp.x - duckAt.x)), z: clampZ(mid.z + 0.5 * (bp.z - duckAt.z)) } : drop; want.tip = true;
      if ((tick - since) % 15 === 0) console.log("HUNT", tick, "tipping", JSON.stringify({ poles, duck: duckAt }));
      if (t > 1.5) { go("pick", { duck: duckAt, hud: io.view?.()?.publications?.find((p: any) => p.representation === "game.hud")?.value?.objectives }); target = undefined; }
    }
    const y = c.waterY;
    await io.send({ kind: "pointer", pointer: { origin_m: { x: aim.x, y: y + 1, z: aim.z }, direction: { x: 0, y: -1, z: 0 },
      hit: { point_m: { x: aim.x, y, z: aim.z }, normal: { x: 0, y: 1, z: 0 }, distance_m: 1 } } });
    for (const actionId of ["dip", "tip"] as const) if (want[actionId] !== held[actionId]) {
      held[actionId] = want[actionId];
      await io.send({ kind: "action", action: { entityId: "net", behaviorId, actionId, value: want[actionId], edge: want[actionId] ? "pressed" : "released", sequence: io.nextSeq() } });
    }
  };
}

function drift(): Player {
  return async (tick, io) => {
    if (tick % 60 !== 0) return;
    const bodies: any[] = io.view?.()?.snapshot?.bodies ?? [];
    const ducks = bodies.filter(b => /^(duck|rock)-/.test(b.entityId)).map(b => [b.entityId, +b.transform.position_m.x.toFixed(2), +b.transform.position_m.z.toFixed(2), +b.transform.position_m.y.toFixed(3)]);
    console.log("DRIFT", tick / 60, JSON.stringify(ducks));
  };
}

export const PLANS: Record<string, (scene: any) => Player> = { none: () => async () => undefined, duck, hunt, drift };
