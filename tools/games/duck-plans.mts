/**
 * Lane N: scripted Duck Net players for game-play.mts (PLANS_MODULE=tools/games/duck-plans.mts PLAN=duck).
 * `duck` plays the net through the player's own inputs (possess, the pointer ray, the dip and tip buttons) on the
 * sweep the net's autopilot scripts (lib/games/duck-net/net.ts autopilotPose): wait over the catch point, dip, lift,
 * carry home, tip, once every `PERIOD_S` (12 s). The plan is read from the scene's net entity, so every level plays.
 */
type Io = { send: (command: any) => Promise<any>; nextSeq: () => number };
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

export const PLANS: Record<string, (scene: any) => Player> = { none: () => async () => undefined, duck };
