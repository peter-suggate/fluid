/**
 * Lane B: scripted Broadside rounds for the shared game play harness (PLANS_MODULE=tools/games/broadside/plans.mts).
 * A plan is (scene) => (tick, io) => Promise<void>; io.send posts a router action and io.nextSeq numbers it.
 *   none       nobody touches the helm.
 *   sail       both ships hoist full sail and swing the helm every 1.5 s; no guns.
 *   broadside  as sail, and both fire a broadside every 4.5 s from tick 90.
 */
interface PlanIO { send(message: unknown): unknown; nextSeq(): number }
type Plan = (tick: number, io: PlanIO) => Promise<void>;

const SHIPS = [{ id: "jackdaw", p: 1 }, { id: "kestrel", p: 2 }] as const;

const round = (fire: boolean): Plan => async (tick, io) => {
  const act = async (entityId: string, behaviorId: string, actionId: string, value: unknown, edge?: string) => {
    const r = await Promise.resolve(io.send({ kind: "action", action: { entityId, behaviorId, actionId, value, ...(edge ? { edge } : {}), sequence: io.nextSeq() } })) as { accepted?: boolean } | undefined;
    if (r && r.accepted === false) console.log("ACTION REFUSED", tick, entityId, behaviorId, actionId, JSON.stringify(r));
  };
  for (const s of SHIPS) {
    // Two presses of the sail key: full sail.
    if (tick === 10 || tick === 20) await act(s.id, "helm", `p${s.p}-sail`, 1);
    if (tick === 14 || tick === 24) await act(s.id, "helm", `p${s.p}-sail`, 0);
    if (tick >= 60 && tick % 90 === 0) await act(s.id, "helm", `p${s.p}-steer`, ((tick / 90) & 1) ? 1 : -1);
    if (tick >= 60 && tick % 90 === 45) await act(s.id, "helm", `p${s.p}-steer`, 0);
    if (fire && tick >= 90 && (tick - 90) % 270 === 0) await act(s.id, "cannon", `p${s.p}-fire`, true, "pressed");
    if (fire && tick >= 91 && (tick - 91) % 270 === 0) await act(s.id, "cannon", `p${s.p}-fire`, false, "released");
  }
};

export const PLANS: Record<string, (scene: unknown) => Plan> = {
  none: () => async () => undefined,
  sail: () => round(false),
  broadside: () => round(true),
};
