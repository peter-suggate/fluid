/**
 * Lane G: a fixed-state A/B of the pressure solve's own range (setup, every slot, finish) on a live brick engine, in one
 * process. game-play.mts calls it at PCGAB=<tick>: the engine's state S is saved, and each arm's range runs from S on
 * the engine's own buffers, with S restored before every run. Arms are composite MGPCG factories built over the
 * engine's layout and context (pressure options as JSON, PCGAB_ARMS, default '[{},{"nativeMerge":false}]': the first, the engine's defaults, is the
 * reference). PCGAB_FROM=<kernel label> (default pmgCoarsenTop) starts the compared range at that kernel: the setup
 * before it (the same kernels in every arm) runs once from S and its result S1 is every arm's start, which keeps the
 * floating components' float atomics (pressure-floating-composite.wgsl.ts, order-dependent sums) out of the comparison.
 * Every buffer is compared word for word with the first arm's first run; the first arm runs twice, as the
 * A/A control. Then each arm's range is timed from S, interleaved, PCGAB_REPS times (wall time around the submit and
 * its fence; the minimum and the median are the price, with the A/A spread beside them).
 */
import type { BrickEngine } from "../../lib/methods/narrow-band/brick-engine";

type Arm = Record<string, unknown>;

export async function pcgAB(engine: BrickEngine, R: string, tick: number): Promise<void> {
  const { compositeMGPCG } = await import(R + "lib/methods/narrow-band/brick-pressure-solver.ts") as typeof import("../../lib/methods/narrow-band/brick-pressure-solver");
  const arms = JSON.parse(process.env.PCGAB_ARMS ?? '[{},{"nativeMerge":false}]') as Arm[];
  const reps = Number(process.env.PCGAB_REPS ?? 9);
  const o = engine.options;
  const context = { ...(o.bodies ? { bodies: { frame_m: o.bodies.frame_m, h_m: o.bodies.h_m, density_kg_m3: o.bodies.density_kg_m3 } } : {}), ...(engine.stages.deep16 ? { deep16: true } : {}) };
  const ranges = arms.map(a => { const s = compositeMGPCG(a as never)(engine.layout, context); return [...s.setup, ...Array.from({ length: s.slots }, (_, k) => s.slot(k)).flat(), ...s.finish]; });
  // The reference arm's kernels against the engine's own solver: the same context, so the same range.
  const live = engine.solver, liveRange = [...live.setup, ...Array.from({ length: live.slots }, (_, k) => live.slot(k)).flat(), ...live.finish];
  const labels = (r: typeof liveRange) => r.map(p => p.kernel.label).join(",");
  const sameAsLive = labels(ranges[0]!) === labels(liveRange);
  const from = process.env.PCGAB_FROM ?? "pmgCoarsenTop", at = ranges[0]!.findIndex(p => p.kernel.label === from);
  if (at < 0) throw new Error(`PCGAB: no ${from} in the range`);
  const prefix = ranges[0]!.slice(0, at), prefixLabels = labels(prefix);
  for (const r of ranges) if (labels(r.slice(0, at)) !== prefixLabels || r[at]?.kernel.label !== from) throw new Error(`PCGAB: the arms differ before ${from}`);
  for (let k = 0; k < ranges.length; k++) ranges[k] = ranges[k]!.slice(at);
  await engine.run(prefix);
  const S = await engine.save();
  const runFrom = async (k: number) => { await engine.restore(S); const t0 = performance.now(); await engine.run(ranges[k]!); return performance.now() - t0; };
  const snapshot = async () => (await engine.save()).buffers;
  await runFrom(0); const ref = await snapshot();
  const compare = (b: ReadonlyMap<string, Uint32Array>) => {
    const diff: Record<string, number> = {};
    for (const [name, words] of ref) { const w = b.get(name)!; let n = 0; for (let i = 0; i < words.length; i++) if (words[i] !== w[i]) n++; if (n) diff[name] = n; }
    return diff;
  };
  // PCGAB_SCAN=1: the first placement after which two runs of the reference arm's range prefix from S differ (the
  // A/A control's nondeterminism, located): each prefix runs twice, compared word for word; stops at the first.
  if (process.env.PCGAB_SCAN) {
    const r0 = ranges[0]!; let first: Record<string, unknown> | undefined;
    for (let n = 1; n <= r0.length && !first; n++) {
      const once = async () => { await engine.restore(S); await engine.run(r0.slice(0, n)); return snapshot(); };
      const a = await once(), b = await once(), diff: Record<string, number> = {};
      for (const [name, words] of a) { const w = b.get(name)!; let m = 0; for (let i = 0; i < words.length; i++) if (words[i] !== w[i]) m++; if (m) diff[name] = m; }
      if (Object.keys(diff).length) first = { n, label: r0[n - 1]!.kernel.label, before: r0.slice(Math.max(0, n - 4), n - 1).map(p => p.kernel.label), diff };
    }
    await engine.restore(S);
    console.log("PCGAB_SCAN", JSON.stringify({ tick, from, length: r0.length, first: first ?? null }));
    return;
  }
  const result: Record<string, unknown>[] = [];
  for (let k = 0; k < arms.length; k++) { await runFrom(k); result.push({ arm: arms[k], dispatches: ranges[k]!.length, differs: compare(await snapshot()) }); }
  const times: number[][] = arms.map(() => []), aa: number[] = [];
  for (let r = 0; r < reps; r++) for (let k = 0; k < arms.length; k++) { times[k]!.push(await runFrom(k)); if (k === 0) aa.push(await runFrom(0)); }
  const st = (v: number[]) => { const s = [...v].sort((a, b) => a - b); return { min: +s[0]!.toFixed(3), p50: +s[s.length >> 1]!.toFixed(3) }; };
  await engine.restore(S);
  console.log("PCGAB", JSON.stringify({ tick, sameAsLive, from, prefix: prefix.length, buffers: ref.size, arms: result, ms: times.map(st), aa: st(aa) }));
}
