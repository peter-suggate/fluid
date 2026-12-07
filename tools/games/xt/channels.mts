// Per-label GPU ms per step by channel (Compute / Vertex / Fragment): the sum of each channel's own intervals.
import { readFileSync } from "node:fs";
import { durationMicroseconds, timestampMicroseconds } from "../../xctrace-trace-tables";
const dir = process.argv[2]; const fraction = Number(process.env.FRACTION ?? .5);
const rows = (f: string) => readFileSync(`${dir}/${f}.ndjson`, "utf8").split("\n").filter(Boolean).map(l => JSON.parse(l));
const enc = new Map<string, { label: string; process: string }>();
for (const r of rows("metal-application-encoders-list")) enc.set(String(r["encoder-id"]), { label: String(r["encoder-label"] ?? "").replace(/\.step\d+/g, ".stepN").replace(/Dawn_(Compute|Render)PassEncoder_?/g, ""), process: String(r.process ?? "") });
const tally = new Map<string, number>(); for (const e of enc.values()) if (!/Chrome|WindowServer|kernel/.test(e.process)) tally.set(e.process, (tally.get(e.process) ?? 0) + 1);
const pid = [...tally].sort((a, b) => b[1] - a[1])[0][0];
const iv = rows("metal-gpu-intervals").map(r => ({ e: enc.get(String(r["encoder-id"])), ch: String(r["channel-name"] ?? ""), start: timestampMicroseconds(r.start as string), dur: durationMicroseconds(r.duration as string) }))
  .filter(i => i.e && i.e.process === pid).sort((a, b) => a.start - b.start);
const stepLabel = process.env.STEP ?? "nb-brick.stepN.part2";
const steps = iv.filter(i => i.e!.label === stepLabel);
const t1 = steps.at(-1)!.start, t0 = steps[0].start, from = t1 - (t1 - t0) * fraction;
const win = iv.filter(i => i.start >= from && i.start <= t1);
const frames = new Set(win.filter(i => i.e!.label === stepLabel).map(i => i.start)).size;
// Union of busy time per channel class (what the GPU was doing at all) vs frame wall.
const union = (list: typeof win) => { let busy = 0, end = -1; for (const i of list) { const s = Math.max(i.start, end), e = i.start + i.dur; if (e > s) busy += e - s; end = Math.max(end, e); } return busy / 1000; };
console.log(`frames ${frames}; wall/frame ${((t1 - from) / 1000 / frames).toFixed(2)} ms; GPU busy (any channel)/frame ${(union(win) / frames).toFixed(2)} ms`);
const by = new Map<string, Record<string, number>>();
for (const i of win) { const k = i.e!.label || "(unlabelled)"; const b = by.get(k) ?? {}; const ch = /Fragment/.test(i.ch) ? "F" : /Vertex|Tiler/.test(i.ch) ? "V" : "C"; b[ch] = (b[ch] ?? 0) + i.dur / 1000; by.set(k, b); }
const cost = (b: Record<string, number>) => (b.C ?? 0) + (b.F ?? 0);
for (const [k, b] of [...by].sort((x, y) => cost(y[1]) - cost(x[1]))) { if (cost(b) / frames < .03 && (b.V ?? 0) / frames < .05) continue;
  console.log(`${(cost(b) / frames).toFixed(3).padStart(7)}  V ${((b.V ?? 0) / frames).toFixed(3).padStart(6)}  ${k.slice(0, 140)}`); }
