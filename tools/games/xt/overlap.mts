// Per label: own channel ms per frame, and the part of it overlapped by intervals of other labels (concurrency).
import { readFileSync } from "node:fs";
import { durationMicroseconds, timestampMicroseconds } from "../../xctrace-trace-tables";
const dir = process.argv[2]; const fraction = Number(process.env.FRACTION ?? .5); const anchor = process.env.ANCHOR ?? "Layered water optical composite";
const rows = (f: string) => readFileSync(`${dir}/${f}.ndjson`, "utf8").split("\n").filter(Boolean).map(l => JSON.parse(l));
const enc = new Map<string, { label: string; process: string }>();
for (const r of rows("metal-application-encoders-list")) enc.set(String(r["encoder-id"]), { label: String(r["encoder-label"] ?? "").replace(/\.step\d+/g, ".stepN").replace(/Dawn_(Compute|Render)PassEncoder_?/g, ""), process: String(r.process ?? "") });
const tally = new Map<string, number>(); for (const e of enc.values()) if (!/Chrome|WindowServer|kernel/.test(e.process)) tally.set(e.process, (tally.get(e.process) ?? 0) + 1);
const pid = [...tally].sort((a, b) => b[1] - a[1])[0][0];
const iv = rows("metal-gpu-intervals").map(r => ({ id: String(r["encoder-id"]), e: enc.get(String(r["encoder-id"])), ch: String(r["channel-name"] ?? ""), start: timestampMicroseconds(r.start as string), dur: durationMicroseconds(r.duration as string) }))
  .filter(i => i.e && i.e.process === pid).sort((a, b) => a.start - b.start);
const steps = iv.filter(i => i.e!.label === "nb-brick.stepN.part2");
const t1 = steps.at(-1)!.start, t0 = steps[0].start, from = t1 - (t1 - t0) * fraction;
const win = iv.filter(i => i.start >= from && i.start <= t1);
const frames = new Set(win.filter(i => i.e!.label === anchor).map(i => i.id)).size;
const own = new Map<string, number>(), over = new Map<string, number>();
for (const i of win) {
  const k = i.e!.label || "(unlabelled)"; own.set(k, (own.get(k) ?? 0) + i.dur / 1000);
  // overlap with other-label intervals (union)
  const segs: [number, number][] = [];
  for (const j of win) { if (j.start > i.start + i.dur) break; if (j === i || (j.e!.label || "(unlabelled)") === k) continue; const s = Math.max(i.start, j.start), e = Math.min(i.start + i.dur, j.start + j.dur); if (e > s) segs.push([s, e]); }
  segs.sort((a, b) => a[0] - b[0]); let u = 0, end = -1; for (const [s, e] of segs) { const ss = Math.max(s, end); if (e > ss) u += e - ss; end = Math.max(end, e); }
  over.set(k, (over.get(k) ?? 0) + u / 1000);
}
console.log(`frames ${frames} (by ${anchor}); wall/frame ${((t1 - from) / 1000 / frames).toFixed(2)} ms`);
for (const [k, ms] of [...own].sort((a, b) => b[1] - a[1]).slice(0, 25)) console.log(`${(ms / frames).toFixed(2).padStart(6)} overlapped ${((over.get(k) ?? 0) / frames).toFixed(2).padStart(6)}  ${k.slice(0, 110)}`);
