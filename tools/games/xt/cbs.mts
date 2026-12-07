// One frame's command buffers in GPU order: CPU encode window, GPU window, encoders (first..last), relative to part2.
import { readFileSync } from "node:fs";
import { durationMicroseconds, timestampMicroseconds } from "../../xctrace-trace-tables";
const dir = process.argv[2]; const pick = Number(process.env.FRAME ?? 100);
const rows = (f: string) => readFileSync(`${dir}/${f}.ndjson`, "utf8").split("\n").filter(Boolean).map(l => JSON.parse(l));
const enc = new Map<string, { label: string; process: string; cb: string }>();
const cb = new Map<string, { s: number; e: number; labels: string[]; thread: string }>();
for (const r of rows("metal-application-encoders-list")) {
  const label = String(r["encoder-label"] ?? "").replace(/\.step\d+/g, ".stepN").replace(/Dawn_(Compute|Render)PassEncoder_?/g, "");
  const id = String(r["cmdbuffer-id"]); enc.set(String(r["encoder-id"]), { label, process: String(r.process ?? ""), cb: id });
  const s = timestampMicroseconds(r.start), e = s + durationMicroseconds(r.duration); const c = cb.get(id) ?? { s, e, labels: [], thread: String(r.thread).replace(/\(worker.*$/, "") };
  c.s = Math.min(c.s, s); c.e = Math.max(c.e, e); c.labels.push(label); cb.set(id, c);
}
const tally = new Map<string, number>(); for (const e of enc.values()) if (!/Chrome|WindowServer|kernel/.test(e.process)) tally.set(e.process, (tally.get(e.process) ?? 0) + 1);
const pid = [...tally].sort((a, b) => b[1] - a[1])[0][0];
const iv = rows("metal-gpu-intervals").map(r => ({ e: enc.get(String(r["encoder-id"])), start: timestampMicroseconds(r.start), dur: durationMicroseconds(r.duration) }))
  .filter(i => i.e && i.e.process === pid).sort((a, b) => a.start - b.start);
const steps = [...new Set(iv.filter(i => i.e!.label === "nb-brick.stepN.part2").map(i => i.start))];
const a = steps[steps.length - pick - 2], b = steps[steps.length - pick - 1];
const g = new Map<string, { s: number; e: number }>();
for (const i of iv) { if (i.start < a - 30000 || i.start > b + 2000) continue; const x = g.get(i.e!.cb) ?? { s: i.start, e: i.start + i.dur }; x.s = Math.min(x.s, i.start); x.e = Math.max(x.e, i.start + i.dur); g.set(i.e!.cb, x); }
const ms = (t: number) => ((t - a) / 1000).toFixed(2).padStart(7);
console.log(`frame part2 at 0 .. next part2 at ${ms(b)} ms. cols: CPU encode start..end | GPU start..end | encoders`);
for (const [id, x] of [...g].sort((p, q) => p[1].s - q[1].s)) { const c = cb.get(id)!;
  const L = c.labels.filter(l => !/^Blit Command/.test(l)); const blits = c.labels.length - L.length;
  console.log(`${ms(c.s)} ..${ms(c.e)} | ${ms(x.s)} ..${ms(x.e)} | n=${c.labels.length} (blits ${blits}) ${(L[0] ?? c.labels[0]).slice(0, 40)} .. ${(L.at(-1) ?? c.labels.at(-1)!).slice(0, 40)}`); }
