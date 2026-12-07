// The neighbourhood of the large GPU idle gaps: for gaps over MIN us (default 800) in the stepping window, the encoders
// of the command buffer before and after the gap, with the CPU encode span of the one after. Prints the first N (4).
//   node --import tsx tools/games/xt/gapctx.mts <capture dir>
import { readFileSync } from "node:fs";
import { durationMicroseconds, timestampMicroseconds } from "../../xctrace-trace-tables";
const dir = process.argv[2]; const minGap = Number(process.env.MIN ?? 800), show = Number(process.env.N ?? 4);
const rows = (f: string) => readFileSync(`${dir}/${f}.ndjson`, "utf8").split("\n").filter(Boolean).map(l => JSON.parse(l));
const enc = new Map<string, { label: string; process: string; cb: string; s: number; e: number }>();
const cbs = new Map<string, { s: number; e: number; labels: string[] }>();
for (const r of rows("metal-application-encoders-list")) {
  const label = String(r["encoder-label"] ?? "").replace(/\.step\d+/g, ".stepN").replace(/Dawn_(Compute|Render)PassEncoder_?/g, "").split(" & ")[0].slice(0, 44) || "(unlabelled)";
  const id = String(r["cmdbuffer-id"]), s = timestampMicroseconds(r.start), e = s + durationMicroseconds(r.duration);
  enc.set(String(r["encoder-id"]), { label, process: String(r.process ?? ""), cb: id, s, e });
  const c = cbs.get(id) ?? { s, e, labels: [] }; c.s = Math.min(c.s, s); c.e = Math.max(c.e, e); c.labels.push(label); cbs.set(id, c);
}
const tally = new Map<string, number>(); for (const e of enc.values()) if (!/Chrome|WindowServer|kernel/.test(e.process)) tally.set(e.process, (tally.get(e.process) ?? 0) + 1);
const pid = [...tally].sort((a, b) => b[1] - a[1])[0][0];
const iv = rows("metal-gpu-intervals").map(r => ({ e: enc.get(String(r["encoder-id"])), start: timestampMicroseconds(r.start), dur: durationMicroseconds(r.duration) }))
  .filter(i => i.e && i.e.process === pid).sort((a, b) => a.start - b.start);
const steps = iv.filter(i => i.e!.label === "nb-brick.stepN.part2"); const t0 = steps[Math.floor(steps.length / 2)].start;
const fmt = (id: string) => { const c = cbs.get(id)!; const l: string[] = []; for (const x of c.labels) if (l.at(-1) !== x) l.push(x); return `${l.length > 8 ? [...l.slice(0, 4), "...", ...l.slice(-3)].join(" | ") : l.join(" | ")}`; };
let end = 0, prev: typeof iv[0] | null = null, shown = 0;
for (const i of iv) {
  if (i.start < t0) { end = Math.max(end, i.start + i.dur); prev = i; continue; }
  if (prev && i.start - end > minGap && shown < show) {
    const c = cbs.get(i.e!.cb)!; shown++;
    console.log(`gap ${((i.start - end) / 1000).toFixed(3)} ms\n  before: [${fmt(prev.e!.cb)}]\n  after:  [${fmt(i.e!.cb)}]  encoded ${((c.s - end) / 1000).toFixed(3)}..${((c.e - end) / 1000).toFixed(3)} ms after the gap opened`);
  }
  if (i.start + i.dur > end) { end = i.start + i.dur; prev = i; }
}
