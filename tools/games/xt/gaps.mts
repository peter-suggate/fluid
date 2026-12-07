// GPU idle gaps inside the stepping window: where each falls (previous / next encoder) and what the CPU was doing.
// For the command buffer that ends a gap: encode start / end on the CPU (Dawn encodes Metal at submit) vs the gap.
import { readFileSync } from "node:fs";
import { durationMicroseconds, timestampMicroseconds } from "../../xctrace-trace-tables";
const dir = process.argv[2]; const fraction = Number(process.env.FRACTION ?? .5); const minGap = Number(process.env.MIN ?? 20);
const rows = (f: string) => readFileSync(`${dir}/${f}.ndjson`, "utf8").split("\n").filter(Boolean).map(l => JSON.parse(l));
const enc = new Map<string, { label: string; process: string; cb: string }>();
const cb = new Map<string, { s: number; e: number; thread: string }>();
for (const r of rows("metal-application-encoders-list")) {
  const label = String(r["encoder-label"] ?? "").replace(/\.step\d+/g, ".stepN").replace(/Dawn_(Compute|Render)PassEncoder_?/g, "");
  const id = String(r["cmdbuffer-id"]); enc.set(String(r["encoder-id"]), { label, process: String(r.process ?? ""), cb: id });
  const s = timestampMicroseconds(r.start), e = s + durationMicroseconds(r.duration); const c = cb.get(id) ?? { s, e, thread: String(r.thread) };
  c.s = Math.min(c.s, s); c.e = Math.max(c.e, e); cb.set(id, c);
}
const tally = new Map<string, number>(); for (const e of enc.values()) if (!/Chrome|WindowServer|kernel/.test(e.process)) tally.set(e.process, (tally.get(e.process) ?? 0) + 1);
const pid = [...tally].sort((a, b) => b[1] - a[1])[0][0];
const all = rows("metal-gpu-intervals").map(r => ({ e: enc.get(String(r["encoder-id"])), proc: String(r.process ?? ""), start: timestampMicroseconds(r.start), dur: durationMicroseconds(r.duration) }));
const iv = all.filter(i => i.e && i.e.process === pid).sort((a, b) => a.start - b.start);
const others = all.filter(i => !(i.e && i.e.process === pid)).sort((a, b) => a.start - b.start);
const steps = iv.filter(i => i.e!.label === "nb-brick.stepN.part2");
const t1 = steps.at(-1)!.start, t0 = steps[0].start, from = t1 - (t1 - t0) * fraction;
const win = iv.filter(i => i.start >= from && i.start <= t1);
const frames = new Set(win.filter(i => i.e!.label === "nb-brick.stepN.part2").map(i => i.start)).size;
const short = (s: string) => s.split(" & ")[0].slice(0, 48) || "(unlabelled)";
let end = win[0].start, prev = win[0];
const pairs = new Map<string, { n: number; gap: number; beforeEncode: number; encoding: number; afterCommit: number; otherBusy: number }>();
let total = 0;
const otherBusyIn = (a: number, b: number) => { let t = 0; for (const o of others) { if (o.start > b) break; const s = Math.max(a, o.start), e = Math.min(b, o.start + o.dur); if (e > s) t += e - s; } return t; };
for (const i of win) {
  if (i.start - end > minGap) {
    const gap = i.start - end; total += gap; const c = cb.get(i.e!.cb)!;
    // Gap split: CPU hadn't started encoding the next command buffer / was encoding it / it was committed and waiting.
    const beforeEncode = Math.max(0, Math.min(i.start, c.s) - end), encoding = Math.max(0, Math.min(i.start, c.e) - Math.max(end, c.s));
    const afterCommit = gap - beforeEncode - encoding;
    const k = `${short(prev.e!.label)}  ->  ${short(i.e!.label)}`;
    const p = pairs.get(k) ?? { n: 0, gap: 0, beforeEncode: 0, encoding: 0, afterCommit: 0, otherBusy: 0 };
    p.n++; p.gap += gap; p.beforeEncode += beforeEncode; p.encoding += encoding; p.afterCommit += afterCommit; p.otherBusy += otherBusyIn(end, i.start); pairs.set(k, p);
  }
  if (i.start + i.dur > end) { end = i.start + i.dur; prev = i; }
}
const f = (x: number) => (x / frames / 1000).toFixed(3).padStart(6);
console.log(`frames ${frames}; idle (gaps > ${minGap} us) ${f(total)} ms/frame. columns: gap | CPU not yet encoding next | encoding | committed, not started | other-process GPU busy in gap | gaps/frame`);
for (const [k, p] of [...pairs].sort((a, b) => b[1].gap - a[1].gap).slice(0, Number(process.env.TOP ?? 14)))
  console.log(`${f(p.gap)} ${f(p.beforeEncode)} ${f(p.encoding)} ${f(p.afterCommit)} ${f(p.otherBusy)} ${(p.n / frames).toFixed(2).padStart(5)}  ${k}`);
