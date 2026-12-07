// Per-pass GPU ms per frame from an xctrace capture (capture.sh): GPU intervals joined to encoder labels on
// encoder-id, our process only, over the steady-state window (the last FRACTION of the labelled span).
// Frames = firings of ANCHOR (a once-per-frame encoder label, default the presented water composite).
import { readFileSync } from "node:fs";
import { durationMicroseconds, timestampMicroseconds } from "../../xctrace-trace-tables";
const dir = process.argv[2]; const fraction = Number(process.env.FRACTION ?? .5);
const rows = (f: string) => readFileSync(`${dir}/${f}.ndjson`, "utf8").split("\n").filter(Boolean).map(l => JSON.parse(l));
const encoders = new Map<string, { label: string; process: string }>();
for (const r of rows("metal-application-encoders-list")) encoders.set(String(r["encoder-id"]), { label: String(r["encoder-label"] ?? "").replace(/Dawn_(Compute|Render)PassEncoder_?/g, ""), process: String(r.process ?? "") });
const ours = new Map<string, number>(); for (const e of encoders.values()) if (!/Chrome|WindowServer|kernel/.test(e.process)) ours.set(e.process, (ours.get(e.process) ?? 0) + 1);
const pid = [...ours].sort((a, b) => b[1] - a[1])[0]?.[0]; if (!pid) throw new Error("no encoders of ours");
const iv = rows("metal-gpu-intervals").map(r => ({ start: timestampMicroseconds(r.start as string), dur: durationMicroseconds(r.duration as string), enc: encoders.get(String(r["encoder-id"])), channel: String(r["channel-name"] ?? "") }))
  .filter(i => i.enc && i.enc.process === pid);
iv.sort((a, b) => a.start - b.start);
const t0 = iv[0].start, t1 = iv.at(-1)!.start, from = t1 - (t1 - t0) * fraction;
const win = iv.filter(i => i.start >= from);
const anchor = process.env.ANCHOR;
const by = new Map<string, { ms: number; n: number; channel: string }>();
for (const i of win) { const k = i.enc!.label || "(unlabelled)"; const b = by.get(k) ?? { ms: 0, n: 0, channel: i.channel }; b.ms += i.dur / 1000; b.n++; by.set(k, b); }
const list = [...by].sort((a, b) => b[1].ms - a[1].ms);
const frames = anchor ? (by.get(anchor)?.n ?? 0) : Number(process.env.FRAMES ?? 0);
const busy = win.reduce((s, i) => s + i.dur, 0) / 1000;
console.log(`pid ${pid}; window ${((t1 - from) / 1e6).toFixed(2)} s, ${win.length} intervals, frames ${frames}, busy ${busy.toFixed(1)} ms`);
if (!frames) { for (const [k, b] of list.slice(0, 60)) console.log(`${b.n.toString().padStart(6)} ${b.ms.toFixed(1).padStart(9)} ${b.channel.slice(0, 8)} ${k.slice(0, 160)}`); process.exit(0); }
let cum = 0; console.log(`per frame: busy ${(busy / frames).toFixed(3)} ms`);
for (const [k, b] of list) { const per = b.ms / frames; cum += per; if (per < .02) continue; console.log(`${per.toFixed(3).padStart(7)} ${cum.toFixed(2).padStart(6)} x${(b.n / frames).toFixed(1).padStart(4)} ${b.channel.slice(0, 8).padEnd(8)} ${k.slice(0, 150)}`); }
