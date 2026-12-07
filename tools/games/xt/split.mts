// Step vs render GPU busy per frame (part2 to part2), from one capture. A command buffer is "step" when any of its
// encoders is an nb-brick label, else "render". Busy = union of that class's GPU intervals; reports p50 and mean.
import { readFileSync } from "node:fs";
import { durationMicroseconds, timestampMicroseconds } from "../../xctrace-trace-tables";
const dir = process.argv[2];
const rows = (f: string) => readFileSync(`${dir}/${f}.ndjson`, "utf8").split("\n").filter(Boolean).map(l => JSON.parse(l));
const enc = new Map<string, { label: string; process: string; cb: string }>(); const cbStep = new Map<string, boolean>();
for (const r of rows("metal-application-encoders-list")) { const label = String(r["encoder-label"] ?? "").replace(/\.step\d+/g, ".stepN").replace(/Dawn_(Compute|Render)PassEncoder_?/g, ""); const cb = String(r["cmdbuffer-id"]);
  enc.set(String(r["encoder-id"]), { label, process: String(r.process ?? ""), cb }); if (/^nb-brick/.test(label)) cbStep.set(cb, true); }
const tally = new Map<string, number>(); for (const e of enc.values()) if (!/Chrome|WindowServer|kernel/.test(e.process)) tally.set(e.process, (tally.get(e.process) ?? 0) + 1);
const pid = [...tally].sort((a, b) => b[1] - a[1])[0][0];
const iv = rows("metal-gpu-intervals").map(r => ({ e: enc.get(String(r["encoder-id"])), s: timestampMicroseconds(r.start), d: durationMicroseconds(r.duration) })).filter(i => i.e && i.e.process === pid).sort((a, b) => a.s - b.s);
const anchors = [...new Set(iv.filter(i => i.e!.label === "nb-brick.stepN.part2").map(i => i.s))];
const union = (xs: { s: number; e: number }[]) => { xs.sort((a, b) => a.s - b.s); let t = 0, cs = -1, ce = -1; for (const x of xs) { if (x.s > ce) { if (ce > cs) t += ce - cs; cs = x.s; ce = x.e; } else ce = Math.max(ce, x.e); } if (ce > cs) t += ce - cs; return t / 1000; };
const fr: { wall: number; step: number; render: number; all: number }[] = [];
for (let k = 1; k + 1 < anchors.length; k++) { const a = anchors[k], b = anchors[k + 1]; const st: any[] = [], rd: any[] = [];
  for (const i of iv) { if (i.s < a || i.s >= b) continue; (cbStep.get(i.e!.cb) ? st : rd).push({ s: i.s, e: Math.min(i.s + i.d, b) }); }
  fr.push({ wall: (b - a) / 1000, step: union(st), render: union(rd), all: union([...st, ...rd]) }); }
const p = (k: keyof typeof fr[0], q = 0.5) => { const v = fr.map(f => f[k]).sort((x, y) => x - y); return v[Math.floor(q * (v.length - 1))].toFixed(2); };
const mean = (k: keyof typeof fr[0]) => (fr.reduce((t, f) => t + f[k], 0) / fr.length).toFixed(2);
console.log(`${dir.split("/").at(-1)}: frames ${fr.length} | wall p50 ${p("wall")} | busy p50 ${p("all")} mean ${mean("all")} | step p50 ${p("step")} mean ${mean("step")} p90 ${p("step", 0.9)} | render p50 ${p("render")} mean ${mean("render")} p90 ${p("render", 0.9)}`);
