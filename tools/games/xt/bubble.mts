// The post-step bubble of a pipelined frame: from the step's part2 end on the GPU to the next render's first command
// buffer (the one holding "Extract water isosurface"): CPU encode start, then GPU start. Per frame p50/mean/p90.
//   node --import tsx tools/games/xt/bubble.mts <capture dir>
import { readFileSync } from "node:fs";
import { durationMicroseconds, timestampMicroseconds } from "../../xctrace-trace-tables";
const dir = process.argv[2];
const rows = (f: string) => readFileSync(`${dir}/${f}.ndjson`, "utf8").split("\n").filter(Boolean).map(l => JSON.parse(l));
const enc = new Map<string, { label: string; process: string; cb: string }>();
const cb = new Map<string, { s: number; labels: string[] }>();
for (const r of rows("metal-application-encoders-list")) {
  const label = String(r["encoder-label"] ?? "").replace(/\.step\d+/g, ".stepN").replace(/Dawn_(Compute|Render)PassEncoder_?/g, "");
  const id = String(r["cmdbuffer-id"]); enc.set(String(r["encoder-id"]), { label, process: String(r.process ?? ""), cb: id });
  const s = timestampMicroseconds(r.start); const c = cb.get(id) ?? { s, labels: [] }; c.s = Math.min(c.s, s); c.labels.push(label); cb.set(id, c);
}
const tally = new Map<string, number>(); for (const e of enc.values()) if (!/Chrome|WindowServer|kernel/.test(e.process)) tally.set(e.process, (tally.get(e.process) ?? 0) + 1);
const pid = [...tally].sort((a, b) => b[1] - a[1])[0]![0];
const gpu = new Map<string, { s: number; e: number }>();
for (const r of rows("metal-gpu-intervals")) { const e = enc.get(String(r["encoder-id"])); if (!e || e.process !== pid) continue;
  const s = timestampMicroseconds(r.start), t = s + durationMicroseconds(r.duration); const x = gpu.get(e.cb) ?? { s, e: t }; x.s = Math.min(x.s, s); x.e = Math.max(x.e, t); gpu.set(e.cb, x); }
const ids = [...gpu.keys()];
const part2 = ids.filter(id => cb.get(id)?.labels.includes("nb-brick.stepN.part2")).map(id => gpu.get(id)!.e).sort((a, b) => a - b);
const renders = ids.filter(id => cb.get(id)?.labels.some(l => /Extract water isosurface/.test(l))).map(id => ({ cpu: cb.get(id)!.s, gpu: gpu.get(id)!.s })).sort((a, b) => a.gpu - b.gpu);
const cpuLag: number[] = [], gpuLag: number[] = [];
for (const end of part2) { const r = renders.find(x => x.gpu >= end); if (!r || r.gpu - end > 30000) continue; cpuLag.push((r.cpu - end) / 1000); gpuLag.push((r.gpu - end) / 1000); }
const st = (v: number[]) => { const s = [...v].sort((a, b) => a - b); return { p50: +s[s.length >> 1]!.toFixed(3), mean: +(v.reduce((a, b) => a + b, 0) / v.length).toFixed(3), p90: +s[Math.floor(0.9 * s.length)]!.toFixed(3), n: v.length }; };
console.log("BUBBLE", JSON.stringify({ dir, "part2 end -> render CPU encode start": st(cpuLag), "part2 end -> render GPU start": st(gpuLag) }));
