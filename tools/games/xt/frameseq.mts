// One frame's command buffers in GPU order: GPU start / end and CPU encode span (ms, from the frame's step part 2
// start), with each buffer's encoders. FRAME picks the step (default the middle one).
//   node --import tsx tools/games/xt/frameseq.mts <capture dir>
import { readFileSync } from "node:fs";
import { durationMicroseconds, timestampMicroseconds } from "../../xctrace-trace-tables";
const dir = process.argv[2];
const rows = (f: string) => readFileSync(`${dir}/${f}.ndjson`, "utf8").split("\n").filter(Boolean).map(l => JSON.parse(l));
const enc = new Map<string, { label: string; process: string; cb: string }>();
const cbs = new Map<string, { s: number; e: number; labels: string[]; g0: number; g1: number }>();
for (const r of rows("metal-application-encoders-list")) {
  const label = String(r["encoder-label"] ?? "").replace(/\.step\d+/g, ".stepN").replace(/Dawn_(Compute|Render)PassEncoder_?/g, "").split(" & ")[0].slice(0, 40) || "(unlabelled)";
  const id = String(r["cmdbuffer-id"]), s = timestampMicroseconds(r.start), e = s + durationMicroseconds(r.duration);
  enc.set(String(r["encoder-id"]), { label, process: String(r.process ?? ""), cb: id });
  const c = cbs.get(id) ?? { s, e, labels: [], g0: Infinity, g1: -Infinity }; c.s = Math.min(c.s, s); c.e = Math.max(c.e, e); c.labels.push(label); cbs.set(id, c);
}
const tally = new Map<string, number>(); for (const e of enc.values()) if (!/Chrome|WindowServer|kernel/.test(e.process)) tally.set(e.process, (tally.get(e.process) ?? 0) + 1);
const pid = [...tally].sort((a, b) => b[1] - a[1])[0][0];
for (const r of rows("metal-gpu-intervals")) { const e = enc.get(String(r["encoder-id"])); if (!e || e.process !== pid) continue;
  const c = cbs.get(e.cb)!, s = timestampMicroseconds(r.start); c.g0 = Math.min(c.g0, s); c.g1 = Math.max(c.g1, s + durationMicroseconds(r.duration)); }
const ordered = [...cbs.values()].filter(c => Number.isFinite(c.g0)).sort((a, b) => a.g0 - b.g0);
const stepIdx = ordered.map((c, i) => c.labels.includes("nb-brick.stepN.part2") ? i : -1).filter(i => i >= 0);
const k = Number(process.env.FRAME ?? Math.floor(stepIdx.length / 2)), a = stepIdx[k], b = stepIdx[k + 1] ?? ordered.length;
const z = ordered[a].g0;
for (let i = Math.max(0, a - 3); i <= b; i++) { const c = ordered[i]; const l: string[] = []; for (const x of c.labels) if (l.at(-1) !== x) l.push(x);
  console.log(`gpu ${((c.g0 - z) / 1e3).toFixed(2).padStart(7)}..${((c.g1 - z) / 1e3).toFixed(2).padStart(6)}  cpu ${((c.s - z) / 1e3).toFixed(2).padStart(7)}..${((c.e - z) / 1e3).toFixed(2).padStart(6)}  ${l.length > 6 ? [...l.slice(0, 3), `...(${l.length})`, ...l.slice(-2)].join(" | ") : l.join(" | ")}`); }
