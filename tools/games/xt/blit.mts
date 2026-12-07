// Per render command buffer (the one holding "Extract water isosurface"): its encoders in order, with GPU ms.
import { readFileSync } from "node:fs";
const dir = process.argv[2];
const ms = (s: string) => { const [v, u] = s.split(" "); const x = parseFloat(v.replace(/,/g, "")); return u === "µs" ? x / 1e3 : u === "ms" ? x : u === "s" ? x * 1e3 : u === "ns" ? x / 1e6 : x; };
const enc = readFileSync(`${dir}/metal-application-encoders-list.ndjson`, "utf8").trim().split("\n").map((l) => JSON.parse(l)).filter((e) => e.process?.startsWith("worker.sh"));
const label = new Map<string, string>(), cbOf = new Map<string, string>(), idx = new Map<string, number>();
for (const e of enc) { label.set(e["encoder-id"], e["encoder-label"]); cbOf.set(e["encoder-id"], e["cmdbuffer-id"]); idx.set(e["encoder-id"], parseInt(e["encoder-label-indexed"].match(/^\[(\d+)\]/)?.[1] ?? "0")); }
const gpu = new Map<string, number>();
for (const l of readFileSync(`${dir}/metal-gpu-intervals.ndjson`, "utf8").trim().split("\n")) { const g = JSON.parse(l); if (!label.has(g["encoder-id"])) continue; if (g["channel-name"] === "Vertex") continue; gpu.set(g["encoder-id"], (gpu.get(g["encoder-id"]) ?? 0) + ms(g.duration)); }
const cbs = new Map<string, string[]>();
for (const [id, cb] of cbOf) { if (!cbs.has(cb)) cbs.set(cb, []); cbs.get(cb)!.push(id); }
const render = [...cbs.values()].filter((ids) => ids.some((i) => label.get(i)!.includes("Extract water isosurface")));
const agg = new Map<string, number[]>();
for (const ids of render) { ids.sort((a, b) => idx.get(a)! - idx.get(b)!); ids.forEach((id, k) => { const key = `${String(k).padStart(2)} ${label.get(id)!.slice(0, 110)}`; if (!agg.has(key)) agg.set(key, []); agg.get(key)!.push(gpu.get(id) ?? 0); }); }
console.log(`render cbs ${render.length}`);
const med = (a: number[]) => { const s = [...a].sort((x, y) => x - y); return s[s.length >> 1]; };
for (const [k, v] of [...agg].sort()) if (v.length > render.length / 4) console.log(k, `n=${v.length}`, `p50=${med(v).toFixed(3)}`, `mean=${(v.reduce((a, b) => a + b, 0) / v.length).toFixed(3)}`);
