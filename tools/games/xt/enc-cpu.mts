// CPU encode duration per encoder of the render command buffer (the one holding "Extract water isosurface"), p50 by position.
import { readFileSync } from "node:fs";
const dir = process.argv[2];
const ms = (s: string) => { const [v, u] = s.split(" "); const x = parseFloat(v.replace(/,/g, "")); return u === "µs" ? x / 1e3 : u === "ms" ? x : u === "s" ? x * 1e3 : u === "ns" ? x / 1e6 : x; };
const enc = readFileSync(`${dir}/metal-application-encoders-list.ndjson`, "utf8").trim().split("\n").map((l) => JSON.parse(l)).filter((e) => e.process?.startsWith("worker.sh"));
const cbs = new Map<string, any[]>();
for (const e of enc) { if (!cbs.has(e["cmdbuffer-id"])) cbs.set(e["cmdbuffer-id"], []); cbs.get(e["cmdbuffer-id"])!.push(e); }
const render = [...cbs.values()].filter((l) => l.some((e) => e["encoder-label"].includes("Extract water isosurface")));
const tot: number[] = [], first: number[] = [], iso: number[] = [], rest: number[] = [];
for (const l of render) { const d = l.map((e) => ms(e.duration)); tot.push(d.reduce((a, b) => a + b, 0)); first.push(d[0]);
  const k = l.findIndex((e) => e["encoder-label"].includes("Extract water")); iso.push(d.slice(0, k + 1).reduce((a, b) => a + b, 0)); rest.push(d.slice(k + 1).reduce((a, b) => a + b, 0)); }
const med = (a: number[]) => { const s = [...a].sort((x, y) => x - y); return s[s.length >> 1].toFixed(3); };
console.log(`render cbs ${render.length}; CPU encode p50 total ${med(tot)}, first encoder ${med(first)}, through isosurface ${med(iso)}, after ${med(rest)}`);
