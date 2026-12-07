// CPU encode time per encoder label (Dawn's Metal encoding at queue.submit), per frame, inside the stepping window.
import { readFileSync } from "node:fs";
import { durationMicroseconds, timestampMicroseconds } from "../../xctrace-trace-tables";
const dir = process.argv[2];
const rows = readFileSync(`${dir}/metal-application-encoders-list.ndjson`, "utf8").split("\n").filter(Boolean).map(l => JSON.parse(l));
const lab = (r: any) => String(r["encoder-label"] ?? "").replace(/\.step\d+/g, ".stepN").replace(/Dawn_(Compute|Render)PassEncoder_?/g, "").replace(/^Blit Command \d+$/, "Blit");
const p2 = rows.filter(r => lab(r) === "nb-brick.stepN.part2").map(r => timestampMicroseconds(r.start));
const t1 = p2.at(-1)!, from = t1 - (t1 - p2[0]) * .5, frames = p2.filter(t => t >= from).length;
const by = new Map<string, number>(); let total = 0;
for (const r of rows) { const s = timestampMicroseconds(r.start); if (s < from || s > t1) continue; const d = durationMicroseconds(r.duration); total += d; by.set(lab(r), (by.get(lab(r)) ?? 0) + d); }
console.log(`frames ${frames}; CPU encode ${(total / frames / 1000).toFixed(2)} ms/frame`);
for (const [k, v] of [...by].sort((a, b) => b[1] - a[1]).slice(0, 10)) console.log(`${(v / frames / 1000).toFixed(3).padStart(6)}  ${k.slice(0, 110)}`);
