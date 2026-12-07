// Dawn's indirect-draw validation in the render command buffer: per command buffer holding a render pass, the
// unlabelled Blit (its WriteBuffer) and unlabelled Compute encoders (a validation pass each, one per indirect buffer a
// render pass reads), their count before each labelled render pass and their CPU encode time; medians over the frames.
//   node --import tsx tools/games/xt/validation.mts <capture dir>
import { readFileSync } from "node:fs";
import { durationMicroseconds } from "../../xctrace-trace-tables";
const dir = process.argv[2]!;
const rows = readFileSync(`${dir}/metal-application-encoders-list.ndjson`, "utf8").split("\n").filter(Boolean).map(l => JSON.parse(l));
const cbs = new Map<string, { label: string; us: number }[]>();
for (const r of rows) {
  const label = String(r["encoder-label"] ?? "");
  (cbs.get(r["cmdbuffer-id"]) ?? cbs.set(r["cmdbuffer-id"], []).get(r["cmdbuffer-id"])!).push({ label, us: durationMicroseconds(String(r.duration)) });
}
const unlabelled = (l: string) => /^Blit Command \d+$/.test(l) || l === "Dawn_ComputePassEncoder";
const per: number[] = [], perUs: number[] = [], before = new Map<string, number[]>();
for (const enc of cbs.values()) {
  if (!enc.some(e => e.label.startsWith("Dawn_RenderPassEncoder"))) continue;
  let n = 0, us = 0, run = 0;
  for (const e of enc) {
    if (unlabelled(e.label) && e.label !== "Blit Command 0") { n++; us += e.us; if (e.label === "Dawn_ComputePassEncoder") run++; continue; }
    if (e.label.startsWith("Dawn_RenderPassEncoder") && run) {
      const k = e.label.replace(/Dawn_RenderPassEncoder_?/g, "").slice(0, 70); (before.get(k) ?? before.set(k, []).get(k)!).push(run);
    }
    run = 0;
  }
  per.push(n); perUs.push(us);
}
const med = (v: number[]) => { const s = [...v].sort((a, b) => a - b); return s[s.length >> 1] ?? 0; };
console.log(`render cbs ${per.length}: unlabelled encoders p50 ${med(per)} a cb, their CPU encode p50 ${(med(perUs) / 1000).toFixed(3)} ms`);
for (const [k, v] of [...before].sort((a, b) => med(b[1]) - med(a[1]))) console.log(`  ${String(med(v)).padStart(3)} validation passes before ${k} (n=${v.length})`);
