// pp-join.mts <dirA> <dirB> ...: per-pass ms/frame (Compute+Fragment, channels.mts) side by side; passes over 0.03 ms.
import { execFileSync } from "node:child_process";
const dirs = process.argv.slice(2), table = new Map<string, number[]>(), heads: string[] = [];
dirs.forEach((d, k) => { const out = execFileSync("node", ["--import", "tsx", `${import.meta.dirname}/channels.mts`, d], { encoding: "utf8", maxBuffer: 1 << 26 }).split("\n");
  heads.push(out[0]!); for (const l of out.slice(1)) { const m = l.match(/^\s*([\d.]+)\s+V\s+[\d.]+\s+(.*)$/); if (!m) continue;
    const key = m[2]!.slice(0, 90); (table.get(key) ?? table.set(key, dirs.map(() => 0)).get(key)!)[k] = +m[1]!; } });
heads.forEach((h, k) => console.log(`${dirs[k]!.split("/").pop()}: ${h}`));
console.log(`| Pass | ${dirs.map(d => d.split("/").pop()).join(" | ")} |`);
for (const [k, v] of [...table].sort((a, b) => b[1][0]! - a[1][0]!)) if (Math.max(...v) >= 0.03) console.log(`| ${k} | ${v.map(x => x.toFixed(3)).join(" | ")} |`);
