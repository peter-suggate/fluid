// crops.mts <before.png> <after.png> <out.png>: before | after | |diff| x32 side by side; prints the differing pixel count.
import sharp from "sharp";
const [, , A, B, O] = process.argv;
const read = async (f: string) => { const { data, info } = await sharp(f).removeAlpha().raw().toBuffer({ resolveWithObject: true }); return { data, w: info.width, h: info.height }; };
const a = await read(A), b = await read(B), w = a.w, h = a.h, gap = 4, out = Buffer.alloc((3 * w + 2 * gap) * h * 3, 0);
let n = 0;
for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = (y * w + x) * 3; let diff = false;
  for (let c = 0; c < 3; c++) { const o = (y * (3 * w + 2 * gap) + x) * 3 + c, d = Math.abs(a.data[i + c] - b.data[i + c]); if (d) diff = true;
    out[o] = a.data[i + c]; out[o + (w + gap) * 3] = b.data[i + c]; out[o + 2 * (w + gap) * 3] = Math.min(255, d * 32); }
  if (diff) n++; }
await sharp(out, { raw: { width: 3 * w + 2 * gap, height: h, channels: 3 } }).png().toFile(O);
console.log(`${O}: ${n} px differ`);
