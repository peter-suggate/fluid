/** Bake the native FVX material and normal field from the same metre-space shapes
 * that the scenes sample for collision. Run npm run generate:assets afterwards. */
import { mkdirSync, writeFileSync } from "node:fs";
import { gzipSync } from "node:zlib";
import { resolve } from "node:path";
import {
  causewayField,
  iceVault,
  sandMould,
  wellField,
  type LandscapeField,
} from "../../lib/core/water-in-motion/landscape-fields";
import type { MeshVolumeHeader } from "../../lib/core/imported-assets/mesh-volume";

const output = resolve("public/assets/water-in-motion");
mkdirSync(output, { recursive: true });
function oct16(x: number, y: number, z: number) {
  const length = Math.abs(x) + Math.abs(y) + Math.abs(z);
  if (length === 0) return 0;
  x /= length;
  y /= length;
  if (z < 0) {
    const xx = x;
    x = (1 - Math.abs(y)) * Math.sign(x || 1);
    y = (1 - Math.abs(xx)) * Math.sign(y || 1);
  }
  return (Math.round((x * 0.5 + 0.5) * 65535) | (Math.round((y * 0.5 + 0.5) * 65535) << 16)) >>> 0;
}
function bake(field: LandscapeField) {
  const h = field.pitch,
    band = 3 * h;
  const origin: [number, number, number] = [-field.width / 2 - 2 * h, -2 * h, -field.depth / 2 - 2 * h];
  const dims = [field.width, field.height, field.depth].map((n) => 8 * Math.ceil((n / h + 4) / 8)) as [
    number,
    number,
    number,
  ];
  const [nx, ny, nz] = dims,
    sy = nx + 1,
    sz = sy * (ny + 1),
    count = sz * (nz + 1);
  const distance = new Float32Array(count),
    normals = new Uint32Array(count),
    material = new Uint16Array(count);
  for (let k = 0; k <= nz; k++)
    for (let j = 0; j <= ny; j++)
      for (let i = 0; i <= nx; i++) {
        const at = i + j * sy + k * sz,
          x = origin[0] + i * h,
          y = origin[1] + j * h,
          z = origin[2] + k * h;
        distance[at] = field.distance(x, y, z);
        material[at] = 1 + field.pigment(x, y, z);
      }
  for (let k = 1; k < nz; k++)
    for (let j = 1; j < ny; j++)
      for (let i = 1; i < nx; i++) {
        const at = i + j * sy + k * sz;
        normals[at] = oct16(
          distance[at + 1]! - distance[at - 1]!,
          distance[at + sy]! - distance[at - sy]!,
          distance[at + sz]! - distance[at - sz]!,
        );
      }
  const bricks: Buffer[] = [];
  for (let k = 0; k < nz; k += 8)
    for (let j = 0; j < ny; j += 8)
      for (let i = 0; i < nx; i += 8) {
        let needed = false;
        for (let z = 0; z <= 8 && !needed; z++)
          for (let y = 0; y <= 8 && !needed; y++)
            for (let x = 0; x <= 8; x++) {
              if (distance[i + x + (j + y) * sy + (k + z) * sz]! <= band) {
                needed = true;
                break;
              }
            }
        if (!needed) continue;
        const buf = Buffer.alloc(12 + 729 * 16);
        [i, j, k].forEach((v, a) => buf.writeInt32LE(v, 4 * a));
        for (let z = 0, n = 12; z <= 8; z++)
          for (let y = 0; y <= 8; y++)
            for (let x = 0; x <= 8; x++, n += 16) {
              const at = i + x + (j + y) * sy + (k + z) * sz;
              buf.writeFloatLE(Math.max(-band, Math.min(band, distance[at]!)), n);
              buf.writeUInt32LE(normals[at]!, n + 4);
              buf.writeUInt32LE(normals[at]!, n + 8);
              buf.writeUInt32LE(material[at]!, n + 12);
            }
        bricks.push(buf);
      }
  const header: MeshVolumeHeader = {
    version: 1,
    units: "metres",
    upAxis: "Y",
    asset: field.asset,
    origin,
    dimensions: dims,
    cellSize: h,
    bandWidth: band,
    brickCount: bricks.length,
    brickCells: 8,
    nodeStrideBytes: 16,
    materials: field.materials,
  };
  const json = JSON.stringify(header),
    padded = json.padEnd(Math.ceil(json.length / 4) * 4);
  const prefix = Buffer.alloc(8);
  prefix.write("FVX1");
  prefix.writeUInt32LE(padded.length, 4);
  writeFileSync(
    resolve("lib/core/imported-assets/metadata", field.asset + "-volume.json"),
    JSON.stringify(header, null, 2) + "\n",
  );
  writeFileSync(
    resolve(output, field.asset + ".fvx.gz"),
    gzipSync(Buffer.concat([prefix, Buffer.from(padded), ...bricks]), { level: 6 }),
  );
  console.log(field.asset, bricks.length, "bricks");
}
for (const field of [sandMould, iceVault, causewayField, wellField]) bake(field);
