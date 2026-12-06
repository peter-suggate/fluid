// Thin sheets in the drawn water surface (lib/core/water-thin-sheets.ts): the water pipeline contours a nodal phi
// field dilated by WATER_THIN_SHEET_DILATION cells, so liquid one vertex layer thick (a sheet, a stream thinner than a
// cell) is drawn, then moves each vertex back onto the field's trilinear zero set. These analytic nodal fields check
// that thin liquid is drawn where it is, thick water and wide air gaps stay where they are, the mesh stays closed, and
// the switch (setThinSheets) is live: the same pipeline draws the undilated contour with it off.
import { GPU_RIGID_BODY_CAPACITY } from "../lib/core/rigid-capacity";
import test from "node:test";
import assert from "node:assert/strict";
import { withUniformDevice } from "./helpers/uniform-geometric";
import { RasterWaterPipeline } from "../lib/core/webgpu-water-pipeline";

const N = 17, H = 0.1, C = N * H;

/** Open edges (used by one triangle, welded at 1e-4 m) whose ends are not both on one container face. */
function openEdgesOffRim(v: Float32Array): number {
  const key = (i: number) => [0, 1, 2].map(a => Math.round(v[8 * i + a]! / 1e-4)).join(",");
  const id = new Map<string, number>(), at: number[] = [], pts: number[][] = [];
  for (let i = 0; i < v.length / 8; i++) { const k = key(i); if (!id.has(k)) { id.set(k, pts.length); pts.push([v[8 * i]!, v[8 * i + 1]!, v[8 * i + 2]!]); } at.push(id.get(k)!); }
  const count = new Map<string, number>();
  for (let t = 0; t + 2 < at.length; t += 3) {
    const [a, b, c] = [at[t]!, at[t + 1]!, at[t + 2]!];
    if (a === b || b === c || a === c) continue;
    for (const [i, j] of [[a, b], [b, c], [c, a]] as const) { const k = `${Math.min(i, j)},${Math.max(i, j)}`; count.set(k, (count.get(k) ?? 0) + 1); }
  }
  const lo = [-C / 2, 0, -C / 2], hi = [C / 2, C, C / 2];
  const face = (p: number[], q: number[]) => [0, 1, 2].some(a => [lo[a]!, hi[a]!].some(x => Math.abs(p[a]! - x) < 1e-5 && Math.abs(q[a]! - x) < 1e-5));
  let off = 0;
  for (const [k, c] of count) { if (c !== 1) continue; const [i, j] = k.split(",").map(Number) as [number, number]; if (!face(pts[i]!, pts[j]!)) off++; }
  return off;
}

test("thin sheets: a sheet and a stream thinner than a cell are drawn at their surface; thick water and a wide air gap stay put; the mesh closes; the switch is live", { skip: !process.env.WEBGPU_NODE_MODULE }, async () => {
  await withUniformDevice("water thin sheets", async device => {
    const uniform = device.createBuffer({ size: 432, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const bodies = device.createBuffer({ size: GPU_RIGID_BODY_CAPACITY * 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.UNIFORM });
    const water = new RasterWaterPipeline(device, "rgba8unorm", uniform, bodies);
    const textures: GPUTexture[] = [];
    try {
      await water.initialize();
      water.setThinSheets(true);
      const words = new Float32Array(108); words.set([C, C, C, 0], 12); words.set([N, N, N, 1], 20);
      device.queue.writeBuffer(uniform, 0, words);
      // phi in cells at nodal vertex coordinates (vertex v sits at world (-C/2, 0, -C/2) + v h).
      const cylinder = { y: 9, z: 8, r: 0.4 }, n = [0.25, 1, -0.15].map((x, _, a) => x / Math.hypot(...a));
      const shapes: Record<string, (x: number, y: number, z: number) => number> = {
        sheet: (_x, y) => Math.abs(y - 8) - 0.15,
        stream: (_x, y, z) => Math.hypot(y - cylinder.y, z - cylinder.z) - cylinder.r,
        tilted: (x, y, z) => n[0]! * (x - 8.5) + n[1]! * (y - 6.3) + n[2]! * (z - 8.5),
        gap: (_x, y) => 1.25 - Math.abs(y - 8.2),
      };
      const mesh = async (shape: string) => {
        const size = N + 1, data = new Float32Array(size ** 3), f = shapes[shape]!;
        for (let z = 0; z < size; z++) for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) data[x + size * (y + size * z)] = f(x, y, z) * H;
        const field = device.createTexture({ dimension: "3d", size: [size, size, size], format: "r32float", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
        textures.push(field); device.queue.writeTexture({ texture: field }, data, { bytesPerRow: size * 4, rowsPerImage: size }, [size, size, size]);
        water.setVolume(field);
        const enc = device.createCommandEncoder(); water.encodeDenseSurfaceExtractionForQA(enc, N, N, N, "full"); device.queue.submit([enc.finish()]);
        const m = await water.readDenseSurfaceExtractionForQA();
        assert.equal(m.vertexAllocator, m.vertexCount, `${shape}: the mesh fits`);
        assert.ok(m.vertices.every(Number.isFinite), `${shape}: the mesh is finite`);
        // Vertices off the container's faces, in vertex coordinates.
        const free: number[][] = [];
        for (let i = 0; i < m.vertexCount; i++) {
          const p = [m.vertices[8 * i]! + C / 2, m.vertices[8 * i + 1]!, m.vertices[8 * i + 2]! + C / 2];
          if (p.some(x => x < 1e-5 || x > C - 1e-5)) continue;
          free.push(p.map(x => x / H));
        }
        return { m, free };
      };
      const worst = (free: number[][], d: (p: number[]) => number) => Math.max(...free.map(d));
      // The nodal field's trilinear interpolant at a point in vertex coordinates (the surface the physics holds).
      const trilinear = (f: (x: number, y: number, z: number) => number, p: number[]) => {
        const i = p.map(Math.floor), t = p.map((v, a) => v - i[a]!); let s = 0;
        for (let k = 0; k < 8; k++) { const o = [k & 1, (k >> 1) & 1, k >> 2]; let w = 1; for (let a = 0; a < 3; a++) w *= o[a] ? t[a]! : 1 - t[a]!; s += w * f(i[0]! + o[0]!, i[1]! + o[1]!, i[2]! + o[2]!); }
        return s;
      };

      // A 0.3 h sheet on a vertex layer: no cell's mean phi is negative, so the undilated surface drew nothing.
      const sheet = await mesh("sheet");
      assert.ok(sheet.free.length > 4 * N * N, `sheet: both faces drawn (${sheet.free.length} free vertices)`);
      const sheetError = worst(sheet.free, p => Math.abs(Math.abs(p[1]! - 8) - 0.15));
      assert.ok(sheetError <= 0.02, `sheet: every vertex on a face (worst ${sheetError.toFixed(4)} h)`);
      assert.equal(sheet.free.filter(p => p[1]! > 8).length, sheet.free.filter(p => p[1]! < 8).length, "sheet: the two faces mirror");
      assert.equal(openEdgesOffRim(sheet.m.vertices), 0, "sheet: closed off the container's faces");
      // Switched off, the same pipeline draws the cell-mean contour (no cell's mean is negative: nothing); on, the sheet.
      water.setThinSheets(false);
      assert.equal((await mesh("sheet")).free.length, 0, "sheet, thin sheets off: the undilated contour draws nothing");
      water.setThinSheets(true);
      assert.equal((await mesh("sheet")).free.length, sheet.free.length, "sheet, thin sheets on again: drawn as before");

      // A 0.8 h stream along x, its axis on a vertex line: drawn, on the trilinear zero set of its vertices' phi, the
      // surface the level set holds (that interpolant cuts the cylinder's diagonals short, about 0.1 h: the
      // cylinder itself is only within 0.12 h).
      const stream = await mesh("stream");
      assert.ok(stream.free.length > 4 * N, `stream: drawn (${stream.free.length} free vertices)`);
      const streamPhi = worst(stream.free, p => Math.abs(trilinear(shapes.stream!, p)));
      const streamError = worst(stream.free, p => Math.abs(Math.hypot(p[1]! - cylinder.y, p[2]! - cylinder.z) - cylinder.r));
      console.log(`thin sheets, stream: worst |trilinear phi| ${streamPhi.toFixed(4)} h, worst distance to the cylinder ${streamError.toFixed(4)} h`);
      assert.ok(streamPhi <= 0.01, `stream: every vertex on the trilinear zero set (worst |phi| ${streamPhi.toFixed(4)} h)`);
      assert.ok(streamError <= 0.12, `stream: every vertex within 0.12 h of the cylinder (worst ${streamError.toFixed(4)} h)`);
      assert.equal(openEdgesOffRim(stream.m.vertices), 0, "stream: closed off the container's faces");

      // Thick water under a tilted plane (a linear field the trilinear interpolant holds exactly): every free vertex on
      // the plane, as the undilated surface drew it.
      const tilted = await mesh("tilted");
      const planeError = worst(tilted.free, p => Math.abs(shapes.tilted!(p[0]!, p[1]!, p[2]!)));
      assert.ok(tilted.free.length > N * N, "tilted: drawn");
      assert.ok(planeError <= 0.01, `tilted: every free vertex on the plane (worst ${planeError.toFixed(4)} h)`);
      assert.equal(openEdgesOffRim(tilted.m.vertices), 0, "tilted: closed off the container's faces");

      // A 2.5 h air gap between thick slabs stays open, both faces where they are.
      const gap = await mesh("gap");
      const gapError = worst(gap.free, p => Math.abs(Math.abs(p[1]! - 8.2) - 1.25));
      assert.ok(gap.free.filter(p => p[1]! > 8.2).length > N * N && gap.free.filter(p => p[1]! < 8.2).length > N * N, "gap: both faces drawn");
      assert.ok(gapError <= 0.01, `gap: every free vertex on a face (worst ${gapError.toFixed(4)} h)`);
      assert.equal(openEdgesOffRim(gap.m.vertices), 0, "gap: closed off the container's faces");
    } finally { water.destroy(); uniform.destroy(); bodies.destroy(); textures.forEach(t => t.destroy()); }
  });
});
