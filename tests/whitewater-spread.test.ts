/**
 * Whitewater spread (webgpu-particle-overlay.ts PARTICLE_MOTION_SHEET, water-aeration.ts whitewaterSpread): a probe
 * of the Motion accumulation on synthetic records, no game. Each one is a saturated Motion sample (moving fast, no grid,
 * no gravity). A dense block is three layers deep, at two sphere radii; three isolated samples are far from everything.
 * The accumulation is drawn with the spread off and on, and its depth (alpha) is read back:
 * - the frame's total optical depth is kept: each sample's footprint integral does not depend on its width;
 * - the dense block (every footprint overlapped by at least a sheet's worth) is drawn bit for bit as before, so dense
 *   foam stays as white as it was;
 * - an isolated sample, overlapped by no other, is drawn sqrt(SHEET) times wider at 1/SHEET of the peak depth, also
 *   in front of a dense block of quiet records (no whitewater: they count for nothing).
 */
import assert from "node:assert/strict";
import { test } from "node:test";

const SIZE = 256;

test("GPU: whitewater spread keeps every sample's optical depth, leaves dense foam as it was and spreads sparse samples", {
  skip: !process.env.WEBGPU_NODE_MODULE,
}, async () => {
  const { withUniformDevice } = await import("./helpers/uniform-geometric");
  const { ParticleOverlay, PARTICLE_MOTION_SHEET } = await import("../lib/core/webgpu-particle-overlay");
  const { setWhitewaterSpread } = await import("../lib/core/water-aeration");
  await withUniformDevice("Whitewater spread", async device => {
    const radius = 0.01, stride = 8;
    // Tank-local positions (corner origin at x -1, y 0, z -1 for a 2 m container); the camera looks down -z from z 1.
    const records: number[][] = [];
    const block = { x: -0.3, y: 1.0, z: 0 };
    for (let k = 0; k < 3; k++) for (let j = 0; j < 8; j++) for (let i = 0; i < 8; i++) records.push([block.x + 2 * radius * i, block.y + 2 * radius * j, block.z - 2 * radius * k]);
    const lone = [[0.15, 1.15, 0], [0.25, 0.85, 0], [0.05, 0.8, 0]];
    records.push(...lone);
    const saturated = records.length;
    // Quiet records (at rest: no whitewater, no depth) in a dense block 0.3 m behind the first lone sample, covering
    // its screen position: they must not count as its neighbours (calm water under spray).
    for (let k = 0; k < 2; k++) for (let j = 0; j < 8; j++) for (let i = 0; i < 8; i++) records.push([0.195 - 0.07 + 2 * radius * i, 1.195 - 0.07 + 2 * radius * j, -0.3 - 2 * radius * k]);
    const data = new Float32Array(records.length * stride);
    records.forEach(([x, y, z], r) => data.set([x! + 1, y!, z! + 1, 1, r < saturated ? 100 : 0, 0, 0, 0], r * stride));
    const buffer = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(buffer, 0, data);
    const overlay = new ParticleOverlay(device, "rgba8unorm");
    await overlay.initialize();
    overlay.setSource({ buffer, strideFloats: stride, capacity: records.length, positionScale_m: [1, 1, 1], radius_m: radius });
    const camera = { position_m: [0, 1, 1] as const, forward: [0, 0, -1] as const, right: [1, 0, 0] as const, up: [0, 1, 0] as const, tanHalfFov: 0.5, aspect: 1 };
    const accumulate = async (on: boolean) => {
      setWhitewaterSpread(on);
      const encoder = device.createCommandEncoder();
      const view = overlay.encodeAccumulation(encoder, undefined, { camera, viewportWidth: SIZE, viewportHeight: SIZE, container_m: [2, 2, 2], depthNear_m: 0.01 });
      assert.ok(view, "the accumulation drew");
      const texture = (overlay as unknown as { motion: GPUTexture }).motion;
      const read = device.createBuffer({ size: SIZE * SIZE * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      encoder.copyTextureToBuffer({ texture }, { buffer: read, bytesPerRow: SIZE * 8 }, [SIZE, SIZE]);
      device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const halves = new Uint16Array(read.getMappedRange().slice(0));
      read.destroy();
      return { bits: halves, depth: Float32Array.from({ length: SIZE * SIZE }, (_, p) => half(halves[4 * p + 3]!)) };
    };
    try {
      const off = await accumulate(false), on = await accumulate(true);
      const sum = (d: Float32Array) => d.reduce((a, b) => a + b, 0);
      // Each lone sample's share of the frame, and the frame's whole: kept to rasterisation and float16 rounding.
      const total = { off: sum(off.depth), on: sum(on.depth) };
      assert.ok(Math.abs(total.on - total.off) < 0.01 * total.off, `total optical depth ${total.on} vs ${total.off}`);
      // The screen position of a world point (the camera looks down -z from z 1 with tan(fov/2) 0.5).
      const pixel = (x: number, y: number, z: number) => { const d = 1 - z; return [Math.floor(SIZE * (0.5 + 0.5 * x / (d * 0.5))), Math.floor(SIZE * (0.5 - 0.5 * (y - 1) / (d * 0.5)))] as const; };
      // The dense block, inset by a footprint from its edge: unchanged bit for bit.
      const [x0, y1] = pixel(block.x + 3 * radius, block.y + 3 * radius, 0), [x1, y0] = pixel(block.x + 11 * radius, block.y + 11 * radius, 0);
      let dense = 0;
      for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
        const p = 4 * (y * SIZE + x);
        for (let c = 0; c < 4; c++) assert.equal(on.bits[p + c], off.bits[p + c], `dense pixel ${x},${y} channel ${c}`);
        assert.ok(off.depth[y * SIZE + x]! > 1, `dense pixel ${x},${y} is opaque foam (depth ${off.depth[y * SIZE + x]})`);
        dense++;
      }
      assert.ok(dense > 100, `dense region ${dense} pixels`);
      // Each lone sample: its own window's total kept, its peak divided by SHEET, its footprint widened.
      const report: number[][] = [];
      for (const [x, y, z] of lone) {
        const [cx, cy] = pixel(x!, y!, z!), w = 16;
        const window = (d: Float32Array) => { let s = 0, peak = 0, covered = 0; for (let j = cy - w; j <= cy + w; j++) for (let i = cx - w; i <= cx + w; i++) { const v = d[j * SIZE + i]!; s += v; peak = Math.max(peak, v); if (v > 0) covered++; } return { s, peak, covered }; };
        const a = window(off.depth), b = window(on.depth);
        assert.ok(a.s > 0, `lone sample at ${x},${y} drew`);
        assert.ok(Math.abs(b.s - a.s) < 0.03 * a.s, `lone sample total ${b.s} vs ${a.s}`);
        assert.ok(Math.abs(b.peak / a.peak - 1 / PARTICLE_MOTION_SHEET) < 0.08, `lone sample peak ${b.peak} vs ${a.peak} (1/${PARTICLE_MOTION_SHEET} expected)`);
        assert.ok(b.covered > 3 * a.covered, `lone sample footprint ${b.covered} vs ${a.covered} pixels`);
        report.push([+(b.s / a.s).toFixed(4), +(b.peak / a.peak).toFixed(4), b.covered, a.covered]);
      }
      console.log("WHITEWATER_SPREAD", JSON.stringify({ total: { off: +total.off.toFixed(3), on: +total.on.toFixed(3) }, densePixels: dense, lone: report.map(([sum, peak, on, off]) => ({ sum, peak, pixels: [off, on] })) }));
    } finally {
      setWhitewaterSpread(true);
      overlay.destroy();
      buffer.destroy();
    }
  });
});

function half(h: number): number {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * f * 2 ** -24;
  if (e === 31) return f ? NaN : s * Infinity;
  return s * (1 + f / 1024) * 2 ** (e - 15);
}
