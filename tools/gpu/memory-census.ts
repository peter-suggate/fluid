/**
 * Live GPU allocation census for Node (Dawn) harnesses: every buffer and texture created minus those destroyed, by
 * label, with the peak. Use it to attribute GPU memory to a feature. fluid-gpu-run's "GPU memory in use" figure can't do
 * that: it is the machine's IOAccelerator total, sampled once a second, and on two identical 120-tick Broadside runs it
 * read 9.60 and 2.96 GB while the census read 1267 and 1370 MiB.
 *
 *   const dawn = await import(webgpuModule); Object.assign(globalThis, dawn.globals);
 *   const census = installGpuMemoryCensus(globalThis);   // before the device creates anything
 *   ...
 *   console.log(census.report());
 *
 * Numeric runs in labels are folded ("slot 3" and "slot 4" count as "slot #"). Texture bytes are an estimate: width x
 * height x depth x a per-format size x samples, x 4/3 when mipmapped. Objects dropped without destroy() still count
 * (Dawn frees them at garbage collection), so "end" is an upper bound.
 */
export interface GpuMemoryCensus {
  /** Live bytes now. */
  readonly live: () => number;
  /** The largest live total seen. */
  readonly peak: () => number;
  /** Live bytes by "buf|tex label", largest first. */
  readonly byLabel: () => [string, number][];
  /** A printable summary: peak, live, and the top `n` labels. */
  readonly report: (n?: number) => string;
}

const bytesPerTexel = (format: string): number =>
  /rgba32/.test(format) ? 16 : /rgba16|rg32/.test(format) ? 8 : /rg16|32|bgra8|rgba8|depth24|rgb10/.test(format) ? 4 : /r16|rg8/.test(format) ? 2 : /r8/.test(format) ? 1 : 4;

export function installGpuMemoryCensus(globals: Record<string, any>): GpuMemoryCensus {
  const live = new Map<object, { key: string; bytes: number }>();
  let total = 0, peak = 0;
  const add = (o: object, kind: string, label: string | undefined, bytes: number) => {
    live.set(o, { key: `${kind} ${(label ?? '(none)').replace(/\d+/g, '#')}`, bytes });
    total += bytes; if (total > peak) peak = total;
  };
  const drop = (o: object) => { const v = live.get(o); if (v) { total -= v.bytes; live.delete(o); } };
  const D = globals.GPUDevice.prototype, B = globals.GPUBuffer.prototype, T = globals.GPUTexture.prototype;
  const createBuffer = D.createBuffer, createTexture = D.createTexture, destroyBuffer = B.destroy, destroyTexture = T.destroy;
  D.createBuffer = function (d: GPUBufferDescriptor) { const b = createBuffer.call(this, d); add(b, 'buf', d.label, d.size); return b; };
  D.createTexture = function (d: GPUTextureDescriptor) {
    const t = createTexture.call(this, d), s = d.size as any;
    const [w, h, z]: number[] = Symbol.iterator in Object(s) ? [...(s as Iterable<number>)] : [s.width, s.height, s.depthOrArrayLayers];
    add(t, 'tex', d.label, (w ?? 1) * (h ?? 1) * (z ?? 1) * bytesPerTexel(String(d.format)) * (d.sampleCount ?? 1) * ((d.mipLevelCount ?? 1) > 1 ? 4 / 3 : 1));
    return t;
  };
  B.destroy = function () { drop(this); return destroyBuffer.call(this); };
  T.destroy = function () { drop(this); return destroyTexture.call(this); };
  const byLabel = () => {
    const m = new Map<string, number>();
    for (const v of live.values()) m.set(v.key, (m.get(v.key) ?? 0) + v.bytes);
    return [...m].sort((a, b) => b[1] - a[1]);
  };
  const mib = (b: number) => (b / 2 ** 20).toFixed(2);
  return {
    live: () => total, peak: () => peak, byLabel,
    report: (n = 40) => [`GPU memory census: peak ${mib(peak)} MiB, live ${mib(total)} MiB in ${live.size} objects`,
      ...byLabel().slice(0, n).map(([k, v]) => `  ${mib(v).padStart(9)} MiB  ${k}`)].join('\n'),
  };
}
