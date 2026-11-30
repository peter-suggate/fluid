/** The benches' shared timing pieces (tools/seep-bench.ts, tools/nbflip-gate-bench.ts):
 *
 * - `spread`: a sample's n, min, p10, median, p95, mean and max (a timing reports its floor next to its median: a
 *   contended run moves the median and the tail first, 2026-12-01).
 * - `appCadence`: the app's loop (the default mode). A 60 Hz clock (advancePresentationClock); each tick admits one
 *   step and its presentation when fewer than BROWSER_GPU_THROUGHPUT_DEPTH (2) are in flight, and a step retires on
 *   onSubmittedWorkDone. The frame time is the interval between successive retirements: what the app shows. A step
 *   the GPU finishes inside a tick still shows 16.7 ms; above that the frame is the GPU's step plus presentation.
 * - `PresentTimer`: the presentation's own GPU time, from timestamp writes on the compute passes of the solver's
 *   presentation command buffer (the encoder labelled "nb-brick.present": the brick engine's copy, its details and
 *   skin). The uniform engine has none: it reports n = 0.
 * - `gpuContention`: the runner's utilization sample (tools/gpu/fluid-gpu-guard.sh), recorded in every run's meta. */

export interface Spread { n: number; min: number | null; p10: number | null; median: number | null; p95: number | null; mean: number | null; max: number | null }

export function spread(values: readonly number[]): Spread {
  const s = [...values].sort((a, b) => a - b), n = s.length;
  const q = (p: number) => n ? s[Math.min(n - 1, Math.max(0, Math.ceil(n * p) - 1))]! : null;
  return { n, min: n ? s[0]! : null, p10: q(0.1), median: n ? n % 2 ? s[n >> 1]! : (s[n / 2 - 1]! + s[n / 2]!) / 2 : null, p95: q(0.95),
    mean: n ? s.reduce((a, b) => a + b, 0) / n : null, max: n ? s[n - 1]! : null };
}

/** The runner's sample before the command (FLUID_GPU_UTIL_BEFORE: "max mean s1 .. s5", percent) and its mode. */
export function gpuContention() {
  const text = process.env.FLUID_GPU_UTIL_BEFORE?.trim();
  const v = text ? text.split(/\s+/).map(Number) : [];
  return { runnerMode: process.env.FLUID_GPU_MODE ?? null, utilBefore: v.length >= 2 && v.every(Number.isFinite) ? { max: v[0]!, mean: v[1]!, samples: v.slice(2) } : null };
}

export const APP_FRAME_MS = 1000 / 60, APP_DEPTH = 2;

export interface AppFrame { step: number; at_ms: number; frame_ms: number | null; queued: number; call_ms: number }

/** Run steps 1..steps at the app's cadence. `admit(step)` submits a step (and its presentation); resolves when done. */
export async function appCadence(device: GPUDevice, steps: number, admit: (step: number) => Promise<void>, failed: () => string | undefined): Promise<{ frames: AppFrame[]; total_ms: number }> {
  const t0 = performance.now(), frames: AppFrame[] = [];
  let inflight = 0, k = 0, retired = 0, last: number | undefined, next = t0, error: unknown;
  while (retired < steps) {
    if (error) throw error;
    const reason = failed(); if (reason) throw new Error(reason);
    while (performance.now() < next) await new Promise<void>(r => performance.now() + 2 < next ? setTimeout(r, 1) : setImmediate(r));
    const now = performance.now();
    // A tick more than two frames late (a long step held the CPU) restarts the clock, as requestAnimationFrame does.
    next = now - next > 2 * APP_FRAME_MS ? now + APP_FRAME_MS : next + APP_FRAME_MS;
    if (inflight >= APP_DEPTH || k >= steps) continue;
    const step = ++k, queued = inflight, a = performance.now();
    await admit(step);
    const call_ms = performance.now() - a;
    inflight++;
    device.queue.onSubmittedWorkDone().then(() => {
      inflight--; retired++;
      const at = performance.now();
      frames.push({ step, at_ms: at - t0, frame_ms: last === undefined ? null : at - last, queued, call_ms });
      last = at;
    }, e => { error = e; });
  }
  return { frames, total_ms: performance.now() - t0 };
}

const QUERIES = 4096;

/** Timestamp writes on the presentation's compute passes; `read()` returns each presentation's summed pass time (ms). */
export class PresentTimer {
  // Each query is written once (a new set when one fills), so read() resolves every set whole at the end.
  private sets: { qs: GPUQuerySet; resolve: GPUBuffer }[] = [];
  private used = 0;
  private presentations: { set: number; index: number }[][] = [];
  readonly label = "nb-brick.present";

  constructor(private readonly device: GPUDevice) {
    const create = device.createCommandEncoder.bind(device);
    (device as { createCommandEncoder: GPUDevice["createCommandEncoder"] }).createCommandEncoder = (descriptor?: GPUCommandEncoderDescriptor) => {
      const encoder = create(descriptor);
      return descriptor?.label === this.label ? this.wrap(encoder) : encoder;
    };
  }

  static supported(device: GPUDevice) { return device.features.has("timestamp-query"); }

  private slot(): { set: number; index: number } {
    if (this.sets.length === 0 || this.used + 2 > QUERIES) {
      this.sets.push({ qs: this.device.createQuerySet({ type: "timestamp", count: QUERIES }),
        resolve: this.device.createBuffer({ size: 8 * QUERIES, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }) });
      this.used = 0;
    }
    const index = this.used; this.used += 2;
    return { set: this.sets.length - 1, index };
  }

  private wrap(encoder: GPUCommandEncoder): GPUCommandEncoder {
    const begin = encoder.beginComputePass.bind(encoder), finish = encoder.finish.bind(encoder);
    const mine: { set: number; index: number }[] = [];
    encoder.beginComputePass = (descriptor?: GPUComputePassDescriptor) => {
      if (descriptor?.timestampWrites) return begin(descriptor);
      const s = this.slot(); mine.push(s);
      return begin({ ...descriptor, timestampWrites: { querySet: this.sets[s.set]!.qs, beginningOfPassWriteIndex: s.index, endOfPassWriteIndex: s.index + 1 } });
    };
    encoder.finish = (descriptor?: GPUCommandBufferDescriptor) => {
      if (mine.length) this.presentations.push(mine);
      return finish(descriptor);
    };
    return encoder;
  }

  /** After the last presentation retired: each presentation's GPU ms (the sum of its passes' begin-to-end spans). */
  async read(): Promise<number[]> {
    const values = await Promise.all(this.sets.map(async ({ qs, resolve }, i) => {
      const n = i === this.sets.length - 1 ? this.used : QUERIES;
      const read = this.device.createBuffer({ size: 8 * QUERIES, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const enc = this.device.createCommandEncoder({ label: "present-timer.read" });
      if (n > 0) enc.resolveQuerySet(qs, 0, n, resolve, 0);
      enc.copyBufferToBuffer(resolve, 0, read, 0, 8 * QUERIES); this.device.queue.submit([enc.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const v = new BigInt64Array(read.getMappedRange().slice(0)); read.unmap(); read.destroy();
      return v;
    }));
    return this.presentations.map(p => p.reduce((ns, s) => ns + Number(values[s.set]![s.index + 1]! - values[s.set]![s.index]!), 0) / 1e6);
  }

  destroy() { for (const s of this.sets) { s.qs.destroy(); s.resolve.destroy(); } }
}
