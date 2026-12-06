/**
 * A command encoder whose commands so far can be submitted mid-frame.
 *
 * `submitSoFar()` finishes the commands recorded since the last submit, submits them, and continues on a fresh
 * encoder. Every holder of `encoder` keeps recording into the current one. The queue therefore runs the same commands
 * in the same order as one whole submit, but the GPU can start the first part while the CPU still records and encodes
 * the rest.
 *
 * One difference from a whole submit is the caller's to rule out. A `queue.writeBuffer` issued after `submitSoFar()`
 * lands after the parts already submitted, not before the whole frame. So the caller may submit at a seam only if no
 * command before it reads data that is written after it.
 *
 * Call `submitSoFar()` only between passes. A pass still open is a validation error, as for `finish()`.
 */
export interface SplitSubmitEncoder {
  readonly encoder: GPUCommandEncoder;
  submitSoFar(): void;
  /** Parts submitted so far by `submitSoFar()`. */
  readonly submitted: number;
}

export function splitSubmitEncoder(device: GPUDevice, label: string): SplitSubmitEncoder {
  let current = device.createCommandEncoder({ label });
  let submitted = 0;
  const encoder = new Proxy({} as GPUCommandEncoder, {
    get(_target, key) {
      const value = Reflect.get(current, key, current);
      return typeof value === "function" ? value.bind(current) : value;
    },
    set(_target, key, value) { return Reflect.set(current, key, value, current); },
  });
  return {
    encoder,
    submitSoFar() {
      device.queue.submit([current.finish()]);
      submitted += 1;
      current = device.createCommandEncoder({ label });
    },
    get submitted() { return submitted; },
  };
}
