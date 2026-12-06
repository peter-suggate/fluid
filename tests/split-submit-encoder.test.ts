import assert from "node:assert/strict";
import { test } from "node:test";
import { splitSubmitEncoder } from "../lib/core/split-submit-encoder";

// A fake device that records every command and submit, so the queue's order can be compared.
function fakeDevice() {
  const queue: string[] = [];
  let encoders = 0;
  const device = {
    createCommandEncoder({ label }: { label: string }) {
      const id = encoders++, commands: string[] = [];
      return {
        label,
        copyBufferToBuffer(_a: unknown, _b: number, _c: unknown, _d: number, size: number) { commands.push(`copy ${size}`); },
        beginComputePass({ label: pass }: { label: string }) { commands.push(`pass ${pass}`); return { end() { commands.push("end"); } }; },
        finish() { return { id, commands }; },
      };
    },
    queue: { submit(buffers: { id: number; commands: string[] }[]) { for (const b of buffers) queue.push(`submit ${b.id}: ${b.commands.join(", ")}`); } },
  };
  return { device: device as unknown as GPUDevice, queue };
}

function record(encoder: GPUCommandEncoder, split?: () => void) {
  encoder.copyBufferToBuffer({} as GPUBuffer, 0, {} as GPUBuffer, 0, 44);
  encoder.beginComputePass({ label: "extract" }).end();
  split?.();
  encoder.beginComputePass({ label: "shade" }).end();
  split?.();
  encoder.beginComputePass({ label: "composite" }).end();
}

test("split submit runs the same commands in the same order as one whole submit", () => {
  const whole = fakeDevice();
  const encoder = whole.device.createCommandEncoder({ label: "frame" });
  record(encoder);
  whole.device.queue.submit([encoder.finish()]);

  const split = fakeDevice();
  const frame = splitSubmitEncoder(split.device, "frame");
  record(frame.encoder, () => frame.submitSoFar());
  split.device.queue.submit([frame.encoder.finish()]);

  const commands = (q: string[]) => q.flatMap((line) => line.slice(line.indexOf(": ") + 2).split(", "));
  assert.deepEqual(commands(split.queue), commands(whole.queue));
  assert.equal(split.queue.length, 3);
  assert.equal(frame.submitted, 2);
  assert.equal(frame.encoder.label, "frame");
});
