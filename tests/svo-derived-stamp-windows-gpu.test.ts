import assert from "node:assert/strict";
import test from "node:test";
import {
  LIVE_SVO_DERIVED_BUDGET, LIVE_SVO_DERIVED_PLANNER_PARAMS_BYTES, LIVE_SVO_DERIVED_QUEUE as QUEUE, liveSvoDerivedWorklistWGSL,
} from "../lib/svo/features/radiance/webgpu-svo-live-derived-builder";
import {
  SVO_NODE_MIP_PAGE_HASH, buildSvoNodeMipPageHash, findSvoNodeMipPageHashSlot, svoNodeMipPageHashShape, type SvoNodeMipPageHashEntry,
} from "../lib/svo/features/radiance/svo-node-mip-page-hash";
import { withUniformDevice } from "./helpers/uniform-geometric";

// A floor page built with its window flag opens a feedback window over every floor page within one gather's reach.
// `resolve` lists the page and `stampWindows` opens the windows at the head of the next frame, one thread a (page,
// neighbour) pair. The oracle is the serial sweep `resolve` ran per page before: the slots must hold exactly what it
// wrote, whatever the windows held before, at the domain's low edge, for slots past the slot capacity and for pages of
// other levels at the same coordinates.
const FLOOR = 1, LEVELS = 4, REACH = LIVE_SVO_DERIVED_BUDGET.feedbackReachPages;
const CLOCK = 1000, CYCLE = 17, WINDOW_FRAMES = 30, WINDOW_ROTATIONS = 3;
const SLOT_CAPACITY = 4096;

function random(seed: number) { let state = seed >>> 0; return () => { state = (Math.imul(state, 1664525) + 1013904223) >>> 0; return state / 2 ** 32; }; }

/** The sweep `resolve` ran per stamped page, on the CPU. */
function stampOracle(slots: Uint32Array, table: Uint32Array, capacity: number, pages: readonly (readonly number[])[]) {
  const clockEnd = CLOCK + WINDOW_FRAMES, cycleEnd = CYCLE + WINDOW_ROTATIONS, out = slots.slice();
  for (const [px, py, pz] of pages) {
    for (let z = Math.max(pz! - REACH, 0); z <= pz! + REACH; z += 1) for (let y = Math.max(py! - REACH, 0); y <= py! + REACH; y += 1)
      for (let x = Math.max(px! - REACH, 0); x <= px! + REACH; x += 1) {
        const slot = findSvoNodeMipPageHashSlot(table, capacity, FLOOR, x, y, z);
        if (slot < 0 || slot >= SLOT_CAPACITY) continue;
        const base = slot * QUEUE.slotWords;
        out[base + QUEUE.slotLevelWord] = FLOOR + 1; out[base + QUEUE.slotPageWord] = x; out[base + QUEUE.slotPageWord + 1] = y; out[base + QUEUE.slotPageWord + 2] = z;
        out[base + QUEUE.slotWindowClockWord] = Math.max(out[base + QUEUE.slotWindowClockWord]!, clockEnd);
        out[base + QUEUE.slotWindowCycleWord] = Math.max(out[base + QUEUE.slotWindowCycleWord]!, cycleEnd);
      }
  }
  return out;
}

test("stampWindows opens exactly the windows the per-page sweep did, and an overflowing list opens the window everywhere", {
  skip: !process.env.WEBGPU_NODE_MODULE,
}, async () => {
  const next = random(7);
  // Floor pages scattered over a 40x16x40 block from the origin, some with slots past the capacity; the same
  // coordinates paged at the levels either side of the floor, which no stamp may touch.
  const entries: SvoNodeMipPageHashEntry[] = [], floorPages: [number, number, number][] = [];
  let slot = 0;
  for (let z = 0; z < 40; z += 1) for (let y = 0; y < 16; y += 1) for (let x = 0; x < 40; x += 1) {
    if (next() > 0.06) continue;
    floorPages.push([x, y, z]);
    entries.push({ level: FLOOR, coordinate: [x, y, z], slot: next() < 0.05 ? SLOT_CAPACITY + slot : slot });
    slot += 1;
    if (next() < 0.3) { entries.push({ level: FLOOR - 1, coordinate: [x, y, z], slot }); slot += 1; }
    if (next() < 0.3) { entries.push({ level: FLOOR + 1, coordinate: [x, y, z], slot }); slot += 1; }
  }
  assert.ok(slot < SLOT_CAPACITY, `${slot} slots`);
  const shape = svoNodeMipPageHashShape(SLOT_CAPACITY * 2);
  const table = buildSvoNodeMipPageHash(entries, shape).words;
  // Stamped pages: a few at the low edge (the sweep clamps there), one twice, the rest anywhere.
  const stamped: [number, number, number][] = [[0, 0, 0], [2, 1, 3], [5, 0, 0]];
  while (stamped.length < 40) stamped.push(floorPages[Math.floor(next() * floorPages.length)]!);
  stamped.push(stamped[5]!);
  // Slots hold earlier windows, some ending later than this one, and stale keys.
  const priorSlots = new Uint32Array(SLOT_CAPACITY * QUEUE.slotWords);
  for (let index = 0; index < priorSlots.length; index += 1) priorSlots[index] = Math.floor(next() * 2048);

  await withUniformDevice("derived stamp windows", async device => {
    const module = device.createShaderModule({ code: `${liveSvoDerivedWorklistWGSL}
@compute @workgroup_size(64) fn listTest(@builtin(global_invocation_id) gid:vec3u){
 let count=source[0];for(var index=gid.x;index<count;index+=64u*64u){let at=2u+3u*(index%source[1]);listStamp(vec3u(source[at],source[at+1u],source[at+2u]));}}` });
    const [listPipeline, stampPipeline] = await Promise.all(["listTest", "stampWindows"].map(entryPoint =>
      device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint } })));
    const params = device.createBuffer({ size: LIVE_SVO_DERIVED_PLANNER_PARAMS_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const words = new Uint32Array(LIVE_SVO_DERIVED_PLANNER_PARAMS_BYTES / 4);
    words.set([0, LEVELS, FLOOR, 0], 4); words.set([0, SLOT_CAPACITY, WINDOW_FRAMES, WINDOW_ROTATIONS], 8); words.set([0, 0, 0, REACH], 12);
    device.queue.writeBuffer(params, 0, words);
    const pageTable = device.createTexture({ size: [shape.width, shape.height], format: SVO_NODE_MIP_PAGE_HASH.format,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    device.queue.writeTexture({ texture: pageTable }, table, { bytesPerRow: shape.width * 16 }, [shape.width, shape.height]);
    const slots = device.createBuffer({ size: priorSlots.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    const queueWords = QUEUE.ringsWord;
    const queue = device.createBuffer({ size: queueWords * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    const source = device.createBuffer({ size: (2 + 3 * stamped.length) * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const readback = device.createBuffer({ size: Math.max(priorSlots.byteLength, queueWords * 4), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const read = async (buffer: GPUBuffer, bytes: number) => {
      const encoder = device.createCommandEncoder(); encoder.copyBufferToBuffer(buffer, 0, readback, 0, bytes); device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ, 0, bytes); const out = new Uint32Array(readback.getMappedRange(0, bytes).slice(0)); readback.unmap(); return out;
    };

    const run = async (listed: number) => {
      device.queue.writeBuffer(slots, 0, priorSlots);
      const state = new Uint32Array(queueWords);
      state[QUEUE.clockWord] = CLOCK; state[QUEUE.cycleWord] = CYCLE; state[QUEUE.windowClockWord] = CLOCK + 5; state[QUEUE.windowCycleWord] = CYCLE + 9;
      device.queue.writeBuffer(queue, 0, state);
      device.queue.writeBuffer(source, 0, new Uint32Array([listed, stamped.length, ...stamped.flat()]));
      const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
      pass.setPipeline(listPipeline!);
      pass.setBindGroup(0, device.createBindGroup({ layout: listPipeline!.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: source } }, { binding: 5, resource: { buffer: queue } }, { binding: 6, resource: { buffer: params } }] }));
      pass.dispatchWorkgroups(64);
      pass.setPipeline(stampPipeline!);
      pass.setBindGroup(0, device.createBindGroup({ layout: stampPipeline!.getBindGroupLayout(0), entries: [
        { binding: 3, resource: pageTable.createView() }, { binding: 4, resource: { buffer: slots } },
        { binding: 5, resource: { buffer: queue } }, { binding: 6, resource: { buffer: params } }] }));
      pass.dispatchWorkgroups(LIVE_SVO_DERIVED_BUDGET.stampWorkgroups);
      pass.end(); device.queue.submit([encoder.finish()]);
      return { slots: await read(slots, priorSlots.byteLength), queue: await read(queue, queueWords * 4) };
    };

    // A frame's worth of stamps: the slots hold what the serial sweep wrote, and the frame-wide window was raised.
    const listed = await run(stamped.length);
    const expected = stampOracle(priorSlots, table, shape.capacity, stamped);
    let opened = 0;
    for (let index = 0; index < expected.length; index += 1) {
      if (expected[index] !== priorSlots[index]) opened += 1;
      if (listed.slots[index] !== expected[index]) assert.fail(`slot ${Math.floor(index / QUEUE.slotWords)} word ${index % QUEUE.slotWords}: ${listed.slots[index]} != ${expected[index]}`);
    }
    assert.ok(opened > 500, `${opened} slot words opened`);
    assert.equal(listed.queue[QUEUE.stampCountWord], stamped.length);
    assert.equal(listed.queue[QUEUE.windowClockWord], CLOCK + WINDOW_FRAMES);
    assert.equal(listed.queue[QUEUE.windowCycleWord], CYCLE + 9);
    assert.equal(listed.queue[QUEUE.globalClockWord], 0, "a list within capacity opens no global window");

    // More stamps than the list holds: the window opens everywhere, and the listed ones are still stamped.
    const overflowing = QUEUE.stampCapacity + 3;
    const overflow = await run(overflowing);
    assert.equal(overflow.queue[QUEUE.stampCountWord], overflowing);
    assert.equal(overflow.queue[QUEUE.globalClockWord], CLOCK + WINDOW_FRAMES);
    assert.equal(overflow.queue[QUEUE.globalCycleWord], CYCLE + WINDOW_ROTATIONS);
    for (let index = 0; index < expected.length; index += 1) {
      if (overflow.slots[index] !== expected[index]) assert.fail(`overflow: slot ${Math.floor(index / QUEUE.slotWords)} word ${index % QUEUE.slotWords}`);
    }
  });
});
