/**
 * Exact batching of cloth documents. A cloth document (a ClothGPUSolver and its OgcContactDetector) costs a fixed
 * number of launches a step whatever its size; documents with identical compiled configuration share every launch
 * instead. A batch has `capacity` slots; each document of the batch owns one slot of every per-document buffer (an
 * arena of capacity x a 256 B aligned slot stride) and of the per-document uniforms, and its workgroups are those
 * with workgroup_id.z equal to its slot (batch-wgsl.ts). A launch dispatches the batch's slots in z; an empty slot's
 * workgroups exit at once, an indirect launch carries the largest count over the batch in x and y and each
 * document's workgroups beyond its own count exit at once.
 *
 * One compiled form for every document: a document runs these batched shaders whether its batch has one slot or many
 * (a batch of one is the unbatched case), and the shaders do not depend on the batch's capacity (every per-document
 * uniform array and the doc uniform hold CLOTH_BATCH_SLOTS slots). A document's instructions and data are therefore
 * the same whatever its batch-mates, so grouping documents never changes any document's results. (The batched form is
 * not bit for bit the solver's own unbatched form: Metal compiles a uniform read through the slot-indexed array
 * differently from a plain uniform's, which moves some f32 results by an ulp. Hence one form for all.)
 *
 * Membership: `reserve` takes a free slot for a document being built (its uploads land in its own slot while the
 * others step), `activate` adds it to the batch's launches, `deactivate` takes it out at once (a replaced or removed
 * document) and `release` frees the slot once the document's last submitted work is done. The other documents'
 * slots are never written by a membership change.
 */

export class ClothBatchMismatchError extends Error {}

/** The slots every batched shader is compiled for (a batch's capacity is at most this): per-document uniform arrays and
 * the doc uniform hold this many slots whatever the batch's capacity, so a document's compiled code never depends on
 * the batch it is in. */
export const CLOTH_BATCH_SLOTS = 16;

/** A buffer region of one slot. */
interface ArenaBuffer { readonly buffer: GPUBuffer; readonly stride: number }

/** The slot every per-document CPU write and read of a batched solver or detector goes through. */
export interface ClothBatchSlot { readonly batch: ClothBatch; readonly slot: number }

export class ClothBatch {
  /** Batch records of the doc uniform: per slot of CLOTH_BATCH_SLOTS (active, 0, 0, 0), then (dispatched slots,
   * positions, state, newton strides in vec4 records, the detector's view of the solver's buffers). */
  readonly docUniform: GPUBuffer;
  private readonly docWords: Uint32Array<ArrayBuffer>;
  private readonly reserved: boolean[];
  private readonly active: boolean[];
  /** Slots a document has held: a reused slot is zeroed first, as an unbatched document's fresh buffers are. */
  private readonly used: boolean[];
  /** Arena buffers by `owner:name`. */
  private readonly arenas = new Map<string, ArenaBuffer>();
  private readonly sharedBuffers = new Map<string, GPUBuffer>();
  /** Compiled state shared by the batch's solvers and detectors (the first member's), keyed by owner. */
  private readonly shared = new Map<string, { key: string; value: Promise<unknown> }>();
  /** Members by slot: the solver and detector of each document (the batch encodes through any active one). */
  readonly solvers: (unknown | undefined)[];
  readonly detectors: (unknown | undefined)[];
  private gone = false;
  /** The batch's last slot was released (its buffers are gone): a new document needs a new batch. */
  get destroyed(): boolean { return this.gone; }

  constructor(private readonly device: GPUDevice, readonly capacity: number, readonly label = 'Cloth batch') {
    if (!(Number.isInteger(capacity) && capacity >= 1 && capacity <= CLOTH_BATCH_SLOTS)) throw new Error(`A cloth batch has 1 to ${CLOTH_BATCH_SLOTS} slots, got ${capacity}`);
    this.docWords = new Uint32Array(4 * (CLOTH_BATCH_SLOTS + 1));
    this.docUniform = device.createBuffer({ label: `${label} documents`, size: 16 * (CLOTH_BATCH_SLOTS + 1), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(this.docUniform, 0, this.docWords);
    this.reserved = new Array<boolean>(capacity).fill(false);
    this.used = new Array<boolean>(capacity).fill(false);
    this.active = new Array<boolean>(capacity).fill(false);
    this.solvers = new Array(capacity).fill(undefined);
    this.detectors = new Array(capacity).fill(undefined);
  }

  /** Slots a launch dispatches in z: up to the last active one (within the step mask, if one is set). */
  get slots(): number { let n = 0; this.active.forEach((a, i) => { if (a && this.inMask(i)) n = i + 1; }); return n; }
  /** The documents the next launches serve: the active slots (within the step mask, if one is set). */
  get activeSlots(): number[] { return this.active.flatMap((a, i) => a && this.inMask(i) ? [i] : []); }
  private inMask(slot: number): boolean { return !this.mask || this.mask.includes(slot); }
  /** Called at each step mask change (a combined indirect record formed under another mask is stale). */
  readonly maskListeners = new Set<() => void>();
  private mask?: readonly number[];
  private readonly maskBuffers = new Map<string, GPUBuffer>();
  /**
   * Restrict the launches encoded next into `encoder` to `slots` (active slots: the members that step now, when the
   * batch's members owe different steps), or restore every active slot (undefined). The doc uniform is copied in
   * encoder order between passes (the caller ends its pass first); the masked-out documents' workgroups exit at once.
   */
  encodeMask(encoder: GPUCommandEncoder, slots?: readonly number[]): void {
    for (const s of slots ?? []) if (!this.active[s]) throw new Error(`Cloth batch: masked slot ${s} is not active`);
    this.mask = slots ? [...slots] : undefined;
    const words = new Uint32Array(this.docWords);
    for (let i = 0; i < this.capacity; i++) words[4 * i] = this.active[i] && this.inMask(i) ? 1 : 0;
    words[4 * CLOTH_BATCH_SLOTS] = this.slots;
    const key = Array.from(words).join(',');
    let buffer = this.maskBuffers.get(key);
    if (!buffer) {
      buffer = this.device.createBuffer({ label: `${this.label} step mask`, size: words.byteLength, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      this.device.queue.writeBuffer(buffer, 0, words);
      this.maskBuffers.set(key, buffer);
    }
    encoder.copyBufferToBuffer(buffer, 0, this.docUniform, 0, words.byteLength);
    for (const f of this.maskListeners) f();
  }
  get empty(): boolean { return !this.reserved.some(Boolean); }
  get full(): boolean { return this.reserved.every(Boolean); }
  isActive(slot: number): boolean { return this.active[slot] === true; }

  /** A free slot for a document being built, or undefined when the batch is full. */
  reserve(): ClothBatchSlot | undefined {
    if (this.gone) throw new Error('Cloth batch: reserve after destroy');
    const slot = this.reserved.indexOf(false);
    if (slot < 0) return undefined;
    this.reserved[slot] = true;
    if (this.used[slot]) {
      // In queue order after the previous holder's last work (release waits for it); no other slot is written.
      const encoder = this.device.createCommandEncoder({ label: `${this.label} slot ${slot} reset` });
      for (const a of this.arenas.values()) encoder.clearBuffer(a.buffer, slot * a.stride, a.stride);
      this.device.queue.submit([encoder.finish()]);
    }
    this.used[slot] = true;
    return { batch: this, slot };
  }
  activate(slot: number): void {
    if (this.mask) throw new Error('Cloth batch: membership changes while a step mask is set');
    if (!this.reserved[slot]) throw new Error(`Cloth batch: slot ${slot} is not reserved`);
    if (!this.solvers[slot] && !this.detectors[slot]) throw new Error(`Cloth batch: slot ${slot} has no member`);
    this.active[slot] = true; this.writeDocs();
  }
  deactivate(slot: number): void {
    if (this.mask) throw new Error('Cloth batch: membership changes while a step mask is set');
    if (!this.active[slot]) return;
    this.active[slot] = false; this.writeDocs();
  }
  /** Free a slot (after deactivate, once its submitted work is done); the batch's buffers go with its last slot. */
  release(slot: number): void {
    if (this.active[slot]) throw new Error(`Cloth batch: release of active slot ${slot}`);
    this.reserved[slot] = false; this.solvers[slot] = undefined; this.detectors[slot] = undefined;
    if (this.empty) this.destroy();
  }
  private writeDocs(): void {
    for (let i = 0; i < this.capacity; i++) this.docWords[4 * i] = this.active[i] ? 1 : 0;
    this.docWords[4 * CLOTH_BATCH_SLOTS] = this.slots;
    this.device.queue.writeBuffer(this.docUniform, 0, this.docWords);
  }
  /** The detector's view of the solver's buffers: their slot strides in vec4 records. */
  setSolverStrides(positions: number, state: number, newton: number): void {
    const w = this.docWords, c = 4 * CLOTH_BATCH_SLOTS;
    const strides = [positions, state, newton].map(b => { if (b % 16) throw new Error('Cloth batch: solver slot strides must be whole vec4 records'); return b / 16; });
    if (w[c + 1] && (w[c + 1] !== strides[0] || w[c + 2] !== strides[1] || w[c + 3] !== strides[2])) throw new ClothBatchMismatchError('Cloth batch: solver slot strides differ within the batch');
    w.set(strides, c + 1);
    this.device.queue.writeBuffer(this.docUniform, 0, w);
  }

  /** The arena of `owner:name`: created by the first member at capacity x `bytes` (256 B aligned slots; a uniform
   * arena holds CLOTH_BATCH_SLOTS slots, the array the shaders declare); every later member must ask for the same slot
   * size. */
  arena(owner: string, name: string, bytes: number, usage: GPUBufferUsageFlags, align = 256): ArenaBuffer {
    const key = `${owner}:${name}`, stride = Math.max(align, Math.ceil(bytes / align) * align);
    const have = this.arenas.get(key);
    if (have) {
      if (have.stride !== stride) throw new ClothBatchMismatchError(`Cloth batch: ${key} slots are ${have.stride} B, a member asks for ${stride} B`);
      return have;
    }
    const slots = usage & GPUBufferUsage.UNIFORM ? CLOTH_BATCH_SLOTS : this.capacity;
    const buffer = this.device.createBuffer({ label: `${this.label} ${owner} ${name}`, size: stride * slots, usage: usage | GPUBufferUsage.COPY_DST });
    const made = { buffer, stride };
    this.arenas.set(key, made);
    return made;
  }

  /** A buffer the batch's members share whole (not per slot): created once, destroyed with the batch. */
  sharedBuffer(owner: string, name: string, bytes: number, usage: GPUBufferUsageFlags): GPUBuffer {
    const key = `${owner}:${name}`, have = this.sharedBuffers.get(key);
    if (have) { if (have.size < bytes) throw new ClothBatchMismatchError(`Cloth batch: shared ${key} is ${have.size} B, a member asks for ${bytes} B`); return have; }
    const buffer = this.device.createBuffer({ label: `${this.label} ${owner} ${name}`, size: Math.max(16, Math.ceil(bytes / 16) * 16), usage });
    this.sharedBuffers.set(key, buffer);
    return buffer;
  }

  /** Compiled state shared by the members of `owner` (pipelines, bind groups): built once, by the first member. */
  share<T>(owner: string, key: string, build: () => Promise<T>): Promise<T> {
    const have = this.shared.get(owner);
    if (have) {
      if (have.key !== key) throw new ClothBatchMismatchError(`Cloth batch: a ${owner} with a different compiled configuration cannot join the batch`);
      return have.value as Promise<T>;
    }
    const value = build();
    this.shared.set(owner, { key, value });
    return value;
  }
  /** The shared key of `owner`, if a member set it. */
  sharedKey(owner: string): string | undefined { return this.shared.get(owner)?.key; }

  /** A device whose queue writes and encoder copies of the given arena buffers land in `slot`. */
  slotDevice(slot: number, owner: string): GPUDevice {
    const base = (b: GPUBuffer): number => {
      for (const a of this.arenas.values()) if (a.buffer === b) return slot * a.stride;
      return 0;
    };
    void owner;
    const device = this.device;
    const queue = new Proxy(device.queue, {
      get(target, prop) {
        if (prop === 'writeBuffer') return (b: GPUBuffer, offset: number, ...rest: unknown[]) => (target.writeBuffer as (...a: unknown[]) => void)(b, offset + base(b), ...rest);
        const v = Reflect.get(target, prop, target) as unknown;
        return typeof v === 'function' ? (v as (...a: unknown[]) => unknown).bind(target) : v;
      },
    });
    const wrapEncoder = (encoder: GPUCommandEncoder) => new Proxy(encoder, {
      get(target, prop) {
        if (prop === 'copyBufferToBuffer') return (src: GPUBuffer, so: number, dst: GPUBuffer, dO: number, size: number) => target.copyBufferToBuffer(src, so + base(src), dst, dO + base(dst), size);
        if (prop === 'clearBuffer') return (b: GPUBuffer, offset = 0, size?: number) => target.clearBuffer(b, offset + base(b), size ?? (b.size - offset - base(b)));
        const v = Reflect.get(target, prop, target) as unknown;
        return typeof v === 'function' ? (v as (...a: unknown[]) => unknown).bind(target) : v;
      },
    });
    return new Proxy(device, {
      get(target, prop) {
        if (prop === 'queue') return queue;
        if (prop === 'createCommandEncoder') return (d?: GPUCommandEncoderDescriptor) => wrapEncoder(target.createCommandEncoder(d));
        const v = Reflect.get(target, prop, target) as unknown;
        return typeof v === 'function' ? (v as (...a: unknown[]) => unknown).bind(target) : v;
      },
    });
  }

  /** Free the batch's buffers (its last slot's release does; a caller tearing down an unused batch may). */
  destroy(): void {
    if (this.gone) return;
    this.gone = true;
    for (const a of this.arenas.values()) a.buffer.destroy();
    for (const b of this.sharedBuffers.values()) b.destroy();
    for (const b of this.maskBuffers.values()) b.destroy();
    this.maskBuffers.clear();
    this.arenas.clear(); this.sharedBuffers.clear();
    this.docUniform.destroy();
  }
}

/** One combine launch: per indirect record, the largest x and y over the batch's active documents and the dispatched
 * slots in z, into `combined`; and each document's own record into its slot of `own` (a u32 or atomic arena) at word
 * `ownWord`, where its indirect kernels read their own counts. Sources are (arena, slot stride in words, word, records). */
export function clothBatchCombineWGSL(sources: readonly { words: number; first: number; records: number }[], own: { strideWords: number; word: number; atomic: boolean }): string {
  const total = sources.reduce((n, s) => n + s.records, 0);
  const reads = sources.map((s, i) => {
    const before = sources.slice(0, i).reduce((n, x) => n + x.records, 0);
    return `  if (r >= ${before}u && r < ${before + s.records}u) { let w = d * ${s.words}u + ${s.first}u + 3u * (r - ${before}u); a = vec3u(S${i}[w], S${i}[w + 1u], S${i}[w + 2u]); }`;
  }).join('\n');
  const store = (w: string, v: string) => own.atomic ? `atomicStore(&O[${w}], ${v});` : `O[${w}] = ${v};`;
  return `${sources.map((_, i) => `@group(0) @binding(${i}) var<storage, read> S${i}: array<u32>;`).join('\n')}
@group(0) @binding(${sources.length}) var<storage, read_write> C: array<u32>;
@group(0) @binding(${sources.length + 1}) var<storage, read_write> O: array<${own.atomic ? 'atomic<u32>' : 'u32'}>;
@group(0) @binding(${sources.length + 2}) var<uniform> U: array<vec4u, ${CLOTH_BATCH_SLOTS + 1}>;
@compute @workgroup_size(64) fn main(@builtin(local_invocation_index) r: u32) {
  if (r >= ${total}u) { return; }
  let n = U[${CLOTH_BATCH_SLOTS}u].x;
  var m = vec3u(0u);
  for (var d = 0u; d < n; d++) {
    if (U[d].x == 0u) { continue; }
    var a = vec3u(0u);
${reads}
    m = max(m, a);
    let o = d * ${own.strideWords}u + ${own.word}u + 3u * r;
    ${store('o', 'a.x')} ${store('o + 1u', 'a.y')} ${store('o + 2u', 'a.z')}
  }
  C[3u * r] = m.x; C[3u * r + 1u] = m.y; C[3u * r + 2u] = select(0u, n, m.x > 0u && m.y > 0u);
}
`;
}
