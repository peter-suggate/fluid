/** Lane P's rigid-body host for the brick engine (M5 design note §7.1, A3, A4): the shared WebGPURigidBodySystem, built
 * as the old host builds it (webgpu-uniform-reference.ts:932-946), and the BrickBodiesBinding the engine binds.
 *
 * - Buffers: the system's state buffer is `bodies` (A3); `bodyCuts` is this host's cut atlas (packRigidBodyCutAtlas,
 *   written only when the signed cut list changes, after pbCheckCutAtlas); `bodyExchange` is the system's exchange.
 * - sync(-1): the t = 0 roster (initializeRigidBodies, the prescribed sample at 0), as the old construction syncs it.
 *   sync(n): the roster the host offered (offer: the app's advanceTo bodies), the prescribed sample at the step's end
 *   (n + 1) dt with dt (UniformPrescribedSolidMotion, the old advance's), into syncBodies, which writes the state only
 *   on a change (its unchangedSinceSync fast path). Bodies are GPU-owned between syncs.
 * - integrate(n): rigidSystem.encode(encoder, dt, h^3, 1, h) (tables, then integrate), then the exchange's clear, so
 *   the next couple starts from zero. Off (the old host's uncoupled bodies) when the coupling is off.
 * - Explicit refusals: more than GPU_RIGID_BODY_CAPACITY bodies, a rounded plate (the brick stamp has no plate), a cut
 *   atlas pbCheckCutAtlas rejects; motor assemblies with static voxels or terrain (the old host's procedural collision
 *   source, which the brick engine does not have yet): brickRigidBodyGaps names them to the scene adapter. Motor
 *   assemblies in a tank with no static voxel contact the container planes (the shell).
 * - Terrain: the old host's texture, the ground's columns in cells (brickTerrainColumns, the same bake), so the
 *   integrator's terrainPlane contact is the old one's. The old host attaches its sculpt source too, so its contact is
 *   editedTerrainContact; with no sculpt cut (a sculpted ground is the scene adapter's gap) that is staticSurfaceContact
 *   at the centre distance n.x - w, the same penetration as staticPlaneContact's to rounding. A scene with no terrain
 *   binds one zero texel, as the old host's.
 * - Save/load/undo: the rigid state is the system's (stateBuffer), not the engine's; save() and restore() copy it. */
import type { GPUStageTimestampRecorder } from "../../core/performance-trace";
import { BRICK_PHASE } from "./brick-timing";
import type { SceneDescription, RigidBodyDescription } from "../../core/model";
import { sceneHasTerrain } from "../../core/terrain";
import type { BrickTerrainColumns } from "./brick-terrain.wgsl";
import { solidVoxelEditsForScene } from "../../core/scene-lattice";
import { initializeRigidBodies, type RigidBodyState } from "../../core/rigid-body";
import { WebGPURigidBodySystem, GPU_RIGID_STATE_BYTES } from "../../core/webgpu-rigid-body";
import { GPU_RIGID_EXCHANGE_BYTES } from "../../core/webgpu-eulerian";
import { GPU_RIGID_BODY_CAPACITY } from "../../core/rigid-capacity";
import { RIGID_BODY_CUT_ATLAS_WIDTH, packRigidBodyCutAtlas } from "../../core/solid-cuts";
import { UniformPrescribedSolidMotion } from "../uniform/uniform-prescribed-solid-motion";
import { BODY_FLAG } from "./brick-abi";
import { pbCheckCutAtlas } from "./bodies-shapes.wgsl";
import { sampledBodyGeometryReady, sampledBodySlot } from "../../core/sampled-body";
import { packSampledFluidTables } from "../../core/sampled-body-gpu";
import type { BrickBodiesBinding, BrickBodiesHeader, Vec3 } from "./bodies-binding.wgsl";

export interface BrickRigidBodiesOptions {
  /** The lattice's low corner (m) and cell (m): BrickSceneSetup.origin_m and h_m. */
  readonly frame_m: Vec3;
  readonly h_m: number;
  readonly dt_s: number;
  readonly density_kg_m3: number;
  /** The method's rigidCoupling value (default on): off runs neither couple nor the integrator. */
  readonly coupling?: boolean;
  /** The ground's columns (BrickSceneSetup.terrain): required when the scene has terrain (sceneHasTerrain). */
  readonly terrain?: BrickTerrainColumns;
  /** The procedural boundary's image (BrickSceneSetup.boundary): the bodies contact the field as the old host's
   * procedural collision source (proceduralContact over the same packed words). */
  readonly boundary?: Uint32Array<ArrayBuffer>;
}

/** Why a scene's bodies cannot run on the brick engine's body stages (empty when they can). */
export function brickRigidBodyGaps(scene: SceneDescription): string[] {
  const gaps: string[] = [], bodies = scene.rigidBodies ?? [];
  if (bodies.length === 0) return gaps;
  if (bodies.length > GPU_RIGID_BODY_CAPACITY) gaps.push(`${bodies.length} rigid bodies exceed the rigid capacity ${GPU_RIGID_BODY_CAPACITY}`);
  // Motor assemblies: the old host gives them the fluid's solid mask and the tank's shell as their solid
  // (rigidAssemblySolidWGSL). With no static voxel, that mask is empty and the shell is the container's walls and floor
  // (and lid, when closed): the rigid system's container planes, which solve an assembly piece by piece the same way
  // (staticPlaneContact -> assemblyPlaneContact). With static voxels, the mask must be bound as the rigid system's
  // procedural source, and it is not yet.
  const motor = bodies.find(b => b.motorAttachment !== undefined);
  // With terrain, the old host's assembly solid drops its floor for the ground (rigidAssemblySolidLayout floor:
  // !terrainContact): an assembly then contacts the ground through the same procedural source.
  if (motor && sceneHasTerrain(scene)) gaps.push(`rigid body ${motor.id}: motor assemblies contact the ground through the old host's procedural source, not wired here (M5 step 3)`);
  if (motor && solidVoxelEditsForScene(scene).length > 0) gaps.push(`rigid body ${motor.id}: motor assemblies contact the static voxels through the old host's procedural source, not wired here (M5 step 3)`);
  const plate = bodies.find(b => b.shape === "rounded-plate");
  if (plate) gaps.push(`rigid body ${plate.id}: a rounded plate has no brick stamp`);
  for (const b of bodies) if (b.shape === "sampled-volume" && !(b.sampledVolume && sampledBodyGeometryReady(b.sampledVolume)))
    gaps.push(`rigid body ${b.id}: its sampled geometry (${b.sampledVolume?.asset ?? "no spec"}) is not loaded`);
  return gaps;
}

/**
 * RING.BODY_FIXED's key for one body of a sync (undefined: never kept), under the same roster and shapes (shapeKey):
 * - a static body that nothing moves (no kinematic plugin, prescribed motion, pose track, hinge or launcher);
 * - in an interactive scene (`interactive`: the world owns every pose, integrate never runs the GPU integrator), a
 *   world-kinematic body (RigidBodyState.kinematic, Box3D's kinematic authority): the roster is its pose each sync,
 *   so an unchanged pose and velocities are an unchanged body.
 * Equal keys on consecutive syncs mean its stamp of a brick is the last step's, word for word (bodyStamp keeps it).
 */
export function brickFixedBodyKey(b: RigidBodyState, interactive: boolean): string | undefined {
  const d = b.description;
  if (b.held) return undefined;
  const scenery = d.motion === "static" && !d.kinematic && !d.prescribedMotion && !d.poseTrack && !d.springHingeZ && !d.launcher && !d.motorAttachment;
  const worldKinematic = interactive && b.kinematic === true && !d.prescribedMotion && !d.poseTrack && !d.springHingeZ && !d.launcher && !d.motorAttachment;
  if (!scenery && !worldKinematic) return undefined;
  return JSON.stringify([d.id, b.position_m, b.orientation, b.linearVelocity_m_s, b.angularVelocity_rad_s]);
}

export class BrickRigidBodies implements BrickBodiesBinding {
  readonly frame_m: Vec3;
  readonly h_m: number;
  readonly openTop: boolean;
  readonly density_kg_m3: number;
  readonly system: WebGPURigidBodySystem;
  readonly exchange: GPUBuffer;
  readonly cuts: GPUBuffer;
  /** The rigid system's terrain binding: one zero texel (a scene with no terrain reads every column at zero, as the old
   * host's 1x1 texture; the integrator's terrain flag is off, sceneHasTerrain). */
  private readonly terrain: GPUTexture;
  /** The boundary's image for proceduralContact: word 0 the image's base (1), then the image (a live edit rewrites it). */
  private readonly boundary?: GPUBuffer;
  get bodies(): GPUBuffer { return this.system.stateBuffer; }
  get motors(): GPUBuffer { return this.system.motors; }
  /** Optional: a buffer (COPY_DST, at least GPU_RIGID_EXCHANGE_BYTES) the exchange is copied into each step before the
   * integrator, for observers (tools/nbflip-rigid-gates.ts). Never set on the app's path. */
  tap?: GPUBuffer;
  /** Interactive scenes (scene.interaction has entities): Box3D owns the bodies (lib/interaction), so integrate() never
   * runs the GPU integrator. It copies couple's exchange here instead, for advanceExternal's map, then clears it: the
   * same words the uniform engine's advanceExternalRigidStep reads (its exchangeRead), applied once by the native body. */
  private readonly external?: GPUBuffer;

  private roster: readonly RigidBodyState[];
  private readonly motion = new UniformPrescribedSolidMotion();
  private readonly coupling: boolean;
  private cutsSigned: readonly RigidBodyDescription[] = [];
  /** The sampled-volume slots whose distance grids `cuts` carries. */
  private readonly sampledSlots: ReadonlySet<number>;
  private cutsKey = "";
  private shapeKey = "";
  private generation = 0;
  /** Each body's fixed key at the last sync (undefined: not fixed scenery), for RING.BODY_FIXED. */
  private fixedKeys: (string | undefined)[] = [];
  private header: BrickBodiesHeader = { count: 0, flags: 0, generation: 0 };

  private constructor(private readonly device: GPUDevice, private readonly scene: SceneDescription, private readonly options: BrickRigidBodiesOptions) {
    const gaps = brickRigidBodyGaps(scene);
    if (gaps.length) throw new Error(`Brick rigid bodies: ${gaps.join("; ")}`);
    if (!(options.dt_s > 0 && options.h_m > 0)) throw new Error(`Brick rigid bodies: dt ${options.dt_s} s and h ${options.h_m} m must be positive`);
    this.frame_m = options.frame_m; this.h_m = options.h_m; this.density_kg_m3 = options.density_kg_m3;
    this.openTop = scene.container.top !== "closed";
    this.coupling = options.coupling !== false;
    if (scene.interaction?.entities.length) this.external = device.createBuffer({ label: "nb-brick.rigid exchange read", size: GPU_RIGID_EXCHANGE_BYTES, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.exchange = device.createBuffer({ label: "nb-brick.rigid exchange", size: GPU_RIGID_EXCHANGE_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    // The cut atlas, then the distance grids of the scene's sampled-volume geometries (sampled-body-gpu.ts): fixed for
    // the system's life, so a body whose geometry is not packed here is refused at sync.
    const sampledSlots = new Set((scene.rigidBodies ?? []).flatMap(b => b.shape === "sampled-volume" && b.sampledVolume ? [sampledBodySlot(b.sampledVolume)] : []));
    const sampled = sampledSlots.size ? packSampledFluidTables(sampledSlots) : undefined;
    this.sampledSlots = sampled?.packed ?? new Set();
    this.cuts = device.createBuffer({ label: "nb-brick.body cuts", size: 16 * RIGID_BODY_CUT_ATLAS_WIDTH + (sampled?.data.byteLength ?? 0), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    if (sampled) device.queue.writeBuffer(this.cuts, 16 * RIGID_BODY_CUT_ATLAS_WIDTH, sampled.data);
    // The old host's construction, less the procedural (sculpt) collision source: the scene adapter refuses scenes that
    // need it.
    const ground = sceneHasTerrain(scene) ? options.terrain : undefined;
    if (sceneHasTerrain(scene) && !ground) throw new Error("Brick rigid bodies: the scene has terrain; pass its columns (BrickSceneSetup.terrain)");
    const [nx, nz] = ground?.columns ?? [1, 1];
    this.terrain = device.createTexture({ label: ground ? "nb-brick.rigid terrain" : "nb-brick.rigid terrain (none)", size: [nx, nz], format: "r32float", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    if (ground) device.queue.writeTexture({ texture: this.terrain }, Float32Array.from(ground.heights), { bytesPerRow: 4 * nx, rowsPerImage: nz }, [nx, nz]);
    this.system = new WebGPURigidBodySystem(device, scene, this.exchange, this.terrain, [nx, nz]);
    // The old host's procedural collision source (its sculpt field aside: a sculpted ground is the adapter's gap), read
    // from a buffer of its own: [base, image...], the image in the field's lattice (the container's cells, its corner
    // the frame's).
    if (options.boundary) {
      this.boundary = device.createBuffer({ label: "nb-brick.rigid boundary", size: 4 * (1 + options.boundary.length), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(this.boundary, 0, new Uint32Array([1]));
      device.queue.writeBuffer(this.boundary, 4, options.boundary);
      this.system.setProceduralCollisionSource({ buffer: this.boundary, pointerWord: 0, origin_m: options.frame_m, cellSize_m: [options.h_m, options.h_m, options.h_m] });
    }
    this.roster = initializeRigidBodies(scene.rigidBodies ?? []);
  }

  static async create(device: GPUDevice, scene: SceneDescription, options: BrickRigidBodiesOptions): Promise<BrickRigidBodies> {
    const host = new BrickRigidBodies(device, scene, options);
    const signal = new AbortController().signal;
    for (const task of host.system.initializationTasks()) await task.run(signal);
    return host;
  }

  /** The app's roster for the next step (advanceTo's bodies). */
  offer(bodies: readonly RigidBodyState[]) { this.roster = bodies; }

  sync(step: number): BrickBodiesHeader {
    if (!Number.isInteger(step) || step < -1) throw new Error(`Brick rigid bodies: sync step ${step}`);
    const roster = this.roster;
    if (roster.length > GPU_RIGID_BODY_CAPACITY) throw new Error(`Brick rigid bodies: ${roster.length} bodies exceed the rigid capacity ${GPU_RIGID_BODY_CAPACITY}`);
    const dt = this.options.dt_s;
    const active = this.scene.interaction?.entities.length ? roster
      : step < 0 ? this.motion.sample(roster, 0) : this.motion.sample(roster, dt, (step + 1) * dt);
    const plate = active.find(b => b.description.shape === "rounded-plate");
    if (plate) throw new Error(`Brick rigid bodies: rigid body ${plate.description.id}: a rounded plate has no brick stamp`);
    for (const b of active) if (b.description.shape === "sampled-volume" && !this.sampledSlots.has(sampledBodySlot(b.description.sampledVolume!)))
      throw new Error(`Brick rigid bodies: rigid body ${b.description.id}: its sampled geometry was not in the scene the body stages were built for`);
    this.syncCuts(active.map(b => b.description));
    this.system.syncBodies(active);
    const shapeKey = JSON.stringify(active.map(b => [b.description.id, b.description.shape, b.description.dimensions_m, b.description.sampledVolume ?? null, b.description.fluidBoundary ?? "", b.description.cuts ?? []]));
    const shapeChanged = shapeKey !== this.shapeKey;
    if (shapeChanged) { this.shapeKey = shapeKey; this.generation = (this.generation + 1) >>> 0; }
    const keys = active.map(b => brickFixedBodyKey(b, this.external !== undefined));
    let fixed = 0;
    if (!shapeChanged) keys.forEach((k, i) => { if (k !== undefined && k === this.fixedKeys[i]) fixed |= 1 << i; });
    this.fixedKeys = keys;
    fixed >>>= 0;
    let flags = this.coupling && active.length > 0 ? BODY_FLAG.COUPLING : 0;
    if (active.some(b => (b.description.cuts?.length ?? 0) > 0)) flags |= BODY_FLAG.CUTS;
    if (active.some(b => b.description.fluidBoundary === "interior")) flags |= BODY_FLAG.INVERTED;
    if (this.header.count !== active.length || this.header.flags !== flags || this.header.generation !== this.generation || (this.header.fixed ?? 0) !== fixed)
      this.header = { count: active.length, flags, generation: this.generation, fixed };
    return this.header;
  }

  /** `recorder` (a sampled step, BrickEngine.advanceTimed): asked only when the integrator encodes, whose passes
   * close the rigid phase on it. */
  integrate(step: number, recorder?: () => GPUStageTimestampRecorder): GPUCommandBuffer | undefined {
    if (!this.coupling || this.header.count === 0) return undefined;
    const h = this.options.h_m, raw = this.device.createCommandEncoder({ label: `nb-brick.step${step}.rigid` }), timed = recorder?.();
    timed?.begin();
    const encoder = timed ? timed.instrument(raw) : raw;
    if (this.tap) encoder.copyBufferToBuffer(this.exchange, 0, this.tap, 0, GPU_RIGID_EXCHANGE_BYTES);
    if (this.external) encoder.copyBufferToBuffer(this.exchange, 0, this.external, 0, GPU_RIGID_EXCHANGE_BYTES);
    else this.system.encode(encoder, this.options.dt_s, h * h * h, 1, h);
    if (timed) { timed.completePhase(encoder, BRICK_PHASE.rigid); timed.resolve(raw); }
    encoder.clearBuffer(this.exchange);
    return raw.finish();
  }

  /** Whether couple runs (the method's rigidCoupling): an interactive scene needs it, as the uniform engine's does. */
  get coupled(): boolean { return this.coupling; }

  /** An interactive step's exchange words, after the step that copied them (integrate) was submitted: GPU_RIGID_EXCHANGE_WORDS
   * i32 a body, in roster order. Zero words with no body (integrate encodes nothing then). */
  async readExternal(): Promise<Int32Array> {
    if (!this.external) throw new Error("Brick rigid bodies: only an interactive scene's bodies are read back each step");
    if (this.header.count === 0) return new Int32Array(GPU_RIGID_EXCHANGE_BYTES / 4);
    await this.external.mapAsync(GPUMapMode.READ);
    try { return new Int32Array(this.external.getMappedRange().slice(0)); } finally { this.external.unmap(); }
  }

  /** The setBodyCuts cache (uniform-mixed-solid.wgsl.ts:458-468): the atlas only when the signed cut list changes. */
  private syncCuts(bodies: readonly RigidBodyDescription[]) {
    const signed = this.cutsSigned;
    if (bodies.length === signed.length && bodies.every((b, i) => b === signed[i])) return;
    const key = JSON.stringify(bodies.map(b => [b.id, b.cuts ?? []]));
    if (key !== this.cutsKey) {
      const atlas = packRigidBodyCutAtlas(bodies, GPU_RIGID_BODY_CAPACITY);
      pbCheckCutAtlas(atlas, bodies.length);
      this.device.queue.writeBuffer(this.cuts, 0, atlas);
      this.cutsKey = key;
    }
    this.cutsSigned = [...bodies];
  }

  get renderBuffer(): GPUBuffer { return this.system.renderBuffer; }
  get motionBuffer(): GPUBuffer { return this.system.motionBuffer; }
  readPoses() { return this.system.readPoses(); }

  /** The rigid state after a fence (save points, undo): the system's state buffer. */
  async save(): Promise<Uint32Array<ArrayBuffer>> {
    const staging = this.device.createBuffer({ size: GPU_RIGID_STATE_BYTES, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder(); enc.copyBufferToBuffer(this.system.stateBuffer, 0, staging, 0, GPU_RIGID_STATE_BYTES);
    this.device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const out = new Uint32Array(staging.getMappedRange().slice(0)); staging.unmap(); staging.destroy();
    return out;
  }
  restore(state: Uint32Array<ArrayBuffer>) {
    if (state.byteLength !== GPU_RIGID_STATE_BYTES) throw new Error(`Brick rigid bodies: restore has ${state.byteLength} bytes, the state ${GPU_RIGID_STATE_BYTES}`);
    this.device.queue.writeBuffer(this.system.stateBuffer, 0, state);
    this.device.queue.writeBuffer(this.exchange, 0, new Uint32Array(GPU_RIGID_EXCHANGE_BYTES / 4));
  }

  /** A live edit's boundary image (the same bricks; its validity words moved). */
  updateBoundary(image: Uint32Array<ArrayBuffer>) {
    if (!this.boundary || this.boundary.size !== 4 * (1 + image.length)) throw new Error("Brick rigid bodies: the boundary image changed size (or none was attached)");
    this.device.queue.writeBuffer(this.boundary, 4, image);
  }

  destroy() { this.system.destroy(); this.exchange.destroy(); this.external?.destroy(); this.cuts.destroy(); this.terrain.destroy(); this.boundary?.destroy(); }
}
