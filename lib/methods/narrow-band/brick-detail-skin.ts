/**
 * The particle skin: the parent's thin liquid (a weir's stream, a sheet, a jet thinner than a cell) drawn from its
 * own particles at h / 4 where its level set draws nothing for liquid that exists, with no fine simulation
 * (brick-detail-skin.wgsl.ts). The particles carry such liquid correctly; the level set, a cell's resolution, loses
 * it. The skin's mesh is drawn in place of the parent's on its on tiles (GPUDetailSurface.mask), as the detail
 * engine's is (brick-detail-surface.ts), so a scene shows one of them: a scene that asks for both is refused.
 *
 * Built with the solver from `fluid.particleSkin` (its budget: on tiles at most), encoded after the parent's
 * presentation copy each frame (BrickNBFlipSolver.present): the skin reads the presented vertexPhi, the field the
 * parent's mesh contours, so where no particle is undrawn the two surfaces are one. Pools: the budget's field
 * (SKIN_V³ floats a tile) and vertices, the trigger's record a parent C slot's tile; none the container's but the
 * ON plane (a bit a 4h tile, the renderer's clip).
 */
import type { SceneDescription } from "../../core/model";
import { sceneDetailRegions } from "../../core/refinement-regions";
import type { GPUDetailSurface } from "../../core/method-contract";
import type { BrickEngine } from "./brick-engine";
import type { BrickPresentation } from "./brick-present";
import { fluidLayout } from "./fluid-grid.wgsl";
import { SKIN_DEFAULT_BUDGET, SKIN_FACTOR, SKIN_V, brickSkinDispatches, brickSkinWGSL, brickSkinWords, skinTiles, type BrickSkinLayout } from "./brick-detail-skin.wgsl";

/** SurfaceVertex: position and normal, vec4f each. */
const VERTEX_BYTES = 32;
/** Vertices a tile's mesh may take: two surfaces across a tile face at h / 4, two triangles a cube each. */
export const SKIN_TILE_VERTICES = 2 * (4 * SKIN_FACTOR) ** 2 * 6;

export interface BrickSkinSpec {
  readonly layout: BrickSkinLayout;
  /** The lattice's corner in world metres (the presented vertex 0). */
  readonly origin_m: readonly [number, number, number];
  readonly far_m: number;
}

/** The scene's skin, undefined without one; an explicit refusal where it cannot run. */
export function brickSkinSpec(scene: SceneDescription, cells: readonly [number, number, number], origin_m: readonly [number, number, number], far_m: number): BrickSkinSpec | undefined {
  const skin = scene.fluid.particleSkin;
  if (!skin) return undefined;
  if (scene.fluid.automaticDetail || sceneDetailRegions(scene).length)
    throw new Error("NB-FLIP particle skin: the scene also runs a detail engine, and the water draws one detail surface (one clip mask)");
  const budget = skin.budget ?? SKIN_DEFAULT_BUDGET;
  if (!(Number.isInteger(budget) && budget >= 1)) throw new Error(`NB-FLIP particle skin: a budget of ${budget} tiles`);
  return { layout: { cells, budget }, origin_m, far_m };
}

export class BrickDetailSkin implements GPUDetailSurface {
  private constructor(
    readonly spec: BrickSkinSpec,
    readonly state: GPUBuffer,
    readonly field: GPUBuffer,
    readonly vertices: GPUBuffer,
    readonly args: GPUBuffer,
    readonly capacity: number,
    private readonly pipelines: readonly [GPUComputePipeline, [number, number, number]][],
    private readonly group: GPUBindGroup,
    readonly mask: NonNullable<GPUDetailSurface["mask"]>,
    private readonly presentation: BrickPresentation,
  ) {
    // The skin reads the presented h vertices about its on tiles, wherever the parent's contour is coarse: the
    // presenter's coarse skip stays off while it lives (BrickPresentation.claimLod).
    presentation.claimLod(this, false);
  }

  static async create(device: GPUDevice, parent: BrickEngine, presentation: BrickPresentation, spec: BrickSkinSpec): Promise<BrickDetailSkin> {
    const L = parent.layout, s = spec.layout, h = parent.options.h_m;
    const code = brickSkinWGSL(L, s, { dt_s: parent.options.dt_s, h_m: h, runAt: fluidLayout(L).fcell.RUN, origin_m: spec.origin_m, far_m: spec.far_m });
    const label = "nb-brick.skin", module = device.createShaderModule({ label, code });
    const errors = (await module.getCompilationInfo()).messages.filter(m => m.type === "error");
    if (errors.length) throw new Error(`NB-FLIP particle skin does not compile: ${errors.map(m => `${m.lineNum}:${m.linePos} ${m.message}`).join("; ")}`);
    const C = GPUShaderStage.COMPUTE, ro = { type: "read-only-storage" as const }, rw = { type: "storage" as const };
    const layout = device.createBindGroupLayout({ label, entries: [
      { binding: 0, visibility: C, buffer: ro }, { binding: 1, visibility: C, buffer: ro }, { binding: 2, visibility: C, buffer: ro }, { binding: 3, visibility: C, buffer: ro },
      { binding: 4, visibility: C, buffer: ro },
      { binding: 5, visibility: C, buffer: rw }, { binding: 6, visibility: C, buffer: rw }, { binding: 7, visibility: C, buffer: rw }, { binding: 8, visibility: C, buffer: rw },
      { binding: 9, visibility: C, buffer: ro }] });
    const words = brickSkinWords(L, s), maxBytes = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
    const capacity = Math.max(3, Math.min(Math.floor(maxBytes / VERTEX_BYTES / 3) * 3, SKIN_TILE_VERTICES * s.budget));
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    const pipelines = await Promise.all(brickSkinDispatches(L, s).map(async ([entryPoint, groups]) =>
      [await device.createComputePipelineAsync({ label: `${label}.${entryPoint}`, layout: pipelineLayout, compute: { module, entryPoint, ...(entryPoint === "skMesh" ? { constants: { capacity } } : {}) } }), groups] as [GPUComputePipeline, [number, number, number]]));
    const U = GPUBufferUsage;
    const state = device.createBuffer({ label: `${label}.state`, size: 4 * words.words, usage: U.STORAGE | U.COPY_SRC | U.COPY_DST });
    const field = device.createBuffer({ label: `${label}.field`, size: 4 * SKIN_V ** 3 * s.budget, usage: U.STORAGE | U.COPY_SRC });
    const vertices = device.createBuffer({ label: `${label}.vertices`, size: VERTEX_BYTES * capacity, usage: U.STORAGE | U.COPY_SRC });
    const args = device.createBuffer({ label: `${label}.args`, size: 32, usage: U.STORAGE | U.INDIRECT | U.COPY_DST | U.COPY_SRC });
    device.queue.writeBuffer(args, 0, new Uint32Array([0, 1, 0, 0, 0, 0, 0, 0]));
    const group = device.createBindGroup({ label, layout, entries: [
      { binding: 0, resource: { buffer: parent.buffer("set") } }, { binding: 1, resource: { buffer: parent.buffer("dir") } },
      { binding: 2, resource: { buffer: parent.buffer("fcell") } }, { binding: 3, resource: { buffer: parent.buffer("parts") } },
      { binding: 4, resource: { buffer: presentation.phiStore } },
      { binding: 5, resource: { buffer: state } }, { binding: 6, resource: { buffer: field } }, { binding: 7, resource: { buffer: args } }, { binding: 8, resource: { buffer: vertices } },
      { binding: 9, resource: { buffer: parent.buffer("phi") } }] });
    const mask = { buffer: state, word: words.on, tiles: skinTiles(s), origin_m: spec.origin_m, tile_m: 4 * h };
    return new BrickDetailSkin(spec, state, field, vertices, args, capacity, pipelines, group, mask, presentation);
  }

  /** The water's draw: the pool and its indirect arguments. */
  get geometry() { return { vertices: this.vertices, indirect: this.args, indirectOffset: 0 }; }

  /** The skin of the parent's current state (encode after the presentation's copy). */
  encode(encoder: GPUCommandEncoder) {
    encoder.clearBuffer(this.args, 0, 4);
    encoder.clearBuffer(this.args, 16, 8);
    const pass = encoder.beginComputePass({ label: "nb-brick.skin" });
    pass.setBindGroup(0, this.group);
    for (const [pipeline, groups] of this.pipelines) { pass.setPipeline(pipeline); pass.dispatchWorkgroups(...groups); }
    pass.end();
  }

  destroy() { this.presentation.releaseLod(this); this.state.destroy(); this.field.destroy(); this.vertices.destroy(); this.args.destroy(); }
}
