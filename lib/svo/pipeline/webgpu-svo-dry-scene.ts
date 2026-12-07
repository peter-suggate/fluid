import { enclosingScreenRect, type ScreenRect } from "../features/primary-visibility/rigid-screen-bounds";
import { expandScreenRect } from "../features/primary-visibility/rigid-shade-bounds";
import { SVO_CONTACT_VISIBILITY_CONTRACT } from "../features/lighting-visibility/svo-contact-visibility";
import {RigidCutRenderAtlas} from '../../core/rigid-cut-render';
import type {RigidBodyDescription} from '../../core/model';
import { GPU_RIGID_BODY_CAPACITY } from "../../core/rigid-capacity";
import { StagedReadback } from "../../core/staged-readback";
import { Compiled } from "../../core/compiled";
import { SculptWallMesh, sculptWallVertexLayout, type SculptWallPipelines } from "../features/primary-visibility/sculpt-wall-mesh";
import { WebgpuSculptSubstrate } from "../features/scene-publication/webgpu-sculpt-substrate";
import { SurfaceTextureAtlasGpu } from "../features/materials/surface-texture-atlas-gpu";
import { SvoWaterWorldReflections, type SvoWaterWorldReflectionInputs } from "../features/shading/water-world-reflections";
import { DRY_FRAME_PENDING_MESH_RECEIPT, ExactDryFrameReuse, dryFrameReuseReason, type DryFrameReuseKey } from "../features/lighting-visibility/dry-frame-reuse";
import { rasterVisibilityViewsEqual } from "../features/lighting-visibility/raster-visibility-view";
import { rasterVisibilityLayers } from "../features/lighting-visibility/raster-light-visibility";
import { planImportedSurfaceGroups, type ImportedSurfaceGroup } from "../features/primary-visibility/imported-surface-groups";
import { importedSurfaceShadowInstances, type ImportedSurfaceShadowGroup } from "../features/lighting-visibility/imported-surface-shadow";
import { MESH_ASSETS, meshAssetVolume } from "../../core/imported-assets/asset-library";
import { meshVolumeSurface, prepareMeshVolumeSurfaces } from "../../core/imported-assets/mesh-volume-surface";
import { svoVoxelLightCacheShape } from "../features/lighting-visibility/svo-voxel-light-cache";
import { SvoRasterAo, type RasterAoPipelines, type RasterTemporalFrame, type RasterTriangleCaster } from "../features/lighting-visibility/svo-raster-ao";

/** A moving body frame's re-shade bound (rigid-shade-bounds.ts), with the body spheres (xyz centre, w radius) and light
 * directions the raster producers' temporal tile reuse tests. */
export interface BodyShade { shadow: ScreenRect; spheres?: Float32Array; towardLights?: readonly { x: number; y: number; z: number }[] }
import { canUseOpaqueConeLighting, canUseOpaqueRasterLighting } from "../features/shading/deferred-specialization";
import type { SceneDescription } from "../../core/model";
import {
PLANAR_BOUNDARY_PATCH_BYTES
} from "../../core/planar-boundary";
import type { RenderFrameSeam } from "../../core/render-frame-stages";
import type { ResourcePluginDefinition } from "../../core/resource-readiness";
import type { FrameBandPartitioner } from "../../core/webgpu-frame-band-sampler";
import { type SparseVoxelSceneRenderSource } from "../../core/webgpu-voxel-debug";
import type { DrySceneReplacementResult } from "../../core/webgpu-water-pipeline";
import type { SparseVoxelDrySceneData } from "../contracts/scene-publication";
import {
buildSvoSceneLights,
SVO_LIGHT_KIND_CODES,
SVO_LIGHT_KINDS,
SVO_LIGHT_MAXIMUM_RECORDS,
SVO_LIGHT_RECORD_STRIDE_BYTES,
SVO_LIGHT_RECORD_WORDS
} from "../contracts/svo-light-abi";
import { SVO_MATERIAL_RECORD_STRIDE_BYTES } from "../contracts/svo-material-abi";
import {
SVO_CLUSTER_FIELD_TABLE,
SVO_CLUSTER_LOBE_DEFAULT_DISPLACEMENT,
SVO_CLUSTER_LOBE_DEFAULT_SPAN,
SVO_CLUSTER_LOBE_DEFAULT_SPAN_SPREAD,
SVO_CLUSTER_SWEEP_MAXIMUM_POINTS,
SVO_PRIMITIVE_KINDS,
SVO_PRIMITIVE_RECORD_STRIDE_BYTES,
SVO_PRIMITIVE_RECORD_WORDS,
SVO_SMOOTH_UNION_CLUSTER_ARENA_WORDS,
svoClusterFieldByCode,
svoClusterFieldName,
type SvoClusterResolver,
type SvoFieldProgramResolver,
type SvoSmoothUnionClusterPacking
} from "../contracts/svo-primitive-abi";
import {
type SparseBrickLeafPayloadMode
} from "../features/construction/sparse-brick-octree";
import { resolveWebGpuSvoCompactHierarchy } from "../features/construction/webgpu-svo-compact-hierarchy";
import {
resolveSvoWideTraversalCapability
} from "../features/construction/webgpu-svo-wide-fanout";
import {
createSvoBrickRasterProbeWGSL,
SparseVoxelBrickRasterProbeBuffers,
SVO_BRICK_RASTER_PROBE_CONTRACT,
svoBrickRasterProbeBindGroupLayoutEntries,
} from "../features/diagnostics/webgpu-svo-brick-raster-probe";
import {
SparseVoxelGpuPickingReadbackRing,
svoPickingPixelFromNormalized,
type SvoGpuPickingReadbackResult,
} from "../features/diagnostics/webgpu-svo-picking-readback";
import type { SvoRenderStagePlanes } from "../features/diagnostics/webgpu-svo-stage-overlay";
import { svoSceneEnvironmentLightingOptions } from "../features/lighting-visibility/svo-dry-scene-lighting";
import {
createSvoConeFanoutWorkerWGSL,
packSvoConeFanoutFrame,
SVO_CONE_FANOUT_CONTRACT,
svoConeFanoutReducerBindGroupLayoutEntries,
svoConeFanoutReducerWGSL,
svoConeFanoutSceneBindGroupLayoutEntries,
svoConeFanoutWorkerBindGroupLayoutEntries,
SVO_LATTICE_VISIBILITY_CONTRACT,
svoLatticeKeyBindGroupLayoutEntries,
svoLatticeLookupBindGroupLayoutEntries,
svoLatticeVisibilitySizing,
svoLatticeWorkerBindGroupLayoutEntries,
} from "../features/lighting-visibility/webgpu-svo-cone-fanout";
import { SVO_SURFACE_MESH_BUILD_BRICKS_INITIAL,SVO_SURFACE_MESH_INITIAL_BYTES,SVO_SURFACE_MESH_HEADER_BYTES,SVO_SURFACE_MESH_INGEST_GROUPS,SVO_SURFACE_MESH_MODE,SVO_SURFACE_MESH_QUAD_BYTES,SVO_SURFACE_MESH_STATE,SVO_SURFACE_MESH_STATE_BYTES,type SvoSurfaceMeshStatus,interpretSurfaceMeshState,surfaceMeshBuildBricks, surfaceMeshGeometrySettled,surfaceMeshRampOnPublication,surfaceMeshReserveQuads,surfaceMeshWorkBytes } from "../features/primary-visibility/svo-surface-mesh";
import {
createSvoBrickRasterCullWGSL,
createSvoRasterCoverageOverflowArgsWGSL,
SVO_BRICK_RASTER_CONTRACT,
SVO_RASTER_COVERAGE_OVERFLOW_CONTRACT,
svoBrickRasterCoverageBindGroupLayoutEntries,
svoBrickRasterCoverageCountBytes,
svoBrickRasterCullBindGroupLayoutEntries,
svoBrickRasterDrawBindGroupLayoutEntries,
svoBrickRasterInstanceBytes,
svoBrickRasterPublicationInstanceOffsetBytes,
svoBrickRasterSortStateBytes,
svoRasterCoverageArenaBytes,
svoRasterCoverageCountAllocationBytes,
svoRasterCoverageOverflowArgsBindGroupLayoutEntries,
svoRasterCoverageOverflowDrawArgsOffsetBytes,
svoRasterCoverageOverflowStatus
} from "../features/primary-visibility/webgpu-svo-brick-raster";
import {
SparseVoxelGBufferTargetArena,
SVO_GBUFFER_RENDER_TARGET_CONTRACT,
type SparseVoxelGBufferTextures,
type SparseVoxelGBufferViews,
} from "../features/primary-visibility/webgpu-svo-gbuffer-targets";
import {
createSvoPrimaryEntryPrepassWGSL,
SVO_PRIMARY_ENTRY_PREPASS_CONTRACT,
svoPrimaryEntryCullBindGroupLayoutEntries,
svoPrimaryEntryDrawBindGroupLayoutEntries,
svoPrimaryEntryInstanceOffsetBytes,
svoPrimaryEntryPublicationBytes,
} from "../features/primary-visibility/webgpu-svo-primary-entry-prepass";
import {
SVO_RIGID_RASTER_CONTRACT,
svoRigidRasterCoverageBridgeBindGroupLayoutEntries,
svoRigidRasterInputBindGroupLayoutEntries,
svoRigidRasterShader,
} from "../features/primary-visibility/webgpu-svo-rigid-raster";
import { SVO_CONE_RADIANCE_RECONSTRUCTION_CODES } from "../features/radiance/definition";
import {
buildSvoEnvironmentLighting,
SVO_ENVIRONMENT_LIGHTING_RECORD_STRIDE_BYTES,
SVO_ENVIRONMENT_LIGHTING_VERSION
} from "../features/radiance/svo-environment-lighting";
import {
packSvoFieldProgramArena,
SVO_FIELD_PROGRAM_BLOCK_WORDS, SVO_SAMPLED_VOLUME_TAG,
unpackSvoFieldProgram,
type SvoFieldProgram
} from "../features/scene-publication/svo-field-program";
import {
packSvoPrimitiveCandidateArena,
SVO_PRIMITIVE_CANDIDATE_ARENA_SIZE_BYTES,
SVO_PRIMITIVE_CANDIDATE_MAXIMUM_LEAVES,
type SvoPrimitiveCandidateArena,
type SvoPrimitiveCandidatePublication
} from "../features/scene-publication/svo-primitive-candidates";
import { SVO_PRIMITIVE_MOTION_STRIDE_BYTES } from "../features/scene-publication/svo-primitive-motion";
import { PublishedWords, uploadChangedWords } from "../features/scene-publication/svo-table-upload";
import {
createSvoScenePrimitiveBandWGSL,
packSvoScenePrimitiveBandParams,
readSvoScenePrimitiveCoverageAudit,
SVO_SCENE_PRIMITIVE_BAND_CONTRACT,
SVO_SCENE_PRIMITIVE_BAND_COUNTER_BYTES,
SVO_SCENE_PRIMITIVE_BAND_PARAMS_BYTES,
SVO_SCENE_PRIMITIVE_BAND_STATE_BYTES,
SVO_SCENE_PRIMITIVE_COVERAGE_AUDIT_BYTES,
svoScenePrimitiveBandComputeBindGroupLayoutEntries,
svoScenePrimitiveBandReadBindGroupLayoutEntries,
type SvoScenePrimitiveCoverageAudit
} from "../features/scene-publication/svo-scene-primitive-band";
import { SVO_FLUID_COVERAGE_BOUNDS_BYTES, type WebGpuSvoFluidCoverage } from "../features/scene-publication/webgpu-svo-fluid-coverage";
import { CLUSTER_BLOCK_COUNT_WORD,CLUSTER_BLOCK_FIELD_WORD,CLUSTER_BLOCK_LATTICE_LOBE_RADIUS_WORD,CLUSTER_BLOCK_LOBE_SPAN_WORD,CLUSTER_BLOCK_POINTS_WORD,CLUSTER_BLOCK_SEED_WORD,CLUSTER_BLOCK_SMOOTH_RADIUS_WORD,createSvoDryConeMarcherWGSL,createSvoDrySceneFragmentWGSL,drySceneShader,drySceneVertexShader,SVO_DRY_CONE_PREPASS_CONTRACT,SVO_DRY_NODE_MIP_PUBLICATION_MODE,SVO_DRY_SCENE_ARENA_LAYOUT,SVO_DRY_SCENE_CLUSTER_ARENA_SIZE_BYTES,SVO_DRY_SCENE_CLUSTER_CAPACITY,SVO_DRY_SCENE_FIELD_PROGRAM_CAPACITY,SVO_DRY_SCENE_MATERIAL_ARENA_SIZE_BYTES,SVO_DRY_SCENE_PIXEL_PROBE_GROUP,SVO_DRY_SCENE_REVERSED_Z_NEAR_M,SVO_DRY_SILHOUETTE_REFINEMENT_CONTRACT,SVO_DRY_VISIBILITY_FLAGS,SVO_DRY_VOXEL_LIGHT_CACHE_CONTRACT,SVO_DRY_WORLD_GI_CACHE_CONTRACT,SVO_SCENE_PRIMITIVE_COVERAGE_MAXIMUM_RECORDS,SVO_SCENE_PRIMITIVE_RASTER_CONTRACT,svoVisibilityTraceOffset,type SvoBrickOccupancyMode,type SvoConeLightingScale,type SvoDryOptimizationExperiments,type SvoDryShadingPath,type SvoDryTraversalMode } from "../features/shading/program";
import { resolveSvoPipelineComposition } from "./composition";
import {
disabledRenderStagesEqual,
NO_DISABLED_RENDER_STAGES,
type DisabledRenderStages,
} from "./render-stage-switches";
import {
DEFAULT_SVO_LIGHTING_OPTIONS,
type SvoLightingOptions,
type SvoLightingVisibilityStatus,
type SvoSilhouetteRefinementStatus,
} from "./svo-render-options";
import { DEFAULT_SVO_RENDER_TUNING,normalizeSvoRenderTuning,SVO_PRIMARY_LEAF_VISIT_HARD_LIMIT,type SvoLodMode,type SvoRenderTuning } from "./svo-render-tuning";

/** Lifecycle metadata lives with the sparse presentation programs it describes. */
export const svoPresentationResourcePlugin: ResourcePluginDefinition = Object.freeze({
  id: "presentation.svo-global",
  lane: "svo",
  label: "GLOBAL sparse voxel presentation",
  provides: ["sparse-voxel-presentation"] as const,
  blocks: "viewport",
  progressPhases: [{ id: "allocation", label: "Allocate" }, { id: "presentation", label: "Compile" }, { id: "warmup", label: "First frame" }],
  phaseCopy: {
    presentation: "Compiling and attaching the complete sparse presentation. Scene interaction resumes after its first fenced frame.",
    allocation: "Allocating sparse presentation targets while the last complete generation remains visible, when one exists.",
    warmup: "Publishing the first sparse frame behind a GPU completion fence.",
  },
});

/** Startup milestones for the sparse presentation plugin. Compilation,
 * attachment, and first presentation share one colocated task vocabulary so
 * the UI never has to invent a denominator. */
export const SVO_PRESENTATION_STARTUP_STAGES = Object.freeze([
  "Build sparse presentation shader sources",
  "Validate sparse presentation shader modules",
  "Compile sparse primary visibility pipeline",
  "Compile sparse brick culling programs",
  "Compile split visibility and lighting programs",
  "Compile raster rigid discovery programs",
  "Compile sparse cone fan-out programs",
  "Finalize sparse presentation resources",
  "Attach sparse renderer",
  "Submit first sparse frame",
] as const);

/** `{vertexCount, instanceCount, firstVertex, firstInstance}`. */
import { SKY_CAPTURE_BYTES, skyCaptureWords } from "../../core/photographic-sky";

const SVO_DRAW_INDIRECT_ARGS_BYTES = 16;
/** How often the arena-pressure tripwire samples; roughly once a second at 60 Hz. */
const SVO_SCENE_PRIMITIVE_COVERAGE_AUDIT_PERIOD_FRAMES = 60;

import {
mergeSvoPixelTrace,
withSvoPixelTraceConePrepass,
type SvoPixelTrace
} from "../features/diagnostics/svo-pixel-trace";
import {
SparseVoxelPixelTraceBuffers
} from "../features/diagnostics/webgpu-svo-pixel-trace";



export const SVO_DRY_RIGID_MOTION_CAPACITY = GPU_RIGID_BODY_CAPACITY;
export const SVO_DRY_RIGID_MOTION_UNIFORM_BYTES = SVO_DRY_RIGID_MOTION_CAPACITY * SVO_PRIMITIVE_MOTION_STRIDE_BYTES;
/** Single source of truth for every group-0 declaration and production layout entry. */
export const SVO_DRY_SCENE_BINDING_CONTRACT = Object.freeze([
  ...[0, 1].map((binding) => ({ binding, type: "uniform" as const })),
  // Structure, scene-owner payload, authored scene arena, optional derived
  // traversal, and the accepted exact planar-terminal catalogue.
  ...[2, 3, 4, 5, 6].map((binding) => ({ binding, type: "read-only-storage" as const })),
  { binding: 9, type: "uniform" as const },
  ...[13, 14].map((binding) => ({ binding, type: "uniform" as const })),
  { binding: 15, type: "texture-2d-unfilterable" as const },
  { binding: 16, type: "texture-3d-float" as const },
  { binding: 17, type: "filtering-sampler" as const },
  { binding: 18, type: "texture-2d-uint" as const },
  // Evolving fluid coverage. Sampled, like the node-mip atlas, so water shadows
  // cost the fragment stage a texture unit rather than another storage buffer.
  { binding: 19, type: "texture-3d-float" as const },
  // Node-mip page table: an occupancy-sized (level, page) -> slot hash in a
  // sampled rgba32uint texture, which preserves the fragment-stage
  // storage-buffer ceiling while replacing directory searches.
  { binding: 20, type: "texture-2d-uint" as const },
  ...[21, 22, 23, 24].map((binding) => ({ binding, type: "texture-3d-float" as const })),
  // Exact zero-radiance certificate by physical page slot. Keeping this in a
  // sampled uint texture avoids another fragment-stage storage buffer.
  { binding: 25, type: "texture-2d-uint" as const },
  // Live derived pages publish validity independently from their stable atlas
  // slots. Zero means dirty/unavailable and must be rejected before sampling.
  { binding: 26, type: "texture-2d-uint" as const },
  { binding: 27, type: "texture-2d-uint" as const },
  { binding: 28, type: "texture-2d-array-float" as const },
  { binding: 29, type: "storage" as const },
] as const);

export function sparseVoxelDrySceneBindGroupLayoutEntries(
  traversalMode: SvoDryTraversalMode = "hybrid",
): GPUBindGroupLayoutEntry[] {
  // The compact 2x2 kernels need traversal, node-mip, lighting, and rigid-body
  // inputs, but not material shading or dormant traversal variants.
  // Keeping those fragment-only also stays below WebGPU's per-stage storage
  // binding limit on Apple GPUs.
  // Specular diagnostics (29) are written only by fragment shading. Exposing
  // them to compute would push mesh construction from 10 storage buffers to
  // 11, even though its entry points never access that buffer.
  const computeBindings = new Set([0, 1, 2, 3, 4, 5, 6, 9, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28]);
  // Raster analytic impostors consume the camera/body uniforms, their scene
  // record arena, and the live primitive-count/structural-offset parameters.
  const vertexBindings = new Set([0, 1, 2, 3, 4, 6, 9]);
  const usesDerivedTraversal = traversalMode === "compact" || traversalMode === "wide" || traversalMode === "hybrid";
  return SVO_DRY_SCENE_BINDING_CONTRACT
    .filter(({ binding }) => binding !== 5 || usesDerivedTraversal)
    .map(({ binding, type }): GPUBindGroupLayoutEntry => {
    const visibility = GPUShaderStage.FRAGMENT
      | (computeBindings.has(binding) ? GPUShaderStage.COMPUTE : 0)
      | (vertexBindings.has(binding) ? GPUShaderStage.VERTEX : 0);
    if(type === "texture-2d-unfilterable")return {binding,visibility,texture:{sampleType:"unfilterable-float",viewDimension:"2d"}};
    if (type === "texture-2d-array-float") return { binding, visibility, texture: { sampleType: "float", viewDimension: "2d-array" } };
    if (type === "texture-3d-float") return { binding, visibility, texture: { sampleType: "float", viewDimension: "3d" } };
    if (type === "texture-2d-uint") return { binding, visibility, texture: { sampleType: "uint", viewDimension: "2d" } };
    if (type === "filtering-sampler") return { binding, visibility, sampler: { type: "filtering" } };
    return { binding, visibility, buffer: { type } };
    });
}

export function svoSurfaceMeshComputeBindGroupLayoutEntries(): GPUBindGroupLayoutEntry[] {
  return [30, 32, 34, 40, 41].map(binding => ({
    binding, visibility: GPUShaderStage.COMPUTE,
    buffer: { type: binding === 41 ? "read-only-storage" : "storage" },
  }));
}

const CLUSTER_BLOCK_LATTICE_PERIOD_WORD = 5;
const CLUSTER_BLOCK_JITTER_WORD = 6;
const CLUSTER_BLOCK_ANISOTROPY_WORD = 7;
const CLUSTER_BLOCK_LOBE_SPAN_SPREAD_WORD = 9;
const CLUSTER_BLOCK_DISPLACEMENT_WORD = 10;

export function svoDrySceneClusterReference(index: number): number {
  if (!Number.isInteger(index) || index < 0 || index >= SVO_DRY_SCENE_CLUSTER_CAPACITY) {
    throw new RangeError(`Cluster index ${index} is outside the arena's ${SVO_DRY_SCENE_CLUSTER_CAPACITY}-block capacity`);
  }
  return SVO_DRY_SCENE_ARENA_LAYOUT.clusterOffsetBytes / Uint32Array.BYTES_PER_ELEMENT
    + index * SVO_SMOOTH_UNION_CLUSTER_ARENA_WORDS;
}

/**
 * Word offset of field-program tape block `index` in the scene arena.
 *
 * A word offset rather than a slot, for the reason the terrain and cluster
 * references are: a shader handed this number reads the block with no further
 * indirection. It is also what makes a stale reference *checkable* — the block
 * stride is fixed, so an offset that is not a block start is a corrupt word and
 * not a tape read from the middle of its neighbour.
 */
export function svoDrySceneFieldProgramReference(index: number): number {
  if (!Number.isInteger(index) || index < 0 || index >= SVO_DRY_SCENE_FIELD_PROGRAM_CAPACITY) {
    throw new RangeError(
      `Field-program index ${index} is outside the arena's ${SVO_DRY_SCENE_FIELD_PROGRAM_CAPACITY}-block capacity`,
    );
  }
  return SVO_DRY_SCENE_ARENA_LAYOUT.fieldProgramOffsetBytes / Uint32Array.BYTES_PER_ELEMENT
    + index * SVO_FIELD_PROGRAM_BLOCK_WORDS;
}

/**
 * Pack every tape into the arena's field-program region, in publication order,
 * so block `i` is what `svoDrySceneFieldProgramReference(i)` names.
 *
 * An unfilled block stays zeroed, and a zeroed block decodes as a tape with no
 * ops — which evaluates to the "not resolved" distance both the CPU resolver and
 * the shader reject. A record that names one therefore renders as nothing and
 * reports itself invalid, rather than as the smooth source solid a plausible
 * default would produce.
 */
export function packSvoDrySceneFieldPrograms(
  programs: readonly SvoFieldProgram[],
): Uint32Array<ArrayBuffer> {
  if (programs.length > SVO_DRY_SCENE_FIELD_PROGRAM_CAPACITY) {
    throw new RangeError(
      `Scene publishes ${programs.length} field programs, above the arena's ${SVO_DRY_SCENE_FIELD_PROGRAM_CAPACITY}`,
    );
  }
  return packSvoFieldProgramArena(programs, SVO_DRY_SCENE_FIELD_PROGRAM_CAPACITY);
}

/**
 * CPU mirror of the shader's tape decode, for the analytic oracles and captures.
 *
 * The same rejection discipline as the cluster resolver beside it, and for the
 * same reason: an oracle that resolves a tape the GPU treats as unresolved
 * reports a surface the frame does not contain, which is the one failure a
 * parity test cannot tell apart from a shading bug.
 */
export function svoDrySceneFieldProgramResolver(packed: Uint32Array | undefined): SvoFieldProgramResolver {
  const base = SVO_DRY_SCENE_ARENA_LAYOUT.fieldProgramOffsetBytes / Uint32Array.BYTES_PER_ELEMENT;
  return (fieldProgramReference: number) => {
    if (!packed) return undefined;
    const offset = fieldProgramReference - base;
    if (offset < 0 || offset % SVO_FIELD_PROGRAM_BLOCK_WORDS !== 0) return undefined;
    if (offset + SVO_FIELD_PROGRAM_BLOCK_WORDS > packed.length) return undefined;
    // A never-filled block claims zero ops, and a tape with no ops has no result
    // register anything wrote. Unpacking it would produce a program the
    // validator refuses, so it is refused here instead — the "not resolved"
    // answer, which is what the shader's own probe reports for the same block.
    if (packed[offset] === 0) return undefined;
    try {
      return unpackSvoFieldProgram(packed, offset / SVO_FIELD_PROGRAM_BLOCK_WORDS);
    } catch {
      return undefined;
    }
  };
}

/**
 * Pack every cluster's packing into the arena's cluster region, in publication
 * order, so block `i` is what `svoDrySceneClusterReference(i)` names.
 *
 * An unfilled block stays zeroed, and a zeroed block reads as a lattice with a
 * zero lobe radius — the "not resolved" encoding both the CPU resolver and the
 * shader reject. A cluster record that names one therefore renders as nothing
 * and reports itself invalid, rather than as the smooth ellipsoid a plausible
 * default would produce.
 */
export function packSvoDrySceneClusters(
  packings: readonly SvoSmoothUnionClusterPacking[],
): Uint32Array<ArrayBuffer> {
  if (packings.length > SVO_DRY_SCENE_CLUSTER_CAPACITY) {
    throw new RangeError(`Scene publishes ${packings.length} clusters, above the arena's ${SVO_DRY_SCENE_CLUSTER_CAPACITY}`);
  }
  const buffer = new ArrayBuffer(SVO_DRY_SCENE_CLUSTER_ARENA_SIZE_BYTES);
  const words = new Uint32Array(buffer);
  const floats = new Float32Array(buffer);
  packings.forEach((packing, index) => {
    const base = index * SVO_SMOOTH_UNION_CLUSTER_ARENA_WORDS;
    const field = svoClusterFieldName(packing);
    // The header every field shares, and the one word that says which field
    // the rest of the block is. `count` is deliberately one slot for three
    // meanings: it is the only per-field cardinal, and giving each its own
    // word would leave two of them zero in every block ever published.
    words[base + CLUSTER_BLOCK_FIELD_WORD] = SVO_CLUSTER_FIELD_TABLE[field].code;
    words[base + CLUSTER_BLOCK_SEED_WORD] = packing.seed >>> 0;
    floats[base + CLUSTER_BLOCK_SMOOTH_RADIUS_WORD] = packing.smoothRadius_m;
    if (packing.field === "noise-foliage") {
      words[base + CLUSTER_BLOCK_COUNT_WORD] = 2;
      floats[base + CLUSTER_BLOCK_LATTICE_LOBE_RADIUS_WORD] = packing.detailPeriod_m;
      floats[base + CLUSTER_BLOCK_LATTICE_PERIOD_WORD] = packing.clusterPeriod_m;
      floats[base + CLUSTER_BLOCK_JITTER_WORD] = packing.threshold;
      floats[base + CLUSTER_BLOCK_ANISOTROPY_WORD] = packing.clusterWeight;
      floats[base + CLUSTER_BLOCK_LOBE_SPAN_WORD] = packing.detailWeight;
      floats[base + CLUSTER_BLOCK_LOBE_SPAN_SPREAD_WORD] = packing.interiorBias;
      floats[base + CLUSTER_BLOCK_DISPLACEMENT_WORD] = packing.filterWidth_m ?? 0;
      return;
    }
    if (packing.field === "seeded-lobes") {
      words[base + CLUSTER_BLOCK_COUNT_WORD] = packing.lobeCount >>> 0;
      floats[base + CLUSTER_BLOCK_ANISOTROPY_WORD] = packing.anisotropy;
      // Defaulted here rather than in the shader. The block is the ABI, and a
      // shader that substituted its own default for an absent parameter would
      // be a second place the default lives — which is the arrangement this
      // whole file exists to avoid.
      floats[base + CLUSTER_BLOCK_LOBE_SPAN_WORD] = packing.lobeSpan ?? SVO_CLUSTER_LOBE_DEFAULT_SPAN;
      floats[base + CLUSTER_BLOCK_LOBE_SPAN_SPREAD_WORD] = packing.lobeSpanSpread ?? SVO_CLUSTER_LOBE_DEFAULT_SPAN_SPREAD;
      floats[base + CLUSTER_BLOCK_DISPLACEMENT_WORD] = packing.displacement ?? SVO_CLUSTER_LOBE_DEFAULT_DISPLACEMENT;
      return;
    }
    if (packing.field === "tapered-sweep") {
      words[base + CLUSTER_BLOCK_COUNT_WORD] = packing.points.length >>> 0;
      packing.points.forEach((point, pointIndex) => {
        const pointBase = base + CLUSTER_BLOCK_POINTS_WORD + pointIndex * 4;
        floats.set([point.position_m.x, point.position_m.y, point.position_m.z, point.radius_m], pointBase);
      });
      return;
    }
    words[base + CLUSTER_BLOCK_COUNT_WORD] = (packing.octaves ?? 1) >>> 0;
    floats[base + CLUSTER_BLOCK_LATTICE_LOBE_RADIUS_WORD] = packing.latticeLobeRadius_m;
    floats[base + CLUSTER_BLOCK_LATTICE_PERIOD_WORD] = packing.latticePeriod_m;
    floats[base + CLUSTER_BLOCK_JITTER_WORD] = packing.jitter;
  });
  return words;
}

/**
 * Say so, loudly, when a scene publishes an aggregate whose block never arrived.
 *
 * An aggregate that cannot resolve its packing draws *nothing* — the shader
 * rejects it as invalid rather than falling back to its lobe, which is the
 * right call because a smooth ellipsoid is a shape the scene never asked for.
 * The failure is therefore silent by construction, and it is one assembly site
 * away at all times: `SparseVoxelDrySceneData` is built by hand in the renderer
 * and again in the headless harness, and the first headless frame after this
 * kind landed drew every aggregate in the scene as nothing at all because
 * one of them had not been taught the field.
 *
 * A console warning is the right shape for it because the GPU smoke lane
 * already fails on any `[svo]` warning, so a forgotten upload fails CI rather
 * than being noticed by eye in a frame nobody happened to look at.
 */
/** The region a scene without aggregates or tapes publishes: nothing, which clears what the last one left. */
const NO_PUBLISHED_WORDS = new Uint32Array(0);

/**
 * Whether a light moved, turned, changed shape or changed kind between two
 * publications — anything but its colour and strength, which are words 8..11
 * of a record and do not decide what it reaches.
 */
function lightGeometryMoved(previous: Uint32Array | undefined, next: Uint32Array | undefined): boolean {
  if (previous === next) return false;
  if (!previous || !next || previous.length !== next.length) return true;
  for (let index = 0; index < next.length; index += 1) {
    const word = index % SVO_LIGHT_RECORD_WORDS;
    // The last word is the publication's revision, not the light.
    if (word >= 8 && word < 12 || word === SVO_LIGHT_RECORD_WORDS - 1) continue;
    if (previous[index] !== next[index]) return true;
  }
  return false;
}

function warnOnUnresolvedClusters(scene: SparseVoxelDrySceneData): void {
  const records = scene.primitiveRecords;
  if (!records?.length) return;
  const resolve = svoDrySceneClusterResolver(scene.clusterBlocks);
  let unresolved = 0;
  let clusters = 0;
  for (let base = 0; base + SVO_PRIMITIVE_RECORD_WORDS <= records.length; base += SVO_PRIMITIVE_RECORD_WORDS) {
    if (records[base + 3] !== SVO_PRIMITIVE_KINDS.smoothUnionCluster) continue;
    clusters += 1;
    if (!resolve(records[base + 13])) unresolved += 1;
  }
  if (unresolved === 0) return;
  // The two causes read very differently at the call site and the fix is not
  // the same: an assembly site that never carried `clusterBlocks` at all is a
  // forgotten field on a hand-built `SparseVoxelDrySceneData`, while a block
  // that arrived and was rejected is a field the packer and the resolver
  // disagree about — a layout drift rather than a plumbing one.
  const cause = scene.clusterBlocks
    ? "their blocks arrived and were rejected: check the field code and the per-field validity rule"
    : "this scene published no cluster blocks at all: check that the assembly site carries `clusterBlocks`";
  console.warn(`[svo] ${unresolved} of ${clusters} aggregate records name an unresolved cluster block; ${cause}. They will draw as nothing`);
}

/**
 * CPU mirror of the shader's block decode, for the analytic oracles and captures.
 *
 * Every rejection here has a shader counterpart in `svoClusterPackingValid`,
 * and both must reject the same blocks: an oracle that resolves a packing the
 * GPU treats as invalid reports a surface the frame does not contain, which is
 * the one failure a parity test cannot tell apart from a shading bug.
 */
export function svoDrySceneClusterResolver(packed: Uint32Array | undefined): SvoClusterResolver {
  const clusterBase = SVO_DRY_SCENE_ARENA_LAYOUT.clusterOffsetBytes / Uint32Array.BYTES_PER_ELEMENT;
  return (clusterReference: number) => {
    if (!packed) return undefined;
    const offset = clusterReference - clusterBase;
    // The slot stride is what makes this check possible at all: an offset that
    // is not a block start is a stale or corrupt reference, not a packing read
    // from the middle of its neighbour.
    if (offset < 0 || offset % SVO_SMOOTH_UNION_CLUSTER_ARENA_WORDS !== 0) return undefined;
    if (offset + SVO_SMOOTH_UNION_CLUSTER_ARENA_WORDS > packed.length) return undefined;
    const floats = new Float32Array(packed.buffer, packed.byteOffset, packed.length);
    const entry = svoClusterFieldByCode(packed[offset + CLUSTER_BLOCK_FIELD_WORD]);
    if (!entry) return undefined;
    const seed = packed[offset + CLUSTER_BLOCK_SEED_WORD] >>> 0;
    const count = packed[offset + CLUSTER_BLOCK_COUNT_WORD];
    const smoothRadius_m = floats[offset + CLUSTER_BLOCK_SMOOTH_RADIUS_WORD];
    if (entry.name === "noise-foliage") {
      const detailPeriod_m = floats[offset + CLUSTER_BLOCK_LATTICE_LOBE_RADIUS_WORD];
      const clusterPeriod_m = floats[offset + CLUSTER_BLOCK_LATTICE_PERIOD_WORD];
      const clusterWeight = floats[offset + CLUSTER_BLOCK_ANISOTROPY_WORD];
      const detailWeight = floats[offset + CLUSTER_BLOCK_LOBE_SPAN_WORD];
      if (!(detailPeriod_m > 0) || !(clusterPeriod_m > 0) || !(clusterWeight + detailWeight > 0)) return undefined;
      return {
        field: "noise-foliage", seed, smoothRadius_m, detailPeriod_m, clusterPeriod_m,
        threshold: floats[offset + CLUSTER_BLOCK_JITTER_WORD], clusterWeight, detailWeight,
        interiorBias: floats[offset + CLUSTER_BLOCK_LOBE_SPAN_SPREAD_WORD],
        filterWidth_m: floats[offset + CLUSTER_BLOCK_DISPLACEMENT_WORD],
      };
    }
    if (entry.name === "seeded-lobes") {
      const anisotropy = floats[offset + CLUSTER_BLOCK_ANISOTROPY_WORD];
      const lobeSpan = floats[offset + CLUSTER_BLOCK_LOBE_SPAN_WORD];
      if (!(count >= 1) || !(anisotropy >= 1) || !(lobeSpan > 0)) return undefined;
      return {
        field: "seeded-lobes", seed, smoothRadius_m, lobeCount: count, anisotropy, lobeSpan,
        lobeSpanSpread: floats[offset + CLUSTER_BLOCK_LOBE_SPAN_SPREAD_WORD],
        displacement: floats[offset + CLUSTER_BLOCK_DISPLACEMENT_WORD],
      };
    }
    if (entry.name === "tapered-sweep") {
      if (count < 2 || count > SVO_CLUSTER_SWEEP_MAXIMUM_POINTS) return undefined;
      const points = Array.from({ length: count }, (_unused, index) => {
        const base = offset + CLUSTER_BLOCK_POINTS_WORD + index * 4;
        return {
          position_m: { x: floats[base], y: floats[base + 1], z: floats[base + 2] },
          radius_m: floats[base + 3],
        };
      });
      if (!points.every((point) => point.radius_m > 0)) return undefined;
      return { field: "tapered-sweep", seed, smoothRadius_m, points };
    }
    // The zeroed block lands here — field code 0 is the lattice — and is
    // rejected by its own radii, which is what the "never filled" case has
    // always relied on.
    const latticeLobeRadius_m = floats[offset + CLUSTER_BLOCK_LATTICE_LOBE_RADIUS_WORD];
    const latticePeriod_m = floats[offset + CLUSTER_BLOCK_LATTICE_PERIOD_WORD];
    if (!(latticeLobeRadius_m > 0) || !(latticePeriod_m > 0) || !(count >= 1)) return undefined;
    return {
      latticeLobeRadius_m,
      latticePeriod_m,
      jitter: floats[offset + CLUSTER_BLOCK_JITTER_WORD],
      smoothRadius_m,
      seed,
      octaves: count,
    };
  };
}

/** Lattice store overflow is copied every this many frames and mapped half a period later. */
const SVO_LATTICE_OVERFLOW_POLL_FRAMES = 30;

/** Packed dry-scene parameters. */
export const SVO_DRY_SCENE_PARAMS_LAYOUT = Object.freeze({
  sizeBytes: 704,
  meshFilterWordOffset: 160,
  // Words 24..27 are the retired thin-glass lane, kept reserved (and zero) so
  // every later lane holds its offset.
  /** count, generation, stride bytes, reserved for accepted planar terminals. */
  planarBoundaryWordOffset: 28,
  materialPublicationWordOffset: 32,
  nodeMipWordOffset: 36,
  nodeMipAtlasWordOffset: 40,
  wideFanoutWordOffset: 44,
  nodeMipLevelStartWordOffset: 48,
  nodeMipOriginWordOffset: 60,
  /** Packed SvoFluidCoverageFrame; the 256-byte block above is fully spoken for. */
  fluidCoverageWordOffset: 64,
  /** Five vec4 lanes of bounded runtime rendering controls. */
  tuningWordOffset: 76,
  /** x: page-table hash entries; w: published/usable. */
  nodeMipDirectWordOffset: 96,
  /**
   * Eight words the frame copies from the fluid coverage owner's bounds
   * buffer: xyz of (dimensions - minimum texel), then xyz of (maximum + 1);
   * all zero is "no box". Params writes leave them zero and the copy lands
   * after, in the same frame's command stream.
   */
  fluidClipWordOffset: 100,
  /** Four reserved words, the tail of the retired dense page table's Z-slab offsets. */
  nodeMipReservedWordOffset: 108,
  /**
   * x: matching radiance generation; y: complete and usable;
   * z: finest level with a radiance page; w: the slot its atlas begins at.
   */
  tetrahedralRadianceWordOffset: 112,
  /** xyz: complete sparse-lighting world extent in metres. */
  nodeMipExtentWordOffset: 116,
  /** xyzw: GI bounce, broad occlusion, diffuse environment, direct key. */
  giLightingWordOffset: 120,
  /** xy: GI aperture and cone count; zw reserved. */
  giConesWordOffset: 124,
  /**
   * xyz: centre of one sphere enclosing every rigid body; w: its radius, or a
   * negative radius when the scene has no bodies at all. Shadow and contact
   * rays test this before they touch the body array, which is why it is worth a
   * uniform lane of its own.
   */
  rigidBoundsWordOffset: 128,
  /** primitive offset, BVH node count, root node, complete render revision. */
  primitiveCandidatesWordOffset: 132,
  /** u32 word offsets of control, publication, nodes, and leaves in the structural arena. */
  structureOffsetsWordOffset: 136,
  /** Optional derived traversal word offsets (wide pages, wide descriptors). */
  derivedTraversalWordOffset: 140,
  /**
   * Live level-of-detail controls, deliberately a uniform rather than a shader
   * constant: the panel's mode switch and both sliders must move without a
   * pipeline rebuild, and an A/B over the threshold has to be interleavable.
   *
   * x: bitcast f32 screen-space threshold at the contract's reference height;
   * y: `SVO_LOD_MODE_*`; z: fixed level; w: filtered voxel-mesh detail
   * threshold in reference pixels, zero for the exact boundary mesh.
   *
   * `w` used to carry the surface-reconstruction arm. There is one arm now — the
   * normal is baked into the voxel — so nothing selects between them.
   */
  lodWordOffset: 144,
  /**
   * Where scene identity lives inside the payload arena bound at binding 3.
   *
   * xyzw: occupancy mask, record mask, per-leaf header, blob arena — the four
   * banded lane bases, as u32 word offsets, exactly as
   * `tree.bandedLaneWordOffsets` publishes them to the voxeliser. Zero on a
   * `dense` world, where the codec that would read them is not compiled at all.
   *
   * A uniform rather than a shader constant because the offsets are a property of
   * the *arena*, and one renderer outlives several: a world rebuilt at a
   * different capacity moves every lane, and a baked constant would then address
   * the previous one — a plausible read in the wrong lane, which is a frame with
   * holes rather than a validation failure.
   */
  payloadLaneWordOffset: 148,
  /**
   * x: dense scene-geometry lane base; y: the flat owner lane's base, read by
   * the `dense` arm; z: voxel capacity. w packs the payload mode in bits 0..7,
   * geometry stride words in 8..15, fraction word in 16..23, and packed-format
   * presence in bit 24.
   */
  payloadLane1WordOffset: 152,
  /**
   * x: is the primary entry-seed plane live this frame?
   *
   * A uniform rather than a shader constant for the same reason `lod` is one:
   * the RENDER panel's `primary-entry-prepass` switch has to withhold the pass
   * without rebuilding a pipeline, and an A/B over it has to be interleavable.
   * It cannot be inferred from the plane itself — an unwritten texel *means*
   * "no voxel leaf on this ray", which is a proof of absence the prepass earns
   * by drawing every leaf, so a stale or cleared plane would read as a legal
   * answer and resolve the frame to sky. Zero here is the only signal that
   * says "unknown": the fragment then descends from the root, exactly as a
   * build compiled without the prepass does.
   *
   * yzw reserved.
   */
  primaryEntryWordOffset: 156,
  /**
   * The analytic ground beyond a terrain shell (`SvoGroundPlane`), two lanes
   * appended after `meshFilterNormals` so every shorter mirror of `DryParams`
   * (cone fanout, brick raster, the entry prepass) keeps its prefix.
   *
   * x: enabled (1) or not (0); y: plane height in metres; z: haze e-folding
   * distance in metres; w reserved. The next lane is the footprint AABB in
   * plan: minX, minZ, maxX, maxZ.
   */
  groundPlaneWordOffset: 168,
} as const);

/** Low-byte `dry.payloadLanes1.w` codes. Mirrors `SparseBrickLeafPayloadMode`. */
export const SVO_DRY_LEAF_PAYLOAD_MODES = Object.freeze({
  dense: 0, occupancy: 1, banded: 2,
} satisfies Record<SparseBrickLeafPayloadMode, number>);

/** `dry.lod.y` codes. Mirrors `SvoLodMode`; the shader constants are in `svoLodDescentWGSL`. */
export const SVO_LOD_MODES = Object.freeze({
  "screen-space": 0,
  "fixed-level": 1,
} satisfies Record<SvoLodMode, number>);
export const SVO_DRY_SCENE_SHADOW_BIAS_CELLS = 0.02;
/**
 * Sparse-cell widths a shadow cone's origin escapes along the geometric normal
 * before marching. The node-mip march samples trilinear coverage, so a cone
 * that starts on the receiving surface (the hard-ray 0.02-cell bias) reads the
 * receiver's own solid coverage for its first steps; the accumulated
 * self-occlusion changes in visible bands with grazing angle and light
 * distance. Half a voxel clears the origin's own trilinear support without
 * visibly detaching contact shadows (0.25 still banded on grazing terrain,
 * 0.75 measurably lifted mushroom-stem contact shadows).
 */
export const SVO_DRY_SCENE_CONE_SHADOW_NORMAL_ESCAPE_CELLS = 0.5;
/**
 * Fine cells cleared between a FINITE emitter's near surface and a shadow
 * cone's march endpoint. The march used to end exactly at the emitter surface,
 * so the last samples' trilinear/mip support read the emitter's own voxelized
 * solid coverage, and the accumulated amount aliased with the receiver's
 * distance modulo the step size (concentric rings around point lights, plus a
 * hard-edged bright disc where the march was skipped entirely). The clearance
 * is a FIXED cell count so the endpoint - and with it the light-anchored
 * ladder the marcher walks over the far half of the cone - stays world-locked
 * around the emitter for every receiver.
 */
export const SVO_DRY_SCENE_CONE_EMITTER_CLEARANCE_CELLS = 3;
export const SVO_DRY_SCENE_LIGHTING_ARENA_LAYOUT = Object.freeze({
  metadataWordOffset: 0,
  lightWordOffset: 4,
  environmentWordOffset: 4 + SVO_LIGHT_MAXIMUM_RECORDS * SVO_LIGHT_RECORD_WORDS,
  sizeBytes: 16 + SVO_LIGHT_MAXIMUM_RECORDS * SVO_LIGHT_RECORD_STRIDE_BYTES + SVO_ENVIRONMENT_LIGHTING_RECORD_STRIDE_BYTES,
} as const);
if (svoVisibilityTraceOffset < 0) throw new Error("SVO visibility WGSL trace marker is missing");

export interface SvoDirectionalSceneBounds {
  width_m: number;
  height_m: number;
  depth_m: number;
}

/**
 * Finite distance from a point to the directional-light exit of the authored
 * container domain. This CPU mirror keeps secondary-ray clipping testable.
 */
export function directionalLightSceneExitDistance(
  position_m: { x: number; y: number; z: number },
  directionToLight: { x: number; y: number; z: number },
  bounds: SvoDirectionalSceneBounds,
): number {
  const dimensions = [bounds.width_m, bounds.height_m, bounds.depth_m];
  if ([position_m.x, position_m.y, position_m.z, directionToLight.x, directionToLight.y, directionToLight.z, ...dimensions]
    .some((value) => !Number.isFinite(value)) || dimensions.some((value) => !(value > 0))) return 0;
  const magnitude = Math.hypot(directionToLight.x, directionToLight.y, directionToLight.z);
  if (!(magnitude > 1e-12)) return 0;
  const origin = [position_m.x, position_m.y, position_m.z];
  const direction = [directionToLight.x / magnitude, directionToLight.y / magnitude, directionToLight.z / magnitude];
  const minimum = [-0.5 * bounds.width_m, 0, -0.5 * bounds.depth_m];
  const maximum = [0.5 * bounds.width_m, bounds.height_m, 0.5 * bounds.depth_m];
  let enter = 0;
  let exit = Number.POSITIVE_INFINITY;
  for (let axis = 0; axis < 3; axis += 1) {
    if (Math.abs(direction[axis]) <= 1e-12) {
      if (origin[axis] < minimum[axis] || origin[axis] > maximum[axis]) return 0;
      continue;
    }
    const first = (minimum[axis] - origin[axis]) / direction[axis];
    const second = (maximum[axis] - origin[axis]) / direction[axis];
    enter = Math.max(enter, Math.min(first, second));
    exit = Math.min(exit, Math.max(first, second));
    if (exit < enter) return 0;
  }
  return Number.isFinite(exit) ? Math.max(0, exit) : 0;
}

/** Metadata-level validation for the producer-owned direct-index PBR table. */
export function canConsumeSparseVoxelPbrMaterials(source: SparseVoxelSceneRenderSource | undefined): boolean {
  const publication = source?.pbrMaterials;
  if (!publication
    || publication.strideBytes !== SVO_MATERIAL_RECORD_STRIDE_BYTES
    || !Number.isSafeInteger(publication.count) || publication.count < 2 || publication.count > 0xffff_ffff
    || !Number.isSafeInteger(publication.revision) || publication.revision < 1 || publication.revision > 0xffff_ffff
    || !publication.binding?.buffer) return false;
  const requiredBytes = publication.count * SVO_MATERIAL_RECORD_STRIDE_BYTES;
  return publication.binding.size === undefined || publication.binding.size >= requiredBytes;
}

/** Validate source metadata and its renderer-owned CPU mirror without reading GPU state back. */
export function canConsumeSparseVoxelLighting(
  scene: SparseVoxelDrySceneData | undefined,
): boolean {
  if (!scene?.lightRecords || !scene.environmentLightingRecord
    || !Number.isSafeInteger(scene.lightRevision) || scene.lightRevision! < 1 || scene.lightRevision! > 0xffff_ffff
    || scene.lightRecords.byteLength < SVO_LIGHT_RECORD_STRIDE_BYTES
    || scene.lightRecords.byteLength > SVO_LIGHT_MAXIMUM_RECORDS * SVO_LIGHT_RECORD_STRIDE_BYTES
    || scene.lightRecords.byteLength % SVO_LIGHT_RECORD_STRIDE_BYTES !== 0
    || scene.environmentLightingRecord.byteLength !== SVO_ENVIRONMENT_LIGHTING_RECORD_STRIDE_BYTES
    || !scene.environmentLightingCacheKey) return false;
  const lightWords = scene.lightRecords;
  const lightIds = new Set<number>();
  const lightCount = lightWords.byteLength / SVO_LIGHT_RECORD_STRIDE_BYTES;
  for (let index = 0; index < lightCount; index += 1) {
    const identity = index * SVO_LIGHT_RECORD_WORDS + 24;
    const kind = lightWords[identity], lightId = lightWords[identity + 1], revision = lightWords[identity + 3];
    if (!SVO_LIGHT_KIND_CODES.has(kind) || lightId === 0 || lightIds.has(lightId) || revision !== scene.lightRevision) return false;
    lightIds.add(lightId);
  }
  const environmentWords = scene.environmentLightingRecord;
  return environmentWords[21] === scene.lightRevision && environmentWords[22] === SVO_ENVIRONMENT_LIGHTING_VERSION;
}

/** Build one renderer-owned live lighting publication from canonical scene data. */
export function buildSparseVoxelDrySceneLightingMirrors(
  scene: SceneDescription,
  revision: number,
): Pick<SparseVoxelDrySceneData, "lightRecords" | "lightRevision" | "environmentLightingRecord" | "environmentLightingCacheKey"> | undefined {
  if (!Number.isSafeInteger(revision) || revision < 1 || revision > 0xffff_ffff) return undefined;
  try {
    const sceneLights = buildSvoSceneLights(scene, { revision, maximumRecords: SVO_LIGHT_MAXIMUM_RECORDS });
    const environmentLighting = buildSvoEnvironmentLighting(
      scene.environment ?? "default", revision, svoSceneEnvironmentLightingOptions(scene));
    return {
      lightRecords: sceneLights.packedRecords,
      lightRevision: sceneLights.revision,
      environmentLightingRecord: environmentLighting.packedRecord,
      environmentLightingCacheKey: environmentLighting.cacheKey,
    };
  } catch {
    return undefined;
  }
}

/** Pack validated CPU mirrors into one uniform arena outside the four-storage-buffer contract. */
export function packSparseVoxelDrySceneLightingArena(
  scene: SparseVoxelDrySceneData | undefined,
): Uint32Array<ArrayBuffer> | undefined {
  if (!canConsumeSparseVoxelLighting(scene)) return undefined;
  const lightCount = scene!.lightRecords!.byteLength / SVO_LIGHT_RECORD_STRIDE_BYTES;
  const packed = new Uint32Array(new ArrayBuffer(SVO_DRY_SCENE_LIGHTING_ARENA_LAYOUT.sizeBytes));
  packed.set([lightCount, scene!.lightRevision!, scene!.lightRevision!, SVO_ENVIRONMENT_LIGHTING_VERSION], SVO_DRY_SCENE_LIGHTING_ARENA_LAYOUT.metadataWordOffset);
  packed.set(scene!.lightRecords!, SVO_DRY_SCENE_LIGHTING_ARENA_LAYOUT.lightWordOffset);
  packed.set(scene!.environmentLightingRecord!, SVO_DRY_SCENE_LIGHTING_ARENA_LAYOUT.environmentWordOffset);
  return packed;
}

/** Candidate indices that have packed beside their records once already. */
const consumablePrimitiveCandidates = new WeakSet<object>();

export function canConsumeSparseVoxelPrimitiveCandidates(scene: SparseVoxelDrySceneData | undefined): boolean {
  const primitiveCount = scene?.primitiveRecords.byteLength
    ? scene.primitiveRecords.byteLength / SVO_PRIMITIVE_RECORD_STRIDE_BYTES
    : 0;
  if (primitiveCount > SVO_PRIMITIVE_CANDIDATE_MAXIMUM_LEAVES) return false;
  if (!scene?.primitiveCandidates) return false;
  // An index is immutable, so one that packed once packs again beside records
  // of the length it was built for; only that length is left to ask about.
  if (consumablePrimitiveCandidates.has(scene.primitiveCandidates)) {
    return scene.primitiveRecords.byteLength === scene.primitiveCandidates.primitiveCount * SVO_PRIMITIVE_RECORD_STRIDE_BYTES;
  }
  try {
    packSvoPrimitiveCandidateArena(scene.primitiveRecords, scene.primitiveCandidates);
    consumablePrimitiveCandidates.add(scene.primitiveCandidates);
    return true;
  } catch {
    return false;
  }
}

export function canEncodeSparseVoxelDryScene(
  source: SparseVoxelSceneRenderSource | undefined,
  scene: SparseVoxelDrySceneData | undefined
): boolean {
  return sparseVoxelDrySceneContractFailure(source, scene) === undefined;
}

/** Exact fail-closed reason for the live sparse presentation contract. */
export function sparseVoxelDrySceneContractFailure(
  source: SparseVoxelSceneRenderSource | undefined,
  scene: SparseVoxelDrySceneData | undefined,
): string | undefined {
  if (!source) return "live sparse source is not attached";
  if (!source.structural) return "structural arena is not attached";
  if (!scene) return "scene arena publication is not attached";
  if (!Number.isSafeInteger(scene.renderRevision) || scene.renderRevision <= 0) return "scene revision is invalid";
  if (!Number.isSafeInteger(scene.materialRevision) || scene.materialRevision <= 0) return "material revision is invalid";
  if (scene.materialRecords.byteLength < 2 * SVO_MATERIAL_RECORD_STRIDE_BYTES) return "material arena is incomplete";
  if (scene.materialRecords.byteLength % SVO_MATERIAL_RECORD_STRIDE_BYTES !== 0) return "material arena stride is invalid";
  if (scene.materialRecords.byteLength > SVO_DRY_SCENE_MATERIAL_ARENA_SIZE_BYTES) return "material arena capacity is exceeded";
  if (!canConsumeSparseVoxelPrimitiveCandidates(scene)) return "primitive candidate arena is invalid";
  if (!canConsumeSparseVoxelLighting(scene)) return "lighting publication is invalid";
  if (scene.primitiveRecords.byteLength % SVO_PRIMITIVE_RECORD_STRIDE_BYTES !== 0) return "scene primitive arena stride is invalid";
  if (source.structural.fields.topology.residency === "unavailable") return "topology field is unavailable";
  if (source.structural.fields.sceneGeometry.residency === "unavailable") return "scene geometry field is unavailable";
  if (source.structural.fields.materialOwner.residency === "unavailable") return "material-owner payload field is unavailable";
  const planar = source.structural.planarBoundaries;
  if (!Number.isSafeInteger(planar.count) || planar.count < 0
    || planar.count * PLANAR_BOUNDARY_PATCH_BYTES > (planar.records.size ?? planar.records.buffer.size)) {
    return "planar boundary catalogue count is invalid";
  }
  if (planar.strideBytes !== PLANAR_BOUNDARY_PATCH_BYTES) return "planar boundary catalogue stride is invalid";
  if (!Number.isSafeInteger(planar.generation) || planar.generation <= 0) return "planar boundary catalogue generation is invalid";
  return undefined;
}

export type SvoDryPresentationBundleStatus =
  | { readonly state: "ready" }
  | { readonly state: "compiling"; readonly detail: string }
  | { readonly state: "failed"; readonly detail: string };

/**
 * Readback ABI for {@link SvoDryOptimizationExperiments.primaryLeafVisitHistogram}.
 *
 * Two exact histograms — every pixel, and only the pixels that resolved a voxel
 * surface — indexed by leaf-visit count, so percentiles are computed on the host
 * without the shader choosing buckets. `SVO_PRIMARY_LEAF_VISIT_HARD_LIMIT` is
 * the compiled ceiling of the loop, so a bucket per count covers it exactly.
 */
export const SVO_DRY_PRIMARY_VISIT_HISTOGRAM_CONTRACT = Object.freeze({
  buckets: SVO_PRIMARY_LEAF_VISIT_HARD_LIMIT + 1,
  allPixelsOffset: 0,
  hitPixelsOffset: SVO_PRIMARY_LEAF_VISIT_HARD_LIMIT + 1,
  terminalOffset: 2 * (SVO_PRIMARY_LEAF_VISIT_HARD_LIMIT + 1),
  terminalCount: 8,
  totalPixelsWord: 2 * (SVO_PRIMARY_LEAF_VISIT_HARD_LIMIT + 1) + 8,
  visitSumWord: 2 * (SVO_PRIMARY_LEAF_VISIT_HARD_LIMIT + 1) + 9,
  words: 2 * (SVO_PRIMARY_LEAF_VISIT_HARD_LIMIT + 1) + 10,
  /** Binding added to the split visibility group only while the diagnostic is on. */
  binding: 7,
} as const);

/** How a primary ray left the leaf loop, in the order the terminal words are packed. */
export const SVO_DRY_PRIMARY_VISIT_TERMINALS = Object.freeze([
  "voxel-hit", "tree-miss", "leaf-budget-exhausted", "node-work-exhausted",
  "stack-overflow", "source-overflow", "invalid-topology", "no-traversal",
] as const);

/** Exact float normal + primary hit distance crossing the split pass boundary. */
export const SVO_DRY_SPLIT_GEOMETRY_FORMAT = "rgba32float" as GPUTextureFormat;
export const SVO_DRY_SPLIT_IDENTITY_FORMAT = "rg32uint" as GPUTextureFormat;
/** 24-byte write plus 24-byte read across the pass boundary. */
export const SVO_DRY_SPLIT_EXTRA_BYTES_PER_PIXEL = 48;
/** Resident exact-primary cache: rgba32float geometry + rg32uint identity. */
export const SVO_DRY_SPLIT_RESIDENT_BYTES_PER_PIXEL = 24;

/** Compact readback ABI. Counters are reset at the start of every encoded cone frame. */
export const SVO_DRY_DERIVED_FAILURE_COUNTERS = Object.freeze({
  ambientOcclusionPageWord: 0,
  directVisibilityPageWord: 1,
  globalIlluminationPageWord: 2,
  wordCount: 3,
  sizeBytes: 3 * Uint32Array.BYTES_PER_ELEMENT,
} as const);

export interface SvoDrySceneDirtyBounds {
  readonly minimum: readonly [number, number, number];
  readonly maximum: readonly [number, number, number];
}

/**
 * Dependency declaration for a hot analytic-arena publication.
 *
 * Analytic transforms do not mutate the node-mip/radiance/light generations
 * that persistent cone caches store, so their exact dependency action is to
 * retain those caches. Bounds stay attached to the publication for the
 * unified sparse-page updater; no per-pixel AABB scan is introduced here.
 */
export interface SvoDryPrimitiveArenaChange {
  readonly dirtyBounds: readonly SvoDrySceneDirtyBounds[];
  readonly derivedLighting: "unchanged" | "global";
  /** Present for animation: only these fixed-stride records are uploaded. */
  readonly dirtyPrimitiveIndices?: readonly number[];
  /** Candidate-node ancestor closure updated by the incremental refit. */
  readonly dirtyCandidateNodeIndices?: readonly number[];
}

export function svoDryPrimitiveArenaCacheInvalidation(change: SvoDryPrimitiveArenaChange): {
  readonly worldGi: boolean;
  readonly directionalVisibility: boolean;
} {
  const global = change.derivedLighting === "global";
  return { worldGi: global, directionalVisibility: global };
}

/** Prepass target dimensions derived from the presentation size, never below 1x1. */
export function svoConePrepassSize(width: number, height: number, scale: SvoConeLightingScale): readonly [number, number] {
  return [Math.max(1, Math.round(width * scale)), Math.max(1, Math.round(height * scale))];
}

/** Optional reduced-rate cone lighting layered over the shared user-facing options. */
export type SparseVoxelDrySceneLightingOptions = SvoLightingOptions & {
  readonly coneLightingScale?: SvoConeLightingScale;
};

async function checkedModule(device: GPUDevice, label: string, code: string): Promise<GPUShaderModule> {
  const shaderModule = device.createShaderModule({ label, code });
  const info = await shaderModule.getCompilationInfo();
  const errors = info.messages.filter((message) => message.type === "error");
  if (errors.length) throw new Error(`${label}:\n${errors.map((error) => `${error.lineNum}:${error.linePos} ${error.message}`).join("\n")}`);
  return shaderModule;
}

/** One sphere enclosing every rigid body, in world metres. */
export interface SvoDryRigidBounds {
  readonly centre_m: readonly [number, number, number];
  readonly radius_m: number;
}

/** Four depth-tested primary planes; the raster-primary passes share them. */
const rasterPrimaryTargets: GPUColorTargetState[] = [
  { format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.packedSurfaceFormat },
  { format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.identityMediaFormat },
  { format: SVO_DRY_SPLIT_GEOMETRY_FORMAT },
  { format: SVO_DRY_SPLIT_IDENTITY_FORMAT },
];
const compactMeshPrimaryTargets = rasterPrimaryTargets.map((target, index) => index < 2 ? null : target);

/** Below this pixel count, Metal's TBDR fragment resolve remains faster. */
export const SVO_SCENE_PRIMITIVE_COMPUTE_MINIMUM_PIXELS = 1 << 20;

interface SvoDrySplitPipelineBundle {
  readonly rasterAo?: RasterAoPipelines;
  readonly visibility: GPURenderPipeline;
  readonly rasterRigidVisibility?: GPURenderPipeline;
  /** Optional one-pixel primary coverage closure before the sky/surface partition. */
  readonly primarySeamClosure: GPURenderPipeline;
  readonly lighting: GPURenderPipeline;
  readonly optimizedLighting?: GPURenderPipeline;
  readonly precomputedLighting?: GPURenderPipeline;
  readonly reconstructedLighting?: GPURenderPipeline;
  /** Complement of `lighting`: the pixels primary visibility left as a miss. */
  readonly skyLighting: GPURenderPipeline;
  readonly surfaceMesh?: {
    prepare: GPUComputePipeline; boxes: GPUComputePipeline; ingest: GPUComputePipeline; schedule: GPUComputePipeline;
    count: GPUComputePipeline; allocate: GPUComputePipeline; emit: GPUComputePipeline; publish: GPUComputePipeline;
    select: GPUComputePipeline; cull: GPUComputePipeline; cullDispatch: GPUComputePipeline; candidates: GPUComputePipeline; draw: GPURenderPipeline; farDraw?: GPURenderPipeline; background: GPURenderPipeline; planar: GPURenderPipeline;
  };
  readonly brickBackground?: GPURenderPipeline;
  readonly brickRaster?: GPURenderPipeline;
  readonly brickCoverage?: GPURenderPipeline;
  readonly brickCoverageResolve?: GPURenderPipeline;
  readonly brickLodResolve?: GPURenderPipeline;
  readonly brickExactResolve?: GPURenderPipeline;
  readonly brickCoverageOverflow?: GPURenderPipeline;
  readonly scenePrimitiveRaster?: GPURenderPipeline;
  readonly importedSurface?: GPURenderPipeline;
  readonly importedCut?: GPURenderPipeline;
  readonly sculptWall?: GPURenderPipeline;
  readonly sculptWallBuild?: SculptWallPipelines;
  readonly importedSurfaceSelect?: GPUComputePipeline;
  readonly importedSurfaceReset?: GPUComputePipeline;
  readonly scenePrimitiveCoverage?: GPURenderPipeline;
  readonly scenePrimitiveLodResolve?: GPURenderPipeline;
  readonly scenePrimitiveComputeArgs?: GPUComputePipeline;
  readonly scenePrimitiveComputeResolve?: GPUComputePipeline;
  readonly scenePrimitiveDepthBridge?: GPURenderPipeline;
  readonly scenePrimitiveCoverageResolve?: GPURenderPipeline;
  readonly scenePrimitiveCoverageOverflow?: GPURenderPipeline;
  readonly prepassReset?: GPUComputePipeline;
  readonly prepassCoherent?: GPUComputePipeline;
  readonly prepassBoundary?: GPUComputePipeline;
  readonly worldGiFrame?: GPUComputePipeline;
  readonly worldGiCache?: GPUComputePipeline;
  readonly voxelLightDemand?: GPUComputePipeline;
  readonly voxelLightPopulate?: GPUComputePipeline;
  /**
   * The lighting kernels read lattice visibility instead of the screen prepass.
   * Encode follows this flag, never the requested option, so the kernels in
   * use and the visibility the frame feeds them cannot disagree.
   */
  readonly lattice: boolean;
  /** Whether the active shaders contain the GI gather rather than its zero stub. */
  readonly globalIlluminationCapable: boolean;
  /** Whether the backdrop terrain hooks were compiled in (false only for a world without one). */
  readonly backdropTerrain: boolean;
  /** Whether the rigid-body loops were compiled in (false only for a frame without bodies). */
  readonly rigidBodies: boolean;
  readonly latticeKeys?: GPUComputePipeline;
}

interface SvoDryConePipelineBundle {
  readonly geometry: GPURenderPipeline;
  readonly visibility: GPURenderPipeline;
  readonly shade: GPURenderPipeline;
  readonly reduced: GPURenderPipeline;
}

export const SVO_DRY_RASTER_RIGID_BODY_THRESHOLD = 4;
export function svoDryRigidPrimaryStrategy(bodyCount: number, rasterCapability: boolean): "analytic" | "raster" {
  return rasterCapability && Number.isInteger(bodyCount) && bodyCount >= SVO_DRY_RASTER_RIGID_BODY_THRESHOLD
    ? "raster"
    : "analytic";
}

export class SparseVoxelDrySceneRenderer {
  private pipeline?: GPURenderPipeline;
  private splitVisibilityPipeline?: GPURenderPipeline;
  private splitRasterRigidVisibilityPipeline?: GPURenderPipeline;
  private primarySeamClosurePipeline?: GPURenderPipeline;
  private splitOptimizedLightingPipeline?: GPURenderPipeline;
  private splitPrecomputedLightingPipeline?: GPURenderPipeline;
  private splitLightingPipeline?: GPURenderPipeline;
  private splitReconstructedLightingPipeline?: GPURenderPipeline;
  private splitSkyLightingPipeline?: GPURenderPipeline;
  private rasterRigidPipeline?: GPURenderPipeline;
  private rasterRigidDirectPipeline?: GPURenderPipeline;
  private rasterRigidBridgePipeline?: GPURenderPipeline;
  private conePrepassResetPipeline?: GPUComputePipeline;
  private conePrepassCoherentPipeline?: GPUComputePipeline;
  private conePrepassBoundaryPipeline?: GPUComputePipeline;
  private worldGiFramePipeline?: GPUComputePipeline;
  private worldGiCachePipeline?: GPUComputePipeline;
  private worldGiCacheLayout?: GPUBindGroupLayout;
  private worldGiCacheBindGroup?: GPUBindGroup;
  private worldGiCacheBuffer?: GPUBuffer;
  private worldGiFrameBuffer?: GPUBuffer;
  private worldGiCacheDirty = true;
  private worldGiGatherEncoded = false;
  /** Frame-graph stages this frame must not encode. See `render-stage-switches`. */
  private disabledStages: DisabledRenderStages = NO_DISABLED_RENDER_STAGES;
  /** Last body count the host published; picking reads identity only when it is nonzero. */
  private rigidBodyCount = 0;
  /** Until the host publishes a count the body-capable kernel is the one requested. */
  private rigidBodyCountPublished = false;
  /** Whether an inspection overlay reads this frame's packed-surface and identity-media planes. */
  private identityPlanesInspected = false;
  private voxelLightDemandPipeline?: GPUComputePipeline;
  private voxelLightPopulatePipeline?: GPUComputePipeline;
  private voxelLightConsumerLayout?: GPUBindGroupLayout;
  private voxelLightDemandLayout?: GPUBindGroupLayout;
  private voxelLightPopulateLayout?: GPUBindGroupLayout;
  private voxelLightConsumerBindGroup?: GPUBindGroup;
  private voxelLightDemandBindGroup?: GPUBindGroup;
  private voxelLightPopulateBindGroup?: GPUBindGroup;
  private voxelLightTexture?: GPUTexture;
  private voxelLightTextureView?: GPUTextureView;
  private voxelLightParamsBuffer?: GPUBuffer;
  private voxelLightRequestBuffer?: GPUBuffer;
  private voxelLightQueueBuffer?: GPUBuffer;
  private voxelLightPageBuffer?: GPUBuffer;
  /** The address plan the cache was allocated for; undefined for the placeholder an uncacheable scene binds. */
  private voxelLightPlan?: object;
  /** Host copy of the page buffer, so an edit sends the slots it reassigned and nothing else. */
  private voxelLightPages = new PublishedWords();
  private voxelLightPageCount = 0;
  private voxelLightEpoch = 1;
  private voxelLightActive = false;
  private voxelLightExclusive = false;
  private voxelLightUserEnabled = true;
  private coneFanoutWorkerPipeline?: GPUComputePipeline;
  private coneFanoutReducerPipeline?: GPUComputePipeline;
  private coneFanoutSceneLayout?: GPUBindGroupLayout;
  private coneFanoutWorkerLayout?: GPUBindGroupLayout;
  private coneFanoutReducerLayout?: GPUBindGroupLayout;
  private coneFanoutSceneBindGroup?: GPUBindGroup;
  private coneFanoutWorkerBindGroup?: GPUBindGroup;
  private coneFanoutReducerBindGroup?: GPUBindGroup;
  private coneFanoutTemporary?: GPUTexture;
  private coneFanoutTemporaryView?: GPUTextureView;
  private coneFanoutReceiver?: GPUTexture;
  private coneFanoutReceiverView?: GPUTextureView;
  private coneFanoutFrameBuffer?: GPUBuffer;
  private coneFanoutLightCount: number = SVO_CONE_FANOUT_CONTRACT.maximumLights;
  private latticeKeyPipeline?: GPUComputePipeline;
  private latticeWorkerPipeline?: GPUComputePipeline;
  private latticeKeyLayout?: GPUBindGroupLayout;
  private latticeWorkerLayout?: GPUBindGroupLayout;
  private latticeKeyBindGroup?: GPUBindGroup;
  /** Split group for the key pass: lookup slots on placeholders, since the key pass writes the store. */
  private latticeKeySplitBindGroup?: GPUBindGroup;
  private latticeWorkerBindGroup?: GPUBindGroup;
  private latticeBuckets?: GPUBuffer;
  /** This frame's corner slots per full-resolution pixel, written by the key pass. */
  private latticeCorners?: GPUBuffer;
  private latticeRecords?: GPUBuffer;
  private latticeControl?: GPUBuffer;
  private latticePlaceholder?: GPUBuffer;
  /**
   * Host half of every stored record's stamp. Bumped whenever an input the
   * cone worker reads changes; the container, the other half, is folded in on
   * the GPU. Written into the control header only when it moves.
   */
  private latticeGeneration = 1;
  private latticeGenerationWritten = 0;
  /** Source-side inputs compared at encode: identity, revision, node-mip publication. */
  private latticeSourceInputs?: readonly unknown[];
  /** Non-blocking copy of the sticky overflow word; grows the store on demand. */
  private latticeOverflowReadback?: StagedReadback;
  private latticeOverflowFrame = 0;
  private latticeMinimumSlots = 0;
  private latticeStoreFailure?: string;
  /** Whether the active split bundle compiled the lattice lookup; encode follows it. */
  private splitPipelineLattice = false;
  private splitPipelineGlobalIllumination = false;
  /** Whether the active split bundle compiled the backdrop terrain hooks; see backdropTerrainRequested. */
  private splitPipelineBackdropTerrain = true;
  /** Whether the active split bundle compiled the rigid-body loops; see rigidBodiesRequested. */
  private splitPipelineRigidBodies = true;
  private splitPipelineScale?: SvoConeLightingScale;
  /**
   * Keyed by scale AND global-illumination capability: the GI-off kernel is a
   * feature-specialised variant with the gather compiled out, not a uniform
   * branch. A GI flip keeps rendering the stale-but-correct variant until the
   * specialised one activates, exactly like a scale change keeps its bundle.
   */
  private readonly splitPipelineBundles = new Map<string, SvoDrySplitPipelineBundle>();
  private readonly splitPipelineCompiles = new Map<string, Promise<SvoDrySplitPipelineBundle>>();
  private splitVisibilityLayout?: GPUBindGroupLayout;
  private splitLightingLayout?: GPUBindGroupLayout;
  private rasterRigidInputLayout?: GPUBindGroupLayout;
  private rasterRigidLayout?: GPUBindGroupLayout;
  private splitVisibilityBindGroup?: GPUBindGroup;
  private splitLightingBindGroup?: GPUBindGroup;
  private rasterRigidInputBindGroup?: GPUBindGroup;
  private rasterRigidBindGroup?: GPUBindGroup;
  private splitGeometry?: GPUTexture;
  private splitGeometryView?: GPUTextureView;
  private splitOpaqueIdentity?: GPUTexture;
  private splitOpaqueIdentityView?: GPUTextureView;
  private primaryWorkMap?: GPUTexture;
  private primaryWorkMapView?: GPUTextureView;
  private splitLodKey?: GPUTexture;
  private splitLodKeyView?: GPUTextureView;
  private splitLodDepth?: GPUTexture;
  private splitLodDepthView?: GPUTextureView;
  private rasterRigidPrimaryGeometry?: GPUTexture;
  private rasterRigidPrimaryGeometryView?: GPUTextureView;
  private splitWidth = 0;
  private splitHeight = 0;
  private splitDiagnosticsActive = false;
  private rasterRigidActive: boolean;
  /** Raster-assisted primary visibility (traversal mode `raster-primary`). */
  private surfaceMeshDrawCache?: ReturnType<SparseVoxelDrySceneRenderer["createSurfaceMeshDrawBundle"]>;
  private readonly compactMeshPrimaryPipelines = new WeakMap<GPURenderPipeline, GPURenderPipeline>();
  private surfaceMeshPass?: GPURenderPassDescriptor;
  private deferredLightingPass?: GPURenderPassDescriptor;
  private encodeResult?: { readonly encoded: true; readonly sampledTargetView: GPUTextureView };
  private static readonly readyBundleStatus = Object.freeze({ state: "ready" } as const);
  private readonly rasterLightingCapability = { coneMode: "", globalIllumination: false, precomputedVisibility: false };
  private rasterAoTrace?: RenderFrameSeam<"svo">;
  private completeRasterShadows?: () => void;
  private completeRasterAo?: () => void;
  private shadowReuseSourceRevision?: number;
  private shadowReuseSceneRevision?: number;
  private shadowReuseReceipt?: string;
  private shadowReuseKey?: string;
  private readonly importedSurfaceSelectDescriptor: GPUComputePassDescriptor = { label: "Native asset screen-error selection" };
  private surfaceMeshMaximumBytes = 0;
  private surfaceMeshReadback?: StagedReadback;
  /** Arena size bound when the pending receipt's copy was encoded: what its counters were measured against. */
  private surfaceMeshReceiptArenaBytes = 0;
  /** A reset invalidates copied and mapping receipts from the old builder. */
  private surfaceMeshEpoch = 0;
  private surfaceMeshReceiptEpoch = 0;
  /** Presentations encoded so far, and the one the pending receipt was copied in. */
  private surfaceMeshPresentation = 0;
  private surfaceMeshReceiptPresentation = 0;
  /**
   * The voxelizer's maintenance activity when the mesh last encoded, and the
   * presentation that first saw it change. A receipt copied before that
   * presentation cannot report the build those voxels start, so it cannot
   * report the mesh ready either.
   */
  private surfaceMeshSeenActivity = 0;
  private surfaceMeshActivityPresentation = -1;
  /**
   * The arena may still be sized: true from a reset or a whole build until
   * the reserve that build earns is in place. An edit never sizes it.
   */
  private surfaceMeshGrowable = true;
  /** Arena buffers created and bind groups rebuilt; reported so a probe can see an edit cause neither. */
  private surfaceMeshArenaAllocations = 0;
  private surfaceMeshRebinds = 0;
  private readonly surfaceMeshBatchWords = new Uint32Array(1);
  private surfaceMeshReadbackAt_ms = -Infinity;
  private readonly surfaceMeshReceiptWords = new Uint32Array(SVO_SURFACE_MESH_STATE_BYTES / 4);
  /** Consecutive presentations the current build has spent pending; paces the brick ramp. */
  private surfaceMeshBuildPresentations = 0;
  surfaceMeshStatus?: SvoSurfaceMeshStatus;
  private surfaceMeshState?: GPUBuffer;
  private surfaceMeshCullIndirect?: GPUBuffer;
  /** The quad arena: sized while the scene's whole build runs, then fixed. */
  private surfaceMeshArena?: GPUBuffer;
  private surfaceMeshVisible?: GPUBuffer;
  /** Dirty boxes, per-leaf quad ranges and the brick worklist; sized by the source's leaf capacity. */
  private surfaceMeshWork?: GPUBuffer;
  private surfaceMeshWorkLeafCapacity = 0;
  /** Bound as the maintenance dirty list when the source has none. */
  private surfaceMeshEmptyMaintenance?: GPUBuffer;
  private surfaceMeshMaintenanceBuffer?: GPUBuffer;
  private surfaceMeshComputeLayout?: GPUBindGroupLayout;
  private surfaceMeshDrawLayout?: GPUBindGroupLayout;
  private surfaceMeshComputeGroup?: GPUBindGroup;
  private surfaceMeshDrawGroup?: GPUBindGroup;
  private sampledVolumePrimitiveIndices: number[] = [];
  private importedSurfacePipeline?: GPURenderPipeline;
  private importedCutPipeline?: GPURenderPipeline;
  private importedSurfaceSelectPipeline?: GPUComputePipeline;
  private importedSurfaceResetPipeline?: GPUComputePipeline;
  private importedSurfaceInstanceIds?: GPUBuffer;
  private importedSurfaceGroupRecords?: GPUBuffer;
  private importedSurfaceGroups: readonly ImportedSurfaceGroup[] = [];
  private importedShadowGroups: readonly ImportedSurfaceShadowGroup[] = [];
  private importedSurfaceLodLayout?: GPUBindGroupLayout;
  private importedSurfaceLodGroup?: GPUBindGroup;
  private importedSurfaceLodRecords?: GPUBuffer;
  private importedSurfaceDrawArgs?: GPUBuffer;
  /** Command counts for profiling; selection and visible instance counts remain GPU-owned. */
  get importedSurfaceDrawStatus() {
    return { instances: this.importedSurfaceInstances.length, assets: new Set(this.importedSurfaceInstances.map(instance => instance.asset)).size,
      groups: this.importedSurfaceGroups.length, batched: this.experiments.importedSurfaceBatching !== false,
      drawCalls: this.experiments.importedSurfaceBatching !== false ? this.importedSurfaceGroups.length : this.importedSurfaceInstances.length,
      instanceBytes: this.importedSurfaceInstanceIds?.size ?? 0,
      argumentBytes: this.importedSurfaceDrawArgs?.size ?? 0,
      nativeShadowGroups: this.importedShadowGroups.length,
      nativeShadowInstanceBytes: this.rasterAo?.nativeCasterBytes ?? 0,
      finestTrianglesAcrossInstances: this.importedSurfaceInstances.reduce((sum,instance)=>sum+(this.importedSurfaceMeshes.get(instance.asset)?.count??0)/3,0),
      sharedNativeMeshBytes: [...this.importedSurfaceMeshes.values()].reduce((sum,mesh)=>sum+mesh.vertices.size+mesh.indices.size,0) };
  }
  private importedSurfaceMeshes = new Map<string, { volume: ReturnType<typeof meshAssetVolume>; vertices: GPUBuffer; indices: GPUBuffer; count: number; levels: ReturnType<typeof meshVolumeSurface>["levels"]; clusters: ReturnType<typeof meshVolumeSurface>["clusters"]; radius: number }>();
  private importedSurfaceInstances: { index: number; asset: string }[] = [];
  private surfaceMeshPipelines?: SvoDrySplitPipelineBundle["surfaceMesh"];
  private readonly rasterPrimary: boolean;
  /**
   * Rasterized conservative entry depth in front of the primary megakernel.
   *
   * Everything below is withdrawn together when it is off — pipelines, buffers,
   * texture, bind-group entry and the fragment's binding — so the disabled arm
   * is the program that existed before the pass, not that program plus a
   * never-taken branch.
   */
  private readonly primaryEntryPrepassEnabled: boolean;
  private primaryEntryCullLayout?: GPUBindGroupLayout;
  private primaryEntryDrawLayout?: GPUBindGroupLayout;
  private primaryEntryCullPipeline?: GPUComputePipeline;
  private primaryEntryDrawPipeline?: GPURenderPipeline;
  private primaryEntryCullBindGroup?: GPUBindGroup;
  private primaryEntryDrawBindGroup?: GPUBindGroup;
  private primaryEntryPublicationBuffer?: GPUBuffer;
  private primaryEntryLeafCapacity = 0;
  private primaryEntrySeed?: GPUTexture;
  private primaryEntrySeedView?: GPUTextureView;
  private primaryEntryDepth?: GPUTexture;
  private primaryEntryDepthView?: GPUTextureView;
  private readonly primaryEntry = new Compiled(() => this.compilePrimaryEntryPrepassPipelines());
  /** Exact historical direct-fragment arm retained as a benchmark control. */
  private readonly rasterPrimaryDirect: boolean;
  /** The same control for the scene-primitive arm, selectable on its own. */
  private readonly scenePrimitiveDirect: boolean;
  private brickCullLayout?: GPUBindGroupLayout;
  private brickDrawLayout?: GPUBindGroupLayout;
  private brickCoverageLayout?: GPUBindGroupLayout;
  private brickCoverageResolveLayout?: GPUBindGroupLayout;
  private scenePrimitiveCoverageLayout?: GPUBindGroupLayout;
  private scenePrimitiveComputeOutputLayout?: GPUBindGroupLayout;
  private scenePrimitiveDepthBridgeLayout?: GPUBindGroupLayout;
  private brickResolveSceneLayout?: GPUBindGroupLayout;
  private brickCullBindGroup?: GPUBindGroup;
  private brickDrawBindGroup?: GPUBindGroup;
  private brickCoverageBindGroup?: GPUBindGroup;
  private brickCoverageResolveBindGroup?: GPUBindGroup;
  private scenePrimitiveCoverageBindGroup?: GPUBindGroup;
  private scenePrimitiveComputeOutputBindGroup?: GPUBindGroup;
  private scenePrimitiveDepthBridgeBindGroup?: GPUBindGroup;
  private brickResolveSceneBindGroup?: GPUBindGroup;
  private scenePrimitiveComputeDepth?: GPUTexture;
  private scenePrimitiveComputeDepthView?: GPUTextureView;
  private scenePrimitiveComputeQueue?: GPUBuffer;
  private scenePrimitiveComputeIndirect?: GPUBuffer;
  private brickEmitPipeline?: GPUComputePipeline;
  private brickScanPipeline?: GPUComputePipeline;
  private brickScatterPipeline?: GPUComputePipeline;
  private brickRasterPipeline?: GPURenderPipeline;
  private brickCoveragePipeline?: GPURenderPipeline;
  private brickCoverageResolvePipeline?: GPURenderPipeline;
  private brickLodResolvePipeline?: GPURenderPipeline;
  private brickExactResolvePipeline?: GPURenderPipeline;
  private brickCoverageOverflowPipeline?: GPURenderPipeline;
  private brickBackgroundPipeline?: GPURenderPipeline;
  private scenePrimitiveRasterPipeline?: GPURenderPipeline;
  private scenePrimitiveCoveragePipeline?: GPURenderPipeline;
  private scenePrimitiveLodResolvePipeline?: GPURenderPipeline;
  private scenePrimitiveComputeArgsPipeline?: GPUComputePipeline;
  private scenePrimitiveComputeResolvePipeline?: GPUComputePipeline;
  private scenePrimitiveDepthBridgePipeline?: GPURenderPipeline;
  private scenePrimitiveCoverageResolvePipeline?: GPURenderPipeline;
  private scenePrimitiveCoverageOverflowPipeline?: GPURenderPipeline;
  /** One-shot: an authored set past the candidate key's index width. */
  private scenePrimitiveCoverageCapacityReported = false;
  /**
   * The near-field analytic band (`lib/svo-scene-primitive-band.ts`).
   *
   * Two compute dispatches per frame over the authored record set — never over
   * pixels — plus one 64 KB state buffer that survives the frame so the
   * hysteresis has a previous membership to be sticky about.
   */
  private bandComputeLayout?: GPUBindGroupLayout;
  private bandReadLayout?: GPUBindGroupLayout;
  private bandComputeBindGroup?: GPUBindGroup;
  private bandReadBindGroup?: GPUBindGroup;
  private bandClassifyPipeline?: GPUComputePipeline;
  private bandResolvePipeline?: GPUComputePipeline;
  private bandStateBuffer?: GPUBuffer;
  private bandParamsBuffer?: GPUBuffer;
  /**
   * The overflow arm's indirect count.
   *
   * `scenePrimitiveOverflowPublicationBuffer` exists because the publisher reads
   * its instance count from a storage buffer, and the authored-SDF arm's count
   * is a host number that changes with every publication — baking it into the
   * shader would mean recompiling the module per scene.
   */
  private coverageOverflowArgsLayout?: GPUBindGroupLayout;
  private coverageOverflowIndirectBuffer?: GPUBuffer;
  private coverageOverflowArgsPipeline?: GPUComputePipeline;
  private brickOverflowArgsBindGroup?: GPUBindGroup;
  private scenePrimitiveOverflowArgsBindGroup?: GPUBindGroup;
  private scenePrimitiveOverflowPublicationBuffer?: GPUBuffer;
  private coverageOverflowReported = false;
  /** Sampled per-pixel arena pressure, and the one-frame-late read that reports it. */
  private coverageAuditBuffer?: GPUBuffer;
  private coverageAuditReadback?: StagedReadback;
  private coverageAuditFrame = 0;
  private brickCandidateBuffer?: GPUBuffer;
  private brickInstanceBuffer?: GPUBuffer;
  private brickSortStateBuffer?: GPUBuffer;
  private brickRasterPublicationBuffer?: GPUBuffer;
  private brickSortStateOffsetBytes = 0;
  private brickInstanceOffsetBytes = 0;
  private brickCoverageCountBuffer?: GPUBuffer;
  private brickCoverageCandidateBuffer?: GPUBuffer;
  private brickCoverageWidth = 0;
  private brickCoverageHeight = 0;
  private brickLeafCapacity = 0;
  private readonly brickCull = new Compiled(() => this.compileBrickCullPipelines());
  /**
   * Raster-primary pixel probe: reads this frame's own instance list and cull
   * counters to explain how the depth test found the pixel. Compiled on first
   * trace request and only while the raster primary is the active mode.
   */
  private brickProbeLayout?: GPUBindGroupLayout;
  private brickProbeBindGroup?: GPUBindGroup;
  private brickProbePipeline?: GPUComputePipeline;
  private brickProbeBuffers?: SparseVoxelBrickRasterProbeBuffers;
  private readonly brickProbe = new Compiled(() => this.compileBrickRasterProbe());
  private waterWorldReflections?: SvoWaterWorldReflections;
  private layout?: GPUBindGroupLayout;
  private bindGroup?: GPUBindGroup;
  private vertexModule?: GPUShaderModule;
  /** Reduced-rate cone-lighting prepass state; absent at scale 1. */
  private coneScale: SvoConeLightingScale = 1;
  private conePipelineScale?: SvoConeLightingScale;
  private readonly conePipelineBundles = new Map<SvoConeLightingScale, SvoDryConePipelineBundle>();
  private readonly conePipelineCompiles = new Map<SvoConeLightingScale, Promise<SvoDryConePipelineBundle>>();
  private requestedBundleFailure?: { readonly scale: SvoConeLightingScale; readonly detail: string };
  private requestedBundleResourceFailure?: string;
  /**
   * The production moving/settled tiers. Keeping both bundles resident makes a
   * camera-state transition a pointer swap plus target resize, never a Metal
   * shader compilation at the moment of motion. A failed prewarm is retried by
   * the next warmup.
   */
  private readonly coneScalePrewarm = new Compiled(async () => {
    await Promise.all(([0.25, 0.5] as const).map((scale) => this.ensureConeLightingScale(scale)));
  });
  private conePrepassGeometryPipeline?: GPURenderPipeline;
  private conePrepassVisibilityPipeline?: GPURenderPipeline;
  private conePrepassShadePipeline?: GPURenderPipeline;
  private coneReducedPipeline?: GPURenderPipeline;
  private conePrepassLayout?: GPUBindGroupLayout;
  private conePrepassComputeLayout?: GPUBindGroupLayout;
  private conePrepassComputeBindGroup?: GPUBindGroup;
  private conePrepassBoundaryQueue?: GPUBuffer;
  private coneBoundaryCountSnapshot?: GPUBuffer;
  private coneDerivedFailureSnapshot?: GPUBuffer;
  private conePrepassVisibilityLayout?: GPUBindGroupLayout;
  private conePrepassShadeLayout?: GPUBindGroupLayout;
  private conePrepassBindGroup?: GPUBindGroup;
  private conePrepassVisibilityBindGroup?: GPUBindGroup;
  private conePrepassShadeBindGroup?: GPUBindGroup;
  private conePrepassVisibility?: GPUTexture;
  private conePrepassVisibilityView?: GPUTextureView;
  private conePrepassGeometry?: GPUTexture;
  private conePrepassGeometryView?: GPUTextureView;
  private conePrepassIdentity?: GPUTexture;
  private conePrepassIdentityView?: GPUTextureView;
  private conePrepassRadiance?: GPUTexture;
  private conePrepassRadianceView?: GPUTextureView;
  private conePrepassWidth = 0;
  private conePrepassHeight = 0;
  private targetWidth = 0;
  private targetHeight = 0;
  private sceneArenaBuffer: GPUBuffer;
  private primitiveCount = 0;
  private primitiveCandidateArena?: SvoPrimitiveCandidateArena;
  /** Host copies of the regions a publication diffs against before it writes. */
  private sculptSubstrate?: WebgpuSculptSubstrate;
  private sculptWallMesh?: SculptWallMesh;
  private sculptWallPipeline?: GPURenderPipeline;
  private sculptWallBuild?: SculptWallPipelines;
  private sculptWallMeshEnabled = true;
  private sculptWallSourceKey?: readonly unknown[];
  /** Diagnostic A/B; production always uses the cached mesh. */
  setSculptWallMeshEnabled(enabled: boolean): void {
    if (this.sculptWallMeshEnabled === enabled) return;
    this.sculptWallMeshEnabled = enabled; this.surfaceMeshDrawCache = undefined;
    this.dryFrameReuse.invalidate(); this.rasterAo?.invalidateVisibility(); this.rasterAo?.invalidateNativeGeometry();
  }
  get sculptWallStatistics(): { pages: number; builtPages: number } {
    return { pages: this.sculptWallMesh?.pages.size ?? 0, builtPages: this.sculptWallMesh?.builtPages ?? 0 };
  }
  private readonly publishedSculptCuts = new PublishedWords();
  private readonly publishedMaterials = new PublishedWords();
  private readonly publishedClusters = new PublishedWords();
  private readonly publishedFieldPrograms = new PublishedWords();
  private readonly publishedLighting = new PublishedWords();
  private readonly paramsBuffer: GPUBuffer;
  private readonly voxelSpecularCounters: GPUBuffer;
  private readonly lightingBuffer: GPUBuffer;
  private readonly rigidCutAtlas:RigidCutRenderAtlas;
  private readonly rigidMotionUniformBuffer: GPUBuffer;
  private readonly nodeMipFallbackAtlas: GPUTexture;
  private readonly nodeMipFallbackAtlasView: GPUTextureView;
  private readonly nodeMipFallbackDirectory: GPUTexture;
  private readonly nodeMipFallbackDirectoryView: GPUTextureView;
  private readonly nodeMipFallbackDirectPageTable: GPUTexture;
  private readonly nodeMipFallbackDirectPageTableView: GPUTextureView;
  private readonly nodeMipPageValidityFallback: GPUTexture;
  private readonly nodeMipPageValidityFallbackView: GPUTextureView;
  private readonly nodeMipFallbackSampler: GPUSampler;
  private readonly surfaceTextures: SurfaceTextureAtlasGpu;
  private readonly tetrahedralRadianceFallback: readonly [GPUTexture, GPUTexture, GPUTexture, GPUTexture];
  private readonly tetrahedralRadianceFallbackViews: readonly [GPUTextureView, GPUTextureView, GPUTextureView, GPUTextureView];
  private readonly tetrahedralRadianceBlackFallback: GPUTexture;
  private readonly tetrahedralRadianceBlackFallbackView: GPUTextureView;
  private readonly tetrahedralRadiancePageValidityFallback: GPUTexture;
  private readonly tetrahedralRadiancePageValidityFallbackView: GPUTextureView;
  private boundRadiance?: SparseVoxelSceneRenderSource["tetrahedralRadiance"];
  private tetrahedralRadianceBlackPages?: GPUTexture;
  private tetrahedralRadianceBlackPagesView?: GPUTextureView;
  private readonly fluidCoverageFallback: GPUTexture;
  private readonly fluidCoverageFallbackView: GPUTextureView;
  private fluidCoverage?: WebGpuSvoFluidCoverage;
  private rigidMotionSource?: GPUBuffer;
  /** xyz centre, w radius of one sphere over every body; negative radius = none. */
  private rigidBounds: [number, number, number, number] = [0, 0, 0, -1];
  private readonly rigidBoundsUpload = new Float32Array(4);
  private readonly rigidBoundsUploadWords = new Uint32Array(this.rigidBoundsUpload.buffer);
  private readonly gBufferTargets: SparseVoxelGBufferTargetArena;
  private readonly pickingReadback: SparseVoxelGpuPickingReadbackRing;
  private lastPickingTarget?: GPUTexture;
  private readonly targetViews = new WeakMap<GPUTexture, GPUTextureView>();
  /** Resource/source epoch. Later compatible frames do not invalidate a copy already ordered on the queue. */
  private pickingFrameToken = 1;
  private paramsWords?: Uint32Array<ArrayBuffer>;
  private rasterAo?: SvoRasterAo;
  private rasterAoPipelines?: RasterAoPipelines;
  private source?: SparseVoxelSceneRenderSource;
  private scene?: SparseVoxelDrySceneData;
  private primitiveDirtyBounds: readonly SvoDrySceneDirtyBounds[] = [];
  private lightingOptions: SvoLightingOptions = DEFAULT_SVO_LIGHTING_OPTIONS;
  private silhouetteRefinementEnabled = false;
  private renderTuning: SvoRenderTuning = DEFAULT_SVO_RENDER_TUNING;
  /** Pixel-trace probe: compiled on first request, never during normal startup. */
  private probePipeline?: GPURenderPipeline;
  private probeLayout?: GPUBindGroupLayout;
  private probeBindGroup?: GPUBindGroup;
  private probeBuffers?: SparseVoxelPixelTraceBuffers;
  private probeTarget?: GPUTexture;
  private probeTargetView?: GPUTextureView;
  private readonly pixelProbe = new Compiled(() => this.compilePixelProbe());
  private probeRequest?: { pixelX: number; pixelY: number; token: number };
  /** Whether this frame ran the cone prepass; the probe encoded after its passes keeps it. */
  private frameConePrepass = false;
  /** Whether the frame the unread probe was encoded beside ran the cone prepass. */
  private probeConePrepass = false;

  constructor(
    private readonly device: GPUDevice,
    private readonly uniformBuffer: GPUBuffer,
    private readonly bodyBuffer: GPUBuffer,
    targetFormat: GPUTextureFormat = "rgba16float",
    private readonly traversalMode: SvoDryTraversalMode = "hybrid",
    private readonly brickOccupancyMode: SvoBrickOccupancyMode = "bounds",
    private readonly shadingPath: SvoDryShadingPath = "inline",
    private readonly screenSpaceTerminationPixels = 0,
    private readonly rasterRigidDiscovery = false,
    private readonly coneFanout = false,
    private readonly experiments: SvoDryOptimizationExperiments = {},
  ) {
    // The low-level renderer may be constructed for traced/reference studies.
    // Its initial visibility must match the resources compiled for that arm;
    // production selects the Raster + AO arm before applying app defaults.
    this.lightingOptions = { ...DEFAULT_SVO_LIGHTING_OPTIONS,
      coneTracingMode: experiments.rasterAo ? "raster-ao" : "cones" };
    if (targetFormat !== SVO_GBUFFER_RENDER_TARGET_CONTRACT.externalRadianceDepthFormat) {
      throw new Error(`Sparse voxel dry scene location 0 must use ${SVO_GBUFFER_RENDER_TARGET_CONTRACT.externalRadianceDepthFormat}`);
    }
    if (shadingPath !== "inline" && shadingPath !== "split") throw new RangeError(`Unsupported dry-scene shading path: ${shadingPath}`);
    if (screenSpaceTerminationPixels > 0
      && !((traversalMode === "canonical" && shadingPath === "inline")
        || (traversalMode === "raster-primary" && shadingPath === "split"))) {
      throw new RangeError("Screen-space termination requires canonical inline or raster-primary split traversal");
    }
    if (experiments.rasterAo) {
      if (!experiments.surfaceMesh || shadingPath !== "split" || experiments.voxelLightCache !== false) {
        throw new RangeError("Raster + AO requires mesh split shading and no voxel light cache");
      }
      this.rasterAo = new SvoRasterAo(device);
    }
    this.rasterPrimary = traversalMode === "raster-primary";
    if (experiments.surfaceMesh && (!this.rasterPrimary || shadingPath !== "split" || screenSpaceTerminationPixels !== 0)) {
      throw new RangeError("Surface mesh requires raster-primary, split shading and a zero screen-space threshold");
    }
    // Matches `primaryEntrySeed` in the shader builder exactly: the pass and the
    // fragment binding that reads it are one decision, and a disagreement would
    // be a pipeline whose layout carries a plane nothing writes.
    this.primaryEntryPrepassEnabled = shadingPath === "split" && traversalMode !== "raster-primary"
      && experiments.primaryEntryPrepass !== false;
    this.rasterPrimaryDirect = experiments.surfaceMesh === true || experiments.rasterPrimaryDirect === true
      || experiments.rasterPrimaryNoFragmentDepth === true
      || experiments.rasterPrimaryHsrProbe === true;
    // The scene-primitive arm follows the brick arm's control switch unless it
    // is selected on its own, so the existing `rasterPrimaryDirect` lane stays
    // the fully historical raster-primary graph it has always been.
    this.scenePrimitiveDirect = this.rasterPrimaryDirect || experiments.scenePrimitiveDirect === true;
    if (this.rasterPrimary) {
      if (!(shadingPath === "split" && rasterRigidDiscovery)) {
        throw new RangeError("Raster-primary traversal requires split shading with raster rigid discovery");
      }
      // Four depth-tested colour planes replace the split path's untested
      // storage-texture writes, so the device must have granted the wider
      // per-sample budget requested by requiredFluidDeviceLimits.
      if (device.limits.maxColorAttachmentBytesPerSample < SVO_BRICK_RASTER_CONTRACT.colorAttachmentBytesPerSample) {
        throw new RangeError(`Raster-primary traversal needs maxColorAttachmentBytesPerSample >= ${SVO_BRICK_RASTER_CONTRACT.colorAttachmentBytesPerSample}`);
      }
    }
    // The thresholded graph deliberately removes bodies from its exact-only
    // brick shader, so it keeps the independently depth-tested rigid arm. The
    // threshold-zero coverage resolve still folds the small analytic loop.
    this.rasterRigidActive = rasterRigidDiscovery
      && (!(this.rasterPrimary && !this.rasterPrimaryDirect) || this.screenSpaceTerminationPixels > 0);
    this.paramsBuffer = device.createBuffer({ label: "Sparse voxel dry scene parameters", size: SVO_DRY_SCENE_PARAMS_LAYOUT.sizeBytes, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.voxelSpecularCounters = device.createBuffer({ label: "Voxel specular diagnostics", size: 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.sceneArenaBuffer = device.createBuffer({
      label: "Live authored scene arena (materials, primitives/BVH)",
      size: SVO_DRY_SCENE_ARENA_LAYOUT.sizeBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.lightingBuffer = device.createBuffer({ label: "Sparse voxel dry scene lighting arena", size: SVO_DRY_SCENE_LIGHTING_ARENA_LAYOUT.sizeBytes + SKY_CAPTURE_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(this.lightingBuffer, SVO_DRY_SCENE_LIGHTING_ARENA_LAYOUT.sizeBytes, skyCaptureWords());
    this.rigidCutAtlas=new RigidCutRenderAtlas(device);
    this.rigidMotionUniformBuffer = device.createBuffer({ label: "Sparse voxel rigid motion uniform mirror", size: SVO_DRY_RIGID_MOTION_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    if (this.rasterPrimary) {
      // Viewport-independent by construction: the band is per authored record,
      // not per pixel, so it survives every resize the coverage arena does not.
      this.bandStateBuffer = device.createBuffer({
        label: "Sparse voxel near-field analytic band state",
        size: SVO_SCENE_PRIMITIVE_BAND_STATE_BYTES,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
      this.bandParamsBuffer = device.createBuffer({
        label: "Sparse voxel near-field analytic band controls",
        size: SVO_SCENE_PRIMITIVE_BAND_PARAMS_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      this.coverageAuditBuffer = device.createBuffer({
        label: "Sparse voxel scene-primitive coverage arena audit",
        size: SVO_SCENE_PRIMITIVE_COVERAGE_AUDIT_BYTES,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
      this.coverageAuditReadback = new StagedReadback(device, {
        label: "Sparse voxel scene-primitive coverage audit readback",
        size: SVO_SCENE_PRIMITIVE_COVERAGE_AUDIT_BYTES,
      });
      this.scenePrimitiveOverflowPublicationBuffer = device.createBuffer({
        label: "Sparse voxel scene-primitive overflow instance publication",
        size: 32,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.coverageOverflowIndirectBuffer = device.createBuffer({
        label: "Sparse voxel coverage overflow draw arguments",
        size: SVO_DRAW_INDIRECT_ARGS_BYTES,
        usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
      });
      this.writeBandParams();
    }
    if (coneFanout) {
      this.coneFanoutFrameBuffer = device.createBuffer({
        label: "Sparse voxel cone fan-out frame",
        size: SVO_CONE_FANOUT_CONTRACT.frameBytes,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
    }
    this.nodeMipFallbackAtlas = device.createTexture({ label: "Sparse voxel node-mip fallback atlas", size: [1, 1, 1], dimension: "3d", format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING });
    this.nodeMipFallbackAtlasView = this.nodeMipFallbackAtlas.createView({ dimension: "3d" });
    this.nodeMipFallbackDirectory = device.createTexture({ label: "Sparse voxel node-mip fallback directory", size: [2, 1], format: "rgba32uint", usage: GPUTextureUsage.TEXTURE_BINDING });
    this.nodeMipFallbackDirectoryView = this.nodeMipFallbackDirectory.createView();
    this.nodeMipFallbackDirectPageTable = device.createTexture({ label: "Sparse voxel node-mip fallback page table", size: [1, 1, 1], format: "rgba32uint", usage: GPUTextureUsage.TEXTURE_BINDING });
    this.nodeMipFallbackDirectPageTableView = this.nodeMipFallbackDirectPageTable.createView();
    this.nodeMipPageValidityFallback = device.createTexture({
      label: "Sparse voxel node-mip page-validity fallback",
      size: [1, 1],
      format: "r32uint",
      usage: GPUTextureUsage.TEXTURE_BINDING,
    });
    this.nodeMipPageValidityFallbackView = this.nodeMipPageValidityFallback.createView();
    this.surfaceTextures = new SurfaceTextureAtlasGpu(device);
    this.nodeMipFallbackSampler = device.createSampler({ label: "Sparse voxel node-mip fallback sampler", addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge", addressModeW: "clamp-to-edge", magFilter: "linear", minFilter: "linear" });
    this.tetrahedralRadianceFallback = [0, 1, 2, 3].map((lobe) => device.createTexture({
      label: `Sparse voxel tetrahedral-radiance fallback lobe ${lobe}`,
      size: [1, 1, 1], dimension: "3d", format: "rgb9e5ufloat", usage: GPUTextureUsage.TEXTURE_BINDING,
    })) as unknown as readonly [GPUTexture, GPUTexture, GPUTexture, GPUTexture];
    this.tetrahedralRadianceFallbackViews = this.tetrahedralRadianceFallback.map((texture) => texture.createView({ dimension: "3d" })) as unknown as readonly [GPUTextureView, GPUTextureView, GPUTextureView, GPUTextureView];
    this.tetrahedralRadianceBlackFallback = device.createTexture({
      label: "Sparse voxel tetrahedral-radiance black-page fallback",
      size: [1, 1],
      format: "r32uint",
      usage: GPUTextureUsage.TEXTURE_BINDING,
    });
    this.tetrahedralRadianceBlackFallbackView = this.tetrahedralRadianceBlackFallback.createView();
    this.tetrahedralRadiancePageValidityFallback = device.createTexture({
      label: "Sparse voxel tetrahedral-radiance page-validity fallback",
      size: [1, 1],
      format: "r32uint",
      usage: GPUTextureUsage.TEXTURE_BINDING,
    });
    this.tetrahedralRadiancePageValidityFallbackView = this.tetrahedralRadiancePageValidityFallback.createView();
    // Zero-initialized, and the packed frame reports invalid alongside it, so a
    // scene with no solver never samples this and never shows a water shadow.
    this.fluidCoverageFallback = device.createTexture({ label: "Sparse voxel fluid coverage fallback", size: [1, 1, 1], dimension: "3d", format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING });
    this.fluidCoverageFallbackView = this.fluidCoverageFallback.createView({ dimension: "3d" });
    this.gBufferTargets = new SparseVoxelGBufferTargetArena(device);
    this.pickingReadback = new SparseVoxelGpuPickingReadbackRing(device);
  }

  async initialize(progress?: (label: string, completed: number, total: number) => void): Promise<void> {
    this.sculptWallMesh = new SculptWallMesh(this.device);
    this.sculptSubstrate = new WebgpuSculptSubstrate(this.device);
    await this.sculptSubstrate.initialize();
    if (this.experiments.surfaceMesh) await prepareMeshVolumeSurfaces();
    const report = (completed: number) => progress?.(
      SVO_PRESENTATION_STARTUP_STAGES[completed]!, completed, SVO_PRESENTATION_STARTUP_STAGES.length,
    );
    report(0);
    // Mesh mode fails closed and never dispatches the monolithic primary.
    // Do not specialize that unused ray-marching pipeline during raster startup.
    const meshOnly = this.experiments.surfaceMesh === true;
    const fragmentShader = meshOnly ? undefined : this.traversalMode === "hybrid" && this.brickOccupancyMode === "off" && this.screenSpaceTerminationPixels === 0
      ? drySceneShader : createSvoDrySceneFragmentWGSL(1, this.traversalMode, this.brickOccupancyMode, this.shadingPath, this.screenSpaceTerminationPixels,
        false, this.rasterPrimary && this.rasterRigidDiscovery, false,
        { ...this.experiments, voxelLightCache: false });
    report(1);
    const [vertexModule, fragmentModule] = await Promise.all([
      checkedModule(this.device, "Sparse voxel dry scene vertex", drySceneVertexShader),
      fragmentShader === undefined ? Promise.resolve(undefined) : checkedModule(this.device, `Sparse voxel dry scene fragment (${this.traversalMode}, brick-${this.brickOccupancyMode})`,
        fragmentShader),
    ]);
    report(2);
    this.layout = this.device.createBindGroupLayout({
      label: `Sparse voxel dry scene bindings (${this.traversalMode})`,
      entries: sparseVoxelDrySceneBindGroupLayoutEntries(this.traversalMode),
    });
    if (fragmentModule) this.pipeline = await this.device.createRenderPipelineAsync({
      label: `Sparse voxel dry scene (${this.traversalMode}, brick-${this.brickOccupancyMode})`, layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.layout] }),
      vertex: { module: vertexModule, entryPoint: "vertexMain" }, fragment: { module: fragmentModule, entryPoint: "fragmentMain", targets: [
        { format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.externalRadianceDepthFormat },
        { format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.packedSurfaceFormat },
        { format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.identityMediaFormat },
      ] },
      primitive: { topology: "triangle-list" },
      depthStencil: {
        format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat,
        depthWriteEnabled: true,
        depthCompare: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthCompare,
      },
    });
    this.vertexModule = vertexModule;
    // The brick draw layout is a pipeline-layout input of the split bundle, so
    // instance emission compiles first.
    report(3);
    this.ensureSurfaceMeshBuffers();
    await this.ensureBrickCullPipelines();
    await this.ensurePrimaryEntryPrepassPipelines();
    report(4);
    // These bundles are independent. Track each completion while retaining the
    // parallel compile that keeps overall startup bounded by the slowest
    // browser/driver job rather than the sum of all three.
    let completedFamilies = 4;
    const trackFamily = async (label: string, work: Promise<void>) => {
      await work;
      completedFamilies += 1;
      progress?.(`${label} ready`, completedFamilies, SVO_PRESENTATION_STARTUP_STAGES.length);
    };
    await Promise.all([
      trackFamily(SVO_PRESENTATION_STARTUP_STAGES[4],
        this.shadingPath === "split" ? this.ensureSplitPipelines(1) : Promise.resolve()),
      trackFamily(SVO_PRESENTATION_STARTUP_STAGES[5],
        this.rasterRigidDiscovery ? this.ensureRasterRigidPipeline() : Promise.resolve()),
      trackFamily(SVO_PRESENTATION_STARTUP_STAGES[6],
        this.coneFanout ? this.ensureConeFanoutPipelines() : Promise.resolve()),
    ]);
    report(7);
    this.rebuild();
  }

  private async ensureConeFanoutPipelines(): Promise<void> {
    if (!this.coneFanout || (this.coneFanoutWorkerPipeline && this.coneFanoutReducerPipeline
      && (!this.latticeCapable || this.latticeWorkerPipeline))) return;
    this.coneFanoutSceneLayout ??= this.device.createBindGroupLayout({
      label: "Sparse voxel cone fan-out scene",
      entries: svoConeFanoutSceneBindGroupLayoutEntries(),
    });
    this.coneFanoutWorkerLayout ??= this.device.createBindGroupLayout({
      label: "Sparse voxel cone fan-out worker",
      entries: svoConeFanoutWorkerBindGroupLayoutEntries(),
    });
    this.coneFanoutReducerLayout ??= this.device.createBindGroupLayout({
      label: "Sparse voxel cone fan-out reducer",
      entries: svoConeFanoutReducerBindGroupLayoutEntries(),
    });
    const [workerModule, reducerModule] = await Promise.all([
      checkedModule(this.device, "Sparse voxel cone fan-out worker", createSvoConeFanoutWorkerWGSL({
        coneMarcherWGSL: createSvoDryConeMarcherWGSL({
          storedVoxelFloor: true,
          contentCeilingClip: true,
        }),
        visibilityFlags: {
          ambientOcclusion: SVO_DRY_VISIBILITY_FLAGS.ambientOcclusion,
          exactShadow: SVO_DRY_VISIBILITY_FLAGS.exactShadow,
          globalIllumination: SVO_DRY_VISIBILITY_FLAGS.globalIllumination,
        },
      })),
      checkedModule(this.device, "Sparse voxel cone fan-out reducer", svoConeFanoutReducerWGSL),
    ]);
    // The lattice march shares the worker module, so the screen and lattice
    // lanes run one cone body and one reduction. Compiled with the fan-out
    // because the toggle is live and needs no second module compile to flip.
    const latticeCapable = this.latticeCapable;
    if (latticeCapable) {
      this.latticeWorkerLayout ??= this.device.createBindGroupLayout({
        label: "Sparse voxel lattice visibility worker",
        entries: svoLatticeWorkerBindGroupLayoutEntries(),
      });
    }
    [this.coneFanoutWorkerPipeline, this.coneFanoutReducerPipeline, this.latticeWorkerPipeline] = await Promise.all([
      this.device.createComputePipelineAsync({
        label: "Sparse voxel cone fan-out worker",
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.coneFanoutSceneLayout, this.coneFanoutWorkerLayout] }),
        compute: { module: workerModule, entryPoint: "svoConeFanoutWorker" },
      }),
      this.device.createComputePipelineAsync({
        label: "Sparse voxel cone fan-out reducer",
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.coneFanoutReducerLayout] }),
        compute: { module: reducerModule, entryPoint: "svoConeFanoutReduce" },
      }),
      latticeCapable ? this.device.createComputePipelineAsync({
        label: "Sparse voxel lattice visibility worker",
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.coneFanoutSceneLayout, this.latticeWorkerLayout!] }),
        compute: { module: workerModule, entryPoint: "svoLatticeConeMarch" },
      }) : Promise.resolve(undefined),
    ]);
    // Initialisation compiles the split bundle alongside; if it activated a
    // lattice bundle before these layouts existed, its targets are built now.
    if (this.splitPipelineLattice) this.ensureLatticeTargets();
  }

  /**
   * Compile the opt-in visibility/G-buffer then lighting pair. Entry-point
   * reachability keeps primary traversal out of the lighting pass for opaque
   * pixels even though both entries share one source module.
   */
  private activateSplitPipelineBundle(scale: SvoConeLightingScale, bundle: SvoDrySplitPipelineBundle): void {
    this.rasterAoPipelines = bundle.rasterAo;
    this.splitVisibilityPipeline = bundle.visibility;
    this.splitRasterRigidVisibilityPipeline = bundle.rasterRigidVisibility;
    this.primarySeamClosurePipeline = bundle.primarySeamClosure;
    this.splitLightingPipeline = bundle.lighting;
    this.splitOptimizedLightingPipeline = bundle.optimizedLighting;
    this.splitPrecomputedLightingPipeline = bundle.precomputedLighting;
    this.splitReconstructedLightingPipeline = bundle.reconstructedLighting;
    this.splitSkyLightingPipeline = bundle.skyLighting;
    this.conePrepassResetPipeline = bundle.prepassReset;
    this.conePrepassCoherentPipeline = bundle.prepassCoherent;
    this.conePrepassBoundaryPipeline = bundle.prepassBoundary;
    this.worldGiFramePipeline = bundle.worldGiFrame;
    this.worldGiCachePipeline = bundle.worldGiCache;
    this.voxelLightDemandPipeline = bundle.voxelLightDemand;
    this.voxelLightPopulatePipeline = bundle.voxelLightPopulate;
    this.surfaceMeshPipelines = bundle.surfaceMesh;
    this.brickBackgroundPipeline = bundle.brickBackground;
    this.brickRasterPipeline = bundle.brickRaster;
    this.brickCoveragePipeline = bundle.brickCoverage;
    this.brickCoverageResolvePipeline = bundle.brickCoverageResolve;
    this.brickLodResolvePipeline = bundle.brickLodResolve;
    this.brickExactResolvePipeline = bundle.brickExactResolve;
    this.brickCoverageOverflowPipeline = bundle.brickCoverageOverflow;
    this.scenePrimitiveRasterPipeline = bundle.scenePrimitiveRaster;
    this.importedSurfacePipeline = bundle.importedSurface;
    this.importedCutPipeline = bundle.importedCut;
    this.sculptWallPipeline = bundle.sculptWall;
    this.sculptWallBuild = bundle.sculptWallBuild;
    this.importedSurfaceSelectPipeline = bundle.importedSurfaceSelect;
    this.importedSurfaceResetPipeline = bundle.importedSurfaceReset;
    this.scenePrimitiveCoveragePipeline = bundle.scenePrimitiveCoverage;
    this.scenePrimitiveLodResolvePipeline = bundle.scenePrimitiveLodResolve;
    this.scenePrimitiveComputeArgsPipeline = bundle.scenePrimitiveComputeArgs;
    this.scenePrimitiveComputeResolvePipeline = bundle.scenePrimitiveComputeResolve;
    this.scenePrimitiveDepthBridgePipeline = bundle.scenePrimitiveDepthBridge;
    this.scenePrimitiveCoverageResolvePipeline = bundle.scenePrimitiveCoverageResolve;
    this.scenePrimitiveCoverageOverflowPipeline = bundle.scenePrimitiveCoverageOverflow;
    this.latticeKeyPipeline = bundle.latticeKeys;
    this.splitPipelineLattice = bundle.lattice;
    this.splitPipelineGlobalIllumination = bundle.globalIlluminationCapable;
    this.splitPipelineBackdropTerrain = bundle.backdropTerrain;
    this.splitPipelineRigidBodies = bundle.rigidBodies;
    this.splitPipelineScale = scale;
    // A bodiless kernel is live, so the next body would otherwise stall on a
    // compile; build its body twin in the background now. A failure here is
    // not this frame's: the real request recompiles and reports it.
    if (!bundle.rigidBodies) void this.ensureSplitPipelines(scale, true).catch(() => undefined);
    if (this.requestedBundleFailure?.scale === scale) this.requestedBundleFailure = undefined;
    this.requestedBundleResourceFailure = undefined;
    this.ensureSplitTargets();
    this.ensureConePrepassTargets();
    // The store lives only while a lattice bundle is active; the screen arm
    // never pays its memory.
    if (bundle.lattice) this.ensureLatticeTargets();
    else this.releaseLatticeTargets();
  }

  /**
   * Selects between two already-compiled exact primary-discovery strategies.
   * The measured Metal crossover is above one body and below six; four keeps
   * small scenes on the cheaper analytic loop while amortizing raster passes
   * for body stacks. Body motion never changes this choice or recompiles WGSL.
   */
  setRigidBodyCount(bodyCount: number, bounds?: SvoDryRigidBounds): void {
    const rigidBodiesBefore = this.rigidBodiesRequested();
    this.rigidBodyCount = bodyCount;
    this.rigidBodyCountPublished = true;
    if (this.shadingPath === "split" && rigidBodiesBefore !== this.rigidBodiesRequested()) this.requestSpecializedSplitVariant();
    // Shadow and contact rays consult one sphere around the whole set before
    // they read a body, so it is republished whenever bodies move even though
    // the count has not changed. An empty scene publishes a negative radius,
    // which retires the body loop outright rather than shrinking it.
    const hasBounds = bodyCount > 0 && bounds !== undefined;
    const x = hasBounds ? bounds.centre_m[0] : 0;
    const y = hasBounds ? bounds.centre_m[1] : 0;
    const z = hasBounds ? bounds.centre_m[2] : 0;
    const radius = hasBounds ? Math.max(bounds.radius_m, 0) : -1;
    if (x !== this.rigidBounds[0] || y !== this.rigidBounds[1]
      || z !== this.rigidBounds[2] || radius !== this.rigidBounds[3]) {
      this.rigidBounds[0] = x; this.rigidBounds[1] = y;
      this.rigidBounds[2] = z; this.rigidBounds[3] = radius;
      // Motion changes only this sphere. Repacking all scene parameters here
      // also rebuilt shadow-light metadata and allocated several arrays/frame.
      this.rigidBoundsUpload.set(this.rigidBounds);
      this.device.queue.writeBuffer(this.paramsBuffer, SVO_DRY_SCENE_PARAMS_LAYOUT.rigidBoundsWordOffset * 4, this.rigidBoundsUpload);
      this.paramsWords?.set(this.rigidBoundsUploadWords, SVO_DRY_SCENE_PARAMS_LAYOUT.rigidBoundsWordOffset);
    }
    // The coverage resolve carries an analytic body loop of its own (W1's
    // impostor fold), so raster-primary no longer needs the twelve-instance
    // impostor pass to see a body at all — and dropping it is what releases
    // stationary primary reuse, which is worth far more than the pass it
    // replaces. The direct arm keeps the impostors: its background pass traces
    // terrain only, so there a body can come from nowhere else.
    const foldedIntoCoverageResolve = this.rasterPrimary && !this.rasterPrimaryDirect
      && this.screenSpaceTerminationPixels === 0;
    const active = !foldedIntoCoverageResolve
      && (svoDryRigidPrimaryStrategy(bodyCount, this.rasterRigidDiscovery) === "raster"
        || (this.rasterPrimary && bodyCount > 0));
    if (active === this.rasterRigidActive) return;
    this.rasterRigidActive = active;
  }

  private async ensureRasterRigidPipeline(): Promise<void> {
    if (!this.rasterRigidDiscovery || (this.rasterRigidPipeline && this.rasterRigidBridgePipeline) || !this.layout) return;
    // The main dry-scene shader deliberately exposes BodyGPU as a uniform so
    // its already-wide fragment interface stays below Metal's storage-buffer
    // limit. The small rigid pipelines bind the same live GPUBuffer through a
    // dedicated storage layout instead; no upload, stale cache, or shader
    // recompilation is required when a body moves.
    this.rasterRigidInputLayout ??= this.device.createBindGroupLayout({
      label: "Sparse voxel raster-rigid live inputs",
      entries: svoRigidRasterInputBindGroupLayoutEntries(),
    });
    this.rasterRigidLayout ??= this.device.createBindGroupLayout({
      label: "Sparse voxel raster-rigid certificate bridge input",
      entries: svoRigidRasterCoverageBridgeBindGroupLayoutEntries(),
    });
    this.rasterRigidInputBindGroup ??= this.device.createBindGroup({
      label: "Sparse voxel raster-rigid live input binding",
      layout: this.rasterRigidInputLayout,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.bodyBuffer } },
        { binding: 14, resource: { buffer: this.rigidMotionUniformBuffer } },
        {binding:15,resource:this.rigidCutAtlas.view},
      ],
    });
    const module = await checkedModule(this.device, "Sparse voxel analytic rigid raster", svoRigidRasterShader);
    const renderPipelineLayout = this.device.createPipelineLayout({ bindGroupLayouts: [this.rasterRigidInputLayout] });
    const bridgePipelineLayout = this.device.createPipelineLayout({ bindGroupLayouts: [this.rasterRigidInputLayout, this.rasterRigidLayout] });
    [this.rasterRigidPipeline, this.rasterRigidBridgePipeline, this.rasterRigidDirectPipeline] = await Promise.all([this.device.createRenderPipelineAsync({
        label: "Sparse voxel analytic rigid primary discovery",
        layout: renderPipelineLayout,
        vertex: { module, entryPoint: "rigidRasterVertex" },
        fragment: { module, entryPoint: "rigidRasterFragment", targets: [
          { format: SVO_RIGID_RASTER_CONTRACT.packedSurfaceFormat },
          { format: SVO_RIGID_RASTER_CONTRACT.identityMediaFormat },
          { format: SVO_RIGID_RASTER_CONTRACT.primaryGeometryFormat },
        ] },
        primitive: { topology: "triangle-list", cullMode: "none" },
        depthStencil: {
          format: SVO_RIGID_RASTER_CONTRACT.depthFormat,
          depthWriteEnabled: SVO_RIGID_RASTER_CONTRACT.depthWriteEnabled,
          depthCompare: SVO_RIGID_RASTER_CONTRACT.depthCompare,
        },
      }), this.device.createRenderPipelineAsync({
        label: "Sparse voxel raster-rigid certificate bridge",
        layout: bridgePipelineLayout,
        vertex: { module, entryPoint: "rigidRasterVertex" },
        fragment: { module, entryPoint: SVO_RIGID_RASTER_CONTRACT.splitBridgeEntryPoint, targets: [
          { format: SVO_RIGID_RASTER_CONTRACT.geometryFormat },
          { format: SVO_RIGID_RASTER_CONTRACT.identityFormat },
        ] },
        primitive: { topology: "triangle-list", cullMode: "none" },
      }), this.device.createRenderPipelineAsync({
        label: "Analytic rigid surfaces in primary pass", layout: renderPipelineLayout,
        vertex: { module, entryPoint: "rigidRasterVertex" },
        fragment: { module, entryPoint: "rigidDirectFragment", targets: [
          { format: SVO_RIGID_RASTER_CONTRACT.packedSurfaceFormat },
          { format: SVO_RIGID_RASTER_CONTRACT.identityMediaFormat },
          { format: SVO_RIGID_RASTER_CONTRACT.geometryFormat },
          { format: SVO_RIGID_RASTER_CONTRACT.identityFormat },
        ] },
        primitive: { topology: "triangle-list", cullMode: "none" },
        depthStencil: { format: SVO_RIGID_RASTER_CONTRACT.depthFormat, depthWriteEnabled: true, depthCompare: SVO_RIGID_RASTER_CONTRACT.depthCompare },
      })]);
    this.ensureSplitTargets();
  }

  /**
   * Emission, prefix scan and scatter for the brick instance list. The module
   * is standalone — camera uniform, published topology and the `SvoMapping`
   * prefix of `DryParams` — so it is independent of cone-lighting scale and of
   * the renderer's fragment-only shading bindings.
   */
  private ensureSurfaceMeshBuffers(): void {
    if (!this.experiments.surfaceMesh || this.surfaceMeshState) return;
    this.surfaceMeshStatus = { state: "pending" };
    this.surfaceMeshReadback = new StagedReadback(this.device, { label: "Voxel mesh status", size: SVO_SURFACE_MESH_STATE_BYTES });
    this.surfaceMeshState = this.device.createBuffer({ label: "Voxel surface mesh publication",
      size: SVO_SURFACE_MESH_STATE_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.surfaceMeshCullIndirect = this.device.createBuffer({ label: "Voxel mesh indirect dispatch", size: 12,
      usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST });
    const requestedBytes = this.experiments.surfaceMeshMaxBytes ?? this.device.limits.maxStorageBufferBindingSize;
    if (!Number.isSafeInteger(requestedBytes) || requestedBytes < 32) throw new RangeError("Surface mesh budget must be an integer of at least 32 bytes");
    this.surfaceMeshMaximumBytes = Math.floor(Math.min(requestedBytes, this.device.limits.maxStorageBufferBindingSize, this.device.limits.maxBufferSize) / 32) * 32;
    this.surfaceMeshArena = this.createSurfaceMeshArena(Math.min(SVO_SURFACE_MESH_INITIAL_BYTES, this.surfaceMeshMaximumBytes));
    this.surfaceMeshEmptyMaintenance = this.device.createBuffer({ label: "Absent voxel maintenance list", size: 256, usage: GPUBufferUsage.STORAGE });
    this.surfaceMeshVisible = this.createSurfaceMeshVisible(this.surfaceMeshArena.size);
    this.surfaceMeshComputeLayout = this.device.createBindGroupLayout({ entries: svoSurfaceMeshComputeBindGroupLayoutEntries() });
    this.surfaceMeshDrawLayout = this.device.createBindGroupLayout({ entries: [
      // Compute as well: the shadow maps list the quads a partial redraw draws.
      { binding: 31, visibility: GPUShaderStage.VERTEX | GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 35, visibility: GPUShaderStage.VERTEX | GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 33, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 41, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
      { binding: 42, visibility: GPUShaderStage.FRAGMENT | GPUShaderStage.VERTEX | GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
    ] });
    this.ensureSurfaceMeshWork();
    this.bindSurfaceMeshBuffers();
  }

  private createSurfaceMeshArena(bytes: number): GPUBuffer {
    this.surfaceMeshArenaAllocations += 1;
    return this.device.createBuffer({ label: "Cached voxel boundary quads", size: bytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  }

  private createSurfaceMeshVisible(arenaBytes: number): GPUBuffer {
    return this.device.createBuffer({ label: "Camera and primary candidate voxel indices", size: arenaBytes / 4, usage: GPUBufferUsage.STORAGE });
  }

  /**
   * Replace the arena with a larger one holding the same quads. Only a whole
   * build, or the reserve it earns when it completes, comes here. The whole
   * arena is copied in queue order: unlike a readback-derived prefix length,
   * that remains correct whatever the GPU has extracted since the receipt.
   */
  private growSurfaceMeshArena(bytes: number): void {
    const current = this.surfaceMeshArena!;
    const grown = this.createSurfaceMeshArena(bytes);
    const copy = this.device.createCommandEncoder({ label: "Retain voxel mesh quads in a larger arena" });
    copy.copyBufferToBuffer(current, 0, grown, 0, current.size);
    this.device.queue.submit([copy.finish()]);
    this.surfaceMeshArena = grown;
    const previousVisible = this.surfaceMeshVisible!;
    this.surfaceMeshVisible = this.createSurfaceMeshVisible(bytes);
    this.bindSurfaceMeshBuffers();
    const retire = () => { current.destroy(); previousVisible.destroy(); };
    void this.device.queue.onSubmittedWorkDone().then(retire, retire);
  }

  /**
   * The per-leaf range table follows the source's leaf capacity. A new
   * capacity invalidates every range, so the table is re-created zeroed and
   * the GPU state is reset to a first build.
   */
  private ensureSurfaceMeshWork(): void {
    if (!this.surfaceMeshState) return;
    const leafCapacity = Math.max(1, this.source?.structural?.capacities.leaves ?? 1);
    const maintenance = this.source?.structural?.sceneMaintenance;
    const maintenanceBuffer = maintenance?.buffer ?? this.surfaceMeshEmptyMaintenance!;
    const rebind = this.surfaceMeshMaintenanceBuffer !== maintenanceBuffer;
    if (this.surfaceMeshWork && this.surfaceMeshWorkLeafCapacity === leafCapacity) {
      if (rebind) { this.surfaceMeshMaintenanceBuffer = maintenanceBuffer; this.writeSurfaceMeshHostWords(); this.bindSurfaceMeshBuffers(); }
      return;
    }
    const previous = this.surfaceMeshWork;
    this.surfaceMeshWork = this.device.createBuffer({ label: "Voxel mesh brick ranges and worklist", size: surfaceMeshWorkBytes(leafCapacity),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.surfaceMeshWorkLeafCapacity = leafCapacity;
    this.surfaceMeshMaintenanceBuffer = maintenanceBuffer;
    if (previous) { this.resetSurfaceMeshState(); const retire = () => previous.destroy(); void this.device.queue.onSubmittedWorkDone().then(retire, retire); }
    else this.writeSurfaceMeshHostWords();
    if (this.surfaceMeshComputeLayout) this.bindSurfaceMeshBuffers();
  }

  /** Zero the GPU builder state to a first build, keeping the arena bound as it is. */
  private resetSurfaceMeshState(): void {
    if (!this.surfaceMeshState) return;
    this.surfaceMeshEpoch += 1;
    this.surfaceMeshBatchWords.fill(0);
    this.device.queue.writeBuffer(this.surfaceMeshState, 0, new Uint32Array(SVO_SURFACE_MESH_STATE_BYTES / 4));
    this.writeSurfaceMeshHostWords();
    this.surfaceMeshBuildPresentations = 0;
    // The first build that follows is a whole build and sizes the arena again.
    this.surfaceMeshGrowable = true;
    this.surfaceMeshBuilderIdle = false;
    // The GPU counters were zeroed with the rest of the state: until its first
    // receipt the status must not claim builds the new builder never ran.
    if (this.surfaceMeshStatus) this.surfaceMeshStatus = { ...this.surfaceMeshStatus, state: "pending", drawn: false, buildPhase: "extracting",
      builds: 0, wholeBuilds: 0, incrementalBuilds: 0, lastBuildKind: undefined, completedBricks: 0, totalBricks: 0 };
  }

  /** Words only the host writes: maintenance layout and table capacity. */
  private writeSurfaceMeshHostWords(): void {
    if (!this.surfaceMeshState) return;
    const W = SVO_SURFACE_MESH_STATE;
    const maintenance = this.source?.structural?.sceneMaintenance;
    // Without a dirty journal the mesh cannot follow the voxelizer brick by
    // brick, and answers every publication with a whole build.
    const bound = maintenance !== undefined && this.surfaceMeshMaintenanceBuffer === maintenance.buffer;
    this.device.queue.writeBuffer(this.surfaceMeshState, W.hostMaintenance * 4,
      new Uint32Array([bound && maintenance.journal ? 1 : 0, this.surfaceMeshWorkLeafCapacity]));
    const terrain = bound ? maintenance?.renderTerrain : undefined;
    this.device.queue.writeBuffer(this.surfaceMeshState, W.hostRenderTerrain * 4, new Uint32Array([
      (terrain?.offsetBytes ?? 0) / 4, (terrain?.editPagesOffsetBytes ?? 0) / 4,
      (this.scene?.primitiveRecords[7] ?? 0) & 0xffff,
    ]));
    const boundary = bound ? maintenance?.solidBoundary : undefined;
    const boundaryWords = new Uint32Array(7), boundaryFloats = new Float32Array(boundaryWords.buffer);
    if (boundary) { boundaryWords[0] = boundary.offsetBytes / 4; boundaryFloats.set(boundary.origin_m, 1); boundaryFloats.set(boundary.cellSize_m, 4); }
    this.device.queue.writeBuffer(this.surfaceMeshState, W.hostSolidBoundary * 4, boundaryWords);
    this.device.queue.writeBuffer(this.surfaceMeshState, W.hostSurfaceVertices * 4, new Uint32Array([bound ? ((maintenance?.surfaceVertexOffsetBytes ?? 0) / 4) | (maintenance?.surfaceVertexKind === "dual-marching-cubes" ? 0x80000000 : 0) : 0]));
    this.device.queue.writeBuffer(this.surfaceMeshState, W.hostMaintenanceStateWords * 4,
      new Uint32Array([(maintenance?.stateOffsetBytes ?? 0) / 4, (maintenance?.dirtyBrickOffsetBytes ?? 0) / 4, maintenance?.dirtyBrickCapacity ?? 0]));
  }

  private bindSurfaceMeshBuffers(): void {
    this.surfaceMeshRebinds += 1;
    this.surfaceMeshComputeGroup = this.device.createBindGroup({ layout: this.surfaceMeshComputeLayout!, entries: [
      { binding: 30, resource: { buffer: this.surfaceMeshState! } },
      { binding: 32, resource: { buffer: this.surfaceMeshArena! } },
      { binding: 34, resource: { buffer: this.surfaceMeshVisible! } },
      { binding: 40, resource: { buffer: this.surfaceMeshWork! } },
      { binding: 41, resource: { buffer: this.surfaceMeshMaintenanceBuffer ?? this.surfaceMeshEmptyMaintenance! } },
    ] });
    this.surfaceMeshDrawGroup = this.device.createBindGroup({ layout: this.surfaceMeshDrawLayout!, entries: [
      { binding: 31, resource: { buffer: this.surfaceMeshArena! } },
      { binding: 35, resource: { buffer: this.surfaceMeshVisible! } },
      { binding: 33, resource: { buffer: this.surfaceMeshState! } },
      { binding: 41, resource: { buffer: this.surfaceMeshMaintenanceBuffer ?? this.surfaceMeshEmptyMaintenance! } },
      { binding: 42, resource: { buffer: this.surfaceMeshWork! } },
    ] });
  }

  /**
   * Act on one state receipt. The receipt is an asynchronous map that gates
   * nothing on the edit path: it reports status, lets the build passes stop
   * being encoded once a build is seen complete, and sizes the arena while a
   * whole build runs. An edit's build is started, extracted and drawn by the
   * GPU without waiting for one. Every decision here is idempotent against
   * stale receipts because the GPU only resumes an overflowed batch when it
   * sees a larger binding.
   */
  private surfaceMeshShadowReceipt = "";
  /** The presentation whose state the receipt behind the current status copied. */
  private surfaceMeshStatusPresentation = -1;
  /** The latest receipt found no build running. */
  private surfaceMeshBuilderIdle = false;

  private applySurfaceMeshReceipt(words: Uint32Array, arenaBytes: number, epoch: number, presentation: number): void {
    // A map can complete after a structural reset. Its counters belong to the
    // retired builder and must not size the arena or change the new status.
    if (epoch !== this.surfaceMeshEpoch) return;
    // A whole build sizes the arena, and so does the reserve it earns.
    if (words[SVO_SURFACE_MESH_STATE.building] !== 0 && words[SVO_SURFACE_MESH_STATE.mode] === SVO_SURFACE_MESH_MODE.initial) this.surfaceMeshGrowable = true;
    const receipt = interpretSurfaceMeshState(words, { arenaBytes, maximumBytes: this.surfaceMeshMaximumBytes, growable: this.surfaceMeshGrowable });
    const previous = this.surfaceMeshStatus;
    this.surfaceMeshStatus = receipt.status;
    this.surfaceMeshStatusPresentation = presentation;
    this.surfaceMeshBuilderIdle = !receipt.building;
    // Voxels finalized after this receipt was copied start a build it cannot show.
    if (receipt.status.state === "ready" && presentation < this.surfaceMeshActivityPresentation) {
      this.surfaceMeshStatus = { ...receipt.status, state: "pending", buildPhase: "extracting" };
    }
    const shadowWords = SVO_SURFACE_MESH_STATE;
    this.surfaceMeshShadowReceipt = [shadowWords.topologyRevision, shadowWords.geometryRevision,
      shadowWords.frontCursor, shadowWords.front, shadowWords.builds,
      shadowWords.consumedMaintenanceRevision, shadowWords.usable].map(index => words[index]).join(":");
    if (previous?.state === "ready" && receipt.status.state === "pending") this.surfaceMeshBuildPresentations = 0;
    const current = this.surfaceMeshArena!;
    if (receipt.grow) {
      // The GPU rolled the overflowing batch back to its checkpoint and
      // paused. Prepare recognizes the larger binding and resumes on its own.
      if (current.size / SVO_SURFACE_MESH_QUAD_BYTES <= receipt.grow.overflowQuads && current.size < this.surfaceMeshMaximumBytes) {
        const bytes = Math.min(this.surfaceMeshMaximumBytes, current.size * 2);
        this.growSurfaceMeshArena(bytes);
        this.surfaceMeshStatus = { ...this.surfaceMeshStatus, state: "pending", buildPhase: "extracting",
          allocatedBytes: bytes, capacityQuads: bytes / SVO_SURFACE_MESH_QUAD_BYTES,
          detail: "Mesh storage enlarged; resuming from completed bricks." };
      }
    } else if (this.surfaceMeshGrowable && !receipt.building && receipt.usable && arenaBytes === current.size) {
      // The whole build is complete. Its arena is topped up once to hold the
      // reserve edits draw on, and is then fixed: no edit allocates or rebinds.
      const quads = (receipt.status.requiredQuads ?? 0) + surfaceMeshReserveQuads(receipt.status.requiredQuads ?? 0);
      const bytes = Math.min(this.surfaceMeshMaximumBytes, quads * SVO_SURFACE_MESH_QUAD_BYTES);
      if (bytes > current.size) {
        this.growSurfaceMeshArena(bytes);
        this.surfaceMeshStatus = { ...this.surfaceMeshStatus, allocatedBytes: bytes, capacityQuads: bytes / SVO_SURFACE_MESH_QUAD_BYTES };
      }
      this.surfaceMeshGrowable = false;
    }
    this.surfaceMeshStatus = { ...this.surfaceMeshStatus, arenaAllocations: this.surfaceMeshArenaAllocations,
      arenaRebinds: this.surfaceMeshRebinds, reserveFrozen: !this.surfaceMeshGrowable };
  }

  /** Includes face count, overflow, source revisions, build count and raster readiness. */
  copySurfaceMeshDiagnostics(encoder: GPUCommandEncoder, target: GPUBuffer): boolean {
    if (!this.surfaceMeshState || target.size < SVO_SURFACE_MESH_HEADER_BYTES) return false;
    encoder.copyBufferToBuffer(this.surfaceMeshState, 0, target, 0, SVO_SURFACE_MESH_HEADER_BYTES);
    return true;
  }

  private static readonly meshComputeDescriptors = new Map<string, GPUComputePassDescriptor>();

  private encodeSurfaceMeshCompute(encoder: GPUCommandEncoder, usePrepass: boolean, group: number,
    label: string, pipeline: GPUComputePipeline, groups = 1): void {
    const pipelines = this.surfaceMeshPipelines!;
    const state = this.surfaceMeshState!;
    // The indirect passes read their dispatch from state words a preceding
    // pass wrote; a buffer bound for storage in the pass cannot also be its
    // indirect argument, so the words are copied out first.
    const indirectWord = pipeline === pipelines.cull ? SVO_SURFACE_MESH_STATE.cullDispatch
      : pipeline === pipelines.candidates ? SVO_SURFACE_MESH_STATE.candidateDispatch
        : pipeline === pipelines.count || pipeline === pipelines.emit ? SVO_SURFACE_MESH_STATE.extractDispatch
          : pipeline === pipelines.select ? SVO_SURFACE_MESH_STATE.selectDispatch : undefined;
    const indirect = indirectWord !== undefined;
    if (indirect) encoder.copyBufferToBuffer(state, indirectWord * 4, this.surfaceMeshCullIndirect!, 0, 12);
    let descriptor = SparseVoxelDrySceneRenderer.meshComputeDescriptors.get(label);
    if (!descriptor) {
      descriptor = { label };
      SparseVoxelDrySceneRenderer.meshComputeDescriptors.set(label, descriptor);
    }
    const pass = encoder.beginComputePass(descriptor);
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, this.bindGroup);
    if (usePrepass) pass.setBindGroup(1, this.conePrepassBindGroup!);
    pass.setBindGroup(group, this.surfaceMeshComputeGroup!);
    if (indirect) pass.dispatchWorkgroupsIndirect(this.surfaceMeshCullIndirect!, 0);
    else pass.dispatchWorkgroups(Math.min(groups, 65535), Math.max(1, Math.ceil(groups / 65535)));
    pass.end();
  }

  /**
   * Map the receipt a preceding submitted frame copied. Polled at the start of
   * every encode, before the dry frame decides on reuse, so a reused frame
   * still collects the receipt that can confirm it.
   */
  private pollSurfaceMeshReceipt(): void {
    const readback = this.surfaceMeshReadback;
    if (readback?.state !== "copied") return;
    const arenaBytes = this.surfaceMeshReceiptArenaBytes;
    const epoch = this.surfaceMeshReceiptEpoch;
    const presentation = this.surfaceMeshReceiptPresentation;
    const words = this.surfaceMeshReceiptWords;
    // Destruction resolves the read empty; device loss cancels the diagnostic.
    void readback.read(bytes => { words.set(new Uint32Array(bytes)); return true; })
      .then(read => { if (read) this.applySurfaceMeshReceipt(words, arenaBytes, epoch, presentation); }, () => {});
  }

  private encodeSurfaceMesh(encoder: GPUCommandEncoder, views: SparseVoxelGBufferViews,
    usePrepass: boolean, group: number, tracePhase?: RenderFrameSeam<"svo">): void {
    this.ensureSurfaceMeshWork();
    this.pollSurfaceMeshReceipt();
    const readback = this.surfaceMeshReadback!;
    const pipelines = this.surfaceMeshPipelines!;
    const state = this.surfaceMeshState!;
    const W = SVO_SURFACE_MESH_STATE;
    // The voxelizer says, without a readback, that it encoded maintenance
    // this frame: bricks may have been finalized, so the build passes are
    // encoded in this same presentation and the edit is meshed the frame its
    // voxels land. No receipt copied before now can call the mesh complete.
    const activity = this.source?.structural?.sceneMaintenance?.activity ?? 0;
    if (activity !== this.surfaceMeshSeenActivity) {
      this.surfaceMeshSeenActivity = activity;
      this.surfaceMeshActivityPresentation = this.surfaceMeshPresentation;
      if (this.surfaceMeshStatus?.state === "ready") {
        this.surfaceMeshStatus = { ...this.surfaceMeshStatus, state: "pending", buildPhase: "extracting" };
        this.surfaceMeshBuildPresentations = 0;
      }
    }
    // GPU prepare checks the dirty journal, revisions, completion and capacity
    // before every batch; the host only decides how many bricks one
    // presentation extracts. The ramp restarts with each build so a small
    // edit's re-extraction is a cheap presentation, and climbs while a build
    // stays pending. While the drawn mesh is complete the build passes are
    // left out: a build the GPU starts on its own (a publication the host did
    // not make) is discovered by the bounded status poll.
    const pending = !surfaceMeshGeometrySettled(this.surfaceMeshStatus);
    const drawn = this.surfaceMeshStatus?.drawn === true;
    const bricks = pending ? surfaceMeshBuildBricks(this.surfaceMeshBuildPresentations, drawn) : SVO_SURFACE_MESH_BUILD_BRICKS_INITIAL;
    this.surfaceMeshBuildPresentations = pending ? this.surfaceMeshBuildPresentations + 1 : 0;
    // Count and emit are dispatched indirectly, sized by the schedule to the
    // batch it takes from the worklist; the host caps only the batch.
    if (this.surfaceMeshBatchWords[0] !== bricks) {
      this.surfaceMeshBatchWords[0] = bricks;
      this.device.queue.writeBuffer(state, W.bricksPerBatch * 4, this.surfaceMeshBatchWords);
    }
    this.encodeSurfaceMeshCompute(encoder, usePrepass, group, "Voxel surface mesh revision check", pipelines.prepare);
    if (pending) {
      this.encodeSurfaceMeshCompute(encoder, usePrepass, group, "Voxel surface mesh dirty journal ingestion", pipelines.ingest, SVO_SURFACE_MESH_INGEST_GROUPS);
      this.encodeSurfaceMeshCompute(encoder, usePrepass, group, "Voxel surface mesh batch schedule", pipelines.schedule);
      this.encodeSurfaceMeshCompute(encoder, usePrepass, group, "Voxel surface mesh quad count", pipelines.count);
      this.encodeSurfaceMeshCompute(encoder, usePrepass, group, "Voxel surface mesh range allocation", pipelines.allocate, Math.ceil(bricks / 64));
      this.encodeSurfaceMeshCompute(encoder, usePrepass, group, "Voxel surface mesh quad emission", pipelines.emit);
    }
    this.encodeSurfaceMeshCompute(encoder, usePrepass, group, "Voxel surface mesh publication", pipelines.publish);
    tracePhase?.("surface-mesh-update");
    // Selection and culling run before the exact planes rather than between
    // them and the mesh, so the two draws share one render pass. Neither
    // compute touches what the background reads (the build header publication
    // wrote and the dirty boxes written after selection); they only fill the
    // leaf table and the indirect draw. Two passes stored all four primary
    // planes and depth (52 B/px) and loaded them straight back.
    // Indirect: prepare sizes it to the leaf slots the tree has published, not its reserve.
    this.encodeSurfaceMeshCompute(encoder, usePrepass, group, "Voxel mesh detail selection", pipelines.select);
    // The dirty boxes mask exactly the bricks still pending after this
    // presentation's batch and the leaf scan selection may have run.
    if (pending) this.encodeSurfaceMeshCompute(encoder, usePrepass, group, "Voxel surface mesh dirty boxes", pipelines.boxes);
    // A fixed direct dispatch over the arena's capacity; each thread reads the
    // drawable quad count publication stored and the rest return at once.
    if (this.experiments.surfaceMeshCulling !== false) {
      this.encodeSurfaceMeshCompute(encoder, usePrepass, group, "Voxel primary geometry compaction", pipelines.candidates);
      this.encodeSurfaceMeshCompute(encoder, usePrepass, group, "Voxel primary candidate dispatch", pipelines.cullDispatch);
      this.encodeSurfaceMeshCompute(encoder, usePrepass, group, "Voxel mesh culling", pipelines.cull, Math.ceil(this.surfaceMeshArena!.size / 32 / 64));
    }
    if (this.importedSurfaceInstances.length && this.importedSurfacePipeline) {
          if (this.experiments.importedSurfaceBatching !== false) {
            const reset = encoder.beginComputePass({ label: "Native asset draw-group reset" });
            reset.setPipeline(this.importedSurfaceResetPipeline!);
            reset.setBindGroup(0, this.bindGroup); reset.setBindGroup(1, this.importedSurfaceLodGroup!);
            reset.dispatchWorkgroups(Math.ceil(this.importedSurfaceGroups.length / 64)); reset.end();
          }
          const select = encoder.beginComputePass(this.importedSurfaceSelectDescriptor);
          select.setPipeline(this.importedSurfaceSelectPipeline!);select.setBindGroup(0,this.bindGroup);select.setBindGroup(1,this.importedSurfaceLodGroup!);
          select.dispatchWorkgroups(Math.ceil(this.importedSurfaceInstances.length/64));select.end();
    }
    tracePhase?.("surface-mesh-cull");
    const identityStore = this.identityPlanesInspected || this.rigidBodyCount > 0 || this.rasterRigidActive || this.silhouetteRefinementEnabled ? "store" : "discard";
    const compact = this.experiments.surfaceMeshCompactTargets !== false && identityStore === "discard";
    const previous = this.surfaceMeshPass;
    const attachments = previous?.colorAttachments as (GPURenderPassColorAttachment | null)[] | undefined;
    if (!previous || previous.depthStencilAttachment?.view !== views.hardwareDepth
      || attachments![0]?.view !== (compact ? undefined : views.packedSurface) || attachments![1]?.view !== (compact ? undefined : views.identityMedia)
      || attachments![2]!.view !== this.splitGeometryView || attachments![3]!.view !== this.splitOpaqueIdentityView
      || (!compact && attachments![0]!.storeOp !== identityStore)) {
      this.surfaceMeshPass = { label: "Voxel surface mesh rasterization",
        colorAttachments: this.rasterPrimaryAttachments(views, "clear", identityStore).map((attachment, index) => compact && index < 2 ? null : attachment),
        depthStencilAttachment: { view: views.hardwareDepth, depthLoadOp: "clear", depthStoreOp: "store", depthClearValue: 0 } };
    }
    const rigid = this.rasterRigidActive && !this.disabledStages.has("rigid-impostor") && !this.identityPlanesInspected;
    const cached = this.surfaceMeshDrawCache;
    if (!cached || cached.main !== this.bindGroup || cached.pipelines !== pipelines
      || cached.mesh !== this.surfaceMeshDrawGroup || cached.prepass !== (usePrepass ? this.conePrepassBindGroup : undefined)
      || cached.group !== group || cached.planes !== this.source!.structural!.planarBoundaries.count
      || cached.instances !== this.importedSurfaceInstances || cached.imported !== this.importedSurfacePipeline
      || cached.records !== this.importedSurfaceLodRecords || cached.args !== this.importedSurfaceDrawArgs
      || cached.wallRevision !== this.sculptWallMesh?.revision || cached.wallPipeline !== this.sculptWallPipeline
      || cached.cuts !== (this.sculptSubstrate?.proxyCount ?? this.scene?.sculptCuts?.[0] ?? 0) || cached.cutPipeline !== this.importedCutPipeline
      || cached.compact !== compact || cached.rigid !== rigid || cached.rigidPipeline !== this.rasterRigidDirectPipeline
      || cached.rigidGroup !== this.rasterRigidInputBindGroup) {
      this.surfaceMeshDrawCache = this.createSurfaceMeshDrawBundle(usePrepass, group, compact);
    }
    // The background draw rewrites reversed depth and all source planes before
    // either old or new body pixels are shaded. Shadows, AO and water still
    // run across the complete current frame.
    const rect = !pending && this.primaryRedrawRect;
    const descriptor = this.surfaceMeshPass!;
    const draw = encoder.beginRenderPass(rect ? { ...descriptor,
      colorAttachments: Array.from(descriptor.colorAttachments, a => a && { ...a, loadOp: "load" as const }),
      depthStencilAttachment: { ...descriptor.depthStencilAttachment!, depthLoadOp: "load" },
    } : descriptor);
    if (rect) draw.setScissorRect(rect.x, rect.y, rect.width, rect.height);
    if (!rect || rect.width && rect.height) draw.executeBundles(this.surfaceMeshDrawCache!.bundles);
    draw.end();
    // Build receipts remain prompt. Once ready, status is telemetry: the GPU
    // still checks revisions and culls the current camera every frame, while
    // host-only/unknown publications are discovered by a bounded 250 ms poll.
    // Known maintenance above marks pending immediately, so edits never wait
    // for this telemetry cadence to begin extraction.
    const receiptNow = performance.now();
    if (readback.idle && (pending || receiptNow - this.surfaceMeshReadbackAt_ms >= 250)) {
      this.surfaceMeshReadbackAt_ms = receiptNow;
      readback.encode(encoder, (encoder, staging) => encoder.copyBufferToBuffer(state, 0, staging, 0, SVO_SURFACE_MESH_STATE_BYTES));
      this.surfaceMeshReceiptArenaBytes = this.surfaceMeshArena!.size;
      this.surfaceMeshReceiptEpoch = this.surfaceMeshEpoch;
      this.surfaceMeshReceiptPresentation = this.surfaceMeshPresentation;
    }
    this.surfaceMeshPresentation += 1;
    tracePhase?.("surface-mesh-draw");
  }

  /** Commands and bindings are immutable until a publication/variant changes.
   * Camera, body poses, LOD and visible draw counts remain GPU buffer contents,
   * so replaying these commands never caches visibility or skips a fresh draw. */
  private createSurfaceMeshDrawBundle(usePrepass: boolean, group: number, compact: boolean) {
    const pipelines = this.surfaceMeshPipelines!;
    const state = this.surfaceMeshState!;
    const draw = this.device.createRenderBundleEncoder({ label: "Cached primary draw commands",
      colorFormats: (compact ? compactMeshPrimaryTargets : rasterPrimaryTargets).map(target => target?.format ?? null),
      depthStencilFormat: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat });
    draw.setBindGroup(0, this.bindGroup);
    if (usePrepass) draw.setBindGroup(1, this.conePrepassBindGroup!);
    draw.setBindGroup(group, this.surfaceMeshDrawGroup!);
    // Background, projected exact slabs, then cached voxel triangles. Slabs
    // test only their covered pixels instead of scanning the entire catalogue.
    const primaryPipeline = (pipeline: GPURenderPipeline) => compact ? this.compactMeshPrimaryPipelines.get(pipeline)! : pipeline;
    draw.setPipeline(primaryPipeline(pipelines.background)); draw.draw(3);
    draw.setPipeline(primaryPipeline(pipelines.planar)); draw.draw(4, this.source!.structural!.planarBoundaries.count);
    // Keep native assets in the same tile pass: do not store and reload
    // four full-resolution G-buffer attachments and hardware depth.
    if (this.importedSurfaceInstances.length && this.importedSurfacePipeline) {
          draw.setPipeline(primaryPipeline(this.importedSurfacePipeline));
          draw.setBindGroup(0, this.bindGroup);
          if (this.experiments.importedSurfaceBatching !== false) {
            this.importedSurfaceGroups.forEach((batch, index) => {
              const mesh = this.importedSurfaceMeshes.get(batch.asset)!;
              draw.setVertexBuffer(0, mesh.vertices);
              // Each asset/LOD owns a bounded compact instance-ID segment.
              // firstInstance stays zero; no optional device feature is needed.
              draw.setVertexBuffer(1, this.importedSurfaceInstanceIds!, batch.instanceOffset * 4, batch.capacity * 4);
              draw.setIndexBuffer(mesh.indices, "uint32");
              draw.drawIndexedIndirect(this.importedSurfaceDrawArgs!, index * 20);
            });
          } else {
            for (let instance = 0; instance < this.importedSurfaceInstances.length; instance++) {
              const mesh = this.importedSurfaceMeshes.get(this.importedSurfaceInstances[instance]!.asset)!;
              draw.setVertexBuffer(0, mesh.vertices);
              draw.setVertexBuffer(1, this.importedSurfaceInstanceIds!, instance * 4, 4);
              draw.setIndexBuffer(mesh.indices, "uint32");
              draw.drawIndexedIndirect(this.importedSurfaceDrawArgs!, instance * 20);
            }
          }
    }
    const cuts = this.sculptSubstrate?.proxyCount ?? this.scene?.sculptCuts?.[0] ?? 0;
    if (cuts && this.importedSurfaceInstances.length && this.importedCutPipeline) {
      draw.setBindGroup(0, this.bindGroup);
      if (this.sculptWallMeshEnabled && this.sculptWallPipeline && this.sculptWallMesh) {
        draw.setPipeline(primaryPipeline(this.sculptWallPipeline)); this.sculptWallMesh.draw(draw);
      } else { draw.setPipeline(primaryPipeline(this.importedCutPipeline)); draw.draw(36, cuts); }
    }
    draw.setPipeline(primaryPipeline(pipelines.draw));
    if (usePrepass) draw.setBindGroup(1, this.conePrepassBindGroup!);
    draw.setBindGroup(group, this.surfaceMeshDrawGroup!);
    draw.drawIndirect(state, (pipelines.farDraw ? SVO_SURFACE_MESH_STATE.nearNormalDraw : SVO_SURFACE_MESH_STATE.packedDraw) * 4);
    if (pipelines.farDraw) {
      draw.setPipeline(primaryPipeline(pipelines.farDraw));
      draw.drawIndirect(state, SVO_SURFACE_MESH_STATE.farNormalDraw * 4);
    }
    if (this.rasterRigidActive && !this.disabledStages.has("rigid-impostor") && !this.identityPlanesInspected) {
      draw.setPipeline(this.rasterRigidDirectPipeline!);
      draw.setBindGroup(0, this.rasterRigidInputBindGroup!);
      draw.draw(SVO_RIGID_RASTER_CONTRACT.verticesPerProxy, SVO_RIGID_RASTER_CONTRACT.maximumBodies);
    }
    return { bundles: [draw.finish()], wallRevision: this.sculptWallMesh?.revision, wallPipeline: this.sculptWallPipeline, cuts, cutPipeline: this.importedCutPipeline, compact, main: this.bindGroup, pipelines, mesh: this.surfaceMeshDrawGroup,
      prepass: usePrepass ? this.conePrepassBindGroup : undefined, group,
      planes: this.source!.structural!.planarBoundaries.count, instances: this.importedSurfaceInstances,
      imported: this.importedSurfacePipeline, records: this.importedSurfaceLodRecords, args: this.importedSurfaceDrawArgs,
      rigid: this.rasterRigidActive && !this.disabledStages.has("rigid-impostor") && !this.identityPlanesInspected,
      rigidPipeline: this.rasterRigidDirectPipeline, rigidGroup: this.rasterRigidInputBindGroup };
  }

  /** Keep a ready full-identity variant for picking, overlays and seam closure.
   * Lighting alone consumes only the last two targets. Removing the unused
   * targets also removes their tile footprint and fragment output work. */
  private async compileMeshPrimaryPipeline(descriptor: GPURenderPipelineDescriptor): Promise<GPURenderPipeline> {
    const pipeline = await this.device.createRenderPipelineAsync(descriptor);
    if (this.experiments.surfaceMeshCompactTargets !== false) {
      const compact = await this.device.createRenderPipelineAsync({ ...descriptor,
        label: `${descriptor.label} (lighting planes only)`,
        fragment: { ...descriptor.fragment!, targets: compactMeshPrimaryTargets },
      });
      this.compactMeshPrimaryPipelines.set(pipeline, compact);
    }
    return pipeline;
  }

  private async ensureBrickCullPipelines(): Promise<void> {
    if (!this.rasterPrimary || this.brickEmitPipeline) return;
    await this.brickCull.ensure();
  }

  private async compileBrickCullPipelines(): Promise<void> {
    this.brickCullLayout = this.device.createBindGroupLayout({
      label: "Sparse voxel brick instance emission bindings",
      entries: svoBrickRasterCullBindGroupLayoutEntries(),
    });
    this.brickDrawLayout = this.device.createBindGroupLayout({
      label: "Sparse voxel brick instance draw bindings",
      entries: svoBrickRasterDrawBindGroupLayoutEntries(),
    });
    this.brickCoverageLayout = this.device.createBindGroupLayout({
      label: "Sparse voxel conservative brick coverage bindings",
      entries: svoBrickRasterCoverageBindGroupLayoutEntries(),
    });
    this.brickCoverageResolveLayout = this.device.createBindGroupLayout({
      label: "Sparse voxel conservative brick resolve bindings",
      entries: [...svoBrickRasterCoverageBindGroupLayoutEntries(), {
        binding: SVO_BRICK_RASTER_CONTRACT.lodKeyBinding,
        visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: "uint" },
      }],
    });
    this.scenePrimitiveCoverageLayout = this.device.createBindGroupLayout({
      label: "Sparse voxel scene-primitive occlusion coverage bindings",
      entries: [...svoBrickRasterCoverageBindGroupLayoutEntries(), {
        binding: SVO_BRICK_RASTER_CONTRACT.primaryGeometryBinding,
        visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: "unfilterable-float" },
      }, {
        binding: SVO_BRICK_RASTER_CONTRACT.primaryIdentityBinding,
        visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: "uint" },
      }],
    });
    // Binding 6 joins the resolve set because `traceLeafPayload` resolves
    // accepted planar terminal records, including from raster-generated hits.
    const resolveBindings = new Set([0, 1, 2, 3, 4, 6, 9, 14, 15, 28]);
    this.brickResolveSceneLayout = this.device.createBindGroupLayout({
      label: "Sparse voxel conservative brick resolve scene bindings",
        entries: sparseVoxelDrySceneBindGroupLayoutEntries(this.traversalMode).filter((entry) => resolveBindings.has(entry.binding)),
    });
    this.bandComputeLayout = this.device.createBindGroupLayout({
      label: "Sparse voxel near-field band selection bindings",
      entries: svoScenePrimitiveBandComputeBindGroupLayoutEntries(),
    });
    this.bandReadLayout = this.device.createBindGroupLayout({
      label: "Sparse voxel near-field band membership binding",
      entries: [
        ...svoScenePrimitiveBandReadBindGroupLayoutEntries(),
        ...(this.screenSpaceTerminationPixels > 0
          ? [{ binding: 8, visibility: GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE,
            buffer: { type: "storage" as const } }]
          : []),
      ],
    });
    this.coverageOverflowArgsLayout = this.device.createBindGroupLayout({
      label: "Sparse voxel coverage overflow draw-args bindings",
      entries: svoRasterCoverageOverflowArgsBindGroupLayoutEntries(),
    });
    // One module for both arms: the brick proxy and the authored-SDF proxy are
    // the same thirty-six vertices, and the instance count each arm publishes
    // comes from its own publication buffer rather than from the shader.
    const overflowArgsModule = await checkedModule(this.device, "Sparse voxel coverage overflow draw args",
      createSvoRasterCoverageOverflowArgsWGSL({
        verticesPerInstance: SVO_SCENE_PRIMITIVE_RASTER_CONTRACT.verticesPerProxy,
      }));
    this.coverageOverflowArgsPipeline = await this.device.createComputePipelineAsync({
      label: "Sparse voxel coverage overflow draw args",
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.coverageOverflowArgsLayout] }),
      compute: { module: overflowArgsModule, entryPoint: SVO_RASTER_COVERAGE_OVERFLOW_CONTRACT.entryPoints.publishArgs },
    });
    const bandModule = await checkedModule(this.device, "Sparse voxel near-field analytic band",
      createSvoScenePrimitiveBandWGSL({
        primitiveWordOffset: SVO_DRY_SCENE_ARENA_LAYOUT.primitiveOffsetBytes / 4,
      }));
    const bandLayout = this.device.createPipelineLayout({ bindGroupLayouts: [this.bandComputeLayout] });
    [this.bandClassifyPipeline, this.bandResolvePipeline] = await Promise.all(
      ([SVO_SCENE_PRIMITIVE_BAND_CONTRACT.entryPoints.classify,
        SVO_SCENE_PRIMITIVE_BAND_CONTRACT.entryPoints.resolve] as const).map((entryPoint) =>
        this.device.createComputePipelineAsync({
          label: `Sparse voxel near-field band ${entryPoint}`,
          layout: bandLayout,
          compute: { module: bandModule, entryPoint },
        })));
    const module = await checkedModule(this.device, "Sparse voxel brick instance emission",
      createSvoBrickRasterCullWGSL({ reversedZNear_m: SVO_DRY_SCENE_REVERSED_Z_NEAR_M }));
    const layout = this.device.createPipelineLayout({ bindGroupLayouts: [this.brickCullLayout] });
    const [emit, scan, scatter] = await Promise.all(
      ([SVO_BRICK_RASTER_CONTRACT.entryPoints.emit, SVO_BRICK_RASTER_CONTRACT.entryPoints.scan,
        SVO_BRICK_RASTER_CONTRACT.entryPoints.scatter] as const).map((entryPoint) =>
        this.device.createComputePipelineAsync({
          label: `Sparse voxel brick instance ${entryPoint}`, layout, compute: { module, entryPoint },
        })));
    this.brickEmitPipeline = emit;
    this.brickScanPipeline = scan;
    this.brickScatterPipeline = scatter;
    this.ensureBrickRasterBuffers();
  }

  /** Instance arenas are sized by published leaf capacity, not by leaf count. */
  private ensureBrickRasterBuffers(): void {
    const leafCapacity = this.source?.structural?.capacities.leaves ?? 0;
    if (!this.rasterPrimary || leafCapacity < 1 || this.brickLeafCapacity === leafCapacity) return;
    this.brickCandidateBuffer?.destroy();
    this.brickRasterPublicationBuffer?.destroy();
    const size = svoBrickRasterInstanceBytes(leafCapacity);
    this.brickCandidateBuffer = this.device.createBuffer({
      label: "Sparse voxel brick instance candidates", size, usage: GPUBufferUsage.STORAGE,
    });
    this.brickSortStateOffsetBytes = 0;
    this.brickInstanceOffsetBytes = svoBrickRasterPublicationInstanceOffsetBytes();
    this.brickRasterPublicationBuffer = this.device.createBuffer({
      label: "Sparse voxel brick raster publication (instances and sort state)",
      size: this.brickInstanceOffsetBytes + size,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.brickInstanceBuffer = this.brickRasterPublicationBuffer;
    this.brickSortStateBuffer = this.brickRasterPublicationBuffer;
    // Word zero is the indirect vertex count. Every frame clears from word one
    // onward, so this is written exactly once per allocation.
    this.device.queue.writeBuffer(this.brickSortStateBuffer, this.brickSortStateOffsetBytes,
      Uint32Array.of(SVO_BRICK_RASTER_CONTRACT.verticesPerInstance));
    this.brickLeafCapacity = leafCapacity;
    this.brickCullBindGroup = undefined;
    this.brickDrawBindGroup = undefined;
    this.brickCoverageBindGroup = undefined;
    this.brickCoverageResolveBindGroup = undefined;
    this.scenePrimitiveCoverageBindGroup = undefined;
  }

  /** Per-pixel conservative candidate storage; controls bind one dummy lane. */
  private ensureBrickCoverageBuffers(): void {
    if (!this.rasterPrimary || !this.targetWidth || !this.targetHeight) return;
    const width = this.rasterPrimaryDirect ? 1 : this.targetWidth;
    const height = this.rasterPrimaryDirect ? 1 : this.targetHeight;
    const tieredCompute = this.screenSpaceTerminationPixels > 0
      && this.device.limits.maxStorageTexturesPerShaderStage >= 5;
    if (this.brickCoverageCountBuffer && this.brickCoverageCandidateBuffer
      && (!tieredCompute || (this.scenePrimitiveComputeQueue && this.scenePrimitiveComputeIndirect))
      && this.brickCoverageWidth === width && this.brickCoverageHeight === height) return;
    this.brickCoverageCountBuffer?.destroy();
    this.brickCoverageCandidateBuffer?.destroy();
    this.scenePrimitiveComputeQueue?.destroy();
    this.scenePrimitiveComputeIndirect?.destroy();
    // One word per pixel, plus the eight-word tail: the overflow flag the
    // coverage fragments raise and the draw args the overflow pass draws from.
    // The draw args are staged out of here into their own indirect-only buffer
    // before each overflow pass: the overflow fragment binds this buffer as
    // writable storage to read its own pixel's count, and WebGPU forbids a
    // buffer being writable storage and the indirect source inside one pass.
    this.brickCoverageCountBuffer = this.device.createBuffer({
      label: "Sparse voxel conservative coverage counts",
      size: svoRasterCoverageCountAllocationBytes(width, height),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    // One arena for both coverage passes plus the seed tail between them; the
    // brick pass strides by its own 24 inside the wider scene-primitive
    // allocation. At 1600x1240 that is 1,984,000 px x (40+1) x 4 B = 325.4 MB,
    // against 190.5 MB for the brick arena alone — a second arena for the SDF
    // set would have cost 317 MB on top of it instead.
    const arenaBytes = svoRasterCoverageArenaBytes(width, height,
      SVO_SCENE_PRIMITIVE_RASTER_CONTRACT.coverageCandidatesPerPixel);
    // This allocation is the renderer's largest and it grows with the square of
    // the viewport. Left alone it fails as a Dawn validation error inside a bind
    // group several calls later, which is the "silent memory pressure" row of
    // the capacity audit; name it here instead, with the number.
    const arenaLimit = Math.min(this.device.limits.maxStorageBufferBindingSize, this.device.limits.maxBufferSize);
    if (arenaBytes > arenaLimit) {
      throw new RangeError(`Conservative coverage arena needs ${arenaBytes} B at ${width}x${height} `
        + `(${SVO_SCENE_PRIMITIVE_RASTER_CONTRACT.coverageCandidatesPerPixel} candidates per pixel plus the primary `
        + `depth seed) and the device grants ${arenaLimit} B`);
    }
    this.brickCoverageCandidateBuffer = this.device.createBuffer({
      label: "Sparse voxel conservative coverage candidate arena",
      size: arenaBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    if (tieredCompute) {
      // Four atomic header words followed by one packed coordinate per pixel.
      // Dispatch arguments are copied to a distinct buffer because the queue is
      // writable storage in the resolve pass and WebGPU forbids aliasing that
      // same buffer as an indirect source in the pass.
      this.scenePrimitiveComputeQueue = this.device.createBuffer({
        label: "Sparse voxel tiered scene-primitive exact-pixel queue",
        size: 4 * Uint32Array.BYTES_PER_ELEMENT + width * height * Uint32Array.BYTES_PER_ELEMENT,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
      this.scenePrimitiveComputeIndirect = this.device.createBuffer({
        label: "Sparse voxel tiered scene-primitive indirect dispatch",
        size: 3 * Uint32Array.BYTES_PER_ELEMENT,
        usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
      });
    } else {
      this.scenePrimitiveComputeQueue = undefined;
      this.scenePrimitiveComputeIndirect = undefined;
    }
    this.brickCoverageWidth = width;
    this.brickCoverageHeight = height;
    this.brickCoverageBindGroup = undefined;
    this.brickCoverageResolveBindGroup = undefined;
    this.scenePrimitiveCoverageBindGroup = undefined;
    this.scenePrimitiveComputeOutputBindGroup = undefined;
  }

  /**
   * The raster-primary probe's module and pipeline.
   *
   * Deliberately compiled beside the ray probe rather than with the frame's
   * pipelines: a session that never opens the diagnostic never pays for it. It
   * is also the only pipeline here that binds the instance list read-only,
   * which is what makes it an observer of the frame rather than a participant.
   */
  private async ensureBrickRasterProbe(): Promise<void> {
    if (!this.rasterPrimary || this.experiments.surfaceMesh || this.brickProbePipeline) return;
    // A missing primary probe degrades the diagnostic to its lighting half
    // rather than failing it: the ray probe still explains the shading. The
    // failure is kept, and a compile that failed on this device is not retried.
    if (this.brickProbe.error !== undefined) return;
    await this.brickProbe.ensure().catch(() => {});
  }

  private async compileBrickRasterProbe(): Promise<void> {
    try {
      this.brickProbeLayout = this.device.createBindGroupLayout({
        label: "Sparse voxel raster-primary probe bindings",
        entries: svoBrickRasterProbeBindGroupLayoutEntries(),
      });
      const module = await checkedModule(this.device, "Sparse voxel raster-primary probe",
        createSvoBrickRasterProbeWGSL({
          // The shipping brick fragment writes its own depth unless the
          // experiment removes it, and that is exactly what decides whether
          // the covering-proxy count is exact or an upper bound.
          fragmentDepthWritten: !this.experiments.rasterPrimaryHsrProbe
            && !this.experiments.rasterPrimaryNoFragmentDepth,
          primitiveWordOffset: SVO_DRY_SCENE_ARENA_LAYOUT.primitiveOffsetBytes / 4,
          sortStateWordOffset: this.brickSortStateOffsetBytes / 4,
          instanceWordOffset: this.brickInstanceOffsetBytes / 4,
          paramsWordCount: SVO_DRY_SCENE_PARAMS_LAYOUT.sizeBytes / 4,
          payloadLaneWordOffset: SVO_DRY_SCENE_PARAMS_LAYOUT.payloadLaneWordOffset,
          // The ordinary coverage primary has already published the exact
          // candidate list for every pixel. Direct and screen-space LOD arms
          // do not, so they keep the diagnostic's whole-list fallback.
          coverageAccelerated: !this.rasterPrimaryDirect
            && this.screenSpaceTerminationPixels === 0,
          // The world's own block, not this renderer's opinion of it. The probe
          // reads the lane *addresses* from the uniform for staleness, but which
          // decode to compile is a property of the layout and cannot change
          // under a live module.
          scenePayload: this.source?.structural?.scenePayloadLanes,
        }));
      this.brickProbeBuffers = new SparseVoxelBrickRasterProbeBuffers(this.device);
      this.brickProbePipeline = await this.device.createComputePipelineAsync({
        label: "Sparse voxel raster-primary probe",
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.brickProbeLayout] }),
        compute: { module, entryPoint: SVO_BRICK_RASTER_PROBE_CONTRACT.entryPoint },
      });
      this.rebuildBrickRasterBindGroups();
    } catch (error) {
      this.brickProbePipeline = undefined;
      this.brickProbeBuffers?.destroy();
      this.brickProbeBuffers = undefined;
      console.warn("Sparse voxel raster-primary probe unavailable", error);
      throw error;
    }
  }

  /**
   * The entry prepass module: one emission kernel and one depth draw.
   *
   * Compiled beside the brick cull and for the same reason it is separate from
   * the megakernel — it reads the camera uniform, the published topology and the
   * `SvoMapping` prefix of `DryParams`, and nothing the fragment stage owns.
   */
  private async ensurePrimaryEntryPrepassPipelines(): Promise<void> {
    if (!this.primaryEntryPrepassEnabled || this.primaryEntryCullPipeline) return;
    await this.primaryEntry.ensure();
  }

  private async compilePrimaryEntryPrepassPipelines(): Promise<void> {
    this.primaryEntryCullLayout = this.device.createBindGroupLayout({
      label: "Sparse voxel primary entry proxy emission bindings",
      entries: svoPrimaryEntryCullBindGroupLayoutEntries(),
    });
    this.primaryEntryDrawLayout = this.device.createBindGroupLayout({
      label: "Sparse voxel primary entry depth draw bindings",
      entries: svoPrimaryEntryDrawBindGroupLayoutEntries(),
    });
    const module = await checkedModule(this.device, "Sparse voxel primary entry prepass",
      createSvoPrimaryEntryPrepassWGSL({ reversedZNear_m: SVO_DRY_SCENE_REVERSED_Z_NEAR_M }));
    const [cull, draw] = await Promise.all([
      this.device.createComputePipelineAsync({
        label: "Sparse voxel primary entry proxy emission",
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.primaryEntryCullLayout] }),
        compute: { module, entryPoint: SVO_PRIMARY_ENTRY_PREPASS_CONTRACT.entryPoints.emit },
      }),
      this.device.createRenderPipelineAsync({
        label: "Sparse voxel primary entry depth",
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.primaryEntryDrawLayout] }),
        vertex: { module, entryPoint: SVO_PRIMARY_ENTRY_PREPASS_CONTRACT.entryPoints.vertex },
        fragment: {
          module, entryPoint: SVO_PRIMARY_ENTRY_PREPASS_CONTRACT.entryPoints.fragment,
          targets: [{ format: SVO_PRIMARY_ENTRY_PREPASS_CONTRACT.seedFormat }],
        },
        primitive: { topology: "triangle-list", cullMode: SVO_PRIMARY_ENTRY_PREPASS_CONTRACT.cullMode },
        // The same reversed-Z convention the G-buffer uses, on a private
        // depth plane: nearest entry wins under `greater`, and the primary
        // pass must be free to write its own farther surface depth after.
        depthStencil: {
          format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat,
          depthWriteEnabled: true,
          depthCompare: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthCompare,
        },
      }),
    ]);
    this.primaryEntryCullPipeline = cull;
    this.primaryEntryDrawPipeline = draw;
    this.ensurePrimaryEntryBuffers();
  }

  /** Instance arena sized by published leaf capacity, not by leaf count. */
  private ensurePrimaryEntryBuffers(): void {
    const leafCapacity = this.source?.structural?.capacities.leaves ?? 0;
    if (!this.primaryEntryPrepassEnabled || leafCapacity < 1
      || this.primaryEntryLeafCapacity === leafCapacity) return;
    this.primaryEntryPublicationBuffer?.destroy();
    this.primaryEntryPublicationBuffer = this.device.createBuffer({
      label: "Sparse voxel primary entry proxy publication (draw args and instances)",
      size: svoPrimaryEntryPublicationBytes(leafCapacity),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
    });
    // Word zero is the constant indirect vertex count; the frame clears word one
    // alone, so this is written exactly once per allocation.
    this.device.queue.writeBuffer(this.primaryEntryPublicationBuffer, 0,
      Uint32Array.of(SVO_PRIMARY_ENTRY_PREPASS_CONTRACT.verticesPerInstance));
    this.primaryEntryLeafCapacity = leafCapacity;
    this.primaryEntryCullBindGroup = undefined;
    this.primaryEntryDrawBindGroup = undefined;
  }

  private rebuildPrimaryEntryBindGroups(): void {
    const structural = this.source?.structural;
    if (!this.primaryEntryPrepassEnabled || !structural || !this.primaryEntryCullLayout
      || !this.primaryEntryDrawLayout || !this.primaryEntryPublicationBuffer) return;
    const { bindings } = SVO_PRIMARY_ENTRY_PREPASS_CONTRACT;
    this.primaryEntryCullBindGroup = this.device.createBindGroup({
      label: "Sparse voxel primary entry proxy emission binding",
      layout: this.primaryEntryCullLayout,
      entries: [
        { binding: bindings.uniforms, resource: { buffer: this.uniformBuffer } },
        { binding: bindings.mapping, resource: { buffer: this.paramsBuffer, offset: 0, size: SVO_PRIMARY_ENTRY_PREPASS_CONTRACT.mappingBindingBytes } },
        { binding: bindings.structure, resource: structural.structure },
        { binding: bindings.publication, resource: { buffer: this.primaryEntryPublicationBuffer } },
      ],
    });
    this.primaryEntryDrawBindGroup = this.device.createBindGroup({
      label: "Sparse voxel primary entry depth draw binding",
      layout: this.primaryEntryDrawLayout,
      entries: [
        { binding: bindings.uniforms, resource: { buffer: this.uniformBuffer } },
        { binding: bindings.mapping, resource: { buffer: this.paramsBuffer, offset: 0, size: SVO_PRIMARY_ENTRY_PREPASS_CONTRACT.mappingBindingBytes } },
        { binding: bindings.instances, resource: { buffer: this.primaryEntryPublicationBuffer, offset: svoPrimaryEntryInstanceOffsetBytes() } },
      ],
    });
  }

  /** Every resource the seeded primary needs before the megakernel may read the plane. */
  private get primaryEntryPrepassReady(): boolean {
    return Boolean(this.primaryEntryCullPipeline && this.primaryEntryDrawPipeline
      && this.primaryEntryCullBindGroup && this.primaryEntryDrawBindGroup
      && this.primaryEntryPublicationBuffer && this.primaryEntrySeedView && this.primaryEntryDepthView);
  }

  /**
   * Emit one padded proxy per voxel leaf, then resolve the nearest entry per
   * pixel with the depth test.
   *
   * The clear is the pass's other half and is never skipped: an unwritten texel
   * is read as "no voxel leaf on this ray", which is only true because this pass
   * wrote the whole plane this frame.
   */
  private encodePrimaryEntryPrepass(encoder: GPUCommandEncoder): void {
    encoder.clearBuffer(this.primaryEntryPublicationBuffer!, Uint32Array.BYTES_PER_ELEMENT,
      Uint32Array.BYTES_PER_ELEMENT);
    const cull = encoder.beginComputePass({ label: "Sparse voxel primary entry proxy emission" });
    cull.setPipeline(this.primaryEntryCullPipeline!);
    cull.setBindGroup(0, this.primaryEntryCullBindGroup!);
    cull.dispatchWorkgroups(Math.ceil(this.primaryEntryLeafCapacity
      / SVO_PRIMARY_ENTRY_PREPASS_CONTRACT.emitWorkgroupSize));
    cull.end();
    const depth = encoder.beginRenderPass({
      label: "Sparse voxel primary entry depth",
      colorAttachments: [{
        view: this.primaryEntrySeedView!,
        clearValue: { r: 0, g: SVO_PRIMARY_ENTRY_PREPASS_CONTRACT.emptyKey, b: 0, a: 0 },
        loadOp: "clear", storeOp: "store",
      }],
      depthStencilAttachment: {
        view: this.primaryEntryDepthView!,
        depthClearValue: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthClearValue,
        depthLoadOp: "clear",
        // Nothing downstream reads this plane; only the colour it resolved.
        depthStoreOp: "discard",
      },
    });
    depth.setPipeline(this.primaryEntryDrawPipeline!);
    depth.setBindGroup(0, this.primaryEntryDrawBindGroup!);
    depth.drawIndirect(this.primaryEntryPublicationBuffer!, 0);
    depth.end();
  }

  private rebuildBrickRasterBindGroups(): void {
    const structural = this.source?.structural;
    if (!this.rasterPrimary || !structural || !this.brickCullLayout || !this.brickDrawLayout
      || !this.brickCoverageLayout || !this.brickCoverageResolveLayout || !this.scenePrimitiveCoverageLayout
      || !this.brickResolveSceneLayout
      || !this.brickCandidateBuffer || !this.brickInstanceBuffer || !this.brickSortStateBuffer
      || !this.brickCoverageCountBuffer || !this.brickCoverageCandidateBuffer
      || !this.splitLodKeyView || !this.splitGeometryView || !this.splitOpaqueIdentityView) return;
    const { bindings } = SVO_BRICK_RASTER_CONTRACT;
    this.brickCullBindGroup = this.device.createBindGroup({
      label: "Sparse voxel brick instance emission binding",
      layout: this.brickCullLayout,
      entries: [
        { binding: bindings.uniforms, resource: { buffer: this.uniformBuffer } },
        { binding: bindings.mapping, resource: { buffer: this.paramsBuffer, offset: 0, size: SVO_BRICK_RASTER_CONTRACT.mappingBindingBytes } },
        { binding: bindings.structure, resource: structural.structure },
        { binding: bindings.candidates, resource: { buffer: this.brickCandidateBuffer } },
        { binding: bindings.rasterPublication, resource: { buffer: this.brickRasterPublicationBuffer! } },
      ],
    });
    this.brickDrawBindGroup = this.device.createBindGroup({
      label: "Sparse voxel brick instance draw binding",
      layout: this.brickDrawLayout,
      entries: [
        { binding: SVO_BRICK_RASTER_CONTRACT.instanceDrawBinding, resource: { buffer: this.brickInstanceBuffer, offset: this.brickInstanceOffsetBytes } },
      ],
    });
    this.brickCoverageBindGroup = this.device.createBindGroup({
      label: "Sparse voxel conservative brick coverage binding",
      layout: this.brickCoverageLayout,
      entries: [
        { binding: SVO_BRICK_RASTER_CONTRACT.instanceDrawBinding, resource: { buffer: this.brickInstanceBuffer, offset: this.brickInstanceOffsetBytes } },
        { binding: SVO_BRICK_RASTER_CONTRACT.coverageCountBinding, resource: { buffer: this.brickCoverageCountBuffer } },
        { binding: SVO_BRICK_RASTER_CONTRACT.coverageCandidateBinding, resource: { buffer: this.brickCoverageCandidateBuffer } },
      ],
    });
    this.brickCoverageResolveBindGroup = this.device.createBindGroup({
      label: "Sparse voxel conservative brick resolve binding",
      layout: this.brickCoverageResolveLayout,
      entries: [
        { binding: SVO_BRICK_RASTER_CONTRACT.instanceDrawBinding, resource: { buffer: this.brickInstanceBuffer, offset: this.brickInstanceOffsetBytes } },
        { binding: SVO_BRICK_RASTER_CONTRACT.coverageCountBinding, resource: { buffer: this.brickCoverageCountBuffer } },
        { binding: SVO_BRICK_RASTER_CONTRACT.coverageCandidateBinding, resource: { buffer: this.brickCoverageCandidateBuffer } },
        { binding: SVO_BRICK_RASTER_CONTRACT.lodKeyBinding, resource: this.splitLodKeyView },
      ],
    });
    this.scenePrimitiveCoverageBindGroup = this.device.createBindGroup({
      label: "Sparse voxel scene-primitive occlusion coverage binding",
      layout: this.scenePrimitiveCoverageLayout,
      entries: [
        { binding: SVO_BRICK_RASTER_CONTRACT.instanceDrawBinding, resource: { buffer: this.brickInstanceBuffer, offset: this.brickInstanceOffsetBytes } },
        { binding: SVO_BRICK_RASTER_CONTRACT.coverageCountBinding, resource: { buffer: this.brickCoverageCountBuffer } },
        { binding: SVO_BRICK_RASTER_CONTRACT.coverageCandidateBinding, resource: { buffer: this.brickCoverageCandidateBuffer } },
        { binding: SVO_BRICK_RASTER_CONTRACT.primaryGeometryBinding, resource: this.splitGeometryView! },
        { binding: SVO_BRICK_RASTER_CONTRACT.primaryIdentityBinding, resource: this.splitOpaqueIdentityView! },
      ],
    });
    if (this.bandComputeLayout && this.bandReadLayout && this.bandStateBuffer && this.bandParamsBuffer
      && this.coverageAuditBuffer && (this.screenSpaceTerminationPixels === 0 || this.scenePrimitiveComputeQueue)) {
      const band = SVO_SCENE_PRIMITIVE_BAND_CONTRACT.bindings;
      this.bandComputeBindGroup = this.device.createBindGroup({
        label: "Sparse voxel near-field band selection binding",
        layout: this.bandComputeLayout,
        entries: [
          { binding: band.uniforms, resource: { buffer: this.uniformBuffer } },
          // Mapping plus metadata: the projected voxel size needs the lattice's
          // cell size, and the record loop needs the published record count.
          { binding: band.params, resource: { buffer: this.paramsBuffer, offset: 0, size: SVO_BRICK_RASTER_CONTRACT.mappingBindingBytes + 16 } },
          { binding: band.scene, resource: { buffer: this.sceneArenaBuffer } },
          { binding: band.state, resource: { buffer: this.bandStateBuffer } },
          { binding: band.band, resource: { buffer: this.bandParamsBuffer } },
        ],
      });
      if (this.coverageOverflowArgsLayout && this.scenePrimitiveOverflowPublicationBuffer) {
        const overflow = SVO_RASTER_COVERAGE_OVERFLOW_CONTRACT.bindings;
        this.brickOverflowArgsBindGroup = this.device.createBindGroup({
          label: "Sparse voxel brick overflow draw-args binding",
          layout: this.coverageOverflowArgsLayout,
          entries: [
            { binding: overflow.publication, resource: { buffer: this.brickSortStateBuffer, offset: this.brickSortStateOffsetBytes } },
            { binding: overflow.coverageCounts, resource: { buffer: this.brickCoverageCountBuffer } },
          ],
        });
        this.scenePrimitiveOverflowArgsBindGroup = this.device.createBindGroup({
          label: "Sparse voxel scene-primitive overflow draw-args binding",
          layout: this.coverageOverflowArgsLayout,
          entries: [
            { binding: overflow.publication, resource: { buffer: this.scenePrimitiveOverflowPublicationBuffer } },
            { binding: overflow.coverageCounts, resource: { buffer: this.brickCoverageCountBuffer } },
          ],
        });
      }
      this.bandReadBindGroup = this.device.createBindGroup({
        label: "Sparse voxel near-field band membership binding",
        layout: this.bandReadLayout,
        entries: [
          { binding: SVO_SCENE_PRIMITIVE_BAND_CONTRACT.readGroupBinding, resource: { buffer: this.bandStateBuffer } },
          { binding: SVO_SCENE_PRIMITIVE_BAND_CONTRACT.auditGroupBinding, resource: { buffer: this.coverageAuditBuffer! } },
          ...(this.screenSpaceTerminationPixels > 0
            ? [{ binding: 8, resource: { buffer: this.scenePrimitiveComputeQueue! } }]
            : []),
        ],
      });
    }
    this.brickResolveSceneBindGroup = this.device.createBindGroup({
      label: "Sparse voxel conservative brick resolve scene binding",
      layout: this.brickResolveSceneLayout,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.bodyBuffer } },
        { binding: 2, resource: structural.structure },
        { binding: 3, resource: structural.scenePayload },
        { binding: 4, resource: { buffer: this.sceneArenaBuffer } },
        { binding: 6, resource: structural.planarBoundaries.records },
        { binding: 9, resource: { buffer: this.paramsBuffer } },
        { binding: 14, resource: { buffer: this.rigidMotionUniformBuffer } },
        {binding:15,resource:this.rigidCutAtlas.view},
        { binding: 28, resource: this.surfaceTextures.view },
      ],
    });
    // The primitive arena is republished with the scene, so the probe's group is
    // rebuilt here rather than at compile time: without it there is nothing for
    // the in-brick DDA to resolve an owner tag against.
    if (this.brickProbeLayout && this.brickProbeBuffers && this.probeBuffers) {
      const probe = SVO_BRICK_RASTER_PROBE_CONTRACT.bindings;
      this.brickProbeBindGroup = this.device.createBindGroup({
        label: "Sparse voxel raster-primary probe binding",
        layout: this.brickProbeLayout,
        entries: [
          { binding: probe.uniforms, resource: { buffer: this.uniformBuffer } },
          // The whole parameter block. The DDA needs the primitive base owner and
          // count immediately after the mapping prefix, and the payload lane bases
          // at its far end; the span between is reserved in the probe's struct.
          { binding: probe.params, resource: { buffer: this.paramsBuffer, offset: 0, size: SVO_DRY_SCENE_PARAMS_LAYOUT.sizeBytes } },
          // One request buffer shared with the ray probe, so the two cannot
          // answer different pixels for the same frame.
          { binding: probe.request, resource: { buffer: this.probeBuffers.request } },
          { binding: probe.structure, resource: structural.structure },
          { binding: probe.scenePayload, resource: structural.scenePayload },
          { binding: probe.scene, resource: { buffer: this.sceneArenaBuffer } },
          { binding: probe.rasterPublication, resource: { buffer: this.brickRasterPublicationBuffer! } },
          { binding: probe.coverageCounts, resource: { buffer: this.brickCoverageCountBuffer! } },
          { binding: probe.coverageCandidates, resource: { buffer: this.brickCoverageCandidateBuffer! } },
          { binding: probe.records, resource: this.brickProbeBuffers.recordsView },
        ],
      });
    }
  }

  /**
   * Raster-assisted primary visibility.
   *
   * Background and terrain come first as one full-screen pass — it owns the
   * G-buffer clear and the exact miss encoding — and the brick instances are
   * then rasterized over it with the ordinary reversed-Z depth test. Because
   * octree leaves partition space, a ray meets each brick proxy over one
   * interval and those intervals are totally ordered, so the depth test alone
   * resolves visibility exactly regardless of submission order.
   */
  /**
   * The four depth-tested primary planes every raster-primary pass writes.
   *
   * `identityStore` lets a pass that no later pass loads keep the packed
   * surface and identity media in tile memory: see `setIdentityPlanesInspected`.
   */
  private rasterPrimaryAttachments(
    gBufferViews: SparseVoxelGBufferViews, loadOp: GPULoadOp, identityStore: GPUStoreOp = "store",
  ): GPURenderPassColorAttachment[] {
    return [
      { view: gBufferViews.packedSurface, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp, storeOp: identityStore },
      { view: gBufferViews.identityMedia, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp, storeOp: identityStore },
      { view: this.splitGeometryView!, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp, storeOp: "store" },
      { view: this.splitOpaqueIdentityView!, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp, storeOp: "store" },
    ];
  }

  /**
   * The band's authored controls, mirrored into their own tiny uniform.
   *
   * Deliberately not folded into `SVO_DRY_SCENE_PARAMS_LAYOUT`: that uniform is
   * exactly full at 576 bytes and two live tests pin its shape word for word,
   * and the band's consumer is a standalone compute module that binds nothing
   * else of it anyway.
   */
  /**
   * The instance count the authored-SDF overflow arm draws when it draws at all.
   *
   * Word one, because that is where the brick arm's scan publishes its own
   * culled count and one publisher module serves both.
   */
  /**
   * Publish the overflow pass's draw args between an arm's resolve and its
   * overflow draw. One workgroup, one lane, four words.
   */
  private encodeCoverageOverflowArgs(
    encoder: GPUCommandEncoder, bindGroup: GPUBindGroup | undefined, label: string,
  ): void {
    if (!this.coverageOverflowArgsPipeline || !bindGroup || !this.coverageOverflowIndirectBuffer) return;
    const pass = encoder.beginComputePass({ label });
    pass.setPipeline(this.coverageOverflowArgsPipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(1);
    pass.end();
    // Sixteen bytes out to a buffer whose only usage is INDIRECT. The overflow
    // pass binds the count buffer as writable storage — it reads its own pixel's
    // count — and a buffer may not be both writable storage and the indirect
    // source within one render pass's usage scope.
    encoder.copyBufferToBuffer(this.brickCoverageCountBuffer!,
      svoRasterCoverageOverflowDrawArgsOffsetBytes(this.brickCoverageWidth, this.brickCoverageHeight),
      this.coverageOverflowIndirectBuffer, 0, SVO_DRAW_INDIRECT_ARGS_BYTES);
  }

  private writeScenePrimitiveOverflowPublication(): void {
    if (!this.scenePrimitiveOverflowPublicationBuffer) return;
    const words = new Uint32Array(8);
    words[SVO_RASTER_COVERAGE_OVERFLOW_CONTRACT.publicationInstanceCountWord] = this.primitiveCount;
    this.device.queue.writeBuffer(this.scenePrimitiveOverflowPublicationBuffer, 0, words);
  }

  private writeBandParams(): void {
    if (!this.bandParamsBuffer) return;
    const tuning = this.renderTuning;
    this.device.queue.writeBuffer(this.bandParamsBuffer, 0, packSvoScenePrimitiveBandParams({
      enterPixels: tuning.nearFieldBandPixels,
      exitPixels: tuning.nearFieldBandPixels * tuning.nearFieldBandHysteresis,
      budgetRecords: tuning.nearFieldBandBudget,
    }));
    // With the band disabled every authored record is a member. Publish that
    // fail-open state once when tuning changes, then omit the per-frame
    // classify/resolve pair entirely. The record words deliberately survive
    // frame clears because positive thresholds use them as hysteresis state.
    if (tuning.nearFieldBandPixels === 0 && this.bandStateBuffer) {
      const membership = new Uint32Array(SVO_SCENE_PRIMITIVE_BAND_CONTRACT.maximumRecords);
      membership.fill(SVO_SCENE_PRIMITIVE_BAND_CONTRACT.memberBit);
      const recordOffsetBytes = (SVO_SCENE_PRIMITIVE_BAND_CONTRACT.headerWords
        + SVO_SCENE_PRIMITIVE_BAND_CONTRACT.buckets) * Uint32Array.BYTES_PER_ELEMENT;
      this.device.queue.writeBuffer(this.bandStateBuffer, recordOffsetBytes, membership);
    }
  }

  /** Whether the authored threshold currently removes any record from the analytic set. */
  get nearFieldBandActive(): boolean {
    return this.rasterPrimary && this.renderTuning.nearFieldBandPixels > 0
      && Boolean(this.bandClassifyPipeline && this.bandResolvePipeline && this.bandComputeBindGroup);
  }

  /**
   * Copies the band's header — cutoff bucket, candidates, admitted, highest
   * occupied bucket — for a lane that needs to report the band's actual size.
   *
   * The band never changes what a pixel is allowed to be, only which pass
   * resolves it, so its size is invisible in the image and this is the only way
   * to see it move.
   */
  copyScenePrimitiveBandHeader(encoder: GPUCommandEncoder, target: GPUBuffer): boolean {
    const bytes = SVO_SCENE_PRIMITIVE_BAND_CONTRACT.headerWords * Uint32Array.BYTES_PER_ELEMENT;
    if (!this.bandStateBuffer || target.size < bytes) return false;
    encoder.copyBufferToBuffer(this.bandStateBuffer, 0, target, 0, bytes);
    return true;
  }

  /**
   * Authored SDF records, on the brick raster's coverage/resolve/overflow shape.
   *
   * The historical direct arm survives here for two reasons and no others: it is
   * the overflow fallback, and it is the control the coverage arm is measured
   * against (`rasterPrimaryDirect`, and the `scenePrimitiveHsrProbe` experiment
   * that drops its frag_depth to bracket what conservative depth would be worth
   * if WGSL had it).
   */
  private encodeScenePrimitivePrimary(
    encoder: GPUCommandEncoder,
    gBufferViews: SparseVoxelGBufferViews,
    usePrepass: boolean,
    splitGroup: number,
    tracePhase?: RenderFrameSeam<"svo">,
  ): void {
    const tieredComputeActive = this.screenSpaceTerminationPixels > 0
      && this.targetWidth * this.targetHeight >= SVO_SCENE_PRIMITIVE_COMPUTE_MINIMUM_PIXELS;
    const coverageReady = Boolean(this.scenePrimitiveCoveragePipeline
      && this.scenePrimitiveCoverageResolvePipeline && this.scenePrimitiveCoverageOverflowPipeline
      && (this.screenSpaceTerminationPixels === 0
        || (this.scenePrimitiveLodResolvePipeline && this.scenePrimitiveCoverageBindGroup
          && this.scenePrimitiveComputeArgsPipeline && this.scenePrimitiveComputeResolvePipeline
          && this.scenePrimitiveDepthBridgePipeline && this.scenePrimitiveComputeQueue
          && this.scenePrimitiveComputeIndirect
          && this.scenePrimitiveComputeOutputBindGroup && this.scenePrimitiveDepthBridgeBindGroup))
      && this.brickResolveSceneBindGroup && this.brickCoverageBindGroup
      && this.brickCoverageCountBuffer && this.splitLodKeyView
      // The band's membership word is what the coverage vertex stage reads, so
      // an unbuilt band is a reason to fall back to the exact direct pass rather
      // than to draw a set nothing decided.
      && this.bandReadBindGroup && this.bandComputeBindGroup
      && this.bandClassifyPipeline && this.bandResolvePipeline);
    // Sixteen bits of the candidate key address the record. Past that the key
    // would alias one record onto another, so the arm degrades to the exact
    // direct pass rather than drawing the wrong surface.
    const addressable = this.primitiveCount <= SVO_SCENE_PRIMITIVE_COVERAGE_MAXIMUM_RECORDS;
    if (!addressable && !this.scenePrimitiveCoverageCapacityReported) {
      this.scenePrimitiveCoverageCapacityReported = true;
      console.warn(`Sparse voxel scene-primitive coverage disabled: ${this.primitiveCount} records exceed the `
        + `${SVO_SCENE_PRIMITIVE_COVERAGE_MAXIMUM_RECORDS}-record candidate key; the direct pass is drawing instead`);
    }
    if (this.scenePrimitiveDirect || !coverageReady || !addressable) {
      const exactScene = encoder.beginRenderPass({
        label: "Sparse voxel exact live-scene primitive visibility",
        colorAttachments: this.rasterPrimaryAttachments(gBufferViews, "load"),
        depthStencilAttachment: {
          view: gBufferViews.hardwareDepth,
          depthLoadOp: "load",
          depthStoreOp: "store",
        },
      });
      exactScene.setPipeline(this.scenePrimitiveRasterPipeline!);
      exactScene.setBindGroup(0, this.bindGroup);
      exactScene.draw(SVO_SCENE_PRIMITIVE_RASTER_CONTRACT.verticesPerProxy, this.primitiveCount);
      exactScene.end();
      tracePhase?.("scene-primitive-visibility");
      return;
    }
    if (this.primitiveCount < 1) return;
    // The near-field band, before anything is drawn from it. Two dispatches over
    // records — 79 workgroups at the acceptance scene's 5 039 — decide which
    // records the two proxy passes below will even emit vertices for.
    //
    // The counters are cleared rather than accumulated, but the per-record state
    // words are not: last frame's membership is this frame's hysteresis input,
    // which is the whole reason the buffer outlives the frame.
    const bandBindGroup = this.bandReadBindGroup;
    if (this.nearFieldBandActive && this.bandClassifyPipeline && this.bandResolvePipeline
      && this.bandComputeBindGroup && bandBindGroup) {
      encoder.clearBuffer(this.bandStateBuffer!, 0, SVO_SCENE_PRIMITIVE_BAND_COUNTER_BYTES);
      const band = encoder.beginComputePass({ label: "Sparse voxel near-field analytic band selection" });
      band.setBindGroup(0, this.bandComputeBindGroup);
      band.setPipeline(this.bandClassifyPipeline);
      band.dispatchWorkgroups(Math.ceil(
        Math.min(this.primitiveCount, SVO_SCENE_PRIMITIVE_BAND_CONTRACT.maximumRecords)
        / SVO_SCENE_PRIMITIVE_BAND_CONTRACT.workgroupSize));
      // One workgroup: the histogram is 256 words and the budget is a scan over
      // it, so the resolve is a single group that then marks every record.
      band.setPipeline(this.bandResolvePipeline);
      band.dispatchWorkgroups(1);
      band.end();
      tracePhase?.("near-field-band");
    }
    // The brick arm is finished with the arena — its overflow pass has already
    // read the counters — so both coverage passes share one allocation.
    // Pixel range and the overflow flag, not the draw-args block: the publisher
    // below rewrites the args every frame, and clearing them here would only
    // hand the overflow pass a zero vertex count if the publisher ever failed.
    encoder.clearBuffer(this.brickCoverageCountBuffer!, 0,
      svoRasterCoverageCountAllocationBytes(this.brickCoverageWidth, this.brickCoverageHeight)
      - SVO_RASTER_COVERAGE_OVERFLOW_CONTRACT.drawArgsWord * Uint32Array.BYTES_PER_ELEMENT);
    encoder.clearBuffer(this.coverageAuditBuffer!);
    if (tieredComputeActive) {
      // Reset only the four-word queue header. Pixel storage is count-delimited.
      encoder.clearBuffer(this.scenePrimitiveComputeQueue!, 0, 4 * Uint32Array.BYTES_PER_ELEMENT);
      // The exact kernel writes only queued pixels, so clear last frame's depth
      // before the full-screen depth-only bridge samples this scratch plane.
      const clearTieredDepth = encoder.beginRenderPass({
        label: "Sparse voxel tiered scene-primitive depth clear",
        colorAttachments: [{
          view: this.scenePrimitiveComputeDepthView!,
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: "clear",
          storeOp: "store",
        }],
      });
      clearTieredDepth.end();
    }
    this.pollCoverageAudit();
    const coverage = encoder.beginRenderPass({
      label: "Sparse voxel conservative live-scene primitive coverage",
      colorAttachments: [{
        view: this.splitLodKeyView!, clearValue: { r: 0, g: 0, b: 0, a: 0 },
        loadOp: "clear", storeOp: this.screenSpaceTerminationPixels > 0 ? "store" : "discard",
      }],
      ...(this.screenSpaceTerminationPixels > 0 ? { depthStencilAttachment: {
        view: this.splitLodDepthView!,
        depthClearValue: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthClearValue,
        depthLoadOp: "clear" as const,
        depthStoreOp: "store" as const,
      } } : {}),
    });
    coverage.setPipeline(this.scenePrimitiveCoveragePipeline!);
    coverage.setBindGroup(0, this.brickResolveSceneBindGroup!);
    if (usePrepass) coverage.setBindGroup(1, this.conePrepassBindGroup!);
    coverage.setBindGroup(splitGroup, this.screenSpaceTerminationPixels > 0
      ? this.scenePrimitiveCoverageBindGroup! : this.brickCoverageBindGroup!);
    coverage.setBindGroup(splitGroup + 1, bandBindGroup!);
    coverage.draw(SVO_SCENE_PRIMITIVE_RASTER_CONTRACT.verticesPerProxy, this.primitiveCount);
    coverage.end();

    if (this.screenSpaceTerminationPixels > 0) {
      const lod = encoder.beginRenderPass({
        label: "Sparse voxel resident-record LOD resolve",
        colorAttachments: this.rasterPrimaryAttachments(gBufferViews, "load"),
        depthStencilAttachment: { view: gBufferViews.hardwareDepth, depthLoadOp: "load", depthStoreOp: "store" },
      });
      lod.setPipeline(this.scenePrimitiveLodResolvePipeline!);
      lod.setBindGroup(0, this.brickResolveSceneBindGroup!);
      if (usePrepass) lod.setBindGroup(1, this.conePrepassBindGroup!);
      lod.setBindGroup(splitGroup, this.brickCoverageResolveBindGroup!);
      lod.setBindGroup(splitGroup + 1, bandBindGroup!);
      lod.draw(3);
      lod.end();
    }

    if (tieredComputeActive) {
      const args = encoder.beginComputePass({ label: "Sparse voxel tiered scene-primitive dispatch args" });
      args.setPipeline(this.scenePrimitiveComputeArgsPipeline!);
      args.setBindGroup(0, this.brickResolveSceneBindGroup!);
      if (usePrepass) args.setBindGroup(1, this.conePrepassBindGroup!);
      args.setBindGroup(splitGroup, this.brickCoverageBindGroup!);
      args.setBindGroup(splitGroup + 1, this.scenePrimitiveComputeOutputBindGroup!);
      args.dispatchWorkgroups(1);
      args.end();
      encoder.copyBufferToBuffer(this.scenePrimitiveComputeQueue!, 0,
        this.scenePrimitiveComputeIndirect!, 0, 3 * Uint32Array.BYTES_PER_ELEMENT);
      const resolve = encoder.beginComputePass({ label: "Sparse voxel tiered scene-primitive compute resolve" });
      resolve.setPipeline(this.scenePrimitiveComputeResolvePipeline!);
      resolve.setBindGroup(0, this.brickResolveSceneBindGroup!);
      if (usePrepass) resolve.setBindGroup(1, this.conePrepassBindGroup!);
      resolve.setBindGroup(splitGroup, this.brickCoverageBindGroup!);
      resolve.setBindGroup(splitGroup + 1, this.scenePrimitiveComputeOutputBindGroup!);
      resolve.dispatchWorkgroupsIndirect(this.scenePrimitiveComputeIndirect!, 0);
      resolve.end();
      const depthBridge = encoder.beginRenderPass({
        label: "Sparse voxel tiered scene-primitive depth bridge",
        colorAttachments: [],
        depthStencilAttachment: { view: gBufferViews.hardwareDepth, depthLoadOp: "load", depthStoreOp: "store" },
      });
      depthBridge.setPipeline(this.scenePrimitiveDepthBridgePipeline!);
      depthBridge.setBindGroup(0, this.scenePrimitiveDepthBridgeBindGroup!);
      depthBridge.draw(3);
      depthBridge.end();
    } else {
      const resolve = encoder.beginRenderPass({
        label: "Sparse voxel conservative live-scene primitive resolve",
        colorAttachments: this.rasterPrimaryAttachments(gBufferViews, "load"),
        depthStencilAttachment: { view: gBufferViews.hardwareDepth, depthLoadOp: "load", depthStoreOp: "store" },
      });
      resolve.setPipeline(this.scenePrimitiveCoverageResolvePipeline!);
      resolve.setBindGroup(0, this.brickResolveSceneBindGroup!);
      if (usePrepass) resolve.setBindGroup(1, this.conePrepassBindGroup!);
      resolve.setBindGroup(splitGroup, this.brickCoverageBindGroup!);
      resolve.setBindGroup(splitGroup + 1, bandBindGroup!);
      resolve.draw(3);
      resolve.end();
    }
    if (this.screenSpaceTerminationPixels === 0) {
      this.encodeCoverageOverflowArgs(encoder, this.scenePrimitiveOverflowArgsBindGroup,
        "Sparse voxel scene-primitive overflow draw args");

      const overflow = encoder.beginRenderPass({
        label: "Sparse voxel conservative live-scene primitive overflow",
        colorAttachments: this.rasterPrimaryAttachments(gBufferViews, "load"),
        depthStencilAttachment: {
          view: gBufferViews.hardwareDepth,
          depthLoadOp: "load",
          depthStoreOp: "store",
        },
      });
      overflow.setPipeline(this.scenePrimitiveCoverageOverflowPipeline!);
      overflow.setBindGroup(0, this.brickResolveSceneBindGroup!);
      if (usePrepass) overflow.setBindGroup(1, this.conePrepassBindGroup!);
      overflow.setBindGroup(splitGroup, this.brickCoverageBindGroup!);
      overflow.setBindGroup(splitGroup + 1, bandBindGroup!);
      overflow.drawIndirect(this.coverageOverflowIndirectBuffer!, 0);
      overflow.end();
    }
    // One sampled snapshot a second, staged for the *next* encode to read: by
    // then the caller has submitted this frame, so the map resolves against real
    // numbers rather than an unsubmitted copy.
    this.coverageAuditFrame += 1;
    if (this.coverageAuditFrame % SVO_SCENE_PRIMITIVE_COVERAGE_AUDIT_PERIOD_FRAMES === 0) {
      this.coverageAuditReadback?.encode(encoder, (encoder, staging) =>
        encoder.copyBufferToBuffer(this.coverageAuditBuffer!, 0, staging, 0, SVO_SCENE_PRIMITIVE_COVERAGE_AUDIT_BYTES));
    }
    tracePhase?.("scene-primitive-visibility");
  }

  /**
   * The arena-pressure tripwire.
   *
   * W1 gated at "overflow rate < 1 % of covered pixels" and measured 0.0 % at
   * the hero's 501 records. It is still 0 % at 5 039 — but the busiest pixel is
   * 37 of 40 at 8x, so a wider viewport or a closer camera crosses it, and the
   * degrade is a second full re-march of every covering proxy on those pixels.
   * Capacity remaining a performance parameter is the guarantee; nothing was
   * reporting when the performance stopped being good.
   *
   * The rate is estimated from the sampled counters rather than from the exact
   * tail word, because covered pixels are only counted on the sample and mixing
   * an exact numerator with a sampled denominator would inflate it by the
   * stride. `copyCoverageOverflowCount` exposes the exact number beside it.
   */
  private pollCoverageAudit(): void {
    void this.coverageAuditReadback?.read(bytes => readSvoScenePrimitiveCoverageAudit(new Uint32Array(bytes))).then(audit => {
      if (!audit) return;
      this.lastCoverageAudit = audit;
      const status = svoRasterCoverageOverflowStatus({
        coveredPixels: audit.coveredPixels,
        overflowPixels: audit.overflowedPixels,
        candidatesPerPixel: SVO_SCENE_PRIMITIVE_RASTER_CONTRACT.coverageCandidatesPerPixel,
        arm: "Sparse voxel scene-primitive",
      });
      if (status.state !== "over-budget") {
        this.coverageOverflowReported = false;
        return;
      }
      if (this.coverageOverflowReported) return;
      this.coverageOverflowReported = true;
      console.warn(`${status.message} (mean ${audit.meanCandidates.toFixed(1)} candidates, `
        + `max ${audit.maximumCandidates}, 1-in-${audit.samplingStride} pixel sample of `
        + `${this.primitiveCount} records)`);
    }, () => {});
  }

  /**
   * Exact count of pixels whose candidate list exceeded capacity last frame.
   *
   * One word rather than a width-by-height scan, which is what makes the rate
   * cheap enough to report every frame. It is also the word the overflow pass's
   * indirect instance count is derived from, so a non-zero reading is exactly
   * the condition under which that pass draws at all.
   */
  copyCoverageOverflowCount(encoder: GPUCommandEncoder, target: GPUBuffer): boolean {
    if (!this.brickCoverageCountBuffer || !this.brickCoverageWidth || !this.brickCoverageHeight) return false;
    if (target.size < Uint32Array.BYTES_PER_ELEMENT) return false;
    const offset = svoBrickRasterCoverageCountBytes(this.brickCoverageWidth, this.brickCoverageHeight)
      + SVO_RASTER_COVERAGE_OVERFLOW_CONTRACT.overflowPixelWord * Uint32Array.BYTES_PER_ELEMENT;
    encoder.copyBufferToBuffer(this.brickCoverageCountBuffer, offset, target, 0, Uint32Array.BYTES_PER_ELEMENT);
    return true;
  }

  /** The brick cull's published sort state: draw args, candidate, culled, empty, resident. */
  copyBrickSortState(encoder: GPUCommandEncoder, target: GPUBuffer): boolean {
    if (!this.brickSortStateBuffer) return false;
    const bytes = SVO_BRICK_RASTER_CONTRACT.sortStateHeaderWords * Uint32Array.BYTES_PER_ELEMENT;
    if (target.size < bytes) return false;
    encoder.copyBufferToBuffer(this.brickSortStateBuffer, this.brickSortStateOffsetBytes, target, 0, bytes);
    return true;
  }

  /** The most recent sampled arena-pressure reading, if one has completed. */
  lastCoverageAudit?: SvoScenePrimitiveCoverageAudit;

  /** Copies the sampled arena-pressure counters for an offline lane. */
  copyScenePrimitiveCoverageAudit(encoder: GPUCommandEncoder, target: GPUBuffer): boolean {
    if (!this.coverageAuditBuffer || target.size < SVO_SCENE_PRIMITIVE_COVERAGE_AUDIT_BYTES) return false;
    encoder.copyBufferToBuffer(this.coverageAuditBuffer, 0, target, 0, SVO_SCENE_PRIMITIVE_COVERAGE_AUDIT_BYTES);
    return true;
  }

  private encodeRasterPrimary(
    encoder: GPUCommandEncoder,
    gBufferViews: SparseVoxelGBufferViews,
    usePrepass: boolean,
    splitGroup: number,
    tracePhase?: RenderFrameSeam<"svo">,
  ): void {
    if (this.experiments.surfaceMesh) {
      this.encodeSurfaceMesh(encoder, gBufferViews, usePrepass, splitGroup, tracePhase);
      return;
    }
    // Word zero is the constant indirect vertex count; everything after it is
    // per-frame state.
    encoder.clearBuffer(this.brickSortStateBuffer!, this.brickSortStateOffsetBytes + Uint32Array.BYTES_PER_ELEMENT,
      svoBrickRasterSortStateBytes() - Uint32Array.BYTES_PER_ELEMENT);
    const cull = encoder.beginComputePass({ label: "Sparse voxel brick instance cull" });
    cull.setBindGroup(0, this.brickCullBindGroup!);
    cull.setPipeline(this.brickEmitPipeline!);
    cull.dispatchWorkgroups(Math.ceil(this.brickLeafCapacity / SVO_BRICK_RASTER_CONTRACT.emitWorkgroupSize));
    cull.setPipeline(this.brickScanPipeline!);
    cull.dispatchWorkgroups(1);
    cull.setPipeline(this.brickScatterPipeline!);
    cull.dispatchWorkgroups(Math.ceil(this.brickLeafCapacity / SVO_BRICK_RASTER_CONTRACT.scatterWorkgroupSize));
    cull.end();
    tracePhase?.("brick-cull");

    const attachments = (loadOp: GPULoadOp): GPURenderPassColorAttachment[] =>
      this.rasterPrimaryAttachments(gBufferViews, loadOp);
    if (!this.rasterPrimaryDirect) {
      // Coverage is conservative and cheap: clear only counters, append the
      // sorted instance index for each proxy/pixel overlap, and stop before any
      // payload trace. Discard here only suppresses the overflow-mask colour
      // write; it follows the candidate append and precedes all expensive work.
      encoder.clearBuffer(this.brickCoverageCountBuffer!, 0,
        svoRasterCoverageCountAllocationBytes(this.brickCoverageWidth, this.brickCoverageHeight)
        - SVO_RASTER_COVERAGE_OVERFLOW_CONTRACT.drawArgsWord * Uint32Array.BYTES_PER_ELEMENT);
      const coverage = encoder.beginRenderPass({
        label: "Sparse voxel primary conservative brick coverage",
        colorAttachments: [{
          view: this.splitLodKeyView!, clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: "clear", storeOp: this.screenSpaceTerminationPixels > 0 ? "store" : "discard",
        }],
        ...(this.screenSpaceTerminationPixels > 0 ? { depthStencilAttachment: {
          view: this.splitLodDepthView!,
          depthClearValue: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthClearValue,
          depthLoadOp: "clear" as const,
          depthStoreOp: "store" as const,
        } } : {}),
      });
      coverage.setPipeline(this.brickCoveragePipeline!);
      coverage.setBindGroup(0, this.brickResolveSceneBindGroup!);
      if (usePrepass) coverage.setBindGroup(1, this.conePrepassBindGroup!);
      coverage.setBindGroup(splitGroup, this.brickCoverageBindGroup!);
      coverage.drawIndirect(this.brickSortStateBuffer!, this.brickSortStateOffsetBytes);
      coverage.end();

      if (this.screenSpaceTerminationPixels > 0) {
        // Establish the plane with the small terrain/sky entry point first.
        // The next two draws load it and only touch their own classified pixels;
        // in particular, the exact marcher is unreachable from the far LOD arm.
        const background = encoder.beginRenderPass({
          label: "Sparse voxel primary background and terrain",
          colorAttachments: attachments("clear"),
          depthStencilAttachment: {
            view: gBufferViews.hardwareDepth,
            depthClearValue: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthClearValue,
            depthLoadOp: "clear",
            depthStoreOp: "store",
          },
        });
        background.setPipeline(this.brickBackgroundPipeline!);
        background.setBindGroup(0, this.bindGroup);
        if (usePrepass) background.setBindGroup(1, this.conePrepassBindGroup!);
        background.draw(3);
        background.end();

        const lod = encoder.beginRenderPass({
          label: "Sparse voxel primary resident-cell LOD resolve",
          colorAttachments: attachments("load"),
          depthStencilAttachment: { view: gBufferViews.hardwareDepth, depthLoadOp: "load", depthStoreOp: "store" },
        });
        lod.setPipeline(this.brickLodResolvePipeline!);
        lod.setBindGroup(0, this.brickResolveSceneBindGroup!);
        if (usePrepass) lod.setBindGroup(1, this.conePrepassBindGroup!);
        lod.setBindGroup(splitGroup, this.brickCoverageResolveBindGroup!);
        lod.draw(3);
        lod.end();

        const exact = encoder.beginRenderPass({
          label: "Sparse voxel primary exact-only coverage resolve",
          colorAttachments: attachments("load"),
          depthStencilAttachment: { view: gBufferViews.hardwareDepth, depthLoadOp: "load", depthStoreOp: "store" },
        });
        exact.setPipeline(this.brickExactResolvePipeline!);
        exact.setBindGroup(0, this.brickResolveSceneBindGroup!);
        if (usePrepass) exact.setBindGroup(1, this.conePrepassBindGroup!);
        exact.setBindGroup(splitGroup, this.brickCoverageBindGroup!);
        exact.draw(3);
        exact.end();
      } else {
        // Threshold-zero reference: one exact fragment per pixel resolves
        // front-to-back candidates and publishes the scene-primitive seed.
        const resolve = encoder.beginRenderPass({
          label: "Sparse voxel primary conservative coverage resolve",
          colorAttachments: attachments("clear"),
          depthStencilAttachment: {
            view: gBufferViews.hardwareDepth,
            depthClearValue: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthClearValue,
            depthLoadOp: "clear",
            depthStoreOp: "store",
          },
        });
        resolve.setPipeline(this.brickCoverageResolvePipeline!);
        resolve.setBindGroup(0, this.brickResolveSceneBindGroup!);
        if (usePrepass) resolve.setBindGroup(1, this.conePrepassBindGroup!);
        resolve.setBindGroup(splitGroup, this.brickCoverageResolveBindGroup!);
        resolve.draw(3);
        resolve.end();
      }
      this.encodeCoverageOverflowArgs(encoder, this.brickOverflowArgsBindGroup,
        "Sparse voxel brick overflow draw args");

      // Capacity never changes the image. Only pixels whose conservative list
      // overflowed re-run the historical direct brick fragment in this
      // isolated pipeline; garden's 24-entry arena exceeds the measured max=18.
      // The draw is overflow-driven: with no overflowing pixel the published
      // instance count is zero and the pass rasterizes nothing.
      const overflow = encoder.beginRenderPass({
        label: "Sparse voxel primary conservative coverage overflow",
        colorAttachments: attachments("load"),
        depthStencilAttachment: {
          view: gBufferViews.hardwareDepth,
          depthLoadOp: "load",
          depthStoreOp: "store",
        },
      });
      overflow.setPipeline(this.brickCoverageOverflowPipeline!);
      overflow.setBindGroup(0, this.brickResolveSceneBindGroup!);
      if (usePrepass) overflow.setBindGroup(1, this.conePrepassBindGroup!);
      overflow.setBindGroup(splitGroup, this.brickCoverageBindGroup!);
      overflow.drawIndirect(this.coverageOverflowIndirectBuffer!, 0);
      overflow.end();
      // Consume the selected pixel's candidate list before the authored-scene
      // coverage pass reuses this arena. This turns the common diagnostic path
      // from O(all visible bricks) into O(overlap at one pixel), bounded by 24.
      this.encodeBrickRasterProbe(encoder);
      return;
    }
    // Terrain and bricks stay in separate render passes even though they share
    // every attachment, which looks like a wasted tile flush of the 48-byte
    // G-buffer and is not: merging them measured ~4 ms/frame slower at
    // 1500x1500. Apple's tiler overlaps one pass's fragment work with the next
    // pass's binning, and a single pass serialises the full-screen terrain
    // triangle against the indirect brick draw instead.
    const background = encoder.beginRenderPass({
      label: "Sparse voxel primary background and terrain",
      colorAttachments: attachments("clear"),
      depthStencilAttachment: {
        view: gBufferViews.hardwareDepth,
        depthClearValue: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthClearValue,
        depthLoadOp: "clear",
        depthStoreOp: "store",
      },
    });
    background.setPipeline(this.brickBackgroundPipeline!);
    background.setBindGroup(0, this.bindGroup);
    if (usePrepass) background.setBindGroup(1, this.conePrepassBindGroup!);
    background.draw(3);
    background.end();

    const bricks = encoder.beginRenderPass({
      label: "Sparse voxel primary brick raster",
      colorAttachments: attachments("load"),
      depthStencilAttachment: { view: gBufferViews.hardwareDepth, depthLoadOp: "load", depthStoreOp: "store" },
    });
    bricks.setPipeline(this.brickRasterPipeline!);
    bricks.setBindGroup(0, this.bindGroup);
    if (usePrepass) bricks.setBindGroup(1, this.conePrepassBindGroup!);
    bricks.setBindGroup(splitGroup, this.brickDrawBindGroup!);
    bricks.drawIndirect(this.brickSortStateBuffer!, this.brickSortStateOffsetBytes);
    bricks.end();
    // The direct experiment has no candidate arena to reuse; its probe retains
    // the global scan, but still runs beside the primary whose list it reads.
    this.encodeBrickRasterProbe(encoder);
    // The caller closes "svo-primary" straight after this returns, so the brick
    // raster lands under the same phase id the traced primary reports.
  }

  /**
   * `prewarmBodies` compiles the body-capable twin of the current variant
   * without asking for it: it only lands in the cache (and activates if a body
   * arrived meanwhile), so the first body dropped into a bodiless world swaps
   * a pointer instead of stalling presentation on a Metal compile.
   */
  private async ensureSplitPipelines(scale: SvoConeLightingScale, prewarmBodies = false): Promise<void> {
    if (this.shadingPath === "inline" || !this.layout || !this.vertexModule) return;
    // The variant this call is for, captured now: lighting options can flip
    // while the compile is in flight, and a bundle must only activate if it is
    // still the variant the frame wants.
    const globalIlluminationCapable = this.lightingOptions.globalIlluminationEnabled === true;
    const lattice = this.latticeVisibilityRequested(scale, globalIlluminationCapable);
    const backdropTerrain = this.backdropTerrainRequested();
    const rigidBodies = prewarmBodies || this.rigidBodiesRequested();
    const variantKey = this.splitVariantKey(scale, globalIlluminationCapable, lattice, backdropTerrain, rigidBodies);
    const variantCurrent = () => scale === this.coneScale
      && globalIlluminationCapable === (this.lightingOptions.globalIlluminationEnabled === true)
      && lattice === this.latticeVisibilityRequested(scale, globalIlluminationCapable)
      && backdropTerrain === this.backdropTerrainRequested()
      && rigidBodies === this.rigidBodiesRequested();
    const cached = this.splitPipelineBundles.get(variantKey);
    if (cached) {
      if (variantCurrent()) this.activateSplitPipelineBundle(scale, cached);
      return;
    }
    // A kernel with the hooks or body loops compiled in shades a world without
    // them exactly, so while the specialised one compiles the nearest such
    // superset presents in its place (status stays compiling).
    const superset = [[backdropTerrain, true], [true, rigidBodies], [true, true]]
      .filter(([backdrop, bodies]) => backdrop !== backdropTerrain || bodies !== rigidBodies)
      .map(([backdrop, bodies]) => this.splitPipelineBundles.get(this.splitVariantKey(scale, globalIlluminationCapable, lattice, backdrop, bodies)))
      .find((bundle) => bundle !== undefined);
    if (superset && variantCurrent()) this.activateSplitPipelineBundle(scale, superset);
    const pending = this.splitPipelineCompiles.get(variantKey);
    if (pending) {
      const bundle = await pending;
      if (variantCurrent()) this.activateSplitPipelineBundle(scale, bundle);
      return;
    }
    if (scale !== 1 && !this.conePrepassLayout) return;
    if (scale !== 1 && !this.conePrepassComputeLayout) {
      this.conePrepassComputeLayout = this.device.createBindGroupLayout({
        label: "Sparse voxel compact cone-prepass outputs",
        entries: [
          { binding: 4, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: "write-only", format: SVO_DRY_CONE_PREPASS_CONTRACT.visibilityFormat } },
          { binding: 5, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: "write-only", format: SVO_DRY_CONE_PREPASS_CONTRACT.geometryFormat } },
          { binding: 6, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: "write-only", format: SVO_DRY_CONE_PREPASS_CONTRACT.identityFormat } },
          { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
          ...(this.coneFanout ? [{ binding: 8, visibility: GPUShaderStage.COMPUTE,
            storageTexture: { access: "write-only" as const, format: SVO_CONE_FANOUT_CONTRACT.receiverFormat } }] : []),
        ],
      });
    }
    if (scale !== 1 && !this.worldGiCacheLayout) {
      this.worldGiCacheLayout = this.device.createBindGroupLayout({
        label: "Sparse voxel persistent world GI cache",
        entries: [
          { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
          { binding: 8, visibility: GPUShaderStage.COMPUTE,
            storageTexture: { access: "write-only", format: SVO_DRY_CONE_PREPASS_CONTRACT.radianceFormat } },
          { binding: 9, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        ],
      });
      this.worldGiCacheBuffer = this.device.createBuffer({
        label: "Sparse voxel persistent world GI cache entries",
        size: SVO_DRY_WORLD_GI_CACHE_CONTRACT.allocatedBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.worldGiFrameBuffer = this.device.createBuffer({
        label: "Sparse voxel persistent world GI frame prelude",
        size: SVO_DRY_WORLD_GI_CACHE_CONTRACT.frameBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
      this.worldGiCacheDirty = true;
    }
    this.splitVisibilityLayout ??= this.device.createBindGroupLayout({
      label: "Sparse voxel split visibility outputs",
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, storageTexture: { access: "write-only", format: SVO_DRY_SPLIT_GEOMETRY_FORMAT } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, storageTexture: { access: "write-only", format: SVO_DRY_SPLIT_IDENTITY_FORMAT } },
        ...(this.experiments.primaryWorkMap
          ? [{ binding: 7, visibility: GPUShaderStage.FRAGMENT,
            storageTexture: { access: "write-only" as const, format: "rgba32uint" as const } }]
          : []),
        // The entry-depth seed rides the visibility group because only the
        // visibility entry point reaches it: no lighting or compute-resolve
        // pipeline carries this layout, so no secondary ray can consult it.
        ...(this.primaryEntryPrepassEnabled
          ? [{ binding: SVO_PRIMARY_ENTRY_PREPASS_CONTRACT.seedBinding, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "uint" as const } }]
          : []),
      ],
    });
    this.splitLightingLayout ??= this.device.createBindGroupLayout({
      label: "Sparse voxel split lighting inputs",
      entries: [
        { binding: 1, visibility: GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE, texture: { sampleType: "unfilterable-float" } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE, texture: { sampleType: "uint" } },
        // The raster-primary brick LOD key, read by its resolve fragments.
        ...(this.rasterPrimary
          ? [{ binding: 6, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "uint" as const } }]
          : []),
        // Fragment-only, so the compute kernels sharing this layout keep their
        // storage-buffer budget; the key pass needs all of its own.
        ...(this.latticeCapable ? svoLatticeLookupBindGroupLayoutEntries() : []),
      ],
    });
    if (lattice) {
      this.latticeKeyLayout ??= this.device.createBindGroupLayout({
        label: "Sparse voxel lattice visibility store",
        entries: svoLatticeKeyBindGroupLayoutEntries(),
      });
    }
    if (this.rasterPrimary && this.screenSpaceTerminationPixels > 0
      && this.device.limits.maxStorageTexturesPerShaderStage >= 5) {
      this.scenePrimitiveComputeOutputLayout ??= this.device.createBindGroupLayout({
        label: "Sparse voxel tiered compute resolve outputs",
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "depth" } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: "write-only", format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.packedSurfaceFormat } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: "write-only", format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.identityMediaFormat } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: "write-only", format: SVO_DRY_SPLIT_GEOMETRY_FORMAT } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: "write-only", format: SVO_DRY_SPLIT_IDENTITY_FORMAT } },
          { binding: 5, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: "write-only", format: "r32float" } },
          { binding: SVO_SCENE_PRIMITIVE_BAND_CONTRACT.readGroupBinding, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
          { binding: SVO_SCENE_PRIMITIVE_BAND_CONTRACT.auditGroupBinding, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
          { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        ],
      });
      this.scenePrimitiveDepthBridgeLayout ??= this.device.createBindGroupLayout({
        label: "Sparse voxel tiered compute depth bridge",
        entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "unfilterable-float" } }],
      });
    }
    const voxelLightCacheEnabled = this.experiments.voxelLightCache !== false
      && this.device.limits.maxSampledTexturesPerShaderStage >= 17;
    if (voxelLightCacheEnabled && !this.voxelLightConsumerLayout) {
      this.voxelLightConsumerLayout = this.device.createBindGroupLayout({ label: "Sparse voxel directional-light cache consumer", entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE, texture: { sampleType: "uint", viewDimension: "3d" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
      ] });
      this.voxelLightDemandLayout = this.device.createBindGroupLayout({ label: "Sparse voxel directional-light cache demand", entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "uint", viewDimension: "3d" } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      ] });
      this.voxelLightPopulateLayout = this.device.createBindGroupLayout({ label: "Sparse voxel directional-light cache population", entries: [
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: "write-only", format: SVO_DRY_VOXEL_LIGHT_CACHE_CONTRACT.format, viewDimension: "3d" } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      ] });
    }
    const layout = this.layout;
    const vertexModule = this.vertexModule;
    const shaderExperimentsBase = { ...this.experiments,
      surfaceMeshSubgroups: this.experiments.surfaceMeshSubgroups !== false && this.device.features.has("subgroups"),
      ...(scale === 1 ? { halfPrecisionLighting: false } : {}),
    };
    const shaderExperimentsPruned = voxelLightCacheEnabled
      ? shaderExperimentsBase
      : { ...shaderExperimentsBase, voxelLightCache: false };
    // The variant this bundle IS: GI disabled compiles the gather out rather
    // than leaving a never-taken branch priced into every deferred pixel.
    const shaderExperimentsGi = globalIlluminationCapable
      ? shaderExperimentsPruned
      : { ...shaderExperimentsPruned, globalIlluminationAbsent: true };
    // And a world without backdrop terrain compiles the terrain hooks out:
    // dense payloads always carry the table, so gating on payload mode alone
    // priced them into every floor-only scene.
    const shaderExperimentsBackdrop = backdropTerrain
      ? shaderExperimentsGi
      : { ...shaderExperimentsGi, backdropTerrainAbsent: true };
    // And a frame without rigid bodies compiles their loops out: the body
    // count is a uniform, so the loops priced every deferred pixel's registers.
    const shaderExperimentsSpecialized = rigidBodies
      ? shaderExperimentsBackdrop
      : { ...shaderExperimentsBackdrop, rigidBodiesAbsent: true };
    // Likewise a lookup variant, not a branch: the lattice arm is priced
    // without the screen resolve and its edge-recovery rings compiled in.
    const shaderExperiments = lattice
      ? { ...shaderExperimentsSpecialized, latticeVisibility: true }
      : shaderExperimentsSpecialized;
    const compile = (async (): Promise<SvoDrySplitPipelineBundle> => {
      const [module, rasterRigidModule] = await Promise.all([
        checkedModule(this.device, `Sparse voxel dry scene split x${scale} (${this.traversalMode}, brick-${this.brickOccupancyMode})`,
          createSvoDrySceneFragmentWGSL(scale, this.traversalMode, this.brickOccupancyMode, "split", this.screenSpaceTerminationPixels, false,
            false, this.coneFanout && scale !== 1, shaderExperiments)),
        this.rasterRigidDiscovery
          ? checkedModule(this.device, `Sparse voxel dry scene raster-rigid split x${scale} (${this.traversalMode}, brick-${this.brickOccupancyMode})`,
            createSvoDrySceneFragmentWGSL(scale, this.traversalMode, this.brickOccupancyMode, "split", this.screenSpaceTerminationPixels, false,
              true, this.coneFanout && scale !== 1, shaderExperiments))
          : Promise.resolve(undefined),
      ]);
      const middleLayouts = scale === 1 ? [] : [this.conePrepassLayout!];
      const cacheConsumerLayouts = this.rasterAo ? [this.rasterAo.consumerLayout] : voxelLightCacheEnabled ? [this.voxelLightConsumerLayout!] : [];
      const visibilityLayout = this.device.createPipelineLayout({ bindGroupLayouts: [layout, ...middleLayouts, this.splitVisibilityLayout] });
      const [visibility, rasterRigidVisibility, primarySeamClosure, lighting, reconstructedLighting, skyLighting, prepassReset, prepassCoherent, prepassBoundary,
        worldGiFrame, worldGiCache, voxelLightDemand, voxelLightPopulate] = await Promise.all([
        this.device.createRenderPipelineAsync({
        label: `Sparse voxel primary visibility (${this.traversalMode}, brick-${this.brickOccupancyMode})`,
        layout: visibilityLayout,
        vertex: { module: vertexModule, entryPoint: "vertexMain" },
        fragment: { module, entryPoint: "dryVisibilityMain", targets: [
          { format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.packedSurfaceFormat },
          { format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.identityMediaFormat },
        ] },
        primitive: { topology: "triangle-list" },
        depthStencil: {
          format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat,
          depthWriteEnabled: true,
          depthCompare: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthCompare,
        },
      }), rasterRigidModule ? this.device.createRenderPipelineAsync({
        label: `Sparse voxel raster-rigid primary visibility (${this.traversalMode}, brick-${this.brickOccupancyMode})`,
        layout: visibilityLayout,
        vertex: { module: vertexModule, entryPoint: "vertexMain" },
        fragment: { module: rasterRigidModule, entryPoint: "dryVisibilityMain", targets: [
          { format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.packedSurfaceFormat },
          { format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.identityMediaFormat },
        ] },
        primitive: { topology: "triangle-list" },
        depthStencil: {
          format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat,
          depthWriteEnabled: true,
          depthCompare: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthCompare,
        },
      }) : Promise.resolve(undefined),
      this.device.createRenderPipelineAsync({
        label: `Sparse voxel primary seam closure x${scale}`,
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout, ...middleLayouts, this.splitLightingLayout, ...cacheConsumerLayouts] }),
        vertex: { module: vertexModule, entryPoint: "vertexMain" },
        fragment: { module, entryPoint: "dryPrimarySeamMain", targets: [
          { format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.packedSurfaceFormat },
          { format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.identityMediaFormat },
        ] },
        primitive: { topology: "triangle-list" },
        depthStencil: {
          format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat,
          depthWriteEnabled: true,
          depthCompare: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthCompare,
        },
      }),
      this.device.createRenderPipelineAsync({
        label: `Sparse voxel deferred dry lighting x${scale}`,
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout, ...middleLayouts, this.splitLightingLayout, ...cacheConsumerLayouts] }),
        vertex: { module: vertexModule, entryPoint: "vertexMain" },
        fragment: { module, entryPoint: "dryLightingMain", targets: [{ format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.externalRadianceDepthFormat }] },
        primitive: { topology: "triangle-list" },
        // Shade only the pixels primary visibility actually resolved to a
        // surface. The full-screen triangle sits at device depth zero, which
        // under reversed-Z is the same value a miss writes, so `less` passes
        // exactly where the depth buffer holds a surface. Nothing here writes
        // frag_depth or discards, so the sky is rejected before the fragment
        // shader runs rather than after it — this shader is the frame's least
        // occupied pass, and every lane it does not spend on sky is one it can
        // spend hiding the G-buffer latency that limits it.
        depthStencil: {
          format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat,
          depthWriteEnabled: false,
          depthCompare: "less",
        },
      }),
      scale === 1 ? Promise.resolve(undefined) : this.device.createRenderPipelineAsync({
        label: `Sparse voxel reconstructed dry lighting x${scale}`,
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout, ...middleLayouts, this.splitLightingLayout, ...cacheConsumerLayouts] }),
        vertex: { module: vertexModule, entryPoint: "vertexMain" },
        fragment: { module, entryPoint: "dryReconstructedLightingMain", targets: [{ format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.externalRadianceDepthFormat }] },
        primitive: { topology: "triangle-list" },
        depthStencil: {
          format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat,
          depthWriteEnabled: false,
          depthCompare: "less",
        },
      }),
      this.device.createRenderPipelineAsync({
        label: `Sparse voxel deferred sky lighting x${scale}`,
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout, ...middleLayouts, this.splitLightingLayout, ...cacheConsumerLayouts] }),
        vertex: { module: vertexModule, entryPoint: "vertexMain" },
        fragment: { module, entryPoint: "drySkyLightingMain", targets: [{ format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.externalRadianceDepthFormat }] },
        primitive: { topology: "triangle-list" },
        // The exact complement of the surface test, so the two draws partition
        // the frame and every pixel is written once.
        depthStencil: {
          format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat,
          depthWriteEnabled: false,
          depthCompare: "greater-equal",
        },
      }),
      scale === 1 ? Promise.resolve(undefined) : this.device.createComputePipelineAsync({
        label: "Sparse voxel compact cone queue reset",
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.layout, this.conePrepassComputeLayout!, this.splitLightingLayout!, ...cacheConsumerLayouts] }),
        compute: { module, entryPoint: "dryPrepassResetMain" },
      }),
      scale === 1 ? Promise.resolve(undefined) : this.device.createComputePipelineAsync({
        label: "Sparse voxel coherent cone visibility from primary hits",
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.layout, this.conePrepassComputeLayout!, this.splitLightingLayout!, ...cacheConsumerLayouts] }),
        compute: { module, entryPoint: "dryPrepassCoherentMain" },
      }),
      scale === 1 ? Promise.resolve(undefined) : this.device.createComputePipelineAsync({
        label: "Sparse voxel compact boundary cone visibility",
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.layout, this.conePrepassComputeLayout!, this.splitLightingLayout!, ...cacheConsumerLayouts] }),
        compute: { module, entryPoint: "dryPrepassBoundaryMain" },
      }),
      scale === 1 ? Promise.resolve(undefined) : this.device.createComputePipelineAsync({
        label: "Sparse voxel world GI frame prelude",
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.layout, this.conePrepassShadeLayout!, this.worldGiCacheLayout!, ...cacheConsumerLayouts] }),
        compute: { module, entryPoint: "dryWorldGiFrameMain" },
      }),
      scale === 1 ? Promise.resolve(undefined) : this.device.createComputePipelineAsync({
        label: "Sparse voxel persistent world GI cache",
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.layout, this.conePrepassShadeLayout!, this.worldGiCacheLayout!, ...cacheConsumerLayouts] }),
        compute: { module, entryPoint: "dryWorldGiCacheMain" },
      }),
      voxelLightCacheEnabled ? this.device.createComputePipelineAsync({
        label: "Sparse voxel directional-light cache demand",
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout, ...middleLayouts, this.splitLightingLayout!, this.voxelLightDemandLayout!] }),
        compute: { module, entryPoint: "dryVoxelLightDemandMain" },
      }) : Promise.resolve(undefined),
      voxelLightCacheEnabled ? this.device.createComputePipelineAsync({
        label: "Sparse voxel directional-light cache population",
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout, ...middleLayouts, this.splitLightingLayout!, this.voxelLightPopulateLayout!] }),
        compute: { module, entryPoint: "dryVoxelLightPopulateMain" },
      }) : Promise.resolve(undefined),
      ]);
      // The scene-primitive arm carries one group more than the brick arm: the
      // band's membership words, which its vertex stage reads and the brick
      // proxies have no use for.
      const bandedCoverageLayouts = () => this.device.createPipelineLayout({
        bindGroupLayouts: [this.brickResolveSceneLayout!, ...middleLayouts, this.brickCoverageLayout!, this.bandReadLayout!],
      });
      const bandedCoverageResolveLayouts = () => this.device.createPipelineLayout({
        bindGroupLayouts: [this.brickResolveSceneLayout!, ...middleLayouts, this.brickCoverageResolveLayout!, this.bandReadLayout!],
      });
      const bandedOcclusionCoverageLayouts = () => this.device.createPipelineLayout({
        bindGroupLayouts: [this.brickResolveSceneLayout!, ...middleLayouts, this.scenePrimitiveCoverageLayout!, this.bandReadLayout!],
      });
      const [brickBackground, brickRaster, brickCoverage, brickCoverageResolve,
        brickLodResolve, brickExactResolve, brickCoverageOverflow, scenePrimitiveRaster,
        scenePrimitiveCoverage, scenePrimitiveLodResolve, scenePrimitiveCoverageResolve, scenePrimitiveCoverageOverflow] = this.rasterPrimary
        ? await Promise.all([
          this.device.createRenderPipelineAsync({
            label: "Sparse voxel primary background and terrain",
            layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout, ...middleLayouts] }),
            vertex: { module: vertexModule, entryPoint: "vertexMain" },
            fragment: { module, entryPoint: SVO_BRICK_RASTER_CONTRACT.entryPoints.background, targets: rasterPrimaryTargets },
            primitive: { topology: "triangle-list" },
            depthStencil: {
              format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat,
              depthWriteEnabled: true,
              // This pass establishes the G-buffer, including the miss encoding
              // the deferred lighting pass turns into sky. A miss writes device
              // depth zero, which would fail the reversed-Z greater test against
              // its own clear and leave the cleared planes behind.
              depthCompare: "always",
            },
          }),
          this.device.createRenderPipelineAsync({
            label: "Sparse voxel primary brick raster",
            layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout, ...middleLayouts, this.brickDrawLayout!] }),
            vertex: { module, entryPoint: SVO_BRICK_RASTER_CONTRACT.entryPoints.vertex },
            fragment: { module, entryPoint: SVO_BRICK_RASTER_CONTRACT.entryPoints.fragment, targets: rasterPrimaryTargets },
            primitive: { topology: "triangle-list", cullMode: SVO_BRICK_RASTER_CONTRACT.cullMode },
            depthStencil: {
              format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat,
              depthWriteEnabled: true,
              depthCompare: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthCompare,
            },
          }),
          this.device.createRenderPipelineAsync({
            label: "Sparse voxel primary conservative brick coverage",
            layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.brickResolveSceneLayout!, ...middleLayouts, this.brickCoverageLayout!] }),
            vertex: { module, entryPoint: SVO_BRICK_RASTER_CONTRACT.entryPoints.vertex },
            fragment: { module, entryPoint: SVO_BRICK_RASTER_CONTRACT.entryPoints.coverage, targets: [{ format: "r32uint" }] },
            primitive: { topology: "triangle-list", cullMode: SVO_BRICK_RASTER_CONTRACT.cullMode },
            ...(this.screenSpaceTerminationPixels > 0 ? { depthStencil: {
              format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat,
              depthWriteEnabled: true,
              depthCompare: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthCompare,
            } } : {}),
          }),
          this.device.createRenderPipelineAsync({
            label: "Sparse voxel primary conservative coverage resolve",
            layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.brickResolveSceneLayout!, ...middleLayouts, this.brickCoverageResolveLayout!] }),
            vertex: { module: vertexModule, entryPoint: "vertexMain" },
            fragment: { module, entryPoint: SVO_BRICK_RASTER_CONTRACT.entryPoints.resolve, targets: rasterPrimaryTargets },
            primitive: { topology: "triangle-list" },
            depthStencil: {
              format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat,
              depthWriteEnabled: true,
              depthCompare: "always",
            },
          }),
          this.screenSpaceTerminationPixels > 0 ? this.device.createRenderPipelineAsync({
            label: "Sparse voxel primary resident-cell LOD resolve",
            layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.brickResolveSceneLayout!, ...middleLayouts, this.brickCoverageResolveLayout!] }),
            vertex: { module: vertexModule, entryPoint: "vertexMain" },
            fragment: { module, entryPoint: "svoBrickLodResolveFragment", targets: rasterPrimaryTargets },
            primitive: { topology: "triangle-list" },
            depthStencil: {
              format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat,
              depthWriteEnabled: true,
              depthCompare: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthCompare,
            },
          }) : Promise.resolve(undefined),
          this.screenSpaceTerminationPixels > 0 ? this.device.createRenderPipelineAsync({
            label: "Sparse voxel primary exact-only coverage resolve",
            layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.brickResolveSceneLayout!, ...middleLayouts, this.brickCoverageLayout!] }),
            vertex: { module: vertexModule, entryPoint: "vertexMain" },
            fragment: { module, entryPoint: "svoBrickExactResolveFragment", targets: rasterPrimaryTargets },
            primitive: { topology: "triangle-list" },
            depthStencil: {
              format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat,
              depthWriteEnabled: true,
              depthCompare: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthCompare,
            },
          }) : Promise.resolve(undefined),
          this.device.createRenderPipelineAsync({
            label: "Sparse voxel primary conservative coverage overflow",
            layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.brickResolveSceneLayout!, ...middleLayouts, this.brickCoverageLayout!] }),
            vertex: { module, entryPoint: SVO_BRICK_RASTER_CONTRACT.entryPoints.vertex },
            fragment: { module, entryPoint: SVO_BRICK_RASTER_CONTRACT.entryPoints.overflowResolve, targets: rasterPrimaryTargets },
            primitive: { topology: "triangle-list", cullMode: SVO_BRICK_RASTER_CONTRACT.cullMode },
            depthStencil: {
              format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat,
              depthWriteEnabled: true,
              // Re-run the direct arm as the authority on marked pixels. Equal
              // depth must replace the provisional candidate resolve too.
              depthCompare: "greater-equal",
            },
          }),
          this.device.createRenderPipelineAsync({
            label: "Sparse voxel exact live-scene primitive visibility",
            layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout] }),
            vertex: { module, entryPoint: SVO_SCENE_PRIMITIVE_RASTER_CONTRACT.entryPoints.vertex },
            fragment: { module, entryPoint: SVO_SCENE_PRIMITIVE_RASTER_CONTRACT.entryPoints.fragment, targets: rasterPrimaryTargets },
            primitive: { topology: "triangle-list", cullMode: SVO_SCENE_PRIMITIVE_RASTER_CONTRACT.cullMode },
            depthStencil: {
              format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat,
              depthWriteEnabled: true,
              depthCompare: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthCompare,
            },
          }),
          // Coverage-only: the same proxy instances, no depth state at all, and
          // a throwaway one-channel target whose only reader is the overflow
          // gate. Nothing here evaluates a field.
          this.device.createRenderPipelineAsync({
            label: "Sparse voxel conservative live-scene primitive coverage",
            layout: this.screenSpaceTerminationPixels > 0 ? bandedOcclusionCoverageLayouts() : bandedCoverageLayouts(),
            vertex: { module, entryPoint: SVO_SCENE_PRIMITIVE_RASTER_CONTRACT.entryPoints.bandVertex },
            fragment: { module, entryPoint: SVO_SCENE_PRIMITIVE_RASTER_CONTRACT.entryPoints.coverage, targets: [{ format: "r32uint" }] },
            primitive: { topology: "triangle-list", cullMode: SVO_SCENE_PRIMITIVE_RASTER_CONTRACT.cullMode },
            ...(this.screenSpaceTerminationPixels > 0 ? { depthStencil: {
              format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat,
              depthWriteEnabled: true,
              depthCompare: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthCompare,
            } } : {}),
          }),
          this.screenSpaceTerminationPixels > 0 ? this.device.createRenderPipelineAsync({
            label: "Sparse voxel resident-record LOD resolve",
            layout: bandedCoverageResolveLayouts(),
            vertex: { module: vertexModule, entryPoint: "vertexMain" },
            fragment: { module, entryPoint: "svoScenePrimitiveLodResolveFragment", targets: rasterPrimaryTargets },
            primitive: { topology: "triangle-list" },
            depthStencil: {
              format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat,
              depthWriteEnabled: true,
              depthCompare: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthCompare,
            },
          }) : Promise.resolve(undefined),
          this.device.createRenderPipelineAsync({
            label: "Sparse voxel conservative live-scene primitive resolve",
            layout: bandedCoverageLayouts(),
            vertex: { module: vertexModule, entryPoint: "vertexMain" },
            fragment: { module, entryPoint: SVO_SCENE_PRIMITIVE_RASTER_CONTRACT.entryPoints.resolve, targets: rasterPrimaryTargets },
            primitive: { topology: "triangle-list" },
            // Unlike the brick resolve this one does not establish the plane —
            // it competes with the surface already on it, so it keeps the
            // production reversed-Z test the direct fragment used.
            depthStencil: {
              format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat,
              depthWriteEnabled: true,
              depthCompare: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthCompare,
            },
          }),
          this.device.createRenderPipelineAsync({
            label: "Sparse voxel conservative live-scene primitive overflow",
            layout: bandedCoverageLayouts(),
            vertex: { module, entryPoint: SVO_SCENE_PRIMITIVE_RASTER_CONTRACT.entryPoints.bandVertex },
            fragment: { module, entryPoint: SVO_SCENE_PRIMITIVE_RASTER_CONTRACT.entryPoints.overflowResolve, targets: rasterPrimaryTargets },
            primitive: { topology: "triangle-list", cullMode: SVO_SCENE_PRIMITIVE_RASTER_CONTRACT.cullMode },
            depthStencil: {
              format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat,
              depthWriteEnabled: true,
              depthCompare: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthCompare,
            },
          }),
        ])
        : [undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined];
      const tieredComputeEnabled = this.rasterPrimary && this.screenSpaceTerminationPixels > 0
        && this.scenePrimitiveComputeOutputLayout && this.scenePrimitiveDepthBridgeLayout;
      const depthBridgeModule = tieredComputeEnabled
        ? await checkedModule(this.device, "Sparse voxel tiered compute depth bridge", /* wgsl */ `
@group(0) @binding(0) var tieredDepth:texture_2d<f32>;
@fragment fn tieredDepthBridge(@builtin(position) position:vec4f)->@builtin(frag_depth) f32{
  let depth=textureLoad(tieredDepth,vec2i(position.xy),0).x;if(!(depth>0.0)){discard;}return depth;
}`) : undefined;
      const [scenePrimitiveComputeArgs, scenePrimitiveComputeResolve, scenePrimitiveDepthBridge] = tieredComputeEnabled ? await Promise.all([
        this.device.createComputePipelineAsync({
          label: "Sparse voxel tiered scene-primitive dispatch args",
          layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.brickResolveSceneLayout!, ...middleLayouts, this.brickCoverageLayout!, this.scenePrimitiveComputeOutputLayout!] }),
          compute: { module, entryPoint: "svoScenePrimitiveTieredComputeArgs" },
        }),
        this.device.createComputePipelineAsync({
          label: "Sparse voxel tiered scene-primitive compute resolve",
          layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.brickResolveSceneLayout!, ...middleLayouts, this.brickCoverageLayout!, this.scenePrimitiveComputeOutputLayout!] }),
          compute: { module, entryPoint: "svoScenePrimitiveTieredComputeResolve" },
        }),
        this.device.createRenderPipelineAsync({
          label: "Sparse voxel tiered scene-primitive depth bridge",
          layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.scenePrimitiveDepthBridgeLayout!] }),
          vertex: { module: vertexModule, entryPoint: "vertexMain" },
          fragment: { module: depthBridgeModule!, entryPoint: "tieredDepthBridge", targets: [] },
          primitive: { topology: "triangle-list" },
          depthStencil: {
            format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat,
            depthWriteEnabled: true,
            depthCompare: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthCompare,
          },
        }),
      ]) : [undefined, undefined, undefined];
      let surfaceMesh: SvoDrySplitPipelineBundle["surfaceMesh"];
      if (this.experiments.surfaceMesh) {
        const computeLayout = this.device.createPipelineLayout({ bindGroupLayouts: [layout, ...middleLayouts, this.surfaceMeshComputeLayout!] });
        const drawLayout = this.device.createPipelineLayout({ bindGroupLayouts: [layout, ...middleLayouts, this.surfaceMeshDrawLayout!] });
        const [prepare, boxes, ingest, schedule, count, allocate, emit, publish, select, cull, cullDispatch, candidates] = await Promise.all([
          "surfaceMeshPrepare", "surfaceMeshBoxes", "surfaceMeshIngest", "surfaceMeshSchedule", "surfaceMeshCount",
          "surfaceMeshAllocate", "surfaceMeshEmit", "surfaceMeshPublish", "surfaceMeshSelect", "surfaceMeshCull", "surfaceMeshCullDispatch", "surfaceMeshPrimaryCandidates"].map((entryPoint) =>
          this.device.createComputePipelineAsync({ label: entryPoint, layout: computeLayout, compute: { module, entryPoint } })));
        const depthStencil: GPUDepthStencilState = { format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat,
          depthWriteEnabled: true, depthCompare: "greater" };
        const draw = await this.compileMeshPrimaryPipeline({ label: "Opaque voxel surface triangles", layout: drawLayout,
          vertex: { module, entryPoint: "surfaceMeshVertex" }, fragment: { module, entryPoint: "surfaceMeshFragment", targets: rasterPrimaryTargets },
          primitive: { topology: "triangle-list", cullMode: "none" }, depthStencil });
        const farDraw = this.experiments.surfaceMeshAdaptiveNormals !== false && this.experiments.surfaceMeshCulling !== false
          ? await this.compileMeshPrimaryPipeline({ label: "Distant voxel surface triangles", layout: drawLayout,
            vertex: { module, entryPoint: "surfaceMeshFarVertex" }, fragment: { module, entryPoint: "surfaceMeshFarFragment", targets: rasterPrimaryTargets },
            primitive: { topology: "triangle-list", cullMode: "none" }, depthStencil }) : undefined;
        const background = await this.compileMeshPrimaryPipeline({ label: "Voxel mesh backdrop and pending geometry", layout: drawLayout,
          vertex: { module: vertexModule, entryPoint: "vertexMain" }, fragment: { module, entryPoint: "surfaceMeshBackground", targets: rasterPrimaryTargets },
          primitive: { topology: "triangle-list" }, depthStencil: { ...depthStencil, depthCompare: "always" } });
        const planar = await this.compileMeshPrimaryPipeline({ label: "Projected exact planar slabs", layout: drawLayout,
          vertex: { module, entryPoint: "meshPlanarVertex" }, fragment: { module, entryPoint: "meshPlanarFragment", targets: rasterPrimaryTargets },
          primitive: { topology: "triangle-strip" }, depthStencil: { ...depthStencil, depthCompare: "greater-equal" } });
        surfaceMesh = { prepare, boxes, ingest, schedule, count, allocate, emit, publish, select, cull, cullDispatch, candidates, draw, farDraw, background, planar };
      }
      // Compile only the expensive closure again. All visibility and cone work
      // shares the generic bundle; unsupported live publications switch back in
      // the same draw, with no asynchronous capability transition.
      let optimizedLighting: GPURenderPipeline | undefined;
      let precomputedLighting: GPURenderPipeline | undefined;
      let mappedVisibilityModule: GPUShaderModule | undefined;
      if ((scale !== 1 || this.experiments.rasterAo) && !globalIlluminationCapable && this.experiments.specializedDeferredLighting) {
        for (const precomputedRasterVisibility of this.experiments.rasterAo ? [false, true] : [false]) {
          const optimizedModule = await checkedModule(this.device, "Specialized opaque deferred lighting",
            createSvoDrySceneFragmentWGSL(scale, this.traversalMode, this.brickOccupancyMode, "split",
              this.screenSpaceTerminationPixels, false, false,
              this.coneFanout, { ...shaderExperiments, opaqueConeLighting: !this.experiments.rasterAo, opaqueRasterLighting: this.experiments.rasterAo, precomputedRasterVisibility }));
          if(this.experiments.rasterAo&&!precomputedRasterVisibility)mappedVisibilityModule=optimizedModule;
          const pipeline = await this.device.createRenderPipelineAsync({
            label: "Specialized opaque deferred lighting",
            layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout, ...middleLayouts, this.splitLightingLayout!, ...cacheConsumerLayouts] }),
            vertex: { module: vertexModule, entryPoint: "vertexMain" },
            fragment: { module: optimizedModule, entryPoint: "dryLightingMain", targets: [{ format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.externalRadianceDepthFormat }] },
            primitive: { topology: "triangle-list" },
            depthStencil: { format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat, depthWriteEnabled: false, depthCompare: "less" },
          });
          if (precomputedRasterVisibility) precomputedLighting = pipeline;
          else optimizedLighting = pipeline;
        }
      }
      // The key pass shares the lighting module so it derives each pixel's cell
      // with the very functions the lookup uses.
      const latticeKeys = lattice ? await this.device.createComputePipelineAsync({
        label: "Sparse voxel lattice visibility keys",
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout, this.latticeKeyLayout!, this.splitLightingLayout!] }),
        compute: { module, entryPoint: "dryLatticeKeysMain" },
      }) : undefined;
      if (this.experiments.surfaceMesh && !this.importedSurfaceLodLayout) this.importedSurfaceLodLayout = this.device.createBindGroupLayout({ entries: [
        { binding: 80, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 81, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 82, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 83, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      ] });
      const importedSurfaceSelect = this.experiments.surfaceMesh ? await this.device.createComputePipelineAsync({
        label: "Native asset screen-error selection", layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout, this.importedSurfaceLodLayout!] }),
        compute: { module, entryPoint: this.experiments.importedSurfaceBatching !== false ? "importedSurfaceSelectBatched" : "importedSurfaceSelect" },
      }) : undefined;
      const importedSurfaceReset = this.experiments.surfaceMesh && this.experiments.importedSurfaceBatching !== false ? await this.device.createComputePipelineAsync({
        label: "Native asset draw-group reset", layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout, this.importedSurfaceLodLayout!] }),
        compute: { module, entryPoint: "importedSurfaceResetGroups" },
      }) : undefined;
      const importedSurface = this.experiments.surfaceMesh ? await this.compileMeshPrimaryPipeline({
        label: "Cached native asset surfaces", layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout] }),
        vertex: { module, entryPoint: "importedSurfaceVertex", buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] }, { arrayStride: 4, stepMode: "instance", attributes: [{ shaderLocation: 1, offset: 0, format: "uint32" }] }] },
        fragment: { module, entryPoint: "importedSurfaceFragment", targets: rasterPrimaryTargets },
        primitive: { topology: "triangle-list", cullMode: "back" },
        depthStencil: { format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat, depthWriteEnabled: true, depthCompare: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthCompare },
      }) : undefined;
      const importedCut = this.experiments.surfaceMesh ? await this.compileMeshPrimaryPipeline({
        label: "Live native CSG cut walls", layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout] }),
        vertex: { module, entryPoint: "importedCutVertex" },
        fragment: { module, entryPoint: "importedCutFragment", targets: rasterPrimaryTargets },
        primitive: { topology: "triangle-list", cullMode: "none" },
        depthStencil: { format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat, depthWriteEnabled: true, depthCompare: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthCompare },
      }) : undefined;
      const sculptWall = this.experiments.surfaceMesh ? await this.compileMeshPrimaryPipeline({
        label: "Cached sculpt wall triangles", layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout] }),
        vertex: { module, entryPoint: "sculptWallVertex", buffers: [sculptWallVertexLayout] },
        fragment: { module, entryPoint: "sculptWallFragment", targets: rasterPrimaryTargets },
        primitive: { topology: "triangle-list", cullMode: "none" },
        depthStencil: { format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat, depthWriteEnabled: true, depthCompare: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthCompare },
      }) : undefined;
      const sculptWallBuild = this.experiments.surfaceMesh ? await this.sculptWallMesh?.compile(module, layout) : undefined;
      const rasterAo = await this.rasterAo?.compile(module, layout, this.surfaceMeshDrawLayout!, this.splitLightingLayout!, this.experiments.nativeAssetShadows !== false, mappedVisibilityModule);
      const bundle = { rasterAo, importedSurface, importedCut, sculptWall, sculptWallBuild, importedSurfaceSelect, importedSurfaceReset, optimizedLighting, precomputedLighting, surfaceMesh, visibility, rasterRigidVisibility, primarySeamClosure, lighting, reconstructedLighting, skyLighting, prepassReset, prepassCoherent, prepassBoundary,
        worldGiFrame, worldGiCache, voxelLightDemand, voxelLightPopulate,
        brickBackground, brickRaster, brickCoverage, brickCoverageResolve, brickLodResolve, brickExactResolve,
        brickCoverageOverflow, scenePrimitiveRaster,
        scenePrimitiveCoverage, scenePrimitiveLodResolve, scenePrimitiveComputeArgs, scenePrimitiveComputeResolve, scenePrimitiveDepthBridge,
        scenePrimitiveCoverageResolve, scenePrimitiveCoverageOverflow, lattice, globalIlluminationCapable, backdropTerrain, rigidBodies, latticeKeys };
      this.splitPipelineBundles.set(variantKey, bundle);
      return bundle;
    })();
    this.splitPipelineCompiles.set(variantKey, compile);
    try {
      const bundle = await compile;
      if (variantCurrent()) {
        this.activateSplitPipelineBundle(scale, bundle);
      }
    } finally {
      if (this.splitPipelineCompiles.get(variantKey) === compile) this.splitPipelineCompiles.delete(variantKey);
    }
  }

  /** The split-bundle cache key: cone scale plus the GI, visibility-source, backdrop and rigid-body variants the kernel was compiled with. */
  private splitVariantKey(scale: SvoConeLightingScale, globalIlluminationCapable: boolean, lattice: boolean, backdropTerrain: boolean,
    rigidBodies: boolean): string {
    return `${scale}|${globalIlluminationCapable ? "gi" : "no-gi"}|${lattice ? "lattice" : "screen"}|${backdropTerrain ? "backdrop" : "no-backdrop"}|${rigidBodies ? "bodies" : "no-bodies"}`;
  }

  private currentSplitVariantKey(scale: SvoConeLightingScale): string {
    const globalIlluminationCapable = this.lightingOptions.globalIlluminationEnabled === true;
    return this.splitVariantKey(scale, globalIlluminationCapable, this.latticeVisibilityRequested(scale, globalIlluminationCapable),
      this.backdropTerrainRequested(), this.rigidBodiesRequested());
  }

  /**
   * Whether the split kernel must carry the backdrop terrain hooks. The
   * terrain table is built from the same `scene.backdrop` that publishes the
   * ground plane's content radius, so its absence proves the world has no
   * terrain. Before any scene is published the hooks stay in: the hooked
   * kernel is correct for every world, the hookless one only without terrain.
   */
  private backdropTerrainRequested(): boolean {
    return !this.scene || this.scene.groundPlane?.backdropContentRadius_m !== undefined;
  }

  /**
   * Whether the split kernel must carry the rigid-body loops: until the host
   * publishes a count, and whenever that count is nonzero. The body-capable
   * kernel is correct for every frame, the bodiless one only without bodies.
   */
  private rigidBodiesRequested(): boolean {
    return !this.rigidBodyCountPublished || this.rigidBodyCount > 0;
  }

  /** Scene surface style, backdrop or rigid bodies changed: activate or compile the matching split variant. */
  private requestSpecializedSplitVariant(): void {
    if (!this.layout || !this.vertexModule) return;
    const scale = this.coneScale;
    const cached = this.splitPipelineBundles.get(this.currentSplitVariantKey(scale));
    if (cached) this.activateSplitPipelineBundle(scale, cached);
    else void this.ensureSplitPipelines(scale).catch((error: unknown) => {
      if (this.coneScale !== scale) return;
      const reason = error instanceof Error ? error.message : String(error);
      this.requestedBundleFailure = { scale, detail: `Requested SVO presentation bundle at scale ${scale} failed: ${reason}` };
    });
  }

  /**
   * Lattice visibility replaces the reduced screen fan-out, so it exists only
   * where that fan-out does and the voxel light cache is not the consumer.
   * Fixed for the renderer's lifetime: it decides the split lighting layout.
   */
  private get latticeCapable(): boolean {
    return this.shadingPath === "split" && this.coneFanout
      && !(this.experiments.voxelLightCache !== false && this.device.limits.maxSampledTexturesPerShaderStage >= 17);
  }

  /**
   * The lattice variant this configuration wants. Every other configuration
   * compiles and encodes the screen path unchanged: GI and the reduced
   * reconstructions read prepass planes the lattice never writes. Smooth
   * styles can still produce tangent-plane receivers through traversal and
   * background producers, even when the main mesh keeps planar geometry.
   * Keep their lighting on the screen path until all producers can certify
   * the bounded set of face keys the lattice store is sized to hold.
   */
  private latticeVisibilityRequested(scale: SvoConeLightingScale, globalIlluminationCapable: boolean): boolean {
    return this.latticeCapable && scale !== 1 && !globalIlluminationCapable
      && this.scene?.flatVoxelNormals === true
      && this.lightingOptions.latticeVisibilityEnabled !== false
      && (this.lightingOptions.coneTracingMode ?? DEFAULT_SVO_LIGHTING_OPTIONS.coneTracingMode) === "cones"
      && this.renderTuning.coneRadianceReconstruction === "full-res-relight";
  }

  private ensureSplitTargets(): void {
    if (this.shadingPath === "inline" || !this.targetWidth || !this.targetHeight
      || !this.splitVisibilityLayout || !this.splitLightingLayout) return;
    this.ensureBrickCoverageBuffers();
    if (!this.splitGeometry || !this.splitOpaqueIdentity || (this.experiments.primaryWorkMap && !this.primaryWorkMap)
      || (this.rasterPrimary && (!this.splitLodKey || !this.splitLodDepth))
      || (this.screenSpaceTerminationPixels > 0 && !this.scenePrimitiveComputeDepth)
      || (this.rasterRigidDiscovery && !this.rasterRigidPrimaryGeometry)
      || (this.primaryEntryPrepassEnabled && (!this.primaryEntrySeed || !this.primaryEntryDepth))
      || this.splitWidth !== this.targetWidth || this.splitHeight !== this.targetHeight) {
      this.splitGeometry?.destroy();
      this.splitOpaqueIdentity?.destroy();
      this.primaryWorkMap?.destroy();
      this.splitLodKey?.destroy();
      this.splitLodDepth?.destroy();
      this.rasterRigidPrimaryGeometry?.destroy();
      this.scenePrimitiveComputeDepth?.destroy();
      this.primaryEntrySeed?.destroy();
      this.primaryEntryDepth?.destroy();
      this.splitGeometry = this.device.createTexture({
        label: "Sparse voxel split exact primary geometry",
        size: [this.targetWidth, this.targetHeight],
        format: SVO_DRY_SPLIT_GEOMETRY_FORMAT,
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING
          | (this.rasterRigidDiscovery || this.rasterPrimary ? GPUTextureUsage.RENDER_ATTACHMENT : 0),
      });
      this.splitGeometryView = this.splitGeometry.createView();
      this.splitOpaqueIdentity = this.device.createTexture({
        label: "Sparse voxel split exact primary identity",
        size: [this.targetWidth, this.targetHeight],
        format: SVO_DRY_SPLIT_IDENTITY_FORMAT,
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING
          | (this.rasterRigidDiscovery || this.rasterPrimary ? GPUTextureUsage.RENDER_ATTACHMENT : 0),
      });
      this.splitOpaqueIdentityView = this.splitOpaqueIdentity.createView();
      if (this.experiments.primaryWorkMap) {
        this.primaryWorkMap = this.device.createTexture({
          label: "Sparse voxel exact primary work map",
          size: [this.targetWidth, this.targetHeight],
          format: "rgba32uint",
          usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
        });
        this.primaryWorkMapView = this.primaryWorkMap.createView();
      }
      if (this.screenSpaceTerminationPixels > 0) {
        this.scenePrimitiveComputeDepth = this.device.createTexture({
          label: "Sparse voxel tiered scene-primitive compute depth",
          size: [this.targetWidth, this.targetHeight],
          format: "r32float",
          usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
        });
        this.scenePrimitiveComputeDepthView = this.scenePrimitiveComputeDepth.createView();
      }
      if (this.rasterRigidDiscovery) {
        this.rasterRigidPrimaryGeometry = this.device.createTexture({
          label: "Sparse voxel raster-rigid packed primary geometry",
          size: [this.targetWidth, this.targetHeight],
          format: SVO_RIGID_RASTER_CONTRACT.primaryGeometryFormat,
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        this.rasterRigidPrimaryGeometryView = this.rasterRigidPrimaryGeometry.createView();
      }
      if (this.primaryEntryPrepassEnabled) {
        // Sized with the primary G-buffer, because the seed is read at the
        // fragment's own pixel and nowhere else.
        this.primaryEntrySeed = this.device.createTexture({
          label: "Sparse voxel primary entry depth seed",
          size: [this.targetWidth, this.targetHeight],
          format: SVO_PRIMARY_ENTRY_PREPASS_CONTRACT.seedFormat,
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        this.primaryEntrySeedView = this.primaryEntrySeed.createView();
        this.primaryEntryDepth = this.device.createTexture({
          label: "Sparse voxel primary entry depth resolve",
          size: [this.targetWidth, this.targetHeight],
          format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat,
          usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });
        this.primaryEntryDepthView = this.primaryEntryDepth.createView();
      }
      if (this.rasterPrimary) {
        this.splitLodKey = this.device.createTexture({
          label: "Sparse voxel raster-primary brick LOD key",
          size: [this.targetWidth, this.targetHeight],
          format: "r32uint",
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        this.splitLodKeyView = this.splitLodKey.createView();
        this.splitLodDepth = this.device.createTexture({
          label: "Sparse voxel raster-primary brick LOD key depth",
          size: [this.targetWidth, this.targetHeight],
          format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat,
          usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });
        this.splitLodDepthView = this.splitLodDepth.createView();
      }
      this.splitWidth = this.targetWidth;
      this.splitHeight = this.targetHeight;
    }
    this.rebuildBrickRasterBindGroups();
    this.ensurePrimaryEntryBuffers();
    this.rebuildPrimaryEntryBindGroups();
    this.splitVisibilityBindGroup = this.device.createBindGroup({
      label: "Sparse voxel split visibility output binding",
      layout: this.splitVisibilityLayout,
      entries: [
        { binding: 0, resource: this.splitGeometryView! },
        { binding: 4, resource: this.splitOpaqueIdentityView! },
        ...(this.experiments.primaryWorkMap
          ? [{ binding: 7, resource: this.primaryWorkMapView! }]
          : []),
        ...(this.primaryEntryPrepassEnabled
          ? [{ binding: SVO_PRIMARY_ENTRY_PREPASS_CONTRACT.seedBinding, resource: this.primaryEntrySeedView! }]
          : []),
      ],
    });
    this.rebuildSplitLightingBindGroups();
    const gBufferViews = this.gBufferTargets.views;
    if (this.scenePrimitiveComputeOutputLayout && this.scenePrimitiveDepthBridgeLayout
      && this.scenePrimitiveComputeDepthView && this.scenePrimitiveComputeQueue
      && gBufferViews && this.bandStateBuffer && this.coverageAuditBuffer) {
      this.scenePrimitiveComputeOutputBindGroup = this.device.createBindGroup({
        label: "Sparse voxel tiered compute resolve output binding",
        layout: this.scenePrimitiveComputeOutputLayout,
        entries: [
          { binding: 0, resource: gBufferViews.hardwareDepth },
          { binding: 1, resource: gBufferViews.packedSurface },
          { binding: 2, resource: gBufferViews.identityMedia },
          { binding: 3, resource: this.splitGeometryView! },
          { binding: 4, resource: this.splitOpaqueIdentityView! },
          { binding: 5, resource: this.scenePrimitiveComputeDepthView },
          { binding: SVO_SCENE_PRIMITIVE_BAND_CONTRACT.readGroupBinding, resource: { buffer: this.bandStateBuffer } },
          { binding: SVO_SCENE_PRIMITIVE_BAND_CONTRACT.auditGroupBinding, resource: { buffer: this.coverageAuditBuffer } },
          { binding: 8, resource: { buffer: this.scenePrimitiveComputeQueue } },
        ],
      });
      this.scenePrimitiveDepthBridgeBindGroup = this.device.createBindGroup({
        label: "Sparse voxel tiered compute depth bridge binding",
        layout: this.scenePrimitiveDepthBridgeLayout,
        entries: [{ binding: 0, resource: this.scenePrimitiveComputeDepthView }],
      });
    }
    if (this.rasterRigidDiscovery && this.rasterRigidLayout && this.rasterRigidPrimaryGeometryView) {
      this.rasterRigidBindGroup = this.device.createBindGroup({
        label: "Sparse voxel raster-rigid certificate bridge binding",
        layout: this.rasterRigidLayout,
        entries: [{ binding: SVO_RIGID_RASTER_CONTRACT.primaryGeometryReadBinding, resource: this.rasterRigidPrimaryGeometryView }],
      });
    }
  }

  /**
   * The lighting group carries the lattice lookup whenever the layout does:
   * the live store under a lattice bundle, a placeholder otherwise. The key
   * pass gets its own copy on placeholders, because it writes that store and
   * one dispatch may not see a buffer as both storage and read-only storage.
   */
  private rebuildSplitLightingBindGroups(): void {
    if (!this.splitLightingLayout || !this.splitGeometryView || !this.splitOpaqueIdentityView) return;
    const inputs: GPUBindGroupEntry[] = [
      { binding: 1, resource: this.splitGeometryView },
      { binding: 5, resource: this.splitOpaqueIdentityView },
      ...(this.rasterPrimary ? [{ binding: 6, resource: this.splitLodKeyView! }] : []),
    ];
    const lookup = (corners?: GPUBuffer, records?: GPUBuffer): GPUBindGroupEntry[] => {
      if (!this.latticeCapable) return [];
      this.latticePlaceholder ??= this.device.createBuffer({
        label: "Sparse voxel lattice visibility placeholder",
        size: SVO_LATTICE_VISIBILITY_CONTRACT.bucketWords * Uint32Array.BYTES_PER_ELEMENT,
        usage: GPUBufferUsage.STORAGE,
      });
      const bindings = SVO_LATTICE_VISIBILITY_CONTRACT.lookupBindings;
      return [
        { binding: bindings.corners, resource: { buffer: corners ?? this.latticePlaceholder } },
        { binding: bindings.records, resource: { buffer: records ?? this.latticePlaceholder } },
      ];
    };
    this.splitLightingBindGroup = this.device.createBindGroup({
      label: "Sparse voxel split lighting input bindings",
      layout: this.splitLightingLayout,
      entries: [...inputs, ...lookup(this.latticeCorners, this.latticeRecords)],
    });
    this.latticeKeySplitBindGroup = this.latticeCapable ? this.device.createBindGroup({
      label: "Sparse voxel lattice visibility key inputs",
      layout: this.splitLightingLayout,
      entries: [...inputs, ...lookup()],
    }) : undefined;
  }

  /**
   * Allocates the persistent store while a lattice bundle is active, sized
   * from the reduced prepass estimate and observed overflow. A new
   * store starts cold: zeroed buckets are empty and zeroed records unstamped.
   * It survives everything but a prepass resize or leaving the lattice bundle.
   * The per-pixel corners are frame-transient and follow the target size alone.
   */
  private ensureLatticeTargets(): void {
    if (!this.splitPipelineLattice || !this.conePrepassWidth || !this.conePrepassHeight || !this.targetWidth || !this.targetHeight
      || !this.coneFanoutFrameBuffer || !this.latticeKeyLayout || !this.latticeWorkerLayout) return;
    const contract = SVO_LATTICE_VISIBILITY_CONTRACT;
    const { buckets, slots } = svoLatticeVisibilitySizing(this.conePrepassWidth * this.conePrepassHeight,
      Math.min(this.device.limits.maxStorageBufferBindingSize, this.device.limits.maxBufferSize), this.latticeMinimumSlots);
    const bucketBytes = 4 * contract.bucketWords * buckets;
    const cornerBytes = contract.cornerBytes * this.targetWidth * this.targetHeight;
    if (cornerBytes > Math.min(this.device.limits.maxStorageBufferBindingSize, this.device.limits.maxBufferSize)) {
      throw new RangeError("Lattice visibility corners exceed the storage-binding limit");
    }
    if (this.latticeBuckets?.size === bucketBytes && this.latticeRecords && this.latticeControl
      && this.latticeCorners?.size === cornerBytes) return;
    if (this.latticeBuckets?.size === bucketBytes && this.latticeRecords && this.latticeControl) {
      this.latticeCorners?.destroy();
      this.latticeCorners = this.device.createBuffer({ label: "Sparse voxel lattice visibility corners", size: cornerBytes, usage: GPUBufferUsage.STORAGE });
      this.rebuildLatticeStoreBindGroups();
      return;
    }
    this.releaseLatticeBuffers();
    this.latticeCorners = this.device.createBuffer({ label: "Sparse voxel lattice visibility corners", size: cornerBytes, usage: GPUBufferUsage.STORAGE });
    this.latticeBuckets = this.device.createBuffer({
      label: "Sparse voxel lattice visibility buckets",
      size: bucketBytes,
      usage: GPUBufferUsage.STORAGE,
    });
    this.latticeRecords = this.device.createBuffer({
      label: "Sparse voxel lattice visibility records",
      size: contract.recordBytes * slots + contract.recordHeaderBytes,
      usage: GPUBufferUsage.STORAGE,
    });
    this.latticeControl = this.device.createBuffer({
      label: "Sparse voxel lattice visibility control",
      size: 4 * (contract.headerWords + slots),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.latticeOverflowReadback = new StagedReadback(this.device, {
      label: "Sparse voxel lattice visibility overflow readback",
      size: Uint32Array.BYTES_PER_ELEMENT,
    });
    this.latticeGenerationWritten = 0;
    this.latticeStoreFailure = undefined;
    this.latticeWorkerBindGroup = this.device.createBindGroup({
      label: "Sparse voxel lattice visibility worker resources",
      layout: this.latticeWorkerLayout,
      entries: [
        { binding: 0, resource: { buffer: this.coneFanoutFrameBuffer } },
        { binding: 4, resource: { buffer: this.latticeRecords } },
        { binding: 5, resource: { buffer: this.latticeControl } },
      ],
    });
    this.rebuildLatticeStoreBindGroups();
  }

  /** The key pass's store group and the lighting lookup, both of which name the corners. */
  private rebuildLatticeStoreBindGroups(): void {
    const contract = SVO_LATTICE_VISIBILITY_CONTRACT;
    this.latticeKeyBindGroup = this.device.createBindGroup({
      label: "Sparse voxel lattice visibility store",
      layout: this.latticeKeyLayout!,
      entries: [
        { binding: contract.keyBindings.buckets, resource: { buffer: this.latticeBuckets! } },
        { binding: contract.keyBindings.records, resource: { buffer: this.latticeRecords! } },
        { binding: contract.keyBindings.control, resource: { buffer: this.latticeControl! } },
        { binding: contract.keyBindings.corners, resource: { buffer: this.latticeCorners! } },
      ],
    });
    this.rebuildSplitLightingBindGroups();
  }

  private releaseLatticeBuffers(): void {
    this.latticeBuckets?.destroy();
    this.latticeCorners?.destroy();
    this.latticeRecords?.destroy();
    this.latticeControl?.destroy();
    // A read in flight resolves empty, so it cannot grow the store that replaces this one.
    this.latticeOverflowReadback?.destroy();
    this.latticeBuckets = undefined;
    this.latticeCorners = undefined;
    this.latticeRecords = undefined;
    this.latticeControl = undefined;
    this.latticeOverflowReadback = undefined;
    this.latticeKeyBindGroup = undefined;
    this.latticeWorkerBindGroup = undefined;
  }

  /** Frees the store and points the lighting group back at the placeholder. */
  private releaseLatticeTargets(): void {
    this.latticeMinimumSlots = 0;
    if (!this.latticeBuckets) return;
    this.releaseLatticeBuffers();
    this.rebuildSplitLightingBindGroups();
  }

  /**
   * Every input the lattice worker reads, and so every input a stored record
   * depends on. Parameters go through writeParams' own change detection;
   * the frame uniforms' container rides in the GPU half of the stamp. Only
   * the words the worker's DryParams declares are compared, minus the lanes
   * it never reads that change without the scene changing: fluid coverage and
   * its clip box (the cones never read fluid), the radiance and GI lanes
   * (lattice bundles compile GI out), rigid bounds, primitive candidates and
   * the level-of-detail lane.
   */
  private static readonly latticeVolatileParamRanges: readonly (readonly [number, number])[] = [
    [SVO_DRY_SCENE_PARAMS_LAYOUT.fluidCoverageWordOffset, SVO_DRY_SCENE_PARAMS_LAYOUT.tuningWordOffset],
    [SVO_DRY_SCENE_PARAMS_LAYOUT.fluidClipWordOffset, SVO_DRY_SCENE_PARAMS_LAYOUT.fluidClipWordOffset + 8],
    [SVO_DRY_SCENE_PARAMS_LAYOUT.tetrahedralRadianceWordOffset, SVO_DRY_SCENE_PARAMS_LAYOUT.nodeMipExtentWordOffset],
    [SVO_DRY_SCENE_PARAMS_LAYOUT.giLightingWordOffset, SVO_DRY_SCENE_PARAMS_LAYOUT.rigidBoundsWordOffset],
    [SVO_DRY_SCENE_PARAMS_LAYOUT.rigidBoundsWordOffset, SVO_DRY_SCENE_PARAMS_LAYOUT.structureOffsetsWordOffset],
    [SVO_DRY_SCENE_PARAMS_LAYOUT.lodWordOffset, SVO_DRY_SCENE_PARAMS_LAYOUT.lodWordOffset + 4],
  ];

  private latticeParamsChanged(previous: Uint32Array | undefined, next: Uint32Array): boolean {
    if (!previous || previous.length !== next.length) return true;
    const end = SVO_DRY_SCENE_PARAMS_LAYOUT.payloadLane1WordOffset + 4;
    for (let index = 0; index < end; index += 1) {
      if (previous[index] === next[index]) continue;
      if (!SparseVoxelDrySceneRenderer.latticeVolatileParamRanges.some(([first, last]) => index >= first && index < last)) return true;
    }
    return false;
  }

  /**
   * Called once per lattice frame before its key pass. The node-mip pyramid
   * object is replaced on every live maintenance publish, and only then, so
   * its identity is the publish signal; the source revision and structural
   * arena cover re-seeds and swaps. A localized stamp pass would replace the
   * global bump here: the live derived builder's GPU dirty-leaf stream and the
   * pyramid's dirty-page publish already name the changed region.
   */
  private refreshLatticeGeneration(): void {
    const source = this.source;
    const inputs = [source, source?.revision, source?.structural, source?.nodeMipPyramid];
    if (!this.latticeSourceInputs || inputs.some((input, index) => input !== this.latticeSourceInputs![index])) {
      this.latticeSourceInputs = inputs;
      this.latticeGeneration = (this.latticeGeneration + 1) >>> 0;
    }
    if (this.latticeGenerationWritten === this.latticeGeneration) return;
    this.device.queue.writeBuffer(this.latticeControl!, 4 * SVO_LATTICE_VISIBILITY_CONTRACT.generationWord,
      new Uint32Array([this.latticeGeneration]));
    this.latticeGenerationWritten = this.latticeGeneration;
  }

  /**
   * Keys a full bucket pair turned away were served by the exact edge tier.
   * Fine voxel faces can exceed the prepass-based estimate, so grow on demand;
   * only exhaustion of the device/slot budget is a fatal capacity fault. The
   * word is copied without blocking and mapped half a period later, as the
   * coverage audit is, so the map never lands while the copy's command buffer
   * is still being encoded.
   */
  private pollLatticeOverflow(encoder: GPUCommandEncoder): void {
    const readback = this.latticeOverflowReadback;
    this.latticeOverflowFrame += 1;
    if (!readback) return;
    const phase = this.latticeOverflowFrame % SVO_LATTICE_OVERFLOW_POLL_FRAMES;
    if (phase === 0) {
      readback.encode(encoder, (encoder, staging) => encoder.copyBufferToBuffer(this.latticeControl!,
        4 * SVO_LATTICE_VISIBILITY_CONTRACT.overflowWord, staging, 0, Uint32Array.BYTES_PER_ELEMENT));
      return;
    }
    if (phase !== SVO_LATTICE_OVERFLOW_POLL_FRAMES / 2 || readback.state !== "copied") return;
    // Grown after the read unmaps: reallocation retires this readback.
    void readback.read(bytes => new Uint32Array(bytes)[0]).then(overflow => {
      if (!overflow || this.latticeStoreFailure) return;
      const contract = SVO_LATTICE_VISIBILITY_CONTRACT;
      const slots = (this.latticeRecords!.size - contract.recordHeaderBytes) / contract.recordBytes;
      const grown = svoLatticeVisibilitySizing(this.conePrepassWidth * this.conePrepassHeight,
        Math.min(this.device.limits.maxStorageBufferBindingSize, this.device.limits.maxBufferSize), slots * 2);
      if (grown.slots > slots) {
        this.latticeMinimumSlots = grown.slots;
        try {
          this.ensureLatticeTargets();
        } catch (error) {
          // Reallocation may already have retired staging, so this failure
          // must not be mistaken for a cancelled readback of an old store.
          this.latticeStoreFailure = `Lattice visibility allocation failed: ${error instanceof Error ? error.message : String(error)}`;
          console.error(this.latticeStoreFailure);
        }
        return;
      }
      this.latticeStoreFailure = `Lattice visibility store overflowed: ${overflow} requests turned away by a bucket pair full of current-frame keys or by exhausted claims`;
      console.error(this.latticeStoreFailure);
    }).catch(error => {
      this.latticeStoreFailure = `Lattice visibility recovery failed: ${error instanceof Error ? error.message : String(error)}`;
      console.error(this.latticeStoreFailure);
    });
  }

  /** Active per-axis cone-lighting rate; 1 keeps the historical inline path. */
  get coneLightingScale(): SvoConeLightingScale {
    return this.coneScale;
  }

  private derivedLightingReady(): boolean {
    const source = this.source;
    const nodeMip = source?.nodeMipPyramid;
    const radiance = source?.tetrahedralRadiance;
    return source?.derivedLighting?.state !== "unavailable"
      && Boolean(nodeMip && radiance
        && nodeMip.generation === radiance.generation
        && nodeMip.plan.complete && radiance.plan.complete);
  }

  /** GPU-side cache receipt: two draw commands followed by the consumed mesh/light generations. */
  copyRasterLightingDiagnostics(encoder: GPUCommandEncoder, target: GPUBuffer): boolean {
    if (!this.rasterAo) return false;
    encoder.copyBufferToBuffer(this.rasterAo.cache, 0, target, 0, 64);
    return true;
  }

  get lightingVisibilityStatus(): SvoLightingVisibilityStatus {
    const requested = this.lightingOptions.coneTracingMode ?? DEFAULT_SVO_LIGHTING_OPTIONS.coneTracingMode;
    if (requested === "off") return { state: "off" };
    if (requested === "exact") return { state: "exact" };
    if (requested === "raster-ao") return { state: "raster-ao", detail: this.renderTuning.rasterCoarseAoStrength > 0
      ? "Cached sun/spot shadows + contact AO + experimental coarse voxel AO. Unsupported lights use exact shadows."
      : "Cached sun/spot shadows + local screen-space AO. Broad/offscreen AO is absent; unsupported lights use exact shadows." };
    if (this.derivedLightingReady()) return { state: "cones" };
    return {
      state: "exact",
      fallback: true,
      detail: this.source?.derivedLighting?.detail
        ?? "Complete cone-lighting hierarchy is unavailable; exact SVO shadows and AO are active",
    };
  }

  /** Exact readiness of the presentation bundle requested by current options. */
  /** Optional world rays are compiled only after the user selects them. */
  ensureWaterWorldReflections(): Promise<void> {
    if (!this.layout) return Promise.reject(new Error("SVO scene layout is not initialized"));
    this.waterWorldReflections ??= new SvoWaterWorldReflections(this.device, this.layout, this.traversalMode, this.brickOccupancyMode);
    return this.waterWorldReflections.ensure();
  }

  get waterWorldReflectionStatus() { return this.waterWorldReflections?.status; }

  encodeWaterWorldReflections(encoder: GPUCommandEncoder, inputs: SvoWaterWorldReflectionInputs): boolean {
    if (!this.bindGroup || !this.source || !this.scene) return false;
    return this.waterWorldReflections?.encode(encoder, this.bindGroup, inputs) ?? false;
  }

  get presentationBundleStatus(): SvoDryPresentationBundleStatus {
    const status = this.requestedBundleStatus();
    if (status.state === "ready" && this.shadingPath === "split" && this.splitPipelineBackdropTerrain !== this.backdropTerrainRequested()) {
      return { state: "compiling", detail: `Compiling the ${this.backdropTerrainRequested() ? "backdrop" : "backdrop-free"} SVO split bundle` };
    }
    if (status.state === "ready" && this.shadingPath === "split" && this.splitPipelineRigidBodies !== this.rigidBodiesRequested()) {
      return { state: "compiling", detail: `Compiling the ${this.rigidBodiesRequested() ? "rigid-body" : "body-free"} SVO split bundle` };
    }
    return status;
  }

  /** Readiness of the requested scale's bundles, before the backdrop variant is considered. */
  private requestedBundleStatus(): SvoDryPresentationBundleStatus {
    if (this.requestedBundleFailure?.scale === this.coneScale) {
      return { state: "failed", detail: this.requestedBundleFailure.detail };
    }
    if (this.requestedBundleResourceFailure) {
      return { state: "failed", detail: this.requestedBundleResourceFailure };
    }
    if (this.shadingPath === "split"
      && this.splitPipelineGlobalIllumination !== (this.lightingOptions.globalIlluminationEnabled === true)) {
      return { state: "compiling", detail: "Compiling SVO lighting for the requested GI capability" };
    }
    if (this.shadingPath === "split"
      && this.splitPipelineLattice !== this.latticeVisibilityRequested(this.coneScale, this.lightingOptions.globalIlluminationEnabled === true)) {
      return { state: "compiling", detail: "Compiling SVO lighting visibility for the requested surface style and lighting options" };
    }
    // Sticky until reallocation: exhausted capacity or failed recovery cannot
    // provide the requested lattice configuration.
    if (this.latticeStoreFailure && this.splitPipelineLattice) {
      return { state: "failed", detail: this.latticeStoreFailure };
    }
    if (this.coneScale !== 1 && this.conePipelineScale !== this.coneScale) {
      return { state: "compiling", detail: `Compiling requested SVO cone bundle at scale ${this.coneScale}` };
    }
    if (this.shadingPath === "split" && this.splitPipelineScale !== this.coneScale) {
      return { state: "compiling", detail: `Compiling requested SVO split bundle at scale ${this.coneScale}` };
    }
    return SparseVoxelDrySceneRenderer.readyBundleStatus;
  }

  /**
   * Compiles and caches the reduced-rate prepass and consuming pipelines for
   * the current scale. Until this resolves, encode rejects the requested frame
   * and exposes an inspectable compiling state. No-op at scale 1 or before initialize().
   */
  private activateConePipelineBundle(scale: SvoConeLightingScale, bundle: SvoDryConePipelineBundle): void {
    this.conePrepassGeometryPipeline = bundle.geometry;
    this.conePrepassVisibilityPipeline = bundle.visibility;
    this.conePrepassShadePipeline = bundle.shade;
    this.coneReducedPipeline = bundle.reduced;
    this.conePipelineScale = scale;
    if (this.requestedBundleFailure?.scale === scale) this.requestedBundleFailure = undefined;
    this.requestedBundleResourceFailure = undefined;
    this.ensureConePrepassTargets();
  }

  private async ensureConeLightingScale(scale: Exclude<SvoConeLightingScale, 1>): Promise<void> {
    if (!this.layout || (!this.pipeline && !this.experiments.surfaceMesh) || !this.vertexModule) return;
    const cached = this.conePipelineBundles.get(scale);
    if (cached) {
      if (scale === this.coneScale) this.activateConePipelineBundle(scale, cached);
      await this.ensureSplitPipelines(scale);
      return;
    }
    const pending = this.conePipelineCompiles.get(scale);
    if (pending) {
      const bundle = await pending;
      if (scale === this.coneScale) this.activateConePipelineBundle(scale, bundle);
      await this.ensureSplitPipelines(scale);
      return;
    }
    const compile = (async (): Promise<SvoDryConePipelineBundle> => {
      const module = await checkedModule(this.device, `Sparse voxel dry scene cone prepass (x${scale}, ${this.traversalMode}, brick-${this.brickOccupancyMode})`,
        createSvoDrySceneFragmentWGSL(scale, this.traversalMode, this.brickOccupancyMode, "inline", 0, false, false, false, this.experiments));
      this.conePrepassLayout ??= this.device.createBindGroupLayout({
        label: "Sparse voxel cone-prepass outputs",
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "uint" } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "unfilterable-float" } },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "uint" } },
          { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        ],
      });
      this.conePrepassVisibilityLayout ??= this.device.createBindGroupLayout({
        label: "Sparse voxel cone-prepass visibility inputs",
        entries: [
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "unfilterable-float" } },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "uint" } },
        ],
      });
      this.conePrepassShadeLayout ??= this.device.createBindGroupLayout({
        label: "Sparse voxel cone-prepass shading inputs",
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE, texture: { sampleType: "uint" } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE, texture: { sampleType: "unfilterable-float" } },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE, texture: { sampleType: "uint" } },
        ],
      });
      const [prepassGeometryPipeline, prepassVisibilityPipeline, prepassShadePipeline, reducedPipeline] = await Promise.all([
        this.device.createRenderPipelineAsync({
          label: "Sparse voxel cone-prepass geometry",
          layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.layout!] }),
          vertex: { module: this.vertexModule!, entryPoint: "vertexMain" },
          fragment: { module, entryPoint: "dryPrepassGeometryMain", targets: [
            { format: SVO_DRY_CONE_PREPASS_CONTRACT.geometryFormat },
            { format: SVO_DRY_CONE_PREPASS_CONTRACT.identityFormat },
          ] },
          primitive: { topology: "triangle-list" },
        }),
        this.device.createRenderPipelineAsync({
          label: "Sparse voxel cone-prepass visibility",
          layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.layout!, this.conePrepassVisibilityLayout!] }),
          vertex: { module: this.vertexModule!, entryPoint: "vertexMain" },
          fragment: { module, entryPoint: "dryPrepassVisibilityMain", targets: [
            { format: SVO_DRY_CONE_PREPASS_CONTRACT.visibilityFormat },
          ] },
          primitive: { topology: "triangle-list" },
        }),
        this.device.createRenderPipelineAsync({
          label: "Sparse voxel reduced-rate opaque shading",
          layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.layout!, this.conePrepassShadeLayout] }),
          vertex: { module: this.vertexModule!, entryPoint: "vertexMain" },
          fragment: { module, entryPoint: "dryPrepassShadeMain", targets: [
            { format: SVO_DRY_CONE_PREPASS_CONTRACT.radianceFormat },
          ] },
          primitive: { topology: "triangle-list" },
        }),
        this.device.createRenderPipelineAsync({
          label: `Sparse voxel dry scene (cone prepass x${scale})`,
          layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.layout!, this.conePrepassLayout] }),
          vertex: { module: this.vertexModule!, entryPoint: "vertexMain" },
          fragment: { module, entryPoint: "fragmentMain", targets: [
            { format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.externalRadianceDepthFormat },
            { format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.packedSurfaceFormat },
            { format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.identityMediaFormat },
          ] },
          primitive: { topology: "triangle-list" },
          depthStencil: {
            format: SVO_GBUFFER_RENDER_TARGET_CONTRACT.hardwareDepthFormat,
            depthWriteEnabled: true,
            depthCompare: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthCompare,
          },
        }),
      ]);
      const bundle = {
        geometry: prepassGeometryPipeline,
        visibility: prepassVisibilityPipeline,
        shade: prepassShadePipeline,
        reduced: reducedPipeline,
      };
      this.conePipelineBundles.set(scale, bundle);
      return bundle;
    })();
    this.conePipelineCompiles.set(scale, compile);
    try {
      const bundle = await compile;
      if (scale === this.coneScale) {
        this.activateConePipelineBundle(scale, bundle);
      }
      await this.ensureSplitPipelines(scale);
    } finally {
      if (this.conePipelineCompiles.get(scale) === compile) this.conePipelineCompiles.delete(scale);
    }
  }

  async ensureConeLightingPrepass(): Promise<void> {
    if (this.coneScale === 1) return;
    await this.ensureConeLightingScale(this.coneScale);
    await this.coneScalePrewarm.ensure();
  }

  private ensureConePrepassTargets(): void {
    if (this.coneScale === 1 || !this.conePrepassLayout || !this.conePrepassVisibilityLayout
      || !this.conePrepassShadeLayout || !this.targetWidth || !this.targetHeight) return;
    const [width, height] = svoConePrepassSize(this.targetWidth, this.targetHeight, this.coneScale);
    if (this.conePrepassVisibility && this.conePrepassGeometry && this.conePrepassIdentity && this.conePrepassRadiance
      && this.conePrepassWidth === width && this.conePrepassHeight === height
      && (!this.conePrepassComputeLayout || (this.conePrepassBoundaryQueue && this.coneBoundaryCountSnapshot && this.coneDerivedFailureSnapshot
        && this.conePrepassComputeBindGroup))
      && (!this.worldGiCacheLayout || this.worldGiCacheBindGroup)
      && (!this.coneFanout || (this.coneFanoutReceiver && this.coneFanoutTemporary
        && this.coneFanoutWorkerBindGroup && this.coneFanoutReducerBindGroup))) return;
    this.releaseConePrepassTargets();
    const usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING;
    this.conePrepassVisibility = this.device.createTexture({
      label: "Sparse voxel cone-prepass packed visibility",
      size: [width, height],
      format: SVO_DRY_CONE_PREPASS_CONTRACT.visibilityFormat,
      usage,
    });
    this.conePrepassGeometry = this.device.createTexture({
      label: "Sparse voxel cone-prepass geometry",
      size: [width, height],
      format: SVO_DRY_CONE_PREPASS_CONTRACT.geometryFormat,
      usage,
    });
    this.conePrepassIdentity = this.device.createTexture({
      label: "Sparse voxel cone-prepass exact identity",
      size: [width, height],
      format: SVO_DRY_CONE_PREPASS_CONTRACT.identityFormat,
      usage,
    });
    this.conePrepassRadiance = this.device.createTexture({
      label: "Sparse voxel cone-prepass opaque radiance",
      size: [width, height],
      format: SVO_DRY_CONE_PREPASS_CONTRACT.radianceFormat,
      usage,
    });
    this.conePrepassVisibilityView = this.conePrepassVisibility.createView();
    this.conePrepassGeometryView = this.conePrepassGeometry.createView();
    this.conePrepassIdentityView = this.conePrepassIdentity.createView();
    this.conePrepassRadianceView = this.conePrepassRadiance.createView();
    if (this.coneFanout && this.coneFanoutFrameBuffer && this.coneFanoutWorkerLayout && this.coneFanoutReducerLayout) {
      this.coneFanoutReceiver = this.device.createTexture({
        label: "Sparse voxel cone fan-out full-precision receiver",
        size: [width, height],
        format: SVO_CONE_FANOUT_CONTRACT.receiverFormat,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
      });
      this.coneFanoutReceiverView = this.coneFanoutReceiver.createView();
      this.coneFanoutTemporary = this.device.createTexture({
        label: "Sparse voxel cone fan-out samples",
        size: [width, height, SVO_CONE_FANOUT_CONTRACT.layerCount],
        format: SVO_CONE_FANOUT_CONTRACT.temporaryFormat,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
      });
      this.coneFanoutTemporaryView = this.coneFanoutTemporary.createView({
        dimension: "2d-array",
        arrayLayerCount: SVO_CONE_FANOUT_CONTRACT.layerCount,
      });
      this.device.queue.writeBuffer(this.coneFanoutFrameBuffer, 0, packSvoConeFanoutFrame({
        width,
        height,
        lightCount: this.coneFanoutLightCount,
        secondaryLightSamples: false,
      }));
      this.coneFanoutWorkerBindGroup = this.device.createBindGroup({
        label: "Sparse voxel cone fan-out worker resources",
        layout: this.coneFanoutWorkerLayout,
        entries: [
          { binding: 0, resource: { buffer: this.coneFanoutFrameBuffer } },
          { binding: 1, resource: this.coneFanoutReceiverView },
          { binding: 2, resource: this.coneFanoutTemporaryView },
          { binding: 3, resource: this.conePrepassGeometryView },
        ],
      });
      this.coneFanoutReducerBindGroup = this.device.createBindGroup({
        label: "Sparse voxel cone fan-out reducer resources",
        layout: this.coneFanoutReducerLayout,
        entries: [
          { binding: 0, resource: { buffer: this.coneFanoutFrameBuffer } },
          { binding: 1, resource: this.coneFanoutTemporaryView },
          { binding: 2, resource: this.conePrepassVisibilityView },
        ],
      });
    }
    this.conePrepassBindGroup = this.device.createBindGroup({
      label: "Sparse voxel cone-prepass consumption",
      layout: this.conePrepassLayout,
      entries: [
        { binding: 0, resource: this.conePrepassVisibilityView },
        { binding: 1, resource: this.conePrepassGeometryView },
        { binding: 2, resource: this.conePrepassIdentityView },
        { binding: 3, resource: this.conePrepassRadianceView },
      ],
    });
    this.conePrepassVisibilityBindGroup = this.device.createBindGroup({
      label: "Sparse voxel cone-prepass visibility input",
      layout: this.conePrepassVisibilityLayout,
      entries: [
        { binding: 1, resource: this.conePrepassGeometryView },
        { binding: 2, resource: this.conePrepassIdentityView },
      ],
    });
    this.conePrepassShadeBindGroup = this.device.createBindGroup({
      label: "Sparse voxel cone-prepass shading input",
      layout: this.conePrepassShadeLayout,
      entries: [
        { binding: 0, resource: this.conePrepassVisibilityView },
        { binding: 1, resource: this.conePrepassGeometryView },
        { binding: 2, resource: this.conePrepassIdentityView },
      ],
    });
    if (this.worldGiCacheLayout && this.worldGiCacheBuffer && this.worldGiFrameBuffer) {
      this.worldGiCacheBindGroup = this.device.createBindGroup({
        label: "Sparse voxel persistent world GI cache resources",
        layout: this.worldGiCacheLayout,
        entries: [
          { binding: 7, resource: { buffer: this.worldGiCacheBuffer } },
          { binding: 8, resource: this.conePrepassRadianceView },
          { binding: 9, resource: { buffer: this.worldGiFrameBuffer } },
        ],
      });
    }
    if (this.conePrepassComputeLayout) {
      this.conePrepassBoundaryQueue = this.device.createBuffer({
        label: "Sparse voxel compact cone-boundary queue",
        size: 4 * (SVO_DRY_SILHOUETTE_REFINEMENT_CONTRACT.queueHeaderWords + this.targetWidth * this.targetHeight),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
      this.coneBoundaryCountSnapshot = this.device.createBuffer({
        label: "Sparse voxel compact cone-boundary count snapshot",
        size: Uint32Array.BYTES_PER_ELEMENT,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
      this.coneDerivedFailureSnapshot = this.device.createBuffer({
        label: "Sparse voxel compact derived-failure snapshot",
        size: 2 * Uint32Array.BYTES_PER_ELEMENT,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
      this.conePrepassComputeBindGroup = this.device.createBindGroup({
        label: "Sparse voxel compact cone-prepass output binding",
        layout: this.conePrepassComputeLayout,
        entries: [
          { binding: 4, resource: this.conePrepassVisibilityView },
          { binding: 5, resource: this.conePrepassGeometryView },
          { binding: 6, resource: this.conePrepassIdentityView },
          { binding: 7, resource: { buffer: this.conePrepassBoundaryQueue } },
          ...(this.coneFanout && this.coneFanoutReceiverView
            ? [{ binding: 8, resource: this.coneFanoutReceiverView }]
            : []),
        ],
      });
    }
    this.conePrepassWidth = width;
    this.conePrepassHeight = height;
    if (this.splitPipelineLattice) this.ensureLatticeTargets();
  }

  private releaseConePrepassTargets(): void {
    this.conePrepassBoundaryQueue?.destroy();
    this.coneBoundaryCountSnapshot?.destroy();
    this.coneDerivedFailureSnapshot?.destroy();
    this.coneFanoutReceiver?.destroy();
    this.coneFanoutTemporary?.destroy();
    this.conePrepassVisibility?.destroy();
    this.conePrepassGeometry?.destroy();
    this.conePrepassIdentity?.destroy();
    this.conePrepassRadiance?.destroy();
    this.conePrepassVisibility = undefined;
    this.conePrepassGeometry = undefined;
    this.conePrepassIdentity = undefined;
    this.conePrepassRadiance = undefined;
    this.conePrepassBoundaryQueue = undefined;
    this.coneBoundaryCountSnapshot = undefined;
    this.coneDerivedFailureSnapshot = undefined;
    this.coneFanoutReceiver = undefined;
    this.coneFanoutReceiverView = undefined;
    this.coneFanoutTemporary = undefined;
    this.coneFanoutTemporaryView = undefined;
    this.coneFanoutWorkerBindGroup = undefined;
    this.coneFanoutReducerBindGroup = undefined;
    this.conePrepassVisibilityView = undefined;
    this.conePrepassGeometryView = undefined;
    this.conePrepassIdentityView = undefined;
    this.conePrepassRadianceView = undefined;
    this.conePrepassBindGroup = undefined;
    this.conePrepassComputeBindGroup = undefined;
    this.conePrepassVisibilityBindGroup = undefined;
    this.conePrepassShadeBindGroup = undefined;
    this.worldGiCacheBindGroup = undefined;
    this.conePrepassWidth = 0;
    this.conePrepassHeight = 0;
  }

  private releaseVoxelLightCache(): void {
    this.voxelLightTexture?.destroy();
    this.voxelLightParamsBuffer?.destroy();
    this.voxelLightRequestBuffer?.destroy();
    this.voxelLightQueueBuffer?.destroy();
    this.voxelLightPageBuffer?.destroy();
    this.voxelLightTexture = undefined;
    this.voxelLightTextureView = undefined;
    this.voxelLightParamsBuffer = undefined;
    this.voxelLightRequestBuffer = undefined;
    this.voxelLightQueueBuffer = undefined;
    this.voxelLightPageBuffer = undefined;
    this.voxelLightConsumerBindGroup = undefined;
    this.voxelLightDemandBindGroup = undefined;
    this.voxelLightPopulateBindGroup = undefined;
    this.voxelLightPlan = undefined;
    this.voxelLightPageCount = 0;
    this.voxelLightActive = false;
    this.voxelLightExclusive = false;
  }

  private writeVoxelLightCacheParams(): void {
    if (!this.voxelLightParamsBuffer || !this.source?.nodeMipPyramid) return;
    // This cache stores only static solid visibility. dryLightVisibility
    // composes current-frame fluid optical depth after every solid exit,
    // including a cache hit, so attaching water must not disable reuse.
    const active = this.voxelLightUserEnabled && this.voxelLightPageCount > 0
      && (this.lightingOptions.coneTracingMode ?? DEFAULT_SVO_LIGHTING_OPTIONS.coneTracingMode) === "cones"
      && this.lightingOptions.shadowsEnabled;
    const exclusive = active && this.renderTuning.maximumShadedLights === 1
      && !this.lightingOptions.ambientOcclusionEnabled
      && !this.source.tetrahedralRadiance;
    this.voxelLightActive = active;
    this.voxelLightExclusive = exclusive;
    this.device.queue.writeBuffer(this.voxelLightParamsBuffer, 0, new Uint32Array([
      this.voxelLightPageCount,
      SVO_DRY_VOXEL_LIGHT_CACHE_CONTRACT.populationBudget,
      this.voxelLightEpoch,
      (active ? 1 : 0) | (exclusive ? 2 : 0),
      ...svoVoxelLightCacheShape(this.voxelLightPageCount),
      svoVoxelLightCacheShape(this.voxelLightPageCount).reduce((a,b)=>a*b,1)-1,
    ]));
  }

  private invalidateVoxelLightCache(): void {
    if (!this.voxelLightParamsBuffer) return;
    this.voxelLightEpoch = this.voxelLightEpoch >= 0xffff ? 1 : this.voxelLightEpoch + 1;
    this.writeVoxelLightCacheParams();
  }

  /**
   * Send the page each slot holds, where it is not the page the buffer has.
   *
   * The live plan keeps the buffer's own layout (x, y, z, level per slot) and
   * changes it in place, so it is compared as it stands and an edit sends the
   * quads of the slots it gave away; a sorted offline plan is packed first.
   */
  private publishVoxelLightPages(plan: NonNullable<SparseVoxelSceneRenderSource["nodeMipPyramid"]>["plan"]): void {
    if (!this.voxelLightPageBuffer) return;
    let pageWords = plan.slotPages;
    if (!pageWords) {
      pageWords = new Uint32Array(this.voxelLightPageCount * 4);
      for (const page of plan.pages) pageWords.set([...page.key.coordinate, page.key.level], page.slot * 4);
    }
    this.voxelLightPages.publish(this.device.queue, this.voxelLightPageBuffer, 0, pageWords.subarray(0, this.voxelLightPageCount * 4));
  }

  /**
   * Bring the cache to the scene's solids and first light.
   *
   * The page list follows the world's address plan. The tagged texture holds
   * a bounded working set, independent of world size; a hash collision falls
   * back to tracing. Resources are allocated when the plan or eligibility
   * changes, and never for an edit.
   * An edit voids what is cached by moving the epoch every texel is stamped
   * with, and sends the slots it gave to other pages.
   */
  private ensureVoxelLightCache(source: SparseVoxelSceneRenderSource | undefined, scene: SparseVoxelDrySceneData | undefined): void {
    const nodeMip = source?.nodeMipPyramid;
    const firstKind = scene?.lightRecords?.[24];
    if (this.experiments.voxelLightCache === false
      || !this.voxelLightConsumerLayout || !this.voxelLightDemandLayout || !this.voxelLightPopulateLayout) {
      this.releaseVoxelLightCache();
      return;
    }
    // A cache the user has switched off still allocated the full node-mip atlas
    // extent — 386 MB floored and around 2 GB unfloored at depth 3 — because
    // `setVoxelLightCacheEnabled(false)` only flipped a shader control word.
    // The smoke lane disables it before its fingerprint capture and was paying
    // for a texture it had just told the shader to ignore.
    //
    // Released through the ineligible arm rather than by skipping the
    // allocation: the bind groups have to survive, since the compiled pipeline
    // layout still declares group `splitGroup + 1` and `useSplit` requires it
    // (`voxelLightBindingsRequired` tracks the *build-time* experiment, not this
    // switch). Ineligible already means a 1x1x1 texture, four minimum buffers,
    // a zero page count, and `voxelLightActive == false` — the whole cost, gone,
    // with every binding still valid and no pipeline change.
    const eligible = Boolean(this.voxelLightUserEnabled && nodeMip?.plan.complete && nodeMip.pageTableReady
      && nodeMip.plan.residentPageCount > 0 && firstKind === SVO_LIGHT_KINDS.directional);
    this.voxelLightEpoch = this.voxelLightEpoch >= 0xffff ? 1 : this.voxelLightEpoch + 1;
    const plan = eligible ? nodeMip!.plan : undefined;
    if (this.voxelLightTexture && this.voxelLightPlan === plan) {
      if (plan) this.publishVoxelLightPages(plan);
      this.writeVoxelLightCacheParams();
      return;
    }
    this.releaseVoxelLightCache();
    this.voxelLightPlan = plan;
    // Sized by slots rather than by resident pages: slots are handed out from
    // a reserve and returned, so a resident page can sit past the page count.
    this.voxelLightPageCount = eligible ? nodeMip!.plan.slotCapacity : 0;
    this.voxelLightTexture = this.device.createTexture({
      label: `Sparse voxel directional-light visibility generation ${nodeMip?.generation ?? 0}`,
      // A tagged working-set cache, independent of the world's opacity atlas.
      size: svoVoxelLightCacheShape(this.voxelLightPageCount),
      dimension: "3d",
      format: SVO_DRY_VOXEL_LIGHT_CACHE_CONTRACT.format,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    });
    this.voxelLightTextureView = this.voxelLightTexture.createView({ dimension: "3d" });
    this.voxelLightParamsBuffer = this.device.createBuffer({ label: "Sparse voxel directional-light cache parameters", size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.voxelLightRequestBuffer = this.device.createBuffer({
      label: "Sparse voxel directional-light request bitset",
      size: Math.max(4, svoVoxelLightCacheShape(this.voxelLightPageCount).reduce((a,b)=>a*b,1) / 8),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.voxelLightQueueBuffer = this.device.createBuffer({
      label: "Sparse voxel directional-light population queue",
      size: SVO_DRY_VOXEL_LIGHT_CACHE_CONTRACT.queueHeaderWords * 4
        + SVO_DRY_VOXEL_LIGHT_CACHE_CONTRACT.populationBudget * SVO_DRY_VOXEL_LIGHT_CACHE_CONTRACT.queueEntryWords * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    this.voxelLightPageBuffer = this.device.createBuffer({
      label: "Sparse voxel directional-light virtual pages",
      size: Math.max(16, this.voxelLightPageCount * 16),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.voxelLightPages = new PublishedWords();
    if (plan) this.publishVoxelLightPages(plan);
    this.writeVoxelLightCacheParams();
    this.voxelLightConsumerBindGroup = this.device.createBindGroup({ label: "Sparse voxel directional-light cache consumer", layout: this.voxelLightConsumerLayout, entries: [
      { binding: 0, resource: this.voxelLightTextureView },
      { binding: 1, resource: { buffer: this.voxelLightParamsBuffer } },
    ] });
    this.voxelLightDemandBindGroup = this.device.createBindGroup({ label: "Sparse voxel directional-light cache demand", layout: this.voxelLightDemandLayout, entries: [
      { binding: 0, resource: this.voxelLightTextureView },
      { binding: 1, resource: { buffer: this.voxelLightParamsBuffer } },
      { binding: 3, resource: { buffer: this.voxelLightRequestBuffer } },
      { binding: 4, resource: { buffer: this.voxelLightQueueBuffer } },
    ] });
    this.voxelLightPopulateBindGroup = this.device.createBindGroup({ label: "Sparse voxel directional-light cache population", layout: this.voxelLightPopulateLayout, entries: [
      { binding: 1, resource: { buffer: this.voxelLightParamsBuffer } },
      { binding: 2, resource: this.voxelLightTextureView },
      { binding: 4, resource: { buffer: this.voxelLightQueueBuffer } },
      { binding: 5, resource: { buffer: this.voxelLightPageBuffer } },
    ] });
  }

  /** Attach only the mutable SVO acceleration source. Scene content publishes independently. */
  setSource(source: SparseVoxelSceneRenderSource | undefined): void {
    if (source === this.source) {
      if (this.boundRadiance !== source?.tetrahedralRadiance) {
        this.updateTetrahedralRadianceBlackPages(source?.tetrahedralRadiance);
        this.rebuild();
      }
      // A warm world-scale re-seed retains the sparse buffers but republishes
      // their metre mapping on the same source object. Refresh the uniforms
      // rather than treating object identity as proof that nothing changed.
      if (source && this.scene && canEncodeSparseVoxelDryScene(source, this.scene)) {
        this.worldGiCacheDirty = true;
        this.latticeGeneration = (this.latticeGeneration + 1) >>> 0;
        this.writeParams(source, this.scene);
      }
      return;
    }
    this.pickingFrameToken += 1;
    this.lastPickingTarget = undefined;
    this.worldGiCacheDirty = true;
    this.latticeGeneration = (this.latticeGeneration + 1) >>> 0;
    this.rasterAo?.invalidateVisibility();
    const oldStructural = this.source?.structural;
    const newStructural = source?.structural;
    const structuralChanged = oldStructural?.structure.buffer !== newStructural?.structure.buffer
      || oldStructural?.structure.offset !== newStructural?.structure.offset
      || oldStructural?.scenePayload.buffer !== newStructural?.scenePayload.buffer
      || oldStructural?.scenePayload.offset !== newStructural?.scenePayload.offset;
    this.source = source;
    if (this.surfaceMeshState && structuralChanged) {
      // A different structural arena means different leaf slots: every cached
      // brick range is void, so the mesh starts over from a first build.
      this.resetSurfaceMeshState();
      this.ensureSurfaceMeshWork();
    }
    this.ensureVoxelLightCache(source, this.scene);
    this.updateTetrahedralRadianceBlackPages(source?.tetrahedralRadiance);
    this.rebuild();
  }

  /** Refresh imported draw resources only when their membership or source changes. */
  private publishImportedSurfaces(scene: SparseVoxelDrySceneData): void {
    this.sampledVolumePrimitiveIndices = [];
    const instances: typeof this.importedSurfaceInstances = [];
    let geometryChanged = false;
    const fieldBase = SVO_DRY_SCENE_ARENA_LAYOUT.fieldProgramOffsetBytes / 4;
    for (let i = 0; i < scene.primitiveRecords.length / SVO_PRIMITIVE_RECORD_WORDS; i++) {
      const at = i * SVO_PRIMITIVE_RECORD_WORDS;
      if (scene.primitiveRecords[at + 3] !== SVO_PRIMITIVE_KINDS.fieldProgram) continue;
      const offset = scene.primitiveRecords[at + 13]! - fieldBase;
      if (scene.fieldProgramBlocks?.[offset] === SVO_SAMPLED_VOLUME_TAG) {
        this.sampledVolumePrimitiveIndices.push(i);
        if (this.experiments.surfaceMesh) {
          const asset = Object.keys(MESH_ASSETS)[scene.fieldProgramBlocks[offset + 3]! - 1]!;
          const volume = meshAssetVolume(asset);
          const held = this.importedSurfaceMeshes.get(asset);
          if (held?.volume !== volume) {
            geometryChanged = true;
            held?.vertices.destroy(); held?.indices.destroy();
            const surface = meshVolumeSurface(volume);
            const vertices = this.device.createBuffer({ label: `${asset} native surface vertices`, size: Math.max(4, surface.positions.byteLength), usage: GPUBufferUsage.VERTEX | GPUBufferUsage.STORAGE, mappedAtCreation: true });
            const indices = this.device.createBuffer({ label: `${asset} native surface indices`, size: Math.max(4, surface.indices.byteLength), usage: GPUBufferUsage.INDEX | GPUBufferUsage.STORAGE, mappedAtCreation: true });
            new Float32Array(vertices.getMappedRange()).set(surface.positions); vertices.unmap();
            new Uint32Array(indices.getMappedRange()).set(surface.indices); indices.unmap();
            this.importedSurfaceMeshes.set(asset, { volume, vertices, indices, count: surface.levels[0]!.count, levels: surface.levels, clusters: surface.clusters, radius: Math.hypot(...volume.header.dimensions.map(v => v * volume.header.cellSize / 2)) });
          }
          instances.push({ index: i, asset });
        }
      }
    }
    // Poses and materials live in the scene arena. These records depend only
    // on primitive membership and immutable source geometry, so edits to the
    // rest of the scene keep the buffers, bind group and draw bundle intact.
    const membershipChanged = instances.length !== this.importedSurfaceInstances.length
      || instances.some((instance, i) => instance.index !== this.importedSurfaceInstances[i]!.index
        || instance.asset !== this.importedSurfaceInstances[i]!.asset);
    if (!geometryChanged && !membershipChanged
      && (!instances.length || !this.importedSurfaceLodLayout || this.importedSurfaceLodGroup)) return;
    this.importedSurfaceInstances = instances;
    this.importedShadowGroups=[];
    if(this.rasterAo&&this.experiments.nativeAssetShadows!==false){
      this.rasterAo.invalidateNativeGeometry();
      this.rasterAo.setNativeCasters([],new Uint32Array());
      if(instances.length){
        const shadows=importedSurfaceShadowInstances(instances,asset=>this.importedSurfaceMeshes.get(asset)!.radius);
        this.importedShadowGroups=shadows.groups;
        this.rasterAo.setNativeCasters(shadows.groups.map(group=>{
          const mesh=this.importedSurfaceMeshes.get(group.asset)!,level=mesh.levels[0]!;
          return {...group,indexCount:level.count,firstIndex:level.first,clusters:mesh.clusters,vertices:mesh.vertices,indices:mesh.indices};
        }),shadows.records);
      }
    }
    if (!instances.length) {
      this.importedSurfaceLodRecords?.destroy(); this.importedSurfaceDrawArgs?.destroy();
      this.importedSurfaceInstanceIds?.destroy(); this.importedSurfaceGroupRecords?.destroy();
      this.importedSurfaceLodRecords = undefined; this.importedSurfaceDrawArgs = undefined;
      this.importedSurfaceLodGroup = undefined;
      this.importedSurfaceInstanceIds = undefined; this.importedSurfaceGroupRecords = undefined;
      this.importedSurfaceGroups = [];
      return;
    }
    if (this.importedSurfaceLodLayout) {
      const plan = planImportedSurfaceGroups(this.importedSurfaceInstances, asset => this.importedSurfaceMeshes.get(asset)!.levels);
      this.importedSurfaceGroups = plan.groups;
      const words = new Uint32Array(this.importedSurfaceInstances.length * 32), floats = new Float32Array(words.buffer);
      this.importedSurfaceInstances.forEach(({ index, asset }, i) => {
        const mesh = this.importedSurfaceMeshes.get(asset)!;const at=i*32;
        words[at]=index;words[at+1]=mesh.levels.length;floats[at+2]=mesh.radius;words[at+3]=plan.firstGroupByAsset.get(asset)!;
        mesh.levels.forEach((level,j)=>{const p=at+4+j*4;words[p]=level.first;words[p+1]=level.count;floats[p+2]=level.error;});
      });
      this.importedSurfaceLodRecords?.destroy(); this.importedSurfaceDrawArgs?.destroy();
      this.importedSurfaceInstanceIds?.destroy(); this.importedSurfaceGroupRecords?.destroy();
      this.importedSurfaceLodRecords = this.device.createBuffer({ size: words.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX, mappedAtCreation: true });
      new Uint32Array(this.importedSurfaceLodRecords.getMappedRange()).set(words);this.importedSurfaceLodRecords.unmap();
      const batched = this.experiments.importedSurfaceBatching !== false;
      this.importedSurfaceDrawArgs = this.device.createBuffer({ label: "Native asset draw-group arguments", size: (batched ? plan.groups.length : instances.length) * 20, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT });
      this.importedSurfaceInstanceIds = this.device.createBuffer({ label: "Native asset compact instance IDs", size: (batched ? plan.instanceCapacity : instances.length) * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX });
      const groupWords = new Uint32Array(plan.groups.length * 4);
      plan.groups.forEach((batch, i) => groupWords.set([batch.count, batch.first, batch.instanceOffset, batch.capacity], i * 4));
      this.importedSurfaceGroupRecords = this.device.createBuffer({ label: "Native asset immutable draw groups", size: groupWords.byteLength, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
      new Uint32Array(this.importedSurfaceGroupRecords.getMappedRange()).set(groupWords); this.importedSurfaceGroupRecords.unmap();
      this.importedSurfaceLodGroup = this.device.createBindGroup({ layout: this.importedSurfaceLodLayout, entries: [
        {binding:80,resource:{buffer:this.importedSurfaceLodRecords}},{binding:81,resource:{buffer:this.importedSurfaceDrawArgs}},
        {binding:82,resource:{buffer:this.importedSurfaceInstanceIds}},{binding:83,resource:{buffer:this.importedSurfaceGroupRecords}},
      ] });
    }
  }

  /** Finest asset meshes cast independently of the camera's compact LOD list. */
  private readonly drawImportedShadows = (pass: GPURenderPassEncoder, layer: number, cutPipeline?: GPURenderPipeline, cachedPipeline?: GPURenderPipeline): void => {
    if (!this.importedShadowGroups.length) return;
    this.rasterAo?.drawNativeCasters(pass, layer, index => {
      const mesh = this.importedSurfaceMeshes.get(this.importedShadowGroups[index]!.asset)!;
      pass.setVertexBuffer(0, mesh.vertices); pass.setIndexBuffer(mesh.indices, "uint32");
    });
    const cuts = this.sculptSubstrate?.proxyCount ?? this.scene?.sculptCuts?.[0] ?? 0;
    if (cuts && cutPipeline) {
      if (this.sculptWallMeshEnabled && cachedPipeline && this.sculptWallMesh && this.sculptWallBuild) { pass.setPipeline(cachedPipeline); this.sculptWallMesh.draw(pass); }
      else { pass.setPipeline(cutPipeline); pass.draw(36, cuts); }
    }
  };

  /**
   * Publish one complete renderer generation into fixed-capacity arenas.
   * Validation happens before the first queue write, so overflow or malformed
   * input retains the preceding complete scene instead of exposing a partial
   * update.
   *
   * Each arena region is written where it differs from what it holds. An array
   * that is the one last published is already in its region and is not read;
   * any other is compared with the host's copy and only the runs that differ
   * are sent. What a publication invalidates follows from what moved: a solid
   * restarts the mesh, the pick target and cached light visibility, a light
   * that turned restarts visibility alone, and a material restarts neither.
   */
  publishScene(scene: SparseVoxelDrySceneData): boolean {
    const source = this.source;
    if (!canEncodeSparseVoxelDryScene(source, scene)) return false;
    const requiredArenaBytes = Math.max(SVO_DRY_SCENE_ARENA_LAYOUT.sizeBytes,
      SVO_DRY_SCENE_ARENA_LAYOUT.fieldProgramOffsetBytes + (scene.fieldProgramBlocks?.byteLength ?? 0));
    const arenaGrew = requiredArenaBytes > this.sceneArenaBuffer.size;
    if (arenaGrew) {
      if (requiredArenaBytes > this.device.limits.maxStorageBufferBindingSize) throw new RangeError("Imported scene field arena exceeds GPU storage limit");
      const previousArena = this.sceneArenaBuffer;
      this.sceneArenaBuffer = this.device.createBuffer({ label: "Live authored scene with sampled fields",
        size: requiredArenaBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
      const encoder = this.device.createCommandEncoder();
      encoder.copyBufferToBuffer(previousArena, 0, this.sceneArenaBuffer, 0, previousArena.size);
      this.device.queue.submit([encoder.finish()]);
      previousArena.destroy();
    }
    const previousSurfaceTextureView = this.surfaceTextures.view;
    this.surfaceTextures.publish(scene.surfaceTextureAtlas);
    const surfaceTextureBindingChanged = previousSurfaceTextureView !== this.surfaceTextures.view;
    const previous = this.scene;
    // The scene's arrays are what the arena holds, re-posed or not: a publisher
    // that changes a primitive hands over new ones or says which records moved.
    const primitivesHeld = previous !== undefined && this.primitiveCandidateArena !== undefined
      && scene.primitiveRecords === previous.primitiveRecords
      && scene.primitiveCandidates === previous.primitiveCandidates;
    const primitiveArena = primitivesHeld
      ? this.primitiveCandidateArena!
      : packSvoPrimitiveCandidateArena(scene.primitiveRecords, scene.primitiveCandidates);
    if (primitiveArena.packedRecords.byteLength > SVO_PRIMITIVE_CANDIDATE_ARENA_SIZE_BYTES) throw new RangeError("Live scene primitive arena capacity exceeded");
    if (scene.materialRecords.byteLength > SVO_DRY_SCENE_MATERIAL_ARENA_SIZE_BYTES) throw new RangeError("Live scene material arena capacity exceeded");
    const lightingArena = packSparseVoxelDrySceneLightingArena(scene);

    const queue = this.device.queue;
    let analyticBytes = 0;
    if (!primitivesHeld) {
      // The arena on the device is the last one packed, re-posed in place by
      // `publishPrimitiveArena`; a successor of the same length is diffed
      // against it, and one of another length replaces it.
      const held = this.primitiveCandidateArena?.packedRecords;
      analyticBytes += held && held.length === primitiveArena.packedRecords.length
        ? uploadChangedWords(queue, this.sceneArenaBuffer, SVO_DRY_SCENE_ARENA_LAYOUT.primitiveOffsetBytes, held, primitiveArena.packedRecords)
        : (queue.writeBuffer(this.sceneArenaBuffer, SVO_DRY_SCENE_ARENA_LAYOUT.primitiveOffsetBytes, primitiveArena.packedRecords),
          primitiveArena.packedRecords.byteLength);
    }
    if (!previous || scene.materialRecords !== previous.materialRecords) {
      this.publishedMaterials.publish(queue, this.sceneArenaBuffer, SVO_DRY_SCENE_ARENA_LAYOUT.materialOffsetBytes, scene.materialRecords);
    }
    // A block left behind by the previous scene would be resolved by a new
    // scene's cluster record and grow the wrong packing inside its lobe, so a
    // scene with fewer blocks, or none, clears the ones it does not publish.
    // Zeroes are the "not resolved" encoding.
    if (!previous || scene.clusterBlocks !== previous.clusterBlocks) {
      analyticBytes += this.publishedClusters.publish(queue, this.sceneArenaBuffer,
        SVO_DRY_SCENE_ARENA_LAYOUT.clusterOffsetBytes, scene.clusterBlocks ?? NO_PUBLISHED_WORDS);
    }
    // The same for tapes: one left behind is a block a new scene's record can
    // resolve, and it would draw that scene's shape at this one's transform.
    if (!previous || scene.fieldProgramBlocks !== previous.fieldProgramBlocks) {
      analyticBytes += this.publishedFieldPrograms.publish(queue, this.sceneArenaBuffer,
        SVO_DRY_SCENE_ARENA_LAYOUT.fieldProgramOffsetBytes, scene.fieldProgramBlocks ?? NO_PUBLISHED_WORDS);
    }
    if (!previous || scene.sculptCuts !== previous.sculptCuts) {
      if (this.sculptSubstrate) {
        this.sculptSubstrate.publish(this.sceneArenaBuffer, SVO_DRY_SCENE_ARENA_LAYOUT.sculptCutOffsetBytes, scene.sculptCuts ?? new Uint32Array(4));
        analyticBytes += 4;
      } else analyticBytes += this.publishedSculptCuts.publish(queue, this.sceneArenaBuffer,
        SVO_DRY_SCENE_ARENA_LAYOUT.sculptCutOffsetBytes, scene.sculptCuts ?? NO_PUBLISHED_WORDS);
    }
    if (lightingArena) this.publishedLighting.publish(queue, this.lightingBuffer, 0, lightingArena);

    const solidsMoved = !previous || scene.voxelGeometryRevision === undefined
      || scene.voxelGeometryRevision !== previous.voxelGeometryRevision
      || scene.flatVoxelNormals !== previous.flatVoxelNormals || analyticBytes > 0;
    if (solidsMoved) {
      // Host publication is known now; waiting for the periodic GPU diagnostic
      // leaves a formerly-ready mesh rebuilding at one batch for up to 30 frames.
      // GPU revision checks remain authoritative and completed builds do no work.
      if (this.surfaceMeshStatus) {
        this.surfaceMeshBuildPresentations = surfaceMeshRampOnPublication(this.surfaceMeshStatus, this.surfaceMeshBuildPresentations);
        this.surfaceMeshStatus = { ...this.surfaceMeshStatus, state: "pending", buildPhase: "extracting" };
      }
      this.pickingFrameToken += 1;
      this.lastPickingTarget = undefined;
    }
    // A publication that reaches here differs from the last in something the
    // cones read: a solid, a light, a light count or a published record.
    this.rasterAo?.invalidateVisibility();
    this.worldGiCacheDirty = true;
    this.latticeGeneration = (this.latticeGeneration + 1) >>> 0;
    this.primitiveDirtyBounds = [];
    const backdropTerrainBefore = this.backdropTerrainRequested();
    const latticeBefore = this.latticeVisibilityRequested(this.coneScale, this.lightingOptions.globalIlluminationEnabled === true);
    this.scene = scene;
    this.writeSurfaceMeshHostWords();
    this.primitiveCount = primitiveArena.primitiveCount;
    this.publishImportedSurfaces(scene);
    if (this.shadingPath === "split" && (backdropTerrainBefore !== this.backdropTerrainRequested()
      || latticeBefore !== this.latticeVisibilityRequested(this.coneScale, this.lightingOptions.globalIlluminationEnabled === true))) {
      this.requestSpecializedSplitVariant();
    }
    this.writeScenePrimitiveOverflowPublication();
    this.primitiveCandidateArena = primitiveArena;
    // Cached visibility is of the sun through the solids. Either moving voids
    // it; a light's colour or strength, or a material, does not.
    if (solidsMoved || previous.lightRecords?.[24] !== scene.lightRecords?.[24]) this.ensureVoxelLightCache(source, scene);
    else if (lightGeometryMoved(previous.lightRecords, scene.lightRecords)) this.invalidateVoxelLightCache();
    const coneFanoutLightCount = Math.min(
      scene.lightRecords ? scene.lightRecords.byteLength / SVO_LIGHT_RECORD_STRIDE_BYTES : 1,
      SVO_CONE_FANOUT_CONTRACT.maximumLights,
    );
    if (coneFanoutLightCount !== this.coneFanoutLightCount || !previous) {
      this.coneFanoutLightCount = coneFanoutLightCount;
      if (this.coneFanoutFrameBuffer && this.conePrepassWidth && this.conePrepassHeight) {
        queue.writeBuffer(this.coneFanoutFrameBuffer, 0, packSvoConeFanoutFrame({
          width: this.conePrepassWidth,
          height: this.conePrepassHeight,
          lightCount: this.coneFanoutLightCount,
          secondaryLightSamples: false,
        }));
      }
    }
    if (!previous || scene.clusterBlocks !== previous.clusterBlocks || !primitivesHeld) warnOnUnresolvedClusters(scene);
    this.writeParams(source!, scene);
    // Includes the specialized primary groups; World queries receive this
    // current scene bind group at encode time. An atlas may change without
    // growing any scene arena or changing imported mesh membership.
    if (!this.bindGroup || arenaGrew || surfaceTextureBindingChanged) this.rebuild();
    return true;
  }

  /**
   * Materializes the source owner's exact black-slot set as a sampled bit
   * plane. It changes with a completed radiance generation, never with the
   * camera, so ordinary frames do no uploads or allocation work.
   */
  private updateTetrahedralRadianceBlackPages(
    radiance: SparseVoxelSceneRenderSource["tetrahedralRadiance"],
  ): void {
    this.boundRadiance = radiance;
    this.tetrahedralRadianceBlackPages?.destroy();
    this.tetrahedralRadianceBlackPages = undefined;
    this.tetrahedralRadianceBlackPagesView = undefined;
    if (!radiance?.blackSlots?.size || radiance.plan.residentPageCount === 0) return;
    const flags = new Uint32Array(radiance.plan.slotCapacity);
    for (const slot of radiance.blackSlots) {
      if (slot >= 0 && slot < flags.length) flags[slot] = 1;
    }
    const texture = this.device.createTexture({
      label: `Sparse voxel tetrahedral-radiance black pages generation ${radiance.generation}`,
      size: [flags.length, 1],
      format: "r32uint",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.device.queue.writeTexture(
      { texture },
      flags,
      { bytesPerRow: flags.byteLength },
      [flags.length, 1],
    );
    this.tetrahedralRadianceBlackPages = texture;
    this.tetrahedralRadianceBlackPagesView = texture.createView();
  }

  /** Hot-publish a complete primitive generation and its exact BVH in place. */
  publishPrimitiveArena(
    records: Uint32Array<ArrayBuffer>,
    candidates: SvoPrimitiveCandidatePublication,
    renderRevision: number,
    change: SvoDryPrimitiveArenaChange,
  ): boolean {
    if (!this.scene || !this.source || !records.byteLength) return false;
    if (!Number.isSafeInteger(renderRevision) || renderRevision < 1 || renderRevision > 0xffff_ffff) throw new RangeError("Live scene render revision must be a positive uint32");
    for (const bounds of change.dirtyBounds) {
      if (bounds.minimum.some((value) => !Number.isFinite(value)) || bounds.maximum.some((value) => !Number.isFinite(value))
        || bounds.minimum.some((value, axis) => value > bounds.maximum[axis])) {
        throw new RangeError("Live scene dirty bounds must be finite ordered AABBs");
      }
    }
    const incremental = change.dirtyPrimitiveIndices !== undefined
      && change.dirtyCandidateNodeIndices !== undefined
      && this.primitiveCandidateArena?.primitiveCount === candidates.primitiveCount
      && this.primitiveCandidateArena.candidateNodeCount === candidates.nodes.length
      && records.byteLength === candidates.primitiveCount * SVO_PRIMITIVE_RECORD_STRIDE_BYTES;
    let arena = this.primitiveCandidateArena;
    if (incremental && arena) {
      const uploadRecords = (indices: readonly number[], source: Uint32Array<ArrayBuffer>, arenaRecordBase: number): void => {
        const ordered = [...new Set(indices)].sort((left, right) => left - right);
        for (const index of ordered) {
          if (!Number.isSafeInteger(index) || index < 0 || index >= source.length / SVO_PRIMITIVE_RECORD_WORDS) {
            throw new RangeError("Live scene dirty primitive-arena index is invalid");
          }
          const sourceWord = index * SVO_PRIMITIVE_RECORD_WORDS;
          const arenaWord = (arenaRecordBase + index) * SVO_PRIMITIVE_RECORD_WORDS;
          const record = source.subarray(sourceWord, sourceWord + SVO_PRIMITIVE_RECORD_WORDS);
          arena!.packedRecords.set(record, arenaWord);
          this.device.queue.writeBuffer(this.sceneArenaBuffer,
            SVO_DRY_SCENE_ARENA_LAYOUT.primitiveOffsetBytes + arenaWord * Uint32Array.BYTES_PER_ELEMENT,
            record);
        }
      };
      uploadRecords(change.dirtyPrimitiveIndices!, records, 0);
      uploadRecords(change.dirtyCandidateNodeIndices!, candidates.packedRecords, candidates.primitiveCount);
    } else {
      arena = packSvoPrimitiveCandidateArena(records, candidates);
      if (arena.packedRecords.byteLength > SVO_PRIMITIVE_CANDIDATE_ARENA_SIZE_BYTES) throw new RangeError("Live scene primitive arena capacity exceeded");
      this.device.queue.writeBuffer(this.sceneArenaBuffer, SVO_DRY_SCENE_ARENA_LAYOUT.primitiveOffsetBytes, arena.packedRecords);
    }
    this.primitiveCount = arena.primitiveCount;
    this.writeScenePrimitiveOverflowPublication();
    this.primitiveCandidateArena = arena;
    this.scene = { ...this.scene, renderRevision, primitiveRecords: records, primitiveCandidates: candidates };
    this.sculptWallSourceKey = undefined;
    this.writeParams(this.source, this.scene);
    this.pickingFrameToken += 1;
    this.lastPickingTarget = undefined;
    this.primitiveDirtyBounds = change.dirtyBounds;
    const invalidation = svoDryPrimitiveArenaCacheInvalidation(change);
    if (invalidation.worldGi) this.worldGiCacheDirty = true;
    if (invalidation.directionalVisibility) this.invalidateVoxelLightCache();
    return true;
  }

  /** Enable finished-image visibility effects without rebuilding scene-owned resources. */
  /**
   * Which stages this pipeline must not encode.
   *
   * Deliberately not folded into `setLightingOptions`: nothing here changes a
   * shader, a bind group or a bundle, so it must not reach the code that
   * rebuilds them. It does invalidate every cached frame — a reused G-buffer
   * was traced under the previous set and would silently answer for it.
   */
  setDisabledStages(disabled: DisabledRenderStages): void {
    if (disabledRenderStagesEqual(this.disabledStages, disabled)) return;
    // The world-GI cache is persistent and world-keyed, so entries survive
    // everything except an explicit clear. Withholding the pass that fills it,
    // or the primary that decides which keys get queried, leaves entries that
    // describe a frame this pipeline is no longer drawing.
    const staleWorldGi = this.disabledStages.has("primary-traversal") !== disabled.has("primary-traversal");
    const entrySeedMoved = this.disabledStages.has("primary-entry-prepass") !== disabled.has("primary-entry-prepass");
    this.disabledStages = new Set(disabled);
    if (staleWorldGi) this.worldGiCacheDirty = true;
    // The seed plane's "no voxel leaf on this ray" is a proof of absence the
    // prepass earns by drawing every leaf, so a plane left behind by the last
    // frame that ran it is not a stale answer — it is a wrong one, read as
    // legal. The fragment has to learn the pass is gone before it reads it.
    if (entrySeedMoved) this.writePrimaryEntryParams();
  }

  /**
   * Whether an overlay will read this frame's packed-surface and identity-media
   * planes. Sampled every frame beside the disabled stages; a change selects
   * an already-compiled target variant and rebuilds the cached draw bundle.
   *
   * Split lighting reads the geometry and opaque-identity planes. Rigid-body
   * picking, stage overlays and optional seam closure need the other planes.
   * Without these consumers the mesh uses pipelines with those targets omitted;
   * the profiling reference retains them with discard stores. Picking with no
   * bodies is always a miss, so it needs no plane.
   */
  setIdentityPlanesInspected(inspected: boolean): void {
    this.identityPlanesInspected = inspected;
  }

  setLightingOptions(options: SparseVoxelDrySceneLightingOptions): void {
    const { coneTracingMode } = resolveSvoPipelineComposition({ coneTracingMode: options.coneTracingMode });
    if (coneTracingMode === "raster-ao" && !this.rasterAo) throw new Error("Raster + AO must be selected when constructing the production renderer");
    // Leaving `cones` collapses to the full-resolution inline/split path: with
    // the effective scale forced to 1, encode() never runs the reduced
    // prepass, compact cone visibility, sample fan-out, or world-GI cache
    // passes, and writeParams withholds every cone-dependent flag.
    const coneLightingScale = coneTracingMode === "cones" ? (options.coneLightingScale ?? 1) : 1;
    const surfaceTexturesEnabled = options.surfaceTexturesEnabled !== false;
    const nativeAmbientOcclusionEnabled = options.nativeAmbientOcclusionEnabled === true;
    const silhouetteRefinementEnabled = options.silhouetteRefinementEnabled === true;
    // Exact/off visibility has no cone GI producer either. Preserve the user's
    // requested setting in the UI, but never compile or advertise an absent gather.
    const globalIlluminationEnabled = coneTracingMode === "cones" && options.globalIlluminationEnabled === true;
    const voxelSpecularReflectionsEnabled = options.voxelSpecularReflectionsEnabled === true;
    const voxelSpecularSteps = Number.isFinite(options.voxelSpecularSteps) ? Math.max(1,Math.min(512,Math.round(options.voxelSpecularSteps!))) : 128;
    // Opt-in, unlike every other lighting flag here: the cache is off unless
    // this frame asked for it by name.
    const worldGiCacheEnabled = options.worldGiCacheEnabled === true;
    // Opt-out: the lattice is the product default wherever it is capable.
    const latticeVisibilityEnabled = options.latticeVisibilityEnabled !== false;
    const previousConeTracingMode = this.lightingOptions.coneTracingMode ?? DEFAULT_SVO_LIGHTING_OPTIONS.coneTracingMode;
    const previousGlobalIllumination = this.lightingOptions.globalIlluminationEnabled === true;
    const previousWorldGiCache = this.lightingOptions.worldGiCacheEnabled === true;
    const previousLatticeVisibility = this.lightingOptions.latticeVisibilityEnabled !== false;
    if (options.shadowsEnabled === this.lightingOptions.shadowsEnabled
      && surfaceTexturesEnabled === (this.lightingOptions.surfaceTexturesEnabled !== false)
      && nativeAmbientOcclusionEnabled === (this.lightingOptions.nativeAmbientOcclusionEnabled === true)
      && options.ambientOcclusionEnabled === this.lightingOptions.ambientOcclusionEnabled
      && silhouetteRefinementEnabled === this.silhouetteRefinementEnabled
      && coneTracingMode === previousConeTracingMode
      && globalIlluminationEnabled === previousGlobalIllumination
      && voxelSpecularReflectionsEnabled === (this.lightingOptions.voxelSpecularReflectionsEnabled === true)
      && voxelSpecularSteps === (this.lightingOptions.voxelSpecularSteps ?? 128)
      && worldGiCacheEnabled === previousWorldGiCache
      && latticeVisibilityEnabled === previousLatticeVisibility
      && coneLightingScale === this.coneScale) return;
    // Turning the cache back on must not resume against entries gathered under
    // the lighting of whichever frame last filled it.
    const invalidateWorldGi = nativeAmbientOcclusionEnabled !== (this.lightingOptions.nativeAmbientOcclusionEnabled === true)
      || surfaceTexturesEnabled !== (this.lightingOptions.surfaceTexturesEnabled !== false)
      || options.ambientOcclusionEnabled !== this.lightingOptions.ambientOcclusionEnabled
      || coneTracingMode !== previousConeTracingMode
      || globalIlluminationEnabled !== previousGlobalIllumination
      || worldGiCacheEnabled !== previousWorldGiCache;
    this.lightingOptions = { shadowsEnabled: options.shadowsEnabled, ambientOcclusionEnabled: options.ambientOcclusionEnabled,
      nativeAmbientOcclusionEnabled, surfaceTexturesEnabled, silhouetteRefinementEnabled, coneTracingMode, globalIlluminationEnabled, worldGiCacheEnabled, latticeVisibilityEnabled,
      voxelSpecularReflectionsEnabled, voxelSpecularSteps };
    this.silhouetteRefinementEnabled = silhouetteRefinementEnabled;
    this.coneScale = coneLightingScale;
    this.requestedBundleFailure = undefined;
    this.requestedBundleResourceFailure = undefined;
    this.writeVoxelLightCacheParams();
    if (invalidateWorldGi) this.worldGiCacheDirty = true;
    if (coneLightingScale !== 1) {
      const coneBundle = this.conePipelineBundles.get(coneLightingScale);
      if (coneBundle) this.activateConePipelineBundle(coneLightingScale, coneBundle);
      const splitBundle = this.splitPipelineBundles.get(this.currentSplitVariantKey(coneLightingScale));
      if (splitBundle) this.activateSplitPipelineBundle(coneLightingScale, splitBundle);
    }
    if (this.source && this.scene && canEncodeSparseVoxelDryScene(this.source, this.scene)) {
      this.writeParams(this.source, this.scene);
    }
    const retainFailure = (error: unknown) => {
      if (this.coneScale !== coneLightingScale) return;
      const reason = error instanceof Error ? error.message : String(error);
      this.requestedBundleFailure = {
        scale: coneLightingScale,
        detail: `Requested SVO presentation bundle at scale ${coneLightingScale} failed: ${reason}`,
      };
    };
    // Both arms also re-request the split bundle, which is keyed by scale, GI
    // capability AND visibility source: a flip compiles the specialised
    // variant while the stale-but-correct bundle keeps rendering until it
    // activates, and encode follows whichever bundle is active.
    if (coneLightingScale !== 1) void this.ensureConeLightingPrepass().catch(retainFailure);
    else if (this.shadingPath === "split") void this.ensureSplitPipelines(1).catch(retainFailure);
  }

  get silhouetteRefinementStatus(): SvoSilhouetteRefinementStatus {
    if (this.shadingPath === "inline") {
      return { state: "not-applicable", detail: "Primary seam closure requires split shading" };
    }
    if (!this.silhouetteRefinementEnabled) return { state: "disabled" };
    if (this.requestedBundleFailure?.scale === this.coneScale) return { state: "failed", detail: this.requestedBundleFailure.detail };
    if (this.requestedBundleResourceFailure) return { state: "failed", detail: this.requestedBundleResourceFailure };
    if (this.splitPipelineCompiles.has(this.currentSplitVariantKey(this.coneScale)) || this.splitPipelineScale !== this.coneScale) {
      return { state: "compiling", detail: `Preparing split presentation bundle at scale ${this.coneScale}` };
    }
    if (!this.primarySeamClosurePipeline) {
      return { state: "compiling", detail: "Preparing primary seam-closure pipeline" };
    }
    return { state: "enabled" };
  }

  private readonly staticPrimaryReuse = new ExactDryFrameReuse();
  private previousBodyRect?: ScreenRect;
  private bodyRect?: ScreenRect;
  private primaryRedrawRect?: ScreenRect;
  /** The moving bodies' screen bounds, and the pixels they can shadow (rigid-shade-bounds.ts): their spheres, grown by
   * the contact AO radius, swept along every light to the domain floor. Without a shade bound the deferred lighting
   * re-shades the whole frame. */
  setCpuBodyScreenBounds(bounds: ScreenRect | undefined, shade?: BodyShade): void {
    this.bodyRect = bounds; this.bodyShade = bounds ? shade : undefined;
  }
  private bodyShade?: BodyShade;
  private previousBodyShade?: BodyShade;
  /** Counts encodes, so the raster producers can tell that their last produced frame was the one just before. */
  private dryEncodeSerial = 0;
  private bodyShadeTarget?: GPUTextureView;
  /** The deferred lighting's scissor this frame, when it re-shaded only the bodies' pixels. */
  bodyShadeRect?: ScreenRect;
  /** Why the deferred lighting re-shaded the whole frame instead (diagnostics). */
  bodyShadeDecline?: string;
  /** The raster producers' temporal tile reuse (SvoRasterAo): with the primary retained, the redraw rectangle and every
   * body sphere and light direction now and last frame. */
  private rasterTemporalFrame(serial: number): RasterTemporalFrame {
    const current = this.bodyShade, previous = this.previousBodyShade, redraw = this.primaryRedrawRect;
    if (!redraw || !current?.spheres || !previous?.spheres || !current.towardLights || this.experiments.waterShadows === true
      || this.disabledStages.size > 0 || this.silhouetteRefinementEnabled) return { serial };
    const spheres = new Float32Array(current.spheres.length + previous.spheres.length);
    spheres.set(current.spheres); spheres.set(previous.spheres, current.spheres.length);
    return { serial, inputs: { redraw, spheres, lights: current.towardLights } };
  }
  /** What a moving body's re-shade bound needs from this pipeline: the domain box, the contact AO radius
   * (dryContactVisibilityRadius, or the exact contact floor of four cells when larger) and the direction toward every
   * light. Undefined when a light is not directional, since a local light's body shadow has no bounded sweep. */
  bodyShadeInputs(container_m: readonly [number, number, number]): { domainMin: { x: number; y: number; z: number };
    contactRadius_m: number; towardLights: { x: number; y: number; z: number }[] } | undefined {
    const domain = this.source?.structural?.domain, lights = this.scene?.lightRecords;
    if (!domain || !lights || lights.byteLength % SVO_LIGHT_RECORD_STRIDE_BYTES) return undefined;
    const values = new Float32Array(lights.buffer, lights.byteOffset, lights.byteLength / 4);
    const towardLights: { x: number; y: number; z: number }[] = [];
    for (let at = 0; at < lights.length; at += SVO_LIGHT_RECORD_WORDS) {
      if (lights[at + 24] !== SVO_LIGHT_KINDS.directional) return undefined;
      towardLights.push({ x: values[at + 4]!, y: values[at + 5]!, z: values[at + 6]! });
    }
    const cell = Math.max(...domain.cellSize_m), sceneScale = Math.max(...container_m);
    const contact = this.renderTuning.aoRadiusScale * Math.min(sceneScale * SVO_CONTACT_VISIBILITY_CONTRACT.maximumSceneRadiusFraction,
      Math.max(cell * SVO_CONTACT_VISIBILITY_CONTRACT.radiusCells, sceneScale * SVO_CONTACT_VISIBILITY_CONTRACT.minimumSceneRadiusFraction));
    const [ox, oy, oz] = domain.worldOrigin_m;
    return { domainMin: { x: ox, y: oy, z: oz }, contactRadius_m: Math.max(contact, cell * 4), towardLights };
  }
  private readonly dryFrameReuse = new ExactDryFrameReuse();
  private dryFrameReuseEligibility = "not-evaluated";
  private dryFrameControlRevision = 0;
  /** Content drawn into the dry target after this pass (cloth surfaces) moved:
   * a reused still frame would keep its previous pose underneath the new one. */
  invalidateStillFrame(): void { this.dryFrameControlRevision++; }
  private fixedRigidKey?: string;
  private fixedRigidDescriptions: readonly RigidBodyDescription[] = [];
  /** The drawn state of a roster that nothing can move (dry-rigid-poses.ts), or undefined when a body can move.
   * Only a fixed roster lets bodies stay in a still frame; any change to its key or descriptions redraws it. */
  setFixedRigidPresentation(key: string | undefined, descriptions: readonly RigidBodyDescription[]): void {
    const previous = this.fixedRigidDescriptions;
    // A movable roster (no key) is drawn through the body rectangle, not keyed: its fresh descriptions each frame
    // must not withdraw the retained primary.
    if (key === undefined && this.fixedRigidKey === undefined) { this.fixedRigidDescriptions = descriptions; return; }
    if (key === this.fixedRigidKey && descriptions.length === previous.length
      && descriptions.every((description, index) => description === previous[index])) return;
    this.fixedRigidKey = key;
    this.fixedRigidDescriptions = descriptions;
    this.dryFrameControlRevision++;
  }
  private dryFrameTilingEnabled = false;
  private visibilityView?: Float32Array;
  private visibilityViewRevision = 0;
  private visibilityInputsRevision = 0;
  private visibilityViewValid = false;
  /** The caller supplies the entire view uniform, or withdraws reuse. This is
   * opt-in: benchmarks and other consumers without a key always render fresh. */
  setRasterVisibilityView(view:Float32Array|undefined):void {
    if(!view){this.visibilityViewValid=false;this.rasterAo?.invalidateVisibility();this.dryFrameReuse.invalidate();return;}
    if(!this.visibilityView||this.visibilityView.length!==view.length){this.visibilityView=new Float32Array(view);this.visibilityViewRevision++;}
    else if(!rasterVisibilityViewsEqual(this.visibilityView,view)){this.visibilityView.set(view);this.visibilityViewRevision++;}
    this.visibilityViewValid=true;
  }
  /** Read-only counters for controlled reference/cached presentation comparisons. */
  get rasterVisibilityCacheStatistics() {
    return { ...this.rasterAo?.visibilityCacheStatistics,
      dryFrame: { ...this.dryFrameReuse.statistics, eligibility: this.dryFrameReuseEligibility },
      viewRevision:this.visibilityViewRevision, inputsRevision:this.visibilityInputsRevision,
      viewEligible:this.visibilityViewValid, enabled:this.renderTuning.rasterStillViewReuse,
      waterShadows:this.experiments.waterShadows===true };
  }
  private rasterLightVisibilityRequested = true;
  /** Diagnostic reference switch: scene, quality and light budget are unchanged. */
  setRasterVisibilityQueueEnabled(enabled:boolean):void { if(this.rasterAo&&this.rasterAo.visibilityQueueEnabled!==enabled){this.dryFrameControlRevision++;this.rasterAo.visibilityQueueEnabled=enabled;} }
  setRasterVisibilityTilingEnabled(enabled: boolean): void { if(this.dryFrameTilingEnabled!==enabled){this.dryFrameControlRevision++;this.dryFrameTilingEnabled=enabled;}this.rasterAo?.setVisibilityTilingEnabled(enabled); }
  setRasterLightVisibilityEnabled(enabled: boolean): void {
    if(this.rasterLightVisibilityRequested!==enabled)this.dryFrameControlRevision++;
    this.rasterLightVisibilityRequested = enabled;
    this.rasterAo?.setVisibilityEnabled(enabled && this.scene?.opaqueSurfaceOnly === true && this.lightingOptions.globalIlluminationEnabled !== true);
  }

  /** Update bounded shader work budgets without rebuilding scene resources. */
  setRenderTuning(tuning: SvoRenderTuning, retainSurfaceMeshing = false): void {
    // Already-normalized live controls are overwhelmingly unchanged. Compare
    // scalars before normalization/composition allocates a second full object.
    let unchanged = true;
    for (const key in tuning) {
      if (retainSurfaceMeshing && (key === "surfaceMeshing" || key === "surfaceMeshContours" || key === "surfaceMeshContourInflation")) continue;
      if (tuning[key as keyof SvoRenderTuning] !== this.renderTuning[key as keyof SvoRenderTuning]) { unchanged = false; break; }
    }
    if (unchanged) return;
    resolveSvoPipelineComposition({ coneRadianceReconstruction: tuning.coneRadianceReconstruction, coneTracingMode: this.lightingOptions.coneTracingMode });
    // During a producer replacement the current attachment still belongs to
    // the old mesher. Changing the extraction mode early invalidates its ready
    // raster mesh and reports a misleading completed-but-unavailable build.
    const normalized = normalizeSvoRenderTuning(retainSurfaceMeshing ? {
      ...tuning,
      surfaceMeshing: this.renderTuning.surfaceMeshing,
      surfaceMeshContours: this.renderTuning.surfaceMeshContours,
      surfaceMeshContourInflation: this.renderTuning.surfaceMeshContourInflation,
    } : tuning);
    if (Object.keys(normalized).every((key) => normalized[key as keyof SvoRenderTuning] === this.renderTuning[key as keyof SvoRenderTuning])) return;
    // Includes band/LOD and encode-only fast paths, whose narrow writes do not
    // pass through the whole-uniform revision in writeParams.
    this.dryFrameControlRevision++;
    // The band is a *visibility* control and nothing else: it decides which pass
    // resolves a pixel, never what a light sees. Lighting reads the node-mip
    // pyramid and the analytic BVH, neither of which the coverage arena touches,
    // so retuning it must not drop the persistent world-GI cache — otherwise an
    // A/B over the band measures a GI rebuild in both arms and nothing else.
    const bandKeys = ["nearFieldBandPixels", "nearFieldBandHysteresis", "nearFieldBandBudget"] as const;
    const bandOnly = (Object.keys(normalized) as (keyof SvoRenderTuning)[])
      .every((key) => normalized[key] === this.renderTuning[key] || (bandKeys as readonly string[]).includes(key));
    if (bandOnly) {
      this.renderTuning = normalized;
      // World lighting stays valid, but changing the primary receiver set can
      // change the screen-space AO and visibility reconstruction.
      this.rasterAo?.invalidateVisibility();
      this.writeBandParams();
      return;
    }
    // Same argument as the band, one pass earlier: level of detail decides how
    // deep the primary descends and nothing else. It adds no pass, moves no
    // march shape, and lighting never reads it — so a slider drag must cost one
    // 16-byte write, not a world-GI rebuild and a discarded primary.
    // Still-view reuse is read where the visibility pass is encoded and
    // nowhere else; an absent reuse key there recomputes, so switching it
    // either way needs no invalidation of its own.
    // Replacing shadow depth attachments is independent of scene, water and
    // screen buffers; neither the solver nor compiled pipelines are rebuilt.
    const shadowOnly = (Object.keys(normalized) as (keyof SvoRenderTuning)[])
      .every(key => normalized[key] === this.renderTuning[key] || key === "rasterShadowResolution");
    if (shadowOnly) {
      this.renderTuning = normalized;
      this.rasterAo?.setShadowResolution(normalized.rasterShadowResolution);
      return;
    }
    const encodeOnlyKeys = ["rasterStillViewReuse"] as const;
    if ((Object.keys(normalized) as (keyof SvoRenderTuning)[])
      .every((key) => normalized[key] === this.renderTuning[key] || (encodeOnlyKeys as readonly string[]).includes(key))) {
      this.renderTuning = normalized;
      return;
    }
    const lodKeys = ["lodMode", "lodScreenSpacePixels", "lodFixedLevel", "surfaceMeshLodPixels", "surfaceMeshFilteringEnabled", "surfaceMeshNormalSmoothing", "surfaceMeshNormalStrength", "surfaceMeshMaxCoarsening", "surfaceMeshLodHysteresis", "surfaceMeshNormalAgreement", "surfaceMeshPreserveCloseNormals"] as const;
    const lodOnly = (Object.keys(normalized) as (keyof SvoRenderTuning)[])
      .every((key) => normalized[key] === this.renderTuning[key] || (lodKeys as readonly string[]).includes(key));
    if (lodOnly) {
      this.renderTuning = normalized;
      // Mesh LOD / filtering can move screen receivers or their normals even
      // though the world-space light cache still represents the same solids.
      this.rasterAo?.invalidateVisibility();
      this.writeLodParams();
      return;
    }
    const invalidateVoxelVisibility = normalized.coneStepBudget !== this.renderTuning.coneStepBudget
      || normalized.shadowBiasCells !== this.renderTuning.shadowBiasCells
      || normalized.shadowConeAperture !== this.renderTuning.shadowConeAperture
      || normalized.coneNormalEscapeCells !== this.renderTuning.coneNormalEscapeCells;
    const globalIlluminationCapable = this.lightingOptions.globalIlluminationEnabled === true;
    const latticeBefore = this.latticeVisibilityRequested(this.coneScale, globalIlluminationCapable);
    this.renderTuning = normalized;
    // The reconstruction mode decides whether the lattice may serve at all, so
    // leaving or entering full-res relight re-requests the split variant.
    if (this.shadingPath === "split" && this.coneScale !== 1
      && latticeBefore !== this.latticeVisibilityRequested(this.coneScale, globalIlluminationCapable)) {
      const scale = this.coneScale;
      const cached = this.splitPipelineBundles.get(this.currentSplitVariantKey(scale));
      if (cached) this.activateSplitPipelineBundle(scale, cached);
      else void this.ensureSplitPipelines(scale).catch((error: unknown) => {
        if (this.coneScale !== scale) return;
        const reason = error instanceof Error ? error.message : String(error);
        this.requestedBundleFailure = { scale, detail: `Requested SVO presentation bundle at scale ${scale} failed: ${reason}` };
      });
    }
    // Screen rate, reconstruction, light-loop count, AO and GI controls do
    // not change the cached slot-zero visibility. Keeping its epoch across
    // those presentation-only changes is what makes camera/view-tier A/Bs a
    // valid warm-cache measurement. March-shape changes still invalidate.
    if (invalidateVoxelVisibility) this.invalidateVoxelLightCache();
    this.worldGiCacheDirty = true;
    this.writeBandParams();
    if (this.source && this.scene && canEncodeSparseVoxelDryScene(this.source, this.scene)) this.writeParams(this.source, this.scene);
  }

  /**
   * Refresh only the fluid-coverage block.
   *
   * It is deliberately excluded from the memoized whole-params write: the
   * volume's generation advances every simulation frame, and folding that into
   * the comparison would defeat the early-out for every other field.
   */
  private refreshFluidCoverageFrame(): void {
    if (!this.fluidCoverage) return;
    this.device.queue.writeBuffer(this.paramsBuffer, SVO_DRY_SCENE_PARAMS_LAYOUT.fluidCoverageWordOffset * 4, this.fluidCoverage.frame());
  }

  /**
   * The liquid's texel box from the fill encoded earlier in this command
   * stream, copied on the GPU so it is this frame's box with no readback. It
   * is present exactly when the frame block above says the coverage is valid.
   */
  private copyFluidClip(encoder: GPUCommandEncoder): void {
    const bounds = this.fluidCoverage?.bounds;
    if (!bounds) return;
    encoder.copyBufferToBuffer(bounds, 0, this.paramsBuffer, SVO_DRY_SCENE_PARAMS_LAYOUT.fluidClipWordOffset * 4, SVO_FLUID_COVERAGE_BOUNDS_BYTES);
  }

  private writeParams(source: SparseVoxelSceneRenderSource, scene: SparseVoxelDrySceneData): void {
    const structural = source.structural!;
    this.rasterAo?.setVisibilityEnabled(this.rasterLightVisibilityRequested && scene.opaqueSurfaceOnly === true && this.lightingOptions.globalIlluminationEnabled !== true);
    this.rasterAo?.setVisibilityLayers(rasterVisibilityLayers(scene.lightRecords, this.renderTuning.maximumShadedLights, Math.max(this.renderTuning.stableAreaLightSamples, this.renderTuning.movingAreaLightSamples), this.lightingOptions.globalIlluminationEnabled === true), this.experiments.waterShadows === true);
    this.rasterAo?.setShadowResolution(this.renderTuning.rasterShadowResolution);
    this.rasterAo?.setCoarseAoStrength(this.renderTuning.rasterCoarseAoStrength);
    this.rasterAo?.setFarAoTaps(this.renderTuning.rasterFarAoTaps);
    this.rasterAo?.setAoContrast(scene.rasterAoContrast ?? 1);
    this.rasterAo?.update(structural.domain.worldOrigin_m,
      structural.domain.dimensionsCells.map((cells, axis) => cells * structural.domain.cellSize_m[axis]),
      structural.domain.cellSize_m,
      scene.lightRecords ? Array.from(new Float32Array(scene.lightRecords.buffer, scene.lightRecords.byteOffset, scene.lightRecords.length).subarray(4, 7)) : [0, 1, 0], scene.lightRecords);
    const materialCount = scene.materialRecords.byteLength / SVO_MATERIAL_RECORD_STRIDE_BYTES;
    const buffer = new ArrayBuffer(SVO_DRY_SCENE_PARAMS_LAYOUT.sizeBytes), floats = new Float32Array(buffer), words = new Uint32Array(buffer);
    floats.set(structural.domain.worldOrigin_m, 0); words[3] = structural.domain.brickSize;
    floats.set(structural.domain.cellSize_m, 4); words[7] = structural.domain.maximumDepth;
    words.set([structural.capacities.nodes, structural.capacities.leaves, 256, 0], 8);
    words.set([this.primitiveCount, scene.ownerBase, scene.skippedOwnerId ?? 0xffff_ffff, materialCount], 12);
    floats.set(scene.lightDirection ?? [-0.45, 0.86, 0.28], 16);
    floats.set(scene.lightColor ?? [1.04, 1.0, 0.91], 20);
    words.set([
      structural.planarBoundaries.count,
      structural.planarBoundaries.generation,
      structural.planarBoundaries.strideBytes,
      0,
    ], SVO_DRY_SCENE_PARAMS_LAYOUT.planarBoundaryWordOffset);
    const coneTracingMode = this.lightingOptions.coneTracingMode ?? DEFAULT_SVO_LIGHTING_OPTIONS.coneTracingMode;
    // `off` strictly removes lighting-visibility work: with shadows and AO
    // held false no exact-ray flag is written either, and every visibility
    // entry point returns its unoccluded constant. `exact` keeps the bounded
    // reference traversals while withholding all cone stages.
    const shadowsEnabled = coneTracingMode !== "off" && this.lightingOptions.shadowsEnabled && scene.shadowVisibilityEnabled !== false;
    const ambientOcclusionEnabled = coneTracingMode !== "off" && this.lightingOptions.ambientOcclusionEnabled && scene.contactVisibilityEnabled !== false;
    const coneTracingEnabled = coneTracingMode === "cones" && this.derivedLightingReady();
    // Withheld, not scaled to zero: a gather that runs and is then multiplied by
    // nothing costs exactly what it cost before.
    const globalIlluminationEnabled = this.lightingOptions.globalIlluminationEnabled === true;
    const nodeMip = source.nodeMipPyramid;
    const nodeMipUsesPageValidity = Boolean((nodeMip as typeof nodeMip & {
      pageValidity?: { view: GPUTextureView };
    } | undefined)?.pageValidity?.view);
    const tetrahedralRadiance = source.tetrahedralRadiance;
    const giReady = coneTracingEnabled && globalIlluminationEnabled && Boolean(nodeMip && tetrahedralRadiance
      && nodeMip.generation === tetrahedralRadiance.generation
      && nodeMip.plan.complete && tetrahedralRadiance.plan.complete);
    const silhouetteRefinementActive = this.silhouetteRefinementEnabled && this.shadingPath === "split";
    const visibilityFlags = (!giReady && ambientOcclusionEnabled ? SVO_DRY_VISIBILITY_FLAGS.exactContact | SVO_DRY_VISIBILITY_FLAGS.ambientOcclusion : 0)
      | (shadowsEnabled ? SVO_DRY_VISIBILITY_FLAGS.exactShadow : 0)
      | (coneTracingEnabled && (shadowsEnabled || ambientOcclusionEnabled || giReady) ? SVO_DRY_VISIBILITY_FLAGS.coneLightingRequested : 0)
      | (giReady ? SVO_DRY_VISIBILITY_FLAGS.globalIllumination : 0)
      | (giReady && ambientOcclusionEnabled ? SVO_DRY_VISIBILITY_FLAGS.globalIlluminationOcclusion : 0)
      | (coneTracingEnabled && globalIlluminationEnabled ? SVO_DRY_VISIBILITY_FLAGS.globalIlluminationRequested : 0)
      | (silhouetteRefinementActive ? SVO_DRY_VISIBILITY_FLAGS.silhouetteRefinement : 0)
      | (scene.flatVoxelNormals ? SVO_DRY_VISIBILITY_FLAGS.flatVoxelNormals : 0)
      | (this.lightingOptions.surfaceTexturesEnabled !== false ? SVO_DRY_VISIBILITY_FLAGS.surfaceTextures : 0)
      | (this.lightingOptions.nativeAmbientOcclusionEnabled === true ? SVO_DRY_VISIBILITY_FLAGS.nativeAmbientOcclusion : 0);
    const effectiveVisibilityFlags = visibilityFlags
      | (giReady && this.lightingOptions.voxelSpecularReflectionsEnabled === true ? SVO_DRY_VISIBILITY_FLAGS.voxelSpecular : 0);
    words.set([materialCount, scene.materialRevision, SVO_MATERIAL_RECORD_STRIDE_BYTES, effectiveVisibilityFlags], SVO_DRY_SCENE_PARAMS_LAYOUT.materialPublicationWordOffset);
    const tuning = this.renderTuning;
    words.set([
      tuning.primaryLeafVisits, tuning.coneStepBudget, tuning.maximumShadedLights, tuning.stableAreaLightSamples,
      tuning.movingAreaLightSamples, tuning.stableAoSamples, tuning.movingAoSamples, tuning.visibilityNodeVisits,
      tuning.visibilityLeafVisits, tuning.visibilityWorkItems, tuning.visibilityIntersections,
      SVO_CONE_RADIANCE_RECONSTRUCTION_CODES[tuning.coneRadianceReconstruction],
    ], SVO_DRY_SCENE_PARAMS_LAYOUT.tuningWordOffset);
    floats.set([
      tuning.shadowBiasCells, tuning.shadowStrength, tuning.aoRadiusScale, tuning.aoStrength,
      tuning.aoConeAperture, tuning.shadowConeAperture, tuning.coneNormalEscapeCells, tuning.coneEmitterClearanceCells,
    ], SVO_DRY_SCENE_PARAMS_LAYOUT.tuningWordOffset + 12);
    floats.set(nodeMip?.worldOrigin_m ?? structural.domain.worldOrigin_m, SVO_DRY_SCENE_PARAMS_LAYOUT.nodeMipOriginWordOffset);
    floats.set(nodeMip?.worldExtent_m ?? structural.domain.dimensionsCells.map((cells, axis) => cells * structural.domain.cellSize_m[axis]), SVO_DRY_SCENE_PARAMS_LAYOUT.nodeMipExtentWordOffset);
    floats.set([
      tuning.giBounceStrength, tuning.giOcclusionStrength, tuning.giEnvironmentStrength, tuning.giDirectStrength,
    ], SVO_DRY_SCENE_PARAMS_LAYOUT.giLightingWordOffset);
    floats.set([tuning.giConeAperture, tuning.giConeCount, this.lightingOptions.voxelSpecularSteps ?? 128, 0], SVO_DRY_SCENE_PARAMS_LAYOUT.giConesWordOffset);
    floats.set(this.rigidBounds, SVO_DRY_SCENE_PARAMS_LAYOUT.rigidBoundsWordOffset);
    const candidates = this.primitiveCandidateArena;
    words.set(candidates
      ? [candidates.candidateRecordOffset, candidates.candidateNodeCount, candidates.candidateRootNodeIndex, scene.renderRevision]
      : [0, 0, 0, 0], SVO_DRY_SCENE_PARAMS_LAYOUT.primitiveCandidatesWordOffset);
    words.set([
      structural.structureOffsetsWords.control,
      structural.structureOffsetsWords.publication,
      structural.structureOffsetsWords.nodes,
      structural.structureOffsetsWords.leaves,
    ], SVO_DRY_SCENE_PARAMS_LAYOUT.structureOffsetsWordOffset);
    // Scene identity's own addresses inside the arena bound at binding 3. Written
    // from the producer's published block rather than re-derived here, so the
    // decode this shader compiled and the arena it is handed cannot disagree
    // about a lane base — the same reason the banded codec is emitted once.
    const payloadLanes = structural.scenePayloadLanes;
    words.set([
      payloadLanes.occupancyWords, payloadLanes.recordMaskWords,
      payloadLanes.headerWords, payloadLanes.blobWords,
    ], SVO_DRY_SCENE_PARAMS_LAYOUT.payloadLaneWordOffset);
    words.set([
      payloadLanes.geometryWords, payloadLanes.materialOwnerWords,
      structural.capacities.voxels,
      SVO_DRY_LEAF_PAYLOAD_MODES[payloadLanes.mode]
        | (payloadLanes.geometryStrideWords << 8)
        | (payloadLanes.geometryFractionWord << 16)
        | (payloadLanes.geometryPacked ? 1 << 24 : 0),
    ], SVO_DRY_SCENE_PARAMS_LAYOUT.payloadLane1WordOffset);
    words[SVO_DRY_SCENE_PARAMS_LAYOUT.primaryEntryWordOffset] = this.primaryEntrySeedLive() ? 1 : 0;
    if (nodeMip && nodeMip.generation > 0 && nodeMip.plan.complete) {
      // Folded rather than spread. `Math.max(1, ...pages.map(...))` passes one
      // argument per page, and the hero garden reaches 28 232 bricks at a
      // 3.125 mm lattice — far past the engine's argument limit, where this
      // throws `Maximum call stack size exceeded` from a line that reads like
      // arithmetic. The failure scales with scene refinement, so it stayed
      // invisible until the lattice moved and then blocked it outright.
      const nodeMipLevels = Math.max(1, nodeMip.plan.levelCount);
      // The opacity floor is *read off the plan* rather than plumbed alongside
      // it: a floored plan seeds every page at or above the floor, and the
      // ancestor walk only ever goes up, so the finest level present is the
      // floor. Deriving it here makes a CPU/GPU disagreement impossible, and
      // an unfloored plan answers 0 — the identity clamp.
      const opacityFloorLevel = nodeMip.plan.finestLevel;
      words.set([nodeMip.generation, nodeMip.plan.residentPageCount, nodeMipLevels,
        nodeMipUsesPageValidity ? SVO_DRY_NODE_MIP_PUBLICATION_MODE.pageValidity : SVO_DRY_NODE_MIP_PUBLICATION_MODE.matchingStructuralGeneration],
      SVO_DRY_SCENE_PARAMS_LAYOUT.nodeMipWordOffset);
      words.set([...nodeMip.plan.atlas.texels, Math.min(opacityFloorLevel, nodeMipLevels - 1)],
        SVO_DRY_SCENE_PARAMS_LAYOUT.nodeMipAtlasWordOffset);
      if (nodeMip.pageTableReady) {
        words.set([nodeMip.pageTableShape.capacity, 0, 0, 1], SVO_DRY_SCENE_PARAMS_LAYOUT.nodeMipDirectWordOffset);
      }
    }
    if (giReady) {
      words.set([tetrahedralRadiance!.generation, 1,
        tetrahedralRadiance!.radianceFloorLevel ?? 0, tetrahedralRadiance!.slotOffset ?? 0],
      SVO_DRY_SCENE_PARAMS_LAYOUT.tetrahedralRadianceWordOffset);
    }
    const wide = resolveSvoWideTraversalCapability(source.wideFanout, source.revision, structural.domain.maximumDepth);
    if (wide.status === "ready") {
      const publication = wide.publication;
      words.set([publication.generation, publication.sourceGeneration, publication.pageCount, publication.descriptorCount],
        SVO_DRY_SCENE_PARAMS_LAYOUT.wideFanoutWordOffset);
      words.set([wide.source.traversalOffsetsWords.pages, wide.source.traversalOffsetsWords.descriptors, 0, 0],
        SVO_DRY_SCENE_PARAMS_LAYOUT.derivedTraversalWordOffset);
    }
    this.packLodParams(floats, words, SVO_DRY_SCENE_PARAMS_LAYOUT.lodWordOffset);
    this.packMeshFilterParams(floats, SVO_DRY_SCENE_PARAMS_LAYOUT.meshFilterWordOffset);
    const ground = scene.groundPlane;
    floats.set(ground ? [1, ground.height_m, ground.hazeDistance_m, ground.backdropContentRadius_m ?? 0, ...ground.footprint_m] : [0, 0, 0, 0, 0, 0, 0, 0],
      SVO_DRY_SCENE_PARAMS_LAYOUT.groundPlaneWordOffset);
    if (this.paramsWords?.length === words.length && words.every((word, index) => word === this.paramsWords![index])) return;
    if (this.latticeParamsChanged(this.paramsWords, words)) this.latticeGeneration = (this.latticeGeneration + 1) >>> 0;
    this.device.queue.writeBuffer(this.paramsBuffer, 0, buffer);
    this.paramsWords = Uint32Array.from(words);
    this.visibilityInputsRevision++;
  }

  /**
   * The live level-of-detail lane.
   *
   * A threshold that lived in the shader source made every sweep a pipeline
   * rebuild, which is the one thing an interleaved A/B cannot afford, and made
   * the panel's slider impossible. The constructor flag still decides whether
   * the machinery is compiled at all — that build is the bit-exact reference —
   * and a zero threshold reproduces its image from the LOD build.
   */
  private packLodParams(floats: Float32Array, words: Uint32Array, offset: number): void {
    const fixed = this.renderTuning.lodMode === "fixed-level";
    // Zeroing the threshold in fixed-level mode is what keeps the two controls
    // from compounding: the slider is then the only thing deciding depth, which
    // is the whole point of a debug view of the hierarchy.
    floats[offset] = fixed ? 0 : this.renderTuning.lodScreenSpacePixels;
    words[offset + 1] = fixed ? SVO_LOD_MODES["fixed-level"] : SVO_LOD_MODES["screen-space"];
    words[offset + 2] = this.renderTuning.lodFixedLevel;
    // A float lane, so the code goes through `floats`, not `words`.
    //
    // `lod` is a vec4f and the shader reads this as `u32(dry.lod.w)` — a value
    // conversion, not a bitcast. Writing the integer 1 through the u32 view puts
    // the bit pattern 0x00000001 in a float lane, which is a denormal around
    // 1.4e-45, and converting *that* to u32 gives zero. The arm therefore always
    // read as `voxel-face` no matter what the panel said, and it failed silently:
    // no validation error, a frame that renders, and two arms whose hashes match
    // to the byte.
    //
    // The two lines above have the same defect and are left alone here because
    // fixing them changes what an existing control does. `screen-space` is 0, so
    // it survives the round trip by accident; `fixed-level` is 1 and does not, so
    // `dryLodMode()` never returns it and `dryLodFixedLevel()` is always 0. The
    // panel's FIXED button is consequently a no-op today.
    // The mesh threshold shares the lane block so the Frame panel's toggle
    // takes the same 16-byte write and never invalidates a lighting cache.
    floats[offset + 3] = this.renderTuning.surfaceMeshLodPixels;
  }

  /**
   * Rewrite only the level-of-detail lane.
   *
   * Mode, threshold and level change nothing the caches key on — no pass is
   * added or removed, no march shape moves, and lighting never reads them — so
   * dragging the panel's slider must not drop the world-GI cache or the
   * stationary primary. Anything less makes the slider unusable at interactive
   * rates and makes an A/B over it measure a cache rebuild in both arms.
   */
  private packMeshFilterParams(floats: Float32Array, offset: number): void {
    const t = this.renderTuning;
    floats.set([Number(t.surfaceMeshFilteringEnabled), t.surfaceMeshNormalStrength,
      t.surfaceMeshMaxCoarsening, t.surfaceMeshLodHysteresis,
      Number(t.surfaceMeshNormalSmoothing), t.surfaceMeshNormalAgreement,
      Number(t.surfaceMeshPreserveCloseNormals), t.surfaceMeshing === "dual-marching-cubes" ? 3 : t.surfaceMeshing === "dual-contouring" ? 2 : t.surfaceMeshContours ? 1 + t.surfaceMeshContourInflation : 0], offset);
  }

  private writeLodParams(): void {
    const buffer = new ArrayBuffer(16);
    const floats = new Float32Array(buffer), words = new Uint32Array(buffer);
    this.packLodParams(floats, words, 0);
    this.device.queue.writeBuffer(this.paramsBuffer, SVO_DRY_SCENE_PARAMS_LAYOUT.lodWordOffset * 4, buffer);
    // Keep the memoized snapshot in step, or the next whole-params write sees a
    // difference that is already on the device and rewrites 592 bytes for it.
    this.paramsWords?.set(words, SVO_DRY_SCENE_PARAMS_LAYOUT.lodWordOffset);
    const filtering = new Float32Array(8);
    this.packMeshFilterParams(filtering, 0);
    this.device.queue.writeBuffer(this.paramsBuffer, SVO_DRY_SCENE_PARAMS_LAYOUT.meshFilterWordOffset * 4, filtering);
    this.paramsWords?.set(new Uint32Array(filtering.buffer), SVO_DRY_SCENE_PARAMS_LAYOUT.meshFilterWordOffset);
  }

  /**
   * Whether this frame's fragment may believe the entry-seed plane.
   *
   * Two conditions, and they are different in kind. `primaryEntryPrepassEnabled`
   * is a property of the *build* — the pass and the shader's seed path are
   * compiled together or not at all. The switch is a property of this *frame*:
   * the pipeline is unchanged and only the encode is withheld, so the fragment
   * has to be told, and this is what tells it.
   */
  private primaryEntrySeedLive(): boolean {
    return this.primaryEntryPrepassEnabled && !this.disabledStages.has("primary-entry-prepass");
  }

  /**
   * Rewrite only the entry-seed lane.
   *
   * The panel's switch withholds a pass; it does not change a shader, a bind
   * group or a bundle, and the ablation is only honest if the two arms differ
   * by the pass and nothing else. A full `writeParams` would be correct but
   * needs a live source and scene, which a switch thrown between frames has no
   * business requiring.
   */
  private writePrimaryEntryParams(): void {
    const words = new Uint32Array([this.primaryEntrySeedLive() ? 1 : 0, 0, 0, 0]);
    this.device.queue.writeBuffer(this.paramsBuffer,
      SVO_DRY_SCENE_PARAMS_LAYOUT.primaryEntryWordOffset * 4, words);
    // Keep the memoized snapshot in step, exactly as writeLodParams does.
    this.paramsWords?.set(words, SVO_DRY_SCENE_PARAMS_LAYOUT.primaryEntryWordOffset);
  }

  private rebuild(): void {
    const source = this.source, structural = source?.structural;
    if (!this.layout || (!this.pipeline && !this.experiments.surfaceMesh) || !source || !structural || !this.scene) {
      this.bindGroup = undefined;
      this.coneFanoutSceneBindGroup = undefined;
      return;
    }
    const nodeMip = source.nodeMipPyramid;
    const tetrahedralRadiance = source.tetrahedralRadiance;
    const nodeMipPageValidity = (nodeMip as typeof nodeMip & {
      pageValidity?: { view: GPUTextureView };
    } | undefined)?.pageValidity?.view;
    const tetrahedralRadiancePageValidity = (tetrahedralRadiance as typeof tetrahedralRadiance & {
      pageValidity?: { view: GPUTextureView };
    } | undefined)?.pageValidity?.view;
    const wide = resolveSvoWideTraversalCapability(source.wideFanout, source.revision, structural.domain.maximumDepth);
    const compact = resolveWebGpuSvoCompactHierarchy(source.compactHierarchy, {
      nodeCount: structural.capacities.nodes,
      leafCount: structural.capacities.leaves,
      sourceGeneration: source.revision,
    });
    if (this.traversalMode === "compact" && compact.status !== "ready") {
      this.bindGroup = undefined;
      this.coneFanoutSceneBindGroup = undefined;
      return;
    }
    const derivedTraversal = this.traversalMode === "compact"
      ? compact.status === "ready" ? compact.source.nodes : undefined
      : this.traversalMode === "wide" || this.traversalMode === "hybrid"
        ? wide.status === "ready" ? wide.source.traversal : undefined
        : undefined;
    if ((this.traversalMode === "wide" || this.traversalMode === "hybrid") && !derivedTraversal) {
      this.bindGroup = undefined;
      this.coneFanoutSceneBindGroup = undefined;
      return;
    }
    this.bindGroup = this.device.createBindGroup({ layout: this.layout, entries: [
      { binding: 0, resource: { buffer: this.uniformBuffer } }, { binding: 1, resource: { buffer: this.bodyBuffer } },
      { binding: 2, resource: structural.structure },
      { binding: 3, resource: structural.scenePayload },
      { binding: 4, resource: { buffer: this.sceneArenaBuffer } },
      ...(derivedTraversal ? [{ binding: 5, resource: derivedTraversal }] : []),
      { binding: 6, resource: structural.planarBoundaries.records },
      { binding: 9, resource: { buffer: this.paramsBuffer } },
      { binding: 13, resource: { buffer: this.lightingBuffer } },
      { binding: 14, resource: { buffer: this.rigidMotionUniformBuffer } },
        {binding:15,resource:this.rigidCutAtlas.view},
      { binding: 16, resource: nodeMip?.view ?? this.nodeMipFallbackAtlasView },
      { binding: 17, resource: nodeMip?.sampler ?? this.nodeMipFallbackSampler },
      { binding: 18, resource: nodeMip?.directoryView ?? this.nodeMipFallbackDirectoryView },
      { binding: 19, resource: this.fluidCoverage?.visibleGeneration()?.view ?? this.fluidCoverageFallbackView },
      { binding: 20, resource: nodeMip?.pageTableView ?? this.nodeMipFallbackDirectPageTableView },
      { binding: 21, resource: tetrahedralRadiance?.views[0] ?? this.tetrahedralRadianceFallbackViews[0] },
      { binding: 22, resource: tetrahedralRadiance?.views[1] ?? this.tetrahedralRadianceFallbackViews[1] },
      { binding: 23, resource: tetrahedralRadiance?.views[2] ?? this.tetrahedralRadianceFallbackViews[2] },
      { binding: 24, resource: tetrahedralRadiance?.views[3] ?? this.tetrahedralRadianceFallbackViews[3] },
      { binding: 25, resource: this.tetrahedralRadianceBlackPagesView ?? this.tetrahedralRadianceBlackFallbackView },
      { binding: 26, resource: nodeMipPageValidity ?? this.nodeMipPageValidityFallbackView },
      { binding: 27, resource: tetrahedralRadiancePageValidity ?? this.tetrahedralRadiancePageValidityFallbackView },
      { binding: 28, resource: this.surfaceTextures.view },
      { binding: 29, resource: { buffer: this.voxelSpecularCounters } },
    ] });
    this.coneFanoutSceneBindGroup = this.coneFanout && this.coneFanoutSceneLayout
      ? this.device.createBindGroup({
        label: "Sparse voxel cone fan-out scene resources",
        layout: this.coneFanoutSceneLayout,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuffer } },
          { binding: 1, resource: { buffer: this.paramsBuffer } },
          { binding: 2, resource: { buffer: this.lightingBuffer } },
          { binding: 3, resource: structural.publication.state },
          { binding: 4, resource: nodeMip?.view ?? this.nodeMipFallbackAtlasView },
          { binding: 5, resource: nodeMip?.sampler ?? this.nodeMipFallbackSampler },
          { binding: 6, resource: nodeMip?.directoryView ?? this.nodeMipFallbackDirectoryView },
          { binding: 7, resource: this.fluidCoverage?.visibleGeneration()?.view ?? this.fluidCoverageFallbackView },
          { binding: 8, resource: nodeMip?.pageTableView ?? this.nodeMipFallbackDirectPageTableView },
          { binding: 9, resource: nodeMipPageValidity ?? this.nodeMipPageValidityFallbackView },
          { binding: 10, resource: structural.scenePayload },
        ],
      })
      : undefined;
    this.ensureBrickRasterBuffers();
    this.rebuildBrickRasterBindGroups();
    this.ensurePrimaryEntryBuffers();
    this.rebuildPrimaryEntryBindGroups();
  }

  /** GPU-authored storage is copied into this pass's uniform mirror to preserve the ten-storage adapter budget. */
  /**
   * Attach the frame's fluid coverage volume.
   *
   * The volume is owned by the presentation layer, not the structural source:
   * it is resampled from the solver's coarse level set, which reaches the
   * renderer as a dense field rather than through the sparse publication. An
   * absent volume rebinds the zeroed fallback and reports an invalid frame, so
   * the shadow cone skips every fluid fetch.
   */
  setFluidCoverage(coverage: WebGpuSvoFluidCoverage | undefined): void {
    if (this.fluidCoverage === coverage) return;
    this.fluidCoverage = coverage;
    this.writeVoxelLightCacheParams();
    this.rebuild();
  }

  /**
   * Runtime A/B and emergency fallback switch.
   *
   * Disabling releases the atlas-sized volume and its four buffers rather than
   * leaving them resident behind a cleared control word; re-enabling rebuilds
   * them cold. Cached *data* is never what survived a disable — the epoch bump
   * inside `ensureVoxelLightCache` already invalidated it — so the switch keeps
   * its contract and stops holding hundreds of megabytes for a shader that has
   * been told to ignore them. The build-time `experiments.voxelLightCache`
   * lever is untouched: that one compiles a different shader.
   */
  setVoxelLightCacheEnabled(enabled: boolean): void {
    if (this.voxelLightUserEnabled === enabled) return;
    this.voxelLightUserEnabled = enabled;
    this.ensureVoxelLightCache(this.source, this.scene);
  }

  setRigidSurfaceBodies(bodies:readonly RigidBodyDescription[]):void{
    const view=this.rigidCutAtlas.view;
    if(this.rigidCutAtlas.setBodies(bodies)){
      if(this.rigidCutAtlas.view!==view){
        // A sampled geometry registered after the atlas was made remade its texture: every bind group holding the old
        // view (binding 15) is rebuilt.
        if(this.rasterRigidInputBindGroup&&this.rasterRigidInputLayout)this.rasterRigidInputBindGroup=this.device.createBindGroup({
          label:"Sparse voxel raster-rigid live input binding",layout:this.rasterRigidInputLayout,entries:[
            {binding:0,resource:{buffer:this.uniformBuffer}},{binding:1,resource:{buffer:this.bodyBuffer}},
            {binding:14,resource:{buffer:this.rigidMotionUniformBuffer}},{binding:15,resource:this.rigidCutAtlas.view}]});
        this.rebuild();
      }
      this.dryFrameReuse.invalidate();this.rasterAo?.invalidateVisibility();this.rasterAo?.invalidateNativeGeometry();
      this.invalidateVoxelLightCache();this.worldGiCacheDirty=true;this.visibilityViewRevision++;this.pickingFrameToken++;
    }
  }

  private triangleShadowCasters: readonly RasterTriangleCaster[] = [];
  /** Moving GPU-resident meshes (cloth) that cast into the raster shadow maps. */
  setTriangleShadowCasters(casters: readonly RasterTriangleCaster[]): void { this.triangleShadowCasters = casters; }

  setRigidMotionSource(source: GPUBuffer | undefined): void {
    if (!source && this.rigidMotionSource) this.device.queue.writeBuffer(this.rigidMotionUniformBuffer, 0, new Uint32Array(SVO_DRY_RIGID_MOTION_UNIFORM_BYTES / 4));
    this.rigidMotionSource = source;
  }

  ensureSize(width: number, height: number): void {
    this.rasterAo?.ensureSize(width, height);
    if (this.gBufferTargets.ensureSize(width, height)) { this.pickingFrameToken += 1; this.lastPickingTarget = undefined; }
    this.targetWidth = width;
    this.targetHeight = height;
    this.ensureConePrepassTargets();
    this.ensureSplitTargets();
    if (this.splitPipelineLattice) this.ensureLatticeTargets();
  }

  /** Heatmap counters are invocation-private, so diagnostics intentionally retain the inline path. */
  setDiagnosticOverlayActive(active: boolean): void {
    if (active === this.splitDiagnosticsActive) return;
    this.splitDiagnosticsActive = active;
  }

  /** Copies the compacted boundary count for offline Dawn experiment diagnosis. */
  /**
   * Per-pixel conservative candidate counts left by the last coverage pass of
   * the encoded frame — the scene-primitive one on the production arm.
   *
   * The audit this exists for is the arena's: what fraction of covered pixels
   * exceeded capacity and had to be re-marched by the overflow arm. Capacity
   * never changes the image, so this is the only way to see it move.
   */
  copyCoverageCounts(encoder: GPUCommandEncoder, target: GPUBuffer): boolean {
    if (!this.brickCoverageCountBuffer || !this.brickCoverageWidth || !this.brickCoverageHeight) return false;
    const bytes = svoBrickRasterCoverageCountBytes(this.brickCoverageWidth, this.brickCoverageHeight);
    if (target.size < bytes) return false;
    encoder.copyBufferToBuffer(this.brickCoverageCountBuffer, 0, target, 0, bytes);
    return true;
  }

  /** Capacity the coverage counts above are compared against. */
  get scenePrimitiveCoverageCapacity(): number {
    return SVO_SCENE_PRIMITIVE_RASTER_CONTRACT.coverageCandidatesPerPixel;
  }

  copyConeBoundaryCount(encoder: GPUCommandEncoder, target: GPUBuffer): boolean {
    // The lattice arm runs no compact march, so the snapshot would be stale.
    if (!this.coneBoundaryCountSnapshot || this.splitPipelineLattice) return false;
    encoder.copyBufferToBuffer(this.coneBoundaryCountSnapshot, 0, target, 0, Uint32Array.BYTES_PER_ELEMENT);
    return true;
  }

  /** Whether the active split bundle, and so every encoded frame, uses lattice visibility. */
  get latticeVisibilityActive(): boolean {
    return this.splitPipelineLattice;
  }

  /**
   * Copies the lattice header's first two words from the most recently
   * encoded frame: records marched (new, stale or previously invalid keys)
   * and the sticky count of requests turned away by a full bucket pair. The
   * second is a sizing fault the renderer also reports as fatal.
   */
  copyLatticeVisibilityCounters(encoder: GPUCommandEncoder, target: GPUBuffer): boolean {
    if (!this.splitPipelineLattice || !this.latticeControl) return false;
    encoder.copyBufferToBuffer(this.latticeControl, 0, target, 0, 2 * Uint32Array.BYTES_PER_ELEMENT);
    return true;
  }

  /** Copies the eight Phase-0/1 demand counters from the most recently encoded frame. */
  copyVoxelLightCacheCounters(encoder: GPUCommandEncoder, target: GPUBuffer): boolean {
    if (!this.voxelLightQueueBuffer) return false;
    encoder.copyBufferToBuffer(
      this.voxelLightQueueBuffer,
      0,
      target,
      0,
      SVO_DRY_VOXEL_LIGHT_CACHE_CONTRACT.queueHeaderWords * 4,
    );
    return true;
  }

  /**
   * Copies this frame's strict live-derived failure counts as AO/direct/GI u32s.
   * The method is the renderer/UI seam: normal frames pay no map/readback cost,
   * while diagnostics can attach their existing asynchronous readback ring.
   */
  copyDerivedPageFailureCounters(encoder: GPUCommandEncoder, target: GPUBuffer, targetOffsetBytes = 0): boolean {
    if (!this.coneDerivedFailureSnapshot || !this.worldGiFrameBuffer || this.splitPipelineLattice) return false;
    if (!Number.isSafeInteger(targetOffsetBytes) || targetOffsetBytes < 0 || targetOffsetBytes % 4 !== 0
      || targetOffsetBytes + SVO_DRY_DERIVED_FAILURE_COUNTERS.sizeBytes > target.size) {
      throw new RangeError("Derived-page failure counter target exceeds its readback buffer");
    }
    encoder.copyBufferToBuffer(this.coneDerivedFailureSnapshot, 0, target, targetOffsetBytes, 8);
    encoder.copyBufferToBuffer(this.worldGiFrameBuffer, 16, target, targetOffsetBytes + 8, 4);
    return true;
  }

  /** Optional actual-frame readback: traced, exhausted, invalid-source, rigid-body fallback.
   * A cached dry frame performs no new traces; later World shading still counts. */
  copyVoxelSpecularDiagnostics(encoder: GPUCommandEncoder, target: GPUBuffer, targetOffsetBytes = 0): void {
    if (!Number.isSafeInteger(targetOffsetBytes) || targetOffsetBytes < 0 || targetOffsetBytes % 4 !== 0
      || targetOffsetBytes + 16 > target.size) throw new RangeError("Voxel specular diagnostic target exceeds its readback buffer");
    encoder.copyBufferToBuffer(this.voxelSpecularCounters, 0, target, targetOffsetBytes, 16);
  }

  /** Optional readback: [invalid GI pages, cones reaching their step budget].
   * Exhaustion describes finite partial integration, never a page failure.
   * False means the last encode did not run the reduced GI producer. */
  copyGlobalIlluminationDiagnostics(encoder: GPUCommandEncoder, target: GPUBuffer, targetOffsetBytes = 0): boolean {
    if (!this.worldGiGatherEncoded || !this.worldGiFrameBuffer) return false;
    if (!Number.isSafeInteger(targetOffsetBytes) || targetOffsetBytes < 0 || targetOffsetBytes % 4 !== 0
      || targetOffsetBytes + 8 > target.size) throw new RangeError("GI diagnostic target exceeds its readback buffer");
    encoder.copyBufferToBuffer(this.worldGiFrameBuffer, 16, target, targetOffsetBytes, 4);
    encoder.copyBufferToBuffer(this.worldGiFrameBuffer, SVO_DRY_WORLD_GI_CACHE_CONTRACT.exhaustedConesOffsetBytes,
      target, targetOffsetBytes + 4, 4);
    return true;
  }

  /**
   * Benchmark seam for the documented warm-cache gate. The caller first
   * encodes ordinary settled frames, then this method repeats only the exact
   * production compact cone-visibility pass over the retained split G-buffer.
   * It never substitutes for encode() in the renderer's shipping path.
   */
  encodeWarmConeVisibilityProbe(encoder: GPUCommandEncoder): boolean {
    if (this.coneScale === 1 || this.conePipelineScale !== this.coneScale
      || this.splitPipelineScale !== this.coneScale || !this.conePrepassResetPipeline
      || !this.conePrepassCoherentPipeline || !this.conePrepassBoundaryPipeline
      || !this.conePrepassComputeBindGroup || !this.splitLightingBindGroup
      || !this.conePrepassBoundaryQueue || !this.targetWidth || !this.targetHeight) return false;
    // This is the principal Phase-1 win: once the single-light cache owns the
    // complete direct-visibility tier, production does not encode the
    // screen-space cone pass. Missing/rejected voxels fall through to the live
    // per-pixel chain in dryLightVisibility.
    if (this.voxelLightExclusive) return true;
    const splitGroup = 2;
    const cacheBindings = this.experiments.voxelLightCache !== false
      && this.device.limits.maxSampledTexturesPerShaderStage >= 17;
    if (cacheBindings && !this.voxelLightConsumerBindGroup) return false;
    if (this.experiments.clearConeQueueWithBlit) encoder.clearBuffer(this.conePrepassBoundaryQueue, 0, 4);
    const pass = encoder.beginComputePass({ label: "Sparse voxel compact cone visibility (warm probe)" });
    if (!this.experiments.clearConeQueueWithBlit && !this.experiments.inlineConeBoundaries) {
      pass.setPipeline(this.conePrepassResetPipeline);
      pass.setBindGroup(0, this.bindGroup!);
      pass.setBindGroup(1, this.conePrepassComputeBindGroup);
      pass.setBindGroup(splitGroup, this.splitLightingBindGroup);
      if (cacheBindings) pass.setBindGroup(splitGroup + 1, this.voxelLightConsumerBindGroup!);
      pass.dispatchWorkgroups(1);
    }
    pass.setPipeline(this.conePrepassCoherentPipeline);
    pass.setBindGroup(0, this.bindGroup!);
    pass.setBindGroup(1, this.conePrepassComputeBindGroup);
    pass.setBindGroup(splitGroup, this.splitLightingBindGroup);
    if (cacheBindings) pass.setBindGroup(splitGroup + 1, this.voxelLightConsumerBindGroup!);
    pass.dispatchWorkgroups(Math.ceil(this.conePrepassWidth / 8), Math.ceil(this.conePrepassHeight / 8));
    if (this.conePrepassBoundaryQueueActive) {
      pass.setPipeline(this.conePrepassBoundaryPipeline);
      pass.dispatchWorkgroups(Math.ceil(this.conePrepassWidth * this.conePrepassHeight / 64));
    }
    pass.end();
    return true;
  }

  /**
   * Whether the coherent kernel still queues incoherent receivers for a second,
   * scene-tracing dispatch. The default resolves them from the primary G-buffer
   * inside the coherent kernel, so the queue stays empty and its consumer is not
   * encoded at all — the entry point remains compiled as the analytic control.
   */
  private get conePrepassBoundaryQueueActive(): boolean {
    return this.experiments.analyticConeBoundaries === true
      && this.experiments.inlineConeBoundaries !== true;
  }

  get voxelLightCacheAllocatedBytes(): number {
    const nodeMip = this.source?.nodeMipPyramid;
    return this.voxelLightPageCount > 0 && nodeMip
      ? svoVoxelLightCacheShape(this.voxelLightPageCount).reduce((a,b)=>a*b,1) * SVO_DRY_VOXEL_LIGHT_CACHE_CONTRACT.bytesPerTexel
      : 0;
  }

  /** Auxiliary MRTs and reversed-Z depth for picking and split shading. */
  get gBufferTextures(): SparseVoxelGBufferTextures | undefined {
    return this.gBufferTargets.textures;
  }

  /** Exact per-pixel work counters; present only for the benchmark diagnostic arm. */
  get primaryWorkMapTexture(): GPUTexture | undefined { return this.primaryWorkMap; }

  /**
   * Read-only views of every plane this pipeline published for the frame just
   * encoded. Absent entries are configurations that allocate no such plane —
   * full-rate cone lighting, a split path without raster-primary, a scene without bodies —
   * and the stage overlay reports them as absent rather than inventing one.
   */
  get stagePlanes(): SvoRenderStagePlanes {
    const gBuffer = this.gBufferTargets.views;
    return {
      rasterAoRange: this.rasterAo?.aoRange,
      rasterAoImportance: this.rasterAo?.aoImportanceView,
      rasterAoBudget: this.rasterAo && this.source?.structural ? {
        enabled: this.lightingOptions.ambientOcclusionEnabled && this.lightingOptions.coneTracingMode === "raster-ao",
        farTaps: this.renderTuning.rasterFarAoTaps,
        cellSize_m: Math.max(...this.source.structural.domain.cellSize_m),
        radiusScale: this.renderTuning.aoRadiusScale,
      } : undefined,
      packedSurface: gBuffer?.packedSurface,
      identityMedia: gBuffer?.identityMedia,
      hardwareDepth: gBuffer?.hardwareDepth,
      splitGeometry: this.splitGeometryView,
      splitOpaqueIdentity: this.splitOpaqueIdentityView,
      primaryWork: this.primaryWorkMapView,
      rigidPrimaryGeometry: this.rasterRigidPrimaryGeometryView,
      conePrepassVisibility: this.conePrepassVisibilityView,
      conePrepassGeometry: this.conePrepassGeometryView,
      conePrepassIdentity: this.conePrepassIdentityView,
      conePrepassRadiance: this.conePrepassRadianceView,
      conePrepassWidth: this.conePrepassWidth,
      conePrepassHeight: this.conePrepassHeight,
    };
  }

  async pickGBuffer(
    normalizedX: number,
    normalizedY: number,
    rayOrigin_m: readonly [number, number, number],
    rayDirection: readonly [number, number, number],
    rigidBodyCount: number,
  ): Promise<SvoGpuPickingReadbackResult> {
    const gBuffer = this.gBufferTargets.textures, radianceDepth = this.lastPickingTarget;
    if (!gBuffer || !radianceDepth || !this.source?.pbrMaterials) return { status: "invalid", reason: "generation" };
    const pixel = svoPickingPixelFromNormalized(normalizedX, normalizedY, gBuffer.width, gBuffer.height);
    if (!pixel) return { status: "invalid", reason: "coordinates" };
    const frameToken = this.pickingFrameToken;
    return this.pickingReadback.pick(radianceDepth, gBuffer, {
      pixelX: pixel[0], pixelY: pixel[1], rayOrigin_m, rayDirection,
      rigidBodyCount, materialCount: this.source.pbrMaterials.count, frameToken,
    }, () => this.pickingFrameToken === frameToken && this.lastPickingTarget === radianceDepth);
  }

  /* ----------------------------------------------------------------------- */
  /* Live pixel trace                                                        */
  /* ----------------------------------------------------------------------- */

  /**
   * Ask for the next frame's probe to trace this pixel.
   *
   * Requests supersede rather than queue: a pointer moving across the viewport
   * should produce the newest ray, not a backlog of stale ones. The probe's own
   * module and pipeline compile on the first request, so a session that never
   * opens the diagnostic never pays for it.
   */
  requestPixelTrace(pixelX: number, pixelY: number): void {
    if (this.pixelTraceUnsupported) return;
    if (!Number.isSafeInteger(pixelX) || !Number.isSafeInteger(pixelY)) return;
    const width = this.targetWidth, height = this.targetHeight;
    if (width < 1 || height < 1) return;
    this.probeRequest = {
      pixelX: Math.max(0, Math.min(width - 1, pixelX)),
      pixelY: Math.max(0, Math.min(height - 1, pixelY)),
      token: (this.probeRequest?.token ?? 0) + 1,
    };
    // The raster half explains how the depth test found the pixel; it only
    // exists when the raster primary is the active mode, and it compiles on the
    // same first request rather than at startup. It is sequenced after the ray
    // probe because it binds that probe's request buffer — one request, so the
    // two halves cannot answer different pixels for the same frame.
    void this.ensurePixelProbe().then(() => this.ensureBrickRasterProbe());
  }

  clearPixelTraceRequest(): void { this.probeRequest = undefined; }

  /**
   * Resource/source epoch. Every republication of the scene — geometry, analytic
   * primitives, materials, the light arena — lands through `setSource` and bumps
   * this, so a caller holding an answer about the old scene can tell.
   */
  get sceneEpoch(): number { return this.pickingFrameToken; }

  /** Exact old/new transform bounds retained for the next unified sparse-page publication. */
  get latestPrimitiveDirtyBounds(): readonly SvoDrySceneDirtyBounds[] { return this.primitiveDirtyBounds; }

  /**
   * The pixel the next probe will trace, in presentation-target pixels.
   *
   * Exposed so a caller can tell whether the trace it is holding answers the
   * pixel it last asked about. Resolution scaling means only this class knows
   * how a viewport fraction became a pixel index.
   */
  get pixelTraceRequestedPixel(): readonly [number, number] | undefined {
    return this.probeRequest ? [this.probeRequest.pixelX, this.probeRequest.pixelY] : undefined;
  }

  get pixelTraceReady(): boolean { return Boolean(this.probePipeline && this.probeBuffers); }
  /** A probe was encoded and its readback is waiting for `readPixelTrace`. */
  get pixelTraceCopied(): boolean { return this.probeBuffers?.copied === true; }

  /** True once the probe has been refused for this device; never retried. */
  get pixelTraceUnsupported(): boolean { return this.pixelProbe.error !== undefined; }

  /** True while a request exists but its pipelines are still being built. */
  get pixelTraceCompiling(): boolean {
    return Boolean(this.probeRequest) && !this.pixelTraceUnsupported && !this.probePipeline;
  }

  private async ensurePixelProbe(): Promise<void> {
    // Refused for this device once: the failure is kept and not retried.
    if (this.probePipeline || this.pixelProbe.error !== undefined) return;
    await this.pixelProbe.ensure().catch(() => {});
  }

  private async compilePixelProbe(): Promise<void> {
    this.device.pushErrorScope("validation");
    let errorScopeOpen = true;
    try {
      if (!this.layout || !this.vertexModule) throw new Error("Dry-scene pipelines are not initialized");
      // Records go to a storage texture precisely because the dry pass already
      // spends the whole ten-storage-buffer budget browsers report here. The
      // inline path binds no storage texture, so one slot is always free; the
      // gate stays anyway so an unusual device refuses cleanly.
      if (this.device.limits.maxStorageTexturesPerShaderStage < 1) {
        throw new Error("Pixel-trace probe needs one storage-texture binding; this device allows none");
      }
      const module = await checkedModule(
        this.device,
        `Sparse voxel pixel-trace probe (${this.traversalMode}, brick-${this.brickOccupancyMode})`,
        createSvoDrySceneFragmentWGSL(1, this.experiments.surfaceMesh ? "canonical-parametric" : this.traversalMode, this.brickOccupancyMode, "inline", 0, true),
      );
      this.probeLayout = this.device.createBindGroupLayout({
        label: "Sparse voxel pixel-trace probe records",
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, storageTexture: { access: "write-only", format: "r32uint" } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        ],
      });
      this.probeBuffers = new SparseVoxelPixelTraceBuffers(this.device);
      this.probeBindGroup = this.device.createBindGroup({
        label: "Sparse voxel pixel-trace probe bind group",
        layout: this.probeLayout,
        entries: [
          { binding: 0, resource: this.probeBuffers.recordsView },
          { binding: 1, resource: { buffer: this.probeBuffers.request } },
        ],
      });
      // A one-pixel target: the probe's output colour is unused, and the guard
      // in the entry point relies on there being exactly one covered pixel.
      this.probeTarget = this.device.createTexture({
        label: "Sparse voxel pixel-trace probe target",
        size: [1, 1],
        format: "rgba8unorm",
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
      this.probeTargetView = this.probeTarget.createView();
      this.probePipeline = await this.device.createRenderPipelineAsync({
        label: "Sparse voxel pixel-trace probe",
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.layout, this.probeLayout] }),
        vertex: { module: this.vertexModule, entryPoint: "vertexMain" },
        fragment: { module, entryPoint: "dryProbeMain", targets: [{ format: "rgba8unorm" }] },
        primitive: { topology: "triangle-list" },
      });
      errorScopeOpen = false;
      const validation = await this.device.popErrorScope();
      if (validation) throw new Error(validation.message);
    } catch (error) {
      if (errorScopeOpen) void this.device.popErrorScope().catch(() => undefined);
      this.probePipeline = undefined;
      this.probeBuffers?.destroy();
      this.probeBuffers = undefined;
      this.probeTarget?.destroy();
      this.probeTarget = undefined;
      this.probeTargetView = undefined;
      this.probeBindGroup = undefined;
      console.warn("Sparse voxel pixel-trace probe unavailable", error);
      throw error;
    }
  }

  /**
   * Encode the pending probe and its readback. Called after the frame's own
   * passes so the probe reads the same published topology the frame drew from.
   */
  encodePixelTrace(encoder: GPUCommandEncoder): boolean {
    const request = this.probeRequest;
    if (!request || !this.probePipeline || !this.probeBindGroup || !this.probeBuffers
      || !this.probeTargetView || !this.bindGroup || !this.probeBuffers.idle) {
      // The raster half answers this frame's pixel only; merged into a later
      // lighting half it would describe a different frame.
      this.brickProbeBuffers?.discard();
      return false;
    }
    this.probeBuffers.writeRequest(request);
    const pass = encoder.beginRenderPass({
      label: "Sparse voxel pixel-trace probe",
      colorAttachments: [{ view: this.probeTargetView, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: "clear", storeOp: "store" }],
    });
    pass.setPipeline(this.probePipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.setBindGroup(SVO_DRY_SCENE_PIXEL_PROBE_GROUP, this.probeBindGroup);
    pass.draw(3);
    pass.end();
    this.probeBuffers.encodeReadback(encoder);
    this.probeConePrepass = this.frameConePrepass;
    return true;
  }

  private encodeBrickRasterProbe(encoder: GPUCommandEncoder): void {
    const request = this.probeRequest;
    if (!request || !this.rasterPrimary || !this.brickProbePipeline || !this.brickProbeBindGroup
      || !this.brickProbeBuffers || !this.probeBuffers) return;
    // A half no lighting half was encoded beside is stale; this frame's replaces it.
    this.brickProbeBuffers.discard();
    // This pass is deliberately encoded next to the raster primary, before the
    // candidate arena is reused. The queue write still precedes the eventual
    // command-buffer submit, and both probe halves therefore read one request.
    this.probeBuffers.writeRequest(request);
    const pass = encoder.beginComputePass({ label: "Sparse voxel raster-primary probe" });
    pass.setPipeline(this.brickProbePipeline);
    pass.setBindGroup(0, this.brickProbeBindGroup);
    // One workgroup: ordinary frames consume at most the 24 candidates already
    // published for this pixel; overflow/direct experiments retain the strided
    // instance-list fallback. Ordering and election remain a lane-zero epilogue.
    pass.dispatchWorkgroups(1);
    pass.end();
    this.brickProbeBuffers.encodeReadback(encoder);
  }

  /**
   * Resolve the encoded trace. Resolves to `undefined` when the request was
   * superseded before the map completed, which is the common case while the
   * pointer is moving.
   */
  async readPixelTrace(): Promise<SvoPixelTrace | undefined> {
    if (!this.probeBuffers?.copied) return undefined;
    // Queue order makes this a valid snapshot of the scene that was encoded.
    // In-place animation may advance the scene epoch before mapAsync resolves;
    // that makes the answer stale, not invalid. Only replacement of the actual
    // staging buffers invalidates the pending decode.
    const probeBuffers = this.probeBuffers;
    const brickProbeBuffers = this.brickProbeBuffers;
    const current = () => this.probeBuffers === probeBuffers
      && this.brickProbeBuffers === brickProbeBuffers;
    // The prepass flag is the host's to add: the probe is composed inline at
    // full rate, so from inside it the reduced pass beside it is invisible.
    const conePrepass = this.probeConePrepass;
    // Both halves are mapped together and folded into one account of the
    // pixel. The raster half is optional throughout: in traced mode it never
    // runs, and if its pipeline failed the lighting half still stands alone.
    const [lighting, primary] = await Promise.all([
      probeBuffers.read(current),
      brickProbeBuffers?.read(current),
    ]);
    return withSvoPixelTraceConePrepass(mergeSvoPixelTrace(lighting, primary), conePrepass);
  }

  encode(encoder: GPUCommandEncoder, target: GPUTexture | GPUTextureView, tracePhase?: RenderFrameSeam<"svo">, bandPartitioner?: FrameBandPartitioner): DrySceneReplacementResult | false {
    encoder.clearBuffer(this.voxelSpecularCounters);
    const unavailable = (): false => { this.dryFrameReuse.invalidate(); this.staticPrimaryReuse.invalidate(); return false; };
    this.worldGiGatherEncoded = false;
    if (this.boundRadiance !== this.source?.tetrahedralRadiance) this.setSource(this.source);
    if ((!this.pipeline && !this.surfaceMeshPipelines) || !this.bindGroup) return unavailable();
    // The coverage volume allocates lazily and only reports itself once a fill
    // has been encoded, so its validity flips mid-session. Refresh the frame
    // every encode rather than relying on a source change to carry it.
    this.refreshFluidCoverageFrame();
    this.copyFluidClip(encoder);
    const gBufferViews = this.gBufferTargets.views;
    if (!gBufferViews) return unavailable();
    this.requestedBundleResourceFailure = undefined;
    if (this.requestedBundleStatus().state !== "ready") return unavailable();
    // A hooked bundle still shading a world that lost its backdrop is correct,
    // only slower, so it keeps presenting while the hookless one compiles; the
    // reverse would drop the terrain, so that frame is rejected.
    if (this.shadingPath === "split" && !this.splitPipelineBackdropTerrain && this.backdropTerrainRequested()) return unavailable();
    // Likewise a bodiless kernel would drop the bodies' shadows and contact.
    if (this.shadingPath === "split" && !this.splitPipelineRigidBodies && this.rigidBodiesRequested()) return unavailable();
    const usePrepass = this.coneScale !== 1 && this.conePipelineScale === this.coneScale
      && Boolean(this.conePrepassGeometryPipeline && this.conePrepassVisibilityPipeline
        && this.conePrepassShadePipeline && this.coneReducedPipeline
        && this.conePrepassBindGroup && this.conePrepassVisibilityBindGroup && this.conePrepassShadeBindGroup && this.conePrepassVisibilityView
        && this.conePrepassGeometryView && this.conePrepassIdentityView && this.conePrepassRadianceView);
    const reconstructReducedRadiance = this.renderTuning.coneRadianceReconstruction !== "wide-relight"
      && this.renderTuning.coneRadianceReconstruction !== "full-res-relight";
    const effectiveScale: SvoConeLightingScale = usePrepass ? this.coneScale : 1;
    // Recorded for the probe, which is encoded after this frame's passes and
    // cannot observe the reduced pass from inside its own full-rate composition.
    this.frameConePrepass = usePrepass;
    const splitRequested = this.shadingPath === "split";
    // A withheld rigid tier must also withdraw the rigid-reading visibility
    // variant: the dearer shader would otherwise keep running against a plane
    // this frame never wrote, pricing the "off" arm with stale-data work.
    const rasterRigidEncoded = this.rasterRigidActive && !this.disabledStages.has("rigid-impostor");
    const activeSplitVisibilityPipeline = rasterRigidEncoded
      ? this.splitRasterRigidVisibilityPipeline
      : this.splitVisibilityPipeline;
    const brickRasterReady = Boolean(this.brickBackgroundPipeline && this.brickRasterPipeline
      && this.brickCoveragePipeline && this.brickCoverageResolvePipeline && this.brickCoverageOverflowPipeline
      && (this.screenSpaceTerminationPixels === 0 || (this.brickLodResolvePipeline && this.brickExactResolvePipeline))
      && this.scenePrimitiveRasterPipeline
      && (this.scenePrimitiveDirect || (this.scenePrimitiveCoveragePipeline
        && this.scenePrimitiveCoverageResolvePipeline && this.scenePrimitiveCoverageOverflowPipeline
        && (this.screenSpaceTerminationPixels === 0 || this.scenePrimitiveLodResolvePipeline)))
      && this.brickEmitPipeline && this.brickScanPipeline && this.brickScatterPipeline
      && this.brickCullBindGroup && this.brickDrawBindGroup && this.brickCoverageBindGroup
      && this.brickCoverageResolveBindGroup
      && (this.screenSpaceTerminationPixels === 0 || this.scenePrimitiveCoverageBindGroup)
      && this.brickResolveSceneBindGroup && this.brickSortStateBuffer
      && this.brickCoverageCountBuffer && this.brickCoverageCandidateBuffer
      && this.splitOpaqueIdentityView);
    const voxelLightBindingsRequired = this.experiments.voxelLightCache !== false
      && this.device.limits.maxSampledTexturesPerShaderStage >= 17;
    const voxelLightBindingsReady = Boolean(this.voxelLightConsumerBindGroup);
    const useSplit = splitRequested && !this.splitDiagnosticsActive
      && this.splitPipelineScale === effectiveScale
        && (!this.rasterPrimary || brickRasterReady)
        && (!this.silhouetteRefinementEnabled || Boolean(this.primarySeamClosurePipeline))
        && Boolean(activeSplitVisibilityPipeline && this.splitLightingPipeline && this.splitSkyLightingPipeline
        && (!usePrepass || !reconstructReducedRadiance || this.splitReconstructedLightingPipeline)
        && (!usePrepass || (this.conePrepassResetPipeline && this.conePrepassCoherentPipeline && this.conePrepassBoundaryPipeline
          && this.conePrepassComputeBindGroup && this.conePrepassBoundaryQueue && this.coneBoundaryCountSnapshot
          && this.coneDerivedFailureSnapshot
          && this.worldGiFramePipeline && this.worldGiCachePipeline && this.worldGiCacheBindGroup
          && this.worldGiCacheBuffer && this.worldGiFrameBuffer
          && (!this.coneFanout || (this.coneFanoutWorkerPipeline && this.coneFanoutReducerPipeline
            && this.coneFanoutSceneBindGroup && this.coneFanoutWorkerBindGroup && this.coneFanoutReducerBindGroup))
          // The active bundle's kernels read the store, so a lattice bundle
          // without its passes and table fails closed like any missing input.
          && (!this.splitPipelineLattice || (this.latticeKeyPipeline && this.latticeWorkerPipeline
            && this.latticeBuckets && this.latticeCorners && this.latticeControl
            && this.latticeKeyBindGroup && this.latticeKeySplitBindGroup && this.latticeWorkerBindGroup))))
        && (!this.rasterPrimary || (this.splitLodKeyView && this.splitLodDepthView))
        && (!this.rasterRigidActive || (this.rasterRigidPipeline && this.rasterRigidBridgePipeline
          && this.rasterRigidInputBindGroup && this.rasterRigidBindGroup && this.rasterRigidPrimaryGeometryView))
        && (!voxelLightBindingsRequired || voxelLightBindingsReady)
        // The seed plane's cleared value is read as a proof that no voxel leaf
        // covers the pixel, which is only true if this pass wrote the whole
        // plane this frame. Half-built prepass resources must fall back rather
        // than let the megakernel read a plane nobody filled.
        && (!this.primaryEntryPrepassEnabled || this.primaryEntryPrepassReady)
        && this.splitVisibilityBindGroup && this.splitLightingBindGroup && this.splitGeometryView);
    if (this.coneScale !== 1 && !usePrepass) {
      this.requestedBundleResourceFailure = `Requested SVO cone bundle at scale ${this.coneScale} has incomplete frame resources`;
      return unavailable();
    }
    if (splitRequested && !this.splitDiagnosticsActive && !useSplit) {
      this.requestedBundleResourceFailure = `Requested SVO split bundle at scale ${this.coneScale} has incomplete frame resources`;
      return unavailable();
    }
    const targetTexture = "width" in target ? target as GPUTexture : undefined;
    let targetView = target as GPUTextureView;
    if (targetTexture) {
      targetView = this.targetViews.get(targetTexture) ?? targetTexture.createView();
      this.targetViews.set(targetTexture, targetView);
    }
    // The persistent dry target and all G-buffer planes are read-only to the
    // subsequent water passes. Never reuse camera imagery for world queries:
    // encodeWaterWorldReflections still executes separately for each interface.
    const content = this.source?.derivedLightingContent;
    const derivedRequired = this.lightingOptions.coneTracingMode === "cones"
      || this.lightingOptions.globalIlluminationEnabled === true
      || this.lightingOptions.voxelSpecularReflectionsEnabled === true;
    if (this.experiments.surfaceMesh) this.pollSurfaceMeshReceipt();
    const reuseState = {
      enabled: this.renderTuning.rasterStillViewReuse,
      viewValid: this.visibilityViewValid,
      splitReady: useSplit,
      meshReady: this.surfaceMeshStatus?.state === "ready" && this.surfaceMeshStatus.drawn === true,
      derivedSettled: !derivedRequired || content?.settled === true,
      hasBodies: this.rigidBodiesRequested() && this.fixedRigidKey === undefined, waterShadows: this.experiments.waterShadows === true,
      diagnostic: this.disabledStages.size > 0 || this.splitDiagnosticsActive || this.experiments.primaryWorkMap === true || this.probeRequest !== undefined || this.identityPlanesInspected,
      // These optional caches can still converge without changing scene data.
      evolvingVisibilityCache: this.experiments.voxelLightCache !== false
        || (usePrepass && (this.splitPipelineLattice || this.lightingOptions.worldGiCacheEnabled === true)),
    };
    this.dryFrameReuseEligibility = dryFrameReuseReason(reuseState);
    const canRetainPrimary = this.bodyRect && this.experiments.surfaceMesh && this.rasterRigidActive
      && dryFrameReuseReason({ ...reuseState, hasBodies: false }) === "eligible";
    // A frame drawn while only the mesh receipt is outstanding is kept under
    // a pending key: an edit's build completes on the GPU in the frame its
    // voxels land, but its receipt arrives two frames later. The receipt then
    // confirms the kept frame if it was copied at or before the frame's
    // presentation, so the frame after it can be reused rather than drawn.
    const meshPendingOnly = this.experiments.surfaceMesh === true && this.dryFrameReuseEligibility === "mesh-pending"
      && dryFrameReuseReason({ ...reuseState, meshReady: true }) === "eligible";
    if (reuseState.meshReady) this.dryFrameReuse.confirmPendingMesh(this.surfaceMeshShadowReceipt, this.surfaceMeshStatusPresentation);

    const sceneKey: DryFrameReuseKey | undefined = (this.dryFrameReuseEligibility === "eligible" || canRetainPrimary || meshPendingOnly)
      && this.source && this.scene && targetTexture ? {
      viewRevision: this.visibilityViewRevision, parameterRevision: this.visibilityInputsRevision, controlRevision: this.dryFrameControlRevision,
      sourceRevision: this.source.revision, sceneRevision: this.scene.renderRevision ?? 0,
      meshReceipt: meshPendingOnly ? DRY_FRAME_PENDING_MESH_RECEIPT : this.surfaceMeshShadowReceipt, sceneMaintenanceActivity: this.source.structural?.sceneMaintenance?.activity ?? 0, derivedContentRevision: derivedRequired ? content?.revision ?? 0 : 0,
      source: this.source, scene: this.scene, bindings: this.bindGroup,
      pipeline: this.splitLightingPipeline!, optimizedPipeline: this.splitOptimizedLightingPipeline, precomputedPipeline: this.splitPrecomputedLightingPipeline, target: targetTexture, gBuffer: gBufferViews,
    } : undefined;
    const dryFrameKey = reuseState.hasBodies ? undefined : sceneKey;
    const primaryKey = canRetainPrimary ? sceneKey : undefined;
    // The presentation this frame's mesh passes encode, before they advance it.
    const meshPresentation = this.surfaceMeshPresentation;
    this.primaryRedrawRect = this.staticPrimaryReuse.matches(primaryKey) && this.previousBodyRect && this.bodyRect
      ? enclosingScreenRect(this.previousBodyRect, this.bodyRect) : undefined;
    const encodeSerial = ++this.dryEncodeSerial;
    if (this.sculptWallMesh && this.sculptWallBuild) {
      if (this.sculptWallSourceKey?.[0] !== this.scene?.fieldProgramBlocks || this.sculptWallSourceKey?.[1] !== this.scene?.primitiveRecords) {
        this.sculptWallSourceKey = [this.scene?.fieldProgramBlocks, this.scene?.primitiveRecords];
      }
      this.sculptWallMesh.encode(encoder, this.sculptSubstrate?.bakePlan, this.sculptWallSourceKey, this.bindGroup, this.sculptWallBuild);
    }
    if (this.dryFrameReuse.matches(dryFrameKey, this.surfaceMeshBuilderIdle)) {
      this.previousBodyRect = undefined; this.previousBodyShade = undefined;
      if (this.encodeResult?.sampledTargetView !== targetView) this.encodeResult = { encoded: true, sampledTargetView: targetView };
      return this.encodeResult;
    }
    if (this.rigidMotionSource) encoder.copyBufferToBuffer(this.rigidMotionSource, 0, this.rigidMotionUniformBuffer, 0, SVO_DRY_RIGID_MOTION_UNIFORM_BYTES);
    if (usePrepass && !useSplit) {
      const geometry = encoder.beginRenderPass({
        label: "Sparse voxel cone-prepass geometry",
        colorAttachments: [
          { view: this.conePrepassGeometryView!, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: "clear", storeOp: "store" },
          { view: this.conePrepassIdentityView!, clearValue: { r: 4294967295, g: 4294967295, b: 4294967295, a: 4294967295 }, loadOp: "clear", storeOp: "store" },
        ],
      });
      geometry.setPipeline(this.conePrepassGeometryPipeline!);
      geometry.setBindGroup(0, this.bindGroup);
      geometry.draw(3);
      geometry.end();
      const visibility = encoder.beginRenderPass({
        label: "Sparse voxel cone-prepass visibility",
        colorAttachments: [
          { view: this.conePrepassVisibilityView!, clearValue: { r: 4294967295, g: 4294967295, b: 4294967295, a: 4294967295 }, loadOp: "clear", storeOp: "store" },
        ],
      });
      visibility.setPipeline(this.conePrepassVisibilityPipeline!);
      visibility.setBindGroup(0, this.bindGroup);
      visibility.setBindGroup(1, this.conePrepassVisibilityBindGroup!);
      visibility.draw(3);
      visibility.end();
      // Relight deliberately consumes only the reduced visibility cache. Its
      // full-rate material/BRDF work never reads radiance, so omit this pass.
      const shade = encoder.beginRenderPass({
        label: "Sparse voxel reduced-rate opaque shading",
        colorAttachments: [
          { view: this.conePrepassRadianceView!, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: "clear", storeOp: "store" },
        ],
      });
      if (!this.disabledStages.has("reduced-shade")) {
        shade.setPipeline(this.conePrepassShadePipeline!);
        shade.setBindGroup(0, this.bindGroup);
        shade.setBindGroup(1, this.conePrepassShadeBindGroup!);
        shade.draw(3);
      }
      shade.end();
      tracePhase?.("cone-prepass");
    }
    if (useSplit) {
      const splitGroup = usePrepass ? 2 : 1;
        // A withheld primary still clears. The G-buffer has to be a defined
        // miss everywhere so the frame resolves to sky and the delta is exactly
        // what the traversal was worth; presenting whatever the last traced
        // frame left in the attachment would measure nothing and look right.
        const primaryWithheld = this.disabledStages.has("primary-traversal");
        if (primaryWithheld) {
          encoder.beginRenderPass({
            label: "Sparse voxel primary visibility · withheld",
            colorAttachments: [
              { view: gBufferViews.packedSurface, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: "clear", storeOp: "store" },
              { view: gBufferViews.identityMedia, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: "clear", storeOp: "store" },
            ],
            depthStencilAttachment: {
              view: gBufferViews.hardwareDepth,
              depthClearValue: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthClearValue,
              depthLoadOp: "clear",
              depthStoreOp: "store",
            },
          }).end();
        } else if (this.rasterPrimary) {
          this.encodeRasterPrimary(encoder, gBufferViews, usePrepass, splitGroup, tracePhase);
        } else {
          if (this.primaryEntryPrepassEnabled) {
            // The seam closes either way: a withheld stage that encoded no pass
            // is a true zero, and that is what the panel has to be able to say.
            if (this.primaryEntrySeedLive()) this.encodePrimaryEntryPrepass(encoder);
            tracePhase?.("primary-entry-prepass");
          }
          const visibility = encoder.beginRenderPass({
            label: "Sparse voxel primary visibility",
            colorAttachments: [
              { view: gBufferViews.packedSurface, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: "clear", storeOp: "store" },
              { view: gBufferViews.identityMedia, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: "clear", storeOp: "store" },
            ],
            depthStencilAttachment: {
              view: gBufferViews.hardwareDepth,
              depthClearValue: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthClearValue,
              depthLoadOp: "clear",
              depthStoreOp: "store",
            },
          });
          visibility.setPipeline(activeSplitVisibilityPipeline!);
          visibility.setBindGroup(0, this.bindGroup);
          if (usePrepass) visibility.setBindGroup(1, this.conePrepassBindGroup!);
          visibility.setBindGroup(splitGroup, this.splitVisibilityBindGroup!);
          visibility.draw(3);
          visibility.end();
        }
        if (!this.experiments.surfaceMesh) tracePhase?.("primary-traversal");
        else if (primaryWithheld) tracePhase?.("surface-mesh-draw");
        if (this.rasterPrimary && !this.experiments.surfaceMesh && !primaryWithheld && !this.disabledStages.has("scene-primitive")) {
          this.encodeScenePrimitivePrimary(encoder, gBufferViews, usePrepass, splitGroup, tracePhase);
        }
        if (rasterRigidEncoded && !primaryWithheld && (!this.experiments.surfaceMesh || this.identityPlanesInspected)) {
          const rigid = encoder.beginRenderPass({
            label: "Sparse voxel analytic rigid primary discovery",
            colorAttachments: [
              { view: gBufferViews.packedSurface, loadOp: "load", storeOp: "store" },
              { view: gBufferViews.identityMedia, loadOp: "load", storeOp: "store" },
              { view: this.rasterRigidPrimaryGeometryView!, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: "clear", storeOp: "store" },
            ],
            depthStencilAttachment: {
              view: gBufferViews.hardwareDepth,
              depthLoadOp: "load",
              depthStoreOp: "store",
            },
          });
          rigid.setPipeline(this.rasterRigidPipeline!);
          rigid.setBindGroup(0, this.rasterRigidInputBindGroup!);
          rigid.draw(SVO_RIGID_RASTER_CONTRACT.verticesPerProxy, SVO_RIGID_RASTER_CONTRACT.maximumBodies);
          rigid.end();
          const bridge = encoder.beginRenderPass({
            label: "Sparse voxel raster-rigid certificate bridge",
            colorAttachments: [
              { view: this.splitGeometryView!, loadOp: "load", storeOp: "store" },
              { view: this.splitOpaqueIdentityView!, loadOp: "load", storeOp: "store" },
            ],
          });
          bridge.setPipeline(this.rasterRigidBridgePipeline!);
          bridge.setBindGroup(0, this.rasterRigidInputBindGroup!);
          bridge.setBindGroup(1, this.rasterRigidBindGroup!);
          bridge.draw(SVO_RIGID_RASTER_CONTRACT.verticesPerProxy, SVO_RIGID_RASTER_CONTRACT.maximumBodies);
          bridge.end();
          tracePhase?.("rigid-discovery");
        }
        // Nothing to close a seam around once the primary is withheld, and the
        // pass would otherwise charge the seam node for reading an empty
        // G-buffer.
        if (this.silhouetteRefinementEnabled && !primaryWithheld) {
          const seam = encoder.beginRenderPass({
            label: "Sparse voxel primary seam closure",
            colorAttachments: [
              { view: gBufferViews.packedSurface, loadOp: "load", storeOp: "store" },
              { view: gBufferViews.identityMedia, loadOp: "load", storeOp: "store" },
            ],
            depthStencilAttachment: {
              view: gBufferViews.hardwareDepth,
              depthLoadOp: "load",
              depthStoreOp: "store",
            },
          });
          seam.setPipeline(this.primarySeamClosurePipeline!);
          seam.setBindGroup(0, this.bindGroup);
          if (usePrepass) seam.setBindGroup(1, this.conePrepassBindGroup!);
          seam.setBindGroup(splitGroup, this.splitLightingBindGroup!);
          if (this.rasterAo) seam.setBindGroup(2, this.rasterAo.consumer!);
          if (voxelLightBindingsRequired) seam.setBindGroup(splitGroup + 1, this.voxelLightConsumerBindGroup!);
          seam.draw(3);
          seam.end();
          tracePhase?.("seam-closure");
        }
      // Band seam on fence-partitioned sampling frames: everything above is
      // primary visibility, everything until the next seam is lighting
      // visibility. The reassignment is load-bearing — the old encoder was
      // submitted by the boundary and must not be encoded into again.
      if (bandPartitioner) encoder = bandPartitioner.boundary("svo-primary");

      if (this.voxelLightActive && !this.disabledStages.has("voxel-light-cache")
        && this.voxelLightDemandPipeline && this.voxelLightPopulatePipeline
        && this.voxelLightDemandBindGroup && this.voxelLightPopulateBindGroup
        && this.voxelLightRequestBuffer && this.voxelLightQueueBuffer) {
        encoder.clearBuffer(this.voxelLightRequestBuffer);
        encoder.clearBuffer(this.voxelLightQueueBuffer, 0, SVO_DRY_VOXEL_LIGHT_CACHE_CONTRACT.queueHeaderWords * 4);
        const cacheGroup = splitGroup + 1;
        const demand = encoder.beginComputePass({ label: "Sparse voxel directional-light cache demand" });
        demand.setPipeline(this.voxelLightDemandPipeline);
        demand.setBindGroup(0, this.bindGroup);
        if (usePrepass) demand.setBindGroup(1, this.conePrepassBindGroup!);
        demand.setBindGroup(splitGroup, this.splitLightingBindGroup!);
        demand.setBindGroup(cacheGroup, this.voxelLightDemandBindGroup);
        demand.dispatchWorkgroups(Math.ceil(this.targetWidth / 8), Math.ceil(this.targetHeight / 8));
        demand.end();
        const populate = encoder.beginComputePass({ label: "Sparse voxel directional-light cache population" });
        populate.setPipeline(this.voxelLightPopulatePipeline);
        populate.setBindGroup(0, this.bindGroup);
        if (usePrepass) populate.setBindGroup(1, this.conePrepassBindGroup!);
        populate.setBindGroup(splitGroup, this.splitLightingBindGroup!);
        populate.setBindGroup(cacheGroup, this.voxelLightPopulateBindGroup);
        populate.dispatchWorkgroups(Math.ceil(SVO_DRY_VOXEL_LIGHT_CACHE_CONTRACT.populationBudget / 64));
        populate.end();
        // Its own boundary: both dispatches used to fall inside whichever phase
        // closed next, which priced a bounded per-frame drain as part of the
        // cone stage and left the cache node with nothing to report.
        tracePhase?.("voxel-light-cache");
      }

      const skyEnabled = !this.disabledStages.has("sky-lighting");
      const surfacesEnabled = !this.disabledStages.has("deferred-lighting");
      this.rasterLightingCapability.coneMode = this.lightingOptions.coneTracingMode ?? DEFAULT_SVO_LIGHTING_OPTIONS.coneTracingMode;
      this.rasterLightingCapability.globalIllumination = this.lightingOptions.globalIlluminationEnabled === true;
      this.rasterLightingCapability.precomputedVisibility = this.rasterAo?.visibilityEnabled === true;
      const precomputedLighting = !!this.splitPrecomputedLightingPipeline && this.rasterLightingCapability.precomputedVisibility
        && canUseOpaqueRasterLighting(this.scene, this.rasterLightingCapability);
      const surfacePipeline = precomputedLighting ? this.splitPrecomputedLightingPipeline! : this.splitOptimizedLightingPipeline && (canUseOpaqueRasterLighting(this.scene, this.rasterLightingCapability) || usePrepass && canUseOpaqueConeLighting(this.scene, {
          coneMode: this.lightingOptions.coneTracingMode ?? DEFAULT_SVO_LIGHTING_OPTIONS.coneTracingMode,
          hierarchyReady: this.derivedLightingReady(),
          globalIllumination: this.lightingOptions.globalIlluminationEnabled === true,
          reconstruction: this.renderTuning.coneRadianceReconstruction,
        })) ? this.splitOptimizedLightingPipeline : this.splitLightingPipeline!;
      // A moving body relights its own pixels and its shadow's while the rest of the primary is retained: the
      // material-only shader reads its geometry, redrawn only inside the scissor, and its visibility from the raster
      // producers. The producers' input guard checks that every pixel outside the scissor reads the same visibility
      // as last frame, and the range guard that the AO footprint normalisation is unchanged; either failing redraws
      // the whole frame through the producer's indirect draw, so the last frame's lighting stands only where exact.
      let shade: ScreenRect | undefined;
      const width = targetTexture!.width, height = targetTexture!.height;
      this.bodyShadeDecline = !this.primaryRedrawRect ? "primary" : !this.bodyShade || !this.previousBodyShade ? "bounds"
        : this.bodyShadeTarget !== targetView ? "target" : !precomputedLighting || usePrepass ? "lighting"
        : !skyEnabled || !surfacesEnabled || !this.rasterAo?.partialShadeReady ? "stages" : undefined;
      const current = this.bodyShade, previous = this.previousBodyShade, redrawn = this.primaryRedrawRect;
      if (!this.bodyShadeDecline && current && previous && redrawn) {
        // The margin covers the shader's own neighbourhood reads of the redrawn geometry.
        shade = expandScreenRect(enclosingScreenRect(enclosingScreenRect(previous.shadow, current.shadow), redrawn), 16, width, height);
        if (shade.width * shade.height > .5 * width * height) { this.bodyShadeDecline = `area ${shade.width}x${shade.height}`; shade = undefined; }
      }
      this.bodyShadeRect = shade;
      if (this.rasterAo && this.rasterAoPipelines) {
        const sourceRevision = this.source?.revision, sceneRevision = this.scene?.renderRevision;
        if (this.shadowReuseKey === undefined || this.shadowReuseSourceRevision !== sourceRevision
          || this.shadowReuseSceneRevision !== sceneRevision || this.shadowReuseReceipt !== this.surfaceMeshShadowReceipt) {
          this.shadowReuseSourceRevision = sourceRevision; this.shadowReuseSceneRevision = sceneRevision;
          this.shadowReuseReceipt = this.surfaceMeshShadowReceipt;
          this.shadowReuseKey = `${sourceRevision}:${sceneRevision}:${this.surfaceMeshShadowReceipt}`;
        }
        this.rasterAoTrace = tracePhase;
        this.completeRasterShadows ??= () => this.rasterAoTrace?.("raster-sun-shadows");
        this.completeRasterAo ??= () => this.rasterAoTrace?.("screen-contact-ao");
        this.rasterAo.setTriangleCasters(this.triangleShadowCasters);
        this.rasterAo.encode(encoder, this.rasterAoPipelines, this.bindGroup, this.surfaceMeshDrawGroup!,
          this.splitLightingBindGroup!, this.surfaceMeshState!, this.surfaceMeshArena!.size / 32, this.lightingOptions.ambientOcclusionEnabled, this.lightingOptions.shadowsEnabled,
          this.completeRasterShadows, this.completeRasterAo,
          this.experiments.rasterShadowPassReuse !== false && surfaceMeshGeometrySettled(this.surfaceMeshStatus)
            ? this.shadowReuseKey : undefined, this.drawImportedShadows,
          this.visibilityViewValid && this.renderTuning.rasterStillViewReuse && !this.experiments.waterShadows && this.disabledStages.size===0 && !this.rigidBodiesRequested()
            ? `${this.visibilityViewRevision}:${this.visibilityInputsRevision}` : undefined,
          precomputedLighting && !usePrepass && this.rigidBodiesRequested() ? { shade, temporal: this.rasterTemporalFrame(encodeSerial) } : undefined);
        this.rasterAoTrace = undefined;
      }

      // Encode follows the ACTIVE bundle, never the requested option: its
      // kernels read either the lattice store or the prepass planes, and only
      // that source is produced. The lattice arm replaces the compact march,
      // its fan-out and its reduction; lattice bundles compile GI out, so no
      // world-GI prelude has anything to feed.
      if (usePrepass && !this.voxelLightExclusive && this.splitPipelineLattice) {
        const lattice = SVO_LATTICE_VISIBILITY_CONTRACT;
        const control = this.latticeControl!;
        // The store persists; only this frame's miss count starts over. The
        // march is a fixed direct grid that strides over whatever the key
        // pass appended, so nothing is read back or dispatched indirectly.
        this.refreshLatticeGeneration();
        encoder.clearBuffer(control, 4 * lattice.missCountWord, Uint32Array.BYTES_PER_ELEMENT);
        const keys = encoder.beginComputePass({ label: "Sparse voxel lattice visibility keys" });
        keys.setPipeline(this.latticeKeyPipeline!);
        keys.setBindGroup(0, this.bindGroup);
        keys.setBindGroup(1, this.latticeKeyBindGroup!);
        keys.setBindGroup(2, this.latticeKeySplitBindGroup!);
        keys.dispatchWorkgroups(Math.ceil(this.targetWidth / lattice.keyWorkgroupSize[0]),
          Math.ceil(this.targetHeight / lattice.keyWorkgroupSize[1]));
        keys.end();
        tracePhase?.("lattice-visibility-keys");
        const cones = encoder.beginComputePass({ label: "Sparse voxel lattice cone visibility" });
        cones.setPipeline(this.latticeWorkerPipeline!);
        cones.setBindGroup(0, this.coneFanoutSceneBindGroup!);
        cones.setBindGroup(1, this.latticeWorkerBindGroup!);
        cones.dispatchWorkgroups(lattice.marchWorkgroups);
        cones.end();
        this.pollLatticeOverflow(encoder);
        tracePhase?.("lattice-visibility-cones");
      } else if (usePrepass && !this.voxelLightExclusive) {
        if (this.experiments.clearConeQueueWithBlit) encoder.clearBuffer(this.conePrepassBoundaryQueue!, 0, 16);
        const coherent = encoder.beginComputePass({ label: "Sparse voxel compact cone visibility" });
        if (!this.experiments.clearConeQueueWithBlit && !this.experiments.inlineConeBoundaries) {
          coherent.setPipeline(this.conePrepassResetPipeline!);
          coherent.setBindGroup(0, this.bindGroup);
          coherent.setBindGroup(1, this.conePrepassComputeBindGroup!);
          coherent.setBindGroup(splitGroup, this.splitLightingBindGroup!);
          if (voxelLightBindingsRequired) coherent.setBindGroup(splitGroup + 1, this.voxelLightConsumerBindGroup!);
          coherent.dispatchWorkgroups(1);
        }
        coherent.setPipeline(this.conePrepassCoherentPipeline!);
        coherent.setBindGroup(0, this.bindGroup);
        coherent.setBindGroup(1, this.conePrepassComputeBindGroup!);
        coherent.setBindGroup(splitGroup, this.splitLightingBindGroup!);
        if (voxelLightBindingsRequired) coherent.setBindGroup(splitGroup + 1, this.voxelLightConsumerBindGroup!);
        coherent.dispatchWorkgroups(Math.ceil(this.conePrepassWidth / 8), Math.ceil(this.conePrepassHeight / 8));
        if (this.conePrepassBoundaryQueueActive) {
          coherent.setPipeline(this.conePrepassBoundaryPipeline!);
          coherent.dispatchWorkgroups(Math.ceil(this.conePrepassWidth * this.conePrepassHeight / 64));
        }
        coherent.end();
        // The same bounded queue is recycled below for silhouette work. Keep
        // the compact-pass metric stable for diagnostics before resetting it.
        encoder.copyBufferToBuffer(this.conePrepassBoundaryQueue!, 0,
          this.coneBoundaryCountSnapshot!, 0, Uint32Array.BYTES_PER_ELEMENT);
        encoder.copyBufferToBuffer(this.conePrepassBoundaryQueue!, Uint32Array.BYTES_PER_ELEMENT,
          this.coneDerivedFailureSnapshot!, 0, 2 * Uint32Array.BYTES_PER_ELEMENT);
        // Closed before the optional fan-out so the compact march is priced on
        // its own; the fan-out then reports as itself below rather than being
        // folded into a phase named for a pass it is not part of.
        tracePhase?.("compact-cone-lighting");
        if (this.coneFanout) {
          const fanout = encoder.beginComputePass({ label: "Sparse voxel cone sample fan-out" });
          fanout.setPipeline(this.coneFanoutWorkerPipeline!);
          fanout.setBindGroup(0, this.coneFanoutSceneBindGroup!);
          fanout.setBindGroup(1, this.coneFanoutWorkerBindGroup!);
          fanout.dispatchWorkgroups(
            Math.ceil(this.conePrepassWidth / SVO_CONE_FANOUT_CONTRACT.workgroupSize[0]),
            Math.ceil(this.conePrepassHeight / SVO_CONE_FANOUT_CONTRACT.workgroupSize[1]),
            SVO_CONE_FANOUT_CONTRACT.lightLayerBase + this.coneFanoutLightCount,
          );
          fanout.end();
          const reduce = encoder.beginComputePass({ label: "Sparse voxel cone sample reduction" });
          reduce.setPipeline(this.coneFanoutReducerPipeline!);
          reduce.setBindGroup(0, this.coneFanoutReducerBindGroup!);
          reduce.dispatchWorkgroups(
            Math.ceil(this.conePrepassWidth / SVO_CONE_FANOUT_CONTRACT.workgroupSize[0]),
            Math.ceil(this.conePrepassHeight / SVO_CONE_FANOUT_CONTRACT.workgroupSize[1]),
          );
          reduce.end();
          tracePhase?.("cone-fanout");
        }

        if (!reconstructReducedRadiance && this.lightingOptions.globalIlluminationEnabled === true) {
          // The cache is world-space and source-owned: camera motion changes
          // which keys are queried but never invalidates entries. Only source,
          // authored-scene, or lighting-contract changes clear it. Its output is
          // a GI closure, not final surface radiance, so only the full-rate
          // relight modes are allowed to consume it as such.
          // Cache-off still publishes this frame's GI closure. Only persistent
          // lookup/insertion is disabled; reduced relight must never read an
          // empty closure merely because the user disabled the optimization.
          this.device.queue.writeBuffer(this.worldGiFrameBuffer!, SVO_DRY_WORLD_GI_CACHE_CONTRACT.cacheEnabledOffsetBytes,
            new Uint32Array([this.lightingOptions.worldGiCacheEnabled === true ? 1 : 0]));
          if (this.worldGiCacheDirty && this.lightingOptions.worldGiCacheEnabled === true) {
            encoder.clearBuffer(this.worldGiCacheBuffer!);
            this.worldGiCacheDirty = false;
          }
          const gi = encoder.beginComputePass({ label: "Sparse voxel persistent world GI cache" });
          gi.setPipeline(this.worldGiFramePipeline!);
          gi.setBindGroup(0, this.bindGroup);
          gi.setBindGroup(1, this.conePrepassShadeBindGroup!);
          gi.setBindGroup(2, this.worldGiCacheBindGroup!);
          if (voxelLightBindingsRequired) gi.setBindGroup(3, this.voxelLightConsumerBindGroup!);
          gi.dispatchWorkgroups(1);
          gi.setPipeline(this.worldGiCachePipeline!);
          gi.setBindGroup(0, this.bindGroup);
          gi.setBindGroup(1, this.conePrepassShadeBindGroup!);
          gi.setBindGroup(2, this.worldGiCacheBindGroup!);
          if (voxelLightBindingsRequired) gi.setBindGroup(3, this.voxelLightConsumerBindGroup!);
          gi.dispatchWorkgroups(Math.ceil(this.conePrepassWidth / 8), Math.ceil(this.conePrepassHeight / 8));
          gi.end();
          this.worldGiGatherEncoded = true;
          tracePhase?.("world-gi-cache");
        }
      }
      // Band seam: lighting visibility (voxel light cache, cone stage, world
      // GI) ends here; the reduced-rate and deferred shading follow.
      if (bandPartitioner) encoder = bandPartitioner.boundary("svo-lighting");

      if (usePrepass && reconstructReducedRadiance && !this.voxelLightExclusive) {
        // Reconstruction modes interpolate a complete reduced-rate material
        // result. The world-GI cache above deliberately stores only
        // {indirect radiance, visibility}; using that texture as final radiance
        // made directly lit terrain nearly black. Evaluate the full material at
        // reduced rate after visibility is ready, then let the deferred pass
        // reconstruct this colour with its depth/normal/identity guide.
        const shade = encoder.beginRenderPass({
          label: "Sparse voxel reduced-rate opaque shading",
          colorAttachments: [{
            view: this.conePrepassRadianceView!,
            clearValue: { r: 0, g: 0, b: 0, a: -1 },
            loadOp: "clear",
            storeOp: "store",
          }],
        });
        // Withholding the draw keeps the clear, so the reconstruction below
        // guides off a defined (empty) reduced result instead of last frame's.
        if (!this.disabledStages.has("reduced-shade")) {
          shade.setPipeline(this.conePrepassShadePipeline!);
          shade.setBindGroup(0, this.bindGroup);
          shade.setBindGroup(1, this.conePrepassShadeBindGroup!);
          shade.draw(3);
        }
        shade.end();
        tracePhase?.("reduced-shade");
      }

      // One pass, two draws over complementary depth tests: sky takes the miss
      // pixels and the deferred shader takes the rest, so together they write
      // every pixel exactly once. They were two passes so sky could carry its
      // own seam, and that seam cost a full store and reload of the HDR
      // attachment (~0.5 ms at 3456×1744 on a tiler) to price a draw that is
      // mostly the clear it already pays for. Sky's switch still withholds its
      // draw; its time now reads inside deferred lighting.
      const loadOp: GPULoadOp = shade ? "load" : "clear";
      const cachedLighting = this.deferredLightingPass;
      const cachedColor = (cachedLighting?.colorAttachments as GPURenderPassColorAttachment[] | undefined)?.[0];
      if (!cachedLighting || cachedLighting.depthStencilAttachment?.view !== gBufferViews.hardwareDepth
        || cachedColor!.view !== targetView || cachedColor!.loadOp !== loadOp) {
        this.deferredLightingPass = {
          label: "Sparse voxel deferred dry lighting",
          colorAttachments: [{ view: targetView, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp, storeOp: "store" }],
          depthStencilAttachment: { view: gBufferViews.hardwareDepth, depthReadOnly: true },
        };
      }
      const lighting = encoder.beginRenderPass(this.deferredLightingPass!);
      if (skyEnabled || surfacesEnabled) {
        lighting.setBindGroup(0, this.bindGroup);
        if (usePrepass) lighting.setBindGroup(1, this.conePrepassBindGroup!);
        lighting.setBindGroup(splitGroup, this.splitLightingBindGroup!);
        if (this.rasterAo) lighting.setBindGroup(2, this.rasterAo.consumer!);
        if (voxelLightBindingsRequired) lighting.setBindGroup(splitGroup + 1, this.voxelLightConsumerBindGroup!);
      }
      if (shade) {
        const fullFrame = this.rasterAo!.rangeChangedDrawArgs;
        if (shade.width && shade.height) {
          lighting.setScissorRect(shade.x, shade.y, shade.width, shade.height);
          lighting.setPipeline(this.splitSkyLightingPipeline!); lighting.draw(3);
          lighting.setPipeline(surfacePipeline); lighting.draw(3);
          lighting.setScissorRect(0, 0, width, height);
        }
        lighting.setPipeline(this.splitSkyLightingPipeline!); lighting.drawIndirect(fullFrame, 0);
        lighting.setPipeline(surfacePipeline); lighting.drawIndirect(fullFrame, 0);
      } else {
        // Withheld, the miss pixels keep the clear: they go black rather than
        // keeping the previous sky, and the delta is what the sky resolve was worth.
        if (skyEnabled) {
          lighting.setPipeline(this.splitSkyLightingPipeline!);
          lighting.draw(3);
        }
        // Withheld, the surface pixels keep the clear — the frame's geometry goes
        // black while the sky stays, so the delta is the whole cost of deferred
        // shading and the image says which half is missing.
        if (surfacesEnabled) {
          if (usePrepass && reconstructReducedRadiance && this.experiments.singlePassReconstruction === false) {
            lighting.setPipeline(this.splitReconstructedLightingPipeline!);
            lighting.draw(3);
          }
          lighting.setPipeline(surfacePipeline);
          lighting.draw(3);
        }
      }
      lighting.end();
      tracePhase?.("deferred-lighting");
      // Band seam: deferred shading ends here; interfaces, composite, overlays
      // and present accumulate on the fresh encoder as the final band.
      if (bandPartitioner) encoder = bandPartitioner.boundary("svo-shading");
    } else {
      const pass = encoder.beginRenderPass({
        label: "Sparse voxel dry scene",
        colorAttachments: [
          { view: targetView, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: "clear", storeOp: "store" },
          { view: gBufferViews.packedSurface, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: "clear", storeOp: "store" },
          { view: gBufferViews.identityMedia, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: "clear", storeOp: "store" },
        ],
        depthStencilAttachment: {
          view: gBufferViews.hardwareDepth,
          depthClearValue: SVO_GBUFFER_RENDER_TARGET_CONTRACT.depthClearValue,
          depthLoadOp: "clear",
          depthStoreOp: "store",
        },
      });
      // The inline arm marches and shades in one draw, so it is the primary and
      // the deferred lighting at once; either switch withholds the whole thing,
      // and its row is priced as the pair it actually is.
      if (!this.disabledStages.has("primary-traversal") && !this.disabledStages.has("deferred-lighting")) {
        pass.setPipeline(usePrepass ? this.coneReducedPipeline! : this.pipeline!);
        pass.setBindGroup(0, this.bindGroup);
        if (usePrepass) pass.setBindGroup(1, this.conePrepassBindGroup!);
        pass.draw(3);
      }
      pass.end();
      tracePhase?.("inline-traversal-shading");
      // The inline arm marches and shades in one draw, and the panel already
      // prices it as that pair under the primary row; the band seam follows
      // the same attribution so the megakernel never hides in the composite.
      if (bandPartitioner) encoder = bandPartitioner.boundary("svo-primary");
    }
    this.lastPickingTarget = targetTexture;
    this.dryFrameReuse.publish(dryFrameKey, meshPresentation);
    this.staticPrimaryReuse.publish(primaryKey);
    this.previousBodyRect = this.bodyRect;
    this.previousBodyShade = this.bodyShade;
    this.bodyShadeTarget = useSplit ? targetView : undefined;
    if (this.encodeResult?.sampledTargetView !== targetView) this.encodeResult = { encoded: true, sampledTargetView: targetView };
    return this.encodeResult;
  }

  destroy(): void {
    this.sculptWallMesh?.destroy();
    this.sculptSubstrate?.destroy();
    this.waterWorldReflections?.destroy();
    this.probeBuffers?.destroy();
    this.probeTarget?.destroy();
    this.probeBuffers = undefined;
    this.probeTarget = undefined;
    this.probeTargetView = undefined;
    this.probeBindGroup = undefined;
    this.probePipeline = undefined;
    this.probeRequest = undefined;
    this.brickProbeBuffers?.destroy();
    this.brickProbeBuffers = undefined;
    this.brickProbeBindGroup = undefined;
    this.brickProbePipeline = undefined;
    this.brickCandidateBuffer?.destroy();
    this.brickRasterPublicationBuffer?.destroy();
    this.brickCoverageCountBuffer?.destroy();
    this.brickCoverageCandidateBuffer?.destroy();
    this.bandStateBuffer?.destroy();
    this.bandParamsBuffer?.destroy();
    this.coverageAuditBuffer?.destroy();
    this.coverageAuditReadback?.destroy();
    this.scenePrimitiveOverflowPublicationBuffer?.destroy();
    this.coverageOverflowIndirectBuffer?.destroy();
    this.scenePrimitiveOverflowPublicationBuffer = undefined;
    this.coverageOverflowIndirectBuffer = undefined;
    this.brickOverflowArgsBindGroup = undefined;
    this.scenePrimitiveOverflowArgsBindGroup = undefined;
    this.coverageOverflowArgsPipeline = undefined;
    this.bandStateBuffer = undefined;
    this.bandParamsBuffer = undefined;
    this.coverageAuditBuffer = undefined;
    this.coverageAuditReadback = undefined;
    this.bandComputeBindGroup = undefined;
    this.bandReadBindGroup = undefined;
    this.bandClassifyPipeline = undefined;
    this.bandResolvePipeline = undefined;
    this.brickCandidateBuffer = undefined;
    this.brickInstanceBuffer = undefined;
    this.brickSortStateBuffer = undefined;
    this.brickRasterPublicationBuffer = undefined;
    this.brickSortStateOffsetBytes = 0;
    this.brickInstanceOffsetBytes = 0;
    this.brickCoverageCountBuffer = undefined;
    this.brickCoverageCandidateBuffer = undefined;
    this.brickCoveragePipeline = undefined;
    this.brickCoverageResolvePipeline = undefined;
    this.brickLodResolvePipeline = undefined;
    this.brickExactResolvePipeline = undefined;
    this.brickCoverageOverflowPipeline = undefined;
    this.brickCoverageWidth = 0;
    this.brickCoverageHeight = 0;
    this.scenePrimitiveRasterPipeline = undefined;
    this.importedSurfacePipeline = undefined;
    this.importedCutPipeline = undefined;
    this.importedSurfaceSelectPipeline = undefined;
    this.importedSurfaceLodRecords?.destroy(); this.importedSurfaceDrawArgs?.destroy();
      this.importedSurfaceInstanceIds?.destroy(); this.importedSurfaceGroupRecords?.destroy();
    this.importedSurfaceLodRecords = undefined; this.importedSurfaceDrawArgs = undefined; this.importedSurfaceLodGroup = undefined;
    this.importedShadowGroups = [];
    for (const mesh of this.importedSurfaceMeshes.values()) { mesh.vertices.destroy(); mesh.indices.destroy(); }
    this.importedSurfaceMeshes.clear();
    this.scenePrimitiveCoveragePipeline = undefined;
    this.scenePrimitiveLodResolvePipeline = undefined;
    this.scenePrimitiveComputeArgsPipeline = undefined;
    this.scenePrimitiveComputeResolvePipeline = undefined;
    this.scenePrimitiveDepthBridgePipeline = undefined;
    this.scenePrimitiveCoverageResolvePipeline = undefined;
    this.scenePrimitiveCoverageOverflowPipeline = undefined;
    this.brickLeafCapacity = 0;
    this.primaryEntryPublicationBuffer?.destroy();
    this.primaryEntrySeed?.destroy();
    this.primaryEntryDepth?.destroy();
    this.primaryEntryPublicationBuffer = undefined;
    this.primaryEntrySeed = undefined;
    this.primaryEntrySeedView = undefined;
    this.primaryEntryDepth = undefined;
    this.primaryEntryDepthView = undefined;
    this.primaryEntryCullBindGroup = undefined;
    this.primaryEntryDrawBindGroup = undefined;
    this.primaryEntryCullPipeline = undefined;
    this.primaryEntryDrawPipeline = undefined;
    this.primaryEntry.reset();
    this.primaryEntryLeafCapacity = 0;
    this.splitGeometry?.destroy();
    this.splitOpaqueIdentity?.destroy();
    this.primaryWorkMap?.destroy();
    this.splitLodKey?.destroy();
    this.splitLodDepth?.destroy();
    this.rasterRigidPrimaryGeometry?.destroy();
    this.splitGeometry = undefined;
    this.splitGeometryView = undefined;
    this.splitOpaqueIdentity = undefined;
    this.splitOpaqueIdentityView = undefined;
    this.primaryWorkMap = undefined;
    this.primaryWorkMapView = undefined;
    this.scenePrimitiveComputeDepth?.destroy();
    this.scenePrimitiveComputeQueue?.destroy();
    this.scenePrimitiveComputeIndirect?.destroy();
    this.scenePrimitiveComputeDepth = undefined;
    this.scenePrimitiveComputeDepthView = undefined;
    this.scenePrimitiveComputeQueue = undefined;
    this.scenePrimitiveComputeIndirect = undefined;
    this.scenePrimitiveComputeOutputBindGroup = undefined;
    this.scenePrimitiveDepthBridgeBindGroup = undefined;
    this.splitLodKey = undefined;
    this.splitLodKeyView = undefined;
    this.splitLodDepth = undefined;
    this.splitLodDepthView = undefined;
    this.rasterRigidPrimaryGeometry = undefined;
    this.rasterRigidPrimaryGeometryView = undefined;
    this.splitVisibilityBindGroup = undefined;
    this.splitLightingBindGroup = undefined;
    this.rasterRigidInputBindGroup = undefined;
    this.rasterRigidBindGroup = undefined;
    this.splitVisibilityPipeline = undefined;
    this.primarySeamClosurePipeline = undefined;
    this.splitLightingPipeline = undefined;
    this.splitOptimizedLightingPipeline = undefined;
    this.splitPrecomputedLightingPipeline = undefined;
    this.splitReconstructedLightingPipeline = undefined;
    this.splitSkyLightingPipeline = undefined;
    this.rasterRigidPipeline = undefined;
    this.rasterRigidDirectPipeline = undefined;
    this.rasterRigidBridgePipeline = undefined;
    this.conePrepassResetPipeline = undefined;
    this.conePrepassCoherentPipeline = undefined;
    this.conePrepassBoundaryPipeline = undefined;
    this.worldGiFramePipeline = undefined;
    this.worldGiCachePipeline = undefined;
    this.coneFanoutWorkerPipeline = undefined;
    this.coneFanoutReducerPipeline = undefined;
    this.coneFanoutSceneBindGroup = undefined;
    this.splitPipelineScale = undefined;
    this.releaseConePrepassTargets();
    this.releaseVoxelLightCache();
    this.voxelLightDemandPipeline = undefined;
    this.voxelLightPopulatePipeline = undefined;
    this.voxelLightConsumerLayout = undefined;
    this.voxelLightDemandLayout = undefined;
    this.voxelLightPopulateLayout = undefined;
    this.worldGiCacheBuffer?.destroy();
    this.worldGiFrameBuffer?.destroy();
    this.worldGiCacheBuffer = undefined;
    this.worldGiFrameBuffer = undefined;
    this.worldGiCacheLayout = undefined;
    this.worldGiCacheDirty = true;
    this.conePrepassGeometryPipeline = undefined;
    this.conePrepassVisibilityPipeline = undefined;
    this.conePrepassShadePipeline = undefined;
    this.coneReducedPipeline = undefined;
    this.conePipelineScale = undefined;
    this.splitPipelineBundles.clear();
    this.splitPipelineCompiles.clear();
    this.conePipelineBundles.clear();
    this.conePipelineCompiles.clear();
    this.rasterAo?.destroy();
    this.sceneArenaBuffer.destroy();
    this.paramsBuffer.destroy();
    this.voxelSpecularCounters.destroy();
    this.surfaceMeshDrawCache = undefined;
    this.surfaceMeshPass = undefined;
    this.deferredLightingPass = undefined;
    this.encodeResult = undefined;
    this.surfaceMeshReadback?.destroy();
    this.surfaceMeshState?.destroy();
    this.surfaceMeshCullIndirect?.destroy();
    this.surfaceMeshArena?.destroy();
    this.surfaceMeshEmptyMaintenance?.destroy();
    this.surfaceMeshWork?.destroy();
    this.surfaceMeshVisible?.destroy();
    this.lightingBuffer.destroy();
    this.rigidCutAtlas.destroy();
    this.rigidMotionUniformBuffer.destroy();
    this.coneFanoutFrameBuffer?.destroy();
    this.coneFanoutFrameBuffer = undefined;
    this.releaseLatticeBuffers();
    this.latticePlaceholder?.destroy();
    this.latticePlaceholder = undefined;
    this.splitPipelineLattice = false;
    this.splitPipelineGlobalIllumination = false;
    this.surfaceTextures.destroy();
    this.nodeMipFallbackAtlas.destroy();
    this.nodeMipFallbackDirectory.destroy();
    this.nodeMipFallbackDirectPageTable.destroy();
    this.nodeMipPageValidityFallback.destroy();
    this.tetrahedralRadianceFallback.forEach((texture) => texture.destroy());
    this.tetrahedralRadianceBlackFallback.destroy();
    this.tetrahedralRadiancePageValidityFallback.destroy();
    this.tetrahedralRadianceBlackPages?.destroy();
    this.tetrahedralRadianceBlackPages = undefined;
    this.tetrahedralRadianceBlackPagesView = undefined;
    this.gBufferTargets.destroy();
    this.pickingReadback.destroy();
    this.lastPickingTarget = undefined;
    this.pickingFrameToken += 1;
    this.bindGroup = undefined;
    this.primitiveCandidateArena = undefined;
    this.paramsWords = undefined;
  }

}
