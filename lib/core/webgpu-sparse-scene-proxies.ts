import { WebgpuSculptSubstrate } from "../svo/features/scene-publication/webgpu-sculpt-substrate";
import { DUAL_GRID_WORDS_PER_VOXEL, dualGridPointWGSL } from "../svo/features/meshing/dual-grid-layout";
import type { ProceduralSolidField } from "./procedural-solid";
import { VOXEL_MATERIAL_IDS } from "./voxel-scene";
import { ProceduralSolidPublication } from "./procedural-solid-upload";
import { SCENE_ENVIRONMENT_OWNER_BASE } from "./webgpu-rigid-body";
import { packSvoSculptCuts, SVO_SCULPT_CUT_ARENA_WORDS, svoSculptCutsWGSL, intersectsSvoSculptPrimitiveBounds, SVO_SCULPT_MATERIAL_OFFSET, SVO_SCULPT_OWNER_MASK_OFFSET_WORDS, SVO_SCULPT_OWNER_MASK_WORDS } from "../svo/features/scene-publication/svo-sculpt-cuts";
import { proceduralSolidRenderWGSL } from "./procedural-solid-render.wgsl";
import { svoDualMarchingCubesCachedFitWGSL } from "../svo/features/meshing/dual-marching-cubes";
import { svoDualContouringFitWGSL } from "../svo/features/meshing/dual-contouring";
import { svoRenderTerrainSamplingWGSL } from "../svo/features/construction/svo-render-terrain-sampling";
import { svoCellContourFitWGSL } from "../svo/features/construction/svo-cell-contour-fit";
import { TerrainEditPages } from "./live-terrain-overlay";
import {
  SPARSE_BRICK_INVALID_INDEX,
  SPARSE_BRICK_NO_OWNER,
  packMaterialOwner,
  sparseBrickDispatchDimensions,
  sparseBrickSceneGeometryCodecWGSL,
  sparseBrickSceneIdentityWordCodecWGSL,
  sparseBrickBandedLeafCodecWGSL,
  type SparseBrickOctreeGPU,
  type SparseBrickPayloadProfileName,
  type SparseBrickSceneGeometryFormat,
  type SparseBrickLeafPayloadMode,
} from "../svo/features/construction/sparse-brick-octree";
import { SVO_BRICK_LIFECYCLE, SVO_BRICK_OCCUPANCY } from "../svo/features/construction/svo-brick-occupancy";
import { SVO_BRICK_CONTOUR, svoBrickContourFitWGSL, svoBrickContourWGSL } from "../svo/features/construction/svo-brick-contour";
import type { EnvironmentProxyPrimitive } from "./voxel-environments";
import {
  sampleSvoPrimitive,
  svoClusterFeatureRadius_m,
  svoPrimitiveWGSL,
  type SvoPrimitiveDescriptor,
  type SvoSmoothUnionClusterPacking,
} from "../svo/contracts/svo-primitive-abi";
import { SVO_PRIMITIVE_KIND_TABLE } from "../svo/contracts/svo-primitive-kinds";
import { SVO_GBUFFER_NORMAL_OCT8_WGSL } from "../svo/contracts/svo-gbuffer";
import { SVO_CLUSTER_ARENA_BLOCK, packSvoClusterArena, svoClusterArenaDecodeWGSL } from "../svo/features/construction/svo-cluster-arena";
import {
  packSvoFieldProgramArena,
  svoFieldProgramExtent_m,
  svoFieldProgramWGSL,
  SVO_FIELD_PROGRAM_BLOCK_WORDS,
  type SvoFieldProgram,
} from "../svo/features/scene-publication/svo-field-program";
import { PublishedWords } from "../svo/features/scene-publication/svo-table-upload";
import { svoProceduralNoiseWGSL } from "../svo/features/materials/svo-procedural-material";
import { cupWallThickness_m } from "./scene-shape";
import { materializedSolidWorldPages, type SolidWorld, type SolidWorldVoxelPatch } from "./solid-world";
import {
  WEBGPU_SOLID_WORLD_DISPLAY_BUDGET_BYTES,
  WEBGPU_SOLID_WORLD_ENTRY_WORDS,
  WEBGPU_SOLID_WORLD_FRACTION_WORDS,
  WEBGPU_SOLID_WORLD_PHYSICS_PAGE_WORDS,
  WEBGPU_SOLID_WORLD_RENDER_PAGE_WORDS,
  WebgpuSolidWorldPageWriter,
  createWebgpuSolidWorldPageLayout,
  planWebgpuSolidWorldDisplayPageCapacity,
  webgpuSolidWorldDomainPageCount,
  type WebgpuSolidWorldPageLayout,
} from "./webgpu-solid-world-pages";

/** 32 MiB at the full 512-candidate capacity, independent of scene size. */
export const SPARSE_SCENE_CANDIDATE_SCRATCH_BRICKS = 16_384;

export type SparseSceneVector3 = readonly [number, number, number];
export type SparseSceneQuaternion = readonly [number, number, number, number];

export const SPARSE_SCENE_PRIMITIVE_STRIDE_BYTES = 48;

/**
 * Voxelization keeps its own compact vocabulary rather than sharing the render
 * ABI's records: this pass evaluates every primitive at every candidate voxel,
 * so it wants the cheapest distance that still classifies a cell, where the
 * renderer wants the exact one. Tags are its own; only the shapes are shared.
 *
 * Shapes 1–6 are that bargain, and they keep it: a box, a cylinder, an
 * ellipsoid, a capsule, a torus and a cone all have a closed-form conservative
 * distance that costs a handful of instructions, and the renderer's exact form
 * has the same zero set. Nothing was ever lost by evaluating the cheap one.
 *
 * Shapes 7–9 exist because three kinds *were* being lost. They had no cheap
 * equivalent, so the adapters below downgraded them to a nearby shape — and the
 * downgrade was the problem, not the cost:
 *
 *  - `smooth-union-cluster` became its solid envelope ellipsoid, which turned
 *    the bonsai's fissured crown into a blob in voxel space and therefore in
 *    every shadow and GI ray that reads the opacity pyramid. This is the
 *    expensive one: the hero garden publishes 208 aggregates out of 501
 *    records, and the crown alone is 65 % of the frame's field evaluations.
 *  - `round-cone` became a truncated `cone` on the scenery path (and its widest
 *    capsule on the descriptor path). The truncated form's extent stops at the
 *    authored half height, so it was cutting the swept endpoint spheres out of
 *    voxel space entirely — 40 mm of the garden's coping runs.
 *  - `rounded-cylinder` became its unfilleted outer, which over-occludes the
 *    rim. Conservative, and wrong.
 *
 * These three evaluate the *render ABI's own* distance (`svoPrimitiveDistance_m`),
 * against the real packing, so voxel content and drawn surface finally describe
 * the same solid.
 *
 * Shape 10 is there from birth rather than by repair. A field program has no
 * cheap equivalent even in principle — its geometry *is* a tape, and the only
 * shape a substitute could name is the conservative box the warp was authored to
 * escape. Downgrading it would voxelize a boulder as the brick it was carved
 * from, which is the same failure as the cluster's blob crown and would be paid
 * by every shadow and GI ray that reads the pyramid.
 */
export const SPARSE_SCENE_PRIMITIVE_TYPES = Object.freeze({
  box: 1,
  cylinder: 2,
  ellipsoid: 3,
  capsule: 4,
  torus: 5,
  cone: 6,
  "smooth-union-cluster": 7,
  "round-cone": 8,
  "rounded-cylinder": 9,
  "field-program": 10,
  cup: 11,
} as const);

/**
 * Aggregate packings a live publication may carry.
 *
 * Must equal the renderer's own cluster arena, `SVO_DRY_SCENE_CLUSTER_CAPACITY`,
 * so a scene that draws cannot fail to voxelize for want of a block. The two are
 * separate literals rather than one derived constant **because importing the
 * renderer here is a cycle** — `webgpu-svo-dry-scene` reaches this module through
 * `webgpu-octree-sparse-bricks`, and the import resolves `undefined` at module
 * init (a TDZ throw on `SPARSE_SCENE_MAINTENANCE_STATE_WORDS`, if you try it).
 * The equality is therefore enforced by the `cluster-arena-capacity` check in
 * `tools/run-svo-dry-render-smoke.ts`, which can import both safely.
 *
 * They had already drifted once at 1_024 apiece: the 10x acceptance scene
 * publishes 948 aggregates, so one more tile would have thrown here for a scene
 * the renderer could draw. The hero garden publishes 208 blocks against 501
 * records, and a block is 192 bytes to a record's 48, so the arena is sized
 * rather than assumed away.
 */
export const SPARSE_SCENE_CLUSTER_CAPACITY = 4_096;

/**
 * Field-program tapes a live publication may carry.
 *
 * Must equal the renderer's own `SVO_DRY_SCENE_FIELD_PROGRAM_CAPACITY`, and is a
 * separate literal for the same reason the cluster capacity above is: importing
 * the renderer here is a module cycle. See that constant for why two hundred and
 * fifty-six is far above what a scene wants — a tape is authored once per
 * species and instanced, not once per record.
 */
export const SPARSE_SCENE_FIELD_PROGRAM_CAPACITY = 256;

/**
 * Type word layout: the low byte is the shape, the rest is an arena slot.
 *
 * One slot field, two arenas. A record names a block in the aggregate arena when
 * it is a cluster and in the tape arena when it is a field program, and the
 * shape in the low byte is what says which — so the two numberings are
 * independent and neither costs the record a lane. A shape with no arena block
 * leaves the field zero and never looks.
 */
const PRIMITIVE_TYPE_MASK = 0xff;
const PRIMITIVE_ARENA_SLOT_SHIFT = 8;

interface SparseScenePrimitiveBase {
  center: SparseSceneVector3;
  materialId: number;
  ownerId?: number;
}

export interface SparseSceneBoxPrimitive extends SparseScenePrimitiveBase {
  kind: "box";
  halfExtents: SparseSceneVector3;
  /** Quaternion order is xyzw. */
  orientation?: SparseSceneQuaternion;
}

export interface SparseSceneCylinderPrimitive extends SparseScenePrimitiveBase {
  kind: "cylinder";
  radius: number;
  halfHeight: number;
  /** Local cylinder axis is +Y. Quaternion order is xyzw. */
  orientation?: SparseSceneQuaternion;
}

export interface SparseSceneEllipsoidPrimitive extends SparseScenePrimitiveBase {
  kind: "ellipsoid";
  radii: SparseSceneVector3;
  /** Quaternion order is xyzw. */
  orientation?: SparseSceneQuaternion;
}

/** Swept circle along the local +Y segment. Quaternion order is xyzw. */
export interface SparseSceneCapsulePrimitive extends SparseScenePrimitiveBase {
  kind: "capsule";
  radius: number;
  halfLength: number;
  orientation?: SparseSceneQuaternion;
}

/** Ring swept about the local +Y axis. Quaternion order is xyzw. */
export interface SparseSceneTorusPrimitive extends SparseScenePrimitiveBase {
  kind: "torus";
  majorRadius: number;
  minorRadius: number;
  orientation?: SparseSceneQuaternion;
}

/** Truncated cone about the local +Y axis: `baseRadius` at -Y, `topRadius` at +Y. */
export interface SparseSceneConePrimitive extends SparseScenePrimitiveBase {
  kind: "cone";
  baseRadius: number;
  topRadius: number;
  halfHeight: number;
  orientation?: SparseSceneQuaternion;
}

/**
 * A tapered capsule: the render ABI's `round-cone`, not the truncated `cone`
 * this pass used to substitute. The substitution was not merely coarse, it was
 * *narrow* — a truncated cone's extent stops at the authored half height, so
 * the swept endpoint spheres were outside every dirty region that named it.
 */
export interface SparseSceneRoundConePrimitive extends SparseScenePrimitiveBase {
  kind: "round-cone";
  baseRadius: number;
  topRadius: number;
  halfHeight: number;
  orientation?: SparseSceneQuaternion;
}

/** A cylinder with a filleted rim. `radius`/`halfHeight` are the outer extents. */
export interface SparseSceneRoundedCylinderPrimitive extends SparseScenePrimitiveBase {
  kind: "rounded-cylinder";
  radius: number;
  halfHeight: number;
  edgeRadius: number;
  orientation?: SparseSceneQuaternion;
}

/**
 * An open-topped vessel: the outer cylinder with a coaxial cavity subtracted.
 *
 * Not expressible as any combination of the kinds above — this pass has no CSG —
 * and substituting the solid cylinder would fill the cavity with the very
 * material the cup exists to keep out, so a carried cup would voxelize as a
 * plug. It therefore evaluates through the render ABI, which owns the one
 * declaration of the field in `lib/core/scene-shape.ts`.
 */
export interface SparseSceneCupPrimitive extends SparseScenePrimitiveBase {
  kind: "cup";
  radius: number;
  halfHeight: number;
  wallThickness: number;
  orientation?: SparseSceneQuaternion;
}

/**
 * A procedural field clipped to an ellipsoidal envelope — the bonsai's crown,
 * the stone sets, the swept tubes.
 *
 * `lobeRadii` is the envelope and remains what every bounds formula sees, so
 * nothing about dirty regions, binning or topology changes by voxelizing the
 * field instead of the envelope. Only the per-voxel distance changes, and it
 * changes from "the whole ellipsoid is solid" to what the renderer draws.
 */
export interface SparseSceneSmoothUnionClusterPrimitive extends SparseScenePrimitiveBase {
  kind: "smooth-union-cluster";
  lobeRadii: SparseSceneVector3;
  packing: SvoSmoothUnionClusterPacking;
  orientation?: SparseSceneQuaternion;
}

/**
 * A record whose geometry is a tape — the warped stone, the fractured boulder.
 *
 * `envelopeRadii` is the conservative box the render ABI derives from the tape,
 * so nothing about dirty regions, binning or topology has to know a tape exists.
 * Only the per-voxel distance changes, and it changes from "the whole box is
 * solid" to what the renderer draws.
 */
export interface SparseSceneFieldProgramPrimitive extends SparseScenePrimitiveBase {
  kind: "field-program";
  envelopeRadii: SparseSceneVector3;
  program: SvoFieldProgram;
  orientation?: SparseSceneQuaternion;
}

export type SparseScenePrimitive =
  | SparseSceneBoxPrimitive
  | SparseSceneCylinderPrimitive
  | SparseSceneEllipsoidPrimitive
  | SparseSceneCapsulePrimitive
  | SparseSceneTorusPrimitive
  | SparseSceneConePrimitive
  | SparseSceneRoundConePrimitive
  | SparseSceneRoundedCylinderPrimitive
  | SparseSceneCupPrimitive
  | SparseSceneSmoothUnionClusterPrimitive
  | SparseSceneFieldProgramPrimitive;

/** The kinds this pass evaluates through the render ABI rather than its own SDF library. */
export function sparseSceneAbiTruePrimitive(
  primitive: SparseScenePrimitive,
): primitive is SparseSceneRoundConePrimitive | SparseSceneRoundedCylinderPrimitive
  | SparseSceneCupPrimitive | SparseSceneSmoothUnionClusterPrimitive | SparseSceneFieldProgramPrimitive {
  return primitive.kind === "round-cone" || primitive.kind === "rounded-cylinder"
    || primitive.kind === "cup" || primitive.kind === "smooth-union-cluster" || primitive.kind === "field-program";
}

/**
 * The render descriptor an ABI-true primitive evaluates as.
 *
 * One function, used by both the CPU mirror and the arena packer, so the
 * dimension lanes cannot mean one thing in a test and another on the GPU. The
 * identity fields are placeholders: this pass carries material and owner in its
 * own packed word and never reads them back through the ABI.
 */
function abiDescriptorForPrimitive(
  primitive: SparseSceneRoundConePrimitive | SparseSceneRoundedCylinderPrimitive | SparseSceneCupPrimitive
    | SparseSceneSmoothUnionClusterPrimitive | SparseSceneFieldProgramPrimitive,
  arenaReference = 0,
): SvoPrimitiveDescriptor {
  const [x, y, z, w] = normalizedQuaternion(primitive.orientation);
  const identity = {
    primitiveId: 0,
    materialId: primitive.materialId,
    ownerId: primitive.ownerId ?? SPARSE_BRICK_NO_OWNER,
    center_m: { x: primitive.center[0], y: primitive.center[1], z: primitive.center[2] },
    orientation: { x, y, z, w },
  };
  if (primitive.kind === "round-cone") {
    return {
      ...identity, kind: "round-cone",
      baseRadius_m: primitive.baseRadius, topRadius_m: primitive.topRadius, halfHeight_m: primitive.halfHeight,
    };
  }
  if (primitive.kind === "rounded-cylinder") {
    return {
      ...identity, kind: "rounded-cylinder",
      radius_m: primitive.radius, halfHeight_m: primitive.halfHeight, edgeRadius_m: primitive.edgeRadius,
    };
  }
  if (primitive.kind === "cup") {
    return {
      ...identity, kind: "cup",
      radius_m: primitive.radius, halfHeight_m: primitive.halfHeight, wallThickness_m: primitive.wallThickness,
    };
  }
  if (primitive.kind === "field-program") {
    return {
      ...identity, kind: "field-program",
      envelopeRadii_m: { x: primitive.envelopeRadii[0], y: primitive.envelopeRadii[1], z: primitive.envelopeRadii[2] },
      fieldProgramReference: arenaReference,
      program: primitive.program,
    };
  }
  return {
    ...identity, kind: "smooth-union-cluster",
    lobeRadii_m: { x: primitive.lobeRadii[0], y: primitive.lobeRadii[1], z: primitive.lobeRadii[2] },
    clusterReference: arenaReference,
    packing: primitive.packing,
  };
}

/** Keyed transform/content replacement for one primitive in the live sparse scene. */
export interface SparseScenePrimitiveUpdate {
  readonly key: string;
  readonly primitive: SparseScenePrimitive;
}

/** Adapt the analytic render descriptor into the shared live voxel vocabulary. */
export function sparseScenePrimitiveForSvoDescriptor(descriptor: SvoPrimitiveDescriptor): SparseScenePrimitive {
  const center: SparseSceneVector3 = [descriptor.center_m.x, descriptor.center_m.y, descriptor.center_m.z];
  const orientation: SparseSceneQuaternion | undefined = "orientation" in descriptor && descriptor.orientation
    ? [descriptor.orientation.x, descriptor.orientation.y, descriptor.orientation.z, descriptor.orientation.w]
    : undefined;
  const base = { center, orientation, materialId: descriptor.materialId, ownerId: descriptor.ownerId };
  if (descriptor.kind === "sphere") return { ...base, kind: "ellipsoid", radii: [descriptor.radius_m, descriptor.radius_m, descriptor.radius_m] };
  if (descriptor.kind === "box") return { ...base, kind: "box", halfExtents: [descriptor.halfExtents_m.x, descriptor.halfExtents_m.y, descriptor.halfExtents_m.z] };
  if (descriptor.kind === "capsule") return { ...base, kind: "capsule", radius: descriptor.radius_m, halfLength: descriptor.segmentHalfLength_m };
  if (descriptor.kind === "cylinder") return { ...base, kind: "cylinder", radius: descriptor.radius_m, halfHeight: descriptor.halfHeight_m };
  if (descriptor.kind === "rounded-cylinder") return {
    ...base, kind: "rounded-cylinder", radius: descriptor.radius_m,
    halfHeight: descriptor.halfHeight_m, edgeRadius: descriptor.edgeRadius_m,
  };
  if (descriptor.kind === "cup") return {
    ...base, kind: "cup", radius: descriptor.radius_m,
    halfHeight: descriptor.halfHeight_m, wallThickness: descriptor.wallThickness_m,
  };
  if (descriptor.kind === "torus") return { ...base, kind: "torus", majorRadius: descriptor.majorRadius_m, minorRadius: descriptor.minorRadius_m };
  if (descriptor.kind === "cone") return { ...base, kind: "cone", baseRadius: descriptor.baseRadius_m, topRadius: descriptor.topRadius_m, halfHeight: descriptor.halfHeight_m };
  if (descriptor.kind === "round-cone") return {
    ...base, kind: "round-cone", baseRadius: descriptor.baseRadius_m,
    topRadius: descriptor.topRadius_m, halfHeight: descriptor.halfHeight_m,
  };
  // An aggregate voxelizes as the field the renderer draws, not as its
  // envelope. The envelope was the old answer, and its justification was that a
  // single centre sample under a planar coverage law *under*-reports a fissured
  // packing, which is indistinguishable from empty space downstream. That
  // argument is sound about the coverage law and wrong about the fix: the
  // cluster distance is a 1-Lipschitz lower bound, so a cell holding any solid
  // has a centre sample no further than the cell radius, and the conservative
  // sampling below turns that into occupancy the field actually has. Reporting
  // the solid lobe instead over-occluded a canopy that is mostly air, which is
  // what the shadows and the GI have been reading.
  if (descriptor.kind === "smooth-union-cluster") {
    if (!descriptor.packing) {
      throw new RangeError("A live aggregate primitive must carry its packing; an unresolved cluster has no shape");
    }
    return {
      ...base, kind: "smooth-union-cluster",
      lobeRadii: [descriptor.lobeRadii_m.x, descriptor.lobeRadii_m.y, descriptor.lobeRadii_m.z],
      packing: descriptor.packing,
    };
  }
  // A tape voxelizes as the field the renderer draws, for the reason above and
  // one more: the conservative box a field program declares is its *bound*, not
  // a shape anybody authored, so substituting it is not even the coarse-but-
  // recognisable trade the envelope was.
  if (descriptor.kind === "field-program") {
    if (!descriptor.program) {
      throw new RangeError("A live field-program primitive must carry its tape; an unresolved program has no shape");
    }
    return {
      ...base, kind: "field-program",
      envelopeRadii: [descriptor.envelopeRadii_m.x, descriptor.envelopeRadii_m.y, descriptor.envelopeRadii_m.z],
      program: descriptor.program,
    };
  }
  return { ...base, kind: "ellipsoid", radii: [descriptor.radii_m.x, descriptor.radii_m.y, descriptor.radii_m.z] };
}

/**
 * Adapt one authored scenery proxy into this pass's vocabulary. Kept beside the
 * shapes themselves so a new one cannot reach the render ABI while silently
 * missing from voxelization, which would publish a surface nothing owns.
 */
export function sparseScenePrimitiveForProxy(
  proxy: EnvironmentProxyPrimitive,
  identity: Pick<SparseScenePrimitiveBase, "materialId" | "ownerId">,
): SparseScenePrimitive {
  const center: SparseSceneVector3 = [proxy.center_m.x, proxy.center_m.y, proxy.center_m.z];
  // Scenery authors wxyz; this pass packs xyzw.
  const orientation: SparseSceneQuaternion | undefined = proxy.orientation
    ? [proxy.orientation.x, proxy.orientation.y, proxy.orientation.z, proxy.orientation.w]
    : undefined;
  const base = { ...identity, center, orientation };
  if (proxy.kind === "box") return { ...base, kind: "box", halfExtents: [proxy.halfSize_m.x, proxy.halfSize_m.y, proxy.halfSize_m.z] };
  // The same split the render publication makes: a fillet is a different SDF,
  // not a cylinder with a note attached.
  if (proxy.kind === "cylinder") {
    return proxy.edgeRadius_m !== undefined && proxy.edgeRadius_m > 0
      ? { ...base, kind: "rounded-cylinder", radius: proxy.radius_m, halfHeight: proxy.halfHeight_m, edgeRadius: proxy.edgeRadius_m }
      : { ...base, kind: "cylinder", radius: proxy.radius_m, halfHeight: proxy.halfHeight_m };
  }
  if (proxy.kind === "capsule") return { ...base, kind: "capsule", radius: proxy.radius_m, halfLength: proxy.halfLength_m };
  if (proxy.kind === "torus") return { ...base, kind: "torus", majorRadius: proxy.majorRadius_m, minorRadius: proxy.minorRadius_m };
  if (proxy.kind === "cone") {
    return proxy.roundedEnds
      ? { ...base, kind: "round-cone", baseRadius: proxy.baseRadius_m, topRadius: proxy.topRadius_m, halfHeight: proxy.halfHeight_m }
      : { ...base, kind: "cone", baseRadius: proxy.baseRadius_m, topRadius: proxy.topRadius_m, halfHeight: proxy.halfHeight_m };
  }
  // A cluster voxelizes as its field, clipped to the `radius_m` envelope — the
  // same solid the render ABI draws. It used to voxelize as the envelope
  // itself, which is where the bonsai's crown became a blob; see
  // `sparseScenePrimitiveForSvoDescriptor` for why that trade is off.
  if (proxy.kind === "cluster") {
    return {
      ...base, kind: "smooth-union-cluster",
      lobeRadii: [proxy.radius_m.x, proxy.radius_m.y, proxy.radius_m.z], packing: proxy.packing,
    };
  }
  // A tape voxelizes as the field the renderer draws, for the reason above and
  // the extra one `sparseScenePrimitiveForSvoDescriptor` gives: the conservative
  // box is a *bound*, not a shape anybody authored, so substituting it is not
  // even the coarse-but-recognisable trade the cluster's envelope was.
  if (proxy.kind === "field-program") {
    return {
      ...base, kind: "field-program",
      envelopeRadii: [proxy.halfExtent_m.x, proxy.halfExtent_m.y, proxy.halfExtent_m.z],
      program: proxy.program,
    };
  }
  return { ...base, kind: "ellipsoid", radii: [proxy.radius_m.x, proxy.radius_m.y, proxy.radius_m.z] };
}

export interface SparseSceneCellSample {
  solidSignedDistance: number;
  solidFraction: number;
  materialOwner: number;
}

export interface SparseSceneProxyVoxelizerOptions {
  /** Bake conservative native-cell raster contours in packed dry payloads. */
  surfaceContours?: boolean;
  surfaceDualContouring?: boolean;
  surfaceDualMarchingCubes?: boolean;
  cellSize: SparseSceneVector3;
  /** World-space position of cell-coordinate (0, 0, 0)'s minimum corner. */
  worldOrigin?: SparseSceneVector3;
  /** Canonical static-solid pages sampled directly by the rebuild shader. */
  solidWorld?: SolidWorld;
  /** Original authored cut history; unlike the static residual, includes scenery-only strokes. */
  sculptCuts?: readonly SolidWorldVoxelPatch[];
  /** Physical lattice of the canonical SolidWorld voxels. */
  solidWorldLattice?: Readonly<{
    origin_m: SparseSceneVector3;
    cellSize_m: SparseSceneVector3;
  }>;
  /**
   * The continuous solid the SolidWorld voxels were rasterized from, as WGSL
   * `fn swAuthoredDistance(world:vec3f)->f32` in metres, negative inside. A
   * fitted surface follows it wherever the voxels are still its rasterization.
   */
  solidSurface?: string;
  /** Sampled continuous boundary, including per-cell edit validity. */
  solidBoundary?: ProceduralSolidField;
  /**
   * Renderer-owned height samples at the SVO lattice. They refine presentation
   * without changing the canonical SolidWorld consumed by physics.
   */
  renderTerrain?: Readonly<{
    origin_m: readonly [number, number];
    cellSize_m: readonly [number, number];
    dimensions: readonly [number, number];
    heights_m: Float32Array<ArrayBuffer>;
    materialId: number;
  }>;
  /** Optional voxel-time terrain PBR selector: fn terrainSurfaceMaterial(world,normal)->u32. */
  terrainMaterial?: string;
  /** Maximum topology level. */
  finestLevel?: number;
  /** WGSL defining `sampleBackdropDetail` (`backdropDetailVoxelizerWGSL`), unioned into static solids. */
  backdropDetail?: string;
  /** Fixed live primitive arena capacity. */
  primitiveCapacity: number;
  /** Maximum old/new world-space regions coalesced into one scene publication. */
  dirtyRegionCapacity: number;
  /** Maximum bricks repaired by one maintenance publication. */
  dirtyBrickCapacity: number;
  /** Fixed candidate bin capacity for each dirty brick. */
  candidatesPerDirtyBrick: number;
  /** Candidate lists are consumed within a chunk and reused by the next one. */
  candidateScratchBrickCapacity?: number;
  /** Fixed aggregate-packing arena capacity; defaults to {@link SPARSE_SCENE_CLUSTER_CAPACITY}. */
  clusterCapacity?: number;
  /**
   * Fixed field-program tape arena capacity, or zero for a world with no tapes.
   *
   * Zero by default and for the same reason the aggregate arena is: a world with
   * no field programs should not carry their arena, and a caller that publishes
   * one without asking for the capacity is refused loudly in `publish` rather
   * than voxelizing nothing.
   */
  fieldProgramCapacity?: number;
  /** Sampled source images appended after the fixed tape slots. */
  fieldProgramExtraWords?: number;
  /**
   * Coarse spatial index over the authored records, and the dirty-region brick
   * lattice invalidation is dispatched over.
   *
   * Omitting it keeps the original maintenance, which is O(leaves x regions) to
   * invalidate and O(dirty bricks x records) to bin. Both are fine at a few
   * hundred records and neither survives ten times that, which is the whole
   * point of the index; it is optional only so the two can be measured against
   * each other on one device.
   */
  recordIndex?: SparseSceneRecordIndexOptions;
  /**
   * Maximum dirty bricks one encoded frame repairs. Zero — the default —
   * repairs a publication in one go, exactly as this pass always has.
   *
   * A budgeted publication converges over frames like the light cache, and is
   * *not* observable as complete until its last chunk lands: `completedRevision`
   * is stored by the chunk that reaches the end of the dirty list and by no
   * other. See {@link SPARSE_SCENE_MAINTENANCE_INCOMPLETE_OVERFLOW} for why the
   * distinction between "incomplete" and "complete with less detail" is the one
   * thing this pass may not get wrong.
   */
  bricksPerFrameBudget?: number;
  label?: string;
}

export interface SparseSceneRecordIndexOptions {
  /** Grid dimensions over the declared brick domain. Each axis must be below 1024. */
  dimensions: readonly [number, number, number];
  /**
   * World extent of one grid cell, which must be a whole number of finest
   * bricks so that the lattice shares the octree's alignment and a leaf's cell
   * range can be read off its bounds without ulp sensitivity.
   */
  cellExtent_m: readonly [number, number, number];
  /** Scattered slots. Defaults to sixteen per record. */
  itemCapacity?: number;
  /**
   * A record covering more cells than this is tested against every dirty brick
   * instead of being scattered. The ground plane and the room shell cover the
   * whole grid; scattering them would make the index a copy of the record list.
   */
  maximumCellsPerRecord?: number;
}

export interface SparseSceneAxisAlignedBounds {
  minimum: SparseSceneVector3;
  maximum: SparseSceneVector3;
  /** Only imported/native material ownership changed; retained geometry is valid. */
  identityOnly?: boolean;
}

export interface SparseScenePublication {
  primitives: readonly SparseScenePrimitive[];
  /** Union coverage of every old and new primitive bound changed by this revision. */
  dirtyRegions: readonly SparseSceneAxisAlignedBounds[];
  /** Strictly increasing, nonzero render-scene revision. */
  revision: number;
  /**
   * Whether this revision may converge over frames under the configured brick
   * budget. Defaults to true; a caller sets it false for the publication that
   * brings a scene into existence, because there is nothing to show while that
   * one converges and every consumer would read a scene generation of zero.
   */
  budgeted?: boolean;
}

/**
 * Maintenance state, in words, at `stateOffsetBytes` of the maintenance arena.
 *
 * `chunkBegin`/`chunkEnd`/`chunkCursor` are the per-frame voxelization budget.
 * They occupy three of the words the dispatch triples already left spare, so a
 * budgeted publication costs the arena nothing: the state block is still twenty
 * words and is still cleared whole when a *new* revision starts — which is
 * exactly the distinction the budget turns on. A continuation frame must not
 * clear it, because the dirty brick list, the overflow mask and the requested
 * revision are what it is continuing.
 */
export const SPARSE_SCENE_MAINTENANCE_STATE_WORDS = Object.freeze({
  dirtyBrickCount: 0,
  overflowFlags: 1,
  requestedRevision: 2,
  completedRevision: 3,
  primitiveCount: 4,
  dirtyRegionCount: 5,
  /** First dirty brick this frame's chunk repairs. */
  chunkBegin: 6,
  /** One past the last dirty brick this frame's chunk repairs. */
  chunkEnd: 7,
  // Words 8-19 are unused: the chunk passes are dispatched directly at the
  // planned chunk size and stop at `chunkEnd` themselves.
  /** Dirty bricks already repaired by earlier chunks of this revision. */
  chunkCursor: 20,
  /**
   * The busiest brick's candidate count this revision, capped or not.
   *
   * The overflow flag says a ceiling was crossed; this says by how much, which
   * is the difference between "one brick lost a primitive" and "the densest
   * brick binds 442 against 64 slots and most of its geometry is missing from
   * the opacity pyramid". A lane cannot ask for headroom it cannot see.
   */
  maximumBrickCandidates: 21,
  /** Words a new revision clears; the journal cursor after them outlives every revision. */
  revisionWordCount: 22,
  /**
   * Leaves finalized since the arena was created, modulo 2^32: the write cursor
   * of the dirty journal. Entry `k` is word `SPARSE_SCENE_DIRTY_JOURNAL_RECORD_WORD`
   * of dirty brick record `k % dirtyBrickCapacity`. Unlike the dirty brick list,
   * which describes one revision and is rewritten by the next, the journal is a
   * ring every finalized leaf is appended to, so a consumer with its own cursor
   * takes exactly the bricks repaired since it last looked, across any number of
   * revisions and chunk frames, and laps only after a whole capacity of them.
   */
  journalWriteCursor: 22,
  wordCount: 24,
} as const);

/** Word of a dirty brick record that holds the journal entry sharing its slot. */
export const SPARSE_SCENE_DIRTY_JOURNAL_RECORD_WORD = 3;

/**
 * Flags carried in the spare `cell.w` lane of the parameter block.
 *
 * The uniform is a fixed 96 bytes and both spare lanes are now spent — the
 * budget in `worldOrigin.w`, these flags here — rather than growing the struct
 * for two integers. Everything else the record index needs is *derived* from
 * the arena offsets the block already carries, or read from the index header
 * block inside the arena itself; see `indexHeaderOffset` in the shader.
 */
export const SPARSE_SCENE_MAINTENANCE_FLAGS = Object.freeze({
  /** Invalidation is driven by the dirty regions' brick cells, not by every leaf. */
  indexedInvalidation: 1,
  /** Binning reads the coarse record grid, not every record. */
  indexedBinning: 2,
  identityRegions: 4,
} as const);

/**
 * Words of the derived-block header, which sits immediately after the aggregate
 * arena. Its offset is derived on the GPU from the parameter block's cluster
 * offset and capacity, so everything described here costs no uniform lane.
 *
 * The header exists exactly when the record index exists.
 */
export const SPARSE_SCENE_INDEX_HEADER = Object.freeze({
  gridDimensionX: 0,
  gridDimensionY: 1,
  gridDimensionZ: 2,
  globalRecordCount: 3,
  invalidationCellCount: 4,
  gridItemCapacity: 5,
  /** Grid cell extent in metres, as three bitcast f32 lanes. */
  gridExtentX: 6,
  gridExtentY: 7,
  gridExtentZ: 8,
  wordCount: 9,
} as const);

/** Bits per axis in a packed grid-cell coordinate; three of them share one word. */
export const SPARSE_SCENE_GRID_COORDINATE_BITS = 10;

/** Per-region record of the dirty brick-cell box invalidation is dispatched over. */
export const SPARSE_SCENE_REGION_CELL_WORDS = 8;

export const SPARSE_SCENE_MAINTENANCE_OVERFLOW = Object.freeze({
  dirtyBricks: 1,
  candidates: 2,
  topology: 4,
} as const);

/**
 * The overflow flags that mean the revision did not happen, as opposed to the
 * one that means it happened with less detail than was asked for.
 *
 * `dirtyBricks` truncated the brick list and `topology` skipped a relocating
 * brick, so in both cases some brick still holds the previous revision's voxels
 * and no consumer may be told the new one is current. `candidates` is not like
 * that: `rebuildDirtyBrickPayload` writes every voxel of an over-subscribed
 * brick from the first `candidatesPerBrick()` primitives, so the brick *is* the
 * new revision, minus whichever primitives lost the race.
 *
 * Reading all three the same way is what made a density budget into an outage.
 * Three bricks of the hero garden's pebble bands hold more than 64 primitives
 * at its 25 mm lattice (docs/SVO_FINE_VOXEL_CAPACITY.md §4), so every hero frame
 * raised `candidates`, `completedRevision` was never stored, `finalizeScene`
 * never advanced the live generation, and the one-shot pass that certifies the
 * node-mip pages as empty read that zero and certified nothing. Cone visibility
 * then failed closed over exactly the octree domain and the garden rendered
 * with a hard-edged black slab across the container footprint.
 */
export const SPARSE_SCENE_MAINTENANCE_INCOMPLETE_OVERFLOW =
  SPARSE_SCENE_MAINTENANCE_OVERFLOW.dirtyBricks | SPARSE_SCENE_MAINTENANCE_OVERFLOW.topology;

/**
 * CPU mirror of the completion gate the two finalize shaders apply. It exists so
 * the rule has one statement rather than a repeated bit test, and so a test can
 * assert the rule rather than the WGSL text that spells it.
 */
export function sparseSceneRevisionIncomplete(overflowFlags: number): boolean {
  return (overflowFlags & SPARSE_SCENE_MAINTENANCE_INCOMPLETE_OVERFLOW) !== 0;
}

function finiteVector(values: readonly number[], name: string): void {
  if (values.some((value) => !Number.isFinite(value))) throw new RangeError(`${name} must contain finite values`);
}

function positiveVector(values: SparseSceneVector3, name: string): void {
  finiteVector(values, name);
  if (values.some((value) => value <= 0)) throw new RangeError(`${name} must contain positive values`);
}

function validateIdentity(materialId: number, ownerId = SPARSE_BRICK_NO_OWNER): void {
  if (!Number.isInteger(materialId) || materialId < 1 || materialId > 0xffff) {
    throw new RangeError("Scene proxy material ID must be a nonzero uint16");
  }
  if (!Number.isInteger(ownerId) || ownerId < 0 || ownerId > 0xffff) {
    throw new RangeError("Scene proxy owner ID must fit uint16");
  }
}

function normalizedQuaternion(value: SparseSceneQuaternion | undefined): SparseSceneQuaternion {
  if (value === undefined) return [0, 0, 0, 1];
  finiteVector(value, "Primitive orientation");
  const length = Math.hypot(...value);
  if (length <= 1e-12) throw new RangeError("Primitive orientation must have nonzero length");
  return [value[0] / length, value[1] / length, value[2] / length, value[3] / length];
}

function primitiveExtent(primitive: SparseScenePrimitive): SparseSceneVector3 {
  if (primitive.kind === "box") {
    positiveVector(primitive.halfExtents, "Box half extents");
    return primitive.halfExtents;
  }
  if (primitive.kind === "cylinder") {
    if (!Number.isFinite(primitive.radius) || primitive.radius <= 0 ||
        !Number.isFinite(primitive.halfHeight) || primitive.halfHeight <= 0) {
      throw new RangeError("Cylinder radius and half height must be positive");
    }
    return [primitive.radius, primitive.halfHeight, primitive.radius];
  }
  if (primitive.kind === "capsule") {
    if (!Number.isFinite(primitive.radius) || primitive.radius <= 0 ||
        !Number.isFinite(primitive.halfLength) || primitive.halfLength < 0) {
      throw new RangeError("Capsule radius must be positive and its half length non-negative");
    }
    return [primitive.radius, primitive.halfLength, primitive.radius];
  }
  if (primitive.kind === "torus") {
    if (!Number.isFinite(primitive.majorRadius) || !Number.isFinite(primitive.minorRadius)
        || primitive.minorRadius <= 0 || !(primitive.minorRadius < primitive.majorRadius)) {
      throw new RangeError("Torus minor radius must be positive and smaller than its major radius");
    }
    return [primitive.majorRadius, primitive.minorRadius, 0];
  }
  if (primitive.kind === "cone" || primitive.kind === "round-cone") {
    if (!Number.isFinite(primitive.halfHeight) || primitive.halfHeight <= 0
        || !(primitive.baseRadius >= 0) || !(primitive.topRadius >= 0)
        || !(Math.max(primitive.baseRadius, primitive.topRadius) > 0)) {
      throw new RangeError("Cone half height must be positive with a positive radius at one end");
    }
    return [primitive.baseRadius, primitive.halfHeight, primitive.topRadius];
  }
  if (primitive.kind === "rounded-cylinder") {
    if (!Number.isFinite(primitive.radius) || primitive.radius <= 0
        || !Number.isFinite(primitive.halfHeight) || primitive.halfHeight <= 0
        || !Number.isFinite(primitive.edgeRadius) || primitive.edgeRadius < 0
        || primitive.edgeRadius > Math.min(primitive.radius, primitive.halfHeight)) {
      throw new RangeError("Rounded cylinder extents must be positive and contain their fillet");
    }
    return [primitive.radius, primitive.halfHeight, primitive.edgeRadius];
  }
  if (primitive.kind === "cup") {
    // The wall bound is the render ABI's, restated as a refusal rather than a
    // clamp: this pass publishes occupancy, and a wall silently moved here would
    // voxelize a different cup than the one the renderer draws.
    if (!Number.isFinite(primitive.radius) || primitive.radius <= 0
        || !Number.isFinite(primitive.halfHeight) || primitive.halfHeight <= 0
        || !Number.isFinite(primitive.wallThickness) || primitive.wallThickness <= 0
        || primitive.wallThickness > cupWallThickness_m({ x: primitive.radius, y: 2 * primitive.halfHeight, z: primitive.wallThickness }) * (1 + 1e-6)) {
      throw new RangeError("Cup extents must be positive and leave an open cavity");
    }
    return [primitive.radius, primitive.halfHeight, primitive.wallThickness];
  }
  if (primitive.kind === "smooth-union-cluster") {
    positiveVector(primitive.lobeRadii, "Cluster envelope radii");
    return primitive.lobeRadii;
  }
  if (primitive.kind === "field-program") {
    positiveVector(primitive.envelopeRadii, "Field-program envelope radii");
    // The render ABI owns the containment argument, so the bound this pass
    // publishes is the one it derives from the tape rather than the authored
    // floor. A narrower bound here would drop the warped surface out of
    // invalidation and out of the opacity pyramid without any error.
    const extent = svoFieldProgramExtent_m(primitive.program);
    return [
      Math.max(primitive.envelopeRadii[0], extent[0]),
      Math.max(primitive.envelopeRadii[1], extent[1]),
      Math.max(primitive.envelopeRadii[2], extent[2]),
    ];
  }
  positiveVector(primitive.radii, "Ellipsoid radii");
  return primitive.radii;
}

function primitiveType(primitive: SparseScenePrimitive): number {
  return SPARSE_SCENE_PRIMITIVE_TYPES[primitive.kind];
}

function primitiveLocalBounds(primitive: SparseScenePrimitive): SparseSceneVector3 {
  if (primitive.kind === "torus") {
    primitiveExtent(primitive);
    return [primitive.majorRadius + primitive.minorRadius, primitive.minorRadius, primitive.majorRadius + primitive.minorRadius];
  }
  if (primitive.kind === "capsule") {
    primitiveExtent(primitive);
    return [primitive.radius, primitive.halfLength + primitive.radius, primitive.radius];
  }
  if (primitive.kind === "cone") {
    primitiveExtent(primitive);
    const radius = Math.max(primitive.baseRadius, primitive.topRadius);
    return [radius, primitive.halfHeight, radius];
  }
  // Deliberately the render ABI's own extents for the kinds it now evaluates,
  // so a bound cannot say one shape and the distance another. A round cone
  // sweeps its endpoint spheres past the segment; a cluster is its envelope,
  // which is why nothing about dirty regions changed when the field replaced it.
  if (primitive.kind === "round-cone") {
    primitiveExtent(primitive);
    const radius = Math.max(primitive.baseRadius, primitive.topRadius);
    return [radius, primitive.halfHeight + radius, radius];
  }
  if (primitive.kind === "rounded-cylinder" || primitive.kind === "cup") {
    primitiveExtent(primitive);
    return [primitive.radius, primitive.halfHeight, primitive.radius];
  }
  return primitiveExtent(primitive);
}

/** Conservative world-space bounds used to invalidate and bin live scene geometry. */
export function sparseScenePrimitiveBounds(primitive: SparseScenePrimitive): SparseSceneAxisAlignedBounds {
  finiteVector(primitive.center, "Primitive center");
  validateIdentity(primitive.materialId, primitive.ownerId);
  const [x, y, z, w] = normalizedQuaternion(primitive.orientation);
  const local = primitiveLocalBounds(primitive);
  // Absolute rotation matrix maps an oriented local AABB to its conservative world AABB.
  const xx = x * x; const yy = y * y; const zz = z * z;
  const xy = x * y; const xz = x * z; const yz = y * z;
  const wx = w * x; const wy = w * y; const wz = w * z;
  const extent: SparseSceneVector3 = [
    Math.abs(1 - 2 * (yy + zz)) * local[0] + Math.abs(2 * (xy - wz)) * local[1] + Math.abs(2 * (xz + wy)) * local[2],
    Math.abs(2 * (xy + wz)) * local[0] + Math.abs(1 - 2 * (xx + zz)) * local[1] + Math.abs(2 * (yz - wx)) * local[2],
    Math.abs(2 * (xz - wy)) * local[0] + Math.abs(2 * (yz + wx)) * local[1] + Math.abs(1 - 2 * (xx + yy)) * local[2],
  ];
  return {
    minimum: [primitive.center[0] - extent[0], primitive.center[1] - extent[1], primitive.center[2] - extent[2]],
    maximum: [primitive.center[0] + extent[0], primitive.center[1] + extent[1], primitive.center[2] + extent[2]],
  };
}

/**
 * Half-open lattices do not exist here: `boundsOverlap` is inclusive, so a bound
 * lying exactly on a cell face belongs to the cell on both sides of it. Every
 * conversion from metres to a lattice index below is nudged by this much of a
 * cell so that it says so, and always in the direction that includes more.
 *
 * The direction matters more than the magnitude. A widened index box dirties a
 * brick that needed nothing and bins a record that covers nothing, which costs
 * maintenance. A narrowed one drops geometry out of invalidation and out of the
 * opacity pyramid, silently, which is the failure this whole pass is about.
 */
const SPARSE_SCENE_LATTICE_EPSILON = 1e-6;

function latticeSpan(
  minimum: number, maximum: number, origin: number, extent: number, limit: number,
): readonly [number, number] {
  const low = Math.floor((minimum - origin) / extent - SPARSE_SCENE_LATTICE_EPSILON);
  const high = Math.floor((maximum - origin) / extent + SPARSE_SCENE_LATTICE_EPSILON);
  return [Math.max(0, Math.min(limit - 1, low)), Math.max(-1, Math.min(limit - 1, high))];
}

/** The finest brick-cell boxes a publication's dirty regions cover. */
export interface SparseSceneRegionCellPlan {
  /** `SPARSE_SCENE_REGION_CELL_WORDS` per region: base xyz, span xyz, running prefix, cell count. */
  readonly words: Uint32Array<ArrayBuffer>;
  /**
   * Total cells, which is both the invalidation dispatch size and a strict upper
   * bound on the number of leaves the regions can dirty.
   *
   * Strict because leaves are disjoint unions of finest brick cells: a leaf that
   * overlaps a region contains at least one cell of that region's index box, and
   * two leaves never contain the same one. That is what lets the CPU decide how
   * many budgeted frames a publication needs without reading anything back.
   */
  readonly cellCount: number;
  /**
   * Distinct cells the regions cover. Regions overlap (a publication carries a
   * before and an after bound for everything that moved, and neighbouring pages
   * share their apron cells), so the sum counts most cells several times; the
   * union is the same strict bound on dirty leaves without the repeats, and is
   * what the frame plan divides by the brick budget. Equal to `cellCount` when
   * the regions are too large or too far apart to enumerate.
   */
  readonly unionCellCount: number;
}

/** Summed region cells above which the union is not enumerated and the sum stands as the bound. */
const SPARSE_SCENE_REGION_UNION_CELL_LIMIT = 1 << 21;
/** Cells of the regions' common bounding box above which the union is not enumerated. */
const SPARSE_SCENE_REGION_UNION_BOX_LIMIT = 1 << 24;

/** Distinct cells among the packed region boxes, by marking them in their common bounding box. */
function sparseSceneRegionUnionCells(words: Uint32Array, regionCount: number, cellCount: number): number {
  if (cellCount === 0 || cellCount > SPARSE_SCENE_REGION_UNION_CELL_LIMIT) return cellCount;
  const low = [Infinity, Infinity, Infinity];
  const high = [-Infinity, -Infinity, -Infinity];
  for (let region = 0; region < regionCount; region += 1) {
    const base = region * SPARSE_SCENE_REGION_CELL_WORDS;
    if (words[base + 7] === 0) continue;
    for (let axis = 0; axis < 3; axis += 1) {
      low[axis] = Math.min(low[axis]!, words[base + axis]!);
      high[axis] = Math.max(high[axis]!, words[base + axis]! + words[base + 3 + axis]!);
    }
  }
  const extent = [high[0]! - low[0]!, high[1]! - low[1]!, high[2]! - low[2]!];
  const volume = extent[0]! * extent[1]! * extent[2]!;
  if (volume > SPARSE_SCENE_REGION_UNION_BOX_LIMIT) return cellCount;
  const marked = new Uint32Array(Math.ceil(volume / 32));
  let union = 0;
  for (let region = 0; region < regionCount; region += 1) {
    const base = region * SPARSE_SCENE_REGION_CELL_WORDS;
    if (words[base + 7] === 0) continue;
    const x0 = words[base]! - low[0]!, y0 = words[base + 1]! - low[1]!, z0 = words[base + 2]! - low[2]!;
    for (let z = z0; z < z0 + words[base + 5]!; z += 1) {
      for (let y = y0; y < y0 + words[base + 4]!; y += 1) {
        const row = (z * extent[1]! + y) * extent[0]!;
        for (let x = x0; x < x0 + words[base + 3]!; x += 1) {
          const bit = row + x;
          const mask = 1 << (bit & 31);
          const word = marked[bit >>> 5]!;
          if ((word & mask) === 0) { marked[bit >>> 5] = word | mask; union += 1; }
        }
      }
    }
  }
  return union;
}

/**
 * Expand each dirty region into the finest brick lattice.
 *
 * Invalidation used to run one thread per *leaf* and test it against every
 * region — a cost that depends on how big the tree is and how many records
 * moved, and on nothing about how much of the world actually changed. This is
 * the scatter side of the same question: the regions are known on the CPU
 * (`publish` already packs their bounds), so the cells they cover are known too,
 * and the GPU can descend to the leaf that owns each one.
 */
export function planSparseSceneRegionCells(
  regions: readonly SparseSceneAxisAlignedBounds[],
  worldOrigin: SparseSceneVector3,
  cellSize: SparseSceneVector3,
  brickSize: number,
  finestLevel: number,
): SparseSceneRegionCellPlan {
  const limit = finestLevel >= 31 ? 0x7fffffff : 2 ** finestLevel;
  const words = new Uint32Array(new ArrayBuffer(regions.length * SPARSE_SCENE_REGION_CELL_WORDS * 4));
  let prefix = 0;
  regions.forEach((region, index) => {
    const base = index * SPARSE_SCENE_REGION_CELL_WORDS;
    let cells = 1;
    for (let axis = 0; axis < 3; axis += 1) {
      const [low, high] = latticeSpan(
        region.minimum[axis], region.maximum[axis], worldOrigin[axis], cellSize[axis] * brickSize, limit,
      );
      const span = Math.max(0, high - low + 1);
      words[base + axis] = low;
      words[base + 3 + axis] = span;
      cells *= span;
    }
    words[base + 6] = prefix;
    words[base + 7] = cells;
    prefix += cells;
  });
  return { words, cellCount: prefix, unionCellCount: sparseSceneRegionUnionCells(words, regions.length, prefix) };
}

/** A coarse uniform grid over the authored records, plus the records too large to sit in it. */
export interface SparseSceneRecordGridPlan {
  /** `gridCells + 1` running offsets into `items`. */
  readonly offsets: Uint32Array<ArrayBuffer>;
  /** Record indices, grouped by cell. Only the used prefix. */
  readonly items: Uint32Array<ArrayBuffer>;
  /** Records tested against every dirty brick: too large to scatter, or arriving after the arena filled. */
  readonly globalRecords: Uint32Array<ArrayBuffer>;
  /**
   * Two words per record: the packed minimum and maximum grid cell it was
   * scattered into.
   *
   * The GPU reads the range the CPU actually used rather than re-deriving it,
   * because a leaf spanning several cells finds the same record once per cell
   * and has to accept exactly one of them. The rule is "accept in the
   * componentwise first cell shared by the record and the brick", which is only
   * exact if both sides agree on the record's range to the cell — and an f32
   * floor of a bound lying on a lattice face does not reliably agree with an f64
   * one. Transmitting it costs eight bytes a record and removes the question.
   */
  readonly cellRanges: Uint32Array<ArrayBuffer>;
}

function packGridCoordinate(x: number, y: number, z: number): number {
  const bits = SPARSE_SCENE_GRID_COORDINATE_BITS;
  return (x | (y << bits) | (z << (2 * bits))) >>> 0;
}

/**
 * Bin the publication's records into the coarse grid a dirty brick will consult.
 *
 * A counting sort, on the CPU, because `publish` is already O(records): it packs
 * every record and every record's bounds each revision. What it must not be is
 * O(dirty bricks x records) on the *GPU*, which is what this removes.
 *
 * Two tiers rather than one. A record whose bounds cover more than
 * `maximumCellsPerRecord` cells — the ground plane, the room shell, the water
 * volume — is not localized by any grid, and scattering it would put a copy of
 * it in most cells and turn the index back into the record list. Those go to a
 * global list every brick reads, which is sound and, for the scenes this is for,
 * short.
 */
export function planSparseSceneRecordGrid(
  bounds: readonly SparseSceneAxisAlignedBounds[],
  worldOrigin: SparseSceneVector3,
  index: SparseSceneRecordIndexOptions,
  itemCapacity: number,
): SparseSceneRecordGridPlan {
  const [dimX, dimY, dimZ] = index.dimensions;
  const cells = dimX * dimY * dimZ;
  const maximumCells = index.maximumCellsPerRecord ?? 64;
  const counts = new Uint32Array(cells);
  const spans = new Int32Array(bounds.length * 6);
  const cellRanges = new Uint32Array(new ArrayBuffer(bounds.length * 2 * 4));
  const global: number[] = [];
  let used = 0;
  for (let record = 0; record < bounds.length; record += 1) {
    let covered = 1;
    for (let axis = 0; axis < 3; axis += 1) {
      const [low, high] = latticeSpan(
        bounds[record].minimum[axis], bounds[record].maximum[axis],
        worldOrigin[axis], index.cellExtent_m[axis], index.dimensions[axis],
      );
      spans[record * 6 + axis] = low;
      spans[record * 6 + 3 + axis] = high;
      covered *= Math.max(0, high - low + 1);
    }
    if (covered === 0 || covered > maximumCells || used + covered > itemCapacity) {
      global.push(record);
      spans[record * 6 + 3] = -1;
      continue;
    }
    used += covered;
    cellRanges[record * 2] = packGridCoordinate(spans[record * 6], spans[record * 6 + 1], spans[record * 6 + 2]);
    cellRanges[record * 2 + 1] = packGridCoordinate(spans[record * 6 + 3], spans[record * 6 + 4], spans[record * 6 + 5]);
    for (let z = spans[record * 6 + 2]; z <= spans[record * 6 + 5]; z += 1) {
      for (let y = spans[record * 6 + 1]; y <= spans[record * 6 + 4]; y += 1) {
        for (let x = spans[record * 6]; x <= spans[record * 6 + 3]; x += 1) counts[x + dimX * (y + dimY * z)] += 1;
      }
    }
  }
  const offsets = new Uint32Array(new ArrayBuffer((cells + 1) * 4));
  let running = 0;
  for (let cell = 0; cell < cells; cell += 1) { offsets[cell] = running; running += counts[cell]; }
  offsets[cells] = running;
  const cursor = offsets.slice(0, cells);
  const items = new Uint32Array(new ArrayBuffer(running * 4));
  for (let record = 0; record < bounds.length; record += 1) {
    if (spans[record * 6 + 3] < spans[record * 6]) continue;
    for (let z = spans[record * 6 + 2]; z <= spans[record * 6 + 5]; z += 1) {
      for (let y = spans[record * 6 + 1]; y <= spans[record * 6 + 4]; y += 1) {
        for (let x = spans[record * 6]; x <= spans[record * 6 + 3]; x += 1) {
          const cell = x + dimX * (y + dimY * z);
          items[cursor[cell]] = record;
          cursor[cell] += 1;
        }
      }
    }
  }
  return { offsets, items, globalRecords: new Uint32Array(global), cellRanges };
}

/**
 * Slot each aggregate's parameter block will occupy in the companion arena.
 *
 * Publication order over the cluster subsequence, derived the same way by the
 * record packer and the arena packer so the two cannot disagree about which
 * block a record names. Non-cluster primitives get `-1` and never look.
 */
export function sparseSceneClusterSlots(primitives: readonly SparseScenePrimitive[]): readonly number[] {
  let next = 0;
  return primitives.map((primitive) => (primitive.kind === "smooth-union-cluster" ? next++ : -1));
}

/** Aggregate packings of a publication, in the order `sparseSceneClusterSlots` assigns. */
export function sparseSceneClusterPackings(
  primitives: readonly SparseScenePrimitive[],
): readonly SvoSmoothUnionClusterPacking[] {
  return primitives.flatMap((primitive) => (primitive.kind === "smooth-union-cluster" ? [primitive.packing] : []));
}

/** The companion arena a publication's aggregates are evaluated against. */
export function packSparseSceneClusterArena(
  primitives: readonly SparseScenePrimitive[],
  capacity = SPARSE_SCENE_CLUSTER_CAPACITY,
): Uint32Array<ArrayBuffer> {
  const packings = sparseSceneClusterPackings(primitives);
  if (packings.length > capacity) {
    throw new RangeError(`Live scene publishes ${packings.length} aggregates, above the arena's ${capacity}`);
  }
  return packSvoClusterArena(packings, capacity);
}

/**
 * Which arena block each record names, and the blocks themselves, in one pass.
 *
 * Tapes are **shared**, not one per record. A record addresses a block by index,
 * so nothing ever required the mapping to be injective — but it was, and that
 * made the arena a ceiling on field-program *records* rather than on distinct
 * shapes. A dense recursive crown is the case this protects: hundreds of foliage
 * records may be drawn from a small set of quantised tapes, so an injective
 * numbering can ask for more blocks than the 256 the arena holds and the
 * publication threw before the octree could be planned.
 *
 * Keyed on the serialised tape, which is the whole of what a block holds, so two
 * records share a block exactly when the shader would read identical words out
 * of it. This is the same rule `svoScenePrimitivesFromEnvironmentCatalog` uses
 * for the renderer's arena, and it has to be: a scene the renderer can draw must
 * not fail to voxelize.
 *
 * Sharing is sound because a tape is evaluated in the record's own local frame —
 * `scenePrimitiveAbiRecord` carries the centre and orientation, the block carries
 * only the shape — so two records naming one block are the same shape placed
 * twice, which is exactly what a crown of quantised masses is.
 *
 * Slots are numbered independently of the cluster slots above, because the two
 * arenas are separate and the shape in the record's type byte is what selects
 * between them.
 */
function sparseSceneFieldProgramAssignment(primitives: readonly SparseScenePrimitive[]): {
  readonly slots: readonly number[];
  readonly programs: readonly SvoFieldProgram[];
} {
  const slots: number[] = [];
  const programs: SvoFieldProgram[] = [];
  const slotByTape = new Map<string, number>();
  for (const primitive of primitives) {
    if (primitive.kind !== "field-program") {
      slots.push(-1);
      continue;
    }
    const tape = JSON.stringify(primitive.program);
    const shared = slotByTape.get(tape);
    if (shared !== undefined) {
      slots.push(shared);
      continue;
    }
    slotByTape.set(tape, programs.length);
    slots.push(programs.length);
    programs.push(primitive.program);
  }
  return { slots, programs };
}

/**
 * Slot each field program's tape will occupy in its own companion arena.
 *
 * Records whose tapes serialise identically share one slot; see
 * {@link sparseSceneFieldProgramAssignment}.
 */
export function sparseSceneFieldProgramSlots(primitives: readonly SparseScenePrimitive[]): readonly number[] {
  return sparseSceneFieldProgramAssignment(primitives).slots;
}

/**
 * Distinct tapes of a publication, in the order `sparseSceneFieldProgramSlots`
 * assigns. One entry per *block*, so this is the number the arena's capacity is
 * measured against — not the number of field-program records.
 */
export function sparseSceneFieldPrograms(
  primitives: readonly SparseScenePrimitive[],
): readonly SvoFieldProgram[] {
  return sparseSceneFieldProgramAssignment(primitives).programs;
}

/** The companion arena a publication's field programs are evaluated against. */
export function packSparseSceneFieldProgramArena(
  primitives: readonly SparseScenePrimitive[],
  capacity = SPARSE_SCENE_FIELD_PROGRAM_CAPACITY,
): Uint32Array<ArrayBuffer> {
  const programs = sparseSceneFieldPrograms(primitives);
  if (programs.length > capacity) {
    throw new RangeError(`Live scene publishes ${programs.length} field programs, above the arena's ${capacity}`);
  }
  return packSvoFieldProgramArena(programs, capacity);
}

/**
 * Pack three vec4 words per primitive. The fourth lane of the first two vec4s
 * is bitcast on GPU to preserve exact type and material/owner integer identity:
 * `{ center.xyz, type }, { extent.xyz, packedIdentity }, { quaternion.xyzw }`.
 *
 * The type lane carries a second field in its upper 24 bits: the aggregate's
 * block slot in the companion cluster arena. It rides there rather than in a
 * fourth vec4 because the record is otherwise full and widening the stride
 * would cost every primitive sixteen bytes to carry a number only aggregates
 * read — and because a slot is a *property of the shape*, so a record that
 * names a shape with no arena block cannot be constructed by forgetting a lane.
 */
export function packSparseScenePrimitives(primitives: readonly SparseScenePrimitive[]): Uint32Array<ArrayBuffer> {
  const words = new Uint32Array(new ArrayBuffer(primitives.length * SPARSE_SCENE_PRIMITIVE_STRIDE_BYTES));
  const floats = new Float32Array(words.buffer);
  const clusterSlots = sparseSceneClusterSlots(primitives);
  const fieldProgramSlots = sparseSceneFieldProgramSlots(primitives);
  for (let index = 0; index < primitives.length; index += 1) {
    const primitive = primitives[index];
    finiteVector(primitive.center, "Primitive center");
    validateIdentity(primitive.materialId, primitive.ownerId);
    const extent = primitiveExtent(primitive);
    const orientation = normalizedQuaternion(primitive.orientation);
    const base = index * (SPARSE_SCENE_PRIMITIVE_STRIDE_BYTES / 4);
    const clusterSlot = clusterSlots[index];
    const fieldProgramSlot = fieldProgramSlots[index];
    if (clusterSlot >= SPARSE_SCENE_CLUSTER_CAPACITY) throw new RangeError("Live scene aggregate arena capacity exceeded");
    if (fieldProgramSlot >= SPARSE_SCENE_FIELD_PROGRAM_CAPACITY) {
      throw new RangeError("Live scene field-program arena capacity exceeded");
    }
    // At most one of the two is non-negative: a shape is a cluster, a field
    // program, or neither, and the type byte beside the slot says which arena
    // the number indexes.
    const slot = Math.max(clusterSlot, fieldProgramSlot);
    floats.set(primitive.center, base);
    words[base + 3] = primitiveType(primitive) | (slot < 0 ? 0 : slot << PRIMITIVE_ARENA_SLOT_SHIFT);
    floats.set(extent, base + 4);
    words[base + 7] = packMaterialOwner(primitive.materialId, primitive.ownerId);
    floats.set(orientation, base + 8);
  }
  return words;
}

function inverseRotate(point: SparseSceneVector3, quaternion: SparseSceneQuaternion): SparseSceneVector3 {
  const [qx, qy, qz, qw] = quaternion;
  // Apply conjugate(q) * point * q using the cross-product quaternion form.
  const tx = 2 * (-qy * point[2] + qz * point[1]);
  const ty = 2 * (-qz * point[0] + qx * point[2]);
  const tz = 2 * (-qx * point[1] + qy * point[0]);
  return [
    point[0] + qw * tx + (-qy * tz + qz * ty),
    point[1] + qw * ty + (-qz * tx + qx * tz),
    point[2] + qw * tz + (-qx * ty + qy * tx),
  ];
}

function boxDistance(point: SparseSceneVector3, halfExtents: SparseSceneVector3): number {
  const q = point.map((value, axis) => Math.abs(value) - halfExtents[axis]) as unknown as SparseSceneVector3;
  const outside = Math.hypot(Math.max(q[0], 0), Math.max(q[1], 0), Math.max(q[2], 0));
  return outside + Math.min(Math.max(q[0], q[1], q[2]), 0);
}

function cylinderDistance(point: SparseSceneVector3, radius: number, halfHeight: number): number {
  const radial = Math.hypot(point[0], point[2]) - radius;
  const vertical = Math.abs(point[1]) - halfHeight;
  return Math.hypot(Math.max(radial, 0), Math.max(vertical, 0)) + Math.min(Math.max(radial, vertical), 0);
}

function ellipsoidDistance(point: SparseSceneVector3, radii: SparseSceneVector3): number {
  const k0 = Math.hypot(point[0] / radii[0], point[1] / radii[1], point[2] / radii[2]);
  const k1 = Math.hypot(point[0] / (radii[0] ** 2), point[1] / (radii[1] ** 2), point[2] / (radii[2] ** 2));
  return k1 > 1e-12 ? k0 * (k0 - 1) / k1 : -Math.min(...radii);
}

function capsuleDistance(point: SparseSceneVector3, radius: number, halfLength: number): number {
  const segmentY = Math.max(-halfLength, Math.min(halfLength, point[1]));
  return Math.hypot(point[0], point[1] - segmentY, point[2]) - radius;
}

function torusDistance(point: SparseSceneVector3, majorRadius: number, minorRadius: number): number {
  return Math.hypot(Math.hypot(point[0], point[2]) - majorRadius, point[1]) - minorRadius;
}

function coneDistance(point: SparseSceneVector3, baseRadius: number, halfHeight: number, topRadius: number): number {
  const radial = Math.hypot(point[0], point[2]);
  const capRadius = point[1] < 0 ? baseRadius : topRadius;
  const cap: readonly [number, number] = [radial - Math.min(radial, capRadius), Math.abs(point[1]) - halfHeight];
  const slope: readonly [number, number] = [topRadius - baseRadius, 2 * halfHeight];
  const toApex: readonly [number, number] = [topRadius - radial, halfHeight - point[1]];
  const projection = Math.min(1, Math.max(0, (toApex[0] * slope[0] + toApex[1] * slope[1]) / (slope[0] ** 2 + slope[1] ** 2)));
  const side: readonly [number, number] = [radial - topRadius + slope[0] * projection, point[1] - halfHeight + slope[1] * projection];
  const inside = side[0] < 0 && cap[1] < 0;
  return (inside ? -1 : 1) * Math.sqrt(Math.min(cap[0] ** 2 + cap[1] ** 2, side[0] ** 2 + side[1] ** 2));
}

/** CPU mirror of the WGSL primitive SDF, useful for topology planning and tests. */
export function sparseScenePrimitiveSignedDistance(
  primitive: SparseScenePrimitive,
  worldPoint: SparseSceneVector3,
): number {
  finiteVector(worldPoint, "World point");
  finiteVector(primitive.center, "Primitive center");
  validateIdentity(primitive.materialId, primitive.ownerId);
  const localOffset: SparseSceneVector3 = [
    worldPoint[0] - primitive.center[0],
    worldPoint[1] - primitive.center[1],
    worldPoint[2] - primitive.center[2],
  ];
  const local = inverseRotate(localOffset, normalizedQuaternion(primitive.orientation));
  if (primitive.kind === "box") {
    positiveVector(primitive.halfExtents, "Box half extents");
    return boxDistance(local, primitive.halfExtents);
  }
  if (primitive.kind === "cylinder") {
    primitiveExtent(primitive);
    return cylinderDistance(local, primitive.radius, primitive.halfHeight);
  }
  if (primitive.kind === "capsule") {
    primitiveExtent(primitive);
    return capsuleDistance(local, primitive.radius, primitive.halfLength);
  }
  if (primitive.kind === "torus") {
    primitiveExtent(primitive);
    return torusDistance(local, primitive.majorRadius, primitive.minorRadius);
  }
  if (primitive.kind === "cone") {
    primitiveExtent(primitive);
    return coneDistance(local, primitive.baseRadius, primitive.halfHeight, primitive.topRadius);
  }
  // Three kinds have no cheap conservative equivalent, so they are evaluated
  // through the render ABI's own CPU sample — the same function the exactness
  // contract in `tests/webgpu-svo-primitive-exact.test.ts` holds against the
  // WGSL this pass now calls. This is a mirror of the GPU path, not a second
  // opinion about the shape.
  if (sparseSceneAbiTruePrimitive(primitive)) {
    primitiveExtent(primitive);
    const descriptor = abiDescriptorForPrimitive(primitive);
    return sampleSvoPrimitive(descriptor, { x: worldPoint[0], y: worldPoint[1], z: worldPoint[2] },
      primitive.kind === "smooth-union-cluster" ? () => primitive.packing : undefined,
      primitive.kind === "field-program" ? () => primitive.program : undefined).signedDistance_m;
  }
  positiveVector(primitive.radii, "Ellipsoid radii");
  return ellipsoidDistance(local, primitive.radii);
}

/**
 * The smallest solid a primitive draws, or `Infinity` when every feature it has
 * is the shape itself.
 *
 * Only the field family answers finitely: a lattice's finest lobe, a lobe set's
 * blend, a sweep's thinnest section. It is what decides whether a cell needs
 * more than its centre sample.
 */
export function sparseScenePrimitiveFeatureRadius(primitive: SparseScenePrimitive): number {
  // A cup's finest solid is its wall, and a wall thinner than a cell is exactly
  // the case the corner sweep exists for: the centre sample of a cell straddling
  // the wall sits in the cavity or outside, and the cup voxelizes as a ring of
  // holes that water pours straight through.
  if (primitive.kind === "cup") return primitive.wallThickness;
  if (primitive.kind !== "smooth-union-cluster") return Number.POSITIVE_INFINITY;
  return svoClusterFeatureRadius_m(
    { x: primitive.lobeRadii[0], y: primitive.lobeRadii[1], z: primitive.lobeRadii[2] },
    primitive.packing,
  );
}

/**
 * Offsets, in units of half a cell, at which a thin-featured primitive is
 * sampled in addition to the cell centre.
 *
 * The eight corners of the cell. The centre sample alone is *sound* for
 * occupancy — every kind here is a 1-Lipschitz lower bound, so a cell holding
 * solid has a centre distance no greater than its own radius — but soundness is
 * not the whole contract: the planar coverage law reads that distance as a
 * fraction, and a field whose features are finer than the cell has neither a
 * planar surface nor a unit gradient there, so a canopy of two-centimetre
 * florets in twenty-five-millimetre cells reports a fraction near zero across a
 * region that is substantially solid. Taking the minimum over the corners
 * recovers the feature that is inside the cell but away from its centre, which
 * is exactly the ≤1.5-cell case `lib/svo-scene-coverage.ts:129` flags as
 * "vulnerable to camera-dependent disappearance".
 *
 * Corners rather than faces because a lattice's lobes sit on a jittered grid:
 * face centres share two coordinates with the cell centre and miss a diagonal
 * lobe that the corners bracket.
 */
export const SPARSE_SCENE_CONSERVATIVE_OFFSETS: readonly SparseSceneVector3[] = Object.freeze([
  [-1, -1, -1], [1, -1, -1], [-1, 1, -1], [1, 1, -1],
  [-1, -1, 1], [1, -1, 1], [-1, 1, 1], [1, 1, 1],
] as const);

/** Whether a primitive's features are fine enough for the cell to need corner samples. */
export function sparseSceneNeedsConservativeSampling(
  primitive: SparseScenePrimitive,
  cellSize: SparseSceneVector3,
): boolean {
  return sparseScenePrimitiveFeatureRadius(primitive) < Math.max(cellSize[0], cellSize[1], cellSize[2]);
}

/**
 * Noise foliage is authored as a density threshold, not as a distance surface.
 * Its ABI value is divided by a conservative global gradient bound so the sign
 * is exact but the magnitude is intentionally compressed. Feeding that
 * magnitude to the planar SDF coverage law would therefore dilate the density
 * set by as much as a voxel radius and refill its ellipsoidal acceleration
 * envelope. Sample the threshold directly instead.
 */
function sparseSceneUsesThresholdOccupancy(primitive: SparseScenePrimitive): boolean {
  return primitive.kind === "smooth-union-cluster" && primitive.packing.field === "noise-foliage";
}

/**
 * Conservative cell-center occupancy mirror used by the GPU voxelization pass.
 *
 * It mirrors distance, fraction and the *material* half of the identity word.
 * The high half — the baked oct8 normal — has no mirror here, and that is a gap
 * rather than a decision: the normal is evaluated through the render ABI's
 * record, which this function's `SparseScenePrimitive` is a third the size of
 * and does not carry a cluster packing or a field-program tape for. Nothing
 * calls this today, so the divergence costs nothing; a caller that needs the
 * normal must build the ABI descriptor and go through `sampleSvoPrimitive`.
 */
export function sampleSparseScenePrimitiveCell(
  primitives: readonly SparseScenePrimitive[],
  cellCenter: SparseSceneVector3,
  cellSize: SparseSceneVector3,
): SparseSceneCellSample {
  positiveVector(cellSize, "Cell size");
  // Two accumulators on purpose. The distance lane stays the field's own value
  // at the cell centre, because the derived builder differentiates it for
  // radiance normals and a minimum over offset samples is not that field's
  // distance anywhere. Coverage is what the extra samples are for.
  let distance = Number.POSITIVE_INFINITY;
  let coverage = Number.POSITIVE_INFINITY;
  let identity = 0;
  const cellRadius = 0.5 * Math.hypot(...cellSize);
  for (const primitive of primitives) {
    const centre = sparseScenePrimitiveSignedDistance(primitive, cellCenter);
    let nearest = centre;
    if (sparseSceneUsesThresholdOccupancy(primitive)) {
      // Preserve only the exact threshold sign. Mapping it to the two endpoints
      // of the shared coverage law gives a binary voxel without a second output
      // path and mirrors the WGSL publication pass below.
      nearest = centre < 0 ? -cellRadius : cellRadius;
    } else if (sparseSceneNeedsConservativeSampling(primitive, cellSize)) {
      for (const offset of SPARSE_SCENE_CONSERVATIVE_OFFSETS) {
        const point = cellCenter.map((value, axis) => value + 0.5 * offset[axis] * cellSize[axis]) as unknown as SparseSceneVector3;
        nearest = Math.min(nearest, sparseScenePrimitiveSignedDistance(primitive, point));
      }
    }
    distance = Math.min(distance, centre);
    if (nearest < coverage) {
      coverage = nearest;
      identity = primitive.materialId & 0xffff;
    }
  }
  if (primitives.length === 0) return { solidSignedDistance: distance, solidFraction: 0, materialOwner: identity };
  const fraction = Math.max(0, Math.min(1, 0.5 - coverage / (2 * cellRadius)));
  return {
    solidSignedDistance: distance,
    solidFraction: fraction,
    materialOwner: fraction > 0 ? identity : 0,
  };
}

/**
 * Live scene maintenance. The scene primitive arena is authoritative; sparse
 * payloads are a revisioned acceleration cache rebuilt only for affected
 * bricks. All variable-length records share one fixed arena to stay below the
 * portable storage-binding limit.
 */
/**
 * The scene voxeliser, parameterised by the world's payload profile.
 *
 * Only two things move between profiles. The scene geometry lane is four
 * channels wide on `full` and two on `dry` — this pass writes exactly channels
 * 1 and 2 either way, so the stride changes and the meaning does not. And
 * `finalizeDirtyBricks` unions the scene and fluid material words when deciding
 * brick occupancy; a dry world has no fluid word, so that read is compiled out
 * rather than pointed at the absent-lane page.
 *
 * A dry world may additionally narrow the two surviving channels — see
 * {@link SparseBrickSceneGeometryFormat}. No surviving geometry arm changes how
 * this pass *writes*; each emits the text it emitted before formats existed, to the
 * character. What does share a word is the **occupancy mask**, which puts 32 voxels
 * in one, so the store becomes bit-disjoint atomics and the payload binding becomes
 * atomic with it — keyed on the payload mode, not the geometry format.
 */
interface RenderTerrainShaderLayout {
  readonly baseWords: number;
  readonly heightsBaseWords: number;
  readonly width: number;
  readonly depth: number;
  /** The image of authored pages drawn over the ground. Its authored lane says which cells are whose. */
  readonly editPages: WebgpuSolidWorldPageLayout;
}

export function renderTerrainProxyWGSL(layout?: RenderTerrainShaderLayout): string {
  if (!layout) return /* wgsl */ `
fn sampleRenderTerrain(_world:vec3f,_cellExtent:vec3f)->SolidWorldSample{
  return SolidWorldSample(0.0,1e20,0u,vec3f(0.0));}`;
  return /* wgsl */ `
const RT_BASE:u32=${layout.baseWords}u;
const RT_HEIGHTS:u32=${layout.heightsBaseWords}u;
const RT_WIDTH:i32=${layout.width};
const RT_DEPTH:i32=${layout.depth};
fn rtFloat(word:u32)->f32{return bitcast<f32>(atomicLoad(&maintenance[word]));}
fn rtHeight(q:vec2i)->f32{
  let at=clamp(q,vec2i(0),vec2i(RT_WIDTH-1,RT_DEPTH-1));
  return rtFloat(RT_HEIGHTS+u32(at.x+RT_WIDTH*at.y));
}
${svoRenderTerrainSamplingWGSL}
// Authored edits are drawn from the sparse voxel pages laid over this ground
// (live-terrain-overlay.ts). A page cell whose authored bit is set is the
// page's; every other cell, in a page or out of one, is the ground's.
const RT_EDIT_AUTHORED:u32=${WEBGPU_SOLID_WORLD_RENDER_PAGE_WORDS}u;
fn rtEditPageCount()->u32{return atomicLoad(&maintenance[SW_BASE+7u]);}
// One cell of the loaded page window: x is one where an edit authored the
// cell, and y is then the page's fraction of it.
fn rtEditCell(q:vec3i)->vec2f{
  if(swWindowCached){
    let l=vec3u(q-swTileLow);let cached=swTileCells[l.x+8u*(l.y+8u*l.z)];
    if((cached&256u)==0u){return vec2f(0.0);}
    return vec2f(1.0,f32(cached&255u)/255.0);
  }
  let upper=q>=swWindowSplit;
  let page=swWindowPages[select(0u,1u,upper.x)|select(0u,2u,upper.y)|select(0u,4u,upper.z)];
  if(page==INVALID_INDEX){return vec2f(0.0);}
  let local=vec3u(q&vec3i(7));let index=local.x+8u*(local.y+8u*local.z);
  let at=SW_BASE+SW_PAGE_BASE+page*SW_PAGE_WORDS;
  if(((atomicLoad(&maintenance[at+RT_EDIT_AUTHORED+(index>>5u)])>>(index&31u))&1u)==0u){return vec2f(0.0);}
  let word=atomicLoad(&maintenance[at+(index>>2u)]);
  return vec2f(1.0,f32((word>>(8u*(index&3u)))&255u)/255.0);
}
// The ground's height over a point, or far below where the heightfield has no column.
fn rtEditGround(xz:vec2f)->f32{
  let origin=vec2f(rtFloat(RT_BASE),rtFloat(RT_BASE+1u));
  let pitch=max(vec2f(rtFloat(RT_BASE+2u),rtFloat(RT_BASE+3u)),vec2f(1e-8));
  let q=vec2i(floor((xz-origin)/pitch));
  if(any(q<vec2i(0))||q.x>=RT_WIDTH||q.y>=RT_DEPTH){return -1e20;}
  return rtSurface(xz).x;
}
// The ground's height in cells over each column of the tile's block
// (swTileLoad), read once a tile. Every lane calls it before the barrier.
var<workgroup> rtTileGround:array<f32,64>;
fn rtTileLoad(lane:u32){
  if(!swTileActive){return;}
  let cell=max(swCell(),vec3f(1e-8));let origin=swOrigin();
  let column=swTileLow.xz+vec2i(i32(lane%8u),i32(lane/8u));
  rtTileGround[lane]=(rtEditGround(origin.xz+(vec2f(column)+vec2f(0.5))*cell.xz)-origin.y)/cell.y;
}
// A fitted tile that stands clear of every surface is not fitted. Far above
// the ground under it and the cells beside it, or far beneath it, with no
// edit page cell, primitive or backdrop in reach, every sample of the tile has
// one sign and so has every cell that shares a dual edge with it: no edge
// crosses, and nothing reads such a fit but its sign. The lanes bound the
// ground between them ahead of the barrier (rtFarLoad), and the tile then
// takes the ground's own sample for its fit (rtFarTile).
const RT_FAR_CELLS:f32=4.0;
const RT_FAR_BIAS:f32=1048576.0;
// The highest ground and the lowest, in sixteenths of a cell from the tile's
// floor, each rounded away from the tile; zero until a lane has written.
var<workgroup> rtFarHigh:atomic<u32>;
var<workgroup> rtFarLow:atomic<u32>;
// Set where a lane could not bound the ground.
var<workgroup> rtFarVoid:atomic<u32>;
// Every lane calls this ahead of the barrier. \`world\` is the tile's low
// corner and \`extent\` one of its cells.
fn rtFarLoad(world:vec3f,extent:vec3f,lane:u32,enabled:bool){
  if(!enabled){return;}
  let origin=vec2f(rtFloat(RT_BASE),rtFloat(RT_BASE+1u));
  let pitch=vec2f(rtFloat(RT_BASE+2u),rtFloat(RT_BASE+3u));
  let high=origin+pitch*vec2f(f32(RT_WIDTH),f32(RT_DEPTH));
  // The tile and a cell beside it, an eighth of each side to a lane.
  let low=world.xz-1.01*extent.xz;let span=6.02*extent.xz;
  // Well inside the heightfield, where its edge is no nearer than its ground.
  let reach=(RT_FAR_CELLS+1.0)*max(extent.x,max(extent.y,extent.z));
  if(any(low<origin+vec2f(reach))||any(low+span>high-vec2f(reach))){atomicStore(&rtFarVoid,1u);return;}
  let corner=low+span*vec2f(f32(lane%8u),f32(lane/8u))/8.0;
  let range=rtSurfaceRange(corner,corner+span/8.0);
  if(range.x<-1e19||range.y>1e19){atomicStore(&rtFarVoid,1u);return;}
  let step=max(extent.y,1e-8)/16.0;
  atomicMax(&rtFarHigh,u32(clamp(ceil((range.y-world.y)/step)+RT_FAR_BIAS,1.0,2.0*RT_FAR_BIAS)));
  atomicMax(&rtFarLow,u32(clamp(ceil((world.y-range.x)/step)+RT_FAR_BIAS,1.0,2.0*RT_FAR_BIAS)));
}
// One for a tile in clear air, minus one for a tile in the ground, zero for a
// tile to fit.
fn rtFarTile(extent:vec3f)->i32{
  if(atomicLoad(&rtFarVoid)!=0u){return 0;}
  let high=atomicLoad(&rtFarHigh);let low=atomicLoad(&rtFarLow);
  if(high==0u||low==0u){return 0;}
  let step=max(extent.y,1e-8)/16.0;
  let reach=RT_FAR_CELLS*max(extent.x,max(extent.y,extent.z));
  if((RT_FAR_BIAS-f32(high))*step>=reach){return 1;}
  if((RT_FAR_BIAS-f32(low))*step-4.0*extent.y>=reach){return -1;}
  return 0;
}
// The last stencil summed, kept for a gradient's probes. They stand a
// thousandth of a cell from a point already summed and move on one axis, so
// the sums over the other two are that point's own and only one axis's four
// weights are new. A probe past a cell's edge reads its neighbour's cubic,
// which meets this one in value, slope and curvature there.
var<private> rtMemoBase:vec3i;
var<private> rtMemoT:vec3f;
// 0 nothing held, 1 a stencil with no authored cell, 2 the sums below, 3 a
// block of one authored value, its field in the first of them.
var<private> rtMemoState:u32;
// Authored weight, the ground's share and the share as drawn, by cell along
// one axis and summed over the other two.
var<private> rtMemoX:array<vec3f,4>;
var<private> rtMemoY:array<vec3f,4>;
var<private> rtMemoZ:array<vec3f,4>;
fn rtSplineWeights(t:f32)->vec4f{let u=1.0-t;
  return vec4f(u*u*u,3.0*t*t*t-6.0*t*t+4.0,-3.0*t*t*t+3.0*t*t+3.0*t+1.0,t*t*t)/6.0;}
// The ground's field with the authored cells in reach laid over it. The
// page arm's field is K(0.5-s), s the cubic B-spline of its fractions and K
// four thirds of a cell. Here the same spline is taken of the cells as drawn:
// an authored cell gives its page fraction and any other the ground's share of
// it, the column height through the cell. With w the spline weight on authored
// cells and g the spline of the ground's shares alone,
//   field = (1-w)(A' - K(0.5-g)) + K(0.5-s)
// where A' is the analytic field saturated at the spline's plateau. All
// authored (w=1) it is the page arm's field exactly; where the authored cells
// hold what the ground would (s=g) it is the ground's, blended by w with its
// own spline; and with no authored cell in reach the analytic field is
// returned untouched, not recomputed.
fn rtEditedField(world:vec3f,analytic:f32)->f32{
  if(rtEditPageCount()==0u){return analytic;}
  let cell=max(swCell(),vec3f(1e-8));let origin=swOrigin();
  let p=(world-origin)/cell-vec3f(0.5);
  // Authored weight, the ground's share, the share as drawn.
  var sums=vec3f(0.0);var held=false;
  if(rtMemoState!=0u){
    let t=p-vec3f(rtMemoBase);let same=t==rtMemoT;let near=abs(t-rtMemoT)<vec3f(0.004);
    var axis=3u;
    if(same.y&&same.z&&near.x){axis=0u;}
    else if(same.x&&same.z&&near.y){axis=1u;}
    else if(same.x&&same.y&&near.z){axis=2u;}
    if(axis<3u){
      if(rtMemoState==1u){return analytic;}
      if(rtMemoState==3u){return rtMemoX[0].x;}
      let w=rtSplineWeights(t[axis]);
      if(axis==0u){sums=w.x*rtMemoX[0]+w.y*rtMemoX[1]+w.z*rtMemoX[2]+w.w*rtMemoX[3];}
      else if(axis==1u){sums=w.x*rtMemoY[0]+w.y*rtMemoY[1]+w.z*rtMemoY[2]+w.w*rtMemoY[3];}
      else{sums=w.x*rtMemoZ[0]+w.y*rtMemoZ[1]+w.z*rtMemoZ[2]+w.w*rtMemoZ[3];}
      held=true;
    }
  }
  if(!held){
    let base=vec3i(floor(p));let t=p-vec3f(base);
    rtMemoBase=base;rtMemoT=t;rtMemoState=1u;
    swWindowLoad(base-vec3i(1),base+vec3i(2));
    if(!swWindowOccupied){return analytic;}
    let wx=rtSplineWeights(t.x);let wy=rtSplineWeights(t.y);let wz=rtSplineWeights(t.z);
    var sx:array<vec3f,4>;var sy:array<vec3f,4>;var sz:array<vec3f,4>;
    var taken=array<u32,2>(0u,0u);
    if(swWindowCached){
      let tile=atomicLoad(&swTileSolid);
      // No cell of the tile's block is authored, so none of this stencil is.
      if((tile&2u)==0u){return analytic;}
      // Every cell of the block is authored and they hold one value, so the
      // spline is that value and the field the page arm's plateau, K(0.5-s).
      if((tile&12u)!=12u){
        let plateau=min(cell.x,min(cell.y,cell.z))*(4.0/3.0)*select(0.5,-0.5,(tile&4u)==0u);
        rtMemoX[0]=vec3f(plateau);rtMemoState=3u;
        return plateau;
      }
      // The same of this stencil's own cells, sixteen rows of four.
      let l=vec3u(base-vec3i(1)-swTileLow);
      var any=0u;var whole=0xfu;var empty=0xfu;
      for(var k=0u;k<4u;k+=1u){for(var j=0u;j<4u;j+=1u){
        let row=swTileRows[l.y+j+8u*(l.z+k)]>>l.x;
        any|=row;whole&=row>>8u;empty&=row>>16u;
      }}
      if((any&0xfu)==0u){return analytic;}
      if((whole&0xfu)==0xfu||(empty&0xfu)==0xfu){
        let plateau=min(cell.x,min(cell.y,cell.z))*(4.0/3.0)*select(0.5,-0.5,(whole&0xfu)==0xfu);
        rtMemoX[0]=vec3f(plateau);rtMemoState=3u;
        return plateau;
      }
      let along=wx.x+wx.y+wx.z+wx.w;
      for(var k=0u;k<4u;k+=1u){for(var j=0u;j<4u;j+=1u){
        let row=swTileRows[l.y+j+8u*(l.z+k)]>>l.x;let authored=row&0xfu;
        if(authored==0u){continue;}
        taken[k>>1u]|=authored<<(4u*(j+4u*(k&1u)));
        let across=wy[j]*wz[k];
        // Four whole cells take the row's weight together.
        if(((row>>8u)&0xfu)==0xfu){
          let term=vec3f(1.0,0.0,1.0);
          for(var i=0u;i<4u;i+=1u){sx[i]+=across*term;}
          sy[j]+=along*wz[k]*term;sz[k]+=along*wy[j]*term;
          continue;
        }
        for(var i=0u;i<4u;i+=1u){
          if(((authored>>i)&1u)==0u){continue;}
          let term=vec3f(1.0,0.0,f32(swTileCells[l.x+i+8u*(l.y+j+8u*(l.z+k))]&255u)/255.0);
          sx[i]+=across*term;sy[j]+=wx[i]*wz[k]*term;sz[k]+=wx[i]*wy[j]*term;
        }
      }}
    }else{
      for(var k=0;k<4;k+=1){for(var j=0;j<4;j+=1){for(var i=0;i<4;i+=1){
        let tap=rtEditCell(base+vec3i(i,j,k)-vec3i(1));
        if(tap.x<=0.0){continue;}
        let term=vec3f(1.0,0.0,tap.y);
        sx[i]+=wy[j]*wz[k]*term;sy[j]+=wx[i]*wz[k]*term;sz[k]+=wx[i]*wy[j]*term;
        let bit=u32(i+4*(j+4*k));taken[bit>>5u]|=1u<<(bit&31u);
      }}}
    }
    if((taken[0]|taken[1])==0u){return analytic;}
    // With every tap authored the ground has no weight left to be given.
    let grounded=(taken[0]&taken[1])!=0xffffffffu;
    for(var k=0;grounded&&k<4;k+=1){for(var i=0;i<4;i+=1){
      let column=base+vec3i(i,0,k)-vec3i(1);
      var height=0.0;
      if(swWindowCached){let l=vec2u(column.xz-swTileLow.xz);height=rtTileGround[l.x+8u*l.y];}
      else{height=(rtEditGround(origin.xz+(vec2f(column.xz)+vec2f(0.5))*cell.xz)-origin.y)/cell.y;}
      for(var j=0;j<4;j+=1){
        let share=clamp(height-f32(column.y+j),0.0,1.0);
        if(share<=0.0){continue;}
        let bit=u32(i+4*(j+4*k));
        // An authored cell is drawn as its page's fraction, not the ground's share.
        let term=vec3f(0.0,share,select(share,0.0,((taken[bit>>5u]>>(bit&31u))&1u)!=0u));
        sx[i]+=wy[j]*wz[k]*term;sy[j]+=wx[i]*wz[k]*term;sz[k]+=wx[i]*wy[j]*term;
      }
    }}
    rtMemoX=sx;rtMemoY=sy;rtMemoZ=sz;rtMemoState=2u;
    sums=wx.x*sx[0]+wx.y*sx[1]+wx.z*sx[2]+wx.w*sx[3];
  }
  let authored=sums.x;let ground=sums.y;let voxels=sums.z;
  if(authored<=0.0){return analytic;}
  let scale=min(cell.x,min(cell.y,cell.z))*(4.0/3.0);
  // Unit slope at the surface, level at the plateau: p(s)=s-(16/27)s^3 on [-3/4,3/4].
  let s=clamp(analytic/scale,-0.75,0.75);let saturated=scale*(s-(16.0/27.0)*s*s*s);
  let edited=(1.0-authored)*(saturated-scale*(0.5-ground))+scale*(0.5-voxels);
  // Outside the heightfield the analytic field is a sentinel, not a distance.
  if(analytic>1e19){return edited;}
  // The saturated field leaves the analytic one away from the surface; a
  // thirty-second of the weight in, the edited field has taken over.
  return mix(analytic,edited,min(1.0,32.0*authored));
}
// A voxel centre's sample with the edits laid over the ground's own. An
// authored cell is its page's whole sample; any other keeps the ground's and
// takes from its page only a repainted material.
fn rtEditedSample(world:vec3f,cellExtent:vec3f,ground:SolidWorldSample)->SolidWorldSample{
  if(rtEditPageCount()==0u){return ground;}
  let a=swAddress(vec3i(floor((world-swOrigin())/max(swCell(),vec3f(1e-8)))));
  if(a.x==INVALID_INDEX){return ground;}
  let at=SW_BASE+SW_PAGE_BASE+a.x*SW_PAGE_WORDS;
  if(((atomicLoad(&maintenance[at+RT_EDIT_AUTHORED+(a.y>>5u)])>>(a.y&31u))&1u)!=0u){
    return sampleSolidWorldPages(world,cellExtent);
  }
  let word=atomicLoad(&maintenance[at+${WEBGPU_SOLID_WORLD_PHYSICS_PAGE_WORDS}u+(a.y>>1u)]);
  let painted=(word>>(16u*(a.y&1u)))&65535u;
  if(ground.fraction>0.0&&painted!=0u){return SolidWorldSample(ground.fraction,ground.distance,painted,ground.normal);}
  return ground;
}
// Whether an authored solid cell can reach the box: every cell it spans and
// one either side. A span wider than a page window is answered by its pages.
fn rtEditMayOccupy(minimum:vec3f,maximum:vec3f)->bool{
  if(rtEditPageCount()==0u){return false;}
  let cell=max(swCell(),vec3f(1e-8));let origin=swOrigin();
  let lo=vec3i(floor((minimum-origin)/cell))-vec3i(1);let hi=vec3i(floor((maximum-origin)/cell))+vec3i(1);
  if(all(hi-lo<vec3i(8))){
    swWindowLoad(lo,hi);
    if(!swWindowOccupied){return false;}
    for(var z=lo.z;z<=hi.z;z+=1){for(var y=lo.y;y<=hi.y;y+=1){for(var x=lo.x;x<=hi.x;x+=1){
      let tap=rtEditCell(vec3i(x,y,z));if(tap.x>0.0&&tap.y>0.0){return true;}
    }}}
    return false;
  }
  let a=vec3i(swFloorDiv8(lo.x),swFloorDiv8(lo.y),swFloorDiv8(lo.z));
  let b=vec3i(swFloorDiv8(hi.x),swFloorDiv8(hi.y),swFloorDiv8(hi.z));
  if(any(b-a>vec3i(3))){return true;}
  for(var z=a.z;z<=b.z;z+=1){for(var y=a.y;y<=b.y;y+=1){for(var x=a.x;x<=b.x;x+=1){
    if(swPageAt(vec3i(x,y,z))!=INVALID_INDEX){return true;}
  }}}
  return false;
}
fn sampleRenderTerrain(world:vec3f,cellExtent:vec3f)->SolidWorldSample{
  let origin=vec2f(rtFloat(RT_BASE),rtFloat(RT_BASE+1u));
  let cell=max(vec2f(rtFloat(RT_BASE+2u),rtFloat(RT_BASE+3u)),vec2f(1e-8));
  let point=(world.xz-origin)/cell;
  let q=vec2i(floor(point));
  var distance=1e20;var normal=vec3f(0.0);var fraction=0.0;var material=0u;
  if(all(q>=vec2i(0))&&q.x<RT_WIDTH&&q.y<RT_DEPTH){
    let surface=rtSurface(world.xz);distance=world.y-surface.x;
    normal=normalize(vec3f(-surface.y,1.0,-surface.z));
    let range=rtSurfaceRange(world.xz-0.5*cellExtent.xz,world.xz+0.5*cellExtent.xz);
    // Surface-crossing cells remain partial even on steep slopes. A vertical
    // centre-only coverage test incorrectly labelled some of them full/empty.
    fraction=clamp(0.5-distance/max(cellExtent.y+range.y-range.x,1e-8),1.0/255.0,254.0/255.0);
    if(world.y+0.5*cellExtent.y<=range.x){fraction=1.0;}
    if(world.y-0.5*cellExtent.y>=range.y){fraction=0.0;}
    material=atomicLoad(&maintenance[RT_BASE+6u]);
  }
  // Authored pages may extend past the terrain heightfield's XZ domain.
  return rtEditedSample(world,cellExtent,SolidWorldSample(fraction,distance,material,normal));
}`;
}

/** Page voxels either side of a point that `swSmoothNormal` reads. `swSmoothField` reads two. */
export const SOLID_WORLD_PAGE_SMOOTH_REACH_CELLS = 4;

export function solidWorldProxyWGSL(
  layout?: WebgpuSolidWorldPageLayout,
  renderTerrainLayout?: RenderTerrainShaderLayout,
  backdropDetail?: string,
  solidSurface?: string,
  /** Where a page keeps its authored bits, for a page image that has them. */
  authoredWords?: number,
  /** DMC replaces centre normals after fitting, except its far-terrain shortcut. */
  deferCentreNormals = false,
): string {
  // A backdrop's stored detail rings (backdrop-detail.ts) are unioned into
  // every static-solid sample; they lie outside the set's footprint, so the
  // union never changes a voxel the set owns.
  if (backdropDetail) return solidWorldProxyWGSL(layout, renderTerrainLayout, undefined, solidSurface, authoredWords, deferCentreNormals)
    .replace("fn sampleSolidWorld(", "fn sampleSolidWorldBase(") + /* wgsl */ `
${backdropDetail}
fn sampleSolidWorld(world:vec3f,cellExtent:vec3f)->SolidWorldSample{
  let base=sampleSolidWorldBase(world,cellExtent);
  if(base.fraction>=1.0){return base;}
  let detail=sampleBackdropDetail(world,cellExtent);
  if(detail.fraction>base.fraction){return detail;}
  return base;}`;
  // A terrain scene carries the page image too, for its authored edits. The
  // one shader holds both and is never rebuilt for an edit.
  if (renderTerrainLayout) return solidWorldProxyWGSL(renderTerrainLayout.editPages, undefined, undefined, undefined,
    WEBGPU_SOLID_WORLD_RENDER_PAGE_WORDS, deferCentreNormals)
    .replace("fn sampleSolidWorld(", "fn sampleSolidWorldPages(") + /* wgsl */ `
${renderTerrainProxyWGSL(renderTerrainLayout)}
fn sampleSolidWorld(world:vec3f,cellExtent:vec3f)->SolidWorldSample{
  return sampleRenderTerrain(world,cellExtent);}`;
  if (!layout) return /* wgsl */ `
struct SolidWorldSample{fraction:f32,distance:f32,material:u32,normal:vec3f}
fn sampleSolidWorld(_world:vec3f,_cellExtent:vec3f)->SolidWorldSample{
  return SolidWorldSample(0.0,1e20,0u,vec3f(0.0));}`;
  // The page window holds two pages an axis: nine cells, a reach of four.
  const reach = SOLID_WORLD_PAGE_SMOOTH_REACH_CELLS;
  const falloff = 2 / (reach * reach), cutoff = Math.exp(-falloff * (reach + 0.5) ** 2);
  return /* wgsl */ `
${deferCentreNormals ? "var<private> swSkipCentreNormal:bool;" : ""}
const SW_BASE:u32=${layout.baseWords}u;
const SW_DIRECTORY_CAPACITY:u32=${layout.directoryCapacity}u;
const SW_DIRECTORY_MASK:u32=${layout.directoryCapacity - 1}u;
const SW_DIRECTORY_BASE:u32=${layout.directoryBaseWords}u;
const SW_PAGE_BASE:u32=${layout.pageBaseWords}u;
const SW_PAGE_WORDS:u32=${layout.pageWords}u;
fn swHash(q:vec3i)->u32{var h=0x811c9dc5u;
  h=(h^bitcast<u32>(q.x))*0x01000193u;h=h^(h>>16u);
  h=(h^bitcast<u32>(q.y))*0x01000193u;h=h^(h>>16u);
  h=(h^bitcast<u32>(q.z))*0x01000193u;h=h^(h>>16u);
  h=h*0x01000193u;h=h^(h>>16u);return h|1u;}
fn swFloorDiv8(v:i32)->i32{return select(v/8,(v-7)/8,v<0);}
fn swPageAt(q:vec3i)->u32{if(swWorldEmpty){return INVALID_INDEX;}let hash=swHash(q);var slot=hash&SW_DIRECTORY_MASK;
  for(var probe=0u;probe<SW_DIRECTORY_CAPACITY;probe+=1u){
    let at=SW_BASE+SW_DIRECTORY_BASE+slot*${WEBGPU_SOLID_WORLD_ENTRY_WORDS}u;
    let state=atomicLoad(&maintenance[at]);if(state==0u){return INVALID_INDEX;}
    if(state==2u&&atomicLoad(&maintenance[at+1u])==hash
      &&bitcast<i32>(atomicLoad(&maintenance[at+2u]))==q.x
      &&bitcast<i32>(atomicLoad(&maintenance[at+3u]))==q.y
      &&bitcast<i32>(atomicLoad(&maintenance[at+4u]))==q.z){return atomicLoad(&maintenance[at+5u]);}
    slot=(slot+1u)&SW_DIRECTORY_MASK;}return INVALID_INDEX;}
fn swAddress(q:vec3i)->vec2u{let pageQ=vec3i(swFloorDiv8(q.x),swFloorDiv8(q.y),swFloorDiv8(q.z));
  let local=q-pageQ*8;return vec2u(swPageAt(pageQ),u32(local.x+8*(local.y+8*local.z)));}
fn swFractionQ8(q:vec3i)->u32{let a=swAddress(q);if(a.x==INVALID_INDEX){return 0u;}
  let word=atomicLoad(&maintenance[SW_BASE+SW_PAGE_BASE+a.x*SW_PAGE_WORDS+(a.y>>2u)]);
  return (word>>(8u*(a.y&3u)))&255u;}
fn swSdfQ8(q:vec3i)->i32{let a=swAddress(q);if(a.x==INVALID_INDEX){return 32767;}
  let word=atomicLoad(&maintenance[SW_BASE+SW_PAGE_BASE+a.x*SW_PAGE_WORDS
    +${WEBGPU_SOLID_WORLD_FRACTION_WORDS}u+(a.y>>1u)]);let v=(word>>(16u*(a.y&1u)))&65535u;
  return bitcast<i32>(select(v,v|0xffff0000u,(v&0x8000u)!=0u));}
fn swMaterial(q:vec3i)->u32{let a=swAddress(q);if(a.x==INVALID_INDEX){return 0u;}
  let word=atomicLoad(&maintenance[SW_BASE+SW_PAGE_BASE+a.x*SW_PAGE_WORDS
    +${WEBGPU_SOLID_WORLD_PHYSICS_PAGE_WORDS}u+(a.y>>1u)]);
  return (word>>(16u*(a.y&1u)))&65535u;}
fn swOrigin()->vec3f{return vec3f(bitcast<f32>(atomicLoad(&maintenance[SW_BASE+16u])),
  bitcast<f32>(atomicLoad(&maintenance[SW_BASE+17u])),bitcast<f32>(atomicLoad(&maintenance[SW_BASE+18u])));}
fn swCell()->vec3f{return vec3f(bitcast<f32>(atomicLoad(&maintenance[SW_BASE+20u])),
  bitcast<f32>(atomicLoad(&maintenance[SW_BASE+21u])),bitcast<f32>(atomicLoad(&maintenance[SW_BASE+22u])));}
struct SolidWorldSample{fraction:f32,distance:f32,material:u32,normal:vec3f}
fn sampleSolidWorld(world:vec3f,cellExtent:vec3f)->SolidWorldSample{let cell=max(swCell(),vec3f(1e-8));
  let latticePoint=(world-swOrigin())/cell;let q=vec3i(floor(latticePoint));
  let fractionQ8=swFractionQ8(q);let fraction=f32(fractionQ8)/255.0;
  let sdfDistance=f32(swSdfQ8(q))*min(cell.x,min(cell.y,cell.z))/256.0;
  // A full voxel is the exact cell AABB. Its centre SDF cannot distinguish
  // opposite faces (an isolated voxel has symmetric empty neighbours), so use
  // the same fraction lane to select its nearest face without introducing a
  // second geometry record or path. Partial voxels retain the authored SDF.
  let within=(latticePoint-floor(latticePoint))*cell;
  let faceDistance=min(within,cell-within);var axis=0u;
  if(faceDistance.y<faceDistance.x){axis=1u;}
  if(faceDistance.z<faceDistance[axis]){axis=2u;}
  let full=fractionQ8==255u;
  let distance=select(sdfDistance,-faceDistance[axis],full);
  // A whole cell's nearest *cell* face is usually internal to the solid.
  // At a cell centre its axis is decided by floating-point roundoff, producing
  // alternating dark bands on a continuous wall. Shade from the union's
  // boundary gradient; an interior cell has no surface normal to publish.
  var normal=vec3f(0.0);
  ${deferCentreNormals ? "if(!swSkipCentreNormal){" : ""}
  let g=vec3f(f32(swSdfQ8(q+vec3i(1,0,0))-swSdfQ8(q-vec3i(1,0,0)))/cell.x,
    f32(swSdfQ8(q+vec3i(0,1,0))-swSdfQ8(q-vec3i(0,1,0)))/cell.y,
    f32(swSdfQ8(q+vec3i(0,0,1))-swSdfQ8(q-vec3i(0,0,1)))/cell.z);
  let sdfNormal=select(vec3f(0.0),normalize(g),dot(g,g)>1e-8);
  normal=sdfNormal;
  if(full&&dot(g,g)>1e-8){normal=swSmoothNormal(world);}
  ${deferCentreNormals ? "}" : ""}
  return SolidWorldSample(fraction,distance,swMaterial(q),normal);}
// Continuous reconstructions of the page fractions for function-fitted
// surfaces. A stencil at most nine cells wide touches two pages an axis, so
// its pages are resolved once and every tap is a single word load.
var<private> swWindowPages:array<u32,8>;
var<private> swWindowSplit:vec3i;
var<private> swWindowOccupied:bool;
// A fitted 4³-cell tile's stencils all fall in one 8³ block of page cells.
// Its lanes read the block once (swTileLoad) and every window inside it is
// answered from workgroup memory: a cell's fraction in the low byte and its
// authored bit above. swTileSolid holds which of the two any cell has (1 a
// fraction, 2 the bit), and whether any cell is other than authored and whole
// (4) or other than authored and empty (8).
var<workgroup> swTileCells:array<u32,512>;
var<workgroup> swTileSolid:atomic<u32>;
// The block again by row along x, a bit a cell: the authored cells in the low
// byte, those of them that are whole in the next and those empty in the third.
var<workgroup> swTileRows:array<u32,64>;
var<private> swTileLow:vec3i;
var<private> swTileActive:bool;
var<private> swWindowCached:bool;
// The world holds no page, read from the header by a staging lane. With no
// page every lookup answers INVALID_INDEX, so none probes the directory: a
// scene whose ground is all imported (Canal Digger's hillside) otherwise hashes
// its way to nothing at every sample of a fit. False until staging sets it,
// so the kernels that never stage a tile keep the full lookup.
var<private> swWorldEmpty:bool;
// Every lane of the workgroup calls this, ahead of a workgroup barrier.
// \`world\` is the tile's low corner and \`extent\` one of its cells.
fn swTileLoad(world:vec3f,extent:vec3f,lane:u32,enabled:bool){
  let cell=max(swCell(),vec3f(1e-8));let origin=swOrigin();
  // A gradient's step past the tile either side.
  let margin=max(extent*0.002,vec3f(2e-6));
  let low=vec3i(floor((world-margin-origin)/cell-vec3f(0.5)))-vec3i(1);
  let high=vec3i(floor((world+4.0*extent+margin-origin)/cell-vec3f(0.5)))+vec3i(2);
  swTileLow=low;
  swWorldEmpty=atomicLoad(&maintenance[SW_BASE+7u])==0u;
  swTileActive=enabled&&all(high-low<vec3i(8))&&!swWorldEmpty;
  if(swTileActive){
    // A lane holds one row along x, which crosses a page at most once.
    let row=low+vec3i(0,i32(lane%8u),i32(lane/8u));
    var page=INVALID_INDEX;var held=vec3i(0);var solid=0u;var every=0x1ffu;var rows=0u;
    for(var x=0;x<8;x+=1){
      let q=row+vec3i(x,0,0);
      let pageQ=vec3i(swFloorDiv8(q.x),swFloorDiv8(q.y),swFloorDiv8(q.z));
      if(x==0||pageQ.x!=held.x){page=swPageAt(pageQ);held=pageQ;}
      var word=0u;
      if(page!=INVALID_INDEX){
        let local=vec3u(q-pageQ*8);let index=local.x+8u*(local.y+8u*local.z);
        let at=SW_BASE+SW_PAGE_BASE+page*SW_PAGE_WORDS;
        word=(atomicLoad(&maintenance[at+(index>>2u)])>>(8u*(index&3u)))&255u;${authoredWords === undefined ? "" : `
        word|=((atomicLoad(&maintenance[at+${authoredWords}u+(index>>5u)])>>(index&31u))&1u)<<8u;`}
      }
      swTileCells[u32(x)+8u*lane]=word;solid|=word;every&=word;
      rows|=(select(0u,1u,(word&256u)!=0u)|select(0u,256u,word==0x1ffu)|select(0u,65536u,word==256u))<<u32(x);
    }
    swTileRows[lane]=rows;
    let flags=select(0u,1u,(solid&255u)!=0u)|select(0u,2u,(solid&256u)!=0u)
      |select(0u,4u,every!=0x1ffu)|select(0u,8u,solid!=256u);
    if(flags!=0u){atomicOr(&swTileSolid,flags);}
  }
}
${solidSurface ?? ""}
fn swWindowLoad(lo:vec3i,hi:vec3i){
  swWindowCached=swTileActive&&all(lo>=swTileLow)&&all(hi<swTileLow+vec3i(8));
  if(swWindowCached){swWindowOccupied=(atomicLoad(&swTileSolid)&3u)!=0u;return;}
  let a=vec3i(swFloorDiv8(lo.x),swFloorDiv8(lo.y),swFloorDiv8(lo.z));
  let b=vec3i(swFloorDiv8(hi.x),swFloorDiv8(hi.y),swFloorDiv8(hi.z));
  swWindowSplit=b*8;swWindowOccupied=false;
  for(var c=0u;c<8u;c+=1u){
    let upper=vec3<bool>((c&1u)!=0u,(c&2u)!=0u,(c&4u)!=0u);
    // On an axis with one page every cell reads the upper entry.
    if(any((a==b)&!upper)){continue;}
    swWindowPages[c]=swPageAt(select(a,b,upper));
    swWindowOccupied=swWindowOccupied||swWindowPages[c]!=INVALID_INDEX;
  }
}
fn swWindowFraction(q:vec3i)->f32{
  if(swWindowCached){let l=vec3u(q-swTileLow);return f32(swTileCells[l.x+8u*(l.y+8u*l.z)]&255u)/255.0;}
  let upper=q>=swWindowSplit;
  let page=swWindowPages[select(0u,1u,upper.x)|select(0u,2u,upper.y)|select(0u,4u,upper.z)];
  if(page==INVALID_INDEX){return 0.0;}
  let local=vec3u(q&vec3i(7));let index=local.x+8u*(local.y+8u*local.z);
  let word=atomicLoad(&maintenance[SW_BASE+SW_PAGE_BASE+page*SW_PAGE_WORDS+(index>>2u)]);
  return f32((word>>(8u*(index&3u)))&255u)/255.0;
}
${solidSurface ? `// How far the loaded window's voxels have left the authored solid's own
// rasterization around the lattice point base+t: zero where the eight nearest
// are still what its centre samples give, one at a voxel cut away or added
// since. Binary voxels hold a slope only in the spacing of their steps; the
// solid they were sampled from holds it everywhere.
fn swWindowDeparture(base:vec3i,t:vec3f,cell:vec3f)->f32{
  // A centre this near the surface rasterizes either way.
  let slack=0.02*min(cell.x,min(cell.y,cell.z));
  var departed=0.0;
  for(var c=0u;c<8u;c+=1u){
    let corner=vec3i(vec3u(c&1u,(c>>1u)&1u,(c>>2u)&1u));
    let authored=swAuthoredDistance(swOrigin()+(vec3f(base+corner)+vec3f(0.5))*cell);
    if(abs(authored)>slack&&(swWindowFraction(base+corner)>=0.5)!=(authored<0.0)){
      let weight=mix(vec3f(1.0)-t,t,vec3f(corner));departed+=weight.x*weight.y*weight.z;
    }
  }
  return min(1.0,2.0*departed);
}
fn swAuthoredDeparture(world:vec3f)->f32{
  let cell=max(swCell(),vec3f(1e-8));
  let p=(world-swOrigin())/cell-vec3f(0.5);let base=vec3i(floor(p));
  swWindowLoad(base,base+vec3i(1));
  return swWindowDeparture(base,p-vec3f(base),cell);
}
fn swAuthoredGradient(world:vec3f,e:f32)->vec3f{
  return vec3f(swAuthoredDistance(world+vec3f(e,0.0,0.0))-swAuthoredDistance(world-vec3f(e,0.0,0.0)),
    swAuthoredDistance(world+vec3f(0.0,e,0.0))-swAuthoredDistance(world-vec3f(0.0,e,0.0)),
    swAuthoredDistance(world+vec3f(0.0,0.0,e))-swAuthoredDistance(world-vec3f(0.0,0.0,e)))/(2.0*e);
}
// The authored solid's normal at the face nearest a point in it or on it,
// facing either way through a wall. Midway through a wall the field creases,
// and a difference taken across the crease is of both faces at once: they
// cancel, and it falls short of the unit slope either has alone. The steepest
// of four gradients about the point is then one face's own.
fn swAuthoredNormal(world:vec3f)->vec3f{
  let cell=max(swCell(),vec3f(1e-8));let h=min(cell.x,min(cell.y,cell.z));
  var gradient=swAuthoredGradient(world,0.01*h);
  if(dot(gradient,gradient)<0.8){
    // A tetrahedron's corners: no one plane passes near all four.
    for(var c=0u;c<4u;c+=1u){
      let corner=vec3f(select(-1.0,1.0,c<2u),select(-1.0,1.0,(c&1u)==0u),select(-1.0,1.0,c==0u||c==3u));
      let probe=swAuthoredGradient(world+0.05*h*corner,0.01*h);
      if(dot(probe,probe)>dot(gradient,gradient)){gradient=probe;}
    }
  }
  if(dot(gradient,gradient)<1e-12){return vec3f(0.0);}
  return normalize(gradient);
}` : ""}
// The cubic B-spline of the fractions, as a field with unit slope across a
// flat voxel face: its zero set is that face exactly, and a staircase's
// corners round into one closed surface. No solid within the stencil returns
// the shared positive sentinel, so other sources keep their own exterior.${solidSurface ? `
// Where the voxels are still the authored solid's, the field is that solid's.` : ""}
fn swSmoothField(world:vec3f)->f32{
  if(swWorldEmpty){return 1e20;}
  let cell=max(swCell(),vec3f(1e-8));
  let p=(world-swOrigin())/cell-vec3f(0.5);let base=vec3i(floor(p));let t=p-vec3f(base);let u=vec3f(1.0)-t;
  let weights=array<vec3f,4>(u*u*u/6.0,(3.0*t*t*t-6.0*t*t+4.0)/6.0,
    (-3.0*t*t*t+3.0*t*t+3.0*t+1.0)/6.0,t*t*t/6.0);
  swWindowLoad(base-vec3i(1),base+vec3i(2));
  if(!swWindowOccupied){return 1e20;}
  var solid=0.0;
  for(var k=0;k<4;k+=1){for(var j=0;j<4;j+=1){for(var i=0;i<4;i+=1){
    solid+=weights[i].x*weights[j].y*weights[k].z*swWindowFraction(base+vec3i(i,j,k)-vec3i(1));
  }}}
  if(solid<=0.0){return 1e20;}
  let voxels=(0.5-solid)*min(cell.x,min(cell.y,cell.z))*(4.0/3.0);
  return ${solidSurface ? "mix(swAuthoredDistance(world),voxels,swWindowDeparture(base,t,cell))" : "voxels"};
}
// The plateau swSmoothField reaches deep inside a solid.
fn swSmoothFieldLimit()->f32{let cell=swCell();return min(cell.x,min(cell.y,cell.z))*(2.0/3.0);}
// The direction away from the solid within its reach: minus the gradient of
// a Gaussian blur of the fractions, half the reach wide. A binary staircase holds a
// slope only in the spacing of its steps, which no stencil narrower than a
// step can read; this one spans them, so a tapered or curved voxel wall
// shades as the wall instead of as its terraces. Zero where nothing is near.
fn swSmoothNormal(world:vec3f)->vec3f{
  if(swWorldEmpty){return vec3f(0.0);}
  let cell=max(swCell(),vec3f(1e-8));
  let p=(world-swOrigin())/cell-vec3f(0.5);let centre=vec3i(round(p));
  swWindowLoad(centre-vec3i(${reach}),centre+vec3i(${reach}));
  if(!swWindowOccupied){return vec3f(0.0);}
  var away=vec3f(0.0);
  for(var k=-${reach};k<=${reach};k+=1){for(var j=-${reach};j<=${reach};j+=1){for(var i=-${reach};i<=${reach};i+=1){
    let q=centre+vec3i(i,j,k);let fraction=swWindowFraction(q);
    if(fraction<=0.0){continue;}
    let d=p-vec3f(q);
    // Less the Gaussian's value half a cell past the reach, so the support is compact.
    away+=fraction*max(exp(-${falloff}*dot(d,d))-${cutoff},0.0)*d;
  }}}
  away/=cell;
  if(dot(away,away)<1e-12){return vec3f(0.0);}
  return normalize(away);
}
// The material of the nearest solid voxel around an empty one.
fn swNearestMaterial(world:vec3f)->u32{
  let q=vec3i(floor((world-swOrigin())/max(swCell(),vec3f(1e-8))));
  var material=0u;var nearest=4;
  for(var k=-1;k<=1;k+=1){for(var j=-1;j<=1;j+=1){for(var i=-1;i<=1;i+=1){
    let reach=i*i+j*j+k*k;if(reach>=nearest){continue;}
    let candidate=swMaterial(q+vec3i(i,j,k));
    if(candidate!=0u){material=candidate;nearest=reach;}
  }}}
  return material;
}`;
}

export function sparseSceneProxyVoxelizationShaderFor(
  profile: SparseBrickPayloadProfileName = "full",
  sceneGeometryFormat: SparseBrickSceneGeometryFormat = "f32x2",
  leafPayloadMode: SparseBrickLeafPayloadMode = "dense",
  solidWorldLayout?: WebgpuSolidWorldPageLayout,
  renderTerrainLayout?: RenderTerrainShaderLayout,
  surfaceContours = false,
  dualOffsetWords = 0,
  dualMarchingCubes = false,
  backdropDetail?: string,
  solidSurface?: string,
  solidBoundaryBaseWords?: number,
  fieldProgramExtraWords = 0,
  sculptCutOffsetWords?: number,
  terrainMaterial?: string,
): string {
  const dry = profile === "dry";
  const format = dry ? sceneGeometryFormat : "f32x2";
  const mode = dry ? leafPayloadMode : "dense";
  const dual = dualOffsetWords > 0 && dry;
  // Solids published as SolidWorld pages rather than as the render terrain.
  const pageSolids = Boolean(solidWorldLayout) && !renderTerrainLayout;
  const contours = surfaceContours && dry && format === "f16-unorm8";
  const deferCentreNormals = dual && dualMarchingCubes && !contours;
  // A payload word shared by more than one invocation of this dispatch needs an
  // atomic binding. Atomicity used to be keyed on the geometry format as well,
  // which was sound only while a two-voxels-a-word geometry lane existed; the
  // occupancy mask puts 32 voxels in one word at every geometry width, so the
  // payload mode is now the whole question.
  const sharedWord = mode !== "dense";
  const payloadType = sharedWord ? "array<atomic<u32>>" : "array<u32>";
  const readPayload = (index: string) => sharedWord ? `atomicLoad(&payload[${index}])` : `payload[${index}]`;
  const writePayload = (index: string, value: string) =>
    sharedWord ? `atomicStore(&payload[${index}],${value});` : `payload[${index}]=${value};`;
  const sceneStride = dry ? "2u" : "4u";
  const sceneDistance = dry ? "geometryBase" : "geometryBase+1u";
  const sceneFraction = dry ? "geometryBase+1u" : "geometryBase+2u";
  const fluidMaterial = dry ? "0u" : `${readPayload("controlLoad(18u)+voxelOffset+localIndex")}&0xffffu`;
  // The two word-per-voxel arms write through `writePayload` because *another*
  // lane may have made the binding atomic: an occupancy mask puts 32 voxels in one
  // word at every geometry width, so atomicity is no longer a property of this
  // lane's own packing. The `dense` expansion is unchanged to the character.
  const sceneGeometryStore = format === "f32x2"
    ? /* wgsl */ `  let geometryBase = sceneGeometryOffset() + output * ${sceneStride};
  ${writePayload(sceneDistance, "bitcast<u32>(bestDistance)")}
  ${writePayload(sceneFraction, "bitcast<u32>(primitiveFraction)")}`
    : format === "f16-unorm8"
      ? /* wgsl */ `  ${writePayload("sceneGeometryWord(sceneGeometryOffset(),output)",
        "packSceneGeometry(bestDistance,primitiveFraction,cellRadius)" + (contours ? "|(contourCode<<24u)" : ""))}`
      : /* wgsl */ `  // Two voxels share this word. The neighbour is another invocation of this
  // dispatch, so the half is cleared and set with bit-disjoint atomics: a plain
  // read-modify-write would drop one of the two.
  let geometryWord = sceneGeometryWord(sceneGeometryOffset(),output);
  atomicAnd(&payload[geometryWord],~sceneGeometryMask(output));
  atomicOr(&payload[geometryWord],
    packSceneGeometry(bestDistance,primitiveFraction,cellRadius)<<sceneGeometryShift(output));`;
  // The occupancy bit is written where the identity used to be *inferred*. Two
  // bit-disjoint atomics rather than one store, because 32 voxels share this word
  // and 31 of them are other invocations: clear-then-set is idempotent across
  // rebuilds and cannot drop a neighbour the way a read-modify-write would.
  const occupancyStore = mode === "dense" ? "" : /* wgsl */ `  let occupancyWord = bandedOccupancyWord(output);
  atomicAnd(&payload[occupancyWord],~bandedVoxelBit(output));
  if(primitiveFraction>0.0){atomicOr(&payload[occupancyWord],bandedVoxelBit(output));}`;
  // `finalizeDirtyBricks` summarises a leaf's occupancy for the macro-HDDA tier,
  // and it is the site the predicate move is *gated* on: the summary reaches the
  // primary, so a frame hash that holds proves the bit and the identity test are
  // the same predicate over the same data.
  const sceneOccupied = mode === "dense"
    ? `${readPayload("sceneMaterialOffset()+voxelOffset+localIndex")}&0xffffu`
    : "select(0u,1u,bandedOccupied(voxelOffset+localIndex))";
  const bandedCodec = mode === "dense" ? "" : sparseBrickBandedLeafCodecWGSL({
    occupancyBase: "params.banded.x", recordMaskBase: "params.banded.y",
    headerBase: "params.banded.z", blobBase: "params.banded.w",
    recordsBase: "params.bandedCapacities.w",
    load: (index) => `atomicLoad(&payload[${index}])`,
    mode,
  });
  const bandedEncoder = mode === "banded" ? bandedLeafEncoderWGSL() : "";
  // The bump allocator resets when a revision rebuilds *every* leaf, because every
  // allocation it holds is about to be reissued. A partial rebuild deliberately
  // does not reset: the previous block is still addressed by leaves this chunk is
  // not touching, so reuse would corrupt them, and the leak shows up as the
  // high-water mark climbing until the overflow flag fires. Recompacting on the
  // topology epoch — which `BRICK_RELOCATING` already contemplates — is the fix,
  // and it is a follow-up rather than a hidden failure.
  const bandedAllocatorReset = mode !== "banded" ? "" : /* wgsl */ `
  if(cursor==0u&&dirtyCount>=controlLoad(1u)){
    atomicStore(&payload[params.banded.w],0u);
    atomicStore(&payload[params.banded.w+1u],0u);
    atomicStore(&payload[params.banded.w+2u],0u);
    atomicStore(&payload[params.banded.w+3u],0u);
  }`;
  return /* wgsl */ `
struct ScenePrimitive {
  centerType: vec4f,
  extentIdentity: vec4f,
  rotation: vec4f,
}
struct Params {
  worldOrigin: vec4f,
  cell: vec4f,
  publication: vec4u,
  capacities: vec4u,
  offsets: vec4u,
  lanes: vec4u,
  banded: vec4u,
  bandedCapacities: vec4u,
}
@group(0) @binding(0) var<storage, read_write> structure: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read_write> payload: ${payloadType};
@group(0) @binding(2) var<storage, read> primitives: array<ScenePrimitive>;
@group(0) @binding(3) var<storage, read_write> maintenance: array<atomic<u32>>;
@group(0) @binding(4) var<uniform> params: Params;
${svoBrickContourWGSL}
${svoBrickContourFitWGSL}
${sparseBrickSceneGeometryCodecWGSL(format)}
${SVO_GBUFFER_NORMAL_OCT8_WGSL}
${sparseBrickSceneIdentityWordCodecWGSL()}
${bandedCodec}
${bandedEncoder}
${solidWorldProxyWGSL(solidWorldLayout, renderTerrainLayout, backdropDetail, solidSurface, undefined, deferCentreNormals)}
${terrainMaterial ?? ""}
${solidBoundaryBaseWords === undefined ? "" : proceduralSolidRenderWGSL(solidBoundaryBaseWords)}
${sculptCutOffsetWords === undefined ? "" : `fn sceneSculptCutLoad(word:u32)->u32{return atomicLoad(&maintenance[${sculptCutOffsetWords}u+word]);}
${svoSculptCutsWGSL("sceneSculptCutLoad")}
// A DMC field evaluates every candidate at one point before moving to its
// gradient probes. Their cut union is identical; scan it once per point.
var<private> sceneSculptDistanceHeld:bool;
var<private> sceneSculptDistancePoint:vec3f;
var<private> sceneSculptDistanceValue:f32;
fn sceneSculptApplyDistance(distance:f32,world:vec3f)->f32{
  if(!sceneSculptDistanceHeld||any(world!=sceneSculptDistancePoint)){
    sceneSculptDistancePoint=world;sceneSculptDistanceValue=svoSculptCutDistance(world);sceneSculptDistanceHeld=true;
  }
  return max(distance,-sceneSculptDistanceValue);
}
fn primitiveReceivesSculptCuts(primitive:ScenePrimitive)->bool{
  let owner=bitcast<u32>(primitive.extentIdentity.w)>>16u;
  return owner>=${SCENE_ENVIRONMENT_OWNER_BASE}u&&owner!=65535u;
}
fn primitiveHasSculptedNativeSurface(primitive:ScenePrimitive)->bool{
  let owner=bitcast<u32>(primitive.extentIdentity.w)>>16u;
  return owner!=65535u&&((sceneSculptCutLoad(${SVO_SCULPT_OWNER_MASK_OFFSET_WORDS}u+(owner>>5u))>>(owner&31u))&1u)!=0u;
}`}

const BRICK_ACTIVE:u32=${SVO_BRICK_LIFECYCLE.activeBit}u;
const BRICK_DIRTY:u32=${SVO_BRICK_LIFECYCLE.dirtyBit}u;
const BRICK_QUEUED:u32=${SVO_BRICK_LIFECYCLE.queuedBit}u;
const BRICK_RELOCATING:u32=${SVO_BRICK_LIFECYCLE.relocatingBit}u;
const OCCUPANCY_READY:u32=${SVO_BRICK_OCCUPANCY.readyBit}u;
const OCCUPANCY_OCCUPIED:u32=${SVO_BRICK_OCCUPANCY.occupiedBit}u;
const DIRTY_BRICK_OVERFLOW:u32=${SPARSE_SCENE_MAINTENANCE_OVERFLOW.dirtyBricks}u;
const CANDIDATE_OVERFLOW:u32=${SPARSE_SCENE_MAINTENANCE_OVERFLOW.candidates}u;
const INCOMPLETE_OVERFLOW:u32=${SPARSE_SCENE_MAINTENANCE_INCOMPLETE_OVERFLOW}u;
const TOPOLOGY_INCOMPLETE:u32=${SPARSE_SCENE_MAINTENANCE_OVERFLOW.topology}u;
const NO_MATERIAL_OWNER:u32=0xffff0000u;
const INVALID_INDEX:u32=${SPARSE_BRICK_INVALID_INDEX}u;
const INDEXED_BINNING:u32=${SPARSE_SCENE_MAINTENANCE_FLAGS.indexedBinning}u;
const CHUNK_BEGIN:u32=${SPARSE_SCENE_MAINTENANCE_STATE_WORDS.chunkBegin}u;
const CHUNK_END:u32=${SPARSE_SCENE_MAINTENANCE_STATE_WORDS.chunkEnd}u;
const CHUNK_CURSOR:u32=${SPARSE_SCENE_MAINTENANCE_STATE_WORDS.chunkCursor}u;
const MAXIMUM_BRICK_CANDIDATES:u32=${SPARSE_SCENE_MAINTENANCE_STATE_WORDS.maximumBrickCandidates}u;

fn primitiveCount()->u32{return params.publication.x;}
fn dirtyRegionCount()->u32{return params.publication.y;}
fn finestLevel()->u32{return params.publication.z;}
fn sceneRevision()->u32{return params.publication.w;}
fn dirtyBrickCapacity()->u32{return params.capacities.x;}
fn candidatesPerBrick()->u32{return params.capacities.y;}
fn primitiveBoundsOffset()->u32{return params.capacities.z;}
fn dirtyRegionOffset()->u32{return params.capacities.w;}
fn dirtyBrickOffset()->u32{return params.offsets.x;}
fn candidateOffset()->u32{return params.offsets.y;}
fn candidateBase(dirty:u32)->u32{return candidateOffset()+(dirty-chunkBegin())*candidatesPerBrick();}
fn stateOffset()->u32{return params.offsets.z;}
fn sceneGeometryOffset()->u32{return params.lanes.x;}
fn sceneMaterialOffset()->u32{return params.lanes.y;}
fn topologyOffset()->u32{return params.lanes.z;}
fn controlLoad(word:u32)->u32{return atomicLoad(&structure[word]);}
fn topologyLoad(word:u32)->u32{return atomicLoad(&structure[topologyOffset()+word]);}
fn topologyStore(word:u32,value:u32){atomicStore(&structure[topologyOffset()+word],value);}
fn topologyAnd(word:u32,value:u32)->u32{return atomicAnd(&structure[topologyOffset()+word],value);}
fn topologyOr(word:u32,value:u32)->u32{return atomicOr(&structure[topologyOffset()+word],value);}
fn loadArenaF32(word:u32)->f32{return bitcast<f32>(atomicLoad(&maintenance[word]));}
fn loadArenaWord(word:u32)->u32{return atomicLoad(&maintenance[word]);}
// The aggregate arena rides in the two lanes the params struct already left
// spare, rather than in a seventh vec4: this pass holds itself to four storage
// bindings and a fixed 96-byte uniform, and neither ceiling is worth breaking
// for two integers.
fn clusterArenaOffset()->u32{return params.offsets.w;}
// Two capacities in one lane, because there is no spare one and growing the
// fixed 96-byte uniform for a second integer is a worse trade than a mask. Both
// arenas are fixed-capacity and neither reaches 65 536 blocks, which is checked
// on the CPU rather than assumed here.
fn clusterArenaCapacity()->u32{return params.lanes.w&0xffffu;}
fn fieldProgramArenaCapacity()->u32{return params.lanes.w>>16u;}
/**
 * The tape arena sits immediately after the aggregate arena, derived rather than
 * transmitted — the same arrangement \`indexHeaderOffset\` already uses, and for
 * the same reason: an offset that is subtracted out of the allocation cannot
 * disagree with it, while one that had to be transmitted could.
 */
fn fieldProgramArenaOffset()->u32{
  return clusterArenaOffset()+clusterArenaCapacity()*${SVO_CLUSTER_ARENA_BLOCK.strideWords}u;
}
// The last two spare uniform lanes. Everything the record index needs beyond
// these is derived from offsets the block already carries, or read from the
// index header block below, so the index costs the uniform nothing.
fn brickBudget()->u32{return bitcast<u32>(params.worldOrigin.w);}
fn maintenanceFlags()->u32{return bitcast<u32>(params.cell.w);}
/**
 * Layout of everything after the aggregate arena, derived rather than passed.
 *
 * The arena is a fixed sequence of fixed-capacity blocks, and every capacity in
 * it is already visible here: the dirty-region *bounds* arena spans
 * \`dirtyBrickOffset()-dirtyRegionOffset()\` words, and the region *cell* arena
 * holds one equally-sized record per region, so the two are the same length by
 * construction. A capacity that had to be transmitted could disagree with the
 * allocation; one that is subtracted out of the allocation cannot.
 */
fn indexHeaderOffset()->u32{
  return fieldProgramArenaOffset()+fieldProgramArenaCapacity()*${SVO_FIELD_PROGRAM_BLOCK_WORDS}u+${fieldProgramExtraWords}u;
}
fn indexWord(word:u32)->u32{return loadArenaWord(indexHeaderOffset()+word);}
fn indexFloat(word:u32)->f32{return bitcast<f32>(indexWord(word));}
fn regionCellOffset()->u32{return indexHeaderOffset()+${SPARSE_SCENE_INDEX_HEADER.wordCount}u;}
fn leafClaimOffset()->u32{return regionCellOffset()+(dirtyBrickOffset()-dirtyRegionOffset());}
fn gridOffsetsOffset()->u32{return leafClaimOffset()+dirtyBrickCapacity();}
fn gridDimensions()->vec3u{
  return vec3u(indexWord(${SPARSE_SCENE_INDEX_HEADER.gridDimensionX}u),
    indexWord(${SPARSE_SCENE_INDEX_HEADER.gridDimensionY}u),
    indexWord(${SPARSE_SCENE_INDEX_HEADER.gridDimensionZ}u));
}
fn gridExtent()->vec3f{
  return vec3f(indexFloat(${SPARSE_SCENE_INDEX_HEADER.gridExtentX}u),
    indexFloat(${SPARSE_SCENE_INDEX_HEADER.gridExtentY}u),
    indexFloat(${SPARSE_SCENE_INDEX_HEADER.gridExtentZ}u));
}
fn gridCellCount()->u32{let d=gridDimensions();return d.x*d.y*d.z;}
fn gridItemsOffset()->u32{return gridOffsetsOffset()+gridCellCount()+1u;}
fn globalRecordsOffset()->u32{
  return gridItemsOffset()+indexWord(${SPARSE_SCENE_INDEX_HEADER.gridItemCapacity}u);
}
/**
 * The ground, as a column field rather than as a shape.
 *
 * There is no terrain primitive, no tenth type number and no terrain record:
 * the lattice is the octree's own finest cell lattice over its own domain, so a
 * voxel's column is its world cell coordinate and nothing about origin, spacing
 * or orientation has to be transmitted or agreed. Zero columns is the encoding
 * for "no ground", which is why there is no separate enable bit.
 */
fn primitiveCapacity()->u32{return (dirtyRegionOffset()-primitiveBoundsOffset())/8u;}
fn recordCellRangeOffset()->u32{return globalRecordsOffset()+primitiveCapacity();}
fn unpackGridCoordinate(word:u32)->vec3u{
  let mask=${(1 << SPARSE_SCENE_GRID_COORDINATE_BITS) - 1}u;
  return vec3u(word&mask,(word>>${SPARSE_SCENE_GRID_COORDINATE_BITS}u)&mask,
    (word>>${2 * SPARSE_SCENE_GRID_COORDINATE_BITS}u)&mask);
}
/** The grid cell a record was scattered into first, exactly as the CPU placed it. */
fn recordCellMinimum(primitiveIndex:u32)->vec3u{
  return unpackGridCoordinate(loadArenaWord(recordCellRangeOffset()+primitiveIndex*2u));
}
fn gridCoordinate(point:vec3f)->vec3u{
  let dimensions=gridDimensions();
  let raw=floor((point-params.worldOrigin.xyz)/gridExtent());
  return vec3u(clamp(raw,vec3f(0.0),vec3f(dimensions)-vec3f(1.0)));
}
fn gridCellIndex(coordinate:vec3u)->u32{
  let dimensions=gridDimensions();
  return coordinate.x+dimensions.x*(coordinate.y+dimensions.y*coordinate.z);
}
fn regionCellWord(region:u32,word:u32)->u32{
  return loadArenaWord(regionCellOffset()+region*${SPARSE_SCENE_REGION_CELL_WORDS}u+word);
}
/** The region owning a linear cell index, by binary search over the packed prefixes. */
fn regionForCell(cellIndex:u32)->u32{
  var low=0u;
  var high=dirtyRegionCount()-1u;
  loop{
    if(low>=high){break;}
    let mid=(low+high+1u)/2u;
    if(regionCellWord(mid,6u)<=cellIndex){low=mid;}else{high=mid-1u;}
  }
  return low;
}
fn popcountBelow(mask:u32,octant:u32)->u32{return countOneBits(mask&((1u<<octant)-1u));}
/**
 * The leaf owning one finest brick coordinate, or \`INVALID_INDEX\`.
 *
 * The same descent \`mutateTopology\` uses to insert one, read-only: child mask
 * in node word 3, first child in word 4, terminal leaf in word 6. It stops at
 * the first level whose octant is absent, so a coordinate in empty space costs
 * one or two loads rather than the full depth — which is what keeps a
 * whole-domain dirty region affordable on a sparse tree.
 */
fn leafAtBrickCoordinate(coordinate:vec3u)->u32{
  let maximumDepth=finestLevel();
  if(maximumDepth>21u||controlLoad(0u)==0u){return INVALID_INDEX;}
  var node=0u;
  for(var level=1u;level<=maximumDepth;level+=1u){
    let mask=topologyLoad(node*8u+3u)&0xffu;
    let bit=maximumDepth-level;
    let octant=((coordinate.x>>bit)&1u)|(((coordinate.y>>bit)&1u)<<1u)|(((coordinate.z>>bit)&1u)<<2u);
    if((mask&(1u<<octant))==0u){return topologyLoad(node*8u+6u);}
    node=topologyLoad(node*8u+4u)+popcountBelow(mask,octant);
  }
  return topologyLoad(node*8u+6u);
}
fn dirtyBrickTotal()->u32{return min(atomicLoad(&maintenance[stateOffset()]),dirtyBrickCapacity());}
fn chunkBegin()->u32{return atomicLoad(&maintenance[stateOffset()+CHUNK_BEGIN]);}
fn chunkEnd()->u32{return atomicLoad(&maintenance[stateOffset()+CHUNK_END]);}
// The shared render ABI, spliced here rather than at the top of the module
// because both arena decodes below read through \`loadArenaWord\`, which needs the
// maintenance binding and the params block above — and because the ABI's own
// field-program hook has to be declared before it.
${svoProceduralNoiseWGSL}
${svoFieldProgramWGSL({
  cacheSampledDistance: dual && dualMarchingCubes,
  functionName: "sceneFieldProgramBlock",
  loadWord: "loadArenaWord",
  baseWordExpression: "fieldProgramArenaOffset()",
  capacityExpression: "fieldProgramArenaCapacity()",
})}
// This pass owns its own arena, so its records name a tape by *slot* rather than
// by the word offset the renderer's records carry. That is the whole point of
// the hook being host-supplied: the ABI reads the reference the host published
// and asks the host what it means.
fn svoFieldProgramReferenceSample(reference:u32,localPoint:vec3f)->SvoFieldValue{
  return sceneFieldProgramBlock(reference,localPoint);
}
${svoPrimitiveWGSL}
${svoClusterArenaDecodeWGSL({
  functionName: "sceneClusterPacking",
  loadWord: "loadArenaWord",
  baseWordExpression: "clusterArenaOffset()",
  capacityExpression: "clusterArenaCapacity()",
})}

fn keyBit(low: u32, high: u32, bit: u32) -> u32 {
  if (bit >= 32u) { return (high >> (bit - 32u)) & 1u; }
  return (low >> bit) & 1u;
}
fn decodeMorton(low: u32, high: u32, level: u32) -> vec3u {
  var result = vec3u(0u);
  for (var bit = 0u; bit < level; bit += 1u) {
    let scale = 1u << bit;
    result.x += keyBit(low, high, 3u * bit) * scale;
    result.y += keyBit(low, high, 3u * bit + 1u) * scale;
    result.z += keyBit(low, high, 3u * bit + 2u) * scale;
  }
  return result;
}
fn leafBounds(leafIndex:u32)->mat2x3f{
  let leafBase=controlLoad(16u)+leafIndex*4u;
  let nodeIndex=topologyLoad(leafBase);
  let nodeBase=nodeIndex*8u;
  let level=topologyLoad(nodeBase+2u);
  let brick=decodeMorton(topologyLoad(nodeBase),topologyLoad(nodeBase+1u),level);
  var scale=1u;
  if(finestLevel()!=0xffffffffu&&finestLevel()>level){scale=1u<<(finestLevel()-level);}
  let brickSize=controlLoad(11u);
  let minimum=params.worldOrigin.xyz+vec3f(brick*brickSize*scale)*params.cell.xyz;
  let maximum=minimum+vec3f(f32(brickSize*scale))*params.cell.xyz;
  return mat2x3f(minimum,maximum);
}
fn boundsOverlap(a:mat2x3f,b:mat2x3f)->bool{
  return all(a[0]<=b[1])&&all(b[0]<=a[1]);
}
fn arenaBounds(word:u32)->mat2x3f{
  return mat2x3f(
    vec3f(loadArenaF32(word),loadArenaF32(word+1u),loadArenaF32(word+2u)),
    vec3f(loadArenaF32(word+4u),loadArenaF32(word+5u),loadArenaF32(word+6u)));
}
${dualGridPointWGSL}
fn inverseRotate(point: vec3f, quaternion: vec4f) -> vec3f {
  let vector = -quaternion.xyz;
  let twiceCross = 2.0 * cross(vector, point);
  return point + quaternion.w * twiceCross + cross(vector, twiceCross);
}
fn boxDistance(point: vec3f, halfExtents: vec3f) -> f32 {
  let q = abs(point) - halfExtents;
  return length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}
fn cylinderDistance(point: vec3f, radius: f32, halfHeight: f32) -> f32 {
  let q = vec2f(length(point.xz) - radius, abs(point.y) - halfHeight);
  return length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0);
}
fn capsuleDistance(point: vec3f, radius: f32, halfLength: f32) -> f32 {
  let segmentY = clamp(point.y, -halfLength, halfLength);
  return length(vec3f(point.x, point.y - segmentY, point.z)) - radius;
}
fn torusDistance(point: vec3f, majorRadius: f32, minorRadius: f32) -> f32 {
  return length(vec2f(length(point.xz) - majorRadius, point.y)) - minorRadius;
}
fn coneDistance(point: vec3f, baseRadius: f32, halfHeight: f32, topRadius: f32) -> f32 {
  let radial = length(point.xz);
  let capRadius = select(topRadius, baseRadius, point.y < 0.0);
  let cap = vec2f(radial - min(radial, capRadius), abs(point.y) - halfHeight);
  let slope = vec2f(topRadius - baseRadius, 2.0 * halfHeight);
  let toApex = vec2f(topRadius - radial, halfHeight - point.y);
  let projection = clamp(dot(toApex, slope) / dot(slope, slope), 0.0, 1.0);
  let side = vec2f(radial - topRadius, point.y - halfHeight) + slope * projection;
  let inside = side.x < 0.0 && cap.y < 0.0;
  return select(1.0, -1.0, inside) * sqrt(min(dot(cap, cap), dot(side, side)));
}
fn ellipsoidDistance(point: vec3f, radii: vec3f) -> f32 {
  let k0 = length(point / radii);
  let k1 = length(point / (radii * radii));
  return select(-min(radii.x, min(radii.y, radii.z)), k0 * (k0 - 1.0) / k1, k1 > 1e-8);
}
fn scenePrimitiveType(primitive: ScenePrimitive) -> u32 {
  return bitcast<u32>(primitive.centerType.w) & ${PRIMITIVE_TYPE_MASK}u;
}
fn scenePrimitiveArenaSlot(primitive: ScenePrimitive) -> u32 {
  return bitcast<u32>(primitive.centerType.w) >> ${PRIMITIVE_ARENA_SLOT_SHIFT}u;
}
/**
 * The kinds with no cheap conservative equivalent, as the render ABI's own
 * record. Built here rather than stored, because the voxelizer's record is a
 * third the size and the two lanes that differ — the identity word and the
 * arena reference — are exactly the two this pass owns differently.
 *
 * The reference lands in word 13 exactly where the ABI expects it, carrying this
 * pass's own convention: a slot, which is what its host hook above resolves.
 */
fn scenePrimitiveAbiRecord(primitive: ScenePrimitive, kind: u32) -> SvoPrimitiveRecord {
  return SvoPrimitiveRecord(
    vec4u(bitcast<vec3u>(primitive.centerType.xyz), kind),
    vec4u(bitcast<vec3u>(primitive.extentIdentity.xyz), bitcast<u32>(primitive.extentIdentity.w)),
    primitive.rotation,
    vec4u(0u, scenePrimitiveArenaSlot(primitive), 0u, 0u));
}
fn primitiveUncutDistance(primitive: ScenePrimitive, world: vec3f) -> f32 {
  let primitiveType = scenePrimitiveType(primitive);
  let offset = world - primitive.centerType.xyz;
  let local = inverseRotate(offset, primitive.rotation);
  if (primitiveType == 1u) { return boxDistance(local, primitive.extentIdentity.xyz); }
  if (primitiveType == 2u) { return cylinderDistance(local, primitive.extentIdentity.x, primitive.extentIdentity.y); }
  if (primitiveType == 3u) { return ellipsoidDistance(local, primitive.extentIdentity.xyz); }
  if (primitiveType == 4u) { return capsuleDistance(local, primitive.extentIdentity.x, primitive.extentIdentity.y); }
  if (primitiveType == 5u) { return torusDistance(local, primitive.extentIdentity.x, primitive.extentIdentity.y); }
  if (primitiveType == 6u) { return coneDistance(local, primitive.extentIdentity.x, primitive.extentIdentity.y, primitive.extentIdentity.z); }
  // Shapes 7-10 are the render ABI's, evaluated by the render ABI.
  if (primitiveType == ${SPARSE_SCENE_PRIMITIVE_TYPES["smooth-union-cluster"]}u) {
    return svoPrimitiveDistance_m(scenePrimitiveAbiRecord(primitive, SVO_KIND_SMOOTH_UNION_CLUSTER), world,
      sceneClusterPacking(scenePrimitiveArenaSlot(primitive)));
  }
  // The ABI's arm already divides by the tape's Lipschitz constant, so what comes
  // back is a 1-Lipschitz lower bound like every other shape here — which is
  // exactly what the centre-sample occupancy argument and the corner sweep below
  // are built on. See svoFieldProgramDistance_m in lib/svo-primitive-abi.ts.
  if (primitiveType == ${SPARSE_SCENE_PRIMITIVE_TYPES["field-program"]}u) {
    return svoPrimitiveDistance_m(scenePrimitiveAbiRecord(primitive, SVO_KIND_FIELD_PROGRAM), world,
      svoInvalidClusterPacking());
  }
  if (primitiveType == ${SPARSE_SCENE_PRIMITIVE_TYPES["round-cone"]}u) {
    return svoPrimitiveDistance_m(scenePrimitiveAbiRecord(primitive, SVO_KIND_ROUND_CONE), world,
      svoInvalidClusterPacking());
  }
  if (primitiveType == ${SPARSE_SCENE_PRIMITIVE_TYPES["rounded-cylinder"]}u) {
    return svoPrimitiveDistance_m(scenePrimitiveAbiRecord(primitive, SVO_KIND_ROUNDED_CYLINDER), world,
      svoInvalidClusterPacking());
  }
  if (primitiveType == ${SPARSE_SCENE_PRIMITIVE_TYPES.cup}u) {
    return svoPrimitiveDistance_m(scenePrimitiveAbiRecord(primitive, SVO_KIND_CUP), world,
      svoInvalidClusterPacking());
  }
  return 1e20;
}
fn primitiveDistance(primitive:ScenePrimitive,world:vec3f)->f32{
  let distance=primitiveUncutDistance(primitive,world);
  ${sculptCutOffsetWords === undefined ? "return distance;" : "if(primitiveReceivesSculptCuts(primitive)){return sceneSculptApplyDistance(distance,world);}return distance;"}
}
/**
 * The smallest solid this primitive draws, in metres, or a large number when
 * its only feature is the shape itself. Mirrors
 * \`sparseScenePrimitiveFeatureRadius\`.
 */
${dual ? `
${dualMarchingCubes ? `// Candidate indices are immutable for this dispatch. Avoid an atomic arena
// read at every field/gradient evaluation in a workgroup's shared sample grid.
var<workgroup> dmcCandidateIndices:array<u32,64>;
// A lower bound on each cached candidate's field anywhere a fit of this tile
// evaluates it (the tile, and a probe step past it), or -1e20 when the kind has
// no sound one. A candidate whose bound is at or above the running minimum
// cannot lower the field, so the loop skips it and every value it returns is
// the full loop's, and so is the source it names as the minimum.
var<workgroup> dmcCandidateLower:array<f32,64>;
fn dmcTileLowerBound(primitive:ScenePrimitive,lo:vec3f,hi:vec3f)->f32{
  let primitiveType=scenePrimitiveType(primitive);
  let centre=.5*(lo+hi);let reach=length(.5*(hi-lo));
  // Exact distances are 1-Lipschitz, and a sculpt cut only raises a distance.
  if(primitiveType==1u||primitiveType==2u||primitiveType==4u||primitiveType==5u||primitiveType==6u){
    let distance=primitiveUncutDistance(primitive,centre);
    return distance-reach-1e-6*(1.+abs(distance)+length(centre));
  }
  if(primitiveType==${SPARSE_SCENE_PRIMITIVE_TYPES["field-program"]}u){
    // The box in the record's frame: a ball about the centre's local point, with
    // room for the rotation's rounding.
    let record=scenePrimitiveAbiRecord(primitive,SVO_KIND_FIELD_PROGRAM);
    let local=svoPrimitiveLocalPoint(record,centre);
    let room=vec3f(reach+1e-5*(length(centre-primitive.centerType.xyz)+1.));
    return sceneFieldProgramBlockLower(svoPrimitiveFieldProgramReference(record),local-room,local+room);
  }
  return -1e20;
}
var<private> dmcCandidatesCached:bool;
fn dmcCandidateIndex(dirty:u32,i:u32)->u32{
  if(dmcCandidatesCached){return dmcCandidateIndices[i];}
  return atomicLoad(&maintenance[candidateBase(dirty)+i]);
}
// Which source gave dcField its last value: a candidate's index, or none for
// the base field (terrain, solid world, backdrop).
var<private> dcArgmin:u32;` : ""}
fn dcBaseField(world:vec3f)->f32{
  var value=1e20;
  ${renderTerrainLayout ? `let origin=vec2f(rtFloat(RT_BASE),rtFloat(RT_BASE+1u));let pitch=vec2f(rtFloat(RT_BASE+2u),rtFloat(RT_BASE+3u));
  ${dualMarchingCubes ? `// A finite exterior is required by dual-edge interpolation. Preserve the
  // bounded heightfield's sign while continuing its field through the halo.
  let high=origin+pitch*vec2f(f32(RT_WIDTH),f32(RT_DEPTH));let half=.5*(high-origin);
  let q=abs(world.xz-(origin+half))-half;
  let lateral=length(max(q,vec2f(0)))+min(max(q.x,q.y),0.);
  value=max(world.y-rtSurface(clamp(world.xz,origin,high)).x,lateral);` : `if(all(world.xz>=origin)&&all(world.xz<=origin+pitch*vec2f(f32(RT_WIDTH),f32(RT_DEPTH)))){value=world.y-rtSurface(world.xz).x;}` }
  // Authored cells in reach take the field to their pages'; with none it is returned as it came.
  value=rtEditedField(world,value);` : solidWorldLayout ? `// A page voxel's own stored distance is no field: it has a sentinel exterior
  // and, across a box's cells, a seam on every interior face, which fits to
  // terraces with gaps between them. The fractions are one: whole for a box
  // and the covered share along a round patch's surface.
  ${solidBoundaryBaseWords === undefined ? "value=swSmoothField(world);" : "let boundary=swBoundaryField(world,swSmoothFieldLimit());if(boundary<1e19){value=boundary;}else{value=swSmoothField(world);}"}` : ""}
  ${backdropDetail ? `// The backdrop is fitted from its continuous ground and scatter, never
  // from the voxel occupancy those became.
  value=min(value,backdropDetailField(world,.25*min(params.cell.x,params.cell.z)));` : ""}
  return value;
}
fn dcField(world:vec3f,dirty:u32,count:u32)->f32{
  var value=dcBaseField(world);
  ${dualMarchingCubes ? `dcArgmin=0xffffffffu;
  for(var i=0u;i<count;i+=1u){
    // A candidate bounded at or above the running minimum cannot lower it.
    if(dmcCandidatesCached&&dmcCandidateLower[i]>=value){continue;}
    let d=primitiveDistance(primitives[dmcCandidateIndex(dirty,i)],world);
    if(d<value){value=d;dcArgmin=i;}
  }` : `for(var i=0u;i<count;i+=1u){let p=primitives[atomicLoad(&maintenance[candidateBase(dirty)+i])];value=min(value,primitiveDistance(p,world));}`}
  return value;
}
${dualMarchingCubes ? `// The field at p in w and its gradient in xyz. The field is the least of its
// sources, so away from a tie its derivative is the nearest source's alone:
// the value pass reads every candidate once, and the six central differences,
// a thousandth of a cell apart, read only the source it named. Each probe is
// that source's own distance: the value the stencil over the whole field took
// wherever no other source comes within a thousandth of a cell of it.
fn dcFieldGradient(p:vec3f,cell:vec3f,dirty:u32,count:u32)->vec4f{
  let value=dcField(p,dirty,count);
  // The shared field uses a positive sentinel where no source is available.
  if(abs(value/max(cell.x,max(cell.y,cell.z)))>1e12){return vec4f(0,0,0,value);}
  let e=max(cell*.001,vec3f(1e-6));
  var d=array<f32,6>(0.,0.,0.,0.,0.,0.);
  if(dcArgmin==0xffffffffu){
    for(var i=0u;i<6u;i+=1u){var q=p;let axis=i>>1u;q[axis]+=select(-e[axis],e[axis],(i&1u)==0u);d[i]=dcBaseField(q);}
    return vec4f(vec3f(d[0]-d[1],d[2]-d[3],d[4]-d[5])/(2.*e),value);
  }
  let primitive=primitives[dmcCandidateIndex(dirty,dcArgmin)];
  ${sculptCutOffsetWords === undefined ? "" : `// A carved candidate's distance is the greater of its own and the cut
  // union's negation, so away from their crease its derivative is the greater
  // one's alone. The value pass held the union's distance at p, so which one
  // is greater is decided on the bits the value took. A cut that wins gives
  // its derivative from one page lookup, in place of one at every probe; an
  // uncut distance that wins is differenced alone.
  if(primitiveReceivesSculptCuts(primitive)){
    if(-sceneSculptDistanceValue>=value){return vec4f(-svoSculptCutDerivative(p,e).xyz,value);}
    for(var i=0u;i<6u;i+=1u){var q=p;let axis=i>>1u;q[axis]+=select(-e[axis],e[axis],(i&1u)==0u);d[i]=primitiveUncutDistance(primitive,q);}
    return vec4f(vec3f(d[0]-d[1],d[2]-d[3],d[4]-d[5])/(2.*e),value);
  }`}
  for(var i=0u;i<6u;i+=1u){var q=p;let axis=i>>1u;q[axis]+=select(-e[axis],e[axis],(i&1u)==0u);d[i]=primitiveDistance(primitive,q);}
  return vec4f(vec3f(d[0]-d[1],d[2]-d[3],d[4]-d[5])/(2.*e),value);
}
${svoDualMarchingCubesCachedFitWGSL}` : svoDualContouringFitWGSL}
` : ""}
fn primitiveFeatureRadius(primitive: ScenePrimitive) -> f32 {
  if (scenePrimitiveType(primitive) == ${SPARSE_SCENE_PRIMITIVE_TYPES.cup}u) { return primitive.extentIdentity.z; }
  if (scenePrimitiveType(primitive) != ${SPARSE_SCENE_PRIMITIVE_TYPES["smooth-union-cluster"]}u) { return 1e20; }
  return svoClusterFeatureRadius_m(primitive.extentIdentity.xyz,
    sceneClusterPacking(scenePrimitiveArenaSlot(primitive)));
}
/**
 * A noise-foliage record's distance magnitude is a conservative, globally
 * Lipschitz-scaled density residual. Its sign is the authored threshold exactly,
 * but its magnitude is not a physical surface distance and must not be expanded
 * by the planar cell-coverage law.
 */
fn primitiveUsesThresholdOccupancy(primitive: ScenePrimitive) -> bool {
  if (scenePrimitiveType(primitive) != ${SPARSE_SCENE_PRIMITIVE_TYPES["smooth-union-cluster"]}u) { return false; }
  return sceneClusterPacking(scenePrimitiveArenaSlot(primitive)).field == SVO_CLUSTER_FIELD_NOISE_FOLIAGE;
}
/**
 * Nearest solid this primitive puts anywhere in the cell, not just at its
 * centre. See \`SPARSE_SCENE_CONSERVATIVE_OFFSETS\` for why a field finer than
 * the cell needs its corners sampled and a plain convex shape does not.
 */
fn primitiveCellCoverageDistance(primitive: ScenePrimitive, world: vec3f, cell: vec3f, centre: f32) -> f32 {
  if (primitiveFeatureRadius(primitive) >= max(cell.x, max(cell.y, cell.z))) { return centre; }
  var nearest = centre;
  for (var corner = 0u; corner < 8u; corner += 1u) {
    let sign = vec3f(f32(corner & 1u), f32((corner >> 1u) & 1u), f32((corner >> 2u) & 1u)) * 2.0 - vec3f(1.0);
    nearest = min(nearest, primitiveDistance(primitive, world + 0.5 * sign * cell));
  }
  return nearest;
}
/**
 * This pass's own primitive tag as the render ABI's, or zero for a tag the ABI
 * does not name.
 *
 * Generated from the two tables rather than written out, because the two
 * numberings are genuinely different — this pass has no sphere and no
 * heightfield, so every code above 2 is shifted — and a hand-written mapping
 * would bake a normal from the wrong shape's law without failing anywhere.
 */
fn scenePrimitiveAbiKind(primitiveType: u32) -> u32 {
${(Object.entries(SPARSE_SCENE_PRIMITIVE_TYPES) as [keyof typeof SPARSE_SCENE_PRIMITIVE_TYPES, number][])
    .map(([name, code]) => `  if (primitiveType == ${code}u) { return ${SVO_PRIMITIVE_KIND_TABLE[name].code}u; } // ${name}`)
    .join("\n")}
  return 0u;
}
/**
 * The outward surface normal of one primitive at a point, in world space.
 *
 * The same arithmetic the *renderer* used to run per shaded pixel, moved here
 * and run once per voxel at init. It is the tail of \`svoEvaluatePrimitive\` with
 * the discarded distance deleted: the normal only, because for a marched kind —
 * the smooth-union clusters and field programs a canopy is made of — evaluating
 * the distance beside it is a whole field evaluation thrown away unread.
 *
 * A zero vector means the field has no gradient at this point (a lattice lobe's
 * exact centre, an ellipsoid's degenerate axis). \`packSceneIdentity\` turns that
 * into the absent sentinel so the primary can fall back to the voxel face
 * rather than shading from whatever direction a normalize of zero produced.
 */
fn primitiveSurfaceNormal(primitive: ScenePrimitive, world: vec3f) -> vec3f {
  ${sculptCutOffsetWords === undefined ? "" : `if(primitiveReceivesSculptCuts(primitive)){
    let cut=svoSculptCutSample(world);
    if(-cut.distance>primitiveUncutDistance(primitive,world)){return -cut.normal;}
  }`}
  let kind = scenePrimitiveAbiKind(scenePrimitiveType(primitive));
  if (kind == 0u) { return vec3f(0.0); }
  let record = scenePrimitiveAbiRecord(primitive, kind);
  var packing = svoInvalidClusterPacking();
  if (kind == SVO_KIND_SMOOTH_UNION_CLUSTER) { packing = sceneClusterPacking(scenePrimitiveArenaSlot(primitive)); }
  let local = svoPrimitiveLocalNormal(record, svoPrimitiveLocalPoint(record, world), packing);
  let magnitude = length(local.xyz);
  if (!(magnitude > 1e-8)) { return vec3f(0.0); }
  return svoQuaternionRotate(record.orientation, local.xyz / magnitude);
}
${contours ? svoCellContourFitWGSL(Boolean(renderTerrainLayout), Boolean(solidWorldLayout), sculptCutOffsetWords !== undefined) : ""}
fn linearIndex64(gid:vec3u,groups:vec3u)->u32{
  return gid.x+gid.y*groups.x*64u+gid.z*groups.x*groups.y*64u;
}
fn linearIndex256(gid:vec3u,groups:vec3u)->u32{
  return gid.x+gid.y*groups.x*256u+gid.z*groups.x*groups.y*256u;
}
/** The header every invalidation entry point publishes before it does anything else. */
fn storeRequestedRevision(){
  atomicStore(&maintenance[stateOffset()+2u],sceneRevision());
  atomicStore(&maintenance[stateOffset()+4u],primitiveCount());
  atomicStore(&maintenance[stateOffset()+5u],dirtyRegionCount());
}

/** Queue one leaf for repair. Shared so the two invalidation paths cannot diverge. */
fn markDirtyBrick(leafIndex:u32){
  let leafBase=controlLoad(16u)+leafIndex*4u;
  let nodeIndex=topologyLoad(leafBase);
  topologyAnd(nodeIndex*8u+7u,~OCCUPANCY_READY);
  topologyOr(nodeIndex*8u+7u,BRICK_DIRTY|BRICK_QUEUED);
  let dirtyIndex=atomicAdd(&maintenance[stateOffset()],1u);
  if(dirtyIndex>=dirtyBrickCapacity()){
    atomicOr(&maintenance[stateOffset()+1u],DIRTY_BRICK_OVERFLOW);
    return;
  }
  let record=dirtyBrickOffset()+dirtyIndex*4u;
  atomicStore(&maintenance[record],leafIndex);
  atomicStore(&maintenance[record+1u],0u);
  atomicStore(&maintenance[record+2u],0u);
  // Word 3 is the dirty journal's entry for this slot and outlives the revision.
}

/**
 * The unindexed invalidation: one thread per leaf, tested against every region.
 *
 * Retained beside the indexed one because it is the only sound answer when the
 * dirty regions cover more of the lattice than the tree has leaves, and because
 * a claim about complexity that cannot be measured against the thing it
 * replaced is not a measurement.
 */
@compute @workgroup_size(64)
fn invalidateDirtyBricks(@builtin(global_invocation_id) gid:vec3u,@builtin(num_workgroups) groups:vec3u){
  let leafIndex=linearIndex64(gid,groups);
  if(leafIndex>=controlLoad(1u)){return;}
  if(leafIndex==0u){storeRequestedRevision();}
  // A retired leaf slot keeps its place in the table and names no node.
  if(topologyLoad(controlLoad(16u)+leafIndex*4u)>=controlLoad(0u)){return;}
  let brickBounds=leafBounds(leafIndex);
  var affected=false;
  for(var regionIndex=0u;regionIndex<dirtyRegionCount();regionIndex+=1u){
    if(boundsOverlap(brickBounds,arenaBounds(dirtyRegionOffset()+regionIndex*8u))){affected=true;break;}
  }
  if(!affected){return;}
  markDirtyBrick(leafIndex);
}

/**
 * The indexed invalidation: one thread per dirty *brick cell*, descending to the
 * leaf that owns it.
 *
 * Cost tracks how much of the world changed, not how large the tree is nor how
 * many records moved. The claim word is what makes it a set: many finest cells
 * resolve to one coarse leaf, and overlapping regions name the same brick, so
 * the first thread to stamp the current revision onto a leaf owns it and the
 * rest fall away. Revisions are strictly increasing and nonzero, so a stamp from
 * an earlier one never reads as current.
 */
@compute @workgroup_size(64)
fn invalidateDirtyBricksFromRegions(@builtin(global_invocation_id) gid:vec3u,@builtin(num_workgroups) groups:vec3u){
  let cellIndex=linearIndex64(gid,groups);
  if(cellIndex==0u){storeRequestedRevision();}
  if(dirtyRegionCount()==0u||cellIndex>=indexWord(${SPARSE_SCENE_INDEX_HEADER.invalidationCellCount}u)){return;}
  let region=regionForCell(cellIndex);
  let span=vec3u(regionCellWord(region,3u),regionCellWord(region,4u),regionCellWord(region,5u));
  if(span.x==0u||span.y==0u||span.z==0u){return;}
  let local=cellIndex-regionCellWord(region,6u);
  let coordinate=vec3u(regionCellWord(region,0u),regionCellWord(region,1u),regionCellWord(region,2u))
    +vec3u(local%span.x,(local/span.x)%span.y,local/(span.x*span.y));
  let leafIndex=leafAtBrickCoordinate(coordinate);
  if(leafIndex==INVALID_INDEX||leafIndex>=controlLoad(1u)){return;}
  if(atomicExchange(&maintenance[leafClaimOffset()+leafIndex],sceneRevision())==sceneRevision()){return;}
  markDirtyBrick(leafIndex);
}

/**
 * Bound this frame's chunk of the dirty list, and size the three indirect
 * dispatches to it.
 *
 * The cursor is the whole of the per-frame budget: it lives in the state block,
 * which a *new* revision clears and a continuation frame does not, so a
 * publication walks its own dirty list across as many frames as the budget
 * needs. Completion is stored by the chunk that reaches the end and by no
 * other — a half-repaired publication is never observable as current.
 */
@compute @workgroup_size(1)
fn prepareMaintenanceDispatch(){
  let dirtyCount=dirtyBrickTotal();
  let cursor=min(atomicLoad(&maintenance[stateOffset()+CHUNK_CURSOR]),dirtyCount);
  var end=dirtyCount;
  if(brickBudget()!=0u){end=min(dirtyCount,cursor+brickBudget());}
  atomicStore(&maintenance[stateOffset()+CHUNK_BEGIN],cursor);
  atomicStore(&maintenance[stateOffset()+CHUNK_END],end);
  atomicStore(&maintenance[stateOffset()+CHUNK_CURSOR],end);
  let chunk=end-cursor;
  // The chunk passes are dispatched directly at the host's planned chunk size,
  // a strict upper bound on \`chunk\`; each thread stops at CHUNK_END.${bandedAllocatorReset}
  // Only invalidation has run at this point, so the mask can only be carrying
  // DIRTY_BRICK_OVERFLOW here; it is spelled the same way as the two later
  // stores so the completion rule has exactly one form in this shader.
  if(chunk==0u&&end>=dirtyCount&&(atomicLoad(&maintenance[stateOffset()+1u])&INCOMPLETE_OVERFLOW)==0u){
    atomicStore(&maintenance[stateOffset()+3u],sceneRevision());
  }
}

@compute @workgroup_size(256)
fn binDirtyBrickCandidates(@builtin(global_invocation_id) gid:vec3u,@builtin(num_workgroups) groups:vec3u){
  if(primitiveCount()==0u){return;}
  let index=linearIndex256(gid,groups);
  let dirtyIndex=chunkBegin()+index/primitiveCount();
  let primitiveIndex=index-(index/primitiveCount())*primitiveCount();
  if(dirtyIndex>=chunkEnd()){return;}
  let record=dirtyBrickOffset()+dirtyIndex*4u;
  let leafIndex=atomicLoad(&maintenance[record]);
  if(!boundsOverlap(leafBounds(leafIndex),arenaBounds(primitiveBoundsOffset()+primitiveIndex*8u))){return;}
  let localSlot=atomicAdd(&maintenance[record+1u],1u);
  atomicMax(&maintenance[stateOffset()+MAXIMUM_BRICK_CANDIDATES],localSlot+1u);
  if(localSlot<candidatesPerBrick()){
    atomicStore(&maintenance[candidateBase(dirtyIndex)+localSlot],primitiveIndex);
  }else{
    atomicStore(&maintenance[record+2u],1u);
    atomicOr(&maintenance[stateOffset()+1u],CANDIDATE_OVERFLOW);
  }
}

fn binCandidate(record:u32,dirtyIndex:u32,primitiveIndex:u32,brick:mat2x3f){
  if(!boundsOverlap(brick,arenaBounds(primitiveBoundsOffset()+primitiveIndex*8u))){return;}
  let localSlot=atomicAdd(&maintenance[record+1u],1u);
  atomicMax(&maintenance[stateOffset()+MAXIMUM_BRICK_CANDIDATES],localSlot+1u);
  if(localSlot<candidatesPerBrick()){
    atomicStore(&maintenance[candidateBase(dirtyIndex)+localSlot],primitiveIndex);
  }else{
    atomicStore(&maintenance[record+2u],1u);
    atomicOr(&maintenance[stateOffset()+1u],CANDIDATE_OVERFLOW);
  }
}

/**
 * The indexed binning: one workgroup per dirty brick, reading only the grid
 * cells that brick occupies.
 *
 * A finest leaf occupies one cell and a coarse one occupies a box of them, so
 * the same record can be found several times. Exactly one occurrence is
 * accepted: the one in the componentwise first cell the record and the brick
 * share, which is max(recordMinimum, brickMinimum) and is always inside their
 * intersection. The record's minimum comes from the CPU's own scatter rather
 * than from re-deriving it here, because that is the one place an f32 floor and
 * an f64 floor of a bound sitting on a lattice face could disagree — and the
 * disagreement would drop a record out of a brick's candidate list silently.
 *
 * The brick's own range is read a quarter of a finest brick inside its faces,
 * which is not a tolerance so much as a statement: a leaf is at least one brick
 * across and a cell is at least one brick across, so a quarter brick is
 * unambiguously interior on both counts.
 */
@compute @workgroup_size(64)
fn binDirtyBrickCandidatesIndexed(
  @builtin(workgroup_id) workgroup:vec3u,
  @builtin(num_workgroups) groups:vec3u,
  @builtin(local_invocation_index) lane:u32,
){
  if(primitiveCount()==0u){return;}
  let slot=workgroup.x+workgroup.y*groups.x+workgroup.z*groups.x*groups.y;
  let dirtyIndex=chunkBegin()+slot;
  if(dirtyIndex>=chunkEnd()){return;}
  let record=dirtyBrickOffset()+dirtyIndex*4u;
  let leafIndex=atomicLoad(&maintenance[record]);
  let brick=leafBounds(leafIndex);
  let globalCount=indexWord(${SPARSE_SCENE_INDEX_HEADER.globalRecordCount}u);
  for(var slotIndex=lane;slotIndex<globalCount;slotIndex+=64u){
    binCandidate(record,dirtyIndex,loadArenaWord(globalRecordsOffset()+slotIndex),brick);
  }
  let inset=0.25*params.cell.xyz*f32(controlLoad(11u));
  let low=gridCoordinate(brick[0]+inset);
  let high=max(gridCoordinate(brick[1]-inset),low);
  for(var z=low.z;z<=high.z;z+=1u){
    for(var y=low.y;y<=high.y;y+=1u){
      for(var x=low.x;x<=high.x;x+=1u){
        let coordinate=vec3u(x,y,z);
        let cell=gridCellIndex(coordinate);
        let first=loadArenaWord(gridOffsetsOffset()+cell);
        let last=loadArenaWord(gridOffsetsOffset()+cell+1u);
        for(var item=first+lane;item<last;item+=64u){
          let primitiveIndex=loadArenaWord(gridItemsOffset()+item);
          if(any(max(recordCellMinimum(primitiveIndex),low)!=coordinate)){continue;}
          binCandidate(record,dirtyIndex,primitiveIndex,brick);
        }
      }
    }
  }
}

// Geometry changes (including their reconstruction halo) take precedence over
// representation-only changes. The latter reuse the already voxelized source.
fn dirtyBrickIdentityOnly(leafIndex:u32,dirtyIndex:u32)->bool{
  if((maintenanceFlags()&${SPARSE_SCENE_MAINTENANCE_FLAGS.identityRegions}u)==0u){return false;}
  // With competing source owners, a new cut can change the centre election
  // even outside its geometric extent. Rebuild those bricks normally.
  if(atomicLoad(&maintenance[dirtyBrickOffset()+dirtyIndex*4u+1u])!=1u){return false;}
  let bounds=leafBounds(leafIndex);
  for(var i=0u;i<dirtyRegionCount();i+=1u){let at=dirtyRegionOffset()+i*8u;
    if(atomicLoad(&maintenance[at+3u])==0u&&boundsOverlap(bounds,arenaBounds(at))){return false;}
  }
  return true;
}
${dual && dualMarchingCubes ? "var<workgroup> dmcIdentityOnly:bool;var<workgroup> dmcIdentityOccupied:atomic<u32>;" : ""}
@compute @workgroup_size(${dual && dualMarchingCubes ? 64 : 256})
fn rebuildDirtyBrickPayload(@builtin(global_invocation_id) gid:vec3u,@builtin(num_workgroups) groups:vec3u){
  let index=${dual && dualMarchingCubes ? "gid.x+gid.y*groups.x*64u+gid.z*groups.x*groups.y*64u" : "linearIndex256(gid,groups)"};
  let brickSize = controlLoad(11u);
  let voxelsPerBrick = brickSize * brickSize * brickSize;
  let chunkSlot=index/voxelsPerBrick;
  let dirtyIndex=chunkBegin()+chunkSlot;
  ${dual && dualMarchingCubes ? "let fitActive=dirtyIndex<chunkEnd();" : "if(dirtyIndex>=chunkEnd()){return;}"}
  var localIndex=index-chunkSlot*voxelsPerBrick;
  let record=dirtyBrickOffset()+dirtyIndex*4u;
  let leafIndex=atomicLoad(&maintenance[record]);
  var local = vec3u(localIndex % brickSize, (localIndex / brickSize) % brickSize, localIndex / (brickSize * brickSize));
  ${dual && dualMarchingCubes ? `let tiled=brickSize>=4u&&(brickSize%4u)==0u;let tiles=max(brickSize/4u,1u);let tile=localIndex/64u;
  let tileBase=vec3u(tile%tiles,(tile/tiles)%tiles,tile/(tiles*tiles))*4u;
  let lane=index%64u;
  if(tiled){local=tileBase+vec3u(lane%4u,(lane/4u)%4u,lane/16u);localIndex=local.x+brickSize*local.y+brickSize*brickSize*local.z;}` : ""}
  let leafBase = controlLoad(16u) + leafIndex * 4u;
  let nodeIndex = topologyLoad(leafBase);
  let voxelOffset = topologyLoad(leafBase + 1u);
  let nodeBase = nodeIndex * 8u;
  let level = topologyLoad(nodeBase + 2u);
  let brick = decodeMorton(topologyLoad(nodeBase),topologyLoad(nodeBase + 1u),level);
  var scale = 1u;
  if (finestLevel() != 0xffffffffu && finestLevel() > level) { scale = 1u << (finestLevel() - level); }
  let worldCell = (brick * brickSize + local) * scale;
  let world = params.worldOrigin.xyz + (vec3f(worldCell) + 0.5 * f32(scale)) * params.cell.xyz;

  // Two accumulators, exactly as in \`sampleSparseScenePrimitiveCell\`: the
  // distance lane keeps the field's own value at the voxel centre because the
  // derived builder differentiates it for radiance normals, while coverage may
  // read a nearer sample elsewhere in the cell.
  let cellExtent = params.cell.xyz * f32(scale);
  ${dual && dualMarchingCubes ? `var identityOnly=false;
  if((maintenanceFlags()&4u)!=0u){
    if(lane==0u){dmcIdentityOnly=fitActive&&dirtyBrickIdentityOnly(leafIndex,dirtyIndex);atomicStore(&dmcIdentityOccupied,0u);}
    workgroupBarrier();identityOnly=dmcIdentityOnly;
  }` : "let staticSolid=sampleSolidWorld(world,cellExtent);let identityOnly=dirtyBrickIdentityOnly(leafIndex,dirtyIndex)&&staticSolid.fraction<=0.;"}
  ${dual && dualMarchingCubes ? `let fitCandidateCount=min(atomicLoad(&maintenance[record+1u]),candidatesPerBrick());
  dmcCandidatesCached=fitActive&&tiled&&fitCandidateCount<=64u;
  let tileWorld=params.worldOrigin.xyz+vec3f((brick*brickSize+tileBase)*scale)*params.cell.xyz;
  if(dmcCandidatesCached&&lane<fitCandidateCount){
    let candidate=atomicLoad(&maintenance[candidateBase(dirtyIndex)+lane]);dmcCandidateIndices[lane]=candidate;
    // The tile's 4^3 cells and a probe step past them, with a rounding margin.
    let step=max(cellExtent*.001,vec3f(1e-6));let margin=step+vec3f(1e-6*(length(tileWorld)+1.));
    dmcCandidateLower[lane]=dmcTileLowerBound(primitives[candidate],tileWorld-margin,tileWorld+4.*cellExtent+margin);
  }${solidWorldLayout || renderTerrainLayout ? `
  swTileLoad(tileWorld,cellExtent,lane,fitActive&&tiled);` : ""}${renderTerrainLayout ? `
  rtTileLoad(lane);
  rtFarLoad(tileWorld,cellExtent,lane,fitActive&&tiled);` : ""}
  workgroupBarrier();
  var far=0;${renderTerrainLayout ? `
  // Nothing but the ground can reach the tile: no primitive, and no page cell
  // in the block its stencils read.
  if(fitActive&&tiled&&fitCandidateCount==0u
    &&(rtEditPageCount()==0u||(swTileActive&&(atomicLoad(&swTileSolid)&3u)==0u))){far=rtFarTile(cellExtent);}${backdropDetail ? `
  // Nor the backdrop, which is no nearer than its footprint's edge.
  let farEdge=(RT_FAR_CELLS+1.0)*max(cellExtent.x,max(cellExtent.y,cellExtent.z))+4.25*min(params.cell.x,params.cell.z);
  if(any(tileWorld.xz-backdropFootprintMinimum()<vec2f(farEdge))
    ||any(backdropFootprintMaximum()-tileWorld.xz-4.0*cellExtent.xz<vec2f(farEdge))){far=0;}` : ""}` : ""}
  ${deferCentreNormals && (solidWorldLayout || renderTerrainLayout?.editPages) ? "swSkipCentreNormal=far==0;" : ""}
  let staticSolid=sampleSolidWorld(world,cellExtent);
  if((maintenanceFlags()&4u)!=0u){
    if(identityOnly&&staticSolid.fraction>0.){atomicOr(&dmcIdentityOccupied,1u);}
    workgroupBarrier();identityOnly=identityOnly&&atomicLoad(&dmcIdentityOccupied)==0u;
  }
  dmcCacheSamples(tileWorld,cellExtent,dirtyIndex,fitCandidateCount,lane,fitActive&&tiled&&far==0&&!identityOnly);
  if(!fitActive){return;}` : ""}
  let cellRadius = 0.5 * length(cellExtent);
  var bestDistance = 1e20;
  var bestCoverage = 1e20;
  var bestMaterial = 0u;
  // The winner's normal, evaluated once after the reduction rather than at every
  // improvement: a lead changes hands a few times in a crowded brick and a
  // marched kind's normal is the most expensive thing in this loop.
  var bestPrimitive = INVALID_INDEX;
  var bestNormal = vec3f(0.0);
  if(staticSolid.fraction>0.0){
    bestDistance=staticSolid.distance;
    bestCoverage=cellRadius*(1.0-2.0*staticSolid.fraction);
    bestMaterial=staticSolid.material;
    bestNormal=staticSolid.normal;
  }
  let candidateCount=min(atomicLoad(&maintenance[record+1u]),candidatesPerBrick());
  for(var slot=0u;slot<candidateCount;slot+=1u){
    let primitiveIndex=atomicLoad(&maintenance[candidateBase(dirtyIndex)+slot]);
    let primitive = primitives[primitiveIndex];
    let candidate = primitiveDistance(primitive, world);
    bestDistance = min(bestDistance, candidate);
    // Density foliage follows its authored rule literally: the voxel exists
    // when the density residual at its sample point is negative. Convert that
    // binary result to the endpoints of the shared planar coverage law. Using
    // the residual magnitude here would inflate the threshold set until its
    // ellipsoidal acceleration envelope looked solid.
    let coverage = select(
      primitiveCellCoverageDistance(primitive, world, cellExtent, candidate),
      select(cellRadius, -cellRadius, candidate < 0.0),
      primitiveUsesThresholdOccupancy(primitive));
    if (coverage < bestCoverage || (coverage == bestCoverage && bestPrimitive != INVALID_INDEX && primitiveIndex < bestPrimitive)) {
      bestCoverage = coverage;
      bestMaterial = bitcast<u32>(primitive.extentIdentity.w) & 0xffffu;
      bestPrimitive = primitiveIndex;
    }
  }
  let output = voxelOffset + localIndex;
  let materialOffset = sceneMaterialOffset() + output;
  ${sculptCutOffsetWords === undefined ? "" : `if(identityOnly){
    // Owner identity is not stored in the packed surface lane, so repeat only
    // the original centre/coverage election above. Keep its chosen baked PBR
    // palette, normal, distance, coverage and dual vertex completely intact.
    let previous=${readPayload("materialOffset")};let oldMaterial=previous&0xffffu;
    if(oldMaterial!=0u){
      let material=oldMaterial%${SVO_SCULPT_MATERIAL_OFFSET}u;
      ${writePayload("materialOffset", "(previous&0xffff0000u)|material")}
    }
    return;
  }`}
  // The normal is evaluated at the voxel *centre*, which is not where the
  // surface is: the centre is up to a cell radius off it. That is the same
  // half-cell the coverage fraction already carries and it is what the primary
  // used to spend a record fetch and a field evaluation per pixel to avoid — but
  // the error is in the sample position rather than in the law, so it varies
  // smoothly across the surface and reads as a slightly softened feature rather
  // than as the six-way quantisation the face normal produced.
  var primitiveFraction = clamp(0.5 - bestCoverage / (2.0 * cellRadius), 0.0, 1.0);
  // An occupied DMC cell always takes its fitted normal below. Empty cells
  // retain the centre evaluation, as do contours and the other fitting modes.
  if (bestPrimitive != INVALID_INDEX${deferCentreNormals ? " && primitiveFraction<=0.0" : ""}) {
    bestNormal = primitiveSurfaceNormal(primitives[bestPrimitive], world);
  }

${contours ? `  var contourCode=fitSceneContour(world,cellExtent,bestNormal,primitiveFraction,dirtyIndex,candidateCount);
  // Distinguish a proved-empty cell from an unsupported/full-cube contour.
  // Clear all occupancy consumers together, including identity and band masks.
  if(contourCode==255u){primitiveFraction=0.0;contourCode=0u;}` : ""}
${dual && dualMarchingCubes ? `
  // A tile clear of every surface takes the ground's sample at the cell's
  // centre: its sign is the whole of what a fit there says.
  let farLimit=min(cellExtent.x,min(cellExtent.y,cellExtent.z));
  var fitted=DmcFit(vec3f(.5),select(min(staticSolid.distance,-farLimit),max(staticSolid.distance,farLimit),far>0),
    select(vec3f(0,1,0),staticSolid.normal,dot(staticSolid.normal,staticSolid.normal)>0.));
  if(far==0){fitted=dmcFit(world-.5*cellExtent,cellExtent,dirtyIndex,candidateCount);}
  let dcAt=${dualOffsetWords}u+output*${DUAL_GRID_WORDS_PER_VOXEL}u;
  atomicStore(&maintenance[dcAt],packDualGridPoint(fitted.point));
  atomicStore(&maintenance[dcAt+1u],bitcast<u32>(fitted.value));
  ${backdropDetail ? `// A fitted interior no sample claimed is the backdrop's ground.
  if(fitted.value<0.&&primitiveFraction<=0.){bestMaterial=backdropTerrainMaterial();}` : ""}
  ${pageSolids ? `// The smoothed page field fills concave corners with cells no voxel claims.
  if(fitted.value<0.&&primitiveFraction<=0.){let near=swNearestMaterial(world);if(near!=0u){bestMaterial=near;}}` : ""}
  ${renderTerrainLayout ? `// So does an edit's field where it meets the ground. Only an edit page can answer.
  if(fitted.value<0.&&primitiveFraction<=0.&&rtEditPageCount()!=0u){let near=swNearestMaterial(world);if(near!=0u){bestMaterial=near;}}` : ""}
  if(fitted.value<0.){primitiveFraction=max(primitiveFraction,1.0/255.0);}
  if(primitiveFraction>0.){bestNormal=fitted.normal;}
  ${solidBoundaryBaseWords === undefined ? "" : `let boundaryNormal=swBoundarySample(world-.5*cellExtent+fitted.point*cellExtent);
  let hasBoundaryNormal=boundaryNormal.w<1e19&&dot(boundaryNormal.xyz,boundaryNormal.xyz)>1e-12;
  if(primitiveFraction>0.&&bestPrimitive==INVALID_INDEX&&hasBoundaryNormal){bestNormal=normalize(boundaryNormal.xyz);}`}

  ${pageSolids ? `// A page surface shades from the wide normal. Only the cells a dual edge can
  // cross need one: off the field's interior plateau and within two cells.
  let fittedWorld=world-.5*cellExtent+fitted.point*cellExtent;
  ${solidSurface ? `// Where an authored solid's voxels still stand, the surface and its normal
  // are that solid's own. The fitted point of a leaf inside a wall lies on the
  // field's crease, where the fit's gradient is no face's.
  let authoredLeaf=primitiveFraction>0.&&bestPrimitive==INVALID_INDEX&&swAuthoredDeparture(fittedWorld)<=0.;
  if(authoredLeaf){let own=swAuthoredNormal(fittedWorld);if(dot(own,own)>0.){bestNormal=own;}}` : ""}
  if(primitiveFraction>0.&&bestPrimitive==INVALID_INDEX&&abs(fitted.value)<.99*swSmoothFieldLimit()
    &&fitted.value>-2.*max(cellExtent.x,max(cellExtent.y,cellExtent.z))${solidBoundaryBaseWords === undefined ? "" : "&&!hasBoundaryNormal"}${solidSurface ? "&&!authoredLeaf" : ""}){
    let wide=swSmoothNormal(fittedWorld);
    // Between two solids a cell or two apart the blur has no direction.
    if(dot(wide,fitted.normal)>0.){bestNormal=wide;}
  }` : ""}
` : dual ? `  let fitted=dcFit(world-.5*cellExtent,cellExtent,dirtyIndex,candidateCount);
  let dcAt=${dualOffsetWords}u+output*${DUAL_GRID_WORDS_PER_VOXEL}u;
  atomicStore(&maintenance[dcAt],packDualGridPoint(fitted.point));
  atomicStore(&maintenance[dcAt+1u],fitted.signs|(svoGBufferPackNormalOct8(fitted.normal)<<8u)|(fitted.sharp<<24u));
  if(fitted.signs!=0u&&fitted.signs!=255u){primitiveFraction=max(primitiveFraction,1.0/255.0);bestNormal=fitted.normal;}` : ""}
  // Shading samples the imported UV/PBR palette and source normals at the
  // reconstructed surface; geometry remains the independent distance field.
  if(bestPrimitive!=INVALID_INDEX){
    let primitive=primitives[bestPrimitive];
    if(scenePrimitiveType(primitive)==${SPARSE_SCENE_PRIMITIVE_TYPES["field-program"]}u){
      let surfacePoint=${dual ? "world-.5*cellExtent+fitted.point*cellExtent" : "world"};
      let local=inverseRotate(surfacePoint-primitive.centerType.xyz,primitive.rotation);
      let sampled=sceneFieldProgramBlockSurface(scenePrimitiveArenaSlot(primitive),local);
      if(sampled.material!=0u){
        bestMaterial=sampled.material;
        bestNormal=inverseRotate(sampled.normal,vec4f(-primitive.rotation.xyz,primitive.rotation.w));
      }
      ${sculptCutOffsetWords === undefined ? "" : `// Deep interiors can have no stored surface palette/normal. The cut's
      // normal still wins there; material falls back to the source owner.
      let cut=svoSculptCutSample(surfacePoint);
      if(primitiveReceivesSculptCuts(primitive)&&-cut.distance>=primitiveUncutDistance(primitive,surfacePoint)){
        bestNormal=-cut.normal;
        if(primitiveHasSculptedNativeSurface(primitive)){bestMaterial+=${SVO_SCULPT_MATERIAL_OFFSET}u;}
      }`}
    }
  }
  // The scene lane is exclusively owned by this transaction. Fluid and
  // velocity live in disjoint payload lanes, so every material ID—including
  // terrain and rigid-body IDs below the scenery range—can update atomically.
  ${terrainMaterial ? `if(bestMaterial==${VOXEL_MATERIAL_IDS.terrain}u&&bestPrimitive==INVALID_INDEX){
    bestMaterial=terrainSurfaceMaterial(${dual ? "world-.5*cellExtent+fitted.point*cellExtent" : "world"},bestNormal);
  }` : ""}
${sceneGeometryStore}
${occupancyStore}
  ${writePayload("materialOffset",
    "select(NO_MATERIAL_OWNER,packSceneIdentity(bestMaterial,bestNormal),primitiveFraction>0.0)")}
}

@compute @workgroup_size(64)
fn finalizeDirtyBricks(@builtin(global_invocation_id) gid:vec3u,@builtin(num_workgroups) groups:vec3u){
  let chunkSlot=linearIndex64(gid,groups);
  let dirtyIndex=chunkBegin()+chunkSlot;
  let dirtyCount=dirtyBrickTotal();
  // The revision completes with its *last* chunk. Under a per-frame budget the
  // earlier chunks have repaired real bricks and published nothing, which is
  // the contract: a partially repaired publication reports the previous
  // generation, never a current one with holes in it.
  let lastChunk=chunkEnd()>=dirtyCount;
  if(chunkSlot==0u&&dirtyCount==0u&&lastChunk&&(atomicLoad(&maintenance[stateOffset()+1u])&INCOMPLETE_OVERFLOW)==0u){
    atomicStore(&maintenance[stateOffset()+3u],sceneRevision());
  }
  if(dirtyIndex>=chunkEnd()){return;}
  let record=dirtyBrickOffset()+dirtyIndex*4u;
  let leafIndex=atomicLoad(&maintenance[record]);
  let leafBase=controlLoad(16u)+leafIndex*4u;
  let nodeIndex=topologyLoad(leafBase);
  let lifecycle=topologyLoad(nodeIndex*8u+7u);
  if((lifecycle&BRICK_RELOCATING)!=0u){
    atomicOr(&maintenance[stateOffset()+1u],TOPOLOGY_INCOMPLETE);
    return;
  }
  var packed=0u;
  // The conservative slab, fitted from the same cells and the same solidity
  // predicate this loop already applies. See lib/svo-brick-contour.ts; the
  // moments below are the only new work in the loop, and the second sweep is
  // over a register mask rather than the payload.
  var contour=0u;
  if(controlLoad(11u)==8u){
    let voxelOffset=topologyLoad(leafBase+1u);
    var macroMask=0u;
    var minimum=vec3u(7u);
    var maximum=vec3u(0u);
    var occupied=false;
    var solid:array<u32,16>;
    for(var word=0u;word<16u;word+=1u){solid[word]=0u;}
    var count=0.0;var sum=vec3f(0.0);var square=vec3f(0.0);var mixed=vec3f(0.0);
    for(var localIndex=0u;localIndex<512u;localIndex+=1u){
      let sceneMaterial=${sceneOccupied};
      let fluidMaterial=${fluidMaterial};
      if(sceneMaterial==0u&&fluidMaterial==0u){continue;}
      let local=vec3u(localIndex&7u,(localIndex>>3u)&7u,localIndex>>6u);
      minimum=min(minimum,local);maximum=max(maximum,local);
      let macroCoordinate=local>>vec3u(2u);
      macroMask|=1u<<(macroCoordinate.x|(macroCoordinate.y<<1u)|(macroCoordinate.z<<2u));
      occupied=true;
      solid[localIndex>>5u]|=1u<<(localIndex&31u);
      let centre=vec3f(local)+vec3f(0.5);
      count+=1.0;sum+=centre;square+=centre*centre;
      mixed+=vec3f(centre.x*centre.y,centre.x*centre.z,centre.y*centre.z);
    }
    packed=OCCUPANCY_READY|macroMask;
    if(occupied){
      packed|=OCCUPANCY_OCCUPIED;
      packed|=(minimum.x<<8u)|(minimum.y<<11u)|(minimum.z<<14u);
      packed|=(maximum.x<<17u)|(maximum.y<<20u)|(maximum.z<<23u);
      contour=svoBrickContourFit(&solid,count,sum,square,mixed,maximum-minimum);
    }
  }
  // Occupancy and payload become current together. ACTIVE is retained while
  // DIRTY/QUEUED are cleared only after the complete rebuild.
  //
  // An over-subscribed brick is summarized here like any other. Its voxels were
  // rebuilt from the first candidatesPerBrick() primitives, so the occupancy
  // word describes what the brick now holds; withholding it left the payload
  // current and the summary stale, which is a worse state than either.
  topologyStore(nodeIndex*8u+7u,packed|(lifecycle&BRICK_ACTIVE));
  // The contour rides in the 24 spare bits of the child-mask word, which is the
  // record the in-brick DDA already loads. A terminal node's child mask is zero
  // and every reader of that word in the tree masks it to eight bits, so the
  // read-modify-write here preserves the only thing anyone else reads. Written
  // in the same invocation that publishes occupancy, so the slab and the payload
  // it describes always become current together.
  topologyStore(nodeIndex*8u+${SVO_BRICK_CONTOUR.nodeWord}u,
    (topologyLoad(nodeIndex*8u+${SVO_BRICK_CONTOUR.nodeWord}u)&0xffu)
    |(contour<<${SVO_BRICK_CONTOUR.shift}u));
  // The leaf is current again: append it to the dirty journal, which every
  // consumer of repaired bricks reads with its own cursor.
  let journalIndex=atomicAdd(&maintenance[stateOffset()+${SPARSE_SCENE_MAINTENANCE_STATE_WORDS.journalWriteCursor}u],1u);
  atomicStore(&maintenance[dirtyBrickOffset()+(journalIndex%max(dirtyBrickCapacity(),1u))*4u+${SPARSE_SCENE_DIRTY_JOURNAL_RECORD_WORD}u],leafIndex);
  if(chunkSlot==0u&&lastChunk&&(atomicLoad(&maintenance[stateOffset()+1u])&INCOMPLETE_OVERFLOW)==0u){
    atomicStore(&maintenance[stateOffset()+3u],sceneRevision());
  }
}
`;
}

function bandedLeafEncoderWGSL(): string {
  return /* wgsl */ `
/**
 * The banded leaf encoder, one workgroup a leaf.
 *
 * \`lib/svo-banded-leaf-payload.ts\` is the executable spec this mirrors, and
 * \`encodeBandedLeaf\` is the function to read alongside it: same occupancy
 * predicate, same band, same stencil dilation, same index-width ladder, same
 * prefix-popcount addressing.
 *
 * Two structural choices worth stating, because both were the alternative's
 * failure mode rather than a preference.
 *
 * **One workgroup owns a whole leaf.** \`rebuildDirtyBrickPayload\` runs 512 voxels
 * across two workgroups, and no part of this encoding is expressible that way: the
 * band's stencil dilation, the leaf palette, the index ranks and the record ranks
 * are all whole-leaf reductions. Owning the leaf also removes
 * every atomic from the mask writes — 32 voxels share a mask word and all 32 are
 * lanes of this workgroup, so the word is assembled in workgroup storage and
 * stored once.
 *
 * **It reads the dense lanes back rather than re-voxelising.** The distance and
 * fraction it stores are then bit-identical to what the dense lane holds, which is
 * what makes the cross-decode a proof rather than a comparison of two
 * quantisations. It also means the band predicate is computed from the *stored*
 * fraction, so the encoder and every reader agree about which voxels are band —
 * a voxel whose true coverage is 0.999 stores 255/255, reads back as 1.0, and is
 * correctly not a band voxel on both sides. Re-voxelising here would have had to
 * reproduce that rounding to stay consistent.
 *
 * The cost of reading them back is that this pass cannot run in the product shape,
 * where the dense lanes are gone. Fusing it into \`rebuildDirtyBrickPayload\` — same
 * arithmetic, staged in the workgroup storage this pass already declares — is the
 * remaining writer work and adds no new algorithm.
 */
const BANDED_ENCODE_VOXELS:u32=512u;
const BANDED_ENCODE_MASK_WORDS:u32=16u;
const BANDED_PALETTE_LIMIT:u32=256u;
const BANDED_RECORD_OVERFLOW:u32=1u;
const BANDED_BLOB_OVERFLOW:u32=2u;
const BANDED_PALETTE_OVERFLOW:u32=4u;

var<workgroup> ldsOcc:array<atomic<u32>,16>;
var<workgroup> ldsBand:array<atomic<u32>,16>;
var<workgroup> ldsRec:array<atomic<u32>,16>;
/** The dense geometry word per voxel, so the record write needs no second load. */
var<workgroup> ldsGeometry:array<u32,512>;
/**
 * The packed identity per voxel on the way in; on the way out its low half is the
 * leaf-palette *entry* and its high half is still the baked normal, which is what
 * lets the parallel normal store read it. Overwritten in place by the serial
 * palette pass, which consumes index \`i\` before it writes index \`i\` and never
 * reads an index it has already written.
 */
var<workgroup> ldsIdentity:array<u32,512>;
/** Leaf material palette, one \`u16\` an entry, packed two to a word only on store. */
var<workgroup> ldsPalette:array<u32,256>;
var<workgroup> ldsIndex:array<u32,128>;
/** paletteCount, occupied, indexBits, recordCount, recordBase, blobBase, indexWords, abort. */
var<workgroup> ldsMeta:array<u32,8>;

fn bandedAllocRecordCursor()->u32{return params.banded.w;}
fn bandedAllocBlobCursor()->u32{return params.banded.w+1u;}
fn bandedAllocFlags()->u32{return params.banded.w+2u;}
fn bandedAllocLeafCount()->u32{return params.banded.w+3u;}
fn bandedRecordCapacity()->u32{return params.bandedCapacities.x;}
fn bandedBlobWordCapacity()->u32{return params.bandedCapacities.y;}

fn ldsOccBit(i:u32)->bool{return (atomicLoad(&ldsOcc[i>>5u])&(1u<<(i&31u)))!=0u;}
fn ldsBandBit(i:u32)->bool{return (atomicLoad(&ldsBand[i>>5u])&(1u<<(i&31u)))!=0u;}
fn ldsRecBit(i:u32)->bool{return (atomicLoad(&ldsRec[i>>5u])&(1u<<(i&31u)))!=0u;}

/** The narrowest index width that addresses \`entries\` leaf-palette slots. */
fn bandedIndexBitsFor(entries:u32)->u32{
  if(entries<=1u){return 0u;}
  if(entries<=2u){return 1u;}
  if(entries<=4u){return 2u;}
  if(entries<=16u){return 4u;}
  return 8u;
}

/** Set bits of this leaf's record mask before \`local\`, from workgroup storage. */
fn ldsRecordRank(local:u32)->u32{
  var count=0u;
  let word=local>>5u;
  for(var i=0u;i<word;i+=1u){count+=countOneBits(atomicLoad(&ldsRec[i]));}
  return count+countOneBits(atomicLoad(&ldsRec[word])&((1u<<(local&31u))-1u));
}

@compute @workgroup_size(256)
fn encodeBandedLeaves(
  @builtin(workgroup_id) workgroup:vec3u,
  @builtin(num_workgroups) groups:vec3u,
  @builtin(local_invocation_index) lane:u32,
){
  let slot=workgroup.x+workgroup.y*groups.x+workgroup.z*groups.x*groups.y;
  let dirtyIndex=chunkBegin()+slot;
  // A flag rather than an early return, and every barrier below sits at the top
  // level of this function. The bounds *are* uniform across the workgroup — they
  // are the same two atomics for every lane — but WGSL's uniformity analysis
  // cannot prove that of a storage load, so a \`return\` here makes every later
  // \`workgroupBarrier\` non-uniform control flow and the module will not compile.
  let encoding=dirtyIndex<chunkEnd()&&controlLoad(11u)==8u;
  let record=dirtyBrickOffset()+dirtyIndex*4u;
  let leafIndex=select(0u,atomicLoad(&maintenance[record]),encoding);
  let leafBase=controlLoad(16u)+leafIndex*4u;
  let nodeIndex=topologyLoad(leafBase);
  let voxelOffset=topologyLoad(leafBase+1u);
  let leafSlot=voxelOffset/BANDED_ENCODE_VOXELS;
  let level=topologyLoad(nodeIndex*8u+2u);
  var scale=1u;
  if(finestLevel()!=0xffffffffu&&finestLevel()>level){scale=1u<<(finestLevel()-level);}
  let cellRadius=0.5*length(params.cell.xyz*f32(scale));

  if(lane<BANDED_ENCODE_MASK_WORDS){
    atomicStore(&ldsOcc[lane],0u);atomicStore(&ldsBand[lane],0u);atomicStore(&ldsRec[lane],0u);
  }
  if(lane<128u){ldsIndex[lane]=0u;}
  if(lane<8u){ldsMeta[lane]=0u;}
  workgroupBarrier();

  // Stage the leaf. Occupancy and band come from the *stored* fraction, so the
  // predicate this encoder uses is the one every reader will see.
  for(var half=0u;half<2u;half+=1u){
    if(!encoding){break;}
    let local=lane+half*256u;
    let voxel=voxelOffset+local;
    let word=atomicLoad(&payload[sceneGeometryWord(sceneGeometryOffset(),voxel)]);
    ldsGeometry[local]=word;
    ldsIdentity[local]=atomicLoad(&payload[sceneMaterialOffset()+voxel]);
    let fraction=sceneFractionOf(word,voxel);
    if(fraction>0.0){atomicOr(&ldsOcc[local>>5u],1u<<(local&31u));}
    if(fraction>0.0&&fraction<1.0){atomicOr(&ldsBand[local>>5u],1u<<(local&31u));}
  }
  workgroupBarrier();

  // The record set is the band dilated by the stencil \`safeNormal\` reads, with the
  // neighbours clamped inside the leaf exactly as it clamps them. At a face the
  // clamp folds the outward neighbour onto the voxel itself, which is the same set
  // \`encodeBandedLeaf\` marks.
  for(var half=0u;half<2u;half+=1u){
    if(!encoding){break;}
    let local=lane+half*256u;
    if(!ldsBandBit(local)){continue;}
    let x=local&7u;let y=(local>>3u)&7u;let z=local>>6u;
    atomicOr(&ldsRec[local>>5u],1u<<(local&31u));
    let lo=max(vec3u(x,y,z),vec3u(1u))-1u;
    let hi=min(vec3u(x,y,z)+1u,vec3u(7u));
    let neighbours=array<u32,6>(
      lo.x+y*8u+z*64u, hi.x+y*8u+z*64u,
      x+lo.y*8u+z*64u, x+hi.y*8u+z*64u,
      x+y*8u+lo.z*64u, x+y*8u+hi.z*64u);
    for(var n=0u;n<6u;n+=1u){
      let at=neighbours[n];
      atomicOr(&ldsRec[at>>5u],1u<<(at&31u));
    }
  }
  workgroupBarrier();

  // The leaf material palette, the index entries, the normal lane and the
  // allocation. Serial in one lane because interning is inherently sequential and
  // a leaf holds 1.026 *materials* on average: the loop is ~400 comparisons on the
  // hero, against a per-voxel primitive reduction that has already run.
  //
  // Interning the *material half alone* is what keeps it that cheap. The high half
  // of the identity word is a per-voxel baked normal now, and interning the whole
  // word would intern the normal alphabet — 29.05 entries a leaf on the hero, so
  // ~11 500 comparisons here and an 8-bit index on half the leaves. The normal
  // never reaches this loop at all: it is written by every lane in parallel below,
  // straight out of \`ldsIdentity\`'s preserved high half.
  if(lane==0u&&encoding){
    var paletteCount=0u;
    var occupied=0u;
    var recordCount=0u;
    var flags=0u;
    for(var i=0u;i<BANDED_ENCODE_VOXELS;i+=1u){
      if(ldsRecBit(i)){recordCount+=1u;}
      if(!ldsOccBit(i)){continue;}
      occupied+=1u;
      let word=ldsIdentity[i];
      let material=word&0xffffu;
      var entry=BANDED_PALETTE_LIMIT;
      for(var p=0u;p<paletteCount;p+=1u){
        if(ldsPalette[p]==material){entry=p;break;}
      }
      if(entry==BANDED_PALETTE_LIMIT){
        if(paletteCount<BANDED_PALETTE_LIMIT){
          ldsPalette[paletteCount]=material;entry=paletteCount;paletteCount+=1u;
        }else{
          // A leaf past 256 materials is the dense escape the encoder models, and
          // there is no dense lane to escape to here. Flagged, never silent: the
          // provenance probe throws on a non-zero flag word rather than reporting
          // an arena that is quietly wrong. The hero garden's widest leaf holds 28.
          entry=BANDED_PALETTE_LIMIT-1u;flags|=BANDED_PALETTE_OVERFLOW;
        }
      }
      // The palette entry replaces the material half and leaves the normal half
      // untouched, so the parallel normal store below still has it.
      ldsIdentity[i]=(word&0xffff0000u)|entry;
    }
    let indexBits=bandedIndexBitsFor(paletteCount);
    let indexWords=(occupied*indexBits+31u)/32u;
    // The blob is [normals][palette][index]. Normals are a fixed 256 words — one
    // \`u16\` a voxel, air included — so both of the other two have a derivable
    // start and the header needs no offset word for either.
    let paletteWords=(paletteCount+1u)/2u;
    let blobWords=BANDED_NORMAL_WORDS+paletteWords+indexWords;
    var recordBase=atomicAdd(&payload[bandedAllocRecordCursor()],recordCount);
    var blobBase=atomicAdd(&payload[bandedAllocBlobCursor()],blobWords);
    var abort=0u;
    if(recordBase+recordCount>bandedRecordCapacity()){
      flags|=BANDED_RECORD_OVERFLOW;abort=1u;recordBase=0u;
    }
    if(blobBase+blobWords+BANDED_ALLOCATOR_WORDS>bandedBlobWordCapacity()){
      flags|=BANDED_BLOB_OVERFLOW;abort=1u;blobBase=0u;
    }
    if(flags!=0u){atomicOr(&payload[bandedAllocFlags()],flags);}
    atomicAdd(&payload[bandedAllocLeafCount()],1u);
    ldsMeta[0]=paletteCount;ldsMeta[1]=occupied;ldsMeta[2]=indexBits;ldsMeta[3]=recordCount;
    ldsMeta[4]=recordBase;ldsMeta[5]=blobBase;ldsMeta[6]=indexWords;ldsMeta[7]=abort;
  }
  workgroupBarrier();
  // The allocation may have been refused. Folded into \`encoding\` rather than
  // returned, for the same uniformity reason, and the flag word already carries
  // *why* so the probe can throw on it.
  let live=encoding&&ldsMeta[7]==0u;
  let paletteCount=ldsMeta[0];
  let indexBits=ldsMeta[2];
  let recordBase=ldsMeta[4];
  let blobBase=ldsMeta[5];
  let paletteWords=(paletteCount+1u)/2u;

  // The material index, packed in the same order the reader unpacks: rank by
  // occupancy prefix popcount, entry at \`rank * bits\`. Serial for the same reason
  // the ranks are.
  if(lane==0u&&live&&indexBits>0u){
    var rank=0u;
    for(var i=0u;i<BANDED_ENCODE_VOXELS;i+=1u){
      if(!ldsOccBit(i)){continue;}
      let bit=rank*indexBits;
      ldsIndex[bit>>5u]|=(ldsIdentity[i]&0xffffu)<<(bit&31u);
      rank+=1u;
    }
  }
  workgroupBarrier();

  // Every store below is exclusive to this workgroup: the masks are this leaf's
  // own 16 words, the header its own 4, and the blob and record ranges came from
  // an atomic bump nobody else holds.
  if(lane<BANDED_ENCODE_MASK_WORDS&&live){
    let maskWord=leafSlot*BANDED_ENCODE_MASK_WORDS+lane;
    atomicStore(&payload[params.banded.x+maskWord],atomicLoad(&ldsOcc[lane]));
    atomicStore(&payload[params.banded.y+maskWord],atomicLoad(&ldsRec[lane]));
  }
  if(lane==0u&&live){
    let header=params.banded.z+leafSlot*BANDED_HEADER_WORDS;
    atomicStore(&payload[header],recordBase);
    atomicStore(&payload[header+1u],blobBase);
    atomicStore(&payload[header+2u],
      (ldsMeta[3]&0xffffu)|((paletteCount&0xffu)<<16u)|((indexBits&0xffu)<<24u));
    atomicStore(&payload[header+3u],scale);
  }
  let blob=params.banded.w+BANDED_ALLOCATOR_WORDS+blobBase;
  // The normal lane, first in the blob: one \`u16\` a voxel, two to a word, so 256
  // words that 256 lanes store in one step with no rank and no reduction. Air
  // voxels get whatever the producer wrote; \`bandedOccupied\` gates every reader.
  if(live){
    atomicStore(&payload[blob+lane],(ldsIdentity[lane*2u]>>16u)|(ldsIdentity[lane*2u+1u]&0xffff0000u));
  }
  let palette=blob+BANDED_NORMAL_WORDS;
  // Two \`u16\` materials to a word. The odd tail's high half is zero rather than
  // whatever \`ldsPalette\` held, so an arena read back off the device is
  // deterministic in every byte it publishes.
  if(live&&lane<paletteWords){
    let high=select(0u,ldsPalette[lane*2u+1u],lane*2u+1u<paletteCount);
    atomicStore(&payload[palette+lane],ldsPalette[lane*2u]|(high<<16u));
  }
  if(live&&lane<ldsMeta[6]){atomicStore(&payload[palette+paletteWords+lane],ldsIndex[lane]);}
  for(var half=0u;half<2u;half+=1u){
    if(!live){break;}
    let local=lane+half*256u;
    if(!ldsRecBit(local)){continue;}
    let word=ldsGeometry[local];
    let voxel=voxelOffset+local;
    atomicStore(&payload[sceneGeometryWord(params.bandedCapacities.w,recordBase+ldsRecordRank(local))],
      word); // Preserve the contour attachment as well as distance and coverage.
  }
}
`;
}

/** The `full` expansion. Byte-identical to the pre-profile shader. */
export const sparseSceneProxyVoxelizationShader = sparseSceneProxyVoxelizationShaderFor("full");

function nonNegativeInteger(value: number, name: string): number {
  if (!Number.isSafeInteger(value) || value < 0) throw new RangeError(`${name} must be a non-negative integer`);
  return value;
}

function positiveInteger(value: number, name: string): number {
  if (!Number.isSafeInteger(value) || value <= 0) throw new RangeError(`${name} must be a positive integer`);
  return value;
}

function checkedArenaWords(value: number, name: string): number {
  if (!Number.isSafeInteger(value) || value < 0 || value * 4 > 0xffffffff) throw new RangeError(`${name} exceeds WebGPU buffer limits`);
  return value;
}

function validateBounds(bounds: SparseSceneAxisAlignedBounds, name: string): void {
  finiteVector(bounds.minimum, `${name} minimum`);
  finiteVector(bounds.maximum, `${name} maximum`);
  if (bounds.minimum.some((value, axis) => value > bounds.maximum[axis])) throw new RangeError(`${name} bounds must be ordered`);
}

function packBounds(bounds: readonly SparseSceneAxisAlignedBounds[]): Uint32Array<ArrayBuffer> {
  const words = new Uint32Array(new ArrayBuffer(bounds.length * 8 * 4));
  const floats = new Float32Array(words.buffer);
  bounds.forEach((bound, index) => {
    validateBounds(bound, `Bounds ${index}`);
    floats.set(bound.minimum, index * 8);
    floats.set(bound.maximum, index * 8 + 4);
    words[index * 8 + 3] = bound.identityOnly ? 1 : 0;
  });
  return words;
}

export interface SparseSceneMaintenanceBinding {
  buffer: GPUBuffer;
  stateOffsetBytes: number;
  dirtyBrickOffsetBytes: number;
  dirtyBrickCapacity: number;
  /**
   * The dirty journal: a ring of every leaf the voxelizer has finalized, in
   * `buffer`. The write cursor at `cursorOffsetBytes` counts appends modulo
   * 2^32 and is never reset; entry `k` is the word at `recordOffsetBytes +
   * (k % capacity) * recordStrideWords * 4`. A consumer keeps its own cursor,
   * takes `[cursor, write)` whenever it likes, and must treat `write - cursor >
   * capacity` (or a wrapped write cursor) as having been lapped.
   */
  journal?: { cursorOffsetBytes: number; recordOffsetBytes: number; recordStrideWords: number; capacity: number };
  /**
   * Maintenance frames the voxelizer has encoded. A consumer that compares it
   * with the value it last saw knows, on the host and in the same frame, that
   * the journal may have grown — without a readback.
   */
  readonly activity?: number;
  surfaceVertexOffsetBytes?: number;
  surfaceVertexKind?: "dual-contouring" | "dual-marching-cubes";
  solidBoundary?: { offsetBytes: number; origin_m: SparseSceneVector3; cellSize_m: SparseSceneVector3 };
  renderTerrain?: { offsetBytes: number; editPagesOffsetBytes: number };
}

/** Maintenance stages, in encode order, as timestamped by {@link SparseSceneMaintenanceTimestamps}. */
export const SPARSE_SCENE_MAINTENANCE_STAGES = Object.freeze([
  "invalidate", "prepare", "bin", "rebuild", "band", "finalize",
] as const);

/**
 * Two queries per stage, so a benchmark can price invalidation and binning
 * separately against a record count. A claim that maintenance became sub-linear
 * is a claim about these two numbers and nothing else.
 */
export interface SparseSceneMaintenanceTimestamps {
  querySet: GPUQuerySet;
  /** First of `2 * SPARSE_SCENE_MAINTENANCE_STAGES.length` consecutive query indices. */
  baseIndex: number;
}

/**
 * Pages reserved for a scene drawn from SolidWorld pages.
 *
 * The image is allocated once and never grows, so it is sized here to what an
 * edit session can need rather than to what the scene starts with: every page
 * the declared brick domain touches, up to the display budget
 * (`WEBGPU_SOLID_WORLD_DISPLAY_BUDGET_BYTES`). The record index is where this
 * class is told that domain, so a page image without one cannot be sized.
 */
function solidWorldDisplayPageCapacity(options: SparseSceneProxyVoxelizerOptions,
  worldOrigin: SparseSceneVector3, builtPageCount: number): number {
  const lattice = options.solidWorldLattice, index = options.recordIndex;
  if (!lattice) throw new RangeError("A SolidWorld GPU image needs its physical lattice");
  if (!index) {
    throw new RangeError("A SolidWorld display image is sized to the editable domain, "
      + "which the record index declares; this voxelizer was given none");
  }
  const maximum = [0, 1, 2].map((axis) =>
    worldOrigin[axis]! + index.dimensions[axis]! * index.cellExtent_m[axis]!) as [number, number, number];
  return planWebgpuSolidWorldDisplayPageCapacity({
    builtPageCount,
    domainPageCount: webgpuSolidWorldDomainPageCount(lattice, worldOrigin, maximum),
    includesMaterial: true,
  });
}

/**
 * Pages reserved for a terrain scene's authored edits.
 *
 * The ground is drawn from the heightfield, so the image holds only pages an
 * edit shaped or repainted. It is sized once, to every page of the declared
 * brick domain up to the display budget, less whatever of that budget the
 * arena's storage binding cannot hold; an edit past it is refused at preflight.
 */
function terrainEditPageBudget(options: SparseSceneProxyVoxelizerOptions,
  worldOrigin: SparseSceneVector3, builtPageCount: number, availableBytes: number):
  { readonly pageCapacity: number; readonly maximumBytes: number } {
  const lattice = options.solidWorldLattice, index = options.recordIndex;
  const maximumBytes = availableBytes > 0
    ? Math.min(WEBGPU_SOLID_WORLD_DISPLAY_BUDGET_BYTES, availableBytes) : WEBGPU_SOLID_WORLD_DISPLAY_BUDGET_BYTES;
  // Without a lattice there are no pages to draw; the shader still needs an image to name.
  if (!lattice) return { pageCapacity: 1, maximumBytes };
  const maximum = index ? [0, 1, 2].map((axis) =>
    worldOrigin[axis]! + index.dimensions[axis]! * index.cellExtent_m[axis]!) as [number, number, number] : undefined;
  return { maximumBytes, pageCapacity: planWebgpuSolidWorldDisplayPageCapacity({
    builtPageCount,
    domainPageCount: maximum ? webgpuSolidWorldDomainPageCount(lattice, worldOrigin, maximum) : Number.MAX_SAFE_INTEGER,
    includesMaterial: true, includesAuthored: true, budgetBytes: maximumBytes,
  }) };
}

/** A dirty region a revision owes, marked when that revision moved the page field. */
type OwedDirtyRegion = SparseSceneAxisAlignedBounds & { readonly pageReach?: boolean };

/** Fixed-capacity, render-revision-driven maintenance of live scene geometry. */
export class SparseSceneProxyVoxelizer {
  primitiveCount = 0;
  sceneRevision = 0;
  readonly allocatedBytes: number;
  readonly maintenanceBinding: SparseSceneMaintenanceBinding;

  private readonly device: GPUDevice;
  private readonly tree: SparseBrickOctreeGPU;
  private readonly primitiveBuffer: GPUBuffer;
  private readonly clusterCapacity: number;
  private readonly fieldProgramCapacity: number;
  private readonly solidWorldLayout?: WebgpuSolidWorldPageLayout;
  private readonly solidBoundaryBaseWords?: number;
  private readonly solidBoundaryWords: number;
  private readonly solidBoundaryPublication?: ProceduralSolidPublication;
  private readonly sculptCutOffsetWords: number;
  private readonly publishedSculptCuts = new PublishedWords();
  private readonly publishedSculptOwners = new PublishedWords();
  private sculptSubstrate?: WebgpuSculptSubstrate;
  private sculptCutRecords: Uint32Array<ArrayBuffer> = new Uint32Array(4);
  /** The page image on the device, whichever arm draws it: every page, or a terrain scene's edits. */
  private readonly solidWorldPages?: WebgpuSolidWorldPageWriter;
  /** A terrain scene's choice of pages to draw over its ground. */
  private readonly terrainEdits?: TerrainEditPages;
  private readonly renderTerrainLayout?: Readonly<{
    baseWords: number;
    heightsBaseWords: number;
    totalWords: number;
    width: number;
    depth: number;
    editPages: WebgpuSolidWorldPageLayout;
  }>;
  private readonly maintenanceArena: GPUBuffer;
  private readonly paramsBuffer: GPUBuffer;
  private invalidatePipeline!: GPUComputePipeline;
  private indexedInvalidatePipeline?: GPUComputePipeline;
  private preparePipeline!: GPUComputePipeline;
  private binPipeline!: GPUComputePipeline;
  private indexedBinPipeline?: GPUComputePipeline;
  private rebuildPipeline!: GPUComputePipeline;
  private finalizePipeline!: GPUComputePipeline;
  private bandPipeline?: GPUComputePipeline;
  private shaderModule!: GPUShaderModule;
  private readonly pipelineLayout: GPUPipelineLayout;
  private readonly label: string;
  private readonly bindGroup: GPUBindGroup;
  private readonly dualOffsetWords: number;
  private readonly options: Readonly<SparseSceneProxyVoxelizerOptions>;
  private readonly primitiveBoundsOffsetWords = 0;
  private readonly dirtyRegionOffsetWords: number;
  private readonly dirtyBrickOffsetWords: number;
  private readonly candidateOffsetWords: number;
  private readonly stateOffsetWords: number;
  private readonly clusterOffsetWords: number;
  private readonly fieldProgramOffsetWords: number;
  private readonly indexHeaderOffsetWords: number;
  private readonly regionCellOffsetWords: number;
  private readonly gridItemCapacity: number;
  private readonly globalRecordCapacity: number;
  private readonly brickBudget: number;
  private readonly candidateScratchBricks: number;
  private drainChunks = false;
  private pending = false;
  private destroyed = false;
  /**
   * Frames of chunked repair still owed for the pending revision.
   *
   * Planned on the CPU from a strict upper bound on the dirty brick count (the
   * distinct brick cells the dirty regions cover), never from a readback.
   * Over-planning costs an empty frame whose threads all stop at `chunkEnd`;
   * under-planning would stop encoding before the last chunk stored
   * `completedRevision`, and a publication that never completes is the black slab.
   */
  private chunksRemaining = 0;
  /**
   * Unexpanded bounds still owed by a budgeted revision, including superseded
   * edits, each marked when its revision moved the page field.
   */
  private unfinishedDirtyRegions: readonly OwedDirtyRegion[] = [];
  /**
   * Whether the page image or the sampled boundary changed since the last
   * publication. The page field reads nothing else, so a revision that leaves
   * both alone moves it nowhere. Starts true: the first publication covers
   * the pages written at construction.
   */
  private pageFieldMoved = true;
  private plannedChunks = 0;
  /** Dirty bricks one chunk frame can hold: the same bound, capped by the budget. Sizes the chunk passes' direct dispatches. */
  private plannedChunkBricks = 1;
  /** Maintenance frames encoded so far; see `SparseSceneMaintenanceBinding.activity`. */
  private encodedFrames = 0;
  private indexedInvalidation = false;
  private lastRegionCellCount = 0;
  private lastGlobalRecordCount = 0;
  private lastGridItemCount = 0;
  /**
   * The primitive list last published and its sampling bounds. Every record
   * table is a function of that list alone, so the same array published again
   * is already in them, and a different one is diffed against these copies.
   */
  private publishedPrimitives?: readonly SparseScenePrimitive[];
  private publishedBounds: readonly SparseSceneAxisAlignedBounds[] = [];
  private readonly publishedRecords = new PublishedWords();
  private readonly publishedClusters = new PublishedWords();
  private readonly publishedFieldPrograms = new PublishedWords();
  private readonly publishedPrimitiveBounds = new PublishedWords();
  private readonly publishedGridOffsets = new PublishedWords();
  private readonly publishedGridItems = new PublishedWords();
  private readonly publishedGlobalRecords = new PublishedWords();
  private readonly publishedCellRanges = new PublishedWords();

  constructor(
    device: GPUDevice,
    tree: SparseBrickOctreeGPU,
    options: SparseSceneProxyVoxelizerOptions,
  ) {
    positiveVector(options.cellSize, "Cell size");
    const worldOrigin = options.worldOrigin ?? [0, 0, 0];
    finiteVector(worldOrigin, "World origin");
    const primitiveCapacity = positiveInteger(options.primitiveCapacity, "Primitive capacity");
    const dirtyRegionCapacity = positiveInteger(options.dirtyRegionCapacity, "Dirty region capacity");
    const dirtyBrickCapacity = positiveInteger(options.dirtyBrickCapacity, "Dirty brick capacity");
    const candidatesPerDirtyBrick = positiveInteger(options.candidatesPerDirtyBrick, "Candidates per dirty brick");
    if (options.finestLevel !== undefined && (!Number.isInteger(options.finestLevel) || options.finestLevel < 0 || options.finestLevel > 21)) {
      throw new RangeError("Finest topology level is invalid");
    }
    this.device = device;
    this.tree = tree;
    this.options = Object.freeze({ ...options, worldOrigin });
    const primitiveBytes = primitiveCapacity * SPARSE_SCENE_PRIMITIVE_STRIDE_BYTES;
    // Zero by default, and deliberately: a world with no aggregates should not
    // carry their arena, and a caller that publishes one without asking for the
    // capacity is refused loudly in `publish` rather than drawing nothing.
    const clusterCapacity = nonNegativeInteger(options.clusterCapacity ?? 0, "Cluster capacity");
    const fieldProgramCapacity = nonNegativeInteger(options.fieldProgramCapacity ?? 0, "Field program capacity");
    // Both ride one uniform lane, sixteen bits apiece; see `clusterArenaCapacity`
    // in the shader for why that is the trade rather than a seventh vec4.
    if (clusterCapacity > 0xffff || fieldProgramCapacity > 0xffff) {
      throw new RangeError("Aggregate and field-program arena capacities must each fit sixteen bits");
    }
    this.dirtyRegionOffsetWords = checkedArenaWords(primitiveCapacity * 8, "Primitive bounds arena");
    this.dirtyBrickOffsetWords = checkedArenaWords(this.dirtyRegionOffsetWords + dirtyRegionCapacity * 8, "Dirty region arena");
    this.candidateOffsetWords = checkedArenaWords(this.dirtyBrickOffsetWords + dirtyBrickCapacity * 4, "Dirty brick arena");
    this.candidateScratchBricks = Math.min(dirtyBrickCapacity,
      positiveInteger(options.candidateScratchBrickCapacity ?? SPARSE_SCENE_CANDIDATE_SCRATCH_BRICKS, "Candidate scratch bricks"));
    this.stateOffsetWords = checkedArenaWords(this.candidateOffsetWords + this.candidateScratchBricks * candidatesPerDirtyBrick, "Candidate arena");
    this.clusterOffsetWords = checkedArenaWords(this.stateOffsetWords + SPARSE_SCENE_MAINTENANCE_STATE_WORDS.wordCount, "Maintenance state");
    // Everything past here is the record index, and every block of it is zero
    // words when the index is absent — so a voxelizer configured without one
    // allocates, clears and writes exactly what it always did.
    this.fieldProgramOffsetWords = checkedArenaWords(
      this.clusterOffsetWords + clusterCapacity * SVO_CLUSTER_ARENA_BLOCK.strideWords, "Aggregate arena");
    this.indexHeaderOffsetWords = checkedArenaWords(
      this.fieldProgramOffsetWords + fieldProgramCapacity * SVO_FIELD_PROGRAM_BLOCK_WORDS
        + nonNegativeInteger(options.fieldProgramExtraWords ?? 0, "Sampled field words"), "Field program arena");
    const index = options.recordIndex;
    if (index) {
      if (options.finestLevel === undefined) throw new RangeError("A record index needs the finest topology level to place its lattice");
      for (const [axis, value] of index.dimensions.entries()) {
        if (!Number.isSafeInteger(value) || value < 1 || value >= 1 << SPARSE_SCENE_GRID_COORDINATE_BITS) {
          throw new RangeError(`Record index dimension ${axis} must be a positive integer below ${1 << SPARSE_SCENE_GRID_COORDINATE_BITS}`);
        }
      }
      positiveVector(index.cellExtent_m as SparseSceneVector3, "Record index cell extent");
    }
    this.gridItemCapacity = index ? positiveInteger(index.itemCapacity ?? primitiveCapacity * 16, "Record index item capacity") : 0;
    this.globalRecordCapacity = index ? primitiveCapacity : 0;
    const gridCells = index ? index.dimensions[0] * index.dimensions[1] * index.dimensions[2] : 0;
    this.regionCellOffsetWords = checkedArenaWords(
      this.indexHeaderOffsetWords + (index ? SPARSE_SCENE_INDEX_HEADER.wordCount : 0),
      "Record index header");
    const leafClaimOffsetWords = checkedArenaWords(
      this.regionCellOffsetWords + (index ? dirtyRegionCapacity * SPARSE_SCENE_REGION_CELL_WORDS : 0), "Dirty region cell arena");
    const gridOffsetsOffsetWords = checkedArenaWords(
      leafClaimOffsetWords + (index ? dirtyBrickCapacity : 0), "Leaf claim arena");
    const gridItemsOffsetWords = checkedArenaWords(
      gridOffsetsOffsetWords + (index ? gridCells + 1 : 0), "Record grid offsets");
    const globalRecordsOffsetWords = checkedArenaWords(
      gridItemsOffsetWords + this.gridItemCapacity, "Record grid items");
    const recordCellRangeOffsetWords = checkedArenaWords(
      globalRecordsOffsetWords + this.globalRecordCapacity, "Unlocalized record list");
    const solidWorldBaseWords = checkedArenaWords(
      recordCellRangeOffsetWords + (index ? primitiveCapacity * 2 : 0),
      "Unlocalized record cell ranges");
    if (options.solidWorld && !options.solidWorldLattice) {
      throw new RangeError("A SolidWorld GPU image needs its physical lattice");
    }
    // The terrain shader samples its heightfield and the pages of its authored
    // edits only (solidWorldProxyWGSL). Do not reserve or upload an unused voxel
    // copy of every cell below that surface: it scales cubically with physics detail.
    this.solidWorldLayout = options.solidWorld && !options.renderTerrain ? createWebgpuSolidWorldPageLayout({
      baseWords: solidWorldBaseWords,
      // No heightfield to sample: this image holds the ground as pages too.
      authoredPageCount: materializedSolidWorldPages(options.solidWorld).length,
      pageCapacity: solidWorldDisplayPageCapacity(options, worldOrigin,
        materializedSolidWorldPages(options.solidWorld).length),
      includesMaterial: true,
    }) : undefined;
    if (options.solidSurface && !this.solidWorldLayout) {
      throw new RangeError("An authored solid surface needs the SolidWorld voxels it was rasterized to");
    }
    const renderTerrainBaseWords = this.solidWorldLayout?.totalWords ?? solidWorldBaseWords;
    const fitWords = (options.surfaceDualContouring || options.surfaceDualMarchingCubes) ? tree.voxelCapacity * DUAL_GRID_WORDS_PER_VOXEL : 0;
    if (options.renderTerrain) {
      this.terrainEdits = options.solidWorldLattice
        ? new TerrainEditPages(options.renderTerrain, options.solidWorldLattice) : undefined;
      const builtEditPages = options.solidWorld && this.terrainEdits
        ? this.terrainEdits.select(options.solidWorld).length : 0;
      const editPagesBaseWords = checkedArenaWords(renderTerrainBaseWords + 8
        + options.renderTerrain.heights_m.length, "Render terrain field");
      // The page image follows the heightfield and is fixed here for the session.
      const budget = terrainEditPageBudget(options, worldOrigin, builtEditPages,
        device.limits.maxStorageBufferBindingSize - 4 * (editPagesBaseWords + fitWords + SVO_SCULPT_CUT_ARENA_WORDS));
      const editPages = createWebgpuSolidWorldPageLayout({
        baseWords: editPagesBaseWords, authoredPageCount: builtEditPages, pageCapacity: budget.pageCapacity,
        includesMaterial: true, includesAuthored: true, maximumBytes: budget.maximumBytes,
      });
      this.renderTerrainLayout = Object.freeze({
        baseWords: renderTerrainBaseWords,
        heightsBaseWords: renderTerrainBaseWords + 8,
        editPages,
        totalWords: checkedArenaWords(editPages.totalWords, "Render terrain edit pages"),
        width: options.renderTerrain.dimensions[0],
        depth: options.renderTerrain.dimensions[1],
      });
    }
    const boundaryBaseWords = checkedArenaWords(
      this.renderTerrainLayout?.totalWords
        ?? this.solidWorldLayout?.totalWords ?? solidWorldBaseWords,
      "Scene maintenance arena");
    const boundaryImage = options.solidBoundary?.pack();
    if (boundaryImage && (!this.solidWorldLayout || options.renderTerrain)) throw new RangeError("A sampled boundary needs the static solid page lattice");
    this.solidBoundaryBaseWords = boundaryImage ? boundaryBaseWords : undefined;
    this.solidBoundaryWords = boundaryImage?.length ?? 0;
    this.sculptCutOffsetWords = checkedArenaWords(boundaryBaseWords + this.solidBoundaryWords, "Procedural boundary arena");
    const baseArenaWords = checkedArenaWords(this.sculptCutOffsetWords + SVO_SCULPT_CUT_ARENA_WORDS, "Scenery sculpt arena");
    this.dualOffsetWords = (options.surfaceDualContouring || options.surfaceDualMarchingCubes) ? baseArenaWords : 0;
    const arenaWords = baseArenaWords + ((options.surfaceDualContouring || options.surfaceDualMarchingCubes) ? tree.voxelCapacity * DUAL_GRID_WORDS_PER_VOXEL : 0);
    if(arenaWords * 4 > device.limits.maxStorageBufferBindingSize) throw new RangeError("Meshing construction arena exceeds GPU storage limit; reduce render grid resolution");
    this.brickBudget = nonNegativeInteger(options.bricksPerFrameBudget ?? 0, "Bricks per frame budget");
    this.allocatedBytes = primitiveBytes + arenaWords * 4 + 128;
    const label = options.label ?? "Sparse scene proxies";
    this.label = label;
    this.primitiveBuffer = device.createBuffer({
      label: `${label} primitives`, size: primitiveBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.clusterCapacity = clusterCapacity;
    this.fieldProgramCapacity = fieldProgramCapacity;
    this.maintenanceArena = device.createBuffer({
      label: `${label} fixed maintenance arena`, size: arenaWords * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    if (boundaryImage) {
      device.queue.writeBuffer(this.maintenanceArena, boundaryBaseWords * 4, boundaryImage);
      this.solidBoundaryPublication = new ProceduralSolidPublication(device.queue,
        this.maintenanceArena, boundaryBaseWords * 4, options.solidBoundary!, boundaryImage);
    }
    this.sculptSubstrate = new WebgpuSculptSubstrate(device);
    this.setSculptCuts(options.sculptCuts ?? options.solidWorld?.patches ?? []);
    const pageLayout = this.renderTerrainLayout?.editPages ?? this.solidWorldLayout;
    if (pageLayout && options.solidWorldLattice) {
      this.solidWorldPages = new WebgpuSolidWorldPageWriter(device.queue, this.maintenanceArena,
        pageLayout, [0, 0, 0], options.solidWorldLattice);
      if (options.solidWorld) {
        this.solidWorldPages.write(this.terrainEdits?.select(options.solidWorld)
          ?? materializedSolidWorldPages(options.solidWorld));
      }
    }
    if (this.renderTerrainLayout && options.renderTerrain) {
      const header = new ArrayBuffer(8 * Uint32Array.BYTES_PER_ELEMENT);
      const words = new Uint32Array(header), floats = new Float32Array(header);
      floats.set([options.renderTerrain.origin_m[0], options.renderTerrain.origin_m[1],
        options.renderTerrain.cellSize_m[0], options.renderTerrain.cellSize_m[1]], 0);
      words.set([options.renderTerrain.dimensions[0], options.renderTerrain.dimensions[1],
        options.renderTerrain.materialId, 0], 4);
      device.queue.writeBuffer(this.maintenanceArena,
        this.renderTerrainLayout.baseWords * 4, header);
      device.queue.writeBuffer(this.maintenanceArena,
        this.renderTerrainLayout.heightsBaseWords * 4,
        options.renderTerrain.heights_m);
    }
    this.paramsBuffer = device.createBuffer({
      label: `${label} parameters`, size: 128,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const layout = device.createBindGroupLayout({
      label: `${label} live maintenance layout`,
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
      ],
    });
    this.pipelineLayout = device.createPipelineLayout({ label: `${label} live maintenance pipeline layout`, bindGroupLayouts: [layout] });
    this.bindGroup = device.createBindGroup({
      label: `${label} live maintenance bind group`, layout,
      entries: [
        { binding: 0, resource: { buffer: tree.structure } },
        { binding: 1, resource: { buffer: tree.payload } },
        { binding: 2, resource: { buffer: this.primitiveBuffer } },
        { binding: 3, resource: { buffer: this.maintenanceArena } },
        { binding: 4, resource: { buffer: this.paramsBuffer } },
      ],
    });
    const activity = () => this.encodedFrames;
    this.maintenanceBinding = Object.freeze({
      buffer: this.maintenanceArena,
      stateOffsetBytes: this.stateOffsetWords * 4,
      dirtyBrickOffsetBytes: this.dirtyBrickOffsetWords * 4,
      dirtyBrickCapacity,
      journal: Object.freeze({
        cursorOffsetBytes: (this.stateOffsetWords + SPARSE_SCENE_MAINTENANCE_STATE_WORDS.journalWriteCursor) * 4,
        recordOffsetBytes: (this.dirtyBrickOffsetWords + SPARSE_SCENE_DIRTY_JOURNAL_RECORD_WORD) * 4,
        recordStrideWords: 4,
        capacity: dirtyBrickCapacity,
      }),
      get activity() { return activity(); },
      solidBoundary: this.solidBoundaryBaseWords === undefined ? undefined : {
        offsetBytes: this.solidBoundaryBaseWords * 4,
        origin_m: options.solidWorldLattice!.origin_m, cellSize_m: options.solidWorldLattice!.cellSize_m,
      },
      renderTerrain: this.renderTerrainLayout ? {
        offsetBytes: this.renderTerrainLayout.baseWords * 4,
        editPagesOffsetBytes: this.renderTerrainLayout.editPages.baseWords * 4,
      } : undefined,
      surfaceVertexOffsetBytes: this.dualOffsetWords ? this.dualOffsetWords*4 : undefined,
      surfaceVertexKind: this.dualOffsetWords ? (this.options.surfaceDualMarchingCubes ? "dual-marching-cubes" : "dual-contouring") : undefined,
    });
  }

  async initializePipelines(): Promise<void> {
    if (this.invalidatePipeline) return;
    await this.sculptSubstrate?.initialize();
    this.shaderModule = this.device.createShaderModule({
      label: `${this.label} live maintenance shader`,
      code: sparseSceneProxyVoxelizationShaderFor(
        this.tree.payloadProfile, this.tree.sceneGeometryFormat,
        this.tree.leafPayloadMode, this.solidWorldLayout,
        this.renderTerrainLayout, this.options.surfaceContours === true, this.dualOffsetWords, this.options.surfaceDualMarchingCubes === true,
        this.options.backdropDetail, this.options.solidSurface, this.solidBoundaryBaseWords, this.options.fieldProgramExtraWords ?? 0, this.sculptCutOffsetWords, this.options.terrainMaterial),
    });
    const pipeline = (entryPoint: string, stage: string) => this.device.createComputePipelineAsync({
      label: `${this.label} ${stage} pipeline`, layout: this.pipelineLayout,
      compute: { module: this.shaderModule, entryPoint },
    });
    this.invalidatePipeline = await pipeline("invalidateDirtyBricks", "invalidation");
    this.preparePipeline = await pipeline("prepareMaintenanceDispatch", "bounded dispatch preparation");
    this.binPipeline = await pipeline("binDirtyBrickCandidates", "candidate binning");
    this.rebuildPipeline = await pipeline("rebuildDirtyBrickPayload", "payload rebuild");
    this.finalizePipeline = await pipeline("finalizeDirtyBricks", "finalization");
    if (this.tree.leafPayloadMode === "banded") {
      this.bandPipeline = await pipeline("encodeBandedLeaves", "banded leaf encoding");
    }
    if (this.options.recordIndex) {
      this.indexedInvalidatePipeline = await pipeline("invalidateDirtyBricksFromRegions", "indexed invalidation");
      this.indexedBinPipeline = await pipeline("binDirtyBrickCandidatesIndexed", "indexed candidate binning");
    }
  }

  /** Whether a budgeted publication is still converging, and how far it has to go. */
  get budgetStatus(): { budget: number; plannedChunks: number; chunksRemaining: number; converging: boolean } {
    return {
      budget: this.brickBudget,
      plannedChunks: this.plannedChunks,
      chunksRemaining: this.chunksRemaining,
      converging: this.chunksRemaining > 0 || this.pending,
    };
  }

  validateSculptCuts(patches: readonly SolidWorldVoxelPatch[]): void {
    if (!this.options.solidWorldLattice) {
      if (patches.some(p => p.operation === "clear" && p.affectsScenery)) throw new RangeError("Scenery sculpt needs its physical lattice");
      return;
    }
    const words = packSvoSculptCuts(patches, this.options.solidWorldLattice);
    this.sculptSubstrate?.validate(words);
  }

  setSculptCuts(patches: readonly SolidWorldVoxelPatch[]): void {
    this.validateSculptCuts(patches);
    this.sculptCutRecords = this.options.solidWorldLattice
      ? packSvoSculptCuts(patches, this.options.solidWorldLattice) : new Uint32Array(4);
    if (this.sculptSubstrate) this.sculptSubstrate.publish(this.maintenanceArena, this.sculptCutOffsetWords * 4, this.sculptCutRecords);
    else this.publishedSculptCuts.publish(this.device.queue, this.maintenanceArena,
      this.sculptCutOffsetWords * 4, this.sculptCutRecords);
    this.publishSculptedOwners(this.publishedPrimitives ?? []);
  }

  private publishSculptedOwners(primitives: readonly SparseScenePrimitive[]): void {
    const owners = new Uint32Array(SVO_SCULPT_OWNER_MASK_WORDS);
    if (this.sculptCutRecords[0]) for (const primitive of primitives) {
      const owner = primitive.ownerId;
      if (primitive.kind !== "field-program" || !primitive.program.sampledVolume
        || owner === undefined || owner < SCENE_ENVIRONMENT_OWNER_BASE || owner === SPARSE_BRICK_NO_OWNER) continue;
      if (intersectsSvoSculptPrimitiveBounds(this.sculptCutRecords, primitive.center, primitive.envelopeRadii, primitive.orientation)) {
        owners[owner >>> 5]! |= 1 << (owner & 31);
      }
    }
    this.publishedSculptOwners.publish(this.device.queue, this.maintenanceArena,
      (this.sculptCutOffsetWords + SVO_SCULPT_OWNER_MASK_OFFSET_WORDS) * 4, owners);
  }

  /** Replace the canonical static-solid image without allocating a host mirror. */
  validateSolidWorld(world: SolidWorld): void {
    // A terrain scene draws only the pages its edits shaped; any other draws them all.
    const pages = this.renderTerrainLayout ? this.terrainEdits?.select(world).length ?? 0
      : materializedSolidWorldPages(world).length;
    const pageCapacity = this.solidWorldPages?.layout.pageCapacity ?? 0;
    if (pages > pageCapacity) {
      throw new Error(`Live display capacity reached: the edit needs ${pages} solid pages `
        + `and this scene reserved ${pageCapacity} when it was built. Remove some voxels before adding more.`);
    }
  }

  setSolidWorld(world: SolidWorld, boundary?: ProceduralSolidField): void {
    this.validateSolidWorld(world);
    if ((this.solidBoundaryPublication?.publish(boundary) ?? 0) > 0) this.pageFieldMoved = true;
    const pages = this.solidWorldPages;
    if (!pages) {
      if (world.pages.length > 0 || world.ground) throw new Error("This voxelizer has no SolidWorld capacity");
      return;
    }
    // Pages keep their slots, so only what the edit changed is written. Every
    // added or rewritten page uploads, so with no upload the image moved only
    // if it lost pages.
    const held = pages.pageCount;
    const uploads = pages.write(this.terrainEdits?.select(world) ?? materializedSolidWorldPages(world));
    if (uploads > 0 || pages.pageCount !== held) this.pageFieldMoved = true;
  }

  /** What the last publication asked of the record index, for lanes that measure it. */
  get indexStatus(): {
    enabled: boolean;
    indexedInvalidation: boolean;
    regionCells: number;
    gridItems: number;
    globalRecords: number;
  } {
    return {
      enabled: this.options.recordIndex !== undefined,
      indexedInvalidation: this.indexedInvalidation,
      regionCells: this.lastRegionCellCount,
      gridItems: this.lastGridItemCount,
      globalRecords: this.lastGlobalRecordCount,
    };
  }

  /** Hot-publish one authoritative render-scene revision without reallocating GPU resources. */
  publish(publication: SparseScenePublication): void {
    if (this.destroyed) throw new Error("Cannot publish to a destroyed scene voxelizer");
    if (this.pending) throw new Error("Encode the pending scene revision before publishing another");
    if (!Number.isSafeInteger(publication.revision) || publication.revision <= this.sceneRevision || publication.revision > 0xffffffff) {
      throw new RangeError("Scene revision must be a strictly increasing nonzero uint32");
    }
    if (publication.primitives.length > this.options.primitiveCapacity) throw new RangeError("Live scene primitive capacity exceeded");
    if (publication.dirtyRegions.length === 0) throw new RangeError("A scene publication must cover its old/new dirty bounds");
    if (publication.dirtyRegions.length > this.options.dirtyRegionCapacity) throw new RangeError("Live scene dirty-region capacity exceeded");
    // Validate before coalescing owed work: a union could hide reversed input bounds.
    publication.dirtyRegions.forEach((bounds, index) => validateBounds(bounds, `Dirty region ${index}`));
    // A revision that only moved the solid world carries the list already
    // published, and none of the tables packed from it is packed or sent.
    const listed = publication.primitives !== this.publishedPrimitives;
    const packed = listed ? packSparseScenePrimitives(publication.primitives) : undefined;
    // Packed whole and diffed. A record names its block by slot, and slots are
    // publication order over the aggregate subsequence, so one added or removed
    // aggregate renumbers every block after it — the diff sends those and
    // leaves the blocks before it alone.
    const aggregates = listed ? sparseSceneClusterPackings(publication.primitives).length : 0;
    if (aggregates > this.clusterCapacity) {
      throw new RangeError(`Live scene publishes ${aggregates} aggregates but the fixed arena holds ${this.clusterCapacity}`);
    }
    const clusterArena = aggregates > 0
      ? packSparseSceneClusterArena(publication.primitives, this.clusterCapacity)
      : undefined;
    const tapes = listed ? sparseSceneFieldPrograms(publication.primitives).length : 0;
    if (tapes > this.fieldProgramCapacity) {
      throw new RangeError(`Live scene publishes ${tapes} field programs but the fixed arena holds ${this.fieldProgramCapacity}`);
    }
    const fieldProgramArena = tapes > 0
      ? packSparseSceneFieldProgramArena(publication.primitives, this.fieldProgramCapacity)
      : undefined;
    if (fieldProgramArena && fieldProgramArena.length > this.indexHeaderOffsetWords - this.fieldProgramOffsetWords) {
      throw new RangeError("Sampled fields exceed the allocated arena; rebuild the visual scene");
    }
    // DMC needs positive function samples in cells outside the solid's AABB.
    // Expand both candidate indexing and edit invalidation, never the SDF.
    const halo=this.options.surfaceDualMarchingCubes ? Math.max(...this.options.cellSize) : 0;
    const samplingBounds=<Bounds extends SparseSceneAxisAlignedBounds>(bounds:Bounds):Bounds=>halo===0 ? bounds : ({
      ...bounds,
      minimum:bounds.minimum.map(v=>v-halo) as unknown as SparseSceneVector3,
      maximum:bounds.maximum.map(v=>v+halo) as unknown as SparseSceneVector3,
    });
    const bounds = listed ? publication.primitives.map(p=>samplingBounds(sparseScenePrimitiveBounds(p))) : this.publishedBounds;
    // A fitted page surface reads voxels up to the wide normal's reach away,
    // so an edit invalidates every cell whose fit or normal it can move.
    // An edit laid over terrain moves the field as far as its spline reaches: two voxels.
    // Only a revision that moved the page field takes the reach: the field
    // reads the page image and the boundary alone, and where neither changed
    // every cell's fit and normal is moved only by what its region bounds.
    const pageReach=this.dualOffsetWords&&this.solidWorldLayout&&!this.renderTerrainLayout&&this.options.solidWorldLattice
      ? SOLID_WORLD_PAGE_SMOOTH_REACH_CELLS*Math.max(...this.options.solidWorldLattice.cellSize_m)
      : this.dualOffsetWords&&this.terrainEdits&&this.options.solidWorldLattice
        ? 2*Math.max(...this.options.solidWorldLattice.cellSize_m) : 0;
    // A newer revision resets the GPU dirty-list cursor. Carry all regions of
    // the interrupted revision: without a readback we cannot know which leaves
    // its completed chunks repaired. Keep raw bounds so repeated interruption
    // never grows the sampling halo. Collapse only when the fixed arena fills.
    let owedRegions: OwedDirtyRegion[] = [...this.unfinishedDirtyRegions,
      ...publication.dirtyRegions.map(region => this.pageFieldMoved ? { ...region, pageReach: true } : region)];
    if (owedRegions.length > this.options.dirtyRegionCapacity) owedRegions = [{
      minimum: [0, 1, 2].map(a => Math.min(...owedRegions.map(r => r.minimum[a]!))) as unknown as SparseSceneVector3,
      maximum: [0, 1, 2].map(a => Math.max(...owedRegions.map(r => r.maximum[a]!))) as unknown as SparseSceneVector3,
      ...(owedRegions.some(r => r.pageReach) ? { pageReach: true } : {}),
    }];
    const dirtyRegions=owedRegions.map(samplingBounds).map(region=>pageReach===0||region.identityOnly||!region.pageReach ? region : ({
      minimum:region.minimum.map(v=>v-pageReach) as unknown as SparseSceneVector3,
      maximum:region.maximum.map(v=>v+pageReach) as unknown as SparseSceneVector3,
    }));
    const primitiveBounds = listed ? packBounds(bounds) : undefined;
    const dirtyBounds = packBounds(dirtyRegions);
    const worldOrigin = (this.options.worldOrigin ?? [0, 0, 0]) as SparseSceneVector3;
    // The dirty regions' brick-cell volume is a strict upper bound on the leaves
    // they can dirty (leaves are disjoint unions of those cells), so it decides
    // both the indexed invalidation dispatch and how many budgeted frames this
    // revision needs — without a readback and without ever under-planning.
    const regionCells = this.options.finestLevel === undefined ? undefined : planSparseSceneRegionCells(
      dirtyRegions, worldOrigin, this.options.cellSize, this.tree.brickSize, this.options.finestLevel,
    );
    const upperBoundDirtyBricks = Math.min(
      this.options.dirtyBrickCapacity, regionCells?.unionCellCount ?? this.options.dirtyBrickCapacity,
    );
    const budgeted = (publication.budgeted ?? true) && this.brickBudget > 0;
    const chunkBudget = Math.min(this.candidateScratchBricks, budgeted ? this.brickBudget : this.candidateScratchBricks);
    this.plannedChunks = Math.max(1, Math.ceil(upperBoundDirtyBricks / chunkBudget));
    this.plannedChunkBricks = Math.max(1, Math.min(chunkBudget, upperBoundDirtyBricks));
    // An unbudgeted publication still completes in one encode call, using
    // ordered GPU passes to recycle the same candidate scratch between chunks.
    this.drainChunks = !budgeted;
    // Only worth descending per cell when there are fewer cells than the leaf
    // scan would touch anyway; a region covering more of the lattice than the
    // tree has leaves is exactly what the unindexed path is still here for.
    const index = this.options.recordIndex;
    this.indexedInvalidation = index !== undefined && regionCells !== undefined
      && regionCells.cellCount <= 8 * this.options.dirtyBrickCapacity;
    this.lastRegionCellCount = regionCells?.cellCount ?? 0;
    const queue = this.device.queue;
    if (packed) this.publishedRecords.publish(queue, this.primitiveBuffer, 0, packed);
    if (clusterArena) this.publishedClusters.publish(queue, this.maintenanceArena, this.clusterOffsetWords * 4, clusterArena);
    if (fieldProgramArena) {
      this.publishedFieldPrograms.publish(queue, this.maintenanceArena, this.fieldProgramOffsetWords * 4, fieldProgramArena);
    }
    if (listed) this.publishSculptedOwners(publication.primitives);
    if (primitiveBounds) this.publishedPrimitiveBounds.publish(queue, this.maintenanceArena, this.primitiveBoundsOffsetWords * 4, primitiveBounds);
    queue.writeBuffer(this.maintenanceArena, this.dirtyRegionOffsetWords * 4, dirtyBounds);
    if (index && regionCells) this.writeRecordIndex(index, listed ? bounds : undefined, regionCells, worldOrigin);
    this.publishedPrimitives = publication.primitives;
    this.publishedBounds = bounds;
    const parameterData = new ArrayBuffer(128);
    const floats = new Float32Array(parameterData);
    const uints = new Uint32Array(parameterData);
    floats.set(worldOrigin, 0);
    floats.set(this.options.cellSize, 4);
    uints[3] = chunkBudget;
    uints[7] = (index ? SPARSE_SCENE_MAINTENANCE_FLAGS.indexedBinning : 0)
      | (dirtyRegions.some(r => r.identityOnly) ? SPARSE_SCENE_MAINTENANCE_FLAGS.identityRegions : 0);
    uints.set([publication.primitives.length, dirtyRegions.length, this.options.finestLevel ?? 0xffffffff, publication.revision], 8);
    uints.set([this.options.dirtyBrickCapacity, this.options.candidatesPerDirtyBrick, this.primitiveBoundsOffsetWords, this.dirtyRegionOffsetWords], 12);
    uints.set([this.dirtyBrickOffsetWords, this.candidateOffsetWords, this.stateOffsetWords, this.clusterOffsetWords], 16);
    uints.set([
      this.tree.sceneGeometryOffsetBytes / 4,
      this.tree.sceneMaterialOwnerOffsetBytes / 4,
      this.tree.topologyOffsetBytes / 4,
      // Two fixed capacities, sixteen bits apiece, in the last spare lane.
      this.clusterCapacity | (this.fieldProgramCapacity << 16),
    ], 20);
    // The banded lanes. Zero on `dense`, where the codec that would read them is
    // not compiled at all, so the words are inert rather than a valid address to
    // an absent lane.
    uints.set(this.tree.bandedLaneWordOffsets.slice(0, 4), 24);
    uints.set([
      this.tree.bandedRecordCapacity,
      this.tree.payloadLayout.bandedBlobWords,
      0,
      this.tree.bandedLaneWordOffsets[4],
    ], 28);
    this.device.queue.writeBuffer(this.paramsBuffer, 0, parameterData);
    this.primitiveCount = publication.primitives.length;
    this.sceneRevision = publication.revision;
    this.unfinishedDirtyRegions = owedRegions;
    this.pageFieldMoved = false;
    this.pending = true;
  }

  /**
   * Header, dirty-region cell boxes, coarse record grid, and the oversized records' list.
   *
   * The grid and the list are planned from the records' bounds, and are
   * written only when those are handed over: without them the index already
   * holds this list, and only the header and the region cells move.
   */
  private writeRecordIndex(
    index: SparseSceneRecordIndexOptions,
    bounds: readonly SparseSceneAxisAlignedBounds[] | undefined,
    regionCells: SparseSceneRegionCellPlan,
    worldOrigin: SparseSceneVector3,
  ): void {
    const grid = bounds && planSparseSceneRecordGrid(bounds, worldOrigin, index, this.gridItemCapacity);
    if (grid) {
      if (grid.globalRecords.length > this.globalRecordCapacity) {
        throw new RangeError("Live scene record index cannot hold every unlocalized record");
      }
      this.lastGridItemCount = grid.items.length;
      this.lastGlobalRecordCount = grid.globalRecords.length;
    }
    // The header and the region cells are contiguous, so they ride one write.
    const header = new Uint32Array(new ArrayBuffer(
      (SPARSE_SCENE_INDEX_HEADER.wordCount + regionCells.words.length) * 4));
    const headerFloats = new Float32Array(header.buffer);
    header[SPARSE_SCENE_INDEX_HEADER.gridDimensionX] = index.dimensions[0];
    header[SPARSE_SCENE_INDEX_HEADER.gridDimensionY] = index.dimensions[1];
    header[SPARSE_SCENE_INDEX_HEADER.gridDimensionZ] = index.dimensions[2];
    header[SPARSE_SCENE_INDEX_HEADER.globalRecordCount] = this.lastGlobalRecordCount;
    header[SPARSE_SCENE_INDEX_HEADER.invalidationCellCount] = regionCells.cellCount;
    header[SPARSE_SCENE_INDEX_HEADER.gridItemCapacity] = this.gridItemCapacity;
    headerFloats.set(index.cellExtent_m, SPARSE_SCENE_INDEX_HEADER.gridExtentX);
    header.set(regionCells.words, SPARSE_SCENE_INDEX_HEADER.wordCount);
    this.device.queue.writeBuffer(this.maintenanceArena, this.indexHeaderOffsetWords * 4, header);
    const gridOffsetsOffsetWords = this.regionCellOffsetWords
      + this.options.dirtyRegionCapacity * SPARSE_SCENE_REGION_CELL_WORDS + this.options.dirtyBrickCapacity;
    if (!grid) return;
    const queue = this.device.queue, arena = this.maintenanceArena;
    const globalRecordsOffsetWords = gridOffsetsOffsetWords + grid.offsets.length + this.gridItemCapacity;
    // Each table is bounded by a count published beside it, so the words a
    // shorter one clears past its end are never read.
    this.publishedGridOffsets.publish(queue, arena, gridOffsetsOffsetWords * 4, grid.offsets);
    this.publishedGridItems.publish(queue, arena, (gridOffsetsOffsetWords + grid.offsets.length) * 4, grid.items);
    this.publishedGlobalRecords.publish(queue, arena, globalRecordsOffsetWords * 4, grid.globalRecords);
    this.publishedCellRanges.publish(queue, arena,
      (globalRecordsOffsetWords + this.globalRecordCapacity) * 4, grid.cellRanges);
  }

  /**
   * Encode invalidation, brick-local binning, authoritative rebuild, then
   * finalization — or, on a continuation frame, everything but invalidation.
   *
   * The distinction is the budget. A new revision clears the state block and
   * rebuilds the dirty list; a continuation must not, because the dirty list,
   * the overflow mask and the requested revision are precisely what it is
   * carrying forward. The cursor in that state block is what tells the GPU which
   * chunk of the list this frame owns.
   */
  encodeMaintenance(encoder: GPUCommandEncoder, timestamps?: SparseSceneMaintenanceTimestamps): boolean {
    if (this.destroyed) return false;
    const fresh = this.pending;
    if (!fresh && this.chunksRemaining <= 0) return false;
    if (fresh) {
      // The journal cursor past these words belongs to every revision.
      encoder.clearBuffer(this.maintenanceArena, this.stateOffsetWords * 4, SPARSE_SCENE_MAINTENANCE_STATE_WORDS.revisionWordCount * 4);
      this.chunksRemaining = this.plannedChunks;
    }
    let writeTimestamps = true;
    const stageWrites = (stage: (typeof SPARSE_SCENE_MAINTENANCE_STAGES)[number]): GPUComputePassTimestampWrites | undefined => {
      if (!timestamps || !writeTimestamps) return undefined;
      const slot = timestamps.baseIndex + 2 * SPARSE_SCENE_MAINTENANCE_STAGES.indexOf(stage);
      return { querySet: timestamps.querySet, beginningOfPassWriteIndex: slot, endOfPassWriteIndex: slot + 1 };
    };
    const run = (
      stage: (typeof SPARSE_SCENE_MAINTENANCE_STAGES)[number],
      label: string, pipeline: GPUComputePipeline, workItems: number, workgroupSize: number,
    ) => {
      const pass = encoder.beginComputePass({ label, timestampWrites: stageWrites(stage) });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, this.bindGroup);
      pass.dispatchWorkgroups(...sparseBrickDispatchDimensions(Math.ceil(workItems * 256 / workgroupSize)));
      pass.end();
    };
    if (fresh) {
      const indexed = this.indexedInvalidation ? this.indexedInvalidatePipeline : undefined;
      if (indexed) run("invalidate", "Invalidate live scene dirty bricks", indexed, Math.max(1, this.lastRegionCellCount), 64);
      else run("invalidate", "Invalidate live scene dirty bricks", this.invalidatePipeline, this.tree.leafCapacity, 64);
    }
    do {
    run("prepare", "Prepare live scene maintenance chunk", this.preparePipeline, 1, 1);
    // Fixed direct dispatches over the dirty brick list. The planned chunk size
    // bounds how many bricks the GPU can hand this frame, and every thread
    // reads the chunk's real end from the state block, so no dispatch size is
    // ever read back or launched from a GPU-written argument.
    const bricks = this.plannedChunkBricks;
    // One workgroup per dirty brick when indexed: the brick's candidates are
    // whatever sits in its one grid cell plus the global list.
    if (this.indexedBinPipeline) run("bin", "Bin live scene primitives into dirty bricks", this.indexedBinPipeline, bricks, 1);
    else run("bin", "Bin live scene primitives into dirty bricks", this.binPipeline, bricks * this.primitiveCount, 256);
    run("rebuild", "Rebuild live scene dirty brick payloads", this.rebuildPipeline,
      bricks * this.tree.brickSize ** 3,
      this.dualOffsetWords && this.tree.payloadProfile === "dry" && this.options.surfaceDualMarchingCubes ? 64 : 256);
    // After the dense rebuild, because it reads the lane that pass just wrote, and
    // before finalization, so the occupancy summary and the banded bytes describe
    // the same revision. One workgroup a dirty brick: the banded encoder's
    // reductions are whole-leaf, so a leaf cannot be split across workgroups.
    if (this.bandPipeline) run("band", "Encode banded leaf payloads", this.bandPipeline, bricks, 1);
    run("finalize", "Finalize live scene dirty bricks", this.finalizePipeline, bricks, 64);
    this.pending = false;
    this.chunksRemaining -= 1;
    writeTimestamps = false;
    } while (this.drainChunks && this.chunksRemaining > 0);
    if (this.chunksRemaining === 0) this.unfinishedDirtyRegions = [];
    this.encodedFrames += 1;
    return true;
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.sculptSubstrate?.destroy();
    this.primitiveBuffer.destroy();
    this.maintenanceArena.destroy();
    this.paramsBuffer.destroy();
  }
}
