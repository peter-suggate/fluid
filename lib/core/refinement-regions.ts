/**
 * Authored refinement boxes as the scene document carries them.
 *
 * A region is a box the author draws over a quiet part of the domain to
 * declare the smallest pressure cell it may hold. The *rule* is an octree
 * instruction, but the box, its id, its dyadic cell-size ladder and the
 * lattice its corners are measured against are all document facts: the scene
 * validator rejects a malformed region, the editor snaps a drag to the same
 * ladder, and the viewport counts how many boxes remain. None of those callers
 * has any business constructing a solver to ask what a region is.
 *
 * The packing of these boxes into a projection params buffer, and the
 * containment tests the topology gate runs against that packing, stay with the
 * octree — they are the half that only means something to a solver.
 *
 * Containment is *full* containment: a candidate leaf is bounded only when the
 * whole leaf lies inside the box. A leaf straddling the edge keeps its ordinary
 * refinement behaviour, so a region cannot affect anything outside itself.
 * Because dyadic leaves of edge S are aligned to multiples of S in cell space,
 * a box whose bounds are multiples of its own smallest-cell bound contains
 * exactly the leaves it covers — which is why the editor snaps its handles to
 * that lattice.
 */
import type { FluidRefinementRegion, SceneDescription, Vec3 } from "./model";
import { sceneCellSizes_m, sceneFluidBox, sceneLatticeDimensions } from "./scene-lattice";

/**
 * Regions carried per scene.
 *
 * They live in a fixed tail of the projection's uniform buffer rather than in a
 * storage binding: the topology shader's layout is already at the device's
 * storage-buffer budget (see `losasso-resident-solve`), and an experiment
 * surface that cost a binding would not be worth its own plumbing. Eight is
 * what fits comfortably and is far past what a hand-drawn experiment uses.
 */
export const OCTREE_REFINEMENT_REGION_CAPACITY = 8;

/**
 * Cell-size bounds a region may name, as an edge length in finest cells.
 *
 * Powers of two, because a leaf edge is a power of two: an octree has no cell
 * of edge 3, so offering one would be a control that silently rounds. The list
 * stops at 32 for the same reason `maximumLeafSize` does — that is the largest
 * leaf the topology can hold.
 */
export const OCTREE_REFINEMENT_REGION_CELL_SIZES: readonly number[] =
  Object.freeze([1, 2, 4, 8, 16, 32]);

export const DEFAULT_REFINEMENT_REGION_CELL_SIZE = 8;

/**
 * Sub-cell detail (the brick engine's nested detail engines, brick-detail.ts):
 * a region whose minimum cell size is below one finest cell asks for a fine
 * simulation inside it at h / 2 or h / 4. Only the brick NB-FLIP engine
 * honours these; every other method refuses them explicitly.
 */
export const DETAIL_REGION_CELL_SIZES: readonly number[] = Object.freeze([0.25, 0.5]);
/** Every minimum cell size a region may carry: the detail rungs below the octree's ladder. */
export const REFINEMENT_REGION_CELL_SIZES: readonly number[] =
  Object.freeze([...DETAIL_REGION_CELL_SIZES, ...OCTREE_REFINEMENT_REGION_CELL_SIZES]);

/** A detail region's refinement factor (2 or 4), or undefined for an ordinary region. */
export function refinementRegionDetailFactor(region: Pick<FluidRefinementRegion, "minimumCellSize_cells">): 2 | 4 | undefined {
  const cells = region.minimumCellSize_cells;
  return cells === 0.5 ? 2 : cells === 0.25 ? 4 : undefined;
}

/** The scene's detail regions (sub-cell minimum), in authored order. */
export function sceneDetailRegions(scene: SceneDescription): readonly FluidRefinementRegion[] {
  return sceneRefinementRegions(scene).filter(region => refinementRegionDetailFactor(region) !== undefined);
}

/** Why a method other than the brick engine cannot run this scene's detail regions (undefined: it has none). */
export function detailRegionRefusal(scene: SceneDescription, method: string): string | undefined {
  const authored = sceneDetailRegions(scene).length, automatic = scene.fluid?.automaticDetail !== undefined, skin = scene.fluid?.particleSkin !== undefined;
  if (authored === 0 && !automatic && !skin) return undefined;
  if (authored === 0 && !automatic) return `${method} cannot draw the particle skin; only the brick NB-FLIP engine draws it`;
  return `${method} cannot run sub-cell detail regions (${authored ? `${authored} authored` : "automatic detail"}); only the brick NB-FLIP engine nests detail engines`;
}

/** The one rule a region can express today. */
export const REFINEMENT_REGION_RULES = Object.freeze([
  {
    id: "minimum-cell-size" as const,
    // The label is the value shown beside MEANS on a narrow column, so it is a
    // word rather than a phrase; the sentence it stands for is the hint.
    label: "Bounds",
    hint: "Choose the smallest allowed pressure cell and, optionally, the largest. Equal bounds hold fully contained leaves at one tier.",
  },
]);

export type RefinementRegionRule = (typeof REFINEMENT_REGION_RULES)[number]["id"];

/**
 * What the *next* refinement box drawn will carry, before there is a box.
 *
 * The 2-D advance lab had this and the studio did not, which is the whole of
 * why drawing a region in 3-D always produced the same bound: the studio's
 * draw read `DEFAULT_REFINEMENT_REGION_CELL_SIZE` and had nowhere to put a
 * different answer. It is one field rather than a component's state because
 * both hosts' draw commit reads it — `regionFromDraw` in
 * `lib/features/refinement-region/policy.ts` is handed this record — and a
 * chooser owning its own copy would be a bound the release could not see.
 *
 * `cellSize_cells` is **absent until the reader chooses one**, and absence
 * means the host's own default (`RegionSpace.defaultCellSize_cells`). The two
 * hosts ship different defaults for good reasons — the studio's 8 is a brick,
 * the lab's 2 is two rungs off its four-rung ladder — and a single number here
 * would have silently moved one of them. Once a reader picks, the pick is
 * theirs on either host.
 *
 * Not serialized: it describes the next gesture, not the document, and a link
 * that reopened someone else's pending choice would be stating a bound nobody
 * on this end asked for.
 */
export interface RegionDraft {
  /** Absent until chosen: the host's own default stands. */
  readonly cellSize_cells?: number;
  readonly rule: RefinementRegionRule;
  /**
   * Whether the box drawn next is held at one tier — a ceiling equal to its
   * floor — rather than carrying a floor alone.
   */
  readonly holdAtOneTier: boolean;
}

export const DEFAULT_REGION_DRAFT: RegionDraft =
  Object.freeze({ rule: "minimum-cell-size" as const, holdAtOneTier: false });


/** Round a requested cell-size bound down onto the dyadic ladder above. */
export function clampRefinementRegionCellSize(requested: number): number {
  if (!Number.isFinite(requested)) return DEFAULT_REFINEMENT_REGION_CELL_SIZE;
  let chosen = REFINEMENT_REGION_CELL_SIZES[0]!;
  for (const size of REFINEMENT_REGION_CELL_SIZES) {
    if (size <= requested + 1e-9) chosen = size;
  }
  return chosen;
}

/** The scene's regions, bounded by what the uniform tail can carry. */
export function sceneRefinementRegions(
  scene: SceneDescription,
): readonly FluidRefinementRegion[] {
  const authored = scene.fluid?.refinementRegions;
  if (!authored || authored.length === 0) return [];
  return authored.slice(0, OCTREE_REFINEMENT_REGION_CAPACITY);
}

/** Last authored keyframe at the accepted simulation time. Omission leaves live regions alone. */
export function refinementKeyframeAt(scene: SceneDescription, time_s: number) {
  return scene.fluid.refinementKeyframes?.findLast(frame => frame.time_s <= time_s + 1e-9);
}

/** An id no existing region uses, stable and readable in a saved document. */
export function nextRefinementRegionId(scene: SceneDescription): string {
  const taken = new Set(sceneRefinementRegions(scene).map((region) => region.id));
  for (let index = 1; ; index += 1) {
    const id = `region-${index}`;
    if (!taken.has(id)) return id;
  }
}

/** Per-axis world size of a finest cell, and where cell (0,0,0) starts. */
export interface RefinementRegionLattice {
  readonly dimensions: readonly [number, number, number];
  readonly cellSize_m: readonly [number, number, number];
  readonly origin_m: Vec3;
}

/**
 * The lattice a region's bounds are measured against.
 *
 * The same rounding the solver performs, through `scene-lattice.ts`, because a
 * region that spoke a different cell size than the octree would name boxes the
 * refinement gate does not agree with.
 */
export function refinementRegionLattice(scene: SceneDescription): RefinementRegionLattice {
  const dimensions = sceneLatticeDimensions(scene);
  const c = scene.container;
  return {
    dimensions,
    cellSize_m: sceneCellSizes_m(scene),
    origin_m: { x: -0.5 * c.width_m, y: 0, z: -0.5 * c.depth_m },
  };
}

/**
 * The region lattice as a fluid solver stores it: the same cell size over its
 * box (`sceneFluidBox`), from the box's low corner. For a container with
 * walls that is the container's origin over the whole pages its cells round
 * up to; an open world's box is its liquid's. A region is still authored,
 * snapped and measured against `refinementRegionLattice`, the container's own.
 */
export function fluidRegionLattice(scene: SceneDescription): RefinementRegionLattice {
  const container = refinementRegionLattice(scene), box = sceneFluidBox(scene), o = container.origin_m, h = container.cellSize_m;
  return { ...container, dimensions: box.cells,
    origin_m: { x: o.x + box.low[0] * h[0], y: o.y + box.low[1] * h[1], z: o.z + box.low[2] * h[2] } };
}

/** A region's world box in cell coordinates, clamped to the lattice. */
export function refinementRegionCellBounds(
  region: FluidRefinementRegion,
  lattice: RefinementRegionLattice,
): { readonly min: readonly [number, number, number]; readonly max: readonly [number, number, number] } {
  const axes = ["x", "y", "z"] as const;
  const toCells = (point: Vec3, axis: 0 | 1 | 2) =>
    (point[axes[axis]!] - lattice.origin_m[axes[axis]!]) / lattice.cellSize_m[axis]!;
  const clamp = (value: number, axis: 0 | 1 | 2) =>
    Math.max(0, Math.min(lattice.dimensions[axis]!, value));
  return {
    min: [clamp(toCells(region.min_m, 0), 0), clamp(toCells(region.min_m, 1), 1), clamp(toCells(region.min_m, 2), 2)],
    max: [clamp(toCells(region.max_m, 0), 0), clamp(toCells(region.max_m, 1), 1), clamp(toCells(region.max_m, 2), 2)],
  };
}

/** Errors `validateScene` reports for the authored regions. */
export function validateRefinementRegions(
  regions: readonly FluidRefinementRegion[] | undefined,
  container: SceneDescription["container"],
): string[] {
  if (!regions) return [];
  const errors: string[] = [];
  if (!Array.isArray(regions)) return ["Fluid refinement regions must be an array"];
  if (regions.length > OCTREE_REFINEMENT_REGION_CAPACITY) {
    errors.push(`At most ${OCTREE_REFINEMENT_REGION_CAPACITY} fluid refinement regions are supported`);
  }
  const seen = new Set<string>();
  for (const [index, region] of regions.entries()) {
    const where = `Fluid refinement region ${region?.id ?? index}`;
    if (!region?.id?.trim()) errors.push(`${where} requires an id`);
    else if (seen.has(region.id)) errors.push(`${where} has a duplicate id`);
    else seen.add(region.id);
    if (region?.rule !== "minimum-cell-size") errors.push(`${where} has an unsupported rule`);
    const min = region?.min_m, max = region?.max_m;
    if (![min?.x, min?.y, min?.z, max?.x, max?.y, max?.z].every(Number.isFinite)) {
      errors.push(`${where} bounds must be finite`);
    } else if (!(min!.x < max!.x && min!.y < max!.y && min!.z < max!.z)) {
      errors.push(`${where} must have positive extent`);
    } else if (max!.x < -container.width_m / 2 || min!.x > container.width_m / 2
      || max!.y < 0 || min!.y > container.height_m
      || max!.z < -container.depth_m / 2 || min!.z > container.depth_m / 2) {
      errors.push(`${where} must overlap the container`);
    }
    if (!REFINEMENT_REGION_CELL_SIZES.includes(region?.minimumCellSize_cells)) {
      errors.push(`${where} minimum cell size must be one of ${REFINEMENT_REGION_CELL_SIZES.join(", ")} cells`);
    }
    if (region?.maximumCellSize_cells !== undefined
      && !REFINEMENT_REGION_CELL_SIZES.includes(region.maximumCellSize_cells)) {
      errors.push(`${where} maximum cell size must be one of ${REFINEMENT_REGION_CELL_SIZES.join(", ")} cells`);
    } else if (region?.maximumCellSize_cells !== undefined
      && region.maximumCellSize_cells < region.minimumCellSize_cells) {
      errors.push(`${where} maximum cell size must not be smaller than its minimum cell size`);
    }
  }
  return errors;
}
