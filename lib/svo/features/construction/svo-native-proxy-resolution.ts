import type { SparseSceneAxisAlignedBounds } from "../../../core/webgpu-sparse-scene-proxies";

/**
 * Samples of a native asset proxy per cell of the asset's own volume.
 *
 * A sampled volume is trilinear on its own lattice, so voxels finer than a
 * quarter of that cell resample a field that has nothing left to resolve.
 */
export const SVO_NATIVE_PROXY_SAMPLES_PER_CELL = 4;

/**
 * Levels a native proxy leaf may stand above the finest: the dual-grid
 * transition encoding's 4:1 bound, the same bound the flat-set and native
 * proofs in `svo-buried-solid.ts` keep.
 */
export const SVO_NATIVE_PROXY_MAXIMUM_COARSENING = 2;

/** A static sampled volume whose own surface is drawn natively. */
export interface SvoNativeProxySource extends SparseSceneAxisAlignedBounds {
  /** The asset volume's cell, in metres. */
  readonly cellSize_m: number;
  /** Conservative overlap with the asset's stored bricks; absent means its bounds. */
  readonly intersectsSupport?: (minimum: readonly number[], maximum: readonly number[]) => boolean;
}

export interface SvoNativeProxyResolutionOptions {
  readonly natives: readonly SvoNativeProxySource[];
  /** Every other source of voxels or refinement: their nodes stay on the requested lattice. */
  readonly blockers: readonly SparseSceneAxisAlignedBounds[];
  readonly worldOrigin_m: readonly number[];
  readonly nodeEdge_m: readonly (readonly number[])[];
  readonly brickSize: number;
  readonly maximumDepth: number;
}

/**
 * Whether a node's voxels already resolve every surface that can reach it.
 *
 * Native sampled surfaces are drawn from their own geometry: the voxel mesh
 * rejects their faces (`svo-surface-mesh.ts`), so their voxels serve only as
 * the occupancy, lighting and shadow proxy. On a dual-grid world every claimed
 * node otherwise descends to the finest lattice, which for a coarse backdrop
 * volume (a 38.9 m ridge baked at 286 mm) spends hundreds of thousands of
 * finest leaves resampling a field 11x coarser than they are.
 *
 * True only when the node and its two-fit-cell apron touch native sources
 * and nothing else, its voxels sample each touching source at least
 * `SVO_NATIVE_PROXY_SAMPLES_PER_CELL` times per asset cell, and it is within
 * `SVO_NATIVE_PROXY_MAXIMUM_COARSENING` levels of the finest. A node no native
 * source reaches is never resolved here: whatever claimed it decides.
 */
export function svoNativeProxyResolution(options: SvoNativeProxyResolutionOptions):
  ((level: number, coordinate: { x: number; y: number; z: number }) => boolean) | undefined {
  const { natives, blockers, worldOrigin_m: origin, nodeEdge_m, brickSize, maximumDepth } = options;
  // The voxel a source resolves: anything finer resamples its own lattice.
  const resolves = (cellSize_m: number) => cellSize_m / SVO_NATIVE_PROXY_SAMPLES_PER_CELL * (1 + 1e-9);
  const coarsestCell = Math.max(0, ...natives.map(native => native.cellSize_m));
  const finestVoxel = Math.max(...nodeEdge_m[maximumDepth]!) / brickSize;
  // No source coarse enough to spare even one level: nothing to decide.
  if (!natives.length || 2 * finestVoxel > resolves(coarsestCell)) return undefined;
  // Bin both lists on the coarsest level the rule can answer, so a node tests
  // only the sources near it, not every primitive in the scene.
  const binLevel = Math.max(0, maximumDepth - SVO_NATIVE_PROXY_MAXIMUM_COARSENING);
  const bin = nodeEdge_m[binLevel]!;
  // Sixteen bits an axis around the origin stay exact in a double.
  const key = (x: number, y: number, z: number) => ((x + 32768) * 65536 + (y + 32768)) * 65536 + (z + 32768);
  const binRange = (minimum: readonly number[], maximum: readonly number[]) => [0, 1, 2].map(axis => [
    Math.floor((minimum[axis]! - origin[axis]!) / bin[axis]!), Math.floor((maximum[axis]! - origin[axis]!) / bin[axis]!)]) as [number, number][];
  const index = <T extends SparseSceneAxisAlignedBounds>(items: readonly T[]) => {
    const bins = new Map<number, T[]>(), unbounded: T[] = [];
    for (const item of items) {
      const range = binRange(item.minimum, item.maximum);
      // A source larger than the world is listed once and tested everywhere.
      if (range.reduce((count, [low, high]) => count * (high - low + 1), 1) > 4096) { unbounded.push(item); continue; }
      for (let z = range[2][0]; z <= range[2][1]; z++) for (let y = range[1][0]; y <= range[1][1]; y++)
        for (let x = range[0][0]; x <= range[0][1]; x++) {
          const at = key(x, y, z); let list = bins.get(at);
          if (!list) bins.set(at, list = []);
          list.push(item);
        }
    }
    return { bins, unbounded };
  };
  const nativeIndex = index(natives), blockerIndex = index(blockers);
  const overlaps = (item: SparseSceneAxisAlignedBounds, minimum: readonly number[], maximum: readonly number[]) =>
    item.minimum.every((value, axis) => value <= maximum[axis]!) && item.maximum.every((value, axis) => value >= minimum[axis]!);
  const near = <T extends SparseSceneAxisAlignedBounds>(indexed: { bins: Map<number, T[]>; unbounded: T[] },
    minimum: readonly number[], maximum: readonly number[], visit: (item: T) => boolean): boolean => {
    for (const item of indexed.unbounded) if (visit(item)) return true;
    const range = binRange(minimum, maximum);
    for (let z = range[2][0]; z <= range[2][1]; z++) for (let y = range[1][0]; y <= range[1][1]; y++)
      for (let x = range[0][0]; x <= range[0][1]; x++) {
        for (const item of indexed.bins.get(key(x, y, z)) ?? []) if (visit(item)) return true;
      }
    return false;
  };
  return (level, coordinate) => {
    if (level >= maximumDepth || level < maximumDepth - SVO_NATIVE_PROXY_MAXIMUM_COARSENING) return false;
    const edge = nodeEdge_m[level]!, voxel = Math.max(...edge) / brickSize;
    if (voxel > resolves(coarsestCell)) return false;
    const p = [coordinate.x, coordinate.y, coordinate.z];
    // Two fit cells: the dual grid's halo and its fitted-vertex stencil.
    const minimum = p.map((value, axis) => origin[axis]! + value * edge[axis]! - 2 * edge[axis]! / brickSize);
    const maximum = p.map((value, axis) => origin[axis]! + (value + 1) * edge[axis]! + 2 * edge[axis]! / brickSize);
    if (near(blockerIndex, minimum, maximum, blocker => overlaps(blocker, minimum, maximum))) return false;
    let touched = false, resolved = true;
    near(nativeIndex, minimum, maximum, native => {
      if (!overlaps(native, minimum, maximum) || !(native.intersectsSupport?.(minimum, maximum) ?? true)) return false;
      touched = true;
      if (voxel > resolves(native.cellSize_m)) { resolved = false; return true; }
      return false;
    });
    return touched && resolved;
  };
}
