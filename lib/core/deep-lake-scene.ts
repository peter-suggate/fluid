import { cloneScene, defaultScene, type CameraState, type SceneDescription } from "./model";
import { LATTICE_PAGE_CELLS } from "./scene-lattice-dimensions";

/** The deep-lake scaling family (lane L, 2026-11-29): the same deep water at 1x, 4x and 16x plan area. Under an
 * engine whose cost follows the surface, step time grows about 4x a size; under one whose cost follows the volume it
 * grows faster once the deep pages outnumber the surface's. The family measures that slope. */
export const DEEP_LAKE_SIZES = [1, 4, 16] as const;
export type DeepLakeSize = typeof DEEP_LAKE_SIZES[number];
/** The sizes in the catalog. The 16x lake (1024 x 256 x 1024 cells) runs (its pressure top has nine levels,
 * pressure-mgpcg.ts mgTop; 600 steps without a FAIL latch, lane L2 2026-11-29), and since the boot claims h only
 * where the 4h surface misfits (bootTieredSet) its buffers are about 5 GB (12.7 GB with the whole band). It stays a probe
 * size (createDeepLakeScene(16)): its CPU setup takes minutes, too long for the catalog's setup tests. */
export const DEEP_LAKE_CATALOG_SIZES = [1, 4] as const;
export const deepLakeId = (size: DeepLakeSize) => `deep-lake-${size}x`;
export const DEEP_LAKE_CELL_M = 0.05;
/** Liquid page layers, the top one holding the surface `DEEP_LAKE_SURFACE_CELLS` cells up (the bulk tank's rule):
 * every layer below the top is deep interior at a two-tile margin. */
export const DEEP_LAKE_LIQUID_LAYERS = 6;
export const DEEP_LAKE_SURFACE_CELLS = 24;
/** The 1x lake's pages a side; the plan grows by `sqrt(size)` an axis. */
export const DEEP_LAKE_BASE_PAGES = 8;
/** The swell: a cosine surface one cell high, the same wavelength at every size (so it is the same swell per area). */
export const DEEP_LAKE_SWELL_AMPLITUDE_M = DEEP_LAKE_CELL_M;
export const DEEP_LAKE_SWELL_WAVELENGTH_M = 4 * LATTICE_PAGE_CELLS * DEEP_LAKE_CELL_M;
/** The one local energetic event: a ball of water falling into the lake's middle, the same at every size. */
export const DEEP_LAKE_DROP_RADIUS_M = 0.3;
export const DEEP_LAKE_DROP_HEIGHT_M = 0.6;

/** Brick engine pools from the measured 20 s peaks (2026-11-29, lanes L and L2). f is the tiered boot's candidate list,
 * rounded up to 64: its F bricks (the surface band where the 4h surface misfits the initial φ, bootTieredSet's shape
 * test, and its ring) plus its page-only keys, 2563 + 518 at 1x, 5049 + 2030 at 4x, 10021 + 8030 at 16x (the whole
 * band's were 4627 + 485, 17785 + 1765, 69829 + 6725). Every later step stays far under it (at most 190 F after step
 * 1: the drop's splash; none after step 150). c is 1.25x the peak (611, 2207, 8375: the boot's, the run's is flat);
 * particles 1.5x the peak (13136, 13313: the splash; 16x 13276, under the 4x's 19970). */
// mesh: the water mesh's vertices, the measured peak over the first 240 steps (the drop's splash) with 25% headroom
// (lane P1, 2026-12-01: 4x 3,911,298, 16x 11,060,946); the 1x lake's 1.54M fit the renderer's grid rule (2,097,152).
// present: the presentation's h blocks, the measured peak over the first 240 steps with 25% headroom (lane P2,
// 2026-12-01: 4x 31,691, 16x 104,521; 2 KiB each, 77 and 255 MiB); the 1x lake holds every vertex brick (31,581).
export const DEEP_LAKE_POOLS: Record<DeepLakeSize, { f: number; c: number; b: number; k: number; particles: number; mesh?: number; present?: number }> = {
  1: { f: 3136, c: 764, b: 16, k: 64, particles: 19_704 },
  4: { f: 7104, c: 2759, b: 16, k: 64, particles: 19_970, mesh: 4_890_000, present: 39_620 },
  16: { f: 18_112, c: 10_469, b: 16, k: 64, particles: 19_970, mesh: 13_830_000, present: 130_660 },
};

export function deepLakeCamera(size: DeepLakeSize): Partial<CameraState> {
  const span = Math.sqrt(size) * DEEP_LAKE_BASE_PAGES * LATTICE_PAGE_CELLS * DEEP_LAKE_CELL_M;
  return { distance_m: 1.2 * span, target_m: { x: 0, y: 4, z: 0 }, azimuth_rad: 0.5, elevation_rad: 0.35 };
}

/** A page-aligned open-topped box of deep calm water with a gentle swell and one falling ball of water. No solid
 * voxels, no terrain, no bodies, no refinement: the box's walls bound it. One air page layer sits above the liquid
 * (the drop starts in it) and the open top's headroom page above that. Pools are authored per size from the measured peaks (scenes.ts). */
export function createDeepLakeScene(size: DeepLakeSize): SceneDescription {
  if (!DEEP_LAKE_SIZES.includes(size)) throw new Error(`createDeepLakeScene: size must be one of ${DEEP_LAKE_SIZES.join(", ")} (got ${size})`);
  const P = LATTICE_PAGE_CELLS, h = DEEP_LAKE_CELL_M, page_m = P * h;
  const pages = DEEP_LAKE_BASE_PAGES * Math.sqrt(size);
  const scene = cloneScene(defaultScene);
  scene.sceneId = deepLakeId(size);
  scene.duration_s = 20;
  scene.container = {
    width_m: pages * page_m, height_m: (DEEP_LAKE_LIQUID_LAYERS + 1) * page_m, depth_m: pages * page_m,
    fillFraction: 0, top: "open", fluidWallMode: "free-slip",
  };
  scene.voxelDomain = { finestCellSize_m: h, brickSize_cells: 8 };
  scene.nominalResolution = { length_m: h };
  scene.rigidBodies = [];
  scene.solidVoxels = [];
  delete scene.terrain;
  delete scene.solidBoundary;
  const surface_m = ((DEEP_LAKE_LIQUID_LAYERS - 1) * P + DEEP_LAKE_SURFACE_CELLS) * h;
  scene.fluid = {
    density_kg_m3: 998.2, dynamicViscosity_Pa_s: 0,
    surfaceTension_N_m: 0, gravity_m_s2: { x: 0, y: -9.80665, z: 0 },
    initialCondition: "tank-fill", initialVelocity_m_s: { x: 0, y: 0, z: 0 },
    initialHeightField: {
      kind: "cosine", baseHeight_m: surface_m, amplitude_m: DEEP_LAKE_SWELL_AMPLITUDE_M,
      wavelength_m: DEEP_LAKE_SWELL_WAVELENGTH_M, originX_m: 0,
    },
    initialLiquidVolumes: [{ shape: "sphere", center_m: { x: 0.37 * page_m, y: surface_m + DEEP_LAKE_DROP_HEIGHT_M, z: 0.21 * page_m }, radius_m: DEEP_LAKE_DROP_RADIUS_M }],
  };
  scene.fluid.brickPools = DEEP_LAKE_POOLS[size];
  scene.numerics.fixedDt_s = scene.numerics.maxDt_s = 1 / 60;
  scene.surfaceStyle = "smooth";
  return scene;
}
