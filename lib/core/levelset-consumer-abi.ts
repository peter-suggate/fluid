/**
 * Consumer-facing ABIs for the level-set and topology publications.
 *
 * The renderer, the water pipeline and the technique overlays all read GPU
 * buffers a solver publishes. What they need is the *shape* of those
 * publications — which buffer holds what, at which stride — not the machinery
 * that fills them. Keeping the shapes here means a consumer names a
 * publication without importing the solver that produces it, which is what
 * stops the render graph from reaching the whole octree implementation.
 *
 * Nothing here allocates, binds or dispatches: these are descriptions.
 */
import type { FineLevelSetBrickPlan } from "./fine-levelset-brick-abi";

/** GPU-resident authority for one domain-global fine level-set generation. */
export interface WebGPUFineLevelSetBrickSource {
  /** Target presentation subdivisions per accepted surface-cell edge. */
  surfaceMeshRefinement?: 1 | 2 | 4;
  plan: FineLevelSetBrickPlan;
  generation: number;
  generationSlot: 0 | 1;
  params: GPUBuffer;
  metadata: GPUBuffer;
  worklist: GPUBuffer;
  /** Authoritative 256-byte B4 pages: one packed u32 per sample. */
  samples: GPUBuffer;
  workA: GPUBuffer;
  workB: GPUBuffer;
  /**
   * Transactional copy of the last published signed phi. Topology rollback
   * must not alias either work buffer: transport uses workA and the Section 5
   * JFA-CPT uses both work channels for closest-point ping-pong.
   */
  rollbackSamples: GPUBuffer;
  /** GPU-published compact coarse-octree phi directory used outside fine validity. */
  coarsePhiDirectory?: GPUBuffer;
  coarsePhiRowCapacity?: number;
  /** Publication provenance; consumers use topology control only to validate coarse/fine epoch pairing. */
  topologyControl?: GPUBuffer;
  /** Diagnostic-only seed transaction control. */
  seedControl?: GPUBuffer;
  /**
   * Optional FPP1 transactional publication receipt. Consumers which opt in
   * must require `executionComplete`, a zero fault, and a generation receipt
   * matching the accepted generation before treating newly activated pages as
   * visible. The page metadata generation remains the per-page fail-closed
   * gate used by existing consumers.
   */
  presentationControl?: GPUBufferBinding;
}

/**
 * One compact coarse-octree phi row: `{phi, minimumPhi, maximumPhi, flags}`.
 *
 * The interval is not a volume fraction. It conservatively records the fine
 * signed-distance extrema the row was restricted from, so a consumer can tell
 * "this leaf definitely contains the interface" from "this leaf is deep
 * liquid" without the fine band being resident — and so restricting a thin
 * sheet cannot erase its zero crossing.
 */
export const OCTREE_COARSE_PHI_BYTES = 16;

/**
 * Flag bits in the fourth word of a coarse phi row.
 *
 * `valid` alone is not enough to sample: a row may be valid and non-finite
 * while its distance is still being swept, which is why `finite` is a separate
 * bit rather than an implication. Consumers that read only `valid` sampled
 * infinities into the surface for the life of the early fine-band work.
 */
export const OCTREE_COARSE_PHI_FLAG = Object.freeze({
  valid: 1 << 0,
  correctedFromFine: 1 << 1,
  containsInterface: 1 << 2,
  finite: 1 << 3,
} as const);

/** DenseLevelSetVolumeConsumerSource.surfaceBlocks: block entries an indirect row (eight workgroups each, so a row's x
 * stays under the 65535 dispatch limit), and the header words before the entries. */
export const SURFACE_BLOCK_FOLD = 8191;
export const SURFACE_BLOCK_HEADER_WORDS = 4;
/** A brick source's surface blocks (BrickPresentation) for the surface LOD: past its `capacity` keys, a second header
 * (the coarse list's indirect dispatch: 64-lane workgroups of eight coarse blocks, x at most SURFACE_BLOCK_FOLD;
 * word 3 the count) and then the coarse blocks, two words each (the key, without bit 30, and its 27-bit coarse mask);
 * then a third header (the wall list's dispatch, the keys' own: eight workgroups a block) and the listed blocks on an
 * x or z halo plane, a key each (the wall caps). The buffer holds surfaceBlockWords(capacity) words; the water reads
 * capacity back from its length (surfaceBlockCapacity). */
export const surfaceBlockWords = (capacity: number) => 3 * SURFACE_BLOCK_HEADER_WORDS + 4 * capacity;
export const surfaceBlockCapacity = (words: number) => (words - 3 * SURFACE_BLOCK_HEADER_WORDS) / 4;
export const surfaceCoarseHeader = (capacity: number) => SURFACE_BLOCK_HEADER_WORDS + capacity;
export const surfaceWallHeader = (capacity: number) => 2 * SURFACE_BLOCK_HEADER_WORDS + 3 * capacity;

/** Compact background-octree phi presented without any Section-5 fine band. */
export interface CoarseLevelSetConsumerSource {
  readonly kind: "coarse-levelset-sampling";
  readonly directory: GPUBufferBinding;
  readonly control: GPUBufferBinding;
  /** Optional affine gradient `{xyz, valid}` for each directory row. */
  readonly gradients?: GPUBufferBinding;
  readonly rowCapacity: number;
  readonly sampleDimensions: readonly [number, number, number];
  readonly physicalCellSize: number;
  readonly domainOrigin: readonly [number, number, number];
  readonly generation: number;
}

export interface OctreeTechniqueDebugSource {
  readonly leaves: GPUBufferBinding;
  readonly topologyMetrics: GPUBufferBinding;
  readonly catalogEntryHeaders: GPUBufferBinding;
  readonly catalogFaces: GPUBufferBinding;
  readonly tetrahedronHeaders: GPUBufferBinding;
  readonly tetrahedra: GPUBufferBinding;
  readonly tetrahedronVertices: GPUBufferBinding;
  readonly structuredAuthority: GPUBufferBinding;
  readonly structuredParams: GPUBufferBinding;
  readonly structuredRowGeometry: GPUBufferBinding;
  readonly structuredRowVelocities: GPUBufferBinding;
  readonly structuredControl: GPUBufferBinding;
  /**
   * Accepted Losasso adaptive leaf graph and its nodal velocity field.
   *
   * The velocity-arrow overlay deliberately reads this graph directly: each
   * 64-byte leaf record names its eight corner nodes, and bank zero of the
   * nodal arena is the accepted velocity publication. Keeping the source
   * optional makes the view fail closed while the factor-one adaptive path is
   * not active instead of falling back to the legacy structured field.
   */
  readonly losassoAdaptiveVelocity?: {
    readonly control: GPUBufferBinding;
    readonly leaves: GPUBufferBinding;
    readonly nodalVelocity: GPUBufferBinding;
    /** Current accepted per-leaf `{centre,min,max,flags}` signed distance. */
    readonly phiControl: GPUBufferBinding;
    readonly rowPhi: GPUBufferBinding;
    /** The air-side reach used by the velocity extension itself, in metres. */
    readonly extensionReach_m: number;
  };
  /** Current compact pressure potential, selected from the live ping-pong bank. */
  readonly pressure: GPUBufferBinding;
  /** Published pressure rows; diagonal and RHS stay live entirely on GPU. */
  readonly leafHeaders: GPUBufferBinding;
  /**
   * One `{phi, minimumPhi, maximumPhi, flags}` per compact row: the Section 5
   * correction as the pressure solve receives it.
   *
   * This is the single number the whole fine band exists to deliver — the free
   * surface condition of section 4.1 is built from phi at cell centres — so the
   * cell trace reads it to explain a row's diagonal rather than reporting the
   * diagonal as a bare float. Optional because a scene may run before the
   * coarse level set publishes; zero flags then mean "never corrected", which
   * is itself worth showing.
   */
  readonly coarsePhi?: GPUBufferBinding;
  /**
   * Optional live topology-rebuild publication.  The overlay expands its
   * active/retired compact tile worklist into a tiny GPU-only membership mask
   * before drawing; no list is copied or interpreted on the CPU.
   */
  readonly topologyLifecycle?: {
    readonly tileWorklist: GPUBufferBinding;
    readonly tileDimensions: readonly [number, number, number];
    readonly tileSizeCells: number;
    readonly tileCapacity: number;
  };
  /**
   * Current Section 5 sparse fine-level-set generation and its transactional
   * controls.  The overlay hashes positions into this publication exactly as
   * a consumer does, exposing missing/coarse fallback, support, interface,
   * frontier and failed/stale publication states without readback.
   */
  readonly fineBandLifecycle?: {
    readonly params: GPUBufferBinding;
    readonly metadata: GPUBufferBinding;
    readonly worklist: GPUBufferBinding;
    /** Packed persistent flags and binary16 signed-distance samples. */
    readonly samples: GPUBufferBinding;
    readonly topologyControl: GPUBufferBinding;
    readonly redistanceControl: GPUBufferBinding;
    /**
     * Resolved closest-point seed per sample, left resident by the redistance
     * commit. Reading it is what lets the flood-provenance view draw where each
     * sample's distance came from without instrumenting the flood.
     */
    readonly seeds: GPUBufferBinding;
    /**
     * The coupled authored half-widths, in finest octree cells, so the overlay
     * can draw the master pressure reach against the surface band's actual
     * derived residency. Keeping both values explicit also exposes diagnostic
     * fine-only fault injection without making it a product control.
     */
    readonly bands: {
      /** Authored pressure refinement half-width, in finest octree cells. */
      readonly pressureBandCells: number;
      /** Authored surface-tracking half-width, in finest octree cells. */
      readonly surfaceBandCells: number;
      /** Planner output: the width Section 5 transport actually moves, in fine cells. */
      readonly transportBandFineCells: number;
      /** Planner output: the width redistance leaves valid, in fine cells. */
      readonly redistanceBandFineCells: number;
      /**
       * The JFA ladder the last redistance encode emitted. The provenance view
       * bins each sample by the leading passes whose combined reach covers its
       * hop, so the colours name passes of the schedule that actually ran.
       */
      readonly ladderStrides: readonly number[];
    };
  };
  /**
   * Finest-grid shape and compact row capacity. The blast-radius cone floods the
   * level-0 row graph through the owner map, so it needs the extent of that map
   * and the size of the row field it writes.
   */
  readonly pressureRows: {
    readonly dimensions: readonly [number, number, number];
    readonly rowCapacity: number;
  };
  readonly generation: number;
}

/** Stable dense authority for the combined V/K fill and independent phi contour.
 *
 * With `mixedOwnership` the fields, and the solver's other h fields
 * (`volumeTexture`, `surfaceFieldTexture`, `velocityTexture`), may be packed:
 * a 4h base block with an h store beside it that holds the texels of h tiles
 * only, so a texture's extent is not the lattice and a texel is addressed
 * through the lattice address functions. The ownership buffer ends with the
 * detail table that names the placement (uniform-detail-abi.ts). A
 * consumer then
 *   - binds `mixedOwnership`, includes `uniformDetailRuntimeWGSL` (directly or
 *     through `uniformMixedPresentationWGSL`) and calls `udrInit()` first in
 *     every entry point that reads a field;
 *   - binds, beside a cell or face field, its base block
 *     (`uniformDetailBaseOf(texture)`: the 4h values at every capacity; the
 *     field's texture then holds the texels of h tiles only);
 *   - loads through the accessor of the field's class: `udrLoadCell` (volume,
 *     surface field, open fraction), `udrLoadFace` (velocity),
 *     `udrStoredVertex` (vertex phi of an h tile), or the mixed samplers
 *     built on them, and never samples a field with a sampler;
 *   - takes the lattice from `udrCellDims`/`udrVertexDims`/`umDimensions()` or
 *     its own uniform, never from `textureDimensions`;
 *   - rebinds (the base block with it) when a field's GPUTexture changes:
 *     the storage reallocates a field's texture when its h store appears,
 *     grows or goes.
 * Without `mixedOwnership` (and under identity storage) the accessors are the
 * raw loads. */
/** Fixed geometric support of a liquid level set. These are the solver's
 * obstacle resources, independent of fluid h/4h ownership. */
export interface LevelSetSolidBoundarySource {
  /** Exact local subtractions shared with native rigid collision. */
  readonly bodyCuts?: GPUTexture;
  readonly params: GPUBufferBinding;
  readonly mask: GPUBufferBinding;
  readonly terrain: GPUTexture;
  readonly bodies: GPUBufferBinding;
  readonly analyticTerrain: GPUBufferBinding;
}

/**
 * A brick presentation's surface LOD claims (brickPhi.lod). A consumer that contours the presented vertices claims
 * true where it contours the surface LOD's coarse blocks from the C field and reads presented vertices only in h
 * blocks, false where it reads every listed block's vertices at h (no LOD, surface solids, count-only or QA scans).
 * The presentation stops presenting the bricks only coarse blocks read while every claim is true and at least one
 * exists; it walks every brick otherwise. A consumer releases its claim when it unbinds the source.
 */
export interface BrickPhiLodClaims { claim(owner: object, lod: boolean): void; release(owner: object): void }

export interface DenseLevelSetVolumeConsumerSource {
  /** Liquid phi is continued through obstacles for cut-cell pressure. The
   * physical liquid is its intersection with this independent open domain. */
  readonly solidBoundary?: LevelSetSolidBoundarySource;
  /** Bounded static voxel/field geometry. A new identity means that a local edit
   * changed the mask or its procedural samples. Dynamic bodies are independent. */
  readonly staticContourGeometry?: {
    readonly dimensions: readonly [number, number, number];
    /** Frequent contour samples near the authored liquid. Outside, use the sparse source directly. */
    readonly sampleRegion?: { readonly origin: number[]; readonly size: number[] };
  };
  /** Optional canonical h/4h ownership; no materialized fine expansion. Its
   * tail is the detail table of the packed fields. */
  readonly mixedOwnership?: GPUBufferBinding;
  /** Page pool block count, including AIR and SOLID sentinels. */
  readonly mixedBlocks?: number;
  /** Solver params prefix: grid, cell size, current GPU frame origin (three vec4f). */
  readonly mixedFrame?: GPUBufferBinding;
  /** Accepted pressure and its liquid authority, indexed by the pressure
   * owners the solve ran on. The phi binding ends with the frame's stage
   * grids (lib/methods/uniform/uniform-stage-grids.ts), which name them. */
  readonly mixedPressure?: GPUBufferBinding;
  readonly mixedPressurePhi?: GPUBufferBinding;
  readonly mixedSupport?: GPUBufferBinding;
  /** The BULK16 slot store (uniform-bulk-pages.ts), where the solver has
   * one: its live slots' pages hold deep liquid and store no tiles, so the
   * window scan lists their surface windows from it. capacity: its slots. */
  readonly mixedBulkPages?: { readonly binding: GPUBufferBinding; readonly capacity: number };
  /** Shared vertices; logical dimensions are cell dimensions plus one on
   * every axis (vertex class when packed). Absent with `brickPhi`. */
  readonly vertexPhi?: GPUTexture;
  /** The brick presentation's sparse vertices (lib/methods/narrow-band/brick-present-phi.wgsl.ts), in place of a
   * `vertexPhi` texture: vertex v's phi (metres) is `brickPhiAt(v)` of `brickPhiWGSL` over these three buffers, bit
   * for bit the texel a dense copy would hold; `cells` the presented cells (the vertices are 0 .. cells on each axis,
   * far air beyond). The store's leading words carry the pools' layout, so one compiled consumer reads any engine.
   * Valid from one presented copy to the next (the solver presents after every step). */
  readonly brickPhi?: { readonly store: GPUBuffer; readonly dir: GPUBuffer; readonly pool: GPUBuffer; readonly cells: readonly [number, number, number]; readonly params: Uint32Array<ArrayBuffer>; readonly lod?: BrickPhiLodClaims };
  /** Contour this dense nodal field instead of the solver's cell-volume publication. */
  readonly contourVertexPhi?: boolean;
  /** The source publishes no cell volume (the brick presentation): a cell's liquid fraction is brickCellFill of
   * `vertexPhi` (brick-present-fill.wgsl.ts), its closed-cell rule read from the engine's directory and phi pool, and
   * a cell's open fraction is 1 inside the box (`params`' box rule), 0 past it. */
  readonly cellFill?: { readonly params: GPUBuffer; readonly dir: GPUBuffer; readonly pool: GPUBuffer };
  /** With `contourVertexPhi`: the 8^3 blocks of contour cubes (cube bases 8K..8K + 7) that may cross the contour of
   * `vertexPhi` as it now stands, a superset of those that do. Words 0..2 are the indirect dispatch of eight 4^3
   * workgroups a block (x at most 8 * SURFACE_BLOCK_FOLD, y the fold's rows), word 3 the count, then a block key
   * K.x | K.y << 10 | K.z << 20 an entry, in any order. The dense classifier then runs over the listed blocks only,
   * each cube's corners and test exactly the full scan's, so the crossing cubes are the same set. */
  readonly surfaceBlocks?: GPUBuffer;
  /** The extracted mesh's vertex capacity, fixed for the source's life (its scene's measured peak with headroom; no
   * runtime growth). Absent: the renderer's grid rule (surfaceVertexCapacity). Overflow stays an error. */
  readonly surfaceVertexCapacity?: number;
  /** The 4h vertex base: an r32float holding phi at lattice vertex 4g at
   * texel `umWideVertexTexel(g)` (a 9^3 block per page: its extent is not
   * the lattice), current for every tile corner at each published revision.
   * Present with `mixedOwnership`: a
   * consumer loads a 4h owner's corners from it and an h tile's vertices
   * (its corners included) from the detail field
   * (`uniformMixedPresentationWGSL`). */
  readonly coarseVertexPhi?: GPUTexture;
  /** The h vertex field (`vertexPhi`) while the solver holds capacity for h
   * tiles; absent at zero capacity, when no tile is at h: the same consumer
   * shader then loads nothing from its detail binding, which may be any
   * texture. The source object
   * changes identity when this appears or goes: rebind. */
  readonly detailVertexPhi?: GPUTexture;
  /** Final open cell fraction K/|cell|, including static and moving solids
   * (cell class when packed). Absent with `cellFill`, which gives it on the fly. */
  readonly openFraction?: GPUTexture;
  readonly cellSize_m: readonly [number, number, number];
}
