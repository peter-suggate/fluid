import { RigidCutRenderAtlas } from "./rigid-cut-render";
import { Compiled } from "./compiled";
import { StagedReadback } from "./staged-readback";
import { GPU_RIGID_BODY_CAPACITY } from "./rigid-capacity";
import { WATER_INTERFACE_DEPTH, waterInterfaceDepthWGSL } from "./water-interface-depth";
import { HdrLensBloom, DEFAULT_LENS_BLOOM_OPTIONS, resolveLensBloomOptions, type LensBloomOptions } from "./webgpu-lens-bloom";
import { waterCausticReceiverWGSL } from "./water-caustic-receiver.wgsl";
import { waterTransmissionWGSL } from "./water-transmission.wgsl";
import { waterInterfaceSamplingWGSL, waterRayExitWGSL } from "./water-interface-sampling.wgsl";
import { waterSolidContactWGSL } from "./water-solid-contact";
import { waterDielectricInterfaceWGSL } from "./water-dielectric-interface";
import { SKY_CAPTURE_BYTES, SKY_CAPTURE_FIELD, skyCaptureWords } from "./photographic-sky";
import { environmentCloudShader } from "../svo/features/radiance/svo-environment-lighting";
import { waterReflectionFilterWGSL } from "./water-reflection-filter.wgsl";
import {uniformSolidContourWGSL} from "../methods/uniform/uniform-solid-contour.wgsl";
import { createWaterReflectionWGSL } from "./water-reflection.wgsl";
import { waterReflectionBoundsWGSL } from "./water-reflection-bounds.wgsl";
import {UNIFORM_OPEN_WORLD_TERRAIN_PARAMS_BYTES} from "../methods/uniform/uniform-open-world-terrain";
import { uniformMixedPresentationWGSL } from "../methods/uniform/uniform-mixed-presentation.wgsl";
import { UNIFORM_PAGE_TABLE_WORDS, uniformBlockNeighbourWGSL } from "../methods/uniform/uniform-lattice-address";
import { bulk16LiveWGSL } from "../methods/uniform/uniform-bulk-pages";
import type { FluidSurfaceRenderMode, WaterReflectionMode } from "../features/surface-display/definition";
import { environmentShaderLibrary } from "./webgpu-environments";
import { advancePresentationClock, frameInterval_ms } from "./frame-pacing";
import type { SecondaryParticleRenderPipeline } from "./webgpu-secondary-particles";
import { ParticleWaterInterface } from "./webgpu-particle-water-interface";
import type { GPUFluidParticleSource } from "./webgpu-particle-overlay";
import type { GPUDetailSurface, GPUSolverInstance } from "./method-contract";
import {
  packWaterSceneOptics,
  resolveDisplayGrade,
  resolveWaterKeyLight,
  resolveWaterOptics,
  unifiedDisplayTransferShaderLibrary,
  unifiedLightingShaderLibrary,
  WATER_SCENE_OPTICS_BYTES,
  WATER_SCENE_OPTICS_FLOATS,
  WATER_SCENE_OPTICS_RECEIVER_FLOAT_OFFSET,
  waterSceneOpticsShaderLibrary,
  WATER_SKY_PATH_PER_DEPTH,
  WATER_SKY_TRANSMITTANCE,
  type WaterOpticsAuthoring,
  type WaterEnvironmentRadiance,
  type DisplayGradeAuthoring,
} from "./webgpu-lighting";
import { terrainContentStamp, terrainHeightAt, type TerrainDescription } from "./terrain";
import { fluidOnlyRigidSceneShader, rigidBodyRaymarchShaderLibrary } from "./webgpu-rigid-raymarch";
import { cameraApertureShaderLibrary } from "./webgpu-camera";
import { SIMPLE_WATER_MURK_LENGTH_FRACTION, simpleWaterShadingWGSL, type SimpleWaterInterfaces } from "./simple-water-shading";
import { SURFACE_BLOCK_FOLD, SURFACE_BLOCK_HEADER_WORDS, surfaceBlockCapacity, surfaceCoarseHeader, surfaceWallHeader, type BrickPhiLodClaims, type DenseLevelSetVolumeConsumerSource } from "./levelset-consumer-abi";
import { marchingCubesLookupWGSL } from "./marching-cubes-lookup.wgsl";
import { BRICK_PHI_KIND, brickPhiWGSL } from "../methods/narrow-band/brick-present-phi.wgsl";
import type { RenderFrameSeam } from "./render-frame-stages";
import type { FrameBandPartitioner } from "./webgpu-frame-band-sampler";
import { WATER_THIN_SHEET_DILATION, waterThinSheets } from "./water-thin-sheets";
import {
  disabledRenderStagesEqual,
  NO_DISABLED_RENDER_STAGES,
  type DisabledRenderStages,
} from "../svo/pipeline/render-stage-switches";

type FluidDomain = NonNullable<GPUSolverInstance["fluidDomain"]>;

/** Optional full-scene visibility provider, encoded after the water interfaces.
 * Input and output reflections are distinct to prevent a texture feedback loop. */
export type WaterWorldReflectionEncoder = (encoder: GPUCommandEncoder, inputs: {
  position: GPUTextureView; normal: GPUTextureView; dryScene: GPUTextureView;
  screenReflections: GPUTextureView; target: GPUTextureView; rayKind?: "transmission";
}) => boolean;

/**
 * Rasterized water presentation for the WebGPU renderer.
 *
 * The solver already owns the liquid volume.  This pipeline keeps that data on
 * the GPU and turns its 0.5 isosurface into triangles every frame.  The result
 * is rendered as a nearest front/back interval plus one depth-peeled interval,
 * which preserves transmission through folded sheets without scanning the
 * volume once per screen pixel.
 */

export function shouldUpdateWaterSurface(
  extractedRevision: number,
  latestRevision: number,
  lastExtractionAt_ms: number,
  now_ms: number,
  revisionCadenceBypass = false,
) {
  return extractedRevision < 0
    || (latestRevision !== extractedRevision
      && (revisionCadenceBypass
        || now_ms - lastExtractionAt_ms + 0.5 >= frameInterval_ms()));
}

/** Serializable caustic-receiver cache key shared with regression tests. */
export function causticReceiverContentKey(
  terrain: TerrainDescription | undefined,
  width: number,
  depth: number,
  contentStamp = terrainContentStamp(terrain),
): string {
  return terrain && width > 0 && depth > 0 ? `${width}x${depth}:${contentStamp}` : "";
}

/** Raster/body depth separation that activates the local implicit resolver. */
export const CONTACT_RESOLVE_BAND_CELLS = 1.5;

/** The rigid buffer this pipeline is handed uses the shared roster capacity; see `bodyBuffer`. */
export const RASTER_WATER_MAXIMUM_BODIES = GPU_RIGID_BODY_CAPACITY;

/**
 * The fluid-only backdrop.
 *
 * Linear counterpart of the studio's own ground (`--bg`, warmed): the viewport
 * is most of the window, so a teal backdrop here made the whole app read cold
 * no matter what the chrome around it did. Alpha is far depth, the dry-scene
 * attachment's convention (`resolvedDrySceneDepth`).
 */
const FLUID_ONLY_BACKGROUND: GPUColor = Object.freeze({ r: .0194, g: .0145, b: .0097, a: 65504 });

/**
 * Resolve one filtered sample from the additive caustic target.
 *
 * RGB is deposited energy and alpha is deposited coverage, so filtering across
 * a covered/uncovered edge produces premultiplied RGB.  Restore the uncovered
 * share to the neutral modulation (one) without normalizing genuine overlaps:
 * alpha above one means multiple bundles really did land on the same texel.
 * This CPU mirror keeps that distinction explicit for regression tests.
 */
export function resolvePremultipliedCausticSample(
  sampled: readonly [number, number, number, number],
  strength = 1,
): readonly [number, number, number] {
  const alpha = Math.max(0, sampled[3]);
  if (alpha <= 1e-4) return [1, 1, 1];
  const coverage = Math.min(alpha, 1);
  const resolvedStrength = Math.min(1, Math.max(0, strength));
  const resolveChannel = (channel: number) => {
    const deposited = Math.max(channel, 0) / Math.max(coverage, 1e-4);
    const modulation = 1 + (deposited - 1) * coverage;
    return 1 + (modulation - 1) * resolvedStrength;
  };
  return [resolveChannel(sampled[0]), resolveChannel(sampled[1]), resolveChannel(sampled[2])];
}

/** Placeholder for the absent mixed-topology buffer. */
export const WATER_DISABLED_STORAGE_BYTES = 64;

/** CPU mirror of the shader gate, kept explicit for regression tests. */
export function shouldResolveRigidContact(frontDepth: number, rigidDepth: number, cellSize: number, bodyCount: number) {
  return bodyCount > 0
    && Number.isFinite(frontDepth)
    && Number.isFinite(rigidDepth)
    && rigidDepth < 1e19
    && Math.abs(rigidDepth - frontDepth) <= CONTACT_RESOLVE_BAND_CELLS * Math.max(cellSize, 0);
}

export interface RasterWaterEncodeResult {
  surfaceUpdated: boolean;
  /** True only when this extraction copied a fresh, source-matched diagnostic receipt. */
  surfaceDiagnosticsCaptured: boolean;
}

export interface WaterSurfacePresentationDiagnostics {
  /** Presentation geometry only; this does not confer simulation authority on a fallback field. */
  readonly surfaceGeometrySource: WaterSurfaceGeometrySource;
  /** Per-pipeline frames rendered after a source receipt was available. */
  readonly sourceFrameCounts?: Readonly<Record<WaterSurfaceGeometrySource, number>>;
}

export interface WaterRenderDiagnostics extends WaterSurfacePresentationDiagnostics {
  readonly vertexCount: number;
  readonly activeCubeCount: number;
  readonly vertexAllocator: number;
}

export type WaterSurfaceGeometrySource = "empty" | "volume";

export function waterSurfaceGeometrySource(vertexCount: number): WaterSurfaceGeometrySource {
  return vertexCount > 0 ? "volume" : "empty";
}

/**
 * Encodes a complete replacement for the analytic dry-scene pass.
 *
 * A successful replacement may resolve into a different sampled texture (for
 * example temporal ping-pong history). The water composite consumes that view
 * directly, avoiding a full-frame alias-breaking copy back into `target`.
 */
export interface DrySceneReplacementResult {
  readonly encoded: true;
  readonly sampledTargetView: GPUTextureView;
}

/**
 * How this pipeline closes its own seams. Typed to the water pipeline's stages,
 * so it can neither misspell one nor close a stage another encoder owns.
 */
export type RenderPathTraceStage = RenderFrameSeam<"water">;

/**
 * The dry scene, encoded into this pipeline's own background attachment.
 *
 * It takes no seam: the replacement owns a different encoder's stages, and the
 * caller that supplies it already holds the seam for them. Forwarding one
 * through here would be this pipeline handing out a closer for stages it does
 * not own.
 */
export type DrySceneReplacementEncoder = (
  encoder: GPUCommandEncoder,
  target: GPUTexture | GPUTextureView,
) => DrySceneReplacementResult | false;

/** What to put behind raster water when no dry-scene encoder is requested. */
export type RasterWaterBackgroundMode = "require-dry-scene" | "clear";

/** How the extracted liquid surface is presented in the viewport. */

/**
 * Extraction is split into two GPU stages so the full-lattice sweep stays
 * lean. Classification kernels only load a cube's eight corners and append
 * surface-crossing cubes to a worklist; the triangle-emitting polygonise
 * kernel then runs over just those cubes via an indirect dispatch. Keeping
 * the heavy emission code out of the sweep kernels preserves their occupancy,
 * which is what hides the latency of the classification texture loads.
 */
export const EXTRACTION_POLYGONISE_WORKGROUP = 64;
const EXTRACTION_ORDER_WORKGROUP = 256;
/** The listed-window classify launch: this many workgroups share the list. */
export const EXTRACTION_WINDOW_WORKGROUPS = 4096;

/** The dense classify launch: `full` scans every cube of the (n+1)^3 lattice;
 * `windows` lists the 4^3 cube windows of the stored pages that the Uniform
 * Geometric 4h vertex base cannot prove empty and scans only those
 * (collectWindowsMain, extractWindowsMain). */
export type WaterSurfaceClassify = "full" | "windows" | "blocks";
const WATER_SURFACE_CLASSIFY_ENTRY: Record<WaterSurfaceClassify, string> = { full: "extractSharedMain", windows: "extractWindowsMain", blocks: "extractBlocksMain" };

/** Window-list bound: the address window's full scan or 9^3 windows per
 * storable block, whichever is smaller. Callers use the 2048-cell address
 * window, never the authored seed box: pages may leave that box. */
/** The most windows a BULK16 page lists (collectBulkWindowsMain): those of
 * [0, 8]^3 with a local 0 or 8 on some axis, 9^3 - 7^3. */
export const BULK16_WINDOWS_A_PAGE = 729 - 343;
export function surfaceWindowCapacity(nx: number, ny: number, nz: number, blocks: number) {
  return Math.min(Math.ceil((nx + 1) / 4) * Math.ceil((ny + 1) / 4) * Math.ceil((nz + 1) / 4), 729 * Math.max(blocks - 2, 0));
}

/** Vertex capacity from grid surface area (32 bytes per vertex, 64 MiB cap). */
export function surfaceVertexCapacity(nx: number, ny: number, nz: number) {
  const area = nx * ny + nx * nz + ny * nz;
  return Math.max(262_144, Math.min(2_097_152, area * 80));
}

/**
 * A surface-crossing cube always emits at least one triangle (three
 * vertices), so a worklist of capacity/3 entries can only clip on fields
 * that would clip the vertex buffer as well.
 */
export function activeCubeCapacity(maxVertices: number) {
  return Math.ceil(maxVertices / 3);
}

/** A separable quadratic B-spline and its analytic derivative: the 27 taps
 * reproduce affine gradients exactly at every subcell phase (including
 * anisotropic cells). The former truncated Gaussian derivative had periodic
 * axis-dependent variance, bending even plane normals. The first phi is a
 * constant reference, so constant fields cancel exactly without another load.
 * This only reconstructs optical normals; contour geometry and sampler
 * ownership remain unchanged. `sample` forms phi at lattice vertex q. */
const uniformNormalLoopWGSL = (sample: string, head = "let q=clamp(center+vec3i(ox,oy,oz),sampleLow,sampleHigh);") => `for(var oz=-1;oz<=1;oz+=1){for(var oy=-1;oy<=1;oy+=1){for(var ox=-1;ox<=1;ox+=1){
    ${head}
    let delta=vec3f(q)-x;
    let distance=abs(delta);let shoulder=max(vec3f(1.5)-distance,vec3f(0.0));
    let w=select(0.5*shoulder*shoulder,vec3f(0.75)-delta*delta,distance<=vec3f(0.5));
    let d=select(sign(delta)*shoulder,2.0*delta,distance<=vec3f(0.5));
    let weight=w.x*w.y*w.z;
    let derivativeWeight=vec3f(d.x*w.y*w.z,w.x*d.y*w.z,w.x*w.y*d.z);
    var phi=0.0;
    ${sample}
    if(!(abs(phi)<1e10)){return fallback;}
    if(ox==-1&&oy==-1&&oz==-1){phiReference=phi;}
    let relativePhi=phi-phiReference;
    weightSum+=weight;phiSum+=weight*relativePhi;
    derivativeWeightSum+=derivativeWeight;phiDerivativeSum+=relativePhi*derivativeWeight;
  }}}`;
/** The extraction's hook in umVertexValue: a vertex off the tile corners, in
 * a tile with a 4h tile in its stencil, of the cube whose corners are being
 * loaded (uniformCubeMemo). */
/** The brick-mode word of a module that reads a nodal field (brickFieldWords): the presented cells in xyz, w 1 while
 * the source is the brick presentation (DenseLevelSetVolumeConsumerSource.brickPhi). One compiled module serves both
 * sources: each load site of the vertex texture branches on w (a uniform word) to brickPhiAt. render.x is the
 * thin-sheet dilation in cells (water-thin-sheets.ts; RasterWaterPipeline.setThinSheets), for every source. */
const BRICK_FIELD_WGSL = "struct BrickField { cells:vec4u, phi:array<vec4u,8>, render:vec4f }";
/** BrickField's size in bytes: the cells, the store's 32 words, the render word. */
const BRICK_FIELD_BYTES = 160;
/** The surface LOD (extractCoarseMain, polygoniseCoarseMain, polygoniseTransitionMain): a brick source's coarse surface blocks are contoured by
 * 4h cubes with crack-free transitions to the h cubes about them. On by default; setWaterSurfaceLod(false), or
 * NB_LOD3D=0 in a Node process, keeps every block at h (the reference): a pipeline takes it when made
 * (RasterWaterPipeline.setSurfaceLod sets one's own). */
let surfaceLod: boolean | undefined;
/** The surface LOD's wall patch marks (lodCapPatch): a word for each 4h patch of the four x and z side walls, the
 * patches at octant positions 0 .. n / 4 an axis. */
export const surfaceWallPatchWords = (nx: number, ny: number, nz: number) => {
  const e = (n: number) => Math.floor(n / 4) + 1;
  return 2 * e(ny) * e(nz) + 2 * e(nx) * e(ny);
};
export function waterSurfaceLod(): boolean {
  return surfaceLod ??= !(typeof process !== "undefined" && process.env?.NB_LOD3D === "0");
}
export function setWaterSurfaceLod(on: boolean) { surfaceLod = on; }
/** brickFieldWords: the source's BrickField words (zero for every source but the brick presentation): the cells and
 * the flag, then the store's first 32 words (brickPhi.params), the layout words brickPhiAt reads from the uniform; then
 * the render word, the thin-sheet dilation (cells) in its first lane, for any source. */
export function brickFieldWords(brick: DenseLevelSetVolumeConsumerSource["brickPhi"], lod = false, dilation = 0): Uint32Array<ArrayBuffer> {
  const w = new Uint32Array(BRICK_FIELD_BYTES / 4);
  new Float32Array(w.buffer, 144, 4)[0] = dilation;
  if (brick) {
    if (brick.params.length !== 32) throw new Error(`Water surface: the brick source's params hold ${brick.params.length} words, not 32`);
    // The coarse cubes' records pack base y in 12 bits (lodRecord).
    if (lod && brick.cells[1]! >= 4095) throw new Error(`Water surface: the surface LOD packs lattice y in 12 bits; the brick source is ${brick.cells[1]} cells high`);
    w.set([...brick.cells, 1 | (lod ? 2 : 0)], 0); w.set(brick.params, 4);
  }
  return w;
}
/** The same sparse vertices: the buffers and the presented cells. */
function sameBrickVertexField(a: DenseLevelSetVolumeConsumerSource["brickPhi"], b: DenseLevelSetVolumeConsumerSource["brickPhi"]): boolean {
  return a === b || (a !== undefined && b !== undefined && a.store === b.store && a.dir === b.dir && a.pool === b.pool && a.cells.every((n, i) => n === b.cells[i]));
}
/** A non-mixed source's vertex field is its vertexPhi texture or the brick presentation's sparse vertices (brickPhi),
 * exactly one. The brick vertices are the contoured field (contourVertexPhi): the brick source publishes no cell
 * volume. Any other shape is an unknown kind, refused here rather than drawn from a fallback binding. */
function waterVertexField(source: DenseLevelSetVolumeConsumerSource | undefined): void {
  if (!source) return;
  const mixed = Boolean(source.mixedOwnership && source.coarseVertexPhi);
  if (source.brickPhi) {
    if (mixed || source.vertexPhi || !source.contourVertexPhi || !source.surfaceBlocks) throw new Error("Water surface: a brickPhi source is a plain nodal source (contourVertexPhi, no vertexPhi, no mixed presentation) that lists its surface blocks (the extraction reads it inside their reach)");
  } else if (!mixed && !source.vertexPhi) throw new Error("Water surface: a level-set source names neither vertexPhi nor brickPhi");
}
export const SURFACE_EXTRACTION_VERTEX_CACHE = "if(cubeMemo!=0u){return uniformCubeVertex(p);}";

export const surfaceExtractionShader = /* wgsl */ `
struct Uniforms {
  viewport: vec4f,
  cameraPosition: vec4f,
  cameraTarget: vec4f,
  container: vec4f,
  options: vec4f,
  gridInfo: vec4f,
  debug: vec4f,
}
struct SurfaceVertex { position: vec4f, normal: vec4f }
struct IndirectArgs {
  vertexCount: atomic<u32>,
  instanceCount: u32,
  firstVertex: u32,
  firstInstance: u32,
  activeCubeCount: atomic<u32>,
  vertexAllocator: atomic<u32>,
  reservedAuthority: atomic<u32>,
  meshGeneration: u32,
  // Uniform Geometric: the mixed cubes the listed windows appended from the
  // worklist's end, until orderSurfaceWorklistMain moves them behind the
  // others and the prepare kernel folds them into activeCubeCount. Zero to
  // every other reader: the worklist is [0, activeCubeCount) as it was.
  mixedCubeCount: atomic<u32>,
  // Reads of a brick source that met a C word inside the reach (brickPhiWGSL reach: NaN, classed as liquid): a
  // broken presentation contract, zero in a valid frame (readDenseSurfaceExtractionForQA's cReads; counted only in a
  // pipeline compiled with reachReadQA, countReachReadsForQA).
  cReads: atomic<u32>,
  // The surface LOD's plain coarse cube records after the h cubes (extractCoarseMain, polygoniseCoarseMain).
  coarseCubeCount: atomic<u32>,
}
@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var volume: texture_3d<f32>;
struct SurfaceFrame { grid:vec4f, cell:vec4f, origin:vec4f }
@group(0) @binding(17) var<uniform> surfaceFrame:SurfaceFrame;
@group(0) @binding(3) var<storage, read_write> vertices: array<SurfaceVertex>;
@group(0) @binding(4) var<storage, read_write> drawArgs: IndirectArgs;
@group(0) @binding(5) var<storage, read_write> activeCubes: array<vec2u>;
@group(0) @binding(6) var<storage, read_write> globalCubeValues: array<vec4f>;
@group(0) @binding(13) var denseVertexPhi: texture_3d<f32>;
// Uniform Geometric: the 4h vertex base (phi at vertex 4g at umWideVertexTexel(g)).
// The mixed samplers load a 4h owner's corners from it and an h tile's
// vertices from denseVertexPhi, the detail field (a 1^3 placeholder while
// the solver holds no h-tile capacity: no h tile exists then).
@group(0) @binding(15) var coarseVertexPhi: texture_3d<f32>;
${uniformMixedPresentationWGSL(14,"denseVertexPhi","coarseVertexPhi",undefined,SURFACE_EXTRACTION_VERTEX_CACHE)}
// The brick presentation's sparse vertices (DenseLevelSetVolumeConsumerSource.brickPhi), in place of the vertex
// texture a nodal source binds at 1 and 13: brickField the presented cells (xyz) and w 1 while one is bound (zero, and
// one-word buffers, otherwise). The store takes binding 23, the BULK16 slot store only a mixed source binds (a brick
// source never is one): the layout already holds eight of the stage's ten storage buffers.
${BRICK_FIELD_WGSL}
@group(0) @binding(30) var<uniform> brickField:BrickField;
@group(0) @binding(31) var<storage,read> brickPhiDir:array<u32>;
@group(0) @binding(32) var<storage,read> brickPhiPool:array<u32>;
${brickPhiWGSL({ store: "extractBulk", dir: "brickPhiDir", pool: "brickPhiPool", params: "brickField.phi", reach: true })}
fn brickFieldBound()->bool{return brickField.cells.w!=0u;}
// The thin-sheet dilation in cells (water-thin-sheets.ts): 0 with thin sheets off, the contour then the cell mean's.
fn thinSheetDilation()->f32{return brickField.render.x;}
// The contour field (1) and the normal field (13): a texel, or the brick vertex that texel held (the brick source
// binds both to its vertices). Every load site of either texture reads through these, the extent with them.
fn contourFieldDims()->vec3u{if(brickFieldBound()){return brickField.cells.xyz+1u;}return textureDimensions(volume);}
// The reach read; with reachReadQA (QA pipelines only: the test costs the h polygonise ~6%), counting a NaN (a C word
// inside the reach) in drawArgs.cReads. The bits are tested: a fast-math compile may fold a float NaN test away.
override reachReadQA = false;
fn brickReach(v:vec3i)->f32{let p=brickPhiAt(v);if(reachReadQA&&(bitcast<u32>(p)&0x7fffffffu)>0x7f800000u){atomicAdd(&drawArgs.cReads,1u);}return p;}
fn contourFieldAt(v:vec3i)->f32{if(brickFieldBound()){return brickReach(v);}return textureLoad(volume,v,0).x;}
fn normalFieldDims()->vec3u{if(brickFieldBound()){return brickField.cells.xyz+1u;}return textureDimensions(denseVertexPhi);}
fn normalFieldAt(v:vec3i)->f32{if(brickFieldBound()){return brickReach(v);}return textureLoad(denseVertexPhi,v,0).x;}
${uniformSolidContourWGSL}
// The block neighbour rows of the same topology, after its page table and
// block records: the window list strides the blocks and asks them for walls.
fn umBlockNeighbourWord(b:u32,i:u32)->u32{return umTopology[5u*umTileCount()+${UNIFORM_PAGE_TABLE_WORDS}u+udrBlocks+27u*b+i];}
${uniformBlockNeighbourWGSL}
override countOnly = false;
${marchingCubesLookupWGSL}









// Level-set fields become a smooth occupancy whose 0.5 contour is phi = 0.
// The band spans four cells so no corner of a surface-crossing cube saturates
// (the cube diagonal is under two cells); a saturated corner biases the linear
// crossing estimate and extracts as cell-pitch lattice artifacts.
fn occupancyFromPhi(phi: f32) -> f32 {
  let samplesY = u.gridInfo.y;
  let band = 4.0 * u.container.y / max(samplesY, 1.0);
  return clamp(0.5 - phi / band, 0.0, 1.0);
}

fn freeFieldCell(cell: vec3i) -> f32 {
  if(umPresentationEnabled()){return 0.5-umSampleVertex(vec3f(cell)+vec3f(0.5))/(u.container.y/u.gridInfo.y);}
  let dims = vec3i(u.gridInfo.xyz);
  if (any(cell < vec3i(0)) || any(cell >= dims)) { return 0.0; }
  let mode = u.gridInfo.w;
  // Raw loads: a packed field always arrives with its mixed topology, which
  // took the branch above.
  if (mode < 1.5) {
    // An explicitly published contour field is nodal (n+1), independent of
    // the simulation's packed cell volume. Average its corners at the centre.
    if(all(contourFieldDims()==vec3u(dims)+1u)){
      var phi=0.0;for(var k=0u;k<8u;k++){phi+=contourFieldAt(cell+vec3i(i32(k&1u),i32((k>>1u)&1u),i32(k>>2u)));}
      return 0.5-0.125*phi/(u.container.y/u.gridInfo.y)+thinSheetDilation();
    }
  }
  // One load site for the raw and both phi modes (they were the same load), so a brick field's accessor inlines twice.
  let value=contourFieldAt(cell);
  if (mode < 1.5) { return value; }
  return occupancyFromPhi(value);
}



// The solver has already published the field to contour: raw rho for the
// ordinary CM12 path, or rho'' after its optional Section 3.8 reconstruction.
// Sample it exactly. A second presentation blur is not contour preserving: a
// one-cell sheet with rho=.6 becomes .3 under [1 2 1]^3 / 64 and vanishes even
// though the solver and the surface-density diagnostic both classify it as
// liquid. Marching cubes owns interpolation between these cell-centred nodes.
// A revision-local cache of the unmodified solver samplers. A splash that
// leaves this box follows the identical sparse path at its new position.
@group(0) @binding(27) var<uniform> sampleOrigin:vec4i;
@group(0) @binding(28) var contourSamples:texture_3d<f32>;
@group(1) @binding(0) var sampleTarget:texture_storage_3d<rgba32float,write>;
fn sampleCoord(cell:vec3i)->vec3i{return cell+32*umFramePage()-sampleOrigin.xyz;}
fn sampleAvailable(coord:vec3i)->bool{
 let size=textureDimensions(contourSamples);return size.x>1u&&all(vec3u(coord)<size);
}
@compute @workgroup_size(4,4,4)
fn bakeContourSamples(@builtin(global_invocation_id) gid:vec3u){
 udrInit();if(any(gid>=textureDimensions(sampleTarget))){return;}
 let c=vec3i(gid)+sampleOrigin.xyz-32*umFramePage();
 let kind=umCellKind(c);
 let tag=select(select(0.0,1.0,kind==UM_BULK16),-1.0,kind==UM_SOLID);
 let sample=vec4f(freeFieldCell(c),surfaceSolidClearance(vec3f(c)+0.5),tag,umVertexValue(vec3u(c)));
 textureStore(sampleTarget,vec3i(gid),sample);
}
fn presentationFieldCell(cell:vec3i)->f32{
  return surfaceClipValue(cell,freeFieldCell(cell));
}

// Cell-centred contour halo: SOLID closes side/high faces. A low y face
// repeats the cell above it, preserving the solver's floor contact.
fn uniformSurfaceCell(p:vec3i)->vec3i {
  var cell=p-vec3i(1);
  if(umFaceLow(cell,1u)){cell=vec3i(umLowFaceAbove(cell,1u));}
  return cell;
}
fn uniformWindowInterior(g:vec3i)->bool {
  for(var k=0u;k<umPresentationLoopBound();k++){
    let tile=g-vec3i(1)+vec3i(umCorner(k,2u));
    if(umPageKind(tile>>vec3u(3u))==UM_SOLID){return false;}
  }
  return true;
}
fn latticeValue(p: vec3i) -> f32 {
  if(umPresentationEnabled()){
    let cell=uniformSurfaceCell(p);
    if(umCellKind(cell)==UM_SOLID){return 0.0;}
    // A BULK16 page is deep liquid (no field is stored there).
    if(umCellKind(cell)==UM_BULK16){return 1.0;}
    return presentationFieldCell(cell);
  }
  let dims = vec3i(u.gridInfo.xyz);
  if (p.x <= 0 || p.z <= 0 || p.x >= dims.x + 1 || p.z >= dims.z + 1 || p.y >= dims.y + 1) { return 0.0; }
  let cell = vec3i(p.x - 1, max(p.y - 1, 0), p.z - 1);
  return presentationFieldCell(cell);
}

fn latticeWorld(p: vec3f, dims:vec3f) -> vec3f {
  if(umPresentationEnabled()){
    let point=p-vec3f(0.5);
    let walls=umPointBounds(point,1.0);
    return surfaceFrame.origin.xyz+clamp(point,walls.lo,walls.hi)*surfaceFrame.cell.xyz;
  }
  let local = clamp((p - vec3f(0.5)) / dims, vec3f(0.0), vec3f(1.0));
  return vec3f(-0.5 * u.container.x, 0.0, -0.5 * u.container.z) + local * u.container.xyz;
}

// Analytic gradient of the cube's trilinear reconstruction. The eight scalar
// values were already loaded for classification, so this replaces the former
// 48 additional volume loads performed for every emitted vertex normal.
fn surfaceNormal(lattice: vec3f, cubeBase: vec3f, cubeScale: f32, value: ptr<function, array<f32, 8>>, dims:vec3f) -> vec3f {
  let f = clamp((lattice - cubeBase) / max(cubeScale, 1.0), vec3f(0.0), vec3f(1.0));
  let dx0 = mix((*value)[1] - (*value)[0], (*value)[2] - (*value)[3], f.y);
  let dx1 = mix((*value)[5] - (*value)[4], (*value)[6] - (*value)[7], f.y);
  let dy0 = mix((*value)[3] - (*value)[0], (*value)[2] - (*value)[1], f.x);
  let dy1 = mix((*value)[7] - (*value)[4], (*value)[6] - (*value)[5], f.x);
  let lower = mix(mix((*value)[0], (*value)[1], f.x), mix((*value)[3], (*value)[2], f.x), f.y);
  let upper = mix(mix((*value)[4], (*value)[5], f.x), mix((*value)[7], (*value)[6], f.x), f.y);
  let dx = mix(dx0, dx1, f.z);
  let dy = mix(dy0, dy1, f.z);
  let dz = upper - lower;
  let scaled = vec3f(dx * dims.x / u.container.x, dy * dims.y / u.container.y, dz * dims.z / u.container.z);
  if (length(scaled) > 1e-5) { return -normalize(scaled); }
  return vec3f(0.0, 1.0, 0.0);
}

// Uniform Geometric: the normal stencil's samples, classified once per cube.
// A crossing of the cube at lattice base b has its stencil centre in
// b-1..b+1, so every sample of every crossing is a nodal value at a lattice
// vertex in b-2..b+2 (clamped to the lattice). Every tile whose closure holds
// one of those is the cube's home tile b/4 or one of its 26 neighbours, and
// the home tile's stencil word already says which of them are h. With that,
// umVertexValue reduces exactly to:
//   - a vertex off the tile corners with a 4h tile around it is that tile's
//     trilinear interpolant of its eight corners. Every 4h tile around it
//     gives the same terms (the weights off the vertex's own face or edge are
//     zero) and umVertexSum8 is invariant under the axis flips that relate
//     their slots, so the value is formed in the cube's own base block: the
//     27 base vertices of the at most two tiles an axis that hold b-2..b+2,
//     loaded once per cube;
//   - a vertex off the tile corners with only h tiles around it is stored;
//   - a tile corner needs its own tile's stencil and stays umVertexValue,
//     except where every tile of the base block is 4h: then it is the base.
// The arithmetic is umVertexFrom4's, term for term, so the normals are the
// reference's bit for bit. Off, every sample is umVertexValue: the reference
// the extraction lane compares against.
override uniformNormalGather = true;
// A cube's nodal values, formed once. A mixed (class 3) cube asks
// umVertexValue for the same few vertices again and again, each time through
// the incident-tile walk: its h corner cells read 64 of the 27 at b-1..b+1,
// and every crossing's normal 27 of the 125 at b-2..b+2. Each is formed the
// first time it is asked for and kept for the rest of the cube
// (uniformMemoVertex). The corner cells keep umSampleVertex's own arithmetic:
// only umVertexValue's answer comes from here, through the sampler's
// cacheLookup. An all-h (class 1) cube's are all stored. Off, every read
// walks: the reference.
override uniformCubeMemo = true;
// The normal's 27 samples by one literal loop per cube class. Off, the
// single loop that branches per sample: the reference.
override uniformNormalLoops = true;
var<private> normalCube: u32 = 0u;       // 0 reference, 1 all h, 2 all 4h, 3 mixed
var<private> normalCubeBase: vec3i;
var<private> normalBase: array<f32, 27>;
var<private> normalBaseLow: vec3i;       // the base block's first and last tile
var<private> normalBaseHigh: vec3i;
var<private> normalHome: vec3i;
var<private> normalWalls:umBounds;
var<private> normalFine: u32;            // the home stencil: a bit per neighbour, set when h
fn uniformNormalCube(base: vec3i) {
  normalCube = 0u;
  if (!(uniformNormalGather || uniformCubeMemo) || !umPresentationEnabled() || u.gridInfo.w >= 1.5) { return; }
  normalWalls=umPointBounds(vec3f(base)-vec3f(0.5),4.0);
  let lo=vec3i(normalWalls.lo);let n=vec3i(normalWalls.hi);
  normalCubeBase = base;
  let home = umBoundedCell(vec3f(base),normalWalls) >> vec3u(2u);
  let stencil = umTileStencil(umTileAt(vec3u(home)));
  normalHome = home; normalFine = stencil.x;
  if ((stencil.x >> 27u) == 1u) { normalCube = 1u; return; }
  // Every in-domain tile around a vertex of b-2..b+2 is h (bits r0..r1 an
  // axis of the stencil): each sample is stored, as in the all-h cube, with
  // no part in what the home tile's other neighbours are. A band of h tiles
  // has such a stencil at every tile of its rim.
  {
    let r0 = vec3u((max(base - vec3i(3),lo) >> vec3u(2u)) - home + vec3i(1));
    let r1 = vec3u((min(base + vec3i(2), n-vec3i(1)) >> vec3u(2u)) - home + vec3i(1));
    let m = ((vec3u(2u) << r1) - vec3u(1u)) & ~((vec3u(1u) << r0) - vec3u(1u));
    let rows = m.x * ((m.y & 1u) | ((m.y & 2u) << 2u) | ((m.y & 4u) << 4u));
    let mask = rows * ((m.z & 1u) | ((m.z & 2u) << 8u) | ((m.z & 4u) << 16u));
    if ((stencil.x & mask) == mask) { normalCube = 1u; return; }
  }
  // Tiles g0..g1 hold b-2..b+2 in their closure: one or two an axis.
  let g0 = max(base - vec3i(2), lo) >> vec3u(2u);
  let g1 = ((min(base + vec3i(2), n) + vec3i(3)) >> vec3u(2u)) - vec3i(1);
  var coarse = true;
  for (var k = 0u; k < umPresentationLoopBound(); k += 1u) {
    let r = vec3u(min(g0 + vec3i(umCorner(k, 2u)), g1) - home + vec3i(1));
    if (((stencil.x >> (r.x + 3u * (r.y + 3u * r.z))) & 1u) != 0u) { coarse = false; }
  }
  // Opaque bound: 27 loads, not 27 unrolled load sites.
  for (var k = 0u; k < min(arrayLength(&umTopology), 27u); k += 1u) {
    let c = vec3i(umCorner(k, 3u));
    if (any(c > g1 - g0 + vec3i(1))) { continue; }
    normalBase[k] = textureLoad(coarseVertexPhi, umWideVertexTexel(clamp(g0+c,lo>>vec3u(2u),n>>vec3u(2u))), 0).x;
  }
  normalBaseLow = g0; normalBaseHigh = g1;
  normalCube = select(3u, 2u, coarse);
}
// The stencil bits of the tiles low..high an axis, as offsets from the home
// tile (-1..1).
fn uniformStencilBox(low: vec3i, high: vec3i) -> u32 {
  let m = ((vec3u(2u) << vec3u(high + vec3i(1))) - vec3u(1u)) & ~((vec3u(1u) << vec3u(low + vec3i(1))) - vec3u(1u));
  let rows = m.x * ((m.y & 1u) | ((m.y & 2u) << 2u) | ((m.y & 4u) << 4u));
  return rows * ((m.z & 1u) | ((m.z & 2u) << 8u) | ((m.z & 4u) << 16u));
}
// Whether uniformNormalCube classes the cube at base mixed, from its home
// stencil alone (a listed window carries it): no all-h stencil, a 4h tile
// around a vertex of b-2..b+2, and an h tile among g0..g1. It orders the
// worklist and decides no value.
fn uniformCubeMixed(base: vec3i, fine: u32) -> bool {
  if ((fine >> 27u) == 1u) { return false; }
  let walls=umPointBounds(vec3f(base)-vec3f(0.5),4.0);
  let lo=vec3i(walls.lo);let hi=vec3i(walls.hi);
  let home=umBoundedCell(vec3f(base),walls)>>vec3u(2u);
  let low=max(base-vec3i(2),lo);let high=min(base+vec3i(2),hi);
  let around=uniformStencilBox((max(low-vec3i(1),lo)>>vec3u(2u))-home,(min(high,hi-vec3i(1))>>vec3u(2u))-home);
  if((fine&around)==around){return false;}
  return (fine&uniformStencilBox((low>>vec3u(2u))-home,((high+vec3i(3))>>vec3u(2u))-vec3i(1)-home))!=0u;
}
// The trilinear interpolant of the base block's tile at q: umVertexFrom4.
fn uniformNormalBase(q: vec3i) -> f32 {
  let tile = clamp(q / 4, normalBaseLow, normalBaseHigh);
  let f = vec3f(q - 4 * tile) / 4.0;
  let r = vec3u(tile - normalBaseLow);
  let i = r.x + 3u * (r.y + 3u * r.z);
  // Slots 0..3 and 4..7 of umVertexFrom4's values, weight (x*y)*z as there;
  // a zero weight contributes no term, as there.
  let xy = vec4f(1.0 - f.x, f.x, 1.0 - f.x, f.x) * vec4f(1.0 - f.y, 1.0 - f.y, f.y, f.y);
  let lowWeight = xy * (1.0 - f.z);
  let highWeight = xy * f.z;
  let low = select(vec4f(0.0),
    lowWeight * vec4f(normalBase[i], normalBase[i + 1u], normalBase[i + 3u], normalBase[i + 4u]),
    lowWeight > vec4f(0.0));
  let high = select(vec4f(0.0),
    highWeight * vec4f(normalBase[i + 9u], normalBase[i + 10u], normalBase[i + 12u], normalBase[i + 13u]),
    highWeight > vec4f(0.0));
  // umVertexSum8: ((v0+v5)+(v1+v4))+((v2+v7)+(v3+v6)).
  let pair = low + high.yxwz;
  return (pair.x + pair.y) + (pair.z + pair.w);
}
// Whether a tile whose closure holds q is 4h (q is in the cube's b-2..b+2).
// The in-domain tiles around q as a mask of the home stencil: an axis holds
// q's own tile (below the upper wall) and, on a tile plane, the one before
// it. No loop: a mixed cube asks this of each of its samples.
fn uniformNormalWide(q: vec3i) -> bool {
  let t = vec3i(normalWalls.hi) >> vec3u(2u);
  let low = vec3i(normalWalls.lo) >> vec3u(2u);
  let a = q >> vec3u(2u);
  let r = vec3u(clamp(a - normalHome + vec3i(1), vec3i(0), vec3i(2)));
  let on = (q & vec3i(3)) == vec3i(0);
  let m = select(vec3u(0u), vec3u(1u) << r, a < t) | select(vec3u(0u), (vec3u(1u) << r) >> vec3u(1u), on & (a > low));
  let rows = m.x * ((m.y & 1u) | ((m.y & 2u) << 2u) | ((m.y & 4u) << 4u));
  let mask = rows * ((m.z & 1u) | ((m.z & 2u) << 8u) | ((m.z & 4u) << 16u));
  return (~normalFine & mask) != 0u;
}

// umVertexValue at a tile corner: the stencil of the tile the corner opens
// decides the field (all h: the detail field; otherwise the base).
fn uniformCornerValue(q: vec3i) -> f32 {
  let tile = umTileAt(vec3u(umVertexCellAbove(q)) >> vec3u(2u));
  if (umTileMaximumWidth(tile) == 1u) { return umLoadFineVertex(vec3u(q)); }
  return umLoadCoarseVertex(vec3u(q));
}
// Whether a tile is h: a tile within one of the classified home tile.
fn uniformTileFine(tile: vec3i) -> bool {
  let r = vec3u(tile - normalHome + vec3i(1));
  return ((normalFine >> (r.x + 3u * (r.y + 3u * r.z))) & 1u) != 0u;
}

// Uniform Geometric: a cell-centre contour value from its eight inputs, in
// umSampleVertex's own arithmetic (fieldCell is the reference).
//   kind 0: a 4h cell, from its tile's eight corners: the regular sample of
//           a 4h owner (a 4h owner is as wide as any stencil);
//   kind 1: an h cell of a tile whose whole stencil is h, from its own eight
//           vertices as stored: the regular sample of a unit owner;
//   kind 2: an h cell of a tile with a 4h neighbour, from umVertexValue of
//           its eight vertices: the general sample.
// A cell centre is half a cell into a unit owner, so every weight there is
// 1/8; the two h kinds keep their own operand order.
fn uniformCellValue(cell: vec3i, kind: u32, x: array<f32, 8>) -> f32 {
  let t = select(vec3f(0.5), (vec3f(cell) + vec3f(0.5) - vec3f(4 * (cell / 4))) / 4.0, kind == 0u);
  var values: array<f32, 8>;
  for (var k = 0u; k < umPresentationLoopBound(); k += 1u) {
    let w = select(vec3f(1.0) - t, t, umCorner(k, 2u) != vec3u(0u));
    if (kind == 2u) { values[k] = (w.x * w.y * w.z) * x[k]; } else { values[k] = x[k] * w.x * w.y * w.z; }
  }
  return 0.5 - umVertexSum8(values) / (u.container.y / u.gridInfo.y);
}

// umVertexValue of a vertex off the tile corners in the classified cube's
// b-2..b+2, formed once per cube: the interpolant of a 4h tile around it, or
// stored where every tile around it is h (uniformNormalCube's reduction).
var<private> cubeMemo: u32 = 0u;          // the cube's class while its corners load
var<private> cubeMemoHave: array<u32, 4>; // a bit per vertex of b-2..b+2
var<private> cubeMemoValue: array<f32, 125>;
fn uniformMemoVertex(q: vec3i) -> f32 {
  let d = vec3u(q - normalCubeBase + vec3i(2));
  let k = d.x + 5u * (d.y + 5u * d.z);
  let bit = 1u << (k & 31u);
  if ((cubeMemoHave[k >> 5u] & bit) != 0u) { return cubeMemoValue[k]; }
  var value = 0.0;
  if (uniformNormalWide(q)) { value = uniformNormalBase(q); } else { value = umLoadFineVertex(vec3u(q)); }
  cubeMemoValue[k] = value;
  cubeMemoHave[k >> 5u] |= bit;
  return value;
}
// The sampler's cacheLookup while a cube's corners load.
fn uniformCubeVertex(p: vec3u) -> f32 {
  if (cubeMemo == 1u) { return umLoadFineVertex(p); }
  return uniformMemoVertex(vec3i(p));
}

// Uniform Geometric publishes an (n+1)^3 nodal signed distance. Reconstruct
// its gradient at the world-space crossing, rather than differentiating each
// cube's eight contour values independently. Adjacent cubes then give a shared
// crossing the same optical normal, including in the caustic projection.
fn uniformPhiNormal(lattice:vec3f, fallback:vec3f) -> vec3f {
  let dimensions=vec3i(u.gridInfo.xyz);
  let mixed=umPresentationEnabled();
  if(u.gridInfo.w>=1.5 || (!mixed&&any(vec3i(normalFieldDims())<dimensions+vec3i(1)))){return fallback;}
  let x=lattice-vec3f(0.5);
  var sampleLow=vec3i(0);var sampleHigh=dimensions;
  if(mixed){
    let walls=umPointBounds(x,4.0);sampleLow=vec3i(walls.lo);sampleHigh=vec3i(walls.hi);
    if(any(x<=walls.lo+vec3f(0.5))||any(x>=walls.hi-vec3f(0.5))){return fallback;}
  }else if(lattice.x<=1.0||lattice.z<=1.0||lattice.x>=f32(dimensions.x)||lattice.z>=f32(dimensions.z)||lattice.y<=1.0){return fallback;}
  let center=vec3i(round(x));
  // The cube's classification covers the stencil of every centre in b-1..b+1.
  let gather=select(0u,normalCube,uniformNormalGather&&all(abs(center-normalCubeBase)<=vec3i(1)));
  var weightSum=0.0;var phiSum=0.0;var phiReference=0.0;
  var derivativeWeightSum=vec3f(0.0);var phiDerivativeSum=vec3f(0.0);
  let sampleBase=sampleCoord(center);
  if(mixed && sampleAvailable(sampleBase-1) && sampleAvailable(sampleBase+1)
     && all(center-1>=sampleLow) && all(center+1<=sampleHigh)){
  ${uniformNormalLoopWGSL("phi=textureLoad(contourSamples,sampleBase+vec3i(ox,oy,oz),0).w;","let q=center+vec3i(ox,oy,oz);")}
  }else if(uniformNormalLoops&&gather==1u){
  ${uniformNormalLoopWGSL("if(all((q&vec3i(3))==vec3i(0))){phi=umVertexValue(vec3u(q));}else{phi=umLoadFineVertex(vec3u(q));}")}
  }else if(uniformNormalLoops&&gather==2u){
  ${uniformNormalLoopWGSL("phi=uniformNormalBase(q);")}
  }else if(uniformNormalLoops&&gather==3u){
  ${uniformNormalLoopWGSL("if(all((q&vec3i(3))==vec3i(0))){phi=umVertexValue(vec3u(q));}else if(uniformCubeMemo){phi=uniformMemoVertex(q);}else if(uniformNormalWide(q)){phi=uniformNormalBase(q);}else{phi=umLoadFineVertex(vec3u(q));}")}
  }else{
  ${uniformNormalLoopWGSL(`let tileCorner=all((q&vec3i(3))==vec3i(0));
    if(uniformCubeMemo&&gather==3u&&!tileCorner){phi=uniformMemoVertex(q);}
    else if(gather==2u||(gather==3u&&!tileCorner&&uniformNormalWide(q))){phi=uniformNormalBase(q);}
    else if(gather!=0u&&!tileCorner){phi=umLoadFineVertex(vec3u(q));}
    else if(umPresentationEnabled()){phi=umVertexValue(vec3u(q));}else{phi=normalFieldAt(q);}`)}
  }
  let derivative=phiDerivativeSum*weightSum-phiSum*derivativeWeightSum;
  let cell=u.container.xyz/max(u.gridInfo.xyz,vec3f(1.0));
  let gradient=derivative/max(cell,vec3f(1e-6));
  return select(fallback,normalize(gradient),weightSum>1e-8&&length(gradient)>1e-8);
}

// Wall contact lines. A wall closes the contour between a lattice point and
// its closed neighbour (a SOLID halo cell reads 0; an obstacle's cell is
// clipped below 0.5), so no edge of the closed column crosses and the liquid's
// wall face ends at the last edge across the wall whose open end is liquid:
// at that end's cell centre. The contact line on a wall then stepped by whole
// cells as the free surface moved, and the wall face rounded half a cell off
// below it. A contact vertex instead lies on the wall and slides along it
// as far as the free surface beside its open end: where that neighbour is
// air, by the neighbour edge's own crossing, so the free surface and the
// wall face meet at one height; where it is closed (a second wall), into the
// corner. Only along a flat wall (the neighbour's own wall cell closed, its
// clearance the same) does it slide; elsewhere it keeps its edge crossing.
//
// Clearance in cells, negative in a closed cell: a SOLID halo cell (the
// dense field's out-of-domain x/z/upper halo) is -0.5, its open neighbour 0.5.
fn surfaceHaloClearance(p:vec3i)->f32{
  if(umPresentationEnabled()){return select(0.5,-0.5,umCellKind(uniformSurfaceCell(p))==UM_SOLID);}
  let dims=vec3i(u.gridInfo.xyz);
  return select(0.5,-0.5,p.x<=0||p.z<=0||p.x>=dims.x+1||p.z>=dims.z+1||p.y>=dims.y+1);
}
// With obstacles, the nearer of the halo and the obstacle's face.
fn surfaceLatticeClearance(p:vec3i)->f32{
  let cell=uniformSurfaceCell(p);let coord=sampleCoord(cell);
  if(sampleAvailable(coord)){
    let s=textureLoad(contourSamples,coord,0);
    return select(s.y/(u.container.y/u.gridInfo.y),-0.5,s.z<0.0);
  }
  let halo=surfaceHaloClearance(p);
  if(halo<0.0||!surfaceHasSolids()){return halo;}
  return surfaceSolidClearance(vec3f(uniformSurfaceCell(p))+0.5)/(u.container.y/u.gridInfo.y);
}
// The liquid level the edge crossings interpolate (positive in liquid):
// latticeValue's, unclipped (the obstacle path interpolates freeFieldCell).
fn surfaceContactLevel(p:vec3i)->f32{
  var cell=vec3i(p.x-1,max(p.y-1,0),p.z-1);
  if(umPresentationEnabled()){
    cell=uniformSurfaceCell(p);
    let coord=sampleCoord(cell);
    if(sampleAvailable(coord)){let s=textureLoad(contourSamples,coord,0);return select(s.x-0.5,0.5,s.z>0.0);}
    if(umCellKind(cell)==UM_BULK16){return 0.5;}
  }
  return freeFieldCell(cell)-0.5;
}
// ends: the clearances of a and b. Probe 0 is the open end, 1..4 its
// neighbours along the wall. Where a neighbour is air the level falls toward
// it by lo - ln (both sides air: their mean); one Newton step down that
// gradient, lo D/|D|^2, puts the vertex on the linear free surface. Along
// one axis it is the neighbour edge's own crossing lo/(lo - ln), so a level
// free surface meets the wall at its own height; no component passes that
// crossing, so the vertex stays inside its cells. Each sampler has one call
// site behind an opaque bound: inlined per probe, the level's sampler
// tripled the polygonise pipeline's compile time.
fn surfaceContactLattice(a:vec3f,b:vec3f,t:f32,cubeScale:f32,ends:vec2f)->vec3f{
  let lattice=mix(a,b,t);
  if((ends.x<0.0)==(ends.y<0.0)){return lattice;}
  let aClosed=ends.x<0.0;
  let o=select(vec3i(a),vec3i(b),aClosed);let c=select(vec3i(b),vec3i(a),aClosed);
  let co=select(ends.x,ends.y,aClosed);let cc=select(ends.y,ends.x,aClosed);
  let across=c-o;let step=max(i32(cubeScale),1);
  let normal=select(select(2u,1u,across.y!=0),0u,across.x!=0);
  var p=mix(vec3f(o),vec3f(c),clamp(co/(co-cc),0.0,1.0));
  var lo=0.0;var fall=vec3f(0.0);var airs=vec3f(0.0);
  for(var k=0u;k<min(arrayLength(&umTopology)+5u,5u);k++){
    var n=o;var axis=0u;var side=0.0;
    if(k>0u){
      axis=(normal+1u+((k-1u)>>1u))%3u;side=select(-1.0,1.0,((k-1u)&1u)!=0u);
      n[axis]+=i32(side)*step;
      let cn=surfaceLatticeClearance(n);
      if(cn<0.0){p[axis]+=side*f32(step)*clamp(co/(co-cn),0.0,1.0);continue;}
      if(abs(cn-co)>1e-3||surfaceLatticeClearance(n+across)>=0.0){continue;}
    }
    let level=surfaceContactLevel(n);
    if(k==0u){if(level<=0.0){return lattice;}lo=level;continue;}
    if(level<0.0){fall[axis]+=side*(lo-level);airs[axis]+=1.0;}
  }
  let down=fall/max(airs,vec3f(1.0));let slope=dot(down,down);
  if(slope>1e-12){p+=clamp(lo*down/slope,vec3f(-1.0),vec3f(1.0))*f32(step);}
  return p;
}

// All crossings of one active cube use the same eight liquid and obstacle
// samples. Keep these per invocation, including samples on the closed halo
// that classification itself would discard but contact interpolation needs.
var<private> cornerSolid:array<f32,8>;
var<private> cornerLiquid:array<f32,8>;
var<private> cornerHalo:array<f32,8>;
fn loadSolidCube(base:vec3i,scale:i32)->array<f32,8>{
  let offsets=array<vec3i,8>(vec3i(0,0,0),vec3i(1,0,0),vec3i(1,1,0),vec3i(0,1,0),
    vec3i(0,0,1),vec3i(1,0,1),vec3i(1,1,1),vec3i(0,1,1));
  let h=u.container.y/u.gridInfo.y;
  var values:array<f32,8>;
  for(var i=0u;i<umPresentationLoopBound();i++){
    let p=base+offsets[i]*scale;let c=uniformSurfaceCell(p);let coord=sampleCoord(c);
    var solid:f32;var liquid:f32;var closed:bool;var bulk:bool;
    if(sampleAvailable(coord)){let s=textureLoad(contourSamples,coord,0);liquid=s.x;solid=s.y;closed=s.z<0.0;bulk=s.z>0.0;}
    else{let kind=umCellKind(c);closed=kind==UM_SOLID;bulk=kind==UM_BULK16;
      solid=surfaceSolidClearance(vec3f(c)+0.5);liquid=freeFieldCell(c);}

    cornerSolid[i]=solid;cornerLiquid[i]=0.5-liquid;
    cornerHalo[i]=select(0.5,-0.5,closed);
    values[i]=select(select(min(liquid,0.5+solid/h),1.0,bulk),0.0,closed);
  }
  return values;
}

// Liquid and obstacle constraints retain independent linear edge crossings.
// The cube arrays travel by pointer because WGSL passes arrays by value.
// A surface LOD coarse crossing (a brick source's 4h edge): its normal is lodCubeNormal's.
var<private> lodCNormals=false;
fn renderErosion()->f32{if(umPresentationEnabled()||u.gridInfo.w>=1.5||any(contourFieldDims()!=vec3u(vec3i(u.gridInfo.xyz))+1u)){return 0.0;}return thinSheetDilation();}
// The nodal field's quadratic B-spline gradient at a lattice point (uniformPhiNormal's stencil, its vertex indices
// clamped to the field so it holds at the walls too): xyz the gradient's direction, w the smoothed phi over h. A
// function of the point alone, so every cube that shares a crossing moves it alike. Zero where a read is not finite.
fn erosionField(lattice:vec3f)->vec4f{
  let dims=vec3i(u.gridInfo.xyz);let x=clamp(lattice-vec3f(0.5),vec3f(0.0),vec3f(dims));let center=vec3i(round(x));
  var weightSum=0.0;var phiSum=0.0;var phiReference=0.0;var derivativeWeightSum=vec3f(0.0);var phiDerivativeSum=vec3f(0.0);
  for(var oz=-1;oz<=1;oz+=1){for(var oy=-1;oy<=1;oy+=1){for(var ox=-1;ox<=1;ox+=1){
    let o=vec3i(ox,oy,oz);let q=clamp(center+o,vec3i(0),dims);
    let delta=vec3f(center+o)-x;
    let distance=abs(delta);let shoulder=max(vec3f(1.5)-distance,vec3f(0.0));
    let w=select(0.5*shoulder*shoulder,vec3f(0.75)-delta*delta,distance<=vec3f(0.5));
    let d=select(sign(delta)*shoulder,2.0*delta,distance<=vec3f(0.5));
    let weight=w.x*w.y*w.z;let derivativeWeight=vec3f(d.x*w.y*w.z,w.x*d.y*w.z,w.x*w.y*d.z);
    let phi=normalFieldAt(q);
    if(!(abs(phi)<1e10)){return vec4f(0.0);}
    if(ox==-1&&oy==-1&&oz==-1){phiReference=phi;}
    let relativePhi=phi-phiReference;
    weightSum+=weight;phiSum+=weight*relativePhi;derivativeWeightSum+=derivativeWeight;phiDerivativeSum+=relativePhi*derivativeWeight;
  }}}
  let h=u.container.y/u.gridInfo.y;
  return vec4f(phiDerivativeSum*weightSum-phiSum*derivativeWeightSum,(phiReference+phiSum/max(weightSum,1e-8))/h);
}
// The thin-sheet erosion (water-thin-sheets.ts). The dilated contour (a nodal lattice value + thinSheetDilation():
// the cell-centred lattice draws a sheet the nodal field holds) is moved back onto the nodal field's zero set: Newton
// steps along the field's smooth outward direction (a function of the point alone, so the cubes about a crossing move
// it alike), no further than a cell. On a container face the step keeps to the face (the face's axis taken out of the direction); it fades out from
// 1.5 h to 2.5 h inside the liquid, so a wall cap's deep rows stay put while its rim follows the free surface.
fn erosionDirection(lattice:vec3f,n:vec3f)->vec3f{
  let dims=u.gridInfo.xyz;
  let wall=(lattice<=vec3f(0.5+1e-4))|(lattice>=dims+vec3f(0.5-1e-4));
  let p=select(n,vec3f(0.0),wall);let l=length(p);
  return select(vec3f(0.0),p/max(l,1e-6),l>=1e-6);
}
// The trilinear polynomial of one nodal cell's eight vertices (corner, c's) at t (cell-local, any value: past the cell
// it extrapolates) along dir: x phi / h, y the slope.
fn erosionAlong(corner:ptr<function,array<f32,8>>,t:vec3f,dir:vec3f,h:f32)->vec2f{
  let x00=mix((*corner)[0],(*corner)[1],t.x);let x10=mix((*corner)[2],(*corner)[3],t.x);let x01=mix((*corner)[4],(*corner)[5],t.x);let x11=mix((*corner)[6],(*corner)[7],t.x);
  let y0=mix(x00,x10,t.y);let y1=mix(x01,x11,t.y);
  let gx=mix(mix((*corner)[1]-(*corner)[0],(*corner)[3]-(*corner)[2],t.y),mix((*corner)[5]-(*corner)[4],(*corner)[7]-(*corner)[6],t.y),t.z);
  let gy=mix(x10-x00,x11-x01,t.z);
  let gz=y1-y0;
  return vec2f(mix(y0,y1,t.z)/h,dot(vec3f(gx,gy,gz)/h,dir));
}
// The eight vertices of nodal cell c (vertex c + (k&1, k>>1&1, k>>2) at k), false where a read is not finite.
fn erosionCorners(c:vec3i,corner:ptr<function,array<f32,8>>)->bool{
  for(var k=0u;k<8u;k++){let v=normalFieldAt(c+vec3i(i32(k&1u),i32((k>>1u)&1u),i32(k>>2u)));if(!(abs(v)<1e10)){return false;}(*corner)[k]=v;}
  return true;
}
// An h crossing: two Newton steps along the fixed direction on the trilinear field (the physics' own surface), from f
// (erosionField at the point). Each step reads the nodal cell its start lies in, kept to the cells of erosionField's
// stencil (vertices round(x) - 1 .. + 1, which every cube about the crossing may read; past them it extrapolates), so
// the steps depend only on the point and the cubes about a crossing move it alike. The second takes up the first's
// error where the field bends (a stream under a cell across, the far cell of an air gap's face).
fn erodeFine(lattice:vec3f,f:vec4f)->vec3f{
  let g=length(f.xyz);if(g<1e-12){return lattice;}
  let dir=erosionDirection(lattice,f.xyz/g);if(all(dir==vec3f(0.0))){return lattice;}
  let dims=vec3i(u.gridInfo.xyz);
  let x=clamp(lattice-vec3f(0.5),vec3f(0.0),vec3f(dims));
  let center=vec3i(round(x));let lo=max(center-vec3i(1),vec3i(0));let hi=min(center,dims-vec3i(1));
  let c=clamp(vec3i(floor(x)),lo,hi);
  var corner:array<f32,8>;if(!erosionCorners(c,&corner)){return lattice;}
  let h=u.container.y/u.gridInfo.y;
  let a=erosionAlong(&corner,x-vec3f(c),dir,h);if(a.y<0.25){return lattice;}
  let fade=clamp(2.5+a.x,0.0,1.0);
  var step=clamp(a.x/a.y,-1.0,1.0);
  let y=x-step*dir;let c2=clamp(vec3i(floor(y)),lo,hi);
  if(any(c2!=c)&&!erosionCorners(c2,&corner)){return lattice-fade*step*dir;}
  let b=erosionAlong(&corner,y-vec3f(c2),dir,h);if(b.y>=0.25){step=clamp(step+b.x/b.y,-1.0,1.0);}
  return lattice-fade*step*dir;
}
// A coarse (4h) crossing: the field there is C's smooth interpolant, its gradient lodCubeNormal's (C0 across the coarse
// cubes, node differences 8 cells apart, C in h units), so the step undoes the dilation by its own slope.
fn erodeCoarse(lattice:vec3f,cubeBase:vec3f)->vec3f{
  let f=clamp((lattice-cubeBase)/4.0,vec3f(0.0),vec3f(1.0));var g=vec3f(0.0);
  for(var k=0u;k<lodBound(8u);k++){
    let o=vec3u(k&1u,(k>>1u)&1u,k>>2u);let w=select(vec3f(1)-f,f,o!=vec3u(0u));
    g+=w.x*w.y*w.z*lodGrad[k];
  }
  let gradient=g/8.0;let m=length(gradient);if(m<1e-6){return lattice;}
  let dir=erosionDirection(lattice,gradient/m);if(all(dir==vec3f(0.0))){return lattice;}
  let slope=dot(gradient,dir);if(slope<0.25){return lattice;}
  return lattice-clamp(renderErosion()/slope,-1.0,1.0)*dir;
}
fn crossing(ia:u32, ib:u32, a: vec3f, b: vec3f, va: f32, vb: f32, cubeBase: vec3f, cubeScale: f32, cubeValue: ptr<function, array<f32, 8>>, dims:vec3f) -> SurfaceVertex {
  let denominator = vb - va;
  var t = 0.5;
  if (abs(denominator) > 1e-20) { t = clamp((0.5 - va) / denominator, 0.0, 1.0); }
  var contact=false;
  var solidValues:array<f32,8>;
  var ends=vec2f(0.5);
  if(surfaceHasSolids()){
    let ca=uniformSurfaceCell(vec3i(a));let cb=uniformSurfaceCell(vec3i(b));
    let sa=cornerSolid[ia];let sb=cornerSolid[ib];
    var la=cornerLiquid[ia];var lb=cornerLiquid[ib];
    ends=vec2f(cornerHalo[ia],cornerHalo[ib]);
    // A wholly closed cell has no liquid state. Continue from the open end
    // of the edge, not from its arbitrary buried padding sentinel.
    if(sa<0.0&&umCellOpen(ca)<=1e-5){la=lb;}
    if(sb<0.0&&umCellOpen(cb)<=1e-5){lb=la;}
    ends=min(ends,vec2f(sa,sb)/(u.container.y/u.gridInfo.y));
    let range=surfaceEdgeInterval(-sa,-sb,surfaceEdgeInterval(la,lb,vec2f(0,1)));
    t=select(range.x,range.y,va>=0.5);
    contact=(sa<=0.0||sb<=0.0)&&abs(mix(sa,sb,t))<1e-5*(u.container.y/u.gridInfo.y);
    if(contact){solidValues=cornerSolid;}
  }else{ends=vec2f(surfaceHaloClearance(vec3i(a)),surfaceHaloClearance(vec3i(b)));}
  let lattice = surfaceContactLattice(a, b, t, cubeScale, ends);
  // Position w is positive for the level set. Two identifies a boundary
  // clipped by the solid field, independently of camera depth or illumination.
  if(contact){return SurfaceVertex(vec4f(latticeWorld(lattice,dims),2),vec4f(surfaceNormal(lattice,cubeBase,cubeScale,&solidValues,dims),0));}
  let fallback=surfaceNormal(lattice, cubeBase, cubeScale, cubeValue,dims);
  var normal=vec3f(0.0);var at=lattice;
  if(lodCNormals){normal=lodCubeNormal(lattice,cubeBase,fallback);if(renderErosion()!=0.0){at=erodeCoarse(lattice,cubeBase);}}
  else if(renderErosion()!=0.0){
    // The erosion's field is uniformPhiNormal's own stencil: its gradient is the shading normal where that one holds.
    let f=erosionField(lattice);let g=length(f.xyz);
    let inner=!(lattice.x<=1.0||lattice.z<=1.0||lattice.x>=dims.x||lattice.z>=dims.z||lattice.y<=1.0);
    if(inner&&g>1e-12){normal=f.xyz/g;}else{normal=uniformPhiNormal(lattice,fallback);}
    at=erodeFine(lattice,f);
  }else{normal=uniformPhiNormal(lattice,fallback);}
  return SurfaceVertex(vec4f(latticeWorld(at,dims), 1.0),vec4f(normal, 0.0));
}

// Slots for the current thread's reserved vertex block. Reservation happens
// once per workgroup in polygoniseMain; emission never touches a global
// counter, replacing the former per-triangle compare-exchange loop that
// serialized every triangle in the dispatch on a single cache line.
var<private> emitSlot: u32 = 0u;
var<private> emitLimit: u32 = 0u;

fn emitTriangle(a: SurfaceVertex, b: SurfaceVertex, c: SurfaceVertex) {
  let first = emitSlot;
  emitSlot = first + 3u;
  if (first + 3u > emitLimit) { return; }
  let geometric = cross(b.position.xyz - a.position.xyz, c.position.xyz - a.position.xyz);
  let outward = normalize(a.normal.xyz + b.normal.xyz + c.normal.xyz);
  vertices[first] = a;
  if (dot(geometric, outward) >= 0.0) {
    vertices[first + 1u] = b; vertices[first + 2u] = c;
  } else {
    vertices[first + 1u] = c; vertices[first + 2u] = b;
  }
}

fn cubeEdgeVertex(edgeId:u32,p:ptr<function,array<vec3f,8>>,value:ptr<function,array<f32,8>>,cubeBase:vec3f,cubeScale:f32,dims:vec3f)->SurfaceVertex{
  let a=MC_EDGE_A[edgeId];let b=MC_EDGE_B[edgeId];
  return crossing(a,b,(*p)[a],(*p)[b],(*value)[a],(*value)[b],cubeBase,cubeScale,value,dims);
}

// A crossing is evaluated once per cube and reused by every triangle of the
// cube that meets at it, in the same emission order. Off, every triangle
// corner evaluates its own: the reference the extraction lane compares against.
// Both take one loop, so the crossing (and its wall-contact probes) is
// inlined at a single site.
override shareCubeVertices = true;
fn polygoniseCube(p:ptr<function,array<vec3f,8>>,value:ptr<function,array<f32,8>>,cubeBase:vec3f,cubeScale:f32,dims:vec3f){
  let cubeCase=mcCase(value);let indexCount=mcIndexCount(cubeCase);
  var edge:array<SurfaceVertex,12>;var corner:array<SurfaceVertex,3>;var have=0u;
  for(var index=0u;index<indexCount;index+=1u){
    let id=mcEdge(cubeCase,index);
    if(!shareCubeVertices||(have&(1u<<id))==0u){edge[id]=cubeEdgeVertex(id,p,value,cubeBase,cubeScale,dims);have|=1u<<id;}
    corner[index%3u]=edge[id];
    if(index%3u==2u){emitTriangle(corner[0],corner[1],corner[2]);}
  }
}

fn loadCubeCornersScaled(base: vec3i, scale: i32) -> array<f32, 8> {
  let offsets = array<vec3i, 8>(
    vec3i(0,0,0), vec3i(1,0,0), vec3i(1,1,0), vec3i(0,1,0),
    vec3i(0,0,1), vec3i(1,0,1), vec3i(1,1,1), vec3i(0,1,1)
  );
  var value = array<f32, 8>();
  for (var i = 0; i < 8; i += 1) { value[i] = latticeValue(base + offsets[i] * scale); }
  return value;
}
fn loadCubeCorners(base: vec3i) -> array<f32, 8> { return loadCubeCornersScaled(base, 1); }


// Must classify vertices exactly as polygoniseCube does: the polygonise pass
// writes into per-thread blocks sized by this count, so a mismatch corrupts a
// neighbouring thread's triangles.
fn cubeTriangleCount(value: ptr<function, array<f32, 8>>) -> u32 {
  return mcIndexCount(mcCase(value))/3u;
}

// The sweep kernels stop here: eight corner loads, a min/max test, and one
// worklist append per *surface* cube. Emission code is confined to
// polygoniseMain so the register footprint of the full-lattice scan stays
// small enough for the occupancy that hides the load latency.
fn cubeHoldsSurface(value: ptr<function, array<f32, 8>>) -> bool {
  var minimum = 1.0; var maximum = 0.0;
  for (var i = 0; i < 8; i += 1) {
    minimum = min(minimum, (*value)[i]); maximum = max(maximum, (*value)[i]);
  }
  return !(minimum >= 0.5 || maximum < 0.5);
}
// mixed: a Uniform Geometric cube that polygoniseMain will class mixed. It
// is appended from the worklist's end, so the worklist polygoniseMain reads
// holds the mixed cubes together: a lane group pays for every class its
// lanes take, and a mixed cube among the others cost them its samples too.
fn appendSurfaceCube(base: vec3i, scale: u32, value: ptr<function, array<f32, 8>>, mixed: bool) {
  if (countOnly) {
    // The benchmark's uncapped equivalence count. Counting whole cubes here
    // keeps it exact regardless of the production worklist capacity.
    atomicAdd(&drawArgs.vertexCount, 3u * cubeTriangleCount(value));
    return;
  }
  let cube = vec2u(u32(base.x) | (u32(base.z) << 16u), u32(base.y) | (scale << 16u));
  let capacity = arrayLength(&activeCubes);
  if (mixed) {
    let slot = atomicAdd(&drawArgs.mixedCubeCount, 1u);
    if (slot < capacity) { activeCubes[capacity - 1u - slot] = cube; }
    return;
  }
  let slot = atomicAdd(&drawArgs.activeCubeCount, 1u);
  if (slot < capacity) { activeCubes[slot] = cube; }
}
fn classifyCubeValues(base: vec3i, scale: u32, value: ptr<function, array<f32, 8>>) {
  if (cubeHoldsSurface(value)) { appendSurfaceCube(base, scale, value, false); }
}
fn classifyCubeScaled(base: vec3i, scale: u32) {
  let fieldDims = vec3u(u.gridInfo.xyz);
  let cubeDims = fieldDims + vec3u(1);
  if (!umPresentationEnabled() && (any(base < vec3i(0)) || any(vec3u(base) >= cubeDims))) { return; }
  var value = loadCubeCornersScaled(base, i32(scale));
  classifyCubeValues(base, scale, &value);
}
fn classifyCube(base: vec3i) { classifyCubeScaled(base, 1u); }

var<workgroup> workgroupVertexTotal: atomic<u32>;
var<workgroup> workgroupBaseSlot: u32;

// One thread per surface-crossing cube from the classify worklist. Threads
// combine their exact vertex counts in workgroup memory, thread 0 performs
// the workgroup's only two global atomics (block allocation and the indirect
// draw count), and each thread then emits into its private slice.
@compute @workgroup_size(${EXTRACTION_POLYGONISE_WORKGROUP})
fn polygoniseMain(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) localIndex: u32) {
  udrInit();
  let activeTotal = min(atomicLoad(&drawArgs.activeCubeCount), arrayLength(&activeCubes));
  // Normal reconstruction needs the selected lattice dimensions as well as
  // the cube-local samples; keep this sixth tetra argument at every LOD.
  let fieldDimensions=u.gridInfo.xyz;
  var base = vec3i(0);
  var cubeScale = 1u;
  var value = array<f32, 8>();
  var vertexCount = 0u;
  var validCube = false;
  if (gid.x < activeTotal) {
    validCube = true;
    let packedCube = activeCubes[gid.x];
    base = vec3i(i32(packedCube.x & 0xffffu), i32(packedCube.y & 0xffffu), i32(packedCube.x >> 16u));
    cubeScale = max(1u, packedCube.y >> 16u);
    // Uniform Geometric: one classification serves the corner values here
    // and every crossing's normal stencil below.
    if (cubeScale == 1u) { uniformNormalCube(base); }
    if (uniformCubeMemo && (normalCube == 1u || normalCube == 3u)) { cubeMemo = normalCube; }
    // A brick source's 4h cubes (surface LOD) are polygoniseCoarseMain's: their C reads stay out of this kernel.
    if(surfaceHasSolids()){value=loadSolidCube(base,i32(cubeScale));}
    else{value=loadCubeCornersScaled(base,i32(cubeScale));}
    cubeMemo = 0u;
    vertexCount = 3u * cubeTriangleCount(&value);
  }
  let localOffset = atomicAdd(&workgroupVertexTotal, vertexCount);
  workgroupBarrier();
  let capacity = arrayLength(&vertices);
  // Slots stay triangle-aligned, so clipping drops whole triangles and the
  // indirect draw count can never exceed the allocation.
  let usableCapacity = capacity - capacity % 3u;
  if (localIndex == 0u) {
    let total = atomicLoad(&workgroupVertexTotal);
    let blockStart = atomicAdd(&drawArgs.vertexAllocator, total);
    workgroupBaseSlot = blockStart;
    let fitted = u32(clamp(i32(usableCapacity) - i32(blockStart), 0, i32(total)));
    if (fitted > 0u) { atomicAdd(&drawArgs.vertexCount, fitted); }
  }
  workgroupBarrier();
  if (vertexCount == 0u) { return; }
  emitSlot = workgroupBaseSlot + localOffset;
  emitLimit = usableCapacity;
  let offsets = array<vec3i, 8>(
    vec3i(0,0,0), vec3i(1,0,0), vec3i(1,1,0), vec3i(0,1,0),
    vec3i(0,0,1), vec3i(1,0,1), vec3i(1,1,1), vec3i(0,1,1)
  );
  var p = array<vec3f, 8>();
  for (var i = 0; i < 8; i += 1) { p[i] = vec3f(base + offsets[i] * i32(cubeScale)); }
  // Section 3.8: the rendered surface is the classic marching-cubes mesh of
  // the density field's 0.5 isocontour.
  polygoniseCube(&p,&value,vec3f(base),f32(cubeScale),fieldDimensions);
}

// ---- Surface LOD (a brick source; brickField.cells.w bit 1) ----
// A coarse block (the source's surface block key bit 30: it and its 26 neighbours C-native, so its field is the 4h
// presentation's smooth interpolant) is contoured by one 4h cube an octant: lattice base 8K + 4o, its corners the h
// scan's own lattice points 4 apart. A coarse cube's corner is freeFieldCell's value (extractCoarseMain) without the
// occupancy clamp: the clamp saturates past 2h, and a 4h edge's linear crossing between saturated corners is off by
// up to half its length. Its side of 0.5 is the h value's (the same expression before the clamp).
// Transitions (Cubical Marching Squares): a coarse cube with an h cube across a face or about an edge is a transition
// cube. Every edge an h cube touches is split into its 4 h edges and every face an h cube lies across is marched at h,
// with the h scan's values and crossings, so the coarse and h sides share each face's segments (marching squares with
// the marching-cubes table's own face rule: below-0.5 corners are cut off alone). A face between two coarse cubes
// pairs the crossings of its boundary cycle, h and 4h, by the same rule (each crossing into air with the next one).
// The segments close into loops in the cube; a loop is fanned about its centroid.
// A coarse cube reads C (the presenter's coarse skip, BrickPresentation.lodActive, leaves the bricks only coarse cubes
// read unwalked, their table words C or FAR; the reach read takes no C word). Its corner at lattice point p is the
// mean of the vertices p - 1 .. p over h for a nodal field (gridInfo.w < 1.5), vertex p - 1 over the 4h band for a phi
// field, read where a vertex lies in a C brick as bpCoarse's value (lodBlockTile), elsewhere as brickPhiAt's: the
// value latticeValue reads there once presentReach has made a C brick a block, so a corner both a coarse cube and an
// h cube or a transition read classifies alike. extractCoarseMain computes each coarse block's 27 corner points once
// and writes each crossing coarse cube and each transition cube as a record (lodRecord): its base, its flags and its
// eight corners, so the polygonise kernels read no vertex for them.
fn lodBound(n:u32)->u32{return n+u32(max(-u.gridInfo.x,0.0));}
// A record: five worklist entries, base x and z in x, base y in y's low 12 bits and the transition flags above (the
// source's lattice is under 4096 high), then the corners (MC order) two an entry. The plain coarse cubes' records
// follow the h cubes (from activeCubeCount, coarseCubeCount of them), the transitions' run down from the worklist's end
// (mixedCubeCount, the mixed cubes' place, which a brick source's scan never uses).
const LOD_RECORD=5u;
fn lodRecord(at:u32,base:vec3i,flags:u32,corners:ptr<function,array<f32,8>>){
  activeCubes[at]=vec2u(u32(base.x)|(u32(base.z)<<16u),u32(base.y)|(flags<<12u));
  for(var k=0u;k<4u;k++){activeCubes[at+1u+k]=bitcast<vec2u>(vec2f((*corners)[2u*k],(*corners)[2u*k+1u]));}
}
fn lodReadRecord(at:u32,base:ptr<function,vec3i>,corners:ptr<function,array<f32,8>>)->u32{
  let entry=activeCubes[at];*base=vec3i(i32(entry.x&0xffffu),i32(entry.y&0xfffu),i32(entry.x>>16u));
  for(var k=0u;k<4u;k++){let c=bitcast<vec2f>(activeCubes[at+1u+k]);(*corners)[2u*k]=c.x;(*corners)[2u*k+1u]=c.y;}
  return entry.y>>12u;
}
// The records' room: the h cubes and both record runs within the worklist.
fn lodRecordsFit()->bool{
  return atomicLoad(&drawArgs.activeCubeCount)+LOD_RECORD*(atomicLoad(&drawArgs.coarseCubeCount)+atomicLoad(&drawArgs.mixedCubeCount))<=arrayLength(&activeCubes);
}
// A coarse crossing's normal: C's node gradients (central differences, 4h apart) at the cube's corners (corner c at
// node m + c, half a cell off the corner), trilinear across the cube: C0 across cubes, so 4h shading carries no Mach
// bands. The fallback where C is flat. lodGradients reads the cube's 8 nodes and their 24 outer face neighbours.
var<private> lodGrad:array<vec3f,8>;
fn lodNodeIn(T:vec3i)->bool{return all(T>=vec3i(0))&&all(4*T<=vec3i(bpU3(12u)));}
fn lodGradients(m:vec3i){
  var node:array<f32,8>;
  for(var k=0u;k<lodBound(8u);k++){node[k]=bpCVertex(m+vec3i(i32(k&1u),i32((k>>1u)&1u),i32(k>>2u)));}
  for(var k=0u;k<lodBound(8u);k++){
    let o=vec3u(k&1u,(k>>1u)&1u,k>>2u);let n=m+vec3i(o);var g=vec3f(0.0);
    for(var a=0u;a<3u;a++){
      // A node's difference along axis a (twice the half-step): central, one-sided where a neighbour lies past the
      // lattice (C's far value there is no field). Its neighbour inside the cube is a staged node, the other a read.
      let bit=1u<<a;let e=lodAxis(a);let inner=node[k^bit];
      var up=inner;var down=inner;
      if(o[a]==0u){down=bpCVertex(n-e);}else{up=bpCVertex(n+e);}
      let hi=lodNodeIn(n+e);let lo=lodNodeIn(n-e);var d=0.0;
      if(hi&&lo){d=up-down;}else if(hi){d=2.0*(up-node[k]);}else if(lo){d=2.0*(node[k]-down);}
      g[a]=d;
    }
    lodGrad[k]=g;
  }
}
fn lodCubeNormal(lattice:vec3f,cubeBase:vec3f,fallback:vec3f)->vec3f{
  let f=clamp((lattice-cubeBase)/4.0,vec3f(0.0),vec3f(1.0));var g=vec3f(0.0);
  for(var k=0u;k<lodBound(8u);k++){
    let o=vec3u(k&1u,(k>>1u)&1u,k>>2u);let w=select(vec3f(1)-f,f,o!=vec3u(0u));
    g+=w.x*w.y*w.z*lodGrad[k];
  }
  let scaled=g*u.gridInfo.xyz/u.container.xyz;
  if(length(scaled)>1e-5){return normalize(scaled);}
  return fallback;
}
fn lodAxis(a:u32)->vec3i{return vec3i(select(0,1,a==0u),select(0,1,a==1u),select(0,1,a==2u));}
// The cube at offset n (in cubes) from octant o of a coarse block: in an h block when it leaves the block toward a
// neighbour whose mask bit is clear.
fn lodCubeFine(o:vec3u,n:vec3i,mask:u32)->bool{
  let q=vec3i(o)+n;
  let d=select(vec3i(0),select(vec3i(-1),vec3i(1),q>vec3i(1)),(q<vec3i(0))|(q>vec3i(1)));
  if(all(d==vec3i(0))){return false;}
  let k=u32(d.x+1+3*(d.y+1)+9*(d.z+1));
  return ((mask>>k)&1u)==0u;
}
// Bit 2a + s: face (axis a, side s) has h cubes across; bit 6 + 4a + sb + 2sc: the edge along axis a at side sb of
// axis (a + 1) mod 3 and sc of (a + 2) mod 3 has an h cube about it.
fn lodTransitionFlags(o:vec3u,mask:u32)->u32{
  var f=0u;
  for(var a=0u;a<3u;a++){
    let ea=lodAxis(a);let eb=lodAxis((a+1u)%3u);let ec=lodAxis((a+2u)%3u);
    if(lodCubeFine(o,-ea,mask)){f|=1u<<(2u*a);}
    if(lodCubeFine(o,ea,mask)){f|=1u<<(2u*a+1u);}
    for(var k=0u;k<4u;k++){
      let nb=eb*(2*i32(k&1u)-1);let nc=ec*(2*i32(k>>1u)-1);
      if(lodCubeFine(o,nb,mask)||lodCubeFine(o,nc,mask)||lodCubeFine(o,nb+nc,mask)){f|=1u<<(6u+4u*a+k);}
    }
  }
  return f;
}
// A crossing's key: its edge's local lower end q in [0, 4]^3 (3 bits an axis), the axis, and bit 11 for a 4h edge.
fn lodKey(q:vec3i,axis:u32,coarse:bool)->u32{return u32(q.x)|(u32(q.y)<<3u)|(u32(q.z)<<6u)|(axis<<9u)|select(0u,2048u,coarse);}
const LOD_MAXV=64u;
var<private> lodKeys:array<u32,64>;
var<private> lodLinks:array<u32,64>;
var<private> lodValues:array<vec2f,64>;
var<private> lodCount:u32;
var<private> lodBad:bool;
fn lodVertex(key:u32,values:vec2f)->u32{
  for(var i=0u;i<lodCount;i++){if(lodKeys[i]==key){return i;}}
  if(lodCount==LOD_MAXV){lodBad=true;return 0u;}
  lodKeys[lodCount]=key;lodValues[lodCount]=values;lodLinks[lodCount]=0xffffffffu;lodCount++;
  return lodCount-1u;
}
fn lodAttach(i:u32,j:u32){
  let l=lodLinks[i];
  if((l&0xffffu)==0xffffu){lodLinks[i]=(l&0xffff0000u)|j;}
  else if((l>>16u)==0xffffu){lodLinks[i]=(l&0xffffu)|(j<<16u);}
  else{lodBad=true;}
}
fn lodSegment(k1:u32,v1:vec2f,k2:u32,v2:vec2f){
  let i=lodVertex(k1,v1);let j=lodVertex(k2,v2);
  if(!lodBad){lodAttach(i,j);lodAttach(j,i);}
}
// A crossing keeps its edge's end values (low end first) from the face that found it: the h scan's latticeValue on an
// h edge, the coarse cube's corners (its record's) on a 4h edge. Each value site inlines brickPhiAt, so the kernel
// reads latticeValue at two sites (the fine face's points, the coarse face's walk): its Metal compile stays a few
// seconds.
// A face marched at h: 4 x 4 squares, corners in cycle order (i,j), (i+1,j), (i+1,j+1), (i,j+1); side k joins corner
// k to corner k + 1. Two crossed sides make one segment; four (a saddle) cut off each air corner with its two sides.
// A transition cube's side at a 4h corner is its coarse cube's corner (its record's), as the plain coarse cubes
// beside it classify it; at an h point latticeValue's. Crossing end values stay latticeValue's on h edges.
fn lodFineFace(base:vec3i,a:u32,s:u32,corners:ptr<function,array<f32,8>>){
  let b=(a+1u)%3u;let c=(a+2u)%3u;let ea=lodAxis(a);let eb=lodAxis(b);let ec=lodAxis(c);
  let plane=ea*(4*i32(s));
  var air=0u;var value:array<f32,25>;
  for(var t=0u;t<25u;t++){
    let q=plane+eb*i32(t%5u)+ec*i32(t/5u);let cq=vec3u(q/4);
    value[t]=latticeValue(base+q);
    let side=select(value[t],(*corners)[array<u32,8>(0u,1u,3u,2u,4u,5u,7u,6u)[cq.x+2u*cq.y+4u*cq.z]],t==0u||t==4u||t==20u||t==24u);
    if(side<0.5){air|=1u<<t;}
  }
  for(var j=0;j<4;j++){for(var i=0;i<4;i++){
    let at=u32(i+5*j);
    let corner=vec4u((air>>at)&1u,(air>>(at+1u))&1u,(air>>(at+6u))&1u,(air>>(at+5u))&1u);
    let q=plane+eb*i+ec*j;
    var side=array<u32,4>(lodKey(q,b,false),lodKey(q+eb,c,false),lodKey(q+ec,b,false),lodKey(q,c,false));
    var ends=array<vec2f,4>(vec2f(value[at],value[at+1u]),vec2f(value[at+1u],value[at+6u]),vec2f(value[at+5u],value[at+6u]),
      vec2f(value[at],value[at+5u]));
    var crossed=0u;var n=0u;
    for(var k=0u;k<4u;k++){if(corner[k]!=corner[(k+1u)%4u]){crossed|=1u<<k;n++;}}
    if(n==2u){
      var first=0xffffffffu;
      for(var k=0u;k<4u;k++){if((crossed&(1u<<k))!=0u){if(first==0xffffffffu){first=k;}else{lodSegment(side[first],ends[first],side[k],ends[k]);}}}
    }else if(n==4u){
      for(var k=0u;k<4u;k++){if(corner[k]==1u){lodSegment(side[(k+3u)%4u],ends[(k+3u)%4u],side[k],ends[k]);}}
    }
  }}
}
// A face between coarse cubes: its boundary cycle (0,0) -> (4,0) -> (4,4) -> (0,4), each of its four edges in h
// steps where split; each crossing into air pairs with the next crossing along the cycle.
fn lodCoarseFace(base:vec3i,a:u32,s:u32,flags:u32,corners:ptr<function,array<f32,8>>){
  let b=(a+1u)%3u;let c=(a+2u)%3u;let ea=lodAxis(a);let eb=lodAxis(b);let ec=lodAxis(c);
  let plane=ea*(4*i32(s));
  var start=array<vec3i,4>(plane,plane+4*eb,plane+4*eb+4*ec,plane+4*ec);
  var dir=array<vec3i,4>(eb,ec,-eb,-ec);var axis=array<u32,4>(b,c,b,c);
  var keys:array<u32,16>;var ends:array<vec2f,16>;var into:array<bool,16>;var n=0u;
  var p=start[0];var pValue=0.0;var pAir=false;let order=array<u32,8>(0u,1u,3u,2u,4u,5u,7u,6u);
  for(var e=0u;e<4u;e++){
    // The cube edge's index: its axis and the sides of the other two at its lower end.
    let lo=min(start[e],start[(e+1u)%4u]);let x=axis[e];
    let edge=4u*x+u32(lo[(x+1u)%3u]/4)+2u*u32(lo[(x+2u)%3u]/4);
    let split=(flags&(1u<<(6u+edge)))!=0u;
    let steps=select(1,4,split);let len=select(4,1,split);
    // Step -1 reads the cycle's start (one latticeValue site for the walk).
    for(var k=select(0,-1,e==0u);k<steps;k++){
      // A cube corner's side is the coarse cube's (lodFineFace).
      let next=select(p+dir[e]*len,p,k<0);let nextValue=latticeValue(base+next);let cn=vec3u(next/4);
      let nextAir=select(nextValue,(*corners)[order[cn.x+2u*cn.y+4u*cn.z]],all(next%4==vec3i(0)))<0.5;
      if(k>=0&&nextAir!=pAir){
        // A 4h edge's crossing interpolates the coarse cube's corners (MC order), an h edge's the two lattice values.
        var v=vec2f(pValue,nextValue);
        if(!split){
          let cp=vec3u(p/4);
          v=vec2f((*corners)[order[cp.x+2u*cp.y+4u*cp.z]],(*corners)[order[cn.x+2u*cn.y+4u*cn.z]]);
        }
        keys[n]=lodKey(min(p,next),x,!split);ends[n]=select(v.yx,v,e<2u);into[n]=nextAir;n++;
      }
      p=next;pValue=nextValue;pAir=nextAir;
    }
  }
  for(var k=0u;k<n;k++){if(into[k]){let m=(k+1u)%n;lodSegment(keys[k],ends[k],keys[m],ends[m]);}}
}
fn lodSurfaceVertex(base:vec3i,key:u32,v:vec2f,corners:ptr<function,array<f32,8>>,dims:vec3f)->SurfaceVertex{
  let q=vec3i(i32(key&7u),i32((key>>3u)&7u),i32((key>>6u)&7u));let x=(key>>9u)&3u;let coarse=(key&2048u)!=0u;
  let a=base+q;let b=a+lodAxis(x)*select(1,4,coarse);
  lodCNormals=coarse;
  return crossing(0u,1u,vec3f(a),vec3f(b),v.x,v.y,vec3f(base),4.0,corners,dims);
}
fn lodNext(i:u32,prev:u32)->u32{let l=lodLinks[i];let x=l&0xffffu;return select(x,l>>16u,x==prev);}
// A bad cube (more than 64 crossings, or a crossing without two segments) fails the mesh loudly: the allocator is
// pushed past any capacity, so the frame's diagnostics report a mesh overflow.
// A wall cap (extractCapMain): flags LOD_CAP | wall (0 x, 1 z) | high << 1 | split << 2; base the patch's first cube.
const LOD_CAP=0x40000u;
// A cap's vertex at tangent point t of the patch: the h edge from its slab cube's low point along the wall axis a,
// values 0 and 1 at its ends (crossing at t = 0.5, then surfaceContactLattice onto the wall plane, as crossing() puts an
// h cube's), its normal the axis outward (surfaceNormal of the 0/1 cube). Not crossing() itself: the transition
// kernel's Metal compile stays small.
fn lodCapPoint(base:vec3i,a:u32,t:vec2i,dims:vec3f,normal:vec3f)->SurfaceVertex{
  let b=(a+1u)%3u;let c=(a+2u)%3u;
  var lo=base;lo[b]+=t.x;lo[c]+=t.y;let hi=lo+lodAxis(a);
  let lattice=surfaceContactLattice(vec3f(lo),vec3f(hi),0.5,1.0,vec2f(surfaceHaloClearance(lo),surfaceHaloClearance(hi)));
  var at=lattice;if(renderErosion()!=0.0){at=erodeFine(lattice,erosionField(lattice));}
  return SurfaceVertex(vec4f(latticeWorld(at,dims),1.0),vec4f(normal,0.0));
}
// The cap's boundary cycle (0,0) -> (4,0) -> (4,4) -> (0,4), its sides -c, +b, +c, -b, each in h steps where split:
// two triangles from corner (0,0) when no side is split, else a fan about the centre (2,2).
fn lodEmitCap(base:vec3i,flags:u32){
  let a=select(0u,2u,(flags&1u)!=0u);let high=(flags&2u)!=0u;let split=(flags>>2u)&15u;let dims=u.gridInfo.xyz;
  var normal=vec3f(0.0);normal[a]=select(-1.0,1.0,high);
  let triangles=select(4u+3u*countOneBits(split),2u,split==0u);
  let usable=arrayLength(&vertices)-arrayLength(&vertices)%3u;
  let slot=atomicAdd(&drawArgs.vertexAllocator,3u*triangles);
  let fitted=u32(clamp(i32(usable)-i32(slot),0,i32(3u*triangles)));
  if(fitted>0u){atomicAdd(&drawArgs.vertexCount,fitted);}
  emitSlot=slot;emitLimit=usable;
  let hub=lodCapPoint(base,a,select(vec2i(2,2),vec2i(0,0),split==0u),dims,normal);
  let dir=array<vec2i,4>(vec2i(1,0),vec2i(0,1),vec2i(-1,0),vec2i(0,-1));let side=array<u32,4>(2u,1u,3u,0u);
  var p=vec2i(0,0);var last=lodCapPoint(base,a,p,dims,normal);
  for(var e=0u;e<4u;e++){
    let fine=((split>>side[e])&1u)!=0u;
    for(var k=0;k<select(1,4,fine);k++){
      p+=dir[e]*select(4,1,fine);
      let v=lodCapPoint(base,a,p,dims,normal);
      if(split!=0u||(e!=0u&&e!=3u)){emitTriangle(hub,last,v);}
      last=v;
    }
  }
}
const LOD_FAIL=0x40000000u;
// The wall caps on the worklist's tail (extractCapMain), their own kernel beside the transitions'.
// The serial form, a lane a cap (lodEmitCap's walk): the A/B reference for polygoniseCapMain (the games harness's
// EXTRACT_PARTS=tick:K with EXTRACT_CAP_AB=1). Not dispatched.
@compute @workgroup_size(64)
fn polygoniseCapSerialMain(@builtin(global_invocation_id) gid:vec3u){
  udrInit();
  if(gid.x>=atomicLoad(&drawArgs.mixedCubeCount)||!lodRecordsFit()){return;}
  // A cap's record is its header alone (extractCapMain): the transitions' kernel raises LOD_FAIL for both.
  let entry=activeCubes[arrayLength(&activeCubes)-LOD_RECORD*(gid.x+1u)];let flags=entry.y>>12u;
  if((flags&LOD_CAP)==0u){return;}
  let base=vec3i(i32(entry.x&0xffffu),i32(entry.y&0xfffu),i32(entry.x>>16u));
  // The wall i and octant of the cap; each side splits toward a neighbour patch that is not a cap.
  let i=2u*(flags&1u)+((flags>>1u)&1u);var g=vec3u(base)/4u;g[select(0u,2u,(flags&1u)!=0u)]=0u;
  var split=0u;for(var n=0u;n<4u;n++){if(!lodCapMarked(i,g,n)){split|=1u<<n;}}
  lodEmitCap(base,flags|(split<<2u));
}
// The wall caps a workgroup each (dispatchArgs[3]: a workgroup a transition record, folded at 65535): lane 0 reads the
// record, finds its split sides (lodCapMarked) and allocates its triangles as lodEmitCap does; lane m < N then computes
// point m of the boundary cycle (N <= 17, the walk's points in order, (0, 0) at both ends) and lane 17 the hub, each
// lodCapPoint's call alone; lane m >= 1 emits triangle (hub, point m - 1, point m) at the walk's own slot. The same
// points, triangles and order as lodEmitCap, which ran up to 18 lodCapPoint calls (a contact probe and the erosion's
// 27-read stencil each) one after another in one lane, a single workgroup holding every cap.
const LOD_CAP_HUB=17u;
var<workgroup> lodCapHeader:vec4u;
var<workgroup> lodCapAlloc:vec2u;
var<workgroup> lodCapPoints:array<SurfaceVertex,18>;
// Point m of a cap's boundary cycle (sides -c, +b, +c, -b; four h steps on a split side, one 4h step otherwise) and
// the side it ends.
fn lodCapWalk(split:u32,m:u32,side:ptr<function,u32>)->vec2i{
  let dir=array<vec2i,4>(vec2i(1,0),vec2i(0,1),vec2i(-1,0),vec2i(0,-1));let which=array<u32,4>(2u,1u,3u,0u);
  var p=vec2i(0,0);var at=0u;*side=0u;
  for(var e=0u;e<4u;e++){
    let fine=((split>>which[e])&1u)!=0u;
    for(var k=0;k<select(1,4,fine);k++){if(at==m){return p;}p+=dir[e]*select(4,1,fine);at++;*side=e;}
  }
  return p;
}
@compute @workgroup_size(32)
fn polygoniseCapMain(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lane:u32){
  udrInit();
  if(lane==0u){
    let r=wid.y*65535u+wid.x;var header=vec4u(0u);
    if(r<atomicLoad(&drawArgs.mixedCubeCount)&&lodRecordsFit()){
      let entry=activeCubes[arrayLength(&activeCubes)-LOD_RECORD*(r+1u)];let flags=entry.y>>12u;
      if((flags&LOD_CAP)!=0u){
        let base=vec3u(entry.x&0xffffu,entry.y&0xfffu,entry.x>>16u);
        let i=2u*(flags&1u)+((flags>>1u)&1u);var g=base/4u;g[select(0u,2u,(flags&1u)!=0u)]=0u;
        var split=0u;for(var n=0u;n<4u;n++){if(!lodCapMarked(i,g,n)){split|=1u<<n;}}
        let triangles=select(4u+3u*countOneBits(split),2u,split==0u);
        let usable=arrayLength(&vertices)-arrayLength(&vertices)%3u;
        let slot=atomicAdd(&drawArgs.vertexAllocator,3u*triangles);
        let fitted=u32(clamp(i32(usable)-i32(slot),0,i32(3u*triangles)));
        if(fitted>0u){atomicAdd(&drawArgs.vertexCount,fitted);}
        lodCapAlloc=vec2u(slot,usable);header=vec4u(base,flags|(split<<2u));
      }
    }
    lodCapHeader=header;
  }
  let header=workgroupUniformLoad(&lodCapHeader);let alloc=workgroupUniformLoad(&lodCapAlloc);
  if(header.w==0u){return;}
  let base=vec3i(header.xyz);let flags=header.w;
  let a=select(0u,2u,(flags&1u)!=0u);let high=(flags&2u)!=0u;let split=(flags>>2u)&15u;let dims=u.gridInfo.xyz;
  var normal=vec3f(0.0);normal[a]=select(-1.0,1.0,high);
  let count=1u+4u-countOneBits(split)+4u*countOneBits(split);
  var side=0u;
  if(lane<count){lodCapPoints[lane]=lodCapPoint(base,a,lodCapWalk(split,lane,&side),dims,normal);}
  if(lane==LOD_CAP_HUB){lodCapPoints[LOD_CAP_HUB]=lodCapPoint(base,a,select(vec2i(2,2),vec2i(0,0),split==0u),dims,normal);}
  workgroupBarrier();
  if(lane==0u||lane>=count){return;}
  // Unsplit, only the +b and +c sides' steps (points 2 and 3) emit: two triangles from corner (0, 0).
  if(split==0u&&(side==0u||side==3u)){return;}
  emitSlot=alloc.x+3u*select(lane-1u,lane-2u,split==0u);emitLimit=alloc.y;
  emitTriangle(lodCapPoints[LOD_CAP_HUB],lodCapPoints[lane-1u],lodCapPoints[lane]);
}
// A plain coarse cube (its record after the h cubes): the classic marching-cubes cube of its 4h corners, each
// crossing's normal lodCubeNormal's. Its own kernel, so neither the h polygonise nor the transitions carry the other's
// registers.
@compute @workgroup_size(64)
fn polygoniseCoarseMain(@builtin(global_invocation_id) gid:vec3u){
  udrInit();
  if(gid.x>=atomicLoad(&drawArgs.coarseCubeCount)){return;}
  if(!lodRecordsFit()){if(gid.x==0u){atomicAdd(&drawArgs.vertexAllocator,LOD_FAIL);}return;}
  var base=vec3i(0);var value:array<f32,8>;
  _=lodReadRecord(atomicLoad(&drawArgs.activeCubeCount)+LOD_RECORD*gid.x,&base,&value);
  let count=3u*cubeTriangleCount(&value);
  if(count==0u){return;}
  let usable=arrayLength(&vertices)-arrayLength(&vertices)%3u;
  let slot=atomicAdd(&drawArgs.vertexAllocator,count);
  let fitted=u32(clamp(i32(usable)-i32(slot),0,i32(count)));
  if(fitted>0u){atomicAdd(&drawArgs.vertexCount,fitted);}
  emitSlot=slot;emitLimit=usable;
  lodGradients(base>>vec3u(2u));
  let offsets=array<vec3i,8>(vec3i(0,0,0),vec3i(1,0,0),vec3i(1,1,0),vec3i(0,1,0),vec3i(0,0,1),vec3i(1,0,1),vec3i(1,1,1),vec3i(0,1,1));
  var p=array<vec3f,8>();
  for(var i=0;i<8;i+=1){p[i]=vec3f(base+offsets[i]*4);}
  lodCNormals=true;
  polygoniseCube(&p,&value,vec3f(base),4.0,u.gridInfo.xyz);
}
@compute @workgroup_size(64)
fn polygoniseTransitionMain(@builtin(global_invocation_id) gid:vec3u){
  udrInit();
  if(gid.x>=atomicLoad(&drawArgs.mixedCubeCount)){return;}
  if(!lodRecordsFit()){if(gid.x==0u){atomicAdd(&drawArgs.vertexAllocator,LOD_FAIL);}return;}
  var base=vec3i(0);var corners:array<f32,8>;
  let flags=lodReadRecord(arrayLength(&activeCubes)-LOD_RECORD*(gid.x+1u),&base,&corners);
  if((flags&LOD_CAP)!=0u){return;}
  lodCount=0u;lodBad=false;
  for(var f=0u;f<6u;f++){if((flags&(1u<<f))!=0u){lodFineFace(base,f>>1u,f&1u,&corners);}else{lodCoarseFace(base,f>>1u,f&1u,flags,&corners);}}
  for(var i=0u;i<lodCount;i++){if((lodLinks[i]>>16u)==0xffffu){lodBad=true;}}
  if(lodBad){atomicAdd(&drawArgs.vertexAllocator,LOD_FAIL);return;}
  if(lodCount==0u){return;}
  lodGradients(base>>vec3u(2u));
  // Loops: a loop of three is one triangle, a longer one (or a two-vertex sliver) n about its centroid.
  var seen=vec2u(0u);var triangles=0u;
  for(var s=0u;s<lodCount;s++){
    if(((seen[s>>5u]>>(s&31u))&1u)!=0u){continue;}
    var prev=0xffffu;var at=s;var n=0u;
    loop{seen[at>>5u]|=1u<<(at&31u);n++;let next=lodNext(at,prev);prev=at;at=next;if(at==s||n>LOD_MAXV){break;}}
    triangles+=select(n,1u,n==3u);
  }
  let usable=arrayLength(&vertices)-arrayLength(&vertices)%3u;
  let slot=atomicAdd(&drawArgs.vertexAllocator,3u*triangles);
  let fitted=u32(clamp(i32(usable)-i32(slot),0,i32(3u*triangles)));
  if(fitted>0u){atomicAdd(&drawArgs.vertexCount,fitted);}
  emitSlot=slot;emitLimit=usable;
  let dims=u.gridInfo.xyz;
  seen=vec2u(0u);
  for(var s=0u;s<lodCount;s++){
    if(((seen[s>>5u]>>(s&31u))&1u)!=0u){continue;}
    var prev=0xffffu;var at=s;var n=0u;
    loop{seen[at>>5u]|=1u<<(at&31u);n++;let next=lodNext(at,prev);prev=at;at=next;if(at==s||n>LOD_MAXV){break;}}
    // One walk with one vertex site and one triangle site (inlined crossing()s made the Metal compile run for minutes):
    // a loop longer than three sums its n vertices for the centre, then goes round again (n + 1 vertices) fanning
    // about it; a loop of three is one triangle.
    var sum=vec3f(0.0);var normal=vec3f(0.0);var centre:SurfaceVertex;var first:SurfaceVertex;var last:SurfaceVertex;
    for(var i=select(0u,n,n==3u);i<2u*n+1u;i++){
      if(i==n){prev=0xffffu;at=s;if(n!=3u){centre=SurfaceVertex(vec4f(sum/f32(n),1.0),vec4f(normalize(normal),0.0));}}
      let v=lodSurfaceVertex(base,lodKeys[at],lodValues[at],&corners,dims);
      let next=lodNext(at,prev);prev=at;at=next;
      if(i<n){sum+=v.position.xyz;normal+=v.normal.xyz;continue;}
      let k=i-n;var hub=centre;var emit=k>0u;
      if(n==3u){hub=first;emit=k==2u;}
      if(emit){emitTriangle(hub,last,v);}
      if(k==0u){first=v;}
      last=v;
    }
  }
}

@compute @workgroup_size(4, 4, 4)
fn extractMain(@builtin(global_invocation_id) gid: vec3u) {
  udrInit();
  classifyCube(vec3i(gid));
}

// Adjacent dense cubes share their scalar corners. Load each of a 4^3
// workgroup's 5^3 lattice values once; classification and polygonisation
// retain exactly the same samples, arithmetic and surface cases.
var<workgroup> denseClassifyValues:array<f32,125>;
var<workgroup> denseNodalPhi:array<f32,216>;
// The 4^3 cube bases of workgroup position group (called from uniform control flow: two barriers).
fn denseClassifyGroup(group:vec3u,local:vec3u,lane:u32){
  denseGroupValues(group,lane);
  let base=group*4u+local;
  if(!umPresentationEnabled()&&any(base>=vec3u(u.gridInfo.xyz)+1u)){return;}
  let offsets=array<vec3u,8>(vec3u(0,0,0),vec3u(1,0,0),vec3u(1,1,0),vec3u(0,1,0),
    vec3u(0,0,1),vec3u(1,0,1),vec3u(1,1,1),vec3u(0,1,1));
  var value:array<f32,8>;
  for(var i=0u;i<8u;i++){let p=local+offsets[i];value[i]=denseClassifyValues[p.x+5u*(p.y+5u*p.z)];}
  classifyCubeValues(vec3i(base),1u,&value);
}
// Group position group's 5^3 lattice values into denseClassifyValues (two barriers: from uniform control flow).
fn denseGroupValues(group:vec3u,lane:u32){
  let dims=vec3u(u.gridInfo.xyz);
  let nodal=!umPresentationEnabled()&&u.gridInfo.w<1.5&&all(contourFieldDims()==dims+1u);
  if(nodal){
    for(var slot=lane;slot<216u;slot+=64u){
      let p=vec3u(slot%6u,(slot/6u)%6u,slot/36u);
      denseNodalPhi[slot]=contourFieldAt(vec3i(group*4u+p)-vec3i(1));
    }
  }
  workgroupBarrier();
  for(var slot=lane;slot<125u;slot+=64u){
    let q=vec3u(slot%5u,(slot/5u)%5u,slot/25u);let p=group*4u+q;
    var value=0.0;
    if(nodal){
      if(p.x>0u&&p.z>0u&&p.x<dims.x+1u&&p.z<dims.z+1u&&p.y<dims.y+1u){
        var cell=q;if(p.y==0u){cell.y=1u;}
        var phi=0.0;
        for(var k=0u;k<8u;k++){let c=cell+vec3u(k&1u,(k>>1u)&1u,k>>2u);phi+=denseNodalPhi[c.x+6u*(c.y+6u*c.z)];}
        value=0.5-0.125*phi/(u.container.y/u.gridInfo.y)+thinSheetDilation();
      }
    }else{value=latticeValue(vec3i(p));}
    denseClassifyValues[slot]=value;
  }
  workgroupBarrier();
}
@compute @workgroup_size(4,4,4)
fn extractSharedMain(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_id) local:vec3u,@builtin(local_invocation_index) lane:u32){
  udrInit();
  denseClassifyGroup(group,local,lane);
}
// The full scan over the source's listed blocks (DenseLevelSetVolumeConsumerSource.surfaceBlocks): eight workgroups a
// block, octant o of block K the workgroup position 2K + o, the full scan's own expression (denseClassifyGroup). A cube
// outside every listed block holds no crossing (the source's superset), so the crossing cubes are the full scan's set;
// the worklist's order is the appends' either way.
@group(0) @binding(29) var<storage,read> surfaceBlocks:array<u32>;
var<workgroup> surfaceBlockGroup:vec4u;
@compute @workgroup_size(4,4,4)
fn extractBlocksMain(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_id) local:vec3u,@builtin(local_invocation_index) lane:u32){
  udrInit();
  if(lane==0u){
    let entry=wid.y*${SURFACE_BLOCK_FOLD}u+(wid.x>>3u);var g=vec4u(0u);
    if(entry<surfaceBlocks[3]){
      let key=surfaceBlocks[${SURFACE_BLOCK_HEADER_WORDS}u+entry];let o=wid.x&7u;
      // A coarse block (key bit 30) under the surface LOD is extractCoarseMain's.
      let gg=2u*vec3u(key&1023u,(key>>10u)&1023u,(key>>20u)&1023u)+vec3u(o&1u,(o>>1u)&1u,o>>2u);
      // A coarse block (key bit 30) and a wall octant under the surface LOD are extractCoarseMain's and extractCapMain's.
      if(!lodSurface()||((key&0x40000000u)==0u&&lodWallOctant(gg)==0u)){g=vec4u(gg,1u);}
    }
    surfaceBlockGroup=g;
  }
  let g=workgroupUniformLoad(&surfaceBlockGroup);
  if(g.w==0u){return;}
  denseClassifyGroup(g.xyz,local,lane);
}
// The surface LOD on: a brick source's (brickField.cells.w bit 1); solids clip the h scan's values (surfaceClipValue),
// and the count-only benchmark counts h cubes.
fn lodSurface()->bool{return (brickField.cells.w&2u)!=0u&&!surfaceHasSolids()&&!countOnly;}
// The coarse blocks (surfaceCoarseHeader: the coarse list after the keys), a lane an octant: one 4h cube, or a
// transition cube where an h cube lies across a face or about an edge (the block's 27-bit coarse mask). Its own
// kernel, so the h scan (extractBlocksMain) keeps its registers and occupancy.
// A workgroup takes eight coarse blocks (a lane a cube, octant o of block e = lane / 8). Their corners are computed once
// a block (the 27 lattice points 4(2K + j), j in 0..2), from the block's C inputs staged in workgroup memory: the C
// nodes and candidate tiles 2K - 1 .. 2K + 2 (bpCVertex, bpCandidate) and the C kind of the vertex bricks K - 1 ..
// K + 1. Every coarse cube goes to a record (lodRecord): a transition (flags) for polygoniseTransitionMain, a plain one
// crossing 0.5 for polygoniseCoarseMain.
var<workgroup> lodWNode:array<f32,512>;
var<workgroup> lodWCand:array<atomic<u32>,16>;
var<workgroup> lodWKindC:array<atomic<u32>,8>;
var<workgroup> lodWCorner:array<f32,216>;
// bpCoarse(v) from block e's staged nodes (origin t0 = 2K - 1), bit for bit: its tile choice, weights and order of
// terms. v lies in 4P - 1 .. 4P for a corner point P in 2K .. 2K + 2: its tile in P - 1 .. P, and the nodes of nonzero
// weight in P - 1 .. P (a vertex on a tile's face takes weight 0 past it), all within the staged 2K - 1 .. 2K + 2.
fn lodBlockTile(e:u32,t0:vec3i,v:vec3i)->f32{
  let tA=v>>vec3u(2u);let inside=(v-4*tA)!=vec3i(0);var T=vec3i(0);var found=false;
  for(var k=0u;k<lodBound(8u);k++){
    let corner=vec3u(k&1u,(k>>1u)&1u,k>>2u);
    if(any(inside&(corner==vec3u(0u)))){continue;}
    let l=vec3u(tA+vec3i(corner)-vec3i(1)-t0);let bit=l.x+4u*l.y+16u*l.z;
    if(((atomicLoad(&lodWCand[2u*e+(bit>>5u)])>>(bit&31u))&1u)!=0u){T=tA+vec3i(corner)-vec3i(1);found=true;break;}
  }
  if(!found){return bitcast<f32>(bpU(2u));}
  let t=vec3f(v-4*T)/4.0;var values:array<f32,8>;let n=vec3u(T-t0);
  for(var k=0u;k<lodBound(8u);k++){
    let corner=vec3u(k&1u,(k>>1u)&1u,k>>2u);let w=select(vec3f(1)-t,t,corner!=vec3u(0));let weight=w.x*w.y*w.z;
    if(weight>0.0){let q=n+corner;values[k]=weight*lodWNode[64u*e+q.x+4u*q.y+16u*q.z];}
  }
  return ((values[0]+values[5])+(values[1]+values[4]))+((values[2]+values[7])+(values[3]+values[6]));
}
@compute @workgroup_size(64)
fn extractCoarseMain(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lane:u32){
  udrInit();
  let header=${SURFACE_BLOCK_HEADER_WORDS}u+(arrayLength(&surfaceBlocks)-3u*${SURFACE_BLOCK_HEADER_WORDS}u)/4u;
  let i=(wid.y*${SURFACE_BLOCK_FOLD}u+wid.x)*64u+lane;let entry=i>>3u;let e=lane>>3u;let o=i&7u;
  let live=lodSurface()&&entry<surfaceBlocks[header+3u];
  let at=header+${SURFACE_BLOCK_HEADER_WORDS}u+2u*min(entry,surfaceBlocks[header+3u]);
  var key=0u;if(live){key=surfaceBlocks[at];}
  let K=vec3i(vec3u(key&1023u,(key>>10u)&1023u,(key>>20u)&1023u));let t0=2*K-vec3i(1);
  if(lane<16u){atomicStore(&lodWCand[lane],0u);}
  if(lane<8u){atomicStore(&lodWKindC[lane],0u);}
  workgroupBarrier();
  if(live){
    for(var r=0u;r<lodBound(8u);r++){
      let idx=8u*o+r;let T=t0+vec3i(i32(idx&3u),i32((idx>>2u)&3u),i32(idx>>4u));
      lodWNode[64u*e+idx]=bpCVertex(T);
      if(bpCandidate(T)){atomicOr(&lodWCand[2u*e+(idx>>5u)],1u<<(idx&31u));}
    }
    for(var j=o;j<27u;j+=8u){
      let B=K-vec3i(1)+vec3i(i32(j%3u),i32((j/3u)%3u),i32(j/9u));let pv=bpU3(4u);
      if(all(B>=vec3i(0))&&all(vec3u(B)<pv)&&(extractBulk[32u+u32(B.x)+pv.x*(u32(B.y)+pv.y*u32(B.z))]>>30u)==${BRICK_PHI_KIND.C}u){atomicOr(&lodWKindC[e],1u<<j);}
    }
  }
  workgroupBarrier();
  if(live){
    let h=u.container.y/u.gridInfo.y;let band=4.0*u.container.y/max(u.gridInfo.y,1.0);
    let phiMode=u.gridInfo.w>=1.5;let nodal=!phiMode&&all(contourFieldDims()==vec3u(vec3i(u.gridInfo.xyz))+1u);
    let reads=select(1u,8u,nodal);let kinds=atomicLoad(&lodWKindC[e]);let cells=vec3i(bpU3(8u));
    for(var j=o;j<27u;j+=8u){
      let p=8*K+4*vec3i(i32(j%3u),i32((j/3u)%3u),i32(j/9u));var phi=0.0;
      for(var k=0u;k<lodBound(reads);k++){
        let v=p-vec3i(1)+vec3i(i32(k&1u),i32((k>>1u)&1u),i32(k>>2u));
        let b=vec3u((v>>vec3u(3u))-K+vec3i(1));
        if(all(v>=vec3i(0))&&all(v<=cells)&&((kinds>>(b.x+3u*b.y+9u*b.z))&1u)!=0u){phi+=bpPresented(lodBlockTile(e,t0,v));}else{phi+=brickReach(v);}
      }
      lodWCorner[27u*e+j]=select(select(phi,0.5-phi/band,phiMode),0.5-0.125*phi/h+thinSheetDilation(),nodal);
    }
  }
  workgroupBarrier();
  if(!live){return;}
  let g=2u*vec3u(K)+vec3u(o&1u,(o>>1u)&1u,o>>2u);
  let base=vec3i(4u*g);let flags=lodTransitionFlags(g&vec3u(1u),surfaceBlocks[at+1u]);
  let offsets=array<vec3u,8>(vec3u(0,0,0),vec3u(1,0,0),vec3u(1,1,0),vec3u(0,1,0),vec3u(0,0,1),vec3u(1,0,1),vec3u(1,1,1),vec3u(0,1,1));
  var value:array<f32,8>;let oc=vec3u(o&1u,(o>>1u)&1u,o>>2u);
  for(var c=0u;c<8u;c++){let q=oc+offsets[c];value[c]=lodWCorner[27u*e+q.x+3u*q.y+9u*q.z];}
  if(flags!=0u){
    let slot=atomicAdd(&drawArgs.mixedCubeCount,1u);let capacity=arrayLength(&activeCubes);
    if(LOD_RECORD*(slot+1u)<=capacity){lodRecord(capacity-LOD_RECORD*(slot+1u),base,flags,&value);}
  }else if(cubeHoldsSurface(&value)){
    let at=atomicLoad(&drawArgs.activeCubeCount)+LOD_RECORD*atomicAdd(&drawArgs.coarseCubeCount,1u);
    if(at+LOD_RECORD<=arrayLength(&activeCubes)){lodRecord(at,base,0u,&value);}
  }
}
// The x and z halo planes an octant (4^3 cubes at 4 g) holds a cube on: bit 0 x low, 1 x high, 2 z low, 3 z high.
fn lodWallOctant(g:vec3u)->u32{
  let d=vec3u(u.gridInfo.xyz);var w=0u;
  if(g.x==0u){w|=1u;}if(4u*g.x<=d.x&&d.x<4u*g.x+4u){w|=2u;}
  if(g.z==0u){w|=4u;}if(4u*g.z<=d.z&&d.z<4u*g.z+4u){w|=8u;}
  return w;
}
// Wall patch n of an octant (wall: axis a, the high plane or not; its slab cube local s on a): the 4x4 slab cubes at
// tangent offset n (-b, +b, -c, +c, or 4 its own) from the octant's. Its halo plane is 0 by construction (latticeValue
// past the cells), so the 16 cubes are one plane when its 5x5 inner points are all deep (lodDeep).
fn lodCapInner(g:vec3u,a:u32,high:bool,n:u32,k:u32)->vec3i{
  let b=(a+1u)%3u;let c=(a+2u)%3u;let d=vec3i(u.gridInfo.xyz);
  var p=vec3i(4u*g);p[a]=select(1,d[a],high);
  let off=array<vec2i,5>(vec2i(-4,0),vec2i(4,0),vec2i(0,-4),vec2i(0,4),vec2i(0,0))[n];
  p[b]+=off.x+i32(k%5u);p[c]+=off.y+i32(k/5u);
  return p;
}
// Deep water at a lattice value: phi <= -2h, the field mode's own scale (nodal 0.5 - phi/h, unclamped; phi mode's
// occupancy 0.5 - phi/4h saturates at 1 there). Its wall vertex is the contact vertex on the wall plane at the point
// (surfaceContactLattice), so a cap over deep points meets its h neighbours' wall vertices exactly.
fn lodDeep(v:f32)->bool{return v>=select(1.0,2.5,u.gridInfo.w<1.5);}
// The wall patches' marks (extractCapMain: 1 where the patch is a cap, after a clear each extraction) in the window
// list's words, which a brick source never uses (no window pool: ensureSurfaceWindows sizes them for the marks): wall i
// (x low, x high, z low, z high), the patch at octant g's tangential position (g[b], g[c]), dims / 4 + 1 an axis.
fn lodCapPatch(i:u32,g:vec3u)->u32{
  let e=vec3u(u.gridInfo.xyz)/4u+1u;let a=select(0u,2u,i>=2u);let b=(a+1u)%3u;let c=(a+2u)%3u;
  return select(0u,2u*e.y*e.z,i>=2u)+(i&1u)*e[b]*e[c]+g[b]+e[b]*g[c];
}
// Whether neighbour patch n (-b, +b, -c, +c) of wall i's patch at octant g is a cap: one below the floor holds no cube
// (a cap: no split there); one past the box or unlisted is not.
fn lodCapMarked(i:u32,g:vec3u,n:u32)->bool{
  let a=select(0u,2u,i>=2u);let t=select(1u+a,2u+a,n>=2u)%3u;var q=vec3i(g);q[t]+=select(-1,1,(n&1u)!=0u);
  if(q.y<0){return true;}
  let e=vec3i(u.gridInfo.xyz)/4+1;if(any(q<vec3i(0))||any(q>=e)){return false;}
  let mark=lodCapPatch(i,vec3u(q));
  return mark<arrayLength(&surfaceWindows.windows)&&surfaceWindows.windows[mark]!=0u;
}
var<workgroup> capGroup:vec4u;
var<workgroup> capFail:atomic<u32>;
var<workgroup> capWalls:u32;
// The wall octants (the listed blocks on an x or z halo plane; surfaceWallHeader), the h scan's (denseClassifyGroup's
// values and cubes) but for each wall patch that is one plane: its 16 slab cubes become one cap (LOD_CAP, emitted by
// polygoniseCapMain, its sides split at h toward each neighbour patch that is not a cap: lodCapMarked).
@compute @workgroup_size(4,4,4)
fn extractCapMain(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_id) local:vec3u,@builtin(local_invocation_index) lane:u32){
  udrInit();
  if(lane==0u){
    var g=vec4u(0u);
    if(lodSurface()){
      let header=${SURFACE_BLOCK_HEADER_WORDS}u+3u*(arrayLength(&surfaceBlocks)-3u*${SURFACE_BLOCK_HEADER_WORDS}u)/4u+${SURFACE_BLOCK_HEADER_WORDS}u;
      let entry=wid.y*${SURFACE_BLOCK_FOLD}u+(wid.x>>3u);
      if(entry<surfaceBlocks[header+3u]){
        let key=surfaceBlocks[header+${SURFACE_BLOCK_HEADER_WORDS}u+entry];let o=wid.x&7u;
        let gg=2u*vec3u(key&1023u,(key>>10u)&1023u,(key>>20u)&1023u)+vec3u(o&1u,(o>>1u)&1u,o>>2u);
        let w=lodWallOctant(gg);if(w!=0u){g=vec4u(gg,w);}
      }
    }
    capGroup=g;atomicStore(&capFail,0u);
  }
  let g=workgroupUniformLoad(&capGroup);
  if(g.w==0u){return;}
  denseGroupValues(g.xyz,lane);
  // Own patches: wall i's inner plane from the h scan's values (fail bit i).
  for(var k=lane;k<100u;k+=64u){
    let i=k/25u;
    if(((g.w>>i)&1u)!=0u){
      let p=vec3u(lodCapInner(g.xyz,select(0u,2u,i>=2u),(i&1u)!=0u,4u,k%25u)-vec3i(4u*g.xyz));
      if(!lodDeep(denseClassifyValues[p.x+5u*(p.y+5u*p.z)])){atomicOr(&capFail,1u<<i);}
    }
  }
  workgroupBarrier();
  if(lane==0u){capWalls=g.w&~atomicLoad(&capFail);}
  let walls=workgroupUniformLoad(&capWalls);
  let base=g.xyz*4u+local;
  if(lane<4u&&((walls>>lane)&1u)!=0u){
    let a=select(0u,2u,lane>=2u);var b=vec3i(g.xyz*4u);b[a]=select(0,i32(u.gridInfo[a]),(lane&1u)!=0u);
    // A cap's tail record is its header alone (polygoniseCapMain reads no corners).
    let slot=atomicAdd(&drawArgs.mixedCubeCount,1u);let capacity=arrayLength(&activeCubes);
    if(LOD_RECORD*(slot+1u)<=capacity){activeCubes[capacity-LOD_RECORD*(slot+1u)]=vec2u(u32(b.x)|(u32(b.z)<<16u),u32(b.y)|((LOD_CAP|(a>>1u)|((lane&1u)<<1u))<<12u));}
    let mark=lodCapPatch(lane,g.xyz);if(mark<arrayLength(&surfaceWindows.windows)){surfaceWindows.windows[mark]=1u;}
  }
  if(any(base>=vec3u(u.gridInfo.xyz)+1u)){return;}
  // A capped wall's slab cubes are its cap's.
  for(var i=0u;i<4u;i++){
    if(((walls>>i)&1u)!=0u){let a=select(0u,2u,i>=2u);if(base[a]==select(0u,u32(u.gridInfo[a]),(i&1u)!=0u)){return;}}
  }
  let offsets=array<vec3u,8>(vec3u(0,0,0),vec3u(1,0,0),vec3u(1,1,0),vec3u(0,1,0),
    vec3u(0,0,1),vec3u(1,0,1),vec3u(1,1,1),vec3u(0,1,1));
  var value:array<f32,8>;
  for(var i=0u;i<8u;i++){let p=local+offsets[i];value[i]=denseClassifyValues[p.x+5u*(p.y+5u*p.z)];}
  classifyCubeValues(vec3i(base),1u,&value);
}

// Uniform Geometric: an exact test that a window of cubes holds no surface,
// from the 4h vertex base alone. Window g in [0, t]^3 is the cube bases
// 4g..4g+3 on each axis; their corner cells 4g-1..4g+3 lie in tiles g-1 and
// g. A cell of a 4h tile is sampled from its tile's eight corners only (a 4h
// owner is as wide as any stencil, so umSampleVertex takes its regular path),
// so while those eight tiles are 4h, every corner value is 0.5 - s/h with s
// in the hull of their 27 corner vertices g-1..g+1, or the wall halo's 0:
//   - all 27 above a margin: every corner is below 0.5 (the margin, 1e-6 h,
//     is far above the rounding of the interpolation and of 0.5 - s/h; the
//     halo's 0 is below 0.5 too), so no cube crosses;
//   - all 27 at or below zero and no corner in the x/z/upper halo: every
//     term of the interpolation is non-positive, so every corner is at least
//     0.5 (sign-exact) and no cube crosses.
// A NaN fails both tests. SOLID pages close the contour; an AIR page reads
// its sentinel image (a 4h tile word and far-air corners). No seed-box bound
// participates in classification.
// b is the block that lists the window and page its page: the window's
// tiles and vertices lie in that page or in the 26 around it, and its
// vertices g-1..g+1 are held at the walls of that block.
// Adjacent windows share their coarse stencil. The high half also lists
// window 8, so its union is seven samples wide (six on the low half).
var<workgroup> collectedCoarsePhi: array<f32, 343>;
fn uniformWindowQuiet(b: u32, page: vec3i, g: vec3u, cacheOrigin: vec3i) -> bool {

  // Only SOLID pages close the contour; AIR and resident pages stay open.
  // A BULK16 page (deep liquid) stores no tiles: its vertices are held.
  let low = vec3i(g) - vec3i(1);
  for (var k = 0u; k < umPresentationLoopBound(); k += 1u) {
    let tile = low + vec3i(umCorner(k, 2u));
    if (umPageKind(tile >> vec3u(3u)) >= UM_SOLID) { continue; }
    if (umTileWidth(umTileAt(vec3u(tile))) != 4u) { return false; }
  }
  let first = umWideVertexNearFromPage(b, page, low);
  let last = umWideVertexNearFromPage(b, page, low + vec3i(2));
  let margin = 1e-6 * u.container.y / u.gridInfo.y;
  var air = true;
  var liquid = uniformWindowInterior(vec3i(g));
  // Opaque bound (27): a literal lets Metal unroll the loads.
  for (var k = 0u; k < min(arrayLength(&umTopology), 27u); k += 1u) {
    let vertex = clamp(low + vec3i(umCorner(k, 3u)), first, last);
    let cached = vec3u(vertex - cacheOrigin);
    let phi = collectedCoarsePhi[cached.x + 7u * (cached.y + 7u * cached.z)];
    air = air && phi > margin;
    liquid = liquid && phi <= 0.0;
  }
  // Clipping can only remove liquid. Solid proximity matters solely for a liquid window.
  return air || (liquid && !surfaceWindowHasSolid(vec3i(g)));
}

// Two launches. The first runs one lane per window of every stored page
// and lists the windows that may hold surface; the second classifies only
// the listed windows' cubes, so the scan is the stored tiles plus the
// surface rather than n^3.
//
// A window is listed by one block, as its local window l in [0, 8]^3 of
// that block's page Q: window 8Q + l, the word (block << 12) | l.x |
// (l.y << 4) | (l.z << 8). The window's own page is its tile g's, g >> 3,
// where it is local 0..7. A window on a page's low face (g & 7 == 0 on an
// axis) also holds the last tiles of the page below: where its own page is
// not stored, the first stored page stepping down from it over those axes,
// in the order of the step's bits (x, then y, then z), lists it at local 8
// on the axes stepped. So every window with a stored tile among its eight
// is listed once, and a window with none is not: its tiles are AIR images
// or lie across a wall, and it holds no surface.
struct SurfaceWindows { count: atomic<u32>, windows: array<u32> }
@group(0) @binding(16) var<storage, read_write> surfaceWindows: SurfaceWindows;
// Whether stored block b lists the window at local l of its page.
fn uniformWindowListed(b: u32, l: vec3u) -> bool {
  let high = l == vec3u(8u);
  if (!any(high)) { return true; }
  let plane = (l & vec3u(7u)) == vec3u(0u);
  let mine = u32(high.x) | (u32(high.y) << 1u) | (u32(high.z) << 2u);
  for (var k = 0u; k < mine; k += 1u) {
    let step = vec3<bool>((k & 1u) != 0u, (k & 2u) != 0u, (k & 4u) != 0u);
    if (any(step & !plane)) { continue; }
    if (umBlockStored(umBlockNeighbour(b, vec3i(high) - vec3i(step)))) { return false; }
  }
  return true;
}
// Eight workgroups a block that can hold a page, a 4^3 group of its page's
// windows each: the block is the workgroup's. A lane is the window at its
// local l in [0, 7]^3, and one whose l is 7 on an axis also the windows at
// 8 there, where this block lists them.
@compute @workgroup_size(4, 4, 4)
fn collectWindowsMain(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) lane: vec3u) {
  udrInit();
  let b = 1u + (group.x >> 3u);
  let record = umBlockWord(b);
  let page = vec3i(umBlockPage(b));
  let windowHalf = vec3u(group.x & 1u, (group.x >> 1u) & 1u, (group.x >> 2u) & 1u);
  let cacheOrigin = 8 * page + vec3i(4u * windowHalf) - vec3i(1);
  // Load raw texels, retaining the original per-window wall clamp below.
  // Mapping each shared sample through umWideVertexNearFromPage instead
  // would change the diagonal wall rule at some page edges.
  let laneIndex = lane.x + 4u * (lane.y + 4u * lane.z);
  if (record != UM_FREE) {
    for (var i = laneIndex; i < 343u; i += 64u) {
      let local = vec3u(i % 7u, (i / 7u) % 7u, i / 49u);
      collectedCoarsePhi[i] = textureLoad(coarseVertexPhi, umWideVertexTexel(cacheOrigin + vec3i(local)), 0).x;
    }
  }
  // No storage-dependent return may precede this workgroup barrier.
  workgroupBarrier();
  if (record == UM_FREE) { return; }
  let own = 4u * windowHalf + lane;
  let last = own == vec3u(7u);
  for (var k = 0u; k < umPresentationLoopBound(); k += 1u) {
    let up = vec3<bool>((k & 1u) != 0u, (k & 2u) != 0u, (k & 4u) != 0u);
    if (any(up & !last)) { continue; }
    let l = select(own, vec3u(8u), up);
    let g = vec3u(8 * page) + l;
    if (!uniformWindowListed(b, l) || uniformWindowQuiet(b, page, g, cacheOrigin)) { continue; }
    let slot = atomicAdd(&surfaceWindows.count, 1u);
    if (slot < arrayLength(&surfaceWindows.windows)) { surfaceWindows.windows[slot] = (b << 12u) | l.x | (l.y << 4u) | (l.z << 8u); }
  }
}
// A BULK16 page (deep liquid, uniform-bulk-pages.ts) stores no tiles, so no
// block lists a window whose eight tiles hold none: where such a window
// meets a SOLID or AIR page (a wall, the floor), its surface comes from the
// slot store's live list instead, a workgroup a live slot (the launch sized
// by the live count, prepareBulkWindowsMain), its 64 lanes the page's
// windows l in [0, 8]^3 that leave the page (l = 0 or 8 on an axis; the
// others' tiles are all BULK16). The listing order is the blocks': the
// window's own page if BULK16, else the first BULK16 page stepping down from
// it in the order of the step's bits. Its word is the window itself, with
// BULK16_WINDOW set: uniformWindowHeader classes it the reference per cube.
// (A block is below 1 << 19, so no block's word has the bit.)
const BULK16_WINDOW = 0x80000000u;
@group(0) @binding(23) var<storage, read> extractBulk: array<u32>;
${bulk16LiveWGSL("extractBulk")}
fn bulkWindowListed(page: vec3i, l: vec3u) -> bool {
  let high = l == vec3u(8u);
  let plane = (l & vec3u(7u)) == vec3u(0u);
  let mine = u32(high.x) | (u32(high.y) << 1u) | (u32(high.z) << 2u);
  for (var k = 0u; k < mine; k += 1u) {
    let step = vec3<bool>((k & 1u) != 0u, (k & 2u) != 0u, (k & 4u) != 0u);
    if (any(step & !plane)) { continue; }
    if (umPageKind(page + vec3i(high) - vec3i(step)) == UM_BULK16) { return false; }
  }
  return true;
}
@compute @workgroup_size(64)
fn collectBulkWindowsMain(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) lane: u32) {
  udrInit();
  let live = extractBulkLive();
  for (var i = group.x; i < live; i += groups.x) {
    let page = extractBulkLivePage(i) - umFramePage();
    if (umPageKind(page) != UM_BULK16) { continue; }
    for (var w = lane; w < 729u; w += 64u) {
      let l = vec3u(w % 9u, (w / 9u) % 9u, w / 81u);
      if (all((l > vec3u(0u)) & (l < vec3u(8u)))) { continue; }
      let g = 8 * page + vec3i(l);
      var stored = false; var open = false;
      for (var k = 0u; k < umPresentationLoopBound(); k += 1u) {
        let kind = umPageKind((g - vec3i(1) + vec3i(umCorner(k, 2u))) >> vec3u(3u));
        stored = stored || kind == UM_RESIDENT;
        open = open || kind == UM_SOLID || kind == UM_AIR;
      }
      if (stored || !open || !bulkWindowListed(page, l)) { continue; }
      let slot = atomicAdd(&surfaceWindows.count, 1u);
      if (slot < arrayLength(&surfaceWindows.windows)) { surfaceWindows.windows[slot] = BULK16_WINDOW | u32(g.x) | (u32(g.y) << 10u) | (u32(g.z) << 20u); }
    }
  }
}
// A fixed launch of EXTRACTION_WINDOW_WORKGROUPS workgroups, each a
// contiguous share of the list, a window at a time: its 64 lanes one cube
// each as the full scan's are. (One workgroup per slot of the (t + 1)^3
// lattice paid 7 ns for every slot the list did not fill: 0.26 ms at 128^3,
// 1.6 at 256^3, at any detail. Fewer workgroups than this starve the launch
// where most windows are listed; striding the list measures the same but
// for 0.3 ms more at 256^3 Full.)
//
// The workgroup shares the window's samples. Its 64 cubes read the 125
// lattice values 4g..4g+4, whose cells 4g-1..4g+3 read the 216 vertices
// 4g-1..4g+4 and, where a tile is 4h, the 27 base vertices g-1..g+1: each
// is formed once in workgroup memory (every cube forming its own eight
// corners loads each vertex about nineteen times over). Lane 0 reads the
// list slot and classifies the window from the stencil words of its eight
// tiles; the lanes then fill the vertices, the cells and their cubes, a
// barrier between. The values are fieldCell's expressions over the same
// inputs; the full scan (extractMain), every cube through latticeValue, is
// the reference, and the extraction lane holds the two worklists equal.
//
// Measured and not kept: the list's quiet test extended to an all-h window
// (its 216 stored vertices), and the list as a word per window in lattice
// order. Both are exact; the first takes 0.13 ms off classify at 128^3 Full,
// and either changes the worklist's order, which costs polygonise 0.2 ms at
// partial detail: it is fastest behind this list.
// tiles:
//   x: the list word (WINDOW_NONE past the list)
//   y: the stencil word of the home tile: its neighbourhood holds every
//      tile around the window's vertices
//   z: a bit per tile g-1..g, set when its whole stencil is h
//   w: 0 the reference per cube, 1 every
//      tile of the window has an all-h stencil (every vertex is stored:
//      direct loads), 2 every tile is 4h (the base alone), 3 mixed
// g: the window, from its block's record. home: its home tile, the tile of
// its block's page at or next below tile g on every axis: a stored tile.
// Next below on an axis (the window is local 8 there), the home stencil
// ends at tile g: uniformWindowIncident reads the tiles past it.
// cube: the stencil word of the tile uniformNormalCube classes the window's
// cubes by (uniformCubeMixed): tiles.y unless that tile is not the home.
struct WindowHeader { tiles: vec4u, g: vec3i, block: u32, home: vec3i, cube: u32 }
var<workgroup> windowHeader: WindowHeader;
var<workgroup> windowRange: vec2u;
var<workgroup> windowBase: array<f32, 27>;
var<workgroup> windowVertex: array<f32, 216>;
var<workgroup> windowCell: array<f32, 125>;
const WINDOW_NONE = 0xffffffffu;
// A listed window whose every nodal input lies on one side of the contour
// holds no surface (uniformWindowQuiet's two tests, on the values the vertex
// phase has just formed: every cell of the window is a convex combination of
// them): its lanes skip the cells and the cubes.
// bit 0: a value not above the air margin; bit 1: one not at or below zero.
var<workgroup> windowSigns: atomic<u32>;
fn uniformWindowSign(phi: f32) -> u32 {
  let margin = 1e-6 * u.container.y / u.gridInfo.y;
  return select(1u, 0u, phi > margin) | select(2u, 0u, phi <= 0.0);
}
fn uniformWindowHeader(slot: u32) -> WindowHeader {
  // Past the list: no window.
  if (slot >= min(atomicLoad(&surfaceWindows.count), arrayLength(&surfaceWindows.windows))) { return WindowHeader(vec4u(WINDOW_NONE, 0u, 0u, 0u), vec3i(1 << 20u), 0u, vec3i(0), 0u); }
  let window = surfaceWindows.windows[slot];
  if ((window & BULK16_WINDOW) != 0u) { return WindowHeader(vec4u(window, 0u, 0u, 0u), vec3i(vec3u(window & 1023u, (window >> 10u) & 1023u, (window >> 20u) & 1023u)), 0u, vec3i(0), 0u); }
  let b = window >> 12u;
  let local = vec3i(vec3u(window & 15u, (window >> 4u) & 15u, (window >> 8u) & 15u));
  let page = vec3i(umBlockPage(b));
  let g = 8 * page + local;
  let home = 8 * page + min(local, vec3i(7));
  let word = umTopology[2u * umTileCount() + 2u * (512u * b + umTileLocal(vec3u(home)))];
  let cubeHome = umBoundedCell(vec3f(4 * g), umPointBounds(vec3f(4 * g), 4.0)) >> vec3u(2u);
  var cube = word;
  if (any(cubeHome != home)) { cube = umTileStencil(umTileAt(vec3u(cubeHome))).x; }
  var fine = 0u; var allFine = true; var anyFine = false;
  for (var k = 0u; k < umPresentationLoopBound(); k += 1u) {
    let tile = g - vec3i(1) + vec3i(umCorner(k, 2u));
    if (umPageKind(tile >> vec3u(3u)) >= UM_SOLID) { continue; }
    if ((umTopology[2u * umTileCount() + 2u * umTileAt(vec3u(tile))] >> 27u) == 1u) { fine |= 1u << k; } else { allFine = false; }
    let r = vec3u(tile - home + vec3i(1));
    if (((word >> (r.x + 3u * (r.y + 3u * r.z))) & 1u) != 0u) { anyFine = true; }
  }
  return WindowHeader(vec4u(window, word, fine, select(select(2u, 3u, anyFine), 1u, allFine)), g, b, home, cube);
}
// The in-domain tiles whose closure holds vertex q of the window: x, whether
// one is h; y, one that is 4h (its place in the home stencil plus one), or
// zero. The tiles as uniformNormalWide's mask of the home stencil; any 4h
// one serves (the interpolant of a shared face or edge is the same from
// either side), a tile with nothing stored among them (the AIR image).
//
// Where the home is the tile below the window's on an axis, the window's far
// plane there (q = 4g + 4) opens a tile past the home stencil (far). The
// stencil still holds the tile before the plane, so x is whether an h tile of
// this window reads q, and y a 4h tile of the stencil. With every stencil
// tile around q h, a 4h tile past the stencil makes q its interpolant
// (uniformWindowFarWide).
fn uniformWindowIncident(q: vec3i) -> vec2u {
  let t=vec3i(normalWalls.hi)>>vec3u(2u);
  let low=vec3i(normalWalls.lo)>>vec3u(2u);
  let a = q >> vec3u(2u);
  let d = clamp(a - normalHome + vec3i(1), vec3i(0), vec3i(3));
  let far = d == vec3i(3);
  let r = vec3u(d);
  let on = (q & vec3i(3)) == vec3i(0);
  let m = select(vec3u(0u), vec3u(1u) << r, (a < t) & !far) | select(vec3u(0u), (vec3u(1u) << r) >> vec3u(1u), on & (a > low));
  let rows = m.x * ((m.y & 1u) | ((m.y & 2u) << 2u) | ((m.y & 4u) << 4u));
  let mask = rows * ((m.z & 1u) | ((m.z & 2u) << 8u) | ((m.z & 4u) << 16u));
  let wide = ~normalFine & mask;
  var incident = vec2u(select(0u, 1u, (normalFine & mask) != 0u), 0u);
  if (wide != 0u) { incident.y = firstTrailingBit(wide) + 1u; }
  else if (incident.x != 0u && any(far)) { incident.y = uniformWindowFarWide(a, far, on, t); }
  return incident;
}
// A vertex of tile a on a far plane, the tiles around it: one that is 4h and
// lies past the home stencil (at a on a far axis). Its interpolant on the
// plane is that of the tile across it, the same tile but before the plane on
// the far axes, which the stencil holds: that tile's place plus one, or
// zero where no such tile is 4h.
fn uniformWindowFarWide(a: vec3i, far: vec3<bool>, on: vec3<bool>, t: vec3i) -> u32 {
  for (var k = 0u; k < umPresentationLoopBound(); k += 1u) {
    let at = umCorner(k, 2u) == vec3u(1u);
    // On an axis, tile a (inside the lattice) or, on a tile plane, the one before it.
    if (!any(at & far) || any(at & (a >= t)) || any(!at & !(on & (a > (vec3i(normalWalls.lo)>>vec3u(2u)))))) { continue; }
    if (umTileWidth(umTileAt(vec3u(select(a - vec3i(1), a, at)))) != 4u) { continue; }
    let r = vec3u(select(a - vec3i(1), a, at & !far) - normalHome + vec3i(1));
    return r.x + 3u * (r.y + 3u * r.z) + 1u;
  }
  return 0u;
}
// One base slot for each of the first 27 lanes: the tile corners g-1..g+1,
// one across a wall of the window's block held at the wall. Returns the
// lane's sign bits.
fn uniformWindowBaseValues(place: WindowHeader, lane: u32) -> u32 {
  if (lane >= 27u) { return 0u; }
  let g = place.g;
  let corner = g - vec3i(1) + vec3i(umCorner(lane, 3u));
  let local = vec3i(vec3u(place.tiles.x & 15u, (place.tiles.x >> 4u) & 15u, (place.tiles.x >> 8u) & 15u));
  let phi = textureLoad(coarseVertexPhi, umWideVertexTexel(umWideVertexNearFromPage(place.block, (g - local) >> vec3u(3u), corner)), 0).x;
  windowBase[lane] = phi;
  return uniformWindowSign(phi);
}
// umVertexFrom4 of the 4h tile at q (place: its place in the home stencil,
// uniformWindowIncident's), its corners read from the window's base
// (the same texels, loaded once a window rather than eight times a vertex)
// and its eight terms formed as two vectors: slots 0..3 and 4..7 of
// umVertexFrom4's values, weight (x*y)*z as there; a zero weight contributes
// no term, as there; the sum is umVertexSum8's. A corner with a positive
// weight lies in g-1..g+1: the tile's closure holds q, so a corner at g+2
// belongs to a tile opening at q's plane and weighs nothing; its step
// rereads the slot before it.
fn uniformWindowFrom4(q: vec3i, g: vec3i, place: u32) -> f32 {
  let a = normalHome + vec3i(vec3u(place % 3u, (place / 3u) % 3u, place / 9u)) - vec3i(1);
  let f = vec3f(q - 4 * a) / 4.0;
  let r = vec3u(a - g + vec3i(1));
  let s = select(vec3u(1u, 3u, 9u), vec3u(0u), r == vec3u(2u));
  let i = r.x + 3u * (r.y + 3u * r.z);
  let j = i + s.z;
  let xy = vec4f(1.0 - f.x, f.x, 1.0 - f.x, f.x) * vec4f(1.0 - f.y, 1.0 - f.y, f.y, f.y);
  let lowWeight = xy * (1.0 - f.z);
  let highWeight = xy * f.z;
  let low = select(vec4f(0.0),
    lowWeight * vec4f(windowBase[i], windowBase[i + s.x], windowBase[i + s.y], windowBase[i + s.x + s.y]),
    lowWeight > vec4f(0.0));
  let high = select(vec4f(0.0),
    highWeight * vec4f(windowBase[j], windowBase[j + s.x], windowBase[j + s.y], windowBase[j + s.x + s.y]),
    highWeight > vec4f(0.0));
  // umVertexSum8: ((v0+v5)+(v1+v4))+((v2+v7)+(v3+v6)).
  let pair = low + high.yxwz;
  return (pair.x + pair.y) + (pair.z + pair.w);
}
// Four vertex slots a lane. An all-h window's are all stored: a literal loop
// of direct loads. Otherwise a vertex off the tile corners is umVertexValue:
// the interpolant of a 4h tile around it (from the base, which the lanes
// loaded before the barrier), or stored where every tile around it is h. A
// tile corner is left as stored (uniformCellValue's kind 1; kind 2 forms its
// own). A vertex no h tile holds is read by no h cell and stays unwritten.
// Returns the lane's sign bits.
fn uniformWindowVertices(g: vec3i, scan: u32, lane: u32) -> u32 {
  var signs = 0u;
  if (scan == 1u) {
    for (var m = 0u; m < 4u; m += 1u) {
      let slot = 4u * lane + m;
      let q = 4 * g - vec3i(1) + vec3i(umCorner(slot, 6u));
      if (slot < 216u && umVertexPresent(q)) {
        let phi = umLoadFineVertex(vec3u(q));
        windowVertex[slot] = phi; signs |= uniformWindowSign(phi);
      }
    }
  } else {
    for (var m = 0u; m < min(arrayLength(&umTopology), 4u); m += 1u) {
      let slot = 4u * lane + m;
      if (slot >= 216u) { break; }
      let q = 4 * g - vec3i(1) + vec3i(umCorner(slot, 6u));
      if (!umVertexPresent(q)) { continue; }
      let incident = uniformWindowIncident(q);
      if (incident.x == 0u) { continue; }
      var phi = 0.0;
      if (incident.y != 0u && any((q & vec3i(3)) != vec3i(0))) { phi = uniformWindowFrom4(q, g, incident.y - 1u); }
      else { phi = umLoadFineVertex(vec3u(q)); }
      windowVertex[slot] = phi; signs |= uniformWindowSign(phi);
    }
  }
  return signs;
}
// Two lattice values a lane of an all-h window: latticeValue(4g + slot), a
// cell from its eight stored vertices in the regular sample's arithmetic at
// a cell centre (every weight 1/8, as x*.5*.5*.5, summed as umVertexSum8).
fn uniformWindowCellsFine(g: vec3i, lane: u32) {
  for (var m = 0u; m < 2u; m += 1u) {
    let slot = 2u * lane + m;
    if (slot < 125u) {
      let p = 4 * g + vec3i(umCorner(slot, 5u));
      var value = 0.0;
      // latticeValue's wall halo.
      let cell = uniformSurfaceCell(p);
      if (umCellKind(cell) != UM_SOLID) {
        let d = vec3u(cell - 4 * g + vec3i(1));
        let i = d.x + 6u * (d.y + 6u * d.z);
        let low = vec4f(windowVertex[i], windowVertex[i + 1u], windowVertex[i + 6u], windowVertex[i + 7u]) * 0.5 * 0.5 * 0.5;
        let high = vec4f(windowVertex[i + 36u], windowVertex[i + 37u], windowVertex[i + 42u], windowVertex[i + 43u]) * 0.5 * 0.5 * 0.5;
        // umVertexSum8: ((v0+v5)+(v1+v4))+((v2+v7)+(v3+v6)).
        let pair = low + high.yxwz;
        value = 0.5 - ((pair.x + pair.y) + (pair.z + pair.w)) / (u.container.y / u.gridInfo.y);
      }
      windowCell[slot] = surfaceClipValue(cell,value);
    }
  }
}
// Two lattice values a lane: latticeValue(4g + slot), each cell by its kind
// (uniformCellValue).
fn uniformWindowCells(g: vec3i, header: vec4u, lane: u32) {
  for (var m = 0u; m < min(arrayLength(&umTopology), 2u); m += 1u) {
    let slot = 2u * lane + m;
    if (slot >= 125u) { break; }
    let p = 4 * g + vec3i(umCorner(slot, 5u));
    // latticeValue's wall halo.
    let cell = uniformSurfaceCell(p);
    if (umCellKind(cell) == UM_SOLID) { windowCell[slot] = 0.0; continue; }
    if (umCellKind(cell) == UM_BULK16) { windowCell[slot] = 1.0; continue; }
    let tile = cell / 4;
    let e = vec3u(tile - g + vec3i(1));
    var x: array<f32, 8>;
    var kind = 0u;
    if (uniformTileFine(tile)) {
      kind = select(2u, 1u, ((header.z >> (e.x + 2u * (e.y + 2u * e.z))) & 1u) != 0u);
      for (var k = 0u; k < umPresentationLoopBound(); k += 1u) {
        let q = cell + vec3i(umCorner(k, 2u));
        let d = vec3u(q - 4 * g + vec3i(1));
        if (kind == 2u && all((q & vec3i(3)) == vec3i(0))) { x[k] = uniformCornerValue(q); }
        else { x[k] = windowVertex[d.x + 6u * (d.y + 6u * d.z)]; }
      }
    } else {
      for (var k = 0u; k < umPresentationLoopBound(); k += 1u) {
        let c = e + umCorner(k, 2u);
        x[k] = windowBase[c.x + 3u * (c.y + 3u * c.z)];
      }
    }
    windowCell[slot] = surfaceClipValue(cell,uniformCellValue(cell, kind, x));
  }
}
// A fixed launch shares the window list out: workgroup w takes the slots
// [w * each, (w + 1) * each), so the launch costs what the list holds,
// whatever the lattice could.
@compute @workgroup_size(4, 4, 4)
fn extractWindowsMain(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_id) lane: vec3u, @builtin(local_invocation_index) index: u32) {
  udrInit();
  if (index == 0u) {
    let count = min(atomicLoad(&surfaceWindows.count), arrayLength(&surfaceWindows.windows));
    windowRange = min(vec2u(group.x, group.x + 1u) * ((count + groups.x - 1u) / groups.x), vec2u(count));
  }
  let range = workgroupUniformLoad(&windowRange);
  for (var slot = range.x; slot < range.y; slot += 1u) {
    if (index == 0u) { atomicStore(&windowSigns, 0u); windowHeader = uniformWindowHeader(slot); }
    let place = workgroupUniformLoad(&windowHeader);
    let header = place.tiles;
    let g = place.g;
    var signs = 0u;
    if (header.w != 0u) { normalHome = place.home; normalFine = header.y; normalWalls=umPointBounds(vec3f(4*place.home)+vec3f(2),6.0); }
    if (header.w > 1u) { signs = uniformWindowBaseValues(place, index); }
    // A mixed window's interpolated vertices read the base just loaded.
    if (header.w == 3u) { workgroupBarrier(); }
    if (header.w == 1u || header.w == 3u) { signs |= uniformWindowVertices(g, header.w, index); }
    if (signs != 0u) { atomicOr(&windowSigns, signs); }
    workgroupBarrier();
    var quiet = false;
    if (header.w != 0u) {
      let signs = atomicLoad(&windowSigns);
      // Air, or liquid with no corner in the wall halo.
      quiet = (signs & 1u) == 0u || ((signs & 2u) == 0u && uniformWindowInterior(g) && !surfaceWindowHasSolid(g));
    }
    if (header.w != 0u && !quiet) {
      if (header.w == 1u) { uniformWindowCellsFine(g, index); }
      else { uniformWindowCells(g, header, index); }
    }
    workgroupBarrier();
    let base = 4 * g + vec3i(lane);
    if (header.w == 0u) { classifyCube(base); }
    else if (!quiet) {
      // The cube's corners in marching-cubes order.
      let i = lane.x + 5u * (lane.y + 5u * lane.z);
      var value = array<f32, 8>(windowCell[i], windowCell[i + 1u], windowCell[i + 6u], windowCell[i + 5u],
        windowCell[i + 25u], windowCell[i + 26u], windowCell[i + 31u], windowCell[i + 30u]);
      if (cubeHoldsSurface(&value)) { appendSurfaceCube(base, 1u, &value, uniformCubeMixed(base, place.cube)); }
    }
  }
}

// Coarse extraction remains complete outside detail cores. A fine support
// halo deliberately overlaps the coarse mesh around every core: the coarse
// and fine cell-centred lattices do not share vertices, so handing ownership
// off at the outer edge of any resident page can leave a visible T-junction.
// Keeping coarse cubes through the halo gives the depth pass continuous
// coverage while the core still receives the independently transported detail.


@compute @workgroup_size(1)
fn resetSurfaceWorklistMain() {
  atomicStore(&drawArgs.activeCubeCount,0u);
}

// The listed windows' mixed cubes move from the worklist's end to behind the
// others and the count takes them: [0, activeCubeCount) is the worklist every
// reader has, in class order, so a polygonise workgroup takes one class path
// (bar the one on the boundary). One workgroup: the count waits on the moves.
@compute @workgroup_size(${EXTRACTION_ORDER_WORKGROUP})
fn orderSurfaceWorklistMain(@builtin(local_invocation_index) index: u32) {
  let capacity = arrayLength(&activeCubes);
  let mixed = atomicLoad(&drawArgs.mixedCubeCount);
  let front = min(atomicLoad(&drawArgs.activeCubeCount), capacity);
  let back = min(mixed, capacity - front);
  // The cubes already in [front, front + back) stay.
  let moved = min(back, capacity - front - back);
  for (var k = index; k < moved; k += ${EXTRACTION_ORDER_WORKGROUP}u) { activeCubes[front + k] = activeCubes[capacity - 1u - k]; }
  storageBarrier();
  if (index == 0u) { atomicAdd(&drawArgs.activeCubeCount, mixed); atomicStore(&drawArgs.mixedCubeCount, 0u); }
}

// One invocation per resident fine voxel. A lattice cube with base b is owned
// by fine cell clamp(b - 1, 0, dims - 1), so every ordinary cube has one base
// at q + 1 and a cell on a low domain boundary additionally owns base 0. The
// Cartesian product is important: it includes wall edges, floor strips, and
// triple corners as well as face interiors. The former face-only clauses left
// optical pinholes wherever a sparse detail core reached two domain edges.


// Interior cubes follow the per-column cubic band instead of traversing the
// full virtual height. The dispatch includes the configured diagonal base
// delta; this local bound handles the exact four bases that touch each cube.


// A rigid-body clearance can lift a column base above a shallow free surface.
// Its aggregate tall fraction can then classify differently from a neighbour.
// One thread per interior x/z cube expands only those sparse vertical sides;
// ordinary wet/wet and dry/dry tall regions return after four texture loads.


`;

// Sizes the polygonise indirect dispatch from the classify worklist. Kept in
// its own module and bind group so the indirect-args buffer is never bound
// while it is consumed by dispatchWorkgroupsIndirect (WebGPU forbids a
// writable-storage binding and indirect use in the same dispatch scope).
export const extractionPrepareShader = /* wgsl */ `
struct IndirectArgs { vertexCount: u32, instanceCount: u32, firstVertex: u32, firstInstance: u32, activeCubeCount: u32, vertexAllocator: u32, reservedAuthority: u32, meshGeneration: u32, mixedCubeCount: u32, cReads: u32, coarseCubeCount: u32 }
struct DispatchArgs { x: u32, y: u32, z: u32 }
@group(0) @binding(0) var<storage, read> drawArgs: IndirectArgs;
@group(0) @binding(1) var<storage, read> activeCubes: array<vec2u>;
@group(0) @binding(2) var<storage, read_write> dispatchArgs: array<DispatchArgs, 4>;
@compute @workgroup_size(1)
fn prepareMain() {
  let activeTotal = min(drawArgs.activeCubeCount, arrayLength(&activeCubes));
  dispatchArgs[0] = DispatchArgs((activeTotal + ${EXTRACTION_POLYGONISE_WORKGROUP - 1}u) / ${EXTRACTION_POLYGONISE_WORKGROUP}u, 1u, 1u);
  // The surface LOD's transition cubes (the worklist's end; a window scan has folded its mixed cubes in by now).
  dispatchArgs[1] = DispatchArgs(min((drawArgs.mixedCubeCount + 63u) / 64u, 65535u), 1u, 1u);
  // The surface LOD's plain coarse cubes (their records after the h cubes).
  dispatchArgs[2] = DispatchArgs(min((drawArgs.coarseCubeCount + 63u) / 64u, 65535u), 1u, 1u);
  // The wall caps (polygoniseCapMain): a workgroup a transition record, folded at 65535.
  dispatchArgs[3] = DispatchArgs(min(drawArgs.mixedCubeCount, 65535u), (drawArgs.mixedCubeCount + 65534u) / 65535u, 1u);
}
`;

// Sizes collectBulkWindowsMain's launch from the BULK16 live count: a
// workgroup a live slot (the per-dimension limit strided). Its own module
// and bind group, as extractionPrepareShader's.
export const extractionBulkPrepareShader = /* wgsl */ `
struct DispatchArgs { x: u32, y: u32, z: u32 }
@group(0) @binding(0) var<storage, read> prepareBulk: array<u32>;
@group(0) @binding(1) var<storage, read_write> dispatchArgs: DispatchArgs;
${bulk16LiveWGSL("prepareBulk")}
@compute @workgroup_size(1)
fn prepareBulkWindowsMain() { dispatchArgs = DispatchArgs(min(prepareBulkLive(), 65535u), 1u, 1u); }
`;

export const WATER_INTERFACE_CULL_MODES = Object.freeze({
  front: "back" as GPUCullMode,
  back: "front" as GPUCullMode,
});

export const surfaceRasterShader = /* wgsl */ `
${waterInterfaceDepthWGSL}
struct Uniforms { viewport:vec4f, cameraPosition:vec4f, cameraTarget:vec4f, container:vec4f, options:vec4f, gridInfo:vec4f, debug:vec4f, cameraBasisPadding:array<vec4f,19>, cameraBasisRight:vec4f }
struct SurfaceVertex { position:vec4f, normal:vec4f }
// A detail engine's mask (n.x 1; brick-detail.wgsl.ts), where this mesh is not drawn: the fine engine's mesh owns its
// on tiles. A bit a tile (x fastest) from word n.y of clipMask, tiles.xyz an axis, origin.xyz the tile grid's corner
// and origin.w a tile's edge (m).
struct SurfaceClip { n:vec4u, origin:vec4f, tiles:vec4u }
@group(0) @binding(2) var<uniform> surfaceClip:SurfaceClip;
@group(0) @binding(3) var<storage,read> clipMask:array<u32>;
override interfaceCoverageExpansionPixels:f32=0.0;
override peelBehindFirstExit:f32=0.0;
override encodeBackContact:bool=false;
@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage,read> vertices: array<SurfaceVertex>;
@group(1) @binding(0) var firstBackPosition:texture_2d<f32>;
${cameraApertureShaderLibrary("u")}
struct Out { @builtin(position) clip:vec4f, @location(0) world:vec3f, @location(1) normal:vec3f, @location(2) film:f32, @location(3) solid:f32 }
fn project(world:vec3f)->vec4f {
  let forward=normalize(u.cameraTarget.xyz-u.cameraPosition.xyz);
  let right=cameraRightDirection(forward); let up=normalize(cross(right,forward));
  let relative=world-u.cameraPosition.xyz; let depth=max(dot(relative,forward),0.001);
  let aspect=u.viewport.x/max(u.viewport.y,1.0);
  let aperture=cameraTanHalfFov();
  let ndc=vec2f(dot(relative,right)/(depth*aspect*aperture),dot(relative,up)/(depth*aperture));
  return vec4f(ndc*depth,WATER_INTERFACE_NEAR_M,depth);
}
// The mask's tile at p is on (this mesh is not drawn there).
fn surfaceClippedAt(p:vec3f)->bool{
  if(surfaceClip.n.x==0u){return false;}
  let t=vec3i(floor((p-surfaceClip.origin.xyz)/surfaceClip.origin.w));let n=vec3i(surfaceClip.tiles.xyz);
  if(any(t<vec3i(0))||any(t>=n)){return false;}
  let i=u32(t.x+n.x*(t.y+n.y*t.z));
  return ((clipMask[surfaceClip.n.y+(i>>5u)]>>(i&31u))&1u)!=0u;
}
// The clip is exact at the tile faces: this mesh's cubes span cell centres (half a cell off the tile planes the fine
// mesh ends on), so a triangle may cross a face. The vertex stage drops a triangle only when it lies in on tiles
// (each vertex, pulled a hair toward the centroid, in one); surfaceFragment discards the rest of the on tiles' pixels.
// A whole-triangle clip by its centroid left a sawtooth of slits and overlaps half a cell deep along every seam
// (the coarse-core dam's dotted seams, lod/d1 2026-12-04).
fn surfaceClipped(index:u32)->bool{
  if(surfaceClip.n.x==0u){return false;}
  let first=index-index%3u;let a=vertices[first].position.xyz;let b=vertices[first+1u].position.xyz;let d=vertices[first+2u].position.xyz;
  let c=(a+b+d)/3.0;let e=1e-4*surfaceClip.origin.w;
  return surfaceClippedAt(c)&&surfaceClippedAt(a+e*normalize(c-a+vec3f(1e-12)))&&surfaceClippedAt(b+e*normalize(c-b+vec3f(1e-12)))&&surfaceClippedAt(d+e*normalize(c-d+vec3f(1e-12)));
}
@vertex fn surfaceVertex(@builtin(vertex_index) index:u32)->Out {
  let v=vertices[index]; var o:Out; o.clip=project(v.position.xyz);
  // A clipped triangle's three vertices all leave the clip volume (beyond the far plane), so it rasterises nothing.
  if(surfaceClipped(index)){o.clip=vec4f(0.0,0.0,2.0,1.0);o.world=v.position.xyz;o.normal=vec3f(0.0,1.0,0.0);o.film=0.0;o.solid=0.0;return o;}o.world=v.position.xyz;o.normal=normalize(v.normal.xyz);o.film=v.normal.w;o.solid=clamp(v.position.w-1.0,0.0,1.0);
  // The fine particle skin (w <= 0) is pushed back -w metres along its view
  // ray: it covers the same pixels, and the level set wins wherever the skin
  // stands less than that in front of it. The stored position stays true.
  if(v.position.w<=0.0){o.clip=project(v.position.xyz-v.position.w*normalize(v.position.xyz-u.cameraPosition.xyz));}
  // A closed liquid/wall silhouette is shared by a front-facing free-surface
  // triangle and a back-facing wall triangle. The raster top-left rule can
  // otherwise give their exact shared edge to the back pass alone at one
  // pixel. Expand only front-facing triangle coverage by one conservative
  // raster pixel; the 0.75-pixel margin still left a reproducible back-only
  // wall-corner sample in the reverse Dawn view at t=0.368 s. Back faces
  // remain culled, so actual holes are still visible to the strict
  // back-without-front smoke oracle.
  if(interfaceCoverageExpansionPixels>0.0&&v.normal.w<0.5){
    let first=index-index%3u;let c0=project(vertices[first].position.xyz);let c1=project(vertices[first+1u].position.xyz);let c2=project(vertices[first+2u].position.xyz);
    let center=(c0.xy/c0.w+c1.xy/c1.w+c2.xy/c2.w)/3.0;var ndc=o.clip.xy/o.clip.w;let radial=ndc-center;
    if(dot(radial,radial)>1e-12){ndc+=normalize(radial)*interfaceCoverageExpansionPixels*vec2f(2.0/max(u.viewport.x,1.0),2.0/max(u.viewport.y,1.0));o.clip.x=ndc.x*o.clip.w;o.clip.y=ndc.y*o.clip.w;}
  }
  return o;
}
// The FLIP surface supplies the large-scale normal. Unresolved gravity-capillary
// waves perturb the optical interface only. Filter by the projected pixel width
// so distant highlights fade into roughness instead of aliasing.
fn breezeSlope(p:vec2f, time:f32, dx:vec2f, dy:vec2f, direction:vec2f, k:f32, phase:f32)->vec2f {
  let footprint=k*max(abs(dot(dx,direction)),abs(dot(dy,direction)));
  let resolved=1.-smoothstep(1.25,3.14,footprint);
  let omega=sqrt(9.80665*k+.000072*k*k*k);
  return direction*(resolved*cos(dot(p,direction)*k-time*omega+phase));
}
struct SurfaceOut { @location(0) position:vec4f, @location(1) normal:vec4f }
@fragment fn surfaceFragment(input:Out)->SurfaceOut {
  if(surfaceClippedAt(input.world)){discard;}
  let dx=dpdx(input.world.xz);let dy=dpdy(input.world.xz);
  var optical=normalize(input.normal);
  if(u.cameraBasisRight.w>0. && optical.y>.55 && input.film<.001){
    let p=input.world.xz;let t=u.viewport.z;
    let slope=breezeSlope(p,t,dx,dy,vec2f(.9701,.2425),22.1,0.3)
      +.72*breezeSlope(p,t,dx,dy,vec2f(.6347,.7728),34.4,1.7)
      +.54*breezeSlope(p,t,dx,dy,vec2f(-.3051,.9524),48.7,3.1)
      +.38*breezeSlope(p,t,dx,dy,vec2f(.9104,-.4138),71.8,2.3);
    let strength=u.cameraBasisRight.w*smoothstep(.55,.94,optical.y);
    optical=normalize(optical-strength*vec3f(slope.x,0.,slope.y));
  }
  if(peelBehindFirstExit>.5){
    let firstBack=textureLoad(firstBackPosition,vec2i(input.clip.xy),0);
    if(firstBack.a<.5){discard;}
    let forward=normalize(u.cameraTarget.xyz-u.cameraPosition.xyz);
    let firstExitDepth=dot(firstBack.xyz-u.cameraPosition.xyz,forward);
    let candidateDepth=dot(input.world-u.cameraPosition.xyz,forward);
    let cellSize=min(min(u.container.x/max(u.gridInfo.x,1.0),u.container.y/max(u.gridInfo.y,1.0)),u.container.z/max(u.gridInfo.z,1.0));
    if(candidateDepth<=firstExitDepth+max(.0005,.04*cellSize)){discard;}
  }
  // Front alpha carries wall film, back alpha carries solid contact. Keep
  // normal RGB premultiplied so coverage recovery preserves its direction.
  let encodedFilm=1.0+select(max(input.film,0.0),input.solid,encodeBackContact);
  var o:SurfaceOut;o.position=vec4f(input.world,1.0);o.normal=vec4f(optical*encodedFilm,encodedFilm);return o;
}
`;

/**
 * Direct view of the extracted triangle topology.
 *
 * WebGPU has no polygon line mode, so each non-indexed triangle carries an
 * analytic barycentric coordinate and the fragment stage keeps a one-pixel
 * neighbourhood of its edges. The dry-scene linear depth remains authoritative
 * for occlusion, which keeps back-wall and buried liquid triangles from showing
 * through the tank while leaving genuine holes unmistakable.
 */
export const surfaceWireframeShader = /* wgsl */ `
${waterInterfaceDepthWGSL}
struct Uniforms { viewport:vec4f, cameraPosition:vec4f, cameraTarget:vec4f, container:vec4f, options:vec4f, gridInfo:vec4f, debug:vec4f, cameraBasisPadding:array<vec4f,19>, cameraBasisRight:vec4f }
struct SurfaceVertex { position:vec4f, normal:vec4f }
@group(0) @binding(0) var<uniform> u:Uniforms;
@group(0) @binding(1) var<storage,read> vertices:array<SurfaceVertex>;
@group(1) @binding(0) var dryScene:texture_2d<f32>;
${cameraApertureShaderLibrary("u")}
struct Out {
  @builtin(position) clip:vec4f,
  @location(0) world:vec3f,
  @location(1) barycentric:vec3f,
}
fn project(world:vec3f)->vec4f {
  let forward=normalize(u.cameraTarget.xyz-u.cameraPosition.xyz);
  let right=cameraRightDirection(forward);
  let up=normalize(cross(right,forward));
  let relative=world-u.cameraPosition.xyz;
  let depth=max(dot(relative,forward),0.001);
  let aspect=u.viewport.x/max(u.viewport.y,1.0);
  let aperture=cameraTanHalfFov();
  let ndc=vec2f(dot(relative,right)/(depth*aspect*aperture),dot(relative,up)/(depth*aperture));
  return vec4f(ndc*depth,WATER_INTERFACE_NEAR_M,depth);
}
@vertex fn wireVertex(@builtin(vertex_index) index:u32)->Out {
  let v=vertices[index];
  let corner=index%3u;
  var o:Out;
  o.clip=project(v.position.xyz);
  o.world=v.position.xyz;
  o.barycentric=select(select(vec3f(0.0,0.0,1.0),vec3f(0.0,1.0,0.0),corner==1u),vec3f(1.0,0.0,0.0),corner==0u);
  return o;
}
@fragment fn wireFragment(input:Out)->@location(0) vec4f {
  let forward=normalize(u.cameraTarget.xyz-u.cameraPosition.xyz);
  let surfaceDepth=dot(input.world-u.cameraPosition.xyz,forward);
  let encodedDryDepth=textureLoad(dryScene,vec2i(input.clip.xy),0).a;
  let dryDepth=select(65504.0,encodedDryDepth,encodedDryDepth>0.0);
  let cellSize=min(min(u.container.x/max(u.gridInfo.x,1.0),u.container.y/max(u.gridInfo.y,1.0)),u.container.z/max(u.gridInfo.z,1.0));
  if(dryDepth+max(.0015,.18*cellSize)<surfaceDepth){discard;}
  let edge=min(input.barycentric.x,min(input.barycentric.y,input.barycentric.z));
  let width=max(fwidth(edge),1e-5);
  let coverage=1.0-smoothstep(.05*width,.55*width,edge);
  if(coverage<=.01){discard;}
  return vec4f(vec3f(.06,.86,.68),.82*coverage);
}
`;

/**
 * Edge of the square caustic map, which is also the receiver lattice's.
 *
 * The map is an orthographic plan projection of the whole container, so one
 * texel is `container.x / 384` by `container.z / 384` — 4.7 by 3.1 mm on the
 * hero garden, against a global-fine surface sampled at 6.25 mm. Sampling the
 * receiver at exactly the map's own resolution is the only choice that needs no
 * argument: a coarser receiver would move a caustic further than the map can
 * represent, and a finer one would resolve relief the splat cannot land on.
 */
export const CAUSTIC_MAP_RESOLUTION = 384;

/**
 * Refracted caustics, as the ray bundle each surface triangle carries.
 *
 * Four things were wrong with the projection this replaces, and they compound:
 * the light direction was the literal `[-0.45, 0.86, 0.28]` default rather than
 * the scene's; the receiver was a plane at `y = 0.006` regardless of what the
 * ground under the water actually was; the deposited energy was
 * `.012 + .045 * n.y^2`, which is a function of *tilt alone* and therefore
 * cannot form a filament however the surface curves; and — decisively — nothing
 * ever sampled the result, so none of it was visible either way.
 *
 * **The energy term.** A caustic is a Jacobian: the brightness at a receiver
 * point is the ratio between the cross-section a refracted bundle presents to
 * the light and the footprint it lands on. Where the surface is convex the
 * bundle spreads and the ratio falls below one; where it is concave the bundle
 * converges and the ratio runs away, which is the filament. The standard cheap
 * form differences the refracted landing map across neighbouring surface
 * samples; this shader uses the mesh's own triangle as that stencil, so the
 * differencing vectors are the triangle's two edges `(v1 - v0, v2 - v0)` and
 * the ratio comes out *exactly* rather than to first order:
 *
 *   numerator   = |dot(0.5 * cross(e1, e2), L)|   — the bundle's cross-section
 *                                                   perpendicular to the light
 *   denominator = 0.5 * |f1.x * f2.z - f1.z * f2.x| — the plan area its three
 *                                                   landing points enclose
 *
 * where `f_i` are the landing-point edges. No normals are consulted for the
 * energy at all: the per-vertex shading normals only steer each corner's
 * refraction, and the geometric normal that carries the flux is the cross
 * product. That is what makes this term survive a mesh whose vertex normals are
 * noisy, which a marching-tetrahedra surface's always are.
 *
 * **What is stored.** Not radiance — the *ratio to the illumination the dry
 * pass already assumed*. The SVO lights the pond floor with the unrefracted key,
 * so the correction the composite must apply is exactly
 * `refracted / flat-surface`, which is 1 on still water. Dividing by the flat
 * reference here rather than in the consumer also makes the additive blend mean
 * the right thing: two bundles landing on one texel sum to a ratio above one,
 * which is a caustic, and an uncovered texel keeps alpha at zero and is left
 * alone rather than going black.
 *
 * The light's own passage through the water *is* included, because nothing else
 * accounts for it: the dry pass lights the basin floor as if the pond were not
 * there. So a still hero pond deposits `exp(-absorption * pathLength)` rather
 * than 1, which is the second half of what makes it read teal.
 */
export const causticShader = /* wgsl */ `
struct Uniforms { viewport:vec4f, cameraPosition:vec4f, cameraTarget:vec4f, container:vec4f, options:vec4f, gridInfo:vec4f, debug:vec4f }
struct SurfaceVertex { position:vec4f, normal:vec4f }
@group(0) @binding(0) var<uniform> u:Uniforms;
@group(0) @binding(1) var<storage,read> vertices:array<SurfaceVertex>;
${waterSceneOpticsShaderLibrary(0, 2, 3)}
${unifiedLightingShaderLibrary}
struct Out { @builtin(position) clip:vec4f, @location(0) @interpolate(flat) energy:vec3f, @location(1) @interpolate(flat) covered:f32 }

// Where a refracted ray meets the receiver, as (distance, converged).
//
// A fixed-point iteration on t = (origin.y - h(origin + d t)) / -d.y rather
// than a march, because a march that resolved a texel would need ~50
// heightfield fetches and this runs once per vertex per triangle -- three
// times over, since a vertex shader cannot hoist per-triangle work. Five
// evaluations is what the same accuracy costs here.
//
// The iteration contracts exactly when |grad h| * |d.xz| < |d.y|: the receiver
// is flatter under this ray than the ray is steep. That is not a limitation to
// apologise for, it is the condition under which a single landing point exists
// at all. The pond's inner face falls 155 mm in 35 mm of run -- a slope of 4.4
// -- so rays aimed at the wall correctly fail to converge and their bundles are
// dropped, instead of being deposited at whichever point the iteration happened
// to stop on. The test is the last step's horizontal movement against one map
// texel.
fn causticShadingNormal(stored:vec3f,geometric:vec3f)->vec3f{
  let n=normalize(stored);
  return select(-n,n,dot(n,geometric)>=0.0);
}

fn causticLanding(origin:vec3f,direction:vec3f)->vec2f{
  let descent=max(-direction.y,1e-3);
  let ceiling=4.0*u.container.y;
  var t=clamp((origin.y-waterReceiverHeight(origin.x,origin.z))/descent,0.0,ceiling);
  var previous=t;
  for(var iteration=0;iteration<4;iteration+=1){
    previous=t;
    let p=origin+direction*t;
    t=clamp((origin.y-waterReceiverHeight(p.x,p.z))/descent,0.0,ceiling);
  }
  let texel=max(u.container.x,u.container.z)/${CAUSTIC_MAP_RESOLUTION}.0;
  return vec2f(t,select(0.0,1.0,abs(t-previous)*length(direction.xz)<=texel));
}

@vertex fn causticVertex(@builtin(vertex_index) index:u32)->Out {
  let first=index-index%3u;
  let p0=vertices[first].position.xyz;
  let p1=vertices[first+1u].position.xyz;
  let p2=vertices[first+2u].position.xyz;
  // The scene's key, unconditionally — not the environment preset's. The map is
  // a *correction* to what the dry pass already put on the floor, and the dry
  // pass lights from buildSvoSceneLights, whose un-authored default is the
  // same [-0.45, 0.86, 0.28] this resolves to. Falling back to the environment's
  // sun here would divide by a reference the receiver was never lit with.
  let towardLight=waterAuthoredKeyDirection();
  // Twice the triangle's area normal. Its sign is the mesh's winding, which the
  // extraction orients outward, so a downward-facing face has a negative dot
  // with an upward light and is rejected below rather than mirrored.
  let areaNormal=.5*cross(p1-p0,p2-p0);
  let crossSection=dot(areaNormal,towardLight);
  var o:Out;
  o.clip=vec4f(2.0,2.0,0.0,1.0);o.energy=vec3f(0.0);o.covered=0.0;
  // A face the light does not see refracts nothing, and a face whose own area
  // has collapsed carries no bundle to divide by.
  if(crossSection<=1e-9){return o;}
  let geometric=normalize(areaNormal);
  let eta=1.0/waterIndexOfRefraction();
  // Each corner refracts through its own shading normal so the landing triangle
  // follows the surface's curvature rather than the tessellation's facets, which
  // is the whole source of the Jacobian's variation. The stored normals are the
  // level set's gradient and are not orientation-guaranteed — the composite
  // flips them against the view ray for the same reason — so each is put on the
  // winding's side before it is refracted through.
  let d0=refract(-towardLight,causticShadingNormal(vertices[first].normal.xyz,geometric),eta);
  let d1=refract(-towardLight,causticShadingNormal(vertices[first+1u].normal.xyz,geometric),eta);
  let d2=refract(-towardLight,causticShadingNormal(vertices[first+2u].normal.xyz,geometric),eta);
  if(max(max(d0.y,d1.y),d2.y)>-.02){return o;}
  let l0=causticLanding(p0,d0);
  let l1=causticLanding(p1,d1);
  let l2=causticLanding(p2,d2);
  if(l0.y+l1.y+l2.y<2.5){return o;}
  let q0=p0+d0*l0.x;let q1=p1+d1*l1.x;let q2=p2+d2*l2.x;
  let f1=q1-q0;let f2=q2-q0;
  let footprint=.5*abs(f1.x*f2.z-f1.z*f2.x);
  // The flat-water reference the dry pass already applied to this floor: an
  // unrefracted key arriving on level ground at the same Fresnel geometry.
  let flatTransmission=1.0-unifiedDielectricFresnel(max(towardLight.y,1e-3),waterFresnelF0());
  let reference=max(towardLight.y,1e-3)*flatTransmission;
  let transmission=1.0-unifiedDielectricFresnel(clamp(dot(geometric,towardLight),0.0,1.0),waterFresnelF0());
  let travel=(l0.x+l1.x+l2.x)/3.0;
  let concentration=crossSection*transmission/(max(footprint,1e-9)*reference);
  // A bundle converging onto a point is a singularity in the continuum and a
  // firefly on a 384-texel map. Eight times the still-water level is about as
  // bright as a real caustic filament gets before the receiver's own resolution
  // is what is being measured.
  o.energy=min(vec3f(8.0),vec3f(concentration))*unifiedBeerLambert(waterAbsorption(),travel);
  o.covered=1.0;
  var landing=q0;
  if(index==first+1u){landing=q1;}else if(index==first+2u){landing=q2;}
  o.clip=vec4f(2.0*landing.x/u.container.x,2.0*landing.z/u.container.z,0.0,1.0);
  return o;
}
@fragment fn causticFragment(input:Out)->@location(0) vec4f{
  if(input.covered<.5){discard;}
  return vec4f(input.energy,1.0);
}
`;

export const compositeShader = /* wgsl */ `
override wireframeOnly:f32=0.0;
override simpleSurface:f32=0.0;
override linearHdrOutput:f32=0.0;
struct Uniforms { viewport:vec4f, cameraPosition:vec4f, cameraTarget:vec4f, container:vec4f, options:vec4f, gridInfo:vec4f, debug:vec4f, environment:vec4f, terrainMeta:vec4f, terrainFeatures:array<vec4f,16>, cameraBasisPadding:array<vec4f,1>, cameraBasisRight:vec4f }
struct BodyGPU { positionRadius:vec4f, halfSizeShape:vec4f, orientation:vec4f, colorSelected:vec4f }
@group(0) @binding(0) var<uniform> u:Uniforms;
@group(0) @binding(1) var sceneTexture:texture_2d<f32>;
@group(0) @binding(2) var frontPosition:texture_2d<f32>;
@group(0) @binding(3) var frontNormal:texture_2d<f32>;
@group(0) @binding(4) var backPosition:texture_2d<f32>;
@group(0) @binding(5) var backNormal:texture_2d<f32>;
@group(0) @binding(6) var linearSampler:sampler;
@group(0) @binding(7) var<storage,read> bodies:array<BodyGPU,${GPU_RIGID_BODY_CAPACITY}>;
@group(0) @binding(8) var liquidField:texture_3d<f32>;
@group(0) @binding(10) var rearFrontPosition:texture_2d<f32>;
@group(0) @binding(11) var rearFrontNormal:texture_2d<f32>;
@group(0) @binding(12) var rearBackPosition:texture_2d<f32>;
@group(0) @binding(13) var rearBackNormal:texture_2d<f32>;
@group(0) @binding(14) var causticMap:texture_2d<f32>;
@group(0) @binding(21) var frontReflections:texture_2d_array<f32>;
@group(0) @binding(22) var rearReflections:texture_2d_array<f32>;
// The mixed topology of Uniform Geometric's nodal level set (its tail is the
// detail table of a packed field); one word for every other method. With it
// the contact band samples phi as the extraction does, from the 4h vertex
// base (19) and the detail field (18: any texture while the solver holds no
// h-tile capacity), and liquidField is not read.
@group(0) @binding(17) var<storage,read> liquidTopology:array<u32>;
@group(0) @binding(18) var contactDetailPhi:texture_3d<f32>;
@group(0) @binding(19) var contactCoarsePhi:texture_3d<f32>;
${uniformMixedPresentationWGSL(17,"contactDetailPhi","contactCoarsePhi","liquidTopology")}
// The brick presentation's sparse vertices in place of liquidField (the extraction's brickField, its 30..32 and 23).
${BRICK_FIELD_WGSL}
@group(0) @binding(24) var<uniform> contactBrick:BrickField;
@group(0) @binding(25) var<storage,read> contactBrickStore:array<u32>;
@group(0) @binding(26) var<storage,read> contactBrickDir:array<u32>;
@group(0) @binding(27) var<storage,read> contactBrickPool:array<u32>;
${brickPhiWGSL({ store: "contactBrickStore", dir: "contactBrickDir", pool: "contactBrickPool", params: "contactBrick.phi", reach: true })}
fn contactBrickBound()->bool{return contactBrick.cells.w!=0u;}
fn liquidFieldDims()->vec3u{if(contactBrickBound()){return contactBrick.cells.xyz+1u;}return textureDimensions(liquidField);}
fn liquidFieldAt(v:vec3i)->f32{if(contactBrickBound()){return brickPhiAt(v);}return textureLoad(liquidField,v,0).x;}
struct ContactFrame { grid:vec4f, cell:vec4f, origin:vec4f }
@group(0) @binding(20) var<uniform> contactFrame:ContactFrame;
${waterSceneOpticsShaderLibrary(0, 15, 16, SKY_CAPTURE_FIELD)}
${cameraApertureShaderLibrary("u")}
struct VOut{@builtin(position) position:vec4f,@location(0) uv:vec2f}
@vertex fn vertexMain(@builtin(vertex_index)i:u32)->VOut{var p=array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3));var o:VOut;o.position=vec4f(p[i],0,1);o.uv=p[i]*.5+.5;return o;}
fn project(world:vec3f)->vec2f{let f=normalize(u.cameraTarget.xyz-u.cameraPosition.xyz);let r=cameraRightDirection(f);let up=normalize(cross(r,f));let q=world-u.cameraPosition.xyz;let d=max(dot(q,f),1e-4);let aperture=cameraTanHalfFov();let ndc=vec2f(dot(q,r)/(d*u.viewport.x/max(u.viewport.y,1.0)*aperture),dot(q,up)/(d*aperture));return vec2f(ndc.x*.5+.5,.5-ndc.y*.5);}
fn safeSample(texture:texture_2d<f32>,uv:vec2f)->vec4f{return textureSampleLevel(texture,linearSampler,clamp(uv,vec2f(.001),vec2f(.999)),0);}
${waterInterfaceSamplingWGSL}
// Interface targets carry a binary validity mask in alpha. Their RGB is not
// useful outside that mask, so bilinear filtering makes a boundary sample
// premultiplied by its fractional coverage. Divide that coverage back out;
// this preserves smooth interpolation among valid surface samples without
// pulling world positions toward zero or normals toward the clear value.
fn safeInterfaceSample(texture:texture_2d<f32>,uv:vec2f)->vec4f{
  if(!waterInterfaceUVValid(uv)){return vec4f(0.0);}
  let sampled=safeSample(texture,uv);
  if(sampled.a<=1e-4){return vec4f(0.0);}
  return vec4f(sampled.rgb/sampled.a,sampled.a);
}
${waterRayExitWGSL}
fn recoveredWallFilm(positionSample:vec4f,normalSample:vec4f)->f32{
  return max(0.0,normalSample.a/max(positionSample.a,1e-4)-1.0);
}
fn cameraRay(textureUV:vec2f)->vec3f{let ndc=vec2f(textureUV.x*2.0-1.0,1.0-textureUV.y*2.0);let forward=normalize(u.cameraTarget.xyz-u.cameraPosition.xyz);let right=cameraRightDirection(forward);let up=normalize(cross(right,forward));let aperture=cameraTanHalfFov();return normalize(forward+right*ndc.x*u.viewport.x/max(u.viewport.y,1.0)*aperture+up*ndc.y*aperture);}
${rigidBodyRaymarchShaderLibrary}
${environmentShaderLibrary}
${unifiedLightingShaderLibrary}
${unifiedDisplayTransferShaderLibrary}
${simpleWaterShadingWGSL}
// The water's key light. A document that authors one wins — that is the only
// way the highlight on the water can agree with the set the SVO lit from the
// same record — and one that does not keeps the environment preset's sun, which
// is byte-identical to the authored default. See resolveWaterKeyLight.
fn waterKeyDirection()->vec3f{return select(environmentLightDirection(),waterAuthoredKeyDirection(),waterKeyAuthored());}
fn waterKeyColor()->vec3f{return select(environmentLightColor(),waterKeyRadiance(),waterKeyAuthored());}
// The two silhouette tints in the water shading below predate authorable optics:
// they are the same in-scattering seen at a grazing angle, tuned by eye against
// the clean-water table. Scaling them by the scene's departure from that table
// leaves every un-authoring scene byte-identical and lets an authored pond
// carry its own hue all the way out to the rim instead of ending in a fixed
// pale turquoise that contradicts its body.

// The raster mesh is the fast global solution. Only pixels whose analytic
// rigid depth lies in this narrow band evaluate the resident implicit field.
fn contactOccupancyFromPhi(phi:f32)->f32{let band=4.0*u.container.y/max(u.gridInfo.y,1.0);return clamp(0.5-phi/band,0.0,1.0);}
fn contactFieldCell(cell:vec3i)->f32{
  let dims=vec3i(u.gridInfo.xyz);if(any(cell<vec3i(0))||any(cell>=dims)){return 0.0;}let mode=u.gridInfo.w;
  if(mode<1.5){
    if(all(liquidFieldDims()==vec3u(dims)+1u)){
      var phi=0.0;for(var k=0u;k<8u;k++){phi+=liquidFieldAt(cell+vec3i(i32(k&1u),i32((k>>1u)&1u),i32(k>>2u)));}
      return 0.5-0.125*phi/(u.container.y/u.gridInfo.y);
    }
  }
  // One load site for the raw and both phi modes (they were the same load), as freeFieldCell.
  let value=liquidFieldAt(cell);if(mode<1.5){return value;}
  return contactOccupancyFromPhi(value);
}
fn contactFluidValue(world:vec3f)->f32{
  let dims=vec3i(u.gridInfo.xyz);let boundsMin=vec3f(-0.5*u.container.x,0,-0.5*u.container.z);let uvw=clamp((world-boundsMin)/u.container.xyz,vec3f(0),vec3f(1));
  if(umPresentationEnabled()){
    // Uniform Geometric: the nodal level set itself, on the scale the
    // extraction contours (0.5 - phi / h, its 0.5 crossing at phi = 0). The
    // cell field is centre phi there, canonical only at owner origins.
    return 0.5-umSampleVertex((world-contactFrame.origin.xyz)/contactFrame.cell.xyz)/(u.container.y/max(u.gridInfo.y,1.0));
  }
  let q=clamp(uvw*vec3f(dims)-vec3f(0.5),vec3f(0),vec3f(dims-vec3i(1)));let base=vec3i(floor(q));let f=fract(q);
  let c000=contactFieldCell(base);let c100=contactFieldCell(base+vec3i(1,0,0));let c010=contactFieldCell(base+vec3i(0,1,0));let c110=contactFieldCell(base+vec3i(1,1,0));
  let c001=contactFieldCell(base+vec3i(0,0,1));let c101=contactFieldCell(base+vec3i(1,0,1));let c011=contactFieldCell(base+vec3i(0,1,1));let c111=contactFieldCell(base+vec3i(1,1,1));
  return mix(mix(mix(c000,c100,f.x),mix(c010,c110,f.x),f.y),mix(mix(c001,c101,f.x),mix(c011,c111,f.x),f.y),f.z);
}
struct ContactSurface { point:vec3f, normal:vec3f, valid:bool }
// A loop bound the compiler cannot fold (the lattice is never empty): the
// field has one evaluation site below, and Metal must not unroll it into one
// inlined sampler per stage and tap.
fn contactBound(n:u32)->u32{return n+u32(max(-u.gridInfo.x,0.0));}
// Stage 0 measures the raster crossing, stages 1..4 are Newton steps along
// the ray (value and central difference), stage 5 takes the gradient and the
// final value at the refined point.
fn refineContactSurface(ro:vec3f,rd:vec3f,rasterT:f32,cellSize:f32)->ContactSurface{
  let radius=1.35*cellSize;let lo=max(1e-4,rasterT-radius);let hi=rasterT+radius;var t=rasterT;
  let epsilon=max(2e-4,0.18*cellSize);let e=max(3e-4,0.3*cellSize);
  var initialError=0.0;var finalValue=0.0;var gradient=vec3f(0.0);var point=ro+rd*t;var settled=false;
  for(var stage=0u;stage<contactBound(6u);stage+=1u){
    let newton=stage>=1u&&stage<=4u;
    if(newton&&settled){continue;}
    point=ro+rd*t;
    var taps:array<vec3f,7>;var count=1u;taps[0]=point;
    if(newton){taps[1]=point+rd*epsilon;taps[2]=point-rd*epsilon;count=3u;}
    if(stage==5u){
      taps[1]=point+vec3f(e,0,0);taps[2]=point-vec3f(e,0,0);taps[3]=point+vec3f(0,e,0);taps[4]=point-vec3f(0,e,0);
      taps[5]=point+vec3f(0,0,e);taps[6]=point-vec3f(0,0,e);count=7u;
    }
    var value:array<f32,7>;
    for(var k=0u;k<min(count,contactBound(7u));k+=1u){value[k]=contactFluidValue(taps[k]);}
    if(stage==0u){initialError=abs(value[0]-0.5);}
    else if(newton){
      let derivative=(value[1]-value[2])/(2.0*epsilon);
      if(abs(derivative)<1e-5){settled=true;}else{t=clamp(t-(value[0]-0.5)/derivative,lo,hi);}
    }else{
      gradient=vec3f(value[1]-value[2],value[3]-value[4],value[5]-value[6])/(2.0*e);finalValue=value[0];
    }
  }
  let normal=select(-rd,-normalize(gradient),length(gradient)>1e-5);return ContactSurface(point,normal,initialError<0.42&&abs(finalValue-0.5)<0.12);
}
// The compact SVO G-buffer uses zero linear depth on a miss, while the raster
// compatibility pass retains its historical half-float maximum sentinel.
fn resolvedDrySceneDepth(encodedDepth:f32)->f32{return select(65504.0,encodedDepth,encodedDepth>0.0);}
${waterCausticReceiverWGSL}
fn causticModulation(uv:vec2f)->vec3f{
  if(waterCausticStrength()<=0.0||!waterInterfaceUVValid(uv)){return vec3f(1);}
  let size=vec2i(textureDimensions(sceneTexture));
  let at=clamp(vec2i(uv*vec2f(size)),vec2i(0),size-1);
  let depth=resolvedDrySceneDepth(textureLoad(sceneTexture,at,0).a);
  if(depth>60000.0){return vec3f(1);}
  let ray=cameraRay((vec2f(at)+.5)/vec2f(size));
  return dryReceiverCaustic(u.cameraPosition.xyz+ray*depth);
}
// A back face that lies on the dry scene's own solid is a liquid/basin contact,
// not a water-to-air interface. The mesh is extracted at solver-cell pitch, so
// refracting out through its facets displaced and tinted the refined floor per
// coarse facet (concentric terraces in a pond), and light does not leave an
// opaque basin anyway. No extraction path receives solid occupancy, so the
// contact is recognised here: the refined dry surface along the exit pixel's
// ray lies no more than ~a solver cell behind the back face, measured along the
// back normal so grazing views of a flat floor classify like head-on ones. A
// dry surface in front of the back face can instead be an unrelated foreground
// occluder after refraction shifts exitUV. Return signed normal separation;
// only bounded proximity or a verified refracted-ray hit proves contact.
fn backSolidNormalGap(back:vec3f,exitN:vec3f,exitUV:vec2f)->f32{
  if(!waterInterfaceUVValid(exitUV)){return 1e20;}
  let dry=waterReflectionDepth(exitUV);if(dry>60000.0){return 1e20;}
  let ray=back-u.cameraPosition.xyz;let backDistance=length(ray);
  return (dry-backDistance)*abs(dot(ray/max(backDistance,1e-6),exitN));
}
// Screen-space march of the refracted ray against the refined dry depth, as in
// SSR: eight linear steps over reach, then four bisections of the bracketing
// step; twelve dry-scene taps in all. Returns (uv, path length, valid). A
// crossing whose overshoot survives bisection is the ray passing behind a
// foreground occluder's silhouette rather than landing on a surface, and is
// refused like a march that leaves the screen or never crosses.
fn solidTerminatedHit(origin:vec3f,direction:vec3f,reach:f32)->vec4f{
  let ro=u.cameraPosition.xyz;let step=reach/8.0;var lo=0.0;var hi=-1.0;var overshoot=0.0;
  for(var i=1;i<=8;i+=1){let t=step*f32(i);let p=origin+direction*t;let uv=project(p);if(any(uv<vec2f(0.0))||any(uv>vec2f(1.0))){break;}let behind=length(p-ro)-waterReflectionDepth(uv);if(behind>=0.0){hi=t;overshoot=behind;break;}lo=t;}
  if(hi<0.0){return vec4f(0.0);}
  for(var i=0;i<4;i+=1){let mid=.5*(lo+hi);let p=origin+direction*mid;let behind=length(p-ro)-waterReflectionDepth(project(p));if(behind>=0.0){hi=mid;overshoot=behind;}else{lo=mid;}}
  return vec4f(project(origin+direction*hi),hi,select(0.0,1.0,overshoot<=step));
}
// A solid-clipped exit already has a world-space endpoint and optical path.
// If a foreground surface hides that endpoint, keep the visible submerged
// receiver as the colour fallback. Never replace its thickness with an
// intersection against the silhouette of the coping.
fn submergedReceiver(exit:WaterRayExit,entryUV:vec2f,cell:f32)->vec3f{
  let mismatch=abs(waterReflectionDepth(exit.uv)-length(exit.point-u.cameraPosition.xyz));
  let visible=1.0-smoothstep(.5*cell,1.5*cell,mismatch);
  var color=safeSample(sceneTexture,entryUV).rgb;
  if(visible>0.0){color=mix(color,safeSample(sceneTexture,exit.uv).rgb,visible);}
  // Visibility chooses a source for dry radiance. The light bundle still
  // lands at the refracted ray's solid endpoint, even behind the coping.
  return color*solidReceiverCaustic(exit.point,exit.normal);
}
// The first depth-tested pair describes only the nearest connected water
// interval. A breaking sheet can leave another interval behind it, so the
// interface raster peels one more front/back pair after the first exit. Shade
// that pair before the foreground interval consumes the transmitted radiance.
// Interpolating depth across a leaf/sky edge invents a false sloping receiver.
// Keep depth and radiance on the same discrete visibility sample.
fn waterReflectionColor(uv:vec2f)->vec3f{
  let dims=textureDimensions(sceneTexture);
  let pixel=clamp(vec2i(uv*vec2f(dims)),vec2i(0),vec2i(dims)-1);
  // Match the depth footprint: bilinear colour would pull unvalidated sky
  // across silhouettes even when the ray correctly hit a dark leaf.
  return textureLoad(sceneTexture,pixel,0).rgb;
}
fn waterReflectionDepth(uv:vec2f)->f32{
  let size=vec2i(textureDimensions(sceneTexture));
  let pixel=clamp(vec2i(uv*vec2f(size)),vec2i(0),size-vec2i(1));
  return resolvedDrySceneDepth(textureLoad(sceneTexture,pixel,0).a);
}
${environmentCloudShader("waterScene")}
// The reflected sky uses the same resolved radiance palette as dry scenery.
// Its directional key is evaluated separately by unifiedWaterSpecular, once.
fn waterEnvironmentRadiance(direction:vec3f)->vec3f{
  if(waterScene.environmentLowerEnabled.w<.5){return environmentLight(direction);}
  let r2=waterRoughness()*waterRoughness();
  let lower=waterScene.environmentLowerEnabled.xyz;
  let upper=waterScene.environmentUpperScale.xyz;
  let sky=mix(mix(lower,upper,clamp(direction.y*.5+.5,0.0,1.0)),.5*(lower+upper),r2);
  let accent=waterScene.environmentAccentPower.xyz*.13*pow(1.0-abs(direction.y),mix(waterScene.environmentAccentPower.w,1.0,r2));
  return svoEnvironmentCloudRadiance(sky+accent,direction,waterRoughness(),waterScene.surface.y,lower,upper,waterScene.environmentKeyRadiance.xyz,waterScene.environmentKeyDirection.xyz)*waterScene.environmentUpperScale.w;
}
// The body's in-scattering (webgpu-lighting.ts waterScatterFluence, waterLitInScatter): where the scene's scatter is an
// albedo, the medium scatters the sun refracted through the surface and the sky through the Snell window, each
// extinguished by the scatterer's depth below the surface on its way in, so the in-scattered light follows the set's
// light (shade, dusk, night) and deep water seen from above is darker than a sheet seen edge on. The unlit radiance
// (a document's legacy scatter) adds back the same light everywhere.
const WATER_SKY_TRANSMITTANCE:f32=${WATER_SKY_TRANSMITTANCE};
const WATER_SKY_PATH_PER_DEPTH:f32=${WATER_SKY_PATH_PER_DEPTH};
fn waterSunFluence()->vec4f{
  let eta=waterIndexOfRefraction();let c=normalize(waterKeyDirection()).y;if(c<=0.0){return vec4f(0.0,0.0,0.0,1.0);}
  let cr=sqrt(1.0-(1.0-c*c)/(eta*eta));
  return vec4f(waterKeyColor()*(1.0-dielectricInterfaceReflectance(c,1.0/eta))*c/cr,1.0/cr);
}
fn waterSkyFluence()->vec3f{let eta=waterIndexOfRefraction();return waterEnvironmentRadiance(vec3f(0.0,1.0,0.0))*eta*eta*WATER_SKY_TRANSMITTANCE*6.28318531*(1.0-sqrt(1.0-1.0/(eta*eta)));}
fn waterInScatter(distance:f32,direction:vec3f)->vec3f{
  let sigma=waterAbsorption();let L=max(distance,0.0);
  if(!waterScatterLit()){return waterScatter()*(vec3f(1.0)-exp(-sigma*L));}
  let descent=max(-direction.y,0.0);let sun=waterSunFluence();let ks=1.0+sun.w*descent;let kk=1.0+WATER_SKY_PATH_PER_DEPTH*descent;
  return waterScatter()*(sun.xyz*(vec3f(1.0)-exp(-sigma*ks*L))/ks+waterSkyFluence()*(vec3f(1.0)-exp(-sigma*kk*L))/kk)/12.5663706;
}
// Light through distance (m) of the body along direction: the incident light's Beer-Lambert share plus the body's own.
fn waterBodyTransmission(incident:vec3f,distance:f32,direction:vec3f)->vec3f{return incident*unifiedBeerLambert(waterAbsorption(),distance)+waterInScatter(distance,direction);}
@group(0) @binding(23) var reflectionDepthBounds:texture_2d<f32>;
fn waterReflectionDepthDimensions()->vec2u{return textureDimensions(sceneTexture);}
fn waterReflectionDepthBounds(tile:vec2i)->vec2f{return textureLoad(reflectionDepthBounds,tile,0).xy;}
${createWaterReflectionWGSL(true)}
${waterReflectionFilterWGSL}
${waterDielectricInterfaceWGSL}
${waterSolidContactWGSL}
struct ReflectionOut { @location(0) front:vec4f,@location(1) rear:vec4f }
${waterTransmissionWGSL}
fn reflectionForInterface(positions:texture_2d<f32>,normals:texture_2d<f32>,uv:vec2f)->vec4f{
  let p=safePositionSample(positions,uv);if(p.a<.5){return vec4f(0);}
  var n=normalize(safeInterfaceSample(normals,uv).xyz);
  let rd=normalize(p.xyz-u.cameraPosition.xyz);
  if(dot(n,rd)>0.0){n=-n;}
  let cell=min(min(u.container.x/u.gridInfo.x,u.container.y/u.gridInfo.y),u.container.z/u.gridInfo.z);
  // The optical composite rejects this hidden interface too. Mark it invalid
  // so reconstruction cannot blur an occluded pixel's black radiance outward.
  if(waterReflectionDepth(uv)+max(.0015,.18*cell)<length(p.xyz-u.cameraPosition.xyz)){return vec4f(0,0,0,-1);}
  return waterReflectionSample(p.xyz+n*max(.002,.025*cell),reflect(rd,n),cell);
}
@fragment fn reflectionMain(input:VOut)->ReflectionOut{
  let uv=vec2f(input.uv.x,1.0-input.uv.y);
  return ReflectionOut(reflectionForInterface(frontPosition,frontNormal,uv),reflectionForInterface(rearFrontPosition,rearFrontNormal,uv));
}
fn refractedBackground(uv:vec2f,outgoing:vec3f)->vec3f{
  let toEdge=min(uv,1.0-uv)*vec2f(textureDimensions(sceneTexture));
  let coverage=smoothstep(0.0,2.0,min(toEdge.x,toEdge.y));
  if(coverage<=0.0){return waterEnvironmentRadiance(outgoing);}
  let dry=safeSample(sceneTexture,uv).rgb*causticModulation(uv);
  if(coverage>=1.0){return dry;}
  return mix(waterEnvironmentRadiance(outgoing),dry,coverage);
}
// Light reflected inside the liquid at a water-to-air exit stays in the
// liquid: in a crater or a thick crest, total internal reflection sends it
// down to the floor rather than out to the sky. March that ray against the
// refined dry depth at geometrically growing distances (one cell to a
// thousand: no scene scale is assumed), then bisect the bracketing step;
// sixteen dry-scene taps at most. A pixel-exact SSR walk cannot be used here:
// it accepts a receiver only within a depth tolerance of one pixel's sample,
// and a floor seen at a grazing angle changes depth by more than that between
// neighbouring pixels, so a steep ray steps over it. As in solidTerminatedHit,
// a crossing whose overshoot exceeds its bracketing step is the ray passing
// behind a silhouette and is refused. Returns (uv, travel, valid).
fn internalReflectionHit(origin:vec3f,direction:vec3f,cell:f32)->vec4f{
  let ro=u.cameraPosition.xyz;var lo=0.0;var hi=-1.0;var t=max(cell,1e-4);var overshoot=0.0;
  for(var i=0;i<11;i+=1){let p=origin+direction*t;let uv=project(p);if(!waterInterfaceUVValid(uv)){break;}let behind=length(p-ro)-waterReflectionDepth(uv);if(behind>=0.0){hi=t;overshoot=behind;break;}lo=t;t*=2.0;}
  if(hi<0.0){return vec4f(0.0);}
  let bracket=hi-lo;
  for(var i=0;i<5;i+=1){let mid=.5*(lo+hi);let p=origin+direction*mid;let behind=length(p-ro)-waterReflectionDepth(project(p));if(behind>=0.0){hi=mid;overshoot=behind;}else{lo=mid;}}
  return vec4f(project(origin+direction*hi),hi,select(0.0,1.0,overshoot<=bracket));
}
// The light a refracted ray brings out of the water comes from where that ray meets the dry scene: its receiver,
// found by the same march as an internal reflection's. A fixed throw along the ray (0.55 m past the exit, the
// receiver before 2026-12-08) took the background from wherever that point projected, so a thin fall a few
// centimetres in front of a wall refracted a patch from half a metre away, and every wobble of its normals threw
// that patch across the screen (the Canal falls' shards). A ray that meets no receiver within the march (it leaves
// the screen, or passes behind a silhouette) keeps the throw, which refractedBackground resolves to the environment
// off screen.
fn refractedReceiverUV(origin:vec3f,outgoing:vec3f,thickness:f32,cell:f32)->vec2f{
  let hit=internalReflectionHit(origin,outgoing,cell);
  if(hit.w>.5){return hit.xy;}
  return project(origin+outgoing*(.55+.45*thickness));
}
// The receiver's dry radiance, with its caustic, absorbed over the added leg.
// A ray that meets no visible receiver leaves the water along that direction
// and takes the distant environment. The march is spent where the reflection
// carries the exit's light: its share of the traced receiver rises from none
// at a reflectance of 0.1 (an exit well inside the critical angle, whose
// reflection is a few per cent of the pixel) to all of it at 0.3 and past,
// up to total internal reflection; below, the distant environment stands in.
fn internalWaterReflection(origin:vec3f,direction:vec3f,cell:f32,reflectance:f32)->vec3f{
  let environment=waterEnvironmentRadiance(direction);
  let traced=smoothstep(.1,.3,reflectance);
  if(traced<=0.0){return environment;}
  let hit=internalReflectionHit(origin,direction,cell);
  if(hit.w<.5){return environment;}
  let dry=safeSample(sceneTexture,hit.xy).rgb*causticModulation(hit.xy);
  return mix(environment,waterBodyTransmission(dry,hit.z,direction),traced);
}
fn compositeRearWater(textureUV:vec2f,dryColor:vec3f)->vec3f{
  let ro=u.cameraPosition.xyz;let forward=normalize(u.cameraTarget.xyz-ro);let rd=cameraRay(textureUV);
  let front=safePositionSample(rearFrontPosition,textureUV);if(front.a<.5){return dryColor;}
  let scene=safeSample(sceneTexture,textureUV);let frontDepth=dot(front.xyz-ro,rd);
  let cellSize=min(min(u.container.x/max(u.gridInfo.x,1.0),u.container.y/max(u.gridInfo.y,1.0)),u.container.z/max(u.gridInfo.z,1.0));
  if(resolvedDrySceneDepth(scene.a)+max(.0015,.18*cellSize)<frontDepth){return dryColor;}
  let frontNormalSample=safeInterfaceSample(rearFrontNormal,textureUV);let filmDensity=recoveredWallFilm(front,frontNormalSample);
  var n=normalize(frontNormalSample.xyz);if(dot(n,rd)>0.0){n=-n;}
  var inside=refract(rd,n,1.0/waterIndexOfRefraction());if(length(inside)<1e-5){inside=reflect(rd,n);}
  let exit=waterRayExit(rearBackPosition,rearBackNormal,textureUV,front.xyz,inside,cellSize);
  let exitUV=exit.uv;
  let worldAt=clamp(vec2i(textureUV*vec2f(textureDimensions(rearReflections))),vec2i(0),vec2i(textureDimensions(rearReflections))-1);
  let worldTransmission=textureLoad(rearReflections,worldAt,1,0);
  let useWorldTransmission=exit.distance<=0.0&&worldTransmission.a>0.0;
  if(exit.distance<=0.0&&!useWorldTransmission){return dryColor;}
  let back=vec4f(select(exit.point,front.xyz+inside*worldTransmission.a,useWorldTransmission),1);
  var exitN=select(exit.normal,inside,useWorldTransmission);
  var thickness=select(exit.distance,worldTransmission.a,useWorldTransmission);
  let thinBoundaryFilm=filmDensity>1e-4;
  var outgoing=inside;var transmitted=dryColor;
  // A basin contact ends the light at the refined solid (backSolidNormalGap).
  // Fail-safe when the march finds no surface: the unrefracted pixel, i.e.
  // dryColor, over its own dry depth, bounded by the march reach.
  let contactGap=backSolidNormalGap(back.xyz,exitN,exitUV);let contactReach=1.5*thickness+4.0*cellSize;var contactHit=vec4f(0.0);
  if(exit.solid<.5&&contactGap<=1.25*cellSize){contactHit=solidTerminatedHit(front.xyz,inside,contactReach);}
  if(exit.solid>=.5){transmitted=submergedReceiver(exit,textureUV,cellSize);}
  else if(verifiedWaterSolidContact(contactGap,cellSize,contactHit.w>.5)){if(contactHit.w>.5){thickness=contactHit.z;transmitted=safeSample(sceneTexture,contactHit.xy).rgb*causticModulation(contactHit.xy);}else{thickness=clamp(resolvedDrySceneDepth(scene.a)-frontDepth,1e-4,contactReach);}}
  else{if(dot(exitN,inside)<0.0){exitN=-exitN;}
  let internalReflection=reflect(inside,-exitN);let exitReflectance=dielectricInterfaceReflectance(dot(inside,exitN),waterIndexOfRefraction());
  outgoing=refract(inside,-exitN,waterIndexOfRefraction());if(length(outgoing)<1e-5){outgoing=internalReflection;}
  if(exitReflectance<1.0){let backgroundUV=refractedReceiverUV(back.xyz,outgoing,thickness,cellSize);transmitted=refractedBackground(backgroundUV,outgoing);}
  // Partition at this exit, then absorb the path already travelled through
  // water. A binary TIR tint after entrance Fresnel broke both continuity and
  // the energy partition at the critical angle.
  if(exitReflectance>0.0){transmitted=mix(transmitted,internalWaterReflection(back.xyz,internalReflection,cellSize,exitReflectance),exitReflectance);}}
  if(useWorldTransmission){thickness=worldTransmission.a;transmitted=worldTransmission.rgb;}
  let refracted=waterBodyTransmission(transmitted,thickness,inside);
  let reflectedDir=reflect(rd,n);let reflected=filteredWaterReflection(rearReflections,rearFrontPosition,rearFrontNormal,textureUV,front.xyz,n,reflectedDir,cellSize);
  let cosine=clamp(dot(-rd,n),0.0,1.0);let fresnel=unifiedDielectricFresnel(cosine,waterFresnelF0());var water=mix(refracted,reflected,fresnel);
  water+=waterKeyColor()*unifiedWaterSpecular(n,-rd,waterKeyDirection(),waterRoughness(),waterFresnelF0());
  // The augmented wall value tends continuously to zero, but a rasterized
  // Fresnel lobe does not: its last covered pixel is still fully reflective.
  // Fade only the last few percent of represented film mass so the true dry
  // edge is antialiased in scalar-field space. Bulk water never takes this
  // branch; the response reaches the ordinary water answer before the film
  // hands ownership back at the half-cell isovalue.
  if(thinBoundaryFilm){water=mix(dryColor,water,smoothstep(.015,.25,filmDensity));}
  return water;
}
// Scenery is geometry, not a screen-space overlay: every frond, batten and
// blade that used to be painted here in NDC is now an analytic primitive in
// the scene's own scenery graph, so it parallaxes, occludes and takes light like the rest
// of the world. Only the lens falloff remains, which belongs to the camera.
fn finish(color:vec3f,ndc:vec2f)->vec4f{if(linearHdrOutput>.5){return vec4f(color,1);}let c=color*(1.0-.08*dot(ndc*.55,ndc*.55));return vec4f(unifiedDisplayGradeBalanced(c,waterDisplayExposure(),waterDisplayToneCurve(),waterDisplayWhiteBalance()),1);}
// Whitewater (water-aeration.ts): the optical depth of the FLIP samples' fluctuation energy, accumulated by the
// particle overlay's Motion pass over this frame's dry depth, in alpha; zero everywhere when aeration is off. Foam is
// a cloud of bubbles that scatters what reaches it from every side, so it is lit as a diffuse layer facing the sky:
// the water's key over pi and the sky's radiance, at the albedo of dense foam. However thick it gets, some of the
// surface below shows through. Where the depth is zero the colour is returned as it came.
@group(0) @binding(28) var aerationDepth:texture_2d<f32>;
const WATER_AERATION_ALBEDO:f32=0.8;
const WATER_AERATION_COVER:f32=0.8;
fn aerationCover(ndc:vec2f)->f32{let depth=textureSampleLevel(aerationDepth,linearSampler,vec2f(.5+.5*ndc.x,.5-.5*ndc.y),0).a;if(!(depth>0.0)){return 0.0;}return WATER_AERATION_COVER*(1.0-exp(-depth));}
fn aerationRadiance()->vec3f{return WATER_AERATION_ALBEDO*(waterKeyColor()*max(waterKeyDirection().y,0.0)/3.14159265+waterEnvironmentRadiance(vec3f(0,1,0)));}
// Spray over the dry scene: the bubble cloud in front of whatever the pixel shows.
fn aerated(color:vec3f,ndc:vec2f)->vec3f{let cover=aerationCover(ndc);if(!(cover>0.0)){return color;}return mix(color,aerationRadiance(),cover);}
// The body's air (opt-in, aerationInBody, 2026-12-08): where the pixel shows water, the bubbles are in the water, so
// they scatter inside the body's transmission, under the surface's Fresnel reflection and highlight, which stay on top
// as they do over a plunge pool's foam. Off, the cloud is laid over the finished pixel, reflection and highlight
// included, as before.
fn aeratedBody(transmitted:vec3f,cover:f32)->vec3f{if(!(cover>0.0)){return transmitted;}return mix(transmitted,aerationRadiance(),cover);}
fn finishAerated(color:vec3f,ndc:vec2f)->vec4f{return finish(aerated(color,ndc),ndc);}
@fragment fn dryCompositeMain(input:VOut)->@location(0) vec4f{
  return finishAerated(textureLoad(sceneTexture,vec2i(input.position.xy),0).rgb,input.uv*2.0-1.0);
}
@fragment fn fragmentMain(input:VOut)->@location(0) vec4f{
  // Full-screen interpolated UV has Y=1 at the top of the render target,
  // while sampled WebGPU textures have Y=0 there. The shared legacy upscaler
  // performs the same conversion for the final target; all raster-path
  // intermediate reads and world projections must do it here as well.
  let ndc=input.uv*2.0-1.0;let textureUV=vec2f(input.uv.x,1.0-input.uv.y);let ro=u.cameraPosition.xyz;let forward=normalize(u.cameraTarget.xyz-ro);let right=cameraRightDirection(forward);let up=normalize(cross(right,forward));let aperture=cameraTanHalfFov();let rd=normalize(forward+right*ndc.x*u.viewport.x/max(u.viewport.y,1.0)*aperture+up*ndc.y*aperture);
  // All three attachments share this raster grid. An aligned surface sample
  // has only one contributing texel, including at a silhouette.
  let pixelCoord=vec2i(input.position.xy);
  let scene=textureLoad(sceneTexture,pixelCoord,0);
  if(wireframeOnly>.5){return finish(scene.rgb,ndc);}
  var front=textureLoad(frontPosition,pixelCoord,0);
  if(front.a<.5){return finishAerated(scene.rgb,ndc);}
  front=vec4f(front.xyz/front.a,front.a);
  udrInit();
  var frontDepth=dot(front.xyz-ro,rd);
  let cellSize=min(min(u.container.x/max(u.gridInfo.x,1.0),u.container.y/max(u.gridInfo.y,1.0)),u.container.z/max(u.gridInfo.z,1.0));let depthEpsilon=max(.0015,.18*cellSize);
  // Simple material: the actual mesh silhouette and normals over undistorted
  // scenery, fogged by the liquid the ray crosses. No refraction, environment
  // or optical contact repair. Shaded in display space, as the particle
  // spheres drawn over this target are, so both use one definition.
  if(simpleSurface>.5){
    let dryDepth=resolvedDrySceneDepth(scene.a);let dry=finish(scene.rgb,ndc);
    if(dryDepth+depthEpsilon<frontDepth){return dry;}
    var normal=normalize(safeInterfaceSample(frontNormal,textureUV).xyz);
    if(dot(normal,rd)>0.0){normal=-normal;}
    let pixel=vec2i(textureUV*vec2f(textureDimensions(backPosition)));
    let nearBack=textureLoad(backPosition,pixel,0);let rearFront=textureLoad(rearFrontPosition,pixel,0);let rearBack=textureLoad(rearBackPosition,pixel,0);
    // A missing back face is limited to one fluid cell, as it is when shaded.
    let backDepth=max(frontDepth,select(frontDepth+max(.002,cellSize),dot(nearBack.xyz-ro,rd),nearBack.a>=.5));
    let travel=simpleWaterPath(max(dryDepth,frontDepth),frontDepth,backDepth,
      select(-1.0,dot(rearFront.xyz-ro,rd),nearBack.a>=.5&&rearFront.a>=.5),select(-1.0,dot(rearBack.xyz-ro,rd),rearBack.a>=.5));
    return vec4f(simpleWaterOver(dry.rgb,travel,normal,rd,${SIMPLE_WATER_MURK_LENGTH_FRACTION}*sqrt(u.container.x*u.container.z)),1.0);
  }
  let frontNormalSample=safeInterfaceSample(frontNormal,textureUV);let filmDensity=recoveredWallFilm(front,frontNormalSample);var n=normalize(frontNormalSample.xyz);let contactBand=${CONTACT_RESOLVE_BAND_CELLS.toFixed(1)}*cellSize;
  // The dry scene already holds this pixel when its depth lies in front of the water by more than the contact refine can
  // move frontDepth (refineContactSurface stays within 1.35 cells of it): both returns below then give finish(scene.rgb,ndc),
  // so skip the rigid march that only decides between them.
  if(resolvedDrySceneDepth(scene.a)+depthEpsilon<frontDepth-1.4*cellSize){return finishAerated(scene.rgb,ndc);}
  // The body along the camera ray matters only within the contact band of the
  // water front, so it is traced no further than that. Its hit is used only when
  // it lies in that band, so a band that no body can hit (rigidHitMayLieWithin,
  // padded past the band test's rounding) skips the march with the same answer.
  var rigidFront=RigidHit(1e20,vec3f(0,1,0));let bandPad=1e-3*contactBand+4e-7*abs(frontDepth);
  if(u.gridInfo.w>.5&&rigidHitMayLieWithin(ro,rd,frontDepth-contactBand-bandPad,frontDepth+contactBand+bandPad)){rigidFront=nearestRigidBefore(ro,rd,frontDepth+contactBand);}
  if(u.gridInfo.w>.5&&rigidFront.t<1e19&&abs(rigidFront.t-frontDepth)<=contactBand){let contact=refineContactSurface(ro,rd,frontDepth,cellSize);if(contact.valid){front=vec4f(contact.point,1);frontDepth=dot(contact.point-ro,rd);n=contact.normal;}if(rigidFront.t<=frontDepth+max(3e-4,.03*cellSize)){return finishAerated(scene.rgb,ndc);}}
  if(resolvedDrySceneDepth(scene.a)+depthEpsilon<frontDepth){return finishAerated(scene.rgb,ndc);}
  if(dot(n,rd)>0.0){n=-n;}let etaIn=1.0/waterIndexOfRefraction();var inside=refract(rd,n,etaIn);if(length(inside)<1e-5){inside=reflect(rd,n);}
  let exit=waterRayExit(backPosition,backNormal,textureUV,front.xyz,inside,cellSize);
  let exitUV=exit.uv;let back=vec4f(exit.point,1);
  var exitPoint=exit.point;var exitN=exit.normal;var thickness=exit.distance;
  let meshExitValid=exit.distance>0.0;
  let thinBoundaryFilm=filmDensity>1e-4;
  let innerStep=max(.0005,cellSize*.08);let innerOrigin=front.xyz+inside*innerStep;let rigidExit=nearestRigidBefore(innerOrigin,inside,select(1e20,thickness-innerStep,meshExitValid));var opaqueSolidExit=false;
  if(rigidExit.t<1e19&&(!meshExitValid||rigidExit.t+innerStep<thickness)){opaqueSolidExit=true;exitPoint=innerOrigin+inside*rigidExit.t;thickness=length(exitPoint-front.xyz);}
  else if(!meshExitValid){
    // The refracted ray can pass behind the near coping, or leave a thin
    // feature where no back face was rasterised. Use only the visible camera
    // interval for attenuation, and leave through a back face parallel to the
    // front (a slab: the ray leaves along the camera ray, shifted by the
    // sheet), so the pixel takes the same refract-out path as its neighbours
    // rather than the unrefracted dry pixel (before 2026-12-08).
    let cameraBack=textureLoad(backPosition,pixelCoord,0);
    let visibleDry=resolvedDrySceneDepth(scene.a);
    var endDepth=frontDepth+cellSize;
    if(cameraBack.a>=.5){endDepth=length(cameraBack.xyz/cameraBack.a-ro);}
    thickness=max(.002,min(endDepth,visibleDry)-frontDepth);
    exitPoint=front.xyz+inside*thickness;exitN=-n;
  }
  var outgoing=inside;var internalReflection=inside;var exitReflectance=0.0;var backgroundUV=project(exitPoint);var transmittedScene=vec3f(0.0);
  // A liquid/basin back face (backSolidNormalGap) is not refracted out: the
  // refracted ray ends where it meets the refined dry solid, and its path
  // length is the absorbing thickness. Nothing lies behind that opaque exit, so
  // no rear water interval is composited. Fail-safe when the march leaves the
  // screen or never crosses: the unrefracted pixel's colour over its own dry
  // depth, bounded by the march reach.
  var contactGap=1e20;let contactReach=1.5*thickness+4.0*cellSize;var contactHit=vec4f(0.0);
  if(!opaqueSolidExit&&meshExitValid&&exit.solid<.5){contactGap=backSolidNormalGap(back.xyz,exitN,exitUV);if(contactGap<=1.25*cellSize){contactHit=solidTerminatedHit(front.xyz,inside,contactReach);}}
  if(!opaqueSolidExit&&exit.solid>=.5){
    transmittedScene=submergedReceiver(exit,textureUV,cellSize);
  }else if(verifiedWaterSolidContact(contactGap,cellSize,contactHit.w>.5)){
    if(contactHit.w>.5){backgroundUV=contactHit.xy;thickness=contactHit.z;}else{backgroundUV=textureUV;thickness=clamp(resolvedDrySceneDepth(scene.a)-frontDepth,1e-4,contactReach);}
    transmittedScene=safeSample(sceneTexture,backgroundUV).rgb*causticModulation(backgroundUV);
  }else{
  if(!opaqueSolidExit){if(dot(exitN,inside)<0.0){exitN=-exitN;}
  internalReflection=reflect(inside,-exitN);exitReflectance=dielectricInterfaceReflectance(dot(inside,exitN),waterIndexOfRefraction());
  outgoing=refract(inside,-exitN,waterIndexOfRefraction());if(length(outgoing)<1e-5){outgoing=internalReflection;}backgroundUV=refractedReceiverUV(exitPoint,outgoing,thickness,cellSize);}
  // The modulation goes on the *dry* term rather than on what comes back:
  // where a rear water interval exists it shades its own receiver and applies
  // its own caustic, and multiplying that result again would count the floor's
  // concentration twice through two layers of water.
  if(exitReflectance<1.0){transmittedScene=compositeRearWater(backgroundUV,refractedBackground(backgroundUV,outgoing));}
  if(exitReflectance>0.0){transmittedScene=mix(transmittedScene,internalWaterReflection(exitPoint,internalReflection,cellSize,exitReflectance),exitReflectance);}}
  // Absorption is the scene's, not the renderer's: the same clean-water rate
  // that turns a metre of water blue leaves a hand's breadth colourless.
  // A small in-scattering term keeps thick regions luminous instead of turning
  // into opaque ink, and has to grow with the absorption it accompanies.
  let worldAt=clamp(vec2i(textureUV*vec2f(textureDimensions(frontReflections))),vec2i(0),vec2i(textureDimensions(frontReflections))-1);
  let worldTransmission=textureLoad(frontReflections,worldAt,1,0);
  if(waterWorldTransmissionEligible(meshExitValid,opaqueSolidExit,worldTransmission.a,thickness)){thickness=worldTransmission.a;transmittedScene=worldTransmission.rgb;}
  let air=select(0.0,aerationCover(ndc),waterAerationInBody());
  let refracted=aeratedBody(waterBodyTransmission(transmittedScene,thickness,inside),air);let reflectedDir=reflect(rd,n);
  let reflected=filteredWaterReflection(frontReflections,frontPosition,frontNormal,textureUV,front.xyz,n,reflectedDir,cellSize);
  let cosine=clamp(dot(-rd,n),0.0,1.0);let fresnel=unifiedDielectricFresnel(cosine,waterFresnelF0());var water=mix(refracted,reflected,fresnel);
  water+=waterKeyColor()*unifiedWaterSpecular(n,-rd,waterKeyDirection(),waterRoughness(),waterFresnelF0());
  // All body colour is already in the absorbing transmission. Adding a
  // tint after Fresnel would inject light even into a fully reflected ray.
  // At a glass/solid contact there is no air-to-water interface carrying the
  // full Fresnel lobe above. Fade that presentation term with represented film
  // mass so rho->0 is optically continuous with the dry pane instead of a
  // high-contrast painted ribbon. A half-cell film retains the ordinary water
  // answer and naturally merges into bulk rendering.
  if(thinBoundaryFilm){water=mix(aeratedBody(transmittedScene,air),water,smoothstep(.015,.25,filmDensity));}
  if(waterAerationInBody()){return finish(water,ndc);}
  return finishAerated(water,ndc);
}
`;

async function checkedModule(device: GPUDevice, label: string, code: string) {
  const shaderModule = device.createShaderModule({ label, code });
  const info = await shaderModule.getCompilationInfo();
  const errors = info.messages.filter((message) => message.type === "error");
  if (errors.length) throw new Error(`${label}:\n${errors.map((error) => `${error.lineNum}:${error.linePos} ${error.message}`).join("\n")}`);
  return shaderModule;
}

/**
 * What the water pipeline needs from the document.
 *
 * One call rather than three setters, because the three facts are consumed by
 * one uniform and a scene change moves all of them together. `terrain` is the
 * caustic receiver: the water pipeline resamples it onto its own lattice rather
 * than taking a texture, so the CPU mirror stays `terrainHeightAt` and a grid
 * and an analytic heightfield reach the shader through the same path.
 */
export interface WaterSceneOpticsInput {
  readonly optics?: WaterOpticsAuthoring;
  readonly environment?: WaterEnvironmentRadiance;
  readonly grade?: DisplayGradeAuthoring;
  readonly directional?: {
    readonly direction?: readonly [number, number, number];
    readonly colorLinear?: readonly [number, number, number];
    readonly intensity?: number;
  };
  readonly terrain?: TerrainDescription;
  /** Main-thread content identity retained across the structured-clone seam. */
  readonly terrainContentStamp?: string;
  /** The plan the caustic map projects onto, in metres. */
  readonly container?: { readonly width_m: number; readonly depth_m: number };
}

/** SurfaceClip's bytes: n, origin, tiles. */
const SURFACE_CLIP_BYTES = 3 * 16;
type SurfaceDraw = { group: GPUBindGroup; vertices: GPUBuffer; indirect: GPUBuffer; offset: number };

export class RasterWaterPipeline {
  private lensOptions:LensBloomOptions=DEFAULT_LENS_BLOOM_OPTIONS;
  private lensCamera?:HdrLensBloom;
  private lensCompositeDescriptor?:GPURenderPipelineDescriptor;
  private readonly lensComposite=new Compiled(async()=>{
    const descriptor=this.lensCompositeDescriptor;
    if(!descriptor?.fragment)throw new Error("Water optical composite is not initialized");
    this.lensCamera??=new HdrLensBloom(this.device,this.targetFormat);
    const make=(label:string,constants:Record<string,number>)=>this.device.createRenderPipelineAsync({
      ...descriptor,label,fragment:{...descriptor.fragment!,constants:{linearHdrOutput:1,...constants},targets:[{format:"rgba16float"}]},
    });
    const [shaded,environment]=await Promise.all([
      make("Linear HDR complete water composite",{}),
      make("Linear HDR environment water composite",{screenSpaceReflections:0}),
      this.lensCamera.ensureReady(),
    ]);
    return {shaded,environment};
  });
  private lastLensApplied=false;
  private lensGrade=resolveDisplayGrade();
  setLensBloomOptions(options:Partial<LensBloomOptions>){
    this.lensOptions=resolveLensBloomOptions({...this.lensOptions,...options});
  }
  get lensBloomOptions():LensBloomOptions{return this.lensOptions;}
  get lensBloomReady():boolean{return !this.lensOptions.enabled||this.lensOptions.strength===0||this.lensComposite.ready;}
  get lensBloomApplied():boolean{return this.lastLensApplied;}
  get lensBloomLinearComposite():GPUTexture|undefined{return this.lastLensApplied?this.lensCamera?.linearComposite:undefined;}
  ensureLensBloomReady():Promise<void>{
    if(!this.lensOptions.enabled||this.lensOptions.strength===0)return Promise.resolve();
    return this.lensComposite.ensure().then(()=>{});
  }
  completeLensBloomFrame(completion:Promise<unknown>):void{this.lensCamera?.completeFrame(completion);}

  private extractPipeline?: GPUComputePipeline;
  /** Uniform Geometric: one thread per 4h window (extractTilesMain). */
  private collectWindowsPipeline?: GPUComputePipeline;
  private collectBulkWindowsPipeline?: GPUComputePipeline;
  private bulkPreparePipeline?: GPUComputePipeline;
  private bulkPrepareLayout?: GPUBindGroupLayout;
  private bulkPrepareBindGroup?: GPUBindGroup;
  private bulkWindowsDispatchBuffer?: GPUBuffer;
  /** The solver's BULK16 slot store, where it has one (mixedBulkPages). */
  private mixedBulk?: { readonly binding: GPUBufferBinding; readonly capacity: number };
  private extractWindowsPipeline?: GPUComputePipeline;
  private extractBlocksPipeline?: GPUComputePipeline;
  private orderWorklistPipeline?: GPUComputePipeline;
  /** Window list of the `windows` classify: a count word, then one word per
   * window of the lattice. */
  private surfaceWindows?: GPUBuffer;
  private extractionModule?: GPUShaderModule;
  private extractionPipelineLayout?: GPUPipelineLayout;
  /** QA (lanes and benchmarks): count-only classifiers, built on demand. */
  private countOnlyPipelines = new Map<WaterSurfaceClassify, GPUComputePipeline>();
  private reachReadQA = false;
  private preparePipeline?: GPUComputePipeline;
  private polygonisePipeline?: GPUComputePipeline;
  private transitionPipeline?: GPUComputePipeline;
  private capEmitPipeline?: GPUComputePipeline;
  private coarseCubePipeline?: GPUComputePipeline;
  private coarsePipeline?: GPUComputePipeline;
  private capPipeline?: GPUComputePipeline;
  /** The surface LOD (waterSurfaceLod) for a brick source bound after this; setSurfaceLod before setVolume. */
  private surfaceLod = waterSurfaceLod();
  setSurfaceLod(on: boolean) {
    this.surfaceLod = on;
    // A bound brick source's word (brickFieldWords' LOD bit) follows, so the claim is what this pipeline contours.
    const brick = this.levelSetSource?.brickPhi;
    if (brick && this.brickFieldBuffer) this.device.queue.writeBuffer(this.brickFieldBuffer, 0, brickFieldWords(brick, on, this.thinSheetDilation));
    this.claimSurfaceLod();
  }
  /** Thin sheets (water-thin-sheets.ts): live, the dilation a uniform word, so switching recompiles nothing; the next
   * frame extracts the surface again. */
  private thinSheets = waterThinSheets();
  setThinSheets(on: boolean) {
    if (on === this.thinSheets) return;
    this.thinSheets = on;
    if (this.brickFieldBuffer) this.device.queue.writeBuffer(this.brickFieldBuffer, 144, new Float32Array([this.thinSheetDilation, 0, 0, 0]));
    this.invalidateExtraction(on ? "thin sheets on" : "thin sheets off");
  }
  get thinSheetsEnabled(): boolean { return this.thinSheets; }
  private get thinSheetDilation(): number { return this.thinSheets ? WATER_THIN_SHEET_DILATION : 0; }
  /** The bound brick source's LOD claim (BrickPhiLodClaims): true only where this pipeline reads no h value off its
   * surface blocks' h cubes: the LOD on, no surface solids clipping the field, and no rigid body (the contact refine
   * samples the field about a body's waterline at h, through the reach read). */
  private lodClaimOwner?: BrickPhiLodClaims;
  private lodClaimed = false;
  private claimSurfaceLod() {
    const lod = this.levelSetSource?.brickPhi?.lod, source = this.levelSetSource;
    if (this.lodClaimOwner && this.lodClaimOwner !== lod) { this.lodClaimOwner.release(this); this.lodClaimOwner = undefined; }
    if (!lod || !source) { this.lodClaimed = false; return; }
    this.lodClaimed = this.surfaceLod && this.rigidBodyCount === 0 && !source.solidBoundary && !source.staticContourGeometry && !source.mixedOwnership;
    lod.claim(this, this.lodClaimed); this.lodClaimOwner = lod;
  }
  private surfaceFrontPipeline?: GPURenderPipeline;
  private surfaceBackPipeline?: GPURenderPipeline;
  private surfaceRearFrontPipeline?: GPURenderPipeline;
  private surfaceRearBackPipeline?: GPURenderPipeline;
  private surfaceWireframePipeline?: GPURenderPipeline;
  private causticPipeline?: GPURenderPipeline;
  private reflectionPipeline?: GPURenderPipeline;
  private reflectionBoundsPipeline?: GPUComputePipeline;
  private reflectionBounds?: GPUTexture;
  private reflectionBoundsGroups = new WeakMap<GPUTextureView, GPUBindGroup>();
  private transmissionRequestPipeline?: GPURenderPipeline;
  private transmissionVerifyPipeline?: GPURenderPipeline;
  private transmissionRequestLayout?: GPUBindGroupLayout;
  private transmissionRequestBindGroups = new WeakMap<GPUTextureView, GPUBindGroup>();
  private worldRefractionEnabled = false;
  private lastWorldRefractionsApplied = false;
  private reflectionLayout?: GPUBindGroupLayout;
  private reflectionBindGroups = new WeakMap<GPUTextureView, GPUBindGroup>();
  private frontReflections?: GPUTexture;
  private frontWorldReflections?: GPUTexture;
  private rearWorldReflections?: GPUTexture;
  private worldReflectionEncoder?: WaterWorldReflectionEncoder;
  private lastWorldReflectionsApplied = false;
  private rearReflections?: GPUTexture;
  private compositePipeline?: GPURenderPipeline;
  private dryCompositePipeline?: GPURenderPipeline;
  private environmentCompositePipeline?: GPURenderPipeline;
  private reflectionMode: WaterReflectionMode = "screen-space";
  private wireframeCompositePipeline?: GPURenderPipeline;
  private simpleCompositePipeline?: GPURenderPipeline;
  private contourStaticPipeline?: GPUComputePipeline;
  private samplePipeline?: GPUComputePipeline;
  private sampleGrid?: GPUTexture;
  private interpolateSamples = false;
  private sampleFraction = 1;
  /** The revision `encodeExtractionAhead` extracted, until the frame that draws it closes its extraction stage. */
  private extractedAheadRevision = -1;
  /** Frames that drew a mesh extracted ahead (diagnostic). */
  framesExtractedAhead = 0;
  private extractedFraction = 1;
  private sampleHistory?: {
    older: GPUTexture; previous: GPUTexture; current: GPUTexture;
    blend: GPUBindGroup; blendPrevious: GPUBindGroup; revision?: number;
  };
  private sampleBlendPipeline?: GPUComputePipeline;
  private interpolationFactor?: GPUBuffer;

  get hasSampleHistory() { return this.sampleHistory?.revision !== undefined; }

  setSurfaceInterpolation(enabled: boolean, fraction: number) {
    if (this.interpolateSamples !== enabled) {
      this.interpolateSamples = enabled;
      this.contourSourceDirty = true;
      this.extractedRevision = -1;
    }
    this.sampleFraction = fraction;
  }
  private sampleOrigin?: GPUBuffer;
  private sampleInputs?: GPUBindGroup;
  private sampleOutput?: GPUBindGroup;
  private contourStaticGrid?: GPUTexture;
  private contourStaticSource?: DenseLevelSetVolumeConsumerSource["staticContourGeometry"];
  private contourSourceDirty = false;
  private extractLayout?: GPUBindGroupLayout;
  private prepareLayout?: GPUBindGroupLayout;
  private causticLayout?: GPUBindGroupLayout;
  private surfaceLayout?: GPUBindGroupLayout;
  private surfacePeelLayout?: GPUBindGroupLayout;
  private compositeLayout?: GPUBindGroupLayout;
  /** A clear fluid-only background is immutable and needs one full-frame clear per attachment lifetime. */
  private clearBackgroundEncoded = false;
  private sampler?: GPUSampler;
  private vertexBuffer?: GPUBuffer;
  private indirectBuffer?: GPUBuffer;
  /**
   * GPU-resident source for the per-frame indirect-header reset.
   *
   * The reset used to be two `queue.writeBuffer` calls per frame into a buffer
   * the GPU otherwise wholly owns — a host staging round trip for 24 bytes, and
   * one applied at submit time rather than in encoder order, so any earlier
   * pass in the same command buffer would have read the already-clobbered
   * header. Both patterns live here instead and are copied buffer-to-buffer in
   * the encoder, which is both free of host traffic and correctly ordered.
   */
  private indirectResetTemplate?: GPUBuffer;
  private activeCubeBuffer?: GPUBuffer;
  private polygoniseDispatchBuffer?: GPUBuffer;
  private extractBindGroup?: GPUBindGroup;
  private denseNormalPhi?: GPUTexture;
  private mixedOwnership?: GPUBufferBinding;
  /** Blocks of the bound mixed presentation's page pool; 0 with none bound. */
  private mixedBlocks = 0;
  private mixedFrame?: GPUBufferBinding;
  /** Uniform Geometric's 4h vertex base; with it the extraction binds no cell field. */
  private coarseVertexPhi?: GPUTexture;
  private levelSetSource?: DenseLevelSetVolumeConsumerSource;
  /** A 1^3 field for a 3D texture binding the bound source never loads. */
  private fallbackField?: GPUTexture;
  private fallbackSolidTerrain?: GPUTexture;
  private fallbackSolidUniform?: GPUBuffer;
  private prepareBindGroup?: GPUBindGroup;
  private causticBindGroup?: GPUBindGroup;
  private surfaceBindGroup?: GPUBindGroup;
  private surfaceUnpeeledBindGroup?: GPUBindGroup;
  private surfacePeelBindGroup?: GPUBindGroup;
  private compositeBindGroup?: GPUBindGroup;
  private compositeBindGroups = new WeakMap<GPUTextureView, GPUBindGroup>();
  private fallbackAeration?: GPUTexture;
  private aerationView?: GPUTextureView;
  private aerationEncoder?: (encoder: GPUCommandEncoder) => GPUTextureView | undefined;
  /** Whitewater (water-aeration.ts): called once a frame after the dry scene is drawn and before the shaded composite,
   * it encodes the optical depth the composite lights and returns its view; undefined (or no encoder) binds none. */
  setAerationEncoder(encode: ((encoder: GPUCommandEncoder) => GPUTextureView | undefined) | undefined) { this.aerationEncoder = encode; }
  private bindAeration(view: GPUTextureView | undefined) {
    if (view === this.aerationView) return;
    this.aerationView = view;
    this.compositeBindGroups = new WeakMap();
    this.worldCompositeBindGroups = new WeakMap();
  }
  private worldCompositeBindGroups = new WeakMap<GPUTextureView, GPUBindGroup>();
  private wireframeSceneBindGroups = new WeakMap<GPUTextureView, GPUBindGroup>();
  private rigidSceneLayout?: GPUBindGroupLayout;
  private rigidScenePipeline?: GPURenderPipeline;
  private rigidSceneBindGroup?: GPUBindGroup;
  private rigidBodyCount = 0;
  private rigidSurfaceCuts?: GPUTextureView;
  private fallbackRigidSurfaceCuts?: RigidCutRenderAtlas;
  private sceneTexture?: GPUTexture;
  private sceneTextureView?: GPUTextureView;
  private interfaceViews?: SimpleWaterInterfaces;
  private frontPosition?: GPUTexture;
  private frontNormal?: GPUTexture;
  private frontDepth?: GPUTexture;
  private backPosition?: GPUTexture;
  private backNormal?: GPUTexture;
  private backDepth?: GPUTexture;
  private rearFrontPosition?: GPUTexture;
  private rearFrontNormal?: GPUTexture;
  private rearFrontDepth?: GPUTexture;
  private rearBackPosition?: GPUTexture;
  private rearBackNormal?: GPUTexture;
  private rearBackDepth?: GPUTexture;
  private causticTexture?: GPUTexture;
  private causticReceiver?: GPUTexture;
  private waterSceneOpticsBuffer?: GPUBuffer;
  private readonly waterSceneOptics = new Float32Array(WATER_SCENE_OPTICS_FLOATS);
  private waterSceneOpticsDirty = true;
  private causticStrength = 0;
  private receiverKey = "";
  private readonly receiverStampByTerrain = new WeakMap<TerrainDescription, string>();
  private geometryKey = "";
  private targetKey = "";
  private volume?: GPUTexture;
  private extractedRevision = -1;
  surfaceExtractionReason = "startup";
  private extractionCount = 0;
  get surfaceExtractionCount(): number { return this.extractionCount; }
  private lastExtractionAt_ms = -Infinity;
  private causticsValid = false;
  private sceneHasFluid = true;
  private dryInterfaceClearsEncoded = false;
  private disabledStages: DisabledRenderStages = NO_DISABLED_RENDER_STAGES;
  private secondaryParticles?: SecondaryParticleRenderPipeline;
  /** The particle display's Water view: the solver's records as spheres in the interfaces. */
  private particleWater?: ParticleWaterInterface;
  private particleWaterReady = false;
  /** A cosmetic mesh in the same SurfaceVertex layout, drawn after the level set's in every interface pass. */
  private extraSurface?: SurfaceDraw;
  private detailSurfaces: SurfaceDraw[] = [];
  private detailClipKey = "";
  /** The detail mask's buffer (a fine engine's dir) the level set's mesh is clipped by, or the 4-byte stand-in. */
  private surfaceClipMask?: GPUBuffer;
  private surfaceClipNone?: GPUBuffer;
  /** The level set mesh's clip (the detail boxes) and the extra meshes' (none). */
  private surfaceClipBuffer?: GPUBuffer;
  private surfaceNoClipBuffer?: GPUBuffer;
  private fluidDomain?: FluidDomain;
  private fallbackSparseControl?: GPUBuffer;
  /** The extraction's and the composite's BrickField word (brickFieldWords): the bound source's brickPhi, if any. */
  private brickFieldBuffer?: GPUBuffer;
  /** Created on the first capture and reused by every later one. */
  private surfaceDiagnosticReadback?: StagedReadback;
  /** Vertices the mesh held when the pending receipt was encoded. */
  private surfaceDiagnosticCapacity = 0;
  /** A receipt whose extraction asked for more vertices than the mesh holds
   * (whole triangles were dropped): that count, and the capacity. The next
   * encode throws. */
  private meshOverflowVertices = 0;
  private meshOverflowCapacity = 0;
  private surfaceDiagnosticCompletion?: Promise<WaterRenderDiagnostics | undefined>;
  private lastSurfaceDiagnostics?: WaterRenderDiagnostics;
  private lastSurfaceDiagnosticEncodeAt_ms = -Infinity;
  // An extraction can land while the bounded diagnostics readback is still
  // throttled (or an older receipt is in flight). Keep the replacement receipt
  // armed after the mesh revision stops changing so a paused UI cannot retain
  // an obsolete "empty" result beside newly published geometry.
  private surfaceDiagnosticsDirty = false;
  private readonly surfaceSourceFrameCounts: Record<WaterSurfaceGeometrySource, number> = {
    empty: 0,
    volume: 0,
  };

  constructor(
    private readonly device: GPUDevice,
    private readonly targetFormat: GPUTextureFormat,
    private readonly uniformBuffer: GPUBuffer,
    private readonly bodyBuffer: GPUBuffer,
  ) {
    // Clean water and the default key until a document says otherwise, so a
    // caller that never sets scene optics gets the frozen table verbatim.
    this.setSceneOptics({});
  }

  /**
   * Adopt the document's medium, key light and caustic receiver.
   *
   * Idempotent and cheap: the uniform is only written when a lane actually
   * changes, and the receiver is only resampled when the heightfield identity
   * or the container does. Both are per-scene facts arriving on a per-frame
   * call.
   */
  setSceneOptics(input: WaterSceneOpticsInput) {
    this.lensGrade=resolveDisplayGrade(input.grade);
    const packed = packWaterSceneOptics(
      resolveWaterOptics(input.optics),
      resolveWaterKeyLight(input.directional),
      resolveDisplayGrade(input.grade),
      input.environment,
    );
    this.causticStrength = packed[15];
    for (let index = 0; index < packed.length; index += 1) {
      // Receiver lanes are pipeline-owned and may already contain the sampled
      // heightfield. The document packet carries placeholders there only to
      // preserve the WGSL layout; a per-frame scene adoption must not erase
      // them before updateCausticReceiver's identity fast path returns.
      if (index >= WATER_SCENE_OPTICS_RECEIVER_FLOAT_OFFSET
          && index < WATER_SCENE_OPTICS_RECEIVER_FLOAT_OFFSET + 8) continue;
      if (this.waterSceneOptics[index] === packed[index]) continue;
      this.waterSceneOptics[index] = packed[index];
      this.waterSceneOpticsDirty = true;
    }
    this.updateCausticReceiver(
      input.terrain,
      input.container?.width_m ?? 0,
      input.container?.depth_m ?? 0,
      input.terrainContentStamp,
    );
    this.flushSceneOptics();
  }

  setReflectionMode(mode: WaterReflectionMode) { this.reflectionMode = mode; }
  setWorldRefractionEnabled(enabled: boolean) { this.worldRefractionEnabled = enabled; }
  get worldRefractionsApplied(): boolean { return this.lastWorldRefractionsApplied; }
  setWorldReflectionEncoder(encode?: WaterWorldReflectionEncoder) { this.worldReflectionEncoder = encode; }
  get worldReflectionsApplied(): boolean { return this.lastWorldReflectionsApplied; }

  private flushSceneOptics() {
    if (!this.waterSceneOpticsBuffer || !this.waterSceneOpticsDirty) return;
    this.device.queue.writeBuffer(this.waterSceneOpticsBuffer, 0, this.waterSceneOptics);
    this.waterSceneOpticsDirty = false;
  }

  /**
   * Resample the scene's ground onto the caustic map's own lattice.
   *
   * `terrainHeightAt` rather than the grid's samples, because an analytic
   * terrain and a sculpted grid must reach the same shader through the same
   * path, and because the CPU function is the one the stones, the solver and
   * the renderer all already agree on. The lattice is container-aligned and
   * square in *samples*, not in metres: it matches the map it feeds, so one map
   * texel gets one receiver sample.
   */
  private updateCausticReceiver(
    terrain: TerrainDescription | undefined,
    width: number,
    depth: number,
    publishedStamp?: string,
  ) {
    // The published stamp is computed and memoized before the document crosses
    // into the worker. Direct/headless callers retain the same identity-memo
    // behavior locally, while the key itself remains purely content-based.
    let contentStamp = publishedStamp;
    if (contentStamp === undefined && terrain) {
      contentStamp = this.receiverStampByTerrain.get(terrain);
      if (contentStamp === undefined) {
        contentStamp = terrainContentStamp(terrain);
        this.receiverStampByTerrain.set(terrain, contentStamp);
      }
    }
    const key = causticReceiverContentKey(terrain, width, depth, contentStamp);
    if (key === this.receiverKey) return;
    this.receiverKey = key;
    if (!this.causticReceiver) return;
    const size = CAUSTIC_MAP_RESOLUTION;
    const spacing = Math.max(Math.max(width, depth) / (size - 1), 1e-6);
    const originX = -0.5 * width, originZ = -0.5 * depth;
    const heights = new Float32Array(size * size);
    if (terrain && width > 0 && depth > 0) {
      for (let row = 0; row < size; row += 1) {
        const z = originZ + row * spacing;
        for (let column = 0; column < size; column += 1) {
          heights[row * size + column] = terrainHeightAt(terrain, originX + column * spacing, z);
        }
      }
    }
    this.device.queue.writeTexture({ texture: this.causticReceiver }, heights, { bytesPerRow: size * 4, rowsPerImage: size }, { width: size, height: size });
    // A single spacing on both axes, so the shader's mirror of
    // `sampleTerrainGrid` needs no per-axis case. The lattice therefore covers
    // at least the container and overhangs the shorter axis, which costs
    // nothing: the overhang samples ground the map can never address.
    const lanes = terrain && width > 0 && depth > 0
      ? [originX, originZ, spacing, 0, size, size, 0, 0]
      : [0, 0, 1, 0, 0, 0, 0, 0];
    for (let index = 0; index < lanes.length; index += 1) {
      const slot = WATER_SCENE_OPTICS_RECEIVER_FLOAT_OFFSET + index;
      if (this.waterSceneOptics[slot] === lanes[index]) continue;
      this.waterSceneOptics[slot] = lanes[index];
      this.waterSceneOpticsDirty = true;
    }
    this.rebuildBindGroups();
  }

  async initialize(
    onProgress:(label:string,completed:number,total:number)=>void=()=>{},
  ) {
    if (this.device.limits.maxSampledTexturesPerShaderStage < 17) throw new Error("Water composite with editable rigid surfaces requires 17 sampled textures per shader stage");
    const [extract, prepare, bulkPrepare, surface, wireframe, caustic, composite, rigidScene, reflectionBounds] = await Promise.all([
      checkedModule(this.device, "Water isosurface extraction", surfaceExtractionShader),
      checkedModule(this.device, "Water extraction dispatch prepare", extractionPrepareShader),
      checkedModule(this.device, "Water BULK16 window dispatch prepare", extractionBulkPrepareShader),
      checkedModule(this.device, "Water interface raster", surfaceRasterShader),
      checkedModule(this.device, "Water surface wireframe", surfaceWireframeShader),
      checkedModule(this.device, "Water caustic projection", causticShader),
      checkedModule(this.device, "Water optical composite", compositeShader),
      checkedModule(this.device, "Fluid-only rigid bodies", fluidOnlyRigidSceneShader),
      checkedModule(this.device, "Water reflection depth bounds", waterReflectionBoundsWGSL)
    ]);
    this.extractLayout = this.device.createBindGroupLayout({ label: "Water extraction bindings", entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "unfilterable-float", viewDimension: "3d" } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } }
      ,{ binding: 13, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "unfilterable-float", viewDimension: "3d" } }
      ,{ binding: 14, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } }
      ,{ binding: 15, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "unfilterable-float", viewDimension: "3d" } }
      ,{ binding: 16, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } }
      ,{ binding: 17, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } }
      ,{ binding: 18, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } }
      ,{ binding: 19, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } }
      ,{ binding: 20, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "unfilterable-float", viewDimension: "2d" } }
      ,{ binding: 21, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } }
      ,{ binding: 22, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } }
      ,{ binding: 23, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } }
      ,{ binding: 24, visibility: GPUShaderStage.COMPUTE, texture:{sampleType:"unfilterable-float",viewDimension:"2d"} }
      ,{ binding: 25, visibility: GPUShaderStage.COMPUTE, texture:{sampleType:"unfilterable-float",viewDimension:"3d"} }
      ,{ binding: 27, visibility: GPUShaderStage.COMPUTE, buffer:{type:"uniform"} }
      ,{ binding: 28, visibility: GPUShaderStage.COMPUTE, texture:{sampleType:"unfilterable-float",viewDimension:"3d"} }
      ,{ binding: 29, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } }
      // The brick presentation's word, directory and phi pool (its store takes 23): ten storage buffers, the limit.
      ,{ binding: 30, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } }
      ,{ binding: 31, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } }
      ,{ binding: 32, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } }
    ] });
    const sampleOutputLayout = this.device.createBindGroupLayout({ entries: [
      {binding:0,visibility:GPUShaderStage.COMPUTE,storageTexture:{access:"write-only",format:"rgba32float",viewDimension:"3d"}}
    ] });
    this.sampleOrigin = this.device.createBuffer({ label:"Contour cache origin", size:16, usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST });
    this.bulkPrepareLayout = this.device.createBindGroupLayout({ label: "Water BULK16 window prepare bindings", entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } }
    ] });
    this.prepareLayout = this.device.createBindGroupLayout({ label: "Water extraction prepare bindings", entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } }
    ] });
    this.surfaceLayout = this.device.createBindGroupLayout({ label: "Water surface bindings", entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
      { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
      { binding: 3, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } }
    ] });
    this.surfaceClipNone = this.device.createBuffer({ label: "Water surface clip mask (none)", size: 16, usage: GPUBufferUsage.STORAGE });
    this.surfaceClipBuffer = this.device.createBuffer({ label: "Water surface clip", size: SURFACE_CLIP_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.surfaceNoClipBuffer = this.device.createBuffer({ label: "Water surface no clip", size: SURFACE_CLIP_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.surfacePeelLayout = this.device.createBindGroupLayout({ label: "Water rear-interface peel binding", entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "unfilterable-float" } }
    ] });
    // Binding 14 is the caustic map the projection pass writes and this pass
    // finally reads — the consumer whose absence made the whole caustic path a
    // no-op. 15 and 16 are the scene's own optics and caustic receiver; 17 is
    // the mixed topology whose detail table addresses a packed liquid field.
    this.fallbackRigidSurfaceCuts ??= new RigidCutRenderAtlas(this.device);
    this.fallbackAeration ??= this.device.createTexture({ label: "Water aeration fallback (none)", size: [1, 1], format: "rgba16float", usage: GPUTextureUsage.TEXTURE_BINDING });
    this.compositeLayout = this.device.createBindGroupLayout({ label: "Water composite bindings", entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
      ...[1,3,5,11,13,14].map((binding) => ({ binding, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" as const } })),
      ...[21,22].map(binding=>({binding,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:"float" as const,viewDimension:"2d-array" as const}})),
      ...[2,4,10,12].map((binding) => ({ binding, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "unfilterable-float" as const } })),
      { binding: 6, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
      { binding: 7, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
      { binding: 9, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "unfilterable-float" } },
      { binding: 8, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "unfilterable-float", viewDimension: "3d" } },
      { binding: 15, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
      { binding: 16, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "unfilterable-float" } },
      { binding: 17, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
      ...[18,19].map((binding) => ({ binding, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "unfilterable-float" as const, viewDimension: "3d" as const } })),
      { binding: 20, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
      // The brick presentation's word, store, directory and phi pool, in place of the vertex texture at 8.
      { binding: 24, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
      ...[25,26,27].map((binding) => ({ binding, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" as const } })),
      // Whitewater optical depth (water-aeration.ts); a cleared 1x1 texture while there is none.
      { binding: 28, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } }
    ] });
    // Binding 3 is the caustic receiver the optics library declares and this
    // pass never reads. It stays in the layout because the library is included
    // whole: the alternative is a second copy of it that differs only by what
    // it leaves out.
    this.rigidSceneLayout = this.device.createBindGroupLayout({ label: "Fluid-only rigid body bindings", entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "unfilterable-float" } },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "unfilterable-float" } }
    ] });
    this.causticLayout = this.device.createBindGroupLayout({ label: "Water caustic projection bindings", entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: "uniform" } },
      { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: "uniform" } },
      { binding: 3, visibility: GPUShaderStage.VERTEX, texture: { sampleType: "unfilterable-float" } }
    ] });
    const extractionPipelineLayout = this.device.createPipelineLayout({ bindGroupLayouts: [this.extractLayout] });
    this.polygoniseDispatchBuffer = this.device.createBuffer({ label: "Water polygonise dispatch arguments", size: 48, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT });
    this.bulkWindowsDispatchBuffer = this.device.createBuffer({ label: "Water BULK16 window dispatch arguments", size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT });
    const surfacePipelineLayout = this.device.createPipelineLayout({ bindGroupLayouts: [this.surfaceLayout, this.surfacePeelLayout] });
    const causticPipelineLayout = this.device.createPipelineLayout({ bindGroupLayouts: [this.causticLayout] });
    const surfaceDescriptor = (label: string, cullMode: GPUCullMode, coverageExpansionPixels = 0, peel = false): GPURenderPipelineDescriptor => ({
      label, layout: surfacePipelineLayout, vertex: { module: surface, entryPoint: "surfaceVertex", constants: { interfaceCoverageExpansionPixels: coverageExpansionPixels } },
      fragment: { module: surface, entryPoint: "surfaceFragment", constants: { peelBehindFirstExit: peel ? 1 : 0, encodeBackContact: cullMode === WATER_INTERFACE_CULL_MODES.back ? 1 : 0 }, targets: [{ format: "rgba32float" }, { format: "rgba16float" }] },
      primitive: { topology: "triangle-list", frontFace: "ccw", cullMode },
      depthStencil: { format: WATER_INTERFACE_DEPTH.format, depthWriteEnabled: true, depthCompare: WATER_INTERFACE_DEPTH.compare }
    });
    this.reflectionLayout=this.device.createBindGroupLayout({label:"Water reflection inputs",entries:[
      {binding:0,visibility:GPUShaderStage.FRAGMENT,buffer:{type:"uniform"}},
      ...[1,3,11].map(binding=>({binding,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:"float" as const}})),
      ...[2,10].map(binding=>({binding,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:"unfilterable-float" as const}})),
      {binding:6,visibility:GPUShaderStage.FRAGMENT,sampler:{type:"filtering"}},
      {binding:23,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:"unfilterable-float"}},
      {binding:15,visibility:GPUShaderStage.FRAGMENT,buffer:{type:"uniform"}},
    ]});
    const reflectionPipelineLayout=this.device.createPipelineLayout({bindGroupLayouts:[this.reflectionLayout]});
    this.transmissionRequestLayout=this.device.createBindGroupLayout({label:"Water transmission request inputs",entries:[
      {binding:0,visibility:GPUShaderStage.FRAGMENT,buffer:{type:"uniform"}},
      ...[1,3,5,11,13].map(binding=>({binding,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:"float" as const}})),
      ...[2,4,10,12].map(binding=>({binding,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:"unfilterable-float" as const}})),
      {binding:6,visibility:GPUShaderStage.FRAGMENT,sampler:{type:"filtering"}},
      {binding:15,visibility:GPUShaderStage.FRAGMENT,buffer:{type:"uniform"}},
    ]});
    const transmissionRequestPipelineLayout=this.device.createPipelineLayout({bindGroupLayouts:[this.transmissionRequestLayout]});
    const compositePipelineLayout=this.device.createPipelineLayout({ bindGroupLayouts: [this.compositeLayout] });
    const compositeDescriptor:GPURenderPipelineDescriptor={ label:"Composite layered water optics", layout: compositePipelineLayout, vertex: { module: composite, entryPoint: "vertexMain" }, fragment: { module: composite, entryPoint: "fragmentMain", targets: [{ format: this.targetFormat }] }, primitive: { topology: "triangle-list" } };

    this.lensCompositeDescriptor=compositeDescriptor;

    type CompileJob = { readonly label: string; readonly run: () => Promise<void> };
    const jobs: CompileJob[] = [];
    const compute = (label:string, descriptor:GPUComputePipelineDescriptor,
      accept:(pipeline:GPUComputePipeline)=>void) => jobs.push({ label, run: async () => {
        accept(await this.device.createComputePipelineAsync(descriptor));
      } });
    const render = (label:string, descriptor:GPURenderPipelineDescriptor,
      accept:(pipeline:GPURenderPipeline)=>void) => jobs.push({ label, run: async () => {
        accept(await this.device.createRenderPipelineAsync(descriptor));
      } });

    const sampleBlendModule = await checkedModule(this.device, "Water sample interpolation", `
      @group(0) @binding(0) var previous:texture_3d<f32>;
      @group(0) @binding(1) var current:texture_3d<f32>;
      @group(0) @binding(2) var display:texture_storage_3d<rgba32float,write>;
      @group(0) @binding(3) var<uniform> fraction: f32;
      @compute @workgroup_size(4,4,4) fn main(@builtin(global_invocation_id) gid:vec3u) {
        if(any(gid>=textureDimensions(display))){return;}
        let p=vec3i(gid); let a=textureLoad(previous,p,0); let b=textureLoad(current,p,0);
        // A changing ownership tag is neither a wholly buried nor a full bulk
        // cell between the two solves. Its sampled liquid and clearance decide.
        let value=mix(a,b,fraction);
        textureStore(display,p,vec4f(value.xy,select(0.,b.z,a.z==b.z),value.w));
      }`);
    compute("Preparing water interpolation", {label:"Interpolate committed fluid fields",layout:"auto",
      compute:{module:sampleBlendModule,entryPoint:"main"}}, pipeline => { this.sampleBlendPipeline=pipeline; });
    compute("Preparing shared contour samples", { label:"Cache live contour samples",
      layout:this.device.createPipelineLayout({bindGroupLayouts:[this.extractLayout,sampleOutputLayout]}),
      compute:{module:extract,entryPoint:"bakeContourSamples"} }, pipeline => { this.samplePipeline=pipeline; });
    compute("Preparing static contour distances", { label: "Static contour distances", layout: "auto",
      compute: { module: extract, entryPoint: "bakeContourStaticGrid" } }, pipeline => { this.contourStaticPipeline = pipeline; });
    compute("Classifying liquid surface cubes",{ label: "Classify liquid surface cubes", layout: extractionPipelineLayout, compute: { module: extract, entryPoint: "extractSharedMain" } },pipeline=>{this.extractPipeline=pipeline;});
    compute("Classifying listed liquid surface blocks",{ label: "Classify listed liquid surface blocks", layout: extractionPipelineLayout, compute: { module: extract, entryPoint: "extractBlocksMain", ...this.reachReadConstants() } },pipeline=>{this.extractBlocksPipeline=pipeline;});
    compute("Listing liquid surface windows",{ label: "List liquid surface windows", layout: extractionPipelineLayout, compute: { module: extract, entryPoint: "collectWindowsMain" } },pipeline=>{this.collectWindowsPipeline=pipeline;});
    compute("Listing BULK16 surface windows",{ label: "List BULK16 surface windows", layout: extractionPipelineLayout, compute: { module: extract, entryPoint: "collectBulkWindowsMain" } },pipeline=>{this.collectBulkWindowsPipeline=pipeline;});
    compute("Preparing BULK16 window dispatch",{ label: "Prepare BULK16 window dispatch", layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.bulkPrepareLayout] }), compute: { module: bulkPrepare, entryPoint: "prepareBulkWindowsMain" } },pipeline=>{this.bulkPreparePipeline=pipeline;});
    compute("Classifying liquid surface windows",{ label: "Classify listed liquid surface windows", layout: extractionPipelineLayout, compute: { module: extract, entryPoint: "extractWindowsMain" } },pipeline=>{this.extractWindowsPipeline=pipeline;});
    compute("Ordering the surface worklist",{ label: "Order the liquid surface worklist", layout: extractionPipelineLayout, compute: { module: extract, entryPoint: "orderSurfaceWorklistMain" } },pipeline=>{this.orderWorklistPipeline=pipeline;});
    this.extractionModule = extract; this.extractionPipelineLayout = extractionPipelineLayout;
    compute("Building water surface mesh",{ label: "Polygonise surface cubes", layout: extractionPipelineLayout, compute: { module: extract, entryPoint: "polygoniseMain", ...this.reachReadConstants() } },pipeline=>{this.polygonisePipeline=pipeline;});
    compute("Classifying coarse surface blocks",{ label: "Classify coarse surface blocks (surface LOD)", layout: extractionPipelineLayout, compute: { module: extract, entryPoint: "extractCoarseMain", ...this.reachReadConstants() } },pipeline=>{this.coarsePipeline=pipeline;});
    compute("Classifying wall surface blocks",{ label: "Classify wall surface blocks (surface LOD caps)", layout: extractionPipelineLayout, compute: { module: extract, entryPoint: "extractCapMain", ...this.reachReadConstants() } },pipeline=>{this.capPipeline=pipeline;});
    compute("Building water surface transitions",{ label: "Polygonise surface LOD transitions", layout: extractionPipelineLayout, compute: { module: extract, entryPoint: "polygoniseTransitionMain", ...this.reachReadConstants() } },pipeline=>{this.transitionPipeline=pipeline;});
    compute("Building water surface wall caps",{ label: "Polygonise surface LOD wall caps", layout: extractionPipelineLayout, compute: { module: extract, entryPoint: "polygoniseCapMain", ...this.reachReadConstants() } },pipeline=>{this.capEmitPipeline=pipeline;});
    compute("Building water surface coarse cubes",{ label: "Polygonise surface LOD coarse cubes", layout: extractionPipelineLayout, compute: { module: extract, entryPoint: "polygoniseCoarseMain", ...this.reachReadConstants() } },pipeline=>{this.coarseCubePipeline=pipeline;});
    compute("Preparing surface dispatch",{ label: "Prepare polygonise dispatch", layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.prepareLayout] }), compute: { module: prepare, entryPoint: "prepareMain" } },pipeline=>{this.preparePipeline=pipeline;});
    render("Rendering front water interfaces",surfaceDescriptor("Raster water front interfaces", WATER_INTERFACE_CULL_MODES.front),pipeline=>{this.surfaceFrontPipeline=pipeline;});
    render("Rendering back water interfaces",surfaceDescriptor("Raster water back interfaces", WATER_INTERFACE_CULL_MODES.back),pipeline=>{this.surfaceBackPipeline=pipeline;});
    render("Peeling rear front water interfaces",surfaceDescriptor("Raster water rear front interfaces", WATER_INTERFACE_CULL_MODES.front,0,true),pipeline=>{this.surfaceRearFrontPipeline=pipeline;});
    render("Peeling rear back water interfaces",surfaceDescriptor("Raster water rear back interfaces", WATER_INTERFACE_CULL_MODES.back,0,true),pipeline=>{this.surfaceRearBackPipeline=pipeline;});
    render("Rendering water surface wireframe",{
      label:"Raster water surface wireframe",layout:surfacePipelineLayout,
      vertex:{module:wireframe,entryPoint:"wireVertex"},
      fragment:{module:wireframe,entryPoint:"wireFragment",targets:[{format:this.targetFormat,blend:{color:{srcFactor:"src-alpha",dstFactor:"one-minus-src-alpha"},alpha:{srcFactor:"one",dstFactor:"one-minus-src-alpha"}}}]},
      primitive:{topology:"triangle-list",frontFace:"ccw",cullMode:"back"},
      depthStencil:{format:WATER_INTERFACE_DEPTH.format,depthWriteEnabled:false,depthCompare:"equal"},
    },pipeline=>{this.surfaceWireframePipeline=pipeline;});
    render("Projecting water caustics",{
      label: "Project refracted caustics", layout: causticPipelineLayout, vertex: { module: caustic, entryPoint: "causticVertex" },
      fragment: { module: caustic, entryPoint: "causticFragment", targets: [{ format: "rgba16float", blend: { color: { srcFactor: "one", dstFactor: "one" }, alpha: { srcFactor: "one", dstFactor: "one" } } }] },
      primitive: { topology: "triangle-list", cullMode: "none" }
    },pipeline=>{this.causticPipeline=pipeline;});
    compute("Bounding water reflection depth", {label:"Bound water reflection depth",layout:"auto",compute:{module:reflectionBounds,entryPoint:"main"}}, pipeline=>{this.reflectionBoundsPipeline=pipeline;});
    render("Tracing water reflections", {label:"Trace layered water reflections",layout:reflectionPipelineLayout,
      vertex:{module:composite,entryPoint:"vertexMain"},fragment:{module:composite,entryPoint:"reflectionMain",targets:[{format:"rgba16float"},{format:"rgba16float"}]},primitive:{topology:"triangle-list"}}, pipeline=>{this.reflectionPipeline=pipeline;});
    // The fullscreen triangle has reversed-Z depth zero. Complementary tests
    // send only covered water pixels through the register-heavy optical shader.
    render("Compositing water optics", { ...compositeDescriptor,
      depthStencil: { format: WATER_INTERFACE_DEPTH.format, depthWriteEnabled: false, depthCompare: "less" },
    }, pipeline => { this.compositePipeline = pipeline; });
    render("Grading dry pixels", { ...compositeDescriptor, label: "Dry scene display grade",
      fragment: { module: composite, entryPoint: "dryCompositeMain", targets: [{ format: this.targetFormat }] },
      depthStencil: { format: WATER_INTERFACE_DEPTH.format, depthWriteEnabled: false, depthCompare: "equal" },
    }, pipeline => { this.dryCompositePipeline = pipeline; });
    render("Requesting offscreen water transmission",{label:"Water transmission requests",layout:transmissionRequestPipelineLayout,
      vertex:{module:composite,entryPoint:"vertexMain"},fragment:{module:composite,entryPoint:"transmissionRequestMain",targets:[{format:"rgba16float"},{format:"rgba16float"}]},primitive:{topology:"triangle-list"}},pipeline=>{this.transmissionRequestPipeline=pipeline;});
    render("Verifying liquid transmission intervals",{label:"Water transmission liquid verification",layout:compositePipelineLayout,
      vertex:{module:composite,entryPoint:"vertexMain"},fragment:{module:composite,entryPoint:"transmissionVerifyMain",targets:[{format:"rgba16float"},{format:"rgba16float"}]},primitive:{topology:"triangle-list"}},pipeline=>{this.transmissionVerifyPipeline=pipeline;});
    render("Compositing sky-only water reflections", {
      ...compositeDescriptor, label: "Composite water optics with environment reflections",
      fragment: { module: composite, entryPoint: "fragmentMain", constants: { screenSpaceReflections: 0 }, targets: [{ format: this.targetFormat }] },
    }, pipeline => { this.environmentCompositePipeline = pipeline; });
    render("Compositing wireframe background",{
      ...compositeDescriptor,label:"Composite water wireframe background",
      fragment:{module:composite,entryPoint:"fragmentMain",constants:{wireframeOnly:1},targets:[{format:this.targetFormat}]},
    },pipeline=>{this.wireframeCompositePipeline=pipeline;});
    render("Compositing simple translucent water",{
      ...compositeDescriptor,label:"Composite simple translucent water",
      fragment:{module:composite,entryPoint:"fragmentMain",constants:{simpleSurface:1},targets:[{format:this.targetFormat}]},
    },pipeline=>{this.simpleCompositePipeline=pipeline;});
    render("Drawing rigid bodies",{
      label: "Fluid-only rigid bodies", layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.rigidSceneLayout] }),
      vertex: { module: rigidScene, entryPoint: "vertexMain" },
      fragment: { module: rigidScene, entryPoint: "fragmentMain", targets: [{ format: "rgba16float" }] },
      primitive: { topology: "triangle-list" }
    },pipeline=>{this.rigidScenePipeline=pipeline;});
    let completed=0;let next=0;const total=jobs.length;
    const compileWorker=async()=>{for(;;){const index=next;next+=1;const job=jobs[index];if(!job)return;
      onProgress(job.label,completed,total);await job.run();completed+=1;onProgress(job.label,completed,total);}};
    await Promise.all(Array.from({ length: Math.min(3, total) }, () => compileWorker()));
    this.sampler = this.device.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge" });
    this.fallbackSparseControl = this.device.createBuffer({ label: "Water disabled storage binding", size: WATER_DISABLED_STORAGE_BYTES, usage: GPUBufferUsage.STORAGE });
    this.fallbackSolidTerrain=this.device.createTexture({label:"Water unread solid terrain",size:[1,1],format:"r32float",usage:GPUTextureUsage.TEXTURE_BINDING});
    this.fallbackSolidUniform=this.device.createBuffer({label:"Water disabled solid uniforms",size:Math.max(GPU_RIGID_BODY_CAPACITY*128,UNIFORM_OPEN_WORLD_TERRAIN_PARAMS_BYTES),usage:GPUBufferUsage.UNIFORM});
    this.fallbackField = this.device.createTexture({ label: "Water unread field binding", size: [1, 1, 1], dimension: "3d", format: "r32float", usage: GPUTextureUsage.TEXTURE_BINDING });
    this.brickFieldBuffer = this.device.createBuffer({ label: "Water brick vertex field word", size: BRICK_FIELD_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.waterSceneOpticsBuffer = this.device.createBuffer({ label: "Water scene optics and caustic receiver", size: WATER_SCENE_OPTICS_BYTES + SKY_CAPTURE_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(this.waterSceneOpticsBuffer, WATER_SCENE_OPTICS_BYTES, skyCaptureWords());
    // Allocated unconditionally: the composite declares the receiver whether or
    // not the scene has ground, and a bind group with a missing entry is not a
    // bind group. A container-less scene leaves it zeroed and the uniform's
    // receiver size at zero, which is what `waterReceiverPresent` reads.
    this.causticReceiver = this.device.createTexture({
      label: "Caustic receiver heights", size: [CAUSTIC_MAP_RESOLUTION, CAUSTIC_MAP_RESOLUTION], format: "r32float",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.waterSceneOpticsDirty = true;
    this.receiverKey = "";
    this.flushSceneOptics();
    this.rebuildBindGroups();
  }

  /** source: the solver's nodal level set, when it publishes one. */
  setVolume(texture: GPUTexture, source?: DenseLevelSetVolumeConsumerSource) {
    const volumeChanged = this.volume !== texture;
    if (!this.adoptLevelSetSource(source) && !volumeChanged) return;
    this.volume = texture;
    this.invalidateExtraction(volumeChanged ? "volume binding changed" : "normal phi binding changed"); this.rebuildBindGroups();
  }

  /** Follows the solver's source every frame: its object changes identity
   * when a field it names is re-created or the detail field appears or goes
   * (the solver's h-tile capacity leaving or reaching zero). */
  setDenseLevelSetVolumeSource(source: DenseLevelSetVolumeConsumerSource | undefined) {
    if (!this.adoptLevelSetSource(source)) return;
    this.invalidateExtraction("level-set source changed"); this.rebuildBindGroups();
  }

  /** The mixed presentation (ownership and 4h base) binds the detail field
   * only while the solver names one; any other nodal source binds its
   * vertex field raw, or (brickPhi) the brick presentation's sparse store
   * read through brickPhiAt wherever that field's texels were. */
  private adoptLevelSetSource(source: DenseLevelSetVolumeConsumerSource | undefined): boolean {
    if (source === this.levelSetSource) return false;
    waterVertexField(source);
    const contourChanged = this.levelSetSource?.contourVertexPhi !== source?.contourVertexPhi || this.levelSetSource?.solidBoundary !== source?.solidBoundary
      || this.levelSetSource?.staticContourGeometry !== source?.staticContourGeometry || this.levelSetSource?.surfaceBlocks !== source?.surfaceBlocks
      || !sameBrickVertexField(this.levelSetSource?.brickPhi, source?.brickPhi);
    this.levelSetSource = source; this.claimSurfaceLod();
    const mixed = source?.mixedOwnership && source.coarseVertexPhi ? source : undefined;
    const detail = mixed ? mixed.detailVertexPhi : source?.vertexPhi, ownership = mixed?.mixedOwnership, coarse = mixed?.coarseVertexPhi;
    const blocks = mixed?.mixedBlocks ?? 0;
    if (mixed && (!(blocks > 2) || !mixed.mixedFrame)) throw new Error("Water surface: a mixed level-set source names no page pool blocks (mixedBlocks)");
    if (!contourChanged && this.denseNormalPhi === detail && this.mixedOwnership === ownership && this.coarseVertexPhi === coarse && this.mixedBlocks === blocks && this.mixedFrame === mixed?.mixedFrame && this.mixedBulk === mixed?.mixedBulkPages) return false;
    this.denseNormalPhi = detail; this.mixedOwnership = ownership; this.coarseVertexPhi = coarse; this.mixedBlocks = blocks; this.mixedFrame = mixed?.mixedFrame; this.mixedBulk = mixed?.mixedBulkPages;
    return true;
  }

  setFluidDomain(domain: FluidDomain | undefined) {
    const previous = this.fluidDomain;
    if (previous && domain
      && previous.origin_m.every((value, axis) => value === domain.origin_m[axis])
      && previous.cellSize_m.every((value, axis) => value === domain.cellSize_m[axis])
      && previous.dimensions.every((value, axis) => value === domain.dimensions[axis])) return;
    if (!previous && !domain) return;
    this.fluidDomain = domain;
    this.invalidateExtraction("domain changed");
  }

  /**
   * Forget the retained water mesh after a live field edit.
   *
   * Solver steps carry their own monotonically increasing revision into
   * `encode`. Editor injections do not: they update the same GPU buffers
   * between steps, so a paused renderer would otherwise keep drawing the mesh
   * extracted before the edit. Invalidating here makes the next presentation
   * extract exactly once from the newly published field.
   */
  invalidateSurface() { this.invalidateExtraction("field edit"); }

  /** The retained mesh and the caustics lit from it no longer describe the field: extract on the next presentation. */
  private invalidateExtraction(reason: string) {
    this.extractedRevision = -1; this.surfaceExtractionReason = reason;
    this.lastExtractionAt_ms = -Infinity; this.causticsValid = false;
  }

  /** The dense classifier in use: the window scan whenever the mixed
   * presentation is bound (its window test needs the 4h base), the full
   * scan over the source's listed blocks where a nodal source lists them
   * (DenseLevelSetVolumeConsumerSource.surfaceBlocks), the full lattice scan
   * for every other dense source. */
  private get surfaceClassify(): WaterSurfaceClassify {
    return this.surfaceClassifyForQA ?? (this.mixedOwnership && this.coarseVertexPhi ? "windows" : this.surfaceBlocks ? "blocks" : "full");
  }
  /** The source's block list, where it is the nodal field contoured. */
  private get surfaceBlocks(): GPUBuffer | undefined {
    return this.levelSetSource?.contourVertexPhi ? this.levelSetSource.surfaceBlocks : undefined;
  }
  private surfaceClassifyForQA?: WaterSurfaceClassify;
  /** QA: force a dense classifier (the lanes and the benchmark compare them). */
  setSurfaceClassifyForQA(classify?: WaterSurfaceClassify) { this.surfaceClassifyForQA = classify; this.invalidateSurface(); }

  /** full: one workgroup per 4^3 cube bases of the (n+1)^3 lattice.
   * blocks: those workgroups over the source's listed 8^3 blocks alone,
   * indirect on the source's own dispatch words (surfaceBlocks).
   * windows: eight workgroups for each block of the page pool that can hold
   * a page, one lane per window of its page, list the windows (the caller
   * has zeroed the list's count word), a fixed launch shares the list out, a
   * workgroup a window at a time, then one workgroup puts the mixed cubes
   * last in the worklist. */
  /** The surface LOD's transition cubes (polygoniseTransitionMain), after polygonise: a brick source's block scan. */
  private dispatchTransitions(pass: GPUComputePassEncoder, classify: WaterSurfaceClassify) {
    if (classify !== "blocks" || !this.levelSetSource?.brickPhi || !this.surfaceLod) return;
    if (!this.transitionPipeline || !this.capEmitPipeline || !this.coarseCubePipeline) throw new Error("Water surface: the surface LOD's transition, wall cap and coarse cube pipelines are not ready");
    pass.setPipeline(this.transitionPipeline); pass.dispatchWorkgroupsIndirect(this.polygoniseDispatchBuffer!, 12);
    pass.setPipeline(this.capEmitPipeline); pass.dispatchWorkgroupsIndirect(this.polygoniseDispatchBuffer!, 36);
    pass.setPipeline(this.coarseCubePipeline); pass.dispatchWorkgroupsIndirect(this.polygoniseDispatchBuffer!, 24);
  }

  private dispatchDenseClassify(pass: GPUComputePassEncoder, nx: number, ny: number, nz: number, classify: WaterSurfaceClassify, countOnly: boolean, classifier?: GPUComputePipeline, collector?: GPUComputePipeline) {
    const pipeline = classifier ?? (countOnly ? this.countOnlyPipeline(classify)
      : classify === "windows" ? this.extractWindowsPipeline! : classify === "blocks" ? this.extractBlocksPipeline! : this.extractPipeline!);
    if (classify === "blocks") {
      const blocks = this.surfaceBlocks;
      if (!blocks) throw new Error("Water surface: the block scan needs a nodal source that lists its surface blocks (surfaceBlocks)");
      // The blocks describe the nodal field the full scan reads (its n + 1 vertices an axis), or none.
      const source = this.levelSetSource!, v = source.brickPhi ? source.brickPhi.cells.map(n => n + 1) : [source.vertexPhi!.width, source.vertexPhi!.height, source.vertexPhi!.depthOrArrayLayers];
      if (v[0] !== nx + 1 || v[1] !== ny + 1 || v[2] !== nz + 1) throw new Error(`Water surface: the listed blocks' vertex field is ${v.join("x")}, not the contour's ${nx + 1}x${ny + 1}x${nz + 1}`);
      pass.setPipeline(pipeline); pass.dispatchWorkgroupsIndirect(blocks, 0);
      // The surface LOD's coarse blocks (extractCoarseMain) and wall octants (extractCapMain), their own lists and
      // dispatches after the keys.
      if (source.brickPhi && this.surfaceLod && !countOnly && !classifier) {
        const keys = surfaceBlockCapacity(blocks.size / 4);
        if (!Number.isInteger(keys)) throw new Error(`Water surface: the surface LOD reads a brick source's coarse and wall block lists (surfaceBlockWords), and its surface blocks hold ${blocks.size / 4} words`);
        if (!this.coarsePipeline || !this.capPipeline) throw new Error("Water surface: the surface LOD's coarse and wall block pipelines are not ready");
        // The wall blocks first: their slab cubes join the h cubes, which the coarse records follow (activeCubeCount).
        pass.setPipeline(this.capPipeline); pass.dispatchWorkgroupsIndirect(blocks, 4 * surfaceWallHeader(keys));
        pass.setPipeline(this.coarsePipeline); pass.dispatchWorkgroupsIndirect(blocks, 4 * surfaceCoarseHeader(keys));
      }
      return;
    }
    // The extraction reads a brick source inside presentReach's reach of its listed blocks (brickPhiWGSL reach).
    if (this.levelSetSource?.brickPhi) throw new Error(`Water surface: a brick source (brickPhi) is read inside its surface blocks' reach; the ${classify} scan reads past it`);
    if (classify !== "windows") { pass.setPipeline(pipeline); pass.dispatchWorkgroups(Math.ceil((nx + 1) / 4), Math.ceil((ny + 1) / 4), Math.ceil((nz + 1) / 4)); return; }
    if (!this.mixedOwnership || !this.coarseVertexPhi) throw new Error("Water surface: the window scan strides a page pool's blocks and needs the mixed presentation bound");
    pass.setPipeline(collector ?? this.collectWindowsPipeline!);
    pass.dispatchWorkgroups(8 * (this.mixedBlocks - 2));
    if (this.mixedBulk) {
      pass.setPipeline(this.bulkPreparePipeline!); pass.setBindGroup(0, this.bulkPrepareBindGroup!); pass.dispatchWorkgroups(1);
      pass.setPipeline(this.collectBulkWindowsPipeline!); pass.setBindGroup(0, this.extractBindGroup!); pass.dispatchWorkgroupsIndirect(this.bulkWindowsDispatchBuffer!, 0);
    }
    pass.setPipeline(pipeline); pass.dispatchWorkgroups(Math.min(EXTRACTION_WINDOW_WORKGROUPS, surfaceWindowCapacity(2048, 2048, 2048, this.mixedBlocks)));
    if (!countOnly) { pass.setPipeline(this.orderWorklistPipeline!); pass.dispatchWorkgroups(1); }
  }

  private countOnlyPipeline(classify: WaterSurfaceClassify): GPUComputePipeline {
    const pipeline = this.countOnlyPipelines.get(classify);
    if (!pipeline) throw new Error("Count-only extraction needs prepareSurfaceCountForQA()");
    return pipeline;
  }

  /** QA, before initialize: the surface LOD's classify and polygonise kernels count their reach reads that meet a C word
   * (readDenseSurfaceExtractionForQA's cReads; the reachReadQA override). */
  countReachReadsForQA(): void {
    if (this.extractionModule) throw new Error("Water surface: countReachReadsForQA comes before initialize");
    this.reachReadQA = true;
  }
  private reachReadConstants(): { constants?: Record<string, number> } { return this.reachReadQA ? { constants: { reachReadQA: 1 } } : {}; }

  /** QA: compile the count-only classifiers (the countOnly override). */
  async prepareSurfaceCountForQA(): Promise<void> {
    if (!this.extractionModule || !this.extractionPipelineLayout) throw new Error("Water extraction is not initialized");
    for (const classify of ["full", "windows", "blocks"] as const) {
      if (this.countOnlyPipelines.has(classify)) continue;
      this.countOnlyPipelines.set(classify, await this.device.createComputePipelineAsync({ label: `Count liquid surface vertices (${classify})`, layout: this.extractionPipelineLayout,
        compute: { module: this.extractionModule, entryPoint: WATER_SURFACE_CLASSIFY_ENTRY[classify], constants: { countOnly: 1 } } }));
    }
  }

  /** QA: the dense extraction chain alone, with no raster pass and no
   * presentation state (lanes and benchmarks; the renderer uses encode).
   * countOnly: the classifier adds every surface cube's vertex count to the
   * draw count and builds no worklist or mesh (uncapped, so exact).
   * Otherwise classify, prepare and polygonise run as encode runs them.
   * The caller owns the uniform (container and gridInfo) and the source.
   * classifier, polygoniser: a benchmark's own classify (the full-lattice
   * scan, or the listed-window scan after the production window list) and
   * polygonise pipelines on denseExtractionLayoutForQA, dispatched as the
   * production ones are. options.collector compares collection implementations
   * on a frozen source. options.timestampQuerySet supplies four timestamp slots:
   * classify/prepare begin/end, then polygonise begin/end (unless countOnly). */
  encodeDenseSurfaceExtractionForQA(encoder: GPUCommandEncoder, nx: number, ny: number, nz: number, classify: WaterSurfaceClassify, countOnly = false, classifier?: GPUComputePipeline, polygoniser?: GPUComputePipeline, options?: { collector?: GPUComputePipeline; timestampQuerySet?: GPUQuerySet; sampleTimestamps?: GPUComputePassTimestampWrites; revision?: number }): void {
    // A count-only or QA scan reads every listed block at h: a presentation skipping coarse-only bricks would read
    // them as NaN. Such a pipeline claims h first (setSurfaceLod(false), before the presented copy).
    if ((countOnly || classifier) && this.lodClaimed) throw new Error("Water surface: a count-only or QA classify reads every listed block at h, and this pipeline claims the surface LOD on its brick source (setSurfaceLod(false) first)");
    this.ensureGeometry(nx, ny, nz);
    this.prepareStaticContour(encoder);
    if (!this.extractBindGroup || !this.prepareBindGroup || !this.indirectBuffer || !this.surfaceWindows || !this.preparePipeline || !this.polygonisePipeline || !this.extractPipeline || !this.collectWindowsPipeline || !this.extractWindowsPipeline || !this.orderWorklistPipeline || !this.polygoniseDispatchBuffer)
      throw new Error("Water extraction is not initialized");
    this.sampleContour(encoder, options?.sampleTimestamps,options?.revision);
    const indirectReset = this.indirectResetTemplate ??= this.createIndirectResetTemplate();
    encoder.copyBufferToBuffer(indirectReset, 32, this.indirectBuffer, 0, 44);
    encoder.copyBufferToBuffer(indirectReset, 32, this.surfaceWindows, 0, 4);
    this.clearWallPatchMarks(encoder, nx, ny, nz);
    let pass = encoder.beginComputePass({ label: `Extract water isosurface (${classify}${countOnly ? ", count" : ""})`, timestampWrites: options?.timestampQuerySet ? { querySet: options.timestampQuerySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } : undefined });
    pass.setBindGroup(0, this.extractBindGroup);
    this.dispatchDenseClassify(pass, nx, ny, nz, classify, countOnly, classifier, options?.collector);
    if (!countOnly) {
      pass.setPipeline(this.preparePipeline); pass.setBindGroup(0, this.prepareBindGroup); pass.dispatchWorkgroups(1);
      pass.end();
      pass = encoder.beginComputePass({ label: "Polygonise water isosurface", timestampWrites: options?.timestampQuerySet ? { querySet: options.timestampQuerySet, beginningOfPassWriteIndex: 2, endOfPassWriteIndex: 3 } : undefined });
      pass.setPipeline(polygoniser ?? this.polygonisePipeline); pass.setBindGroup(0, this.extractBindGroup); pass.dispatchWorkgroupsIndirect(this.polygoniseDispatchBuffer, 0);
      this.dispatchTransitions(pass, classify);
    }
    pass.end();
    this.invalidateExtraction("QA extraction replaced the mesh");
  }

  /** QA: the extraction pipeline layout, for a benchmark's own classifier. */
  get denseExtractionLayoutForQA(): GPUPipelineLayout {
    if (!this.extractionPipelineLayout) throw new Error("Water extraction is not initialized");
    return this.extractionPipelineLayout;
  }

  /** QA: the last extraction's counters, worklist and mesh, read back. */
  /** cReads: the extraction's reads of a brick source that met a C word inside the reach (NaN; zero in a valid frame),
   * counted after countReachReadsForQA. tail: the surface LOD's tail records' headers (transitions and wall caps, two
   * words each, last first). */
  async readDenseSurfaceExtractionForQA(): Promise<{ vertexCount: number; activeCubeCount: number; vertexAllocator: number; cReads: number; activeCubes: Uint32Array; vertices: Float32Array; tail: Uint32Array }> {
    if (!this.indirectBuffer || !this.activeCubeBuffer || !this.vertexBuffer) throw new Error("Water extraction is not initialized");
    const read = async (source: GPUBuffer, bytes: number, offset = 0) => {
      const staging = this.device.createBuffer({ size: Math.max(4, bytes), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      try {
        if (bytes > 0) { const encoder = this.device.createCommandEncoder(); encoder.copyBufferToBuffer(source, offset, staging, 0, bytes); this.device.queue.submit([encoder.finish()]); }
        await staging.mapAsync(GPUMapMode.READ); return staging.getMappedRange().slice(0, bytes);
      } finally { if (staging.mapState === "mapped") staging.unmap(); staging.destroy(); }
    };
    const header = new Uint32Array(await read(this.indirectBuffer, 40));
    const vertexCount = header[0]!, activeCubeCount = header[4]!, vertexAllocator = header[5]!, cReads = header[9]!;
    const cubes = Math.min(activeCubeCount, this.activeCubeBuffer.size / 8), vertices = Math.min(vertexCount, this.vertexBuffer.size / 32);
    // The worklist's tail (mixedCubeCount records of LOD_RECORD entries from its end): each record's header.
    const capacity = this.activeCubeBuffer.size / 8, tailCount = Math.min(header[8]!, Math.floor((capacity - cubes) / 5));
    const records = new Uint32Array(await read(this.activeCubeBuffer, 40 * tailCount, 8 * (capacity - 5 * tailCount))), tail = new Uint32Array(2 * tailCount);
    for (let r = 0; r < tailCount; r++) tail.set(records.subarray(10 * r, 10 * r + 2), 2 * (tailCount - 1 - r));
    return { vertexCount, activeCubeCount, vertexAllocator, cReads, activeCubes: new Uint32Array(await read(this.activeCubeBuffer, 8 * cubes)), vertices: new Float32Array(await read(this.vertexBuffer, 32 * vertices)), tail };
  }

  diagnosticCaptureTexture(stageKey: string) {
    const texture = stageKey === "world-refractions" ? this.frontWorldReflections
      : stageKey === "world-reflections" ? this.frontWorldReflections
      : stageKey === "reflections" ? this.frontReflections
      : stageKey === "rear-reflections" ? this.rearReflections
      : stageKey === "interfaces" ? this.frontNormal
      : stageKey === "interface-positions" ? this.frontPosition
        : stageKey === "back-interface-positions" ? this.backPosition
          : stageKey === "back-interfaces" ? this.backNormal
            : stageKey === "rear-interface-positions" ? this.rearFrontPosition
              : stageKey === "rear-interfaces" ? this.rearFrontNormal
                : stageKey === "rear-back-interface-positions" ? this.rearBackPosition
                  : stageKey === "rear-back-interfaces" ? this.rearBackNormal
      : this.sceneTexture;
    return texture ? { texture, dimensions: [texture.width, texture.height, 1] as [number, number, number], origin: [0,0,stageKey === "world-refractions" ? 1 : 0] as [number,number,number] } : undefined;
  }

  /** Latest bounded GPU readback proving what surface geometry is presented. */
  get surfaceRenderDiagnostics() { return this.lastSurfaceDiagnostics; }

  /**
   * The dry-scene HDR plane the compositor consumes: RGB is scene-linear
   * radiance and alpha is the linear depth water and spray sort against.
   * Exposed read-only so the render-stage overlay can present the lighting
   * result before compositing, without a copy.
   */
  get drySceneRadianceView(): GPUTextureView | undefined { return this.sceneTextureView; }

  /**
   * Full-rate surface receipts are a Dawn-session tool, not a UI mode.
   *
   * Opening the diagnostics or visual panel used to escalate this to every
   * frame, and a full-rate receipt is not a cheap one: `completeSurfaceDiagnostics`
   * awaits a QUEUE-WIDE `onSubmittedWorkDone` and then maps, so the browser's
   * render path became fully synchronous — per frame — for a panel that reads
   * the value at human rates. The 250 ms cadence now holds in the browser
   * regardless of which panel is open; `FLUID_WATER_DIAGNOSTICS=1` still buys
   * per-capture evidence where a harness genuinely needs it.
   */
  private surfaceDiagnosticsFullRateRequested() {
    return typeof process !== "undefined" && process.env?.FLUID_WATER_DIAGNOSTICS === "1";
  }

  private encodeSurfaceDiagnostics(encoder: GPUCommandEncoder, force = false): boolean {
    const indirect = this.indirectBuffer;
    if (!indirect || (this.surfaceDiagnosticReadback && !this.surfaceDiagnosticReadback.idle)) return false;
    const now_ms = performance.now();
    // The normal UI needs failure evidence, not a frame-rate-synchronous
    // telemetry stream. Match the solver's bounded 250 ms readback cadence;
    // explicit diagnostic/Dawn sessions retain per-capture evidence.
    if (!force && !this.surfaceDiagnosticsFullRateRequested()
      && now_ms - this.lastSurfaceDiagnosticEncodeAt_ms < 250) return false;
    this.lastSurfaceDiagnosticEncodeAt_ms = now_ms;
    (this.surfaceDiagnosticReadback ??= new StagedReadback(this.device, { label: "Water render diagnostics", size: 32 }))
      .encode(encoder, (encoder, staging) => encoder.copyBufferToBuffer(indirect, 0, staging, 0, 32));
    this.surfaceDiagnosticCapacity = (this.vertexBuffer?.size ?? 0) / 32;
    return true;
  }

  /** Called immediately after the frame submission that contains the copies. */
  completeSurfaceDiagnostics(submissionCompletion?: Promise<void>): Promise<WaterRenderDiagnostics | undefined> {
    if (this.surfaceDiagnosticCompletion) return this.surfaceDiagnosticCompletion;
    const readback = this.surfaceDiagnosticReadback;
    if (readback?.state !== "copied") return Promise.resolve(undefined);
    const completion = (submissionCompletion ?? this.device.queue.onSubmittedWorkDone()).then(() => readback.read(bytes => {
      const words = new Uint32Array(bytes);
      // The allocator counts every vertex polygonise asked for; past the
      // whole triangles the mesh holds, it dropped the rest.
      const capacity = this.surfaceDiagnosticCapacity;
      if (words[5]! > capacity - capacity % 3 && !this.meshOverflowVertices) { this.meshOverflowVertices = words[5]!; this.meshOverflowCapacity = capacity; }
      const surfaceGeometrySource = waterSurfaceGeometrySource(words[0]);
      this.lastSurfaceDiagnostics = {
        vertexCount: words[0], activeCubeCount: words[4], vertexAllocator: words[5],
        surfaceGeometrySource,
        sourceFrameCounts: { ...this.surfaceSourceFrameCounts },
      };
      console.info("Water render diagnostics", JSON.stringify(this.lastSurfaceDiagnostics));
      return this.lastSurfaceDiagnostics;
    })).catch(() => {
      // A submission that failed never filled the copy; the next capture takes a fresh one.
      readback.discard();
      return undefined;
    }).finally(() => {
      if (this.surfaceDiagnosticCompletion === completion) this.surfaceDiagnosticCompletion = undefined;
    });
    this.surfaceDiagnosticCompletion = completion;
    return completion;
  }

  /**
   * Word 0..7 is the compact-surface reset applied at byte 4; word 8..15 is
   * the dense reset applied at byte 0. Written once, copied every frame.
   *
   * Created on demand rather than only alongside the geometry allocation: a
   * reset template that can be missing would be a new way for `encode` to fail
   * closed, and `encode` failing closed is indistinguishable from a solver that
   * never published — it stalls the fenced t=0 raster handoff with no error.
   */
  private createIndirectResetTemplate(): GPUBuffer {
    const template = this.device.createBuffer({ label: "Water indirect header reset patterns", size: 76, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    // The dense pattern's ninth word is the mixed cube count, its tenth the reach's C reads, its eleventh the coarse
    // cube records.
    this.device.queue.writeBuffer(template, 0, new Uint32Array([
      1, 0, 0, 0, 0xffff_ffff, 0, 0, 0,
      0, 1, 0, 0, 0, 0, 0, 0xffff_ffff, 0, 0, 0,
    ]));
    return template;
  }

  /** The window list: one word per window the bound page pool's blocks can
   * list, after the count; one word, never written, where no pool is bound.
   * A brick source binds no pool: under the surface LOD its words hold the
   * wall patches' cap marks instead (lodCapPatch; surfaceWallPatchWords).
   * Sized when the bound pool or the grid changes, never while one is held.
   * Returns whether the buffer is a new one. */
  private ensureSurfaceWindows(nx: number, ny: number, nz: number): boolean {
    const marks = this.levelSetSource?.brickPhi && this.surfaceLod ? surfaceWallPatchWords(nx, ny, nz) : 0;
    const words = Math.max(1, marks, surfaceWindowCapacity(2048, 2048, 2048, this.mixedBlocks) + BULK16_WINDOWS_A_PAGE * (this.mixedBulk?.capacity ?? 0));
    if (this.surfaceWindows?.size === 4 * (1 + words)) return false;
    this.surfaceWindows?.destroy();
    this.surfaceWindows = this.device.createBuffer({ label: "Water surface window list", size: 4 * (1 + words), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    return true;
  }

  /** The surface LOD's wall patch marks (extractCapMain writes, polygoniseCapMain reads) start each extraction clear. */
  private clearWallPatchMarks(encoder: GPUCommandEncoder, nx: number, ny: number, nz: number) {
    if (!this.levelSetSource?.brickPhi || !this.surfaceLod || !this.surfaceWindows) return;
    const words = surfaceWallPatchWords(nx, ny, nz);
    if (this.surfaceWindows.size < 4 * (1 + words)) throw new Error(`Water surface: the wall patch marks need ${words} words past the window count, and the window list holds ${this.surfaceWindows.size / 4 - 1}`);
    encoder.clearBuffer(this.surfaceWindows, 4, 4 * words);
  }

  private prepareStaticContour(encoder: GPUCommandEncoder) {
    const geometry = this.levelSetSource?.staticContourGeometry;
    if (!this.contourSourceDirty && geometry === this.contourStaticSource) return;
    this.contourSourceDirty = false;
    this.contourStaticSource = geometry;
    const boundary = this.levelSetSource?.solidBoundary;
    const size = geometry?.dimensions;
    // Keep the direct sparse lookup for large or open worlds. This cache is
    // a bounded texture of static distances, independent of fluid resolution.
    const fits = size && size[0] > 1 && size.every(n => n <= this.device.limits.maxTextureDimension3D)
      && 4 * size[0] * size[1] * size[2] <= 64 * 1024 * 1024;
    if (!fits || !boundary || !this.contourStaticPipeline) {
      this.contourStaticGrid?.destroy();
      this.contourStaticGrid = undefined;
    } else {
      const grid = this.contourStaticGrid;
      if (!grid || grid.width !== size[0] || grid.height !== size[1] || grid.depthOrArrayLayers !== size[2]) {
        grid?.destroy();
        this.contourStaticGrid = this.device.createTexture({ label: "Static contour distances", size, dimension: "3d",
          format: "r32float", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING });
      }
      const bindings = this.device.createBindGroup({ layout: this.contourStaticPipeline.getBindGroupLayout(0), entries: [
        { binding: 14, resource: this.mixedOwnership! }, { binding: 18, resource: boundary.params },
        { binding: 19, resource: boundary.mask },
        { binding: 26, resource: this.contourStaticGrid!.createView() },
      ] });
      const pass = encoder.beginComputePass({ label: "Bake static contour distances after geometry change" });
      pass.setPipeline(this.contourStaticPipeline);
      pass.setBindGroup(0, bindings);
      pass.dispatchWorkgroups(Math.ceil(size[0] / 4), Math.ceil(size[1] / 4), Math.ceil(size[2] / 4));
      pass.end();
    }
    this.sampleHistory?.older.destroy(); this.sampleHistory?.previous.destroy(); this.sampleHistory?.current.destroy(); this.sampleHistory=undefined;
    this.sampleGrid?.destroy(); this.sampleGrid=undefined; this.sampleOutput=undefined;
    const region=geometry?.sampleRegion;
    if (this.contourStaticGrid && this.samplePipeline && region && region.size.every(n => n>1 && n<=this.device.limits.maxTextureDimension3D)
        && region.size.reduce((a,b)=>a*b,1)<=192_000) {
      const [width,height,depthOrArrayLayers]=region.size as [number,number,number];
      const grid = (label: string) => this.device.createTexture({label,size:{width,height,depthOrArrayLayers},
        dimension:"3d",format:"rgba32float",usage:GPUTextureUsage.STORAGE_BINDING|GPUTextureUsage.TEXTURE_BINDING
          |GPUTextureUsage.COPY_SRC|GPUTextureUsage.COPY_DST});
      this.sampleGrid=grid("Shared live contour samples");
      if(this.interpolateSamples && this.sampleBlendPipeline){
        const older=grid("Older fluid samples"),previous=grid("Previous fluid samples"),current=grid("Current fluid samples");
        this.interpolationFactor ??= this.device.createBuffer({label:"Liquid display fraction",size:16,
          usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.UNIFORM});
        const bindPair=(from:GPUTexture,to:GPUTexture)=>this.device.createBindGroup({layout:this.sampleBlendPipeline!.getBindGroupLayout(0),
          entries:[...[from,to,this.sampleGrid!].map((texture,binding)=>({binding,resource:texture.createView()})),
            {binding:3,resource:{buffer:this.interpolationFactor!}}]});
        this.sampleHistory={older,previous,current,blend:bindPair(previous,current),blendPrevious:bindPair(older,previous)};
      }
      this.device.queue.writeBuffer(this.sampleOrigin!,0,new Int32Array([...region.origin,0]));
      const destination=this.sampleHistory?.current ?? this.sampleGrid;
      this.sampleOutput=this.device.createBindGroup({layout:this.samplePipeline.getBindGroupLayout(1),entries:[{binding:0,resource:destination.createView()}]});
    }
    this.rebuildBindGroups();
  }

  private sampleContour(encoder: GPUCommandEncoder, timestampWrites?: GPUComputePassTimestampWrites, revision?: number) {
    if(!this.sampleInputs || !this.sampleOutput || !this.sampleGrid || !this.samplePipeline)return;
    const history = this.sampleHistory;
    const size = {width:this.sampleGrid.width,height:this.sampleGrid.height,depthOrArrayLayers:this.sampleGrid.depthOrArrayLayers};
    const dispatch = (pass:GPUComputePassEncoder) =>
      pass.dispatchWorkgroups(Math.ceil(size.width/4),Math.ceil(size.height/4),Math.ceil(size.depthOrArrayLayers/4));
    if (!history || revision === undefined || history.revision !== revision) {
      const consecutive = history?.revision !== undefined && revision === history.revision + 1;
      if (history && consecutive) {
        encoder.copyTextureToTexture({texture:history.previous},{texture:history.older},size);
        encoder.copyTextureToTexture({texture:history.current},{texture:history.previous},size);
      }
      const pass=encoder.beginComputePass({label:"Share live water samples",timestampWrites});
      pass.setPipeline(this.samplePipeline); pass.setBindGroup(0,this.sampleInputs); pass.setBindGroup(1,this.sampleOutput);
      dispatch(pass); pass.end();
      if (history) {
        if (!consecutive) {
          encoder.copyTextureToTexture({texture:history.current},{texture:history.previous},size);
          encoder.copyTextureToTexture({texture:history.current},{texture:history.older},size);
        }
        history.revision=revision;
      }
    }
    if (history) {
      if(this.sampleFraction===1) encoder.copyTextureToTexture({texture:history.current},{texture:this.sampleGrid},size);
      else {
        this.device.queue.writeBuffer(this.interpolationFactor!,0,new Float32Array([this.sampleFraction < 0 ? 1 + this.sampleFraction : this.sampleFraction]));
        const pass=encoder.beginComputePass({label:"Interpolate liquid and moving solid boundaries"});
        pass.setPipeline(this.sampleBlendPipeline!);pass.setBindGroup(0,this.sampleFraction < 0 ? history.blendPrevious : history.blend);dispatch(pass);pass.end();
      }
    }
  }

  private ensureGeometry(nx: number, ny: number, nz: number) {
    const windows = this.ensureSurfaceWindows(nx, ny, nz);
    // The source's own capacity where it authors one (its scene's measured peak), else the grid's rule.
    const authored = this.levelSetSource?.surfaceVertexCapacity;
    if (authored !== undefined && !(Number.isInteger(authored) && authored >= 3)) throw new Error(`Water surface: the source's mesh capacity ${authored} is not a whole number of vertices`);
    const maxVertices = authored ?? surfaceVertexCapacity(nx, ny, nz);
    const key = `${nx}x${ny}x${nz}:${maxVertices}`;
    if (key === this.geometryKey) { if (windows) this.rebuildBindGroups(); return; }
    this.vertexBuffer?.destroy(); this.indirectBuffer?.destroy(); this.indirectResetTemplate?.destroy(); this.activeCubeBuffer?.destroy();
    // Surface area, not volume, controls the normal case.  The generous factor
    // also covers breaking sheets and entrained blobs while imposing a hard
    // 64 MiB ceiling on adversarial checkerboard fields.
    this.vertexBuffer = this.device.createBuffer({ label: `Extracted water surface (${maxVertices} vertices)`, size: maxVertices * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    // The first 16 bytes are the standard draw-indirect ABI. Renderer-private
    // counters, reserved transaction words and
    // the listed windows' mixed cube count trail it; firstInstance must stay
    // zero unless the optional indirect-first-instance feature is enabled.
    this.indirectBuffer = this.device.createBuffer({ label: "Water indirect draw arguments and extraction counters", size: 44, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.device.queue.writeBuffer(this.indirectBuffer, 28, new Uint32Array([0xffff_ffff]));
    this.indirectResetTemplate = this.createIndirectResetTemplate();
    this.activeCubeBuffer = this.device.createBuffer({ label: "Water surface cube worklist", size: activeCubeCapacity(maxVertices) * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    this.geometryKey = key; this.invalidateExtraction("geometry allocation changed"); this.rebuildBindGroups();
  }

  ensureSize(width: number, height: number) {
    const key = `${width}x${height}`;
    if (key === this.targetKey) return;
    for (const texture of [this.reflectionBounds,this.frontReflections,this.rearReflections,this.sceneTexture,this.frontPosition,this.frontNormal,this.frontDepth,this.backPosition,this.backNormal,this.backDepth,this.rearFrontPosition,this.rearFrontNormal,this.rearFrontDepth,this.rearBackPosition,this.rearBackNormal,this.rearBackDepth]) texture?.destroy();
    const sampledTarget = (label: string, format: GPUTextureFormat = "rgba16float") => this.device.createTexture({ label, size: [width,height], format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC });
    this.sceneTexture = this.device.createTexture({ label: "Dry scene HDR", size: [width,height], format: "rgba16float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC }); this.sceneTextureView = this.sceneTexture.createView(); this.frontPosition = sampledTarget("Water front positions", "rgba32float"); this.frontNormal = sampledTarget("Water front normals"); this.backPosition = sampledTarget("Water back positions", "rgba32float"); this.backNormal = sampledTarget("Water back normals"); this.rearFrontPosition = sampledTarget("Water rear front positions", "rgba32float"); this.rearFrontNormal = sampledTarget("Water rear front normals"); this.rearBackPosition = sampledTarget("Water rear back positions", "rgba32float"); this.rearBackNormal = sampledTarget("Water rear back normals");
    const opticalTarget=(label:string)=>this.device.createTexture({label,size:[width,height,2],format:"rgba16float",usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_SRC|GPUTextureUsage.COPY_DST});
    this.reflectionBounds=this.device.createTexture({label:"Water reflection depth bounds",size:[Math.ceil(width/8),Math.ceil(height/8)],format:"rg32float",usage:GPUTextureUsage.STORAGE_BINDING|GPUTextureUsage.TEXTURE_BINDING});
    this.frontReflections=opticalTarget("Front water optical radiance"); this.rearReflections=opticalTarget("Rear water optical radiance");
    this.frontWorldReflections?.destroy(); this.rearWorldReflections?.destroy();
    this.frontWorldReflections = undefined; this.rearWorldReflections = undefined;
    const depth = (label: string) => this.device.createTexture({ label, size: [width,height], format: WATER_INTERFACE_DEPTH.format, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    this.frontDepth = depth("Water front depth"); this.backDepth = depth("Water back depth"); this.rearFrontDepth = depth("Water rear front depth"); this.rearBackDepth = depth("Water rear back depth");
    // The caustic map is in container texels, not the viewport's: a resize keeps it and what it holds.
    this.causticTexture ??= this.device.createTexture({ label: "Refracted floor caustics", size: [CAUSTIC_MAP_RESOLUTION,CAUSTIC_MAP_RESOLUTION], format: "rgba16float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    this.dryInterfaceClearsEncoded = false;
    this.clearBackgroundEncoded = false;
    this.interfaceViews = { frontPosition: this.frontPosition.createView(), frontNormal: this.frontNormal.createView(),
      backPosition: this.backPosition.createView(), rearFrontPosition: this.rearFrontPosition.createView(),
      rearBackPosition: this.rearBackPosition.createView() };
    this.targetKey = key; this.rebuildBindGroups();
  }

  /**
   * The peeled interfaces of the frame last encoded, for the particle spheres
   * to place themselves under the Simple surface. One object per target
   * allocation, so its identity keys a consumer's bind groups.
   */
  get simpleWaterInterfaces(): SimpleWaterInterfaces | undefined { return this.interfaceViews; }

  /**
   * The particle display's Water view: every live record of a particle method
   * joins the interfaces as a smoothed screen-space surface, so the surface
   * mode shades the particles as it shades the liquid. Absent draws none.
   */
  setParticleWater(source: GPUFluidParticleSource | undefined, container_m: readonly [number, number, number]) {
    if (source && !this.particleWater) {
      const interfaces = this.particleWater = new ParticleWaterInterface(this.device, this.uniformBuffer);
      interfaces.initialize().then(() => { if (this.particleWater === interfaces) this.particleWaterReady = true; },
        (error) => console.error("[water] particle water interfaces failed", error));
    }
    this.particleWater?.setSource(source, container_m);
  }

  /**
   * A second mesh the interfaces take beside the level set's: the Fine particle
   * surface. The nearest front and back faces win, so it adds detail wherever it
   * lies on or above the body and every surface mode shades it. Absent draws
   * the level set alone.
   */
  setExtraSurface(geometry: { vertices: GPUBuffer; indirect: GPUBuffer; indirectOffset: number } | undefined) {
    this.extraSurface = this.surfaceDraw(geometry, this.extraSurface, "Water extra surface");
  }

  /**
   * The detail engine's mesh (brick-detail-surface.ts): drawn beside the level set's, which is not drawn on the
   * engine's on tiles (its mask, GPUDetailSurface.mask), so a tile shows one engine's surface alone. Empty: none.
   */
  setDetailSurfaces(surfaces: readonly GPUDetailSurface[]) {
    if (surfaces.length > 1) throw new Error(`Water surface: ${surfaces.length} detail surfaces, over the clip's one mask`);
    const previous = this.detailSurfaces;
    this.detailSurfaces = surfaces.map((s, i) => this.surfaceDraw(s.geometry, previous[i], "Water detail surface")!);
    const m = surfaces[0]?.mask;
    const key = m ? JSON.stringify([m.word, m.tiles, m.origin_m, m.tile_m]) : "";
    if ((key === this.detailClipKey && m?.buffer === this.surfaceClipMask) || !this.surfaceClipBuffer) return;
    this.detailClipKey = key; this.surfaceClipMask = m?.buffer;
    const words = new ArrayBuffer(SURFACE_CLIP_BYTES), n = new Uint32Array(words, 0, 4), origin = new Float32Array(words, 16, 4), tiles = new Uint32Array(words, 32, 4);
    if (m) { n.set([1, m.word]); origin.set([...m.origin_m, m.tile_m]); tiles.set(m.tiles); }
    this.device.queue.writeBuffer(this.surfaceClipBuffer, 0, words);
    this.bindSurfaceGroup();
  }

  private bindSurfaceGroup() {
    if (this.surfaceLayout && this.vertexBuffer && this.surfaceClipBuffer && this.surfaceClipNone) this.surfaceBindGroup = this.device.createBindGroup({ layout: this.surfaceLayout, entries: [{ binding: 0, resource: { buffer: this.uniformBuffer } }, { binding: 1, resource: { buffer: this.vertexBuffer } }, { binding: 2, resource: { buffer: this.surfaceClipBuffer } }, { binding: 3, resource: { buffer: this.surfaceClipMask ?? this.surfaceClipNone } }] });
  }

  private surfaceDraw(geometry: { vertices: GPUBuffer; indirect: GPUBuffer; indirectOffset: number } | undefined, current: SurfaceDraw | undefined, label: string): SurfaceDraw | undefined {
    if (!geometry || !this.surfaceLayout || !this.surfaceNoClipBuffer || !this.surfaceClipNone) return undefined;
    if (current?.vertices === geometry.vertices && current.indirect === geometry.indirect && current.offset === geometry.indirectOffset) return current;
    return {
      group: this.device.createBindGroup({ label, layout: this.surfaceLayout, entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } }, { binding: 1, resource: { buffer: geometry.vertices } }, { binding: 2, resource: { buffer: this.surfaceNoClipBuffer } }, { binding: 3, resource: { buffer: this.surfaceClipNone } }] }),
      vertices: geometry.vertices, indirect: geometry.indirect, offset: geometry.indirectOffset,
    };
  }

  private drawExtraSurface(pass: GPURenderPassEncoder) {
    for (const extra of [...this.detailSurfaces, ...(this.extraSurface ? [this.extraSurface] : [])]) {
      pass.setBindGroup(0, extra.group);
      pass.drawIndirect(extra.indirect, extra.offset);
    }
  }

  /**
   * Scene-level fact from the runtime plan. A fluid-less scene has no water
   * geometry to draw, so the per-frame front/back interface passes reduce to
   * their clears; those are encoded once and the passes skipped thereafter.
   */
  setSceneHasFluid(hasFluid: boolean) {
    if (this.sceneHasFluid === hasFluid) return;
    this.sceneHasFluid = hasFluid;
    this.dryInterfaceClearsEncoded = false;
    // The mesh belongs to the scene that extracted it: a dry scene resets it
    // to empty, a wet one extracts its own field.
    this.invalidateExtraction(hasFluid ? "scene gained fluid" : "scene has no fluid");
  }

  /**
   * How many bodies the dry-scene attachment has to account for.
   *
   * Only the fluid-only path reads it. A `full-scene` presentation draws the
   * roster through the SVO rigid raster and never asks. Zero returns the
   * attachment to its once-only clear, which is why this invalidates it:
   * removing the last body must repaint the background the body was over.
   */
  setRigidSurfaceCuts(view: GPUTextureView) {
    if (this.rigidSurfaceCuts === view) return;
    this.rigidSurfaceCuts = view;
    this.rebuildBindGroups();
  }

  setRigidBodyCount(count: number) {
    const bodies = Math.max(0, Math.min(RASTER_WATER_MAXIMUM_BODIES, Math.floor(count)));
    if (this.rigidBodyCount === bodies) return;
    this.rigidBodyCount = bodies;
    this.clearBackgroundEncoded = false;
    this.claimSurfaceLod();
  }

  /**
   * Frame-graph stages this pipeline must not encode. See
   * `render-stage-switches`; only `surface-extraction`, `water-interfaces`,
   * `caustics` and `optical-composite` are its to honour.
   *
   * Re-enabling has to re-run the once-only clears and re-project the caustic
   * map: both are retained precisely because nothing invalidated them, and a
   * withheld frame is an invalidation.
   */
  setDisabledStages(disabled: DisabledRenderStages) {
    if (disabledRenderStagesEqual(this.disabledStages, disabled)) return;
    this.disabledStages = new Set(disabled);
    this.dryInterfaceClearsEncoded = false;
    this.causticsValid = false;
    this.clearBackgroundEncoded = false;
  }

  private rebuildBindGroups() {
    this.compositeBindGroups = new WeakMap();
    this.worldCompositeBindGroups = new WeakMap();
    this.reflectionBindGroups = new WeakMap();
    this.reflectionBoundsGroups = new WeakMap();
    this.transmissionRequestBindGroups = new WeakMap();
    this.wireframeSceneBindGroups = new WeakMap();
    // Mixed liquid uses the 4h base and optional h detail, intersected with
    // the independent solid domain. No dense h liquid expansion is needed
    // when all fluid owners are coarse.
    const mixedSurface = Boolean(this.mixedOwnership && this.coarseVertexPhi);
    // A brick source binds its sparse vertices (30-32, 23) and the vertex textures' slots stand in (brickFieldBound).
    const brick = this.levelSetSource?.brickPhi;
    const contourField = brick ? this.fallbackField : this.levelSetSource?.contourVertexPhi ? this.levelSetSource.vertexPhi : this.volume;
    if (this.brickFieldBuffer) this.device.queue.writeBuffer(this.brickFieldBuffer, 0, brickFieldWords(brick, this.surfaceLod, this.thinSheetDilation));
    if (this.extractLayout && this.volume && this.vertexBuffer && this.indirectBuffer && this.activeCubeBuffer && this.fallbackSparseControl && this.fallbackField && this.brickFieldBuffer && this.surfaceWindows) {
    const entries: GPUBindGroupEntry[] = [
      { binding: 0, resource: { buffer: this.uniformBuffer } }, { binding: 1, resource: (mixedSurface ? this.fallbackField : contourField!).createView({ dimension: "3d" }) }, { binding: 3, resource: { buffer: this.vertexBuffer } }, { binding: 4, resource: { buffer: this.indirectBuffer } }, { binding: 5, resource: { buffer: this.activeCubeBuffer } },
      { binding: 13, resource: (this.denseNormalPhi ?? (mixedSurface || brick ? this.fallbackField : this.volume)).createView({ dimension: "3d" }) },
      { binding: 14, resource: this.mixedOwnership ?? { buffer: this.fallbackSparseControl, size: 4 } },
      { binding: 15, resource: (this.coarseVertexPhi ?? this.fallbackField).createView({ dimension: "3d" }) },
      { binding: 16, resource: { buffer: this.surfaceWindows } },
      { binding: 17, resource: this.mixedFrame ?? { buffer: this.uniformBuffer, size: 48 } },
      { binding: 18, resource: this.levelSetSource?.solidBoundary?.params ?? {buffer:this.fallbackSolidUniform!} },
      { binding: 19, resource: this.levelSetSource?.solidBoundary?.mask ?? {buffer:this.fallbackSparseControl,size:4} },
      { binding: 20, resource: (this.levelSetSource?.solidBoundary?.terrain ?? this.fallbackSolidTerrain!).createView() },
      { binding: 21, resource: this.levelSetSource?.solidBoundary?.bodies ?? {buffer:this.fallbackSolidUniform!} },
      { binding: 22, resource: this.levelSetSource?.solidBoundary?.analyticTerrain ?? {buffer:this.fallbackSolidUniform!} },
      { binding: 23, resource: brick ? { buffer: brick.store } : this.mixedBulk?.binding ?? { buffer: this.fallbackSparseControl, size: 4 } },
      { binding: 24, resource: (this.levelSetSource?.solidBoundary?.bodyCuts??this.fallbackSolidTerrain!).createView() },
      { binding: 25, resource: (this.contourStaticGrid ?? this.fallbackField).createView({ dimension: "3d" }) },
      { binding: 27, resource: {buffer:this.sampleOrigin!} },
      { binding: 29, resource: { buffer: this.surfaceBlocks ?? this.fallbackSparseControl } },
      { binding: 30, resource: { buffer: this.brickFieldBuffer } },
      { binding: 31, resource: brick ? { buffer: brick.dir } : { buffer: this.fallbackSparseControl, size: 4 } },
      { binding: 32, resource: brick ? { buffer: brick.pool } : { buffer: this.fallbackSparseControl, size: 4 } },
    ];
    const build = (samples:GPUTexture) => this.device.createBindGroup({layout:this.extractLayout!,
      entries:[...entries,{binding:28,resource:samples.createView({dimension:"3d"})}]});
    this.extractBindGroup=build(this.sampleGrid ?? this.fallbackField);
    this.sampleInputs=this.sampleGrid ? build(this.fallbackField) : undefined;
    }
    if (this.bulkPrepareLayout && this.bulkWindowsDispatchBuffer && this.fallbackSparseControl) this.bulkPrepareBindGroup = this.device.createBindGroup({ layout: this.bulkPrepareLayout, entries: [
      { binding: 0, resource: this.mixedBulk?.binding ?? { buffer: this.fallbackSparseControl, size: 4 } }, { binding: 1, resource: { buffer: this.bulkWindowsDispatchBuffer } }
    ] });
    if (this.prepareLayout && this.indirectBuffer && this.activeCubeBuffer && this.polygoniseDispatchBuffer) this.prepareBindGroup = this.device.createBindGroup({ layout: this.prepareLayout, entries: [
      { binding: 0, resource: { buffer: this.indirectBuffer } }, { binding: 1, resource: { buffer: this.activeCubeBuffer } }, { binding: 2, resource: { buffer: this.polygoniseDispatchBuffer } }
    ] });
    this.bindSurfaceGroup();
    if (this.causticLayout && this.vertexBuffer && this.waterSceneOpticsBuffer && this.causticReceiver) this.causticBindGroup = this.device.createBindGroup({ label: "Water caustic projection inputs", layout: this.causticLayout, entries: [
      { binding: 0, resource: { buffer: this.uniformBuffer } }, { binding: 1, resource: { buffer: this.vertexBuffer } },
      { binding: 2, resource: { buffer: this.waterSceneOpticsBuffer } }, { binding: 3, resource: this.causticReceiver.createView() }
    ] });
    if (this.surfacePeelLayout && this.sceneTextureView) this.surfaceUnpeeledBindGroup = this.device.createBindGroup({ label: "Water unpeeled placeholder binding", layout: this.surfacePeelLayout, entries: [{ binding: 0, resource: this.sceneTextureView }] });
    if (this.surfacePeelLayout && this.backPosition) this.surfacePeelBindGroup = this.device.createBindGroup({ layout: this.surfacePeelLayout, entries: [{ binding: 0, resource: this.backPosition.createView() }] });
    if (this.rigidSceneLayout && this.waterSceneOpticsBuffer && this.causticReceiver) this.rigidSceneBindGroup = this.device.createBindGroup({ label: "Fluid-only rigid body inputs", layout: this.rigidSceneLayout, entries: [
      { binding: 0, resource: { buffer: this.uniformBuffer } }, { binding: 1, resource: { buffer: this.bodyBuffer } },
      { binding: 4, resource: this.rigidSurfaceCuts ?? this.fallbackRigidSurfaceCuts!.view },
      { binding: 2, resource: { buffer: this.waterSceneOpticsBuffer } }, { binding: 3, resource: this.causticReceiver.createView() }
    ] });
    this.compositeBindGroup = this.sceneTextureView ? this.compositeBindGroupFor(this.sceneTextureView) : undefined;
  }

  private compositeBindGroupFor(sceneView: GPUTextureView, world = false): GPUBindGroup | undefined {
    const cache = world ? this.worldCompositeBindGroups : this.compositeBindGroups;
    const cached = cache.get(sceneView);
    if (cached) return cached;
    if (!this.compositeLayout || !this.frontReflections || !this.rearReflections || !this.frontPosition || !this.frontNormal || !this.backPosition || !this.backNormal || !this.rearFrontPosition || !this.rearFrontNormal || !this.rearBackPosition || !this.rearBackNormal || !this.sampler || !this.volume || !this.causticTexture || !this.waterSceneOpticsBuffer || !this.causticReceiver || !this.fallbackSparseControl || !this.fallbackField || !this.brickFieldBuffer) return undefined;
    // Under the mixed presentation the contact band samples the nodal level
    // set (17-19) and the cell field at 8 is not read; a brick source's
    // vertices (24-27) stand in for it.
    const mixedSurface = Boolean(this.mixedOwnership && this.coarseVertexPhi);
    const brick = this.levelSetSource?.brickPhi;
    const contourField = brick ? this.fallbackField : this.levelSetSource?.contourVertexPhi ? this.levelSetSource.vertexPhi : this.volume;
    const unbound = { buffer: this.fallbackSparseControl, size: 4 };
    const bindGroup = this.device.createBindGroup({ layout: this.compositeLayout, entries: [
      { binding: 0, resource: { buffer: this.uniformBuffer } }, { binding: 1, resource: sceneView }, { binding: 2, resource: this.frontPosition.createView() }, { binding: 3, resource: this.frontNormal.createView() }, { binding: 4, resource: this.backPosition.createView() }, { binding: 5, resource: this.backNormal.createView() }, { binding: 6, resource: this.sampler }, { binding: 7, resource: { buffer: this.bodyBuffer } }, { binding: 8, resource: (mixedSurface ? this.fallbackField : contourField!).createView({ dimension: "3d" }) }, { binding: 10, resource: this.rearFrontPosition.createView() }, { binding: 11, resource: this.rearFrontNormal.createView() }, { binding: 12, resource: this.rearBackPosition.createView() }, { binding: 13, resource: this.rearBackNormal.createView() }, { binding: 14, resource: this.causticTexture.createView() }, { binding: 15, resource: { buffer: this.waterSceneOpticsBuffer } }, { binding: 16, resource: this.causticReceiver.createView() },
      { binding: 9, resource: this.rigidSurfaceCuts ?? this.fallbackRigidSurfaceCuts!.view },
      { binding: 17, resource: mixedSurface ? this.mixedOwnership! : { buffer: this.fallbackSparseControl, size: 4 } },
      { binding: 18, resource: ((mixedSurface ? this.denseNormalPhi : undefined) ?? this.fallbackField).createView({ dimension: "3d" }) },
      { binding: 19, resource: (this.coarseVertexPhi ?? this.fallbackField).createView({ dimension: "3d" }) },
      { binding: 20, resource: this.mixedFrame ?? { buffer: this.uniformBuffer, size: 48 } },
      { binding: 24, resource: { buffer: this.brickFieldBuffer } }, { binding: 25, resource: brick ? { buffer: brick.store } : unbound },
      { binding: 26, resource: brick ? { buffer: brick.dir } : unbound }, { binding: 27, resource: brick ? { buffer: brick.pool } : unbound },
      { binding: 21, resource: (world ? this.frontWorldReflections! : this.frontReflections).createView({dimension:"2d-array"}) }, { binding: 22, resource: (world ? this.rearWorldReflections! : this.rearReflections).createView({dimension:"2d-array"}) },
      { binding: 28, resource: this.aerationView ?? this.fallbackAeration!.createView() }
    ] });
    cache.set(sceneView, bindGroup);
    return bindGroup;
  }

  private wireframeSceneBindGroupFor(sceneView: GPUTextureView): GPUBindGroup | undefined {
    const cached = this.wireframeSceneBindGroups.get(sceneView);
    if (cached) return cached;
    if (!this.surfacePeelLayout) return undefined;
    const bindGroup = this.device.createBindGroup({
      label: "Water wireframe dry-scene depth",
      layout: this.surfacePeelLayout,
      entries: [{ binding: 0, resource: sceneView }],
    });
    this.wireframeSceneBindGroups.set(sceneView, bindGroup);
    return bindGroup;
  }

  /** Contour the field of `revision` into the mesh (classify, size, polygonise) and record it as extracted. */
  private encodeSurfaceExtraction(encoder: GPUCommandEncoder, nx: number, ny: number, nz: number, revision: number, now_ms: number, forced: boolean) {
    this.extractionCount += 1;
    if (forced) this.surfaceExtractionReason = "forced receipt";
    else if (this.extractedRevision >= 0) this.surfaceExtractionReason = `revision ${this.extractedRevision} → ${revision}`;
    const indirectReset = this.indirectResetTemplate ??= this.createIndirectResetTemplate();
    encoder.copyBufferToBuffer(indirectReset,32,this.indirectBuffer!,0,44);
    if (this.surfaceWindows) encoder.copyBufferToBuffer(indirectReset,32,this.surfaceWindows,0,4);
    this.clearWallPatchMarks(encoder, nx, ny, nz);
    // Classify appends surface-crossing cubes to the worklist, the prepare
    // kernel sizes the indirect dispatch, and polygonise emits triangles for
    // just those cubes. The writable prepare binding and its later INDIRECT
    // use must occupy distinct WebGPU usage scopes.
    // A fluid-less scene has no field to contour: its source hands the
    // renderer a constant-zero stub, and a zero level set is a surface
    // against the empty border on every container face. The reset above is
    // the whole extraction, an empty mesh.
    if (this.sceneHasFluid) {
      this.sampleContour(encoder, undefined, revision);
      let compute=encoder.beginComputePass({label:"Extract water isosurface"});compute.setBindGroup(0,this.extractBindGroup);
      const prepareAndPolygonise=(pipeline:GPUComputePipeline,group:GPUBindGroup)=>{
        compute.setPipeline(this.preparePipeline!);compute.setBindGroup(0,this.prepareBindGroup!);compute.dispatchWorkgroups(1);
        compute.end();
        compute=encoder.beginComputePass({label:"Polygonise water isosurface"});
        compute.setPipeline(pipeline);compute.setBindGroup(0,group);compute.dispatchWorkgroupsIndirect(this.polygoniseDispatchBuffer!,0);
        this.dispatchTransitions(compute, this.surfaceClassify);
      };
      this.dispatchDenseClassify(compute, nx, ny, nz, this.surfaceClassify, false);
      prepareAndPolygonise(this.polygonisePipeline!,this.extractBindGroup!);
      compute.end();
    }
    this.surfaceDiagnosticsDirty = true;
    this.extractedFraction = this.sampleFraction;
    this.extractedRevision = revision; this.lastExtractionAt_ms = advancePresentationClock(this.lastExtractionAt_ms, now_ms);
  }

  /**
   * Extract the surface of `revision` on an encoder of its own, ahead of the frame that draws it. The caller submits it
   * once the step that wrote `revision` is queued and before it awaits the step's readback, so the GPU contours the field
   * in the gap where it would otherwise wait for the frame. Queue order keeps it exact: the step precedes it, and the
   * frame (which then finds the mesh current and only closes its stage) follows it. Nothing is encoded, and false is
   * returned, unless the frame would extract this very surface: the same grid, no interpolated samples (their fraction is
   * the frame's to choose), the stage not withheld, and the frame's own cadence rule.
   */
  encodeExtractionAhead(encoder: GPUCommandEncoder, nx: number, ny: number, nz: number, revision: number, revisionCadenceBypass = false): boolean {
    if (this.interpolateSamples || this.sampleFraction !== 1 || this.disabledStages.has("surface-extraction") || this.meshOverflowVertices) return false;
    this.ensureGeometry(nx, ny, nz);
    this.prepareStaticContour(encoder);
    if (!this.extractPipeline || !this.preparePipeline || !this.polygonisePipeline || !this.extractBindGroup || !this.prepareBindGroup
      || !this.indirectBuffer || !this.polygoniseDispatchBuffer || !this.volume) return false;
    const now_ms = performance.now();
    if (this.extractedFraction === this.sampleFraction && !shouldUpdateWaterSurface(this.extractedRevision, revision, this.lastExtractionAt_ms, now_ms, revisionCadenceBypass)) return false;
    this.encodeSurfaceExtraction(encoder, nx, ny, nz, revision, now_ms, false);
    this.extractedAheadRevision = revision;
    return true;
  }

  /** Start source-specific compilation before opening a presentation encoder.
   * Pending specialization is a retryable state; compilation errors still fail.
   */
  encode(encoder: GPUCommandEncoder, output: GPUTexture | GPUTextureView, nx: number, ny: number, nz: number, revision: number, drySceneReplacement?: DrySceneReplacementEncoder, tracePhase?: RenderPathTraceStage, forceSurfaceDiagnostics = false, backgroundMode: RasterWaterBackgroundMode = "require-dry-scene", allowSurfaceDiagnostics = true, bandPartitioner?: FrameBandPartitioner, revisionCadenceBypass = false, surfaceRenderMode: FluidSurfaceRenderMode = "shaded"): RasterWaterEncodeResult | false {
    // Count only frames whose source has a completed GPU receipt. The
    // diagnostics/visual panels request full-rate receipts, making this an
    // exact source-mode counter while it is being used to judge fidelity.
    if (this.lastSurfaceDiagnostics) {
      this.surfaceSourceFrameCounts[this.lastSurfaceDiagnostics.surfaceGeometrySource] += 1;
    }
    if (this.meshOverflowVertices) throw new Error(`Water surface: the mesh needs ${this.meshOverflowVertices} vertices, over its capacity of ${this.meshOverflowCapacity}; whole triangles were dropped`);
    this.ensureGeometry(nx, ny, nz);
    this.prepareStaticContour(encoder);
    if (!this.extractPipeline || !this.extractWindowsPipeline || !this.orderWorklistPipeline
      || !this.collectWindowsPipeline || !this.preparePipeline || !this.polygonisePipeline
      || !this.surfaceFrontPipeline || !this.surfaceBackPipeline || !this.surfaceRearFrontPipeline
      || !this.surfaceRearBackPipeline || !this.surfaceWireframePipeline || !this.causticPipeline
      || !this.reflectionPipeline || !this.reflectionBoundsPipeline || !this.compositePipeline || !this.dryCompositePipeline || !this.environmentCompositePipeline || !this.wireframeCompositePipeline || !this.simpleCompositePipeline
      || !this.extractBindGroup || !this.prepareBindGroup || !this.surfaceBindGroup || !this.causticBindGroup
      || !this.surfaceUnpeeledBindGroup || !this.surfacePeelBindGroup || !this.compositeBindGroup
      || !this.indirectBuffer || !this.polygoniseDispatchBuffer || !this.volume || !this.sceneTexture
      || !this.frontPosition || !this.frontNormal || !this.frontDepth || !this.backPosition || !this.backNormal
      || !this.backDepth || !this.rearFrontPosition || !this.rearFrontNormal || !this.rearFrontDepth
      || !this.rearBackPosition || !this.rearBackNormal || !this.rearBackDepth || !this.causticTexture
      || !this.causticReceiver) return false;
    const now_ms = performance.now();
    // A paused t=0 handoff cannot wait for a new solver revision: reset has
    // already made the current revision the only one that will be presented.
    // Retry extraction until its own diagnostic copy is admitted. This also
    // bypasses the ordinary 250 ms telemetry throttle, but never overwrites a
    // readback still owned by an earlier submission.
    // The extraction chain has its own switch, independent of interface drawing. Withheld,
    // the retained mesh keeps drawing (the interfaces read the last extraction)
    // so the delta is classify + scan + emit and nothing downstream. The t=0
    // handoff's forced capture overrides the withhold — a startup gate that can
    // never satisfy its own admission condition would stall the presentation
    // forever behind a diagnostic switch.
    const updateSurface = forceSurfaceDiagnostics
      || (!this.disabledStages.has("surface-extraction")
        && (this.extractedFraction !== this.sampleFraction || shouldUpdateWaterSurface(this.extractedRevision, revision,
          this.lastExtractionAt_ms, now_ms, revisionCadenceBypass)));
    let surfaceDiagnosticsCaptured = false;
    // This revision's mesh was extracted ahead (encodeExtractionAhead), on its own submit: it is this frame's
    // extraction, already queued, so everything that follows a fresh mesh follows it too.
    const extractedAhead = !updateSurface && this.extractedAheadRevision === revision && this.extractedRevision === revision;
    this.extractedAheadRevision = -1;
    // The map follows the mesh: a retained surface deposits the same bundles,
    // so re-projecting it would spend a full pass to write the same texels. A
    // scene that authors zero caustic strength never encodes the pass at all.
    const updateCaustics = this.causticStrength > 0 && !this.disabledStages.has("caustics")
      && (updateSurface || extractedAhead || !this.causticsValid);
    if (updateSurface) {
      this.encodeSurfaceExtraction(encoder, nx, ny, nz, revision, now_ms, forceSurfaceDiagnostics);
      tracePhase?.("surface-extraction");
    } else if (extractedAhead) { this.framesExtractedAhead += 1; tracePhase?.("surface-extraction"); }
    // Diagnostics have their own bounded cadence. Retry the copy independently
    // of surface extraction: the solver revision may remain unchanged forever
    // after a paused/manual step, while the most recent extraction still needs
    // to displace a throttled generation-transition receipt.
    if (allowSurfaceDiagnostics && this.surfaceDiagnosticsDirty) {
      surfaceDiagnosticsCaptured = this.encodeSurfaceDiagnostics(encoder, forceSurfaceDiagnostics);
      if (surfaceDiagnosticsCaptured) this.surfaceDiagnosticsDirty = false;
    }
    if (updateCaustics) {
      const caustic=encoder.beginRenderPass({label:"Water caustics",colorAttachments:[{view:this.causticTexture.createView(),clearValue:{r:0,g:0,b:0,a:0},loadOp:"clear",storeOp:"store"}]});caustic.setPipeline(this.causticPipeline);caustic.setBindGroup(0,this.causticBindGroup);caustic.drawIndirect(this.indirectBuffer,0);caustic.end();
      this.causticsValid = true;
      tracePhase?.("caustics");
    }
    // Everything above — extraction, diagnostics, caustics — is the
    // water-surface band; the dry-scene replacement crosses its own internal
    // boundaries, so this scope's encoder must resynchronize afterwards.
    if (bandPartitioner) encoder = bandPartitioner.boundary("water-surface");
    const sparseSceneResult = drySceneReplacement?.(encoder, this.sceneTexture) ?? false;
    if (bandPartitioner) encoder = bandPartitioner.current;
    if (sparseSceneResult) {
      // A later switch to fluid-only must clear imagery left by this frame.
      this.clearBackgroundEncoded = false;
    } else if (backgroundMode === "clear") {
      // A fluid-only scene runs no SVO world, so `webgpu-svo-rigid-raster` --
      // the only other thing that draws a body -- never encodes, and the
      // composite reads the roster for contact and for the interior exit but
      // never shades one. Without this pass a body is invisible until it is
      // behind water, which is not a thing you can drop something into.
      //
      // It writes what the SVO dry scene writes, so nothing downstream changes:
      // radiance in RGB, ray distance in alpha. Bodies therefore sort against
      // the water through `resolvedDrySceneDepth` and refract through the
      // ordinary scene-texture read.
      if (this.rigidBodyCount > 0 && this.rigidScenePipeline && this.rigidSceneBindGroup) {
        const pass = encoder.beginRenderPass({label:"Fluid-only rigid bodies",colorAttachments:[{
          view:this.sceneTextureView!,clearValue:FLUID_ONLY_BACKGROUND,loadOp:"clear",storeOp:"store"
        }]});
        pass.setPipeline(this.rigidScenePipeline);
        pass.setBindGroup(0,this.rigidSceneBindGroup);
        pass.draw(3);
        pass.end();
        // Bodies move, so this attachment is authored every frame. The retained
        // clear below is no longer what is on it.
        this.clearBackgroundEncoded = false;
        tracePhase?.("fluid-only-rigid-bodies");
      } else if (!this.clearBackgroundEncoded) {
        // No geometry, shader, draw, or recurring full-frame write. The clear is
        // retained until a dry-scene encoder writes the attachment or it resizes.
        encoder.beginRenderPass({label:"Fluid-only clear background",colorAttachments:[{
          view:this.sceneTextureView!,clearValue:FLUID_ONLY_BACKGROUND,loadOp:"clear",storeOp:"store"
        }]}).end();
        this.clearBackgroundEncoded = true;
        tracePhase?.("fluid-only-background");
      }
    } else {
      this.clearBackgroundEncoded = false;
      // The live sparse scene is the only dry-scene authority, and until it is
      // attached there is no scene-like substitute: the attachment is the
      // studio's own ground and nothing else. It used to be a maroon fault
      // clear, which made every ordinary cold load — the half minute the
      // presentation takes to compile — look like a failure. Absence is not a
      // fault here; the activity mark says what is being prepared, and a real
      // failure is reported by the viewport's alert, not by a colour. Alpha is
      // far depth so the independently authoritative water interfaces remain
      // visible meanwhile.
      encoder.beginRenderPass({label:"SVO dry-scene unavailable",colorAttachments:[{
        view:this.sceneTextureView!,clearValue:FLUID_ONLY_BACKGROUND,loadOp:"clear",storeOp:"store"
      }]}).end();
      tracePhase?.("dry-scene-unavailable");
    }
    // Water and spray target the same interface attachments and depth state.
    // Encode both draws in one pass per side so spray does not force two extra
    // full-resolution attachment load/store cycles.
    const particleWater=this.particleWaterReady&&!!this.frontPosition&&!!this.particleWater?.prepare(encoder,this.frontPosition.width,this.frontPosition.height);
    const interfacePass=(label:string,pipeline:GPURenderPipeline,position:GPUTexture,normal:GPUTexture,depth:GPUTexture,side:"front"|"back",particles=true,peel=false)=>{const pass=encoder.beginRenderPass({label,colorAttachments:[{view:position.createView(),clearValue:{r:0,g:0,b:0,a:0},loadOp:"clear",storeOp:"store"},{view:normal.createView(),clearValue:{r:0,g:0,b:0,a:0},loadOp:"clear",storeOp:"store"}],depthStencilAttachment:{view:depth.createView(),depthClearValue:WATER_INTERFACE_DEPTH.clearValue,depthLoadOp:"clear",depthStoreOp:"store"}});pass.setPipeline(pipeline);pass.setBindGroup(0,this.surfaceBindGroup!);pass.setBindGroup(1,peel?this.surfacePeelBindGroup!:this.surfaceUnpeeledBindGroup!);pass.drawIndirect(this.indirectBuffer!,0);this.drawExtraSurface(pass);if(particles){this.secondaryParticles?.encodeOpticalInterface(pass,side);if(particleWater){this.particleWater!.encode(pass,side);}}pass.end();};
    // Withheld, a fluid scene takes the same once-only clears a dry one does:
    // the compositor reads these attachments unconditionally, so leaving them
    // holding the last drawn interface would keep compositing water that this
    // frame did not extract.
    const interfacesWithheld = this.disabledStages.has("water-interfaces");
    if (this.sceneHasFluid && !interfacesWithheld) {
      interfacePass("Water + spray front interfaces",this.surfaceFrontPipeline,this.frontPosition,this.frontNormal,this.frontDepth,"front");
      tracePhase?.("water-front-interface");
      interfacePass("Water + spray back interfaces",this.surfaceBackPipeline,this.backPosition,this.backNormal,this.backDepth,"back");
      tracePhase?.("water-back-interface");
      interfacePass("Water rear front interfaces",this.surfaceRearFrontPipeline,this.rearFrontPosition,this.rearFrontNormal,this.rearFrontDepth,"front",false,true);
      interfacePass("Water rear back interfaces",this.surfaceRearBackPipeline,this.rearBackPosition,this.rearBackNormal,this.rearBackDepth,"back",false,true);
      // Their own seam: without it these two peeled passes were charged to the
      // optical composite, the next label to close.
      tracePhase?.("water-rear-interfaces");
    } else if (!this.dryInterfaceClearsEncoded) {
      // A fluid-less scene draws no interface geometry. Clear once so the
      // compositor's no-interface input cannot retain a preceding fluid scene.
      const clearPass=(label:string,position:GPUTexture,normal:GPUTexture,depth:GPUTexture)=>{encoder.beginRenderPass({label,colorAttachments:[{view:position.createView(),clearValue:{r:0,g:0,b:0,a:0},loadOp:"clear",storeOp:"store"},{view:normal.createView(),clearValue:{r:0,g:0,b:0,a:0},loadOp:"clear",storeOp:"store"}],depthStencilAttachment:{view:depth.createView(),depthClearValue:WATER_INTERFACE_DEPTH.clearValue,depthLoadOp:"clear",depthStoreOp:"store"}}).end();};
      clearPass("Fluid-less scene front interface clear",this.frontPosition,this.frontNormal,this.frontDepth);
      tracePhase?.("water-front-interface");
      clearPass("Fluid-less scene back interface clear",this.backPosition,this.backNormal,this.backDepth);
      tracePhase?.("water-back-interface");
      clearPass("Fluid-less scene rear front interface clear",this.rearFrontPosition,this.rearFrontNormal,this.rearFrontDepth);
      clearPass("Fluid-less scene rear back interface clear",this.rearBackPosition,this.rearBackNormal,this.rearBackDepth);
      tracePhase?.("water-rear-interfaces");
      this.dryInterfaceClearsEncoded = true;
    }
    let worldReflections = false;
    this.lastWorldReflectionsApplied = false;
    this.lastWorldRefractionsApplied = false;
    if(surfaceRenderMode==="shaded"&&(this.reflectionMode!=="environment"||this.worldRefractionEnabled)&&this.sceneHasFluid&&!interfacesWithheld&&!this.disabledStages.has("optical-composite")){
      const sceneView=sparseSceneResult?sparseSceneResult.sampledTargetView:this.sceneTextureView!;
      let boundsGroup=this.reflectionBoundsGroups.get(sceneView);
      if(!boundsGroup){boundsGroup=this.device.createBindGroup({layout:this.reflectionBoundsPipeline!.getBindGroupLayout(0),entries:[{binding:0,resource:sceneView},{binding:1,resource:this.reflectionBounds!.createView()}]});this.reflectionBoundsGroups.set(sceneView,boundsGroup);}
      const boundsPass=encoder.beginComputePass({label:"Water reflection depth bounds"});boundsPass.setPipeline(this.reflectionBoundsPipeline!);boundsPass.setBindGroup(0,boundsGroup);boundsPass.dispatchWorkgroups(this.reflectionBounds!.width,this.reflectionBounds!.height);boundsPass.end();
      let group=this.reflectionBindGroups.get(sceneView);
      if(!group){group=this.device.createBindGroup({layout:this.reflectionLayout!,entries:[
        {binding:0,resource:{buffer:this.uniformBuffer}},{binding:1,resource:sceneView},
        {binding:2,resource:this.frontPosition.createView()},{binding:3,resource:this.frontNormal.createView()},
        {binding:10,resource:this.rearFrontPosition.createView()},{binding:11,resource:this.rearFrontNormal.createView()},
        {binding:23,resource:this.reflectionBounds!.createView()},
        {binding:6,resource:this.sampler!},{binding:15,resource:{buffer:this.waterSceneOpticsBuffer!}},
      ]});this.reflectionBindGroups.set(sceneView,group);}
      const reflection=encoder.beginRenderPass({label:"Layered water scene reflections",colorAttachments:[this.frontReflections!,this.rearReflections!].map(texture=>({view:texture.createView({dimension:"2d",baseArrayLayer:0,arrayLayerCount:1}),clearValue:{r:0,g:0,b:0,a:0},loadOp:"clear" as const,storeOp:"store" as const}))});
      reflection.setPipeline(this.reflectionPipeline!);reflection.setBindGroup(0,group);reflection.draw(3);reflection.end();
      if ((this.reflectionMode === "world-space" || this.worldRefractionEnabled) && this.worldReflectionEncoder) {
        if (!this.frontWorldReflections || !this.rearWorldReflections) {
          const make = (label: string) => this.device.createTexture({ label, size: [this.frontReflections!.width, this.frontReflections!.height, 2], format: "rgba16float",
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST });
          this.frontWorldReflections = make("Front world water reflections"); this.rearWorldReflections = make("Rear world water reflections");
          this.worldCompositeBindGroups = new WeakMap();
        }
        if(this.reflectionMode === "world-space"){
          const frontReady = this.worldReflectionEncoder(encoder, { position: this.frontPosition.createView(), normal: this.frontNormal.createView(),
            dryScene: sceneView, screenReflections: this.frontReflections!.createView({dimension:"2d",baseArrayLayer:0,arrayLayerCount:1}), target: this.frontWorldReflections.createView({dimension:"2d",baseArrayLayer:0,arrayLayerCount:1}) });
          const rearReady = this.worldReflectionEncoder(encoder, { position: this.rearFrontPosition.createView(), normal: this.rearFrontNormal.createView(),
            dryScene: sceneView, screenReflections: this.rearReflections!.createView({dimension:"2d",baseArrayLayer:0,arrayLayerCount:1}), target: this.rearWorldReflections.createView({dimension:"2d",baseArrayLayer:0,arrayLayerCount:1}) });
          worldReflections = frontReady && rearReady;this.lastWorldReflectionsApplied = worldReflections;
        }else{
          // Refraction alone must not silently enable World reflections.
          for(const [source,target] of [[this.frontReflections!,this.frontWorldReflections],[this.rearReflections!,this.rearWorldReflections]])encoder.copyTextureToTexture({texture:source!},{texture:target!},[source!.width,source!.height,1]);
          worldReflections=true;
        }
        if(worldReflections&&this.worldRefractionEnabled&&this.transmissionRequestPipeline&&this.transmissionVerifyPipeline&&this.transmissionRequestLayout){
          let requests=this.transmissionRequestBindGroups.get(sceneView);
          if(!requests){requests=this.device.createBindGroup({layout:this.transmissionRequestLayout,entries:[
            {binding:0,resource:{buffer:this.uniformBuffer}},{binding:1,resource:sceneView},
            {binding:2,resource:this.frontPosition.createView()},{binding:3,resource:this.frontNormal.createView()},{binding:4,resource:this.backPosition.createView()},{binding:5,resource:this.backNormal.createView()},
            {binding:10,resource:this.rearFrontPosition.createView()},{binding:11,resource:this.rearFrontNormal.createView()},{binding:12,resource:this.rearBackPosition.createView()},{binding:13,resource:this.rearBackNormal.createView()},
            {binding:6,resource:this.sampler!},{binding:15,resource:{buffer:this.waterSceneOpticsBuffer!}},
          ]});this.transmissionRequestBindGroups.set(sceneView,requests);}
          const layer=(texture:GPUTexture)=>texture.createView({dimension:"2d",baseArrayLayer:1,arrayLayerCount:1});
          const attachments=[this.frontReflections!,this.rearReflections!].map(texture=>({view:layer(texture),clearValue:{r:0,g:0,b:0,a:0},loadOp:"clear" as const,storeOp:"store" as const}));
          const requestPass=encoder.beginRenderPass({label:"Offscreen water transmission requests",colorAttachments:attachments});requestPass.setPipeline(this.transmissionRequestPipeline);requestPass.setBindGroup(0,requests);requestPass.draw(3);requestPass.end();
          const first=this.worldReflectionEncoder(encoder,{position:this.frontPosition.createView(),normal:this.frontNormal.createView(),dryScene:sceneView,screenReflections:layer(this.frontReflections!),target:layer(this.frontWorldReflections!),rayKind:"transmission"});
          const second=this.worldReflectionEncoder(encoder,{position:this.rearFrontPosition.createView(),normal:this.rearFrontNormal.createView(),dryScene:sceneView,screenReflections:layer(this.rearReflections!),target:layer(this.rearWorldReflections!),rayKind:"transmission"});
          const verification=this.compositeBindGroupFor(sceneView,true);
          if(first&&second&&verification){
            const verifyPass=encoder.beginRenderPass({label:"Verify actual liquid transmission intervals",colorAttachments:attachments});verifyPass.setPipeline(this.transmissionVerifyPipeline);verifyPass.setBindGroup(0,verification);verifyPass.draw(3);verifyPass.end();
            for(const [source,target] of [[this.frontReflections!,this.frontWorldReflections!],[this.rearReflections!,this.rearWorldReflections!]])encoder.copyTextureToTexture({texture:source!,origin:[0,0,1]},{texture:target!,origin:[0,0,1]},[source!.width,source!.height,1]);
            this.lastWorldRefractionsApplied=true;
          }
        }
      }
    }
    if(!this.lastWorldRefractionsApplied){
      const targets=worldReflections?[this.frontWorldReflections!,this.rearWorldReflections!]:[this.frontReflections!,this.rearReflections!];
      const clear=encoder.beginRenderPass({label:"Inactive world transmission clear",colorAttachments:targets.map(texture=>({view:texture.createView({dimension:"2d",baseArrayLayer:1,arrayLayerCount:1}),clearValue:{r:0,g:0,b:0,a:0},loadOp:"clear",storeOp:"store"}))});clear.end();
    }
    // Whitewater is shaded water's: the wireframe and Simple views draw none.
    this.bindAeration(surfaceRenderMode === "shaded" && !this.disabledStages.has("optical-composite") ? this.aerationEncoder?.(encoder) : undefined);
    const compositeBindGroup = this.compositeBindGroupFor(sparseSceneResult ? sparseSceneResult.sampledTargetView : this.sceneTextureView!, worldReflections);
    if (!compositeBindGroup) return false;
    const outputView="createView" in output?output.createView():output;
    const lensComposite=this.lensComposite.value;
    const useLens=this.lensOptions.enabled&&this.lensOptions.strength>0&&!!lensComposite
      &&surfaceRenderMode==="shaded"&&!this.disabledStages.has("optical-composite");
    this.lastLensApplied=useLens;
    const opticalOutput=useLens?this.lensCamera!.ensureSize(this.sceneTexture.width,this.sceneTexture.height,this.lensOptions).createView():outputView;
    const splitCoverage = !useLens && surfaceRenderMode === "shaded" && this.reflectionMode !== "environment";
    const composite=encoder.beginRenderPass({label:"Layered water optical composite",depthStencilAttachment:splitCoverage ? { view:this.frontDepth.createView(),depthReadOnly:true } : undefined,colorAttachments:[{view:opticalOutput,clearValue:{r:.01,g:.025,b:.024,a:1},loadOp:"clear",storeOp:"store"}]});
    // The single final transform every render path shares: withholding it keeps
    // the clear so the presentation target is the background colour rather than
    // a stale composite that would look like the pass still ran.
    if (!this.disabledStages.has("optical-composite")) {
      if (splitCoverage) {
        composite.setPipeline(this.dryCompositePipeline);
        composite.setBindGroup(0, compositeBindGroup);
        composite.draw(3);
      }
      composite.setPipeline(useLens
        ? this.reflectionMode==="environment"?lensComposite!.environment:lensComposite!.shaded
        : surfaceRenderMode === "wireframe" ? this.wireframeCompositePipeline : surfaceRenderMode === "simple" ? this.simpleCompositePipeline : this.reflectionMode === "environment" ? this.environmentCompositePipeline : this.compositePipeline);composite.setBindGroup(0,compositeBindGroup);composite.draw(3);
    }
    composite.end();
    if(useLens)this.lensCamera!.encode(encoder,outputView,this.lensOptions,this.lensGrade);
    if (surfaceRenderMode === "wireframe" && !this.disabledStages.has("optical-composite")) {
      const sceneView = sparseSceneResult ? sparseSceneResult.sampledTargetView : this.sceneTextureView!;
      const wireframeSceneBindGroup = this.wireframeSceneBindGroupFor(sceneView);
      if (!wireframeSceneBindGroup) return false;
      const wireframePass=encoder.beginRenderPass({label:"Water surface wireframe overlay",colorAttachments:[{view:outputView,loadOp:"load",storeOp:"store"}],depthStencilAttachment:{view:this.frontDepth.createView(),depthLoadOp:"load",depthStoreOp:"store"}});
      wireframePass.setPipeline(this.surfaceWireframePipeline);
      wireframePass.setBindGroup(0,this.surfaceBindGroup);
      wireframePass.setBindGroup(1,wireframeSceneBindGroup);
      wireframePass.drawIndirect(this.indirectBuffer,0);
      this.drawExtraSurface(wireframePass);
      wireframePass.end();
    }
    tracePhase?.("optical-composite");return { surfaceUpdated: updateSurface || extractedAhead, surfaceDiagnosticsCaptured };
  }

  destroy() {
    this.lodClaimOwner?.release(this); this.lodClaimOwner = undefined;
    this.contourStaticGrid?.destroy();
    this.sampleGrid?.destroy();
    this.sampleHistory?.older.destroy(); this.sampleHistory?.previous.destroy(); this.sampleHistory?.current.destroy();
    this.interpolationFactor?.destroy();
    this.sampleOrigin?.destroy();
    this.fallbackRigidSurfaceCuts?.destroy();
    this.fallbackAeration?.destroy(); this.fallbackAeration = undefined; this.aerationView = undefined;
    this.lensCamera?.destroy();
    this.frontWorldReflections?.destroy(); this.rearWorldReflections?.destroy();
    this.particleWater?.destroy(); this.particleWater = undefined;
    this.surfaceClipBuffer?.destroy(); this.surfaceNoClipBuffer?.destroy(); this.surfaceClipNone?.destroy();
    for (const resource of [this.vertexBuffer,this.indirectBuffer,this.activeCubeBuffer,this.polygoniseDispatchBuffer,this.bulkWindowsDispatchBuffer,this.reflectionBounds,this.frontReflections,this.rearReflections,this.sceneTexture,this.frontPosition,this.frontNormal,this.frontDepth,this.backPosition,this.backNormal,this.backDepth,this.rearFrontPosition,this.rearFrontNormal,this.rearFrontDepth,this.rearBackPosition,this.rearBackNormal,this.rearBackDepth,this.causticTexture,this.causticReceiver,this.waterSceneOpticsBuffer,this.fallbackSparseControl,this.brickFieldBuffer,this.fallbackField,this.fallbackSolidTerrain,this.fallbackSolidUniform,this.surfaceWindows,this.surfaceDiagnosticReadback]) { try { resource?.destroy(); } catch { /* device loss */ } }
  }
}
