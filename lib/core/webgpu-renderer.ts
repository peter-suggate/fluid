import { sceneDetailRegions } from "./refinement-regions";
import { rigidScreenBounds } from "../svo/features/primary-visibility/rigid-screen-bounds";
import { rigidBoundingSpheres, rigidShadowScreenBounds } from "../svo/features/primary-visibility/rigid-shade-bounds";
import { ROUNDED_PLATE_RENDER_TAG, SAMPLED_VOLUME_RENDER_TAG } from "./rigid-cut-render";
import {publishSceneRigidSurfaces} from './rigid-surface';
import { GPU_RIGID_BODY_CAPACITY } from "./rigid-capacity";
import { clothDocumentsKey } from "../cloth/content-stamp";
import { RuntimeLifecycle } from "./runtime-lifecycle";
import { StagedReadback } from "./staged-readback";
import { rigidControlOwnerId } from "./rigid-motor";
import { rigidAppearanceSkin } from "./rigid-appearance";
import { boundedPresentationScale, PlaybackPixelBudget } from "./presentation-resolution";
import { svoEnvironmentLightingRecord } from "../svo/features/radiance/svo-environment-lighting";
import { svoDerivedRadianceRequired } from "../svo/features/lighting-visibility/derived-lighting-demand";
import { sceneRenderTuning } from "./scene-render-profile";
import { BUB_RENDER_SHAPE, robotRenderExtent, robotRenderRadius } from '../interaction/features/robot/render';
import { interactionScene, sceneSampledBodySpecs } from "../interaction/adapters/scene";
import { sampledBodiesReady } from "./sampled-body-loader";
import type { FluidStepRequest, FluidStepResult } from "../interaction/runtime/physics";
import type { FluidExchange } from "../interaction/contracts";
import { proceduralSolidKey } from "./procedural-solid";
import { layerOpacity, legacyVisualLayers, particleLayerShown, particleView, sliceLayersShown, withParticleDisplay, type ParticleDisplay, type VisualLayerState } from "./visual-layers";
import { authoredFluidGeometryKey } from "./authored-fluid-edit";
import { validateLiveFluidEdit, type LiveFluidEdit, type LiveFluidEditResult } from "./live-fluid-edit";
import type { SolverDetailFocus } from "./solver-detail";
import type { FluidSurfaceRenderMode } from "../features/surface-display/definition";
import type { SparseVoxelDrySceneData } from "../svo/contracts/scene-publication";
import { SimulationFailureError } from "./simulation-failure";
import { cameraBasis, dot } from "./math";
import { sceneLatticeDimensions } from "./scene-lattice";
import { canonicalScene, rigidBodyHasFixedPose, sceneRevision, sceneUsesFlatVoxelNormals, type CameraState, type SceneDescription } from "./model";
import { SCENE_SHAPE_PALETTE_LINEAR, sceneShapeCode, sceneShapeRenderHalfExtent_m } from "./scene-shape";
import { svoSceneLighting, svoSceneEnvironmentLightingOptions } from "../svo/features/lighting-visibility/svo-dry-scene-lighting";
import {
  buildSvoSceneLights,
  waterKeyDirectionalFromSceneLights,
} from "../svo/contracts/svo-light-abi";
import { boundingRadius, quaternionNormalize, rigidSampledGeometry, type RigidBodyState } from "./rigid-body";
import { decodeGPURigidBodyPoses, GPU_RIGID_RENDER_BYTES, type DrawnRigidBodyPose } from "./webgpu-rigid-body";
import type { GPUEulerianInfo, GPURigidLoad } from "./webgpu-eulerian";
import type { GPUQuality } from "./gpu-quality";
import { getMethod, svoRenderRefinementPermitted } from "./method-registry";
import { takesScheduledDrops, type GPUSolverInstance, type InjectedLiquidBall, type MethodParamValues } from "./method-contract";
import { GridOverlayPipeline } from "./webgpu-grid-overlay";
import { FLUID_RASTER_PRIMARY_COLOR_BYTES_PER_SAMPLE, requiredFluidDeviceLimits } from "./webgpu-device-limits";
import { RasterWaterPipeline, type WaterSurfacePresentationDiagnostics } from "./webgpu-water-pipeline";
import { waterThinSheets } from "./water-thin-sheets";
import { environmentIndex, type EnvironmentId, defaultEnvironmentId } from "./environments";
import type { ScenePresentationMode } from "./scene-definition";
import { sceneHasTerrain, terrainContentStamp } from "./terrain";
import { solidVoxelPatchesKey, solidWorldContentStamp } from "./solid-world";
import type { SparseVoxelSceneRenderSource } from "./webgpu-voxel-debug";
import { VIEW_UNIFORM_FLOATS, VIEW_UNIFORM_BYTES, cameraTanHalfFov, viewportAspect } from "./webgpu-camera";
import {
  type SvoPixelTrace,
  type SvoPixelTraceLayer,
} from "../svo/features/diagnostics/svo-pixel-trace";
import { DecorationOverlay } from "./webgpu-decoration-overlay";
import { waterAeration } from "./water-aeration";
import { ParticleOverlay } from "./webgpu-particle-overlay";
import { DEFAULT_PARTICLE_SURFACE_SETTINGS, ParticleSurface, type ParticleSurfaceSettings } from "./webgpu-particle-surface";
import { VISUALIZATION_CATALOG } from "./visualization-catalog";
import { FINE_TILES_OVERLAY_MODE_CODE, SOLVE_WINDOW_OVERLAY_MODE_CODE, VOLUME_LEVELSET_OVERLAY_MODE_CODE } from "./grid-overlay-visualizations";
import {
  assembleDecorations,
  decorationAssemblyKey,
  type AssembleDecorationsOptions,
} from "./visualization-registry";
import { containerDecorationSpace, DecorationBuilder } from "./visualization-decorations";
import { buildVesselOutlineGeometry, sceneVesselPresentation } from "./vessel-outline";
import { canConsumeSparseVoxelLighting, sparseVoxelDrySceneContractFailure, SparseVoxelDrySceneRenderer, SVO_PRESENTATION_STARTUP_STAGES, svoPresentationResourcePlugin, type SvoDryRigidBounds, type SvoDrySceneDirtyBounds } from "../svo/pipeline/webgpu-svo-dry-scene";
import { SVO_DRY_SCENE_REVERSED_Z_NEAR_M } from "../svo/features/shading/program";
import { ClothSurfaceRenderer } from "../cloth/render";
import {RigidCutRenderAtlas} from './rigid-cut-render';
import { publishSceneClothSurfaces } from "../cloth/scene-geometry";
import { composeSceneCloth } from "../cloth/system";
import { svoRenderScenePublication, type SvoRenderScenePublication } from "../svo/features/scene-publication/svo-render-scene-publication";
import {
  createSvoPrimitiveCandidateRefitPlan,
  refitSvoPrimitiveCandidatesIncremental,
  svoPrimitiveCandidateBounds,
  type SvoPrimitiveCandidateRefitPlan,
} from "../svo/features/scene-publication/svo-primitive-candidates";
import { packSvoPrimitiveRecords, SVO_PRIMITIVE_RECORD_WORDS, type SvoPrimitiveDescriptor } from "../svo/contracts/svo-primitive-abi";
import { swayedPrimitiveDescriptor, type EnvironmentProxySway } from "./scenery-sway";
import { sceneryConstructionKey } from "./scenery-construction-key";
import {
  DEFAULT_SVO_LIGHTING_OPTIONS,
  resolveSvoPrimaryTraversal,
  type SvoLightingOptions,
  type SvoPrimaryTraversalMode,
  type SvoPrimaryTraversalScale,
} from "../svo/pipeline/svo-render-options";
import { webGPUPlatformResourcePlugin } from "./webgpu-platform-resource";
import { disabledRenderStagesFrom, disabledRenderStagesKey } from "../svo/pipeline/render-stage-switches";
import {
  DEFAULT_SVO_RENDER_DIAGNOSTICS,
  normalizeSvoRenderDiagnostics,
  svoRenderStageUsesPrimaryWorkMap,
  type SvoRenderDiagnostics,
} from "../svo/features/diagnostics/svo-render-diagnostics";
import { SparseVoxelRenderStageOverlay } from "../svo/features/diagnostics/webgpu-svo-stage-overlay";
import { SvoSurfaceTuningCache, type SvoRenderTuning } from "../svo/pipeline/svo-render-tuning";
import { SVO_SCREEN_SPACE_TERMINATION_CONTRACT } from "../svo/features/lighting-visibility/svo-screen-space-termination";
import { isGPUInitializationAbort, type GPUInitializationWork } from "./gpu-initialization";
import { observeGPUQueue } from "./system-load";
import {
  fluidExecutionDeviceFeatures,
} from "./gpu-startup";
import { liveSvoSceneResourcePlugin, WebGPULiveSvoScene } from "../svo/features/scene-publication/webgpu-live-svo-scene";
import {
  surfaceMeshAllowsLiveStartup,
  surfaceMeshConstructionFailed,
} from "../svo/features/primary-visibility/svo-surface-mesh";
import { planSceneRuntime } from "./scene-runtime";
import { dryPrescribedRigidPoses, fixedRigidPresentationKey, rigidRosterHasFixedPoses } from "./dry-rigid-poses";
import type { GPUStatus } from "./gpu-status";
import {
  resolveEffectiveRendererStatus,
  type EffectiveRendererStatus,
} from "./renderer-status";
import {
  CPUPerformanceTrace,
  GPUPassTimestampRecorder,
  GPUQueueWallPerformanceTraceRecorder,
  type PerformanceTrace,
} from "./performance-trace";
import { setFrameDispatchCounting, takeFrameDispatches, type FrameDispatchCount } from "./frame-instrumentation";
import { usePerformanceInstrumentationStore } from "./stores/performance-instrumentation-store";
import {
  RENDER_FRAME_STAGE_PLUGINS,
  type RenderFrameStageId,
} from "./render-frame-stages";
import { splitSubmitEncoder } from "./split-submit-encoder";
import type { ResourcePluginDefinition } from "./resource-readiness";
import {
  gpuCompilationManagerFor,
  invalidateGPUCompilationManager,
  managedGPUDevice,
} from "./gpu-compilation-manager";

/** One item executing and one queued keeps the GPU busy without visible FIFO bursts. */
export const BROWSER_GPU_THROUGHPUT_DEPTH = 2;


/**
 * Solver advances encoded per presented frame.
 *
 * `planGPUAdvance` clamps one `advanceTo` to a single `maxDt_s`, and the
 * renderer called it once per draw — so the browser bought 8 ms of simulation
 * per presented frame and paid the frame's whole fixed cost for it. Raising
 * this is the A/B that attributes that cost:
 *
 *  - frame rate holds and the transport bar's `ACTUAL ×` doubles → the cost is
 *    per PRESENTATION, and amortising it is the real-time-factor lever;
 *  - frame rate halves and `ACTUAL ×` holds → the cost is per ADVANCE, the
 *    solver's own GPU work, and amortising buys nothing.
 *
 * Set back to 1 to restore the previous cadence. Above 1, a presented frame
 * shows a state that jumped this many steps, so interactivity granularity
 * coarsens even when throughput improves.
 */
export const GPU_ADVANCES_PER_PRESENTATION = 1;
export const SVO_CAMERA_CHANGING_FRAME = -2;

/**
 * Exact old/new coverage for each procedurally moving analytic primitive.
 *
 * The list stays per primitive rather than becoming one scene-sized union.
 * Bounded sway retains the sparse reference pose, but the render arena still
 * records the exact old/new dependency bounds for diagnostics and any future
 * localized render cache that consumes them.
 */
export function svoSwayDirtyBounds(
  previous: readonly SvoPrimitiveDescriptor[],
  current: readonly SvoPrimitiveDescriptor[],
  sway: readonly (EnvironmentProxySway | undefined)[],
): readonly SvoDrySceneDirtyBounds[] {
  if (previous.length !== current.length || previous.length !== sway.length) {
    throw new RangeError("Sway dirty-bound inputs must describe the same primitive arena");
  }
  const dirty: SvoDrySceneDirtyBounds[] = [];
  for (let index = 0; index < current.length; index += 1) {
    if (!sway[index]) continue;
    const before = previous[index], after = current[index];
    const oldBounds = svoPrimitiveCandidateBounds(before);
    const newBounds = svoPrimitiveCandidateBounds(after);
    dirty.push({
      minimum: [
        Math.min(oldBounds.minimum_m.x, newBounds.minimum_m.x),
        Math.min(oldBounds.minimum_m.y, newBounds.minimum_m.y),
        Math.min(oldBounds.minimum_m.z, newBounds.minimum_m.z),
      ],
      maximum: [
        Math.max(oldBounds.maximum_m.x, newBounds.maximum_m.x),
        Math.max(oldBounds.maximum_m.y, newBounds.maximum_m.y),
        Math.max(oldBounds.maximum_m.z, newBounds.maximum_m.z),
      ],
    });
  }
  return dirty;
}

/** Submit one solver advance toward the prepared simulation clock. */
export function submitNextPreparedGPUAdvance(fluid: GPUSolverInstance, time_s: number, bodies: RigidBodyState[]) {
  const previousSubmittedTime = fluid.info.submittedTime_s ?? 0;
  if (previousSubmittedTime + 1e-9 < time_s
    || (fluid.awaitFrameCompletion && !fluid.framePending)) fluid.advanceTo(time_s, bodies);
  const submittedTime = fluid.info.submittedTime_s ?? previousSubmittedTime;
  return { previousSubmittedTime, submittedTime };
}

/** Bound physics queue depth to the fixed throughput window. */
export function canQueuePreparedGPUAdvance(pendingAdvances: number, maximumPendingAdvances: number) {
  return pendingAdvances < Math.max(1, maximumPendingAdvances);
}

/**
 * Whether a solver frame still in flight holds this draw's presentation back.
 *
 * `framePending` is a split-submission solver saying the mandatory receipt for
 * one encoded frame has not landed yet. *Before* the draw admits an advance,
 * that frame belongs to an earlier draw whose image is already on screen, so
 * presenting it again would only spend GPU time the pending frame wants.
 *
 * *After* the draw has admitted one it means the opposite: the pending frame is
 * the advance this draw just submitted, whose state the solver published as it
 * returned, and the presentation encoded behind it in the same queue is exactly
 * the image of that state. Holding that back drops the picture of every advance
 * the moment it is made, and the renderer then presents only when the pending
 * batch ceiling refuses the next advance — one frame in two. The reader watches
 * the simulation jump two steps at a time, and because advances are retired by
 * the presentation that follows them, the host clock publishes its time two
 * steps at a time with it.
 */
export function presentationHeldByPendingFrame(framePending: boolean, advanceSubmitted: boolean) {
  return framePending && !advanceSubmitted;
}

/**
 * Whether a running simulation has no new state for this draw to present.
 *
 * Presentations follow the solver one-to-one: a step that owes a whole paper
 * step (1/30 s) advances on every other display refresh, and re-presenting the
 * same state in between doubled the FPS meter without a new image of the water.
 * Before the first advance (compilation, a reset clock) nothing is held, so the
 * scene still draws while the solver comes up; a paused scene is never held.
 */
export function presentationHeldForSimulationState(simulationRunning: boolean,
  submittedTime_s: number, presentedTime_s: number | undefined): boolean {
  return simulationRunning && submittedTime_s > 0 && submittedTime_s === presentedTime_s;
}

/** Display a time covered by the three actual fluid samples. A late pressure
 * receipt may move the next tick's arrival in either direction. Correct the
 * display clock gradually so the wave continues forward across that arrival. */
export function interpolatedWaterTime(stateTime_s: number, dt_s: number, tickStarted_ms: number,
  now_ms: number, previous?: { time_s: number; drawnAt_ms: number }): number {
  let target = stateTime_s - 1.5 * dt_s + (now_ms - tickStarted_ms) / 1000;
  if (previous && previous.time_s <= stateTime_s) {
    const elapsed = Math.max(0, (now_ms - previous.drawnAt_ms) / 1000);
    const predicted = previous.time_s + elapsed;
    const correction = Math.max(-.12 * elapsed, Math.min(.12 * elapsed, target - predicted));
    target = predicted + correction;
  }
  return Math.min(stateTime_s, Math.max(0, stateTime_s - 2 * dt_s, target));
}

/**
 * Whether a pipelined solver's presentation waits for the previous one.
 *
 * Advances run ahead of their receipts, and admitting a presentation with
 * every one submits them in bursts: the compositor replaces a committed
 * canvas frame that is still waiting on the GPU with the newer commit, so the
 * burst's first image never reaches the screen and the scene steps two frames
 * at a time. One outstanding presentation, queued behind the advance it
 * shows, lands each image on the GPU's own cadence; advances stay free to
 * queue the next frame behind it. A held draw with no new state keeps the
 * solver's own hold (a pending receipt or a failure).
 */
export function pipelinedPresentationHeld(presentationsInFlight: number, presentationPending: boolean,
  submittedTime_s: number, presentedTime_s: number): boolean {
  return presentationsInFlight > 0 || (presentationPending && submittedTime_s <= presentedTime_s);
}

/** Column-major right-handed world-to-WebGPU-clip transform for voxel raster passes. */
export function voxelViewProjectionMatrix(camera: CameraState, aspect: number, near = 0.01, far = 100): Float32Array {
  const basis = cameraBasis(camera), position = basis.position;
  const view = new Float32Array([
    basis.right.x, basis.up.x, -basis.forward.x, 0,
    basis.right.y, basis.up.y, -basis.forward.y, 0,
    basis.right.z, basis.up.z, -basis.forward.z, 0,
    -dot(basis.right, position), -dot(basis.up, position), dot(basis.forward, position), 1
  ]);
  const safeNear = Math.max(1e-4, near), safeFar = Math.max(safeNear + 1, far);
  const focal = 1 / cameraTanHalfFov(camera);
  const projection = new Float32Array([
    focal / Math.max(1e-4, aspect), 0, 0, 0,
    0, focal, 0, 0,
    0, 0, safeFar / (safeNear - safeFar), -1,
    0, 0, safeNear * safeFar / (safeNear - safeFar), 0
  ]);
  const result = new Float32Array(16);
  for (let column = 0; column < 4; column += 1) for (let row = 0; row < 4; row += 1) {
    let value = 0;
    for (let index = 0; index < 4; index += 1) value += projection[index * 4 + row] * view[column * 4 + index];
    result[column * 4 + row] = value;
  }
  return result;
}

/**
 * Debug cross-section of the solver grid, after Chentanez & Mueller Fig. 2:
 * teal tall cells, outlined regular cells with centre sample dots, and the
 * tall cell's top/bottom subcell samples. Uniform grids render as an
 * all-regular band. `position` selects the slice layer as a 0..1 fraction.
 *
 * `mode` recolors represented cells from GPU-resident fields: "cfl" shows the
 * per-cell component CFL at the solver's substep dt (the quantity whose
 * maximum picks the adaptive substep count), "speed" the velocity magnitude
 * normalized by the last reported liquid maximum. Both sample live solver
 * textures in the overlay shader — no readback is involved.
 */
export type GridOverlayMode = "structure" | "resolution" | "optical" | "cfl" | "speed" | "phi" | "divergence" | "pressure" | "projection" | "representation" | "density" | "volume-levelset" | "fine-tiles" | "solve-window" | "particles";

export interface GridOverlayConfig {
  /** Slice axes, or a ray-integrated diagnostic through the complete volume. */
  axis: "off" | "z" | "x" | "y" | "volume";
  position: number;
  mode?: GridOverlayMode;
  layers?: VisualLayerState;
  /**
   * The liquid's own particles, for a method that composes layers and
   * publishes them. It decides the particle layer whatever `layers` holds, and
   * draws with the slice layers hidden; absent leaves `layers` as given.
   */
  particles?: ParticleDisplay;
  /** The Fine particle display's skin and spray settings; absent uses the defaults. */
  particleSurface?: ParticleSurfaceSettings;
  /** Scrubber position within the selected lens's phases. */
  lensPhase?: number;
}

export type OptionalRendererPipeline = "grid-overlay" | "svo-dry-scene" | "decoration-overlay" | "particle-overlay" | "particle-surface" | "svo-stage-overlay" | "cloth-surface" | "water-aeration";

/**
 * Live pixel-trace diagnostic state.
 *
 * The probe traces the pixel under `normalized`, and the overlay draws the
 * previous frame's decoded result: the readback is one frame behind by
 * construction, which is invisible at pointer rates and is what keeps the
 * diagnostic off the critical path.
 */
export type PixelTraceStatus =
  /** The sparse dry scene is not the active presentation, so there is nothing to trace. */
  | "path-inactive"
  /** The probe's shader and pipeline are still being built. */
  | "compiling"
  /** This device cannot host the probe; the reason was logged once. */
  | "unsupported"
  /** Armed and able, but no trace has been read back yet. */
  | "waiting"
  | "live";

/**
 * Request for the per-cell fluid work diagnostic.
 *
 * Selection is a pixel, exactly as for the ray probe: the gather shader marches
 * that camera ray to decide which pressure cell the pointer means, so the two
 * diagnostics share one gesture and one camera transform.
 */

export interface PixelTraceConfig {
  /** Viewport fractions, 0..1 from the top-left. */
  readonly normalizedX: number;
  readonly normalizedY: number;
  readonly layers: readonly SvoPixelTraceLayer[];
  /** 0 replays the ray's work from the camera outward; 1 shows all of it. */
  readonly reveal: number;
  readonly occludedAlpha?: number;
  readonly widthScale?: number;
  /**
   * A pinned trace keeps its recorded geometry while the camera orbits it, and
   * stops probing: re-tracing the pixel from a moved camera would quietly answer
   * a different ray. `normalizedX`/`normalizedY` are then the pinned position,
   * not the pointer's.
   */
  readonly pinned?: boolean;
  /** A click waiting to pin must not sit behind the live-hover sampling cadence. */
  readonly urgent?: boolean;
  /** False while the pointer is still moving; an explicit pin request bypasses it. */
  readonly settled?: boolean;
}

/**
 * Hover inspection is perceptually continuous well below the presentation rate.
 * Limiting it to 12.5 probes/s avoids replaying the traced primary and copying
 * its fixed readback buffer for every one-pixel pointer move. A click waiting
 * to pin bypasses the cadence; a completed pin is frozen.
 */
export const SVO_PIXEL_TRACE_LIVE_PROBE_INTERVAL_MS = 80;

export function svoPixelTraceProbeDue(
  requestKey: string | undefined,
  config: Pick<PixelTraceConfig, "pinned" | "urgent" | "settled">,
  lastEncodedRequestKey: string,
  lastEncodedAt_ms: number,
  now_ms: number,
): boolean {
  if (requestKey === undefined || requestKey === lastEncodedRequestKey) return false;
  if (config.urgent) return true;
  // A pin is a frozen answer, including when an animated scene advances under
  // it. Staleness is UI state, not permission to start a readback every frame.
  if (config.pinned) return false;
  if (config.settled === false) return false;
  return now_ms - lastEncodedAt_ms >= SVO_PIXEL_TRACE_LIVE_PROBE_INTERVAL_MS;
}

/** The layers a frame composes. */
function composedVisualLayers(gridOverlay: GridOverlayConfig): VisualLayerState | undefined {
  return gridOverlay.layers;
}

/**
 * Pipeline compilation requested by the current presentation. The sparse
 * dry-scene renderer owns the finished view alongside the authoritative water
 * path; structural diagnostics are optional overlays on that same frame.
 */
export function optionalRendererPipelineRequests(
  gridOverlay: GridOverlayConfig | undefined,
  pixelTraceActive = false,
  stageViewActive = false,
  sparsePresentationRequired = true,
  vesselOutlineActive = false,
): OptionalRendererPipeline[] {
  const requested: OptionalRendererPipeline[] = [];
  if (gridOverlay && gridOverlay.axis !== "off") {
    const layers = composedVisualLayers(gridOverlay);
    if (gridOverlay.mode === "particles" || (layers && particleLayerShown(layers))) requested.push("particle-overlay");
    if (layers && particleLayerShown(layers) && particleView(layers) === "fine") requested.push("particle-surface");
    if (gridOverlay.mode !== "particles" && (!layers || sliceLayersShown(layers))) requested.push("grid-overlay");
  }
  if (sparsePresentationRequired) requested.push("svo-dry-scene");
  if (pixelTraceActive || vesselOutlineActive) requested.push("decoration-overlay");
  if (stageViewActive) requested.push("svo-stage-overlay");
  return requested;
}

/** Everything the renderer needs to know about the selected method. */
export interface SimulationRunConfig {
  methodId: string;
  quality: GPUQuality;
  values: MethodParamValues;
  /** Controller-owned identity for a fresh t=0 simulation. */
  simulationEpoch?: number;
  /** Live sparse topology control; intentionally absent from solver rebuild keys. */
  /**
   * How many advances this pane's transport may hold at once.
   *
   * The host owns it, because it is a property of the *clock* rather than of
   * the solver: compare mode pins the window to one advance so neither pane
   * can drift a frame ahead of the other inside the barrier's own tolerance.
   * Deliberately absent from every construction key — `structuralMethodValues`
   * reads `values`, and the structural, seed and solver keys are built from
   * `methodId`, `quality`, those values and the document — so entering or
   * leaving lockstep changes throughput and never rebuilds a solver.
   */
  inFlightDepth?: number;
  /**
   * This pane's transient detail focus (the orbit target), coalesced to a
   * revision by the host. Never persisted and, like `inFlightDepth`, absent
   * from every construction key: the solver consumes it at a frame boundary
   * (GPUSolverInstance.applyDetailInput).
   */
  detailFocus?: SolverDetailFocus;
}

/** Run values that shape only the SVO presentation source, never the solver. */
const RENDER_SOURCE_VALUE_KEYS: ReadonlySet<string> = new Set([
  "svoMeshContours", "svoMeshDualContouring", "svoMeshDualMarchingCubes",
  "svoEnvironmentRefinementDepth", "svoEnvironmentBrickRefinementLevels",
  "svoEnvironmentPlanarRefinementExemption", "svoBackdropRefinedRings", "svoDerivedRadiance",
]);

export function structuralMethodValues(config: SimulationRunConfig): MethodParamValues {
  const runtime = new Set(getMethod(config.methodId).runtimeParamKeys ?? []);
  // Render-source construction (contours, refinement) rebuilds only the
  // sidecar, keyed by solverKey below. Keeping it out of the physical key lets
  // a wet scene retain its solver.
  return Object.fromEntries(Object.entries(config.values).filter(([key]) => !runtime.has(key) && !RENDER_SOURCE_VALUE_KEYS.has(key)));
}

/** Renderer-only worlds are method-independent; fluid worlds require a GPU solver factory. */
export function canInitializeGPUSceneSource(scene: SceneDescription, methodId: string): boolean {
  const method = getMethod(methodId);
  return !planSceneRuntime(scene).fluidSolver || Boolean(method.createSolver || method.createSolverAsync);
}

/**
 * Construction-time identity, split into the three tiers of
 * docs/WYSIWYG_EDITOR_PLAN.md Phase 1b.
 *
 * `structuralKey` fixes the lattice shape and arena capacities: a mismatch can
 * only be answered by building a new solver. `seedKey` covers scene-derived
 * GPU inputs — the phi seed, solids, terrain, inflow — which a warm re-seed
 * will eventually refresh in place against the existing allocations.
 * `uniformKey` is pure scalars that a hot uniform write could carry with no
 * reset at all.
 *
 * Only the tier boundaries exist today; `gpuSceneSolverKey` still concatenates
 * all three, so behaviour is unchanged apart from the terrain fix below. The
 * warm-reset path replaces the seed tier's response, and the uniform tier's
 * response, without moving these boundaries again.
 */
/**
 * The document's own half of the structural tier: what the lattice is, and the
 * wall conditions compiled into the pipelines that walk it.
 *
 * Split out from `gpuSceneStructuralKey` because two documents can be compared
 * without a run config — which is what an editor commit needs in order to ask
 * "does this edit require a reset?" before it takes one.
 */
export function sceneStructuralKey(scene: SceneDescription): string {
  // The lattice is keyed in cells, not metres. A world scale retains these
  // allocations; the warm re-seed republishes the sparse presentation domain's
  // origin and cell size separately.
  const cellSize_m = scene.voxelDomain.finestCellSize_m;
  const bounds = scene.voxelDomain.bounds_m;
  const boundsCells = bounds
    ? [bounds.min.x, bounds.min.y, bounds.min.z, bounds.max.x, bounds.max.y, bounds.max.z]
      .map((value) => Math.round(value / cellSize_m)).join(",")
    : "none";
  const lattice = `${sceneLatticeDimensions(scene).join("x")}:${scene.voxelDomain.brickSize_cells}:${boundsCells}`;
  return `fluid-${planSceneRuntime(scene).fluidSolver}:${lattice}:${scene.container.shape ?? "box"}:${scene.container.top}:${scene.container.fluidWallMode}:${scene.container.depthBoundary ?? "closed"}:boundary:${scene.container.boundary??"tank"}:cloth-roster:${JSON.stringify((scene.cloth ?? []).map(d => d.id))}`;
}

export function gpuSceneStructuralKey(scene: SceneDescription, config: SimulationRunConfig): string {
  // Refinement boxes are planning policy, not allocation identity. Sparse CM12
  // carries their complete envelope in resident params and refreshes its
  // compact per-leaf policy cache at the next topology epoch. Keeping the
  // envelope in this key made drawing a box discard the resident timeline.
  return `${config.methodId}:${config.quality}:${JSON.stringify(structuralMethodValues(config))}:${sceneStructuralKey(scene)}:refinement-live`;
}

/**
 * Scene-derived solver inputs. Sparse CM12 adopts authored fluid geometry
 * through its resident edit seam; other methods still reseed for geometry.
 * `scene.terrain` belongs here and was previously
 * absent from the key entirely, so a terrain edit never reached the solver —
 * the editor's terrain handles depend on this being fixed.
 *
 * The container extents belong here rather than in the structural tier. A cell
 * measures `extent / dimension` metres: the dimension is structural, so the
 * extent is what is left, and the re-seed already recomputes the cell size from
 * the incoming scene (`WebGPUOctreeProjection.reseed`). It has to stay in some
 * key — a world scale that changed neither the lattice nor the fill would
 * otherwise leave the solver running at the old scale.
 *
 * `voxelDomain.finestCellSize_m` is deliberately absent: it is a *request*, and
 * the lattice rounds it. Two cell sizes that round to the same dimensions
 * describe the same solver, and the size actually simulated is the extent over
 * that dimension — both already keyed.
 */
export function gpuSceneSeedKey(scene: SceneDescription, methodId?: string): string {
  const c = scene.container;
  const geometry = (methodId === "adaptive-mass" || methodId === "adaptive-volume") ? "live-fluid" : authoredFluidGeometryKey(scene);
  return `${c.width_m}:${c.height_m}:${c.depth_m}:${c.shape ?? "box"}:${geometry}:${JSON.stringify(scene.fluid.initialVelocity_m_s ?? null)}:${JSON.stringify(scene.fluid.initialHeightField ?? null)}:${JSON.stringify(scene.fluid.refinementKeyframes ?? null)}:${terrainContentStamp(scene.terrain)}:${proceduralSolidKey(scene.solidBoundary)}:${inflowBudgetKey(scene.fluid.inflow)}:${detailEngineKey(scene)}`;
}

/**
 * The brick engine's detail engine (brick-detail.ts): its detail regions (sub-cell minimum) and automatic detail (its
 * factor and budget, which size the fine engine's pools). It is built with the solver, so a change is a re-seed, never
 * a live region edit.
 */
function detailEngineKey(scene: SceneDescription): string {
  const regions = sceneDetailRegions(scene).map((r) => `${r.minimumCellSize_cells}:${r.min_m.x},${r.min_m.y},${r.min_m.z}>${r.max_m.x},${r.max_m.y},${r.max_m.z}`).sort();
  const automatic = scene.fluid.automaticDetail;
  const skin = scene.fluid.particleSkin;
  return `${automatic?.factor ?? 0}:${automatic?.budget ?? ""}|${skin ? `skin:${skin.budget ?? ""}` : ""}|${regions.join("|")}`;
}

/**
 * The rigid-body facts a solver's *allocations* are shaped by.
 *
 * *Which* bodies, where they are, and what shape they take are absent on
 * purpose: every step already writes the whole roster into the rigid state
 * buffer through `syncBodies`, and the solid vertex SDF is re-encoded from that
 * buffer, so moving, reshaping or re-materialing a body is adopted live. That
 * is what keeps `rigidBodyRosterKey` in the uniform tier.
 *
 * What remains is two facts, both of them thresholds rather than counts:
 *
 *  - Are there *any* solids? `octreeSparseWorldRequired`,
 *    `planOctreeSolidCellAllocation` and `planOctreeSurfaceStateAllocation`
 *    each allocate a dense solid field for the whole lattice or skip it.
 *  - Does any of them move? `planOctreeSolveTail` scores one extra iteration
 *    for a moving immersed boundary, regardless of how many there are.
 *
 * The *count* used to be here too, and it is the reason dropping a body into
 * running water restarted the clock: the environment proxies were numbered
 * `rigidBodies.length + ownerIndex`, so the roster length was part of the
 * render source's ABI and adding one renumbered every scenery object. It is
 * now `SCENE_ENVIRONMENT_OWNER_BASE + ownerIndex` — pinned at the fixed rigid
 * capacity every rigid arena is already sized to — so the count names nothing.
 *
 * A method that allocates nothing from either remaining fact declares
 * `adoptsRigidRosterShape` and gets a constant, which is what makes the first
 * body dropped into a running uniform scene warm as well.
 */
function rigidAllocationKey(scene: SceneDescription, methodId: string): string {
  // A renderer-only world owns a fixed-capacity analytic rigid arena and has
  // no fluid solve tail or immersed-boundary allocation to resize. Adding the
  // first moving body is therefore a live roster update, not a reason to throw
  // away and rebuild the refined environment SVO.
  if (!planSceneRuntime(scene).fluidSolver) return "renderer-live";
  if (getMethod(methodId).capabilities?.adoptsRigidRosterShape) return "live";
  const bodies = scene.rigidBodies;
  // Terrain already forces the sparse world, so on a terrain scene the presence
  // bit answers a question nothing asks. Reading it anyway is what made the
  // first body dropped onto a landscape restart an octree solve that would have
  // allocated exactly the same thing either way.
  const presence = sceneHasTerrain(scene) ? "terrain" : `${bodies.length > 0}`;
  return `${presence}:${bodies.some((body) => !rigidBodyHasFixedPose(body))}`;
}

/** The roster itself, which a live solver re-uploads rather than rebuilds for. */
function rigidBodyRosterKey(bodies: SceneDescription["rigidBodies"]): string {
  return JSON.stringify(bodies);
}

/**
 * The inflow inputs an allocation is sized from.
 *
 * `fluidFootprint` budgets the fine narrow band from the volume the nozzle will
 * deliver over the whole run — `integratedInflowVolume`, which is the radius,
 * the speed and the timing window — and `includeWholeDomainPressureSupport`
 * reads presence alone. Nothing here is *where* the nozzle is or *which way* it
 * points, because neither changes what has to be allocated. Those live in the
 * uniform tier, where `writeParams` already packs them, which is what makes
 * dragging the hose a buffer write instead of a restart.
 *
 * Speed rather than the velocity vector, deliberately: the integrated volume is
 * flow rate times time, and flow rate is area times speed. Turning the hose
 * without slowing it delivers the same water into the same budget.
 */
function inflowBudgetKey(inflow: SceneDescription["fluid"]["inflow"]): string {
  if (!inflow) return "none";
  const v = inflow.velocity_m_s;
  return `${inflow.radius_m}:${Math.hypot(v.x, v.y, v.z)}:${inflow.start_s}:${inflow.end_s}:${inflow.ramp_s}`;
}

/**
 * Whether landing this edit costs the simulation its timeline.
 *
 * An editor commit used to reset unconditionally, so every gesture — including
 * ones the live solver adopts through a single buffer write — zeroed the clock,
 * cleared the diagnostics store and paused transport. That is the difference
 * between an editor with a simulation in it and a simulation you can edit.
 *
 * The rule is the tier boundary and nothing else: a structural or seed-tier
 * difference has to be answered by a rebuild or a re-seed, both of which start
 * again from t=0. Everything left over is a uniform-tier difference, which
 * `applySceneUniforms` adopts on the running solver. Both keys are compared,
 * not just the seed one, because a lattice change is the case where continuing
 * would be worst: the solver would keep running at the old shape.
 */
export function sceneEditRequiresReset(before: SceneDescription, after: SceneDescription, methodId: string): boolean {
  return sceneStructuralKey(before) !== sceneStructuralKey(after)
    || gpuSceneSeedKey(before, methodId) !== gpuSceneSeedKey(after, methodId)
    || rigidAllocationKey(before, methodId) !== rigidAllocationKey(after, methodId);
}

/** Where the nozzle is, which way it points, how far it reaches, and whether its tap is open. */
function inflowAimKey(inflow: SceneDescription["fluid"]["inflow"]): string {
  if (!inflow) return "none";
  const { center_m: c, velocity_m_s: v } = inflow;
  const speed = Math.hypot(v.x, v.y, v.z) || 1;
  return `${c.x},${c.y},${c.z}:${v.x / speed},${v.y / speed},${v.z / speed}:${inflow.length_m}:${inflow.enabled !== false}`;
}

/**
 * Inputs a live solver adopts through `applySceneUniforms` — the scalars no
 * lattice or seed depends on, plus the nozzle's placement and aim, which reach
 * the GPU as params rather than as geometry.
 */
export function gpuSceneUniformKey(scene: SceneDescription): string {
  return `${authoredFluidGeometryKey(scene)}:${scene.fluid.density_kg_m3}:${scene.fluid.dynamicViscosity_Pa_s}:${scene.fluid.surfaceTension_N_m}:${scene.fluid.gravity_m_s2.x}:${scene.fluid.gravity_m_s2.y}:${scene.fluid.gravity_m_s2.z}:${scene.numerics.fixedDt_s}:${scene.numerics.maxDt_s}:${inflowAimKey(scene.fluid.inflow)}:${rigidBodyRosterKey(scene.rigidBodies)}:${refinementRegionKey(scene)}:${solidVoxelPatchesKey(scene.solidVoxels)}:${clothDocumentsKey(scene.cloth)}`;
}

/**
 * The authored refinement regions.
 *
 * Every adaptive method carries these in its live planning-policy tier. Sparse
 * CM12 additionally caches the resolved bounds per resident leaf; changing the
 * authored envelope dirties that cache without changing solver identity.
 */
function refinementRegionKey(scene: SceneDescription): string {
  const regions = scene.fluid.refinementRegions;
  if (!regions || regions.length === 0) return "none";
  return regions
    .map((region) => `${region.rule}@${region.minimumCellSize_cells}-${region.maximumCellSize_cells ?? "auto"}:${region.min_m.x},${region.min_m.y},${region.min_m.z}>${region.max_m.x},${region.max_m.y},${region.max_m.z}`)
    // Region constraints form a spatial envelope; authoring order has no
    // semantic weight and must not provoke a Sparse CM12 rebuild by itself.
    .sort()
    .join("|");
}

/**
 * Content identity for every input that requires a new solver.
 *
 * The uniform tier is deliberately absent: those scalars are adopted by the
 * live solver through `applySceneUniforms`, so editing density or gravity is a
 * uniform write rather than a ~350-pipeline rebuild. A method that does not
 * implement `applySceneUniforms` gets the uniform tier folded back in by
 * `solverKey` below, so it keeps the old rebuild behaviour instead of silently
 * ignoring the edit.
 */
export function gpuSceneSolverKey(scene: SceneDescription, config: SimulationRunConfig): string {
  return `${config.simulationEpoch ?? 0}:${gpuSceneStructuralKey(scene, config)}:${gpuSceneSeedKey(scene, config.methodId)}:${rigidAllocationKey(scene, config.methodId)}`;
}


/**
 * One sphere enclosing every rigid body, for the dry scene's shadow and contact
 * rays to reject against before they read the body array.
 *
 * The centre is the midpoint of the axis-aligned bounds rather than a centroid
 * of positions: a centroid is pulled toward clusters and leaves an outlier body
 * near the rim, which inflates the radius for every other ray in the frame.
 * Returns undefined for an empty scene so the caller publishes "no bodies"
 * instead of a degenerate sphere at the origin.
 */
export function svoDryRigidBounds(bodies: readonly RigidBodyState[], output?: { centre_m: [number, number, number]; radius_m: number }): SvoDryRigidBounds | undefined {
  if (bodies.length === 0) return undefined;
  let lx = Infinity, ly = Infinity, lz = Infinity;
  let hx = -Infinity, hy = -Infinity, hz = -Infinity;
  for (const body of bodies) {
    const radius = rigidAppearanceSkin(body.description)?.radius ?? robotRenderRadius(body) ?? boundingRadius(body);
    const p = body.position_m;
    lx = Math.min(lx, p.x - radius); hx = Math.max(hx, p.x + radius);
    ly = Math.min(ly, p.y - radius); hy = Math.max(hy, p.y + radius);
    lz = Math.min(lz, p.z - radius); hz = Math.max(hz, p.z + radius);
  }
  const x = (lx + hx) / 2, y = (ly + hy) / 2, z = (lz + hz) / 2;
  let radius = 0;
  for (const body of bodies) {
    const p = body.position_m;
    radius = Math.max(radius, Math.hypot(p.x - x, p.y - y, p.z - z)
      + (rigidAppearanceSkin(body.description)?.radius ?? robotRenderRadius(body) ?? boundingRadius(body)));
  }
  const result = output ?? { centre_m: [0, 0, 0] as [number, number, number], radius_m: 0 };
  result.centre_m[0] = x; result.centre_m[1] = y; result.centre_m[2] = z;
  result.radius_m = radius;
  return result;
}

export interface RendererFrameMetrics {
  cpu?: PerformanceTrace;
  /** GPU presentation span when timestamps are available; queue total otherwise. */
  presentation?: PerformanceTrace;
  /** Exclusive GPU completion-frontier partition grouped by stage plug-ins. */
  presentationStages?: PerformanceTrace;
  /** Queue submission through completion, including backlog and callback delivery. */
  presentationQueue?: PerformanceTrace;
  surfaceExtractionCount?: number;
  surfaceExtractionReason?: string;
  context: string;
  methodId: string;
  /** True only when this draw encoded and submitted a presentation command buffer. */
  presentationSubmitted: boolean;
  /** Latest presentation evidence; independent of solver publication authority. */
  waterSurfacePresentation?: WaterSurfacePresentationDiagnostics;
  /** Compute launches encoded in this realm since the previous frame; only while instrumentation is enabled. */
  dispatches?: FrameDispatchCount;
}

/**
 * One solver build, begun by `beginGPUFluidInitialization` and ended by its
 * attachment, its failure or the build that supersedes it. Every way a build
 * stops being wanted — a newer build, a terminal status, device loss, destroy —
 * aborts `abort`, so its continuations check that one signal.
 */
interface SolverBuild {
  readonly serial: number;
  readonly key: string;
  readonly resource: ResourcePluginDefinition;
  readonly abort: AbortController;
  /** The previous solver must be drained and destroyed before this build allocates. */
  drainOwed: boolean;
  /** Resolves (never rejects) once the build attached, failed or was abandoned. */
  settled?: Promise<void>;
}

interface PendingGPUAdvanceCompletion {
  readonly solver: GPUSolverInstance;
  readonly solverGeneration: number;
  readonly submittedTime_s: number;
}

class PendingLiveSvoPresentation {
  private phase: "awaiting-attachment" | "attached" | "submitted" = "awaiting-attachment";

  constructor(
    readonly solver: GPUSolverInstance,
    readonly source: NonNullable<GPUSolverInstance["sparseVoxelSceneSource"]>,
    readonly solverGeneration: number,
    readonly buildSerial: number,
    readonly startedAt_ms: number,
  ) {}

  attach(): boolean {
    if (this.phase !== "awaiting-attachment") return false;
    this.phase = "attached";
    return true;
  }

  submit(): boolean {
    if (this.phase !== "attached") return false;
    this.phase = "submitted";
    return true;
  }

  get attached(): boolean { return this.phase !== "awaiting-attachment"; }
  get submitted(): boolean { return this.phase === "submitted"; }
}

const upscaleShader = /* wgsl */ `
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var sourceSampler: sampler;
struct Out { @builtin(position) position: vec4f, @location(0) uv: vec2f }
@vertex fn vertexMain(@builtin(vertex_index) index: u32) -> Out {
  var positions = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var out: Out; out.position = vec4f(positions[index], 0.0, 1.0); out.uv = positions[index] * 0.5 + 0.5; return out;
}
fn presentSample(uv:vec2f)->vec3f { return textureSampleLevel(source,sourceSampler,uv,0).rgb; }
fn luminance(rgb:vec3f)->f32 { return dot(rgb,vec3f(.299,.587,.114)); }
@fragment fn fragmentMain(input: Out) -> @location(0) vec4f { return textureSample(source, sourceSampler, vec2f(input.uv.x, 1.0-input.uv.y)); }
// Directional FXAA on display-referred colour. Flat regions retain the
// original sample, including highlights and grain within low-contrast stone.
@fragment fn antialiasMain(input: Out) -> @location(0) vec4f {
  let uv=vec2f(input.uv.x,1.0-input.uv.y);
  let px=1.0/vec2f(textureDimensions(source));
  let center=presentSample(uv); let mid=luminance(center);
  let nw=luminance(presentSample(uv-px)); let se=luminance(presentSample(uv+px));
  let ne=luminance(presentSample(uv+vec2f(px.x,-px.y))); let sw=luminance(presentSample(uv+vec2f(-px.x,px.y)));
  let low=min(mid,min(min(nw,ne),min(sw,se))); let high=max(mid,max(max(nw,ne),max(sw,se)));
  if(high-low<max(0.025,high*.09)){ return vec4f(center,1); }
  let grad=vec2f(sw+se-nw-ne,nw+sw-ne-se);
  let reduce=max(.0078125,(nw+ne+sw+se)*.03125);
  let dir=clamp(grad/(min(abs(grad.x),abs(grad.y))+reduce),vec2f(-6),vec2f(6))*px;
  let near=.5*(presentSample(uv-dir/6.0)+presentSample(uv+dir/6.0));
  let wide=near*.5+.25*(presentSample(uv-dir*.5)+presentSample(uv+dir*.5));
  let y=luminance(wide);return vec4f(select(wide,near,y<low||y>high),1);
}
`;

/**
 * Construct the exact sparse dry-scene pipeline selected by the product.
 *
 * Kept outside `FluidLabRenderer` so the default Dawn startup receipt can
 * compile the same program bundle instead of substituting the water renderer.
 */
export function createProductionSparseVoxelDrySceneRenderer(
  device: GPUDevice,
  uniformBuffer: GPUBuffer,
  bodyBuffer: GPUBuffer,
  primaryTraversal: SvoPrimaryTraversalMode,
  primaryWorkMap = false,
  sunlightCacheEnabled = false,
  waterShadowsEnabled = false,
  rasterAo = false,
  optimizationTrials: { specializedDeferredLighting?: boolean; rasterShadowPassReuse?: boolean } = {},
): SparseVoxelDrySceneRenderer {
  if ((primaryTraversal === "raster" || primaryTraversal === "mesh")
    && device.limits.maxColorAttachmentBytesPerSample < FLUID_RASTER_PRIMARY_COLOR_BYTES_PER_SAMPLE) {
    throw new RangeError(
      `Requested SVO raster primary needs maxColorAttachmentBytesPerSample >= ${FLUID_RASTER_PRIMARY_COLOR_BYTES_PER_SAMPLE}; device exposes ${device.limits.maxColorAttachmentBytesPerSample}`,
    );
  }
  if (rasterAo && primaryTraversal !== "mesh") throw new RangeError("Raster + AO preview requires Mesh primary visibility");
  const traversal = primaryTraversal === "raster" || primaryTraversal === "mesh"
    ? "raster-primary" as const : "canonical-parametric" as const;
  const rasterArms = traversal === "raster-primary";
  return new SparseVoxelDrySceneRenderer(
    device,
    uniformBuffer,
    bodyBuffer,
    "rgba16float",
    traversal,
    rasterAo ? "bounds" : "off",
    "split",
    rasterArms && primaryTraversal !== "mesh" ? SVO_SCREEN_SPACE_TERMINATION_CONTRACT.defaultThresholdPixels : 0,
    rasterArms,
    !rasterAo,
    { primaryWorkMap, surfaceMesh: primaryTraversal === "mesh", voxelLightCache: sunlightCacheEnabled && !rasterAo, rasterAo, specializedDeferredLighting: true,
      waterShadows: waterShadowsEnabled, ...optimizationTrials },
  );
}

export class FluidLabRenderer {
  private device?: GPUDevice;
  /** starting → live → failed | lost | disposed; every failure reaches it through `onStatus`. */
  private readonly lifecycle = new RuntimeLifecycle();
  private initializationPromise?: Promise<void>;
  private shutdownPromise?: Promise<void>;
  private context?: GPUCanvasContext;
  private antialiasPipeline?: GPURenderPipeline;
  private upscalePipeline?: GPURenderPipeline;
  private upscaleSampler?: GPUSampler;
  private upscaleBindGroup?: GPUBindGroup;
  private filteredPresentation?: { texture: GPUTexture; view: GPUTextureView; bindings: GPUBindGroup };
  private waterPipeline?: RasterWaterPipeline;
  /**
   * Seams after which the frame's commands so far are submitted, so the GPU starts them while the CPU still records
   * and encodes the rest. The queue runs the same commands in the same order either way. Empty submits the frame
   * whole. A traced frame is always submitted whole.
   */
  frameSubmitSeams: ReadonlySet<RenderFrameStageId> = new Set<RenderFrameStageId>(["surface-extraction", "surface-mesh-draw", "deferred-lighting"]);
  private svoDryScenePipeline?: SparseVoxelDrySceneRenderer;
  private clothSurfaceRenderer?: ClothSurfaceRenderer;
  private clothPresentationKey = "";
  /** The render document the cloth pose was last published into. */
  private clothPublicationScene?: SceneDescription;
  private rigidCutRenderAtlas?:RigidCutRenderAtlas;
  private svoDrySceneSource?: SparseVoxelSceneRenderSource;
  private svoDrySceneData?: SparseVoxelDrySceneData;
  /** The document `svoDrySceneData` was published from, and the parts it was assembled from. */
  private renderPublication?: SvoRenderScenePublication;
  /** Live render publication identity; deliberately independent of solver identity. */
  private renderSceneKey = "";
  private renderSceneStamp = 0;
  private renderSceneRevision = 0;
  private renderSceneTerrainContentStamp?: string;
  private opticsSource?: {scene:SceneDescription; environment:EnvironmentId; sparse:boolean;
    revision:number; terrainStamp?:string; pipeline:RasterWaterPipeline};
  private liveSceneAnimation?: {
    readonly rest: readonly SvoPrimitiveDescriptor[];
    readonly sway: readonly (EnvironmentProxySway | undefined)[];
    readonly swayIndices: readonly number[];
    readonly current: SvoPrimitiveDescriptor[];
    readonly records: Uint32Array<ArrayBuffer>;
    readonly refitPlan: SvoPrimitiveCandidateRefitPlan;
    origin_ms?: number;
  };
  private svoPublicationFailure?: string;
  /** The publication attempt last refused: a frame retries only once its scene, source or pipeline moved. */
  private refusedPublication?: { readonly sceneKey: string; readonly stamp: number; readonly source: unknown; readonly pipeline: unknown };
  private gridOverlayPipeline?: GridOverlayPipeline;
  /** Registered by the running method; core never names an overlay module. */
  private decorationOverlayPipeline?: DecorationOverlay;
  private particleOverlayPipeline?: ParticleOverlay;
  /** Whitewater's accumulation for the water composite (water-aeration.ts): the Motion view's own pass, apart from the overlay's. */
  private aerationOverlay?: ParticleOverlay;
  private particleSurfacePipeline?: ParticleSurface;
  private svoStageOverlay?: SparseVoxelRenderStageOverlay;
  /** Latest decoded trace, and a revision the UI polls instead of a callback. */
  private latestPixelTraceValue?: SvoPixelTrace;
  private pixelTraceRevisionValue = 0;
  /** Identity of the assembled decorations currently uploaded. */
  private decorationGeometryKey = "";
  /**
   * Everything a trace's answer depends on except the camera and the pixel: the
   * scene epoch, the presentation, and the traversal tuning. The revision is what
   * lets a held trace be recognized as describing a frame that no longer exists.
   */
  private pixelTraceSceneKey = "";
  private pixelTraceSceneRevisionValue = 0;
  /** Revision the in-flight probe was encoded under, carried to the trace it produces. */
  private pixelTraceEncodedSceneRevision = 0;
  private pixelTraceSceneRevisionOfTrace = -1;
  /** Last pixel/camera/scene request actually encoded, so a still pointer is free. */
  private pixelTraceEncodedRequestKey = "";
  /** Cadence boundary for transient hover probes; an outstanding pin bypasses it. */
  private pixelTraceEncodedAt_ms = Number.NEGATIVE_INFINITY;
  /** Optional programs compile only after their explicit presentation mode is used. */
  private readonly optionalPipelineTasks = new Map<OptionalRendererPipeline, Promise<void>>();
  /** The sticky failure remains inspectable; a failed pipeline is never silent. */
  private readonly optionalPipelineFailures = new Map<OptionalRendererPipeline, string>();
  /**
   * Primary traversal is fixed when the dry-scene pipeline is built, so the
   * *resolved* mode is recorded here and takes effect by retiring the pipeline:
   * the next `ensureOptionalPipeline` sweep rebuilds against it.
   *
   * Resolved, not requested: `resolveSvoPrimaryTraversal` upgrades the toggle's
   * `raster` to `traced` once the scene emits more proxies than the target has
   * pixels. The resolution is a pure function of the toggle and the scene's
   * scale, so re-running it every frame is stable and only a scale change moves
   * it.
   */
  private requestedPrimaryTraversal: SvoPrimaryTraversalMode =
    DEFAULT_SVO_LIGHTING_OPTIONS.primaryTraversal ?? "mesh";
  /** Whether the rebuilt traced-primary shader publishes its per-pixel counter plane. */
  private requestedPrimaryWorkMap = false;
  private requestedSunlightCache = false;
  private requestedWaterShadows = false;
  private requestedRasterAo = false;
  private presentationTexture?: GPUTexture;
  private presentationTextureKey = "";
  private activeRenderScale = 1;
  private readonly playbackBudget = new PlaybackPixelBudget();
  /** Presentation pixels per CSS pixel: device pixel ratio times render scale. */
  private presentationPixelRatio = 1;
  private uniformBuffer?: GPUBuffer;
  private bodyBuffer?: GPUBuffer;
  private fluidTexture?: GPUTexture;
  /** Dense surface currently bound into presentation pipelines. */
  private attachedSurfaceTexture?: GPUTexture;
  private columnBaseTexture?: GPUTexture;
  private gridCellTexture?: GPUTexture;
  private velocityFallbackTexture?: GPUTexture;
  private pressureSamplesFallbackTexture?: GPUTexture;
  private scalarFallbackTexture?: GPUTexture;
  private gpuFluid?: GPUSolverInstance;
  /** Newest submitted solver time each solver's last presentation carried. */
  private readonly presentedStateTimes = new WeakMap<GPUSolverInstance, number>();
  /** Renderer-owned sparse source for fluid methods that do not publish one. */
  private svoSceneSidecar?: WebGPULiveSvoScene;
  private readonly retiredGPUFluids = new Set<GPUSolverInstance>();
  private gpuFluidKey = "";
  /** The solver build in flight, if any; see `SolverBuild`. */
  private solverBuild?: SolverBuild;
  /** Builds begun; a presentation or re-seed opened under an older count is stale. */
  private solverBuildSerial = 0;
  /**
   * A t=0 reset orphaned the attached solver: the next build must drain the
   * queue and destroy it before allocating, never overlap its allocation.
   * Handed to that build at `beginGPUFluidInitialization`, which pays it or
   * passes it on to the build that supersedes it.
   */
  private resetDrainOwed = false;
  private adapterName = "WebGPU adapter";
  private gpuInfoCallback?: (info: GPUEulerianInfo) => void;
  /** Lens the last published receipt described, so the clearing post fires once. */
  private gpuRigidLoadCallback?: (loads: GPURigidLoad[]) => void;
  private gpuAdvanceCompletedCallback?: (time_s: number) => void;
  private effectiveRendererStatusCallback?: (status: EffectiveRendererStatus) => void;
  private lastEffectiveRendererStatus?: EffectiveRendererStatus;
  private svoPickingAvailable = false;
  private lastSvoPickingBodies: RigidBodyState[] = [];
  /**
   * Rigid poses on their way back to the host, and the two staging buffers they
   * travel in.
   *
   * Two slots and no allocation per frame: the copy rides the presentation
   * encoder that already copies these records into `bodyBuffer`, so publishing
   * them costs the map, not a submit. When both slots are busy the frame simply
   * does not publish — the host's copy is one frame older, which nothing here
   * can tell apart from the frame it is already behind.
   */
  private rigidPoseReadbacks: StagedReadback[] = [];
  private latestRigidBodyPoses: readonly DrawnRigidBodyPose[] = [];
  private latestRigidBodyPoseRevision = 0;
  private dryPosedScene?: SceneDescription;
  private dryPosedTime_s = NaN;
  private dryPosedBodies: readonly RigidBodyState[] = [];

  /** A dry scene's roster at `time_s` with every prescribed pose sampled (dry-rigid-poses.ts); the drawn poses are published once per scene, time and roster. */
  private posePrescribedDryBodies(scene: SceneDescription, bodies: RigidBodyState[], time_s: number): RigidBodyState[] {
    const dry = dryPrescribedRigidPoses(scene, bodies, time_s);
    if (!dry) return bodies;
    if (scene !== this.dryPosedScene || time_s !== this.dryPosedTime_s || bodies !== this.dryPosedBodies) {
      this.dryPosedScene = scene; this.dryPosedTime_s = time_s; this.dryPosedBodies = bodies;
      this.latestRigidBodyPoses = dry.poses;
      publishSceneRigidSurfaces(scene, this.latestRigidBodyPoses);
      this.latestRigidBodyPoseRevision += 1;
    }
    return dry.bodies;
  }
  private svoSourceAvailable = false;
  private svoMaterialsSupported = true;
  private svoLightingSupported = true;
  private svoPipelineAvailable = false;
  private readonly surfaceTuningCache = new SvoSurfaceTuningCache();
  private readonly viewUniformWords = new Float32Array(VIEW_UNIFORM_FLOATS);
  private readonly bodyUploadWords = new Float32Array(GPU_RIGID_BODY_CAPACITY * 16);
  private readonly rigidBoundsScratch: { centre_m: [number, number, number]; radius_m: number } = { centre_m: [0, 0, 0], radius_m: 0 };
  /**
   * Owner range of the object under the editor cursor, for the hover rim.
   *
   * A side channel rather than a `draw` argument for the same reason the
   * selected body is one: hover changes on every pointer move, at a rate that
   * has nothing to do with the frame loop, and it is not part of what the frame
   * is *of*. See dryHoverRim in lib/webgpu-svo-dry-scene.ts.
   */
  private hoverHighlight?: { readonly first: number; readonly last: number };
  private svoRenderDiagnosticsKey = "";
  private gpuPendingBatches = 0;
  private gpuAccountedSubmittedTime_s = 0;
  /** Advances retired by the single presentation fence that follows them. */
  private pendingGPUAdvanceCompletions: PendingGPUAdvanceCompletion[] = [];
  private presentationsInFlight = 0;
  private completedPresentations = 0;
  private simulationRunning = true;
  private gpuFluidGeneration = 0;
  private reportedSimulationPipelineState = "";
  /** True only while both compact t=0 raster sources are attached. */
  /**
   * Water's shadow term. Owned here rather than by the sparse publication: its
   * source is the solver's dense coarse level set, which reaches presentation
   * as a texture and only means signed distance while the global-fine lane is
   * attached. Rebuilt whenever that field or its geometry changes.
   */
  /** A sparse presentation becomes ready only after its first source-matched frame completes. */
  private pendingLiveSvoPresentation?: PendingLiveSvoPresentation;
  private svoPipelineProgress?: { label: string; completed: number; total: number };
  private svoPipelineStartedAt_ms?: number;
  private format?: GPUTextureFormat;
  private presentationContext = "";
  private cpuTraceSampleId = 0;
  private presentationTraceSampleId = 0;
  private presentationTracePending = false;
  private presentationTraceFrameCounter = 0;
  private latestPresentationTrace?: PerformanceTrace;
  private latestPresentationStageTrace?: PerformanceTrace;
  private latestPresentationQueueTrace?: PerformanceTrace;
  /** Polled by the paused viewport; each successful transactional source attach requests one repaint. */
  private pausedPresentationRevision = 0;
  private lensBloomPreparation?: Promise<void>;
  /** CSS viewport supplied by the main thread when this renderer owns an
   * OffscreenCanvas. HTML canvases continue to derive it locally. */
  private workerViewport?: { width: number; height: number; devicePixelRatio: number };

  stopAfterSimulationFailure(error: SimulationFailureError): void {
    this.onStatus({ state: "unavailable", label: error.message, failure: error.failure,
      resource: webGPUPlatformResourcePlugin }, error);
  }

  get presentationRevision(): number { return this.pausedPresentationRevision; }

  constructor(private readonly canvas: HTMLCanvasElement | OffscreenCanvas, private readonly statusCallback: (status: GPUStatus) => void, onGPUInfo?: (info: GPUEulerianInfo) => void, onGPURigidLoads?: (loads: GPURigidLoad[]) => void, onGPUAdvanceCompleted?: (time_s: number) => void, onEffectiveRendererStatus?: (status: EffectiveRendererStatus) => void) { this.gpuInfoCallback = onGPUInfo; this.gpuRigidLoadCallback = onGPURigidLoads; this.gpuAdvanceCompletedCallback = onGPUAdvanceCompleted; this.effectiveRendererStatusCallback = onEffectiveRendererStatus; }

  /** Worker exceptions use the same terminal path as asynchronous GPU failures. */
  stopAfterFailure(error: unknown): void {
    this.onStatus({ state: "unavailable", label: error instanceof Error ? error.message : String(error), failure: error instanceof SimulationFailureError ? error.failure : undefined, resource: webGPUPlatformResourcePlugin }, error);
  }

  /**
   * The one status path, and so the one terminal path: a lost, unavailable or
   * blocked status ends the lifecycle, stops admission and aborts the build in
   * flight. First failure wins; nothing is published once the renderer ended,
   * so no later asynchronous ready event can reopen admission.
   */
  private onStatus(status: GPUStatus, cause?: unknown): void {
    if (!this.lifecycle.open) return;
    if (status.state === "ready") this.lifecycle.ready();
    else if (status.state === "lost") this.lifecycle.lose(status.label);
    else if (status.state === "unavailable" || status.state === "blocked") this.lifecycle.fail(status.label, cause);
    if (!this.lifecycle.open) {
      this.simulationRunning = false;
      this.solverBuild?.abort.abort();
    }
    this.statusCallback(status);
  }


  setViewportSize(width: number, height: number, devicePixelRatio = 1): void {
    this.workerViewport = {
      width: Math.max(1, width),
      height: Math.max(1, height),
      devicePixelRatio: Math.max(0.25, Math.min(2, devicePixelRatio)),
    };
  }

  private publishEffectiveRendererStatus(status: EffectiveRendererStatus) {
    const previous = this.lastEffectiveRendererStatus;
    if (previous?.state === status.state && previous.failureReason === status.failureReason
      && previous.detail === status.detail
      && previous.silhouetteRefinement?.state === status.silhouetteRefinement?.state
      && previous.silhouetteRefinement?.detail === status.silhouetteRefinement?.detail
      && previous.lightingVisibility?.state === status.lightingVisibility?.state
      && previous.lightingVisibility?.fallback === status.lightingVisibility?.fallback
      && previous.lightingVisibility?.detail === status.lightingVisibility?.detail
      && previous.surfaceMesh?.state === status.surfaceMesh?.state
      && previous.surfaceMesh?.detail === status.surfaceMesh?.detail
      && previous.surfaceMesh?.quads === status.surfaceMesh?.quads
      && previous.surfaceMesh?.requiredQuads === status.surfaceMesh?.requiredQuads
      && previous.surfaceMesh?.allocatedBytes === status.surfaceMesh?.allocatedBytes
      && previous.surfaceMesh?.builds === status.surfaceMesh?.builds
      && previous.surfaceMesh?.maximumBytes === status.surfaceMesh?.maximumBytes
      && previous.surfaceMesh?.requirementComplete === status.surfaceMesh?.requirementComplete
      && previous.surfaceMesh?.drawn === status.surfaceMesh?.drawn
      && previous.surfaceMesh?.liveQuads === status.surfaceMesh?.liveQuads
      && previous.terminalCounts?.voxel === status.terminalCounts?.voxel
      && previous.terminalCounts?.planarBoundary === status.terminalCounts?.planarBoundary) return;
    this.lastEffectiveRendererStatus = status;
    this.effectiveRendererStatusCallback?.(status);
  }

  /**
   * Point the dry scene at a different primary traversal. The mode is baked
   * into the pipeline's shader variants and render-pass shape, so switching it
   * retires the current pipeline rather than reconfiguring it; the viewport
   * shows the compile progress it already shows on first attach. A sticky
   * earlier failure is cleared too, because the mode that failed is not the
   * mode being asked for now.
   *
   * The scale is resolved here rather than in the pipeline factory so there is
   * one seam: the factory reads the settled mode, and a scene whose brick count
   * crosses the ceiling retires through the same path the toggle uses.
   */
  private applyPrimaryTraversalRequest(
    requested: SvoPrimaryTraversalMode,
    scale: SvoPrimaryTraversalScale,
    primaryWorkMap = false,
    sunlightCacheEnabled = false,
    waterShadowsEnabled = false,
    rasterAo = false,
  ): void {
    // A primary-work view describes ray traversal, so it cannot silently show
    // an all-zero plane from the proxy-raster primary. The view is an explicit
    // request for the traced diagnostic arm regardless of the normal adaptive
    // traversal choice.
    const resolved = primaryWorkMap ? "traced" : rasterAo ? "mesh" : resolveSvoPrimaryTraversal(requested, scale);
    // Let the in-flight factory publish the request it captured. Keeping its
    // key unchanged makes the next frame retire it if a control changed while
    // compilation was pending, rather than accepting the old bundle as new.
    if (this.optionalPipelineTasks.has("svo-dry-scene")) return;
    if (resolved === this.requestedPrimaryTraversal && primaryWorkMap === this.requestedPrimaryWorkMap
      && sunlightCacheEnabled === this.requestedSunlightCache && waterShadowsEnabled === this.requestedWaterShadows && rasterAo === this.requestedRasterAo) return;
    this.requestedPrimaryTraversal = resolved;
    this.requestedPrimaryWorkMap = primaryWorkMap;
    this.requestedSunlightCache = sunlightCacheEnabled;
    this.requestedWaterShadows = waterShadowsEnabled;
    this.requestedRasterAo = rasterAo;
    this.optionalPipelineFailures.delete("svo-dry-scene");
    const retired = this.svoDryScenePipeline;
    if (!retired) return;
    this.svoDryScenePipeline = undefined;
    this.svoPipelineAvailable = false;
    this.svoPipelineProgress = undefined;
    try { retired.destroy(); } catch { /* Device loss may have invalidated it already. */ }
  }

  private ensureOptionalPipeline<T>(
    key: OptionalRendererPipeline,
    current: T | undefined,
    create: (device: GPUDevice) => T,
    initialize: (pipeline: T) => Promise<void>,
    publish: (pipeline: T) => void,
    destroy: (pipeline: T) => void = () => {},
  ): T | undefined {
    const device = this.device;
    if (current || !device || !this.lifecycle.open || this.optionalPipelineTasks.has(key)) return current;
    let candidate: T;
    try {
      candidate = create(device);
    } catch (error) {
      this.optionalPipelineFailures.set(key, error instanceof Error ? error.message : String(error));
      this.stopAfterFailure(`Render pipeline ${key} failed: ${error instanceof Error ? error.message : String(error)}`);
      if (key === "svo-dry-scene") this.failPendingLiveSvoPresentation(error);
      return undefined;
    }
    const task = initialize(candidate).then(() => {
      if (!this.lifecycle.open || this.device !== device) {
        try { destroy(candidate); } catch { /* Device loss may invalidate resources first. */ }
        return;
      }
      publish(candidate);
      this.optionalPipelineFailures.delete(key);
      this.pausedPresentationRevision += 1;
    }).catch((error: unknown) => {
      try { destroy(candidate); } catch { /* Best-effort cleanup after compile failure. */ }
      if (this.device === device && this.lifecycle.open) {
        this.optionalPipelineFailures.set(key, error instanceof Error ? error.message : String(error));
        this.stopAfterFailure(`Render pipeline ${key} failed: ${error instanceof Error ? error.message : String(error)}`);
        if (key === "svo-dry-scene") this.failPendingLiveSvoPresentation(error);
      }
    }).finally(() => {
      if (this.optionalPipelineTasks.get(key) === task) this.optionalPipelineTasks.delete(key);
    });
    this.optionalPipelineTasks.set(key, task);
    return undefined;
  }

  private reportSvoPipelineProgress(label: string, completed: number, total: number) {
    this.svoPipelineStartedAt_ms ??= performance.now();
    this.svoPipelineProgress = { label, completed, total };
    const pending = this.pendingLiveSvoPresentation;
    this.onStatus({
      state: "initializing", label, phase: "presentation", completed, total,
      startedAt_ms: pending?.startedAt_ms ?? this.svoPipelineStartedAt_ms, kind: "startup", retainingPrevious: false,
      resource: svoPresentationResourcePlugin,
    });
  }

  private reportLiveSvoAttachment() {
    const pending = this.pendingLiveSvoPresentation;
    if (!pending || !this.svoDryScenePipeline || !this.svoSourceAvailable || !pending.attach()) return;
    this.onStatus({
      state: "initializing", label: SVO_PRESENTATION_STARTUP_STAGES[8], phase: "presentation",
      completed: 8, total: SVO_PRESENTATION_STARTUP_STAGES.length, startedAt_ms: pending.startedAt_ms, kind: "startup", retainingPrevious: false,
      resource: svoPresentationResourcePlugin,
    });
  }

  /**
   * The sole solver-to-presentation attachment seam. Publishing a sparse
   * source necessarily opens its source-matched fenced generation; callers
   * cannot attach the source while forgetting the completion lifecycle.
   */
  private attachSparsePresentationSource(
    solver: GPUSolverInstance,
    buildSerial: number,
    startedAt_ms: number,
    source = solver.sparseVoxelSceneSource,
  ): void {
    this.svoDrySceneSource = source;
    this.svoDrySceneData = undefined;
    this.renderSceneKey = "";
    this.renderSceneStamp = 0;
    this.svoDryScenePipeline?.setSource(source);
    this.pendingLiveSvoPresentation = source
      ? new PendingLiveSvoPresentation(
        solver, source, this.gpuFluidGeneration, buildSerial, startedAt_ms)
      : undefined;
    if (!source) return;
    if (this.svoDryScenePipeline) this.reportLiveSvoAttachment();
    else {
      const pipelineProgress = this.svoPipelineProgress ?? {
        label: SVO_PRESENTATION_STARTUP_STAGES[0],
        completed: 0,
        total: SVO_PRESENTATION_STARTUP_STAGES.length,
      };
      this.onStatus({
        state: "initializing", ...pipelineProgress, phase: "presentation", startedAt_ms,
        kind: "startup", retainingPrevious: false, resource: svoPresentationResourcePlugin,
      });
    }
  }

  private failPendingLiveSvoPresentation(error?: unknown) {
    const pending = this.pendingLiveSvoPresentation;
    if (!pending) return;
    this.pendingLiveSvoPresentation = undefined;
    const detail = error instanceof Error && error.message ? `: ${error.message}` : "";
    this.onStatus({ state: "blocked", label: `Sparse garden renderer unavailable${detail}`, resource: svoPresentationResourcePlugin });
  }

  private ensureRequestedOptionalPipelines(requested: readonly OptionalRendererPipeline[]) {
    const wants = new Set(requested);
    if (wants.has("cloth-surface")) this.ensureOptionalPipeline(
      "cloth-surface", this.clothSurfaceRenderer,
      (device) => new ClothSurfaceRenderer(device, this.uniformBuffer!),
      (pipeline) => pipeline.initialize(),
      (pipeline) => { this.clothSurfaceRenderer = pipeline; },
      (pipeline) => pipeline.destroy(),
    );
    // The two technique overlays are the running method's own passes, resolved
    // by registration key. A method that registers nothing under a key compiles
    // nothing for it: the pass could only ever read a compact debug source that
    // method does not publish, so the absence is the answer rather than a gap.
    if (wants.has("grid-overlay")) this.ensureOptionalPipeline(
      "grid-overlay", this.gridOverlayPipeline,
      (device) => new GridOverlayPipeline(device, this.format!, this.uniformBuffer!, this.bodyBuffer!),
      (pipeline) => pipeline.initialize(),
      (pipeline) => { this.gridOverlayPipeline = pipeline; this.updateRenderSources(); },
      (pipeline) => pipeline.destroy(),
    );
    if (wants.has("svo-stage-overlay")) this.ensureOptionalPipeline(
      "svo-stage-overlay", this.svoStageOverlay,
      (device) => new SparseVoxelRenderStageOverlay(device, this.format!),
      (pipeline) => pipeline.initialize(),
      (pipeline) => { this.svoStageOverlay = pipeline; },
      (pipeline) => pipeline.destroy(),
    );
    if (wants.has("svo-dry-scene")) this.ensureOptionalPipeline(
      "svo-dry-scene", this.svoDryScenePipeline,
      // Relight already pays a full-resolution material/BRDF pass. Primary
      // traversal is isolated and encoded on every frame so its cost remains
      // visible under paused and stationary cameras.
      // Canonical-parametric removes the wide/canonical hybrid cursor and was
      // revalidated against split full-res relighting: 12.55 ms versus
      // 22.10-23.60 ms hybrid at 660x662 with identical output hashes.
      // Raster-primary replaces the full-screen traversal megakernel with a
      // rasterized brick-proxy pass: 4.89 ms of GPU against the megakernel's
      // 26.95 ms for primary visibility at 1500x1500 garden, whole frame
      // 49.62 -> 29.01 ms. It needs four depth-tested colour planes; a request
      // that the device cannot honor fails through the optional-pipeline
      // diagnostic instead of silently selecting another traversal.
      //
      // Which of the two this frame gets is `resolveSvoPrimaryTraversal`'s
      // answer, already settled into `requestedPrimaryTraversal`: the proxy
      // raster is an area law and inverts against the megakernel once the scene
      // emits more proxies than the target has pixels.
      (device) => createProductionSparseVoxelDrySceneRenderer(
        device, this.uniformBuffer!, this.bodyBuffer!, this.requestedPrimaryTraversal,
        this.requestedPrimaryWorkMap, this.requestedSunlightCache, this.requestedWaterShadows, this.requestedRasterAo,
      ),
      (pipeline) => pipeline.initialize((label, completed, total) => this.reportSvoPipelineProgress(label, completed, total)),
      (pipeline) => {
        this.svoDryScenePipeline = pipeline;
        this.svoPipelineAvailable = true;
        pipeline.setSource(this.svoDrySceneSource);
        if (this.svoDrySceneData) pipeline.publishScene(this.svoDrySceneData);
        if (this.presentationTexture) pipeline.ensureSize(this.presentationTexture.width, this.presentationTexture.height);
        this.reportLiveSvoAttachment();
      },
      (pipeline) => pipeline.destroy(),
    );
    if (wants.has("decoration-overlay")) this.ensureOptionalPipeline(
      "decoration-overlay", this.decorationOverlayPipeline,
      (device) => new DecorationOverlay(device, this.format!),
      (pipeline) => pipeline.initialize(),
      (pipeline) => { this.decorationOverlayPipeline = pipeline; },
      (pipeline) => pipeline.destroy(),
    );
    if (wants.has("particle-overlay")) this.ensureOptionalPipeline(
      "particle-overlay", this.particleOverlayPipeline,
      (device) => new ParticleOverlay(device, this.format!),
      (pipeline) => pipeline.initialize(),
      (pipeline) => {
        this.particleOverlayPipeline = pipeline;
        pipeline.setSource(this.gpuFluid?.particleSource);
      },
      (pipeline) => pipeline.destroy(),
    );
    // Not a presentation request: shaded water lights whitewater wherever the solver publishes its measure.
    if (waterAeration() && this.gpuFluid?.particleSource?.motionEnergy) this.ensureOptionalPipeline(
      "water-aeration", this.aerationOverlay,
      (device) => new ParticleOverlay(device, this.format!),
      (pipeline) => pipeline.initialize(),
      (pipeline) => { this.aerationOverlay = pipeline; },
      (pipeline) => pipeline.destroy(),
    );
    if (wants.has("particle-surface")) this.ensureOptionalPipeline(
      "particle-surface", this.particleSurfacePipeline,
      (device) => new ParticleSurface(device),
      (pipeline) => pipeline.initialize(),
      (pipeline) => { this.particleSurfacePipeline = pipeline; },
      (pipeline) => pipeline.destroy(),
    );

  }

  /**
   * The poses the last published frame was drawn with, in roster order.
   *
   * The host roster the simulation hands to `draw` is a command channel: the
   * solver owns rigid motion once a run starts and never writes back, so a body
   * that has fallen, floated or been shoved by the water is *drawn* from GPU
   * state while the host copy still says where it was last told to be. Anything
   * the user points at — the hover chip, the selection's gizmo, the throw that a
   * press opens — has to agree with the image, so it reads this instead.
   */
  get rigidBodyPoses(): readonly DrawnRigidBodyPose[] { return this.latestRigidBodyPoses; }
  /** Bumped once per published readback, so consumers can skip unchanged frames. */
  get rigidBodyPoseRevision(): number { return this.latestRigidBodyPoseRevision; }

  /** Queue this frame's pose copy into a free staging slot, if there is one. */
  private encodeRigidBodyPoseReadback(encoder: GPUCommandEncoder, source: GPUBuffer) {
    if (this.rigidPoseReadbacks.length === 0 && this.device) {
      this.rigidPoseReadbacks = [0, 1].map((index) => new StagedReadback(this.device!, {
        label: `Rigid pose readback ${index + 1}/2`, size: GPU_RIGID_RENDER_BYTES,
      }));
    }
    const readback = this.rigidPoseReadbacks.find((candidate) => candidate.idle);
    readback?.encode(encoder, (encoder, staging) => encoder.copyBufferToBuffer(source, 0, staging, 0, GPU_RIGID_RENDER_BYTES));
    return readback;
  }

  /**
   * Publish the copy once the queue has run, named by the ids of the roster the
   * frame was drawn with.
   *
   * Names, not slots: the readback lands a frame or two later, and by then a
   * body may have been added or removed. Index `2` would then be a different
   * object than the one whose pose was copied, which is a gizmo drawn around the
   * wrong crate for as long as it takes the next readback to land.
   */
  private rigidPoseSubmitted=0;
  private rigidPoseAccepted=0;
  private publishRigidBodyPoses(readback: StagedReadback, ids: readonly string[],scene:SceneDescription) {
    const ticket=++this.rigidPoseSubmitted,stamp=this.renderSceneStamp;
    void readback.read((bytes) => decodeGPURigidBodyPoses(new Float32Array(bytes), ids.length)).then((poses) => {
      // A stale device's frame must not overwrite the live one's poses.
      if (!poses || !this.lifecycle.open||stamp!==this.renderSceneStamp||ticket<this.rigidPoseAccepted) return;
      this.rigidPoseAccepted=ticket;
      this.latestRigidBodyPoses = poses.map((pose, index) => ({ id: ids[index], ...pose }));
      publishSceneRigidSurfaces(scene,this.latestRigidBodyPoses);
      this.latestRigidBodyPoseRevision += 1;
    }, () => { /* Device loss: the host keeps the last poses. */ });
  }

  /** Resolve a click against live GPU poses without restoring a CPU pose mirror. */
  async pickRigidBody(
    origin: RigidBodyState["position_m"],
    direction: RigidBodyState["position_m"],
    screen?: { normalizedX: number; normalizedY: number },
  ) {
    if (this.svoPickingAvailable && screen && this.svoDryScenePipeline) {
      const bodies = this.lastSvoPickingBodies, pipeline = this.svoDryScenePipeline;
      // The surface point comes from the drawn frame, so the centre it is
      // measured against has to come from the same place. `bodies` is the host
      // roster the frame was submitted with, and the solver has been moving
      // those bodies on its own ever since — a settled crate is metres from
      // where that roster says. Both readbacks are issued together so asking
      // costs no extra latency on the press.
      const [picked, poses] = await Promise.all([
        pipeline.pickGBuffer(
          screen.normalizedX, screen.normalizedY,
          [origin.x, origin.y, origin.z], [direction.x, direction.y, direction.z], bodies.length,
        ),
        this.gpuFluid?.readRigidBodyPoses?.(),
      ]);
      if (!this.svoPickingAvailable || this.svoDryScenePipeline !== pipeline || picked.status !== "hit") return undefined;
      const hitBody = bodies[picked.bodyIndex];
      if (!hitBody) return undefined;
      const bodyIndex = bodies.findIndex(body => body.description.id === rigidControlOwnerId(hitBody.description));
      const body = bodies[bodyIndex];
      if (!body) return undefined;
      const live = poses?.[bodyIndex];
      return {
        bodyIndex,
        distance_m: picked.depth_m,
        position_m: live?.position_m ?? body.position_m,
        orientation: live?.orientation ?? body.orientation,
        surfacePosition_m: { x: picked.position_m[0], y: picked.position_m[1], z: picked.position_m[2] },
        materialId: picked.materialId,
        localTopologyGeneration: picked.localTopologyGeneration,
      };
    }
    const fluid=this.gpuFluid,generation=this.gpuFluidGeneration;
    if(!fluid?.pickRigidBody||!this.lifecycle.open)return undefined;
    const picked=await fluid.pickRigidBody(origin,direction);
    return this.gpuFluid===fluid&&this.gpuFluidGeneration===generation?picked:undefined;
  }

  /**
   * Read the cloth pose back now and publish it into the drawn document: a
   * press that picks, or an edit, asks for it. The pose is never read back on
   * the step cadence.
   */
  async readClothPose(): Promise<void> {
    const fluid = this.gpuFluid, scene = this.clothPublicationScene;
    if (!fluid?.readClothPose || !this.lifecycle.open) return;
    await fluid.readClothPose();
    const surfaces = fluid.clothSurfaces ?? [];
    if (this.gpuFluid === fluid && scene && surfaces.length) publishSceneClothSurfaces(scene, surfaces);
  }

  /** The viewport's cloth grab (`ClothGrab`), handed to the cloth system as input to its next step; false when not held. */
  setClothGrab(grab: import("../cloth/types").ClothGrab | null): boolean {
    if (!this.lifecycle.open) return false;
    return this.gpuFluid?.setClothGrab?.(grab) ?? false;
  }

  /* ----------------------------------------------------------------------- */
  /* Live pixel trace                                                        */
  /* ----------------------------------------------------------------------- */

  /**
   * Latest decoded trace and a revision counter. The UI polls the revision from
   * its animation frame rather than being called back, so a trace arriving while
   * React is mid-render can never tear a frame.
   */
  get latestPixelTrace(): SvoPixelTrace | undefined { return this.latestPixelTraceValue; }
  get pixelTraceRevision(): number { return this.pixelTraceRevisionValue; }
  get pixelTraceAvailable(): boolean { return Boolean(this.svoDryScenePipeline?.pixelTraceReady); }

  /**
   * Why the diagnostic is or is not showing anything.
   *
   * Without this the HUD cannot tell "you have not moved the pointer yet" from
   * "the live sparse frame failed closed, so there is no traversal to trace" —
   * and both look like a broken pointer.
   */
  get pixelTraceStatus(): PixelTraceStatus {
    if (this.svoDryScenePipeline?.pixelTraceUnsupported) return "unsupported";
    // svoPickingAvailable is exactly "the sparse dry scene encoded this frame",
    // which is the same condition the probe needs to have anything to walk.
    if (!this.svoPickingAvailable) return "path-inactive";
    if (this.svoDryScenePipeline?.pixelTraceCompiling) return "compiling";
    if (!this.latestPixelTraceValue) return "waiting";
    return "live";
  }

  /**
   * True when the newest decoded trace answers the pixel currently requested.
   *
   * Click-to-pin waits for this instead of freezing whatever is already drawn:
   * the readback runs a frame behind its request, so the trace on screen at the
   * instant of a click generally belongs to a neighbouring pixel.
   */
  get pixelTraceAnswersRequest(): boolean {
    const trace = this.latestPixelTraceValue;
    const requested = this.svoDryScenePipeline?.pixelTraceRequestedPixel;
    if (!trace || !requested) return false;
    return trace.pixel[0] === requested[0] && trace.pixel[1] === requested[1];
  }

  /**
   * True when the held trace describes a scene the renderer has moved on from —
   * a republished topology, another light, a different shadow or cone budget.
   *
   * A live trace clears this by itself on the next frame. A pinned one remains
   * a frozen snapshot and is labelled stale after the scene advances.
   */
  get pixelTraceStale(): boolean {
    if (!this.latestPixelTraceValue) return false;
    return this.pixelTraceSceneRevisionOfTrace !== this.pixelTraceSceneRevisionValue;
  }

  private pumpPixelTraceReadback(): void {
    const pipeline = this.svoDryScenePipeline;
    // One read per encoded probe: the pipeline's readback says whether one waits.
    if (!pipeline?.pixelTraceCopied) return;
    const encodedSceneRevision = this.pixelTraceEncodedSceneRevision;
    void pipeline.readPixelTrace().then((trace) => {
      if (!this.lifecycle.open || this.svoDryScenePipeline !== pipeline || !trace) return;
      this.latestPixelTraceValue = trace;
      // The trace answers the scene it was encoded against, not the one that
      // happens to be current when its readback resolves.
      this.pixelTraceSceneRevisionOfTrace = encodedSceneRevision;
      this.pixelTraceRevisionValue += 1;
    }).catch(() => { /* A superseded or unmapped readback is not a frame error. */ });
  }

  /**
   * Draw every decoration this frame's selections produce, in one call.
   *
   * The renderer does not know what any of them are. It supplies the lattice,
   * the selections and which ids are on; `assembleDecorations` asks each pass's
   * declaration whether it can draw any of them and merges what comes back. A
   * frame holding both a traced ray and a picked cell therefore costs the same
   * one upload and one draw as either alone.
   *
   * The assembled key is the drawn content, not a revision counter, so orbiting
   * a frozen selection or holding the pointer still re-uploads nothing — which
   * matters because the cell gather re-runs every frame regardless.
   */
  private encodeDecorationOverlay(
    encoder: GPUCommandEncoder,
    basis: ReturnType<typeof cameraBasis>,
    tanHalfFov: number,
    scene: SceneDescription,
    pixelTrace: PixelTraceConfig | undefined,
  ): boolean {
    const overlay = this.decorationOverlayPipeline;
    if (!overlay?.ready || !this.presentationTexture) return false;
    const vesselOutline = buildVesselOutlineGeometry(scene);
    const subjects: unknown[] = [];
    if (pixelTrace && this.latestPixelTraceValue) subjects.push(this.latestPixelTraceValue);
    if (subjects.length === 0 && !vesselOutline) {
      if (this.decorationGeometryKey !== "") { overlay.clear(); this.decorationGeometryKey = ""; }
      return false;
    }
    const enabledIds = new Set<string>([
      ...(pixelTrace?.layers ?? []).map((layer) => `svo-traversal/${layer}`),
    ]);
    const assemblyOptions: AssembleDecorationsOptions = {
      definitions: VISUALIZATION_CATALOG,
      subjects,
      // Both producers place work through this lattice; the ray probe's records
      // are already world metres and bypass it by appending directly.
      space: containerDecorationSpace(
        [1, 1, 1] as readonly [number, number, number],
        [scene.container.width_m, scene.container.height_m, scene.container.depth_m],
      ),
      emphasis: "selected",
      widthScale: pixelTrace?.widthScale,
      enabled: (definition) => enabledIds.has(definition.id),
    };
    // Resolve plug-in identity before running any builder. A pinned ray's
    // reveal and the camera still change frame uniforms, but its recorded work
    // does not; rebuilding all fifteen layer geometries merely to rediscover
    // the same key was the sustained CPU half of the inspection slowdown.
    const assemblyKey = decorationAssemblyKey(assemblyOptions);
    const geometryKey = `${vesselOutline?.key ?? "no-vessel"}|${assemblyKey}`;
    if (geometryKey !== this.decorationGeometryKey) {
      const assembled = assembleDecorations(assemblyOptions);
      const builder = new DecorationBuilder(containerDecorationSpace([1, 1, 1],
        [scene.container.width_m, scene.container.height_m, scene.container.depth_m]));
      if (vesselOutline) {
        builder.append(vesselOutline.geometry.segments,
          vesselOutline.geometry.segmentCount);
      }
      builder.append(assembled.geometry.segments, assembled.geometry.segmentCount);
      const geometry = builder.finish();
      overlay.setGeometry(geometry);
      this.decorationGeometryKey = geometryKey;
    }
    const width = this.presentationTexture.width, height = this.presentationTexture.height;
    overlay.encode(encoder, this.cachedTextureView(this.presentationTexture), this.pixelTraceSceneDepthView(), {
      camera: {
        position_m: [basis.position.x, basis.position.y, basis.position.z],
        forward: [basis.forward.x, basis.forward.y, basis.forward.z],
        right: [basis.right.x, basis.right.y, basis.right.z],
        up: [basis.up.x, basis.up.y, basis.up.z],
        tanHalfFov,
        aspect: viewportAspect(width, height),
      },
      viewportWidth: width,
      viewportHeight: height,
      // Only the ray probe's work is a sequence, so only it has a sweep to
      // reveal; everything else is emitted at order zero and always drawn.
      reveal: pixelTrace?.reveal ?? 1,
      occludedAlpha: pixelTrace?.occludedAlpha ?? (vesselOutline ? 0.18 : undefined),
      depthNear_m: SVO_DRY_SCENE_REVERSED_Z_NEAR_M,
    });
    return true;
  }

  /** Stable views: a fresh view object every frame would rebuild bind groups. */
  private readonly cachedTextureViews = new WeakMap<GPUTexture, GPUTextureView>();

  private cachedTextureView(texture: GPUTexture): GPUTextureView {
    const existing = this.cachedTextureViews.get(texture);
    if (existing) return existing;
    const view = texture.createView();
    this.cachedTextureViews.set(texture, view);
    return view;
  }

  /**
   * Scene depth for the overlay's occlusion ghosting. Absent while the sparse
   * G-buffer has not been published, which simply draws the trace unghosted.
   */
  private pixelTraceSceneDepthView(): GPUTextureView | undefined {
    const depth = this.svoDryScenePipeline?.gBufferTextures?.hardwareDepth;
    return depth ? this.cachedTextureView(depth) : undefined;
  }

  initialize(): Promise<void> {
    const phase = this.lifecycle.phase;
    if (phase.kind === "failed") return Promise.reject(phase.cause instanceof SimulationFailureError ? phase.cause : new Error(phase.reason));
    if (phase.kind === "lost") return Promise.reject(new Error(phase.reason));
    if (phase.kind === "disposed") return Promise.resolve();
    if (this.initializationPromise) return this.initializationPromise;
    const task = this.initializeInternal();
    const pending = task.finally(() => {
      if (this.initializationPromise === pending) this.initializationPromise = undefined;
    });
    this.initializationPromise = pending;
    return this.initializationPromise;
  }

  private async initializeInternal(): Promise<void> {
    const startedAt_ms=performance.now();
    const progress=(label:string,completed:number,total=4,phase="renderer")=>this.onStatus({state:"initializing",label,phase,completed,total,startedAt_ms,resource:webGPUPlatformResourcePlugin});
    // UI-only browser automation must be safe even if a caller accidentally
    // invokes initialize(): return before navigator.gpu or solver creation.
    if (typeof location !== "undefined" && new URLSearchParams(location.search).get("gpu") === "off") {
      this.onStatus({ state: "unavailable", label: "WebGPU disabled by gpu=off (UI-only mode)", resource: webGPUPlatformResourcePlugin });
      return;
    }
    progress("Requesting WebGPU adapter",0);
    if (!("gpu" in navigator)) {
      this.onStatus({ state: "unavailable", label: "WebGPU is not available in this browser", resource: webGPUPlatformResourcePlugin });
      return;
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!this.lifecycle.open) return;
    if (!adapter) {
      this.onStatus({ state: "unavailable", label: "The browser did not provide a WebGPU adapter; no scene resources were allocated. If WebGPU worked earlier, check the browser GPU diagnostics for a GPU reset or blocked access.", resource: webGPUPlatformResourcePlugin });
      return;
    }
    progress("Requesting GPU device",1);
    const requiredFeatures = fluidExecutionDeviceFeatures(adapter.features);
    const requiredLimits = requiredFluidDeviceLimits(adapter.limits);
    const rawDevice = await adapter.requestDevice({ requiredFeatures, requiredLimits });
    if (!this.lifecycle.open) { rawDevice.destroy(); return; }
    observeGPUQueue(rawDevice.queue);
    const context = this.canvas.getContext("webgpu") as GPUCanvasContext | null;
    if (!context) {
      rawDevice.destroy();
      this.onStatus({ state: "unavailable", label: "WebGPU canvas context could not be created", resource: webGPUPlatformResourcePlugin });
      return;
    }
    const device = managedGPUDevice(rawDevice);
    this.device = device;
    this.context = context;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    device.addEventListener("uncapturederror", (event) => {
      if (!this.lifecycle.open || this.device !== device) return;
      const label = `WebGPU validation failed: ${event.error.message}`;
      console.error(label);
      this.onStatus({ state: "unavailable", label, resource: webGPUPlatformResourcePlugin });
    });
    void device.lost.then((info) => {
      // Loss after the renderer ended is the teardown's own: `destroy` releases.
      if (!this.lifecycle.open || this.device !== device) return;
      const compilation = gpuCompilationManagerFor(device).snapshot();
      const pendingBatches = this.gpuPendingBatches;
      const duringCompilation = compilation.state === "compiling" && compilation.progress
        ? ` while compiling ${compilation.progress.label}` : "";
      const diagnostics = { reason: info.reason, message: info.message,
        compilation, pendingBatches, initializingScene: Boolean(this.solverBuild),
        recentCompilations: gpuCompilationManagerFor(device).compilationTimings().slice(-12),
        allocatedSolverBytes: this.gpuFluid?.info.allocatedBytes };
      console.error("GPU device lost", diagnostics);
      invalidateGPUCompilationManager(device, info.message || info.reason);
      const fluid = this.gpuFluid;
      const sidecar = this.svoSceneSidecar;
      this.gpuFluid = undefined;
      this.svoSceneSidecar = undefined;

      this.pendingLiveSvoPresentation = undefined;
      this.gpuFluidKey = "";
      this.attachedStructuralKey = "";
      // A solver build pending on the lost device must never attach after
      // recovery: its resources belong to the dead device and any bind group
      // mixing them with the replacement device fails validation.
      this.solverBuild?.abort.abort();
      this.solverBuild = undefined;
      this.resetGPUQueueTracking();
      this.gpuFluidGeneration += 1;
      try { fluid?.destroy(); } catch { /* Resources may already be invalid after device loss. */ }
      try { sidecar?.destroy(); } catch { /* Resources may already be invalid after device loss. */ }
      // Breadcrumbs for hang diagnosis: the last known solver state narrows a
      // watchdog reset down to a stage without needing a reproduction.
      if (fluid) console.error("GPU device lost mid-simulation", { reason: info.reason, message: info.message, submittedTime_s: fluid.info.submittedTime_s, completedTime_s: fluid.info.completedTime_s, pendingBatches, encodedSteps: fluid.info.encodedSteps, physicsTrace: fluid.info.physicsTrace });
      this.onStatus({ state: "lost", label: `GPU device lost${duringCompilation}: ${info.message || info.reason}`, diagnostics, resource: webGPUPlatformResourcePlugin });
      // Device loss is terminal. A new session requires an explicit reload.
    }).catch((error: unknown) => {
      if (this.lifecycle.open) console.error("Unable to observe WebGPU device loss", error);
    });
    // GPUCanvasContext performs an implementation-level GPUDevice brand check;
    // the managed capability is intentionally a Proxy and cannot cross this
    // native boundary. Only the raw device is exposed here. Resource owners
    // continue to receive the compilation-gated device above.
    context.configure({ device: rawDevice, format: this.format, alphaMode: "opaque" });

    progress("Compiling presentation upscale",2);
    const upscaleModule=device.createShaderModule({label:"Presentation upscale shader",code:upscaleShader});
    const presentLayout = device.createPipelineLayout({ bindGroupLayouts: [device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
    ] })] });
    const upscalePipeline=await device.createRenderPipelineAsync({label:"Presentation upscale",layout:presentLayout,vertex:{module:upscaleModule,entryPoint:"vertexMain"},fragment:{module:upscaleModule,entryPoint:"fragmentMain",targets:[{format:this.format}]},primitive:{topology:"triangle-list"}});
    if (!this.lifecycle.open || this.device !== device) return;
    this.antialiasPipeline=await device.createRenderPipelineAsync({label:"Presentation edge antialiasing",
      layout:presentLayout,
      vertex:{module:upscaleModule,entryPoint:"vertexMain"},
      fragment:{module:upscaleModule,entryPoint:"antialiasMain",targets:[{format:this.format}]},primitive:{topology:"triangle-list"}});
    if (!this.lifecycle.open || this.device !== device) return;
    this.upscalePipeline=upscalePipeline;
    this.upscaleSampler=device.createSampler({magFilter:"linear",minFilter:"linear"});
    this.uniformBuffer = device.createBuffer({ label: "Fluid Lab view uniforms", size: VIEW_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.bodyBuffer = device.createBuffer({ label: "Fluid Lab rigid bodies", size: GPU_RIGID_BODY_CAPACITY * 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.fluidTexture = device.createTexture({ size: [1, 1, 1], dimension: "3d", format: "r8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    this.columnBaseTexture = device.createTexture({ label: "Uniform-grid tall-cell fallback", size: [1, 1], format: "r32float", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    this.gridCellTexture = device.createTexture({ label: "Uniform-grid adaptive-cell fallback", size: [1, 1, 1], dimension: "3d", format: "rg32uint", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    this.velocityFallbackTexture = device.createTexture({ label: "Overlay velocity fallback", size: [1, 1, 1], dimension: "3d", format: "rgba32float", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    this.pressureSamplesFallbackTexture = device.createTexture({ label: "Overlay pressure-sample fallback", size: [1, 1, 1], dimension: "3d", format: "rgba32uint", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    this.scalarFallbackTexture = device.createTexture({ label: "Overlay scalar fallback", size: [1, 1, 1], dimension: "3d", format: "r32float", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    const waterPipeline = new RasterWaterPipeline(device, this.format, this.uniformBuffer, this.bodyBuffer);
    try {
      progress("Compiling raster water pipelines",3);
      await waterPipeline.initialize(
        (label,completed,total)=>progress(label,completed,total,"water-renderer"),
      );
    } catch (error) {
      waterPipeline.destroy();
      throw error;
    }
    if (!this.lifecycle.open || this.device !== device) { waterPipeline.destroy(); return; }
    this.waterPipeline = waterPipeline;
    this.updateRenderSources();

    const info = (adapter as GPUAdapter & { info?: GPUAdapterInfo }).info;
    this.adapterName = info ? [info.vendor, info.architecture].filter(Boolean).join(" · ") || "WebGPU adapter" : "WebGPU adapter";
    progress("Renderer ready; preparing solver",4);
    this.onStatus({ state: "ready", label: "WebGPU renderer ready", adapter: this.adapterName, resource: webGPUPlatformResourcePlugin });
  }

  private updateRenderSources(texture = this.fluidTexture, columnSource?: GPUTexture, gridCells = this.gridCellTexture, velocity = this.velocityFallbackTexture, pressureSamples = this.pressureSamplesFallbackTexture, divergence = this.scalarFallbackTexture, pressure = this.scalarFallbackTexture, density = this.scalarFallbackTexture) {
    const columnBases = columnSource ?? this.columnBaseTexture;
    if (!this.device || !this.lifecycle.open || !texture || !columnBases || !gridCells || !velocity || !pressureSamples || !divergence || !pressure || !density) return;
    this.attachedSurfaceTexture = texture;
    this.waterPipeline?.setVolume(texture, this.gpuFluid?.denseLevelSetVolumeSource);
    this.waterPipeline?.setFluidDomain(this.gpuFluid?.fluidDomain);
    this.gridOverlayPipeline?.setDenseLevelSetVolumeSource(this.gpuFluid?.denseLevelSetVolumeSource);
    this.gridOverlayPipeline?.setVolume(texture, columnBases, gridCells, velocity, pressureSamples, divergence, pressure, density);

  }

  private solverKey(scene:SceneDescription,config:SimulationRunConfig,presentationMode:ScenePresentationMode){
    return `${gpuSceneSolverKey(scene,config)}:presentation-${presentationMode}`
      + (presentationMode === "full-scene" ? `:scenery-${sceneryConstructionKey(scene)}:contours-${config.values.svoMeshContours === true}${config.values.svoMeshDualContouring === true ? ":dual-contouring" : ""}${config.values.svoMeshDualMarchingCubes === true ? ":dual-marching-cubes" : ""}`
        + `:derived-radiance-${config.values.svoDerivedRadiance !== false}`
        + `:solid-surface-${JSON.stringify(scene.solidSurface ?? null)}`
        + `:refinement-${String(config.values.svoEnvironmentRefinementDepth ?? 0)}/${String(config.values.svoEnvironmentBrickRefinementLevels ?? "")}/${config.values.svoEnvironmentPlanarRefinementExemption === true}/backdrop-${String(config.values.svoBackdropRefinedRings ?? 0)}` : "");
  }
  private attachedSolverDocumentKey = "";
  /** Presentation policy used to construct the attached solver/sidecar pair. */
  private attachedPresentationMode: ScenePresentationMode = "full-scene";
  /** Scalars already adopted by the live solver; empty until one is attached. */
  private appliedSceneUniformKey="";
  private reseedInFlight=false;

  /**
   * Attempt a warm re-seed of the live solver. Only legal when the structural
   * tier is unchanged — a different lattice or method has to be built, not
   * re-seeded. Returns true when an attempt is under way, in which case the
   * caller must skip this frame; the attempt either promotes the solver to the
   * new key or leaves the ordinary rebuild to run on a later frame.
   */
  private tryReseedGPUFluid(scene:SceneDescription,config:SimulationRunConfig,key:string,presentationMode:ScenePresentationMode):boolean{
    const solver=this.gpuFluid;
    if(!solver?.reseed||this.reseedInFlight)return false;
    if(gpuSceneStructuralKey(scene,config)!==this.attachedStructuralKey)return false;
    const generation=this.gpuFluidGeneration,buildSerial=this.solverBuildSerial;
    this.reseedInFlight=true;
    const resource=getMethod(config.methodId).resource;
    this.onStatus({state:"initializing",label:"Re-seeding fenced t=0 solver authority",phase:"warmup",completed:0,total:1,startedAt_ms:performance.now(),kind:"rebuild",retainingPrevious:false,resource});
    void solver.reseed(scene).then((reseeded)=>{
      // Anything that replaced or invalidated the solver mid-flight wins.
      if(!this.lifecycle.open||this.gpuFluid!==solver||this.gpuFluidGeneration!==generation
        ||this.solverBuildSerial!==buildSerial)return;
      if(!reseeded){this.beginGPUFluidInitialization(scene,config,key,presentationMode);return;}
      // The solver now belongs to the new timeline; no build owes it a drain.
      this.resetDrainOwed=false;
      this.attachedSolverDocumentKey = gpuSceneSolverKey(scene, config);
      this.gpuFluidKey=key;this.appliedSceneUniformKey=gpuSceneUniformKey(scene);this.resetGPUQueueTracking();
      // Re-seeding can retain both texture identity and surface revision zero.
      // The retained mesh still belongs to the previous seed in that case.
      this.waterPipeline?.invalidateSurface();
      if(presentationMode === "full-scene")this.attachSparsePresentationSource(
        solver,buildSerial,performance.now(),solver.sparseVoxelSceneSource);
      solver.info.simulationEpoch = config.simulationEpoch ?? 0;
      solver.info.initialRasterSurfaceReady=true;
      solver.info.initialRasterSurfaceState="gpu-authoritative";
      solver.info.initialRasterSurfaceDiagnostic="Direct solver field attached after re-seed";
      this.gpuInfoCallback?.({...solver.info});
      this.onStatus({state:"ready",label:"Re-seeded solver ready",adapter:this.adapterName,resource});
    }).catch(()=>{
      if(this.lifecycle.open&&this.gpuFluid===solver&&this.gpuFluidGeneration===generation
        &&this.solverBuildSerial===buildSerial)this.beginGPUFluidInitialization(scene,config,key,presentationMode);
    }).finally(()=>{
      this.reseedInFlight=false;
      // Both success and failure need another paused draw: success submits the
      // t=0 raster fence; failure falls through to the full rebuild path.
      if(this.lifecycle.open)this.pausedPresentationRevision+=1;
    });
    return true;
  }
  /** Structural identity of the attached solver, gating warm re-seeds. */
  private attachedStructuralKey="";

  private resetGPUQueueTracking() {
    this.gpuPendingBatches = 0;
    this.gpuAccountedSubmittedTime_s = 0;
    this.pendingGPUAdvanceCompletions.length = 0;
    this.reportedSimulationPipelineState = "";
  }



  private sparseDeviceReady(solver: GPUSolverInstance | undefined): boolean {
    return solver?.simulationReady !== false;
  }

  /** Begin a new controller timeline before any old GPU completion can commit. */
  /**
   * Add a ball of liquid to the attached solve.
   *
   * Returns whether a solver took it. False means there is nothing running to
   * add water to, or the attached method has no injection — either way the
   * caller has to fall back to re-seeding the document, which is why this
   * answers rather than silently doing nothing.
   */
  injectLiquidBall(ball: InjectedLiquidBall): boolean {
    if (!this.lifecycle.open
      || !this.sparseDeviceReady(this.gpuFluid)
      || !this.gpuFluid?.injectLiquidBall) return false;
    if (this.gpuFluid.injectLiquidBall(ball) === false) return false;
    // Injection is a source publication, but not a solver step, so
    // `info.encodedSteps` does not change. Explicitly retire the retained mesh
    // and wake a paused presentation; the queue orders the next extraction
    // after the injection transaction.
    this.waterPipeline?.invalidateSurface();
    this.pausedPresentationRevision += 1;
    return true;
  }

  async editFluid(input: LiveFluidEdit): Promise<LiveFluidEditResult> {
    if (!this.lifecycle.open || !this.sparseDeviceReady(this.gpuFluid)
      || !this.gpuFluid?.editFluid) return { accepted: false, reason: "Live fluid editing needs a ready fluid simulation." };
    try {
      const owner = this.gpuFluid;
      const result = await owner.editFluid!(validateLiveFluidEdit(input));
      if (this.gpuFluid !== owner || !this.lifecycle.open) return { accepted: false, reason: "The fluid scene changed before the edit completed." };
      if (result.accepted) { this.waterPipeline?.invalidateSurface(); this.pausedPresentationRevision += 1; }
      return result;
    } catch (error) { return { accepted: false, reason: error instanceof Error ? error.message : "Fluid edit failed." }; }
  }

  resetSimulationTimeline(): void {
    if (!this.lifecycle.open) return;
    this.simulationRunning = false;
    this.resetDrainOwed = true;

    // Every admitted completion captures this generation. Advancing it here,
    // rather than at replacement attachment, makes old callbacks stale at the
    // same synchronous instant that the controller publishes t=0.
    this.gpuFluidGeneration += 1;
    this.resetGPUQueueTracking();
    this.resetPresentationTrace();
  }

  /** Change simulation admission while preserving already-submitted queue work. */
  async setSimulationRunning(running: boolean): Promise<number | undefined> {
    if (!this.lifecycle.open) return this.gpuFluid?.info.submittedTime_s;
    const changed = running !== this.simulationRunning;
    if (changed) this.resetPresentationTrace();
    this.simulationRunning = running;
    const pauseOwner = !running ? this.gpuFluid : undefined;
    const frameCompletion = pauseOwner?.awaitFrameCompletion?.() ?? Promise.resolve();
    // Live frames never map solver state. A pause is the explicit ownership
    // boundary where the UI may refresh its human-rate diagnostics.
    if (changed && !running && this.gpuFluid) {
      const fluid = this.gpuFluid;
      void frameCompletion.then(() => fluid.readStats()).then((info) => {
        if (this.lifecycle.open && this.gpuFluid === fluid && !this.simulationRunning) {
          this.gpuInfoCallback?.({ ...info });
        }
      }).catch(() => { /* Device loss is reported by device.lost. */ });

    }
    // The host uses this value as its pause floor. Wait for an admitted
    // continuation to publish its exact completed step before acknowledging
    // the pause, otherwise the host can rewind behind work it cannot reissue.
    await frameCompletion.catch(() => { /* The renderer reports frame failure separately. */ });
    return this.gpuFluid === pauseOwner
      ? pauseOwner?.info.submittedTime_s
      : this.gpuFluid?.info.submittedTime_s;
  }

  /**
   * Hand the panel this frame's lens receipt, or empty it.
   *
   * Every armed frame rather than at a pause, unlike the film: these counters
   * describe the advance that just ran and a lens is watched while the run
   * moves, so the pause boundary the film needs would be the one moment the
   * numbers are least interesting. Nothing here maps a buffer — the receipt is
   * whatever the source already read back.
   *
   * The clearing post is what the tracking field exists for. Without it the
   * panel would go on showing the last armed frame after the view closed, and a
   * frozen receipt beside an empty viewport is the one reading that is never
   * true of anything.
   */
  /** Clear presentation samples whenever their semantic identity changes. */
  private resetPresentationTrace() {
    this.latestPresentationTrace = undefined;
    this.latestPresentationStageTrace = undefined;
    this.latestPresentationQueueTrace = undefined;
  }

  private currentFrameMetrics(
    methodId: string,
    context: string,
    presentationSubmitted: boolean,
    cpu?: PerformanceTrace,
  ): RendererFrameMetrics {
    const water = this.waterPipeline?.surfaceRenderDiagnostics;
    const instrumentation = usePerformanceInstrumentationStore.getState();
    const presentation = instrumentation.enabled
      && this.latestPresentationTrace
      && this.latestPresentationTrace.capturedAt_ms >= instrumentation.enabledAt_ms
      ? this.latestPresentationTrace
      : undefined;
    const presentationStages = presentation
      && this.latestPresentationStageTrace
      && this.latestPresentationStageTrace.sampleId === presentation.sampleId
      && this.latestPresentationStageTrace.context === presentation.context
      ? this.latestPresentationStageTrace
      : undefined;
    return {
      cpu,
      presentation,
      presentationStages,
      surfaceExtractionCount: this.waterPipeline?.surfaceExtractionCount,
      surfaceExtractionReason: this.waterPipeline?.surfaceExtractionReason,
      presentationQueue: presentation && this.latestPresentationQueueTrace?.sampleId === presentation.sampleId
        ? this.latestPresentationQueueTrace : undefined,
      context,
      methodId,
      presentationSubmitted,
      dispatches: instrumentation.enabled ? takeFrameDispatches() : undefined,
      ...(water ? { waterSurfacePresentation: {
        surfaceGeometrySource: water.surfaceGeometrySource,
        sourceFrameCounts: water.sourceFrameCounts,
      } } : {}),
    };
  }

  /** Compile lens bloom off the frame. A failure is terminal, reported like any other. */
  private prepareLensBloom(pipeline: RasterWaterPipeline): void {
    if (!pipeline.lensBloomOptions.enabled || pipeline.lensBloomReady || this.lensBloomPreparation) return;
    this.lensBloomPreparation=pipeline.ensureLensBloomReady().then(()=>{
      if(this.waterPipeline===pipeline&&this.lifecycle.open)this.pausedPresentationRevision+=1;
    }).catch(error=>{
      if(this.waterPipeline===pipeline)this.onStatus({state:"unavailable",label:`Lens bloom preparation failed: ${error instanceof Error?error.message:String(error)}`,resource:webGPUPlatformResourcePlugin},error);
    }).finally(()=>{this.lensBloomPreparation=undefined;});
  }

  private retireGPUFluid(fluid: GPUSolverInstance) {
    const device = this.device;
    if (!device || !this.lifecycle.open) { fluid.destroy(); return; }
    this.retiredGPUFluids.add(fluid);
    // A method switch can occur after a frame encoded the old solver's
    // textures but before that frame submits. Defer the queue fence to the
    // next animation frame so it covers that final submission.
    requestAnimationFrame(() => {
      void (async () => {
        // A transport receipt can enqueue another batch after the current
        // queue drains. Keep its resources alive through the final batch.
        try { await fluid.awaitFrameCompletion?.(); } catch { /* A halted frame still retires below. */ }
        await device.queue.onSubmittedWorkDone().catch(() => { /* Device loss invalidates the resources. */ });
      })().finally(() => {
        if (this.retiredGPUFluids.delete(fluid)) fluid.destroy();
      });
    });
  }

  private beginGPUFluidInitialization(scene:SceneDescription,config:SimulationRunConfig,key:string,presentationMode:ScenePresentationMode){
    if(!this.device||!this.lifecycle.open)return;
    const method=getMethod(config.methodId);if(!canInitializeGPUSceneSource(scene,config.methodId))return;
    const rendererOnlyScene=!planSceneRuntime(scene).fluidSolver;
    const initializationResource=rendererOnlyScene?liveSvoSceneResourcePlugin:method.resource;
    /**
     * The build this one replaces, so this one can wait for it to let go.
     *
     * A live-SVO build is now interruptible *and* interleaved: it returns to
     * the event loop between slices, which is what lets the worker see the
     * message that supersedes it at all. The cost of that is an overlap window
     * — the abort below only takes effect at the superseded build's next slice,
     * and until then it still holds every arena it has allocated. Starting the
     * replacement inside that window means two refined worlds resident on one
     * device, which at environment refinement depth 3 is the difference between
     * an allocation that fits and one that steps the refinement ladder down.
     *
     * So the replacement waits on its `settled`, which never rejects. The wait
     * is bounded by the superseded build's slice, not by its remaining work.
     */
    const superseded=this.solverBuild;
    if (superseded) {
      superseded.abort.abort();
      // The superseded build can no longer publish progress. Retire its
      // activity too, especially when the new scene has a different owner.
      this.onStatus({ state: "cancelled", label: "Previous scene initialization superseded",
        resource: superseded.resource });
    }
    const device=this.device,startedAt_ms=performance.now();
    const previous=this.gpuFluid;
    const previousSidecar=this.svoSceneSidecar;
    // The drain obligation moves to this build: a reset's, or one a superseded
    // build had not paid yet. It is cleared only once paid.
    const build:SolverBuild={serial:++this.solverBuildSerial,key,resource:initializationResource,abort:new AbortController(),
      drainOwed:Boolean(previous)&&(this.resetDrainOwed||superseded?.drainOwed===true)};
    this.resetDrainOwed=false;
    this.solverBuild=build;
    const abort=build.abort,generation=build.serial;
    // Sparse CM12's display world is separate from its fluid authority. A
    // scenery-only rebuild replaces that sidecar while retaining the solver.
    const retainSimulation = !rendererOnlyScene && Boolean(previous && previousSidecar)
      && !build.drainOwed && this.attachedPresentationMode === presentationMode
      && this.attachedSolverDocumentKey === gpuSceneSolverKey(scene, config);
    // The active solver remains attached for presentation throughout the
    // transaction. Only the warmed candidate is allowed to replace it.
    this.pendingLiveSvoPresentation=undefined;
    let reportedCompleted=0,reportedTotal=1;
    const report=(progress:{phase:string;taskId?:string;label:string;completed:number;total:number;work?:GPUInitializationWork})=>{if(abort.signal.aborted)return;reportedCompleted=progress.completed;reportedTotal=progress.total;this.onStatus({state:"initializing",...progress,startedAt_ms,kind:previous?"rebuild":"startup",retainingPrevious:Boolean(previous),resource:initializationResource});};
    let previousDestroyedForReset=false;
    let previousSidecarDestroyedForReset=false;
    const prepare=async()=>{
      if(superseded)await superseded.settled;
      if(abort.signal.aborted)throw new DOMException("GPU initialization superseded","AbortError");
      if(!build.drainOwed||!previous)return;
      report({phase:"drain",taskId:"solver.drain",label:"Drain previous GPU work",completed:0,total:1});
      await device.queue.onSubmittedWorkDone();
      if(abort.signal.aborted)throw new DOMException("GPU initialization superseded","AbortError");
      // Reset does not need the previous frame as a live fallback. Detach every
      // presentation binding before destroying the old solver so the new
      // allocation never overlaps its large field set on the same device.
      if(this.gpuFluid===previous){
        this.gpuFluid=undefined;this.gpuFluidKey="";
        this.updateRenderSources();
        this.svoDrySceneSource=undefined;this.svoDrySceneData=undefined;this.liveSceneAnimation=undefined;this.renderSceneKey="";this.renderSceneStamp=0;this.svoDryScenePipeline?.setSource(undefined);
        previous.destroy();previousDestroyedForReset=true;
      }
      if(this.svoSceneSidecar===previousSidecar&&previousSidecar){
        this.svoSceneSidecar=undefined;
        previousSidecar.destroy();previousSidecarDestroyedForReset=true;
      }
      this.resetGPUQueueTracking();
      build.drainOwed=false;
      report({phase:"drain",taskId:"solver.drain",label:"Previous GPU work drained",completed:1,total:1});
    };
    const create:Promise<{solver:GPUSolverInstance;sidecar?:WebGPULiveSvoScene}>=prepare().then(async ()=>{
      if(abort.signal.aborted)throw new DOMException("GPU initialization superseded","AbortError");
      let solver:GPUSolverInstance;
      if (retainSimulation) solver = previous!;
      else if (!planSceneRuntime(scene).fluidSolver) {
        const refinement = config.values.svoEnvironmentBrickRefinementLevels;
        const depth = config.values.svoEnvironmentRefinementDepth;
        solver=await WebGPULiveSvoScene.create(device, scene, config.quality, report, abort.signal, {
          derivedRadiance: config.values.svoDerivedRadiance !== false,
          environmentBrickRefinementLevels: typeof refinement === "number" ? refinement : undefined,
          surfaceContours: config.values.svoMeshContours === true,
          surfaceDualContouring: config.values.svoMeshDualContouring === true,
          surfaceDualMarchingCubes: config.values.svoMeshDualMarchingCubes === true,
          environmentRefinementDepth: typeof depth === "number" ? depth : undefined,
          environmentPlanarRefinementExemption: config.values.svoEnvironmentPlanarRefinementExemption === true,
          backdropRefinedRings: typeof config.values.svoBackdropRefinedRings === "number" ? config.values.svoBackdropRefinedRings : undefined,
        });
      } else {
        if (scene.fluid.scheduledDrops && !takesScheduledDrops(method.id))
          throw new Error(`${method.label} cannot add liquid on a schedule; this scene's timed drops need a Uniform method`);
        solver=await (method.createSolverAsync
          ? method.createSolverAsync(device,scene,config.quality,config.values,this.gpuRigidLoadCallback,report,abort.signal)
          : new Promise<GPUSolverInstance>((resolve,reject)=>setTimeout(()=>{try{resolve(method.createSolver!(device,scene,config.quality,config.values,this.gpuRigidLoadCallback));}catch(error){reject(error);}},0)));
      }
      // Every cloth document steps on the scene clock beside (or, dry, instead of) the fluid.
      if (scene.cloth?.length && !retainSimulation) solver = await composeSceneCloth(device, scene, solver, planSceneRuntime(scene).fluidSolver);
      if (presentationMode === "fluid-only" || solver.sparseVoxelSceneSource) return {solver};
      try {
        const refinement=config.values.svoEnvironmentBrickRefinementLevels;
        const depth=config.values.svoEnvironmentRefinementDepth;
        const sidecar=await WebGPULiveSvoScene.create(device,scene,config.quality,report,abort.signal,{
          derivedRadiance:config.values.svoDerivedRadiance!==false,
          environmentBrickRefinementLevels:typeof refinement==="number"?refinement:undefined,
          surfaceContours:config.values.svoMeshContours===true,
          surfaceDualContouring:config.values.svoMeshDualContouring===true,
          surfaceDualMarchingCubes:config.values.svoMeshDualMarchingCubes===true,
          environmentRefinementDepth:typeof depth==="number"?depth:undefined,
          environmentPlanarRefinementExemption:config.values.svoEnvironmentPlanarRefinementExemption===true,
          backdropRefinedRings:typeof config.values.svoBackdropRefinedRings==="number"?config.values.svoBackdropRefinedRings:undefined,
        });
        return {solver,sidecar};
      } catch(error) {
        if (!retainSimulation) solver.destroy();
        throw error;
      }
    });
    build.settled=create.then(({solver,sidecar})=>{
      if(abort.signal.aborted){if(!retainSimulation)solver.destroy();sidecar?.destroy();return;}
      this.solverBuild=undefined;
      if (retainSimulation && sidecar) {
        this.svoSceneSidecar = sidecar;
        this.gpuFluidKey = key;
        this.attachSparsePresentationSource(solver, generation, startedAt_ms, sidecar.sparseVoxelSceneSource);
        this.pausedPresentationRevision += 1;
        if (previousSidecar) this.retireGPUFluid(previousSidecar);
        const degraded = sidecar.builtRefinementDepth !== sidecar.requestedRefinementDepth
          ? ` at refinement depth ${sidecar.builtRefinementDepth}; depth ${sidecar.requestedRefinementDepth} could not be allocated` : "";
        this.onStatus({ state: "ready", label: `Scenery rebuilt${degraded}; fluid state retained`, adapter: this.adapterName, resource: initializationResource });
        return;
      }
      report({phase:"attach",taskId:"solver.attach",label:"Attach warmed solver",completed:reportedCompleted,total:reportedTotal+1});
      // This renderer presents while a change waits for pipelines.
      solver.applyRuntimeValues?.(config.values);
      if (config.detailFocus) solver.applyDetailInput?.({ focus: config.detailFocus });
      this.attachedSolverDocumentKey = gpuSceneSolverKey(scene, config);
      this.gpuFluid=solver;this.svoSceneSidecar=sidecar;this.gpuFluidKey=key;this.appliedSceneUniformKey=gpuSceneUniformKey(scene);this.attachedPresentationMode=presentationMode;this.attachedStructuralKey=gpuSceneStructuralKey(scene,config);this.resetGPUQueueTracking();this.gpuFluidGeneration+=1;
      solver.info.simulationEpoch = config.simulationEpoch ?? 0;
      solver.info.initialRasterSurfaceReady=true;
      solver.info.initialRasterSurfaceState="gpu-authoritative";
      solver.info.initialRasterSurfaceDiagnostic=rendererOnlyScene
        ? "Live scene source ready; fluid authority intentionally absent" : "Direct solver field attached";

      // A world that had to step its refinement ladder down says so in the one
      // status a user reads to the end, because "the leaf is 3.125 mm, not the
      // 1.5625 mm you asked for" is otherwise indistinguishable from a depth
      // control that did nothing. The unchanged case keeps the plain label.
      const depthSource=sidecar??(solver instanceof WebGPULiveSvoScene?solver:undefined);
      const degradedDepth=depthSource&&depthSource.builtRefinementDepth!==depthSource.requestedRefinementDepth?depthSource:undefined;
      if(rendererOnlyScene&&degradedDepth)
        this.onStatus({state:"ready",label:`Live sparse scene source ready at refinement depth ${degradedDepth.builtRefinementDepth}; depth ${degradedDepth.requestedRefinementDepth} could not be allocated`,adapter:this.adapterName,resource:liveSvoSceneResourcePlugin});
      else if(rendererOnlyScene)
        this.onStatus({state:"ready",label:"Live sparse scene source ready",adapter:this.adapterName,resource:liveSvoSceneResourcePlugin});
      this.pausedPresentationRevision+=1;
      if(previous&&previous!==solver&&!previousDestroyedForReset)this.retireGPUFluid(previous);
      if(previousSidecar&&previousSidecar!==sidecar&&!previousSidecarDestroyedForReset)this.retireGPUFluid(previousSidecar);
      this.gpuInfoCallback?.(solver.info);
      if(!rendererOnlyScene)this.onStatus({state:"ready",label:"WebGPU direct-field solver ready",adapter:this.adapterName,resource:method.resource});
    }).catch((error:unknown)=>{if(abort.signal.aborted)return;this.solverBuild=undefined;this.pendingLiveSvoPresentation=undefined;if(isGPUInitializationAbort(error))return;if(error instanceof SimulationFailureError){this.stopAfterSimulationFailure(error);return;}this.onStatus({state:"unavailable",label:`GPU ${previous ? "rebuild" : "initialization"} failed: ${error instanceof Error ? error.message : String(error)}`,failure:error instanceof SimulationFailureError ? error.failure : undefined,resource:initializationResource});});
  }

  /**
   * Scene the solver is keyed against, when it differs from the one being
   * drawn.
   *
   * Direct manipulation proposes a scene before it commits one (see
   * `scene-draft-store`). A proposal that only changes what the *ground* looks
   * like should redraw immediately, but must not reach the rebuild key — the
   * solver would re-seed on every pointer-move. Setting this pins the solver to
   * the committed scene while `draw` presents the proposed one.
   *
   * Only safe for proposals that cannot change the lattice: the renderer draws
   * the fluid from solver-owned textures, so presenting different container
   * extents than the solver allocated would tear. The viewport is what enforces
   * that, by pinning only for drafts it knows are geometry-preserving.
   */
  /** Preflight both consumers without submitting work or pausing the fluid clock. */
  validateLiveSolidEdit(scene: SceneDescription): void { this.validateDerivedLiveSolidEdit(interactionScene(scene)); }

  /** The preflight on the scene the consumers run (`draw`'s interactionScene: an interactive document's bodies in its
   * rigid roster), so a stroke in a scene with bodies differs from the running one in its solids alone. */
  private validateDerivedLiveSolidEdit(scene: SceneDescription): void {
    const solver = this.gpuFluid;
    if (this.solverBuild || !this.lifecycle.open) {
      throw new Error("Wait for the scene to be ready before editing voxels.");
    }
    if (planSceneRuntime(scene).fluidSolver) {
      if (!solver?.validateLiveSolidEdit || !solver.applySceneUniforms) {
        throw new Error("This fluid method cannot take live voxel edits.");
      }
      solver.validateLiveSolidEdit(scene);
    }
    const display = this.svoSceneSidecar ?? solver;
    if (!display?.validateLiveSolidEdit) throw new Error("Live voxel display is not ready.");
    display.validateLiveSolidEdit(scene);
  }

  /**
   * Take a solid edit in both consumers within this turn: the preflight, the
   * solver's document, the display's staging. Throws the refusal with nothing
   * changed. Nothing is awaited, so edits are accepted in the order they
   * arrive and one that arrives while the last is being accepted cannot exist.
   */
  acceptLiveSolidEdit(document: SceneDescription): void {
    const scene = interactionScene(document);
    this.validateDerivedLiveSolidEdit(scene);
    const solver = this.gpuFluid, display = this.svoSceneSidecar ?? solver;
    if (planSceneRuntime(scene).fluidSolver) {
      if (solver!.applySceneUniforms!(scene) === false) throw new Error("This fluid solver cannot take this voxel edit live; reset the scene to apply it.");
      this.appliedSceneUniformKey = gpuSceneUniformKey(scene);
    } else if (display === solver && !solver?.applySceneUniforms) {
      // The renderer-owned source is staged below; the next frame's adoption of
      // this document would be that same staging over again.
      this.appliedSceneUniformKey = gpuSceneUniformKey(scene);
    }
    const previewed = this.liveSolidEditPreview;
    this.liveSolidEditPreview = undefined;
    // Released as it was last shown: the display already holds this content, and the preview is the edit.
    if (previewed?.display !== display || previewed?.stamp !== solidWorldContentStamp(scene)) display?.stageSceneUpdate?.(scene);
    this.pausedPresentationRevision += 1;
  }

  /** The proposal the display shows in place of the resident document `committed`, while a gesture is live. */
  private liveSolidEditPreview?: {
    display: GPUSolverInstance; committed: SceneDescription; scene: SceneDescription;
    /** `solidWorldContentStamp` of the proposal. */
    stamp: string;
    /** `renderSceneStamp` when the proposal was last staged. */
    publishedStamp: number;
  };

  /**
   * Show a live gesture's proposal through the display alone: `scene` is the
   * resident document `committed` with the gesture's patches appended, staged
   * the way an accepted edit is. The solver stays on the committed document,
   * and no document or history is written. False when it cannot be shown, with
   * nothing changed; the gesture keeps its outline.
   */
  previewLiveSolidEdit(scene: SceneDescription, committed: SceneDescription): boolean {
    if (this.solverBuild || !this.lifecycle.open) return false;
    const display = this.svoSceneSidecar ?? this.gpuFluid;
    if (!display?.stageSceneUpdate || !display.validateLiveSolidEdit) return false;
    // A display that is also the fluid solver would hand the proposal to the simulation.
    if (display === this.gpuFluid && planSceneRuntime(scene).fluidSolver) return false;
    // A proposal past the display's capacity is refused when it is released, with the reason; here it is only not shown.
    try { display.validateLiveSolidEdit(scene); } catch { return false; }
    display.stageSceneUpdate(scene);
    this.liveSolidEditPreview = { display, committed, scene, stamp: solidWorldContentStamp(scene), publishedStamp: this.renderSceneStamp };
    this.pausedPresentationRevision += 1;
    return true;
  }

  /** Put the display back on the resident document: the gesture was abandoned, or its edit was refused. */
  restoreLiveSolidEditPreview(committed: SceneDescription): void {
    const previewed = this.liveSolidEditPreview;
    if (!previewed) return;
    this.liveSolidEditPreview = undefined;
    // A display built since starts from its own document.
    if ((this.svoSceneSidecar ?? this.gpuFluid) !== previewed.display) return;
    previewed.display.stageSceneUpdate!(committed);
    this.pausedPresentationRevision += 1;
  }

  /**
   * `publishRenderScene` stages the resident document whenever it is a new
   * revision — the frame after an edit is accepted — and that replaces a
   * proposal a newer gesture has staged since. Stage the proposal over it again.
   */
  private keepLiveSolidEditPreview(scene: SceneDescription): void {
    const previewed = this.liveSolidEditPreview;
    if (!previewed || previewed.publishedStamp === this.renderSceneStamp) return;
    // Another document or another display: the proposal went with the one it was over.
    if (previewed.committed !== scene || (this.svoSceneSidecar ?? this.gpuFluid) !== previewed.display) {
      this.liveSolidEditPreview = undefined;
      return;
    }
    previewed.display.stageSceneUpdate!(previewed.scene);
    previewed.publishedStamp = this.renderSceneStamp;
  }

  setSimulationScene(scene: SceneDescription | undefined) {
    this.simulationScene = scene;
  }
  private simulationScene?: SceneDescription;

  /** Adopt the terrain stamp computed before a scene crosses into a worker. */
  setRenderSceneTerrainContentStamp(stamp: string | undefined) {
    this.renderSceneTerrainContentStamp = stamp;
  }

  /**
   * Publish the presentation scene independently from the solver identity.
   * The solver receives the same revision through its live-maintenance seam,
   * while renderer-owned analytic/material/light arenas become visible on the
   * next submitted frame without allocation or bind-group churn.
   */
  private publishRenderScene(scene: SceneDescription, solver: GPUSolverInstance | undefined): void {
    // A transform draft previews its handles until commit. Its baked geometry
    // cannot be staged into the old planar topology without a replacement.
    if (this.simulationScene && sceneryConstructionKey(this.simulationScene) !== sceneryConstructionKey(scene)) return;
    const stampedRevision = sceneRevision(scene);
    // Worker publications are retained and stamped when they arrive, so this
    // fallback is now reserved for direct/headless callers that supply an
    // external document without entering through `markSceneRevision`.
    const sceneKey = stampedRevision === undefined ? canonicalScene(scene) : "";
    if (stampedRevision === undefined
      ? sceneKey === this.renderSceneKey
      : stampedRevision === this.renderSceneStamp) return;
    // Staging is the *live-edit* seam: it folds an authored change into the
    // world already resident. A scene the reader chose for this pane is not
    // that. The whole document changed, `currentGPUFluid` ran earlier this
    // frame and is already rebuilding the solver for it, and the world
    // attached right now was voxelized for the previous document — so its
    // planar terminals refuse, correctly. Waiting is what the rebuild is for:
    // the new world publishes this scene as its initial publication, and until
    // it lands the previous frame's image stands. Releasing the device instead
    // would end a scene change that is going perfectly well.
    //
    // Only while a rebuild is actually in flight. A live edit refused with no
    // replacement coming is still a fault, and still travels.
    if (solver?.stageSceneUpdate) {
      try {
        solver.stageSceneUpdate(scene);
      } catch (error) {
        if (this.solverBuild) return;
        throw error;
      }
    }
    const source = solver?.sparseVoxelSceneSource ?? this.svoDrySceneSource;
    const attempt = { sceneKey, stamp: stampedRevision ?? 0, source, pipeline: this.svoDryScenePipeline };
    const refused = this.refusedPublication;
    if (refused && refused.sceneKey === attempt.sceneKey && refused.stamp === attempt.stamp
      && refused.source === source && refused.pipeline === attempt.pipeline) return;
    // Waiting for a source is not a fault: the attached build publishes one.
    if (!source) { this.refusePublication(attempt, sparseVoxelDrySceneContractFailure(undefined, undefined) ?? "no sparse scene source is attached"); return; }
    try {
    // The publication this one follows, while the renderer still presents it
    // from the same world. Its parts are what the next one is compared with.
    const published = this.svoDrySceneData && this.svoDrySceneSource === source ? this.renderPublication : undefined;
    const next = svoRenderScenePublication(scene, source.revision, published);
    if (!next) { this.refusePublication(attempt, "lighting mirror construction failed", "Live sparse presentation rejected"); return; }
    if (next.change === "none") {
      // The document changed nothing the dry scene reads: the arenas, the
      // revision and whatever was cached against it stand.
      this.renderPublication = next;
      this.renderSceneKey = sceneKey;
      this.renderSceneStamp = stampedRevision ?? 0;
      this.pausedPresentationRevision += 1;
      return;
    }
    const revision = this.renderSceneRevision >= 0xffff_fffe ? 1 : this.renderSceneRevision + 1;
    const scenePrimitives = next.primitives;
    const primitiveCandidates = next.data.primitiveCandidates;
    const materialRecords = next.data.materialRecords;
    // Primitives that did not move keep the pose their sway has them in: the
    // arena holds it, and the publication names the arrays the arena was last
    // told about so that it is not asked to compare them.
    const posed = published !== undefined && this.liveSceneAnimation !== undefined
      && scenePrimitives.descriptors === published.primitives.descriptors
      && primitiveCandidates === published.data.primitiveCandidates;
    const publication: SparseVoxelDrySceneData = posed
      ? { ...next.data, renderRevision: revision, primitiveRecords: this.svoDrySceneData!.primitiveRecords, primitiveCandidates: this.svoDrySceneData!.primitiveCandidates }
      : { ...next.data, renderRevision: revision };
    this.svoMaterialsSupported = materialRecords.byteLength > 0;
    this.svoLightingSupported = canConsumeSparseVoxelLighting(publication);
    const supported = this.svoMaterialsSupported && this.svoLightingSupported;
    const contractFailure = sparseVoxelDrySceneContractFailure(source, publication);
    if (!supported || contractFailure) {
      this.refusePublication(attempt, contractFailure ?? "authored scene capabilities are unsupported", "Live sparse presentation rejected");
      return;
    }
    this.svoSourceAvailable = true;
    this.svoPublicationFailure = undefined;
    this.refusedPublication = undefined;
    this.svoDrySceneSource = source;
    this.svoDrySceneData = publication;
    this.svoDryScenePipeline?.setSource(source);
    if (this.svoDryScenePipeline && !this.svoDryScenePipeline.publishScene(publication)) {
      this.refusePublication(attempt, "live SVO renderer rejected the scene arena publication", "Live sparse presentation rejected");
      return;
    }
    if (!posed) {
      const sway = scenePrimitives.metadata.map(({ sway: authoredSway }) => authoredSway);
      const swayIndices = sway.flatMap((value, index) => value ? [index] : []);
      this.liveSceneAnimation = swayIndices.length ? {
        rest: scenePrimitives.descriptors,
        sway,
        swayIndices,
        current: [...scenePrimitives.descriptors],
        records: new Uint32Array(scenePrimitives.packedRecords),
        refitPlan: createSvoPrimitiveCandidateRefitPlan(primitiveCandidates),
      } : undefined;
    }
    this.renderPublication = next;
    this.renderSceneRevision = revision;
    this.renderSceneKey = sceneKey;
    this.renderSceneStamp = stampedRevision ?? 0;
    this.pausedPresentationRevision += 1;
    } catch (error) {
      // The authored live scene is the sole authority. Retaining the prior
      // complete image would silently present a different scene.
      this.refusePublication(attempt, error instanceof Error ? error.message : "scene publication threw an unknown error",
        "Live sparse presentation publication failed", error);
    }
  }

  /**
   * Every way a publication fails ends here: presentation drops the source,
   * the attempt is remembered so the next frame does not repeat it, and a
   * fault (anything but waiting for a source) is reported once per reason.
   */
  private refusePublication(attempt: NonNullable<FluidLabRenderer["refusedPublication"]>, reason: string, fault?: string, error?: unknown): void {
    this.svoSourceAvailable = false;
    this.svoDrySceneData = undefined;
    this.svoDryScenePipeline?.setSource(undefined);
    this.refusedPublication = attempt;
    if (reason === this.svoPublicationFailure) return;
    this.svoPublicationFailure = reason;
    if (!fault) return;
    console.error(`${fault}: ${reason}`, ...(error === undefined ? [] : [error]));
    this.onStatus({ state: "blocked", label: `${fault}: ${reason}`, resource: svoPresentationResourcePlugin });
  }

  /** Refit bounded authored motion through the exact render arena only. */
  private advanceLiveSceneAnimation(): void {
    const animation = this.liveSceneAnimation;
    const pipeline = this.svoDryScenePipeline;
    if (!animation || !pipeline || !this.svoDrySceneData) return;
    const now_ms = performance.now();
    animation.origin_ms ??= now_ms;
    const time_s = Math.max(0, now_ms - animation.origin_ms) / 1000;
    const dirtyBounds: SvoDrySceneDirtyBounds[] = [];
    for (const index of animation.swayIndices) {
      const before = animation.current[index];
      const sway = animation.sway[index]!;
      const after = swayedPrimitiveDescriptor(animation.rest[index], sway, time_s);
      animation.current[index] = after;
      animation.records.set(packSvoPrimitiveRecords([after]), index * SVO_PRIMITIVE_RECORD_WORDS);
      const oldBounds = svoPrimitiveCandidateBounds(before);
      const newBounds = svoPrimitiveCandidateBounds(after);
      dirtyBounds.push({
        minimum: [
          Math.min(oldBounds.minimum_m.x, newBounds.minimum_m.x),
          Math.min(oldBounds.minimum_m.y, newBounds.minimum_m.y),
          Math.min(oldBounds.minimum_m.z, newBounds.minimum_m.z),
        ],
        maximum: [
          Math.max(oldBounds.maximum_m.x, newBounds.maximum_m.x),
          Math.max(oldBounds.maximum_m.y, newBounds.maximum_m.y),
          Math.max(oldBounds.maximum_m.z, newBounds.maximum_m.z),
        ],
      });
    }
    const refit = refitSvoPrimitiveCandidatesIncremental(
      animation.current as Parameters<typeof refitSvoPrimitiveCandidatesIncremental>[0],
      animation.refitPlan,
      animation.swayIndices,
    );
    const candidates = refit.publication;
    const records = animation.records;
    const revision = this.renderSceneRevision >= 0xffff_fffe ? 1 : this.renderSceneRevision + 1;
    if (!pipeline.publishPrimitiveArena(records, candidates, revision, {
      dirtyBounds,
      dirtyPrimitiveIndices: animation.swayIndices,
      dirtyCandidateNodeIndices: refit.dirtyNodeIndices,
      // Authored sway is constrained to the finest-cell ownership margin. The
      // exact analytic surface moves, while its sparse owner and baked lighting
      // remain valid at the reference pose. Restaging the sparse world here
      // needlessly re-voxelized the tree and rebuilt derived lighting every
      // frame, producing the garden's repeating FPS drain-and-recovery cycle.
      derivedLighting: "unchanged",
    })) {
      const reason = "the analytic primitive arena is not ready for the live render generation";
      this.onStatus({ state: "blocked", label: `Live scene update failed closed: ${reason}`, resource: svoPresentationResourcePlugin });
      return;
    }
    this.renderSceneRevision = revision;
    this.svoDrySceneData = { ...this.svoDrySceneData, renderRevision: revision, primitiveRecords: records, primitiveCandidates: candidates };
  }

  /** The solver's sparse world when it has one, otherwise the renderer sidecar. */
  private sparseSceneProducer(fluid: GPUSolverInstance | undefined): GPUSolverInstance | undefined {
    return fluid?.sparseVoxelSceneSource ? fluid : this.svoSceneSidecar;
  }

  private refreshEditedTopology(solver: GPUSolverInstance): void {
    if (!solver.refreshSceneTopology) return;
    void solver.refreshSceneTopology().then(() => {
      if (!this.lifecycle.open || this.gpuFluid !== solver) return;
      this.waterPipeline?.invalidateSurface();
      this.pausedPresentationRevision += 1;
      this.gpuInfoCallback?.({ ...solver.info });
    }).catch(error => {
      if (this.gpuFluid !== solver) return;
      if (error instanceof SimulationFailureError) this.stopAfterSimulationFailure(error);
      else this.stopAfterFailure(error);
    });
  }

  private currentGPUFluid(scene: SceneDescription, config: SimulationRunConfig, presentationMode: ScenePresentationMode) {
    if (!this.device || !this.lifecycle.open) return undefined;
    if (!canInitializeGPUSceneSource(scene, config.methodId)) return undefined;
    // Sampled-volume bodies compile into the solver's and the raster's tables: build once their geometry has loaded
    // here (the check starts the loads; a failed load throws).
    if (!sampledBodiesReady(sceneSampledBodySpecs(scene))) return undefined;
    const key=this.solverKey(scene,config,presentationMode);
    if(!this.gpuFluid||key!==this.gpuFluidKey){
      // A warm reset owns the attached solver until it settles. Starting a
      // replacement on the next draw would overlap its resources and invalidate
      // its completion. Re-evaluate the latest document after it finishes.
      if(this.reseedInFlight)return undefined;
      // A change confined to the seed tier can re-seed the live solver instead
      // of rebuilding it. The attempt is fire-and-forget against a generation
      // guard; if it declines or the solver moved on, the ordinary rebuild
      // below still runs, so this can only make the path faster, never wrong.
      if(this.gpuFluid&&this.attachedPresentationMode===presentationMode&&this.solverBuild?.key!==key&&this.attachedSolverDocumentKey!==gpuSceneSolverKey(scene,config)&&this.tryReseedGPUFluid(scene,config,key,presentationMode))return undefined;
      if(this.solverBuild?.key!==key)this.beginGPUFluidInitialization(scene,config,key,presentationMode);
      return undefined;
    }
    // A timeline reset is represented by simulationEpoch in the key above.
    // Presentation time can briefly trail submitted GPU time while a worker
    // control acknowledgement crosses realms. That is not source invalidity:
    // retain the attached solver and let advanceTo() reject backward work.
    // Scene scalars are absent from the rebuild key, so they are adopted here
    // instead. A method without applySceneUniforms would otherwise ignore the
    // edit outright, so it falls back to the rebuild it used to take, as does
    // a solver that answers false (it cannot adopt this difference live).
    const sceneUniformKey = gpuSceneUniformKey(scene);
    if (sceneUniformKey !== this.appliedSceneUniformKey) {
      if (this.gpuFluid.applySceneUniforms && this.gpuFluid.applySceneUniforms(scene) !== false) {
        this.refreshEditedTopology(this.gpuFluid);
        this.appliedSceneUniformKey = sceneUniformKey;
      } else if (!planSceneRuntime(scene).fluidSolver) {
        // The renderer-owned source stages solids directly and has no fluid
        // uniform API. A fallback rebuild would attach key:uniform and then
        // immediately rebuild back to key on the next frame, forever.
        this.gpuFluid.stageSceneUpdate?.(scene);
        this.appliedSceneUniformKey = sceneUniformKey;
      } else if (this.appliedSceneUniformKey) {
        const rebuildKey = `${key}:${sceneUniformKey}`;
        if (this.solverBuild?.key !== rebuildKey) this.beginGPUFluidInitialization(scene, config, rebuildKey, presentationMode);
        return undefined;
      } else this.appliedSceneUniformKey = sceneUniformKey;
    }
    const previousResolution = this.gpuFluid.info.uniformSimulationCellScale;
    this.gpuFluid.applyRuntimeValues?.(config.values);
    if (config.detailFocus) this.gpuFluid.applyDetailInput?.({ focus: config.detailFocus });
    if (this.gpuFluid.info.uniformSimulationCellScale !== previousResolution) {
      // A paused resolution transfer consumes no physics step, so the usual
      // advance receipt will not publish its new grid to the controls.
      this.gpuInfoCallback?.({ ...this.gpuFluid.info });
      this.pausedPresentationRevision += 1;
    }
    return this.gpuFluid;
  }

  private settleLiveSvoPresentation(pending: PendingLiveSvoPresentation) {
    if (!this.lifecycle.open || this.pendingLiveSvoPresentation !== pending
      || this.gpuFluid !== pending.solver || this.gpuFluidGeneration !== pending.solverGeneration
      || this.solverBuildSerial !== pending.buildSerial || !pending.attached || !pending.submitted) return;
    this.pendingLiveSvoPresentation = undefined;
    this.pausedPresentationRevision += 1;
    this.onStatus({ state: "ready", label: "Live SVO renderer ready", adapter: this.adapterName, resource: svoPresentationResourcePlugin });
  }

  private retireGPUAdvances(completions: readonly PendingGPUAdvanceCompletion[]) {
    for (const completion of completions) {
      const { solver: fluid, solverGeneration: generation, submittedTime_s: submittedTime } = completion;
      if (!this.lifecycle.open || this.gpuFluid !== fluid || this.gpuFluidGeneration !== generation) continue;
      this.gpuPendingBatches = Math.max(0, this.gpuPendingBatches - 1);
      fluid.info.completedTime_s = Math.max(fluid.info.completedTime_s ?? 0, submittedTime);
      fluid.info.gpuPendingBatches = this.gpuPendingBatches;
      fluid.info.gpuInFlightSimulation_s = Math.max(0,
        (fluid.info.submittedTime_s ?? submittedTime) - fluid.info.completedTime_s);
      this.gpuInfoCallback?.({ ...fluid.info });
      this.gpuAdvanceCompletedCallback?.(submittedTime);
    }
  }

  private previousDisplayFraction = 1;
  private waterDisplayClock?: { solver: GPUSolverInstance; generation: number; time_s: number; drawnAt_ms: number };
  private rigidPresentation?: {
    solver: GPUSolverInstance; generation: number; time_s: number; started_ms: number; dt_s: number;
    older: readonly RigidBodyState[]; previous: readonly RigidBodyState[]; current: readonly RigidBodyState[];
  };

  private currentInteractionScene = false;
  async advanceInteractionFluid(request: FluidStepRequest): Promise<readonly FluidExchange[] | FluidStepResult> {
    const fluid = this.gpuFluid;
    if (!fluid?.advanceExternalRigidStep || fluid.simulationReady === false) throw new Error("The active fluid method has no ready interactive coupling adapter");
    // These are exactly the two poses supplied to the two fluid fields. The
    // display can sample between them without changing Box3D or the next solve.
    const previous = this.rigidPresentation;
    const contiguous = previous?.solver === fluid && previous.generation === request.generation
      && Math.abs(previous.time_s+request.dt_s-request.time_s)<1e-7;
    this.rigidPresentation = {solver:fluid,generation:request.generation,time_s:request.time_s,
      started_ms:performance.now(),dt_s:request.dt_s,current:request.bodies,
      previous:contiguous ? previous.current : request.bodies, older:contiguous ? previous.previous : request.bodies};
    const result = await fluid.advanceExternalRigidStep(this.waterExtractionAhead ? { ...request, onQueued: () => this.extractWaterAhead(fluid) } : request);
    if (this.gpuFluid !== fluid || !this.lifecycle.open) throw new Error("Fluid generation changed during interactive step");
    this.gpuAccountedSubmittedTime_s = request.time_s;
    this.gpuInfoCallback?.({ ...fluid.info });
    return result;
  }

  /** The water surface of an interactive step, extracted as soon as the step is queued (see `extractWaterAhead`). */
  waterExtractionAhead = true;

  /**
   * Queue the surface extraction the next frame would encode, right behind the step that wrote its field, while the
   * host waits for the step's readbacks: the GPU would otherwise idle until the frame reaches it. Only the surface that
   * frame would draw: the same solver and source attached, its grid and revision (RasterWaterPipeline.encodeExtractionAhead
   * applies the rest of the frame's rule). Queue order keeps the frame exact.
   */
  private extractWaterAhead(fluid: GPUSolverInstance) {
    const water = this.waterPipeline;
    if (!this.device || !water || !this.lifecycle.open || this.gpuFluid !== fluid) return;
    if ((fluid.surfaceFieldTexture ?? fluid.volumeTexture) !== this.attachedSurfaceTexture) return;
    const info = fluid.info, encoder = this.device.createCommandEncoder({ label: "Water surface extraction ahead" });
    if (water.encodeExtractionAhead(encoder, info.tankCells?.[0] ?? info.nx ?? 1, info.tankCells?.[1] ?? info.ny ?? 1, info.tankCells?.[2] ?? info.nz ?? 1,
      info.surfaceRevision ?? info.encodedSteps ?? 0, !this.simulationRunning)) this.device.queue.submit([encoder.finish()]);
  }

  private submitPreparedGPUFluid(fluid: GPUSolverInstance, time_s: number, bodies: RigidBodyState[], maximumPendingAdvances = 1, resource?: ResourcePluginDefinition) {
    if (this.currentInteractionScene) return fluid.info;
    if (!this.device) return fluid.info;
    if (fluid.info.simulationFailure) {
      this.stopAfterSimulationFailure(new SimulationFailureError(fluid.info.simulationFailure));
      return fluid.info;
    }
    if (fluid.info.simulationPipelineError || fluid.info.topologyGenerationError) {
      this.onStatus({ state: "unavailable", label: fluid.info.simulationPipelineError ?? fluid.info.topologyGenerationError!, resource: resource ?? webGPUPlatformResourcePlugin });
      return fluid.info;
    }
    if (fluid.simulationReady === false) {
      fluid.info.simulationPipelinesReady = false;
      const state = fluid.info.simulationPipelineError
        ? `failed:${fluid.info.simulationPipelineError}`
        : "compiling";
      if (state !== this.reportedSimulationPipelineState) {
        this.reportedSimulationPipelineState = state;
        this.gpuInfoCallback?.({ ...fluid.info });
      }
      return fluid.info;
    }
    if (fluid.info.simulationPipelinesReady === false) {
      fluid.info.simulationPipelinesReady = true;
      this.reportedSimulationPipelineState = "ready";
      this.gpuInfoCallback?.({ ...fluid.info });
    }
    // The presentation that follows carries whatever state these advances end
    // on, so no later simulation work can overtake the frame that visualizes
    // them. The queue-depth ceiling is expressed in FRAMES, so it scales with
    // the advances a frame now carries; otherwise the second advance of every
    // frame would be refused by a ceiling meant to bound presentation latency.
    for (let advance = 0; advance < GPU_ADVANCES_PER_PRESENTATION; advance += 1) {
      if (!canQueuePreparedGPUAdvance(this.gpuPendingBatches,
        maximumPendingAdvances * GPU_ADVANCES_PER_PRESENTATION)) break;
      // A paused diagnostic or live edit can acknowledge an asynchronous
      // frame outside this call. Account for that submission before asking
      // the solver to begin another one.
      const previousSubmittedTime = this.gpuAccountedSubmittedTime_s;
      if ((fluid.info.submittedTime_s ?? 0) <= previousSubmittedTime) {
        submitNextPreparedGPUAdvance(fluid, time_s, bodies);
      }
      const submittedTime = fluid.info.submittedTime_s ?? previousSubmittedTime;
      // The target clock owed no further whole step; stop rather than spin.
      if (submittedTime <= previousSubmittedTime) break;
      this.gpuAccountedSubmittedTime_s = submittedTime;
      const generation = this.gpuFluidGeneration;
      this.gpuPendingBatches += 1;
      fluid.info.gpuPendingBatches = this.gpuPendingBatches;
      fluid.info.gpuInFlightSimulation_s = Math.max(0, submittedTime - (fluid.info.completedTime_s ?? 0));
      this.pendingGPUAdvanceCompletions.push({
        solver: fluid, solverGeneration: generation, submittedTime_s: submittedTime,
      });
    }
    return fluid.info;
  }

  resize(renderScale = 1, playbackPixelBudget?: number): void {
    if (!this.lifecycle.open) return;
    const htmlCanvas = "clientWidth" in this.canvas ? this.canvas : undefined;
    const ratio = this.workerViewport?.devicePixelRatio
      ?? Math.min(globalThis.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.floor((this.workerViewport?.width ?? htmlCanvas?.clientWidth ?? this.canvas.width) * ratio));
    const height = Math.max(1, Math.floor((this.workerViewport?.height ?? htmlCanvas?.clientHeight ?? this.canvas.height) * ratio));
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
    if (!this.device || !this.format || !this.upscalePipeline || !this.upscaleSampler) return;
    // Supersampling uses the existing filtered presentation resolve. At 200%
    // its bilinear footprint averages the four shaded samples per output pixel.
    // Bound the requested scale to the device's texture extent before allocating.
    const scale = boundedPresentationScale(width, height, renderScale, this.device.limits.maxTextureDimension2D, playbackPixelBudget);
    this.activeRenderScale = scale;
    this.presentationPixelRatio = ratio * scale;
    const renderWidth = Math.max(1, Math.floor(width * scale));
    const renderHeight = Math.max(1, Math.floor(height * scale));
    const key = `${renderWidth}x${renderHeight}`;
    if (key === this.presentationTextureKey) return;
    this.filteredPresentation?.texture.destroy();
    this.filteredPresentation = undefined;
    this.presentationTexture?.destroy();
    this.presentationTexture = this.device.createTexture({label:"Water presentation target",size:[renderWidth,renderHeight],format:this.format,usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_SRC|GPUTextureUsage.COPY_DST});
    this.upscaleBindGroup=this.device.createBindGroup({layout:this.upscalePipeline.getBindGroupLayout(0),entries:[{binding:0,resource:this.presentationTexture.createView()},{binding:1,resource:this.upscaleSampler}]});
    this.presentationTextureKey=key;
    this.waterPipeline?.ensureSize(renderWidth, renderHeight);
    this.svoDryScenePipeline?.ensureSize(renderWidth, renderHeight);
  }

  get presentationResolution(): string {
    if (!this.presentationTexture) return `${this.canvas.width} × ${this.canvas.height}`;
    return `${this.presentationTexture.width} × ${this.presentationTexture.height} (${Math.round(this.activeRenderScale * 100)}%)`;
  }

  /** Frames whose presentation submission has actually finished on the GPU. */
  get completedPresentationCount(): number { return this.completedPresentations; }

  /** The described object the cursor is over, or undefined to clear the rim. */
  setHoverHighlight(range: { readonly first: number; readonly last: number } | undefined): void {
    if (range?.first === this.hoverHighlight?.first && range?.last === this.hoverHighlight?.last) return;
    this.hoverHighlight = range && range.last >= range.first ? range : undefined;
  }

  draw(time_s: number, scene: SceneDescription, camera: CameraState, bodies: RigidBodyState[], selectedBodyId: string | undefined, config: SimulationRunConfig, gridOverlay?: GridOverlayConfig, environmentId: EnvironmentId = defaultEnvironmentId, presentationMode: ScenePresentationMode = "full-scene", fluidSurfaceRenderMode: FluidSurfaceRenderMode = "shaded", svoLightingOptions: SvoLightingOptions = DEFAULT_SVO_LIGHTING_OPTIONS, svoDiagnostics: SvoRenderDiagnostics = DEFAULT_SVO_RENDER_DIAGNOSTICS, svoTuning?: SvoRenderTuning, pixelTrace?: PixelTraceConfig): RendererFrameMetrics {
    this.currentInteractionScene = Boolean(scene.interaction?.entities.length);
    if (!this.currentInteractionScene) this.rigidPresentation = undefined;
    scene = interactionScene(scene);
    // A method declares that its field views compose as layers; every other
    // method draws one overlay mode, and a layer selection left behind by a
    // composing method means nothing to it.
    const composed = getMethod(config.methodId).capabilities?.visualLayers;
    const composesLayers = Boolean(composed);
    if (composed && gridOverlay) {
      const selected = gridOverlay.layers ?? { ...legacyVisualLayers(gridOverlay.mode ?? "structure"), visible: gridOverlay.axis !== "off" };
      const layers = gridOverlay.particles === undefined ? selected
        : withParticleDisplay(selected, composed.hidden.includes("particles") ? "off" : gridOverlay.particles);
      const visible = layers.visible && layers.enabled.length > 0;
      const axis = gridOverlay.axis === "off" || gridOverlay.axis === "volume" ? "z" : gridOverlay.axis;
      gridOverlay = { ...gridOverlay, layers, mode: "structure", axis: visible ? axis : "off" };
    } else if (!composesLayers && gridOverlay?.layers) gridOverlay = { ...gridOverlay, layers: undefined };

    const measurementInstrumentationEnabled = usePerformanceInstrumentationStore.getState().enabled;
    // Patches the compute pass encoder only while measuring; off restores the platform's methods.
    setFrameDispatchCounting(measurementInstrumentationEnabled);
    const cpuTrace = measurementInstrumentationEnabled
      ? new CPUPerformanceTrace(
        ++this.cpuTraceSampleId,
        `${config.methodId}:${config.quality}`,
        { id: "frame-control", label: "Frame control + physics submission" },
      )
      : undefined;
    if (!this.device || !this.lifecycle.open || !this.context || !this.uniformBuffer || !this.bodyBuffer || !this.waterPipeline) return this.currentFrameMetrics(config.methodId, config.methodId, false, cpuTrace?.finish());
    const smoothRaster = !sceneUsesFlatVoxelNormals(scene)
      && !svoRenderStageUsesPrimaryWorkMap(svoDiagnostics.stageView)
      && resolveSvoPrimaryTraversal(svoLightingOptions.primaryTraversal ?? DEFAULT_SVO_LIGHTING_OPTIONS.primaryTraversal) === "mesh";
    const activeSvoTuning = this.surfaceTuningCache.resolve(sceneRenderTuning(scene.renderProfile, svoTuning), smoothRaster);
    const authoredScale = activeSvoTuning.resolutionScale === scene.renderProfile?.resolutionScale;
    const stillScale = !this.simulationRunning && authoredScale ? scene.renderProfile?.stillResolutionScale : undefined;
    const playbackBudget = this.simulationRunning && authoredScale ? scene.renderProfile?.playbackPixelBudget : undefined;
    const targetPixels = this.playbackBudget.resolve(playbackBudget, performance.now(), this.completedPresentations);
    this.resize(stillScale ?? activeSvoTuning.resolutionScale, targetPixels);
    if (!this.presentationTexture || !this.upscalePipeline || !this.upscaleBindGroup) return this.currentFrameMetrics(config.methodId, config.methodId, false, cpuTrace?.finish());
    const requestedSvoDiagnostics = normalizeSvoRenderDiagnostics(svoDiagnostics);
    const activeSvoDiagnostics = requestedSvoDiagnostics;
    const primaryWorkMapRequested = svoRenderStageUsesPrimaryWorkMap(activeSvoDiagnostics.stageView);
    const tuningKey = this.surfaceTuningCache.key;
    // Most stage views are read-only presentation choices. Primary-work views
    // are the named exception: they compile one counter-plane write into traced
    // visibility, so the trace key and frame context both separate their cost.
    const diagnosticsKey = `${activeSvoDiagnostics.stageView}:${activeSvoDiagnostics.lightSlot}:${activeSvoDiagnostics.maximumTraversalDepth}:${activeSvoDiagnostics.maximumNodeVisits}:${tuningKey}`;
    if (diagnosticsKey !== this.svoRenderDiagnosticsKey) {
      this.svoRenderDiagnosticsKey = diagnosticsKey;
      this.resetPresentationTrace();
    }
    // Ablation belongs in the trace context, not just in the encode. Averaging
    // is per context, so without it the frames before and after a stage was
    // withheld would pool into one mean and the panel would report the cost of
    // neither pipeline.
    const disabledStages = disabledRenderStagesFrom(svoLightingOptions.disabledStages);
    const presentationContext = `${config.methodId}:${config.quality}:${presentationMode}:fluid-${fluidSurfaceRenderMode}:reflections-${svoLightingOptions.waterReflectionMode ?? "screen-space"}:world-refraction-${svoLightingOptions.waterWorldRefractionEnabled === true}:shadow-${svoLightingOptions.shadowsEnabled ? "on" : "off"}:ao-${svoLightingOptions.ambientOcclusionEnabled ? "on" : "off"}:cones-${svoLightingOptions.coneTracingMode ?? "cones"}:gicache-${svoLightingOptions.worldGiCacheEnabled === true ? "on" : "off"}:lattice-${svoLightingOptions.latticeVisibilityEnabled === false ? "off" : "on"}:primary-${svoLightingOptions.primaryTraversal ?? DEFAULT_SVO_LIGHTING_OPTIONS.primaryTraversal}:primary-work-${primaryWorkMapRequested ? "on" : "off"}:tuning-${tuningKey}:without-${disabledRenderStagesKey(disabledStages) || "nothing"}:${this.simulationRunning ? "running" : "paused"}`;
    if (presentationContext !== this.presentationContext) {
      this.presentationContext = presentationContext;
      this.resetPresentationTrace();
    }
    const basis = cameraBasis(camera), position = basis.position;
    // Transport can resume after a small GPU receipt. Keep the last presented
    // image while that frame owns mutable simulation and scene resources.
    // No advance has been admitted yet this draw, so a pending frame here is an
    // earlier draw's and the image on screen is already its own.
    if (presentationHeldByPendingFrame(Boolean(this.gpuFluid?.framePending), false)) {
      return this.currentFrameMetrics(config.methodId, presentationContext, false, cpuTrace?.finish());
    }
    // The owner map is allocated lazily and materialized only once something
    // asks for it. The cell picker reads that same map, so gating the request
    // on a grid overlay left the picker resolving every pixel against a
    // zero-filled texture: row 0 everywhere, whose header decodes as a 1³ leaf
    // at the origin with no couplings. Asking for it whenever the picker is on
    // is what makes a pick land on the cell under the pointer.
    if (gridOverlay?.axis !== "off") {
      this.gpuFluid?.ensureGridDiagnosticTextures?.();
    }
    const sceneRuntime = planSceneRuntime(scene);
    const sparsePresentationRequired = presentationMode === "full-scene";
    // Presentation depth is renderer-owned. The simulation document and its
    // SolidWorld lattice remain unchanged; the live SVO build receives this as
    // the resolution of its disposable derivative only.
    // A wet scene refines only when its method draws from the renderer's own
    // sidecar; a solver-owned world pins every brick at the solver level.
    const environmentRefinementDepth = svoRenderRefinementPermitted(scene, config.methodId)
      ? activeSvoTuning.environmentRefinementDepth : 0;
    const sceneConfig: SimulationRunConfig = sparsePresentationRequired ? {
      ...config,
      values: {
        ...config.values,
        svoDerivedRadiance: svoDerivedRadianceRequired(svoLightingOptions),
        svoEnvironmentBrickRefinementLevels: activeSvoTuning.environmentBrickRefinementLevels,
        svoMeshContours: activeSvoTuning.surfaceMeshContours,
        svoMeshDualContouring: activeSvoTuning.surfaceMeshing === "dual-contouring",
        svoMeshDualMarchingCubes: activeSvoTuning.surfaceMeshing === "dual-marching-cubes",
        svoEnvironmentRefinementDepth: environmentRefinementDepth,
        // Topology, so it belongs in the structural key alongside the depth:
        // toggling the exemption changes which nodes are leaves, and only a
        // rebuilt world can answer that.
        svoEnvironmentPlanarRefinementExemption: activeSvoTuning.environmentPlanarRefinementExemption,
        svoBackdropRefinedRings: environmentRefinementDepth > 0 ? activeSvoTuning.backdropRefinedRings : 0,
      },
    } : config;
    const gpuSceneSourceRequired = sceneRuntime.fluidSolver || sparsePresentationRequired;
    const readyGPUFluid = gpuSceneSourceRequired
      ? this.currentGPUFluid(this.simulationScene ? interactionScene(this.simulationScene) : scene, sceneConfig, presentationMode)
      : undefined;
    // A reset/rebuild leaves the previous water bindings attached until the
    // replacement is ready. Extracting now would read that field with the
    // fallback 1³ grid and shrink its mesh to the minimum allocation. Mixed
    // fields scan their page pool regardless of that grid, overflowing it.
    // Keep the last submitted image until field, dimensions and revision all
    // belong to the ready source (also avoids reading an in-place reseed).
    if (gpuSceneSourceRequired && !readyGPUFluid) {
      return this.currentFrameMetrics(config.methodId, presentationContext, false, cpuTrace?.finish());
    }
    const fluidSource = readyGPUFluid ?? this.gpuFluid;
    const sparseSceneProducer = sparsePresentationRequired ? this.sparseSceneProducer(fluidSource) : undefined;
    // Full scenes publish their room/terrain shell. Fluid-only scenes do not
    // even build the publication inputs: their raster water consumes a retained
    // clear attachment instead.
    if (sparsePresentationRequired) this.publishRenderScene(scene, sparseSceneProducer);
    if (this.liveSolidEditPreview) this.keepLiveSolidEditPreview(scene);
    // Advance authored motion before sampling the scene epoch used by a trace
    // request. The old order keyed the pre-animation scene and encoded against
    // the post-animation arena one frame later.
    if (sparsePresentationRequired) this.advanceLiveSceneAnimation();
    const inspectionWithheld = disabledStages.has("inspection-overlays");
    const pixelTraceRequested = sparsePresentationRequired && Boolean(pixelTrace)
      && !inspectionWithheld;
    // Ahead of the sweep, so a toggled traversal retires the old pipeline and is
    // rebuilt in the same frame rather than one frame later.
    //
    // `capacities.leaves` is the planned leaf set plus the bounded topology
    // mutation reserve (`webgpu-octree-sparse-bricks.ts:1737`), so it is the
    // proxy count the raster primary would emit, known on the CPU without a
    // readback. The presentation texture is the primary's own target and is
    // guaranteed non-undefined this far into the frame (see the early return
    // above), so the ratio is the live term and the document's refinement depth
    // only decides the frames before the world has published.
    if (sparsePresentationRequired) {
      this.applyPrimaryTraversalRequest(svoLightingOptions.primaryTraversal ?? DEFAULT_SVO_LIGHTING_OPTIONS.primaryTraversal, {
        leafBricks: this.svoDrySceneSource?.structural?.capacities.leaves,
        targetPixels: this.presentationTexture.width * this.presentationTexture.height,
        environmentRefinementDepth,
      }, primaryWorkMapRequested, activeSvoTuning.sunlightCacheEnabled, activeSvoTuning.waterShadowsEnabled, svoLightingOptions.coneTracingMode === "raster-ao" && !primaryWorkMapRequested);
    }
    this.ensureRequestedOptionalPipelines([...optionalRendererPipelineRequests(
      gridOverlay, pixelTraceRequested,
      sparsePresentationRequired && activeSvoDiagnostics.stageView !== "off",
      sparsePresentationRequired,
      sceneVesselPresentation(scene) === "outline",
    ), ...(scene.cloth?.length ? ["cloth-surface" as const] : [])]);
    // The probe's answer depends on the scene epoch, the presentation, and the
    // traversal tuning as much as on the pixel. Tracking them as one revision is
    // what lets a pinned ray notice that its numbers describe a frame that has
    // since been replaced — another light, a republished topology, a new budget.
    const traceSceneKey = `${this.svoDryScenePipeline?.sceneEpoch ?? 0}|${presentationContext}|${diagnosticsKey}`;
    if (traceSceneKey !== this.pixelTraceSceneKey) {
      this.pixelTraceSceneKey = traceSceneKey;
      this.pixelTraceSceneRevisionValue += 1;
    }
    // A pinned ray stops probing. A live ray also stops when its target
    // pixel, camera and scene are unchanged: pointer events update a ref, but
    // presentation still runs every animation frame, and the old path turned a
    // stationary cursor into a continuous GPU readback/geometry rebuild loop.
    let pixelTraceRequestKey: string | undefined;
    let pixelTracePixel: readonly [number, number] | undefined;
    if (pixelTraceRequested && pixelTrace) {
      const width = this.presentationTexture.width, height = this.presentationTexture.height;
      pixelTracePixel = [
        Math.min(width - 1, Math.floor(Math.max(0, Math.min(1, pixelTrace.normalizedX)) * width)),
        Math.min(height - 1, Math.floor(Math.max(0, Math.min(1, pixelTrace.normalizedY)) * height)),
      ];
      pixelTraceRequestKey = `${width}x${height}:${pixelTracePixel[0]},${pixelTracePixel[1]}|${camera.azimuth_rad},${camera.elevation_rad},${camera.roll_rad??0},${camera.distance_m},${camera.target_m.x},${camera.target_m.y},${camera.target_m.z},${cameraTanHalfFov(camera)}|${this.pixelTraceSceneRevisionValue}`;
    }
    const pixelTraceNow_ms = performance.now();
    const pixelTraceProbing = pixelTraceRequestKey !== undefined && svoPixelTraceProbeDue(
      pixelTraceRequestKey,
      pixelTrace!,
      this.pixelTraceEncodedRequestKey,
      this.pixelTraceEncodedAt_ms,
      pixelTraceNow_ms,
    );
    if (pixelTraceProbing) {
      this.svoDryScenePipeline?.requestPixelTrace(
        pixelTracePixel![0], pixelTracePixel![1],
      );
    }
    if (!pixelTraceRequested) {
      this.svoDryScenePipeline?.clearPixelTraceRequest();
      this.pixelTraceEncodedRequestKey = "";
      this.pixelTraceEncodedAt_ms = Number.NEGATIVE_INFINITY;
      if (this.latestPixelTraceValue) { this.latestPixelTraceValue = undefined; this.pixelTraceRevisionValue += 1; }
    }
    const interpolate = Boolean(scene.renderProfile?.interpolateWater && this.currentInteractionScene
      && fluidSurfaceRenderMode === "shaded" && (!gridOverlay || gridOverlay.axis === "off" || !composedVisualLayers(gridOverlay)?.visible));
    const transportDepth = config.inFlightDepth ?? BROWSER_GPU_THROUGHPUT_DEPTH;
    // A coupled solve can occupy a whole refresh. Leave one additional slot
    // for an intermediate surface behind it, without queueing another solve
    // or allowing a pane to get ahead of a lockstep comparison.
    const displayDepth = interpolate && this.simulationRunning && transportDepth > 1 ? transportDepth + 1 : transportDepth;
    if (this.presentationsInFlight >= displayDepth) {
      return this.currentFrameMetrics(config.methodId, presentationContext, false, cpuTrace?.finish());
    }
    let gpuInfo = readyGPUFluid?.info;
    // The advance ledger, read across the submission: an admitted advance is
    // the one thing that can make a split-submission solver's frame pending
    // between the draw's entry gate above and the presentation below.
    const accountedSubmittedTime_s = this.gpuAccountedSubmittedTime_s;
    if (readyGPUFluid) {
      gpuInfo = this.submitPreparedGPUFluid(
        readyGPUFluid, time_s, bodies,
        this.simulationRunning ? config.inFlightDepth ?? BROWSER_GPU_THROUGHPUT_DEPTH : 1,
        getMethod(config.methodId).resource,
      );
    }
    const advanceSubmitted = this.gpuAccountedSubmittedTime_s > accountedSubmittedTime_s;
    const stateTime = gpuInfo?.submittedTime_s ?? 0;
    const sameState = readyGPUFluid && presentationHeldForSimulationState(this.simulationRunning,
      stateTime, this.presentedStateTimes.get(readyGPUFluid));
    const pair = this.rigidPresentation;
    const hasPair = interpolate && this.simulationRunning && stateTime > 0 && this.waterPipeline.hasSampleHistory
      && pair && pair.solver === readyGPUFluid && Math.abs(pair.time_s-stateTime)<1e-7;
    const drawTime_ms = performance.now();
    const lastClock = this.waterDisplayClock;
    const displayTime_s = hasPair ? interpolatedWaterTime(stateTime, pair.dt_s, pair.started_ms, drawTime_ms,
      lastClock?.solver === pair.solver && lastClock.generation === pair.generation ? lastClock : undefined) : time_s;
    const fraction = hasPair ? Math.max(-1, Math.min(1, 1 + (displayTime_s - stateTime) / pair.dt_s)) : 1;
    if (readyGPUFluid?.presentationPending
      || presentationHeldByPendingFrame(Boolean(readyGPUFluid?.framePending), advanceSubmitted)
      || (sameState && !(hasPair && fraction > this.previousDisplayFraction))) {
      return this.currentFrameMetrics(config.methodId, presentationContext, false, cpuTrace?.finish());
    }
    this.waterPipeline.setSurfaceInterpolation(interpolate,fraction);
    this.waterPipeline.setFluidDomain(readyGPUFluid?.fluidDomain);
    const requestedSurface = readyGPUFluid
      ? readyGPUFluid.surfaceFieldTexture ?? readyGPUFluid.volumeTexture
      : undefined;
    if (readyGPUFluid && requestedSurface !== this.attachedSurfaceTexture) {
      this.updateRenderSources(
        requestedSurface,
        readyGPUFluid.columnBaseTexture,
        readyGPUFluid.gridCellTexture ?? this.gridCellTexture,
        readyGPUFluid.velocityTexture ?? this.velocityFallbackTexture,
        readyGPUFluid.gridPressureSamplesTexture ?? this.pressureSamplesFallbackTexture,
        readyGPUFluid.gridDivergenceTexture ?? this.scalarFallbackTexture,
        readyGPUFluid.gridPressureTexture ?? this.scalarFallbackTexture,
        readyGPUFluid.volumeTexture,
      );
    }
    // The solver's level-set source changes identity when it re-creates a
    // field or its h-tile capacity reaches or leaves zero: both consumers rebind.
    this.waterPipeline?.setDenseLevelSetVolumeSource(this.gpuFluid?.denseLevelSetVolumeSource);
    this.gridOverlayPipeline?.setDenseLevelSetVolumeSource(this.gpuFluid?.denseLevelSetVolumeSource);
    // Legacy modes bind one source directly; composed Uniform layers pack the
    // selected sources together without increasing the storage-binding budget.
    if (!composesLayers) this.gridOverlayPipeline?.setViewRecords(gridOverlay?.mode === "fine-tiles" ? this.gpuFluid?.tileClassSource
      : gridOverlay?.mode === "solve-window" ? this.gpuFluid?.solveWindowSource : undefined);
    // Layout views are the tiles, importance, grid and pressure layers'
    // records: the view arms them, as it does the markers, so an unwatched
    // frame records none.
    const uniformLayers = composesLayers ? gridOverlay?.layers : undefined;
    this.gpuFluid?.setLayoutViewsEnabled?.(Boolean(gridOverlay?.axis !== "off" && uniformLayers?.visible
      && uniformLayers.enabled.some(id => id === "tiles" || id === "importance" || id === "grid" || id === "pressure")));
    this.gpuFluid?.setSpatialPerformanceEnabled?.(Boolean(gridOverlay?.axis !== "off" && uniformLayers?.visible && uniformLayers.enabled.includes("performance")), uniformLayers?.performance?.sampling === "diagnostic");
    this.gridOverlayPipeline?.setPerformance(this.gpuFluid?.spatialPerformanceSnapshot, uniformLayers, this.presentationTexture.width, this.presentationTexture.height);
    this.gridOverlayPipeline?.setLayers(uniformLayers, this.gpuFluid?.tileClassSource, this.gpuFluid?.solveWindowSource, this.gpuFluid?.gridPressureOrigin, this.gpuFluid?.gridVelocityBoundary, this.gpuFluid?.volumePageSource);
    if (gpuInfo && this.gpuFluid && this.columnBaseTexture && this.gridCellTexture && this.velocityFallbackTexture && this.pressureSamplesFallbackTexture && this.scalarFallbackTexture) {this.gridOverlayPipeline?.setVolume(this.gpuFluid.surfaceFieldTexture??this.gpuFluid.volumeTexture, this.gpuFluid.columnBaseTexture ?? this.columnBaseTexture, this.gpuFluid.gridCellTexture ?? this.gridCellTexture, this.gpuFluid.velocityTexture ?? this.velocityFallbackTexture, this.gpuFluid.gridPressureSamplesTexture ?? this.pressureSamplesFallbackTexture, this.gpuFluid.gridDivergenceTexture ?? this.scalarFallbackTexture, this.gpuFluid.gridPressureTexture ?? this.scalarFallbackTexture, this.gpuFluid.volumeTexture);}
    cpuTrace?.transition({ id: "scene-upload", label: "Scene and field uploads" });
    const packed = this.viewUniformWords;
    const cameraChanging = packed[4] !== Math.fround(position.x) || packed[5] !== Math.fround(position.y)
      || packed[6] !== Math.fround(position.z) || packed[7] !== Math.fround(cameraTanHalfFov(camera))
      || packed[8] !== Math.fround(camera.target_m.x) || packed[9] !== Math.fround(camera.target_m.y)
      || packed[10] !== Math.fround(camera.target_m.z)
      ||packed[104]!==Math.fround(basis.right.x)||packed[105]!==Math.fround(basis.right.y)||packed[106]!==Math.fround(basis.right.z);
    const composedLayers = gridOverlay ? composedVisualLayers(gridOverlay) : undefined;
    const particlesVisible = gridOverlay?.axis !== "off" && (composedLayers
      ? particleLayerShown(composedLayers) : gridOverlay?.mode === "particles");
    // Particle spheres read what the step already keeps. The source is re-read
    // every frame: a solver may alternate two particle buffers.
    if (particlesVisible) this.particleOverlayPipeline?.setSource(this.gpuFluid?.particleSource);
    const fineSource = particlesVisible && composedLayers && particleView(composedLayers) === "fine" ? this.gpuFluid?.particleSource : undefined;
    packed[0] = this.presentationTexture.width;
    packed[1] = this.presentationTexture.height;
    packed[2] = displayTime_s;
    packed[3] = cameraChanging ? SVO_CAMERA_CHANGING_FRAME : -1;
    packed[4] = position.x;
    packed[5] = position.y;
    packed[6] = position.z;
    // cameraPosition.w stores tan(fov/2); cameraTarget.w is pixels per CSS pixel.
    packed[7] = cameraTanHalfFov(camera);
    packed[8] = camera.target_m.x;
    packed[9] = camera.target_m.y;
    packed[10] = camera.target_m.z;
    packed[11] = this.presentationPixelRatio;
    packed[12] = scene.container.width_m;
    packed[13] = scene.container.height_m;
    packed[14] = scene.container.depth_m;
    packed[15] = scene.container.height_m * scene.container.fillFraction;
    packed[16] = activeSvoDiagnostics.maximumTraversalDepth * 512 + activeSvoDiagnostics.maximumNodeVisits;
    packed[17] = scene.voxelDomain.finestCellSize_m;
    packed[18] = Math.min(bodies.length, GPU_RIGID_BODY_CAPACITY);
    // Largest represented pressure-cell width, for the grid overlay palette.
    packed[19] = gpuInfo?.quadtreeMaximumFluidScale ?? 1;
    packed[20] = gpuInfo?.tankCells?.[0] ?? gpuInfo?.nx ?? 1;
    packed[21] = gpuInfo?.tankCells?.[1] ?? gpuInfo?.ny ?? 1;
    packed[22] = gpuInfo?.tankCells?.[2] ?? gpuInfo?.nz ?? 1;
    // Field mode: 1 = raw occupancy, 3 = uniform-layout level set.
    packed[23] = gpuInfo ? (gpuInfo.gridKind === "octree" ? 3 : 1) : 0;
    packed[24] = gridOverlay?.axis === "z" ? 1 : gridOverlay?.axis === "x" ? 2 : gridOverlay?.axis === "y" ? 3 : gridOverlay?.axis === "volume" ? 4 : 0;
    packed[25] = gridOverlay?.position ?? 0.5;
    packed[26] = gpuInfo?.gridKind === "octree" ? 1 : 0;
    packed[27] = (gridOverlay?.mode === "cfl" ? 1 : gridOverlay?.mode === "speed" ? 2 : gridOverlay?.mode === "phi" ? 3 : gridOverlay?.mode === "divergence" ? 4 : gridOverlay?.mode === "pressure" ? 5 : gridOverlay?.mode === "representation" ? 6 : gridOverlay?.mode === "optical" ? 7 : gridOverlay?.mode === "projection" && gpuInfo?.gridKind === "octree" ? 8 : gridOverlay?.mode === "resolution" && gpuInfo?.gridKind === "octree" ? 9 : gridOverlay?.mode === "density" ? 10 : gridOverlay?.mode === "volume-levelset" ? VOLUME_LEVELSET_OVERLAY_MODE_CODE : gridOverlay?.mode === "fine-tiles" ? FINE_TILES_OVERLAY_MODE_CODE : gridOverlay?.mode === "solve-window" ? SOLVE_WINDOW_OVERLAY_MODE_CODE : 0);
    packed[28] = environmentIndex(environmentId);
    packed[29] = gpuInfo?.lastDt_s ?? 0;
    packed[30] = gpuInfo?.maxSpeed_m_s ?? 0;
    packed[31] = 0;
    // Scene terrain now lives in its own binding. The dormant terrain header
    // (x=0) can carry atmospheric range without enabling legacy terrain.
    packed[33] = scene.lighting?.environment?.aerialPerspective_m ?? 0;

    // Lanes 100..103 are the hover rim: the owner range under the cursor, its
    // strength, and the falloff exponent. Appended at the end so every other
    // shader's view of this buffer is byte-identical.
    packed[100] = this.hoverHighlight?.first ?? 0; packed[101] = this.hoverHighlight?.last ?? 0;
    packed[102] = this.hoverHighlight ? .45 : 0; packed[103] = this.hoverHighlight ? 2.6 : 0;
    packed.set([basis.right.x,basis.right.y,basis.right.z,scene.fluid.optics?.windRippleSlope ?? 0],104);
    this.device.queue.writeBuffer(this.uniformBuffer, 0, packed);
    // A fixed camera can retain the dry view or its static geometry outside CPU-owned body bounds.
    // The visibility key ignores only simulation-only uniform lanes; scene,
    // camera and receiver changes still invalidate it. Water-shadow variants
    // explicitly refuse reuse because optical coverage changes independently.
    // Bodies that nothing can move (static, unheld, unposed) are scenery for this
    // key; their drawn state is keyed below, where the drawn roster is final.
    this.svoDryScenePipeline?.setRasterVisibilityView(sparsePresentationRequired
      && (!bodies.length || this.currentInteractionScene || rigidRosterHasFixedPoses(bodies)) ? packed : undefined);
    // A paused placement or carry still needs fresh render records. The rigid
    // system uploads only changed commands/roster entries, preserving GPU-owned
    // poses for all other bodies without spending a simulation step.
    // Running interactive physics uploads the body roster in advanceExternalRigidStep.
    // Replaying the previous display pose here also invalidates the solver's
    // cold-region and solid-boundary caches after every presentation.
    if (!this.currentInteractionScene || !this.simulationRunning) this.gpuFluid?.syncRigidBodies?.(bodies);
    // Interactive poses are CPU-owned; presentation may animate independently
    // of the capsule uploaded to the fluid solver.
    const residentRigidBuffer = this.currentInteractionScene ? undefined : this.gpuFluid?.rigidRenderBuffer;
    // A dry scene has no rigid solver: a body with a prescribed pose is posed
    // here, at the time the presented state reached (the cloth's clock, which
    // poses the same track for its contact), and published as a resident
    // solver's readback is, so picking, cuts and gizmos see the drawn frame.
    if (!residentRigidBuffer && !this.currentInteractionScene)
      bodies = this.posePrescribedDryBodies(scene, bodies, readyGPUFluid?.info.submittedTime_s ?? time_s);
    if (hasPair) {
      bodies=bodies.map(body=>{
        const from = fraction < 0 ? pair.older : pair.previous, to = fraction < 0 ? pair.previous : pair.current;
        const id=body.description.id, a=from.find(b=>b.description.id===id), b=to.find(b=>b.description.id===id);
        if(!a || !b)return body;
        if(fraction===1)return {...body,position_m:b.position_m,renderOrientation:b.renderOrientation??b.orientation};
        const p=a.position_m,q=b.position_m, r=a.renderOrientation??a.orientation, t=b.renderOrientation??b.orientation;
        const sign=r.w*t.w+r.x*t.x+r.y*t.y+r.z*t.z<0?-1:1;
        const alpha = fraction < 0 ? 1+fraction : fraction;
        const w=1-alpha, v=alpha*sign;
        return {...body,position_m:{x:w*p.x+alpha*q.x,y:w*p.y+alpha*q.y,z:w*p.z+alpha*q.z},
          renderOrientation:quaternionNormalize({w:w*r.w+v*t.w,x:w*r.x+v*t.x,y:w*r.y+v*t.y,z:w*r.z+v*t.z})};
      });
    }
    if (residentRigidBuffer) {
      this.gpuFluid?.setSelectedRigidBody?.(bodies.findIndex((body) => body.description.id === selectedBodyId));
    } else {
      const bodyData = this.bodyUploadWords;
      bodyData.fill(0);
      bodies.slice(0, GPU_RIGID_BODY_CAPACITY).forEach((body, index) => {
        const offset = index * 16;
        const shape = body.description.shape;
        const skin = rigidAppearanceSkin(body.description);
        const robotExtent = robotRenderExtent(body);
        const half = skin?.half ?? robotExtent ?? (shape === "sampled-volume" ? rigidSampledGeometry(body.description).renderHalfExtent_m : sceneShapeRenderHalfExtent_m(shape, body.description.dimensions_m));
        const orientation = body.renderOrientation ?? body.orientation;
        const color = SCENE_SHAPE_PALETTE_LINEAR[sceneShapeCode(shape)];
        bodyData.set([body.position_m.x, body.position_m.y, body.position_m.z, rigidAppearanceSkin(body.description)?.radius ?? robotRenderRadius(body) ?? boundingRadius(body)], offset);
        bodyData.set([half[0], half[1], half[2], skin?.shape ?? (robotExtent ? BUB_RENDER_SHAPE : shape === "rounded-plate" ? ROUNDED_PLATE_RENDER_TAG : shape === "sampled-volume" ? SAMPLED_VOLUME_RENDER_TAG : sceneShapeCode(shape))], offset + 4);
        bodyData.set([orientation.w, orientation.x, orientation.y, orientation.z], offset + 8);
        bodyData.set([color[0], color[1], color[2], body.description.renderHidden ? -1 : rigidControlOwnerId(body.description) === selectedBodyId ? 1 : 0], offset + 12);
      });
      this.device.queue.writeBuffer(this.bodyBuffer, 0, bodyData);
    }
    const surfaceBodies=bodies.slice(0,GPU_RIGID_BODY_CAPACITY).map(body=>body.description);
    const rigidCuts=this.rigidCutRenderAtlas??=new RigidCutRenderAtlas(this.device);
    rigidCuts.setBodies(surfaceBodies);this.waterPipeline.setRigidSurfaceCuts(rigidCuts.view);
    if (sparsePresentationRequired) {
      const bodyCount = Math.min(bodies.length, GPU_RIGID_BODY_CAPACITY), tanHalfFov = cameraTanHalfFov(camera);
      const presentWidth = this.presentationTexture.width, presentHeight = this.presentationTexture.height;
      const bodyBounds = this.currentInteractionScene && bodies.length && !residentRigidBuffer
        ? rigidScreenBounds(this.bodyUploadWords, bodyCount, basis, tanHalfFov, presentWidth, presentHeight) : undefined;
      // The pixels the bodies can relight: their spheres and swept shadows, grown by the contact AO radius (rigid-shade-bounds.ts).
      const shadeInputs = bodyBounds && this.svoDryScenePipeline?.bodyShadeInputs([scene.container.width_m, scene.container.height_m, scene.container.depth_m]);
      this.svoDryScenePipeline?.setCpuBodyScreenBounds(bodyBounds, shadeInputs ? {
        shadow: rigidShadowScreenBounds(this.bodyUploadWords, bodyCount, basis, tanHalfFov, presentWidth, presentHeight, shadeInputs.towardLights, shadeInputs.domainMin.y, shadeInputs.contactRadius_m),
        spheres: rigidBoundingSpheres(this.bodyUploadWords, bodyCount), towardLights: shadeInputs.towardLights,
      } : undefined);
      this.svoDryScenePipeline?.setRigidSurfaceBodies(surfaceBodies);
      this.svoDryScenePipeline?.setFixedRigidPresentation(fixedRigidPresentationKey(bodies, selectedBodyId), surfaceBodies);
      this.svoDryScenePipeline?.setRigidBodyCount(bodies.length, svoDryRigidBounds(bodies, this.rigidBoundsScratch));
    }
    // Reduced-rate cone lighting is the production default: quarter-axis-rate
    // prepass + full-resolution relight, with 0.5 retained by the quality tier.
    if (sparsePresentationRequired) {
      this.svoDryScenePipeline?.setLightingOptions({ ...svoLightingOptions,
        ...(primaryWorkMapRequested && svoLightingOptions.coneTracingMode === "raster-ao" ? { coneTracingMode: "exact" as const } : {}),
        coneLightingScale: activeSvoTuning.coneLightingScale });
      this.svoDryScenePipeline?.setRenderTuning(activeSvoTuning, readyGPUFluid === undefined);
    }
    // Its own channel, taken every frame: a withheld stage is an encode-time
    // decision and must never reach the code that rebuilds shaders or bundles.
    this.svoDryScenePipeline?.setDisabledStages(disabledStages);
    // The stage overlay is the one reader of the packed-surface and
    // identity-media planes besides rigid picking; without it the mesh pass
    // keeps them in tile memory.
    this.svoDryScenePipeline?.setIdentityPlanesInspected(activeSvoDiagnostics.stageView !== "off");
    this.waterPipeline.setDisabledStages(disabledStages);
    this.waterPipeline.setReflectionMode(svoLightingOptions.waterReflectionMode ?? "screen-space");
    this.waterPipeline.setWorldRefractionEnabled(svoLightingOptions.waterWorldRefractionEnabled === true);
    this.waterPipeline.setThinSheets(svoLightingOptions.waterThinSheetsEnabled ?? waterThinSheets());
    this.waterPipeline.setLensBloomOptions(svoLightingOptions.lensBloom ?? { enabled: false });
    this.prepareLensBloom(this.waterPipeline);
    const worldWaterRequested = sparsePresentationRequired && (svoLightingOptions.waterReflectionMode === "world-space" || svoLightingOptions.waterWorldRefractionEnabled === true);
    if (worldWaterRequested && this.svoDryScenePipeline) {
      void this.svoDryScenePipeline.ensureWaterWorldReflections().catch(() => { /* Status publishes the compilation error below. */ });
    }
    this.waterPipeline.setWorldReflectionEncoder(worldWaterRequested
      ? (reflectionEncoder, inputs) => this.svoDryScenePipeline?.encodeWaterWorldReflections(reflectionEncoder, inputs) ?? false
      : undefined);

    cpuTrace?.transition({ id: "command-encoding", label: "Presentation command encoding" });
    const traceRequestedAt_ms = measurementInstrumentationEnabled ? performance.now() : 0;
    // Pass instrumentation forces Metal encoder breaks. Keep it out of ordinary
    // frames: one frame in twelve is enough for a stable live readout without
    // turning diagnostics into the sustained renderer workload.
    const presentationTraceSamplingFrame = measurementInstrumentationEnabled
      && this.presentationTraceFrameCounter++ % 12 === 0;
    const shouldTracePresentation = presentationTraceSamplingFrame
      && !this.presentationTracePending;
    const presentationTraceSampleId = shouldTracePresentation
      ? ++this.presentationTraceSampleId
      : 0;
    const presentationTrace = shouldTracePresentation
      && GPUPassTimestampRecorder.supported(this.device)
      ? new GPUPassTimestampRecorder(this.device, 512, "presentation pass timestamps")
      : undefined;
    const presentationQueueTrace = shouldTracePresentation
      ? new GPUQueueWallPerformanceTraceRecorder(
        presentationTraceSampleId,
        "presentation",
        presentationContext,
      )
      : undefined;
    const frameSubmits = presentationTrace || !this.frameSubmitSeams.size ? undefined : splitSubmitEncoder(this.device, "Fluid Lab frame");
    const rawEncoder = frameSubmits?.encoder ?? this.device.createCommandEncoder({ label: "Fluid Lab frame" });
    const encoder = presentationTrace?.instrument(rawEncoder) ?? rawEncoder;
    // Every path names its own stages now. The six-phase partition that used to
    // stand in for the non-SVO frame named stages *by position*, so a frame
    // that skipped one silently relabelled every stage after it; the water
    // pipeline's own seams are a strictly finer and strictly honest partition
    // of the same encode, and they close on both arms.
    /**
     * Close one stage of the frame.
     *
     * The phase label is looked up from the stage id rather than written here,
     * so the encoder seam and the panel row cannot drift apart. Empty stages
     * share the next boundary and therefore measure as exact zeroes.
     */
    const closeStage = (stage: RenderFrameStageId) => {
      const phase = RENDER_FRAME_STAGE_PLUGINS[stage].phase;
      presentationTrace?.completePhase(phase);
      if (frameSubmits && this.frameSubmitSeams.has(stage)) frameSubmits.submitSoFar();
    };
    // Incremental voxelization: the only work in the frame that changes the
    // structure everything below marches. Withholding it freezes the world at
    // whatever was already built rather than emptying it, which is why this is
    // the one ablation whose image stays correct for a stationary scene.
    if (sparsePresentationRequired && !disabledStages.has("sparse-world-build")) {
      // The producers close the four world stages themselves, from inside the
      // maintenance they encode: topology, voxelization, derived lighting and
      // the radiance feedback window are four different schedules, and one seam
      // over all of them could report none of them. Two producers can run, and
      // the second one's seams merge into the first's entries.
      // Raster AO consumes opacity only. Keep radiance storage for a mode switch,
      // but withdraw its publication and omit its maintenance until it is needed.
      for (const producer of new Set([fluidSource, sparseSceneProducer])) {
        if (producer instanceof WebGPULiveSvoScene) {
          producer.setRadianceEnabled(svoLightingOptions.coneTracingMode !== "raster-ao"
            || svoLightingOptions.globalIlluminationEnabled === true);
        }
      }
      fluidSource?.encodeSceneMaintenance?.(encoder, closeStage);
      if (sparseSceneProducer !== fluidSource) sparseSceneProducer?.encodeSceneMaintenance?.(encoder, closeStage);
    }
    if (residentRigidBuffer) encoder.copyBufferToBuffer(residentRigidBuffer, 0, this.bodyBuffer, 0, GPU_RIGID_BODY_CAPACITY * 16 * 4);
    // The same records, on their way to the host. See `publishRigidBodyPoses`.
    //
    // Issued while the simulation runs, which is the whole point: the solver
    // owns rigid motion from t=0 onward, so a gizmo fed only by paused frames
    // stays pinned where the body was authored while the body itself falls out
    // from under it. "Live frames never map solver state" is the rule for
    // `readStats`, which maps a buffer the solver owns; this maps a
    // renderer-owned staging copy, double-buffered and skipped whenever both
    // slots are still in flight, so it neither blocks the queue nor paces it.
    const poseStaging = residentRigidBuffer && bodies.length > 0
      ? this.encodeRigidBodyPoseReadback(encoder, residentRigidBuffer) : undefined;
    // Copies rather than passes, but they are commands between two seams, and
    // a seam that does not own them charges them to a neighbour.
    closeStage("rigid-pose-mirror");
    if (sparsePresentationRequired) {
      this.svoDryScenePipeline?.setRigidMotionSource(this.gpuFluid?.rigidMotionBuffer);

    }
    let svoEncoded = false;
    const clothSurfaces = this.gpuFluid?.clothSurfaces ?? [];
    const clothSources = this.gpuFluid?.clothRenderSources ?? [];
    if (this.clothSurfaceRenderer) this.clothSurfaceRenderer.setSources(clothSources);
    this.svoDryScenePipeline?.setTriangleShadowCasters(clothSources.map((source) => ({ key: source.document.id, positions: source.positions,
      triangles: source.triangles, triangleCount: source.triangleCount, origin_m: source.origin_m, revision: source.revision, tick: source.tick })));
    if (clothSurfaces.length) publishSceneClothSurfaces(scene, clothSurfaces);
    this.clothPublicationScene = scene;
    // Cloth is drawn over the dry target; a still-view reuse of that target
    // must not keep the previous pose (it smeared a falling cloth into a band).
    const clothPresentationKey = clothSources.map((s) => `${s.document.id}:${s.revision}:${s.tick}`).join("|");
    if (clothPresentationKey !== this.clothPresentationKey) {
      this.clothPresentationKey = clothPresentationKey;
      this.svoDryScenePipeline?.invalidateStillFrame();
    }
    let requestedBundleStatus = this.svoDryScenePipeline?.presentationBundleStatus;
    const drySceneReplacement = (
      replacementEncoder: GPUCommandEncoder,
      target: GPUTexture | GPUTextureView,
    ) => {
      // Primary visibility is deliberately recomputed every frame. A paused
      // or stationary frame is still a real traversal measurement; no
      // coherence key is published to the dry-scene renderer.
      const replacementResult = this.svoDryScenePipeline?.encode(replacementEncoder, target, closeStage) ?? false;
      svoEncoded = Boolean(replacementResult);
      requestedBundleStatus = this.svoDryScenePipeline?.presentationBundleStatus;
      if (requestedBundleStatus?.state === "failed") {
        this.optionalPipelineFailures.set("svo-dry-scene", requestedBundleStatus.detail);
      } else if (replacementResult && this.svoDryScenePipeline) {
        this.optionalPipelineFailures.delete("svo-dry-scene");
      }
      const clothDepth = this.svoDryScenePipeline?.gBufferTextures?.hardwareDepth;
      if (replacementResult && typeof replacementResult === "object" && clothDepth && this.clothSurfaceRenderer) {
        this.clothSurfaceRenderer.encode(replacementEncoder, replacementResult.sampledTargetView, clothDepth.createView());
        closeStage("cloth-surface");
      }
      return replacementResult;
    };
    // The Fine view's skin: rebuilt from the particles before the water draws
    // its interfaces, which take it beside the level set.
    const fineSurface = fineSource && this.particleSurfacePipeline?.encode(encoder, fineSource, {
      container_m: [scene.container.width_m, scene.container.height_m, scene.container.depth_m],
      settings: gridOverlay?.particleSurface ?? DEFAULT_PARTICLE_SURFACE_SETTINGS,
      revision: gpuInfo?.surfaceRevision ?? gpuInfo?.encodedSteps ?? 0,
    }) ? this.particleSurfacePipeline : undefined;
    this.waterPipeline.setExtraSurface(fineSurface?.geometry);
    this.waterPipeline.setDetailSurfaces(this.gpuFluid?.detailSurfaces ?? []);
    // The Water view: the records themselves join the water's interfaces.
    this.waterPipeline.setParticleWater(particlesVisible && composedLayers && particleView(composedLayers) === "water" ? this.gpuFluid?.particleSource : undefined,
      [scene.container.width_m, scene.container.height_m, scene.container.depth_m]);
    this.waterPipeline.setSceneHasFluid(Boolean(sceneRuntime.fluidSolver));
    // Who draws the bodies. A full-scene presentation rasters them into the SVO
    // dry G-buffer; a fluid-only one runs no dry scene at all, so the water
    // pipeline authors the same attachment itself. Zero here is not "no bodies"
    // but "not yours" — the roster is unchanged, the renderer of it is not.
    this.waterPipeline.setRigidBodyCount(sparsePresentationRequired ? 0 : bodies.length);
    // Resolving the water key walks every scenery light candidate. Resolve the
    // immutable document once and refresh after lighting, terrain or pipeline edits.
    const optics = this.opticsSource;
    if (!optics || optics.scene !== scene || optics.environment !== environmentId ||
      optics.pipeline !== this.waterPipeline || optics.sparse !== sparsePresentationRequired ||
      optics.revision !== this.renderSceneRevision || optics.terrainStamp !== this.renderSceneTerrainContentStamp) {
      const sceneLighting = sparsePresentationRequired ? svoSceneLighting(scene) : scene.lighting;
      const waterDirectional = sparsePresentationRequired
        ? waterKeyDirectionalFromSceneLights(
          buildSvoSceneLights(scene).records,
          [0, 0.5 * scene.container.height_m, 0],
        ) ?? sceneLighting?.directional
        : sceneLighting?.directional;
      this.waterPipeline.setSceneOptics({
        optics: scene.fluid.optics,
        environment: svoEnvironmentLightingRecord(environmentId, 1, sparsePresentationRequired ? svoSceneEnvironmentLightingOptions(scene) : sceneLighting?.environment),
        directional: waterDirectional,
        grade: sceneLighting?.grade,
        terrain: scene.terrain,
        terrainContentStamp: this.renderSceneTerrainContentStamp,
        container: { width_m: scene.container.width_m, depth_m: scene.container.depth_m },
      });
      this.opticsSource = {scene,environment:environmentId,sparse:sparsePresentationRequired,
        revision:this.renderSceneRevision,terrainStamp:this.renderSceneTerrainContentStamp,pipeline:this.waterPipeline};
    }
    // Whitewater: the Motion accumulation over this frame's dry depth, encoded by the water once the dry scene is
    // drawn, for its composite to light (water-aeration.ts).
    const aerationSource = waterAeration() ? this.gpuFluid?.particleSource : undefined;
    const aerationOverlay = aerationSource?.motionEnergy ? this.aerationOverlay : undefined;
    aerationOverlay?.setSource(aerationSource);
    this.waterPipeline.setAerationEncoder(aerationOverlay ? (aerationEncoder) => aerationOverlay.encodeAccumulation(
      aerationEncoder, sparsePresentationRequired ? this.pixelTraceSceneDepthView() : undefined, {
        camera: {
          position_m: [basis.position.x, basis.position.y, basis.position.z],
          forward: [basis.forward.x, basis.forward.y, basis.forward.z],
          right: [basis.right.x, basis.right.y, basis.right.z],
          up: [basis.up.x, basis.up.y, basis.up.z],
          tanHalfFov: cameraTanHalfFov(camera),
          aspect: viewportAspect(this.presentationTexture!.width, this.presentationTexture!.height),
        },
        viewportWidth: this.presentationTexture!.width,
        viewportHeight: this.presentationTexture!.height,
        container_m: [scene.container.width_m, scene.container.height_m, scene.container.depth_m],
        depthNear_m: SVO_DRY_SCENE_REVERSED_Z_NEAR_M,
        gravity_m_s2: [scene.fluid.gravity_m_s2.x, scene.fluid.gravity_m_s2.y, scene.fluid.gravity_m_s2.z],
      }) : undefined);
    // Everything encoded so far — world maintenance, rigid copies, coverage —
    // is the source band; the water/SVO pipelines cross their own boundaries.
    const rasterResult = this.waterPipeline.encode(
      encoder, this.presentationTexture,
      gpuInfo?.tankCells?.[0] ?? gpuInfo?.nx ?? 1, gpuInfo?.tankCells?.[1] ?? gpuInfo?.ny ?? 1, gpuInfo?.tankCells?.[2] ?? gpuInfo?.nz ?? 1,
      gpuInfo?.surfaceRevision ?? gpuInfo?.encodedSteps ?? 0,
      sparsePresentationRequired ? drySceneReplacement : undefined,
      closeStage,
      false,
      sparsePresentationRequired ? "require-dry-scene" : "clear",
      !this.simulationRunning,
      undefined,
      // A paused manual step gets one repaint. Its newly published surface
      // must therefore displace the retained mesh even if that repaint lands
      // inside the ordinary 60 Hz extraction cadence window. So must a running
      // solver's: a draw that passed presentationHeldForSimulationState shows
      // a state not presented before, and pipelined advances present in pairs
      // a few milliseconds apart. Pacing the second one's surface away drew
      // everything read live from the solver (the particle layer, fogged and
      // hidden by this surface) against the surface of the step before.
      !this.simulationRunning || (gpuInfo?.submittedTime_s ?? 0) > 0,
      fluidSurfaceRenderMode,
    );
    if (!rasterResult) throw new Error("Water optics pipeline is not ready");
    const pendingLiveSvo = this.pendingLiveSvoPresentation;
    const startupMesh = this.svoDryScenePipeline?.surfaceMeshStatus;
    if (pendingLiveSvo?.attached && !pendingLiveSvo.submitted && startupMesh?.state === "pending") {
      const label = startupMesh.buildPhase === "capacity" ? "Expanding raster mesh storage"
        : `Building raster mesh · ${startupMesh.completedBricks ?? 0} / ${startupMesh.totalBricks ?? "…"} bricks`;
      if (this.svoPipelineProgress?.label !== label) {
        this.svoPipelineProgress = { label, completed: 8, total: SVO_PRESENTATION_STARTUP_STAGES.length };
        this.onStatus({ state: "initializing", ...this.svoPipelineProgress, phase: "warmup",
          startedAt_ms: pendingLiveSvo.startedAt_ms, kind: "startup", retainingPrevious: false,
          resource: svoPresentationResourcePlugin });
      }
    } else if (pendingLiveSvo && surfaceMeshConstructionFailed(startupMesh)) {
      this.failPendingLiveSvoPresentation(new Error(startupMesh?.detail ?? "Raster mesh construction failed"));
    }
    const initialLiveSvoSubmission = pendingLiveSvo
      && !pendingLiveSvo.submitted
      && pendingLiveSvo.attached
      && pendingLiveSvo.solver === readyGPUFluid
      && pendingLiveSvo.source === this.svoDrySceneSource
      && svoEncoded
      // A fenced empty frame does not establish that raster startup has
      // finished. The mesh receipt is copied after the GPU's draw publication.
      // Smooth reconstruction withholds the mesh by policy; traversal is then
      // the intended primary, including on spherical vessels (figure 8).
      && surfaceMeshAllowsLiveStartup(this.svoDryScenePipeline?.surfaceMeshStatus)
      ? pendingLiveSvo
      : undefined;
    if (initialLiveSvoSubmission?.submit()) {
      this.onStatus({
        state: "initializing", label: SVO_PRESENTATION_STARTUP_STAGES[9], phase: "presentation",
        completed: 9, total: SVO_PRESENTATION_STARTUP_STAGES.length, startedAt_ms: initialLiveSvoSubmission.startedAt_ms, kind: "startup", retainingPrevious: false,
        resource: svoPresentationResourcePlugin,
      });
    }
    this.svoPickingAvailable = svoEncoded;
    this.lastSvoPickingBodies = this.svoPickingAvailable ? bodies.slice(0, GPU_RIGID_BODY_CAPACITY) : [];
    const silhouetteRefinementStatus = this.svoDryScenePipeline?.silhouetteRefinementStatus;
    const lightingVisibilityStatus = this.svoDryScenePipeline?.lightingVisibilityStatus;
    const worldWaterStatus = worldWaterRequested ? this.svoDryScenePipeline?.waterWorldReflectionStatus : undefined;
    this.publishEffectiveRendererStatus(resolveEffectiveRendererStatus({
      required: sparsePresentationRequired,
      pipelineAvailable: this.svoPipelineAvailable,
      pipelineCompiling: this.optionalPipelineTasks.has("svo-dry-scene")
        || requestedBundleStatus?.state === "compiling"
        || silhouetteRefinementStatus?.state === "compiling"
        || worldWaterStatus?.state === "compiling",
      pipelineFailure: worldWaterStatus?.state === "failed" ? worldWaterStatus.detail : silhouetteRefinementStatus?.state === "failed"
        ? silhouetteRefinementStatus.detail
        : this.optionalPipelineFailures.get("svo-dry-scene"),
      pipelinePending: worldWaterStatus?.state === "compiling" ? worldWaterStatus.detail : requestedBundleStatus?.state === "compiling"
        ? requestedBundleStatus.detail
        : silhouetteRefinementStatus?.state === "compiling" ? silhouetteRefinementStatus.detail : undefined,
      sourceAvailable: this.svoSourceAvailable,
      terrainSupported: true,
      materialsSupported: this.svoMaterialsSupported,
      lightingSupported: this.svoLightingSupported,
      svoEncoded,
      requestedFeature: worldWaterRequested ? {
        state: worldWaterStatus?.state === "ready" ? "ready" : worldWaterStatus?.state === "failed" ? "failed" : "pending",
        detail: worldWaterStatus?.detail ?? "Preparing world water optics",
      } : undefined,
      contractFailure: this.svoPublicationFailure,
      silhouetteRefinement: silhouetteRefinementStatus,
      lightingVisibility: lightingVisibilityStatus,
      surfaceMesh: this.svoDryScenePipeline?.surfaceMeshStatus,
      terminalCounts: this.svoDrySceneSource?.structural?.terminalCounts,
    }));
    // Render stage views replace the composited image with a decode of a plane
    // an earlier pass published. Encoded first among the inspection overlays so
    // structural overlays and the ray-trace decoration still draw over it, and
    // strictly read-only, so the frame it explains is the frame that shipped.
    if (activeSvoDiagnostics.stageView !== "off" && !inspectionWithheld && this.svoStageOverlay?.ready && svoEncoded) {
      const sceneExtent = Math.hypot(scene.container.width_m, scene.container.height_m, scene.container.depth_m);
      this.svoStageOverlay.encode(
        encoder, this.presentationTexture.createView(),
        activeSvoDiagnostics.stageView, activeSvoDiagnostics.lightSlot,
        this.presentationTexture.width, this.presentationTexture.height,
        camera.distance_m + sceneExtent,
        { ...(this.svoDryScenePipeline?.stagePlanes ?? {}), sceneRadiance: this.waterPipeline.drySceneRadianceView,
          cameraTanHalfFov: cameraTanHalfFov(camera),
          sceneExtent_m: [scene.container.width_m,scene.container.height_m,scene.container.depth_m] },
      );
    }
    // The gather is a compute pass over published topology, so it is encoded
    // whether or not any overlay drew this frame — but it is inspection work,
    // and the inspection switch withholds it with the rest so the frame being
    // measured is not paying for its own measurement.
    // The readback is pumped after the submit, not here: `mapAsync` puts the
    // buffer into a pending map state immediately, and a buffer with a map
    // pending may not appear in a submit — including the very submit that
    // carries this copy. Mapping before submitting rejects the whole command
    // buffer, so the frame that was gathering the cell also fails to present.
    if (gridOverlay && gridOverlay.axis !== "off" && !inspectionWithheld) {
      const overlayView=this.presentationTexture.createView();
      // Spheres first, so the plane's layers read over them.
      if(particlesVisible){
        this.particleOverlayPipeline?.encode(encoder,overlayView,this.pixelTraceSceneDepthView(),{
          camera: {
            position_m: [basis.position.x, basis.position.y, basis.position.z],
            forward: [basis.forward.x, basis.forward.y, basis.forward.z],
            right: [basis.right.x, basis.right.y, basis.right.z],
            up: [basis.up.x, basis.up.y, basis.up.z],
            tanHalfFov: cameraTanHalfFov(camera),
            aspect: viewportAspect(this.presentationTexture.width, this.presentationTexture.height),
          },
          viewportWidth: this.presentationTexture.width,
          viewportHeight: this.presentationTexture.height,
          container_m: [scene.container.width_m, scene.container.height_m, scene.container.depth_m],
          depthNear_m: SVO_DRY_SCENE_REVERSED_Z_NEAR_M,
          // A composed layer carries its own opacity; as a planeless view of
          // its own, the slice control is the opacity, as it is for markers.
          opacity: composedLayers ? layerOpacity(composedLayers, "particles") : gridOverlay.position,
          view: composedLayers ? particleView(composedLayers) : undefined,
          gravity_m_s2: [scene.fluid.gravity_m_s2.x, scene.fluid.gravity_m_s2.y, scene.fluid.gravity_m_s2.z],
          // Simple water is a murky body the spheres sit in, not a surface
          // they are drawn over.
          water: fluidSurfaceRenderMode === "simple" ? this.waterPipeline.simpleWaterInterfaces : undefined,
          waterFront: this.waterPipeline.simpleWaterInterfaces,
          spray: fineSurface?.particleField ? {
            field: fineSurface.particleField,
            radiusScale: (gridOverlay.particleSurface ?? DEFAULT_PARTICLE_SURFACE_SETTINGS).spraySize,
            opacity: (gridOverlay.particleSurface ?? DEFAULT_PARTICLE_SURFACE_SETTINGS).sprayOpacity,
          } : undefined,
        });
      }
      // Generic texture fields and compact paper publications each own both
      // their slice and ray-integrated volume presentation.
      if(gridOverlay.mode==="particles"){/* no plane pass */}
      else if(!composedLayers||sliceLayersShown(composedLayers))this.gridOverlayPipeline?.encode(encoder,overlayView);
    }
    if (pixelTraceRequested && pixelTrace && !inspectionWithheld) {
      // The probe re-traces the requested pixel against the topology this frame
      // just drew from, and the overlay draws the trace decoded from the last
      // readback. One frame of latency, no stall.
      //
      // A pinned trace stops probing altogether. Re-tracing the same pixel from
      // a moved camera would quietly answer a different ray, which is the exact
      // opposite of freezing one; the recorded world-space work is what the
      // overlay keeps drawing while the camera orbits around it. A refresh is the
      // one exception, and only the caller can tell that it is the same ray.
      if (pixelTraceProbing && this.svoDryScenePipeline?.encodePixelTrace(encoder)) {
        this.pixelTraceEncodedSceneRevision = this.pixelTraceSceneRevisionValue;
        this.pixelTraceEncodedRequestKey = pixelTraceRequestKey!;
        this.pixelTraceEncodedAt_ms = pixelTraceNow_ms;
      }
    }
    // One assembled draw for every decoration any pass contributed this frame.
    const vesselOutlineActive = sceneVesselPresentation(scene) === "outline";
    if (!inspectionWithheld || vesselOutlineActive) {
      this.encodeDecorationOverlay(
        encoder, basis, cameraTanHalfFov(camera), scene,
        !inspectionWithheld && pixelTraceRequested ? pixelTrace : undefined);
    }
    // Closed after the probes and the decoration draw, not before them: the
    // seam is what attributes their passes, and closing early charged every
    // probe to the upscale row.
    // Closed whether or not anything drew: a stage that encoded nothing is a
    // zero the panel can state, where a missing seam is a silence some other
    // row ends up answering for.
    closeStage("inspection-overlays");
    // The swap-chain texture is acquired and cleared either way: a frame that
    // never wrote it would leave the compositor showing an older one, so a
    // withheld blit would read as "free" while the image stopped updating for a
    // reason nothing on screen could explain.
    const present = !disabledStages.has("present");
    let displayBindings = this.upscaleBindGroup;
    let displayPipeline = scene.renderProfile?.edgeAntialiasing ? this.antialiasPipeline! : this.upscalePipeline;
    if (present && scene.renderProfile?.edgeAntialiasing && this.activeRenderScale < 1) {
      // FXAA examines edges one source texel apart. Filter them once on the
      // shaded grid, then let the sampler enlarge that image for the display.
      if (!this.filteredPresentation) {
        const texture = this.device.createTexture({ label: "Antialiased playback image",
          size: [this.presentationTexture.width, this.presentationTexture.height], format: this.format!,
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
        const view = texture.createView();
        const bindings = this.device.createBindGroup({ layout: this.upscalePipeline.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: view }, { binding: 1, resource: this.upscaleSampler! }] });
        this.filteredPresentation = { texture, view, bindings };
      }
      const filter = encoder.beginRenderPass({ label: "Antialias at shaded resolution", colorAttachments: [
        { view: this.filteredPresentation.view, loadOp: "clear", storeOp: "store", clearValue: [0,0,0,1] },
      ] });
      filter.setPipeline(this.antialiasPipeline!);
      filter.setBindGroup(0, this.upscaleBindGroup);
      filter.draw(3);
      filter.end();
      displayBindings = this.filteredPresentation.bindings;
      displayPipeline = this.upscalePipeline;
    }
    const upscalePass=encoder.beginRenderPass({colorAttachments:[{view:this.context.getCurrentTexture().createView(),clearValue:{r:0.0194,g:0.0145,b:0.0097,a:1},loadOp:"clear",storeOp:"store"}]});
    if (present) {
      upscalePass.setPipeline(displayPipeline);
      upscalePass.setBindGroup(0, displayBindings);
      upscalePass.draw(3);
    }
    upscalePass.end();
    closeStage("present");
    const presentationTraceResolved = presentationTrace?.resolve(encoder) ?? false;
    if (presentationTrace && !presentationTraceResolved) presentationTrace.destroy();
    // Every admitted advance precedes this presentation in the same WebGPU
    // queue. One end-of-presentation completion therefore retires both without
    // an extra queue-wide promise between simulation and rendering.
    const completedGPUAdvances = this.pendingGPUAdvanceCompletions.splice(0);
    // Capture after presentation maintenance, including paused live edits. A
    // later standalone checkpoint waits behind newly queued frames and holds
    // this presentation's throughput slot for an unnecessary second submission.
    const readPresentationHealth = this.gpuFluid?.captureSimulationHealth?.(encoder);
    const presentationCommands = encoder.finish();
    presentationQueueTrace?.begin();
    this.device.queue.submit([presentationCommands]);
    this.particleSurfacePipeline?.pumpStats();
    this.previousDisplayFraction = fraction;
    this.waterDisplayClock = hasPair ? { solver: pair.solver, generation: pair.generation, time_s: displayTime_s, drawnAt_ms: drawTime_ms } : undefined;
    if (readyGPUFluid) this.presentedStateTimes.set(readyGPUFluid, readyGPUFluid.info.submittedTime_s ?? 0);
    const presentationHealth = readPresentationHealth?.();
    // Mapping can overlap completion. Always drain the receipt, even if a
    // solver rebuild makes the presentation callback below obsolete.
    void presentationHealth?.catch(() => {});
    this.presentationsInFlight+=1;
    const completedPresentationDevice=this.device;
    const submittedAt_ms = playbackBudget === undefined ? undefined : performance.now();
    let presentationRetired=false;
    const retirePresentation=()=>{
      if(presentationRetired)return;
      presentationRetired=true;
      this.presentationsInFlight=Math.max(0,this.presentationsInFlight-1);
    };
    const presentationCompletion = completedPresentationDevice.queue.onSubmittedWorkDone();
    const validatedFluid = this.gpuFluid;
    void presentationCompletion.then(async ()=>{
      if (submittedAt_ms !== undefined) this.playbackBudget.observeCompletion(performance.now() - submittedAt_ms);
      if(!this.lifecycle.open
        ||this.device!==completedPresentationDevice||this.gpuFluid!==validatedFluid){
        retirePresentation();
        return;
      }
      if (presentationHealth) await presentationHealth;
      else await validatedFluid?.assertSimulationHealthy?.(presentationCompletion);
      retirePresentation();
      if(this.lifecycle.open&&this.device===completedPresentationDevice&&this.gpuFluid===validatedFluid){
        this.completedPresentations+=1;
        this.retireGPUAdvances(completedGPUAdvances);
      }
    }).catch((error: unknown) => {
      retirePresentation();
      if (this.device === completedPresentationDevice) {
        if (error instanceof SimulationFailureError) { this.stopAfterSimulationFailure(error); return; }
        this.onStatus({ state: "unavailable", label: `GPU submission failed: ${error instanceof Error ? error.message : String(error)}`, failure: error instanceof SimulationFailureError ? error.failure : undefined, resource: webGPUPlatformResourcePlugin });
      }
    });
    if (poseStaging) this.publishRigidBodyPoses(poseStaging, bodies.slice(0, GPU_RIGID_BODY_CAPACITY).map((body) => body.description.id),scene);
    if (pixelTraceProbing) this.pumpPixelTraceReadback();
    const presentationQueueTraceRead = presentationQueueTrace?.read({ onSubmittedWorkDone: () => presentationCompletion });
    const presentationStageTraceRead = presentationTraceResolved && presentationTrace
      ? presentationTrace.readSemanticFrontierTrace({
        sampleId: presentationTraceSampleId,
        lane: "presentation",
        context: presentationContext,
        capturedAt_ms: traceRequestedAt_ms,
      }).catch(() => undefined)
      : undefined;
    const presentationTraceRead = presentationStageTraceRead
      ? presentationStageTraceRead.then((stages) => stages ?? presentationQueueTraceRead)
      : presentationQueueTraceRead;
    if (presentationTraceRead) {
      this.presentationTracePending = true;
      const sampledContext = presentationContext;
      void Promise.all([presentationTraceRead, presentationStageTraceRead, presentationQueueTraceRead]).then(([trace, stages, queue]) => {
        const instrumentation = usePerformanceInstrumentationStore.getState();
        if (!trace || !this.lifecycle.open || this.presentationContext !== sampledContext
          || !instrumentation.enabled || instrumentation.enabledAt_ms > traceRequestedAt_ms) return;
        this.latestPresentationTrace = trace;
        this.latestPresentationStageTrace = stages;
        this.latestPresentationQueueTrace = queue;
        if (!this.simulationRunning) this.pausedPresentationRevision += 1;
      }).catch(() => {
        presentationTrace?.destroy();
      }).finally(() => {
        this.presentationTracePending = false;
      });
    }
    void this.waterPipeline.completeSurfaceDiagnostics(presentationCompletion);
    this.waterPipeline.completeLensBloomFrame(presentationCompletion);
    // The ordinary completion callback only retires a throughput slot and feeds
    // FPS evidence. First-frame startup additionally needs proof that its exact
    // submission completed before publishing renderer authority.
    if(initialLiveSvoSubmission){
      const presentationDevice=this.device;
      void presentationCompletion.then(async()=>{
        if(!this.lifecycle.open||this.device!==presentationDevice)return;
        if(initialLiveSvoSubmission)this.settleLiveSvoPresentation(initialLiveSvoSubmission);

      }).catch(()=>{ /* Device loss is reported by device.lost. */ });
    }
    return this.currentFrameMetrics(
      config.methodId,
      presentationContext,
      true,
      cpuTrace?.finish(),
    );
  }

  destroy(): void {
    // Dispose succeeds once, after a failure too, so teardown runs exactly once.
    if (!this.lifecycle.dispose()) return;
    const fluid = this.gpuFluid;
    const sidecar = this.svoSceneSidecar;
    this.gpuFluid = undefined;
    this.svoSceneSidecar = undefined;

    this.pendingLiveSvoPresentation = undefined;
    this.svoPickingAvailable = false;
    this.lastSvoPickingBodies = [];
    this.solverBuild?.abort.abort();
    this.solverBuild = undefined;
    this.resetGPUQueueTracking();
    this.gpuFluidGeneration += 1;
    try { fluid?.destroy(); } catch { /* Device loss can invalidate solver resources first. */ }
    try { sidecar?.destroy(); } catch { /* Device loss can invalidate sparse scene resources first. */ }
    for (const retired of this.retiredGPUFluids) { try { retired.destroy(); } catch { /* Best-effort cleanup after device loss. */ } }
    this.retiredGPUFluids.clear();
    try { this.waterPipeline?.destroy(); } catch { /* Best-effort cleanup after device loss. */ }
    try { this.gridOverlayPipeline?.destroy(); } catch { /* Best-effort cleanup after device loss. */ }
    try { this.particleOverlayPipeline?.destroy(); } catch { /* Best-effort cleanup after device loss. */ }
    try { this.aerationOverlay?.destroy(); } catch { /* Best-effort cleanup after device loss. */ }
    try { this.particleSurfacePipeline?.destroy(); } catch { /* Best-effort cleanup after device loss. */ }
    try { this.svoDryScenePipeline?.destroy(); } catch { /* Best-effort cleanup after device loss. */ }
    try { this.clothSurfaceRenderer?.destroy(); } catch { /* Best-effort cleanup after device loss. */ }
    try { this.rigidCutRenderAtlas?.destroy(); } catch { /* Best-effort cleanup after device loss. */ }
    for (const resource of [this.filteredPresentation?.texture, this.presentationTexture, this.fluidTexture, this.columnBaseTexture, this.gridCellTexture, this.velocityFallbackTexture, this.pressureSamplesFallbackTexture, this.scalarFallbackTexture, this.uniformBuffer, this.bodyBuffer, ...this.rigidPoseReadbacks]) {
      try { resource?.destroy(); } catch { /* Best-effort cleanup during hot reload. */ }
    }
    this.rigidPoseReadbacks = [];
    if (this.device) invalidateGPUCompilationManager(this.device, "renderer destroyed");
    try { this.device?.destroy(); } catch { /* The device may already be lost. */ }
  }

  /**
   * Abort new work immediately, then wait for every host-side initialization
   * transaction that can still publish a resource. Callers may release their
   * external exclusivity lease only after this promise resolves.
   */
  shutdown(): Promise<void> {
    if (this.shutdownPromise) return this.shutdownPromise;
    const initialization = this.initializationPromise;
    const solverInitialization = this.solverBuild?.settled;
    const optionalInitializations = [...this.optionalPipelineTasks.values()];
    this.destroy();
    this.shutdownPromise = Promise.allSettled([
      ...(initialization ? [initialization] : []),
      ...(solverInitialization ? [solverInitialization] : []),
      ...optionalInitializations,
    ]).then(() => {});
    return this.shutdownPromise;
  }
}
