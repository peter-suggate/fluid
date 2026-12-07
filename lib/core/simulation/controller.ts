import { ProjectileSimulation } from "./projectiles";
import { environmentCatalogPending } from "../voxel-environments";
import { meshAssetDistanceFieldReady, sceneMeshAssetIds } from "../imported-assets/asset-library";
import { publishSolidPatches } from "../voxel-editor/transaction";
import { sessionToolHost } from "../voxel-editor/session-host";
import { GPU_RIGID_BODY_CAPACITY } from "../rigid-capacity";
import { sceneRenderTuning } from "../scene-render-profile";
import { SceneInteractionHost } from "../../interaction/runtime/host";
import type { InteractionFluidDriver } from "../../interaction/runtime/physics";
import { interactionCapabilityBindings } from "./interaction-capabilities";
import { sceneEqualExcept } from "../scene-comparison";
import { methodConfigurationImpact } from "../method-lifecycle";
import { validateMethodConfiguration } from "../stores/method-store";
import { hostTransportBlockReason, hostTransportFailure } from "./host-transport-status";
import { BUILD_ID, canonicalScene, cloneScene, parseScene, type RunState, type SceneDescription } from "../model";
import { nextRigidBodyIndex, adoptRigidBodyRoster, boundingRadius, cloneRigidBodies, createBodyDescription, initializeRigidBodies, initializeRigidBody, rigidDiagnostics, type RigidBodyState, type RigidStepDiagnostics } from "../rigid-body";
import type { RigidBodyDescription } from "../model";
import type { RigidShape, Vec3 } from "../model";
import { BROWSER_GPU_THROUGHPUT_DEPTH, sceneEditRequiresReset } from "../webgpu-renderer";
import type { RendererFrameMetrics } from "../webgpu-renderer";
import { getMethod } from "../method-registry";
import { findSceneDefinition, getSceneDefinition } from "../scenes";
import {
  sceneCardForDefinition,
  sceneDefinitionCamera,
  sceneDefinitionTakesLattice,
  sceneDocumentAtLattice,
  type SceneCard,
} from "../scene-definition";
import { svoSceneryDetailCellSize_m, svoSceneryRefinementDepth, SVO_ENVIRONMENT_REFINEMENT_DEPTH_MAXIMUM, SVO_ENVIRONMENT_REFINEMENT_DEPTH_MINIMUM } from "../../svo/pipeline/svo-render-tuning";
import { terrainSampleShape } from "../terrain";
import { sceneStoneQuery, withSceneStoneQuery } from "../stone-look-controls";
import { sceneCanopyQuery, withSceneCanopyQuery } from "../tree-canopy-controls";
import { sceneRimQuery, withSceneRimQuery } from "../vessel-rim-controls";
import { savedSceneCard } from "../scene-cards";
import { sceneOverrideClearPlan } from "../scene-overrides";
import { SCENE_STARTERS } from "../empty-scene";
import { useShellStore } from "../stores/shell-store";
import { defaultSession, type PaneId, type PaneSession } from "../session/session";
import { historySceneCopy, type EditorHistorySnapshot } from "../stores/history-store";
import type { GPUQuality } from "../gpu-quality";
import { gpuStatusAcceptsRebuild } from "../gpu-status";
import { takesLiveSolidEdits, type MethodParamValue } from "../method-contract";
import { sameSolidPatchList } from "../solid-patch-list";
import { solidEditQueue } from "../voxel-editor/solid-edit-queue";
import { drawnBodies, emptyPerformanceReport } from "../stores/diagnostics-store";
import { carryOrientation } from "../editor-carry";
import { carryAlong, carryGear, carryHold, carryTilt, carryTiltDegrees, carryWalk, type BodyHold, type CarryHold } from "./body-hold";
import {
  gpuPhysicsPerformanceActivityFrameId,
  synthesizePerformanceActivityFrame,
  type ActivityFrameIdentity,
} from "../performance-activity";
import { usePerformanceActivityStore } from "../stores/performance-activity-store";
import { usePerformanceInstrumentationStore } from "../stores/performance-instrumentation-store";
import { collapseGPUFixedSteps } from "./gpu-clock";
import { LOCKSTEP_IN_FLIGHT_DEPTH, PaneClockHost, PRIMARY_PANE_ID, type PaneClockReport } from "./pane-clock";
import { applyHostRunState, hostResetPlan, paneResetPlan } from "./pane-transport";
import { safeBrowserGPUBringupEnabled } from "../gpu-startup";
import { planSceneRuntime, sceneAdvancesOnClock } from "../scene-runtime";
import { addSceneryNode, createSceneryNodeAt, scenerySelectionId, sceneryIdFromSelection } from "../editor-scenery";
import { findSceneryNode, withoutSceneryNode } from "../scenery-edit";
import { scaleScene as scaleSceneBy, sceneScaleOption, sceneScaleSummary, type SceneScaleAxis, type SceneScaleFactor } from "../scene-scale";
import { sceneLatticeDimensions } from "../scene-lattice";
import { fluidBodyBox, fluidBodyBoxPatch, scaleFluidBodyVolume } from "../editor-fluid-body";
import type { SceneDraftSubject } from "../stores/scene-draft-store";
import type { SceneryPropKind } from "../stores/ui-store";
import {
  browserSceneLibraryStorage,
  readSceneLibrary,
  saveSceneToLibrary,
  type SceneLibraryEntry,
} from "../scene-library";
import {
  combineMainThreadPerformanceTraces,
  CPUPerformanceTrace,
  performanceTraceMatchesLane,
  type PerformanceTrace,
} from "../performance-trace";
import { effectiveSimulationStep_s, methodPinsSimulationStep } from "../simulation-step";
import { sharePaneStep } from "./shared-pane-step";

export type BodyDragPhase = "start" | "move" | "end";

const MAX_BODIES = GPU_RIGID_BODY_CAPACITY;

/**
 * The mutable runtime one pane's document owns.
 *
 * Everything here is a property of *a document being edited and advanced*, not
 * of the product's transport: the rigid roster the solver is stepping, the
 * kinematic constraint a hand is holding a body with, the gesture waiting to be
 * committed, and how recently this pane published a performance report. A
 * second pane is a second document, so a second one of these — which is the
 * whole reason editing geometry in B used to edit A: one roster, one pending
 * edit and one carry served both panes.
 *
 * What stays on the controller instead, because it is the *host's*: the clock,
 * the run state, the rate readout, and the CPU trace of the host tick.
 */
/**
 * How much of the studio a scene open is allowed to take with it.
 *
 * The library front door is a clean entry: arriving at a card means arriving at
 * the scene its author intended, so it resets the solver, the quality, the
 * tuning and every view setting. That is the default and it stays the default.
 *
 * `retainConfiguration` is the other gesture, and the one the studio's scene
 * selector makes: swapping the document *under a standing experiment*. Here the
 * solver, its parameters, the raised instrument and the field slice are the
 * experiment — the reader set them up in order to look at something — and a
 * scene swap that silently re-chose them would end the experiment rather than
 * move it. It matters most in compare mode, where those keys are shared with
 * the other pane: a reset would be recorded as a diff nobody asked for, or
 * pushed onto pane A through a padlocked group. The camera is the deliberate
 * exception; see `docs/ab-compare-handoff.md`.
 */
export interface OpenSceneCardOptions {
  readonly retainConfiguration?: boolean;
}

/** What closing an edit gesture may ask for. */
export interface EditCommitOptions {
  /** Merged onto the document before the gesture is judged. */
  readonly patch?: Partial<SceneDescription>;
  /** Asks for a re-seed; `sceneEditRequiresReset` decides (see `EditGesture.commit`). */
  readonly reseed?: boolean;
  /** Names the pause a lattice rebuild costs, for drafts that move the lattice. */
  readonly announceRebuild?: string;
}

/**
 * An open direct-manipulation gesture, as `beginEdit`/`beginDraft` hand it out.
 *
 * A pane holds at most one. Only the handle that opened it can close it, so a
 * continuation that resumes after its gesture ended some other way — a scene
 * opened over it, a realm swapped under it — closes nothing, instead of
 * closing whatever gesture happens to be open by then.
 */
export interface EditGesture {
  readonly label: string;
  /** True until the gesture is committed, cancelled or abandoned. */
  readonly open: boolean;
  /**
   * Land the gesture: its draft, then `patch`, onto the document, judged
   * against the pre-gesture snapshot — one undo entry and one re-seed decision,
   * or nothing when the document ends where it began.
   */
  commit(options?: EditCommitOptions): boolean;
  /**
   * Drop the draft. Document writes the gesture already made — a held dial's,
   * or an edit that joined it — stay, and are recorded like a commit's.
   */
  cancel(): void;
}

/** The pane's open gesture: the document as it stood when the gesture began. */
interface OpenEditGesture {
  readonly label: string;
  readonly snapshot: EditorHistorySnapshot;
  readonly draft: boolean;
  /** An edit that joined this gesture asked for a re-seed. */
  reseedOwed: boolean;
}

interface PaneRuntime {
  projectiles?: ProjectileSimulation;
  interaction?: SceneInteractionHost;
  interactionScene?: SceneDescription;
  interactionFluid?: InteractionFluidDriver;
  interactionPending?: Promise<void>;
  interactionEpoch?: number;
  committingInteraction?: boolean;
  interactionWatch?: () => void;
  /** Rigid states the renderer advances; rebuilt by `reset`, adopted by edits. */
  bodies: RigidBodyState[];
  /** The pane's one kinematic hold (carry, throw or gizmo), re-applied every step it survives; see `BodyHold`. */
  hold?: BodyHold;
  /** Ends a carry when the selection leaves the carried body; set only while carrying. */
  holdWatch?: () => void;
  /** The open direct-manipulation gesture; see `EditGesture`. */
  gesture?: OpenEditGesture;
  acceptLiveSolidEdit?: (next: SceneDescription, base: SceneDescription) => Promise<void>;
  /**
   * The newest document the compare mirror handed this pane whose solids it has
   * still to check. One slot, because the mirror hands over whole documents: a
   * later one replaces an earlier one rather than following it.
   */
  mirroredSolidEdit?: { scene: SceneDescription; presetId: string };
  /** The mirrored document being checked now; the mirror offering it again is not a second edit. */
  mirroredSolidEditInFlight?: SceneDescription;
  /** Ends the wait for a busy pane to come free with a mirrored document owing. */
  mirroredSolidEditWatch?: () => void;
  /** This pane's report cadence — two panes must not throttle each other. */
  lastPerformanceReportAt_ms: number;
  lastPerformanceReportContext: string;
}

function createPaneRuntime(): PaneRuntime {
  return {
    bodies: [],
    lastPerformanceReportAt_ms: 0,
    lastPerformanceReportContext: "",
  };
}

/** Only CPU work recorded while encoding this exact GPU advance may share its
 * retained frame. Reporting cadence is not a join key: the renderer and
 * controller traces observed when readback completes can belong to later
 * animation frames. */
export function matchingPhysicsCPUTrace(
  physics: PerformanceTrace | undefined,
  cpu: PerformanceTrace | undefined,
  capture: Readonly<{ sampleId: number; context: string; frameId: string }> | undefined,
): PerformanceTrace | undefined {
  if (!physics || !cpu
    || !capture
    || !performanceTraceMatchesLane(physics, "gpu", "physics")
    || !performanceTraceMatchesLane(cpu, "cpu", "main-thread")
    || physics.sampleId !== cpu.sampleId
    || capture.sampleId !== physics.sampleId) return undefined;
  const fallbackSuffix = ":queue-wall-fallback";
  const physicsContext = physics.context.endsWith(fallbackSuffix)
    ? physics.context.slice(0, -fallbackSuffix.length)
    : physics.context;
  if (capture.context !== physicsContext || cpu.context !== physicsContext) return undefined;
  const expectedFrameId = gpuPhysicsPerformanceActivityFrameId({
    sampleId: physics.sampleId,
    context: physicsContext,
  });
  return capture.frameId === expectedFrameId ? cpu : undefined;
}

/** A completed GPU sample may only use its encoding trace. Latest controller
 * and renderer callbacks remain useful for CPU-only reports, but are never a
 * fallback join for an asynchronously completed physics frame. */
export function performanceReportCPUTrace(input: Readonly<{
  physics?: PerformanceTrace;
  physicsCPU?: PerformanceTrace;
  physicsCaptureIdentity?: Readonly<{ sampleId: number; context: string; frameId: string }>;
  controllerCPU?: PerformanceTrace;
  rendererCPU?: PerformanceTrace;
  context: string;
}>): PerformanceTrace | undefined {
  if (input.physics) {
    return matchingPhysicsCPUTrace(
      input.physics,
      input.physicsCPU,
      input.physicsCaptureIdentity,
    );
  }
  return combineMainThreadPerformanceTraces(
    [input.controllerCPU, input.rendererCPU]
      .filter((trace): trace is PerformanceTrace => trace !== undefined),
    input.context,
  );
}

export { collapseGPUFixedSteps };
export { PRIMARY_PANE_ID } from "./pane-clock";

export const MIN_SHARED_STEP_S = 0.001;
export const MAX_SHARED_STEP_S = 0.05;

export function clampSharedStepSize(step_s: number): number {
  if (!Number.isFinite(step_s)) return 0.004;
  const wholeMilliseconds = Math.round(step_s * 1000) / 1000;
  return Math.min(MAX_SHARED_STEP_S, Math.max(MIN_SHARED_STEP_S, wholeMilliseconds));
}

export function sharedStepNumerics(
  numerics: SceneDescription["numerics"],
  step_s: number,
): SceneDescription["numerics"] {
  const sharedStep_s = clampSharedStepSize(step_s);
  return { ...numerics, fixedDt_s: sharedStep_s, maxDt_s: sharedStep_s };
}

/**
 * The live document each snapshot was copied from.
 *
 * A snapshot is a copy, so nothing in it but the patch list can be compared to
 * a later document by identity. The document it was taken from can: store
 * documents are replaced and never written, so a field the later document
 * still holds as the same object has not changed.
 */
const snapshotDocuments = new WeakMap<EditorHistorySnapshot, SceneDescription>();

/**
 * Whether `committed` differs from the document `snapshot` was taken from:
 * what comparing the canonical text of the two answers, without writing either
 * out when the edit was to the voxels alone.
 *
 * A voxel gesture appends strokes, and a patch list of another length is
 * another document whatever else it holds. A gesture that wrote nothing leaves
 * the very document it began on, or one that holds the same object in every
 * field. Only what neither settles (a field replaced, a patch list rewritten
 * at the same length) is compared whole.
 */
function documentChangedSince(snapshot: EditorHistorySnapshot, committed: SceneDescription): boolean {
  if (committed.solidVoxels.length !== snapshot.scene.solidVoxels.length) return true;
  const source = snapshotDocuments.get(snapshot);
  if (source) {
    if (committed === source) return false;
    const fields = Object.keys(committed) as (keyof SceneDescription)[];
    if (fields.length === Object.keys(source).length
      && fields.every((field) => Object.hasOwn(source, field) && committed[field] === source[field])) return false;
  }
  return canonicalScene(committed) !== canonicalScene(snapshot.scene);
}

/**
 * Owns the mutable runtime the render loop needs at 60 Hz — rigid-body
 * states, accumulators, pending GPU impulse loads — and publishes
 * serializable snapshots into the zustand stores. UI actions that must
 * rebuild runtime state (scene loads, body edits, resets) are methods here so
 * stores stay pure data.
 */
export class SimulationController {
  /**
   * The host clock. One target, N pane completions: single-pane mode is the
   * one-pane case of the same barrier, not a separate path.
   */
  private clock = new PaneClockHost();
  /**
   * The realm each pane authors, runs and reports in.
   *
   * Pane A is the module-level default store set, so a single-pane product is
   * this map with one entry and every `this.session(...)` below resolves to
   * exactly the store objects this controller always read. That equality is
   * what lets the migration land as a pure refactor.
   */
  private paneSessions = new Map<PaneId, PaneSession>([[PRIMARY_PANE_ID, defaultSession]]);
  /**
   * The document runtime each pane is editing and advancing, keyed the same way
   * as its realm. Pane A's entry exists from construction, so a single-pane
   * product is this map with one entry and every `this.runtime(...)` below
   * resolves to exactly the fields this controller used to hold directly.
   */
  private paneRuntimes = new Map<PaneId, PaneRuntime>([[PRIMARY_PANE_ID, createPaneRuntime()]]);
  private lastClock: number | null = null;
  private interactionTimer?: ReturnType<typeof setTimeout>;
  private rateWallClock = 0;
  private rateSimTime = 0;
  private safeBrowserStepConsumed = false;
  private cpuTickTraceSampleId = 0;
  private pendingCpuTickTrace?: PerformanceTrace;
  private sharedPaneStep?: ReturnType<typeof sharePaneStep>;

  /**
   * Safe bring-up allows one bounded STEP per page load, and this latch is the
   * only record of it: the transport reads it back rather than keeping its own
   * flag, which locked the button on a click the barrier had refused.
   */
  safeBrowserStepSpent(): boolean {
    return this.safeBrowserStepConsumed;
  }

  private safeBrowserBringup(): boolean {
    return typeof location !== "undefined" && safeBrowserGPUBringupEnabled(location.search);
  }

  private webgpuTransportReady(): boolean {
    return !hostTransportBlockReason([...this.paneSessions.values()]) && [...this.paneSessions].every(([id, pane]) => !pane.scene.getState().scene.interaction?.entities.length || this.interaction(id).getView().readiness.state === "ready");
  }

  constructor() {
    // Pane A, and only pane A: the controller is constructed once, with the
    // module-level realm, before any compare pane can exist.
    const scene = this.session(PRIMARY_PANE_ID).scene.getState().scene;
    // A reset lands on a different scene, so a proposal made against the old
    // one describes nothing. Drop it before anything can draw from it.
    this.session(PRIMARY_PANE_ID).sceneDraft.getState().clearDraft();
    const runtime = this.runtime(PRIMARY_PANE_ID);
    runtime.projectiles = scene.rigidBodies.some(body => body.launcher) ? new ProjectileSimulation() : undefined;
    runtime.bodies = initializeRigidBodies(scene.rigidBodies);
    this.publishBodies(rigidDiagnostics(runtime.bodies, scene.fluid.gravity_m_s2));
    // Open on an empty selection: with no gizmo on screen the first drag
    // orbits the scene, which is what someone arriving at a viewport expects.
    // Selecting is the user's move to make.
    this.session(PRIMARY_PANE_ID).ui.getState().select(undefined);
  }

  /** The target every pane's transport advances toward. */
  time(): number { return this.clock.targetTime(); }
  /** The slowest pane's completed state: the time the product is actually at. */
  completedTime(): number { return this.clock.completedTime(); }
  currentBodies(paneId: PaneId = PRIMARY_PANE_ID): RigidBodyState[] { return this.runtime(paneId).bodies; }

  /** Stable pane-local service consumed by the interactive editor and input adapter. */
  interaction(paneId: PaneId = PRIMARY_PANE_ID): SceneInteractionHost {
    const runtime = this.runtime(paneId), session = this.session(paneId);
    if (runtime.interaction) return runtime.interaction;
    runtime.interactionScene = session.scene.getState().scene;
    const capabilities = interactionCapabilityBindings({
      scene: () => session.scene.getState().scene,
      publishSolid: (label, base, patches) => {
        if (!runtime.acceptLiveSolidEdit) return Promise.reject(new Error("this pane takes no live solid edit yet"));
        const tool = sessionToolHost(session, runtime.acceptLiveSolidEdit);
        tool.begin(label);
        // A played game's dig leaves the bodies to the round: their cuts never reach the document (revert restores them).
        return publishSolidPatches(tool, base, patches, { bodies: "pass" });
      },
      fluid: () => this.runtime(paneId).interactionFluid,
      revert: () => { this.revertScene(paneId); },
      open: sceneId => this.loadPreset(sceneId, paneId),
      sceneExists: sceneId => findSceneDefinition(sceneId) !== undefined,
      fail: reason => { this.setRunState("paused"); session.runtime.getState().setNotice(reason, "warn"); },
    });
    const host = new SceneInteractionHost(runtime.interactionScene, {
      fluid: runtime.interactionFluid, capabilities,
      transport: action => action === 'reset' ? this.resetAll() : this.setRunState(action === 'play' ? 'running' : 'paused'),
      published: bodies => { runtime.bodies = bodies; this.publishBodies(undefined, paneId); },
      commitScene: (scene, label, impact) => {
        this.recordHistory(label, undefined, paneId);
        runtime.committingInteraction = true;
        try {
          runtime.interactionScene = scene;
          if(impact==='reset')this.reset(scene, undefined, paneId);
          else session.scene.getState().setScene(scene,session.scene.getState().presetId);
        }
        finally { runtime.committingInteraction = false; }
        runtime.bodies = host.currentBodies(); this.publishBodies(undefined, paneId);
      },
    });
    runtime.interaction = host;
    runtime.interactionWatch = session.scene.subscribe(state => {
      if (runtime.committingInteraction || state.scene === runtime.interactionScene) return;
      runtime.interactionScene = state.scene;
      void host.replaceScene(state.scene).catch(error => session.runtime.getState().setNotice(String(error), 'warn'));
    });
    void host.ready.catch(error => session.runtime.getState().setNotice(String(error), 'warn'));
    return host;
  }

  attachInteractionFluid(paneId: PaneId, driver: InteractionFluidDriver): () => void {
    const runtime = this.runtime(paneId);
    runtime.interactionFluid = driver; runtime.interaction?.setFluidDriver(driver);
    if (this.session(paneId).scene.getState().scene.interaction?.entities.length) this.interaction(paneId);
    return () => {
      const current = this.runtime(paneId);
      if (current.interactionFluid !== driver) return;
      current.interactionFluid = undefined; current.interaction?.setFluidDriver(undefined);
      current.interaction?.releaseInput();
    };
  }

  private projectilesReady(): boolean {
    for (const [id, pane] of this.paneSessions) {
      if (!this.runtime(id).projectiles) continue;
      const scene = pane.scene.getState().scene;
      if (!this.runtime(id).acceptLiveSolidEdit || pane.ui.getState().voxelStrokePending
        || environmentCatalogPending(scene) || !sceneMeshAssetIds(scene).every(meshAssetDistanceFieldReady)) return false;
    }
    return true;
  }

  private advanceProjectiles(dt: number) {
    for (const [id, session] of this.paneSessions) {
      const runtime = this.runtime(id);
      if (!runtime.projectiles) continue;
      const scene = session.scene.getState().scene;
      const patches = runtime.projectiles.step(scene, runtime.bodies, this.clock.targetTime(), dt);
      this.publishBodies(undefined, id);
      if (!patches.length) continue;
      const host = sessionToolHost(session, runtime.acceptLiveSolidEdit!);
      host.begin("Broadside impact");
      void publishSolidPatches(host, scene, patches, { bodies: "pass" }).catch(error => {
        if (session.scene.getState().scene !== scene) return;
        this.setRunState("paused");
        session.runtime.getState().setNotice(String(error), "warn");
      });
    }
  }

  private advanceInteractions(dt: number) {
    for (const [paneId, session] of this.paneSessions) {
      if (!session.scene.getState().scene.interaction?.entities.length) continue;
      const runtime = this.runtime(paneId), host = this.interaction(paneId);
      if (runtime.interactionPending || host.getView().readiness.state !== 'ready') continue;
      const time = host.getView().snapshot?.time_s ?? 0;
      if (time + dt > this.clock.targetTime() + 1e-8) {
        // A pressure receipt can arrive between refreshes. Wake at the next
        // physical deadline so a slightly early refresh doesn't cost a full frame.
        if (typeof window !== "undefined" && this.clock.canAcceptNextStep() && this.paneSessions.size === 1
          && this.interactionTimer === undefined && session.runtime.getState().runState === "running") {
          const due = (this.lastClock ?? performance.now()) + 1000 * (dt - this.clock.pendingTime_s());
          this.interactionTimer = setTimeout(() => {
            this.interactionTimer = undefined;
            if (this.paneSessions.size === 1 && session.runtime.getState().runState === "running" && !document.hidden)
              this.tick(performance.now());
          }, Math.max(1, Math.ceil(due - performance.now())));
        }
        continue;
      }
      const epoch = runtime.interactionEpoch ?? 0;
      const pending = host.advance(dt).then(() => {
        if (epoch === (runtime.interactionEpoch ?? 0)) this.gpuAdvanceCompleted(host.getView().snapshot!.time_s, paneId);
      }).catch(error => { if (epoch === (runtime.interactionEpoch ?? 0)) { this.setRunState('paused'); session.runtime.getState().setNotice(String(error), 'warn'); } })
        .finally(() => {
          if (runtime.interactionPending !== pending) return;
          runtime.interactionPending = undefined;
          // A display refresh may have arrived while Box3D was waiting for the
          // pressure receipt. Admit any already-due tick immediately, retaining
          // the same target clock, one-step barrier and pause/reset semantics.
          if (epoch === (runtime.interactionEpoch ?? 0) && this.paneSessions.size === 1
            && session.runtime.getState().runState === "running") this.tick(performance.now());
        });
      runtime.interactionPending = pending;
    }
  }

  // ---- panes -------------------------------------------------------------

  /**
   * Adopt a controller retained across a Fast Refresh. Field initializers run
   * in the constructor, which a retained instance never re-enters, so the host
   * clock of a session that started before this module was edited has to be
   * rebuilt from whatever clock fields that instance still carries. Losing it
   * would strand the live draw loop on a target that never advances again.
   */
  adoptRetainedRuntime() {
    const retained = this as unknown as {
      clock?: PaneClockHost;
      paneSessions?: Map<PaneId, PaneSession>;
      paneRuntimes?: Map<PaneId, PaneRuntime>;
      simulationTime?: number;
      gpuCompletedTime?: number;
      bodies?: RigidBodyState[];
      lastPerformanceReportAt_ms?: number;
      lastPerformanceReportContext?: string;
    };
    // A controller retained from before the realm ledger existed has no map at
    // all, and `this.session()` would throw on the very first draw.
    if (!(retained.paneSessions instanceof Map) || retained.paneSessions.size === 0) {
      this.paneSessions = new Map<PaneId, PaneSession>([[PRIMARY_PANE_ID, defaultSession]]);
    }
    // Same for the document runtime, but this one carries live state a refresh
    // must not drop: the rigid roster the GPU is mid-advance on. A controller
    // from before the runtime was per pane held it as fields; migrate it into
    // pane A's rather than starting the roster empty, which would strand the
    // draw loop on a scene with no bodies until the next reset.
    if (!(retained.paneRuntimes instanceof Map) || retained.paneRuntimes.size === 0) {
      this.paneRuntimes = new Map<PaneId, PaneRuntime>([[PRIMARY_PANE_ID, {
        ...createPaneRuntime(),
        bodies: Array.isArray(retained.bodies) ? retained.bodies : [],
        lastPerformanceReportAt_ms: retained.lastPerformanceReportAt_ms ?? 0,
        lastPerformanceReportContext: retained.lastPerformanceReportContext ?? "",
      }]]);
    }
    if (retained.clock && typeof retained.clock.targetTime === "function") {
      // A clock built by the previous evaluation of this module holds the live
      // pane registrations and completions as its own properties but answers to
      // an old prototype. Re-point it exactly as the controller itself is
      // re-pointed; `instanceof` cannot be used here for the same reason.
      Object.setPrototypeOf(retained.clock, PaneClockHost.prototype);
      this.refreshSharedPaneStep();
      return;
    }
    // Older sessions kept the clock as three fields on the controller.
    const target = Number.isFinite(retained.simulationTime) ? retained.simulationTime ?? 0 : 0;
    const completed = Number.isFinite(retained.gpuCompletedTime) ? retained.gpuCompletedTime ?? 0 : 0;
    this.clock = new PaneClockHost();
    if (target > 0) this.clock.step(target);
    if (completed > 0) this.clock.completeAdvance(completed);
  }

  /**
   * The realm a call belongs to.
   *
   * Unnamed callers are pane A, which is why every method below takes its pane
   * as a defaulted trailing argument: the product's existing call sites keep
   * meaning exactly what they meant, and a compare host names the pane it is
   * acting for.
   */
  session(paneId: PaneId = PRIMARY_PANE_ID): PaneSession {
    return this.paneSessions.get(paneId) ?? defaultSession;
  }

  /**
   * The document runtime a call acts on, created on first reach.
   *
   * Lazily rather than only on attach, because a renderer callback can arrive
   * for a pane in the window between its viewport mounting and its session
   * being handed over; an absent entry there would silently write pane A's
   * roster, which is exactly the bug the map exists to end.
   */
  private runtime(paneId: PaneId = PRIMARY_PANE_ID): PaneRuntime {
    const existing = this.paneRuntimes.get(paneId);
    if (existing) return existing;
    const created = createPaneRuntime();
    this.paneRuntimes.set(paneId, created);
    return created;
  }

  /**
   * Admit a pane: its realm, then its place on the host clock, in that order,
   * so the first thing the new pane's transport reports already lands in its
   * own stores rather than in pane A's.
   *
   * One call and one owner (compare mode). The realm and the clock used to be
   * joined by two components, and a viewport remount unregistered a pane from
   * the clock while the controller still held its realm: the host left
   * lockstep with two panes attached.
   */
  attachPane(paneId: PaneId, session: PaneSession) {
    this.attachPaneSession(paneId, session);
    if (this.clock.registerPane(paneId)) this.publishSimulationTime();
  }

  /** Leaving compare mode. Pane A is the session and never leaves. */
  detachPane(paneId: PaneId): boolean {
    if (paneId === PRIMARY_PANE_ID) return false;
    if (this.clock.unregisterPane(paneId)) this.publishSimulationTime();
    return this.detachPaneSession(paneId);
  }

  private attachPaneSession(paneId: PaneId, session: PaneSession) {
    // A fresh document runtime with a *new* realm, and only then: re-attaching
    // the realm a pane already holds is what an effect re-running does, and
    // that must not drop the roster mid-carry. A pane handed a different realm
    // is a different document and starts with an empty one.
    if (this.paneSessions.get(paneId) !== session) {
      // The acceptance seam is the viewport's, not the document's, and the
      // viewport registers it before its host attaches the realm: an effect
      // runs in the child first. It is carried over, or the pane could never
      // check a solid edit again.
      const previousRuntime = this.paneRuntimes.get(paneId);
      previousRuntime?.interactionWatch?.();
      previousRuntime?.holdWatch?.();
      previousRuntime?.mirroredSolidEditWatch?.();
      void previousRuntime?.interaction?.dispose();
      const acceptLiveSolidEdit = previousRuntime?.acceptLiveSolidEdit;
      this.paneRuntimes.set(paneId, { ...createPaneRuntime(), acceptLiveSolidEdit, interactionFluid: previousRuntime?.interactionFluid });
      this.paneSessions.set(paneId, session);
      this.refreshSharedPaneStep();
    }
  }

  private refreshSharedPaneStep() {
    this.sharedPaneStep?.stop();
    this.sharedPaneStep = this.paneSessions.size > 1
      ? sharePaneStep([...this.paneSessions.values()]) : undefined;
  }

  private detachPaneSession(paneId: PaneId): boolean {
    // Every store subscription the runtime holds ends with it: a watch left
    // behind calls back into `runtime(paneId)`, which would recreate a runtime
    // for the pane that was just detached.
    const runtime = this.paneRuntimes.get(paneId);
    runtime?.interactionWatch?.();
    runtime?.holdWatch?.();
    runtime?.mirroredSolidEditWatch?.();
    void runtime?.interaction?.dispose();
    this.paneRuntimes.delete(paneId);
    const removed = this.paneSessions.delete(paneId);
    if (removed) this.refreshSharedPaneStep();
    return removed;
  }

  /**
   * Publish the host clock into every pane.
   *
   * Host-level on purpose: the published time is the *minimum* over the panes,
   * so both transports must read the same t or the product would claim two
   * different states of one experiment. It is the one runtime field that is not
   * a per-pane measurement.
   */
  private publishSimulationTime() {
    const completed = this.clock.completedTime();
    for (const session of this.paneSessions.values()) {
      session.runtime.getState().setSimulationTime(completed);
    }
  }

  paneIds(): readonly string[] { return this.clock.paneIds(); }
  paneClocks(): readonly PaneClockReport[] {
    return this.clock.reports().map((report) => ({ ...report,
      step_s: effectiveSimulationStep_s(this.session(report.id as PaneId).scene.getState().scene, this.session(report.id as PaneId).method.getState()),
    }));
  }

  // ---- transport ---------------------------------------------------------

  /**
   * Play/pause. The transport is the *host's*, so this reaches every pane.
   *
   * Not a pane's, even though the run state is stored per session: there is one
   * target clock, and a pause that flipped only pane A left pane B's renderer
   * believing it was still running. Two consequences, both bugs a reader sees:
   * pane B never took the pause boundary its `readStats` readback rides on, so
   * the diff strip's B column stayed frozen at its t=0 volume and reported a
   * divergence between two identical panes; and pane B never reported the work
   * it had already admitted to its GPU queue, so `gpuSchedulingPaused` rewound
   * the host target using pane A's drain alone and could orphan an advance pane
   * B had encoded — a completion no solver will re-encode, and therefore a
   * barrier that never opens again.
   *
   * With one pane attached this is exactly the single-pane store write it
   * replaced.
   */
  setRunState(runState: RunState) {
    const failure = hostTransportFailure([...this.paneSessions.values()]);
    const interactionsReady = [...this.paneSessions].every(([id, pane]) => !pane.scene.getState().scene.interaction?.entities.length || this.interaction(id).getView().readiness.state === "ready");
    const next = runState === "running" && (failure || !interactionsReady) ? "paused" : runState;
    if (next === "paused" && this.interactionTimer !== undefined) {
      clearTimeout(this.interactionTimer);
      this.interactionTimer = undefined;
    }
    applyHostRunState(this.paneSessions.values(), next);
    for (const [id, pane] of this.paneSessions) if (pane.scene.getState().scene.interaction?.entities.length) this.interaction(id).setRunning(next === "running");
  }

  /** The run state the transport shows: pane A's, which is the host's. */
  runState(): RunState { return this.session(PRIMARY_PANE_ID).runtime.getState().runState; }

  /**
   * Transport queue depth a pane's renderer may run at. Two panes each two
   * deep would let one drift a frame ahead of the other inside the barrier's
   * own tolerance, so lockstep pins the window to a single advance.
   */
  inFlightDepth(): number {
    return this.clock.lockstep() ? LOCKSTEP_IN_FLIGHT_DEPTH : BROWSER_GPU_THROUGHPUT_DEPTH;
  }

  /**
   * A pane whose diff changes `fixedDt_s` or pins a method step declares it
   * here; `undefined` puts the pane back on pane A's step.
   */
  setPaneDt(paneId: PaneId, dt_s: number | undefined) { this.clock.setPaneDt(paneId, dt_s); }

  /**
   * True when the panes cannot take a paired step. Admission stays closed
   * until the user chooses compatible steps.
   */
  panesDtDiffer(): boolean {
    const reports = this.paneClocks();
    return reports.some((report) => Math.abs(report.step_s - reports[0].step_s) > 1e-9);
  }

  private publishBodies(diagnostics?: RigidStepDiagnostics, paneId: PaneId = PRIMARY_PANE_ID) {
    const scene = this.session(paneId).scene.getState().scene;
    const bodies = this.runtime(paneId).bodies;
    this.session(paneId).diagnostics.getState().set({ bodies: cloneRigidBodies(bodies), rigidState: diagnostics ?? rigidDiagnostics(bodies, scene.fluid.gravity_m_s2) });
  }

  /**
   * Prepare every fixed step owed by the wall clock. GPU admission is
   * renderer-budgeted.
   *
   * Host-level, so every store read here is pane A's on purpose. There is one
   * target clock and one transport: the run state, the rate readout and the
   * step size the whole product advances at are the host's, and `dt` is pane
   * A's effective step by the design's own rule. A pane whose diff pins a
   * different step declares it through `setPaneDt`, and the host then runs at
   * the smaller one.
   */
  tick(now: number) {
    const method = this.session(PRIMARY_PANE_ID).method.getState();
    const instrumentationEnabled = usePerformanceInstrumentationStore.getState().enabled;
    const sampleId = instrumentationEnabled ? ++this.cpuTickTraceSampleId : this.cpuTickTraceSampleId;
    const cpuTrace = instrumentationEnabled
      ? new CPUPerformanceTrace(
        sampleId,
        `${method.methodId}:${method.quality}`,
        { id: "frame-control", label: "Simulation clock + admission" },
      )
      : undefined;
    try {
    if (this.lastClock === null) this.lastClock = now;
    const elapsed = Math.max(0, (now - this.lastClock) / 1000);
    this.lastClock = Math.max(now, this.lastClock);
    const runtime = this.session(PRIMARY_PANE_ID).runtime.getState();
    // Whether there is anything to advance is the *host's* question, not pane
    // A's. Panes may hold different scenes, so a scenery-only document in A
    // must not stop a pane B that has water in it; the clock stops only when
    // no attached pane plans a solver.
    let hostFluidSolver = false;
    for (const pane of this.paneSessions.values()) {
      if (sceneAdvancesOnClock(pane.scene.getState().scene)) { hostFluidSolver = true; break; }
    }
    if (!hostFluidSolver) {
      this.setRunState("paused");
      if (runtime.simRate !== null) runtime.setSimRate(null);
      this.clock.dropPendingTime();
      this.rateWallClock = 0;
      return;
    }
    if (this.safeBrowserBringup() && runtime.runState === "running") {
      this.setRunState("paused");
      runtime.setSimRate(null);
      this.clock.dropPendingTime();
      this.rateWallClock = 0;
      return;
    }
    if (runtime.runState !== "running") {
      if (runtime.simRate !== null) runtime.setSimRate(null);
      this.rateWallClock = 0;
      return;
    }
    const scene = this.session(PRIMARY_PANE_ID).scene.getState().scene;
    if (!this.webgpuTransportReady()) {
      if (hostTransportFailure([...this.paneSessions.values()])) this.setRunState("paused");
      this.clock.dropPendingTime();
      if (runtime.simRate !== null) runtime.setSimRate(null);
      this.rateWallClock = 0;
      return;
    }
    const dt = effectiveSimulationStep_s(scene, this.session(PRIMARY_PANE_ID).method.getState());
    cpuTrace?.transition({ id: "frame-control", label: "GPU target-clock control" });
    // Every pane's renderer admits GPU work against this one target clock.
    // With a single pane, collapsing accumulated fixed ticks is exact because
    // no host fluid/body evolution occurs at the intermediate ticks;
    // solver.advanceTo owns subdivision. With two, the host takes one step per
    // barrier opening instead, so neither pane runs ahead of the other.
    // Every pane's carry, not pane A's: the step the barrier just opened is a
    // step for both documents, and a body held in B has to be held through it.
    if (!this.projectilesReady()) { this.clock.dropPendingTime(); return; }
    if (this.clock.advance(elapsed, dt, [...this.paneSessions.values()].some(p =>
      Boolean(this.runtime(p.id).projectiles || p.scene.getState().scene.interaction?.entities.length))) > 0) {
      this.advanceProjectiles(dt);
      for (const paneId of this.paneRuntimes.keys()) this.applyBodyHold(paneId);
    }
    this.advanceInteractions(dt);
    if (this.rateWallClock === 0) { this.rateWallClock = now; this.rateSimTime = this.clock.completedTime(); }
    else if (now - this.rateWallClock > 500) {
      const committedTime = this.clock.completedTime();
      runtime.setSimRate((committedTime - this.rateSimTime) / ((now - this.rateWallClock) / 1000));
      this.rateWallClock = now; this.rateSimTime = committedTime;
    }
    } finally {
      this.pendingCpuTickTrace = cpuTrace?.finish();
    }
  }

  /**
   * The frame loop stops calling `tick` (the studio is hidden behind another
   * route). The next tick starts the wall clock afresh, as one after a reset
   * does, rather than owing the target the whole interval nobody watched.
   */
  suspendClock() {
    this.lastClock = null;
    this.rateWallClock = 0;
  }

  private applyBodyHold(paneId: PaneId = PRIMARY_PANE_ID) {
    const runtime = this.runtime(paneId);
    const hold = runtime.hold;
    if (!hold) return;
    const body = runtime.bodies.find((candidate) => candidate.description.id === hold.bodyId);
    if (body) { body.held = true; body.position_m = { ...hold.position_m }; body.linearVelocity_m_s = { ...hold.velocity_m_s }; body.angularVelocity_rad_s = { x: 0, y: 0, z: 0 }; body.angularMomentum_kg_m2_s = { x: 0, y: 0, z: 0 }; }
  }

  /**
   * STEP: one paired step for every pane.
   *
   * Host-level like `tick`, and pane A for the same reasons — the transport is
   * the host's, and the barrier below refuses the step until the slowest pane
   * has landed the previous one.
   */
  singleStep() {
    // Every pane, not pane A: STEP is a transport gesture, and a pane still
    // marked running while the clock stands still is the state that orphans
    // queued work at the next pause. See `setRunState`.
    this.setRunState("paused");
    const scene = this.session(PRIMARY_PANE_ID).scene.getState().scene;
    if (![...this.paneSessions.values()].some(p => sceneAdvancesOnClock(p.scene.getState().scene))) return;
    const dt = effectiveSimulationStep_s(scene, this.session(PRIMARY_PANE_ID).method.getState());
    if (!this.webgpuTransportReady()) return;
    // One STEP is one step for every pane: the host refuses it until the
    // slowest pane has landed the previous one.
    if (!this.clock.canAcceptNextStep()) return;
    if (this.safeBrowserBringup() && this.safeBrowserStepConsumed) return;
    if (this.safeBrowserBringup()) this.safeBrowserStepConsumed = true;
    if (!this.projectilesReady()) return;
    this.clock.step(dt);
    this.advanceProjectiles(dt);
    this.advanceInteractions(dt);
  }

  /** Apply one shared fixed step to rigid and fluid work without resetting time. */
  setStepSize(step_s: number, paneId: PaneId = PRIMARY_PANE_ID) {
    if (this.sharedPaneStep) {
      const sharedStep_s = clampSharedStepSize(step_s);
      this.sharedPaneStep.setStepSize(sharedStep_s);
      this.clock.clampPendingTime(sharedStep_s);
      for (const pane of this.paneSessions.values()) {
        pane.runtime.getState().setNotice(`Shared rigid + fluid step · ${(sharedStep_s * 1000).toFixed(2)} ms`);
      }
      return;
    }
    const sceneStore = this.session(paneId).scene.getState();
    const numerics = sharedStepNumerics(sceneStore.scene.numerics, step_s);
    // Asking for a step is how you leave the paper step. The uniform paper
    // profile pins the clock at 1/30 s, but the control stays live while it
    // does: an edit releases the profile to the scene-authored dt rather than
    // presenting a number that silently refuses to move.
    const releasedPaperStep = this.releaseUniformPaperStep(paneId);
    if (!releasedPaperStep
      && numerics.fixedDt_s === sceneStore.scene.numerics.fixedDt_s
      && numerics.maxDt_s === sceneStore.scene.numerics.maxDt_s) return;
    sceneStore.patchNumerics(numerics);
    this.clock.clampPendingTime(numerics.fixedDt_s);
    this.session(paneId).runtime.getState().setNotice(releasedPaperStep
      ? `Fixed method step released · shared rigid + fluid step ${(numerics.fixedDt_s * 1000).toFixed(2)} ms`
      : `Shared rigid + fluid step · ${(numerics.fixedDt_s * 1000).toFixed(2)} ms`);
  }

  /** Switch the uniform method off its paper step; true when it was on one. */
  private releaseUniformPaperStep(paneId: PaneId = PRIMARY_PANE_ID): boolean {
    const { methodId } = this.session(paneId).method.getState();
    if (!methodPinsSimulationStep(this.session(paneId).scene.getState().scene, this.session(paneId).method.getState())) return false;
    this.setMethodParam(methodId, "timeStep", "scene", paneId);
    return true;
  }

  /**
   * Reset one pane's document — and, with it, every other pane's clock.
   *
   * `PaneClockHost.reset` below returns *every* registered pane to zero,
   * because there is one clock. A pane whose document runtime and renderer
   * timeline are not re-seeded with it is then stranded above a target that has
   * rewound past it: its solver refuses to re-encode a time it has already
   * submitted, so it never reports the completion the min-completion barrier is
   * waiting for and the transport dies for *both* panes. That was compare
   * mode's most visible failure — one RESET and the pair froze, pane B still
   * showing the water it had reached while both clocks read t = 0.
   *
   * A reset pauses, as it always has — the host, not the pane. The run state
   * is the transport's: a reset that paused only the pane it was asked of left
   * the other one reading "running" behind a lockstep barrier the paused pane
   * would never pass. `pause: false` is for a re-seed nobody asked for, such as
   * a mirrored edit, which keeps the host running if it was.
   * With one pane attached the fan-out is empty and this is the reset that
   * shipped.
   */
  reset(source?: SceneDescription, presetId?: string, paneId: PaneId = PRIMARY_PANE_ID,
    options: { readonly pause?: boolean } = {}) {
    for (const step of paneResetPlan(this.paneSessions.keys(), paneId)) {
      this.resetPane(step.id, step.id === paneId ? source : undefined,
        step.id === paneId ? presetId : undefined, step.resynchronizing);
    }
    if (options.pause !== false) this.setRunState("paused");
  }

  /**
   * RESET on the transport: every pane back to its own t = 0, and stopped.
   *
   * Distinct from `reset` because the subject is different — a transport
   * gesture is about the experiment, not about a document someone edited — and
   * because the outcome is different: nobody's run state is retained.
   */
  resetAll() {
    for (const step of hostResetPlan(this.paneSessions.keys())) {
      this.resetPane(step.id, undefined, undefined, step.resynchronizing);
    }
    this.setRunState("paused");
  }

  /** Everything a reset does to one pane but its run state, which is the host's. */
  private resetPane(
    paneId: PaneId,
    source?: SceneDescription,
    presetId?: string,
    resynchronizing = false,
  ) {
    const sceneStore = this.session(paneId).scene.getState();
    const scene = source ?? sceneStore.scene;
    const paneRuntime = this.runtime(paneId);
    if (source) {
      const committing = paneRuntime.committingInteraction;
      paneRuntime.committingInteraction = true;
      try { sceneStore.setScene(source, presetId); } finally { paneRuntime.committingInteraction = committing; }
    }
    paneRuntime.interactionEpoch = (paneRuntime.interactionEpoch ?? 0) + 1;
    paneRuntime.interactionScene = scene;
    if (paneRuntime.interaction && !paneRuntime.committingInteraction) {
      void paneRuntime.interaction.replaceScene(scene, true).then(() => paneRuntime.interaction?.setRunning(this.runState() === "running")).catch(error => this.session(paneId).runtime.getState().setNotice(String(error), "warn"));
    } else if (!paneRuntime.interaction && scene.interaction?.entities.length) this.interaction(paneId);
    paneRuntime.projectiles = scene.rigidBodies.some(body => body.launcher) ? new ProjectileSimulation() : undefined;
    paneRuntime.bodies = initializeRigidBodies(scene.rigidBodies);
    const runtimePlan = planSceneRuntime(scene);
    // Reset is a host operation: every pane returns to its own t = 0.
    this.clock.reset(); this.lastClock = null;
    this.rateWallClock = 0; this.rateSimTime = 0;
    this.pendingCpuTickTrace = undefined;
    // A carry outlives a rebuild. This used to drop the kinematic constraint
    // unconditionally, so any edit that re-seeded the solver let go of a body
    // the user was still holding: the hand stayed on the cursor and the solid
    // fell out of it with no click anywhere. Kept while the body it names
    // survives into the new roster, and re-applied before the publish below so
    // the body stands where the hand is rather than snapping back to the pose
    // it was authored at.
    const heldId = paneRuntime.hold?.bodyId;
    if (heldId !== undefined && !paneRuntime.bodies.some((body) => body.description.id === heldId)) {
      this.dropHold(paneId);
    }
    // The hold is the only thing that may hold a body, so anything still
    // flagged without one is a release the roster outlived: a gesture whose
    // body was replaced by an edit, or a drag ended while it was off-roster.
    for (const body of paneRuntime.bodies) {
      if (body.held && body.description.id !== paneRuntime.hold?.bodyId) body.held = false;
    }
    this.applyBodyHold(paneId);
    if (!this.safeBrowserBringup()) this.safeBrowserStepConsumed = false;
    const diagnosticsStore = this.session(paneId).diagnostics.getState();
    if (runtimePlan.fluidSolver
      && diagnosticsStore.resourceReadiness.fluid.state !== "preparing"
      && gpuStatusAcceptsRebuild(diagnosticsStore.gpuStatus)) {
      diagnosticsStore.set({ gpuStatus: {
        state: "initializing",
        label: "Preparing fenced t=0 fluid resources",
        phase: "planning",
        completed: 0,
        total: 0,
        startedAt_ms: performance.now(),
        kind: "rebuild",
        retainingPrevious: false,
        resource: getMethod(this.session(paneId).method.getState().methodId).resource,
      } });
    }
    this.publishBodies(rigidDiagnostics(paneRuntime.bodies, scene.fluid.gravity_m_s2), paneId);
    this.session(paneId).diagnostics.getState().set({ gpuInfo: null, waterSurfacePresentation: null, couplingState: { displacedVolume_m3: 0, bodyImpulse_N_s: { x: 0, y: 0, z: 0 }, fluidReactionImpulse_N_s: { x: 0, y: 0, z: 0 }, momentumClosureError_N_s: 0, coupledBodyCount: 0 }, samples: [], performanceReport: emptyPerformanceReport, performanceReports: [] });
    const runtime = this.session(paneId).runtime.getState();
    // Publish the new t=0 identity before pausing. Renderer subscribers use
    // this synchronous epoch edge to reject completions from the old queue.
    runtime.resetSimulationTime();
    runtime.setSimRate(null);
    // A reset lands on a fresh scene, so nothing carries a selection into it.
    // A committed gesture that re-seeds restores the user's selection afterwards.
    // A re-seeded pane's document did not change, so its selection still names
    // something and is left alone.
    if (!resynchronizing) this.session(paneId).ui.getState().select(undefined);
    // Only the pane that was asked says so. The others were re-seeded to keep
    // the one clock honest, and a notice on each would read as two resets.
    if (!resynchronizing) {
      runtime.setNotice(!runtimePlan.fluidSolver
        ? "Live renderer scene reset · fluid solver disabled"
        : `${scene.fluid.inflow ? "Inflow scene" : scene.fluid.initialCondition === "dam-break" ? "Dam-break" : "Tank fill"} reset at t = 0`);
    }
  }

  /**
   * Open a library card: the one path a scene reaches the product by.
   *
   * Authored presets, saved documents and empty starters used to load through
   * three different functions with three different behaviours — only the preset
   * path applied a camera or a solver profile, and nothing at all could create
   * an empty scene. A library that shows all three in one grid cannot afford
   * that, so the differences live in the card and this stays one function.
   *
   * A card's `open` may throw: a stored document is validated on load, not on
   * save, so an entry written by an older schema surfaces here as a notice
   * rather than as a corrupted live scene.
   */
  openSceneCard(
    card: SceneCard,
    paneId: PaneId = PRIMARY_PANE_ID,
    options: OpenSceneCardOptions = {},
  ): boolean {
    let opening;
    try {
      opening = card.open();
    } catch (error) {
      this.session(paneId).runtime.getState().setNotice(
        error instanceof Error ? error.message : `${card.name} failed validation`, "warn");
      return false;
    }
    // The document every open gesture was editing is about to be replaced.
    this.abandonGesture(paneId);
    this.recordHistory(`open ${card.name}`, undefined, paneId);
    // A card is a clean scene entry, not a continuation of whichever hidden
    // studio state happened to be retained behind the library. Reset both
    // serializable stores before applying the scene's authored contracts so a
    // prior panel, diagnostic arm, quality experiment, or method override can
    // never leak into another scene or its URL.
    const previousCamera = this.session(paneId).ui.getState().camera;
    if (!options.retainConfiguration) {
      this.session(paneId).method.setState(this.session(paneId).method.getInitialState());
    }
    if (opening.methodProfile) this.session(paneId).method.getState().seedProfile(opening.methodProfile);
    this.reset(opening.scene, opening.presetId, paneId);
    this.session(paneId).ui.setState(options.retainConfiguration ? {
      camera: opening.camera ?? previousCamera,
      // The document changed under them: an armed gesture and an axis lock are
      // about the thing that is no longer there. `reset` has already dropped
      // the selection they would have acted on.
      armedGesture: undefined,
      axisConstraint: undefined,
      selectionControlsOpen: false,
    } : {
      ...this.session(paneId).ui.getInitialState(),
      svoRenderTuning: sceneRenderTuning(opening.scene.renderProfile),
      fluidSurfaceRenderMode: opening.scene.renderProfile?.fluidSurfaceRenderMode ?? this.session(paneId).ui.getInitialState().fluidSurfaceRenderMode,
      fluidParticleDisplay: opening.scene.renderProfile?.fluidParticleDisplay ?? this.session(paneId).ui.getInitialState().fluidParticleDisplay,
      // Absent only for a saved document whose origin scene this build no
      // longer has; there the camera the reader already had is the better answer.
      camera: opening.camera ?? previousCamera,
    });
    const runtimePlan = planSceneRuntime(opening.scene);
    const effectiveStep_s = effectiveSimulationStep_s(
      opening.scene, this.session(paneId).method.getState());
    this.session(paneId).runtime.getState().setNotice(!runtimePlan.fluidSolver
      ? `${card.name} opened · no fluid solver, so nothing waits on one`
      : `${card.name} opened · dt ${effectiveStep_s.toFixed(4)} s`);
    // A scene opens paused, at the state it was authored in, and the reader
    // starts it. The call is still the host's: with two panes attached the
    // transport is one clock, so both arrive at t=0 together.
    this.setRunState("paused");
    useShellStore.getState().enterStudio();
    return true;
  }

  /**
   * `openSceneCard`, after the card's asynchronous inputs have loaded.
   *
   * A card that declares `prepare` (an imported scene's checksummed source
   * asset) cannot build until it settles. The wait is announced, and a failed
   * load is the card's explicit error as a notice; nothing is replaced in the
   * meantime, so the reader keeps the scene they had.
   */
  async openPreparedSceneCard(
    card: SceneCard,
    paneId: PaneId = PRIMARY_PANE_ID,
    options: OpenSceneCardOptions = {},
  ): Promise<boolean> {
    if (card.prepare && card.prepared?.() !== true) {
      const runtime = this.session(paneId).runtime.getState();
      runtime.setNotice(`Loading ${card.name} source assets…`);
      try {
        await card.prepare();
      } catch (error) {
        runtime.setNotice(`${card.name} could not load: ${error instanceof Error ? error.message : String(error)}`, "warn");
        return false;
      }
    }
    return this.openSceneCard(card, paneId, options);
  }

  loadPreset(presetId: string, paneId: PaneId = PRIMARY_PANE_ID) {
    void this.openPreparedSceneCard(sceneCardForDefinition(getSceneDefinition(presetId)), paneId);
  }

  /**
   * Throw away every edit to the open document: the scene its factory (or
   * starter) authored, reopened in place.
   *
   * A document edit is not a link override, so the overrides chip cannot reach
   * it — a moved prop, sculpted terrain or added scenery never enters the URL.
   * This is the selector's own reopen (`retainConfiguration`), so the solver,
   * its tuning and the raised instrument stay, and it is one undo step. The
   * camera stays too: the reader is looking at what they are reverting.
   */
  revertScene(paneId: PaneId = PRIMARY_PANE_ID): boolean {
    const { presetId } = this.session(paneId).scene.getState();
    const definition = findSceneDefinition(presetId);
    const starter = SCENE_STARTERS.find((candidate) => `starter:${candidate.id}` === presetId);
    const card: SceneCard | undefined = definition ? sceneCardForDefinition(definition) : starter ? {
      id: presetId,
      source: "starter" as const,
      name: starter.name,
      blurb: starter.blurb,
      shelf: "Start from empty",
      open: () => ({ scene: starter.create(), presetId }),
    } : undefined;
    const runtime = this.session(paneId).runtime.getState();
    if (!card) {
      runtime.setNotice(`${presetId} has no authored scene in this build to revert to`, "warn");
      return false;
    }
    if (card.prepare && card.prepared?.() !== true) {
      // A document restored from storage carries its own geometry, so its
      // source asset may never have been fetched in this session.
      runtime.setNotice(`Loading ${card.name} source assets to revert…`);
      card.prepare().then(() => {
        if (this.session(paneId).scene.getState().presetId === presetId) this.revertScene(paneId);
      }, (error: unknown) => runtime.setNotice(
        `${card.name} could not load: ${error instanceof Error ? error.message : String(error)}`, "warn"));
      return false;
    }
    const camera = this.session(paneId).ui.getState().camera;
    if (!this.openSceneCard(card, paneId, { retainConfiguration: true })) return false;
    this.session(paneId).ui.setState({ camera });
    runtime.setNotice(`${card.name} reverted to as authored · undo restores your edits`);
    return true;
  }

  /**
   * Create a fresh document and enter the studio.
   *
   * The scene is fluid-free, which is the whole point: `planSceneRuntime` sees
   * `systems.fluid === false`, the renderer attaches the live sparse scene
   * instead of a solver, and there is no t=0 fence, no fluid pipeline family and
   * no transport gate between the click and the first frame. Water is added
   * later, deliberately, and that is the one expensive transition in the flow.
   */
  newScene(starterId?: string, paneId: PaneId = PRIMARY_PANE_ID): boolean {
    const starter = SCENE_STARTERS.find((candidate) => candidate.id === starterId) ?? SCENE_STARTERS[0];
    return this.openSceneCard({
      id: `starter:${starter.id}`,
      source: "starter",
      name: starter.name,
      blurb: starter.blurb,
      shelf: "Start from empty",
      open: () => ({ scene: starter.create(), presetId: `starter:${starter.id}` }),
    }, paneId);
  }

  /**
   * Hand the document to the fluid solver, or take it back.
   *
   * The one control that moves a scene across `planSceneRuntime`'s fluid gate,
   * and so between two different things being attached to the device: a solver,
   * or the live sparse scene. It is a document edit rather than a runtime knob —
   * `systems.fluid` is in the renderer's own solver key — so it goes on the undo
   * stack and through `reset`, exactly as opening a scene card does.
   *
   * Turning water *off* is how a scene whose solver will not come up is still
   * worth opening: the set renders, and nothing waits on a fluid authority. The
   * fill, the initial condition and the jet are left untouched in both
   * directions, so turning it back on restores the pond that was authored rather
   * than an empty tank.
   */
  setFluidSystem(enabled: boolean, paneId: PaneId = PRIMARY_PANE_ID) {
    const scene = this.session(paneId).scene.getState().scene;
    if ((scene.systems?.fluid !== false) === enabled) return;
    const label = enabled ? "Enable water" : "Disable water";
    this.announceGPURebuild(label, paneId);
    this.recordHistory(label.toLowerCase(), undefined, paneId);
    const next = cloneScene(scene);
    next.systems = { ...next.systems, fluid: enabled };
    this.reset(next, undefined, paneId);
    const runtime = this.session(paneId).runtime.getState();
    // The clock is the host's: a rebuild stops the experiment, not one pane.
    this.setRunState("paused");
    runtime.setNotice(enabled
      ? "Water enabled · solver rebuilding, paused at t = 0"
      : "Water off · live SVO scene, so nothing waits on a solver");
  }

  /**
   * Re-author the open document at a lattice, rather than patch one onto it.
   *
   * The asymmetry this closes. `tools/run-svo-dry-render-smoke.ts` has been able
   * to ask for the hero garden at another lattice since
   * `createHeroGardenHoseSceneWithSet` took options: it calls the factory with
   * `cellSize_m` and `detailCellSize_m` as *inputs*, so the heightfield is baked
   * at that spacing and every generator resolves its legibility floors against
   * that detail voxel. The browser had no equivalent. Its two lattice controls
   * both wrote onto a finished document — "Finest cell" patches
   * `voxelDomain.finestCellSize_m`, and `environmentRefinementDepth` was a
   * render tuning that never reached the document at all — so the tree got finer
   * while the thing it voxelizes stayed exactly as coarse as it was built.
   *
   * **This is now the only way the depth moves.** It used to be *silently* two
   * numbers: `webgpu-octree-sparse-bricks.ts` divided the tree's cell by
   * `2^depth` from `SvoRenderTuning`, while `buildEnvironmentProxyCatalog` read
   * `voxelDomain.detailCellSize_m` off the document and got whatever was
   * authored. The tuning field is gone; the renderer derives the depth from the
   * document through `svoSceneryRefinementDepth`, and the document is the only
   * carrier that reaches the render worker. Two settings that can disagree is
   * the bug, not the drift between them.
   *
   * A rebuild is a reload: the document comes from the preset's factory, so
   * scenery edits, container edits and inflow edits made since it was opened do
   * not survive it. It goes on the undo stack for exactly that reason.
   *
   * Refused while water is on, and that is the engine's own rule rather than a
   * caution: `svoSceneryDetailCellSize_m` returns depth zero for a fluid scene
   * because a solver brick pins its node and leaves nowhere to descend, so there
   * is no finer document for a wet scene to be authored at.
   */
  rebuildSceneAtLattice(request: {
    readonly cellSize_m?: number;
    readonly environmentRefinementDepth?: number;
  }, paneId: PaneId = PRIMARY_PANE_ID): boolean {
    const runtime = this.session(paneId).runtime.getState();
    const sceneStore = this.session(paneId).scene.getState();
    const { scene, presetId } = sceneStore;
    const definition = findSceneDefinition(presetId);
    if (!definition || !sceneDefinitionTakesLattice(definition)) {
      runtime.setNotice(`${scene.sceneId} cannot be re-authored at another lattice`
        + " · its factory takes no cell size, so the tree is all a lattice can move here", "warn");
      return false;
    }
    if (scene.systems?.fluid !== false) {
      runtime.setNotice("Turn water off to re-author this scene at another environment lattice"
        + " · a solver brick pins its node, so a wet document cannot move on this ladder", "warn");
      return false;
    }
    const currentDepth = svoSceneryRefinementDepth(scene.voxelDomain, { fluid: false });
    const zeroCellSize_m = request.cellSize_m
      ?? scene.voxelDomain.environmentRefinementBaseCellSize_m
      ?? scene.voxelDomain.finestCellSize_m;
    if (!(zeroCellSize_m > 0) || !Number.isFinite(zeroCellSize_m)) return false;
    // The document's own depth is the fallback, because the document is where
    // the depth lives. A request that names only a cell size keeps the rung the
    // set was last expanded at rather than silently flattening it to zero.
    const depth = Math.min(SVO_ENVIRONMENT_REFINEMENT_DEPTH_MAXIMUM,
      Math.max(SVO_ENVIRONMENT_REFINEMENT_DEPTH_MINIMUM, Math.trunc(
        request.environmentRefinementDepth ?? currentDepth)));
    // A negative rung is a coarser *tree*, not just a coarser authoring hint.
    // Enlarge the actual scene lattice and leave its internal refinement at
    // zero; positive rungs keep the zero cell and descend beneath it as before.
    const cellSize_m = depth < 0 ? zeroCellSize_m * 2 ** -depth : zeroCellSize_m;
    const detailCellSize_m = depth < 0 ? cellSize_m : svoSceneryDetailCellSize_m(zeroCellSize_m, {
      environmentRefinementDepth: depth,
      fluid: false,
    });
    const already = scene.voxelDomain.finestCellSize_m === cellSize_m
      && (scene.voxelDomain.detailCellSize_m ?? scene.voxelDomain.finestCellSize_m) === detailCellSize_m
      && (scene.voxelDomain.environmentRefinementBaseCellSize_m ?? cellSize_m)
        === (depth < 0 ? zeroCellSize_m : cellSize_m);
    if (already) return false;
    const label = `Re-author at ${(cellSize_m * 1000).toFixed(4).replace(/\.?0+$/, "")} mm`
      + (depth > 0 ? ` / ${(detailCellSize_m * 1000).toFixed(5).replace(/\.?0+$/, "")} mm set` : "");
    let rebuilt;
    try {
      rebuilt = sceneDocumentAtLattice(definition, { cellSize_m, detailCellSize_m });
      if (depth < 0) {
        rebuilt.scene.voxelDomain.environmentRefinementBaseCellSize_m = zeroCellSize_m;
      }
    } catch (error) {
      runtime.setNotice(error instanceof Error ? error.message : `${definition.name} refused that lattice`, "warn");
      return false;
    }
    // A rebuild is a reload, but the canopy dials and stone looks are the
    // user's art direction, not the factory's: carry them onto the re-authored
    // document, the same values the URL round-trips, so changing the
    // environment lattice does not silently regrow the tree the user just
    // thinned or reshape a boulder they just squashed.
    const canopy = sceneCanopyQuery(scene);
    const withCanopy = canopy === sceneCanopyQuery(rebuilt.scene)
      ? rebuilt.scene
      : withSceneCanopyQuery(rebuilt.scene, canopy);
    const stones = sceneStoneQuery(scene);
    const withStones = stones === sceneStoneQuery(withCanopy)
      ? withCanopy
      : withSceneStoneQuery(withCanopy, stones);
    const rim = sceneRimQuery(scene);
    const rebuiltScene = rim === sceneRimQuery(withStones)
      ? withStones
      : withSceneRimQuery(withStones, rim);
    this.announceGPURebuild(label, paneId);
    this.recordHistory(label.toLowerCase(), undefined, paneId);
    // Nothing to synchronize: the rebuilt document carries the depth, and the
    // renderer reads it from there. That is the whole point of there being one.
    this.reset(rebuiltScene, presetId, paneId);
    this.session(paneId).ui.getState().setCamera(sceneDefinitionCamera(definition));
    // The clock is the host's: a rebuild stops the experiment, not one pane.
    this.setRunState("paused");
    this.session(paneId).runtime.getState().setNotice(`${definition.name} re-authored`
      + ` · lattice ${(cellSize_m * 1000).toFixed(4).replace(/\.?0+$/, "")} mm, set drawn at`
      + ` ${(detailCellSize_m * 1000).toFixed(5).replace(/\.?0+$/, "")} mm`
      + ` · terrain at ${((terrainSampleShape(rebuilt.scene.terrain)?.spacing_m ?? 0) * 1000).toFixed(4).replace(/\.?0+$/, "")} mm`);
    return true;
  }

  /**
   * Move the one refinement depth there is, by whichever route this scene has.
   *
   * The depth is `voxelDomain.detailCellSize_m` and nothing else — see
   * `svoSceneryRefinementDepth`. What differs between scenes is only how far a
   * change to it can propagate, and that turns out to be a much smaller
   * difference than `rebuildSceneAtLattice` alone implied:
   *
   *  - **Every** scenery generator reads the leaf off the document at
   *    *expansion* time, not at `create()` time — `growGenerator` takes it from
   *    `EnvironmentSceneryContext.detailCellSize_m`, which the render worker
   *    builds per world. So a plain patch already re-resolves every legibility
   *    floor in the set. That is the bulk of what a finer lattice buys.
   *  - A **factory** additionally re-bakes whatever it stored into the document
   *    at construction. For the hero garden that is `scene.terrain.spacing_m`,
   *    which `heroGardenTerrainSample_m` derives from the detail cell. A patch
   *    leaves that at the pitch it was authored with.
   *
   * So a factory rebuild is preferred and a patch is the fallback, rather than
   * the fallback being *nothing*. Only two of the catalogue's presets declare
   * `buildAt`, and refusing the other thirty-seven outright removed a control
   * that did real work on them: the proxies are exact analytic SDFs, so a finer
   * leaf resolves them genuinely better even with no new authored detail.
   *
   * Wet scenes are the one true refusal, and it is the engine's rule rather than
   * a caution — a solver brick pins its node, so there is nowhere to descend.
   */
  setEnvironmentRefinementDepth(depth: number, paneId: PaneId = PRIMARY_PANE_ID): boolean {
    const runtime = this.session(paneId).runtime.getState();
    const sceneStore = this.session(paneId).scene.getState();
    const { scene, presetId } = sceneStore;
    if (scene.systems?.fluid !== false) {
      runtime.setNotice("Turn water off to change environment refinement depth"
        + " · a solver brick pins its node, so a wet scene cannot move on this ladder", "warn");
      return false;
    }
    const requested = Math.min(SVO_ENVIRONMENT_REFINEMENT_DEPTH_MAXIMUM,
      Math.max(SVO_ENVIRONMENT_REFINEMENT_DEPTH_MINIMUM, Math.trunc(depth)));
    if (requested === svoSceneryRefinementDepth(scene.voxelDomain, { fluid: false })) return false;
    const definition = findSceneDefinition(presetId);
    if (definition && sceneDefinitionTakesLattice(definition)) {
      return this.rebuildSceneAtLattice({ environmentRefinementDepth: requested }, paneId);
    }
    const zeroCellSize_m = scene.voxelDomain.environmentRefinementBaseCellSize_m
      ?? scene.voxelDomain.finestCellSize_m;
    const finestCellSize_m = requested < 0 ? zeroCellSize_m * 2 ** -requested : zeroCellSize_m;
    const detailCellSize_m = requested < 0 ? finestCellSize_m : svoSceneryDetailCellSize_m(zeroCellSize_m, {
      environmentRefinementDepth: requested, fluid: false,
    });
    const label = `Draw the set at ${(detailCellSize_m * 1000).toFixed(5).replace(/\.?0+$/, "")} mm`;
    this.announceGPURebuild(label, paneId);
    this.recordHistory(label.toLowerCase(), undefined, paneId);
    sceneStore.patchScene({
      voxelDomain: {
        ...scene.voxelDomain,
        finestCellSize_m,
        // Omitted rather than equal, so an unrefined document keeps saying
        // nothing about its detail cell and `svoSceneryRefinementDepth` reads
        // the same zero from either spelling.
        ...(detailCellSize_m < finestCellSize_m ? { detailCellSize_m } : { detailCellSize_m: undefined }),
        ...(requested < 0
          ? { environmentRefinementBaseCellSize_m: zeroCellSize_m }
          : { environmentRefinementBaseCellSize_m: undefined }),
      },
    });
    runtime.setNotice(`Set drawn at ${(detailCellSize_m * 1000).toFixed(5).replace(/\.?0+$/, "")} mm`
      + ` · every generator re-resolves its legibility floors at that leaf`
      + (terrainSampleShape(scene.terrain)
        ? `, but ${scene.sceneId}'s factory takes no lattice, so its terrain keeps the`
          + ` ${((terrainSampleShape(scene.terrain)?.spacing_m ?? 0) * 1000).toFixed(4).replace(/\.?0+$/, "")} mm pitch it was authored at`
        : ""));
    return true;
  }

  setQuality(quality: GPUQuality, paneId: PaneId = PRIMARY_PANE_ID) {
    const state = this.session(paneId).method.getState();
    validateMethodConfiguration(state.methodId, quality, state.overrides[state.methodId] ?? {});
    this.announceGPURebuild(`Apply ${quality} quality`, paneId);
    this.session(paneId).method.getState().setQuality(quality);
    this.reset(undefined, undefined, paneId);
    this.session(paneId).runtime.getState().setNotice(`Quality ${quality} · simulation reset`);
  }

  /** Install another registered solver for this pane's scene, from t = 0. */
  setMethod(methodId: string, paneId: PaneId = PRIMARY_PANE_ID) {
    const session = this.session(paneId), state = session.method.getState();
    if (methodId === state.methodId) return;
    const method = getMethod(methodId), sceneId = session.scene.getState().scene.sceneId ?? "";
    if (method.id !== methodId) throw new Error(`Unknown simulation method ${methodId}`);
    if (method.scenes && !method.scenes.includes(sceneId)) {
      session.runtime.getState().setNotice(`${method.shortLabel} runs only ${method.scenes.join(", ")}`, "warn");
      return;
    }
    validateMethodConfiguration(methodId, state.quality, state.overrides[methodId] ?? {});
    session.method.getState().setMethod(methodId);
    this.announceGPURebuild(`Switch solver to ${method.shortLabel}`, paneId);
    this.reset(undefined, undefined, paneId);
    session.runtime.getState().setNotice(`Solver ${method.shortLabel} · simulation reset`);
  }

  /** Structural settings start from a defined t=0 state. Runtime-safe settings
   * are applied to the live GPU solver without changing the simulation clock. */
  private announceGPURebuild(operation: string, paneId: PaneId = PRIMARY_PANE_ID) {
    const current = this.session(paneId).diagnostics.getState().gpuStatus;
    if (!gpuStatusAcceptsRebuild(current)) return;
    this.session(paneId).diagnostics.getState().set({ gpuStatus: {
      state: "initializing",
      label: "Preparing GPU work plan",
      phase: "planning",
      completed: 0,
      total: 0,
      startedAt_ms: performance.now(),
      kind: "rebuild",
      operation,
      retainingPrevious: current.state === "ready" || (current.state === "initializing" && Boolean(current.retainingPrevious)),
      resource: getMethod(this.session(paneId).method.getState().methodId).resource,
    } });
  }

  setMethodParam(methodId: string, key: string, value: MethodParamValue, paneId: PaneId = PRIMARY_PANE_ID) {
    const method = getMethod(methodId), spec = method.params.find((candidate) => candidate.key === key);
    const state = this.session(paneId).method.getState();
    validateMethodConfiguration(methodId, state.quality, { ...state.overrides[methodId], [key]: value });
    const impact = methodConfigurationImpact(method, state.quality, state.overrides[methodId] ?? {}, { ...state.overrides[methodId], [key]: value });
    const structural = methodId === state.methodId && (impact === "rebuild" || impact === "reset");
    if (structural) this.announceGPURebuild(`Apply ${spec?.label ?? key}: ${String(value)}`, paneId);
    this.session(paneId).method.getState().setParam(methodId, key, value);
    if (structural) this.reset(undefined, undefined, paneId);
  }

  resetMethodParam(methodId: string, key: string, paneId: PaneId = PRIMARY_PANE_ID) {
    const method = getMethod(methodId), spec = method.params.find((candidate) => candidate.key === key);
    const state = this.session(paneId).method.getState();
    const overrides = { ...state.overrides[methodId] };
    delete overrides[key];
    validateMethodConfiguration(methodId, state.quality, overrides);
    const impact = methodConfigurationImpact(method, state.quality, state.overrides[methodId] ?? {}, overrides);
    const structural = methodId === state.methodId && (impact === "rebuild" || impact === "reset");
    if (structural) this.announceGPURebuild(`Restore ${spec?.label ?? key} default`, paneId);
    this.session(paneId).method.getState().resetParam(methodId, key);
    if (structural) this.reset(undefined, undefined, paneId);
  }

  // ---- authoring: draft/commit, history ----------------------------------

  /**
   * The live document, cloned so history never aliases store state. Its solid
   * patch list is the exception: it is shared, as every history copy shares it.
   */
  private documentSnapshot(label: string, paneId: PaneId = PRIMARY_PANE_ID): EditorHistorySnapshot {
    const sceneStore = this.session(paneId).scene.getState();
    const snapshot = { label, scene: historySceneCopy(sceneStore.scene), presetId: sceneStore.presetId };
    snapshotDocuments.set(snapshot, sceneStore.scene);
    return snapshot;
  }

  /**
   * Push the pre-edit document onto the undo stack. `coalesceKey` groups a
   * continuing gesture — a held slider, a repeated nudge — into one entry.
   * An open gesture already holds the pre-gesture snapshot, so document writes
   * made during one join it and are recorded when it closes.
   */
  private recordHistory(label: string, coalesceKey?: string, paneId: PaneId = PRIMARY_PANE_ID) {
    if (this.runtime(paneId).gesture) return;
    this.session(paneId).history.getState().record(this.documentSnapshot(label, paneId), { coalesceKey });
  }

  /**
   * Direct manipulation is a live-preview / commit-on-release split: the drag
   * touches only runtime state the renderer already owns (`manipulateBody`),
   * and the document changes once, when the gesture commits. That keeps one
   * undo entry per gesture and one solver invalidation per edit.
   *
   * Refused (undefined, with a notice) while another gesture is open: two
   * gestures sharing one pre-gesture snapshot is how an edit used to land with
   * no undo entry. Sparse CM12 commits fluid geometry through resident shape
   * edits. Lattice and unsupported seed changes still use the renderer's
   * solver-key path.
   */
  beginEdit(label: string, paneId: PaneId = PRIMARY_PANE_ID): EditGesture | undefined {
    return this.openGesture(label, undefined, paneId);
  }

  /**
   * Open a gesture whose proposals go to the draft store; the document is not
   * touched until the gesture commits.
   */
  beginDraft(subject: SceneDraftSubject, label: string, paneId: PaneId = PRIMARY_PANE_ID): EditGesture | undefined {
    return this.openGesture(label, subject, paneId);
  }

  /**
   * One edit in one call: a gesture opened, written and committed. Inside an
   * open gesture the write joins that gesture instead — its snapshot already
   * holds the pre-gesture document — and a re-seed it asks for is owed when
   * that gesture closes.
   */
  edit(
    label: string,
    change: Partial<SceneDescription> | (() => void),
    options: { reseed?: boolean } = {},
    paneId: PaneId = PRIMARY_PANE_ID,
  ): boolean {
    const open = this.runtime(paneId).gesture;
    const gesture = open ? undefined : this.openGesture(label, undefined, paneId);
    if (typeof change === "function") change();
    else this.session(paneId).scene.getState().patchScene(change);
    if (open) { open.reseedOwed ||= options.reseed === true; return true; }
    return gesture!.commit({ reseed: options.reseed });
  }

  private openGesture(label: string, subject: SceneDraftSubject | undefined, paneId: PaneId): EditGesture | undefined {
    const paneRuntime = this.runtime(paneId);
    if (paneRuntime.gesture) {
      this.session(paneId).runtime.getState().setNotice(`Finish ${paneRuntime.gesture.label.toLowerCase()} first`, "warn");
      return undefined;
    }
    if (subject) this.session(paneId).sceneDraft.getState().beginDraft(subject, label);
    const gesture: OpenEditGesture = {
      label, snapshot: this.documentSnapshot(label, paneId), draft: subject !== undefined, reseedOwed: false,
    };
    paneRuntime.gesture = gesture;
    const isOpen = () => this.paneRuntimes.get(paneId)?.gesture === gesture;
    return {
      label,
      get open() { return isOpen(); },
      commit: (options = {}) => this.closeGesture(gesture, options, paneId),
      cancel: () => { this.closeGesture(gesture, undefined, paneId); },
    };
  }

  /**
   * Close `gesture` — committed with `options`, or cancelled without — if it is
   * still the pane's open one. `reseed` is a request, not an instruction:
   * `sceneEditRequiresReset` decides. An edit confined to the uniform tier —
   * aiming the hose, changing density — is adopted by the running solver
   * through `applySceneUniforms`, so resetting for it would throw away the
   * simulation the user is editing in order to apply a buffer write. Scene
   * fields the solver cannot adopt live reach it no other way, and an edit the
   * renderer shows but the physics ignores is the worst outcome for a WYSIWYG
   * editor.
   */
  private closeGesture(gesture: OpenEditGesture, options: EditCommitOptions | undefined, paneId: PaneId): boolean {
    const paneRuntime = this.runtime(paneId);
    if (paneRuntime.gesture !== gesture) return false;
    paneRuntime.gesture = undefined;
    const session = this.session(paneId);
    const sceneStore = session.scene.getState();
    if (gesture.draft) {
      const draftStore = session.sceneDraft.getState();
      const draft = draftStore.draft;
      draftStore.clearDraft();
      if (options && draft) {
        if (options.announceRebuild) this.announceGPURebuild(options.announceRebuild, paneId);
        sceneStore.patchScene(draft.patch);
      }
    }
    if (options?.patch) sceneStore.patchScene(options.patch);
    const committed = session.scene.getState().scene;
    if (!documentChangedSince(gesture.snapshot, committed)) return false;
    session.history.getState().record(gesture.snapshot);
    if ((options?.reseed || gesture.reseedOwed)
      && sceneEditRequiresReset(gesture.snapshot.scene, committed, session.method.getState().methodId)) {
      // reset() re-selects the first body; an editor gesture must keep the
      // thing the user is still holding selected.
      const selection = session.ui.getState().selection;
      this.reset(undefined, undefined, paneId);
      session.ui.getState().select(selection);
    } else this.adoptRigidBodies(committed, paneId);
    session.runtime.getState().setNotice(gesture.label);
    return true;
  }

  /**
   * End the open gesture without recording it, because the document it was
   * about is being replaced. Its handle goes stale, so its owner's late commit
   * or cancel does nothing.
   */
  private abandonGesture(paneId: PaneId) {
    const paneRuntime = this.runtime(paneId);
    const gesture = paneRuntime.gesture;
    if (!gesture) return;
    paneRuntime.gesture = undefined;
    if (gesture.draft) this.session(paneId).sceneDraft.getState().clearDraft();
    this.session(paneId).runtime.getState().setNotice(`${gesture.label} was interrupted`, "warn");
  }

  /**
   * A control widget's write: runtime input, not authoring. The document takes
   * it, so a save keeps the throttle where the user left it, but no history is
   * recorded and nothing reseeds — a control that would need a reset is a
   * provider bug, refused here rather than quietly restarting the run.
   */
  applyRuntimeControl(patch: Partial<SceneDescription>, paneId: PaneId = PRIMARY_PANE_ID) {
    const sceneStore = this.session(paneId).scene.getState();
    const before = sceneStore.scene;
    if (sceneEditRequiresReset(before, { ...before, ...patch }, this.session(paneId).method.getState().methodId)) {
      throw new Error("A runtime control cannot change what the solver was built from");
    }
    sceneStore.patchScene(patch);
    this.adoptRigidBodies(this.session(paneId).scene.getState().scene, paneId);
  }

  /**
   * Reconcile the running roster with an edit that did not take a reset.
   *
   * `reset` is the only other place a pane's roster is built, so without this a
   * body added while the clock runs would be in the document, on screen, and
   * absent from `advanceTo` — the solver would never hear about it.
   */
  private adoptRigidBodies(scene: SceneDescription, paneId: PaneId = PRIMARY_PANE_ID) {
    const paneRuntime = this.runtime(paneId);
    const before = paneRuntime.bodies;
    const after = adoptRigidBodyRoster(before, scene.rigidBodies);
    paneRuntime.bodies = after;
    if (scene.rigidBodies.some(body => body.launcher)) paneRuntime.projectiles ??= new ProjectileSimulation();
    else paneRuntime.projectiles = undefined;
    if (before.length === after.length && before.every((body, index) => body === after[index])) return;
    this.publishBodies(rigidDiagnostics(after, scene.fluid.gravity_m_s2), paneId);
  }

  /**
   * Adopt a document some other authority wrote straight into a pane's store.
   *
   * A gesture commit's tail without the gesture. The compare mirror is the one such
   * authority: pane B's document is pane A's plus a diff, so an edit in A is
   * mirrored by *writing B's scene store* — which moves B's drawing and moves
   * neither B's running rigid roster nor B's solver. A sphere placed in A then
   * exists in B's document, on B's screen, and nowhere in B's `advanceTo`.
   *
   * No history entry and no notice, because the edit happened in the other
   * pane: the undo stack belongs to the pane the reader actually edited, and
   * one gesture must not read back as two.
   *
   * The reset is `sceneEditRequiresReset`'s decision, exactly as it is for the
   * pane that was edited — so a uniform-tier field the live solver adopts
   * through `applySceneUniforms` costs this pane no more than it cost that one,
   * and a structural or seed-tier change re-seeds both.
   */
  adoptSceneEdit(previous: SceneDescription, paneId: PaneId = PRIMARY_PANE_ID): boolean {
    const committed = this.session(paneId).scene.getState().scene;
    // Documents are immutable at this boundary, so identity is the whole test —
    // and much cheaper than `canonicalScene` over a sculpted terrain grid.
    if (committed === previous) return false;
    const session = this.session(paneId);
    if (takesLiveSolidEdits(session.method.getState().methodId)
      && !sameSolidPatchList(previous.solidVoxels, committed.solidVoxels)
      && !sceneEditRequiresReset(previous, committed, session.method.getState().methodId)) {
      // Compare mirroring writes the store first. Restore the accepted document
      // synchronously, before a draw can bypass this pane's own water proof.
      const presetId = session.scene.getState().presetId;
      session.scene.getState().setScene(previous, presetId);
      // From here the pane owes this document until its solids are checked,
      // however busy it is now. The newest replaces whatever was still waiting.
      const paneRuntime = this.runtime(paneId);
      paneRuntime.mirroredSolidEdit = paneRuntime.mirroredSolidEditInFlight === committed
        ? undefined : { scene: committed, presetId };
      this.submitMirroredSolidEdit(paneId);
      return true;
    }
    // The pane now runs the document it was just handed, which is newer than
    // anything it still owed.
    this.runtime(paneId).mirroredSolidEdit = undefined;
    if (sceneEditRequiresReset(previous, committed, this.session(paneId).method.getState().methodId)) {
      // Same care a gesture commit takes: reset() re-selects the first body, and a
      // mirrored edit must not steal the selection out of the receiving pane.
      const selection = this.session(paneId).ui.getState().selection;
      // Nor does it pause: the pane is keeping up with an edit, and the host
      // keeps running if it was — a mirror that paused would freeze the
      // comparison it exists to keep running.
      this.reset(undefined, undefined, paneId, { pause: false });
      this.session(paneId).ui.getState().select(selection);
    } else this.adoptRigidBodies(committed, paneId);
    return true;
  }

  /**
   * Check the mirrored document a pane owes, once the pane can check it.
   *
   * A pane that is mid-stroke, mid-undo or still without a renderer keeps the
   * document it has accepted and goes on owing the mirrored one. It is checked
   * the moment the pane comes free: a mirrored edit is never lost to arriving
   * at a bad time, which is how two panes ended up showing different scenes
   * behind a notice that had already faded.
   *
   * A refusal is different. It is this pane's own water proof speaking, so the
   * pane stays on the document it accepted and says that it did.
   */
  private submitMirroredSolidEdit(paneId: PaneId) {
    const session = this.session(paneId), paneRuntime = this.runtime(paneId);
    const owed = paneRuntime.mirroredSolidEdit;
    const accept = paneRuntime.acceptLiveSolidEdit;
    // Without a renderer there is nothing to ask; registering one comes back here.
    if (!owed || !accept) return;
    if (session.ui.getState().voxelStrokePending) {
      paneRuntime.mirroredSolidEditWatch ??= session.ui.subscribe((ui) => {
        if (ui.voxelStrokePending) return;
        paneRuntime.mirroredSolidEditWatch?.();
        paneRuntime.mirroredSolidEditWatch = undefined;
        if (this.paneRuntimes.get(paneId) === paneRuntime) this.submitMirroredSolidEdit(paneId);
      });
      return;
    }
    paneRuntime.mirroredSolidEdit = undefined;
    const base = session.scene.getState().scene;
    if (base === owed.scene) return;
    paneRuntime.mirroredSolidEditInFlight = owed.scene;
    // The pane's edit queue holds `voxelStrokePending` up while this is in
    // flight; its lowering the flag is what submits a document that arrived
    // meanwhile.
    void solidEditQueue(session).submit({ base, next: owed.scene, commit: () => {
      session.scene.getState().setScene(owed.scene, owed.presetId);
      this.adoptRigidBodies(owed.scene, paneId);
    } }, accept).catch((error: unknown) => {
      const reason = error instanceof Error ? error.message : "the edit was rejected.";
      session.runtime.getState().setNotice(`This pane did not take the mirrored voxel edit: ${reason}`, "warn");
    }).finally(() => {
      if (paneRuntime.mirroredSolidEditInFlight === owed.scene) paneRuntime.mirroredSolidEditInFlight = undefined;
    });
  }

  private applyHistorySnapshot(entry: EditorHistorySnapshot, verb: string, paneId: PaneId = PRIMARY_PANE_ID) {
    const current = this.session(paneId).scene.getState().scene;
    const next = historySceneCopy(entry.scene);
    const voxelOnly = sceneEqualExcept(current, next, ["solidVoxels"]);
    // The backdrop is render-only document data (no solver reads it), so an
    // undo that touches only it, the scenery, the lights, or any mix keeps the
    // running water.
    const sceneryOnly = sceneEqualExcept(current, next, ["scenery", "backdrop", "lighting"]);
    if (sceneryOnly || (voxelOnly && takesLiveSolidEdits(this.session(paneId).method.getState().methodId))) {
      this.session(paneId).scene.getState().setScene(next, entry.presetId);
      const ui = this.session(paneId).ui.getState();
      if (ui.selection?.kind === "scenery") {
        const id = sceneryIdFromSelection(ui.selection.id);
        if (id && !findSceneryNode(next, id)) ui.select(undefined);
      }
    } else this.reset(next, entry.presetId, paneId);
    this.session(paneId).runtime.getState().setNotice(entry.label ? `${verb} ${entry.label}` : `${verb} last edit`);
  }

  /** Register the viewport's atomic GPU acceptance seam for history edits. */
  registerLiveSolidEditAcceptance(paneId: PaneId, accept: (next: SceneDescription, base: SceneDescription) => Promise<void>): () => void {
    const checked = async (next: SceneDescription, base: SceneDescription) => {
      this.runtime(paneId).interaction?.validateSolidEdit(next);
      await accept(next, base);
    };
    this.runtime(paneId).acceptLiveSolidEdit = checked;
    // A document mirrored before the viewport mounted is checked now.
    this.submitMirroredSolidEdit(paneId);
    // Looked up again on the way out: attaching a realm replaces the runtime
    // this was registered on and carries the seam across.
    return () => {
      const runtime = this.paneRuntimes.get(paneId);
      if (runtime?.acceptLiveSolidEdit === checked) runtime.acceptLiveSolidEdit = undefined;
    };
  }

  /**
   * The registered acceptance seam, for a solid edit proposed away from the
   * canvas (a selection verb): the same preflight a stroke is committed through.
   * Absent until the viewport has a renderer to ask.
   */
  liveSolidEditAcceptance(paneId: PaneId = PRIMARY_PANE_ID): ((next: SceneDescription, base: SceneDescription) => Promise<void>) | undefined {
    return this.runtime(paneId).acceptLiveSolidEdit;
  }

  private moveHistory(direction: "undo" | "redo", paneId: PaneId): boolean {
    const session = this.session(paneId);
    if (session.ui.getState().voxelStrokePending) return false;
    // A history move under an open gesture would leave it holding a snapshot
    // of a document that is no longer the one it is editing.
    const open = this.runtime(paneId).gesture;
    if (open) { session.runtime.getState().setNotice(`Finish ${open.label.toLowerCase()} before ${direction === "undo" ? "undoing" : "redoing"}`, "warn"); return false; }
    const history = session.history.getState();
    const stack = direction === "undo" ? history.past : history.future;
    const entry = stack[stack.length - 1];
    if (!entry) { session.runtime.getState().setNotice(`Nothing to ${direction}`); return false; }
    const current = session.scene.getState().scene;
    // The store gets its own document back, over the patches the entry holds.
    const next = historySceneCopy(entry.scene);
    const voxelOnly = sceneEqualExcept(current, next, ["solidVoxels"]);
    const solidChanged = !sameSolidPatchList(current.solidVoxels, next.solidVoxels);
    const verb = direction === "undo" ? "Undid" : "Redid";
    if (voxelOnly && solidChanged && takesLiveSolidEdits(session.method.getState().methodId)) {
      const accept = this.runtime(paneId).acceptLiveSolidEdit;
      if (!accept) { session.runtime.getState().setNotice("Wait for the scene to be ready before changing voxel history.", "warn"); return false; }
      // The standing document over the patches the entry holds: every other
      // field is the very object the runtime already has, so what crosses to it
      // is what the move changes — the patch count an undo goes back to, the
      // patches a redo appends — and never the document.
      const target: SceneDescription = { ...current, solidVoxels: entry.scene.solidVoxels };
      session.runtime.getState().setNotice(`Checking ${direction} against the current water…`);
      // Through the pane's edit queue, which holds `voxelStrokePending` up
      // meanwhile and writes the move only if the document is still this one.
      void solidEditQueue(session).submit({ base: current, next: target, commit: () => {
        session.history.getState()[direction](this.documentSnapshot("", paneId));
        session.scene.getState().setScene(target, entry.presetId);
        session.runtime.getState().setNotice(entry.label ? `${verb} ${entry.label}` : `${verb} last edit`);
      } }, accept).catch((error: unknown) => {
        session.runtime.getState().setNotice(error instanceof Error ? error.message : `Could not ${direction} this edit.`, "warn");
      });
      return true;
    }
    session.history.getState()[direction](this.documentSnapshot("", paneId));
    this.applyHistorySnapshot(entry, verb, paneId);
    return true;
  }

  undo(paneId: PaneId = PRIMARY_PANE_ID): boolean { return this.moveHistory("undo", paneId); }
  redo(paneId: PaneId = PRIMARY_PANE_ID): boolean { return this.moveHistory("redo", paneId); }

  // ---- rigid-body roster ------------------------------------------------

  addBody(shape: RigidShape, paneId: PaneId = PRIMARY_PANE_ID) {
    const sceneStore = this.session(paneId).scene.getState();
    const scene = sceneStore.scene;
    if (scene.rigidBodies.length >= MAX_BODIES) { this.session(paneId).runtime.getState().setNotice(`Renderer limit is ${MAX_BODIES} bodies in this verified increment`, "warn"); return; }
    this.recordHistory(`add ${shape}`, undefined, paneId);
    const bodyIndex = nextRigidBodyIndex(scene.rigidBodies, shape);
    const description = createBodyDescription(shape, bodyIndex, scene.container.height_m);
    sceneStore.patchScene({ rigidBodies: [...scene.rigidBodies, description] });
    const paneRuntime = this.runtime(paneId);
    paneRuntime.bodies = [...paneRuntime.bodies, initializeRigidBody(description)];
    this.publishBodies(undefined, paneId);
    this.session(paneId).ui.getState().selectBody(description.id);
    this.session(paneId).runtime.getState().setNotice(`${description.name} added above the container`);
  }

  /**
   * Spawn a body at a specific point, e.g. dropped from the viewport tray.
   * Tray drops start the clock so the body visibly falls; editor placement
   * passes `autoRun: false` because authoring geometry is an edit, not a throw.
   */
  /**
   * Returns the body it created, so a caller that places one in order to act on
   * it immediately — the DRAG tool grabbing what an empty click just dropped —
   * does not have to re-find it by guessing the generated id.
   */
  addBodyAt(shape: RigidShape, position: RigidBodyState["position_m"], options: { autoRun?: boolean; dimensions_m?: Vec3 } = {}, paneId: PaneId = PRIMARY_PANE_ID): RigidBodyDescription | undefined {
    const sceneStore = this.session(paneId).scene.getState();
    const scene = sceneStore.scene;
    if (scene.rigidBodies.length >= MAX_BODIES) { this.session(paneId).runtime.getState().setNotice(`Renderer limit is ${MAX_BODIES} bodies in this verified increment`, "warn"); return undefined; }
    this.recordHistory(`place ${shape}`, undefined, paneId);
    const bodyIndex = nextRigidBodyIndex(scene.rigidBodies, shape);
    // The size the placement row is showing, when it is showing one. Applied
    // before the radius is taken, or a body sized up in the strip would be
    // rested against the footprint of the one the table ships.
    const template = options.dimensions_m === undefined
      ? createBodyDescription(shape, bodyIndex, scene.container.height_m)
      : { ...createBodyDescription(shape, bodyIndex, scene.container.height_m), dimensions_m: options.dimensions_m };
    const radius = boundingRadius(template);
    const description = { ...template, position_m: {
      x: Math.min(scene.container.width_m / 2 - radius, Math.max(-scene.container.width_m / 2 + radius, position.x)),
      y: Math.min(scene.container.height_m + 0.8, Math.max(radius, position.y)),
      z: Math.min(scene.container.depth_m / 2 - radius, Math.max(-scene.container.depth_m / 2 + radius, position.z))
    }, linearVelocity_m_s: { x: 0, y: 0, z: 0 } };
    sceneStore.patchScene({ rigidBodies: [...scene.rigidBodies, description] });
    const paneRuntime = this.runtime(paneId);
    paneRuntime.bodies = [...paneRuntime.bodies, initializeRigidBody(description)];
    this.publishBodies(undefined, paneId);
    this.session(paneId).ui.getState().selectBody(description.id);
    // Starting the clock is a transport act, and the transport is the host's:
    // a body dropped into pane B has to start the pair, not pane B alone.
    if (options.autoRun !== false) this.setRunState("running");
    this.session(paneId).runtime.getState().setNotice(`${description.name} ${options.autoRun === false ? "placed" : "dropped into the scene"}`);
    return description;
  }

  removeBody(bodyId: string, paneId: PaneId = PRIMARY_PANE_ID) {
    const sceneStore = this.session(paneId).scene.getState();
    if (!sceneStore.scene.rigidBodies.some((body) => body.id === bodyId)) return;
    this.recordHistory("remove body", undefined, paneId);
    const descriptions = sceneStore.scene.rigidBodies.filter((body) => body.id !== bodyId);
    sceneStore.patchScene({ rigidBodies: descriptions });
    const paneRuntime = this.runtime(paneId);
    paneRuntime.bodies = paneRuntime.bodies.filter((body) => body.description.id !== bodyId);
    this.publishBodies(undefined, paneId);
    // Deleting is not a way of selecting something else: land on empty rather
    // than jumping the gizmo onto whichever body happens to be first.
    this.session(paneId).ui.getState().select(undefined);
    // One clock, so an edit that stops it stops it for every pane.
    this.setRunState("paused");
    this.session(paneId).runtime.getState().setNotice("Body removed");
  }

  /**
   * Held numeric controls fire per input event, so the default coalesce key is
   * the edited field: one undo entry per property the user swept, not one per
   * pixel of slider travel.
   */
  updateBody(bodyId: string, patch: Partial<RigidBodyDescription>, coalesceKey = `body:${bodyId}:${Object.keys(patch).sort().join(",")}`, paneId: PaneId = PRIMARY_PANE_ID) {
    const sceneStore = this.session(paneId).scene.getState();
    this.recordHistory("body edit", coalesceKey, paneId);
    const descriptions = sceneStore.scene.rigidBodies.map((body) => body.id === bodyId ? { ...body, ...patch } : body);
    sceneStore.patchScene({ rigidBodies: descriptions });
    const description = descriptions.find((item) => item.id === bodyId);
    const paneRuntime = this.runtime(paneId);
    if (description) paneRuntime.bodies = paneRuntime.bodies.map((body) => {
      if (body.description.id !== bodyId) return body;
      const updated = initializeRigidBody(description);
      updated.position_m = { ...(patch.position_m ?? body.position_m) };
      return updated;
    });
    this.publishBodies(undefined, paneId);
    this.session(paneId).runtime.getState().setNotice("Body parameters updated");
  }

  resetBody(bodyId: string, paneId: PaneId = PRIMARY_PANE_ID) {
    const paneRuntime = this.runtime(paneId);
    paneRuntime.bodies = paneRuntime.bodies.map((body) => body.description.id === bodyId ? initializeRigidBody(body.description) : body);
    this.publishBodies(undefined, paneId);
    // One clock, so an edit that stops it stops it for every pane.
    this.setRunState("paused");
  }

  dropBody(bodyId: string, paneId: PaneId = PRIMARY_PANE_ID) {
    const scene = this.session(paneId).scene.getState().scene;
    const paneRuntime = this.runtime(paneId);
    paneRuntime.bodies = paneRuntime.bodies.map((body) => {
      if (body.description.id !== bodyId) return body;
      return initializeRigidBody({ ...body.description, position_m: { x: body.position_m.x, y: scene.container.height_m + boundingRadius(body.description) + 0.08, z: body.position_m.z }, linearVelocity_m_s: { x: 0, y: 0, z: 0 } });
    });
    this.publishBodies(undefined, paneId);
    // One clock, so a gesture that starts it starts it for every pane.
    this.setRunState("running");
    this.session(paneId).runtime.getState().setNotice("Body released with buoyancy, drag, torque, and fluid reaction enabled");
  }

  // ---- body holds -------------------------------------------------------

  /** The pane's kinematic hold, if any; see `BodyHold`. */
  bodyHold(paneId: PaneId = PRIMARY_PANE_ID): BodyHold | undefined {
    return this.runtime(paneId).hold;
  }

  carrying(paneId: PaneId = PRIMARY_PANE_ID): boolean {
    return this.runtime(paneId).hold?.kind === "carry";
  }

  /**
   * Pick a body up and keep it in hand until it is put down.
   *
   * From the pose the user can see: during a run the GPU owns rigid motion, and
   * picking up from the authored position would teleport a settled cup back to
   * where it was placed. The published pose first and the authored one as the
   * fallback, because the roster is empty for a whole rebuild. Carrying selects
   * the body, and selecting anything else puts it down where it is. It arms and
   * disarms nothing: while something is in hand a click means "put it down"
   * whatever tool is armed underneath, which makes the carry a parenthesis.
   */
  beginCarry(bodyId: string, label?: string, paneId: PaneId = PRIMARY_PANE_ID): boolean {
    const session = this.session(paneId);
    const current = this.runtime(paneId).hold;
    if (current?.kind === "carry" && current.bodyId === bodyId) return true;
    const pose_m = drawnBodies(session.diagnostics).find((body) => body.description.id === bodyId)?.position_m
      ?? session.scene.getState().scene.rigidBodies.find((body) => body.id === bodyId)?.position_m;
    if (!pose_m) return false;
    const ui = session.ui.getState();
    if (ui.selectedBodyId !== bodyId) ui.selectBody(bodyId);
    const hold = carryHold(bodyId, label, ui.camera, pose_m, performance.now());
    this.beginHold(hold, carryOrientation(ui.camera, 0), paneId);
    const runtime = this.runtime(paneId);
    runtime.holdWatch = session.ui.subscribe((state) => {
      if (state.selectedBodyId !== bodyId) this.endCarry(false, paneId);
    });
    return true;
  }

  /** Drive the carried body to where the pointer ray meets its carry plane. */
  carryTo(ray: { origin: Vec3; direction: Vec3 }, timeStamp_ms: number, paneId: PaneId = PRIMARY_PANE_ID) {
    const hold = this.carryHoldOf(paneId);
    if (!hold) return;
    const scene = this.session(paneId).scene.getState().scene;
    const description = scene.rigidBodies.find((body) => body.id === hold.bodyId);
    if (!description) { this.endCarry(false, paneId); return; }
    const next = carryAlong(hold, ray, timeStamp_ms, scene, description);
    if (next) this.driveCarry(next, paneId);
  }

  /** The wheel walks the carry plane along the view, then follows the pointer onto it. */
  walkCarry(wheelDeltaY: number, ray: { origin: Vec3; direction: Vec3 }, timeStamp_ms: number, paneId: PaneId = PRIMARY_PANE_ID) {
    const hold = this.carryHoldOf(paneId);
    if (!hold) return;
    this.runtime(paneId).hold = carryWalk(hold, wheelDeltaY);
    this.carryTo(ray, timeStamp_ms, paneId);
  }

  /** Shift: the fine gear, re-anchored where the body already is so nothing jumps. */
  gearCarry(fine: boolean, paneId: PaneId = PRIMARY_PANE_ID) {
    const hold = this.carryHoldOf(paneId);
    if (hold) this.runtime(paneId).hold = carryGear(hold, fine);
  }

  /** Q/E: tip about the camera's right, so "pour towards me" is the same key from every side. */
  tiltCarry(steps: number, paneId: PaneId = PRIMARY_PANE_ID) {
    const hold = this.carryHoldOf(paneId);
    const next = hold && carryTilt(hold, steps);
    if (!next) return;
    this.driveCarry(next, paneId);
    this.publishCarry(paneId);
  }

  /**
   * Put it down, or put it back. `restore` is Escape: the body returns to where
   * it was picked up, upright. An ordinary put-down leaves it where it is and
   * hands it to gravity.
   */
  endCarry(restore = false, paneId: PaneId = PRIMARY_PANE_ID): boolean {
    const hold = this.carryHoldOf(paneId);
    if (!hold) return false;
    if (restore) this.runtime(paneId).hold = { ...hold, position_m: hold.grip.origin_m, grip: { ...hold.grip, tilt_rad: 0 } };
    this.releaseHold(paneId);
    return true;
  }

  /** Let go of whatever the pane holds, where it is; for a viewport going away. */
  releaseBodyHold(paneId: PaneId = PRIMARY_PANE_ID) {
    this.releaseHold(paneId);
  }

  /**
   * The throw: a press-drag on a body. Velocity is the pointer's, so a fling
   * leaves the hand moving. A move or end for a throw that is no longer the
   * pane's hold (a carry or gizmo took over) does nothing.
   */
  dragBody(bodyId: string, position: RigidBodyState["position_m"], velocity: RigidBodyState["linearVelocity_m_s"], phase: BodyDragPhase, orientation?: RigidBodyState["orientation"], paneId: PaneId = PRIMARY_PANE_ID) {
    this.manipulate("throw", bodyId, position, velocity, phase, orientation, paneId);
  }

  /**
   * Gizmo manipulation. Same hold as the throw, with no imposed velocity. The
   * pose lives in runtime state only until the gesture commits it to the document.
   */
  manipulateBody(bodyId: string, position: RigidBodyState["position_m"], phase: BodyDragPhase, orientation?: RigidBodyState["orientation"], paneId: PaneId = PRIMARY_PANE_ID) {
    this.manipulate("gizmo", bodyId, position, { x: 0, y: 0, z: 0 }, phase, orientation, paneId);
  }

  private manipulate(kind: "throw" | "gizmo", bodyId: string, position_m: Vec3, velocity_m_s: Vec3, phase: BodyDragPhase, orientation: RigidBodyState["orientation"] | undefined, paneId: PaneId) {
    if (phase === "start") { this.beginHold({ kind, bodyId, position_m, velocity_m_s }, orientation, paneId); return; }
    const current = this.runtime(paneId).hold;
    if (current?.kind !== kind || current.bodyId !== bodyId) return;
    if (phase === "move") { this.driveHold({ kind, bodyId, position_m, velocity_m_s }, orientation, paneId); return; }
    this.runtime(paneId).hold = { kind, bodyId, position_m, velocity_m_s };
    this.releaseHold(paneId, orientation);
  }

  private carryHoldOf(paneId: PaneId): CarryHold | undefined {
    const hold = this.runtime(paneId).hold;
    return hold?.kind === "carry" ? hold : undefined;
  }

  private driveCarry(hold: CarryHold, paneId: PaneId) {
    this.driveHold(hold, carryOrientation(this.session(paneId).ui.getState().camera, hold.grip.tilt_rad), paneId);
  }

  /** Release the previous hold, then take this one. */
  private beginHold(hold: BodyHold, orientation: RigidBodyState["orientation"] | undefined, paneId: PaneId) {
    this.releaseHold(paneId);
    this.driveHold(hold, orientation, paneId);
    if (hold.kind === "carry") this.publishCarry(paneId);
    // Preserve the transport state so carrying or dragging a body while paused
    // does not advance the simulation.
    if (hold.kind !== "gizmo") this.session(paneId).runtime.getState().setNotice("Kinematic drag active · GPU immersed boundary coupling");
  }

  /**
   * Command the held pose. Held is the whole of "no gravity": the pose is a
   * command, and a body that also integrated would sink out of the hand
   * between the frames where the pointer happens not to move.
   */
  private driveHold(hold: BodyHold, orientation: RigidBodyState["orientation"] | undefined, paneId: PaneId) {
    const runtime = this.runtime(paneId);
    runtime.hold = hold;
    const body = runtime.bodies.find((candidate) => candidate.description.id === hold.bodyId);
    if (!body) return;
    body.held = true;
    body.position_m = { ...hold.position_m };
    if (orientation) body.orientation = { ...orientation };
    body.linearVelocity_m_s = { ...hold.velocity_m_s };
    body.angularVelocity_rad_s = { x: 0, y: 0, z: 0 }; body.angularMomentum_kg_m2_s = { x: 0, y: 0, z: 0 };
    this.publishBodies(undefined, paneId);
  }

  /** End the pane's hold where it stands and hand the body to gravity. */
  private releaseHold(paneId: PaneId, orientation?: RigidBodyState["orientation"]) {
    const runtime = this.runtime(paneId);
    const hold = runtime.hold;
    if (!hold) return;
    const settled = orientation ?? (hold.kind === "carry"
      ? carryOrientation(this.session(paneId).ui.getState().camera, hold.grip.tilt_rad) : undefined);
    const wasCarry = hold.kind === "carry";
    this.dropHold(paneId);
    const body = runtime.bodies.find((candidate) => candidate.description.id === hold.bodyId);
    if (body) {
      body.held = false;
      body.position_m = { ...hold.position_m };
      if (settled) body.orientation = { ...settled };
      body.linearVelocity_m_s = { x: 0, y: 0, z: 0 };
      body.angularVelocity_rad_s = { x: 0, y: 0, z: 0 }; body.angularMomentum_kg_m2_s = { x: 0, y: 0, z: 0 };
      this.publishBodies(undefined, paneId);
    }
    if (wasCarry || hold.kind === "throw") this.session(paneId).runtime.getState().setNotice("Body released to buoyancy, drag, and collision response");
  }

  /** Forget the hold without touching the body (it is gone, or about to be released). */
  private dropHold(paneId: PaneId) {
    const runtime = this.runtime(paneId);
    const carry = runtime.hold?.kind === "carry";
    runtime.hold = undefined;
    runtime.holdWatch?.();
    runtime.holdWatch = undefined;
    if (carry) this.session(paneId).ui.setState({ carry: undefined });
  }

  /** What the chip reads about a carry; written only when it changes. */
  private publishCarry(paneId: PaneId) {
    const hold = this.carryHoldOf(paneId);
    this.session(paneId).ui.setState({ carry: hold && { bodyId: hold.bodyId, label: hold.label, tiltDegrees: carryTiltDegrees(hold) } });
  }

  // ---- renderer callbacks ------------------------------------------------

  /**
   * Publish transport time only after the corresponding GPU work completes.
   * A pane reports its own completions; the published time is the slowest
   * pane's, so the product never claims a state one of its panes is not in.
   */
  gpuAdvanceCompleted(time_s: number, paneId: PaneId = PRIMARY_PANE_ID) {
    if (!this.clock.completeAdvance(time_s, paneId)) return;
    this.publishSimulationTime();
  }

  /** Drop host-side debt when paused, retaining only work already admitted to a pane's GPU queue. */
  gpuSchedulingPaused(submittedTime_s?: number, paneId: PaneId = PRIMARY_PANE_ID) {
    const runtime = this.runtime(paneId);
    if (this.session(paneId).scene.getState().scene.interaction?.entities.length) {
      const drain = () => this.clock.schedulingPaused(runtime.interaction?.getView().snapshot?.time_s ?? 0, paneId);
      if (runtime.interactionPending) void runtime.interactionPending.then(drain); else drain();
      return;
    }
    this.clock.schedulingPaused(submittedTime_s, paneId);
  }

  recordFrame(metrics: RendererFrameMetrics, resolution: string, paneId: PaneId = PRIMARY_PANE_ID) {
    const diagnostics = this.session(paneId).diagnostics.getState();
    const methodId = metrics.methodId ?? this.session(paneId).method.getState().methodId;
    const context = metrics.context ?? methodId;
    diagnostics.set({
      frameMs: metrics.cpu?.total_ms ?? 0,
      resolution,
      waterSurfacePresentation: metrics.waterSurfacePresentation ?? null,
    });
    const instrumentation = usePerformanceInstrumentationStore.getState();
    if (!instrumentation.enabled) {
      this.pendingCpuTickTrace = undefined;
      return;
    }
    const capturedAt_ms = performance.now();
    // The cadence is this pane's own: two panes reporting into one gate would
    // each suppress the other's report and neither would publish every 100 ms.
    const paneRuntime = this.runtime(paneId);
    const reportDue = context !== paneRuntime.lastPerformanceReportContext
      || capturedAt_ms - paneRuntime.lastPerformanceReportAt_ms >= 100;
    if (!reportDue) return;
    paneRuntime.lastPerformanceReportAt_ms = capturedAt_ms;
    paneRuntime.lastPerformanceReportContext = context;
    const physicsTrace = diagnostics.gpuInfo?.physicsTrace;
    const rendererCPU = metrics.cpu && metrics.cpu.capturedAt_ms >= instrumentation.enabledAt_ms
      && performanceTraceMatchesLane(metrics.cpu, "cpu", "main-thread") ? metrics.cpu : undefined;
    // The tick trace is the *host's* — one clock, measured once — so only the
    // pane that clock runs for may claim it. Letting a second pane's frame
    // consume it would leave pane A's report with no controller CPU at all.
    const hostTick = paneId === PRIMARY_PANE_ID ? this.pendingCpuTickTrace : undefined;
    const controllerCPU = hostTick
      && hostTick.capturedAt_ms >= instrumentation.enabledAt_ms
      && performanceTraceMatchesLane(hostTick, "cpu", "main-thread")
      ? hostTick
      : undefined;
    if (paneId === PRIMARY_PANE_ID) this.pendingCpuTickTrace = undefined;
    const physics = physicsTrace && physicsTrace.capturedAt_ms >= instrumentation.enabledAt_ms
      && performanceTraceMatchesLane(physicsTrace, "gpu", "physics") ? physicsTrace : undefined;
    const cpu = performanceReportCPUTrace({
      physics,
      physicsCPU: diagnostics.gpuInfo?.physicsCPUTrace,
      physicsCaptureIdentity: diagnostics.gpuInfo?.physicsCaptureIdentity,
      controllerCPU,
      rendererCPU,
      context,
    });
    const presentation = metrics.presentation && metrics.presentation.capturedAt_ms >= instrumentation.enabledAt_ms
      && performanceTraceMatchesLane(metrics.presentation, "gpu", "presentation") ? metrics.presentation : undefined;
    const report = {
      methodId,
      context,
      capturedAt_ms,
      cpu,
      physics,
      presentation,
      surfaceExtractionCount: metrics.surfaceExtractionCount,
      surfaceExtractionReason: metrics.surfaceExtractionReason,
      presentationQueue: presentation && metrics.presentationQueue?.sampleId === presentation.sampleId
        ? metrics.presentationQueue : undefined,
      presentationStages: metrics.presentationStages
        && metrics.presentationStages.capturedAt_ms >= instrumentation.enabledAt_ms
        && performanceTraceMatchesLane(metrics.presentationStages, "gpu", "presentation")
        ? metrics.presentationStages : undefined,
    };
    diagnostics.pushPerformanceReport(report);
    const activityStore = usePerformanceActivityStore.getState();
    if (activityStore.enabled && (cpu || report.physics || report.presentation)) {
      const identity: ActivityFrameIdentity = report.physics
        ? {
          frameId: gpuPhysicsPerformanceActivityFrameId(report.physics),
          generation: activityStore.generation,
        }
        : {
          frameId: `${methodId}:${context}:${capturedAt_ms.toFixed(3)}`,
          generation: activityStore.generation,
        };
      const baseFrame = synthesizePerformanceActivityFrame({
        identity,
        context,
        capturedAt_cpu_ms: capturedAt_ms,
        cpu,
        physics: report.physics,
        presentation: report.presentation,
      });
      activityStore.publish(baseFrame);
    }
  }

  // ---- scene scale ---------------------------------------------------------

  /**
   * Scale the world or the detail by a factor of two.
   *
   * A world scale keeps the lattice dimensions and warm re-seeds its updated
   * metre mapping. A detail scale moves the lattice and rebuilds. Compiled
   * pipelines remain cached.
   */
  scaleScene(axis: SceneScaleAxis, factor: SceneScaleFactor, paneId: PaneId = PRIMARY_PANE_ID) {
    const sceneStore = this.session(paneId).scene.getState();
    const next = scaleSceneBy(sceneStore.scene, axis, factor);
    if (!next) {
      const blocked = sceneScaleOption(sceneScaleSummary(sceneStore.scene), axis, factor).blocked;
      this.session(paneId).runtime.getState().setNotice(`Scale refused · ${blocked ?? "unavailable at this size"}`);
      return false;
    }
    const label = `${factor > 1 ? "Doubled" : "Halved"} the ${axis === "world" ? "world size" : "detail"}`;
    if (axis === "detail") this.announceGPURebuild(label, paneId);
    this.edit(label, () => sceneStore.setScene(next, sceneStore.presetId), { reseed: true }, paneId);
    const [nx, ny, nz] = sceneLatticeDimensions(next);
    this.session(paneId).runtime.getState().setNotice(`${label} · ${nx}×${ny}×${nz} cells at ${next.voxelDomain.finestCellSize_m.toFixed(4)} m`);
    return true;
  }

  // ---- initial water body --------------------------------------------------

  /**
   * Grow or shrink the water body about its own centre, without a drag.
   * `volumeFactor` is a volume, so ×2 is twice the water. The water body lives
   * in the solver's seed tier, so the one document write re-seeds.
   */
  scaleFluidBody(volumeFactor: number, paneId: PaneId = PRIMARY_PANE_ID) {
    const scene = this.session(paneId).scene.getState().scene;
    const box = fluidBodyBox(scene);
    if (!box) { this.session(paneId).runtime.getState().setNotice("No water body to resize"); return false; }
    this.edit(volumeFactor > 1 ? "Grew the water body" : "Shrank the water body",
      fluidBodyBoxPatch(scene, scaleFluidBodyVolume(box, volumeFactor, scene)), { reseed: true }, paneId);
    return true;
  }

  // ---- persistence -------------------------------------------------------

  // ---- render-only scenery -------------------------------------------------

  /**
   * Scenery extends the sparse render domain but never enters the solve, so it
   * is the one authoring action that does not need a re-seed.
   */
  addScenery(kind: SceneryPropKind, point_m: RigidBodyState["position_m"], normal: RigidBodyState["position_m"], paneId: PaneId = PRIMARY_PANE_ID) {
    const sceneStore = this.session(paneId).scene.getState();
    const node = createSceneryNodeAt(sceneStore.scene, kind, point_m, normal);
    this.recordHistory(`place ${kind}`, undefined, paneId);
    // A whole scene rather than a patch: the node joins the same list the
    // preset's own scenery lives in, and a merge patch cannot append.
    sceneStore.setScene(addSceneryNode(sceneStore.scene, node), sceneStore.presetId);
    this.session(paneId).ui.getState().select({ kind: "scenery", id: scenerySelectionId(node.id) });
    this.session(paneId).runtime.getState().setNotice(`${node.id} placed`);
    return node;
  }

  /**
   * Remove whatever is selected, from the scene the entity handed back.
   *
   * A whole scene rather than a patch because removing the last prop drops the
   * `props` key, and a merge patch cannot express an absence — so the entity
   * composes the document it wants and this only lands it.
   */
  removeEntity(label: string, next: SceneDescription, paneId: PaneId = PRIMARY_PANE_ID) {
    const sceneStore = this.session(paneId).scene.getState();
    this.edit(label, () => {
      sceneStore.setScene(next, sceneStore.presetId);
      this.session(paneId).ui.getState().select(undefined);
    }, { reseed: true }, paneId);
    this.session(paneId).runtime.getState().setNotice(label);
  }

  removeScenery(id: string, paneId: PaneId = PRIMARY_PANE_ID) {
    const sceneStore = this.session(paneId).scene.getState();
    if (!findSceneryNode(sceneStore.scene, id)) return;
    this.recordHistory("remove scenery", undefined, paneId);
    sceneStore.setScene(withoutSceneryNode(sceneStore.scene, id), sceneStore.presetId);
    this.session(paneId).ui.getState().select(undefined);
    this.session(paneId).runtime.getState().setNotice(`${id} removed`);
  }

  // ---- named scene library ------------------------------------------------

  /** Save the live document under a name, replacing an entry of the same name. */
  saveNamedScene(name: string, paneId: PaneId = PRIMARY_PANE_ID) {
    if (this.session(paneId).ui.getState().voxelStrokePending) {
      this.session(paneId).runtime.getState().setNotice("Finish the voxel stroke before saving.");
      return readSceneLibrary(browserSceneLibraryStorage());
    }
    const sceneStore = this.session(paneId).scene.getState();
    const { methodId, quality, overrides } = this.session(paneId).method.getState();
    const { entries, entry } = saveSceneToLibrary(
      browserSceneLibraryStorage(), name, sceneStore.scene, sceneStore.presetId, {
        savedAt_ms: Date.now(),
        methodProfile: { methodId, quality, overrides: { ...(overrides[methodId] ?? {}) } },
      },
    );
    const persisted = readSceneLibrary(browserSceneLibraryStorage())
      .some((saved) => saved.id === entry.id && saved.scene === entry.scene);
    this.session(paneId).runtime.getState().setNotice(persisted ? `Saved “${entry.name}”`
      : "Scene could not be saved in this browser. Export JSON to keep a copy.", persisted ? "info" : "warn");
    return entries;
  }

  /**
   * Load a library entry as a scene edit, so it is undoable like any other.
   *
   * Routed through the same card as the library grid, which is how a saved
   * validation scene regained the solver profile it was authored under — this
   * path used to drop it and run whatever method happened to be selected.
   */
  loadNamedScene(entry: SceneLibraryEntry, paneId: PaneId = PRIMARY_PANE_ID): boolean {
    return this.openSceneCard(savedSceneCard(entry), paneId);
  }

  loadLocalScene(paneId: PaneId = PRIMARY_PANE_ID): boolean {
    const stored = localStorage.getItem("fluid-lab.scene.v1");
    if (!stored) return false;
    try { const loaded = parseScene(stored); this.reset(loaded, undefined, paneId); this.session(paneId).runtime.getState().setNotice("Loaded the last local scene"); }
    catch { this.session(paneId).runtime.getState().setNotice("Stored scene failed validation", "warn"); }
    return true;
  }

  importScene(name: string, contents: string, paneId: PaneId = PRIMARY_PANE_ID) {
    if (this.session(paneId).ui.getState().voxelStrokePending) {
      this.session(paneId).runtime.getState().setNotice("Finish the voxel stroke before importing a scene.", "warn");
      return;
    }
    try { const loaded = parseScene(contents); this.recordHistory(`import ${name}`, undefined, paneId); this.reset(loaded, undefined, paneId); this.session(paneId).runtime.getState().setNotice(`Loaded ${name}`); }
    catch (error) {
      const detail = error instanceof SyntaxError ? "The file is not valid JSON."
        : error instanceof TypeError ? "The file is missing required scene fields. Export a scene from this editor to use as a template."
        : error instanceof Error ? error.message : "The file does not describe a valid scene.";
      this.session(paneId).runtime.getState().setNotice(`Scene import failed: ${detail}`, "warn");
    }
  }

  applyAndResetFluid(paneId: PaneId = PRIMARY_PANE_ID) {
    this.reset(cloneScene(this.session(paneId).scene.getState().scene), undefined, paneId);
  }

  /**
   * Put the named URL overrides back to what this scene was authored with.
   *
   * The one way a reader gets out of a link someone else tuned. Each key is
   * restored individually — see `sceneOverrideClearPlan` for why this is not a
   * re-parse of the reduced query — and the whole set is one undo entry, so
   * clearing a scene by accident costs a single Ctrl-Z.
   *
   * Startup flags come back as `plan.reload`: `gpu=off` was consumed before any
   * store existed, so the only honest way to retire it is to leave the address
   * without it and load the page again. That is a navigation, and it is the
   * caller's to perform — this reports the keys it could not clear.
   */
  clearOverrides(keys: readonly string[], paneId: PaneId = PRIMARY_PANE_ID): { readonly reload: readonly string[] } {
    const sceneStore = this.session(paneId).scene.getState();
    const plan = sceneOverrideClearPlan(keys, { scene: sceneStore.scene, presetId: sceneStore.presetId });
    const label = keys.length === 1 ? `clear ${keys[0]}` : `clear ${keys.length} overrides`;

    if (plan.scene) {
      // Through the editor gesture rather than `reset`, so that clearing an
      // override the running solver can already adopt — a density, the hose —
      // does not throw away the simulation being watched to apply it.
      const scene = plan.scene;
      this.edit(label, () => sceneStore.setScene(scene), { reseed: true }, paneId);
    }
    const ui = this.session(paneId).ui.getState();
    if (Object.keys(plan.ui).length > 0) this.session(paneId).ui.setState(plan.ui);
    if (Object.keys(plan.svoRenderTuning).length > 0) {
      ui.setSvoRenderTuning({ ...ui.svoRenderTuning, ...plan.svoRenderTuning });
    }
    // Parameters before the method, so a restored value lands on the method it
    // belongs to rather than triggering a rebuild of the one being left.
    for (const param of plan.methodParams) {
      if (param.value === undefined) this.resetMethodParam(param.methodId, param.key, paneId);
      else this.setMethodParam(param.methodId, param.key, param.value, paneId);
    }
    if (plan.quality) this.setQuality(plan.quality, paneId);

    if (!plan.scene && plan.reload.length === keys.length) return { reload: plan.reload };
    this.session(paneId).runtime.getState().setNotice(keys.length === 1
      ? `Restored ${keys[0]} to the authored scene`
      : `Restored ${keys.length - plan.reload.length} overrides to the authored scene`);
    return { reload: plan.reload };
  }
}

export { BUILD_ID };

type SimulationControllerWindow = Window & {
  /**
   * The WebGPU viewport deliberately survives React Fast Refresh so compiled
   * pipelines and the live device are not destroyed. Its controller must have
   * the same lifetime: replacing only this singleton leaves the retained draw
   * loop reading an old clock while refreshed transport controls write a new
   * one, making Play and Step appear inert until a full page reload.
   */
  __fluidLabSimulationController?: SimulationController;
};

const simulationWindow = typeof window === "undefined"
  ? undefined
  : window as SimulationControllerWindow;
const retainedSimulation = simulationWindow?.__fluidLabSimulationController;
if (retainedSimulation) {
  // Pick up edited methods while preserving the live clock, bodies, and GPU
  // completion state owned by the retained WebGPU session.
  Object.setPrototypeOf(retainedSimulation, SimulationController.prototype);
  retainedSimulation.adoptRetainedRuntime();
}
export const simulation = retainedSimulation ?? new SimulationController();
if (simulationWindow) simulationWindow.__fluidLabSimulationController = simulation;
