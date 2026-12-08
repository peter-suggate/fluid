import { workshopMaterials, type WorkshopMaterial } from "./workshop-materials";
import { validateSolidBoxCuts, type SolidBoxCut } from './solid-cuts';
import { validateSampledBodySpec } from './sampled-body';
import { SCENE_SHAPES_BY_CODE } from "./scene-shape";
import { sceneRenderProfileErrors, type SceneRenderProfile } from "./scene-render-profile";
import sharedDefaultScene from "./default-scene.json";
import type { InitialLiquidHeightField } from "./initial-height-field";
import { liquidExtrusionBounds, liquidExtrusionRefusal, type LiquidExtrusion } from "./liquid-extrusion";
import { validateRefinementRegions } from "./refinement-regions";
import { validateTerrain, type TerrainDescription } from "./terrain";
import { validateProceduralSolid, type ProceduralSolidBoundary } from "./procedural-solid";
import type { SolidWorldVoxelPatch } from "./solid-world";
import { sweptFlumeSurfaceErrors, type SweptFlumeSurface } from "./swept-flume-surface";
import { validateSolidPatch } from "./solid-patch/compose";
import type { EnvironmentId } from "./environments";
import { validateSceneryGraph, type SceneryGraph } from "./scenery-graph";
import { validateBackdrop, type BackdropDescription } from "./backdrop";
import type { DisplayGradeAuthoring, WaterOpticsAuthoring } from "./webgpu-lighting";
import { WATER_ROUGHNESS_MIN } from "./webgpu-lighting";
import type { InteractionDocument } from "../interaction/contracts";
import { interactionCatalog } from "../interaction/installed";
import type { ClothDocument } from "../cloth/types";
import { validateClothDocument } from "../cloth/topology";

export type { BackdropDescription } from "./backdrop";

export type RunState = "paused" | "running";

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface Quaternion {
  w: number;
  x: number;
  y: number;
  z: number;
}

/**
 * The rigid primitives a body can be.
 *
 * Declared here because it is a document field, but everything *about* a shape
 * — what is inside it, how far it reaches, what it displaces, what it weighs,
 * and the WGSL every solver tests it with — lives once in
 * `SCENE_SHAPE_TABLE` (lib/core/scene-shape.ts). Adding a member here without
 * adding it there does not type-check.
 *
 * `cup` is the first hollow one: an open-top vessel that carries water rather
 * than only displacing it.
 */
export type RigidShape = "sphere" | "box" | "capsule" | "cylinder" | "cup" | "rounded-plate" | "sampled-volume";

/** Simulation-time orbit with smooth acceleration, a steady run and a stop. */
export interface PrescribedOrbitMotion {
  kind: "orbit";
  center_m: Vec3;
  radius_m: number;
  phase_rad: number;
  angularSpeed_rad_s: number;
  startTime_s: number;
  rampUp_s: number;
  steady_s: number;
  rampDown_s: number;
  /** Rotate about world Y with the orbit, relative to the authored orientation. */
  rotateWithOrbit?: boolean;
}

export interface RigidBodyDescription {
  id: string;
  name: string;
  shape: RigidShape;
  dimensions_m: Vec3;
  density_kg_m3: number;
  position_m: Vec3;
  orientation: Quaternion;
  linearVelocity_m_s: Vec3;
  angularVelocity_rad_s: Vec3;
  restitution: number;
  friction: number;
  motion?: "dynamic" | "static";
  /** A plugin supplies each accepted pose; never bake this body as fixed scenery. */
  kinematic?: boolean;
  /** Reusable simulated shot. Its authored position is the muzzle in world metres. */
  launcher?: { start_s: number; period_s: number; velocity_m_s: Vec3; cutRadius_m: number };
  /** Exact body-local cuts: boxes (static or free, e.g. a hull and its hold),
   * static rounded plates, and static spheres in dry scenes. A cut box's mass
   * properties exclude its cuts (cut-mass.ts). */
  cuts?: readonly SolidBoxCut[];
  /** The geometry of a `sampled-volume` body (lib/core/sampled-body.ts): an FVX asset in the body frame, its shell,
   * ballast and left-out materials. Its loaded geometry is the authority for mass, contact, the fluid boundary, the
   * raster and picking; `dimensions_m` is unused. Required by, and only by, that shape. */
  sampledVolume?: import('./sampled-body').SampledBodySpec;
  /** Motor-driven static body; the fluid receives its moving boundary velocity. */
  prescribedMotion?: PrescribedOrbitMotion;
  /** Absolute-time rigid pose track. localOffset_m attaches pieces to one moving pivot. */
  poseTrack?: RigidPoseTrack;
  /** Invisible collision geometry: retained by physics, omitted from all shaded views. */
  renderHidden?: boolean;
  /** Closed fluid domain: the box interior is fluid space, its exterior solid.
   * Only an externally integrated enclosure may own this boundary. */
  fluidBoundary?: "interior";
  /** Counterbalanced bearing about world Z. The spring and end stops oppose
   * the fluid pressure torque about the pivot. The authored pose is its rest pose. */
  springHingeZ?: { pivot_m: Vec3; stiffness_Nm_rad: number; damping_Nms_rad: number; limits_rad: [number, number]; neutral_rad?: number };
  finish?: WorkshopMaterial;
  /** Presentation skin; physics and fluid displacement still use shape. */
  appearance?: "bub" | "paddleboat-red" | "paddleboat-teal" | "paddleboat-wheel" | "seaweed" | "rubber-duck" | "rock-duck";
  /** Massless motor fixture on a free parent. Parent mass/inertia includes the
   * assembly; fluid traction on the fixture is returned to that parent. */
  motorAttachment?: RigidMotorAttachment;
  /** Normalized drive command for this body's attached motors, in [-1, 1].
   * Omitted means full drive; zero stops the motors without constraining the
   * free parent; negative turns them backwards. */
  motorStrength?: number;
  /** Independent named drives; missing channels inherit motorStrength. */
  motorStrengths?: Record<string, number>;
}

export interface RigidMotorAttachment {
  parentId: string;
  /** Optional independent drive on the parent (for example left/right). */
  channel?: string;
  pivot_m: Vec3;
  offset_m: Vec3;
  axis: Vec3;
  orientation: Quaternion;
  phase_rad: number;
  angularSpeed_rad_s: number;
  startTime_s: number;
  rampUp_s: number;
}

export interface RigidPoseTrack {
  localOffset_m?: Vec3;
  keyframes: { time_s: number; position_m: Vec3; orientation: Quaternion }[];
}

/** A motor resists forces like a static body, but its geometry moves each frame. */
export function rigidBodyHasFixedPose(body: Partial<RigidBodyDescription>): boolean {
  return body.motion === "static" && !body.prescribedMotion && !body.poseTrack && !body.motorAttachment && !body.kinematic;
}

export function rigidBodyHasVisibleFixedPose(body: RigidBodyDescription): boolean {
  return !body.renderHidden && rigidBodyHasFixedPose(body);
}

export interface SceneDescription {
  schemaVersion: "2.0.0";
  /** Triangle cloth sheets, stepped on the GPU by the cloth system (lib/cloth). */
  cloth?: readonly ClothDocument[];
  /** Optional versioned interactive content; omitted legacy scenes retain their behavior. */
  interaction?: InteractionDocument;
  sceneId: string;
  /** Optional subsystem declarations. Omission preserves all legacy systems. */
  systems?: {
    /** False builds the authored render world without fluid transport/authority. */
    fluid?: boolean;
  };
  /** Visible environment is part of the unified scene representation, not merely a backdrop. */
  environment?: EnvironmentId;
  /** Surface style: continuous dual-grid raster meshes, tangent reconstruction when traced. Omitted defaults to voxel-flat. */
  surfaceStyle?: "smooth" | "voxel-flat";
  /** Renderer defaults travel with saved scenes and worker publications; no solver effect. */
  renderProfile?: SceneRenderProfile;
  /**
   * Presentation only: vessel walls of `solidVoxels` that stand between this
   * eye and the cavity they hold are left out of the drawn solids, so the
   * liquid inside shows. The solver keeps every voxel. See `vesselCutawayPatches`.
   */
  cutaway?: { eye_m: Vec3 };
  /**
   * Presentation only: the continuous solid `solidVoxels` were rasterized
   * from. The drawn surface is fitted from it wherever those voxels still
   * stand, in place of the staircase they became. The solver keeps every voxel.
   */
  solidSurface?: { kind: "bath" } | SweptFlumeSurface;
  /** Optional image-free lighting grade consumed by the SVO renderer. */
  lighting?: {
    /** Raster + AO only: contrast exponent for existing AO visibility. Default 1; no extra samples. */
    rasterAoContrast?: number;
    /** Scene-linear directional key. Omitted fields retain the environment defaults. */
    directional?: {
      direction?: readonly [number, number, number];
      colorLinear?: readonly [number, number, number];
      intensity?: number;
    };
    /** Multipliers for the diffuse and prefiltered-specular environment terms. */
    environment?: {
      /** Optional distant cloud layer shared by visible and reflected sky; 0 disables it. */
      cloudCoverage?: number;
      skyCapture?: "kloofendal";
      /** Distance over which atmospheric transmittance falls to 1/e. */
      aerialPerspective_m?: number;
      diffuseScale?: number;
      specularScale?: number;
      /** Optional scene-owned image-free backdrop/fill palette. */
      lowerRadianceLinear?: readonly [number, number, number];
      upperRadianceLinear?: readonly [number, number, number];
      accentRadianceLinear?: readonly [number, number, number];
    };
    /**
     * How the finished radiance becomes pixels: an exposure and a named tone
     * curve.
     *
     * Separate from `directional` on purpose. Everything above this line is a
     * fact about the set — where the sun is, how bright it is — and everything
     * in here is a fact about the camera that photographs it. Conflating them
     * is what makes a scene raise its key light to fight a transfer function,
     * which changes the shadows as a side effect of wanting a brighter wall.
     * Omitted is `DISPLAY_GRADE_NEUTRAL`; see `lib/webgpu-lighting.ts`.
     */
    grade?: DisplayGradeAuthoring;
  };
  randomSeed: number;
  duration_s: number;
  container: {
    width_m: number;
    height_m: number;
    depth_m: number;
    fillFraction: number;
    top: "open" | "closed";
    fluidWallMode: "free-slip" | "no-slip";
    /** Use the depth faces as 2D symmetry planes instead of physical walls. */
    depthBoundary?: "closed" | "symmetry";
    /**
     * Shape of the physical boundary. Omitted preserves the rectangular tank.
     * A spherical boundary is the largest sphere contained by the three
     * extents and is always closed; its exterior is solid.
     */
    shape?: "box" | "sphere";
    /**
     * How the physical domain boundary is presented in the set.
     *
     * The container is two things at once: the solver's boundary, and — in
     * every environment except the garden — a tank you can see. Absent means
     * `outline`: a depth-aware wireframe of the canonical finite voxel shell.
     * There is no transparent presentation; `none` hides the vessel.
     */
    vessel?: "outline" | "none";
    /**
     * Whether the container has walls. Omitted: it does (its sides are the
     * solver's walls, and its floor and a closed top are too). `none`: the
     * container is only where the liquid starts, on open ground. The ground is
     * the plane y = 0, solid below; everywhere above it, beside the container
     * as over it, is air, so liquid leaves the container on every side and the
     * fluid solver claims pages wherever it goes. An open world has an open top,
     * a box shape and closed depth faces. Its liquid is its
     * `initialLiquidVolumes` alone, anywhere against the container: the solver
     * builds its start of run over the liquid's bounds and a margin
     * (`sceneFluidBox`), not over the container. Its ground may be raised by
     * analytic terrain (`baseHeight_m` and `features`, which run on past the
     * container); it takes no sculpted or generated terrain, no voxels, no
     * procedural boundary or solid surface, no sources and no refinement
     * regions.
     */
    walls?: "none";
    /** No implicit floor or walls: this box allocates the initial free-space window. */
    boundary?: "free-space";
  };
  /** Authoritative uniform lattice shared by scene geometry, SVO rendering, and fluid when enabled. */
  voxelDomain: {
    /** Requested finest physical spacing; integer container dimensions are rounded from this value. */
    finestCellSize_m: number;
    /** Payload edge length of each sparse octree terminal brick. */
    brickSize_cells: 4 | 8;
    /**
     * The finest voxel the *set* will be drawn at, when that is not
     * `finestCellSize_m`. Absent means the two are the same.
     *
     * These are two lattices, and conflating them is what makes authored detail
     * stop following the picture. `finestCellSize_m` is the octree's own — the
     * one the solver runs on and the one every world bound is measured in. But a
     * scene the solver does not own may spend extra octree levels below it
     * (`SvoRenderTuning.environmentRefinementDepth`, resolved in
     * `webgpu-octree-sparse-bricks.ts` as `renderCellSize = cellSize / 2^depth`),
     * so the voxel a floret or a bank is actually rasterised into can be four or
     * eight times smaller than the field above.
     *
     * A generator needs the *smaller* number, because every legibility floor it
     * carries is a count of voxels across a feature — see
     * `bonsaiCanopyLadder` — and a heightfield needs it because the voxeliser
     * takes one sample per finest column (`terrainColumnHeightsForLattice`).
     * Neither can read a render tuning, and neither should: this is the one
     * place the two lattices meet, and it travels with the document across the
     * structured-clone boundary into the render worker.
     *
     * Validated rather than defaulted, on the same argument as
     * `container.vessel` above: writing it into every document that round-trips
     * through `parseScene` would make the optional form change what an authored
     * scene says.
     */
    detailCellSize_m?: number;
    /**
     * Zero-rung cell retained while a dry environment is authored coarser.
     *
     * At negative refinement depths `finestCellSize_m` is the enlarged, actual
     * octree cell. This optional origin makes that signed rung reversible and
     * survives scene links; it is absent at zero and finer depths.
     */
    environmentRefinementBaseCellSize_m?: number;
    /** Optional minimum address-space bounds. Authored proxies may extend the sparse domain beyond them. */
    bounds_m?: {
      min: Vec3;
      max: Vec3;
    };
  };
  /** Optional ground heightfield inside the container; absent means a flat floor at y = 0. */
  terrain?: TerrainDescription;
  /** Static solids authored directly on the same signed voxel lattice as the tank shell. */
  /** Authoritative static solids in signed finest-voxel coordinates. */
  solidVoxels: SolidWorldVoxelPatch[];
  /** Continuous boundary sampled by the same producer as the generated voxel prefix. */
  solidBoundary?: ProceduralSolidBoundary;
  /**
   * Everything visible that is not water, terrain or a rigid body, as a
   * declarative graph the document owns outright. An environment preset seeds
   * it when the scene is created and is never consulted again; editing scenery
   * is an ordinary edit to these nodes. See lib/scenery-graph.ts.
   */
  scenery?: SceneryGraph;
  /**
   * Rolling hills and sparse vegetation *around* the set, drawn by a second,
   * distance-LOD octree. Beside `scenery` and deliberately not in it: no
   * solver, solid-world bake, collider scan, solver key or URL state
   * enumerates this field, and the fluid never enters it. See
   * lib/core/backdrop.ts and docs/backdrop-svo-plan.md.
   */
  backdrop?: BackdropDescription;
  fluid: {
    density_kg_m3: number;
    dynamicViscosity_Pa_s: number;
    surfaceTension_N_m: number;
    gravity_m_s2: Vec3;
    /** Feature-owned toggle memory; serialized with the scene for undo, reset and pane isolation. */
    rememberedGravity_m_s2?: Vec3;
    /** Uniform starting velocity of all initial liquid (NB-FLIP: uniformInitialLiquidVelocity). Omitted means rest. */
    initialVelocity_m_s?: Vec3;
    initialCondition: "dam-break" | "tank-fill";
    /** Optional curved tank-fill surface, rasterized once into initial cell volumes. */
    initialHeightField?: InitialLiquidHeightField;
    /** Optional absolute size of the dam reservoir. */
    initialDamBreakDimensions_m?: Vec3;
    /**
     * Offset of the reservoir's minimum corner from the container's minimum
     * corner, in metres. Omitted (the legacy shape) anchors the reservoir in
     * the (-x, 0, -z) corner, which is what the GPU's closed-form t=0 phi
     * assumes; an authored offset therefore takes the host-rasterized seed
     * path instead of the analytic bootstrap. Only the box moves — this is what
     * lets the water body be dragged off the corner and reshaped.
     */
    initialDamBreakOrigin_m?: Vec3;
    /**
     * Optional world-space seeds for exact solver bricks. Each seed fills the
     * one brick containing it; multiple seeds create disconnected initial
     * bodies without allocating the space between them.
     */
    initialBrickSeeds_m?: Vec3[];
    /**
     * When true, seeded bricks are added on top of the ordinary initial
     * condition (tank fill or dam break) instead of replacing it. The ocean
     * scene uses this to raise a slab of water above a settled pool.
     */
    initialBrickSeedsAdditive?: boolean;
    /**
     * Analytic liquid volumes present at t = 0.
     *
     * Volumes are unioned with the ordinary tank-fill/dam-break condition and
     * with painted bricks. Boxes, spheres and hemispheres share one vocabulary
     * so scene authors do not need a solver-specific seeding field per shape.
     */
    initialLiquidVolumes?: InitialLiquidVolume[];
    /**
     * Liquid added to the running solve at fixed times, at rest.
     *
     * Unlike `initialLiquidVolumes` these are not part of the t = 0 state: each
     * is added by the solver step that ends at its `time_s`, which is how a
     * figure whose bodies appear one after another is authored.
     */
    scheduledDrops?: ScheduledLiquidDrop[];
    inflow?: FluidInflow;
    /**
     * What the liquid looks like, as opposed to how it moves.
     *
     * Absorption and scatter are rates per metre, so the same coefficients
     * describe entirely different-looking water at tank depth and at pond
     * depth. Omitted, the renderer uses the frozen clean-water table in
     * `lib/webgpu-lighting.ts` and nothing about an existing document changes;
     * present, it is threaded to the composite as a uniform rather than
     * inlined into WGSL, which is what makes it authorable at all.
     */
    optics?: WaterOpticsAuthoring;
    /**
     * Authored boxes that bound the pressure-octree cell sizes inside them.
     * See `lib/core/refinement-regions.ts`.
     *
     * Octree methods carry the regions through the projection params buffer as
     * a live uniform edit. Sparse CM12 includes their spatial envelope in its
     * construction identity because an immutable resident macro leaf cannot be
     * split around a newly drawn box.
     */
    refinementRegions?: FluidRefinementRegion[];
    /**
     * Uniform: the page pool at scene build (lattice pages of 32 cells an
     * axis). blocks: storage blocks, two of them holding no page (default:
     * one per page of the box and those two). memory_MiB: instead of blocks,
     * the budget the pool is sized from (UNIFORM_PAGE_BLOCK_MiB a block);
     * liquid that needs a page past it is the pool's exhausted fatal, never a
     * reallocation. permute: a number that fixes a
     * shuffle of the pages' blocks. air: pages of the box seeded as air, with
     * no storage, by page coordinate.
     */
    pagePool?: { blocks?: number; memory_MiB?: number; /** Super-block slots of the page directory (128³ cells each); default 1.5 x a closed box's footprint, two a block with an open top. */ superBlocks?: number; permute?: number; air?: [number, number, number][]; /** Oracle-only initial window placement, off by default. */ probeBoxPage?: [number,number,number] };
    /**
     * Uniform NB-FLIP: storage capacity by tier, separate from the page pool.
     * bricks: the h capacity in 8³-cell bricks (8 h tiles each). Set, it sizes
     * every particle buffer: bricks·512 h cells × particlesPerFineCell
     * (default 4), plus the spill reserve. Unset, particles keep the pool's
     * sizing. A source or the initial band that needs more is fatal, naming
     * these; optional reseeding at capacity is deferred. The persistent fine
     * brick store (uniformFineBrickCapacity) reads bricks the same way.
     * fineBlocks: compacted h stores (opt-in) holding this many blocks
     * (uniformFineSlotCapacity), or "auto" for 1.25 × the pages the t=0
     * band's detail rings touch, plus the sources' pages (uniformFineSlotRule). Unset, every block keeps its h storage (the stores
     * the size of the block grid), unless start is "4h" or "census".
     * start: Dynamic detail's t=0 layout. "h": every stored tile
     * at h, frame 1's census coarsening it. "4h": every tile at 4h but Fine
     * regions, the census refining it; the h capacity is
     * then held at bricks (default: the start's bricks × 1.5, floor 256)
     * from construction, particles with it, and fineBlocks defaults to "auto".
     * "census": a 4h background with h where frame 1's census holds it on
     * the initial liquid (its band, solid contact and bodies, with their
     * closure: uniformCensusSeedTiles), under the capacities of "4h".
     * Unset: "census" under Dynamic detail, "h" under any other policy
     * (uniformTierStart).
     */
    tiers?: { bricks?: number; particlesPerFineCell?: number; fineBlocks?: number | "auto"; start?: "h" | "4h" | "census" };
    /**
     * NB-FLIP's brick engine (engine "brick"): the slot pools, from the scene's
     * measured peaks with a margin (docs/plans/nbflip-port/brick-abi.md §9,
     * progress-lane-e.md M0(b)). f: h bricks (8^3 cells), c: 4h pages (32^3
     * cells), b: BULK16 page records, k: cut bricks, particles: a bank's
     * records. Required for engine "brick". A pool that runs out is the
     * engine's latched FAIL_POOL, never a reallocation.
     */
    brickPools?: { f: number; c: number; b: number; k: number; particles: number; /** setTransfer's listed tiles (default 2 f). */ t?: number;
      /** The water mesh's vertices (its measured peak with headroom; default the renderer's grid rule, surfaceVertexCapacity). */ mesh?: number;
      /** The presentation's h blocks (2 KiB each: its surface bricks, the measured peak with headroom; default brickPresentBlocks' rule). */ present?: number };
    /**
     * The brick engine's per-scene tier settings (engine "brick" only; the
     * uniform engine reads its method values). particleBandDepth: how deep
     * below the surface, in cells, the h tiles keep particles (records deeper
     * retire to the grid, and seeding stops there); 3 when absent.
     * openTopHeadroom: under an open top, the air the brick lattice keeps
     * above the container, in cells (whole 32-cell pages; one page when
     * absent). Liquid that reaches its top brick layer latches FAIL.REACH, so
     * a scene whose splash rises past one page authors it from its long run.
     * openWorldMargin: an open world's (container.walls "none") air beside
     * its box on x and z, in 32-cell pages a side (BRICK_OPEN_WORLD_MARGIN
     * when absent). Liquid that reaches the margin's outer brick layer
     * latches FAIL.REACH: a scene whose liquid spreads farther authors it.
     * census: the tier census (brick-census.wgsl.ts BrickTierCensus), "default"
     * when absent. "splash" keeps h only where the surface is thin or tightly
     * curved (faster, a smoother 4h surface elsewhere); "splashFast" also keeps
     * the particle-held fast tiles h (today's look through the impact, then
     * splash's once the water slows).
     */
    brickTiers?: { particleBandDepth?: number; openTopHeadroom?: number; openWorldMargin?: number; census?: "default" | "splash" | "splashFast" };
    /**
     * Brick engine: automatic detail (brick-detail-regions.ts). A nested detail engine at h / factor runs on the
     * parent's 4h tiles whose surface deforms fastest (a splash's crown, a sheet breaking up), chosen every step,
     * at most `budget` tiles (default 128) plus the authored detail regions'. Absent: none.
     */
    automaticDetail?: { factor: 2 | 4; budget?: number };
    /**
     * Brick engine: the particle skin (brick-detail-skin.ts). Where the level set draws nothing for liquid the
     * particles hold (a stream or sheet thinner than a cell), the surface is drawn from the particles at h / 4, on at
     * most `budget` 4h tiles (default 128). Presentation only: the simulation is the parent's. Absent: none.
     */
    particleSkin?: { budget?: number };
    /** Sparse CM12: time-keyed region edits on the running simulation, without reseeding. */
    refinementKeyframes?: { time_s: number; regions: FluidRefinementRegion[] }[];
  };
  nominalResolution: {
    length_m: number;
  };
  numerics: {
    fixedDt_s: number;
    maxDt_s: number;
    pressureRelativeTolerance: number;
    pressureMaxIterations: number;
  };
  rigidBodies: RigidBodyDescription[];
}

/** An authored box carrying lower and upper fluid cell-size bounds. */
export interface FluidRefinementRegion {
  id: string;
  min_m: Vec3;
  max_m: Vec3;
  rule: "minimum-cell-size";
  /** Smallest pressure-cell edge allowed inside, in finest cells. Power of two. */
  minimumCellSize_cells: number;
  /** Optional largest pressure-cell edge allowed inside, in finest cells.
   * Power of two. Omitted leaves coarsening entirely evidence-driven. */
  maximumCellSize_cells?: number;
}

/** A world-space analytic liquid volume present at t = 0. */
export type InitialLiquidVolume = InitialLiquidBox | InitialLiquidSphere | InitialLiquidHemisphere | InitialLiquidCylinder | InitialLiquidTorus;

/** A horizontal ring, with its symmetry axis along world Y. */
export interface InitialLiquidTorus {
  shape: "torus";
  center_m: Vec3;
  /** Radius from the centre to the tube centreline. */
  radius_m: number;
  /** Tube radius; smaller than radius_m so the hole remains open. */
  tubeRadius_m: number;
}

export interface InitialLiquidBox {
  shape: "box";
  min_m: Vec3;
  max_m: Vec3;
}

export interface InitialLiquidSphere {
  shape: "sphere";
  center_m: Vec3;
  radius_m: number;
}

export interface InitialLiquidHemisphere {
  shape: "hemisphere";
  center_m: Vec3;
  radius_m: number;
  /**
   * Outward normal of the flat face. The retained liquid satisfies
   * `dot(point - center, outwardNormal) <= 0`.
   */
  outwardNormal: Vec3;
}

/** A finite cylinder aligned with the world z axis. */
export interface InitialLiquidCylinder {
  shape: "cylinder";
  center_m: Vec3;
  radius_m: number;
  halfHeight_m: number;
}

/** A body of liquid that appears, at rest, when the simulation clock reaches `time_s`. */
export interface ScheduledLiquidDrop {
  /** Strictly positive: liquid present at t = 0 belongs in `initialLiquidVolumes`. */
  time_s: number;
  volume: InitialLiquidSphere | LiquidExtrusion;
}

export interface FluidInflow {
  center_m: Vec3;
  radius_m: number;
  length_m: number;
  velocity_m_s: Vec3;
  start_s: number;
  end_s: number;
  ramp_s: number;
  /**
   * The tap. False shuts the nozzle off without forgetting where it is aimed or
   * when it is scheduled; absent means on. Only the injected strength reads it —
   * the allocation budget still sizes for the whole schedule, so flipping the
   * tap mid-run is a live edit rather than a restart.
   */
  enabled?: boolean;
}

export interface CameraState {
  azimuth_rad: number;
  elevation_rad: number;
  /** Rotation of image up toward image right, in radians. Omitted is zero. */
  roll_rad?: number;
  distance_m: number;
  target_m: Vec3;
  /**
   * The lens, as `tan(verticalFieldOfView / 2)` rather than an angle.
   *
   * A tangent and not an angle because that is the form every consumer needs:
   * the shaders multiply it by an NDC coordinate, the host inverses divide by
   * it, and a stored radian would be converted at each of ~20 sites with a
   * chance of one of them drifting. `lib/webgpu-camera.ts` holds the same
   * reasoning for the shared constant.
   *
   * Omitted means `CAMERA_TAN_HALF_FOV` (0.72, a 16.7 mm equivalent), which is
   * what this renderer has always drawn and what every golden frame in the repo
   * was captured at. Resolve it with `cameraTanHalfFov` rather than reading the
   * field, so an out-of-range value clamps instead of taking the frame down.
   */
  tanHalfFov?: number;
}

export interface MetricSample {
  t: number;
  frame_ms: number;
  volume_drift_pct: number;
  constraint_error: number;
  kinetic_energy_J: number;
}

export const BUILD_ID = "web-tall-cell-ab-1.3.0";
export const DEFAULT_GPU_CPU_TIMESTEP_RATIO = 4;

/**
 * The lattice, for everything. One number, not one per scene.
 *
 * Scenes used to name their own spacing — 50 mm here, 25 mm there, a droplet
 * constant somewhere else — so making the product finer meant finding and
 * agreeing every one of them, and a scene that was missed simply stayed coarse
 * without saying so. This is the single knob: change it here and every scene
 * that has no *physical* reason to differ follows.
 *
 * 6.25 mm because that is where the hero garden's set becomes legible — at
 * 25 mm the stepping discs merge into one mass, the coping's bullnose reads as
 * a tube and the bonsai's crown is a disc; at 6.25 mm each resolves.
 *
 * It is the *render* lattice. A solved scene may not be able to carry it — the
 * hero garden's fluid path overruns a one-workgroup-per-interface-leaf dispatch
 * below 7.5 mm — so a factory building for the solver clamps it upward and says
 * so. That clamp belongs to the system with the constraint, not to the scene.
 */
export const DEFAULT_FINEST_CELL_SIZE_M = 0.00625;

// JSON imports widen tuple literals to number[][]; runtime validation below
// still checks the wall-run ABI before a document is accepted.
export const defaultScene: SceneDescription = sharedDefaultScene as unknown as SceneDescription;

export const defaultCamera: CameraState = {
  azimuth_rad: 0.72,
  elevation_rad: 0.42,
  distance_m: 1.9,
  target_m: { x: 0, y: 0.38, z: 0 }
};

export function cloneScene(scene: SceneDescription): SceneDescription {
  return JSON.parse(JSON.stringify(scene)) as SceneDescription;
}

/**
 * The renderer-wide SVO surface policy.
 *
 * Smooth surfaces are the default, including documents authored before
 * `surfaceStyle` existed. `smooth` reconstructs a continuous raster mesh
 * or a traced tangent surface from the cell's coverage and baked normal.
 */
export function sceneUsesFlatVoxelNormals(
  scene: Pick<SceneDescription, "surfaceStyle">,
): boolean {
  return scene.surfaceStyle === "voxel-flat";
}

export function canonicalScene(scene: SceneDescription): string {
  const stable = (value: unknown): unknown => {
    if (Array.isArray(value)) return value.map(stable);
    if (value && typeof value === "object") {
      return Object.fromEntries(Object.entries(value).sort(([a], [b]) => a.localeCompare(b)).map(([key, child]) => [key, stable(child)]));
    }
    return value;
  };
  return JSON.stringify(stable(scene));
}

// Scene documents are immutable at the application boundary: every editor and
// store mutation replaces the document. Keep the hot render loop keyed by that
// mutation surface instead of recursively sorting and cloning the same document
// every frame. The WeakMap deliberately stays out of serialization; callers
// that do not enter through `markSceneRevision` retain the canonical-string
// fallback in the renderer.
const sceneRevisionByDocument = new WeakMap<SceneDescription, number>();
let nextSceneDocumentRevision = 1;

/** Stamp a newly published immutable scene document and return it unchanged. */
export function markSceneRevision(scene: SceneDescription): SceneDescription {
  if (!sceneRevisionByDocument.has(scene)) {
    sceneRevisionByDocument.set(scene, nextSceneDocumentRevision);
    nextSceneDocumentRevision = nextSceneDocumentRevision >= Number.MAX_SAFE_INTEGER
      ? 1 : nextSceneDocumentRevision + 1;
  }
  return scene;
}

/** Monotonic application revision, or undefined for an external/unversioned document. */
export function sceneRevision(scene: SceneDescription): number | undefined {
  return sceneRevisionByDocument.get(scene);
}

export function serializeScene(scene: SceneDescription): string {
  return JSON.stringify(scene, null, 2) + "\n";
}

export function parseScene(input: string): SceneDescription {
  const parsed = JSON.parse(input) as SceneDescription;
  parsed.rigidBodies ??= [];
  parsed.container.fluidWallMode ??= "no-slip";
  parsed.fluid.initialCondition ??= "dam-break";
  parsed.fluid.surfaceTension_N_m ??= 0.072;
  // Early pool-party saves included the preset's automatic playback downscale.
  // Migrate only that exact default so authored custom resolutions survive.
  const profile = parsed.renderProfile;
  if (parsed.sceneId === "backyard-pool-party" && profile?.resolutionScale === .6
    && profile.stillResolutionScale === 1 && profile.playbackPixelBudget === 688 * 387) {
    const { stillResolutionScale, playbackPixelBudget, ...settings } = profile;
    parsed.renderProfile = { ...settings, resolutionScale: 1 };
  }
  if (parsed.interaction) parsed.interaction = interactionCatalog.inspectDocument(parsed.interaction).document;
  const errors = validateScene(parsed);
  if (errors.length > 0) throw new Error(errors.join("; "));
  return parsed;
}

export function validateScene(scene: SceneDescription): string[] {
  const errors: string[] = [];
  if (scene.cloth !== undefined) {
    if (!Array.isArray(scene.cloth)) errors.push("Scene cloth must be an array");
    else {
      const ids = new Set<string>();
      for (const document of scene.cloth) {
        try { errors.push(...validateClothDocument(document)); }
        catch (error) { errors.push(`Cloth document: ${error instanceof Error ? error.message : String(error)}`); }
        if (ids.has(document?.id)) errors.push(`Duplicate cloth document ${document.id}`);
        ids.add(document?.id);
      }
    }
  }
  if (scene.renderProfile !== undefined) errors.push(...sceneRenderProfileErrors(scene.renderProfile));
  if (scene.interaction !== undefined) {
    try { interactionCatalog.inspectDocument(scene.interaction); }
    catch (error) { errors.push(`Interactive scene: ${error instanceof Error ? error.message : String(error)}`); }
  }
  if (scene.surfaceStyle !== undefined && scene.surfaceStyle !== "smooth" && scene.surfaceStyle !== "voxel-flat") {
    errors.push(`Unknown scene surface style ${String(scene.surfaceStyle)}`);
  }
  if (scene.cutaway !== undefined && !(["x", "y", "z"] as const).every(axis => Number.isFinite(scene.cutaway?.eye_m?.[axis]))) {
    errors.push("Scene cutaway needs a finite eye position");
  }
  if (scene.schemaVersion !== "2.0.0") errors.push("Unsupported schema version");
  if (!scene.sceneId?.trim()) errors.push("Scene ID is required");
  if (scene.systems?.fluid !== undefined && typeof scene.systems.fluid !== "boolean") errors.push("Scene fluid-system flag must be boolean");
  const lighting = scene.lighting;
  if (lighting?.directional?.direction) {
    const direction = lighting.directional.direction;
    if (direction.length !== 3 || !direction.every(Number.isFinite) || Math.hypot(...direction) <= 1e-12) errors.push("Scene directional-light direction must be finite and non-zero");
  }
  if (lighting?.directional?.colorLinear) {
    const color = lighting.directional.colorLinear;
    if (color.length !== 3 || !color.every((value) => Number.isFinite(value) && value >= 0)) errors.push("Scene directional-light color must contain three non-negative finite channels");
  }
  if (lighting?.directional?.intensity !== undefined && (!Number.isFinite(lighting.directional.intensity) || lighting.directional.intensity < 0)) errors.push("Scene directional-light intensity must be non-negative and finite");
  if (lighting?.rasterAoContrast !== undefined && (!Number.isFinite(lighting.rasterAoContrast) || lighting.rasterAoContrast < 1 || lighting.rasterAoContrast > 4)) errors.push("Scene raster AO contrast must be between 1 and 4");
  if (lighting?.grade?.exposure !== undefined && (!Number.isFinite(lighting.grade.exposure) || lighting.grade.exposure <= 0)) errors.push("Scene grade exposure must be positive and finite");
  if (lighting?.grade?.toneCurve !== undefined && lighting.grade.toneCurve !== "reinhard" && lighting.grade.toneCurve !== "aces" && lighting.grade.toneCurve !== "agx") errors.push("Scene grade tone curve must be reinhard, aces or agx");
  if (lighting?.grade?.whiteBalance !== undefined) {
    const balance = lighting.grade.whiteBalance;
    if (balance.length !== 3 || !balance.every((value) => Number.isFinite(value) && value > 0)) errors.push("Scene grade white balance must contain three positive finite channel gains");
  }
  const capture = lighting?.environment?.skyCapture;
  if (capture !== undefined && capture !== "kloofendal") errors.push("Unknown sky capture");
  const aerialDistance = lighting?.environment?.aerialPerspective_m;
  if (aerialDistance !== undefined && (!(aerialDistance > 0) || !Number.isFinite(aerialDistance))) errors.push("Aerial perspective distance must be positive and finite");
  const cloudCoverage = lighting?.environment?.cloudCoverage;
  if (cloudCoverage !== undefined && (!Number.isFinite(cloudCoverage) || cloudCoverage < 0 || cloudCoverage > 1)) errors.push("Scene environment cloud coverage must be between zero and one");
  for (const [value, label] of [[lighting?.environment?.diffuseScale, "diffuse"], [lighting?.environment?.specularScale, "specular"]] as const) {
    if (value !== undefined && (!Number.isFinite(value) || value < 0)) errors.push(`Scene environment ${label} scale must be non-negative and finite`);
  }
  for (const [color, label] of [
    [lighting?.environment?.lowerRadianceLinear, "lower"],
    [lighting?.environment?.upperRadianceLinear, "upper"],
    [lighting?.environment?.accentRadianceLinear, "accent"],
  ] as const) {
    if (color !== undefined && (color.length !== 3
      || !color.every((value) => Number.isFinite(value) && value >= 0))) {
      errors.push(`Scene environment ${label} radiance must contain three non-negative finite channels`);
    }
  }
  if (!Number.isInteger(scene.randomSeed) || scene.randomSeed < 0) errors.push("Random seed must be a non-negative integer");
  if (!(scene.duration_s > 0)) errors.push("Duration must be positive");
  const c = scene.container;
  if (!c || !(c.width_m > 0) || !(c.height_m > 0) || !(c.depth_m > 0)) errors.push("Container dimensions must be positive");
  // Validated rather than defaulted: a default would write the field into every
  // document that round-trips through `parseScene`, and the whole point of the
  // optional form is that an authored scene is unchanged by its existence.
  if (c?.vessel !== undefined && c.vessel !== "outline" && c.vessel !== "none") {
    errors.push("Container vessel must be 'outline' or 'none'");
  }
  if (c?.shape !== undefined && c.shape !== "box" && c.shape !== "sphere") errors.push("Container shape must be 'box' or 'sphere'");
  if (scene.solidSurface?.kind === "swept-flume") errors.push(...sweptFlumeSurfaceErrors(scene.solidSurface));
  else if (scene.solidSurface !== undefined && scene.solidSurface.kind !== "bath") errors.push("Unknown solid surface kind");
  if (c?.shape === "sphere" && c.top !== "closed") errors.push("A spherical container must be closed");
  if (c?.boundary !== undefined) {
    if (c.boundary !== "free-space") errors.push("Unsupported container boundary");
    else if (c.walls !== undefined || c.top !== "open" || (c.shape ?? "box") !== "box" || c.depthBoundary === "symmetry" || c.fillFraction !== 0) {
      errors.push("Free-space allocation requires an open box, zero implicit fill, closed depth faces and no grounded walls policy");
    }
  }
  if (c?.walls !== undefined) {
    if (c.walls !== "none") errors.push("Container walls must be omitted or 'none'");
    else if (c.top !== "open" || (c.shape ?? "box") !== "box" || c.depthBoundary === "symmetry" || scene.solidBoundary || scene.solidSurface
      || scene.terrain?.grid || scene.terrain?.procedural || (scene.solidVoxels?.length ?? 0) > 0) {
      errors.push("A container without walls stands on open ground: it needs an open top, a box shape and closed depth faces, and takes no sculpted or generated terrain, voxels, procedural boundary or solid surface");
    } else {
      const f = scene.fluid;
      if (!f?.initialLiquidVolumes?.length || c.fillFraction > 0 || f.initialHeightField || f.initialDamBreakDimensions_m || f.initialBrickSeeds_m?.length
        || f.inflow || f.scheduledDrops?.length || f.refinementRegions?.length) {
        errors.push("An open world's liquid is its initial liquid volumes alone: it needs at least one, and takes no fill, height field, dam break, brick seeds, inflow, scheduled drops or refinement regions");
      }
      // The rigid-body solver reads the container's terrain columns; an open world's are the window's.
      if (scene.terrain && (scene.rigidBodies?.length ?? 0) > 0) errors.push("An open world on terrain takes no rigid bodies");
    }
  }
  const pool = scene.fluid?.pagePool;
  if (pool?.memory_MiB !== undefined && (!(pool.memory_MiB > 0) || pool.blocks !== undefined)) {
    errors.push("A page pool's memory budget must be positive, and it replaces a block count");
  }
  if (pool?.superBlocks !== undefined && !(Number.isInteger(pool.superBlocks) && pool.superBlocks >= 1 && pool.superBlocks <= 4094)) {
    errors.push("A page pool's super-blocks must be an integer in 1..4094");
  }
  const tiers = scene.fluid?.tiers;
  if (tiers?.bricks !== undefined && !(Number.isInteger(tiers.bricks) && tiers.bricks > 0)) errors.push("fluid.tiers.bricks must be a positive integer");
  if (tiers?.particlesPerFineCell !== undefined && !(tiers.particlesPerFineCell > 0 && tiers.particlesPerFineCell <= 64)) errors.push("fluid.tiers.particlesPerFineCell must be in (0, 64]");
  if (tiers?.fineBlocks !== undefined && tiers.fineBlocks !== "auto" && !(Number.isInteger(tiers.fineBlocks) && tiers.fineBlocks > 0)) errors.push("fluid.tiers.fineBlocks must be a positive integer or \"auto\"");
  if (tiers?.start !== undefined && tiers.start !== "h" && tiers.start !== "4h" && tiers.start !== "census") errors.push("fluid.tiers.start must be \"h\", \"4h\" or \"census\"");
  const bandDepth = scene.fluid?.brickTiers?.particleBandDepth;
  if (bandDepth !== undefined && !(Number.isFinite(bandDepth) && bandDepth >= 2 && bandDepth <= 4)) errors.push("fluid.brickTiers.particleBandDepth must be in [2, 4] cells");
  const tierCensus = scene.fluid?.brickTiers?.census;
  if (tierCensus !== undefined && !["default", "splash", "splashFast"].includes(tierCensus)) errors.push("fluid.brickTiers.census must be \"default\", \"splash\" or \"splashFast\"");
  const margin = scene.fluid?.brickTiers?.openWorldMargin;
  if (margin !== undefined && !(Number.isInteger(margin) && margin >= 1 && margin <= 64)) errors.push("fluid.brickTiers.openWorldMargin must be whole pages in [1, 64]");
  const headroom = scene.fluid?.brickTiers?.openTopHeadroom;
  if (headroom !== undefined && !(Number.isInteger(headroom) && headroom >= 32 && headroom % 32 === 0)) errors.push("fluid.brickTiers.openTopHeadroom must be whole 32-cell pages, at least one");
  const brickPools = scene.fluid?.brickPools;
  if (brickPools) for (const key of ["f", "c", "b", "k", "particles"] as const) {
    const v = brickPools[key], least = key === "b" || key === "k" ? 0 : 1;
    if (!(Number.isInteger(v) && v >= least)) errors.push(`fluid.brickPools.${key} must be an integer of at least ${least}`);
  }
  if (brickPools?.t !== undefined && !(Number.isInteger(brickPools.t) && brickPools.t >= 1)) errors.push("fluid.brickPools.t must be an integer of at least 1");
  if (brickPools?.mesh !== undefined && !(Number.isInteger(brickPools.mesh) && brickPools.mesh >= 3)) errors.push("fluid.brickPools.mesh must be an integer of at least 3");
  if (brickPools?.present !== undefined && !(Number.isInteger(brickPools.present) && brickPools.present >= 1)) errors.push("fluid.brickPools.present must be a positive integer");
  if (!c || c.fillFraction < 0 || c.fillFraction > 1) errors.push("Fill fraction must be in [0, 1]");
  if (!c || !["free-slip", "no-slip"].includes(c.fluidWallMode)) errors.push("Unsupported fluid wall mode");
  if (c?.depthBoundary !== undefined && c.depthBoundary !== "closed" && c.depthBoundary !== "symmetry") {
    errors.push("Unsupported depth boundary");
  }
  const voxelDomain = scene.voxelDomain;
  if (!voxelDomain || !Number.isFinite(voxelDomain.finestCellSize_m) || !(voxelDomain.finestCellSize_m > 0)) errors.push("Voxel finest cell size must be positive and finite");
  if (!voxelDomain || (voxelDomain.brickSize_cells !== 4 && voxelDomain.brickSize_cells !== 8)) errors.push("Voxel brick size must be 4 or 8 cells");
  if (scene.systems?.fluid !== false && voxelDomain?.brickSize_cells === 4) errors.push("Fluid-enabled scenes require 8-cell voxel bricks");
  // Never coarser than the lattice it refines: the field names the voxel a set
  // is drawn *into*, and an octree spends levels downward from
  // `finestCellSize_m` or not at all. A larger value would be a request the tree
  // cannot service and would silently over-report how legible a feature is.
  if (voxelDomain?.detailCellSize_m !== undefined
    && (!(voxelDomain.detailCellSize_m > 0) || !Number.isFinite(voxelDomain.detailCellSize_m)
      || voxelDomain.detailCellSize_m > voxelDomain.finestCellSize_m + 1e-12)) {
    errors.push("Voxel detail cell size must be positive, finite and no coarser than the finest cell size");
  }
  if (voxelDomain?.environmentRefinementBaseCellSize_m !== undefined
    && (!(voxelDomain.environmentRefinementBaseCellSize_m > 0)
      || !Number.isFinite(voxelDomain.environmentRefinementBaseCellSize_m)
      || voxelDomain.environmentRefinementBaseCellSize_m > voxelDomain.finestCellSize_m + 1e-12)) {
    errors.push("Voxel environment refinement base cell must be positive, finite and no coarser than the active lattice");
  }
  if (voxelDomain?.bounds_m) {
    const { min, max } = voxelDomain.bounds_m;
    if (![min?.x, min?.y, min?.z, max?.x, max?.y, max?.z].every(Number.isFinite)) errors.push("Voxel domain bounds must be finite");
    else if (!(min.x < max.x && min.y < max.y && min.z < max.z)) errors.push("Voxel domain bounds must have positive extent");
  }
  if (!scene.fluid || !(scene.fluid.density_kg_m3 > 0)) errors.push("Fluid density must be positive");
  if (!scene.fluid || scene.fluid.dynamicViscosity_Pa_s < 0) errors.push("Dynamic viscosity cannot be negative");
  if (!scene.fluid || scene.fluid.surfaceTension_N_m < 0) errors.push("Surface tension cannot be negative");
  if (!scene.fluid || !["dam-break", "tank-fill"].includes(scene.fluid.initialCondition)) errors.push("Unsupported fluid initial condition");
  const optics = scene.fluid?.optics;
  if (optics) {
    for (const [value, label] of [[optics.absorption_mInv, "absorption"], [optics.scatter, "scatter"]] as const) {
      if (value !== undefined && (value.length !== 3 || !value.every((channel) => Number.isFinite(channel) && channel >= 0))) {
        errors.push(`Water ${label} must contain three non-negative finite channels`);
      }
    }
    if (optics.scatterAlbedo !== undefined && (optics.scatterAlbedo.length !== 3 || !optics.scatterAlbedo.every((channel) => Number.isFinite(channel) && channel >= 0 && channel < 1))) {
      errors.push("Water scatter albedo must contain three finite channels in [0, 1)");
    }
    // A refractive index under one inverts the interface and there is nothing
    // to refract at exactly one; the composite would then shade air as water.
    if (optics.indexOfRefraction !== undefined && !(optics.indexOfRefraction > 1 && optics.indexOfRefraction <= 2)) {
      errors.push("Water index of refraction must lie in (1, 2]");
    }
    for (const [value, label] of [[optics.fresnelF0, "Fresnel F0"], [optics.causticStrength, "caustic strength"], [optics.windRippleSlope, "wind ripple slope"]] as const) {
      if (value !== undefined && (!Number.isFinite(value) || value < 0 || value > 1)) errors.push(`Water ${label} must lie in [0, 1]`);
    }
    if (optics.roughness !== undefined && (!Number.isFinite(optics.roughness) || optics.roughness < WATER_ROUGHNESS_MIN || optics.roughness > 1)) {
      errors.push(`Water roughness must lie in [${WATER_ROUGHNESS_MIN}, 1]`);
    }
  }
  const initialVelocity = scene.fluid?.initialVelocity_m_s;
  if (initialVelocity !== undefined && ![initialVelocity?.x, initialVelocity?.y, initialVelocity?.z].every(Number.isFinite)) {
    errors.push("Initial liquid velocity requires three finite components");
  }
  const damDimensions = scene.fluid?.initialDamBreakDimensions_m;
  const heightField = scene.fluid?.initialHeightField;
  if (heightField) {
    if (scene.fluid.initialCondition !== "tank-fill") errors.push("Initial height field requires tank-fill");
    if (heightField.kind === "cosine") {
      if (![heightField.baseHeight_m,heightField.amplitude_m,heightField.wavelength_m,heightField.originX_m].every(Number.isFinite)
        || heightField.wavelength_m <= 0 || heightField.baseHeight_m < Math.abs(heightField.amplitude_m)) {
        errors.push("Cosine height field requires finite coordinates, positive wavelength and nonnegative surface height");
      }
    } else if (heightField.kind !== "quadratic"
      || ![heightField.baseHeight_m, heightField.center_m?.x, heightField.center_m?.z,
        heightField.curvatureX_mInv, heightField.curvatureZ_mInv].every(Number.isFinite)
      || heightField.baseHeight_m < 0 || heightField.curvatureX_mInv < 0 || heightField.curvatureZ_mInv < 0) {
      errors.push("Initial height field requires finite coordinates and nonnegative height and curvatures");
    }
  }
  let priorRefinementTime = -1;
  const keyframes = scene.fluid?.refinementKeyframes;
  if (keyframes !== undefined && !Array.isArray(keyframes)) errors.push("Refinement keyframes must be an array");
  for (const frame of Array.isArray(keyframes) ? keyframes : []) {
    if (!frame || !Number.isFinite(frame.time_s) || frame.time_s < 0 || frame.time_s <= priorRefinementTime) {
      errors.push("Refinement keyframes require strictly increasing nonnegative times");
      continue;
    }
    priorRefinementTime = frame.time_s;
    if (!Array.isArray(frame.regions)) errors.push("Each refinement keyframe requires a regions array");
    else errors.push(...validateRefinementRegions(frame.regions, scene.container));
  }
  const damOrigin = scene.fluid?.initialDamBreakOrigin_m;
  if (damOrigin && !damDimensions) errors.push("Initial dam-break origin requires authored dam-break dimensions");
  if (damDimensions) {
    if (scene.fluid.initialCondition !== "dam-break") errors.push("Initial dam-break dimensions require the dam-break initial condition");
    if (![damDimensions.x, damDimensions.y, damDimensions.z].every((value) => Number.isFinite(value) && value > 0)) {
      errors.push("Initial dam-break dimensions must be positive and finite");
    } else if (damOrigin && ![damOrigin.x, damOrigin.y, damOrigin.z].every(Number.isFinite)) {
      errors.push("Initial dam-break origin must be finite");
    } else if (damOrigin
      ? damOrigin.x < -1e-9 || damOrigin.y < -1e-9 || damOrigin.z < -1e-9
        || damOrigin.x + damDimensions.x > c.width_m + 1e-9
        || damOrigin.y + damDimensions.y > c.height_m + 1e-9
        || damOrigin.z + damDimensions.z > c.depth_m + 1e-9
      : damDimensions.x > c.width_m || damDimensions.y > c.height_m || damDimensions.z > c.depth_m) {
      errors.push("Initial dam-break dimensions must fit inside the container");
    } else {
      const damFillFraction = damDimensions.x * damDimensions.y * damDimensions.z
        / (c.width_m * c.height_m * c.depth_m);
      if (Math.abs(damFillFraction - c.fillFraction) > 1e-9) {
        errors.push("Fill fraction must equal the authored dam-break volume fraction");
      }
    }
  }
  if (scene.fluid?.initialBrickSeeds_m) {
    if (!Array.isArray(scene.fluid.initialBrickSeeds_m) || scene.fluid.initialBrickSeeds_m.length === 0) errors.push("Initial fluid brick seeds must be a non-empty array");
    else for (const [index, seed] of scene.fluid.initialBrickSeeds_m.entries()) {
      if (![seed?.x, seed?.y, seed?.z].every(Number.isFinite)) errors.push(`Initial fluid brick seed ${index} must be finite`);
      else if (seed.x < -c.width_m / 2 || seed.x >= c.width_m / 2 || seed.y < 0 || seed.y >= c.height_m || seed.z < -c.depth_m / 2 || seed.z >= c.depth_m / 2) {
        errors.push(`Initial fluid brick seed ${index} must be inside the solver bounds`);
      }
    }
  }
  if (scene.fluid?.initialLiquidVolumes) {
    const volumes = scene.fluid.initialLiquidVolumes;
    if (!Array.isArray(volumes) || volumes.length === 0) errors.push("Initial liquid volumes must be a non-empty array");
    else for (const [index, volume] of volumes.entries()) {
      if (!volume || !["box", "sphere", "hemisphere", "cylinder", "torus"].includes(volume.shape)) {
        errors.push(`Initial liquid volume ${index} has an unsupported shape`);
        continue;
      }
      if (volume.shape === "box") {
        const min = volume.min_m;
        const max = volume.max_m;
        if (![min?.x, min?.y, min?.z, max?.x, max?.y, max?.z].every(Number.isFinite)) {
          errors.push(`Initial liquid box ${index} bounds must be finite`);
        } else if (!(min.x < max.x && min.y < max.y && min.z < max.z)) {
          errors.push(`Initial liquid box ${index} must have positive extent`);
        } else if (max.x <= -c.width_m / 2 || min.x >= c.width_m / 2 || max.y <= 0 || min.y >= c.height_m
          || max.z <= -c.depth_m / 2 || min.z >= c.depth_m / 2) {
          errors.push(`Initial liquid box ${index} must intersect the container`);
        }
        continue;
      }
      const centre = volume.center_m;
      if (![centre?.x, centre?.y, centre?.z].every(Number.isFinite)) errors.push(`Initial liquid ${volume.shape} ${index} centre must be finite`);
      else if (!(volume.radius_m > 0) || !Number.isFinite(volume.radius_m)) errors.push(`Initial liquid ${volume.shape} ${index} radius must be positive and finite`);
      else if (volume.shape === "cylinder" && (!(volume.halfHeight_m > 0) || !Number.isFinite(volume.halfHeight_m))) {
        errors.push(`Initial liquid cylinder ${index} half-height must be positive and finite`);
      }
      else if (volume.shape === "torus" && (!Number.isFinite(volume.tubeRadius_m)
        || volume.tubeRadius_m <= 0 || volume.tubeRadius_m >= volume.radius_m)) {
        errors.push(`Initial liquid torus ${index} tube radius must be positive and smaller than its ring radius`);
      }
      else if (centre.x < -c.width_m / 2 || centre.x > c.width_m / 2 || centre.y < 0 || centre.y > c.height_m
        || centre.z < -c.depth_m / 2 || centre.z > c.depth_m / 2) {
        errors.push(`Initial liquid ${volume.shape} ${index} centre must be inside the container`);
      }
      if (volume.shape === "hemisphere") {
        const normal = volume.outwardNormal;
        if (![normal?.x, normal?.y, normal?.z].every(Number.isFinite)
          || !(Math.hypot(normal.x, normal.y, normal.z) > 1e-12)) {
          errors.push(`Initial liquid hemisphere ${index} outward normal must be finite and non-zero`);
        }
      }
    }
  }
  if (scene.fluid?.scheduledDrops) {
    const drops = scene.fluid.scheduledDrops;
    if (!Array.isArray(drops) || drops.length === 0) errors.push("Scheduled drops must be a non-empty array");
    else for (const [index, drop] of drops.entries()) {
      if (!(drop?.time_s > 0) || !Number.isFinite(drop.time_s)) errors.push(`Scheduled drop ${index} time must be positive and finite`);
      else if (index > 0 && !(drop.time_s > drops[index - 1]!.time_s)) errors.push(`Scheduled drop ${index} must come after drop ${index - 1}`);
      const volume = drop?.volume;
      if (volume?.shape === "sphere") {
        const centre = volume.center_m;
        if (![centre?.x, centre?.y, centre?.z].every(Number.isFinite) || !(volume.radius_m > 0) || !Number.isFinite(volume.radius_m)) {
          errors.push(`Scheduled drop ${index} sphere needs a finite centre and positive radius`);
        } else if (Math.abs(centre.x) > c.width_m / 2 || centre.y < 0 || centre.y > c.height_m || Math.abs(centre.z) > c.depth_m / 2) {
          errors.push(`Scheduled drop ${index} centre must be inside the container`);
        }
      } else if (volume?.shape === "extrusion") {
        const refusal = liquidExtrusionRefusal(volume);
        if (refusal) errors.push(`Scheduled drop ${index} extrusion ${refusal}`);
        else {
          const { min_m, max_m } = liquidExtrusionBounds(volume);
          if (min_m.x < -c.width_m / 2 || max_m.x > c.width_m / 2 || min_m.y < 0 || max_m.y > c.height_m
            || min_m.z < -c.depth_m / 2 || max_m.z > c.depth_m / 2) errors.push(`Scheduled drop ${index} extrusion must lie inside the container`);
        }
      } else errors.push(`Scheduled drop ${index} has an unsupported shape`);
    }
  }
  const inflow = scene.fluid?.inflow;
  if (inflow) {
    const speed = Math.hypot(inflow.velocity_m_s.x, inflow.velocity_m_s.y, inflow.velocity_m_s.z);
    if (!(inflow.radius_m > 0) || !(inflow.length_m > 0)) errors.push("Inflow radius and length must be positive");
    if (!(speed > 0)) errors.push("Inflow velocity must be non-zero");
    if (!(inflow.start_s >= 0) || !(inflow.end_s > inflow.start_s) || !(inflow.ramp_s >= 0)) errors.push("Inflow timing is invalid");
    if (inflow.center_m.x < -c.width_m / 2 || inflow.center_m.x > c.width_m / 2
      || inflow.center_m.y < 0 || inflow.center_m.y > c.height_m
      || inflow.center_m.z < -c.depth_m / 2 || inflow.center_m.z > c.depth_m / 2) errors.push("Inflow center must be inside the container");
  }
  if (c) errors.push(...validateRefinementRegions(scene.fluid?.refinementRegions, c));
  const automaticDetail = scene.fluid?.automaticDetail;
  if (automaticDetail !== undefined && automaticDetail.factor !== 2 && automaticDetail.factor !== 4) errors.push("Automatic detail factor must be 2 or 4");
  if (automaticDetail?.budget !== undefined && !(Number.isInteger(automaticDetail.budget) && automaticDetail.budget >= 1 && automaticDetail.budget <= 65536)) errors.push("Automatic detail budget must be a whole number of tiles from 1 to 65536");
  const particleSkin = scene.fluid?.particleSkin;
  if (particleSkin?.budget !== undefined && !(Number.isInteger(particleSkin.budget) && particleSkin.budget >= 1 && particleSkin.budget <= 65536)) errors.push("Particle skin budget must be a whole number of tiles from 1 to 65536");
  if (particleSkin !== undefined && automaticDetail !== undefined) errors.push("A scene draws either the particle skin or automatic detail, not both");
  if (!Array.isArray(scene.solidVoxels)) errors.push("Solid voxels must be an array");
  else for (const [index, patch] of scene.solidVoxels.entries()) {
      const before = errors.length;
      if (patch.operation !== "fill" && patch.operation !== "clear" && patch.operation !== "paint") {
        errors.push(`Solid voxel patch ${index} has an unsupported operation`);
      }
      if (!patch.minimum?.every(Number.isSafeInteger)
        || !patch.maximumExclusive?.every(Number.isSafeInteger)
        || patch.minimum.some((value, axis) => value >= patch.maximumExclusive[axis]!)) {
        errors.push(`Solid voxel patch ${index} must be a non-empty integer box`);
      }
      if (patch.materialId !== undefined && (!Number.isSafeInteger(patch.materialId)
        || patch.materialId < 1 || patch.materialId > 0xffff)) {
        errors.push(`Solid voxel patch ${index} material must fit non-zero u16`);
      }
      if (errors.length > before) continue;
      // What the bake itself will refuse: an unknown kind, or a kind's own malformed fields.
      try { validateSolidPatch(patch); } catch (error) {
        errors.push(`Solid voxel patch ${index} is invalid: ${error instanceof Error ? error.message : String(error)}`);
      }
  }
  if (scene.terrain && c) errors.push(...validateTerrain(scene.terrain, c));
  if (scene.solidBoundary) try { validateProceduralSolid(scene.solidBoundary); }
  catch (error) { errors.push(`Invalid solid boundary: ${String(error)}`); }
  if (scene.scenery) errors.push(...validateSceneryGraph(scene.scenery));
  if (scene.backdrop !== undefined) errors.push(...validateBackdrop(scene.backdrop));
  if (!scene.nominalResolution || !(scene.nominalResolution.length_m > 0)) errors.push("Nominal resolution must be positive");
  if (!scene.numerics || !(scene.numerics.fixedDt_s > 0) || !(scene.numerics.maxDt_s > 0)) errors.push("Time steps must be positive");
  if (scene.numerics && scene.numerics.fixedDt_s > scene.numerics.maxDt_s) errors.push("Fixed time step exceeds maximum time step");
  if (!Array.isArray(scene.rigidBodies)) errors.push("Rigid bodies must be an array");
  else {
    const ids = new Set<string>();
    if (scene.rigidBodies.filter(body => body.fluidBoundary === "interior").length > 1) errors.push("A fluid domain may have only one closed interior boundary");
    for (const body of scene.rigidBodies) {
      if (!body.id || ids.has(body.id)) errors.push("Rigid body IDs must be unique and non-empty");
      ids.add(body.id);
      if (!SCENE_SHAPES_BY_CODE.some(shape => shape.name === body.shape)) errors.push(`Unsupported rigid shape ${body.shape}`);
      if(body.kinematic!==undefined&&(typeof body.kinematic!=='boolean'||body.kinematic&&body.motion!=='static'))errors.push('Kinematic pose ownership requires a static body');
      if (body.launcher !== undefined) {
        const shot = body.launcher;
        if (!shot || ![shot.start_s, shot.period_s, shot.cutRadius_m, shot.velocity_m_s?.x, shot.velocity_m_s?.y,
          shot.velocity_m_s?.z].every(Number.isFinite) || shot.start_s < 0 || shot.period_s <= 0 || shot.cutRadius_m <= 0
          || body.shape !== "sphere" || !body.kinematic || body.motion !== "static" || body.poseTrack || body.prescribedMotion
          || body.motorAttachment || scene.interaction?.entities.length) errors.push(`Invalid projectile launcher on ${body.id}`);
      }
      if ((body.shape === 'sampled-volume') !== (body.sampledVolume !== undefined)) errors.push(`Body ${body.id}: a sampled-volume body needs its sampledVolume spec, and only it may carry one`);
      if (body.sampledVolume !== undefined) {
        try { validateSampledBodySpec(body.sampledVolume); } catch (e) { errors.push(String(e)); }
        if (body.appearance || body.fluidBoundary !== undefined || body.motorAttachment || body.launcher || body.springHingeZ) errors.push(`Body ${body.id}: a sampled-volume body takes no appearance, interior boundary, motor, launcher or bearing`);
      }
      if(body.cuts){try{validateSolidBoxCuts(body.cuts);}catch(e){errors.push(String(e));}if(!(body.shape==='sampled-volume'||body.shape==='box'&&!body.motorAttachment&&body.fluidBoundary===undefined&&!body.appearance)&&(body.motion!=='static'||!(body.shape==='rounded-plate'||body.shape==='sphere'&&scene.systems?.fluid===false)))errors.push('Solid cuts currently require boxes, static or prescribed rounded plates, or such spheres in a dry scene');}
      if (body.springHingeZ) {
        const h = body.springHingeZ;
        if (body.motion !== "dynamic" || body.motorAttachment || body.poseTrack || body.prescribedMotion
          || ![h.pivot_m?.x,h.pivot_m?.y,h.pivot_m?.z,h.stiffness_Nm_rad,h.damping_Nms_rad,h.limits_rad?.[0],h.limits_rad?.[1],h.neutral_rad ?? 0].every(Number.isFinite)
          || h.stiffness_Nm_rad <= 0 || h.damping_Nms_rad < 0 || h.limits_rad[0] > 0 || h.limits_rad[1] < 0
          || (h.neutral_rad ?? 0) < h.limits_rad[0] || (h.neutral_rad ?? 0) > h.limits_rad[1]
          || h.limits_rad[0] >= h.limits_rad[1] || h.limits_rad[0] <= -Math.PI || h.limits_rad[1] >= Math.PI
          || Math.abs(body.orientation.x) + Math.abs(body.orientation.y) > 1e-6) errors.push(`Invalid Z bearing on ${body.id}`);
      }
      if (body.finish !== undefined && !Object.hasOwn(workshopMaterials, body.finish)) errors.push(`Unknown rigid material ${body.finish}`);
      if (body.appearance !== undefined && !(body.appearance === 'bub' && body.shape === 'capsule')
        && !(['paddleboat-red', 'paddleboat-teal', 'paddleboat-wheel', 'seaweed', 'rubber-duck', 'rock-duck'].includes(body.appearance) && body.shape === 'box')) errors.push(`Unsupported appearance for body ${body.id}`);
      if (body.motorAttachment) {
        const motor = body.motorAttachment, parent = scene.rigidBodies.find(p => p.id === motor.parentId);
        if (!parent || parent === body || parent.motion === 'static' || parent.motorAttachment) errors.push(`Body ${body.id} motor needs a free, unparented body`);
        if (body.motion !== 'static' || body.poseTrack || body.prescribedMotion || scene.interaction?.entities.length) errors.push(`Body ${body.id} motor has conflicting motion authority`);
        if (motor.channel !== undefined && (typeof motor.channel !== 'string' || !motor.channel.trim())) errors.push(`Body ${body.id} motor channel must be non-empty`);
        const q = motor.orientation, a = motor.axis;
        const pivot = motor.pivot_m, offset = motor.offset_m;
        if (![pivot?.x, pivot?.y, pivot?.z, offset?.x, offset?.y, offset?.z, a?.x, a?.y, a?.z,
          q?.w, q?.x, q?.y, q?.z, motor.phase_rad, motor.angularSpeed_rad_s, motor.startTime_s, motor.rampUp_s].every(Number.isFinite)
          || Math.abs(Math.hypot(a.x, a.y, a.z) - 1) > 1e-6 || Math.abs(Math.hypot(q.w, q.x, q.y, q.z) - 1) > 1e-6
          || motor.startTime_s < 0 || !(motor.rampUp_s > 0)) errors.push(`Body ${body.id} motor needs finite geometry, unit axes and positive ramp`);
      }
      if (body.motorStrength !== undefined && (!Number.isFinite(body.motorStrength) || body.motorStrength < -1 || body.motorStrength > 1)) errors.push(`Body ${body.id} motor strength must be in [-1, 1]`);
      if (body.motorStrengths !== undefined && (!body.motorStrengths || typeof body.motorStrengths !== 'object' || Array.isArray(body.motorStrengths)
        || Object.entries(body.motorStrengths).some(([channel, strength]) => !channel.trim() || !Number.isFinite(strength) || strength < -1 || strength > 1))) errors.push(`Body ${body.id} motor strengths must be named values in [-1, 1]`);
      if (!(body.dimensions_m.x > 0) || !(body.dimensions_m.y > 0) || !(body.dimensions_m.z > 0)) errors.push(`Body ${body.id} dimensions must be positive`);
      if (!(body.density_kg_m3 > 0)) errors.push(`Body ${body.id} density must be positive`);
      if (body.restitution < 0 || body.restitution > 1) errors.push(`Body ${body.id} restitution must be in [0, 1]`);
      if (body.friction < 0) errors.push(`Body ${body.id} friction cannot be negative`);
      if (body.motion && !["dynamic", "static"].includes(body.motion)) errors.push(`Unsupported motion type for body ${body.id}`);
      if (body.fluidBoundary !== undefined && (body.fluidBoundary !== "interior" || body.shape !== "box" || !body.renderHidden || !scene.interaction?.entities.length)) errors.push(`Body ${body.id} interior fluid boundary requires a hidden interactive box`);
      if (body.renderHidden !== undefined && typeof body.renderHidden !== "boolean") errors.push(`Body ${body.id} renderHidden must be boolean`);
      if (body.poseTrack !== undefined) {
        const track = body.poseTrack;
        if (body.motion !== "static" || body.prescribedMotion) errors.push(`Body ${body.id} pose track needs a static body with no orbit`);
        if (scene.interaction?.entities.length) errors.push(`Body ${body.id} pose track cannot share interactive physics authority`);
        if (track.localOffset_m && ![track.localOffset_m.x, track.localOffset_m.y, track.localOffset_m.z].every(Number.isFinite)) errors.push(`Body ${body.id} pose offset must be finite`);
        if (!Array.isArray(track.keyframes) || track.keyframes.length < 2) errors.push(`Body ${body.id} pose track needs at least two keyframes`);
        let previous = -1;
        for (const frame of Array.isArray(track.keyframes) ? track.keyframes : []) {
          if (!Number.isFinite(frame.time_s) || frame.time_s < 0 || frame.time_s <= previous) errors.push(`Body ${body.id} pose times must be nonnegative and strictly increasing`);
          previous = frame.time_s;
          const p = frame.position_m, q = frame.orientation;
          if (!p || !q || ![p.x, p.y, p.z, q.w, q.x, q.y, q.z].every(Number.isFinite)
            || Math.abs(Math.hypot(q.w, q.x, q.y, q.z) - 1) > 1e-6) errors.push(`Body ${body.id} pose needs a finite position and unit quaternion`);
        }
      }
      const orbit = body.prescribedMotion;
      if (orbit !== undefined) {
        if (orbit.kind !== "orbit" || body.motion !== "static") errors.push(`Body ${body.id} prescribed motion needs a static orbit body`);
        if (orbit.rotateWithOrbit !== undefined && typeof orbit.rotateWithOrbit !== "boolean") errors.push(`Body ${body.id} orbit rotation must be boolean`);
        if (!["x", "y", "z"].every(axis => Number.isFinite(orbit.center_m?.[axis as keyof Vec3]))
          || !Number.isFinite(orbit.phase_rad) || !Number.isFinite(orbit.angularSpeed_rad_s)
          || !Number.isFinite(orbit.radius_m) || !(orbit.radius_m > 0)) errors.push(`Body ${body.id} orbit needs finite geometry and speed`);
        if (![orbit.startTime_s, orbit.steady_s].every(value => Number.isFinite(value) && value >= 0)
          || ![orbit.rampUp_s, orbit.rampDown_s].every(value => Number.isFinite(value) && value > 0)) errors.push(`Body ${body.id} orbit needs nonnegative timing and positive ramps`);
        if (scene.interaction?.entities.length) errors.push(`Body ${body.id} prescribed motion cannot share interactive physics authority`);
      }
    }
  }
  return errors;
}

export function createRunManifest(scene: SceneDescription, adapter: string) {
  return {
    runSchemaVersion: "1.0.0",
    buildId: BUILD_ID,
    createdAt: new Date().toISOString(),
    solverMode: "eulerian",
    precision: { cpu: "binary64", gpu: "f32" },
    browser: typeof navigator === "undefined" ? "node" : navigator.userAgent,
    webgpuAdapter: adapter,
    scene
  };
}
