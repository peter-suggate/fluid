/** SI contracts of the triangle cloth: authoring, editing, the GPU solver and
 * its publications. Positions are world metres in documents and
 * publications; the GPU solver works in a cloth-local frame (see
 * `ClothFrame`). */
export type ClothVector = readonly [number, number, number];

/** Orthotropic StVK membrane, discrete-shell bending, Rayleigh damping.
 * Stiffnesses are per unit rest area (modulus x thickness), so a material
 * is independent of mesh resolution. Warp is the material u axis, weft v. */
export interface ClothMaterial {
  readonly id: string;
  readonly arealDensity_kg_m2: number;
  /** Membrane tensile stiffness along warp and weft (Young's modulus x thickness). */
  readonly stretchWarp_N_m: number;
  readonly stretchWeft_N_m: number;
  /** In-plane shear stiffness (shear modulus x thickness). */
  readonly shear_N_m: number;
  /** Warp-weft Poisson coupling, |nu| < sqrt(weft/warp) keeps the law convex. */
  readonly poisson: number;
  /** Ratio of compressive to tensile fibre stiffness in (0, 1]: a woven
   * sheet buckles instead of carrying in-plane compression. */
  readonly compressionRatio: number;
  /** Discrete-shell bending stiffness (N m), per unit hinge length. */
  readonly bending_N_m: number;
  /** Stiffness-proportional Rayleigh coefficient (s): f = -(k_d/h) H (x - x^).  */
  readonly damping_s: number;
  /** Physical thickness, used by cuts and (lane C2) the contact offset. */
  readonly thickness_m: number;
  /** Optional AVBD hard strain limit per edge, |e| <= (1 + strainLimit) L. */
  readonly strainLimit?: number;
  readonly baseColor?: ClothVector;
  /** The material in water (the external terms' drag and buoyancy, external-wgsl.ts; brick-engine scenes with an
   * interactive world). Omitted: the water does not act on it. */
  readonly fluid?: ClothMaterialFluid;
}

/** Netting's hydrodynamics: quadratic drag on the velocity relative to the water, normal and tangential to the sheet,
 * f = -(rho_w C A / 2) |w| w per component (A the sheet's area: a net's solidity is in its coefficients, Loland: C_n
 * about 0.4 and C_t about 0.05 at solidity 0.25), and buoyancy from the material's own volume. */
export interface ClothMaterialFluid {
  readonly normalDrag: number;
  readonly tangentialDrag: number;
  /** The fibre's density (kg/m^3): the displaced volume is the areal mass over it. */
  readonly density_kg_m3: number;
}

/**
 * Cloth held by a rigid body of the interactive world (the external terms' attachment, external-wgsl.ts): the
 * vertices whose rest positions lie within `radius_m` of `rest_m` are each held by an implicit spring (weight x the
 * vertex's reference stiffness, the mouse grab's scale) to the point of the body where it was when the attachment
 * began (the run's first coupled step, or the first after a rebuild). The body feels the reaction (two-way unless it is
 * kinematic or static). A rest-space region survives a cut that keeps the material there.
 */
export interface ClothBodyAttachment {
  /** The rigid body's id (an interactive body: `interactive:<entity>`, or `interactive:<entity>/<part>`). */
  readonly body: string;
  readonly rest_m: ClothVector;
  readonly radius_m: number;
  /** Spring weight in (0, 4]; default 1. */
  readonly weight?: number;
}

/** Saved solver state beside a pose: enough to continue a run exactly. */
export interface ClothSolverStateData {
  /** Velocity of the previous step (adaptive initialization, BDF2). */
  readonly previousVelocities_m_s: readonly number[];
  /** Displacement of the previous step, x_t - x_{t-1} (BDF2). */
  readonly previousDisplacements_m: readonly number[];
  /** Length of the previous step, s; 0 before the first step. */
  readonly previousStep_s: number;
  /** Scene time of the cloth clock, s; attachment scripts are evaluated at it. */
  readonly time_s: number;
  /** Warm-started AVBD duals, one (lambda xyz, k) per pinned vertex in vertex order. */
  readonly pinDuals: readonly number[];
  /** One (lambda, k) per edge of the canonical edge list (`prepareClothTopology`). */
  readonly edgeDuals: readonly number[];
  /** The contact detector's state carried from step to step (C2's OgcCarriedState), so a run continued from this
   *  state steps on as the straight run does. Omitted: the detector starts as before any step. */
  readonly contact?: ClothContactStateData;
}

/** OgcCarriedState beside a pose, in world metres (the detector holds it in its cloth frame). */
export interface ClothContactStateData {
  /** Per vertex: the reference predicted position (xyz, world metres) and the residual rho_v (w; -1 before any step). */
  readonly reference: readonly number[];
  /** Per vertex: the held flags (bit 0: held in the step that wrote it). */
  readonly held: readonly number[];
  /** The detector's fail-safe memory: steps left that start held (absent: 0). */
  readonly heldStart?: number;
}

export interface ClothTopologyData {
  /** Constitutive rest shape, world metres. */
  readonly restPositions_m: readonly number[];
  /** Current pose after an edit or snapshot; omitted means the rest shape. */
  readonly initialPositions_m?: readonly number[];
  readonly initialVelocities_m_s?: readonly number[];
  readonly solverState?: ClothSolverStateData;
  readonly triangles: readonly number[];
  readonly triangleMaterials?: readonly number[];
  /** Stable authored identity of each face, carried through cuts. */
  readonly triangleIds?: readonly number[];
  /** Material (warp, weft) coordinates per vertex, metres. Omitted: each
   * face's own rest frame with warp along the projected world x axis. */
  readonly uv?: readonly number[];
  /** Per vertex attachment group; 0 is free cloth, g > 0 is a hard AVBD pin
   * following the scripts of group g. */
  readonly groups?: readonly number[];
  /** Authored mass per vertex (kg), replacing the area lumping rho A / 3 (e.g. Bridson 2002's equal particle
   * masses). A cut carries it as a per-vertex areal density m_v / A_v, so removed cloth takes its mass along. */
  readonly vertexMass_kg?: readonly number[];
}

export type ClothGeometryReference = { readonly kind: "inline"; readonly data: ClothTopologyData };

/** Prescribed attachment motion. Every script of a group composes in order:
 * rotate, then translate/oscillate offsets. */
export interface ClothAttachmentScript {
  readonly kind: "translate" | "rotate" | "oscillate";
  readonly group: number;
  readonly start_s: number;
  readonly end_s: number;
  /** translate: total displacement; rotate: unit axis; oscillate: amplitude vector. */
  readonly vector: ClothVector;
  readonly angle_rad?: number;
  readonly origin_m?: ClothVector;
  readonly period_s?: number;
  readonly easing?: "linear" | "cosine";
}

export type ClothIntegrator = "implicit-euler" | "bdf2";

/** Caps and tolerances of the Newton-PCG step (all decided on the GPU; the caps bound the encoded work). One step per
 * frame: Newton and PCG iterations and contact re-detection rounds stay inside it and never advance time. */
export interface ClothNewtonSettings {
  /** Newton iterations per step (cap). */
  readonly iterations: number;
  /** PCG iterations per Newton iteration (cap). */
  readonly pcgIterations: number;
  /** PCG stops when r.z <= tol^2 r0.z0 (default 1e-3). */
  readonly pcgTolerance?: number;
  /** When a step is converged: 'tolerance' (default), |P g| <= residualTolerance |m g| with every vertex within its own
   * floor and every dynamic body within residualTolerance (below f32's reach for most cloth: such a step runs to the
   * caps); 'floor', |g| within the f32 floor's norm, sum_v |g_v|^2 <= sum_v gFloor_v^2 (floor-report.ts), and every
   * dynamic body within residualTolerance or its own f32 floor (tests/cloth-floor-report-gpu.test.ts: the galleon
   * sails land within 0.3 mm of the capped step, from the same state, on 2 or 3 Newton iterations). */
  readonly stop?: "floor" | "tolerance";
  /** Newton stops when |g| <= tol |m g| over free vertices (default 1e-4; the 'tolerance' stop's, and the dynamic
   * bodies'). */
  readonly residualTolerance?: number;
  /** Newton also stops after an accepted step that moves no vertex faster than this (|alpha d_v| <= tol h, m/s;
   * default 0, off): the step's velocities are then settled to this tolerance. */
  readonly velocityTolerance_m_s?: number;
  /** Eisenstat-Walker forcing (choice 2, gamma 0.9, safeguarded): the PCG solve of Newton iteration n stops at
   * eta_n = 0.9 (|g_n| / |g_n-1|)^2 (in place of pcgTolerance), capped at this and floored at pcgTolerance; the first
   * iteration of a step solves to this. In [0, 1); default 0, off (pcgTolerance in every iteration). */
  readonly forcingMax?: number;
  /** The globalisation: 'off' (default), the Armijo line search on the PSD model in every iteration; 'hybrid', that line
   * search until two consecutive iterations of a step accept the full step, then Steihaug-Toint trust-region iterations
   * for the rest of the step, on the model with the membrane's stress term unclamped (its exact Hessian; contact's
   * terms and the preconditioner as in the line search), the trust region in the preconditioner's norm. */
  readonly trustRegion?: "off" | "hybrid";
  /** The projected-Newton active set with contact: 'on' (default), each iteration's direction projected off the
   * outward normals of the certificates binding the accepted trial (with the KKT release); 'off', no active set (the
   * projected line search alone). 'off' is the contact-gap ablation's (C1 RESULT 42) stage (i), not a scene setting. */
  readonly activeSet?: "on" | "off";
  /** The contact product H_c p of the PCG solve (and the trust region's model): 'off' (default), matrix-free, every
   * entry re-linearized in every product (ogcVertexContactHvLanes); 'factorized' or 'blocks', the same linearization
   * compiled once per Newton iteration into packed records the product streams through (gpu-newton-wgsl.ts,
   * nwLinBuild): 'factorized' six vec4 an entry (columns, both weight sets, wr Mn, wrl Mf), 'blocks' two vec4 a
   * partner term (the symmetric block and its column). The same operator to f32 rounding; an A/B switch. */
  readonly contactLinearization?: "off" | "factorized" | "blocks";
  /** vec4 records of the compiled contact pool per vertex (default 32, 512 B a vertex), authored from the scene's
   * measured demand (ClothGPUSolver.readContactLinearization). A row whose records do not fit keeps the matrix-free
   * product, so an undersized pool costs time, never the operator. */
  readonly contactLinearizationRecords?: number;
}

/**
 * The cloth method of a document. 'newton' (default): Newton-PCG with OGC contact inside the solve (its filter,
 * truncation and re-detection rounds). 'icloth': I-Cloth (Tang et al. 2018, ACM TOG 37(6) 204): implicit Euler with
 * proximity repulsion in the solve, then rounds of incremental continuous collision detection and a non-linear
 * (augmented-Lagrangian gradient-descent) impact-zone solve until the step is penetration-free. Any other value fails
 * when the document is built.
 */
export type ClothMethod = "newton" | "icloth";
export const CLOTH_METHODS: readonly ClothMethod[] = ["newton", "icloth"];

/** Caps of I-Cloth's collision handling (decided on the GPU; the caps bound the encoded work, inside the one step). */
export interface ClothIClothSettings {
  /** Detection + impact-zone rounds per step (cap; default CLOTH_ICLOTH_DEFAULTS.rounds). */
  readonly rounds?: number;
  /** Gradient-descent iterations per impact-zone solve (cap; the paper's 100). */
  readonly impactIterations?: number;
}
/** The paper's caps: 100 gradient-descent iterations a solve; its benchmarks resolve in a few rounds (Fig. 9). */
export const CLOTH_ICLOTH_DEFAULTS = Object.freeze({ rounds: 8, impactIterations: 100 });

/** Per-scene solver authoring. The cloth takes exactly one implicit step per
 * advance, at the frame/fluid dt: there is no substepping of any kind; the
 * Newton and PCG caps are the only budget. */
export interface ClothSolverSettings {
  /** The cloth method (default 'newton'). */
  readonly method?: ClothMethod;
  /** I-Cloth's collision caps; read only by method 'icloth'. */
  readonly icloth?: ClothIClothSettings;
  /** Validated live optimizations (viewport default on). False restores the original defaults. */
  readonly optimizations?: boolean;
  readonly contactBroadphase?: 'grid' | 'bvh' | 'cached-grid';
  readonly contactVertexEvaluation?: 'direct' | 'staged' | 'packet';
  readonly contactConflictReuse?: 'off' | 'cloth' | 'all';
  /** Conservative solid face candidates reused during mandatory collision rescue. */
  readonly contactSolidCandidateReuse?: boolean;
  readonly lazyLineSearch?: boolean;
  readonly contactEdgeEvaluation?: 'directed' | 'unique' | 'pruned' | 'staged' | 'packet';
  readonly contactBvhLeafSize?: 2 | 4 | 8 | 16;
  readonly contactSeparationCulling?: boolean;
  readonly multigrid?: boolean;
  /** BDF2 by default: implicit Euler visibly damps a swing at 1/60 s. */
  readonly integrator?: ClothIntegrator;
  /** Newton-PCG caps and tolerances (default CLOTH_NEWTON_SCENE_DEFAULTS in system.ts). */
  readonly newton?: ClothNewtonSettings;
  /** Coulomb friction of cloth on cloth (self contact); omitted means frictionless. */
  readonly selfFriction?: number;
  /** Coulomb friction of this cloth on the scene's authored box fills (the container shell stays frictionless). Omitted:
   * the scene family authors it (lib/cloth/contact/scene-solids.ts), and a box fill nobody authored fails the build. */
  readonly solidFriction?: number;
  /**
   * INTERIM (demand bug, C2; to be removed with the relative-motion pair test): the plane records per
   * vertex the contact line-search filter may hold for its projected arc, authored from the scene's
   * measured peak (default 16). Past it the filter holds the vertex where it is and reports
   * planeRecordOverflow, which is how 16 per vertex left the free-fall sheet in the air (ca462bbb).
   */
  readonly contactPlaneRecordsPerVertex?: number;
  /**
   * The metric of the contact filter's trial projection: 'off' (default) the exact Euclidean projection onto the
   * certificates, 'hvv' Newton's own vertex block H_vv (the half-spaces in that metric, then the radial exit keeping
   * the balls; ogc-wgsl.ts OGC_PROJECT_METRIC_WGSL).
   */
  readonly contactProjectionMetric?: 'off' | 'hvv';
  /**
   * Least-shift redos of a step's mandatory contact round before the certified fail-safe (1-8; default 8, the
   * engine's OGC_REDO_ROUNDS). Fewer rounds launch fewer redo slots every step; a step without a conflict is
   * bit-identical, a conflicting one reaches the held fail-safe sooner (within tolerance, never a weaker certificate).
   */
  readonly contactRedoRounds?: number;
  /**
   * Diagnosis only: 'mandatory' freezes each step's contact set after its mandatory round (no re-detection, levelled
   * or fallback round: the pair set and every vertex's entries hold for all its Newton iterations; ogc-detector.ts
   * contactFreeze). 'off' (default): unchanged.
   */
  readonly contactFreeze?: 'off' | 'mandatory';
  /**
   * Diagnosis only, and only with contactFreeze 'mandatory': 'off' drops the trial projection's travel bounds (the
   * round's cap, the solid pieces' balls), keeping its half-spaces. 'on' (default): unchanged.
   */
  readonly contactTravelBound?: 'on' | 'off';
}

/** A solid the cloth would meet that the scene cannot carry yet (a moving
 * solid needs a scene rigid body with a prescribed pose and cloth contact
 * against it: lane C2, M6). The cloth system halts with an explicit failure
 * before its clock passes `start_s`; it never runs on without the solid. */
export interface ClothPendingSolid {
  readonly id: string;
  /** Scene time up to which the cloth runs correctly without it. */
  readonly start_s: number;
}

export interface ClothDocument {
  readonly schemaVersion: "2.0.0";
  readonly id: string;
  readonly geometry: ClothGeometryReference;
  readonly materials: readonly ClothMaterial[];
  readonly scripts?: readonly ClothAttachmentScript[];
  readonly solver?: ClothSolverSettings;
  readonly pendingSolids?: readonly ClothPendingSolid[];
  /** Vertices held by rigid bodies of the interactive world (`ClothBodyAttachment`). */
  readonly attachments?: readonly ClothBodyAttachment[];
}

/**
 * A mouse grab of a region of one cloth document (the viewport's cloth-grab gesture, `ClothSystem.setGrab`). Each
 * listed vertex is pulled by an implicit spring, of stiffness weight x the vertex's reference stiffness, towards where it
 * was at the grab's first step plus `displacement_m`. Transient input: never saved, published or undone, and a
 * rebuild of the document (a cut, an undo) lets go.
 */
export interface ClothGrab {
  /** Names one press: a new id starts a grab (its anchors taken from the live pose), the same id moves it. A press
   *  starts at zero displacement, so a grab first seen displaced (pressed before this cloth system was built) is
   *  refused for the whole press rather than started mid-drag with a jump. */
  readonly id: number;
  readonly documentId: string;
  /** The topology the vertices index (`ClothSurfacePublication.topologyRevision`); a grab of another is refused. */
  readonly topologyRevision: number;
  readonly vertices: readonly number[];
  /** Spring weight per vertex, in (0, 1]: 1 at the grab point, falling to 0 at the region's edge. */
  readonly weights: readonly number[];
  /** Where the cursor holds the grab point, minus where the press picked it (world metres). */
  readonly displacement_m: ClothVector;
}

export interface ClothFrameIdentity {
  readonly generation: number;
  readonly tick: number;
  readonly topologyRevision: number;
  readonly time_s: number;
}

/** The accepted surface every consumer (render, picking, cuts, history)
 * reads. Positions are world metres. */
export interface ClothSurfacePublication extends ClothFrameIdentity {
  readonly documentId: string;
  readonly topology: ClothTopologyData;
  readonly positions_m: Float32Array | Float64Array;
  readonly velocities_m_s?: Float32Array | Float64Array;
  readonly solverState?: ClothSolverStateData;
}
