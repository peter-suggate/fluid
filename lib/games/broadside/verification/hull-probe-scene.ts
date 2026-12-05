import { cloneScene, defaultScene, type RigidBodyDescription, type SceneDescription } from "../../../core/model";
import { solidVoxelShellForScene } from "../../../core/scene-lattice";
import { studioStageSceneryGraph } from "../../../core/studio-stage-scene";
import type { SolidBoxCut } from "../../../core/solid-cuts";
import { cutMassProperties } from "../../../core/cut-mass";

/** Body-local probe hull: a free box minus its sealed hold, walls two cells thick at h = 5 cm. */
export const PROBE_HULL = {
  size_m: { x: 1.6, y: .5, z: .8 },
  hold: { center_m: { x: 0, y: 0, z: 0 }, halfExtents_m: { x: .7, y: .2, z: .3 }, orientation: { w: 1, x: 0, y: 0, z: 0 } } satisfies SolidBoxCut,
  density_kg_m3: 1300,
  /** Through the +z wall, below the intact waterline (local y ≈ +0.06). */
  hole: { center_m: { x: 0, y: -.1, z: .35 }, halfExtents_m: { x: .15, y: .08, z: .1 }, orientation: { w: 1, x: 0, y: 0, z: 0 } } satisfies SolidBoxCut,
} as const;
export const PROBE_WATER_M = .6;
/** The intact hull's hydrostatic rest height (its centre): draft = mass / (rho_water * waterplane area). */
export function probeRestY(): number {
  const { size_m: d, hold, density_kg_m3 } = PROBE_HULL;
  return PROBE_WATER_M - cutMassProperties("box", d, density_kg_m3, [hold]).mass_kg / (1000 * d.x * d.z) + d.y / 2;
}

/**
 * One box hull, one hole: a 4 x 1.2 x 2.4 m tank at h = 5 cm, the hull released
 * at its intact hydrostatic rest with a dry hold (a free cut body's uncut box
 * displaces the initial liquid: initialBodyEnvelopeDistance). Nothing is
 * scripted: the pressure solve floats it, and a breached hold takes on water
 * through the cut and sinks it.
 */
export function createHullProbeScene(holed: boolean): SceneDescription {
  const scene = cloneScene(defaultScene);
  scene.sceneId = holed ? "broadside-probe-holed" : "broadside-probe-intact";
  scene.duration_s = 6;
  scene.container = { width_m: 4, height_m: 1.2, depth_m: 2.4, fillFraction: PROBE_WATER_M / 1.2, top: "open", fluidWallMode: "free-slip" };
  scene.voxelDomain = { finestCellSize_m: .05, brickSize_cells: 8 };
  scene.nominalResolution = { length_m: .05 };
  scene.solidVoxels = [...solidVoxelShellForScene(scene)];
  delete scene.terrain;
  scene.fluid = { density_kg_m3: 1000, dynamicViscosity_Pa_s: 0, surfaceTension_N_m: 0,
    optics: { indexOfRefraction: 1.333, absorption_mInv: [.22, .055, .035], roughness: .04 },
    gravity_m_s2: { x: 0, y: -9.81, z: 0 }, initialCondition: "tank-fill", initialVelocity_m_s: { x: 0, y: 0, z: 0 } };
  scene.numerics.fixedDt_s = scene.numerics.maxDt_s = 1 / 60;
  const zero = () => ({ x: 0, y: 0, z: 0 });
  const hull: RigidBodyDescription = { id: "probe-hull", name: "Probe hull", shape: "box", motion: "dynamic",
    dimensions_m: { ...PROBE_HULL.size_m }, density_kg_m3: PROBE_HULL.density_kg_m3,
    position_m: { x: 0, y: probeRestY(), z: 0 }, orientation: { w: 1, x: 0, y: 0, z: 0 },
    linearVelocity_m_s: zero(), angularVelocity_rad_s: zero(), restitution: .05, friction: .4,
    cuts: holed ? [PROBE_HULL.hold, PROBE_HULL.hole] : [PROBE_HULL.hold] };
  scene.rigidBodies = [hull];
  const stage = studioStageSceneryGraph(scene);
  scene.scenery = { ...stage, nodes: stage.nodes.filter(node => node.kind === "room-shell" || node.id === "stage/floor") };
  scene.surfaceStyle = "smooth";
  // Well past the measured peaks (F 306, C 24, K 72 over a dropped solid box): the probe measures physics, not pools.
  scene.fluid.brickPools = { f: 600, c: 32, b: 16, k: 300, particles: 600_000 };
  return scene;
}
