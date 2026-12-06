import { cloneScene, defaultScene, type RigidBodyDescription, type SceneDescription } from "../../../core/model";
import { solidVoxelShellForScene } from "../../../core/scene-lattice";
import { studioStageSceneryGraph } from "../../../core/studio-stage-scene";
import type { SolidBoxCut } from "../../../core/solid-cuts";
import { GALLEON } from "../ship";

/** The probe tank's still water depth: the arena's sea (ARENA.waterline_m), so a flooded laden galleon goes under
 * clear of the floor as it does in the cove. */
export const GALLEON_PROBE_WATER_M = 1.25;
/** The galleon's centre, released upright at its balance waterline (GALLEON.waterline_m) over the still water. */
export function galleonProbeRestY(): number { return GALLEON_PROBE_WATER_M - GALLEON.waterline_m; }
/** A 0.3 m cube through the port (+x) side below the waterline, amidships: opens the wall from 0.28 m below the
 * waterline to its level (the lower hold's floor is 0.19 m below it). */
export function galleonProbeHole(): SolidBoxCut {
  return { center_m: { x: 0.4, y: GALLEON.waterline_m - 0.17, z: 0.2 }, halfExtents_m: { x: 0.15, y: 0.15, z: 0.15 }, orientation: { w: 1, x: 0, y: 0, z: 0 } };
}

/**
 * One galleon in a 3 x 1.75 x 6 m tank of 1.25 m still water at Broadside's h = 12.5 cm, on the brick engine: the
 * sampled-volume body exactly as Broadside's ships reach the fluid (GALLEON's spec and density, no proxy: the fluid
 * reads the geometry). Released at its balance waterline with a dry hold (initialBodyEnvelopeDistance); nothing is
 * scripted. Holed, the breach is a body-local cut the fluid opens like a shot's.
 */
export function createGalleonProbeScene(holed: boolean): SceneDescription {
  const scene = cloneScene(defaultScene);
  scene.sceneId = holed ? "broadside-galleon-holed" : "broadside-galleon-intact";
  scene.duration_s = 6;
  scene.container = { width_m: 3, height_m: 1.75, depth_m: 6, fillFraction: GALLEON_PROBE_WATER_M / 1.75, top: "open", fluidWallMode: "free-slip" };
  scene.voxelDomain = { finestCellSize_m: .125, brickSize_cells: 8 };
  scene.nominalResolution = { length_m: .125 };
  scene.solidVoxels = [...solidVoxelShellForScene(scene)];
  delete scene.terrain;
  scene.fluid = { density_kg_m3: 1000, dynamicViscosity_Pa_s: 0, surfaceTension_N_m: 0,
    optics: { indexOfRefraction: 1.333, absorption_mInv: [.22, .055, .035], roughness: .04 },
    gravity_m_s2: { x: 0, y: -9.81, z: 0 }, initialCondition: "tank-fill", initialVelocity_m_s: { x: 0, y: 0, z: 0 } };
  scene.numerics.fixedDt_s = scene.numerics.maxDt_s = 1 / 60;
  const zero = () => ({ x: 0, y: 0, z: 0 });
  // The bow (+z) toward +z, the hull centred in the tank's length (stern -1.6 m, bowsprit +2.8 m about the centre).
  const galleon: RigidBodyDescription = { id: "probe-galleon", name: "Probe galleon", shape: "sampled-volume", sampledVolume: GALLEON.spec,
    motion: "dynamic", dimensions_m: { x: 1, y: 1, z: 1 }, density_kg_m3: GALLEON.density_kg_m3,
    position_m: { x: 0, y: galleonProbeRestY(), z: -0.5 }, orientation: { w: 1, x: 0, y: 0, z: 0 },
    linearVelocity_m_s: zero(), angularVelocity_rad_s: zero(), restitution: .05, friction: .4,
    cuts: holed ? [galleonProbeHole()] : [] };
  scene.rigidBodies = [galleon];
  const stage = studioStageSceneryGraph(scene);
  scene.scenery = { ...stage, nodes: stage.nodes.filter(node => node.kind === "room-shell" || node.id === "stage/floor") };
  scene.surfaceStyle = "smooth";
  scene.fluid.brickPools = GALLEON_PROBE_POOLS;
  return scene;
}

/** Authored from the probe's measured peaks with at least 25% margin (galleon-flood.test.ts logs them and fails past
 * 80%): 2026-12-06, laden galleon in 1.25 m of water, intact 120 / holed 600 steps at h 12.5 cm peaked at f 84, c 12,
 * b 0, k 50, particles 15 720. Pools never grow at runtime, and an overflow latches FAIL_POOL. */
export const GALLEON_PROBE_POOLS = { f: 128, c: 16, b: 4, k: 64, particles: 20_480 };
