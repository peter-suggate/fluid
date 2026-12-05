/**
 * Broadside (lane B): two ships, one cove. Steer and trim sail, fire a broadside at the other ship; shots open holes
 * in its hull, the sea pours in through those below the waterline, and the ship that founders loses.
 * docs/plans/games/progress-lane-b.md has the physics probe, the gates and the open defects.
 */
import type { GameBundle } from "../kit";
import { GAMES_SHELF, gameDocument, gameEntity, roundKind, gameKitBundle } from "../kit";
import { createEmptyScene } from "../../core/empty-scene";
import type { SceneDescription } from "../../core/model";
import { studioStageSceneryGraph } from "../../core/studio-stage-scene";
import { cutMassProperties } from "../../core/cut-mass";
import { BROADSIDE_KEYS, HULL, cannonBehavior, cannonRuntime, helmBehavior, helmRuntime, hullBehavior, hullHold, hullRuntime, shipKind } from "./ship";

export * from "./ship";

/** The cove: 12 x 9 m of sea 1.25 m deep at h = 12.5 cm (96 x 20 x 72 cells, a 2.5 m tall domain). */
export const ARENA = { width_m: 12, height_m: 2.5, depth_m: 9, waterline_m: 1.25, cell_m: .125 } as const;
export const BROADSIDE_SCENE_ID = "broadside";

/** The intact hull's rest height (its centre): its shell's mass over the sea's density and its waterplane. */
export function hullRestY(): number {
  const d = HULL.size_m, mass = cutMassProperties("box", d, HULL.density_kg_m3, [hullHold()]).mass_kg;
  return ARENA.waterline_m - mass / (1000 * d.x * d.z) + d.y / 2;
}

const plugins = [cannonBehavior, helmBehavior, hullBehavior, ...gameKitBundle.behaviors];
const ports = (type: string) => {
  const b = plugins.find(p => p.id === type);
  return b ? { inputs: (b.inputs ?? []).map(p => p.id), outputs: (b.outputs ?? []).map(p => p.id) } : undefined;
};

export function createBroadsideScene(): SceneDescription {
  const scene = createEmptyScene({ sceneId: BROADSIDE_SCENE_ID, extents_m: { x: ARENA.width_m, y: ARENA.height_m, z: ARENA.depth_m }, finestCellSize_m: ARENA.cell_m, environment: "stage" });
  scene.systems = { ...scene.systems, fluid: true };
  scene.container = { ...scene.container, fillFraction: ARENA.waterline_m / scene.container.height_m, top: "open", fluidWallMode: "free-slip" };
  scene.numerics.fixedDt_s = scene.numerics.maxDt_s = 1 / 60;
  scene.fluid = { ...scene.fluid, initialCondition: "tank-fill", density_kg_m3: 1000, dynamicViscosity_Pa_s: 0, surfaceTension_N_m: 0,
    initialVelocity_m_s: { x: 0, y: 0, z: 0 }, gravity_m_s2: { x: 0, y: -9.81, z: 0 },
    optics: { indexOfRefraction: 1.333, absorption_mInv: [.48, .16, .095], roughness: .055 } };
  const stage = studioStageSceneryGraph(scene);
  scene.scenery = { ...stage, nodes: stage.nodes.filter(node => node.kind === "room-shell" || node.id === "stage/floor") };
  scene.surfaceStyle = "smooth";
  const y = hullRestY();
  const ships = [
    gameEntity(shipKind, "jackdaw", { position_m: { x: -2.2, y, z: -2.2 }, orientation: { x: 0, y: 0, z: 0, w: 1 } },
      { player: "1", name: "Jackdaw", enemy: "kestrel", waterline_m: ARENA.waterline_m }, "Jackdaw"),
    // Kestrel sails the other way: half a turn about y, so the two broadsides face across the cove.
    gameEntity(shipKind, "kestrel", { position_m: { x: 2.2, y, z: 2.2 }, orientation: { x: 0, y: 1, z: 0, w: 0 } },
      { player: "2", name: "Kestrel", enemy: "jackdaw", waterline_m: ARENA.waterline_m }, "Kestrel"),
  ];
  const round = gameEntity(roundKind, "round", { x: 0, y: ARENA.height_m - .3, z: 0 }, {
    title: "Broadside",
    intro: "Two ships, one cove. Hoist sail, bring your guns to bear and fire: holes below the waterline let the sea in. The ship that founders loses.",
    controls: `Player 1: ${BROADSIDE_KEYS[1].label} | Player 2: ${BROADSIDE_KEYS[2].label}`,
    durationS: 0, target: 0, win: "score", won: "Victory!", lost: "",
  });
  scene.interaction = gameDocument([round, ...ships], ports);
  return scene;
}

export const broadsideBundle: GameBundle = {
  id: "broadside", label: "Broadside",
  entities: [shipKind],
  behaviors: [helmBehavior, cannonBehavior, hullBehavior],
  runtimes: [helmRuntime, cannonRuntime, hullRuntime],
  // A plain definition: lib/core/scenes.ts runs defineScene over game scenes (calling it here is an import cycle).
  scenes: [{
    id: BROADSIDE_SCENE_ID, name: "Broadside",
    blurb: "Two ships, two players, one cove. Cannon shots hole the hulls, the sea floods in through the breaches, and the ship that founders loses.",
    audience: "explore", shelf: GAMES_SHELF, environment: "stage",
    build: createBroadsideScene,
    camera: { target_m: { x: 0, y: ARENA.waterline_m, z: 0 }, distance_m: 15, elevation_rad: .6, azimuth_rad: .5 },
    methodProfile: { methodId: "uniform-narrow-band-flip", quality: "balanced", overrides: { rigidCoupling: "on" } },
  }],
};
