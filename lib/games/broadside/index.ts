/**
 * Broadside (lane B): two ships, one cove. Steer and trim sail, fire a broadside at the other ship; shots open holes
 * in its hull, the sea pours in through those below the waterline, and the ship that founders loses.
 * docs/plans/games/progress-lane-b.md has the physics probe, the gates and the open defects.
 */
import type { GameBundle } from "../kit";
import { GAMES_SHELF, gameDocument, gameEntity, roundKind, gameKitBundle } from "../kit";
import { createEmptyScene } from "../../core/empty-scene";
import type { SceneDescription } from "../../core/model";
import { solidVoxelEditsForScene, solidVoxelShellForScene } from "../../core/scene-lattice";
import { ARENA } from "./arena";
import { applyBroadsideLook, broadsidePresentation } from "./look";
import { broadsideSailDocuments } from "./sails";
import { BROADSIDE_KEYS, GALLEON, cannonBehavior, cannonRuntime, galleonHeading, helmBehavior, helmRuntime, hullBehavior, hullRuntime, shipKind, struckPort } from "./ship";

export * from "./ship";
export { ARENA } from "./arena";
export * from "./sails";
export { applyBroadsideLook, broadsidePresentation } from "./look";

export const BROADSIDE_SCENE_ID = "broadside";
/** Brick pools: the played round's measured peaks plus 25% (no runtime growth). Peaks (GPU, 2026-12-06, the laden
 * 1500 kg galleons riding 0.19 m deeper, 3.5 m cove, 1800 ticks of full sail, wheeling and a broadside every 4.5 s):
 * f 390, c 24, k 98, 30 765 particles (the deeper hulls' fine band; 23 470 unladen), no BULK16 record (b keeps 4 so a
 * deep pool latches nothing). */
export const BROADSIDE_POOLS = { f: 488, c: 30, b: 4, k: 125, particles: 38_460 } as const;

/** The intact galleon's rest height (its centre): released upright at its balance waterline (GALLEON.waterline_m). */
export function galleonRestY(waterline_m: number = ARENA.waterline_m): number {
  return waterline_m - GALLEON.waterline_m;
}

const plugins = [cannonBehavior, helmBehavior, hullBehavior, ...gameKitBundle.behaviors];
const ports = (type: string) => {
  const b = plugins.find(p => p.id === type);
  return b ? { inputs: (b.inputs ?? []).map(p => p.id), outputs: (b.outputs ?? []).map(p => p.id) } : undefined;
};

export function createBroadsideScene(): SceneDescription {
  const scene = createEmptyScene({ sceneId: BROADSIDE_SCENE_ID, extents_m: { x: ARENA.width_m, y: ARENA.height_m, z: ARENA.depth_m }, finestCellSize_m: ARENA.cell_m, environment: broadsidePresentation.environment });
  scene.systems = { ...scene.systems, fluid: true };
  // The empty scene authors its one-voxel shell for a closed top. Opening the top must take the lid away with it: left
  // behind, the lid sits at the arena's rim, below the galleons' mastheads, and the native world (whose static solid is
  // this shell) starts both ships wedged in it and pushes them out over the side walls.
  const edits = solidVoxelEditsForScene(scene);
  scene.container = { ...scene.container, fillFraction: ARENA.waterline_m / scene.container.height_m, top: "open", fluidWallMode: "free-slip" };
  scene.fluid = { ...scene.fluid, brickPools: BROADSIDE_POOLS };
  scene.solidVoxels = [...solidVoxelShellForScene(scene), ...edits];
  scene.numerics.fixedDt_s = scene.numerics.maxDt_s = 1 / 60;
  scene.fluid = { ...scene.fluid, initialCondition: "tank-fill", density_kg_m3: 1000, dynamicViscosity_Pa_s: 0, surfaceTension_N_m: 0,
    initialVelocity_m_s: { x: 0, y: 0, z: 0 }, gravity_m_s2: { x: 0, y: -9.81, z: 0 } };
  applyBroadsideLook(scene);
  const y = galleonRestY();
  const ships = [
    // Jackdaw's bow points along +x (the galleon's keel is its body z: a quarter turn about y).
    gameEntity(shipKind, "jackdaw", { position_m: { x: -2.2, y, z: -2.2 }, orientation: galleonHeading(0) },
      { player: "1", name: "Jackdaw", enemy: "kestrel", waterline_m: ARENA.waterline_m }, "Jackdaw"),
    // Kestrel sails the other way: half a turn about y, so the two broadsides face across the cove.
    gameEntity(shipKind, "kestrel", { position_m: { x: 2.2, y, z: 2.2 }, orientation: galleonHeading(Math.PI) },
      { player: "2", name: "Kestrel", enemy: "jackdaw", waterline_m: ARENA.waterline_m }, "Kestrel"),
  ];
  const round = gameEntity(roundKind, "round", { x: 0, y: ARENA.height_m - .3, z: 0 }, {
    title: "Broadside",
    intro: "Two ships, one cove. Hoist sail, bring your guns to bear and fire: holes below the waterline let the sea in. The ship that founders loses.",
    controls: `#Player 1 · Jackdaw | ${BROADSIDE_KEYS[1].legend} | #Player 2 · Kestrel | ${BROADSIDE_KEYS[2].legend}`,
    durationS: 0, target: 0, win: "score", won: "Victory!", lost: "",
  });
  // Each hull's strike reaches both ships' helms and guns (play stops) and the other ship's hull (it can no longer lose).
  const struck = ships.flatMap(from => ships.flatMap(to => ["helm", "cannon", "hull"].filter(behavior => behavior !== "hull" || to.id !== from.id)
    .map(behavior => ({ id: `${from.id}.hull.struck.${to.id}.${behavior}`, source: { entity: from.id, behavior: "hull", port: struckPort.id }, target: { entity: to.id, behavior, port: struckPort.id } }))));
  scene.interaction = gameDocument([round, ...ships], ports, struck);
  // Each galleon's two courses are one cloth document (sails.ts), held by its yards and sheets. The pair runs as one
  // batch and stops Newton within the f32 floor: about 5.6 ms of step (lane N 7a915fa3; the user accepted Broadside at
  // about 27 fps with sails, 2026-12-07). They meet the other galleon through its C1 contact field (3cbad6c6).
  scene.cloth = broadsideSailDocuments(scene);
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
    audience: "explore", shelf: GAMES_SHELF, ...broadsidePresentation,
    build: createBroadsideScene,
    methodProfile: { methodId: "uniform-narrow-band-flip", quality: "balanced", overrides: { rigidCoupling: "on" } },
  }],
};
