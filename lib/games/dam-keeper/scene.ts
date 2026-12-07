/**
 * Dam Keeper's level, built from the Blender source (tools/blender/dam_keeper.py writes dam-keeper.generated.json):
 * voxel terrain operations become solidVoxels patches (the reservoir bed, the stone dam, the meadow, the village
 * terrace, the hills), and the markers place the reservoir's water, the river
 * inlet, the leak band, the village flood sensor, Bub and the sandbags. Everything the level does is its entities:
 * the round, the river gate (its waves), the leaks, Bub, the sandbags and the flood sensor. The look (scenery,
 * lighting, surface style, water optics, camera) is look.ts's.
 */
import data from "./dam-keeper.generated.json";
import { createEmptyScene } from "../../core/empty-scene";
import type { SceneDescription, Vec3 } from "../../core/model";
import { sceneLatticeDimensions, solidVoxelShellForScene } from "../../core/scene-lattice";
import { solidVoxelPatchesKey } from "../../core/solid-world";
import { VOXEL_MATERIAL_IDS } from "../../core/voxel-scene";
import type { Connection, EntityRecord } from "../../interaction/contracts";
import { fluidGateKind, gameDocument, gameEntity, gameKitBundle, roundKind, volumeSensorKind } from "../kit";
import { canalTerrainPatches } from "../canal-digger/scene";
import { applyDamLook, damPresentation } from "./look";
import { damBehaviors } from "./plugins";
import { keeperKind } from "./keeper";
import { leaksKind } from "./leaks";
import { sandbagKind, sandbagMass } from "./sandbag";

export const DAM_KEEPER_SCENE_ID = "dam-keeper";
export const DAM_CONTROLS = "WASD/Arrows: Walk | Click: Patch a leak | Right-click: Throw a sandbag";
const ROUND_S = 120;

type Triple = readonly [number, number, number];
interface Box { readonly min: Triple; readonly max: Triple }
interface Markers {
  readonly inlet: { readonly center: Triple; readonly radius: number; readonly velocity: Triple };
  readonly water: Box;
  readonly village: Box;
  readonly dam: Box;
  readonly leaks: { readonly xMin: number; readonly xMax: number; readonly yMin: number; readonly yMax: number; readonly zMin: number; readonly zMax: number; readonly size: number; readonly avoidZ: readonly (readonly [number, number])[] };
  readonly bub: { readonly p: Triple };
  readonly sandbags: { readonly p: readonly Triple[]; readonly size: Triple };
}
const source = data as unknown as { readonly cell_m: number; readonly extents_m: Triple; readonly terrain: Parameters<typeof canalTerrainPatches>[1];
  readonly markers: Markers };

const v = (t: Triple): Vec3 => ({ x: t[0], y: t[1], z: t[2] });
const centre = (b: Box): Vec3 => ({ x: (b.min[0] + b.max[0]) / 2, y: (b.min[1] + b.max[1]) / 2, z: (b.min[2] + b.max[2]) / 2 });
const size = (b: Box) => ({ width: b.max[0] - b.min[0], height: b.max[1] - b.min[1], depth: b.max[2] - b.min[2] });

export function createDamKeeperScene(): SceneDescription {
  const [x, y, z] = source.extents_m, m = source.markers;
  const scene = createEmptyScene({ sceneId: DAM_KEEPER_SCENE_ID, extents_m: { x, y, z }, finestCellSize_m: source.cell_m, environment: damPresentation.environment });
  scene.duration_s = ROUND_S + 10;
  scene.systems = { ...scene.systems, fluid: true };
  scene.container = { ...scene.container, top: "open", fillFraction: 0 };
  scene.numerics.fixedDt_s = scene.numerics.maxDt_s = 1 / 60;
  scene.fluid = { ...scene.fluid, initialCondition: "tank-fill", surfaceTension_N_m: 0, dynamicViscosity_Pa_s: 0,
    initialLiquidVolumes: [{ shape: "box", min_m: v(m.water.min), max_m: v(m.water.max) }],
    // The river: authored on for the whole round (the brick engine sizes its nozzle at build); the gate entity
    // switches it in waves.
    inflow: { center_m: v(m.inlet.center), radius_m: m.inlet.radius, length_m: 0.05, velocity_m_s: v(m.inlet.velocity),
      start_s: 0, end_s: ROUND_S + 10, ramp_s: 0.5, enabled: true },
    // Brick pools, authored from the worst measured peak plus 25% (GPU, c74c75c45, 2026-12-08): the unplayed round, every
    // leak left open, the village floods at 13 s and the river runs on behind the result card (the HUD does not pause an
    // ended round) to the end of the inflow, 8000 ticks: f 229, c 16, 25777 particles, k 121. The scripted win peaks
    // lower (f ~210, ~8.3k particles). No round used a BULK16 record (b 0); b keeps 4 so a deep pool latches nothing.
    // K is not a peak: a live leak or patch must fit every brick the voxels cut (brickStaticCutBricks, 401, unchanged
    // by the round's edits) plus the engine's BRICK_STATIC_EDIT_K (64). No runtime growth: a pool exceeded latches
    // FAIL.POOL_F / POOL_C / POOL_B / POOL_K or FAIL.PARTICLES and the engine refuses further steps with that failure.
    brickPools: { f: 287, c: 20, b: 4, k: 465, particles: 32222 } };
  delete scene.terrain;
  // The authored valley and dam lead the patches and are published as a voxel-collision boundary (the galleons' and
  // Duck Net's rule): the fluid, Bub and the sandbags meet these voxels and the leaks and patches edit them, while the
  // boundary lets look.ts draw the masonry over them in place of the voxel bed (a leak clear cuts both). The boundary's
  // field is empty; its dimensions are the lattice's rounded up to whole bricks of 8. The shell follows.
  const terrain = canalTerrainPatches(scene, source.terrain), cells = sceneLatticeDimensions(scene), ceil8 = (n: number) => Math.ceil(n / 8) * 8;
  scene.solidVoxels = [...terrain, ...solidVoxelShellForScene(scene)];
  scene.solidBoundary = { version: 1, dimensions: [ceil8(cells[0]!), ceil8(cells[1]!), ceil8(cells[2]!)],
    cellSize_m: [source.cell_m, source.cell_m, source.cell_m], patchesKey: solidVoxelPatchesKey(terrain),
    patchCount: terrain.length, collision: "voxels", bricks: [] };
  applyDamLook(scene);

  const bagIds = m.sandbags.p.map((_, i) => `sandbag-${i + 1}`), [bx, by, bz] = m.sandbags.size;
  const bag = { length: bx, height: by, width: bz, density: 1600 };
  const L = m.leaks;
  const entities: EntityRecord[] = [
    gameEntity(roundKind, "round", { x: 0, y: y - 0.2, z: 0 }, { title: "Dam Keeper", controls: DAM_CONTROLS, durationS: ROUND_S, win: "survive",
      intro: "The river is rising in waves and the old dam is springing leaks. Walk Bub to each leak and patch it, or throw a sandbag over its mouth. Keep the village dry until the river calms.",
      won: "The river has calmed and the village is dry. Well kept!", lost: "The village is flooded." }, "Round"),
    gameEntity(fluidGateKind, "river", v(m.inlet.center), { onS: 10, pauseS: 12, pauseScale: 0.8, minPauseS: 4 }, "River gate"),
    gameEntity(leaksKind, "leaks", centre(m.dam), { xMin: L.xMin, xMax: L.xMax, yMin: L.yMin, yMax: L.yMax, zMin: L.zMin, zMax: L.zMax, size: L.size,
      cell: source.cell_m, durationS: ROUND_S, avoidZ: L.avoidZ.map(([a, b]) => `${a},${b}`).join(";"), seed: 7, bags: bagIds.join(","), bagLength: bx, bagHeight: by, bagWidth: bz }, "Dam leaks"),
    gameEntity(keeperKind, "bub", v(m.bub.p), { bags: bagIds.join(","), bagMass_kg: Number(sandbagMass(bag).toFixed(4)), material: VOXEL_MATERIAL_IDS.terrain }, "Bub"),
    ...m.sandbags.p.map((p, i) => gameEntity(sandbagKind, bagIds[i]!, v(p), bag, "Sandbag")),
    gameEntity(volumeSensorKind, "village", centre(m.village), { label: "Village", role: "flood", ...size(m.village), target_m3: 0.01, points: 0, interval_s: 0.25 }, "Village"),
  ];
  // Bub's patches go to the leaks, which judge whether they seal one.
  const patch: Connection = { id: "bub.patch.leaks", source: { entity: "bub", behavior: "keeper", port: "patch" }, target: { entity: "leaks", behavior: "leaks", port: "patch" } };
  scene.interaction = gameDocument(entities, damPorts, [patch]);
  return scene;
}

/** Ports by behavior type, for gameDocument: this bundle's plugins and the kit's. */
export function damPorts(type: string) {
  const plugin = [...damBehaviors, ...gameKitBundle.behaviors].find(b => b.id === type);
  return plugin && { inputs: (plugin.inputs ?? []).map(p => p.id), outputs: (plugin.outputs ?? []).map(p => p.id) };
}
