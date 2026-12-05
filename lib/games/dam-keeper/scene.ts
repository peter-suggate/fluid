/**
 * Dam Keeper's level, built from the Blender source (tools/blender/dam_keeper.py writes dam-keeper.generated.json):
 * voxel terrain operations become solidVoxels patches (the reservoir bed, the stone dam, the meadow, the village
 * terrace, the hills), the props become editable scenery nodes, and the markers place the reservoir's water, the river
 * inlet, the leak band, the village flood sensor, Bub and the sandbags. Everything the level does is its entities:
 * the round, the river gate (its waves), the leaks, Bub, the sandbags and the flood sensor.
 */
import data from "./dam-keeper.generated.json";
import { createEmptyScene } from "../../core/empty-scene";
import { studioStageSceneryGraph } from "../../core/studio-stage-scene";
import type { SceneDescription, Vec3 } from "../../core/model";
import { solidVoxelShellForScene } from "../../core/scene-lattice";
import { VOXEL_MATERIAL_IDS } from "../../core/voxel-scene";
import type { Connection, EntityRecord } from "../../interaction/contracts";
import { fluidGateKind, gameDocument, gameEntity, gameKitBundle, roundKind, volumeSensorKind } from "../kit";
import { canalSceneryNode, canalTerrainPatches } from "../canal-digger/scene";
import { damBehaviors } from "./plugins";
import { keeperKind } from "./keeper";
import { leaksKind } from "./leaks";
import { sandbagKind, sandbagMass } from "./sandbag";

export const DAM_KEEPER_SCENE_ID = "dam-keeper";
export const DAM_CONTROLS = "W/S: Walk | A/D: Turn | Left click: Patch | Right click: Throw sandbag | Middle drag: Look";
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
  readonly parts: readonly Parameters<typeof canalSceneryNode>[0][]; readonly markers: Markers };

const v = (t: Triple): Vec3 => ({ x: t[0], y: t[1], z: t[2] });
const centre = (b: Box): Vec3 => ({ x: (b.min[0] + b.max[0]) / 2, y: (b.min[1] + b.max[1]) / 2, z: (b.min[2] + b.max[2]) / 2 });
const size = (b: Box) => ({ width: b.max[0] - b.min[0], height: b.max[1] - b.min[1], depth: b.max[2] - b.min[2] });

export function createDamKeeperScene(): SceneDescription {
  const [x, y, z] = source.extents_m, m = source.markers;
  const scene = createEmptyScene({ sceneId: DAM_KEEPER_SCENE_ID, extents_m: { x, y, z }, finestCellSize_m: source.cell_m, environment: "garden" });
  scene.duration_s = ROUND_S + 10;
  scene.systems = { ...scene.systems, fluid: true };
  scene.container = { ...scene.container, top: "open", fillFraction: 0 };
  scene.numerics.fixedDt_s = scene.numerics.maxDt_s = 1 / 60;
  scene.fluid = { ...scene.fluid, initialCondition: "tank-fill", surfaceTension_N_m: 0, dynamicViscosity_Pa_s: 0,
    optics: { indexOfRefraction: 1.333, absorption_mInv: [0.35, 0.1, 0.07], roughness: 0.04 },
    initialLiquidVolumes: [{ shape: "box", min_m: v(m.water.min), max_m: v(m.water.max) }],
    // The river: authored on for the whole round (the brick engine sizes its nozzle at build); the gate entity
    // switches it in waves.
    inflow: { center_m: v(m.inlet.center), radius_m: m.inlet.radius, length_m: 0.05, velocity_m_s: v(m.inlet.velocity),
      start_s: 0, end_s: ROUND_S + 10, ramp_s: 0.5, enabled: true } };
  delete scene.terrain;
  scene.solidVoxels = [...solidVoxelShellForScene(scene), ...canalTerrainPatches(scene, source.terrain)];
  const stage = studioStageSceneryGraph(scene);
  scene.scenery = { ...stage, nodes: [...stage.nodes.filter(node => node.kind === "room-shell" || node.id === "stage/floor"),
    ...source.parts.map((part, i) => ({ ...canalSceneryNode(part, i), id: `dam/${i}`, group: `dam/${part.name}` }))] };
  scene.surfaceStyle = "smooth";
  scene.lighting = {
    directional: { direction: [-0.45, 0.8, 0.4], colorLinear: [1, 0.88, 0.72], intensity: 3.0 },
    environment: { diffuseScale: 1, specularScale: 1, lowerRadianceLinear: [0.3, 0.27, 0.21], upperRadianceLinear: [0.6, 0.76, 1.0], accentRadianceLinear: [0.9, 0.72, 0.5] },
    grade: { toneCurve: "agx", exposure: 1.05, whiteBalance: [1.02, 1, 0.97] },
  };

  const bagIds = m.sandbags.p.map((_, i) => `sandbag-${i + 1}`), [bx, by, bz] = m.sandbags.size;
  const bag = { length: bx, height: by, width: bz, density: 1600 };
  const L = m.leaks;
  const entities: EntityRecord[] = [
    gameEntity(roundKind, "round", { x: 0, y: y - 0.2, z: 0 }, { title: "Dam Keeper", controls: DAM_CONTROLS, durationS: ROUND_S, win: "survive",
      intro: "The river is rising in waves and the old dam is springing leaks. Walk Bub to each leak and patch it, or throw a sandbag over its mouth. Keep the village dry until the river calms.",
      won: "The river has calmed and the village is dry. Well kept!", lost: "The village is flooded." }, "Round"),
    gameEntity(fluidGateKind, "river", v(m.inlet.center), { onS: 10, pauseS: 12, pauseScale: 0.8, minPauseS: 4 }, "River gate"),
    gameEntity(leaksKind, "leaks", centre(m.dam), { xMin: L.xMin, xMax: L.xMax, yMin: L.yMin, yMax: L.yMax, zMin: L.zMin, zMax: L.zMax, size: L.size,
      cell: source.cell_m, avoidZ: L.avoidZ.map(([a, b]) => `${a},${b}`).join(";"), seed: 7, bags: bagIds.join(","), bagLength: bx, bagHeight: by, bagWidth: bz }, "Dam leaks"),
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
