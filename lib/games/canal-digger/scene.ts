/**
 * Canal Digger's levels, built from the Blender source (tools/blender/canal_digger.py writes
 * canal-digger.generated.json): voxel terrain operations become solidVoxels patches (the hillside the player digs),
 * and the markers place the spring, the wheel, the beds, the stream, the boat and the dock. Everything a level does
 * is its entities: the digger, the round, the fluid gate, the sensors. The look (scenery, lighting, surface style,
 * water optics, camera) is look.ts's.
 */
import data from "./canal-digger.generated.json";
import { createEmptyScene } from "../../core/empty-scene";
import type { SceneDescription, Vec3 } from "../../core/model";
import { sceneLatticeDimensions, solidVoxelShellForScene } from "../../core/scene-lattice";
import { solidVoxelPatchesKey, type SolidWorldCoordinate, type SolidWorldVoxelPatch } from "../../core/solid-world";
import { VOXEL_MATERIAL_IDS } from "../../core/voxel-scene";
import type { EntityRecord } from "../../interaction/contracts";
import { fluidGateKind, gameDocument, gameEntity, gameKitBundle, goalZoneKind, roundKind, volumeSensorKind } from "../kit";
import { canalBehaviors } from "./plugins";
import { diggerKind } from "./digger";
import { wheelKind } from "./wheel";
import { boatKind } from "./boat";
import { applyCanalLook, canalPresentation } from "./look";

export const CANAL_DIGGER_LEVELS = [1, 2, 3] as const;
export type CanalLevel = typeof CANAL_DIGGER_LEVELS[number];
export const canalDiggerSceneId = (level: CanalLevel) => `canal-digger-${level}`;

type Triple = readonly [number, number, number];
interface TerrainOp { readonly op: "fill" | "clear"; readonly min: Triple; readonly max: Triple; readonly material?: "sandstone" | "kelp" | "terrain" }
interface Box { readonly min: Triple; readonly max: Triple }
interface Markers {
  readonly spring: { readonly center: Triple; readonly radius: number; readonly velocity: Triple };
  readonly stream: Box;
  readonly digArea: { readonly minX: number; readonly maxX: number; readonly minZ: number; readonly maxZ: number; readonly bedrockY: number };
  readonly beds?: readonly (Box & { readonly id: string; readonly label: string; readonly target_m3: number })[];
  readonly wheel?: { readonly p: Triple; readonly radius: number; readonly width: number };
  readonly boat?: { readonly p: Triple };
  readonly dock?: Box;
  /** Water standing at the start (level 3's spring pond, so its boat starts afloat). */
  readonly water?: Box;
}
interface Level { readonly number: number; readonly terrain: readonly TerrainOp[]; readonly markers: Markers }
const source = data as unknown as { readonly cell_m: number; readonly extents_m: Triple; readonly levels: readonly Level[] };

const v = (t: Triple): Vec3 => ({ x: t[0], y: t[1], z: t[2] });
const centre = (b: Box): Vec3 => ({ x: (b.min[0] + b.max[0]) / 2, y: (b.min[1] + b.max[1]) / 2, z: (b.min[2] + b.max[2]) / 2 });
const size = (b: Box) => ({ width: b.max[0] - b.min[0], height: b.max[1] - b.min[1], depth: b.max[2] - b.min[2] });

/** Per level: what the card says, how long it runs and what the player must do. */
const ROUNDS: Record<CanalLevel, { title: string; intro: string; durationS: number; next: string }> = {
  1: { title: "Canal Digger 1 · First furrow", durationS: 75, next: canalDiggerSceneId(2),
    intro: "The spring is filling its stone basin. Drag on the grass to dig a channel from the spring, between the flags, to the cabbage bed below. Fill the bed before time runs out." },
  2: { title: "Canal Digger 2 · Wheel and walls", durationS: 120, next: canalDiggerSceneId(3),
    intro: "An old ditch is wasting the spring into the stream (every 10 L there costs points). Wall it off, dig to the edge so the water turns the wheel, then lead the tailrace on to both beds." },
  3: { title: "Canal Digger 3 · Boat run", durationS: 120, next: "",
    intro: "Float the little boat from the spring pond to the dock at the far edge. Dig a canal wide and deep enough for it; the water leaving through the dock's sluice carries it along." },
};
/** Brick pools, authored from each level's measured peaks plus 25% (no runtime growth). The default rule sizes particles
 * for the liquid at build (1024 here), not for a spring that runs the whole round. Peaks (GPU, 2026-12-05) are the larger
 * of an unplayed round (the spring spills where it can) and the scripted win: L1 f 207, c 14, k 127, 12343 particles;
 * L2 f 267, c 16, 24377; L3 (spring r 0.08) f 271, c 14, 17104. No round used a BULK16 record (b 0); b keeps 4 so a deep pool latches nothing. K is not a
 * peak: a live edit must fit every brick the voxels cut (brickStaticCutBricks; every brick holding terrain counts, so
 * digs never raise it), 415 on each level, plus the engine's BRICK_STATIC_EDIT_K (64) for built walls. */
const CANAL_POOLS: Record<CanalLevel, NonNullable<SceneDescription["fluid"]["brickPools"]>> = {
  1: { f: 259, c: 18, b: 4, k: 479, particles: 15429 },
  2: { f: 334, c: 20, b: 4, k: 479, particles: 30472 },
  3: { f: 339, c: 20, b: 4, k: 479, particles: 31290 },
};
const ceil8 = (n: number) => Math.ceil(n / 8) * 8;
export const CANAL_CONTROLS = "Left drag: Dig | Right drag: Build wall | Middle drag: Look";

/** Terrain operations in the scene's voxel frame (cells from the container's -x, floor, -z corner). */
export function canalTerrainPatches(scene: SceneDescription, ops: readonly TerrainOp[]): SolidWorldVoxelPatch[] {
  const h = scene.voxelDomain.finestCellSize_m, origin = [-scene.container.width_m / 2, 0, -scene.container.depth_m / 2];
  const cell = (t: Triple) => t.map((value, i) => Math.round((value - origin[i]!) / h)) as unknown as SolidWorldCoordinate;
  return ops.map(op => {
    const minimum = cell(op.min), maximumExclusive = cell(op.max);
    if (!minimum.every((m, i) => maximumExclusive[i]! > m)) throw new Error(`Canal Digger terrain op is empty: ${JSON.stringify(op)}`);
    if (op.op === "clear") return { operation: "clear", minimum, maximumExclusive };
    const materialId = VOXEL_MATERIAL_IDS[op.material ?? "sandstone"];
    if (!materialId) throw new Error(`Canal Digger terrain material ${op.material} is not a voxel material`);
    return { operation: "fill", minimum, maximumExclusive, materialId };
  });
}

export function createCanalDiggerScene(level: CanalLevel): SceneDescription {
  const authored = source.levels.find(l => l.number === level);
  if (!authored) throw new Error(`Canal Digger has no level ${level}`);
  const [x, y, z] = source.extents_m, m = authored.markers, round = ROUNDS[level];
  const scene = createEmptyScene({ sceneId: canalDiggerSceneId(level), extents_m: { x, y, z }, finestCellSize_m: source.cell_m, environment: canalPresentation.environment });
  scene.duration_s = round.durationS + 10;
  scene.systems = { ...scene.systems, fluid: true };
  scene.container = { ...scene.container, top: "open", fillFraction: 0 };
  scene.numerics.fixedDt_s = scene.numerics.maxDt_s = 1 / 60;
  scene.fluid = { ...scene.fluid, initialCondition: "tank-fill", surfaceTension_N_m: 0, dynamicViscosity_Pa_s: 0,
    // The spring: authored on for the whole round (the brick engine sizes its nozzle at build); the gate entity
    // switches it with the round.
    inflow: { center_m: v(m.spring.center), radius_m: m.spring.radius, length_m: 0.05, velocity_m_s: v(m.spring.velocity),
      start_s: 0, end_s: round.durationS + 10, ramp_s: 0.5, enabled: true },
    ...(m.water ? { initialLiquidVolumes: [{ shape: "box" as const, min_m: v(m.water.min), max_m: v(m.water.max) }] } : {}),
    brickPools: CANAL_POOLS[level] };
  delete scene.terrain;
  // The authored hillside leads the patches and is published as a voxel-collision boundary (the galleons' and Duck
  // Net's rule): the fluid, the bodies and the digger meet these voxels and every dig cuts them, while the boundary
  // lets look.ts draw the Blender finish over them in place of the voxel bed. The boundary's field is empty (no
  // bricks); its dimensions are the lattice's rounded up to whole bricks of 8. The shell follows (it is found by its
  // signature, not its place).
  const terrain = canalTerrainPatches(scene, authored.terrain), cells = sceneLatticeDimensions(scene);
  scene.solidVoxels = [...terrain, ...solidVoxelShellForScene(scene)];
  scene.solidBoundary = { version: 1, dimensions: [ceil8(cells[0]!), ceil8(cells[1]!), ceil8(cells[2]!)],
    cellSize_m: [source.cell_m, source.cell_m, source.cell_m], patchesKey: solidVoxelPatchesKey(terrain),
    patchCount: terrain.length, collision: "voxels", bricks: [] };
  applyCanalLook(scene, level);

  const entities: EntityRecord[] = [
    gameEntity(roundKind, "round", { x: 0, y: y - 0.2, z: 0 }, { title: round.title, intro: round.intro, controls: CANAL_CONTROLS,
      durationS: round.durationS, win: "objectives", next: round.next, won: level === 3 ? "The boat is home. Well dug!" : "The fields are watered!", lost: "The season is over." }, "Round"),
    gameEntity(diggerKind, "digger", { x: 0, y: y - 0.3, z: 0 }, { minX: m.digArea.minX, maxX: m.digArea.maxX, minZ: m.digArea.minZ, maxZ: m.digArea.maxZ,
      bedrockY: m.digArea.bedrockY, maxY: y - 0.1, digRadius: level === 3 ? 0.15 : 0.11, material: VOXEL_MATERIAL_IDS.terrain }, "Digger"),
    gameEntity(fluidGateKind, "spring", v(m.spring.center), {}, "Spring"),
  ];
  for (const bed of m.beds ?? []) entities.push(gameEntity(volumeSensorKind, bed.id, centre(bed), { label: bed.label, role: "goal", ...size(bed), target_m3: bed.target_m3, points: 100, interval_s: 0.25 }, bed.label));
  if (level !== 3) entities.push(gameEntity(volumeSensorKind, "stream", centre(m.stream), { label: "Stream", role: "penalty", ...size(m.stream), target_m3: 0.01, points: 10, interval_s: 0.25 }, "Stream"));
  // An undershot wheel's rim runs at about half the race's current (some 0.2–0.3 m/s here), so a turning 22 cm wheel
  // makes 0.9–1.3 rad/s: it counts as turning from 0.6 rad/s (6 rpm).
  if (m.wheel) entities.push(gameEntity(wheelKind, "wheel", v(m.wheel.p), { radius: m.wheel.radius, width: m.wheel.width, axis: "z", minSpeed: 0.6 }, "Water wheel"));
  if (m.boat) entities.push(gameEntity(boatKind, "boat", v(m.boat.p), {}, "Boat"));
  if (m.dock) entities.push(gameEntity(goalZoneKind, "dock", centre(m.dock), { label: "Boat docked", visitor: "boat", ...size(m.dock), points: 200 }, "Dock"));
  scene.interaction = gameDocument(entities, canalPorts);
  return scene;
}

/** Ports by behavior type, for gameDocument: this bundle's plugins and the kit's. */
export function canalPorts(type: string) {
  const plugin = [...canalBehaviors, ...gameKitBundle.behaviors].find(b => b.id === type);
  return plugin && { inputs: (plugin.inputs ?? []).map(p => p.id), outputs: (plugin.outputs ?? []).map(p => p.id) };
}
