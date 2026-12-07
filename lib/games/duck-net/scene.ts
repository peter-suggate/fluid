/**
 * Duck Net's levels, built from the Blender source (tools/blender/duck_net.py writes duck-net.generated.json): voxel
 * terrain fills become solidVoxels patches (the creek bed, the banks, the weir lip, the plunge pool's boulders: every
 * solid the water, the bodies and the net meet), the t = 0 water is the creek and the plunge pool, and the markers place
 * the spring, the ducks, the basket, the falls and the net's reach. Everything visual (scenery, lighting, surface style,
 * water optics, camera) is look.ts, which the scenes agent owns; this file is the gameplay geometry.
 * Everything a level does is its entities: the net and its poles, the ducks, the basket, the falls, the round.
 * Plain functions and data: no scene definitions here (lib/core/scenes.ts shelves the bundle's).
 */
import data from "./duck-net.generated.json";
import { createEmptyScene } from "../../core/empty-scene";
import type { SceneDescription, Vec3 } from "../../core/model";
import { sceneLatticeDimensions, solidVoxelShellForScene } from "../../core/scene-lattice";
import { solidVoxelPatchesKey, type SolidWorldCoordinate, type SolidWorldVoxelPatch } from "../../core/solid-world";
import { VOXEL_MATERIAL_IDS } from "../../core/voxel-scene";
import type { EntityRecord, JsonObject } from "../../interaction/contracts";
import { gameDocument, gameEntity, gameKitBundle, roundKind } from "../kit";
import { duckNetBehaviors } from "./plugins";
import { NET_CONTROLS, netKind, poleKind } from "./net";
import { basketKind, duckKind, fallsKind, RACE_BASKET } from "./duck";
import woodland from "../../core/imported-assets/metadata/duck-net-woodland.json";
import { netClothDocument } from "./net-cloth";
import { applyDuckNetLook } from "./look";

export const DUCK_NET_LEVELS = [1, 2, 3] as const;
export type DuckNetLevel = typeof DUCK_NET_LEVELS[number];
export const duckNetSceneId = (level: DuckNetLevel) => `duck-net-${level}`;

type Triple = readonly [number, number, number];
interface TerrainOp { readonly op: "fill"; readonly min: Triple; readonly max: Triple; readonly material: "sandstone" | "kelp" | "terrain" }
interface Box { readonly min: Triple; readonly max: Triple }
interface Markers {
  readonly creek: { readonly bed: number; readonly water: number; readonly bank: number; readonly pool: number; readonly falls_x: number; readonly halfWidth: number };
  readonly falls: Box;
  readonly basket: Box;
  readonly spring: { readonly center: Triple; readonly radius: number };
  readonly net: { readonly minX: number; readonly maxX: number; readonly minZ: number; readonly maxZ: number; readonly home: readonly [number, number]; readonly waterY: number; readonly dipY: number; readonly carryY: number };
  readonly ducks: readonly { readonly id: string; readonly p: Triple; readonly yaw: number }[];
}
interface Level { readonly number: number; readonly terrain: readonly TerrainOp[]; readonly liquid: readonly Box[]; readonly markers: Markers }
const source = data as unknown as { readonly cell_m: number; readonly extents_m: Triple; readonly levels: readonly Level[] };

const v = (t: Triple): Vec3 => ({ x: t[0], y: t[1], z: t[2] });
const centre = (b: Box): Vec3 => ({ x: (b.min[0] + b.max[0]) / 2, y: (b.min[1] + b.max[1]) / 2, z: (b.min[2] + b.max[2]) / 2 });
const size = (b: Box) => ({ width: b.max[0] - b.min[0], height: b.max[1] - b.min[1], depth: b.max[2] - b.min[2] });

/** The net: poles along x, the cloth between them (its rest width wider than the hands hold the poles apart: the slack
 * is the trough). */
/**
 * The basket entity, where the scenes agent placed the woven basket (its woodland instance, which look.ts leaves out
 * of the scenery: the entity's body is the one basket).
 */
export function duckNetBasket(level: number, target: number): EntityRecord {
  const placed = woodland.instances.filter(i => i.asset === RACE_BASKET.asset && i.levels.includes(level));
  if (placed.length !== 1) throw new Error(`Duck Net level ${level} needs exactly one ${RACE_BASKET.asset} in the woodland, found ${placed.length}`);
  const [{ position: [x, y, z], yaw }] = placed as [typeof placed[number]];
  const e = gameEntity(basketKind, "basket", { x: x!, y: y!, z: z! }, { target }, "Basket");
  return { ...e, transform: { ...e.transform, orientation: { w: Math.cos(yaw / 2), x: 0, y: Math.sin(yaw / 2), z: 0 } } };
}

export const NET = { length_m: 0.45, width_m: 0.5, spread_m: 0.4, columns: 14, rows: 12 } as const;
/** A rock duck: the same duck in stone (it sinks, rolls along the bed and weighs the net down). */
export const ROCK_DUCK_DENSITY = 2400;

/**
 * Per level: what the card says, how long it runs, how many ducks win it, and its pace.
 * - `spring_L_s`: the spring's flux, welling up through its disc in the bed (scene.fluid.inflow). The creek leaves over
 *   the weir as a surface layer on a dead pool below the crest, so the ducks ride at about Q / (b head), which goes as
 *   Q^(1/3) (progress-lane-n.md, 2026-12-08). Its volume over the round is what the plunge pool rises by.
 * - `release`: the rubber ducks wait on the bank and are tossed into the spring in id order, the first at `first_s` and
 *   then one every `interval_s` (duck.ts `release_s`): the round's pacing knob (the rock ducks lie in the creek). Each crosses the net's reach in about
 *   5-10 s, so the interval keeps about two in reach at once on level 1.
 */
export const DUCK_NET_ROUNDS: Record<DuckNetLevel, { title: string; intro: string; durationS: number; target: number; next: string;
  spring_L_s: number; release: { first_s: number; interval_s: number } }> = {
  1: { title: "Duck Net 1 · Rubber duck race", durationS: 45, target: 3, next: duckNetSceneId(2), spring_L_s: 1.2, release: { first_s: 2, interval_s: 6 },
    intro: "The rubber ducks are racing for the waterfall! Hold the left button (or Space) to dip the net under a duck, let go to lift it, carry it over the basket on the bank and hold the right button (or Shift) to tip it in. Save 3 ducks." },
  2: { title: "Duck Net 2 · Rocks in the stream", durationS: 55, target: 4, next: duckNetSceneId(3), spring_L_s: 1.8, release: { first_s: 2, interval_s: 5 },
    intro: "Some of the ducks are stone. They sink, they drag the net down, and the basket does not want them (they cost points). A boulder splits the stream. Save 4 rubber ducks." },
  3: { title: "Duck Net 3 · Spring flood", durationS: 60, target: 5, next: "", spring_L_s: 2.6, release: { first_s: 2, interval_s: 4 },
    intro: "The spring is running fast and two boulders churn the creek. Turn the net with A and D to catch the ducks as they swing past. Save 5 rubber ducks before too many go over the falls." },
};
/** Brick pools, authored from played rounds (docs/plans/games/progress-lane-n.md): f and c from 2026-12-06's rounds, the
 * round's H.PEAK_* plus 25% (peaks f 221 / 224 / 232, c 16); particles from the bed spring and the staggered release
 * (2026-12-08: 12 drift and hunt rounds, the hunts played to scene.duration_s), the worst peak plus 25% (peaks 24826 /
 * 26130 / 29464 on levels 1-3; the spring's water keeps arriving until the round's end, so a round's peak is late). b
 * keeps 4 (no BULK16 record); k is not a run peak but the scene's static cut bricks + 64 (461 / 461 / 462,
 * brickSceneSetup's rule), so a live edit fits every brick the terrain voxels cut. t defaults to 2 f. No runtime growth. */
const DUCK_NET_POOLS: Record<DuckNetLevel, NonNullable<SceneDescription["fluid"]["brickPools"]>> = {
  1: { f: 277, c: 20, b: 4, k: 525, particles: 31033 },
  2: { f: 280, c: 20, b: 4, k: 525, particles: 32663 },
  3: { f: 290, c: 20, b: 4, k: 526, particles: 36830 },
};

/** Terrain fills in the scene's voxel frame (cells from the container's -x, floor, -z corner). Only fills: the cloth's
 * scene contact supports box fills. */
const ceil8 = (n: number) => Math.ceil(n / 8) * 8;

export function duckNetTerrainPatches(scene: SceneDescription, ops: readonly TerrainOp[]): SolidWorldVoxelPatch[] {
  const h = scene.voxelDomain.finestCellSize_m, origin = [-scene.container.width_m / 2, 0, -scene.container.depth_m / 2];
  const cell = (t: Triple) => t.map((value, i) => Math.round((value - origin[i]!) / h)) as unknown as SolidWorldCoordinate;
  return ops.map(op => {
    if (op.op !== "fill") throw new Error(`Duck Net terrain op ${String((op as { op: unknown }).op)} is not a fill`);
    const minimum = cell(op.min), maximumExclusive = cell(op.max);
    if (!minimum.every((m, i) => maximumExclusive[i]! > m)) throw new Error(`Duck Net terrain fill is empty: ${JSON.stringify(op)}`);
    const materialId = VOXEL_MATERIAL_IDS[op.material];
    if (!materialId) throw new Error(`Duck Net terrain material ${op.material} is not a voxel material`);
    return { operation: "fill", minimum, maximumExclusive, materialId };
  });
}

export function createDuckNetScene(level: DuckNetLevel): SceneDescription {
  const authored = source.levels.find(l => l.number === level);
  if (!authored) throw new Error(`Duck Net has no level ${level}`);
  const [x, y, z] = source.extents_m, m = authored.markers, round = DUCK_NET_ROUNDS[level];
  const scene = createEmptyScene({ sceneId: duckNetSceneId(level), extents_m: { x, y, z }, finestCellSize_m: source.cell_m, environment: "garden" });
  scene.duration_s = round.durationS + 10;
  scene.systems = { ...scene.systems, fluid: true };
  scene.container = { ...scene.container, top: "open", fillFraction: 0 };
  scene.numerics.fixedDt_s = scene.numerics.maxDt_s = 1 / 60;
  scene.fluid = { ...scene.fluid, initialCondition: "tank-fill", surfaceTension_N_m: 0, dynamicViscosity_Pa_s: 0,
    initialLiquidVolumes: authored.liquid.map(b => ({ shape: "box" as const, min_m: v(b.min), max_m: v(b.max) })),
    // The spring: it wells up through its disc in the bed at the level's flux, on for the round.
    inflow: duckNetSpring(m.spring, round.spring_L_s, round.durationS),
    brickPools: DUCK_NET_POOLS[level] };
  delete scene.terrain;
  // The authored terrain fills lead the patches and are published as a voxel-collision boundary (galleons' rule): the
  // fluid, the bodies and the net collide with these voxels and the editor cuts them, while the boundary lets look.ts
  // draw the Blender scenery over them in place of the voxel bed. The boundary's field is empty (no bricks); its
  // dimensions are the lattice's rounded up to whole bricks of 8, as a boundary's must be. The shell follows (it is
  // found by its signature, not its place).
  const terrain = duckNetTerrainPatches(scene, authored.terrain), cells = sceneLatticeDimensions(scene);
  scene.solidVoxels = [...terrain, ...solidVoxelShellForScene(scene)];
  scene.solidBoundary = { version: 1, dimensions: [ceil8(cells[0]!), ceil8(cells[1]!), ceil8(cells[2]!)],
    cellSize_m: [source.cell_m, source.cell_m, source.cell_m], patchesKey: solidVoxelPatchesKey(terrain),
    patchCount: terrain.length, collision: "voxels", bricks: [] };
  // Everything visual (scenery, lighting, surface style, the water's optics): look.ts, the scenes agent's.
  applyDuckNetLook(scene, level);

  // The net at home, carried; its poles hold its side edges.
  const n = m.net, home = { x: n.home[0], z: n.home[1] }, carry = n.carryY;
  const entities: EntityRecord[] = [
    gameEntity(roundKind, "round", { x: 0, y: y - 0.1, z: 0 }, { title: round.title, intro: round.intro, controls: NET_CONTROLS,
      durationS: round.durationS, win: "objectives", next: round.next, won: level === 3 ? "Every duck is home. Lovely netting!" : "The ducks are safe!", lost: "Out of time: too few ducks reached the basket." }, "Round"),
    gameEntity(poleKind, "pole-left", { x: home.x, y: carry, z: home.z - NET.width_m / 2 }, {}, "Left pole"),
    gameEntity(poleKind, "pole-right", { x: home.x, y: carry, z: home.z + NET.width_m / 2 }, {}, "Right pole"),
    gameEntity(netKind, "net", { x: home.x, y: carry + 0.1, z: home.z }, { spread: NET.spread_m, waterY: n.waterY, carryY: carry, dipY: n.dipY,
      minX: n.minX, maxX: n.maxX, minZ: n.minZ, maxZ: n.maxZ, homeX: home.x, homeZ: home.z, catchX: (n.minX + n.maxX) / 2, catchZ: 0, gravityY: scene.fluid.gravity_m_s2.y,
      // The basket is on the +z bank: the left (-z) pole rises on a tip and the right one drops, so the catch rolls out
      // over the right one, into the bowl. Lifting alone would need the netting pulled taut: it drags the poles together
      // and the catch lodges against the low pole, still in the net (2026-12-08 hunt rounds). The raised pole keeps the
      // netting inside the container (the cloth's solid field): carryY + tipLift under its height.
      tipPole: "left", tipLift: 0.1, tipDrop: 0.15 }, "Net"),
    duckNetBasket(level, round.target),
    gameEntity(fallsKind, "falls", centre(m.falls), { ...size(m.falls), maxLost: level === 1 ? 4 : 5 }, "Waterfall"),
  ];
  // The rubber ducks wait on the bank; each is tossed to land on the spring at its release (DUCK_NET_ROUNDS[level]
  // .release), in id order. The rock ducks lie in the creek from the start.
  const land: Vec3 = { x: m.spring.center[0], y: m.creek.water, z: DUCK_NET_LANDING_Z };
  let queued = 0;
  m.ducks.forEach(d => {
    const rock = d.id.startsWith("rock"), toss = duckNetToss(v(d.p), land, scene.fluid.gravity_m_s2.y);
    const release: JsonObject = rock ? {} : { release_s: round.release.first_s + queued++ * round.release.interval_s, tossX: toss.x, tossY: toss.y, tossZ: toss.z };
    const e = gameEntity(duckKind, d.id, v(d.p), { ...(rock ? { rock: true, density: ROCK_DUCK_DENSITY } : {}), ...release }, rock ? "Rock duck" : "Rubber duck");
    entities.push({ ...e, transform: { ...e.transform, orientation: { w: Math.cos(d.yaw / 2), x: 0, y: Math.sin(d.yaw / 2), z: 0 } } });
  });
  scene.interaction = gameDocument(entities, duckNetPorts);
  scene.cloth = [netClothDocument({ centre_m: [home.x, carry, home.z], length_m: NET.length_m, width_m: NET.width_m, columns: NET.columns, rows: NET.rows,
    left: "interactive:pole-left", right: "interactive:pole-right" })];
  return scene;
}

/** The spring's inflow: `flux_L_s` up through the bed's disc (|v| pi r^2 = the flux). */
export function duckNetSpring(spring: Markers["spring"], flux_L_s: number, durationS: number): NonNullable<SceneDescription["fluid"]["inflow"]> {
  if (!(flux_L_s > 0) || !Number.isFinite(flux_L_s)) throw new Error(`Duck Net spring flux ${flux_L_s} L/s`);
  if (!(spring.radius > 0)) throw new Error(`Duck Net spring radius ${spring.radius} m`);
  const up = flux_L_s / 1000 / (Math.PI * spring.radius ** 2);
  return { center_m: v(spring.center), radius_m: spring.radius, length_m: 0.08, velocity_m_s: { x: 0, y: up, z: 0 },
    start_s: 0, end_s: durationS, ramp_s: 0.5, enabled: true };
}

/** Where a tossed duck lands across the creek (z), and how long it flies. */
export const DUCK_NET_LANDING_Z = -0.06, DUCK_NET_TOSS_S = 0.4;
/** The velocity that carries a duck from `from` to `to` in DUCK_NET_TOSS_S under gravity `gravityY` (ballistic). */
export function duckNetToss(from: Vec3, to: Vec3, gravityY: number): Vec3 {
  const t = DUCK_NET_TOSS_S;
  return { x: (to.x - from.x) / t, y: (to.y - from.y - 0.5 * gravityY * t * t) / t, z: (to.z - from.z) / t };
}

/** Ports by behavior type, for gameDocument: this bundle's plugins and the kit's. */
export function duckNetPorts(type: string) {
  const plugin = [...duckNetBehaviors, ...gameKitBundle.behaviors].find(b => b.id === type);
  return plugin && { inputs: (plugin.inputs ?? []).map(p => p.id), outputs: (plugin.outputs ?? []).map(p => p.id) };
}
