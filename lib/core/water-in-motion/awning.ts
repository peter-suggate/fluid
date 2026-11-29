import type { Vec3 } from "../model";
import { VOXEL_MATERIAL_IDS } from "../voxel-scene";
import type { SceneryNode } from "../scenery-graph";
import {
  body,
  box,
  camera,
  glow,
  gold,
  jet,
  light,
  orb,
  rod,
  setDressing,
  specimen,
  stone,
  v,
  water,
  wood,
  world,
} from "./workshop";

/**
 * A valley awning, modelled with what the solver couples to water: solids.
 *
 * There is no cloth in this scene: the solver has no cloth-water coupling. The canvas is drawn taut, as two fixed
 * panels sewn to a centre batten, and what a real awning's sag would do (make the pocket) the valley between them
 * does. A panel on a sprung bearing was tried and does not hold a pond: the pressure solve lets the water through a
 * moving body that a spring holds still (static panels hold it to the litre).
 *
 * The valley is closed by a ledger board behind and by a spill board in front, both document voxels. Three notches
 * in the spill board share one sill, 0.14 m above the valley seam; the pond starts at its working head, so what the rain and
 * the downpipe add leaves as three weir streams, each over its bowl. Knocking out the slat under the centre notch
 * (awningSlat, a live solid edit) drops that sill to the seam and empties the pocket into the middle bowl.
 */
const H = 0.03125;
const PITCH = 0.25,
  SEAM_Y = 1.95,
  CANVAS = 0.1,
  WING = 1.6,
  BACK_Z = -1.72,
  FRONT_Z = 1.47;
/** Where the two upper faces meet, and their slope. */
const VALLEY_Y = SEAM_Y + CANVAS / 2 / Math.cos(PITCH),
  SLOPE = Math.tan(PITCH);
const SILL_Y = 2.125,
  BOARD_TOP_Y = 2.3125,
  // Three cells: at 8 L/s a notch runs 0.13 m deep, and its stream is still a cell thick when it lands. A wider
  // notch spills a sheet thinner than a cell, which the grid cannot carry.
  NOTCH = 0.09375,
  BOWL_X = [-0.5625, 0, 0.5625];
/** The bowls stand on a shelf hung from the front posts, rims 0.2 m under the sill: a stream a cell thick at the
 * notch thins as it falls and is lost to the grid within 0.3 m. It leaves near 1 m/s and lands 0.2 m out. */
const SHELF_Y = 1.625,
  BOWL_Z = 1.8125;
/** The slat under the centre notch, from the valley seam to the sill: the cut that empties the pocket. */
export const awningSlat = {
  min: v(-NOTCH / 2, 1.96875, FRONT_Z - 0.03),
  max: v(NOTCH / 2, SILL_Y, FRONT_Z + 0.09),
};
export const awningCamera = camera(0.45, 0.28, 6.2, v(0.04, 1.45, 0.3), 0.4);
export function awning() {
  const s = world("monsoon-market-awning", 6, 4, 5, H);
  const nodes: SceneryNode[] = [];
  const midZ = (BACK_Z + FRONT_Z) / 2,
    // Each wing runs 0.08 m past the batten into the other, so the seam is closed by three cells.
    reach = WING / 2 - 0.08;
  for (const side of [-1, 1]) {
    const angle = side * PITCH;
    const p = v(
        side * reach * Math.cos(PITCH),
        SEAM_Y + reach * Math.sin(PITCH),
        midZ,
      ),
      b = body(
        "canopy-" + (side < 0 ? "west" : "east"),
        "box",
        p,
        v(WING, CANVAS, FRONT_Z - BACK_Z),
      );
    b.finish = "saffron";
    b.orientation = {
      w: Math.cos(angle / 2),
      x: 0,
      y: 0,
      z: Math.sin(angle / 2),
    };
    s.rigidBodies.push(b);
  }
  for (const [i, x] of BOWL_X.entries()) {
    const cup = body(
      "enamel-bowl-" + i,
      "cup",
      v(x, SHELF_Y + 0.15, BOWL_Z),
      v(0.27, 0.3, 0.0625),
    );
    cup.finish = i === 1 ? "brass" : "verdigris";
    s.rigidBodies.push(cup);
    // Half full from the previous shower.
    s.fluid.initialLiquidVolumes ??= [];
    s.fluid.initialLiquidVolumes.push({
      shape: "hemisphere",
      center_m: v(x, SHELF_Y + 0.26, BOWL_Z),
      radius_m: 0.2,
      outwardNormal: v(0, 1, 0),
    });
  }
  // The pond, in strips that follow the valley, at the head its three notches need for the inflow (0.1 m over the
  // sill), and a film on the canvas above it.
  const level = SILL_Y + 0.1,
    strip = 2 * H;
  for (let k = -24; k < 24; k++) {
    const floor =
      VALLEY_Y + SLOPE * Math.min(Math.abs(k), Math.abs(k + 1)) * strip;
    water(
      s,
      v(k * strip, floor, BACK_Z + 0.035),
      v((k + 1) * strip, Math.max(level, floor + 0.045), FRONT_Z - 0.002),
    );
  }
  // A downpipe under the eaves: 0.06 m bore at 1.2 m/s is 13.6 L/s onto the back of the pond.
  jet(s, v(0.34, 2.78, -1.2), v(0, -1.2, 0), 0.06);
  // Rain: a 0.05 m drop is the smallest the grid carries. 280 of them are 9.5 L/s on the canvas.
  s.fluid.scheduledDrops = Array.from({ length: 280 }, (_, i) => ({
    time_s: 0.09 + i * 0.055,
    volume: {
      shape: "sphere",
      radius_m: 0.05,
      center_m: v(
        -1.3 + (((i * 29) % 67) / 66) * 2.6,
        3.1 + ((i * 7) % 13) * 0.03,
        -1.4 + (((i * 31) % 59) / 58) * 2.7,
      ),
    },
  }));
  // The rain wets every brick of the canopy; the sizing rule's film estimate is too small for it (peak F 3400).
  s.fluid.brickPools = { f: 7000, c: 252, b: 16, k: 0, particles: 3_100_000 };
  // The weirs' streams fall a cell or less across, held as the parent's particles its level set draws a few cells
  // under the notches: the detail engine's thin trigger (brick-detail-alloc.wgsl.ts) gives them h/4 to the bowls.
  // 256 tiles: the three streams' tiles with the rain's and the pond's hottest beside them (fine step ~70 ms).
  s.fluid.automaticDetail = { factor: 4, budget: 256 };
  const timber = wood([0.24, 0.095, 0.042]);
  for (const x of [-1.58, 1.58]) {
    for (const z of [-1.6, 1.4])
      nodes.push(
        rod("post/" + x + "/" + z, v(x, 0.1, z), v(x, 2.3, z), 0.069, timber),
      );
    nodes.push(
      rod(
        "eave-rail/" + x,
        v(x * 0.95, 2.25, -1.66),
        v(x * 0.95, 2.25, 1.45),
        0.045,
        gold,
      ),
    );
  }
  // The boards that close the valley are document voxels, which the brick engine's mask reads (it does not read
  // scenery) and which draw, hit-test and cut as themselves.
  const solid = (min: Vec3, max: Vec3) =>
    s.solidVoxels.push({
      operation: "fill",
      minimum: [(min.x + 3) / H, min.y / H, (min.z + 2.5) / H].map(
        Math.round,
      ) as [number, number, number],
      maximumExclusive: [(max.x + 3) / H, max.y / H, (max.z + 2.5) / H].map(
        Math.round,
      ) as [number, number, number],
      // A fill with no material is the container shell, which a garden scene drops.
      materialId: VOXEL_MATERIAL_IDS.teak,
    });
  const front = FRONT_Z - 0.00125,
    merlons = [
      -1.3125,
      ...BOWL_X.flatMap((x) => [x - NOTCH / 2, x + NOTCH / 2]),
      1.3125,
    ];
  nodes.push(
    box(
      "street",
      v(0, -0.08, 0),
      v(3.35, 0.08, 2.75),
      stone([0.089, 0.107, 0.126]),
    ),
    box(
      "tea-shop",
      v(-0.18, 1.45, -2.1),
      v(2.9, 1.55, 0.21),
      wood([0.14, 0.065, 0.04]),
    ),
    box("counter", v(-0.18, 0.65, -1.67), v(2.68, 0.075, 0.29), timber),
  );
  // Ledger board, the batten that fills the seam under the wings' inner edges, and the spill board: sill, then merlons.
  solid(v(-1.3125, 1.875, -1.75), v(1.3125, BOARD_TOP_Y, -1.6875));
  solid(v(-0.0625, 1.875, -1.6875), v(0.0625, 1.96875, front));
  solid(v(-1.3125, 1.875, front), v(1.3125, SILL_Y, front + 2 * H));
  // The shelf the bowls stand on.
  solid(v(-1.59375, SHELF_Y - 2 * H, 1.5625), v(1.59375, SHELF_Y, 2.125));
  for (let i = 0; i < merlons.length; i += 2)
    solid(
      v(merlons[i]!, SILL_Y, front),
      v(merlons[i + 1]!, BOARD_TOP_Y, front + 2 * H),
    );
  for (let i = -3; i <= 3; i++) {
    const x = i * 0.73;
    nodes.push(
      box(
        "window/" + i,
        v(x, 1.72, -1.87),
        v(0.315, 0.67, 0.028),
        glow([1, 0.59, 0.25], 0.85),
      ),
      rod("mullion/" + i, v(x, 1.02, -1.82), v(x, 2.42, -1.82), 0.032, timber),
    );
    for (const y of [1.43, 1.94])
      nodes.push(
        box(
          "rail/" + i + "/" + y,
          v(x, y, -1.815),
          v(0.34, 0.023, 0.03),
          timber,
        ),
      );
  }
  for (const x of [-2.28, 2.28]) {
    nodes.push(
      rod("cord/" + x, v(x, 2.67, -1.43), v(x, 3.01, -1.43), 0.019, timber),
      specimen("tokyo-lantern", "silk-lantern/" + x, v(x, 2.48, -1.43)),
      rod("tassel/" + x, v(x, 2.2, -1.43), v(x, 2.05, -1.43), 0.028, gold),
    );
  }
  const lacquer = wood([0.097, 0.041, 0.025]),
    plaster = stone([0.37, 0.27, 0.18]);
  nodes.push(
    box("upper-storey", v(0, 3.73, -2.14), v(3.52, 0.77, 0.23), plaster),
    box("upper-eaves", v(0, 3.03, -1.91), v(3.45, 0.068, 0.37), lacquer),
    box("balcony", v(0, 3.44, -1.88), v(3.21, 0.052, 0.38), timber),
    rod("rain-pipe", v(0.34, 2.93, -1.86), v(0.34, 2.93, -1.2), 0.062, gold),
    rod("scupper", v(0.34, 2.93, -1.2), v(0.34, 2.82, -1.2), 0.068, gold),
  );
  for (let i = -12; i <= 12; i++) {
    const x = i * 0.24;
    nodes.push(
      box("baluster/" + i, v(x, 3.7, -1.58), v(0.025, 0.25, 0.035), lacquer),
    );
  }
  nodes.push(
    box("balcony-rail", v(0, 3.96, -1.58), v(3.08, 0.045, 0.055), lacquer),
  );
  for (const side of [-1, 1]) {
    const x = side * 3.42;
    nodes.push(
      box("alley-wall/" + side, v(x, 2.2, -0.85), v(0.13, 2.25, 1.4), plaster),
    );
    for (let i = 0; i < 9; i++) {
      const z = -2.04 + i * 0.295;
      nodes.push(
        box(
          "exterior-slats/" + side + "/" + i,
          v(x - side * 0.15, 1.3, z),
          v(0.048, 1.16, 0.038),
          lacquer,
        ),
      );
    }
    for (const y of [0.19, 2.43, 3.04])
      nodes.push(
        box(
          "crossbeam/" + side + "/" + y,
          v(x - side * 0.13, y, -0.85),
          v(0.087, 0.055, 1.41),
          timber,
        ),
      );
    // Diagonal braces carry the wet centre batten from the posts, under the canvas.
    for (const z of [-1.6, 1.4])
      nodes.push(
        rod(
          "valley-brace/" + side + "/" + z,
          v(side * 1.58, 1.5, z),
          v(0, SEAM_Y - 0.07, z),
          0.037,
          timber,
        ),
      );
  }
  for (let i = 0; i < 8; i++) {
    const x = -2.56 + 0.17 * i;
    nodes.push(
      orb(
        "tea-caddy/" + i,
        v(x, 0.87, -1.66),
        v(0.071, 0.105, 0.07),
        i % 2 ? gold : stone([0.22, 0.42, 0.38]),
      ),
    );
  }
  setDressing(s, nodes);
  light(s, [0.8, 0.86, 1], 2.2, [0.34, 0.4, 0.51], [0.25, 0.16, 0.1]);
  s.lighting!.environment = {
    ...s.lighting!.environment,
    skyCapture: "kloofendal",
    cloudCoverage: 0.78,
  };
  return s;
}
