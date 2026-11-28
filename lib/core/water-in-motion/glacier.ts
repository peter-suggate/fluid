import { landscape } from "./landscape";
import { iceVault, vaultRoof as roof } from "./landscape-fields";
import { VOXEL_MATERIAL_IDS as M } from "../voxel-scene";
import type { SceneryNode } from "../scenery-graph";
import { camera, glow, jet, light, orb, place, stone, v, water, world } from "./workshop";

export const glacierCamera = camera(0.12, 0.07, 5.48, v(-0.15, 1.7, -0.35), 0.43);
export function glacier(withCollider = true) {
  const s = world("inside-the-glacier", 6, 4, 5, 0.0625),
    nodes: SceneryNode[] = [];
  // A concave roof, thick at the abutments, opens toward the viewer. A
  // meltwater trench above it feeds an existing moulin with a cuttable lip.
  // The trench starts with a pond standing on its bed behind the lip (the part
  // of the box in ice is not liquid), at about the head the moulin needs for
  // this stream, and only where that is at least three cells deep.
  water(s, v(-1.6, 3.2, -1.3), v(1.25, 3.55, -0.19));
  water(s, v(-2.36, 0.14, -2.08), v(2.36, 0.44, 2.47));
  // 530 L/s of melt falls into the back of the trench, clear of the pond (an
  // inflow placed in a flooded notch of the wall delivered no stream). It lands 1.5 m behind the moulin, so
  // the moulin is fed by the pond over its whole edge, not by a stream aimed
  // into it, and a lip cut back to a slot is fed along its whole length.
  jet(s, v(-0.18, 3.8, -1.82), v(0, -1.45, 0.1), 0.34);
  const blues = [stone([0.16, 0.46, 0.65]), stone([0.25, 0.65, 0.79]), stone([0.54, 0.83, 0.89])];
  for (let i = 0; i < 37; i++) {
    const x = -2.7 + ((i * 31) % 97) * 0.055,
      z = -2.05 + ((i * 43) % 83) * 0.032;
    // No pendants under the moulin or under the lip the visitor may cut away.
    if (Math.hypot(x + 0.18, z + 0.35) < 0.46 || (Math.abs(x + 0.14) < 0.8 && Math.abs(z + 0.375) < 0.3)) continue;
    const half = 0.12 + 0.045 * (i % 5),
      r = 0.056 + (i % 4) * 0.029;
    nodes.push({
      kind: "cone",
      id: "pendant/" + i,
      place: place(v(x, roof(x, z) - half + 0.06, z)),
      baseRadius: 0.012,
      topRadius: r,
      halfHeight: half,
      material: blues[i % 3]!,
    });
  }
  // Basalt seen through the second chamber frames the falling, bright water.
  nodes.push(orb("deep-rock", v(0.68, 0.8, -3.68), v(2.65, 1.85, 0.65), stone([0.02, 0.043, 0.072])));
  nodes.push({
    kind: "ellipsoid",
    id: "blue-skylight",
    tags: ["light", "point-light"],
    place: place(v(-1.25, 2.15, -1.35)),
    radius: v(0.055, 0.08, 0.04),
    material: glow([0.14, 0.65, 1], 6),
  });
  // The h stores are sized from the liquid at t = 0, and nothing stands in the
  // 2.3 m fall under the moulin then: left to that rule the falling water is
  // refused h tiles. Hold the measured peak of the running scene (27 blocks).
  s.fluid.tiers = { ...s.fluid.tiers, fineBlocks: 31, bricks: 1984 };
  s.fluid.optics = { absorption_mInv: [2.9, 0.55, 0.37], scatter: [0.02, 0.18, 0.22], roughness: 0.05 };
  landscape(s, iceVault, nodes, M.glacier, withCollider);
  light(s, [0.71, 0.91, 1], 2.4, [0.13, 0.3, 0.5], [0.012, 0.035, 0.067], [0.69, 0.51, 0.49]);
  return s;
}
