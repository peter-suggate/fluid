import { landscape } from "./landscape";
import { sandMould } from "./landscape-fields";
import type { SceneryNode } from "../scenery-graph";
import { VOXEL_MATERIAL_IDS as M } from "../voxel-scene";
import { box, bronze, camera, glow, gold, iron, jet, light, orb, ring, rod, v, water, world } from "./workshop";

export const foundryCamera = camera(0.02, 1.18, 8, v(-0.12, 0.47, 0), 0.39);
export function foundry(withCollider = true) {
  const s = world("bronze-pour", 6, 3, 4.5, 0.046875);
  // 96 L/s for 20 s is 1.9 m3 into a dry engraving that holds 2.85 m3 to its
  // 0.89 m face. The lip sits 0.2 m above the pouring cup and the stream lands
  // on the centre of the basin well.
  s.duration_s = 22;
  jet(s, v(-2.62, 1.3, 1.32), v(0.33, -1.2, -0.2), 0.156, 20);
  // The mould starts dry, so the front can be followed down the runners. The
  // only metal at t = 0 is three litres standing in the lip it is about to leave.
  water(s, v(-2.7, 1.3, 1.24), v(-2.54, 1.4, 1.4));
  // The h stores are sized from the liquid at t = 0, which here is a lip-full:
  // left to that rule the runners past the first pages are refused h tiles and
  // the front stalls at 4h. Hold what the filled engraving needs instead.
  s.fluid.tiers = { ...s.fluid.tiers, fineBlocks: 31, bricks: 900 };
  s.fluid.density_kg_m3 = 8100;
  // Opaque within a centimetre; the in-scattered radiance is the melt's own
  // glow (about 1150 C: orange, kept under the tone curve's shoulder so it
  // does not wash out to pink).
  s.fluid.optics = { absorption_mInv: [60, 90, 120], scatter: [1, 0.24, 0.012], roughness: 0.1, fresnelF0: 0.15 };
  const nodes: SceneryNode[] = [];
  for (const x of [-2.96, 2.96]) nodes.push(box("flask-end/" + x, v(x, 0.69, 0), v(0.075, 0.24, 2.23), iron));
  for (const z of [-2.21, 2.21]) {
    nodes.push(
      box("flask-side/" + z, v(0, 0.69, z), v(3.03, 0.24, 0.075), iron),
      rod("lip/" + z, v(-3, 0.94, z), v(3, 0.94, z), 0.035, bronze),
    );
    for (let i = -5; i <= 5; i++)
      nodes.push(orb("rivet/" + z + "/" + i, v(i * 0.51, 0.81, z), v(0.057, 0.05, 0.086), gold));
  }
  // The crucible hangs beside the mould, with its mouth directed into the sprue.
  const mouth = v(-2.67, 1.47, 1.49);
  nodes.push(
    ring("crucible-rim", mouth, 0.39, 0.069, bronze, 0.88),
    orb("ladle-shell", v(-2.7, 1.63, 1.82), v(0.44, 0.4, 0.43), iron),
    orb("hot-throat", v(-2.66, 1.52, 1.55), v(0.32, 0.23, 0.12), glow([1, 0.23, 0.023], 3.2)),
  );
  for (const x of [-3.15, -2.23]) nodes.push(rod("ladle-bail/" + x, v(x, 1.59, 1.83), v(x, 2.39, 1.91), 0.05, iron));
  nodes.push(rod("crossbar", v(-3.15, 2.39, 1.91), v(-2.23, 2.39, 1.91), 0.06, bronze));
  landscape(s, sandMould, nodes, M.obsidian, withCollider);
  // Half-solid cells keep micron-sized slivers at a freshly cut runner edge
  // out of the pressure system. The native surface remains the editing source.
  if (s.solidBoundary) s.solidBoundary = { ...s.solidBoundary, collision: "voxels" };
  light(s, [1, 0.66, 0.39], 2.2, [0.14, 0.17, 0.2], [0.055, 0.032, 0.021]);
  return s;
}
