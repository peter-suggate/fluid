import { landscape } from "./landscape";
import { wellField } from "./landscape-fields";
import { VOXEL_MATERIAL_IDS as M } from "../voxel-scene";
import { box, camera, gold, jet, light, orb, place, ring, specimen, stone, v, water, world } from "./workshop";
import type { SceneryNode } from "../scenery-graph";

export const stepwellCamera = camera(0.28, 0.96, 10.2, v(0, 1.18, 0), 0.415);
export function stepwell(withCollider = true) {
  const s = world("drowned-stepwell", 8, 4, 8, 0.0625);
  const nodes: SceneryNode[] = [];
  // Four descending flights on each face, with alternating landings. At the
  // lowest landing four roofed aqueducts carry overflow beyond the stairs to
  // a drain gallery under the courtyard.
  // The pool starts level across the whole basin floor, just under the first
  // tread (0.375 m). A spring wells up through the floor at 0.42 m/s over a
  // 1.3 m patch: 0.56 m^3/s, which drowns the first tread at once, reaches the
  // aqueduct beds (0.5625 m) after about 3.5 s and then climbs toward the level
  // at which four 0.5 m channels carry it all away (about 0.27 m over the beds).
  // The outlet is one cell above the flat floor, with no gap beneath it.
  water(s, v(-1.7, 0.125, -1.7), v(1.7, 0.35, 1.7));
  jet(s, v(0, 0.1675, 0), v(0, 0.42, 0), 0.65);
  const pale = stone([0.81, 0.55, 0.31]),
    red = stone([0.43, 0.16, 0.064]);
  for (const x of [-2.78, 2.78])
    for (const z of [-2.78, 2.78]) {
      nodes.push(box("pavilion-plinth/" + x + "/" + z, v(x, 2.1, z), v(0.48, 0.12, 0.48), red));
      for (const dx of [-0.34, 0.34])
        for (const dz of [-0.34, 0.34]) {
          const p = v(x + dx, 2.62, z + dz),
            id = "column/" + p.x + "/" + p.z;
          nodes.push(
            { kind: "cylinder", id, place: place(p), radius: 0.078, halfHeight: 0.44, material: pale },
            box(id + "/foot", v(p.x, 2.26, p.z), v(0.12, 0.07, 0.12), red),
            box(id + "/capital", v(p.x, 3.01, p.z), v(0.14, 0.07, 0.14), pale),
          );
        }
      nodes.push(
        box("eaves/" + x + "/" + z, v(x, 3.12, z), v(0.53, 0.075, 0.53), red),
        orb("dome/" + x + "/" + z, v(x, 3.17, z), v(0.44, 0.34, 0.44), pale),
        orb("finial/" + x + "/" + z, v(x, 3.55, z), v(0.058, 0.12, 0.058), gold),
      );
    }
  for (const side of [-1, 1])
    for (let i = -4; i <= 4; i++) {
      const p = i * 0.72;
      for (const [x, z] of [
        [p, side * 3.7],
        [side * 3.7, p],
      ])
        nodes.push(box("parapet/" + x + "/" + z, v(x!, 2.22, z!), v(0.12, 0.15, 0.12), red));
    }
  // Continuous coping and its inset mouldings frame the original stair geometry.
  for (const side of [-1, 1]) {
    nodes.push(
      box("rim-we/" + side, v(side * 3.78, 2.23, 0), v(0.09, 0.1, 3.83), pale),
      box("rim-ns/" + side, v(0, 2.23, side * 3.78), v(3.7, 0.1, 0.09), pale),
    );
  }
  for (const [i, x, z] of [
    [0, -4.8, -3],
    [1, 4.85, -3.6],
    [2, -4.65, 2.5],
  ] as const) {
    nodes.push(
      specimen(i === 1 ? "forest-tree-2" : "hero-oak", "courtyard-tree/" + i, v(x, i === 1 ? 3.72 : 2.55, z), i * 0.71),
    );
  }
  for (const side of [-1, 1])
    nodes.push(
      box("courtyard-side/" + side, v(side * 4.55, 2.03, 0), v(0.55, 0.087, 4.95), pale),
      box("courtyard-end/" + side, v(0, 2.03, side * 4.51), v(4, 0.087, 0.51), pale),
    );
  for (const x of [-2.78, 2.78])
    for (const z of [-2.78, 2.78]) {
      const key = x + "/" + z;
      nodes.push(
        ring("dome-drum/" + key, v(x, 3.19, z), 0.425, 0.024, red),
        box("cornice/" + key, v(x, 3.06, z), v(0.486, 0.025, 0.486), pale),
        ring("crown/" + key, v(x, 3.47, z), 0.117, 0.023, gold),
      );
      for (const dx of [-0.34, 0.34])
        for (const dz of [-0.34, 0.34]) {
          nodes.push(ring("pillar-band/" + key + "/" + dx + "/" + dz, v(x + dx, 2.88, z + dz), 0.08, 0.017, red));
        }
    }
  s.fluid.optics = { absorption_mInv: [5.3, 1.6, 1.45], scatter: [0.013, 0.2, 0.14], roughness: 0.05 };
  landscape(s, wellField, nodes, M.sandstone, withCollider);
  light(s, [1, 0.83, 0.59], 4, [0.38, 0.62, 0.84], [0.28, 0.16, 0.1]);
  s.lighting!.environment = { ...s.lighting!.environment, skyCapture: "kloofendal", cloudCoverage: 0.26 };
  return s;
}
