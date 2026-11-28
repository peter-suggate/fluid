import { landscape } from "./landscape";
import { causewayField, shore as bank, coastRoad as road, tideShoal } from "./landscape-fields";
import type { SceneryNode } from "../scenery-graph";
import { VOXEL_MATERIAL_IDS as M } from "../voxel-scene";
import {
  box,
  camera,
  jet,
  light,
  metal,
  ring,
  place,
  glow,
  specimen,
  orb,
  rod,
  stone,
  v,
  water,
  world,
} from "./workshop";

export const causewayCamera = camera(-0.27, 0.23, 5.4, v(0.33, 0.78, -0.37), 0.4);
export function causeway(withCollider = true) {
  const s = world("causeway-at-low-tide", 8, 3, 6, 0.0625);
  const nodes: SceneryNode[] = [];
  // Low water stands at 0.36 m in the bay. The flood is already under way
  // outside: the sea is 0.16 m higher, about the head the three 0.28 m
  // culverts need to pass the tide's rate, so the scene opens with them
  // running instead of with a dam break. Each strip of sea
  // ends inside the masonry, following the crescent; only the culverts join
  // the two basins below the deck.
  const bay = 0.36,
    sea = 0.52;
  water(s, v(-3.94, 0.125, -2.94), v(3.94, bay, 2.95));
  for (let x = -4; x < 3.9; x += 0.4)
    water(s, v(x - 0.05, 0.125, -2.94), v(x + 0.45, sea, (road(x - 0.05) + road(x + 0.45)) / 2));
  // The tide itself: 0.6 m^3/s welling up through a 0.9 m shoal on the seabed
  // at 0.95 m/s (a 45 mm boil), not a jet aimed at the road. The outlet is one
  // cell above the shoal's flat top. It lifts the sea about 0.3 m in the 18 s,
  // to just under the deck, while the bay follows through the culverts.
  jet(s, v(tideShoal.x, tideShoal.y + 0.0625 - 0.02, tideShoal.z), v(0, 0.95, 0), tideShoal.radius);
  for (let i = -7; i <= 7; i++)
    for (const side of [-1, 1]) {
      if (side === 1 && i % 2) continue;
      const x = i * 0.47,
        z = road(x) + side * 0.32,
        id = "marker/" + i + "/" + side;
      nodes.push(
        rod(id, v(x, 0.87, z), v(x, 1.15, z), 0.031, stone([0.87, 0.84, 0.69])),
        box(id + "/reflector", v(x, 1.12, z), v(0.034, 0.021, 0.034), metal([0.78, 0.32, 0.052])),
      );
    }
  // The old navigation beacon gives the road a destination and a scale.
  const p = v(2.67, 0.96, road(2.67));
  nodes.push(box("beacon-foot", p, v(0.25, 0.13, 0.22), stone([0.25, 0.23, 0.2])));
  const tower = stone([0.78, 0.73, 0.58]),
    red = metal([0.39, 0.09, 0.047]);
  nodes.push(
    {
      kind: "cone",
      id: "tower",
      place: place(v(p.x, 1.63, p.z)),
      baseRadius: 0.19,
      topRadius: 0.115,
      halfHeight: 0.56,
      material: tower,
    },
    ring("tower-gallery", v(p.x, 2.2, p.z), 0.146, 0.025, red),
    orb("optic", v(p.x, 2.305, p.z), v(0.085, 0.1, 0.085), glow([1, 0.76, 0.38], 1.9)),
    {
      kind: "cone",
      id: "lantern-cap",
      place: place(v(p.x, 2.45, p.z)),
      baseRadius: 0.155,
      topRadius: 0.014,
      halfHeight: 0.06,
      material: red,
    },
  );
  for (let i = 0; i < 6; i++) {
    const a = (i * Math.PI) / 3,
      x = p.x + 0.108 * Math.cos(a),
      z = p.z + 0.108 * Math.sin(a);
    nodes.push(rod("lantern-stile/" + i, v(x, 2.21, z), v(x, 2.395, z), 0.013, red));
  }
  s.fluid.optics = {
    absorption_mInv: [1.4, 0.59, 0.38],
    scatter: [0.018, 0.09, 0.105],
    roughness: 0.08,
    causticStrength: 0.08,
    windRippleSlope: 0.003,
  };
  for (let i = -6; i < 6; i++) {
    const x = i * 0.47,
      n = x + 0.47,
      m = x + 0.235;
    nodes.push(
      rod("chain-a/" + i, v(x, 1.07, road(x) - 0.32), v(m, 1.005, road(m) - 0.32), 0.012, metal([0.17, 0.11, 0.071])),
      rod("chain-b/" + i, v(m, 1.005, road(m) - 0.32), v(n, 1.07, road(n) - 0.32), 0.012, metal([0.17, 0.11, 0.071])),
    );
  }
  for (let i = 0; i < 16; i++) {
    const x = (i % 2 ? 1 : -1) * (3.05 + (i % 5) * 0.14),
      z = -1.72 + ((i * 37) % 59) * 0.071;
    nodes.push(
      specimen(
        i % 4 === 0 ? "forest-rock-0" : "hero-boulder-" + (i % 4),
        "outcrop/" + i,
        v(x, bank(x, z) + 0.092, z),
        i * 0.89,
      ),
    );
  }
  landscape(s, causewayField, nodes, M.marble, withCollider);
  light(s, [1, 0.78, 0.49], 3.8, [0.31, 0.55, 0.81], [0.19, 0.27, 0.3], [-0.78, 0.44, -0.32]);
  s.lighting!.environment = { ...s.lighting!.environment, skyCapture: "kloofendal", cloudCoverage: 0.57 };
  return s;
}
