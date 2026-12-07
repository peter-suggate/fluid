/**
 * Lane B: where does a broadside land? Jackdaw abeam of Kestrel at centre separation s (world z), gun elevation e,
 * Box3D on the CPU (no GPU). Prints the height of each gun's hit over the sea (H<dy>) or w (into the sea short).
 * SEPS and ELEVS are comma lists. Run: env -u WEBGPU_NODE_MODULE node --import tsx tools/games/broadside/aim.mts
 */
import { interactionCatalog } from "../../../lib/interaction/installed";
import { ARENA, broadside, createBroadsideScene, galleonHeading, galleonRestY, helmRuntime } from "../../../lib/games/broadside";
import { Box3DWorld } from "../../../lib/interaction/adapters/box3d/world";
import { registerGalleon } from "./galleon";

registerGalleon();
const list = (s: string) => s.split(",").map(Number);
const seps = list(process.env.SEPS ?? "2.5,3,3.5,4,4.4,5"), elevs = list(process.env.ELEVS ?? "-6,-3,0,1,2,3");
const muzzle = Number(process.env.MUZZLE ?? 14), radius = Number(process.env.RADIUS ?? 0.2), y = galleonRestY();
for (const e of elevs) {
  const row: string[] = [];
  for (const s of seps) {
    const scene = createBroadsideScene();
    scene.systems = { ...scene.systems, fluid: false };
    const lane: Record<string, { z: number; heading: number }> = { jackdaw: { z: -s / 2, heading: 0 }, kestrel: { z: s / 2, heading: Math.PI } };
    scene.interaction = { ...scene.interaction!, entities: scene.interaction!.entities.map(ent => lane[ent.id]
      ? { ...ent, transform: { position_m: { x: 0, y, z: lane[ent.id]!.z }, orientation: galleonHeading(lane[ent.id]!.heading) } } : ent) };
    const plan = interactionCatalog.planDocument(scene.interaction, interactionCatalog.hostCapabilities);
    const ships = plan.document.entities.filter(x => x.kind === "broadside.ship").map(entity => ({ entity, recipe: helmRuntime.body!(entity) }));
    const world = await Box3DWorld.create(scene, ships, 1);
    try {
      const j = world.bodies.get("jackdaw")!, k = world.bodies.get("kestrel")!;
      const pose = { position_m: j.native.getPosition(), orientation: j.native.getRotation() };
      const hits = broadside(pose, { x: 0, y: 0, z: 0 }, k.native.getPosition(), muzzle, e)
        .map(gun => world.shoot({ command: "shot", ...gun, radius_m: radius, flight_s: 3, surface_y_m: ARENA.waterline_m, exclude: "jackdaw" }));
      row.push(`${s}:` + hits.map(h => h.hull ? `H${(h.point_m.y - ARENA.waterline_m).toFixed(2)}` : "w").join("/"));
    } finally { world.destroy(); }
  }
  console.log(`elev ${String(e).padStart(3)}  ${row.join("  ")}`);
}
console.log(`H<dy> = hits Kestrel dy over the sea (floods if dy < ${radius}, the cut's half-size); w = into the sea short`);
