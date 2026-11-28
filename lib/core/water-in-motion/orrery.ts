import type { SceneryNode } from "../scenery-graph";
import {
  body,
  box,
  bronze,
  camera,
  glow,
  gold,
  iron,
  jade,
  jet,
  light,
  orb,
  ring,
  rod,
  setDressing,
  v,
  water,
  wood,
  world,
} from "./workshop";

export const orreryCamera = camera(0.21, 0.24, 6.14, v(-0.02, 1.67, 0), 0.38);
export function orrery() {
  const s = world("brass-orrery", 5, 4, 4, 0.03125);
  const nodes: SceneryNode[] = [];
  // Two tipping scoops in series, each a hollow vessel on a sprung bearing whose axle runs out of the dial.
  //
  // The bearing integrator (springHingeZ) carries no dry weight: that is true of a rotor whose mass centre lies on
  // its axle, so each planet sits diametrically opposite its scoop's shell centre through the pivot, at the radius
  // where a hollow brass sphere of its size balances the shell (upper 150 kg shell x 0.156 m = 38 kg x 0.62 m; lower
  // 198 kg x 0.147 m = 59 kg x 0.50 m). Only the water is then out of balance. Density 1000 kg/m3 is the rotor's
  // effective figure: a thin brass shell plus the planet and arm, which the integrator does not weigh, about the axle.
  //
  // The axle passes through the base, 0.2 m below the cup centre and 0.04 m off its axis, so the water's weight
  // W acts above it: W (0.04 cos a + e sin a) with e growing from 0.06 m (empty) to 0.26 m (brimful). The spiral
  // return spring k is sized against W e at about two-thirds full (upper: 1300 N x 0.2 m against 400 N m/rad; the
  // lower, wider scoop: 1450 N x 0.16 m against 240), so a scoop leans as it fills, goes over its lip near that load
  // and settles where the pour over the lip matches the stream (measured: upper 0.75 rad, lower 0.55 rad).
  // Bearings do not collide with each other: the 1.22 m between the axles keeps the swept scoops 0.18 m apart.
  const scoops = [
    { x: -0.67, y: 2.56, r: 0.52, side: 1, k: 400, arm: 0.62 },
    { x: 0.19, y: 1.34, r: 0.61, side: -1, k: 240, arm: 0.5 },
  ];
  for (const [i, { x, y, r, side, k, arm }] of scoops.entries()) {
    const id = i ? "lower-scoop" : "upper-scoop",
      // 0.125 m walls are two cells: the thinnest shell this lattice holds water in.
      cup = body(id, "cup", v(x, y, 0), v(r, 0.53, 0.125));
    cup.finish = i ? "verdigris" : "brass";
    cup.motion = "dynamic";
    cup.density_kg_m3 = 1000;
    const pivot = v(x - side * 0.04, y - 0.2, 0);
    cup.springHingeZ = {
      pivot_m: pivot,
      stiffness_Nm_rad: k,
      damping_Nms_rad: 90,
      limits_rad: side === 1 ? [-1.2, 0.04] : [-0.04, 1.2],
    };
    s.rigidBodies.push(cup);
    // Shell mass centre (base disc and wall tube) in the cup frame, then the planet opposite it through the pivot.
    const wall = 0.125,
      base = r * r * wall,
      tube = (r * r - (r - wall) ** 2) * (0.53 - wall),
      shellY = (base * (-0.265 + wall / 2) + tube * (wall / 2)) / (base + tube);
    const out = v(-side * 0.04, -0.2 - shellY, 0),
      reach = Math.hypot(out.x, out.y),
      dir = v(out.x / reach, out.y / reach, 0),
      lean = Math.atan2(dir.y, dir.x);
    // The planet and arm are passive fixtures on the same pressure-driven scoop.
    for (const [name, shape, along, size] of [
      ["planet", "sphere", arm, v(0.18, 0.18, 0.18)],
      ["arm", "box", arm / 2, v(arm / 2, 0.055, 0.055)],
    ] as const) {
      const offset = v(-side * 0.04 + dir.x * along, -0.2 + dir.y * along, 0);
      const part = body(id + "-" + name, shape, v(x + offset.x, y + offset.y, 0), size);
      if (name === "arm") part.orientation = { w: Math.cos(lean / 2), x: 0, y: 0, z: Math.sin(lean / 2) };
      part.finish = name === "planet" ? "verdigris" : "brass";
      part.motorAttachment = {
        parentId: id,
        pivot_m: offset,
        offset_m: v(0, 0, 0),
        axis: v(0, 0, 1),
        orientation: part.orientation,
        phase_rad: 0,
        angularSpeed_rad_s: 0,
        startTime_s: 0,
        rampUp_s: 1,
      };
      s.rigidBodies.push(part);
    }
    nodes.push(
      rod(id + "/shaft", v(pivot.x, pivot.y, -1.33), v(pivot.x, pivot.y, -r + 0.02), 0.074, gold),
      orb(id + "/bearing", v(pivot.x, pivot.y, -1.31), v(0.15, 0.15, 0.06), gold),
    );
  }
  const basin = body("collecting-basin", "cup", v(0.15, 0.27, 0), v(1.34, 0.46, 0.125));
  basin.finish = "brass";
  s.rigidBodies.push(basin);
  // The stream already hangs from the nozzle at t = 0 and the basin holds a 65 mm pool.
  // The brick engine only holds a body's cells fine at boot inside the pages its initial liquid reaches, so these two
  // volumes between them touch every page a vessel stands in (a dry vessel in an unreached page halts step 0).
  water(s, v(-0.74, 3.3, -0.1), v(-0.54, 3.55, 0.1));
  water(s, v(-0.7, 0.165, -0.8), v(1.0, 0.23, 0.8));
  // The engine boots only the pages that hold liquid, and a body in a dry page halts it. At this cell size a page is
  // 1 m, so each scoop starts with the film its last pour left and one drip hangs between them.
  water(s, v(-0.95, 2.42, -0.25), v(-0.4, 2.46, 0.25));
  water(s, v(-0.2, 1.2, -0.3), v(0.62, 1.24, 0.3));
  s.fluid.initialLiquidVolumes!.push({ shape: "sphere", center_m: v(-0.62, 1.9, -0.02), radius_m: 0.06 });
  s.fluid.brickPools = { f: 4500, c: 200, b: 16, k: 0, particles: 800_000 };
  // 61 L/s (pi 0.125^2 x 1.25): the upper scoop's 198 L takes two seconds to reach its tipping load, and the whole
  // 18 s run delivers 1.1 m3 into a basin that holds 1.55 m3. It lands 0.07 m to the pour side of the upper axle.
  jet(s, v(-0.64, 3.6, 0), v(0, -1.25, 0), 0.125);
  nodes.push(
    box("walnut-plinth", v(0, -0.12, 0), v(2.23, 0.16, 1.48), wood([0.22, 0.081, 0.034])),
    box("brass-inlay", v(0, -0.235, 0), v(2.25, 0.023, 1.5), gold),
    rod("aqueduct-riser", v(-1.96, 0, -0.4), v(-1.96, 3.78, -0.4), 0.095, bronze),
    rod("aqueduct-arm", v(-1.96, 3.78, -0.4), v(-0.64, 3.78, 0), 0.09, gold),
    ring("nozzle", v(-0.64, 3.66, 0), 0.14, 0.046, bronze),
  );
  for (const [i, r] of [0.72, 1.08, 1.48].entries())
    nodes.push(
      ring(
        "celestial-orbit/" + i,
        v(0.42, 1.94, -0.97),
        r,
        0.026 + i * 0.008,
        i === 1 ? bronze : gold,
        1.55 - i * 0.065,
      ),
    );
  nodes.push(orb("sun", v(0.42, 1.94, -0.97), v(0.185, 0.185, 0.185), glow([1, 0.59, 0.17], 1.4)));
  for (let i = 0; i < 48; i++) {
    const a = (i * Math.PI) / 24,
      r = 1.53;
    nodes.push(
      rod(
        "minute/" + i,
        v(0.42 + r * Math.cos(a), 1.94 + r * Math.sin(a), -0.98),
        v(0.42 + (r + (i % 4 ? 0.052 : 0.13)) * Math.cos(a), 1.94 + (r + (i % 4 ? 0.052 : 0.13)) * Math.sin(a), -0.98),
        0.012,
        gold,
      ),
    );
  }
  nodes.push(box("dial-back", v(0.42, 1.94, -1.38), v(1.82, 1.8, 0.05), jade));
  const walnut = wood([0.13, 0.043, 0.019]);
  for (const x of [-1.44, 2.28]) nodes.push(box("dial-stile/" + x, v(x, 1.94, -1.34), v(0.067, 1.88, 0.075), walnut));
  for (const y of [0.1, 3.78]) nodes.push(box("dial-rail/" + y, v(0.42, y, -1.34), v(1.9, 0.059, 0.075), walnut));
  for (const y of [0.16, 1.18, 2.75, 3.44]) nodes.push(ring("pipe-collar/" + y, v(-1.96, y, -0.4), 0.101, 0.026, gold));
  // Star positions and their connecting lines are engraved into the dial.
  const stars = [
    [-1.16, 3.38],
    [-0.92, 3.45],
    [-0.74, 3.29],
    [-0.94, 3.08],
    [1.52, 0.66],
    [1.72, 0.56],
    [1.95, 0.73],
    [2.04, 0.52],
  ];
  for (let i = 0; i < stars.length; i++) {
    const [x, y] = stars[i]!;
    nodes.push(orb("star/" + i, v(x!, y!, -1.319), v(0.024, 0.024, 0.012), gold));
    if (i % 4 !== 0) {
      const [a, b] = stars[i - 1]!;
      nodes.push(rod("engraving/" + i, v(a!, b!, -1.32), v(x!, y!, -1.32), 0.008, bronze));
    }
  }
  setDressing(s, nodes);
  light(s, [1, 0.8, 0.54], 3.2, [0.33, 0.43, 0.5], [0.18, 0.11, 0.065]);
  return s;
}
