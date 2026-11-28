import type { MeshVolumeMaterial } from "../imported-assets/mesh-volume";

type Color = readonly [number, number, number];
type Sample = (x: number, y: number, z: number) => number;
export interface LandscapeField {
  readonly asset: string;
  readonly width: number;
  readonly height: number;
  readonly depth: number;
  readonly pitch: number;
  readonly distance: Sample;
  readonly pigment: Sample;
  readonly materials: readonly MeshVolumeMaterial[];
}
function ramp(name: string, lo: Color, hi: Color, roughness: number, n = 12): MeshVolumeMaterial[] {
  return Array.from({ length: n }, (_, i) => ({
    name: name + " " + (i + 1),
    roughness,
    metallic: 0,
    baseColorLinear: lo.map((a, j) => a + ((hi[j]! - a) * i) / (n - 1)) as [number, number, number],
  }));
}
const saturate = (v: number) => Math.max(0, Math.min(1, v));
const tone = (v: number, levels = 12) => Math.round(saturate(v) * (levels - 1));
const wave = (x: number, y: number, z: number) =>
  0.5 +
  0.2 * Math.sin(6.1 * x + 3 * y + 0.8 * Math.cos(5 * z)) +
  0.14 * Math.sin(12 * z - 2.4 * x + 6 * y) +
  0.09 * Math.cos(26 * x - 17 * z) +
  0.06 * Math.sin(47 * z + 32 * x);
type Point = readonly [number, number];
// Silhouette in the plane of the mould. Both wings join the breast before the neck.
const runners: readonly (readonly Point[])[] = [
  [
    [-2.55, 1.28],
    [-1.86, 0.96],
    [-1.38, 0.56],
    [-0.52, 0.27],
    [0.27, 0.2],
  ],
  [
    [-1.38, 0.56],
    [-2.03, 0.14],
    [-2.53, -0.64],
    [-1.54, -0.25],
    [-2.02, -1.16],
    [-0.99, -0.55],
    [-1.22, -1.54],
    [-0.36, -0.79],
    [0.27, 0.2],
  ],
  [
    [-1.38, 0.56],
    [-1.46, 1.3],
    [-1.11, 1.67],
    [-0.5, 1.15],
    [0.07, 0.86],
    [0.27, 0.2],
  ],
  [
    [0.27, 0.2],
    [0.65, -0.08],
    [0.83, -0.57],
    [0.73, -1.08],
    [1.03, -1.37],
    [1.43, -1.3],
    [2.48, -0.88],
    [1.48, -1.05],
    [1.18, -1.08],
    [1.13, -0.67],
    [1.23, -0.22],
    [1.05, 0.41],
    [0.48, 0.7],
    [0.07, 0.86],
  ],
  [
    [-0.52, 0.27],
    [-0.94, 0.83],
    [-1.72, 1.73],
    [-2.16, 1.83],
  ],
];
// Round the neck and the roots of the feathers while preserving the pointed
// beak and primaries. Subdivide each quadratic fillet once at authoring time.
function filletPath(path: readonly Point[], stroke: number): Point[] {
  const result: Point[] = [path[0]!];
  for (let i = 1; i < path.length - 1; i++) {
    const a = path[i - 1]!,
      p = path[i]!,
      b = path[i + 1]!;
    const f = stroke === 3 && i !== 6 ? 0.32 : 0.115;
    const begin = [p[0] + f * (a[0] - p[0]), p[1] + f * (a[1] - p[1])];
    const end = [p[0] + f * (b[0] - p[0]), p[1] + f * (b[1] - p[1])];
    for (let j = 0; j <= 4; j++) {
      const t = j / 4,
        u = 1 - t;
      result.push([
        u * u * begin[0]! + 2 * u * t * p[0] + t * t * end[0]!,
        u * u * begin[1]! + 2 * u * t * p[1] + t * t * end[1]!,
      ]);
    }
  }
  return [...result, path[path.length - 1]!];
}
// The sprue runner carries the whole pour from the basin to the junction of
// the wings, so it is cut wider than the gates it feeds: at 96 L/s its critical
// specific energy (0.27 m) stays under its 0.38 m depth.
const sprueRunner: readonly Point[] = [
  [-2.55, 1.28],
  [-1.86, 0.96],
  [-1.38, 0.56],
];
const segments = [...runners, sprueRunner].map(filletPath).flatMap((path, stroke) =>
  path.slice(1).map(([x, z], i) => {
    const [ax, az] = path[i]!,
      dx = x - ax,
      dz = z - az;
    return { ax, az, dx, dz, inv: 1 / (dx * dx + dz * dz), half: stroke === runners.length ? 0.2 : 0.138 };
  }),
);
// A bake evaluates every height of the same column. Retain just one row of
// its two-dimensional engraving, shared by the render and physics samplers.
let runnerRowZ = NaN;
const runnerRow = new Map<number, number>();
/** Signed distance to the nearest runner wall at mid-depth, negative inside. */
function runnerDistance(x: number, z: number) {
  if (z !== runnerRowZ) {
    runnerRowZ = z;
    runnerRow.clear();
  }
  const cached = runnerRow.get(x);
  if (cached !== undefined) return cached;
  let distance = Infinity;
  for (const { ax, az, dx, dz, inv, half } of segments) {
    const u = saturate(((x - ax) * dx + (z - az) * dz) * inv);
    distance = Math.min(distance, Math.hypot(x - ax - u * dx, z - az - u * dz) - half);
  }
  runnerRow.set(x, distance);
  return distance;
}
export const sandMould: LandscapeField = {
  asset: "heron-sand-mould",
  width: 6,
  height: 1.125,
  depth: 4.5,
  pitch: 0.0234375,
  distance(x, y, z) {
    // The pouring basin is a well 0.2 m below its runner: the first half second
    // of the pour fills it, and the stream then plunges into metal, not onto sand.
    const basin = Math.hypot(x + 2.55, z - 1.28);
    const floor = 0.41 + 0.02 * (2.7 - x) - 0.2 * saturate((0.3 - basin) / 0.08);
    const channel = Math.min(runnerDistance(x, z), basin - 0.33);
    // A radiused corner at the runner floor and a small draft on the mould walls.
    const side = channel + 0.055 * (0.6 - y);
    const wall = -side,
      bottom = y - floor,
      radius = 0.036;
    const t = saturate(0.5 + (0.5 * (wall - bottom)) / radius);
    const runner = wall * (1 - t) + bottom * t - radius * t * (1 - t);
    // The sand fills its flask to the bench and to every wall: a spill stays on
    // the mould face in view, with no void beneath or beside it to drain into.
    // A rammed pouring cup stands 0.2 m proud around the basin: the stream
    // arrives with more head than the mould has freeboard, and the cup holds
    // the boil it raises. The sprue runner leaves through it.
    const top = 0.89 + 0.2 * saturate((0.12 - Math.abs(basin - 0.47)) / 0.04);
    return Math.max(Math.abs(x) - 3, Math.abs(z) - 2.25, -y, y - top, runner);
  },
  pigment: (x, y, z) => tone(0.48 + 0.13 * Math.sin(3.1 * x + 1.3 * z) + 0.11 * wave(6 * x, 3 * y, 5 * z)),
  materials: ramp("Graphite casting sand", [0.018, 0.016, 0.014], [0.104, 0.078, 0.054], 0.92),
};
// Smooth lattice noise with independent corner values. Domain warping keeps
// rock lichen and coastal grass from forming a grid across a hillside.
function coastNoise(x: number, z: number) {
  const i = Math.floor(x),
    k = Math.floor(z),
    a = x - i,
    b = z - k;
  const u = a * a * (3 - 2 * a),
    v = b * b * (3 - 2 * b);
  const hash = (m: number, n: number) => {
    let bits = Math.imul(m, 374761393) + Math.imul(n, 668265263);
    bits = Math.imul(bits ^ (bits >>> 13), 1274126177);
    return ((bits ^ (bits >>> 16)) >>> 0) / 4294967296;
  };
  return (
    (1 - v) * ((1 - u) * hash(i, k) + u * hash(i + 1, k)) + v * ((1 - u) * hash(i, k + 1) + u * hash(i + 1, k + 1))
  );
}
export const coastRoad = (x: number) => -0.65 + 0.118 * x * x;
const smoothRise = (distance: number, width: number) => {
  const t = saturate(distance / width);
  return t * t * (3 - 2 * t);
};
// A level shoal on the seabed offshore of the middle span, its top on the
// solver's cell plane y = 0.25: the tide wells up through it (causeway.ts), so
// the outlet sits on a flat bed with no gap beneath it.
export const tideShoal = { x: 0, y: 0.25, z: -1.62, radius: 0.45 };
export const shore = (x: number, z: number) => {
  const natural = naturalShore(x, z);
  const t = 1 - smoothRise(Math.hypot(x - tideShoal.x, z - tideShoal.z) - tideShoal.radius - 0.05, 0.1);
  return natural + t * (tideShoal.y - natural);
};
const naturalShore = (x: number, z: number) => {
  const side = smoothRise(Math.abs(x) - 2.46 + 0.16 * Math.cos(1.53 * z), 1.75);
  const back = smoothRise(-z - 2.13 + 0.19 * Math.sin(1.7 * x), 1.22);
  const beach = smoothRise(z - 2.16 + 0.24 * Math.sin(1.35 * x), 1.17);
  const ridge = 0.34 * Math.sin(1.36 * x + 0.9 * Math.sin(1.7 * z)) + 0.16 * Math.cos(2.7 * x - 0.86 * z);
  return (
    0.18 +
    side * (0.83 + 0.2 * Math.sin(1.6 * z)) +
    back * (0.85 + ridge) * (1 - 0.5 * side) +
    beach * 0.83 * (1 - 0.5 * side) +
    0.047 * Math.sin(2.8 * z + 0.8 * x) +
    0.032 * Math.cos(4 * x - 1.4 * z) +
    0.014 * Math.sin(10 * z + 1.8 * x)
  );
};
function bridge(x: number, y: number, z: number) {
  const center = coastRoad(x),
    span = Math.abs(z - center) - 0.37;
  const nearest = Math.min(...[-1.55, 0, 1.55].map((a) => Math.abs(x - a)));
  // Half-round barrel vaults with straight jambs below the spring line. Each
  // is 0.28 m wide (4.5 solver cells): together they pass about a third of a
  // cubic metre a second under the head a rising tide builds, so the bay lags
  // the sea instead of levelling with it within a few seconds.
  const opening = 0.14 - Math.hypot(nearest, Math.max(0, y - 0.39));
  const slab = Math.max(span, y - 0.83, -y, Math.abs(x) - 3.63, opening);
  const cap = Math.max(span + 0.035, y - 0.883, 0.81 - y, Math.abs(x) - 3.63);
  return Math.min(slab, cap);
}
export const causewayField: LandscapeField = {
  asset: "tidal-causeway",
  width: 10.5,
  height: 2.25,
  depth: 9.5,
  pitch: 0.03125,
  distance: (x, y, z) =>
    Math.max(Math.abs(x) - 5.25, Math.abs(z) - 4.75, -y, Math.min(y - shore(x, z), bridge(x, y, z))),
  pigment(x, y, z) {
    const drift = coastNoise(1.3 * x + 0.2 * y, 1.5 * z);
    const vein =
      0.16 + 0.4 * drift + 0.3 * coastNoise(5.4 * x + drift, 4.7 * z + 1.7 * drift) + 0.14 * coastNoise(17 * x, 15 * z);
    if (Math.abs(z - coastRoad(x)) < 0.385 && Math.abs(x) < 3.64 && y > shore(x, z) - 0.015) {
      if (y > 0.824 && Math.abs(z - coastRoad(x)) < 0.338) return 36 + tone(vein);
      const mortar =
        Math.abs((((x + 0.23 * Math.floor(y / 0.16)) / 0.4 + 28) % 1) - 0.5) > 0.46 ||
        Math.abs(((y / 0.16 + 20) % 1) - 0.5) > 0.43;
      return 24 + tone(mortar ? 0.09 : vein);
    }
    return (y > 0.57 + 0.045 * Math.cos(4 * z) ? 12 : 0) + tone(vein);
  },
  materials: [
    ...ramp("Wet sand", [0.24, 0.17, 0.11], [0.6, 0.48, 0.3], 0.78),
    ...ramp("Salt grass", [0.045, 0.095, 0.039], [0.28, 0.38, 0.13], 0.85),
    ...ramp("Quay masonry", [0.17, 0.16, 0.14], [0.55, 0.51, 0.4], 0.84),
    ...ramp("Weathered basalt setts", [0.055, 0.065, 0.069], [0.17, 0.18, 0.18], 0.76),
  ],
};
export const vaultRoof = (x: number, z: number) =>
  2.69 -
  0.18 * x * x +
  0.17 * Math.sin(2.2 * z + 0.65 * x) +
  0.09 * Math.cos(4 * x - 1.3 * z) +
  0.042 * Math.sin(8.4 * x + 2 * z);
export const iceVault: LandscapeField = {
  asset: "blue-moulin",
  width: 6,
  height: 4,
  depth: 5,
  pitch: 0.03125,
  distance(x, y, z) {
    const floor = 0.12 + 0.055 * Math.cos(2 * x + z) + 0.04 * Math.sin(3 * x - 1.3 * z);
    const apron = 0.84 + 0.24 * Math.cos(1.75 * x) + 0.14 * Math.sin(3.6 * x);
    const bed = 3.25 + 0.055 * Math.abs(z + 0.35) + 0.065 * Math.max(0, Math.abs(x + 0.18) - 0.76);
    // The lip holds the pond the moulin needs to pass the stream (about 0.3 m
    // of head). The moulin is the width of the slot the widening cut opens
    // along the lip, with its faces a third of a cell or more clear of the solver grid.
    const rim = 0.4 * saturate((z + 0.19) * 6);
    const cut = Math.min(0.36 - Math.abs(x + 0.18), 0.167 - Math.abs(z + 0.375));
    const ceiling = Math.max(vaultRoof(x, z) - y, y - bed - rim, z - apron, cut);
    const wall = 2.46 + 0.18 * Math.sin(2.8 * z + 1.7 * y) + 0.14 * Math.sin(4.8 * y - z) - Math.abs(x);
    const rear = Math.max(
      z + 2.2 + 0.1 * Math.cos(x * 4 + y * 2),
      1 - Math.hypot((x - 0.52 + 0.14 * Math.sin(3 * y)) / 1.23, (y - 0.17) / 1.58),
    );
    return Math.max(-y, Math.abs(x) - 3, Math.abs(z) - 2.5, y - 3.89, Math.min(y - floor, ceiling, wall, rear));
  },
  pigment(x, y, z) {
    const strata = y * 2.8 + 1.0 * Math.sin(x * 1.52 + z * 0.54) + 0.48 * Math.sin(2.9 * z + 0.7 * x);
    const seams = Math.pow(0.5 + 0.5 * Math.sin(5.4 * strata + 0.62 * Math.sin(4 * x - 2.2 * z)), 6);
    return tone(0.18 + 0.36 * wave(x, y, z) + 0.22 * seams + 0.17 * Math.sin(1.9 * strata), 24);
  },
  materials: ramp("Folded blue ice", [0.021, 0.14, 0.25], [0.54, 0.83, 0.86], 0.23, 24),
};
// Distance to each course measures its vertical riser as well as its tread.
function steppedWell(r: number, along: number, y: number) {
  const fold = Math.abs(((along + 0.83) % 1.66) - 0.83);
  let d = Math.min(y - 0.125, Math.max(3.4 - r, y - 2.125));
  for (let i = 0; i < 8; i++) {
    const edge = 1 + 0.3 * i - r;
    const footprint = Math.min(
      Math.max(edge, Math.min(along - 0.28, fold - 0.34)),
      Math.max(edge + 0.3, Math.min(along - 0.28, fold - 0.68)),
      edge + 0.6,
    );
    d = Math.min(d, Math.max(footprint, y - (0.375 + i * 0.21875)));
  }
  return d;
}
export const wellField: LandscapeField = {
  asset: "sandstone-baori",
  width: 8,
  height: 2.5,
  depth: 8,
  pitch: 0.03125,
  distance(x, y, z) {
    const r = Math.max(Math.abs(x), Math.abs(z)),
      along = Math.min(Math.abs(x), Math.abs(z));
    // Each aqueduct ends at a drain gallery under the courtyard rather than at
    // the edge of the world: the overflow falls 0.44 m from the channel bed to
    // the gallery floor, and the ring holds 5.4 m^3 below that bed. Its inner
    // wall stands 0.05 m behind the plane of the top riser (r = 3.4): the
    // native mesh gives every cell of one axis-aligned plane a single facing.
    const tunnel = Math.min(0.25 - along, r - 1.0625, 3.875 - r, y - 0.5625, Math.max(2.15 - r, 1.125 - y));
    const gallery = Math.min(r - 3.45, 3.875 - r, y - 0.125, 1.125 - y);
    return Math.max(Math.abs(x) - 4, Math.abs(z) - 4, -y, steppedWell(r, along, y), tunnel, gallery);
  },
  pigment(x, y, z) {
    const across = Math.min(Math.abs(x), Math.abs(z)),
      r = Math.max(Math.abs(x), Math.abs(z));
    const joint = Math.min(
      Math.abs((((across + 0.27 * Math.floor(r / 0.3)) / 0.53 + 24) % 1) - 0.5) * 0.53,
      Math.abs(((r / 0.3 + 24) % 1) - 0.5) * 0.3,
    );
    const mineral =
      0.44 + 0.19 * Math.sin(1.6 * r + 4 * y) + 0.18 * wave(2 * x, 4 * y, 2 * z) + 0.035 * Math.sin(48 * y + x);
    return tone(joint < 0.013 ? mineral * 0.5 : mineral, 24);
  },
  materials: ramp("Ochre sandstone", [0.27, 0.105, 0.045], [0.83, 0.48, 0.24], 0.8, 24),
};
