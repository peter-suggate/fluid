import {
  cloneScene,
  defaultScene,
  type CameraState,
  type RigidBodyDescription,
  type SceneDescription,
  type Vec3,
} from "../model";
import { meshAssetHeader } from "../imported-assets/asset-library";
import type { SceneryMaterial, SceneryNode } from "../scenery-graph";

export type RGB = readonly [number, number, number];
export const v = (x: number, y: number, z: number): Vec3 => ({ x, y, z });
export const stone = (colorLinear: RGB): SceneryMaterial => ({ colorLinear, surface: "stone" });
export const metal = (colorLinear: RGB): SceneryMaterial => ({ colorLinear, surface: "brushed-metal" });
export const wood = (colorLinear: RGB): SceneryMaterial => ({ colorLinear, surface: "wood" });
export const gold = metal([0.77, 0.43, 0.125]),
  bronze = metal([0.42, 0.15, 0.053]);
export const iron = metal([0.07, 0.073, 0.079]);
export const jade = stone([0.047, 0.255, 0.235]);
export const glow = (colorLinear: RGB, emission: number): SceneryMaterial => ({
  colorLinear,
  emission,
  surface: "none",
});
export const place = (position: Vec3) => ({ units: "metres" as const, position });
export const box = (id: string, p: Vec3, halfSize: Vec3, material: SceneryMaterial): SceneryNode => ({
  kind: "box",
  id,
  place: place(p),
  halfSize,
  material,
});
export const orb = (id: string, p: Vec3, radius: Vec3, material: SceneryMaterial): SceneryNode => ({
  kind: "ellipsoid",
  id,
  place: place(p),
  radius,
  material,
});
export const ring = (
  id: string,
  p: Vec3,
  majorRadius: number,
  minorRadius: number,
  material: SceneryMaterial,
  tilt = 0,
): SceneryNode => ({
  kind: "torus",
  id,
  place: { ...place(p), orientation: { w: Math.cos(tilt / 2), x: Math.sin(tilt / 2), y: 0, z: 0 } },
  majorRadius,
  minorRadius,
  material,
});
export const rod = (id: string, a: Vec3, b: Vec3, radius: number, material: SceneryMaterial): SceneryNode => ({
  kind: "capsule",
  id,
  place: place(v(0, 0, 0)),
  from: a,
  to: b,
  radius,
  material,
});
export const camera = (
  azimuth_rad: number,
  elevation_rad: number,
  distance_m: number,
  target_m: Vec3,
  tanHalfFov = 0.4,
): Partial<CameraState> => ({ azimuth_rad, elevation_rad, distance_m, target_m, tanHalfFov });

export function world(id: string, width: number, height: number, depth: number, h: number): SceneDescription {
  const s = cloneScene(defaultScene);
  s.sceneId = id;
  s.duration_s = 18;
  s.container = {
    width_m: width,
    height_m: height,
    depth_m: depth,
    fillFraction: 0,
    top: "open",
    fluidWallMode: "free-slip",
    vessel: "none",
  };
  s.voxelDomain = { finestCellSize_m: h, brickSize_cells: 8 };
  s.nominalResolution = { length_m: h };
  s.numerics.fixedDt_s = s.numerics.maxDt_s = 1 / 60;
  s.systems = { fluid: true };
  s.rigidBodies = [];
  s.solidVoxels = [];
  s.fluid = {
    ...s.fluid,
    initialCondition: "tank-fill",
    dynamicViscosity_Pa_s: 0,
    surfaceTension_N_m: 0,
    optics: { absorption_mInv: [0.68, 0.18, 0.11], scatter: [0.018, 0.16, 0.14], roughness: 0.05 },
  };
  s.surfaceStyle = "smooth";
  return s;
}

/** Place the centre of a native editable volume in world metres. */
export function specimen(asset: string, id: string, center: Vec3, yaw = 0): SceneryNode {
  const header = meshAssetHeader(asset);
  return {
    kind: "field-program",
    id,
    tags: ["static-environment"],
    place: { ...place(center), orientation: { w: Math.cos(yaw / 2), y: Math.sin(yaw / 2), x: 0, z: 0 } },
    program: { ops: [], result: 0, sampledVolume: { asset } },
    material: stone(header.materials[0]!.baseColorLinear),
  };
}
export function water(s: SceneDescription, min_m: Vec3, max_m: Vec3) {
  (s.fluid.initialLiquidVolumes ??= []).push({ shape: "box", min_m, max_m });
}
export function jet(s: SceneDescription, center_m: Vec3, velocity_m_s: Vec3, radius_m: number, end_s = s.duration_s) {
  s.fluid.inflow = { center_m, velocity_m_s, radius_m, length_m: 0.04, start_s: 0, end_s, ramp_s: 0.12 };
}
export function body(
  id: string,
  shape: RigidBodyDescription["shape"],
  position_m: Vec3,
  dimensions_m: Vec3,
): RigidBodyDescription {
  return {
    id,
    name: id.replaceAll("-", " "),
    shape,
    position_m,
    dimensions_m,
    motion: "static",
    orientation: { w: 1, x: 0, y: 0, z: 0 },
    linearVelocity_m_s: v(0, 0, 0),
    angularVelocity_rad_s: v(0, 0, 0),
    restitution: 0.05,
    friction: 0.55,
    density_kg_m3: 2000,
  };
}
export function setDressing(s: SceneDescription, nodes: SceneryNode[]) {
  s.scenery = {
    palettes: {},
    nodes: [
      { kind: "room-shell", id: "shell", materialModel: "room", faces: [], floor: iron, wall: iron, ceiling: iron },
      ...nodes,
    ],
  };
}
export function light(
  s: SceneDescription,
  key: RGB,
  intensity: number,
  upper: RGB,
  lower: RGB,
  direction: RGB = [-0.54, 0.76, 0.37],
) {
  s.lighting = {
    directional: { direction, colorLinear: key, intensity },
    environment: {
      diffuseScale: 1,
      specularScale: 1,
      upperRadianceLinear: upper,
      lowerRadianceLinear: lower,
      accentRadianceLinear: key.map((t) => t * 0.34) as [number, number, number],
    },
    grade: { toneCurve: "agx", exposure: 1, whiteBalance: [1, 1, 1] },
  };
}
