import cove from "../../core/imported-assets/metadata/broadside-cove.json";
import { meshAssetHeader } from "../../core/imported-assets/asset-library";
import type { SceneDescription } from "../../core/model";
import { quaternionRotate } from "../../core/rigid-body";
import type { SceneDefinition } from "../../core/scene-definition";
import { SCENERY_SURFACE_IDS, type SceneryNode, type SceneryySurface } from "../../core/scenery-graph";
import { ARENA } from "./arena";

function model(instance: typeof cove.instances[number], index: number): SceneryNode {
  const { asset, position, yaw, surface } = instance;
  if (!SCENERY_SURFACE_IDS.includes(surface as SceneryySurface)) throw new Error(`Unknown Broadside surface ${surface}`);
  const header = meshAssetHeader(asset);
  // A placement in the Blender source locates the mesh origin. A sampled volume
  // locates its padded grid centre, rotated with the model.
  const center = header.origin.map((corner, axis) => corner + header.dimensions[axis]! * header.cellSize / 2);
  const orientation = { x: 0, y: Math.sin(yaw / 2), z: 0, w: Math.cos(yaw / 2) };
  const offset = quaternionRotate(orientation, { x: center[0]!, y: center[1]!, z: center[2]! });
  return {
    id: `broadside/${asset}/${index}`, kind: "field-program",
    place: { units: "metres", orientation, position: {
      x: position[0]! + offset.x, y: position[1]! + offset.y, z: position[2]! + offset.z,
    } },
    program: { ops: [], result: 0, sampledVolume: { asset } },
    material: { surface: surface as SceneryySurface, colorLinear: header.materials[0]!.baseColorLinear },
  };
}

export function applyBroadsideLook(scene: SceneDescription): void {
  scene.scenery = { palettes: {}, terrainSurface: "scenery", nodes: [
    { kind: "terrain-shell", id: "broadside/cove-bed", materialModel: "forest-terrain", waterline_m: ARENA.waterline_m },
    ...cove.instances.map(model),
  ] };
  // The cove is 1.25 m deep. Suspended green sediment keeps the launch
  // shallows legible while the reflected opposite bank falls away into jade.
  scene.fluid = { ...scene.fluid, optics: {
    indexOfRefraction: 1.333, absorption_mInv: [4.2, 1.35, 1.85], scatter: [.016, .27, .175],
    roughness: .13, windRippleSlope: .012, causticStrength: .15,
  } };
  scene.surfaceStyle = "smooth";
  const [x, y, z] = cove.sun;
  scene.lighting = {
    directional: { direction: [x!, y!, z!], colorLinear: [1, .89, .70], intensity: 3.5 },
    environment: { skyCapture: "kloofendal", cloudCoverage: .13, aerialPerspective_m: 74, diffuseScale: .79, specularScale: 1,
      lowerRadianceLinear: [.085, .29, .52], upperRadianceLinear: [.24, .70, 1.26], accentRadianceLinear: [.56, .68, .57] },
    grade: { toneCurve: "agx", exposure: 1, whiteBalance: [1, 1, 1] },
  };
}

export const broadsidePresentation = {
  environment: "garden", containerShell: "authored", presentationMode: "full-scene", camera: cove.camera,
  renderProfile: { edgeAntialiasing: true, fluidSurfaceRenderMode: "shaded", fluidParticleDisplay: "off", environmentRefinementDepth: 1 },
} satisfies Pick<SceneDefinition, "environment" | "camera" | "renderProfile" | "presentationMode" | "containerShell">;
