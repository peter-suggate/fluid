import valley from "../../core/imported-assets/metadata/dam-keeper-valley.json";
import { meshAssetHeader } from "../../core/imported-assets/asset-library";
import type { SceneDescription } from "../../core/model";
import { quaternionRotate } from "../../core/rigid-body";
import type { SceneDefinition } from "../../core/scene-definition";
import { SCENERY_SURFACE_IDS, type SceneryNode, type SceneryySurface } from "../../core/scenery-graph";

export const damPresentation = {
  environment: "garden",
  containerShell: "authored",
  presentationMode: "full-scene",
  camera: valley.camera,
  renderProfile: { edgeAntialiasing: true, environmentRefinementDepth: 1, fluidSurfaceRenderMode: "shaded", fluidParticleDisplay: "off" },
} satisfies Pick<SceneDefinition, "environment" | "containerShell" | "camera" | "renderProfile" | "presentationMode">;

function villageNode({ asset, origin, yaw, surface }: typeof valley.instances[number], index: number): SceneryNode {
  if (!SCENERY_SURFACE_IDS.includes(surface as SceneryySurface)) throw new Error(`Unknown Dam Keeper surface ${surface}`);
  const header = meshAssetHeader(asset);
  const midpoint = header.origin.map((coordinate, axis) => coordinate + header.dimensions[axis]! * header.cellSize / 2);
  const orientation = { w: Math.cos(yaw / 2), x: 0, y: Math.sin(yaw / 2), z: 0 };
  const offset = quaternionRotate(orientation, { x: midpoint[0]!, y: midpoint[1]!, z: midpoint[2]! });
  return {
    kind: "field-program", id: `dam-keeper/${asset}/${index}`,
    place: { units: "metres", orientation, position: {
      x: origin[0]! + offset.x, y: origin[1]! + offset.y, z: origin[2]! + offset.z,
    } },
    material: { colorLinear: header.materials[0]!.baseColorLinear, surface: surface as SceneryySurface },
    program: { ops: [], result: 0, sampledVolume: { asset } },
  };
}

export function applyDamLook(scene: SceneDescription): void {
  // Once the voxel collision prefix is published, it and the sampled masonry
  // receive the same leak cuts. Without the prefix, the voxels supply the wall.
  const authoredBoundary = scene.solidBoundary?.collision === "voxels";
  const visible = valley.instances.filter(instance => authoredBoundary || !instance.contact);
  scene.scenery = {
    palettes: {}, terrainSurface: "scenery",
    ...(authoredBoundary ? { solidBoundarySurface: "scenery" as const } : {}),
    nodes: [
      { kind: "terrain-shell", id: "dam-keeper/ground", materialModel: "forest-terrain", waterline_m: .8 },
      ...visible.map(villageNode),
    ],
  };
  scene.surfaceStyle = "smooth";
  scene.fluid = { ...scene.fluid, optics: { indexOfRefraction: 1.333, absorption_mInv: [1.72, .43, .61], roughness: .055 } };
  const [x, y, z] = valley.sun;
  scene.lighting = {
    directional: { direction: [x!, y!, z!], colorLinear: [1, .87, .69], intensity: 3 },
    environment: { skyCapture: "kloofendal", diffuseScale: .79, specularScale: 1,
      lowerRadianceLinear: [.21, .19, .12], upperRadianceLinear: [.59, .72, .85], accentRadianceLinear: [.82, .65, .40] },
    grade: { toneCurve: "agx", exposure: 1, whiteBalance: [1, 1, 1] },
  };
}
