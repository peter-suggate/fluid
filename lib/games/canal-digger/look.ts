/** The fitted terraces and props are built in tools/blender/canal_digger_scenery.py. */
import garden from "../../core/imported-assets/metadata/canal-kitchen-garden.json";
import { meshAssetHeader } from "../../core/imported-assets/asset-library";
import type { SceneDescription } from "../../core/model";
import type { SceneDefinition } from "../../core/scene-definition";
import { quaternionRotate } from "../../core/rigid-body";
import { type SceneryNode, type SceneryySurface, SCENERY_SURFACE_IDS } from "../../core/scenery-graph";

export const canalPresentation = {
  environment: "garden", containerShell: "authored", presentationMode: "full-scene",
  camera: garden.camera,
  renderProfile: { edgeAntialiasing: true, fluidSurfaceRenderMode: "shaded", fluidParticleDisplay: "off", environmentRefinementDepth: 1 },
} satisfies Pick<SceneDefinition, "environment" | "containerShell" | "camera" | "renderProfile" | "presentationMode">;

function gardenNode(instance: typeof garden.instances[number], index: number): SceneryNode {
  const { asset, position, yaw, surface } = instance;
  if (!SCENERY_SURFACE_IDS.includes(surface as SceneryySurface)) throw new Error(`Unknown garden surface ${surface}`);
  const h = meshAssetHeader(asset);
  const [cx, cy, cz] = h.origin.map((value, axis) => value + h.dimensions[axis]! * h.cellSize * 0.5);
  const orientation = { w: Math.cos(yaw / 2), x: 0, y: Math.sin(yaw / 2), z: 0 };
  const offset = quaternionRotate(orientation, { x: cx!, y: cy!, z: cz! });
  return { kind: "field-program", id: `canal/${index}`, group: asset,
    place: { units: "metres", orientation, position: {
      x: position[0]! + offset.x, y: position[1]! + offset.y, z: position[2]! + offset.z } },
    program: { result: 0, ops: [], sampledVolume: { asset } },
    material: { colorLinear: h.materials[0]!.baseColorLinear, surface: surface as SceneryySurface } };
}

export function applyCanalLook(scene: SceneDescription, level: number): void {
  const instances = garden.instances.filter(instance => instance.levels.includes(level));
  if (!instances.length) throw new Error(`Canal Digger has no level ${level}`);
  // The owner of each voxel fill publishes its collision prefix when the
  // simultaneous dig path is available. Until then the actual voxels draw.
  const fittedTerrain = scene.solidBoundary?.collision === "voxels";
  const nodes = instances.filter(instance => {
    switch (instance.role) {
      case "scenery": return true;
      case "collisionSkin": return fittedTerrain;
      case "movingReference": return false;
      default: throw new Error(`Unknown garden instance role ${instance.role}`);
    }
  }).map(gardenNode);
  scene.scenery = { palettes: {}, terrainSurface: "scenery",
    ...(fittedTerrain ? { solidBoundarySurface: "scenery" as const } : {}),
    nodes: [{ kind: "terrain-shell", id: "canal/soil", materialModel: "forest-terrain", waterline_m: .1 }, ...nodes] };
  scene.fluid = { ...scene.fluid, optics: {
    indexOfRefraction: 1.333, absorption_mInv: [2.1,.60,.67], roughness: .058 } };
  scene.surfaceStyle = "smooth";
  const [x,y,z] = garden.sun;
  scene.lighting = {
    directional: { direction: [x!,y!,z!], colorLinear: [1,.85,.64], intensity: 3.2 },
    environment: { skyCapture: "kloofendal", diffuseScale: .78, specularScale: 1,
      lowerRadianceLinear: [.23,.17,.10], upperRadianceLinear: [.50,.66,.80], accentRadianceLinear: [.86,.59,.31] },
    grade: { toneCurve: "agx", exposure: 1.16, whiteBalance: [1.025,1,.97] },
  };
}
