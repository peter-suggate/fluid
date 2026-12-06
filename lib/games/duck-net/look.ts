// The Blender set uses the same metre frame as the game. Positions in its
// placement list refer to mesh origins, while the FVX renderer centres each bake.
import woodland from "../../core/imported-assets/metadata/duck-net-woodland.json";
import { meshAssetHeader } from "../../core/imported-assets/asset-library";
import type { SceneDescription } from "../../core/model";
import { quaternionRotate } from "../../core/rigid-body";
import type { SceneDefinition } from "../../core/scene-definition";
import { type SceneryNode, type SceneryySurface, SCENERY_SURFACE_IDS } from "../../core/scenery-graph";

export const duckNetPresentation = {
  environment: "garden",
  containerShell: "authored",
  presentationMode: "full-scene",
  camera: woodland.camera,
  renderProfile: { edgeAntialiasing: true, shadowBiasCells: .12, environmentRefinementDepth: 1, fluidSurfaceRenderMode: "shaded", fluidParticleDisplay: "off" },
} satisfies Pick<SceneDefinition, "environment" | "containerShell" | "camera" | "renderProfile" | "presentationMode">;

function sceneryNode(instance: typeof woodland.instances[number], index: number): SceneryNode {
  const { asset, position, yaw, surface } = instance;
  if (!SCENERY_SURFACE_IDS.includes(surface as SceneryySurface)) throw new Error(`Unknown woodland surface ${surface}`);
  const h = meshAssetHeader(asset);
  const center = h.origin.map((v, i) => v + h.dimensions[i]! * h.cellSize / 2);
  const orientation = { w: Math.cos(yaw / 2), x: 0, y: Math.sin(yaw / 2), z: 0 };
  const offset = quaternionRotate(orientation, { x: center[0]!, y: center[1]!, z: center[2]! });
  return {
    id: `duck-net/${asset}/${index}`, kind: "field-program",
    place: { units: "metres", orientation, position: {
      x: position[0]! + offset.x, y: position[1]! + offset.y, z: position[2]! + offset.z,
    } },
    program: { ops: [], result: 0, sampledVolume: { asset } },
    material: { colorLinear: h.materials[0]!.baseColorLinear, surface: surface as SceneryySurface },
  };
}

export function applyDuckNetLook(scene: SceneDescription, level: number): void {
  const instances = woodland.instances.filter(instance => instance.levels.includes(level) && instance.asset !== "brook-race-basket"); // Duck Net's basket entity owns the basket (scene.ts duckNetBasket)
  if (!instances.length) throw new Error(`Duck Net has no scenery for level ${level}`);
  if (scene.solidBoundary?.collision !== "voxels") throw new Error("Duck Net requires its authored terrain collision prefix");
  scene.scenery = {
    palettes: {}, terrainSurface: "scenery", solidBoundarySurface: "scenery",
    nodes: [{ kind: "terrain-shell", id: "duck-net/ground", materialModel: "forest-terrain", waterline_m: .6 },
      ...instances.map(sceneryNode)],
  };
  scene.surfaceStyle = "smooth";
  scene.fluid = { ...scene.fluid, optics: {
    indexOfRefraction: 1.333, absorption_mInv: [9.4, 1.85, 1.78],
    scatter: [.012, .185, .15], roughness: .105, windRippleSlope: .015, causticStrength: .36,
  } };
  const [x, y, z] = woodland.sun;
  scene.lighting = {
    directional: { direction: [x!, y!, z!], colorLinear: [1, .80, .54], intensity: 4.04 },
    environment: { skyCapture: "kloofendal", cloudCoverage: .36, diffuseScale: .80, specularScale: .81,
      lowerRadianceLinear: [.36, .26, .17], upperRadianceLinear: [.61, .68, .77], accentRadianceLinear: [.90, .65, .36] },
    grade: { toneCurve: "aces", exposure: 1.085, whiteBalance: [1.068, 1.006, .95] },
  };
}
