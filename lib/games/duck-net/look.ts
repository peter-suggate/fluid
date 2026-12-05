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
  renderProfile: { edgeAntialiasing: true, environmentRefinementDepth: 1, fluidSurfaceRenderMode: "shaded", fluidParticleDisplay: "off" },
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
  const instances = woodland.instances.filter(instance => instance.levels.includes(level));
  if (!instances.length) throw new Error(`Duck Net has no scenery for level ${level}`);
  if (scene.solidBoundary?.collision !== "voxels") throw new Error("Duck Net requires its authored terrain collision prefix");
  scene.scenery = {
    palettes: {}, terrainSurface: "scenery", solidBoundarySurface: "scenery",
    nodes: [{ kind: "terrain-shell", id: "duck-net/ground", materialModel: "forest-terrain", waterline_m: .6 },
      ...instances.map(sceneryNode)],
  };
  scene.surfaceStyle = "smooth";
  scene.fluid = { ...scene.fluid, optics: {
    indexOfRefraction: 1.333, absorption_mInv: [6.75, .62, 1.45],
    scatter: [.016, .25, .175], roughness: .078, windRippleSlope: .009, causticStrength: .30,
  } };
  const [x, y, z] = woodland.sun;
  scene.lighting = {
    directional: { direction: [x!, y!, z!], colorLinear: [1, .88, .70], intensity: 3.2 },
    environment: { skyCapture: "kloofendal", cloudCoverage: .27, diffuseScale: .81, specularScale: 1,
      lowerRadianceLinear: [.20, .16, .09], upperRadianceLinear: [.50, .67, .82], accentRadianceLinear: [.83, .59, .29] },
    grade: { toneCurve: "agx", exposure: 1, whiteBalance: [1, 1, 1] },
  };
}
