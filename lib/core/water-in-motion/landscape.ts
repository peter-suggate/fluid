import { meshAssetHeader } from "../imported-assets/asset-library";
import type { SceneDescription } from "../model";
import { bakeProceduralSolid } from "../procedural-solid";
import type { SceneryNode } from "../scenery-graph";
import type { LandscapeField } from "./landscape-fields";
import { place, setDressing, stone, v } from "./workshop";

const colliders = new Map<string, ReturnType<typeof bakeProceduralSolid>>();
/** The scenery field owns visibility and surface edits. Its lower-frequency
 * sibling supplies FLIP with cut-cell fractions in the solver's coordinates. */
export function landscape(
  s: SceneDescription,
  field: LandscapeField,
  nodes: SceneryNode[],
  materialId: number,
  withCollider: boolean,
) {
  const header = meshAssetHeader(field.asset);
  const [x, y, z] = header.origin.map((o, i) => o + (header.dimensions[i]! * header.cellSize) / 2);
  setDressing(s, [
    {
      kind: "field-program",
      id: field.asset,
      tags: ["static-environment"],
      place: place(v(x!, y!, z!)),
      program: { ops: [], result: 0, sampledVolume: { asset: field.asset } },
      material: stone(field.materials[0]!.baseColorLinear),
    },
    ...nodes,
  ]);
  if (!withCollider) return;
  const { width_m: w, height_m: height, depth_m: d } = s.container,
    h = s.voxelDomain.finestCellSize_m;
  const key = [field.asset, w, height, d, h, materialId].join("/");
  let baked = colliders.get(key);
  if (!baked) {
    baked = bakeProceduralSolid(
      [Math.round(w / h), Math.round(height / h), Math.round(d / h)],
      [h, h, h],
      ([i, j, k]) => field.distance(i * h - w / 2, j * h, k * h - d / 2) / h,
      materialId,
    );
    colliders.set(key, baked);
  }
  s.solidBoundary = baked.solidBoundary;
  s.solidVoxels = [...baked.solidVoxels];
  s.scenery = { ...s.scenery!, solidBoundarySurface: "scenery" };
}
