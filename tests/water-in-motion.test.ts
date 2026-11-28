import assert from "node:assert/strict";
import test from "node:test";
import { parseScene, serializeScene, validateScene } from "../lib/core/model";
import {
  sceneDocument,
  scenePreviewDocument,
} from "../lib/core/scene-definition";
import { waterInMotion } from "../lib/core/water-in-motion";
import { meshAssetVolume } from "../lib/core/imported-assets/asset-library";
import { sampleMeshVolume } from "../lib/core/imported-assets/mesh-volume";
import { visibleToolSurface } from "../lib/core/voxel-editor/surface";
import { createEditorHistoryStore } from "../lib/core/stores/history-store";
import { registerSceneMeshAssets } from "../tools/blender/register-assets";
import {
  sceneWithSolidStroke,
  sampleSolidWorld,
  solidWorldForScene,
} from "../lib/core/solid-world";
import { sceneSceneryGraph } from "../lib/core/scenery-edit";

test("all six water studies publish valid narrow-band FLIP documents and metre-space native assets", () => {
  assert.equal(waterInMotion.length, 6);
  for (const definition of waterInMotion) {
    const scene = scenePreviewDocument(definition);
    assert.deepEqual(validateScene(scene), [], definition.id);
    assert.equal(
      definition.methodProfile?.methodId,
      "uniform-narrow-band-flip",
    );
    for (const node of sceneSceneryGraph(scene).nodes)
      if (node.kind === "field-program") {
        assert.equal(node.place?.units, "metres");
        assert.equal(node.place?.scale ?? 1, 1);
      }
  }
});

test("cutting the heron mould opens the collision field and preserves the original detailed surface through save and undo", async () => {
  const def = waterInMotion.find((s) => s.id === "bronze-pour")!;
  const original = sceneDocument(def);
  await registerSceneMeshAssets(original);
  const ray = (x: number) => ({
    origin: { x, y: 2, z: 0.04 },
    direction: { x: 0, y: -1, z: 0 },
  });
  const before = visibleToolSurface(original, ray(1.72)),
    unchanged = visibleToolSurface(original, ray(2.3));
  assert.equal(before?.scenery, "heron-sand-mould");
  assert.ok(Math.abs(before!.point.y - 0.89) < 0.025);
  const h = original.voxelDomain.finestCellSize_m;
  const cell = (x: number, y: number, z: number): [number, number, number] => [
    Math.floor((x + 3) / h),
    Math.floor(y / h),
    Math.floor((z + 2.25) / h),
  ];
  const edited = sceneWithSolidStroke(original, [
    {
      operation: "clear",
      affectsScenery: true,
      minimum: cell(1.52, 0.47, -0.13),
      maximumExclusive: cell(1.93, 1.1, 0.21),
    },
  ]);
  const after = visibleToolSurface(edited, ray(1.72));
  assert.ok(after && before && after.point.y < before.point.y - 0.35);
  const at = cell(1.72, 0.76, 0.04);
  assert.ok(
    sampleSolidWorld(solidWorldForScene(original), at).solidFraction > 0,
  );
  assert.equal(
    sampleSolidWorld(solidWorldForScene(edited), at).solidFraction,
    0,
  );
  assert.equal(edited.scenery, original.scenery);
  assert.deepEqual(visibleToolSurface(edited, ray(2.3)), unchanged);
  const native = meshAssetVolume("heron-sand-mould");
  const material = sampleMeshVolume(native, [2.3, 0.89, 0.04]);
  assert.ok(material.material > 0);
  const saved = parseScene(serializeScene(edited));
  assert.deepEqual(visibleToolSurface(saved, ray(1.72)), after);
  assert.deepEqual(visibleToolSurface(saved, ray(2.3)), unchanged);
  const history = createEditorHistoryStore();
  history
    .getState()
    .record({ label: "Cut mould", scene: original, presetId: def.id });
  const undo = history
    .getState()
    .undo({ label: "Cut mould", scene: edited, presetId: def.id })!.scene;
  assert.deepEqual(visibleToolSurface(undo, ray(1.72)), before);
  assert.deepEqual(
    sampleMeshVolume(meshAssetVolume("heron-sand-mould"), [2.3, 0.89, 0.04]),
    material,
  );
});

test("the nozzle, sluice and canopy controls fit the running brick solver", async () => {
  const { brickControlsChanged } =
    await import("../lib/methods/narrow-band/brick-solver");
  const orrery = scenePreviewDocument(
    waterInMotion.find((s) => s.id === "brass-orrery")!,
  );
  const aim = { ...orrery.fluid.inflow!, center_m: { x: -0.36, y: 3.4, z: 0 } };
  assert.ok(
    brickControlsChanged(
      { ...orrery, fluid: { ...orrery.fluid, inflow: aim } },
      orrery,
    ),
  );
  assert.ok(
    brickControlsChanged(
      {
        ...orrery,
        fluid: { ...orrery.fluid, inflow: { ...aim, enabled: false } },
      },
      orrery,
    ),
  );
  assert.equal(
    brickControlsChanged(
      {
        ...orrery,
        fluid: { ...orrery.fluid, inflow: { ...aim, radius_m: 0.9 } },
      },
      orrery,
    ),
    false,
  );
  // A bearing's neutral angle is a live control: the upper scoop's, here.
  const scoop = orrery.rigidBodies.findIndex((b) => b.springHingeZ);
  const turned = orrery.rigidBodies.map((b, i) =>
    i === scoop
      ? { ...b, springHingeZ: { ...b.springHingeZ!, neutral_rad: 0.3 } }
      : b,
  );
  assert.ok(brickControlsChanged({ ...orrery, rigidBodies: turned }, orrery));
  assert.equal(
    brickControlsChanged(
      { ...orrery, rigidBodies: turned.filter((_, i) => i !== scoop) },
      orrery,
    ),
    false,
  );
});
