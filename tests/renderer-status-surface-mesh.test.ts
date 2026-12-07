import assert from "node:assert/strict";
import test from "node:test";
import {
  resolveEffectiveRendererStatus,
  surfaceMeshFirstBuildRunning,
  type EffectiveRendererConditions,
} from "../lib/core/renderer-status";
import { initialResourceReadiness, reduceGPUResourceEvidence, resourceCapabilityUsable } from "../lib/core/resource-readiness";
import type { SvoSurfaceMeshStatus } from "../lib/svo/features/primary-visibility/svo-surface-mesh";

// A frame the live SVO renderer encoded, with the mesh as its primary traversal.
const base: EffectiveRendererConditions = {
  pipelineAvailable: true, sourceAvailable: true, terrainSupported: true,
  materialsSupported: true, lightingSupported: true, svoEncoded: true,
};
const resolve = (surfaceMesh?: SvoSurfaceMeshStatus) => resolveEffectiveRendererStatus({ ...base, ...(surfaceMesh ? { surfaceMesh } : {}) });
// Canal Digger 1's first whole build, part-way through, as its receipt reports it.
const firstBuild: SvoSurfaceMeshStatus = {
  state: "pending", drawn: false, buildPhase: "extracting", buildKind: "initial",
  builds: 1, wholeBuilds: 0, incrementalBuilds: 0, completedBricks: 48128, totalBricks: 188961,
};

test("presentation stays pending until the first raster mesh build is drawn", () => {
  const status = resolve(firstBuild);
  assert.equal(status.state, "pending");
  assert.equal(status.failureReason, "surface-mesh-building");
  assert.equal(status.detail, `Building raster mesh · ${(48128).toLocaleString()} / ${(188961).toLocaleString()} bricks`);
  assert.equal(status.surfaceMesh, firstBuild, "the mesh receipt still reaches the panel");
  // The pipeline publishes a bare pending status before the GPU's first receipt.
  assert.equal(resolve({ state: "pending" }).detail, "Building raster mesh · 0 / … bricks");
  assert.equal(resolve({ ...firstBuild, buildPhase: "capacity" }).detail, "Expanding raster mesh storage");
  // A zeroed builder has not yet seen a complete voxel publication.
  assert.equal(resolve({ state: "blocked", fallbackReason: "publication", drawn: false }).state, "pending");
});

test("the first drawn mesh opens presentation, and later builds never hold it again", () => {
  assert.equal(resolve({ ...firstBuild, state: "ready", drawn: true, wholeBuilds: 1, buildPhase: "complete" }).state, "active");
  // An edit updates the drawn arena in place.
  assert.equal(resolve({ ...firstBuild, drawn: true, buildKind: "incremental", wholeBuilds: 1, incrementalBuilds: 3 }).state, "active");
  // A topology restart rebuilds the whole mesh with nothing drawn, but a build
  // has completed since the builder started: play keeps running through it.
  assert.equal(resolve({ ...firstBuild, wholeBuilds: 1 }).state, "active");
  assert.equal(resolve({ ...firstBuild, incrementalBuilds: 1 }).state, "active");
  assert.equal(resolve(undefined).state, "active", "a scene drawn without the mesh has nothing to wait for");
});

test("policy withholding and construction failure do not hold startup", () => {
  for (const fallbackReason of ["smooth", "inside-solid", "budget", "extraction"] as const) {
    const mesh: SvoSurfaceMeshStatus = { state: "blocked", fallbackReason, drawn: false, wholeBuilds: 0 };
    assert.equal(surfaceMeshFirstBuildRunning(mesh), false, fallbackReason);
    assert.equal(resolve(mesh).state, "active", fallbackReason);
  }
});

test("earlier causes keep their own status while the first mesh builds", () => {
  assert.equal(resolveEffectiveRendererStatus({ ...base, required: false, surfaceMesh: firstBuild }).state, "not-required");
  assert.equal(resolveEffectiveRendererStatus({ ...base, sourceAvailable: false, surfaceMesh: firstBuild }).failureReason, "missing-source");
  assert.equal(resolveEffectiveRendererStatus({ ...base, svoEncoded: false, surfaceMesh: firstBuild }).failureReason, "frame-rejected");
});

test("a building first mesh keeps the sparse presentation unusable, so transport stays closed", () => {
  const building = reduceGPUResourceEvidence(initialResourceReadiness(), null, resolve(firstBuild));
  assert.equal(resourceCapabilityUsable(building, "sparse-voxel-presentation"), false);
  assert.equal(building.svo.label, resolve(firstBuild).detail);
  const drawn = reduceGPUResourceEvidence(building, null, resolve({ ...firstBuild, state: "ready", drawn: true, wholeBuilds: 1 }));
  assert.equal(resourceCapabilityUsable(drawn, "sparse-voxel-presentation"), true);
});
