import assert from "node:assert/strict";
import test from "node:test";

import {
  SVO_SURFACE_MESH_BUILD_BRICKS_DRAWN_MAXIMUM,
  SVO_SURFACE_MESH_BUILD_BRICKS_INITIAL,
  SVO_SURFACE_MESH_BUILD_BRICKS_UNDRAWN_MAXIMUM,
  surfaceMeshAllowsLiveStartup,
  surfaceMeshBuildBricks,
  surfaceMeshBuildPresentations,
  surfaceMeshConstructionFailed,
  surfaceMeshGeometrySettled,
  surfaceMeshRampOnPublication,
} from "../lib/svo/features/primary-visibility/svo-surface-mesh";

test("camera withholding preserves settled geometry while pending and failed publications do not",()=>{
  assert.equal(surfaceMeshGeometrySettled(undefined),false);
  assert.equal(surfaceMeshGeometrySettled({state:"ready"}),true);
  for(const fallbackReason of ["inside-solid","smooth"] as const){
    assert.equal(surfaceMeshGeometrySettled({state:"blocked",fallbackReason,requirementComplete:true}),true);
    assert.equal(surfaceMeshGeometrySettled({state:"blocked",fallbackReason,requirementComplete:false}),false);
    assert.equal(surfaceMeshGeometrySettled({state:"pending",fallbackReason,requirementComplete:true}),false,"a host invalidation overrides an old complete receipt");
  }
  for(const fallbackReason of ["publication","budget","extraction"] as const)assert.equal(surfaceMeshGeometrySettled({state:"blocked",fallbackReason,requirementComplete:true}),false);
});

test("a build's first presentation extracts the cheap initial brick count", () => {
  assert.equal(surfaceMeshBuildBricks(0, true), SVO_SURFACE_MESH_BUILD_BRICKS_INITIAL);
  assert.equal(surfaceMeshBuildBricks(-3, false), SVO_SURFACE_MESH_BUILD_BRICKS_INITIAL);
  // One edit's re-extraction of a few hundred bricks completes in that one presentation.
  assert.equal(surfaceMeshBuildPresentations(SVO_SURFACE_MESH_BUILD_BRICKS_INITIAL - 1, true), 1);
});

test("bricks double per pending presentation and hold at the ceiling of the drawn or undrawn mesh", () => {
  assert.equal(surfaceMeshBuildBricks(1, true), 2 * SVO_SURFACE_MESH_BUILD_BRICKS_INITIAL);
  assert.equal(surfaceMeshBuildBricks(2, true), SVO_SURFACE_MESH_BUILD_BRICKS_DRAWN_MAXIMUM);
  assert.equal(surfaceMeshBuildBricks(40, true), SVO_SURFACE_MESH_BUILD_BRICKS_DRAWN_MAXIMUM);
  assert.equal(surfaceMeshBuildBricks(5, false), SVO_SURFACE_MESH_BUILD_BRICKS_UNDRAWN_MAXIMUM);
  assert.equal(surfaceMeshBuildBricks(1e9, false), SVO_SURFACE_MESH_BUILD_BRICKS_UNDRAWN_MAXIMUM);
  assert.ok(SVO_SURFACE_MESH_BUILD_BRICKS_DRAWN_MAXIMUM < SVO_SURFACE_MESH_BUILD_BRICKS_UNDRAWN_MAXIMUM);
});

test("hero-garden-hose-x10's whole-world build needs tens of presentations while undrawn", () => {
  // The captured build: 595,825 bricks at 2,048 per presentation was ~291
  // presentations, each paying the ~83 ms full-resolution fallback trace.
  const bricks = 595_825;
  const ramped = surfaceMeshBuildPresentations(bricks, false);
  assert.ok(ramped <= 45, `${ramped} presentations`);
  assert.ok(ramped >= Math.ceil(bricks / SVO_SURFACE_MESH_BUILD_BRICKS_UNDRAWN_MAXIMUM));
  // Beside a drawn mesh the same build is paced for interactivity instead.
  assert.ok(surfaceMeshBuildPresentations(bricks, true) >= Math.ceil(bricks / SVO_SURFACE_MESH_BUILD_BRICKS_DRAWN_MAXIMUM));
});

test("smooth reconstruction withholds the mesh by policy and must not halt live SVO startup", () => {
  const smooth = { state: "blocked" as const, fallbackReason: "smooth" as const };
  const inside = { state: "blocked" as const, fallbackReason: "inside-solid" as const };
  const waiting = { state: "blocked" as const, fallbackReason: "publication" as const };
  const budget = { state: "blocked" as const, fallbackReason: "budget" as const };
  const extraction = { state: "blocked" as const, fallbackReason: "extraction" as const };
  assert.equal(surfaceMeshConstructionFailed(smooth), false);
  assert.equal(surfaceMeshAllowsLiveStartup(smooth), true);
  assert.equal(surfaceMeshConstructionFailed(inside), false);
  assert.equal(surfaceMeshAllowsLiveStartup(inside), true);
  assert.equal(surfaceMeshConstructionFailed(waiting), false);
  assert.equal(surfaceMeshAllowsLiveStartup(waiting), false);
  assert.equal(surfaceMeshConstructionFailed(budget), true);
  assert.equal(surfaceMeshAllowsLiveStartup(budget), false);
  assert.equal(surfaceMeshConstructionFailed(extraction), true);
  assert.equal(surfaceMeshAllowsLiveStartup(extraction), false);
  assert.equal(surfaceMeshAllowsLiveStartup(undefined), true);
  assert.equal(surfaceMeshAllowsLiveStartup({ state: "ready" }), true);
  assert.equal(surfaceMeshAllowsLiveStartup({ state: "pending" }), false);
});

test("a player's edits restart a settled mesh's ramp but never a build under way", () => {
  assert.equal(surfaceMeshRampOnPublication({ state: "ready" }, 7), 0, "a settled mesh's next build starts cheap");
  assert.equal(surfaceMeshRampOnPublication(undefined, 7), 7);
  assert.equal(surfaceMeshRampOnPublication({ state: "pending" }, 7), 7);
  assert.equal(surfaceMeshRampOnPublication({ state: "blocked", fallbackReason: "budget", requirementComplete: true }, 7), 7);
  // Canal Digger's first build with its surrounds, the player digging every
  // fourth presentation: each dig publishes moved solids.
  const bricks = 862_046, cold = surfaceMeshBuildPresentations(bricks, false);
  const presentationsDigging = (rampOnPublication: (ramp: number) => number) => {
    let remaining = bricks, ramp = 0, presentation = 0;
    while (remaining > 0) {
      if (presentation % 4 === 0) ramp = rampOnPublication(ramp);
      remaining -= surfaceMeshBuildBricks(ramp, false); ramp += 1; presentation += 1;
    }
    return presentation;
  };
  assert.equal(presentationsDigging(ramp => surfaceMeshRampOnPublication({ state: "pending" }, ramp)), cold,
    "digging does not slow the build");
  // Restarting at every dig, as before, held the build to its first batches.
  assert.ok(presentationsDigging(() => 0) > 4 * cold);
});
