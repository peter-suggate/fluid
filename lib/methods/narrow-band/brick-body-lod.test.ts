/**
 * A body's dry tiles at 4h (lane A2, 2026-12-01; every body, moving or not, lane B 2026-12-05). The census's body rule
 * (cdBodyHeld) holds a tile h only when it is band or liquid: a dry tile of a body's brick is a static cut brick's dry tile
 * (no pressure row; a liquid native row in a body's brick latches in rowsC). Before, every tile of a stamped brick was
 * h, those tiles' rings stayed resident, and setMark marked the ring bricks near the body in turn: the awning's whole
 * canopy and posts were h (6511 h tiles at step 300, 3770 of them dry; 2908 now, F 2004 to 1433).
 * - CPU: the rule's early return in censusDecide; setMark marks a body's 4h tile without latching (0xb3 retired); the
 *   operator has no body tile latch.
 * - GPU: the awning (five static bodies under rain) runs 90 steps with no latch, and a stamped brick holds 4h tiles.
 */
import assert from "node:assert/strict";
import test from "node:test";
import { getMethod } from "../../core/method-registry";
import { resolveMethodValues } from "../../core/method-contract";
import { sceneDocument } from "../../core/scene-definition";
import { getSceneDefinition } from "../../core/scenes";
import { initializeRigidBodies } from "../../core/rigid-body";
import { BrickLayout, F_CLASS, H, LIST, REC } from "./brick-abi";
import { brickSetKernels } from "./brick-set.wgsl";
import { brickCensusKernels } from "./brick-census.wgsl";
import { snapshot } from "./brick-readback";
import type { BrickNBFlipSolver } from "./brick-solver";
import "../index";

const GPU = { skip: !process.env.WEBGPU_NODE_MODULE };
const METHOD = "uniform-narrow-band-flip";

test("body LOD: a dry tile is held by nothing; setMark marks a 4h tile without a latch", async () => {
  const frame = { frame_m: [0, 0, 0] as const, h_m: 0.02 };
  const L = new BrickLayout({ lattice: [64, 64, 64], f: 64, c: 8, b: 16, k: 64, particles: 1024 });
  const decide = brickCensusKernels(L, { tiered: true, bodies: frame }).censusDecide.code;
  const held = decide.slice(decide.indexOf("fn cdBodyHeld("), decide.indexOf("const CD_SLACK"));
  assert.ok(held.includes("if(!ring){return false;}"), "cdBodyHeld returns before the stamp and mark tests");
  assert.ok(held.indexOf("if(!ring){return false;}") < held.indexOf("NB_CLASS_NEAR_BODY|NB_CLASS_BODY_WAS"), "before the stamped-brick test");
  // Lane B (2026-12-05): a body's motion holds no dry tile, and the brick test is the mark's (setMark's NEAR_BODY
  // criterion, the stamp's entry test), not the looser BMASK bound.
  assert.ok(!held.includes("moving"), "no moving-body hold");
  assert.ok(!held.includes("pbBrickCandidates") && held.includes("pbBrickMarkTile(8*nb,n&7u)"), "the 8 bricks' marks");
  const { brickBodyKernels } = await import("./bodies-stage.wgsl");
  const stamp = brickBodyKernels(L, frame, { openTop: false }).bodyStamp.code;
  assert.ok(stamp.includes("if(pbBrickMarkTile(nbFOrigin(s),t)){go=true;break;}"), "the stamp's entry test is the mark");
  assert.ok(decide.includes("cdBodyHeld(t,band||cdTileLiquid(t))"), "ring: band or liquid");
  const mark = brickSetKernels(L, { tiered: true, bodies: frame }).setMark.code;
  assert.ok(mark.includes("if(pbBrickMarkTile(o,t)){atomicOr(&wBody,1u<<t);}"), "setMark marks the tile");
  assert.ok(!mark.includes("0xb3000000u"), "no 0xb3 latch");
});

test("body LOD (GPU): the awning runs 90 steps with no latch, its stamped bricks holding 4h tiles", GPU, async () => {
  const { withUniformDevice } = await import("../../../tests/helpers/uniform-geometric");
  const sceneId = "monsoon-market-awning", method = getMethod(METHOD), definition = getSceneDefinition(sceneId), scene = sceneDocument(definition);
  const profile = definition.methodProfile, quality = profile?.methodId === METHOD ? profile.quality : "balanced";
  const values = resolveMethodValues(method, quality, { ...method.appDefaults, ...(profile?.methodId === METHOD ? profile.overrides : {}), engine: "brick" });
  await withUniformDevice(`body LOD ${sceneId}`, async device => {
    const s = await method.createSolverAsync!(device, scene, quality, values, undefined, () => {}) as BrickNBFlipSolver;
    try {
      await s.waitForSimulationReady?.();
      s.setPresentationEnabled?.(false);
      const bodies = initializeRigidBodies(scene.rigidBodies ?? []), e = s.brickEngine;
      assert.ok(bodies.length > 0 && bodies.every(b => b.description.motion === "static"), `${sceneId}: static bodies`);
      for (let k = 1; k <= 90; k++) {
        while (!s.advanceTo(k / 60 + 1e-12, bodies)) {
          if (s.info.simulationFailure) throw new Error(`${sceneId} step ${k}: ${s.info.simulationFailure.message}`);
          await new Promise<void>(r => setImmediate(r));
        }
        if (k % 15 === 0) {
          const h = await e.read("set", 0, 256);
          assert.equal(h[H.FAIL], 0, `step ${k}: FAIL 0x${h[H.FAIL]!.toString(16)} info 0x${h[H.FAIL_INFO]!.toString(16)}`);
        }
      }
      await e.fence(); await e.assertHealthy();
      const sn = await snapshot(e), L = e.layout;
      let stamped = 0, partial = 0;
      for (const fs of sn.list(LIST.F_ALL)) {
        const r = L.dir.frec + 32 * fs;
        if ((sn.dir[r + REC.CLASS]! & F_CLASS.NEAR_BODY) === 0) continue;
        stamped++; if ((sn.dir[r + REC.MASK]! & 0xff) !== 0xff) partial++;
      }
      console.log(`awning step 90: F ${sn.list(LIST.F_ALL).length}, NEAR_BODY ${stamped}, of them with a 4h tile ${partial}`);
      assert.ok(stamped > 0 && partial > 0, `stamped bricks with a 4h tile: ${partial} of ${stamped}`);
    } finally { s.destroy(); }
  });
});
