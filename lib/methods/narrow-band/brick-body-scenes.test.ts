/**
 * Body scenes on the brick engine, end to end through the method's createSolverAsync (lane W2, 2026-12-01):
 * - dam-break-boxes: the front box, pushed by the dam into the container's z wall (box 40 cells on a 64-cell lattice),
 *   ran past step 23. The body mark (pbBrickMarkTile) took tiles past the box, in the pages' padding, which no census
 *   decides (cdTile's box), so setMark marked a 4h tile there and latched 0xb3. The mark now takes the box's tiles only.
 * - An empty roster (036c164b): with no body on, the census's body rule still holds a stamped brick (NEAR_BODY or
 *   BODY_WAS) h until the bodies stage clears its cut. Stepped from the boot with no body, and with the body removed
 *   mid-run, the scene latches nothing.
 * - paddleboats (lane A2, 2026-12-01): a paddle wheel's blades are motor-attached to a free hull. The solve kept them
 *   explicit, so their pressure impulse reached the hull a step late through its ~1 m lever arm: the added-mass mode
 *   (hull pitch rate flipping sign each step, bursts to 1.4 rad/s, the blades' surface speed doubled, spray to the
 *   open top's last layer, FAIL.REACH in 2 of 3 150-step runs). The blades' rows are now the hull's in the solve
 *   (pressure-mgpcg.ts mbOwner): the hull's pitch rate changes smoothly. The test is one hull and one wide blade in a
 *   3.2 m tank (paddleboats' cell, depth and hull), 40 steps: before, the pitch rate flipped by up to 0.84 rad/s a step
 *   (steps 11-24, the blade half in); a static hull's run is bit-unchanged by the change.
 * The CPU test pins the mark's box in both modules that read it (setMark and censusDecide).
 */
import assert from "node:assert/strict";
import test from "node:test";
import { getMethod } from "../../core/method-registry";
import { resolveMethodValues } from "../../core/method-contract";
import { sceneDocument } from "../../core/scene-definition";
import { getSceneDefinition } from "../../core/scenes";
import type { SceneDefinition } from "../../core/scene-definition";
import { createPaddleboatsScene } from "../../core/paddleboats-scene";
import { rigidMotorPose } from "../../core/rigid-motor";
import { solidVoxelShellForScene } from "../../core/scene-lattice";
import { studioStageSceneryGraph } from "../../core/studio-stage-scene";
import { initializeRigidBodies, type RigidBodyState } from "../../core/rigid-body";
import { BrickLayout, H } from "./brick-abi";
import { brickSetKernels } from "./brick-set.wgsl";
import { brickCensusKernels } from "./brick-census.wgsl";
import type { BrickNBFlipSolver } from "./brick-solver";
import "../index";

const GPU = { skip: !process.env.WEBGPU_NODE_MODULE };
const METHOD = "uniform-narrow-band-flip";

test("body scenes: the body mark takes the box's tiles only, in setMark and in the census's body rule", () => {
  const frame = { frame_m: [0, 0, 0] as const, h_m: 0.02 };
  for (const box of [[64, 48, 40], undefined] as const) {
    const L = new BrickLayout({ lattice: [64, 64, 64], ...(box ? { box } : {}), f: 64, c: 8, b: 16, k: 64, particles: 1024 });
    const wall = box ? "NB_BOX" : "NB_LATTICE";
    const mark = brickSetKernels(L, { tiered: true, bodies: frame }).setMark.code;
    const decide = brickCensusKernels(L, { tiered: true, bodies: frame }).censusDecide.code;
    for (const [name, code] of [["setMark", mark], ["censusDecide", decide]] as const) {
      const fn = code.slice(code.indexOf("fn pbBrickMarkTile("), code.indexOf("pbBodyMarkTile(low", code.indexOf("fn pbBrickMarkTile(")));
      assert.ok(fn.includes(`if(!(all(c>=vec3i(0))&&all(c<${wall}))){return false;}`), `${name}: the mark's box is ${wall}`);
      assert.ok(!fn.includes("nbInLattice(c)"), `${name}: not the lattice`);
    }
    // The census's tile domain is the same box.
    assert.ok(decide.includes(`all(4*t<${wall})`), `censusDecide's cdTile box is ${wall}`);
  }
});

/** Steps a scene (a catalog id or a definition) `steps` frames on the brick engine, the roster of frame k `roster(k)`; returns the header. */
async function run(sceneOf: string | SceneDefinition, steps: number, roster: (k: number, bodies: readonly RigidBodyState[]) => readonly RigidBodyState[],
  each?: (k: number, s: BrickNBFlipSolver) => Promise<void>) {
  const { withUniformDevice } = await import("../../../tests/helpers/uniform-geometric");
  const definition = typeof sceneOf === "string" ? getSceneDefinition(sceneOf) : sceneOf, sceneId = definition.id;
  const method = getMethod(METHOD), scene = sceneDocument(definition);
  const profile = definition.methodProfile, quality = profile?.methodId === METHOD ? profile.quality : "balanced";
  const values = resolveMethodValues(method, quality, { ...method.appDefaults, ...(profile?.methodId === METHOD ? profile.overrides : {}), engine: "brick" });
  let header: Uint32Array | undefined;
  await withUniformDevice(`body scene ${sceneId}`, async device => {
    const s = await method.createSolverAsync!(device, scene, quality, values, undefined, () => {}) as BrickNBFlipSolver;
    try {
      assert.ok("brickEngine" in s, `${sceneId} runs on the brick engine`);
      await s.waitForSimulationReady?.();
      s.setPresentationEnabled?.(false);
      const bodies = initializeRigidBodies(scene.rigidBodies ?? []), e = s.brickEngine;
      assert.ok(bodies.length > 0, `${sceneId} has bodies`);
      for (let k = 1; k <= steps; k++) {
        while (!s.advanceTo(k / 60 + 1e-12, roster(k, bodies) as RigidBodyState[])) {
          if (s.info.simulationFailure) throw new Error(`${sceneId} step ${k}: ${s.info.simulationFailure.message}`);
          await new Promise<void>(r => setImmediate(r));
        }
        await each?.(k, s);
        if (k % 10 === 0 || k === steps) {
          const h = await e.read("set", 0, 256);
          assert.equal(h[H.FAIL], 0, `${sceneId} step ${k}: FAIL 0x${h[H.FAIL]!.toString(16)} info 0x${h[H.FAIL_INFO]!.toString(16)}`);
        }
      }
      await e.fence(); await e.assertHealthy();
      header = await e.read("set", 0, 256);
    } finally { s.destroy(); }
  });
  return header!;
}

test("body scenes (GPU): dam-break-boxes runs 40 steps, its front box pushed into the z wall, with no latch", GPU, async () => {
  const h = await run("dam-break-boxes", 40, (_, bodies) => bodies);
  console.log(`dam-break-boxes step 40: F ${h[H.LIVE_F]} K ${h[H.LIVE_K]} peak F ${h[H.PEAK_F]} K ${h[H.PEAK_K]}`);
});

test("body scenes (GPU): rigid-hydrostatic with an empty roster from the boot, and with its body removed at step 10, latches nothing", GPU, async () => {
  const empty = await run("rigid-hydrostatic", 20, () => []);
  const removed = await run("rigid-hydrostatic", 20, (k, bodies) => (k <= 10 ? bodies : []));
  console.log(`rigid-hydrostatic step 20: empty roster F ${empty[H.LIVE_F]} K ${empty[H.LIVE_K]}; removed at 10 F ${removed[H.LIVE_F]} K ${removed[H.LIVE_K]}`);
});

/** Paddleboats' first hull and one wide blade of its wheel, at its cell, depth, open top and throttle, in a 3.2 x 1.6 m tank
 *  (128 x 32 x 64 cells). The brick pools come from the sizing rule. */
function oneBladeBoat(): SceneDefinition {
  return { ...getSceneDefinition("paddleboats"), id: "paddleboat-one-blade", build: () => {
    const s = createPaddleboatsScene();
    s.container = { ...s.container, width_m: 3.2, depth_m: 1.6 };
    s.solidVoxels = [...solidVoxelShellForScene(s)];
    const stage = studioStageSceneryGraph(s);
    s.scenery = { ...stage, nodes: stage.nodes.filter(node => node.kind === "room-shell" || node.id === "stage/floor") };
    delete s.fluid.brickPools;
    const dx = 0.4 - s.rigidBodies[0]!.position_m.x;
    s.rigidBodies = s.rigidBodies.slice(0, 2).map(b => ({ ...b, position_m: { ...b.position_m, x: b.position_m.x + dx } }));
    // One blade twice paddleboats' chord and span, on the hull's centreline: at 45 degrees its face-on added inertia
    // about the hull (~ rho pi/4 c^2 b r^2 cos^2, ~26 kg m^2) is ~3x the hull's (~9 kg m^2), past what an explicit blade
    // impulse leaves stable, as paddleboats' eight blades together are when two per wheel are half in.
    const blade = s.rigidBodies[1]!, motorAttachment = { ...blade.motorAttachment!, pivot_m: { ...blade.motorAttachment!.pivot_m, z: 0 } };
    s.rigidBodies[1] = { ...blade, dimensions_m: { ...blade.dimensions_m, x: 0.26, z: 1.0 }, motorAttachment, ...rigidMotorPose(s.rigidBodies[0]!, motorAttachment, 0) };
    return s;
  } };
}

test("body scenes (GPU): a free hull turns smoothly with its motor blade in the solve (no added-mass flip), 40 steps", GPU, async () => {
  const wz: number[] = [];
  await run(oneBladeBoat(), 40, (_, bodies) => bodies, async (_, s) => {
    wz.push(new Float32Array((await s.rigidBodies!.save()).buffer)[18]!);
  });
  const jump = Math.max(...wz.slice(1).map((x, i) => Math.abs(x - wz[i]!)));
  console.log(`one-blade boat: largest step-to-step hull pitch-rate change ${jump.toFixed(3)} rad/s over 40 steps`);
  assert.ok(jump < 0.2, `hull pitch rate jumps ${jump} rad/s in a step`);
});
