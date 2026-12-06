// A sealed liquid pocket on the running brick engine (pressure-floating-composite.wgsl.ts): a game's fill strokes close
// a hollow stone box over the collapsing dam's moving water, live (Canal Digger's build mode, Dam Keeper's patches).
// The box's interior is a component of the composite rows no Dirichlet face reaches: as built its operator is singular
// and its data incompatible, and the solve capped every step from the seal and latched FAIL 0x450 (info 0x4c540000) 15
// steps later. With the floating components the interior takes compatible data and its root's pin to its last
// pressure, and the run goes on: 60 steps after the seal latch nothing, and the solve caps no more often than on the
// same box with one lid cell left open (the control, run first in the same test, where nothing floats).
import assert from "node:assert/strict";
import test from "node:test";
import "../index";

const GPU = { skip: !process.env.WEBGPU_NODE_MODULE };

test("brick sealed pocket (GPU): a hollow stone box sealed live over moving water runs 60 steps, floating, capped as the open-lid control", GPU, async () => {
  const { withUniformDevice } = await import("../../../tests/helpers/uniform-geometric");
  const { getMethod } = await import("../../core/method-registry");
  const { resolveMethodValues } = await import("../../core/method-contract");
  const { sceneDocument } = await import("../../core/scene-definition");
  const { getSceneDefinition } = await import("../../core/scenes");
  const { sceneWithSolidStroke } = await import("../../core/solid-world");
  const { H } = await import("./brick-abi");
  const { mgLayout, MG_HEADER } = await import("./pressure-mgpcg");
  const { createBrickSolver } = await import("./brick-method");

  const METHOD = "uniform-narrow-band-flip", method = getMethod(METHOD), definition = getSceneDefinition("minimal-power-dam-break-64");
  const scene0 = sceneDocument(definition);
  scene0.fluid.brickPools = { f: 729, c: 27, b: 16, k: 160, particles: 600000 };
  scene0.duration_s = 3;
  const profile = definition.methodProfile, quality = profile?.methodId === METHOD ? profile.quality : "balanced";
  const values = resolveMethodValues(method, quality, { ...method.appDefaults, ...(profile?.methodId === METHOD ? profile.overrides : {}), engine: "brick" }) as Record<string, unknown>;
  // The shell [9, 0, 9]-[21, 9, 21] on the floor inside the column (x, z < 40, 4h there), its interior [10, 0, 10]-[20, 8, 20]
  // (800 cells) full of the column's water when the lid closes.
  const SEAL = 20, AFTER = 60, INTERIOR = 10 * 8 * 10, CAP_MARGIN = 4;
  const sealed = sceneWithSolidStroke(scene0, [
    { operation: "fill", minimum: [9, 0, 9], maximumExclusive: [21, 9, 21], materialId: 2 },
    { operation: "clear", minimum: [10, 0, 10], maximumExclusive: [20, 8, 20] },
  ]);

  // The control: the same box with one lid cell left open (the interior reaches the air through it).
  const opened = sceneWithSolidStroke(scene0, [
    { operation: "fill", minimum: [9, 0, 9], maximumExclusive: [21, 9, 21], materialId: 2 },
    { operation: "clear", minimum: [10, 0, 10], maximumExclusive: [20, 8, 20] },
    { operation: "clear", minimum: [15, 8, 15], maximumExclusive: [16, 9, 16] },
  ]);

  await withUniformDevice("brick sealed pocket", async device => {
    const run = async (edited: typeof sealed, name: string) => {
      const s = await createBrickSolver(device, scene0, values, quality);
      await s.waitForSimulationReady();
      s.setPresentationEnabled?.(false);
      const e = s.brickEngine!, FL = mgLayout(e.layout).top.FL;
      const header = async () => { await e.fence(); const h = await e.read("set", 0, 192); return { fail: h[H.FAIL]!, info: h[H.FAIL_INFO]!, capped: h[MG_HEADER.CAPPED]! }; };
      let cappedAtSeal = 0, floatingSteps = 0, maxRows = 0;
      for (let k = 1; k <= SEAL + AFTER; k++) {
        if (k === SEAL) {
          cappedAtSeal = (await header()).capped;
          s.validateLiveSolidEdit(edited);
          assert.notEqual(s.applySceneUniforms(edited), false, `${name}: the edit is taken live`);
        }
        while (!s.advanceTo(k / 60 + 1e-12, [])) {
          assert.equal(s.info.simulationFailure, undefined, `${name} step ${k}: ${s.info.simulationFailure?.message}`);
          await new Promise<void>(r => setImmediate(r));
        }
        if (k < SEAL) continue;
        const h = await header(), fl = await e.read("pmgTop", FL, 4);
        assert.equal(h.fail, 0, `${name} step ${k}: FAIL 0x${h.fail.toString(16)} info 0x${h.info.toString(16)}`);
        if (fl[1]! > 0) { floatingSteps++; maxRows = Math.max(maxRows, fl[2]!); }
      }
      const capped = (await header()).capped - cappedAtSeal;
      console.log(`# ${name}: ${floatingSteps} of ${AFTER + 1} steps with a floating component (at most ${maxRows} rows), ${capped} capped solves after the edit`);
      s.destroy();
      return { capped, floatingSteps, maxRows };
    };
    const control = await run(opened, "open lid"), pocket = await run(sealed, "sealed");
    // The open box is anchored through its hole: nothing floats.
    assert.equal(control.floatingSteps, 0, "the open-lid control has no floating component");
    // The pocket floats on every step from the seal (its rows: the interior's cells, h and native).
    assert.equal(pocket.floatingSteps, AFTER + 1, "a floating component on every step from the seal");
    assert.ok(pocket.maxRows > 0 && pocket.maxRows <= INTERIOR, `${pocket.maxRows} floating rows`);
    // As built every solve from the seal capped; now the sealed box converges as the open one does, within a fixed margin
    // (the capped count varies by a few solves from run to run on the same scene).
    assert.ok(pocket.capped <= control.capped + CAP_MARGIN, `${pocket.capped} capped solves sealed against ${control.capped} open`);
  });
});
