// uCapillary (velocity-kernels.wgsl.ts): with a surface tension the capillary kick is its own kernel, run directly
// before uTransfer, which leaves each face's kick in U0; uTransfer adds U0 on the same faces (V_FORCE_FACE_WGSL). A
// face where uTransfer adds U0 that uCapillary did not write this step would take a stale U0 (the last step's
// velocity) as a force.
//
// GPU (WEBGPU_NODE_MODULE), water-box-tank-fill (tiered, the nozzle, C pages and F bricks): at one step a test kernel
// poisons every U0 word of the F and C banks (2^100) right before uCapillary, and a check right after uTransfer latches
// UNSUPPORTED (info 0x43500000 | the word) on any US0 word that took it. With the poison before uCapillary no word does;
// the control poisons after uCapillary instead, so uTransfer adds the poison on every force face, and latches at that
// step (the poison and the check fire, and the check sees the faces). The steps before are the scene's own in both.
import assert from "node:assert/strict";
import test from "node:test";
import { getMethod } from "../../core/method-registry";
import { resolveMethodValues } from "../../core/method-contract";
import { sceneDocument } from "../../core/scene-definition";
import { getSceneDefinition } from "../../core/scenes";
import { fluidLatticeFarPhi } from "../../core/initial-liquid-lattice";
import { initializeRigidBodies } from "../../core/rigid-body";
import { BRICK_STRIDE, H } from "./brick-abi";
import { brickFluidStages } from "./brick-fluid-stages";
import { brickPressureSolver } from "./brick-pressure-solver";
import { brickSceneSetup } from "./brick-scene";
import { BrickNBFlipSolver } from "./brick-solver";
import type { BrickStagesFactory } from "./brick-stages";
import { CFG, type BrickPlacement } from "./brick-kernel";
import { FB, fluidKernel, fluidLayout } from "./fluid-grid.wgsl";
import "../index";

const GPU = { skip: !process.env.WEBGPU_NODE_MODULE };
const METHOD = "uniform-narrow-band-flip", SCENE = "water-box-tank-fill";
/** The step word (H.STEP) at which the poison and the check fire. */
const AT = 24;
const INFO = 0x43500000;

/** The scene's stage factory with the poison before uCapillary (or, the control, after it) and the check after
 * uTransfer. */
export function poisoned(control: boolean): BrickStagesFactory {
  const base = brickFluidStages!;
  const factory = (context: Parameters<BrickStagesFactory>[0]) => {
    const s = base(context), L = context.layout, F = fluidLayout(L, { tiered: s.tiered });
    const i = s.velocity.findIndex(p => p.kernel.label === "uCapillary"), j = s.velocity.findIndex(p => p.kernel.label === "uTransfer");
    assert.ok(i >= 0 && j === i + 1, "uCapillary runs directly before uTransfer");
    const banks = [L.base("vel", "F", "U0"), L.base("vel", "C", "U0")], checks = [L.base("vel", "F", "US0"), L.base("vel", "C", "US0")];
    const sizes = [3 * BRICK_STRIDE * L.cap.f, 3 * BRICK_STRIDE * L.cap.c], words = sizes[0]! + sizes[1]!;
    const groups = Math.ceil(words / 256), gx = Math.min(groups, 32768), gy = Math.ceil(groups / gx);
    const pick = (at: readonly number[]) => `let i=(wid.x+${gx}u*wid.y)*256u+lid;var w=0xffffffffu;if(i<${sizes[0]}u){w=${at[0]}u+i;}else if(i<${words}u){w=${at[1]}u+i-${sizes[0]}u;}`;
    const head = (name: string) => `@compute @workgroup_size(256) fn ${name}(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){\n if(atomicLoad(&nbSet[NB_H_STEP])!=${AT}u){return;}\n `;
    const poison = fluidKernel(L, F, "capPoison", [CFG, FB.set, FB.dir, FB.velRW], `${head("capPoison")}${pick(banks)}if(w!=0xffffffffu){vel[w]=bitcast<f32>(0x71800000u);}\n}`);
    // |US0| >= 2^97 (the exponent field: no fast-math NaN or magnitude folding).
    const check = fluidKernel(L, F, "capCheck", [CFG, FB.set, FB.dir, FB.velRW], `${head("capCheck")}${pick(checks)}if(w!=0xffffffffu&&((bitcast<u32>(vel[w])>>23u)&0xffu)>=0xe0u){nbFail(NB_FAIL_UNSUPPORTED,${INFO}u|min(i,0xfffffu));}\n}`);
    const at = (kernel: typeof poison): BrickPlacement => ({ kernel, dispatch: { direct: [gx, gy, 1] } });
    const cap = s.velocity[i]!, velocity = [...s.velocity.slice(0, i), ...(control ? [cap, at(poison)] : [at(poison), cap]), s.velocity[j]!, at(check), ...s.velocity.slice(j + 1)];
    // The transfer phase's seam takes the added placements.
    let end = 0;
    const seams = s.seams?.velocity?.map(seam => { const from = end; end += seam.count; return from <= i && i < end ? { ...seam, count: seam.count + 2 } : seam; });
    return { ...s, velocity, ...(seams ? { seams: { ...s.seams, velocity: seams } } : {}) };
  };
  return Object.assign(factory, base.tiered === undefined ? {} : { tiered: base.tiered });
}

test("uCapillary (GPU): no face uTransfer forces takes a U0 that uCapillary did not write this step (U0 poisoned before it; the control, poisoned after it, latches)", GPU, async () => {
  const { withUniformDevice } = await import("../../../tests/helpers/uniform-geometric");
  await withUniformDevice("uCapillary poison", async device => {
    const method = getMethod(METHOD), definition = getSceneDefinition(SCENE), scene = sceneDocument(definition);
    assert.ok((scene.fluid?.surfaceTension_N_m ?? 0) > 0, `${SCENE} has a surface tension`);
    const profile = definition.methodProfile, quality = profile?.methodId === METHOD ? profile.quality : "balanced";
    const values = resolveMethodValues(method, quality, { ...method.appDefaults, ...(profile?.methodId === METHOD ? profile.overrides : {}), engine: "brick" });
    const { setup, gaps } = brickSceneSetup(scene, values);
    assert.ok(setup && !gaps.length, gaps.join("; "));
    const fails: Record<string, number[]> = {};
    for (const control of [false, true]) {
      const solver = await BrickNBFlipSolver.create(device, { setup, stages: poisoned(control), solver: brickPressureSolver!, values, quality, farPhi_m: fluidLatticeFarPhi(scene), rigid: scene });
      try {
        await solver.waitForSimulationReady?.();
        const e = solver.brickEngine, bodies = initializeRigidBodies(scene.rigidBodies ?? []);
        let header = await e.read("set", 0, 4), guard = 0;
        // Step until the step word passes AT: the step that ran with it is the poisoned one.
        while (header[H.STEP]! <= AT && header[H.FAIL] === 0) {
          assert.ok(++guard < 4 * AT, "the step word advances");
          assert.ok(solver.advanceTo((solver.info.submittedTime_s ?? 0) + setup.dt_s, bodies), "the solver steps");
          await e.fence();
          header = await e.read("set", 0, 4);
        }
        fails[String(control)] = [header[H.FAIL]!, header[H.FAIL_INFO]!, header[H.STEP]!];
      } finally { solver.destroy(); }
    }
    const [fail, info, step] = fails.false!, [cFail, cInfo, cStep] = fails.true!;
    const hex = (x: number) => `0x${(x >>> 0).toString(16)}`;
    console.log(`uCapillary poison: before uCapillary FAIL ${hex(fail!)} info ${hex(info!)} at step word ${step}; after it (control), FAIL ${hex(cFail!)} info ${hex(cInfo!)} at ${cStep}`);
    assert.equal(fail, 0, `a forced face took a poisoned U0 (info ${hex(info!)})`);
    assert.ok(step! > AT, "the poisoned step ran");
    assert.ok(cFail !== 0 && (cInfo! & 0xfff00000) === INFO && cStep === AT + 1, `the control latches the check (FAIL ${hex(cFail!)} info ${hex(cInfo!)})`);
  });
});
