/**
 * A game's river gate is run state on the fluid steps, never a document write.
 *
 * Dam Keeper's gate (game.fluid-gate) switches the authored inflow off when the first wave ends (10 s). That toggle
 * used to go through applyRuntimeControl into the scene store, so it
 * - became a `scene.fluid.inflow` override in the address bar, which any reload or URL hydration baked into the
 *   document: the round reset to t = 0 with the river off ("Inflow scene reset at t = 0");
 * - left a solver built from that document unable to switch the river back on without a rebuild (a re-voxelize on Play);
 * - changed the document under any game edit still being accepted, which then failed at commit ("Game edit refused:
 *   Scene changed during the stroke.") and paused the round, the GPU already holding the edit the document refused.
 * These drive the real controller (its capability bindings and its live solid-edit path) with a dry fluid.
 */
import "../lib/methods";
import assert from "node:assert/strict";
import test from "node:test";
import { simulation } from "../lib/core/simulation/controller";
import { sceneDocument } from "../lib/core/scene-definition";
import { getSceneDefinition } from "../lib/core/scenes";
import { parseMethodQueryState, serializeQueryState } from "../lib/core/url-state";
import { SceneInteractionHost } from "../lib/interaction/runtime/host";
import { gatedInflow, type FluidInflowGate, type FluidStepRequest } from "../lib/interaction/runtime/physics";
import { validateScene, type FluidInflow } from "../lib/core/model";
import { createEmptyScene } from "../lib/core/empty-scene";
import { gameEntity, volumeSensorKind } from "../lib/games/kit";

const zero = { x: 0, y: 0, z: 0 };
/** A dry fluid that records each change of the gate its steps carry. */
const dryFluid = (gates: { at: number; gate: FluidInflowGate | undefined }[]) => ({
  isReady: () => true,
  step: async (r: FluidStepRequest) => {
    const last = gates.at(-1);
    if (!last || JSON.stringify(last.gate) !== JSON.stringify(r.inflow)) gates.push({ at: r.time_s, gate: r.inflow });
    return {
      exchanges: r.bodies.map(b => ({ generation: r.generation, tick: r.tick, solidRevision: r.solidRevision, bodyId: b.description.id,
        bodyGeneration: r.bodyGenerations?.[b.description.id] ?? 0, linearImpulse_N_s: zero, angularImpulse_N_m_s: zero, displacedVolume_m3: 0,
        fluidVelocity_m_s: zero, policy: "pressure-traction" as const })),
      volumes: Object.fromEntries((r.volumeProbes ?? []).map(p => [p.id, 0])),
    };
  },
});

test("a gate that agrees with the authored inflow is no difference; one that differs switches or aims it", () => {
  const authored: FluidInflow = { center_m: { x: -1.9, y: 0.95, z: 0 }, radius_m: 0.05, length_m: 0.05, velocity_m_s: { x: 0.9, y: -0.2, z: 0 },
    start_s: 0, end_s: 130, ramp_s: 0.5 };
  assert.equal(gatedInflow(authored, undefined), authored);
  assert.equal(gatedInflow(authored, { enabled: true }), authored, "an inflow that leaves enabled unset is on");
  assert.equal(gatedInflow(authored, { enabled: true, center_m: { ...authored.center_m } }), authored);
  assert.deepEqual(gatedInflow(authored, { enabled: false }), { ...authored, enabled: false });
  assert.deepEqual(gatedInflow(authored, { enabled: true, center_m: { x: -1.8, y: 0.95, z: 0 } }),
    { ...authored, enabled: true, center_m: { x: -1.8, y: 0.95, z: 0 } });
  assert.equal(gatedInflow({ ...authored, enabled: false }, { enabled: false }).enabled, false);
});

test("Dam Keeper plays past its first wave: the river's toggle rides the steps, and the scene, the address and an edit in flight are untouched", async () => {
  const session = simulation.session();
  const scene = sceneDocument(getSceneDefinition("dam-keeper"));
  const authoredFluid = JSON.stringify(scene.fluid);
  assert.equal(scene.fluid.inflow?.enabled, true, "the river is authored on (the engine sizes its nozzle at build)");
  const gates: { at: number; gate: FluidInflowGate | undefined }[] = [];
  let t = 0;
  // GPU acceptance of a game edit takes 4.5 s of play here, so the first leak (cut at about 6 s) is still being
  // accepted when the first wave ends at 10 s.
  const ACCEPT_S = 4.5;
  const accepting: { from: number; due: number; resolve: () => void }[] = [], accepted: { from: number; to: number }[] = [];
  const stopAccept = simulation.registerLiveSolidEditAcceptance(session.id, async () => {
    await new Promise<void>(resolve => accepting.push({ from: t, due: t + ACCEPT_S, resolve }));
  });
  const detach = simulation.attachInteractionFluid(session.id, dryFluid(gates) as never);
  simulation.reset(scene, "dam-keeper", session.id);
  const notices: string[] = [], epochs: number[] = [], fluidWrites: string[] = [];
  const stopRuntime = session.runtime.subscribe((s, p) => {
    if (s.notice && s.notice !== p.notice) notices.push(`${t.toFixed(2)} s: ${typeof s.notice === "string" ? s.notice : JSON.stringify(s.notice)}`);
    if (s.simulationEpoch !== p.simulationEpoch) epochs.push(t);
  });
  const stopScene = session.scene.subscribe(s => { if (JSON.stringify(s.scene.fluid) !== authoredFluid) fluidWrites.push(`${t.toFixed(2)} s`); });
  const patchesAtStart = session.scene.getState().scene.solidVoxels.length;
  try {
    const host = simulation.interaction(session.id);
    await host.ready;
    await host.setRunning(true);
    for (let i = 0; i < 60 * 11.5; i++) {
      t = (i + 1) / 60;
      await simulation.interaction(session.id).advance(1 / 60);
      for (const a of accepting.splice(0)) {
        if (a.due <= t) { accepted.push({ from: a.from, to: t }); a.resolve(); } else accepting.push(a);
      }
      // Let a resolved acceptance commit (publishSolidPatches continues on the microtask queue and a timer).
      if (i % 4 === 0) await new Promise(resolve => setTimeout(resolve, 1));
    }
    await new Promise(resolve => setTimeout(resolve, 20));

    assert.deepEqual(gates.map(g => g.gate), [undefined, { enabled: true }, { enabled: false }].slice(gates[0]?.gate ? 1 : 0),
      `the steps carry the river on, then off: ${JSON.stringify(gates)}`);
    const off = gates.find(g => g.gate?.enabled === false)!;
    assert.ok(off.at > 9.9 && off.at < 10.2, `the first wave ends at onS (10 s), not ${off.at} s`);
    assert.deepEqual(fluidWrites, [], "the toggle never writes the document's fluid");
    assert.equal(JSON.stringify(session.scene.getState().scene.fluid), authoredFluid);
    const link = new URLSearchParams(serializeQueryState("", session.scene.getState(), parseMethodQueryState("")));
    assert.deepEqual([...link.keys()].filter(key => key.startsWith("scene.fluid")), [], `nor the address: ${link}`);

    assert.ok(accepted.some(a => a.from < 10 && a.to > 10), `a game edit was being accepted across the toggle: ${JSON.stringify(accepted)}`);
    assert.ok(session.scene.getState().scene.solidVoxels.length > patchesAtStart, "and it committed");
    assert.deepEqual(notices.filter(n => /refused|reset at t = 0|failed/i.test(n)), [], `no refusal and no reset: ${JSON.stringify(notices)}`);
    assert.deepEqual(epochs, [], "the run kept its t = 0 identity (no reset, no rebuild)");
    const view = simulation.interaction(session.id).getView();
    assert.equal(view.readiness.state, "ready", JSON.stringify(view.readiness));
    assert.equal(view.running, true, "the round plays on");
  } finally { stopRuntime(); stopScene(); stopAccept(); detach(); for (const a of accepting) a.resolve(); }
});

test("a rebuilt world starts on the authored inflow, and a gate with no inflow to switch fails explicitly", async () => {
  const definition = getSceneDefinition("dam-keeper");
  const gates: { at: number; gate: FluidInflowGate | undefined }[] = [];
  const capabilities = { "solid-edit": { execute: () => undefined }, scene: { execute: () => undefined },
    "fluid-source": { execute: (command: string) => { throw new Error(`the binding was handed ${command}`); } } };
  const h = new SceneInteractionHost(sceneDocument(definition), { fluid: dryFluid(gates), capabilities });
  try {
    await h.ready; await h.setRunning(true);
    for (let i = 0; i < 60 * 10.5; i++) await h.advance(1 / 60);
    assert.deepEqual(gates.at(-1)?.gate, { enabled: false });
    await h.replaceScene(sceneDocument(definition), true);
    await h.setRunning(true);
    gates.length = 0;
    await h.advance(1 / 60);
    assert.deepEqual(gates.map(g => g.gate), [{ enabled: true }], "the restarted round's gate opens the river again; nothing of the last run's gate is left");
  } finally { await h.dispose(); }

  const dry = sceneDocument(definition);
  delete dry.fluid.inflow;
  const g = new SceneInteractionHost(dry, { fluid: dryFluid([]), capabilities });
  try {
    await g.ready; await g.setRunning(true);
    await assert.rejects(g.advance(1 / 60), /no inflow to gate/);
    assert.equal(g.getView().readiness.state, "failed");
  } finally { await g.dispose(); }
});

/**
 * The brick engine runs the step's gate on the nozzle it sized at build, with no rebuild (GPU; skips without
 * WEBGPU_NODE_MODULE): in a small tank the liquid holds while the gate is shut, grows by the nozzle's flow while it is
 * open, holds again and grows again when it reopens. The presented volume counts a jet in flight and its splash
 * unevenly (a 2 L swing over 20 steps at this resolution, and single-step splash spikes of 3 L), so each reading is
 * the median of a window late in a shut phase, once the water in flight has landed. Measured (2026-12-06, 3.77 L a
 * phase): opened 2.18 L, shut 0.21 L, reopened 3.51 L; a gate that never reopened would read about 0, one that never
 * shut about 2.3 L.
 */
test("the brick nozzle follows the steps' gate: on, off and on again, with the solver it was built with", { skip: !process.env.WEBGPU_NODE_MODULE }, async () => {
  const { withUniformDevice } = await import("./helpers/uniform-geometric");
  const { getMethod } = await import("../lib/core/method-registry");
  const { resolveMethodValues } = await import("../lib/core/method-contract");
  const { interactionScene } = await import("../lib/interaction/adapters/scene");
  const { fluidExecutionDeviceFeatures } = await import("../lib/core/gpu-startup");
  const scene = createEmptyScene({ sceneId: "river-gate-probe", extents_m: { x: 1, y: 0.6, z: 0.6 }, finestCellSize_m: 0.05 });
  scene.scenery = undefined; scene.systems = { ...scene.systems, fluid: true };
  scene.container.fillFraction = 0.2; scene.fluid.initialCondition = "tank-fill"; scene.fluid.surfaceTension_N_m = 0;
  scene.numerics.fixedDt_s = scene.numerics.maxDt_s = 1 / 60;
  const inflow: FluidInflow = { center_m: { x: -0.4, y: 0.2, z: 0 }, radius_m: 0.06, length_m: 0.05, velocity_m_s: { x: 0.8, y: 0, z: 0 },
    start_s: 0, end_s: 10, ramp_s: 0.05, enabled: true };
  scene.fluid.inflow = inflow;
  scene.interaction = { schemaVersion: 1, connections: [], entities: [gameEntity(volumeSensorKind, "tank", { x: 0, y: 0.3, z: 0 }, { width: 1, height: 0.6, depth: 0.6 })] };
  assert.deepEqual(validateScene(scene), []);
  const method = getMethod("uniform-narrow-band-flip");
  const values = resolveMethodValues(method, "balanced", { ...method.appDefaults, engine: "brick", timeStep: "scene", rigidCoupling: "on" });
  // Shut 10, open 25, shut 35, open 25, shut 25: the gate's first step already differs from the authored inflow.
  const dt = 1 / 60, OPEN = 25, opens = [[11, 35], [71, 95]], STEPS = 120, volumes: number[] = [];
  await withUniformDevice("river gate probe", async device => {
    const solver = await method.createSolverAsync!(device, interactionScene(scene), "balanced", values, undefined, () => {});
    try {
      await solver.waitForSimulationReady?.();
      for (let k = 1; k <= STEPS; k++) {
        const gate = { enabled: opens.some(([a, b]) => k >= a! && k <= b!) };
        const result = await solver.advanceExternalRigidStep!({ generation: 1, tick: k, solidRevision: 0, time_s: k * dt, dt_s: dt, bodies: [], inflow: gate,
          volumeProbes: [{ id: "tank", min_m: { x: -0.5, y: 0, z: -0.3 }, max_m: { x: 0.5, y: 0.6, z: 0.3 } }] });
        assert.equal(solver.info.simulationFailure, undefined);
        volumes.push((result as { volumes: Record<string, number> }).volumes.tank!);
      }
    } finally { solver.destroy(); }
  }, fluidExecutionDeviceFeatures({ has: () => true }));
  // The median presented volume over steps a..b (1-based, inclusive).
  const median = (a: number, b: number) => { const w = volumes.slice(a - 1, b).sort((x, y) => x - y); return (w[(w.length - 1) >> 1]! + w[w.length >> 1]!) / 2; };
  const flow = Math.PI * inflow.radius_m ** 2 * 0.8 * OPEN * dt;
  const before = median(4, 10), held = median(46, 55), first = median(61, 70), second = median(108, 120);
  const opened = first - before, shut = first - held, reopened = second - first;
  const L = (v: number) => +(v * 1e3).toFixed(3);
  console.log(JSON.stringify({ flow_L: L(flow), opened_L: L(opened), shut_L: L(shut), reopened_L: L(reopened), volumes_L: volumes.map(v => +(v * 1e3).toFixed(2)) }));
  assert.ok(opened > 0.4 * flow && opened < 1.6 * flow, `the open nozzle delivers its flow (${(opened * 1e3).toFixed(2)} L of ${(flow * 1e3).toFixed(2)})`);
  assert.ok(Math.abs(shut) < 0.15 * flow, `the shut nozzle delivers nothing (${(shut * 1e3).toFixed(2)} L)`);
  assert.ok(reopened > 0.4 * flow && reopened < 1.6 * flow, `the reopened nozzle delivers its flow again, without a rebuild (${(reopened * 1e3).toFixed(2)} L of ${(flow * 1e3).toFixed(2)})`);
});
