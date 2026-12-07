/**
 * OGC robustness sweep (lane N): the 16 x 16 H_vv rotating sphere (the contact ladder's) over perturbed starts, looking for OGC's
 * held-conflict halt. Variant k lifts the sheet's initial positions by k * DY metres (DY default 1e-6), which changes
 * the trajectory at ulp level from the first step. Each variant runs TICKS (60) ticks; per tick the published pose and
 * full solver state are kept (snapshotSceneClothPose, the undo path's history endpoint), and on the first variant that
 * fails with heldConflict at tick T the state at T - 1 is written to FIXTURE (when set and not yet written).
 *
 *   WEBGPU_NODE_MODULE=... tools/gpu/fluid-gpu-run.sh check node --import tsx tools/cloth/held-conflict-sweep.mts
 *
 * R (default this checkout) points at another tree; VARIANTS (12), FIRST (0), TICKS (60), DY. On 77bca73b, before
 * the co-moving fix in resolvePlane, 7 of 12 variants (the unperturbed start among them) halted at tick 46 with
 * heldConflict; with it, none. tests/fixtures/cloth-sphere-16-hvv-held.json is variant 0's capture.
 *
 * Output: one 'SWEEP' line per variant (its outcome), then 'SWEEP-SUMMARY'.
 */
import assert from 'node:assert/strict';
import { existsSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const R = process.env.R ?? new URL('../../', import.meta.url).pathname;
const { createProcessRetainedDawnGPU } = await import(R + 'lib/harness/node-dawn-provider.ts');
const { requiredFluidDeviceLimits } = await import(R + 'lib/core/webgpu-device-limits.ts');
const { CLOTH_SCENE_STEP_S, ClothSystem } = await import(R + 'lib/cloth/system.ts');
const { OgcContactDetector } = await import(R + 'lib/cloth/contact/ogc-detector.ts');
const { publishSceneClothSurfaces, snapshotSceneClothPose } = await import(R + 'lib/cloth/scene-geometry.ts');
const { bridson2002RotatingSphere } = await import(R + 'lib/cloth/scenes/bridson-2002/index.ts');
const { bridson2002SceneDescription } = await import(R + 'lib/cloth/scenes/bridson-2002/scene-description.ts');

const variants = Number(process.env.VARIANTS ?? 12), first = Number(process.env.FIRST ?? 0), ticks = Number(process.env.TICKS ?? 60);
const dy = Number(process.env.DY ?? 1e-6), fixture = process.env.FIXTURE;
const dawn = await import(pathToFileURL(process.env.WEBGPU_NODE_MODULE!).href);
Object.assign(globalThis, dawn.globals);
const adapter = await createProcessRetainedDawnGPU(dawn, ['backend=metal']).requestAdapter();
assert.ok(adapter);
const device: GPUDevice = await adapter.requestDevice({ requiredFeatures: adapter.features.has('subgroups') ? ['subgroups'] : [], requiredLimits: requiredFluidDeviceLimits(adapter.limits) });
let errors = 0;
device.addEventListener('uncapturederror', (e: any) => { errors++; console.error('GPU', e.error.message); });

function scene(k: number) {
  const base = bridson2002SceneDescription(bridson2002RotatingSphere({ nodesAcross: 16 }));
  return { ...base, cloth: base.cloth!.map((d: any) => {
    const data = d.geometry.data, p = Array.from(data.initialPositions_m ?? data.restPositions_m) as number[];
    for (let i = 1; i < p.length; i += 3) p[i] += k * dy;
    const geometry = k === 0 ? d.geometry : { ...d.geometry, data: { ...data, initialPositions_m: p } };
    return { ...d, solver: { ...d.solver!, contactProjectionMetric: 'hvv' as const }, geometry };
  }) };
}

const halts: string[] = [];
try {
  for (let k = first; k < first + variants; k++) {
    const s = scene(k), doc = s.cloth![0]!;
    const cloth = await ClothSystem.create(device, s, { statusInterval: 1 }), det = cloth.contactFor(doc.id)!;
    let previous: { tick: number; data: Record<string, unknown> } | undefined, outcome = `clean to tick ${ticks}`;
    try {
      for (let t = 1; t <= ticks; t++) {
        let failure: string | undefined;
        try { await cloth.capture([t * CLOTH_SCENE_STEP_S]); } catch (e) { failure = String(e).slice(0, 200); }
        failure ??= cloth.failure?.message;
        const c = await det.readCounters(), status: string[] = [OgcContactDetector.describeStatus(c.status)].flat();
        if (status.includes('heldConflict') || failure) {
          outcome = `tick ${t}: status ${status.join(',') || 'clean'}, conflicts ${c.conflicts}, held pair ${JSON.stringify(c.heldConflictPair)}${failure ? `; ${failure}` : ''}`;
          if (status.includes('heldConflict')) {
            halts.push(`variant ${k} tick ${t}`);
            if (fixture && previous && !existsSync(fixture)) {
              writeFileSync(fixture, JSON.stringify({ about: '', tick: previous.tick, variant: { k, dy }, data: previous.data }));
              outcome += `; saved tick ${previous.tick} to ${fixture}`;
            }
          }
          break;
        }
        await cloth.readPose();
        publishSceneClothSurfaces(s, cloth.surfaces);
        const data = snapshotSceneClothPose(s).cloth![0]!.geometry.data as Record<string, unknown>;
        const { initialPositions_m, initialVelocities_m_s, solverState } = data;
        previous = { tick: t, data: { initialPositions_m, initialVelocities_m_s, solverState } };
      }
    } finally { cloth.destroy(); }
    console.log(`SWEEP variant ${k} (dy ${(k * dy).toExponential(1)} m): ${outcome}`);
  }
} finally { device.destroy(); }
console.log(`SWEEP-SUMMARY ${halts.length} of ${variants} variants halt with heldConflict${halts.length ? `: ${halts.join('; ')}` : ''}; GPU errors ${errors}`);
process.exit(0);
