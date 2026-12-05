import { meshAssetUrl } from "./imported-assets/asset-library";
import { fetchMeshVolume } from "./imported-assets/mesh-volume-loader";
import { registerSampledBodyGeometry, sampledBodyGeometryReady, sampledBodyKey, SampledBodyGeometry, type SampledBodySpec } from "./sampled-body";

/**
 * Loads sampled-volume body geometry (lib/core/sampled-body.ts) in this realm: the FVX the asset's plugin publishes,
 * built once per spec and registered (its GPU slot is its registration order). Every realm that builds bodies needs its
 * own: the main thread's Box3D host (mass, proxy, picking) and the render worker's solver and raster.
 *
 * A load that fails keeps its error: every later readiness check throws it (an unloadable body fails explicitly, it is
 * never an empty body).
 */
const loads = new Map<string, Promise<void>>();
const failures = new Map<string, unknown>();

function load(spec: SampledBodySpec, request: typeof fetch): Promise<void> {
  const key = sampledBodyKey(spec);
  let task = loads.get(key);
  if (!task) {
    task = (async () => {
      const volume = await fetchMeshVolume(meshAssetUrl(spec.asset), request);
      registerSampledBodyGeometry(new SampledBodyGeometry(spec, volume));
    })();
    task.catch(error => { failures.set(key, error); });
    loads.set(key, task);
  }
  return task;
}

/** Resolves once every spec's geometry is registered here (rejects with the load's error). */
export async function ensureSampledBodies(specs: readonly SampledBodySpec[], request: typeof fetch = fetch): Promise<void> {
  await Promise.all(specs.filter(spec => !sampledBodyGeometryReady(spec)).map(spec => load(spec, request)));
}

/** Whether every spec's geometry is registered; starts the loads of those that are not. Throws a failed load's error. */
export function sampledBodiesReady(specs: readonly SampledBodySpec[]): boolean {
  let ready = true;
  for (const spec of specs) {
    if (sampledBodyGeometryReady(spec)) continue;
    const failure = failures.get(sampledBodyKey(spec));
    if (failure !== undefined) throw failure instanceof Error ? failure : new Error(String(failure));
    if (typeof fetch === "function") void load(spec, fetch).catch(() => {});
    ready = false;
  }
  return ready;
}
