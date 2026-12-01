// The catalog's brick scenes, cheaply covered: one scene a kernel switch value (lane W2, 2026-12-01). A kernel's text
// follows its physics and layout switches (surface tension, viscosity, APIC, detail, bodies, sources, an open top or
// sides, terrain, a boundary, voxels, padding), not its baked sizes, so the first scene in catalog order to hold each
// switch value covers them all in a few scenes. Read from the document and the method values alone: only the picked
// scenes pay the brick setup. brick-catalog-compile.test.ts (GPU) and brick-buffer-limits.test.ts (CPU) walk it.
import { getMethod } from "../../core/method-registry";
import type { GPUQuality } from "../../core/gpu-quality";
import { resolveMethodValues } from "../../core/method-contract";
import { sceneDocument } from "../../core/scene-definition";
import { SCENE_CATALOG } from "../../core/scenes";
import { sceneLatticeDimensions } from "../../core/scene-lattice-dimensions";
import { sceneHasTerrain } from "../../core/terrain";
import { brickEngineGaps } from "./brick-method";

export const BRICK_CATALOG_METHOD = "uniform-narrow-band-flip";

export type CatalogScene = { id: string; scene: ReturnType<typeof sceneDocument>; quality: GPUQuality; values: ReturnType<typeof resolveMethodValues> };

/** A scene's kernel switches, as "name=value", from its document and method values alone (no brick setup). */
export function sceneSwitches(scene: ReturnType<typeof sceneDocument>, values: Readonly<Record<string, unknown>>): string[] {
  const f = scene.fluid, c = scene.container, cells = sceneLatticeDimensions(scene);
  const boundary = scene.solidBoundary !== undefined && scene.solidBoundary.collision !== "voxels";
  return Object.entries({
    tension: (f.surfaceTension_N_m ?? 0) > 0, viscous: (f.dynamicViscosity_Pa_s ?? 0) > 0, apic: values.particleTransfer, detail: values.detailPolicy,
    bodies: (scene.rigidBodies?.length ?? 0) > 0, sources: (f.scheduledDrops?.length ?? 0) > 0 || f.inflow !== undefined,
    top: c.top, openWorld: c.walls === "none", terrain: sceneHasTerrain(scene), boundary, voxels: (scene.solidVoxels?.length ?? 0) > 0 && !boundary,
    padded: cells.some(n => n % 32 !== 0),
  }).map(([k, v]) => `${k}=${String(v)}`);
}

let documents: CatalogScene[] | undefined;
/** Every catalog scene whose document builds, with its brick method values, once a process (sceneDocument is the walk's
 * cost: about 45 s over the catalog, nbflip-water-slide-long's 14 s the largest). */
export function catalogDocuments(): readonly CatalogScene[] {
  if (documents) return documents;
  const method = getMethod(BRICK_CATALOG_METHOD), out: CatalogScene[] = [];
  for (const definition of SCENE_CATALOG) {
    let scene: ReturnType<typeof sceneDocument>;
    try { scene = sceneDocument(definition); } catch { continue; }
    const profile = definition.methodProfile, quality = profile?.methodId === BRICK_CATALOG_METHOD ? profile.quality : "balanced";
    const values = resolveMethodValues(method, quality, { ...method.appDefaults, ...(profile?.methodId === BRICK_CATALOG_METHOD ? profile.overrides : {}), engine: "brick" });
    out.push({ id: definition.id, scene, quality, values });
  }
  return documents = out;
}

/** The catalog scenes the brick engine runs: every one (`all`), those named, or by default the first in catalog order
 * to hold each switch value (sceneSwitches). */
export function brickCatalog(pick: string | undefined): CatalogScene[] {
  const out: CatalogScene[] = [], seen = new Set<string>(), named = pick && pick !== "all" ? new Set(pick.split(",")) : undefined;
  for (const entry of catalogDocuments()) {
    if (named && !named.has(entry.id)) continue;
    const switches = sceneSwitches(entry.scene, entry.values);
    if (!pick && switches.every(v => seen.has(v))) continue;
    if (brickEngineGaps(entry.scene, entry.values).length) continue;
    switches.forEach(v => seen.add(v));
    out.push(entry);
  }
  return out;
}
