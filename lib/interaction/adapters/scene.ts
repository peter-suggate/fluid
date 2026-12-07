import { markSceneRevision, sceneRevision, type SceneDescription } from '../../core/model';
import { reuseSolidWorld } from '../../core/solid-world';
import { interactionCatalog, interactionRuntimes } from '../installed';
import { shapeDescription, fluidBodyParts } from '../runtime/physics';
import { initializeRigidBody } from '../../core/rigid-body';
import { sampledBodiesReady } from '../../core/sampled-body-loader';
import type { SampledBodySpec } from '../../core/sampled-body';
import { registerInteractiveSurfaceBodies } from '../../core/rigid-surface';
const compiled = new WeakMap<SceneDescription, SceneDescription>();
function retainDerivedScene(source: SceneDescription, result: SceneDescription): SceneDescription {
  // Application documents are immutable and versioned. Their retained render
  // derivatives have the same lifetime, but need their own publication identity.
  // Without this stamp publishRenderScene canonicalizes the entire scenery on
  // every draw (megabytes for Pool Party). External unversioned inputs retain
  // the renderer's content-checking fallback.
  if (sceneRevision(source) !== undefined) markSceneRevision(result);
  // Interaction adds bodies, not voxel solids. Keep the accepted snapshot so
  // render capability checks retain untouched pages instead of replaying edits.
  // This only transfers an existing cache entry; it never composes an image.
  reuseSolidWorld(source, result);
  compiled.set(source, result);
  compiled.set(result, result);
  return result;
}
/** Disposable representation; never write generated bodies back to the document. */
export function interactionScene(scene: SceneDescription): SceneDescription {
  if (!scene.interaction?.entities.length) return scene;
  const cached = compiled.get(scene);
  if (cached) {
    // Construction may have compiled the derivative after it was retained.
    // Share that image back with the authored document before its next stroke.
    reuseSolidWorld(scene, cached);
    reuseSolidWorld(cached, scene);
    return cached;
  }
  // Unsupported content remains serializable/editable without passing an
  // unknown schema to physical shape constructors. The host owns the reason.
  let entities;
  try { entities = interactionCatalog.planDocument(scene.interaction, interactionCatalog.hostCapabilities).document.entities; }
  catch { return retainDerivedScene(scene, { ...scene, rigidBodies: [...scene.rigidBodies] }); }
  // A body whose sampled geometry is still loading in this realm is left out of this (unretained) derivative; the
  // loads start here, and the renderer builds no solver until they land (sceneSampledBodySpecs).
  let loading = false;
  const bodies = entities.flatMap(entity => entity.behaviors.flatMap(behavior => {
    const factory = interactionRuntimes.find(f => f.type === behavior.type);
    if (factory?.body && factory.sampledBodies?.length && !sampledBodiesReady(factory.sampledBodies)) { loading = true; return []; }
    const recipe = factory?.body?.(entity);
    return recipe && !recipe.sensor ? fluidBodyParts(initializeRigidBody(shapeDescription(entity, recipe)), recipe).map(body => body.description) : [];
  }));
  const result = { ...scene, rigidBodies: [...scene.rigidBodies, ...bodies] };
  return loading ? result : retainDerivedScene(scene, result);
}

/** Every sampled-volume geometry a scene's bodies build on: its own rigid bodies' and its interaction entities' (their
 * runtimes' `sampledBodies`). Unknown behaviour types contribute nothing here; the host refuses them. */
export function sceneSampledBodySpecs(scene: SceneDescription): SampledBodySpec[] {
  const specs = new Map<string, SampledBodySpec>();
  const add = (spec: SampledBodySpec) => specs.set(JSON.stringify(spec), spec);
  for (const body of scene.rigidBodies) if (body.sampledVolume) add(body.sampledVolume);
  for (const entity of scene.interaction?.entities ?? []) for (const behavior of entity.behaviors)
    for (const spec of interactionRuntimes.find(f => f.type === behavior.type)?.sampledBodies ?? []) add(spec);
  return [...specs.values()];
}

// The editor's picking and strokes reach the entities' bodies (core/rigid-surface) through this derivation.
registerInteractiveSurfaceBodies(scene => {
  const derived = interactionScene(scene);
  if (derived === scene) return [];
  return derived.rigidBodies.slice(scene.rigidBodies.length).filter(body => body.id.startsWith('interactive:'))
    .map(body => ({ entityId: body.id.slice('interactive:'.length), body }));
});
