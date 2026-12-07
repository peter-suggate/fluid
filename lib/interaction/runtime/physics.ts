import type { FluidInflow, Quaternion, RigidBodyDescription, SceneDescription, Vec3 } from '../../core/model';
import { initializeRigidBody, quaternionMultiply, quaternionRotate, type RigidBodyState } from '../../core/rigid-body';
import type { BehaviorRuntimeFactory, BodySnapshot, EntityRecord, FluidExchange, PreviewPrimitive, TickIdentity } from '../contracts';
import { BODY_CUT_CAPACITY, type SolidBoxCut } from '../../core/solid-cuts';
export interface BodyRecipe {
  shape: PreviewPrimitive;
  motion: 'static' | 'dynamic' | 'kinematic';
  density: number;
  friction: number;
  restitution?: number;
  sensor?: boolean;
  /** An analytic skin drawn inside the body's shape (Bub the robot; Duck Net's rubber and rock ducks, box bodies). */
  appearance?: 'bub' | 'rubber-duck' | 'rock-duck';
  /** A workshop finish the renderer shades the body with (a teak wheel, a teak boat). */
  finish?: import('../../core/workshop-materials').WorkshopMaterial;
  /** Attached boxes share one native body; the fluid sees each wall separately. A collider's own density (a sampled
   * body's proxy box: the body's density times its solid fraction) overrides the recipe's for its mass. */
  colliders?: readonly BodyCollider[];
  /** A sampled-volume body (lib/core/sampled-body.ts): the fluid, the raster and picking read its geometry (minus
   * `cuts`); `colliders` are its Box3D proxy (SampledBodyGeometry.proxyBoxes). `shape` is then only the preview. */
  sampledVolume?: import('../../core/sampled-body').SampledBodySpec;
  /** One closed fluid domain, independent of the native wall tessellation. */
  fluidInterior_m?: Vec3;
  renderHidden?: boolean;
  linearVelocity_m_s?: Vec3;
  angularVelocity_rad_s?: Vec3;
  character?: { speed: number; jumpHeight: number; acceleration: number; maxSlope: number; stepHeight: number };
  /** An axle to the world through the body's origin (a water wheel): a dynamic body turns freely about the unit
   * world-frame `axis`, resisted by a constant `friction_N_m`; the fluid's torque is what turns it. */
  bearing?: { axis: Vec3; friction_N_m: number };
  /** A hull (a box minus body-local cuts: its hold, later its breaches). The fluid and the renderer see the box minus
   * these cuts, and the `body-cut` capability appends to them while the scene runs; `colliders`, when given, are Box3D's
   * mass and contact alone (a hull's walls). Box and sampled-volume bodies only. */
  cuts?: readonly import('../../core/solid-cuts').SolidBoxCut[];
}
export interface PhysicsBehaviorFactory extends BehaviorRuntimeFactory {
  body?(entity: EntityRecord): BodyRecipe;
  /** The sampled-volume geometry `body` may build on (lib/core/sampled-body-loader.ts loads it before `body` is called):
   * a recipe's proxy colliders and mass read the loaded geometry. */
  sampledBodies?: readonly import('../../core/sampled-body').SampledBodySpec[];
}
export interface SensorContact { sensorEntityId: string; visitorEntityId: string; entered: boolean }
export interface FluidStepRequest extends TickIdentity {
  /** Individual body rebuilds do not reset the simulation generation. */
  bodyGenerations?: Readonly<Record<string, number>>;
  time_s: number;
  dt_s: number;
  bodies: import('../../core/rigid-body').RigidBodyState[];
  /** Boxes whose liquid volume the step reports after it completes (the `fluid-volume` host capability). */
  volumeProbes?: readonly FluidVolumeProbe[];
  /** The inflow this step runs (the `fluid-source` capability's gate and aim); absent, the authored inflow as written. */
  inflow?: FluidInflowGate;
  /** The renderer's, never the host's: called once the step's GPU work and its readbacks are queued, before the step
   * awaits them, so the renderer can queue work that reads the step's field (its surface extraction) into the time the
   * readbacks take. An engine that does not call it loses nothing but that overlap. */
  onQueued?: () => void;
}
/**
 * The scene's inflow as a step runs it: run state the interaction host holds for its world and carries on every fluid
 * step, never the document. The authored inflow stays as written (enabled, so an engine sizes its nozzle at build),
 * so a game's river switching on and off neither rebuilds the solver nor rewrites the scene, its history or its URL.
 */
export interface FluidInflowGate { readonly enabled: boolean; readonly center_m?: Vec3 }
/** The authored inflow under a step's gate (its switch and, when the gate aims it, its nozzle centre): the authored
 * object itself when the gate changes nothing, so a gate that agrees with the document is no difference to adopt. */
export function gatedInflow(authored: FluidInflow, gate: FluidInflowGate | undefined): FluidInflow {
  const c = gate?.center_m, a = authored.center_m;
  if (!gate || (gate.enabled === (authored.enabled !== false) && (!c || (c.x === a.x && c.y === a.y && c.z === a.z)))) return authored;
  return { ...authored, enabled: gate.enabled, ...(c ? { center_m: { x: c.x, y: c.y, z: c.z } } : {}) };
}
export interface FluidVolumeProbe { readonly id: string; readonly min_m: Vec3; readonly max_m: Vec3 }
/** A step's exchange, and the liquid volume (m^3) in each requested probe box, by probe id. A bare array is a step
 * that measured nothing (older adapters). */
export interface FluidStepResult {
  readonly exchanges: readonly FluidExchange[];
  readonly volumes?: Readonly<Record<string, number>>;
}
export const fluidStepResult = (value: readonly FluidExchange[] | FluidStepResult): FluidStepResult =>
  Array.isArray(value) ? { exchanges: value as readonly FluidExchange[] } : value as FluidStepResult;
export interface InteractionFluidDriver {
  /** An attached driver can still be compiling or rebuilding its solver. */
  isReady?(): boolean;
  /** A terminal adapter failure, as distinct from initialization in progress. */
  failureReason?(): string | undefined;
  subscribeReadiness?(changed: () => void): () => void;
  step(request: FluidStepRequest): Promise<readonly FluidExchange[] | FluidStepResult>;
  /** A transient live edit of the running fluid (the fluid-source capability's `add`): never authored, never undone. */
  editFluid?(edit: import('../../core/live-fluid-edit').LiveFluidEdit): Promise<import('../../core/live-fluid-edit').LiveFluidEditResult>;
}
/** One attached box. `orientation` (a unit quaternion, body frame) turns it about its own centre; omitted, it is
 * axis-aligned in the body frame. */
export interface BodyCollider { id: string; offset_m: Vec3; dimensions_m: Vec3; density_kg_m3?: number; orientation?: Quaternion }
/** A collider's turn in the body frame, or undefined when it has none. A malformed turn (non-finite, non-unit) fails. */
export function colliderOrientation(part: BodyCollider, owner = part.id): Quaternion | undefined {
  const q = part.orientation;
  if (q === undefined) return undefined;
  const n = Math.hypot(q.x, q.y, q.z, q.w);
  if (![q.x, q.y, q.z, q.w].every(Number.isFinite) || Math.abs(n - 1) > 1e-6) throw new Error(`Collider ${owner}/${part.id}: orientation must be a finite unit quaternion`);
  return q;
}
export const EMPTY_INTERACTIONS = Object.freeze({ schemaVersion: 1 as const, entities: [], connections: [] });
export const ZERO: Vec3 = { x: 0, y: 0, z: 0 };
/** Local cuts a body holds at most (core/solid-cuts): its recipe's, the entity's (EntityRecord.cuts) and the shots'. */
export { BODY_CUT_CAPACITY };
/** The body's cuts: its recipe's, then the entity's own (editor cuts, in the body frame). */
function bodyCuts(entity: EntityRecord, recipe: readonly SolidBoxCut[]): SolidBoxCut[] {
  const own = (entity.cuts ?? []).map(({ center_m, halfExtents_m, orientation }) => ({ center_m: { ...center_m }, halfExtents_m: { ...halfExtents_m }, orientation: { ...orientation } }));
  const cuts = [...recipe.map(c => structuredClone(c)), ...own];
  if (cuts.length > BODY_CUT_CAPACITY) throw new Error(`Entity ${entity.id}: ${cuts.length} body cuts exceed the hull's ${BODY_CUT_CAPACITY}`);
  return cuts;
}
export function shapeDescription(entity: EntityRecord, recipe: BodyRecipe): RigidBodyDescription {
  for (const part of recipe.colliders ?? []) colliderOrientation(part, entity.id);
  const shape = recipe.shape;
  if (entity.cuts?.length && !recipe.cuts) throw new Error(`Entity ${entity.id}: its body takes no cuts, but the entity holds ${entity.cuts.length}`);
  if (recipe.sampledVolume && !recipe.colliders?.length) throw new Error(`Entity ${entity.id}: a sampled-volume body needs its Box3D proxy colliders`);
  return {
    id: `interactive:${entity.id}`, name: entity.name,
    shape: recipe.sampledVolume ? 'sampled-volume' : shape.shape,
    ...(recipe.sampledVolume ? { sampledVolume: structuredClone(recipe.sampledVolume) } : {}),
    // Existing capsules store radius in x and their cylindrical segment in y.
    dimensions_m: shape.shape === 'box' ? { ...shape.dimensions_m } : shape.shape === 'sphere'
      ? { x: shape.radius_m, y: shape.radius_m, z: shape.radius_m }
      : { x: shape.radius_m, y: Math.max(0.001, shape.height_m - 2 * shape.radius_m), z: shape.radius_m },
    position_m: { ...entity.transform.position_m }, orientation: { ...entity.transform.orientation },
    density_kg_m3: recipe.density, friction: recipe.friction, restitution: recipe.restitution ?? 0,
    linearVelocity_m_s: { ...(recipe.linearVelocity_m_s ?? ZERO) }, angularVelocity_rad_s: { ...(recipe.angularVelocity_rad_s ?? ZERO) },
    motion: recipe.motion === 'static' || recipe.sensor ? 'static' : 'dynamic',
    ...(recipe.appearance ? { appearance: recipe.appearance } : {}),
    ...(recipe.finish ? { finish: recipe.finish } : {}),
    ...(recipe.renderHidden ? { renderHidden: true } : {}),
    ...(recipe.cuts ? { cuts: bodyCuts(entity, recipe.cuts) } : {}),
  };
}
/** Publish a closed fluid domain or attached obstacles with the parent's
 * rigid velocity field v + omega x r. Placement asks for physical parts. */
export function fluidBodyParts(root: RigidBodyState, recipe?: BodyRecipe, boundary = true): RigidBodyState[] {
  if (boundary && recipe?.fluidInterior_m) {
    return [{ ...root, description: { ...root.description, id: `${root.description.id}/interior`,
      shape: "box", dimensions_m: { ...recipe.fluidInterior_m }, fluidBoundary: "interior", renderHidden: true } }];
  }
  // A hull's fluid boundary is its cut box (description.cuts, live), never its Box3D walls; a sampled body's is its
  // geometry, never its proxy boxes.
  if (!recipe?.colliders || recipe.cuts || recipe.sampledVolume) return [root];
  const offsetPosition = (p: Vec3, r: Vec3): Vec3 => ({ x: p.x+r.x, y: p.y+r.y, z: p.z+r.z });
  const offsetVelocity = (v: Vec3, w: Vec3, r: Vec3): Vec3 => ({
    x: v.x+w.y*r.z-w.z*r.y, y: v.y+w.z*r.x-w.x*r.z, z: v.z+w.x*r.y-w.y*r.x,
  });
  return recipe.colliders.map(part => {
    const authored = root.description, initialOffset = quaternionRotate(authored.orientation, part.offset_m);
    const turn = colliderOrientation(part, root.description.id), turned = (q: Quaternion) => turn ? quaternionMultiply(q, turn) : { ...q };
    const description: RigidBodyDescription = { ...root.description, id: `${root.description.id}/${part.id}`,
      name: `${root.description.name} ${part.id}`, shape: 'box', dimensions_m: { ...part.dimensions_m },
      position_m: offsetPosition(authored.position_m, initialOffset), orientation: turned(authored.orientation),
      linearVelocity_m_s: offsetVelocity(authored.linearVelocity_m_s, authored.angularVelocity_rad_s, initialOffset) };
    // Keep authored poses stable: live motion must not look like a scene edit to the GPU.
    const state = initializeRigidBody(description), r = quaternionRotate(root.orientation, part.offset_m);
    state.position_m = offsetPosition(root.position_m, r);
    state.orientation = turned(root.orientation);
    state.angularVelocity_rad_s = { ...root.angularVelocity_rad_s };
    state.linearVelocity_m_s = offsetVelocity(root.linearVelocity_m_s, root.angularVelocity_rad_s, r);
    return state;
  });
}
export function assertFiniteSnapshot(body: BodySnapshot) {
  for (const values of [body.transform.position_m, body.transform.orientation, body.linearVelocity_m_s, body.angularVelocity_rad_s]) {
    if (!Object.values(values).every(Number.isFinite)) throw new Error(`Non-finite physics state for ${body.entityId}`);
  }
}
export function interactionEnabled(scene: SceneDescription): boolean { return Boolean(scene.interaction?.entities.length); }
