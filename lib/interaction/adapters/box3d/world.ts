import { assertNoSolidOverlap } from "../solid-world/overlap";
import { fluidSolidWorldForScene } from '../../../core/solid-world';
import type { RigidBodyDescription, SceneDescription, Vec3 } from '../../../core/model';
import { boundingRadius, initializeRigidBody, primitiveVolume, quaternionInverseRotate, quaternionMultiply, quaternionRotate, rigidSampledGeometry, type RigidBodyState } from '../../../core/rigid-body';
import type { BodyCutHit, BodyCutShot } from '../../runtime/capabilities';
import { cupWallThickness_m } from '../../../core/scene-shape';
import { containerWallPlanes } from '../../../core/rigid-assembly-contact';
import type { BodySnapshot, EntityRecord, FluidExchange, PhysicsCommand, TickIdentity } from '../../contracts';
import { assertFiniteSnapshot, BODY_CUT_CAPACITY, colliderOrientation, shapeDescription, fluidBodyParts, type BodyRecipe, type SensorContact } from '../../runtime/physics';
import { compileSolidChunks, SolidCollisionCache } from '../solid-world/collision';
import { GPU_RIGID_BODY_CAPACITY } from '../../../core/rigid-capacity';
import { loadBox3D, type B3Body, type B3Joint, type B3Ray, type B3Shape, type B3World } from './api';
import { boxPiece, cutProxy, inertiaBox, PROXY_PIECE_CAPACITY, subtractCut, type ProxyPiece } from './cut-proxy';
import type { SolidBoxCut } from '../../../core/solid-cuts';
/** A body's collision proxy as it stands under its cuts (cut-proxy.ts): each piece and its Box3D shape, and the shape
 * that carries the body's mass when the proxy carries contact alone. */
interface BodyProxy { pieces: { piece: ProxyPiece; density: number; shape: B3Shape }[]; material: Record<string, unknown>; ballast?: B3Shape }
export interface WorldBody { proxy?: BodyProxy; entityId: string; generation: number; description: RigidBodyDescription; recipe?: BodyRecipe; native: B3Body; tag: number; grounded: boolean; coyote: number; jumpBuffer: number; submerged: number; facing?: number; flipTime?: number; flipped?: boolean; climbing?: string; bearing?: { anchor: B3Body; joint: B3Joint } }
const zero = () => ({ x: 0, y: 0, z: 0 });
/** A hull's cuts beyond its authored ones: each is a texel triple in the shared cut atlas and a loop in every hit test. */
/** The shots stop opening a hull at the shared cut capacity (its recipe's, the entity's and theirs). */
export const HULL_CUT_CAPACITY = BODY_CUT_CAPACITY;
export class Box3DWorld {
  readonly bodies = new Map<string, WorldBody>();
  private tags = new Map<number, WorldBody>();
  private shapeEntities = new Map<number, string>();
  private sensorPairs = new Map<string, Set<string>>();
  private chunks = new Map<string, { signature: string; body: B3Body }>();
  /** The container's walls, floor and closed lid (containerWallPlanes) as static boxes, keyed by the container. */
  private walls?: { key: string; bodies: B3Body[] };
  private collisionCache = new SolidCollisionCache();
  private disposed = false;
  private coverage = new Map<string, Vec3>();
  private lastFluidTick = -1;
  private grab?: { entityId: string; anchor: B3Body; joint: B3Joint };
  private constructor(private world: B3World, private scene: SceneDescription, readonly generation: number) {}
  static async create(scene: SceneDescription, entities: readonly { entity: EntityRecord; recipe: BodyRecipe }[], generation: number, bodyCapacity = GPU_RIGID_BODY_CAPACITY) {
    const module = await loadBox3D();
    const native = new module.World({ gravity: scene.fluid.gravity_m_s2, enableContinuous: true });
    const result = new Box3DWorld(native, scene, generation);
    try {
      for (const body of scene.rigidBodies) result.add(body.id, body);
      for (const { entity, recipe } of entities) result.add(entity.id, shapeDescription(entity, recipe), recipe);
      if (result.renderBodies().length > bodyCapacity) throw new Error(`Interactive rendering and fluid coupling support ${bodyCapacity} physical bodies per scene (the GPU rigid roster), got ${result.renderBodies().length}`);
      result.updateSolids(scene);
      return result;
    } catch (error) { result.destroy(); throw error; }
  }
  private add(entityId: string, description: RigidBodyDescription, recipe?: BodyRecipe) {
    if (recipe?.character && (Math.abs(description.orientation.x) > 1e-6 || Math.abs(description.orientation.z) > 1e-6)) throw new Error("Character capsules must be upright");
    if (this.bodies.has(entityId)) throw new Error(`Duplicate runtime entity ${entityId}`);
    if(description.shape==='rounded-plate')throw new Error('Box3D rounded-plate hulls are not supported; use the exact analytic kinematic source host');
    const native = this.world.createBody({ type: recipe?.motion ?? description.motion ?? 'dynamic', position: description.position_m, rotation: description.orientation, linearVelocity: description.linearVelocity_m_s, angularVelocity: description.angularVelocity_rad_s,
      motionLocks: recipe?.character ? { angularX: true, angularY: true, angularZ: true } : {}, enableSleep: !recipe?.character, isBullet: true });
    const body: WorldBody = { entityId, generation: this.generation, description, recipe, native, tag: native.getUserData(), grounded: false, coyote: 0, jumpBuffer: 0, submerged: 0 };
    this.bodies.set(entityId, body); this.tags.set(body.tag, body);
    const material = { density: description.density_kg_m3, friction: description.friction, restitution: description.restitution, isSensor: recipe?.sensor ?? false, enableSensorEvents: true, filter: { categoryBits: recipe?.sensor ? 2 : recipe?.character ? 4 : 1, maskBits: 7 } };
    const keep = (shape: B3Shape) => { if (!shape.isValid()) { shape.delete(); throw new Error(`Invalid collision shape for ${entityId}`); } this.shapeEntities.set(shape.getUserData(), entityId); shape.delete(); };
    const d = description.dimensions_m, cuts = description.cuts ?? [];
    if (recipe?.colliders || description.shape === 'box') {
      // Boxes, cut (cut-proxy.ts): a turned collider is the hull of its eight turned corners (Box3D boxes take an
      // offset, not a turn), and so is any piece a cut leaves that is not an axis-aligned box.
      const parts = recipe?.colliders
        ? recipe.colliders.map(part => ({ piece: boxPiece(part.offset_m, { x: part.dimensions_m.x / 2, y: part.dimensions_m.y / 2, z: part.dimensions_m.z / 2 }, colliderOrientation(part, entityId)),
          density: part.density_kg_m3 ?? description.density_kg_m3 }))
        : [{ piece: boxPiece(zero(), { x: d.x / 2, y: d.y / 2, z: d.z / 2 }), density: description.density_kg_m3 }];
      const pieces = parts.flatMap(part => cutProxy(entityId, [part.piece], cuts, Infinity).map(piece => ({ piece, density: part.density })));
      if (pieces.length > PROXY_PIECE_CAPACITY) throw new Error(`Box3D proxy of ${entityId}: its cuts split its collision boxes into ${pieces.length} pieces, past the ${PROXY_PIECE_CAPACITY} a body holds (PROXY_PIECE_CAPACITY)`);
      body.proxy = { pieces: [], material };
      for (const { piece, density } of pieces) body.proxy.pieces.push({ piece, density, shape: this.pieceShape(body, piece, density) });
      this.weigh(body);
    } else if (description.shape === 'sampled-volume') throw new Error(`Box3D: sampled-volume body ${entityId} needs its proxy colliders (SampledBodyGeometry.proxyBoxes)`);
    else if (cuts.length) throw new Error(`Box3D: ${entityId}'s ${description.shape} body takes no cuts (cuts open box colliders only)`);
    else if (description.shape === 'sphere') keep(native.createSphere({ ...material, radius: d.x }));
    else if (description.shape === 'capsule') keep(native.createCapsule({ ...material, radius: d.x, height: d.y }));
    else if (description.shape === 'cylinder') {
      const points = Array.from({ length: 32 }, (_, i) => ({ x: d.x * Math.cos(i % 16 * Math.PI / 8), y: i < 16 ? -d.y / 2 : d.y / 2, z: d.x * Math.sin(i % 16 * Math.PI / 8) }));
      keep(native.createHull({ ...material, points }));
    } else {
      // Hollow cup: a bottom and a ring of wall segments; never a sealed hull.
      const thickness = cupWallThickness_m(d), inner = d.x - thickness;
      const floor = Array.from({ length: 32 }, (_, i) => ({ x: d.x * Math.cos(i % 16 * Math.PI / 8), y: -d.y / 2 + (i < 16 ? 0 : thickness), z: d.x * Math.sin(i % 16 * Math.PI / 8) }));
      keep(native.createHull({ ...material, points: floor }));
      for (let i = 0; i < 16; i++) {
        const points = [inner, d.x].flatMap(r => [i, i + 1].flatMap(a => [-d.y / 2 + thickness, d.y / 2].map(y => ({ x: r * Math.cos(a * Math.PI / 8), y, z: r * Math.sin(a * Math.PI / 8) }))));
        keep(native.createHull({ ...material, points }));
      }
    }
    if (recipe?.bearing) body.bearing = this.bearing(entityId, native, description, recipe);
  }
  /** One proxy piece as a Box3D shape: an axis-aligned box as a box, anything else as its hull. A body whose mass the
   * geometry carries (`weighs`) gives its pieces no density. */
  private pieceShape(body: WorldBody, piece: ProxyPiece, density: number): B3Shape {
    const own = { ...body.proxy!.material, density: this.massFromGeometry(body) ? 0 : density };
    const shape = piece.box ? body.native.createBox({ ...own, offset: piece.box.center_m, halfExtents: piece.box.halfExtents_m }) : body.native.createHull({ ...own, points: piece.vertices });
    if (!shape.isValid()) { shape.delete(); throw new Error(`Invalid collision shape for ${body.entityId}`); }
    this.shapeEntities.set(shape.getUserData(), body.entityId);
    return shape;
  }
  /** A dynamic sampled-volume body's mass, centre of mass and inertia are its (cut) geometry's at its density. */
  private massFromGeometry(body: WorldBody): boolean {
    return body.description.shape === 'sampled-volume' && (body.recipe?.motion ?? body.description.motion ?? 'dynamic') === 'dynamic';
  }
  /** Box3D's mass from the shapes: for a geometry-weighed body, one shape that collides with nothing (no category, no
   * mask, no sensor events) carries the cut geometry's mass, centre of mass and inertia (cut-proxy.ts inertiaBox). */
  private weigh(body: WorldBody) {
    const proxy = body.proxy!;
    if (proxy.ballast) { proxy.ballast.destroy(); proxy.ballast.delete(); proxy.ballast = undefined; }
    if (this.massFromGeometry(body)) {
      const mass = rigidSampledGeometry(body.description).massProperties(body.description.density_kg_m3, body.description.cuts ?? []);
      const box = inertiaBox(body.entityId, mass);
      const ballast = body.native.createHull({ points: box.corners, density: box.density_kg_m3, friction: 0, restitution: 0, isSensor: false, enableSensorEvents: false, filter: { categoryBits: 0, maskBits: 0 } });
      if (!ballast.isValid()) { ballast.delete(); throw new Error(`Box3D mass of ${body.entityId}: its inertia box is no valid shape`); }
      proxy.ballast = ballast;
    }
    body.native.applyMassFromShapes();
  }
  /** A new cut on a live body: only the proxy pieces it overlaps are replaced by what is left of them, and the mass
   * follows. Fails, with nothing changed, when the pieces would pass PROXY_PIECE_CAPACITY. */
  private openProxy(body: WorldBody, cut: SolidBoxCut) {
    const proxy = body.proxy;
    if (!proxy) throw new Error(`Box3D: ${body.entityId} has no box proxy to cut`);
    const next = proxy.pieces.map(entry => ({ entry, rest: subtractCut(entry.piece, cut) }));
    const count = next.reduce((n, e) => n + e.rest.length, 0);
    if (count > PROXY_PIECE_CAPACITY) throw new Error(`Box3D proxy of ${body.entityId}: its cuts split its collision boxes into ${count} pieces, past the ${PROXY_PIECE_CAPACITY} a body holds (PROXY_PIECE_CAPACITY)`);
    proxy.pieces = next.flatMap(({ entry, rest }) => {
      if (rest.length === 1 && rest[0] === entry.piece) return [entry];
      this.shapeEntities.delete(entry.shape.getUserData()); entry.shape.destroy(); entry.shape.delete();
      return rest.map(piece => ({ piece, density: entry.density, shape: this.pieceShape(body, piece, entry.density) }));
    });
  }
  /** The JS handles of a body's proxy shapes (Box3D frees the shapes with the body). */
  private releaseProxy(body: WorldBody) {
    for (const { shape } of body.proxy?.pieces ?? []) { this.shapeEntities.delete(shape.getUserData()); shape.delete(); }
    body.proxy?.ballast?.delete(); body.proxy = undefined;
  }
  /** A revolute joint to a static anchor at the body's origin; the hinge is the joint frame's z, turned onto the axis.
   * The motor at zero speed with a torque cap is Coulomb friction in the bearing. */
  private bearing(entityId: string, native: B3Body, description: RigidBodyDescription, recipe: BodyRecipe) {
    const bearing = recipe.bearing!, a = bearing.axis, length = Math.hypot(a.x, a.y, a.z);
    if (recipe.motion !== 'dynamic' || recipe.sensor || recipe.character || !(Math.abs(length - 1) < 1e-6) || !(bearing.friction_N_m >= 0 && Number.isFinite(bearing.friction_N_m)))
      throw new Error(`Bearing on ${entityId} needs a dynamic body, a unit axis and a finite friction >= 0`);
    const half = a.z < -1 + 1e-9 ? { w: 0, x: 1, y: 0, z: 0 } : (() => { const w = 1 + a.z, n = Math.hypot(w, a.y, a.x); return { w: w / n, x: -a.y / n, y: a.x / n, z: 0 }; })();
    const o = description.orientation, inverse = { w: o.w, x: -o.x, y: -o.y, z: -o.z };
    const anchor = this.world.createBody({ type: 'static', position: description.position_m });
    try {
      const joint = this.world.createRevoluteJoint(anchor, native, { localFrameA: { position: zero(), rotation: half }, localFrameB: { position: zero(), rotation: quaternionMultiply(inverse, half) },
        enableMotor: true, motorSpeed: 0, maxMotorTorque: bearing.friction_N_m });
      return { anchor, joint };
    } catch (error) { anchor.destroy(); anchor.delete(); throw error; }
  }
  private dropBearing(body: WorldBody) { if (body.bearing) { body.bearing.joint.destroy(); body.bearing.joint.delete(); body.bearing.anchor.destroy(); body.bearing.anchor.delete(); body.bearing = undefined; } }
  validateSolidEdit(scene: SceneDescription) { assertNoSolidOverlap(scene, this.renderBodies().filter(b => b.description.motion !== "static"), this.scene); }
  validatePlacement(entityId: string) {
    const body = this.bodies.get(entityId);
    if (!body || body.recipe?.sensor) return;
    const bindings = this.fluidBindings(false), placed = bindings.filter(b => b.body === body).map(b => b.state);
    assertNoSolidOverlap(this.scene, placed, undefined, bindings.filter(b => b.body !== body).map(b => b.state));
  }
  /** Prepare a replacement before retiring the old native body. Other bodies,
   * contacts, poses and the world clock survive an entity rebuild. */
  configure(entity: EntityRecord, recipe: BodyRecipe | undefined, rebuild: boolean) {
    const old=this.bodies.get(entity.id);
    if (!old && !recipe) return;
    if (!old || !recipe) throw new Error('Changing body ownership requires a reset');
    const description=shapeDescription(entity,recipe);
    const physical=(r:BodyRecipe|undefined)=>r&&({...r,character:r.character?true:undefined});
    if (!rebuild) {
      if(JSON.stringify(physical(old.recipe))!==JSON.stringify(physical(recipe))) throw new Error('This live setting changes physics geometry or material; declare rebuild');
      // Live cuts (shots) stay on the body; the document's own cuts change only through a rebuild.
      const live=old.description.cuts??[],own=description.cuts??[];
      if(JSON.stringify(own)!==JSON.stringify(live.slice(0,own.length)))throw new Error(`Changing ${entity.id}'s body cuts requires a rebuild`);
      old.recipe=recipe;old.description={...description,...(old.description.cuts?{cuts:live}:{})};return;
    }
    const current={...description,position_m:old.native.getPosition(),orientation:old.native.getRotation(),linearVelocity_m_s:old.native.getLinearVelocity(),angularVelocity_rad_s:old.native.getAngularVelocity()};
    if(!recipe.sensor)assertNoSolidOverlap(this.scene,fluidBodyParts(initializeRigidBody(current),recipe,false),undefined,this.fluidBindings(false).filter(b=>b.body!==old).map(b=>b.state));
    const previousShapes=new Set(this.shapeEntities.keys());
    this.bodies.delete(entity.id);
    try { this.add(entity.id,current,recipe); }
    catch(error) {
      const candidate=this.bodies.get(entity.id);
      if(candidate){this.dropBearing(candidate);this.releaseProxy(candidate);this.tags.delete(candidate.tag);candidate.native.destroy();candidate.native.delete();}
      for(const tag of this.shapeEntities.keys())if(!previousShapes.has(tag))this.shapeEntities.delete(tag);
      this.bodies.set(entity.id,old);throw error;
    }
    const next=this.bodies.get(entity.id)!;next.description=description;next.generation=old.generation+1;
    next.submerged=old.submerged;next.grounded=old.grounded;next.coyote=old.coyote;
    if(this.grab?.entityId===entity.id)this.releaseGrab();
    this.dropBearing(old);this.releaseProxy(old);this.tags.delete(old.tag);old.native.destroy();old.native.delete();
    for(const [tag,id] of this.shapeEntities)if(id===entity.id&&previousShapes.has(tag))this.shapeEntities.delete(tag);
    for(const key of this.sensorPairs.keys())if(key.split('/').includes(entity.id))this.sensorPairs.delete(key);
  }
  private followsProceduralGround = false;
  /** Rebuild the container's static walls where the container changed. Each plane is a box wholly outside it: its
   * inner face lies on the plane, so a body resting flush against a wall starts in touch, not in overlap. */
  private updateWalls(scene: SceneDescription) {
    const c = scene.container, key = JSON.stringify([c.width_m, c.height_m, c.depth_m, c.top, c.walls, c.boundary]);
    if (this.walls?.key === key) return;
    const bodies: B3Body[] = [];
    try {
      // A body per box, at its centre: a native shape far from its body's origin loses precision.
      for (const box of containerWallBoxes(c)) {
        const body = this.world.createBody({ type: 'static', position: box.center }); bodies.push(body);
        const handle = body.createBox({ halfExtents: box.half, offset: zero(), friction: .7 });
        if (!handle.isValid()) { handle.delete(); throw new Error('Invalid container wall box'); }
        handle.delete();
      }
    } catch (error) { for (const body of bodies) { body.destroy(); body.delete(); } throw error; }
    for (const body of this.walls?.bodies ?? []) { body.destroy(); body.delete(); }
    this.walls = { key, bodies };
  }
  updateSolids(scene: SceneDescription) {
    this.updateWalls(scene);
    const next = compileSolidChunks(scene, [...this.bodies.values()].map(b => b.native.getPosition()), this.collisionCache);
    const staged = new Map<string, { signature: string; body: B3Body }>();
    try {
      for (const chunk of next) {
        if (this.chunks.get(chunk.key)?.signature === chunk.signature) continue;
        // Native hull construction uses floats. Keep small sampled features
        // close to the body's origin instead of baking world offsets into them.
        const first = chunk.shapes[0];
        const origin = first.kind === 'box' ? first.center : first.points[0];
        const local = (p: Vec3) => ({ x: p.x - origin.x, y: p.y - origin.y, z: p.z - origin.z });
        const body = this.world.createBody({ type: 'static', position: origin }); staged.set(chunk.key, { signature: chunk.signature, body });
        for (const shape of chunk.shapes) {
          const handle = shape.kind === 'box' ? body.createBox({ halfExtents: shape.half, offset: local(shape.center), friction: .7 }) : body.createHull({ points: shape.points.map(local), friction: .7 });
          if (!handle.isValid()) { handle.delete(); throw new Error(`Invalid solid collision hull at ${chunk.key}`); }
          handle.delete();
        }
      }
    } catch (error) { for (const { body } of staged.values()) { body.destroy(); body.delete(); } throw error; }
    const keys = new Set(next.map(chunk => chunk.key));
    for (const [key, entry] of this.chunks) if (!keys.has(key) || staged.has(key)) { entry.body.destroy(); entry.body.delete(); this.chunks.delete(key); }
    for (const [key, entry] of staged) this.chunks.set(key, entry);
    this.scene = scene;
    this.followsProceduralGround = Boolean(fluidSolidWorldForScene(scene).ground);
    this.coverage = new Map([...this.bodies].map(([id, b]) => [id, b.native.getPosition()]));
  }
  ensureCoverage() {
    // Finite authored solids were all compiled at admission. Only procedural
    // ground needs a moving neighbourhood; rebuilding the whole pool every
    // metre otherwise stalls steering and climbing.
    if (!this.followsProceduralGround) return;
    if ([...this.bodies].some(([id, b]) => { const p = b.native.getPosition(), old = this.coverage.get(id); return !old || Math.hypot(p.x-old.x,p.y-old.y,p.z-old.z) > 1; })) this.updateSolids(this.scene);
  }
  ray(origin: Vec3, direction: Vec3, distance: number, maskBits = 5): { entityId?: string; point: Vec3; normal: Vec3; distance: number } | undefined {
    const ray: B3Ray = this.world.castRayClosest(origin, { x: direction.x * distance, y: direction.y * distance, z: direction.z * distance }, { maskBits });
    ray.shape?.delete();
    return ray.hit ? { entityId: this.tags.get(ray.bodyUserData!)?.entityId, point: ray.point!, normal: ray.normal!, distance: ray.fraction! * distance } : undefined;
  }
  /** The body-cut capability's shot (BodyCutShot): fly the arc in frame-long chords against Box3D's shapes; a hull
   * it lands on (BodyRecipe.cuts) takes a body-local cube cut about the hit, which the fluid boundary and the renderer
   * read from its description. Box3D's proxy opens there too, and the body's mass follows its cut geometry. */
  shoot(shot: BodyCutShot): BodyCutHit {
    const g = this.scene.fluid.gravity_m_s2, dt = 1 / 60;
    let p = { ...shot.origin_m }, v = { ...shot.velocity_m_s };
    for (let t = 0; t < shot.flight_s; t += dt) {
      const next = { x: p.x + v.x * dt + g.x * dt * dt / 2, y: p.y + v.y * dt + g.y * dt * dt / 2, z: p.z + v.z * dt + g.z * dt * dt / 2 };
      const d = { x: next.x - p.x, y: next.y - p.y, z: next.z - p.z }, length = Math.hypot(d.x, d.y, d.z);
      const hit = length > 0 ? this.ray(p, { x: d.x / length, y: d.y / length, z: d.z / length }, length, 1) : undefined;
      const surface = shot.surface_y_m !== undefined && next.y < shot.surface_y_m ? (p.y - shot.surface_y_m) / (p.y - next.y) : Infinity;
      if (hit && hit.entityId !== shot.exclude && hit.distance / length <= surface) {
        const body = hit.entityId ? this.bodies.get(hit.entityId) : undefined, time_s = t + dt * hit.distance / length;
        if (!body?.recipe?.cuts) return { entityId: hit.entityId, point_m: hit.point, time_s };
        const position = body.native.getPosition(), rotation = body.native.getRotation();
        let point = hit.point;
        if (body.description.shape === 'sampled-volume') {
          // Box3D's proxy is the hull to a block's resolution: the shot lands where the chord first meets the visible
          // surface (the raster's and picking's), from the chord's start, the proxy hit's neighbourhood included.
          const unit = { x: d.x / length, y: d.y / length, z: d.z / length }, back = Math.min(hit.distance, .5);
          const from = { x: hit.point.x - unit.x * back, y: hit.point.y - unit.y * back, z: hit.point.z - unit.z * back };
          const exact = rigidSampledGeometry(body.description).raycastWorld(position, rotation, from, unit, back + 1, body.description.cuts);
          if (!exact) {
            if (surface <= 1) return { point_m: { x: p.x + d.x * surface, y: shot.surface_y_m!, z: p.z + d.z * surface }, time_s: t + dt * surface };
            p = next; v = { x: v.x + g.x * dt, y: v.y + g.y * dt, z: v.z + g.z * dt }; continue;
          }
          point = exact.point;
        }
        const local = quaternionInverseRotate(rotation, { x: point.x - position.x, y: point.y - position.y, z: point.z - position.z });
        const cuts = body.description.cuts ?? [];
        if (cuts.length >= HULL_CUT_CAPACITY) return { hull: body.entityId, entityId: body.entityId, point_m: point, time_s, full: true };
        const r = shot.radius_m, cut = { center_m: local, halfExtents_m: { x: r, y: r, z: r }, orientation: { w: 1, x: 0, y: 0, z: 0 } };
        // The proxy opens with the description (one edit, every surface): contact first, then the mass on the cut list.
        this.openProxy(body, cut);
        body.description = { ...body.description, cuts: [...cuts, cut] };
        this.weigh(body);
        return { hull: body.entityId, entityId: body.entityId, point_m: point, time_s };
      }
      if (surface <= 1) { const s = surface; return { point_m: { x: p.x + d.x * s, y: shot.surface_y_m!, z: p.z + d.z * s }, time_s: t + dt * s }; }
      p = next; v = { x: v.x + g.x * dt, y: v.y + g.y * dt, z: v.z + g.z * dt };
    }
    return { point_m: p, time_s: shot.flight_s };
  }
  releaseGrab() { if (this.grab) { this.grab.joint.destroy(); this.grab.joint.delete(); this.bodies.get(this.grab.entityId)?.native.applyLinearImpulseToCenter(zero(), true); this.grab.anchor.destroy(); this.grab.anchor.delete(); this.grab = undefined; } }
  command(command: PhysicsCommand, dt: number) {
    if (command.kind === 'grab') {
      if (!command.active) { if (this.grab?.entityId === command.entityId) this.releaseGrab(); return; }
      const body = this.bodies.get(command.entityId);
      if (!body || body.recipe?.motion !== 'dynamic' || body.recipe.character) throw new Error('Body cannot be grabbed');
      if (this.grab?.entityId !== command.entityId) {
        this.releaseGrab();
        const anchor = this.world.createBody({ type: 'kinematic', position: body.native.getPosition() });
        try { this.grab = { entityId: command.entityId, anchor, joint: this.world.createMotorJoint(anchor, body.native, { linearHertz: 5, linearDampingRatio: 1, maxSpringForce: body.native.getMass() * 40, maxSpringTorque: 0, maxVelocityForce: 0, maxVelocityTorque: 0 }) }; }
        catch (error) { anchor.destroy(); anchor.delete(); throw error; }
      }
      this.grab!.anchor.setTargetTransform({ position: command.target_m, rotation: body.native.getRotation() }, dt, true);
      return;
    }
    if (command.kind === 'character-move') { const body = this.bodies.get(command.entityId); if (body?.recipe?.character) this.moveCharacter(body, command.velocity_m_s, command.jump, dt, command.somersault, command.climb, command.turn_rad_s); return; }
    if (command.kind === 'host') throw new Error(`Host capability ${command.capability} commands are routed by the interaction host, not Box3D`);
    const body = [...this.bodies.values()].find(b => b.description.id === command.bodyId);
    if (!body || command.bodyGeneration !== body.generation) throw new Error('Stale physics body command');
    if (command.kind === 'impulse') { body.native.applyLinearImpulseToCenter(command.linear_N_s, true); body.native.applyAngularImpulse(command.angular_N_m_s, true); }
    else body.native.setTargetTransform({ position: command.transform.position_m, rotation: command.transform.orientation }, dt, true);
  }
  private facing(body: WorldBody) { return body.facing ?? 2 * Math.atan2(body.description.orientation.y, body.description.orientation.w); }
  private moveCharacter(body: WorldBody, target: Vec3, jump: boolean, dt: number, somersault = false, climb = false, turn?: number) {
    const motor = body.recipe!.character!, pos = body.native.getPosition(), velocity = body.native.getLinearVelocity();
    const d = body.description.dimensions_m, height = d.y + 2 * d.x;
    const hit = this.ray(pos, { x: 0, y: -1, z: 0 }, height / 2 + .12, 1);
    body.grounded = Boolean(hit && hit.normal.y >= Math.cos(motor.maxSlope * Math.PI / 180) && velocity.y < 1);
    body.coyote = body.grounded ? .1 : Math.max(0, body.coyote - dt);
    body.jumpBuffer = jump ? .12 : Math.max(0, body.jumpBuffer - dt);
    if (body.grounded) body.flipped = false;
    if ((body.flipTime ?? 0) > 0) body.flipTime = Math.max(0, body.flipTime! - dt);
    if (turn !== undefined) {
      // A body-frame command: turn the facing, then carry the velocity into the world.
      body.facing = this.facing(body) + turn * dt;
      const c = Math.cos(body.facing), s = Math.sin(body.facing);
      target = { x: target.x * c + target.z * s, y: target.y, z: target.z * c - target.x * s };
    }
    const targetSpeed = Math.hypot(target.x, target.z);
    if (turn === undefined && targetSpeed > .05 && !body.flipTime) {
      const desired = Math.atan2(target.x, target.z), current = body.facing ?? desired;
      body.facing = current + Math.atan2(Math.sin(desired - current), Math.cos(desired - current)) * Math.min(1, dt * 14);
    }
    // Hold jump beside an authored ladder to climb its outside face, then
    // step onto the landing after the capsule's feet clear the board. Native
    // collision still decides the resulting pose; there are no teleports.
    if (!climb || somersault) body.climbing = undefined;
    const footY = pos.y - height / 2;
    const ladders = this.scene.interaction?.ladders ?? [];
    const ladder = ladders.find(l => l.id === body.climbing) ?? (jump ? ladders.find(l =>
      Math.hypot(pos.x - l.bottom_m.x, pos.z - l.bottom_m.z) < l.width_m / 2 + d.x + .25
      && footY >= l.bottom_m.y - .15 && footY < l.bottom_m.y + .65) : undefined);
    if (ladder && climb && !somersault) {
      body.climbing = ladder.id;
      const bottom = ladder.bottom_m, top = ladder.top_m;
      const length = Math.max(.001, Math.hypot(top.x - bottom.x, top.z - bottom.z));
      const dx = (top.x - bottom.x) / length, dz = (top.z - bottom.z) / length;
      const t = Math.max(0, Math.min(1, (footY - bottom.y) / (top.y - bottom.y)));
      const cleared = footY >= top.y + .12;
      const offset = cleared ? 0 : d.x + .16;
      const goal = { x: bottom.x + (top.x - bottom.x) * t - dx * offset,
        y: top.y + height / 2 + .24, z: bottom.z + (top.z - bottom.z) * t - dz * offset };
      const vx = Math.max(-1.5, Math.min(1.5, (goal.x - pos.x) * 8));
      const vz = Math.max(-1.5, Math.min(1.5, (goal.z - pos.z) * 8));
      const vy = Math.min(2.4, (goal.y - pos.y) * 8);
      const mass = body.native.getMass();
      body.native.applyLinearImpulseToCenter({ x: (vx - velocity.x) * mass,
        y: (vy - velocity.y - this.scene.fluid.gravity_m_s2.y * dt) * mass,
        z: (vz - velocity.z) * mass }, true);
      body.facing = Math.atan2(dx, dz); body.jumpBuffer = 0; body.coyote = 0;
      if (cleared && Math.hypot(pos.x - top.x, pos.z - top.z) < .08) body.climbing = undefined;
      return;
    }
    const support = hit?.entityId ? this.bodies.get(hit.entityId)?.native.getLinearVelocity() : undefined;
    const swimming = body.submerged > .6;
    const wetSpeed = 1 - .45 * body.submerged;
    let tx = target.x * wetSpeed, tz = target.z * wetSpeed;
    if (hit && hit.normal.y > 0 && hit.normal.y < Math.cos(motor.maxSlope * Math.PI / 180)) {
      const into = tx * hit.normal.x + tz * hit.normal.z, n2 = hit.normal.x ** 2 + hit.normal.z ** 2;
      if (into < 0 && n2 > 1e-6) { tx -= into * hit.normal.x / n2; tz -= into * hit.normal.z / n2; }
    }
    const maxChange = motor.acceleration * dt * (swimming ? .45 : body.grounded ? 1 : .3);
    const dx = tx + (support?.x ?? 0) - velocity.x;
    const dz = tz + (support?.z ?? 0) - velocity.z;
    const scale = Math.min(1, maxChange / Math.max(1e-9, Math.hypot(dx, dz)));
    const mass = body.native.getMass();
    let dy = 0;
    if (somersault && !body.flipped && !body.flipTime && !swimming) {
      body.flipTime = .8; body.flipped = true;
      if (body.coyote > 0) body.jumpBuffer = .12;
    }
    if (body.jumpBuffer > 0 && (body.coyote > 0 || swimming)) { dy = Math.sqrt(2 * Math.abs(this.scene.fluid.gravity_m_s2.y) * motor.jumpHeight) + (support?.y ?? 0) - velocity.y; body.jumpBuffer = 0; body.coyote = 0; }
    // Small step-up, only when grounded and the upper ray has clearance.
    const speed = Math.hypot(target.x, target.z);
    if (body.grounded && speed > .01 && motor.stepHeight > 0 && dy === 0) {
      const dir = { x: target.x / speed, y: 0, z: target.z / speed }, foot = pos.y - height / 2;
      const lower = this.ray({ ...pos, y: foot + .03 }, dir, d.x + speed * dt, 1);
      const upper = this.ray({ ...pos, y: foot + motor.stepHeight + .03 }, dir, d.x + speed * dt, 1);
      if (lower && lower.normal.y < .5 && !upper) {
        const down = this.ray({ x: pos.x + dir.x * (d.x + speed * dt), y: foot + motor.stepHeight + .03, z: pos.z + dir.z * (d.x + speed * dt) }, { x: 0, y: -1, z: 0 }, motor.stepHeight, 1);
        const ceiling = this.ray(pos, { x: 0, y: 1, z: 0 }, height / 2 + motor.stepHeight, 1);
        if (down && down.normal.y >= Math.cos(motor.maxSlope * Math.PI / 180) && !ceiling) body.native.setTransform({ ...pos, y: down.point.y + height / 2 + .01 }, body.native.getRotation());
      }
    }
    body.native.applyLinearImpulseToCenter({ x: dx * scale * mass, y: dy * mass, z: dz * scale * mass }, true);
  }
  applyFluid(exchanges: readonly FluidExchange[], identity: TickIdentity) {
    if (identity.tick <= this.lastFluidTick) throw new Error("Fluid exchange already applied");
    const bindings = this.fluidBindings(), byId = new Map(bindings.map(b => [b.state.description.id, b]));
    const validated: { body: WorldBody; state: RigidBodyState; packet: FluidExchange }[] = [];
    const seen = new Set<string>();
    for (const packet of exchanges) {
      if (packet.generation !== identity.generation || packet.tick !== identity.tick || packet.solidRevision !== identity.solidRevision || seen.has(packet.bodyId)) throw new Error('Stale or duplicate fluid exchange');
      seen.add(packet.bodyId);
      const binding = byId.get(packet.bodyId);
      if (!binding || binding.body.generation !== packet.bodyGeneration) throw new Error('Fluid exchange references a stale body');
      const numbers = [...Object.values(packet.linearImpulse_N_s), ...Object.values(packet.angularImpulse_N_m_s), packet.displacedVolume_m3, ...Object.values(packet.fluidVelocity_m_s)];
      if (!numbers.every(Number.isFinite) || packet.displacedVolume_m3 < 0) throw new Error('Invalid fluid exchange');
      validated.push({ ...binding, packet });
    }
    if (seen.size !== bindings.length || bindings.some(b => !seen.has(b.state.description.id))) throw new Error('Incomplete fluid exchange roster');
    const totals = new Map<WorldBody, { linear: Vec3; angular: Vec3; volume: number; materialVolume: number }>();
    for (const {body, state, packet} of validated) {
      let sum = totals.get(body);
      if (!sum) totals.set(body, sum = { linear: zero(), angular: zero(), volume: 0, materialVolume: 0 });
      const center = body.native.getWorldCenterOfMass(), p = state.position_m;
      const r = { x: p.x-center.x, y: p.y-center.y, z: p.z-center.z }, j = packet.linearImpulse_N_s;
      sum.linear.x += j.x; sum.linear.y += j.y; sum.linear.z += j.z;
      // GPU pressure torque is about the panel centre. Transfer it to the native COM.
      sum.angular.x += packet.angularImpulse_N_m_s.x + r.y*j.z-r.z*j.y;
      sum.angular.y += packet.angularImpulse_N_m_s.y + r.z*j.x-r.x*j.z;
      sum.angular.z += packet.angularImpulse_N_m_s.z + r.x*j.y-r.y*j.x;
      sum.volume += packet.displacedVolume_m3;
      sum.materialVolume += state.description.shape === 'sampled-volume' ? rigidSampledGeometry(state.description).envelopeVolume_m3 : primitiveVolume(state.description.shape, state.description.dimensions_m);
    }
    for (const [body, sum] of totals) {
      body.submerged = Math.min(1, sum.volume / Math.max(1e-9, sum.materialVolume));
      if ((body.recipe?.motion ?? body.description.motion ?? 'dynamic') === 'dynamic') {
        body.native.applyLinearImpulseToCenter(sum.linear, true);
        body.native.applyAngularImpulse(sum.angular, true);
      }
    }
    this.lastFluidTick = identity.tick;
  }
  step(dt: number): SensorContact[] {
    if (this.disposed) throw new Error('Physics world disposed');
    if (!(dt > 0 && dt <= .1)) throw new Error('Interactive step must be in (0, 0.1] seconds');
    this.world.step(dt, 4);
    const events = this.world.getSensorEvents();
    return ([['begin', true], ['end', false]] as const).flatMap(([name, entered]) => events[name].flatMap(e => {
      const sensorEntityId = this.shapeEntities.get(e.sensorUserData!), visitorEntityId = this.shapeEntities.get(e.visitorUserData!);
      if (!sensorEntityId || !visitorEntityId) return [];
      const key = `${sensorEntityId}/${visitorEntityId}`, shapeKey = `${e.sensorUserData}/${e.visitorUserData}`;
      const pairs = this.sensorPairs.get(key) ?? new Set<string>(), before = pairs.size > 0;
      if (entered) pairs.add(shapeKey); else pairs.delete(shapeKey);
      if (pairs.size) this.sensorPairs.set(key, pairs); else this.sensorPairs.delete(key);
      return before !== (pairs.size > 0) ? [{ sensorEntityId, visitorEntityId, entered: pairs.size > 0 }] : [];
    }));
  }
  private bodyState(body: WorldBody): RigidBodyState {
      const state = initializeRigidBody(body.description);
      if (body.recipe?.motion === 'kinematic') state.kinematic = true;
      state.position_m = body.native.getPosition(); state.orientation = body.native.getRotation();
      state.linearVelocity_m_s = body.native.getLinearVelocity(); state.angularVelocity_rad_s = body.native.getAngularVelocity();
      const center = body.native.getWorldCenterOfMass(), p = state.position_m, w = state.angularVelocity_rad_s;
      const r = { x: p.x-center.x, y: p.y-center.y, z: p.z-center.z };
      state.linearVelocity_m_s = { x: state.linearVelocity_m_s.x+w.y*r.z-w.z*r.y,
        y: state.linearVelocity_m_s.y+w.z*r.x-w.x*r.z, z: state.linearVelocity_m_s.z+w.x*r.y-w.y*r.x };
      if (body.recipe?.character) {
        const yaw = this.facing(body);
        const pitch = body.flipTime ? (1 - body.flipTime / .8) * Math.PI * 2 : 0;
        state.renderOrientation = quaternionMultiply({ w: Math.cos(yaw / 2), x: 0, y: Math.sin(yaw / 2), z: 0 },
          { w: Math.cos(pitch / 2), x: Math.sin(pitch / 2), y: 0, z: 0 });
      }
      return state;
  }
  private fluidBindings(boundary = true) {
    return [...this.bodies.values()].filter(body => !body.recipe?.sensor)
      .flatMap(body => fluidBodyParts(this.bodyState(body), body.recipe, boundary).map(state => ({ body, state })));
  }
  renderBodies(): RigidBodyState[] { return this.fluidBindings().map(b => b.state); }
  fluidBodyGenerations(): Readonly<Record<string, number>> {
    return Object.fromEntries(this.fluidBindings().map(b => [b.state.description.id, b.body.generation]));
  }
  snapshots(): BodySnapshot[] {
    return [...this.bodies.values()].map(body => {
      const position = body.native.getPosition(), radius = boundingRadius(body.description);
      const value: BodySnapshot = { entityId: body.entityId, bodyId: body.description.id, bodyGeneration: body.generation,
        authority: body.recipe?.character ? 'character' : body.recipe?.motion === 'kinematic' ? 'kinematic' : (body.recipe?.motion ?? body.description.motion) === 'static' ? 'static' : 'dynamic',
        // A character's capsule never rotates; its orientation is the way it faces.
        transform: { position_m: position, orientation: body.recipe?.character ? { w: Math.cos(this.facing(body) / 2), x: 0, y: Math.sin(this.facing(body) / 2), z: 0 } : body.native.getRotation() }, linearVelocity_m_s: body.native.getLinearVelocity(), angularVelocity_rad_s: body.native.getAngularVelocity(), shapeId: body.description.shape,
        grounded: body.grounded, submergedFraction: body.submerged,
        bounds_m: { min: { x: position.x - radius, y: position.y - radius, z: position.z - radius }, max: { x: position.x + radius, y: position.y + radius, z: position.z + radius } } };
      assertFiniteSnapshot(value); return value;
    });
  }
  destroy() {
    if (this.disposed) return; this.disposed = true;
    this.releaseGrab();
    this.world.destroy();
    for (const body of this.bodies.values()) { for (const { shape } of body.proxy?.pieces ?? []) shape.delete(); body.proxy?.ballast?.delete(); body.native.delete(); body.bearing?.joint.delete(); body.bearing?.anchor.delete(); }
    for (const chunk of this.chunks.values()) chunk.body.delete();
    for (const body of this.walls?.bodies ?? []) body.delete(); this.walls = undefined;
    this.world.delete(); this.bodies.clear(); this.tags.clear(); this.shapeEntities.clear(); this.sensorPairs.clear(); this.chunks.clear();
  }
}

/** The largest native wall box, metres on a side. Box3D loses contacts elsewhere in the world once a shape is around
 * 100 m across (a ball rolling off a board lost its support 25 cm early), so a wall is tiled into boxes no larger. */
const WALL_TILE_M = 40;
/**
 * The container's walls (containerWallPlanes: the rigid kernel's planes) as static boxes for a native world. A plane
 * keeps `normal . x >= offset`; its boxes fill `offset - thickness <= normal . x <= offset`, so none reaches into the
 * container, and run past it along the plane by the container's largest extent (the kernel's planes are unbounded: a
 * body over an open top's rim still meets the wall it would meet in the fluid, within that margin).
 */
export function containerWallBoxes(container: SceneDescription['container'], margin_m = Math.max(2, container.width_m, container.height_m, container.depth_m)): { center: Vec3; half: Vec3 }[] {
  const lo = [-.5 * container.width_m, 0, -.5 * container.depth_m], hi = [.5 * container.width_m, container.height_m, .5 * container.depth_m];
  const thickness = 2, boxes: { center: Vec3; half: Vec3 }[] = [];
  for (const { normal, offset } of containerWallPlanes(container)) {
    const axis = normal.findIndex(v => v !== 0), sign = normal[axis]!, [u, v] = [0, 1, 2].filter(a => a !== axis) as [number, number];
    const tiles = (a: number) => { const a0 = lo[a]! - margin_m, a1 = hi[a]! + margin_m, n = Math.ceil((a1 - a0) / WALL_TILE_M); return Array.from({ length: n }, (_, k) => [a0 + (a1 - a0) * k / n, a0 + (a1 - a0) * (k + 1) / n] as const); };
    for (const [u0, u1] of tiles(u)) for (const [v0, v1] of tiles(v)) {
      const center = [0, 0, 0], half = [0, 0, 0];
      // The plane is x[axis] = sign * offset; the box lies on its outside, against the normal.
      center[axis] = sign * offset - sign * .5 * thickness; half[axis] = .5 * thickness;
      center[u] = .5 * (u0 + u1); half[u] = .5 * (u1 - u0); center[v] = .5 * (v0 + v1); half[v] = .5 * (v1 - v0);
      boxes.push({ center: { x: center[0]!, y: center[1]!, z: center[2]! }, half: { x: half[0]!, y: half[1]!, z: half[2]! } });
    }
  }
  return boxes;
}
