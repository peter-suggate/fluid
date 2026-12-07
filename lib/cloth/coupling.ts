/**
 * The cloth in an interactive scene (lib/interaction): its external terms (external-wgsl.ts) from the document and the
 * scene, and the frames of each step from the interactive world's bodies.
 *
 * - Attachments (ClothDocument.attachments): the vertices in each rest-space region, held by their body; the bodies
 *   take the first frame slots, in the document's order.
 * - Water (ClothMaterial.fluid): each vertex's share of its triangles' drag coefficients rho_w C A / 2 and buoyancy
 *   rho_w |g| m / rho_fibre; the velocity and wet fraction are sampled each step (fluid-sample.ts).
 * - Contact: every moving body of the world (Box3D's dynamic and kinematic bodies; static ones are scenery the scene's
 *   solids carry) as an analytic shape the cloth contacts, but never a body the document is attached to.
 *
 * A body's frame over the step runs from its pose at the step start to its own prediction at the end (its velocity
 * over dt: the world integrates after the fluid and the cloth); a dynamic body (positive inverse mass, not held) also
 * carries its mass and inertia, and its pose joins the cloth's Newton step (the joint solve, external-wgsl.ts). The reactions return as impulses on the bodies in the
 * step's fluid exchange; Box3D applies them with the water's.
 */
import type { RigidBodyState } from '../core/rigid-body';
import type { SceneDescription } from '../core/model';
import type { ClothExternalFrame, ClothExternalVertex, ClothFrameReaction } from './gpu-solver';
import { CLOTH_EXT_FRAMES } from './external-wgsl';
import { sampledBodyGeometry, sampledBodySlot, type SampledBodySpec } from '../core/sampled-body';
import type { ClothDocument, ClothVector } from './types';

export interface ClothCouplingTerms {
  /** The attachments' bodies, in frame slot order. */
  readonly bodies: readonly string[];
  readonly vertices: readonly (ClothExternalVertex | undefined)[];
  /** Whether any material has water terms (the step samples the fluid). */
  readonly fluid: boolean;
}

/** Whether a document runs with external terms in this scene; a document that needs a world it lacks fails. */
export function clothCoupled(document: ClothDocument, scene: SceneDescription): boolean {
  const needs = !!document.attachments?.length || document.materials.some(m => m.fluid);
  const interactive = !!scene.interaction?.entities.length;
  if (needs && !interactive) throw new Error(`Cloth document '${document.id}': body attachments and water terms run only in an interactive scene`);
  return interactive;
}

/** Whether `scene` runs any cloth coupled to its interactive world (the `cloth` host capability): a document with
 * attachments or water terms, in a scene with interaction entities. */
export function sceneClothCoupled(scene: SceneDescription): boolean {
  return !!scene.interaction?.entities.length
    && !!scene.cloth?.some(d => !!d.attachments?.length || d.materials.some(m => m.fluid));
}

/** The document's external vertex terms in `scene` (vertex masses and groups as the solver model has them). */
export function clothCouplingTerms(document: ClothDocument, scene: SceneDescription, groups: ArrayLike<number>): ClothCouplingTerms {
  if (document.geometry.kind !== 'inline') throw new Error(`Cloth document '${document.id}' has an unsupported geometry kind`);
  const data = document.geometry.data, x = data.restPositions_m, tri = data.triangles, N = x.length / 3;
  const terms: { frame?: number; weight?: number; normalDrag: number; tangentialDrag: number; buoyancy_N: number }[] =
    Array.from({ length: N }, () => ({ normalDrag: 0, tangentialDrag: 0, buoyancy_N: 0 }));
  const rho = scene.fluid.density_kg_m3, g = scene.fluid.gravity_m_s2, gn = Math.hypot(g.x, g.y, g.z);
  let fluid = false;
  for (let f = 0; f < tri.length / 3; f++) {
    const m = document.materials[data.triangleMaterials?.[f] ?? 0]!;
    if (!m.fluid) continue;
    fluid = true;
    const [a, b, c] = [tri[3 * f]!, tri[3 * f + 1]!, tri[3 * f + 2]!];
    const e1 = [0, 1, 2].map(k => x[3 * b + k]! - x[3 * a + k]!), e2 = [0, 1, 2].map(k => x[3 * c + k]! - x[3 * a + k]!);
    const share = Math.hypot(e1[1]! * e2[2]! - e1[2]! * e2[1]!, e1[2]! * e2[0]! - e1[0]! * e2[2]!, e1[0]! * e2[1]! - e1[1]! * e2[0]!) / 6;
    for (const v of [a, b, c]) {
      const t = terms[v]!;
      t.normalDrag += rho * m.fluid.normalDrag * share / 2;
      t.tangentialDrag += rho * m.fluid.tangentialDrag * share / 2;
      t.buoyancy_N += rho * gn * share * m.arealDensity_kg_m2 / m.fluid.density_kg_m3;
    }
  }
  const bodies: string[] = [];
  (document.attachments ?? []).forEach((attachment, i) => {
    let slot = bodies.indexOf(attachment.body);
    if (slot < 0) { slot = bodies.length; bodies.push(attachment.body); }
    if (bodies.length > CLOTH_EXT_FRAMES) throw new Error(`Cloth document '${document.id}' attaches to more than ${CLOTH_EXT_FRAMES} bodies`);
    let held = 0;
    for (let v = 0; v < N; v++) {
      if (Math.hypot(x[3 * v]! - attachment.rest_m[0], x[3 * v + 1]! - attachment.rest_m[1], x[3 * v + 2]! - attachment.rest_m[2]) > attachment.radius_m) continue;
      if (groups[v]! > 0) throw new Error(`Cloth document '${document.id}': attachment ${i} holds vertex ${v}, which a script pins`);
      if (terms[v]!.frame !== undefined) throw new Error(`Cloth document '${document.id}': vertex ${v} lies in two attachments`);
      terms[v]!.frame = slot; terms[v]!.weight = attachment.weight ?? 1; held++;
    }
    if (!held) throw new Error(`Cloth document '${document.id}': attachment ${i} (body '${attachment.body}') holds no vertex within ${attachment.radius_m} m of its rest point`);
  });
  return { bodies, fluid, vertices: terms.map(t => t.frame === undefined && !t.normalDrag && !t.tangentialDrag && !t.buoyancy_N ? undefined : t) };
}

type Quaternion = readonly [number, number, number, number];

/** q advanced by the world angular velocity w over dt: exp(w dt / 2) q. */
export function clothAdvanceOrientation(q: Quaternion, w: ClothVector, dt: number): Quaternion {
  const angle = Math.hypot(...w) * dt;
  if (!(angle > 0)) return q;
  const s = Math.sin(angle / 2) / (angle / dt), d = [w[0] * s, w[1] * s, w[2] * s, Math.cos(angle / 2)] as const;
  const r = [
    d[3] * q[0] + d[0] * q[3] + d[1] * q[2] - d[2] * q[1],
    d[3] * q[1] - d[0] * q[2] + d[1] * q[3] + d[2] * q[0],
    d[3] * q[2] + d[0] * q[1] - d[1] * q[0] + d[2] * q[3],
    d[3] * q[3] - d[0] * q[0] - d[1] * q[1] - d[2] * q[2]] as const;
  const l = Math.hypot(...r);
  return [r[0] / l, r[1] / l, r[2] / l, r[3] / l];
}

/** A body's shape as the cloth contacts it (box dimensions are full extents; a capsule's segment is y, dimensions.y long). */
export function clothBodyShape(body: RigidBodyState['description']): ClothExternalFrame['shape'] {
  const d = body.dimensions_m;
  switch (body.shape) {
    case 'box': return { kind: 'box', halfExtents_m: [d.x / 2, d.y / 2, d.z / 2] };
    case 'sphere': return { kind: 'sphere', radius_m: d.x };
    case 'capsule': return { kind: 'capsule', radius_m: d.x, halfLength_m: d.y / 2 };
    case 'sampled-volume':
      if (!body.sampledVolume) throw new Error(`Cloth contact: sampled-volume body '${body.id}' has no sampledVolume spec`);
      return clothSampledShape(body.sampledVolume);
    default: throw new Error(`Cloth contact with an interactive body of shape '${body.shape}' is not supported ('${body.id}')`);
  }
}

/** The sampled-volume geometry slots of the scene's bodies a document may contact (ClothExternalOptions.sampledSlots):
 * every moving, non-boundary `sampled-volume` body but those it is attached to (`attached`, ClothCouplingTerms.bodies:
 * it never contacts them, so no contact field is built for them). Its geometry must be loaded (sampledBodyGeometry throws). */
export function clothSampledSlots(scene: SceneDescription, attached: readonly string[] = []): number[] {
  const slots = new Set<number>();
  for (const b of scene.rigidBodies ?? []) {
    if (b.shape !== 'sampled-volume' || b.motion === 'static' || b.fluidBoundary || attached.includes(b.id)) continue;
    if (!b.sampledVolume) throw new Error(`Cloth contact: sampled-volume body '${b.id}' has no sampledVolume spec`);
    slots.add(sampledBodySlot(b.sampledVolume));
  }
  return [...slots].sort((x, y) => x - y);
}

/** A sampled-volume body's contact shape: the C1 true-distance contact field built from its loaded geometry
 * (contact-field.ts; the solver's ClothExternalOptions.sampledSlots must hold its slot); reach covers its bounds' farthest corner. */
export function clothSampledShape(spec: SampledBodySpec): ClothExternalFrame['shape'] {
  const { min, max } = sampledBodyGeometry(spec).bounds;
  return { kind: 'sampled', slot: sampledBodySlot(spec), reach_m: Math.hypot(Math.max(-min.x, max.x), Math.max(-min.y, max.y), Math.max(-min.z, max.z)) };
}

/** Whether the cloth contacts this body of the world: a moving body (dynamic or kinematic), not a fluid enclosure. */
export function clothContactsBody(body: RigidBodyState): boolean {
  return body.description.motion !== 'static' && !body.description.fluidBoundary;
}

/** The step's frames for one document: its attachment bodies (in slot order), then every other body it contacts. */
export function clothStepFrames(terms: ClothCouplingTerms, bodies: readonly RigidBodyState[], dt: number, gravity: ClothVector = [0, 0, 0]): { frames: ClothExternalFrame[]; ids: string[] } {
  const byId = new Map(bodies.map(b => [b.description.id, b]));
  const frame = (b: RigidBodyState, contact: boolean): ClothExternalFrame => {
    const p = b.position_m, v = b.linearVelocity_m_s, w = b.angularVelocity_rad_s, o = b.orientation;
    const q: Quaternion = [o.x, o.y, o.z, o.w];
    // A dynamic body yields to the cloth within the step (its mass and inertia); a kinematic, held or static one keeps
    // its path.
    // Its prediction is the world's own symplectic step without the cloth: p + (v + g dt) dt (the cloth's push is then
    // the only difference, as Box3D adds the reaction impulse to the same step).
    const I = b.inertiaBody_kg_m2, dynamic = b.inverseMass_kg > 0 && !b.held && !b.kinematic, a = dynamic ? gravity.map(c => c * dt * dt) : [0, 0, 0];
    return { shape: contact ? clothBodyShape(b.description) : { kind: 'none' }, contact,
      ...(contact && b.description.cuts?.length ? { cuts: b.description.cuts } : {}),
      // The cloth's friction against the body: the body's own coefficient (as on the scene's moving solid, scene-contact.ts).
      ...(contact && b.description.friction > 0 ? { friction: b.description.friction } : {}),
      ...(dynamic ? { body: { mass_kg: b.mass_kg, inertia_kg_m2: [I.x, I.y, I.z] as ClothVector } } : {}),
      start: { position_m: [p.x, p.y, p.z], orientation: q },
      end: { position_m: [p.x + v.x * dt + a[0]!, p.y + v.y * dt + a[1]!, p.z + v.z * dt + a[2]!], orientation: clothAdvanceOrientation(q, [w.x, w.y, w.z], dt) } };
  };
  const frames: ClothExternalFrame[] = [], ids: string[] = [];
  for (const id of terms.bodies) {
    const b = byId.get(id);
    if (!b) throw new Error(`Cloth attachment body '${id}' is not a body of the interactive world`);
    frames.push(frame(b, false)); ids.push(id);
  }
  for (const b of bodies) {
    if (terms.bodies.includes(b.description.id) || !clothContactsBody(b)) continue;
    frames.push(frame(b, true)); ids.push(b.description.id);
  }
  if (frames.length > CLOTH_EXT_FRAMES) throw new Error(`Cloth contact takes at most ${CLOTH_EXT_FRAMES} interactive bodies a document, got ${frames.length}`);
  return { frames, ids };
}

/** Sum reactions into `into` by body id (several documents can push one body). */
export function addClothReactions(into: Map<string, ClothFrameReaction>, ids: readonly string[], reactions: readonly ClothFrameReaction[]): void {
  reactions.forEach((r, i) => {
    const id = ids[i]!, held = into.get(id);
    into.set(id, held ? { linear_N_s: [0, 1, 2].map(a => held.linear_N_s[a]! + r.linear_N_s[a]!) as unknown as ClothVector,
      angular_N_m_s: [0, 1, 2].map(a => held.angular_N_m_s[a]! + r.angular_N_m_s[a]!) as unknown as ClothVector } : r);
  });
}
