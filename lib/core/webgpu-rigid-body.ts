import { workshopMaterials } from "./workshop-materials";
import { ROUNDED_PLATE_RENDER_TAG, SAMPLED_VOLUME_RENDER_TAG } from "./rigid-cut-render";
import { sampledBodySlot, sampledBodySlots } from "./sampled-body";
import { GPU_RIGID_BODY_CAPACITY } from "./rigid-capacity";
import { RIGID_MOTOR_FLOATS, rigidMotorWGSL, rigidControlOwnerId, rigidMotorStrength, updateRigidMotorDrive, type RigidMotorDrive } from "./rigid-motor";
import { rigidAppearanceSkin } from "./rigid-appearance";
import { sculptCollisionWGSL } from "./sculpt-collision.wgsl";
import type { RigidBodyDescription, SceneDescription } from "./model";
import { rigidAssemblyContactWGSL, rigidAssemblySolidWGSL, rigidAxleLanes, rigidContactTableHeader, rigidContactTableLayout, rigidContactTableThreads, rigidContactTableWGSL, RIGID_CONTACT_ITERATIONS, RIGID_MOTOR_AXLE_FLOAT, RIGID_TABLE_WORKGROUP, type RigidAssemblySolidLayout } from "./rigid-assembly-contact";
import type { SolidOccupancyMaskWalls } from "./solid-occupancy-mask";
import type { Quaternion, Vec3 } from "./model";
import { boundingRadius, primitiveVolume, quaternionInverseRotate, quaternionRotate, rigidSampledGeometry, type RigidBodyState } from "./rigid-body";
import { SVO_PRIMITIVE_MOTION_STRIDE_BYTES, svoPrimitiveMotionWGSL } from "../svo/features/scene-publication/svo-primitive-motion";
import { sceneHasTerrain } from "./terrain";
import {
  SCENE_SHAPES_BY_CODE,
  SCENE_SHAPE_PALETTE_LINEAR,
  sceneShapeCode,
  sceneShapePresentationWgsl,
  sceneShapeRenderHalfExtent_m,
  sceneShapeWgsl,
} from "./scene-shape";
import { VOXEL_MATERIAL_IDS } from "./voxel-scene";
import { proceduralSolidRenderWGSL } from "./procedural-solid-render.wgsl";
import type { GPUInitializationTask } from "./gpu-initialization";

export { GPU_RIGID_BODY_CAPACITY } from "./rigid-capacity";
/**
 * The first owner id that is *not* a rigid body.
 *
 * Owner ids 0..GPU_RIGID_BODY_CAPACITY-1 name a slot in the rigid arenas, which
 * are sized at that capacity whether or not the scene fills them; everything
 * else in the scene — scenery proxies, fixture lights — is numbered from
 * here.
 *
 * It used to be `scene.rigidBodies.length`, which made every scenery object's
 * owner id a function of how many solids the scene happened to hold. Adding one
 * renumbered the whole published render source, which is why the roster length
 * sat in the solver's seed tier and why dropping a body into running water
 * restarted the clock. Pinned, the two ranges are disjoint by construction
 * rather than by arithmetic. See `rigidAllocationKey`.
 */
export const SCENE_ENVIRONMENT_OWNER_BASE = GPU_RIGID_BODY_CAPACITY;
/**
 * What `material.z` says about a body's motion.
 *
 * Three states, not two, because "does it integrate?" and "is it a fixed part
 * of the scene?" stopped being the same question the moment a body could be
 * picked up. A held body must keep publishing the volume it displaces — that is
 * the whole point of dipping a cup — while refusing gravity, contacts and pair
 * impulses, and neither of the two states that existed can say that.
 */
export const GPU_RIGID_MOTION_LANES = Object.freeze({
  /** Authored static: no integration, authored waterline volume. */
  fixed: 0,
  /** Ordinary dynamic: integrates, publishes its live displaced volume. */
  dynamic: 1,
  /** In the user's hand: publishes displacement, integrates nothing. */
  held: 2,
});

/** The lane `syncBodies` packs for one body. */
export function rigidMotionLane(body: RigidBodyState): number {
  if (body.description.motion === "static") return GPU_RIGID_MOTION_LANES.fixed;
  return body.held ? GPU_RIGID_MOTION_LANES.held : GPU_RIGID_MOTION_LANES.dynamic;
}

export const GPU_RIGID_STATE_FLOATS = 32;

/**
 * The 32 floats `syncBodies` packs for one body (lane 29, the motion
 * generation, is written by the caller). Pure, so the CPU mirror of the kernel
 * (`stepRigidMirror`) starts from exactly the record the GPU receives.
 */
export function rigidStateRecord(body: RigidBodyState, rho: number, selection: number): number[] {
  // A sampled-volume body packs its geometry's slot in d.x: the solver's support/bounding/volume arms, the brick
  // engine's distance grid and the raster's bricks are all keyed by it (lib/core/sampled-body.ts).
  const d = body.description.shape === "sampled-volume" ? { x: sampledBodySlot(body.description.sampledVolume!), y: 0, z: 0 } : body.description.dimensions_m;
  const q = body.orientation, shape = sceneShapeCode(body.description.shape);
  // Same reason as the palette: this was a hand-rolled ternary chain that
  // fell through to the capsule's radius for anything it did not name, so a
  // cup was packed with a bounding sphere it does not have.
  const radius = boundingRadius(body.description);
  // A held body is immovable rather than weightless: zero inverse mass and
  // inertia is what makes `planeContact` return early and `applyImpulse` a
  // no-op, so a wall or a neighbouring crate cannot push the thing in the
  // user's hand. Gravity is refused separately, by the motion lane below.
  const inverseMass = body.held ? 0 : body.inverseMass_kg * rho;
  const inverseInertia = body.held
    ? { x: 0, y: 0, z: 0 }
    : { x: body.inverseInertiaBody_kg_m2.x*rho, y: body.inverseInertiaBody_kg_m2.y*rho, z: body.inverseInertiaBody_kg_m2.z*rho };
  // Negative shape codes are fluid-only interior boundaries: they reach no
  // static surface (rigidShapeSupportRadius is zero); presentation keeps
  // the ordinary shape code.
  const fluidShape = body.description.fluidBoundary === "interior" ? -shape-1 : shape;
  return [body.position_m.x,body.position_m.y,body.position_m.z,fluidShape,d.x,d.y,d.z,radius,q.w,q.x,q.y,q.z,body.linearVelocity_m_s.x,body.linearVelocity_m_s.y,body.linearVelocity_m_s.z,inverseMass,body.angularVelocity_rad_s.x,body.angularVelocity_rad_s.y,body.angularVelocity_rad_s.z,body.description.density_kg_m3,inverseMass,inverseInertia.x,inverseInertia.y,inverseInertia.z,body.angularMomentum_kg_m2_s.x,body.angularMomentum_kg_m2_s.y,body.angularMomentum_kg_m2_s.z,body.description.restitution,body.description.friction,0,rigidMotionLane(body),selection];
}

/**
 * The motor uniform for a roster: pivot/parent, offset/phase, axis/speed,
 * orientation, timing, the appearance skin (floats 20-23) and the axle
 * envelope (floats 24-27) that motor-assembly contact supports. `drives[i]`
 * is the body's ramped drive, undefined for a body without a motor.
 */
export function rigidMotorRecords(descriptions: readonly RigidBodyDescription[], drives: readonly (RigidMotorDrive | undefined)[]): Float32Array<ArrayBuffer> {
  const ids = descriptions.map(d => d.id), axles = rigidAxleLanes(descriptions);
  const motorData = new Float32Array(GPU_RIGID_BODY_CAPACITY*RIGID_MOTOR_FLOATS);
  descriptions.forEach((description,index) => {
    const m=description.motorAttachment, at=index*RIGID_MOTOR_FLOATS, skin=rigidAppearanceSkin(description);
    if(m){const parent=ids.indexOf(m.parentId);if(parent<0)throw new Error(`Missing motor parent ${m.parentId}`);
      const drive=drives[index];if(!drive)throw new Error(`Missing motor drive for ${description.id}`);
      motorData.set([m.pivot_m.x,m.pivot_m.y,m.pivot_m.z,parent+1,m.offset_m.x,m.offset_m.y,m.offset_m.z,m.phase_rad + drive.phaseOffset_rad,
        m.axis.x,m.axis.y,m.axis.z,m.angularSpeed_rad_s * drive.strength,m.orientation.w,m.orientation.x,m.orientation.y,m.orientation.z,m.startTime_s,m.rampUp_s,0,0],at);}
    const hinge = description.springHingeZ;
    if (hinge) {
      const p = description.position_m, a = hinge.pivot_m;
      motorData.set([a.x, a.y, a.z, -1, p.x-a.x, p.y-a.y, p.z-a.z,
        2*Math.atan2(description.orientation.z,description.orientation.w),
        hinge.stiffness_Nm_rad, hinge.damping_Nms_rad, ...hinge.limits_rad, hinge.neutral_rad ?? 0], at);
    }
    if (description.launcher) motorData[at + 18] = 1;
    if(description.finish && !skin) { motorData[at+19] = 1; motorData.set(workshopMaterials[description.finish].color, at+20); }
    if(skin)motorData.set([...skin.half,skin.shape],at+20);
    motorData.set(axles[index]!,at+RIGID_MOTOR_AXLE_FLOAT);
  });
  return motorData;
}
/** Position, orientation, both velocities and the held flag: what `commandSignatures` signs. */
const SYNCED_COMMAND_FLOATS = 14;
export const GPU_RIGID_STATE_BYTES = GPU_RIGID_BODY_CAPACITY * GPU_RIGID_STATE_FLOATS * 4;
export const GPU_RIGID_RENDER_FLOATS = 16;
export const GPU_RIGID_RENDER_BYTES = GPU_RIGID_BODY_CAPACITY * GPU_RIGID_RENDER_FLOATS * 4;
export const GPU_RIGID_MOTION_BYTES = GPU_RIGID_BODY_CAPACITY * SVO_PRIMITIVE_MOTION_STRIDE_BYTES;
export const GPU_RIGID_IMMERSED_VOLUME_BYTES = GPU_RIGID_BODY_CAPACITY * 4;
const GPU_RIGID_PICK_BYTES = 48;

export interface GPURigidBodyPick {
  bodyIndex: number;
  distance_m: number;
  position_m: Vec3;
  orientation: Quaternion;
}

/** Where one body actually is, as opposed to where the host last told it to be. */
export interface GPURigidBodyPose {
  position_m: Vec3;
  orientation: Quaternion;
}

/**
 * The compact SolidWorld occupancy projection consumed by moving-body contact.
 *
 * The adaptive solver supplies its existing SOC1 arena. This is deliberately a
 * structural view rather than another static-solid upload: fluid apertures and
 * rigid contacts consequently observe the same missing or occupied voxel.
 */
export interface GPURigidSolidWorldCollisionSource {
  readonly buffer: GPUBuffer;
  readonly baseWords: number;
  readonly directoryCapacity: number;
  readonly directoryBaseWords: number;
  readonly regionCapacity: number;
  readonly regionBaseWords: number;
  readonly regionWords: number;
  readonly entryWords: number;
  readonly pageBaseWords: number;
  readonly pageWords: number;
  readonly fractionPageWords: number;
  readonly origin_m: readonly [number, number, number];
  readonly cellSize_m: readonly [number, number, number];
}

/** Shared, edit-aware sampled boundary already resident in the fluid solver. */
export interface GPURigidProceduralCollisionSource {
  readonly sculptCollision?: boolean;
  /**
   * The fluid's solid mask lies at word 0 of `buffer`: motor assemblies
   * contact it and the container's shell less the sculpt cuts in place of
   * the container's planes (rigidAssemblySolidWGSL). Needs `sculptCollision`.
   */
  readonly assemblySolid?: { readonly cells: readonly [number, number, number]; readonly walls: SolidOccupancyMaskWalls };
  readonly buffer: GPUBuffer;
  readonly pointerWord: number;
  readonly origin_m: readonly [number, number, number];
  readonly cellSize_m: readonly [number, number, number];
}

/** The assembly solid a procedural source carries, if any; a source that names one it cannot serve is refused. */
export function rigidAssemblySolidLayout(source: GPURigidProceduralCollisionSource | undefined, terrainContact: boolean): RigidAssemblySolidLayout | undefined {
  const solid = source?.assemblySolid;
  if (!solid) return undefined;
  if (!source.sculptCollision) throw new Error("Assembly voxel contact reads the sculpt cut field: attach it with sculptCollision");
  return { cells: solid.cells, walls: solid.walls, origin_m: source.origin_m, cellSize_m: source.cellSize_m, floor: !terrainContact };
}
function rigidProceduralContactWGSL(source: GPURigidProceduralCollisionSource): string {
  const vector = (v: readonly number[]) => `vec3f(${v.map(n => `${n}`).join(",")})`;
  return /* wgsl */ `
@group(0) @binding(10) var<storage,read> rigidBoundary:array<u32>;
${source.sculptCollision ? sculptCollisionWGSL("rigidBoundary") : ""}
${proceduralSolidRenderWGSL(`rigidBoundary[${source.pointerWord}u]`, "rigidBoundary[index]",
    vector(source.cellSize_m), vector(source.origin_m), "rigidBoundary")}
fn proceduralContact(body:ptr<function,RigidBody>,index:u32){
  if((*body).inverseMassInertia.x<=0.0){return;}
  let sample=rigidBoundarySample((*body).positionShape.xyz);
  let magnitude=length(sample.xyz);
  if(sample.w>=1e19||magnitude<1e-8){return;}
  let normal=sample.xyz/magnitude;
  // Normalize the implicit field's value by its gradient, preserving its
  // distance even when the procedural author used a non-unit field.
  staticSurfaceContact(body,index,normal,sample.w/magnitude);
}
`;
}

/**
 * Whether two published pose tables say the same thing.
 *
 * Exact comparison, not a tolerance: the question is whether the readback
 * carries news, and the numbers come from the same decode of the same buffer,
 * so a body that has not moved compares equal bit for bit. A tolerance here
 * would instead make a slow drift invisible until it crossed the threshold, and
 * a gizmo that snaps every few seconds is worse than one that tracks.
 */
export function samePublishedBodyPoses(
  a: Readonly<Record<string, GPURigidBodyPose>>,
  b: Readonly<Record<string, GPURigidBodyPose>>,
): boolean {
  const keys = Object.keys(a);
  if (keys.length !== Object.keys(b).length) return false;
  return keys.every((id) => {
    const left = a[id], right = b[id];
    if (!right) return false;
    return left.position_m.x === right.position_m.x
      && left.position_m.y === right.position_m.y
      && left.position_m.z === right.position_m.z
      && left.orientation.w === right.orientation.w
      && left.orientation.x === right.orientation.x
      && left.orientation.y === right.orientation.y
      && left.orientation.z === right.orientation.z;
  });
}

/** A pose with the body it belongs to, as published from a drawn frame. */
export interface DrawnRigidBodyPose extends GPURigidBodyPose {
  id: string;
}

/** Decode `RenderBody` records into poses. Separated from WebGPU for tests. */
export function decodeGPURigidBodyPoses(values: Float32Array, count: number): GPURigidBodyPose[] {
  const poses: GPURigidBodyPose[] = [];
  for (let index = 0; index < Math.min(count, GPU_RIGID_BODY_CAPACITY); index += 1) {
    const offset = index * GPU_RIGID_RENDER_FLOATS;
    const record = values.subarray(offset, offset + GPU_RIGID_RENDER_FLOATS);
    // A partially published record is not a pose. Falling back to the host
    // mirror is wrong in a different direction, but it is at least a pose the
    // rest of the app already agrees on.
    if (record.length < 12 || !Array.from(record.subarray(0, 12)).every(Number.isFinite)) return poses;
    poses.push({
      position_m: { x: record[0], y: record[1], z: record[2] },
      orientation: { w: record[8], x: record[9], y: record[10], z: record[11] },
    });
  }
  return poses;
}

const rigidTerrainBindingWGSL = /* wgsl */ `
@group(0) @binding(4) var terrainHeights: texture_2d<f32>;
`;
const rigidTerrainContactWGSL = /* wgsl */ `
fn terrainPlane(position: vec3f) -> vec4f {
  // The texture's columns that span the container: all of them, unless the solver's lattice runs past it.
  let dims=vec2i(params.terrain.zw);
  let fx=(position.x/params.container.x+.5)*f32(dims.x); let fz=(position.z/params.container.z+.5)*f32(dims.y);
  let cell=clamp(vec2i(floor(vec2f(fx,fz))),vec2i(0),dims-vec2i(1));
  let xm=max(0,cell.x-1);let xp=min(dims.x-1,cell.x+1);let zm=max(0,cell.y-1);let zp=min(dims.y-1,cell.y+1);
  let h=params.terrain.x; let center=textureLoad(terrainHeights,cell,0).x*h;
  let dx=max(params.container.x/f32(dims.x),1e-6);let dz=max(params.container.z/f32(dims.y),1e-6);
  let dhdx=(textureLoad(terrainHeights,vec2i(xp,cell.y),0).x-textureLoad(terrainHeights,vec2i(xm,cell.y),0).x)*h/(f32(xp-xm)*dx+1e-6);
  let dhdz=(textureLoad(terrainHeights,vec2i(cell.x,zp),0).x-textureLoad(terrainHeights,vec2i(cell.x,zm),0).x)*h/(f32(zp-zm)*dz+1e-6);
  let normal=normalize(vec3f(-dhdx,1,-dhdz)); return vec4f(normal,dot(normal,vec3f(position.x,center,position.z)));
}
`;

const rigidSolidWorldBindingWGSL = /* wgsl */ `
@group(0) @binding(9) var<storage, read> solidWorldOccupancy: array<u32>;
`;

const rigidPlaneContactWGSL = /* wgsl */ `
fn planeContact(body: ptr<function,RigidBody>, normal: vec3f, offset: f32) {
  let rho=max(params.step.y,1e-9); let inverseMass=(*body).inverseMassInertia.x/rho;
  if(inverseMass<=0.0){return;}
  // The body's reach into the plane: its support against the normal (every closed-form shape is symmetric, so this
  // was also support(normal); a sampled hull is not: its masts are not its keel).
  let radius=supportRadius(*body,-normal); let penetration=offset-(dot(normal,(*body).positionShape.xyz)-radius);
  if(penetration<=0.0){return;}
  resolveStaticContact(body,normal,penetration,radius);
}
`;

const rigidSolidWorldContactWGSL = (
  source: GPURigidSolidWorldCollisionSource,
): string => /* wgsl */ `
const RIGID_SOC_BASE:u32=${source.baseWords}u;
const RIGID_SOC_DIRECTORY_CAPACITY:u32=${source.directoryCapacity}u;
const RIGID_SOC_DIRECTORY_BASE:u32=${source.directoryBaseWords}u;
const RIGID_SOC_REGION_CAPACITY:u32=${source.regionCapacity}u;
const RIGID_SOC_REGION_BASE:u32=${source.regionBaseWords}u;
const RIGID_SOC_REGION_WORDS:u32=${source.regionWords}u;
const RIGID_SOC_PAGE_BASE:u32=${source.pageBaseWords}u;
const RIGID_SOC_ENTRY_WORDS:u32=${source.entryWords}u;
const RIGID_SOC_PAGE_WORDS:u32=${source.pageWords}u;
const RIGID_SOC_FRACTION_WORDS:u32=${source.fractionPageWords}u;
const RIGID_SOC_INVALID:u32=0xffffffffu;

fn rigidSolidOriginFine()->vec3i{
  return vec3i(bitcast<i32>(solidWorldOccupancy[RIGID_SOC_BASE+8u]),
    bitcast<i32>(solidWorldOccupancy[RIGID_SOC_BASE+9u]),
    bitcast<i32>(solidWorldOccupancy[RIGID_SOC_BASE+10u]));
}
fn rigidSolidHash(q:vec3i)->u32{
  var hash=0x811c9dc5u;
  hash=(hash^bitcast<u32>(q.x))*0x01000193u;hash^=hash>>16u;
  hash=(hash^bitcast<u32>(q.y))*0x01000193u;hash^=hash>>16u;
  hash=(hash^bitcast<u32>(q.z))*0x01000193u;hash^=hash>>16u;
  hash=hash*0x01000193u;hash^=hash>>16u;return hash|1u;
}
fn rigidSolidFloorDiv8(value:i32)->i32{
  return select(value/8,(value-7)/8,value<0);
}
fn rigidSolidPageAt(q:vec3i)->u32{
  let hash=rigidSolidHash(q);var slot=hash&(RIGID_SOC_DIRECTORY_CAPACITY-1u);
  for(var probe=0u;probe<RIGID_SOC_DIRECTORY_CAPACITY;probe+=1u){
    let at=RIGID_SOC_BASE+RIGID_SOC_DIRECTORY_BASE+slot*RIGID_SOC_ENTRY_WORDS;
    if(solidWorldOccupancy[at]==0u){return RIGID_SOC_INVALID;}
    if(solidWorldOccupancy[at]==2u&&solidWorldOccupancy[at+1u]==hash
      &&bitcast<i32>(solidWorldOccupancy[at+2u])==q.x
      &&bitcast<i32>(solidWorldOccupancy[at+3u])==q.y
      &&bitcast<i32>(solidWorldOccupancy[at+4u])==q.z){
      let page=solidWorldOccupancy[at+5u];
      return select(RIGID_SOC_INVALID,page,
        page<solidWorldOccupancy[RIGID_SOC_BASE+6u]);
    }
    slot=(slot+1u)&(RIGID_SOC_DIRECTORY_CAPACITY-1u);
  }
  return RIGID_SOC_INVALID;
}
fn rigidSolidSdfQ8(worldFine:vec3i)->i32{
  var regionOperation=-1;
  for(var region=0u;region<RIGID_SOC_REGION_CAPACITY;region+=1u){
    let at=RIGID_SOC_BASE+RIGID_SOC_REGION_BASE+region*RIGID_SOC_REGION_WORDS;
    let minimum=vec3i(bitcast<i32>(solidWorldOccupancy[at+1u]),
      bitcast<i32>(solidWorldOccupancy[at+2u]),
      bitcast<i32>(solidWorldOccupancy[at+3u]));
    let maximum=vec3i(bitcast<i32>(solidWorldOccupancy[at+4u]),
      bitcast<i32>(solidWorldOccupancy[at+5u]),
      bitcast<i32>(solidWorldOccupancy[at+6u]));
    if(all(worldFine>=minimum)&&all(worldFine<maximum)){
      regionOperation=i32(solidWorldOccupancy[at]);
    }
  }
  if(regionOperation==1){return -128;}
  if(regionOperation==0){return 32767;}
  let q=worldFine-rigidSolidOriginFine();
  let pageQ=vec3i(rigidSolidFloorDiv8(q.x),rigidSolidFloorDiv8(q.y),
    rigidSolidFloorDiv8(q.z));let local=q-pageQ*8;let page=rigidSolidPageAt(pageQ);
  if(page==RIGID_SOC_INVALID){return 512;}
  let voxel=u32(local.x+8*(local.y+8*local.z));
  let word=solidWorldOccupancy[RIGID_SOC_BASE+RIGID_SOC_PAGE_BASE
    +page*RIGID_SOC_PAGE_WORDS+RIGID_SOC_FRACTION_WORDS+(voxel>>1u)];
  let lane=(word>>(16u*(voxel&1u)))&0xffffu;
  return bitcast<i32>(lane<<16u)>>16;
}
fn voxelInteriorContact(center:vec3f,minimum:vec3f,maximum:vec3f)->vec4f{
  let toMinimum=center-minimum;let toMaximum=maximum-center;
  var distance=toMinimum.x;var normal=vec3f(-1,0,0);
  if(toMaximum.x<distance){distance=toMaximum.x;normal=vec3f(1,0,0);}
  if(toMinimum.y<distance){distance=toMinimum.y;normal=vec3f(0,-1,0);}
  if(toMaximum.y<distance){distance=toMaximum.y;normal=vec3f(0,1,0);}
  if(toMinimum.z<distance){distance=toMinimum.z;normal=vec3f(0,0,-1);}
  if(toMaximum.z<distance){distance=toMaximum.z;normal=vec3f(0,0,1);}
  return vec4f(normal,max(0.0,distance));
}
fn solidVoxelContact(body:ptr<function,RigidBody>,index:u32){
  let rho=max(params.step.y,1e-9);
  if((*body).inverseMassInertia.x/rho<=0.0){return;}
  let origin=params.solidOrigin.xyz;let cell=max(params.solidCell.xyz,vec3f(1e-7));
  let broadRadius=max(rigidContactRadius(*body,index),1e-7);
  let bodyMinimum=(*body).positionShape.xyz-vec3f(broadRadius);
  let bodyMaximum=(*body).positionShape.xyz+vec3f(broadRadius);
  let solidOriginFine=rigidSolidOriginFine();
  let pageCapacity=solidWorldOccupancy[RIGID_SOC_BASE+6u];
  var bestPenetration=0.0;var bestNormal=vec3f(0,1,0);var bestRadius=0.0;
  // SOC1 contains only occupied pages. Walk its compact directory, reject
  // pages outside the body's broad phase, then visit non-zero exact fractions. This
  // stays complete for bodies of any size without scanning a cubic empty host
  // domain or imposing a collision-size cutoff.
  for(var slot=0u;slot<RIGID_SOC_DIRECTORY_CAPACITY;slot+=1u){
    let entry=RIGID_SOC_BASE+RIGID_SOC_DIRECTORY_BASE+slot*RIGID_SOC_ENTRY_WORDS;
    if(solidWorldOccupancy[entry]!=2u){continue;}
    let page=solidWorldOccupancy[entry+5u];if(page>=pageCapacity){continue;}
    let pageQ=vec3i(bitcast<i32>(solidWorldOccupancy[entry+2u]),
      bitcast<i32>(solidWorldOccupancy[entry+3u]),
      bitcast<i32>(solidWorldOccupancy[entry+4u]));
    let pageFine=solidOriginFine+pageQ*8;
    let pageMinimum=origin+vec3f(pageFine)*cell;let pageMaximum=pageMinimum+8.0*cell;
    if(any(bodyMaximum<pageMinimum)||any(bodyMinimum>pageMaximum)){continue;}
    let payload=RIGID_SOC_BASE+RIGID_SOC_PAGE_BASE+page*RIGID_SOC_PAGE_WORDS;
    for(var voxel=0u;voxel<512u;voxel+=1u){
        let fractionWord=voxel>>2u;if(fractionWord>=RIGID_SOC_FRACTION_WORDS){continue;}
        let word=solidWorldOccupancy[payload+fractionWord];
        let fraction=(word>>(8u*(voxel&3u)))&255u;
        if(fraction==0u){continue;}
        let q=pageFine+vec3i(i32(voxel&7u),i32((voxel>>3u)&7u),i32(voxel>>6u));
        let minimum=origin+vec3f(q)*cell;let maximum=minimum+cell;
        let closest=clamp((*body).positionShape.xyz,minimum,maximum);
        let delta=(*body).positionShape.xyz-closest;let separation=length(delta);
        if(separation>broadRadius){continue;}
        var normal=vec3f(0,1,0);var penetration=0.0;var radius=0.0;
        if(fraction<255u){
          let sx=f32(clamp(rigidSolidSdfQ8(q+vec3i(1,0,0)),-512,512)
            -clamp(rigidSolidSdfQ8(q-vec3i(1,0,0)),-512,512))/cell.x;
          let sy=f32(clamp(rigidSolidSdfQ8(q+vec3i(0,1,0)),-512,512)
            -clamp(rigidSolidSdfQ8(q-vec3i(0,1,0)),-512,512))/cell.y;
          let sz=f32(clamp(rigidSolidSdfQ8(q+vec3i(0,0,1)),-512,512)
            -clamp(rigidSolidSdfQ8(q-vec3i(0,0,1)),-512,512))/cell.z;
          let centre=0.5*(minimum+maximum);
          normal=safeNormalize(vec3f(sx,sy,sz),
            safeNormalize((*body).positionShape.xyz-centre,vec3f(0,1,0)));
          let sdfMetres=f32(clamp(rigidSolidSdfQ8(q),-512,512))/256.0
            *min(cell.x,min(cell.y,cell.z));
          let surface=centre-normal*sdfMetres;radius=contactReach(*body,index,normal);
          penetration=radius-(dot(normal,(*body).positionShape.xyz)-dot(normal,surface));
        }else if(separation>1e-7){
          normal=delta/separation;radius=contactReach(*body,index,normal);
          penetration=radius-separation;
        }else{
          let interior=voxelInteriorContact((*body).positionShape.xyz,minimum,maximum);
          normal=interior.xyz;radius=contactReach(*body,index,normal);
          penetration=radius+interior.w;
        }
        if(penetration>bestPenetration){
          bestPenetration=penetration;bestNormal=normal;bestRadius=radius;
        }
      }
  }
  // Large exact collider boxes remain compact regions instead of expanding
  // their area into voxel pages. Resolve the same support contact analytically.
  for(var region=0u;region<RIGID_SOC_REGION_CAPACITY;region+=1u){
    let at=RIGID_SOC_BASE+RIGID_SOC_REGION_BASE+region*RIGID_SOC_REGION_WORDS;
    if(solidWorldOccupancy[at]!=1u){continue;}
    let minimumFine=vec3i(bitcast<i32>(solidWorldOccupancy[at+1u]),
      bitcast<i32>(solidWorldOccupancy[at+2u]),
      bitcast<i32>(solidWorldOccupancy[at+3u]));
    let maximumFine=vec3i(bitcast<i32>(solidWorldOccupancy[at+4u]),
      bitcast<i32>(solidWorldOccupancy[at+5u]),
      bitcast<i32>(solidWorldOccupancy[at+6u]));
    let minimum=origin+vec3f(minimumFine)*cell;
    let maximum=origin+vec3f(maximumFine)*cell;
    if(any(bodyMaximum<minimum)||any(bodyMinimum>maximum)){continue;}
    let closest=clamp((*body).positionShape.xyz,minimum,maximum);
    let delta=(*body).positionShape.xyz-closest;let separation=length(delta);
    if(separation>broadRadius){continue;}
    var normal=vec3f(0,1,0);var penetration=0.0;var radius=0.0;
    if(separation>1e-7){
      normal=delta/separation;radius=contactReach(*body,index,normal);
      penetration=radius-separation;
    }else{
      let interior=voxelInteriorContact((*body).positionShape.xyz,minimum,maximum);
      normal=interior.xyz;radius=contactReach(*body,index,normal);
      penetration=radius+interior.w;
    }
    if(penetration>bestPenetration){
      bestPenetration=penetration;bestNormal=normal;bestRadius=radius;
    }
  }
  if(bestPenetration>0.0){
    if(rigidIsAssembly(index)){assemblyPlaneContact(body,index,bestNormal,dot(bestNormal,(*body).positionShape.xyz)-(bestRadius-bestPenetration));}
    else{resolveStaticContact(body,bestNormal,bestPenetration,bestRadius);}
  }
}
`;

export const gpuRigidBodyShaderSource = (
  terrainContact: boolean,
  solidWorldContact?: GPURigidSolidWorldCollisionSource,
  proceduralContact?: GPURigidProceduralCollisionSource,
  assemblySolid = rigidAssemblySolidLayout(proceduralContact, terrainContact),
): string => /* wgsl */ `
${svoPrimitiveMotionWGSL}
struct RigidBody {
  positionShape: vec4f,
  dimensions: vec4f,
  orientation: vec4f,
  linearVelocity: vec4f,
  angularVelocity: vec4f,
  inverseMassInertia: vec4f,
  angularMomentumRestitution: vec4f,
  material: vec4f,
}
struct RenderBody { positionRadius: vec4f, halfShape: vec4f, orientation: vec4f, colorSelected: vec4f }
struct Params {
  step: vec4f,
  gravity: vec4f,
  ${solidWorldContact ? "staticContactUnused0: vec4f,\n  staticContactUnused1: vec4f," : "container: vec4f,\n  terrain: vec4f,"}
  coupling: vec4f,
  solidOrigin: vec4f,
  solidCell: vec4f,
}
struct PickParams { originCount: vec4f, direction: vec4f }
struct PickResult { index: u32, hit: u32, distance: f32, pad: f32, position: vec4f, orientation: vec4f }
@group(0) @binding(0) var<storage, read_write> bodies: array<RigidBody, ${GPU_RIGID_BODY_CAPACITY}>;
@group(0) @binding(1) var<storage, read_write> exchange: array<atomic<i32>>;
@group(0) @binding(2) var<storage, read_write> renderBodies: array<RenderBody, ${GPU_RIGID_BODY_CAPACITY}>;
@group(0) @binding(3) var<uniform> params: Params;
${terrainContact ? rigidTerrainBindingWGSL : ""}
@group(0) @binding(5) var<uniform> pickParams: PickParams;
@group(0) @binding(6) var<storage, read_write> pickResult: PickResult;
@group(0) @binding(7) var<storage, read_write> rigidMotion: array<SvoPrimitiveMotionRecord, ${GPU_RIGID_BODY_CAPACITY}>;
@group(0) @binding(8) var<storage, read_write> immersedVolumes: array<f32>;
${solidWorldContact ? rigidSolidWorldBindingWGSL : ""}

${rigidMotorWGSL}
fn qConjugate(q: vec4f) -> vec4f { return vec4f(q.x, -q.yzw); }
fn qMultiply(a: vec4f, b: vec4f) -> vec4f {
  return vec4f(a.x*b.x-dot(a.yzw,b.yzw), a.x*b.yzw+b.x*a.yzw+cross(a.yzw,b.yzw));
}
fn qRotate(q: vec4f, v: vec3f) -> vec3f {
  let uv=cross(q.yzw,v); return v+2.0*(q.x*uv+cross(q.yzw,uv));
}
fn qInverseRotate(q: vec4f, v: vec3f) -> vec3f { return qRotate(qConjugate(q),v); }
fn safeNormalize(v: vec3f, fallback: vec3f) -> vec3f { let l=length(v); return select(fallback,v/l,l>1e-8); }
fn inverseInertia(body: RigidBody, v: vec3f) -> vec3f {
  let rho=max(params.step.y,1e-9); let local=qInverseRotate(body.orientation,v);
  return qRotate(body.orientation,local*body.inverseMassInertia.yzw/rho);
}
${sceneShapeWgsl()}
${sceneShapePresentationWgsl()}
fn rigidShapeTag(body: RigidBody) -> i32 { return i32(round(body.positionShape.w)); }
fn supportRadius(body: RigidBody, directionWorld: vec3f) -> f32 {
  let direction=safeNormalize(directionWorld,vec3f(1,0,0)); let local=qInverseRotate(body.orientation,direction);
  return rigidShapeSupportRadius(rigidShapeTag(body),body.dimensions.xyz,local);
}
fn velocityAt(body: RigidBody, arm: vec3f) -> vec3f { return body.linearVelocity.xyz+cross(body.angularVelocity.xyz,arm); }
fn angularTerm(body: RigidBody, arm: vec3f, direction: vec3f) -> f32 {
  return dot(cross(inverseInertia(body,cross(arm,direction)),arm),direction);
}
fn applyImpulse(body: ptr<function,RigidBody>, impulse: vec3f, arm: vec3f) {
  let rho=max(params.step.y,1e-9); let inverseMass=(*body).inverseMassInertia.x/rho;
  (*body).linearVelocity=vec4f((*body).linearVelocity.xyz+impulse*inverseMass,(*body).linearVelocity.w);
  (*body).angularMomentumRestitution=vec4f((*body).angularMomentumRestitution.xyz+cross(arm,impulse),(*body).angularMomentumRestitution.w);
  (*body).angularVelocity=vec4f(inverseInertia(*body,(*body).angularMomentumRestitution.xyz),(*body).angularVelocity.w);
}
// arm: from the body centre to the contact point.
fn resolveStaticContactArm(body:ptr<function,RigidBody>,normal:vec3f,
  penetration:f32,arm:vec3f){
  let rho=max(params.step.y,1e-9);let inverseMass=(*body).inverseMassInertia.x/rho;
  if(inverseMass<=0.0||penetration<=0.0){return;}
  (*body).positionShape=vec4f((*body).positionShape.xyz
    +normal*(penetration+1e-7),(*body).positionShape.w);
  var relative=velocityAt(*body,arm);
  let normalSpeed=dot(relative,normal);if(normalSpeed>=0.0){return;}
  let restitution=select(0.0,(*body).angularMomentumRestitution.w,-normalSpeed>0.5);
  let denominator=max(inverseMass+angularTerm(*body,arm,normal),1e-9);
  let normalMagnitude=-(1.0+restitution)*normalSpeed/denominator;
  applyImpulse(body,normal*normalMagnitude,arm);
  relative=velocityAt(*body,arm);let tangentVelocity=relative-normal*dot(relative,normal);
  let tangentSpeed=length(tangentVelocity);if(tangentSpeed<=1e-8){return;}
  let tangent=tangentVelocity/tangentSpeed;
  let tangentDenominator=max(inverseMass+angularTerm(*body,arm,tangent),1e-9);
  let tangentMagnitude=clamp(-tangentSpeed/tangentDenominator,
    -(*body).material.x*normalMagnitude,(*body).material.x*normalMagnitude);
  applyImpulse(body,tangent*tangentMagnitude,arm);
}
fn resolveStaticContact(body:ptr<function,RigidBody>,normal:vec3f,
  penetration:f32,radius:f32){
  resolveStaticContactArm(body,normal,penetration,-normal*radius);
}
${rigidPlaneContactWGSL}
${rigidAssemblyContactWGSL(GPU_RIGID_BODY_CAPACITY)}
${rigidContactTableWGSL(GPU_RIGID_BODY_CAPACITY)}
${proceduralContact ? rigidProceduralContactWGSL(proceduralContact) : ""}
${assemblySolid ? rigidAssemblySolidWGSL(assemblySolid, "rigidBoundary", GPU_RIGID_BODY_CAPACITY) : ""}
fn bodyVolume(body: RigidBody) -> f32 {
  return rigidShapeVolume(rigidShapeTag(body),body.dimensions.xyz);
}
${terrainContact ? rigidTerrainContactWGSL : ""}
${terrainContact && proceduralContact?.sculptCollision ? /* wgsl */ `
fn editedTerrainContact(body:ptr<function,RigidBody>,index:u32){
 let world=(*body).positionShape.xyz;let terrain=terrainPlane(world);
 var normal=terrain.xyz;var distance=dot(normal,world)-terrain.w;
 let cut=collisionSculptSample(world);
 if(cut.distance<1e19&&cut.distance<sculptFieldBand()-1e-7&&-cut.distance>distance){
  let magnitude=length(cut.normal);if(magnitude<1e-12){return;}
  normal=-cut.normal/magnitude;distance=-cut.distance/magnitude;
 }
 if(dot(normal,normal)<0.5){return;}
 staticSurfaceContact(body,index,normal,distance);
}` : ""}
${solidWorldContact ? rigidSolidWorldContactWGSL(solidWorldContact) : ""}
fn solveBodyPair(aIndex: u32,bIndex: u32) {
  if(motors[aIndex].pivotParent.w>.5||motors[bIndex].pivotParent.w>.5){return;}
  // The swept spheres of pinned mechanisms overlap even when their actual
  // surfaces clear. Their axle constraints and end stops govern motion.
  if(motors[aIndex].pivotParent.w < -0.5 && motors[bIndex].pivotParent.w < -0.5){return;}
  var a=rigidLocal[aIndex];var b=rigidLocal[bIndex];let rho=max(params.step.y,1e-9);
  let inverseA=a.inverseMassInertia.x/rho;let inverseB=b.inverseMassInertia.x/rho;let inverseTotal=inverseA+inverseB;
  if(inverseTotal<=0.0){return;}
  let delta=b.positionShape.xyz-a.positionShape.xyz;let distance=length(delta);let normal=select(vec3f(1,0,0),delta/distance,distance>1e-8);
  let radiusA=a.dimensions.w;let radiusB=b.dimensions.w;let penetration=radiusA+radiusB-distance;
  if(penetration<=0.0){return;}
  a.positionShape=vec4f(a.positionShape.xyz-normal*penetration*inverseA/inverseTotal,a.positionShape.w);
  b.positionShape=vec4f(b.positionShape.xyz+normal*penetration*inverseB/inverseTotal,b.positionShape.w);
  let armA=normal*radiusA;let armB=-normal*radiusB;var relative=velocityAt(b,armB)-velocityAt(a,armA);let normalSpeed=dot(relative,normal);
  if(normalSpeed<0.0){
    let restitution=select(0.0,min(a.angularMomentumRestitution.w,b.angularMomentumRestitution.w),-normalSpeed>0.5);
    let denominator=max(inverseTotal+angularTerm(a,armA,normal)+angularTerm(b,armB,normal),1e-9);
    let normalMagnitude=-(1.0+restitution)*normalSpeed/denominator;
    applyImpulse(&a,-normal*normalMagnitude,armA);applyImpulse(&b,normal*normalMagnitude,armB);
    relative=velocityAt(b,armB)-velocityAt(a,armA);let tangentVelocity=relative-normal*dot(relative,normal);let tangentSpeed=length(tangentVelocity);
    if(tangentSpeed>1e-8){let tangent=tangentVelocity/tangentSpeed;let friction=sqrt(max(0.0,a.material.x*b.material.x));let tangentDenominator=max(inverseTotal+angularTerm(a,armA,tangent)+angularTerm(b,armB,tangent),1e-9);let magnitude=clamp(-tangentSpeed/tangentDenominator,-friction*normalMagnitude,friction*normalMagnitude);applyImpulse(&a,-tangent*magnitude,armA);applyImpulse(&b,tangent*magnitude,armB);}
  }
  rigidLocal[aIndex]=a;rigidLocal[bIndex]=b;
}
fn publish(index: u32) {
  let body=bodies[index];let physicalShape=rigidShapeTag(body);let shape=select(physicalShape,-physicalShape-1,physicalShape<0);
  let skin=motors[index].renderHalfShape;
  let half=select(rigidShapeRenderHalf(shape,body.dimensions.xyz),skin.xyz,skin.w>0.0);
  let color=select(select(rigidShapePalette(shape),skin.xyz,motors[index].timing.w>0.5),vec3f(.044,.048,.054),motors[index].timing.z>0.5);
  renderBodies[index]=RenderBody(vec4f(body.positionShape.xyz,select(body.dimensions.w,length(half),skin.w>0.0)),vec4f(half,select(select(select(f32(shape),${ROUNDED_PLATE_RENDER_TAG}.0,shape==5),${SAMPLED_VOLUME_RENDER_TAG}.0,shape==6),skin.w,skin.w>0.0)),body.orientation,vec4f(color,body.material.w));
}
fn motionQuaternionXyzw(qWxyz:vec4f)->vec4f{return vec4f(qWxyz.yzw,qWxyz.x);}
fn motionTransformMatches(record:SvoPrimitiveMotionRecord,body:RigidBody)->bool{
  let positionMatches=distance(record.currentPositionDt.xyz,body.positionShape.xyz)<=1e-6;
  let oldQ=svoPrimitiveMotionQuaternionNormalize(record.currentOrientation);let bodyQ=svoPrimitiveMotionQuaternionNormalize(motionQuaternionXyzw(body.orientation));
  return positionMatches&&abs(dot(oldQ,bodyQ))>=1.0-1e-6;
}
fn motionMaterialId(shape:i32)->u32{
  ${SCENE_SHAPES_BY_CODE.map((kind) => `if(shape==${kind.code}){return ${VOXEL_MATERIAL_IDS[kind.name]}u;}`).join("")}
  return ${VOXEL_MATERIAL_IDS.sphere}u;
}
fn publishMotion(index:u32,previousBody:RigidBody,currentBody:RigidBody,dt:f32){
  let old=rigidMotion[index];let generation=bitcast<u32>(currentBody.material.y);let previousGeneration=old.publication.x;
  let currentQ=svoPrimitiveMotionQuaternionNormalize(motionQuaternionXyzw(currentBody.orientation));var previousQ=svoPrimitiveMotionQuaternionNormalize(motionQuaternionXyzw(previousBody.orientation));var flags=0u;
  if(dot(previousQ,currentQ)<0.0){previousQ=-previousQ;flags|=SVO_PRIMITIVE_MOTION_SHORTEST_FLIP;}
  let deltaPosition=currentBody.positionShape.xyz-previousBody.positionShape.xyz;let rotationDot=clamp(abs(dot(previousQ,currentQ)),0.0,1.0);let angularDisplacement=2.0*acos(rotationDot);let skinRadius=select(0.0,length(motors[index].renderHalfShape.xyz),motors[index].renderHalfShape.w>0.0);let radius=max(max(currentBody.dimensions.w,skinRadius),1e-6);let maximumDisplacement=length(deltaPosition)+2.0*radius*sin(.5*angularDisplacement);let motionLimit=min(.5,2.0*max(params.coupling.w,1e-6));
  let generationContinuous=generation!=0u&&generation==previousGeneration;let revisionContinuous=generationContinuous&&motionTransformMatches(old,previousBody);let teleport=maximumDisplacement>motionLimit;let valid=dt>1e-8&&generationContinuous&&revisionContinuous&&!teleport;
  if(valid){flags|=SVO_PRIMITIVE_MOTION_VALID;}if(length(deltaPosition)<=1e-8&&angularDisplacement<=1e-8){flags|=SVO_PRIMITIVE_MOTION_STATIC;}if(revisionContinuous){flags|=SVO_PRIMITIVE_MOTION_REVISION_CONTINUOUS;}if(generationContinuous){flags|=SVO_PRIMITIVE_MOTION_GENERATION_CONTINUOUS;}if(teleport){flags|=SVO_PRIMITIVE_MOTION_TELEPORT;}
  let previousRevision=old.identityRevision.z;let currentRevision=previousRevision+1u;let linearVelocity=select(vec3f(0.0),currentBody.linearVelocity.xyz,valid);let angularVelocity=select(vec3f(0.0),currentBody.angularVelocity.xyz,valid);let shape=i32(round(currentBody.positionShape.w));
  rigidMotion[index]=SvoPrimitiveMotionRecord(vec4f(currentBody.positionShape.xyz,dt),vec4f(previousBody.positionShape.xyz,radius),currentQ,previousQ,vec4f(linearVelocity,maximumDisplacement),vec4f(angularVelocity,angularDisplacement),vec4u(index,(index<<16u)|motionMaterialId(shape),currentRevision,previousRevision),vec4u(generation,previousGeneration,flags,bitcast<u32>(motionLimit)));
}
@compute @workgroup_size(1)
fn pickRigidBody(@builtin(global_invocation_id) id: vec3u) {
  if(any(id!=vec3u(0))){return;}
  let count=u32(round(pickParams.originCount.w));
  let origin=pickParams.originCount.xyz;
  let direction=safeNormalize(pickParams.direction.xyz,vec3f(0,0,-1));
  var bestIndex=0xffffffffu;
  var bestDistance=1e30;
  for(var index=0u;index<${GPU_RIGID_BODY_CAPACITY}u;index++){
    if(index>=count){break;}
    let body=bodies[index];
    if(body.material.w<0.0){continue;}
    let relative=origin-body.positionShape.xyz;
    let projected=dot(relative,direction);
    let discriminant=projected*projected-(dot(relative,relative)-body.dimensions.w*body.dimensions.w);
    if(discriminant<0.0){continue;}
    let root=sqrt(discriminant);
    let nearDistance=-projected-root;
    let farDistance=-projected+root;
    let distance=select(farDistance,nearDistance,nearDistance>0.0);
    if(distance>0.0&&distance<bestDistance){bestDistance=distance;bestIndex=index;}
  }
  if(bestIndex==0xffffffffu){pickResult=PickResult(bestIndex,0u,0.0,0.0,vec4f(0),vec4f(1,0,0,0));return;}
  let body=bodies[bestIndex];
  pickResult=PickResult(bestIndex,1u,bestDistance,0.0,vec4f(body.positionShape.xyz,1),body.orientation);
}
// The fluid's exchange for one body with its fixtures' gathered onto it:
// pressure impulses are measured about each paddle's own centre, so their
// torque is translated to the assembly centre. Reads only (rigidGatherCommit
// is the write), so every thread of rigidTables sees the same sums.
struct RigidExchange { linear:vec3i, angular:vec3i, coupled:bool }
fn rigidExchangeOf(index:u32,count:u32)->RigidExchange{
  let base=index*12u;
  var linear=vec3i(atomicLoad(&exchange[base]),atomicLoad(&exchange[base+1u]),atomicLoad(&exchange[base+2u]));
  var angular=vec3i(atomicLoad(&exchange[base+3u]),atomicLoad(&exchange[base+4u]),atomicLoad(&exchange[base+5u]));
  var coupled=atomicLoad(&exchange[base+10u])!=0;
  for(var i=0u;i<count;i++){
    let pivot=motors[i].pivotParent;if(pivot.w<.5||u32(pivot.w)-1u!=index){continue;}let a=i*12u;
    let own=vec3i(atomicLoad(&exchange[a]),atomicLoad(&exchange[a+1u]),atomicLoad(&exchange[a+2u]));
    let moment=cross(bodies[i].positionShape.xyz-bodies[index].positionShape.xyz,vec3f(own)*1e-6);
    linear+=own;
    angular+=vec3i(atomicLoad(&exchange[a+3u]),atomicLoad(&exchange[a+4u]),atomicLoad(&exchange[a+5u]))+vec3i(round(moment*1e6));
    if(atomicLoad(&exchange[a+10u])!=0){coupled=true;}
  }
  return RigidExchange(linear,angular,coupled);
}
// The same gather written into the parent's exchange lanes, once a step, by
// the one thread that owns the parent.
fn rigidGatherCommit(index:u32,count:u32){
  let gathered=rigidExchangeOf(index,count);let base=index*12u;
  for(var axis=0u;axis<3u;axis++){atomicStore(&exchange[base+axis],gathered.linear[axis]);atomicStore(&exchange[base+3u+axis],gathered.angular[axis]);}
  if(gathered.coupled){atomicStore(&exchange[base+10u],1);}
}
fn rigidDisplaced(index:u32,body:RigidBody)->f32{
  let wet=f32(atomicLoad(&exchange[index*12u+6u]))/65536.0/max(params.step.w,1.0);
  return min(max(0.0,wet*params.coupling.x),bodyVolume(body));
}
fn rigidIsDynamic(body:RigidBody)->bool{return body.material.z>0.5&&body.material.z<1.5;}
// The body with this step's gravity, buoyancy, drag and exchanged impulses on
// its velocities, before any contact. Pure.
fn rigidKicked(index:u32,count:u32)->RigidBody{
  var body=bodies[index];
  if(!rigidIsDynamic(body)){return body;}
  let dt=params.step.x;let rho=max(params.step.y,1e-9);let snapshots=max(params.step.w,1.0);let base=index*12u;
  let displaced=rigidDisplaced(index,body);let gathered=rigidExchangeOf(index,count);
  let impulse=vec3f(gathered.linear)*1e-6;
  let angularImpulse=vec3f(gathered.angular)*1e-6;
  let weighted=vec3f(f32(atomicLoad(&exchange[base+7u])),f32(atomicLoad(&exchange[base+8u])),f32(atomicLoad(&exchange[base+9u])))*1e-4/snapshots;
  let velocityWeight=f32(atomicLoad(&exchange[base+11u]))/65536.0/snapshots;
  let pressureCoupled=gathered.coupled;
  let meanVelocity=select(vec3f(0),weighted/velocityWeight,velocityWeight>1e-8);
  let scaledInverseMass=body.inverseMassInertia.x;
  let mass=select(1e30,rho/scaledInverseMass,scaledInverseMass>0.0);
  let immersed=clamp(displaced/max(bodyVolume(body),1e-9),0.0,1.0);
  let relative=body.linearVelocity.xyz-meanVelocity;
  let speed=length(relative);
  // Pressure traction already includes buoyancy and acceleration of the
  // displaced water. Extra drag/added mass would change body momentum
  // without applying the matching impulse to the fluid.
  let drag=-.5*rho*select(params.coupling.y,0.0,pressureCoupled)*3.141592653589793*body.dimensions.w*body.dimensions.w*immersed*speed*relative;
  let buoyancy=select(-rho*displaced*params.gravity.xyz,vec3f(0),pressureCoupled);
  let added=select(params.coupling.z*rho*displaced,0.0,pressureCoupled);
  // A counterbalanced Z bearing supports the dry weight. Fluid force has
  // both its moment about the body centre and the lever arm to the axle.
  let bearing=motors[index];
  if(bearing.pivotParent.w < -0.5){
    let pivot=bearing.pivotParent.xyz;let arm=body.positionShape.xyz-pivot;
    let spring=bearing.axisSpeed;let rest=bearing.offsetPhase.w;
    let raw=2.0*atan2(body.orientation.w,body.orientation.x)-rest;
    let theta=atan2(sin(raw),cos(raw));
    let inertia=rho/max(body.inverseMassInertia.w,1e-9)+mass*dot(arm.xy,arm.xy);
    let moment=angularImpulse.z+cross(arm,impulse+(drag+buoyancy)*dt).z;
    let omega=(inertia*body.angularVelocity.z+moment-spring.x*(theta-bearing.orientation.x)*dt)/(inertia+spring.y*dt);
    let next=clamp(theta+dt*omega,spring.z,spring.w);
    let q=vec4f(cos(.5*next),0,0,sin(.5*next));
    let constrainedPosition=pivot+qRotate(q,bearing.offsetPhase.xyz);
    // rigidIntegrated uses a normalised Euler quaternion step.
    let rate=2.0*tan(.5*(next-theta))/dt;
    body.linearVelocity=vec4f((constrainedPosition-body.positionShape.xyz)/dt,body.linearVelocity.w);
    body.angularVelocity=vec4f(0,0,rate,body.angularVelocity.w);
    body.angularMomentumRestitution=vec4f(0,0,rate*rho/max(body.inverseMassInertia.w,1e-9),body.angularMomentumRestitution.w);
    return body;
  }
  let acceleration=(mass*params.gravity.xyz+impulse/max(dt,1e-8)+drag+buoyancy)/max(mass+added,1e-8);
  body.linearVelocity=vec4f(body.linearVelocity.xyz+acceleration*dt,body.linearVelocity.w);
  body.angularMomentumRestitution=vec4f(body.angularMomentumRestitution.xyz+angularImpulse,body.angularMomentumRestitution.w);
  body.angularVelocity=vec4f(inverseInertia(body,body.angularMomentumRestitution.xyz),body.angularVelocity.w);
  return body;
}
fn rigidIntegrated(kicked:RigidBody)->RigidBody{
  var body=kicked;if(!rigidIsDynamic(body)){return body;}let dt=params.step.x;
  body.positionShape=vec4f(body.positionShape.xyz+body.linearVelocity.xyz*dt,body.positionShape.w);
  let derivative=qMultiply(vec4f(0,body.angularVelocity.xyz),body.orientation);
  body.orientation=normalize(body.orientation+.5*dt*derivative);
  return body;
}
// Launch 1 of a step, wide: one thread a body kicks it and predicts its
// integrated pose; one thread a (body, piece, world axis) tabulates a support;
// one thread a (phase, assembly, other body, piece, piece, axis) tabulates a
// separating-axis candidate of a linked pair. Reads the bodies and the
// exchange, writes only its own rows of rigidTable (rigid-assembly-contact.ts).
@compute @workgroup_size(${RIGID_TABLE_WORKGROUP})
fn rigidTables(@builtin(global_invocation_id) id: vec3u) {
  let count=u32(round(params.step.z));var t=id.x;
  if(t<${GPU_RIGID_BODY_CAPACITY}u){
    if(t>=count){return;}
    let kicked=rigidKicked(t,count);let integrated=rigidIntegrated(kicked);let at=RT_BODY+10u*t;
    rigidTable[at]=kicked.positionShape;rigidTable[at+1u]=kicked.dimensions;rigidTable[at+2u]=kicked.orientation;rigidTable[at+3u]=kicked.linearVelocity;
    rigidTable[at+4u]=kicked.angularVelocity;rigidTable[at+5u]=kicked.inverseMassInertia;rigidTable[at+6u]=kicked.angularMomentumRestitution;rigidTable[at+7u]=kicked.material;
    rigidTable[at+8u]=integrated.positionShape;rigidTable[at+9u]=integrated.orientation;
    // Static bodies retain the analytic authored-waterline volume uploaded by
    // syncBodies. Free, held and motor-attached poses need a recurring immersed update.
    // A held body is on the moving side of that line and not the integrating
    // one: a cup carried into the tank has to keep displacing water even while
    // the hand holding it refuses gravity.
    if(kicked.material.z>0.5||motors[t].pivotParent.w>.5){if(t<arrayLength(&immersedVolumes)){immersedVolumes[t]=rigidDisplaced(t,kicked);}}
    return;
  }
  t-=${GPU_RIGID_BODY_CAPACITY}u;
  if(t<${GPU_RIGID_BODY_CAPACITY}u*RT_PIECES*6u){
    let code=t%6u;let slot=(t/6u)%RT_PIECES;let index=t/(6u*RT_PIECES);
    if(index>=count||rigidAssemblySlot(index)<0||slot>=rigidSlotCount(index)){return;}
    rigidTableFillSupport(rigidIntegrated(rigidKicked(index,count)),index,slot,code);
    return;
  }
  t-=${GPU_RIGID_BODY_CAPACITY}u*RT_PIECES*6u;
  let k=t%18u;t/=18u;let sy=t%RT_PIECES;t/=RT_PIECES;let sx=t%RT_PIECES;t/=RT_PIECES;let y=t%${GPU_RIGID_BODY_CAPACITY}u;t/=${GPU_RIGID_BODY_CAPACITY}u;let phase=t%2u;let slot=t/2u;
  if(y>=count||f32(slot)>=rigidTable[0].x){return;}
  let x=u32(rigidTable[1u+slot].x);
  if(x==y||x>=count||motors[y].pivotParent.w>.5||sx>=rigidSlotCount(x)||sy>=rigidSlotCount(y)){return;}
  // A pair of assemblies is tabulated once, in the rows of the lower index.
  if(rigidAssemblySlot(y)>=0&&y<x){return;}
  var bx=rigidKicked(x,count);var by=rigidKicked(y,count);
  if(bx.inverseMassInertia.x+by.inverseMassInertia.x<=0.0){return;}
  rigidAssemblyBuild(count);
  // Twice integrate's margin: every pair it solves has its rows written.
  if(!rigidLinked(bx,x,by,y,2.0*RIGID_PAIR_MARGIN)){return;}
  if(phase==1u){bx=rigidIntegrated(bx);by=rigidIntegrated(by);}
  rigidTableFillPair(bx,x,sx,by,y,sy,phase,k);
}
// Launch 2 of a step, one thread a body. Bodies that can touch this step
// (rigidLinked) are solved together, and nothing else couples two bodies: the
// free bodies with mass fall into islands, and each island is solved, in the
// order one thread would have solved the whole roster, by the thread of its
// lowest index. That thread owns its island's bodies and their fixtures: it
// alone writes and publishes them. A free body without mass (static, held,
// prescribed) is read by every island near it and written by its own thread.
@compute @workgroup_size(1)
fn integrate(@builtin(global_invocation_id) id: vec3u) {
  let thread=id.x;let count=u32(round(params.step.z));let dt=params.step.x;
  if(thread>=${GPU_RIGID_BODY_CAPACITY}u){return;}
  if(thread>=count){renderBodies[thread]=RenderBody(vec4f(0),vec4f(0),vec4f(1,0,0,0),vec4f(0));rigidMotion[thread]=SvoPrimitiveMotionRecord();return;}
  if(motors[thread].pivotParent.w>.5){return;}
  rigidLocal[thread]=rigidTableBody(thread);
  var group=1u<<thread;var movable=0u;var links:array<u32,${GPU_RIGID_BODY_CAPACITY}>;
  if(rigidLocal[thread].inverseMassInertia.x>0.0){
    rigidAssemblyBuild(count);var free=0u;
    for(var i=0u;i<${GPU_RIGID_BODY_CAPACITY}u;i++){if(i>=count){break;}if(motors[i].pivotParent.w>.5){continue;}
      free|=1u<<i;rigidLocal[i]=rigidTableBody(i);if(rigidLocal[i].inverseMassInertia.x>0.0){movable|=1u<<i;}}
    for(var a=0u;a<${GPU_RIGID_BODY_CAPACITY}u;a++){if(a>=count){break;}if(((free>>a)&1u)==0u){continue;}
      for(var b=a+1u;b<${GPU_RIGID_BODY_CAPACITY}u;b++){if(b>=count){break;}if(((free>>b)&1u)==0u||(((movable>>a)|(movable>>b))&1u)==0u){continue;}
        if(rigidLinked(rigidLocal[a],a,rigidLocal[b],b,RIGID_PAIR_MARGIN)){links[a]|=1u<<b;links[b]|=1u<<a;}}}
    for(var round=0u;round<${GPU_RIGID_BODY_CAPACITY}u;round++){var next=group;
      for(var j=0u;j<${GPU_RIGID_BODY_CAPACITY}u;j++){if((((group&movable)>>j)&1u)==1u){next|=links[j];}}
      if(next==group){break;}group=next;}
    if(firstTrailingBit(group&movable)!=thread){return;}
    // Travel bound, on the kicked velocities: a pair that holds a motor
    // assembly closes at most its gap this step (rigid-assembly-contact.ts).
    for(var a=0u;a<${GPU_RIGID_BODY_CAPACITY}u;a++){if(a>=count){break;}if(((group>>a)&1u)==0u){continue;}
      for(var b=a+1u;b<${GPU_RIGID_BODY_CAPACITY}u;b++){if(b>=count){break;}if((((group&links[a])>>b)&1u)==0u){continue;}
        if(rigidPairUsesAssembly(a,b)){solveAssemblyPair(a,b,true,dt);}}}
  }
  // Integration. A body the speculative pass left alone takes the pose
  // rigidTables predicted for it, bit for bit: the tables are keyed by it.
  for(var index=0u;index<${GPU_RIGID_BODY_CAPACITY}u;index++){if(index>=count){break;}if(((group>>index)&1u)==0u){continue;}
    var body=rigidLocal[index];if(!rigidIsDynamic(body)){continue;}let at=RT_BODY+10u*index;
    if(all(body.linearVelocity==rigidTable[at+3u])&&all(body.angularVelocity==rigidTable[at+4u])){
      body.positionShape=vec4f(rigidTable[at+8u].xyz,body.positionShape.w);body.orientation=rigidTable[at+9u];
    }else{body=rigidIntegrated(body);}
    rigidLocal[index]=body;
  }
  if(movable!=0u){
  for(var iteration=0u;iteration<${RIGID_CONTACT_ITERATIONS}u;iteration++){for(var index=0u;index<${GPU_RIGID_BODY_CAPACITY}u;index++){if(index>=count){break;}if((((group&movable)>>index)&1u)==0u){continue;}var body=rigidLocal[index];${solidWorldContact ? "solidVoxelContact(&body,index);" : `if(params.terrain.y>=0.0){${assemblySolid ? "if(rigidIsAssembly(index)){assemblyVoxelContact(&body,index);}else{" : "{"}staticPlaneContact(&body,index,vec3f(1,0,0),-.5*params.container.x);staticPlaneContact(&body,index,vec3f(-1,0,0),-.5*params.container.x);staticPlaneContact(&body,index,vec3f(0,0,1),-.5*params.container.z);staticPlaneContact(&body,index,vec3f(0,0,-1),-.5*params.container.z);staticPlaneContact(&body,index,vec3f(0,1,0),0);if(params.terrain.y>.5){staticPlaneContact(&body,index,vec3f(0,-1,0),-params.container.y);}}}`}${terrainContact ? (proceduralContact?.sculptCollision ? "editedTerrainContact(&body,index);" : "let terrain=terrainPlane(body.positionShape.xyz);staticPlaneContact(&body,index,terrain.xyz,terrain.w);") : ""}${proceduralContact ? "proceduralContact(&body,index);" : ""}rigidLocal[index]=body;}
    for(var a=0u;a<${GPU_RIGID_BODY_CAPACITY}u;a++){if(a>=count){break;}if(((group>>a)&1u)==0u){continue;}
      for(var b=a+1u;b<${GPU_RIGID_BODY_CAPACITY}u;b++){if(b>=count){break;}if((((group&links[a])>>b)&1u)==0u){continue;}
        if(rigidPairUsesAssembly(a,b)){solveAssemblyPair(a,b,false,dt);}else{solveBodyPair(a,b);}}}}
  }
  // Contacts move only the movable: a neighbour without mass (a held body is
  // the host's to place) is not written here, whatever a pair did to its copy.
  let owned=select(1u<<thread,group&movable,movable!=0u);
  for(var index=0u;index<${GPU_RIGID_BODY_CAPACITY}u;index++){if(index>=count){break;}if(((owned>>index)&1u)==0u){continue;}
    // The pin removes translation and tilt after the contact iterations too.
    // A broad-phase sphere touching a neighbour cannot displace a fixed axle.
    let bearing=motors[index];
    if(bearing.pivotParent.w < -0.5 && rigidIsDynamic(rigidLocal[index])){
      var b=rigidLocal[index];let prev=bodies[index];
      let rest=bearing.offsetPhase.w;
      let raw=2.0*atan2(b.orientation.w,b.orientation.x)-rest;
      let theta=clamp(atan2(sin(raw),cos(raw)),bearing.axisSpeed.z,bearing.axisSpeed.w);
      let rot=vec4f(cos(theta*.5),0,0,sin(theta*.5));
      b.positionShape=vec4f(bearing.pivotParent.xyz+qRotate(rot,bearing.offsetPhase.xyz),b.positionShape.w);
      b.orientation=vec4f(cos(.5*(theta+rest)),0,0,sin(.5*(theta+rest)));
      b.linearVelocity=vec4f((b.positionShape.xyz-prev.positionShape.xyz)/dt,b.linearVelocity.w);
      let oldAngle=2.0*atan2(prev.orientation.w,prev.orientation.x);
      let delta=theta+rest-oldAngle;let rate=atan2(sin(delta),cos(delta))/dt;
      b.angularVelocity=vec4f(0,0,rate,b.angularVelocity.w);
      b.angularMomentumRestitution=vec4f(0,0,rate*params.step.y/max(b.inverseMassInertia.w,1e-9),b.angularMomentumRestitution.w);
      rigidLocal[index]=b;
    }
    rigidGatherCommit(index,count);
    let previous=bodies[index];bodies[index]=rigidLocal[index];
    publish(index);publishMotion(index,previous,rigidLocal[index],dt);
    for(var fixture=0u;fixture<${GPU_RIGID_BODY_CAPACITY}u;fixture++){if(fixture>=count){break;}
      let pivot=motors[fixture].pivotParent;if(pivot.w<.5||u32(pivot.w)-1u!=index){continue;}
      let before=bodies[fixture];bodies[fixture]=rigidTableBody(fixture);
      attachMotor(fixture,params.gravity.w,dt);
      publish(fixture);publishMotion(fixture,before,bodies[fixture],dt);
    }
  }
}
`;

/** Heightfield-contact variant retained by solvers that have not cut over to SolidWorld. */
export const gpuRigidBodyShader = gpuRigidBodyShaderSource(true);



/** Resident rigid state, integrated and contacted on the GPU in one pass a
 * step. Motor assemblies (a hull and its wheel fixtures) contact through
 * their compound support (rigid-assembly-contact.ts); nothing is read back. */
export class WebGPURigidBodySystem {
  readonly stateBuffer: GPUBuffer;
  readonly renderBuffer: GPUBuffer;
  /** GPU-authored 128-byte records used by surface motion and swept preactivation. */
  readonly motionBuffer: GPUBuffer;
  /** Persistent displaced volume; survives exchange clears and drives the
   * fine-volume target as bodies enter or leave the liquid. */
  readonly immersedVolumeBuffer: GPUBuffer;
  private readonly stateScratch: GPUBuffer;
  private readonly renderScratch: GPUBuffer;
  private readonly motionScratch: GPUBuffer;
  private readonly motorBuffer: GPUBuffer;
  /** The motor and bearing records (rigidMotorRecords), for a fluid solve that holds a bearing's constraint. */
  get motors(): GPUBuffer { return this.motorBuffer; }
  /** The contact tables (`rigidContactTableLayout`): the host's header, then what `rigidTables` fills each step. */
  private readonly tableBuffer: GPUBuffer;
  private tablesPipeline!: GPUComputePipeline;
  private tablesBindGroup!: GPUBindGroup;
  /** Motor assemblies in the roster: what sizes the `rigidTables` launch. */
  private assemblyCount = 0;
  private motorTime_s = 0;
  private motorStrengths: number[] = [];
  private motorDrives = new Map<string, RigidMotorDrive>();
  private selectionOwners: number[] = [];
  private readonly paramsBuffer: GPUBuffer;
  private pipeline!: GPUComputePipeline;
  private disposed = false;

  private bindGroup!: GPUBindGroup;
  private pickPipeline!: GPUComputePipeline;
  private pickBindGroup!: GPUBindGroup;
  private shaderModule?: GPUShaderModule;
  private compiledSampledSlots?: number;
  private readonly pipelinesDeferred: boolean;
  private readonly pickParamsBuffer: GPUBuffer;
  private readonly pickResultBuffer: GPUBuffer;
  private bodyIds: string[] = [];
  private structuralSignatures: string[] = [];
  private authoredTransformSignatures: string[] = [];
  private commandSignatures: string[] = [];
  private bodyCount = 0;
  private selectedIndex = -1;
  private hiddenBodies: boolean[] = [];
  private motionGenerations: number[] = [];
  private solidWorldCollisionSource?: GPURigidSolidWorldCollisionSource;
  private proceduralCollisionSource?: GPURigidProceduralCollisionSource;

  setProceduralCollisionSource(source: GPURigidProceduralCollisionSource): void {
    if (this.shaderModule || this.pipeline) throw new Error("Attach the procedural boundary before rigid compilation");
    this.proceduralCollisionSource = source;
  }

  // No `deferPipelineCompilation` parameter: the rigid pipelines are always
  // compiled through `initializationTasks`, because a scene that starts without
  // bodies is a scene that can still be given one, and the first body dropped
  // into a running bodyless scene used to reach `encode` with no pipeline at
  // all. Both callers passed their own defer flag through and it named nothing.
  constructor(private readonly device: GPUDevice, private scene: SceneDescription,
    readonly exchangeBuffer: GPUBuffer, private readonly terrainTexture?: GPUTexture,
    /** The terrain texture's columns (x, z) that span the container, counted from its low corner; the whole texture when omitted. */
    private readonly terrainColumns?: readonly [number, number]) {
    this.pipelinesDeferred = true;
    this.stateBuffer = device.createBuffer({ label: "GPU authoritative rigid-body state", size: GPU_RIGID_STATE_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.renderBuffer = device.createBuffer({ label: "GPU rigid-body render records", size: GPU_RIGID_RENDER_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.motionBuffer = device.createBuffer({ label: "GPU rigid primitive motion sidecar", size: GPU_RIGID_MOTION_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.immersedVolumeBuffer = device.createBuffer({ label: "GPU rigid immersed volumes",
      size: GPU_RIGID_IMMERSED_VOLUME_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.stateScratch = device.createBuffer({ label: "GPU rigid-body roster scratch", size: GPU_RIGID_STATE_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.renderScratch = device.createBuffer({ label: "GPU rigid render roster scratch", size: GPU_RIGID_RENDER_BYTES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.motionScratch = device.createBuffer({ label: "GPU rigid motion roster scratch", size: GPU_RIGID_MOTION_BYTES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.motorBuffer = device.createBuffer({label:"Rigid motor attachments and skins",size:GPU_RIGID_BODY_CAPACITY*RIGID_MOTOR_FLOATS*4,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
    this.tableBuffer = device.createBuffer({ label: "GPU rigid-body contact tables", size: 16 * rigidContactTableLayout(GPU_RIGID_BODY_CAPACITY).rows, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(this.tableBuffer, 0, rigidContactTableHeader(new Float32Array(0), 0, GPU_RIGID_BODY_CAPACITY));
    this.paramsBuffer = device.createBuffer({ label: "GPU rigid-body step parameters", size: 112, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.pickParamsBuffer = device.createBuffer({ label: "GPU rigid-body pick ray", size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.pickResultBuffer = device.createBuffer({ label: "GPU rigid-body pick result", size: GPU_RIGID_PICK_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  }

  /** Adopt authored scene scalars and roster metadata without replacing GPU state. */
  setScene(scene: SceneDescription): void { this.scene = scene; }

  private descriptor(entryPoint: "integrate" | "rigidTables" | "pickRigidBody"): GPUComputePipelineDescriptor {
    if (!this.terrainTexture && !this.solidWorldCollisionSource) {
      throw new Error("Rigid-body static contact requires terrain or SolidWorld occupancy");
    }
    // The sampled-volume arms are emitted for the geometries registered now; a later one is refused at upload.
    this.compiledSampledSlots ??= sampledBodySlots().length;
    this.shaderModule ??= this.device.createShaderModule({
      label: "GPU resident rigid-body solver",
      code: gpuRigidBodyShaderSource(this.terrainTexture !== undefined,
        this.solidWorldCollisionSource, this.proceduralCollisionSource),
    });
    return { label: `GPU rigid-body ${entryPoint}`,
      layout: "auto", compute: { module: this.shaderModule, entryPoint } };
  }

  private integrationBindings(
    pipeline: GPUComputePipeline,
    source = this.solidWorldCollisionSource,
  ): GPUBindGroup {
    const entries: GPUBindGroupEntry[] = [
      { binding: 0, resource: { buffer: this.stateBuffer } },
      { binding: 1, resource: { buffer: this.exchangeBuffer } },
      { binding: 2, resource: { buffer: this.renderBuffer } },
      { binding: 3, resource: { buffer: this.paramsBuffer } },
      { binding: 7, resource: { buffer: this.motionBuffer } },
      { binding: 11, resource: { buffer: this.motorBuffer } },
      { binding: 12, resource: { buffer: this.tableBuffer } },
    ];
    if (this.terrainTexture) entries.push({ binding: 4,
      resource: this.terrainTexture.createView() });
    if (source) entries.push({ binding: 9, resource: { buffer: source.buffer } });
    if (this.proceduralCollisionSource) entries.push({ binding: 10, resource: { buffer: this.proceduralCollisionSource.buffer } });
    return this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
  }

  private createIntegrationBindings(): void {
    this.bindGroup = this.integrationBindings(this.pipeline);
    // rigidTables reads the bodies, the exchange and the motors, and writes the tables and the immersed volumes.
    this.tablesBindGroup = this.device.createBindGroup({ layout: this.tablesPipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: this.stateBuffer } },
      { binding: 1, resource: { buffer: this.exchangeBuffer } },
      { binding: 3, resource: { buffer: this.paramsBuffer } },
      { binding: 8, resource: { buffer: this.immersedVolumeBuffer } },
      { binding: 11, resource: { buffer: this.motorBuffer } },
      { binding: 12, resource: { buffer: this.tableBuffer } },
    ] });
  }

  /**
   * Attach the adaptive solver's resident SolidWorld cache before compilation.
   * The source remains GPU-resident and is updated in place by voxel edits.
   */
  setSolidWorldCollisionSource(source: GPURigidSolidWorldCollisionSource): void {
    if (this.shaderModule || this.pipeline) {
      throw new Error("SolidWorld collision source must be attached before rigid compilation");
    }
    if (![source.baseWords, source.directoryCapacity, source.directoryBaseWords,
      source.regionCapacity, source.regionBaseWords, source.regionWords,
      source.entryWords, source.pageBaseWords, source.pageWords, source.fractionPageWords]
      .every((value) => Number.isSafeInteger(value) && value >= 0)
      || source.directoryCapacity < 1
      || source.entryWords < 6
      || source.regionWords < 8
      || source.pageWords < source.fractionPageWords
      || (source.directoryCapacity & (source.directoryCapacity - 1)) !== 0
      || !source.origin_m.every(Number.isFinite)
      || !source.cellSize_m.every((value) => Number.isFinite(value) && value > 0)) {
      throw new RangeError("SolidWorld collision source is invalid");
    }
    this.solidWorldCollisionSource = source;
  }

  /** Prepare a replacement resident's contact pipeline and bindings without
   * changing the source used by the currently accepted simulation. */
  async prepareSolidWorldCollisionSource(source: GPURigidSolidWorldCollisionSource): Promise<{
    commit(): void;
  }> {
    if (!this.pipeline || !this.solidWorldCollisionSource) {
      throw new Error("SolidWorld collision replacement requires a compiled source");
    }
    // Reuse the shader when only the resident buffer changes. Origins and cell
    // sizes are uniforms; the remaining values are compiled WGSL constants.
    const layoutValues = (value: GPURigidSolidWorldCollisionSource) => [
      value.baseWords, value.directoryCapacity, value.directoryBaseWords,
      value.regionCapacity, value.regionBaseWords, value.regionWords,
      value.entryWords, value.pageBaseWords, value.pageWords, value.fractionPageWords,
    ];
    // Apply the same validation as initial attachment without mutating the
    // accepted source or its already compiled pipeline.
    if (!layoutValues(source).every((value) => Number.isSafeInteger(value) && value >= 0)
      || source.directoryCapacity < 1
      || source.entryWords < 6
      || source.regionWords < 8
      || source.pageWords < source.fractionPageWords
      || (source.directoryCapacity & (source.directoryCapacity - 1)) !== 0
      || !source.origin_m.every(Number.isFinite)
      || !source.cellSize_m.every((value) => Number.isFinite(value) && value > 0)) {
      throw new RangeError("SolidWorld collision source is invalid");
    }
    const compatible = layoutValues(source).every((value, index) =>
      value === layoutValues(this.solidWorldCollisionSource!)[index]);
    const shaderModule = compatible ? this.shaderModule! : this.device.createShaderModule({
      label: "GPU resident rigid-body solver replacement",
      code: gpuRigidBodyShaderSource(this.terrainTexture !== undefined, source, this.proceduralCollisionSource),
    });
    const pipeline = compatible ? this.pipeline : await this.device.createComputePipelineAsync({
      label: "GPU resident rigid-body integrate/contact replacement",
      layout: "auto",
      compute: { module: shaderModule, entryPoint: "integrate" },
    });
    const bindGroup = this.integrationBindings(pipeline, source);
    return { commit: () => {
      this.solidWorldCollisionSource = source;
      this.shaderModule = shaderModule;
      this.pipeline = pipeline;
      this.bindGroup = bindGroup;
    } };
  }

  private createPickBindings(): void {
    this.pickBindGroup = this.device.createBindGroup({ layout: this.pickPipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: this.stateBuffer } },
      { binding: 5, resource: { buffer: this.pickParamsBuffer } },
      { binding: 6, resource: { buffer: this.pickResultBuffer } },
    ] });
  }

  /**
   * Compile the two rigid pipelines, whether or not the scene has bodies yet.
   *
   * It used to skip an empty roster, which made the pipelines a *compiled policy
   * shaped by solid presence*: the first body dropped into a running scene then
   * reached `encode` with `this.pipeline` still undefined and killed the device
   * on `setPipeline(undefined)`. That gate is the only reason the roster length
   * had to force a rebuild, so removing it is what actually makes
   * `adoptsRigidRosterShape` true rather than merely declared.
   *
   * The cost is two small pipelines from one module for a scene that never
   * gains a body, next to the several hundred a solver already compiles.
   */
  initializationTasks(): GPUInitializationTask[] {
    if (!this.pipelinesDeferred) return [];
    return [
      { id: "rigid.pipeline.integrate", phase: "solver-pipelines",
        label: "Compile rigid-body integration",
        run: async () => { [this.pipeline, this.tablesPipeline] = await Promise.all([
          this.device.createComputePipelineAsync(this.descriptor("integrate")),
          this.device.createComputePipelineAsync(this.descriptor("rigidTables"))]); this.createIntegrationBindings(); } },
      { id: "rigid.pipeline.pick", phase: "solver-pipelines", label: "Compile rigid-body picking",
        run: async () => { this.pickPipeline = await this.device.createComputePipelineAsync(
          this.descriptor("pickRigidBody")); this.createPickBindings(); } },
    ];
  }

  syncBodies(bodies: readonly RigidBodyState[]) {
    // No body held and none given: the signatures are empty on both sides, so
    // a scene without bodies builds none of them each step. The upload is its
    // own function: its closures would cost this one a context on every call.
    if (bodies.length === 0 && this.bodyIds.length === 0) return;
    if (this.unchangedSinceSync(bodies)) return;
    this.uploadBodies(bodies);
    this.recordSync(bodies);
  }
  /**
   * The roster `uploadBodies` last signed, held as the description objects and
   * the commanded numbers it read. Every advance re-offers the same roster, and
   * signing it again was three JSON strings a body before the comparison could
   * tell. Documents are replaced rather than mutated, so a description is
   * compared by reference; the command fields are compared by value because
   * the held-pose and prescribed-motion paths rewrite them in place. Equal here
   * means the signatures, strengths and drives would all compare equal too.
   */
  private readonly syncedDescriptions: RigidBodyDescription[] = [];
  private readonly syncedCommands = new Float64Array(GPU_RIGID_BODY_CAPACITY * SYNCED_COMMAND_FLOATS);
  private unchangedSinceSync(bodies: readonly RigidBodyState[]): boolean {
    const count = Math.min(bodies.length, GPU_RIGID_BODY_CAPACITY), described = this.syncedDescriptions, c = this.syncedCommands;
    if (count !== described.length) return false;
    for (let i = 0, o = 0; i < count; i++, o += SYNCED_COMMAND_FLOATS) {
      const body = bodies[i]!, p = body.position_m, q = body.orientation, v = body.linearVelocity_m_s, w = body.angularVelocity_rad_s;
      if (body.description !== described[i]
        || p.x !== c[o] || p.y !== c[o + 1] || p.z !== c[o + 2]
        || q.w !== c[o + 3] || q.x !== c[o + 4] || q.y !== c[o + 5] || q.z !== c[o + 6]
        || v.x !== c[o + 7] || v.y !== c[o + 8] || v.z !== c[o + 9]
        || w.x !== c[o + 10] || w.y !== c[o + 11] || w.z !== c[o + 12]
        || (body.held ? 1 : 0) !== c[o + 13]) return false;
    }
    return true;
  }
  private recordSync(bodies: readonly RigidBodyState[]): void {
    const count = Math.min(bodies.length, GPU_RIGID_BODY_CAPACITY), described = this.syncedDescriptions, c = this.syncedCommands;
    described.length = count;
    for (let i = 0, o = 0; i < count; i++, o += SYNCED_COMMAND_FLOATS) {
      const body = bodies[i]!, p = body.position_m, q = body.orientation, v = body.linearVelocity_m_s, w = body.angularVelocity_rad_s;
      described[i] = body.description;
      c[o] = p.x; c[o + 1] = p.y; c[o + 2] = p.z;
      c[o + 3] = q.w; c[o + 4] = q.x; c[o + 5] = q.y; c[o + 6] = q.z;
      c[o + 7] = v.x; c[o + 8] = v.y; c[o + 9] = v.z;
      c[o + 10] = w.x; c[o + 11] = w.y; c[o + 12] = w.z;
      c[o + 13] = body.held ? 1 : 0;
    }
  }
  private hingeSignature = "";
  private uploadBodies(bodies: readonly RigidBodyState[]) {
    const active = bodies.slice(0, GPU_RIGID_BODY_CAPACITY);
    const ids = active.map((body) => body.description.id);
    const structural = active.map((body) => JSON.stringify([body.description.shape,body.description.dimensions_m,body.description.density_kg_m3,body.description.restitution,body.description.friction,body.description.motion,body.description.renderHidden,body.description.fluidBoundary,body.description.motorAttachment,body.description.appearance,body.description.finish]));
    const authored = active.map((body) => JSON.stringify([body.description.position_m,body.description.orientation,body.description.linearVelocity_m_s,body.description.angularVelocity_rad_s]));
    const commands = active.map((body) => JSON.stringify([body.position_m,body.orientation,body.linearVelocity_m_s,body.angularVelocity_rad_s,Boolean(body.held)]));
    const sameBodies = JSON.stringify([ids,structural,authored,commands]) === JSON.stringify([this.bodyIds,this.structuralSignatures,this.authoredTransformSignatures,this.commandSignatures]);
    const strengths = active.map(body => {
      const m = body.description.motorAttachment;
      const parent = m && active.find(candidate => candidate.description.id === m.parentId);
      return rigidMotorStrength(parent ? parent.description : body.description, m?.channel);
    });
    const hinges = JSON.stringify(active.map(body => body.description.springHingeZ ?? null));
    if (sameBodies && hinges === this.hingeSignature && JSON.stringify(strengths) === JSON.stringify(this.motorStrengths)) return;
    this.hingeSignature = hinges;
    this.motorStrengths = strengths;
    this.selectionOwners = active.map(body => ids.indexOf(rigidControlOwnerId(body.description)));
    const nextDrives = new Map<string, RigidMotorDrive>();
    const drives = active.map((body, index) => {
      const m = body.description.motorAttachment;
      if (!m) return undefined;
      const drive = updateRigidMotorDrive(m, strengths[index]!, this.motorTime_s, this.motorDrives.get(body.description.id));
      nextDrives.set(body.description.id, drive);
      return drive;
    });
    const motorRecords = rigidMotorRecords(active.map(body => body.description), drives);
    this.device.queue.writeBuffer(this.motorBuffer,0,motorRecords);
    const tableHeader = rigidContactTableHeader(motorRecords, active.length, GPU_RIGID_BODY_CAPACITY);
    this.device.queue.writeBuffer(this.tableBuffer,0,tableHeader);
    this.assemblyCount = tableHeader[0]!;
    this.motorDrives = nextDrives;
    // A drive command touches neither body poses nor momentum, even when paused.
    if (sameBodies) return;
    this.bodyCount = active.length;
    this.hiddenBodies = active.map(body => Boolean(body.description.renderHidden));
    const stateStorage = new ArrayBuffer(GPU_RIGID_STATE_BYTES), state = new Float32Array(stateStorage), stateWords = new Uint32Array(stateStorage);
    const render = new Float32Array(GPU_RIGID_BODY_CAPACITY * GPU_RIGID_RENDER_FLOATS);
    const immersed = new Float32Array(GPU_RIGID_BODY_CAPACITY);
    const nextMotionGenerations = ids.map((id, index) => {
      const previous = this.bodyIds.indexOf(id);
      if (previous < 0) return 1;
      const discontinuous = structural[index] !== this.structuralSignatures[previous]
        || authored[index] !== this.authoredTransformSignatures[previous]
        || commands[index] !== this.commandSignatures[previous];
      const generation = this.motionGenerations[previous] || 1;
      if (!discontinuous) return generation;
      const next = (generation + 1) >>> 0;
      return next === 0 ? 1 : next;
    });
    // The shape table's palette, not a local copy of it: this line held the
    // fifth copy of the same four literals, so the day a fifth shape was added
    // `palette[shape]` became undefined and spreading it took the device down
    // the moment a cup was placed. Indexed by code, which is what the table
    // orders it by.
    const palette = SCENE_SHAPE_PALETTE_LINEAR;
    active.forEach((body, index) => {
      const o = index * GPU_RIGID_STATE_FLOATS, d = body.description.dimensions_m, q = body.orientation, shape = sceneShapeCode(body.description.shape);
      const rho = this.scene.fluid.density_kg_m3;
      // The render-only selection lane uses -1 for invisible collision bodies.
      const selection = body.description.renderHidden ? -1 : this.selectionOwners[index] === this.selectedIndex ? 1 : 0;
      const sampled = body.description.shape === "sampled-volume" ? rigidSampledGeometry(body.description) : undefined;
      if (sampled && this.compiledSampledSlots !== undefined && sampledBodySlot(body.description.sampledVolume!) >= this.compiledSampledSlots)
        throw new Error(`Body ${body.description.id}: its sampled geometry was registered after the rigid solver was compiled`);
      state.set(rigidStateRecord(body, rho, selection),o);
      stateWords[o+29]=nextMotionGenerations[index];
      const half = sampled ? sampled.renderHalfExtent_m : sceneShapeRenderHalfExtent_m(body.description.shape, d);
      const skin=rigidAppearanceSkin(body.description), renderHalf=skin?.half??half;
      render.set([body.position_m.x,body.position_m.y,body.position_m.z,skin?.radius??state[o+7],renderHalf[0],renderHalf[1],renderHalf[2],skin?.shape??(body.description.shape==="rounded-plate"?ROUNDED_PLATE_RENDER_TAG:sampled?SAMPLED_VOLUME_RENDER_TAG:shape),q.w,q.x,q.y,q.z,...(body.description.launcher ? [.044,.048,.054] : body.description.finish ? workshopMaterials[body.description.finish].color : palette[shape]),selection],index*GPU_RIGID_RENDER_FLOATS);
      const volume = sampled ? sampled.envelopeVolume_m3 : primitiveVolume(body.description.shape, body.description.dimensions_m);
      const waterline = this.scene.container.fillFraction * this.scene.container.height_m;
      if (sampled) {
        // The envelope below the still water at this height (exact for an upright or yawed hull; an estimate otherwise).
        immersed[index] = sampled.envelopeVolumeBelow(waterline - body.position_m.y);
      } else if (body.description.shape === "sphere") {
        const radius = body.description.dimensions_m.x;
        const cap = Math.max(0, Math.min(2 * radius,
          waterline - (body.position_m.y - radius)));
        immersed[index] = Math.PI * cap * cap * (radius - cap / 3);
      } else {
        const radiusY = Math.max(1e-9, half[1]);
        immersed[index] = volume * Math.max(0, Math.min(1,
          (waterline - (body.position_m.y - radiusY)) / (2 * radiusY)));
      }
    });
    if (this.bodyIds.length === 0) {
      this.device.queue.writeBuffer(this.stateBuffer,0,state);this.device.queue.writeBuffer(this.renderBuffer,0,render);
      this.device.queue.writeBuffer(this.immersedVolumeBuffer,0,immersed);
    } else {
      const rosterChanged = ids.length !== this.bodyIds.length || ids.some((id,index) => id !== this.bodyIds[index]);
      if (rosterChanged) {
        const encoder=this.device.createCommandEncoder({label:"Compact GPU resident rigid-body roster"});
        ids.forEach((id,index) => { const previous=this.bodyIds.indexOf(id); if(previous<0)return; encoder.copyBufferToBuffer(this.stateBuffer,previous*GPU_RIGID_STATE_FLOATS*4,this.stateScratch,index*GPU_RIGID_STATE_FLOATS*4,GPU_RIGID_STATE_FLOATS*4);encoder.copyBufferToBuffer(this.renderBuffer,previous*GPU_RIGID_RENDER_FLOATS*4,this.renderScratch,index*GPU_RIGID_RENDER_FLOATS*4,GPU_RIGID_RENDER_FLOATS*4);encoder.copyBufferToBuffer(this.motionBuffer,previous*SVO_PRIMITIVE_MOTION_STRIDE_BYTES,this.motionScratch,index*SVO_PRIMITIVE_MOTION_STRIDE_BYTES,SVO_PRIMITIVE_MOTION_STRIDE_BYTES); });
        encoder.copyBufferToBuffer(this.stateScratch,0,this.stateBuffer,0,GPU_RIGID_STATE_BYTES);encoder.copyBufferToBuffer(this.renderScratch,0,this.renderBuffer,0,GPU_RIGID_RENDER_BYTES);encoder.copyBufferToBuffer(this.motionScratch,0,this.motionBuffer,0,GPU_RIGID_MOTION_BYTES);this.device.queue.submit([encoder.finish()]);
      }
      active.forEach((_body,index) => {
        const previous=this.bodyIds.indexOf(ids[index]);
        const stateOffset=index*GPU_RIGID_STATE_FLOATS,renderOffset=index*GPU_RIGID_RENDER_FLOATS;
        if(previous<0 || authored[index] !== this.authoredTransformSignatures[previous] || (!rosterChanged && commands[index] !== this.commandSignatures[previous] && structural[index] === this.structuralSignatures[previous])) {
          this.device.queue.writeBuffer(this.stateBuffer,stateOffset*4,state.subarray(stateOffset,stateOffset+GPU_RIGID_STATE_FLOATS));this.device.queue.writeBuffer(this.renderBuffer,renderOffset*4,render.subarray(renderOffset,renderOffset+GPU_RIGID_RENDER_FLOATS));return;
        }
        if(structural[index] !== this.structuralSignatures[previous]) {
          this.device.queue.writeBuffer(this.stateBuffer,(stateOffset+3)*4,state.subarray(stateOffset+3,stateOffset+8));
          this.device.queue.writeBuffer(this.stateBuffer,(stateOffset+15)*4,state.subarray(stateOffset+15,stateOffset+16));
          this.device.queue.writeBuffer(this.stateBuffer,(stateOffset+19)*4,state.subarray(stateOffset+19,stateOffset+24));
          this.device.queue.writeBuffer(this.stateBuffer,(stateOffset+27)*4,state.subarray(stateOffset+27,stateOffset+32));
          this.device.queue.writeBuffer(this.renderBuffer,(renderOffset+3)*4,render.subarray(renderOffset+3,renderOffset+8));
          this.device.queue.writeBuffer(this.renderBuffer,(renderOffset+12)*4,render.subarray(renderOffset+12,renderOffset+16));
        }
      });
    }
    this.bodyIds=ids;this.structuralSignatures=structural;this.authoredTransformSignatures=authored;this.commandSignatures=commands;this.motionGenerations=nextMotionGenerations;
  }

  setSelectedIndex(index: number) {
    const next = index >= 0 && index < this.bodyCount && !this.hiddenBodies[index] ? this.selectionOwners[index]! : -1;
    if (next === this.selectedIndex) return;
    const write = (bodyIndex: number, selected: number) => { if (bodyIndex < 0) return; selected = this.hiddenBodies[bodyIndex] ? -1 : selected; this.device.queue.writeBuffer(this.stateBuffer, bodyIndex * GPU_RIGID_STATE_FLOATS * 4 + 31 * 4, new Float32Array([selected])); this.device.queue.writeBuffer(this.renderBuffer, bodyIndex * GPU_RIGID_RENDER_FLOATS * 4 + 15 * 4, new Float32Array([selected])); };
    for (let i = 0; i < this.bodyCount; i++) {
      if (this.selectionOwners[i] === this.selectedIndex || this.selectionOwners[i] === next) write(i, this.selectionOwners[i] === next ? 1 : 0);
    }
    this.selectedIndex=next;
  }

  /**
   * The poses the renderer is drawing this frame.
   *
   * `syncBodies` only ever writes *toward* the GPU: once a run starts, gravity,
   * buoyancy and contacts all happen here, and the host roster keeps whatever
   * pose the last explicit command left it with. Every gesture that has to line
   * up with the image on screen — the grab that opens a drag, which needs the
   * body's centre to hold its offset from the cursor — must read the poses back
   * rather than trust that roster, or it starts the drag from a body that
   * settled seconds ago.
   *
   * User-triggered and bounded, like `pick`: one bounded rigid-buffer copy per gesture.
   */
  async readPoses(): Promise<GPURigidBodyPose[] | undefined> {
    if (this.bodyCount === 0 || this.disposed) return undefined;
    const readback = this.device.createBuffer({ label: "GPU rigid-body pose readback", size: GPU_RIGID_RENDER_BYTES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = this.device.createCommandEncoder({ label: "Read GPU resident rigid-body poses" });
    encoder.copyBufferToBuffer(this.renderBuffer, 0, readback, 0, GPU_RIGID_RENDER_BYTES);
    this.device.queue.submit([encoder.finish()]);
    try {
      await readback.mapAsync(GPUMapMode.READ);
      return decodeGPURigidBodyPoses(new Float32Array(readback.getMappedRange()), this.bodyCount);
    } catch { return undefined; }
    finally { if (readback.mapState === "mapped") readback.unmap(); readback.destroy(); }
  }

  /** A bounded, user-triggered readback used only to begin mouse interaction. */
  async pick(origin: Vec3, direction: Vec3): Promise<GPURigidBodyPick | undefined> {
    if (this.bodyCount === 0 || this.disposed) return undefined;
    this.device.queue.writeBuffer(this.pickParamsBuffer,0,new Float32Array([origin.x,origin.y,origin.z,this.bodyCount,direction.x,direction.y,direction.z,0]));
    const readback=this.device.createBuffer({label:"GPU rigid-body pick readback",size:GPU_RIGID_PICK_BYTES,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    const encoder=this.device.createCommandEncoder({label:"Pick GPU resident rigid body"});
    const pass=encoder.beginComputePass({label:"Ray-pick GPU resident rigid bodies"});pass.setPipeline(this.pickPipeline);pass.setBindGroup(0,this.pickBindGroup);pass.dispatchWorkgroups(1);pass.end();
    encoder.copyBufferToBuffer(this.pickResultBuffer,0,readback,0,GPU_RIGID_PICK_BYTES);this.device.queue.submit([encoder.finish()]);
    try {
      await readback.mapAsync(GPUMapMode.READ);
      const bytes=readback.getMappedRange(),words=new Uint32Array(bytes),values=new Float32Array(bytes);
      if(words[1]===0||words[0]>=this.bodyCount)return undefined;
      const hitIndex = words[0], bodyIndex = this.selectionOwners[hitIndex] ?? hitIndex;
      const pick = {bodyIndex,distance_m:values[2],position_m:{x:values[4],y:values[5],z:values[6]},orientation:{w:values[8],x:values[9],y:values[10],z:values[11]}};
      if (bodyIndex === hitIndex) return pick;
      const parent = (await this.readPoses())?.[bodyIndex];
      return parent ? { ...pick, position_m: parent.position_m, orientation: parent.orientation } : undefined;
    } catch { return undefined; }
    finally { if(readback.mapState==="mapped")readback.unmap();readback.destroy(); }
  }

  encode(encoder: GPUCommandEncoder, dt_s: number, cellVolume_m3: number, snapshotCount = 1, cellHeight_m = 1) {
    this.motorTime_s += dt_s;
    const c=this.scene.container,g=this.scene.fluid.gravity_m_s2;
    const solid=this.solidWorldCollisionSource;
    this.device.queue.writeBuffer(this.paramsBuffer,0,new Float32Array([dt_s,this.scene.fluid.density_kg_m3,this.bodyCount,Math.max(1,snapshotCount),g.x,g.y,g.z,this.motorTime_s,c.width_m,c.height_m,c.depth_m,this.terrainTexture&&sceneHasTerrain(this.scene)?1:0,cellHeight_m,c.boundary === "free-space"?-1:c.top === "closed"?1:0,this.terrainColumns?.[0]??this.terrainTexture?.width??1,this.terrainColumns?.[1]??this.terrainTexture?.height??1,cellVolume_m3,.9,.5,Math.max(cellHeight_m,1e-6),...(solid?.origin_m??[0,0,0]),solid?1:0,...(solid?.cellSize_m??[1,1,1]),0]));
    // Two launches (gpuRigidBodyShaderSource): the tables, wide, then one thread a body.
    const tables=encoder.beginComputePass({label:"GPU resident rigid-body contact tables"});tables.setPipeline(this.tablesPipeline);tables.setBindGroup(0,this.tablesBindGroup);
    tables.dispatchWorkgroups(Math.ceil(rigidContactTableThreads(GPU_RIGID_BODY_CAPACITY,this.assemblyCount)/RIGID_TABLE_WORKGROUP));tables.end();
    const pass=encoder.beginComputePass({label:"GPU resident rigid-body integration and contacts"});pass.setPipeline(this.pipeline);pass.setBindGroup(0,this.bindGroup);pass.dispatchWorkgroups(GPU_RIGID_BODY_CAPACITY);pass.end();
  }

  destroy() { this.disposed = true; this.motorBuffer.destroy();this.tableBuffer.destroy();this.stateBuffer.destroy();this.renderBuffer.destroy();this.motionBuffer.destroy();this.immersedVolumeBuffer.destroy();this.stateScratch.destroy();this.renderScratch.destroy();this.motionScratch.destroy();this.paramsBuffer.destroy();this.pickParamsBuffer.destroy();this.pickResultBuffer.destroy(); }
}
