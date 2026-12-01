import { GPU_RIGID_BODY_CAPACITY } from "./rigid-capacity";
import { gridStructure3DWGSL } from "./grid-structure-3d.wgsl";
import { SpatialPerformanceOverlay } from "../features/spatial-performance/overlay";
import { DEFAULT_PERFORMANCE_VIEW } from "../features/spatial-performance/view";
import type { SpatialCostSnapshot } from "./spatial-performance";
import { domainPagesWGSL, domainPages3DWGSL } from "./domain-pages.wgsl";
import {uniformMixedPresentationVelocityWGSL} from "../methods/uniform/uniform-mixed-presentation.wgsl";
import { UNIFORM_DETAIL_CRITERIA, UNIFORM_STAGE_CERTIFICATE, UNIFORM_STAGE_IMPORTANCE, UNIFORM_STAGE_VIEWS, uniformStageGridsWGSL } from "../methods/uniform/uniform-stage-grids";
import { VISUAL_LAYERS, visualLayerPaintWGSL, importanceViewCode, layerOpacity, layerView, pageView, heatView, type VisualLayerState } from "./visual-layers";
/**
 * Solver-grid slices and volumes rendered as independent presentation layers.
 *
 * Keeping this out of both water renderers lets the same scientific overlay
 * compose over raster optics. The shared view
 * uniform supplies the slice axis/position through `debug.xy`; this pipeline
 * only owns the grid-specific sampling and alpha blend.
 */

import { cameraApertureShaderLibrary } from "./webgpu-camera";
import { fractionViewShaderConstants } from "./fluid-fraction-view";
import { fractionReadoutShaderLibrary } from "./fraction-readout.wgsl";
import type { DenseLevelSetVolumeConsumerSource } from "./levelset-consumer-abi";
import { gridOverlayLevelSetVolumeWGSL, gridOverlayLevelSetVolumeUniform } from "./grid-overlay-levelset-volume.wgsl";
import { uniformDetailBaseOf } from "./uniform-detail-abi";
import { BRICK_FILL_PARAM_WORDS } from "../methods/narrow-band/brick-present-fill.wgsl";
import { methodViewShaderConstants } from "./grid-overlay-visualizations";
import {
  SOLVE_WINDOW_BOX_WORD, SOLVE_WINDOW_HOST_GROUPS_WORD, SOLVE_WINDOW_RECORD_WORDS, SOLVE_WINDOW_SEED_WORD,
  TILE_CLASS_FINE, TILE_CLASS_RECORD_CLASS_WORD, TILE_CLASS_RECORD_WORDS, TILE_CLASS_SHELL,
  type GPUFluidViewRecords, type GPUFluidVolumePageSource,
} from "./method-view-records";

/**
 * Readers of binding 23, one per method view. Each view's layout is the one
 * documented on its source type in `method-view-records`.
 */
/** Four layer opacities per vec4 of the layer uniform. */
const LAYER_OPACITY_VEC4S = Math.ceil(VISUAL_LAYERS.length / 4);
/** Float offsets in the layer uniform after the opacities. */
const LAYER_PRESSURE_ORIGIN = 4 + 4 * LAYER_OPACITY_VEC4S;
/** x: opacity of the pages 3D view (zero in slice mode); y: the heat 3D
 * view's; z: the word of the copied region tiers (0: none); w: their count. */
const LAYER_PAGE_VIEW = LAYER_PRESSURE_ORIGIN + 4;
/** x: the importance layer's view, 0 = all criteria, else 1 + the criterion id. */
const LAYER_IMPORTANCE = LAYER_PAGE_VIEW + 4;
/** The heat labels' solver settings: x WARM regions computed at 4h, y COLD regions frozen at 16h. */
const LAYER_HEAT = LAYER_IMPORTANCE + 4;
const LAYER_VOLUME_OPACITY = LAYER_HEAT + 4;
/** Active slice/volume counts and the dedicated 3D grid's opacity. */
const LAYER_SELECTION = LAYER_VOLUME_OPACITY + 4 * LAYER_OPACITY_VEC4S;
const LAYER_ACTIVE_SLICES = LAYER_SELECTION + 4;
const LAYER_ACTIVE_VOLUMES = LAYER_ACTIVE_SLICES + 4 * LAYER_OPACITY_VEC4S;
const LAYER_UNIFORM_FLOATS = LAYER_ACTIVE_VOLUMES + 4 * LAYER_OPACITY_VEC4S;

export const gridOverlayViewRecordsWGSL = /* wgsl */ `
${visualLayerPaintWGSL}
struct LayerUniforms { control:vec4f, opacity:array<vec4f,${LAYER_OPACITY_VEC4S}>, pressureOrigin:vec4f, pageView:vec4f, importance:vec4f, heat:vec4f, volumeOpacity:array<vec4f,${LAYER_OPACITY_VEC4S}>, selection:vec4f, activeSlices:array<vec4f,${LAYER_OPACITY_VEC4S}>, activeVolumes:array<vec4f,${LAYER_OPACITY_VEC4S}>, }
@group(0) @binding(24) var<uniform> layers:LayerUniforms;
var<private> layerMode:i32;
var<private> layerVolume:bool;
var<private> recordComposition:bool;
var<private> recordWindowPresent:bool;
var<private> recordTilesPresent:bool;
@group(0) @binding(23) var<storage,read> viewRecords:array<u32>;
const TILE_CLASS_FINE:u32=${TILE_CLASS_FINE}u;
const TILE_CLASS_SHELL:u32=${TILE_CLASS_SHELL}u;
// The class of the tile holding a cell of a dense dims lattice. A binding
// shorter than the tile count stands for a lattice sampled fine everywhere.
fn tileClassAt(cell:vec3i,dims:vec3i)->u32{
  if(sliceLsvP.global.x==2u&&umPresentationEnabled()){
   let t=umTileAt(vec3u(clamp(cell,vec3i(0),dims-1))/4u);
   return mixedSupport[3u*umTileCount()+t];
  }
  let tiles=(dims+vec3i(3))/4;
  let count=u32(tiles.x*tiles.y*tiles.z);
  let offset=select(0u,256u,recordComposition);
  if((recordComposition && !recordTilesPresent) || arrayLength(&viewRecords)<offset+${TILE_CLASS_RECORD_WORDS}u*count){return TILE_CLASS_FINE|TILE_CLASS_SHELL;}
  let t=clamp(cell,vec3i(0),dims-vec3i(1))/4;
  return viewRecords[offset+${TILE_CLASS_RECORD_WORDS}u*u32(t.x+tiles.x*(t.y+tiles.y*t.z))+${TILE_CLASS_RECORD_CLASS_WORD}u];
}
struct SolveWindowView{
  seedMinimum:vec3i,seedMaximum:vec3i,
  minimum:vec3i,maximum:vec3i,
  // Exclusive end of the cells the launch covered, from the window origin.
  launched:vec3i,
}
fn solveWindowRecordBox(word:u32)->vec3i{
  return vec3i(i32(viewRecords[word]),i32(viewRecords[word+1u]),i32(viewRecords[word+2u]));
}
// A binding shorter than the header is the whole domain, dispatched densely.
fn solveWindowView(dims:vec3i)->SolveWindowView{
  if(arrayLength(&viewRecords)<${SOLVE_WINDOW_RECORD_WORDS}u || (recordComposition && !recordWindowPresent)){
    return SolveWindowView(vec3i(0),dims,vec3i(0),dims,dims);
  }
  let minimum=solveWindowRecordBox(${SOLVE_WINDOW_BOX_WORD}u);
  let maximum=solveWindowRecordBox(${SOLVE_WINDOW_BOX_WORD + 3}u);
  let counts=solveWindowRecordBox(${SOLVE_WINDOW_HOST_GROUPS_WORD}u);
  let launched=select(maximum,min(dims,minimum+4*counts),all(counts>vec3i(0)));
  return SolveWindowView(solveWindowRecordBox(${SOLVE_WINDOW_SEED_WORD}u),
    solveWindowRecordBox(${SOLVE_WINDOW_SEED_WORD + 3}u),minimum,maximum,launched);
}
`;

export const gridOverlayShader = /* wgsl */ `
struct Uniforms {
  viewport: vec4f,
  cameraPosition: vec4f,
  cameraTarget: vec4f,
  container: vec4f,
  options: vec4f,
  gridInfo: vec4f,
  debug: vec4f,
  // environment.x is the art-direction preset (read by the water shaders);
  // .y carries the solver's last substep dt and .z its max liquid speed so
  // the field modes can color CFL and normalized speed without any readback.
  // .w identifies the quadtree optical strategy: 0 = unavailable,
  // 1 = fixed quarter-depth, 2 = motion-adaptive.
  environment: vec4f, cameraBasisPadding:array<vec4f,18>, cameraBasisRight:vec4f }
struct BodyGPU {
  positionRadius: vec4f,
  halfSizeShape: vec4f,
  orientation: vec4f,
  colorSelected: vec4f,
}
@group(0) @binding(0) var<uniform> u: Uniforms;
${cameraApertureShaderLibrary("u")}
@group(0) @binding(1) var<storage, read> bodies: array<BodyGPU, ${GPU_RIGID_BODY_CAPACITY}>;
@group(0) @binding(2) var fluidField: texture_3d<f32>;
@group(0) @binding(3) var tallCellBases: texture_2d<f32>;
@group(0) @binding(4) var adaptiveCells: texture_3d<u32>;
@group(0) @binding(5) var velocityField: texture_3d<f32>;
@group(0) @binding(6) var pressureSamples: texture_3d<u32>;
@group(0) @binding(7) var divergenceField: texture_3d<f32>;
@group(0) @binding(8) var mappedPressureField: texture_3d<f32>;
// Raw transported density, straight from the solver's own volume texture.
// Every other dense view samples fluidField, which on the uniform lane is the
// render-only wall-film/blur reconstruction; the density view deliberately
// does not, because the question it answers is what the method holds.
@group(0) @binding(9) var densityField: texture_3d<f32>;
// The base blocks of densityField and velocityField (uniform-detail-abi.ts):
// a 4h tile's value is read there, an h tile's in the field's h store.
@group(0) @binding(26) var densityBase: texture_3d<f32>;
@group(0) @binding(27) var velocityBase: texture_3d<f32>;
@group(0) @binding(12) var<storage,read> pressureValues:array<f32>;
@group(0) @binding(13) var<storage,read> pressurePhi:array<u32>;
@group(0) @binding(14) var<storage,read> mixedSupport:array<u32>;
@group(0) @binding(17) var<storage,read> mixedTopology:array<u32>;
${gridOverlayLevelSetVolumeWGSL}
${uniformStageGridsWGSL("pressurePhi")}
${gridOverlayViewRecordsWGSL}
${domainPagesWGSL}
struct VertexOutput { @builtin(position) position: vec4f, @location(0) uv: vec2f }
@vertex fn vertexMain(@builtin(vertex_index) index: u32) -> VertexOutput {
  var positions = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var result: VertexOutput;
  result.position = vec4f(positions[index], 0.0, 1.0);
  result.uv = positions[index] * 0.5 + 0.5;
  return result;
}

fn boxIntersection(ro: vec3f, rd: vec3f, boundsMin: vec3f, boundsMax: vec3f) -> vec2f {
  let inv = 1.0 / rd;
  let a = (boundsMin - ro) * inv;
  let b = (boundsMax - ro) * inv;
  let near3 = min(a, b);
  let far3 = max(a, b);
  return vec2f(max(max(near3.x, near3.y), near3.z), min(min(far3.x, far3.y), far3.z));
}
fn quatRotate(q: vec4f, v: vec3f) -> vec3f {
  let t = 2.0 * cross(q.yzw, v);
  return v + q.x * t + cross(q.yzw, t);
}
fn quatInverseRotate(q: vec4f, v: vec3f) -> vec3f { return quatRotate(vec4f(q.x, -q.yzw), v); }

fn bodyDistance(ro: vec3f, rd: vec3f, body: BodyGPU) -> f32 {
  if(body.colorSelected.w<0.0){return 1e20;}
  let origin = quatInverseRotate(body.orientation, ro - body.positionRadius.xyz);
  let direction = quatInverseRotate(body.orientation, rd);
  let shape = i32(round(body.halfSizeShape.w));
  if (shape == 0) {
    let radius = body.halfSizeShape.x;
    let projected = dot(origin, direction);
    let discriminant = projected * projected - dot(origin, origin) + radius * radius;
    if (discriminant < 0.0) { return 1e20; }
    let root = sqrt(discriminant);
    let near = -projected - root;
    let far = -projected + root;
    let candidate = select(far, near, near > 1e-4);
    return select(1e20, candidate, candidate > 1e-4);
  }
  if (shape == 1) {
    let hit = boxIntersection(origin, direction, -body.halfSizeShape.xyz, body.halfSizeShape.xyz);
    if (hit.x > hit.y) { return 1e20; }
    let candidate = select(hit.y, hit.x, hit.x > 1e-4);
    return select(1e20, candidate, candidate > 1e-4);
  }
  let radius = body.halfSizeShape.x;
  let halfHeight = body.halfSizeShape.y;
  var best = 1e20;
  let a = dot(direction.xz, direction.xz);
  let b = dot(origin.xz, direction.xz);
  let c = dot(origin.xz, origin.xz) - radius * radius;
  if (a > 1e-7) {
    let discriminant = b * b - a * c;
    if (discriminant >= 0.0) {
      let side = (-b - sqrt(discriminant)) / a;
      let y = origin.y + direction.y * side;
      if (side > 1e-4 && abs(y) <= halfHeight) { best = side; }
    }
  }
  if (shape == 2) {
    for (var end = -1.0; end <= 1.0; end += 2.0) {
      let offset = origin - vec3f(0.0, end * halfHeight, 0.0);
      let projected = dot(offset, direction);
      let discriminant = projected * projected - dot(offset, offset) + radius * radius;
      if (discriminant >= 0.0) {
        let cap = -projected - sqrt(discriminant);
        if (cap > 1e-4 && cap < best) { best = cap; }
      }
    }
  } else if (abs(direction.y) > 1e-7) {
    for (var end = -1.0; end <= 1.0; end += 2.0) {
      let cap = (end * halfHeight - origin.y) / direction.y;
      let point = origin + direction * cap;
      if (cap > 1e-4 && cap < best && dot(point.xz, point.xz) <= radius * radius) { best = cap; }
    }
  }
  return best;
}

fn nearestBodyDistance(ro: vec3f, rd: vec3f) -> f32 {
  var nearest = 1e20;
  let bodyCount = u32(round(u.options.z));
  for (var index = 0u; index < ${GPU_RIGID_BODY_CAPACITY}u; index += 1u) {
    if (index >= bodyCount) { break; }
    nearest = min(nearest, bodyDistance(ro, rd, bodies[index]));
  }
  return nearest;
}

fn fluidSample(cell: vec3i) -> f32 {
  if(sliceLsvP.global.x==2u&&umPresentationEnabled()){
   let h=u.container.y/max(u.gridInfo.y,1.0);return clamp(0.5-umSampleVertex(vec3f(cell)+vec3f(0.5))/h,0.0,1.0);
  }
  let dims = vec3i(u.gridInfo.xyz);

  let q = clamp(cell, vec3i(0), dims - vec3i(1));
  if (u.gridInfo.w < 1.5) { if(sliceFillOn()){return brickCellFill(q);} return textureLoad(fluidField, q, 0).x; }
  let cellSizeY = u.container.y / max(u.gridInfo.y, 1.0);
  if (u.gridInfo.w > 2.5) { return clamp(0.5 - textureLoad(fluidField, q, 0).x / cellSizeY, 0.0, 1.0); }
  let base = i32(round(textureLoad(tallCellBases, q.xz, 0).x));
  if (q.y < base && base > 0) { let t=clamp(f32(q.y)/f32(max(base-1,1)),0.0,1.0);let phi=mix(textureLoad(fluidField,vec3i(q.x,0,q.z),0).x,textureLoad(fluidField,vec3i(q.x,1,q.z),0).x,t);return clamp(0.5-phi/cellSizeY,0.0,1.0); }
  let packedY = 2 + q.y - base;
  let stored = vec3i(textureDimensions(fluidField));
  if (packedY < 2 || packedY >= stored.y) { return 0.0; }
  return clamp(0.5-textureLoad(fluidField, vec3i(q.x, packedY, q.z), 0).x/cellSizeY,0.0,1.0);
}

fn levelSetSample(cell: vec3i) -> f32 {
  let dims = vec3i(u.gridInfo.xyz);
  if(layers.control.x>0.5 && sliceLsvP.global.x==2u){return sliceDenseLevelSetPhi(vec3f(cell)+vec3f(0.5)).x*bitcast<f32>(sliceLsvP.reserved.x);}

  let q = clamp(cell, vec3i(0), dims - vec3i(1));
  let h = u.container.y / max(u.gridInfo.y, 1.0);
  if (u.gridInfo.w > 2.5) { return textureLoad(fluidField, q, 0).x; }
  return (0.5 - fluidSample(q)) * 4.0 * h;
}

fn densitySample(cell: vec3i) -> f32 {
  if(sliceLsvP.global.x==2u&&umPresentationEnabled()){
    // The cell's owner's value (udrLoadCell: an h cell's texel, a 4h tile's); zero where nothing is stored.
    return udrLoadCell(densityField,densityBase,cell).x;
  }
  let dims = vec3i(u.gridInfo.xyz);
  if(sliceFillOn()){return brickCellFill(clamp(cell, vec3i(0), dims - vec3i(1)));}
  return textureLoad(densityField, clamp(cell, vec3i(0), dims - vec3i(1)), 0).x;
}

fn hasLiquidPressureDof(cell: vec3i) -> bool {
  if(sliceLsvP.global.x==2u&&umPresentationEnabled()){
   let base=umStageBase();let band=umStageBandCell(base,cell);
   if(band!=0u){return umStageBandPressure(base,band-1u)!=0.0;}
   let owner=umStageOwner(base,UM_STAGE_PRESSURE,cell);return owner.width!=0u&&bitcast<f32>(pressurePhi[owner.index])<0.0;
  }

  let samples = textureLoad(pressureSamples, cell, 0);
  return samples.x != 0xffffffffu || samples.y != 0xffffffffu;
}

fn adaptiveCellKey(cell: vec3i, dims: vec3i) -> vec2u {

  return textureLoad(adaptiveCells, clamp(cell, vec3i(0), dims - vec3i(1)), 0).xy;
}

fn adaptiveCellOriginScale(key: vec2u) -> vec4i {
  if ((key.y & 0x80000000u) != 0u) {
    return vec4i(i32(key.x & 2047u), i32(key.y & 2047u),
      i32((key.x >> 11u) & 2047u), i32(1u << ((key.x >> 22u) & 15u)));
  }
  return vec4i(i32(key.x & 1023u), i32(key.y & 1023u),
    i32((key.x >> 10u) & 1023u), max(1, i32((key.x >> 20u) & 1023u)));
}

// Returns [lower y, upper y, horizontal quadtree leaf size]. The segmentation
// encoder emits every retained optical row as its own one-cell-high segment;
// only uncut runs are vertically merged. Reading this from the ownership
// texture therefore visualizes the conservative layer actually consumed by
// the pressure solve, including changes introduced by quadtree reduction.
fn adaptiveCellVerticalShape(cell: vec3i, dims: vec3i) -> vec3i {

  let key = adaptiveCellKey(cell, dims);
  let owner = adaptiveCellOriginScale(key);
  return vec3i(owner.y, owner.y + owner.w, owner.w);
}

fn isOpticalCube(cell: vec3i, dims: vec3i) -> bool {
  let shape = adaptiveCellVerticalShape(cell, dims);
  return shape.y - shape.x == 1;
}

// World-cell velocity through the same packed mapping as fluidSample. The
// tall-cell interior uses the solver's piecewise reconstruction (top world
// cell = top endpoint dof, the rest = bottom dof) so the displayed field is
// the one the projection actually controls.
fn umLoadMixedFace(anchor:vec3i,axis:u32)->f32{
 if(!umFaceLow(anchor,axis)){return udrLoadFace(velocityField,velocityBase,anchor)[axis];}
 if(layers.control.z<=0.0){return 0.0;}
 return bitcast<f32>(viewRecords[u32(layers.control.z)+umLowFaceIndex(umLowFaceAbove(anchor,axis),axis)]);
}
${uniformMixedPresentationVelocityWGSL()}
fn velocitySample(cell: vec3i) -> vec3f {
  // Mixed ownership: the velocity at the represented cell's centre.
  if(sliceLsvP.global.x==2u&&umPresentationEnabled()){
   let owner=umOwnerAt(cell);if(owner.width==0u){return vec3f(0.0);}
   return umSampleVelocity(vec3f(umOrigin(owner))+vec3f(0.5*f32(owner.width)));
  }
  let dims = vec3i(u.gridInfo.xyz);

  let q = clamp(cell, vec3i(0), dims - vec3i(1));
  if(layers.control.x>0.5){
    let positive=textureLoad(velocityField,q,0).xyz;var negative=vec3f(0.0);
    for(var axis=0u;axis<3u;axis+=1u){
      var neighbor=q;neighbor[axis]-=1;
      if(q[axis]>0){negative[axis]=textureLoad(velocityField,neighbor,0)[axis];}
      else if(layers.control.z>0.0){
        negative[axis]=bitcast<f32>(viewRecords[u32(layers.control.z)+umLowFaceIndex(vec3u(q),axis)]);
      }
    }
    return (positive+negative)*0.5;
  }

  if (u.gridInfo.w < 1.5 || u.gridInfo.w > 2.5) { return textureLoad(velocityField, q, 0).xyz; }
  let base = i32(round(textureLoad(tallCellBases, q.xz, 0).x));
  if (q.y < base && base > 0) {
    let row = select(0, 1, q.y == base - 1);
    return textureLoad(velocityField, vec3i(q.x, row, q.z), 0).xyz;
  }
  let packedY = 2 + q.y - base;
  let stored = vec3i(textureDimensions(velocityField));
  if (packedY < 2 || packedY >= stored.y) { return vec3f(0.0); }
  return textureLoad(velocityField, vec3i(q.x, packedY, q.z), 0).xyz;
}

fn divergenceSample(cell:vec3i)->f32{
  if(sliceLsvP.global.x==2u&&umPresentationEnabled()){
   let owner=umOwnerAt(cell);if(owner.width==0u){return 0.0;}
   let h=u.container.xyz/u.gridInfo.xyz;var divergence=0.0;
   for(var axis=0u;axis<3u;axis++){for(var side=0u;side<2u;side++){
    let sign=select(-1,1,side!=0u);let first=umFace(owner,axis,sign,0u);
    for(var part=0u;part<first.count;part++){
     let face=umFace(owner,axis,sign,part);
     divergence+=f32(sign)*umLoadMixedFace(face.anchor,axis)*f32(face.width*face.width)
       /(f32(owner.width*owner.width*owner.width)*h[axis]);
    }
   }}return divergence;
  }

  return textureLoad(divergenceField,cell,0).x;
}
// phi is the caller's levelSetSample(cell).
fn mappedPressureSample(cell:vec3i,phi:f32)->f32{
  // Mixed pressure is published on the pressure owners the solve ran on,
  // which the stage grids name; bulk ownership may since have moved.
  if(sliceLsvP.global.x==2u&&umPresentationEnabled()){
   let base=umStageBase();let band=umStageBandCell(base,cell);
   if(band!=0u){return umStageBandPressure(base,band-1u);}
   let owner=umStageOwner(base,UM_STAGE_PRESSURE,cell);
   if(owner.width==0u||bitcast<f32>(pressurePhi[owner.index])>=0.0){return 0.0;}
   return pressureValues[owner.index];
  }
  if(layers.control.x>0.5){
    if(phi>=0.0){return 0.0;}
    let q=cell-vec3i(layers.pressureOrigin.xyz)+vec3i(1);
    if(any(q<vec3i(0))||any(q>=vec3i(textureDimensions(mappedPressureField)))){return 0.0;}
    return textureLoad(mappedPressureField,q,0).x;
  }

  return textureLoad(mappedPressureField,cell,0).x;
}

// Shared five-stop heat ramp for the field modes: deep blue through cyan,
// green, and amber to red as t goes 0..1.
fn heatColor(t: f32) -> vec3f {
  let clamped = clamp(t, 0.0, 1.0);
  if (clamped < 0.25) { return mix(vec3f(0.13, 0.22, 0.55), vec3f(0.06, 0.62, 0.80), clamped * 4.0); }
  if (clamped < 0.5) { return mix(vec3f(0.06, 0.62, 0.80), vec3f(0.22, 0.75, 0.34), (clamped - 0.25) * 4.0); }
  if (clamped < 0.75) { return mix(vec3f(0.22, 0.75, 0.34), vec3f(0.98, 0.82, 0.20), (clamped - 0.5) * 4.0); }
  return mix(vec3f(0.98, 0.82, 0.20), vec3f(0.90, 0.22, 0.15), (clamped - 0.75) * 4.0);
}

struct RepresentedCell {
  lower: vec3f,
  upper: vec3f,
}

fn representedCell(cell: vec3i, dims: vec3i, fineOrigin:vec3i,
  boundsMin: vec3f, size: vec3f, adaptiveGrid: bool, tallGrid: bool) -> RepresentedCell {
  var lower = cell;
  var upper = cell + vec3i(1);
  if (sliceLsvP.global.x == 2u && umPresentationEnabled()) {
    // A cell with nothing stored has no owner: it represents itself.
    let owner = umOwnerAt(cell);
    if (owner.width != 0u) { lower = vec3i(umOrigin(owner)); upper = lower + vec3i(i32(owner.width)); }
  } else if (adaptiveGrid) {
    var owner=vec4i(0,0,0,1);
    owner=adaptiveCellOriginScale(adaptiveCellKey(cell,dims));
    lower = owner.xyz;
    upper = lower + vec3i(owner.w);
  } else if (tallGrid) {
    let base = i32(round(textureLoad(tallCellBases, cell.xz, 0).x));
    if (cell.y < base) {
      lower.y = 0;
      upper.y = base;
    }
  }
  let cellSize = size / vec3f(dims);
  return RepresentedCell(boundsMin + vec3f(lower-fineOrigin) * cellSize,
    boundsMin + vec3f(upper-fineOrigin) * cellSize);
}

fn bodySignedDistance(point: vec3f, body: BodyGPU) -> f32 {
  let local = quatInverseRotate(body.orientation, point - body.positionRadius.xyz);
  let shape = i32(round(body.halfSizeShape.w));
  if (shape == 0) { return length(local) - body.halfSizeShape.x; }
  if (shape == 1) {
    let q = abs(local) - body.halfSizeShape.xyz;
    return length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
  }
  if (shape == 2) {
    let axisPoint = vec3f(0.0, clamp(local.y, -body.halfSizeShape.y, body.halfSizeShape.y), 0.0);
    return length(local - axisPoint) - body.halfSizeShape.x;
  }
  let q = vec2f(length(local.xz) - body.halfSizeShape.x, abs(local.y) - body.halfSizeShape.y);
  return length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0);
}

struct GridBodySample {
  occupied: bool,
  selected: f32,
}

fn gridBodySample(cellBounds: RepresentedCell) -> GridBodySample {
  let center = (cellBounds.lower + cellBounds.upper) * 0.5;
  let cellRadius = length((cellBounds.upper - cellBounds.lower) * 0.5);
  var nearest = 1e20;
  var result = GridBodySample(false, 0.0);
  let bodyCount = u32(round(u.options.z));
  for (var index = 0u; index < ${GPU_RIGID_BODY_CAPACITY}u; index += 1u) {
    if (index >= bodyCount) { break; }
    // A represented cell is solid when its circumscribed volume reaches the
    // analytic primitive. This conservative voxelization keeps small bodies
    // visible and, for adaptive grids, fills the complete quadtree leaf rather
    // than leaking the hidden dense backing-grid resolution into the view.
    if(bodies[index].colorSelected.w<0.0){continue;}
    let closest = clamp(bodies[index].positionRadius.xyz, cellBounds.lower, cellBounds.upper);
    let sphereDistance = length(closest - bodies[index].positionRadius.xyz) - bodies[index].positionRadius.w;
    let shapeDistance = bodySignedDistance(center, bodies[index]) - cellRadius;
    let distance = max(sphereDistance, shapeDistance);
    if (distance <= cellRadius && distance < nearest) {
      nearest = distance;
      result = GridBodySample(true, bodies[index].colorSelected.w);
    }
  }
  return result;
}

struct GridSample {
  color: vec3f,
  alpha: f32,
  // The part of alpha the structural lattice contributes: the grid lines of
  // the structure view, and boundary accents. It travels separately because
  // the slice path thins the fill and must not thin this.
  lattice: f32,
  solid: bool,
}

// A grid line painted from the distance to the cell edge, in pixels. The
// feather is fixed at half a pixel either side of the nominal width so the
// line keeps a solid core rather than being entirely antialiasing, which is
// what a hairline becomes as soon as the camera pulls back.
fn gridLinePaint(distancePixels: f32, halfWidth: f32) -> f32 {
  return 1.0 - smoothstep(halfWidth - 0.5, halfWidth + 0.5, distancePixels);
}

// Pixel distance from a slice point to the outline the plane cuts through the
// cell box [low, high); far away where the plane misses the box. The plane
// point and derivative are in the slice's first/second-axis cell units.
fn sliceBoxEdgePixels(planePoint: vec2f, derivative: vec2f, cell: vec3i,
  low: vec3i, high: vec3i, firstAxis: i32, secondAxis: i32) -> f32 {
  let normalAxis = 3 - firstAxis - secondAxis;
  if (cell[normalAxis] < low[normalAxis] || cell[normalAxis] >= high[normalAxis]) { return 1e6; }
  let lower = vec2f(f32(low[firstAxis]), f32(low[secondAxis]));
  let upper = vec2f(f32(high[firstAxis]), f32(high[secondAxis]));
  let outside = max(max(lower - planePoint, planePoint - upper), vec2f(0.0)) / derivative;
  let inside = min(planePoint - lower, upper - planePoint) / derivative;
  return select(min(inside.x, inside.y), length(outside), any(outside > vec2f(0.0)));
}

// The slice's pixel footprint from view DEPTH rather than ray length. Depth
// is affine across the plane, so stripes phased by it stay straight; the ray
// length grows toward the frame edge and bent them into arcs. Set per fragment.
var<private> sliceHatchFootprint: f32;

// Screen-sized diagonal stripes, 9 px apart and anchored to the plane, for a
// mark that must not be read as a value on the view's own colour scale.
fn sliceScreenHatch(samplePosition: vec2f, derivative: vec2f, footprint: f32) -> f32 {
  let steady = derivative * select(1.0, sliceHatchFootprint / footprint, sliceHatchFootprint > 0.0);
  let stripePosition = (samplePosition.x / steady.x
    + samplePosition.y / steady.y) / 9.0;
  let stripeDistance = min(fract(stripePosition), 1.0 - fract(stripePosition)) * 9.0;
  return 1.0 - smoothstep(0.6, 1.35, stripeDistance);
}

// The level set's zero contour, about a pixel wide; zero where no phi is published.
fn sliceZeroContour(position: vec3f, derivative: vec2f) -> f32 {
  let phi = sliceLevelSetPhi(position);
  let pixelFine = max(derivative.x, derivative.y);
  return select(0.0, 1.0 - smoothstep(0.5 * pixelFine, 1.4 * pixelFine, abs(phi.x)), phi.y > 0.0);
}

// displayColor tonemaps by c/(c+1) before gamma-encoding, so a gradient
// authored in linear light lands wherever that compression puts it, and its
// bright half collapses into one colour. A ramp whose whole job is to keep
// decades apart cannot afford that, so the density ramp is authored in
// display space — the literals below are the pixels — and inverted back
// through the tonemap here.
fn sceneColor(display: vec3f) -> vec3f {
  let mapped = pow(clamp(display, vec3f(0.0), vec3f(0.94)), vec3f(2.2));
  return mapped / (vec3f(1.0) - mapped);
}

${fractionViewShaderConstants}
${methodViewShaderConstants}
${fractionReadoutShaderLibrary}
// Below this the surface-density view stops claiming to resolve and draws
// vacuum. It is the bottom of the residue band the transport actually
// produces, six decades under a full cell — the same floor the conservative
// fraction view uses, because it is the same statement about the same
// transport.
const DENSITY_FLOOR: f32 = FRACTION_FLOOR;

// h velocity components (0-3) the surface advection sampled at a cell: all
// three in h bulk tiles; none in 4h bulk tiles, whose surface samples the 4h
// velocity (the h surface velocity extension is retired).
fn umSurfaceVelocityComponents(stage:u32,cell:vec3i)->u32{
  return select(0u,3u,umStageTileWidth(stage,UM_STAGE_TRANSPORT,cell/4)==1u);
}

// Distance to a box edge (two nearby faces), rather than an extruded
// slice line. The third coordinate must remain inside the box.
fn volumeBoxEdgePixels(point:vec3f,lower:vec3f,upper:vec3f,pixel:vec3f)->f32{
  let d=abs(min(point-lower,upper-point))/max(pixel,vec3f(1e-5));
  let edge=min(max(d.x,d.y),min(max(d.y,d.z),max(d.z,d.x)));
  let outside=max(max(lower-point,point-upper),vec3f(0.0))/max(pixel,vec3f(1e-5));
  return max(edge,max(outside.x,max(outside.y,outside.z)));
}

fn gridSample(point: vec3f, boundsMin: vec3f, size: vec3f, fineOrigin:vec3i,
  dims:vec3i, axis: i32, footprint: f32) -> GridSample {
  let local3 = clamp((point - boundsMin) / size, vec3f(0.0), vec3f(0.99999)) * vec3f(dims);
  let localCell=clamp(vec3i(floor(local3)),vec3i(0),dims-vec3i(1));
  let cell=fineOrigin+localCell;let fineMaximum=fineOrigin+dims;
  var samplePosition = local3.xy;
  var cellPerPixel = vec2f(footprint * f32(dims.x) / size.x, footprint * f32(dims.y) / size.y);
  var firstPlaneAxis = 0;
  var secondPlaneAxis = 1;
  if (axis == 2) {
    samplePosition.x = local3.z;
    cellPerPixel.x = footprint * f32(dims.z) / size.z;
    firstPlaneAxis = 2;
  } else if (axis == 3) {
    samplePosition = local3.xz;
    cellPerPixel = vec2f(footprint * f32(dims.x) / size.x, footprint * f32(dims.z) / size.z);
    secondPlaneAxis = 2;
  }
  let derivative = max(cellPerPixel, vec2f(1e-5));
  let pixelsPerCell = 1.0 / max(derivative.x, derivative.y);
  let adaptiveGrid = u.debug.z > 0.5;
  let fieldMode = select(i32(round(u.debug.w)),layerMode,layers.control.x>0.5);
  // Pages describe allocation, even where no fine field exists. Read them
  // before any field/ownership lookup so absent pages cannot alias a sentinel.
  if(fieldMode==27){
    if(!domainPagesValid()){return GridSample(vec3f(0),0.0,0.0,false);}
    let pagePoint=(point-domainPageFrameOrigin())/domainPageCellSize();
    let state=domainPageAt(vec3i(floor(pagePoint)));
    if(state==0u){return GridSample(vec3f(0),0.0,0.0,false);}
    let edge=f32(viewRecords[u32(layers.control.w)]);
    let plane=vec2f(pagePoint[firstPlaneAxis],pagePoint[secondPlaneAxis]);
    let fraction=fract(plane/edge);
    let distances=min(fraction,1.0-fraction)*edge/derivative;
    let line=gridLinePaint(min(distances.x,distances.y),1.25);
    let color=domainPageColor(state);
    return GridSample(sceneColor(mix(color*0.75,color,line)),mix(0.28,0.95,line),line,state==2u);
  }
  // Work heat reads the same page records, then the region's copied tier.
  if(fieldMode==30){
    if(!domainPagesValid()){return GridSample(vec3f(0),0.0,0.0,false);}
    let pagePoint=(point-domainPageFrameOrigin())/domainPageCellSize();
    let half=0.5*f32(viewRecords[u32(layers.control.w)]);
    let tier=domainHeatTier(vec3i(floor(pagePoint/half)));
    if(tier>2u){return GridSample(vec3f(0),0.0,0.0,false);}
    let plane=vec2f(pagePoint[firstPlaneAxis],pagePoint[secondPlaneAxis]);
    let fraction=fract(plane/half);
    let distances=min(fraction,1.0-fraction)*half/derivative;
    let line=gridLinePaint(min(distances.x,distances.y),1.25);
    let color=domainHeatColor(tier);
    let fill=array<f32,3>(0.22,0.42,0.6)[tier];
    // The region's resolution label, in its rectangle's top-left corner.
    let normal=3-firstPlaneAxis-secondPlaneAxis;
    let eye=u.cameraPosition.xyz;let ahead=normalize(u.cameraTarget.xyz-eye);
    let side=cameraRightDirection(ahead);
    let pixel=overlayFramebufferPixel(point,eye,ahead,side,normalize(cross(side,ahead))).xy;
    let label=domainHeatLabel(vec3i(floor(pagePoint/half)),tier,pixel,normal,point[normal]);
    let mark=max(label.x,label.y)*label.z;
    let paint=mix(mix(color*0.75,color,line),select(DOMAIN_HEAT_CASING,domainHeatInk(tier),label.x>0.5),mark);
    return GridSample(sceneColor(paint),max(mix(fill,0.95,line),mark),max(line,mark),false);
  }
  // Structure is the one view whose subject is the lattice, so it holds its
  // lines further into the distance than the field views, where the grid is
  // only a reference frame and a bolder one would eat the content.
  let structureView = fieldMode == 0;
  // The represented cell. Mixed Uniform owns h or 4h cells per 4^3 tile,
  // and each layer draws the cells of the stage that computed it: pressure
  // on the layout the last solve ran on (the stage grids' snapshot),
  // the level set and the surface velocity on the h lattice every vertex
  // lives on, and everything transported on the live bulk ownership the
  // fields are stored in. Everywhere else the represented cell is the fine cell.
  let mixedLattice = sliceLsvP.global.x == 2u && umPresentationEnabled();
  // A cell of a page the live page table gives no block (AIR or SOLID) has
  // no lattice and no field: only the pages layer draws there.
  let unstored = mixedLattice && !umCellPresent(cell);
  if (unstored && fieldMode != 27) { return GridSample(vec3f(0.0), 0.0, 0.0, false); }
  let stage = select(0xffffffffu, umStageBase(), mixedLattice);
  let pressureGrid = mixedLattice && stage != 0xffffffffu && fieldMode == 5;
  let hGrid = mixedLattice && fieldMode == 3;
  let planePoint = samplePosition + vec2f(f32(fineOrigin[firstPlaneAxis]), f32(fineOrigin[secondPlaneAxis]));
  var latticePosition3 = fract(local3);
  var latticeFraction = fract(samplePosition);
  var latticeWidth = 1.0;
  if (mixedLattice && !hGrid && !unstored) {
    var owner = umOwnerAt(cell);
    if (pressureGrid) { owner = umStageOwner(stage, UM_STAGE_PRESSURE, cell); }
    let ownerOrigin = vec3f(umOrigin(owner));
    latticeWidth = f32(max(owner.width, 1u));
    latticePosition3=clamp((vec3f(cell-localCell)+local3-ownerOrigin)/latticeWidth,vec3f(0),vec3f(1));
    latticeFraction = clamp((planePoint - vec2f(ownerOrigin[firstPlaneAxis], ownerOrigin[secondPlaneAxis])) / latticeWidth,
      vec2f(0.0), vec2f(1.0));
  }
  var latticeDerivative3=max(vec3f(footprint)*vec3f(dims)/size/latticeWidth,vec3f(1e-5));
  let latticeDerivative = derivative / latticeWidth;
  let pixelsPerLatticeCell = pixelsPerCell * latticeWidth;
  let dotFade = smoothstep(9.0, 18.0, pixelsPerLatticeCell);
  // Resolution seams are tile faces, not every coarse cell edge: compare the
  // layer's own tile widths on both sides of the tile. Bulk seams are orange,
  // pressure seams lilac, so the two read apart when both layers are on.
  let seamLayer = fieldMode == 0 || fieldMode == 10 || fieldMode == 21 || pressureGrid;
  var resolutionSeam = 0.0;
  var resolutionSeamCasing = 0.0;
  var relaidOut = false;
  var relayoutColor = vec3f(3.0, 1.35, 0.12);
  if (mixedLattice && seamLayer) {
    let tile = vec3i(cell) / 4;
    let tileStage = select(UM_STAGE_TRANSPORT, UM_STAGE_PRESSURE, pressureGrid);
    var width = umTileWidth(umTileAt(vec3u(tile)));
    if (pressureGrid) { width = umStageTileWidth(stage, tileStage, tile); }
    // The census may re-lay out bulk tiles between the transport that wrote
    // the fields and this draw; the fields were remapped onto the live tiles.
    relaidOut = structureView && stage != 0xffffffffu && umStageTileWidth(stage, UM_STAGE_TRANSPORT, tile) != width;
    // A GPU relayout runs at the frame head, before transport: compare with
    // the tiles the frame started from instead (orange refined, blue coarsened).
    let previous = select(0u, umStagePreviousWidth(stage, tile), structureView);
    if (previous != 0u && previous != width) {
      relaidOut = true;
      relayoutColor = select(sceneColor(LP_coarsened), relayoutColor, width < previous);
    }
    let tileFraction = fract(planePoint / 4.0);
    let seamWidth = select(0.9, 1.25, structureView);
    for (var planeAxis = 0u; planeAxis < 2u; planeAxis++) {
      let worldAxis = u32(select(firstPlaneAxis, secondPlaneAxis, planeAxis == 1u));
      for (var side = 0u; side < 2u; side++) {
        var neighbor = tile;
        neighbor[worldAxis] += select(-1, 1, side == 1u);
        if (!umTilePresent(neighbor)) { continue; }
        var neighborWidth = umTileWidth(umTileAt(vec3u(neighbor)));
        if (pressureGrid) { neighborWidth = umStageTileWidth(stage, tileStage, neighbor); }
        if (neighborWidth == width) { continue; }
        let distance = select(tileFraction[planeAxis], 1.0 - tileFraction[planeAxis], side == 1u)
          * 4.0 / derivative[planeAxis];
        resolutionSeam = max(resolutionSeam, gridLinePaint(distance, seamWidth));
        resolutionSeamCasing = max(resolutionSeamCasing, gridLinePaint(distance, 2.0 * seamWidth));
      }
    }
  }
  let seamColor = select(vec3f(3.0, 1.35, 0.12), vec3f(1.7, 1.15, 3.0), pressureGrid);
  // Each field is sampled at exactly one site, and only for the modes that
  // read it. Metal inlines every call, and the mixed-ownership samplers are
  // large: repeating a sample per branch made this pipeline too big to
  // compile, so the overlay never appeared.
  let wetSample = fluidSample(cell) > 0.5;
  var cellPhi = 0.0;
  if (fieldMode == 3 || fieldMode == 5 || fieldMode == 24) { cellPhi = levelSetSample(cell); }
  var zeroContour = 0.0;
  if ((fieldMode >= 21 && fieldMode <= 24) || fieldMode == 27) {
    zeroContour = sliceZeroContour(vec3f(fineOrigin) + local3, derivative);
  }
  var cellVelocity = vec3f(0.0);
  if (fieldMode == 1 || fieldMode == 2 || fieldMode == 26) { cellVelocity = velocitySample(cell); }
  var cellFill = vec2f(0.0);
  if (fieldMode == 21) { cellFill = sliceVolumeFill(cell); }
  var cellDensity = 0.0;
  if (fieldMode == 10 || (fieldMode == 21 && layers.control.x > 0.5)) { cellDensity = densitySample(cell); }
  let lineFade = select(smoothstep(2.5, 6.0, pixelsPerLatticeCell),
    smoothstep(1.8, 4.2, pixelsPerLatticeCell), structureView);
  // Half-width of a grid line in pixels, clamped so a line never takes more
  // than about two fifths of the cell it bounds. A fixed pixel width is what
  // carries the lattice to a distant camera; the clamp is what stops it
  // closing into a flat wash once the cells are themselves a few pixels wide.
  let lineHalfWidth = min(select(0.8, 1.5, structureView),
    max(pixelsPerLatticeCell * 0.2, 0.32));
  let tallGrid = u.gridInfo.w > 1.5 && u.gridInfo.w < 2.5;
  let octreeGrid = u.gridInfo.w > 2.5;
  var base = 0.0;
  if (tallGrid) { base = round(textureLoad(tallCellBases, cell.xz, 0).x); }
  let stored = vec3i(textureDimensions(fluidField));
  let bandLayers = select(dims.y, stored.y - 2, tallGrid);
  let bandTop = min(i32(base) + bandLayers, dims.y);
  let firstGridLine = gridLinePaint((0.5 - abs(latticeFraction.x - 0.5)) / latticeDerivative.x, lineHalfWidth);
  let secondGridLine = gridLinePaint((0.5 - abs(latticeFraction.y - 0.5)) / latticeDerivative.y, lineHalfWidth);
  var fill = vec3f(0.0);
  var alpha = 0.0;
  var line = 0.0;
  // How loudly the structural lattice draws. Views whose subject is a field
  // value turn it down: the grid is their reference frame, not their content.
  var lineStrength = 1.0;
  var sampleDot = 0.0;
  var opticalBoundary = 0.0;
  var liquidContour = 0.0;
  var excessHatch = 0.0;
  // A method view's own structure — the 4^3 tile lattice, the solve window —
  // cased like the structure view's lattice, and a second line in the view's
  // accent colour drawn over it.
  var viewBoundary = 0.0;
  // A dark casing wider than viewBoundary's light core, for an outline that
  // has to read on the pale studio ground as well as over water.
  var viewCasing = 0.0;
  var viewAccent = 0.0;
  var viewAccentColor = vec3f(0.0);
  if (adaptiveGrid) {
    // The simulation transports its fields on a dense cubic backing texture,
    // but pressure is represented by adaptive quadtree/tall cells. The id
    // texture maps each backing voxel to that represented cell. Only an id
    // transition is a real grid edge; the hidden fine-grid boundaries must
    // not appear in this scientific overlay.
    let own = adaptiveCellKey(cell, dims);
    var lowerFirst = cell;
    var upperFirst = cell;
    lowerFirst[firstPlaneAxis] -= 1;
    upperFirst[firstPlaneAxis] += 1;
    var lowerFirstEdge = cell[firstPlaneAxis] == fineOrigin[firstPlaneAxis];
    var upperFirstEdge = cell[firstPlaneAxis] == fineMaximum[firstPlaneAxis] - 1;
    if (!lowerFirstEdge) { lowerFirstEdge = any(adaptiveCellKey(lowerFirst, dims) != own); }
    if (!upperFirstEdge) { upperFirstEdge = any(adaptiveCellKey(upperFirst, dims) != own); }
    var lowerSecond = cell;
    var upperSecond = cell;
    lowerSecond[secondPlaneAxis] -= 1;
    upperSecond[secondPlaneAxis] += 1;
    var lowerSecondEdge = cell[secondPlaneAxis] == fineOrigin[secondPlaneAxis];
    var upperSecondEdge = cell[secondPlaneAxis] == fineMaximum[secondPlaneAxis] - 1;
    if (!lowerSecondEdge) { lowerSecondEdge = any(adaptiveCellKey(lowerSecond, dims) != own); }
    if (!upperSecondEdge) { upperSecondEdge = any(adaptiveCellKey(upperSecond, dims) != own); }
    let firstFraction = fract(samplePosition.x);
    let secondFraction = fract(samplePosition.y);
    let firstDistance = min(select(1e6, firstFraction / derivative.x, lowerFirstEdge), select(1e6, (1.0 - firstFraction) / derivative.x, upperFirstEdge));
    let secondDistance = min(select(1e6, secondFraction / derivative.y, lowerSecondEdge), select(1e6, (1.0 - secondFraction) / derivative.y, upperSecondEdge));
    line = gridLinePaint(min(firstDistance, secondDistance), lineHalfWidth);
    var below = cell;
    var above = cell;
    below.y -= 1;
    above.y += 1;
    var lowerYEdge = cell.y == fineOrigin.y;
    var upperYEdge = cell.y == fineMaximum.y - 1;
    if (!lowerYEdge) { lowerYEdge = any(adaptiveCellKey(below, dims) != own); }
    if (!upperYEdge) { upperYEdge = any(adaptiveCellKey(above, dims) != own); }
    let isTall = !lowerYEdge || !upperYEdge;
    let wet = wetSample;
    fill = select(select(vec3f(0.85, 0.91, 0.89), vec3f(0.20, 0.50, 0.74), wet), select(vec3f(0.10, 0.23, 0.22), vec3f(0.03, 0.52, 0.47), wet), isTall);
    // The octree deliberately refines several dry cells around phi=0. Filling
    // those cells makes the valid air-side refinement band read as a milky
    // slab. Keep all octree air outline-only while preserving filled liquid
    // leaves and the existing quadtree/tall-cell presentation.
    let dryAlpha = select(select(0.05, 0.02, isTall), 0.0, octreeGrid);
    let wetAlpha = select(0.34, 0.50, isTall);
    alpha = select(dryAlpha, wetAlpha, wet);
  } else if (axis == 3) {
    let wet = wetSample;
    if (cell.y < i32(base)) {
      fill = select(vec3f(0.10, 0.23, 0.22), vec3f(0.03, 0.52, 0.47), wet);
      alpha = select(0.24, 0.50, wet);
    } else if (cell.y < bandTop) {
      fill = select(vec3f(0.85, 0.91, 0.89), vec3f(0.20, 0.50, 0.74), wet);
      alpha = select(0.11, 0.34, wet);
      let distance = length(latticeFraction - vec2f(0.5));
      sampleDot = (1.0 - smoothstep(0.17, 0.17 + max(latticeDerivative.x, latticeDerivative.y) * 1.6, distance)) * dotFade;
    } else {
      let stripe = smoothstep(0.38, 0.5, abs(fract((samplePosition.x + samplePosition.y) * 0.25) - 0.5));
      fill = vec3f(0.62, 0.24, 0.22);
      alpha = 0.05 + 0.07 * stripe;
    }
    line = max(firstGridLine, secondGridLine);
  } else if (cell.y < i32(base)) {
    let wet = wetSample;
    fill = select(vec3f(0.10, 0.23, 0.22), vec3f(0.03, 0.52, 0.47), wet);
    alpha = select(0.24, 0.50, wet);
    let baseEdge = gridLinePaint(min(samplePosition.y, abs(base - samplePosition.y)) / derivative.y, lineHalfWidth);
    line = max(firstGridLine * lineFade * 0.45, baseEdge);
    let dy = min(abs(samplePosition.y - 0.5), abs(samplePosition.y - (base - 0.5)));
    let distance = length(vec2f(fract(samplePosition.x) - 0.5, dy));
    sampleDot = (1.0 - smoothstep(0.17, 0.17 + max(derivative.x, derivative.y) * 1.6, distance)) * dotFade;
  } else if (cell.y < bandTop) {
    let wet = wetSample;
    fill = select(vec3f(0.85, 0.91, 0.89), vec3f(0.20, 0.50, 0.74), wet);
    alpha = select(0.11, 0.34, wet);
    line = max(firstGridLine, secondGridLine);
    let distance = length(latticeFraction - vec2f(0.5));
    sampleDot = (1.0 - smoothstep(0.17, 0.17 + max(latticeDerivative.x, latticeDerivative.y) * 1.6, distance)) * dotFade;
  } else {
    let stripe = smoothstep(0.38, 0.5, abs(fract((samplePosition.x + samplePosition.y) * 0.25) - 0.5));
    fill = vec3f(0.62, 0.24, 0.22);
    alpha = 0.05 + 0.07 * stripe;
    line = firstGridLine * 0.35;
  }
  // Field modes recolor represented cells from the live velocity texture;
  // structural lines, sample dots, the above-band hatch, and rigid-body
  // occupancy all stay so the heatmap keeps its spatial reference frame.
  if (fieldMode > 0 && (adaptiveGrid || cell.y < bandTop)) {
    let velocity = cellVelocity;
    let wet = wetSample;
    if (fieldMode == 1) {
      // Per-cell component CFL at the solver's substep dt: the quantity whose
      // global maximum picks the substep count (substeps = ceil(maxCfl / 2)).
      let h = size / vec3f(dims);
      let dt = max(u.environment.y, 1e-6);
      let cfl = max(abs(velocity.x) * dt / h.x, max(abs(velocity.y) * dt / h.y, abs(velocity.z) * dt / h.z));
      // log2 ramp: cfl 1 -> 0.32, 2 -> 0.5, 4 -> 0.73, 8+ -> 1.
      fill = heatColor(log2(1.0 + cfl) / log2(9.0));
      alpha = select(select(0.30, 0.72, wet), 0.92, cfl > 1.0);
    } else if (fieldMode == 2) {
      let speed = length(velocity);
      fill = heatColor(speed / max(u.environment.z, 1e-4));
      alpha = select(0.30, 0.85, wet);
    } else if (fieldMode == 3) {
      let phi = cellPhi; let h = min(size.x / f32(dims.x), min(size.y / f32(dims.y), size.z / f32(dims.z)));
      let resident=phi<1e19;let signed=clamp(select(4.0*h,phi,resident)/max(4.0*h,1e-6),-1.0,1.0);
      fill = select(mix(vec3f(0.96, 0.96, 0.90), vec3f(0.93, 0.47, 0.16), signed), mix(vec3f(0.96, 0.96, 0.90), vec3f(0.10, 0.45, 0.92), -signed), signed < 0.0);
      alpha = select(0.10,0.80,resident);line=max(line,select(0.0,1.0-smoothstep(0.04*h,0.22*h,abs(phi)),resident));
    } else if (fieldMode == 4) {
      let divergence = divergenceSample(cell); let scaled = clamp(divergence * max(u.environment.y, 1e-6), -1.0, 1.0);
      fill = select(mix(vec3f(0.96), vec3f(0.88, 0.10, 0.08), scaled), mix(vec3f(0.96), vec3f(0.08, 0.28, 0.88), -scaled), scaled < 0.0);
      alpha = select(0.28, 0.92, wet || abs(scaled) > 0.05);
    } else if (fieldMode == 5) {
      let pressure = mappedPressureSample(cell, cellPhi); let scale = max(1.0, 10000.0 * u.container.y);
      fill = heatColor(clamp(0.5 + 0.5 * pressure / scale, 0.0, 1.0)); alpha = select(0.22, 0.88, wet);
    } else if (fieldMode == 6) {
      let unrepresented = adaptiveGrid && wet && !hasLiquidPressureDof(cell);
      fill = select(select(vec3f(0.12, 0.20, 0.22), vec3f(0.08, 0.62, 0.50), wet), vec3f(1.0, 0.02, 0.01), unrepresented);
      alpha = select(select(0.10, 0.70, wet), 0.98, unrepresented);
    } else if (fieldMode == 7 && u.environment.w > 0.5) {
      let shape = adaptiveCellVerticalShape(cell, dims);
      let opticalCube = shape.y - shape.x == 1;
      // Gold/cyan is retained cubic optical storage; blue-grey is the merged
      // tall-cell interior. The palette stays categorical so fixed/adaptive
      // A/B runs remain legible even when their layer depths are close.
      fill = select(vec3f(0.15, 0.23, 0.35), select(vec3f(0.40, 0.80, 0.86), vec3f(0.96, 0.68, 0.10), wet), opticalCube);
      alpha = select(select(0.24, 0.70, wet), select(0.56, 0.92, wet), opticalCube);
      // Mark the lowest transition from a tall pressure cell into the cubic
      // optical layer. Coarse cubes span several backing voxels, so only the
      // represented cell's true lower edge receives the accent.
      var belowIsTall = false;
      if (opticalCube && shape.x > 0 && cell.y == shape.x) {
        belowIsTall = !isOpticalCube(vec3i(cell.x, shape.x - 1, cell.z), dims);
      }
      let verticalFraction = fract(samplePosition.y);
      opticalBoundary = select(0.0, 1.0 - smoothstep(0.35, 1.6, verticalFraction / derivative.y), belowIsTall && axis != 3);
    } else if (fieldMode == 8) {
      // Octree materialization bitcasts |u_after-u_before| into the unused
      // second pressure-ownership lane. A dark internal coarse leaf is a
      // pressure-space coverage alarm; the affine prolongation should make
      // hydrostatic and other smooth modes visible throughout the leaf.
      let pressureUpdate = bitcast<f32>(textureLoad(pressureSamples, cell, 0).y);
      fill = heatColor(pressureUpdate / max(u.environment.z, 0.05));
      alpha = select(0.25, 0.92, wet || pressureUpdate > 1e-5);
    } else if (fieldMode == 9 && adaptiveGrid) {
      let shape = adaptiveCellVerticalShape(cell, dims);
      let horizontalSize = max(1, shape.z);
      let verticalSize = max(1, shape.y - shape.x);
      let representedSize = max(horizontalSize, verticalSize);
      // Normalize to this solver's live hierarchy rather than a hard-coded
      // size-32 tree. For the default octree, size 8 is therefore genuinely
      // blue instead of remaining cyan simply because size 32 is unavailable.
      let maximumRepresentedSize = max(2.0, u.options.w);
      let level = clamp(log2(f32(representedSize)) / log2(maximumRepresentedSize), 0.0, 1.0);
      // The pressure hierarchy is cyan-to-blue. Pink is reserved for the
      // physically finer sparse surface field, avoiding the false impression
      // that every finest pressure leaf is a separate surface resolution.
      let fineColor = vec3f(0.22, 0.68, 0.74);
      let middleColor = vec3f(0.22, 0.68, 0.74);
      let coarseColor = vec3f(0.08, 0.18, 0.48);
      fill = select(mix(middleColor, coarseColor, (level - 0.5) * 2.0), mix(fineColor, middleColor, level * 2.0), level < 0.5);
      alpha = 0.88;
    } else if (fieldMode == 21) {
      // The volume field fills complete represented cells; phi is a separate
      // contour so disagreement remains visible, as in the 2-D advance lab.
      let volume = cellFill;
      let fraction = clamp(volume.x, 0.0, 1.0);
      let ground = sceneColor(FRACTION_EMPTY_DISPLAY);
      let water = sceneColor(FRACTION_LIQUID_DISPLAY);
      fill = mix(ground, water, fraction);
      alpha = select(0.0, 0.94, volume.y > 0.0);
      sampleDot = 0.0;
      lineStrength = 0.55;
      liquidContour = zeroContour;
      // Screen-sized diagonal stripes identify V > K without changing the
      // liquid colour scale. No density threshold is used to classify phi.
      excessHatch = select(0.0, sliceScreenHatch(samplePosition, derivative, footprint),
        volume.y > 0.0 && volume.x > FRACTION_OVERFULL);
    } else if (fieldMode == 22) {
      // One class per 4^3 tile, from the step just taken. Far air keeps only
      // the tile lattice: it is the part of the domain the view is about
      // being able to see through.
      let tileClass = tileClassAt(cell, dims);
      let fine = (tileClass & TILE_CLASS_FINE) != 0u;
      let shell = (tileClass & TILE_CLASS_SHELL) != 0u;
      fill = sceneColor(select(SHELL_TILE_DISPLAY, FINE_TILE_DISPLAY, fine));
      alpha = select(select(0.0, 0.30, shell), 0.66, fine);
      sampleDot = 0.0;
      // The finest lattice is drawn only where the sampler reads it. Outside a
      // fine tile the tile itself is the cell, so its boundary is the grid.
      // Mixed ownership draws its own cells instead: 4x4 in h tiles and none
      // in a 4h tile, which is one cell.
      lineStrength = select(select(0.0, 0.4, fine), select(0.0, 0.4, latticeWidth < 4.0), mixedLattice);
      // The tile lattice is the subject, cased like the structure view's cell
      // lattice. It holds until a tile is a few pixels across rather than a
      // cell, since that is the scale it is read at. Far air draws it quieter,
      // so the edge of the fine region is the line that reads first.
      let tileFraction = fract(samplePosition * 0.25);
      var tileDistance = min(min(tileFraction.x, 1.0 - tileFraction.x) * 4.0 / derivative.x,
        min(tileFraction.y, 1.0 - tileFraction.y) * 4.0 / derivative.y);
      if(layerVolume){tileDistance=volumeBoxEdgePixels(fract((vec3f(fineOrigin)+local3)/4.0),vec3f(0),vec3f(1),vec3f(footprint)*vec3f(dims)/size/4.0);}
      viewBoundary = gridLinePaint(tileDistance, 1.0) * smoothstep(4.0, 9.0, 4.0 * pixelsPerCell)
        * select(0.75, 1.0, fine || shell);
      // The level set locates the liquid the classes were seeded from.
      liquidContour = zeroContour;
    } else if (fieldMode == 23) {
      // Where the step ran. Cells the launch never reached are the point of
      // the window, so they are veiled; the window itself stays clear over
      // the liquid it was built around.
      let window = solveWindowView(dims);
      let inWindow = all(cell >= window.minimum) && all(cell < window.maximum);
      let launched = all(cell >= window.minimum) && all(cell < window.launched);
      let hatch = sliceScreenHatch(samplePosition, derivative, footprint);
      fill = select(select(sceneColor(WINDOW_OUTSIDE_DISPLAY), sceneColor(WINDOW_LAG_DISPLAY), launched),
        sceneColor(WINDOW_CLIPPED_DISPLAY), inWindow && !launched);
      alpha = select(select(0.62, max(0.14, 0.85 * hatch), launched),
        select(0.0, 0.8, !launched), inWindow);
      sampleDot = 0.0;
      // The finest lattice is drawn only where the step touched it.
      lineStrength = select(0.0, 0.3, inWindow && launched);
      let planePoint = samplePosition + vec2f(f32(fineOrigin[firstPlaneAxis]), f32(fineOrigin[secondPlaneAxis]));
      var windowEdge = sliceBoxEdgePixels(planePoint, derivative, cell,
        window.minimum, window.maximum, firstPlaneAxis, secondPlaneAxis);
      if(layerVolume){windowEdge=volumeBoxEdgePixels(vec3f(fineOrigin)+local3,vec3f(window.minimum),vec3f(window.maximum),vec3f(footprint)*vec3f(dims)/size);}
      viewBoundary = gridLinePaint(windowEdge, 1.5);
      viewCasing = gridLinePaint(windowEdge, 2.5);
      // This step's own box, narrower and on top: where it meets the window
      // the cased line carries its colour down the middle.
      viewAccent = gridLinePaint(sliceBoxEdgePixels(planePoint, derivative, cell,
        window.seedMinimum, window.seedMaximum, firstPlaneAxis, secondPlaneAxis), 0.75);
      if(layerVolume){viewAccent=gridLinePaint(volumeBoxEdgePixels(vec3f(fineOrigin)+local3,vec3f(window.seedMinimum),vec3f(window.seedMaximum),vec3f(footprint)*vec3f(dims)/size),0.75);}
      viewAccentColor = sceneColor(WINDOW_SEED_DISPLAY);
      liquidContour = zeroContour;
    } else if (fieldMode == 10) {
      // Chentanez--Mueller surface density rho: the mass a cell holds, in cell
      // volumes. Its two thresholds are physical rather than cosmetic, so they
      // get their own segments instead of one continuous ramp — rho > 0.5 is
      // what the projection calls liquid (pressureLiquid), and rho > 1 is the
      // excess Sec. 3.7 charges the divergence with removing. Sub-half mass is
      // therefore visible as its own phase rather than reading as air, which is
      // the whole point: it is carried by transport and ignored by pressure.
      let rho = cellDensity;
      // The sub-half phase is logarithmic because that is the shape of the
      // quantity. Transported residue lives across the decades between
      // DENSITY_FLOOR and about 1e-2, and a linear ramp over [0, 1/2] buries
      // every one of them in the bottom two percent: each residue cell then
      // draws the same near-black at the same near-zero alpha, which is the
      // one failure this view exists to prevent. Here a unit of the ramp is a
      // fixed number of decades, so the low end separates from itself.
      let dilute = clamp(log2(max(rho, DENSITY_FLOOR) / DENSITY_FLOOR) / log2(FRACTION_LIQUID_KNEE / DENSITY_FLOOR), 0.0, 1.0);
      let full = clamp((rho - FRACTION_LIQUID_KNEE) * 2.0, 0.0, 1.0);
      let excess = clamp((rho - 1.0) * 4.0, 0.0, 1.0);
      // Three ramps, each authored through sceneColor as the pixels it becomes.
      // The dilute phase runs violet → teal → green across its decades, in two
      // segments so neighbours separate by hue as well as by luminance; liquid
      // stays blue and overfull amber-to-red, at the same endpoints they have
      // always tonemapped to, now with evenly spaced interiors.
      let diluteColor = sceneColor(select(
        mix(vec3f(0.122, 0.620, 0.537), vec3f(0.431, 0.808, 0.345), (dilute - 0.5) * 2.0),
        mix(vec3f(0.275, 0.196, 0.494), vec3f(0.122, 0.620, 0.537), dilute * 2.0),
        dilute < 0.5));
      let liquidColor = sceneColor(mix(vec3f(0.251, 0.385, 0.640), vec3f(0.501, 0.646, 0.766), full));
      let excessColor = sceneColor(mix(vec3f(0.726, 0.673, 0.385), vec3f(0.802, 0.336, 0.251), excess));
      fill = select(select(diluteColor, liquidColor, rho > FRACTION_LIQUID_KNEE), excessColor, rho > 1.0);
      // The faintest resolved decade still arrives at half opacity. Slice
      // planes are thinned by SLICE_OPACITY on the way out, so the old 0.10
      // floor reached the frame at 0.06 — under what separates from the
      // background at all, whatever colour it was carrying.
      alpha = select(select(0.46 + 0.30 * dilute, 0.62 + 0.30 * full, rho > FRACTION_LIQUID_KNEE), 0.95, rho > 1.0);
      // An empty cell keeps only its grid lines. "Where is there any mass at
      // all" is the first question this view has to answer, and a floor of
      // tinted haze over vacuum is how that answer gets lost.
      alpha = select(alpha, 0.0, rho <= DENSITY_FLOOR);
      // The lattice recedes. At the pixels-per-cell this view is actually read
      // at, a full-strength line paints a third of every cell near-black, on
      // top of the mass it is only there to locate.
      lineStrength = 0.26;
      // Where cells are large enough on screen each one also fills to min(rho, 1)
      // of its own height, so the quantity is legible as a level without anyone
      // decoding a colour. A horizontal slice has no vertical extent to fill and
      // keeps the flat colour, as does any cell whose bar would come out under a
      // couple of pixels: a level that short is not readable as a level, and all
      // it would contribute is the dimming of the cell carrying it, which is
      // precisely the residue the ramp above just went to some trouble to show.
      if (axis != 3 && rho > DENSITY_FLOOR) {
        let barHeight = clamp(rho, 0.0, 1.0);
        let barFade = smoothstep(7.0, 14.0, pixelsPerLatticeCell) * smoothstep(0.5, 2.0, barHeight * pixelsPerLatticeCell);
        let below = 1.0 - smoothstep(-latticeDerivative.y, latticeDerivative.y, latticeFraction.y - barHeight);
        fill = mix(fill, mix(fill * 0.30, fill, below), barFade);
        alpha = mix(alpha, mix(alpha * 0.28, max(alpha, 0.88), below), barFade);
      }
      // Sample-centre dots are near-black at 0.92, and they arrive at exactly
      // the zoom that makes the dilute phase legible.
      sampleDot = 0.0;
    }
  }
  let cellBounds=representedCell(cell,dims,fineOrigin,boundsMin,size,adaptiveGrid,tallGrid);
  if(layerVolume && !mixedLattice && (adaptiveGrid || tallGrid)){
    let extent=max(cellBounds.upper-cellBounds.lower,vec3f(1e-9));
    latticePosition3=clamp((point-cellBounds.lower)/extent,vec3f(0),vec3f(1));
    latticeDerivative3=max(vec3f(footprint)/extent,vec3f(1e-5));
  }
  if (layers.control.x > 0.5) {
    // Atomic layers never inherit another view's grid, dots or contour.
    sampleDot=0.0; liquidContour=0.0;
    var scalar=0.0;
    if(fieldMode==3){scalar=cellPhi/max(min(size.x/f32(dims.x),min(size.y/f32(dims.y),size.z/f32(dims.z))),1e-9);}
    if(fieldMode==5){scalar=mappedPressureSample(cell,cellPhi);}
    if(fieldMode==21){
      // Liquid volume over open capacity where the method publishes capacity,
      // else over the cell volume.
      scalar=select(cellDensity,cellFill.x,cellFill.y>0.0);
    }
    if(fieldMode==22){scalar=f32(tileClassAt(cell,dims));}
    if(fieldMode==3||fieldMode==5||fieldMode==21||fieldMode==22){let paint=scalarLayerPaint(fieldMode,scalar);fill=sceneColor(paint.rgb);alpha=paint.a;}
    // The importance layer has no dense-lattice form: it draws only what the
    // mixed frame's census recorded.
    if(fieldMode==28){fill=vec3f(0.0);alpha=0.0;}
    var importanceRecorded=false;
    if((fieldMode==22||fieldMode==28)&&mixedLattice){
      let t=umTileAt(vec3u(cell)>>vec3u(2u));
      // The tile's screen hatch (0 none, 1 hatched, 2 cross-hatched) and inset
      // outline. Both layers mark through the one hatch site below: Metal
      // compiles every inlined copy.
      var hatchClass=0u;
      var hatchColor=vec3f(0.02,0.04,0.05);
      var outlined=false;
      if(fieldMode==22){
        // Why each tile is h (the frame head's census), and which velocity
        // sampler its h faces took (the frame plan's certificate).
        let hTile=umTileWidth(t)==1u;
        let reason=umStageReason(stage,t);
        if(reason!=0xffffffffu){let paint=umReasonPaint(reason,hTile);fill=sceneColor(paint.rgb);alpha=paint.a;}
        let certificate=select(0u,umStageCertificate(stage,t),hTile);
        hatchClass=select(select(0u,1u,certificate==${UNIFORM_STAGE_CERTIFICATE.coarseInReach}u),2u,certificate==${UNIFORM_STAGE_CERTIFICATE.saturated}u);
      }else{
        // How much each tile holding liquid matters to the frame head's
        // census, h or 4h: every criterion's score is its measure over its
        // threshold. All criteria draw the tile's winner; one criterion draws
        // its own score as a heat map.
        let words=umStageImportance(stage,t);
        if(any(words!=vec2u(0xffffffffu))){
          importanceRecorded=true;
          let pick=min(u32(layers.importance.x+0.5),${UNIFORM_DETAIL_CRITERIA.length}u);
          let winners=pick==0u;
          let winner=umImportanceWinner(words);
          // A tile no criterion scored has no winner: it paints nothing, in
          // the neutral colour its marks then keep.
          let scored=!winners||winner!=0xffffffffu;
          let criterion=select(0u,select(pick-1u,winner,winners),scored);
          let paint=umImportancePaint(select(0xffffffffu,criterion,scored),select(0.0,umImportanceScore(words,criterion),scored),!winners);
          fill=sceneColor(paint.rgb);alpha=paint.a;
          // All: tiles the census requires at h, hatched where only the hold
          // keeps them and cross-hatched where the budget dropped a triggered
          // tile. One criterion: the tiles it triggers in, so the contour of
          // score 1 reads without decoding the ramp.
          outlined=select(umImportanceTriggered(words,criterion),(words.y&${UNIFORM_STAGE_IMPORTANCE.required}u)!=0u,winners);
          let dropped=(words.y&${UNIFORM_STAGE_IMPORTANCE.dropped}u)!=0u;
          hatchClass=select(0u,select(select(0u,1u,(words.y&${UNIFORM_STAGE_IMPORTANCE.held}u)!=0u),2u,dropped),winners);
          hatchColor=sceneColor(select(LP_importanceHeld,LP_importanceDropped,dropped));
        }
      }
      if(hatchClass!=0u){
        var hatch=sliceScreenHatch(samplePosition,derivative,footprint);
        if(hatchClass==2u){hatch=max(hatch,sliceScreenHatch(vec2f(samplePosition.x,-samplePosition.y),derivative,footprint));}
        hatch*=0.55;
        // An importance fill can be faint or absent, and its stripes must not
        // take its tint: they composite over it. The tiles layer's fill is
        // never faint under a hatch, and keeps its plain mix.
        fill=mix(fill,hatchColor,select(hatch/max(hatch+alpha*(1.0-hatch),1e-6),hatch,fieldMode==22));alpha=max(alpha,hatch);
      }
      if(outlined){
        // A light core inside a dark casing, inset from the tile's own
        // lattice line, so it holds over a hot fill and over bare water; it
        // fades once a tile is too few pixels across to carry it.
        let tileFraction=fract(planePoint/4.0);
        let tileDistance=min(min(tileFraction.x,1.0-tileFraction.x)*4.0/derivative.x,
          min(tileFraction.y,1.0-tileFraction.y)*4.0/derivative.y);
        let carried=smoothstep(8.0,14.0,4.0*pixelsPerCell);
        let casing=0.6*carried*gridLinePaint(abs(tileDistance-1.5),1.4);
        let core=carried*gridLinePaint(abs(tileDistance-1.5),0.7);
        fill=mix(mix(fill,vec3f(0.02,0.04,0.05),casing),sceneColor(LP_importanceOutline),core);
        alpha=max(alpha,max(casing,core));
      }
    }

    // Each layer draws the lattice of the stage that computed it (see
    // mixedLattice above); on a dense lattice only the grid layer and the two
    // layout layers, whose subject is the lattice, draw it.
    var cellLines=max(firstGridLine,secondGridLine);
    if(layerVolume){cellLines=gridLinePaint(volumeBoxEdgePixels(latticePosition3,vec3f(0),vec3f(1),latticeDerivative3),lineHalfWidth);}
    line=select(0.0,cellLines,fieldMode==0||(fieldMode==22&&mixedLattice)||importanceRecorded
      ||(mixedLattice&&(fieldMode==3||fieldMode==5||fieldMode==21||fieldMode==26)));
    lineStrength=select(1.0,0.4,fieldMode!=0);
    if(fieldMode==0){fill=vec3f(0.55,0.72,0.8);alpha=0.0;}
    if(pressureGrid){
      // The last solve's own cells: a resolution tint (the tile layer's fine
      // and shell colours) under the signed pressure, lines at each cell's
      // size, and the h surface census tiles outlined.
      let owner=umStageOwner(stage,UM_STAGE_PRESSURE,cell);
      let tint=select(sceneColor(LP_shell),sceneColor(LP_fine),owner.width==1u);
      let tintAlpha=select(0.0,0.26,owner.width==1u);
      let pressureAlpha=alpha;
      alpha=pressureAlpha+tintAlpha*(1.0-pressureAlpha);
      fill=select(fill,(fill*pressureAlpha+tint*tintAlpha*(1.0-pressureAlpha))/max(alpha,1e-6),alpha>0.0);
      lineStrength=select(0.3,0.55,owner.width==1u);
      if(umStageBand(stage,owner.tile)){
        let tileFraction=fract(planePoint/4.0);
        let tileDistance=min(min(tileFraction.x,1.0-tileFraction.x)*4.0/derivative.x,
          min(tileFraction.y,1.0-tileFraction.y)*4.0/derivative.y);
        let edge=gridLinePaint(abs(tileDistance-1.5),0.9);
        // Under a GPU relayout every surface tile is h: one held at 4h is a
        // surface the head census missed.
        let missed=owner.width!=1u&&(umStageViews(stage)&${UNIFORM_STAGE_VIEWS.previous}u)!=0u;
        fill=mix(fill,sceneColor(select(LP_surfaceBand,LP_fault,missed)),edge);alpha=max(alpha,edge);
      }
    }
    if(fieldMode==24){
      let contour=zeroContour;
      var stroke=sceneColor(FRACTION_EXCESS_DISPLAY);
      if(mixedLattice&&stage!=0xffffffffu&&contour>0.0){
        // Mixed Uniform colours the interface by what moved it: teal where
        // all three components came from h velocity, amber where the 4h bulk
        // sampler did, blended by the h component count between.
        let components=f32(umSurfaceVelocityComponents(stage,cell))/3.0;
        stroke=mix(sceneColor(LP_overlayFallback),sceneColor(LP_overlayValid),components);
      }
      fill=mix(sceneColor(FRACTION_LIQUID_DISPLAY),stroke,contour);
      alpha=max(select(0.0,0.22,cellPhi<0.0),contour);
    }
    if(fieldMode==3){lineStrength=min(lineStrength,0.3);}
    if(fieldMode==25){
      var bits=0u;
      var width=1.0;var f=fract(samplePosition);
      if(sliceLsvP.global.x==2u&&umPresentationEnabled()){
       let owner=umOwnerAt(cell);let origin=umOrigin(owner);width=f32(owner.width);
       f=fract(samplePosition/width);
       for(var axis=0u;axis<3u;axis++){
        let first=umFace(owner,axis,1,0u);let local=vec3u(cell)-origin;
        let u=(axis+1u)%3u;let v=(axis+2u)%3u;
        let ownedFace=umFace(owner,axis,1,local[u]/first.width+(owner.width/first.width)*(local[v]/first.width));
        bits|=u32(round(udrLoadFace(velocityField,velocityBase,ownedFace.anchor).w))&((1u<<axis)|(1u<<(axis+3u)));
       }
      }else{bits=u32(round(textureLoad(velocityField,cell,0).w));}
      var face=0.0;
      if((bits & (1u<<u32(firstPlaneAxis)))!=0u){face=max(face,gridLinePaint((1.0-f.x)*width/derivative.x,1.2));}
      if((bits & (1u<<u32(secondPlaneAxis)))!=0u){face=max(face,gridLinePaint((1.0-f.y)*width/derivative.y,1.2));}
      if((bits & (1u<<u32(firstPlaneAxis+3)))!=0u){face=max(face,gridLinePaint(f.x*width/derivative.x,1.2));}
      if((bits & (1u<<u32(secondPlaneAxis+3)))!=0u){face=max(face,gridLinePaint(f.y*width/derivative.y,1.2));}
      if(layerVolume){
        face=0.0;
        for(var a=0u;a<3u;a+=1u){
          if((bits&(1u<<a))!=0u){face=max(face,gridLinePaint((1.0-latticePosition3[a])/latticeDerivative3[a],1.2));}
          if((bits&(1u<<(a+3u)))!=0u){face=max(face,gridLinePaint(latticePosition3[a]/latticeDerivative3[a],1.2));}
        }
      }
      fill=vec3f(0.95,0.65,0.2);alpha=face;
    }
    if(fieldMode==26){
      // One arrow per represented cell, sampled at its centre.
      let v=cellVelocity;let scale=1.0;
      let vector=vec2f(v[firstPlaneAxis],v[secondPlaneAxis])/scale*0.4;
      let p=latticeFraction-vec2f(0.5);
      let t=clamp(dot(p,vector)/max(dot(vector,vector),1e-8),0.0,1.0);
      var stroke=(1.0-smoothstep(0.6,1.6,length((p-vector*t)/latticeDerivative)))*smoothstep(5.0,10.0,pixelsPerLatticeCell);
      if(layerVolume){
        let vector3=v/scale*0.4;let p3=latticePosition3-vec3f(0.5);
        let t3=clamp(dot(p3,vector3)/max(dot(vector3,vector3),1e-8),0.0,1.0);
        stroke=(1.0-smoothstep(0.6,1.6,length((p3-vector3*t3)/latticeDerivative3)))*smoothstep(5.0,10.0,pixelsPerLatticeCell);
      }
      fill=mix(sceneColor(FRACTION_LIQUID_DISPLAY),vec3f(0.9),stroke);
      alpha=max(clamp(length(v)/scale,0.0,1.0)*0.25,stroke*select(0.0,1.0,length(v)>1e-7));
    }
  }
  line *= lineFade * lineStrength;
  let gridBody = gridBodySample(cellBounds);
  if (gridBody.occupied && layers.control.x > 0.5) { return GridSample(vec3f(0.0),0.0,0.0,true); }
  if (gridBody.occupied) {
    fill = mix(vec3f(0.96, 0.43, 0.12), vec3f(1.0, 0.78, 0.38), 0.18 * gridBody.selected);
    alpha = 0.97;
    sampleDot = 0.0;
  }
  // Structure remains pressure-topology first.
  var gridLineColor = vec3f(0.03, 0.08, 0.09);
  var color = mix(fill, gridLineColor, line);
  // The structural lattice is cased: a light core inside the dark line. The
  // overlay composites over whatever the scene leaves behind it — pale studio
  // ground in one shot, dark water in the next — and a single dark tone reads
  // over only one of them, which is precisely the fill it no longer leans on.
  // Field views keep the plain dark hairline; there the grid is the frame.
  let lineCore = select(0.0, smoothstep(0.45, 0.95, line), structureView);
  color = mix(color, vec3f(2.2, 2.6, 2.5), lineCore);
  color = mix(color, vec3f(0.02, 0.05, 0.06), sampleDot);
  let opticalBoundaryColor = select(vec3f(0.93, 0.93, 0.98), vec3f(1.0, 0.08, 0.55), u.environment.w > 1.5);
  color = mix(color, opticalBoundaryColor, opticalBoundary);
  let methodView = fieldMode == 22 || fieldMode == 23 || fieldMode == 27;
  if (!gridBody.occupied && methodView) {
    color = mix(color, gridLineColor, max(viewBoundary, viewCasing));
    color = mix(color, vec3f(2.2, 2.6, 2.5), smoothstep(0.45, 0.95, viewBoundary));
    color = mix(color, viewAccentColor, viewAccent);
    alpha = max(alpha, max(max(viewBoundary, viewCasing), viewAccent));
  }
  let contoured = (fieldMode == 21 || methodView) && !gridBody.occupied;
  if (contoured) {
    // The zero contour and the overcapacity hatch have always shared one
    // amber, and still do: this is the overfull band's own colour, named.
    let amber = sceneColor(FRACTION_EXCESS_DISPLAY);
    color = mix(color, amber, max(liquidContour, excessHatch));
    alpha = max(alpha, max(liquidContour, excessHatch));
  }
  alpha = max(alpha, max(opticalBoundary, max(line, sampleDot * 0.92)));
  if (!gridBody.occupied) {
    // A tile the census re-laid out after the transport: the fields drawn
    // there were remapped, and the next frame's transport runs on these cells.
    let relaid = select(0.0, 0.55 * sliceScreenHatch(samplePosition, derivative, footprint), relaidOut);
    color = mix(color, relayoutColor, relaid);
    alpha = max(alpha, relaid);
    color = mix(color, vec3f(0.025, 0.035, 0.045), resolutionSeamCasing);
    color = mix(color, seamColor, resolutionSeam);
    alpha = max(alpha, resolutionSeamCasing);
  }
  // What the slice path refuses to thin. Only the structure view claims its
  // lines: there the lattice is the subject, and thinning it with the fill is
  // what dissolved the view at a distance. A field view's grid stays a thinned
  // reference frame beneath its own content, and sample dots stay with the
  // fill in either — they are read close up, where nothing is thin. The
  // method views claim their own structure for the same reason.
  let lattice = max(max(max(select(0.0, line, structureView), resolutionSeamCasing), opticalBoundary),
    select(0.0, max(max(liquidContour, excessHatch), max(max(viewBoundary, viewCasing), viewAccent)), contoured));
  return GridSample(color, alpha, lattice, gridBody.occupied);
}

fn displayColor(linear: vec3f) -> vec3f {
  let mapped = linear / (linear + vec3f(1.0));
  return pow(max(mapped, vec3f(0.0)), vec3f(1.0 / 2.2));
}

const SLICE_OPACITY: f32 = 0.6;

struct OverlayGridFrame {
  minimumFine:vec3i,
  dimensions:vec3i,
  boundsMin:vec3f,
  size:vec3f,
}
fn overlayGridFrame()->OverlayGridFrame{
  let authoredDimensions=max(vec3i(u.gridInfo.xyz),vec3i(1));
  let authoredSize=u.container.xyz;
  let authoredMinimum=vec3f(-0.5*authoredSize.x,0.0,-0.5*authoredSize.z);
  // The ray box stays in authored world space, but ownership and fields are
  // addressed relative to the live storage window. Its first recenter moves
  // those addresses even though the represented cells have not moved.
  var minimumFine=vec3i(0);
  if(sliceLsvP.global.x==2u && umPresentationEnabled()){
    minimumFine=-32*umFramePage();
  }
  return OverlayGridFrame(minimumFine,authoredDimensions,authoredMinimum,authoredSize);
}

// Where a world point lands in the framebuffer (y down), and its depth along
// the view: the inverse of the ray fragmentMain builds for a pixel.
fn overlayFramebufferPixel(world:vec3f,origin:vec3f,forward:vec3f,right:vec3f,up:vec3f)->vec3f{
  let offset=world-origin;let depth=dot(offset,forward);
  let ndc=vec2f(dot(offset,right)/(u.viewport.x/max(u.viewport.y,1.0)),dot(offset,up))
    /(max(depth,1e-6)*cameraTanHalfFov());
  return vec3f((0.5+0.5*ndc.x)*u.viewport.x,(0.5-0.5*ndc.y)*u.viewport.y,depth);
}

// The V/K readout the 2-D advance lab writes into every cell with room for it:
// ink (x), casing (y), and whether the cell is overfull (z) at this pixel.
// Dense lane only — there a slice cell is exactly the lattice cell whose V/K
// the mode-21 fill paints. A sparse lane's accepted cells are adaptive records
// this pass never resolves, and a number repeated across a coarse cell's fine
// cells would state a resolution the record does not have.
fn volumeLevelSetReadout(pixel:vec2f,point:vec3f,frame:OverlayGridFrame,axis:i32,
  origin:vec3f,forward:vec3f,right:vec3f,up:vec3f)->vec3f{
  if(sliceLsvP.global.x!=2u){return vec3f(0.0);}
  let dims=vec3f(frame.dimensions);let cellSize=frame.size/dims;
  let local=clamp((point-frame.boundsMin)/frame.size,vec3f(0.0),vec3f(0.99999))*dims;
  let localCell=clamp(vec3i(floor(local)),vec3i(0),frame.dimensions-vec3i(1));
  let volume=sliceVolumeFill(frame.minimumFine+localCell);
  let glyphs=fractionReadoutGlyphs(volume.x);
  if(volume.y<=0.0||glyphs.y==0u){return vec3f(0.0);}
  // The plane runs through cell centres, so this is the cell's own centre;
  // the two half-edges span it in the plane. A mixed owner is the cell: one
  // number at its in-plane centre, the plane's own depth kept.
  var centreCell=vec3f(localCell)+vec3f(0.5);var width=1.0;
  if(umPresentationEnabled()){
    let owner=umOwnerAt(frame.minimumFine+localCell);width=f32(max(owner.width,1u));
    let normal=select(select(1,0,axis==2),2,axis==1);
    let ownerCentre=vec3f(vec3i(umOrigin(owner))-frame.minimumFine)+vec3f(0.5*width);
    centreCell=ownerCentre;centreCell[normal]=f32(localCell[normal])+0.5;
  }
  let centreWorld=frame.boundsMin+centreCell*cellSize;
  var first=vec3f(0.5*width*cellSize.x,0.0,0.0);var second=vec3f(0.0,0.5*width*cellSize.y,0.0);
  if(axis==2){first=vec3f(0.0,0.0,0.5*width*cellSize.z);}
  else if(axis==3){second=vec3f(0.0,0.0,0.5*width*cellSize.z);}
  let centre=overlayFramebufferPixel(centreWorld,origin,forward,right,up);
  if(centre.z<=0.0){return vec3f(0.0);}
  let a=overlayFramebufferPixel(centreWorld+first,origin,forward,right,up).xy-centre.xy;
  let b=overlayFramebufferPixel(centreWorld+second,origin,forward,right,up).xy-centre.xy;
  // The lab writes a number once the cell is at least its room on both sides.
  // Here the same centred square has to fit inside the cell's projected
  // parallelogram (centre ± a ± b), which holds an oblique view to that rule
  // and keeps the text inside the one cell whose pixels can draw it.
  // cameraTarget.w is the presentation's pixels per CSS pixel.
  let scale=max(1,i32(round(u.cameraTarget.w)));
  let half=0.5*fractionReadoutRoom(glyphs,scale);
  let area=abs(a.x*b.y-a.y*b.x);
  if(half*(abs(b.x)+abs(b.y))>area||half*(abs(a.x)+abs(a.y))>area){return vec3f(0.0);}
  return vec3f(fractionReadoutInk(pixel,centre.xy,glyphs,scale),
    select(0.0,1.0,volume.x>FRACTION_OVERFULL));
}

fn volumeComposite(accumulated:vec4f,color:vec3f,alpha:f32)->vec4f {
  let contribution=(1.0-accumulated.a)*clamp(alpha,0.0,1.0);
  return vec4f(accumulated.rgb+color*contribution,accumulated.a+contribution);
}

@fragment fn fragmentMain(input: VertexOutput) -> @location(0) vec4f {
  udrInit();
  recordComposition=layers.control.x>0.5;
  recordWindowPresent=layers.control.y>0.5;
  recordTilesPresent=layers.pressureOrigin.w>0.5;
  // This diagnostic is a cross-section. Also guard stale/direct callers so
  // they cannot accidentally repeat sparse phi lookups throughout a raymarch.
  let requestedAxis = i32(round(u.debug.x));
  let sliceOnlyMode = i32(round(u.debug.w)) >= 21 && i32(round(u.debug.w)) <= 23;
  let axis = select(requestedAxis, 1, requestedAxis == 4 && sliceOnlyMode);
  if (axis <= 0 || u.gridInfo.w <= 0.5) { discard; }
  let volume = axis == 4 && !recordComposition;
  let volumeCount=u32(layers.selection.y);
  let volumeLayers=volumeCount>0u;
  let ndc = input.uv * 2.0 - 1.0;
  let origin = u.cameraPosition.xyz;
  let forward = normalize(u.cameraTarget.xyz - origin);
  let right=cameraRightDirection(forward);
  let up = normalize(cross(right, forward));
  let direction = normalize(forward + right * ndc.x * u.viewport.x / max(u.viewport.y, 1.0) * cameraTanHalfFov() + up * ndc.y * cameraTanHalfFov());
  let frame=overlayGridFrame();let size=frame.size;let boundsMin=frame.boundsMin;
  let boundsMax = boundsMin + size;
  let dims = vec3f(frame.dimensions);
  // A slice samples one plane point; the volume view marches the box.
  var point = vec3f(0.0);
  var distance = 0.0;
  var footprint = 0.0;
  var marchStart = 0.0;
  var marchStep = 0.0;
  var marchSteps = 0u;
  var sliceValid = false;
  if (volume || volumeLayers) {
    let interval=boxIntersection(origin,direction,boundsMin,boundsMax);
    if(interval.y<=max(interval.x,0.0)){discard;}
    marchStart=max(interval.x,0.0);
    let fineTravel=abs(direction*(interval.y-marchStart))*dims/max(size,vec3f(1e-9));
    marchSteps=u32(clamp(ceil(fineTravel.x+fineTravel.y+fineTravel.z+1.0),1.0,512.0));
    marchStep=(interval.y-marchStart)/f32(marchSteps);
    footprint=max(marchStep*0.20,1e-5);
  }
  if (!volume) {
    var denominator = direction.z;
    var rayOrigin = origin.z;
    var planeCoordinate = 0.0;
    if (axis == 1) {
      let layer = clamp(floor(u.debug.y * dims.z), 0.0, dims.z - 1.0);
      planeCoordinate = boundsMin.z + (layer + 0.5) * size.z / dims.z;
    } else if (axis == 2) {
      let layer = clamp(floor(u.debug.y * dims.x), 0.0, dims.x - 1.0);
      planeCoordinate = boundsMin.x + (layer + 0.5) * size.x / dims.x;
      denominator = direction.x;
      rayOrigin = origin.x;
    } else {
      let layer = clamp(floor(u.debug.y * dims.y), 0.0, dims.y - 1.0);
      planeCoordinate = boundsMin.y + (layer + 0.5) * size.y / dims.y;
      denominator = direction.y;
      rayOrigin = origin.y;
    }
    distance = (planeCoordinate - rayOrigin) / select(1e-5,denominator,abs(denominator)>1e-5);
    point = origin + direction * distance;
    let inside = all(point >= boundsMin - vec3f(1e-4)) && all(point <= boundsMax + vec3f(1e-4));
    sliceValid=abs(denominator)>1e-5 && distance>0.0 && inside;
    if (!sliceValid && !volumeLayers) { discard; }
    footprint = distance * 1.44 / max(u.viewport.y, 1.0);
    sliceHatchFootprint = dot(point - origin, forward) * 1.44 / max(u.viewport.y, 1.0);
  }
  var overlay=GridSample(vec3f(0),0.0,0.0,false);
  // Keep a single gridSample call site: Metal inlines its large mixed-grid
  // readers. The first visits compose slices; remaining visits sample every
  // enabled volume layer front-to-back through the domain.
  let layered=recordComposition;
  var accumulated=vec4f(0.0);
  var volumePaint=vec4f(0.0);
  let modes=array<i32,${VISUAL_LAYERS.length}>(${VISUAL_LAYERS.map(l => l.mode).join(",")});
  let volumeOpacity=clamp(u.debug.y,0.05,1.0);
  let adaptiveGrid=u.debug.z>0.5;
  var previous=vec2u(0xffffffffu);
  let slicePasses=select(1u,u32(layers.selection.x),layered);
  let passes=select(slicePasses+marchSteps*volumeCount,marchSteps,volume);
  // Use the camera-facing projection for glyphs, independently of the slice
  // selection. Scalar values are sampled at their full XYZ position.
  let facing=abs(direction);
  let volumeAxis=select(select(1,2,facing.x>facing.z),3,facing.y>max(facing.x,facing.z));
  let cellTravel=length(direction*marchStep*dims/size);
  for(var index=0u;index<passes;index+=1u){
    var samplePoint=point;var sampleAxis=axis;var opacity=1.0;
    layerVolume=volume || index>=slicePasses;
    if(layerVolume){
      if(volumePaint.a>0.985){break;}
      var step=index;
      if(layered){
        step=(index-slicePasses)/volumeCount;
        // Later catalog layers sit on top at each depth, as they do on slices.
        let slot=volumeCount-1u-(index-slicePasses)%volumeCount;
        let layer=u32(layers.activeVolumes[slot/4u][slot%4u]);
        opacity=layers.volumeOpacity[layer/4u][layer%4u];
        if(opacity<=0.0){continue;}
        layerMode=modes[layer];
      }
      samplePoint=origin+direction*(marchStart+(f32(step)+0.5)*marchStep);
      sampleAxis=1;
      if(layered){
        sampleAxis=volumeAxis;
        footprint=max((marchStart+(f32(step)+0.5)*marchStep)*1.44/max(u.viewport.y,1.0),marchStep*0.2);
        sliceHatchFootprint=dot(samplePoint-origin,forward)*1.44/max(u.viewport.y,1.0);
      }
      // Legacy volume views sampled each adaptive cell once. Composed views
      // integrate over distance, including coarse cells, without opacity
      // depending on the number of ray steps or the slice slider.
      if(!layered){
        let local=clamp((samplePoint-boundsMin)/size,vec3f(0.0),vec3f(0.99999))*dims;
        let localCell=clamp(vec3i(floor(local)),vec3i(0),frame.dimensions-vec3i(1));
        let linear=u32(localCell.x)+u32(dims.x)*(u32(localCell.y)+u32(dims.y)*u32(localCell.z));
        var key=vec2u(linear,0u);
        if(adaptiveGrid){key=adaptiveCellKey(frame.minimumFine+localCell,vec3i(dims));}
        if(all(key==previous)){continue;}
        previous=key;
      }
    } else if(layered){
      if(!sliceValid){continue;}
      let layer=u32(layers.activeSlices[index/4u][index%4u]);
      opacity=layers.opacity[layer/4u][layer%4u];
      layerMode=modes[layer];
    }
    let sample=gridSample(samplePoint,boundsMin,size,frame.minimumFine,frame.dimensions,sampleAxis,footprint);
    if(layerVolume){
      let a=select(sample.alpha*volumeOpacity*0.16,
        1.0-exp(-max(sample.alpha*opacity,0.0)*cellTravel*0.16),layered);
      volumePaint=volumeComposite(volumePaint,sample.color,a);continue;
    }
    if(!layered){overlay=sample;break;}
    let a=clamp(sample.alpha*opacity,0.0,1.0);
    accumulated=vec4f(sample.color*a+accumulated.rgb*(1.0-a),a+accumulated.a*(1.0-a));
  }
  if(volume || layered){
    if(!sliceValid || distance>=nearestBodyDistance(origin,direction)){accumulated=vec4f(0.0);}
    accumulated=vec4f(accumulated.rgb+volumePaint.rgb*(1.0-accumulated.a),accumulated.a+volumePaint.a*(1.0-accumulated.a));
    if(accumulated.a<=0.001){discard;}
    return vec4f(displayColor(accumulated.rgb/max(accumulated.a,1e-6)),accumulated.a);
  }
  if (distance >= nearestBodyDistance(origin, direction) && !overlay.solid) { discard; }
  let horizontalEdgeDistance = min(min(point.x - boundsMin.x, boundsMax.x - point.x), min(point.z - boundsMin.z, boundsMax.z - point.z));
  let grip = select(clamp(1.0 - (boundsMax.y - point.y) / (0.03 * size.y), 0.0, 1.0), clamp(1.0 - horizontalEdgeDistance / (0.035 * min(size.x, size.z)), 0.0, 1.0), axis == 3) * 0.8;
  overlay.color = mix(overlay.color, vec3f(0.51, 0.95, 0.82), grip);
  overlay.alpha = max(overlay.alpha, grip);
  if (i32(round(u.debug.w)) == 21 && !overlay.solid) {
    // Last, so the number reads over the fill, the contour, the hatch and the
    // grip alike. Overfull is written in the hatch's own amber, as the lab does.
    let readout = volumeLevelSetReadout(input.position.xy, point, frame, axis, origin, forward, right, up);
    let ink = sceneColor(select(READOUT_INK_DISPLAY, FRACTION_EXCESS_DISPLAY, readout.z > 0.5));
    overlay.color = mix(mix(overlay.color, sceneColor(READOUT_CASING_DISPLAY), readout.y), ink, readout.x);
    overlay.alpha = max(overlay.alpha, max(readout.x, readout.y));
    overlay.lattice = max(overlay.lattice, max(readout.x, readout.y));
  }
  // Slice planes sit between the camera and the water they describe, so the
  // fill is uniformly thinned. The lattice is not: it is what the plane is
  // there to show, and thinning the two together is what dissolved the
  // structure view at a distance. The volume path keeps full authored alpha
  // because its opacity is already the user's slider.
  return vec4f(displayColor(overlay.color),
    max(overlay.alpha * select(SLICE_OPACITY, 0.94, i32(round(u.debug.w)) == 21), overlay.lattice * 0.92));
}
${domainPages3DWGSL}
${gridStructure3DWGSL}
`;

export class GridOverlayPipeline {
  private readonly layerUniform: GPUBuffer;
  private layerRecords?: GPUBuffer;
  private layerSources?: { tiles?: GPUFluidViewRecords; window?: GPUFluidViewRecords; boundary?: GPUBufferBinding; boundaryOffset: number; pages?: GPUFluidVolumePageSource; pageOffset: number; tierOffset: number };
  private pipeline?: GPURenderPipeline;
  private fieldsShown = true;
  private gridPipeline?: GPURenderPipeline;
  private gridBindGroup?: GPUBindGroup;
  private grid3D = false;
  private pagesPipeline?: GPURenderPipeline;
  private pagesBindGroup?: GPUBindGroup;
  private pages3D = false;
  private heatPipeline?: GPURenderPipeline;
  private heatBindGroup?: GPUBindGroup;
  private heat3D = false;
  private bindGroup?: GPUBindGroup;
  private volume?: GPUTexture;
  private columnBases?: GPUTexture;
  private adaptiveCells?: GPUTexture;
  private velocity?: GPUTexture;
  private pressureSamples?: GPUTexture;
  private divergence?: GPUTexture;
  private mappedPressure?: GPUTexture;
  private density?: GPUTexture;
  private denseLevelSetVolumeSource?: DenseLevelSetVolumeConsumerSource;
  /** The dense source's fields as bound: packed storage reallocates them
   * when it grows, possibly under the same source object. */
  private denseVertexPhi?: GPUTexture;
  private denseCoarsePhi?: GPUTexture;
  private denseOpenFraction?: GPUTexture;
  private denseOwnership?: GPUBuffer;
  private viewRecords?: GPUFluidViewRecords;
  private readonly levelSetVolumeParams: GPUBuffer;
  private readonly dummyStorage: GPUBuffer;
  /** Bindings 28-30's stand-in uniform (BrickFillParams) for a source that does not fill on the fly. */
  private readonly dummyFillParams: GPUBuffer;

  constructor(
    private readonly device: GPUDevice,
    private readonly targetFormat: GPUTextureFormat,
    private readonly uniformBuffer: GPUBuffer,
    private readonly bodyBuffer: GPUBuffer
  ) {
    this.layerUniform = device.createBuffer({ label: "Visual layer selection", size: 4 * LAYER_UNIFORM_FLOATS, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.levelSetVolumeParams = device.createBuffer({
      label: "Grid overlay volume and level-set addresses", size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.dummyStorage = device.createBuffer({
      label: "Grid overlay empty storage",
      size: 4,
      usage: GPUBufferUsage.STORAGE,
    });
    this.dummyFillParams = device.createBuffer({ label: "Grid overlay empty fill params", size: 4 * BRICK_FILL_PARAM_WORDS, usage: GPUBufferUsage.UNIFORM });
  }

  private performanceOverlay?: SpatialPerformanceOverlay;
  setPerformance(snapshot: SpatialCostSnapshot | undefined, state: VisualLayerState | undefined, width: number, height: number): void {
    this.performanceOverlay?.set(snapshot, state?.performance ?? DEFAULT_PERFORMANCE_VIEW,
      state?.visible && state.enabled.includes("performance") ? layerOpacity(state, "performance") : 0, width, height);
  }
  async initialize() {
    this.performanceOverlay = new SpatialPerformanceOverlay(this.device, this.targetFormat, this.uniformBuffer);
    await this.performanceOverlay.initialize();
    const shaderModule = this.device.createShaderModule({ label: "Solver grid overlay", code: gridOverlayShader });
    const compilation = await shaderModule.getCompilationInfo();
    const errors = compilation.messages.filter((message) => message.type === "error");
    if (errors.length > 0) throw new Error(errors.map((error) => `${error.lineNum}:${error.linePos} ${error.message}`).join("\n"));
    this.pipeline = await this.device.createRenderPipelineAsync({
      label: "Solver grid overlay composite",
      layout: "auto",
      vertex: { module: shaderModule, entryPoint: "vertexMain" },
      fragment: {
        module: shaderModule,
        entryPoint: "fragmentMain",
        targets: [{
          format: this.targetFormat,
          blend: {
            color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha" },
            alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha" }
          }
        }]
      },
      primitive: { topology: "triangle-list" }
    });
    // Dedicated 3D entry points share the overlay lifecycle. Grid structure
    // binds topology and stage metadata without the expensive field samplers.
    const boxes3D = (label: string, entryPoint: string) => this.device.createRenderPipelineAsync({
      label,
      layout: "auto",
      vertex: { module: shaderModule, entryPoint: "vertexMain" },
      fragment: { module: shaderModule, entryPoint, targets: [{ format: this.targetFormat,
        blend: { color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha" }, alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha" } },
      }] },
      primitive: { topology: "triangle-list" },
    });
    [this.pagesPipeline, this.heatPipeline, this.gridPipeline] = await Promise.all([boxes3D("Domain pages 3D", "fragmentPages3D"), boxes3D("Work heat 3D", "fragmentHeat3D"), boxes3D("Grid structure 3D", "fragmentGrid3D")]);
    this.rebuildBindGroup();
  }

  setVolume(volume: GPUTexture, columnBases: GPUTexture, adaptiveCells: GPUTexture, velocity: GPUTexture, pressureSamples: GPUTexture, divergence: GPUTexture, mappedPressure: GPUTexture, density: GPUTexture) {
    if (this.volume === volume && this.columnBases === columnBases && this.adaptiveCells === adaptiveCells && this.velocity === velocity && this.pressureSamples === pressureSamples && this.divergence === divergence && this.mappedPressure === mappedPressure && this.density === density) return;
    this.volume = volume;
    this.columnBases = columnBases;
    this.adaptiveCells = adaptiveCells;
    this.velocity = velocity;
    this.pressureSamples = pressureSamples;
    this.divergence = divergence;
    this.mappedPressure = mappedPressure;
    this.density = density;
    this.rebuildBindGroup();
  }

  setDenseLevelSetVolumeSource(source: DenseLevelSetVolumeConsumerSource | undefined) {
    // Under the mixed presentation (ownership and the 4h base) binding 21 is
    // the detail field, which the solver names only while it holds h-tile
    // capacity; any other nodal source binds its vertex field raw, or its
    // sparse brick vertices (brickPhi: the store at 31, the engine's
    // directory and phi pool at 29-30, which a cellFill source binds there
    // too). Any other shape is an unknown kind: refused, not drawn from the
    // fallback texture.
    const mixed = Boolean(source?.mixedOwnership && source.coarseVertexPhi);
    const brick = source?.brickPhi, fill = source?.cellFill;
    if (brick && (mixed || source!.vertexPhi)) throw new Error("Grid overlay: a brickPhi source names no vertexPhi and no mixed presentation");
    if (brick && fill && (fill.dir !== brick.dir || fill.pool !== brick.pool)) throw new Error("Grid overlay: a brickPhi source's cellFill reads another directory or phi pool than its vertices (bindings 29-30 hold one pair)");
    if (source && !mixed && !brick && !source.vertexPhi) throw new Error("Grid overlay: a level-set source names neither vertexPhi nor brickPhi");
    const phi = mixed ? source!.detailVertexPhi : source?.vertexPhi, coarse = mixed ? source!.coarseVertexPhi : undefined;
    if (source === this.denseLevelSetVolumeSource && phi === this.denseVertexPhi && coarse === this.denseCoarsePhi
      && source?.openFraction === this.denseOpenFraction && source?.mixedOwnership?.buffer === this.denseOwnership) return;
    this.denseLevelSetVolumeSource = source;
    this.denseVertexPhi = phi; this.denseCoarsePhi = coarse; this.denseOpenFraction = source?.openFraction; this.denseOwnership = source?.mixedOwnership?.buffer;
    this.device.queue.writeBuffer(this.levelSetVolumeParams, 0,
      gridOverlayLevelSetVolumeUniform(source));
    this.rebuildBindGroup();
  }

  /**
   * Binding 23: the records of whichever method view is on screen, offered
   * every frame. Solvers withdraw theirs when the step stops writing them, and
   * a switch between views swaps what is bound, so both rebuild the group.
   */
  setViewRecords(source: GPUFluidViewRecords | undefined) {
    const next = source?.records, bound = this.viewRecords?.records;
    if (next?.buffer === bound?.buffer && next?.offset === bound?.offset && next?.size === bound?.size) return;
    this.viewRecords = source;
    this.rebuildBindGroup();
  }

  setLayers(state: VisualLayerState | undefined, tiles?: GPUFluidViewRecords, window?: GPUFluidViewRecords, pressureOrigin?: readonly [number, number, number], boundary?: GPUBufferBinding, pages?: GPUFluidVolumePageSource) {
    const values = new Float32Array(LAYER_UNIFORM_FLOATS);
    this.grid3D = Boolean(state?.visible && state.enabled.includes("grid") && layerView(state, "grid") === "3d" && layerOpacity(state, "grid") > 0);
    this.fieldsShown = !state;
    this.pages3D = Boolean(state?.visible && state.enabled.includes("pages") && pageView(state) === "3d" && pages);
    this.heat3D = Boolean(state?.visible && state.enabled.includes("heat") && heatView(state) === "3d" && pages?.tiers);
    if (pressureOrigin) values.set(pressureOrigin, LAYER_PRESSURE_ORIGIN);
    if (state) {
      tiles = state.visible && state.enabled.includes("tiles") ? tiles : undefined;
      window = state.visible && state.enabled.includes("window") ? window : undefined;
      boundary = state.visible && state.enabled.includes("velocity") ? boundary : undefined;
      // Heat addresses its regions through the page records.
      const heat = state.visible && state.enabled.includes("heat") && pages?.tiers ? pages.tiers : undefined;
      pages = state.visible && (state.enabled.includes("pages") || heat) ? pages : undefined;
      values[0] = 1; values[1] = window ? 1 : 0;
      // A layer without a slice mode (the particle spheres) is another pass's: zero here skips its plane pass.
      let sliceCount = 0, volumeCount = 0;
      VISUAL_LAYERS.forEach((layer, i) => {
        if (layer.mode < 0 || layer.id === "performance" || !state.visible || !state.enabled.includes(layer.id)) return;
        const volume = layerView(state, layer.id) === "3d";
        // Structure reads topology directly; it never enters the field march.
        if (volume && layer.id === "grid") { values[LAYER_SELECTION + 2] = layerOpacity(state, "grid"); return; }
        // Pages, heat and performance retain their dedicated box renderers.
        if (volume && (layer.id === "pages" || layer.id === "heat")) return;
        const opacity = layerOpacity(state, layer.id);
        if (opacity <= 0) return;
        values[(volume ? LAYER_VOLUME_OPACITY : 4) + i] = opacity;
        if (volume) values[LAYER_ACTIVE_VOLUMES + volumeCount++] = i;
        else values[LAYER_ACTIVE_SLICES + sliceCount++] = i;
      });
      values[LAYER_SELECTION] = sliceCount;
      values[LAYER_SELECTION + 1] = volumeCount;
      this.fieldsShown = sliceCount + volumeCount > 0;
      if (this.pages3D) {
        values[4 + VISUAL_LAYERS.findIndex(l => l.id === "pages")] = 0;
        values[LAYER_PAGE_VIEW] = layerOpacity(state, "pages");
      }
      if (this.heat3D) {
        values[4 + VISUAL_LAYERS.findIndex(l => l.id === "heat")] = 0;
        values[LAYER_PAGE_VIEW + 1] = layerOpacity(state, "heat");
      }
      values[LAYER_IMPORTANCE] = importanceViewCode(state);
      const tileBytes = tiles ? (tiles.records.size ?? tiles.records.buffer.size - (tiles.records.offset ?? 0)) : 0;
      const boundaryOffset = 1024 + tileBytes;
      const boundaryBytes = boundary ? (boundary.size ?? boundary.buffer.size - (boundary.offset ?? 0)) : 0;
      values[2] = boundary ? boundaryOffset / 4 : 0; values[LAYER_PRESSURE_ORIGIN + 3] = tiles ? 1 : 0;
      const pageOffset = boundaryOffset + boundaryBytes;
      const pageBytes = pages ? (pages.records.size ?? pages.records.buffer.size - (pages.records.offset ?? 0)) : 0;
      values[3] = pages ? pageOffset / 4 : 0;
      const directoryBytes = pages ? (pages.directory.size ?? pages.directory.buffer.size - (pages.directory.offset ?? 0)) : 0;
      const tierOffset = pageOffset + pageBytes + directoryBytes;
      if (heat) {
        values[LAYER_PAGE_VIEW + 2] = tierOffset / 4; values[LAYER_PAGE_VIEW + 3] = heat.size / 4;
        values[LAYER_HEAT] = heat.warmResolution === "4h" ? 1 : 0; values[LAYER_HEAT + 1] = heat.coldRegions === "frozen16h" ? 1 : 0;
      }
      const bytes = tierOffset + (heat?.size ?? 0);
      if (!this.layerRecords || this.layerRecords.size < bytes) {
        this.layerRecords?.destroy();
        this.layerRecords = this.device.createBuffer({ label: "Composed visual records", size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      }
      this.layerSources = { tiles, window, boundary, boundaryOffset, pages, pageOffset, tierOffset: heat ? tierOffset : 0 };
      this.setViewRecords({ records: { buffer: this.layerRecords } });
    } else this.layerSources = undefined;
    this.device.queue.writeBuffer(this.layerUniform, 0, values);
  }

  private rebuildBindGroup() {
    if (this.gridPipeline && this.columnBases && this.adaptiveCells) this.gridBindGroup = this.device.createBindGroup({
      layout: this.gridPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.bodyBuffer } },
        { binding: 3, resource: this.columnBases.createView() },
        { binding: 4, resource: this.adaptiveCells.createView({ dimension: "3d" }) },
        { binding: 13, resource: this.denseLevelSetVolumeSource?.mixedPressurePhi ?? { buffer: this.dummyStorage } },
        { binding: 17, resource: this.denseLevelSetVolumeSource?.mixedOwnership ?? { buffer: this.dummyStorage } },
        { binding: 20, resource: { buffer: this.levelSetVolumeParams } },
        { binding: 24, resource: { buffer: this.layerUniform } },
      ],
    });
    if (this.pagesPipeline) this.pagesBindGroup = this.device.createBindGroup({
      layout: this.pagesPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 23, resource: this.viewRecords?.records ?? { buffer: this.dummyStorage } },
        { binding: 24, resource: { buffer: this.layerUniform } },
      ],
    });
    if (this.heatPipeline) this.heatBindGroup = this.device.createBindGroup({
      layout: this.heatPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        // The labels read tile widths from the mixed topology.
        { binding: 17, resource: this.denseLevelSetVolumeSource?.mixedOwnership ?? { buffer: this.dummyStorage } },
        { binding: 23, resource: this.viewRecords?.records ?? { buffer: this.dummyStorage } },
        { binding: 24, resource: { buffer: this.layerUniform } },
      ],
    });
    if (!this.pipeline || !this.volume || !this.columnBases || !this.adaptiveCells || !this.velocity || !this.pressureSamples || !this.divergence || !this.mappedPressure || !this.density) return;
    this.bindGroup = this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.bodyBuffer } },
        { binding: 2, resource: this.volume.createView({ dimension: "3d" }) },
        { binding: 3, resource: this.columnBases.createView() },
        { binding: 4, resource: this.adaptiveCells.createView({ dimension: "3d" }) },
        { binding: 5, resource: this.velocity.createView({ dimension: "3d" }) },
        { binding: 6, resource: this.pressureSamples.createView({ dimension: "3d" }) },
        { binding: 7, resource: this.divergence.createView({ dimension: "3d" }) },
        { binding: 8, resource: this.mappedPressure.createView({ dimension: "3d" }) },
        { binding: 9, resource: this.density.createView({ dimension: "3d" }) },
        { binding: 12, resource: this.denseLevelSetVolumeSource?.mixedPressure
          ?? { buffer: this.dummyStorage } },
        { binding: 13, resource: this.denseLevelSetVolumeSource?.mixedPressurePhi
          ?? { buffer: this.dummyStorage } },
        { binding: 14, resource: this.denseLevelSetVolumeSource?.mixedSupport
          ?? { buffer: this.dummyStorage } },
        { binding: 17, resource: this.denseLevelSetVolumeSource?.mixedOwnership
          ?? { buffer: this.dummyStorage } },
        { binding: 20, resource: { buffer: this.levelSetVolumeParams } },
        { binding: 21, resource: (this.denseVertexPhi ?? this.volume).createView({dimension:"3d"}) },
        { binding: 22, resource: (this.denseLevelSetVolumeSource?.openFraction ?? this.density).createView({dimension:"3d"}) },
        { binding: 23, resource: this.viewRecords?.records ?? { buffer: this.dummyStorage } },
        { binding: 24, resource: { buffer: this.layerUniform } },
        { binding: 25, resource: (this.denseCoarsePhi ?? this.volume).createView({dimension:"3d"}) },
        { binding: 26, resource: uniformDetailBaseOf(this.density).createView({ dimension: "3d" }) },
        { binding: 27, resource: uniformDetailBaseOf(this.velocity).createView({ dimension: "3d" }) },
        { binding: 28, resource: { buffer: this.denseLevelSetVolumeSource?.cellFill?.params ?? this.dummyFillParams } },
        { binding: 29, resource: { buffer: this.denseLevelSetVolumeSource?.cellFill?.dir ?? this.denseLevelSetVolumeSource?.brickPhi?.dir ?? this.dummyStorage } },
        { binding: 30, resource: { buffer: this.denseLevelSetVolumeSource?.cellFill?.pool ?? this.denseLevelSetVolumeSource?.brickPhi?.pool ?? this.dummyStorage } },
        { binding: 31, resource: { buffer: this.denseLevelSetVolumeSource?.brickPhi?.store ?? this.dummyStorage } },
      ]
    });
  }

  encode(encoder: GPUCommandEncoder, target: GPUTextureView): boolean {
    if (!this.pipeline || !this.bindGroup) return false;
    if (this.layerSources && this.layerRecords) {
      const { tiles, window, boundary, boundaryOffset, pages, pageOffset, tierOffset } = this.layerSources;
      if (pages) {
        const bytes=pages.records.size ?? pages.records.buffer.size-(pages.records.offset ?? 0);
        encoder.copyBufferToBuffer(pages.records.buffer,pages.records.offset ?? 0,this.layerRecords,pageOffset,bytes);
        encoder.copyBufferToBuffer(pages.directory.buffer,pages.directory.offset ?? 0,this.layerRecords,pageOffset+bytes,pages.directory.size ?? pages.directory.buffer.size-(pages.directory.offset ?? 0));
        if(pages.frame)encoder.copyBufferToBuffer(pages.frame.buffer,pages.frame.offset ?? 0,this.layerRecords,pageOffset+32,48);
        if(tierOffset&&pages.tiers)encoder.copyBufferToBuffer(pages.tiers.buffer,pages.tiers.offset ?? 0,this.layerRecords,tierOffset,pages.tiers.size);
      }
      if (boundary) encoder.copyBufferToBuffer(boundary.buffer, boundary.offset ?? 0, this.layerRecords, boundaryOffset, boundary.size ?? boundary.buffer.size - (boundary.offset ?? 0));
      if (window) encoder.copyBufferToBuffer(window.records.buffer, window.records.offset ?? 0, this.layerRecords, 0, SOLVE_WINDOW_RECORD_WORDS * 4);
      if (tiles) encoder.copyBufferToBuffer(tiles.records.buffer, tiles.records.offset ?? 0, this.layerRecords, 1024, tiles.records.size ?? tiles.records.buffer.size - (tiles.records.offset ?? 0));
    }
    const pass = encoder.beginRenderPass({
      label: "Solver grid overlay",
      colorAttachments: [{ view: target, loadOp: "load", storeOp: "store" }]
    });
    if (this.pages3D && this.pagesPipeline && this.pagesBindGroup) {
      pass.setPipeline(this.pagesPipeline);
      pass.setBindGroup(0, this.pagesBindGroup);
      pass.draw(3);
    }
    if (this.heat3D && this.heatPipeline && this.heatBindGroup) {
      pass.setPipeline(this.heatPipeline);
      pass.setBindGroup(0, this.heatBindGroup);
      pass.draw(3);
    }
    if (this.fieldsShown) {
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, this.bindGroup);
      pass.draw(3);
    }
    if (this.grid3D && this.gridPipeline && this.gridBindGroup) {
      pass.setPipeline(this.gridPipeline);
      pass.setBindGroup(0, this.gridBindGroup);
      pass.draw(3);
    }
    pass.end();
    this.performanceOverlay?.encode(encoder, target);
    return true;
  }

  destroy() {
    this.performanceOverlay?.destroy();
    this.layerUniform.destroy();
    this.layerRecords?.destroy();
    this.levelSetVolumeParams.destroy(); this.dummyFillParams.destroy();
    this.dummyStorage.destroy();
  }
}
