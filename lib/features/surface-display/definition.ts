import type { FeatureDefinition } from "../../framework/composition";
import { booleanQuery, choiceQuery, numberQuery, queryRecord } from "../../framework/persistence";
import { DEFAULT_PARTICLE_SURFACE_SETTINGS as FINE, PARTICLE_SURFACE_MERGE_RANGE, PARTICLE_SURFACE_SMOOTHING_RANGE, PARTICLE_SURFACE_THICKNESS_RANGE } from "../../core/webgpu-particle-surface";
export type FluidSurfaceRenderMode = "shaded" | "wireframe" | "simple";
export type WaterReflectionMode = "screen-space" | "world-space" | "environment";
export const WATER_REFLECTION_OPTIONS = [{ value: "screen-space", label: "Scene" }, { value: "world-space", label: "World" }, { value: "environment", label: "Sky" }] as const;
/** The liquid's own particles over the surface (core/visual-layers ParticleDisplay). */
export type FluidParticleDisplay = "off" | "motion" | "speed" | "fine" | "water";
/** The Fine display's sliders (core/webgpu-particle-surface ParticleSurfaceSettings). */
export interface FineSurfaceState {
  fineSurfaceGreed: number; fineSurfaceSmoothing: number; fineSurfaceThickness: number;
  fineSpraySize: number; fineSprayOpacity: number; fineSurfaceMerge: number;
}
export interface SurfaceDisplayState extends FineSurfaceState { fluidSurfaceRenderMode: FluidSurfaceRenderMode; fluidParticleDisplay: FluidParticleDisplay; waterReflectionMode: WaterReflectionMode; waterWorldRefractionEnabled: boolean; waterThinSheetsEnabled: boolean }
export const SURFACE_DISPLAY_OPTIONS = [{ value: "shaded", label: "Shade" }, { value: "wireframe", label: "Wire" }, { value: "simple", label: "Simple" }] as const;
export const surfaceDisplayQuery = queryRecord<SurfaceDisplayState>({
  fluidSurfaceRenderMode: choiceQuery("fluidSurface", "simple", SURFACE_DISPLAY_OPTIONS.map(option => option.value)),
  waterReflectionMode: choiceQuery<WaterReflectionMode>("waterReflections", "screen-space", ["screen-space", "world-space", "environment"]),
  waterWorldRefractionEnabled: booleanQuery("waterWorldRefraction", false),
  // On by default: liquid thinner than a cell (core/water-thin-sheets.ts) is drawn.
  waterThinSheetsEnabled: booleanQuery("waterThinSheets", true),
  // On by default: a method that keeps particles shows where they are agitated.
  fluidParticleDisplay: choiceQuery<FluidParticleDisplay>("fluidParticles", "motion", ["off", "motion", "speed", "fine", "water"]),
  fineSurfaceGreed: numberQuery("fineGreed", FINE.greed, 0, 1),
  fineSurfaceSmoothing: numberQuery("fineSmooth", FINE.smoothing, ...PARTICLE_SURFACE_SMOOTHING_RANGE),
  fineSurfaceThickness: numberQuery("fineThick", FINE.thickness, ...PARTICLE_SURFACE_THICKNESS_RANGE),
  fineSpraySize: numberQuery("spraySize", FINE.spraySize, 0.1, 1),
  fineSprayOpacity: numberQuery("sprayOpacity", FINE.sprayOpacity, 0, 1),
  fineSurfaceMerge: numberQuery("fineMerge", FINE.merge, ...PARTICLE_SURFACE_MERGE_RANGE),
});
export const surfaceDisplayFeature = {
  id: "presentation.surface-display", controls: [{ id: "mode", label: "Fluid surface", kind: "choice", update: "live", setting: "fluidSurfaceRenderMode",
    hint: "Shade the liquid, show it as a murky body its particles are seen through, or show triangle edges.", options: SURFACE_DISPLAY_OPTIONS },
    { id: "particles", label: "Particles", kind: "choice", update: "live", setting: "fluidParticleDisplay",
      hint: "The method's own particles, drawn through the liquid. Under the Simple surface they sit in the water, fogged by the liquid in front of them." }],
  placements: [{ slot: "scene.surface", control: "mode", presentation: "compact", priority: "high" }, { slot: "frame.surface", control: "mode", presentation: "expanded" },
    // Surface and particle layers remain reachable in the normal scene view.
    { slot: "study.layers", control: "mode", presentation: "compact", priority: "high" },
    { slot: "study.layers", control: "particles", presentation: "compact", priority: "high" }],
} as const satisfies FeatureDefinition;
