/**
 * Whitewater in the shaded water (render only: the simulation never reads it).
 *
 * A FLIP record's fluctuation energy (`GPUFluidParticleSource.motionEnergy`, the brick engine's P_ENERGY) is the
 * whitewater measure the particle layer's Motion view paints: Ihmsen et al. 2012 and Wretborn et al. 2022 make liquid
 * white where samples move against their neighbours, not where the flow is fast. With aeration on, the same
 * accumulation (webgpu-particle-overlay.ts `encodeAccumulation`: the onset at a quarter of full scale, the surface
 * fade, the order-independent optical-depth sum) is drawn into an offscreen target before the layered water
 * composite, and the composite (webgpu-water-pipeline.ts `aerated`) mixes in foam lit by the water's own key and sky
 * over that depth, before the display grade. Where the accumulated depth is zero the composite's answer is unchanged
 * bit for bit (tests/water-aeration.test.ts).
 *
 * On by default where a solver publishes motionEnergy; NB_WATER_AERATION=0 in a Node process starts with it off.
 */
let aeration: boolean | undefined;
/** The default: on, unless NB_WATER_AERATION=0 in a Node process or setWaterAeration(false). */
export function waterAeration(): boolean {
  return aeration ??= !(typeof process !== "undefined" && process.env?.NB_WATER_AERATION === "0");
}
export function setWaterAeration(on: boolean) { aeration = on; }
