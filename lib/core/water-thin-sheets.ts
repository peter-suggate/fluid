/**
 * Thin sheets in the drawn water surface (render only: the simulation never reads it).
 *
 * The water pipeline contours a nodal phi field (the brick presentation's vertices, any published (n+1)^3 contour
 * field) on a cell-centred lattice whose value is the mean of a cell's eight vertices. That box filter erases liquid
 * one vertex layer thick: a sheet or a stream thinner than a cell, which the particles carry and the level set holds at
 * its vertices, has no cell whose mean phi is negative, so nothing was drawn for it.
 *
 * With thin sheets on, the lattice value is dilated by WATER_THIN_SHEET_DILATION cells (the contour moves out to mean
 * phi = d h), so any liquid a vertex holds crosses it, and each free vertex is then moved back onto the trilinear zero
 * set of the nodal field by two Newton steps along the smoothed phi gradient's direction (webgpu-water-pipeline.ts
 * erodeFine; the 4h surface LOD's coarse crossings by one step on the 4h gradient, erodeCoarse). Thick water draws
 * where it drew. The price is the dilation's other side: an air gap between liquid closes when it is narrower than
 * (1 + 2 d) h, where the undilated contour closed gaps narrower than h.
 *
 * The switch is live: a pipeline reads the dilation from a uniform word (RasterWaterPipeline.setThinSheets), and the
 * brick presentation lists its surface blocks for every dilation from 0 to WATER_THIN_SHEET_DILATION
 * (brick-present.ts presentSignBits), so either contour finds its blocks. On by default (the app's "Thin sheets"
 * switch, the waterThinSheets query); NB_THIN_SHEETS=0 in a Node process starts a pipeline with it off.
 */
export const WATER_THIN_SHEET_DILATION = 0.5;

let thinSheets: boolean | undefined;
/** The default a pipeline takes when made: on, unless NB_THIN_SHEETS=0 in a Node process or setWaterThinSheets(false). */
export function waterThinSheets(): boolean {
  return thinSheets ??= !(typeof process !== "undefined" && process.env?.NB_THIN_SHEETS === "0");
}
export function setWaterThinSheets(on: boolean) { thinSheets = on; }
