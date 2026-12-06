/**
 * Thin sheets in the drawn water surface (render only: the simulation never reads it).
 *
 * The water pipeline contours a nodal phi field (the brick presentation's vertices, any published (n+1)^3 contour
 * field) on a cell-centred lattice whose value is the mean of a cell's eight vertices. That box filter erases liquid
 * one vertex layer thick: a sheet or a stream thinner than a cell, which the particles carry and the level set holds at
 * its vertices, has no cell whose mean phi is negative, so nothing was drawn for it.
 *
 * The lattice value is dilated by WATER_THIN_SHEET_DILATION cells (the contour moves out to mean phi = d h), so any
 * liquid a vertex holds crosses it, and each free vertex is then moved back onto the trilinear zero set of the nodal
 * field by two Newton steps along the smoothed phi gradient's direction (webgpu-water-pipeline.ts erodeFine; the 4h
 * surface LOD's coarse crossings by one step on the 4h gradient, erodeCoarse). Thick water draws where it drew. The
 * price is the dilation's other side: an air gap between liquid closes when it is narrower than (1 + 2 d) h, where
 * the undilated contour closed gaps narrower than h.
 *
 * The brick presentation lists its surface blocks with the same dilation (brick-present.ts presentSignBits), so the
 * dilated crossings' blocks are scanned. NB_THIN_SHEETS=0 in a Node process turns it off (the reference contour).
 */
export const WATER_THIN_SHEET_DILATION: number = (typeof process !== "undefined" && process.env?.NB_THIN_SHEETS === "0") ? 0 : 0.5;
