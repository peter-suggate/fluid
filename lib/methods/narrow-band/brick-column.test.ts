// The vertical-Galerkin column on the brick engine (lane C1; column-design.md phase 1). S1: the layout's column
// records exist only with `column` (which needs `calm`); without it the set and the ABI text are those of the
// layout before the column (verified by hash at landing: fluid-scratch/lod/c1/s1/texthash.mts).
import assert from "node:assert/strict";
import test from "node:test";
import { BrickLayout, COL, COL_COEF_WORDS, COL_GLOBAL_WORDS, COL_MODES, COL_PAGE_WORDS, COL_WORDS, brickAbiWGSL } from "./brick-abi";
import { VGC_KAPPAS } from "./column-vgc-model";

const opts = { lattice: [128, 128, 128] as [number, number, number], f: 600, c: 40, b: 0, k: 0, particles: 1 << 16 };

test("column records: only on a layout with column, which needs calm; the flag-off set and text carry none", () => {
  assert.throws(() => new BrickLayout({ ...opts, column: true }), /calm/);
  const calm = new BrickLayout({ ...opts, calm: true }), col = new BrickLayout({ ...opts, calm: true, column: true });
  assert.equal(calm.column, false); assert.equal(col.column, true);
  assert.equal(COL_MODES, VGC_KAPPAS.length);
  assert.equal(COL.CHI - COL.Q_PREV, 128); assert.equal(COL.CHI_PREV - COL.CHI, 64 * COL_MODES); assert.equal(COL.COEF - COL.CHI_PREV, 64 * COL_MODES);
  assert.equal(COL.PAGE, COL.COEF + 64 * COL_COEF_WORDS); assert.equal(COL_WORDS, COL.PAGE + COL_PAGE_WORDS);
  assert.equal(calm.set.col, calm.set.reachMark, "no column words without the flag");
  assert.equal(calm.set.colGlobal, calm.set.reachMark);
  assert.equal(col.set.reachMark - col.set.col, Math.ceil(COL_WORDS * 40 / 64) * 64 + COL_GLOBAL_WORDS);
  assert.equal(col.set.words - calm.set.words, col.set.reachMark - col.set.col);
  assert.ok(!/NB_COL|NB_S_COL/.test(brickAbiWGSL(calm)));
  const text = brickAbiWGSL(col);
  for (const name of ["NB_S_COL", "NB_COL_WORDS", "NB_COL_Q", "NB_COL_CHI", "NB_COL_CHI_PREV", "NB_COL_COEF", "NB_COL_PAGE", "NB_S_COL_GLOBAL"]) assert.match(text, new RegExp(`const ${name}:`));
});
