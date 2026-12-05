/** The cloth's solid field on a coarse scene lattice: its band covers sqrt(3) cells as well as the contact's need. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { createEmptyScene } from '../core/empty-scene';
import { sceneCellSizes_m } from '../core/scene-lattice';
import { buildClothSceneField, clothContactBand, clothFieldBand } from './scene-contact';
import { sampleClothSolidField } from './contact/solid-field';

test('a coarse scene lattice bakes the cloth field with a band of at least sqrt(3) cells; a fine one keeps the contact band', () => {
  const r = 2e-3;
  assert.equal(clothFieldBand(r, 0.02), clothContactBand(r), 'a fine lattice keeps the contact band');
  for (const cell of [0.125, 0.25]) {
    const scene = createEmptyScene({ extents_m: { x: 4, y: 2, z: 4 }, finestCellSize_m: cell }); scene.scenery = undefined;
    const h = sceneCellSizes_m(scene)[0];
    const field = buildClothSceneField(scene, [0, 1, 0], r);
    assert.equal(field.cell, h);
    assert.ok(field.band >= Math.sqrt(3) * h && field.band >= clothContactBand(r), `band ${field.band} m on a ${h} m lattice`);
    // The container's floor (world y 0, cloth-local -1) is a lattice-box face, so the field is exact above it.
    for (const above of [0, 0.05, 0.1]) {
      const at = sampleClothSolidField(field, [0.3, -1 + above, 0.2]);
      assert.ok(at.stored && Math.abs(at.phi - above) < 1e-9 && Math.abs(at.grad[1] - 1) < 1e-9, `${above} m above the floor reads ${at.phi}`);
    }
  }
});
