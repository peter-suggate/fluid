/**
 * The particle skin (brick-detail-skin*.ts), on the CPU:
 * - the field: the Zhu–Bridson surface of the undrawn records united with the parent's drawn φ (mirrored here from
 *   the shader's text). A synthetic weir stream a cell across, the level set all air over it, encloses about the
 *   records' volume (h³ / 8 each); under a resolved surface (every record inside the drawn liquid) the field is the
 *   parent's φ, unchanged;
 * - the mask: a tile's undrawn volume and its positive part, gated by their share of the tile's records: a resolved
 *   surface's sampling noise turns nothing on, its own tile or a neighbour; a stream does;
 * - the mesh contract: the side walls and the lid capped, the floor open, the pool the budget's;
 * - the scene: the budget validates, the skin and a detail engine are refused together, a skin change re-seeds, the
 *   uniform engine refuses it, monsoon-market-awning draws it, the teaser and the crown do not.
 */
import assert from "node:assert/strict";
import test from "node:test";
import { sceneDocument } from "../../core/scene-definition";
import { getSceneDefinition } from "../../core/scenes";
import { NBFLIP_TEASER_SCENE_ID } from "../../core/nbflip-paper-scenes";
import { validateScene, type SceneDescription } from "../../core/model";
import { detailRegionRefusal } from "../../core/refinement-regions";
import { sceneEditRequiresReset } from "../../core/webgpu-renderer";
import { BrickLayout } from "./brick-abi";
import { fluidLayout } from "./fluid-grid.wgsl";
import { DETAIL_THIN_MIN, DETAIL_THIN_RECORDS, DETAIL_THIN_SHARE } from "./brick-detail-alloc.wgsl";
import { brickSkinSpec, SKIN_TILE_VERTICES } from "./brick-detail-skin";
import { brickSkinDispatches, brickSkinWGSL, brickSkinWords, SKIN_RADIUS, SKIN_RECORD_RADIUS, SKIN_V } from "./brick-detail-skin.wgsl";
import "../index";

const METHOD = "uniform-narrow-band-flip";
const doc = (id: string, fluid: Partial<SceneDescription["fluid"]> = {}): SceneDescription => {
  const scene = sceneDocument(getSceneDefinition(id));
  return { ...scene, fluid: { ...scene.fluid, ...fluid } };
};
const teaser = (fluid: Partial<SceneDescription["fluid"]> = {}) => doc(NBFLIP_TEASER_SCENE_ID, fluid);

const L = new BrickLayout({ lattice: [64, 64, 64], box: [64, 64, 64], f: 512, c: 8, b: 16, k: 0, particles: 1024 });
const layout = { cells: [64, 64, 64] as [number, number, number], budget: 32 };
const code = brickSkinWGSL(L, layout, { dt_s: 1 / 60, h_m: 0.01, runAt: fluidLayout(L).fcell.RUN, origin_m: [0, 0, 0], far_m: 1 });

type V3 = readonly [number, number, number];
/** skField's vertex φ (h): the Zhu–Bridson surface of the undrawn records within SKIN_RADIUS, united with the parent's. */
function skinPhi(x: V3, records: readonly V3[], parent: (x: V3) => number): number {
  let W = 0; const acc = [0, 0, 0];
  for (const y of records) {
    if (!(parent(y) > 0)) continue; // drawn: inside the parent's liquid
    const s2 = ((y[0] - x[0]) ** 2 + (y[1] - x[1]) ** 2 + (y[2] - x[2]) ** 2) / SKIN_RADIUS ** 2;
    if (s2 < 1) { const w = (1 - s2) ** 3; W += w; for (let a = 0; a < 3; a++) acc[a] += w * y[a]!; }
  }
  const phi = parent(x);
  return W > 0 ? Math.min(phi, Math.hypot(x[0] - acc[0]! / W, x[1] - acc[1]! / W, x[2] - acc[2]! / W) - SKIN_RECORD_RADIUS) : phi;
}

/** A deterministic jitter in [0, 1). */
const jitter = (k: number) => { const s = Math.sin(k * 12.9898 + 78.233) * 43758.5453; return s - Math.floor(s); };

test("the field: a stream's skin encloses its records' volume; a resolved surface's is the parent's", () => {
  // The mirror is the shader's.
  assert.ok(code.includes("let phi=mix(mix(mix(cv[0],cv[1],f.x),mix(cv[2],cv[3],f.x),f.y),mix(mix(cv[4],cv[5],f.x),mix(cv[6],cv[7],f.x),f.y),f.z);\n      if(phi<=0.0){continue;}"), "undrawn: outside the drawn liquid where it stands");
  assert.ok(code.includes("if(top<=0.0){continue;}"), "a cell the drawn liquid holds whole holds none");
  assert.ok(code.includes("let y=skUnpack(wgPos[i]);let d=y-q;let s2=dot(d,d)/(SK_R*SK_R);") && code.includes("let a=1.0-s2;let wv=a*a*a;W+=wv;acc+=wv*y;"), "k(s) = (1 − s²)³");
  assert.ok(code.includes("wgPhi[k]=skVertexPhi(4*T-vec3i(1)+vec3i(i32(k%7u),i32((k/7u)%7u),i32(k/49u)));"), "the parent's vertices under the tile");
  assert.ok(code.includes("if(W>0.0){phi=min(phi,length(q-acc/W)-SK_RP);}"), "united with the parent's");
  assert.ok(code.includes(`const SK_R:f32=${SKIN_RADIUS.toFixed(4)};const SK_RP:f32=${SKIN_RECORD_RADIUS.toFixed(6)};`));
  assert.ok(Math.abs((4 / 3) * Math.PI * SKIN_RECORD_RADIUS ** 3 - 1 / DETAIL_THIN_RECORDS) < 1e-12, "a record's sphere is its volume");
  // A weir's stream as the thin trigger's test takes it (brick-detail.test.ts): a column of cells a third full,
  // three records an h of it, stratified along it (a record a third of an h, jittered within it) within 0.3 h of its
  // axis (x = z = 8.5, vertical, 16 h long); the level set all air over it (+0.5 h, a cell's half out, as over a
  // stream it lost). Its skin over the middle 8 h against its records. (The skin draws a stream thinner than a cell
  // as a tube of about a record's radius, 0.31 h, about the cell's third: a stream of more records an h is drawn
  // thinner than its volume, until the level set draws it.)
  const air = () => 0.5, records: V3[] = [];
  for (let k = 0; k < 48; k++) {
    const r = 0.3 * Math.sqrt(jitter(3 * k)), a = 2 * Math.PI * jitter(3 * k + 1);
    records.push([8.5 + r * Math.cos(a), (k + jitter(3 * k + 2)) / 3, 8.5 + r * Math.sin(a)]);
  }
  // The volume the mesh encloses: the field on its h / 4 vertices, trilinear between them (sampled at h / 16).
  const n = [17, 33, 17], at = (i: number, j: number, k: number) => i + n[0]! * (j + n[1]! * k), fine: number[] = [];
  for (let k = 0; k < n[2]!; k++) for (let j = 0; j < n[1]!; j++) for (let i = 0; i < n[0]!; i++) fine.push(skinPhi([6.5 + i / 4, 4 + j / 4, 6.5 + k / 4], records, air));
  let inside = 0;
  for (let k = 0; k < 16; k++) for (let j = 0; j < 32; j++) for (let i = 0; i < 16; i++)
    for (let c = 0; c < 64; c++) {
      const f = [((c & 3) + 0.5) / 4, (((c >> 2) & 3) + 0.5) / 4, ((c >> 4) + 0.5) / 4];
      let phi = 0;
      for (let e = 0; e < 8; e++) { const b = [e & 1, (e >> 1) & 1, e >> 2]; phi += fine[at(i + b[0]!, j + b[1]!, k + b[2]!)]! * b.reduce((w, v, a) => w * (v ? f[a]! : 1 - f[a]!), 1); }
      if (phi < 0) inside++;
    }
  const skin = inside / 64 ** 2, held = records.filter(y => y[1] >= 4 && y[1] < 12).length / DETAIL_THIN_RECORDS;
  // 2026-11-29: 0.75 of it (the tube's 0.31 h against the records' 0.35 h, its mean position's sampling noise).
  assert.ok(skin / held > 0.7 && skin / held < 1.05, `the skin's ${skin.toFixed(3)} h³ against the records' ${held.toFixed(3)}`);
  // A resolved surface: a pool's records below its drawn surface (φ = y − 8): none undrawn, the field the parent's.
  const pool = (x: V3) => x[1] - 8, below: V3[] = Array.from({ length: 4096 }, (_, k) => [16 * jitter(3 * k), 7.98 * jitter(3 * k + 1), 16 * jitter(3 * k + 2)]);
  for (let j = 0; j < 64; j++) { const x: V3 = [4 + jitter(j), 6 + j / 16, 4 + jitter(j + 99)]; assert.equal(skinPhi(x, below, pool), pool(x)); }
});

/** skThin's tile: its undrawn volume and positive part (cells), each counted where it is its share of the records'. */
function tile(cells: readonly { n: number; phi: number }[]) {
  let u = 0, pos = 0, rec = 0;
  for (const { n, phi } of cells) { const d = n / DETAIL_THIN_RECORDS - Math.min(1, Math.max(0, 0.5 - phi)); u += d; rec += n; if (d > 0) pos += d; }
  const share = DETAIL_THIN_SHARE * rec / DETAIL_THIN_RECORDS;
  return { undrawn: u >= share ? u : 0, positive: pos >= share ? pos : 0 };
}

test("the mask: a resolved surface's noise turns nothing on; a stream does", () => {
  assert.ok(code.includes("let d=f32(r.y-r.x)/SK_REC-clamp(0.5-0.125*mean,0.0,1.0);"), "records less the drawn fill");
  assert.ok(code.includes("var mean=select(0.0,u,u>=SK_SHARE*f32(atomicLoad(&wgR[lane]))/SK_REC)"), "the undrawn volume past its share");
  assert.ok(code.includes("select(0.0,pos,pos>=SK_SHARE*f32(atomicLoad(&wgR[lane]))/SK_REC)"), "the neighbours' claim past its share");
  assert.ok(code.includes("bitcast<f32>(atomicLoad(&sk[at+3u]))<=0.0){continue;}"), "a neighbour without it stays off");
  // A pond's surface: 64 cells straddling φ = 0, half full with the band's sampling noise (records 3-5).
  const surface = tile(Array.from({ length: 64 }, (_, k) => ({ n: 3 + (k % 3), phi: 0 })));
  assert.deepEqual(surface, { undrawn: 0, positive: 0 }, "no thin tile and no claim");
  // A weir's stream: 16 cells a third full, the level set's vertices air.
  const stream = tile(Array.from({ length: 16 }, () => ({ n: 3, phi: 0.5 })));
  assert.ok(stream.undrawn >= DETAIL_THIN_MIN && stream.positive > 0);
  // Where it lands: 16 cells of the stream above 48 of the pool's resolved surface: claimed by its thin neighbour.
  const landing = tile([...Array.from({ length: 16 }, () => ({ n: 3, phi: 0.5 })), ...Array.from({ length: 48 }, (_, k) => ({ n: 3 + (k % 3), phi: 0 }))]);
  assert.ok(landing.positive > 0, "the landing is claimed");
});

test("the mesh: the floor open, the side walls and lid capped, the budget's pools", () => {
  assert.match(code, /SK_CLOSED_LO:vec3<bool>=vec3<bool>\(true,false,true\)/, "the floor is open");
  assert.match(code, /SK_CLOSED_HI:vec3<bool>=vec3<bool>\(true,true,true\)/);
  assert.ok(code.includes("if(any((v<vec3i(0))&SK_CLOSED_LO)||any((v>SK_FC)&SK_CLOSED_HI)){return SK_FAR/SK_HM;}"), "air past a capped face");
  assert.ok(code.includes("if(r+total<=capacity){b=r;atomicAdd(&args[0],total);}else{atomicOr(&args[5],1u);}"), "a full pool is flagged, never overrun");
  const d = brickSkinDispatches(L, layout);
  assert.deepEqual(d.map(([e]) => e), ["skClear", "skThin", "skMark", "skField", "skMesh"]);
  assert.deepEqual(d[3]![1], [layout.budget, 1, 1], "a workgroup an on tile");
  // The budget's, never the container's: the same budget on a bigger container differs only by the ON plane.
  const big = brickSkinWords(L, { ...layout, cells: [256, 256, 256] }), small = brickSkinWords(L, layout);
  assert.equal(big.store - big.on, 64 ** 3 / 32);
  assert.equal(big.words - big.plane, small.words - small.plane);
  assert.equal(SKIN_V, 19);
  assert.equal(SKIN_TILE_VERTICES % 3, 0, "whole triangles");
});

test("the scene: validation, refusal, re-seeding, the scenes that draw it", () => {
  const scene = teaser();
  assert.deepEqual(validateScene(teaser({ particleSkin: {} })), validateScene(scene));
  assert.deepEqual(validateScene(teaser({ particleSkin: { budget: 64 } })), validateScene(scene));
  for (const budget of [0, 1.5, 70000]) assert.ok(validateScene(teaser({ particleSkin: { budget } })).some(e => /Particle skin budget/.test(e)), `budget ${budget}`);
  assert.ok(validateScene(teaser({ particleSkin: {}, automaticDetail: { factor: 4 } })).some(e => /particle skin or automatic detail/.test(e)));
  assert.throws(() => brickSkinSpec(teaser({ particleSkin: {}, automaticDetail: { factor: 4 } }), [64, 64, 64], [0, 0, 0], 1), /one detail surface/);
  assert.ok(sceneEditRequiresReset(scene, teaser({ particleSkin: {} }), METHOD), "the skin is built with the solver");
  assert.ok(sceneEditRequiresReset(teaser({ particleSkin: {} }), teaser({ particleSkin: { budget: 64 } }), METHOD));
  assert.match(detailRegionRefusal(teaser({ particleSkin: {} }), "The uniform engine")!, /cannot draw the particle skin/);
  assert.equal(brickSkinSpec(doc("monsoon-market-awning"), [64, 64, 64], [0, 0, 0], 1)?.layout.budget, 256, "the awning's weir streams");
  for (const id of [NBFLIP_TEASER_SCENE_ID, "cm12-figure-6"]) assert.equal(brickSkinSpec(doc(id), [64, 64, 64], [0, 0, 0], 1), undefined, `${id} draws no skin`);
});
