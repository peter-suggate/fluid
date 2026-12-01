/**
 * The particle skin (brick-detail-skin*.ts), on the CPU:
 * - the field: the Zhu–Bridson surface of the undrawn records, each record's kernel anisotropic, united with the
 *   parent's drawn φ (mirrored here from the shader's text). A synthetic weir stream a cell across, the level set all air over it, encloses about the
 *   records' volume (h³ / 8 each); under a resolved surface (every record inside the drawn liquid) the field is the
 *   parent's φ, unchanged;
 * - the mask: a tile's undrawn volume, gated by its share of the tile's records, and its surface cells' net undrawn
 *   volume, a thin tile's neighbours' claim: a resolved surface's sampling noise turns nothing on, its own tile or a
 *   neighbour; a stream does, and its landing in a pool whose records outnumber its own;
 * - the mesh contract: the side walls and the lid capped, the floor open, the pool the budget's; each triangle wound
 *   as the table winds it (outward, never by its normals' vote), its normals' edge component the edge's own difference;
 * - the scene: the budget validates, the skin and a detail engine are refused together, a skin change re-seeds, the
 *   uniform engine refuses it, monsoon-market-awning draws it, the teaser and the crown do not.
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { sceneDocument } from "../../core/scene-definition";
import { getSceneDefinition } from "../../core/scenes";
import { NBFLIP_TEASER_SCENE_ID } from "../../core/nbflip-paper-scenes";
import { validateScene, type SceneDescription } from "../../core/model";
import { detailRegionRefusal } from "../../core/refinement-regions";
import { sceneEditRequiresReset } from "../../core/webgpu-renderer";
import { BrickLayout } from "./brick-abi";
import { fluidLayout } from "./fluid-grid.wgsl";
import { DETAIL_HOLD_BINS, DETAIL_THIN_MIN, DETAIL_THIN_RECORDS, DETAIL_THIN_SHARE } from "./brick-detail-alloc.wgsl";
import { brickSkinSpec, SKIN_TILE_VERTICES } from "./brick-detail-skin";
import { brickSkinDispatches, brickSkinWGSL, brickSkinWords, SKIN_ANISO_RADIUS, SKIN_ANISO_RATIO, SKIN_CLAIM_CELLS, SKIN_MIN_NEIGHBOURS, SKIN_RADIUS, SKIN_REACH, SKIN_RECORD_RADIUS, SKIN_V } from "./brick-detail-skin.wgsl";
import { marchingCubesLookupWGSL } from "../../core/marching-cubes-lookup.wgsl";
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
/** A symmetric 3×3's largest eigenvalue (skLambdaMax's closed form). */
function lambdaMax(c00: number, c01: number, c02: number, c11: number, c12: number, c22: number): number {
  const q = (c00 + c11 + c22) / 3, p2 = (c00 - q) ** 2 + (c11 - q) ** 2 + (c22 - q) ** 2 + 2 * (c01 ** 2 + c02 ** 2 + c12 ** 2);
  if (p2 < 1e-20) return q;
  const p = Math.sqrt(p2 / 6), [b00, b11, b22, b01, b02, b12] = [(c00 - q) / p, (c11 - q) / p, (c22 - q) / p, c01 / p, c02 / p, c12 / p];
  const r = Math.min(1, Math.max(-1, 0.5 * (b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02))));
  return q + 2 * p * Math.cos(Math.acos(r) / 3);
}

/** A record's kernel metric G (skField's): its undrawn neighbours' spread within SKIN_RADIUS, the least axes lifted
 * by 1 / SKIN_ANISO_RATIO² of its most, a SKIN_ANISO_RADIUS sphere's volume. [G00, G11, G22, G01, G02, G12]. */
function kernel(y0: V3, undrawn: readonly V3[]): number[] | undefined {
  let W = 0; const m = [0, 0, 0], xx = [0, 0, 0], xy = [0, 0, 0];
  for (const y of undrawn) {
    const d = [y[0] - y0[0], y[1] - y0[1], y[2] - y0[2]] as const, a = Math.max(1 - (d[0] ** 2 + d[1] ** 2 + d[2] ** 2) / SKIN_RADIUS ** 2, 0), w = a ** 3;
    W += w; for (let k = 0; k < 3; k++) { m[k] += w * d[k]!; xx[k] += w * d[k]! ** 2; } xy[0] += w * d[0] * d[1]; xy[1] += w * d[0] * d[2]; xy[2] += w * d[1] * d[2];
  }
  const mu = m.map(v => v / W), cxx = xx.map((v, k) => v / W - mu[k]! ** 2), cxy = [xy[0]! / W - mu[0]! * mu[1]!, xy[1]! / W - mu[0]! * mu[2]!, xy[2]! / W - mu[1]! * mu[2]!];
  const lm = Math.max(lambdaMax(cxx[0]!, cxy[0]!, cxy[1]!, cxx[1]!, cxy[2]!, cxx[2]!), 1e-12);
  const c = cxx.map(v => v / lm + 1 / SKIN_ANISO_RATIO ** 2), o = cxy.map(v => v / lm);
  const jd = [c[1]! * c[2]! - o[2]! ** 2, c[0]! * c[2]! - o[1]! ** 2, c[0]! * c[1]! - o[0]! ** 2];
  const jo = [o[1]! * o[2]! - o[0]! * c[2]!, o[0]! * o[2]! - o[1]! * c[1]!, o[0]! * o[1]! - c[0]! * o[2]!];
  const det = c[0]! * jd[0]! + o[0]! * jo[0]! + o[1]! * jo[1]!, k = Math.cbrt(det) / (SKIN_ANISO_RADIUS ** 2 * det);
  // Too few neighbours: drawn by neither surface.
  return W < SKIN_MIN_NEIGHBOURS ? undefined : [...jd, ...jo].map(v => k * v);
}

/** skField's vertex φ (h): the Zhu–Bridson surface of the undrawn records, each record's kernel its own (kernel()),
 * united with the parent's. */
function skinPhi(x: V3, records: readonly V3[], parent: (x: V3) => number): number {
  const phi = parent(x);
  if (phi <= -SKIN_RECORD_RADIUS) return phi;
  const undrawn = records.filter(y => parent(y) > 0); // drawn: inside the parent's liquid
  let W = 0; const acc = [0, 0, 0];
  for (const y of undrawn) {
    const d = [y[0] - x[0], y[1] - x[1], y[2] - x[2]] as const;
    if (Math.hypot(...d) > SKIN_REACH) continue;
    const g = kernelOf(y, undrawn);
    if (!g) continue;
    const s2 = g[0]! * d[0] ** 2 + g[1]! * d[1] ** 2 + g[2]! * d[2] ** 2 + 2 * (g[3]! * d[0] * d[1] + g[4]! * d[0] * d[2] + g[5]! * d[1] * d[2]);
    if (s2 < 1) { const w = (1 - s2) ** 3; W += w; for (let a = 0; a < 3; a++) acc[a] += w * d[a]!; }
  }
  return W > 0 ? Math.min(phi, Math.hypot(acc[0]! / W, acc[1]! / W, acc[2]! / W) - SKIN_RECORD_RADIUS) : phi;
}
const kernels = new Map<V3, number[] | undefined>();
const kernelOf = (y: V3, undrawn: readonly V3[]) => { if (!kernels.has(y)) kernels.set(y, kernel(y, undrawn)); return kernels.get(y); };

/** A deterministic jitter in [0, 1). */
const jitter = (k: number) => { const s = Math.sin(k * 12.9898 + 78.233) * 43758.5453; return s - Math.floor(s); };

test("the field: a stream's skin encloses its records' volume; a resolved surface's is the parent's", () => {
  // The mirror is the shader's.
  assert.ok(code.includes("let phi=mix(mix(mix(cv[0],cv[1],f.x),mix(cv[2],cv[3],f.x),f.y),mix(mix(cv[4],cv[5],f.x),mix(cv[6],cv[7],f.x),f.y),f.z);\n      if(phi<=0.0){continue;}"), "undrawn: outside the drawn liquid where it stands");
  assert.ok(code.includes("if(top<=0.0){continue;}"), "a cell the drawn liquid holds whole holds none");
  assert.ok(code.includes("let d=skUnpack(wgPos[i])-y0;let a=max(1.0-dot(d,d)/(SK_R*SK_R),0.0);let wv=a*a*a;") && code.includes("W+=wv;m1+=wv*d;mxx+=wv*d*d;mxy+=wv*vec3f(d.x*d.y,d.x*d.z,d.y*d.z);"), "a record's neighbours' spread, k(s) = (1 − s²)³");
  assert.ok(code.includes("let c=cxx/lm+vec3f(1.0/(SK_KR*SK_KR));let o=cxy/lm;"), "the least axes lifted");
  assert.ok(code.includes("let det=c.x*jd.x+o.x*jo.x+o.y*jo.y;let k=pow(det,1.0/3.0)/(SK_RV*SK_RV*det);"), "a sphere's volume");
  assert.ok(code.includes("let s0=dot(d,g);") && code.includes("{let a=max(1.0-(s0+hx+hy+hz+exy+exz+eyz),0.0);P7+=(a*a*a)*d4;}"), "the block's corners: (d − δ)ᵀ G (d − δ)");
  assert.ok(code.includes("if(max(max(max(p0,p1),max(p2,p3)),max(max(p4,p5),max(p6,p7)))>-SK_RP){"), "deep in the drawn liquid, the parent's");
  assert.ok(code.includes("wgPhi[k]=skVertexPhi(4*T-vec3i(1)+vec3i(i32(k%7u),i32((k/7u)%7u),i32(k/49u)));"), "the parent's vertices under the tile");
  assert.ok(code.includes("var phi=p7;if(P7.w>0.0){phi=min(phi,length(P7.xyz/P7.w-SK_DF*vec3f(1.0,1.0,1.0))-SK_RP);}"), "united with the parent's");
  assert.ok(code.includes(`const SK_REACH:f32=${SKIN_REACH.toFixed(6)};const SK_KR:f32=${SKIN_ANISO_RATIO.toFixed(4)};const SK_WMIN:f32=${SKIN_MIN_NEIGHBOURS.toFixed(4)};const SK_RV:f32=${SKIN_ANISO_RADIUS.toFixed(4)};`));
  assert.ok(code.includes(`const SK_R:f32=${SKIN_RADIUS.toFixed(4)};const SK_RP:f32=${SKIN_RECORD_RADIUS.toFixed(6)};`));
  assert.ok(SKIN_REACH <= SKIN_RADIUS, "a kernel within its gather");
  assert.ok(Math.abs((4 / 3) * Math.PI * SKIN_RECORD_RADIUS ** 3 - 1 / DETAIL_THIN_RECORDS) < 1e-12, "a record's sphere is its volume");
  // A weir's stream as the thin trigger's test takes it (brick-detail.test.ts): a column of cells a third full,
  // three records an h of it, stratified along it (a record a third of an h, jittered within it) within 0.3 h of its
  // axis (x = z = 8.5, vertical, 16 h long); the level set all air over it (+0.5 h, a cell's half out, as over a
  // stream it lost). Its skin over the middle 8 h against its records.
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
  // 2026-11-29: 0.97 of it (an isotropic 2 h kernel drew 0.75: a tube of a record's radius).
  assert.ok(skin / held > 0.9 && skin / held < 1.1, `the skin's ${skin.toFixed(3)} h³ against the records' ${held.toFixed(3)}`);
  // Spray: a lone record and a pair draw nothing (a record's sphere is a few facets at h / 4); a droplet of four within
  // h / 2 does.
  assert.ok(code.includes("let gd=k*jd*vec3f(select(1.0,-1.0,W<SK_WMIN),1.0,1.0);") && code.includes("if(g.x<0.0){wgRaw[r].x=pack2x16float(vec2f(-g.x,g.y));wgPos[r]=vec2u(0u,wgPos[r].y&0xffff0000u);}"), "too few neighbours: moved out of reach");
  const droplet = (recs: V3[]) => Math.min(...Array.from({ length: 125 }, (_, k) => skinPhi([3 + (k % 5) / 4, 3 + (Math.floor(k / 5) % 5) / 4, 3 + Math.floor(k / 25) / 4], recs, air)));
  assert.ok(droplet([[3.5, 3.5, 3.5]]) >= 0.5 && droplet([[3.5, 3.5, 3.5], [4, 3.5, 3.5]]) >= 0.5, "a record and a pair: the parent's air");
  assert.ok(droplet([[3.3, 3.3, 3.3], [3.7, 3.3, 3.3], [3.5, 3.7, 3.3], [3.5, 3.5, 3.7]]) < -0.2, "four records: a droplet");
  // A resolved surface: a pool's records below its drawn surface (φ = y − 8): none undrawn, the field the parent's.
  const pool = (x: V3) => x[1] - 8, below: V3[] = Array.from({ length: 4096 }, (_, k) => [16 * jitter(3 * k), 7.98 * jitter(3 * k + 1), 16 * jitter(3 * k + 2)]);
  for (let j = 0; j < 64; j++) { const x: V3 = [4 + jitter(j), 6 + j / 16, 4 + jitter(j + 99)]; assert.equal(skinPhi(x, below, pool), pool(x)); }
});

/** skThin's tile: its undrawn volume (cells) where it is its share of the records', the thin trigger; its surface
 * cells' (a presented vertex in air, top > 0) net undrawn volume, the neighbours' claim; and the claim before
 * 2026-12-01 (the positive part past the same share). A cell: its records n, its presented vertices' mean φ̄ and most. */
function tile(cells: readonly { n: number; phi: number; top: number }[]) {
  let u = 0, pos = 0, rec = 0, surface = 0;
  for (const { n, phi, top } of cells) { const d = n / DETAIL_THIN_RECORDS - Math.min(1, Math.max(0, 0.5 - phi)); u += d; rec += n; if (d > 0) pos += d; if (top > 0) surface += d; }
  const share = DETAIL_THIN_SHARE * rec / DETAIL_THIN_RECORDS;
  return { undrawn: u >= share ? u : 0, surface, before: pos >= share ? pos : 0 };
}
const claims = (t: { surface: number }, wasOn = false) => t.surface >= SKIN_CLAIM_CELLS * (wasOn ? Math.pow(2, -DETAIL_HOLD_BINS / 4) : 1);

test("the mask: a resolved surface's noise turns nothing on; a stream does, and its landing in a pool", () => {
  assert.ok(code.includes("let d=f32(r.y-r.x)/SK_REC-clamp(0.5-0.125*mean,0.0,1.0);"), "records less the drawn fill");
  assert.ok(code.includes("var mean=select(0.0,u,u>=SK_SHARE*f32(atomicLoad(&wgR[lane]))/SK_REC)"), "the undrawn volume past its share");
  assert.ok(code.includes("if(top>0.0){atomicAdd(&wgS[t],fd);}") && code.includes("atomicStore(&sk[at+3u],bitcast<u32>(surf));"), "the surface cells' net undrawn volume");
  assert.ok(code.includes("if(!(bitcast<f32>(atomicLoad(&sk[at+3u]))>=SK_CLAIM*select(1.0,SK_HOLD,atomicLoad(&sk[at+4u])==prev))){continue;}"), "the neighbours' claim, held a frame on");
  assert.ok(Math.abs(SKIN_CLAIM_CELLS - DETAIL_THIN_MIN * Math.pow(2, -DETAIL_HOLD_BINS / 4)) < 1e-12, "the trigger's hold level");
  // A pond's surface: 64 cells straddling φ = 0 (half full), short of their fill by the band's sampling (records 2-5).
  const pond = (k: number) => ({ n: 2 + (k % 4), phi: 0, top: 0.9 }), deep = (k: number) => ({ n: 7 + (k % 3), phi: -2, top: -1.5 });
  const surface = tile(Array.from({ length: 64 }, (_, k) => pond(k)));
  assert.equal(surface.undrawn, 0, "not thin");
  assert.ok(!claims(surface, true), "not claimed, even held");
  // Its noise reaching up (a splash's record a cell, a few cells) beside its deficit: not claimed.
  assert.ok(!claims(tile([...Array.from({ length: 4 }, () => ({ n: 1, phi: 0.6, top: 1.1 })), ...Array.from({ length: 60 }, (_, k) => pond(k))]), true));
  // A weir's stream: 16 cells a third full, the level set's vertices air.
  const stream = tile(Array.from({ length: 16 }, () => ({ n: 3, phi: 0.5, top: 0.9 })));
  assert.ok(stream.undrawn >= DETAIL_THIN_MIN && claims(stream));
  // Where it lands: 16 cells of the stream above 48 of the pool's surface and 64 of its deep cells (their records
  // outnumber the stream's eleven to one): claimed by its thin neighbour; the share of all records claimed nothing.
  const landing = tile([...Array.from({ length: 16 }, () => ({ n: 3, phi: 0.5, top: 0.9 })), ...Array.from({ length: 48 }, (_, k) => pond(k)), ...Array.from({ length: 64 }, (_, k) => deep(k))]);
  assert.equal(landing.undrawn, 0, "the landing is not thin itself");
  assert.equal(landing.before, 0, "the claim before turned it off");
  assert.ok(claims(landing), "the landing is claimed");
  // The deep cells' noise is the pool's: a surplus there claims nothing.
  assert.ok(!claims(tile([...Array.from({ length: 64 }, (_, k) => pond(k)), ...Array.from({ length: 64 }, () => ({ n: 10, phi: -2, top: -1.5 }))]), true));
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

test("the mesh at opaque solids: the parent's, the level set alone (no contact faces), so the two meshes meet", () => {
  // The water's mesh contract (opaque solids open, contact faces w = 2 shaded as submerged receivers) has its contact
  // faces from a source's solid contour (staticContourGeometry / solidBoundary: the uniform engine's). The brick
  // parent's source is its presented vertices (brickPhi) alone, so its mesh wraps a pillar with the level set and its faces
  // there are w 1, the composite verifying the contact by the opaque surface behind (verifiedWaterSolidContact): 0 of
  // 794 124 parent vertices were w 2 on the teaser at t = 2 (2026-11-30). The skin draws in its place on the on
  // tiles, so it must do the same: a level-set vertex (w 1), its field the parent's φ united with the particles', no
  // solid term. A parent that gains contact faces fails here: the skin then needs the same solid input.
  const solver = readFileSync(new URL("./brick-solver.ts", import.meta.url), "utf8");
  const source = /this\.denseLevelSetVolumeSource = (\{[^;]*\});/.exec(solver)?.[1];
  assert.ok(source, "the brick solver's level-set source");
  assert.doesNotMatch(source, /staticContourGeometry|solidBoundary/, "the brick parent contours its level set alone");
  assert.match(source, /brickPhi: presentation\.phiSource, contourVertexPhi: true/, "the field the skin unites with");
  assert.ok(code.includes("return SurfaceVertex(vec4f(SK_ORIGIN+mix(vec3f(pa),vec3f(pb),t)*SK_FH,1.0),"), "a skin vertex is a level-set vertex (w 1)");
  assert.equal((code.match(/SurfaceVertex\(vec4f\(/g) ?? []).length, 1, "and the only kind the skin emits");
  assert.doesNotMatch(code, /var<storage,read> (solid|staticNeed)\b/, "no solid term in the skin's field");
});

test("the mesh's winding and normals: the table's, outward, through a sheet thinner than the normals' stencil", () => {
  // The kernel writes the table's order; a vote by the vertex normals inverted 1.6 % of the crown's faces (cm12-figure-6,
  // t = 1.1, 2026-11-30), where a sheet under two fine cells thick turns the central differences inward.
  assert.ok(code.includes("vertices[at]=va;vertices[at+1u]=vb;vertices[at+2u]=vc;"), "the table's winding");
  assert.ok(!code.includes("let geometric=cross("), "no vote by the normals");
  assert.ok(code.includes("let d=vec3f(pb-pa);var nn=mix(skGrad(j,T,pa),skGrad(j,T,pb),t);") && code.includes("nn+=d*(2.0*(fa-fb)/f32(SK_F)-dot(nn,d));"), "the edge's own difference");
  const table = (name: string) => [...marchingCubesLookupWGSL.split(`${name}=array<u32,256>(`)[1]!.split(")")[0]!.matchAll(/0x([0-9a-f]+)u/g)].map(m => parseInt(m[1]!, 16));
  const LO = table("MC_TRI_LO"), HI = table("MC_TRI_HI"), EA = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3], EB = [1, 2, 3, 0, 5, 6, 7, 4, 4, 5, 6, 7];
  const CORNER: V3[] = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]];
  const edge = (c: number, i: number) => i < 8 ? (LO[c]! >>> (4 * i)) & 15 : (HI[c]! >>> (4 * (i - 8))) & 15;
  const v3 = (a: readonly number[]): V3 => [a[0]!, a[1]!, a[2]!];
  const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  // The kernel's triangles of a cube (φ at its corners, in fine cells; mcCase's bit: air), in the table's order.
  const triangles = (phi: number[]) => {
    let c = 0; for (let k = 0; k < 8; k++) if (0.5 - phi[k]! < 0.5) c |= 1 << k;
    const out: [V3, V3, V3, number[]][] = [];
    for (let q = 0; q < HI[c]! >>> 28; q += 3) {
      const es = [0, 1, 2].map(i => edge(c, q + i)), v = es.map(e => { const t = phi[EA[e]!]! / (phi[EA[e]!]! - phi[EB[e]!]!); return v3(CORNER[EA[e]!]!.map((x, k) => x + t * (CORNER[EB[e]!]![k]! - x))); });
      out.push([v[0]!, v[1]!, v[2]!, es]);
    }
    return out;
  };
  // Every case with one air corner, or one liquid corner: the face's cross product points from the liquid to the air.
  for (let k = 0; k < 8; k++) for (const sign of [1, -1]) {
    const phi = CORNER.map((_, i) => (i === k ? 1 : -1) * sign * 0.5), tris = triangles(phi);
    assert.equal(tris.length, 1);
    const [a, b, c] = tris[0]!, out = sign > 0 ? sub(CORNER[k]!, a) : sub(a, CORNER[k]!);
    assert.ok(dot(cross(sub(b, a), sub(c, a)), out) > 0, `case of corner ${k}, ${sign > 0 ? "air" : "liquid"}: outward`);
  }
  // A sheet 0.3 fine cells thick about a fine vertex (φ = |y − 4.1| − 0.15, fine cells): the kernel's normal at
  // each crossing (the endpoints' central differences mixed, the edge component its own difference) faces out; the
  // central differences alone face in on the far side of the stencil.
  const f = (v: V3) => Math.abs(v[1] - 4.1) - 0.15, grad = (v: V3): V3 => v3([0, 1, 2].map(k => { const p = [...v], m = [...v]; p[k]!++; m[k]!--; return f(v3(p)) - f(v3(m)); }));
  let faces = 0, centralInward = 0;
  for (const y of [3, 4]) for (const x of [0, 1]) {
    const o: V3 = [x, y, 0], phi = CORNER.map(c => f([o[0] + c[0], o[1] + c[1], o[2] + c[2]]));
    for (const [a, b, c, es] of triangles(phi)) {
      faces++;
      const face = cross(sub(b, a), sub(c, a));
      assert.ok(Math.sign(face[1]) === (y === 4 ? 1 : -1), "the face outward (the liquid vertex y = 4 below the upper face, above the lower)");
      for (const e of es) {
        const pa = v3(CORNER[EA[e]!]!.map((v, k) => v + o[k]!)), pb = v3(CORNER[EB[e]!]!.map((v, k) => v + o[k]!)), t = f(pa) / (f(pa) - f(pb));
        const ga = grad(pa), gb = grad(pb), central = v3(ga.map((g, k) => g + t * (gb[k]! - g))), d = sub(pb, pa);
        const n = v3(central.map((g, k) => g + d[k]! * (2 * (f(pb) - f(pa)) - dot(central, d))));
        assert.ok(dot(n, face) > 0, "the kernel's normal faces out");
        if (dot(central, face) <= 0) centralInward++;
      }
    }
  }
  assert.equal(faces, 8, "two faces a cube, two sides of the sheet");
  assert.ok(centralInward > 0, "the central differences alone fail the thin sheet (the test bites)");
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
