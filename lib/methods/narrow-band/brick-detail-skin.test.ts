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
import { brickSkinDispatches, brickSkinWGSL, brickSkinWords, SKIN_FACTOR, SKIN_ANISO_RADIUS, SKIN_CONTINUE_WORD, SKIN_TILE_WORDS, SKIN_MASS_HALF, SKIN_ANISO_RATIO, SKIN_CLAIM_CELLS, SKIN_MIN_NEIGHBOURS, SKIN_OFFSET_MAX, SKIN_RADIUS, SKIN_REACH, SKIN_RECORD_RADIUS, SKIN_SMOOTH, SKIN_V } from "./brick-detail-skin.wgsl";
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
 * by 1 / SKIN_ANISO_RATIO² of its most, a SKIN_ANISO_RADIUS sphere's volume. [G00, G11, G22, G01, G02, G12]; and mu,
 * its neighbours' kernel-weighted mean less its position (the centres' smoothing). */
function kernel(y0: V3, undrawn: readonly V3[]): { G: number[]; mu: V3 } | undefined {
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
  return W < SKIN_MIN_NEIGHBOURS ? undefined : { G: [...jd, ...jo].map(v => k * v), mu: [mu[0]!, mu[1]!, mu[2]!] };
}

/** skField's and skMesh's field (h) over whole 4h tiles [t0, t1): the Zhu–Bridson surface of the undrawn records'
 * smoothed centres (each record's kernel its own, at its own position; the mean of x + λ (x̄ − x)), drawn at the tile's
 * offset δ (its own fine cubes' volume outside the drawn liquid equal to its share of the drawn records', eight cubes a
 * record, split by SKIN_MASS_HALF; SKIN_OFFSET_MAX at most), blended between tiles' centres by their shares, united with
 * the parent's. Returns φ at a
 * fine vertex (integer h / 4 coordinates) of the range. `before`: the skin before 2026-12-08 (no smoothing, no offset). */
function skinField(records: readonly V3[], parent: (x: V3) => number, t0: V3, t1: V3, before = false) {
  const undrawn = records.filter(y => parent(y) > 0); // drawn: inside the parent's liquid
  const lam = before ? 0 : SKIN_SMOOTH;
  const K = undrawn.flatMap(y => { const k = kernel(y, undrawn); return k ? [{ y, G: k.G, c: [y[0] + lam * k.mu[0], y[1] + lam * k.mu[1], y[2] + lam * k.mu[2]] as V3 }] : []; });
  const zb = (x: V3) => {
    let W = 0; const acc = [0, 0, 0];
    for (const { y, G: g, c } of K) {
      const d = [y[0] - x[0], y[1] - x[1], y[2] - x[2]] as const;
      if (Math.hypot(...d) > SKIN_REACH) continue;
      const s2 = g[0]! * d[0] ** 2 + g[1]! * d[1] ** 2 + g[2]! * d[2] ** 2 + 2 * (g[3]! * d[0] * d[1] + g[4]! * d[0] * d[2] + g[5]! * d[1] * d[2]);
      if (s2 < 1) { const w = (1 - s2) ** 3; W += w; for (let a = 0; a < 3; a++) acc[a] += w * (c[a]! - x[a]!); }
    }
    return W > 0 ? Math.hypot(acc[0]! / W, acc[1]! / W, acc[2]! / W) - SKIN_RECORD_RADIUS : Infinity;
  };
  const n = [0, 1, 2].map(a => 16 * (t1[a]! - t0[a]!) + 1), at = (v: V3) => (v[0] - 16 * t0[0]) + n[0]! * ((v[1] - 16 * t0[1]) + n[1]! * (v[2] - 16 * t0[2]));
  const Z = new Float64Array(n[0]! * n[1]! * n[2]!), Pp = new Float64Array(Z.length);
  for (let k = 0; k < n[2]!; k++) for (let j = 0; j < n[1]!; j++) for (let i = 0; i < n[0]!; i++) {
    const x: V3 = [4 * t0[0] + i / 4, 4 * t0[1] + j / 4, 4 * t0[2] + k / 4], q = i + n[0]! * (j + n[1]! * k);
    Pp[q] = parent(x); Z[q] = zb(x);
  }
  // The tiles' offsets and masses.
  const tiles = new Map<string, { delta: number; mass: number }>();
  for (let tz = t0[2]; tz < t1[2]; tz++) for (let ty = t0[1]; ty < t1[1]; ty++) for (let tx = t0[0]; tx < t1[0]; tx++) {
    // Its share of the records: each one's SKIN_MASS_HALF cube about its smoothed centre over the tile.
    const H = SKIN_MASS_HALF, mass = K.reduce((s, { c }) => s + [tx, ty, tz].reduce((p, t, a) => p * Math.max(0, Math.min(4 * t + 4, c[a]! + H) - Math.max(4 * t, c[a]! - H)) / (2 * H), 1), 0);
    const vals: number[] = [];
    for (let m = 0; m < 4096; m++) {
      // The tile's own fine cubes: the mean of a cube's corners (the trilinear field's mean over it, as the mesh takes
      // it), where the parent's φ at its centre is air.
      const v: V3 = [16 * tx + (m & 15), 16 * ty + ((m >> 4) & 15), 16 * tz + (m >> 8)];
      let z = 0;
      for (let e = 0; e < 8; e++) z += Math.min(Z[at([v[0] + (e & 1), v[1] + ((e >> 1) & 1), v[2] + (e >> 2)])]!, 1e4) / 8;
      if (parent([(v[0] + 0.5) / 4, (v[1] + 0.5) / 4, (v[2] + 0.5) / 4]) > 0 && z < SKIN_OFFSET_MAX + 0.5 / SKIN_FACTOR) vals.push(z);
    }
    // The volume (cubes) at offset δ: each cube's fill, clamp(1/2 − F (φ̄ − δ), 0, 1); its least δ holding the records'
    // (bisection; the shader interpolates it between its histogram's sums).
    const fill = (d: number) => vals.reduce((t, z) => t + Math.min(1, Math.max(0, 0.5 - SKIN_FACTOR * (z - d))), 0);
    const want = 8 * mass;
    let delta = SKIN_OFFSET_MAX;
    if (!before && want > 0 && fill(SKIN_OFFSET_MAX) > want) {
      let lo = -SKIN_RECORD_RADIUS - 0.5 / SKIN_FACTOR, hi = SKIN_OFFSET_MAX;
      for (let it = 0; it < 40; it++) { const mid = (lo + hi) / 2; if (fill(mid) < want) lo = mid; else hi = mid; }
      delta = hi;
    }
    if (before) delta = 0;
    tiles.set(`${tx},${ty},${tz}`, { delta, mass: before ? 1 : mass });
  }
  return (v: V3) => {
    const q = at(v), u = v.map(c => c / 16 - 0.5), l = u.map(Math.floor);
    let a = 0, w = 0;
    for (let e = 0; e < 8; e++) {
      const o = [e & 1, (e >> 1) & 1, e >> 2], t = tiles.get(`${l[0]! + o[0]!},${l[1]! + o[1]!},${l[2]! + o[2]!}`);
      const x = o.reduce((p, b, i) => p * (b ? u[i]! - l[i]! : 1 - (u[i]! - l[i]!)), 1) * (t?.mass ?? 0);
      a += x * (t?.delta ?? 0); w += x;
    }
    return Math.min(Pp[q]!, Z[q]! - (w > 0 ? a / w : 0));
  };
}

/** skMesh's continuation marks: tile T's neighbours (offsets) sharing a boundary vertex (fine, 16 T .. 16 T + 16 an
 * axis) where the united field holds liquid and the parent's φ is air. */
function continuations(phi: (v: V3) => number, parent: (x: V3) => number, T: V3) {
  const marked = new Set<string>();
  for (let k = 0; k <= 16; k++) for (let j = 0; j <= 16; j++) for (let i = 0; i <= 16; i++) {
    const m = [i, j, k];
    if (!m.some(c => c === 0 || c === 16)) continue;
    const v: V3 = [16 * T[0] + i, 16 * T[1] + j, 16 * T[2] + k];
    if (!(phi(v) < 0 && parent([v[0] / 4, v[1] / 4, v[2] / 4]) > 0)) continue;
    const axes = m.map(c => [...(c === 0 ? [-1] : []), 0, ...(c === 16 ? [1] : [])]);
    for (const x of axes[0]!) for (const y of axes[1]!) for (const z of axes[2]!) if (x || y || z) marked.add(`${x},${y},${z}`);
  }
  return marked;
}

/** A deterministic jitter in [0, 1). */
const jitter = (k: number) => { const s = Math.sin(k * 12.9898 + 78.233) * 43758.5453; return s - Math.floor(s); };

/** The volume (h³) a field encloses over a box of fine vertices [v0, v1) (trilinear between them, sampled at h / 16). */
function enclosed(phi: (v: V3) => number, v0: V3, v1: V3): number {
  let inside = 0;
  for (let k = v0[2]; k < v1[2]; k++) for (let j = v0[1]; j < v1[1]; j++) for (let i = v0[0]; i < v1[0]; i++) {
    const c8 = [0, 1, 2, 3, 4, 5, 6, 7].map(e => phi([i + (e & 1), j + ((e >> 1) & 1), k + (e >> 2)]));
    for (let c = 0; c < 64; c++) {
      const f = [((c & 3) + 0.5) / 4, (((c >> 2) & 3) + 0.5) / 4, ((c >> 4) + 0.5) / 4];
      let p = 0; for (let e = 0; e < 8; e++) p += c8[e]! * [e & 1, (e >> 1) & 1, e >> 2].reduce((w, b, a) => w * (b ? f[a]! : 1 - f[a]!), 1);
      if (p < 0) inside++;
    }
  }
  return inside / 64 ** 2;
}
/** A slice's (fine vertices at height j) inside area (h²) and isoperimetric ratio (its inside/outside edges against a
 * disc's of that area; 1 for a disc, more for a knobbed outline). */
function slice(phi: (v: V3) => number, j: number, v0: V3, v1: V3) {
  let A = 0, E = 0;
  for (let k = v0[2]; k < v1[2]; k++) for (let i = v0[0]; i < v1[0]; i++) {
    const a = phi([i, j, k]) < 0; if (a) A++;
    if (a !== (phi([i + 1, j, k]) < 0)) E++;
    if (a !== (phi([i, j, k + 1]) < 0)) E++;
  }
  return { area: A / 16, ratio: A > 0 ? E / (8 * Math.sqrt(A / Math.PI)) : 0 };
}

test("the field: a stream's skin encloses its records' volume, smooth and round; a resolved surface's is the parent's", () => {
  // The mirror is the shader's.
  assert.ok(code.includes("let phi=mix(mix(mix(cv[0],cv[1],f.x),mix(cv[2],cv[3],f.x),f.y),mix(mix(cv[4],cv[5],f.x),mix(cv[6],cv[7],f.x),f.y),f.z);\n      if(phi<=0.0){continue;}"), "undrawn: outside the drawn liquid where it stands");
  assert.ok(code.includes("if(top<=0.0){continue;}"), "a cell the drawn liquid holds whole holds none");
  assert.ok(code.includes("let d=skUnpack(wgPos[i])-y0;let a=max(1.0-dot(d,d)/(SK_R*SK_R),0.0);let wv=a*a*a;") && code.includes("W+=wv;m1+=wv*d;mxx+=wv*d*d;mxy+=wv*vec3f(d.x*d.y,d.x*d.z,d.y*d.z);"), "a record's neighbours' spread, k(s) = (1 − s²)³");
  assert.ok(code.includes("let c=cxx/lm+vec3f(1.0/(SK_KR*SK_KR));let o=cxy/lm;"), "the least axes lifted");
  assert.ok(code.includes("let det=c.x*jd.x+o.x*jo.x+o.y*jo.y;let k=pow(det,1.0/3.0)/(SK_RV*SK_RV*det);"), "a sphere's volume");
  assert.ok(code.includes("wgDisp[r]=skDispPack(SK_LAM*mu);"), "the centre smoothed by λ toward its neighbours' mean");
  assert.ok(code.includes("let ov=clamp(min(yc+SK_MH,vec3f(f32(SK_A+4)))-max(yc-SK_MH,vec3f(f32(SK_A))),vec3f(0.0),vec3f(2.0*SK_MH))/(2.0*SK_MH);") && code.includes("if(W>=SK_WMIN&&ov.x*ov.y*ov.z>0.0){atomicAdd(&wgMass,u32(round(ov.x*ov.y*ov.z*f32(((wgPos[r].y>>26u)+1u)*SK_MQ))));}"), "the tile's drawn mass: the drawing records' shares of it");
  assert.ok(code.includes("let d=skUnpack(wgPos[i])-q0;let d4=vec4f(d+skDispUnpack(wgDisp[i]),1.0);"), "the weight at the record, the mean of the smoothed centres");
  assert.ok(code.includes("let s0=dot(d,g);") && code.includes("{let a=max(1.0-(s0+hx+hy+hz+exy+exz+eyz),0.0);P7+=(a*a*a)*d4;}"), "the block's corners: (d − δ)ᵀ G (d − δ)");
  assert.ok(code.includes("if(max(max(max(p0,p1),max(p2,p3)),max(max(p4,p5),max(p6,p7)))>-(SK_RP+SK_DMAX)){"), "deep in the drawn liquid, the parent's");
  assert.ok(code.includes("var phi=SK_NOZB;if(P7.w>0.0){phi=length(P7.xyz/P7.w-SK_DF*vec3f(1.0,1.0,1.0))-SK_RP;}"), "the records' surface, none where no kernel reaches");
  assert.ok(code.includes("if(z<SK_DMAX+0.5/f32(SK_F)&&skParentF((vec3f(m)+0.5)/f32(SK_F)+1.0)>0.0){atomicAdd(&wgCell[u32(clamp((z+SK_RP)/SK_BW,0.0,f32(SK_HB-1u)))],1u);}"), "the offset's histogram: own cubes' corner means, the parent's air at their centres");
  assert.ok(code.includes("let mass=f32(atomicLoad(&wgMass))/f32(SK_MQ);let want=8.0*mass;") && code.includes("fill+=f32(c)*clamp(0.5-f32(SK_F)*(-SK_RP+(f32(k)+0.5)*SK_BW-delta),0.0,1.0);"), "the offset: the cubes' fill against the drawn records' volume");
  assert.ok(code.includes("let s=z-skOffset(m);") && code.includes("phi=min(phi,s);"), "skMesh: united with the parent's at the blended offset");
  assert.ok(code.includes("if(s<0.0&&phi>0.0&&all(m>=vec3i(0))&&all(m<=vec3i(16))&&(any(m==vec3i(0))||any(m==vec3i(16)))){atomicOr(&wgCross,skFaces(m));}"), "the continuation: liquid on the boundary where the parent's is air");
  assert.ok(code.includes(`atomicStore(&sk[at+${SKIN_CONTINUE_WORD}u],skCont(step,i));`) && code.includes(`let cont=atomicLoad(&sk[at+${SKIN_CONTINUE_WORD}u])==skCont(prev,skIdx(Q));`) && code.includes("if(!cont&&!(bitcast<f32>"), "marked by the mesh, claimed the next frame");
  assert.ok(SKIN_CONTINUE_WORD < SKIN_TILE_WORDS, "the mark is the record's");
  assert.ok(code.includes("wgPhi[k]=skVertexPhi(4*T-vec3i(1)+vec3i(i32(k%7u),i32((k/7u)%7u),i32(k/49u)));"), "the parent's vertices under the tile");
  assert.ok(code.includes(`const SK_REACH:f32=${SKIN_REACH.toFixed(6)};const SK_KR:f32=${SKIN_ANISO_RATIO.toFixed(4)};const SK_WMIN:f32=${SKIN_MIN_NEIGHBOURS.toFixed(4)};const SK_RV:f32=${SKIN_ANISO_RADIUS.toFixed(4)};`));
  assert.ok(code.includes(`const SK_R:f32=${SKIN_RADIUS.toFixed(4)};const SK_RP:f32=${SKIN_RECORD_RADIUS.toFixed(6)};`));
  assert.ok(code.includes(`const SK_LAM:f32=${SKIN_SMOOTH.toFixed(4)};const SK_DMAX:f32=${SKIN_OFFSET_MAX.toFixed(4)};`));
  assert.ok(SKIN_REACH <= SKIN_RADIUS, "a kernel within its gather");
  assert.ok(Math.abs((4 / 3) * Math.PI * SKIN_RECORD_RADIUS ** 3 - 1 / DETAIL_THIN_RECORDS) < 1e-12, "a record's sphere is its volume");
  const air = () => 0.5;
  // A weir's stream as the thin trigger's test takes it (brick-detail.test.ts): a column of cells a third full,
  // three records an h of it, stratified along it (a record a third of an h, jittered within it) within 0.3 h of its
  // axis (x = z = 8.5, vertical, 16 h long); the level set all air over it (+0.5 h, a cell's half out, as over a
  // stream it lost). Its skin over the middle 8 h (tiles y 1 and 2) against its records.
  const records: V3[] = [];
  for (let k = 0; k < 48; k++) {
    const r = 0.3 * Math.sqrt(jitter(3 * k)), a = 2 * Math.PI * jitter(3 * k + 1);
    records.push([8.5 + r * Math.cos(a), (k + jitter(3 * k + 2)) / 3, 8.5 + r * Math.sin(a)]);
  }
  const held = records.filter(y => y[1] >= 4 && y[1] < 12).length / DETAIL_THIN_RECORDS;
  for (const before of [false, true]) {
    const phi = skinField(records, air, [1, 0, 1], [3, 4, 3], before), skin = enclosed(phi, [26, 16, 26], [42, 48, 42]);
    // 2026-11-29: 0.97 of it (an isotropic 2 h kernel drew 0.75: a tube of a record's radius); 2026-12-08 smoothed and offset: 1.0.
    assert.ok(skin / held > 0.9 && skin / held < 1.1, `${before ? "before: " : ""}the skin's ${skin.toFixed(3)} h³ against the records' ${held.toFixed(3)}`);
  }
  // A sparse stream whose records jitter across it by its own width (the Canal L1 fall at h = 2.5 cm, 2026-12-08: 6–20
  // records a 2.5 cm drop, about 1.2 h across, spread 0.4–1 h): five records an h within 0.6 h of the axis. Before, each
  // record raised its own knob and the skin held 1.3–1.4 of the records' volume; smoothed and offset, it is round and holds
  // their volume.
  const sparse: V3[] = [];
  for (let k = 0; k < 64; k++) {
    const r = 0.9 * jitter(5 * k + 7) ** 2, a = 2 * Math.PI * jitter(5 * k + 8);
    sparse.push([8.5 + r * Math.cos(a), (k + jitter(5 * k + 9)) / 4, 8.5 + r * Math.sin(a)]);
  }
  const sHeld = sparse.filter(y => y[1] >= 4 && y[1] < 12).length / DETAIL_THIN_RECORDS, report: Record<string, number[]> = {};
  for (const before of [false, true]) {
    const phi = skinField(sparse, air, [1, 0, 1], [3, 4, 3], before), skin = enclosed(phi, [26, 16, 26], [42, 48, 42]);
    const slices = Array.from({ length: 32 }, (_, j) => slice(phi, 16 + j, [26, 0, 26], [42, 0, 42]));
    const ratio = slices.reduce((s, q) => s + q.ratio, 0) / slices.length, empty = slices.filter(q => q.area === 0).length;
    // Knobs: the slices' areas' variation along the stream (each slice against its neighbours' mean).
    const knob = slices.slice(1, -1).reduce((s, q, i) => s + Math.abs(q.area - (slices[i]!.area + slices[i + 2]!.area) / 2), 0) / (slices.length - 2) / (slices.reduce((s, q) => s + q.area, 0) / slices.length);
    report[before ? "before" : "after"] = [+(skin / sHeld).toFixed(3), +ratio.toFixed(3), +knob.toFixed(3), empty];
    if (!before) {
      assert.ok(skin / sHeld > 0.9 && skin / sHeld < 1.1, `the sparse stream's skin ${skin.toFixed(3)} h³ against its records' ${sHeld.toFixed(3)}`);
      assert.equal(empty, 0, "continuous: every slice holds liquid");
    }
  }
  console.log("SKIN_SPARSE", JSON.stringify(report));
  assert.ok(report.after![2]! < 0.75 * report.before![2]!, `smoother than before: the slices' area variation ${JSON.stringify(report)}`);
  // Spray: a lone record and a pair draw nothing (a record's sphere is a few facets at h / 4); a droplet of four within
  // h / 2 does, at its records' volume (h³ / 2: a sphere of 0.49 h).
  assert.ok(code.includes("let gd=k*jd*vec3f(select(1.0,-1.0,W<SK_WMIN),1.0,1.0);") && code.includes("if(g.x<0.0){wgRaw[r].x=pack2x16float(vec2f(-g.x,g.y));wgPos[r]=vec2u(0u,wgPos[r].y&0xffff0000u);}"), "too few neighbours: moved out of reach");
  const droplet = (recs: V3[]) => { const phi = skinField(recs, air, [0, 0, 0], [2, 2, 2]); return Math.min(...Array.from({ length: 125 }, (_, k) => phi([12 + (k % 5), 12 + (Math.floor(k / 5) % 5), 12 + Math.floor(k / 25)]))); };
  assert.ok(droplet([[3.5, 3.5, 3.5]]) >= 0.5 && droplet([[3.5, 3.5, 3.5], [4, 3.5, 3.5]]) >= 0.5, "a record and a pair: the parent's air");
  assert.ok(droplet([[3.3, 3.3, 3.3], [3.7, 3.3, 3.3], [3.5, 3.7, 3.3], [3.5, 3.5, 3.7]]) < -0.3, "four records: a droplet");
  // Breakup is kept: droplets of four 3 h apart along a line (spray following one path) stay apart, no liquid drawn
  // between them (no record's kernel reaches the gap), and each holds its records' volume.
  const drops: V3[] = [];
  for (let d = 0; d < 4; d++) for (const o of [[-0.2, -0.2, -0.2], [0.2, -0.2, -0.2], [0, 0.2, -0.2], [0, 0, 0.2]] as const) drops.push([8 + o[0], 2.5 + 3 * d + o[1], 8 + o[2]]);
  const dropPhi = skinField(drops, air, [1, 0, 1], [3, 4, 3]), dropBefore = enclosed(skinField(drops, air, [1, 0, 1], [3, 4, 3], true), [24, 0, 24], [40, 64, 40]);
  for (let d = 0; d < 3; d++) assert.ok(dropPhi([32, Math.round(4 * (4 + 3 * d)), 32]) > 0, `the gap between droplets ${d} and ${d + 1}: air`);
  const dropVolume = enclosed(dropPhi, [24, 0, 24], [40, 64, 40]);
  console.log("SKIN_FIELD", JSON.stringify({ sparse: report, droplets: +(dropVolume / (drops.length / DETAIL_THIN_RECORDS)).toFixed(3), dropletsBefore: +(dropBefore / (drops.length / DETAIL_THIN_RECORDS)).toFixed(3) }));
  assert.ok(Math.abs(dropVolume / (drops.length / DETAIL_THIN_RECORDS) - 1) < 0.15, `the droplets' skin ${dropVolume.toFixed(3)} h³ against their records' ${(drops.length / DETAIL_THIN_RECORDS).toFixed(3)}`);
  // A resolved surface: a pool's records below its drawn surface (φ = y − 8): none undrawn, the field the parent's.
  const pool = (x: V3) => x[1] - 8, below: V3[] = Array.from({ length: 4096 }, (_, k) => [16 * jitter(3 * k), 7.98 * jitter(3 * k + 1), 16 * jitter(3 * k + 2)]);
  const poolPhi = skinField(below, pool, [1, 1, 1], [2, 2, 2]);
  for (let j = 0; j < 64; j++) { const v: V3 = [16 + (j % 16), 17 + (j >> 2), 16 + ((j * 7) % 16)]; assert.equal(poolPhi(v), pool([v[0] / 4, v[1] / 4, v[2] / 4])); }
  // The continuation: the weir stream's level set thinning downward (a tube of 0.15 h at y 12 h, the records' 0.3, none
  // below 10.5 h). Tile (2, 2, 2) marks the tiles above and below it, which its stream's skin crosses into where the
  // level set is air, and none beside it; so they are on the next frame and the skins meet. Left off (the claim alone: its
  // surface cells' net undrawn volume short of it), the parent's mesh drew it and the skin ended in a shelf at the face.
  const tube = (x: V3) => Math.hypot(x[0] - 8.5, x[2] - 8.5) - (0.15 - 0.1 * Math.max(0, 12 - x[1]));
  const whole = skinField(records, tube, [1, 0, 1], [3, 4, 3]);
  assert.deepEqual([...continuations(whole, tube, [2, 2, 2])].sort(), ["0,-1,0", "0,1,0"], "the stream's tiles along it, marked");
  let shelf = 0;
  for (let k = 26; k <= 42; k++) for (let i = 26; i <= 42; i++) shelf = Math.max(shelf, tube([i / 4, 12, k / 4]) - whole([i, 48, k]));
  console.log("SKIN_CONTINUE", JSON.stringify({ shelfLeftOff: +shelf.toFixed(3) }));
  assert.ok(shelf > 0.1, `the shelf with the next tile left off: ${shelf.toFixed(3)} h`);
  // A level set that draws the stream (a tube of 0.6 h about the records' 0.3): no mark; the next tile's boundary
  // vertices take the parent's sign.
  const fat = (x: V3) => Math.hypot(x[0] - 8.5, x[2] - 8.5) - 0.6, drawn = skinField(records, fat, [1, 0, 1], [3, 4, 3]);
  assert.equal(continuations(drawn, fat, [2, 2, 2]).size, 0, "a drawn stream marks nothing");
  for (let k = 26; k <= 42; k++) for (let i = 26; i <= 42; i++) assert.equal(Math.sign(drawn([i, 48, k])), Math.sign(fat([i / 4, 12, k / 4])));
  // The resolved pool marks nothing either.
  assert.equal(continuations(poolPhi, pool, [1, 1, 1]).size, 0, "a resolved surface marks nothing");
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
  assert.ok(code.includes("if(!cont&&!(bitcast<f32>(atomicLoad(&sk[at+3u]))>=SK_CLAIM*select(1.0,SK_HOLD,atomicLoad(&sk[at+4u])==prev))){continue;}"), "the neighbours' claim, held a frame on");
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
  assert.ok(code.includes("let d=vec3f(pb-pa);var nn=skEdgeNormal(j,T,pa,pb-pa,t)+d*(2.0*(fa-fb)/f32(SK_F));"), "the edge's own difference");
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
  // Smoothed across the axis (the kernel's skEdgeNormal, 2026-12-08: a 3 × 3 binomial of each transverse axis's central
  // differences on the endpoint's plane across it, mixed to the crossing): the sparse stream's normals (five records an h within 0.6 h of its axis, the field
  // test's) vary less from crossing to crossing than the central differences', which shaded each record's bump as a
  // facet. Wider footprints smooth more (a 5³ box of differences two vertices apart: 2.8° against 7.7°) but reach past
  // the field's one-vertex apron, so a face vertex's normal would differ between its two tiles.
  assert.ok(code.includes("let q=pa+u*B+w*C;let fm=skFine(j,T,q-A);let f0=skFine(j,T,q);let f1=skFine(j,T,q+A);let f2=skFine(j,T,q+2*A);") && code.includes("return (mix(b0,b1,t)*vec3f(B)+mix(c0,c1,t)*vec3f(C))/16.0;"), "the smoothed gradient, the endpoints' reads shared");
  const sparse: V3[] = [];
  for (let k = 0; k < 64; k++) { const r = 0.9 * jitter(5 * k + 7) ** 2, a = 2 * Math.PI * jitter(5 * k + 8); sparse.push([8.5 + r * Math.cos(a), (k + jitter(5 * k + 9)) / 4, 8.5 + r * Math.sin(a)]); }
  const F = skinField(sparse, () => 0.5, [1, 0, 1], [3, 4, 3]);
  const D = (v: V3, a: V3) => F(v3([v[0] + a[0], v[1] + a[1], v[2] + a[2]])) - F(v3([v[0] - a[0], v[1] - a[1], v[2] - a[2]]));
  const AX: V3[] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const centralG = (v: V3) => v3(AX.map(a => D(v, a)));
  const smoothG = (v: V3) => v3(AX.map((a, k) => { const [b, c] = AX.filter((_, q) => q !== k) as [V3, V3]; let s = 0;
    for (const u of [-1, 0, 1]) for (const w of [-1, 0, 1]) s += (2 - Math.abs(u)) * (2 - Math.abs(w)) * D(v3([v[0] + u * b[0] + w * c[0], v[1] + u * b[1] + w * c[1], v[2] + u * b[2] + w * c[2]]), a);
    return s / 16; }));
  // Roughness: the mean angle between the normals at crossings on neighbouring parallel edges (the same edge one
  // fine cell up, along the stream).
  const err = { central: 0, smoothed: 0, n: 0 };
  const normalAt = (g: (v: V3) => V3, pa: V3, d: V3) => {
    const pb = v3(pa.map((c, q) => c + d[q]!)), fa = F(pa), fb = F(pb);
    if ((fa < 0) === (fb < 0)) return undefined;
    const t = fa / (fa - fb), ga = g(pa), gb = g(pb), m = v3(ga.map((c, q) => c + t * (gb[q]! - c)));
    const nn = v3(m.map((c, q) => c + d[q]! * (2 * (fb - fa) - dot(m, d)))), l = Math.hypot(...nn);
    return v3(nn.map(c => c / l));
  };
  // The kernel's form (a CPU mirror of skEdgeNormal: 32 reads a crossing, the two endpoints sharing their columns along
  // the edge, the edge's own difference along it) is the endpoints' full smoothed gradients mixed, to rounding.
  const edgeNormal = (pa: V3, d: V3) => {
    const pb = v3(pa.map((c, q) => c + d[q]!)), fa = F(pa), fb = F(pb), t = fa / (fa - fb);
    const ax = v3(d.map(Math.abs)), B: V3 = [ax[2], ax[0], ax[1]], C: V3 = [ax[1], ax[2], ax[0]];
    let b0 = 0, b1 = 0, c0 = 0, c1 = 0;
    for (const u of [-1, 0, 1]) for (const w of [-1, 0, 1]) {
      if (u === 0 && w === 0) continue;
      const at = (s: number) => F(v3(pa.map((c, q) => c + u * B[q]! + w * C[q]! + s * d[q]!)));
      const [fm, f0, f1, f2] = [at(-1), at(0), at(1), at(2)], sa = fm + 2 * f0 + f1, sb = f0 + 2 * f1 + f2;
      if (u) { const k = u * (2 - Math.abs(w)); b0 += k * sa; b1 += k * sb; }
      if (w) { const k = w * (2 - Math.abs(u)); c0 += k * sa; c1 += k * sb; }
    }
    const bt = (b0 + t * (b1 - b0)) / 16, ct = (c0 + t * (c1 - c0)) / 16;
    const nn = v3([0, 1, 2].map(q => bt * B[q]! + ct * C[q]! + d[q]! * 2 * (fb - fa))), l = Math.hypot(...nn);
    return v3(nn.map(c => c / l));
  };
  let mirrorErr = 0;
  for (let j = 20; j < 44; j++) for (let k = 24; k < 44; k++) for (let i = 24; i < 44; i++) for (const d of [AX[0]!, AX[2]!]) {
    const a0 = normalAt(centralG, [i, j, k], d), a1 = normalAt(centralG, [i, j + 1, k], d);
    if (!a0 || !a1) continue;
    const full = normalAt(smoothG, [i, j, k], d)!, shared = edgeNormal([i, j, k], d);
    // An edge the table walks backwards (pb − pa negative, MC edges 2, 3, 6, 7) gives the same normal.
    const reversed = edgeNormal(v3([i + d[0], j + d[1], k + d[2]]), v3(d.map(c => -c)));
    mirrorErr = Math.max(mirrorErr, Math.hypot(...sub(full, shared)), Math.hypot(...sub(reversed, shared)));
    const b0 = normalAt(smoothG, [i, j, k], d)!, b1 = normalAt(smoothG, [i, j + 1, k], d)!;
    const ang = (x: number) => Math.acos(Math.max(-1, Math.min(1, x))); err.central += ang(dot(a0, a1)); err.smoothed += ang(dot(b0, b1)); err.n++;
  }
  const deg = (r: number) => +(r / err.n * 180 / Math.PI).toFixed(1);
  console.log("SKIN_NORMALS", JSON.stringify({ crossings: err.n, centralDeg: deg(err.central), smoothedDeg: deg(err.smoothed) }));
  assert.ok(mirrorErr < 1e-9, `the shared-read form is the full form: ${mirrorErr}`);
  assert.ok(err.n > 100 && err.smoothed < 0.9 * err.central, `the smoothed normals' roughness: ${deg(err.smoothed)}° against ${deg(err.central)}°`);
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

test("GPU: the skin's pipelines compile and fit the device's workgroup memory", { skip: !process.env.WEBGPU_NODE_MODULE }, async () => {
  const { withUniformDevice } = await import("../../../tests/helpers/uniform-geometric");
  await withUniformDevice("Particle skin pipelines", async device => {
    device.pushErrorScope("validation");
    const module = device.createShaderModule({ code });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter(m => m.type === "error").map(m => `${m.lineNum}:${m.linePos} ${m.message}`);
    assert.deepEqual(errors, [], "the skin's WGSL compiles");
    for (const [entryPoint] of brickSkinDispatches(L, layout)) await device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint } });
    const error = await device.popErrorScope();
    assert.equal(error?.message, undefined, "every entry point builds (workgroup memory within the device's limit)");
  });
});
