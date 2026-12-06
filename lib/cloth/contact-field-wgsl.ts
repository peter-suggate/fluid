import { CLOTH_CONTACT_FIELD_HEADER_RECORDS, CLOTH_CONTACT_FIELD_INSIDE } from './contact-field';

/**
 * WGSL: extField(slot, p), a sampled body's cloth contact field (contact-field.ts, packClothContactFields) at body-frame
 * point p: the raw gradient (xyz) and signed distance (w) of its cubic B-spline. The GPU twin of
 * sampleClothContactField. Reads `state` (an array<vec4f>) from record `base()` on (the caller's function name).
 * Past the stored band (a stencil brick absent, or the point off the padded grid) it returns the field's bound,
 * +cover outside or -cover inside, gradient zero.
 */
export function clothContactFieldWGSL(base: string): string {
  return /* wgsl */`
fn extFieldCoef(at: u32, i: u32) -> f32 { return state[at + (i >> 2u)][i & 3u]; }
// Uniform cubic B-spline weights of the stencil's four nodes at fraction t, and their derivatives.
fn extFieldW(t: f32) -> vec4f { let u = 1.0 - t; let t2 = t * t; let t3 = t2 * t; return vec4f(u * u * u, 3.0 * t3 - 6.0 * t2 + 4.0, -3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0, t3) * (1.0 / 6.0); }
fn extFieldDW(t: f32) -> vec4f { let u = 1.0 - t; return vec4f(-u * u, 3.0 * t * t - 4.0 * t, -3.0 * t * t + 2.0 * t + 1.0, t * t) * 0.5; }
fn extField(slot: u32, p: vec3f) -> vec4f {
  let fb = ${base}(); let at = fb + ${CLOTH_CONTACT_FIELD_HEADER_RECORDS}u * slot;
  let h0 = state[at]; let h1 = state[at + 1u]; let h2 = state[at + 2u];
  let nb = vec3i(round(h1.xyz)); let cover = h2.y;
  let q = (p - h0.xyz) / h0.w; let c = floor(q); let t = q - c;
  let i0 = vec3i(c) - vec3i(1); let n = 8 * nb;
  if (any(i0 < vec3i(0)) || any(i0 + vec3i(3) >= n)) { return vec4f(0.0, 0.0, 0.0, cover); }
  let b0 = i0 >> vec3u(3u); let span = ((i0 + vec3i(3)) >> vec3u(3u)) - b0;
  let idx = fb + u32(round(h1.w)); let data = fb + u32(round(h2.x));
  // The stencil's bricks (at most two along an axis): their records, or the bound where one is absent.
  var bases: array<u32, 8>; var absent = false; var inside = false;
  for (var m = 0u; m < 8u; m++) {
    let off = vec3i(i32(m & 1u), i32((m >> 1u) & 1u), i32(m >> 2u));
    if (any(off > span)) { continue; }
    let b = b0 + off;
    let e = i32(round(extFieldCoef(idx, u32(b.x + nb.x * (b.y + nb.y * b.z)))));
    if (e < 0) { absent = true; inside = inside || e == ${CLOTH_CONTACT_FIELD_INSIDE}; } else { bases[m] = data + 128u * u32(e); }
  }
  if (absent) { return vec4f(0.0, 0.0, 0.0, select(cover, -cover, inside)); }
  let wx = extFieldW(t.x); let wy = extFieldW(t.y); let wz = extFieldW(t.z);
  let dx = extFieldDW(t.x); let dy = extFieldDW(t.y); let dz = extFieldDW(t.z);
  var d = 0.0; var g = vec3f(0.0);
  for (var kz = 0; kz < 4; kz++) {
    let gz = i0.z + kz; let oz = u32((gz >> 3u) - b0.z); let lz = u32(gz & 7);
    var s = 0.0; var sx = 0.0; var sy = 0.0;
    for (var jy = 0; jy < 4; jy++) {
      let gy = i0.y + jy; let oy = u32((gy >> 3u) - b0.y); let ly = u32(gy & 7);
      var r = 0.0; var rx = 0.0;
      for (var ix = 0; ix < 4; ix++) {
        let gx = i0.x + ix; let ox = u32((gx >> 3u) - b0.x); let lx = u32(gx & 7);
        let v = extFieldCoef(bases[ox + 2u * oy + 4u * oz], lx + 8u * (ly + 8u * lz));
        r += wx[ix] * v; rx += dx[ix] * v;
      }
      s += wy[jy] * r; sx += wy[jy] * rx; sy += dy[jy] * r;
    }
    d += wz[kz] * s; g += vec3f(wz[kz] * sx, wz[kz] * sy, dz[kz] * s);
  }
  return vec4f(g / h0.w, d);
}
`;
}
