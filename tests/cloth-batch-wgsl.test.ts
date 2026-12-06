/**
 * The WGSL rewrite behind exact cloth batching (lib/cloth/batch-wgsl.ts), CPU only: directives stay first, struct
 * members that share a binding's name are not uses of it, a local that shadows an arena is renamed through exactly its
 * scope, and what the rewrite cannot prove it handles fails explicitly.
 */
import assert from 'node:assert/strict';
import test from 'node:test';
import { clothBatchWGSL } from '../lib/cloth/batch-wgsl';

const SOURCE = `enable subgroups;
struct Role { xt: u32, n: u32 }
@group(0) @binding(0) var<uniform> params: vec4u;
@group(0) @binding(13) var<storage, read> xt: array<vec4<f32>>;
@group(0) @binding(14) var<storage, read_write> out: array<f32>;
fn ogcXt(v: u32) -> vec3<f32> { return xt[v].xyz; }
fn f(v: u32) -> f32 { let a = xt[v].x; { let xt = ogcXt(v); return xt.x + a + xt[1]; } }
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u, @builtin(workgroup_id) w: vec3u) {
  let xt = xt[g.x].y + f(params.x);
  out[g.x] = xt;
}
`;
const OPTIONS = { capacity: 3, docBinding: 30, uniforms: { 0: 16 }, arenas: { 13: { bytes: 256 }, 14: { bytes: 64 } } } as const;

test('the batched module keeps its directives first and indexes every arena by its slot', () => {
  const out = clothBatchWGSL(SOURCE, OPTIONS);
  assert.ok(out.trimStart().startsWith('enable subgroups;'), out);
  assert.equal(out.match(/enable subgroups;/g)!.length, 1);
  assert.match(out, /fn ogcXt\(cbDoc: u32, v: u32\) -> vec3<f32> \{ return xt\[cbDoc \* 16u \+ u32\(v\)\]\.xyz; \}/);
  assert.match(out, /out\[cbDoc \* 16u \+ u32\(g\.x\)\] = cbL_xt;/);
  assert.match(out, /let cbDoc = w\.z;/);
  assert.match(out, /f\(cbDoc, params\[cbDoc\]\.v\.x\)/);
  // The struct member of the same name is left alone.
  assert.match(out, /struct Role \{ xt: u32, n: u32 \}/);
});

test('a local that shadows an arena is renamed from its declaration to the end of its block, its initializer excluded', () => {
  const out = clothBatchWGSL(SOURCE, OPTIONS);
  // The helper's block: the binding before the shadow, the local (vector indexing included) after it.
  assert.match(out, /let a = xt\[cbDoc \* 16u \+ u32\(v\)\]\.x; \{ let cbL_xt = ogcXt\(cbDoc, v\); return cbL_xt\.x \+ a \+ cbL_xt\[1\]; \}/);
  // The entry's initializer reads the binding the local then shadows.
  assert.match(out, /let cbL_xt = xt\[cbDoc \* 16u \+ u32\(g\.x\)\]\.y/);
});

test('what the rewrite cannot prove it handles fails explicitly', () => {
  assert.throws(() => clothBatchWGSL(SOURCE.replace('fn ogcXt(v: u32)', 'fn ogcXt(xt: u32)'), OPTIONS), /parameter shadows the batched binding xt/);
  assert.throws(() => clothBatchWGSL(SOURCE.replace('let a = xt[v].x;', 'let a = xt[v].x; let p = &xt;'), OPTIONS), /xt has a use the arena rewrite does not cover/);
  assert.throws(() => clothBatchWGSL(SOURCE, { ...OPTIONS, uniforms: { 0: 16, 5: 16 } }), /uniform binding 5 is not declared/);
  assert.throws(() => clothBatchWGSL(SOURCE, { ...OPTIONS, capacity: 0 }), /at least one slot/);
});
