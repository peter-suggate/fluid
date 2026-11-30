import assert from "node:assert/strict";
import test from "node:test";
import { wgslExpansion } from "./wgsl-expansion";

const size = (code: string, entry = "main") => wgslExpansion(code, [entry]).get(entry)!;

test("wgslExpansion inlines each call and unrolls a loop with literal bounds", () => {
  const leaf = "fn leaf(x:f32)->f32{return x*x+1.0;}\n";
  const one = size(`${leaf}fn main()->f32{return leaf(2.0);}`);
  const leafBody = "returnx*x+1.0;".length;
  assert.equal(one, "returnleaf(2.0);".length + leafBody);
  // A literal loop of 8 copies its body (and the callee) 8 times; a lane-strided one, whose count reads the lane, once.
  const loop = (n: number) => size(`${leaf}fn main()->f32{var s=0.0;for(var k=0u;k<${n}u;k++){s+=leaf(f32(k));}return s;}`);
  const body = "s+=leaf(f32(k));".length + leafBody;
  assert.equal(loop(8) - loop(1), 7 * body);
  const strided = size(`${leaf}fn main(lid:u32)->f32{var s=0.0;for(var k=lid;k<8u;k+=256u){s+=leaf(f32(k));}return s;}`);
  assert.ok(strided < loop(1) + 8, `a lane-strided loop counts its body once: ${strided} against ${loop(1)}`);
  // Nested literal loops multiply (the inner loop's header with each outer trip); `<=` and a step count their trips.
  assert.equal(size(`${leaf}fn main()->f32{var s=0.0;for(var j=0;j<4;j++){for(var i=0;i<4;i++){s+=leaf(1.0);}}return s;}`)
    - size(`${leaf}fn main()->f32{var s=0.0;for(var j=0;j<1;j++){for(var i=0;i<1;i++){s+=leaf(1.0);}}return s;}`),
    15 * ("s+=leaf(1.0);".length + leafBody) + 3 * "for(vari=0;i<4;i++)".length);
  assert.equal(size(`${leaf}fn main()->f32{var s=0.0;for(var k=0;k<=3;k++){s+=leaf(1.0);}return s;}`)
    - size(`${leaf}fn main()->f32{var s=0.0;for(var k=0;k<=0;k++){s+=leaf(1.0);}return s;}`), 3 * ("s+=leaf(1.0);".length + leafBody));
  assert.equal(size(`${leaf}fn main()->f32{var s=0.0;for(var k=0u;k<16u;k+=4u){s+=leaf(1.0);}return s;}`)
    - size(`${leaf}fn main()->f32{var s=0.0;for(var k=0u;k<12u;k+=4u){s+=leaf(1.0);}return s;}`), "s+=leaf(1.0);".length + leafBody);
});

test("wgslExpansion drops a block a false bool constant gates, and ignores comments", () => {
  const code = (on: boolean) => `const ON:bool=${on};\nfn heavy()->f32{var s=0.0;for(var k=0;k<64;k++){s+=1.0;}return s;}
fn main()->f32{var v=1.0; // heavy() in a comment
 if(ON){v+=heavy();}
 if(ON&&v>0.0){v+=heavy();}
 /* heavy() */ return v;}`;
  assert.ok(size(code(true)) > 2 * 64 * "s+=1.0;".length);
  assert.ok(size(code(false)) < 64, `the gated calls count nothing: ${size(code(false))}`);
});

test("wgslExpansion names a missing entry and a recursion", () => {
  assert.throws(() => wgslExpansion("fn a(){}", ["main"]), /no function main/);
  assert.throws(() => wgslExpansion("fn a(){b();}\nfn b(){a();}", ["a"]), /recursion/);
});
