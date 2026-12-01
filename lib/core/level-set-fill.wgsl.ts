/** Shared exact tetrahedral volume curve for the global surface constraint. */
export const levelSetFillWGSL = /* wgsl */ `
// Adjacent pair, an outside value (not negative) after a negative one.
fn tetraOrder(a:f32,b:f32)->vec2f{return select(vec2f(a,b),vec2f(b,a),!(a<0.0)&&b<0.0);}
fn tetra(v:vec4f)->f32{
 // A zero-valued face has zero measure. Resolve these exact endpoint cases
 // before ratios: Metal's optimized dynamic division can produce NaN when
 // zero faces meet negative corners at roundoff scale (~1e-15 metres).
 if(all(v>=vec4f(0.0))){return 0.0;}
 if(all(v<=vec4f(0.0))){return 1.0;}
 // The measure is scale-free, so take ratios of corners at unit scale. At roundoff scale (all four within ~1e-15 m,
 // the zero face on a vertex plane) Metal's fast math folds a product of ratios into one division whose numerator
 // and denominator are subnormal, flushed to 0: 0/0 (alpine and tall-cells' boot frames, 2026-11-18).
 let w=abs(v);
 return tetraUnit(v/max(max(w.x,w.y),max(w.z,w.w)));
}
fn tetraUnit(v:vec4f)->f32{
 // Stable partition, negatives first, by a fixed odd-even transposition
 // network: s holds the negatives then the outside values in their order,
 // in registers (no dynamically indexed private arrays).
 var s=v;var p=tetraOrder(s.x,s.y);s.x=p.x;s.y=p.y;p=tetraOrder(s.z,s.w);s.z=p.x;s.w=p.y;
 p=tetraOrder(s.y,s.z);s.y=p.x;s.z=p.y;
 p=tetraOrder(s.x,s.y);s.x=p.x;s.y=p.y;p=tetraOrder(s.z,s.w);s.z=p.x;s.w=p.y;
 p=tetraOrder(s.y,s.z);s.y=p.x;s.z=p.y;
 let count=dot(select(vec4u(0u),vec4u(1u),v<vec4f(0.0)),vec4u(1u));
 if(count==0u){return 0.0;}if(count==4u){return 1.0;}
 if(count==1u){return (-s.x/(s.y-s.x))*(-s.x/(s.z-s.x))*(-s.x/(s.w-s.x));}
 if(count==3u){return 1.0-(s.w/(s.w-s.x))*(s.w/(s.w-s.y))*(s.w/(s.w-s.z));}
 let a=-s.x/(s.z-s.x);let b=-s.x/(s.w-s.x);let c=-s.y/(s.z-s.y);let d=-s.y/(s.w-s.y);
 return clamp(a*b+b*c*(1.0-a)+c*d*(1.0-b),0.0,1.0);
}
// A cell's liquid fraction from its 8 corner values (corner k at x = k & 1, y = k >> 1 & 1, z = k >> 2): the mean of the
// cube's two five-tetrahedron splits (even: the central tetrahedron 1 2 4 7; odd: 0 3 5 6), each exact for a linear
// field. A reflection of the cube swaps the two splits, so the fill is mirror-symmetric: under x -> -x each even
// tetrahedron is the odd one with its arguments in the same order, bit for bit. The six-tetrahedron split it replaces
// (2026-12-01) ran along the one diagonal 0-7 and was not: a slab's corner cell read 0.5 less on its low-x face.
fn fill(v:array<f32,8>)->f32{
 let even=(tetra(vec4f(v[0],v[1],v[2],v[4]))+tetra(vec4f(v[3],v[1],v[2],v[7]))+tetra(vec4f(v[5],v[1],v[4],v[7]))
  +tetra(vec4f(v[6],v[2],v[4],v[7])))/6.0+tetra(vec4f(v[1],v[2],v[4],v[7]))/3.0;
 let odd=(tetra(vec4f(v[1],v[0],v[3],v[5]))+tetra(vec4f(v[2],v[0],v[3],v[6]))+tetra(vec4f(v[4],v[0],v[5],v[6]))
  +tetra(vec4f(v[7],v[3],v[5],v[6])))/6.0+tetra(vec4f(v[0],v[3],v[5],v[6]))/3.0;
 return 0.5*(even+odd);
}
`;
