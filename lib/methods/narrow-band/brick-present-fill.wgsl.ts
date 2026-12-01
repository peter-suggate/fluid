/**
 * A brick presentation cell's liquid fraction, from the presented vertices (lane P1, 2026-12-01; brick-present.ts).
 * The presentation keeps no volume texture: the grid overlay fills on the fly and tools densify (BrickPresentation.fill).
 * The value is the one presentVolume wrote until then, bit for bit (brick-present.test.ts), its corners the presented
 * vertices (brickPhiAt):
 * - the six-tetrahedron fill (level-set-fill.wgsl.ts) of the cell's eight corner texels;
 * - 0 past the box on a padded lattice (those cells are wall);
 * - 0 in a closed F cell (FLAGS.OPEN clear: a static mask voxel, a body), as the gauge.
 * presentVolume filled only bricks within one brick of a held one. Any other brick's corners are all far air (no held
 * brick writes them), whose fill is 0 here too.
 *
 * The layout reaches the module as runtime words (BrickFillParams, brickFillParams in brick-present.ts), so a consumer
 * compiled once, the grid overlay, reads any engine's pools.
 */
import { levelSetFillWGSL } from "../../core/level-set-fill.wgsl";

/** BrickFillParams' words: cells (xyz the presented cells, w 1 on a padded lattice); box (xyz the box, w FLAT's first
 * directory word); flat (xyz FLAT's window masks, w the y shift); pool (x the z shift, y the slot stride, z the F
 * FLAGS channel's first word, w SEAM); flag (x FLAGS.OPEN). */
export const BRICK_FILL_PARAM_WORDS = 20;

/** Names: the vertex function (fn(v:vec3i)->f32, metres: brickPhiAt, brick-present-phi.wgsl.ts), the directory and the phi pool (array<u32>), the params
 * (a BrickFillParams). The fill's functions are renamed bf* so the module includes beside another copy. */
export const brickFillWGSL = (n: { vertex: string; dir: string; pool: string; params: string }) => `
struct BrickFillParams { cells:vec4u, box:vec4u, flat:vec4u, pool:vec4u, flag:vec4u }
${levelSetFillWGSL.replace(/\b(tetraOrder|tetraUnit|tetra|fill)\(/g, (_, f: string) => `bf${f[0]!.toUpperCase()}${f.slice(1)}(`)}
// Cell v's liquid fraction (0 outside the presented cells).
fn brickCellFill(v:vec3i)->f32{
  let P=${n.params};
  if(any(v<vec3i(0))||any(vec3u(v)>=P.cells.xyz)){return 0.0;}
  var f=0.0;
  if(P.cells.w==0u||all(vec3u(v)<P.box.xyz)){
    var c:array<f32,8>;var lo=1e30;var hi=-1e30;
    for(var k=0u;k<8u;k++){c[k]=${n.vertex}(v+vec3i(i32(k&1u),i32((k>>1u)&1u),i32(k>>2u)));lo=min(lo,c[k]);hi=max(hi,c[k]);}
    if(hi<0.0){f=1.0;}else if(lo<0.0){f=bfFill(c);}
    // The closed F cell: brick v >> 3's F slot (FLAT, nbFSlotOfBrick), its FLAGS word at v.
    if(f>0.0){
      let q=vec3u(v>>vec3u(3u))&P.flat.xyz;let s=${n.dir}[P.box.w+(q.x|(q.y<<P.flat.w)|(q.z<<P.pool.x))];
      if(s<P.pool.w&&(${n.pool}[P.pool.z+P.pool.y*s+u32((v.x&7)|((v.y&7)<<3u)|((v.z&7)<<6u))]&P.flag.x)==0u){f=0.0;}
    }
  }
  return f;
}`;
