import assert from "node:assert/strict";
import test from "node:test";
import { withUniformDevice } from "./helpers/uniform-geometric";
import { levelSetFillWGSL } from "../lib/core/level-set-fill.wgsl";

// result[3]'s measure in exact arithmetic, the mean of the two five-tetrahedron splits as the corners' roundoff terms
// vanish: 143/162 (2026-12-01; the six-tetrahedron split along 0-7 it replaced measured (3+20/27+16/27)/6).
const EXACT_ROUNDOFF_CELL=143/162;

test("tetrahedral fill remains finite when the zero face meets roundoff-sized negative corners", {skip:!process.env.WEBGPU_NODE_MODULE}, async()=>{
  await withUniformDevice("level set boundary volume", async device=>{
    const module=device.createShaderModule({code:`${levelSetFillWGSL}
      @group(0) @binding(0) var<storage,read_write> result:array<f32>;
      @group(0) @binding(1) var<storage,read> input:array<f32>;
      @compute @workgroup_size(1) fn main(){
        var v:array<f32,8>;for(var i=0u;i<8u;i++){v[i]=input[i];}result[0]=fill(v);
        result[1]=fill(array<f32,8>(0,0,0,0,-.1,-.1,-.25,-.25));
        result[2]=fill(array<f32,8>(0,0,0,0,.1,1.77635684e-15,.25,1.77635684e-15));
        result[3]=fill(array<f32,8>(-8.881784197001252e-16,-8.881784197001252e-16,-0.05000000074505806,-0.05000000074505806,4.440892098500626e-16,4.440892098500626e-16,4.440892098500626e-16,4.440892098500626e-16));
      }`});
    const pipeline=await device.createComputePipelineAsync({layout:"auto",compute:{module,entryPoint:"main"}});
    const input=device.createBuffer({size:32,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
    device.queue.writeBuffer(input,0,new Float32Array([0,0,0,0,-.1,-1.77635684e-15,-.25,-1.77635684e-15]));
    const output=device.createBuffer({size:16,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
    const read=device.createBuffer({size:16,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    try{const e=device.createCommandEncoder(),p=e.beginComputePass();p.setPipeline(pipeline);p.setBindGroup(0,device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:output}},{binding:1,resource:{buffer:input}}]}));p.dispatchWorkgroups(1);p.end();e.copyBufferToBuffer(output,0,read,0,16);device.queue.submit([e.finish()]);await read.mapAsync(GPUMapMode.READ);const data=[...new Float32Array(read.getMappedRange())];read.unmap();assert.deepEqual(data.slice(0,3),[1,1,0]);
      // A cell whose corners all sit at roundoff scale but two (the zero face on a vertex plane): finite, the exact measure.
      assert.ok(Math.abs(data[3]!-EXACT_ROUNDOFF_CELL)<1e-6,`roundoff cell fill ${data[3]}`);}finally{input.destroy();output.destroy();read.destroy();}
  });
});

// The fill is mirror-symmetric (lane W3, 2026-12-01): a cell and its reflection along any axis fill alike. Under x the
// two five-tetrahedron splits trade places with their arguments in the same order, so in exact float evaluation the fill
// is bit for bit the same, but Metal's fast math may reassociate the ten-term sum (an ulp apart, measured); under y and z
// the arguments come in another order. All three within roundoff. A planar field fills exactly (each split is exact
// for a linear field): phi = n.(x - c) over the unit cube against its float64 box fraction by sampling.
test("tetrahedral fill is mirror-symmetric: a cell and its x, y and z reflections fill alike", {skip:!process.env.WEBGPU_NODE_MODULE}, async()=>{
  await withUniformDevice("level set fill mirror", async device=>{
    const N=256;
    const module=device.createShaderModule({code:`${levelSetFillWGSL}
      @group(0) @binding(0) var<storage,read_write> result:array<f32>;
      @group(0) @binding(1) var<storage,read> input:array<f32>;
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
        let c=id.x;if(c>=${N}u){return;}
        for(var m=0u;m<4u;m++){
          var v:array<f32,8>;let flip=select(0u,1u<<(m-1u),m>0u);
          for(var k=0u;k<8u;k++){v[k]=input[8u*c+(k^flip)];}
          result[4u*c+m]=fill(v);
        }
      }`});
    const pipeline=await device.createComputePipelineAsync({layout:"auto",compute:{module,entryPoint:"main"}});
    // Random corners (a fixed LCG) in [-1, 1], a quarter of the cells planar fields.
    let seed=12345;const rnd=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};
    const corners=new Float32Array(8*N),planar:{n:number[];c:number}[]=[];
    for(let c=0;c<N;c++){
      if(c%4===0){const n=[rnd()-0.5,rnd()-0.5,rnd()-0.5],l=Math.hypot(...n),d=0.3*(rnd()-0.5)+0.5*(n[0]!+n[1]!+n[2]!)/l;planar[c]={n:n.map(x=>x/l),c:d};
        for(let k=0;k<8;k++)corners[8*c+k]=(k&1)*n[0]!/l+((k>>1)&1)*n[1]!/l+(k>>2)*n[2]!/l-d;}
      else for(let k=0;k<8;k++)corners[8*c+k]=2*rnd()-1;
    }
    const input=device.createBuffer({size:corners.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
    device.queue.writeBuffer(input,0,corners);
    const output=device.createBuffer({size:16*N,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
    const read=device.createBuffer({size:16*N,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    try{
      const e=device.createCommandEncoder(),p=e.beginComputePass();p.setPipeline(pipeline);
      p.setBindGroup(0,device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:output}},{binding:1,resource:{buffer:input}}]}));
      p.dispatchWorkgroups(Math.ceil(N/64));p.end();e.copyBufferToBuffer(output,0,read,0,16*N);device.queue.submit([e.finish()]);
      await read.mapAsync(GPUMapMode.READ);const r=new Float32Array(read.getMappedRange().slice(0));read.unmap();
      let worst=0,worstPlane=0;
      for(let c=0;c<N;c++){
        const [f,fx,fy,fz]=[r[4*c]!,r[4*c+1]!,r[4*c+2]!,r[4*c+3]!];
        worst=Math.max(worst,Math.abs(fx-f),Math.abs(fy-f),Math.abs(fz-f));
        const P=planar[c];if(P){let inside=0;const S=24;
          for(let i=0;i<S;i++)for(let j=0;j<S;j++)for(let k=0;k<S;k++){const x=(i+0.5)/S,y=(j+0.5)/S,z=(k+0.5)/S;if(P.n[0]!*x+P.n[1]!*y+P.n[2]!*z-P.c<0)inside++;}
          worstPlane=Math.max(worstPlane,Math.abs(f-inside/S**3));}
      }
      assert.ok(worst<=2e-6,`the x, y and z reflections fill within roundoff: worst ${worst}`);
      // The midpoint sampling's own error at 24^3 is about 1/24 of the cut area's share: a loose bound on exactness.
      assert.ok(worstPlane<=0.02,`a planar field fills its box fraction: worst ${worstPlane}`);
    }finally{input.destroy();output.destroy();read.destroy();}
  });
});
