import { MeshoptEncoder, MeshoptSimplifier } from "meshoptimizer";
import type { MeshVolume } from './mesh-volume';
import { marchingCubesLookupWGSL } from '../marching-cubes-lookup.wgsl';

// Decode the canonical packed marching-cubes cases once, shared with the GPU
// extractor. Each edge vertex is owned by its lattice edge, including seams.
const cases = (name: string) => [...marchingCubesLookupWGSL.split(`const ${name}=`)[1]!.split(');')[0]!.matchAll(/0x([0-9a-f]+)u/g)].map(m => parseInt(m[1]!, 16));
const lo = cases('MC_TRI_LO'), hi = cases('MC_TRI_HI');
const corners = [[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]];
const edgeA = [0,1,2,3,4,5,6,7,0,1,2,3], edgeB = [1,2,3,0,5,6,7,4,4,5,6,7];
/** Most level-zero triangles one surface cluster holds. */
export const MESH_SURFACE_CLUSTER_TRIANGLES = 128;
/** A spatially compact run of level-zero triangles: `first` and `count` in
 * triangles, and the source-space box of their vertices. */
export interface MeshSurfaceCluster { readonly first: number; readonly count: number; readonly centre: readonly [number, number, number]; readonly half: readonly [number, number, number] }
export interface MeshVolumeSurface {
  positions: Float32Array<ArrayBuffer>; indices: Uint32Array<ArrayBuffer>; levels: readonly { first: number; count: number; error: number }[];
  /** Level zero's triangles in order, cut into clusters. A consumer that needs
   * only the part of an instance near a region (a shadow redraw, a frustum, a
   * ray) tests these boxes instead of the whole instance or every triangle. */
  clusters: readonly MeshSurfaceCluster[];
}
let simplifierReady = false;
export async function prepareMeshVolumeSurfaces(): Promise<void> {
  await Promise.all([MeshoptSimplifier.ready, MeshoptEncoder.ready]);
  simplifierReady = true;
}

/** Optimize triangle locality without changing the shared vertex addresses.
 * Each LOD has its own index range but all levels and instances share vertices.
 * Undo the encoder's fetch remap while retaining its vertex-cache ordering. */
export function reorderMeshVolumeTriangles(indices: Uint32Array): void {
  if (indices.length === 0) return;
  const [remap, count] = MeshoptEncoder.reorderMesh(indices, true, false);
  const original = new Uint32Array(count);
  for (let vertex = 0; vertex < remap.length; vertex++) {
    if (remap[vertex] !== 0xffffffff) original[remap[vertex]!] = vertex;
  }
  for (let index = 0; index < indices.length; index++) indices[index] = original[indices[index]!]!;
}
/**
 * Cuts a triangle list into spatial clusters, permuting its triangles in place.
 * A run is split along the longest axis of its centroids, at the multiple of
 * the cluster size nearest above the median, so every cluster is full but the
 * last. Inside a cluster the triangles keep their prior relative order (the
 * vertex-cache order); every triangle keeps its exact indices and winding.
 * Boxes are padded past float rounding so a transformed box still holds its
 * transformed triangles.
 */
export function clusterMeshSurfaceTriangles(positions: Float32Array, indices: Uint32Array, size = MESH_SURFACE_CLUSTER_TRIANGLES): MeshSurfaceCluster[] {
  const triangles = indices.length / 3;
  if (!Number.isInteger(triangles)) throw new RangeError("A triangle list's length must be a multiple of three");
  if (!Number.isInteger(size) || size < 1) throw new RangeError(`Invalid cluster size ${size}`);
  const centroids = new Float64Array(triangles * 3), order = new Uint32Array(triangles);
  for (let t = 0; t < triangles; t++) {
    order[t] = t;
    for (let j = 0; j < 3; j++) centroids[t * 3 + j] = (positions[indices[t * 3]! * 3 + j]! + positions[indices[t * 3 + 1]! * 3 + j]! + positions[indices[t * 3 + 2]! * 3 + j]!) / 3;
  }
  // Rank by one axis; the triangle number breaks ties, so the order is total and the cut deterministic.
  const select = (start: number, end: number, nth: number, axis: number) => {
    const before = (a: number, b: number) => { const ka = centroids[a * 3 + axis]!, kb = centroids[b * 3 + axis]!; return ka < kb || (ka === kb && a < b); };
    let lo = start, hi = end - 1;
    while (hi > lo) {
      const a = order[lo]!, b = order[(lo + hi) >>> 1]!, c = order[hi]!;
      const pivot = before(a, b) ? (before(b, c) ? b : before(a, c) ? c : a) : (before(a, c) ? a : before(b, c) ? c : b);
      let i = lo, j = hi;
      while (i <= j) {
        while (before(order[i]!, pivot)) i++;
        while (before(pivot, order[j]!)) j--;
        if (i <= j) { const swap = order[i]!; order[i] = order[j]!; order[j] = swap; i++; j--; }
      }
      if (nth <= j) hi = j; else if (nth >= i) lo = i; else break;
    }
  };
  const runs: (readonly [number, number])[] = [], stack: [number, number][] = [[0, triangles]];
  while (stack.length) {
    const [start, end] = stack.pop()!;
    if (end - start <= size) { if (end > start) runs.push([start, end]); continue; }
    const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
    for (let k = start; k < end; k++) for (let j = 0; j < 3; j++) { const v = centroids[order[k]! * 3 + j]!; if (v < low[j]!) low[j] = v; if (v > high[j]!) high[j] = v; }
    const spans = high.map((v, j) => v - low[j]!), axis = spans.indexOf(Math.max(...spans));
    const split = start + size * Math.ceil((end - start) / (2 * size));
    select(start, end, split, axis);
    stack.push([split, end], [start, split]);
  }
  const source = indices.slice();
  return runs.map(([start, end]) => {
    order.subarray(start, end).sort();
    const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
    for (let k = start; k < end; k++) for (let v = 0; v < 3; v++) {
      const index = source[order[k]! * 3 + v]!;indices[k * 3 + v] = index;
      for (let j = 0; j < 3; j++) { const p = positions[index * 3 + j]!; if (p < low[j]!) low[j] = p; if (p > high[j]!) high[j] = p; }
    }
    const centre = [0, 1, 2].map(j => (low[j]! + high[j]!) / 2) as [number, number, number];
    const half = [0, 1, 2].map(j => (high[j]! - low[j]!) / 2 + 1e-6 * (1 + Math.abs(centre[j]!) + high[j]! - low[j]!)) as [number, number, number];
    return { first: start, count: end - start, centre, half };
  });
}
const cache = new WeakMap<MeshVolume, { surface: MeshVolumeSurface; prepared: boolean }>();
/** Immutable source-space isosurface at the asset's native sample spacing.
 * Instances share this geometry. Shading still samples the original normal
 * and material channels, so geometry extraction cannot blur the PBR palette. */
export function meshVolumeSurface(volume: MeshVolume): MeshVolumeSurface {
  const held = cache.get(volume);
  if (held && (!simplifierReady || held.prepared)) return held.surface;
  const h = volume.header, positions: number[] = [], indices: number[] = [], edges = new Map<number, number>();
  const nx = h.dimensions[0] + 1, ny = h.dimensions[1] + 1;
  const values = new Float32Array(8), ids = new Uint32Array(12);
  const planes = new Map<string, { axis: number; coordinate: number; direction: number; cells: Set<number> }>();
  for (const brick of volume.bricks.values()) {
    for (let z=0;z<8;z++) for(let y=0;y<8;y++) for(let x=0;x<8;x++) {
      let mask=0;
      for(let c=0;c<8;c++) { const q=corners[c]!; const d=brick.distance[x+q[0]!+9*(y+q[1]!+9*(z+q[2]!))]!; values[c]=d; if(d<0) mask|=1<<c; }
      if(mask===0||mask===255) continue;
      // Exact axis-aligned planes need no interior tessellation. Preserve all
      // nonplanar cells at native resolution; PBR/normal lookup is independent
      // of this geometry, including on a merged paving or fence rectangle.
      let planar = false;
      for (let axis=0;axis<3&&!planar;axis++) {
        const end = corners.findIndex(q=>q[axis]===1&&q.every((v,j)=>j===axis||v===0));
        const a=values[0]!, b=values[end]!;
        if ((a<0)===(b<0)) continue;
        if (!corners.every((q,c)=>Math.abs(values[c]!-(q[axis]===0?a:b))<h.cellSize*1e-6)) continue;
        const coordinate=brick.origin[axis]!+[x,y,z][axis]!+a/(a-b);
        const key=`${axis}:${coordinate.toFixed(7)}`;
        let plane=planes.get(key); if(!plane) {plane={axis,coordinate,direction:Math.sign(b-a),cells:new Set()};planes.set(key,plane);}
        const u=(axis+1)%3,v=(axis+2)%3;
        plane.cells.add(brick.origin[u]!+[x,y,z][u]!+h.dimensions[u]!*(brick.origin[v]!+[x,y,z][v]!));
        planar=true;
      }
      if(planar) continue;
      const count=hi[mask]!>>>28;
      let visited=0;
      for(let i=0;i<count;i++) {
        const e=((i<8?lo[mask]!:hi[mask]!)>>>((i%8)*4))&15;
        if(!(visited&(1<<e))) {
          visited|=1<<e;
          const a=edgeA[e]!, b=edgeB[e]!, ca=corners[a]!, cb=corners[b]!;
          const axis=ca.findIndex((v,j)=>v!==cb[j]);
          const gx=brick.origin[0]+x+Math.min(ca[0]!,cb[0]!), gy=brick.origin[1]+y+Math.min(ca[1]!,cb[1]!), gz=brick.origin[2]+z+Math.min(ca[2]!,cb[2]!);
          const key=(gx+nx*(gy+ny*gz))*3+axis;
          let index=edges.get(key);
          if(index===undefined) {
            index=positions.length/3; edges.set(key,index);
            const t=values[a]!/(values[a]!-values[b]!);
            for(let j=0;j<3;j++) positions.push((brick.origin[j]!+[x,y,z][j]!+ca[j]!+t*(cb[j]!-ca[j]!)-h.dimensions[j]!/2)*h.cellSize);
          }
          ids[e]=index;
        }
        indices.push(ids[e]!);
      }
      // The shared MC table winds toward negative values. Hardware back-face
      // rejection needs the outward (positive-distance) orientation.
      for(let at=indices.length-count;at<indices.length;at+=3){const swap=indices[at+1]!;indices[at+1]=indices[at+2]!;indices[at+2]=swap;}
    }
  }
  for(const {axis,coordinate,direction,cells} of planes.values()) {
    const u=(axis+1)%3,v=(axis+2)%3,width=h.dimensions[u]!;
    for(const start of [...cells].sort((a,b)=>a-b)) {
      if(!cells.has(start)) continue;
      const x=start%width,y=Math.floor(start/width);let w=1,rows=1;
      while(x+w<width&&cells.has(start+w))w++;
      outer: while(y+rows<h.dimensions[v]!) {for(let k=0;k<w;k++)if(!cells.has(start+rows*width+k))break outer;rows++;}
      for(let j=0;j<rows;j++)for(let k=0;k<w;k++)cells.delete(start+j*width+k);
      const base=positions.length/3;
      for(const [du,dv] of [[0,0],[w,0],[0,rows],[w,rows]]) {
        const q=[0,0,0];q[axis]=coordinate;q[u]=x+du!;q[v]=y+dv!;
        positions.push(...q.map((value,j)=>(value-h.dimensions[j]!/2)*h.cellSize));
      }
      if(direction>0)indices.push(base,base+1,base+2,base+2,base+1,base+3);
      else indices.push(base,base+2,base+1,base+2,base+3,base+1);
    }
  }
  const points=new Float32Array(positions), native=new Uint32Array(indices);
  const levels=[{first:0,count:native.length,error:0}], buffers=[native];let length=native.length;
  // Keep the full native mesh. Lower-detail index streams are selected only
  // when their projected error is below a quarter of a pixel. Normal/PBR
  // sampling always uses the original field, independent of the chosen level.
  if(simplifierReady&&native.length>6) for(const error of [.000025,.0001,.0004,.0016,.003125,.00625]) {
    const [simplified, actual]=MeshoptSimplifier.simplify(native,points,3,0,error,['ErrorAbsolute','LockBorder']);
    if(simplified.length>=levels.at(-1)!.count||simplified.length===0)continue;
    levels.push({first:length,count:simplified.length,error:Math.max(error,actual)});buffers.push(new Uint32Array(simplified));length+=simplified.length;
  }
  // Extraction order and simplification order are not vertex-cache orders.
  // Preserve every triangle and LOD error; reorder independently so an
  // indirect draw can never cross into a different level's geometry.
  if(simplifierReady) for(const buffer of buffers) reorderMeshVolumeTriangles(buffer);
  const clusters=clusterMeshSurfaceTriangles(points,native);
  const combined=new Uint32Array(length);let offset=0;for(const buffer of buffers){combined.set(buffer,offset);offset+=buffer.length;}
  const surface={positions:points,indices:combined,levels,clusters};
  cache.set(volume,{surface,prepared:simplifierReady}); return surface;
}
