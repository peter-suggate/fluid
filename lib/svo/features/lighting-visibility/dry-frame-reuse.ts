/** Exact reuse of persistent dry HDR + its unchanged auxiliary G-buffer.
 * No temporal interpolation or quantization: a hit encodes no writes at all.
 * Callers must retain the target and supply every mutation receipt below.
 */
export interface DryFrameReuseKey {
  readonly viewRevision:number;
  readonly parameterRevision:number;
  readonly controlRevision:number;
  readonly sourceRevision:number;
  readonly sceneRevision:number;
  readonly meshReceipt:string;
  readonly sceneMaintenanceActivity:number;
  readonly derivedContentRevision:number;
  readonly source:object;
  readonly scene:object;
  readonly bindings:object;
  readonly pipeline:object;
  readonly optimizedPipeline?:object;
  readonly precomputedPipeline?:object;
  readonly target:object;
  readonly gBuffer:object;
}
export interface DryFrameReuseEligibility {
  readonly enabled:boolean;
  readonly viewValid:boolean;
  readonly splitReady:boolean;
  readonly meshReady:boolean;
  readonly derivedSettled:boolean;
  readonly hasBodies:boolean;
  readonly waterShadows:boolean;
  readonly diagnostic:boolean;
  readonly evolvingVisibilityCache:boolean;
}
export function dryFrameReuseReason(state:DryFrameReuseEligibility):string {
  if(!state.enabled)return "disabled";
  if(!state.viewValid)return "view-unavailable";
  if(!state.splitReady)return "split-unavailable";
  if(!state.meshReady)return "mesh-pending";
  if(!state.derivedSettled)return "derived-lighting-settling";
  if(state.hasBodies)return "dynamic-bodies";
  if(state.waterShadows)return "water-shadows";
  if(state.diagnostic)return "diagnostic-active";
  if(state.evolvingVisibilityCache)return "persistent-lighting-cache-active";
  return "eligible";
}
export function canReuseDryFrame(state:DryFrameReuseEligibility):boolean {
  return dryFrameReuseReason(state)==="eligible";
}
/** The mesh receipt of a key published before any receipt described the mesh the frame drew. */
export const DRY_FRAME_PENDING_MESH_RECEIPT="pending";
export class ExactDryFrameReuse {
  private previous?:DryFrameReuseKey;
  /** The mesh presentation a pending-mesh key's frame drew, until a receipt confirms it. */
  private pendingPresentation?:number;
  private hits=0;
  private rendered=0;
  invalidate():void {this.previous=undefined;this.pendingPresentation=undefined;}
  matches(key:DryFrameReuseKey|undefined):boolean {
    if(!key){this.invalidate();return false;}
    const previous=this.previous;
    if(!previous||this.pendingPresentation!==undefined||key.meshReceipt===DRY_FRAME_PENDING_MESH_RECEIPT)return false;
    if(!(Object.keys(key) as (keyof DryFrameReuseKey)[]).every(field=>Object.is(key[field],previous[field])))return false;
    this.hits++;return true;
  }
  /**
   * `pendingPresentation`: the key carries DRY_FRAME_PENDING_MESH_RECEIPT and
   * its frame drew the mesh as presentation `pendingPresentation` left it.
   */
  publish(key:DryFrameReuseKey|undefined,pendingPresentation?:number):void {
    this.previous=key;this.rendered++;
    this.pendingPresentation=key?.meshReceipt===DRY_FRAME_PENDING_MESH_RECEIPT?pendingPresentation??Number.NEGATIVE_INFINITY:undefined;
  }
  /**
   * The mesh is ready by a receipt copied after presentation `copied`, and no
   * voxel maintenance was encoded since it. A pending-mesh frame drawn at or
   * after that presentation drew the complete mesh the receipt describes, so
   * its key takes the receipt and may match; one drawn before it may have
   * drawn a build still running, and stays unmatched.
   */
  confirmPendingMesh(meshReceipt:string,copied:number):void {
    if(!this.previous||this.pendingPresentation===undefined||copied>this.pendingPresentation)return;
    this.previous={...this.previous,meshReceipt};this.pendingPresentation=undefined;
  }
  get statistics(){return {reusedFrames:this.hits,renderedFrames:this.rendered,retained:this.previous!==undefined};}
}
