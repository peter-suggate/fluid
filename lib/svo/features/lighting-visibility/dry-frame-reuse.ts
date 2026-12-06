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
function sameKey(a:DryFrameReuseKey,b:DryFrameReuseKey):boolean {
  return (Object.keys(a) as (keyof DryFrameReuseKey)[]).every(field=>Object.is(a[field],b[field]));
}
export class ExactDryFrameReuse {
  private previous?:DryFrameReuseKey;
  /** The mesh presentation a pending-mesh key's frame drew, until a receipt confirms it. */
  private pendingPresentation?:number;
  /** The pending-mesh key a frame was last held over for (see `matches`). */
  private heldOver?:DryFrameReuseKey;
  private hits=0;
  private heldFrames=0;
  private rendered=0;
  invalidate():void {this.previous=undefined;this.pendingPresentation=undefined;this.heldOver=undefined;}
  /**
   * A confirmed key matches a key equal in every field. A pending-mesh frame
   * stands once for the next frame with an equal key: nothing the host
   * publishes changed, and a reused frame encodes no mesh passes, so what the
   * GPU could still change, a build that outlasted the frame, waits for the
   * frame after. A build that finished in the kept frame, the usual edit, is
   * what its receipt later confirms, and the held frame was exact. One that
   * did not finish draws its next batch a frame late, once per host change:
   * equal keys after that are drawn until a receipt confirms one.
   *
   * `builderIdle`: the latest receipt found the mesh builder idle, so the
   * only build in flight is one the host's last change started, the edit's.
   * A frame is held over only then: a build already running a frame before
   * the kept one, such as a scene's whole build, spans frames, and holding
   * would only postpone its batches.
   */
  matches(key:DryFrameReuseKey|undefined,builderIdle=false):boolean {
    if(!key){this.invalidate();return false;}
    const previous=this.previous;
    if(!previous||!sameKey(key,previous))return false;
    if(this.pendingPresentation!==undefined||key.meshReceipt===DRY_FRAME_PENDING_MESH_RECEIPT){
      if(!builderIdle||this.pendingPresentation===undefined||(this.heldOver&&sameKey(previous,this.heldOver)))return false;
      this.heldOver=previous;this.heldFrames++;return true;
    }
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
  get statistics(){return {reusedFrames:this.hits,heldFrames:this.heldFrames,renderedFrames:this.rendered,retained:this.previous!==undefined};}
}
