/**
 * Diagnostic probes for the layered water optical composite (`compositeShader` in lib/core/webgpu-water-pipeline.ts).
 * Each probe removes one stage by exact text substitution. game-play.mts `COMPOSITE_PROBE=name[,name]` with
 * `BENCH=tick:K` draws the frozen state alternately with the shipped composite and with a copy patched by the named
 * probes, and prints both arms' render GPU p50. Probes are diagnostics, never candidate changes: they change the image.
 * Every substitution must match the stated number of times, so a probe that no longer applies fails instead of
 * measuring the unpatched shader.
 */
type Sub = { from: string; to: string; count?: number | "any" };

/**
 * Whether a ray's parameter interval through a body's bounding sphere (centre xyz, radius w, padded for rounding) meets
 * [lo,hi]. A body whose surface lies inside that sphere cannot be hit outside the interval.
 */
const SPHERE_SPAN = "fn rigidSphereMeets(ro:vec3f,rd:vec3f,s:vec4f,lo:f32,hi:f32)->bool{let r=s.w*1.001+1e-4;let c=s.xyz-ro;let a=dot(rd,rd);let b=dot(c,rd);let disc=b*b-a*(dot(c,c)-r*r);if(disc<0.0){return false;}let root=sqrt(disc);return (b+root)/a>=lo&&(b-root)/a<=hi;}";

export const COMPOSITE_PROBES: Record<string, { what: string; subs: Sub[] }> = {
  same: { what: "control: the shipped shader compiled again as a second module", subs: [] },
  nocomp: { what: "every water pixel returns the graded dry scene (the composite's whole water cost)", subs: [
    { from: "if(front.a<.5){return finishAerated(scene.rgb,ndc);}", to: "if(front.a>-1.0){return finishAerated(scene.rgb,ndc);}" }] },
  noaer: { what: "no whitewater aeration term: finishAerated becomes finish, at every return and in the dry grade", subs: [
    { from: "return finishAerated(", to: "return finish(", count: "any" }] },
  norigidcam: { what: "no camera-ray rigid trace or contact refine", subs: [
    { from: "if(u.gridInfo.w>.5&&rigidHitMayLieWithin(", to: "if(false&&rigidHitMayLieWithin(" }] },
  norigidexit: { what: "no refracted-ray rigid trace", subs: [
    { from: "let rigidExit=nearestRigidBefore(innerOrigin,inside,select(1e20,thickness-innerStep,meshExitValid));", to: "let rigidExit=RigidHit(1e20,vec3f(0,1,0));" }] },
  norear: { what: "no rear water interval behind the exit", subs: [
    { from: "transmittedScene=compositeRearWater(backgroundUV,refractedBackground(backgroundUV,outgoing));", to: "transmittedScene=refractedBackground(backgroundUV,outgoing);" }] },
  nointernal: { what: "no internal reflection at the exit", subs: [
    { from: "if(exitReflectance>0.0){transmittedScene=mix(", to: "if(false){transmittedScene=mix(" }] },
  nocontact: { what: "no back-face solid contact search", subs: [
    { from: "if(!opaqueSolidExit&&meshExitValid&&exit.solid<.5){contactGap=", to: "if(false){contactGap=" }] },
  nosubmerged: { what: "no submerged receiver shading", subs: [
    { from: "transmittedScene=submergedReceiver(exit,textureUV,cellSize);", to: "transmittedScene=scene.rgb;" }] },
  norefl: { what: "no filtered reflection lookup (a constant grey reflection)", subs: [
    { from: "let reflected=filteredWaterReflection(frontReflections,frontPosition,frontNormal,textureUV,front.xyz,n,reflectedDir,cellSize);", to: "let reflected=vec3f(.5);" }] },
  noworld: { what: "no world transmission lookup", subs: [
    { from: "if(waterWorldTransmissionEligible(meshExitValid,opaqueSolidExit,worldTransmission.a,thickness)){", to: "if(false){" }] },
  nofilm: { what: "no wall film recovery on the front surface", subs: [
    { from: "let frontNormalSample=safeInterfaceSample(frontNormal,textureUV);let filmDensity=recoveredWallFilm(front,frontNormalSample);",
      to: "let frontNormalSample=safeInterfaceSample(frontNormal,textureUV);let filmDensity=0.0;" }] },
  // Splits of norigidcam: the band test (rigidHitMayLieWithin) against the march it gates, and the test's two halves.
  nocammarch: { what: "camera-ray band test kept, the march it gates replaced by a miss", subs: [
    { from: "{rigidFront=nearestRigidBefore(ro,rd,frontDepth+contactBand);}", to: "{rigidFront=RigidHit(5e19,vec3f(0,1,0));}" }] },
  nobandsampled: { what: "band test never answers true for a sampled volume (its brick-index box read)", subs: [
    { from: "if(sampledRasterSegmentMayHit(qinv(body.orientation,ro-body.positionRadius.xyz),qinv(body.orientation,rd),i,max(lo,0.0),hi)){return true;}", to: "{}" }] },
  nobandclosed: { what: "band test never answers true for a closed-form body", subs: [
    { from: "else{let t=bodyRigidHitBefore(ro,rd,body,i,1e20).t;if(t>=lo&&t<=hi){return true;}}", to: "else{}" }] },
  clipband: { what: "candidate (exact): the band brick test clips its segment to the volume's grid box before reading bricks", subs: [
    { from: " let v=sampledRasterVolume(bodyIndex);let s=1.0/(8.0*v.cell);let a=(o+d*lo-v.origin)*s;let b=(o+d*hi-v.origin)*s;",
      to: " let v=sampledRasterVolume(bodyIndex);let s=1.0/(8.0*v.cell);let E=v.cell;let gmin=v.origin;let gmax=gmin+vec3f(v.dims*8)*E;var t0=lo;var t1=hi;" +
        "for(var k=0u;k<3u;k++){if(abs(d[k])<1e-15){if(o[k]<gmin[k]-1e-3*E||o[k]>gmax[k]+1e-3*E){return false;}continue;}" +
        "let ta=(gmin[k]-o[k])/d[k];let tb=(gmax[k]-o[k])/d[k];t0=max(t0,min(ta,tb));t1=min(t1,max(ta,tb));}" +
        "let pad=1e-3*E+4e-7*max(abs(t0),abs(t1));t0=max(lo,t0-pad);t1=min(hi,t1+pad);if(!(t0<=t1)){return false;}" +
        "let a=(o+d*t0-v.origin)*s;let b=(o+d*t1-v.origin)*s;" }] },
  walkband: { what: "candidate (exact): clipband, then the brick test walks the segment in pieces no longer than a brick (a padded box each) instead of one box of its ends (and no 64-brick 'march' fallback)", subs: [
    { from: " let v=sampledRasterVolume(bodyIndex);let s=1.0/(8.0*v.cell);let a=(o+d*lo-v.origin)*s;let b=(o+d*hi-v.origin)*s;",
      to: " let v=sampledRasterVolume(bodyIndex);let s=1.0/(8.0*v.cell);let E=v.cell;let gmin=v.origin;let gmax=gmin+vec3f(v.dims*8)*E;var t0=lo;var t1=hi;" +
        "for(var k=0u;k<3u;k++){if(abs(d[k])<1e-15){if(o[k]<gmin[k]-1e-3*E||o[k]>gmax[k]+1e-3*E){return false;}continue;}" +
        "let ta=(gmin[k]-o[k])/d[k];let tb=(gmax[k]-o[k])/d[k];t0=max(t0,min(ta,tb));t1=min(t1,max(ta,tb));}" +
        "let pad=1e-3*E+4e-7*max(abs(t0),abs(t1));t0=max(lo,t0-pad);t1=min(hi,t1+pad);if(!(t0<=t1)){return false;}" +
        "let pieces=max(1u,u32(ceil((t1-t0)*length(d)*s)));if(pieces>32u){return true;}" +
        "for(var j=0u;j<pieces;j++){let pa=mix(t0,t1,f32(j)/f32(pieces));let pb=select(mix(t0,t1,f32(j+1u)/f32(pieces)),t1,j+1u==pieces);" +
        "let a=(o+d*pa-v.origin)*s;let b=(o+d*pb-v.origin)*s;" },
    { from: " let n=high-low+vec3i(1);if(n.x*n.y*n.z>64){return true;}\n for(var z=low.z;z<=high.z;z++){for(var y=low.y;y<=high.y;y++){for(var x=low.x;x<=high.x;x++){if(sampledRasterBrick(v,vec3i(x,y,z)).x>=0.0){return true;}}}}",
      to: " for(var z=low.z;z<=high.z;z++){for(var y=low.y;y<=high.y;y++){for(var x=low.x;x<=high.x;x++){if(sampledRasterBrick(v,vec3i(x,y,z)).x>=0.0){return true;}}}}}" }] },
  showband: { what: "diagnostic image: paints red every pixel whose band test answers 'march'", subs: [
    { from: "{rigidFront=nearestRigidBefore(ro,rd,frontDepth+contactBand);}", to: "{return vec4f(1.0,0.0,0.0,1.0);}" }] },
  deadmarch: { what: "diagnostic: the camera-ray march stays compiled but never runs (a runtime-false uniform gate): separates its presence (registers) from its execution", subs: [
    { from: "{rigidFront=nearestRigidBefore(ro,rd,frontDepth+contactBand);}", to: "{if(u.viewport.x<1e30){rigidFront=RigidHit(5e19,vec3f(0,1,0));}else{rigidFront=nearestRigidBefore(ro,rd,frontDepth+contactBand);}}" }] },
  deadrefine: { what: "diagnostic: the contact refine stays compiled but never runs (runtime-false uniform gate)", subs: [
    { from: "let contact=refineContactSurface(ro,rd,frontDepth,cellSize);if(contact.valid){", to: "var contact=ContactSurface();if(u.viewport.x>1e30){contact=refineContactSurface(ro,rd,frontDepth,cellSize);}if(contact.valid){" }] },
  showsteps: { what: "diagnostic image: camera-march pixels painted by their total sampled-march steps (red > 32, green > 256, blue > 1024; black: marched, 32 or fewer)", subs: [
    { from: "fn sampledRasterMarch(v:SampledVolumeRaster,o:vec3f,d:vec3f,maxT:f32)->SampledRasterSpan{", to: "var<private> probeSteps:u32;\nfn sampledRasterMarch(v:SampledVolumeRaster,o:vec3f,d:vec3f,maxT:f32)->SampledRasterSpan{" },
    { from: " for(var iteration=0u;iteration<SAMPLED_RASTER_MAX_STEPS&&t<t1;iteration++){\n  var next=0.0;", to: " for(var iteration=0u;iteration<SAMPLED_RASTER_MAX_STEPS&&t<t1;iteration++){\n  probeSteps+=1u;var next=0.0;" },
    { from: "{rigidFront=nearestRigidBefore(ro,rd,frontDepth+contactBand);}", to: "{probeSteps=0u;rigidFront=nearestRigidBefore(ro,rd,frontDepth+contactBand);return vec4f(select(0.0,1.0,probeSteps>32u),select(0.0,1.0,probeSteps>256u),select(0.0,1.0,probeSteps>1024u),1.0);}" }] },
  showcap: { what: "diagnostic image: camera-march pixels where a sampled march reached its step cap (red), took over 2048 steps in all (green), or ran over 4 sampled marches past the box clip (blue)", subs: [
    { from: "fn sampledRasterMarch(v:SampledVolumeRaster,o:vec3f,d:vec3f,maxT:f32)->SampledRasterSpan{", to: "var<private> probeSteps:u32;var<private> probeCapped:u32;var<private> probeMarches:u32;\nfn sampledRasterMarch(v:SampledVolumeRaster,o:vec3f,d:vec3f,maxT:f32)->SampledRasterSpan{" },
    { from: " var t=t0;var here=sampledRasterProbe(v,o+d*t);\n", to: " probeMarches+=1u;var t=t0;var here=sampledRasterProbe(v,o+d*t);\n" },
    { from: " for(var iteration=0u;iteration<SAMPLED_RASTER_MAX_STEPS&&t<t1;iteration++){\n  var next=0.0;", to: " for(var iteration=0u;iteration<SAMPLED_RASTER_MAX_STEPS&&t<t1;iteration++){\n  probeSteps+=1u;if(iteration+1u==SAMPLED_RASTER_MAX_STEPS){probeCapped=1u;}var next=0.0;" },
    { from: "{rigidFront=nearestRigidBefore(ro,rd,frontDepth+contactBand);}", to: "{probeSteps=0u;probeCapped=0u;probeMarches=0u;rigidFront=nearestRigidBefore(ro,rd,frontDepth+contactBand);return vec4f(f32(probeCapped),select(0.0,1.0,probeSteps>2048u),select(0.0,1.0,probeMarches>4u),1.0);}" }] },
  showstall: { what: "diagnostic image: for camera-march pixels with a capped sampled march, which step kind it ended in: red a step that did not advance t, green the empty-brick path, blue the occupied path", subs: [
    { from: "fn sampledRasterMarch(v:SampledVolumeRaster,o:vec3f,d:vec3f,maxT:f32)->SampledRasterSpan{", to: "var<private> probeFlags:vec3f;\nfn sampledRasterMarch(v:SampledVolumeRaster,o:vec3f,d:vec3f,maxT:f32)->SampledRasterSpan{" },
    { from: "  next=min(t1,next);\n  let ahead=sampledRasterProbe(v,o+d*next);", to: "  next=min(t1,next);\n  if(iteration+1u==SAMPLED_RASTER_MAX_STEPS){probeFlags=vec3f(select(0.0,1.0,next<=t),select(0.0,1.0,here.slot<0.0),select(0.0,1.0,here.slot>=0.0));}\n  let ahead=sampledRasterProbe(v,o+d*next);" },
    { from: "{rigidFront=nearestRigidBefore(ro,rd,frontDepth+contactBand);}", to: "{probeFlags=vec3f(0.0);rigidFront=nearestRigidBefore(ro,rd,frontDepth+contactBand);return vec4f(probeFlags,1.0);}" }] },
  nudgefix: { what: "the sampled march's empty-brick step at least two f32 ulps of t (the fix in rigid-cut-render.ts), applied to a shader without it; a probe on one with it fails to match", subs: [
    { from: "next=max(leave,t+here.skip)+1e-4*E;", to: "next=max(leave,t+here.skip)+max(1e-4*E,2.4e-7*abs(t));" }] },
  bandsphere: { what: "candidate (exact if every body's positionRadius.w bounds its surface): the band test skips a body whose bounding sphere the band segment misses, before its full hit", subs: [
    { from: "fn rigidHitMayLieWithin(ro:vec3f,rd:vec3f,lo:f32,hi:f32)->bool{", to: `${SPHERE_SPAN}\nfn rigidHitMayLieWithin(ro:vec3f,rd:vec3f,lo:f32,hi:f32)->bool{` },
    { from: "else{let t=bodyRigidHitBefore(ro,rd,body,i,1e20).t;if(t>=lo&&t<=hi){return true;}}", to: "else{if(!rigidSphereMeets(ro,rd,body.positionRadius,lo,hi)){continue;}let t=bodyRigidHitBefore(ro,rd,body,i,1e20).t;if(t>=lo&&t<=hi){return true;}}" }] },
  picksphere: { what: "candidate (exact under the same bound): the nearest-body pick skips a body whose bounding sphere the ray misses before the nearest hit so far (camera and refracted traces)", subs: [
    { from: "fn pickNearestRigidBefore(ro:vec3f,rd:vec3f,tMax:f32)->RigidPick{", to: `${SPHERE_SPAN.replace("rigidSphereMeets", "rigidSphereMeetsPick")}\nfn pickNearestRigidBefore(ro:vec3f,rd:vec3f,tMax:f32)->RigidPick{` },
    { from: "if(i>=u32(round(u.options.z))){break;}let hit=bodyRigidHitBefore(ro,rd,bodies[i],i,best.t);", to: "if(i>=u32(round(u.options.z))){break;}if(!rigidSphereMeetsPick(ro,rd,bodies[i].positionRadius,0.0,best.t)){continue;}let hit=bodyRigidHitBefore(ro,rd,bodies[i],i,best.t);" }] },
  norefine: { what: "no contact refine after a band hit", subs: [
    { from: "let contact=refineContactSurface(ro,rd,frontDepth,cellSize);if(contact.valid){", to: "let contact=refineContactSurface(ro,rd,frontDepth,cellSize);if(false&&contact.valid){" }] },
};

function occurrences(text: string, part: string) { let n = 0; for (let i = text.indexOf(part); i >= 0; i = text.indexOf(part, i + part.length)) n++; return n; }

export function patchComposite(source: string, names: string[]): string {
  let code = source;
  for (const name of names) {
    const probe = COMPOSITE_PROBES[name];
    if (!probe) throw new Error(`COMPOSITE_PROBE: unknown probe '${name}' (known: ${Object.keys(COMPOSITE_PROBES).join(", ")})`);
    for (const s of probe.subs) {
      const n = occurrences(code, s.from), want = s.count ?? 1;
      if (want === "any" ? n === 0 : n !== want) throw new Error(`COMPOSITE_PROBE ${name}: '${s.from.slice(0, 60)}' matches ${n} times, expected ${want}`);
      code = code.split(s.from).join(s.to);
    }
  }
  return code;
}
