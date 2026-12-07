/**
 * Diagnostic probes for the layered water optical composite (`compositeShader` in lib/core/webgpu-water-pipeline.ts).
 * Each probe removes one stage by exact text substitution. game-play.mts `COMPOSITE_PROBE=name[,name]` with
 * `BENCH=tick:K` draws the frozen state alternately with the shipped composite and with a copy patched by the named
 * probes, and prints both arms' render GPU p50. Probes are diagnostics, never candidate changes: they change the image.
 * Every substitution must match the stated number of times, so a probe that no longer applies fails instead of
 * measuring the unpatched shader.
 */
type Sub = { from: string; to: string; count?: number | "any" };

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
  nofilm: { what: "no wall film recovery", subs: [
    { from: "let filmDensity=recoveredWallFilm(front,frontNormalSample);", to: "let filmDensity=0.0;" }] },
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
