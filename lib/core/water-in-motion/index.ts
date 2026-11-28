import { orrery, orreryCamera } from "./orrery";
import { glacier, glacierCamera } from "./glacier";
import { causeway, causewayCamera } from "./causeway";
import { awning, awningCamera } from "./awning";
import { defineScene } from "../scene-definition";
import { NBFLIP_METHOD_PROFILE } from "../nbflip-paper-scenes";
import { foundry, foundryCamera } from "./foundry";
import { stepwell, stepwellCamera } from "./stepwell";
import type { CameraState, SceneDescription } from "../model";

const scenes: readonly [
  string,
  string,
  string,
  (withCollider?: boolean) => SceneDescription,
  Partial<CameraState>,
][] = [
  [
    "brass-orrery",
    "The Brass Orrery",
    "Aim the stream into the balanced brass scoop. Water pressure tips its bearing, swings the counterweight planet and pours into the second vessel.",
    orrery,
    orreryCamera,
  ],
  [
    "inside-the-glacier",
    "Inside the Glacier",
    "Meltwater runs along a blue vault and pours through a moulin. Widen the ice lip to turn the jet into a curtain.",
    glacier,
    glacierCamera,
  ],
  [
    "causeway-at-low-tide",
    "The Causeway at Low Tide",
    "The incoming tide threads three culverts in a crescent road. Breach a span to release the sheltered bay.",
    causeway,
    causewayCamera,
  ],
  [
    "monsoon-market-awning",
    "Monsoon on a Market Awning",
    "Rain ponds in the valley of a saffron canopy and spills through three notches into enamel bowls. Knock out the centre slat to empty the pocket.",
    awning,
    awningCamera,
  ],
  [
    "drowned-stepwell",
    "The Drowned Stepwell",
    "Green water climbs a sandstone stairwell and spills through four low aqueducts.",
    stepwell,
    stepwellCamera,
  ],
  [
    "bronze-pour",
    "The Bronze Pour",
    "Follow the hot metal from the crucible through the wings and neck of a heron mould. Cut the sand to reroute the pour.",
    foundry,
    foundryCamera,
  ],
];
export const waterInMotion = scenes.map(([id, name, blurb, build, camera]) =>
  defineScene({
    id,
    name,
    blurb,
    build,
    preview: () => build(false),
    camera,
    audience: "explore",
    shelf: "Water in motion",
    environment: "garden",
    containerShell: "authored",
    presentationMode: "full-scene",
    methodProfile: {
      ...NBFLIP_METHOD_PROFILE,
      overrides: {
        rigidCoupling: "on",
        ...(["inside-the-glacier", "bronze-pour"].includes(id)
          ? { engine: "uniform" }
          : {}),
      },
    },
    renderProfile: {
      resolutionScale: 1,
      stillResolutionScale: 1.25,
      environmentRefinementDepth: 2,
      shadowBiasCells: 0.16,
      interpolateWater: true,
      edgeAntialiasing: true,
      fluidSurfaceRenderMode: "shaded",
      fluidParticleDisplay: "off",
    },
  }),
);
