import type { WidgetProvider } from "../../framework/widgets";
import { simulation } from "../../core/simulation/controller";
import { sessionToolHost } from "../../core/voxel-editor/session-host";
import { publishSolidPatches } from "../../core/voxel-editor/transaction";
import type { WidgetContext } from "./context";
import type { Vec3 } from "../../core/model";
import { awningSlat } from "../../core/water-in-motion/awning";

const cuts: Record<string, { label: string; min: Vec3; max: Vec3 }> = {
  "inside-the-glacier": {
    label: "Widen the moulin",
    // The moulin's own six cells across the lip, opened to a 1.4 m slot along it.
    min: { x: -0.84, y: 2, z: -0.56 },
    max: { x: 0.56, y: 3.97, z: -0.19 },
  },
  // A gate through the 0.2 m of sand between the pouring basin and the blind end
  // of the leg runner, floored level with both and open through the pouring cup:
  // half the pour takes the legs.
  "bronze-pour": {
    label: "Cut a runner",
    min: { x: -2.48, y: 0.51, z: 1.45 },
    max: { x: -2.11, y: 1.1, z: 1.85 },
  },
  // The slat under the spill board's centre notch: its sill drops to the valley seam and the pocket empties.
  "monsoon-market-awning": { label: "Knock out the slat", ...awningSlat },
  "causeway-at-low-tide": {
    label: "Breach the road",
    min: { x: 0.59, y: 0.19, z: -1.04 },
    max: { x: 1.04, y: 1.2, z: -0.09 },
  },
};

export const waterSceneWidgets: WidgetProvider<WidgetContext> = {
  id: "water-scenes",
  widgets({ scene }) {
    const id = scene.sceneId,
      cut = cuts[id];
    const controls =
      id === "brass-orrery" && scene.fluid.inflow
        ? [
            {
              kind: "axis1" as const,
              id: "aim",
              label: "Stream position",
              min: -100,
              max: 100,
              step: 5,
              unit: "%",
              value: Math.round(
                ((scene.fluid.inflow.center_m.x + 0.64) / 0.4) * 100,
              ),
            },
          ]
        : id === "drowned-stepwell" && scene.fluid.inflow
          ? [
              {
                kind: "action" as const,
                id: "gate",
                label:
                  scene.fluid.inflow.enabled === false
                    ? "Open the inlet"
                    : "Close the inlet",
              },
            ]
          : cut
            ? [{ kind: "action" as const, id: "cut", label: cut.label }]
            : [];
    return controls.length
      ? [
          {
            id: "water-scene/" + id,
            target: "scene:" + id,
            label: {
              "brass-orrery": "Feed nozzle",
              "drowned-stepwell": "Sluice",
              "inside-the-glacier": "Ice ceiling",
              "bronze-pour": "Sand mould",
              "causeway-at-low-tide": "Causeway",
              "monsoon-market-awning": "Spill board",
            }[id]!,
            placement: { anchor: "bottom-left" },
            channels: controls,
          },
        ]
      : [];
  },
  input({ paneId }, widget, channel, value) {
    const session = simulation.session(paneId),
      s = session.scene.getState().scene,
      flow = s.fluid.inflow;
    if (widget !== "water-scene/" + s.sceneId) return;
    if (
      channel === "aim" &&
      s.sceneId === "brass-orrery" &&
      typeof value === "number" &&
      Number.isFinite(value) &&
      flow
    ) {
      simulation.applyRuntimeControl(
        {
          fluid: {
            ...s.fluid,
            inflow: {
              ...flow,
              center_m: {
                ...flow.center_m,
                x: -0.64 + 0.004 * Math.min(100, Math.max(-100, value)),
              },
            },
          },
        },
        paneId,
      );
    } else if (
      channel === "gate" &&
      s.sceneId === "drowned-stepwell" &&
      value === true &&
      flow
    ) {
      simulation.applyRuntimeControl(
        {
          fluid: {
            ...s.fluid,
            inflow: { ...flow, enabled: flow.enabled === false },
          },
        },
        paneId,
      );
    } else if (channel === "cut" && value === true && cuts[s.sceneId]) {
      const cut = cuts[s.sceneId]!,
        accept = simulation.liveSolidEditAcceptance(paneId);
      if (!accept || session.ui.getState().voxelStrokePending) return;
      const host = sessionToolHost(session, accept),
        base = host.scene(),
        h = base.voxelDomain.finestCellSize_m;
      const cell = (p: Vec3): [number, number, number] => [
        Math.round((p.x + base.container.width_m / 2) / h),
        Math.round(p.y / h),
        Math.round((p.z + base.container.depth_m / 2) / h),
      ];
      host.begin(cut.label);
      void publishSolidPatches(host, base, [
        {
          operation: "clear",
          affectsScenery: true,
          minimum: cell(cut.min),
          maximumExclusive: cell(cut.max),
        },
      ]).catch((error) =>
        session.runtime.getState().setNotice(String(error), "warn"),
      );
    }
  },
};
