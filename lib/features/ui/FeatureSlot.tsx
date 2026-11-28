"use client";
import { useMemo } from "react";
import { ParticleDisplayLines, SurfaceDisplayRow } from "../surface-display/ui";
import { VisualLayerLegendControl, VisualLayersControl } from "../field-view/layers-ui";
import { UniformTunePanel } from "../../../components/UniformCoarseControl";

import { resolvedMethodValues } from "../../core/stores/method-store";
import { useSession } from "../../core/session/session-context";
import { SVO_FEATURE_VIEWS } from "../../svo/pipeline/ui-slots";
import { GravityRow, GravityYRow } from "../gravity/ui";
import { SimulationCostLines, SimulationMoreLines, SimulationStepLine } from "../simulation/ui";
import { InstrumentLines, PerformanceLoadLines } from "../view-rail/ui";
import { ClothConvergenceLines, ClothCostLines, ClothSettingsLines } from "../cloth/ui";
import { FrameCostLines, FrameMoreLines } from "../../svo/pipeline/ui";
import { composeFeatureUI } from "./composition";
import type { FeatureComposition } from "../../framework/composition";
import { ComposedFeatureSlot, type FeatureControlViews } from "../../framework/ui/slot";
import type { WidgetProvider } from "../../framework/widgets";
import type { PaneId } from "../../core/session/session";
import type { WidgetContext } from "../control-widgets/context";
import { interactionEntityWidgets } from "../control-widgets/interaction-entity";
import { waterSceneWidgets } from "../control-widgets/water-scenes";
import { rigidMotorWidgets } from "../control-widgets/rigid-motor";
import { ControlWidgetLayer, type WidgetViews } from "../control-widgets/ui";

/** Only application composition knows the installed React implementations. */
export const applicationViews: FeatureControlViews = {
  "presentation.surface-display/mode": SurfaceDisplayRow,
  "presentation.surface-display/particles": ParticleDisplayLines,
  "presentation.visual-layers/layers": VisualLayersControl,
  "presentation.visual-layers/legend": VisualLayerLegendControl,
  "uniform.detail-tuning/dials": UniformTunePanel,
  "scene.gravity/enabled": GravityRow,
  "scene.gravity/y": GravityYRow,
  "simulation/step": SimulationStepLine,
  "simulation/cost": SimulationCostLines,
  "simulation/more": SimulationMoreLines,
  "cloth/cost": ClothCostLines,
  "cloth/convergence": ClothConvergenceLines,
  "cloth/settings": ClothSettingsLines,
  "view.rail/frame": FrameCostLines,
  "view.rail/frame-more": FrameMoreLines,
  "view.rail/load": PerformanceLoadLines,
  "view.rail/instruments": InstrumentLines,
  ...SVO_FEATURE_VIEWS,
};

/** The installed features, as the session's method and selections resolve them. */
export function useFeatureComposition(): FeatureComposition {
  const session = useSession();
  const methodId = session.method(state => state.methodId);
  const quality = session.method(state => state.quality);
  const overrides = session.method(state => state.overrides);
  const primary = session.ui(state => state.svoPrimaryTraversal);
  const lighting = session.ui(state => state.svoConeTracingMode);
  const reconstruction = session.ui(state => state.svoRenderTuning.coneRadianceReconstruction);
  const fluid = session.scene(state => state.scene.systems?.fluid !== false);
  const cloth = session.scene(state => (state.scene.cloth?.length ?? 0) > 0);
  // Composing validates and deep-freezes the whole feature catalog, and its
  // inputs move with the method, not with the host. The scene toolstrip rides
  // the camera, so it re-renders on every orbit step: recomposing there was
  // most of that column's render cost, six slots over, at pointer rate.
  return useMemo(() => composeFeatureUI(methodId, fluid, {
    "svo.primary-visibility": primary,
    "svo.lighting-visibility": lighting,
    "svo.radiance-reconstruction": reconstruction,
  }, fluid ? resolvedMethodValues({ methodId, quality, overrides }) : {}, cloth),
  [methodId, quality, overrides, fluid, cloth, primary, lighting, reconstruction]);
}

export function FeatureSlot({ slot }: { readonly slot: string }) {
  return <ComposedFeatureSlot composition={useFeatureComposition()} views={applicationViews} slot={slot} />;
}

/** Everything in a scene that can be driven from an on-screen widget; a new kind is one more provider. */
export const applicationWidgetProviders: readonly WidgetProvider<WidgetContext>[] = [interactionEntityWidgets, rigidMotorWidgets, waterSceneWidgets];
/** Bespoke widget renderers by `ControlWidget.view`; a widget without one is drawn channel by channel. */
export const applicationWidgetViews: WidgetViews = {};

export function PaneControlWidgets({ paneId }: { readonly paneId: PaneId }) {
  return <ControlWidgetLayer paneId={paneId} providers={applicationWidgetProviders} views={applicationWidgetViews} />;
}
