"use client";

import {
  Aperture,
  ArrowDownToLine,
  Download,
  FilePlus2,
  Save,
  Upload,
  Beaker,
  Box,
  Brush,
  Check,
  Circle,
  Columns2,
  Crosshair,
  Cylinder,
  Droplet,
  DropletOff,
  Droplets,
  Egg,
  Eraser,
  Gauge,
  Hand,
  Library,
  Pill,
  PanelLeftClose,
  ScanSearch,
  Shapes,
  SlidersHorizontal,
  SprayCan,
  Square,
  SquareDashed,
  Trash2,
  ArrowLeftRight,
  Workflow,
  Lightbulb,
  Sun,
  Lamp,
  type LucideIcon,
} from "lucide-react";
import type { EditorActionIcon as EditorActionIconName } from "../lib/core/editor-action";

/**
 * The one place a verb becomes a picture.
 *
 * `EditorActionIcon` is a closed vocabulary declared in core beside the entities
 * that use it; core may not import React, so the resolution happens here. That
 * split is what lets an entity say "this action drops something" without also
 * deciding what a drop looks like, and it makes changing the icon set — or
 * drawing the same vocabulary somewhere other than the ring — one edit.
 *
 * `satisfies Record<…>` rather than an index signature: a name added to the
 * union without an icon is a compile error, so a wedge can never be silently
 * blank.
 */
const ICONS = {
  edit: SlidersHorizontal,
  delete: Trash2,
  "water-ball": Droplet,
  solid: Box,
  paint: Brush,
  erase: Eraser,
  region: SquareDashed,
  hose: SprayCan,
  "tap-open": Droplets,
  "tap-close": DropletOff,
  prop: Shapes,
  carry: Hand,
  drop: ArrowDownToLine,
  sphere: Circle,
  box: Square,
  cylinder: Cylinder,
  capsule: Pill,
  cup: Beaker,
  "rounded-plate": Square,
  "sampled-volume": Square,
  ellipsoid: Egg,
  pipeline: Workflow,
  "render-pipeline": Aperture,
  diagnostics: Gauge,
  // The two pointer probes: a reticle for the one that aims a ray at a pixel,
  // a framed magnifier for the one that reads the cell behind it.
  "trace-ray": Crosshair,
  "inspect-cell": ScanSearch,
  // The shelf a scene comes off, for the wedge that raises the chooser; the
  // document verbs beside it wear the file they act on.
  scene: Library,
  "scene-new": FilePlus2,
  "scene-save": Save,
  "scene-export": Download,
  "scene-import": Upload,
  // The mode itself is two panes; its three verbs are what happens to them.
  compare: Columns2,
  "compare-close": PanelLeftClose,
  "compare-keep": Check,
  "compare-swap": ArrowLeftRight,
  // The lights: the category is a bulb, its two members the sun and a lamp.
  light: Lightbulb,
  sun: Sun,
  lamp: Lamp,
} satisfies Record<EditorActionIconName, LucideIcon>;

/**
 * Draw one inline, for a verb that appears in ordinary layout.
 *
 * The ring is no longer the only place a verb is offered — a toolstrip row can
 * carry one too — and a row is a `<div>`, where `EditorActionIconMark`'s `<g>`
 * is not legal. Both go through the one table above on purpose: "delete" has to
 * be the same picture whether the reader met it on a wedge or on a row, and
 * that only holds while one place decides what it looks like. Sized for a strip
 * row by default, which is smaller than a wedge's; the stroke stays a hair
 * heavier so it survives at 14px.
 */
export function EditorActionGlyph({ name, size = 14 }: {
  name: EditorActionIconName;
  size?: number;
}) {
  const Icon = ICONS[name];
  return <Icon width={size} height={size} strokeWidth={1.7} aria-hidden />;
}

/**
 * Draw a plugin-declared 24-box path the same way — for verbs whose picture is
 * data rather than a name, e.g. a voxel tool's own icon. Same box, stroke and
 * colour handling as the lucide set, so the two are indistinguishable in a row
 * or on a wedge.
 */
export function EditorActionPathGlyph({ path, size = 14 }: { path: string; size?: number }) {
  return <svg viewBox="0 0 24 24" width={size} height={size} fill="none" stroke="currentColor"
    strokeWidth={1.7} strokeLinecap="round" strokeLinejoin="round" aria-hidden><path d={path} /></svg>;
}

/**
 * Draw one, centred on a point in an SVG's own coordinate system.
 *
 * Nested `<svg>` inside a `<g>` rather than a `<foreignObject>`: the icon is
 * vector art in the same document, so it inherits `currentColor` from the wedge
 * that owns it and scales with the ring instead of being a rectangle of HTML
 * pinned over it.
 */
export function EditorActionIconMark({ name, path, x, y, size = 21 }: {
  name?: EditorActionIconName;
  /** A raw 24-box path, drawn when no `name` is given — see `EditorAction.iconPath`. */
  path?: string;
  x: number;
  y: number;
  size?: number;
}) {
  const Icon = name ? ICONS[name] : undefined;
  return <g transform={`translate(${x - size / 2} ${y - size / 2})`} className="radial-icon">
    {Icon ? <Icon width={size} height={size} strokeWidth={1.6} aria-hidden />
      : <svg viewBox="0 0 24 24" width={size} height={size} fill="none" stroke="currentColor"
        strokeWidth={1.6} strokeLinecap="round" strokeLinejoin="round" aria-hidden><path d={path} /></svg>}
  </g>;
}
