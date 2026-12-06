/**
 * Broadside's sails: real cloth (lib/cloth), held by the galleon it belongs to through ClothDocument.attachments
 * (lib/cloth/coupling.ts), so the canvas swings and fills as the ship heels and turns, and its reaction goes back to the
 * hull as an impulse in the step's exchange.
 *
 * One document per galleon holds that ship's two courses (the main and the fore, the big lower sails) as two
 * disconnected rectangles in one mesh. One document per ship, not per sail: each document is its own solver chain,
 * and a cloth held by a dynamic body must be one PCG patch of at most 256 vertices (2 x 12 x 10 = 240 here). The
 * authored asset carries only the two topsails (its "sail" material, excluded from the solid body with the rope); the
 * courses are cloth hung below them.
 *
 * Geometry, body frame (the galleon's: bow +z, starboard -x, keel to deck +y), measured off the baked volume:
 * the main mast stands at z 0.285 with its course yard at y 1.88; the fore mast at z 1.485 with its yard at y 1.67.
 * Each course hangs from just under its yard to above the rail, a hand's breadth forward of its mast so the canvas
 * clears the spar (a document never contacts the body it is attached to, so this keeps it visibly clear).
 *
 * Attachments: every vertex of the top row (the yard) and the two bottom corners (the sheets). `rest_m` selects rest
 * vertices within `radius_m`, and each anchor is captured on the first step from where its vertex then is, so the
 * rest shape is authored in world space at the ship's start pose.
 *
 * Canvas: heavy sailcloth (0.35 kg/m^2), stiff in-plane and nearly inextensible, soft in bending; in water a sheet's
 * drag (normal 1.0, tangential 0.05) and canvas's wet density (1500 kg/m^3: a torn sail in the sea sinks slowly).
 * There is no wind term in the cloth yet: the helm still applies the sails' drive (helmWrench), and these sails hang.
 */
import { clothGridData } from "../../cloth/grid";
import type { ClothBodyAttachment, ClothDocument, ClothMaterial } from "../../cloth/types";
import type { Quaternion, SceneDescription, Vec3 } from "../../core/model";
import { quaternionRotate } from "../../core/rigid-body";
import { SHIP_KIND } from "./ship";

export const CANVAS: ClothMaterial = { id: "canvas", arealDensity_kg_m2: 0.35, stretchWarp_N_m: 2e4, stretchWeft_N_m: 2e4, shear_N_m: 200, poisson: 0.2,
  compressionRatio: 0.05, bending_N_m: 1e-4, damping_s: 0.002, thickness_m: 1e-3, strainLimit: 0.05,
  baseColor: [0.62, 0.55, 0.42], fluid: { normalDrag: 1.0, tangentialDrag: 0.05, density_kg_m3: 1500 } };

/** Newton caps at 1/60 s: two 120-vertex sheets converge well inside these (the net's caps, a similar size). A step is
 * converged once its residual is within the f32 floor (`stop: "floor"`, lane N 72df78bc). The default tolerance lies
 * below f32's reach for the sails, so every step ran to the caps. From the same state the floor stop lands within
 * 0.3 mm of the capped step on 2 or 3 Newton iterations, and the sail pair costs 5.6 ms instead of 6.5 ms. */
export const SAIL_NEWTON = { iterations: 4, pcgIterations: 40, pcgTolerance: 1e-3, residualTolerance: 1e-4, stop: "floor" } as const;

export interface GalleonSail {
  readonly name: string;
  /** Body z of the sail's plane. */
  readonly z_m: number;
  /** Body y of the head (under the yard) and the foot (above the rail). */
  readonly head_y_m: number;
  readonly foot_y_m: number;
  /** Half the sail's width across the ship (body x). */
  readonly halfWidth_m: number;
}
/** The two courses, measured off the bake (see the header): 8 cm forward of each mast's centre. */
export const GALLEON_SAILS: readonly GalleonSail[] = [
  { name: "main course", z_m: 0.365, head_y_m: 1.84, foot_y_m: 0.9, halfWidth_m: 0.6 },
  { name: "fore course", z_m: 1.565, head_y_m: 1.63, foot_y_m: 0.92, halfWidth_m: 0.55 },
];
export const SAIL_GRID = { columns: 12, rows: 10 } as const;

/** The ship's two courses as one cloth document, at the ship's pose, held by the ship's body (`interactive:<shipId>`). */
export function galleonSailDocument(shipId: string, pose: { readonly position_m: Vec3; readonly orientation: Quaternion }, sails: readonly GalleonSail[] = GALLEON_SAILS): ClothDocument {
  const { columns, rows } = SAIL_GRID;
  if (sails.length * columns * rows > 256) throw new Error(`Broadside sails: ${sails.length * columns * rows} vertices exceed one cloth patch (256)`);
  const world = (p: Vec3): [number, number, number] => {
    const r = quaternionRotate(pose.orientation, p);
    return [pose.position_m.x + r.x, pose.position_m.y + r.y, pose.position_m.z + r.z];
  };
  const restPositions_m: number[] = [], uv: number[] = [], triangles: number[] = [], groups: number[] = [], attachments: ClothBodyAttachment[] = [];
  for (const sail of sails) {
    const width = 2 * sail.halfWidth_m, height = sail.head_y_m - sail.foot_y_m;
    if (!(width > 0 && height > 0)) throw new Error(`Broadside sail ${sail.name}: empty`);
    // Body frame: warp across the ship (+x), weft down the sail (-y) from the head's port end.
    const local = clothGridData({ columns, rows, width_m: width, height_m: height, origin_m: [-sail.halfWidth_m, sail.head_y_m, sail.z_m], warp: [1, 0, 0], weft: [0, -1, 0] });
    const base = restPositions_m.length / 3;
    for (let v = 0; v < columns * rows; v++) restPositions_m.push(...world({ x: local.restPositions_m[3 * v]!, y: local.restPositions_m[3 * v + 1]!, z: local.restPositions_m[3 * v + 2]! }));
    uv.push(...(local.uv ?? [])); groups.push(...(local.groups ?? [])); triangles.push(...local.triangles.map(i => i + base));
    const radius = 0.4 * Math.min(width / (columns - 1), height / (rows - 1));
    const hold = (v: number) => attachments.push({ body: `interactive:${shipId}`, rest_m: [restPositions_m[3 * (base + v)]!, restPositions_m[3 * (base + v) + 1]!, restPositions_m[3 * (base + v) + 2]!], radius_m: radius });
    for (let i = 0; i < columns; i++) hold(i);
    hold((rows - 1) * columns); hold(rows * columns - 1);
  }
  return { schemaVersion: "2.0.0", id: `${shipId}-sails`, geometry: { kind: "inline", data: { restPositions_m, triangles, uv, groups } }, materials: [CANVAS],
    // Two least-shift redos before the certified fail-safe (contactRedoRounds; the engine's default is 8): a step with no
    // contact conflict is bit-identical and launches 3 empty redo slots instead of 9 (lane N, cc249eeb).
    solver: { integrator: "bdf2", newton: { ...SAIL_NEWTON }, solidFriction: 0.4, contactRedoRounds: 2 }, attachments };
}

/** Every galleon's sails in a Broadside scene, at each ship's authored pose (the wiring line in index.ts). */
export function broadsideSailDocuments(scene: SceneDescription): ClothDocument[] {
  const ships = (scene.interaction?.entities ?? []).filter(e => e.kind === SHIP_KIND);
  if (!ships.length) throw new Error("Broadside sails: the scene has no galleons");
  return ships.map(ship => galleonSailDocument(ship.id, ship.transform));
}
