/**
 * The net's cloth document: a rectangle of netting between two poles, each pole holding one whole side edge
 * (ClothDocument.attachments, one per edge vertex), so the net hangs between them as a trough. The rest shape is flat
 * at the poles' height with the poles at its edges; the controller then brings the poles closer than the net is wide
 * (`spread`), and the slack is the trough's depth.
 *
 * Netting: light, strong, nearly inextensible twine; in water, a mesh's drag (normal 0.4, tangential 0.05 of
 * rho v^2 A / 2 over the net's area) and nylon's density (1140 kg/m^3: it barely sinks).
 */
import { clothGridData } from "../../cloth/grid";
import type { ClothBodyAttachment, ClothDocument, ClothMaterial } from "../../cloth/types";

export const NETTING: ClothMaterial = { id: "netting", arealDensity_kg_m2: 0.06, stretchWarp_N_m: 2000, stretchWeft_N_m: 2000, shear_N_m: 20, poisson: 0.2,
  compressionRatio: 0.05, bending_N_m: 1e-5, damping_s: 0.002, thickness_m: 2e-3, strainLimit: 0.05,
  fluid: { normalDrag: 0.4, tangentialDrag: 0.05, density_kg_m3: 1140 } };

/** Newton caps for a small net at 1/60 s. The 'tolerance' stop (stated, not left to the default) until the C1 contact
 * field and the OGC activation margin land: the net does not reach the f32 floor at these caps (0 of 136 steps), so
 * its steps run to the caps either way, and it stays bit-identical to the solver before the floor stop. */
export const NET_NEWTON = { iterations: 4, pcgIterations: 40, pcgTolerance: 1e-3, residualTolerance: 1e-4, stop: "tolerance" } as const;

export interface NetClothOptions {
  readonly id?: string;
  /** The net's centre at rest (the poles' height). */
  readonly centre_m: readonly [number, number, number];
  /** Along the poles (x) and between them (z), at rest. */
  readonly length_m: number;
  readonly width_m: number;
  readonly columns: number;
  readonly rows: number;
  /** The poles' world body ids (`interactive:<entity>`): the left holds the -z edge, the right the +z edge. */
  readonly left: string;
  readonly right: string;
}

/** The net's document. Each edge vertex is one attachment (a ball of half a cell about its rest point). */
export function netClothDocument(o: NetClothOptions): ClothDocument {
  const [cx, cy, cz] = o.centre_m;
  const data = clothGridData({ columns: o.columns, rows: o.rows, width_m: o.width_m, height_m: o.length_m,
    origin_m: [cx - o.length_m / 2, cy, cz - o.width_m / 2], warp: [0, 0, 1], weft: [1, 0, 0] });
  const radius = 0.4 * Math.min(o.width_m / (o.columns - 1), o.length_m / (o.rows - 1));
  const attachments: ClothBodyAttachment[] = [];
  for (let j = 0; j < o.rows; j++) for (const [i, body] of [[0, o.left], [o.columns - 1, o.right]] as const) {
    const v = j * o.columns + i;
    attachments.push({ body, rest_m: [data.restPositions_m[3 * v]!, data.restPositions_m[3 * v + 1]!, data.restPositions_m[3 * v + 2]!], radius_m: radius });
  }
  return { schemaVersion: "2.0.0", id: o.id ?? "net", geometry: { kind: "inline", data }, materials: [NETTING],
    // Nylon netting on wet stone: its friction on the creek's banks and bed (the scene's box fills).
    // Two least-shift redos before the certified fail-safe (contactRedoRounds; the engine takes 8): a step without a
    // conflict is bit-identical, and 6 fewer empty redo slots save about 0.8 ms of detection a step (2026-12-07).
    solver: { integrator: "bdf2", newton: { ...NET_NEWTON }, solidFriction: 0.4, contactRedoRounds: 2 }, attachments };
}
