/**
 * Whether a cloth step counts as converged, as f32 can certify it (the floor rule; report only: the solver's stop and
 * caps are unchanged, so this changes no launch, cost or result).
 *
 * Each vertex's whole gradient g_v rounds against its own floor gFloor_v = 4 eps32 (|sum of its terms| + max column
 * |H| |x_v|) (nwGradient; its gradient record holds g_v and |g_v|^2 / gFloor_v^2). The step converged when
 *   sum_v |g_v|^2 <= sum_v gFloor_v^2,
 * the residual of a step with every vertex exactly at its floor: "every vertex within its floor" implies it, and the
 * old |P g| <= 1e-4 |m g| lies 3.6-4 orders below the floor's norm (about 0.6 |m g| on the sails), out of f32's reach.
 * A dynamic body coupled to the cloth must be settled too: within the Newton tolerance or its own f32 floor
 * (extBodyPrep's report flag, the frame's gradientAngular .w).
 */
export interface ClothFloorReport {
  readonly converged: boolean;
  /** sum_v |g_v|^2 - gFloor_v^2 (converged needs it at most 0). */
  readonly excess: number;
  /** |g| and the floor's norm sqrt(sum gFloor_v^2). */
  readonly gradientNorm: number;
  readonly floorNorm: number;
  /** Vertices whose own gradient is past their floor (the old, stricter count). */
  readonly over: number;
  /** Dynamic bodies past both their tolerance and their floor. */
  readonly unsettledBodies: number;
}

/**
 * `gradient`: the solver's gradient record, 4 floats a vertex (g.xyz, |g|^2 / gFloor^2; a zero floor reads 0 and
 * counts its |g|^2 whole). `unsettledBodies`: the dynamic frames' floor report flags.
 */
export function clothFloorReport(gradient: Float32Array, vertices: number, unsettledBodies: readonly boolean[] = []): ClothFloorReport {
  if (gradient.length < 4 * vertices) throw new Error(`clothFloorReport: the gradient record holds ${gradient.length / 4} vertices, not ${vertices}`);
  let g2 = 0, f2 = 0, over = 0;
  for (let v = 0; v < vertices; v++) {
    const a = gradient[4 * v]!, b = gradient[4 * v + 1]!, c = gradient[4 * v + 2]!, w = gradient[4 * v + 3]!;
    if (!(w >= 0)) throw new Error(`clothFloorReport: vertex ${v}'s floor ratio is ${w}`);
    const s = a * a + b * b + c * c;
    g2 += s; if (w > 0) f2 += s / w; if (w > 1) over++;
  }
  const bodies = unsettledBodies.filter(Boolean).length;
  return { converged: g2 - f2 <= 0 && bodies === 0, excess: g2 - f2, gradientNorm: Math.sqrt(g2), floorNorm: Math.sqrt(f2), over, unsettledBodies: bodies };
}
