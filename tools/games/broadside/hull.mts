/**
 * Lane B: the galleon's hydrostatics on the CPU (no GPU). Modes (MODE=...):
 *   check   (default) the shipped spec: mass, offset, intact waterline and freeboard.
 *   laden   the ballast factor that makes the ship weigh TARGET kg (default 1500), and its waterlines intact and flooded.
 *   volumes envelope and solid volume below a ladder of body heights, at SHELL_M m (default the shipped shell).
 * Run: env -u WEBGPU_NODE_MODULE node --import tsx tools/games/broadside/hull.mts
 */
import { GALLEON } from "../../../lib/games/broadside/ship";
import { floatWaterline, galleonGeometry, solidVolumeBelow } from "./galleon";

const mode = process.env.MODE ?? "check", rho = GALLEON.density_kg_m3;
if (mode === "check") {
  const g = galleonGeometry(), m = g.massProperties(rho), w = floatWaterline(g, m.mass_kg);
  console.log(JSON.stringify({ mass_kg: m.mass_kg, com_m: m.centerOfMass_m, offset_m: g.offset_m, waterline_m: w, deck_m: GALLEON.deck_y_m, freeboard_m: GALLEON.deck_y_m - w, asset_waterline_m: w + g.offset_m.y }));
} else if (mode === "laden") {
  const target = Number(process.env.TARGET ?? 1500), below_m = GALLEON.spec.ballast?.below_m ?? -2.5;
  const at = (factor: number) => galleonGeometry({ ballast: { below_m, factor } });
  // Unit-density masses at factors 1 and 2 are V_above + V_bilge and V_above + 2 V_bilge.
  const m1 = at(1).massProperties(1).mass_kg, m2 = at(2).massProperties(1).mass_kg, Vb = m2 - m1, Va = m1 - Vb;
  const F = (target / rho - Va) / Vb;
  console.log(`V_above ${Va.toFixed(4)} V_bilge ${Vb.toFixed(4)} factor ${F.toFixed(4)} bilge density ${(F * rho).toFixed(0)} stores over oak ${((F - 1) * rho * Vb).toFixed(1)} kg`);
  const g = at(Number(F.toFixed(2))), m = g.massProperties(rho), w = floatWaterline(g, m.mass_kg);
  let lo = 0, hi = 1.5; for (let i = 0; i < 30; i++) { const mid = (lo + hi) / 2; if (1000 * solidVolumeBelow(g, mid) < m.mass_kg) lo = mid; else hi = mid; }
  console.log(`factor ${F.toFixed(2)}: mass ${m.mass_kg.toFixed(1)} com ${JSON.stringify(m.centerOfMass_m)} intact waterline ${w.toFixed(4)} freeboard ${(GALLEON.deck_y_m - w).toFixed(3)}; flooded sea at ${lo.toFixed(3)}, deck ${(GALLEON.deck_y_m - lo).toFixed(3)} over it`);
  console.log(`inertia ${JSON.stringify(m.inertiaBody_kg_m2)}`);
} else if (mode === "volumes") {
  const shell = Number(process.env.SHELL_M ?? GALLEON.spec.shell_m ?? 0.15), g = galleonGeometry({ shell_m: shell }), m = g.massProperties(rho);
  console.log(`shell ${shell} cell ${g.cell_m.toFixed(4)} mass ${m.mass_kg.toFixed(0)} solid ${m.volume_m3.toFixed(3)} com ${JSON.stringify(m.centerOfMass_m)}`);
  for (const y of [-0.2, 0, GALLEON.waterline_m, 0.1, 0.2, 0.3, 0.38, 0.5, 0.6, 1, 4])
    console.log(`  y ${y.toFixed(3)} envelope ${g.envelopeVolumeBelow(y).toFixed(3)} solid ${solidVolumeBelow(g, y, shell).toFixed(3)}`);
} else throw new Error(`hull.mts: unknown MODE ${mode} (check | laden | volumes)`);
