# Lane G progress: game kit, Canal Digger, Dam Keeper

## Game kit API (G1)

A game is one `GameBundle` under `lib/games/<game>/`. You add one line to `lib/games/registry.ts`. Its plugins join the
interaction catalog through `lib/interaction/installed.ts`, and its scenes go on the "Games" shelf through
`lib/core/scenes.ts`. Nothing else in the app names a game.

```ts
// lib/games/example/index.ts: a coin you bump into scores 10 once
import type { GameBundle } from '../kit';
import { gameSchema, gameEditor } from '../kit';
const schema = gameSchema({ points: 10 });
const coinBehavior = { id: 'example.coin', schema, editor: gameEditor('Coin', 'Example', 0, schema), requiresHost: ['box3d'],
  phases: [{ phase: 'after-physics' as const }], outputs: [{ id: 'score', representation: 'game.score', lifetime: 'frame' as const }] };
const coinKind = { id: 'example.coin', schema, editor: gameEditor('Coin', 'Example', 0, schema), placement: { alignment: 'upright' as const, overlap: 'allow' as const },
  preview: () => ({ shape: 'sphere' as const, radius_m: 0.1 }), compose: (config: any) => [{ id: 'coin', type: 'example.coin', version: 1, config }] };
const coinRuntime = { type: 'example.coin', body: () => ({ shape: { shape: 'sphere' as const, radius_m: 0.1 }, motion: 'static' as const, sensor: true, density: 1000, friction: 0 }),
  create: () => { let taken = false; return { tick: (_p: any, ctx: any) => { if (!taken && ctx.sensors?.some((s: any) => s.sensorEntityId === ctx.entity.id && s.entered)) { taken = true; ctx.emit('score', ctx.behavior.config.points); } }, dispose() {} }; } };
export const exampleBundle: GameBundle = { id: 'example', label: 'Example', entities: [coinKind], behaviors: [coinBehavior], runtimes: [coinRuntime], scenes: [] };
```

### Pieces

- **Bundle** (`lib/games/kit/bundle.ts`): `{ id, label, entities, behaviors, runtimes, scenes }`. Scene definitions are
  ordinary `SceneDefinition`s, with `shelf: GAMES_SHELF` (`"Games"`). Registry checks duplicate ids.
- **Authoring** (`lib/games/kit/document.ts`): `gameEntity(kind, id, position, config)` builds a record from your own plugin,
  so you never import `installed.ts`, which would be an import cycle. `gameDocument(entities, ports)` connects every
  `score` / `objective` / `outcome` output to the one round, and the round's `phase` to every behavior with a `phase` input.
- **Schemas** (`lib/games/kit/schema.ts`): `gameSchema(defaults, rules)` takes typed number, string and boolean settings
  and refuses unknown keys. `gameEditor(...)` builds the matching controls.
- **Round** (`game.round`, `lib/games/kit/round.ts`): config `{ title, intro, controls: "Keys: label | ...", durationS, target,
  win: score|objectives|survive, next: sceneId, won, lost }`. Inputs: `score` (a number added), `objective`
  (`{ id, label, value, target, unit?, done? }`), `outcome` (`{ result: won|lost, message }`). Outputs: `phase`
  (play/won/lost, emitted on change) and `hud` (`game.hud`). Restart and Next are game-scoped actions, which the HUD
  shows as buttons. They call the `scene` capability: `revert` reopens the authored scene through the app's revert, and
  `open` loads the next level.
- **Water sensor** (`game.volume-sensor`, `lib/games/kit/volume-sensor.ts`): an axis-aligned box with role
  `goal` (objective plus `score` the first time it is full), `penalty` (`-points` for each `target_m3` that reaches it)
  or `flood` (`outcome` lost). It emits `volume` (m^3).
- **HUD** (`lib/features/interactive/game-hud.tsx`): draws any `game.hud` publication. Before the run it shows a card
  (title, intro, controls legend, Play), which takes control of the first controllable entity. During the run it is a
  bar (score, timer, objective meters). At the end it is a result card (Again, Next).

### Host contract additions (shared files; all optional and backward compatible)

- `PhysicsCommand { kind: 'host', capability, command, payload }`. The behavior must list the capability in
  `requiresHost`. The host validates the payload (`lib/interaction/runtime/capabilities.ts`) and refuses unknown
  capabilities, commands and payloads explicitly. Host commands may be enqueued in any phase. A `fluid-volume` probe
  must be asked for before physics.
- Host capabilities offered by `SceneInteractionHost.hostCapabilities()`: `box3d`, plus `fluid-volume` while the fluid
  runs, plus whatever the owner binds in `InteractionHostOptions.capabilities`. The app (`controller.ts` through
  `lib/core/simulation/interaction-capabilities.ts`) binds three:
  - `solid-edit`: `sphere {operation: clear|fill, center_m, radius_m, materialId?}` and
    `box {operation, min_m, max_m, materialId?}`. Each is one local stroke through `sessionToolHost` +
    `publishSolidPatches` (a cut sets `affectsScenery`). Strokes are merged while one is in flight.
  - `fluid-source`: `inflow {enabled, center_m?}` is a live runtime control. The scene must author its inflow
    `enabled: true`, because the brick engine sizes its nozzle at build. `add {center_m, radius_m}` is a live ball.
  - `scene`: `revert`, `open {sceneId}`.
- `fluid-volume`: `probe {id, min_m, max_m}`. The volume (m^3) arrives in `ctx.observations['fluid-volume'][id]` in that
  tick's after-physics. The brick engine sums the presented cell fill over the box (`brick-volume-probe.ts`). The
  uniform engine refuses explicitly.
- `ctx.publish(port, value)` stores the latest value on a declared output, shown in `InteractionView.publications`.
- `ctx.pointer`: the pointer ray and the nearest visible surface under it (`visibleToolSurface`, the editor's own query),
  sent by the UI each frame while the scene runs. In play, an unbound left or middle drag orbits. A game that binds the
  left or right button keeps middle-drag orbit.
- `ActionDefinition.scope: 'game'`: drivable with nothing controlled (the router binds it, the host admits it).
- `InteractionFluidDriver.step` may return `{ exchanges, volumes }`. A bare array still works.
- Wet interactive scenes run on the brick engine now. `BrickNBFlipSolver.advanceExternalRigidStep` gives the uniform
  engine's exchange, Box3D owns the bodies, and the brick integrator does not run. The brick-scene gap is gone, and
  `nbEngineChoice` picks brick for the pool party and the interactive pool.

## Status

- **G1 kit landed.** Unit tests: `lib/games/kit/verification/kit.test.ts` (9 tests: capability refusal, probe and
  volume round trip, round win, lose and restart, pointer validation, payload validation, stroke patches, stroke
  merging, catalog, bearing). Full `npm run test:unit`: 2722 tests, 0 failed. `check:types` was clean for the
  G1 files. At commit time it reports one error in lane N's in-progress `lib/cloth/system.ts`.
- GPU probe, UNVERIFIED: run on a GPU the orchestrator later found faulting machine-wide (Metal 00000206 since about
  13:00 on 2026-12-05; rerun after the reboot). (`~/code/me/fluid-scratch/games/brick-wet.mts`, brick engine, 2x2x2 m tank half full, h = 12.5 cm, one
  Box3D crate, 60 ticks):
  - The crate floats at y = 0.987 m, submerged 0.57.
  - Momentum residual: 2.7e-5 N s (m v - impulse sum - m g t, against 729 N s of fluid impulse).
  - Probes: whole tank 3.937 m^3 (4 m^3 less the crate's displacement), lower half 2.000 m^3, air 0.
  - Step 8.9 ms p50 (contended GPU).
  - No Metal aborts (guard).
- Shared additions since the kit API above: `BodyRecipe.bearing {axis, friction_N_m}` (a Box3D revolute joint to a
  static anchor, with the motor as Coulomb friction) and `BodyRecipe.finish` (a workshop material, e.g. teak).

## G2 Canal Digger (2026-12-05): implemented, GPU gates unverified

The Mac's GPU was faulting machine-wide (Metal 00000206) from about 13:00 on 2026-12-05. My GPU runs that afternoon
had guard-clean PIDs except where noted, but they ran on that GPU, so every number below is **unverified** and must be
rerun after the reboot.

Package `lib/games/canal-digger/`:
- `digger.ts`: `canal.digger` (controllable, no body). Left drag digs a sphere at the pointer's nearest visible surface
  and right drag builds a stone sphere, both through `solid-edit`. Strokes stay in the dig area, digs stay above
  bedrock, and walls never grow into a body (digs may run beside one).
- `wheel.ts`: `canal.water-wheel`. A teak body with crossed paddle slabs on a `bearing`. The objective is seconds
  spun above `minSpeed`.
- `boat.ts`: `canal.boat`. A teak box; the level-3 dock is a kit `game.goal-zone` with visitor `boat`.
- `scene.ts` and `index.ts`: three levels from `canal-digger.generated.json`:
  - terrain ops become `solidVoxels` patches;
  - Blender parts become scenery nodes, after the studio stage's shell and floor;
  - markers become entities;
  - the spring is the scene inflow, authored enabled and switched by `game.fluid-gate`;
  - the scene sets the garden environment and a warm `lighting` block;
  - `CANAL_POOLS` gives the pools per level.
- Kit additions: `game.goal-zone` and `game.fluid-gate`, with `gateState` for waves whose pauses shrink.
- Blender: `tools/blender/canal_digger.py` writes the JSON, `assets/canal-digger/canal-digger.blend`,
  `public/assets/canal-digger/farm-props.glb` (level-2 props, not in the asset catalog) and `preview.png`.
  Cycles must use the CPU device until the GPU is fixed.
- Tests: `lib/games/canal-digger/verification/canal.test.ts` (6 tests):
  - levels validate on the brick engine and plan;
  - terrain cells;
  - stroke clipping;
  - gate waves;
  - possessed digger to strokes;
  - renderer live edit with bodies.

Fixes found while playing:
- `brick-volume-probe.ts`: one workgroup per box ran a whole-tank box (90k cells) as one long workgroup, 61 ms a
  step. Each box is now split into chunks of 512 cells, at most 256 workgroups, with the partials added on readback.
  It measured 1.0 ms (unverified GPU).
- `webgpu-renderer.ts` `acceptLiveSolidEdit` / `validateLiveSolidEdit`: they now run on `interactionScene(document)`,
  as `draw` does. Before, a game stroke in any scene with bodies (the wheel) was refused with "takes a voxel stroke
  live only when nothing else in the scene changes", because the raw document lacks the bodies in its rigid roster.
  A regression test covers it.
- The default brick pool rule gives a source-fed scene 1024 particles. A spring running a whole round overflows that
  (FAIL.PARTICLES at about 3 s), so the canal scenes author `brickPools`. The current values (particles 65536,
  f 468, c 36, k 468) are provisional, not yet trimmed from a measured peak.

GPU play results (unverified; harness `~/code/me/fluid-scratch/games/solver-play.mts` plus `plans.mts`, solver only,
scripted player):
- **L1**: 26 strokes, all accepted. Bed full (31 of 30 L) and the round won at t ≈ 18 s. Step 7.4 ms p50 / 7.9 p90.
  Peaks: F 176, C 14, particles 2791 (the gate shut at the win). Live edit CPU cost up to 21.6 ms per stroke. That
  is a frame hitch: check it in the app.
- **L2**, wheel in its old place (y 0.82): the beds filled and scored, and the stream penalty worked (score 200, then
  130). The wheel never turned, because the water fell beside it. After about 58 s the run hit FAIL.PARTICLES
  code 3 (a seeded particle's travel exceeded the lattice, i.e. a velocity blow-up), with 23 Metal aborts at the
  same moment. Cause unknown: the faulting GPU is the likely suspect, but a real blow-up is possible. Re-test.
  Fixed since: the wheel is now a breastshot wheel in a pit at (-0.55, 0.60, 0), not rerun.
- **L3**: not run.
- The renderer harness `~/code/me/fluid-scratch/games/game-play.mts` (production renderer, interaction host and
  captures) has not completed yet. Its first run aborted: about 80 s waiting for "active", then FAIL.PARTICLES
  before the pools were authored.

## Resume list (after the reboot)

1. Check the GPU is clean (paddleboats control, canary). Then rerun the `brick-wet.mts` probe. If it is clean,
   restate the G1 numbers.
2. `SCENE=canal-digger-2 PLAN=canal2 TICKS=7800 tools/gpu/fluid-gpu-run.sh check node --import tsx
   ~/code/me/fluid-scratch/games/solver-play.mts`.
   - The wheel must spin (`w.z` ≠ 0, objective 4 s).
   - Watch for the FAIL.PARTICLES blow-up. If it recurs on a clean GPU, attribute it with small probe scenes.
3. Run L3 the same way with `PLAN=canal3`. Does the boat leave the pond, travel the canal and reach the dock? If it
   grounds or jams, widen or deepen the plan or the level (`digRadius` 0.15, notch at y 0.84).
4. Pools: run `PLAN=none` for each level for the full round (the worst-case spread). Set `CANAL_POOLS` to the
   peak plus a quarter (F, C, K, particles). Peak K is header word 195.
5. Renderer harness `game-play.mts` in timing mode for each level:
   - whole-frame time (step + draw);
   - 2–3 PNGs into `~/code/me/fluid-scratch/games/canal-digger/`;
   - debug the 80 s wait for "active" (the effective status stayed `pending`).
6. Live-edit hitch: up to 21.6 ms CPU per stroke (mask update over all patches). Profile it in the app.
7. G3 Dam Keeper (`lib/games/dam-keeper/`, `tools/blender/dam_keeper.py`): see its section below.
