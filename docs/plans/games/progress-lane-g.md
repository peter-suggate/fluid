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
- GPU probe (`~/code/me/fluid-scratch/games/brick-wet.mts`, brick engine, 2x2x2 m tank half full, h = 12.5 cm, one
  Box3D crate, 60 ticks):
  - The crate floats at y = 0.987 m, submerged 0.57.
  - Momentum residual: 2.7e-5 N s (m v - impulse sum - m g t, against 729 N s of fluid impulse).
  - Probes: whole tank 3.937 m^3 (4 m^3 less the crate's displacement), lower half 2.000 m^3, air 0.
  - Step 8.9 ms p50 (contended GPU).
  - No Metal aborts (guard).
- Shared additions since the kit API above: `BodyRecipe.bearing {axis, friction_N_m}` (a Box3D revolute joint to a
  static anchor, with the motor as Coulomb friction) and `BodyRecipe.finish` (a workshop material, e.g. teak).
