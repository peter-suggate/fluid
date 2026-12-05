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
7. G3 Dam Keeper: see "G3 Dam Keeper" below for its GPU resume steps.
8. `assets/canal-digger/canal-digger.blend1` (a Blender backup) went into c5d0a5c1 by mistake. Removing it is a
   deletion: ask the user first. Both scripts now set `save_version = 0`, so no new backups are written.

## G3 Dam Keeper (2026-12-05): implemented and unit-tested, GPU unverified

Package `lib/games/dam-keeper/`, one scene, `dam-keeper`:
- `keeper.ts`: `dam.keeper` is Bub (the robot's capsule with `appearance: "bub"`, driven by the character motor's
  `character-move` with `turn_rad_s`). There is no jump, run or somersault, so the game needs four keys:
  - W/S walk and A/D turn;
  - left click patches: a stone sphere (r 0.13) filled at the pointer's nearest visible surface, within reach
    (0.9 m). It must miss Bub's own capsule exactly and other bodies' bounds conservatively. The patch also goes on
    the `patch` output.
  - right click throws the nearest sandbag within 0.6 m on a ballistic arc to the pointer's surface (an impulse:
    mass x the velocity change).
- `leaks.ts`: `dam.leaks`. Leaks open on a seeded (mulberry32) schedule that quickens:
  - first at 6 s, then every 14 s x 0.85, down to 5 s, with at most 4 open at once;
  - each leak is a two-cell square tunnel through the dam, cut with `solid-edit` `box` clear, at a lattice spot in
    the authored band, clear of the buttresses.
  - Sealing: a patch seals a leak when the sphere encloses the whole cross-section at some x along it. A sandbag
    seals it when the four corners of the mouth square, 1.5 cm out from either face, lie inside the bag's oriented
    box and the bag is at rest. Box3D's `bounds_m` are loose (bounding sphere), so they are not used for this.
  - Each seal scores 25. The objective shows "Leaks sealed n/m".
- `sandbag.ts`: `dam.sandbag`, a 0.14 x 0.08 x 0.11 box at 1600 kg/m^3 with the saffron finish.
- `scene.ts`:
  - the reservoir water is an `initialLiquidVolumes` box (y 0.15 to 0.80, behind the dam);
  - the river is the scene inflow from a culvert, run by `game.fluid-gate` in waves (on 10 s, pause 12 s x 0.8,
    down to 4 s);
  - the village is a `game.volume-sensor` with role `flood` and a 10 L target, so it loses the round;
  - the round is `win: survive`, 120 s;
  - a connection carries Bub's `patch` to the leaks.
  - It reuses Canal Digger's `canalTerrainPatches` and `canalSceneryNode`.
- Blender: `tools/blender/dam_keeper.py` writes the JSON, `assets/dam-keeper/dam-keeper.blend`,
  `public/assets/dam-keeper/valley-props.glb` (asset catalog entry `dam-keeper`) and `preview.png` (Cycles on the
  CPU, 16 samples, 6 s).
  - Contents: the stone dam with coping stones and buttresses, the reservoir, the meadow with its duck pond and
    reeds, five cottages, a well and a flag, Bub's shed with the sandbag pile, pines on the hills, and the
    gatehouse and sluice.
- Tests: `lib/games/dam-keeper/verification/dam.test.ts` (7 tests):
  - the scene validates on the brick engine, uses only known capabilities and at most 4 keys, and Bub is drawn;
  - leak spots;
  - patch sealing geometry;
  - sandbag coverage, which is orientation-aware;
  - the throw lands on its target;
  - patch reach and clearance;
  - a host run with a dry fake fluid: the river waves, the first leak's cut and Bub's patch scoring 25.
- **Unverified (GPU)**:
  - leak flow rates and flood timing, so the difficulty is untuned;
  - pools: no `brickPools` are authored, so the default rule (3x the boot particles) applies;
  - whether a patch filled into flowing water seals cleanly in the solver;
  - whether a sandbag over an upstream mouth holds;
  - frame time;
  - captures.

### Dam Keeper resume list (GPU)

1. Run a solver-only harness like `solver-play.mts` with `SCENE=dam-keeper PLAN=none` for 130 s (no keeper action):
   - when does the village flood (loss time), and what are the peak F/C/K/particles?
   - Author `brickPools` from those peaks.
   - If the round is lost in under about 25 s, the leaks are too strong. Tune the scene, not the physics: a higher
     meadow, a bigger duck pond, or a lower water line.
2. Add a dam plan to `plans.mts`:
   - possess `bub`;
   - for each `leak` output event, aim at its downstream mouth `(-0.35, y + 0.05, z + 0.05)` and click patch.
   - Bub must walk there first: steer W/A/D toward the mouth until it is within 0.9 m.
   - The run must win (survive 120 s) with the score ≥ 25 x leaks.
3. Use `game-play.mts` in timing mode for the frame time and 2–3 captures into `~/code/me/fluid-scratch/games/dam-keeper/`.

## Art pass (parked for the scenes agent, 2026-12-05)

Stopped on the coordinator's instruction: another agent now owns the scenes (Blender scripts, assets, terrain look,
lighting, camera framing). No art edits were made, so there are no touched files to hand over. Investigation notes:

- CC0 HDRI downloaded to `~/code/me/fluid-scratch/games/hdri/kloofendal_48d_partly_cloudy_puresky_2k.hdr` (Poly Haven).
  The in-app equivalent is `lighting.environment.skyCapture: "kloofendal"` (see `lib/core/galleons-scene.ts`).
- A `terrain-shell` with `materialModel: "forest-terrain"` reclassifies every voxel of material `terrain` (id 2) that
  is not scenery into moss/soil/rock/wet rock by normal and height at voxel time
  (`lib/svo/features/materials/svo-terrain-material.ts`, `webgpu-sparse-scene-proxies.ts` ~3166). Using material 2
  for the diggable fills would make dug faces read as soil and rock with no new code. `waterline_m` sets the bands:
  soil below waterline + .28 m, wet rock below waterline - .12 m.
- Irregular voxel terrain does not need box ops: the solid patch kind `block` (`lib/core/solid-patch/kinds/block.ts`)
  carries dense cells with subcell distance and per-cell material (up to 256^3 cells), so a sculpted heightfield,
  with strata as per-cell materials, can be one patch in `scene.solidVoxels`.
- Detailed geometry over an editable voxel core follows the galleon pattern: `solidBoundarySurface: "scenery"` plus a
  sampled-volume field-program node. Edits must then be `affectsScenery` clears, and the renderer's scenery-sculpt
  path needs `solidWorldLattice` (`validateSculptCuts`). The dam face and the dig area would need that path, so that
  path must be verified on the GPU before a scene uses it.

## Look seam (2026-12-05)

- `lib/games/canal-digger/look.ts` (`applyCanalLook(scene, level)`, `canalPresentation`, `canalSceneryNode`) and
  `lib/games/dam-keeper/look.ts` (`applyDamLook(scene)`, `damPresentation`) hold every visual node, the lighting, the
  surface style, the water optics, and the definitions' presentation fields. `scene.ts` keeps the gameplay: terrain
  ops, markers, entities, pools and inflow.
- The move is behaviour-identical: sorted JSON dumps of all four documents and all four definitions (without `build`)
  match byte for byte before and after (`~/code/me/fluid-scratch/games/look-dump.mts`).
- **Ownership: `look.ts` in both games and `tools/blender/*_scenery.py` belong to the scenes agent from now on.**

## Live-edit hitch, CPU part (2026-12-05, CPU only)

`~/code/me/fluid-scratch/games/hitch/stroke-app.mts` follows the app's path for each stroke: `sceneWithSolidStroke`,
`interactionScene`, `solidWorldForFluidLattice`, the brick preflight (mask clone + update) and the fold (mask update).
Results over 120 strokes per level, warm:
- Per stroke, p50 3.0–3.2 ms and p90 4.0–4.6 ms.
- Compose is about 1.8 ms of that p50.
- Max 10–44 ms, from one-off GC/JIT outliers in compose.

The 21.6 ms in the GPU harness came from that harness rebuilding each document with
`{...scene, solidVoxels: concat}`. That drops the incremental world, so every stroke replayed every patch:
3–15 ms compose (`stroke-cpu.mts`). In the app, `sceneWithSolidStroke` keeps the incremental world, so the harness
figure does not apply there. Still open:
- the renderer's SVO side;
- the Box3D solid fold (`compileSolidChunks`);
- the spikes, which need an in-app profile after the reboot.

## Do digs, leak clears and patches cut sampled-volume scenery together with the collision voxels? (high priority)

Answer from reading the code. It is **expected to work, but no CPU regression has been written yet**:
- `solidEditPatches` (`lib/core/simulation/interaction-capabilities.ts`) marks every game clear
  `affectsScenery: true`. The game edit goes through `publishSolid`, then `sceneWithSolidStroke`. That is the same
  path the galleon cannon uses (`tests/galleon-broadside.test.ts`), and its CPU regression covers the pick, the
  collision opening, save/load and undo.
- The SVO renderer always passes `sculptCuts: scene.solidVoxels` and `solidWorldLattice`
  (`webgpu-svo-sparse-bricks.ts` ~2558), so the "Scenery sculpt needs its physical lattice" throw does not apply.
  Field-program primitives receive the cuts when `primitiveReceivesSculptCuts` is true (an environment owner).
- Collision:
  - Box3D compiles static collision from `fluidSolidWorldForScene` (`adapters/solid-world/collision.ts`), so the same
    clear opens it.
  - The brick engine refuses `affectsScenery` clears only when `scene.terrain` is set. Our scenes delete it.
- To hide the collision copy, the scene must use the galleon pattern:
  - `scene.solidBoundary` with `patchCount` and `patchesKey` over the collision prefix of `solidVoxels`;
  - `scenery.solidBoundarySurface: "scenery"`.

  `svoRenderResidual` then hides that prefix and draws only later edits. A fill (a patch or a built wall) therefore
  shows as voxels, and a clear shows as the sculpted cavity.
- The planned regression (next step) goes in `lib/games/kit/verification/`:
  - Scene: `hero-boulder-0` at scale 3 as a field-program node, its collision as a `block` patch voxelized from the
    same volume, and the galleon-style boundary.
  - The dig: `solidEditPatches` sphere clear r 0.11 via `sceneWithSolidStroke`.
  - Assertions:
    - the `visibleToolSurface` ray distance grows by more than 0.08 m;
    - the collision cell opens in `fluidSolidWorldForScene`;
    - `svoRenderResidual(...).excluded.size` is unchanged;
    - an uncut ray is unchanged;
    - `scenery` keeps its identity;
    - `parseScene(serializeScene)` gives the same pick;
    - history undo restores the pick;
    - a sphere fill shows a voxel hit.

## After the reboot (lane G, 2026-12-05 evening)

GPU runs from 18:35 on, all through `tools/gpu/fluid-gpu-run.sh`, no rc 76/77/78. Runs use a snapshot of HEAD plus my
files (`~/code/me/fluid-scratch/games/g-head/`, `R=` that path). Main's uncommitted lane B `sampled-volume` shape
edits (`scene-shape.ts`, `rigid-body.ts`, `model.ts`, `sampled-body.ts`) fail the "GPU resident rigid-body solver"
shader with "unresolved value 'undefinedu'", so no scene with a rigid body runs from the main checkout until they land.

- **Item 1, brick control, clean.** `brick-wet.mts`: rc 0. The crate floats at y = 0.988, submerged 0.549. Momentum
  residual 2.2e-5 N s. Probes 3.937 / 2.000 / 0 m^3. Step 5.0 ms p50. No errors. The G1 numbers stand.
- **L2 on the clean GPU: no blow-up.** No FAIL.PARTICLES over the full 130 s round, so the earlier blow-up was the
  faulting GPU. Both beds fill (bed-b by about 21 s, bed-a by about 25 s). Solver step 10.3 ms p50 / 10.7 p90 (solver
  only, not the whole frame). One edit applies in up to about 26 ms. Peaks F 264, C 14, particles 19161, K 133
  against the authored caps f 468 / c 36 / k 468 / particles 65536.
- **Digger fix: a drag works level** (`digger.ts`, tests in `canal.test.ts`). The plan's strokes used to chase their
  own crater: each stroke aimed at the bottom of the last one, so a drag cut a sawtooth trench a whole radius deeper at
  every stroke and drowned the wheel pit. Now a dig never goes below its first stroke's centre and a wall never rises
  above it, for the length of one drag. Drag again to dig deeper. The scratch plans (`plans.mts`) drag in lines.
- **The L2 wheel does not spin yet.** What I found, in order:
  1. With the level digs, the pit still fills to the authored tailrace sill (y 0.45) and the wheel stands in water.
     Cutting the tailrace floor to 0.35 and digging the tail twice drains the pit.
  2. The steady spring flow (3.9 L/s) reaches the wheel as a 1–1.5 cm sheet, thinner than one 5 cm cell. The
     pressure coupling only acts on wet cells, so that sheet pushes nothing: the per-body exchange is 0 (force and
     torque) for whole rounds. The first surge from the spring pond, around t = 7–10 s, is thick enough: it spun the
     wheel to 1.15 rad/s (1 s of the 4 s objective), then the wheel ran down.
  3. A control probe (`wheel/probe-wheel.mts`, a 10 cm, 2 m/s jet, 15.7 L/s) spins the wheel to 7.5 rad/s, also when
     the jet starts 3 s late (the wheel asleep). The coupling works. Box3D sleep is not the cause (also checked with
     sleep off).
  4. A spout (a 10 cm sandstone ledge at the lip) throws the sheet clear of the paddles: still 0.
  Under test: the axle 1.5 cm nearer the breast wall (x -0.565), so the paddle tips cover the cell column the water
  falls down and the wall and paddles hold it as buckets. Next if that fails: concentrate the flow (a narrow notch,
  or a larger spring for L2). Either one changes the gameplay geometry the scenes agent dresses (handoff §5: wheel
  axle, pit, tailrace). I will note it under "For the scenes agent" when it lands.
- **Sculpt-cut regression written** (`lib/games/kit/verification/sculpt-cut.test.ts`, CPU, passes). On
  `canal-digger-1` with its mesh assets registered: a game dig (solidEditPatches, then sceneWithSolidStroke) on the
  voxel terrace and on a sampled-volume rockery opens both drawn surfaces (the pick goes more than 8 cm deeper) and
  the collision cell. It keeps `scenery` by identity and leaves an untouched prop's pick unchanged. Save/load gives the
  same picks, and undo restores them. A fill shows as a pickable surface and closes the collision.
- **Shared defect found (not fixed, not my files):** `visibleToolSurface` misses the voxel surface when the ray lies
  exactly in a cell-face plane. Vertical rays at z = 0.05, 0.1, 0.3 or -0.1 on `canal-digger-1` hit nothing, while
  z ± 1e-7 hit the terrace at 0.9. An axis-aligned pointer ray at a round coordinate can miss a visible surface
  (AGENTS.md hit-testing contract). Owner: the voxel editor (`lib/core/voxel-editor/surface.ts`).
- Item 8 (`canal-digger.blend1`) is the coordinator's, with the user's OK: not touched.

### Scenes agent requests (answered 2026-12-05 evening)

- **Done: Canal Digger and Dam Keeper publish their authored terrain as a voxel-collision boundary prefix** (the
  galleons' and Duck Net's rule, `scene.ts` of each). The terrain patches lead `solidVoxels` and the shell follows;
  `solidBoundary` has `collision: "voxels"` and no bricks. look.ts already switches on it: it draws the collision
  skins and sets `solidBoundarySurface: "scenery"`. The physics sees the same voxels as before. `sculpt-cut.test.ts`
  now covers both scenes: a canal dig on the Blender-finished terrace and a rockery, and a Dam Keeper leak-sized box
  clear through the masonry, each opening the drawn surface and the collision together, with save/load, undo
  (canal), the untouched surfaces unchanged and a fill or patch closing it again.
- **Blocked: the `garden-waterwheel`, `garden-boat` and `keeper-hessian-sandbag` meshes on their moving bodies.** A
  body draws a mesh through lane B's `sampled-volume` body shape. That work is uncommitted in main and currently
  breaks the GPU rigid-body solver's shader, and the three metadata files are untracked. I will wire them once
  lane B lands the shape and the assets are committed. The wheel recipe keeps its two crossed collider slabs for
  physics either way.

## Resume list after the reboot (lane G, consolidated 2026-12-05)

1. Write the game sculpt-cut CPU regression described above. If it fails, fix the shared path, not the game.
2. GPU, after a clean canary: work through the G2 "Resume list" items 1–5, then the "Dam Keeper resume list (GPU)".
   - Fix the harness first: `solver-play.mts` must apply strokes with `sceneWithSolidStroke`, not
     `{...scene, solidVoxels}`, or it measures a full replay.
3. Live-edit hitch in the app: profile the renderer SVO publish and the Box3D `compileSolidChunks` per stroke, and the
   compose GC spikes.
4. Pools: author `brickPools` for canal L1–L3 and Dam Keeper from measured peaks.
5. `canal-digger.blend1`: the coordinator is deleting it with the user's OK. Do not touch it.

## Uncommitted at reboot

None of lane G's files: the look seam, this progress file and the notes above are in the commit made at wrap-up.
Scratch (all in `~/code/me/fluid-scratch/games/`, none in /private/tmp):
- `hitch/stroke-cpu.mts`, `hitch/stroke-app.mts`;
- `look-dump.mts`, `look-before.json`, `look-after.json`;
- `canal-scene.pre-look.ts`, `dam-scene.pre-look.ts`;
- `hdri/kloofendal_48d_partly_cloudy_puresky_2k.hdr`;
- `unit-look.log`.
