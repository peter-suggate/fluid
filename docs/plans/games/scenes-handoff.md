# Scenes handoff: the four physics games (2026-12-05)

You are a Codex agent, and you own how the four games look: the sets, terrain look, props, vegetation, sky, lighting, water look and camera framing. Claude agents (lanes G, B and N) own everything else: game rules, entities, the engine, physics and integration. You and they share one checkout and talk only through progress files: you write `docs/plans/games/progress-scenes.md`, and they write `docs/plans/games/progress-lane-{g,b,n}.md`. Read this document, then `docs/plans/games/PLAN.md`, then AGENTS.md.

The user's words: "make them beautiful, using blender", and then "**set the bar incredibly high for the produced scenes**". Treat that second sentence as the spec.

## 1. The bar

The existing galleons still (`public/assets/galleons/preview.png`) is the **floor**, not the target. The target is a frame that, at a glance, reads as a screenshot from a polished, shipped game made by a strong art team. That means designed composition, physically plausible light, and materials with history. The current game previews (`public/assets/{canal-digger,dam-keeper,duck-net}/preview.png`) show what is **not** acceptable: primitive cones and lollipop trees, cube rocks, flat single-colour slabs, rectangular diorama sides, a grey void, and black artefacts. Do not iterate on them. Replace them.

A scene is accepted only on **in-app captures** from the game's own camera, never on Blender renders. Blender is where you author. The engine is the truth.

**Automatic rejection** if any of these appears in a capture:

- Any untreated primitive: cone trees, sphere bushes, box rocks, cylinder posts with no bevel or wear.
- A large surface that is one flat colour. Every surface needs variation in colour, roughness and normals at two or more scales.
- Rectangular slab edges, the boundary of the fluid domain, a container wall, or a grey/void/studio background anywhere in frame.
- Floating, interpenetrating or z-fighting geometry; a black or missing-material region; aliasing shimmer on thin features.
- Water visibly passing through a visible solid, or resting on air. The visible surface must match the collision surface: see §4.
- Lighting in the app that doesn't match the authored look: wrong sun direction, flat ambient light, crushed shadows.
- Gameplay that is harder to read. Within two seconds a new player must see the spring and beds, the leak and the village, the basket and the falls, and both ships. Beauty serves play.

**What "incredibly high" means in practice:**

- **Style (user decision, 2026-12-06): stylised, not photographic.** The approved Duck Net concept (`assets/duck-net/style-reference.png`) sets the look for all four games. Use rounded, worn silhouettes, foliage grouped into a few masses, quiet material variation, and saturated accents only on the objectives. The items below still apply, read through that style. A photographic sky remains the light source, not the look.
- **Hero props** are modelled with bevels on every edge and varied silhouettes. They show wear: chipped stone edges, weathered wood grain, rust streaks, moss in the crevices that face away from the sun, and darkening where the wood or stone is wet near the water.
- **Materials** layer a base with grime, edge wear and organic growth. They are procedural, with deterministic seeds, and baked into the atlas the engine samples, at a consistent texel density.
- **Terrain** is sculpted and eroded, with strata where soil is cut, roots, pebbles and a believable transition from waterline to bank.
- **Vegetation** is dense and varied: several species, scales and colour states, wildflowers, grass tufts, reeds, ferns. It is scattered with intent: denser in shade and near water, worn away along paths.
- **Composition:** each level has a designed hero frame from the play camera, with foreground, middle ground and background, leading lines toward the objective, and depth through atmospheric perspective.
- **Light:** a photographic CC0 sky (the repo already uses Poly Haven's Kloofendal for the galleons), with a sun angle chosen to model form. Warm late-afternoon light is the default unless a scene argues otherwise.
- **Water look:** set optics per scene, such as a clear brook, a silty irrigation channel or a green-blue cove. Use caustics on beds where the engine provides them.
- **Beyond the domain:** the world continues past the play area through backdrop scenery, distant hills, a treeline and sky, so the frame never ends at a box.

## 2. Scale (non-negotiable)

The water physics is true-scale. A 4 m domain behaves like 4 m of real water, including its splashes, ripples and flow speeds. Every scene must therefore read at its **true physical size**, or the water will look wrong.

My recommended concept, which you may improve on but whose scale you must keep, is **"the garden world"**: real-scale outdoor settings in which the small things are literally small. They are toys, models and garden features.

| Game | Domain (cell size) | Reads as |
| --- | --- | --- |
| Canal Digger | 4 x 1.4 x 2 m (5 cm) | A terraced kitchen garden or allotment. A child-scale stone spring basin, a wooden toy water wheel (r 0.22 m), cabbage and pumpkin beds, a toy boat (32 cm) for level 3. |
| Dam Keeper | 4 x 1.4 x 2 m (5 cm) | A model village in a garden, Bekonscot-style. A 1 m stone dam, miniature cottages, and Bub as a 28 cm toy robot. |
| Duck Net | 3.2 x 1.12 x 1.44 m (4 cm) | A real woodland brook, 56 cm wide, with a small weir fall and plunge pool, and real 9 cm rubber ducks. |
| Broadside | 12 x 2.5 x 9 m (12.5 cm) | A boating lake or sheltered cove with large model galleons (hulls 4 x 1.25 x 2 m), pond-yacht style. |

## 3. What you own, and what you must not touch

**You own:**

- `lib/games/<game>/look.ts`: `apply<Game>Look(scene, level?)` sets `scene.scenery`, `lighting`, `surfaceStyle` and water `optics`, and `<game>Presentation` holds the camera, environment, renderProfile, presentationMode and containerShell. The game agents are landing these files now by moving the current code into them unchanged. Check `git log` for "look.ts". If a game doesn't have one yet, ask in your progress file rather than editing `scene.ts`.
- `tools/blender/<game>_scenery.py` (new files), plus any shared helper modules you write in `tools/blender/`. Read the gameplay layout from `lib/games/<game>/<game>.generated.json`, which the game agents' `tools/blender/<game>.py` writes, so that your set is built around the gameplay geometry.
- `assets/<game>/` (editable .blend sources), `public/assets/<game>/` (GLB exports, FVX volumes, previews, textures), and your entries in `lib/core/imported-assets/metadata/`.
- The models for the moving props, delivered as GLB plus baked volume fitted to the body sizes below. The game agents integrate them as body shapes:
  - duck: rubber and stone variants, inside 9 x 7 x 7.5 cm;
  - water wheel: r 0.22 m, width 0.3 m, 0.05 m paddles;
  - toy boat: 0.32 x 0.10 x 0.18 m;
  - sandbag: 0.14 x 0.08 x 0.11 m;
  - net poles: 0.6 m x 3.5 cm;
  - basket: 0.5 x 0.4 x 0.5 m.

**You must not edit:**

- Plugins, entities, rules, markers, terrain operations, collision fills, pools, inflows or `scene.ts`.
- Anything in `lib/core`, `lib/interaction`, `lib/cloth` or `lib/methods`.
- The gameplay sections of `tools/blender/{canal_digger,dam_keeper,duck_net}.py`.
- The galleon's geometry or bake pipeline (`assets/galleons`, `tools/galleons`). The engine agent owns it as a moving, cuttable body. Ask for appearance changes.

**When you need something from the engine or game side:** add it to the top of `docs/plans/games/progress-scenes.md` under "Requests". Examples: new voxel materials, foliage instancing, a far-ocean presentation, wet darkening, a render feature. The other agents read that file at every milestone. Don't work around a missing engine feature with render-only geometry.

## 4. Engine constraints that shape the sets

- **AGENTS.md contract.** Every visible terrain, scenery and voxel surface must be hit-testable and editable through the shared geometry path. Do not add geometry that is only rendered. Use the existing representations:
  - `field-program` nodes with a `sampledVolume` asset, made as GLB → FVX through `tools/blender/bake_mesh_volume.py`; see `lib/core/galleons-scene.ts`;
  - the `terrain-shell`, `tree`, `generator`, `cluster` and primitive nodes in `lib/core/scenery-graph.ts`;
  - voxel solids with voxel materials.

  Study the beach, alpine-lake, forest-waterfall, atlantic-lighthouse and pool-party pipelines in `tools/blender/` (each has a `.md`), and `docs/assets.md`.
- **Bake spacing.** The volume bake loses features smaller than its cell. Bake hero props finely: pool-party uses 3–10 mm, and turf uses 3.125 mm. Check every prop's thin parts (spokes, railings, reeds, rigging) in the app, not in Blender.
- **Visible versus collision.** Gameplay solids are voxel fills on the domain lattice. A sculpted visible surface may sit over them (`solidBoundarySurface: "scenery"`, as the galleons scene does), but it must stay within **half a cell** of the collision surface wherever water, bodies or cloth touch it: 2.5 cm in Canal Digger and Dam Keeper, 2 cm in Duck Net, 6 cm in Broadside. Away from contact, such as distant hills or overhangs above the waterline, you are free.
- **Editable regions.** In these regions the surface the player sees is cut at runtime:
  - the Canal Digger dig area: x −1.95..1.5, z ±0.95, down to y 0.1 (level 3: x −1.95..−0.85, down to y 0.5);
  - the Dam Keeper dam: x −0.6..−0.35, the whole width, up to y 1.0, with leaks in the band y 0.35..0.65;
  - the Broadside hulls.

  **Update (abdededd):** reading the code, game clears already run through the galleon cannon's path (`sceneWithSolidStroke`, `affectsScenery: true`), which cuts sampled-volume scenery and the collision voxels together. The confirming CPU regression is item 1 on lane G's resume list. Use the galleon setup: `solidBoundary` over the collision voxels plus `solidBoundarySurface: "scenery"`. Patches and built walls still show as plain voxels, so their voxel material matters.

  The dam must stay a voxel solid. Until the engine agent confirms that `solid-edit` cuts sampled-volume scenery and collision together (tracked in `docs/plans/games/progress-lane-g.md`), give these regions their look through **voxel materials** (request new ones: turf over loam over clay strata by depth, ashlar masonry, and so on), not through an overlay. Everything around them is free.
- **Duck Net cloth contact** follows only whole-cell box fills on the 4 cm lattice (or analytic SDF bakes). Your banks and boulders can look like anything, but the net meets the fills, so keep the visible surface within 2 cm of them where the net can reach: x −0.95..0.47, z −0.08..0.5, down to y 0.60.
- **Frame budget.** The whole frame, step plus render, must stay at or under 16.7 ms on this M1 Max. Physics steps were measured at about 7–9 ms on a GPU that was later found to be faulting, so treat that as a guide. Your scenery's render cost is yours to measure and report at the capture resolution. Profile by following `.claude/skills/gpu-frame-profile/SKILL.md` (a Claude skill, but it is just instructions: read it and run its steps) or `tools/benchmark-svo-dry-frame-gpu.ts`. Spend the budget on what the camera sees.
- **Import cycle:** keep game scene definitions as plain objects; don't call `defineScene` inside `lib/games`.

## 5. Gameplay geometry you must keep

Coordinates are in metres, scene frame, y up, with the domain centred in x and z and the floor at y 0. The source of truth is the generated JSON and `scene.ts`. If you need a marker moved for composition, ask; don't move it yourself.

**Canal Digger** (`lib/games/canal-digger/`):

- **Terraces (tops):** 0.90 for x −2..−0.8, 0.55 for x −0.8..0.6, 0.25 for x 0.6..1.55. Stream bed 0.05 for x 1.55..2.
- **Stream penalty sensor:** (1.55, 0.05, −1)..(2, 0.45, 1).
- **Level 1:**
  - Spring nozzle (−1.6, 0.73, 0), r 0.05, flowing upward. Spring pit x −1.75..−1.45, z ±0.15, y 0.65..0.9, with a 0.1 m berm.
  - Bed sensor (−0.7, 0.35, −0.25)..(−0.2, 0.6, 0.25).
- **Level 2:**
  - Same spring.
  - Wheel axle (−0.55, 0.60, 0) along z. Wheel pit (−0.8, 0.35, −0.2)..(−0.3, 0.55, 0.2). Tailrace (−0.3, 0.45, −0.15)..(−0.1, 0.55, 0.15).
  - An old ditch at z 0.7..0.9 along every terrace.
  - Beds (0.75, 0.1, −0.7)..(1.2, 0.3, −0.25) and (0.75, 0.1, 0.15)..(1.2, 0.3, 0.55).
- **Level 3:**
  - Spring (−1.6, 0.78, −0.6), pond x −1.85..−1.35, z −0.85..−0.35, 0.2 m deep.
  - Boat at (−1.55, 0.76, −0.45).
  - Dock zone (−1.15, 0.8, 0.35)..(−0.85, 1.0, 0.85), with its notch at (−0.85, 0.84, 0.55)..(−0.8, 0.9, 0.65).
  - Millpond (−0.8, 0.4, 0.2)..(−0.2, 0.55, 0.95).

**Dam Keeper** (`lib/games/dam-keeper/`):

- **Grades:** reservoir bed 0.15, reservoir water 0.8, dam crest 1.0, meadow 0.3, village 0.4, hills 0.65.
- **Reservoir water:** (−2, 0.15, −1)..(−0.6, 0.8, 1). River inlet (−1.9, 0.95, 0), flowing +x and slightly down.
- **Dam:** a voxel solid at (−0.6, 0, −1)..(−0.35, 1.0, 1), with buttresses at z ±0.85 and ±0.45.
- **Leaks:** 0.1 m squares in the band x −0.6..−0.35, y 0.35..0.65, z ±0.75, avoiding the buttress strips.
- **Village flood sensor:** (1.05, 0.4, −0.75)..(1.95, 0.5, 0.75).
- **Bub and sandbags:** Bub starts at (0.05, 0.47, 0.3). Six sandbags at x 0.3, 0.47 and 0.64, y 0.345, z 0.25 and 0.38.
- Keep Bub's walking routes from the start to every part of the dam's downstream face clear and readable.

**Duck Net** (`lib/games/duck-net/`):

- **Creek:** runs along +x between z −0.28 and 0.28. Bed 0.48, water 0.60, grass banks 0.72.
- **Weir lip:** x 0.68..0.72, crest 0.56.
- **Plunge pool:** x 0.72..1.6, full width, floor 0.04, water 0.16.
- **Boulders in the creek** (0.12 m, top 0.66): level 2 at (−0.35, −0.12); level 3 at (−0.55, 0.12) and (0.05, −0.14).
- **Spring jet:** (−1.48, 0.54, 0), flowing +x at 0.9, 1.0 and 1.1 m/s in levels 1–3.
- **Falls sensor:** x 0.76..1.6, y 0.04..0.40.
- **Basket:** centred at (−0.3, 0.72, 0.5) on the +z bank.
- **Net:** home x −0.6, carried at y 0.92, with reach x −0.95..0.47, z −0.08..0.5.
- **Ducks:** spawn at y 0.63 over x −1.3..−0.45.

**Broadside** (`lib/games/broadside/`):

- **Arena:** 12 x 9 m of water, 1.25 m deep, in a 2.5 m tall domain at 12.5 cm cells, with free-slip walls. Your shores must hide all four domain walls.
- **Ships:** Jackdaw at (−2.2, rest, −2.2) and Kestrel at (2.2, rest, 2.2), turned half a turn, sailing across the cove.
  - The box hulls are being replaced by the authored galleon at 0.1 scale, about 4.4 m long and ballasted to float on its authored waterline (`lib/core/sampled-body.ts`, ba1e38b4). Sails, rope and pennant are not in its body. The sails will be cloth.
  - The galleon's long axis is body z, so the engine agent will add a 90° yaw in `index.ts`.
  - Frame the cove for ships about 4.4 m long that turn freely.
- The scene currently uses environment "stage" with a room shell. Replace both with an outdoor setting. A far ocean beyond the domain is an engine request if no existing presentation provides one.

## 6. Deliverables per game

1. `tools/blender/<game>_scenery.py`: reproducible from scratch, with deterministic seeds, building the full set around the gameplay layout and exporting the GLBs, FVX bakes and metadata. Run it as `"/Applications/Blender 5.2 LTS.app/Contents/MacOS/Blender" --background --python-exit-code 1 --python …`.
2. `look.ts` wired up, so the app shows the new set with matching lighting and sky.
3. In-app captures: per level, a wide hero frame from the play camera, a mid gameplay frame and a close detail frame. Save them to `~/code/me/fluid-scratch/games/scenes/<game>/`, plus a Blender still from the same camera for reference.
4. A measured frame time (whole frame, one short guarded run) and the scenery's render cost.
5. An entry in `docs/plans/games/progress-scenes.md`: what was built, the captures, the numbers, open requests.

When a game's captures are ready, write "READY FOR REVIEW: <game>" at the top of `progress-scenes.md`. Claude and the user review them against §1 and record ACCEPTED or REJECTED (with reasons) there. The next game counts as started only after an ACCEPTED. Do Duck Net first, because it has the most freedom: its visible banks only need to stay near the fills where the net can reach, and nothing in it is dug or cut. Then Canal Digger, Dam Keeper and Broadside.

## 7. Process and machine state

- **GPU state.** The GPU broke machine-wide at about 13:00 on 2026-12-05 (Metal 00000206). The machine was rebooted at 18:25. At 18:35 the guard's canary passed, and the system log has shown zero 00000206 aborts since boot. No GPU result from before the reboot is valid.
  - Every in-app capture and frame time goes through `tools/gpu/fluid-gpu-run.sh`, which holds the shared GPU lock against the Claude lanes. Use `timing` mode for frame times and `check` mode for captures. Never drive the GPU outside the runner.
  - Blender is not covered by the lock, so render and bake in Blender on the CPU (the CPU device in Cycles).
  - Keep GPU runs single and short.
  - On the first rc 76/77/78, stop all GPU work and report. Never rerun.
- Checks before each commit: `npm run check:types`, `npm run test:unit`, plus `npm run generate:assets` and `npm run check:assets` after asset changes.
- Commit each verified milestone only through `tools/safe-commit.sh <msgfile> <paths…>`, naming only your own files. Other agents have uncommitted work in the same checkout. Begin every commit subject with "Scenes:". Never run `git add -A`, `git stash`, `git checkout -- .` or `git reset`, because they would take or destroy the other agents' work.
- Never delete files without the user's OK. Blender backups (`*.blend1`) are git-ignored; turn them off in your scripts anyway.
- Keep scratch work in `~/code/me/fluid-scratch/games/scenes/`. `/private/tmp` is wiped on reboot.
