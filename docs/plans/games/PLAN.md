# Real-time physics games (2026-12-05)

The user asked for four playful real-time games that combine the voxel world, water, rigid bodies and cloth. Each game must be easy to control, look beautiful through Blender-authored assets, and run at 60 fps. **All game logic and all entities must be plugins.**

| Game | Lane | One-line pitch |
| --- | --- | --- |
| Canal Digger | G | Dig and build voxel channels to route a spring to water wheels and crop beds before time runs out. |
| Dam Keeper | G | Bub patches leaks in a voxel dam as a reservoir rises, and the village floods if you fail. |
| Broadside | B | Two galleons. Cannon shots hole the hulls, water floods in, ships list and sink, and sails tear. |
| Duck Net | N | Hold the corners of a cloth net and scoop rubber ducks out of a river before they go over the falls. |

## Plugin rule (user directive, 2026-12-05)

- Game logic and entities are written only against `lib/interaction` contracts: `EntityKindPlugin`, `BehaviorPlugin` and runtime factories. Do not special-case a game in the host, renderer, UI or simulation. The UI already enumerates the catalog and never switches on kind IDs; keep it that way.
- Each game is one colocated package `lib/games/<game>/` that exports a single game bundle: entities, behaviours, runtimes, scene builders, and HUD and score outputs. A registry composes the installed bundles, so adding a game edits no shared list beyond registering one bundle.
- New engine capabilities (voxel dig/fill, fluid sources, projectiles, cloth grab, hull flooding) are host capability plugins that behaviours request through `requiresHost` and reach through commands. They are not game-specific code paths. Unknown kinds and missing capabilities fail explicitly.
- Game state (rounds, timers, score, win and lose) is a behaviour plugin that communicates through ports and sensors. The HUD renders published outputs generically.

## Game kit (lane G, milestone G1: land first and land small)

Lanes B and N build on this, so G1 lands early and its contract stays stable:

1. Bundle registry: `lib/games/registry.ts` and a `GameBundle` type. `lib/interaction/installed.ts` composes the core features plus the installed bundles.
2. Host capability plugins with explicit commands for at least `solid-edit` (dig or fill a shape through the shared voxel-editor or solid-edit path, keeping the AGENTS.md contract) and `fluid-source` (start or stop a source, or add or remove water through the live fluid edit path). A shared `fluid-volume` sensor reports how much liquid is inside a box.
3. A round and score behaviour: intro → play → won or lost → reset. Reset restores the authored scene through the existing save/load path.
4. A generic HUD for published game outputs (score, timer, objectives, controls legend), plus a play entry point. Scenes appear in a "Games" shelf in `lib/core/scenes.ts`.
5. Every play scene runs on the default (brick) engine with interaction wet coupling. If the interaction fluid driver only exists for the uniform solver, G1 fixes that properly. Lanes B and N must not each fork their own coupling.

## Cross-lane ownership

- **Lane G** owns `lib/games/registry.ts`, the kit, the host capabilities above, the HUD, and the canal and dam packages.
- **Lane N** owns the new cloth physics: contact between cloth and dynamic rigid bodies, drag from fluid on cloth (real coupling, not a tuned force), and cloth pinned to or grabbed by a moving point or body.
- **Lane B** owns floating dynamic hulls built from sampled-volume geometry, local cuts on dynamic bodies, water flooding through cuts, and cannons as a plugin that replaces `launcher`. B uses lane N's moving-pin cloth for sails once it lands. Until then B ships furled sails rather than forking cloth.
- **Shared contract files:** keep additions small and backwards-compatible, and tell the other lanes through their progress files. These are `lib/interaction/contracts/index.ts`, `lib/interaction/runtime/*`, `lib/core/model.ts` and `lib/core/scenes.ts`.

## Quality bars, checked per game before it counts as done

- **Real time:** the whole frame (step plus render) measures 16.7 ms or less in its play arena on this M1 Max. *Exception (user, 2026-12-06, revised twice on 2026-12-07):* Broadside is accepted at about 25 fps, roughly 40 ms per frame with cloth sails, over a full round. Lane B measured that in the app loop at 03a0fc2b: 40.15 ms with sails and 35.0 ms without. The sails add about 5 ms. The frame grows late in the round because the ships close on the camera and the render scales with the water and hull pixels in view (3b07ba31). The physics step stays flat at about 12.5 ms. An earlier revision accepted about 27 fps (37 ms) from a shorter run. Measured in the app loop (lane G, 05fe8c52 and 25e705d0), the step is about 11 ms and the render about 19.4 ms, half water optics and half opaque scenery. Reframing the camera makes the render cost more, not less (ffaa3bed). Batched cloth sails add about 6–7 ms for the pair (lane N, d5252c58). The earlier figure of 19 ms assumed a 9 ms render, which the measurements did not bear out. The user funded lane N's cloth-cost work so that tearing cloth sails can fit, rather than using rigid sails. Render reductions that are exact remain welcome, but Broadside does not block on them. *Exception (user, 2026-12-07):* Duck Net is accepted at about 30 fps, a frame of 33 ms or less over a played round. Lane N's gate at 226f05e21 (dd1bec6e3) measured 43.8 ms p50, all of it GPU-bound: the net adds 8.2 ms, the fluid 10.4 ms and the render 23.4 ms. The net and the fluid alone are 18.6 ms, so 60 fps cannot come from render cuts. The sampled-march fix (86658c86e) then took 5.0 ms off the water composite. The remaining exact levers are the woodland voxel mesh raster (7.9 ms, against 0.4 in Dam; the scenes agent's Request) and lane G's render work. Duck Net counts as done at 33 ms or less, measured in a played round. *Exception (user, 2026-12-08):* Dam Keeper is accepted at about 50 fps, a frame of 20 ms or less over a played round (the median). At a9b5bbd49 it measured 19.76 ms p50 and 23.17 ms p90 in a patched round. Its brick-engine step is about 17 ms, and that step scales with the reservoir's free-surface area. Pools and domain extent were priced at 0 ms. The exact step and render levers were landed or priced. Only a smaller reservoir, which changes the game, would go further. Canal Digger keeps 16.7 ms, and its level 2 meets it at the median (15.88 ms p50, 18.35 p90). *Canal Digger: visual quality first (user, 2026-12-08):* the water must be beautiful and realistic. At the waterfalls that means higher resolution and higher detail, with continuous streams of fluid rather than droplets breaking up at the grid scale. Canal Digger's frame bar is deferred ("we can optimize fps later"). The conditions: no scene-specific hacks, and no change to the narrow-band brick method that is not fully general. Extra visual and physical detail in areas of high interest is welcome when the criterion that chooses those areas is general (driven by the flow, not by scene markers), so every brick scene gets it. Use one short timed run per gate through `tools/gpu/fluid-gpu-run.sh`, keep GPU runs exclusive, and check the log for silent Metal aborts. Use small, purpose-built domains and pools sized from the measured peak.
- **Beautiful:** scenery and props are authored by a reproducible Blender script `tools/blender/<game>.py` (Blender: `/Applications/Blender 5.2 LTS.app/Contents/MacOS/Blender`). Editable sources go in `assets/<game>/`, GLB exports and baked FVX volumes in `public/assets/<game>/`, and metadata in `lib/core/imported-assets/metadata/` (see `docs/assets.md` and `tools/blender/README.md`). Deliver in-app captures, not Blender renders, to `~/code/me/fluid-scratch/games/<game>/`.
- **Easy to control:** at most 4 keys plus the mouse, with an on-screen legend. Within 10 seconds a new player knows what to do.
- **Correct physics:** no special cases, clamps or tuned fake forces. Prefer changing the scene to patching the solver.
- **AGENTS.md:** every visible surface can be hit-tested and edited. Edits keep detail outside the cut. New representations need regressions covering hit tests, local edits, untouched fidelity and save/load/undo.
- **Checks:** `npm run check:types` and `npm run test:unit` pass. Commit each verified milestone only through `tools/safe-commit.sh <msgfile> <paths…>`, in the main checkout. Never delete files without the user's OK.

Progress: `docs/plans/games/progress-lane-{g,b,n}.md`, updated at each milestone. Record blockers that affect another lane at the top.

## Scenes agent (2026-12-05 user decision)

A separate **Codex/ChatGPT** agent (not Claude: user's choice) now owns the scenes: the sets, Blender scenery, lighting, sky and camera. The bar is "incredibly high". The brief, ownership boundary and gameplay geometry are in `docs/plans/games/scenes-handoff.md`.
- **Lanes G, B and N** keep game elements, engine and integration. They read `docs/plans/games/progress-scenes.md` "Requests" at each milestone.
- **The scenes agent** owns `lib/games/<game>/look.ts` and `tools/blender/<game>_scenery.py`.
