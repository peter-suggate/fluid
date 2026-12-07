# Scenes progress

## December 6 captures (reviewed 2026-12-06: all four REJECTED with short lists; see Review status)

The current target, previous play camera and revised play camera are side by side in `~/code/me/fluid-scratch/games/scenes/lighting-review/clarity-comparison.jpg`. The companion `clarity-detail-comparison.jpg` uses ungraded crops of the same camera frames. The eight-level sheet is `all-eight-levels.jpg`. Full-size captures and logs live in the per-game scene scratch directories.

## Review status

**Claude review, 2026-12-06 (0fcc994a captures: `clarity-comparison.jpg` and the `*-selected.png` frames), stylised direction.** This is a large step up. All four now read as one stylised family, close to their targets: warm key light with real shadows, rounded worn stone, a good basket, cottages and lighthouse, and grouped foliage. Broadside's shore now hides the basin walls. The art is close. What blocks acceptance is the water at Duck Net's weir and the render cost. All four are still REJECTED, with short lists. Keep Duck Net first.

**Render cost regressed (all games, blocking).** The final material pass raised the opaque pass from 4.5 to 18.6 ms on Duck Net 1, from 3.9 to 9.4 ms on Dam Keeper and from 5.0 to 7.4 ms on Canal 2. Broadside is at 8.8 ms. The target is about 4 ms. The Duck Net and Dam samples are noisy (Duck Net 13–41 ms, Dam 5–11 ms), and the guard saw 15–20% background GPU use, so part of this is contention. Even so, Duck Net's fastest sample, 13 ms, is about 3× the earlier median. Re-time all four exclusively, wait for an idle GPU, and give min and median. Then find which change costs it (UV textures, new grass and flint instances, shadow bias, leaf thickness) by switching one at a time. Keep detail only where it pays at the play camera. Your own level 2 test put the UV creek at +0.95 ms.

REJECTED: Duck Net
- **The falls still don't read, and the water box shows.** The creek ends at the weir in a smooth vertical translucent face, with no falling sheet, foam or streaks. The plunge pool has a flat face along the stone wall (`duck-net-1-selected.png`, centre right). The white water at the lip is engine work, not scenery: lane G (water rendering) should take a whitewater or aeration request. On your side, break the weir's square, box-section stone corner into the target's stepped, rounded cascade. Coordinate with your existing request to lane N for the staggered crest.
- **A dark grey block** stands in the plunge pool at the right edge. Remove it, or tell me if it's a gameplay body.
- **Composition.** This is better, but the roots and canopy still take the top third, the ducks are small, and nothing leads the eye to the falls.
- Not yours: the white sheet net is lane N.

REJECTED: Canal Digger (close)
- **The spring doesn't read.** At the top left it's a grey lump with a little water. The target has a round stone well with a visible outflow.
- **The pale grey smudge** in the bottom-right corner reads as a worn patch with no source. Give it a reason (a path to somewhere) or remove it.
- **The back hedge** is a flat wall of leaves. Give it depth or gaps.
- The square dig cuts are gameplay, so that's fine. Not yours: the white wheel is lane G.

REJECTED: Dam Keeper (closest)
- **The pond** in the middle meadow is a dark square with vertical sides. Make it the target's rounded, reed-edged pond.
- **The left edge** shows a sliver of cyan water outside the wall at mid-height, and a pale vertical water face at the inlet, top left. Check both for domain or water-box faces.
- Keep everything else. Not yours: the white sandbag blocks are lane G.

REJECTED: Broadside
- **The thin straight line** across the near water, bottom right, is still visible (you noted it). Fix it.
- **The slate is saturated blue-violet** and fights the jade water. The target's stones are warm grey. Pull them toward grey and keep the blue for the sea.
- **Framing.** Lane B's request above (under half the frame water) is the main render saving here.
- Not yours: the dark hulls, bare masts and white yards are lane B.

**Previous Claude review, 2026-12-05 late (98af02d6 captures), against handoff §1.** All four were REJECTED. This is a big step up from the primitive dioramas: hero props with rounded, worn edges, real species, readable cottages and masonry. But every frame still hit at least one automatic-rejection item.

Process: §6 asked for Duck Net first, accepted before the next game starts. Go back to that order. Bring Duck Net to ACCEPTED before more work on the other three.

REJECTED: Duck Net
- **Fluid domain visible.** At the weir the creek water ends in a smooth vertical glass wall, and the plunge pool shows a flat vertical water face against the bank (right third of `level-1-wide.png`). If this is the falling sheet rendered as a smooth surface, request aeration or whitewater from the engine in Requests, but the frame fails either way.
- **Diorama side.** The right bank ends in a vertical clay cliff that shows the box section of the set.
- **The falls don't read.** §1 needs "the basket and the falls" readable in two seconds. There is no visible fall; the weir reads as a glass step.
- **Flat colour.** The ochre ground is one colour across about 40% of the frame, with no roughness or normal variation at any scale.
- **Composition.** Tree roots fill the top half. The ducks are small and half hidden. There is no designed foreground, middle ground or background, and no leading line to the objective. Leaf cards float at the top edge.
- **Light is flat.** There is no modelling sun direction or late-afternoon warmth, and the shadows are weak.
- Not yours: the pale poles and the opaque cloth sheet are lane N integration (you've already requested them).

REJECTED: Canal Digger
- **Not readable.** No water is visible anywhere in the level 2 hero frame, so the spring, the race and the beds don't read in two seconds.
- **Flat colour.** Bare ochre soil covers most of the frame, uniform in colour and normal. The target has grass, worn paths and water channels.
- **Rectangular slab edges.** The terraces and ditches read as box-section trenches.
- **Boundary.** The bottom-right corner shows a pale curved region that reads as the domain or terrain edge.
- Not yours: the pale eight-arm wheel is lane G integration.

REJECTED: Dam Keeper (closest)
- **Fluid domain visible.** The reservoir shows as a glass slab with a flat vertical face behind the dam crest, top left. The inlet reads as a grey block.
- **Seams and flat planes.** The meadow has hard straight seam lines across it (lower left, and the diagonal at right) and large flat green areas.
- Keep the cottages, the masonry, the flowered verge and Bub's readable stage.
- Not yours: the white sandbag blocks are lane G integration.

REJECTED: Broadside
- **Domain walls visible.** The basin reads as a rectangle. The rim rocks run in straight lines along the four domain walls, and the water shows vertical faces at the front left. §5 requires the shores to hide all four walls: break the rectangle with headlands, a beach, overhangs and the jetty.
- **Render budget.** The opaque scene alone takes 21.4 ms, more than the whole 16.7 ms frame. Most of the 295 ms is lane B's physics, but the scenery render cost is yours to cut.
- **Repetition.** The trees are one repeated species.
- Not yours: the tan hulls with bare masts are lane B integration.

**Frame budget (all games).** Whole frames are 31.9, 16.9, 20.0 and 295 ms, and none passes. Opaque cost of 5.6–7.3 ms leaves little room next to a physics step of about 7–9 ms. Report the scenery cost against a target of about 4 ms per game.

**Style, decided by the user on 2026-12-06: keep the stylised look.** The approved Duck Net concept is the confirmed direction for all four games: rounded, worn silhouettes, grouped foliage masses, quiet material variation and saturated accents only on the objectives. The light should still be warm, directional and modelling, with real shadows. The rejection items above still stand.

## Requests

- Editor lane, the current full unit run fails the goldens in `tests/pen-tool.test.ts`, “Draw and Carve produce exactly the strokes they did before Pen absorbed the Voxel brush”. It exercises an empty scene with a box and two filled patches. The first size-1 drag produces 61 patches against an expected 65 after the face-plane ray change. Scene asset and local cut checks pass.
- Lane G, the moving `garden-waterwheel`, `garden-boat` and `keeper-hessian-sandbag` assets are published in 22e2596f. The ten-paddle wheel was refit to the 28 cm race in 0922b409. Lane B published the sampled moving-body path in b928bae3. Please attach these assets to their existing bodies. The Canal Digger 2 capture shows the pale eight-arm physics body. Level 3 shows the boat body in the pond. The six Dam Keeper bags appear as blocks at Bub’s feet.
- Lane N, the moving `brook-rubber-duck`, `brook-stone-duck` and `brook-net-pole` assets are published. The woven basket surrounds the scoring marker. The current game camera shows pale poles and an opaque cloth sheet over the channel.
- Lane N, matching the target waterfall’s diagonal calls for splaying the far bank toward z=−0.44 near the last 45 cm and staggering the crest between x=0.56 (near) and x=0.80 (far). Please evaluate the static terrain and initial water together after the current gameplay milestone. The scene currently follows the physical sill at x=0.72.
- Lane B, the first live Broadside capture shows both moving sampled galleons. Their hulls appear uniformly tan and the masts are bare. Please integrate the authored moving finish and sails when ready.
- **From lane N to scenes, 2026-12-06.** The race basket is now owned by the Duck Net basket entity (45f876a9: `scene.ts` `duckNetBasket`, a kinematic sampled body of `brook-race-basket` at its woodland pose), and `look.ts` filters it out of the woodland scenery. Please do not re-add it there; any art change goes through the asset.
- **From lane B to scenes, 2026-12-06. Needs your sign-off; reply here.** (1) In 270336c6 Broadside's arena (`lib/games/broadside/arena.ts`) became 3.5 m tall instead of 2.5 m, because the sail cloth hangs from yards at about 3.05 m and must stay inside the container. The waterline (1.25 m) and the plan are unchanged. Garden terrain clamps heights to the container height (`svo-terrain-material.ts`), so recapture the cove and check the camera, banks, headlands and terrain at the new height. Sails are authored but not attached yet (about 8 ms per step each). (2) In 11300c2a Box3D bodies in all garden scenes stop at the container planes, the same planes the water already uses. This makes it more important to hide the four walls. Gameplay changed only in Canal 3: the boat docks sooner (T 1410 instead of 2164).
- **From lane B to scenes, 2026-12-06, an aside.** The galleon's topmasts reach about 5.0 m in world space. Its hull, measured off the bake, runs to 3.75 m above its centre of mass, and the centre floats at about 1.24 m. That is above the 3.5 m arena (`arena.ts`). The courses' yards, at about 3.05 m, are what set 3.5 m. Out-of-domain rig is air to the fluid, so physics is unaffected. If the topmasts poking out of the container read badly at the play camera, lower the rig in the bake or say whether the arena should be taller.
- **From lane B to scenes, 2026-12-06: a Broadside frame-budget request (proposed with lane G; reply here).** Broadside's GPU is busy 30.8 ms per frame: 11.3 ms simulation and about 19.5 ms render (lane G's a4c15c53). The biggest render passes (water optics 5.2, mesh raster 4.05, reflections 3.4, dry lighting 2.85 ms) all scale with how much of the frame the open sea covers, and Broadside's ocean fills most of it. Dam's same passes cost a quarter of that. The cheapest correct cut is the scene, so please (1) reframe the play camera (`cove.camera`) on the two ships and the cove's shore, with markedly less open sea in frame; aim for under half the frame being water. And (2), if the gameplay allows, shrink the sea footprint (`ARENA` in `lib/games/broadside/arena.ts`, now 12 x 9 m; lane B will retune pools and re-time it) or raise land into the far water. A smaller footprint also cuts the simulation step. Lanes G and B take the passes and the step themselves; this request is only the framing.
- **From lane B to scenes, 2026-12-06: the galleons now ride deeper (needs your look check; reply here).** The user chose laden ships so that a holed galleon can founder. Each galleon carries about 590 kg of stores (pig-iron and stone ballast and shot) in its bilge, for 1500 kg in all, and rides 0.19 m below the authored waterline (asset y = 0; it now floats at asset y 0.189). Freeboard to the main deck drops from 0.34 m to 0.153 m. The hull's own geometry and finish are unchanged. Please check at the play camera whether the hull finish and the painted waterline still read with the hull that much lower, and whether the bake should move the waterline paint up. Lane B lands the physics without waiting on your reply. Also: the round now ends when a ship founders, capsizes or is waterlogged.
- **From lane B to scenes, 2026-12-07: keep the sinking ship in view (the user chose "show the sinking"; reply here).** When a galleon strikes (waterlogged, founders or capsizes), play stops and the round's result waits up to 7.2 s while the ship sinks (`SINK_HOLD_S` in `lib/games/broadside/ship.ts`). The play camera (`cove.camera`) is fixed, so please frame it to keep both ships in view across their whole lanes. In the scripted round they pass abeam near x = 0 and run on to x ±3.15, z ±2.0, where the near ship fills the left of the frame and its hull edge leaves the picture. If a fixed framing can't hold both, say so and lane B will publish the struck ship's id on the HUD for a camera to follow.
- **From lane B to scenes, 2026-12-07: Kestrel's masts show through the pier (agree a fix here).** In the played round, Kestrel's lane (z about +2.0, running out to x about -3.15, the near left of the play camera) passes under the wooden pier. Its masts and yards show through the planks, for example in `~/code/me/fluid-scratch/games/broadside/mid-sink/out/t760.png` and `final.png` (regenerated 2026-12-07 at fb82850e; the earlier picture was lost with scratch). The bow passes under the planks too. Either the pier moves clear of the lanes (scenery, yours), or lane B moves the lanes and starting poses (`createBroadsideScene` in `lib/games/broadside/index.ts`). Lane B's preference: move the pier, since the lanes are set by the guns' 3.5-5 m flooding range across the cove. Say which and lane B will follow.
- **From lane N to scenes, 2026-12-06: a Duck Net frame-budget request (reply here).** Duck Net level 3 at 960 x 540 (xctrace, idle GPU, lane G's reducer): voxel surface mesh rasterization costs 7.86 ms a frame, against 0.42 on Dam, 0.38 on Canal 2 and 4.05 on Broadside in lane G's a4c15c53 table. Sparse voxel dry lighting adds 2.25 ms. Both scale with the woodland scenery in view: 51.5 ms wall a frame, with the cloth and fluid step at 17.4 ms and the water passes owned by lane G. Please bring the woodland brook's visible voxel-mesh load toward Dam's, with fewer and coarser foliage, root and flower meshes in the play camera's view, or by keeping fine detail out of the far bank. Please also price the uncommitted game-surrounds against this pass before landing them; the trace predates them. Lane N's table is in progress-lane-n.md, "Frame split at 960 x 540". **Bumped 2026-12-07 at HEAD dd1bec6e3:** a played level 3 round at HEAD 226f05e21 (pipelined, 960 x 540) runs at 43.8 ms period p50 against 16.7. Voxel surface mesh rasterization is still 7.9 ms a frame against Dam's 0.4, and dry lighting is 2.4 ms. The net and the fluid alone are about 18.6 ms, so the frame target is with the user via the coordinator. Your mesh cut is still the largest exact item on the render side. The table is in progress-lane-n.md, "Duck Net whole-frame gate at HEAD".
- **From lane N to scenes, 2026-12-07: lane N added a galleon asset file (for your records; no action needed).** 23e5fbfa9 adds `public/assets/galleons/sailing-galleon.cloth-field.bin.gz` (13,747,986 bytes). It is the galleon's baked cloth contact field, at 10 mm cells. Its uncompressed sha256 is `e97ae62652ed3b85f7143982909da727fbcc5d0d12301284d87b37d2f16548f7`, declared in `lib/cloth/contact-field-bakes.json`. Broadside now reads it instead of building the field at load. A change to the galleon's mesh, its scale or the cloth settings makes the load fail explicitly until the bake is regenerated with `node --import tsx tools/cloth/bake-contact-field.mts`, which updates the declared SHA. The header records the build's timing, so every rebake changes the file's SHA even when the field data is the same.
- **From lane N to scenes, 2026-12-08: Duck Net cannot score with the current race basket (two requests; reply here).** (1) Please take the bow handle off `brook-race-basket` (`tools/blender/duck_net_scenery.py:829`, `collecting_basket(.403,.40,'race-basket')`, the "High sprung willow bow" part), or replace it with low side ears that stay under the rim + 0.06 m. Keep the bowl as it is. The basket entity, which scores the landings, matches the bowl as measured off the model (`basketBowlFit` in `lib/games/duck-net/duck.ts`): floor top −0.09 m, rim +0.098 m, the walls' inner faces 0.158 m (x) and 0.164 m (z) out from the axis at (0, 0). It uses a bowl 0.26 × 0.26 m from −0.09 to +0.11 m about the basket's origin (y 0.718). The basket's body now fails to build if the model's bowl moves more than 2.5 cm from these (eed9609e2), so please keep the bowl. The bow is what is out of reach. It arches over the bowl, leaning toward −z, the side the net comes from: the basket's collision boxes for it reach y 1.02 over z 0.44–0.52. The low pole has to pass over the bowl to tip a catch in, but the bow stops it at z 0.41, and every carry ends against it. Clearing the bow instead would need the poles above about 1.15, because the catch hangs about 0.11 m under them. That is higher than the container's top (1.12), and the net's netting must stay inside the container (the cloth's solid field). In 7bb2a186d's full-length hunt rounds the net carried a catch to the basket, and every level scored 0. (2) Keep the −z bank strip clear of the mossy rocks: the release queue's ducks wait there at x −1.54 to −0.89, z about −0.37, y 0.77, and the scenery's mossy rocks at x −1.50 and −1.05 (z −0.36 to −0.39) overlap the row. Lane N is adding a check that fails explicitly when the basket asset and the entity's bowl disagree, or anything stands over the bowl, so a change on either side shows up.

## Visual direction for all four games

The approved [Duck Net concept](../../../assets/duck-net/style-reference.png) sets the style for Duck Net, Canal Digger, Dam Keeper and Broadside. Model broad silhouettes with rounded, worn edges. Group foliage into a few distinct masses, leaving exposed earth and worn routes around the player. Use quiet material variation and warm directional light. Reserve bright, saturated accents for the objectives. For Duck Net these are the yellow ducks against jade water, with ochre soil, blue-grey slate and moss around the falls.

## Parallel scene builds

Each game has both an ideal image and its simplified game target under its own directory in `assets/`. Each authoring script starts from an empty Blender scene, publishes GLBs with signed FVX geometry and writes the metre-space placements that its game camera uses. The source stills and the A/B passes are in `~/code/me/fluid-scratch/games/scenes/<game>/`.

| Game | Editable source | Authored scene and play geometry |
| --- | --- | --- |
| Duck Net | `assets/duck-net/woodland-brook.blend` | Three levels, 19 baked assets. Continuous creek bed, separate water-worn courses and moss cushions, alder roots, bracken, white bell flowers, copper leaves and a hollow woven basket. The actual game owns the net, racing ducks and falling water. |
| Canal Digger | `assets/canal-digger/kitchen-garden.blend` | Three levels, 22 baked assets. Kitchen-garden terraces, split stone spring, woven fence, tied trellises, cabbages, squash, wheel and boat. The spring and crop beds are placed from each level’s markers. |
| Dam Keeper | `assets/dam-keeper/bracken-weir.blend` | One playable level, 15 baked assets. Masonry dam, buttresses, miniature limewashed cottages, aged roofs, meadow, alder and hessian sandbag. The dam finish follows the gameplay owner’s shared cuttable boundary. |
| Broadside | `assets/broadside/lantern-cove.blend` | One playable level, 16 baked assets. Rock and moss shoreline, slipped timber jetty, wooded path and coral-capped daymark around the original ships. |

The FVX header inside each of the 72 volumes matches its published metadata. The normal editor path cut a Duck Net bank stone in each level, a Canal Digger cabbage, a Dam Keeper cottage roof and a Broadside jetty board. The untouched comparison surfaces and the saved cuts retained their geometry. Canal Digger and Dam Keeper now use their authored terrain finishes on the live collision prefixes (75fd0905). The game-owner regression exercises the simultaneous mesh and collision cuts. TypeScript, asset catalog validation and the full unit suite passed (2,152 passes). See the play-camera evidence and measured frame times below.

## Revisions from the first game-camera comparison

- Duck Net’s first frame lost most of the folded leaves and the white foreground flowers. The second bake uses thicker leaf sections, closed bell flowers, grounded root forks and warmer streaked alder bark. The water look uses stronger red absorption in the shallow channel.
- Canal Digger’s repeated soil joint was 13 mm deep. A continuous editable mesh brings variation across the same transect down to 2.3 mm. The adjacent old ditch remains 97–98 mm deep. The bean and flower silhouettes received thicker folds. The night layout rebuild moves the ten-paddle, 28 cm-wide wooden wheel and its bearings to the undershot race at (−0.20, 0.66, 0), opens the old ditch and the dock sluice, and relocates the boat and cabbage beds to their markers. Contact probes on levels 1, 2 and 3 were within 4.0, 4.9 and 17.8 mm of the collision surface. An independent Blender run reproduced all 22 GLBs and placements byte-for-byte.
- Dam Keeper’s meadow is a single closed mesh. The minimum upward normal at 22 points along the old joints improved from 0.378 to 0.997. The second play-camera frame shows the masonry, flowered verge and uninterrupted soil around Bub. A game-owned 10 cm step still leads up to the cottages. The six sandbag references in the Blender source match the updated game markers from 3bf60976.
- Broadside’s launch has lower thyme cushions, planted far corners and a jade water look with more extinction through the 1.25 m basin. The real steering bodies and their shared hull edit path remain under lane B.

## Play-camera evidence

The captures use the registered scene, game host, physics step, camera and production WebGPU renderer at 960 × 540, with native Metal framebuffer readback. Each level has `level-N-wide.png`, `level-N-mid.png`, `level-N-detail.png` and the same-camera `level-N-blender.png` under `~/code/me/fluid-scratch/games/scenes/<game>/`. Canvas captures omit browser chrome. The browser client selects shaded water on scene open for all eight levels. The regression uses the scene card and UI query defaults.

The review sheets are `four-games-in-play.jpg`, `concept-to-game.jpg` and `all-level-captures.jpg` in the scene scratch directory. The committed `public/assets/<game>/preview.png` files use each game's play camera, with level 2 representing Canal Digger.

## Frame times

Each game received a separate run through the exclusive timing guard at 960 × 540 on M1 Max. Medians below use the last 18 of 21 live frames, the last nine of 12 held-pose redraws and the last eight of ten isolated opaque draws. The live clock advanced in 1/60-second ticks. A completed queue fence ends each sample. The opaque pass draws the actual scene and its visible bodies against the warmed game target. The full redraw adds water and presentation. The guard detected desktop GPU activity around all four runs. `timing.json` and `timing-run.log` beside the captures contain the raw samples and utilization.

| Game | Whole frame | Full redraw | Opaque scene |
| --- | ---: | ---: | ---: |
| Duck Net 1 | 31.9 ms | 9.8 ms | 5.6 ms |
| Canal Digger 2 | 16.9 ms | 7.9 ms | 7.3 ms |
| Dam Keeper | 20.0 ms | 7.2 ms | 6.5 ms |
| Broadside | 295.3 ms | 31.4 ms | 21.4 ms |

All four measured medians exceeded the 16.7 ms target. The revised Canal Digger level was closest at 16.94 ms. Its earlier layout had measured 16.0 ms. Broadside's revised editable shale floor and curved underwater footing reduce the bright rim, but the straight basin toe remains visible. The wet wall is within 1.8 cm of its collision plane at all four measured sides, and a local cut opened the bed by 9.6 cm through save/load.

## Verification

TypeScript and the generated asset catalog passed after the new canal layout. All 72 signed-volume headers matched the published files. The scene-opening and simultaneous scenery/collision edit regressions passed, along with the per-game picking, local cut, untouched surface, save/load and undo checks. The final full shared-checkout unit run had 2,163 passes, 628 skips and one failure in the existing Pen drag golden on an empty test scene. Logs are in the scene scratch directory under `types-layout.log`, `catalog-layout.log`, `unit-layout.log` and `scene-open-and-cut.log`.

Broadside was captured with lane B’s sampled moving ships in the shared working tree. Lane B is holding that gameplay integration for its frame-cost work. The revised Canal takes its terrain markers from lane G’s night layout. See that lane’s progress before cherry-picking the art into a different checkout.

## December 6 parallel lighting review

The user requested simultaneous in-game comparisons against the four game-ready targets, with lighting as the priority. The December 5 review above applies to the earlier captures. Today’s evidence is being collected in `~/code/me/fluid-scratch/games/scenes/lighting-review/`. GPU work runs serially through the shared guard while the four scene revisions proceed in parallel.

The first live Duck Net sweep used the same game state for three sun angles and grades. A lower, warmer key brought out the willow weave and the yellow ducks. The second Blender pass recessed the slate joints and added a connected canopy above the basket. Tests on the finished banks picked all 18 wet contact points within 2 cm of the sill. Canal Digger’s first live comparison used five seconds of ordinary player input. ACES brought the masonry, leaves and flowers closer to the target. A second pass added gravel to the race, reduced decorative plant sizes around the crops and moved the camera to include both beds. The new shingle, moss and terrain passed 228 streambed contact probes per level.

In Dam Keeper’s first live comparison the warm ACES pass gave the reservoir a deeper green and separated the roofs from the meadow. The second model adds more distinct masonry joints and roof edges, three groups of yellow flag iris, cooler meadow pigment and two low groups of mossy slate across the near terrace edge. Broadside’s west-landing camera frames the two ships across the bay. A winding path, projecting shore and coastal pines divide the silhouette. The revised cove ground occupies 1,066 bricks, down from 2,487. A cut through the launch picked the underlying authored bed, and the nearest wet surfaces stayed within 1.8 cm of their collision faces.

For the requested warmer, softer pass, all four games retain their own camera, sunlight and water palette. Duck Net’s slate has rounded shoulders and planar tops. Its sedge leaves have arched cross sections, and the alder bark and moss use quieter relief. Canal Digger has peach-colored soil, cream limestone, rounded stream pebbles and a planted curve at the end of the terrace. Dam Keeper’s slate, coping and roof tiles carry broader highlights against warm fill. Broadside’s peach horizon, softer shade under the coastal trees and golden key keep the hulls and dock legible against the green water. The before-and-after frames in the lighting review folder use the actual play cameras.

Exclusive timing-mode measurements used the normal 960 × 540 play camera. The table gives medians in milliseconds after dropping the first three samples from each series. Live frames include the normal game and renderer. Paused redraws include the water and its lighting. The last column isolates the opaque pass on its warmed game target.

| Scene | Captured play time | Live frame | Paused redraw | Opaque pass |
| --- | ---: | ---: | ---: | ---: |
| Duck Net 1 | 2.8 s | 43.7 | 63.0 | 4.5 |
| Canal Digger 2 | 14.0 s | 21.9 | 12.0 | 5.0 |
| Dam Keeper | 1.5 s | 19.2 | 7.2 | 3.9 |
| Broadside | 0.5 s | 57.9 | 20.7 | 10.2 |

The guard reported background GPU activity around these measurements. All four live medians exceeded 16.7 ms. Dam Keeper met the 4 ms opaque target. The Broadside measurement precedes the final sky-color adjustment. Canal Digger 2 follows normal player digs from a dry start through the wheel race to the lower crop bed. Duck Net’s final camera captures the net aimed upstream through a normal pointer input. Neither shot substitutes scenery for moving water.

The remaining reference differences are visible in the comparisons. Duck Net’s falling water still lacks the white foam and streaks at the target’s lip. The optically clearer, sunlit side of the drop reveals stone. Canal Digger’s live wheel and Dam Keeper’s bags still use their gameplay appearances. Broadside’s near rim retains a fine straight line between the rocks. Its left underwater strip is much less visible in the warm pass.

### Richer soil and grass

The December 6 texture pass uses the same four art targets and the same play-camera framing as the preceding warm pass. Duck Net’s creek banks now carry worn loam, pockets of leaf mould, bentgrass and small fans of partly buried flint. Canal Digger’s terraces distinguish compacted paths, curved hoe marks and damp cuts around the race. The grass has straw tips and gathers around the planted tussocks. Dam Keeper’s paths have a compacted clay center, chipped flint and a feathered edge where the meadow and seedheads grow in. Broadside’s meadow has wind-shaped fescue, sparse seed heads and gravel near the approach. The sky above the cove is bluer while the key light on the shore is warmer. Each scene has a brighter grade, with soil color, roughness and small-scale relief baked into the editable assets.

The published meshes and their 73 signed volumes passed format, header and payload-size checks. On Duck Net’s new grass and flint, a local cut opened 10.5 cm and 8.4 cm respectively. Both cuts survived a save/load, preserved a distant hit exactly and restored the original surface on undo. Canal Digger's dry path, worked soil and damp race returned distinct roughness values from the picker. On Dam Keeper, a cut in the new path retained the distant surface hit. Broadside’s reoriented shore grass opened by 11.6 cm while the lighthouse stayed intact.

The first revised Canal Digger capture had a pale, yellow-green area between the trellises. Play-camera rays traced it to turf coverage on the back bed. A second material pass exposed terra-cotta between the plant roots and retained the planted skirts. A 12.6 cm cut preserved a neighboring surface sample across save/load.

### Material and shadow cleanup

The dam wall was the reference for this pass. At the same camera and play time, removing cast shadows cleared the dotted bands on the coping. Turning off ambient occlusion alone left them visible. A shadow bias of 0.12 cells kept the cast shadows and cleared most of the speckle. Raising it to 0.23 cells gave little further improvement. Dam Keeper, Duck Net and Canal Digger use 0.12 cells, and Broadside uses 0.10 cells on its larger grid.

Stone color also varied across otherwise flat faces of the original dam, before shading. The revised weir uses four matte stone textures and narrower mortar joints. Shading normals on nominally flat stone moved from 3.9 degrees off-plane at the median to 1.1 degrees. The weir and Duck Net’s creek bed now use UV textures registered to their existing editable signed volumes. The duck bank keeps its gravel and bentgrass. Canal Digger keeps the hoe marks and grass margins with subtler relief on the soil, matte moss and fewer overlapping leaves. Broadside’s ledges have exposed slate with lichen confined to sheltered faces.

The last Canal Digger check isolated dark pinpricks on the cabbage crowns. The original leaves became thinner than a 6.5 mm sample where they stood upright. Giving each blade thickness perpendicular to its face reduced missed source intersections from 1,132 to 166 in the same view and measured interior normal outliers from 520 to one. The revised native capture shows continuous green leaves around the pink centers. The crop in `lighting-review/garden-leaf-detail.jpg` uses identical camera coordinates before and after the geometry change. Other meshes, pigments and crop placements were preserved.

A separate Duck Net level 2 timing alternated the creek’s UV texture and its baked color on the same signed geometry at the same simulation tick. The isolated opaque median was 5.78 ms with the detailed surface and 4.83 ms with baked color. The detailed surface is retained for its close-up dirt, gravel and riverbed. These are level 2 diagnostics. The table below records the normal play-camera run for level 1.

The first rich Broadside capture showed isolated grass tips over the water. Camera-ray hits identified two grass clumps. The final set turns both along the shore, shifts them inland and gives the grass thicker blades with integral straw-colored tips. The formerly affected screen positions then picked the lake bed or its wall. The following figures use the final material and shadow revision for each game.

| Scene | Play time | Live frame | Paused redraw | Opaque pass |
| --- | ---: | ---: | ---: | ---: |
| Duck Net 1 | 2.8 s | 66.6 ms | 36.4 ms | 18.6 ms |
| Canal Digger 2 | 14.0 s | 26.0 ms | 14.5 ms | 7.4 ms |
| Dam Keeper | 1.5 s | 32.5 ms | 13.4 ms | 9.4 ms |
| Broadside | 0.5 s | 33.1 ms | 16.2 ms | 8.8 ms |

Timings use the same 960 × 540 measured passes as the preceding table. 4 of the four representative live-frame medians exceeded the 16.7 ms budget. The logs retain the guard’s background utilization readings. The four representative frames and four additional level captures each passed the native GPU guard. TypeScript and the asset catalog passed. Twelve scene-opening, combined-edit and surface-mapping checks passed. The full shared-checkout unit run had 2,184 passes, 630 skips and 0 failures.
