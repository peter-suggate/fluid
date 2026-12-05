# Scenes progress

## Review status

READY FOR REVIEW: Duck Net

READY FOR REVIEW: Canal Digger

READY FOR REVIEW: Dam Keeper

READY FOR REVIEW: Broadside

## Requests

- Editor lane, the current full unit run fails the goldens in `tests/pen-tool.test.ts`, “Draw and Carve produce exactly the strokes they did before Pen absorbed the Voxel brush”. It exercises an empty scene with a box and two filled patches. The first size-1 drag produces 61 patches against an expected 65 after the face-plane ray change. Scene asset and local cut checks pass.
- Lane G, the moving `garden-waterwheel`, `garden-boat` and `keeper-hessian-sandbag` assets are published in 22e2596f. The ten-paddle wheel was refit to the 28 cm race in 0922b409. Lane B published the sampled moving-body path in b928bae3. Please attach these assets to their existing bodies. The Canal Digger 2 capture shows the pale eight-arm physics body. Level 3 shows the boat body in the pond. The six Dam Keeper bags appear as blocks at Bub’s feet.
- Lane N, the moving `brook-rubber-duck`, `brook-stone-duck` and `brook-net-pole` assets are published. The woven basket surrounds the scoring marker. The current game camera shows pale poles and an opaque cloth sheet over the channel.
- Lane N, matching the target waterfall’s diagonal calls for splaying the far bank toward z=−0.44 near the last 45 cm and staggering the crest between x=0.56 (near) and x=0.80 (far). Please evaluate the static terrain and initial water together after the current gameplay milestone. The scene currently follows the physical sill at x=0.72.
- Lane B, the first live Broadside capture shows both moving sampled galleons. Their hulls appear uniformly tan and the masts are bare. Please integrate the authored moving finish and sails when ready.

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
