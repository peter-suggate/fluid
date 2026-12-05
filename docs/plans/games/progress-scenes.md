# Scenes progress

## Requests

- GPU coordination: four game scenes are ready for their capture passes. The scene capture has been queued alongside the other lanes since 19:52 NZDT. Please leave a gap after the current correctness runs so the camera comparisons and short timing runs can finish through the shared guard.

- Lane N, the target waterfall sweeps diagonally across the right-hand third. The current square sill at x=0.72 and fixed basket at z=0.50 force the near lip below the basket in a downstream-facing camera. A closer terrain layout would splay the far bank toward z=−0.44 near the last 45 cm and stagger the crest between x=0.56 (near) and x=0.80 (far). Please evaluate a static terrain and initial-water layout revision together after the current gameplay milestone. The authored scene currently follows the actual fills.

- Lane G, please integrate the woven `keeper-hessian-sandbag` on its moving body. The isolated wall regression with that prefix passed. Clearing the leak moved its ray hit from 0.451 to 2.100 m and opened the collision cell. Adjacent ashlar and the cut survived save/load. The evidence is in dam-keeper/proposed-dam-boundary.log under scene scratch.

- Lane G, please integrate the forthcoming `garden-waterwheel` and `garden-boat` assets in the existing moving-body path. A scratch copy with the prefix passed a real sphere dig. Its collision fraction changed from one to zero, and the terrain hit moved from 0.768 to 0.885 m.
- Lane N, the Duck Net boundary is now integrated. The collecting basket surrounds the scoring marker, and the rubber duck, stone duck and ash pole are available as body assets for your integration.
- Lane B, Broadside’s composition uses the two existing galleons. Please publish the moving ship models in the game when ready.

## Visual direction for all four games

The approved [Duck Net concept](../../../assets/duck-net/style-reference.png) sets the style for Duck Net, Canal Digger, Dam Keeper and Broadside. Model broad silhouettes with rounded, worn edges. Group foliage into a few distinct masses, leaving exposed earth and worn routes around the player. Use quiet material variation and warm directional light. Reserve bright, saturated accents for the objectives. For Duck Net these are the yellow ducks against jade water, with ochre soil, blue-grey slate and moss around the falls.

## Duck Net

In production. The level JSON supplies bank, bed, weir, pool, boulder and basket coordinates. The user requested parallel concept, game target and Blender production for all four games.

## Parallel scene builds

Each game has both an ideal image and its simplified game target under its own directory in `assets/`. Each authoring script starts from an empty Blender scene, publishes GLBs with signed FVX geometry and writes the metre-space placements that its game camera uses. The source stills and the A/B passes are in `~/code/me/fluid-scratch/games/scenes/<game>/`.

| Game | Editable source | Authored scene and play geometry |
| --- | --- | --- |
| Duck Net | `assets/duck-net/woodland-brook.blend` | Three levels, 19 baked assets. Continuous creek bed, separate water-worn courses and moss cushions, alder roots, bracken, white bell flowers, copper leaves and a hollow woven basket. The actual game owns the net, racing ducks and falling water. |
| Canal Digger | `assets/canal-digger/kitchen-garden.blend` | Three levels, 22 baked assets. Kitchen-garden terraces, split stone spring, woven fence, tied trellises, cabbages, squash, wheel and boat. The spring and crop beds are placed from each level’s markers. |
| Dam Keeper | `assets/dam-keeper/bracken-weir.blend` | One playable level, 15 baked assets. Masonry dam, buttresses, miniature limewashed cottages, aged roofs, meadow, alder and hessian sandbag. The dam finish follows the gameplay owner’s shared cuttable boundary. |
| Broadside | `assets/broadside/lantern-cove.blend` | One playable level, 16 baked assets. Rock and moss shoreline, slipped timber jetty, wooded path and coral-capped daymark around the original ships. |

The FVX header inside each of the 72 volumes matches its published metadata. The normal editor path cut a Duck Net bank stone in each level, a Canal Digger cabbage, a Dam Keeper cottage roof and a Broadside jetty board. The untouched comparison surfaces and the saved cuts retained their geometry. Canal Digger and Dam Keeper now use their authored terrain finishes on the live collision prefixes (75fd0905). The game-owner regression exercises the simultaneous mesh and collision cuts. TypeScript, asset catalog validation and the full unit suite passed (2,152 passes). The play captures and frame timings are under review.
