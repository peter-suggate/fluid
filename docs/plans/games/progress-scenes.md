# Scenes progress

## Requests

- Lane G, the moving `garden-waterwheel`, `garden-boat` and `keeper-hessian-sandbag` assets are published in 22e2596f. Please attach them to their existing bodies. Captures currently show crossed paddles in Canal Digger 2 and six blocks at Bub’s feet in Dam Keeper.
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

The FVX header inside each of the 72 volumes matches its published metadata. The normal editor path cut a Duck Net bank stone in each level, a Canal Digger cabbage, a Dam Keeper cottage roof and a Broadside jetty board. The untouched comparison surfaces and the saved cuts retained their geometry. Canal Digger and Dam Keeper now use their authored terrain finishes on the live collision prefixes (75fd0905). The game-owner regression exercises the simultaneous mesh and collision cuts. TypeScript, asset catalog validation and the full unit suite passed (2,152 passes). The play captures and frame timings are under review.

## Revisions from the first game-camera comparison

- Duck Net’s first frame lost most of the folded leaves and the white foreground flowers. The second bake uses thicker leaf sections, closed bell flowers, grounded root forks and warmer streaked alder bark. The water look uses stronger red absorption in the shallow channel.
- Canal Digger’s repeated soil joint was 13 mm deep. A continuous editable mesh brings variation across the same transect down to 2.3 mm. The adjacent old ditch remains 97–98 mm deep. The bean and flower silhouettes received thicker folds.
- Dam Keeper’s meadow is a single closed mesh. The minimum upward normal at 22 points along the old joints improved from 0.378 to 0.997. The second play-camera frame shows the masonry, flowered verge and uninterrupted soil around Bub. A game-owned 10 cm step still leads up to the cottages.
- Broadside’s launch has lower thyme cushions, planted far corners and a jade water look with more extinction through the 1.25 m basin. The real steering bodies and their shared hull edit path remain under lane B.
