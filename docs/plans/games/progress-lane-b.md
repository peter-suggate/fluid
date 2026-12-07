# Lane B progress: Broadside

## GPU resume list (after the reboot; one short exclusive run each, then `/usr/bin/log show` for 00000206)

1. **Guarded control run:** paddleboats, 60 steps, `tools/gpu/fluid-gpu-run.sh timing`. It must come back rc 0 with no
   aborts before any other result counts.
2. **Couple fix:** `git apply ~/code/me/fluid-scratch/games/broadside/couple/shut-cell-rule.patch`. Then run the
   bodies-shapes, pressure-inside and pressure-rows GPU tests (the skipped 11), the intact gate (rest height 0.5413 m)
   and the holed founder gate. Commit only if all of them pass.
3. **The galleon in the GPU path:** `lib/core/sampled-body.ts` geometry into the rigid raster and the fluid boundary
   (the body-frame SDF: the `distance` field for the fluid, `surfaceDistance` for the raster). Then swap Broadside's box
   hull for the galleon.
4. **Arena:** pools authored, captures taken (2026-12-06). 60 fps is engine-bound (below).
5. **Sails:** authored, unattached until a one-patch document costs a few ms a step (below).

## 2026-12-06 evening: can a holed galleon founder?

- Probe (`galleon-flood.test.ts` on snapshot `fluid-scratch/games/broadside/sink/repo16`, holed run 600 steps, check
  mode, contended). Shell = the inward wall every hull wall gets; density re-derived so each floats at its authored
  waterline.

  | shell | intact (rest 0.9626) | holed after 10 s |
  | --- | --- | --- |
  | 0.15 m (current) | 0.96-0.97, dry | floods fully in about 9 s, settles at 0.73 (fully flooded prediction 0.76) |
  | 0.10 m | sinks to the floor by 2 s: leaks | floor |
  | 0.075 m | sinks to the floor by 1 s: leaks | floor |

- Walls under one fluid cell leak at h = 12.5 cm, so the shell stays at 0.15 m (1.2 h). At 0.15 m the oak alone
  displaces more than the ship weighs below the founder line (solid below body y 0.58 is about 1.45 m^3 against
  911 kg), so a fully flooded galleon wallows with its deck about 11 cm above the sea and does not sink.
- Options sent to the coordinator: (1) laden ships, about 1500 kg with dense stores, riding 17 cm deeper (a look
  change, Codex sign-off); (2) a "waterlogged" loss rule (deck within about 0.12 m of the sea, or capsized);
  (3) finer resolution at the ships (engine work). Lane B recommends (2).
- **Decided by the user (via the coordinator, 2026-12-06): laden ships and a waterlogged rule, both.**
  - Laden: the bilge below asset height -2.5 m (the lowest 0.248 m^3 of solid) carries the stores (pig-iron and stone
    ballast, shot) at a mean 4458 kg/m^3: `GALLEON.spec.ballast.factor` 8 → 17.08 on 261 kg/m^3 oak. It is mass in
    the body (the geometry's mass, inertia and Box3D proxies), not a force. 911 → 1500 kg; the stores add about
    590 kg over the oak they replace.
  - The centre of mass drops 0.1055 m, so every body-frame figure in `GALLEON` is now an asset-frame figure less
    `GALLEON.centerOfMass_m` (the test asserts that against the geometry).
  - Intact: the balance waterline is body y 0.3323 (asset 0.189), 0.19 m below the authored one; freeboard 0.153 m.
    Fully flooded (computed): the solid holds the ship with its deck 0.24 m under, so it founders.
  - Loss rule: founders (deck 0.2 m under), capsizes (past `capsize_deg`), or waterlogged (hold at least half full
    and deck within `waterlogged_m` = 0.12 m of the sea, for 1 s). The hold condition keeps an intact ship bobbing in
    its 0.153 m of freeboard from tripping it.
  - The probe tank's water is now the arena's 1.25 m, so a flooded laden ship goes under clear of the floor.
  - Look check requested from Codex in progress-scenes.md (riding depth).
  - **Measured (GPU, check mode, contended; snapshot `fluid-scratch/games/broadside/sink/repo17`):**
    - Probe, 1.25 m tank: the intact laden galleon settles at y 0.896 against the balance 0.918 (2.1 cm low, the
      half-cell bias), **freeboard 0.131 m**. Holed: the deck reaches the sea at 3.5 s and crosses the founder line
      (0.195 m under) at **7.0-7.2 s**; it hangs 0.21-0.24 m under (computed 0.24). `galleon-flood.test.ts` 3/3.
    - Arena, 1800 ticks each, both galleons intact throughout (neither plan's shots flooded a hold):
      - sailing and wheeling, no shots: **minimum freeboard 0.117 m**, heel at most 4.1 deg, hold meter at most 50 L;
      - the same with a broadside every 4.5 s: **minimum freeboard 0.075 m** (wakes and splashes), hold at most 50 L.
    - So freeboard alone cannot separate an intact ship from a waterlogged one: an intact ship dips below 0.12 m.
      The hold can: at most 50 L of 420 intact (the meter rounds to 50 L, so the raw reading was under 75 L), against
      the rule's 210 L, a margin of at least 135 L. The rule therefore keys on flooded volume (hold half full) and
      uses the 0.12 m deck band only to say the flooded ship is down by the head, held 1 s.
    - Mass kept at 1500 kg: at 1450 kg (freeboard about 0.17 m computed) a fully flooded ship would hang about
      0.19 m under, short of the founder line, so it would only ever end by the waterlogged rule.
    - Pools re-authored: the deeper hulls' fine band raised the particle peak to 30 765 (23 470 unladen). The first
      played round latched FAIL PARTICLES at its start against the old 29 338. `BROADSIDE_POOLS.particles` is now
      38 460; f 390, c 24, k 98 are inside the old caps.
    - Step p50 12.6-12.7 ms with the laden ships (contended).
    - Open: neither scripted plan lands a shot on the other ship (they sail apart), so the arena has not yet shown a
      shot-to-founder round end to end. The probe covers the physics and the unit tests cover the rule.

## After the reboot (2026-12-05, from 18:35)

- **1. Control: valid.** Paddleboats, 60 steps, brick engine, `fluid-gpu-run.sh timing`
  (`fluid-scratch/games/broadside/control.mts`; it needs `WEBGPU_NODE_MODULE=$PWD/node_modules/webgpu/index.js`):
  rc 0, 1951 ms, healthy, no Metal aborts. Before the reboot the same run was fake-fast at 514 ms with 114 aborts.
- **2. Couple fix: landed.** The shut-cell rule, applied as one consistent change:
  - the rows: a face into a body's shut cell is closed (`poBodyShut`), so the RHS takes `cap*W`;
  - couple: `pbFaceBlocked` gives a closed face to the body, with the exact transpose.

  The GPU parity set passes 17/17: bodies-shapes, pressure-inside and pressure-rows. The R7 bitwise check now has
  ~240 pairs off the rule (2361 masked), so its coverage floor went from 500 to 200; the masked pairs are held by the
  Float64 mirror test.

  The gates pass (h = 5 cm, `hull-flood.test.ts`):
  - intact: settles at y 0.554 against hydrostatic 0.5412 (+13 mm, about the half-cell sampling bias the mirror
    shows);
  - holed: responds at once, no more 2.2 s delay. It lists 7.8° toward the breach by 1.7 s, sinks steadily, and is at
    y 0.328 at 5 s.

  Paddleboats with the patch: rc 0, healthy. `check:types` passes, and `test:unit` passes 2139 with 0 failures.
- **3. Galleon on the GPU path: done.** Shape b928bae3, raster 1f4ae988, Broadside swap **428ca1c8**. Shape `sampled-volume` (code 6,
  render tag 13). Brick fluid boundary reads the packed distance grid; the three rasters draw `surfaceDistance`; host
  mass, Box3D proxy, envelope, picking. Plane contact fixed for every shape: the reach is support(-n). Hand-over
  note: side-session-notes `lane-b-galleon-gpu.md`.
  - Gates, run on HEAD plus the 35 files: types clean; unit tests 2151 pass, 0 fail. GPU: fluid vs CPU worst 5.5e-7,
    raster 0 disagreements, raster cut 0 changed outside the cut; rigid motor, assembly, cut, rounded-plate and
    raster-capacity tests pass; box-hull gates pass; paddleboats healthy.
  - R6 contact parity is now a tolerance, not bitwise. Any sampled branch in `pbBodyDistance` changes how the
    closed-form distance compiles (bisected), and the 1/100-cell gradient amplifies that: at most 1.6e-4 cell and
    4.1e-3 m/s. The bound is 1e-3 cell and 1 cm/s.
  - Galleon probe (`galleon-flood.test.ts`, h 12.5 cm, landed with the swap): intact rests at 0.9626 ±1.5 cm,
    under 1.3°. Holed floods and settles about 10 cm lower, rolling up to 4.7°.
    - It cannot sink: the oak alone displaces 1753 kg against 911 kg. Whether it should sink is a scene-owner
      decision.
    - It holds no steady list: the hold is one full-beam compartment, so the floodwater lies level.
  - Swap held: the two-galleon arena runs a 229 ms frame p50 (draw 81, step 66) against 24 ms with box hulls.
    Attribution is next (raster steps per ray, Box3D proxy cost on the CPU, fluid sampling, host).
  - **Galleon cost attributed** (side-session-notes `lane-b-galleon-cost.md`).
    - Host CPU: 130 of the 145 ms host time was O(grid) mass and displacement recomputed several times a tick. Fixed in **3923d6cf** with caches per cut set: host 0.2 ms, frame about 55 ms.
    - Draw: the sampled raster adds about 41 ms of GPU (65.6 ms against 24.4 ms with the galleons drawn as boxes). Causes: distance reads in empty bricks, 36-read bisection per hit, nearest-hit refinement in visibility passes, and re-tracing across passes. Raster redesign in progress.
    - Fluid side: about 1 ms over the box hulls. Box3D: 0.07 ms.
  - **Raster redesign landed (1f4ae988).** Draw over box hulls went from +41.7 ms to +7.7 ms.
    - Empty bricks cost one index texel each (exact: an empty brick reads +band, and cuts only raise it).
    - Illinois regula falsi replaces the 30-step bisection (about 3.3 reads per hit, to 1e-3 asset cell).
    - Any-hit and distance-only entries for visibility callers. Every trace is bounded by its caller's limit.
    - The primary raster discards the proxy's back faces before tracing.
    - Draw GPU pass sum 66.1 → 32.1 ms (box hulls 24.4); draw wall 40.5 → 21.4 ms. Oracle parity 0/2304 pixels; the cut opens 93 pixels with 0 changed outside it.
    - Hand-over note: `lane-b-raster.md`. Left open: about a third of steps are in occupied bricks outside the band (needs an all-out-of-band bit, changed in the CPU oracle and the GPU together); a depth-only proxy prepass (in lane G's dry-scene file); and the 6-read normal.
  - **Swap landed (428ca1c8)** after re-verifying on HEAD 1f4ae988: types clean; unit 2166 pass, 1 fail (the editor lane's pen-tool golden); GPU 8/8, intact and holed probes as above.
    - Galleon arena frame p50: host 12.6 + draw 21.4 ≈ 34 ms against 29 ms with box hulls. The step is unchanged (12.2 against 12.3 ms).
    - The 16.7 ms floor is engine-wide (step/draw overlap, fixed step cost) and with the coordinator.
- **4. Arena fine band: landed (f4e9efd8).** A tile is held only where the body
  mark reaches it, not by the stamp's loose brick bound, and no body holds a dry tile outside the band.
  - Box arena: h tiles 2108 → 547, step p50 15.2 → 13.4 ms, whole frame 24.0 → 23.9 ms (draw 8–10 ms).
  - Hand-over note: `lane-b-arena-fineband.md`.
  - The frame remains over budget, with about 12 ms of the step from the two box hulls' body kernels (bodyCouple,
    bodyStamp, pmgBody, lcRetireLong) against 2.9 ms without bodies.

## 2026-12-06: keys, the arena's walls, sails, finish

- **Keys (1fa4b178).** Fire acts on the cannon behaviour; the sail steps one level per press.
- **Raw-scene lid (36d783cd).** Opening the top now takes the empty scene's lid away (`solidVoxelShellForScene` after
  the top change). This fixes `createBroadsideScene` on its own, **not the app**. The app's garden environment strips
  every container-material fill ("the garden's terrain is the vessel", `scene-definition.ts`), so in the app
  Broadside, like Dam, Canal and Duck Net, has no static solid and no Box3D static collider at all.
- **Root cause of ships leaving the tank.** The fluid and the GPU rigid kernel bound the domain by the container
  planes (`containerMirrorPlanes`; the kernel skips them only for free space). Box3D had no such walls, so its bodies
  crossed planes the water could not.
- **Fix: Box3D container walls, landed 11300c2a** (`world.ts`, helper `containerWallPlanes` in `rigid-assembly-contact.ts`).
  - Interpretation, for the user: **container planes are the domain bound, outside the AGENTS.md cut contract.** No
    edit opens them for the fluid, and the kernel already applies them. Box3D walls give parity, not a duplicate
    collision mesh. The coordinator approved this and will raise it with the user.
  - The planes come from the same source as the kernel's (`containerMirrorPlanes`): walls "none" and free space get
    none, and any other walls kind throws.
  - Static boxes 2 m thick, outside the planes only, tiled at no more than 40 m. Box3D loses contacts elsewhere once a
    shape is about 100 m across (bisected: a ball's support was lost 25 cm early).
  - Rebuilt when `updateSolids` sees a container change.
  - Regressions in `container-walls.test.ts`:
    - planes equal the kernel's for a garden scene and a plain one;
    - a body driven at each side stops, and it rests on the floor;
    - a body flush against a wall at t=0 is not pushed;
    - a closed lid stops a rising body, and closing the top rebuilds the walls;
    - "none" lets it pass;
    - boxes cover their faces, and none overlaps the interior.
  - Two tests rewritten to keep their intent:
    - runtime crate hole: the dug support is a platform inside the container, and the crate falls more than a cell
      into it;
    - paddleboat basin cut: no compiled shape is left in the cut, and the ray meets the container plane at z 2.4
      within 1e-6.
  - Rounds on HEAD + walls, timing mode, rc 0, 0 GPU errors. Other lanes' runs overlapped, so timings are contended.

    | Round | Before (lane G baseline) | With walls |
    | --- | --- | --- |
    | Dam `damThrow` | lost 25, leaks 1/4, step 11.79 ms | lost 50, leaks 3/4, step 11.63 ms; bags stay put |
    | Canal 2 `canal2u` | won 250 at T 1396, step 11.71 ms | won 250 at T 1381, wheel 4/4 s, step 11.61 ms |
    | Canal 3 `canal3d` (boat) | won 200 at T 2164, step 10.42 ms | won 200 at T 1410 (docked), step 9.54 ms |

    The damThrow plan loses on both; it is not a winning plan.
- **Sails, landed unattached in 270336c6.**
  - First failure: "Cloth solid band 0.105 m must be at least sqrt(3) cells" on the 0.125 m lattice. Lane N fixed it in
    db79cb62 (band = the larger of the two lower bounds).
  - Second failure: `contact failed: solidBounds` at about tick 234. The courses' heads hang at 3.05 m, but the
    domain was 2.5 m tall, and cloth must stay inside the container lattice its field covers.
  - Fix: the arena is now 3.5 m tall (28 cells; the waterline is unchanged and the solver lattice was already padded
    to 64). The sails test now pins every vertex inside the domain. The scene owner must sign off on the height.
  - Played round with sails, HEAD db79cb62 + walls + sails, timing mode, 900 ticks, rc 0
    (`fluid-scratch/games/broadside/land-sails3/`):
    - step p50 28.3 ms against about 12.1 without sails; frame p50 51 ms against about 34;
    - peaks f 390, c 24, particles 23,470, b 0, k 100;
    - the ships stay in the cove, and the courses hang from the yards (t470.png).
  - **Not live (coordinator, 2026-12-06).** Each one-patch document (240 vertices) costs about 8 ms a step, and lane
    N's fused round, which was to cut that, is a no-go (38a5399a). `sails.ts` and its test land; `scene.cloth` stays
    unset.
    - The wiring line, in `createBroadsideScene`: `scene.cloth = broadsideSailDocuments(scene);`.
    - Cost gate for wiring them: a one-patch document at a few ms a step, so the played round's step stays near 12 ms.
- **Per-part finish: landed 28ae1c79** (subagent, side-session-notes `lane-b-finish.md`). Bodies shade with the
  scenery's per-part finish, verified on HEAD 6d4fec29: GPU 13/13 (parity 20,126 of 20,126 pixels within 2/255; the
  cut wall shows the palette), types clean, unit 2175/0.
  - No new binding: it reads the rigid raster tables and the existing atlas binding 28.
  - Lane G confirmed its retained-frame re-shade covers a still body's finish change: an atlas republish rebuilds the
    bind group, and the body's own rect is redrawn every frame.
  - Left open: `webgpu-rigid-raymarch.ts`, the fluid-only path, still draws a single body colour.
- **4. Arena pools and frame.** `BROADSIDE_POOLS` = measured peaks + 25%: f 488, c 30, b 4, k 125, particles 29,338.
  - Peaks, 3.5 m cove with walls: f 390, c 24, k 100 (the two hulls' cut bricks), about 23k particles, no BULK16
    record.
  - Final round on HEAD 28ae1c79 + pools: timing mode, 1200 ticks, rc 0, no pool failure, every peak under its cap.
    Step p50 12.4 ms, frame p50 37.5 ms (contended).
  - Captures: `fluid-scratch/games/broadside/arena-final/shots/` (t300, t700, t1150).
  - 60 fps is not reached. The step floor and the draw (moving bodies re-render the whole set, per lane G) are
    engine-wide and with the coordinator.
  - The asset shim reads the snapshot's own `public/` (`galleon-cost/fetch-public-root.mts`, `PUBLIC_ROOT`), because
    the scenes agent is rebuilding the cove assets in the working tree.
- **Waiting on the scene owner (Codex),** via progress-scenes.md Requests: sign-off on the 3.5 m arena and the Canal 3
  gameplay shift from the walls.
- **Mistake, caught:** one unit run inherited `WEBGPU_NODE_MODULE` and ran GPU tests outside the runner. I stopped it;
  `log show` found no Metal aborts. Unit runs now use `env -u WEBGPU_NODE_MODULE`.
- **5. Galleon water optics: exact early-out landed.** The composite's water-optics pass (`fragmentMain`) cost 5.44 ms on
  Broadside against 1.05 ms with the galleons hidden. Nearly all of that is `nearestRigidBefore` on the camera ray: the
  sampled-volume march through each galleon's keel-to-masthead grid box.
  - The fix, in `webgpu-water-pipeline.ts`: return the dry pixel before the march when the dry depth is in front of the
    water by more than the contact refine can move `frontDepth` (it stays within 1.35 cells). Both later branches then
    return the same `finish(scene.rgb,ndc)`, so the image cannot change.
  - Gate: same state drawn with the old and new composite (`fluid-scratch/games/broadside/frame-split/gate.sh`,
    `optics-gate.mts`, snapshot repo10). Broadside ticks 60/150/240/330 (hulls through the surface, galleons seen
    through the water) and Dam tick 120 (Bub and sandbags): 0 differing pixels in each. The double-draw self-check
    also gives 0.
  - Broadside optics, back to back on sub-seamed snapshots: 5.24 ms before, 4.33 ms after (about 0.9 ms).
  - No regression elsewhere (200 ticks each, timing mode): Dam 0.79 → 0.66 ms, Canal 2 0.13 → 0.07 ms.
  - Not taken: a 3-cell camera-ray window gives 3.74 ms. It is not provably exact (the dry raster's ray differs from
    the composite's at silhouettes), so it was skipped. The refracted ray's geometric bound (water exit, container)
    does not cut the galleon boxes, and that call costs about 1 ms. The remaining cost is rays near the waterline.
- **6. Frame budget with lane G (2026-12-06).** Split: lane G owns the render passes, lane B owns the step and the
  sails. One queue runs both, so the frame floor is their GPU sum; pipelining hides only CPU gaps.
  - Step attribution, uncontended, kernel timer (`frame-split/game-probe.mts` KPROF): **11.8 ms with ships, 2.6 ms
    without**. A 9 x 6.75 m sea (56% of the area) does not change it, so the galleons' activity drives the step, not
    the sea area. The camera reframe helps the render only.
  - By family, with ships: pressure 4.0 (MGPCG 1.25 ms + about 1.1 ms an iteration, 2.5 iterations), bodies 2.1,
    level set 1.3, velocity 1.1, census 0.9, particles 0.5, present 0.4. 378 dispatches over 180 kernel kinds, a flat,
    latency-bound profile.
  - **Exact body savings, this commit:** `bodyCouple` at 512 lanes (it was 128), and `pbCoupleBody` skips the area
    when the pressure is 0 and the fraction when the wet weight is 0 (0 times either is 0). Per step:

    | kernel (ms) | before | 512 lanes | + skips |
    | --- | --- | --- | --- |
    | bodyCouple | 0.78 | 0.66 | 0.43 |
    | pmgBodyJ | 0.40 | 0.42 | 0.37 |
    | bodyStamp | 0.69 | 0.68 | 0.62 |

    Bodies 2.14 → about 1.64 ms; step 11.57 → 10.79 ms. GPU parity 23/23 (bodies-shapes, pressure-monolithic,
    pressure-inside, pressure-rows). The R7 couple parity test now treats -0 and +0 as one word: a zero-pressure
    cell's reaction is +0 where `0 * area` gave -0, and `pbFixed` takes both to 0.
  - **The 6 ms step is not reachable in-lane.** The engine's active-scene floor is about 10 ms, and 10 + 9 ms of
    render is over 16.7. Lane G agrees. The decision is the coordinator's: an engine step-floor project, or Broadside
    below 60 fps.
  - **Sails at 1 ms or less are not reachable on lane N's solver** (6-12 ms a document whatever its size: about 550
    mostly empty detection launches, and PCG capped at 40 iterations). Options for the coordinator: rigid sails
    (0 ms) or engine work in lane N.
  - Camera request filed for the scene owner in progress-scenes.md (reframe on the ships and shore with under half
    the frame water; optionally a smaller sea or land in the far water). It is for the render budget.
  - Further exact body savings left (about 0.5 ms): share stamp samples in workgroup memory (neighbour cells are
    recomputed 3 times), reuse pmgBodyJ's quantized area in bodyCouple, workgroup-shared `pbShut` bits in couple.
  - Health on 6a9421c1 (snapshot, check mode, contended, 400 ticks): Broadside rc 0, 0 GPU errors, ready, step p50 11.9 ms;
    Dam rc 0, 0 GPU errors, ready, step p50 10.6 ms.
  - **Decided by the user (via the coordinator, 2026-12-06):**
    1. Broadside ships below 60 fps, at about 19 ms a frame (about 50 fps). No engine-wide step project. Cheap exact
       savings such as the body item above are kept if simple; the 6 ms step is no longer chased.
    2. Sails wait on cloth engine work: lane N cuts the cloth solver's fixed cost so tearing cloth sails fit. The sails
       stay authored and unattached until lane N reports a cost lane B accepts; then `scene.cloth` is wired.

## Galleon as a sampled-volume rigid shape (CPU side, 2026-12-05)

- **What it is.** `lib/core/sampled-body.ts` builds the body from the FVX asset (`sailing-galleon`, toy scale 0.1),
  with sails, rope and pennant excluded. Two fields share the same body-local box cuts:
  - `surfaceDistance`, the authored surface, which picking and the raster read;
  - `distance`, the collision body: the surface plus a 0.15 m inward shell that grows from the closed-hull envelope,
    so the hold stays hollow.
- **What it provides.** Mass and inertia (ballast below asset y −2.5 m at 8x density), raycasts (body frame and world),
  and Box3D proxy boxes (94 boxes at block 8, mass within 0.1%).
- **Numbers at density 261 kg/m³.**
  - Solid volume is 1.75 m³ and envelope volume 2.60 m³. Mass is 911 kg.
  - It floats with the authored waterline 0.04 m above the centre of mass. GM is +0.108 m, so it is stable. Without
    ballast GM is −0.156 m and it capsizes.
- **Tests.** `lib/core/sampled-body.test.ts` covers the AGENTS.md regressions, CPU only:
  - closed hull and wall thickness;
  - nearest-surface picking, with the shell inside the hull;
  - a local cut opens the surface, the collision body and the envelope, and nothing outside the cut changes;
  - save, load and undo;
  - centre of mass and proxy mass;
  - explicit failures for unknown assets and malformed specs.
- **Not wired yet.** It is not in `RigidBodyDescription` or the scenes. That waits on the GPU path (resume item 3),
  and on `lib/core/model.ts` being free of other lanes' uncommitted edits.

## Art pass (parked for the scenes agent)

- Nothing was started. `tools/blender/broadside.py` does not exist. Per the user, the scenes agent owns the setting,
  sky, lighting and camera framing.
- **The seam.** It has landed with output identical to HEAD (scene and definition hash checked).
  - `lib/games/broadside/look.ts` (`applyBroadsideLook`, `broadsidePresentation`) and
    `tools/blender/broadside_scenery.py` belong to the scenes agent.
  - The gameplay geometry stays with lane B: `lib/games/broadside/arena.ts` (`ARENA`) and the ship poses in `index.ts`.
  - The galleon's geometry and its bake as a moving body stay with lane B. Appearance requests (paint, wear, scale)
    come through the scenes agent's progress file.

## Blockers and notes for other lanes (read first)

- **2026-12-05 17:35, GPU driver degraded machine-wide: needs a full reboot (the user).** Control runs of the
  paddleboats scene (60 steps, brick engine, `tools/gpu/fluid-gpu-run.sh timing`) abort in every tree:
  - the shared working tree: 114 aborts, rc 77;
  - a clean `git archive` of HEAD a300533e: 114 aborts;
  - a clean archive of 8c8ae07d, from before any games commit: 107 aborts.

  All of them report Internal Error 00000206 and come back "healthy" and fake-fast (about 520 ms for 60 steps). A
  system process, `mediaanalysisd`, hit the same 00000206 at 13:01 and 13:39, before any lane's run that afternoon.
  Uptime is 11 days. So no code commit is the suspect: the GPU stack is in a bad state. Every GPU result since about
  13:00 is invalid.

## pbCoupleBody traction band: root cause (fixed 2026-12-05 by the shut-cell rule, GPU-verified)

The defect is not in the couple alone. The RHS row has it too, and the two are consistent with each other:
- **Setup.** A hull bottom sits a little above the face between liquid cell c and the cell above it, q. q is body-closed:
  FRAC ≤ 1e-5 from its ±0.4h corner samples. The aperture of the face itself, `pbStampFace` (samples on the face
  plane), is about 1.
- **RHS row** (`npBandFace`, `pressure-rows.wgsl.ts:68`).
  - It is called with liquid c, `qIsOpen` false and `n.wet` false, so `acrossShut` takes the `npPairTheta` branch: the
    face is treated as a liquid–air Dirichlet face, with fraction about 1.
  - The moving-wall term `sign*(cap - A)*W` (`pressure-composite.wgsl.ts:832`) is therefore about 0. The fluid sees an
    air gap under the hull, not a moving wall.
- **Couple.** The area difference falls in q, where p = 0 (q is closed). So the couple is the transpose of a row that
  has no wall there, which is why the two are consistent.
- **Fix: both together, on one effective aperture `A_eff`.**
  - `A_eff = 0` for a face into a cell that is shut by a body or static solid. That face becomes a wall (Neumann). Its
    moving-wall term is `cap*W`.
  - Otherwise `A_eff = AP`.
  - The couple becomes per face: `p_c * sign*(cap_c - A_eff)*area*e_a`, attributed to the body that owns the face's W
    samples, with the torque arm at the face centre. That is the exact transpose of the RHS term. R7 changes to match.
  - Neither rule moves faces off grid lines.
- Waiting on the reboot: the intact (0.5413 m) and holed gates need the GPU.

- **GPU invalid since about 16:58 on 2026-12-05.** Lane B's GPU runs came back with Metal command-buffer aborts
  (Internal Error 00000206; runner rc 77): 33 after a POOL_C latch, then 502 and 499 from the first step. The canary
  passed each time. Per the lane rule, lane B stopped all GPU work after these runs. One candidate cause is lane B's
  own probe pools (`c: 96`; the first abort-from-step-1 run was the first with it), so the pools are back at `c: 32`.
  Lane N's `net-coupling.test.ts` ran over the same window. Treat GPU results from that window as suspect until a clean
  canary-plus-probe run, and reboot if aborts persist.
- **Shared contract additions (backward compatible):**
  - `BodyRecipe.cuts` (`lib/interaction/runtime/physics.ts`): a hull is a box minus body-local cuts. The fluid and the
    renderer see the cut box. `colliders`, when given, are Box3D's mass and contact only. `shapeDescription` passes the
    cuts, and `fluidBodyParts` returns the root (never the walls) for a hull.
  - Host capability `body-cut` (`lib/interaction/runtime/capabilities.ts`), always offered beside `box3d`. Its command
    is `shot {origin_m, velocity_m_s, radius_m, flight_s, surface_y_m?, exclude?}`. The host flies the ballistic arc
    against Box3D shapes (`Box3DWorld.shoot`) and stops at the water or the first body. When that body is a hull, it
    appends a body-local cube cut there. Results arrive as `observations["body-cut"]` on the shooter's next tick.
  - `hostCapabilities()` now lists `body-cut` second. Lane G's `kit.test.ts` expectation was updated by one word.
  - Game scene definitions must stay plain objects: calling `defineScene` inside a bundle module is an import cycle
    (`scenes.ts` → registry → bundle). Lane B hit this; `scenes.ts` already wraps `gameScenes`.
  - `initialBodyEnvelopeDistance` (`lib/core/initial-liquid-lattice.ts`): a free (non-static) body with cuts displaces
    the t = 0 liquid with its whole uncut box, so a hold starts dry. Static cut bodies are unchanged.
  - `cutBoxSurfaceHit` (`lib/core/rigid-cut-render.ts`), used by the raster, dry shading and water raymarch, and
    `intersectCutBox` (`lib/core/rounded-plate-ray.ts`, the CPU picking oracle): shape 1 (box) with cuts now draws
    and picks its cut surface.

## Design (cheapest correct path)

- **Hull:** a box minus its sealed hold, a body-local box cut (the shared cut path that rounded plates and spheres
  already use).
  - Mass: `cut-mass.ts` gives the exact shell mass and inertia for axis-aligned cuts (sampled for rotated ones).
    `initializeRigidBody` uses it.
  - In Box3D the hull is six wall boxes that partition the shell, so Box3D's mass equals the shell's exactly
    (unit-tested).
  - The fluid sees the cut box. Water meets the outer skin, and through a breach it reaches the hold.
- **Flooding is real coupling:** no scripted sink and no tuned force. The hold's water weighs on the hold floor through
  the pressure traction, and the shell is denser than water (1100 kg/m^3), so a flooded hull founders.
- **Cannons:** the `body-cut` capability. A shot is a ballistic arc, and the hull it lands on takes a 0.4 m cube cut
  about the hit. The fluid boundary (bodies-host `syncCuts`, live) and the drawn surface (`RigidCutRenderAtlas`, keyed
  by cuts) open together from the one description.

## Status

- **M1 (9c704314):**
  - Cut boxes as free hulls: mass, dry hold, render and picking.
  - Regressions: picking through a breach, the GPU raster against the oracle (pixels outside the cut are unchanged),
    shell mass and inertia, a dry hold inside a full tank.
- **M2:**
  - `lib/games/broadside/` as a GameBundle: `broadside.ship` (helm, cannon and hull behaviors), the arena scene
    `broadside` on the Games shelf, `body-cut`, and `BodyRecipe.cuts`.
  - Keys come from plugin config (`BROADSIDE_KEYS`): P1 uses A/D, W/S and Space; P2 uses the arrows and Enter. All
    actions are game-scoped, and the round card shows the legend.
  - Unit tests: `lib/games/broadside/verification/broadside.test.ts`, 5 tests. They cover planning and validation,
    both hulls reaching the fluid dry, wall mass equal to shell mass, the helm wrench (rudder lift goes as u^2 and is
    zero at rest), broadside aim, the founder rules, and a live Box3D shot that cuts the target hull and keeps its hold.
- **Arena:** 12 x 2.5 x 9 m at h = 12.5 cm (96 x 20 x 72 cells), sea 1.25 m deep. Hulls are 4 x 1.25 x 2 m with
  2-cell walls, draft 0.83 m. Pools use the engine's sizing rule until a peak is measured.

## Physics probe (`lib/games/broadside/verification/hull-flood.test.ts`, one box, one hole, h = 5 cm)

- Before the hull started at rest (pre-M1 engine runs, diag): intact y 0.548-0.550 against 0.5413 hydrostatic
  (+7-9 mm). The holed hull takes on water at about 0.03 m^3/s but does not respond for about 2.2 s, then sinks to the
  floor (y 0.27-0.30) by about step 190.
- **Open defect: the traction band.** The coupling's face fractions (`pbCoupleBody`, samples at ±0.35h) leave an
  upward or downward body face within about 0.1h of a cell face, next to a body-closed cell, unfelt. Water on the hold
  floor therefore has no weight until it is deep. That explains the 2.2 s delay.
  - Tried and reverted (`bodies-shapes.wgsl.ts` is back at HEAD): a couple-only rule, which was unstable because J no
    longer matched the RHS; couple plus AP; and AP only. Each destabilised the intact hull (AP only: y fell from 0.541
    to 0.350 in 30 steps).
  - Next: a consistent change to the J row and the moving-wall RHS together, or author hulls off the grid alignment
    (the probe's hold floor is grid-aligned).
- **GPU gate open:** the M1 probe run (hull at hydrostatic rest, dry hold) latched POOL_C at step 25 with `c: 32`. The
  next runs aborted (see blockers). No valid probe numbers yet.

## Not done yet

- 60 fps measurement of the arena, pools from the measured peak, and captures. These need a valid GPU.
- Galleon look: the hulls render as cut boxes. The galleon FVX is static scenery and has no moving-body render path.
- Sails are furled (no cloth). They wait for lane N's moving-pin cloth.
- `tools/blender/broadside.py` setting (sky, cove).
- Box3D's wall colliders do not open with a breach (cannonballs are not Box3D bodies, so only ship-ship contact sees
  this), and a breach does not reduce Box3D's mass (about 1% of the shell per hole).

## 2026-12-06: sail cost from lane N, and the tear request

- Lane N measured the two sail documents at about 6.5 ms of step each, 13 ms for the pair: step 29.1 → 42.0 ms on
  Broadside, 960×540, timing mode, contended at about 17% GPU. Detect and the one-workgroup PCG dominate.
  - The cost is fixed per document: about 520 dispatches each. Iteration counts are not where the time goes.
  - Lane N is cutting it exactly: direct early-return launches, the PCG body coupling, and redo slots (awaiting the
    coordinator's ruling).
- The sails stay authored but unattached until the pair costs ≤ about 3 ms. Keep two documents: one patch per dynamic
  body is limited to 256 vertices.
- Tear request sent to lane N: a cloth `cut` along the shot's flight path (`{ path_m, radius_m, document? }`, a swept
  sphere), cutting the current deformed positions and reporting what it cut on the next tick.
  - The body-cut shot is flown at fire time against Box3D, where cloth doesn't exist, so the host passes the arc's
    chords.
  - Up to six cuts can land in one tick; the batched rebuild should take under a frame.

## 2026-12-06: where Broadside's frame goes (lane G's xctrace, ee2ba7d8)

- GPU busy 30.9 ms per frame = step 11.4 ms (before 6a9421c1, so about 10.9 now) + render 19.4 ms (p50, 399 frames).
- Render is two halves of about 10 ms each:
  - water optics: composite 5.21, reflections 3.40, isosurface 1.43, interfaces 0.79 ms;
  - opaque scenery: mesh raster 4.05, dry lighting 2.85, AO/visibility 2.2, shade-history copy 1.15 ms.
  Without the imported meshes, render is 4.8 ms less. The projected app wall on HEAD is about 33 ms.
- So the step is about a third of the frame. Render belongs to lane G and Codex (look, camera); lane B does not
  touch the renderer's shade inputs. Lane G's camera-distance curve is pending.
- Camera-distance curve (lane G, ffaa3bed): render p50 at 11.25 / 9 / 7 / 5.5 m is 20.3 / 23.7 / 26.3 / 23.4 ms.
  A tighter frame costs more, because more of the picture is water and hull pixels, so reframing can't bring render to
  9 ms. That needs a lower cost per pixel (lane G's side). The step is 12.6-12.8 ms at every distance.
- 2026-12-07: the sail documents take `contactRedoRounds: 2` (lane N cc249eeb). It saves about 0.8 ms of detection
  per document-step, and a step with no contact conflict is bit-identical. Once the sails are attached, played rounds
  must keep the conflict and fail-safe counters on, and any fail-safe hit goes to the coordinator. Lane N is pricing
  a direct banded solve in place of the 40-iteration PCG next.

## 2026-12-07: decided by the user, Broadside at about 27 fps with sails (PLAN.md 5b14a64e)

- Broadside is accepted at about 37 ms per frame with cloth sails. The 3 ms sail-pair budget is retired: the sails go
  in at their batched cost, about 6-7 ms for the pair.
- Attach them (`scene.cloth = broadsideSailDocuments(scene)`) once both have landed and been verified against lane B's
  hull-cut tests (broadside.test.ts body-cut, sampled-body cut/save/undo):
  - lane N's batched launches for both documents;
  - lane N's C1 cloth contact field.
  As of 5b14a64e neither has landed.
- After attaching, measure the whole Broadside frame once in the app loop (pipelined mode) and record it. If it is
  well over 37 ms, report it to the coordinator rather than cutting physics.
- 2026-12-07, coordinator: keep the sails off, even after the C1 field lands. Lane N's batching (e749626a) measures
  the pair at 14.2 ms batched, not 6-7 ms: a game step of 35.3 ms with sails, about 55 ms a frame with the render.
  The coordinator is reconciling this with lane N and will take it to the user before the sails are attached.
- 2026-12-07, coordinator: the hold is lifted. Lane N's exclusive run at HEAD measures the Broadside frame at
  37.3 ms with batched sails, 36.3 ms with the floor stop, and 30.6 ms without sails. That matches the ~37 ms the
  user accepted; the 55 ms figure double-counted the render.
- The condition is back to the earlier one: attach once lane N's C1 contact field is on HEAD and passes the hull-cut
  tests, then measure the whole frame once in pipelined mode. As of 7e54035b the C1 field has not landed.
- 2026-12-07, lane N (7a915fa3): the sail cost is reconciled. Exclusive timing at HEAD, Broadside 960x540: step p50
  28.40 ms without sails, 34.93 ms with them batched (frame 37.30 ms), 33.97 ms with the floor stop (frame 36.25 ms,
  27.6 fps). The pair costs 6.5 ms, or 5.6 ms with the floor stop.
  - The sails now take `newton.stop: "floor"`. A step is converged once its residual is within f32's floor; the
    default tolerance is below f32's reach for the sails, so every step ran to the caps. From the same state it lands
    within 0.3 mm of the capped step, at a median of 3/2 Newton iterations.
  - The C1 field applies on HEAD but waits on coordinator rulings. Its patch brings a three-cut hull test into
    broadside.test.ts: shots over the rail keep the anchors, and the other ship's sails contact the cut hull.

## 2026-12-07: sails attached (batching e749626a + C1 field 3cbad6c6 on HEAD)

- `createBroadsideScene` sets `scene.cloth = broadsideSailDocuments(scene)`. Lane N's three-cut hull test passes
  (`broadside.test.ts`: shots over Kestrel's rail keep every anchor, and Jackdaw's sails contact the cut hull).
  Broadside tests 13/0, full unit run 2258 pass / 0 fail, types clean.
- Whole frame in the app loop, measured once: lane G's harness (`game-play.mts`, `PIPELINE=1`), plan broadside,
  900 ticks, timing mode, idle GPU before and after. Snapshots `fluid-scratch/games/broadside/sails-attach` (with
  sails) and `sails-off` (3cbad6c6), the same harness and plan:

  | | frame period p50 (p90) | advance p50 | particle peak | GPU memory peak (process tree) |
  |---|---|---|---|---|
  | no sails | 34.96 (37.79) ms | 33.06 ms | 30 767 | 3.13 GB |
  | sails | **40.15 (43.35) ms**, 24.9 fps | 38.14 ms | 30 767 | 4.39 GB |

  - The sails add 5.2 ms, as lane N priced (5.6 ms with the floor stop). The frame is 3 ms over the accepted ~37 ms
    because the base frame on this 900-tick plan is 35.0 ms, not the 30.6 ms of lane N's run. The late part of the
    round costs more: step 35 ms at tick 119, 39 ms at ticks 719-839.
  - Pools are unchanged by the sails (the same peaks, inside the caps). No GPU errors, no FAIL. Both ships' courses
    show in the final frame.
  - GPU memory peak rises by 1.26 GB with the sails, but that is the gauge's noise: it samples the whole machine's
    in-use memory once a second. Lane N counted live allocations (createBuffer/createTexture/destroy): 1267 MiB
    without the sails, 1370 MiB with them, **+103 MiB**:
    - a 32 MiB renderer shadow cache, which exists only with moving casters;
    - about 71 MiB of cloth batch pools: detector grid, pairs, solver state with both C1 fields, plus a spare slot so
      an edited document rebuilds without a hitch.
    Peak-sizing the pools would save at most about 45 MiB.
  - Reported to the coordinator rather than cutting physics.
- Why the frame grows over the round (coordinator, 2026-12-07), from data already recorded: **the render grows, not
  the step.**
  - In the pipelined harness, `stepMs` waits on the step's readback, which queues behind the previous frame's
    render. So it includes the render (lane N 7a915fa3 (b)).
  - The serial check-mode rounds of the same plan time the fluid and Box3D step alone (`sink/broadside`,
    `sink/sail`, laden ships, repo17). Their ships follow the same trajectory: Jackdaw at (2.37, -2.08) at tick 599
    and (3.14, -2.00) at tick 719, in both runs.
  - 120-tick medians of `stepMs`:

    | run | 60 | 180 | 300 | 420 | 540 | 660 | 780 |
    |---|---|---|---|---|---|---|---|
    | pipelined, no sails | 31.1 | 31.0 | 31.5 | 32.3 | 34.3 | 34.4 | 34.9 |
    | pipelined, sails | 35.9 | 36.1 | 36.6 | 38.6 | 40.2 | 39.7 | 38.8 |
    | serial step, broadside plan | 12.7 | 12.7 | 12.5 | 12.6 | 12.8 | 12.3 | 12.3 |
    | serial step, sail plan (no shots) | 12.5 | 12.4 | 12.3 | 12.6 | 12.6 | 12.9 | 12.7 |

    The serial step stays flat (to tick 1800). The growth is the render's.
  - Not flooding: no shot holed a hull in these rounds (holds 0-50 L). Not Box3D contacts: the ships sit at x ±3.15,
    z ±2.0, far from the 12 × 9 m cove's walls, and the serial step would show either.
  - From tick 420 the ships sail toward the camera. In the final frame Jackdaw's hull and sails fill the left third.
    That matches lane G's camera curve: render cost scales with the water and hull pixels in view. The lever is
    render cost per pixel, or a camera that keeps the ships farther off (Codex's camera, lane G's render).
  - Caveat: the serial runs are at an older HEAD (pre-C1, pre-b38d312e), and the ships' poses there are the same plan
    rather than the same bits. A single serial run at HEAD would confirm it if needed.

## 2026-12-07: a played round from hit to loss, end to end

- Why no scripted shot had ever hit: the guns sit 0.27 m over the sea and fired at -6 deg, so a 14 m/s shot fell
  into the sea short of about 3 m. The ships sail their lanes about 4.4 m apart.
- Box3D sweep on the CPU (`tools/games/broadside/aim.mts`, rebuilt in the repo 2026-12-07): Jackdaw abeam of Kestrel, three guns, height
  of the hit over the sea (w = into the sea short):

  | elevation | 2.5 m | 3 m | 3.5 m | 4 m | 4.4 m | 5 m |
  |---|---|---|---|---|---|---|
  | -6 deg | 0.07 | -0.03/w | w | w | w | w |
  | 0 deg | 0.22 | 0.18 | 0.12 | 0.06 | 0.00/w | w |
  | 2 deg | 0.27 | 0.25 | 0.21 | 0.16 | 0.11 | 0.02 |

- The default elevation is now 2 deg (`ship.ts` schema). Across 3.5-5 m the shot's 0.2 m cut straddles the sea;
  closer in, it holes the topsides. Regression: `broadside.test.ts` "cannons: at the schema's elevation a broadside
  across the sailing lanes holes the enemy below the waterline" (4.4 m apart, all three guns).
- Played round on the GPU (snapshot `hit-founder` = 48e77236 + ship.ts; plan broadside; check mode; 0 GPU errors;
  no FAIL):
  - Both ships fire abeam at tick 360 and both are holed.
  - Kestrel's hold reads 200 L at tick 479. At **tick 540 (3.0 s after the hit)** the round ends: "Kestrel is
    waterlogged and strikes her colours. Player 1 wins the broadside!"
  - Jackdaw was filling too; both holds read 420 L by tick 599.
  - The rule ended the round as specified. It fires about 3 s after a waterline breach, while the ship has settled
    only about 4 cm (y 0.896 to 0.858). The probe's holed ship takes about 7 s to founder. The hold box lies wholly
    below the sea, so it fills within seconds of a breach, and the deck band (0.12 m, against 0.131 m intact) is
    crossed by the first few centimetres of settling.
  - So the round ends reliably but before the ship visibly sinks. Holding the state longer (WATERLOGGED_S, now 1 s)
    or a lower deck band would show more of the sinking. That is a design call, put to the coordinator.
- Seen in the final frame, Codex's: Kestrel's lane passes under the wooden pier at the near left (x about -3.15,
  z about +2.0, projected through `cove.camera`), and its masts show through the planks.

## 2026-12-07: STOP. rc 78 on the "show the sinking" played round. All lane B GPU work stopped; never rerun it.

- Run: `fluid-scratch/games/broadside/sink-show.sh`, snapshot `sink-show` = 77bca73b + ship.ts/index.ts/test (held
  loss), check mode, plan broadside, 1800 ticks, snapshots at ticks 560/660/760/860. It exited **rc 78** (the runner's
  silent-abort guard) at tick 934, during the coordinator's disk-full (ENOSPC) pause. Its figures are not a result.
  - For the record only (invalid run): Jackdaw struck waterlogged, and the round ended at tick 843 with "Jackdaw is
    waterlogged and strikes her colours. Player 2 wins the broadside!" Jackdaw ended at y 0.448 against its rest of
    0.896.
- Per the lane brief, lane B runs no more GPU work until the coordinator or the user clears it. The held-loss code
  and its regression (CPU) are uncommitted in the working tree, waiting on that and on disk space.

## 2026-12-07: decided by the user, "show the sinking" (coordinator)

- The loss rule is unchanged. A ship strikes when it founders, capsizes or is waterlogged (deck within 0.12 m and a
  half-full hold for 1 s), and the strike decides the loser at once.
- New: the round's end, result screen and reset wait until the struck ship founders (deck past the founder line, or
  capsized) or `SINK_HOLD_S` = 7.2 s passes. 7.2 s is the probe's breach-to-founder time, and a ship strikes no earlier
  than its breach.
- During the hold, play stops: the hull emits `struck` (`{ entity, at_s, freeboard_m, message }`), wired to both ships'
  helms and cannons and to the other hull. The helms furl and the guns fall silent. If both ships strike on one tick,
  the lower deck loses (then the entity id, so both hulls agree).
  - A ship that strikes already foundered or capsized ends the round on the next tick, which leaves one tick for a
    tie.
- Regression: `broadside.test.ts` "the loss: decided when a ship strikes, play stops, the round ends when it founders
  or after SINK_HOLD_S, then resets". It covers the wiring, the strike at WATERLOGGED_S, the outcome at the cap or at
  the founder (with the message decided at the strike), the tie, the furled helm and silent guns, and the round's
  revert on Restart.
- Requests for Codex in progress-scenes.md: a framing that keeps the sinking ship in view (the camera is fixed), and
  Kestrel's masts through the pier.
- The rc 78 above: the coordinator found no GPU restart, timeout or hang in the system log for the last 3 hours, put
  it down to the disk filling, and cleared GPU work again (2026-12-07). The mid-sink round is rerun once at their
  request.

## 2026-12-07: lane B's tools rebuilt in the repo (fluid-scratch was lost)

- The disk-full cleanup removed all of `~/code/me/fluid-scratch`, and the user confirmed it is gone. The paths
  under `fluid-scratch/` cited above no longer exist; the figures recorded here stand.
- Rebuilt from this session's record into `tools/games/broadside/` (see its README). Scratch now holds outputs only.
  - `hull.mts`: hydrostatics on the CPU. It reproduces ballast factor 17.08, mass 1500 kg and freeboard 0.153 m.
  - `aim.mts`: the Box3D elevation sweep. It reproduces the 2 deg row: 0.21 / 0.11 / 0.02 m at 3.5 / 4.4 / 5 m.
  - `plans.mts`: none / sail / broadside plans for the shared play harness that lane G is rebuilding under
    `tools/games/`.
  - `round.sh` and `flood.sh`: GPU runs in a fresh `git archive` snapshot. Both stop on rc 76/77/78 and check
    the system log with `metal-aborts.sh`, which skips the log tool's own lines; those lines echo the search text
    and gave false hits.
- Lane G's harness landed in fb82850e (`tools/games/game-play.mts`); `round.sh` uses it unchanged.

## 2026-12-07: the mid-sink played round (show the sinking, on the GPU)

- Run: `TAG=mid-sink SHOTS=300,560,660,760,860 FINAL_SHOT=1 tools/games/broadside/round.sh`. Snapshot fb82850e, plan
  broadside, check mode. Result: rc 0, 0 GPU errors, 0 Metal aborts in the system log for the run's window, no FAIL.
- Both ships fire abeam at tick 360 and both are holed. Both holds read 150 L at tick 479 and 420 L (full) by tick 599.
- Jackdaw struck first. Helms and guns stopped, and the round was held while she sank. It ended at **tick 840** with
  "Jackdaw is waterlogged and strikes her colours. Player 2 wins the broadside!" That is 8 s after the hits, against
  3 s before the change.
- Ride height (body y; the intact rest is about 0.91):

  | tick | Jackdaw | Kestrel |
  |---|---|---|
  | 479 | 0.870 | 0.872 |
  | 599 | 0.845 | 0.853 |
  | 719 | 0.749 | 0.771 |
  | 839 | 0.573 | 0.668 |
  | end | 0.467 | 0.501 |

  Jackdaw settles 0.44 m in the hold, enough to see clearly. Its waist is awash in `final.png`. Kestrel, also holed,
  sinks almost as far.
- Pictures (play camera): `~/code/me/fluid-scratch/games/broadside/mid-sink/out/` (t300, t560, t660, t760, t860,
  final). Jackdaw sinks at the far right of the frame, in view. Kestrel's masts and bow pass through the pier at
  the near left in t760 and final: the regenerated picture for the pier request in `progress-scenes.md`.
- Step p50 was 20.4 ms and frame p50 46.7 ms. This was a check-mode run, not a timing figure.

## From lane N, 2026-12-08: entity body cuts (5326e96e6; shared contract change, coordinator-approved)

The editor now picks and cuts the entities' sampled-volume bodies through the shared geometry path (AGENTS.md). It
builds on your hull-cut path rather than forking it: the same body-local `SolidBoxCut` list (`description.cuts`) and
the same validator.
- **Contract (lib/interaction/contracts):** `EntityRecord.cuts?: EntityBodyCut[]`, with `EntityBodyCut` =
  `{ kind: 'box', center_m, halfExtents_m, orientation }` in the body's frame. It is optional and backward
  compatible: documents without it load unchanged.
- **Load:** `inspectDocument` fails explicitly on a non-array, an unknown kind, or a malformed box (bad extents or a
  non-unit quaternion).
- **Build:** `shapeDescription` merges the recipe's cuts and then the entity's into `description.cuts`.
  - An entity with cuts whose recipe has no `cuts` fails explicitly.
  - `BODY_CUT_CAPACITY` (32, runtime/physics.ts) caps the total. `HULL_CUT_CAPACITY` in box3d/world.ts is now the
    same constant.
- **Editor:**
  - `visibleToolSurface` picks interactive sampled-volume bodies, and its hit carries `entityId`.
  - `sceneWithSolidStroke` turns a square-nib clear that meets one into a box cut on its entity.
  - A round-nib (ellipsoid) stroke that meets a body fails with "takes box cuts only".
  - Core reaches the interaction layer through `registerInteractiveSurfaceBodies` (core/rigid-surface.ts), which
    `adapters/scene.ts` registers.
- **Regressions:** `lib/games/duck-net/verification/body-edit.test.ts`.
- **Broadside's galleons** are sampled-volume bodies with `cuts: []`, so the pen already picks them and its
  square-nib cuts persist on the galleon's entity.
- **Played rounds never write cuts** (your point 1). The controller's "Game edit" and "Broadside impact" publish
  with `{ bodies: 'pass' }`, so impacts leave the bodies to Box3D's live cuts, and revert restores the authored hull.
  Only editor strokes (the default `'cut'`) write `EntityRecord.cuts`.
- **Frame** (point 2): a cut centre is `quaternionInverseRotate(orientation, p - position_m)` about the body origin, the
  same as `shoot`. The geometry's `offset_m` is applied inside `distance()` for both.
- **Capacity** (point 3): `BODY_CUT_CAPACITY` (32) now lives in core/solid-cuts.ts, and `HULL_CUT_CAPACITY` is it.
  Recipe plus entity cuts over it fail at build, and an editor stroke that would pass it fails at the stroke.
  `shoot` at the cap still opens nothing silently: that's yours.
- **Mass and contact** (point 4): Box3D's proxies stay uncut, as for shots. This is flagged to the coordinator as an
  open AGENTS.md question.
- **Shots stay live-only** (your design: Restart is the scene revert). If a ruling ever wants a shot-up hull
  saved, the editor's path is the one to take: write `{ kind: 'box', ...cut }` (only the cuts past the recipe's) into
  the hit entity's `EntityRecord.cuts`, and the next build replays them through `shapeDescription`.
- Your planned Broadside regressions (authored galleon cut: validates, save/load, revert restores it, shots add to
  it up to the cap) build on `sceneWithSolidStroke` with a square box over the hull, or on a document with
  `EntityRecord.cuts` set.

## 2026-12-08: authored cuts on a galleon (on lane N's entity body cuts, 5326e96e6)

- Regressions in `lib/games/broadside/verification/authored-cut.test.ts` (CPU, Box3D):
  - Picking meets Kestrel's topsides 0.15 m over the sea. A square-nib clear there is one box cut on Kestrel's
    entity, and only hers. The ray then passes the opening. Outside the cut, 2900+ probes keep their side of the
    hull's surface.
  - Save and load round-trip the cut. The document before the stroke draws the intact hull (undo).
  - A round starts from the authored hull. A broadside adds three live cuts after it and keeps it. A rebuild from
    the same document (what the round's revert does) has the authored cut alone again, and shots never reach the
    document.
  - Over capacity fails at build.
- Shot at the cap: the hit now reports it. `BodyCutHit.full` (capabilities.ts) is set by `Box3DWorld.shoot` when
  the hull already holds `BODY_CUT_CAPACITY` cuts, authored and shot together. The shot strikes and opens nothing,
  as before, but no longer silently. The test: 31 authored cuts plus a broadside give the first gun the 32nd cut,
  and the other two report `full`.
  - A played round never gets near the cap: a ship sinks after about 3 hits. Only a heavily cut authored hull can
    reach it.

## 2026-12-08: lane N's Box3D proxy cuts, played A/B (for lane N, before they commit)

- Runs: `round.sh` in timing mode, 1000 ticks, plan broadside.
  - Base: c9e06fa6. Clone: lane N's `fluid-scratch/games/n-proxy1`, which is c9e06fa6 plus cut proxies and the
    geometry's mass and inertia.
  - Both runs: rc 0, 0 GPU errors, 0 Metal aborts. `round.sh` gained `TREE=` to play a peer's clone.
- **Sinking: still in the window.**
  - Base: both ships holed at tick 360. Kestrel struck (waterlogged) and the round ended at tick 981, with Jackdaw
    at y 0.48 and Kestrel at 0.61.
  - Clone: the trajectories differ under the new inertia. Jackdaw was holed at tick 360, her hold full by 599. She
    struck (waterlogged) and the round ended at tick 916, with Jackdaw sunk to y 0.54 from 0.90. Kestrel's hold
    sloshed 100-250 L while she floated (0.89).
- **Per-frame cost:**

  | | base | clone |
  |---|---|---|
  | frame p50 / p90, whole round | 44.89 / 48.97 | 44.97 / 49.24 |
  | brick step p50 | 20.97 | 20.99 |
  | host+draw p50, ticks 362-630 (after the hits) | 26.76 | 27.24 |
  | host+draw p50, ticks 632-900 | 25.16 | 25.78 |
  | **shot frame, tick 360** | **195.8** | **343.6** |
  | later hitches > 60 ms | 367: 152, 417: 144, 585: 76, 688: 77 | 658: 83 |

  - After the hits, about +0.5 ms a frame. That fits lane N's Box3D 0.20 → 0.35 ms, within the run-to-run noise
    of two trajectories that differ.
  - The frame the broadside fires costs about 148 ms more. The mass integral (42-91 ms) now runs inside each shot,
    so several hits on one tick pay it several times. The base's later hitches (367, 417) are gone in the clone, but
    whether they were the old deferred integral isn't attributed.
- **Arena-shell test:** it no longer measures the centre's rebound, which is pitch and so depends on inertia. It
  checks the stem instead:
  - The stem never goes through the wall: under half the one-cell wall. Box3D's soft contact lets it 4.4 cm in at
    the first impact, while the test re-drives it at 3 m/s.
  - The stem ends held against the wall (within 2 cm).
  - Passes on HEAD and with lane N's files.

## 2026-12-08: Proxy cuts A/B, n-proxy2 (incremental mass), and the firing frame attributed

Run in timing mode, 1000 ticks, PLAN=broadside. Base is HEAD edd49170; the clone is
fluid-scratch/games/n-proxy2. All four runs were valid (rc 0, 0 Metal aborts, 0 GPU errors).

| | base | n-proxy2 |
|---|---|---|
| frame p50 / p90 | 44.91 / 48.94 | 45.06 / 49.79 |
| **firing frame, tick 360** (host / fluid step) | **187.8** (133.6 / 26.6) | **142.1** (90.5 / 24.3) |
| hitches > 60 ms after 360 | 689: 69.9 (fluid step 42.1) | none |
| host after the hits | 0.3-0.5 ms | about 1.0 ms |
| outcome | Kestrel struck (waterlogged), ended 915 | Jackdaw struck (waterlogged), ended 861 |

- Sinking holds the waterlogged window. Jackdaw's hold read 0 L at tick 479 and 420 L at 599, and she settled to
  y 0.603 by tick 839. The strike tick isn't logged.
- **Firing-frame attribution.** I ran a CPU-only probe (fluid-scratch/games/broadside/proxy2-ab/probe/both.mts) and
  CPU profiles at ticks 360 and 361 (proxy2-ab/{base,clone}-prof, reduced with reduce.py). Both ships fire at tick 360,
  three guns each, and each ship hits the other. The six shots cost 28.6, 4.5, 3.6, 52.8, 3.5 and 3.7 ms, about 97 ms
  in all:
  - The second ship's first hit (52.8 ms) runs a full-grid massSums with cuts. `SampledBodyGeometry.massLast` is one
    slot per geometry, and both galleons share it, so Jackdaw's first cut doesn't extend Kestrel's set. The fix is to
    extend from the longest cached prefix, with the uncut sums pinned and computed at registration.
  - The first shot (about 17 ms, in both trees) builds raycastWorld's brickSkip distance transform lazily. That build
    should run at registration instead.
  - Each later shot costs about 4 ms: openProxy 2-4 ms plus massSumsAfter 1-3 ms.
  - With the first two fixed, the firing tick's host time is about 25 ms. I sent this to lane N on 2026-12-08.

## From lane N, 2026-12-08: Box3D proxies open with the cuts; incremental sampled-body mass (shared, coordinator-approved)

Two contract changes, both from the coordinator's rulings on collision boxes:
- **Box3D proxies (`adapters/box3d/cut-proxy.ts`, `box3d/world.ts`).** A box-collider body's collision proxy is now
  built from the shared cut list (`description.cuts`: recipe, entity, then shots).
  - Each box collider minus each cut is tiled exactly by at most six convex pieces. A shot opens only the pieces it
    overlaps.
  - `PROXY_PIECE_CAPACITY` (1024 a body) fails by name.
  - A cut on a sphere, capsule or cylinder body fails explicitly.
- **Mass of dynamic sampled-volume bodies.** Colliders carry contact only (density 0). A non-colliding ballast box
  carries the cut geometry's mass, centre of mass and full inertia tensor, rebuilt on every cut.
  - So an uncut galleon now has its geometry's inertia, not its block proxy's. Moments drop 8-18% (1000/w about world
    x, y, z: 285, 1568, 1692 -> 262, 1284, 1403). The centre of mass moves 1.3 cm. Mass is 1499.1 -> 1500.0 kg.
  - Static and kinematic bodies are unchanged.
- **`core/sampled-body.ts`.**
  - `massProperties(density, cuts)` updates incrementally when `cuts` is one cut beyond a set it holds (the 8 most
    recent sets, plus the uncut body's sums, computed at construction). It recomputes only the envelope cells within
    half a cell of the new cut, in f64: 2-3 ms a cut on the galleon, where the full integral took 42-92 ms. Keyed by
    cut set, so bodies sharing a geometry (both galleons) each extend their own sets.
  - Any other set (load, a reordered list, an undo past the cache) runs the full integral, never subtraction, so
    error cannot build up over an edit history.
  - `brickSkip()` is built at construction (14.7 ms on the galleon), not on the first surface raycast: construction
    is that much longer, and the first shot no longer pays it.
  - New `fullMassProperties(density, cuts)` is always the full integral: the reference and the load path.
  - Regression: `lib/core/sampled-body-incremental.test.ts`. After 1, 8 and 32 cuts (overlapping ones and one past
    the grid's edge), the incremental result equals the full integral to 1e-9.
- **Configure.** `configure` without a rebuild keeps the live shot cuts. Changing the document's cuts there fails
  ("requires a rebuild").
- **Lane G:** nothing changes unless a scene's dynamic body is a sampled volume, or its box-collider bodies take cuts.

## 2026-12-08: Played round on HEAD 1fa4760f (lane N's per-set mass sums and brickSkip built at construction)

The same round as the n-proxy2 A/B, played on HEAD. The run was valid: rc 0, 0 Metal aborts, 0 GPU errors. Its output
is in fluid-scratch/games/broadside/proxy2-ab/head-out.

| | edd49170 | n-proxy2 | 1fa4760f |
|---|---|---|---|
| **firing frame, tick 360** | 187.8 | 142.1 | **81.0** |
| host / fluid step at tick 360 | 133.6 / 26.6 | 90.5 / 24.3 | 30.9 / 21.7 |
| frame p50 / p90, all ticks | 44.91 / 48.94 | 45.05 / 49.83 | 45.22 / 50.79 |
| host p50, ticks 362-630 | 0.39 | 0.85 | 0.87 |
| outcome | Kestrel struck, ended 915 | Jackdaw struck, ended 861 | Kestrel struck, ended 910 |

- The firing frame is now the only frame over 60 ms after start-up. Its remaining 31 ms of host time is the six
  interleaved shots, about 4 ms each for proxy splits and the incremental mass, plus first-call warm-up.
- p90 is about 1 ms higher. fluid-gpu-run flagged one GPU-busy sample after the command, so this is within contention
  noise. I didn't repeat the run.

## 2026-12-08: Ripple fire (the coordinator's option 1), so the firing frame stays within 1.5x a normal frame

- `broadside.cannon` now ripples the broadside from bow to stern, `ripple_s` apart (schema default 0.05 s, i.e.
  3 ticks; range 0-0.5 s). Each gun fires from the ship's pose on its own tick. A strike silences the guns still to
  fire. `rippleTimes()` is pure.
- Regressions in broadside.test.ts: Space fires on ticks 0, 3 and 6; the whole broadside takes at most 0.2 s, with no
  more than one gun a tick; and a strike mid-ripple silences the rest.
- The gate passed on a clean HEAD ff2161596 snapshot plus these two files: types rc 0, unit 2308 pass, 0 fail.
- One played round on that snapshot (timing mode, 1000 ticks, PLAN=broadside). It was valid: rc 0, 0 Metal aborts,
  0 GPU errors, and the GPU was idle before and after.

  | | 1fa4760f (all guns on one tick) | ripple |
  |---|---|---|
  | firing frames (host) | 360: **81.0** (30.9) | 360: **57.8** (11.6), 363: **59.1** (12.0), 366: **64.8** (13.6) |
  | frame p50 / p90 | 45.22 / 50.79 | 45.02 / 49.86 |

  - Every firing frame is within 1.5x the 45 ms p50 (67.5 ms). Each tick now carries one gun from each ship, about
    12 ms of host time.
  - Three other frames passed 60 ms: 325 (62.9 ms, fluid step 41.0), 574 (74.1 ms, fluid step 47.6) and 589
    (114.9 ms, GPU 92.6). None is a firing tick, and their host time was under 1 ms. They are fluid or GPU stalls, like
    the base's spike at tick 689 in the n-proxy2 A/B.
  - **The round hadn't ended by tick 1000.** Rippled shots leave from a ship rolling under the earlier guns, so they
    land elsewhere. At tick 1000 Kestrel had settled to y 0.586 (rest about 0.88; she struck at 0.495 in the 1fa4760f
    round) and Jackdaw floated at 0.704. Whether this round ends by sinking needs a longer run, which I haven't done.

## 2026-12-08: The rippled round ends; the non-firing hitches attributed (not more GPU work)

**The round ends.** I played it to 1600 ticks on bcfbf2996 (timing mode; outputs in fluid-scratch/games/broadside/
ripple-1600/out). It was valid: rc 0, 0 Metal aborts, 0 GPU errors.
- "Kestrel is waterlogged and strikes her colours. Player 1 wins the broadside!" The round finished at tick 1100.
- The harness ran 91 ticks of the held end screen. In final.png, Kestrel is down to y 0.474, and Jackdaw, also holed,
  is at 0.521. t1000.png shows both ships settling.
- The timed-dispatch run of the same tree finished at tick 1045, with the same strike.
- So a rippled round runs about 17-18 s (1045-1100 ticks), against 861-915 ticks with every gun on one tick. Aim and
  damage are unchanged.

**The hitches at 574 and 589 are sporadic, not workload.** Across four runs of the same tree:

| run | hitches (not firing ticks), tick: frame ms |
|---|---|
| ripple, 1000 ticks | 325: 62.9 (fluid step +20), 574: 74.1 (fluid step +27), 589: 114.9 (draw GPU wait +71) |
| ripple-1600 | 378: 77.0 (fluid step +19, draw CPU 12.7), 521: 61.9 (draw GPU wait +13) |
| KTIMER (every dispatch timed, every tick) | 169, 320, 378, 415, 485, 529: +10 to +42 in the fluid step or the draw's GPU wait |
| Metal System Trace, 700 ticks | none (only the firing ticks 363 and 366, 61-67 ms) |

- No tick recurs between runs.
- With every compute dispatch timed (tools/gpu-kernel-timer.ts, KTIMER=0:1199):
  - each tick's labelled GPU work is flat: p50 26.8 ms, p90 30.8, max 38.1, and the same 924 dispatches every tick;
  - the hitch ticks' sums are ordinary, 25-36 ms;
  - pressure iterations stay at 3-4, and liveF, liveC and particles show no jump.
  So a hitch is not more solver or extraction work. That rules out flooding inflow, pool growth and cut-atlas growth:
  the pools are fixed, and the dispatch count is constant.
- The extra time is a wait: the fluid step's readback, or the draw's wait for the GPU (render passes, which the timer
  doesn't cover). Occasionally the draw's CPU encode also rises to 12-14 ms.
- The Metal System Trace caught no stall in 700 ticks, so what the GPU or Dawn was doing during one is still open.
  - Candidates: GPU power-state ramps (the trace shows many short "Minimum" performance-state intervals), Dawn's
    paced event polling delaying a completion, or CPU scheduling.
  - Not attributed, and not fixed.

**Tools in the repo** (commit below):
- tools/gpu-kernel-timer.ts now reads a range only once its command buffer was submitted, and frees a query set only
  when nothing unread uses it. The brick engine encodes a step ahead, so per-tick collects failed with "kernel timer
  resolve used in submit while destroyed". Its queue proxy keeps wrappers that are assigned onto it.
- tools/games/game-play.mts gains `PROFILE_TICKS` (host CPU profiles) and `KTIMER=from:to` (ktimer.json).
- Its rows now carry `at`, `host`, the draw's `cpu`/`gpu`/`yield`, `pit`, `liveF`, `liveC` and `particles`.
- tools/games/README.md lists the new options.
- tests/gpu-kernel-timer.test.ts gains two regressions: a buffer encoded ahead keeps its resources until a collect
  after its submit, and a submit wrapper on the timer's queue doesn't recurse. Submit tracking only applies once the
  queue has submitted through the timer, so the existing mock-device tests keep their behaviour.
- Checked on the GPU with a 40-tick Broadside run (KTIMER=20:30, PROFILE_TICKS=25): rc 0, 0 aborts, 0 GPU errors.
  The first enabled tick reads short (12 ms), because its step was encoded before the timer was on.
- The gate passed on a clean snapshot: types rc 0, unit 2310 pass, 0 fail.
