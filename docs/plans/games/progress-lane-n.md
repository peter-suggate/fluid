# Lane N progress: Duck Net, cloth coupled to the world

## Cloth capabilities (for lane B and anyone else)

The cloth can now be held by moving bodies, pushed by and push back on Box3D's moving bodies, and dragged and
buoyed by the water. All three are global terms of the cloth's Newton step (gradient, PSD Hessian block and exact
energy in the line search). Nothing is substepped: one cloth step per 1/60 s fluid step, and no CPU work per step
beyond writing the frame table (at most 16 poses).

### Authoring (a scene document)

```ts
// A ClothDocument in scene.cloth, in a scene with interaction entities:
attachments: [
  // Every vertex within radius_m of rest_m (rest space) is held by the body. The body's pose at the step the
  // attachment begins fixes each vertex's anchor in the body's frame, as an offset from the body.
  { body: 'interactive:<entity>', rest_m: [x, y, z], radius_m: 0.01, weight?: 1 },
],
materials: [{ ...material, fluid: { normalDrag: 0.4, tangentialDrag: 0.05, density_kg_m3: 1140 } }],
```

- **Attachments.** A spring of stiffness `weight` x the solver's reference stiffness holds each vertex at its anchor.
  The anchor moves with the body, from its pose at the step start to its predicted pose (v dt, w dt) at the end.
  The reaction goes back to the body as an impulse, with torque about the body, in the step's fluid exchange, and
  Box3D applies it with the water's. A kinematic body takes no impulse. A body may hold any number of attachments.
- **Dynamic bodies are implicit.** A dynamic body (positive inverse mass, not held) is a block of the cloth's own
  implicit step: after each Newton iteration `extBody` takes one Newton step of the body's objective (its inertia about
  the prediction p + (v + g dt) dt, plus the attachment and contact energies at the cloth's iterate), and moves the frame's
  end pose (block Gauss-Seidel, exact at convergence). The penalty taken explicitly is unstable once kc dt^2 n / m is past a
  few (a 61 g duck under the net was ejected at 6 m/s). The reaction Box3D applies is still the step's summed impulse, so
  the body's own step reproduces the pose the cloth solved for. Note for sails: a light boom or a hull held by the cloth
  is fine; nothing to do on your side beyond attaching.
  A vertex in two attachments, or a script-pinned vertex, is refused.
- **Contact.** Every moving body of the world (dynamic or kinematic, not static, not a fluid boundary, not a body the
  document is attached to) is an analytic shape the cloth contacts: box, sphere or capsule. Any other shape is refused.
  The contact is a penalty `kc/2 pen^2` at the scene contact's radius and stiffness. When a vertex's contact begins, the
  BDF2 history restarts. The reaction returns to the body like an attachment's. Static bodies are the scene's solids,
  which the cloth's OGC contact already handles.
- **Water.** Drag is quadratic (Loland form), normal and tangential to the cloth, with the coefficients spread over
  each vertex's share of area. Buoyancy is rho_w |g| x the fibre volume. Both are scaled by the vertex's wet fraction.
  The water's velocity and the wet fraction are sampled on the GPU from the brick engine's state before each cloth step
  (`lib/cloth/fluid-sample.ts`). The uniform engine is refused explicitly.
- At most 16 frames (attachment bodies plus contacted bodies) a document; more is refused.
- The `cloth` host capability (`CLOTH_CAPABILITY`) is offered when the scene has a coupled cloth document. A behaviour
  that depends on the cloth lists it in `requiresHost`. It takes no commands yet.

### Solver API (lib/cloth/gpu-solver.ts), if you drive a ClothGPUSolver yourself

- `options.external: { kc_N_m, radius_m }` allocates the external region. It cannot be combined with proximity or
  trustRegion.
- `setExternalVertices(vertices)`: per vertex `{ frame?, weight?, normalDrag?, tangentialDrag?, buoyancy_N? }`.
- `setExternalFrames(frames, beginning?)`: per step, `{ shape, contact, start: {position_m, orientation}, end }`.
  Attachments begin at the next frames set after new vertices or a state upload. Encoding a step before then throws.
- `externalFluid` is the per-vertex `vec4(velocity, wet)` segment a sampler writes.
- `encodeFrameReactions(encoder, staging)` / `decodeFrameReactions(table, n)`: the per-frame impulses.
- `ClothSystem.stepCoupled` is the scene path. `withClothSystem` routes `advanceExternalRigidStep` through it: the cloth
  is submitted first, the fluid after, and the cloth's reactions are merged into the exchange.

### Why the water feels no reaction from the cloth

The net's drag on the stream is not applied back to the fluid. Over a 1/60 s step the net takes at most
rho Cn A |u|^2 / 2 ~ 1000 x 0.4 x 0.2 m^2 x (0.5 m/s)^2 / 2 = 10 N from the water. The stream's momentum flux through
the creek's section (about 0.3 m^2 at 0.5 m/s) is rho A u^2 ~ 75 N. At the net's open-mesh solidity the change to the
flow is a few per mille of the creek's momentum at most, below the 4h tier's own discretisation error there. The duck,
which does matter, takes the full two-way exchange through Box3D. Adding the reaction would need a scatter into the
brick velocity faces; it is parked until a game needs cloth that dams water.

### Limits

- Reloading a coupled state re-captures the anchors at the reloaded pose. The spring's small stretch at save time is
  lost, a sub-millimetre jump at the attachment.
- The cloth's OGC scene contact supports box-fill solid voxels and the container shell only. Duck Net's creek is
  authored as box fills. A box fill needs authored cloth friction. A document can now carry its own:
  `solver.solidFriction`, which every box fill but the shell (frictionless) takes. Without it, a box fill that no scene
  family authors fails the build. The net uses 0.4 (nylon on wet stone).

## Ownership

- **Mine (lane N):** game elements, engine and integration. That covers cloth coupling, the kinematic authority, the
  duck plugins and body (`duck.ts`), level logic and gameplay geometry (`scene.ts`, the gameplay sections of
  `tools/blender/duck_net.py`, `duck-net.generated.json`), controls, HUD, pools and the GPU resume list.
- **The scenes agent's:** `lib/games/duck-net/look.ts`, which holds `applyDuckNetLook(scene, level)` (scenery, lighting,
  surface style, water optics) and `duckNetPresentation` (camera, environment, render profile, presentation mode,
  container shell). Also `tools/blender/duck_net_scenery.py`, the assets and preview in `public/assets/duck-net/`, and
  the duck's look (the render material, `lib/core/rubber-duck-render.ts` and `rubber-duck.generated.json`).
- **Art pass (parked for the scenes agent):** no art-pass edits were made; nothing is left uncommitted. The primitive
  creek (props as scenery primitives, GLBs and preview from `duck_net.py`) is committed as the baseline to replace.
  The gameplay geometry the scenes agent must respect is in `docs/plans/games/scenes-handoff.md` (Duck Net).

## Duck model integration (sampled-volume duck): what is missing

The duck body is a Box3D box (9 x 7 x 7.5 cm). Its look today is an analytic skin: shapes 11 and 12, ellipsoid parts
from `lib/core/imported-assets/rubber-duck.generated.json`. Shaders in the rigid raymarch, the SVO rigid raster and the
shading program draw it. Picking goes through the raster's `rigidBodyHit`, so the skin is hit-tested through the
shared path. The scenes agent can restyle it now, with no engine work, by regenerating that JSON (part shapes,
colours, roughness, stone colour).

A duck drawn from a GLB/FVX (rubber and stone variants) needs the following. None of it exists for rigid bodies yet.

1. **Document.** An appearance that names a sampled volume, for example `appearance: { sampledVolume: { asset } }`, or
   a `sampledBody` reference to lane B's `SampledBodySpec` (`lib/core/sampled-body.ts`, ba1e38b4: CPU body-frame SDF,
   picking, cuts and mass, the galleon's). Collision stays the box: the duck is an appearance inside it, scaled to the
   body box.
2. **GPU.** Upload the FVX bricks to a body-frame atlas with a sparse brick lookup. Then sphere-trace it in
   `rigidBodyHit` (raster, which is also the GPU pick), in the raymarch's hit, and in `program.ts`'s hit/colour/roughness,
   with the colour and roughness taken from the FVX material index. Static scenery has this (`field-program`
   `sampledVolume`) only in world space inside the SVO. Rigid bodies have no sampled path, and lane B's sampled body is
   CPU only ("once its GPU path lands").
3. **Tests.** A GPU hit test against the CPU `SampledBodyGeometry.hit`; the skin inside the box; an unknown asset fails
   explicitly. Save/load/undo is unaffected (an appearance only).

Recommendation: one shared GPU sampled-rigid path that lane B's galleon needs anyway, with the duck as its smallest
client.

## Status (after the reboot, 2026-12-05 evening)

GPU healthy since the reboot: every run passed the guard (no rc 76/77/78, no 00000206 in `/usr/bin/log show`).

- fb31f895, cloth external terms verified on the GPU. `tests/cloth-external.test.ts`: 5 pass, 1 todo.
  - Fixed: a dynamic body's reaction torque was moved to the frame's start position. Box3D takes it about the centre
    of mass, so `decodeFrameReactions` now moves only a kinematic frame's torque.
  - The light-box test asserts what is physically right: it settles without gaining energy or entering the sheet.
  - The todo records the real defect. Block Gauss-Seidel coupling (`extBody`, one body Newton step per cloth Newton
    iteration) is unconverged at a stiff contact (kc n much greater than m/dt^2). The corners carry 2.6x the load
    at 16 iterations and 1.6x at 64, and the box lands 1 to 5 mm from the pose the cloth solved for.
- Joint Newton step for dynamic bodies (this commit) replaces the block Gauss-Seidel `extBody`.
  - The bodies' 6 DOFs enter the cloth's Newton step through a Schur complement:
    (A - B C^-1 B^T) dx = -g_c + B C^-1 g_b, then dp = -C^-1 (g_b + B^T dx). B is the contact and attachment
    coupling; C is the body's Hessian plus its inertia at the predicted orientation.
  - `extBodyPrep` builds C, inverts it and writes g_b once per Newton iteration. `nwGradient` adds the Schur
    right-hand side. `pcgSolve` applies the low-rank term with two workgroup reductions per frame. `extBodyDir`
    gives dp. `nwTrial` and `nwChoose` run one line search over the cloth and body energy and move the body's end
    pose with the chosen step.
  - A dynamic frame on a multi-patch or multigrid cloth fails explicitly (one-patch `pcgSolve` only).
  - `tests/cloth-external.test.ts`: 6 pass, the light-box todo now among them. The corners carry 0.9999x box plus
    sheet (was 2.6x), and the box lands 0.0002 mm from the pose the cloth solved for (was 1 to 5 mm).
- Probe `net-coupling` (from the snapshot): passes.
  - The dipped poles reach 0.320 (target 0.31), and the net billows 3 mm downstream.
  - The lifted net carries the duck to y 0.620, rising with the poles (vy at most 0.9 m/s). There is no
    ejection and no PARTICLES overflow.
  - Scenario fix: the duck starts at NET_X - 0.35. From NET_X - 0.5 it reached only the trough's upstream hem by
    the lift, and the hem flung it out past a pole (y 0.74 at 4 m/s).
  - Lift check: the old `y > 0.45` sat inside the free duck's bob (0.424 to 0.462). The test now requires the
    lifted duck's bottom to end above the highest point the free duck's top reaches over the last second.
- Net cost, attributed (cloth stage timing, `DUCK_NET_PROBE_TIMING=1`). One 168-vertex step took 12.45 ms of GPU
  time:
  - PCG 4.13 ms;
  - detection 3.87 ms;
  - line search 0.85 ms;
  - other 0.85 ms;
  - assembly 0.72 ms.
  - Fixed: the probe requests the product's device features. Without subgroups it timed tree reductions the game
    never runs.
  - Fixed: the joint step's body sums run in one subgroup pass per group of coupled frames, 2 barriers per
    iteration where the trees took about 60, and each row caches its B_vf for the solve. PCG went to about 2.3 to
    2.7 ms.
  - Probe in exclusive timing mode: the net's frame is **15.3 ms (was 17.2)** and the plain frame is 6.6 ms. This
    is the step only, with no render.
  - Left: detection is about 3 to 4.5 ms of launch overhead. About 18 OGC rounds per step (the mandatory round with
    9 redo slots, and two rounds after each of the 4 Newton iterations) at about 30 kernels a round is about 550
    launches, nearly all empty, at about 7 µs each. The grid broadphase (about 11 kernels) made no difference in
    exclusive timing.
  - Left: PCG conditioning. Uncapped, it takes about 130 iterations per solve (521 over 4) to reach 1e-3, at about
    13 µs per iteration in one workgroup; the cap of 40 always truncates.
- Fixed, correctness: the hem pinch ejected the duck (13 to 21 m/s between steps 141 and 144, with the poles under
  0.9 m/s). `DUCK_NET_PROBE_REACT=a-b` logs the duck's state with the fluid's and the cloth's impulses on it each step.
  - Cause: a dynamic body's reaction was dt F at Newton's last iterate. Newton stops at its iteration cap, and there a
    stiff contact's force can be far from stationary. The 76 g duck took 1.7 N s in one step (21 m/s). Its inertia is
    tiny too: 0.003 N m s spun it to -45 rad/s.
  - Fix (`extEnd`): a dynamic body's reaction is the momentum change of its solved end pose, M (pose - prediction)
    / dt (and Iw theta / dt). That equals dt F at convergence, and at the cap it still moves the body exactly where
    the joint step put it, as each cloth vertex's velocity comes from its solved position. Kinematic frames keep dt F.
  - Result: the cloth's impulses on the duck stay under 0.03 N s. The net carries it dry (zero fluid impulse from
    step 138) and it ends between the poles, resting in the trough about 0.12 m below them. `cloth-external` 6/6.
  - The probe now checks what the lift means: the duck is dry over the last 15 steps, rides above its float by at
    least its half height, ends between the poles, and never exceeds 1.5 m/s after the dip. The old threshold (its
    bottom above the free duck's top) was geometric. The trough sags about 0.15 m below the poles, so it missed by
    6 mm on a correct carry.
- Voxel-collision boundary (scenes request 2): see "Answers to the scenes agent".
- b7a80b7d: cloth contact against sampled-volume bodies (the coordinator's (b)).
  - A frame may be `{ kind: 'sampled', slot, reach_m }`. The cloth reads the body's collision `distance` grid
    (`fluidGrid`, packed byte for byte by lane B's `packSampledFluidTables`), trilinear with its analytic gradient,
    exactly as the fluid samples it.
  - The grids are copied once into the cloth's state buffer, after a new cut region. Why a copy and not shared: the
    cloth solver is at the M1's 10 storage-buffer limit, so it cannot bind the brick engine's `bodyCuts`. And a cloth
    document does not depend on the brick engine. The galleon's grid is 17.5 MB per cloth document that contacts it.
  - Every frame now takes its body's cuts (box, sphere, capsule, sampled): d = max(d, -box), as in the fluid.
  - `clothSampledSlots(scene)` lists the moving sampled bodies, which the solver packs when it is built. A body of an
    unpacked slot fails explicitly, as do an unloaded geometry, a missing spec, a bad reach, too many or malformed
    cuts, and unknown shapes.
  - Regressions (GPU, `tests/cloth-external.test.ts`, 3/3 on the sampled cases):
    - a sheet on a sampled box rests within the grid cell (5 mm) of its rest on the analytic box, and the box carries
      its weight within 3%;
    - a cut pit opens the sampled surface;
    - a light dynamic sampled box on a sheet held at its corners (the harness steps it as Box3D does from the
      reaction): the corners carry 1.0000x box and sheet, and the solved pose matches the box's step to 0.0000 mm.
    - CPU: `lib/cloth/coupling.test.ts`.
  - Duck as the rubber duck's mesh (`DUCK_NET_PROBE_MESH=1`, measurement only; the duck kind stays a box): a 37x30x34
    grid at 3.07 mm, 24 Box3D proxies, the box's 76 g.
    - Check mode, one run each, same window: net frame 15.96 ms with the mesh duck, 14.76 ms with the box duck.
      Plain (no net) was 7.03 ms with the mesh against 6.4 ms with the box earlier. So about +0.6 ms is the fluid's
      sampled body and about +0.5 ms the cloth's sampled contact (168 vertices; the reach test passes all of them
      near the duck).
    - The net lifts the mesh duck to y 0.504, between the poles; the free duck floats at 0.453. The dryness check
      fails, with a fluid impulse of 0.0047 N s a step against a 0.0006 bound. The mesh duck has 0.15 L of envelope
      against the box's 0.47 L at the same mass, so it sits low in the sagging trough. That is a scene difference,
      not a contact error. A mesh duck in the game also needs per-entity geometry loading (the host's
      `sampledBodies` is static per factory).
- Redo-slot pricing (pricing hooks in the snapshot, timing mode, 60-step probe): with the empty mandatory and
  per-iteration redo slots removed, detection drops from 3.0 to 2.0 ms a step. Those empty launches are about 1 ms of
  the fused round's target.

- 1be6c1d5: a document copies only the sampled grids of bodies it can contact, never those of a body it is attached
  to (it never contacts those).
- db79cb62: the cloth field band is `clothFieldBand(r, cell)` = max(contact band, sqrt(3) cells), so scenes on a
  coarse lattice (Broadside's 0.125 m) can host cloth. Both rules are lower bounds. Regression:
  `lib/cloth/field-band.test.ts`.
- Fused one-dispatch OGC round: NO-GO, parked on branch `claude/ogc-fused-round` (3c040804; copies in
  `~/code/me/fluid-scratch/games/duck-net/fused-round-parked/`).
  - It is exact. The A/B on a folded 168-vertex net compared counters, pairs, entries, bounds, certificates, held
    bits, alpha and positions, and found no difference. The 156-step net probe gives a bit-identical report.
  - But it is 5x slower: detect 13.17 ms fused against 2.43 ms multi-dispatch (60-step probe, timing mode, same
    session).
  - Why: one workgroup is one GPU core. The round's kernels each had 3 to 16 workgroups running concurrently across
    cores; fused, about 150 of them run one after another on a single core, waiting on BVH memory loads. The saved
    launches don't make up for that.
  - A 1024-thread variant (16 virtual workgroups at once) would still run on one core and needs the query kernels'
    early returns restructured around their barrier. It isn't worth trying.
  - The branch's `countersOffset` fix (system.ts status copy) only matters for the fused buffer layout.

Working around other lanes' work in progress: lane B's uncommitted `scene-shape.ts` WGSL fails pipeline creation in
the main tree (GPUPipelineError), so GPU runs went from `~/code/me/fluid-scratch/games/duck-net/snap/` (HEAD plus
lane N's files). `check:types` currently fails in `lib/svo/contracts/svo-primitive-abi.ts`, which is another lane's
uncommitted change.

## Frame split at 960 x 540, pools and sail cost (2026-12-06)

**Level 3, one frame.** xctrace (Metal Application + GPU, timing guard, idle GPU) of `duck-net-3` at 960 x 540,
300 ticks, HEAD plus lane N's files, reduced with lane G's `fluid-scratch/games/xt/overlap.mts` over the last 152
frames. Wall 51.5 ms a frame (game-play SPLIT p50: frame 50.9, step 21.4, CPU 2.5). GPU ms a frame by pass:

| Pass | ms | Owner |
| --- | ---: | --- |
| Layered water optical composite | 10.60 | engine (lane G) |
| Voxel surface mesh rasterization | 7.86 | scenery (Codex): woodland voxel mesh |
| nb-brick step part 2 (fluid) | 7.49 | engine |
| Cloth coupled step (net) | 7.29 | lane N |
| nb-brick step part 1 (fluid) | 2.60 | engine |
| Sparse voxel deferred dry lighting | 2.25 | scenery-proportional (lane G pass) |
| Layered water scene reflections | 1.67 | engine (lane G) |
| AO and visibility passes | 1.36 | engine (lane G) |
| Water isosurface extract | 0.71 | engine |
| Water interfaces, present, probes, blits | about 1.6 | engine |

- The step is 17.4 ms of GPU: fluid 10.1, cloth 7.3. The net's own split (probe, stage-timed, contended):
  detection 2.23 ms, PCG 3.02 ms (about 2 of it the coupling to the pole's dynamic body), assembly, line search
  and the rest about 3.4 ms.
- Mesh raster costs 7.86 ms here against 0.42 (Dam), 0.38 (Canal 2) and 4.05 (Broadside) in lane G's a4c15c53
  table. That is scenery cost, and the request is in progress-scenes.md. The trace predates the uncommitted
  game-surrounds work.
- The run's PROBE_SKIP variants (no imported scenery, no voxel mesh) did nothing: game-play-xt.mts doesn't read
  PROBE_SKIP. Both ran as repeat base runs, so there is no skip attribution yet.

**Pools (a77c0658), confirmed by a rerun.** Peak particles 12162 / 12160 / 12744 (levels 1 / 2 / 3) against caps
30057 / 24339 / 30288. Peak fine tiles are 181 / 178 / 188 against caps of 280 / 277 / 290.

**Lane B's sails, measured.** Broadside, 960 x 540, timing mode, about 17% contended, sails turned on in a clone:
- Step without sails 29.1 ms, with them 42.0 ms: 13 ms for the pair, about 6.5 ms a document.
- Stage-timed (both documents): detection 8.65, PCG 4.92, assembly 1.25, line search 0.66, filter 0.26,
  other 2.10 ms.
- Both documents are capped every step at 4 Newton x 40 PCG.
- Lane B attaches the sails once a pair costs 3 ms of step or less.

**Cloth fixed cost: the priced options** (net probe, fixed state; the sails behave alike):
- Dawn validates each indirect dispatch at about 2 us. Skipping validation cut detection from 2.23 to 1.57 ms,
  bit-identical. Hence the exact gate in `ogc-detector.ts`: a round kernel whose static size is 64 workgroups or
  fewer launches direct and returns early on a zero count.
- PCG: one 256-lane workgroup at about 17 us an iteration, of which the coupling product (Schur low-rank term) is
  about 12 us (ablation: PCG 3.0 to 1.05 ms).
- Redo slots: 9 a step (OGC_REDO_ROUNDS + 1), about 176 launches a document-step, and every slot after the first
  ran empty. The coordinator's ruling (conditional yes) and the evidence are below.

**Redo slots: ruling and evidence.**
- Histogram: 0 conflicts and 0 redo rounds in 630 document-frames (net and sails, counters every tick from tick
  30), plus 0 of 540 in the envelope safety run, so 0 of 1170.
- A step without a conflict is bit-identical at any slot count: an empty slot writes zero dispatch arguments and an
  idempotent zone peak.
- A conflicting step with fewer least-shift rounds reaches the same certified held fail-safe sooner. Its positions
  agree within the solve's tolerance, not bit for bit.
- `contactRedoRounds` (document solver setting; detector `redoRounds`) sets the least-shift rounds. It lands after
  its GPU regression. The engine
  default stays at 8 (9 slots).
- Game documents take 2 (S = 3) only if the saving, re-priced on top of the gate, is at least about 0.2 ms a
  document-step. The gate saved nothing (see the resume list), so it absorbs none of the redo saving. The saving
  is 0.79 ms a document-step, so the net takes S = 3; the sails are lane B's to set.
- The regression's stack conflicts in the first of its two steps. The engine's least shift resolves it, and with
  2 rounds it runs out and reaches the fail-safe, with no held conflict, no penetration and no intersection.
  The status is sticky over both steps; the redo count is the second step's.
- Regression: `cloth-contact-gpu.test.ts`, "with fewer redo rounds a lasting conflict reaches the certified
  fail-safe". The conflict and fail-safe counters stay on in game diagnostics. Raise any fail-safe hit in a played
  round with the coordinator.

**Status 8 (envelopeCap) is safe.**
- The clamped envelope is stored once (envelopeOf) and read by the queries and by the truncation bound alike:
  planar `0.5 gamma_r env`, DAT `gamma_p min(env, d_min, ...)`. A clamp therefore shrinks the per-round motion; it
  never misses a pair.
- A longer motion takes more rounds, or ends truncated, and the end-of-step verification re-detects missing pairs.
- Level 1 from tick 30 to 300: 0 cap hits, 0 missing pairs, 0 uncovered vertices, 0 intersections. The peak envelope
  was 6.6 mm against a 40 mm cap.
- The sticky status bit is from frame 1, the net's first step from its spawn pose (level 1, counters from frame 0,
  40 frames). 6 vertices hit the cap, the peak envelope was 25.2 mm against 18.9 mm of predicted motion, and there were
  132 truncated vertices, 0 missing pairs, 0 uncovered vertices and 0 intersections. 40 of 40 end-of-step
  verifications were clean. No later frame hit the cap. Closed.

## The held-conflict fix, the C1 offload landed, and the scratch loss (2026-12-07)

**fluid-scratch is gone.** The user deleted it to free disk space. That took every lane N patch, probe and log in it.
The held fix, the C1 offload and the margin patch were rebuilt from the agents' transcripts. The bake and the held
fixture were regenerated. Paths in older sections that point into `fluid-scratch/games/duck-net/` no longer exist.
The recovery workspace is `~/code/me/fluid-lane-n/`, outside scratch.

**Held conflict on the H_vv sphere: fixed in cad419833.**
- The bug: OGC's resolvePlane treated a turned pair whose four members all move with the solid as a conflict.
  Members that move with the solid are body samples, or cloth carried by the solid in a fail-safe zone. For such
  a pair the predicted gap equals the gap at X in exact arithmetic. An f32 rounding of about 1 ulp
  (g1 - w = -9e-9 m) flipped `g1 < w`, so the pair was taken as a held conflict and the zone couldn't grow.
- The fix: the pair is held, exactly as for world pairs with zero predictions. No tolerance was added.
- Perturbed-start sweep: 12 starts of the 16 x 16 H_vv sphere, each lifted by k um
  (`tools/cloth/held-conflict-sweep.mts`). Without the fix, 7 of 12 halt at tick 46 with heldConflict, the
  unperturbed start included. With the fix, 0 of 12 halt.
- Regression: `tests/fixtures/cloth-sphere-16-hvv-held.json` holds the captured tick-45 state (run it with
  `CLOTH_LADDER_ONLY=held`). Without the fix it fails: heldConflict, 498 conflicts. With the fix it passes:
  failSafe, 0 intersections.
- HEAD's own H_vv sphere ladder gate halted at tick 46 before the fix and passes after it. This is the "ulp-level"
  halt the margin build hit earlier: it had nothing to do with the margin.
- Unit tests 2903, 0 fail.
- Gate set (`tools/cloth/gate-set.sh`): 143 pass, 20 todo, 1 fail. The failure is ladder 2 ("the inactive limit's
  duals decay: 0 N"), and it fails identically on HEAD without the fix.

**C1 offload: landed in 23e5fbfa9.**
- The galleon's field (CF=1, 10 mm) is read from a bake declared in `lib/cloth/contact-field-bakes.json`. A
  declared body never builds its field at load. A missing bake or a mismatch fails explicitly.
- Load: 161 ms, against a 3.68 s build.
- Lane N regenerated `public/assets/galleons/sailing-galleon.cloth-field.bin.gz` (uncompressed sha256 e97ae626...48f7)
  and noted it in progress-scenes.md Requests. Regenerate it with
  `node --import tsx tools/cloth/bake-contact-field.mts`.
- Checks: unit 2905, 0 fail. GPU 25/25 (cloth-batch-gpu, cloth-contact-field-gpu, cloth-external, broadside).

**OGC step margin (k t^2): re-implemented on HEAD, not landable, parked.**
- It was rebuilt from the agent transcript in the ruled k t^2 form. The rule: a cloth pair out of range (d >= r)
  within the step's reach B = sum |w_i| b_i (b_i from the round's cap and anchor) gets the model-only block
  k t^2 n n^T, with t = (B - dr) / B. The energy, gradient, filter and bound are unchanged. It reaches every Hessian
  consumer: the preconditioner diagonal, Hv and its cache, the compiled linearization and the multigrid diagonal.
  The trial projection's H_vv metric keeps the energy's block.
- Its unit case passes: two sheets, one pair entering contact on tick 3. With the margin, tick 3's first line search
  accepts alpha 0.5. With it compiled out, the first alpha is 1/128 (the last trial).
- **It fails the gate set.** The 16^2 rotating-sphere ladder fails in both metrics. The cloth reaches 0.11 mm
  (tick 43) and 0.14 mm (tick 45, H_vv) into the true sphere. On HEAD it stays 0.18 / 0.22 mm clear. The same tree
  with the margin compiled out (`false &&`) gives HEAD's exact figures. So the margin's changed Newton path causes
  it, not codegen. The filter certifies against the samples and hull, not the analytic surface, and the true-surface
  clearance on HEAD is already only about 0.2 mm, against r = 1 mm.
- Every other gate result is the same as before: 142 pass, 20 todo, plus the pre-existing ladder 2 failure.
- **It buys nothing at the game's caps.** The net runs 4 Newton iterations a step. Stalls per 1000 steps
  (`tools/cloth/stall-count.sh`, 1000 steps):

  | Build | Runs | Stalls per 1000 steps |
  | --- | ---: | --- |
  | Margin on | 2 | 2 and 2 |
  | Margin compiled out | 2 | 4 and 1 |
  | Record-only build (what landed) | 1 | 6 |

  That is run-to-run noise. The margin was diagnosed at 30 iterations a step, where it mattered.
- Parked: the full patch is `~/code/me/fluid-lane-n/ogc-margin-kt2.patch` (561 lines, with the unit test). What
  landed is the per-step line-search record and the stall counter (9a984bac7).

**Repo tools added:**
- `tools/gpu/memory-census.ts`
- `tools/cloth/gate-set.sh`
- `tools/cloth/held-conflict-sweep.mts`
- `tools/cloth/bake-contact-field.mts`
- `tools/cloth/stall-count.sh` (9a984bac7)

## Broadside GPU memory with the sails (2026-12-07)

Lane B saw the run's GPU memory peak rise 1.26 GB (3.13 to 4.39 GB) when the sails were attached. Most of that was the
gauge, not the sails: they add 103 MiB of live allocations.

- **Method:** a census of live GPU allocations, by label: createBuffer and createTexture minus destroy, in a copy of
  game-play (`fluid-scratch/games/game-play-mem-n.mts`). Lane B's snapshots sails-off and sails-attach, 120 ticks
  each, check mode, 0 GPU errors. Logs: `fluid-scratch/games/duck-net/mem/`.
- **Live peak:** 1267.0 MiB without the sails, 1370.0 MiB with them (+103 MiB).
- **The gauge is not a per-feature measure.** fluid-gpu-run's figure is IOAccelerator "In use system memory": the whole
  machine, sampled once a second. On these same two runs it read 9.60 GB without the sails and 2.96 GB with them.

| + | Allocation | Owner |
| ---: | --- | --- |
| 32.00 MiB | texture "Cached shadow maps under moving casters" (created only with moving casters) | renderer |
| 29.69 MiB | Cloth batch detector grid | lane N |
| 18.46 MiB | Cloth batch detector dat pairs | lane N |
| 14.42 MiB | Cloth batch solver state (holds both C1 fields, 2 x 4.9 MB) | lane N |
| about 8 MiB | the smaller cloth arenas | lane N |

- The arenas hold 3 slots: the 2 sails plus 1 spare, so an edited document can rebuild while its old self stays live
  (`ClothSystem.create`, `min(n + 1, 16)`).
- The detector pools are per-primitive worst cases (scene-contact.ts: 840 pair slots a vertex, 32 grid entries a
  primitive). Sizing them from measured peaks would save at most about 45 MiB. That is the whole of what the cloth
  side can give. Not done: it needs a ruling (below).
- The candidates the coordinator listed, checked against the census:
  - **16 slots:** no, a batch holds n + 1.
  - **Pools per slot:** yes, but that is 3 x 16 MiB, not GB.
  - **Newton work duplicated:** 1.2 MiB.
  - **Old fluid grids beside C1:** gone since 3cbad6c6.

**C1 offload: landed in 23e5fbfa9** (see the section above).

## Sail cost reconciled, and the floor stop (2026-12-07)

**One exclusive run at HEAD** (`fluid-gpu-run.sh timing`, idle GPU before and after; Broadside, 960 x 540, game-play
SPLIT p50 over the run; scratch `fluid-scratch/games/duck-net/bh-sails.sh`):

| Build | Step p50 | Step p90 | Frame p50 | fps |
| --- | ---: | ---: | ---: | ---: |
| HEAD 7e54035b, no sails | 28.40 ms | 29.34 | 30.59 ms | 32.7 |
| HEAD + sails (batched, run to the caps) | 34.93 ms | 35.91 | 37.30 ms | 26.8 |
| HEAD + sails + floor stop | 33.97 ms | 35.34 | 36.25 ms | 27.6 |

So the sail pair costs 6.5 ms of step batched, and 5.6 ms with the floor stop.

**(a) 11.4 versus 21.3 ms "unbatched".** They measure different things, and neither is the sail pair:
- 11.4 ms is lane G's xctrace GPU-busy of the whole Broadside *step* without sails (25e705d0: busy 30.87 =
  step 11.37 + render 19.42). It's the fluid and Box3D step, not cloth.
- 21.3 ms (and 14.2 batched) is the `CLOTH_TIMING=1` stage span. It samples one frame every 250 ms and encodes it one
  pass at a time with timestamps between, so it's serialised and inflated. It shows how cost moves between
  stages; it doesn't measure the shipped step.
- The unbatched pair in the shipped step was 13 ms of step wall (85f888c8: 29.1 to 42.0 ms, 17% contended). Batched,
  it's 6.5 ms (table above, idle GPU).

**(b) Span is the stage-timed serialised sum, not GPU busy or wall.** The step wall in SPLIT is the wall from
submitting a step to its completion. It includes the previous frame's render, because the queue is serial and
the frame is pipelined: 29 ms of wall without sails roughly equals lane G's 30.9 ms of busy (step + render). Adding
19.4 ms of render to a step figure counts it twice. The 34.93 ms step with sails is about 28.4 of fluid, Box3D and
render, plus 6.5 of sails.

**(c) What's left of the 6.5 ms, and what C1 and the margin buy.**
- The floor stop (below) takes 1.0 ms: 5.6 ms a pair.
- Both sails still run all 4 Newton iterations' kernels. After the floor stop they early-exit (cheap empty
  launches), and the remaining fixed cost is detection (OGC rounds, about half the stage span) and assembly.
- C1 contact field: removes contact-caused alpha-0 stalls on the net (13 to 4 per 120 steps in the agent's run).
  The sails hit almost no contact (dry hull, two spars), so C1 changes little for them. Estimate: under 0.3 ms a
  pair. Its payoff is the net, which doesn't yet reach the floor at its caps.
- The margin: the self-contact stalls go to 0 on the net, but it isn't landable (below). Estimate for the sails:
  near zero, as they converge in 2 or 3 Newton iterations already.
- Redo slots at S = 3 for the sails (lane B's setting): 0.79 ms a document-step on the net. That's the largest
  remaining lever on the sails, and it's lane B's to take.

**Floor stop (approved with conditions; landed in 72df78bc).**
- `solver.newton.stop`: `'tolerance'` (the engine default, the old stop) or `'floor'`. An unknown value fails
  validation and construction.
- The default stays `'tolerance'`, so every gate and catalog scene that names no stop is bit-identical by
  construction, and the 162-test gate set needs no rerun for this change. Changing the default can wait for the
  rerun the margin needs anyway.
- **Lane B:** the sails opt in with `stop: 'floor'` in their Newton settings (`sails.ts`, lane B's file). The timing
  below is with that set.
- Under `'floor'`, Newton and PCG stop when Σ_v (|g_v|² − gFloor_v²) ≤ 0: the gradient is within the f32 floor's
  norm. A dynamic body's own flag (gradientAngular .w) is the stop's flag too.
- Under `'tolerance'`, the values and reduction order are the old ones exactly.

Condition 1, same answer within the floor: `tests/cloth-floor-report-gpu.test.ts`, check mode.
- Setup: the galleon sails (ship-a and ship-b) on swinging ship frames, 120 steps, standard caps (4 Newton x 160
  PCG).
- Before each step, the capped system's GPU state is copied (every storage arena of its batch) into a floor-stopped
  copy and into a capped control. So all three take the same step from the same state.
- The control takes the capped step bit for bit (max 0 m), so the copy carries the whole state.

| Sail | Within the floor (stopped / capped) | Newton median | PCG median (stopped / capped) | \|g\| / floor median (stopped / capped) | max \|Δx\| per step, median / p90 / max |
| --- | --- | ---: | --- | --- | --- |
| ship-a | 119 / 119 of 120 | 3 | 120 / 160 | 0.032 / 0.032 | 5.6e-7 / 1.2e-6 / 7.1e-6 m |
| ship-b | 115 / 115 of 120 | 2 | 80 / 160 | 0.42 / 0.029 | 1.0e-5 / 2.3e-5 / 2.9e-4 m |

- The test asserts max |Δx| per step below the contact radius (1 mm). Both sails pass: ship-b's worst step lands
  0.29 mm from the capped one.
- The residual is reported for each run. ship-b stops at |g| about 0.4 of the floor, and the caps run on to 0.03.
  The floor's |H||x| term is a worst case: gradients here are built from position differences, so the solver can go
  well below it.
- The M-norm bound h²‖g‖_{M⁻¹} (from H ≥ M/h²) is reported but not asserted. For ship-b it allows up to 2.1 mm RMS,
  which says the bound is loose in the soft directions, not that the answers differ: the measured difference is
  0.29 mm.
- An earlier version compared trajectories in lockstep, which drift apart (ship-b 2.6 mm over 120 steps). Any two
  solutions within the floor do that, so it isn't a per-step error. The same-state copy replaced it.

Condition 2, where the time goes:
- Each sail is one PCG patch, so `pcgSolve` is one dispatch, and its stop is a loop break. That saves real ALU time
  (PCG median 120 and 80 against 160 at the caps).
- After the floor stop, the step's remaining Newton iterations are still encoded, and their kernels exit at once.
  These are cheap empty launches.
- No indirect dispatch, and no CPU-encoded counts from a readback. So nothing can be stale: every decision is made
  on the GPU within the step.
- Measured: step 34.93 to 33.97 ms, frame 37.30 to 36.25 ms (table above).

Condition 3, the net stays bit-identical: `NET_NEWTON.stop = 'tolerance'`.
- The net reaches the floor on 0 of 136 steps at its caps. It changes to `'floor'` after C1 and the margin.
- Regression: `lib/cloth/floor-report.test.ts` checks that the net uses the tolerance stop and that both stops validate.
- A/B on the GPU (`fluid-scratch/games/duck-net/netid/`): the coupled dry net with swinging poles for 120 steps.
  HEAD twice and the tree twice give identical positions.

Condition 4: the reconciliation is (a) to (c) above.

**C1 and the margin.**
- C1 field: rebased onto HEAD, not landed. It needs a ruling.
  - Patch: `fluid-scratch/games/duck-net/c1-field-head.patch` (11 files, +1075/−56). It applies cleanly on 72df78bc.
  - Batching: the fields sit in each document's own state slot, after its cut records. The two sails still share one
    batch.
  - It drops the cloth's copies of the fluid's sampled grids: the galleon goes from 17.5 MB to 4.9 MB, while the duck
    goes up from 0.15 to 0.85 MB and the pole from 0.10 to 0.84 MB.
  - The patch's regressions include a sail-in-batch test with a kinematic sampled duck, FD gradient and Hessian
    checks, a cut-and-undo cache test and a three-cut hull test (the last added to lane B's `broadside.test.ts`).
  - Checks: types clean, unit tests 0 fail; GPU check runs `cloth-batch-gpu` 4/4, `cloth-contact-field-gpu` 2/2 and
    `cloth-external` 8/8.
  - Galleon build: 3.5 s at a 10 mm cell (CF=1), raw |∇d| p10 0.97. 0.8 s at 20 mm (CF=2, the load-budget
    default), raw p10 0.88, under the 0.9 bar. 78% of the points under 0.9 lie within a quarter cell of the
    distance's own medial axis (gaps and creases finer than 20 mm, which a smooth field rounds off). Away from it,
    p10 is 0.96. A CF=1 build under 1 s would need a GPU or worker build.
  - Contact alpha-0 stalls on the net drop from 13 to 4, not 0. The 4 left are vertices entering contact (curvature
    along the step), which is the margin's case, not the field's.
  - Rulings needed: CF=2 or CF=1 for the galleon (I recommend CF=2: the load hitch matters more than sub-20 mm
    creases); and whether C1 lands with the 4 entry stalls left to the margin.
- OGC activation margin: not landable, and needs rulings.
  - On the final build, the ladder rotating-sphere gate halts with heldConflict at tick 46. The same binary with the
    margin never taken halts the same way: the same tick and the same held pair (cloth vertex 136 against solid
    samples), with no margin vertex at all. So the trigger is the ulp-level codegen change from compiling the extra
    shader code, not the margin's effect. The held-round path on that scene is sensitive at ulp level. That's
    an OGC issue that predates the margin. It's the certified fail-safe firing, not an intersection.
  - The implementation scales the margin's Hessian by k·t², not k. That's a deviation from the approved form.
  - Bit-identity holds only against the same binary with the margin never taken (condition 4 of the margin ruling).
  - Frame-contact stalls swing between 5 and 26 per 1000 steps.
  - Rulings needed: whether the hvv sphere halt blocks landing, and k·t². Then a full 162-gate rerun.

**Coordinator rulings (2026-12-07), and what landed.**
1. Floor stop opt-in: agreed. The default switches only after the full gate rerun.
2. C1 field: landed in 3cbad6c6 at a 20 mm cell for the galleon (0.8 s build, raw |∇d| p10 0.88; the shortfall is in
   gaps and creases finer than 20 mm).
   - It's a strict improvement: every non-descent stall gone (8 to 0), exact against FD, faster (net cloth span
     −0.62 ms), less memory (galleon 17.5 to 4.9 MB).
   - **Open:** the 4 contact stalls left are entry-into-contact, which is the margin's job.
   - **Follow-up:** move the field build off the load path (bake it with the asset, or build it in a worker before
     the sails attach), then switch the galleon to 10 mm. Cuts stay analytic on top, so a baked field stays correct
     after edits.
   - Checks: unit 2905 / 0 fail. GPU check 15/15: cloth-batch-gpu (with the sampled duck sweeping a sail),
     cloth-contact-field-gpu, cloth-external and the floor stop. Lane B has been told it's on HEAD with batching.
3. OGC margin: doesn't land. The rotating-sphere gate halting at tick 46 with the margin compiled in but unused
   shows that the certified OGC path breaks on a 1-ulp rounding change: a pre-existing robustness bug in the
   guarantee, which outranks the margin.
   - **Next:** find the comparison that flips, fix it exactly (a bound rounded conservatively, not a widened
     tolerance), then re-test the margin on top.
4. k·t² versus k: the margin must use literally the expression active OGC pairs already use in the same Newton
   Hessian. If that's k·t², it's what was approved. This is being checked.
5. The net's iteration cost: re-priced with C1 on HEAD (below).

**The net re-priced with C1 (ruling 5).** One exclusive run, A B A B. A is 7a915fa3 (before C1), B is it plus C1
(the landed 3cbad6c6). Script: `fluid-scratch/games/duck-net/net-c1-price.sh`; output: `net-c1-price.out`.

Duck Net level 3 played round (net player, 960 x 540, pipelined, 300 ticks):

| Run | Step p50 | Step p90 | Frame p50 | CPU p90 |
| --- | ---: | ---: | ---: | ---: |
| A1 | 48.09 ms | 55.73 | 53.07 | 7.38 (contended) |
| B1 | 45.32 ms | 50.45 | 50.35 | 6.15 |
| A2 | 43.86 ms | 48.19 | 46.97 | 2.13 |
| B2 | 42.55 ms | 46.72 | 45.58 | 2.06 |

- The clean pair (A2, B2): step −1.3 ms, frame −1.4 ms (21.3 to 21.9 fps). The first pair says −2.8 ms, but its A
  run was CPU-contended.

Net probe, cloth stage timing (serialised, so it's for shares between stages, not wall time), 90 steps, median span:

| Run | Span | Detect | Assemble | PCG | Line search | PCG iterations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 / A2 | 9.57 / 9.18 | 2.49 / 2.16 | 0.85 / 0.72 | 3.34 / 3.28 | 0.46 / 0.39 | 160 |
| B1 / B2 | 9.04 / 9.11 | 2.23 / 2.16 | 0.79 / 0.66 | 3.08 / 3.08 | 0.39 / 0.39 | 160 |

- What the iterations cost: the net still runs every step to its caps, 4 Newton x 40 PCG = 160 PCG iterations,
  with C1 as without. PCG is about 3.1 ms of the step's cloth work, and assembly plus line search about 1 ms more.
- C1 cheapens each iteration (one tricubic read against a trilinear read plus a 6-tap gradient), but it doesn't
  remove iterations. The probe's billows test fails in all four runs, as known at 90 steps (the shortened run).
- Why the count doesn't drop: at these caps the net reaches the floor on 0 of 136 steps, so the floor stop saves
  nothing, and the net keeps 'tolerance'. In the C1 agent's runs, reaching the floor took 30 Newton x 400 PCG and
  got 119 of 136 steps.
- What does bound the count: the 4 entry-into-contact stalls (the margin's case, now behind the OGC robustness fix),
  the 5 trust-region rejections near the f32 floor, and the coupling term (about 2.3 ms of the 3.1 ms of PCG, see the
  resume list).
- Next lever: after the OGC fix and the margin, measure how many Newton iterations the net actually needs to reach
  the floor, then set its caps from that measured peak rather than 4 x 40.

## Duck Net whole-frame gate at HEAD: the frame does not fit (2026-12-07)

**The round.** A snapshot of HEAD 226f05e21 (`tools/games/snapshot.sh n-head-226f`), so other lanes' uncommitted
woodland and game-surrounds work is not in it. Settings:
- `duck-net-3`, 900 ticks, PIPELINE=1, 960 x 540, timing mode, GPU idle before (6% max);
- played by `PLAN=duck` (`tools/games/duck-plans.mts`, new): the player's own inputs (possess, pointer ray, dip and
  tip buttons) on the autopilot's 12 s sweep;
- the net at its game caps (4 Newton x 40 PCG, 2 redo rounds).

SPLIT, against 16.7 ms:

| ms | p50 | p90 |
| --- | ---: | ---: |
| period | 43.82 | 48.66 |
| frame | 43.75 | 48.61 |
| step | 40.61 | 45.43 |
| CPU encode | 2.03 | 2.25 |

- The step includes the wait for the previous frame's render, because pipelined renders are not awaited.
- The 3 GPU errors in the log (`nb-brick.present.*` used after destroy) come after REPORT, at teardown.

**The split.** An xctrace capture of the same round: 300 ticks, `tools/games/xt/capture.sh n-duck3-226f`, period
p50 45.06. Per-frame GPU-busy unions, frame to frame on the fluid's part 2, 297 frames:

| GPU busy a frame, ms | p50 | p90 |
| --- | ---: | ---: |
| frame wall | 45.16 | 47.86 |
| all work | 41.97 | 44.53 |
| net (cloth command buffers) | 19.09 | 21.30 |
| fluid (nb-brick, isosurface) | 10.35 | 10.79 |
| render (everything else) | 23.36 | 25.81 |
| fluid + render | 33.72 | 36.21 |
| net alone (all less fluid + render) | 8.20 | 9.34 |

- The frame is GPU-bound: the GPU is busy 42 of 45 ms.
- The net's interval (19 ms) is long because under PIPELINE=1 it shares the GPU with the previous frame's render
  passes. 10.7 ms of it overlaps other work.
- What the net adds is 8.2 ms. The stage-timed net probe at HEAD agrees and has not moved since 12-06:
  - span 9.24 ms, detection 2.23, PCG 3.15 (160 iterations), assembly 0.72, line search 0.33, filter 0.20, other
    0.98 (contended, 9% before);
  - the 12-06 table's 7.29 ms was the step before pipelining overlapped it.
- The largest render passes, own ms a frame (`overlap.mts`):
  - layered water optical composite 10.5;
  - woodland voxel surface mesh rasterization 7.9 (0.4 in Dam);
  - sparse voxel dry lighting 2.4;
  - scene reflections 1.4;
  - shadow casters 1.6;
  - AO and visibility 1.4.
- The fluid's step: part 2 6.9, part 1 2.3.

**What it means.** The net cannot close the gap by itself: with it free, fluid plus render would still be 33.7 ms of
GPU, twice the frame. The term-level and launch-level net levers were priced and exhausted (resume list item 1).
With the net alone in its scene, batching shares nothing. The largest single exact item is outside lane N:
- the woodland voxel mesh raster: 7.9 ms against 0.4 in Dam, scenery cost, requested in progress-scenes.md on 12-06;
- the water composite: 10.5 ms (lane G).

Brought to the coordinator before anything is changed. The probe's billows dryness failure is still there, now
0.014 against the duck's 0.004 N s weight (left alone).

**Re-timed at HEAD 391e46085 (user ruling: about 30 fps accepted; done at 33 ms or less).** Quiet GPU (10% max
before; an earlier attempt that started at 98% busy was discarded), same round and settings, snapshot
`n-head-391e460`. Period p50 33.79, p90 37.50; frame p50 33.73; step p50 30.59 ms. 0.8 ms over at p50.

Split (xctrace `n-duck3-391e`, 300 ticks, period p50 33.82, GPU busy a frame p50):

| ms | p50 | p90 |
| --- | ---: | ---: |
| frame wall | 33.82 | 35.29 |
| all work | 31.14 | 32.66 |
| net (cloth command buffers) | 12.69 | 14.04 |
| fluid | 10.29 | 10.77 |
| render | 13.36 | 14.64 |
| fluid + render | 23.72 | 25.12 |
| net alone | 7.40 | 8.03 |

- 86658c86e halved the water composite (10.5 to 5.5 ms own).
- The woodland voxel mesh raster is now 2.95 ms own, not 7.9. Only 0.47 ms of it overlaps nothing, so cutting it alone
  is unlikely to close the 0.8 ms.
- The fluid step (part 2 7.0, part 1 2.4) overlaps nothing.
- The GPU is idle 2.3 ms a frame (`gaps.mts`). 1.65 ms of that is in front of the cloth's command buffers:
  - 0.96 ms from the isosurface extract to the cloth's first chunk (0.50 ms the CPU not yet encoding it, 0.25 ms
    encoding, 0.21 ms committed but not started);
  - 0.69 ms between cloth chunks (0.43 ms of it the CPU still encoding the next chunk).
- The cheapest exact lever: the net's submission is CPU-encode-bound, and the GPU waits on it. Rebalance the chunked
  frame (`ClothSystem.encodeFrame`'s split points) so the first chunk carries enough GPU work to cover the next
  chunk's encode. It is scheduling only (the same launches in the same order, bit-identical) and worth up to about
  1.6 ms against the 0.8 ms gap. Brought to the coordinator; not built.

**Gameplay, scripted rounds (2026-12-07; check mode, clones of the HEAD snapshot with lane N's patch).**
- Tip side, fixed: the tip used to raise the right (+z) pole, so a catch poured toward -z, away from the basket on the
  +z bank. The net could not put the low pole over the bowl (that needs centre z 0.7 against maxZ 0.5).
  - The net now has `tipPole` ("right" by default, or "left"; any other value fails validation). Duck Net sets
    "left", so the catch rolls out over the bank-side pole.
  - Regression: `scenes.test.ts`, "a tip raises the tipPole ...". On every level, a tip raises the left pole and the
    low pole can reach over the basket.
- `PLAN=hunt` (`tools/games/duck-plans.mts`) plays to score: it picks a reachable rubber duck, dips upstream of it,
  scoops along +x (the net's open ends face x), lifts, carries until the low pole is over the bowl, and tips. It logs
  `HUNT` lines.
- The ducks circle the upper creek for the first 15 s, some drifting upstream toward the spring (x -1.4). Over a 30 s
  round 3 reached the falls, so the current develops late. Cause, not yet measured: the spring is a 4 cm near-bed jet
  at 1.1 m/s (y 0.54 under a 0.6 surface), and that drives a recirculation cell whose surface flow runs back upstream.
- Catches work. duck-8 was lifted to y 0.76-0.80, centred in the net, in two of three rounds.
- **Carry loses the duck at once.** Within 0.33 s of moving the net sideways (+z, across the poles) the duck was back
  at the water at the same x and z. That was the same with the default hands (`response_s` 0.06, `maxSpeed`
  1.6 m/s) and gentler ones (0.25 s, 0.6 m/s), so the net seems to move out from under it.
  - This may be the cloth-duck contact rather than handling. It would be the net showing up in play.
  - The net probe's billows dryness failure (the lifted duck still taking fluid impulse) may be the same defect.
  - Next: a close probe of lift and carry (duck depth against the cloth, contact pairs, any penetration).
- 0 ducks landed so far.

**Carry loss: a contact defect, fixed in the solver (2026-12-07).**
- Probe: `net-coupling.test.ts` with the net played as the game plays it (`DUCK_NET_PROBE_CARRY=dz`, possessed,
  pointer, dip action), traced with `DUCK_NET_PROBE_TRACE=a-b`. The trace's `faceLeast` is new: the least signed
  distance over each triangle's 6 x 6 barycentric lattice, not only the vertices.
- Cause: body contact (the external terms: ducks, poles' shapes) was a penalty on the cloth's vertices alone. The
  probe net's cells are 3.8 x 4.1 cm (5.6 cm diagonal) around a duck whose bottom radius is about 3.25 cm, so
  the faces cut 1-2 cm into the duck between vertices while every vertex sat outside it. Carried sideways, the
  netting crossed the duck in about three steps (`faceLeast` -0.02 to +0.033 m) and dropped it back in the water.
- Fix (`external-wgsl.ts`, `gpu-newton-wgsl.ts`, `gpu-solver.ts`): each face adds seven contact points (two on each
  edge at thirds, and the centroid; edge points weighted 1/2, shared by the two faces). The vertex point and its faces'
  points each carry kc / 9 (`CLOTH_EXT_POINTS_PER_VERTEX`), so the areal stiffness is the document's. Corner 0 owns a
  face's energy, its body sums (Schur blocks) and its reaction; every corner gathers its share of g and H. The trial
  energy (`nwTrial`) and the assembly's off-diagonal blocks include the face points, and contact onset counts them.
  - At the full kc on every point the rest penetration fell toward 0.06 um. The sheet-on-box onset then flickered
    every other step (BDF2 restart each time) and two external tests failed (the box carried 0.206 of 0.177 N). The
    flicker is already at HEAD (reaction 1.004 / 1.04 alternating). It grows as the rest penetration nears f32 ulps.
- Result: the trace's `faceLeast` stays at -1.8 mm or more, and the duck rides the carry.
- Regression (`cloth-external.test.ts`): a 2 cm ball pushed between the vertices of a 6 cm cell sheet.
  - HEAD: passes through, faces 16.7 mm inside the ball.
  - Fixed: lifts the sheet, faces at most 1.24 mm inside.
- What's left is frictionless contact, not penetration:
  - A duck caught mid-trough keeps the current's drift along the trough, about 0.2 m/s. On frictionless netting it
    slides out of an open end during the carry: 0.5 m in 1.8 s with dz 0.2 m.
  - The played-carry gate, "a duck caught mid-trough stays in the net when carried sideways at play speed" (lift at
    2.5 s, carry 0.2 m), is a TODO until the body contact has friction. Scene solids already have IPC lagged friction.
  - Asked the coordinator: friction in the body contact (recommended) or closed trough ends.
- The billows dryness failure is a different cause: the autopilot's carry runs along x, out of the trough's open ends.
- A Level 3 hunt round with the fix (n-hunt4) caught nothing: the scoop pushed each duck ahead, as in the pre-fix
  round n-hunt3. So it didn't test the carry. The scoop's catch varies from round to round (n-hunt2 caught).

**The chunk rebalance is moot.**
- In an interactive scene the cloth step is one command buffer: the coupling step calls `encodeFrame(..., chunked
  false)`. In the n-duck3-391e capture it encodes 11.5-13.5 ms into the frame and starts on the GPU at 17.3, behind
  the render's command buffers.
- The 1.65 ms of idle sits in front of the render frame's command buffers, not between cloth chunks (`frameseq.mts`,
  `gapctx.mts`):
  - after the water isosurface extract, the next command buffer (an empty blit) is encoded 0.4-0.7 ms after the GPU
    goes idle;
  - then the render's first buffer.
- That's the host loop's CPU latency from the end of the step to the render (lane G / the host). Nothing in the cloth
  encode can fill it.
- Cost of the face points: the net probe's cloth span went from 10.36 to 12.91 ms (+2.6 ms; assemble +0.79, PCG
  +0.79, other +0.59). These are single runs in timing mode with pass timestamps, which distort, and an unchanged
  stage moved 0.5 ms between runs.
  - Most of the probe's sampled steps have no duck contact, so this is the larger kernels' fixed overhead.
  - Two exact reductions moved nothing measurable, so they're not landed: a face cull by the shape's distance at the
    centroid, and a 15-float coupling block in pcgSolve's register cache.
  - Next: an undistorted per-kernel trace (xctrace) of the probe, then the played round's frame against 33 ms.

**Face points: per-face contact records (2026-12-07).**
- Cost probe: removing the face code from `extBlock` and `extFaceTouches` alone cut the probe's span by 1.2 ms
  with no duck in contact. The cost was code size, not work: the sampled body's B-spline SDF sampler was inlined
  into the single-workgroup kernels (pcgSolve, nwGradient) in every face loop.
- Fix: `extFaceEvaluate` runs once per face per Newton iteration, in `nwFaces`, and once more before the step-end
  kernels (`extFaceEval`). It stores each face's contacts as records (n, pen) with tags q + 8 f, up to
  `CLOTH_EXT_FACE_CAP` = 14 per face. Every consumer at the iterate reads the records: the gradient, the
  assembly's face blocks, the coupling block, the body sums and the reaction. The line search still evaluates the
  trial pose, behind a per-frame bounding mask. A face that overflows its records sets status bit 4, which fails
  the step explicitly (`cloth-face-contact-overflow`).
- Net probe, interleaved timing pairs: 11.93 / 11.93 ms per step, against 10.09 / 10.36 for the parent without
  face points. The mask-only build measured 13.37 / 13.70 against a probe at 12.39 / 12.32.
- Gates: cloth-external 9/9; gate set 144 pass, 20 todo, 1 fail (ladder 2, already failing at HEAD).

**Body contact friction: IPC lagged friction (2026-12-07, coordinator ruling (a)).**
- Model: the scene solids' model (ogcFriction), lumped per vertex.
  - At each step's start, `extFrictionLag` (after the frame pass) freezes, per vertex and frame: the normal force
    lambda (the vertex point's kc pen plus its face points' shares mu w_v kc pen, at the frame's start pose), the
    lambda-weighted normal, and x_t in the body's coordinates.
  - Over the step: D = mu lambda f0(|u|), with u = T (x - (c + R y)) the slip against the body's material point.
    eps = eps_v dt, with eps_v = 1 mm/s (`CLOTH_FRICTION_EPS_V_M_S`, now also the source of
    CLOTH_SCENE_CONTACT.epsV_m_s).
  - The gradient and PSD Hessian go into `extSystem`, D into the line search's `extEnergyAt` (at the trial body
    pose), and the coupling block into `extBlock` (l += Mf, t -= Mf [R y]x).
  - A dynamic body takes friction in `extBodyPrep` (F += g, tau += R y x g, J^T Mf J). The pair's momentum is
    therefore conserved by the joint solve. A kinematic frame's reaction adds g in `extEnd`.
  - mu is the frame's `friction`, the body's own coefficient: clothStepFrames passes `body.description.friction`,
    as the cloth on the scene's moving solid already does. Duck 0.6, basket 0.6.
  - Each vertex holds 3 frictional frames (`CLOTH_EXT_FRICTION_SLOTS`). More fail explicitly (status bit 8,
    `cloth-friction-overflow`).
- Regressions:
  - `cloth-external.test.ts`: a sheet on a flat box with gravity tilted (the reverse of a body on a tilted sheet),
    mu 0.5.
    - tan theta 0.3 holds: it creeps 0.367 mm/s, against the analytic (1 - sqrt(1 - tan theta / mu)) eps_v = 0.368,
      and the box carries 1.0000 x the downhill weight.
    - tan theta 0.6 slides at 0.8412 m/s^2, against the analytic g (sin theta - mu cos theta) = 0.8412, and the box
      takes 1.0000 x mu N.
    - A negative friction value fails explicitly.
  - `net-coupling.test.ts`: the carry gate (lift at 2.5 s, carry 0.2 m) passes with its todo removed. Carried at
    1.58 m/s, the duck ends 0.4 mm from the poles' centre in z and 1 cm from it in x. The billows test passes in
    the same run (its dryness check is flaky: the records tree also passed it once).
- Cost: net probe, interleaved pairs, 11.67 / 12.58 ms per step with friction against 12.39 / 12.78 without. No
  measurable cost.
- Gates on the friction tree: cloth-external 10/10; the net-coupling billows and carry tests pass; gate set 140
  pass, 17 todo, 1 fail (ladder 2, as at HEAD).
  - The gate run's cloth-system.test.ts process died with SIGSEGV in Dawn's `AsyncRunner::Reject` (a rejected
    promise), at the run's end. The runner saw another process using the GPU at 85% then, and there were no Metal
    aborts in the log. Rerun alone, the file gives 15 pass and its 3 known todos.
- Played round (duck-net-3, PLAN=duck, 900 ticks, 960 x 540, timing mode, single runs):

  | Build                     | period p50 | step p50 | period p90 |
  |---------------------------|-----------:|---------:|-----------:|
  | Parent, no face points    |      32.46 |    29.45 |      34.10 |
  | HEAD ee4f27ec5            |      36.17 |        — |          — |
  | Bounding mask             |      36.05 |    32.96 |      37.73 |
  | Records                   |      34.47 |    31.37 |      39.01 |
  | Records + friction        |      35.23 |    32.09 |      40.65 |

  Records + friction is still over the 33 ms bar. Friction's +0.76 ms over records is one pair of single runs. It
  may be the play itself: with friction the netted ducks stay in contact longer. The face points still cost about
  2 ms of the round over the parent.

**Played round re-timed, and the exact trim tried (2026-12-08).**
- Quiet re-time of HEAD c74c75c45 (duck-net-3, PLAN=duck, 900 ticks, timing mode; GPU 0% over 5 samples before):
  period p50 35.06, p90 46.63 ms; step p50 31.97, p90 43.34; host CPU 1.92. Still over 33 ms. The step is the
  fluid (about 9.4 ms of GPU, 2026-12-07 capture) plus the cloth (net probe span 11.3 ms at HEAD against 10.1-10.4
  for the parent without face points), plus the render's 3 ms raster and the host latency in front of it.
- The exact trim left after the face records: the iterate's consumers (extBlock in pcgSolve's cache, extCouples,
  extSystem, extEnd, extBodyPrep) still inlined the sampled body's SDF for the vertices' own points. Tried: per-vertex
  contact records (up to 4 frames each, written beside the face records in nwFaces and extFaceEval), read by every
  consumer at the iterate. Exact, gates pass (cloth-external and net-coupling 13/13).
  - Net probe, interleaved pairs against HEAD: 11.93 / 11.40 ms per step against 11.34 / 11.27. PCG did not move
    (4.52 / 4.26 against 4.39 / 4.13). No gain, so not landed; the patch is kept at
    `fluid-scratch/games/n-vrec1.patch`.
  - So no exact trim is left in the face points: what they cost now is their work (seven points a face evaluated
    each Newton iteration, and the face blocks in the assembly), not code size.

**Chunk rebalance built and timed: no gain (2026-12-08).** The coupled (played) step now encoded with chunking on
(`encodeFrame(..., chunked = !timer)` at system.ts's coupled step). Each Newton iteration is submitted as it's
encoded, and the reactions follow in the frame's last buffer: the same launches in the same order, only the submit
boundaries move. Played round (duck-net-3, PLAN=duck, 900 ticks, timing mode, GPU 0% over 5 samples, clones of
HEAD e3f780fa4, interleaved):

| Run | base period p50 / step p50 / period p90 | chunked period p50 / step p50 / period p90 |
|-----|-----------------------------------------|--------------------------------------------|
| 1   | 39.61 / 36.83 / 50.32                    | 38.67 / 36.04 / 42.91                       |
| 2   | 34.80 / 32.14 / 38.40                    | 35.59 / 32.96 / 44.52                       |

The base moved 4.8 ms between its own runs, and chunking doesn't separate from that. This fits the 12-07 trace: the
idle is the host's latency in front of the render, not the cloth's encode. Not landed. (The final body states differ
between the two base runs too, so the pipelined round can't show bit-identity by hash; the change is exact by
construction.)

**The spring's recirculation, measured (2026-12-08).** `PLAN=drift` (`tools/games/duck-plans.mts`) plays nothing
and logs each duck's x, z and y once a second. Level 3, 30 s rounds in check mode (clones; the scene changes are
probes, not landed):

| Spring                                                     | Rubber ducks after                                  | Lost over the falls |
|------------------------------------------------------------|-----------------------------------------------------|---------------------|
| HEAD: 4 cm jet at mid-depth, 1.1 m/s along +x (5.5 L/s)     | 4 of 6 back upstream at x -1.2 to -1.47 (net minX -0.95) at 25-29 s | 2 by 30 s |
| Bed upwelling r 0.2 m at the creek's head, same 5.5 L/s     | none upstream; 0.2-0.3 m/s downstream               | 5 by 16 s (lost)     |
| Bed upwelling, 2.24 L/s                                     | none upstream; 0.2 m/s first 10 s, 0.08-0.11 after  | 5 by 24 s (lost)     |
| Bed upwelling, 2.24 L/s, creek started at the steady head (0.578) | none upstream; still about 0.2 m/s           | 5 by 23 s (lost)     |

- Cause of the recirculation: the jet sits below the weir crest (0.54 against 0.56). Its entrainment returns along
  the surface, back upstream toward the spring, out of the net's reach.
- Why a gentler spring is not slower: in this inviscid creek the outflow leaves as a surface layer, only the head over
  the crest thick, riding on a dead pool below the crest. The ducks ride that layer at about Q / (b head), and the head
  goes as Q^(2/3), so their speed goes as Q^(1/3). 5.5 L/s gave 0.3 m/s and 2.24 L/s still 0.2 m/s. The jet's
  recirculation is what kept the ducks in the creek.
- So it's a level-design choice, not a fix to land. Either keep the jet and extend the net's reach (minX) toward the
  spring, or take the upwelling (no recirculation) and pace the round by releasing ducks from upstream over time,
  since a duck crosses the net's zone in about 5-10 s. Brought to the coordinator.

**Bed spring and staggered release landed, and the hunt scores (2026-12-08).** The coordinator's ruling: take the bed
upwelling (no recirculation), and pace the round by releasing ducks from upstream over time.
- The spring: a 0.2 m disc in the bed at the creek's head (`markers.spring {center, radius}`), welling straight up at the
  level's `spring_L_s` (`DUCK_NET_ROUNDS`: 1.2 / 1.8 / 2.6 L/s; `duckNetSpring`, which throws on a non-positive flux).
- The release is the duck's own behaviour (`duck.ts`: `release_s`, `tossX/Y/Z`, validated ranges; unknown keys fail).
  - The rubber ducks wait in a row on the -z bank, out of the net's reach.
  - At `release_s` each takes one impulse m (toss - v), with m its proxy boxes' mass (`duckMass`). The toss is a 0.4 s
    ballistic arc onto the spring (`duckNetToss`).
  - Per level `release {first_s, interval_s}`: 2 s then every 6 / 5 / 4 s, in id order.
  - The rock ducks lie on the bed from the start, where they lay before: tossed in, they would sink onto the spring's
    disc.
- Regressions (`verification/release.test.ts`, plus scenes.test.ts):
  - the spring's pi r^2 |v|, and the nozzle's discrete aperture flow (`createInflowGridBoundary`), equal the config's
    flux; the disc lies in the bed;
  - the schedule (first + k interval); the bank queue is out of reach; each toss lands on the spring;
  - the duck's runtime: no command before its release, exactly one impulse m (toss - v), none after; release 0 never
    tosses; invalid settings fail;
  - the tip's clearances (below).
- Drift (`PLAN=drift`, seconds afloat in the net's x range [-0.95, 0.47]; no player):

  | level | rubber ducks | time in the zone, s | most in the zone at once | lost (no player) |
  |---|---|---|---|---|
  | 1 | 5 | 10, 9, 7, 8, (5: cut off) | 2 | 4 by 31 s |
  | 2 | 5 | 9, 6, then 19, 22, 17 | 3 | 5 by 43 s |
  | 3 | 6 | 7, 10, then 34, 33, 32+, 13 | 4 | 5 by 50 s |

  Level 1 meets the ruling: 5-10 s each, at most 2 in reach. On levels 2 and 3 the first ducks do too. The later ones
  circle in the boulders' wakes (level 2's boulder at x -0.35; level 3's two), which is the levels' design (a split,
  churning stream). If that reads as too crowded, the knob is the interval, not the physics.
- The net's handling, fixed on the way (all lane N):
  - Carry height: `carryY` was bank + 0.2 = 0.92. The catch rode at about 0.80, so the bowl scraped the bank's edge and
    the duck rolled back into the creek. Now bank + 0.28 = 1.00, with the catch at about 0.89.
  - It can't go higher: a tip's raised pole must keep the netting inside the container (1.12 m). The container's lattice
    is the cloth's solid field, and leaving it fails the step (`net: contact failed: solidBounds`, met at carry 1.07 +
    tipLift 0.3).
  - The tip: `tipLift` 0.1 and the new `tipDrop` 0.15. Lifting one pole alone dragged the poles together, and the catch
    lodged against the low pole.
  - The hunt player now goes back to picking after a missed scoop. It also carries at 0.35 m/s (`CARRY_M_S`): swung to
    the basket at about 1.4 m/s, the catch slid out of the trailing open end.
- Pools: particles re-authored from 12 rounds, the hunts played to scene.duration_s: 31033 / 32663 / 36830. The
  spring's water keeps arriving until the round's end, so the old 24339 overflowed after a round
  (`PARTICLES (info 0x5f3a)`, 24378).
- **Hunt scores (`PLAN=hunt`, full-length rounds with all of the above): 0 landed on every level.** Every round was lost to
  the falls (the limit: 4 on level 1, 5 on levels 2-3).
  - Level 1 carried a catch all the way to the drop, high and dry.
  - The cause is the basket: Codex's race basket (`duck_net_scenery.py:829`, at HEAD) is a 0.403 m wide, 0.40 m tall
    willow basket, placed 8.7 cm further +z than the marker. Its rim is at 1.12, the container's top. The basket entity
    (the scoring zone) assumes a 0.26 m bowl with a 0.12 m rim.
  - Its collision volume stops the net's low pole at z 0.41. The poles squeeze to 0.13 m apart and the net yaws about
    35 degrees. The catch hangs at z 0.33, outside the bowl (z 0.46-0.72), and no carry can lift it over a 1.12 m rim
    inside a 1.12 m container.
  - The fix is the asset: a race basket about 0.26 m wide and 0.12-0.15 m tall, at the marker.
- Earlier rounds on the way (old carry or old player; 0 landed each): level 1 lost 4 (and overflowed the particle pool
  after the round), level 2 lost 5, level 3 lost 4.
- The bank queue: the waiting ducks sit at x -1.54 to -0.89, z -0.37, y 0.77. The -z bank's mossy rocks (scenery
  parts at x -1.50 and -1.05, z -0.36 to -0.39) overlap the row: ask Codex to keep that strip clear.

**Open items, not fixed now unless they show up in play:**
- HEAD's sphere clearance:
  - in the rotating-sphere ladder the cloth's least true distance to the analytic sphere is about 0.2 mm
    (1.8e-4 m, 2.2e-4 m with the H_vv metric) against r = 1 mm;
  - the OGC filter certifies against the samples and the hull, not the analytic surface. The parked k t^2 margin
    widened exactly this.
- C1 ladder 2: a strip stretched past its strain limit, half on a ledge, does not settle as required. It failed
  before the margin and still fails on HEAD (gate set 142 pass, 20 todo).

## The basket's bow, the bowl check, and the body roster (2026-12-08)

**What stops the net is the bow handle.** The bowl itself matches the entity. Probe of `brook-race-basket`'s sampled
geometry in the basket's frame (origin y 0.718):
- Bounds reach y 0.363.
- 17 of the 66 proxy boxes stand over the bowl's footprint above the rim, the highest to 0.306.
- The highest solid over the footprint is at 0.294 (x -0.015, z -0.072): world about 1.01, leaning toward -z, the
  side the net comes from.
- Inside the bowl, 1 sample in 800 is solid.

Clearing the bow would need the poles above about 1.15, which is over the container's top (1.12): the netting must stay
in the cloth's solid field. Request filed in progress-scenes.md (d5d49d84c, numbers corrected in ff009b94a): take the
bow off, or keep side ears under rim + 0.06; keep the bowl; clear the -z queue strip of mossy rocks.

**The scoring bowl is checked against the model (eed9609e2).** `basketBowlFit` (duck.ts) measures:
- the floor's top and the rim, down columns;
- each wall's inner face, out from the axis at mid-height;
- the interior's solid fraction;
- the highest solid over the footprint.

`basketRuntime.body` throws when the model and the entity's bowl disagree past `BASKET_FIT`:
- floor or rim more than 2.5 cm off;
- a wall face more than 2 cm inside or 5 cm outside the box side;
- more than 2% of the interior solid.

The space over the bowl is measured but is not a fit problem. The measurement corrected the entity: the bowl's axis is
(0, 0), measured as faces 0.158 (x) and 0.164 (z) out from it. The old (0.015, 0.018) was the bounds' centre, pulled off
by the bow. Defaults are now axis (0, 0), rim 0.11 (the model's rim measures 0.098), floor -0.09. The measurement takes
6 ms and is memoised per bowl.

`basket-fit.test.ts`:
- every level fits and builds;
- seven moved, resized, raised or sunk bowls fail by name, and their bodies refuse to build;
- a todo: nothing over the bowl above rim + 0.06 (the bow reaches 0.294 today).

Clone gate at d5d49d84c: check:types clean; test:unit 2286 pass, 0 fail, 1 todo.

**Level 3's body limit.**
- `Box3DWorld.create` defaulted to 12 physical bodies. That default dates from 2026-10-18 and is older than the shared
  GPU rigid roster (`GPU_RIGID_BODY_CAPACITY` 24, 2026-11-02), which the raster, the fluid coupling and the cut atlas
  already take.
- Level 3 has exactly 12: two poles, the basket and nine ducks (the falls are a sensor).
- The default is now the roster, and the error names the count.
- `body-roster.test.ts`: 24 ducks build and 25 fail explicitly. Every level fits the roster and the net's 16 contact
  frames (`CLOTH_EXT_FRAMES`), which is now Duck Net's binding limit.

**The editor's sampled-body gap: fixed in 5326e96e6 (coordinator's ruling, 2026-12-08).**

The gap: `visibleToolSurface` (lib/core/voxel-editor/surface.ts) did not pick the sampled-volume bodies that
`interactionScene` adds (the interactive ducks, poles and basket). A pen ray passed through a drawn duck or basket, and
the stroke carved the bank behind it, which breaks the AGENTS.md contract.

- **Picking.** `sampledBodySurfaceAt` (core/rigid-surface.ts) ray-casts every interactive sampled-volume body with its
  live cuts, at its published pose when there is one. Nearer than a voxel, scenery or rounded-plate hit, it wins
  (cloth still wins nearer still). The hit carries `rigidBodyId` and the new `entityId`. Core cannot import the
  interaction layer (TDZ cycle), so `adapters/scene.ts` registers the derivation with
  `registerInteractiveSurfaceBodies`.
- **Cuts persist on the entity.** `EntityRecord.cuts?: EntityBodyCut[]`, with `EntityBodyCut` =
  `{ kind: 'box', center_m, halfExtents_m, orientation }` in the body's frame. It is optional, so old documents load
  unchanged.
  - `inspectDocument` validates it: a non-array, an unknown kind, or a malformed box (`validateSolidBoxCuts`) fails
    by entity.
  - `shapeDescription` merges the recipe's cuts and then the entity's into `description.cuts`. This is the same list
    lane B's `Box3DWorld.shoot` appends to, and the fluid, the raster, the cloth and Box3D's proxies read it.
  - Cuts on an entity whose recipe takes none fail explicitly.
  - `BODY_CUT_CAPACITY` (32, runtime/physics.ts) caps recipe plus entity cuts. `HULL_CUT_CAPACITY` is now that same
    constant.
- **Strokes.** `sceneWithSolidStroke` runs `sceneWithEntityBodyCuts` after the rounded-plate cuts.
  - A clear stroke whose box meets a body's surface (a Lipschitz octree test on `surfaceDistance`) appends a
    body-local box cut to that entity's record.
  - Box strokes only. A round nib (ellipsoid) that meets a body fails with "the body takes box cuts only; use a square
    nib to cut it", as rounded plates do. A stroke that meets no body carves as before.
  - Cut values are stored as plain JSON numbers (no -0), so a saved and loaded cut equals the record.
  - A stroke that would take a body past `BODY_CUT_CAPACITY` (now in core/solid-cuts.ts) fails explicitly at the
    stroke. Recipe plus entity cuts over it fail at build.
- **Editor only, never a played round** (lane B's point). `sceneWithSolidStroke(base, patches, { bodies })` takes
  `'cut'` (the default: the pen and the editor's transactions) or `'pass'`.
  - The game paths pass `'pass'`: the controller's "Game edit" (`publishSolid`) and "Broadside impact".
  - A round's digs and impacts therefore never write cuts into the document, and revert restores the authored
    bodies. A game's round dig over a body is not refused.
  - The render worker's patch replay (`extendSolidEditScene`, and the cache's `prepare`) also passes. A stroke that
    cut a body changed the entities, so `differInSolidPatchesAlone` sends that document whole, and an undo across it
    crosses whole too.
- **Frame.** A cut's centre is `quaternionInverseRotate(orientation, p - position_m)`, with `position_m` as
  `interactionScene` places the body (Box3D's body origin). This is the same convention as `Box3DWorld.shoot`. The
  sampled geometry applies its `offset_m` inside `distance()`, so the galleon's 0.14 m offset is handled the same way
  for shots and strokes.
- **Open: Box3D's proxies stay uncut.** Box3D keeps the uncut proxy boxes for mass and contact (lane B's design for
  shots). An editor cut opens the body for the fluid, the raster, the cloth and picking. A duck in Box3D still meets
  the basket's proxy wall where it was cut, and the proxy's mass is the uncut mass. AGENTS.md asks for both surfaces
  to open, so this needs a ruling: cut the proxies (a box-minus-box decomposition), or accept it as for shots.
- **Live.** An entity-cut stroke changes `scene.interaction`, so the interaction host rebuilds its world
  (`replaceScene`), as for any entity edit. The bodies go back to their authored poses.
- **Lane B's shots stay live-only, by design** (lane B, 2026-12-08). A round's Restart is the scene revert, which must
  bring the authored hull back. Lane B will add the Broadside regressions for an authored galleon cut.
- **Regressions.** `body-edit.test.ts`:
  - picking meets the duck before the bank behind it;
  - a square-nib erase cuts the basket wall: locality (3000 points outside the cut keep their side), every other body
    untouched, save/load round trip of the record and the body, undo (the document before the stroke is the intact
    basket), and a second stroke appends;
  - a round nib on a body is refused, while one off every body carves;
  - a game's digs (box and round) and the worker's replay leave the entities as they are; a full basket refuses the
    next cut, and one over the capacity fails at build;
  - load validation: unknown kind, malformed box, non-array, cuts on the falls (no cuts), and parseScene.
- The queued ducks sit under the bank's moss today, so a downward ray onto them correctly meets the moss first. The
  test lifts duck-1 clear of it. The queue strip is in the scenes Request.

## Answers to the scenes agent

- Request 2 (voxel-collision prefix): supported.
  - `clothSolidSourceFromScene` reads a `collision: "voxels"` boundary's patches as ordinary patches. Box fills
    become lattice boxes with their authored friction, paint is ignored, and anything else fails explicitly. There
    is no analytic stand-in and no node re-evaluation.
  - Duck Net's `scene.ts` now puts the terrain fills first and publishes them as the boundary, with the shell
    after it. The boundary has no bricks, and its dimensions are the lattice rounded up to multiples of 8
    (80 x 32 x 40 for the 80 x 28 x 36 lattice).
  - Regression: `verification/scenes.test.ts`, "the terrain fills are published as a voxel-collision boundary".
    The prefix matches, the brick engine reads voxels rather than a field, the net reads the same fills with its
    friction, and a cut after the boundary fails explicitly.
- Request 1 (moving duck and pole assets through the body path, basket rim and base contact): the cloth half has
  landed (b7a80b7d: cloth contact with sampled-volume bodies). Still open: a duck kind with a mesh body, which needs
  per-entity geometry loading in the host, and the basket.

## Resume list

1. Cloth fixed cost for lane B's sails (a pair at 3 ms of step or less):
   - the exact gate is dropped: round kernels that read their indirect count and return at once, dispatched
     directly when small (454 direct + 71 indirect launches against 220 + 305). It was bit-identical (max |dx| 0 over
     the 120-step net probe) but saved nothing: detection 2.62 ms against 2.49 ms, back to back in exclusive timing.
     The cost is the number of launches, not indirect validation. The patch is kept in
     `fluid-scratch/games/duck-net/gate-and-redo-ogc-detector.patch`;
   - the PCG coupling product, dropped. Net probe, exclusive timing, 160 PCG iterations a step:
     - The barrier-merged form (the frames' sums before the staging barrier, two barriers fewer an iteration) was
       bit-identical but saved nothing: PCG 3.60 ms against 3.67 ms. Sails step: 28.16 ms against 28.13 ms.
     - The 3 coupled frames (the poles and the duck) all sit in the 4-frame register cache. Neither hoisting C_f^-1
       into registers (3.93 ms) nor summing the subgroups' partials with one subgroupAdd (3.54 ms), nor both
       (3.15 ms), beats the two base runs (3.21 and 3.67 ms) beyond noise.
     - pcgSolve's Metal thread cap is 384 (offline compile), above its 256 lanes, so it does not spill.
     - Without the coupling term PCG was 1.05 ms, so the term costs about 2.3 ms a step (about 14 us an iteration).
       The inverse and the partials are not where that goes.
     - Cost probes (not exact; each drops one piece and keeps the rest), two interleaved rounds, PCG ms a step:
       base 3.87 / 4.26, no coupling 1.57 / 1.57, no apply (sums kept) 2.62 / 2.69, no sums (apply kept)
       3.21 / 3.15. So the apply is about 1.4 ms and the frames' simd_sum sums about 0.9 ms. Dawn emits native
       `simd_sum`.
     - Folding the coupling into the row's one contact projection, with the projection cached per solve (one
       projection an iteration instead of two): PCG 3.93 / 3.47 against base 3.80 / 3.47. No gain, so the apply's
       cost is not the second projection. Not exact (max |dx| 4.9 mm over the probe), dropped.
     - xctrace's shader-profiler table comes back empty from a CLI launch capture, so there is no per-line
       attribution. The term-level variants are exhausted; the remaining levers are structural (below).
   - redo rounds: landed, S = 3 for the net (`contactRedoRounds: 2`). Detection went from 3.02 to 2.23 ms a step
     (net probe, exclusive timing), 418 + 107 launches down to 310 + 77, bit-identical (max |dx| 0 over the probe);
   - direct banded solve: NO-GO, priced on a fixed matrix (`fluid-scratch/games/duck-net/band/band.mts`).
     - The setup is a cloth-shaped SPD system: row-major grid, 3 DOFs a vertex, neighbours two rows away (bending
       hinges), half-band 77. The kernel is a right-looking LDL^T in one 256-lane workgroup: a rolling window in
       workgroup memory, one barrier a step, forward substitution folded in, back substitution in a subgroup.
     - Exact (relative residual 8e-7 against Float64). Exclusive timing: 1.22 ms a solve at the net's size (12 x 14)
       and 1.76 ms at the sails' (12 x 20), against pcgSolve's 0.87 ms a Newton solve (40 iterations, coupling
       included).
     - Attribution: factor 1.03 ms, back substitution 0.19 ms. Of the factor, the trailing update is 0.7 ms, bound
       by one core's workgroup-memory traffic (3003 read-modify-writes a step). The other 0.35 ms is the step floor:
       barrier, column store and row load. A bare barrier costs about 0.17 us a step; with a device store, about 0.45 us.
     - A 3 x 3 blocked form (168 steps, packed rank-3 update) is estimated at about 0.6 ms, level with PCG, before
       the dynamic bodies' border rows. Off-band self-contact would need PCG anyway. Not worth building.
   - batching documents, priced: pcgSolve dispatched as 1, 2 or 4 workgroups (duplicate solves, net probe,
     exclusive timing) costs 3.47, 3.60 and 3.67 ms a step. Four one-patch documents' PCG costs 6% more than one.
     Detection is launch-bound (about 5 us a launch, mostly empty ones), so documents sharing launches pay about
     one document's launches. The estimate: N one-patch documents batched cost about 1.1 to 1.3 times one document.
     That is the remaining structural lever; it needs a coordinator decision (engine refactor: shared buffers with
     per-document offsets, one workgroup per document in the single-workgroup kernels).
   - coordinator ruling (2026-12-07): build batching (exact; bit-identical per document for the net alone and the
     net plus two sails; regressions for a document added or removed mid-run and for one document reaching the
     fail-safe; one timed sail-pair run). Inexact cuts only as convergence-based stopping, with the tolerance unchanged,
     or as re-detections skipped where the envelope proves no new pair. A fixed lower cap or a looser tolerance is not
     allowed.
   - convergence-based stopping cannot cut launches: when Newton stops early, the remaining iterations' launches are
     still encoded and run empty, and the launches are the cost. Re-detection rounds already run zero workgroups
     unless their envelope/truncation test arms them. Batching shares those launches.
   - Newton convergence, measured 2026-12-07 (check mode; probe-only readouts in fluid-scratch/games/duck-net,
     `convall.sh`, `convsum.py`, `convsum2.py`; no solver change):
     - The stop rule: |P g|_2 <= residualTolerance |m g|_2 over free vertices (residualTolerance 1e-4, relative to
       the gravity load), and every vertex's whole gradient within its f32 floor,
       gFloor_v = 4 eps32 (|terms| + max column |H_vv| |x_v|). The small-step path needs velocityTolerance_m_s,
       which is 0 by default, so it never fires. The stall path also needs every vertex within its floor.
     - Every step ends at the cap: net 0 of 140 steps done, each sail 0 of 120.
     - The f32 floor, as a norm sqrt(sum gFloor_v^2) / |m g|: net 0.41-4.4 (median 0.76), sails 0.56-0.69. The
       1e-4 aggregate tolerance is 3.6-4 orders of magnitude below that, so in f32 it can only be met by chance.
     - Sails at the standard caps (4 x 40): residual |g|/|m g| median 0.035, worst 0.72; every vertex is within its
       floor in 58 of 100 steps per sail. With 30 x 400 caps: median 0.014, worst 0.05, 99 of 100 within the floor.
       The sails converge to f32 precision; the tolerance is what fails.
     - Net at the standard caps: residual median 2-7 |m g|, worst 2.8e3-4e4 |m g|, never within the floor (median
       118 of 168 vertices over it). PCG takes all 40 iterations every time. With 30 x 400 caps it reaches the floor
       in 36 of 40 steps (median 0.03 |m g|); 4 steps stay unconverged, worst 800 |m g|. The net is therefore
       genuinely unconverged at its caps, well above f32 precision: a correctness problem, reported to the
       coordinator. Its system is far stiffer per unit mass (2000 N/m netting, 8.8e-5 kg vertices) than the sails'.
   - known failures, left alone: `svo-imported-surface-publication` (another lane's render work) and the billows
     dryness check (0.008 against 0.004 N s).
2. Lane B's tear: `cut` { path_m, radius_m, document? }, a swept sphere against the live pose, reported as
   observations.cloth.cut. Measure six cuts in a tick (one re-topology a document) against 16 ms. Parked until the
   sails fit.
3. Gameplay: 0 ducks landed in the scripted rounds. The race basket's bow handle stands over the bowl, out of the
   net's reach: Codex's asset (Request 2026-12-08). The bowl check (eed9609e2) has a todo that flips when it is fixed;
   then rerun the hunt. Level 3's body limit is lifted to the roster (24). The editor's sampled-body gap is fixed
   (EntityRecord.cuts, 2026-12-08 notes). Box3D's proxies open with the cuts and the mass follows (coordinator's ruling,
   2026-12-08, notes below). Open: ellipsoid cuts on bodies.
4. HUD and controls legend check in the app.
5. Captures with the patched `~/code/me/fluid-scratch/detail/capture.mts` into `fluid-scratch/games/duck-net/`.
6. Scenes request 1: the duck and pole assets through the body path (the basket landed in 45f876a9).

## 2026-12-08: Box3D's collision proxies open with the cuts; the mass follows (coordinator's ruling)

- `lib/interaction/adapters/box3d/cut-proxy.ts`: a box collider minus a cut box is tiled exactly by at most six convex
  pieces (beyond the cut's first face; within it, beyond the second; ...). Only pieces the cut's bounds overlap are
  split. An aligned cut leaves boxes, a turned one hulls. Pieces thinner than `PROXY_SLIVER_M` (10 um) are not made.
  Past `PROXY_PIECE_CAPACITY` (1024 a body) a cut fails, naming the body and the constant, before anything changes.
- `box3d/world.ts`: every box-collider body (recipe colliders, or a plain box) builds its proxy through the pieces,
  from the shared cut list (`description.cuts`: recipe, entity, then shots). A shot opens only the pieces it overlaps.
  A cut on a sphere, capsule or cylinder body fails explicitly.
- Mass: a dynamic sampled-volume body's colliders carry contact only (density 0). One more shape, filtered to collide
  with nothing and with no sensor events, is the uniform box with the cut geometry's mass, centre of mass and full
  inertia tensor (`SampledBodyGeometry.massProperties` at the body's density; `inertiaBox`). It is rebuilt on every
  cut, then `applyMassFromShapes`. Static and kinematic bodies keep their colliders' densities.
  - So an uncut galleon or duck now has its geometry's inertia, not its block proxy's: the galleon's moments drop
    8-18% (1000/w about world x, y, z: 285, 1568, 1692 -> 262, 1284, 1403) and its centre of mass moves 1.3 cm to the
    body origin, where the geometry puts it. Mass: 1499.1 -> 1500.0 kg.
  - `duckMass` (the toss impulse) is the geometry's mass, as Box3D now holds it.
- `configure` without a rebuild keeps the shots' cuts; a change to the document's cuts there fails ("requires a
  rebuild"). A rebuild (Restart, undo) builds from the document.
- Regressions: `lib/interaction/verification/cut-proxy.test.ts` (tiling, no piece in the cut, miss and swallow,
  capacity by name, the inertia box reproduces a full tensor to 1e-12) and
  `lib/games/duck-net/verification/proxy-cut.test.ts`:
  - a duck thrown at the opened basket wall passes into the bowl; one thrown at the uncut wall, or at the same wall
    before the cut, bounces off;
  - no piece overlaps the opening, Box3D's shapes are exactly the pieces, and a ray through it reaches the far wall;
  - Box3D mass equals the cut geometry's to 1e-6, the centre of mass to 10 um, I w = L to 0.2%; the mass drop equals
    the sampled cut-out solid times the density to 5% (the integral resolves the model's surface and the cut's faces
    to the 3 mm envelope cell: 3.2% on a 4 cm bite);
  - a shot opens the proxy and takes the mass; save and load rebuild the same pieces and mass; undo (the document
    before the cut) the intact ones; a live setting keeps the shot's cut.
- The basket's block-4 proxy stands at most 1.03 cm (one cell) proud of its drawn surface, the duck's 0.28 cm.
- Incremental mass (coordinator's ruling A, `core/sampled-body.ts`, shared). The shot used to pay the galleon's
  full O(grid) mass integral inside the firing frame: 42-92 ms per hit, growing with the cut count.
  - `massProperties` keeps the f64 sums (11 of them) per cut set (8 most recent), and the uncut body's sums,
    computed at construction and never evicted. A set one cut beyond a set held (a shot or a stroke appends one)
    recomputes only the envelope cells whose centres lie within half a cell of that cut: subtract the old
    contribution, add the new one. Keyed by cut set, not body, so both galleons sharing GALLEON's geometry each extend
    their own sets (n-proxy2's single "last set" slot made the second ship's first hit a full integral, 53 ms; lane B
    found it).
  - Any other set (load, a reorder, an undo past the cache) runs the full integral (`fullMassProperties`, the
    reference), never subtraction. A set's sums are at most its cut count (32) appends from a full integral.
  - `brickSkip()` (the visible surface's ray acceleration, 14.7 ms on the galleon) is built at construction, not on
    the first shot's raycast (lane B's (b)).
  - `lib/core/sampled-body-incremental.test.ts`: after 1, 8 and 32 cuts on the galleon (every fourth overlapping
    the one before, one past the grid's +z edge), incremental equals full to 1e-9. Undo past the cache, load and a
    reordered set are full exactly. An append after an undo updates from the undone set. Two ships trading
    broadsides on one geometry never run the full integral and each equals its full integral to 1e-9.
  - Lane B's played round (timing, 1000 ticks, edd49170 vs n-proxy2, rc 0, no aborts), before the two fixes above:
    firing frame (tick 360) 187.8 -> 142.1 ms (host 133.6 -> 90.5); no spike after 360 (base's was at 689, 69.9 ms,
    fluid step); Jackdaw waterlogged and struck, round over at 861; p50/p90 44.91/48.94 -> 45.06/49.79 ms.
  - Both broadsides of the firing tick, CPU (lane B's probe, interleaved n-proxy2 / n-proxy3):
    - n-proxy2: 24.8, 4.2, 4.0 | 55.7, 3.5, 4.2 ms = 101 ms.
    - n-proxy3 (both fixes): 9.4-10.0, 4.0, 3.6 | 2.2, 2.4, 2.9 ms = 25 ms.
    - The first shot's extra ~5 ms is first-call warm-up of openProxy and weigh. Steady state is ~4 ms a shot:
      openProxy 1.5-2 ms (subtractCut, convexPiece), weigh 2-3 ms (massSumsAfter and the ballast hull).
    - So the firing frame should be ~45 + 25 = 70 ms (not played). Under one frame needs that ~4 ms a shot cheaper,
      or the six shots spread over frames.
- Lane B's arena-shell rewording (edd49170c), checked. Neither moved nor widened: the inertia-dependent
  centre-rebound check (reach - x < 2 cm) was replaced by inertia-independent stem checks.
  - The transient bound is half a cell (6.25 cm); it measured 4.4 cm.
  - The final stem hold tightened from (wall - 15 cm, wall + 2 cm] to (wall - 2 cm, wall + 2 cm].
- Lane B's played round on HEAD 1fa4760f (timing, 1000 ticks, rc 0, no Metal aborts):
  - Firing frame (tick 360): 81.0 ms (host 30.9, fluid step 21.7). It was 142.1 on n-proxy2 and 187.8 on edd49170.
  - Only tick 360 is over 60 ms after start-up.
  - p50/p90: 45.22/50.79 ms, against 44.91/48.94 on edd49170. One GPU-busy sample flagged contention; the run was
    not repeated.
  - Host p50, ticks 362-630: 0.87 ms against 0.39 (the cut proxies' extra pieces in the step).
  - Kestrel struck at tick 910; she settled to y 0.495 while Jackdaw floated at 0.70.
  - What is left of the firing frame: 6 shots at ~4 ms each (openProxy 1.5-2, weigh 2-3) plus first-call warm-up.
