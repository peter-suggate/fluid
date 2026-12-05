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

1. The net's remaining cost. The fused round is a no-go (above). The Duck Net frame already measures 14.76 ms with
   the net (check mode), under the 16.7 ms target. Remaining options, each to be priced on a fixed state before
   building:
   - fewer empty redo-slot launches (about 1 ms; the slot count is a correctness budget, so it needs a ruling);
   - PCG conditioning (a direct banded solve, priced at about 0.5 to 1 ms per Newton iteration);
   - air drag for lane B's sails, which drives the ships from the cloth.
2. Play each level once (60-step probe first, then one round). Re-measure pools from `H.PEAK_PARTICLES`; `scene.ts`
   POOLS is an estimate of 262144 particles.
3. Captures (patched `~/code/me/fluid-scratch/detail/capture.mts`) and one timed frame (target 16.7 ms).
4. HUD and controls legend check in the app (NET_CONTROLS on the round card).
5. Scenes request 1: the duck and pole assets through the body path, then basket contact.
