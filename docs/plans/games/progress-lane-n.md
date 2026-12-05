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
- Probe `net-coupling` (from a snapshot, see below):
  - the dipped poles reach 0.31;
  - the net billows 9 mm downstream;
  - no PARTICLES overflow.
  - **Fails: the sweeping net ejects the duck at 6.5 m/s.** This is the same Gauss-Seidel defect, not a tuning
    matter.
  - The duck now starts upstream (`DUCK_NET_PROBE_DUCK_X`, default NET_X - 0.5). It drifts slowly (x -0.35 to
    -0.165 by step 120), so the next probe should start it nearer the trough or run longer.
- Fix in design: a joint Newton step for dynamic bodies, attachments to the dynamic poles included, in place of
  `extBody`.
  - Schur complement on the cloth: (A - B C^-1 B^T) dx = -g_c + B C^-1 g_b, then dp = -C^-1 (g_b + B^T dx).
  - B is the contact and attachment coupling block. The low-rank term goes in the single-workgroup `pcgSolve`.
  - One joint line search over the cloth and the body energy. A multi-patch PCG fails explicitly.
  - Done when the light-box todo passes and the probe lifts the duck above 0.45 without ejecting it.
- Voxel-collision boundary (scenes request 2): see "Answers to the scenes agent".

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
- Request 1 (moving duck and pole assets through the body path, basket rim and base contact): open. It needs the
  shared GPU sampled-rigid path; see "Duck model integration".

## Resume list

1. Joint Newton step for dynamic bodies, as above. Gates: the light-box todo becomes a pass, and the probe runs
   once, exclusively.
2. Play each level once (60-step probe first, then one round). Re-measure pools from `H.PEAK_PARTICLES`; `scene.ts`
   POOLS is an estimate of 262144 particles.
3. Captures (patched `~/code/me/fluid-scratch/detail/capture.mts`) and one timed frame (target 16.7 ms).
4. HUD and controls legend check in the app (NET_CONTROLS on the round card).
5. Scenes request 1: the duck and pole assets through the body path, then basket contact.
