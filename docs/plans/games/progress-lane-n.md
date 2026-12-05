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
  authored as box fills.

## Status

**GPU gates unverified.** The machine's GPU started aborting every command buffer (Metal 00000206) around 13:00 on
2026-12-05, so every GPU result after that is invalid, including the probe and the external-term tests below. Only
`check:types` and the CPU unit tests verify the commit that carries these files.

- Cloth external terms: `tests/cloth-external.test.ts` (4 GPU tests: two moving frames carry exactly M g dt and
  survive a reload; box contact carries the sheet's weight and restarts BDF2; a sphere's least distance stays in
  (-1, 2) mm; drag matches s0/(1 + s0 k t); neutral buoyancy holds still; explicit errors).
- Probe `lib/games/duck-net/verification/net-coupling.test.ts`: in progress.

## Resume list (after the reboot)

0. Landed in 9c08dcb2 (cloth coupling, Duck Net plugins and probe; check:types clean, test:unit 2118 pass / 0 fail /
   621 skipped, GPU tests unrun). Not landed: `lib/games/registry.ts` (`duckNetBundle` registered next to lane G's
   uncommitted canal-digger hunk); commit it with or after G's canal-digger.

1. Check the GPU is healthy (canary), then run once, exclusively, and check `/usr/bin/log show` for 00000206:
   `tests/cloth-external.test.ts` (4 tests; the frame table grew from 8 to 10 records and gained `extBody`), then the
   probe `DUCK_NET_PROBE_ONLY=net DUCK_NET_PROBE_LOG=6 lib/games/duck-net/verification/net-coupling.test.ts`.
2. Probe expectations to confirm or fix: the dipped poles near 0.31 (hands now `response_s` 0.06, was 0.352 at 0.12);
   no duck ejection (it was the explicit penalty; `extBody` should fix it); the duck lifted above 0.45 at the end; no
   PARTICLES overflow (if it persists, author `brickPools` from `H.PEAK_PARTICLES`).
3. Add a GPU regression to `tests/cloth-external.test.ts`: a light dynamic box (about 60 g) dropped on a sheet held at its
   corners by kinematic frames comes to rest, the harness integrating the body from the solved end pose; the summed
   reaction is the box's weight, no velocity blow-up.
4. Kinematic bodies: `clothStepFrames` treats every body with positive inverse mass as dynamic. Box3D kinematic recipe
   bodies report finite mass in `RigidBodyState` (world.ts `bodyState`), so a kinematic body contacted by a cloth yields
   within the cloth step. Fix by giving `RigidBodyState` the body's authority (not by zeroing inverse mass in world.ts,
   which would change the fluid's coupling for every game; tried and reverted unverified).
5. Duck Net scenes (2 to 3 levels) on the canal-digger pattern: `tools/blender/duck_net.py` writes
   `lib/games/duck-net/duck-net.generated.json` (creek terrain box ops, footbridge, mossy rocks, waterfall lip, plunge
   pool, markers for inflow, ducks, basket, falls); `scene.ts` builds them with `netClothDocument`, the round with
   `NET_CONTROLS`, the basket and falls sensors; add them to `duckNetBundle.scenes` and `GAMES_SHELF`.
6. Duck appearance: a rubber-duck analytic shape (ellipsoid parts from the Blender JSON) wired through `model.ts`,
   `rigid-appearance.ts`, the raster, `program.ts` and the raymarch (as seaweed's shape 9).
7. Captures (patched `~/code/me/fluid-scratch/detail/capture.mts`) and one timed frame (target 16.7 ms; the net's cloth
   added about 6.5 ms on a contended GPU before the abort, to be re-measured in timing mode).
