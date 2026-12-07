# Game play harness (lane G, shared)

The harness lives here so a scratch wipe cannot take it. Scratch (`~/code/me/fluid-scratch/games/...`) holds outputs
only: snapshots, pictures, traces and logs.

- `game-play.mts`: plays a game scene headless through the production renderer and the interaction host, as the app
  does, with a scripted player. GPU: run it through `tools/gpu/fluid-gpu-run.sh`.
- `plans.mts`: scripted players for Canal Digger and Dam Keeper (`none`, `canal1`, `canal2`, `canal2n`, `canal2u`,
  `canal3*`, `dam`, `damThrow`). Broadside's plans are lane B's, in `broadside/plans.mts`.
- `composite-probes.mts`: named diagnostic probes for the water optical composite, each removing one stage by exact
  text substitution (`COMPOSITE_PROBE`). Probes change the image; they price stages, they are not candidate changes.
- `snapshot.sh <name> [REV]`: a `git archive` of REV in scratch, to play a fixed revision (`R=...`).
- `crops.mts <before.png> <after.png> <out.png>`: before/after crops of two frames.
- `xt/capture.sh <name> <tree> KEY=VALUE...`: an xctrace capture of one harness run, exported to NDJSON; `xt/*.mts`
  reduce it (`reduce` per-pass ms per frame, `overlap` per-label concurrency, `gaps`, `split`, `cbs`, `channels`,
  `encode`, `enc-cpu`, `blit`, `pp-join`, `bubble`). Each takes the capture's output folder. `bubble` measures the
  idle GPU gap from the step's last command buffer to the render's first, by CPU encode start and by GPU start.

```bash
tools/gpu/fluid-gpu-run.sh timing env SCENE=dam-keeper PLAN=dam PIPELINE=1 TICKS=900 node --import tsx tools/games/game-play.mts
```

## Inputs (environment)

| Variable | Meaning |
|---|---|
| `SCENE`, `PLAN`, `TICKS` | scene id, a plan from `PLANS_MODULE`, ticks played (600) |
| `R` | source tree played (default this checkout; a snapshot folder plays a fixed revision) |
| `PLANS_MODULE` | path of the plans module (default `plans.mts` here) |
| `OUT` | output folder (default `~/code/me/fluid-scratch/games/<scene>`) |
| `SHOTS`, `FINAL_SHOT` | PNGs at these ticks, and at the end |
| `W`, `H`, `CAMERA`, `DRAW_EVERY` | frame size, camera override, draw every Nth tick |
| `PIPELINE=1` | the app loop: the render is submitted and not awaited (default serial, fenced) |
| `QUEUELOG=1` | writes `queue.log`: every `queue.writeBuffer` issued inside a split frame |
| `OVERLAY`, `OVERLAY_OPACITY` | the particle overlay in the pictures |
| `PASS_TRACE=1` | the renderer's sampled pass timestamps, folded to stages (distorts timing) |
| `SUBMIT_AB=N` | split frame submit on/off in alternating N-tick blocks (`FRAME_SUBMIT_SEAMS=none` turns it off) |
| `PIPE_AB=1` | at each shot, the same state through the new and legacy pipeline (`AB_FIELD`, `AB_OBJ=renderer`) |
| `BENCH=tick:K` | freeze at the tick and redraw K times serially; `BENCH_AB` interleaves the legacy arm |
| `BENCH_EXTRACT=1` | each bench redraw extracts the water surface again |
| `AB_MODE=extract` | with `BENCH_AB`: arms differ only in re-extraction (the extraction's price) |
| `AB_SETTER=name` | with `BENCH_AB`: arms call `waterPipeline[name](false/true)`, e.g. `setThinSheets` |
| `AERATION_AB`, `NB_PROBE`, `DRYDELTA`, `DRYGATE`, `DRY_DEBUG` | older A/B probes, kept for the notes that cite them |
| `EXTRACT_PARTS=tick:K` | freeze at the tick and time each water-surface extraction stage K times (sample, classify, prepare, polygonise, transitions, cap emit, coarse cube), with the cube counters |
| `EXTRACT_CAP_AB=1` | with `EXTRACT_PARTS`: alternate the wall-cap emit with the serial reference kernel and compare the two meshes triangle by triangle |
| `MARKS=1` | per-frame host marks in a pipelined run: step done to advance, advance to draw start, draw start to first queue submit (`MARKS`) |
| `PROBE_ALL` | the harness's whole-container volume probe (`probe/all`, which the app does not run): sampled every 60 ticks and at the end by default; `every` adds it to every step as before |
| `PROBE_ALL_AB=N` | the probe every tick or sampled, in alternating N-tick blocks; prints the frame period of each (`PROBE_ALL_AB`) |
| `PROFILE_TICKS=360,361` | a CPU profile of the host's advance on those ticks (`host-t<tick>.cpuprofile`, 50 µs sampling); the profiler's own stop (~110 ms) lands in the next row's host |
| `KTIMER=from:to` | every compute dispatch on those ticks timed on the GPU (`tools/gpu-kernel-timer.ts`), one `ktimer.json` entry a tick: sum, dispatch count, ms by label. Splitting serialises passes, so compare ticks with each other, not with clean wall time; render passes are not timed |
| `AHEAD=0`, `AHEAD_AB=N` | the renderer's surface extraction ahead of the frame (`waterExtractionAhead`) off for the run, or off and on in alternating N-tick blocks (`AHEAD_AB`: period p50/p90/mean of each) |
| `AHEAD_CHECK=1` | at each shot tick: the frame and mesh as drawn, a redraw with the mesh kept, and a redraw that extracts inside the frame; meshes compared triangle by triangle, frames pixel by pixel (`AHEAD_CHECK`) |
| `COMPOSITE_PROBE=a,b;c` | with `BENCH=tick:K`: for each `;` group, the composite and dry grade drawn with the shader patched by the group's probes on alternate redraws (`COMPOSITE_PROBE`: shipped and probed render GPU p50/mean, `probe-<group>.png`) |
| `FLUID_WEBGPU_DAWN_FEATURES` | passed to Dawn (`capture.sh` sets `use_user_defined_labels_in_backend`) |

## Outputs (stdout, and `report-<plan>.json` in `OUT`)

`T` lines per sampled tick, `GATE`, `REPORT`, `SPLIT` (player, advance, step, cpu, gpu, yield, frame and period, each
mean/p50/p90 over the drawn ticks), `PASSTRACE`, `SHADE`, `BENCH`, `BENCH_AB`, `PIPE_AB`, `SUBMIT_AB`, `AERATION_AB`, `EXTRACT_PARTS`, `MARKS`, `PROBE_ALL_AB`, `COMPOSITE_PROBE`, `AHEAD`, `AHEAD_AB`, `AHEAD_CHECK`.

The report's `rows` hold one entry a tick: `at` (the tick's start, epoch ms, to line it up with an xctrace capture),
`stepMs`, `frameMs`, `host` (the host's advance less the fluid step: Box3D and the game), the draw's `cpu`, `gpu` and
`yield` (zero on undrawn ticks), the step's pressure iterations `pit`, and the brick counts `liveF`, `liveC` and
`particles`.
