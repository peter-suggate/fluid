# Broadside tools (lane B)

CPU tools (no GPU; run with `env -u WEBGPU_NODE_MODULE node --import tsx <file>`):

- `hull.mts`: the galleon's hydrostatics. `MODE=check` (default) gives mass, waterline and freeboard. `MODE=laden TARGET=1500`
  gives the ballast factor for a laden mass. `MODE=volumes SHELL_M=0.15` gives envelope and solid volume by height.
- `aim.mts`: where a broadside lands, Box3D only. `SEPS` and `ELEVS` are comma lists; this sweep set the 2 degree elevation.
- `galleon.ts`: shared loader and volume helpers.

GPU tools (each takes a fresh `git archive` snapshot of `REV` into `~/code/me/fluid-scratch/games/broadside/$TAG`,
runs through `tools/gpu/fluid-gpu-run.sh`, stops on rc 76/77/78, and checks the system log for Metal aborts):

- `round.sh`: a played round through the shared play harness with a plan from `plans.mts`.
- `flood.sh`: the galleon flood probe (`galleon-flood.test.ts`).
- `metal-aborts.sh "<since>"`: the abort count alone.
