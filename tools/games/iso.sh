#!/usr/bin/env bash
# Lane G: price the water isosurface on a frozen state. tools/games/iso.sh <tree> <scene-tag>...
# <tree> is a folder under ~/code/me/fluid-scratch/games (tools/games/snapshot.sh). Tags: dam, l2 (Canal 2).
# Per scene two serial BENCH_AB runs, split submit off (FRAME_SUBMIT_SEAMS=none), in timing mode:
#   ext:  the new arm extracts the surface every redraw, the legacy arm keeps the mesh (the extraction's price);
#   thin: both arms extract every redraw, thin sheets on in the new arm and off in the legacy arm.
# Output: ~/code/me/fluid-scratch/games/iso/iso-<tag>-<mode>-<tree>{/,.log}; the BENCH lines are printed.
# rc 76/77/78 from the GPU runner is an invalid run: stop all GPU work, report it, never rerun.
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd "$REPO"
G=$HOME/code/me/fluid-scratch/games; T=${1:?tree}; shift
for tag in "$@"; do
  case $tag in
    dam) args="SCENE=dam-keeper PLAN=dam BENCH=450:160 TICKS=460";;
    l2) args="SCENE=canal-digger-2 PLAN=canal2u BENCH=300:160 TICKS=310";;
    *) echo "iso.sh: unknown scene tag $tag"; exit 2;;
  esac
  for mode in "ext AB_MODE=extract" "thin AB_SETTER=setThinSheets BENCH_EXTRACT=1"; do
    set -- $mode; m=$1; shift
    name=iso-$tag-$m-$(basename "$T"); out=$G/iso/$name
    [ -e "$out" ] && { echo "iso.sh: $out exists; skipping (nothing is deleted)"; continue; }
    mkdir -p "$out"
    env $args "$@" BENCH_AB=1 FRAME_SUBMIT_SEAMS=none R="$G/$T/" OUT="$out" FINAL_SHOT=0 \
      tools/gpu/fluid-gpu-run.sh timing node --import tsx tools/games/game-play.mts > "$out.log" 2>&1
    rc=$?; case $rc in 76|77|78) echo "STOP: $name rc $rc: stop all GPU work, never rerun"; exit $rc;; esac
    echo "$name rc=$rc load=$(sysctl -n vm.loadavg)"; grep -hE '^BENCH|Error|fluid-gpu-run: warning' "$out.log" | cut -c1-300
  done
done
